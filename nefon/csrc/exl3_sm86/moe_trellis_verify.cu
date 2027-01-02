#define HF_EXL3_VERIFY_SPLITK_OWNER
#include "moe_trellis_verify_internal.cuh"
#include "exl3_dot2_m16_bounds.hpp"
#include "mtp_norm_tail.hpp"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "nemochonk_w141_e_m12_tail_and_routed_up.hpp"
#include "nemochonk_w142_e_exl3_mixed_and_noplan.hpp"
#include "nemochonk_w143_f_exl3_m16_fused.hpp"

namespace hf {

template<> void submit_exl3_linear<1>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<1>(args);
}
template<> void submit_exl3_ffn_w1<1>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<1>(args);
}
template<> void submit_exl3_ffn_w2<1>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<1>(args);
}

// ============================================================================
// 1. Input suh * x -> WHT-128 kernel (1 warp per 128 elements)
// ============================================================================
__global__ __launch_bounds__(256)
void wht128_in_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ x_rot,
    int M, int K,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int k_blocks = K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * k_blocks) return;

    const int m = warp_global / k_blocks;
    const int kb = warp_global - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(m) * K + col) = out_v;
}

void launch_wht128_in_f16(
    const half* x, const half* suh, half* x_rot,
    int M, int K, cudaStream_t stream,
    const int32_t* d_early_stop
) {
    const int total_warps = M * (K >> 7);
    const int blocks = (total_warps + 7) / 8;
    wht128_in_f16_kernel<<<blocks, 256, 0, stream>>>(x, suh, x_rot, M, K, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


static std::atomic<void*> g_exl3_aux_stream{nullptr};

void exl3_register_aux_stream(cudaStream_t aux_stream) noexcept {
    g_exl3_aux_stream.store(reinterpret_cast<void*>(aux_stream), std::memory_order_release);
}

int exl3_splitk_bank_for_stream(cudaStream_t stream) noexcept {
    void* aux = g_exl3_aux_stream.load(std::memory_order_acquire);
    return (aux != nullptr && reinterpret_cast<void*>(stream) == aux) ? 1 : 0;
}


// HIP multi-token (2 <= M <= 8) execution mode:
//   0 = legacy WMMA (uses s_w LDS transpose)
//   1 = register-tiled fdot2 (default: 0 s_w LDS, full occupancy, 4b/5b/6b prefetch)
int exl3_hip_mmode() {
#if defined(__HIP_PLATFORM_AMD__)
    static const int mode = []() {
        const char* s = hf::env::get("NEFON_EXL3_MMODE");
        if (s && s[0] != '\0') return std::atoi(s);
        return 1;
    }();
    return mode;
#else
    return 0;
#endif
}

// ============================================================================
// 2. High-Bandwidth Transposed-Operand EXL3 Linear (M in [1, 8], K=4 or K=6)
//    - K_GRID == 1 (large N like lm_head): fused output WHT-128 + svh in CTA epilogue!
//    - K_GRID > 1  (small/medium N): ZERO cudaMemset, ZERO atomicAdd! Writes contiguous
//      L2-resident partials [k_grid, M, N], then 1 tiny launch sums + WHT-128 + svh!
// ============================================================================
template <int K_BITS, int NW_CTA, bool SPLIT_K_PARTIAL, bool OUT_FP32, bool M_EQ_1 = false, bool NT = false, int HIP_M_CAP = 0>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_transposed_mma_fast_kernel(
    const half* __restrict__ x_rot,       // [M, K] fp16
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS] uint16
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ y_f32,            // [M, N] or [k_grid, M, N] partials if SPLIT_K_PARTIAL
    half* __restrict__ y_f16,             // [M, N] if !SPLIT_K_PARTIAL && !OUT_FP32
    int M, int K, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS); // 8 u32 per bit
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = blockIdx.x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = M_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_tok = M_EQ_1 ? x_rot : (valid_b ? (x_rot + static_cast<size_t>(group_id) * K) : x_rot);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (!M_EQ_1 && HIP_M_CAP > 0) {
        const uint32_t* x_base_u32 = reinterpret_cast<const uint32_t*>(x_rot + (k_start << 4) + k_off0);
        float rd0[HIP_M_CAP], rd2[HIP_M_CAP];
        #pragma unroll
        for (int r = 0; r < HIP_M_CAP; ++r) { rd0[r] = 0.0f; rd2[r] = 0.0f; }
        Exl3HipLoops::exl3_hip_dot2_mcap_loop<K_BITS, NT, false, HIP_M_CAP>(
            tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(K >> 1),
            M, k_start, k_end, lane_id, m5, m6, rd0, rd2);
        if constexpr (SPLIT_K_PARTIAL) {
            if (tid_in_g == 0) {
                const int n_lo = n_tile * 16 + group_id;
                const int n_hi = n_lo + 8;
                float* dst_ks = y_f32 + static_cast<size_t>(ks) * M * N;
                #pragma unroll
                for (int r = 0; r < HIP_M_CAP; ++r) {
                    if (r < M) {
                        dst_ks[static_cast<size_t>(r) * N + n_lo] = rd0[r];
                        dst_ks[static_cast<size_t>(r) * N + n_hi] = rd2[r];
                    }
                }
            }
            return;
        } else {
            __shared__ float s_out_m[HIP_M_CAP][128];
            if (tid_in_g == 0) {
                const int n_lo = warp_id * 16 + group_id;
                const int n_hi = n_lo + 8;
                #pragma unroll
                for (int r = 0; r < HIP_M_CAP; ++r) {
                    if (r < M) {
                        s_out_m[r][n_lo] = rd0[r];
                        s_out_m[r][n_hi] = rd2[r];
                    }
                }
            }
            __syncthreads();
            for (int m = warp_id; m < M; m += NW_CTA) {
                const int col4 = lane_id << 2;
                const int out_col = blockIdx.x * 128 + col4;
                float4 f = *reinterpret_cast<const float4*>(&s_out_m[m][col4]);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);

                const uint2 sv = *reinterpret_cast<const uint2*>(svh + out_col);
                half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                v0 *= __low2float(s0);
                v1 *= __high2float(s0);
                v2 *= __low2float(s1);
                v3 *= __high2float(s1);

                if constexpr (OUT_FP32) {
                    *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(v0, v1, v2, v3);
                } else {
                    uint2 o;
                    half2 h0 = __floats2half2_rn(v0, v1);
                    half2 h1 = __floats2half2_rn(v2, v3);
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(m) * N + out_col) = o;
                }
            }
            return;
        }
    }
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    if constexpr (!M_EQ_1 && HIP_M_CAP == 0) {
#if defined(NEFON_HIP_WMMA_GFX11)
        union WmmaSmem {
            uint32_t s_w[NW_CTA][(K_BITS == 4) ? 4 : 2][16][12];
            float s_out_w[16][128];
        };
        __shared__ WmmaSmem wsmem;
#endif
        if (M > 1) {
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (x_rot + static_cast<size_t>(wcol) * K + (k_start << 4)) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            Exl3HipLoops::exl3_hip_wmma_m2p_loop<K_BITS, NT>(
                tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, k_end - k_start, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
                wsmem.s_w[warp_id],
#endif
                wacc);

            if constexpr (SPLIT_K_PARTIAL) {
                if (valid_w) {
                    float* dst_ks = y_f32 + (static_cast<size_t>(ks) * M + wcol) * N + n_tile * 16;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
                }
                return;
            } else {
#if defined(NEFON_HIP_WMMA_GFX11)
                __syncthreads();
                float (&s_out_w)[16][128] = wsmem.s_out_w;
#else
                __shared__ float s_out_w[16][128];
#endif
                if (valid_w) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_out_w[wcol][warp_id * 16 + wmma_acc_row(j, whi)] = wacc[j];
                }
                __syncthreads();
                for (int m = warp_id; m < M; m += NW_CTA) {
                    const int col4 = lane_id << 2;
                    const int out_col = blockIdx.x * 128 + col4;
                    float4 f = *reinterpret_cast<const float4*>(&s_out_w[m][col4]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);

                    const uint2 sv = *reinterpret_cast<const uint2*>(svh + out_col);
                    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                    v0 *= __low2float(s0);
                    v1 *= __high2float(s0);
                    v2 *= __low2float(s1);
                    v3 *= __high2float(s1);

                    if constexpr (OUT_FP32) {
                        *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(v0, v1, v2, v3);
                    } else {
                        uint2 o;
                        half2 h0 = __floats2half2_rn(v0, v1);
                        half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(m) * N + out_col) = o;
                    }
                }
                return;
            }
        }
    }
#endif

#if defined(__HIP_PLATFORM_AMD__)
    if (M_EQ_1 || M == 1) {
        Exl3HipLoops::exl3_hip_dot2_m1_loop<K_BITS, NT, false>(
            tile_ptr, kt_stride_u32, x_ptr0, k_start, k_end, lane_id, m5, m6, d0, d2);
    } else
#endif
    if constexpr (K_BITS == 6) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    } else if constexpr (K_BITS != 4) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    } else {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0  += 8;
        }
    }

    if constexpr (SPLIT_K_PARTIAL) {
        // Direct non-atomic coalesced write into L2-resident partial slot [ks, m, n]!
        const int n_lo = n_tile * 16 + group_id;
        const int n_hi = n_lo + 8;
        if constexpr (M_EQ_1) {
            if (tid_in_g == 0) {
                float* dst_ks = y_f32 + static_cast<size_t>(ks) * N;
                dst_ks[n_lo] = d0;
                dst_ks[n_hi] = d2;
            }
        } else {
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            float* dst_ks = y_f32 + static_cast<size_t>(ks) * M * N;
            if (m0 < M) {
                dst_ks[static_cast<size_t>(m0) * N + n_lo] = d0;
                dst_ks[static_cast<size_t>(m0) * N + n_hi] = d2;
            }
            if (m1 < M) {
                dst_ks[static_cast<size_t>(m1) * N + n_lo] = d1;
                dst_ks[static_cast<size_t>(m1) * N + n_hi] = d3;
            }
        }
    } else {
        __shared__ float s_out[M_EQ_1 ? 1 : 8][128];
        const int n_lo = warp_id * 16 + group_id;
        const int n_hi = n_lo + 8;
        if constexpr (M_EQ_1) {
            if (tid_in_g == 0) { s_out[0][n_lo] = d0; s_out[0][n_hi] = d2; }
        } else {
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            if (m0 < M) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
            if (m1 < M) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
        }
        __syncthreads();

        if (M_EQ_1 ? (warp_id == 0) : (warp_id < M)) {
            const int m = warp_id;
            const int col4 = lane_id << 2;
            const int out_col = blockIdx.x * 128 + col4;
            float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);

            const uint2 sv = *reinterpret_cast<const uint2*>(svh + out_col);
            half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            v0 *= __low2float(s0);
            v1 *= __high2float(s0);
            v2 *= __low2float(s1);
            v3 *= __high2float(s1);

            if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(v0, v1, v2, v3);
            } else {
                uint2 o;
                half2 h0 = __floats2half2_rn(v0, v1);
                half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(m) * N + out_col) = o;
            }
        }
    }
}


// Separate fused FFN reduce kernel (zero-atomic mode=1): sums partials -> WHT128 -> *w1.svh -> ClampedReLU2 -> *w2.suh -> WHT128 -> a1_rot_f16
__global__ __launch_bounds__(256)
void wht128_reduce_ffn_relu2_rot_kernel(
    const float* __restrict__ partials, // [k_grid, M, N]
    half* __restrict__ a1_rot,          // [M, N]
    const half* __restrict__ w1_svh,    // [N]
    const half* __restrict__ w2_suh,    // [N]
    float clamp_scale,
    int M, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int n_blocks = N >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * n_blocks) return;
    const int m = warp_g / n_blocks;
    const int nb = warp_g - m * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);
    const size_t ks_stride = static_cast<size_t>(M) * N;
    const size_t base = static_cast<size_t>(m) * N + col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        const float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(w1_svh + col));
    const uint2 du = __ldg(reinterpret_cast<const uint2*>(w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
    v0 = exl3_clamped_relu2_f32(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
    v1 = exl3_clamped_relu2_f32(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
    v2 = exl3_clamped_relu2_f32(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
    v3 = exl3_clamped_relu2_f32(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
    wht128_warp_f32(v0, v1, v2, v3, lane);
    uint2 o;
    const half2 h0 = __floats2half2_rn(v0, v1);
    const half2 h1 = __floats2half2_rn(v2, v3);
    o.x = *reinterpret_cast<const uint32_t*>(&h0);
    o.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(a1_rot + base) = o;
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void wht128_reduce_out_svh_kernel(
    const float* __restrict__ partials, // [k_grid, M, N]
    float* __restrict__ y_f32,          // [M, N] if OUT_FP32
    half* __restrict__ y_f16,           // [M, N] if !OUT_FP32
    const half* __restrict__ svh,       // [N]
    int M, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int n_blocks = N >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * n_blocks) return;

    const int m = warp_g / n_blocks;
    const int nb = warp_g - m * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);

    const size_t ks_stride = static_cast<size_t>(M) * N;
    const size_t base = static_cast<size_t>(m) * N + col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = *reinterpret_cast<const uint2*>(svh + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + base) = o;
    }
}

static inline int exl3_sk_target_override() {
#if defined(__HIP_PLATFORM_AMD__)
    static const int val = []() {
        const char* s = hf::env::get("NEFON_EXL3_SK_TARGET");
        if (!s || s[0] == '\0') return 0;
        const int v = std::atoi(s);
        return (v > 0) ? std::clamp(v, 192, 4096) : 0;
    }();
    return val;
#else
    return 0;
#endif
}

int get_hip_splitk_target_ctas(int default_target, int per_cu_mult) {
#if defined(__HIP_PLATFORM_AMD__)
    static int cached_cus = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            // RDNA3/4 (gfx11/gfx12) report WGPs (= CU_count / 2) in multiProcessorCount.
            // On discrete GPUs (e.g. RX 7900 XTX: 48 WGPs = 96 CUs), use physical CU count so
            // split-K saturates all CUs; keep UMA iGPUs (e.g. Strix Point) at existing conservative caps.
            const bool is_rdna34 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                    std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
            return (prop.integrated == 0 && is_rdna34) ? (prop.multiProcessorCount * 2)
                                                       : prop.multiProcessorCount;
        }
        return 16;
    }();
    // W32-1 / W36-2: NEFON_EXL3_SK_TARGET (> 0, clamped [192, 4096]) acts as a ceiling rather than
    // replacing per-site default_target/per_cu_mult limits, preventing over-split on smaller call sites.
    // Default 0 preserves exact legacy behavior.
    const int base_cap = std::max(64, cached_cus * per_cu_mult);
    if (const int ov = exl3_sk_target_override(); ov > 0) {
        return std::min(std::min(default_target, ov), base_cap);
    }
    return std::min(default_target, base_cap);
#else
    (void)per_cu_mult;
    return default_target;
#endif
}


bool exl3_exact_mcap567_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_EXACT_MCAP567");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return true;
    }();
    return en;
#else
    return false;
#endif
}

// Wave-102 D6 BN: opt-in unblock for use_hip_dot2 up to M <= 16 in exl3_transposed_mma_fast_kernel
// W124 shares this opt-in with split-K and multi-output dispatch.
bool exl3_trellis_verify_dot2_m16_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_TRELLIS_VERIFY_DOT2_M16");
        if (!s || s[0] == '\0') return false;
        return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
    }();
    return en;
#else
    return false;
#endif
}

// Wave-130A: NEFON_EXL3_DOT2_MCAP12_M9_12=1 selects exact HIP_M_CAP=12 for M in [9, 12]
// (bit-exact vs the MCAP=16 instantiation; default OFF keeps the W124-A2 dispatch verbatim).
static inline bool exl3_dot2_mcap12_fast_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_DOT2_MCAP12_M9_12");
        if (!s || s[0] == '\0') return false;
        return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
    }();
    return en;
#else
    return false;
#endif
}

template <typename F>
static inline void exl3_dispatch_hip_mcap_fast_m16(int M, bool use_hip_dot2, bool dot2_m16, F&& fn) {
    switch (hf::exl3_dot2_m16::select_fast_kernel_mcap_mcap12(
                M, use_hip_dot2, exl3_exact_mcap567_enabled(), dot2_m16, exl3_dot2_mcap12_fast_enabled())) {
        case 2:  fn.template operator()<2>(); break;
        case 3:  fn.template operator()<3>(); break;
        case 4:  fn.template operator()<4>(); break;
        case 5:  fn.template operator()<5>(); break;
        case 6:  fn.template operator()<6>(); break;
        case 7:  fn.template operator()<7>(); break;
        case 8:  fn.template operator()<8>(); break;
        case hf::exl3_dot2_m16::kMcap12: fn.template operator()<hf::exl3_dot2_m16::kMcap12>(); break;
        case 16: fn.template operator()<16>(); break;
        default: fn.template operator()<0>(); break;
    }
}


void launch_exl3_linear_decode_with_partials(
    const half* x_rot,
    const Exl3Linear& w,
    float* partials_buf, // non-null if split-K allowed
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool nt,
    const int32_t* d_early_stop
) {
    const int n_tiles = w.out_features >> 4;
    const int n_blocks128 = w.out_features >> 7;
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);

    const bool dot2_m16 = exl3_trellis_verify_dot2_m16_enabled();
    const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(exl3_hip_mmode(), M, dot2_m16);

    auto launch_fused_k1 = [&]<bool NT>() {
        auto dispatch_b = [&]<int B>() {
            if (M == 1) {
                if (out_fp32) exl3_transposed_mma_fast_kernel<B, 8, false, true, true, NT><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1, d_early_stop);
                else          exl3_transposed_mma_fast_kernel<B, 8, false, false, true, NT><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1, d_early_stop);
            } else {
                exl3_dispatch_hip_mcap_fast_m16(M, use_hip_dot2, dot2_m16, [&]<int MCAP>() {
                    if (out_fp32) exl3_transposed_mma_fast_kernel<B, 8, false, true, false, NT, MCAP><<<n_blocks128, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1, d_early_stop);
                    else          exl3_transposed_mma_fast_kernel<B, 8, false, false, false, NT, MCAP><<<n_blocks128, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1, d_early_stop);
                });
            }
        };
        exl3_dispatch_bits_verify(w.bits, dispatch_b);
    };
    auto dispatch_fused_k1 = [&]() {
        if (nt) launch_fused_k1.template operator()<true>();
        else    launch_fused_k1.template operator()<false>();
    };

    // Large N (e.g. lm_head 248320 -> 1940 CTAs): fused K_GRID=1 (already 778 GB/s!)
    if (n_blocks128 >= 256 || partials_buf == nullptr) {
        dispatch_fused_k1();
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    // Small/medium N (512..8192): High-occupancy NW_CTA=4 (128 threads/CTA) Split-K partial buffer
    const int n_ctas = (n_tiles + 3) / 4; // 4 warps/CTA = 64 cols/CTA (avoids 16-blk/SM warp cap!)
    const int total_kt = w.in_features >> 4;
    const int target_ctas = get_hip_splitk_target_ctas(328, 4);
    int k_grid = 1;
    while (n_ctas * k_grid < target_ctas && k_grid < 16 && (total_kt / (k_grid * 2)) >= 4) {
        k_grid *= 2;
    }

    // Native-Linux pack / L: split-K and reduction in one kernel, which can then carry LoRA and residual update as its tail.
    // The splits are the same, and the partial sums are added in the same order, so the bits are the same.
    // Wave-84 Track A (NEFON_V4_W84_FUSED_M4=1): also fuse routed_up (768->3072) split-K + reduce for V4 M=4..6,
    // eliminating 16 wht128_reduce_out_svh_kernel launches/step with identical sum_in_order=true bit parity.
    static const bool w84_fused_m4 = []() {
        const char* s = hf::env::get("NEFON_V4_W84_FUSED_M4");
        return s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    const int b4_sk_max_m = exl3_b4_splitk_max_m();
    const bool w84_routed_up_fuse =
        w84_fused_m4 && M >= 4 && M <= b4_sk_max_m && w.in_features == 768 && w.out_features == 3072;
    if (k_grid > 1 && out_fp32 && M <= b4_sk_max_m && (any_order::lora_tail_enabled() || w84_routed_up_fuse) && (w.in_features & 127) == 0 && (w.out_features & 127) == 0 &&
        ((w.in_features >> 7) % k_grid) == 0 && n_blocks128 <= EXL3_SPLITK_MAX_BLK128) {
        const size_t smem = exl3_opt1_smem_x(M, w.in_features / k_grid, 8, true, k_grid);
        const size_t smem_cap_sk = exl3_splitk_lds_smem_cap(M, use_hip_dot2);
        if (smem <= smem_cap_sk) {
            const Exl3VerifyFfnW2Args a{w, const_cast<half*>(x_rot), partials_buf, y_f32, w.in_features, w.out_features, dim3(n_blocks128, k_grid), smem,
                                        k_grid, 8, M, nt, /*fused_reduce=*/true, use_hip_dot2, d_early_stop, exl3_splitk_bank_for_stream(stream), stream,
                                        /*sum_in_order=*/true};
            exl3_dispatch_bits_verify(w.bits, [&]<int B>() { submit_exl3_ffn_w2<B>(a); });
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }

    if (k_grid == 1) {
        dispatch_fused_k1();
    } else {
        auto launch_split_k = [&]<bool NT>() {
            if (M == 1 && (w.bits == 6 || w.bits == 8) && w.in_features >= 2048 && (n_tiles & 1) == 0 && k_grid == 16) {
                // Empirically 40% faster on M=1 out_proj/o_proj (4096->2048): NW_CTA=2 -> 1024 balanced CTAs!
                dim3 grid_nw2(n_tiles >> 1, k_grid);
                if (w.bits == 8) {
                    exl3_transposed_mma_fast_kernel<8, 2, true, true, true, NT><<<grid_nw2, 64, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, d_early_stop);
                } else {
                    exl3_transposed_mma_fast_kernel<6, 2, true, true, true, NT><<<grid_nw2, 64, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, d_early_stop);
                }
            } else {
                dim3 grid(n_ctas, k_grid);
                auto dispatch_sk = [&]<int B>() {
                    if (M == 1) {
                        exl3_transposed_mma_fast_kernel<B, 4, true, true, true, NT><<<grid, 128, 0, stream>>>(
                            x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, d_early_stop);
                    } else {
                        exl3_dispatch_hip_mcap_fast_m16(M, use_hip_dot2, dot2_m16, [&]<int MCAP>() {
                            exl3_transposed_mma_fast_kernel<B, 4, true, true, false, NT, MCAP><<<grid, 128, 0, stream>>>(
                                x_rot, w.trellis, w.svh, partials_buf, nullptr, M, w.in_features, w.out_features, k_grid, d_early_stop);
                        });
                    }
                };
                exl3_dispatch_bits_verify(w.bits, dispatch_sk);
            }
        };
        if (nt) launch_split_k.template operator()<true>();
        else    launch_split_k.template operator()<false>();
        // Spread small reductions across SMs (1 warp/CTA when <= 128 blocks -> 16 SMs instead of 2!)
        const int total_blks = M * n_blocks128;
        const int threads_red = (total_blks <= 128) ? 32 : 256;
        const int warps_cta   = threads_red >> 5;
        const int blks = (total_blks + warps_cta - 1) / warps_cta;
        if (out_fp32) {
            wht128_reduce_out_svh_kernel<true><<<blks, threads_red, 0, stream>>>(
                partials_buf, y_f32, nullptr, w.svh, M, w.out_features, k_grid, d_early_stop);
        } else {
            wht128_reduce_out_svh_kernel<false><<<blks, threads_red, 0, stream>>>(
                partials_buf, nullptr, y_f16, w.svh, M, w.out_features, k_grid, d_early_stop);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_linear_decode(
    const half* x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    launch_exl3_linear_decode_with_partials(
        x_rot, w, nullptr, y_f32, y_f16, M, stream,
        nefon_nontemporal_weight_loads(M, nt_override), d_early_stop);
}

void launch_exl3_linear_full_decode(
    const half* x,
    half* scratch_x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    const int32_t* d_early_stop
) {
    launch_wht128_in_f16(x, w.suh, scratch_x_rot, M, w.in_features, stream, d_early_stop);
    launch_exl3_linear_decode(scratch_x_rot, w, y_f32, y_f16, M, stream, -1, d_early_stop);
}


void launch_exl3_linear(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (M >= 32 && (w.in_features % 64 == 0) && (w.out_features % 128 == 0)) {
        launch_exl3_linear_prefill(x, scratch, w, y_f32, y_f16, M, stream);
        return;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(EXL3_MAX_DECODE_M) * w.in_features);
    // Up to k_grid=16 partials for small/medium/FFN N (16*16*24576*4 = 24 MiB < 32 MiB scratch)
    float* partials = (w.out_features <= 24576)
        ? sb.alloc_typed<float>(16ULL * static_cast<size_t>(EXL3_MAX_DECODE_M) * w.out_features)
        : nullptr;

    for (int off = 0; off < M; off += EXL3_MAX_DECODE_M) {
        int mb = std::min(EXL3_MAX_DECODE_M, M - off);
        const half* xm = x + static_cast<size_t>(off) * w.in_features;
        float* ym_f32 = y_f32 ? (y_f32 + static_cast<size_t>(off) * w.out_features) : nullptr;
        half*  ym_f16 = y_f16 ? (y_f16 + static_cast<size_t>(off) * w.out_features) : nullptr;
        launch_wht128_in_f16(xm, w.suh, x_rot, mb, w.in_features, stream, d_early_stop);
        launch_exl3_linear_decode_with_partials(
            x_rot, w, partials, ym_f32, ym_f16, mb, stream,
            nefon_nontemporal_weight_loads(mb, nt_override), d_early_stop);
    }
}

// Split-K fusion mode:
//   0 = legacy 3-kernel (wht_in + splitK + reduce)
//   1 = 2-kernel ZERO-ATOMIC (per-split LDS-WHT-in + splitK -> reduce)
//   2 = 1-kernel FULL FUSION (per-split LDS-WHT-in + splitK + deterministic last-CTA epilogue)
int exl3_fused_sk_mode() {
    static const int mode = []() {
        const char* s = hf::env::get("NEFON_EXL3_FUSED_SK");
        if (s && s[0] != '\0') return std::atoi(s);
        return 2; // Default 2: 1-kernel full fusion (per-split LDS-WHT-in + Split-K + last-CTA epilogue!)
    }();
    return mode;
}


static inline bool exl3_m4_nw4_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_M4_NW4");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return false;
    }();
    return en;
#else
    return false;
#endif
}

static inline bool exl3_m1_small_nw4_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_M1_SMALL_NW4");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return true;
    }();
    return en;
#else
    return false;
#endif
}

static inline int exl3_pick_m4_nw_cta(int base_n_ctas, int M, bool fused_reduce, bool dot2) {
    if (!fused_reduce) return 4;
    if (M == 1 && base_n_ctas <= 12 && exl3_m1_small_nw4_enabled()) return 4;
    if (M >= 2 && (M <= hf::exl3_dot2_m16::kLegacyMaxM || dot2) && exl3_m4_nw4_enabled()) {
        if (base_n_ctas <= 12 && M <= hf::exl3_dot2_m16::kLegacyMaxM) return 2;
        if (base_n_ctas <= 36) return 4;
    }
    return 8;
}

// W73-2: Opt-in full-wave split-K selector for N=3072 (base_ctas=24, nw_cta=8) on 96-CU gfx1100.
//   0 = legacy (default, unchanged)
//   1 = lift k_grid==6 (144 CTAs, 1.50w cliff) -> 8 (192 CTAs, 2.00w) when k_blocks%8==0,
//       else -> 12 (288 CTAs, 3.00w, matches M==1 silicon path) when k_blocks%12==0 (Patch-J intact!)
//   2 = same as 1, except k_blocks==12 picks k_grid=4 (96 CTAs, 1.00w) when smem fits
// Leaves k_blocks < 8 (e.g. routed_up K=768 -> k_blocks=6) untouched.
static inline int exl3_kgrid_fullwave_mode() {
    static const int mode = []() {
        const char* s = hf::env::get("NEFON_EXL3_KGRID_FULLWAVE");
        if (s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    return mode;
}

static inline int exl3_apply_kgrid_fullwave(
    int k_grid, int base_ctas, int k_blocks, int M, bool fused_reduce,
    int max_kg_mem, int env_target_override, int nw_cta, size_t smem_cap, int fullwave_mode
) {
    if (fullwave_mode <= 0 || env_target_override > 0) return k_grid;
    if (!fused_reduce || nw_cta != 8 || base_ctas != 24 || k_blocks < 8 || k_grid != 6) return k_grid;
    const auto fits_smem = [&](int kg) {
        if (smem_cap == 0) return true;
        const size_t sx = static_cast<size_t>(M) * static_cast<size_t>((k_blocks / kg) << 7) * sizeof(half);
        return sx <= smem_cap;
    };
    if ((k_blocks % 8) == 0 && 8 <= max_kg_mem && fits_smem(8)) {
        return 8;
    }
    if (fullwave_mode >= 2 && k_blocks == 12 && 4 <= max_kg_mem && fits_smem(4)) {
        return 4;
    }
    if ((k_blocks % 12) == 0 && 12 <= max_kg_mem && fits_smem(12)) {
        return 12;
    }
    return k_grid;
}

// W74 Track B: Opt-in full-wave + min_n_kt=32 split-K selector for 5-bit EXL3 (Dense/Shexp W1/W2 & DSA Q/O).
//   0 = legacy (default, unchanged)
//   1 = cap 576 CTAs (1.50w) -> 384 CTAs (1.00 exact wave) on Dense W1/W2 (N=12288/3072),
//       and lift n_kt=16 (384 CTAs) -> n_kt=32 (192 CTAs = 2.00w) on Shexp W1/W2 & DSA Q/O
//       while keeping Patch J (NW_CTA=8, OUT_FP32=true, FUSED_REDUCE=true, N=3072) 100% intact.
static inline bool exl3_5b_fullwave_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_5B_FULLWAVE");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return false;
    }();
    return en;
}

static inline int exl3_apply_5b_fullwave(
    int k_grid, int base_ctas, int k_blocks, int M, bool fused_reduce,
    int max_kg_mem, int env_target_override, int nw_cta, size_t smem_cap,
    int bits, bool enabled, bool m56_fast = false
) {
    if (!enabled || env_target_override > 0 || !fused_reduce || nw_cta != 8 || bits != 5 || M <= 0 || M > 8) {
        return k_grid;
    }
    const auto fits_smem = [&](int kg) {
        if (smem_cap == 0) return true;
        const size_t sx = static_cast<size_t>(M) * static_cast<size_t>((k_blocks / kg) << 7) * sizeof(half);
        return sx <= smem_cap;
    };
    const int cap = std::min({k_blocks, max_kg_mem, 32});
    // Rule 1: Eliminate 1.50-wave cliff (576 CTAs -> <= 384 CTAs = 1.00 exact wave).
    if (base_ctas * k_grid > 384) {
        int best = k_grid;
        for (int d = cap; d >= 2; --d) {
            if ((k_blocks % d) != 0) continue;
            if (base_ctas * d <= 384 && fits_smem(d)) { best = d; break; }
        }
        k_grid = best;
    }
    // Rule 2: Eliminate n_kt=16 over-splitting on 384-CTA Shexp/DSA 5b (384 -> 192 CTAs, kb_per >= 4).
    if (hf::m56::exl3_5b_fullwave_rule2_eligible(M, m56_fast) && k_blocks >= 16 && base_ctas * k_grid >= 288 && (k_blocks / k_grid) < 4) {
        for (int d = cap; d >= 2; --d) {
            if ((k_blocks % d) != 0) continue;
            if ((k_blocks / d) < 4) continue;
            if (base_ctas * d <= 384 && base_ctas * d != 144 && fits_smem(d)) return d;
        }
    }
    return k_grid;
}

// Shared wave-aware split-K grid selector for single-output linear and FFN fused kernels.
// Avoids k_grid == k_blocks (slice_K = 128 -> only 8 k-tiles/CTA, heavy atomic contention &
// starved prefetch pipeline) while keeping enough CTAs to saturate all CUs on large N / M > 1.
static inline int exl3_pick_fused_sk_kgrid(
    int base_ctas, int k_blocks, int M, bool fused_reduce, int max_kg_mem, int env_target_override,
    int nw_cta = 8, size_t smem_cap = 0, int bits = 0
) {
    if (fused_reduce && nw_cta < 8) {
        const int base8 = base_ctas / (8 / nw_cta);
        const bool small_or_short = (base8 <= 12) || (k_blocks <= 12);
        const int target_ctas = (env_target_override > 0)
            ? env_target_override
            : (small_or_short ? get_hip_splitk_target_ctas(256, 2)
                              : get_hip_splitk_target_ctas(384, 4));
        const int wave_kg_cap = (k_blocks >= 4) ? (k_blocks / 2) : k_blocks;
        return pick_exl3_kblk_divisor(
            base_ctas, k_blocks, target_ctas, std::min({32, max_kg_mem, wave_kg_cap}),
            /*no_overshoot=*/(env_target_override <= 0));
    }
    const bool favor_deeper_k =
        fused_reduce &&
        ((M == 1 && base_ctas <= 36 && k_blocks <= 32) ||
         (M > 1  && base_ctas <= 24 && k_blocks <= 24));
    const int target_ctas = (env_target_override > 0)
        ? env_target_override
        : (favor_deeper_k ? get_hip_splitk_target_ctas(256, 2)
                          : get_hip_splitk_target_ctas(576, 6));
    const int wave_kg_cap = (fused_reduce && k_blocks >= 12)
        ? ((k_blocks >= 16 && base_ctas >= 24 && base_ctas <= 36 && M == 1)
               ? (k_blocks / 4)
               : ((k_blocks == 12 && base_ctas <= 24 && M == 1 && exl3_m1_small_nw4_enabled())
                      ? k_blocks
                      : (k_blocks / 2)))
        : 32;
    int kg = pick_exl3_kblk_divisor(
        base_ctas, k_blocks, target_ctas, std::min({32, max_kg_mem, wave_kg_cap}));
    kg = exl3_apply_kgrid_fullwave(
        kg, base_ctas, k_blocks, M, fused_reduce, max_kg_mem,
        env_target_override, nw_cta, smem_cap, exl3_kgrid_fullwave_mode());
    return exl3_apply_5b_fullwave(
        kg, base_ctas, k_blocks, M, fused_reduce, max_kg_mem,
        env_target_override, nw_cta, smem_cap, bits, exl3_5b_fullwave_enabled(),
        hf::m56::m56_fast_path_enabled());
}

__global__ __launch_bounds__(256)
void wht128_in_single_f32_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ suh,
    half* __restrict__ x_rot,
    int M, int K,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int k_blocks = K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * k_blocks) return;

    const int m = warp_global / k_blocks;
    const int kb = warp_global - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = xv.x * __low2float(s0);
    float v1 = xv.y * __high2float(s0);
    float v2 = xv.z * __low2float(s1);
    float v3 = xv.w * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(m) * K + col) = out_v;
}

// W64-CliffB: Split-K dynamic LDS cap for s_x [M * slice_K] fp16.
// - M==1: 32 KiB (unchanged), M==2..4: 16 KiB (bit-identical to baseline).
// - M>=5 on HIP register-tiled dot2 (0 s_w static LDS, only 4 B s_is_last): raise to 32 KiB
//   (overridable via NEFON_EXL3_M58_SMEM_CAP in [16, 48] KiB) so slice_K=2048 fits 3-6 CTAs/WGP
//   on gfx1100's 128 KiB WGP LDS without falling back to the 3-kernel legacy path.
size_t exl3_splitk_lds_smem_cap(int M, bool use_hip_dot2) {
    if (M == 1) return 32768ULL;
#if defined(__HIP_PLATFORM_AMD__)
    if (M >= 5 && use_hip_dot2) {
        static const size_t cap = []() -> size_t {
            const char* s = hf::env::get("NEFON_EXL3_M58_SMEM_CAP");
            if (s && s[0] != '\0') {
                const int kb = std::clamp(std::atoi(s), 16, 48);
                return static_cast<size_t>(kb) * 1024ULL;
            }
            return 32768ULL;
        }();
        return M > 8 ? std::min(cap, hf::exl3_dot2_m16::kWideSplitKDynamicBytes) : cap;
    }
#endif
    (void)use_hip_dot2;
    return 16384ULL;
}


#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
namespace {

// W137-C / W140-D shared runtime gate (mode/cap/dot2 readiness). Identical predicate for both.
inline bool single_m12_ready(int m) noexcept {
    return m <= exl3_b4_splitk_max_m() && exl3_fused_sk_mode() == 2 &&
        exl3_dot2_mcap12_enabled() && exl3_dot2_m16::use_hip_dot2_for_m(
            exl3_hip_mmode(), m, exl3_trellis_verify_dot2_m16_enabled());
}

inline bool single_m12_aligned(const void* x, const void* y, const Exl3Linear& w,
                               const void* scratch) noexcept {
    const auto aligned = [](const void* p, uintptr_t mask) {
        return p && !(reinterpret_cast<uintptr_t>(p) & mask);
    };
    return aligned(x, 15) && aligned(y, 15) && aligned(w.trellis, 15) &&
        aligned(w.suh, 7) && aligned(w.svh, 7) && aligned(scratch, 15);
}

// Wave-142-E: the legacy decode split count `launch_exl3_linear_f32` would use for this
// (M, w) at M in [9,12] -- the split schedule the ordered kernel has to reproduce.  W137-C
// derives its grid from the power-of-two `decode_grid()` rule, which disagrees with this
// divisor rule for K = 768 (8 -> width 96 unplannable vs 6 -> width 128, 3 -> width 256),
// so the closure takes the legacy count as an input instead of re-deriving it.
inline int single_m12_legacy_kgrid(int m, const Exl3Linear& w) noexcept {
    const int n_blocks128 = w.out_features >> 7;
    const int k_blocks    = w.in_features >> 7;
    const bool fused_reduce = (exl3_fused_sk_mode() == 2) && (n_blocks128 <= EXL3_SPLITK_MAX_BLK128);
    static const int env_target_ctas = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(
        exl3_hip_mmode(), m, exl3_trellis_verify_dot2_m16_enabled());
    const int nw_cta    = exl3_pick_m4_nw_cta(n_blocks128, m, fused_reduce, use_hip_dot2);
    const int base_ctas = (w.out_features >> 4) / nw_cta;
    const int max_kg_mem = std::max(1, static_cast<int>(
        (16ULL << 20) / (static_cast<size_t>(m) * static_cast<size_t>(w.out_features) * sizeof(float))));
    const size_t cap = exl3_splitk_lds_smem_cap(m, use_hip_dot2);
    int k_grid = exl3_pick_fused_sk_kgrid(
        base_ctas, k_blocks, m, fused_reduce, max_kg_mem, env_target_ctas, nw_cta, cap, w.bits);
    k_grid = exl3_bump_kgrid_for_smem(k_grid, k_blocks, m, std::min(32, max_kg_mem), cap);
    return k_grid;
}

// Wave-142-E: the `routed_up` no_plan closure.  Gate OFF returns an empty plan, so the
// caller is byte-for-byte the 5c32991 path.
inline hf::nemochonk::w137c::Plan single_m12_closure_plan(int m, const Exl3Linear& w, size_t bytes,
                                                          bool aligned, bool ready) {
    if (!hf::nemochonk::w142e::enabled() ||
        !hf::nemochonk::w142e::closure_shape_ok(w.out_features, w.in_features)) {
        return {};
    }
    const size_t cap = exl3_splitk_lds_smem_cap(m, true);
    const auto p = hf::nemochonk::w142e::plan_closure(
        m, w.out_features, w.in_features, w.bits, single_m12_legacy_kgrid(m, w), cap, bytes, aligned, ready);
    return p;
}

// Shared planner. Gate OFF is byte-for-byte the W137-C solve() call; gate ON widens the
// (N, K) whitelist through w140d::extra_shape_ok while every other gate stays shared.
inline hf::nemochonk::w137c::Plan single_m12_plan(int m, const Exl3Linear& w, size_t bytes,
                                                  bool aligned, bool ready) {
    const int n = w.out_features, k = w.in_features;
    const int target = get_hip_splitk_target_ctas(328, 4);
    const size_t cap = exl3_splitk_lds_smem_cap(m, true);
    hf::nemochonk::w137c::Plan p;
    if (hf::nemochonk::w140d::enabled()) {
        p = hf::nemochonk::w140d::solve_single_expand(m, n, k, w.bits, target, cap, bytes, aligned, ready);
    } else {
        p = hf::nemochonk::w137c::solve(m, n, k, w.bits, target, cap, bytes, aligned, ready);
    }
    if (p.grid == 0) p = single_m12_closure_plan(m, w, bytes, aligned, ready);
    return p;
}

// The existing LoRA-tail path already folds the separate reduce for whole WHT slices.
inline bool single_m12_folded(int m, int k, const hf::nemochonk::w137c::Plan& p) noexcept {
    return any_order::lora_tail_enabled() && (k / 128) % p.grid == 0 &&
        exl3_opt1_smem_x(m, k / p.grid, 8, true, p.grid) <= exl3_splitk_lds_smem_cap(m, true);
}

// Scratch cap the multi-output launcher assumes (ScratchBumpAllocator budget in
// launch_exl3_multi_linear_f32); the ordered kernel needs far less (k_grid * M * N floats).
constexpr size_t kMultiScratchCap = 32ULL << 20;

} // namespace

// Ordered 1-launch kernel (W137-C template, HIP_M_CAP=12) for a precomputed plan.  Never
// re-solves, so a plan that passed the planner cannot fail here.
bool nemochonk::w140d::launch_single_m12_ordered(const hf::nemochonk::w137c::Plan& p,
                                                 const float* x, void* scratch, const Exl3Linear& w,
                                                 float* y, int m, cudaStream_t stream, int nt_override,
                                                 const int32_t* d_early_stop) {
    const int n = w.out_features, k = w.in_features;
    const dim3 grid(n / 128, p.grid, p.row_groups);
    const int bank = exl3_splitk_bank_for_stream(stream);
    const bool nt = nefon_nontemporal_weight_loads(m, nt_override);
    // Wave-141-E: the ordered kernel can carry the Patch-J residual tail exactly like the
    // M <= 8 decode path (`wide_res_rows::arrive_and_run`, compiled behind `HAS_TAIL`).  The
    // tail is inert while `WideResTail::arrivals == nullptr`, so passing `WideResTail{}` below
    // is bit-identical to `HAS_TAIL = false`; the graph pass patches `arrivals` on capture.
    const bool tail_ok = hf::nemochonk::w141e::ordered_tail_dispatch(
        hf::nemochonk::w141e::OrderedTailQuery{m, n, k, p.row_groups, w.bits,
                                               hf::nemochonk::w141e::add_to_y_possible(),
                                               exl3_splitk_tail_fusion_enabled(),
                                               hf::nemochonk::w141e::enabled()});
    exl3_dispatch_bits_verify(w.bits, [&]<int B>() {
        // W137-C: B in [2, 6].  Wave-140-D: + B == 8 (gate-only plans: solve() accepts 8 bpw
        // solely for extra shapes, so the gate-OFF dispatch set is unchanged).
        if constexpr ((B >= 2 && B <= 6) || B == 8) {
            auto launch = [&]<bool NT>() {
                if constexpr (hf::nemochonk::w141e::ordered_tail_bits(B)) {
                    if (tail_ok) {
                        exl3_splitk_f32_lds_kernel<B, 8, true, false, NT, true, false, false,
                            -exl3_dot2_m16::kMcap12, true, false><<<grid, 256, p.lds, stream>>>(
                                x, nullptr, w.trellis, w.suh, w.svh, static_cast<float*>(scratch),
                                y, nullptr, nullptr, 0.f, m, k, n, p.grid, d_early_stop, bank,
                                WideResTail{}, LoraTail{});
                        return;
                    }
                }
                exl3_splitk_f32_lds_kernel<B, 8, true, false, NT, true, false, false,
                    -exl3_dot2_m16::kMcap12, false, false><<<grid, 256, p.lds, stream>>>(
                        x, nullptr, w.trellis, w.suh, w.svh, static_cast<float*>(scratch),
                        y, nullptr, nullptr, 0.f, m, k, n, p.grid, d_early_stop, bank);
            };
            if (nt) launch.template operator()<true>();
            else launch.template operator()<false>();
        }
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());
    const bool folded = single_m12_folded(m, k, p);
    hf::nemochonk::w137c::b4_exl3_single_m12_fused_calls.fetch_add(1, std::memory_order_relaxed);
    hf::nemochonk::w137c::b4_exl3_single_m12_launches_saved.fetch_add(folded ? 1 : 2, std::memory_order_relaxed);
    if (hf::nemochonk::w140d::enabled()) {
        hf::nemochonk::w140d::note_single_expand(n, k, folded ? 1 : 2);
    }
    return true;
}

bool nemochonk::w137c::try_single_m12(const float* x, void* scratch, size_t bytes,
                                      const Exl3Linear& w, float* y, int m,
                                      cudaStream_t stream, int nt_override,
                                      const int32_t* d_early_stop) {
    const bool ready = single_m12_ready(m);
    if (!ready) {
        record_fallback(b4_exl3_single_m12_fallback_reasons.not_ready);
        return false;
    }
    const int n = w.out_features, k = w.in_features;
    const Plan p = single_m12_plan(m, w, bytes, single_m12_aligned(x, y, w, scratch), ready);
    if (!p.grid) {
        record_fallback(b4_exl3_single_m12_fallback_reasons.no_plan);
        // Wave-140-D forensics (gate ON only): which (N, K) keeps missing the ordered path.
        if (hf::nemochonk::w140d::enabled()) hf::nemochonk::w140d::note_no_plan(n, k);
        // Wave-142-E (gate ON only): the closure candidate still could not be planned.
        if (hf::nemochonk::w142e::enabled() && hf::nemochonk::w142e::closure_shape_ok(n, k)) {
            hf::nemochonk::w142e::note_closure_reject();
        }
        return false;
    }
    // Wave-142-E: the routed_up closure served this call on the ordered kernel with the
    // legacy divisor split count (1 launch instead of WHT-in + prefill split-K + reduce).
    if (hf::nemochonk::w142e::enabled() && hf::nemochonk::w142e::closure_shape_ok(n, k)) {
        hf::nemochonk::w142e::note_closure(
            static_cast<std::uint64_t>(hf::nemochonk::w142e::closure_legacy_launches(n, k) - 1));
    }
    return nemochonk::w140d::launch_single_m12_ordered(p, x, scratch, w, y, m, stream, nt_override, d_early_stop);
}

// Wave-140-D Pillar 2: mixed-(bits, K) multi-output bundle at M in [9, 12].  The legacy
// path partitions it into uniform sub-bundles (unchanged recursion) and singletons
// (WHT-in + split-K + reduce = 3 launches, or 2 with the LoRA-tail fold).  Each singleton
// is routed through the ordered 1-launch kernel with the legacy decode split rule, so the
// partial sums and their in-order reduction are bit-identical (0-ULP, as W137-C).
bool nemochonk::w140d::try_multi_mixed_collapse(const float* x_f32, void* scratch,
                                                 const Exl3MultiProj6& spec, int M,
                                                 cudaStream_t stream, int nt_override,
                                                 const int32_t* d_early_stop) {
    namespace w140 = hf::nemochonk::w140d;
    if (!w140::enabled() || !hf::nemochonk::w137c::enabled()) return false;
    if (spec.count < 2 || spec.count > 4 || !exl3_dot2_m16::mcap12_band(M)) return false;
    // NEFON_EXL3_MULTI_LDS_WHT=1: the legacy singleton already takes the (non-ordered)
    // 1-launch launch_exl3_linear_f32 path; collapsing would alter bits -> keep legacy.
    static const bool env_multi_lds_wht = [] {
        const char* s = hf::env::get("NEFON_EXL3_MULTI_LDS_WHT");
        return s && s[0] != '\0' && s[0] != '0';
    }();
    if (env_multi_lds_wht) return false;
    int bits[4] = {0, 0, 0, 0}, kin[4] = {0, 0, 0, 0};
    for (int i = 0; i < spec.count; ++i) {
        // Ordered kernel is FP32-out only; FP16 outputs / non-EXL3 members stay on legacy.
        if (!spec.w[i] || !spec.y_f32[i] || spec.y_f16[i]) return false;
        bits[i] = spec.w[i]->bits;
        kin[i] = spec.w[i]->in_features;
    }
    if (w140::uniform_bundle(bits, kin, spec.count)) return false; // already 1 launch (mode-2 fusion)
    w140::Group groups[4];
    const int ng = w140::plan_partition(bits, kin, spec.count, groups);
    const bool ready = single_m12_ready(M);
    // Phase 1: every singleton must be plannable before anything is launched.
    hf::nemochonk::w137c::Plan plans[4];
    bool ok = ready;
    for (int g = 0; g < ng && ok; ++g) {
        if (groups[g].count != 1) continue;
        const int i = groups[g].idx[0];
        const Exl3Linear& w = *spec.w[i];
        const int stride = spec.y_row_stride[i];
        if (stride != 0 && stride != w.out_features) { ok = false; break; }
        plans[g] = single_m12_plan(M, w, kMultiScratchCap,
                                   single_m12_aligned(x_f32, spec.y_f32[i], w, scratch), ready);
        ok = plans[g].grid != 0;
    }
    if (!ok) {
        w140::note_multi_fallback();
        return false;
    }
    // Phase 2: dispatch in the legacy partition order (sub-bundles with identical arguments).
    int saved_total = 0;
    for (int g = 0; g < ng; ++g) {
        if (groups[g].count >= 2) {
            Exl3MultiProj6 sub{};
            for (int c = 0; c < groups[g].count; ++c) {
                const int i = groups[g].idx[c];
                sub.w[c]            = spec.w[i];
                sub.y_f32[c]        = spec.y_f32[i];
                sub.y_f16[c]        = spec.y_f16[i];
                sub.y_row_stride[c] = spec.y_row_stride[i];
            }
            sub.count = groups[g].count;
            launch_exl3_multi_linear_f32(x_f32, scratch, sub, M, stream, nt_override, d_early_stop);
        } else {
            const int i = groups[g].idx[0];
            const int n = spec.w[i]->out_features, k = spec.w[i]->in_features;
            launch_single_m12_ordered(plans[g], x_f32, scratch, *spec.w[i], spec.y_f32[i], M,
                                      stream, nt_override, d_early_stop);
            saved_total += w140::legacy_singleton_launches(n, k, single_m12_folded(M, k, plans[g])) - 1;
        }
    }
    w140::note_multi_collapse(saved_total);
    return true;
}

// ============================================================================
// Wave-143-F: Elastic-16 (M in [13, 16]) row-group-joined HAS_TAIL kernel.
// Exact 18-arg Exl3SplitkKernelArgs ABI (tail@112, lora@240, sizeof==360).
// Every row group holds rows_per_group <= 8 rows (`HIP_M_CAP = 8`), so LDS stays
// <= 24 KiB <= 32,256 B and register pressure matches the 0/0-spill M<=8 path.
// For `tail.arrivals != nullptr`, a disjoint row-group join counter at
// `g_exl3_splitk_done[bank][gridDim.z * (N>>7) + blk128]` reduces all row groups
// to EXACTLY `N>>7` (24 for N=3072) arrivals into `wide_res_rows::arrive_and_run`,
// preserving 100% compatibility with `graph_tail_fusion.hpp::tb.total`.
// ============================================================================
template <int K_BITS, bool NT>
__global__ __launch_bounds__(256)
void exl3_splitk_f32_lds_m16_tail_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ /*x_rot_in*/,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    float* __restrict__ partials,
    float* __restrict__ y_f32,
    half* __restrict__ /*y_f16*/,
    const half* __restrict__ /*w2_suh*/,
    float /*clamp_scale*/,
    int M, int K, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0,
    WideResTail tail = {},
    LoraTail /*lora*/ = {}
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    static_assert(K_BITS == 4 || K_BITS == 5 || K_BITS == 6 || K_BITS == 8,
                  "exl3_splitk_f32_lds_m16_tail_kernel supports K_BITS in {4,5,6,8}");
    constexpr int NW_CTA = 8;
    constexpr int HIP_M_CAP = hf::nemochonk::w143f::kMaxRowCap; // 8
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int num_rg = static_cast<int>(gridDim.z);
    const int rows = (M + num_rg - 1) / num_rg;
    const int first = static_cast<int>(blockIdx.z) * rows;
    if (first >= M) return;
    x_f32 += static_cast<size_t>(first) * static_cast<size_t>(K);
    y_f32 += static_cast<size_t>(first) * static_cast<size_t>(N);
    partials += static_cast<size_t>(first) * static_cast<size_t>(N) * static_cast<size_t>(k_grid);
    M = min(rows, M - first);

    extern __shared__ half s_x[];
    const int cta_x   = blockIdx.x;
    const int ks      = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile  = cta_x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int width    = K / k_grid;
    const int kb_per   = (width + 127) >> 7;
    const int kb_start = (ks * width) >> 7;
    const int slice_K  = kb_per << 7;
    const int k_start  = (ks * width) >> 4;
    const int k_end    = k_start + (width >> 4);

    const int total_in_blks = M * kb_per;
    for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
        const int m     = idx / kb_per;
        const int lkb   = idx - m * kb_per;
        const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
        const int l_col = (lkb << 7) + (lane_id << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
        const uint2 sv  = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
        const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = xf.x * __low2float(s0);
        float v1 = xf.y * __high2float(s0);
        float v2 = xf.z * __low2float(s1);
        float v3 = xf.w * __high2float(s1);
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) = ov;
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const int n_kt_slice = k_end - k_start;
    Exl3HipPrefetch0<K_BITS> pre0{};
    if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0   = tid_in_g * 2;
    const int bias     = (ks * width) & 127;
    const uint32_t* x_base_u32 = reinterpret_cast<const uint32_t*>(s_x + bias + k_off0);

    float rd0[HIP_M_CAP], rd2[HIP_M_CAP];
    #pragma unroll
    for (int r = 0; r < HIP_M_CAP; ++r) { rd0[r] = 0.0f; rd2[r] = 0.0f; }
    Exl3HipLoops::exl3_hip_dot2_mcap_loop_pre<K_BITS, NT, true, HIP_M_CAP>(
        tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
        M, 0, n_kt_slice, lane_id, m5, m6, pre0, rd0, rd2);

    if (tid_in_g == 0) {
        float* dst_ks = partials + static_cast<size_t>(ks) * M * N + (n_tile << 4);
        #pragma unroll
        for (int r = 0; r < HIP_M_CAP; ++r) {
            if (r < M) {
                dst_ks[static_cast<size_t>(r) * N + group_id]     = rd0[r];
                dst_ks[static_cast<size_t>(r) * N + group_id + 8] = rd2[r];
            }
        }
    }

    const int blk128 = cta_x;
    __syncthreads();
    __shared__ int s_is_last;
    if (k_grid == 1) {
        if (threadIdx.x == 0) s_is_last = 1;
    } else if (threadIdx.x == 0) {
        const int counter = blk128 + static_cast<int>(blockIdx.z) * (N >> 7);
        s_is_last = exl3_splitk_arrive_last(counter, k_grid, done_bank);
    }
    exl3_lds_sync();
    if (!s_is_last) return;
    exl3_epilogue_acquire_fence();

    const int col = (blk128 << 7) + (lane_id << 2);
    const size_t ks_stride = static_cast<size_t>(M) * N;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);

    for (int m = warp_id; m < M; m += NW_CTA) {
        const size_t base = static_cast<size_t>(m) * N + col;
        const float* pp = partials + base;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        int k = 0;
        for (; k + 3 < k_grid; k += 4) {
            const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * ks_stride);
            const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * ks_stride);
            const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * ks_stride);
            const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * ks_stride);
            // Strictly in-order split-K sum (0-ULP vs wht128_reduce_out_svh_kernel).
            v0 += p0v.x; v0 += p1v.x; v0 += p2v.x; v0 += p3v.x;
            v1 += p0v.y; v1 += p1v.y; v1 += p2v.y; v1 += p3v.y;
            v2 += p0v.z; v2 += p1v.z; v2 += p2v.z; v2 += p3v.z;
            v3 += p0v.w; v3 += p1v.w; v3 += p2v.w; v3 += p3v.w;
        }
        for (; k < k_grid; ++k) {
            const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * ks_stride);
            v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
        *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0, v1, v2, v3);
    }

    if (tail.arrivals) {
        __syncthreads();
        __shared__ int s_rg_last;
        if (num_rg == 1) {
            if (threadIdx.x == 0) s_rg_last = 1;
        } else if (threadIdx.x == 0) {
            const int rg_counter = hf::nemochonk::w143f::tail_join_counter_slot(N, num_rg, blk128);
            s_rg_last = exl3_splitk_arrive_last(rg_counter, num_rg, done_bank);
        }
        exl3_lds_sync();
        if (s_rg_last) {
            exl3_epilogue_acquire_fence();
            wide_res_rows::arrive_and_run(lora_rows::late_arg(tail, offsetof(Exl3SplitkKernelArgs, tail)));
        }
    }
}

namespace nemochonk::w143f_cu {

bool launch_single_m16_ordered(const hf::nemochonk::w143f::Plan& p,
                                      const float* x, void* scratch, const Exl3Linear& w,
                                      float* y, int m, cudaStream_t stream, int nt_override,
                                      const int32_t* d_early_stop) {
    namespace w143 = hf::nemochonk::w143f;
    if (!w143::enabled() || p.grid <= 0 || !w143::m16_band(m)) return false;
    const int n = w.out_features, k = w.in_features;
    if (!w143::rg_join_counters_ok(n, p.row_groups, EXL3_SPLITK_MAX_BLK128)) return false;
    const dim3 grid(n / 128, p.grid, p.row_groups);
    const int bank = exl3_splitk_bank_for_stream(stream);
    const bool nt = nefon_nontemporal_weight_loads(m, nt_override);
    const bool tail_ok = w143::ordered_tail_m16_dispatch(
        w143::TailM16Query{m, n, k, p.row_groups, w.bits,
                           hf::nemochonk::w141e::add_to_y_possible(),
                           exl3_splitk_tail_fusion_enabled(),
                           w143::enabled()});
    bool used_tail = false;
    exl3_dispatch_bits_verify(w.bits, [&]<int B>() {
        if constexpr ((B >= 2 && B <= 6) || B == 8) {
            auto launch = [&]<bool NT>() {
                if constexpr (hf::nemochonk::w141e::ordered_tail_bits(B)) {
                    if (tail_ok) {
                        exl3_splitk_f32_lds_m16_tail_kernel<B, NT><<<grid, 256, p.lds, stream>>>(
                            x, nullptr, w.trellis, w.suh, w.svh, static_cast<float*>(scratch),
                            y, nullptr, nullptr, 0.f, m, k, n, p.grid, d_early_stop, bank,
                            WideResTail{}, LoraTail{});
                        used_tail = true;
                        return;
                    }
                }
                // Reuse existing 0/0-spill CAP_MODE=-12, HAS_TAIL=false kernel (rows_per_group<=8<=12).
                exl3_splitk_f32_lds_kernel<B, 8, true, false, NT, true, false, false,
                    -exl3_dot2_m16::kMcap12, false, false><<<grid, 256, p.lds, stream>>>(
                        x, nullptr, w.trellis, w.suh, w.svh, static_cast<float*>(scratch),
                        y, nullptr, nullptr, 0.f, m, k, n, p.grid, d_early_stop, bank);
            };
            if (nt) launch.template operator()<true>();
            else launch.template operator()<false>();
        }
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());
    const bool folded = any_order::lora_tail_enabled() && (k / 128) % p.grid == 0 &&
        exl3_opt1_smem_x(m, k / p.grid, 8, true, p.grid) <= exl3_splitk_lds_smem_cap(m, true);
    const std::uint64_t saved =
        static_cast<std::uint64_t>(w143::legacy_single_launches(n, k, folded, true) - 1);
    w143::note_fused_call(saved, used_tail, p.routed_up);
    return true;
}

bool try_single_m16(const float* x, void* scratch, size_t bytes,
                           const Exl3Linear& w, float* y, int m,
                           cudaStream_t stream, int nt_override,
                           const int32_t* d_early_stop) {
    namespace w143 = hf::nemochonk::w143f;
    if (!w143::enabled()) return false;
    if (!w143::m16_band(m)) return false;
    const bool ready = single_m12_ready(m);
    if (!ready) {
        w143::note_fallback(false);
        return false;
    }
    const int n = w.out_features, k = w.in_features;
    const int target = get_hip_splitk_target_ctas(328, 4);
    const size_t cap = exl3_splitk_lds_smem_cap(m, true);
    const int ru_grid = w143::is_routed_up(n, k) ? single_m12_legacy_kgrid(m, w) : 0;
    const w143::Plan p = w143::solve_m16(
        m, n, k, w.bits, target, cap, bytes, single_m12_aligned(x, y, w, scratch), ready, ru_grid);
    if (p.grid == 0) {
        w143::note_fallback(true);
        return false;
    }
    return launch_single_m16_ordered(p, x, scratch, w, y, m, stream, nt_override, d_early_stop);
}

}  // namespace nemochonk::w143f_cu
#endif

void launch_exl3_linear_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (M <= 0 || w.in_features <= 0 || w.out_features <= 0) return;
    const int sk_mode = exl3_fused_sk_mode();
    const int n_blocks128 = w.out_features >> 7;
    const int k_blocks    = w.in_features >> 7;
    const bool out_fp32   = (y_f32 != nullptr && y_f16 == nullptr);
    const bool nt         = nefon_nontemporal_weight_loads(M, nt_override);

    // Large N (lm_head 262K -> 2048 CTAs) or M > EXL3_MAX_DECODE_M or mode 0 -> existing fast path
    if (M > EXL3_MAX_DECODE_M || n_blocks128 >= 256 || sk_mode == 0) {
        Exl3MultiProj6 spec{};
        spec.count = 1;
        spec.w[0] = &w;
        spec.y_f32[0] = y_f32;
        spec.y_f16[0] = y_f16;
        if (M <= EXL3_MAX_DECODE_M && n_blocks128 >= 256) {
            // Fast LM-head path: WHT-in + k_grid=1 fused kernel (788 GB/s with NT loads on >=128K vocab!)
            const bool lm_nt = (nt_override >= 0) ? nt : (nt || (n_blocks128 >= 1024));
            ScratchBumpAllocator sb(scratch, 32ULL << 20);
            auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
            const int in_warps = M * k_blocks;
            if (in_warps <= 64) wht128_in_single_f32_kernel<<<in_warps, 32, 0, stream>>>(x_f32, w.suh, x_rot, M, w.in_features, d_early_stop);
            else                wht128_in_single_f32_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(x_f32, w.suh, x_rot, M, w.in_features, d_early_stop);
            launch_exl3_linear_decode_with_partials(x_rot, w, nullptr, y_f32, y_f16, M, stream, lm_nt, d_early_stop);
            return;
        }
        launch_exl3_multi_linear_f32(x_f32, scratch, spec, M, stream, nt_override, d_early_stop);
        return;
    }

    const bool fused_reduce = (sk_mode == 2) && (n_blocks128 <= EXL3_SPLITK_MAX_BLK128);
    static const int env_target_ctas = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(
        exl3_hip_mmode(), M, exl3_trellis_verify_dot2_m16_enabled());
    const int nw_cta        = exl3_pick_m4_nw_cta(n_blocks128, M, fused_reduce, use_hip_dot2);
    const int base_ctas     = (w.out_features >> 4) / nw_cta;
    const int max_kg_mem    = std::max(1, static_cast<int>(
        (16ULL << 20) / (static_cast<size_t>(M) * static_cast<size_t>(w.out_features) * sizeof(float))));
    const size_t smem_cap   = exl3_splitk_lds_smem_cap(M, use_hip_dot2);
    int k_grid              = exl3_pick_fused_sk_kgrid(
        base_ctas, k_blocks, M, fused_reduce, max_kg_mem, env_target_ctas, nw_cta, smem_cap, w.bits);
    k_grid                  = exl3_bump_kgrid_for_smem(
        k_grid, k_blocks, M, std::min(32, max_kg_mem), smem_cap);
    const int slice_K       = (k_blocks / k_grid) << 7;
    const size_t smem_x     = exl3_opt1_smem_x(M, slice_K, nw_cta, fused_reduce, k_grid);

    if (smem_x > smem_cap || k_grid == 1) {
        // Fallback when slice_K doesn't fit LDS or k_grid == 1
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
        float* partials = (w.out_features <= 24576)
            ? sb.alloc_typed<float>(16ULL * static_cast<size_t>(M) * w.out_features)
            : nullptr;
        const int in_warps = M * k_blocks;
        if (in_warps <= 64) wht128_in_single_f32_kernel<<<in_warps, 32, 0, stream>>>(x_f32, w.suh, x_rot, M, w.in_features, d_early_stop);
        else                wht128_in_single_f32_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(x_f32, w.suh, x_rot, M, w.in_features, d_early_stop);
        launch_exl3_linear_decode_with_partials(x_rot, w, partials, y_f32, y_f16, M, stream, nt, d_early_stop);
        return;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* partials = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * w.out_features);
    dim3 grid(base_ctas, k_grid);

    const int done_bank = exl3_splitk_bank_for_stream(stream);
    const Exl3VerifyLinearArgs args_linear{w, x_f32, y_f32, y_f16, partials, grid, smem_x, k_grid, nw_cta, out_fp32, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream};
    exl3_dispatch_bits_verify(w.bits, [&]<int B>() {
        submit_exl3_linear<B>(args_linear);
    });

    if (!fused_reduce) {
        const int total_blks = M * n_blocks128;
        const int threads_red = (total_blks <= 128) ? 32 : 256;
        const int warps_cta   = threads_red >> 5;
        const int blks = (total_blks + warps_cta - 1) / warps_cta;
        if (out_fp32) wht128_reduce_out_svh_kernel<true> <<<blks, threads_red, 0, stream>>>(partials, y_f32, nullptr, w.svh, M, w.out_features, k_grid, d_early_stop);
        else          wht128_reduce_out_svh_kernel<false><<<blks, threads_red, 0, stream>>>(partials, nullptr, y_f16, w.svh, M, w.out_features, k_grid, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2b. W37-3 (F4 Step A): Fused RMSNorm + suh + LDS-WHT-128 + EXL3 Split-K Decode
//     Fuses routed_norm (L=768) into routed_up (N=3072, K=768, 8-bit) prologue:
//     - Exact FP32 sum-of-squares reduction order matching rmsnorm_f32_kernel (NW_CTA=8).
//     - Does NOT mutate x_in_f32.
//     - When scratch == nullptr (USE_SPLITK=false): k_grid=1, ZERO partials VRAM, ZERO atomics.
//     - When scratch != nullptr (USE_SPLITK=true):  full split-K across K/128 slices with last-CTA epilogue.
// ============================================================================
template <int K_BITS, bool M_EQ_1, bool NT, bool USE_SPLITK>
__global__ __launch_bounds__(256)
void exl3_rmsnorm_splitk_f32_lds_kernel(
    const float* __restrict__ x_in_f32,   // [M, K] unnormalized input (never mutated)
    const float* __restrict__ norm_w_f32, // [K] RMSNorm gamma
    float eps,
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS]
    const half* __restrict__ suh,         // [K] fp16
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ partials,         // [k_grid, M, N] when USE_SPLITK
    float* __restrict__ y_f32,            // [M, N]
    int M, int K, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [M * slice_K] half; aliases s_out[128] float when !USE_SPLITK
    constexpr int NW_CTA = 8;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const int cta_x   = blockIdx.x;
    const int ks      = USE_SPLITK ? blockIdx.y : 0;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_tile  = cta_x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    __shared__ float s_red[NW_CTA];
    __shared__ float s_inv_rms[EXL3_MAX_DECODE_M];
    const int m_cnt = M_EQ_1 ? 1 : M;
    for (int m = 0; m < m_cnt; ++m) {
        const float* src = x_in_f32 + static_cast<size_t>(m) * K;
        float sq = 0.0f;
        for (int d = tid; d < K; d += 256) {
            const float v = src[d];
            sq = fmaf(v, v, sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        if (lane_id == 0) s_red[warp_id] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < NW_CTA; ++i) tot += s_red[i];
            s_inv_rms[m] = rsqrtf(tot / static_cast<float>(K) + eps);
        }
        __syncthreads();
    }

    const int k_blocks_total = K >> 7;
    const int kb_per   = USE_SPLITK ? (k_blocks_total / k_grid) : k_blocks_total;
    const int kb_start = ks * kb_per;
    const int slice_K  = kb_per << 7;
    const int k_start  = kb_start << 3;
    const int k_end    = k_start + (kb_per << 3);

    const int total_in_blks = m_cnt * kb_per;
    for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
        const int m     = M_EQ_1 ? 0 : (idx / kb_per);
        const int lkb   = M_EQ_1 ? idx : (idx - m * kb_per);
        const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
        const int l_col = (lkb << 7) + (lane_id << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_in_f32 + static_cast<size_t>(m) * K + g_col);
        const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w_f32 + g_col));
        const uint2  sv = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
        const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float  inv = s_inv_rms[m];
        float v0 = (xf.x * inv * nw.x) * __low2float(s0);
        float v1 = (xf.y * inv * nw.y) * __high2float(s0);
        float v2 = (xf.z * inv * nw.z) * __low2float(s1);
        float v3 = (xf.w * inv * nw.w) * __high2float(s1);
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) = ov;
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const int n_kt_slice = k_end - k_start;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipPrefetch0<K_BITS> pre0{};
    if constexpr (M_EQ_1) {
        if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
    }
#endif
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0   = tid_in_g * 2;

    if constexpr (M_EQ_1) {
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(s_x + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        Exl3HipLoops::exl3_hip_dot2_m1_loop_pre<K_BITS, NT, true>(
            tile_ptr, kt_stride_u32, x_ptr0, 0, n_kt_slice, lane_id, m5, m6, pre0, d0, d2);
        (void)d1; (void)d3;
#else
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < n_kt_slice; ++kt) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
            else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
            const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
#endif
        if constexpr (!USE_SPLITK) {
            __syncthreads();
            float* s_out = reinterpret_cast<float*>(s_x);
            if (tid_in_g == 0) {
                s_out[(warp_id << 4) + group_id]     = d0;
                s_out[(warp_id << 4) + group_id + 8] = d2;
            }
            __syncthreads();
            if (warp_id == 0) {
                const int col = (cta_x << 7) + (lane_id << 2);
                const float4 fv = *reinterpret_cast<const float4*>(s_out + (lane_id << 2));
                float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                *reinterpret_cast<float4*>(y_f32 + col) = make_float4(
                    v0 * __low2float(s0), v1 * __high2float(s0),
                    v2 * __low2float(s1), v3 * __high2float(s1));
            }
            return;
        } else {
            if (tid_in_g == 0) {
                float* dst_ks = partials + static_cast<size_t>(ks) * N + (n_tile << 4);
                dst_ks[group_id]     = d0;
                dst_ks[group_id + 8] = d2;
            }
        }
    } else {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[NW_CTA][(K_BITS == 4) ? 4 : 2][16][12];
#endif
        const int wcol = lane_id & 15;
        const int whi  = lane_id >> 4;
        const bool valid_w = (wcol < M);
        const half* x_wptr = valid_w ? (s_x + static_cast<size_t>(wcol) * slice_K) : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        Exl3HipLoops::exl3_hip_wmma_m2p_loop<K_BITS, NT>(
            tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, n_kt_slice, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
            s_w[warp_id],
#endif
            wacc);
        if constexpr (!USE_SPLITK) {
            const int col = (cta_x << 7) + (lane_id << 2);
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
            float* s_out = reinterpret_cast<float*>(s_x);
            for (int m = 0; m < M; ++m) {
                __syncthreads();
                if (wcol == m) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_out[(warp_id << 4) + wmma_acc_row(j, whi)] = wacc[j];
                }
                __syncthreads();
                if (warp_id == 0) {
                    const float4 fv = *reinterpret_cast<const float4*>(s_out + (lane_id << 2));
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + col) =
                        make_float4(v0 * sf0, v1 * sf1, v2 * sf2, v3 * sf3);
                }
            }
            return;
        } else {
            if (valid_w) {
                float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * N + (n_tile << 4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
            }
        }
#else
        const bool valid_b = (group_id < M);
        const half* x_tok = valid_b ? (s_x + static_cast<size_t>(group_id) * slice_K) : s_x;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int kt = 0; kt < n_kt_slice; ++kt) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
            else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
            const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        if constexpr (!USE_SPLITK) {
            const int col = (cta_x << 7) + (lane_id << 2);
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
            float* s_out = reinterpret_cast<float*>(s_x);
            for (int m = 0; m < M; ++m) {
                __syncthreads();
                if (m0 == m) { s_out[(warp_id << 4) + group_id] = d0; s_out[(warp_id << 4) + group_id + 8] = d2; }
                if (m1 == m) { s_out[(warp_id << 4) + group_id] = d1; s_out[(warp_id << 4) + group_id + 8] = d3; }
                __syncthreads();
                if (warp_id == 0) {
                    const float4 fv = *reinterpret_cast<const float4*>(s_out + (lane_id << 2));
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + col) =
                        make_float4(v0 * sf0, v1 * sf1, v2 * sf2, v3 * sf3);
                }
            }
            return;
        } else {
            float* dst_ks = partials + static_cast<size_t>(ks) * M * N + (n_tile << 4);
            if (m0 < M) { dst_ks[static_cast<size_t>(m0) * N + group_id] = d0; dst_ks[static_cast<size_t>(m0) * N + group_id + 8] = d2; }
            if (m1 < M) { dst_ks[static_cast<size_t>(m1) * N + group_id] = d1; dst_ks[static_cast<size_t>(m1) * N + group_id + 8] = d3; }
        }
#endif
    }

    if constexpr (USE_SPLITK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (k_grid == 1) {
            if (tid == 0) s_is_last = 1;
        } else if (tid == 0) {
            s_is_last = exl3_splitk_arrive_last(cta_x, k_grid, done_bank);
        }
        exl3_lds_sync();
        if (!s_is_last) return;
        exl3_epilogue_acquire_fence();

        const int col = (cta_x << 7) + (lane_id << 2);
        const size_t ks_stride = static_cast<size_t>(M) * N;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
        for (int m = warp_id; m < M; m += NW_CTA) {
            const size_t base = static_cast<size_t>(m) * N + col;
            const float* pp = partials + base;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            int k = 0;
            for (; k + 3 < k_grid; k += 4) {
                const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * ks_stride);
                const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * ks_stride);
                const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * ks_stride);
                const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * ks_stride);
                v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
                v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
                v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
                v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
            }
            for (; k < k_grid; ++k) {
                const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * ks_stride);
                v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
            }
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0 * sf0, v1 * sf1, v2 * sf2, v3 * sf3);
        }
    }
}

// W71-2C (Astra #2C): Pre-compute RMSNorm + suh + WHT-128 once per token row (1 CTA/row)
// matching exl3_rmsnorm_splitk_f32_lds_kernel (NW_CTA=8) bit-for-bit, so split-K CTAs reuse
// submit_exl3_ffn_w2 (PREROT_IN=true, dot2 HIP_M_CAP, 0 s_w LDS, 0 redundant RMSNorm/WHT).
// Does NOT mutate x_in_f32.
static inline bool exl3_routed_up_prenorm_enabled() {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_EXL3_ROUTED_UP_PRENORM");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return false; // W71A silicon [M]: opt-in until graph barrier removal (Patch H)
    }();
    return enabled;
}

__global__ __launch_bounds__(256)
void exl3_rmsnorm_prerot_f32_kernel(
    const float* __restrict__ x_in_f32,   // [M, K] unnormalized input (never mutated)
    const float* __restrict__ norm_w_f32, // [K] RMSNorm gamma
    float eps,
    const half* __restrict__ suh,         // [K] fp16
    half* __restrict__ x_norm_rot,        // [M, K] fp16 rotated output
    int M, int K,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const float* src  = x_in_f32 + static_cast<size_t>(m) * K;

    __shared__ float s_red[8];
    __shared__ float s_inv_rms;

    float sq = 0.0f;
    for (int d = tid; d < K; d += 256) {
        const float v = src[d];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane_id == 0) s_red[warp_id] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_inv_rms = rsqrtf(tot / static_cast<float>(K) + eps);
    }
    __syncthreads();

    const float inv = s_inv_rms;
    const int k_blocks = K >> 7;
    half* dst = x_norm_rot + static_cast<size_t>(m) * K;
    for (int kb = warp_id; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane_id << 2);
        const float4 xf = *reinterpret_cast<const float4*>(src + col);
        const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w_f32 + col));
        const uint2  sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
        const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = (xf.x * inv * nw.x) * __low2float(s0);
        float v1 = (xf.y * inv * nw.y) * __high2float(s0);
        float v2 = (xf.z * inv * nw.z) * __low2float(s1);
        float v3 = (xf.w * inv * nw.w) * __high2float(s1);
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(dst + col) = ov;
    }
}

bool launch_exl3_rmsnorm_linear_f32_ex(
    const float* x_in_f32,
    const float* norm_w_f32,
    float eps,
    const Exl3Linear& w,
    float* y_f32,
    int M,
    cudaStream_t stream,
    void* scratch = nullptr,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
) {
    if (!x_in_f32 || !norm_w_f32 || !w.trellis || !w.suh || !w.svh || !y_f32) return false;
    if (M <= 0 || M > exl3_b4_splitk_max_m() || M > EXL3_MAX_DECODE_M) return false;
    const int K = w.in_features;
    const int N = w.out_features;
    if (K <= 0 || (K & 127) != 0 || K > 4096) return false;
    if (N <= 0 || (N & 127) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_in_f32) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(norm_w_f32) & 15u) != 0u) return false;
    if (w.bits != 4 && w.bits != 5 && w.bits != 6 && w.bits != 8) return false;

    const int n_blocks128   = N >> 7;
    const int k_blocks      = K >> 7;
    const bool nt           = nefon_nontemporal_weight_loads(M, nt_override);
    const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(
        exl3_hip_mmode(), M, exl3_trellis_verify_dot2_m16_enabled());
    const size_t smem_cap   = exl3_splitk_lds_smem_cap(M, use_hip_dot2);
    const int done_bank     = exl3_splitk_bank_for_stream(stream);

    auto dispatch_bits4568 = [&]<bool NT, bool USE_SK>(dim3 grid, size_t smem, float* partials, int k_grid) {
        auto go = [&]<int B>() {
            if (M == 1) {
                exl3_rmsnorm_splitk_f32_lds_kernel<B, true, NT, USE_SK><<<grid, 256, smem, stream>>>(
                    x_in_f32, norm_w_f32, eps, w.trellis, w.suh, w.svh, partials, y_f32,
                    1, K, N, k_grid, d_early_stop, done_bank);
            } else {
                exl3_rmsnorm_splitk_f32_lds_kernel<B, false, NT, USE_SK><<<grid, 256, smem, stream>>>(
                    x_in_f32, norm_w_f32, eps, w.trellis, w.suh, w.svh, partials, y_f32,
                    M, K, N, k_grid, d_early_stop, done_bank);
            }
        };
        switch (w.bits) {
            case 4: go.template operator()<4>(); break;
            case 5: go.template operator()<5>(); break;
            case 6: go.template operator()<6>(); break;
            case 8: go.template operator()<8>(); break;
            default: break;
        }
    };

    if (scratch != nullptr && exl3_fused_sk_mode() == 2 && n_blocks128 <= EXL3_SPLITK_MAX_BLK128) {
        static const int env_target_ctas = []() {
            if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
            return 0;
        }();
        const size_t sb_cap = std::min<size_t>(
            16ULL << 20,
            static_cast<size_t>(32) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
        const int max_kg_mem = std::max(1, static_cast<int>(
            sb_cap / (static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float))));
        static const int env_routed_up_kg = []() {
            if (const char* s = hf::env::get("NEFON_ROUTED_UP_KG"); s && s[0] != '\0') return std::atoi(s);
            return 0;
        }();
        int k_grid = exl3_pick_fused_sk_kgrid(
            n_blocks128, k_blocks, M, /*fused_reduce=*/true, max_kg_mem, env_target_ctas, 8, smem_cap, w.bits);
        if (env_routed_up_kg > 0 && env_routed_up_kg <= k_blocks &&
            env_routed_up_kg <= max_kg_mem && (k_blocks % env_routed_up_kg) == 0) {
            k_grid = env_routed_up_kg;
        }
        k_grid = exl3_bump_kgrid_for_smem(
            k_grid, k_blocks, M, std::min(32, max_kg_mem), smem_cap);
        const int slice_K = (k_blocks / k_grid) << 7;
        const size_t smem_x = exl3_opt1_smem_x(M, slice_K, 8, true, k_grid);
        if (k_grid > 1 && smem_x <= smem_cap) {
            const bool suh_aligned = ((reinterpret_cast<uintptr_t>(w.suh) & 7u) == 0u);
            const size_t x_rot_bytes =
                (static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(half) + 255ULL) & ~255ULL;
            const size_t part_bytes =
                static_cast<size_t>(k_grid) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
            dim3 grid(n_blocks128, k_grid);
#if defined(__HIP_PLATFORM_AMD__)
            if (hf::exl3_pipe_w92::use_inline_rmsnorm_pipe(
                    exl3_splitk_pipe_w92_enabled(),
                    exl3_splitk_opt1_enabled(),
                    M, use_hip_dot2, exl3_exact_mcap567_enabled(),
                    w.bits, suh_aligned, (part_bytes <= sb_cap))) {
                // Wave-92 T1 Part B: inline RMSNorm + suh * WHT-128 inside W85_PIPE
                // exl3_splitk_f32_lds_kernel (eliminates exl3_rmsnorm_prerot_f32_kernel
                // and x_norm_rot scratch allocation while preserving Patch J/L).
                ScratchBumpAllocator sb(scratch, sb_cap);
                auto* partials = sb.alloc_typed<float>(
                    static_cast<size_t>(k_grid) * static_cast<size_t>(M) * static_cast<size_t>(N));
                const Exl3VerifyRmsnormW85Args args_rn{
                    w, x_in_f32, norm_w_f32, eps, partials, y_f32, K, N,
                    grid, smem_x, k_grid, M, nt, use_hip_dot2, d_early_stop, done_bank, stream};
                switch (w.bits) {
                    case 4: submit_exl3_rmsnorm_w85<4>(args_rn); break;
                    case 5: submit_exl3_rmsnorm_w85<5>(args_rn); break;
                    case 8: submit_exl3_rmsnorm_w85<8>(args_rn); break;
                    default: break;
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
#endif
            if (exl3_routed_up_prenorm_enabled() && suh_aligned && (x_rot_bytes + part_bytes <= sb_cap)) {
                ScratchBumpAllocator sb(scratch, sb_cap);
                auto* x_norm_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * static_cast<size_t>(K));
                auto* partials   = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * static_cast<size_t>(M) * static_cast<size_t>(N));
                exl3_rmsnorm_prerot_f32_kernel<<<M, 256, 0, stream>>>(
                    x_in_f32, norm_w_f32, eps, w.suh, x_norm_rot, M, K, d_early_stop);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                const Exl3VerifyFfnW2Args args_w2{
                    w, x_norm_rot, partials, y_f32, K, N, grid, smem_x, k_grid, /*nw2=*/8,
                    M, nt, /*fused_reduce=*/true, use_hip_dot2, d_early_stop, done_bank, stream};
                switch (w.bits) {
                    case 4: submit_exl3_ffn_w2<4>(args_w2); break;
                    case 5: submit_exl3_ffn_w2<5>(args_w2); break;
                    case 6: submit_exl3_ffn_w2<6>(args_w2); break;
                    case 8: submit_exl3_ffn_w2<8>(args_w2); break;
                    default: break;
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            ScratchBumpAllocator sb(scratch, sb_cap);
            auto* partials = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * N);
            if (nt) dispatch_bits4568.template operator()<true, true>(grid, smem_x, partials, k_grid);
            else    dispatch_bits4568.template operator()<false, true>(grid, smem_x, partials, k_grid);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
    }

    const size_t smem_x = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(half);
    if (smem_x > smem_cap) return false;
    const size_t smem_bytes = std::max<size_t>(smem_x, 512ULL);
    dim3 grid(n_blocks128, 1);
    if (nt) dispatch_bits4568.template operator()<true, false>(grid, smem_bytes, nullptr, 1);
    else    dispatch_bits4568.template operator()<false, false>(grid, smem_bytes, nullptr, 1);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_exl3_rmsnorm_linear_f32(
    const float* x_in_f32,
    const float* norm_w_f32,
    float eps,
    const Exl3Linear& w,
    float* y_f32,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_rmsnorm_linear_f32_ex(
        x_in_f32, norm_w_f32, eps, w, y_f32, M, stream, nullptr, -1, nullptr);
}

void launch_exl3_linear_prefill_budget(
    const half* x,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated,
    int y_row_stride
);

void exl3_verify_prerotated_budget(
    const half* x_rot,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    int y_row_stride,
    const int32_t* d_early_stop
) {
    if (M > exl3_b4_splitk_max_m() || (y_row_stride != 0 && y_row_stride != w.out_features)) {
        launch_exl3_linear_prefill_budget(
            x_rot, scratch, explicit_scratch_bytes, w, y_f32, y_f16, M, stream, true, y_row_stride);
        return;
    }
    // R11-6 P1-2: clamp ScratchBumpAllocator when an explicit budget is passed.
    const size_t sb_cap = (explicit_scratch_bytes > 0)
        ? std::min<size_t>(explicit_scratch_bytes, 32ULL << 20)
        : (32ULL << 20);
    ScratchBumpAllocator sb(scratch, sb_cap);
    float* partials = (w.out_features <= 24576)
        ? sb.alloc_typed<float>(16ULL * static_cast<size_t>(EXL3_MAX_DECODE_M) * w.out_features)
        : nullptr;
    for (int off = 0; off < M; off += EXL3_MAX_DECODE_M) {
        int mb = std::min(EXL3_MAX_DECODE_M, M - off);
        const half* xm = x_rot + static_cast<size_t>(off) * w.in_features;
        float* ym_f32 = y_f32 ? (y_f32 + static_cast<size_t>(off) * w.out_features) : nullptr;
        half*  ym_f16 = y_f16 ? (y_f16 + static_cast<size_t>(off) * w.out_features) : nullptr;
        launch_exl3_linear_decode_with_partials(
            xm, w, partials, ym_f32, ym_f16, mb, stream,
            nefon_nontemporal_weight_loads(mb, nt_override), d_early_stop);
    }
}

void launch_exl3_linear_prerotated(
    const half* x_rot,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    int y_row_stride,
    const int32_t* d_early_stop
) {
    exl3_verify_prerotated_budget(
        x_rot, scratch, 0ULL, w, y_f32, y_f16, M, stream, nt_override, y_row_stride, d_early_stop);
}

// FP16-output entrypoint for prerotated input that honours an explicit scratch budget (the FP32/FP16
// launcher above assumes 64 MiB). Intended for shexp_w1/dense_w1 followed by a fused LoRA stage.
// Values outside the FP16 range round to +-inf. Returns false (nothing launched) on invalid arguments.
bool launch_exl3_linear_prerotated_f16_budget(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    int y_row_stride
) {
    if (M <= 8 || x_rot == nullptr || scratch == nullptr || scratch_bytes == 0 || y_f16 == nullptr ||
        w.trellis == nullptr || w.svh == nullptr ||
        w.in_features <= 0 || w.out_features <= 0 ||
        (w.in_features & 127) != 0 || (w.out_features & 127) != 0 ||
        (y_row_stride != 0 && (y_row_stride < w.out_features || (y_row_stride & 3) != 0))) {
        return false;
    }
    exl3_verify_prerotated_budget(
        x_rot, scratch, scratch_bytes, w, nullptr, y_f16, M, stream, nt_override, y_row_stride);
    return true;
}


// D4: High-Occupancy Fused EXL3 FFN (SharedExp / Dense) for M <= 8:
//   - W1: Per-split LDS-WHT-in + Split-K + Fused (WHT128 -> *w1.svh -> ClampedReLU2 -> *w2.suh -> WHT128 -> a1_rot_f16)
//   - W2: Split-K reading prerotated a1_rot_f16 directly -> y_f32 (NO w2 input-WHT, NO intermediate f32 buffer!)
// Collapses 7 kernel launches -> 2 launches (mode=2) or 4 launches (mode=1 zero-atomic)!
void launch_exl3_ffn_clamped_relu2_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w1,
    const Exl3Linear& w2,
    float clamp_scale,
    float* y_f32,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (M <= 0 || M > EXL3_MAX_DECODE_M) {
        throw std::invalid_argument("launch_exl3_ffn_clamped_relu2_f32: M must be in 1..EXL3_MAX_DECODE_M");
    }
    const int K1 = w1.in_features;
    const int FF = w1.out_features;
    const int N2 = w2.out_features;
    const int blk1 = FF >> 7;
    const int blk2 = N2 >> 7;
    const int kb1  = K1 >> 7;
    const int kb2  = FF >> 7;
    const bool nt  = nefon_nontemporal_weight_loads(M, nt_override);
    const int sk_mode = exl3_fused_sk_mode();
    const bool fused_reduce = (sk_mode == 2) && (blk1 <= EXL3_SPLITK_MAX_BLK128) && (blk2 <= EXL3_SPLITK_MAX_BLK128);

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* a1_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * FF);
    const size_t part_cap = std::min<size_t>(
        4ULL << 20,
        32ULL * static_cast<size_t>(M) * static_cast<size_t>(std::max(FF, N2)));
    auto* partials = sb.alloc_typed<float>(part_cap);

    // 1) W1: Per-split LDS-WHT-in + Split-K + Fused ClampedReLU2 + w2.suh + WHT-128 -> a1_rot
    static const int env_ffn_target = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(
        exl3_hip_mmode(), M, exl3_trellis_verify_dot2_m16_enabled());
    const bool nw4 = M >= 2 && (M <= hf::exl3_dot2_m16::kLegacyMaxM || use_hip_dot2) && exl3_m4_nw4_enabled();
    const int nw1 = fused_reduce ? ((nw4 && blk1 <= 36) ? 4 : 8) : 4;
    const int base1 = (FF >> 4) / nw1;
    const int max_kg1 = std::max(1, static_cast<int>(part_cap / std::max<size_t>(1, static_cast<size_t>(M) * FF)));
    const size_t ffn_smem_cap = exl3_splitk_lds_smem_cap(M, use_hip_dot2);
    int kg1 = exl3_pick_fused_sk_kgrid(base1, kb1, M, fused_reduce, max_kg1, env_ffn_target, nw1, ffn_smem_cap, w1.bits);
    kg1 = exl3_bump_kgrid_for_smem(kg1, kb1, M, std::min(32, max_kg1), ffn_smem_cap);
    const size_t smem1 = exl3_opt1_smem_x(M, (kb1 / kg1) << 7, nw1, fused_reduce, kg1);
    if (M > 8 && use_hip_dot2 && smem1 > ffn_smem_cap)
        throw std::invalid_argument("EXL3 FFN W1 has no split within the wide dot2 LDS budget");
    dim3 g1(base1, kg1);
    const int done_bank = exl3_splitk_bank_for_stream(stream);
    const Exl3VerifyFfnW1Args args_ffn_w1{w1, w2, x_f32, a1_rot, partials, clamp_scale, K1, FF, g1, smem1, kg1, nw1, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream};
    exl3_dispatch_bits_verify(w1.bits, [&]<int B>() {
        submit_exl3_ffn_w1<B>(args_ffn_w1);
    });
    if (!fused_reduce) {
        const int tot1 = M * blk1;
        const int thr1 = (tot1 <= 128) ? 32 : 256;
        const int blks1 = (tot1 + (thr1 >> 5) - 1) / (thr1 >> 5);
        wht128_reduce_ffn_relu2_rot_kernel<<<blks1, thr1, 0, stream>>>(
            partials, a1_rot, w1.svh, w2.suh, clamp_scale, M, FF, kg1, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 2) W2: Prerotated Split-K reading a1_rot directly -> y_f32 (zero w2 input-WHT!)
    const int nw2 = fused_reduce ? ((nw4 && blk2 <= 36) ? 4 : 8) : 4;
    const int base2 = (N2 >> 4) / nw2;
    const int max_kg2 = std::max(1, static_cast<int>(part_cap / std::max<size_t>(1, static_cast<size_t>(M) * N2)));
    int kg2 = exl3_pick_fused_sk_kgrid(base2, kb2, M, fused_reduce, max_kg2, env_ffn_target, nw2, ffn_smem_cap, w2.bits);
    kg2 = exl3_bump_kgrid_for_smem(kg2, kb2, M, std::min(32, max_kg2), ffn_smem_cap);
    const size_t smem2 = exl3_opt1_smem_x(M, (kb2 / kg2) << 7, nw2, fused_reduce, kg2);
    if (M > 8 && use_hip_dot2 && smem2 > ffn_smem_cap)
        throw std::invalid_argument("EXL3 FFN W2 has no split within the wide dot2 LDS budget");
    dim3 g2(base2, kg2);
    const Exl3VerifyFfnW2Args args_ffn_w2{w2, a1_rot, partials, y_f32, FF, N2, g2, smem2, kg2, nw2, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream};
    exl3_dispatch_bits_verify(w2.bits, [&]<int B>() {
        submit_exl3_ffn_w2<B>(args_ffn_w2);
    });
    if (!fused_reduce) {
        const int tot2 = M * blk2;
        const int thr2 = (tot2 <= 128) ? 32 : 256;
        const int blks2 = (tot2 + (thr2 >> 5) - 1) / (thr2 >> 5);
        wht128_reduce_out_svh_kernel<true><<<blks2, thr2, 0, stream>>>(
            partials, y_f32, nullptr, w2.svh, M, N2, kg2, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Wave-83 Track 5: M=1 MTP Epilogue Norm Tail (NEFON_MTP_GRAPH_OPT=1)
// Separate kernel template so exl3_splitk_f32_lds_kernel stays byte-for-byte
// untouched (0 risk to trunk verify pass, 0 new VGPRs/spills there).
// ============================================================================
__device__ uint32_t g_mtp_tail_arrivals[8] = {};

static __device__ __forceinline__ int mtp_tail_arrive_last(int total_blocks, int done_bank) {
    if (total_blocks <= 0) return 0;
    uint32_t* slot = &g_mtp_tail_arrivals[done_bank & 7];
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t old = __scoped_atomic_fetch_add(
        slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old == static_cast<uint32_t>(total_blocks - 1)) ? 1 : 0;
    if (is_last) {
        __scoped_atomic_store_n(slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return is_last;
#else
    __threadfence();
    const uint32_t old = atomicAdd(slot, 1u);
    const int is_last = (old == static_cast<uint32_t>(total_blocks - 1)) ? 1 : 0;
    if (is_last) {
        *slot = 0u;
    }
    return is_last;
#endif
}

// Exact 256-thread float4 mirror of dual_rmsnorm_f32_kernel / add_rmsnorm_f32_kernel / add2_rmsnorm_f32_kernel.
static __device__ __forceinline__ void mtp_norm_tail_device_run(const MtpNormTail& t, float* s_red) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int H = t.H;
    const int H4 = H >> 2;
    const int mode = t.mode;

    float4 vr[4];
    float sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = tid + it * 256;
        if (idx4 < H4) {
            const int d = idx4 << 2;
            const float4 r0 = *reinterpret_cast<const float4*>(t.res_or_x + d);
            float4 v = r0;
            if (mode == static_cast<int32_t>(MtpNormTailMode::AddNorm)) {
                const float4 a0 = *reinterpret_cast<const float4*>(t.addend + d);
                v = make_float4(r0.x + a0.x, r0.y + a0.y, r0.z + a0.z, r0.w + a0.w);
                *reinterpret_cast<float4*>(t.res_or_x + d) = v;
            } else if (mode == static_cast<int32_t>(MtpNormTailMode::Add2Norm)) {
                const float4 a0 = *reinterpret_cast<const float4*>(t.addend + d);
                const float4 b0 = *reinterpret_cast<const float4*>(t.extra + d);
                v = make_float4(
                    r0.x + (a0.x + b0.x), r0.y + (a0.y + b0.y),
                    r0.z + (a0.z + b0.z), r0.w + (a0.w + b0.w));
                *reinterpret_cast<float4*>(t.res_or_x + d) = v;
            }
            vr[it] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + t.eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = tid + it * 256;
        if (idx4 < H4) {
            const int d = idx4 << 2;
            const float4 nx = make_float4(vr[it].x * inv, vr[it].y * inv, vr[it].z * inv, vr[it].w * inv);
            if (t.norm_w1 != nullptr) {
                const float4 gw = *reinterpret_cast<const float4*>(t.norm_w1 + d);
                *reinterpret_cast<float4*>(t.out1 + d) = make_float4(
                    nx.x * gw.x, nx.y * gw.y, nx.z * gw.z, nx.w * gw.w);
            } else {
                *reinterpret_cast<float4*>(t.out1 + d) = nx;
            }
            if (mode == static_cast<int32_t>(MtpNormTailMode::DualNorm) && t.out2 != nullptr) {
                if (t.norm_w2 != nullptr) {
                    const float4 gw = *reinterpret_cast<const float4*>(t.norm_w2 + d);
                    *reinterpret_cast<float4*>(t.out2 + d) = make_float4(
                        nx.x * gw.x, nx.y * gw.y, nx.z * gw.z, nx.w * gw.w);
                } else {
                    *reinterpret_cast<float4*>(t.out2 + d) = nx;
                }
            }
        }
    }
}

template <int K_BITS, bool PREROT_IN, bool NT>
__global__ __launch_bounds__(256)
void exl3_splitk_m1_mtp_tail_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ x_rot_in,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    float* __restrict__ partials,
    float* __restrict__ y_f32,
    int K, int N, int k_grid,
    MtpNormTail tail,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[];
    __shared__ int s_is_last;
    __shared__ int s_run_tail;
    __shared__ float s_tail_red[8];

    constexpr int NW_CTA = 8;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const int cta_x = blockIdx.x;
    const int ks = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_tile = cta_x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int k_blocks_total = K >> 7;
    const int kb_per = k_blocks_total / k_grid;
    const int kb_start = ks * kb_per;
    const int slice_K = kb_per << 7;
    const int k_start = kb_start << 3;
    const int k_end = k_start + (kb_per << 3);

    if constexpr (!PREROT_IN) {
        for (int lkb = warp_id; lkb < kb_per; lkb += NW_CTA) {
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + g_col);
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + l_col) = ov;
        }
    } else {
        for (int lkb = warp_id; lkb < kb_per; lkb += NW_CTA) {
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            *reinterpret_cast<uint2*>(s_x + l_col) =
                __ldg(reinterpret_cast<const uint2*>(x_rot_in + g_col));
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;
    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const int n_kt_slice = k_end - k_start;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipPrefetch0<K_BITS> pre0{};
    if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
#endif
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(s_x + k_off0);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipLoops::exl3_hip_dot2_m1_loop_pre<K_BITS, NT, true>(
        tile_ptr, kt_stride_u32, x_ptr0, 0, n_kt_slice, lane_id, m5, m6, pre0, d0, d2);
    (void)d1; (void)d3;
#else
    const bool valid_b = (group_id == 0);
    for (int kt = 0; kt < n_kt_slice; ++kt) {
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
        else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
        else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
        const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
        const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tile_ptr += kt_stride_u32;
        x_ptr0 += 8;
    }
#endif
    if (tid_in_g == 0) {
        float* dst_ks = partials + static_cast<size_t>(ks) * N + (n_tile << 4);
        dst_ks[group_id] = d0;
        dst_ks[group_id + 8] = d2;
    }

    const int blk128 = cta_x;
    if (k_grid == 1) {
        if (tid == 0) s_is_last = 1;
    } else if (tid == 0) {
        s_is_last = exl3_splitk_arrive_last(blk128, k_grid, done_bank);
    }
    exl3_lds_sync();
    if (!s_is_last) return;
    exl3_epilogue_acquire_fence();

    if (warp_id == 0) {
        const int col = (blk128 << 7) + (lane_id << 2);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float* pp = partials + col;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        int k = 0;
        for (; k + 3 < k_grid; k += 4) {
            const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * N);
            const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * N);
            const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * N);
            const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * N);
            v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
            v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
            v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
            v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
        }
        for (; k < k_grid; ++k) {
            const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * N);
            v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);
        *reinterpret_cast<float4*>(y_f32 + col) = make_float4(v0, v1, v2, v3);
    }

    if (tail.mode == static_cast<int32_t>(MtpNormTailMode::None)) return;
    exl3_lds_sync();
    if (tid == 0) {
        s_run_tail = mtp_tail_arrive_last(N >> 7, done_bank);
    }
    exl3_lds_sync();
    if (!s_run_tail) return;
    exl3_epilogue_acquire_fence();
    mtp_norm_tail_device_run(tail, s_tail_red);
}

static bool mtp_norm_tail_eligible(const MtpNormTail& t, int N) noexcept {
    if (t.H != N || N <= 0 || N > 4096 || (N & 127) != 0) return false;
    if (!t.res_or_x || !t.out1) return false;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(t.res_or_x) |
        reinterpret_cast<uintptr_t>(t.out1) |
        reinterpret_cast<uintptr_t>(t.out2) |
        reinterpret_cast<uintptr_t>(t.addend) |
        reinterpret_cast<uintptr_t>(t.extra) |
        reinterpret_cast<uintptr_t>(t.norm_w1) |
        reinterpret_cast<uintptr_t>(t.norm_w2);
    if ((align_mask & 15u) != 0u) return false;
    if (t.mode == static_cast<int32_t>(MtpNormTailMode::DualNorm)) return true;
    if (t.mode == static_cast<int32_t>(MtpNormTailMode::AddNorm)) return t.addend != nullptr;
    if (t.mode == static_cast<int32_t>(MtpNormTailMode::Add2Norm)) return t.addend != nullptr && t.extra != nullptr;
    return false;
}

template <bool PREROT_IN>
static bool launch_exl3_m1_mtp_tail_impl(
    const float* x_f32,
    const half* x_rot_in,
    void* scratch_slot,
    size_t scratch_budget_bytes,
    const Exl3Linear& w,
    float* y_f32,
    const MtpNormTail& tail,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (!y_f32 || !w.trellis || !w.svh || (!PREROT_IN && (!x_f32 || !w.suh)) || (PREROT_IN && !x_rot_in)) return false;
    if (!scratch_slot || (w.bits != 4 && w.bits != 5 && w.bits != 6 && w.bits != 8)) return false;
    const int K = w.in_features;
    const int N = w.out_features;
    if (K <= 0 || (K & 127) != 0 || N <= 0 || (N & 127) != 0) return false;
    if (!mtp_norm_tail_eligible(tail, N)) return false;
    const int n_blocks128 = N >> 7;
    const int k_blocks = K >> 7;
    if (n_blocks128 > EXL3_SPLITK_MAX_BLK128) return false;
    const int sk_mode = exl3_fused_sk_mode();
    if (sk_mode != 2) return false;
    const bool nt = nefon_nontemporal_weight_loads(1, nt_override);
    const size_t smem_cap = exl3_splitk_lds_smem_cap(1, false);
    static const int env_target = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const int max_kg = std::max(1, static_cast<int>(scratch_budget_bytes / (static_cast<size_t>(N) * sizeof(float))));
    const int k_grid = exl3_pick_fused_sk_kgrid(n_blocks128, k_blocks, 1, true, max_kg, env_target, 8, smem_cap, w.bits);
    if (k_grid < 1 || (k_blocks % k_grid) != 0) return false;
    const size_t smem = exl3_opt1_smem_x(1, (k_blocks / k_grid) << 7, 8, true, k_grid);
    if (smem > smem_cap) return false;
    if (static_cast<size_t>(k_grid) * static_cast<size_t>(N) * sizeof(float) > scratch_budget_bytes) return false;
    float* partials = static_cast<float*>(scratch_slot);
    const int done_bank = exl3_splitk_bank_for_stream(stream);
    const dim3 grid(n_blocks128, k_grid);
    auto dispatch = [&]<int B>() {
        if (nt) {
            exl3_splitk_m1_mtp_tail_kernel<B, PREROT_IN, true><<<grid, 256, smem, stream>>>(
                x_f32, x_rot_in, w.trellis, w.suh, w.svh, partials, y_f32, K, N, k_grid, tail, d_early_stop, done_bank);
        } else {
            exl3_splitk_m1_mtp_tail_kernel<B, PREROT_IN, false><<<grid, 256, smem, stream>>>(
                x_f32, x_rot_in, w.trellis, w.suh, w.svh, partials, y_f32, K, N, k_grid, tail, d_early_stop, done_bank);
        }
    };
    switch (w.bits) {
        case 4: dispatch.template operator()<4>(); break;
        case 5: dispatch.template operator()<5>(); break;
        case 6: dispatch.template operator()<6>(); break;
        case 8: dispatch.template operator()<8>(); break;
        default: return false;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_exl3_mtp_tail_linear_f32(
    const float* x_f32,
    void* scratch_slot,
    size_t scratch_budget_bytes,
    const Exl3Linear& w,
    float* y_f32,
    const MtpNormTail& tail,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    return launch_exl3_m1_mtp_tail_impl<false>(
        x_f32, nullptr, scratch_slot, scratch_budget_bytes, w, y_f32, tail, stream, nt_override, d_early_stop);
}

bool launch_exl3_ffn_clamped_relu2_mtp_tail_f32(
    const float* x_f32,
    void* scratch_slot,
    size_t scratch_budget_bytes,
    const Exl3Linear& w1,
    const Exl3Linear& w2,
    float clamp_scale,
    float* y_f32,
    const MtpNormTail& tail,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (!x_f32 || !y_f32 || !scratch_slot || !w1.trellis || !w2.trellis) return false;
    const int K1 = w1.in_features;
    const int FF = w1.out_features;
    const int N2 = w2.out_features;
    if (K1 <= 0 || FF <= 0 || N2 <= 0 || (K1 & 127) != 0 || (FF & 127) != 0 || (N2 & 127) != 0) return false;
    const int blk1 = FF >> 7;
    const int blk2 = N2 >> 7;
    const int sk_mode = exl3_fused_sk_mode();
    if (sk_mode != 2 || blk1 > EXL3_SPLITK_MAX_BLK128 || blk2 > EXL3_SPLITK_MAX_BLK128) return false;
    if (!mtp_norm_tail_eligible(tail, N2)) return false;
    const size_t a1_bytes = (static_cast<size_t>(FF) * sizeof(half) + 255ULL) & ~255ULL;
    if (scratch_budget_bytes <= a1_bytes + 4096ULL) return false;
    const size_t rest_bytes = scratch_budget_bytes - a1_bytes;
    if (static_cast<size_t>(blk2) * sizeof(float) > rest_bytes) return false;

    const bool nt = nefon_nontemporal_weight_loads(1, nt_override);
    const size_t smem_cap = exl3_splitk_lds_smem_cap(1, false);
    static const int env_ffn_target = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const int kb1 = K1 >> 7;
    const int max_kg1 = std::max(1, static_cast<int>(rest_bytes / (static_cast<size_t>(FF) * sizeof(float))));
    const int kg1 = exl3_pick_fused_sk_kgrid(blk1, kb1, 1, true, max_kg1, env_ffn_target, 8, smem_cap, w1.bits);
    if (kg1 < 1 || (kb1 % kg1) != 0) return false;

    // Pre-validate W2 eligibility BEFORE launching W1 so failure is strictly side-effect-free.
    if (w2.bits != 4 && w2.bits != 5 && w2.bits != 6 && w2.bits != 8) return false;
    const int kb2 = FF >> 7;
    const int max_kg2 = std::max(1, static_cast<int>(rest_bytes / (static_cast<size_t>(N2) * sizeof(float))));
    const int kg2 = exl3_pick_fused_sk_kgrid(blk2, kb2, 1, true, max_kg2, env_ffn_target, 8, smem_cap, w2.bits);
    if (kg2 < 1 || (kb2 % kg2) != 0) return false;
    const size_t smem2 = exl3_opt1_smem_x(1, (kb2 / kg2) << 7, 8, true, kg2);
    if (smem2 > smem_cap) return false;

    auto* a1_rot = static_cast<half*>(scratch_slot);
    auto* partials = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_slot) + a1_bytes);
    const size_t smem1 = exl3_opt1_smem_x(1, (kb1 / kg1) << 7, 8, true, kg1);
    const int done_bank = exl3_splitk_bank_for_stream(stream);
    const Exl3VerifyFfnW1Args args_ffn_w1{w1, w2, x_f32, a1_rot, partials, clamp_scale, K1, FF,
                                          dim3(blk1, kg1), smem1, kg1, 8, 1, nt, true, false,
                                          d_early_stop, done_bank, stream};
    exl3_dispatch_bits_verify(w1.bits, [&]<int B>() {
        submit_exl3_ffn_w1<B>(args_ffn_w1);
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());

    return launch_exl3_m1_mtp_tail_impl<true>(
        nullptr, a1_rot, partials, rest_bytes, w2, y_f32, tail, stream, nt_override, d_early_stop);
}

// ============================================================================
// Wave-89 Track 1 (NEFON_MTP_W89_TURBO=1): Fused PairRMSNorm + M=1 EXL3
// mtp_linear + MtpNormTail::DualNorm single-launch kernel.
// Eliminates rmsnorm_concat_pair_f32_kernel launch, AQL barrier, and the
// 24 KiB write + 24 KiB read round-trip through d_mtp_cat_ (0-ULP bit-exact
// match to rmsnorm_concat_pair_f32_kernel -> exl3_splitk_m1_mtp_tail_kernel).
// ============================================================================
template <int K_BITS, bool NT>
__global__ __launch_bounds__(256)
void exl3_splitk_m1_mtp_pairnorm_tail_kernel(
    const float* __restrict__ e_f32,
    const float* __restrict__ norm_e,
    const float* __restrict__ h_f32,
    const float* __restrict__ norm_h,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    float* __restrict__ partials,
    float* __restrict__ y_f32,
    int H, int N, int k_grid, float eps,
    MtpNormTail tail,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[];
    __shared__ int s_is_last;
    __shared__ int s_run_tail;
    __shared__ float s_pair_red[2][8];
    __shared__ float s_tail_red[8];

    constexpr int NW_CTA = 8;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const int cta_x = blockIdx.x;
    const int ks = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_tile = cta_x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int H4 = H >> 2;
    float sq_e = 0.0f;
    float sq_h = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = tid + it * 256;
        if (idx4 < H4) {
            if (norm_e != nullptr) {
                const float4 ve = *reinterpret_cast<const float4*>(e_f32 + (idx4 << 2));
                sq_e = fmaf(ve.x, ve.x, fmaf(ve.y, ve.y, fmaf(ve.z, ve.z, fmaf(ve.w, ve.w, sq_e))));
            }
            if (norm_h != nullptr) {
                const float4 vh = *reinterpret_cast<const float4*>(h_f32 + (idx4 << 2));
                sq_h = fmaf(vh.x, vh.x, fmaf(vh.y, vh.y, fmaf(vh.z, vh.z, fmaf(vh.w, vh.w, sq_h))));
            }
        }
    }
    if (norm_e != nullptr) {
        for (int off = 16; off > 0; off >>= 1) sq_e += __shfl_xor_sync(0xFFFFFFFFu, sq_e, off);
    }
    if (norm_h != nullptr) {
        for (int off = 16; off > 0; off >>= 1) sq_h += __shfl_xor_sync(0xFFFFFFFFu, sq_h, off);
    }
    if (lane_id == 0) {
        s_pair_red[0][warp_id] = sq_e;
        s_pair_red[1][warp_id] = sq_h;
    }
    exl3_lds_sync();
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            te += s_pair_red[0][w];
            th += s_pair_red[1][w];
        }
        const float inv_h = 1.0f / static_cast<float>(H);
        s_pair_red[0][0] = (norm_e != nullptr) ? (1.0f / sqrtf(te * inv_h + eps)) : 1.0f;
        s_pair_red[1][0] = (norm_h != nullptr) ? (1.0f / sqrtf(th * inv_h + eps)) : 1.0f;
    }
    exl3_lds_sync();
    const float inv_e = s_pair_red[0][0];
    const float inv_h = s_pair_red[1][0];

    const int K = H << 1;
    const int k_blocks_total = K >> 7;
    const int kb_per = k_blocks_total / k_grid;
    const int kb_start = ks * kb_per;
    const int k_start = kb_start << 3;
    const int k_end = k_start + (kb_per << 3);

    for (int lkb = warp_id; lkb < kb_per; lkb += NW_CTA) {
        const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
        const int l_col = (lkb << 7) + (lane_id << 2);
        const bool is_h = (g_col >= H);
        const int src_col = is_h ? (g_col - H) : g_col;
        const float4 xf = *reinterpret_cast<const float4*>((is_h ? h_f32 : e_f32) + src_col);
        const float* nw_ptr = is_h ? norm_h : norm_e;
        const float inv_s = is_h ? inv_h : inv_e;
        float x0 = xf.x, x1 = xf.y, x2 = xf.z, x3 = xf.w;
        if (nw_ptr != nullptr) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(nw_ptr + src_col));
            x0 = (x0 * inv_s) * wv.x;
            x1 = (x1 * inv_s) * wv.y;
            x2 = (x2 * inv_s) * wv.z;
            x3 = (x3 * inv_s) * wv.w;
        }
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = x0 * __low2float(s0);
        float v1 = x1 * __high2float(s0);
        float v2 = x2 * __low2float(s1);
        float v3 = x3 * __high2float(s1);
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(s_x + l_col) = ov;
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;
    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const int n_kt_slice = k_end - k_start;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipPrefetch0<K_BITS> pre0{};
    if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
#endif
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(s_x + tid_in_g * 2);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipLoops::exl3_hip_dot2_m1_loop_pre<K_BITS, NT, true>(
        tile_ptr, kt_stride_u32, x_ptr0, 0, n_kt_slice, lane_id, m5, m6, pre0, d0, d2);
    (void)d1; (void)d3;
#else
    const bool valid_b = (group_id == 0);
    for (int kt = 0; kt < n_kt_slice; ++kt) {
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
        else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
        else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
        const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
        const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tile_ptr += kt_stride_u32;
        x_ptr0 += 8;
    }
#endif
    if (tid_in_g == 0) {
        float* dst_ks = partials + static_cast<size_t>(ks) * N + (n_tile << 4);
        dst_ks[group_id] = d0;
        dst_ks[group_id + 8] = d2;
    }

    const int blk128 = cta_x;
    if (k_grid == 1) {
        if (tid == 0) s_is_last = 1;
    } else if (tid == 0) {
        s_is_last = exl3_splitk_arrive_last(blk128, k_grid, done_bank);
    }
    exl3_lds_sync();
    if (!s_is_last) return;
    exl3_epilogue_acquire_fence();

    if (warp_id == 0) {
        const int col = (blk128 << 7) + (lane_id << 2);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float* pp = partials + col;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        int k = 0;
        for (; k + 3 < k_grid; k += 4) {
            const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * N);
            const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * N);
            const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * N);
            const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * N);
            v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
            v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
            v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
            v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
        }
        for (; k < k_grid; ++k) {
            const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * N);
            v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);
        *reinterpret_cast<float4*>(y_f32 + col) = make_float4(v0, v1, v2, v3);
    }

    if (tail.mode == static_cast<int32_t>(MtpNormTailMode::None)) return;
    exl3_lds_sync();
    if (tid == 0) {
        s_run_tail = mtp_tail_arrive_last(N >> 7, done_bank);
    }
    exl3_lds_sync();
    if (!s_run_tail) return;
    exl3_epilogue_acquire_fence();
    mtp_norm_tail_device_run(tail, s_tail_red);
}

bool launch_exl3_mtp_pairnorm_tail_linear_f32(
    const float* e_f32,
    const float* norm_e,
    const float* h_f32,
    const float* norm_h,
    float eps,
    void* scratch_slot,
    size_t scratch_budget_bytes,
    const Exl3Linear& w,
    float* y_f32,
    const MtpNormTail& tail,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (!e_f32 || !h_f32 || !y_f32 || !w.trellis || !w.suh || !w.svh || !scratch_slot) return false;
    if (w.bits != 4 && w.bits != 5 && w.bits != 6 && w.bits != 8) return false;
    const int K = w.in_features;
    const int N = w.out_features;
    if (N <= 0 || N > 4096 || (N & 127) != 0 || K != 2 * N) return false;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(e_f32) |
        reinterpret_cast<uintptr_t>(h_f32) |
        reinterpret_cast<uintptr_t>(norm_e) |
        reinterpret_cast<uintptr_t>(norm_h);
    if ((align_mask & 15u) != 0u) return false;
    if (!mtp_norm_tail_eligible(tail, N)) return false;
    const int n_blocks128 = N >> 7;
    const int k_blocks = K >> 7;
    if (n_blocks128 > EXL3_SPLITK_MAX_BLK128) return false;
    if (exl3_fused_sk_mode() != 2) return false;
    const bool nt = nefon_nontemporal_weight_loads(1, nt_override);
    const size_t smem_cap = exl3_splitk_lds_smem_cap(1, false);
    static const int env_target = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
        return 0;
    }();
    const int max_kg = std::max(1, static_cast<int>(scratch_budget_bytes / (static_cast<size_t>(N) * sizeof(float))));
    const int k_grid = exl3_pick_fused_sk_kgrid(n_blocks128, k_blocks, 1, true, max_kg, env_target, 8, smem_cap, w.bits);
    if (k_grid < 1 || (k_blocks % k_grid) != 0) return false;
    const size_t smem = exl3_opt1_smem_x(1, (k_blocks / k_grid) << 7, 8, true, k_grid);
    if (smem > smem_cap) return false;
    if (static_cast<size_t>(k_grid) * static_cast<size_t>(N) * sizeof(float) > scratch_budget_bytes) return false;
    float* partials = static_cast<float*>(scratch_slot);
    const int done_bank = exl3_splitk_bank_for_stream(stream);
    const dim3 grid(n_blocks128, k_grid);
    auto dispatch = [&]<int B>() {
        if (nt) {
            exl3_splitk_m1_mtp_pairnorm_tail_kernel<B, true><<<grid, 256, smem, stream>>>(
                e_f32, norm_e, h_f32, norm_h, w.trellis, w.suh, w.svh, partials, y_f32,
                N, N, k_grid, eps, tail, d_early_stop, done_bank);
        } else {
            exl3_splitk_m1_mtp_pairnorm_tail_kernel<B, false><<<grid, 256, smem, stream>>>(
                e_f32, norm_e, h_f32, norm_h, w.trellis, w.suh, w.svh, partials, y_f32,
                N, N, k_grid, eps, tail, d_early_stop, done_bank);
        }
    };
    switch (w.bits) {
        case 4: dispatch.template operator()<4>(); break;
        case 5: dispatch.template operator()<5>(); break;
        case 6: dispatch.template operator()<6>(); break;
        case 8: dispatch.template operator()<8>(); break;
        default: return false;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

} // namespace hf
