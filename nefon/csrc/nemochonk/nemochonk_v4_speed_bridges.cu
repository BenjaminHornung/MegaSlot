#define NEFON_V4_SPEED_KERNEL_TU
#include "nemochonk_v4_speed_bridges.cuh"
#include <cuda_fp16.h>

namespace hf::nemochonk::v4_speed {
namespace {
constexpr int threads = 256, waves = threads / 32;

__device__ float reduce32(float v) {
    for (int d = 16; d; d >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v += __shfl_xor(v, d, 32);
#else
        v += __shfl_xor_sync(0xffffffffu, v, d);
#endif
    }
    return v;
}

__device__ void rms(float* x, int n, float* sums, const uint16_t* scale = nullptr) {
    int t = threadIdx.x;
    float sum = 0;
    for (int i = t; i < n; i += threads)
        sum += x[i] * x[i];
    sum = reduce32(sum);
    if (!(t & 31)) sums[t / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(reduce32((t & 31) < waves ? sums[t & 31] : 0.f) / n + 1e-6f);
    for (int i = t; i < n; i += threads)
        x[i] = x[i] * inv * (scale ? fp32(scale[i]) : 1.f);
    __syncthreads();
}

// One wave per matrix row, with adjacent lanes reading adjacent BF16 weights.
__device__ float linear(const uint16_t* w, const float* x, int n) {
    float sum = 0;
#pragma unroll 2
    for (int j = threadIdx.x & 31; j < n; j += 32)
        sum += fp32(w[j]) * x[j];
    return reduce32(sum);
}
__device__ __forceinline__ float linear_f32(const float* w, const float* x, int n) {
    float sum = 0.f;
#pragma unroll 2
    for (int j = threadIdx.x & 31; j < n; j += 32)
        sum += w[j] * x[j];
    return reduce32(sum);
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float fp32_lo16(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float fp32_hi16(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
// Exact left-to-right BF16 x FP32(LDS) dot product with zero warp reductions.
// Production blob matrices (lc up, cd_b, cd_u) sit at 4 mod 16 bytes (uint32_t-aligned).
// Unroll 4 pipelines 4 uint32_t loads (8 BF16s) in flight while staying <= 25 VGPR (0/0 spills).
template <int N>
__device__ __forceinline__ float dot_bf16_lds(const uint16_t* __restrict__ row_w,
                                              const float* __restrict__ s_mid) {
    float acc = 0.f;
    if constexpr ((N & 1) == 0) {
        if ((reinterpret_cast<uintptr_t>(row_w) & 3u) == 0u) {
            const uint32_t* __restrict__ w2 = reinterpret_cast<const uint32_t*>(row_w);
#pragma unroll 4
            for (int k = 0; k < N / 2; ++k) {
                const uint32_t p = w2[k];
                const int r = k * 2;
                acc = fmaf(fp32_lo16(p), s_mid[r + 0], acc);
                acc = fmaf(fp32_hi16(p), s_mid[r + 1], acc);
            }
            return acc;
        }
    }
#pragma unroll 1
    for (int r = 0; r < N; ++r) {
        acc = fmaf(fp32(row_w[r]), s_mid[r], acc);
    }
    return acc;
}
__device__ __forceinline__ float sigmoid_stable(float y) {
    const float z = expf(-fabsf(y));
    return y >= 0.f ? (1.f / (1.f + z)) : (z / (1.f + z));
}
__device__ __forceinline__ bool row_inactive(const uint8_t* mask, int row) {
    return (mask != nullptr) && (mask[row] == 0u);
}

// Same-step gate writes only the scheduling mask. It has no state pointers.
template <bool USE_IN_MASK, bool SINGLE_ROW>
__global__ __launch_bounds__(threads) void gate_kernel(const uint16_t* w, const float* h,
                                                       const float* scalars, float tau,
                                                       const uint8_t* in_mask, uint8_t* mask,
                                                       int* d_any_active) {
    const int row = blockIdx.x, t = threadIdx.x;
    if constexpr (USE_IN_MASK) {
        if (row_inactive(in_mask, row)) {
            if (t == 0) {
                mask[row] = 0u;
                if constexpr (SINGLE_ROW) {
                    if (d_any_active != nullptr) *d_any_active = 0;
                }
            }
            return;
        }
    }
    __shared__ float x[3076], sums[waves], mid[64];
    const size_t h_off = size_t(row) * 3072u;
    for (int i = t; i < 3072; i += threads)
        x[i] = h[h_off + i];
    if (t < 4) x[3072 + t] = scalars ? scalars[size_t(row) * 4u + t] : 0.f;
    rms(x, 3072, sums);
    for (int i = t / 32; i < 64; i += waves) {
        float a = linear(w + size_t(i) * 3076u, x, 3076) + fp32(w[gate_bias + i]);
        if (!(t & 31)) mid[i] = silu(a);
    }
    __syncthreads();
    if (t < 32) {
        float y = linear(w + gate_out, mid, 64) + fp32(w[gate_out + 64]) + fp32(w[gate_out + 65]);
        if (t == 0) {
            const uint8_t active = (sigmoid_stable(y) >= tau) ? 1u : 0u;
            mask[row] = active;
            if (d_any_active != nullptr) {
                if constexpr (SINGLE_ROW) {
                    *d_any_active = int(active);
                } else if (active != 0u) {
                    atomicOr(d_any_active, 1);
                }
            }
        }
    }
}

// Wave-60B calibrated Stage-1.5 PostHocHaltHead: Linear(3072->128) -> SiLU -> Linear(128->1) -> Sigmoid.
// No RMSNorm, no scalar features. mask[row]=0 when prob >= tau (skip m=2), 1 otherwise (fail-open on NaN).
template <bool SINGLE_ROW>
__global__ __launch_bounds__(threads) void v4_step200_halt_gate_kernel(
    const float* halt_w, const float* h, float tau,
    uint8_t* mask, int* d_any_active, float* d_prob_out) {
    __shared__ float x[halt_dim], mid[halt_hidden];
    const int row = blockIdx.x, t = threadIdx.x;
    const size_t h_off = size_t(row) * size_t(halt_dim);
    for (int i = t; i < halt_dim; i += threads)
        x[i] = h[h_off + i];
    __syncthreads();
    for (int i = t / 32; i < halt_hidden; i += waves) {
        float a = linear_f32(halt_w + size_t(i) * size_t(halt_dim), x, halt_dim) + halt_w[halt_b0 + i];
        if (!(t & 31)) mid[i] = silu(a);
    }
    __syncthreads();
    if (t < 32) {
        float y = linear_f32(halt_w + halt_w2, mid, halt_hidden) + halt_w[halt_b2];
        if (t == 0) {
            const float prob = sigmoid_stable(y);
            const uint8_t active = !(prob >= tau) ? 1u : 0u;
            mask[row] = active;
            if (d_prob_out != nullptr) d_prob_out[row] = prob;
            if (d_any_active != nullptr) {
                if constexpr (SINGLE_ROW) {
                    *d_any_active = int(active);
                } else if (active != 0u) {
                    atomicOr(d_any_active, 1);
                }
            }
        }
    }
}

template <bool USE_SILU>
__global__ __launch_bounds__(threads) void lc_kernel(const uint16_t* w, const uint8_t* mask, const float* z1,
                                                     const float* z2, const float* r1, const float* r2,
                                                     const uint16_t* keep, float* out) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row_inactive(mask, row)) {
        const size_t row_off = size_t(row) * 768u;
        const uint16_t* __restrict__ src = keep + row_off;
        float* __restrict__ dst = out + row_off;
        if (((reinterpret_cast<uintptr_t>(src) & 7u) |
             (reinterpret_cast<uintptr_t>(dst) & 15u)) == 0u) {
            if (t < 192) {
                const uint2 v = reinterpret_cast<const uint2*>(src)[t];
                const float2 lo = __half22float2(__halves2half2(
                    __ushort_as_half(static_cast<unsigned short>(v.x & 0xFFFFu)),
                    __ushort_as_half(static_cast<unsigned short>(v.x >> 16))));
                const float2 hi = __half22float2(__halves2half2(
                    __ushort_as_half(static_cast<unsigned short>(v.y & 0xFFFFu)),
                    __ushort_as_half(static_cast<unsigned short>(v.y >> 16))));
                reinterpret_cast<float4*>(dst)[t] = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            for (int i = t; i < 768; i += threads)
                dst[i] = __half2float(__ushort_as_half(src[i]));
        }
        return;
    }
    __shared__ float x[2048], sums[waves], mid[80];
    for (int i = t; i < 768; i += threads) {
        int j = row * 768 + i;
        x[i] = z2[j] - z1[j];
        x[768 + i] = z2[j];
    }
    for (int i = t; i < 512; i += threads) {
        int j = row * 512 + i;
        x[1536 + i] = r2[j] - r1[j];
    }
    rms(x, 768, sums, w);
    rms(x + 768, 768, sums, w + 768);
    rms(x + 1536, 512, sums, w + 1536);
    for (int i = t / 32; i < 80; i += waves) {
        float a = linear(w + dz + i * 768, x, 768) + linear(w + z2w + i * 768, x + 768, 768) +
                  linear(w + rw + i * 512, x + 1536, 512);
        if (!(t & 31)) mid[i] = USE_SILU ? silu(a) : clamped_relu2_limit(a);
    }
    __syncthreads();
    // All 256 threads compute 3 output dims each directly from mid[80] in LDS (0 warp shuffles).
#pragma unroll 1
    for (int i = t; i < 768; i += threads) {
        const size_t j = size_t(row) * 768u + size_t(i);
        const float a = fp32(w[alpha + i]);
        const float h = __half2float(__ushort_as_half(keep[j]));
        out[j] = (a == 0.f) ? h : (h + a * dot_bf16_lds<80>(w + up + size_t(i) * 80u, mid));
    }
}

// Lightweight depth-contrastive extrapolation (<= 24 VGPR, 0/0 spills, 0 LDS).
// Active rows: z_out = z_deep + gamma * (z_deep - z_base).
// Inactive rows or gamma == 0: z_out = z_deep (no-op when aliased z_out == z_deep).
__global__ __launch_bounds__(threads) void depth_contrastive_f32_kernel(
    const float* __restrict__ z_base,
    const float* __restrict__ z_deep,
    float* __restrict__ z_out,
    int width,
    float gamma,
    const uint8_t* __restrict__ mask) {
    const int row = blockIdx.x, t = threadIdx.x;
    const size_t off = size_t(row) * size_t(width);
    const float* __restrict__ b = z_base + off;
    const float* __restrict__ d = z_deep + off;
    float* __restrict__ o = z_out + off;
    const bool active = (gamma != 0.f) && !row_inactive(mask, row);
    if (!active) {
        if (o == d) return;
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(o)) & 15u) == 0u;
        if (aligned16 && (width & 3) == 0) {
            const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d);
            float4* __restrict__ o4 = reinterpret_cast<float4*>(o);
            const int w4 = width >> 2;
            for (int i = t; i < w4; i += threads) o4[i] = d4[i];
        } else {
            for (int i = t; i < width; i += threads) o[i] = d[i];
        }
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(d) |
          reinterpret_cast<uintptr_t>(o)) & 15u) == 0u;
    if (aligned16 && (width & 3) == 0) {
        const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
        const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(o);
        const int w4 = width >> 2;
        for (int i = t; i < w4; i += threads) {
            const float4 dv = d4[i];
            const float4 bv = b4[i];
            o4[i] = make_float4(
                fmaf(gamma, dv.x - bv.x, dv.x),
                fmaf(gamma, dv.y - bv.y, dv.y),
                fmaf(gamma, dv.z - bv.z, dv.z),
                fmaf(gamma, dv.w - bv.w, dv.w));
        }
    } else {
        for (int i = t; i < width; i += threads) {
            const float dv = d[i];
            o[i] = fmaf(gamma, dv - b[i], dv);
        }
    }
}

// CD input alignment and optional DH16 logit delta have different inputs and launch points.
// HAS_BASE=false guarantees compile-time elimination of all base pointer arithmetic/loads (Opus #18 #6).
template <bool DH, bool HAS_BASE = true>
__global__ __launch_bounds__(threads) void align_kernel(const uint16_t* w, const uint8_t* mask,
                                                        const float* base, const float* v4, float* out) {
    const int row = blockIdx.x, t = threadIdx.x;
    constexpr int rank = DH ? 16 : 64, width = DH ? 16384 : 3072;
    if constexpr (DH || HAS_BASE) {
        base += size_t(row) * 3072u;
    }
    if constexpr (!DH) {
        v4 += size_t(row) * 3072u;
    }
    out += size_t(row) * size_t(width);
    if (row_inactive(mask, row)) {
        const float* copy_src = nullptr;
        if constexpr (!DH) {
            copy_src = HAS_BASE ? base : v4;
        }
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(out) | (DH ? uintptr_t(0) : reinterpret_cast<uintptr_t>(copy_src))) & 15u) == 0u;
        if (aligned16) {
            constexpr int width4 = width / 4;
            float4* out4 = reinterpret_cast<float4*>(out);
            const float4* src4 = DH ? nullptr : reinterpret_cast<const float4*>(copy_src);
            const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int i = t; i < width4; i += threads)
                out4[i] = DH ? zero4 : src4[i];
        } else {
            for (int i = t; i < width; i += threads)
                out[i] = DH ? 0.f : copy_src[i];
        }
        return;
    }
    __shared__ float x[3072], sums[waves], mid[rank];
    for (int i = t; i < 3072; i += threads) {
        if constexpr (DH) {
            x[i] = base[i];
        } else if constexpr (HAS_BASE) {
            x[i] = v4[i] - base[i];
        } else {
            x[i] = v4[i];
        }
    }
    if constexpr (!DH)
        rms(x, 3072, sums);
    else
        __syncthreads();
    for (int i = t / 32; i < rank; i += waves) {
        float a = linear(w + (DH ? cd_v : 0) + i * 3072, x, 3072);
        if (!(t & 31)) mid[i] = DH ? a : silu(a);
    }
    __syncthreads();
    for (int i = t / 32; i < width; i += waves) {
        float y = linear(w + (DH ? cd_u : cd_b) + i * rank, mid, rank);
        if (!(t & 31)) {
            if constexpr (DH)
                out[i] = y;
            else {
                const float src = HAS_BASE ? base[i] : v4[i];
                const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
                float d = fp32(w[gamma_cd + i]) * y + fp32(w[beta_cd + i]) * diff;
                out[i] = d == 0.f ? src : src + d;
            }
        }
    }
}

// 2-stage multi-CTA CD-DAB and DH16 kernels (used when scratch_mid != nullptr).
// Stage 1 computes mid[row, 0..rank-1]; Stage 2 spreads all output dims across CTAs (0 warp reductions).
template <bool HAS_BASE>
__global__ __launch_bounds__(threads) void cd_stage1_kernel(const uint16_t* __restrict__ w,
                                                            const uint8_t* __restrict__ mask,
                                                            const float* __restrict__ base,
                                                            const float* __restrict__ v4,
                                                            float* __restrict__ scratch_mid) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row_inactive(mask, row)) return;
    if constexpr (HAS_BASE) {
        base += size_t(row) * 3072u;
    }
    v4 += size_t(row) * 3072u;
    float* __restrict__ mid_row = scratch_mid + size_t(row) * 64u;
    __shared__ float x[3072], sums[waves];
    for (int i = t; i < 3072; i += threads) {
        if constexpr (HAS_BASE) {
            x[i] = v4[i] - base[i];
        } else {
            x[i] = v4[i];
        }
    }
    rms(x, 3072, sums);
    for (int i = t / 32; i < 64; i += waves) {
        const float a = linear(w + size_t(i) * 3072u, x, 3072);
        if (!(t & 31)) mid_row[i] = silu(a);
    }
}

template <bool HAS_BASE>
__global__ __launch_bounds__(threads) void cd_stage2_kernel(const uint16_t* __restrict__ w,
                                                            const uint8_t* __restrict__ mask,
                                                            const float* __restrict__ base,
                                                            const float* __restrict__ v4,
                                                            const float* __restrict__ scratch_mid,
                                                            float* __restrict__ out) {
    const int row = blockIdx.y, t = threadIdx.x;
    const int i = blockIdx.x * threads + t;
    if constexpr (HAS_BASE) {
        base += size_t(row) * 3072u;
    }
    v4 += size_t(row) * 3072u;
    out += size_t(row) * 3072u;
    if (row_inactive(mask, row)) {
        out[i] = HAS_BASE ? base[i] : v4[i];
        return;
    }
    __shared__ float s_mid[64];
    if (t < 64) s_mid[t] = scratch_mid[size_t(row) * 64u + size_t(t)];
    __syncthreads();
    const float y = dot_bf16_lds<64>(w + cd_b + size_t(i) * 64u, s_mid);
    const float src = HAS_BASE ? base[i] : v4[i];
    const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
    const float d = fp32(w[gamma_cd + i]) * y + fp32(w[beta_cd + i]) * diff;
    out[i] = (d == 0.f) ? src : (src + d);
}

__global__ __launch_bounds__(threads) void dh_stage1_kernel(const uint16_t* __restrict__ w,
                                                            const uint8_t* __restrict__ mask,
                                                            const float* __restrict__ mtp,
                                                            float* __restrict__ scratch_mid) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row_inactive(mask, row)) return;
    mtp += size_t(row) * 3072u;
    float* __restrict__ mid_row = scratch_mid + size_t(row) * 16u;
    __shared__ float x[3072];
    for (int i = t; i < 3072; i += threads) x[i] = mtp[i];
    __syncthreads();
    for (int i = t / 32; i < 16; i += waves) {
        const float a = linear(w + cd_v + size_t(i) * 3072u, x, 3072);
        if (!(t & 31)) mid_row[i] = a;
    }
}

__global__ __launch_bounds__(threads) void dh_stage2_kernel(const uint16_t* __restrict__ w,
                                                            const uint8_t* __restrict__ mask,
                                                            const float* __restrict__ scratch_mid,
                                                            float* __restrict__ delta) {
    const int row = blockIdx.y, t = threadIdx.x;
    const int i = blockIdx.x * threads + t;
    delta += size_t(row) * 16384u;
    if (row_inactive(mask, row)) {
        delta[i] = 0.f;
        return;
    }
    __shared__ float s_mid[16];
    if (t < 16) s_mid[t] = scratch_mid[size_t(row) * 16u + size_t(t)];
    __syncthreads();
    delta[i] = dot_bf16_lds<16>(w + cd_u + size_t(i) * 16u, s_mid);
}

// Wave-78 Track 3A (Breakthrough #7): 1-thread WV zero-u32 kernel replacing 4-byte
// cudaMemsetAsync in launch_v4_step200_halt_gate / launch_gate_masked so AQL replay sees
// zero Kind::Memset commands and 0 Arg::Opaque signatures even with proxy early-exit active.
__global__ __launch_bounds__(1) void v4_zero_u32_kernel(uint32_t* __restrict__ dst, int count) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dst != nullptr && count > 0) {
        for (int i = 0; i < count; ++i) dst[i] = 0u;
    }
}
} // namespace

void launch_gate(const uint16_t* blob, int m, const float* h, const float* scalars, float tau, uint8_t* mask,
                 cudaStream_t stream) {
    if (m > 0)
        gate_kernel<false, false><<<m, threads, 0, stream>>>(blob, h, scalars, tau, nullptr, mask, nullptr);
}
void launch_gate_masked(const uint16_t* blob, int m, const float* h, const float* scalars, float tau,
                        const uint8_t* in_mask, uint8_t* out_mask, int* d_any_active, cudaStream_t stream) {
    static_assert(sizeof(int) == sizeof(uint32_t), "d_any_active must be 32-bit");
    if (m <= 0) {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        return;
    }
    if (!blob || !h || !out_mask) return;
    if (m == 1) {
        gate_kernel<true, true><<<1, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
    } else {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        gate_kernel<true, false><<<m, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
    }
}
void launch_v4_step200_halt_gate(const float* halt_w, int m, const float* h, float tau,
                                 uint8_t* mask, int* d_any_active, float* d_prob_out, cudaStream_t stream) {
    static_assert(sizeof(int) == sizeof(uint32_t), "d_any_active must be 32-bit");
    if (m <= 0) {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        return;
    }
    if (!halt_w || !h || !mask) return;
    if (m == 1) {
        v4_step200_halt_gate_kernel<true><<<1, threads, 0, stream>>>(
            halt_w, h, tau, mask, d_any_active, d_prob_out);
    } else {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        v4_step200_halt_gate_kernel<false><<<m, threads, 0, stream>>>(
            halt_w, h, tau, mask, d_any_active, d_prob_out);
    }
}
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream,
               bool use_silu) {
    if (m <= 0 || unsigned(pair) >= 8) return;
    if (use_silu) {
        lc_kernel<true><<<m, threads, 0, stream>>>(blob + lc_offset + pair * pair_size, mask, z1, z2, r1, r2,
                                                   keep, out);
    } else {
        lc_kernel<false><<<m, threads, 0, stream>>>(blob + lc_offset + pair * pair_size, mask, z1, z2, r1, r2,
                                                    keep, out);
    }
}
void launch_depth_contrastive_f32(const float* z_base, const float* z_deep, float* z_out,
                                  int m, int width, float gamma, const uint8_t* mask,
                                  cudaStream_t stream) {
    if (m <= 0 || width <= 0 || !z_base || !z_deep || !z_out) return;
    if (gamma == 0.f && z_out == z_deep) return;
    depth_contrastive_f32_kernel<<<m, threads, 0, stream>>>(z_base, z_deep, z_out, width, gamma, mask);
}
void launch_cd(const uint16_t* blob, int m, const uint8_t* mask, const float* base, const float* v4,
               float* out, cudaStream_t stream, float* scratch_mid) {
    if (m <= 0 || !blob || !v4 || !out) return;
    const uint16_t* w = blob + cd_offset;
    if (scratch_mid != nullptr && m <= 65535) {
        const dim3 grid2(3072 / threads, static_cast<unsigned>(m));
        if (base != nullptr) {
            cd_stage1_kernel<true><<<m, threads, 0, stream>>>(w, mask, base, v4, scratch_mid);
            cd_stage2_kernel<true><<<grid2, threads, 0, stream>>>(w, mask, base, v4, scratch_mid, out);
        } else {
            cd_stage1_kernel<false><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid);
            cd_stage2_kernel<false><<<grid2, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid, out);
        }
        return;
    }
    if (base != nullptr) {
        align_kernel<false, true><<<m, threads, 0, stream>>>(w, mask, base, v4, out);
    } else {
        align_kernel<false, false><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, out);
    }
}
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream, float* scratch_mid) {
    if (m <= 0 || !blob || !mtp || !delta) return;
    const uint16_t* w = blob + cd_offset;
    if (scratch_mid != nullptr && m <= 65535) {
        const dim3 grid2(16384 / threads, static_cast<unsigned>(m));
        dh_stage1_kernel<<<m, threads, 0, stream>>>(w, mask, mtp, scratch_mid);
        dh_stage2_kernel<<<grid2, threads, 0, stream>>>(w, mask, scratch_mid, delta);
        return;
    }
    align_kernel<true, true><<<m, threads, 0, stream>>>(w, mask, mtp, nullptr, delta);
}
} // namespace hf::nemochonk::v4_speed
