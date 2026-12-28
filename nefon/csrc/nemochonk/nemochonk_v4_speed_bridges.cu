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

__global__ __launch_bounds__(threads) void lc_kernel(const uint16_t* w, const uint8_t* mask, const float* z1,
                                                     const float* z2, const float* r1, const float* r2,
                                                     const uint16_t* keep, float* out) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row_inactive(mask, row)) return; // warp-0 scalar early exit; inactive scratch is never consumed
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
        if (!(t & 31)) mid[i] = clamped_relu2_limit(a);
    }
    __syncthreads();
    for (int i = t / 32; i < 768; i += waves) {
        float y = linear(w + up + i * 80, mid, 80);
        if (!(t & 31)) {
            int j = row * 768 + i;
            float a = fp32(w[alpha + i]);
            float h = __half2float(__ushort_as_half(keep[j]));
            out[j] = a == 0 ? h : h + a * y;
        }
    }
}

// CD input alignment and optional DH16 logit delta have different inputs and launch points.
template <bool DH>
__global__ __launch_bounds__(threads) void align_kernel(const uint16_t* w, const uint8_t* mask,
                                                        const float* base, const float* v4, float* out) {
    const int row = blockIdx.x, t = threadIdx.x;
    constexpr int rank = DH ? 16 : 64, width = DH ? 16384 : 3072;
    const bool has_base = (base != nullptr);
    if (has_base) base += size_t(row) * 3072u;
    if constexpr (!DH) {
        if (v4 != nullptr) v4 += size_t(row) * 3072u;
    }
    out += size_t(row) * size_t(width);
    if (row_inactive(mask, row)) {
        const float* copy_src = DH ? nullptr : (has_base ? base : v4);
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
        } else {
            x[i] = has_base ? (v4[i] - base[i]) : v4[i];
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
                const float src = has_base ? base[i] : v4[i];
                const float diff = has_base ? (v4[i] - base[i]) : v4[i];
                float d = fp32(w[gamma_cd + i]) * y + fp32(w[beta_cd + i]) * diff;
                out[i] = d == 0.f ? src : src + d;
            }
        }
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
    if (m <= 0) {
        if (d_any_active != nullptr) (void)cudaMemsetAsync(d_any_active, 0, sizeof(int), stream);
        return;
    }
    if (!blob || !h || !out_mask) return;
    if (m == 1) {
        gate_kernel<true, true><<<1, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
    } else {
        if (d_any_active != nullptr) (void)cudaMemsetAsync(d_any_active, 0, sizeof(int), stream);
        gate_kernel<true, false><<<m, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
    }
}
void launch_v4_step200_halt_gate(const float* halt_w, int m, const float* h, float tau,
                                 uint8_t* mask, int* d_any_active, float* d_prob_out, cudaStream_t stream) {
    if (m <= 0) {
        if (d_any_active != nullptr) (void)cudaMemsetAsync(d_any_active, 0, sizeof(int), stream);
        return;
    }
    if (!halt_w || !h || !mask) return;
    if (m == 1) {
        v4_step200_halt_gate_kernel<true><<<1, threads, 0, stream>>>(
            halt_w, h, tau, mask, d_any_active, d_prob_out);
    } else {
        if (d_any_active != nullptr) (void)cudaMemsetAsync(d_any_active, 0, sizeof(int), stream);
        v4_step200_halt_gate_kernel<false><<<m, threads, 0, stream>>>(
            halt_w, h, tau, mask, d_any_active, d_prob_out);
    }
}
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream) {
    if (m > 0 && unsigned(pair) < 8)
        lc_kernel<<<m, threads, 0, stream>>>(blob + lc_offset + pair * pair_size, mask, z1, z2, r1, r2, keep,
                                             out);
}
void launch_cd(const uint16_t* blob, int m, const uint8_t* mask, const float* base, const float* v4,
               float* out, cudaStream_t stream) {
    if (m > 0 && blob && v4 && out)
        align_kernel<false><<<m, threads, 0, stream>>>(blob + cd_offset, mask, base, v4, out);
}
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream) {
    if (m > 0) align_kernel<true><<<m, threads, 0, stream>>>(blob + cd_offset, mask, mtp, nullptr, delta);
}
} // namespace hf::nemochonk::v4_speed
