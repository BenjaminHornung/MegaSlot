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
__device__ float silu(float v) { return v / (1.f + expf(-v)); }

// Same-step gate writes only the scheduling mask. It has no state pointers.
__global__ __launch_bounds__(threads) void gate_kernel(const uint16_t* w, const float* h,
                                                       const float* scalars, float tau, uint8_t* mask) {
    __shared__ float x[3076], sums[waves], mid[64];
    int row = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < 3072; i += threads)
        x[i] = h[row * 3072 + i];
    if (t < 4) x[3072 + t] = scalars ? scalars[row * 4 + t] : 0.f;
    rms(x, 3072, sums);
    for (int i = t / 32; i < 64; i += waves) {
        float a = linear(w + i * 3076, x, 3076) + fp32(w[gate_bias + i]);
        if (!(t & 31)) mid[i] = silu(a);
    }
    __syncthreads();
    if (t < 32) {
        float y = linear(w + gate_out, mid, 64) + fp32(w[gate_out + 64]) + fp32(w[gate_out + 65]);
        float z = expf(-fabsf(y));
        if (t == 0) mask[row] = (y >= 0 ? 1.f / (1.f + z) : z / (1.f + z)) >= tau;
    }
}

__global__ __launch_bounds__(threads) void lc_kernel(const uint16_t* w, const uint8_t* mask, const float* z1,
                                                     const float* z2, const float* r1, const float* r2,
                                                     const uint16_t* keep, float* out) {
    int row = blockIdx.x, t = threadIdx.x;
    if (!mask[row]) return; // inactive scratch is never consumed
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
    int row = blockIdx.x, t = threadIdx.x;
    constexpr int rank = DH ? 16 : 64, width = DH ? 16384 : 3072;
    base += row * 3072;
    out += row * width;
    if (!mask[row]) {
        for (int i = t; i < width; i += threads)
            out[i] = DH ? 0.f : base[i];
        return;
    }
    __shared__ float x[3072], sums[waves], mid[rank];
    if constexpr (!DH) v4 += row * 3072;
    for (int i = t; i < 3072; i += threads)
        x[i] = DH ? base[i] : v4[i] - base[i];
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
                float d = fp32(w[gamma_cd + i]) * y + fp32(w[beta_cd + i]) * (v4[i] - base[i]);
                out[i] = d == 0 ? base[i] : base[i] + d;
            }
        }
    }
}
} // namespace

void launch_gate(const uint16_t* blob, int m, const float* h, const float* scalars, float tau, uint8_t* mask,
                 cudaStream_t stream) {
    if (m > 0) gate_kernel<<<m, threads, 0, stream>>>(blob, h, scalars, tau, mask);
}
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream) {
    if (m > 0 && unsigned(pair) < 8)
        lc_kernel<<<m, threads, 0, stream>>>(blob + lc_offset + pair * pair_size, mask, z1, z2, r1, r2, keep,
                                             out);
}
void launch_cd(const uint16_t* blob, int m, const uint8_t* mask, const float* base, const float* v4,
               float* out, cudaStream_t stream) {
    if (m > 0) align_kernel<false><<<m, threads, 0, stream>>>(blob + cd_offset, mask, base, v4, out);
}
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream) {
    if (m > 0) align_kernel<true><<<m, threads, 0, stream>>>(blob + cd_offset, mask, mtp, nullptr, delta);
}
} // namespace hf::nemochonk::v4_speed
