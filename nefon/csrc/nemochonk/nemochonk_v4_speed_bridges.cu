#define NEFON_V4_SPEED_KERNEL_TU
#include "nemochonk_v4_speed_bridges.cuh"
#include "env_compat.hpp"
#include "m56_fast_path.hpp"
#include <cuda_fp16.h>

namespace hf::nemochonk::v4_speed {
namespace {
constexpr int threads = 256, waves = threads / 32;

inline bool v4s_w96_mall_color_opt_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* s = hf::env::get("NEFON_W96_MALL_COLOR_OPT");
        return s && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    return enabled;
}

template <bool W96_MALL_COLOR_OPT>
__device__ __forceinline__ uint16_t v4s_ld_u16(const uint16_t* uniform_base, size_t elem_off) noexcept {
    if constexpr (W96_MALL_COLOR_OPT) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b16) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
        const uint64_t a = reinterpret_cast<uint64_t>(uniform_base);
        using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
        const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
        return __builtin_amdgcn_raw_buffer_load_b16(rsrc, static_cast<int32_t>(elem_off << 1), 0, 6);
#else
        return uniform_base[elem_off];
#endif
    } else {
        return uniform_base[elem_off];
    }
}

template <bool W96_MALL_COLOR_OPT>
__device__ __forceinline__ uint32_t v4s_ld_u32(const uint16_t* uniform_base, size_t u16_off) noexcept {
    if constexpr (W96_MALL_COLOR_OPT) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
        const uint64_t a = reinterpret_cast<uint64_t>(uniform_base);
        using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
        const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
        return __builtin_amdgcn_raw_buffer_load_b32(rsrc, static_cast<int32_t>(u16_off << 1), 0, 6);
#else
        return *reinterpret_cast<const uint32_t*>(uniform_base + u16_off);
#endif
    } else {
        return *reinterpret_cast<const uint32_t*>(uniform_base + u16_off);
    }
}

template <bool W96_MALL_COLOR_OPT>
__device__ __forceinline__ uint2 v4s_ld_u2(const uint16_t* uniform_base, size_t u16_off) noexcept {
    if constexpr (W96_MALL_COLOR_OPT) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
        const uint64_t a = reinterpret_cast<uint64_t>(uniform_base);
        using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
        const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
        using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
        const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, static_cast<int32_t>(u16_off << 1), 0, 6);
        return make_uint2(v.x, v.y);
#else
        return *reinterpret_cast<const uint2*>(uniform_base + u16_off);
#endif
    } else {
        return *reinterpret_cast<const uint2*>(uniform_base + u16_off);
    }
}

template <bool W96_MALL_COLOR_OPT>
__device__ __forceinline__ float v4s_ld_f32(const float* uniform_base, size_t f32_off) noexcept {
    if constexpr (W96_MALL_COLOR_OPT) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
        const uint64_t a = reinterpret_cast<uint64_t>(uniform_base);
        using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
        const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
        return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, static_cast<int32_t>(f32_off << 2), 0, 6));
#else
        return uniform_base[f32_off];
#endif
    } else {
        return uniform_base[f32_off];
    }
}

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

template <bool W96_MALL_COLOR_OPT = false>
__device__ void rms(float* x, int n, float* sums, const uint16_t* scale_base = nullptr, size_t scale_off = 0) {
    int t = threadIdx.x;
    float sum = 0;
    for (int i = t; i < n; i += threads)
        sum += x[i] * x[i];
    sum = reduce32(sum);
    if (!(t & 31)) sums[t / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(reduce32((t & 31) < waves ? sums[t & 31] : 0.f) / n + 1e-6f);
    for (int i = t; i < n; i += threads)
        x[i] = x[i] * inv * (scale_base ? fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(scale_base, scale_off + size_t(i))) : 1.f);
    __syncthreads();
}

// One wave per matrix row, with adjacent lanes reading adjacent BF16 weights.
template <bool W96_MALL_COLOR_OPT = false>
__device__ float linear(const uint16_t* w_base, size_t w_off, const float* x, int n) {
    float sum = 0;
#pragma unroll 2
    for (int j = threadIdx.x & 31; j < n; j += 32)
        sum += fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w_base, w_off + size_t(j))) * x[j];
    return reduce32(sum);
}
template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ float linear_f32(const float* w_base, size_t w_off, const float* x, int n) {
    float sum = 0.f;
#pragma unroll 2
    for (int j = threadIdx.x & 31; j < n; j += 32)
        sum += v4s_ld_f32<W96_MALL_COLOR_OPT>(w_base, w_off + size_t(j)) * x[j];
    return reduce32(sum);
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float fp32_lo16(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float fp32_hi16(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
// Exact left-to-right BF16 x FP32(LDS) dot product with zero warp reductions.
// Production blob matrices (lc up, cd_b, cd_u) sit at 4 mod 16 bytes (uint32_t-aligned).
// Unroll 4 pipelines 4 uint32_t loads (8 BF16s) in flight while staying <= 25 VGPR (0/0 spills).
template <int N, bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ float dot_bf16_lds(const uint16_t* __restrict__ w_base,
                                              size_t row_off,
                                              const float* __restrict__ s_mid) {
    float acc = 0.f;
    if constexpr ((N & 1) == 0) {
        if ((reinterpret_cast<uintptr_t>(w_base + row_off) & 3u) == 0u) {
#pragma unroll 4
            for (int k = 0; k < N / 2; ++k) {
                const int r = k * 2;
                const uint32_t p = v4s_ld_u32<W96_MALL_COLOR_OPT>(w_base, row_off + size_t(r));
                acc = fmaf(fp32_lo16(p), s_mid[r + 0], acc);
                acc = fmaf(fp32_hi16(p), s_mid[r + 1], acc);
            }
            return acc;
        }
    }
#pragma unroll 1
    for (int r = 0; r < N; ++r) {
        acc = fmaf(fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w_base, row_off + size_t(r))), s_mid[r], acc);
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
template <bool USE_IN_MASK, bool SINGLE_ROW, bool W96_MALL_COLOR_OPT = false>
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
    rms<W96_MALL_COLOR_OPT>(x, 3072, sums);
    for (int i = t / 32; i < 64; i += waves) {
        float a = linear<W96_MALL_COLOR_OPT>(w, size_t(i) * 3076u, x, 3076) +
                  fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(gate_bias + i)));
        if (!(t & 31)) mid[i] = silu(a);
    }
    __syncthreads();
    if (t < 32) {
        float y = linear<W96_MALL_COLOR_OPT>(w, size_t(gate_out), mid, 64) +
                  fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(gate_out + 64))) +
                  fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(gate_out + 65)));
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
template <bool SINGLE_ROW, bool W96_MALL_COLOR_OPT = false>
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
        float a = linear_f32<W96_MALL_COLOR_OPT>(halt_w, size_t(i) * size_t(halt_dim), x, halt_dim) +
                  v4s_ld_f32<W96_MALL_COLOR_OPT>(halt_w, size_t(halt_b0 + i));
        if (!(t & 31)) mid[i] = silu(a);
    }
    __syncthreads();
    if (t < 32) {
        float y = linear_f32<W96_MALL_COLOR_OPT>(halt_w, size_t(halt_w2), mid, halt_hidden) +
                  v4s_ld_f32<W96_MALL_COLOR_OPT>(halt_w, size_t(halt_b2));
        if (t == 0) {
            // Wave-81 Astra §3.2: monotone intersection (active = pre_active & halt_continue).
            // Never overwrite a 0 already set by PreBlock2Gate back to 1.
            const uint8_t pre_active = (mask[row] != 0u) ? 1u : 0u;
            const float prob = sigmoid_stable(y);
            const uint8_t halt_continue = !(prob >= tau) ? 1u : 0u;
            const uint8_t active = static_cast<uint8_t>(pre_active & halt_continue);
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

template <bool USE_SILU, bool W96_MALL_COLOR_OPT = false>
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
    rms<W96_MALL_COLOR_OPT>(x, 768, sums, w, 0u);
    rms<W96_MALL_COLOR_OPT>(x + 768, 768, sums, w, 768u);
    rms<W96_MALL_COLOR_OPT>(x + 1536, 512, sums, w, 1536u);
    for (int i = t / 32; i < 80; i += waves) {
        float a = linear<W96_MALL_COLOR_OPT>(w, size_t(dz + i * 768), x, 768) +
                  linear<W96_MALL_COLOR_OPT>(w, size_t(z2w + i * 768), x + 768, 768) +
                  linear<W96_MALL_COLOR_OPT>(w, size_t(rw + i * 512), x + 1536, 512);
        if (!(t & 31)) mid[i] = USE_SILU ? silu(a) : clamped_relu2_limit(a);
    }
    __syncthreads();
    // All 256 threads compute 3 output dims each directly from mid[80] in LDS (0 warp shuffles).
#pragma unroll 1
    for (int i = t; i < 768; i += threads) {
        const size_t j = size_t(row) * 768u + size_t(i);
        const float a = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(alpha + i)));
        const float h = __half2float(__ushort_as_half(keep[j]));
        out[j] = (a == 0.f) ? h : (h + a * dot_bf16_lds<80, W96_MALL_COLOR_OPT>(w, size_t(up) + size_t(i) * 80u, mid));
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
template <bool DH, bool HAS_BASE = true, bool W96_MALL_COLOR_OPT = false>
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
        rms<W96_MALL_COLOR_OPT>(x, 3072, sums);
    else
        __syncthreads();
    for (int i = t / 32; i < rank; i += waves) {
        float a = linear<W96_MALL_COLOR_OPT>(w, size_t(DH ? cd_v : 0) + size_t(i) * 3072u, x, 3072);
        if (!(t & 31)) mid[i] = DH ? a : silu(a);
    }
    __syncthreads();
    for (int i = t / 32; i < width; i += waves) {
        float y = linear<W96_MALL_COLOR_OPT>(w, size_t(DH ? cd_u : cd_b) + size_t(i) * size_t(rank), mid, rank);
        if (!(t & 31)) {
            if constexpr (DH)
                out[i] = y;
            else {
                const float src = HAS_BASE ? base[i] : v4[i];
                const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
                float d = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(gamma_cd + i))) * y +
                          fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(beta_cd + i))) * diff;
                out[i] = d == 0.f ? src : src + d;
            }
        }
    }
}

// 2-stage multi-CTA CD-DAB and DH16 kernels (used when scratch_mid != nullptr).
// Stage 1 computes mid[row, 0..rank-1]; Stage 2 spreads all output dims across CTAs (0 warp reductions).
template <bool HAS_BASE, bool W96_MALL_COLOR_OPT = false>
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
    rms<W96_MALL_COLOR_OPT>(x, 3072, sums);
    for (int i = t / 32; i < 64; i += waves) {
        const float a = linear<W96_MALL_COLOR_OPT>(w, size_t(i) * 3072u, x, 3072);
        if (!(t & 31)) mid_row[i] = silu(a);
    }
}

template <bool HAS_BASE, bool W96_MALL_COLOR_OPT = false>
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
    const float y = dot_bf16_lds<64, W96_MALL_COLOR_OPT>(w, size_t(cd_b) + size_t(i) * 64u, s_mid);
    const float src = HAS_BASE ? base[i] : v4[i];
    const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
    const float d = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(gamma_cd + i))) * y +
                    fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w, size_t(beta_cd + i))) * diff;
    out[i] = (d == 0.f) ? src : (src + d);
}

template <bool W96_MALL_COLOR_OPT = false>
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
        const float a = linear<W96_MALL_COLOR_OPT>(w, size_t(cd_v) + size_t(i) * 3072u, x, 3072);
        if (!(t & 31)) mid_row[i] = a;
    }
}

template <bool W96_MALL_COLOR_OPT = false>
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
    delta[i] = dot_bf16_lds<16, W96_MALL_COLOR_OPT>(w, size_t(cd_u) + size_t(i) * 16u, s_mid);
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

// ============================================================================
// Wave-80D & Wave-80E (NEFON_V4_W80_FUSED=1):
//   - w80_v4_lc_rmsnorm_wht128_kernel<USE_SILU> (Q1 LC-DMoE + RMSNorm + WHT-128)
//   - w80_v4_gate_early_stop_mshared_kernel<4>  (PreBlock2Gate + early_stop fused)
//   - w80_v4_cd_dab_fused_kernel<HAS_BASE>      (single-launch vectorized CD-DAB)
// Named namespace w80_detail avoids "(anonymous namespace)" truncation in demangled
// tool/AQL names. Zero Arg::Opaque, zero __device__ globals, zero cross-CTA spin-waits.
// ============================================================================
namespace w80_detail {
constexpr float kW80Wht128R = 0.08838834764831844f; // 1 / sqrt(128)

__device__ __forceinline__ int w80_arrive_last(int32_t* slot, int expected) noexcept {
    if (slot == nullptr || expected <= 0) return 0;
#if defined(__HIP_PLATFORM_AMD__)
    const int old = __scoped_atomic_fetch_add(slot, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old == expected - 1) ? 1 : 0;
    if (is_last) __scoped_atomic_store_n(slot, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    return is_last;
#else
    __threadfence();
    const int old = atomicAdd(slot, 1);
    const int is_last = (old == expected - 1) ? 1 : 0;
    if (is_last) *slot = 0;
    return is_last;
#endif
}

__device__ __forceinline__ void w80_acquire_fence() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void w80_wht128_warp_f32(
    float& v0, float& v1, float& v2, float& v3, int lane_id) noexcept {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const uint32_t i0 = __float_as_uint(h0), i1 = __float_as_uint(h1);
        const uint32_t i2 = __float_as_uint(h2), i3 = __float_as_uint(h3);
        const uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        const uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
#if defined(__HIP_PLATFORM_AMD__)
        const uint64_t q01 = __shfl_xor(p01, stride, 32);
        const uint64_t q23 = __shfl_xor(p23, stride, 32);
#else
        const uint64_t q01 = __shfl_xor_sync(0xffffffffu, p01, stride);
        const uint64_t q23 = __shfl_xor_sync(0xffffffffu, p23, stride);
#endif
        const float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xffffffffu));
        const float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        const float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xffffffffu));
        const float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        const uint32_t sm = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sm) + q0;
        h1 = __uint_as_float(i1 ^ sm) + q1;
        h2 = __uint_as_float(i2 ^ sm) + q2;
        h3 = __uint_as_float(i3 ^ sm) + q3;
    }
    v0 = h0 * kW80Wht128R;
    v1 = h1 * kW80Wht128R;
    v2 = h2 * kW80Wht128R;
    v3 = h3 * kW80Wht128R;
}

template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ float w80_linear_bf16_vec4(
    const uint16_t* __restrict__ w_base, size_t w_off, const float* __restrict__ x, int n, int lane) noexcept {
    float sum = 0.f;
    if (((reinterpret_cast<uintptr_t>(w_base + w_off) & 7u) == 0u) && ((n & 3) == 0)) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        const int n4 = n >> 2;
#pragma unroll 2
        for (int j = lane; j < n4; j += 32) {
            const uint2 wv = v4s_ld_u2<W96_MALL_COLOR_OPT>(w_base, w_off + (static_cast<size_t>(j) << 2));
            const float4 xv = x4[j];
            sum = fmaf(fp32_lo16(wv.x), xv.x, sum);
            sum = fmaf(fp32_hi16(wv.x), xv.y, sum);
            sum = fmaf(fp32_lo16(wv.y), xv.z, sum);
            sum = fmaf(fp32_hi16(wv.y), xv.w, sum);
        }
    } else if (((reinterpret_cast<uintptr_t>(w_base + w_off) & 3u) == 0u) && ((n & 1) == 0)) {
        const float2* __restrict__ x2 = reinterpret_cast<const float2*>(x);
        const int n2 = n >> 1;
#pragma unroll 2
        for (int j = lane; j < n2; j += 32) {
            const uint32_t wv = v4s_ld_u32<W96_MALL_COLOR_OPT>(w_base, w_off + (static_cast<size_t>(j) << 1));
            const float2 xv = x2[j];
            sum = fmaf(fp32_lo16(wv), xv.x, sum);
            sum = fmaf(fp32_hi16(wv), xv.y, sum);
        }
    } else {
        for (int j = lane; j < n; j += 32) {
            sum = fmaf(fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(w_base, w_off + static_cast<size_t>(j))), x[j], sum);
        }
    }
    return reduce32(sum);
}

template <bool USE_SILU, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(threads) void w80_v4_lc_rmsnorm_wht128_kernel(
    const uint16_t* __restrict__ pair_w,
    const uint8_t*  __restrict__ mask,
    const float*    __restrict__ z1,
    const float*    __restrict__ z2,
    const float*    __restrict__ r1,
    const float*    __restrict__ r2,
    const uint16_t* __restrict__ keep_f16,
    const float*    __restrict__ routed_norm,
    const half*     __restrict__ routed_suh,
    half*           __restrict__ x_rot_out,
    float           eps,
    const int32_t*  __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x[2048];
    __shared__ float s_sums[3][waves];
    __shared__ float s_inv[3];
    __shared__ float s_mid[80];

    const size_t z_off = static_cast<size_t>(row) * 768u;
    const bool inactive = (mask != nullptr) && (mask[row] == 0u);

    float sq_out = 0.f;
    if (inactive) {
        for (int i = tid; i < 768; i += threads) {
            const float h = __half2float(__ushort_as_half(keep_f16[z_off + static_cast<size_t>(i)]));
            s_x[i] = h;
            sq_out = fmaf(h, h, sq_out);
        }
    } else {
        const size_t r_off = static_cast<size_t>(row) * 512u;
        float sq_dz = 0.f, sq_z2 = 0.f, sq_dr = 0.f;
        for (int i = tid; i < 768; i += threads) {
            const float v2 = z2[z_off + static_cast<size_t>(i)];
            const float vd = v2 - z1[z_off + static_cast<size_t>(i)];
            s_x[i]       = vd;
            s_x[768 + i] = v2;
            sq_dz = fmaf(vd, vd, sq_dz);
            sq_z2 = fmaf(v2, v2, sq_z2);
        }
        for (int i = tid; i < 512; i += threads) {
            const float vr = r2[r_off + static_cast<size_t>(i)] - r1[r_off + static_cast<size_t>(i)];
            s_x[1536 + i] = vr;
            sq_dr = fmaf(vr, vr, sq_dr);
        }
        sq_dz = reduce32(sq_dz);
        sq_z2 = reduce32(sq_z2);
        sq_dr = reduce32(sq_dr);
        if (lane == 0) {
            s_sums[0][warp] = sq_dz;
            s_sums[1][warp] = sq_z2;
            s_sums[2][warp] = sq_dr;
        }
        __syncthreads();
        if (tid < 3) {
            const float n_inv = (tid < 2) ? (1.f / 768.f) : (1.f / 512.f);
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < waves; ++w) tot += s_sums[tid][w];
            s_inv[tid] = rsqrtf(tot * n_inv + 1e-6f);
        }
        __syncthreads();

        const float inv0 = s_inv[0], inv1 = s_inv[1], inv2 = s_inv[2];
        for (int i = tid; i < 768; i += threads) {
            s_x[i]       = s_x[i]       * inv0 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, static_cast<size_t>(i)));
            s_x[768 + i] = s_x[768 + i] * inv1 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, 768u + static_cast<size_t>(i)));
        }
        for (int i = tid; i < 512; i += threads) {
            s_x[1536 + i] = s_x[1536 + i] * inv2 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, 1536u + static_cast<size_t>(i)));
        }
        __syncthreads();

        for (int h = warp; h < 80; h += waves) {
            const float a =
                w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(dz)  + static_cast<size_t>(h) * 768u, s_x,        768, lane) +
                w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(z2w) + static_cast<size_t>(h) * 768u, s_x + 768,  768, lane) +
                w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(rw)  + static_cast<size_t>(h) * 512u, s_x + 1536, 512, lane);
            if (lane == 0) s_mid[h] = USE_SILU ? silu(a) : clamped_relu2_limit(a);
        }
        __syncthreads();

        for (int i = tid; i < 768; i += threads) {
            const float a = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, size_t(alpha + i)));
            const float h = __half2float(__ushort_as_half(keep_f16[z_off + static_cast<size_t>(i)]));
            const float y = (a == 0.f) ? h : (h + a * dot_bf16_lds<80, W96_MALL_COLOR_OPT>(pair_w, size_t(up) + static_cast<size_t>(i) * 80u, s_mid));
            s_x[i] = y;
            sq_out = fmaf(y, y, sq_out);
        }
    }

    sq_out = reduce32(sq_out);
    if (lane == 0) s_sums[0][warp] = sq_out;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < waves; ++w) tot += s_sums[0][w];
        s_inv[0] = rsqrtf(tot / 768.f + eps);
    }
    __syncthreads();

    if (warp < 6) {
        const float inv = s_inv[0];
        const int col = (warp << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(s_x + col);
        const float4 nw = __ldg(reinterpret_cast<const float4*>(routed_norm + col));
        const uint2  sv = __ldg(reinterpret_cast<const uint2*>(routed_suh + col));
        const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = (xf.x * inv * nw.x) * __low2float(s0);
        float v1 = (xf.y * inv * nw.y) * __high2float(s0);
        float v2 = (xf.z * inv * nw.z) * __low2float(s1);
        float v3 = (xf.w * inv * nw.w) * __high2float(s1);
        w80_wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(x_rot_out + z_off + static_cast<size_t>(col)) = ov;
    }
}

template <int M_CAP, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(threads) void w80_v4_gate_early_stop_mshared_kernel(
    const uint16_t* __restrict__ gate_w,
    const float*    __restrict__ h,
    const float*    __restrict__ scalars,
    float           tau,
    int             M,
    float*          __restrict__ scratch_mid,
    int32_t*        __restrict__ scratch_done,
    uint8_t*        __restrict__ mask_out,
    int32_t*        __restrict__ d_early_stop,
    int32_t*        __restrict__ counters)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    const int cta  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hid  = cta * waves + warp;

    __shared__ alignas(16) float s_x[M_CAP][3076];
    __shared__ float s_red[waves];
    __shared__ int   s_is_last;

    for (int m = 0; m < M; ++m) {
        const size_t h_off = static_cast<size_t>(m) * 3072u;
        float sq = 0.f;
        for (int i = tid; i < 3072; i += threads) {
            const float v = h[h_off + static_cast<size_t>(i)];
            s_x[m][i] = v;
            sq = fmaf(v, v, sq);
        }
        if (tid < 4) s_x[m][3072 + tid] = scalars ? scalars[static_cast<size_t>(m) * 4u + tid] : 0.f;
        sq = reduce32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float tot = reduce32((lane < waves) ? s_red[lane] : 0.f);
        const float inv = rsqrtf(tot / 3072.f + 1e-6f);
        for (int i = tid; i < 3072; i += threads) s_x[m][i] *= inv;
        __syncthreads();
    }

    const size_t w_row_off = static_cast<size_t>(hid) * 3076u;
    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.f;

    for (int j = lane; j < 769; j += 32) {
        const uint2 wv = v4s_ld_u2<W96_MALL_COLOR_OPT>(gate_w, w_row_off + (static_cast<size_t>(j) << 2));
        const float w0 = fp32_lo16(wv.x);
        const float w1 = fp32_hi16(wv.x);
        const float w2 = fp32_lo16(wv.y);
        const float w3 = fp32_hi16(wv.y);
        const int base = j << 2;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const float4 xv = *reinterpret_cast<const float4*>(&s_x[m][base]);
                acc[m] = fmaf(w0, xv.x, acc[m]);
                acc[m] = fmaf(w1, xv.y, acc[m]);
                acc[m] = fmaf(w2, xv.z, acc[m]);
                acc[m] = fmaf(w3, xv.w, acc[m]);
            }
        }
    }
    const float b1 = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_bias + hid)));
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
            const float sum = reduce32(acc[m]) + b1;
            if (lane == 0) scratch_mid[static_cast<size_t>(m) * 64u + static_cast<size_t>(hid)] = silu(sum);
        }
    }

    __syncthreads();
    if (tid == 0) s_is_last = w80_arrive_last(&scratch_done[0], 8);
    __syncthreads();
    if (!s_is_last) return;
    w80_acquire_fence();

    if (warp < M) {
        const float* mid_row = scratch_mid + static_cast<size_t>(warp) * 64u;
        const float y = w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out), mid_row, 64, lane) +
                        fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out + 64))) +
                        fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out + 65)));
        if (lane == 0) {
            const uint8_t active = (sigmoid_stable(y) >= tau) ? 1u : 0u;
            mask_out[warp] = active;
            s_red[warp] = static_cast<float>(active);
        }
    }
    __syncthreads();
    if (tid == 0 && d_early_stop != nullptr) {
        int any = 0;
        for (int m = 0; m < M; ++m) any |= (s_red[m] != 0.f);
        const int es = (any == 0) ? 1 : 0;
        d_early_stop[0] = es;
        if (counters != nullptr) {
            atomicAdd(&counters[0], 1);
            if (es) atomicAdd(&counters[1], 1);
        }
    }
}

// Wave-82 P1 #3: Single 8-CTA M-shared PreBlock2Gate for M in {5, 6}.
// Chunks M in tiles of 3 rows (3 * 3076 * 4 = 36,912 B LDS, staying well under 64 KiB)
// with 0-ULP exact FP32 math and a single cross-CTA arrival barrier.
template <bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(threads) void w80_v4_gate_early_stop_m56_kernel(
    const uint16_t* __restrict__ gate_w,
    const float*    __restrict__ h,
    const float*    __restrict__ scalars,
    float           tau,
    int             M,
    float*          __restrict__ scratch_mid,
    int32_t*        __restrict__ scratch_done,
    uint8_t*        __restrict__ mask_out,
    int32_t*        __restrict__ d_early_stop,
    int32_t*        __restrict__ counters)
{
    constexpr int CHUNK = 3;
    const int cta  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hid  = cta * waves + warp;

    __shared__ alignas(16) float s_x[CHUNK][3076];
    __shared__ float s_red[waves];
    __shared__ int   s_is_last;

    const float b1 = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_bias + hid)));
    const size_t w_row_off = static_cast<size_t>(hid) * 3076u;

    for (int m_base = 0; m_base < M; m_base += CHUNK) {
        const int chunk = min(CHUNK, M - m_base);
        for (int r = 0; r < chunk; ++r) {
            const int m = m_base + r;
            const size_t h_off = static_cast<size_t>(m) * 3072u;
            float sq = 0.f;
            for (int i = tid; i < 3072; i += threads) {
                const float v = h[h_off + static_cast<size_t>(i)];
                s_x[r][i] = v;
                sq = fmaf(v, v, sq);
            }
            if (tid < 4) s_x[r][3072 + tid] = scalars ? scalars[static_cast<size_t>(m) * 4u + tid] : 0.f;
            sq = reduce32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            const float tot = reduce32((lane < waves) ? s_red[lane] : 0.f);
            const float inv = rsqrtf(tot / 3072.f + 1e-6f);
            for (int i = tid; i < 3072; i += threads) s_x[r][i] *= inv;
            __syncthreads();
        }

        float acc[CHUNK];
#pragma unroll
        for (int r = 0; r < CHUNK; ++r) acc[r] = 0.f;
        for (int j = lane; j < 769; j += 32) {
            const uint2 wv = v4s_ld_u2<W96_MALL_COLOR_OPT>(gate_w, w_row_off + (static_cast<size_t>(j) << 2));
            const float w0 = fp32_lo16(wv.x);
            const float w1 = fp32_hi16(wv.x);
            const float w2 = fp32_lo16(wv.y);
            const float w3 = fp32_hi16(wv.y);
            const int base = j << 2;
#pragma unroll
            for (int r = 0; r < CHUNK; ++r) {
                if (r < chunk) {
                    const float4 xv = *reinterpret_cast<const float4*>(&s_x[r][base]);
                    acc[r] = fmaf(w0, xv.x, acc[r]);
                    acc[r] = fmaf(w1, xv.y, acc[r]);
                    acc[r] = fmaf(w2, xv.z, acc[r]);
                    acc[r] = fmaf(w3, xv.w, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            if (r < chunk) {
                const float sum = reduce32(acc[r]) + b1;
                if (lane == 0) scratch_mid[static_cast<size_t>(m_base + r) * 64u + static_cast<size_t>(hid)] = silu(sum);
            }
        }
        __syncthreads();
    }

    if (tid == 0) s_is_last = w80_arrive_last(&scratch_done[0], 8);
    __syncthreads();
    if (!s_is_last) return;
    w80_acquire_fence();

    if (warp < M) {
        const float* mid_row = scratch_mid + static_cast<size_t>(warp) * 64u;
        const float y = w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out), mid_row, 64, lane) +
                        fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out + 64))) +
                        fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(gate_w, size_t(gate_out + 65)));
        if (lane == 0) {
            const uint8_t active = (sigmoid_stable(y) >= tau) ? 1u : 0u;
            mask_out[warp] = active;
            s_red[warp] = static_cast<float>(active);
        }
    }
    __syncthreads();
    if (tid == 0 && d_early_stop != nullptr) {
        int any = 0;
        for (int m = 0; m < M; ++m) any |= (s_red[m] != 0.f);
        const int es = (any == 0) ? 1 : 0;
        d_early_stop[0] = es;
        if (counters != nullptr) {
            atomicAdd(&counters[0], 1);
            if (es) atomicAdd(&counters[1], 1);
        }
    }
}

template <bool HAS_BASE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(threads) void w80_v4_cd_dab_fused_kernel(
    const uint16_t* __restrict__ cd_w,
    const uint8_t*  __restrict__ mask,
    const float*    __restrict__ base,
    const float*    __restrict__ v4,
    float*          __restrict__ out)
{
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (HAS_BASE) base += static_cast<size_t>(row) * 3072u;
    v4  += static_cast<size_t>(row) * 3072u;
    out += static_cast<size_t>(row) * 3072u;

    if (mask != nullptr && mask[row] == 0u) {
        const float* src = HAS_BASE ? base : v4;
        if (((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
            for (int i = tid; i < 768; i += threads) {
                reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(src)[i];
            }
        } else {
            for (int i = tid; i < 3072; i += threads) out[i] = src[i];
        }
        return;
    }

    __shared__ alignas(16) float s_x[3072];
    __shared__ float s_sums[waves];
    __shared__ float s_mid[64];

    float sq = 0.f;
    for (int i = tid; i < 3072; i += threads) {
        const float d = HAS_BASE ? (v4[i] - base[i]) : v4[i];
        s_x[i] = d;
        sq = fmaf(d, d, sq);
    }
    sq = reduce32(sq);
    if (lane == 0) s_sums[warp] = sq;
    __syncthreads();
    const float tot = reduce32((lane < waves) ? s_sums[lane] : 0.f);
    const float inv = rsqrtf(tot / 3072.f + 1e-6f);
    for (int i = tid; i < 3072; i += threads) s_x[i] *= inv;
    __syncthreads();

    for (int r = warp; r < 64; r += waves) {
        const float a = w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(cd_w, static_cast<size_t>(r) * 3072u, s_x, 3072, lane);
        if (lane == 0) s_mid[r] = silu(a);
    }
    __syncthreads();

    for (int i = tid; i < 3072; i += threads) {
        const float y = dot_bf16_lds<64, W96_MALL_COLOR_OPT>(cd_w, size_t(cd_b) + static_cast<size_t>(i) * 64u, s_mid);
        const float src = HAS_BASE ? base[i] : v4[i];
        const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
        const float d = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(cd_w, size_t(gamma_cd + i))) * y +
                        fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(cd_w, size_t(beta_cd + i))) * diff;
        out[i] = (d == 0.f) ? src : (src + d);
    }
}
// Wave-106 Track-10 (NEFON_V4_BRIDGES_MULTICTA=1): multi-CTA split kernels for
// w80_v4_lc_rmsnorm_wht128 (4 -> 80 / 48 CTAs @ M=4) and w80_v4_cd_dab (1..4 -> 16..64 / 24..96 CTAs).
// Wait-free self-resetting arrival counter (no spin-waits, graph-capturable, 0-ULP matmul parity).
template <bool USE_SILU, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(lc_mcta_s1_threads) void w80_v4_lc_rmsnorm_wht128_s1_kernel(
    const uint16_t* __restrict__ pair_w,
    const uint8_t*  __restrict__ mask,
    const float*    __restrict__ z1,
    const float*    __restrict__ z2,
    const float*    __restrict__ r1,
    const float*    __restrict__ r2,
    float*          __restrict__ lc_mid,
    const int32_t*  __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int row  = static_cast<int>(blockIdx.y);
    if (mask != nullptr && mask[row] == 0u) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = static_cast<int>(blockIdx.x) * lc_mcta_s1_waves + warp;

    __shared__ alignas(16) float s_x[2048];
    __shared__ float s_sums[3][lc_mcta_s1_waves];
    __shared__ float s_inv[3];

    const size_t z_off = static_cast<size_t>(row) * 768u;
    const size_t r_off = static_cast<size_t>(row) * 512u;
    float sq_dz = 0.f, sq_z2 = 0.f, sq_dr = 0.f;
    for (int i = tid; i < 768; i += lc_mcta_s1_threads) {
        const float v2 = z2[z_off + static_cast<size_t>(i)];
        const float vd = v2 - z1[z_off + static_cast<size_t>(i)];
        s_x[i]       = vd;
        s_x[768 + i] = v2;
        sq_dz = fmaf(vd, vd, sq_dz);
        sq_z2 = fmaf(v2, v2, sq_z2);
    }
    for (int i = tid; i < 512; i += lc_mcta_s1_threads) {
        const float vr = r2[r_off + static_cast<size_t>(i)] - r1[r_off + static_cast<size_t>(i)];
        s_x[1536 + i] = vr;
        sq_dr = fmaf(vr, vr, sq_dr);
    }
    sq_dz = reduce32(sq_dz);
    sq_z2 = reduce32(sq_z2);
    sq_dr = reduce32(sq_dr);
    if (lane == 0) {
        s_sums[0][warp] = sq_dz;
        s_sums[1][warp] = sq_z2;
        s_sums[2][warp] = sq_dr;
    }
    __syncthreads();
    if (tid < 3) {
        const float n_inv = (tid < 2) ? (1.f / 768.f) : (1.f / 512.f);
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < lc_mcta_s1_waves; ++w) tot += s_sums[tid][w];
        s_inv[tid] = rsqrtf(tot * n_inv + 1e-6f);
    }
    __syncthreads();

    const float inv0 = s_inv[0], inv1 = s_inv[1], inv2 = s_inv[2];
    for (int i = tid; i < 768; i += lc_mcta_s1_threads) {
        s_x[i]       = s_x[i]       * inv0 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, static_cast<size_t>(i)));
        s_x[768 + i] = s_x[768 + i] * inv1 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, 768u + static_cast<size_t>(i)));
    }
    for (int i = tid; i < 512; i += lc_mcta_s1_threads) {
        s_x[1536 + i] = s_x[1536 + i] * inv2 * fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, 1536u + static_cast<size_t>(i)));
    }
    __syncthreads();

    const float a =
        w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(dz)  + static_cast<size_t>(h) * 768u, s_x,        768, lane) +
        w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(z2w) + static_cast<size_t>(h) * 768u, s_x + 768,  768, lane) +
        w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(pair_w, size_t(rw)  + static_cast<size_t>(h) * 512u, s_x + 1536, 512, lane);
    if (lane == 0) {
        lc_mid[static_cast<size_t>(row) * 80u + static_cast<size_t>(h)] =
            USE_SILU ? silu(a) : clamped_relu2_limit(a);
    }
}

template <bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(lc_mcta_s2_threads) void w80_v4_lc_rmsnorm_wht128_s2_kernel(
    const uint16_t* __restrict__ pair_w,
    const uint8_t*  __restrict__ mask,
    const uint16_t* __restrict__ keep_f16,
    const float*    __restrict__ routed_norm,
    const half*     __restrict__ routed_suh,
    half*           __restrict__ x_rot_out,
    const float*    __restrict__ lc_mid,
    float*          __restrict__ lc_y,
    float*          __restrict__ lc_sq,
    int32_t*        __restrict__ lc_done,
    float           eps,
    const int32_t*  __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int blk  = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i    = blk * lc_mcta_s2_cols_per_cta + tid;
    const size_t z_off = static_cast<size_t>(row) * 768u;
    const bool inactive = (mask != nullptr) && (mask[row] == 0u);

    __shared__ float s_mid[80];
    __shared__ float s_red[lc_mcta_s2_waves];
    __shared__ float s_inv;
    __shared__ int   s_is_last;

    if (!inactive) {
        s_mid[tid] = lc_mid[static_cast<size_t>(row) * 80u + static_cast<size_t>(tid)];
        if (tid + lc_mcta_s2_threads < 80) {
            s_mid[tid + lc_mcta_s2_threads] =
                lc_mid[static_cast<size_t>(row) * 80u + static_cast<size_t>(tid + lc_mcta_s2_threads)];
        }
        __syncthreads();
    }

    float y = 0.f;
    if (inactive) {
        y = __half2float(__ushort_as_half(keep_f16[z_off + static_cast<size_t>(i)]));
    } else {
        const float a = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(pair_w, size_t(alpha + i)));
        const float h = __half2float(__ushort_as_half(keep_f16[z_off + static_cast<size_t>(i)]));
        y = (a == 0.f) ? h : (h + a * dot_bf16_lds<80, W96_MALL_COLOR_OPT>(pair_w, size_t(up) + static_cast<size_t>(i) * 80u, s_mid));
    }
    lc_y[z_off + static_cast<size_t>(i)] = y;

    const float sq = reduce32(y * y);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float btot = 0.f;
#pragma unroll
        for (int w = 0; w < lc_mcta_s2_waves; ++w) btot += s_red[w];
        lc_sq[static_cast<size_t>(row) * static_cast<size_t>(lc_mcta_s2_ctas_per_row) + static_cast<size_t>(blk)] = btot;
    }
    __syncthreads();

    if (tid == 0) s_is_last = w80_arrive_last(&lc_done[row], lc_mcta_s2_ctas_per_row);
    __syncthreads();
    if (!s_is_last) return;
    w80_acquire_fence();

    if (tid == 0) {
        const float* sq_row = lc_sq + static_cast<size_t>(row) * static_cast<size_t>(lc_mcta_s2_ctas_per_row);
        float tot = 0.f;
#pragma unroll
        for (int b = 0; b < lc_mcta_s2_ctas_per_row; ++b) tot += sq_row[b];
        s_inv = rsqrtf(tot / 768.f + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int wb = warp; wb < 6; wb += lc_mcta_s2_waves) {
        const int col = (wb << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(lc_y + z_off + static_cast<size_t>(col));
        const float4 nw = __ldg(reinterpret_cast<const float4*>(routed_norm + col));
        const uint2  sv = __ldg(reinterpret_cast<const uint2*>(routed_suh + col));
        const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = (xf.x * inv * nw.x) * __low2float(s0);
        float v1 = (xf.y * inv * nw.y) * __high2float(s0);
        float v2 = (xf.z * inv * nw.z) * __low2float(s1);
        float v3 = (xf.w * inv * nw.w) * __high2float(s1);
        w80_wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(x_rot_out + z_off + static_cast<size_t>(col)) = ov;
    }
}

template <bool HAS_BASE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(cd_mcta_s1_threads) void w80_v4_cd_dab_s1_kernel(
    const uint16_t* __restrict__ cd_w,
    const uint8_t*  __restrict__ mask,
    const float*    __restrict__ base,
    const float*    __restrict__ v4,
    float*          __restrict__ scratch_mid)
{
    const int row  = static_cast<int>(blockIdx.y);
    if (mask != nullptr && mask[row] == 0u) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * cd_mcta_s1_waves + warp;

    if constexpr (HAS_BASE) base += static_cast<size_t>(row) * 3072u;
    v4 += static_cast<size_t>(row) * 3072u;

    __shared__ alignas(16) float s_x[3072];
    __shared__ float s_sums[cd_mcta_s1_waves];

    float sq = 0.f;
    for (int i = tid; i < 3072; i += cd_mcta_s1_threads) {
        const float d = HAS_BASE ? (v4[i] - base[i]) : v4[i];
        s_x[i] = d;
        sq = fmaf(d, d, sq);
    }
    sq = reduce32(sq);
    if (lane == 0) s_sums[warp] = sq;
    __syncthreads();
    const float tot = reduce32((lane < cd_mcta_s1_waves) ? s_sums[lane] : 0.f);
    const float inv = rsqrtf(tot / 3072.f + 1e-6f);
    for (int i = tid; i < 3072; i += cd_mcta_s1_threads) s_x[i] *= inv;
    __syncthreads();

    const float a = w80_linear_bf16_vec4<W96_MALL_COLOR_OPT>(cd_w, static_cast<size_t>(r) * 3072u, s_x, 3072, lane);
    if (lane == 0) scratch_mid[static_cast<size_t>(row) * 64u + static_cast<size_t>(r)] = silu(a);
}

template <bool HAS_BASE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(cd_mcta_s2_threads) void w80_v4_cd_dab_s2_kernel(
    const uint16_t* __restrict__ cd_w,
    const uint8_t*  __restrict__ mask,
    const float*    __restrict__ base,
    const float*    __restrict__ v4,
    const float*    __restrict__ scratch_mid,
    float*          __restrict__ out)
{
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int i   = static_cast<int>(blockIdx.x) * cd_mcta_s2_threads + tid;

    if constexpr (HAS_BASE) base += static_cast<size_t>(row) * 3072u;
    v4  += static_cast<size_t>(row) * 3072u;
    out += static_cast<size_t>(row) * 3072u;

    if (mask != nullptr && mask[row] == 0u) {
        out[i] = HAS_BASE ? base[i] : v4[i];
        return;
    }

    __shared__ float s_mid[64];
    if (tid < 64) s_mid[tid] = scratch_mid[static_cast<size_t>(row) * 64u + static_cast<size_t>(tid)];
    __syncthreads();

    const float y = dot_bf16_lds<64, W96_MALL_COLOR_OPT>(cd_w, size_t(cd_b) + static_cast<size_t>(i) * 64u, s_mid);
    const float src = HAS_BASE ? base[i] : v4[i];
    const float diff = HAS_BASE ? (v4[i] - base[i]) : v4[i];
    const float d = fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(cd_w, size_t(gamma_cd + i))) * y +
                    fp32(v4s_ld_u16<W96_MALL_COLOR_OPT>(cd_w, size_t(beta_cd + i))) * diff;
    out[i] = (d == 0.f) ? src : (src + d);
}
} // namespace w80_detail

void launch_gate(const uint16_t* blob, int m, const float* h, const float* scalars, float tau, uint8_t* mask,
                 cudaStream_t stream) {
    if (m <= 0) return;
    if (v4s_w96_mall_color_opt_enabled()) {
        gate_kernel<false, false, true><<<m, threads, 0, stream>>>(blob, h, scalars, tau, nullptr, mask, nullptr);
    } else {
        gate_kernel<false, false, false><<<m, threads, 0, stream>>>(blob, h, scalars, tau, nullptr, mask, nullptr);
    }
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
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (m == 1) {
        if (w96) gate_kernel<true, true, true><<<1, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
        else     gate_kernel<true, true, false><<<1, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
    } else {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        if (w96) gate_kernel<true, false, true><<<m, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
        else     gate_kernel<true, false, false><<<m, threads, 0, stream>>>(blob, h, scalars, tau, in_mask, out_mask, d_any_active);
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
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (m == 1) {
        if (w96) v4_step200_halt_gate_kernel<true, true><<<1, threads, 0, stream>>>(halt_w, h, tau, mask, d_any_active, d_prob_out);
        else     v4_step200_halt_gate_kernel<true, false><<<1, threads, 0, stream>>>(halt_w, h, tau, mask, d_any_active, d_prob_out);
    } else {
        if (d_any_active != nullptr) {
            v4_zero_u32_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(d_any_active), 1);
        }
        if (w96) v4_step200_halt_gate_kernel<false, true><<<m, threads, 0, stream>>>(halt_w, h, tau, mask, d_any_active, d_prob_out);
        else     v4_step200_halt_gate_kernel<false, false><<<m, threads, 0, stream>>>(halt_w, h, tau, mask, d_any_active, d_prob_out);
    }
}
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream,
               bool use_silu) {
    if (m <= 0 || unsigned(pair) >= 8) return;
    const uint16_t* pw = blob + lc_offset + pair * pair_size;
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (use_silu) {
        if (w96) lc_kernel<true, true><<<m, threads, 0, stream>>>(pw, mask, z1, z2, r1, r2, keep, out);
        else     lc_kernel<true, false><<<m, threads, 0, stream>>>(pw, mask, z1, z2, r1, r2, keep, out);
    } else {
        if (w96) lc_kernel<false, true><<<m, threads, 0, stream>>>(pw, mask, z1, z2, r1, r2, keep, out);
        else     lc_kernel<false, false><<<m, threads, 0, stream>>>(pw, mask, z1, z2, r1, r2, keep, out);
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
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (scratch_mid != nullptr && m <= 65535) {
        const dim3 grid2(3072 / threads, static_cast<unsigned>(m));
        if (base != nullptr) {
            if (w96) {
                cd_stage1_kernel<true, true><<<m, threads, 0, stream>>>(w, mask, base, v4, scratch_mid);
                cd_stage2_kernel<true, true><<<grid2, threads, 0, stream>>>(w, mask, base, v4, scratch_mid, out);
            } else {
                cd_stage1_kernel<true, false><<<m, threads, 0, stream>>>(w, mask, base, v4, scratch_mid);
                cd_stage2_kernel<true, false><<<grid2, threads, 0, stream>>>(w, mask, base, v4, scratch_mid, out);
            }
        } else {
            if (w96) {
                cd_stage1_kernel<false, true><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid);
                cd_stage2_kernel<false, true><<<grid2, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid, out);
            } else {
                cd_stage1_kernel<false, false><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid);
                cd_stage2_kernel<false, false><<<grid2, threads, 0, stream>>>(w, mask, nullptr, v4, scratch_mid, out);
            }
        }
        return;
    }
    if (base != nullptr) {
        if (w96) align_kernel<false, true, true><<<m, threads, 0, stream>>>(w, mask, base, v4, out);
        else     align_kernel<false, true, false><<<m, threads, 0, stream>>>(w, mask, base, v4, out);
    } else {
        if (w96) align_kernel<false, false, true><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, out);
        else     align_kernel<false, false, false><<<m, threads, 0, stream>>>(w, mask, nullptr, v4, out);
    }
}
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream, float* scratch_mid) {
    if (m <= 0 || !blob || !mtp || !delta) return;
    const uint16_t* w = blob + cd_offset;
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (scratch_mid != nullptr && m <= 65535) {
        const dim3 grid2(16384 / threads, static_cast<unsigned>(m));
        if (w96) {
            dh_stage1_kernel<true><<<m, threads, 0, stream>>>(w, mask, mtp, scratch_mid);
            dh_stage2_kernel<true><<<grid2, threads, 0, stream>>>(w, mask, scratch_mid, delta);
        } else {
            dh_stage1_kernel<false><<<m, threads, 0, stream>>>(w, mask, mtp, scratch_mid);
            dh_stage2_kernel<false><<<grid2, threads, 0, stream>>>(w, mask, scratch_mid, delta);
        }
        return;
    }
    if (w96) align_kernel<true, true, true><<<m, threads, 0, stream>>>(w, mask, mtp, nullptr, delta);
    else     align_kernel<true, true, false><<<m, threads, 0, stream>>>(w, mask, mtp, nullptr, delta);
}

void launch_w80_lc_rmsnorm_wht128(
    const uint16_t* blob, int m, int pair, const uint8_t* mask,
    const float* z1, const float* z2, const float* r1, const float* r2,
    const uint16_t* keep_f16, const float* routed_norm, const half* routed_suh,
    half* x_rot_out, float eps, const int32_t* d_early_stop,
    cudaStream_t stream, bool use_silu,
    void* multicta_scratch, int multicta_cap_rows)
{
    if (m <= 0 || unsigned(pair) >= 8u || !blob || !z1 || !z2 || !r1 || !r2 ||
        !keep_f16 || !routed_norm || !routed_suh || !x_rot_out) return;
    const uint16_t* pair_w = blob + lc_offset + static_cast<size_t>(pair) * pair_size;
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (multicta_scratch != nullptr && multicta_cap_rows >= m && m <= 65535) {
        const LcMctaScratchLayout lay = compute_lc_mcta_scratch_layout(multicta_cap_rows);
        uint8_t* sb = static_cast<uint8_t*>(multicta_scratch);
        float* lc_mid = reinterpret_cast<float*>(sb + lay.off_mid);
        float* lc_y = reinterpret_cast<float*>(sb + lay.off_y);
        float* lc_sq = reinterpret_cast<float*>(sb + lay.off_sq);
        int32_t* lc_done = reinterpret_cast<int32_t*>(sb + lay.off_done);
        const dim3 grid1(static_cast<unsigned>(lc_mcta_s1_ctas_per_row), static_cast<unsigned>(m));
        const dim3 grid2(static_cast<unsigned>(lc_mcta_s2_ctas_per_row), static_cast<unsigned>(m));
        if (use_silu) {
            if (w96) {
                w80_detail::w80_v4_lc_rmsnorm_wht128_s1_kernel<true, true><<<grid1, lc_mcta_s1_threads, 0, stream>>>(
                    pair_w, mask, z1, z2, r1, r2, lc_mid, d_early_stop);
            } else {
                w80_detail::w80_v4_lc_rmsnorm_wht128_s1_kernel<true, false><<<grid1, lc_mcta_s1_threads, 0, stream>>>(
                    pair_w, mask, z1, z2, r1, r2, lc_mid, d_early_stop);
            }
        } else {
            if (w96) {
                w80_detail::w80_v4_lc_rmsnorm_wht128_s1_kernel<false, true><<<grid1, lc_mcta_s1_threads, 0, stream>>>(
                    pair_w, mask, z1, z2, r1, r2, lc_mid, d_early_stop);
            } else {
                w80_detail::w80_v4_lc_rmsnorm_wht128_s1_kernel<false, false><<<grid1, lc_mcta_s1_threads, 0, stream>>>(
                    pair_w, mask, z1, z2, r1, r2, lc_mid, d_early_stop);
            }
        }
        if (w96) {
            w80_detail::w80_v4_lc_rmsnorm_wht128_s2_kernel<true><<<grid2, lc_mcta_s2_threads, 0, stream>>>(
                pair_w, mask, keep_f16, routed_norm, routed_suh, x_rot_out,
                lc_mid, lc_y, lc_sq, lc_done, eps, d_early_stop);
        } else {
            w80_detail::w80_v4_lc_rmsnorm_wht128_s2_kernel<false><<<grid2, lc_mcta_s2_threads, 0, stream>>>(
                pair_w, mask, keep_f16, routed_norm, routed_suh, x_rot_out,
                lc_mid, lc_y, lc_sq, lc_done, eps, d_early_stop);
        }
        return;
    }
    if (use_silu) {
        if (w96) {
            w80_detail::w80_v4_lc_rmsnorm_wht128_kernel<true, true><<<m, threads, 0, stream>>>(
                pair_w, mask, z1, z2, r1, r2, keep_f16, routed_norm, routed_suh,
                x_rot_out, eps, d_early_stop);
        } else {
            w80_detail::w80_v4_lc_rmsnorm_wht128_kernel<true, false><<<m, threads, 0, stream>>>(
                pair_w, mask, z1, z2, r1, r2, keep_f16, routed_norm, routed_suh,
                x_rot_out, eps, d_early_stop);
        }
    } else {
        if (w96) {
            w80_detail::w80_v4_lc_rmsnorm_wht128_kernel<false, true><<<m, threads, 0, stream>>>(
                pair_w, mask, z1, z2, r1, r2, keep_f16, routed_norm, routed_suh,
                x_rot_out, eps, d_early_stop);
        } else {
            w80_detail::w80_v4_lc_rmsnorm_wht128_kernel<false, false><<<m, threads, 0, stream>>>(
                pair_w, mask, z1, z2, r1, r2, keep_f16, routed_norm, routed_suh,
                x_rot_out, eps, d_early_stop);
        }
    }
}

void launch_w80_gate_early_stop_mshared(
    const uint16_t* blob, int m, const float* h, const float* scalars, float tau,
    float* scratch_mid, int32_t* scratch_done,
    uint8_t* mask_out, int32_t* d_early_stop, int32_t* counters,
    cudaStream_t stream)
{
    if (!blob || !h || !scratch_mid || !scratch_done || !mask_out) return;
    const auto route = hf::m56::resolve_v4_gate_route(m, true, true, hf::m56::m56_fast_path_enabled());
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (route == hf::m56::V4GateRoute::MShared4) {
        if (w96) {
            w80_detail::w80_v4_gate_early_stop_mshared_kernel<4, true><<<8, threads, 0, stream>>>(
                blob, h, scalars, tau, m, scratch_mid, scratch_done, mask_out, d_early_stop, counters);
        } else {
            w80_detail::w80_v4_gate_early_stop_mshared_kernel<4, false><<<8, threads, 0, stream>>>(
                blob, h, scalars, tau, m, scratch_mid, scratch_done, mask_out, d_early_stop, counters);
        }
    } else if (route == hf::m56::V4GateRoute::MShared56) {
        if (w96) {
            w80_detail::w80_v4_gate_early_stop_m56_kernel<true><<<8, threads, 0, stream>>>(
                blob, h, scalars, tau, m, scratch_mid, scratch_done, mask_out, d_early_stop, counters);
        } else {
            w80_detail::w80_v4_gate_early_stop_m56_kernel<false><<<8, threads, 0, stream>>>(
                blob, h, scalars, tau, m, scratch_mid, scratch_done, mask_out, d_early_stop, counters);
        }
    }
}

void launch_w80_cd_dab_fused(
    const uint16_t* blob, int m, const uint8_t* mask,
    const float* base, const float* v4, float* out,
    cudaStream_t stream, float* scratch_mid)
{
    if (m <= 0 || !blob || !v4 || !out) return;
    const uint16_t* cd_w = blob + cd_offset;
    const bool w96 = v4s_w96_mall_color_opt_enabled();
    if (scratch_mid != nullptr && m <= 65535) {
        const dim3 grid1(static_cast<unsigned>(cd_mcta_s1_ctas_per_row), static_cast<unsigned>(m));
        const dim3 grid2(static_cast<unsigned>(cd_mcta_s2_ctas_per_row), static_cast<unsigned>(m));
        if (base != nullptr) {
            if (w96) {
                w80_detail::w80_v4_cd_dab_s1_kernel<true, true><<<grid1, cd_mcta_s1_threads, 0, stream>>>(cd_w, mask, base, v4, scratch_mid);
                w80_detail::w80_v4_cd_dab_s2_kernel<true, true><<<grid2, cd_mcta_s2_threads, 0, stream>>>(cd_w, mask, base, v4, scratch_mid, out);
            } else {
                w80_detail::w80_v4_cd_dab_s1_kernel<true, false><<<grid1, cd_mcta_s1_threads, 0, stream>>>(cd_w, mask, base, v4, scratch_mid);
                w80_detail::w80_v4_cd_dab_s2_kernel<true, false><<<grid2, cd_mcta_s2_threads, 0, stream>>>(cd_w, mask, base, v4, scratch_mid, out);
            }
        } else {
            if (w96) {
                w80_detail::w80_v4_cd_dab_s1_kernel<false, true><<<grid1, cd_mcta_s1_threads, 0, stream>>>(cd_w, mask, nullptr, v4, scratch_mid);
                w80_detail::w80_v4_cd_dab_s2_kernel<false, true><<<grid2, cd_mcta_s2_threads, 0, stream>>>(cd_w, mask, nullptr, v4, scratch_mid, out);
            } else {
                w80_detail::w80_v4_cd_dab_s1_kernel<false, false><<<grid1, cd_mcta_s1_threads, 0, stream>>>(cd_w, mask, nullptr, v4, scratch_mid);
                w80_detail::w80_v4_cd_dab_s2_kernel<false, false><<<grid2, cd_mcta_s2_threads, 0, stream>>>(cd_w, mask, nullptr, v4, scratch_mid, out);
            }
        }
        return;
    }
    if (base != nullptr) {
        if (w96) w80_detail::w80_v4_cd_dab_fused_kernel<true, true><<<m, threads, 0, stream>>>(cd_w, mask, base, v4, out);
        else     w80_detail::w80_v4_cd_dab_fused_kernel<true, false><<<m, threads, 0, stream>>>(cd_w, mask, base, v4, out);
    } else {
        if (w96) w80_detail::w80_v4_cd_dab_fused_kernel<false, true><<<m, threads, 0, stream>>>(cd_w, mask, nullptr, v4, out);
        else     w80_detail::w80_v4_cd_dab_fused_kernel<false, false><<<m, threads, 0, stream>>>(cd_w, mask, nullptr, v4, out);
    }
}
} // namespace hf::nemochonk::v4_speed
