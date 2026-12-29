#pragma once
// Split-plane FP24 (E8M15) codec of the residual streams. Moved here unchanged from nemochonk_kernels.cuh, so that the
// projection kernels (native-Linux pack / J) and the CPU test can use it without the rest of that header.
#include <cstdint>
#include <cstring>

namespace hf {
namespace nemochonk {

__host__ __device__ __forceinline__ void wide_res_fp32_to_fp24_rne(float v, uint16_t& hi, uint8_t& lo) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint32_t bits = __float_as_uint(v);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
#endif
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
}

__host__ __device__ __forceinline__ float wide_res_fp24_to_fp32(uint16_t hi, uint8_t lo) noexcept {
    const uint32_t bits = (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

} // namespace nemochonk
} // namespace hf

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__CUDACC__) || defined(__HIPCC__) || defined(HF_WIDE_RES_FUSED_CPU_TEST)
namespace hf::nemochonk::w74_fused {

__device__ __forceinline__ float sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x))) : (__expf(x) / (1.0f + __expf(x)));
}
__device__ __forceinline__ float sigmoid_neg_safe(float x) noexcept {
    return (x >= 0.0f) ? (__expf(-x) / (1.0f + __expf(-x))) : (1.0f / (1.0f + __expf(x)));
}
__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float4 load4(const uint16_t* hi, const uint8_t* lo) noexcept {
    const ushort4 h4 = *reinterpret_cast<const ushort4*>(hi);
    const uchar4 l4 = *reinterpret_cast<const uchar4*>(lo);
    return make_float4(
        wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.x), static_cast<uint8_t>(l4.x)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.y), static_cast<uint8_t>(l4.y)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.z), static_cast<uint8_t>(l4.z)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.w), static_cast<uint8_t>(l4.w)));
}
struct PackedFp24x4 {
    uint32_t h01;
    uint32_t h23;
    uint32_t l0123;
};
__device__ __forceinline__ float4 unpack_fp24x4(const PackedFp24x4& p) noexcept {
    return make_float4(
        wide_res_fp24_to_fp32(static_cast<uint16_t>(p.h01 & 0xFFFFu), static_cast<uint8_t>(p.l0123 & 0xFFu)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(p.h01 >> 16),     static_cast<uint8_t>((p.l0123 >> 8) & 0xFFu)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(p.h23 & 0xFFFFu), static_cast<uint8_t>((p.l0123 >> 16) & 0xFFu)),
        wide_res_fp24_to_fp32(static_cast<uint16_t>(p.h23 >> 16),     static_cast<uint8_t>(p.l0123 >> 24)));
}
__device__ __forceinline__ PackedFp24x4 pack_store_fp24x4(uint16_t* hi, uint8_t* lo, float4 v) noexcept {
    uint16_t hx, hy, hz, hw;
    uint8_t lx, ly, lz, lw;
    wide_res_fp32_to_fp24_rne(v.x, hx, lx);
    wide_res_fp32_to_fp24_rne(v.y, hy, ly);
    wide_res_fp32_to_fp24_rne(v.z, hz, lz);
    wide_res_fp32_to_fp24_rne(v.w, hw, lw);
    PackedFp24x4 p;
    p.h01 = static_cast<uint32_t>(hx) | (static_cast<uint32_t>(hy) << 16);
    p.h23 = static_cast<uint32_t>(hz) | (static_cast<uint32_t>(hw) << 16);
    p.l0123 = static_cast<uint32_t>(lx) | (static_cast<uint32_t>(ly) << 8) |
              (static_cast<uint32_t>(lz) << 16) | (static_cast<uint32_t>(lw) << 24);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    *reinterpret_cast<uint2*>(hi) = make_uint2(p.h01, p.h23);
#else
    uint32_t* hi32 = reinterpret_cast<uint32_t*>(hi);
    hi32[0] = p.h01;
    hi32[1] = p.h23;
#endif
    *reinterpret_cast<uint32_t*>(lo) = p.l0123;
    return p;
}
__device__ __forceinline__ float4 pack_store_unpack4(uint16_t* hi, uint8_t* lo, float4 v) noexcept {
    return unpack_fp24x4(pack_store_fp24x4(hi, lo, v));
}
template <typename T>
__device__ __forceinline__ T* scalar_ptr(T* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    asm("" : "+s"(p));
#endif
    return p;
}

// W74 Track 4A: bit-exact fusion of:
//   wide_res_write_f4_fp24_kernel<3, false>
//   + nemochonk_decensor_wide_res_fp24_buf_kernel<3, 3>
//   + (optional) wide_res_read_rmsnorm_f4_fp24_kernel<3, false> (x1 or x2)
// Every intermediate FP24 round-trip matches the standalone 3-launch path bit-for-bit (0 ULPs).
// Keeps exact FP24 planes packed (ushort4 + uchar4 = 3 VGPRs/quad instead of 4) to fit <= 96 VGPRs (8 CTA/WGP).
template <bool HAS_OUT1, bool HAS_OUT2, int MAX_K = 4, bool DYN_OUT = false>
__device__ __forceinline__ void write_decensor_and_dual_read_h3072_r3_fp24_row(
    uint16_t* __restrict__ streams_hi,
    uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ decensor_dirs,
    const float* __restrict__ decensor_taus,
    const float* __restrict__ decensor_layer_w,
    const float* __restrict__ decensor_mode_s,
    int K,
    float threshold_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int m,
    float eps,
    int decensor_mode_stride = 0)
{
    constexpr int R = 3, IT = 3, H = 3072;
    constexpr float kInvR = 1.0f / static_cast<float>(R);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    bool dyn_out1 = HAS_OUT1;
    bool dyn_out2 = HAS_OUT1 && HAS_OUT2;
    if constexpr (DYN_OUT) {
        dyn_out1 = (read_logit1 != nullptr && out1 != nullptr);
        dyn_out2 = dyn_out1 && (read_logit2 != nullptr && out2 != nullptr);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
        dyn_out1 = __builtin_amdgcn_readfirstlane(dyn_out1 ? 1u : 0u) != 0u;
        dyn_out2 = __builtin_amdgcn_readfirstlane(dyn_out2 ? 1u : 0u) != 0u;
#endif
    }

    __shared__ float s_w[R];
    __shared__ float s_ret[R];
    __shared__ float s_r1[R];
    __shared__ float s_r2[R];
    __shared__ float s_warp[8][MAX_K];
    __shared__ float s_coeff[MAX_K];
    __shared__ int s_any_active;
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    if (tid < R) {
        s_w[tid] = 2.0f * sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
        if constexpr (DYN_OUT) {
            if (dyn_out1) s_r1[tid] = sigmoid_safe(read_logit1[tid]);
            if (dyn_out2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
        } else {
            if constexpr (HAS_OUT1) s_r1[tid] = sigmoid_safe(read_logit1[tid]);
            if constexpr (HAS_OUT1 && HAS_OUT2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
        }
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const size_t base_off = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(H);
    uint16_t* hi_base = scalar_ptr(streams_hi + base_off);
    uint8_t* lo_base = scalar_ptr(streams_lo + base_off);
    const float* dirs_base = scalar_ptr(decensor_dirs);

    const float mode_s = decensor_mode_s[decensor_mode_stride ? m : 0];
    const float eff_strength = (K > 0) ? (mode_s * (*decensor_layer_w)) : 0.0f;
    const bool do_decensor = (eff_strength > 0.0f && K > 0);

    float partial[MAX_K];
#pragma unroll
    for (int j = 0; j < MAX_K; ++j) partial[j] = 0.0f;

    // 1. wide_res_write + exact FP24 pack/store/unpack round-trip (+ rank-K mean projection when active).
    // Dropping buf[3][3] keeps VGPR <= 68 (8 CTA/WGP, 0/0 spills); the 27 KiB/CTA planes stay hot in L1 for stages 2-3.
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (extra_update) {
            const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
            u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
        }
        float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
            const float4 oldv = load4(hi_base + off, lo_base + off);
            const float4 upd = make_float4(
                fmaf(oldv.x, s_ret[s], u.x * s_w[s]),
                fmaf(oldv.y, s_ret[s], u.y * s_w[s]),
                fmaf(oldv.z, s_ret[s], u.z * s_w[s]),
                fmaf(oldv.w, s_ret[s], u.w * s_w[s]));
            const float4 rv = pack_store_unpack4(hi_base + off, lo_base + off, upd);
            h.x += rv.x; h.y += rv.y; h.z += rv.z; h.w += rv.w;
        }
        if (do_decensor) {
            h.x *= kInvR; h.y *= kInvR; h.z *= kInvR; h.w *= kInvR;
            for (int j = 0; j < K; ++j) {
                const float4 d4v = *reinterpret_cast<const float4*>(
                    dirs_base + static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d4));
                partial[j] += h.x * d4v.x + h.y * d4v.y + h.z * d4v.z + h.w * d4v.w;
            }
        }
    }

    // 2. decensor threshold gate + conditional subtraction + exact FP24 re-pack/store
    if (do_decensor) {
        for (int j = 0; j < K; ++j) {
            const float v = warp_reduce_sum(partial[j]);
            if (lane == 0) s_warp[warp][j] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int any_active = 0;
            for (int j = 0; j < K; ++j) {
                float p = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) p += s_warp[w][j];
                const float excess = p - decensor_taus[j] * threshold_scale;
                const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
                s_coeff[j] = c;
                if (c > 0.0f) any_active = 1;
            }
            s_any_active = any_active;
        }
        __syncthreads();
        if (s_any_active) {
            for (int it = 0; it < IT; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 delta = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int j = 0; j < K; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) {
                        const float4 d4v = *reinterpret_cast<const float4*>(
                            dirs_base + static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d4));
                        delta.x += c * d4v.x;
                        delta.y += c * d4v.y;
                        delta.z += c * d4v.z;
                        delta.w += c * d4v.w;
                    }
                }
                if (delta.x == 0.0f && delta.y == 0.0f && delta.z == 0.0f && delta.w == 0.0f) continue;
#pragma unroll
                for (int s = 0; s < R; ++s) {
                    const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
                    const float4 cur = load4(hi_base + off, lo_base + off);
                    const float4 sub = make_float4(
                        cur.x - delta.x, cur.y - delta.y, cur.z - delta.z, cur.w - delta.w);
                    (void)pack_store_fp24x4(hi_base + off, lo_base + off, sub);
                }
            }
        }
    }

    if constexpr (DYN_OUT) {
        if (!dyn_out1) return;
    } else if constexpr (!HAS_OUT1) {
        return;
    }

    // 3. trailing RMSNorm read(s) directly from exact post-decensor FP24-round-tripped L1 lines
    float4 mix1[IT];
    float4 mix2[IT];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
            const float4 sv = load4(hi_base + off, lo_base + off);
            const float r1 = s_r1[s];
            a1.x = fmaf(r1, sv.x, a1.x);
            a1.y = fmaf(r1, sv.y, a1.y);
            a1.z = fmaf(r1, sv.z, a1.z);
            a1.w = fmaf(r1, sv.w, a1.w);
            if (DYN_OUT ? dyn_out2 : HAS_OUT2) {
                const float r2 = s_r2[s];
                a2.x = fmaf(r2, sv.x, a2.x);
                a2.y = fmaf(r2, sv.y, a2.y);
                a2.z = fmaf(r2, sv.z, a2.z);
                a2.w = fmaf(r2, sv.w, a2.w);
            }
        }
        mix1[it] = a1;
        sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
        if (DYN_OUT ? dyn_out2 : HAS_OUT2) {
            mix2[it] = a2;
            sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
        }
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    if (DYN_OUT ? dyn_out2 : HAS_OUT2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        const float t1 = warp_reduce_sum((lane < 8) ? s_red1[lane] : 0.0f);
        if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (DYN_OUT ? dyn_out2 : HAS_OUT2) {
            const float t2 = warp_reduce_sum((lane < 8) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = (DYN_OUT ? dyn_out2 : HAS_OUT2) ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4)
                                   : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
            mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y,
            mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
        if (DYN_OUT ? dyn_out2 : HAS_OUT2) {
            const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4)
                                       : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y,
                mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
        }
    }
}

// W74 Track 4B: bit-exact fusion of Block-0 wide_res_init_fp24_f4 + wide_res_read_rmsnorm_f4_fp24<3, false>.
// Safe when out1 aliases emb: no __restrict__ on emb/out1, and every lane loads all of its emb float4s before writing out1.
template <bool HAS_OUT2>
__device__ __forceinline__ void init_and_read_rmsnorm_h3072_r3_fp24_row(
    const float* emb,
    uint16_t* __restrict__ streams_hi,
    uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int m,
    float eps)
{
    constexpr int R = 3, IT = 3, H = 3072;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_r1[R];
    __shared__ float s_r2[R];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    if (tid < R) {
        s_r1[tid] = sigmoid_safe(read_logit1[tid]);
        if constexpr (HAS_OUT2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const size_t base_off = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(H);
    uint16_t* hi_base = scalar_ptr(streams_hi + base_off);
    uint8_t* lo_base = scalar_ptr(streams_lo + base_off);

    float4 mix1[IT];
    float4 mix2[IT];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        const float4 e = *reinterpret_cast<const float4*>(emb + tok_off + d4);
        uint16_t hx, hy, hz, hw;
        uint8_t lx, ly, lz, lw;
        wide_res_fp32_to_fp24_rne(e.x, hx, lx);
        wide_res_fp32_to_fp24_rne(e.y, hy, ly);
        wide_res_fp32_to_fp24_rne(e.z, hz, lz);
        wide_res_fp32_to_fp24_rne(e.w, hw, lw);
        ushort4 h4; h4.x = hx; h4.y = hy; h4.z = hz; h4.w = hw;
        uchar4 l4; l4.x = lx; l4.y = ly; l4.z = lz; l4.w = lw;
#pragma unroll
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
            *reinterpret_cast<ushort4*>(hi_base + off) = h4;
            *reinterpret_cast<uchar4*>(lo_base + off) = l4;
        }
        const float4 rv = make_float4(
            wide_res_fp24_to_fp32(hx, lx),
            wide_res_fp24_to_fp32(hy, ly),
            wide_res_fp24_to_fp32(hz, lz),
            wide_res_fp24_to_fp32(hw, lw));
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < R; ++s) {
            const float r1 = s_r1[s];
            a1.x = fmaf(r1, rv.x, a1.x);
            a1.y = fmaf(r1, rv.y, a1.y);
            a1.z = fmaf(r1, rv.z, a1.z);
            a1.w = fmaf(r1, rv.w, a1.w);
            if constexpr (HAS_OUT2) {
                const float r2 = s_r2[s];
                a2.x = fmaf(r2, rv.x, a2.x);
                a2.y = fmaf(r2, rv.y, a2.y);
                a2.z = fmaf(r2, rv.z, a2.z);
                a2.w = fmaf(r2, rv.w, a2.w);
            }
        }
        mix1[it] = a1;
        sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
        if constexpr (HAS_OUT2) {
            mix2[it] = a2;
            sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
        }
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    if constexpr (HAS_OUT2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        const float t1 = warp_reduce_sum((lane < 8) ? s_red1[lane] : 0.0f);
        if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if constexpr (HAS_OUT2) {
            const float t2 = warp_reduce_sum((lane < 8) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = HAS_OUT2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4)
                                   : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
            mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y,
            mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
        if constexpr (HAS_OUT2) {
            const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4)
                                       : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y,
                mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
        }
    }
}

} // namespace hf::nemochonk::w74_fused
#endif
