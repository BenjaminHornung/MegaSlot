#pragma once
// Native-Linux pack / L: the LoRA kernels of the decode path as they stand in the engine, copied verbatim. They are the reference of
// test_lora_rows_cpu.cpp and test_lora_tail_gpu.cu. A line "//@ file" says where the block below it comes from.
// test_lora_rows_cpu.cpp checks that every block still stands there word for word: if a kernel changes, its replacement in
// include/lora_rows.cuh has to change too.
//
// Include cpu_lanes.hpp (CPU) or the HIP headers (GPU) first.
#include <cmath>
#include <cstdint>

namespace old_lora {
#ifndef NEFON_LORA_HD
#define NEFON_LORA_HD __host__ __device__
#endif
#ifndef MEGA_EARLY_EXIT_IF_STOPPED
#define MEGA_EARLY_EXIT_IF_STOPPED(p) do { if ((p) != nullptr && *(p) != 0) return; } while (0)
#endif
constexpr int kLoraWarpWidth = 32, kNumLoraSlots = 3, kStage2MTile = 8, kLoraWhtBN = 128, kI8TileM = 32, kI8TileRank = 64;

__host__ __device__ __forceinline__ float lora_born_rule_scale_3(
    int target_s,
    float s0,
    float s1,
    float s2) noexcept
{
    const float sc[3] = {s0, s1, s2};
    const float si = sc[target_s];
    if (si == 0.0f) return 0.0f;
    int n_act = 0;
    float sum_abs = 0.0f;
    float max_abs = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float aj = fabsf(sc[j]);
        if (aj > 0.0f) {
            ++n_act;
            sum_abs += aj;
            if (aj > max_abs) max_abs = aj;
        }
    }
    if (n_act <= 1 || !(sum_abs > 0.0f)) {
        return si;
    }
    const float p = fabsf(si) / sum_abs;
    return copysignf(sqrtf(p) * max_abs, si);
}

__host__ __device__ __forceinline__ float lora_born_rule_scale_3_user_norm(
    int target_s,
    float b0, float b1, float b2,
    float /*u0*/, float /*u1*/, float /*u2*/) noexcept
{
    return lora_born_rule_scale_3(target_s, b0, b1, b2);
}

//@ include/nemochonk_runtime_lora.cuh
struct RuntimeLoRASlotDesc {
    const __nv_bfloat16* a = nullptr; // [rank, in_dim] row-major BF16
    const __nv_bfloat16* b = nullptr; // [rank, out_dim] BF16 when NEFON_LORA_COALESCED_MTILED!=0 (default); [out_dim, rank] when =0
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;         // LoRAPhaseGate: 0=All, 1=ThinkOnly, 2=AnswerOnly
    float user_scale = 0.0f;          // Wave-87 T2: occupies existing 4B trailing padding (sizeof stays 40B; 0=unset fallback)
};
//@ include/nemochonk_runtime_lora.cuh
struct RuntimeLoRAInt8SlotDesc {
    const int8_t* a_i8 = nullptr;     // [rank, in_dim] symmetric per-rank INT8
    const int8_t* b_i8 = nullptr;     // [rank, out_dim] row-major (transposed B) symmetric per-rank INT8
    const float*  a_sc = nullptr;     // [rank] FP32 scale for A
    const float*  b_sc_eff = nullptr; // [rank] FP32 scale for B * effective_module_scale
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;
    // W60A group scales (trailing, nullable: both null/0 == the per-rank behaviour above, byte-identical).
    // a_gsc: [rank * ceil(in_dim / a_group)], b_gsc: [rank * ceil(out_dim / b_group)]. While a_gsc is set the
    // kernels ignore a_sc; while b_gsc is set they use b_gsc as the B quantization scale and b_sc_eff carries
    // only the effective module scale.
    const float*  a_gsc = nullptr;
    const float*  b_gsc = nullptr;
    int a_group = 0;
    int b_group = 0;
};
//@ include/nemochonk_runtime_lora.cuh
NEFON_LORA_HD inline bool lora_vec4_eligible(
    int in_dim,
    const float* x,
    const void* a0,
    const void* a1 = nullptr,
    const void* a2 = nullptr) noexcept
{
    if (in_dim <= 0 || (in_dim & 3) != 0) {
        return false;
    }
    if (x == nullptr || (reinterpret_cast<uintptr_t>(x) & 15u) != 0u) {
        return false;
    }
    if (a0 != nullptr && (reinterpret_cast<uintptr_t>(a0) & 7u) != 0u) {
        return false;
    }
    if (a1 != nullptr && (reinterpret_cast<uintptr_t>(a1) & 7u) != 0u) {
        return false;
    }
    if (a2 != nullptr && (reinterpret_cast<uintptr_t>(a2) & 7u) != 0u) {
        return false;
    }
    return true;
}
//@ include/nemochonk_runtime_lora.cuh
NEFON_LORA_HD inline float lora_clamped_relu2_scalar(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
        // u = v * rcp(clamp_scale): no IEEE division. u > 40 saturates (2^-114.4 rounds away, so tanh is
        // exactly 1.0f); selected rather than fminf so NaN still propagates like tanhf. |u| < 1/16 takes a
        // 3-term series: the cancellation in 1 - 2*rcp(.) would amplify exp2's 1-ULP error to 8.2e-6.
        // Keep token-identical to nemochonk_clamped_relu2 in nemochonk_quant.cuh.
        const float u  = v * __builtin_amdgcn_rcpf(clamp_scale);
        const float uc = (u > 40.0f) ? 40.0f : u;
        float th;
        if (uc < 0.0625f) {
            const float z = uc * uc;
            th = uc * (1.0f + z * (-0.333333333f + z * 0.133333333f));
        } else {
            th = 1.0f - 2.0f * __builtin_amdgcn_rcpf(__builtin_amdgcn_exp2f(uc * 2.8853900818f) + 1.0f);
        }
        const float t = clamp_scale * th;
#elif defined(__CUDA_ARCH__)
        const float t = clamp_scale * tanhf(v / clamp_scale);
#else
        const float t = clamp_scale * std::tanh(v / clamp_scale);
#endif
        return t * t;
    }
    return v * v;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ float4 bf16x4_uint2_to_float4(uint2 u) {
    float4 out;
    out.x = __uint_as_float((u.x & 0xFFFFu) << 16);
    out.y = __uint_as_float(u.x & 0xFFFF0000u);
    out.z = __uint_as_float((u.y & 0xFFFFu) << 16);
    out.w = __uint_as_float(u.y & 0xFFFF0000u);
    return out;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ float lora_wave32_shfl_down(float v, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, offset, kLoraWarpWidth);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, offset, kLoraWarpWidth);
#endif
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ bool lora_phase_row_active(
    uint32_t phase_gate,
    const uint8_t* __restrict__ d_row_phase_flags,
    int m)
{
    if (phase_gate == 0u || d_row_phase_flags == nullptr) {
        return true;
    }
    const uint8_t ph = d_row_phase_flags[m];
    if (phase_gate == 1u) {
        return (ph == 1u);
    }
    return (ph == 2u);
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ uint32_t lora_f32x2_to_f16x2_bits(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ float lora_clamped_relu2_inv(
    float v, float clamp_scale, float inv_clamp) noexcept
{
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * tanhf(v * inv_clamp);
        return t * t;
    }
    return v * v;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ void lora_wht128_warp_f32_unscaled(
    float& v0, float& v1, float& v2, float& v3, int lane_id) noexcept
{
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
        const uint32_t q0 = __shfl_xor(i0, stride, kLoraWarpWidth);
        const uint32_t q1 = __shfl_xor(i1, stride, kLoraWarpWidth);
        const uint32_t q2 = __shfl_xor(i2, stride, kLoraWarpWidth);
        const uint32_t q3 = __shfl_xor(i3, stride, kLoraWarpWidth);
        const uint32_t sm = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sm) + __uint_as_float(q0);
        h1 = __uint_as_float(i1 ^ sm) + __uint_as_float(q1);
        h2 = __uint_as_float(i2 ^ sm) + __uint_as_float(q2);
        h3 = __uint_as_float(i3 ^ sm) + __uint_as_float(q3);
    }
    v0 = h0;
    v1 = h1;
    v2 = h2;
    v3 = h3;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ int i8_group_shift(int group) noexcept {
    return ((group > 0) && ((group & (group - 1)) == 0))
        ? (31 - __clz(static_cast<unsigned int>(group))) : -1;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ int i8_group_index(int i, int group, int shift) noexcept {
    return (shift >= 0) ? (i >> shift) : (i / group);
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__device__ __forceinline__ int i8_group_count(int dim, int group) noexcept {
    return (dim + group - 1) / group;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
template <int BlockThreads, int MTile, bool EnableVec4, bool BornRule = false, bool BornUserNorm = false>
__global__ void runtime_lora_3slot_stage1_mtiled_shfl_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride_per_slot,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    const int m0 = static_cast<int>(blockIdx.x) * MTile;
    const int r0 = static_cast<int>(blockIdx.y);
    if (m0 >= M || r0 >= tmp_stride_per_slot) {
        return;
    }

    const RuntimeLoRASlotDesc* tbl[kNumLoraSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };

    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const int m_cnt = (MTile == 1) ? 1 : min(MTile, M - m0);
    const __nv_bfloat16* a_row[kNumLoraSlots] = {nullptr, nullptr, nullptr};
    float sc[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    uint32_t active_mask[kNumLoraSlots] = {0u, 0u, 0u};
    float born_raw_sc[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    float born_raw_u[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    uint32_t born_target_mask[kNumLoraSlots] = {0u, 0u, 0u};
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc desc = tbl[s][slot_idx];
            if (desc.rank > 0 && desc.scale != 0.0f && desc.a != nullptr && desc.b != nullptr &&
                (desc.in_dim <= 0 || desc.in_dim == in_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < MTile; ++ml) {
                    if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_phase_flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if constexpr (BornRule) {
                    if (mk != 0u) {
                        born_raw_sc[s] = desc.scale;
                        if constexpr (BornUserNorm) {
                            born_raw_u[s] = desc.user_scale;
                        }
                        born_target_mask[s] = mk;
                    }
                }
                if (desc.rank > r0 && mk != 0u) {
                    a_row[s] = desc.a + static_cast<size_t>(r0) * in_dim_sz;
                    sc[s] = desc.scale;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    constexpr int kNumWarps = BlockThreads / kLoraWarpWidth;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kLoraWarpWidth - 1);
    const int warp_id = tid >> 5;
    const float* x_base = x + static_cast<size_t>(m0) * in_dim_sz;

    float acc[kNumLoraSlots][MTile];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        #pragma unroll
        for (int ml = 0; ml < MTile; ++ml) {
            acc[s][ml] = 0.0f;
        }
    }

    bool used_vec4 = false;
    if constexpr (EnableVec4) {
        if (lora_vec4_eligible(in_dim, x_base, a_row[0], a_row[1], a_row[2])) {
            used_vec4 = true;
            const int in_dim4 = in_dim >> 2;
            const size_t in_dim4_sz = static_cast<size_t>(in_dim4);
            const float4* x4_base = reinterpret_cast<const float4*>(x_base);
            const uint2* a4_row[kNumLoraSlots];
            #pragma unroll
            for (int s = 0; s < kNumLoraSlots; ++s) {
                a4_row[s] = reinterpret_cast<const uint2*>(a_row[s]);
            }
            for (int i4 = tid; i4 < in_dim4; i4 += BlockThreads) {
                float4 av[kNumLoraSlots];
                #pragma unroll
                for (int s = 0; s < kNumLoraSlots; ++s) {
                    if (a4_row[s] != nullptr) {
                        av[s] = bf16x4_uint2_to_float4(a4_row[s][i4]);
                    } else {
                        av[s].x = 0.0f;
                        av[s].y = 0.0f;
                        av[s].z = 0.0f;
                        av[s].w = 0.0f;
                    }
                }
                #pragma unroll
                for (int ml = 0; ml < MTile; ++ml) {
                    if (MTile == 1 || (union_mask & (1u << ml)) != 0u) {
                        const float4 xv = x4_base[static_cast<size_t>(ml) * in_dim4_sz + static_cast<size_t>(i4)];
                        #pragma unroll
                        for (int s = 0; s < kNumLoraSlots; ++s) {
                            if ((active_mask[s] & (1u << ml)) != 0u) {
                                acc[s][ml] += av[s].x * xv.x + av[s].y * xv.y + av[s].z * xv.z + av[s].w * xv.w;
                            }
                        }
                    }
                }
            }
        }
    }

    if (!used_vec4) {
        for (int i = tid; i < in_dim; i += BlockThreads) {
            float av[kNumLoraSlots];
            #pragma unroll
            for (int s = 0; s < kNumLoraSlots; ++s) {
                av[s] = (a_row[s] != nullptr) ? __bfloat162float(a_row[s][i]) : 0.0f;
            }
            #pragma unroll
            for (int ml = 0; ml < MTile; ++ml) {
                if (MTile == 1 || (union_mask & (1u << ml)) != 0u) {
                    const float xv = x_base[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                    #pragma unroll
                    for (int s = 0; s < kNumLoraSlots; ++s) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[s][ml] += av[s] * xv;
                        }
                    }
                }
            }
        }
    }

    __shared__ float sh_red[kNumLoraSlots][MTile][kNumWarps];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        #pragma unroll
        for (int ml = 0; ml < MTile; ++ml) {
            if ((active_mask[s] & (1u << ml)) != 0u) {
                float v = acc[s][ml];
                #pragma unroll
                for (int off = kLoraWarpWidth >> 1; off > 0; off >>= 1) {
                    v += lora_wave32_shfl_down(v, off);
                }
                if (lane_id == 0) {
                    sh_red[s][ml][warp_id] = v;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane_id == 0) {
        const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
        #pragma unroll
        for (int s = 0; s < kNumLoraSlots; ++s) {
            if (active_mask[s] == 0u) {
                continue;
            }
            float* t_s = d_tmp + static_cast<size_t>(s) * plane;
            #pragma unroll
            for (int ml = 0; ml < MTile; ++ml) {
                if ((active_mask[s] & (1u << ml)) != 0u) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kNumWarps; ++w) {
                        sum += sh_red[s][ml][w];
                    }
                    float sv = sc[s];
                    if constexpr (BornRule) {
                        const float b0 = ((born_target_mask[0] & (1u << ml)) != 0u) ? born_raw_sc[0] : 0.0f;
                        const float b1 = ((born_target_mask[1] & (1u << ml)) != 0u) ? born_raw_sc[1] : 0.0f;
                        const float b2 = ((born_target_mask[2] & (1u << ml)) != 0u) ? born_raw_sc[2] : 0.0f;
                        if constexpr (BornUserNorm) {
                            const float u0 = ((born_target_mask[0] & (1u << ml)) != 0u) ? born_raw_u[0] : 0.0f;
                            const float u1 = ((born_target_mask[1] & (1u << ml)) != 0u) ? born_raw_u[1] : 0.0f;
                            const float u2 = ((born_target_mask[2] & (1u << ml)) != 0u) ? born_raw_u[2] : 0.0f;
                            sv = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                        } else {
                            sv = lora_born_rule_scale_3(s, b0, b1, b2);
                        }
                    }
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r0)] =
                        sv * sum;
                }
            }
        }
    }
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
template <int BlockThreads, int MaxShRank, bool FuseClampedRelu2>
__global__ void runtime_lora_3slot_stage2_mtiled_bt_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    int y_stride,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    const int m0 = static_cast<int>(blockIdx.y) * kStage2MTile;
    const int o = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
    if (m0 >= M) {
        return;
    }

    const RuntimeLoRASlotDesc* tbl[kNumLoraSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };

    const int m_cnt = min(kStage2MTile, M - m0);
    RuntimeLoRASlotDesc desc[kNumLoraSlots];
    uint32_t active_mask[kNumLoraSlots] = {0u, 0u, 0u};
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        desc[s].a = nullptr;
        desc[s].b = nullptr;
        desc[s].scale = 0.0f;
        desc[s].rank = 0;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if (ml < m_cnt && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if (mk != 0u) {
                    desc[s] = d;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }

    if constexpr (!FuseClampedRelu2) {
        if (union_mask == 0u) {
            return;
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;

    if (union_mask != 0u) {
        __shared__ float sh_h[kStage2MTile][MaxShRank];
        const int tid = static_cast<int>(threadIdx.x);
        const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
        const size_t out_dim_sz = static_cast<size_t>(out_dim);

        float acc[kStage2MTile];
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            acc[ml] = 0.0f;
        }

        const int last_s = (active_mask[2] != 0u) ? 2 : ((active_mask[1] != 0u) ? 1 : 0);
        #pragma unroll
        for (int s = 0; s < kNumLoraSlots; ++s) {
            if (active_mask[s] == 0u) {
                continue;
            }
            const int rank = min(desc[s].rank, MaxShRank);
            const float* t_s = d_tmp + static_cast<size_t>(s) * plane;
            #pragma unroll
            for (int ml = 0; ml < kStage2MTile; ++ml) {
                if ((active_mask[s] & (1u << ml)) != 0u) {
                    const float* h_row = t_s + static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot);
                    for (int r = tid; r < rank; r += BlockThreads) {
                        sh_h[ml][r] = h_row[r];
                    }
                }
            }
            __syncthreads();

            if (o < out_dim) {
                const __nv_bfloat16* b_col = desc[s].b + static_cast<size_t>(o);
                int r = 0;
                for (; r + 3 < rank; r += 4) {
                    const size_t base_off = static_cast<size_t>(r) * out_dim_sz;
                    const float b0 = __bfloat162float(b_col[base_off]);
                    const float b1 = __bfloat162float(b_col[base_off + out_dim_sz]);
                    const float b2 = __bfloat162float(b_col[base_off + 2 * out_dim_sz]);
                    const float b3 = __bfloat162float(b_col[base_off + 3 * out_dim_sz]);
                    #pragma unroll
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[ml] += b0 * sh_h[ml][r] + b1 * sh_h[ml][r + 1] +
                                       b2 * sh_h[ml][r + 2] + b3 * sh_h[ml][r + 3];
                        }
                    }
                }
                for (; r < rank; ++r) {
                    const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
                    #pragma unroll
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[ml] += bv * sh_h[ml][r];
                        }
                    }
                }
                // Fallback loop if desc[s].rank ever exceeds MaxShRank (guarded cleanly).
                for (int r_fb = rank; r_fb < desc[s].rank; ++r_fb) {
                    const float bv = __bfloat162float(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
                    #pragma unroll
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[ml] += bv * t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r_fb)];
                        }
                    }
                }
            }
            // Uniform barrier before a later active slot overwrites sh_h.
            if (s < last_s) {
                __syncthreads();
            }
        }

        if (o < out_dim) {
            #pragma unroll
            for (int ml = 0; ml < kStage2MTile; ++ml) {
                if constexpr (FuseClampedRelu2) {
                    if (ml < m_cnt) {
                        float& dst = y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)];
                        const float v = ((union_mask & (1u << ml)) != 0u) ? (dst + acc[ml]) : dst;
                        dst = lora_clamped_relu2_scalar(v, clamp_scale);
                    }
                } else {
                    if ((union_mask & (1u << ml)) != 0u) {
                        y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
                    }
                }
            }
        }
    } else if constexpr (FuseClampedRelu2) {
        // union_mask == 0: zero LDS/B-matrix work, still apply ClampedReLU2 to every row in tile.
        if (o < out_dim) {
            #pragma unroll
            for (int ml = 0; ml < kStage2MTile; ++ml) {
                if (ml < m_cnt) {
                    float& dst = y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)];
                    dst = lora_clamped_relu2_scalar(dst, clamp_scale);
                }
            }
        }
    }
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
template <bool WRITE_ACT, int MaxShRank>
__global__ __launch_bounds__(32)
void runtime_lora_3slot_stage2_decode_relu2_wht128_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y_io,
    const half* __restrict__ w2_suh,
    half* __restrict__ a1_rot,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int bn = static_cast<int>(blockIdx.x) * kLoraWhtBN;
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || bn >= out_dim) return;

    const int lane_id = static_cast<int>(threadIdx.x);
    const int col4    = lane_id << 2;
    const int o       = bn + col4;
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const size_t off = static_cast<size_t>(m) * out_dim_sz + static_cast<size_t>(o);
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);

    const RuntimeLoRASlotDesc* const tbl[kNumLoraSlots] = {
        d_slot0_table, d_slot1_table, (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr};

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    __shared__ float sh_h[MaxShRank];

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (tbl[s] == nullptr) continue;
        const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
        if (d.rank <= 0 || d.scale == 0.0f || d.a == nullptr || d.b == nullptr ||
            (d.out_dim > 0 && d.out_dim != out_dim)) {
            continue;
        }
        if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) continue;

        const float* h_row = d_tmp + static_cast<size_t>(s) * plane +
                             static_cast<size_t>(m) * static_cast<size_t>(tmp_stride_per_slot);
        const int r_lim = min(d.rank, MaxShRank);
        for (int r = lane_id; r < r_lim; r += 32) {
            sh_h[r] = h_row[r];
        }
        __syncwarp();

        const bool b_algn8 = ((reinterpret_cast<uintptr_t>(d.b) & 7u) == 0u);
        for (int r = 0; r < r_lim; ++r) {
            const float h = sh_h[r];
            const __nv_bfloat16* br = d.b + static_cast<size_t>(r) * out_dim_sz + static_cast<size_t>(o);
            if (b_algn8) {
                const uint2 bv = *reinterpret_cast<const uint2*>(br);
                const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                acc0 = fmaf(b01.x, h, acc0);
                acc1 = fmaf(b01.y, h, acc1);
                acc2 = fmaf(b23.x, h, acc2);
                acc3 = fmaf(b23.y, h, acc3);
            } else {
                acc0 = fmaf(__bfloat162float(br[0]), h, acc0);
                acc1 = fmaf(__bfloat162float(br[1]), h, acc1);
                acc2 = fmaf(__bfloat162float(br[2]), h, acc2);
                acc3 = fmaf(__bfloat162float(br[3]), h, acc3);
            }
        }
        for (int r = r_lim; r < d.rank; ++r) {
            const float h = h_row[r];
            const __nv_bfloat16* br = d.b + static_cast<size_t>(r) * out_dim_sz + static_cast<size_t>(o);
            acc0 = fmaf(__bfloat162float(br[0]), h, acc0);
            acc1 = fmaf(__bfloat162float(br[1]), h, acc1);
            acc2 = fmaf(__bfloat162float(br[2]), h, acc2);
            acc3 = fmaf(__bfloat162float(br[3]), h, acc3);
        }
        __syncwarp();
    }

    const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
    const float a0 = lora_clamped_relu2_scalar(yf.x + acc0, clamp_scale);
    const float a1 = lora_clamped_relu2_scalar(yf.y + acc1, clamp_scale);
    const float a2 = lora_clamped_relu2_scalar(yf.z + acc2, clamp_scale);
    const float a3 = lora_clamped_relu2_scalar(yf.w + acc3, clamp_scale);
    if constexpr (WRITE_ACT) {
        *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
    }

    constexpr float kWht128RScale = 0.08838834764831845f;
    const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + o));
    const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    float v0 = a0 * (u01.x * kWht128RScale);
    float v1 = a1 * (u01.y * kWht128RScale);
    float v2 = a2 * (u23.x * kWht128RScale);
    float v3 = a3 * (u23.y * kWht128RScale);
    lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane_id);
    *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
        lora_f32x2_to_f16x2_bits(v0, v1),
        lora_f32x2_to_f16x2_bits(v2, v3));
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage1_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (m >= M || d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (r >= d.rank || d.rank <= 0 || d.a_i8 == nullptr || d.a_sc == nullptr ||
        (d.in_dim > 0 && d.in_dim != in_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    const int8_t* ar = d.a_i8 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    const bool v4 = ((in_dim & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u);
    const bool a_grp = (d.a_gsc != nullptr) && (d.a_group > 0);
    const float* a_gsc = a_grp
        ? (d.a_gsc + static_cast<size_t>(r) * static_cast<size_t>(i8_group_count(in_dim, d.a_group))) : nullptr;
    const int a_shift = i8_group_shift(d.a_group);
    float acc = 0.0f;
    if (v4) {
        const int n4 = in_dim >> 2;
        const char4* a4 = reinterpret_cast<const char4*>(ar);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < n4; i += 256) {
            const char4 av = a4[i];
            const float4 xv = x4[i];
            if (a_grp) {
                const float gs = a_gsc[i8_group_index(i << 2, d.a_group, a_shift)];
                acc = fmaf(static_cast<float>(av.x), xv.x * gs, acc);
                acc = fmaf(static_cast<float>(av.y), xv.y * gs, acc);
                acc = fmaf(static_cast<float>(av.z), xv.z * gs, acc);
                acc = fmaf(static_cast<float>(av.w), xv.w * gs, acc);
            } else {
                acc = fmaf(static_cast<float>(av.x), xv.x, acc);
                acc = fmaf(static_cast<float>(av.y), xv.y, acc);
                acc = fmaf(static_cast<float>(av.z), xv.z, acc);
                acc = fmaf(static_cast<float>(av.w), xv.w, acc);
            }
        }
    } else {
        for (int i = tid; i < in_dim; i += 256) {
            const float xv = a_grp ? xr[i] * a_gsc[i8_group_index(i, d.a_group, a_shift)] : xr[i];
            acc = fmaf(static_cast<float>(ar[i]), xv, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        d_tmp[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] =
            a_grp ? tot : tot * d.a_sc[r];   // group mode: the scales are already inside the sum
    }
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
template <int MaxShRank>
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    __shared__ float sh_h[MaxShRank];
    const float* h_row = d_tmp + static_cast<size_t>(m) * static_cast<size_t>(tmp_stride);
    const int r_lim = min(d.rank, MaxShRank);
    // Fold b_sc_eff[r] once per rank in LDS -> 0 extra inner-loop FLOPs.
    for (int r = static_cast<int>(threadIdx.x); r < r_lim; r += 256) {
        sh_h[r] = h_row[r] * d.b_sc_eff[r];
    }
    __syncthreads();
    if (o >= out_dim) return;

    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const int8_t* b_col = d.b_i8 + static_cast<size_t>(o);
    // W60A: b_gsc[r * n_groups + o / b_group] is the B quantization scale of this (rank, output group).
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const float* b_g = b_grp
        ? (d.b_gsc + static_cast<size_t>(i8_group_index(o, d.b_group, i8_group_shift(d.b_group)))) : nullptr;
    float acc = 0.0f;
    for (int r = 0; r < r_lim; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        acc = fmaf(static_cast<float>(b_col[static_cast<size_t>(r) * out_dim_sz]) * g, sh_h[r], acc);
    }
    for (int r = r_lim; r < d.rank; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        acc = fmaf(static_cast<float>(b_col[static_cast<size_t>(r) * out_dim_sz]) * g,
                   h_row[r] * d.b_sc_eff[r], acc);
    }
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    y[static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc;
}
//@ csrc/nemochonk/nemochonk_runtime_lora.cu
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_relu2_wht128_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y_io,
    const half* __restrict__ w2_suh,
    half* __restrict__ a1_rot,
    int M,
    int out_dim,
    int tmp_stride,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    __shared__ float sh_h[kI8TileM][kI8TileRank];
    if (d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.rank > kI8TileRank || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim) || (out_dim & (kLoraWhtBN - 1)) != 0) {
        return;
    }
    const int m0 = static_cast<int>(blockIdx.y) * kI8TileM;
    if (m0 >= M) return;
    const int bn = static_cast<int>(blockIdx.x) * kLoraWhtBN;
    const int rows = min(kI8TileM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kI8TileM * d.rank; i += 256) {
        const int r = i / d.rank;
        const int k = i - r * d.rank;
        const bool on = (r < rows) && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + r);
        sh_h[r][k] = on
            ? d_tmp[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] *
                  d.b_sc_eff[k]
            : 0.0f;
    }
    __syncthreads();
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const int b_shift = i8_group_shift(d.b_group);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int o0 = bn + (lane << 2);                 // 4 consecutive columns per lane
    const int r0 = warp << 2;                        // 4 rows per warp
    if (r0 >= rows) return;                          // warp-uniform
    const int r_lim = min(4, rows - r0);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    constexpr float kWht128RScale = 0.08838834764831845f; // 1 / sqrt(128)
    const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + o0));
    const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    const float suh_sc[4] = {u01.x * kWht128RScale, u01.y * kWht128RScale,
                             u23.x * kWht128RScale, u23.y * kWht128RScale};
    // W62: k-outer / rr-inner hoists B_q int32_t load + b_gsc load + int8->float unpack across all 4 rows (4x less traffic).
    float a[4][4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        a[rr][0] = 0.0f; a[rr][1] = 0.0f; a[rr][2] = 0.0f; a[rr][3] = 0.0f;
    }
    const bool b_grp_uniform4 = !b_grp || ((d.b_group & 3) == 0);
    if (b_grp_uniform4) {
        const float* b_g = b_grp
            ? (d.b_gsc + static_cast<size_t>(i8_group_index(o0, d.b_group, b_shift)))
            : nullptr;
        for (int k = 0; k < d.rank; ++k) {
            const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const int32_t*>(
                d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0)));
            const float g = b_grp ? b_g[static_cast<size_t>(k) * static_cast<size_t>(b_ng)] : 1.0f;
            const float b0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * g;
            const float b1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * g;
            const float b2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * g;
            const float b3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * g;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    } else {
        const int g0 = i8_group_index(o0 + 0, d.b_group, b_shift);
        const int g1 = i8_group_index(o0 + 1, d.b_group, b_shift);
        const int g2 = i8_group_index(o0 + 2, d.b_group, b_shift);
        const int g3 = i8_group_index(o0 + 3, d.b_group, b_shift);
        for (int k = 0; k < d.rank; ++k) {
            const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const int32_t*>(
                d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0)));
            const float* grow = d.b_gsc + static_cast<size_t>(k) * static_cast<size_t>(b_ng);
            const float b0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * grow[g0];
            const float b1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * grow[g1];
            const float b2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * grow[g2];
            const float b3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * grow[g3];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    }
    for (int rr = 0; rr < r_lim; ++rr) {
        const size_t off = static_cast<size_t>(m0 + r0 + rr) * out_dim_sz + static_cast<size_t>(o0);
        const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
        const float a0 = lora_clamped_relu2_inv(yf.x + a[rr][0], clamp_scale, inv_clamp);
        const float a1 = lora_clamped_relu2_inv(yf.y + a[rr][1], clamp_scale, inv_clamp);
        const float a2 = lora_clamped_relu2_inv(yf.z + a[rr][2], clamp_scale, inv_clamp);
        const float a3 = lora_clamped_relu2_inv(yf.w + a[rr][3], clamp_scale, inv_clamp);
        *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
        float v0 = a0 * suh_sc[0];
        float v1 = a1 * suh_sc[1];
        float v2 = a2 * suh_sc[2];
        float v3 = a3 * suh_sc[3];
        lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane);
        *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
            lora_f32x2_to_f16x2_bits(v0, v1),
            lora_f32x2_to_f16x2_bits(v2, v3));
    }
}
//@ end
} // namespace old_lora
