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
