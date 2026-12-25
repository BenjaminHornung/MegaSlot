#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace hf {

namespace detail {

template <typename T, typename U>
__device__ __forceinline__ T ld_weight_bitcast(const U& value) {
    static_assert(sizeof(T) == sizeof(U), "ld_weight bitcast size mismatch");
    T out;
#if defined(__clang__)
    __builtin_memcpy(&out, &value, sizeof(T));
#else
    std::memcpy(&out, &value, sizeof(T));
#endif
    return out;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
template <typename T>
using hip_global_cptr_t = const __attribute__((address_space(1))) T*;

template <typename T>
using hip_global_ptr_t = __attribute__((address_space(1))) T*;
#endif

} // namespace detail

// Tag a pointer as global memory (AMDGPU addrspace(1)) on HIP device passes so
// LLVM emits global_load_* instead of flat_load_* (which counts in lgkmcnt).
// Routes through std::uintptr_t so LLVM does not fold a direct cast pair away.
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
template <typename T>
__device__ __forceinline__ detail::hip_global_cptr_t<T> as_global_ptr(const T* ptr) {
    return reinterpret_cast<detail::hip_global_cptr_t<T>>(reinterpret_cast<std::uintptr_t>(ptr));
}

template <typename T>
__device__ __forceinline__ detail::hip_global_ptr_t<T> as_global_ptr(T* ptr) {
    return reinterpret_cast<detail::hip_global_ptr_t<T>>(reinterpret_cast<std::uintptr_t>(ptr));
}

template <typename T>
__device__ __forceinline__ detail::hip_global_cptr_t<T> as_global_ptr(detail::hip_global_cptr_t<T> ptr) {
    return ptr;
}

template <typename T>
__device__ __forceinline__ detail::hip_global_ptr_t<T> as_global_ptr(detail::hip_global_ptr_t<T> ptr) {
    return ptr;
}
#else
template <typename T>
__host__ __device__ __forceinline__ const T* as_global_ptr(const T* ptr) {
    return ptr;
}

template <typename T>
__host__ __device__ __forceinline__ T* as_global_ptr(T* ptr) {
    return ptr;
}
#endif

// Portable non-temporal (streaming, cache-bypassing) weight load.
// NT=false is the plain cached load. NT=true uses AMDGPU nontemporal loads via
// integer builtin types (avoids Clang overload issues on __half/bf16/uintN
// vectors) and CUDA __ldcs where supported; other targets fall back to *ptr.
// Safe for any address space (including __shared__ / LDS on HIP).
template <bool NT, typename T>
__device__ __forceinline__ T ld_weight(const T* ptr) {
    if constexpr (!NT) {
        return *ptr;
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
        if constexpr (sizeof(T) == 1) {
            const uint8_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint8_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 2) {
            const uint16_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 8) {
            const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 16) {
            const uint64_t lo = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
            const uint64_t hi = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr) + 1);
            const uint64_t pair[2] = {lo, hi};
            return detail::ld_weight_bitcast<T>(pair);
        } else {
            return *ptr;
        }
#elif defined(__CUDA_ARCH__)
        if constexpr (sizeof(T) == 4) {
            const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 8) {
            const unsigned long long raw = __ldcs(reinterpret_cast<const unsigned long long*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 16) {
            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else {
            return *ptr;
        }
#else
        return *ptr;
#endif
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
// Explicit AMDGPU addrspace(1) overload: preserves global_load_* (with slc/dlc
// when NT=true, without when NT=false) and never widens back to flat_load_*.
template <bool NT, typename T>
__device__ __forceinline__ T ld_weight(detail::hip_global_cptr_t<T> ptr) {
    if constexpr (!NT) {
        return *ptr;
    } else if constexpr (sizeof(T) == 1) {
        const uint8_t raw = __builtin_nontemporal_load(
            reinterpret_cast<detail::hip_global_cptr_t<uint8_t>>(ptr));
        return detail::ld_weight_bitcast<T>(raw);
    } else if constexpr (sizeof(T) == 2) {
        const uint16_t raw = __builtin_nontemporal_load(
            reinterpret_cast<detail::hip_global_cptr_t<uint16_t>>(ptr));
        return detail::ld_weight_bitcast<T>(raw);
    } else if constexpr (sizeof(T) == 4) {
        const uint32_t raw = __builtin_nontemporal_load(
            reinterpret_cast<detail::hip_global_cptr_t<uint32_t>>(ptr));
        return detail::ld_weight_bitcast<T>(raw);
    } else if constexpr (sizeof(T) == 8) {
        const uint64_t raw = __builtin_nontemporal_load(
            reinterpret_cast<detail::hip_global_cptr_t<uint64_t>>(ptr));
        return detail::ld_weight_bitcast<T>(raw);
    } else if constexpr (sizeof(T) == 16) {
        const auto p64 = reinterpret_cast<detail::hip_global_cptr_t<uint64_t>>(ptr);
        const uint64_t lo = __builtin_nontemporal_load(p64);
        const uint64_t hi = __builtin_nontemporal_load(p64 + 1);
        const uint64_t pair[2] = {lo, hi};
        return detail::ld_weight_bitcast<T>(pair);
    } else {
        return *ptr;
    }
}
#endif

// Explicit global-memory load helper (default NT=true). Never pass __shared__
// pointers to ld_global_nt; use ld_weight for unknown/LDS address spaces.
template <bool NT = true, typename T>
__device__ __forceinline__ T ld_global_nt(const T* ptr) {
    return ld_weight<NT>(as_global_ptr(ptr));
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
template <bool NT = true, typename T>
__device__ __forceinline__ T ld_global_nt(detail::hip_global_cptr_t<T> ptr) {
    return ld_weight<NT>(ptr);
}
#endif

} // namespace hf
