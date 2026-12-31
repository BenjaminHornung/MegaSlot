// ============================================================================
// Wave-79: On-Demand OpticPak 756x756 Vision GPU Layer-Streaming Runtime
//
// Standalone HIP/CUDA translation unit implementing:
//   - Zero-permanent-VRAM on-demand layer streaming from mmap'd host DDR5
//     (3.34 GB vision_mmproj_ema_bf16.safetensors + 528 KB anchored re-entry)
//   - 2-slot async ping-pong H2D overlapped with gfx1100 BF16 WMMA hipBLAS
//     GEMMs (FullLayerPingPong 208.02 MiB, SubLayerPingPong 144.01 MiB, or
//     SingleSlotSync 104.01 MiB), supporting zero-alloc borrowed arena scratch
//     OR transient hipMalloc/hipFree (0 B permanent VRAM on every exit path!)
//   - Wave32-tuned, 0-spill, 0-live-VOPD gfx1100 kernels:
//       * opticpak_build_rope_table_kernel     (Mistral-native Pixtral 2D axial RoPE)
//       * opticpak_rmsnorm_bf16_kernel         (ln_pre, attn_norm, ffn_norm, pre_mm_norm)
//       * opticpak_2d_rope_qk_bf16_kernel      (complex adjacent-pair Q/K rotation)
//       * opticpak_flash_attn_bidir_bf16_kernel(online-softmax O(N) FlashAttention, 16 KiB LDS)
//       * opticpak_swiglu_bf16_kernel          (fused SiLU(gate) * up)
//       * opticpak_residual_add_bf16_kernel    (in-place residual add)
//       * opticpak_anchored_reentry_rms_sub_bf16_kernel (C-2b RMSNorm(h_final - mu, 1e-12))
//       * opticpak_patch_merger_unfold_bf16_kernel (channel-major F.unfold [d, dy, dx])
//       * opticpak_gelu_tanh_bf16_kernel       (exact tanh-approx GELU)
//       * opticpak_bf16_to_fp16_checked_kernel (FP16 output + fail-closed finite check)
//
// Offline gfx1100 compile & VOPD/spill audit:
//   hipcc --offload-arch=gfx1100 -O3 -std=c++20 -mllvm -amdgpu-enable-vopd=0 \
//     -ffp-contract=off -Inefon/include -c nefon/csrc/nemochonk/nemochonk_opticpak_runtime.cu
// ============================================================================

#include "nemochonk_opticpak_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)
#define OPTICPAK_USE_HIP 1
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#else
#define OPTICPAK_USE_HIP 0
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

namespace hf {
namespace nemochonk {
namespace opticpak {

namespace {

// ----------------------------------------------------------------------------
// Portable HIP / CUDA Runtime & BLAS Shims (avoids hip_compat macro collisions)
// ----------------------------------------------------------------------------
#if OPTICPAK_USE_HIP
using DevError  = hipError_t;
using DevStream = hipStream_t;
using DevEvent  = hipEvent_t;
using BlasHandle = hipblasHandle_t;
using BlasStatus = hipblasStatus_t;

inline constexpr DevError kDevOk = hipSuccess;
inline constexpr BlasStatus kBlasOk = HIPBLAS_STATUS_SUCCESS;
inline constexpr BlasStatus kBlasExecFail = HIPBLAS_STATUS_EXECUTION_FAILED;

inline const char* dev_err_str(DevError e) noexcept { return hipGetErrorString(e); }
inline DevError dev_malloc(void** p, size_t n) noexcept { return hipMalloc(p, n); }
inline DevError dev_free(void* p) noexcept { return hipFree(p); }
inline DevError dev_host_malloc(void** p, size_t n) noexcept {
    return hipHostMalloc(p, n, hipHostMallocDefault);
}
inline DevError dev_host_free(void* p) noexcept {
#if HIP_VERSION_MAJOR < 7
    return hipHostFree(p);
#else
    return hipFreeHost(p);
#endif
}
inline DevError dev_host_register_ro(void* p, size_t n) noexcept {
    return hipHostRegister(p, n, hipHostRegisterReadOnly);
}
inline DevError dev_host_unregister(void* p) noexcept { return hipHostUnregister(p); }
inline DevError dev_stream_create(DevStream* s) noexcept {
    return hipStreamCreateWithFlags(s, hipStreamNonBlocking);
}
inline DevError dev_stream_destroy(DevStream s) noexcept { return hipStreamDestroy(s); }
inline DevError dev_stream_sync(DevStream s) noexcept { return hipStreamSynchronize(s); }
inline DevError dev_stream_wait_event(DevStream s, DevEvent e) noexcept {
    return hipStreamWaitEvent(s, e, 0);
}
inline DevError dev_event_create(DevEvent* e) noexcept {
    return hipEventCreateWithFlags(e, hipEventDisableTiming);
}
inline DevError dev_event_destroy(DevEvent e) noexcept { return hipEventDestroy(e); }
inline DevError dev_event_record(DevEvent e, DevStream s) noexcept { return hipEventRecord(e, s); }
inline DevError dev_event_sync(DevEvent e) noexcept { return hipEventSynchronize(e); }
inline DevError dev_memcpy_h2d_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s);
}
inline DevError dev_memcpy_d2h_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, s);
}
inline DevError dev_memcpy_d2d_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, s);
}
inline DevError dev_memset_async(void* dst, int v, size_t n, DevStream s) noexcept {
    return hipMemsetAsync(dst, v, n, s);
}
inline DevError dev_last_error() noexcept { return hipGetLastError(); }
inline DevError dev_peek_last_error() noexcept { return hipPeekAtLastError(); }

inline BlasStatus blas_create(BlasHandle* h) noexcept { return hipblasCreate(h); }
inline BlasStatus blas_destroy(BlasHandle h) noexcept { return hipblasDestroy(h); }
inline BlasStatus blas_get_stream(BlasHandle h, DevStream* s) noexcept { return hipblasGetStream(h, s); }
inline BlasStatus blas_set_stream(BlasHandle h, DevStream s) noexcept { return hipblasSetStream(h, s); }

// Computes row-major Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
// where X, W, Y are BF16 (HIP_R_16BF) and accumulation is FP32 (HIPBLAS_COMPUTE_32F).
inline BlasStatus blas_gemm_bf16_rowmajor(
    BlasHandle h,
    int M,
    int N,
    int K,
    const void* W_row_NK,
    const void* X_row_MK,
    void* Y_row_MN,
    float alpha = 1.0f,
    float beta = 0.0f) noexcept {
    return hipblasGemmEx(
        h,
        HIPBLAS_OP_T,
        HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        W_row_NK, HIP_R_16BF, K,
        X_row_MK, HIP_R_16BF, K,
        &beta,
        Y_row_MN, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT);
}
#else
using DevError  = cudaError_t;
using DevStream = cudaStream_t;
using DevEvent  = cudaEvent_t;
using BlasHandle = cublasHandle_t;
using BlasStatus = cublasStatus_t;

inline constexpr DevError kDevOk = cudaSuccess;
inline constexpr BlasStatus kBlasOk = CUBLAS_STATUS_SUCCESS;
inline constexpr BlasStatus kBlasExecFail = CUBLAS_STATUS_EXECUTION_FAILED;

inline const char* dev_err_str(DevError e) noexcept { return cudaGetErrorString(e); }
inline DevError dev_malloc(void** p, size_t n) noexcept { return cudaMalloc(p, n); }
inline DevError dev_free(void* p) noexcept { return cudaFree(p); }
inline DevError dev_host_malloc(void** p, size_t n) noexcept {
    return cudaHostAlloc(p, n, cudaHostAllocDefault);
}
inline DevError dev_host_free(void* p) noexcept { return cudaFreeHost(p); }
inline DevError dev_host_register_ro(void* p, size_t n) noexcept {
    return cudaHostRegister(p, n, cudaHostRegisterReadOnly);
}
inline DevError dev_host_unregister(void* p) noexcept { return cudaHostUnregister(p); }
inline DevError dev_stream_create(DevStream* s) noexcept {
    return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
}
inline DevError dev_stream_destroy(DevStream s) noexcept { return cudaStreamDestroy(s); }
inline DevError dev_stream_sync(DevStream s) noexcept { return cudaStreamSynchronize(s); }
inline DevError dev_stream_wait_event(DevStream s, DevEvent e) noexcept {
    return cudaStreamWaitEvent(s, e, 0);
}
inline DevError dev_event_create(DevEvent* e) noexcept {
    return cudaEventCreateWithFlags(e, cudaEventDisableTiming);
}
inline DevError dev_event_destroy(DevEvent e) noexcept { return cudaEventDestroy(e); }
inline DevError dev_event_record(DevEvent e, DevStream s) noexcept { return cudaEventRecord(e, s); }
inline DevError dev_event_sync(DevEvent e) noexcept { return cudaEventSynchronize(e); }
inline DevError dev_memcpy_h2d_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
}
inline DevError dev_memcpy_d2h_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
}
inline DevError dev_memcpy_d2d_async(void* dst, const void* src, size_t n, DevStream s) noexcept {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s);
}
inline DevError dev_memset_async(void* dst, int v, size_t n, DevStream s) noexcept {
    return cudaMemsetAsync(dst, v, n, s);
}
inline DevError dev_last_error() noexcept { return cudaGetLastError(); }
inline DevError dev_peek_last_error() noexcept { return cudaPeekAtLastError(); }

inline BlasStatus blas_create(BlasHandle* h) noexcept { return cublasCreate(h); }
inline BlasStatus blas_destroy(BlasHandle h) noexcept { return cublasDestroy(h); }
inline BlasStatus blas_get_stream(BlasHandle h, DevStream* s) noexcept { return cublasGetStream(h, s); }
inline BlasStatus blas_set_stream(BlasHandle h, DevStream s) noexcept { return cublasSetStream(h, s); }

inline BlasStatus blas_gemm_bf16_rowmajor(
    BlasHandle h,
    int M,
    int N,
    int K,
    const void* W_row_NK,
    const void* X_row_MK,
    void* Y_row_MN,
    float alpha = 1.0f,
    float beta = 0.0f) noexcept {
    return cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_row_NK, CUDA_R_16BF, K,
        X_row_MK, CUDA_R_16BF, K,
        &beta,
        Y_row_MN, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
#endif

// ----------------------------------------------------------------------------
// Device BF16 / FP16 Bit Helpers (0 spills, portable across ROCm 10.4 & CUDA)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) noexcept {
    const uint32_t u = __float_as_uint(f);
    const uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t mask = 0u - static_cast<uint32_t>((u & 0x7FFFFFFFu) > 0x7F800000u);
    return static_cast<uint16_t>(rne ^ ((rne ^ qnan) & mask));
}

__device__ __forceinline__ uint16_t d_f32_to_fp16_rne(float f) noexcept {
    const uint32_t x = __float_as_uint(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu);
    const uint32_t man = x & 0x007FFFFFu;
    if (exp == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    const int32_t e10 = exp - 127 + 15;
    if (e10 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e10 <= 0) {
        if (e10 < -10) return sign;
        const uint32_t m = man | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e10);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    const uint32_t m16 = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    uint32_t out = (static_cast<uint32_t>(e10) << 10) | m16;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(out));
}

__device__ __forceinline__ float d_warp_sum_32(float v) noexcept {
#if OPTICPAK_USE_HIP
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
#endif
    return v;
}

// Wave-81: Half-wave (16-lane) reductions stay strictly within hi=0 (lanes 0..15)
// and hi=1 (lanes 16..31) — exact match for gfx1100 WMMA 16x16 accumulator rows!
__device__ __forceinline__ float d_halfwarp_max_16(float v) noexcept {
#if OPTICPAK_USE_HIP
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
#else
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
#endif
    return v;
}

__device__ __forceinline__ float d_halfwarp_sum_16(float v) noexcept {
#if OPTICPAK_USE_HIP
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
#endif
    return v;
}

// Single-instruction hardware base-2 exponential (v_exp_f32_e32) on gfx1100.
// Avoids ocml's 13-instruction Cody-Waite range-reduced expf() emitted without -ffast-math.
__device__ __forceinline__ float d_fast_exp2f(float x) noexcept {
#if OPTICPAK_USE_HIP && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    float y;
    __asm__("v_exp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint2 d_pack_bf16x4(float v0, float v1, float v2, float v3) noexcept {
    const uint32_t p0 = static_cast<uint32_t>(d_f32_to_bf16(v0)) |
                        (static_cast<uint32_t>(d_f32_to_bf16(v1)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(d_f32_to_bf16(v2)) |
                        (static_cast<uint32_t>(d_f32_to_bf16(v3)) << 16);
    return make_uint2(p0, p1);
}

#if OPTICPAK_USE_HIP && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__))
#define OPTICPAK_HAS_GFX1100_BF16_WMMA 1
using op_bf16x16_t = short __attribute__((ext_vector_type(16)));
using op_f32x8_t   = float __attribute__((ext_vector_type(8)));
using op_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));
using op_u32x4_t   = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ op_f32x8_t op_wmma_bf16_f32(
    op_bf16x16_t a, op_bf16x16_t b, op_f32x8_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ int op_lds_swz_c8(int row, int c8) noexcept {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

__device__ __forceinline__ int op_vt_swz_c8(int d, int c8) noexcept {
    return (c8 ^ (((d >> 1) ^ (d >> 3)) & 3)) << 3;
}

__device__ __forceinline__ void op_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ op_bf16x16_t op_ld_vt_bf16x16_swz(
    const uint16_t* row_ptr, int d, int part) noexcept {
    const op_u32x4_t a = *reinterpret_cast<const op_u32x4_t*>(row_ptr + op_vt_swz_c8(d, part * 2));
    const op_u32x4_t b = *reinterpret_cast<const op_u32x4_t*>(row_ptr + op_vt_swz_c8(d, part * 2 + 1));
    const op_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(op_bf16x16_t, v);
}

__device__ __forceinline__ op_bf16x16_t op_ld_bf16x16_swz(
    const uint16_t* row_ptr, int row, int ks) noexcept {
    const op_u32x4_t a = *reinterpret_cast<const op_u32x4_t*>(row_ptr + op_lds_swz_c8(row, ks * 2));
    const op_u32x4_t b = *reinterpret_cast<const op_u32x4_t*>(row_ptr + op_lds_swz_c8(row, ks * 2 + 1));
    const op_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(op_bf16x16_t, v);
}

__device__ __forceinline__ op_bf16x16_t op_ld_bf16x16_lin(const uint16_t* ptr) noexcept {
    const op_u32x4_t a = *reinterpret_cast<const op_u32x4_t*>(ptr);
    const op_u32x4_t b = *reinterpret_cast<const op_u32x4_t*>(ptr + 8);
    const op_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(op_bf16x16_t, v);
}

__device__ __forceinline__ void op_wave_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}
#else
#define OPTICPAK_HAS_GFX1100_BF16_WMMA 0
#endif

// ----------------------------------------------------------------------------
// Kernel 1: Build Mistral-Native Pixtral 2D Axial RoPE Tables [N, 64] FP32
//   Matches mistral_inference.rope.precompute_freqs_cis_2d:
//     freqs[m] = rope_theta^(-2m / head_dim), m in [0, head_dim/2)
//     row_half = ceil(half_dim / 2) (= 32 for head_dim=128)
//     k in [0, row_half):        axis = row, m = 2*k             (freqs[0::2])
//     k in [row_half, half_dim): axis = col, m = 2*(k-row_half)+1 (freqs[1::2])
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64) opticpak_build_rope_table_kernel(
    const uint32_t* __restrict__ coords_rc,  // [N, 2]: (row, col)
    uint32_t n_tokens,
    uint32_t half_dim,
    float inv_head_dim,
    float log_rope_theta,
    float* __restrict__ cos_half,
    float* __restrict__ sin_half) {
    const uint32_t tok = blockIdx.x;
    const uint32_t k = threadIdx.x;
    if (tok >= n_tokens || k >= half_dim) return;
    const uint32_t row_half = (half_dim + 1u) >> 1;
    const bool is_col = (k >= row_half);
    const uint32_t pos = coords_rc[tok * 2u + (is_col ? 1u : 0u)];
    const uint32_t freq_idx = is_col ? (2u * (k - row_half) + 1u) : (2u * k);
    const float freq = expf(-static_cast<float>(2u * freq_idx) * inv_head_dim * log_rope_theta);
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);
    const size_t idx = static_cast<size_t>(tok) * half_dim + k;
    cos_half[idx] = c;
    sin_half[idx] = s;
}

// ----------------------------------------------------------------------------
// Kernel 2: Row-wise BF16 RMSNorm (2-pass L1-resident, ~16 VGPRs, 0/0 spills)
//   Used for ln_pre, attention_norm, ffn_norm, and pre_mm_projector_norm.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t n_tokens,
    uint32_t dim,
    float eps) {
    const uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xt = x + static_cast<size_t>(tok) * dim;
    uint16_t* ot = out + static_cast<size_t>(tok) * dim;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = d_bf16_to_f32(xt[i]);
        local_ss += v * v;
    }
    const float warp_ss = d_warp_sum_32(local_ss);

    __shared__ float smem[8];
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    if (lane_id == 0u) smem[warp_id] = warp_ss;
    __syncthreads();

    float total_ss = 0.0f;
    if (warp_id == 0u) {
        const float v = (lane_id < 8u) ? smem[lane_id] : 0.0f;
        total_ss = d_warp_sum_32(v);
        if (lane_id == 0u) smem[0] = rsqrtf(total_ss / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = d_bf16_to_f32(xt[i]) * inv_rms * d_bf16_to_f32(w[i]);
        ot[i] = d_f32_to_bf16(v);
    }
}

// Wave-81: Vectorized 4xBF16 (uint2) RMSNorm (requires dim % 4 == 0, e.g. dim=2048).
__global__ void __launch_bounds__(256) opticpak_rmsnorm_bf16_vec4_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t n_tokens,
    uint32_t dim,
    float eps) {
    const uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t dim4 = dim >> 2;
    const uint2* xt4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(tok) * dim);
    const uint2* wt4 = reinterpret_cast<const uint2*>(w);
    uint2* ot4 = reinterpret_cast<uint2*>(out + static_cast<size_t>(tok) * dim);

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim4; i += 256u) {
        const uint2 xv = xt4[i];
        const float v0 = d_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        const float v1 = d_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        const float v2 = d_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        const float v3 = d_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        local_ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    const float warp_ss = d_warp_sum_32(local_ss);

    __shared__ float smem[8];
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    if (lane_id == 0u) smem[warp_id] = warp_ss;
    __syncthreads();

    if (warp_id == 0u) {
        const float v = (lane_id < 8u) ? smem[lane_id] : 0.0f;
        const float total_ss = d_warp_sum_32(v);
        if (lane_id == 0u) smem[0] = rsqrtf(total_ss / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (uint32_t i = tid; i < dim4; i += 256u) {
        const uint2 xv = xt4[i];
        const uint2 wv = wt4[i];
        const float y0 = d_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)) * inv_rms *
                         d_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const float y1 = d_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)) * inv_rms *
                         d_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
        const float y2 = d_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)) * inv_rms *
                         d_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const float y3 = d_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)) * inv_rms *
                         d_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
        ot4[i] = d_pack_bf16x4(y0, y1, y2, y3);
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: In-place Mistral-Native Complex Adjacent-Pair 2D RoPE on Q and K
//   Matches mistral_inference.rope.apply_rotary_emb:
//     (x[2k] + i*x[2k+1]) * (cos[k] + i*sin[k])
//   Grid: (N, num_heads), Block: 64 threads (1 thread per k in [0..63]).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64) opticpak_2d_rope_qk_bf16_kernel(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k_mat,
    const float* __restrict__ cos_half,
    const float* __restrict__ sin_half,
    uint32_t n_tokens,
    uint32_t num_heads,
    uint32_t head_dim) {
    const uint32_t tok = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t i = threadIdx.x;
    const uint32_t half = head_dim >> 1;
    if (tok >= n_tokens || head >= num_heads || i >= half) return;

    const size_t cs_idx = static_cast<size_t>(tok) * half + i;
    const float c = cos_half[cs_idx];
    const float s = sin_half[cs_idx];

    const size_t base = (static_cast<size_t>(tok) * num_heads + head) * head_dim;
    const uint32_t pair = i << 1;
    const float q0 = d_bf16_to_f32(q[base + pair]);
    const float q1 = d_bf16_to_f32(q[base + pair + 1u]);
    q[base + pair]      = d_f32_to_bf16(q0 * c - q1 * s);
    q[base + pair + 1u] = d_f32_to_bf16(q0 * s + q1 * c);

    const float k0 = d_bf16_to_f32(k_mat[base + pair]);
    const float k1 = d_bf16_to_f32(k_mat[base + pair + 1u]);
    k_mat[base + pair]      = d_f32_to_bf16(k0 * c - k1 * s);
    k_mat[base + pair + 1u] = d_f32_to_bf16(k0 * s + k1 * c);
}

// ----------------------------------------------------------------------------
// Kernel 4: Online-Softmax Bidirectional Multi-Head FlashAttention (head_dim=128)
//   - Zero global N*N workspace!
//   - 128 threads = 4 Wave32s per WG, 4 query rows per WG, BK=32 K/V tile in
//     16 KiB LDS (8 KiB K + 8 KiB V), 4 head dims per lane -> ~36 VGPRs, 0/0 spills.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) opticpak_flash_attn_bidir_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t n_tokens,
    uint32_t num_heads) {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kBk = 32u;
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t head = blockIdx.y;
    const uint32_t q_row = blockIdx.x * 4u + warp_id;
    const uint32_t hidden = num_heads * kHeadDim;
    const uint32_t d_base = lane_id * 4u;

    __shared__ uint16_t s_k[kBk][kHeadDim];
    __shared__ uint16_t s_v[kBk][kHeadDim];

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    const bool valid_q = (q_row < n_tokens);
    if (valid_q) {
        const size_t q_off = static_cast<size_t>(q_row) * hidden + static_cast<size_t>(head) * kHeadDim + d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        q0 = d_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)) * kScale;
        q1 = d_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)) * kScale;
        q2 = d_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)) * kScale;
        q3 = d_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)) * kScale;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint32_t kv_start = 0u; kv_start < n_tokens; kv_start += kBk) {
        const uint32_t tile_n = (n_tokens - kv_start < kBk) ? (n_tokens - kv_start) : kBk;

        // Cooperative vectorized 64-bit load of K and V tiles (4xBF16 per uint2).
        for (uint32_t row = warp_id; row < kBk; row += 4u) {
            const uint32_t kv_row = kv_start + row;
            uint2* sk_dst = reinterpret_cast<uint2*>(&s_k[row][d_base]);
            uint2* sv_dst = reinterpret_cast<uint2*>(&s_v[row][d_base]);
            if (kv_row < n_tokens) {
                const size_t kv_off = static_cast<size_t>(kv_row) * hidden +
                                      static_cast<size_t>(head) * kHeadDim + d_base;
                *sk_dst = *reinterpret_cast<const uint2*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint2*>(v + kv_off);
            } else {
                *sk_dst = make_uint2(0u, 0u);
                *sv_dst = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (valid_q) {
            for (uint32_t j = 0u; j < tile_n; ++j) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[j][d_base]);
                const float k0 = d_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
                const float k1 = d_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
                const float k2 = d_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
                const float k3 = d_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));
                const float part = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                const float score = d_warp_sum_32(part);

                const float m_new = fmaxf(m_i, score);
                const float exp_old = expf(m_i - m_new);
                const float exp_cur = expf(score - m_new);

                const uint2 vv = *reinterpret_cast<const uint2*>(&s_v[j][d_base]);
                const float v0 = d_bf16_to_f32(static_cast<uint16_t>(vv.x & 0xFFFFu));
                const float v1 = d_bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
                const float v2 = d_bf16_to_f32(static_cast<uint16_t>(vv.y & 0xFFFFu));
                const float v3 = d_bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));

                acc0 = acc0 * exp_old + exp_cur * v0;
                acc1 = acc1 * exp_old + exp_cur * v1;
                acc2 = acc2 * exp_old + exp_cur * v2;
                acc3 = acc3 * exp_old + exp_cur * v3;
                l_i = l_i * exp_old + exp_cur;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t o_off = static_cast<size_t>(q_row) * hidden + static_cast<size_t>(head) * kHeadDim + d_base;
        const uint32_t p0 = static_cast<uint32_t>(d_f32_to_bf16(acc0 * inv_l)) |
                            (static_cast<uint32_t>(d_f32_to_bf16(acc1 * inv_l)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(d_f32_to_bf16(acc2 * inv_l)) |
                            (static_cast<uint32_t>(d_f32_to_bf16(acc3 * inv_l)) << 16);
        *reinterpret_cast<uint2*>(out + o_off) = make_uint2(p0, p1);
    }
}

// ----------------------------------------------------------------------------
// Kernel 4B (Wave-81, opt-in): RDNA3 gfx1100 BF16 WMMA Bidirectional FlashAttention
//   - Zero global N*N workspace (O(N) memory, 0 B extra VRAM!)
//   - 128 threads = 4 Wave32s, BQ=64 (16 Q rows/warp), BK=32 (2x16 K/V sub-tiles)
//   - 22 KiB LDS: s_k[32][128] XOR-swizzled (8 KiB) + s_v_t[128][40] (10 KiB)
//                 + s_p[4][2][16][16] (4 KiB)
//   - Pre-scaled base-2 online softmax using single-instruction v_exp_f32_e32
//     and 1 O_acc rescale per 32 K/V rows (64x fewer exp calls per score vs scalar!)
//   - Half-wave 16-lane __shfl_xor(8,4,2,1) max/sum matches WMMA accumulator layout.
// ----------------------------------------------------------------------------
#if OPTICPAK_HAS_GFX1100_BF16_WMMA
__global__ void __launch_bounds__(128) opticpak_flash_attn_bidir_wmma_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t n_tokens,
    uint32_t num_heads) {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kBk = 32u;
    constexpr uint32_t kVtStride = 40u;  // 16B-aligned padded stride (80 B = 20 banks)
    // (1 / sqrt(128)) * log2(e)
    constexpr float kScaleLog2e = 0.12751743510735868f;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t l16 = lane_id & 15u;
    const uint32_t hi = lane_id >> 4;
    const uint32_t head = blockIdx.y;
    const uint32_t q_tile_base = blockIdx.x * 64u + warp_id * 16u;
    const uint32_t q_row_ab = q_tile_base + l16;
    const uint32_t hidden = num_heads * kHeadDim;
    const uint32_t head_off = head * kHeadDim;

    __shared__ alignas(16) uint16_t s_k[kBk][kHeadDim];
    __shared__ alignas(16) uint16_t s_v_t[kHeadDim][kVtStride];
    __shared__ alignas(16) uint16_t s_p[4][2][16][16];

    const bool valid_q_ab = (q_row_ab < n_tokens);
    const uint16_t* q_row_ptr = valid_q_ab
        ? (q + static_cast<size_t>(q_row_ab) * hidden + head_off)
        : nullptr;

    op_f32x8_t o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i[8];
    float l_i[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_i[i] = -1e30f;
        l_i[i] = 0.0f;
    }

    const uint32_t ld_row_in_step = tid >> 4;  // 0..7
    const uint32_t ld_c8 = tid & 15u;          // 0..15 (8 BF16 = 16 B per chunk)
    const uint32_t ld_d_base = ld_c8 * 8u;

    for (uint32_t kv_start = 0u; kv_start < n_tokens; kv_start += kBk) {
        // 1. Cooperative vectorized load of K (XOR-swizzled) & V (transposed).
#pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t row = step * 8u + ld_row_in_step;
            const uint32_t kv_row = kv_start + row;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kv_row < n_tokens) {
                const size_t kv_off = static_cast<size_t>(kv_row) * hidden + head_off + ld_d_base;
                kv = *reinterpret_cast<const uint4*>(k + kv_off);
                vv = *reinterpret_cast<const uint4*>(v + kv_off);
            }
            *reinterpret_cast<uint4*>(&s_k[row][op_lds_swz_c8(static_cast<int>(row), static_cast<int>(ld_c8))]) = kv;
            s_v_t[ld_d_base + 0u][row] = static_cast<uint16_t>(vv.x & 0xFFFFu);
            s_v_t[ld_d_base + 1u][row] = static_cast<uint16_t>(vv.x >> 16);
            s_v_t[ld_d_base + 2u][row] = static_cast<uint16_t>(vv.y & 0xFFFFu);
            s_v_t[ld_d_base + 3u][row] = static_cast<uint16_t>(vv.y >> 16);
            s_v_t[ld_d_base + 4u][row] = static_cast<uint16_t>(vv.z & 0xFFFFu);
            s_v_t[ld_d_base + 5u][row] = static_cast<uint16_t>(vv.z >> 16);
            s_v_t[ld_d_base + 6u][row] = static_cast<uint16_t>(vv.w & 0xFFFFu);
            s_v_t[ld_d_base + 7u][row] = static_cast<uint16_t>(vv.w >> 16);
        }
        __syncthreads();

        // 2. Compute S0 = Q[16,128] @ K[0:16,128]^T and S1 = Q[16,128] @ K[16:32,128]^T.
        op_f32x8_t s0 = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        op_f32x8_t s1 = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            op_bf16x16_t a_q;
            if (valid_q_ab) {
                a_q = op_ld_bf16x16_lin(q_row_ptr + kt * 16);
            } else {
                const op_u32x8_t z = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                a_q = __builtin_bit_cast(op_bf16x16_t, z);
            }
            const op_bf16x16_t b_k0 = op_ld_bf16x16_swz(&s_k[l16][0], static_cast<int>(l16), kt);
            const op_bf16x16_t b_k1 = op_ld_bf16x16_swz(&s_k[16u + l16][0], static_cast<int>(l16), kt);
            s0 = op_wmma_bf16_f32(a_q, b_k0, s0);
            s1 = op_wmma_bf16_f32(a_q, b_k1, s1);
        }

        // 3. Scale by (1/sqrt(128)) * log2(e) + tail mask for partial last K/V tile.
        const bool is_tail = (kv_start + kBk > n_tokens);
        const bool valid_k0 = !is_tail || (kv_start + l16 < n_tokens);
        const bool valid_k1 = !is_tail || (kv_start + 16u + l16 < n_tokens);

        // 4. Single online-softmax update & single O_acc rescale for all 32 K/V rows!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv0 = valid_k0 ? (s0[i] * kScaleLog2e) : -1e30f;
            const float sv1 = valid_k1 ? (s1[i] * kScaleLog2e) : -1e30f;
            const float tm = d_halfwarp_max_16(fmaxf(sv0, sv1));
            const float m_new = fmaxf(m_i[i], tm);
            const float alpha = d_fast_exp2f(m_i[i] - m_new);
            const float p0 = valid_k0 ? d_fast_exp2f(sv0 - m_new) : 0.0f;
            const float p1 = valid_k1 ? d_fast_exp2f(sv1 - m_new) : 0.0f;

#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][i] *= alpha;
            }
            l_i[i] = l_i[i] * alpha + d_halfwarp_sum_16(p0 + p1);
            m_i[i] = m_new;

            const uint32_t r_local = static_cast<uint32_t>(2 * i) + hi;
            s_p[warp_id][0][r_local][l16] = d_f32_to_bf16(p0);
            s_p[warp_id][1][r_local][l16] = d_f32_to_bf16(p1);
        }
        op_wave_lds_barrier();

        // 5. O_acc += P0[16,16] @ V0[16,128] + P1[16,16] @ V1[16,128].
        const op_bf16x16_t a_p0 = op_ld_bf16x16_lin(&s_p[warp_id][0][l16][0]);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const op_bf16x16_t b_v0 = op_ld_bf16x16_lin(&s_v_t[dt * 16 + static_cast<int>(l16)][0]);
            o_acc[dt] = op_wmma_bf16_f32(a_p0, b_v0, o_acc[dt]);
        }
        if (kv_start + 16u < n_tokens) {
            const op_bf16x16_t a_p1 = op_ld_bf16x16_lin(&s_p[warp_id][1][l16][0]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const op_bf16x16_t b_v1 = op_ld_bf16x16_lin(&s_v_t[dt * 16 + static_cast<int>(l16)][16]);
                o_acc[dt] = op_wmma_bf16_f32(a_p1, b_v1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize & store BF16 output rows.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q_row = q_tile_base + static_cast<uint32_t>(2 * i) + hi;
        if (q_row < n_tokens) {
            const float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
            uint16_t* o_row_ptr = out + static_cast<size_t>(q_row) * hidden + head_off;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_row_ptr[dt * 16 + static_cast<int>(l16)] = d_f32_to_bf16(o_acc[dt][i] * inv_l);
            }
        }
    }
}
#endif

__device__ __forceinline__ float d_fast_silu_f32(float g) noexcept {
    constexpr float kLog2e = 1.4426950408889634f;
    if (g < -80.0f) return 0.0f;
    const float t = d_fast_exp2f(fminf(-g * kLog2e, 125.0f));
    return g / (1.0f + t);
}

#if OPTICPAK_HAS_GFX1100_BF16_WMMA
// ----------------------------------------------------------------------------
// Kernel 4C (Wave-90, opt-in NEFON_OPTICPAK_W90_TURBO=1):
//   XOR-swizzled s_v_t[128][32] WMMA Bidirectional FlashAttention (20 KiB LDS,
//   -2 KiB vs v1, occupancy 5->6 waves/SIMD, 4x fewer write bank conflicts: 16->4).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) opticpak_flash_attn_bidir_wmma_v2_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t n_tokens,
    uint32_t num_heads) {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kBk = 32u;
    constexpr float kScaleLog2e = 0.12751743510735868f;  // (1 / sqrt(128)) * log2(e)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t l16 = lane_id & 15u;
    const uint32_t hi = lane_id >> 4;
    const uint32_t head = blockIdx.y;
    const uint32_t q_tile_base = blockIdx.x * 64u + warp_id * 16u;
    const uint32_t q_row_ab = q_tile_base + l16;
    const uint32_t hidden = num_heads * kHeadDim;
    const uint32_t head_off = head * kHeadDim;

    __shared__ alignas(16) uint16_t s_k[kBk][kHeadDim];
    __shared__ alignas(16) uint16_t s_v_t[kHeadDim][kBk];
    __shared__ alignas(16) uint16_t s_p[4][2][16][16];

    const bool valid_q_ab = (q_row_ab < n_tokens);
    const uint16_t* q_row_ptr = valid_q_ab
        ? (q + static_cast<size_t>(q_row_ab) * hidden + head_off)
        : nullptr;

    op_f32x8_t o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i[8];
    float l_i[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_i[i] = -1e30f;
        l_i[i] = 0.0f;
    }

    const uint32_t ld_row_in_step = tid >> 4;  // 0..7
    const uint32_t ld_c8 = tid & 15u;          // 0..15
    const uint32_t ld_d_base = ld_c8 * 8u;

    for (uint32_t kv_start = 0u; kv_start < n_tokens; kv_start += kBk) {
#pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t row = step * 8u + ld_row_in_step;
            const uint32_t kv_row = kv_start + row;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kv_row < n_tokens) {
                const size_t kv_off = static_cast<size_t>(kv_row) * hidden + head_off + ld_d_base;
                kv = *reinterpret_cast<const uint4*>(k + kv_off);
                vv = *reinterpret_cast<const uint4*>(v + kv_off);
            }
            *reinterpret_cast<uint4*>(&s_k[row][op_lds_swz_c8(static_cast<int>(row), static_cast<int>(ld_c8))]) = kv;
            const int r_c8 = static_cast<int>(row >> 3);
            const uint32_t r_lo = row & 7u;
            const uint16_t vvals[8] = {
                static_cast<uint16_t>(vv.x & 0xFFFFu),
                static_cast<uint16_t>(vv.x >> 16),
                static_cast<uint16_t>(vv.y & 0xFFFFu),
                static_cast<uint16_t>(vv.y >> 16),
                static_cast<uint16_t>(vv.z & 0xFFFFu),
                static_cast<uint16_t>(vv.z >> 16),
                static_cast<uint16_t>(vv.w & 0xFFFFu),
                static_cast<uint16_t>(vv.w >> 16),
            };
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const int d_cur = static_cast<int>(ld_d_base + kk);
                s_v_t[d_cur][static_cast<uint32_t>(op_vt_swz_c8(d_cur, r_c8)) + r_lo] = vvals[kk];
            }
        }
        op_lds_barrier();

        op_f32x8_t s0 = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        op_f32x8_t s1 = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            op_bf16x16_t a_q;
            if (valid_q_ab) {
                a_q = op_ld_bf16x16_lin(q_row_ptr + kt * 16);
            } else {
                const op_u32x8_t z = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                a_q = __builtin_bit_cast(op_bf16x16_t, z);
            }
            const op_bf16x16_t b_k0 = op_ld_bf16x16_swz(&s_k[l16][0], static_cast<int>(l16), kt);
            const op_bf16x16_t b_k1 = op_ld_bf16x16_swz(&s_k[16u + l16][0], static_cast<int>(l16), kt);
            s0 = op_wmma_bf16_f32(a_q, b_k0, s0);
            s1 = op_wmma_bf16_f32(a_q, b_k1, s1);
        }

        const bool is_tail = (kv_start + kBk > n_tokens);
        const bool valid_k0 = !is_tail || (kv_start + l16 < n_tokens);
        const bool valid_k1 = !is_tail || (kv_start + 16u + l16 < n_tokens);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv0 = valid_k0 ? (s0[i] * kScaleLog2e) : -1e30f;
            const float sv1 = valid_k1 ? (s1[i] * kScaleLog2e) : -1e30f;
            const float tm = d_halfwarp_max_16(fmaxf(sv0, sv1));
            const float m_new = fmaxf(m_i[i], tm);
            const float alpha = d_fast_exp2f(m_i[i] - m_new);
            const float p0 = valid_k0 ? d_fast_exp2f(sv0 - m_new) : 0.0f;
            const float p1 = valid_k1 ? d_fast_exp2f(sv1 - m_new) : 0.0f;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][i] *= alpha;
            }
            l_i[i] = l_i[i] * alpha + d_halfwarp_sum_16(p0 + p1);
            m_i[i] = m_new;
            const uint32_t r_local = static_cast<uint32_t>(2 * i) + hi;
            s_p[warp_id][0][r_local][l16] = d_f32_to_bf16(p0);
            s_p[warp_id][1][r_local][l16] = d_f32_to_bf16(p1);
        }
        op_wave_lds_barrier();

        const op_bf16x16_t a_p0 = op_ld_bf16x16_lin(&s_p[warp_id][0][l16][0]);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d_v = dt * 16 + static_cast<int>(l16);
            const op_bf16x16_t b_v0 = op_ld_vt_bf16x16_swz(&s_v_t[d_v][0], d_v, 0);
            o_acc[dt] = op_wmma_bf16_f32(a_p0, b_v0, o_acc[dt]);
        }
        if (kv_start + 16u < n_tokens) {
            const op_bf16x16_t a_p1 = op_ld_bf16x16_lin(&s_p[warp_id][1][l16][0]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_v = dt * 16 + static_cast<int>(l16);
                const op_bf16x16_t b_v1 = op_ld_vt_bf16x16_swz(&s_v_t[d_v][0], d_v, 1);
                o_acc[dt] = op_wmma_bf16_f32(a_p1, b_v1, o_acc[dt]);
            }
        }
        op_lds_barrier();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q_row = q_tile_base + static_cast<uint32_t>(2 * i) + hi;
        if (q_row < n_tokens) {
            const float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
            uint16_t* o_row_ptr = out + static_cast<size_t>(q_row) * hidden + head_off;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_row_ptr[dt * 16 + static_cast<int>(l16)] = d_f32_to_bf16(o_acc[dt][i] * inv_l);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4D (Wave-90, opt-in NEFON_OPTICPAK_W90_TURBO=1):
//   Direct gfx1100 BF16 x BF16 -> BF16 WMMA GEMM (Y[M,N] = alpha*X[M,K]@W[N,K]^T + beta*Y).
//   BM=64, BN=128, BK=32, 256 threads (2x4 waves, 32x32/wave), 24 KiB double-buffered
//   XOR-swizzled LDS, FP32 accumulation, bit-exact RNE BF16 epilogue.
//   Completely bypasses hipBLASLt/rocRoller ~1.82s per-shape cold JIT & MT64x96 regression!
// ----------------------------------------------------------------------------
template <bool K_ALIGNED_32, int BETA_MODE>
__global__ void __launch_bounds__(256) opticpak_bf16_gemm_wmma_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Y,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int WM = 32;
    constexpr int WN = 32;
    constexpr int TM = 2;
    constexpr int TN = 2;

    const int bn = static_cast<int>(blockIdx.x) * BN;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    if (bn >= N || bm >= M) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int warp_m = warp >> 2;  // 0..1
    const int warp_n = warp & 3;   // 0..3

    __shared__ alignas(16) uint16_t s_x[2][BM][BK];
    __shared__ alignas(16) uint16_t s_w[2][BN][BK];

    const int r0 = tid >> 2;       // 0..63
    const int c8 = tid & 3;        // 0..3
    const int swz_col = op_lds_swz_c8(r0, c8);

    const int xm = bm + r0;
    const int xm_safe = (xm < M) ? xm : bm;
    const int wn0 = bn + r0;
    const int wn1 = bn + r0 + 64;
    const int wn0_safe = (wn0 < N) ? wn0 : bn;
    const int wn1_safe = (wn1 < N) ? wn1 : bn;

    const uint16_t* x_row = X + static_cast<size_t>(xm_safe) * static_cast<size_t>(K);
    const uint16_t* w0_row = W + static_cast<size_t>(wn0_safe) * static_cast<size_t>(K);
    const uint16_t* w1_row = W + static_cast<size_t>(wn1_safe) * static_cast<size_t>(K);

    op_u32x4_t xv{};
    op_u32x4_t wv0{};
    op_u32x4_t wv1{};

    auto load_tile = [&](int k0) {
        if constexpr (K_ALIGNED_32) {
            const int kc = k0 + (c8 << 3);
            xv  = *reinterpret_cast<const op_u32x4_t*>(x_row + kc);
            wv0 = *reinterpret_cast<const op_u32x4_t*>(w0_row + kc);
            wv1 = *reinterpret_cast<const op_u32x4_t*>(w1_row + kc);
        } else {
            alignas(16) uint16_t tx[8], tw0[8], tw1[8];
            const int k_base = k0 + (c8 << 3);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int gk = k_base + kk;
                if (gk < K) {
                    tx[kk]  = x_row[gk];
                    tw0[kk] = w0_row[gk];
                    tw1[kk] = w1_row[gk];
                } else {
                    tx[kk] = 0u;
                    tw0[kk] = 0u;
                    tw1[kk] = 0u;
                }
            }
            xv  = __builtin_bit_cast(op_u32x4_t, *reinterpret_cast<const uint4*>(tx));
            wv0 = __builtin_bit_cast(op_u32x4_t, *reinterpret_cast<const uint4*>(tw0));
            wv1 = __builtin_bit_cast(op_u32x4_t, *reinterpret_cast<const uint4*>(tw1));
        }
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<op_u32x4_t*>(&s_x[buf][r0][swz_col]) = xv;
        *reinterpret_cast<op_u32x4_t*>(&s_w[buf][r0][swz_col]) = wv0;
        *reinterpret_cast<op_u32x4_t*>(&s_w[buf][r0 + 64][swz_col]) = wv1;
    };

    op_f32x8_t acc[TM][TN];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            acc[mi][ni] = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int ar0 = warp_m * WM + l16;
    const int br0 = warp_n * WN + l16;
    auto mma_step = [&](int buf, int ks) {
        op_bf16x16_t a[TM];
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            a[mi] = op_ld_bf16x16_swz(&s_x[buf][ar0 + mi * 16][0], l16, ks);
        }
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const op_bf16x16_t b = op_ld_bf16x16_swz(&s_w[buf][br0 + ni * 16][0], l16, ks);
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                acc[mi][ni] = op_wmma_bf16_f32(a[mi], b, acc[mi][ni]);
            }
        }
    };

    load_tile(0);
    store_tile(0);
    op_lds_barrier();
    int buf = 0;
    for (int k0 = BK; k0 < K; k0 += BK) {
        load_tile(k0);
        mma_step(buf, 0);
        store_tile(buf ^ 1);
        mma_step(buf, 1);
        op_lds_barrier();
        buf ^= 1;
    }
    mma_step(buf, 0);
    mma_step(buf, 1);

    const int m0_base = bm + warp_m * WM + hi;
#pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int g = bn + br0 + ni * 16;
        if (g < N) {
            int m = m0_base;
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (m < M) {
                        uint16_t* dst = Y + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(g);
                        if constexpr (BETA_MODE == 0) {
                            *dst = d_f32_to_bf16(acc[mi][ni][i]);
                        } else if constexpr (BETA_MODE == 1) {
                            *dst = d_f32_to_bf16(acc[mi][ni][i] + d_bf16_to_f32(*dst));
                        } else {
                            const float prev = (beta != 0.0f) ? (beta * d_bf16_to_f32(*dst)) : 0.0f;
                            *dst = d_f32_to_bf16(alpha * acc[mi][ni][i] + prev);
                        }
                    }
                    m += 2;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4E (Wave-90, opt-in NEFON_OPTICPAK_W90_TURBO=1):
//   Fused W1 + W3 + SwiGLU WMMA Kernel: out[M,I] = silu(X @ W1^T) * (X @ W3^T).
//   BM=64, BN=64, BK=32, 256 threads (2x4 waves, 32x16/wave), 24 KiB double-buffered
//   XOR-swizzled LDS (X loaded ONCE and shared by W1 & W3!), 32 acc VGPRs.
//   Eliminates d_up HBM write/read, d_gate re-read, and 30 swiglu launches
//   (-2.39 GiB HBM traffic at 1280x720, -1.76 GiB at 640x360, 0 B extra VRAM!).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_bf16_w1w3_swiglu_wmma_kernel(
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W3,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Out,
    int M,
    int N,
    int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int WM = 32;
    constexpr int WN = 16;
    constexpr int TM = 2;

    const int bn = static_cast<int>(blockIdx.x) * BN;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    if (bn >= N || bm >= M) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int warp_m = warp >> 2;  // 0..1
    const int warp_n = warp & 3;   // 0..3

    __shared__ alignas(16) uint16_t s_x[2][BM][BK];
    __shared__ alignas(16) uint16_t s_w1[2][BN][BK];
    __shared__ alignas(16) uint16_t s_w3[2][BN][BK];

    const int r0 = tid >> 2;       // 0..63
    const int c8 = tid & 3;        // 0..3
    const int swz_col = op_lds_swz_c8(r0, c8);

    const int xm = bm + r0;
    const int xm_safe = (xm < M) ? xm : bm;
    const int wn = bn + r0;
    const int wn_safe = (wn < N) ? wn : bn;

    const uint16_t* x_row  = X  + static_cast<size_t>(xm_safe) * static_cast<size_t>(K);
    const uint16_t* w1_row = W1 + static_cast<size_t>(wn_safe) * static_cast<size_t>(K);
    const uint16_t* w3_row = W3 + static_cast<size_t>(wn_safe) * static_cast<size_t>(K);

    op_u32x4_t xv{};
    op_u32x4_t w1v{};
    op_u32x4_t w3v{};

    auto load_tile = [&](int k0) {
        const int kc = k0 + (c8 << 3);
        xv  = *reinterpret_cast<const op_u32x4_t*>(x_row + kc);
        w1v = *reinterpret_cast<const op_u32x4_t*>(w1_row + kc);
        w3v = *reinterpret_cast<const op_u32x4_t*>(w3_row + kc);
    };
    auto store_tile = [&](int buf) {
        *reinterpret_cast<op_u32x4_t*>(&s_x[buf][r0][swz_col]) = xv;
        *reinterpret_cast<op_u32x4_t*>(&s_w1[buf][r0][swz_col]) = w1v;
        *reinterpret_cast<op_u32x4_t*>(&s_w3[buf][r0][swz_col]) = w3v;
    };

    op_f32x8_t g_acc[TM];
    op_f32x8_t u_acc[TM];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
        g_acc[mi] = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        u_acc[mi] = op_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int ar0 = warp_m * WM + l16;
    const int br0 = warp_n * WN + l16;
    auto mma_step = [&](int buf, int ks) {
        op_bf16x16_t a[TM];
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            a[mi] = op_ld_bf16x16_swz(&s_x[buf][ar0 + mi * 16][0], l16, ks);
        }
        const op_bf16x16_t b1 = op_ld_bf16x16_swz(&s_w1[buf][br0][0], l16, ks);
        const op_bf16x16_t b3 = op_ld_bf16x16_swz(&s_w3[buf][br0][0], l16, ks);
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            g_acc[mi] = op_wmma_bf16_f32(a[mi], b1, g_acc[mi]);
            u_acc[mi] = op_wmma_bf16_f32(a[mi], b3, u_acc[mi]);
        }
    };

    load_tile(0);
    store_tile(0);
    op_lds_barrier();
    int buf = 0;
    for (int k0 = BK; k0 < K; k0 += BK) {
        load_tile(k0);
        mma_step(buf, 0);
        store_tile(buf ^ 1);
        mma_step(buf, 1);
        op_lds_barrier();
        buf ^= 1;
    }
    mma_step(buf, 0);
    mma_step(buf, 1);

    const int g = bn + br0;
    if (g < N) {
        const int m0_base = bm + warp_m * WM + hi;
        int m = m0_base;
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (m < M) {
                    uint16_t* dst = Out + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(g);
                    const float g_val = g_acc[mi][i];
                    const float u_val = u_acc[mi][i];
                    // Match unfused BF16 SwiGLU boundary cleanly with FP32 precision inside register.
                    *dst = d_f32_to_bf16(d_fast_silu_f32(g_val) * u_val);
                }
                m += 2;
            }
        }
    }
}
#endif

// ----------------------------------------------------------------------------
// Kernel 5: Fused SwiGLU gate = silu(gate) * up (BF16)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_swiglu_bf16_kernel(
    uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= n_elems) return;
    const float g = d_bf16_to_f32(gate[idx]);
    const float u = d_bf16_to_f32(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    gate[idx] = d_f32_to_bf16(silu_g * u);
}

// Wave-81: Vectorized 4xBF16 SwiGLU using NaN-safe single-instruction v_exp_f32_e32.
__global__ void __launch_bounds__(256) opticpak_swiglu_bf16_vec4_kernel(
    uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    size_t n_elems) {
    const size_t n4 = n_elems >> 2;
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i4 < n4) {
        uint2* g4 = reinterpret_cast<uint2*>(gate);
        const uint2* u4 = reinterpret_cast<const uint2*>(up);
        const uint2 gv = g4[i4];
        const uint2 uv = u4[i4];
        const float y0 = d_fast_silu_f32(d_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu))) *
                         d_bf16_to_f32(static_cast<uint16_t>(uv.x & 0xFFFFu));
        const float y1 = d_fast_silu_f32(d_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16))) *
                         d_bf16_to_f32(static_cast<uint16_t>(uv.x >> 16));
        const float y2 = d_fast_silu_f32(d_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu))) *
                         d_bf16_to_f32(static_cast<uint16_t>(uv.y & 0xFFFFu));
        const float y3 = d_fast_silu_f32(d_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16))) *
                         d_bf16_to_f32(static_cast<uint16_t>(uv.y >> 16));
        g4[i4] = d_pack_bf16x4(y0, y1, y2, y3);
        return;
    }
    const size_t tail_idx = (n4 << 2) + (i4 - n4);
    if (tail_idx < n_elems) {
        gate[tail_idx] = d_f32_to_bf16(
            d_fast_silu_f32(d_bf16_to_f32(gate[tail_idx])) * d_bf16_to_f32(up[tail_idx]));
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: In-place Residual Add x += delta (BF16)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_residual_add_bf16_kernel(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= n_elems) return;
    x[idx] = d_f32_to_bf16(d_bf16_to_f32(x[idx]) + d_bf16_to_f32(delta[idx]));
}

// ----------------------------------------------------------------------------
// Kernel 7: C-2b Anchored Re-Entry Centering + RMSNorm(h_final - mu, 1e-12)
//   Matches train_vision_mmproj_nemochonk.py:1042-1044 bit-for-bit.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_anchored_reentry_rms_sub_bf16_kernel(
    const uint16_t* __restrict__ h_final,
    const uint16_t* __restrict__ mu,
    uint16_t* __restrict__ x_norm_out,
    uint32_t n_tokens,
    uint32_t dim,
    float eps) {
    const uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* ht = h_final + static_cast<size_t>(tok) * dim;
    uint16_t* ot = x_norm_out + static_cast<size_t>(tok) * dim;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float d = d_bf16_to_f32(ht[i]) - d_bf16_to_f32(mu[i]);
        local_ss += d * d;
    }
    const float warp_ss = d_warp_sum_32(local_ss);

    __shared__ float smem[8];
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    if (lane_id == 0u) smem[warp_id] = warp_ss;
    __syncthreads();

    if (warp_id == 0u) {
        const float v = (lane_id < 8u) ? smem[lane_id] : 0.0f;
        const float total_ss = d_warp_sum_32(v);
        if (lane_id == 0u) smem[0] = rsqrtf(total_ss / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float d = d_bf16_to_f32(ht[i]) - d_bf16_to_f32(mu[i]);
        ot[i] = d_f32_to_bf16(d * inv_rms);
    }
}

// ----------------------------------------------------------------------------
// Kernel 8: PatchMerger Exact Channel-Major F.unfold [d, dy, dx] (Tiled)
//   Matches vision_mmproj.py:495-498:
//     dst[local_m * 8192 + d*4 + dy*2 + dx] = src[((mr*2 + dy)*grid_w + (mc*2 + dx))*2048 + d]
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_patch_merger_unfold_bf16_kernel(
    const uint16_t* __restrict__ normed_raw,
    uint16_t* __restrict__ unfolded_tile,
    uint32_t grid_w,
    uint32_t merged_w,
    uint32_t m_start,
    uint32_t m_count,
    uint32_t hidden_dim) {
    const uint32_t local_m = blockIdx.x;
    if (local_m >= m_count) return;
    const uint32_t gm = m_start + local_m;
    const uint32_t mr = gm / merged_w;
    const uint32_t mc = gm % merged_w;

    const uint32_t r0 = mr * 2u;
    const uint32_t c0 = mc * 2u;
    const size_t s00 = (static_cast<size_t>(r0) * grid_w + c0) * hidden_dim;
    const size_t s01 = (static_cast<size_t>(r0) * grid_w + (c0 + 1u)) * hidden_dim;
    const size_t s10 = (static_cast<size_t>(r0 + 1u) * grid_w + c0) * hidden_dim;
    const size_t s11 = (static_cast<size_t>(r0 + 1u) * grid_w + (c0 + 1u)) * hidden_dim;
    uint16_t* dst = unfolded_tile + static_cast<size_t>(local_m) * (hidden_dim * 4u);

    for (uint32_t d = threadIdx.x; d < hidden_dim; d += 256u) {
        const size_t out_off = static_cast<size_t>(d) * 4u;
        dst[out_off + 0u] = normed_raw[s00 + d];
        dst[out_off + 1u] = normed_raw[s01 + d];
        dst[out_off + 2u] = normed_raw[s10 + d];
        dst[out_off + 3u] = normed_raw[s11 + d];
    }
}

// ----------------------------------------------------------------------------
// Kernel 9: Exact GELU(tanh) in-place on BF16 (VisionLanguageAdapter)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_gelu_tanh_bf16_kernel(
    uint16_t* __restrict__ data,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= n_elems) return;
    const float x = d_bf16_to_f32(data[idx]);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    const float y = 0.5f * x * (1.0f + tanhf(inner));
    data[idx] = d_f32_to_bf16(y);
}

// Wave-81: Vectorized 4xBF16 GELU(tanh) using single-instruction v_exp_f32_e32.
__device__ __forceinline__ float d_fast_gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kTwoLog2e = 2.8853900817779268f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    const float z = inner * kTwoLog2e;
    if (z > 80.0f) return x;
    if (z < -80.0f) return 0.0f;
    const float ez = d_fast_exp2f(fminf(z, 125.0f));
    const float th = (ez - 1.0f) / (ez + 1.0f);
    return 0.5f * x * (1.0f + th);
}

__global__ void __launch_bounds__(256) opticpak_gelu_tanh_bf16_vec4_kernel(
    uint16_t* __restrict__ data,
    size_t n_elems) {
    const size_t n4 = n_elems >> 2;
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i4 < n4) {
        uint2* d4 = reinterpret_cast<uint2*>(data);
        const uint2 dv = d4[i4];
        const float y0 = d_fast_gelu_tanh_f32(d_bf16_to_f32(static_cast<uint16_t>(dv.x & 0xFFFFu)));
        const float y1 = d_fast_gelu_tanh_f32(d_bf16_to_f32(static_cast<uint16_t>(dv.x >> 16)));
        const float y2 = d_fast_gelu_tanh_f32(d_bf16_to_f32(static_cast<uint16_t>(dv.y & 0xFFFFu)));
        const float y3 = d_fast_gelu_tanh_f32(d_bf16_to_f32(static_cast<uint16_t>(dv.y >> 16)));
        d4[i4] = d_pack_bf16x4(y0, y1, y2, y3);
        return;
    }
    const size_t tail_idx = (n4 << 2) + (i4 - n4);
    if (tail_idx < n_elems) {
        data[tail_idx] = d_f32_to_bf16(d_fast_gelu_tanh_f32(d_bf16_to_f32(data[tail_idx])));
    }
}

// ----------------------------------------------------------------------------
// Kernel 10: BF16 -> FP16 Conversion + Fail-Closed Non-Finite Detector
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) opticpak_bf16_to_fp16_checked_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_fp16,
    uint32_t* __restrict__ nonfinite_flag,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= n_elems) return;
    const float f = d_bf16_to_f32(src_bf16[idx]);
    const uint16_t h = d_f32_to_fp16_rne(f);
    dst_fp16[idx] = h;
    if ((h & 0x7C00u) == 0x7C00u) {
        atomicOr(nonfinite_flag, 1u);
    }
}

// Type-erased deleter thunk stored in OpticPakPinnedBounceCache (OP-P1-3).
void opticpak_dev_host_free_thunk(void* p) noexcept {
    if (p != nullptr) {
        (void)dev_host_free(p);
        (void)dev_last_error();
    }
}

// ----------------------------------------------------------------------------
// RAII Transient Resource Guard (Guarantees 0 B Permanent VRAM on Every Exit!)
// ----------------------------------------------------------------------------
struct TransientGpuGuard {
    void* owned_weight_vram = nullptr;
    void* owned_act_vram = nullptr;
    void* owned_flag_vram = nullptr;
    void* owned_pinned_bounce[2] = {nullptr, nullptr};
    void* owned_ring_bounce[kOpticPakAsyncRingSlots] = {nullptr, nullptr, nullptr, nullptr};
    void* registered_mmap = nullptr;
    DevStream active_compute_stream = nullptr;
    DevStream active_copy_stream = nullptr;
    DevStream owned_compute_stream = nullptr;
    DevStream owned_copy_stream = nullptr;
    DevEvent ev_copy_done[2] = {nullptr, nullptr};
    DevEvent ev_compute_done[2] = {nullptr, nullptr};
    DevEvent ev_l0_ffn_done = nullptr;  // Wave-83: Layer-0 Attn-first early dispatch fence
    DevEvent ev_ring_done[kOpticPakAsyncRingSlots] = {nullptr, nullptr, nullptr, nullptr};
    BlasHandle owned_blas = nullptr;
    BlasHandle borrowed_blas = nullptr;
    DevStream saved_blas_stream = nullptr;
    bool restore_blas_stream = false;

    ~TransientGpuGuard() {
        // OP-P0-2: ALWAYS synchronize BOTH active copy and compute streams BEFORE freeing
        // any pinned bounce buffers, device buffers, events, or streams so mid-loop errors
        // NEVER trigger async SDMA / kernel Use-After-Free!
        if (active_copy_stream) (void)dev_stream_sync(active_copy_stream);
        if (active_compute_stream && active_compute_stream != active_copy_stream) {
            (void)dev_stream_sync(active_compute_stream);
        }
        if (restore_blas_stream && borrowed_blas) {
            (void)blas_set_stream(borrowed_blas, saved_blas_stream);
        }
        if (owned_blas) (void)blas_destroy(owned_blas);
        for (uint32_t i = 0u; i < kOpticPakAsyncRingSlots; ++i) {
            if (ev_ring_done[i]) (void)dev_event_destroy(ev_ring_done[i]);
            if (owned_ring_bounce[i]) (void)dev_host_free(owned_ring_bounce[i]);
        }
        if (ev_l0_ffn_done) (void)dev_event_destroy(ev_l0_ffn_done);
        for (int i = 0; i < 2; ++i) {
            if (ev_copy_done[i]) (void)dev_event_destroy(ev_copy_done[i]);
            if (ev_compute_done[i]) (void)dev_event_destroy(ev_compute_done[i]);
            if (owned_pinned_bounce[i]) (void)dev_host_free(owned_pinned_bounce[i]);
        }
        if (owned_copy_stream) (void)dev_stream_destroy(owned_copy_stream);
        if (owned_compute_stream) (void)dev_stream_destroy(owned_compute_stream);
        if (registered_mmap) (void)dev_host_unregister(registered_mmap);
        if (owned_flag_vram) (void)dev_free(owned_flag_vram);
        if (owned_act_vram) (void)dev_free(owned_act_vram);
        if (owned_weight_vram) (void)dev_free(owned_weight_vram);
    }
};

}  // namespace

// ----------------------------------------------------------------------------
// Public GPU Layer-Streaming Executor (opticpak_gpu_encode_patches)
// ----------------------------------------------------------------------------
bool opticpak_gpu_encode_patches(
    const OpticPakHostWeightStore& weights,
    const PreprocessedPatches& prep,
    const OpticPakRuntimeConfig& cfg,
    const OpticPakBorrowedVram* borrowed,
    std::vector<uint16_t>& out_embeds_fp16,
    OpticPakEncodeStats& io_stats,
    std::string& err,
    OpticPakPinnedBounceCache* bounce_cache) {
    out_embeds_fp16.clear();
    const auto t0 = std::chrono::steady_clock::now();

    if (!weights.is_open()) {
        err = "opticpak_gpu_encode_patches: host weight store is not open";
        return false;
    }
    const uint32_t N = prep.plan.num_patches();
    const uint32_t M = prep.plan.num_img_tokens();
    if (N == 0u || M == 0u || prep.patches_bf16.size() != static_cast<size_t>(N) * kPatchConvInFeatures ||
        prep.coords.size() != N) {
        err = "opticpak_gpu_encode_patches: invalid PreprocessedPatches input";
        return false;
    }

    const bool reentry_active = cfg.enable_reentry && weights.reentry().is_active() && (cfg.reentry_alpha != 0.0f);
    // Clean 2x2 flag decoupling:
    //   - async_pipeline ONLY controls 4T L3 ring + async H2D/compute overlap + dynamic ffn_tile_rows.
    //   - wmma_attn ONLY controls WMMA FlashAttention + vec4/beta=1 compute kernels.
    const bool use_async_pipe = cfg.async_pipeline;
    const bool use_w90_turbo = cfg.w90_turbo;
    const bool is_au_int8 = weights.is_au_int8();
    if (is_au_int8 && !cfg.au_int8) {
        err = "opticpak_gpu_encode_patches: v2_quant checkpoint requires NEFON_OPTICPAK_AU_INT8=1";
        return false;
    }
    const bool use_au_native_wmma = is_au_int8 && cfg.au_int8 && cfg.au_int8_native_wmma;
    const uint64_t max_layer_bytes = weights.manifest().max_layer_bytes();
    const uint64_t max_sublayer_bytes =
        std::max(weights.manifest().max_attn_chunk_bytes(), weights.manifest().max_ffn_chunk_bytes());

    const bool use_wmma_fast_kernels = cfg.wmma_attn || use_w90_turbo;
    const uint64_t avail_w = (borrowed && borrowed->weight_pool_ptr) ? borrowed->weight_pool_bytes : 0ULL;
    const uint64_t avail_a = (borrowed && borrowed->act_pool_ptr) ? borrowed->act_pool_bytes : 0ULL;
    OpticPakStagingBudget budget = plan_opticpak_staging(
        N, M, reentry_active, cfg.staging_mode, avail_w, avail_a,
        22.0, 70.0, 25.0, max_layer_bytes, max_sublayer_bytes, use_au_native_wmma);
    if (use_async_pipe && avail_a > 0ULL) {
        // Grow ffn_tile_rows (up to full single-pass N) within borrowed act_pool headroom
        // (+256 B reserved at tail for d_nonfinite_flag so zero hipMalloc occurs per encode!).
        budget.act = plan_activation_layout_for_budget(
            N, M, reentry_active, avail_a, /*allow_grow_ffn_tile=*/true,
            512u, use_au_native_wmma);
        budget.total_transient_vram_bytes = budget.weight_pool_bytes + budget.act.total_bytes;
        budget.fits_borrowed_arena = (avail_w >= budget.weight_pool_bytes) && (avail_a >= budget.act.total_bytes);
    }
    if (!budget.act.valid) {
        err = "opticpak_gpu_encode_patches: failed to plan activation layout";
        return false;
    }

    TransientGpuGuard guard;
    auto fail_dev = [&](const char* what, DevError e) -> bool {
        err = std::string("opticpak GPU error (") + what + "): " + dev_err_str(e);
        return false;
    };
    auto fail_blas = [&](const char* what, BlasStatus s) -> bool {
        err = std::string("opticpak BLAS error (") + what + "): status=" + std::to_string(static_cast<int>(s));
        return false;
    };

    // 1. Acquire Weight Pool + Activation Pool (borrowed arena if sufficient, else transient hipMalloc).
    uint8_t* d_weight_pool = nullptr;
    uint8_t* d_act_pool = nullptr;
    bool used_borrowed_w = false;
    bool used_borrowed_a = false;

    if (borrowed && borrowed->weight_pool_ptr && borrowed->weight_pool_bytes >= budget.weight_pool_bytes) {
        d_weight_pool = static_cast<uint8_t*>(borrowed->weight_pool_ptr);
        used_borrowed_w = true;
    } else {
        DevError e = dev_malloc(reinterpret_cast<void**>(&guard.owned_weight_vram),
                                static_cast<size_t>(budget.weight_pool_bytes));
        if (e != kDevOk) return fail_dev("malloc weight_pool", e);
        d_weight_pool = static_cast<uint8_t*>(guard.owned_weight_vram);
    }

    if (borrowed && borrowed->act_pool_ptr && borrowed->act_pool_bytes >= budget.act.total_bytes) {
        d_act_pool = static_cast<uint8_t*>(borrowed->act_pool_ptr);
        used_borrowed_a = true;
    } else {
        DevError e = dev_malloc(reinterpret_cast<void**>(&guard.owned_act_vram),
                                static_cast<size_t>(budget.act.total_bytes));
        if (e != kDevOk) return fail_dev("malloc act_pool", e);
        d_act_pool = static_cast<uint8_t*>(guard.owned_act_vram);
    }

    // Independent overflow-safe nonfinite-flag tail-borrow guard (decoupled from async_pipeline/wmma_attn).
    const OpticPakExecFlags exec_flags = resolve_opticpak_exec_flags(
        cfg, used_borrowed_a, used_borrowed_a ? borrowed->act_pool_bytes : 0ULL, budget.act.total_bytes);
    uint32_t* d_nonfinite_flag = nullptr;
    if (exec_flags.borrow_nonfinite_flag) {
        // Carve nonfinite flag from idle borrowed act_pool tail (0 hipMalloc / 0 hipFree!).
        d_nonfinite_flag = reinterpret_cast<uint32_t*>(d_act_pool + exec_flags.nonfinite_flag_offset);
    } else {
        DevError e = dev_malloc(&guard.owned_flag_vram, sizeof(uint32_t));
        if (e != kDevOk) return fail_dev("malloc nonfinite_flag", e);
        d_nonfinite_flag = static_cast<uint32_t*>(guard.owned_flag_vram);
    }

    // 2. Streams, Events, and hipBLAS Handle.
    DevStream compute_s = nullptr;
    DevStream copy_s = nullptr;
    if (borrowed && borrowed->compute_stream) {
        compute_s = static_cast<DevStream>(borrowed->compute_stream);
    } else {
        DevError e = dev_stream_create(&guard.owned_compute_stream);
        if (e != kDevOk) return fail_dev("create compute_stream", e);
        compute_s = guard.owned_compute_stream;
    }
    guard.active_compute_stream = compute_s;
    if (borrowed && borrowed->copy_stream) {
        copy_s = static_cast<DevStream>(borrowed->copy_stream);
    } else {
        DevError e = dev_stream_create(&guard.owned_copy_stream);
        if (e != kDevOk) return fail_dev("create copy_stream", e);
        copy_s = guard.owned_copy_stream;
    }
    guard.active_copy_stream = copy_s;
    for (int i = 0; i < 2; ++i) {
        DevError e1 = dev_event_create(&guard.ev_copy_done[i]);
        if (e1 != kDevOk) return fail_dev("create ev_copy_done", e1);
        DevError e2 = dev_event_create(&guard.ev_compute_done[i]);
        if (e2 != kDevOk) return fail_dev("create ev_compute_done", e2);
    }
    if (use_async_pipe) {
        DevError el0 = dev_event_create(&guard.ev_l0_ffn_done);
        if (el0 != kDevOk) return fail_dev("create ev_l0_ffn_done", el0);
    }

    // OP-P0-2: Establish mutual entry ordering between compute_s and copy_s before
    // either stream touches borrowed VRAM pools (safe even if caller has prior queued work).
    if (copy_s != compute_s) {
        DevError e = dev_event_record(guard.ev_copy_done[0], copy_s);
        if (e != kDevOk) return fail_dev("record entry copy fence", e);
        e = dev_stream_wait_event(compute_s, guard.ev_copy_done[0]);
        if (e != kDevOk) return fail_dev("wait entry copy fence", e);
        e = dev_event_record(guard.ev_compute_done[0], compute_s);
        if (e != kDevOk) return fail_dev("record entry compute fence", e);
        e = dev_stream_wait_event(copy_s, guard.ev_compute_done[0]);
        if (e != kDevOk) return fail_dev("wait entry compute fence", e);
    }

    BlasHandle blas = nullptr;
    if (borrowed && borrowed->blas_handle) {
        blas = static_cast<BlasHandle>(borrowed->blas_handle);
        guard.borrowed_blas = blas;
        if (blas_get_stream(blas, &guard.saved_blas_stream) == kBlasOk) {
            guard.restore_blas_stream = true;
        }
    } else {
        BlasStatus s = blas_create(&guard.owned_blas);
        if (s != kBlasOk) return fail_blas("blas_create", s);
        blas = guard.owned_blas;
    }
    {
        BlasStatus s = blas_set_stream(blas, compute_s);
        if (s != kBlasOk) return fail_blas("blas_set_stream", s);
    }

    // 3. Pin Host Weight Transfer Path (OP-P0-1 + OP-P1-3):
    //    - On AMD HIP/ROCm Linux, cfg.allow_pin_host_mmap defaults to false because
    //      amdgpu KFD asserts HMM_PFN_REQ_WRITE and rejects PROT_READ mmap with -EFAULT.
    //    - If attempted and failed, ALWAYS clear the sticky TLS HIP/CUDA error via
    //      (void)dev_last_error() and latch bounce_cache->mmap_pin_failed.
    //    - Reuse persistent pinned host bounce buffers from bounce_cache across requests
    //      so repeated Playwright screenshots pay ZERO hipHostMalloc/hipFreeHost per call!
    bool mmap_pinned = false;
    bool used_cached_bounce = false;
    const bool try_pin_mmap =
        cfg.allow_pin_host_mmap &&
        !(bounce_cache != nullptr && bounce_cache->mmap_pin_failed) &&
        weights.mapped_base() != nullptr &&
        weights.host_mapped_bytes() > 0u;
    if (try_pin_mmap) {
        DevError e = dev_host_register_ro(
            const_cast<uint8_t*>(weights.mapped_base()),
            static_cast<size_t>(weights.host_mapped_bytes()));
        if (e == kDevOk) {
            guard.registered_mmap = const_cast<uint8_t*>(weights.mapped_base());
            mmap_pinned = true;
        } else {
            (void)dev_last_error();  // OP-P0-1: clear sticky HIP/CUDA TLS error immediately!
            if (bounce_cache != nullptr) {
                bounce_cache->mmap_pin_failed = true;
            }
        }
    }

    void* bounce_ptrs[2] = {nullptr, nullptr};
    void* ring_ptrs[kOpticPakAsyncRingSlots] = {nullptr, nullptr, nullptr, nullptr};
    bool ring_inflight[kOpticPakAsyncRingSlots] = {false, false, false, false};
    uint32_t ring_cursor = 0u;
    // Wave-83: 3x16 MiB (48 MiB) V-Cache-resident ring cuts HIP event syncs & DMAs in half
    // and eliminates the tiny 8 KiB tail slot on 104.01 MiB ViT layers.
    const uint32_t active_ring_slots =
        (use_async_pipe && cfg.ring_16m) ? kOpticPakFastRingSlots : kOpticPakAsyncRingSlots;
    const size_t active_ring_chunk =
        (use_async_pipe && cfg.ring_16m) ? kOpticPakFastRingChunkBytes : kOpticPakAsyncRingChunkBytes;
    OpticPakCopyPool* active_copy_pool = nullptr;
    std::unique_ptr<OpticPakCopyPool> owned_copy_pool;

    if (!mmap_pinned) {
        if (use_async_pipe) {
            for (uint32_t i = 0u; i < active_ring_slots; ++i) {
                DevError ev_e = dev_event_create(&guard.ev_ring_done[i]);
                if (ev_e != kDevOk) return fail_dev("create ev_ring_done", ev_e);
            }
            if (bounce_cache != nullptr) {
                used_cached_bounce = true;
                for (uint32_t i = 0u; i < active_ring_slots; ++i) {
                    if (bounce_cache->ring_slots[i] == nullptr ||
                        bounce_cache->ring_slot_bytes[i] < active_ring_chunk) {
                        if (bounce_cache->ring_slots[i] != nullptr && bounce_cache->free_fn != nullptr) {
                            bounce_cache->free_fn(bounce_cache->ring_slots[i]);
                            bounce_cache->ring_slots[i] = nullptr;
                            bounce_cache->ring_slot_bytes[i] = 0u;
                        }
                        DevError e = dev_host_malloc(&bounce_cache->ring_slots[i], active_ring_chunk);
                        if (e != kDevOk) {
                            (void)dev_last_error();
                            return fail_dev("host_malloc cached ring", e);
                        }
                        bounce_cache->ring_slot_bytes[i] = active_ring_chunk;
                        bounce_cache->free_fn = &opticpak_dev_host_free_thunk;
                    }
                    ring_ptrs[i] = bounce_cache->ring_slots[i];
                }
                if (!bounce_cache->copy_pool) {
                    bounce_cache->copy_pool = std::make_unique<OpticPakCopyPool>(kOpticPakAsyncCopyThreads);
                }
                active_copy_pool = bounce_cache->copy_pool.get();
            } else {
                for (uint32_t i = 0u; i < active_ring_slots; ++i) {
                    DevError e = dev_host_malloc(&guard.owned_ring_bounce[i], active_ring_chunk);
                    if (e != kDevOk) {
                        (void)dev_last_error();
                        return fail_dev("host_malloc ring", e);
                    }
                    ring_ptrs[i] = guard.owned_ring_bounce[i];
                }
                owned_copy_pool = std::make_unique<OpticPakCopyPool>(kOpticPakAsyncCopyThreads);
                active_copy_pool = owned_copy_pool.get();
            }
        } else {
            const uint32_t bounce_slots = budget.num_weight_slots;
            const size_t need_bytes = static_cast<size_t>(budget.weight_slot_bytes);
            if (bounce_cache != nullptr) {
                used_cached_bounce = true;
                for (uint32_t i = 0; i < bounce_slots; ++i) {
                    if (bounce_cache->slots[i] == nullptr || bounce_cache->slot_bytes[i] < need_bytes) {
                        if (bounce_cache->slots[i] != nullptr && bounce_cache->free_fn != nullptr) {
                            bounce_cache->free_fn(bounce_cache->slots[i]);
                            bounce_cache->slots[i] = nullptr;
                            bounce_cache->slot_bytes[i] = 0u;
                        }
                        DevError e = dev_host_malloc(&bounce_cache->slots[i], need_bytes);
                        if (e != kDevOk) {
                            (void)dev_last_error();
                            return fail_dev("host_malloc cached bounce", e);
                        }
                        bounce_cache->slot_bytes[i] = need_bytes;
                        bounce_cache->free_fn = &opticpak_dev_host_free_thunk;
                    }
                    bounce_ptrs[i] = bounce_cache->slots[i];
                }
            } else {
                for (uint32_t i = 0; i < bounce_slots; ++i) {
                    DevError e = dev_host_malloc(&guard.owned_pinned_bounce[i], need_bytes);
                    if (e != kDevOk) {
                        (void)dev_last_error();
                        return fail_dev("host_malloc bounce", e);
                    }
                    bounce_ptrs[i] = guard.owned_pinned_bounce[i];
                }
            }
        }
    }

    // Wake persistent copy workers for this encode call (0.0% CPU when idle, ~0.5 us wake).
    OpticPakCopyPool::ActiveSession copy_session(active_copy_pool);

    auto stage_ring_chunk_h2d = [&](void* dst_dev, const uint8_t* src_host, size_t nbytes, DevStream target_s) -> DevError {
        if (mmap_pinned) {
            return dev_memcpy_h2d_async(dst_dev, src_host, nbytes, target_s);
        }
        size_t off = 0u;
        while (off < nbytes) {
            const size_t chunk = std::min(active_ring_chunk, nbytes - off);
            const uint32_t r = ring_cursor;
            ring_cursor = (ring_cursor + 1u) % active_ring_slots;
            if (ring_inflight[r]) {
                DevError se = dev_event_sync(guard.ev_ring_done[r]);
                if (se != kDevOk) return se;
            }
            active_copy_pool->parallel_memcpy(ring_ptrs[r], src_host + off, chunk);
            DevError ce = dev_memcpy_h2d_async(
                static_cast<uint8_t*>(dst_dev) + off, ring_ptrs[r], chunk, target_s);
            if (ce != kDevOk) return ce;
            ce = dev_event_record(guard.ev_ring_done[r], target_s);
            if (ce != kDevOk) return ce;
            ring_inflight[r] = true;
            off += chunk;
        }
        return kDevOk;
    };

    // Wave-83: Pack multiple small/medium H2D transfers into full ring chunks to eliminate
    // partial 4 KiB slot flushes & redundant ev_ring_done syncs on stem and projector paths.
    struct RingCopyItem {
        void* dst_dev;
        const uint8_t* src_host;
        size_t nbytes;
    };
    auto stage_ring_packed_h2d = [&](const RingCopyItem* items, size_t count, DevStream target_s) -> DevError {
        if (mmap_pinned) {
            for (size_t i = 0u; i < count; ++i) {
                if (items[i].nbytes == 0u) continue;
                DevError ce = dev_memcpy_h2d_async(items[i].dst_dev, items[i].src_host, items[i].nbytes, target_s);
                if (ce != kDevOk) return ce;
            }
            return kDevOk;
        }
        struct PendingDma {
            void* dst_dev;
            size_t slot_off;
            size_t nbytes;
        };
        PendingDma pending[8];
        size_t pending_cnt = 0u;
        size_t cur_off = 0u;
        uint32_t cur_slot = 0u;
        bool slot_acquired = false;

        auto acquire_slot = [&]() -> DevError {
            if (slot_acquired) return kDevOk;
            cur_slot = ring_cursor;
            ring_cursor = (ring_cursor + 1u) % active_ring_slots;
            if (ring_inflight[cur_slot]) {
                DevError se = dev_event_sync(guard.ev_ring_done[cur_slot]);
                if (se != kDevOk) return se;
            }
            cur_off = 0u;
            pending_cnt = 0u;
            slot_acquired = true;
            return kDevOk;
        };
        auto flush_slot = [&]() -> DevError {
            if (!slot_acquired || pending_cnt == 0u) return kDevOk;
            uint8_t* base = static_cast<uint8_t*>(ring_ptrs[cur_slot]);
            for (size_t p = 0u; p < pending_cnt; ++p) {
                DevError ce = dev_memcpy_h2d_async(
                    pending[p].dst_dev, base + pending[p].slot_off, pending[p].nbytes, target_s);
                if (ce != kDevOk) return ce;
            }
            DevError re = dev_event_record(guard.ev_ring_done[cur_slot], target_s);
            if (re != kDevOk) return re;
            ring_inflight[cur_slot] = true;
            slot_acquired = false;
            cur_off = 0u;
            pending_cnt = 0u;
            return kDevOk;
        };

        for (size_t i = 0u; i < count; ++i) {
            const auto& it = items[i];
            if (it.nbytes == 0u) continue;
            if (it.nbytes > active_ring_chunk) {
                DevError fe = flush_slot();
                if (fe != kDevOk) return fe;
                DevError ce = stage_ring_chunk_h2d(it.dst_dev, it.src_host, it.nbytes, target_s);
                if (ce != kDevOk) return ce;
                continue;
            }
            const size_t aligned_off = (cur_off + 63u) & ~static_cast<size_t>(63u);
            if (slot_acquired && (pending_cnt >= 8u || aligned_off + it.nbytes > active_ring_chunk)) {
                DevError fe = flush_slot();
                if (fe != kDevOk) return fe;
            }
            DevError ae = acquire_slot();
            if (ae != kDevOk) return ae;
            const size_t dst_off = (cur_off + 63u) & ~static_cast<size_t>(63u);
            uint8_t* base = static_cast<uint8_t*>(ring_ptrs[cur_slot]);
            active_copy_pool->parallel_memcpy(base + dst_off, it.src_host, it.nbytes);
            pending[pending_cnt++] = PendingDma{it.dst_dev, dst_off, it.nbytes};
            cur_off = dst_off + it.nbytes;
        }
        return flush_slot();
    };

    bool slot_copy_inflight[2] = {false, false};
    auto h2d_weight_slice = [&](uint32_t slot, void* dst_dev, const uint8_t* src_host, size_t nbytes) -> DevError {
        if (mmap_pinned) {
            return dev_memcpy_h2d_async(dst_dev, src_host, nbytes, copy_s);
        }
        if (use_async_pipe) {
            return stage_ring_chunk_h2d(dst_dev, src_host, nbytes, copy_s);
        }
        // Race-free bounce reuse: ensure prior DMA from bounce_ptrs[slot] completed before CPU memcpy.
        if (slot_copy_inflight[slot]) {
            DevError se = dev_event_sync(guard.ev_copy_done[slot]);
            if (se != kDevOk) return se;
        }
        std::memcpy(bounce_ptrs[slot], src_host, nbytes);
        slot_copy_inflight[slot] = true;
        return dev_memcpy_h2d_async(dst_dev, bounce_ptrs[slot], nbytes, copy_s);
    };

    // 4. Carve Activation Buffer Pointers from `d_act_pool`.
    const auto& lay = budget.act;
    uint16_t* d_x        = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_x);
    uint16_t* d_h_mid    = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_h_mid);
    uint16_t* d_norm     = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_norm);
    uint16_t* d_q        = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_q);
    uint16_t* d_k        = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_k);
    uint16_t* d_v        = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_v);
    float*    d_rope_cos = reinterpret_cast<float*>(d_act_pool + lay.off_rope_cos);
    float*    d_rope_sin = reinterpret_cast<float*>(d_act_pool + lay.off_rope_sin);
    uint32_t* d_coords   = reinterpret_cast<uint32_t*>(d_act_pool + lay.off_coords);
    uint16_t* d_reentry_w = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_reentry_w);
    uint16_t* d_reentry_z = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_reentry_z);
    int8_t*   d_au_x_i8   = lay.enable_au_i8_quant_act
                                ? reinterpret_cast<int8_t*>(d_act_pool + lay.off_au_x_i8)
                                : nullptr;
    float*    d_au_x_sc   = lay.enable_au_i8_quant_act
                                ? reinterpret_cast<float*>(d_act_pool + lay.off_au_x_scale)
                                : nullptr;

    uint8_t* d_slot_ptr[2] = {
        d_weight_pool,
        (budget.num_weight_slots >= 2u) ? (d_weight_pool + budget.weight_slot_bytes) : d_weight_pool
    };

    // 5. Upload Coords, Patches, Optional Re-Entry Weights, and PatchConv + ln_pre Stem.
    std::vector<uint32_t> coords_rc_local;
    std::vector<uint32_t>& coords_rc =
        (bounce_cache != nullptr) ? bounce_cache->coords_rc_scratch : coords_rc_local;
    coords_rc.resize(static_cast<size_t>(N) * 2u);
    for (uint32_t i = 0; i < N; ++i) {
        coords_rc[static_cast<size_t>(i) * 2u + 0u] = prep.coords[i].row;
        coords_rc[static_cast<size_t>(i) * 2u + 1u] = prep.coords[i].col;
    }
    DevError de = dev_memset_async(d_nonfinite_flag, 0, sizeof(uint32_t), compute_s);
    if (de != kDevOk) return fail_dev("memset flag", de);
    const auto& mf = weights.manifest();
    const uint64_t patch_conv_bytes = mf.patch_conv.byte_size;
    const uint64_t ln_pre_off = align_up_256(patch_conv_bytes);

    if (use_async_pipe && !mmap_pinned) {
        // Wave-83: Pack coords, patches, optional reentry weights, and stem into full ring slot(s)
        // (1 event sync instead of 4-7!).
        RingCopyItem stem_items[7];
        size_t n_stem = 0u;
        stem_items[n_stem++] = RingCopyItem{
            d_coords, reinterpret_cast<const uint8_t*>(coords_rc.data()),
            coords_rc.size() * sizeof(uint32_t)};
        stem_items[n_stem++] = RingCopyItem{
            d_q, reinterpret_cast<const uint8_t*>(prep.patches_bf16.data()),
            prep.patches_bf16.size() * sizeof(uint16_t)};
        if (reentry_active) {
            const auto& rw = weights.reentry();
            const size_t down_bytes = rw.down_bf16.size() * sizeof(uint16_t);
            const size_t up_bytes   = rw.up_bf16.size() * sizeof(uint16_t);
            const size_t mu_bytes   = rw.mu_bf16.size() * sizeof(uint16_t);
            uint8_t* dst_r = reinterpret_cast<uint8_t*>(d_reentry_w);
            stem_items[n_stem++] = RingCopyItem{
                dst_r, reinterpret_cast<const uint8_t*>(rw.down_bf16.data()), down_bytes};
            stem_items[n_stem++] = RingCopyItem{
                dst_r + down_bytes, reinterpret_cast<const uint8_t*>(rw.up_bf16.data()), up_bytes};
            stem_items[n_stem++] = RingCopyItem{
                dst_r + down_bytes + up_bytes, reinterpret_cast<const uint8_t*>(rw.mu_bf16.data()), mu_bytes};
        }
        stem_items[n_stem++] = RingCopyItem{
            d_slot_ptr[0], weights.span_ptr(mf.patch_conv), static_cast<size_t>(patch_conv_bytes)};
        stem_items[n_stem++] = RingCopyItem{
            d_slot_ptr[0] + ln_pre_off, weights.span_ptr(mf.ln_pre), static_cast<size_t>(mf.ln_pre.byte_size)};
        de = stage_ring_packed_h2d(stem_items, n_stem, compute_s);
        if (de != kDevOk) return fail_dev("ring packed h2d stem", de);
    } else {
        de = dev_memcpy_h2d_async(d_coords, coords_rc.data(), coords_rc.size() * sizeof(uint32_t), compute_s);
        if (de != kDevOk) return fail_dev("h2d coords", de);
        de = dev_memcpy_h2d_async(d_q, prep.patches_bf16.data(),
                                  prep.patches_bf16.size() * sizeof(uint16_t), compute_s);
        if (de != kDevOk) return fail_dev("h2d patches_bf16", de);

        if (reentry_active) {
            const auto& rw = weights.reentry();
            const size_t down_bytes = rw.down_bf16.size() * sizeof(uint16_t);
            const size_t up_bytes   = rw.up_bf16.size() * sizeof(uint16_t);
            const size_t mu_bytes   = rw.mu_bf16.size() * sizeof(uint16_t);
            uint8_t* dst_r = reinterpret_cast<uint8_t*>(d_reentry_w);
            de = dev_memcpy_h2d_async(dst_r, rw.down_bf16.data(), down_bytes, compute_s);
            if (de != kDevOk) return fail_dev("h2d reentry down", de);
            de = dev_memcpy_h2d_async(dst_r + down_bytes, rw.up_bf16.data(), up_bytes, compute_s);
            if (de != kDevOk) return fail_dev("h2d reentry up", de);
            de = dev_memcpy_h2d_async(dst_r + down_bytes + up_bytes, rw.mu_bf16.data(), mu_bytes, compute_s);
            if (de != kDevOk) return fail_dev("h2d reentry mu", de);
        }

        // Stem: patch_conv [2048, 588] + ln_pre [2048] staged into slot 0.
        de = dev_memcpy_h2d_async(d_slot_ptr[0], weights.span_ptr(mf.patch_conv),
                                  static_cast<size_t>(patch_conv_bytes), compute_s);
        if (de != kDevOk) return fail_dev("h2d patch_conv", de);
        de = dev_memcpy_h2d_async(d_slot_ptr[0] + ln_pre_off, weights.span_ptr(mf.ln_pre),
                                  static_cast<size_t>(mf.ln_pre.byte_size), compute_s);
        if (de != kDevOk) return fail_dev("h2d ln_pre", de);
    }

    // Wave-83: Slot 1 is untouched by stem compute; mark it ready BEFORE stem kernels so
    // copy_s can stream Layer 0 into slot 1 simultaneously with patch_conv + ln_pre!
    const bool overlap_stem_with_l0 = use_async_pipe && (budget.num_weight_slots >= 2u);
    if (overlap_stem_with_l0) {
        de = dev_event_record(guard.ev_compute_done[1], compute_s);
        if (de != kDevOk) return fail_dev("record slot1 early init", de);
    }

    // Build Mistral-native Pixtral 2D axial RoPE table on GPU.
    opticpak_build_rope_table_kernel<<<N, 64, 0, compute_s>>>(
        d_coords, N, kVitHeadDim / 2u, 1.0f / static_cast<float>(kVitHeadDim),
        std::log(kVitDefaultRopeTheta), d_rope_cos, d_rope_sin);

    // Helper dispatching BF16 GEMM either through direct gfx1100 WMMA (W90 turbo, zero JIT!)
    // or through hipBLAS/cuBLAS fallback.
    auto gemm_bf16_dispatch = [&](
        int gm, int gn, int gk,
        const void* W_row_NK, const void* X_row_MK, void* Y_row_MN,
        float alpha = 1.0f, float beta = 0.0f) -> BlasStatus {
#if OPTICPAK_HAS_GFX1100_BF16_WMMA
        if (exec_flags.use_w90_turbo && gm > 0 && gn > 0 && gk > 0) {
            const uintptr_t aligned_mask =
                (reinterpret_cast<uintptr_t>(W_row_NK) |
                 reinterpret_cast<uintptr_t>(X_row_MK) |
                 reinterpret_cast<uintptr_t>(Y_row_MN)) & 15u;
            const dim3 grid(static_cast<uint32_t>((gn + 127) / 128),
                            static_cast<uint32_t>((gm + 63) / 64));
            const uint16_t* wp = static_cast<const uint16_t*>(W_row_NK);
            const uint16_t* xp = static_cast<const uint16_t*>(X_row_MK);
            uint16_t* yp = static_cast<uint16_t*>(Y_row_MN);
            const bool exact_b0 = (alpha == 1.0f && beta == 0.0f);
            const bool exact_b1 = (alpha == 1.0f && beta == 1.0f);
            if ((gk & 31) == 0 && aligned_mask == 0u) {
                if (exact_b0) {
                    opticpak_bf16_gemm_wmma_kernel<true, 0><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                } else if (exact_b1) {
                    opticpak_bf16_gemm_wmma_kernel<true, 1><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                } else {
                    opticpak_bf16_gemm_wmma_kernel<true, 2><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                }
            } else {
                if (exact_b0) {
                    opticpak_bf16_gemm_wmma_kernel<false, 0><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                } else if (exact_b1) {
                    opticpak_bf16_gemm_wmma_kernel<false, 1><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                } else {
                    opticpak_bf16_gemm_wmma_kernel<false, 2><<<grid, 256, 0, compute_s>>>(
                        wp, xp, yp, gm, gn, gk, alpha, beta);
                }
            }
            return (dev_peek_last_error() == kDevOk) ? kBlasOk : kBlasExecFail;
        }
#endif
        return blas_gemm_bf16_rowmajor(blas, gm, gn, gk, W_row_NK, X_row_MK, Y_row_MN, alpha, beta);
    };

    {
        BlasStatus bs = gemm_bf16_dispatch(
            static_cast<int>(N), static_cast<int>(kHiddenDim), static_cast<int>(kPatchConvInFeatures),
            d_slot_ptr[0], d_q, d_norm, 1.0f, 0.0f);
        if (bs != kBlasOk) return fail_blas("patch_conv GEMM", bs);
    }
    if (use_wmma_fast_kernels) {
        opticpak_rmsnorm_bf16_vec4_kernel<<<N, 256, 0, compute_s>>>(
            d_norm, reinterpret_cast<const uint16_t*>(d_slot_ptr[0] + ln_pre_off),
            d_x, N, kHiddenDim, kVitDefaultRmsEps);
    } else {
        opticpak_rmsnorm_bf16_kernel<<<N, 256, 0, compute_s>>>(
            d_norm, reinterpret_cast<const uint16_t*>(d_slot_ptr[0] + ln_pre_off),
            d_x, N, kHiddenDim, kVitDefaultRmsEps);
    }
    de = dev_event_record(guard.ev_compute_done[0], compute_s);
    if (de != kDevOk) return fail_dev("record stem done", de);
    if (budget.num_weight_slots >= 2u && !overlap_stem_with_l0) {
        de = dev_event_record(guard.ev_compute_done[1], compute_s);
        if (de != kDevOk) return fail_dev("record slot1 init", de);
    }

    // 6. Helper to Execute Attention Sub-Block and FFN Sub-Block on `compute_s`.
    const uint32_t H = kHiddenDim;
    const uint32_t I = kVitIntermediateDim;
    const uint32_t ffn_tile = lay.ffn_tile_rows;
    const size_t x_total_elems = static_cast<size_t>(N) * H;
    const uint32_t resid_blocks = static_cast<uint32_t>((x_total_elems + 255u) / 256u);
    const dim3 rope_grid(N, kVitNumHeads);
    const dim3 attn_grid((N + 3u) / 4u, kVitNumHeads);
#if OPTICPAK_HAS_GFX1100_BF16_WMMA
    const dim3 attn_wmma_grid((N + 63u) / 64u, kVitNumHeads);
#endif

    // Wave-97 (Invention AU): Auto-dispatch per-matrix between BF16 WMMA/BLAS and
    // Group-128 INT8 (Mode A: fused dequant+BF16 WMMA; Mode B: native gfx1100 iu8 WMMA).
    auto au_quant_act = [&](int gm, int gk, const uint16_t* X_bf16) -> bool {
        if (!use_au_native_wmma) return true;
        const int rc = au_launch_quant_bf16_to_i8_g128(
            X_bf16, d_au_x_i8, d_au_x_sc, gm, gk, compute_s);
        if (rc != 0) {
            err = "opticpak AU dynamic activation quant error rc=" + std::to_string(rc);
            return false;
        }
        return true;
    };

    auto gemm_matrix_au = [&](
        const uint8_t* chunk_base,
        const AuMatrixLayout* mat_meta,  // nullptr -> BF16 v1 path
        bool x_already_quantized,
        int gm, int gn, int gk,
        const uint16_t* X_bf16, uint16_t* Y_bf16,
        float alpha = 1.0f, float beta = 0.0f) -> bool {
        if (mat_meta == nullptr || !mat_meta->is_quant_int8) {
            const uint64_t rel_w = mat_meta ? mat_meta->weight_rel_off : 0ULL;
            BlasStatus bs = gemm_bf16_dispatch(
                gm, gn, gk, chunk_base + rel_w, X_bf16, Y_bf16, alpha, beta);
            if (bs != kBlasOk) return fail_blas("au bf16 matrix", bs);
            return true;
        }
        const int8_t* W_i8 = reinterpret_cast<const int8_t*>(chunk_base + mat_meta->weight_rel_off);
        const uint16_t* S_f16 = reinterpret_cast<const uint16_t*>(chunk_base + mat_meta->scales_rel_off);
        if (use_au_native_wmma) {
            if (!x_already_quantized && !au_quant_act(gm, gk, X_bf16)) return false;
            const int rc = au_launch_g128_i8_iu8_wmma_gemm(
                W_i8, S_f16, d_au_x_i8, d_au_x_sc, Y_bf16, gm, gn, gk, alpha, beta, compute_s);
            if (rc != 0) {
                err = "opticpak AU Mode-B iu8 WMMA GEMM error rc=" + std::to_string(rc);
                return false;
            }
            return true;
        }
        const int rc = au_launch_g128_i8_bf16_wmma_gemm(
            W_i8, S_f16, X_bf16, Y_bf16, gm, gn, gk, alpha, beta, compute_s);
        if (rc != 0) {
            err = "opticpak AU Mode-A g128 BF16 WMMA GEMM error rc=" + std::to_string(rc);
            return false;
        }
        return true;
    };

    auto run_attn_subblock = [&](uint32_t layer_idx, const uint8_t* w_attn_base) -> bool {
        const AuLayerLayout* au_ll = is_au_int8 ? &mf.au_quant.layers[layer_idx] : nullptr;
        const uint16_t* w_norm = reinterpret_cast<const uint16_t*>(
            w_attn_base + (au_ll ? au_ll->attn_norm_rel_off : kLayerOffAttnNorm));
        const uint8_t* p_wk = w_attn_base + (au_ll ? au_ll->matrix(AuMatrixId::Wk).weight_rel_off : kLayerOffWk);
        const uint8_t* p_wo = w_attn_base + (au_ll ? au_ll->matrix(AuMatrixId::Wo).weight_rel_off : kLayerOffWo);
        const uint8_t* p_wq = w_attn_base + (au_ll ? au_ll->matrix(AuMatrixId::Wq).weight_rel_off : kLayerOffWq);
        const uint8_t* p_wv = w_attn_base + (au_ll ? au_ll->matrix(AuMatrixId::Wv).weight_rel_off : kLayerOffWv);

        if (use_wmma_fast_kernels) {
            opticpak_rmsnorm_bf16_vec4_kernel<<<N, 256, 0, compute_s>>>(d_x, w_norm, d_norm, N, H, kVitDefaultRmsEps);
        } else {
            opticpak_rmsnorm_bf16_kernel<<<N, 256, 0, compute_s>>>(d_x, w_norm, d_norm, N, H, kVitDefaultRmsEps);
        }
        if (au_ll) {
            const bool any_qkv_i8 = au_ll->matrix(AuMatrixId::Wq).is_quant_int8 ||
                                    au_ll->matrix(AuMatrixId::Wk).is_quant_int8 ||
                                    au_ll->matrix(AuMatrixId::Wv).is_quant_int8;
            if (any_qkv_i8 && use_au_native_wmma && !au_quant_act(static_cast<int>(N), static_cast<int>(H), d_norm)) {
                return false;
            }
            if (!gemm_matrix_au(w_attn_base, &au_ll->matrix(AuMatrixId::Wq), true,
                                static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), d_norm, d_q)) return false;
            if (!gemm_matrix_au(w_attn_base, &au_ll->matrix(AuMatrixId::Wk), true,
                                static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), d_norm, d_k)) return false;
            if (!gemm_matrix_au(w_attn_base, &au_ll->matrix(AuMatrixId::Wv), true,
                                static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), d_norm, d_v)) return false;
        } else {
            BlasStatus bs;
            bs = gemm_bf16_dispatch(static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), p_wq, d_norm, d_q);
            if (bs != kBlasOk) return fail_blas("attn wq", bs);
            bs = gemm_bf16_dispatch(static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), p_wk, d_norm, d_k);
            if (bs != kBlasOk) return fail_blas("attn wk", bs);
            bs = gemm_bf16_dispatch(static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), p_wv, d_norm, d_v);
            if (bs != kBlasOk) return fail_blas("attn wv", bs);
        }

        opticpak_2d_rope_qk_bf16_kernel<<<rope_grid, 64, 0, compute_s>>>(
            d_q, d_k, d_rope_cos, d_rope_sin, N, kVitNumHeads, kVitHeadDim);

        // Reuse d_norm as attn_out (QKV GEMMs already finished reading d_norm).
#if OPTICPAK_HAS_GFX1100_BF16_WMMA
        if (exec_flags.use_w90_turbo) {
            opticpak_flash_attn_bidir_wmma_v2_bf16_kernel<<<attn_wmma_grid, 128, 0, compute_s>>>(
                d_q, d_k, d_v, d_norm, N, kVitNumHeads);
        } else if (exec_flags.use_wmma_attn) {
            opticpak_flash_attn_bidir_wmma_bf16_kernel<<<attn_wmma_grid, 128, 0, compute_s>>>(
                d_q, d_k, d_v, d_norm, N, kVitNumHeads);
        } else {
            opticpak_flash_attn_bidir_bf16_kernel<<<attn_grid, 128, 0, compute_s>>>(
                d_q, d_k, d_v, d_norm, N, kVitNumHeads);
        }
#else
        opticpak_flash_attn_bidir_bf16_kernel<<<attn_grid, 128, 0, compute_s>>>(
            d_q, d_k, d_v, d_norm, N, kVitNumHeads);
#endif

        if (au_ll) {
            if (use_wmma_fast_kernels || au_ll->matrix(AuMatrixId::Wo).is_quant_int8) {
                if (!gemm_matrix_au(w_attn_base, &au_ll->matrix(AuMatrixId::Wo), false,
                                    static_cast<int>(N), static_cast<int>(H), static_cast<int>(H),
                                    d_norm, d_x, 1.0f, 1.0f)) return false;
            } else {
                if (!gemm_matrix_au(w_attn_base, &au_ll->matrix(AuMatrixId::Wo), false,
                                    static_cast<int>(N), static_cast<int>(H), static_cast<int>(H),
                                    d_norm, d_q, 1.0f, 0.0f)) return false;
                opticpak_residual_add_bf16_kernel<<<resid_blocks, 256, 0, compute_s>>>(d_x, d_q, x_total_elems);
            }
        } else if (use_wmma_fast_kernels) {
            // Wave-81: Fuse residual add directly into wo GEMM (beta=1.0f -> d_x += attn_out @ wo^T),
            // eliminating 30 residual_add launches and 30 * 3 * N * H * 2 B HBM traffic!
            BlasStatus bs = gemm_bf16_dispatch(static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), p_wo, d_norm, d_x, 1.0f, 1.0f);
            if (bs != kBlasOk) return fail_blas("attn wo fused", bs);
        } else {
            // Reuse d_q as wo output buffer, then residual-add into d_x.
            BlasStatus bs = gemm_bf16_dispatch(static_cast<int>(N), static_cast<int>(H), static_cast<int>(H), p_wo, d_norm, d_q);
            if (bs != kBlasOk) return fail_blas("attn wo", bs);
            opticpak_residual_add_bf16_kernel<<<resid_blocks, 256, 0, compute_s>>>(d_x, d_q, x_total_elems);
        }
        return true;
    };

    auto run_ffn_subblock = [&](uint32_t layer_idx, const uint8_t* w_ffn_base) -> bool {
        const AuLayerLayout* au_ll = is_au_int8 ? &mf.au_quant.layers[layer_idx] : nullptr;
        // Offsets relative to start of FFN chunk.
        const uint16_t* w_w1 = reinterpret_cast<const uint16_t*>(
            w_ffn_base + (au_ll ? au_ll->matrix(AuMatrixId::W1).weight_rel_off : (kLayerOffW1 - kLayerOffW1)));
        const uint16_t* w_w2 = reinterpret_cast<const uint16_t*>(
            w_ffn_base + (au_ll ? au_ll->matrix(AuMatrixId::W2).weight_rel_off : (kLayerOffW2 - kLayerOffW1)));
        const uint16_t* w_w3 = reinterpret_cast<const uint16_t*>(
            w_ffn_base + (au_ll ? au_ll->matrix(AuMatrixId::W3).weight_rel_off : (kLayerOffW3 - kLayerOffW1)));
        const uint16_t* w_norm = reinterpret_cast<const uint16_t*>(
            w_ffn_base + (au_ll ? au_ll->ffn_norm_rel_off : (kLayerOffFfnNorm - kLayerOffW1)));
        const bool w1_i8 = au_ll && au_ll->matrix(AuMatrixId::W1).is_quant_int8;
        const bool w3_i8 = au_ll && au_ll->matrix(AuMatrixId::W3).is_quant_int8;
        const bool w2_i8 = au_ll && au_ll->matrix(AuMatrixId::W2).is_quant_int8;

        if (use_wmma_fast_kernels) {
            opticpak_rmsnorm_bf16_vec4_kernel<<<N, 256, 0, compute_s>>>(d_x, w_norm, d_norm, N, H, kVitDefaultRmsEps);
        } else {
            opticpak_rmsnorm_bf16_kernel<<<N, 256, 0, compute_s>>>(d_x, w_norm, d_norm, N, H, kVitDefaultRmsEps);
        }

        // Alias gate & up tiles inside QKV region (Q/K/V are dead during FFN).
        const uint64_t single_tile_bytes = align_up_256(static_cast<uint64_t>(ffn_tile) * I * sizeof(uint16_t));
        uint16_t* d_gate = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_q);
        uint16_t* d_up   = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_q + single_tile_bytes);

        for (uint32_t t0_row = 0u; t0_row < N; t0_row += ffn_tile) {
            const uint32_t m_cur = std::min(ffn_tile, N - t0_row);
            const uint16_t* x_in_tile = d_norm + static_cast<size_t>(t0_row) * H;
            uint16_t* x_res_tile = d_x + static_cast<size_t>(t0_row) * H;

            BlasStatus bs;
            bool fused_w1w3 = false;
#if OPTICPAK_HAS_GFX1100_BF16_WMMA
            if (!w1_i8 && !w3_i8 && exec_flags.use_w90_turbo && (H & 31u) == 0u &&
                ((reinterpret_cast<uintptr_t>(w_w1) | reinterpret_cast<uintptr_t>(w_w3) |
                  reinterpret_cast<uintptr_t>(x_in_tile) | reinterpret_cast<uintptr_t>(d_gate)) & 15u) == 0u) {
                const dim3 fgrid(static_cast<uint32_t>((I + 63u) / 64u),
                                 static_cast<uint32_t>((m_cur + 63u) / 64u));
                opticpak_bf16_w1w3_swiglu_wmma_kernel<<<fgrid, 256, 0, compute_s>>>(
                    w_w1, w_w3, x_in_tile, d_gate,
                    static_cast<int>(m_cur), static_cast<int>(I), static_cast<int>(H));
                fused_w1w3 = true;
            }
#endif
            if (!fused_w1w3) {
                if (au_ll) {
                    if ((w1_i8 || w3_i8) && use_au_native_wmma &&
                        !au_quant_act(static_cast<int>(m_cur), static_cast<int>(H), x_in_tile)) {
                        return false;
                    }
                    if (!gemm_matrix_au(w_ffn_base, &au_ll->matrix(AuMatrixId::W1), true,
                                        static_cast<int>(m_cur), static_cast<int>(I), static_cast<int>(H),
                                        x_in_tile, d_gate)) return false;
                    if (!gemm_matrix_au(w_ffn_base, &au_ll->matrix(AuMatrixId::W3), true,
                                        static_cast<int>(m_cur), static_cast<int>(I), static_cast<int>(H),
                                        x_in_tile, d_up)) return false;
                } else {
                    bs = gemm_bf16_dispatch(static_cast<int>(m_cur), static_cast<int>(I), static_cast<int>(H), w_w1, x_in_tile, d_gate);
                    if (bs != kBlasOk) return fail_blas("ffn w1", bs);
                    bs = gemm_bf16_dispatch(static_cast<int>(m_cur), static_cast<int>(I), static_cast<int>(H), w_w3, x_in_tile, d_up);
                    if (bs != kBlasOk) return fail_blas("ffn w3", bs);
                }

                const size_t tile_elems = static_cast<size_t>(m_cur) * I;
                if (use_wmma_fast_kernels || is_au_int8) {
                    const size_t vec_work = (tile_elems >> 2) + (tile_elems & 3u);
                    const uint32_t sw_blocks = static_cast<uint32_t>((vec_work + 255u) / 256u);
                    opticpak_swiglu_bf16_vec4_kernel<<<sw_blocks, 256, 0, compute_s>>>(d_gate, d_up, tile_elems);
                } else {
                    const uint32_t sw_blocks = static_cast<uint32_t>((tile_elems + 255u) / 256u);
                    opticpak_swiglu_bf16_kernel<<<sw_blocks, 256, 0, compute_s>>>(d_gate, d_up, tile_elems);
                }
            }

            // Accumulate directly onto d_x (beta = 1.0f) -> zero extra buffer & saves residual add!
            if (w2_i8) {
                if (!gemm_matrix_au(w_ffn_base, &au_ll->matrix(AuMatrixId::W2), false,
                                    static_cast<int>(m_cur), static_cast<int>(H), static_cast<int>(I),
                                    d_gate, x_res_tile, 1.0f, 1.0f)) return false;
            } else {
                bs = gemm_bf16_dispatch(static_cast<int>(m_cur), static_cast<int>(H), static_cast<int>(I), w_w2, d_gate, x_res_tile, 1.0f, 1.0f);
                if (bs != kBlasOk) return fail_blas("ffn w2", bs);
            }
        }
        return true;
    };

    // 7. Execute Layer Sequence Helper (Overlapped Full-Layer or Sub-Layer Ping-Pong).
    // Wave-83: Supports non-zero `start_slot` (overlaps Layer 0 into slot 1 with stem compute!)
    // and optional early Layer-0 Attn-first split (starts L0 Attn after 32 MiB instead of 104 MiB).
    auto run_layer_range = [&](uint32_t start_layer, uint32_t end_layer, bool capture_mid_at_target,
                               uint32_t start_slot, bool split_layer0, uint32_t& out_next_slot) -> bool {
        out_next_slot = start_slot;
        if (start_layer >= end_layer) return true;
        const uint32_t count = end_layer - start_layer;

        if (budget.mode == StreamStagingMode::SubLayerPingPong) {
            // 2-chunk ping-pong per layer: chunk 2*i = Attn (32 MiB), chunk 2*i+1 = FFN (72 MiB).
            const uint32_t total_chunks = count * 2u;
            auto queue_chunk = [&](uint32_t c_idx) -> DevError {
                const uint32_t slot = (start_slot + c_idx) & 1u;
                const uint32_t layer = start_layer + (c_idx >> 1);
                const bool is_ffn = (c_idx & 1u) != 0u;
                const uint8_t* src = is_ffn ? weights.layer_ffn_ptr(layer) : weights.layer_attn_ptr(layer);
                const size_t nbytes = static_cast<size_t>(
                    is_ffn ? weights.layer_ffn_bytes(layer) : weights.layer_attn_bytes(layer));
                DevError e = dev_stream_wait_event(copy_s, guard.ev_compute_done[slot]);
                if (e != kDevOk) return e;
                e = h2d_weight_slice(slot, d_slot_ptr[slot], src, nbytes);
                if (e != kDevOk) return e;
                return dev_event_record(guard.ev_copy_done[slot], copy_s);
            };

            DevError e = queue_chunk(0u);
            if (e != kDevOk) return fail_dev("queue sub-chunk 0", e);
            for (uint32_t c_idx = 0u; c_idx < total_chunks; ++c_idx) {
                const uint32_t slot = (start_slot + c_idx) & 1u;
                const uint32_t layer = start_layer + (c_idx >> 1);
                const bool is_ffn = (c_idx & 1u) != 0u;
                if (!use_async_pipe && c_idx + 1u < total_chunks) {
                    e = queue_chunk(c_idx + 1u);
                    if (e != kDevOk) return fail_dev("prefetch sub-chunk", e);
                }
                if (capture_mid_at_target && !is_ffn && layer == kReentryTargetLayer) {
                    e = dev_memcpy_d2d_async(d_h_mid, d_x, x_total_elems * sizeof(uint16_t), compute_s);
                    if (e != kDevOk) return fail_dev("capture h_mid", e);
                }
                e = dev_stream_wait_event(compute_s, guard.ev_copy_done[slot]);
                if (e != kDevOk) return fail_dev("wait sub-chunk copy", e);
                if (!is_ffn) {
                    if (!run_attn_subblock(layer, d_slot_ptr[slot])) return false;
                } else {
                    if (!run_ffn_subblock(layer, d_slot_ptr[slot])) return false;
                }
                e = dev_event_record(guard.ev_compute_done[slot], compute_s);
                if (e != kDevOk) return fail_dev("record sub-chunk compute", e);
                if (use_async_pipe && c_idx + 1u < total_chunks) {
                    e = queue_chunk(c_idx + 1u);
                    if (e != kDevOk) return fail_dev("prefetch sub-chunk", e);
                }
            }
            out_next_slot = (start_slot + total_chunks) & 1u;
            return true;
        }

        // FullLayerPingPong (2 slots x 104.01 MiB) or SingleSlotSync (1 slot x 104.01 MiB).
        const uint32_t nslots = budget.num_weight_slots;
        auto queue_layer = [&](uint32_t step) -> DevError {
            const uint32_t slot = (start_slot + step) % nslots;
            const uint32_t layer = start_layer + step;
            DevError e = dev_stream_wait_event(copy_s, guard.ev_compute_done[slot]);
            if (e != kDevOk) return e;
            e = h2d_weight_slice(slot, d_slot_ptr[slot], weights.layer_ptr(layer),
                                 static_cast<size_t>(weights.layer_bytes(layer)));
            if (e != kDevOk) return e;
            return dev_event_record(guard.ev_copy_done[slot], copy_s);
        };

        DevError e = kDevOk;
        if (split_layer0 && use_async_pipe && nslots >= 2u && guard.ev_l0_ffn_done != nullptr) {
            // Wave-83: Split Layer 0 into Attn -> launch L0 Attn immediately
            // while copy_s streams L0 FFN, cutting cold pipeline stall!
            const uint32_t slot0 = start_slot % nslots;
            e = dev_stream_wait_event(copy_s, guard.ev_compute_done[slot0]);
            if (e != kDevOk) return fail_dev("wait slot for L0 attn", e);
            e = h2d_weight_slice(slot0, d_slot_ptr[slot0], weights.layer_attn_ptr(start_layer),
                                 static_cast<size_t>(weights.layer_attn_bytes(start_layer)));
            if (e != kDevOk) return fail_dev("queue L0 attn", e);
            e = dev_event_record(guard.ev_copy_done[slot0], copy_s);
            if (e != kDevOk) return fail_dev("record L0 attn copy", e);
        } else {
            e = queue_layer(0u);
            if (e != kDevOk) return fail_dev("queue layer 0", e);
        }

        for (uint32_t step = 0u; step < count; ++step) {
            const uint32_t slot = (start_slot + step) % nslots;
            const uint32_t layer = start_layer + step;
            const uint64_t l_ffn_off = is_au_int8 ? mf.au_quant.layers[layer].ffn_chunk_offset : kLayerOffW1;
            const bool did_split0 = (step == 0u && split_layer0 && use_async_pipe &&
                                     nslots >= 2u && guard.ev_l0_ffn_done != nullptr);
            if (!use_async_pipe && nslots >= 2u && step + 1u < count) {
                e = queue_layer(step + 1u);
                if (e != kDevOk) return fail_dev("prefetch next layer", e);
            }
            if (capture_mid_at_target && layer == kReentryTargetLayer) {
                e = dev_memcpy_d2d_async(d_h_mid, d_x, x_total_elems * sizeof(uint16_t), compute_s);
                if (e != kDevOk) return fail_dev("capture h_mid", e);
            }
            e = dev_stream_wait_event(compute_s, guard.ev_copy_done[slot]);
            if (e != kDevOk) return fail_dev("wait layer copy", e);
            if (!run_attn_subblock(layer, d_slot_ptr[slot])) return false;
            if (did_split0) {
                // Stream L0 FFN right after L0 Attn compute is queued on compute_s.
                e = h2d_weight_slice(slot, d_slot_ptr[slot] + l_ffn_off,
                                     weights.layer_ffn_ptr(layer),
                                     static_cast<size_t>(weights.layer_ffn_bytes(layer)));
                if (e != kDevOk) return fail_dev("queue L0 ffn", e);
                e = dev_event_record(guard.ev_l0_ffn_done, copy_s);
                if (e != kDevOk) return fail_dev("record L0 ffn copy", e);
                e = dev_stream_wait_event(compute_s, guard.ev_l0_ffn_done);
                if (e != kDevOk) return fail_dev("wait L0 ffn copy", e);
            }
            if (!run_ffn_subblock(layer, d_slot_ptr[slot] + l_ffn_off)) return false;
            e = dev_event_record(guard.ev_compute_done[slot], compute_s);
            if (e != kDevOk) return fail_dev("record layer compute", e);
            if (step + 1u < count && (use_async_pipe || nslots == 1u)) {
                e = queue_layer(step + 1u);
                if (e != kDevOk) return fail_dev("queue next layer", e);
            }
        }
        out_next_slot = (start_slot + count) % nslots;
        return true;
    };

    // Pass 1: Layers 0..29 (capturing h_mid at input of Layer 22 if reentry_active).
    const uint32_t pass1_start_slot = overlap_stem_with_l0 ? 1u : 0u;
    uint32_t next_free_slot = 0u;
    if (!run_layer_range(0u, kNumVitLayers, reentry_active,
                         pass1_start_slot, overlap_stem_with_l0, next_free_slot)) {
        return false;
    }

    // Optional C-2b Anchored Re-Entry (Layer 30 -> 22) + Pass 2: Layers 22..29.
    if (reentry_active) {
        const auto& rw = weights.reentry();
        const uint16_t* d_r_down = d_reentry_w;
        const uint16_t* d_r_up   = d_r_down + rw.down_bf16.size();
        const uint16_t* d_r_mu   = d_r_up + rw.up_bf16.size();

        // x_norm = RMSNorm(h_final - mu, 1e-12) -> d_norm
        opticpak_anchored_reentry_rms_sub_bf16_kernel<<<N, 256, 0, compute_s>>>(
            d_x, d_r_mu, d_norm, N, H, kReentryRmsEps);
        // z = x_norm @ W_down^T -> d_reentry_z [N, 64]
        BlasStatus bs = gemm_bf16_dispatch(
            static_cast<int>(N), static_cast<int>(kRank), static_cast<int>(H),
            d_r_down, d_norm, d_reentry_z, 1.0f, 0.0f);
        if (bs != kBlasOk) return fail_blas("reentry down", bs);
        // d_x = h_mid + alpha * (z @ W_up^T)
        de = dev_memcpy_d2d_async(d_x, d_h_mid, x_total_elems * sizeof(uint16_t), compute_s);
        if (de != kDevOk) return fail_dev("copy h_mid -> d_x", de);
        bs = gemm_bf16_dispatch(
            static_cast<int>(N), static_cast<int>(H), static_cast<int>(kRank),
            d_r_up, d_reentry_z, d_x, cfg.reentry_alpha, 1.0f);
        if (bs != kBlasOk) return fail_blas("reentry up", bs);

        // Pass 2: re-run Layers 22..29!
        if (!run_layer_range(kReentryTargetLayer, kNumVitLayers, false,
                             next_free_slot, false, next_free_slot)) {
            return false;
        }
    }

    // 8. Projector Pipeline (Exact vision_mmproj.py order!):
    //    (a) pre_mm_projector_norm on RAW patches (d_x -> d_norm)
    //    (b) PatchMerger channel-major F.unfold + merging_layer -> d_x[0..M, 2048]
    //    (c) VisionLanguageAdapter: w_in -> GELU(tanh) -> w_out -> FP16 checked
    // Stage projector weights (62.004 MiB BF16 verbatim).
    // Wave-97 (Invention AU): For AU-G128 (slot=52.82 MiB, pool=105.64 MiB or sublayer 73.13 MiB),
    // wait BOTH slots when spanning d_weight_pool, and split bounce/SingleSlotSync into two halves
    // (patch_merger+pre_norm = 32.004 MiB, adapter w_in+w_out = 30.000 MiB) so zero overflow occurs!
    const uint64_t off_pm_w     = 0ULL;
    const uint64_t off_pre_norm = align_up_256(mf.patch_merger.byte_size);
    const uint64_t pm_part_bytes = align_up_256(off_pre_norm + mf.pre_mm_projector_norm.byte_size);  // 32.004 MiB
    const uint64_t proj_packed_bytes =
        align_up_256(pm_part_bytes + mf.adapter_w_in.byte_size) + mf.adapter_w_out.byte_size;        // 62.004 MiB
    const bool proj_fits_slot = (proj_packed_bytes <= budget.weight_slot_bytes);
    const bool proj_split_single = (proj_packed_bytes > budget.weight_pool_bytes);
    const uint32_t proj_slot    = (!proj_fits_slot) ? 0u : ((budget.num_weight_slots >= 2u) ? next_free_slot : 0u);
    uint8_t* const d_proj_base  = proj_fits_slot ? d_slot_ptr[proj_slot] : d_weight_pool;
    const uint64_t off_w_in     = proj_split_single ? 0ULL : pm_part_bytes;
    const uint64_t off_w_out    = align_up_256(off_w_in + mf.adapter_w_in.byte_size);
    const uint64_t ad_part_bytes = off_w_out + mf.adapter_w_out.byte_size - off_w_in;               // 30.000 MiB

    uint16_t* d_out_fp16     = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_q);
    uint16_t* d_adapter_hid  = reinterpret_cast<uint16_t*>(d_act_pool + lay.off_q + lay.out_fp16_bytes);
    uint16_t* d_unfolded_tmp = reinterpret_cast<uint16_t*>(
        d_act_pool + lay.off_q + lay.out_fp16_bytes + lay.adapter_hid_bytes);

    auto run_merger_part = [&]() -> bool {
        // (a) pre_mm_projector_norm on raw patches: d_x [N, 2048] -> d_norm [N, 2048]
        if (use_wmma_fast_kernels) {
            opticpak_rmsnorm_bf16_vec4_kernel<<<N, 256, 0, compute_s>>>(
                d_x, reinterpret_cast<const uint16_t*>(d_proj_base + off_pre_norm),
                d_norm, N, H, kVitDefaultRmsEps);
        } else {
            opticpak_rmsnorm_bf16_kernel<<<N, 256, 0, compute_s>>>(
                d_x, reinterpret_cast<const uint16_t*>(d_proj_base + off_pre_norm),
                d_norm, N, H, kVitDefaultRmsEps);
        }
        // (b) Tiled channel-major PatchMerger -> d_x [M, 2048]
        for (uint32_t m_start = 0u; m_start < M; m_start += lay.merger_tile_rows) {
            const uint32_t m_cur = std::min(lay.merger_tile_rows, M - m_start);
            opticpak_patch_merger_unfold_bf16_kernel<<<m_cur, 256, 0, compute_s>>>(
                d_norm, d_unfolded_tmp, prep.plan.grid_w, prep.plan.merged_w, m_start, m_cur, H);
            BlasStatus bs = gemm_bf16_dispatch(
                static_cast<int>(m_cur), static_cast<int>(H), static_cast<int>(kVitMergedInputDim),
                d_proj_base + off_pm_w, d_unfolded_tmp, d_x + static_cast<size_t>(m_start) * H, 1.0f, 0.0f);
            if (bs != kBlasOk) return fail_blas("patch_merger GEMM", bs);
        }
        return true;
    };

    de = dev_stream_wait_event(copy_s, guard.ev_compute_done[proj_slot]);
    if (de != kDevOk) return fail_dev("wait proj_slot for projector", de);
    if (!proj_fits_slot && budget.num_weight_slots >= 2u) {
        de = dev_stream_wait_event(copy_s, guard.ev_compute_done[1]);
        if (de != kDevOk) return fail_dev("wait proj_slot1 for spanning projector", de);
    }

    if (proj_split_single) {
        // Emergency SingleSlotSync with AU-G128 (52.82 MiB slot < 62.00 MiB projector):
        // Part 1: patch_merger + pre_mm_projector_norm (32.00 MiB) -> compute -> Part 2: adapter (30.00 MiB).
        if (mmap_pinned) {
            de = dev_memcpy_h2d_async(d_proj_base + off_pm_w, weights.span_ptr(mf.patch_merger),
                                      static_cast<size_t>(mf.patch_merger.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d patch_merger split", de);
            de = dev_memcpy_h2d_async(d_proj_base + off_pre_norm, weights.span_ptr(mf.pre_mm_projector_norm),
                                      static_cast<size_t>(mf.pre_mm_projector_norm.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d pre_norm split", de);
        } else if (use_async_pipe) {
            const RingCopyItem pm_items[2] = {
                {d_proj_base + off_pm_w, weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size)},
                {d_proj_base + off_pre_norm, weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size)},
            };
            de = stage_ring_packed_h2d(pm_items, 2u, copy_s);
            if (de != kDevOk) return fail_dev("ring h2d pm split", de);
        } else {
            if (slot_copy_inflight[0]) {
                de = dev_event_sync(guard.ev_copy_done[0]);
                if (de != kDevOk) return fail_dev("sync bounce0 pm split", de);
            }
            uint8_t* b0 = static_cast<uint8_t*>(bounce_ptrs[0]);
            std::memcpy(b0 + off_pm_w, weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size));
            std::memcpy(b0 + off_pre_norm, weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size));
            slot_copy_inflight[0] = true;
            de = dev_memcpy_h2d_async(d_proj_base, b0, static_cast<size_t>(pm_part_bytes), copy_s);
            if (de != kDevOk) return fail_dev("h2d pm split bounce", de);
        }
        de = dev_event_record(guard.ev_copy_done[0], copy_s);
        if (de != kDevOk) return fail_dev("record pm split copy", de);
        de = dev_stream_wait_event(compute_s, guard.ev_copy_done[0]);
        if (de != kDevOk) return fail_dev("wait pm split copy", de);
        if (!run_merger_part()) return false;
        de = dev_event_record(guard.ev_compute_done[0], compute_s);
        if (de != kDevOk) return fail_dev("record pm split compute", de);
        de = dev_stream_wait_event(copy_s, guard.ev_compute_done[0]);
        if (de != kDevOk) return fail_dev("wait pm split compute", de);

        if (mmap_pinned) {
            de = dev_memcpy_h2d_async(d_proj_base + off_w_in, weights.span_ptr(mf.adapter_w_in),
                                      static_cast<size_t>(mf.adapter_w_in.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d w_in split", de);
            de = dev_memcpy_h2d_async(d_proj_base + off_w_out, weights.span_ptr(mf.adapter_w_out),
                                      static_cast<size_t>(mf.adapter_w_out.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d w_out split", de);
        } else if (use_async_pipe) {
            const RingCopyItem ad_items[2] = {
                {d_proj_base + off_w_in, weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size)},
                {d_proj_base + off_w_out, weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size)},
            };
            de = stage_ring_packed_h2d(ad_items, 2u, copy_s);
            if (de != kDevOk) return fail_dev("ring h2d ad split", de);
        } else {
            if (slot_copy_inflight[0]) {
                de = dev_event_sync(guard.ev_copy_done[0]);
                if (de != kDevOk) return fail_dev("sync bounce0 ad split", de);
            }
            uint8_t* b0 = static_cast<uint8_t*>(bounce_ptrs[0]);
            std::memcpy(b0, weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size));
            std::memcpy(b0 + (off_w_out - off_w_in), weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size));
            slot_copy_inflight[0] = true;
            de = dev_memcpy_h2d_async(d_proj_base, b0, static_cast<size_t>(ad_part_bytes), copy_s);
            if (de != kDevOk) return fail_dev("h2d ad split bounce", de);
        }
        de = dev_event_record(guard.ev_copy_done[0], copy_s);
        if (de != kDevOk) return fail_dev("record ad split copy", de);
        de = dev_stream_wait_event(compute_s, guard.ev_copy_done[0]);
        if (de != kDevOk) return fail_dev("wait ad split copy", de);
    } else {
        if (mmap_pinned) {
            de = dev_memcpy_h2d_async(d_proj_base + off_pm_w,
                                      weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d patch_merger", de);
            de = dev_memcpy_h2d_async(d_proj_base + off_pre_norm,
                                      weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d pre_mm_projector_norm", de);
            de = dev_memcpy_h2d_async(d_proj_base + off_w_in,
                                      weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d adapter_w_in", de);
            de = dev_memcpy_h2d_async(d_proj_base + off_w_out,
                                      weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size), copy_s);
            if (de != kDevOk) return fail_dev("h2d adapter_w_out", de);
        } else if (use_async_pipe) {
            // Wave-83: Pack all 4 projector tensors into full V-Cache ring chunks (eliminates
            // the tiny 4 KiB pre_mm_projector_norm flush & overlaps Layer 29 compute!).
            const RingCopyItem proj_items[4] = {
                {d_proj_base + off_pm_w,
                 weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size)},
                {d_proj_base + off_pre_norm,
                 weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size)},
                {d_proj_base + off_w_in,
                 weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size)},
                {d_proj_base + off_w_out,
                 weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size)},
            };
            de = stage_ring_packed_h2d(proj_items, 4u, copy_s);
            if (de != kDevOk) return fail_dev("ring packed h2d projector", de);
        } else if (proj_fits_slot) {
            // Pack all 4 projector tensors into bounce[0] and issue 1 DMA.
            if (slot_copy_inflight[0]) {
                de = dev_event_sync(guard.ev_copy_done[0]);
                if (de != kDevOk) return fail_dev("sync bounce0 before projector pack", de);
            }
            uint8_t* b0 = static_cast<uint8_t*>(bounce_ptrs[0]);
            std::memcpy(b0 + off_pm_w,     weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size));
            std::memcpy(b0 + off_pre_norm, weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size));
            std::memcpy(b0 + off_w_in,     weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size));
            std::memcpy(b0 + off_w_out,    weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size));
            slot_copy_inflight[0] = true;
            de = dev_memcpy_h2d_async(d_proj_base, b0, static_cast<size_t>(proj_packed_bytes), copy_s);
            if (de != kDevOk) return fail_dev("h2d packed projector", de);
        } else {
            // Projector spans d_weight_pool (e.g. AU-G128 2x52.82=105.64 MiB or sublayer 2x36.57=73.13 MiB):
            // Bounce in 2 slot-safe halves (32.00 MiB + 30.00 MiB <= 36.57 MiB).
            if (slot_copy_inflight[0]) {
                de = dev_event_sync(guard.ev_copy_done[0]);
                if (de != kDevOk) return fail_dev("sync bounce0 before proj half0", de);
            }
            uint8_t* b0 = static_cast<uint8_t*>(bounce_ptrs[0]);
            std::memcpy(b0 + off_pm_w, weights.span_ptr(mf.patch_merger), static_cast<size_t>(mf.patch_merger.byte_size));
            std::memcpy(b0 + off_pre_norm, weights.span_ptr(mf.pre_mm_projector_norm), static_cast<size_t>(mf.pre_mm_projector_norm.byte_size));
            slot_copy_inflight[0] = true;
            de = dev_memcpy_h2d_async(d_proj_base, b0, static_cast<size_t>(pm_part_bytes), copy_s);
            if (de != kDevOk) return fail_dev("h2d proj half0", de);
            de = dev_event_record(guard.ev_copy_done[0], copy_s);
            if (de != kDevOk) return fail_dev("record proj half0", de);
            de = dev_event_sync(guard.ev_copy_done[0]);
            if (de != kDevOk) return fail_dev("sync bounce0 before proj half1", de);
            std::memcpy(b0, weights.span_ptr(mf.adapter_w_in), static_cast<size_t>(mf.adapter_w_in.byte_size));
            std::memcpy(b0 + (off_w_out - off_w_in), weights.span_ptr(mf.adapter_w_out), static_cast<size_t>(mf.adapter_w_out.byte_size));
            de = dev_memcpy_h2d_async(d_proj_base + off_w_in, b0, static_cast<size_t>(ad_part_bytes), copy_s);
            if (de != kDevOk) return fail_dev("h2d proj half1", de);
        }
        de = dev_event_record(guard.ev_copy_done[proj_slot], copy_s);
        if (de != kDevOk) return fail_dev("record projector copy", de);
        de = dev_stream_wait_event(compute_s, guard.ev_copy_done[proj_slot]);
        if (de != kDevOk) return fail_dev("wait projector copy", de);
        if (!run_merger_part()) return false;
    }

    // (c) VisionLanguageAdapter: w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072] -> d_norm [M, 3072]
    {
        BlasStatus bs = gemm_bf16_dispatch(
            static_cast<int>(M), static_cast<int>(kTextHiddenDim), static_cast<int>(H),
            d_proj_base + off_w_in, d_x, d_adapter_hid, 1.0f, 0.0f);
        if (bs != kBlasOk) return fail_blas("adapter w_in", bs);

        const size_t hid_elems = static_cast<size_t>(M) * kTextHiddenDim;
        const uint32_t g_blocks = static_cast<uint32_t>((hid_elems + 255u) / 256u);
        if (use_wmma_fast_kernels) {
            const size_t g_vec_work = (hid_elems >> 2) + (hid_elems & 3u);
            const uint32_t gv_blocks = static_cast<uint32_t>((g_vec_work + 255u) / 256u);
            opticpak_gelu_tanh_bf16_vec4_kernel<<<gv_blocks, 256, 0, compute_s>>>(d_adapter_hid, hid_elems);
        } else {
            opticpak_gelu_tanh_bf16_kernel<<<g_blocks, 256, 0, compute_s>>>(d_adapter_hid, hid_elems);
        }

        // d_norm capacity is N * 2048 * 2 B = 2.67x M * 3072 * 2 B -> guaranteed safe!
        bs = gemm_bf16_dispatch(
            static_cast<int>(M), static_cast<int>(kTextHiddenDim), static_cast<int>(kTextHiddenDim),
            d_proj_base + off_w_out, d_adapter_hid, d_norm, 1.0f, 0.0f);
        if (bs != kBlasOk) return fail_blas("adapter w_out", bs);

        opticpak_bf16_to_fp16_checked_kernel<<<g_blocks, 256, 0, compute_s>>>(
            d_norm, d_out_fp16, d_nonfinite_flag, hid_elems);
    }

    de = dev_last_error();
    if (de != kDevOk) return fail_dev("kernel launch", de);

    // 9. Copy Final [M, 3072] FP16 Embeddings & Finite Check Flag Back to Host.
    out_embeds_fp16.resize(static_cast<size_t>(M) * kTextHiddenDim);
    uint32_t h_nonfinite = 0u;
    de = dev_memcpy_d2h_async(out_embeds_fp16.data(), d_out_fp16,
                              out_embeds_fp16.size() * sizeof(uint16_t), compute_s);
    if (de != kDevOk) return fail_dev("d2h out_embeds_fp16", de);
    de = dev_memcpy_d2h_async(&h_nonfinite, d_nonfinite_flag, sizeof(uint32_t), compute_s);
    if (de != kDevOk) return fail_dev("d2h nonfinite_flag", de);
    de = dev_stream_sync(compute_s);
    if (de != kDevOk) return fail_dev("sync compute_stream", de);
    if (copy_s != compute_s) {
        de = dev_stream_sync(copy_s);
        if (de != kDevOk) return fail_dev("sync copy_stream", de);
    }

    if (h_nonfinite != 0u) {
        out_embeds_fp16.clear();
        err = "opticpak GPU forward produced non-finite (NaN/Inf) FP16 embedding";
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    io_stats.layer_passes = budget.total_layer_passes;
    io_stats.staging_mode = budget.mode;
    io_stats.used_borrowed_vram = used_borrowed_w && used_borrowed_a;
    io_stats.used_cached_pinned_bounce = used_cached_bounce;
    io_stats.reentry_applied = reentry_active;
    io_stats.transient_vram_bytes = budget.total_transient_vram_bytes;
    io_stats.permanent_vram_bytes = 0ULL;
    io_stats.gpu_encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    io_stats.total_ms = io_stats.decode_preprocess_ms + io_stats.gpu_encode_ms;
    return true;
}

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
