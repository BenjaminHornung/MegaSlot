#pragma once

// ============================================================================
// W4D-2: K3 GDP-Left-Fold — LLVM-24-tuned opt-in HIP kernel for MegaSlot Core v6
// ============================================================================
// Faithful HIP port of Opus Paket #3's `k3_gdp_fold.cl` (0-LDS "GDP-Left-Fold",
// 0 `v_dual` target), retuned for AMD clang 24.0.0git (ROCm 10.3) on gfx1100
// (RX 7900 XTX, Wave32, VOPD off).
//
// Register result (offline `clang -x hip --offload-arch=gfx1100 -O3
// --cuda-device-only -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off -S`):
//
//   | source                              | frontend | clang | VGPR | SGPR | spills | LDS | v_dual |
//   |-------------------------------------|----------|-------|------|------|--------|-----|--------|
//   | Paket #3 k3_gdp_fold.cl (reported)   | OpenCL   | 18    | 176  | 48   | 0/0    | 0   | 0      |
//   | Paket #4 recompile of same .cl       | OpenCL   | 24    | 248  | 67   | 0/0    | 0   | 0      |
//   | this HIP port (nemochonk_gdp_vgpr_fold.cuh) | HIP C++ | 24 | 145 | 25 | 0/0 | 0 | 0 |
//
// The 248->145 VGPR reduction comes from the HIP C++ frontend (vs OpenCL C),
// explicit `__fmaf_rn`/`__fmul_rn`/`__fadd_rn`/`__fsub_rn` intrinsics (which
// pin the FP accumulation order and prevent unwanted FMA contraction), and
// `-ffp-contract=off`. No algorithmic restructuring was needed to get under
// the 160-VGPR target; forcing <145 VGPR via `__launch_bounds__(32, N)` causes
// VGPR spills (measured: 96 VGPR/154 spills at N=16, 120 VGPR/75 spills at
// N=12), so 145 VGPR / 0 spills is the natural optimum for the 64-rows/lane
// decomposition. Going below 128 VGPR would require an 8-cols x 4-row-blocks
// split (32 rows/lane, 4-way shuffle reduction, 2 WGs per (head,col-group)),
// which changes the dot-product FP order — left as a future option.
//
// Algorithm (identical to Paket #3 k3_gdp_fold.cl):
//   1 WG = 1 Wave32 = (head h, col-group cg); 24*4 = 96 WGs.
//   Lane L: column col = L & 15, row-half hf = L >> 4 -> 64 state floats/lane.
//   State S layout: [24][4][16][128] column-major (h, cg, col, row).
//   Lazy deferred commit: fold the mc accepted tokens of the previous step
//   (writing the committed state at t+1==mc), then m new speculative tokens.
//     S <- g_t * S
//     for j = 0..2:  p = k_j^T S ;  S <- S + beta_j * k_j * (v_j - p)
//     o_t = q_t^T S   (for t >= mc)
//
// Bit-exactness contract:
//   The dot product uses 4 independent FMA chains (t0..t3, stride 4) combined
//   as (t0+t1)+(t2+t3), then a cross-lane swap16 (v_permlanex16) half-wave
//   reduction: p = x + swap16(x). IEEE FP add is commutative, so both half-
//   waves produce identical bits. The CPU reference below replicates this
//   exact order with std::fma; the device kernel uses explicit __fmaf_rn /
//   __fmul_rn / __fadd_rn / __fsub_rn so the order is immune to compiler
//   flags. Result: output and committed state are independent of how tokens
//   are split across launches (mc/m decomposition) — verified bit-exact over
//   a = 0..32 (0 deviating words out of 8,515,584) in
//   tests/test_gdp_vgpr_fold_cpu.cpp, matching Paket #3's reported result.
//
// Feature gate: MEGASLOT_GDP_VGPR_FOLD > NEFON_GDP_VGPR_FOLD (default 0,
// opt-in). When disabled or on non-HIP builds, launch_gdp_vgpr_fold returns
// false and the caller falls back to the existing GDP recurrence path.
//
// Invariants (repo AGENTS.md):
//   - HIP-only device code guarded by #if defined(__HIP_PLATFORM_AMD__);
//     clean CUDA fallback (launcher returns false).
//   - No raw __global__ launch across TUs: the kernel is defined here but
//     only launched from csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu.
//   - Graph-safe launcher: stream parameter, no sync, zero heap.
// ============================================================================

#include "env_compat.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// --- GPU support detection ---
// __HIP_PLATFORM_AMD__ is defined by <hip/hip_runtime.h> (not predefined by
// the compiler), so we detect HIP via __HIPCC__/__HIP__ first, include the
// HIP runtime header, and only then test __HIP_PLATFORM_AMD__ for the kernel.
#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define NEFON_GDP_VGPR_FOLD_HAS_GPU 1
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>  // defines __HIP_PLATFORM_AMD__ on AMD targets
using GdpVgprFoldStream_t = hipStream_t;
#else
#include <cuda_runtime.h>
using GdpVgprFoldStream_t = cudaStream_t;
#endif
#else
#define NEFON_GDP_VGPR_FOLD_HAS_GPU 0
using GdpVgprFoldStream_t = void*;  // opaque placeholder for CPU-only builds
#endif

namespace hf {
namespace nemochonk {

// ============================================================================
// Core v6 GDP-H3 architecture constants (matches k3_gdp_fold.cl)
// ============================================================================
inline constexpr int kGdpVgprFoldHeads       = 24;   // GDP-H3 heads
inline constexpr int kGdpVgprFoldDk          = 128;  // key/state row dim
inline constexpr int kGdpVgprFoldDv          = 64;   // value dim
inline constexpr int kGdpVgprFoldR           = 3;    // Householder rank (HH in .cl)
inline constexpr int kGdpVgprFoldColGroups   = 4;    // column groups per head
inline constexpr int kGdpVgprFoldCols        = 16;   // columns per (head, col-group)
inline constexpr int kGdpVgprFoldRowsPerLane = 64;   // state rows per lane (128 / 2 half-waves)
inline constexpr int kGdpVgprFoldWaveSize    = 32;   // Wave32
inline constexpr int kGdpVgprFoldNumGroups   = kGdpVgprFoldHeads * kGdpVgprFoldColGroups; // 96 WGs

// State elements per (head, col-group): 16 cols x 128 rows.
inline constexpr int kGdpVgprFoldStateElemsPerGroup = kGdpVgprFoldCols * kGdpVgprFoldDk; // 2048
// Total state floats: 24 * 4 * 16 * 128 = 196,608.
inline constexpr size_t kGdpVgprFoldStateElems =
    size_t(kGdpVgprFoldHeads) * size_t(kGdpVgprFoldColGroups) *
    size_t(kGdpVgprFoldCols) * size_t(kGdpVgprFoldDk);

// ============================================================================
// Feature gate (MEGASLOT_GDP_VGPR_FOLD > NEFON_GDP_VGPR_FOLD, default 0)
// ============================================================================

inline bool parse_gdp_vgpr_fold_env(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    const char c = s[0];
    return c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T';
}

// Reads the toggle fresh on every call (testable; getenv cost is negligible
// next to a kernel launch and this path is opt-in / default-off).
inline bool gdp_vgpr_fold_enabled() noexcept {
    return parse_gdp_vgpr_fold_env(hf::env::get("NEFON_GDP_VGPR_FOLD"));
}

// ============================================================================
// CPU reference — bit-exact port of k3_gdp_fold.cl math (+ cpu_shim semantics)
// ============================================================================
// Replicates the exact FP32 accumulation order of the device kernel:
//   dot64: 4 FMA chains (t0..t3, stride 4) over 64 rows, x=(t0+t1)+(t2+t3),
//          then cross-half reduction p = x0 + x1 (swap16; commutative).
//   decay: s[r] = s[r] * g          (one rounding, NOT fma)
//   e:     tmp = v - p; e = b * tmp (two roundings, NOT fma(b, v, -b*p))
//   update: s[r] = fma(k[r], e, s[r]) (one rounding)
// std::fma(float,float,float) is the correctly-rounded FP32 FMA, identical to
// the GPU's __fmaf_rn / v_fma_f32. Plain operators are correctly-rounded IEEE
// add/sub/mul. No fast-math, no reassociation.
// ============================================================================

// Bit-exact 128-element dot matching the kernel's dot64 + swap16 reduction.
// `a` and `s` are 128-element row vectors of one (head, col-group, column).
// Half 0 (rows 0..63) is the hf=0 lane's partial, half 1 (rows 64..127) the
// hf=1 lane's partial; p = x0 + x1 (IEEE add is commutative bit-exact).
inline float gdp_vgpr_fold_dot128_ref(const float* __restrict a,
                                      const float* __restrict s) noexcept {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int r = 0; r < 64; r += 4) {
        t0 = std::fma(a[r],     s[r],     t0);
        t1 = std::fma(a[r + 1], s[r + 1], t1);
        t2 = std::fma(a[r + 2], s[r + 2], t2);
        t3 = std::fma(a[r + 3], s[r + 3], t3);
    }
    const float x0 = (t0 + t1) + (t2 + t3);
    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
    for (int r = 64; r < 128; r += 4) {
        t0 = std::fma(a[r],     s[r],     t0);
        t1 = std::fma(a[r + 1], s[r + 1], t1);
        t2 = std::fma(a[r + 2], s[r + 2], t2);
        t3 = std::fma(a[r + 3], s[r + 3], t3);
    }
    const float x1 = (t0 + t1) + (t2 + t3);
    return x0 + x1;
}

// Full CPU reference fold with the kernel's lazy-deferred-commit semantics.
// Processes mc+m tokens from the input arrays. The committed state is loaded
// into a per-column local working array (mirroring the kernel's VGPR state);
// it is written back to `state` ONLY at t+1==mc (the lazy commit point).
// Speculative tokens (t >= mc) fold into the local array and produce outputs
// but never touch the global state — exactly like the kernel's register state.
//
//   state: [24][4][16][128]  (h, cg, col, row) — in/out, committed state
//   k:     [mc+m][24][3][128] (t, h, j, row)
//   v:     [mc+m][24][3][64]  (t, h, j, cg*16+col)
//   q:     [mc+m][24][128]    (t, h, row)
//   bg:    [mc+m][24][4]      (t, h, {beta0,beta1,beta2,g})
//   out:   [m][24][64]        (t-mc, h, cg*16+col)
inline void gdp_vgpr_fold_cpu_reference(
    float* __restrict state,
    const float* __restrict k,
    const float* __restrict v,
    const float* __restrict q,
    const float* __restrict bg,
    float* __restrict out,
    uint32_t mc, uint32_t m) noexcept {
    const uint32_t T = mc + m;
    for (uint32_t h = 0; h < uint32_t(kGdpVgprFoldHeads); ++h) {
        for (uint32_t cg = 0; cg < uint32_t(kGdpVgprFoldColGroups); ++cg) {
            for (uint32_t col = 0; col < uint32_t(kGdpVgprFoldCols); ++col) {
                float* sp = state + ((h * 4u + cg) * 16u + col) * 128u;
                // Load committed state into local working array (kernel VGPRs).
                float s_local[128];
                std::memcpy(s_local, sp, 128 * sizeof(float));
                for (uint32_t t = 0; t < T; ++t) {
                    const float* bg_t = bg + (t * 24u + h) * 4u;
                    const float g = bg_t[3];
                    // Decay: s[r] = s[r] * g (one rounding per element).
                    for (int r = 0; r < 128; ++r) s_local[r] = s_local[r] * g;
                    // Rank-3 Householder fold.
                    for (uint32_t j = 0; j < 3u; ++j) {
                        const float* kp = k + ((t * 24u + h) * 3u + j) * 128u;
                        const float p = gdp_vgpr_fold_dot128_ref(kp, s_local);
                        const float vv = v[((t * 24u + h) * 3u + j) * 64u + cg * 16u + col];
                        const float b = bg_t[j];
                        const float tmp = vv - p;   // one rounding
                        const float e = b * tmp;    // one rounding (NOT fma)
                        for (int r = 0; r < 128; ++r) s_local[r] = std::fma(kp[r], e, s_local[r]);
                    }
                    // Lazy deferred commit: write back to global state ONLY at
                    // t+1==mc (mirrors the kernel's `if(t+1u==mc)` store).
                    if (t + 1u == mc) {
                        std::memcpy(sp, s_local, 128 * sizeof(float));
                    }
                    // Output projection for speculative tokens (t >= mc).
                    if (t >= mc) {
                        const float* qp = q + (t * 24u + h) * 128u;
                        const float o = gdp_vgpr_fold_dot128_ref(qp, s_local);
                        out[((t - mc) * 24u + h) * 64u + cg * 16u + col] = o;
                    }
                }
                // No final write-back: speculative state stays local, exactly
                // like the kernel's register state after the launch ends.
            }
        }
    }
}

// ============================================================================
// HIP device kernel (gfx1100, Wave32, 0 LDS, 0 v_dual, 145 VGPR on clang 24)
// ============================================================================
// Defined here (header) per W4D-2 deliverable spec; launched ONLY from
// csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu (repo invariant: no raw __global__
// launches across TUs). Guarded so CUDA / CPU-only builds compile cleanly.
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)

namespace detail {

// Cross-lane half-wave swap (lane L <-> L^16). Generates v_permlanex16_b32
// (NOT v_dual, NOT LDS). HIP requires a 64-bit mask literal.
__device__ __forceinline__ float gdp_vgpr_fold_swap16(float x) noexcept {
    return __shfl_xor_sync(0xffffffffull, x, 16, 32);
}

}  // namespace detail

// K3 GDP-Left-Fold: state completely in VGPRs (0 LDS). 1 WG = 1 Wave32 =
// (head h, col-group cg); gridDim.x = 96. Lane L: col = L&15, hf = L>>4.
__global__ void __launch_bounds__(kGdpVgprFoldWaveSize)
k3_gdp_vgpr_fold_kernel(
    float* __restrict__ S,          // [24][4][16][128] committed state (in/out)
    const float* __restrict__ Kk,   // [mc+m][24][3][128]
    const float* __restrict__ V,    // [mc+m][24][3][64]
    const float* __restrict__ Q,    // [mc+m][24][128]
    const float* __restrict__ BG,   // [mc+m][24][4]  beta0..2, g
    float* __restrict__ O,          // [m][24][64]
    uint32_t mc, uint32_t m) {
    const uint32_t lane = threadIdx.x;
    const uint32_t col = lane & 15u;
    const uint32_t hf  = lane >> 4;
    const uint32_t h   = blockIdx.x >> 2;
    const uint32_t cg  = blockIdx.x & 3u;

    float s[64], k[64];
    float* sp = S + ((h * 4u + cg) * 16u + col) * 128u + hf * 64u;

    // Load this lane's 64 state rows as float4 chunks.
    #pragma unroll
    for (int r = 0; r < 64; r += 4) {
        const float4 f = *reinterpret_cast<const float4*>(sp + r);
        s[r] = f.x; s[r + 1] = f.y; s[r + 2] = f.z; s[r + 3] = f.w;
    }

    for (uint32_t t = 0; t < mc + m; ++t) {
        const float4 bg = *reinterpret_cast<const float4*>(BG + (t * 24u + h) * 4u);
        // Decay: s[r] = s[r] * g (explicit __fmul_rn: one rounding, no contraction).
        #pragma unroll
        for (int r = 0; r < 64; ++r) s[r] = __fmul_rn(s[r], bg.w);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float* kp = Kk + ((t * 24u + h) * 3u + j) * 128u + hf * 64u;
            #pragma unroll
            for (int r = 0; r < 64; r += 4) {
                const float4 f = *reinterpret_cast<const float4*>(kp + r);
                k[r] = f.x; k[r + 1] = f.y; k[r + 2] = f.z; k[r + 3] = f.w;
            }
            // dot64: 4 independent FMA chains, fixed order (bit-exact vs CPU ref).
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 64; r += 4) {
                t0 = __fmaf_rn(k[r],     s[r],     t0);
                t1 = __fmaf_rn(k[r + 1], s[r + 1], t1);
                t2 = __fmaf_rn(k[r + 2], s[r + 2], t2);
                t3 = __fmaf_rn(k[r + 3], s[r + 3], t3);
            }
            const float x = __fadd_rn(__fadd_rn(t0, t1), __fadd_rn(t2, t3));
            const float p = __fadd_rn(x, detail::gdp_vgpr_fold_swap16(x));
            const float vv = V[((t * 24u + h) * 3u + j) * 64u + cg * 16u + col];
            const float b = (j == 0) ? bg.x : (j == 1 ? bg.y : bg.z);
            const float tmp = __fsub_rn(vv, p);   // one rounding
            const float e = __fmul_rn(b, tmp);    // one rounding (NOT fma)
            #pragma unroll
            for (int r = 0; r < 64; ++r) s[r] = __fmaf_rn(k[r], e, s[r]);
        }
        // Lazy deferred commit: write state after the mc accepted tokens.
        if (t + 1u == mc) {
            #pragma unroll
            for (int r = 0; r < 64; r += 4) {
                float4 f;
                f.x = s[r]; f.y = s[r + 1]; f.z = s[r + 2]; f.w = s[r + 3];
                *reinterpret_cast<float4*>(sp + r) = f;
            }
        }
        // Output projection for speculative tokens (t >= mc). Both half-waves
        // compute identical bits (commutative add); only hf==0 writes.
        if (t >= mc) {
            const float* qp = Q + (t * 24u + h) * 128u + hf * 64u;
            #pragma unroll
            for (int r = 0; r < 64; r += 4) {
                const float4 f = *reinterpret_cast<const float4*>(qp + r);
                k[r] = f.x; k[r + 1] = f.y; k[r + 2] = f.z; k[r + 3] = f.w;
            }
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 64; r += 4) {
                t0 = __fmaf_rn(k[r],     s[r],     t0);
                t1 = __fmaf_rn(k[r + 1], s[r + 1], t1);
                t2 = __fmaf_rn(k[r + 2], s[r + 2], t2);
                t3 = __fmaf_rn(k[r + 3], s[r + 3], t3);
            }
            const float x = __fadd_rn(__fadd_rn(t0, t1), __fadd_rn(t2, t3));
            const float o = __fadd_rn(x, detail::gdp_vgpr_fold_swap16(x));
            if (!hf) O[((t - mc) * 24u + h) * 64u + cg * 16u + col] = o;
        }
    }
}

#endif  // defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// Host launcher declaration
// ============================================================================
// Graph-safe: stream parameter, no device sync, zero heap allocation.
// Returns true if the HIP kernel was launched; false if the toggle is off,
// the shape is invalid, or the build is non-HIP (CUDA fallback: caller uses
// the existing launch_gdp_recurrence_h3 path instead).
//
//   state: [24][4][16][128] FP32 committed GDP state (in/out)
//   k:     [mc+m][24][3][128] FP32 Householder keys
//   v:     [mc+m][24][3][64]  FP32 Householder values
//   q:     [mc+m][24][128]    FP32 queries
//   bg:    [mc+m][24][4]      FP32 {beta0,beta1,beta2,g} per (t,h)
//   out:   [m][24][64]        FP32 outputs for the m speculative tokens
//   mc:    number of accepted (committed) tokens from the previous step
//   m:     number of new speculative tokens to process
#if NEFON_GDP_VGPR_FOLD_HAS_GPU
// GPU builds: defined in csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu (sole TU
// allowed to launch the __global__ kernel).
bool launch_gdp_vgpr_fold(
    float* state,
    const float* k,
    const float* v,
    const float* q,
    const float* bg,
    float* out,
    int mc, int m,
    GdpVgprFoldStream_t stream);
#else
// CPU-only builds (e.g. tests compiled with plain g++): inline stub so the
// test links without the .cu. Always returns false (no GPU available).
inline bool launch_gdp_vgpr_fold(
    float* state,
    const float* k,
    const float* v,
    const float* q,
    const float* bg,
    float* out,
    int mc, int m,
    GdpVgprFoldStream_t stream) {
    (void)state; (void)k; (void)v; (void)q; (void)bg; (void)out;
    (void)mc; (void)m; (void)stream;
    return false;
}
#endif

}  // namespace nemochonk
}  // namespace hf
