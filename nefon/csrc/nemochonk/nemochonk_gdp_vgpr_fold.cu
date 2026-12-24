// ============================================================================
// W4D-2: K3 GDP-Left-Fold — host-side launcher + sole kernel definition TU
// ============================================================================
// Sole TU that defines and launches k3_gdp_vgpr_fold_kernel (repo invariant:
// no raw __global__ launches across translation units; Audit #2 finding 2 —
// the kernel was moved OUT of the header into this file so that including
// nemochonk_gdp_vgpr_fold.cuh from a second HIP TU cannot produce duplicate
// symbols at link). Graph-safe: stream param, no sync, zero heap. Opt-in via
// NEFON_GDP_VGPR_FOLD=1 (default off), resolved ONCE per process (see the
// STATE / INPUT CONTRACT note in the header). Non-HIP builds compile a clean
// stub that returns false.
//
// Offline ISA verification (no GPU execution):
//   CLANG=/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin/clang
//   $CLANG -x hip --offload-arch=gfx1100 -O3 --cuda-device-only \
//     -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off \
//     -I nefon/include -S nefon/csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu -o /tmp/k3.s
//   Result: 145 VGPR, 25 SGPR, 0/0 spills, 0 LDS, 0 v_dual, 4x v_permlanex16.
//
// Audit #2 finding 3: re-measured offline on THIS TU with
// -Rpass-analysis=kernel-resource-usage (AMD clang 24.0.0git, gfx1100, -O3):
//   shipped CMake flags only:            145 VGPR, 25 SGPR, 0/0 spills,
//                                        0 LDS, but 138 v_dual (!), 4 v_permlanex16
//   + -mllvm -amdgpu-enable-vopd=0:       145 VGPR, 25 SGPR, 0/0 spills,
//                                        0 LDS, 0 v_dual, 4 v_permlanex16
//   + -ffp-contract=off (both flags):    identical to the line above.
// VGPR/SGPR/spills/LDS are flag-independent (explicit FP intrinsics pin the
// order); the 0-v_dual property holds ONLY with -amdgpu-enable-vopd=0. The
// per-source flags must be applied to this file in the build
// (set_source_files_properties(... COMPILE_OPTIONS ...); exact CMake snippet
// in the Audit #2 report).
// ============================================================================

#include "nemochonk_gdp_vgpr_fold.cuh"

#if defined(__HIP_PLATFORM_AMD__)

namespace hf {
namespace nemochonk {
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

    // mc+m is validated in 64-bit by gdp_vgpr_fold_args_valid (<= 466033), so
    // this uint32 sum cannot overflow and all 32-bit index math below is safe.
    const uint32_t total = mc + m;
    for (uint32_t t = 0; t < total; ++t) {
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

}  // namespace nemochonk
}  // namespace hf

#endif  // defined(__HIP_PLATFORM_AMD__)

namespace hf {
namespace nemochonk {

bool launch_gdp_vgpr_fold(
    float* state,
    const float* k,
    const float* v,
    const float* q,
    const float* bg,
    float* out,
    int mc, int m,
    GdpVgprFoldStream_t stream) {
    // Contract first (Audit #2 finding 4): null out is accepted for
    // commit-only launches (m == 0); mc+m is summed in 64-bit inside
    // gdp_vgpr_fold_args_valid so it cannot overflow; dimensions, the
    // 32-bit-index bound and float4 alignment are all guarded there.
    if (!gdp_vgpr_fold_args_valid(state, k, v, q, bg, out, mc, m)) {
        return false;
    }
    if (!gdp_vgpr_fold_enabled()) {
        return false;  // opt-in toggle off (default, resolved once): fallback
    }
#if defined(__HIP_PLATFORM_AMD__)
    // 96 WGs (24 heads x 4 col-groups), 1 Wave32 each, 0 LDS, stream-ordered.
    // mc/m are validated <= kGdpVgprFoldMaxTokens, so the uint32 casts and the
    // kernel's mc+m loop bound are exact.
    k3_gdp_vgpr_fold_kernel<<<kGdpVgprFoldNumGroups, kGdpVgprFoldWaveSize, 0, stream>>>(
        state, k, v, q, bg, out,
        static_cast<uint32_t>(mc), static_cast<uint32_t>(m));
    return true;
#else
    // CUDA / CPU fallback: this kernel is HIP-only (gfx1100-tuned). Return
    // false so the caller falls back to the existing GDP recurrence path.
    (void)state; (void)k; (void)v; (void)q; (void)bg; (void)out;
    (void)mc; (void)m; (void)stream;
    return false;
#endif
}

}  // namespace nemochonk
}  // namespace hf
