#pragma once

// ============================================================================
// W4D-2: K3 GDP-Left-Fold — LLVM-24-tuned opt-in HIP kernel for MegaSlot Core v6
// ============================================================================
// Faithful HIP port of Opus Paket #3's `k3_gdp_fold.cl` (0-LDS "GDP-Left-Fold",
// 0 `v_dual` target), retuned for AMD clang 24.0.0git (ROCm 10.3) on gfx1100
// (RX 7900 XTX, Wave32, VOPD off).
//
// Register result (offline `clang -x hip --offload-arch=gfx1100 -O3
// --cuda-device-only -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off -S` on
// csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu, the sole TU defining the kernel):
//
//   | source                              | frontend | clang | VGPR | SGPR | spills | LDS | v_dual |
//   |-------------------------------------|----------|-------|------|------|--------|-----|--------|
//   | Paket #3 k3_gdp_fold.cl (reported)   | OpenCL   | 18    | 176  | 48   | 0/0    | 0   | 0      |
//   | Paket #4 recompile of same .cl       | OpenCL   | 24    | 248  | 67   | 0/0    | 0   | 0      |
//   | this HIP port (nemochonk_gdp_vgpr_fold.cu) | HIP C++ | 24 | 145 | 25 | 0/0 | 0 | 0 |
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
// IMPORTANT (Audit #2 finding 3): re-measured offline on the .cu TU with
// -Rpass-analysis=kernel-resource-usage (AMD clang 24.0.0git, gfx1100, -O3):
//
//   | flags                              | VGPR | SGPR | spills | LDS | v_dual | v_permlanex16 |
//   |------------------------------------|------|------|--------|-----|--------|---------------|
//   | shipped CMake flags only           | 145  | 25   | 0/0    | 0   | 138    | 4             |
//   | + -mllvm -amdgpu-enable-vopd=0     | 145  | 25   | 0/0    | 0   | 0      | 4             |
//   | + -ffp-contract=off (both flags)   | 145  | 25   | 0/0    | 0   | 0      | 4             |
//
// VGPR/SGPR/spill/LDS are identical in every combination (the explicit
// __fmaf_rn/__fmul_rn/__fadd_rn/__fsub_rn intrinsics pin the FP order), but
// the "0 v_dual" claim holds ONLY with `-mllvm -amdgpu-enable-vopd=0`:
// without it the shipped object emits 138 v_dual instructions. The per-source
// flags must be added to the build (set_source_files_properties
// COMPILE_OPTIONS — exact CMake snippet in the Audit #2 report).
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
//   tests/test_gdp_vgpr_fold_parity.cu re-verifies the same 0-ULP contract
//   on GPU (kernel vs CPU reference) in the morning GPU gate.
//
// Feature gate: MEGASLOT_GDP_VGPR_FOLD > NEFON_GDP_VGPR_FOLD (default 0,
// opt-in). The toggle is resolved ONCE per process (first call to
// gdp_vgpr_fold_enabled()) and never re-read: see the state/input contract
// note below. When disabled or on non-HIP builds, launch_gdp_vgpr_fold
// returns false and the caller falls back to the existing GDP recurrence path.
//
// ============================================================================
// STATE / INPUT CONTRACT — layout & commit-semantics incompatibility
// (Audit #2 finding 5)
// ============================================================================
// This fold path is NOT drop-in compatible with the default GDP-H3 recurrence
// path (launch_gdp_recurrence_h3). A mid-session toggle flip would silently
// mix the two contracts, so the toggle is init-once (above) and callers must
// choose the path once per session / state allocation:
//
//   1. Input preparation differs. The H3 path takes raw qkv_convolved plus
//      log-decay g and L2-normalizes q (x 1/sqrt(DK)) and k (unit) INSIDE the
//      kernel (rsqrtf) and applies __expf(g). This fold path takes already
//      normalized k [T][24][3][128] (unit L2), q [T][24][128] (L2-normalized,
//      scaled 1/sqrt(128)), v [T][24][3][64], and bg [T][24][4] =
//      {beta0,beta1,beta2,g} with g as the LINEAR decay multiplier
//      (g_fold = exp(g_h3_log)) — no normalization/exp on device.
//   2. Commit semantics differ. The H3 path commits every processed token to
//      the global state. This fold path uses lazy deferred commit: only the
//      mc accepted tokens are written back (at t+1==mc); the m speculative
//      tokens live purely in VGPRs and are discarded when the launch ends.
//      After a fold launch the global state therefore reflects mc tokens,
//      not mc+m.
//   3. Element ordering of the persistent state coincides
//      (fold[(h*4+cg)*16+col][row] == h3[h][cg*16+col][row], both are
//      [h][dv][dk] with dv = cg*16+col, dk = row), but (1) and (2) mean the
//      state CONTENT and the input buffers are produced/consumed under
//      different rules. Never point one path at state written by the other.
//
// Requirement: resolve the toggle once at init (gdp_vgpr_fold_enabled()),
// allocate/prepare state and inputs matching the resolved path, and require
// FRESH state when the toggle changes between runs (restart the process or
// re-allocate; there is no supported mid-session flip).
//
// Invariants (repo AGENTS.md):
//   - HIP-only device code guarded by #if defined(__HIP_PLATFORM_AMD__);
//     clean CUDA fallback (launcher returns false).
//   - No raw __global__ launch across TUs: the __global__ kernel is defined
//     ONLY in csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu (single-TU launcher
//     contract). This header intentionally contains NO __global__/__device__
//     definitions — including it from a second HIP TU cannot cause duplicate
//     symbols at link (Audit #2 finding 2).
//   - Graph-safe launcher: stream parameter, no sync, zero heap.
// ============================================================================

#include "env_compat.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// --- GPU support detection ---
// __HIP_PLATFORM_AMD__ is defined by <hip/hip_runtime.h> (not predefined by
// the compiler), so we detect HIP via __HIPCC__/__HIP__ first and include the
// HIP runtime header here; the .cu then tests __HIP_PLATFORM_AMD__ for its
// device code (the kernel itself lives only in the .cu).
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

// Maximum mc+m accepted by the launcher. The kernel indexes K/Q/V/BG with
// 32-bit unsigned arithmetic; the binding constraint is the K row index
//   (((total-1)*24 + 23)*3 + 2)*128 + 64 + 63  <  2^32
// which holds exactly up to total = 466033 (at 466034 the K index wraps).
// Validated in 64-bit by gdp_vgpr_fold_args_valid so the int mc+m sum can
// never overflow (Audit #2 finding 4).
inline constexpr int64_t kGdpVgprFoldMaxTokens = 466033;

// ============================================================================
// Feature gate (MEGASLOT_GDP_VGPR_FOLD > NEFON_GDP_VGPR_FOLD, default 0)
// ============================================================================
// Resolved ONCE per process: the first gdp_vgpr_fold_enabled() call reads the
// environment and caches the result; later calls never re-read it. Rationale:
// the fold path's input preparation and lazy-commit semantics differ from the
// default GDP-H3 recurrence path (see the STATE / INPUT CONTRACT note at the
// top of this file), so a mid-session flip would mix incompatible state.
// Changing the toggle requires a process restart with fresh state.

inline bool parse_gdp_vgpr_fold_env(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    const char c = s[0];
    return c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T';
}

namespace detail {

// Init-once cache slot: -1 = unresolved, 0 = off, 1 = on. Inline function
// local static => exactly one instance program-wide (vague linkage).
inline std::atomic<int>& gdp_vgpr_fold_toggle_cache() noexcept {
    static std::atomic<int> cache{-1};
    return cache;
}

}  // namespace detail

// Fresh (uncached) read of the toggle, honoring the MEGASLOT_* > NEFON_*
// precedence via hf::env::get. Exposed for init code and tests; production
// launch paths must use gdp_vgpr_fold_enabled() (cached) instead.
inline bool gdp_vgpr_fold_resolve_env() noexcept {
    return parse_gdp_vgpr_fold_env(hf::env::get("NEFON_GDP_VGPR_FOLD"));
}

// Toggle value resolved once at first call and cached for the process
// lifetime (thread-safe; first resolver wins). Later environment changes are
// deliberately ignored — see the STATE / INPUT CONTRACT note above.
inline bool gdp_vgpr_fold_enabled() noexcept {
    std::atomic<int>& cache = detail::gdp_vgpr_fold_toggle_cache();
    int v = cache.load(std::memory_order_acquire);
    if (v < 0) {
        const int resolved = gdp_vgpr_fold_resolve_env() ? 1 : 0;
        int expected = -1;
        cache.compare_exchange_strong(expected, resolved,
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire);
        v = cache.load(std::memory_order_acquire);
    }
    return v == 1;
}

// TEST-ONLY hook: forget the cached resolution so a test process can
// re-resolve after changing the environment. Production code must never call
// this mid-session — the whole point of the init-once cache is that the
// toggle cannot flip while state created under the old value is live.
inline void gdp_vgpr_fold_reset_toggle_for_testing() noexcept {
    detail::gdp_vgpr_fold_toggle_cache().store(-1, std::memory_order_release);
}

// ============================================================================
// Launcher argument contract (Audit #2 finding 4)
// ============================================================================
// Shared by the HIP launcher (csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu) and
// the CPU test so the contract is verifiable without a GPU. Returns true when
// the launch request is well-formed:
//   - state/k/v/q/bg must be non-null; out is required ONLY when m > 0
//     (commit-only launches with m == 0 pass out == nullptr),
//   - mc, m >= 0 and 1 <= mc+m <= kGdpVgprFoldMaxTokens, with the sum computed
//     in 64-bit so the int addition cannot overflow,
//   - state/k/q/bg must be 16-byte aligned (the kernel moves them as float4;
//     v and out are accessed scalar and need no alignment).
inline bool gdp_vgpr_fold_args_valid(
    const float* state,
    const float* k,
    const float* v,
    const float* q,
    const float* bg,
    const float* out,
    int mc, int m) noexcept {
    if (state == nullptr || k == nullptr || v == nullptr || q == nullptr ||
        bg == nullptr) {
        return false;
    }
    if (m > 0 && out == nullptr) {
        return false;
    }
    if (mc < 0 || m < 0) {
        return false;
    }
    const int64_t total = static_cast<int64_t>(mc) + static_cast<int64_t>(m);
    if (total <= 0 || total > kGdpVgprFoldMaxTokens) {
        return false;
    }
    constexpr uintptr_t kAlignMask = uintptr_t(15);
    if ((reinterpret_cast<uintptr_t>(state) & kAlignMask) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(k) & kAlignMask) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q) & kAlignMask) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(bg) & kAlignMask) != 0) return false;
    return true;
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
//   out:   [m][24][64]        (t-mc, h, cg*16+col); may be nullptr when m==0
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
// Host launcher declaration
// ============================================================================
// Graph-safe: stream parameter, no device sync, zero heap allocation.
// Returns true if the HIP kernel was launched; false if the toggle is off,
// the arguments violate gdp_vgpr_fold_args_valid, or the build is non-HIP
// (CUDA fallback: caller uses the existing launch_gdp_recurrence_h3 path
// instead).
//
// The __global__ kernel itself is defined ONLY in
// csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu (single-TU launcher contract,
// repo AGENTS.md invariant 2); this header deliberately contains no device
// code so including it from additional HIP TUs is link-safe.
//
//   state: [24][4][16][128] FP32 committed GDP state (in/out)
//   k:     [mc+m][24][3][128] FP32 Householder keys (unit L2 norm)
//   v:     [mc+m][24][3][64]  FP32 Householder values
//   q:     [mc+m][24][128]    FP32 queries (L2-normalized, x 1/sqrt(128))
//   bg:    [mc+m][24][4]      FP32 {beta0,beta1,beta2,g_linear} per (t,h)
//   out:   [m][24][64]        FP32 outputs for the m speculative tokens;
//                             may be nullptr when m == 0 (commit-only launch)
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
// test links without the .cu. Always returns false (no GPU available); the
// argument contract itself is tested via gdp_vgpr_fold_args_valid above.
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
