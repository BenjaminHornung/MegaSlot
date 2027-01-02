// Wave-136-C: B=4 GDP-32L Launch Collapse audit + M=9..16 decay/beta full-occupancy dispatch
// (NEFON_B4_GDP_LAUNCH_COLLAPSE, bool, default "0" = legacy bit-identical).
//
// FORENSIC AUDIT RESULT [C] (nemochonk_engine.cu run_mixer, d_batch_pkt != nullptr, B=4, M in {4,8,12}):
//   gdp_decode_fused_h3_batch_parallel_kernel ALREADY fuses, inline, with ZERO separate launches:
//     - g      = -exp(A_log[h]) * softplus(decay_raw[m][h] + dt_bias[h])   (nemochonk_kernels.cu:6839-6840)
//     - beta_s = sigmoid(beta_raw[m][h*R + r])                              (nemochonk_kernels.cu:6854)
//     - z-gate SiLU * RMSNorm(o_norm) epilogue                              (nemochonk_kernels.cu:6956-6967)
//   launch_gdp_compute_gates / launch_gdp_mamba2_gate_and_norm / launch_wht128_quant are NEVER called on
//   this path. NEFON_GDP_WO_FUSED_I8 requires M >= 256 && d_batch_pkt == nullptr (prefill-only) and is
//   irrelevant to decode. The "96-288 redundant launches/step" hypothesis is REFUTED [C].
//
//   Per GDP layer-pass the live launch sequence is exactly:
//     [1] QKV+z-gate 4-out EXL3 multi (W86 opt) ............ 1 launch
//     [2] decay+beta BF16 pair GEMV ....................... 1 launch   <-- THIS HEADER'S TARGET
//     [3] gdp_decode_fused_h3_batch_parallel_kernel ....... 1 launch   (sibling W136-A owns its body)
//     [4] gdp_wo EXL3 (N=3072,K=1536) ..................... M<=8: 1 launch (fused split-K decode)
//                                                       M=9..12: 3 launches (wht128_in staging -> DRAM
//                                                                -> split-K k_grid=8 -> reduce); NOT
//                                                                0-ULP-collapsible (fused path uses
//                                                                k_grid=6 => different partial sums)
//
//   => 0 launches are collapsible under 0-ULP without editing the H3 kernel body. The ONE real,
//      0-ULP-provable cliff AROUND fused_h3 is [2] at M=9..12 (the B=4 m=3 pass, M=12):
//      launch_bf16_linear_pair -> launch_bf16_linear_pair_direct_small_n ->
//      bf16_linear_direct_small_n_pair_kernel<NT, BM=4, NTILE=3><<<3, 256>>>  =>  THREE CTAs on 96 CUs
//      (3.1 % occupancy). Each CTA streams all 96 x 3072 BF16 weights (576 KiB) for its 4 rows;
//      per-element arithmetic is a pure per-(m, n) 8-lane FMA chain + 8-lane shuffle butterfly that
//      is INDEPENDENT of the CTA decomposition. A 64-thread, dim3(ceil(N_tot/8), M) grid
//      (144 CTAs at M=12, N_tot=96) reproduces every output float BIT-FOR-BIT (0-ULP) while reading
//      the same 576 KiB of weights exactly once from DRAM (L2-resident re-reads for M>8).
//
// This header is pure C++20 (no CUDA/HIP): eligibility + telemetry + the exact reference arithmetic
// used by the CPU oracle (test_w136_c_gdp_launch_collapse_cpu.cpp). The HIP kernel in
// nemochonk_quant.cu (w136c_bf16_pair_fullocc_kernel) mirrors ref_lane_dot() below verbatim.
//
// ---- Wave-143-C: opt-in d_early_stop (NEFON_B4_GDP_FULLOCC_EARLY_STOP, default "0") --------------
// Wave-141 live soak: b4_gdp_launch_collapse_fallbacks = 220,880, all from the two structural gates
// (M in {4,8} -> MTooSmall, M=12 -> EarlyStop because active_v4_early_stop_ is non-null on every V4
// micro pass). The M<=8 passes keep the 96-CTA bf16_gemv_pair_splitk_kernel (do NOT widen the window:
// that path is already full-occupancy). The M=12 pass, however, only needs the M>8 kernel to honour
// the same scalar early-exit the M<=8 kernel already honours: MEGA_EARLY_EXIT_IF_STOPPED() at the
// kernel top, i.e. "flag set -> store nothing". With early_stop_optin = 1 the decision stays eligible
// and records masked_store = 1 so the dispatcher launches
// w143c_bf16_pair_fullocc_early_stop_kernel (nemochonk_kernels.cu), the bit-identical twin of
// w136c_bf16_pair_fullocc_kernel plus that one predicated exit. flag == 0 => 0-ULP by construction.
#pragma once

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "env_compat.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || \
    defined(__HIP_DEVICE_COMPILE__) || defined(__HCC__)
#define W136C_HD __host__ __device__
#else
#define W136C_HD
#endif

namespace hf::nemochonk::w136c {

inline constexpr const char* kEnvName = "NEFON_B4_GDP_LAUNCH_COLLAPSE";
// Wave-143-C: opt-in d_early_stop for the M=9..16 kernel (default "0" = legacy EarlyStop rejection).
// Without it the M=12 (V4 m=3) decay+beta pass can never take the 144-CTA path on the v4 micro loop,
// because NEFON_V4_M2_REUSE_M1_TOPK keeps active_v4_early_stop_ non-null there (wave-141 soak:
// b4_gdp_launch_collapse_fallbacks = 220,880, launches_saved = 0).
inline constexpr const char* kEnvEarlyStopName = "NEFON_B4_GDP_FULLOCC_EARLY_STOP";

// W111-A M<=16 split-K window; M<=8 already uses the 96-CTA bf16_gemv_pair_splitk_kernel.
inline constexpr int kFulloccMinM = 9;
inline constexpr int kFulloccMaxM = 16;
inline constexpr int kFulloccKTile = 64;      // BK of bf16_linear_direct_small_n_pair_kernel
inline constexpr int kFulloccRowsPerCta = 8;  // row_loc = tid >> 3 with 64 threads
inline constexpr int kFulloccThreads = 64;    // 8 row_loc x 8 k_lane
inline constexpr int kMaxPairNTot = 128;      // launch_bf16_linear_pair_direct_small_n small-N bound

// ---- telemetry (host-side atomics; /api/stats mirrors) ------------------------------------------
struct LaunchCollapseTelemetry {
    std::atomic<int> enabled{0};                     // 1 iff the flag is ON at first dispatch
    std::atomic<uint64_t> launches_saved{0};         // TRUTHFUL: audit proved 0 collapsible launches
    std::atomic<uint64_t> decay_beta_fullocc_dispatches{0}; // # of [2] launches routed to the 144-CTA kernel
    std::atomic<uint64_t> decay_beta_fullocc_ctas_before{0}; // legacy CTAs summed over those dispatches
    std::atomic<uint64_t> decay_beta_fullocc_ctas_after{0};  // fullocc CTAs summed over those dispatches
    std::atomic<uint64_t> ineligible_fallbacks{0};   // flag ON but shape ineligible -> legacy path

    void reset() noexcept {
        enabled.store(0);
        launches_saved.store(0);
        decay_beta_fullocc_dispatches.store(0);
        decay_beta_fullocc_ctas_before.store(0);
        decay_beta_fullocc_ctas_after.store(0);
        ineligible_fallbacks.store(0);
    }
};

[[nodiscard]] inline LaunchCollapseTelemetry& telemetry() noexcept {
    static LaunchCollapseTelemetry t;
    return t;
}

// Flag parser with the engine's resolve_bool_env semantics ("1/on/true/yes" -> true, "0/off/false/no"
// -> false, otherwise atoi != 0; null/empty -> false). Pure, exposed for the CPU oracle.
[[nodiscard]] inline bool parse_flag(const char* s) noexcept {
    if (!s || !s[0]) return false;
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "0" || low == "off" || low == "false" || low == "no") return false;
    if (low == "1" || low == "on" || low == "true" || low == "yes") return true;
    return std::atoi(s) != 0;
}

// Reads MEGASLOT_ prefix first via hf::env::get (env_compat.hpp); resolved once per process.
[[nodiscard]] inline bool enabled() noexcept {
    static const bool on = parse_flag(hf::env::get(kEnvName));
    return on;
}

// Wave-143-C: NEFON_B4_GDP_FULLOCC_EARLY_STOP (bool, default "0" = legacy EarlyStop rejection).
[[nodiscard]] inline bool early_stop_enabled() noexcept {
    static const bool on = parse_flag(hf::env::get(kEnvEarlyStopName));
    return on;
}

namespace detail {
struct FlagMirror {
    FlagMirror() noexcept {
        if (enabled()) telemetry().enabled.store(1);
    }
};
} // namespace detail

// /api/stats snapshot: mirrors the flag into `enabled` on first use (call from the HTTP thread).
[[nodiscard]] inline const LaunchCollapseTelemetry& stats() noexcept {
    static const detail::FlagMirror mirror;
    (void)mirror;
    return telemetry();
}

// ---- eligibility (pure) -------------------------------------------------------------------------
enum class FulloccIneligible : int {
    None = 0,
    FlagOff,
    NotBatchPath,      // d_batch_pkt == nullptr (single-slot / prefill graphs keep the legacy dispatcher)
    MTooSmall,         // M <= 8 already runs the 96-CTA bf16_gemv_pair_splitk_kernel
    MTooLarge,         // M > 16 outside the W111-A window (prefill-style dispatchers)
    NRange,            // N0 <= 0 || N1 <= 0 || N0 + N1 > 128
    KNotTileMultiple,  // K % 64 != 0 (tail handling in the legacy kernel; out of scope)
    EarlyStop,         // d_early_stop != nullptr and the W143-C opt-in kernel is not enabled
    Misaligned,        // W0 / W1 / x not 16 B aligned
    AddToY,            // legacy pair path always uses add_to_y = false
};

struct FulloccEligibilityInput {
    int flag_on = 0;
    int has_batch_pkt = 0;
    int M = 0;
    int N0 = 0;
    int N1 = 0;
    int K = 0;
    int early_stop_nonnull = 0;
    // Wave-143-C: 1 when NEFON_B4_GDP_FULLOCC_EARLY_STOP=1, i.e. the early-stop-capable kernel
    // (w143c_bf16_pair_fullocc_early_stop_kernel) may be dispatched and must be launched with
    // d_early_stop. 0 keeps the legacy "M>8 requires d_early_stop == nullptr" convention.
    int early_stop_optin = 0;
    uintptr_t w0 = 0;
    uintptr_t w1 = 0;
    uintptr_t x = 0;
    int add_to_y = 0;
};

struct FulloccDecision {
    bool eligible = false;
    FulloccIneligible reason = FulloccIneligible::None;
    bool masked_store = false; // Wave-143-C: launch with d_early_stop (early-exit + no store when set)
    int grid_x = 0;           // ceil(N_tot / 8)
    int grid_y = 0;           // M
    int threads = kFulloccThreads;
    int legacy_bm = 4;        // launch_bf16_linear_pair_direct_small_n: BM = 4 for M < 1024
    int legacy_ctas = 0;      // ceil(M / 4)
    int fullocc_ctas = 0;     // grid_x * grid_y
    int launches_before = 1;  // bf16_linear_direct_small_n_pair_kernel
    int launches_after = 1;   // w136c_bf16_pair_fullocc_kernel
};

W136C_HD inline int cdiv_int(int a, int b) noexcept { return (a + b - 1) / b; }

// Pure eligibility. Mirrors the exact preconditions under which the legacy M>8 path reaches
// launch_bf16_linear_pair_direct_small_n -> bf16_linear_direct_small_n_pair_kernel<NT, 4, NTILE>
// (see nemochonk_quant.cu launch_bf16_linear_pair: d_early_stop == nullptr && M > 8 && N_tot <= 128 &&
//  K % 8 == 0 && NEFON_BF16_DIRECT_SMALL_N && 16 B aligned), narrowed to the bit-identical kernel
// contract (K % 64 == 0 so every tile is full and no k_rem tail path is taken).
W136C_HD inline FulloccDecision evaluate_fullocc(const FulloccEligibilityInput& in) noexcept {
    FulloccDecision d;
    const int n_tot = in.N0 + in.N1;
    d.legacy_ctas = (in.M > 0) ? cdiv_int(in.M, d.legacy_bm) : 0;
    d.grid_x = (n_tot > 0) ? cdiv_int(n_tot, kFulloccRowsPerCta) : 0;
    d.grid_y = (in.M > 0) ? in.M : 0;
    d.fullocc_ctas = d.grid_x * d.grid_y;
    auto fail = [&](FulloccIneligible r) noexcept { d.eligible = false; d.reason = r; return d; };
    if (!in.flag_on) return fail(FulloccIneligible::FlagOff);
    if (!in.has_batch_pkt) return fail(FulloccIneligible::NotBatchPath);
    if (in.M < kFulloccMinM) return fail(FulloccIneligible::MTooSmall);
    if (in.M > kFulloccMaxM) return fail(FulloccIneligible::MTooLarge);
    if (in.N0 <= 0 || in.N1 <= 0 || n_tot > kMaxPairNTot) return fail(FulloccIneligible::NRange);
    if (in.K <= 0 || (in.K % kFulloccKTile) != 0) return fail(FulloccIneligible::KNotTileMultiple);
    if (in.early_stop_nonnull && !in.early_stop_optin) return fail(FulloccIneligible::EarlyStop);
    if ((in.w0 & 15u) != 0u || (in.w1 & 15u) != 0u || (in.x & 15u) != 0u) return fail(FulloccIneligible::Misaligned);
    if (in.add_to_y) return fail(FulloccIneligible::AddToY);
    d.eligible = true;
    d.reason = FulloccIneligible::None;
    d.masked_store = (in.early_stop_nonnull != 0);
    return d;
}

// Truthful per-step accounting for /api/stats (host, after the dispatch decision).
struct LaunchAccounting {
    uint64_t launches_saved = 0;       // audit: 0 (no 0-ULP-collapsible launch around fused_h3)
    uint64_t fullocc_dispatches = 0;   // +1 per eligible [2] dispatch
    uint64_t ctas_before = 0;
    uint64_t ctas_after = 0;
    uint64_t fallbacks = 0;            // flag ON, ineligible
};

W136C_HD inline LaunchAccounting account_dispatch(const FulloccDecision& d) noexcept {
    LaunchAccounting a;
    if (d.eligible) {
        a.fullocc_dispatches = 1;
        a.ctas_before = static_cast<uint64_t>(d.legacy_ctas);
        a.ctas_after = static_cast<uint64_t>(d.fullocc_ctas);
        a.launches_saved = static_cast<uint64_t>(d.launches_before - d.launches_after); // == 0
    } else if (d.reason != FulloccIneligible::FlagOff && d.reason != FulloccIneligible::None) {
        a.fallbacks = 1;
    }
    return a;
}

inline void record_dispatch(const FulloccDecision& d) noexcept {
    const LaunchAccounting a = account_dispatch(d);
    LaunchCollapseTelemetry& t = telemetry();
    if (a.fullocc_dispatches) {
        t.decay_beta_fullocc_dispatches.fetch_add(a.fullocc_dispatches, std::memory_order_relaxed);
        t.decay_beta_fullocc_ctas_before.fetch_add(a.ctas_before, std::memory_order_relaxed);
        t.decay_beta_fullocc_ctas_after.fetch_add(a.ctas_after, std::memory_order_relaxed);
    }
    t.launches_saved.fetch_add(a.launches_saved, std::memory_order_relaxed);
    if (a.fallbacks) t.ineligible_fallbacks.fetch_add(a.fallbacks, std::memory_order_relaxed);
}

// ---- exact reference arithmetic (HOST-ONLY CPU oracle; the HIP kernel mirrors this verbatim) ------------
// BF16 (bits<<16) -> FP32 is exact. One k_lane (8 consecutive k) of one (m, g_row) output:
//   per 64-k tile: s = fmaf(w0,x0, w1*x1); s = fmaf(w2,x2,s); ...; s = fmaf(w7,x7,s); acc += s
//   (plain FP32 add). This is bf16_linear_direct_small_n_pair_kernel lines "float s = fmaf(w0, xa.x,
//   w1 * xa.y); ... acc[ni][mb] += s;" and is identical in the fullocc kernel (BM=1, direct x loads).
// Compile the oracle with -ffp-contract=off so `w1 * x8[1]` stays a plain multiply.
inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float ref_lane_dot(const uint16_t* __restrict w_row, const float* __restrict x_row,
                          int k_lane, int K) noexcept {
    float acc = 0.0f;
    const int k_off = k_lane << 3;
    for (int k0 = 0; k0 < K; k0 += kFulloccKTile) {
        const uint16_t* w8 = w_row + k0 + k_off;
        const float* x8 = x_row + k0 + k_off;
        const float w0 = bf16_bits_to_f32(w8[0]);
        const float w1 = bf16_bits_to_f32(w8[1]);
        const float w2 = bf16_bits_to_f32(w8[2]);
        const float w3 = bf16_bits_to_f32(w8[3]);
        const float w4 = bf16_bits_to_f32(w8[4]);
        const float w5 = bf16_bits_to_f32(w8[5]);
        const float w6 = bf16_bits_to_f32(w8[6]);
        const float w7 = bf16_bits_to_f32(w8[7]);
        float s = std::fmaf(w0, x8[0], w1 * x8[1]);
        s = std::fmaf(w2, x8[2], s);
        s = std::fmaf(w3, x8[3], s);
        s = std::fmaf(w4, x8[4], s);
        s = std::fmaf(w5, x8[5], s);
        s = std::fmaf(w6, x8[6], s);
        s = std::fmaf(w7, x8[7], s);
        acc += s;
    }
    return acc;
}

// __shfl_down_sync(0xFFFFFFFF, v, off) for off = 4, 2, 1 as observed by k_lane 0 of an 8-lane group:
//   v0 = (a0 + a4) ; v0 += (a2 + a6) ; v0 += ((a1 + a5) + (a3 + a7))   -- left-to-right FP32 adds.
inline float ref_lane_butterfly(const float a[8]) noexcept {
    float v = a[0];
    v += a[0 + 4];
    v += a[2] + a[6];
    v += (a[1] + a[5]) + (a[3] + a[7]);
    return v;
}

// One legacy output element y[m][g_row]: lane dots -> butterfly. `lane_out` may be null.
inline float ref_output_element(const uint16_t* __restrict w_row, const float* __restrict x_row,
                                         int K, float* lane_out) noexcept {
    float lane[8];
    for (int l = 0; l < 8; ++l) {
        lane[l] = ref_lane_dot(w_row, x_row, l, K);
        if (lane_out) lane_out[l] = lane[l];
    }
    return ref_lane_butterfly(lane);
}

// Legacy CTA/thread index mapping (bf16_linear_direct_small_n_pair_kernel<NT, BM=4, NTILE>):
//   cta = m0 / 4 ; tid -> row_loc = tid >> 3, k_lane = tid & 7 ; g_row = ni * 32 + row_loc ; m = m0 + mb.
// Returns true if (tid, ni, mb) writes y[m][g_row] (k_lane == 0, g_row < N_tot, mb < m_cnt).
struct LegacyIndex {
    int m = 0;
    int g_row = 0;
    bool writes = false;
};
W136C_HD inline LegacyIndex legacy_index(int cta, int tid, int ni, int mb, int M, int n_tot) noexcept {
    LegacyIndex ix;
    const int m0 = cta * 4;
    const int m_cnt = (4 < M - m0) ? 4 : (M - m0);
    const int row_loc = tid >> 3;
    const int k_lane = tid & 7;
    ix.m = m0 + mb;
    ix.g_row = ni * 32 + row_loc;
    ix.writes = (k_lane == 0) && (ix.g_row < n_tot) && (mb < m_cnt) && (m_cnt > 0);
    return ix;
}

// Fullocc CTA/thread index mapping (w136c_bf16_pair_fullocc_kernel<NT>):
//   m = blockIdx.y ; g_row = blockIdx.x * 8 + (tid >> 3) ; writes iff (tid & 7) == 0 && g_row < N_tot.
W136C_HD inline LegacyIndex fullocc_index(int bx, int by, int tid, int n_tot) noexcept {
    LegacyIndex ix;
    ix.m = by;
    ix.g_row = bx * kFulloccRowsPerCta + (tid >> 3);
    ix.writes = ((tid & 7) == 0) && (ix.g_row < n_tot);
    return ix;
}

} // namespace hf::nemochonk::w136c

#undef W136C_HD
