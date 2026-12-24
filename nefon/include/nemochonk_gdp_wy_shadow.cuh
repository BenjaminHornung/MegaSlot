#pragma once

// W3B-BlockWY-GDP: Rank-3 Block-WY GDP-H3 2-Slot Shadow Buffer
//
// Replaces Core v6's (verify_k_max + 1)-slot GDP-H3 state ring (7 slots = 211.31 MiB
// at K=6; 11 slots = 332.06 MiB at K=10) with exactly 2 state slots (S_committed +
// S_shadow = 60.38 MiB) plus tiny per-layer FP64 Block-WY triangular scratch (<= 1.5 MiB).
//
// Exact 2-Slot Shadow Protocol (a = committed verified tokens out of M, a in {0..M}):
//   Verify (M <= 11): Reads S_committed READ-ONLY (never mutates S_committed!),
//     computes exact per-token outputs O_0..O_{M-1} and rank-3M UT/Block-WY factors
//     (Kn, Qn, W, U, DV, T_wy_f64, G_cum_f64, alpha_cum_f64, beta_f64) using FP64
//     for the tiny <= 33x33 algebra, and writes S_M (and conv_M) into S_shadow.
//   Commit(a):
//     a == 0     : NO-OP (0 writes, S_committed bit-exact untouched).
//     a == M     : O(1) pointer swap S_committed <-> S_shadow (0 bytes copied).
//     1 <= a < M : 1-pass exact prefix-3a Block-WY update from S_committed (RO)
//                  into S_shadow (using DV[0:3a], Kn[0:3a], G_cum_f64[0:3a] matching
//                  T_wy[0:3a, 0:3a] verbatim), exact conv window shift, then swap.
//
// Mapping to Core v6 NemoChonkEngine::verify_draft_tokens (n_acc in {0..K}, M = K + 1):
//   pending_token toks[0] is always committed together with n_acc drafts toks[1..n_acc],
//   so a = n_acc + 1 in {1..M}; abort/cancel maps to a = 0.
//
// Feature gate: MEGASLOT_GDP_WY_SHADOW > NEFON_GDP_WY_SHADOW (default 0, opt-in until
// silicon-gated). All GPU kernels are Wave32-safe (width=32), CTA-uniform barrier safe,
// non-cooperative, and HIP-graph-safe (indirect d_committed_idx ping-pong).

#include "env_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__) || defined(HF_GDP_WY_SHADOW_WITH_GPU)
#define HF_GDP_WY_SHADOW_HAS_GPU 1
#if (defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)) && !defined(__CUDACC__)
#include <hip/hip_runtime.h>
using GdpWyShadowStream_t = hipStream_t;
#else
#include <cuda_runtime.h>
using GdpWyShadowStream_t = cudaStream_t;
#endif
#else
#define HF_GDP_WY_SHADOW_HAS_GPU 0
#endif

namespace hf {
namespace nemochonk {

// Core v6 exact GDP-H3 architecture constants (verified against
// nemochonk_longctx_4m_controller.hpp and nemochonk_kernels.cu).
inline constexpr int    kGdpWyShadowNumLayers            = 32;
inline constexpr int    kGdpWyShadowHQk                  = 24;
inline constexpr int    kGdpWyShadowHV                   = 24;
inline constexpr int    kGdpWyShadowDk                   = 128;
inline constexpr int    kGdpWyShadowDv                   = 64;
inline constexpr int    kGdpWyShadowR                    = 3;
inline constexpr int    kGdpWyShadowConvK                = 4;
inline constexpr int    kGdpWyShadowConvStateLen         = kGdpWyShadowConvK - 1; // 3
inline constexpr int    kGdpWyShadowQDim                 = kGdpWyShadowHQk * kGdpWyShadowDk; // 3072
inline constexpr int    kGdpWyShadowKDim                 = kGdpWyShadowHQk * kGdpWyShadowR * kGdpWyShadowDk; // 9216
inline constexpr int    kGdpWyShadowVDim                 = kGdpWyShadowHV * kGdpWyShadowR * kGdpWyShadowDv; // 4608
inline constexpr int    kGdpWyShadowC                    = kGdpWyShadowQDim + kGdpWyShadowKDim + kGdpWyShadowVDim; // 16896
inline constexpr int    kGdpWyShadowMaxM                 = 17; // K=16 => M=K+1=17 (InfGram/CLM long chain)
inline constexpr int    kGdpWyShadowMaxK                 = kGdpWyShadowMaxM - 1; // 16
inline constexpr int    kGdpWyShadowMaxRank              = kGdpWyShadowMaxM * kGdpWyShadowR; // 51 < 64
// Prep kernel now computes T_wy directly in global T_wy_f64_buf (LDS = 49,120 B = 47.97 KiB <= 48 KiB, incl. alignas(16) padding on s_a_row/s_G/s_b).
inline constexpr int    kGdpWyShadowPrepLdsSafeMaxM      = 17;
inline constexpr int    kGdpWyShadowSlots                = 2;
inline constexpr size_t kGdpWyShadowSsmBytesPerSlot      =
    size_t(kGdpWyShadowNumLayers) * size_t(kGdpWyShadowHV) *
    size_t(kGdpWyShadowDv) * size_t(kGdpWyShadowDk) * sizeof(float); // 25,165,824 B (24.000 MiB)
inline constexpr size_t kGdpWyShadowConvBytesPerSlot     =
    size_t(kGdpWyShadowNumLayers) * size_t(kGdpWyShadowC) *
    size_t(kGdpWyShadowConvStateLen) * sizeof(float); // 6,488,064 B (6.1875 MiB)
inline constexpr size_t kGdpWyShadowStateBytesPerSlot    =
    kGdpWyShadowSsmBytesPerSlot + kGdpWyShadowConvBytesPerSlot; // 31,653,888 B (30.1875 MiB)
inline constexpr size_t kGdpWyShadowPerLayerScratchCapBytes = size_t(2560) * 1024ULL; // 2.500 MiB (M=17 => 2.192 MiB)
inline constexpr float  kGdpWyShadowInvSqrtDk            = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr float  kGdpWyShadowNormEps              = 1e-6f;

// ============================================================================
// Feature Gate (MEGASLOT_GDP_WY_SHADOW > NEFON_GDP_WY_SHADOW, default 0)
// ============================================================================

inline bool parse_gdp_wy_shadow_env(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    const char c = s[0];
    return c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T';
}

inline bool gdp_wy_shadow_enabled() noexcept {
    return parse_gdp_wy_shadow_env(hf::env::get("NEFON_GDP_WY_SHADOW"));
}

// ============================================================================
// Alignment & Exact Layout Helpers
// ============================================================================

inline constexpr size_t gdp_wy_align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// Per-layer Block-WY scratch layout (reused across layers in streaming mode,
// strictly <= 1.5 MiB even at K=10, M=11, N=33, H_V=24, DK=128, DV=64!).
// U and DV share the same allocation (U_dv): Verify stage 1 writes U, stage 2
// converts U -> DV = U - W * S_0^T in-place for exact prefix-3a commit!
struct GdpWyShadowLayerLayout {
    int max_m = 0;
    int max_rank = 0;
    int h_v = 0;
    int dk = 0;
    int dv = 0;
    int r = 0;
    size_t off_kn_f32 = 0;
    size_t off_w_f32 = 0;
    size_t off_u_dv_f32 = 0;
    size_t off_qn_f32 = 0;
    size_t off_t_wy_f64 = 0;
    size_t off_g_cum_f64 = 0;
    size_t off_alpha_cum_f64 = 0;
    size_t off_beta_f64 = 0;
    size_t total_bytes = 0;
};

inline constexpr GdpWyShadowLayerLayout compute_gdp_wy_shadow_layer_layout(
    int max_m = kGdpWyShadowMaxM,
    int h_v = kGdpWyShadowHV,
    int dk = kGdpWyShadowDk,
    int dv = kGdpWyShadowDv,
    int r = kGdpWyShadowR) noexcept
{
    GdpWyShadowLayerLayout lay{};
    if (max_m <= 0 || h_v <= 0 || dk <= 0 || dv <= 0 || r <= 0) return lay;
    lay.max_m = max_m;
    lay.max_rank = max_m * r;
    lay.h_v = h_v;
    lay.dk = dk;
    lay.dv = dv;
    lay.r = r;

    const size_t hv = size_t(h_v);
    const size_t n = size_t(lay.max_rank);
    const size_t m = size_t(max_m);
    size_t off = 0;
    lay.off_kn_f32 = off;        off += gdp_wy_align256(hv * n * size_t(dk) * sizeof(float));
    lay.off_w_f32 = off;         off += gdp_wy_align256(hv * n * size_t(dk) * sizeof(float));
    lay.off_u_dv_f32 = off;      off += gdp_wy_align256(hv * n * size_t(dv) * sizeof(float));
    lay.off_qn_f32 = off;        off += gdp_wy_align256(hv * m * size_t(dk) * sizeof(float));
    lay.off_t_wy_f64 = off;      off += gdp_wy_align256(hv * n * n * sizeof(double));
    lay.off_g_cum_f64 = off;     off += gdp_wy_align256(hv * n * sizeof(double));
    lay.off_alpha_cum_f64 = off; off += gdp_wy_align256(hv * m * sizeof(double));
    lay.off_beta_f64 = off;      off += gdp_wy_align256(hv * n * sizeof(double));
    lay.total_bytes = off;
    return lay;
}

// Compact per-layer factor cache for 1-pass partial-acceptance commit across all
// 32 layers with ZERO trunk replay (stores only Kn, DV, G_cum_f64; no W/U/Qn/T needed
// once DV = U - W * S_0^T is materialized during Verify!).
struct GdpWyShadowCommitCacheLayout {
    int max_m = 0;
    int max_rank = 0;
    int h_v = 0;
    int dk = 0;
    int dv = 0;
    size_t off_kn_f32 = 0;
    size_t off_dv_f32 = 0;
    size_t off_g_cum_f64 = 0;
    size_t per_layer_bytes = 0;
    size_t total_bytes = 0;
};

inline constexpr GdpWyShadowCommitCacheLayout compute_gdp_wy_shadow_commit_cache_layout(
    int max_m = kGdpWyShadowMaxM,
    int num_layers = kGdpWyShadowNumLayers,
    int h_v = kGdpWyShadowHV,
    int dk = kGdpWyShadowDk,
    int dv = kGdpWyShadowDv,
    int r = kGdpWyShadowR) noexcept
{
    GdpWyShadowCommitCacheLayout lay{};
    if (max_m <= 0 || num_layers <= 0 || h_v <= 0 || dk <= 0 || dv <= 0 || r <= 0) return lay;
    lay.max_m = max_m;
    lay.max_rank = max_m * r;
    lay.h_v = h_v;
    lay.dk = dk;
    lay.dv = dv;
    const size_t hv = size_t(h_v);
    const size_t n = size_t(lay.max_rank);
    size_t off = 0;
    lay.off_kn_f32 = off;    off += gdp_wy_align256(hv * n * size_t(dk) * sizeof(float));
    lay.off_dv_f32 = off;    off += gdp_wy_align256(hv * n * size_t(dv) * sizeof(float));
    lay.off_g_cum_f64 = off; off += gdp_wy_align256(hv * n * sizeof(double));
    lay.per_layer_bytes = off;
    lay.total_bytes = off * size_t(num_layers);
    return lay;
}

// ============================================================================
// Exact VRAM Budget Helper
// ============================================================================

struct GdpWyShadowVramBudget {
    int verify_k_max = 0;
    int max_m = 0;                         // verify_k_max + 1
    int ring_slots = 0;                    // verify_k_max + 1
    int shadow_slots = kGdpWyShadowSlots;  // 2
    size_t state_bytes_per_slot = 0;
    size_t ring_bytes = 0;                 // (K + 1) * state_bytes_per_slot
    size_t shadow_2slot_bytes = 0;         // 2 * state_bytes_per_slot (60.375 MiB)
    size_t wy_per_layer_scratch_bytes = 0; // <= 1.500 MiB (reused across layers)
    size_t commit_cache_all_layers_bytes = 0; // 32L (Kn, DV, G_cum_f64) for 0-replay partial commit
    size_t qkv_raw_hist_all_layers_bytes = 0; // 32L M*C*4 raw conv window for 0-replay conv partial commit
    // Signed deltas: negative = VRAM saved!
    int64_t state_only_delta_bytes = 0;       // shadow_2slot - ring (-150.94 MiB @ K=6, -271.69 MiB @ K=10)
    int64_t net_streaming_delta_bytes = 0;    // state_only + wy_per_layer_scratch
    int64_t net_full_cached_delta_bytes = 0;  // state_only + wy_1L + commit_cache_32L + qkv_raw_hist_32L
    double ring_mib = 0.0;
    double shadow_2slot_mib = 0.0;
    double wy_per_layer_scratch_mib = 0.0;
    double commit_cache_all_layers_mib = 0.0;
    double qkv_raw_hist_all_layers_mib = 0.0;
    double state_only_delta_mib = 0.0;
    double net_streaming_delta_mib = 0.0;
    double net_full_cached_delta_mib = 0.0;
    bool scratch_within_cap = false;       // wy_per_layer_scratch_bytes <= 1.5 MiB
};

inline constexpr GdpWyShadowVramBudget compute_gdp_wy_shadow_vram_savings(
    int verify_k_max,
    size_t state_bytes_per_slot = kGdpWyShadowStateBytesPerSlot,
    int num_layers = kGdpWyShadowNumLayers,
    int h_v = kGdpWyShadowHV,
    int dk = kGdpWyShadowDk,
    int dv = kGdpWyShadowDv,
    int r = kGdpWyShadowR,
    int conv_c = kGdpWyShadowC) noexcept
{
    GdpWyShadowVramBudget b{};
    if (verify_k_max < 0) verify_k_max = 0;
    b.verify_k_max = verify_k_max;
    b.max_m = verify_k_max + 1;
    b.ring_slots = b.max_m;
    b.shadow_slots = kGdpWyShadowSlots;
    b.state_bytes_per_slot = state_bytes_per_slot;
    b.ring_bytes = size_t(b.ring_slots) * state_bytes_per_slot;
    b.shadow_2slot_bytes = size_t(b.shadow_slots) * state_bytes_per_slot;

    const GdpWyShadowLayerLayout lay = compute_gdp_wy_shadow_layer_layout(b.max_m, h_v, dk, dv, r);
    const GdpWyShadowCommitCacheLayout cc =
        compute_gdp_wy_shadow_commit_cache_layout(b.max_m, num_layers, h_v, dk, dv, r);
    b.wy_per_layer_scratch_bytes = lay.total_bytes;
    b.commit_cache_all_layers_bytes = cc.total_bytes;
    b.qkv_raw_hist_all_layers_bytes =
        size_t(num_layers > 0 ? num_layers : 0) *
        gdp_wy_align256(size_t(b.max_m) * size_t(conv_c > 0 ? conv_c : 0) * sizeof(float));

    b.state_only_delta_bytes =
        int64_t(b.shadow_2slot_bytes) - int64_t(b.ring_bytes);
    b.net_streaming_delta_bytes =
        b.state_only_delta_bytes + int64_t(b.wy_per_layer_scratch_bytes);
    b.net_full_cached_delta_bytes =
        b.state_only_delta_bytes + int64_t(b.wy_per_layer_scratch_bytes) +
        int64_t(b.commit_cache_all_layers_bytes) + int64_t(b.qkv_raw_hist_all_layers_bytes);

    constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
    b.ring_mib = double(b.ring_bytes) * kInvMiB;
    b.shadow_2slot_mib = double(b.shadow_2slot_bytes) * kInvMiB;
    b.wy_per_layer_scratch_mib = double(b.wy_per_layer_scratch_bytes) * kInvMiB;
    b.commit_cache_all_layers_mib = double(b.commit_cache_all_layers_bytes) * kInvMiB;
    b.qkv_raw_hist_all_layers_mib = double(b.qkv_raw_hist_all_layers_bytes) * kInvMiB;
    b.state_only_delta_mib = double(b.state_only_delta_bytes) * kInvMiB;
    b.net_streaming_delta_mib = double(b.net_streaming_delta_bytes) * kInvMiB;
    b.net_full_cached_delta_mib = double(b.net_full_cached_delta_bytes) * kInvMiB;
    b.scratch_within_cap = (b.wy_per_layer_scratch_bytes <= kGdpWyShadowPerLayerScratchCapBytes);
    return b;
}

static_assert(compute_gdp_wy_shadow_vram_savings(6).state_only_delta_bytes ==
                  -5LL * int64_t(kGdpWyShadowStateBytesPerSlot),
              "K=6 state-only savings must equal -5 slots (-150.9375 MiB)");
static_assert(compute_gdp_wy_shadow_vram_savings(10).state_only_delta_bytes ==
                  -9LL * int64_t(kGdpWyShadowStateBytesPerSlot),
              "K=10 state-only savings must equal -9 slots (-271.6875 MiB)");
static_assert(compute_gdp_wy_shadow_vram_savings(10).scratch_within_cap,
              "K=10 per-layer WY scratch must fit within 2.5 MiB");
static_assert(compute_gdp_wy_shadow_vram_savings(16).state_only_delta_bytes ==
                  -15LL * int64_t(kGdpWyShadowStateBytesPerSlot),
              "K=16 state-only savings must equal -15 slots (-452.8125 MiB)");
static_assert(compute_gdp_wy_shadow_vram_savings(16).scratch_within_cap,
              "K=16 per-layer WY scratch must fit within 2.5 MiB");

// ============================================================================
// Portable Scalar Activation Helpers (exact match to nemochonk_kernels.cu)
// ============================================================================

inline float gdp_wy_shadow_sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

inline float gdp_wy_shadow_silu_safe(float x) noexcept {
    return x * gdp_wy_shadow_sigmoid_safe(x);
}

inline float gdp_wy_shadow_softplus_safe(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

// ============================================================================
// Host FP64-Algebra Reference (used by CPU + ASan/UBSan verification suite)
// Mirrors the exact GPU kernels verbatim: FP32 inputs/outputs/states, FP64 on
// the tiny <= 33x33 triangular Block-WY algebra, strictly read-only S_committed.
// ============================================================================

struct GdpWyShadowHostLayerCache {
    int m = 0;
    int h_qk = 0;
    int h_v = 0;
    int dk = 0;
    int dv = 0;
    int r = 0;
    int conv_k = 0;
    int c_dim = 0;
    int base_slot = 0;
    std::vector<float> kn_f32;        // [H_V, N, DK]
    std::vector<float> qn_f32;        // [H_V, M, DK]
    std::vector<float> w_f32;         // [H_V, N, DK]
    std::vector<float> u_f32;         // [H_V, N, DV]
    std::vector<float> dv_f32;        // [H_V, N, DV]
    std::vector<double> t_wy_f64;     // [H_V, N, N] (unit lower-triangular UT inverse)
    std::vector<double> g_cum_f64;    // [H_V, N]    (cumulative log-decay <= 0)
    std::vector<double> alpha_cum_f64;// [H_V, M]    (exp(g_cum[3m+2]))
    std::vector<double> beta_f64;     // [H_V, N]
    std::vector<float> qkv_raw_hist;  // [M, C] (optional, for conv partial rollback)
};

// Verify phase (host mirror):
//   - Reads ssm_slots[committed_idx] (and conv_slots[committed_idx] if conv_w != nullptr) READ-ONLY.
//   - Writes ssm_slots[committed_idx ^ 1] = S_M (and conv_slots[committed_idx ^ 1] = conv_M).
//   - Writes out_f32[M, H_V, DV] and populates cache.
inline void gdp_wy_shadow_host_verify_layer(
    const float* qkv_in,            // [M, C] (raw if conv_w != nullptr, else convolved)
    const float* conv_w,            // [C, conv_k] or nullptr
    float* const conv_slots[2],     // each [C, conv_k-1] or nullptr if conv_w == nullptr
    const float* g_or_decay_raw,    // [M, H_V] (raw decay if a_log != nullptr, else log-decay g <= 0)
    const float* beta_or_raw,       // [M, H_V, R] (raw logits if a_log != nullptr, else sigmoid beta)
    const float* a_log,             // [H_V] or nullptr (precomputed g/beta mode)
    const float* dt_bias,           // [H_V] or nullptr
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* const ssm_slots[2],      // each [H_V, DV, DK]
    int committed_idx,              // 0 or 1 (NOT modified by verify!)
    float* out_f32,                 // [M, H_V, DV]
    int M, int H_QK, int H_V, int DK, int DV, int R, int conv_k,
    GdpWyShadowHostLayerCache& cache)
{
    const int src_slot = committed_idx & 1;
    const int dst_slot = src_slot ^ 1;
    const int N = M * R;
    const size_t q_dim = size_t(H_QK) * size_t(DK);
    const size_t k_dim = size_t(H_QK) * size_t(R) * size_t(DK);
    const size_t v_dim = size_t(H_V) * size_t(R) * size_t(DV);
    const size_t C = q_dim + k_dim + v_dim;
    const int conv_state_len = (conv_k > 1) ? (conv_k - 1) : 0;
    const float inv_sqrt_dk = 1.0f / std::sqrt(float(DK));

    cache.m = M;
    cache.h_qk = H_QK;
    cache.h_v = H_V;
    cache.dk = DK;
    cache.dv = DV;
    cache.r = R;
    cache.conv_k = conv_k;
    cache.c_dim = int(C);
    cache.base_slot = src_slot;
    cache.kn_f32.assign(size_t(H_V) * size_t(N) * size_t(DK), 0.0f);
    cache.qn_f32.assign(size_t(H_V) * size_t(M) * size_t(DK), 0.0f);
    cache.w_f32.assign(size_t(H_V) * size_t(N) * size_t(DK), 0.0f);
    cache.u_f32.assign(size_t(H_V) * size_t(N) * size_t(DV), 0.0f);
    cache.dv_f32.assign(size_t(H_V) * size_t(N) * size_t(DV), 0.0f);
    cache.t_wy_f64.assign(size_t(H_V) * size_t(N) * size_t(N), 0.0);
    cache.g_cum_f64.assign(size_t(H_V) * size_t(N), 0.0);
    cache.alpha_cum_f64.assign(size_t(H_V) * size_t(M), 0.0);
    cache.beta_f64.assign(size_t(H_V) * size_t(N), 0.0);

    // Optional conv1d + SiLU (strictly reads conv_slots[src_slot], writes conv_slots[dst_slot]).
    std::vector<float> qkv_conv;
    const float* qkv = qkv_in;
    if (conv_w != nullptr && conv_slots != nullptr &&
        conv_slots[src_slot] != nullptr && conv_slots[dst_slot] != nullptr && conv_state_len > 0) {
        cache.qkv_raw_hist.assign(qkv_in, qkv_in + size_t(M) * C);
        qkv_conv.resize(size_t(M) * C);
        const float* c_src = conv_slots[src_slot];
        float* c_dst = conv_slots[dst_slot];
        std::vector<float> hist(static_cast<size_t>(conv_state_len), 0.0f);
        for (size_t c = 0; c < C; ++c) {
            const float* w_c = conv_w + c * size_t(conv_k);
            for (int k = 0; k < conv_state_len; ++k) hist[size_t(k)] = c_src[c * size_t(conv_state_len) + size_t(k)];
            for (int m = 0; m < M; ++m) {
                const float x = qkv_in[size_t(m) * C + c];
                float dot = w_c[conv_k - 1] * x;
                for (int k = 0; k < conv_state_len; ++k) dot = std::fma(w_c[k], hist[size_t(k)], dot);
                qkv_conv[size_t(m) * C + c] = gdp_wy_shadow_silu_safe(dot);
                for (int k = 0; k + 1 < conv_state_len; ++k) hist[size_t(k)] = hist[size_t(k + 1)];
                hist[size_t(conv_state_len - 1)] = x;
            }
            for (int k = 0; k < conv_state_len; ++k) c_dst[c * size_t(conv_state_len) + size_t(k)] = hist[size_t(k)];
        }
        qkv = qkv_conv.data();
    } else {
        cache.qkv_raw_hist.clear();
    }

    const float* S0_all = ssm_slots[src_slot];
    float* SM_all = ssm_slots[dst_slot];

    std::vector<double> AT(size_t(N) * size_t(N), 0.0);
    std::vector<double> a_row(size_t(N), 0.0);
    std::vector<double> v_mat(size_t(N) * size_t(DV), 0.0);
    std::vector<double> W_d(size_t(N) * size_t(DK), 0.0);
    std::vector<double> U_d(size_t(N) * size_t(DV), 0.0);
    std::vector<double> DV_d(size_t(N) * size_t(DV), 0.0);
    std::vector<double> Kn_d(size_t(N) * size_t(DK), 0.0);
    std::vector<double> Qn_d(size_t(M) * size_t(DK), 0.0);
    std::vector<double> G(size_t(N), 0.0);
    std::vector<double> B(size_t(N), 0.0);

    for (int h = 0; h < H_V; ++h) {
        const int h_qk = (h * H_QK) / H_V;
        double g_acc = 0.0;
        for (int m = 0; m < M; ++m) {
            float g_m = g_or_decay_raw[size_t(m) * size_t(H_V) + size_t(h)];
            if (a_log != nullptr) {
                const float raw = g_m + (dt_bias ? dt_bias[h] : 0.0f);
                g_m = -std::exp(a_log[h]) * gdp_wy_shadow_softplus_safe(raw);
                if (has_lower_bound) g_m = std::max(g_m, lower_bound);
                if (decay_shift != 0.0f) g_m = std::min(g_m + decay_shift, 0.0f);
            }
            g_acc += double(g_m);
            cache.alpha_cum_f64[size_t(h) * size_t(M) + size_t(m)] = std::exp(g_acc);
            for (int u = 0; u < R; ++u) {
                const int idx = m * R + u;
                G[size_t(idx)] = g_acc;
                float b_val = beta_or_raw[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)];
                if (a_log != nullptr) b_val = gdp_wy_shadow_sigmoid_safe(b_val);
                B[size_t(idx)] = double(b_val);
                cache.g_cum_f64[size_t(h) * size_t(N) + size_t(idx)] = g_acc;
                cache.beta_f64[size_t(h) * size_t(N) + size_t(idx)] = double(b_val);
            }

            const float* row = qkv + size_t(m) * C;
            // L2-normalize Q_m and scale by 1/sqrt(DK) (matching Core v6 FP32 rsqrtf/eps).
            const float* q_src = row + size_t(h_qk) * size_t(DK);
            float q_sq = 0.0f;
            for (int d = 0; d < DK; ++d) q_sq = std::fma(q_src[d], q_src[d], q_sq);
            const float q_inv = (1.0f / std::sqrt(q_sq + kGdpWyShadowNormEps)) * inv_sqrt_dk;
            for (int d = 0; d < DK; ++d) {
                const float qv = q_src[d] * q_inv;
                cache.qn_f32[(size_t(h) * size_t(M) + size_t(m)) * size_t(DK) + size_t(d)] = qv;
                Qn_d[size_t(m) * size_t(DK) + size_t(d)] = double(qv);
            }
            for (int u = 0; u < R; ++u) {
                const int idx = m * R + u;
                const float* k_src = row + q_dim + (size_t(h_qk) * size_t(R) + size_t(u)) * size_t(DK);
                float k_sq = 0.0f;
                for (int d = 0; d < DK; ++d) k_sq = std::fma(k_src[d], k_src[d], k_sq);
                const float k_inv = 1.0f / std::sqrt(k_sq + kGdpWyShadowNormEps);
                for (int d = 0; d < DK; ++d) {
                    const float kv = k_src[d] * k_inv;
                    cache.kn_f32[(size_t(h) * size_t(N) + size_t(idx)) * size_t(DK) + size_t(d)] = kv;
                    Kn_d[size_t(idx) * size_t(DK) + size_t(d)] = double(kv);
                }
                const float* v_src = row + q_dim + k_dim + (size_t(h) * size_t(R) + size_t(u)) * size_t(DV);
                for (int d = 0; d < DV; ++d) {
                    v_mat[size_t(idx) * size_t(DV) + size_t(d)] = double(v_src[d]);
                }
            }
        }

        // Form unit lower-triangular I + A in FP64.
        std::fill(AT.begin(), AT.end(), 0.0);
        for (int i = 0; i < N; ++i) {
            AT[size_t(i) * size_t(N) + size_t(i)] = 1.0;
            for (int j = 0; j < i; ++j) {
                double dot = 0.0;
                for (int d = 0; d < DK; ++d) {
                    dot += Kn_d[size_t(i) * size_t(DK) + size_t(d)] *
                           Kn_d[size_t(j) * size_t(DK) + size_t(d)];
                }
                AT[size_t(i) * size_t(N) + size_t(j)] =
                    B[size_t(i)] * std::exp(G[size_t(i)] - G[size_t(j)]) * dot;
            }
        }
        // Invert T = (I + A)^{-1} in-place in FP64.
        for (int i = 1; i < N; ++i) {
            for (int j = 0; j < i; ++j) a_row[size_t(j)] = AT[size_t(i) * size_t(N) + size_t(j)];
            for (int j = 0; j < i; ++j) {
                double sum = 0.0;
                for (int k = j; k < i; ++k) sum += a_row[size_t(k)] * AT[size_t(k) * size_t(N) + size_t(j)];
                AT[size_t(i) * size_t(N) + size_t(j)] = -sum;
            }
        }
        std::copy(AT.begin(), AT.end(), cache.t_wy_f64.begin() + std::ptrdiff_t(size_t(h) * size_t(N) * size_t(N)));

        // Compute W and U in FP64.
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < DK; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= i; ++j) {
                    const double sc = AT[size_t(i) * size_t(N) + size_t(j)] * B[size_t(j)] * std::exp(G[size_t(j)]);
                    acc += sc * Kn_d[size_t(j) * size_t(DK) + size_t(d)];
                }
                W_d[size_t(i) * size_t(DK) + size_t(d)] = acc;
                cache.w_f32[(size_t(h) * size_t(N) + size_t(i)) * size_t(DK) + size_t(d)] = float(acc);
            }
            for (int d = 0; d < DV; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= i; ++j) {
                    const double sc = AT[size_t(i) * size_t(N) + size_t(j)] * B[size_t(j)];
                    acc += sc * v_mat[size_t(j) * size_t(DV) + size_t(d)];
                }
                U_d[size_t(i) * size_t(DV) + size_t(d)] = acc;
                cache.u_f32[(size_t(h) * size_t(N) + size_t(i)) * size_t(DV) + size_t(d)] = float(acc);
            }
        }

        // Apply against S0 (READ-ONLY!), compute DV, O_0..O_{M-1}, and write S_M to shadow slot.
        const float* S0_h = S0_all + size_t(h) * size_t(DV) * size_t(DK);
        float* SM_h = SM_all + size_t(h) * size_t(DV) * size_t(DK);
        for (int i = 0; i < N; ++i) {
            for (int r_idx = 0; r_idx < DV; ++r_idx) {
                double ws = 0.0;
                const float* srow = S0_h + size_t(r_idx) * size_t(DK);
                for (int d = 0; d < DK; ++d) ws += W_d[size_t(i) * size_t(DK) + size_t(d)] * double(srow[d]);
                const double dv_val = U_d[size_t(i) * size_t(DV) + size_t(r_idx)] - ws;
                DV_d[size_t(i) * size_t(DV) + size_t(r_idx)] = dv_val;
                cache.dv_f32[(size_t(h) * size_t(N) + size_t(i)) * size_t(DV) + size_t(r_idx)] = float(dv_val);
            }
        }

        // Outputs O_m = exp(G[p_m]) * (S0 * Qn[m]) + sum_{j<=p_m} exp(G[p_m]-G[j]) * (Qn[m]^T Kn[j]) * DV[j].
        for (int m = 0; m < M; ++m) {
            const int p_m = m * R + (R - 1);
            const double gm = G[size_t(p_m)];
            const double egm = std::exp(gm);
            std::vector<double> attn(size_t(p_m + 1), 0.0);
            for (int j = 0; j <= p_m; ++j) {
                double dot = 0.0;
                for (int d = 0; d < DK; ++d) {
                    dot += Qn_d[size_t(m) * size_t(DK) + size_t(d)] *
                           Kn_d[size_t(j) * size_t(DK) + size_t(d)];
                }
                attn[size_t(j)] = std::exp(gm - G[size_t(j)]) * dot;
            }
            for (int r_idx = 0; r_idx < DV; ++r_idx) {
                const float* srow = S0_h + size_t(r_idx) * size_t(DK);
                double sq = 0.0;
                for (int d = 0; d < DK; ++d) sq += double(srow[d]) * Qn_d[size_t(m) * size_t(DK) + size_t(d)];
                double o_val = egm * sq;
                for (int j = 0; j <= p_m; ++j) o_val += attn[size_t(j)] * DV_d[size_t(j) * size_t(DV) + size_t(r_idx)];
                out_f32[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(DV) + size_t(r_idx)] = float(o_val);
            }
        }

        // Write full state S_M into shadow slot.
        const double g_end = G[size_t(N - 1)];
        const double eg_end = std::exp(g_end);
        std::vector<double> dec(size_t(N), 0.0);
        for (int j = 0; j < N; ++j) dec[size_t(j)] = std::exp(g_end - G[size_t(j)]);
        for (int r_idx = 0; r_idx < DV; ++r_idx) {
            const float* srow = S0_h + size_t(r_idx) * size_t(DK);
            float* drow = SM_h + size_t(r_idx) * size_t(DK);
            for (int d = 0; d < DK; ++d) {
                double acc = eg_end * double(srow[d]);
                for (int j = 0; j < N; ++j) {
                    acc += dec[size_t(j)] *
                           DV_d[size_t(j) * size_t(DV) + size_t(r_idx)] *
                           Kn_d[size_t(j) * size_t(DK) + size_t(d)];
                }
                drow[d] = float(acc);
            }
        }
    }
}

// Commit phase (host mirror):
//   a == 0     : NO-OP (0 writes, committed_idx unchanged).
//   a == M     : O(1) swap committed_idx ^= 1 (0 bytes written/copied!).
//   1 <= a < M : exact prefix-3a update from base_slot -> base_slot^1 using ONLY
//                (dv_f32[0:3a], kn_f32[0:3a], g_cum_f64[0:3a]) + conv window shift,
//                then sets committed_idx = base_slot ^ 1.
// Returns number of SSM floats written (0 for a==0 and a==M!).
inline size_t gdp_wy_shadow_host_commit_layer(
    float* const ssm_slots[2],
    float* const conv_slots[2],
    int& committed_idx,
    int accept_count,
    const GdpWyShadowHostLayerCache& cache)
{
    const int src_slot = cache.base_slot & 1;
    const int dst_slot = src_slot ^ 1;
    if (accept_count <= 0) {
        committed_idx = src_slot;
        return 0; // Bit-exact NO-OP!
    }
    if (accept_count >= cache.m) {
        committed_idx = dst_slot;
        return 0; // O(1) zero-copy pointer swap!
    }

    const int N = cache.m * cache.r;
    const int n_a = accept_count * cache.r;
    const int p_end = n_a - 1;
    const float* S0_all = ssm_slots[src_slot];
    float* Sa_all = ssm_slots[dst_slot];

    std::vector<double> dec(size_t(n_a), 0.0);
    for (int h = 0; h < cache.h_v; ++h) {
        const double* G_h = cache.g_cum_f64.data() + size_t(h) * size_t(N);
        const double g_end = G_h[p_end];
        const double eg_end = std::exp(g_end);
        for (int j = 0; j < n_a; ++j) dec[size_t(j)] = std::exp(g_end - G_h[j]);

        const float* DV_h = cache.dv_f32.data() + size_t(h) * size_t(N) * size_t(cache.dv);
        const float* Kn_h = cache.kn_f32.data() + size_t(h) * size_t(N) * size_t(cache.dk);
        const float* S0_h = S0_all + size_t(h) * size_t(cache.dv) * size_t(cache.dk);
        float* Sa_h = Sa_all + size_t(h) * size_t(cache.dv) * size_t(cache.dk);
        for (int r_idx = 0; r_idx < cache.dv; ++r_idx) {
            for (int d = 0; d < cache.dk; ++d) {
                double acc = eg_end * double(S0_h[size_t(r_idx) * size_t(cache.dk) + size_t(d)]);
                for (int j = 0; j < n_a; ++j) {
                    acc += dec[size_t(j)] *
                           double(DV_h[size_t(j) * size_t(cache.dv) + size_t(r_idx)]) *
                           double(Kn_h[size_t(j) * size_t(cache.dk) + size_t(d)]);
                }
                Sa_h[size_t(r_idx) * size_t(cache.dk) + size_t(d)] = float(acc);
            }
        }
    }

    const int conv_state_len = (cache.conv_k > 1) ? (cache.conv_k - 1) : 0;
    if (conv_slots != nullptr && conv_slots[src_slot] != nullptr &&
        conv_slots[dst_slot] != nullptr && conv_state_len > 0 && !cache.qkv_raw_hist.empty()) {
        const float* c_src = conv_slots[src_slot];
        float* c_dst = conv_slots[dst_slot];
        const size_t C = size_t(cache.c_dim);
        for (size_t c = 0; c < C; ++c) {
            for (int t = 0; t < conv_state_len; ++t) {
                const int idx = accept_count + t;
                c_dst[c * size_t(conv_state_len) + size_t(t)] =
                    (idx < conv_state_len)
                        ? c_src[c * size_t(conv_state_len) + size_t(idx)]
                        : cache.qkv_raw_hist[size_t(idx - conv_state_len) * C + c];
            }
        }
    }

    committed_idx = dst_slot;
    return size_t(cache.h_v) * size_t(cache.dv) * size_t(cache.dk);
}

#if HF_GDP_WY_SHADOW_HAS_GPU

// ============================================================================
// GPU Kernel Launch API (Wave32, Zero-Spill gfx1100, HIP-Graph-Safe)
// ============================================================================

struct GdpWyShadowLayerArgs {
    // State ping-pong (each pair points to 2 disjoint slots of [H_V, DV, DK] / [C, 3]).
    float* ssm_slot0 = nullptr;
    float* ssm_slot1 = nullptr;
    float* conv_slot0 = nullptr;         // Optional (used when conv_w != nullptr)
    float* conv_slot1 = nullptr;         // Optional (used when conv_w != nullptr)
    const int32_t* d_committed_idx = nullptr; // Device pointer (0 or 1); NULL implies 0.

    // Layer inputs for M tokens (M in [1, max_m], max_m <= 11).
    const float* qkv_in = nullptr;       // [M, C] raw (if conv_w != nullptr) or convolved
    const float* conv_w = nullptr;       // [C, 4] or nullptr (already convolved)
    const float* decay_in = nullptr;     // [M, H_V] raw decay (if a_log != nullptr) or log-decay g
    const float* beta_in = nullptr;      // [M, H_V, R] raw logits (if a_log != nullptr) or sigmoid beta
    const float* a_log = nullptr;        // [H_V] or nullptr (precomputed gates mode)
    const float* dt_bias = nullptr;      // [H_V] or nullptr
    bool has_lower_bound = false;
    float lower_bound = 0.0f;
    float decay_shift = 0.0f;

    // Layer outputs & scratch (d_layer_wy >= compute_gdp_wy_shadow_layer_layout(max_m).total_bytes).
    float* out_f32 = nullptr;            // [M, H_V, DV]
    void* d_layer_wy = nullptr;          // 256 B aligned per-layer WY scratch (<= 1.5 MiB)
    size_t layer_wy_bytes = 0;

    // Optional compact commit-cache outputs for 0-replay partial-acceptance commit across all layers.
    float* d_cache_kn_f32 = nullptr;     // [H_V, max_rank, DK] or nullptr
    float* d_cache_dv_f32 = nullptr;     // [H_V, max_rank, DV] or nullptr
    double* d_cache_g_cum_f64 = nullptr; // [H_V, max_rank] or nullptr
    float* d_qkv_raw_hist = nullptr;     // [M, C] or nullptr (may alias qkv_in)

    int M = 0;
    int max_m = kGdpWyShadowMaxM;
    int H_QK = kGdpWyShadowHQk;
    int H_V = kGdpWyShadowHV;
    int DK = kGdpWyShadowDk;
    int DV = kGdpWyShadowDv;
    int R = kGdpWyShadowR;
    int conv_k = kGdpWyShadowConvK;
};

struct GdpWyShadowCommitArgs {
    float* ssm_slot0 = nullptr;
    float* ssm_slot1 = nullptr;
    float* conv_slot0 = nullptr;         // Optional
    float* conv_slot1 = nullptr;         // Optional
    const int32_t* d_base_slot_idx = nullptr; // Device pointer (may alias d_committed_idx)
    const int32_t* d_accept_count = nullptr;  // Device pointer (a in [0..M]); HIP-graph-safe!
    const float* d_cache_kn_f32 = nullptr;    // [H_V, max_rank, DK]
    const float* d_cache_dv_f32 = nullptr;    // [H_V, max_rank, DV]
    const double* d_cache_g_cum_f64 = nullptr;// [H_V, max_rank]
    const float* d_qkv_raw_hist = nullptr;    // [M, C] or nullptr
    int M = 0;
    int max_m = kGdpWyShadowMaxM;
    int H_V = kGdpWyShadowHV;
    int DK = kGdpWyShadowDk;
    int DV = kGdpWyShadowDv;
    int R = kGdpWyShadowR;
    int conv_k = kGdpWyShadowConvK;
    int C = kGdpWyShadowC;
};

struct GdpWyShadowInGraphCommitArgs {
    float* ssm_slot0 = nullptr;
    float* ssm_slot1 = nullptr;
    float* conv_slot0 = nullptr;               // Optional
    float* conv_slot1 = nullptr;               // Optional
    int num_layers = 0;
    size_t ssm_layer_elems = 0;                // H_V * DV * DK
    size_t conv_layer_elems = 0;               // C * (conv_k - 1)
    const uint8_t* d_commit_cache_base = nullptr;
    size_t commit_layer_bytes = 0;
    size_t off_kn_f32 = 0;
    size_t off_dv_f32 = 0;
    size_t off_g_cum_f64 = 0;
    const float* d_qkv_raw_hist_base = nullptr; // Optional
    size_t qkv_raw_stride_elems = 0;
    int32_t* d_committed_idx = nullptr;        // Read as base, flipped to base ^ 1 on device!
    int32_t* d_old_idx = nullptr;              // Scratch scalar written with base
    int32_t* d_accept_count = nullptr;         // Scratch scalar written with a = n_acc + 1
    int32_t* d_gdp_ring_slot = nullptr;        // Optional legacy ring scalar synced to base ^ 1
    const int32_t* d_argmax = nullptr;         // Optional [M] verify argmax tokens
    const int32_t* d_toks = nullptr;           // Optional [M] verify input tokens (toks[1..K] are drafts)
    const float* d_verify_hiddens = nullptr;   // Optional [M, H]
    float* d_last_trunk_hidden = nullptr;      // Optional [H]
    int K = 0;                                 // M - 1
    int M = 0;
    int max_m = kGdpWyShadowMaxM;
    int H = 0;
    int H_V = kGdpWyShadowHV;
    int DK = kGdpWyShadowDk;
    int DV = kGdpWyShadowDv;
    int R = kGdpWyShadowR;
    int conv_k = kGdpWyShadowConvK;
    int C = kGdpWyShadowC;
    // Sampled T > 0 in-graph commit (W19-5, optional; default nullptr = 100% the greedy
    // d_argmax/d_toks path above). When non-null, n_acc is the number of contiguous
    // `accepted != 0` flag BYTES starting at row 0 (draft rows 0..K-1), read as
    //   flag[row] = d_accepted_flags[row * accepted_stride_bytes]
    // so the caller passes &d_sample_out[0].accepted with sizeof(GpuSampleRowOut) and
    // this header needs zero coupling to the sampler layout. Non-zero stride required
    // (the launcher fails closed otherwise). The sampler writing these flags MUST be
    // ordered before launch_gdp_wy_shadow_commit_ingraph on the same stream / graph.
    const uint8_t* d_accepted_flags = nullptr;
    int accepted_stride_bytes = 0;
};

// Launches Verify phase (reads committed slot READ-ONLY, writes S_M/conv_M to shadow slot,
// computes O_0..O_{M-1}, populates WY scratch & optional compact commit cache).
// Returns false on invalid dimensions / alignment / insufficient scratch.
bool launch_gdp_wy_shadow_verify_layer(
    const GdpWyShadowLayerArgs& args,
    GdpWyShadowStream_t stream) noexcept;

// Launches partial-acceptance Commit phase (1-pass exact prefix-3a SSM + conv shift).
// HIP-graph-safe: kernels early-exit with 0 writes when *d_accept_count <= 0 or >= M.
// Does NOT modify d_committed_idx; call launch_gdp_wy_shadow_flip_slot once after all layers.
bool launch_gdp_wy_shadow_commit_layer(
    const GdpWyShadowCommitArgs& args,
    GdpWyShadowStream_t stream) noexcept;

// In-graph device-side GDP-H3 Shadow WY Commit (Option 2C):
//   1. Reads base = (*d_committed_idx & 1) and computes n_acc in [0..K] on device,
//      writing *d_old_idx = base and *d_accept_count = a = n_acc + 1.
//        - args.d_accepted_flags == nullptr (greedy): n_acc from the (d_argmax, d_toks)
//          prefix match (unchanged legacy behaviour).
//        - args.d_accepted_flags != nullptr (sampled T > 0, W19-5): n_acc = number of
//          contiguous `accepted != 0` flags from GPU sampling, read directly on device
//          inside the graph (flag byte at row * accepted_stride_bytes) -> removes the
//          32 out-of-graph host commits of verify_draft_tokens_sampled.
//   2. Copies d_verify_hiddens[n_acc] -> d_last_trunk_hidden (float4 vectorized) when non-null.
//   3. Launches prefix-3a commit for all layers (early-exits with 0 writes when a == M).
//   4. Flips *d_committed_idx = base ^ 1 (fixes legacy (base + n_acc) % 2 corruption on even n_acc).
// Eliminates all 66 post-sync host commit kernel launches when v_greedy_commit + shadow WY are active.
// Returns false (nothing launched) for invalid args, including d_accepted_flags != nullptr
// with accepted_stride_bytes <= 0.
bool launch_gdp_wy_shadow_commit_ingraph(
    const GdpWyShadowInGraphCommitArgs& args,
    GdpWyShadowStream_t stream) noexcept;

// Convenience overload for host-known accept_count: skips kernel launches completely
// when accept_count == 0 (0 writes) or accept_count >= M (0-byte pointer flip!).
bool launch_gdp_wy_shadow_commit_layer_host_a(
    const GdpWyShadowCommitArgs& args,
    int accept_count,
    int32_t* d_committed_idx,
    GdpWyShadowStream_t stream) noexcept;

// Tiny 1-CTA x 32-thread Wave32 pointer swap:
//   *d_committed_idx = (*d_accept_count > 0) ? ((*d_base_slot_idx & 1) ^ 1) : (*d_base_slot_idx & 1);
void launch_gdp_wy_shadow_flip_slot(
    const int32_t* d_base_slot_idx,
    const int32_t* d_accept_count,
    int32_t* d_committed_idx,
    GdpWyShadowStream_t stream) noexcept;

#endif // HF_GDP_WY_SHADOW_HAS_GPU

} // namespace nemochonk
} // namespace hf
