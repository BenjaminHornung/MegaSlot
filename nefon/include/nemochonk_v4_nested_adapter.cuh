#pragma once

// Wave-47A: V4-Nested-Exact 2x1 adapter loader, host pre-folder, CPU reference,
// and Phase-1 FP32 HIP/CUDA kernels for `adapter.bank_micro.*` (23 tensors,
// 1,156,619 params = 4.4122 MiB FP32 / 2.2061 MiB BF16).
//
// Host-only builds (e.g. test_v4_nested_adapter_cpu) include this header without
// any GPU SDK dependencies. Device structs/kernels activate under HIPCC/NVCC.
//
// Runtime contract:
//   - K=1 (NEFON_V4_K_MICRO=1 or empty adapter) is a structural bypass (0.0 exact).
//   - Wave-47A 2x1 uses kv_policy="per_loop", zero extra DSA KV / idx_k lanes,
//     pure FP32 residual streams (NEFON_WIDE_RES_FP24=0), and 8 extra GDP lanes
//     (S + conv_state = 7.546875 MiB / ring slot).
//   - Supports NEFON_V4_M2_FFN_MODE = full | shared_only | skip | reuse_routes.

#include <algorithm>
#include <array>
#include <bit>
#include <utility>
#include <type_traits>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cuda_runtime.h>
#include "nemochonk_kernels.cuh"
#define NEFON_V4_HD __host__ __device__
#else
#define NEFON_V4_HD
#endif

namespace hf::nemochonk::v4_nested {

inline constexpr int kNumStreams   = 3;
inline constexpr int kDim          = 3072;
inline constexpr int kFlatDim      = kNumStreams * kDim; // 9216
inline constexpr int kCondDim      = 16;
inline constexpr int kCondRawDim   = 5;
inline constexpr int kCondMidDim   = 32;
inline constexpr int kMicroRank    = 8;
inline constexpr int kMicroHid     = 16;
inline constexpr int kMacroRank    = 16;
inline constexpr int kMacroHid     = 32;
inline constexpr int kNumL3Pairs   = 8;
inline constexpr int kMaxSupportedKMicro = 3;
inline constexpr int kMaxSupportedKMacro = 4;
inline constexpr int kBankMicroParamCount = 1156619;
inline constexpr int kBankMicroTensorCount = 23;
inline constexpr int kBankMacroTensorCount = 22;
inline constexpr float kRmsEps     = 1e-6f;
inline constexpr float kBetaAnchor = 0.25f;
inline constexpr float kAlphaStep  = 0.50f;
inline constexpr float kRldMax     = 2.5f;

// Verified Core v7 40-block L3 pairs: (NoFFN pair-GDP block, NoPE-DSA + 512E MoE block).
inline constexpr std::array<int, kNumL3Pairs> kPairGdpBlocks = {2, 6, 11, 16, 21, 26, 31, 35};
inline constexpr std::array<int, kNumL3Pairs> kPairDsaBlocks = {3, 7, 12, 17, 22, 27, 32, 36};

enum class M2FfnMode : uint8_t {
    Full        = 0,
    SharedOnly  = 1,
    Skip        = 2,
    ReuseRoutes = 3,
};

inline bool parse_m2_ffn_mode(const char* s, M2FfnMode& out) noexcept {
    if (!s || !*s) {
        out = M2FfnMode::Full;
        return true;
    }
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "full")         { out = M2FfnMode::Full; return true; }
    if (low == "shared_only")  { out = M2FfnMode::SharedOnly; return true; }
    if (low == "skip")         { out = M2FfnMode::Skip; return true; }
    if (low == "reuse_routes") { out = M2FfnMode::ReuseRoutes; return true; }
    return false;
}

inline const char* m2_ffn_mode_name(M2FfnMode m) noexcept {
    switch (m) {
        case M2FfnMode::Full:        return "full";
        case M2FfnMode::SharedOnly:  return "shared_only";
        case M2FfnMode::Skip:        return "skip";
        case M2FfnMode::ReuseRoutes: return "reuse_routes";
    }
    return "unknown";
}

inline int pair_slot_for_gdp_block(int b) noexcept {
    for (int j = 0; j < kNumL3Pairs; ++j) {
        if (kPairGdpBlocks[static_cast<size_t>(j)] == b) return j;
    }
    return -1;
}

inline std::string compute_cache_class_id(
    std::string_view mode,
    std::string_view kv_policy,
    std::string_view span,
    int k_macro,
    int k_micro,
    M2FfnMode m2_ffn_mode)
{
    const int r = std::max(2, k_macro);
    const int n_cls = 2 * r - 3;
    std::string out = "v4:";
    out += mode;
    out += ":";
    out += kv_policy;
    out += ":";
    out += span;
    out += ":kmac" + std::to_string(k_macro);
    out += ":kmic" + std::to_string(k_micro);
    out += ":2R3=" + std::to_string(n_cls);
    if (m2_ffn_mode != M2FfnMode::Full) {
        out += ":ffnm2=";
        out += m2_ffn_mode_name(m2_ffn_mode);
    }
    return out;
}

// ============================================================================
// Wave-65 Track 3: V4 Effort-Loop Policy & 2-Stage Causal Cascade
// (Opus Packet #18 aligned: 3x1 default for high/max/persistent, opt-in macro)
// ============================================================================

enum class V4EffortTier : uint8_t {
    None       = 0,
    Low        = 1,
    Medium     = 2,
    High       = 3,
    Max        = 4,
    Persistent = 5,
};

inline bool parse_v4_effort_tier(std::string_view s, V4EffortTier& out) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    std::string low;
    low.reserve(s.size());
    for (char c : s) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low.empty() || low == "none" || low == "off" || low == "0") {
        out = V4EffortTier::None;
        return true;
    }
    if (low == "low" || low == "1") { out = V4EffortTier::Low; return true; }
    if (low == "medium" || low == "med" || low == "2") { out = V4EffortTier::Medium; return true; }
    if (low == "high" || low == "3") { out = V4EffortTier::High; return true; }
    if (low == "max" || low == "4") { out = V4EffortTier::Max; return true; }
    if (low == "persistent" || low == "5") { out = V4EffortTier::Persistent; return true; }
    return false;
}

inline const char* v4_effort_tier_name(V4EffortTier t) noexcept {
    switch (t) {
        case V4EffortTier::None:       return "none";
        case V4EffortTier::Low:        return "low";
        case V4EffortTier::Medium:     return "medium";
        case V4EffortTier::High:       return "high";
        case V4EffortTier::Max:        return "max";
        case V4EffortTier::Persistent: return "persistent";
    }
    return "unknown";
}

// Wave-81 Astra §5.1: Max and Persistent share identical effective V4 depth/scalar/tau/skip
// semantics (K=3, scalar=1.0, pre_block2_tau=0.0, skip=false). Normalize them to one canonical
// prefix-cache / exact-logit state class so max <-> persistent gets 100% prefix reuse.
constexpr V4EffortTier canonical_v4_prefix_tier(V4EffortTier tier) noexcept {
    return (tier == V4EffortTier::Persistent) ? V4EffortTier::Max : tier;
}

// Wave-81 Astra §3.1: single authoritative auto-tau mapping shared by adapter policy and HTTP server.
constexpr float resolve_v4_policy_auto_tau(V4EffortTier tier, float max_auto_tau = 0.0f) noexcept {
    switch (tier) {
        case V4EffortTier::Persistent:
        case V4EffortTier::Max:
            return (max_auto_tau >= 0.0f && max_auto_tau <= 1.0f) ? max_auto_tau : 0.0f;
        case V4EffortTier::High:
            return 0.375f;
        case V4EffortTier::Low:
            return 0.65f;
        case V4EffortTier::None:
            return 1.0f;
        case V4EffortTier::Medium:
        default:
            return 0.635f;
    }
}

// Wave-81 Astra §3.1: Direct effort=none (skip_on_effort_none=1) and adaptive none cannot both apply.
constexpr bool resolve_v4_none_mode_supported(bool skip_on_effort_none, bool none_adaptive) noexcept {
    return !(skip_on_effort_none && none_adaptive);
}

// Wave-81 Astra §3.2: monotone Stage-1 (PreBlock2Gate) x Stage-1.5 (Halt) intersection.
// A row already gated off (pre_active == 0) MUST remain 0; Halt may only narrow active rows.
NEFON_V4_HD constexpr uint8_t intersect_pre_gate_and_halt(
    uint8_t pre_active, uint8_t halt_continue) noexcept
{
    return (pre_active != 0u && halt_continue != 0u) ? 1u : 0u;
}

inline void simulate_pre_gate_halt_intersection(
    const uint8_t* pre_mask,
    const uint8_t* halt_mask,
    int m,
    uint8_t* out_mask,
    int& out_rows_masked,
    bool& out_all_zero) noexcept
{
    out_rows_masked = 0;
    bool any_active = false;
    if (!out_mask || m <= 0) {
        out_all_zero = true;
        return;
    }
    for (int i = 0; i < m; ++i) {
        const uint8_t pre_a = pre_mask ? pre_mask[i] : 1u;
        const uint8_t halt_c = halt_mask ? halt_mask[i] : 1u;
        const uint8_t act = intersect_pre_gate_and_halt(pre_a, halt_c);
        out_mask[i] = act;
        if (act == 0u) ++out_rows_masked;
        else any_active = true;
    }
    out_all_zero = !any_active;
}

struct V4EffortPolicyOptions {
    bool none_adaptive = false;             // opt-in NEFON_V4_NONE_ADAPTIVE=1
    bool allow_macro = false;               // opt-in once Modal proves 3x1 vs 3x4
    int macro_override = 0;                 // 0=tier default; 2..4 when allow_macro=true
    float depth_contrastive_gamma = 0.0f;   // default 0.0 (disabled); e.g. 0.3f opt-in
    float depth_contrastive_alpha = 0.10f;  // companion scaling knob
};

struct V4EffortLoopPolicy {
    V4EffortTier tier = V4EffortTier::None;
    int k_micro = 1;                        // 1..3
    int k_macro = 1;                        // 1..4
    int max_macro_cap = 1;                  // 1 unless allow_macro=true
    float pre_block2_tau = 0.0f;            // Stage-1 gate threshold (0 = always run)
    float adaptive_micro_tau = 0.0f;        // micro_skip_tau (0 = no micro skip)
    float adaptive_macro_tau = 0.0f;        // Stage-1.5 halt_head threshold (0 = off)
    float effort_scalar = 0.0f;             // M-invariant scalars[3] feature in [0, 1]
    bool selective_gate = false;            // Stage-1 gate selectively runs V4 per row
    bool use_lc_dmoe = false;               // accelerate micro passes via LC-DMoE
    bool allow_sparse_idx_reuse = false;    // reuse DSA top-k indices on macro r=2..4
    float depth_contrastive_gamma = 0.0f;
    float depth_contrastive_alpha = 0.10f;
};

struct V4CascadeDecision {
    int target_k_micro = 1;                 // 1..3
    int target_k_macro = 1;                 // 1..4
    bool run_m2 = false;
    bool run_m3 = false;
    bool run_macro_r2 = false;
    bool run_macro_r34 = false;
    bool reuse_sparse_idx = false;
    bool early_exit_halt = false;
    bool fail_open_nonfinite = false;
    float depth_contrastive_gamma = 0.0f;
};

// Opus #18 cut_gate_depends_on_cut invariant: scalars[0..2] MUST stay 0.0f so the
// gate decision never depends on batch cut / sibling rows; only scalars[3] carries effort.
NEFON_V4_HD inline void fill_m_invariant_gate_scalars(float effort_scalar, float out[4]) noexcept {
    if (!out) return;
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    const bool finite_s =
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        isfinite(effort_scalar);
#else
        std::isfinite(effort_scalar);
#endif
    const float s = finite_s ? effort_scalar : 0.50f;
    out[3] = (s < 0.0f) ? 0.0f : ((s > 1.0f) ? 1.0f : s);
}

constexpr V4EffortLoopPolicy resolve_v4_effort_policy(
    V4EffortTier tier,
    const V4EffortPolicyOptions& opts = {}) noexcept
{
    V4EffortLoopPolicy p{};
    p.tier = tier;
    p.depth_contrastive_alpha = opts.depth_contrastive_alpha;
    const int req_macro = (opts.macro_override >= 2 && opts.macro_override <= kMaxSupportedKMacro)
                              ? opts.macro_override
                              : 0;
    const float gamma = (opts.depth_contrastive_gamma > 0.0f) ? opts.depth_contrastive_gamma : 0.0f;

    switch (tier) {
        case V4EffortTier::None:
            if (opts.none_adaptive) {
                p.k_micro = 2;
                p.k_macro = 1;
                p.max_macro_cap = 1;
                p.pre_block2_tau = 0.72f;
                p.effort_scalar = 0.15f;
                p.selective_gate = true;
                p.use_lc_dmoe = true;
            } else {
                p.k_micro = 1;
                p.k_macro = 1;
                p.max_macro_cap = 1;
                p.pre_block2_tau = resolve_v4_policy_auto_tau(V4EffortTier::None);
                p.effort_scalar = 0.00f;
            }
            break;
        case V4EffortTier::Low:
            p.k_micro = 2;
            p.k_macro = 1;
            // Wave-87 T2 (D2): low/medium NEVER run macro replay (matches v4_macro_effort_tier_allows & calibrate_v4_adaptive_effort_v2.py).
            p.max_macro_cap = 1;
            p.pre_block2_tau = resolve_v4_policy_auto_tau(V4EffortTier::Low);
            p.adaptive_macro_tau = 0.0f;
            p.effort_scalar = 0.25f;
            p.selective_gate = true;
            p.use_lc_dmoe = true;
            p.allow_sparse_idx_reuse = false;
            break;
        case V4EffortTier::Medium:
            p.k_micro = 2;
            p.k_macro = 1;
            p.max_macro_cap = 1;
            p.pre_block2_tau = 0.35f;
            p.adaptive_macro_tau = 0.0f;
            p.effort_scalar = 0.50f;
            p.selective_gate = true;
            p.use_lc_dmoe = true;
            p.allow_sparse_idx_reuse = false;
            break;
        case V4EffortTier::High:
            // Opus #18: 3x1 default (k_micro=3, k_macro=1); opt-in allow_macro enables 3x2.
            p.k_micro = 3;
            p.k_macro = opts.allow_macro ? (req_macro ? req_macro : 2) : 1;
            p.max_macro_cap = opts.allow_macro ? (req_macro ? req_macro : 2) : 1;
            p.pre_block2_tau = resolve_v4_policy_auto_tau(V4EffortTier::High);
            p.adaptive_macro_tau = opts.allow_macro ? 0.50f : 0.0f;
            p.effort_scalar = 0.75f;
            p.use_lc_dmoe = true;
            p.allow_sparse_idx_reuse = opts.allow_macro;
            p.depth_contrastive_gamma = opts.allow_macro ? gamma : 0.0f;
            break;
        case V4EffortTier::Max:
        case V4EffortTier::Persistent:
            // Opus #18: 3x1 default; opt-in allow_macro enables 3x4 + Sparse-Index-Reuse + DC gamma.
            p.k_micro = 3;
            p.k_macro = opts.allow_macro ? (req_macro ? req_macro : 4) : 1;
            p.max_macro_cap = opts.allow_macro ? (req_macro ? req_macro : 4) : 1;
            p.pre_block2_tau = resolve_v4_policy_auto_tau(tier);
            p.adaptive_macro_tau = opts.allow_macro ? 0.55f : 0.0f;
            p.effort_scalar = 1.00f;
            p.use_lc_dmoe = true;
            p.allow_sparse_idx_reuse = opts.allow_macro;
            p.depth_contrastive_gamma = opts.allow_macro ? gamma : 0.0f;
            break;
    }
    return p;
}

// Strictly prefix-causal per-row cascade decision (zero allocations, independent of batch size M).
// stage1_gate_prob: PreBlock2Gate probability (larger => harder token => loop).
// stage15_halt_prob: PostHocHaltHead probability (larger => easier/done => halt early).
NEFON_V4_HD constexpr bool halt_at(float probability, float tau) noexcept;
NEFON_V4_HD inline V4CascadeDecision evaluate_v4_cascade(
    const V4EffortLoopPolicy& policy,
    float stage1_gate_prob,
    float stage15_halt_prob,
    bool allow_macro = false) noexcept
{
    V4CascadeDecision d{};
    const int cap_micro = (policy.k_micro < 1) ? 1
                        : (policy.k_micro > kMaxSupportedKMicro ? kMaxSupportedKMicro : policy.k_micro);
    if (cap_micro <= 1 && (!allow_macro || policy.max_macro_cap <= 1)) {
        return d;
    }
    const bool s1_finite =
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        isfinite(stage1_gate_prob);
#else
        std::isfinite(stage1_gate_prob);
#endif
    const bool s15_finite =
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        isfinite(stage15_halt_prob);
#else
        std::isfinite(stage15_halt_prob);
#endif
    if (!s1_finite || !s15_finite) {
        d.fail_open_nonfinite = true;
    }
    // Stage-1 selective gate: skip V4 entirely (1x1) on easy rows. Fail-open on NaN.
    if (policy.selective_gate && policy.pre_block2_tau > 0.0f && s1_finite &&
        stage1_gate_prob < policy.pre_block2_tau) {
        return d;
    }

    d.target_k_micro = cap_micro;
    d.run_m2 = (cap_micro >= 2);
    d.run_m3 = (cap_micro >= 3);

    // Stage-1.5 halt early exit before m=3 / macro passes (only when halt head is enabled and finite).
    const bool halt_now = (policy.adaptive_macro_tau > 0.0f) && s15_finite &&
                          halt_at(stage15_halt_prob, policy.adaptive_macro_tau);

    const int eff_macro_cap = allow_macro
                                  ? ((policy.max_macro_cap > kMaxSupportedKMacro)
                                         ? kMaxSupportedKMacro
                                         : (policy.max_macro_cap < 1 ? 1 : policy.max_macro_cap))
                                  : 1;
    if (halt_now) {
        d.early_exit_halt = true;
        // Halt keeps micro at max 2 (skip expensive m=3 / macro passes).
        if (d.run_m3) {
            d.run_m3 = false;
            d.target_k_micro = 2;
        }
        d.target_k_macro = 1;
        return d;
    }

    if (allow_macro && eff_macro_cap >= 2) {
        const int target_mac = (policy.k_macro >= 2)
                                   ? (policy.k_macro > eff_macro_cap ? eff_macro_cap : policy.k_macro)
                                   : eff_macro_cap;
        d.target_k_macro = target_mac;
        d.run_macro_r2 = (target_mac >= 2);
        d.run_macro_r34 = (target_mac >= 3);
        d.reuse_sparse_idx = policy.allow_sparse_idx_reuse && d.run_macro_r2;
    } else {
        d.target_k_macro = 1;
    }
    if (policy.depth_contrastive_gamma > 0.0f && (d.run_macro_r2 || d.run_m3)) {
        d.depth_contrastive_gamma = policy.depth_contrastive_gamma;
    }
    return d;
}

struct V4NestedMeta {
    std::string schema_version;
    std::string mode = "nested_exact";
    std::string span;
    std::string kv_policy;
    std::string source_dtype;
    std::string adapter_sha256;
    std::string arm;
    std::string seed;
    std::string dry_run_cpu;
    int dim = 0;
    int max_k_micro = 1;
    int max_k_macro = 1;
    bool run_all_pairs_in_p1 = true;
    uint64_t param_count = 0;
};

constexpr bool v4_supports_depth(const V4NestedMeta& meta, int k_micro, int k_macro) noexcept {
    return k_micro >= 1 && k_macro >= 1 &&
           k_micro <= kMaxSupportedKMicro && k_macro <= kMaxSupportedKMacro &&
           k_micro <= meta.max_k_micro && k_macro <= meta.max_k_macro;
}

// Wide residual wire format: upper 16 bits and the next 8, RNE with finite saturation.
// Delegates directly to canonical hf::nemochonk::wide_res_fp32_to_fp24_rne / wide_res_fp24_to_fp32 on GPU builds.
NEFON_V4_HD inline void pack24(float x, uint16_t& hi, uint8_t& lo) noexcept {
#if defined(__HIPCC__) || defined(__CUDACC__)
    ::hf::nemochonk::wide_res_fp32_to_fp24_rne(x, hi, lo);
#else
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
#endif
}

NEFON_V4_HD inline float unpack24(uint16_t hi, uint8_t lo) noexcept {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return ::hf::nemochonk::wide_res_fp24_to_fp32(hi, lo);
#else
    return std::bit_cast<float>((static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8));
#endif
}

struct FP24Planes {
    uint16_t* hi;
    uint8_t* lo;
    NEFON_V4_HD FP24Planes operator+(size_t i) const { return {hi + i, lo + i}; }
    NEFON_V4_HD float operator[](size_t i) const { return unpack24(hi[i], lo[i]); }
    NEFON_V4_HD void store(size_t i, float x) const { pack24(x, hi[i], lo[i]); }
};

// S and conv use separate bases. All offsets are in elements of the respective bank.
NEFON_V4_HD constexpr size_t m2_stride(size_t layer_elems) {
    return kNumL3Pairs * layer_elems;
}
NEFON_V4_HD constexpr size_t m2_offset(int slot, int pair, size_t layer_elems) {
    return size_t(slot) * m2_stride(layer_elems) + size_t(pair) * layer_elems;
}
// Ordinary ring only. Row zero of each verify packet contains the mandatory token.
NEFON_V4_HD constexpr int committed_slot(int old_slot, int accepted, int ring) {
    return ring > 0 && old_slot >= 0 && old_slot < ring && accepted >= 0
        ? int((size_t(old_slot) + size_t(accepted)) % size_t(ring)) : -1;
}
NEFON_V4_HD constexpr int accepted_row(int first, int accepted, int drafts) {
    return first >= 0 && accepted >= 0 && accepted <= drafts && first <= INT32_MAX - accepted
        ? first + accepted : -1;
}
NEFON_V4_HD constexpr bool halt_at(float probability, float tau) noexcept {
    return tau > 0 && probability >= tau && probability <= 1;
}
NEFON_V4_HD constexpr bool skip_at(float score, float tau) noexcept {
    return score >= 0 && score < tau && tau <= 1;
}
// By default GDP still runs. Explicit hold copies both S and conv to the next history row.
NEFON_V4_HD constexpr bool advance_micro_state(bool skip, bool hold_policy = false) noexcept {
    return !skip || !hold_policy;
}

inline constexpr int kHaltHidden = 128;
// Non-owning view. Device calls require device-resident weights and pass-1 h_d.
struct HaltHeadView {
    const float *w0, *b0, *w2, *b2;
    NEFON_V4_HD float eval_halt_prob(const float* h_d) const noexcept {
        if (!w0 || !b0 || !w2 || !b2 || !h_d) return NAN;
        float logit = b2[0];
        for (int r = 0; r < kHaltHidden; ++r) {
            float x = b0[r];
            for (int i = 0; i < kDim; ++i) x += w0[r * kDim + i] * h_d[i];
            logit += w2[r] * (x / (1.f + expf(-x)));
        }
        const float z = expf(-fabsf(logit));
        return logit >= 0 ? 1.f / (1.f + z) : z / (1.f + z);
    }
};

struct HaltHeadHost {
    std::vector<float> w0, b0, w2, b2;
    bool loaded() const noexcept {
        return w0.size() == kHaltHidden * kDim && b0.size() == kHaltHidden &&
               w2.size() == kHaltHidden && b2.size() == 1;
    }
    HaltHeadView view() const noexcept {
        if (!loaded()) return {};
        return {w0.data(), b0.data(), w2.data(), b2.data()};
    }
    float eval_halt_prob(const float* h_d) const noexcept { return view().eval_halt_prob(h_d); }
};

// Pre-folded per-micro-pass conditioning constants (supports pass_idx = 2, 3, ...).
struct V4MicroPassConsts {
    int pass_idx = 0;
    std::array<float, kNumL3Pairs * kCondDim> cond{};
    std::array<float, kNumL3Pairs> eta{};
    std::vector<float> film_gamma;             // [8, 3072]
    std::vector<float> film_beta;              // [8, 3072]
    std::vector<float> erase0_b_folded;        // [8, 16]
    std::vector<float> reentry_down_b_folded;  // [8, 8]
    std::vector<float> tok0_b_folded;          // [8, 16]
};

// Optional macro-loop reentry bank host container (`adapter.bank_p2.*` / `adapter.bank_ref.*`).
// Verified Step 200 shapes: 22 tensors, rank=16, hid=32, no pair_emb, two_stage_eta=true.
struct V4MacroPassConsts {
    int pass_r = 0;
    std::array<float, kCondDim> cond{};
    float eta = 0.0f;
    std::vector<float> film_gamma;             // [3072]
    std::vector<float> film_beta;              // [3072]
    std::vector<float> erase0_b_folded;        // [32]
    std::vector<float> reentry_down_b_folded;  // [16]
    std::vector<float> tok0_b_folded;          // [16]
};

struct V4MacroBankHost {
    std::string prefix;                        // "adapter.bank_p2." or "adapter.bank_ref."
    float beta_anchor = 0.0f;                  // 0.0f for bank_p2, 0.25f for bank_ref
    // Wave-82 P0 (--macro-rescue-fixes parity, trueloop_v4_nested.py ReentryBankAdapter is_micro=false).
    // All three default to false == exact legacy Step-232 EMA + Stage-1.5 Halt math (0 behavior change).
    bool no_combine_anchor = false;            // macro_no_combine_anchor: combine_step skips +beta_anchor*(xe-sp)
    bool decouple_reentry_gate = false;        // macro_decouple_reentry_gate: beta_e=sigmoid*0.25, wr un-gated
    bool fix_eta_clamp = false;                // macro_fix_eta_clamp: eta=clamp(base*(0.25+1.5*sig),0,1.5)
    float alpha_step = 1.0f;
    float loop_gate = 0.0f;
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;
    std::array<float, kNumStreams * kNumStreams> cross_stream{};

    std::vector<float> c_mlp0_w;               // [32, 5]
    std::vector<float> c_mlp0_b;               // [32]
    std::vector<float> c_mlp2_w;               // [16, 32]
    std::vector<float> c_mlp2_b;               // [16]
    std::vector<float> film_w;                 // [6144, 16]
    std::vector<float> film_b;                 // [6144]
    std::vector<float> eta_w;                  // [1, 16]
    std::vector<float> eta_b;                  // [1]

    std::vector<float> erase0_w;               // [32, 9216]
    std::vector<float> erase0_w_full;          // [32, 9232]
    std::vector<float> erase0_b_raw;           // [32]
    std::vector<float> erase2_w;               // [9216, 32]
    std::vector<float> erase2_b;               // [9216]
    std::vector<float> reentry_down_w;         // [16, 9216]
    std::vector<float> reentry_down_w_full;    // [16, 9232]
    std::vector<float> reentry_up_w;           // [9216, 16]
    std::vector<float> delta_down_w;           // [16, 9216]
    std::vector<float> delta_up_w;             // [9216, 16]
    std::vector<float> tok0_w;                 // [16, 18432]
    std::vector<float> tok0_w_full;            // [16, 18448]
    std::vector<float> tok0_b_raw;             // [16]
    std::vector<float> tok2_w;                 // [9216, 16]
    std::vector<float> tok2_b;                 // [9216]

    bool loaded = false;
};

struct V4MicroBankHost {
    float loop_gate = 0.0f;
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;
    std::array<float, kNumStreams * kNumStreams> cross_stream{};

    // Raw conditioning modules retained for exact auditing / unit tests.
    std::vector<float> c_mlp0_w; // [32, 5]
    std::vector<float> c_mlp0_b; // [32]
    std::vector<float> c_mlp2_w; // [16, 32]
    std::vector<float> c_mlp2_b; // [16]
    std::vector<float> pair_emb; // [8, 16]
    std::vector<float> film_w;   // [6144, 16]
    std::vector<float> film_b;   // [6144]
    std::vector<float> eta_w;    // [1, 16]
    std::vector<float> eta_b;    // [1]

    // Host pre-folded constants for pass_idx = 2 (zero-based m=1, Python m=2).
    std::array<float, kNumL3Pairs * kCondDim> cond_m2{};
    std::array<float, kNumL3Pairs> eta_m2{};
    std::vector<float> film_gamma_m2;          // [8, 3072]
    std::vector<float> film_beta_m2;           // [8, 3072]
    std::vector<float> erase0_w;               // [16, 9216] (cond slice stripped)
    std::vector<float> erase0_b_folded_m2;     // [8, 16]
    std::vector<float> erase2_w;               // [9216, 16]
    std::vector<float> erase2_b;               // [9216]
    std::vector<float> reentry_down_w;         // [8, 9216] (cond slice stripped)
    std::vector<float> reentry_down_b_folded_m2; // [8, 8]
    std::vector<float> reentry_up_w;           // [9216, 8]
    std::vector<float> delta_down_w;           // [8, 9216]
    std::vector<float> delta_up_w;             // [9216, 8]
    std::vector<float> tok0_w;                 // [16, 18432] (cond slice stripped)
    std::vector<float> tok0_b_folded_m2;       // [8, 16]
    std::vector<float> tok2_w;                 // [9216, 16]
    std::vector<float> tok2_b;                 // [9216]

    // Full raw bias/cond-slice copies for exact un-folded reference checks.
    std::vector<float> erase0_w_full;          // [16, 9232]
    std::vector<float> erase0_b_raw;           // [16]
    std::vector<float> reentry_down_w_full;    // [8, 9232]
    std::vector<float> tok0_w_full;            // [16, 18448]
    std::vector<float> tok0_b_raw;             // [16]

    V4NestedMeta meta;
    bool loaded = false;
    HaltHeadHost halt_head;

    // Wave-65: pre-folded pass_idx=3 constants for real k_micro=3 (3x1 / 3x2 / 3x4).
    V4MicroPassConsts pass_m3;
    // Optional macro banks loaded when present in adapter safetensors (Step 200 has both).
    V4MacroBankHost bank_p2;
    V4MacroBankHost bank_ref;
};

namespace detail {

inline float f16_to_f32(uint16_t bits) noexcept {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    if (exponent == 31) return fraction ? NAN : ((bits & 0x8000) ? -INFINITY : INFINITY);
    const float value = std::ldexp(float(exponent ? 1024 + fraction : fraction),
                                   exponent ? exponent - 25 : -24);
    return bits & 0x8000 ? -value : value;
}

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Compact FIPS 180-4 SHA-256 (zero external deps) for file digest verification.
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    uint64_t total_len = 0;
    size_t buf_len = 0;

    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) |
                   (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) |
                   uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_len += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    std::string final_hex() noexcept {
        const uint64_t bits = total_len * 8ULL;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0u;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[7 - i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
        update(len_be, 8);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte = static_cast<uint8_t>((h[i] >> ((3 - j) * 8)) & 0xFFu);
                out[size_t(i * 8 + j * 2)]     = kHex[byte >> 4];
                out[size_t(i * 8 + j * 2 + 1)] = kHex[byte & 0xFu];
            }
        }
        return out;
    }
};

struct TensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

class JsonCursor {
public:
    JsonCursor(const char* p, size_t n) noexcept : p_(p), end_(p + n) {}

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) { ++p_; return true; }
        return false;
    }

    char peek() noexcept {
        skip_ws();
        return (p_ < end_) ? *p_ : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                const char e = *p_++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            if (p_ >= end_) return false;
                            const char hc = *p_++;
                            cp <<= 4;
                            if (hc >= '0' && hc <= '9') cp |= uint32_t(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') cp |= uint32_t(hc - 'a' + 10);
                            else if (hc >= 'A' && hc <= 'F') cp |= uint32_t(hc - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) noexcept {
        skip_ws();
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        uint64_t v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            v = v * 10ULL + uint64_t(*p_++ - '0');
        }
        out = v;
        return true;
    }

    bool skip_value() {
        const char ch = peek();
        if (ch == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (ch == '{') {
            ++p_;
            if (consume('}')) return true;
            std::string k;
            while (true) {
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (ch == '[') {
            ++p_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        const char* start = p_;
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
            ++p_;
        }
        return p_ > start;
    }

    bool parse_scalar_as_string(std::string& out) {
        const char ch = peek();
        if (ch == '"') return parse_string(out);
        if (ch == '{' || ch == '[') {
            out.clear();
            return skip_value();
        }
        const char* start = p_;
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
            ++p_;
        }
        if (p_ == start) return false;
        out.assign(start, static_cast<size_t>(p_ - start));
        return true;
    }

private:
    const char* p_;
    const char* end_;
};

inline bool parse_safetensors_header(
    const std::string& json,
    std::unordered_map<std::string, TensorEntry>& tensors,
    std::unordered_map<std::string, std::string>& meta_kv,
    std::string* err)
{
    tensors.clear();
    meta_kv.clear();
    JsonCursor cur(json.data(), json.size());
    if (!cur.consume('{')) {
        if (err) *err = "safetensors header must start with '{'";
        return false;
    }
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) {
            if (err) *err = "malformed safetensors header key";
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.consume('{')) {
                if (err) *err = "malformed __metadata__ object";
                return false;
            }
            if (!cur.consume('}')) {
                while (true) {
                    std::string mk, mv;
                    if (!cur.parse_string(mk) || !cur.consume(':') || !cur.parse_scalar_as_string(mv)) {
                        if (err) *err = "malformed __metadata__ entry";
                        return false;
                    }
                    meta_kv.emplace(std::move(mk), std::move(mv));
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        if (err) *err = "expected ',' or '}' in __metadata__";
                        return false;
                    }
                }
            }
        } else {
            if (!cur.consume('{')) {
                if (err) *err = "expected object for tensor: " + key;
                return false;
            }
            TensorEntry e;
            bool has_dtype = false, has_shape = false, has_offsets = false;
            if (!cur.consume('}')) {
                while (true) {
                    std::string fk;
                    if (!cur.parse_string(fk) || !cur.consume(':')) {
                        if (err) *err = "malformed field in tensor: " + key;
                        return false;
                    }
                    if (fk == "dtype") {
                        if (!cur.parse_string(e.dtype)) {
                            if (err) *err = "invalid dtype for tensor: " + key;
                            return false;
                        }
                        has_dtype = true;
                    } else if (fk == "shape") {
                        if (!cur.consume('[')) {
                            if (err) *err = "invalid shape for tensor: " + key;
                            return false;
                        }
                        if (!cur.consume(']')) {
                            while (true) {
                                uint64_t d = 0;
                                if (!cur.parse_uint64(d)) {
                                    if (err) *err = "invalid shape dim for tensor: " + key;
                                    return false;
                                }
                                e.shape.push_back(d);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) {
                                    if (err) *err = "expected ',' or ']' in shape for tensor: " + key;
                                    return false;
                                }
                            }
                        }
                        has_shape = true;
                    } else if (fk == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_uint64(e.off_begin) ||
                            !cur.consume(',') || !cur.parse_uint64(e.off_end) || !cur.consume(']')) {
                            if (err) *err = "invalid data_offsets for tensor: " + key;
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) {
                            if (err) *err = "failed skipping field in tensor: " + key;
                            return false;
                        }
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        if (err) *err = "expected ',' or '}' in tensor: " + key;
                        return false;
                    }
                }
            }
            if (!has_dtype || !has_shape || !has_offsets || e.off_end < e.off_begin) {
                if (err) *err = "incomplete entry for tensor: " + key;
                return false;
            }
            if (!tensors.emplace(std::move(key), std::move(e)).second) {
                if (err) *err = "duplicate safetensors tensor";
                return false;
            }
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            if (err) *err = "expected ',' or '}' in safetensors header";
            return false;
        }
    }
    return true;
}

inline bool parse_flat_json_object(
    const std::string& json,
    std::unordered_map<std::string, std::string>& kv,
    std::string* err)
{
    kv.clear();
    JsonCursor cur(json.data(), json.size());
    if (!cur.consume('{')) {
        if (err) *err = "config_json must start with '{'";
        return false;
    }
    if (cur.consume('}')) return true;
    while (true) {
        std::string k, v;
        if (!cur.parse_string(k) || !cur.consume(':') || !cur.parse_scalar_as_string(v)) {
            if (err) *err = "malformed config_json field";
            return false;
        }
        kv.emplace(std::move(k), std::move(v));
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            if (err) *err = "expected ',' or '}' in config_json";
            return false;
        }
    }
    return true;
}

// Wave-82 P0: strict JSON-boolean decoder for the --macro-rescue-fixes metadata keys that
// train_trueloop_v4_nested_g4.py::_resolve_macro_rescue_overrides writes into safetensors
// config_json (json.dumps(TrueLoopV4Config.to_dict()) -> Python bool => "true"/"false").
// Only the exact tokens "true" / "1" enable a flag; a missing key, "false", "0", "null", an
// empty value, or any malformed token fails closed to legacy=false (Step-232 behavior).
inline bool json_flag_true(const std::unordered_map<std::string, std::string>& kv, const char* key) noexcept {
    const auto it = kv.find(key);
    if (it == kv.end()) return false;
    return it->second == "true" || it->second == "1";
}

struct MacroRescueFlags {
    bool no_combine_anchor = false;
    bool decouple_reentry_gate = false;
    bool fix_eta_clamp = false;
};

inline MacroRescueFlags parse_macro_rescue_flags(
    const std::unordered_map<std::string, std::string>& kv) noexcept
{
    MacroRescueFlags f;
    f.no_combine_anchor   = json_flag_true(kv, "macro_no_combine_anchor");
    f.decouple_reentry_gate = json_flag_true(kv, "macro_decouple_reentry_gate");
    f.fix_eta_clamp       = json_flag_true(kv, "macro_fix_eta_clamp");
    return f;
}

inline void apply_macro_rescue_flags(const MacroRescueFlags& f, V4MacroBankHost& b) noexcept {
    b.no_combine_anchor     = f.no_combine_anchor;
    b.decouple_reentry_gate = f.decouple_reentry_gate;
    b.fix_eta_clamp         = f.fix_eta_clamp;
}

// Host-derived kernel-argument scalars for the rescue flags. Every HIP kernel signature stays
// unchanged: the flags only select which constant is passed in the existing float argument.
//   combine_anchor : combine_step anchor beta. macro_no_combine_anchor -> 0.0f so the
//                    `anc = (beta>0) ? beta*(xe-sp) : 0` term is exactly 0 (Python skips the add).
//                    prepare_reentry keeps using beta_anchor for s_base (Python keeps it there).
//   erase_gate     : prepare_reentry beta_e = sigmoid(erase) * erase_gate.
//                    decoupled -> 0.25 (Python `* 0.25`); legacy -> |tanh(loop_gate)|.
//   wr_gate        : prepare_reentry wr = clip_rld(wr_raw, s_base) * wr_gate.
//                    decoupled -> 1.0 (Python un-gated); legacy -> tanh(loop_gate).
// combine_step's step_scale = alpha_step * eta * tanh(loop_gate) is NOT touched by the decouple
// flag (Python combine_step always uses g_outer = tanh(loop_gate)); eta is pre-folded on host.
struct MacroRescueScalars {
    float combine_anchor = 0.0f;
    float erase_gate = 0.0f;
    float wr_gate = 0.0f;
};

inline MacroRescueScalars macro_rescue_scalars(const V4MacroBankHost& b) noexcept {
    MacroRescueScalars s;
    s.combine_anchor = b.no_combine_anchor ? 0.0f : b.beta_anchor;
    s.erase_gate     = b.decouple_reentry_gate ? 0.25f : b.abs_g_tanh;
    s.wr_gate        = b.decouple_reentry_gate ? 1.0f : b.g_tanh;
    return s;
}

inline bool read_tensor_f32(
    std::FILE* fp,
    uint64_t data_base,
    uint64_t payload_bytes,
    const std::unordered_map<std::string, TensorEntry>& tensors,
    const std::string& key,
    const std::vector<uint64_t>& expected_shape,
    std::vector<float>& out,
    std::string* err)
{
    const auto it = tensors.find(key);
    if (it == tensors.end()) {
        if (err) *err = "missing required tensor: " + key;
        return false;
    }
    const TensorEntry& e = it->second;
    if (e.shape != expected_shape) {
        if (err) *err = "shape mismatch for tensor: " + key;
        return false;
    }
    size_t elems = 1;
    for (uint64_t d : expected_shape) elems *= static_cast<size_t>(d);

    uint64_t expect_bytes = 0;
    if (e.dtype == "F32") expect_bytes = static_cast<uint64_t>(elems) * 4ULL;
    else if (e.dtype == "BF16" || e.dtype == "F16") expect_bytes = static_cast<uint64_t>(elems) * 2ULL;
    else {
        if (err) *err = "unsupported dtype '" + e.dtype + "' for tensor: " + key + " (expected F32, F16 or BF16)";
        return false;
    }
    if (e.off_end < e.off_begin || (e.off_end - e.off_begin) != expect_bytes || e.off_end > payload_bytes) {
        if (err) *err = "invalid data_offsets for tensor: " + key;
        return false;
    }
    const uint64_t seek_off = data_base + e.off_begin;
    if (std::fseek(fp, static_cast<long>(seek_off), SEEK_SET) != 0) {
        if (err) *err = "fseek failed for tensor: " + key;
        return false;
    }
    out.resize(elems);
    if (e.dtype == "F32") {
        if (std::fread(out.data(), 4u, elems, fp) != elems) {
            if (err) *err = "short F32 read for tensor: " + key;
            return false;
        }
    } else {
        std::vector<uint16_t> raw(elems);
        if (std::fread(raw.data(), 2u, elems, fp) != elems) {
            if (err) *err = "short 16-bit read for tensor: " + key;
            return false;
        }
        for (size_t i = 0; i < elems; ++i) out[i] = e.dtype == "F16" ? f16_to_f32(raw[i]) : bf16_to_f32(raw[i]);
    }
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(out[i])) {
            if (err) *err = "non-finite value detected in tensor: " + key;
            return false;
        }
    }
    return true;
}

inline void prefold_micro_pass_into(const V4MicroBankHost& w, int pass_idx, V4MicroPassConsts& out) {
    out = V4MicroPassConsts{};
    out.pass_idx = pass_idx;
    const float rf = static_cast<float>(std::max(0, pass_idx));
    const float f_raw[kCondRawDim] = {
        1.0f / (rf + 1.0f),
        std::log(rf + 1.0f) / std::log(17.0f),
        std::sin(rf * 0.7853981633974483f),
        std::cos(rf * 0.7853981633974483f),
        1.0f
    };
    float mid[kCondMidDim];
    for (int i = 0; i < kCondMidDim; ++i) {
        float acc = w.c_mlp0_b[static_cast<size_t>(i)];
        const float* row = w.c_mlp0_w.data() + static_cast<size_t>(i) * kCondRawDim;
        for (int k = 0; k < kCondRawDim; ++k) acc += row[k] * f_raw[k];
        mid[i] = silu_f32(acc);
    }
    float c_base[kCondDim];
    for (int i = 0; i < kCondDim; ++i) {
        float acc = w.c_mlp2_b[static_cast<size_t>(i)];
        const float* row = w.c_mlp2_w.data() + static_cast<size_t>(i) * kCondMidDim;
        for (int k = 0; k < kCondMidDim; ++k) acc += row[k] * mid[k];
        c_base[i] = silu_f32(acc);
    }

    out.film_gamma.resize(static_cast<size_t>(kNumL3Pairs) * kDim);
    out.film_beta.resize(static_cast<size_t>(kNumL3Pairs) * kDim);
    out.erase0_b_folded.resize(static_cast<size_t>(kNumL3Pairs) * kMicroHid);
    out.reentry_down_b_folded.resize(static_cast<size_t>(kNumL3Pairs) * kMicroRank);
    out.tok0_b_folded.resize(static_cast<size_t>(kNumL3Pairs) * kMicroHid);

    // two_stage_eta=false: pass_r=2 -> 2/3, pass_r=3 -> 2/4 = 0.50, pass_r=4 -> 2/5 = 0.40
    const float base_eta = std::min(1.0f, 2.0f / (rf + 1.0f));
    for (int slot = 0; slot < kNumL3Pairs; ++slot) {
        float* c = out.cond.data() + static_cast<size_t>(slot) * kCondDim;
        const float* pe = w.pair_emb.data() + static_cast<size_t>(slot) * kCondDim;
        for (int k = 0; k < kCondDim; ++k) c[k] = c_base[k] + pe[k];

        float* gm = out.film_gamma.data() + static_cast<size_t>(slot) * kDim;
        float* bt = out.film_beta.data() + static_cast<size_t>(slot) * kDim;
        for (int d = 0; d < kDim; ++d) {
            float ag = w.film_b[static_cast<size_t>(d)];
            const float* rg = w.film_w.data() + static_cast<size_t>(d) * kCondDim;
            float ab = w.film_b[static_cast<size_t>(kDim + d)];
            const float* rb = w.film_w.data() + static_cast<size_t>(kDim + d) * kCondDim;
            for (int k = 0; k < kCondDim; ++k) {
                ag += rg[k] * c[k];
                ab += rb[k] * c[k];
            }
            gm[d] = ag;
            bt[d] = ab;
        }

        float ea = w.eta_b[0];
        for (int k = 0; k < kCondDim; ++k) ea += w.eta_w[static_cast<size_t>(k)] * c[k];
        out.eta[static_cast<size_t>(slot)] = std::clamp(base_eta * 2.0f * sigmoid_f32(ea), 0.0f, 1.0f);

        float* eb = out.erase0_b_folded.data() + static_cast<size_t>(slot) * kMicroHid;
        for (int i = 0; i < kMicroHid; ++i) {
            float acc = w.erase0_b_raw[static_cast<size_t>(i)];
            const float* wc = w.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            eb[i] = acc;
        }
        float* rb = out.reentry_down_b_folded.data() + static_cast<size_t>(slot) * kMicroRank;
        for (int i = 0; i < kMicroRank; ++i) {
            float acc = 0.0f;
            const float* wc = w.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            rb[i] = acc;
        }
        float* tb = out.tok0_b_folded.data() + static_cast<size_t>(slot) * kMicroHid;
        for (int i = 0; i < kMicroHid; ++i) {
            float acc = w.tok0_b_raw[static_cast<size_t>(i)];
            const float* wc = w.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim) + (2 * kFlatDim);
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            tb[i] = acc;
        }
    }
}

inline void prefold_pass_m2(V4MicroBankHost& w) {
    // Strip conditioning columns once (row-major [out, in_x + cond]).
    w.erase0_w.resize(static_cast<size_t>(kMicroHid) * kFlatDim);
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(w.erase0_w.data() + static_cast<size_t>(i) * kFlatDim,
                    w.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    w.reentry_down_w.resize(static_cast<size_t>(kMicroRank) * kFlatDim);
    for (int i = 0; i < kMicroRank; ++i) {
        std::memcpy(w.reentry_down_w.data() + static_cast<size_t>(i) * kFlatDim,
                    w.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    w.tok0_w.resize(static_cast<size_t>(kMicroHid) * (2 * kFlatDim));
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(w.tok0_w.data() + static_cast<size_t>(i) * (2 * kFlatDim),
                    w.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim),
                    static_cast<size_t>(2 * kFlatDim) * sizeof(float));
    }

    w.g_tanh = std::tanh(w.loop_gate);
    w.abs_g_tanh = std::fabs(w.g_tanh);

    // Pre-fold pass_idx=2 directly into legacy *_m2 fields (100% bit-identical to prior code).
    V4MicroPassConsts m2;
    prefold_micro_pass_into(w, 2, m2);
    w.cond_m2 = m2.cond;
    w.eta_m2 = m2.eta;
    w.film_gamma_m2 = std::move(m2.film_gamma);
    w.film_beta_m2 = std::move(m2.film_beta);
    w.erase0_b_folded_m2 = std::move(m2.erase0_b_folded);
    w.reentry_down_b_folded_m2 = std::move(m2.reentry_down_b_folded);
    w.tok0_b_folded_m2 = std::move(m2.tok0_b_folded);

    // Wave-65: pre-fold pass_idx=3 for real k_micro=3 (3x1 / 3x2 / 3x4).
    prefold_micro_pass_into(w, 3, w.pass_m3);
}

inline void rms_norm_streams_cpu(const float* x, float* out) noexcept {
    for (int s = 0; s < kNumStreams; ++s) {
        const float* xs = x + static_cast<size_t>(s) * kDim;
        float* os = out + static_cast<size_t>(s) * kDim;
        double sq = 0.0;
        for (int d = 0; d < kDim; ++d) sq += double(xs[d]) * double(xs[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / double(kDim)) + kRmsEps);
        for (int d = 0; d < kDim; ++d) os[d] = xs[d] * inv;
    }
}

inline void clip_rld_streams_cpu(float* delta, const float* ref) noexcept {
    for (int s = 0; s < kNumStreams; ++s) {
        float* ds = delta + static_cast<size_t>(s) * kDim;
        const float* rs = ref + static_cast<size_t>(s) * kDim;
        double dsq = 0.0, rsq = 0.0;
        for (int d = 0; d < kDim; ++d) {
            dsq += double(ds[d]) * double(ds[d]);
            rsq += double(rs[d]) * double(rs[d]);
        }
        const float d_norm = std::max(std::sqrt(static_cast<float>(dsq)), kRmsEps);
        const float r_norm = std::max(std::sqrt(static_cast<float>(rsq)), kRmsEps);
        const float scale = std::min(1.0f, (kRldMax * r_norm) / d_norm);
        for (int d = 0; d < kDim; ++d) ds[d] *= scale;
    }
}

struct AdapterIndex {
    std::unordered_map<std::string, detail::TensorEntry> tensors;
    std::unordered_map<std::string, std::string> meta_kv;
    uint64_t data_base = 0, payload_bytes = 0;
};

inline bool read_index(std::FILE* fp, AdapterIndex& index, std::string* sha_out, std::string* err) {
    if (!fp || std::fseek(fp, 0, SEEK_END) != 0) {
        if (err) *err = "fseek failed on V4 adapter";
        return false;
    }
    const long fsize_l = std::ftell(fp);
    if (fsize_l < 8L) {
        if (err) *err = "V4 adapter file too small";
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(fsize_l);
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        if (err) *err = "fseek(0) failed on V4 adapter";
        return false;
    }

    // Compute exact file SHA-256 once at load.
    if (sha_out) {
        detail::Sha256 sha;
        std::vector<uint8_t> chunk(1u << 20);
        size_t nr = 0;
        while ((nr = std::fread(chunk.data(), 1u, chunk.size(), fp)) > 0) {
            sha.update(chunk.data(), nr);
        }
        *sha_out = sha.final_hex();
        if (std::fseek(fp, 0, SEEK_SET) != 0) {
            if (err) *err = "fseek(0) after SHA-256 failed";
            return false;
        }
    }

    uint8_t len_le[8]{};
    if (std::fread(len_le, 1u, 8u, fp) != 8u) {
        if (err) *err = "failed to read safetensors header length";
        return false;
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= uint64_t(len_le[i]) << (8 * i);
    constexpr uint64_t kMaxHeaderBytes = 16ULL << 20;
    if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || 8u + hdr_len > file_bytes) {
        if (err) *err = "invalid safetensors header length";
        return false;
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (std::fread(hdr_json.data(), 1u, hdr_json.size(), fp) != hdr_json.size()) {
        if (err) *err = "failed to read safetensors header JSON";
        return false;
    }

    index.data_base = 8u + hdr_len;
    index.payload_bytes = file_bytes - index.data_base;
    return parse_safetensors_header(hdr_json, index.tensors, index.meta_kv, err);
}

inline bool read_halt_head(std::FILE* fp, const AdapterIndex& index, HaltHeadHost& out, std::string* err) {
    const std::string prefix = "adapter.halt_head.net.";
    const auto& tensors = index.tensors;
    const bool present = std::any_of(tensors.begin(), tensors.end(), [](const auto& entry) {
        return entry.first.rfind("adapter.halt_head.", 0) == 0;
    });
    if (!present) return true;
    HaltHeadHost head;
    auto read = [&](const char* name, std::vector<uint64_t> shape, std::vector<float>& data) {
        const auto key = prefix + name;
        if (!read_tensor_f32(fp, index.data_base, index.payload_bytes, tensors, key, shape, data, err))
            return false;
        const auto& e = tensors.at(key);
        for (const auto& [other, t] : tensors) {
            if (other != key && t.off_begin < e.off_end && e.off_begin < t.off_end && t.off_begin < t.off_end) {
                if (err) *err = "overlapping tensor: " + key;
                return false;
            }
        }
        return true;
    };
    if (!read("0.weight", {kHaltHidden, kDim}, head.w0) || !read("0.bias", {kHaltHidden}, head.b0) ||
        !read("2.weight", {1, kHaltHidden}, head.w2) || !read("2.bias", {1}, head.b2)) return false;
    out = std::move(head);
    return true;
}

inline bool read_macro_bank(std::FILE* fp, const AdapterIndex& index,
                            const std::string& prefix, float beta_anchor,
                            V4MacroBankHost& out, std::string* err) {
    out = V4MacroBankHost{};
    const bool present = std::any_of(index.tensors.begin(), index.tensors.end(), [&](const auto& entry) {
        return entry.first.rfind(prefix, 0) == 0;
    });
    if (!present) return true; // optional when loading micro-only adapters

    V4MacroBankHost b;
    b.prefix = prefix;
    b.beta_anchor = beta_anchor;
    b.alpha_step = 1.0f;
    std::vector<float> tmp;
    auto req = [&](const char* name, std::vector<uint64_t> shape, std::vector<float>& dst) -> bool {
        return read_tensor_f32(fp, index.data_base, index.payload_bytes, index.tensors, prefix + name, shape, dst, err);
    };
    if (!req("loop_gate", {1}, tmp)) return false;
    b.loop_gate = tmp[0];
    b.g_tanh = std::tanh(b.loop_gate);
    b.abs_g_tanh = std::fabs(b.g_tanh);
    if (!req("cross_stream_matrix", {3, 3}, tmp)) return false;
    std::copy_n(tmp.data(), 9, b.cross_stream.data());

    if (!req("c_mlp.0.weight", {32, 5}, b.c_mlp0_w)) return false;
    if (!req("c_mlp.0.bias",   {32},    b.c_mlp0_b)) return false;
    if (!req("c_mlp.2.weight", {16, 32}, b.c_mlp2_w)) return false;
    if (!req("c_mlp.2.bias",   {16},    b.c_mlp2_b)) return false;
    if (!req("film_proj.weight", {6144, 16}, b.film_w)) return false;
    if (!req("film_proj.bias",   {6144},     b.film_b)) return false;
    if (!req("eta_head.weight",  {1, 16},    b.eta_w)) return false;
    if (!req("eta_head.bias",    {1},        b.eta_b)) return false;
    if (!req("erase_net.0.weight", {kMacroHid, kFlatDim + kCondDim}, b.erase0_w_full)) return false;
    if (!req("erase_net.0.bias",   {kMacroHid},                      b.erase0_b_raw)) return false;
    if (!req("erase_net.2.weight", {kFlatDim, kMacroHid},            b.erase2_w)) return false;
    if (!req("erase_net.2.bias",   {kFlatDim},                       b.erase2_b)) return false;
    if (!req("reentry_down.weight",{kMacroRank, kFlatDim + kCondDim}, b.reentry_down_w_full)) return false;
    if (!req("reentry_up.weight",  {kFlatDim, kMacroRank},            b.reentry_up_w)) return false;
    if (!req("delta_cond_down.weight", {kMacroRank, kFlatDim}, b.delta_down_w)) return false;
    if (!req("delta_cond_up.weight",   {kFlatDim, kMacroRank}, b.delta_up_w)) return false;
    if (!req("tok_gate_net.0.weight",  {kMicroHid, 2 * kFlatDim + kCondDim}, b.tok0_w_full)) return false;
    if (!req("tok_gate_net.0.bias",    {kMicroHid},                          b.tok0_b_raw)) return false;
    if (!req("tok_gate_net.2.weight",  {kFlatDim, kMicroHid},                b.tok2_w)) return false;
    if (!req("tok_gate_net.2.bias",    {kFlatDim},                           b.tok2_b)) return false;

    // Strip conditioning columns once
    b.erase0_w.resize(static_cast<size_t>(kMacroHid) * kFlatDim);
    for (int i = 0; i < kMacroHid; ++i) {
        std::memcpy(b.erase0_w.data() + static_cast<size_t>(i) * kFlatDim,
                    b.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    b.reentry_down_w.resize(static_cast<size_t>(kMacroRank) * kFlatDim);
    for (int i = 0; i < kMacroRank; ++i) {
        std::memcpy(b.reentry_down_w.data() + static_cast<size_t>(i) * kFlatDim,
                    b.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    b.tok0_w.resize(static_cast<size_t>(kMicroHid) * (2 * kFlatDim));
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(b.tok0_w.data() + static_cast<size_t>(i) * (2 * kFlatDim),
                    b.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim),
                    static_cast<size_t>(2 * kFlatDim) * sizeof(float));
    }
    b.loaded = true;
    out = std::move(b);
    return true;
}

} // namespace detail

inline bool load_halt_head(std::FILE* fp, HaltHeadHost& out, std::string* err = nullptr) {
    out = {};
    detail::AdapterIndex index;
    return detail::read_index(fp, index, nullptr, err) && detail::read_halt_head(fp, index, out, err);
}

inline bool load_v4_macro_banks_safetensors(
    const std::string& path,
    V4MacroBankHost& bank_p2,
    V4MacroBankHost& bank_ref,
    std::string* err = nullptr)
{
    bank_p2 = V4MacroBankHost{};
    bank_ref = V4MacroBankHost{};
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "failed to open V4 adapter for macro banks: " + path;
        return false;
    }
    struct FileGuard {
        std::FILE* f = nullptr;
        ~FileGuard() noexcept { if (f) std::fclose(f); }
    } guard{fp};

    detail::AdapterIndex index;
    if (!detail::read_index(fp, index, nullptr, err)) return false;
    const auto sit = index.meta_kv.find("schema_version");
    if (sit == index.meta_kv.end() || sit->second != "trueloop_v4_nested_v1") {
        if (err) *err = "unexpected schema_version for macro banks";
        return false;
    }
    float beta_p2 = 0.0f;
    float beta_ref = kBetaAnchor;
    detail::MacroRescueFlags rescue{}; // Wave-82 P0: --macro-rescue-fixes (absent -> all false == legacy)
    const auto cit = index.meta_kv.find("config_json");
    if (cit != index.meta_kv.end() && !cit->second.empty()) {
        std::unordered_map<std::string, std::string> ckv;
        if (!detail::parse_flat_json_object(cit->second, ckv, err)) return false;
        if (auto it = ckv.find("beta_p2"); it != ckv.end() && !it->second.empty() && it->second != "null") {
            beta_p2 = std::strtof(it->second.c_str(), nullptr);
        } else if (auto it2 = ckv.find("beta_macro_p2"); it2 != ckv.end() && !it2->second.empty()) {
            beta_p2 = std::strtof(it2->second.c_str(), nullptr);
        }
        if (auto it = ckv.find("beta_macro_ref"); it != ckv.end() && !it->second.empty()) {
            beta_ref = std::strtof(it->second.c_str(), nullptr);
        }
        rescue = detail::parse_macro_rescue_flags(ckv);
    }
    if (!detail::read_macro_bank(fp, index, "adapter.bank_p2.", beta_p2, bank_p2, err)) return false;
    if (!detail::read_macro_bank(fp, index, "adapter.bank_ref.", beta_ref, bank_ref, err)) return false;
    detail::apply_macro_rescue_flags(rescue, bank_p2);
    detail::apply_macro_rescue_flags(rescue, bank_ref);
    return true;
}

inline bool prefold_micro_pass(const V4MicroBankHost& w, int pass_idx, V4MicroPassConsts& out) {
    if (!w.loaded || pass_idx < 2 || pass_idx > kMaxSupportedKMicro) return false;
    detail::prefold_micro_pass_into(w, pass_idx, out);
    return true;
}

inline constexpr int kMacroSpanBlocks = 36;
inline constexpr int kDsaQDim = 4096;
inline constexpr int kDsaHeadDim = 256;
inline constexpr int kDsaKvHeads = 1;
inline constexpr int kDsaKvDim = kDsaKvHeads * kDsaHeadDim;
inline constexpr int kMaxDsaQoRank = 64;
inline constexpr int kMaxMarlinRank = 128;
inline constexpr int kMaxMarlinShortlist = 64;
inline constexpr int kMarlinTopkSplits = 16;
inline constexpr int kMaxGrRank = 64;
inline constexpr int kBaselineV4TensorCount = 71; // 23 bank_micro + 4 halt_head + 22 bank_p2 + 22 bank_ref
inline constexpr int kFullP0bTensorCount = 137;   // 4 pass_attnres + 1 pass_film + 32 dsa_qo_p2 + 32 dsa_qo_ref + 3 marlin + 64 good_readers + 1 sinkloop_affine

// Wave-84 Track F + Wave-85 T2: optional full P0-B parity modules for Session-2 V4 3x2 rtr_ro
// adapters (0 B VRAM & 0 extra kernels when NEFON_V4_MACRO_P0B_HOOKS=0 && NEFON_V4_MACRO_P0B_FULL=0).
// Covers all 137 P0-B tensors on top of the 71 baseline tensors = 208/208 total.
struct V4MacroP0bHost {
    std::string kv_policy;
    int loaded_p0b_tensor_count = 0;

    // 1. PassBlockAttnRes (4 tensors, r=2 uses si=0)
    bool has_pass_attnres = false;
    std::vector<float> ar_queries, ar_key_norm_w; // [3, 3072]
    float ar_gate = 0.0f, ar_logit_scale = 0.0f;

    // 2. PerBlockPassFiLM (1 tensor, [36, n_extra, 2, 3072], r=2 uses si=0)
    bool has_pass_film = false;
    std::vector<float> film_gamma, film_beta;     // [36, 3072]

    // 3. DSA-Hub Q/O low-rank deltas (32 tensors each for bank_p2 and bank_ref)
    bool has_dsa_qo_p2 = false;
    int dsa_qo_p2_rank = 0;
    std::vector<float> dsa_qo_p2_qa; // [8, r, 3072]
    std::vector<float> dsa_qo_p2_qb; // [8, 4096, r]
    std::vector<float> dsa_qo_p2_oa; // [8, r, 4096]
    std::vector<float> dsa_qo_p2_ob; // [8, 3072, r]

    bool has_dsa_qo_ref = false;
    int dsa_qo_ref_rank = 0;
    std::vector<float> dsa_qo_ref_qa; // [8, r, 3072]
    std::vector<float> dsa_qo_ref_qb; // [8, 4096, r]
    std::vector<float> dsa_qo_ref_oa; // [8, r, 4096]
    std::vector<float> dsa_qo_ref_ob; // [8, 3072, r]

    // 4. MarlinManifoldBridge (3 tensors: down, up, gate)
    bool has_marlin_bridge = false;
    int marlin_rank = 0;
    int marlin_shortlist_k = 64;
    float marlin_temp = 0.5f;
    float marlin_anchor_beta = 0.0f;
    bool marlin_apply_readout_norm = false;
    bool marlin_all_macro_passes = false;
    std::vector<float> marlin_down; // [rank, 3072]
    std::vector<float> marlin_up;   // [3072, rank]
    float marlin_gate = 0.0f;

    // 5. GoodReadersGates (64 tensors: 8 hubs x {write_net, read_net} x {0.w, 0.b, 2.w, 2.b})
    bool has_good_readers = false;
    int gr_rank = 0;
    std::vector<float> gr_w_w0, gr_w_b0, gr_w_w2, gr_w_b2; // [8, gr, 3072], [8, gr], [8, gr], [8]
    std::vector<float> gr_r_w0, gr_r_b0, gr_r_w2, gr_r_b2;

    // 6. SinkLoop NoPE key affine (1 tensor, [8, n_extra, 2, 256]; active only when kv_policy=="sinkloop")
    bool has_sinkloop_affine = false;
    int sinkloop_n_extra = 0;
    std::vector<float> sinkloop_scale, sinkloop_shift;         // [8, 256] (si=0, r=2)
    std::vector<float> sinkloop_scale_ref, sinkloop_shift_ref; // [8, 256] (si=1, r>=3, if n_extra>=2)
};

struct V4MacroP0bDevice {
    void* base = nullptr;
    size_t bytes = 0;
    size_t dsa_qo_ref_bytes = 0;

    bool has_pass_attnres = false, has_pass_film = false;
    const float *ar_queries = nullptr, *ar_key_norm_w = nullptr;
    float ar_scale = 0.0f, ar_g_tanh = 0.0f;
    const float *film_gamma = nullptr, *film_beta = nullptr;

    bool has_dsa_qo_p2 = false, has_dsa_qo_ref = false;
    int dsa_qo_p2_rank = 0, dsa_qo_ref_rank = 0;
    const float *dsa_qo_p2_qa = nullptr, *dsa_qo_p2_qb = nullptr;
    const float *dsa_qo_p2_oa = nullptr, *dsa_qo_p2_ob = nullptr;
    const float *dsa_qo_ref_qa = nullptr, *dsa_qo_ref_qb = nullptr;
    const float *dsa_qo_ref_oa = nullptr, *dsa_qo_ref_ob = nullptr;

    bool has_marlin_bridge = false;
    int marlin_rank = 0, marlin_shortlist_k = 64;
    float marlin_temp = 0.5f, marlin_anchor_beta = 0.0f, marlin_g_tanh = 0.0f;
    bool marlin_apply_readout_norm = false;
    const float *marlin_down = nullptr, *marlin_up = nullptr;

    bool has_good_readers = false;
    int gr_rank = 0;
    const float *gr_w_w0 = nullptr, *gr_w_b0 = nullptr, *gr_w_w2 = nullptr, *gr_w_b2 = nullptr;
    const float *gr_r_w0 = nullptr, *gr_r_b0 = nullptr, *gr_r_w2 = nullptr, *gr_r_b2 = nullptr;

    bool has_sinkloop_affine = false;
    const float *sinkloop_scale = nullptr, *sinkloop_shift = nullptr;
    const float *sinkloop_scale_ref = nullptr, *sinkloop_shift_ref = nullptr;

    void release() noexcept {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (base) (void)cudaFree(base);
#endif
        *this = V4MacroP0bDevice{};
    }
};

namespace detail {

inline bool parse_json_float_strict(
    const std::unordered_map<std::string, std::string>& kv,
    const char* key,
    bool allow_null,
    bool& present_non_null,
    float& out,
    std::string* err)
{
    present_non_null = false;
    const auto it = kv.find(key);
    if (it == kv.end()) return true;
    const std::string& s = it->second;
    if (s.empty() || s == "null") {
        if (allow_null) return true;
        if (err) *err = std::string("null/empty float for config_json key: ") + key;
        return false;
    }
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) {
        if (err) *err = std::string("invalid float for config_json key: ") + key;
        return false;
    }
    present_non_null = true;
    out = v;
    return true;
}

inline bool parse_json_int_strict(
    const std::unordered_map<std::string, std::string>& kv,
    const char* key,
    bool& present,
    int& out,
    std::string* err)
{
    present = false;
    const auto it = kv.find(key);
    if (it == kv.end()) return true;
    const std::string& s = it->second;
    if (s.empty() || s == "null") {
        if (err) *err = std::string("null/empty int for config_json key: ") + key;
        return false;
    }
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        if (err) *err = std::string("invalid int for config_json key: ") + key;
        return false;
    }
    present = true;
    out = static_cast<int>(v);
    return true;
}

inline bool check_no_tensor_overlaps(
    const std::unordered_map<std::string, TensorEntry>& tensors,
    uint64_t payload_bytes,
    std::string* err)
{
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(tensors.size());
    for (const auto& [name, e] : tensors) {
        if (e.off_end < e.off_begin || e.off_end > payload_bytes) {
            if (err) *err = "out-of-bounds data_offsets for tensor: " + name;
            return false;
        }
        if (e.off_end > e.off_begin) ranges.emplace_back(e.off_begin, e.off_end);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            if (err) *err = "overlapping tensor byte ranges in safetensors payload";
            return false;
        }
    }
    return true;
}

inline int count_prefix_tensors(
    const std::unordered_map<std::string, TensorEntry>& tensors,
    const std::string& prefix) noexcept
{
    int cnt = 0;
    for (const auto& [k, _] : tensors) {
        if (k.rfind(prefix, 0) == 0) ++cnt;
    }
    return cnt;
}

inline bool load_dsa_qo_group(
    std::FILE* fp,
    const AdapterIndex& index,
    const std::string& prefix,
    bool& has_out,
    int& rank_out,
    std::vector<float>& qa_out,
    std::vector<float>& qb_out,
    std::vector<float>& oa_out,
    std::vector<float>& ob_out,
    int& tensor_count_accum,
    std::string* err)
{
    has_out = false;
    rank_out = 0;
    const auto& T = index.tensors;
    const int found = count_prefix_tensors(T, prefix);
    if (found == 0) return true;
    constexpr int kExpected = kNumL3Pairs * 4;
    if (found != kExpected) {
        if (err) *err = "incomplete/unexpected tensor count under " + prefix +
                        " (got " + std::to_string(found) + ", expected " + std::to_string(kExpected) + ")";
        return false;
    }
    const std::string k0 = prefix + "0.q_a.weight";
    const auto it0 = T.find(k0);
    if (it0 == T.end() || it0->second.shape.size() != 2 ||
        it0->second.shape[0] < 1 || it0->second.shape[0] > uint64_t(kMaxDsaQoRank) ||
        it0->second.shape[1] != uint64_t(kDim)) {
        if (err) *err = "bad shape for " + k0;
        return false;
    }
    const uint64_t r = it0->second.shape[0];
    qa_out.resize(size_t(kNumL3Pairs) * size_t(r) * kDim);
    qb_out.resize(size_t(kNumL3Pairs) * kDsaQDim * size_t(r));
    oa_out.resize(size_t(kNumL3Pairs) * size_t(r) * kDsaQDim);
    ob_out.resize(size_t(kNumL3Pairs) * kDim * size_t(r));
    std::vector<float> tmp;
    for (int hi = 0; hi < kNumL3Pairs; ++hi) {
        const std::string hp = prefix + std::to_string(hi) + ".";
        if (!read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "q_a.weight", {r, uint64_t(kDim)}, tmp, err)) return false;
        std::copy(tmp.begin(), tmp.end(), qa_out.begin() + ptrdiff_t(size_t(hi) * size_t(r) * kDim));
        if (!read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "q_b.weight", {uint64_t(kDsaQDim), r}, tmp, err)) return false;
        std::copy(tmp.begin(), tmp.end(), qb_out.begin() + ptrdiff_t(size_t(hi) * kDsaQDim * size_t(r)));
        if (!read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "o_a.weight", {r, uint64_t(kDsaQDim)}, tmp, err)) return false;
        std::copy(tmp.begin(), tmp.end(), oa_out.begin() + ptrdiff_t(size_t(hi) * size_t(r) * kDsaQDim));
        if (!read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "o_b.weight", {uint64_t(kDim), r}, tmp, err)) return false;
        std::copy(tmp.begin(), tmp.end(), ob_out.begin() + ptrdiff_t(size_t(hi) * kDim * size_t(r)));
    }
    has_out = true;
    rank_out = static_cast<int>(r);
    tensor_count_accum += kExpected;
    return true;
}

} // namespace detail

inline bool load_v4_macro_p0b_safetensors(
    const std::string& path,
    V4MacroP0bHost& out,
    std::string* err = nullptr,
    bool load_full_modules = true)
{
    out = V4MacroP0bHost{};
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { if (err) *err = "failed to open V4 adapter for P0-B hooks: " + path; return false; }
    struct Guard { std::FILE* f; ~Guard() noexcept { if (f) std::fclose(f); } } guard{fp};
    detail::AdapterIndex index;
    if (!detail::read_index(fp, index, nullptr, err)) return false;
    const auto sit = index.meta_kv.find("schema_version");
    if (sit == index.meta_kv.end() || sit->second != "trueloop_v4_nested_v1") {
        if (err) *err = "unexpected schema_version for P0-B hooks";
        return false;
    }
    if (!detail::check_no_tensor_overlaps(index.tensors, index.payload_bytes, err)) return false;

    float beta_p2 = 0.0f;
    float marlin_temp = 0.5f;
    int marlin_shortlist_k = 64;
    bool fix_marlin_readout = false;
    bool marlin_all_macro_passes = false;
    if (const auto cit = index.meta_kv.find("config_json"); cit != index.meta_kv.end() && !cit->second.empty()) {
        std::unordered_map<std::string, std::string> ckv;
        if (!detail::parse_flat_json_object(cit->second, ckv, err)) return false;
        if (auto it = ckv.find("kv_policy"); it != ckv.end()) out.kv_policy = it->second;
        bool has_bp2 = false, has_bmp2 = false;
        float bp2 = 0.0f, bmp2 = 0.0f;
        if (!detail::parse_json_float_strict(ckv, "beta_p2", true, has_bp2, bp2, err) ||
            !detail::parse_json_float_strict(ckv, "beta_macro_p2", true, has_bmp2, bmp2, err)) return false;
        if (has_bp2) beta_p2 = bp2;
        else if (has_bmp2) beta_p2 = bmp2;

        bool has_mt = false;
        float mt = 0.5f;
        if (!detail::parse_json_float_strict(ckv, "marlin_temp", false, has_mt, mt, err)) return false;
        if (has_mt) {
            if (!(mt > 0.0f)) {
                if (err) *err = "config_json marlin_temp must be > 0";
                return false;
            }
            marlin_temp = std::max(0.05f, mt);
        }
        bool has_mk = false;
        int mk = 64;
        if (!detail::parse_json_int_strict(ckv, "marlin_shortlist_k", has_mk, mk, err)) return false;
        if (has_mk) {
            if (mk < 1 || mk > kMaxMarlinShortlist) {
                if (err) *err = "config_json marlin_shortlist_k out of [1, 64]";
                return false;
            }
            marlin_shortlist_k = mk;
        }
        fix_marlin_readout = detail::json_flag_true(ckv, "fix_marlin_readout");
        marlin_all_macro_passes = detail::json_flag_true(ckv, "marlin_all_macro_passes");
    }

    const auto& T = index.tensors;
    // 1. PassBlockAttnRes (4 tensors, r=2 uses si=0)
    const int ar_cnt = detail::count_prefix_tensors(T, "adapter.pass_attnres.");
    if (ar_cnt != 0 && ar_cnt != 4) { if (err) *err = "incomplete adapter.pass_attnres.* tensor set"; return false; }
    if (ar_cnt == 4) {
        const auto qit = T.find("adapter.pass_attnres.queries");
        if (qit == T.end() || qit->second.shape.size() != 3 ||
            qit->second.shape[0] < 1 || qit->second.shape[0] > 8 ||
            qit->second.shape[1] != kNumStreams || qit->second.shape[2] != kDim) {
            if (err) *err = "bad shape for adapter.pass_attnres.queries";
            return false;
        }
        const uint64_t ne = qit->second.shape[0];
        std::vector<float> q, kn, gt, ls;
        if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.pass_attnres.queries", {ne, kNumStreams, kDim}, q, err) ||
            !detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.pass_attnres.key_norm_weight", {ne, kNumStreams, kDim}, kn, err) ||
            !detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.pass_attnres.gates", {ne}, gt, err) ||
            !detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.pass_attnres.logit_scale", {ne}, ls, err)) return false;
        out.ar_queries.assign(q.begin(), q.begin() + kFlatDim);
        out.ar_key_norm_w.assign(kn.begin(), kn.begin() + kFlatDim);
        out.ar_gate = gt[0];
        out.ar_logit_scale = ls[0];
        out.has_pass_attnres = true;
        out.loaded_p0b_tensor_count += 4;
    }

    // 2. PerBlockPassFiLM (1 tensor, [36, n_extra, 2, 3072], r=2 uses si=0)
    if (const auto fit = T.find("adapter.pass_film"); fit != T.end()) {
        const auto& fs = fit->second.shape;
        if (fs.size() != 4 || fs[0] != kMacroSpanBlocks || fs[1] < 1 || fs[1] > 8 || fs[2] != 2 || fs[3] != kDim) {
            if (err) *err = "bad shape for adapter.pass_film";
            return false;
        }
        const uint64_t ne = fs[1];
        std::vector<float> raw;
        if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.pass_film", {kMacroSpanBlocks, ne, 2, kDim}, raw, err)) return false;
        out.film_gamma.resize(size_t(kMacroSpanBlocks) * kDim);
        out.film_beta.resize(size_t(kMacroSpanBlocks) * kDim);
        for (int bi = 0; bi < kMacroSpanBlocks; ++bi) {
            const float* src = raw.data() + size_t(bi) * size_t(ne) * 2u * kDim;
            std::copy_n(src, kDim, out.film_gamma.data() + size_t(bi) * kDim);
            std::copy_n(src + kDim, kDim, out.film_beta.data() + size_t(bi) * kDim);
        }
        out.has_pass_film = true;
        out.loaded_p0b_tensor_count += 1;
    }

    if (!load_full_modules) return true;

    // 3. DSA-Hub Q/O low-rank deltas (bank_p2: 32 tensors, bank_ref: 32 tensors)
    if (!detail::load_dsa_qo_group(
            fp, index, "adapter.dsa_qo_p2.",
            out.has_dsa_qo_p2, out.dsa_qo_p2_rank,
            out.dsa_qo_p2_qa, out.dsa_qo_p2_qb, out.dsa_qo_p2_oa, out.dsa_qo_p2_ob,
            out.loaded_p0b_tensor_count, err)) return false;
    if (!detail::load_dsa_qo_group(
            fp, index, "adapter.dsa_qo_ref.",
            out.has_dsa_qo_ref, out.dsa_qo_ref_rank,
            out.dsa_qo_ref_qa, out.dsa_qo_ref_qb, out.dsa_qo_ref_oa, out.dsa_qo_ref_ob,
            out.loaded_p0b_tensor_count, err)) return false;

    // 4. MarlinManifoldBridge (3 tensors)
    const int mb_cnt = detail::count_prefix_tensors(T, "adapter.marlin_bridge.");
    if (mb_cnt != 0 && mb_cnt != 3) {
        if (err) *err = "incomplete/unexpected adapter.marlin_bridge.* tensor set";
        return false;
    }
    if (mb_cnt == 3) {
        const auto dit = T.find("adapter.marlin_bridge.down.weight");
        if (dit == T.end() || dit->second.shape.size() != 2 ||
            dit->second.shape[0] < 1 || dit->second.shape[0] > uint64_t(kMaxMarlinRank) ||
            dit->second.shape[1] != uint64_t(kDim)) {
            if (err) *err = "bad shape for adapter.marlin_bridge.down.weight";
            return false;
        }
        const uint64_t mr = dit->second.shape[0];
        std::vector<float> gt;
        if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.marlin_bridge.down.weight", {mr, uint64_t(kDim)}, out.marlin_down, err) ||
            !detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.marlin_bridge.up.weight", {uint64_t(kDim), mr}, out.marlin_up, err) ||
            !detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.marlin_bridge.gate", {1}, gt, err)) return false;
        out.marlin_rank = static_cast<int>(mr);
        out.marlin_gate = gt[0];
        out.marlin_temp = marlin_temp;
        out.marlin_shortlist_k = marlin_shortlist_k;
        out.marlin_anchor_beta = beta_p2;
        out.marlin_apply_readout_norm = fix_marlin_readout;
        out.marlin_all_macro_passes = marlin_all_macro_passes;
        out.has_marlin_bridge = true;
        out.loaded_p0b_tensor_count += 3;
    }

    // 5. GoodReadersGates (64 tensors: 8 hubs x {write_net, read_net} x 4)
    const int gr_cnt = detail::count_prefix_tensors(T, "adapter.good_readers.");
    if (gr_cnt != 0 && gr_cnt != kNumL3Pairs * 8) {
        if (err) *err = "incomplete/unexpected adapter.good_readers.* tensor set";
        return false;
    }
    if (gr_cnt == kNumL3Pairs * 8) {
        const auto wit0 = T.find("adapter.good_readers.0.write_net.0.weight");
        if (wit0 == T.end() || wit0->second.shape.size() != 2 ||
            wit0->second.shape[0] < 4 || wit0->second.shape[0] > uint64_t(kMaxGrRank) ||
            wit0->second.shape[1] != uint64_t(kDim)) {
            if (err) *err = "bad shape for adapter.good_readers.0.write_net.0.weight";
            return false;
        }
        const uint64_t gr = wit0->second.shape[0];
        out.gr_w_w0.resize(size_t(kNumL3Pairs) * size_t(gr) * kDim);
        out.gr_w_b0.resize(size_t(kNumL3Pairs) * size_t(gr));
        out.gr_w_w2.resize(size_t(kNumL3Pairs) * size_t(gr));
        out.gr_w_b2.resize(size_t(kNumL3Pairs));
        out.gr_r_w0.resize(size_t(kNumL3Pairs) * size_t(gr) * kDim);
        out.gr_r_b0.resize(size_t(kNumL3Pairs) * size_t(gr));
        out.gr_r_w2.resize(size_t(kNumL3Pairs) * size_t(gr));
        out.gr_r_b2.resize(size_t(kNumL3Pairs));
        std::vector<float> tmp;
        for (int hi = 0; hi < kNumL3Pairs; ++hi) {
            const std::string hp = "adapter.good_readers." + std::to_string(hi) + ".";
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "write_net.0.weight", {gr, uint64_t(kDim)}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_w_w0.begin() + ptrdiff_t(size_t(hi) * size_t(gr) * kDim));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "write_net.0.bias", {gr}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_w_b0.begin() + ptrdiff_t(size_t(hi) * size_t(gr)));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "write_net.2.weight", {1, gr}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_w_w2.begin() + ptrdiff_t(size_t(hi) * size_t(gr)));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "write_net.2.bias", {1}, tmp, err)) return false;
            out.gr_w_b2[size_t(hi)] = tmp[0];

            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "read_net.0.weight", {gr, uint64_t(kDim)}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_r_w0.begin() + ptrdiff_t(size_t(hi) * size_t(gr) * kDim));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "read_net.0.bias", {gr}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_r_b0.begin() + ptrdiff_t(size_t(hi) * size_t(gr)));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "read_net.2.weight", {1, gr}, tmp, err)) return false;
            std::copy(tmp.begin(), tmp.end(), out.gr_r_w2.begin() + ptrdiff_t(size_t(hi) * size_t(gr)));
            if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, hp + "read_net.2.bias", {1}, tmp, err)) return false;
            out.gr_r_b2[size_t(hi)] = tmp[0];
        }
        out.gr_rank = static_cast<int>(gr);
        out.has_good_readers = true;
        out.loaded_p0b_tensor_count += kNumL3Pairs * 8;
    }

    // 6. SinkLoop NoPE key affine (1 tensor, [8, n_extra, 2, 256])
    if (const auto slit = T.find("adapter.sinkloop_affine"); slit != T.end()) {
        const auto& ss = slit->second.shape;
        if (ss.size() != 4 || ss[0] != uint64_t(kNumL3Pairs) || ss[1] < 1 || ss[1] > 8 ||
            ss[2] != 2 || ss[3] != uint64_t(kDsaHeadDim)) {
            if (err) *err = "bad shape for adapter.sinkloop_affine";
            return false;
        }
        const uint64_t ne = ss[1];
        std::vector<float> raw;
        if (!detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, T, "adapter.sinkloop_affine",
                                     {uint64_t(kNumL3Pairs), ne, 2, uint64_t(kDsaHeadDim)}, raw, err)) return false;
        out.sinkloop_scale.resize(size_t(kNumL3Pairs) * kDsaHeadDim);
        out.sinkloop_shift.resize(size_t(kNumL3Pairs) * kDsaHeadDim);
        if (ne >= 2) {
            out.sinkloop_scale_ref.resize(size_t(kNumL3Pairs) * kDsaHeadDim);
            out.sinkloop_shift_ref.resize(size_t(kNumL3Pairs) * kDsaHeadDim);
        }
        for (int hi = 0; hi < kNumL3Pairs; ++hi) {
            const float* base = raw.data() + size_t(hi) * size_t(ne) * 2u * kDsaHeadDim;
            std::copy_n(base, kDsaHeadDim, out.sinkloop_scale.data() + size_t(hi) * kDsaHeadDim);
            std::copy_n(base + kDsaHeadDim, kDsaHeadDim, out.sinkloop_shift.data() + size_t(hi) * kDsaHeadDim);
            if (ne >= 2) {
                const float* bref = base + 2u * kDsaHeadDim;
                std::copy_n(bref, kDsaHeadDim, out.sinkloop_scale_ref.data() + size_t(hi) * kDsaHeadDim);
                std::copy_n(bref + kDsaHeadDim, kDsaHeadDim, out.sinkloop_shift_ref.data() + size_t(hi) * kDsaHeadDim);
            }
        }
        out.sinkloop_n_extra = static_cast<int>(ne);
        out.has_sinkloop_affine = true;
        out.loaded_p0b_tensor_count += 1;
    }
    return true;
}

// Host CPU reference math for all P0-B modules (single source of truth for parity & ASan/UBSan tests).
inline void ref_pass_attnres_r2_cpu(
    const V4MacroP0bHost& h, int M, const float* x0_in, const float* x1_in, float* out)
{
    const float sc = std::exp(std::clamp(h.ar_logit_scale, -2.0f, 2.0f)) / std::sqrt(float(kDim));
    const float g = std::tanh(h.ar_gate);
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < kNumStreams; ++s) {
            const size_t off = size_t(m) * kFlatDim + size_t(s) * kDim;
            const size_t poff = size_t(s) * kDim;
            double sq0 = 0.0, sq1 = 0.0;
            for (int d = 0; d < kDim; ++d) {
                sq0 += double(x0_in[off + d]) * double(x0_in[off + d]);
                sq1 += double(x1_in[off + d]) * double(x1_in[off + d]);
            }
            const float inv0 = 1.0f / std::sqrt(static_cast<float>(sq0 / double(kDim)) + kRmsEps);
            const float inv1 = 1.0f / std::sqrt(static_cast<float>(sq1 / double(kDim)) + kRmsEps);
            double d0 = 0.0, d1 = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const float kq = h.ar_key_norm_w[poff + d] * h.ar_queries[poff + d];
                d0 += double(x0_in[off + d] * inv0 * kq);
                d1 += double(x1_in[off + d] * inv1 * kq);
            }
            const float l0 = static_cast<float>(d0) * sc;
            const float l1 = static_cast<float>(d1) * sc;
            const float lm = std::max(l0, l1);
            const float e0 = std::exp(l0 - lm), e1 = std::exp(l1 - lm);
            const float a0 = e0 / (e0 + e1), a1 = e1 / (e0 + e1);
            for (int d = 0; d < kDim; ++d) {
                out[off + d] = x1_in[off + d] + g * ((a0 * x0_in[off + d] + a1 * x1_in[off + d]) - x1_in[off + d]);
            }
        }
    }
}

inline void ref_pass_film_r2_fp24_cpu(
    const V4MacroP0bHost& h, int bi, int M, uint16_t* hi, uint8_t* lo)
{
    const float* gam = h.film_gamma.data() + size_t(bi) * kDim;
    const float* bet = h.film_beta.data() + size_t(bi) * kDim;
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < kNumStreams; ++s) {
            const size_t off = size_t(m) * kFlatDim + size_t(s) * kDim;
            double sq = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const double v = unpack24(hi[off + d], lo[off + d]);
                sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / double(kDim)) + kRmsEps);
            for (int d = 0; d < kDim; ++d) {
                const float v = unpack24(hi[off + d], lo[off + d]);
                pack24(v * (1.0f + gam[d]) + bet[d] * (v * inv), hi[off + d], lo[off + d]);
            }
        }
    }
}

inline void ref_marlin_bridge_cpu(
    const V4MacroP0bHost& h,
    int M,
    int V,
    const float* s_cur,
    const float* x_entry,
    const float* logits,        // optional [M, V]; nullptr uses fallback src = rms_norm(h_mean)
    const void* embed_weight,   // optional [V, kDim]
    int emb_dtype_code,         // 0=BF16, 1=F32, 2=F16
    float* s_out)
{
    auto read_emb = [&](int32_t tok, int d) -> float {
        const size_t idx = size_t(tok) * kDim + size_t(d);
        if (emb_dtype_code == 0) return detail::bf16_to_f32(static_cast<const uint16_t*>(embed_weight)[idx]);
        if (emb_dtype_code == 1) return static_cast<const float*>(embed_weight)[idx];
        return detail::f16_to_f32(static_cast<const uint16_t*>(embed_weight)[idx]);
    };
    const int mr = h.marlin_rank;
    const float inv_s = 1.0f / float(kNumStreams);
    const float g = std::tanh(h.marlin_gate);
    const float ab = h.marlin_anchor_beta;
    const float temp = std::max(0.05f, h.marlin_temp);
    const bool use_soft = (logits != nullptr && embed_weight != nullptr && V > 0);
    const int K = use_soft ? std::min(h.marlin_shortlist_k, V) : 0;

    std::vector<float> h_mean(kDim), src(kDim), hmid(static_cast<size_t>(mr)), proj(kDim);
    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + size_t(m) * kFlatDim;
        const float* xe = x_entry + size_t(m) * kFlatDim;
        float* so = s_out + size_t(m) * kFlatDim;
        double sq_hm = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const float hm = (sc[d] + sc[kDim + d] + sc[2 * kDim + d]) * inv_s;
            h_mean[size_t(d)] = hm;
            sq_hm += double(hm) * double(hm);
        }
        if (use_soft) {
            const float* lr = logits + size_t(m) * size_t(V);
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(size_t(V));
            for (int v = 0; v < V; ++v) {
                if (!std::isnan(lr[v])) top.emplace_back(lr[v], int32_t(v));
            }
            const int Ke = std::min(K, int(top.size()));
            auto better = [](const auto& a, const auto& b) noexcept {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            if (Ke < int(top.size())) {
                std::partial_sort(top.begin(), top.begin() + Ke, top.end(), better);
            } else {
                std::sort(top.begin(), top.end(), better);
            }
            float mv = top[0].first;
            std::vector<float> probs(size_t(Ke), 0.0f);
            double sum_p = 0.0;
            for (int k = 0; k < Ke; ++k) {
                const float e = std::exp((top[size_t(k)].first - mv) / temp);
                probs[size_t(k)] = e;
                sum_p += double(e);
            }
            const float inv_p = static_cast<float>(1.0 / sum_p);
            for (int k = 0; k < Ke; ++k) probs[size_t(k)] *= inv_p;
            double sq_e = 0.0;
            for (int d = 0; d < kDim; ++d) {
                double acc = 0.0;
                for (int k = 0; k < Ke; ++k) acc += double(probs[size_t(k)]) * double(read_emb(top[size_t(k)].second, d));
                const float es = static_cast<float>(acc);
                src[size_t(d)] = es;
                sq_e += double(es) * double(es);
            }
            const float inv_e = 1.0f / std::sqrt(static_cast<float>(sq_e / double(kDim)) + kRmsEps);
            for (int d = 0; d < kDim; ++d) src[size_t(d)] *= inv_e;
        } else {
            const float inv_hm = 1.0f / std::sqrt(static_cast<float>(sq_hm / double(kDim)) + kRmsEps);
            for (int d = 0; d < kDim; ++d) src[size_t(d)] = h_mean[size_t(d)] * inv_hm;
        }
        for (int r = 0; r < mr; ++r) {
            const float* dr = h.marlin_down.data() + size_t(r) * kDim;
            double acc = 0.0;
            for (int d = 0; d < kDim; ++d) acc += double(dr[d]) * double(src[size_t(d)]);
            hmid[size_t(r)] = detail::silu_f32(static_cast<float>(acc));
        }
        double sq_p = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const float* ur = h.marlin_up.data() + size_t(d) * size_t(mr);
            double acc = 0.0;
            for (int r = 0; r < mr; ++r) acc += double(ur[r]) * double(hmid[size_t(r)]);
            const float pv = static_cast<float>(acc);
            proj[size_t(d)] = pv;
            sq_p += double(pv) * double(pv);
        }
        const float d_norm = std::max(std::sqrt(static_cast<float>(sq_p)), kRmsEps);
        const float r_norm = std::max(std::sqrt(static_cast<float>(sq_hm)), kRmsEps);
        const float scale = std::min(1.0f, (kRldMax * r_norm) / d_norm);
        const float gp = g * scale;
        for (int s = 0; s < kNumStreams; ++s) {
            const size_t soff = size_t(s) * kDim;
            for (int d = 0; d < kDim; ++d) {
                const float anc = (ab > 0.0f) ? ((1.0f - ab) * sc[soff + d] + ab * xe[soff + d]) : sc[soff + d];
                so[soff + d] = anc + gp * proj[size_t(d)];
            }
        }
    }
}

inline void ref_dsa_qo_delta_q_cpu(
    const V4MacroP0bHost& h, int hi, bool use_ref, int M, const float* x, float* dq_out)
{
    const int r = use_ref ? h.dsa_qo_ref_rank : h.dsa_qo_p2_rank;
    const float* qa = (use_ref ? h.dsa_qo_ref_qa.data() : h.dsa_qo_p2_qa.data()) + size_t(hi) * size_t(r) * kDim;
    const float* qb = (use_ref ? h.dsa_qo_ref_qb.data() : h.dsa_qo_p2_qb.data()) + size_t(hi) * kDsaQDim * size_t(r);
    std::vector<float> mid(static_cast<size_t>(r));
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * kDim;
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int d = 0; d < kDim; ++d) acc += double(qa[size_t(k) * kDim + d]) * double(xm[d]);
            mid[size_t(k)] = static_cast<float>(acc);
        }
        float* om = dq_out + size_t(m) * kDsaQDim;
        for (int j = 0; j < kDsaQDim; ++j) {
            double acc = 0.0;
            for (int k = 0; k < r; ++k) acc += double(qb[size_t(j) * size_t(r) + k]) * double(mid[size_t(k)]);
            om[j] = static_cast<float>(acc);
        }
    }
}

inline void ref_dsa_qo_delta_o_cpu(
    const V4MacroP0bHost& h, int hi, bool use_ref, int M, const float* attn_flat, float* do_out)
{
    const int r = use_ref ? h.dsa_qo_ref_rank : h.dsa_qo_p2_rank;
    const float* oa = (use_ref ? h.dsa_qo_ref_oa.data() : h.dsa_qo_p2_oa.data()) + size_t(hi) * size_t(r) * kDsaQDim;
    const float* ob = (use_ref ? h.dsa_qo_ref_ob.data() : h.dsa_qo_p2_ob.data()) + size_t(hi) * kDim * size_t(r);
    std::vector<float> mid(static_cast<size_t>(r));
    for (int m = 0; m < M; ++m) {
        const float* am = attn_flat + size_t(m) * kDsaQDim;
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int j = 0; j < kDsaQDim; ++j) acc += double(oa[size_t(k) * kDsaQDim + j]) * double(am[j]);
            mid[size_t(k)] = static_cast<float>(acc);
        }
        float* om = do_out + size_t(m) * kDim;
        for (int d = 0; d < kDim; ++d) {
            double acc = 0.0;
            for (int k = 0; k < r; ++k) acc += double(ob[size_t(d) * size_t(r) + k]) * double(mid[size_t(k)]);
            om[d] = static_cast<float>(acc);
        }
    }
}

inline void ref_good_readers_gate_cpu(
    const V4MacroP0bHost& h, int hi, bool is_write, int M, const float* x, float* gate_out)
{
    const int gr = h.gr_rank;
    const float* w0 = (is_write ? h.gr_w_w0.data() : h.gr_r_w0.data()) + size_t(hi) * size_t(gr) * kDim;
    const float* b0 = (is_write ? h.gr_w_b0.data() : h.gr_r_b0.data()) + size_t(hi) * size_t(gr);
    const float* w2 = (is_write ? h.gr_w_w2.data() : h.gr_r_w2.data()) + size_t(hi) * size_t(gr);
    const float b2 = (is_write ? h.gr_w_b2[size_t(hi)] : h.gr_r_b2[size_t(hi)]);
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * kDim;
        double logit = double(b2);
        for (int r = 0; r < gr; ++r) {
            double acc = double(b0[r]);
            for (int d = 0; d < kDim; ++d) acc += double(w0[size_t(r) * kDim + d]) * double(xm[d]);
            logit += double(w2[r]) * double(detail::silu_f32(static_cast<float>(acc)));
        }
        gate_out[m] = detail::sigmoid_f32(static_cast<float>(logit));
    }
}

inline void ref_sinkloop_key_affine_cpu(
    const V4MacroP0bHost& h, int hi, bool use_ref, int M, int n_kv_heads, int head_dim, float* k_io)
{
    const float* sc = (use_ref ? h.sinkloop_scale_ref.data() : h.sinkloop_scale.data()) + size_t(hi) * kDsaHeadDim;
    const float* sh = (use_ref ? h.sinkloop_shift_ref.data() : h.sinkloop_shift.data()) + size_t(hi) * kDsaHeadDim;
    for (int m = 0; m < M; ++m) {
        for (int hk = 0; hk < n_kv_heads; ++hk) {
            float* row = k_io + (size_t(m) * size_t(n_kv_heads) + size_t(hk)) * size_t(head_dim);
            for (int d = 0; d < head_dim; ++d) row[d] = row[d] * sc[d] + sh[d];
        }
    }
}

// Pre-fold macro bank (`bank_p2` for pass_r=2, `bank_ref` for pass_r=3..4).
// Mirrors trueloop_v4_nested.py ReentryBankAdapter with is_micro=false, two_stage_eta=true.
inline bool prefold_macro_pass(const V4MacroBankHost& b, int pass_r, V4MacroPassConsts& out) {
    if (!b.loaded || pass_r < 2 || pass_r > kMaxSupportedKMacro) return false;
    out = V4MacroPassConsts{};
    out.pass_r = pass_r;
    const float rf = static_cast<float>(pass_r);
    const float f_raw[kCondRawDim] = {
        1.0f / (rf + 1.0f),
        std::log(rf + 1.0f) / std::log(17.0f),
        std::sin(rf * 0.7853981633974483f),
        std::cos(rf * 0.7853981633974483f),
        0.0f // is_micro = False
    };
    float mid[kCondMidDim];
    for (int i = 0; i < kCondMidDim; ++i) {
        float acc = b.c_mlp0_b[static_cast<size_t>(i)];
        const float* row = b.c_mlp0_w.data() + static_cast<size_t>(i) * kCondRawDim;
        for (int k = 0; k < kCondRawDim; ++k) acc += row[k] * f_raw[k];
        mid[i] = detail::silu_f32(acc);
    }
    for (int i = 0; i < kCondDim; ++i) {
        float acc = b.c_mlp2_b[static_cast<size_t>(i)];
        const float* row = b.c_mlp2_w.data() + static_cast<size_t>(i) * kCondMidDim;
        for (int k = 0; k < kCondMidDim; ++k) acc += row[k] * mid[k];
        out.cond[static_cast<size_t>(i)] = detail::silu_f32(acc);
    }
    out.film_gamma.resize(kDim);
    out.film_beta.resize(kDim);
    for (int d = 0; d < kDim; ++d) {
        float ag = b.film_b[static_cast<size_t>(d)];
        const float* rg = b.film_w.data() + static_cast<size_t>(d) * kCondDim;
        float ab = b.film_b[static_cast<size_t>(kDim + d)];
        const float* rb = b.film_w.data() + static_cast<size_t>(kDim + d) * kCondDim;
        for (int k = 0; k < kCondDim; ++k) {
            ag += rg[k] * out.cond[static_cast<size_t>(k)];
            ab += rb[k] * out.cond[static_cast<size_t>(k)];
        }
        out.film_gamma[static_cast<size_t>(d)] = ag;
        out.film_beta[static_cast<size_t>(d)] = ab;
    }
    // two_stage_eta = True: r <= 2 -> base_eta=1.0; r=3 -> 0.50; r=4 -> 0.40
    const float base_eta = (pass_r <= 2) ? 1.0f : std::min(1.0f, 2.0f / (rf + 1.0f));
    float ea = b.eta_b[0];
    for (int k = 0; k < kCondDim; ++k) ea += b.eta_w[static_cast<size_t>(k)] * out.cond[static_cast<size_t>(k)];
    // Wave-82 P0 (macro_fix_eta_clamp) == trueloop_v4_nested.py effective_eta (is_micro=false):
    //   rescue: mod = 0.25 + 1.50 * sigmoid(ea); eta = clamp(base_eta * mod, 0.0, 1.5)
    //   legacy: mod = 2.00 * sigmoid(ea);         eta = clamp(base_eta * mod, 0.0, 1.0)
    const float sig_ea = detail::sigmoid_f32(ea);
    out.eta = b.fix_eta_clamp
        ? std::clamp(base_eta * (0.25f + 1.50f * sig_ea), 0.0f, 1.5f)
        : std::clamp(base_eta * 2.0f * sig_ea, 0.0f, 1.0f);

    out.erase0_b_folded.resize(kMacroHid);
    for (int i = 0; i < kMacroHid; ++i) {
        float acc = b.erase0_b_raw[static_cast<size_t>(i)];
        const float* wc = b.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
        for (int k = 0; k < kCondDim; ++k) acc += wc[k] * out.cond[static_cast<size_t>(k)];
        out.erase0_b_folded[static_cast<size_t>(i)] = acc;
    }
    out.reentry_down_b_folded.resize(kMacroRank);
    for (int i = 0; i < kMacroRank; ++i) {
        float acc = 0.0f;
        const float* wc = b.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
        for (int k = 0; k < kCondDim; ++k) acc += wc[k] * out.cond[static_cast<size_t>(k)];
        out.reentry_down_b_folded[static_cast<size_t>(i)] = acc;
    }
    out.tok0_b_folded.resize(kMicroHid);
    for (int i = 0; i < kMicroHid; ++i) {
        float acc = b.tok0_b_raw[static_cast<size_t>(i)];
        const float* wc = b.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim) + (2 * kFlatDim);
        for (int k = 0; k < kCondDim; ++k) acc += wc[k] * out.cond[static_cast<size_t>(k)];
        out.tok0_b_folded[static_cast<size_t>(i)] = acc;
    }
    return true;
}

// ============================================================================
// Wave-77 F4C: V4 3x2 rtr_ro Macro-Pass (bank_p2 / bank_ref) CPU References
// and 48-CTA (dim3(M, 12), 256) Zero-Spill FP24 HIP/CUDA Kernels
// ============================================================================

inline constexpr int kMacroTiles      = 12;
inline constexpr int kMacroTileCols   = kDim / kMacroTiles; // 256 cols/tile across all 3 streams
inline constexpr int kMacroPartStride = 160;                // floats per (m, tile) in macro tmp_part
inline constexpr int kMacroNormStride = 8;                  // floats per (m, tile) in macro tmp_norm
static_assert(kMacroTiles * kMacroTileCols == kDim, "kDim must be divisible by kMacroTiles");

struct V4MacroTmpLayout {
    size_t off_part = 0;
    size_t off_norm = 0;
    size_t off_va   = 0;
    size_t off_vb   = 0;
    size_t total_bytes = 0;
};

inline V4MacroTmpLayout compute_v4_macro_tmp_layout(int max_rows) noexcept {
    auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mr = static_cast<size_t>(std::max(1, max_rows));
    V4MacroTmpLayout l{};
    l.off_part = 0;
    l.off_norm = l.off_part + al256(mr * kMacroTiles * kMacroPartStride * sizeof(float));
    l.off_va   = l.off_norm + al256(mr * kMacroTiles * kMacroNormStride * sizeof(float));
    l.off_vb   = l.off_va   + al256(mr * kFlatDim * sizeof(float));
    l.total_bytes = l.off_vb + al256(mr * kFlatDim * sizeof(float));
    return l;
}

// Pure-CPU reference matching trueloop_v4_nested.py ReentryBankAdapter::prepare_reentry
// (is_micro=false, prev_delta=None, decouple_reentry_gate per V4MacroBankHost flags).
// Wave-82 P0: honors macro_decouple_reentry_gate via detail::macro_rescue_scalars (same scalars
// the HIP kernels receive); flags=false reproduces the legacy path bit-for-bit.
inline void ref_prepare_macro_pass_f32(
    const V4MacroBankHost& b,
    const V4MacroPassConsts& c,
    int M,
    const float* s_cur,
    const float* x_entry,
    float* s_in_out,
    const uint8_t* row_mask = nullptr)
{
    if (!b.loaded || M <= 0 || !s_cur || !x_entry || !s_in_out) return;
    const detail::MacroRescueScalars rs = detail::macro_rescue_scalars(b);
    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim);
    float er_h[kMacroHid], rd_h[kMacroRank];

    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
        const float* xe = x_entry + static_cast<size_t>(m) * kFlatDim;
        float* out = s_in_out + static_cast<size_t>(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) {
            std::memcpy(out, sc, size_t(kFlatDim) * sizeof(float));
            continue;
        }
        for (int i = 0; i < kFlatDim; ++i) {
            s_base[static_cast<size_t>(i)] = (b.beta_anchor > 0.0f)
                ? ((1.0f - b.beta_anchor) * sc[i] + b.beta_anchor * xe[i])
                : sc[i];
        }
        detail::rms_norm_streams_cpu(sc, cur_n.data());

        for (int r = 0; r < kMacroHid; ++r) {
            double acc = double(c.erase0_b_folded[static_cast<size_t>(r)]);
            const float* row = b.erase0_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(cur_n[static_cast<size_t>(col)]);
            }
            er_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMacroRank; ++r) {
            double acc = double(c.reentry_down_b_folded[static_cast<size_t>(r)]);
            const float* row = b.reentry_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(cur_n[static_cast<size_t>(col)]);
            }
            rd_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = b.reentry_up_w.data() + static_cast<size_t>(i) * kMacroRank;
            for (int r = 0; r < kMacroRank; ++r) acc += up_row[r] * rd_h[r];
            wr[static_cast<size_t>(i)] = acc;
        }
        detail::clip_rld_streams_cpu(wr.data(), s_base.data());
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = b.erase2_b[static_cast<size_t>(i)];
            const float* e_row = b.erase2_w.data() + static_cast<size_t>(i) * kMacroHid;
            for (int r = 0; r < kMacroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = detail::sigmoid_f32(acc) * rs.erase_gate;
            out[i] = (1.0f - beta_e) * s_base[static_cast<size_t>(i)] + rs.wr_gate * wr[static_cast<size_t>(i)];
        }
    }
}

// Pure-CPU reference matching trueloop_v4_nested.py ReentryBankAdapter::combine_step
// (is_micro=false, prev_delta=None, oscillation_ratio=None, no_combine_anchor per flags).
// Wave-82 P0: honors macro_no_combine_anchor via detail::macro_rescue_scalars (combine_anchor);
// step_scale keeps tanh(loop_gate) exactly like Python combine_step. Flags=false == legacy bits.
inline void ref_combine_macro_pass_f32(
    const V4MacroBankHost& b,
    const V4MacroPassConsts& c,
    int M,
    const float* s_prev,
    const float* s_cand,
    const float* x_entry,
    float* s_next_out,
    const uint8_t* row_mask = nullptr)
{
    if (!b.loaded || M <= 0 || !s_prev || !s_cand || !x_entry || !s_next_out) return;
    const float step_scale = b.alpha_step * c.eta * b.g_tanh;
    const detail::MacroRescueScalars rs = detail::macro_rescue_scalars(b);
    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMacroRank], t_h[kMicroHid];

    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
        const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
        const float* xe = x_entry + static_cast<size_t>(m) * kFlatDim;
        float* out = s_next_out + static_cast<size_t>(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) {
            std::memcpy(out, sp, size_t(kFlatDim) * sizeof(float));
            continue;
        }
        for (int i = 0; i < kFlatDim; ++i) d_raw[static_cast<size_t>(i)] = sc[i] - sp[i];
        detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        detail::rms_norm_streams_cpu(sp, sp_norm.data());
        detail::rms_norm_streams_cpu(xe, xa_norm.data());

        for (int r = 0; r < kMacroRank; ++r) {
            double acc = 0.0;
            const float* row = b.delta_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(d_norm[static_cast<size_t>(col)]);
            }
            d_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(c.tok0_b_folded[static_cast<size_t>(r)]);
            const float* row = b.tok0_w.data() + static_cast<size_t>(r) * (2 * kFlatDim);
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(sp_norm[static_cast<size_t>(col)]);
                acc += double(row[kFlatDim + col]) * double(xa_norm[static_cast<size_t>(col)]);
            }
            t_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                float h = d_raw[idx];
                for (int k = 0; k < kNumStreams; ++k) {
                    h += b.cross_stream[static_cast<size_t>(s * kNumStreams + k)] *
                         d_raw[static_cast<size_t>(k) * kDim + static_cast<size_t>(d)];
                }
                float du = 0.0f;
                const float* du_row = b.delta_up_w.data() + idx * kMacroRank;
                for (int r = 0; r < kMacroRank; ++r) du += du_row[r] * d_h[r];
                const float anc = (rs.combine_anchor > 0.0f) ? (rs.combine_anchor * (xe[idx] - sp[idx])) : 0.0f;
                z[idx] = h * (1.0f + c.film_gamma[static_cast<size_t>(d)]) +
                         c.film_beta[static_cast<size_t>(d)] * sp_norm[idx] + du + anc;
            }
        }
        detail::clip_rld_streams_cpu(z.data(), sp);
        for (int i = 0; i < kFlatDim; ++i) {
            float ta = b.tok2_b[static_cast<size_t>(i)];
            const float* t2_row = b.tok2_w.data() + static_cast<size_t>(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * t_h[r];
            const float g_tok = detail::sigmoid_f32(ta);
            out[i] = sp[i] + step_scale * g_tok * z[static_cast<size_t>(i)];
        }
    }
}

struct V4MacroBankDevice {
    void* base = nullptr;
    size_t bytes = 0;
    const float* erase0_w = nullptr;       // [32, 9216]
    const float* erase0_b = nullptr;       // [32]
    const float* erase2_w_t = nullptr;     // [32, 9216] (transposed from [9216, 32])
    const float* erase2_b = nullptr;       // [9216]
    const float* reentry_down_w = nullptr; // [16, 9216]
    const float* reentry_down_b = nullptr; // [16]
    const float* reentry_up_w_t = nullptr; // [16, 9216] (transposed from [9216, 16])
    const float* delta_down_w = nullptr;   // [16, 9216]
    const float* delta_up_w_t = nullptr;   // [16, 9216] (transposed from [9216, 16])
    const float* tok0_w = nullptr;         // [16, 18432]
    const float* tok0_b = nullptr;         // [16]
    const float* tok2_w_t = nullptr;       // [16, 9216] (transposed from [9216, 16])
    const float* tok2_b = nullptr;         // [9216]
    const float* film_gamma = nullptr;     // [3072]
    const float* film_beta = nullptr;      // [3072]
    const float* cross_stream = nullptr;   // [9]
    float beta_anchor = 0.0f;
    // Wave-82 P0 (--macro-rescue-fixes): host-derived kernel args, see detail::macro_rescue_scalars.
    // Defaults reproduce legacy exactly (combine_anchor=beta_anchor, erase_gate=abs_g_tanh, wr_gate=g_tanh).
    float combine_anchor = 0.0f;           // combine_s2 `beta_anchor` arg (0.0f => anchor term skipped)
    float erase_gate = 0.0f;               // reentry_s2 `abs_g_tanh` arg (0.25f when decoupled)
    float wr_gate = 0.0f;                  // reentry_s3 `g_tanh` arg (1.0f when decoupled)
    float alpha_step = 1.0f;
    float eta = 0.0f;
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;
    int pass_r = 0;

    bool loaded() const noexcept { return base != nullptr; }

#if defined(__HIPCC__) || defined(__CUDACC__)
    void release() noexcept {
        if (base != nullptr) {
            (void)cudaFree(base);
            base = nullptr;
        }
        bytes = 0;
        erase0_w = erase0_b = erase2_w_t = erase2_b = nullptr;
        reentry_down_w = reentry_down_b = reentry_up_w_t = nullptr;
        delta_down_w = delta_up_w_t = nullptr;
        tok0_w = tok0_b = tok2_w_t = tok2_b = nullptr;
        film_gamma = film_beta = cross_stream = nullptr;
        beta_anchor = combine_anchor = 0.0f;
        erase_gate = wr_gate = 0.0f;
        alpha_step = 1.0f;
        eta = g_tanh = abs_g_tanh = 0.0f;
        pass_r = 0;
    }
#endif
};

inline bool load_v4_bank_micro_safetensors(
    const std::string& path,
    V4MicroBankHost& out,
    std::string* err = nullptr)
{
    out = V4MicroBankHost{};
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "failed to open V4 adapter: " + path;
        return false;
    }
    struct FileGuard {
        std::FILE* f = nullptr;
        ~FileGuard() noexcept { if (f) std::fclose(f); }
    } guard{fp};

    detail::AdapterIndex index;
    if (!detail::read_index(fp, index, &out.meta.adapter_sha256, err)) return false;
    const auto& meta_kv = index.meta_kv;
    auto get_meta = [&](const char* k) -> std::string {
        const auto it = meta_kv.find(k);
        return (it != meta_kv.end()) ? it->second : std::string{};
    };
    out.meta.schema_version = get_meta("schema_version");
    out.meta.source_dtype   = get_meta("dtype");
    out.meta.arm            = get_meta("arm");
    out.meta.seed           = get_meta("seed");
    out.meta.dry_run_cpu    = get_meta("dry_run_cpu");
    if (out.meta.schema_version != "trueloop_v4_nested_v1") {
        if (err) *err = "unexpected schema_version: '" + out.meta.schema_version + "'";
        return false;
    }
    if (out.meta.source_dtype != "float32" && out.meta.source_dtype != "bfloat16" &&
        out.meta.source_dtype != "float16") {
        if (err) *err = "unsupported adapter dtype: '" + out.meta.source_dtype + "' (expected float32, float16 or bfloat16)";
        return false;
    }
    const std::string dim_s = get_meta("dim");
    out.meta.dim = dim_s.empty() ? 0 : std::atoi(dim_s.c_str());
    if (out.meta.dim != kDim) {
        if (err) *err = "adapter dim mismatch: got " + std::to_string(out.meta.dim) + ", expected 3072";
        return false;
    }
    const std::string pc_s = get_meta("param_count");
    out.meta.param_count = pc_s.empty() ? 0ULL : static_cast<uint64_t>(std::strtoull(pc_s.c_str(), nullptr, 10));

    // Parse config_json dynamically (reads max_k_micro, max_k_macro, span, kv_policy, mode, run_all_pairs_in_p1).
    const std::string cfg_json = get_meta("config_json");
    if (!cfg_json.empty()) {
        std::unordered_map<std::string, std::string> ckv;
        if (!detail::parse_flat_json_object(cfg_json, ckv, err)) {
            return false;
        }
        auto get_c = [&](const char* k) -> std::string {
            const auto it = ckv.find(k);
            return (it != ckv.end()) ? it->second : std::string{};
        };
        if (const std::string s = get_c("mode"); !s.empty()) out.meta.mode = s;
        if (const std::string s = get_c("span"); !s.empty()) out.meta.span = s;
        if (const std::string s = get_c("kv_policy"); !s.empty()) out.meta.kv_policy = s;
        if (const std::string s = get_c("max_k_micro"); !s.empty()) out.meta.max_k_micro = std::atoi(s.c_str());
        if (const std::string s = get_c("max_k_macro"); !s.empty()) out.meta.max_k_macro = std::atoi(s.c_str());
        if (const std::string s = get_c("run_all_pairs_in_p1"); !s.empty()) {
            out.meta.run_all_pairs_in_p1 = (s == "true" || s == "1");
        }
    }
    if (out.meta.span.empty()) out.meta.span = "full36";
    if (out.meta.kv_policy.empty()) out.meta.kv_policy = "per_loop";
    if (out.meta.max_k_micro < 1) {
        if (err) *err = "invalid max_k_micro in adapter config_json";
        return false;
    }

    const std::string p = "adapter.bank_micro.";
    std::vector<float> tmp1;

    auto req = [&](const char* name, std::vector<uint64_t> shape, std::vector<float>& dst) -> bool {
        return detail::read_tensor_f32(fp, index.data_base, index.payload_bytes, index.tensors, p + name, shape, dst, err);
    };

    if (!req("loop_gate", {1}, tmp1)) return false;
    out.loop_gate = tmp1[0];
    if (!req("cross_stream_matrix", {3, 3}, tmp1)) return false;
    std::copy_n(tmp1.data(), 9, out.cross_stream.data());

    if (!req("c_mlp.0.weight", {32, 5}, out.c_mlp0_w)) return false;
    if (!req("c_mlp.0.bias",   {32},    out.c_mlp0_b)) return false;
    if (!req("c_mlp.2.weight", {16, 32}, out.c_mlp2_w)) return false;
    if (!req("c_mlp.2.bias",   {16},    out.c_mlp2_b)) return false;
    if (!req("pair_emb.weight",{8, 16}, out.pair_emb)) return false;
    if (!req("film_proj.weight",{6144, 16}, out.film_w)) return false;
    if (!req("film_proj.bias", {6144},  out.film_b)) return false;
    if (!req("eta_head.weight",{1, 16}, out.eta_w)) return false;
    if (!req("eta_head.bias",  {1},     out.eta_b)) return false;
    if (!req("erase_net.0.weight", {16, 9232}, out.erase0_w_full)) return false;
    if (!req("erase_net.0.bias",   {16},       out.erase0_b_raw)) return false;
    if (!req("erase_net.2.weight", {9216, 16}, out.erase2_w)) return false;
    if (!req("erase_net.2.bias",   {9216},     out.erase2_b)) return false;
    if (!req("reentry_down.weight",{8, 9232},  out.reentry_down_w_full)) return false;
    if (!req("reentry_up.weight",  {9216, 8},  out.reentry_up_w)) return false;
    if (!req("delta_cond_down.weight", {8, 9216}, out.delta_down_w)) return false;
    if (!req("delta_cond_up.weight",   {9216, 8}, out.delta_up_w)) return false;
    if (!req("tok_gate_net.0.weight",  {16, 18448}, out.tok0_w_full)) return false;
    if (!req("tok_gate_net.0.bias",    {16},        out.tok0_b_raw)) return false;
    if (!req("tok_gate_net.2.weight",  {9216, 16},  out.tok2_w)) return false;
    if (!req("tok_gate_net.2.bias",    {9216},      out.tok2_b)) return false;

    if (!detail::read_halt_head(fp, index, out.halt_head, err)) return false;
    // Wave-65: optionally load bank_p2 and bank_ref when present (zero impact on micro-only fixtures).
    float beta_p2 = 0.0f;
    float beta_ref = kBetaAnchor;
    detail::MacroRescueFlags rescue{}; // Wave-82 P0: --macro-rescue-fixes (absent -> all false == legacy)
    if (!cfg_json.empty()) {
        std::unordered_map<std::string, std::string> ckv;
        if (detail::parse_flat_json_object(cfg_json, ckv, nullptr)) {
            if (auto it = ckv.find("beta_p2"); it != ckv.end() && !it->second.empty() && it->second != "null") {
                beta_p2 = std::strtof(it->second.c_str(), nullptr);
            } else if (auto it2 = ckv.find("beta_macro_p2"); it2 != ckv.end() && !it2->second.empty()) {
                beta_p2 = std::strtof(it2->second.c_str(), nullptr);
            }
            if (auto it = ckv.find("beta_macro_ref"); it != ckv.end() && !it->second.empty()) {
                beta_ref = std::strtof(it->second.c_str(), nullptr);
            }
            rescue = detail::parse_macro_rescue_flags(ckv);
        }
    }
    if (!detail::read_macro_bank(fp, index, "adapter.bank_p2.", beta_p2, out.bank_p2, err)) return false;
    if (!detail::read_macro_bank(fp, index, "adapter.bank_ref.", beta_ref, out.bank_ref, err)) return false;
    detail::apply_macro_rescue_flags(rescue, out.bank_p2);
    detail::apply_macro_rescue_flags(rescue, out.bank_ref);
    detail::prefold_pass_m2(out);
    out.loaded = true;
    return true;
}

// Pure-CPU reference matching trueloop_v4_nested.py:prepare_reentry (m=2, prev_delta=None).
inline void ref_prepare_micro_m2_f32(
    const V4MicroBankHost& w,
    int pair_slot,
    int M,
    const float* s_cur,
    const float* x_anchor,
    float* s_in_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    const float* er0_b = w.erase0_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rd_b  = w.reentry_down_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroRank;

    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim);
    float er_h[kMicroHid], rd_h[kMicroRank];

    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_in_out + static_cast<size_t>(m) * kFlatDim;
        for (int i = 0; i < kFlatDim; ++i) {
            s_base[static_cast<size_t>(i)] = (1.0f - kBetaAnchor) * sc[i] + kBetaAnchor * xa[i];
        }
        detail::rms_norm_streams_cpu(sc, cur_n.data());

        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(er0_b[r]);
            const float* wr_row = w.erase0_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            er_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroRank; ++r) {
            double acc = double(rd_b[r]);
            const float* wr_row = w.reentry_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            rd_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = w.reentry_up_w.data() + static_cast<size_t>(i) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) acc += up_row[r] * rd_h[r];
            wr[static_cast<size_t>(i)] = acc;
        }
        detail::clip_rld_streams_cpu(wr.data(), s_base.data());
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = w.erase2_b[static_cast<size_t>(i)];
            const float* e_row = w.erase2_w.data() + static_cast<size_t>(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = detail::sigmoid_f32(acc) * w.abs_g_tanh;
            out[i] = (1.0f - beta_e) * s_base[static_cast<size_t>(i)] + w.g_tanh * wr[static_cast<size_t>(i)];
        }
    }
}

namespace detail {
inline void gate_hidden(const V4MicroBankHost& w, int pair_slot, const float* sp_norm,
                        const float* xa_norm, float* t_h, int pass_idx = 2) {
    const bool use_m3 = (pass_idx == 3 && !w.pass_m3.tok0_b_folded.empty());
    const float* tk0b = (use_m3 ? w.pass_m3.tok0_b_folded.data() : w.tok0_b_folded_m2.data()) +
                        size_t(pair_slot) * kMicroHid;
    for (int r = 0; r < kMicroHid; ++r) {
        double acc = double(tk0b[r]);
        const float* tr_row = w.tok0_w.data() + static_cast<size_t>(r) * (2 * kFlatDim);
        for (int c = 0; c < kFlatDim; ++c) {
            acc += double(tr_row[c]) * double(sp_norm[static_cast<size_t>(c)]);
            acc += double(tr_row[kFlatDim + c]) * double(xa_norm[static_cast<size_t>(c)]);
        }
        t_h[r] = detail::silu_f32(static_cast<float>(acc));
    }
}

inline float gate_logit(const V4MicroBankHost& w, int i, const float* t_h) {
    float ta = w.tok2_b[static_cast<size_t>(i)];
    const float* t2_row = w.tok2_w.data() + static_cast<size_t>(i) * kMicroHid;
    for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * t_h[r];
    return ta;
}
} // namespace detail

// Before m=2 the previous state and anchor are the same P. Any active channel vetoes bypass.
inline float micro_gate_max(const V4MicroBankHost& w, int pair_slot, const float* p, int pass_idx = 2) {
    if (!p || !w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs) return NAN;
    std::vector<float> norm(kFlatDim);
    detail::rms_norm_streams_cpu(p, norm.data());
    float hidden[kMicroHid];
    detail::gate_hidden(w, pair_slot, norm.data(), norm.data(), hidden, pass_idx);
    float peak = -INFINITY;
    for (int i = 0; i < kFlatDim; ++i) {
        const float logit = detail::gate_logit(w, i, hidden);
        if (!std::isfinite(logit)) return NAN;
        peak = std::max(peak, logit);
    }
    return detail::sigmoid_f32(peak);
}

// Pure-CPU reference matching trueloop_v4_nested.py:combine_step (m=2, prev_delta=None).
inline void ref_combine_micro_m2_f32(
    const V4MicroBankHost& w,
    int pair_slot,
    int M,
    const float* s_prev,
    const float* s_cand,
    const float* x_anchor,
    float* s_next_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    const float* gm   = w.film_gamma_m2.data() + static_cast<size_t>(pair_slot) * kDim;
    const float* bt   = w.film_beta_m2.data() + static_cast<size_t>(pair_slot) * kDim;
    const float step_scale = kAlphaStep * w.eta_m2[static_cast<size_t>(pair_slot)] * w.g_tanh;

    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMicroRank], t_h[kMicroHid];

    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
        const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_next_out + static_cast<size_t>(m) * kFlatDim;

        for (int i = 0; i < kFlatDim; ++i) d_raw[static_cast<size_t>(i)] = sc[i] - sp[i];
        detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        detail::rms_norm_streams_cpu(sp, sp_norm.data());
        detail::rms_norm_streams_cpu(xa, xa_norm.data());

        for (int r = 0; r < kMicroRank; ++r) {
            double acc = 0.0;
            const float* dr_row = w.delta_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(dr_row[c]) * double(d_norm[static_cast<size_t>(c)]);
            d_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        detail::gate_hidden(w, pair_slot, sp_norm.data(), xa_norm.data(), t_h);

        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                float h = d_raw[idx];
                for (int k = 0; k < kNumStreams; ++k) {
                    h += w.cross_stream[static_cast<size_t>(s * kNumStreams + k)] *
                         d_raw[static_cast<size_t>(k) * kDim + static_cast<size_t>(d)];
                }
                float du = 0.0f;
                const float* du_row = w.delta_up_w.data() + idx * kMicroRank;
                for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * d_h[r];
                z[idx] = h * (1.0f + gm[d]) + bt[d] * sp_norm[idx] + du + kBetaAnchor * (xa[idx] - sp[idx]);
            }
        }
        detail::clip_rld_streams_cpu(z.data(), sp);

        for (int i = 0; i < kFlatDim; ++i) {
            const float g_tok = detail::sigmoid_f32(detail::gate_logit(w, i, t_h));
            out[i] = sp[i] + step_scale * g_tok * z[static_cast<size_t>(i)];
        }
    }
}

// Wave-65: General micro-pass CPU references supporting pass_idx = 2 and pass_idx = 3 (k_micro = 2..3).
// pass_idx == 2 delegates directly to ref_*_micro_m2_f32 for guaranteed 0-ULP bit parity.
inline void ref_prepare_micro_pass_f32(
    const V4MicroBankHost& w,
    int pass_idx,
    int pair_slot,
    int M,
    const float* s_cur,
    const float* x_anchor,
    float* s_in_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    if (pass_idx == 2) {
        ref_prepare_micro_m2_f32(w, pair_slot, M, s_cur, x_anchor, s_in_out);
        return;
    }
    if (pass_idx != 3 || w.pass_m3.erase0_b_folded.empty()) return;
    const float* er0_b = w.pass_m3.erase0_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rd_b  = w.pass_m3.reentry_down_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroRank;

    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim);
    float er_h[kMicroHid], rd_h[kMicroRank];

    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_in_out + static_cast<size_t>(m) * kFlatDim;
        for (int i = 0; i < kFlatDim; ++i) {
            s_base[static_cast<size_t>(i)] = (1.0f - kBetaAnchor) * sc[i] + kBetaAnchor * xa[i];
        }
        detail::rms_norm_streams_cpu(sc, cur_n.data());
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(er0_b[r]);
            const float* wr_row = w.erase0_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            er_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroRank; ++r) {
            double acc = double(rd_b[r]);
            const float* wr_row = w.reentry_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            rd_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = w.reentry_up_w.data() + static_cast<size_t>(i) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) acc += up_row[r] * rd_h[r];
            wr[static_cast<size_t>(i)] = acc;
        }
        detail::clip_rld_streams_cpu(wr.data(), s_base.data());
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = w.erase2_b[static_cast<size_t>(i)];
            const float* e_row = w.erase2_w.data() + static_cast<size_t>(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = detail::sigmoid_f32(acc) * w.abs_g_tanh;
            out[i] = (1.0f - beta_e) * s_base[static_cast<size_t>(i)] + w.g_tanh * wr[static_cast<size_t>(i)];
        }
    }
}

inline void ref_combine_micro_pass_f32(
    const V4MicroBankHost& w,
    int pass_idx,
    int pair_slot,
    int M,
    const float* s_prev,
    const float* s_cand,
    const float* x_anchor,
    float* s_next_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    if (pass_idx == 2) {
        ref_combine_micro_m2_f32(w, pair_slot, M, s_prev, s_cand, x_anchor, s_next_out);
        return;
    }
    if (pass_idx != 3 || w.pass_m3.tok0_b_folded.empty()) return;
    const float* gm = w.pass_m3.film_gamma.data() + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = w.pass_m3.film_beta.data() + static_cast<size_t>(pair_slot) * kDim;
    const float* tk0b = w.pass_m3.tok0_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroHid;
    const float step_scale = kAlphaStep * w.pass_m3.eta[static_cast<size_t>(pair_slot)] * w.g_tanh;

    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMicroRank], t_h[kMicroHid];

    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
        const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_next_out + static_cast<size_t>(m) * kFlatDim;

        for (int i = 0; i < kFlatDim; ++i) d_raw[static_cast<size_t>(i)] = sc[i] - sp[i];
        detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        detail::rms_norm_streams_cpu(sp, sp_norm.data());
        detail::rms_norm_streams_cpu(xa, xa_norm.data());

        for (int r = 0; r < kMicroRank; ++r) {
            double acc = 0.0;
            const float* dr_row = w.delta_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(dr_row[c]) * double(d_norm[static_cast<size_t>(c)]);
            d_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(tk0b[r]);
            const float* tr_row = w.tok0_w.data() + static_cast<size_t>(r) * (2 * kFlatDim);
            for (int c = 0; c < kFlatDim; ++c) {
                acc += double(tr_row[c]) * double(sp_norm[static_cast<size_t>(c)]);
                acc += double(tr_row[kFlatDim + c]) * double(xa_norm[static_cast<size_t>(c)]);
            }
            t_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                float h = d_raw[idx];
                for (int k = 0; k < kNumStreams; ++k) {
                    h += w.cross_stream[static_cast<size_t>(s * kNumStreams + k)] *
                         d_raw[static_cast<size_t>(k) * kDim + static_cast<size_t>(d)];
                }
                float du = 0.0f;
                const float* du_row = w.delta_up_w.data() + idx * kMicroRank;
                for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * d_h[r];
                z[idx] = h * (1.0f + gm[d]) + bt[d] * sp_norm[idx] + du + kBetaAnchor * (xa[idx] - sp[idx]);
            }
        }
        detail::clip_rld_streams_cpu(z.data(), sp);
        for (int i = 0; i < kFlatDim; ++i) {
            const float g_tok = detail::sigmoid_f32(detail::gate_logit(w, i, t_h));
            out[i] = sp[i] + step_scale * g_tok * z[static_cast<size_t>(i)];
        }
    }
}

inline void ref_snapshot_fp24(const uint16_t* hi, const uint8_t* lo, float* P_out, int M) noexcept {
    if (!hi || !lo || !P_out || M <= 0) return;
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(kFlatDim);
    for (size_t i = 0; i < n; ++i) {
        P_out[i] = unpack24(hi[i], lo[i]);
    }
}

inline void ref_prepare_micro_m2_fp24(
    const V4MicroBankHost& w,
    int pair_slot,
    int M,
    const float* p,
    uint16_t* hi_out,
    uint8_t* lo_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 || !p || !hi_out || !lo_out) return;
    FP24Planes out{hi_out, lo_out};
    std::vector<float> row(kFlatDim);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * kFlatDim;
        ref_prepare_micro_m2_f32(w, pair_slot, 1, p + base, p + base, row.data());
        for (int i = 0; i < kFlatDim; ++i) out.store(base + static_cast<size_t>(i), row[static_cast<size_t>(i)]);
    }
}

inline void ref_combine_micro_m2_fp24(const V4MicroBankHost& w, int pair_slot, int M,
                                      const float* p, uint16_t* hi, uint8_t* lo,
                                      float micro_skip_tau = 0.0f, uint8_t* skip_flags_out = nullptr) {
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 || !p || !hi || !lo) return;
    FP24Planes q{hi, lo};
    std::vector<float> row(kFlatDim);
    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);
    for (int m = 0; m < M; ++m) {
        const size_t base = size_t(m) * kFlatDim;
        if (check_skip) {
            const float gmax = micro_gate_max(w, pair_slot, p + base);
            const bool do_skip = skip_at(gmax, micro_skip_tau);
            if (skip_flags_out) skip_flags_out[m] = do_skip ? 1u : 0u;
            if (do_skip) {
                for (int i = 0; i < kFlatDim; ++i) q.store(base + i, p[base + i]);
                continue;
            }
        } else if (skip_flags_out) {
            skip_flags_out[m] = 0u;
        }
        for (int i = 0; i < kFlatDim; ++i) row[i] = q[base + i];
        ref_combine_micro_m2_f32(w, pair_slot, 1, p + base, row.data(), p + base, row.data());
        for (int i = 0; i < kFlatDim; ++i) q.store(base + i, row[i]);
    }
}

// ---------------------------------------------------------------------------
// W59B: CPU mirrors of the wr_read epilogue that the Stage-2 kernels fuse in (see
// d_fused_read_epilogue). Same arithmetic and the same 256-thread partial mapping (d % 256), warp
// shuffle tree, and either cross-warp flavour, so fused-vs-unfused parity can be proven offline.
// ---------------------------------------------------------------------------

// Register-level FP24 round-trip: bit-identical to re-reading the plane bytes just stored.
inline float ref_round24(float x) noexcept {
    uint16_t h;
    uint8_t l;
    pack24(x, h, l);
    return unpack24(h, l);
}

namespace detail {

inline float warp_tree_sum_cpu(const float* v32) noexcept {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = v32[l];
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < 32; ++l) {
            if (l + off < 32) v[l] += v[l + off];
        }
    }
    return v[0];
}

// seq8: lane 0 adds the 8 warp sums in order (wide_res_read_rmsnorm_fp24_kernel).
// tree: warp 0 reduces them with the shuffle tree (wide_res_dual_read_rmsnorm_f4_fp24_kernel).
inline float block_sum_cpu(const float* partials256, bool seq8) noexcept {
    float warp[8];
    for (int w = 0; w < 8; ++w) warp[w] = warp_tree_sum_cpu(partials256 + w * 32);
    if (seq8) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += warp[w];
        return tot;
    }
    float lanes[32];
    for (int l = 0; l < 32; ++l) lanes[l] = (l < 8) ? warp[l] : 0.0f;
    return warp_tree_sum_cpu(lanes);
}

// One row: mix[d] = fmaf(r[0], v0, fmaf(r[1], v1, fmaf(r[2], v2, 0))), out[d] = mix * rsqrt(mean sq + eps) * nw[d].
template<class Load>
inline void wr_read_row_cpu(Load load, const float* read_logit, const float* norm_w, float* out,
                            int H, int num_res, float eps, bool seq8) noexcept {
    float r[32];
    for (int s = 0; s < num_res; ++s) r[s] = sigmoid_f32(read_logit[s]);
    std::vector<float> mix(static_cast<size_t>(H));
    float sq[256];
    for (int t = 0; t < 256; ++t) sq[t] = 0.0f;
    for (int d = 0; d < H; ++d) {
        float m = 0.0f;
        for (int s = 0; s < num_res; ++s) m = std::fma(r[s], load(s, d), m);
        mix[static_cast<size_t>(d)] = m;
        sq[d % 256] = std::fma(m, m, sq[d % 256]);
    }
    const float tot = block_sum_cpu(sq, seq8);
    const float inv = 1.0f / std::sqrt(tot / static_cast<float>(H) + eps);
    for (int d = 0; d < H; ++d) {
        out[d] = mix[static_cast<size_t>(d)] * inv * (norm_w != nullptr ? norm_w[d] : 1.0f);
    }
}

inline float sigmoid_neg_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return z / (1.0f + z);
    }
    return 1.0f / (1.0f + std::exp(x));
}

// CPU mirror of wide_res_write_f4_fp24_kernel for one row [3, 3072].
inline void wr_write_row_fp24_cpu(
    const uint16_t* hi_in, const uint8_t* lo_in,
    uint16_t* hi_out, uint8_t* lo_out,
    const float* upd1, const float* upd2,
    const float* wl, const float* retl,
    float max_forget, int H = kDim, int num_res = kNumStreams) noexcept {
    float w[32];
    float ret[32];
    for (int s = 0; s < num_res; ++s) {
        w[s] = 2.0f * sigmoid_f32(wl[s]);
        ret[s] = 1.0f - max_forget * sigmoid_neg_f32(retl[s]);
    }
    for (int d = 0; d < H; ++d) {
        float u = upd1[d];
        if (upd2 != nullptr) u += upd2[d];
        for (int s = 0; s < num_res; ++s) {
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
            const float oldv = unpack24(hi_in[idx], lo_in[idx]);
            pack24(std::fma(oldv, ret[s], u * w[s]), hi_out[idx], lo_out[idx]);
        }
    }
}

} // namespace detail

// Unfused wr_read of one FP24 plane row [3, 3072] (mirrors wide_res_read_rmsnorm_fp24_kernel).
inline void ref_wr_read_fp24(const uint16_t* hi, const uint8_t* lo, const float* read_logit, const float* norm_w,
                             float* out, float eps = kRmsEps, bool seq8 = true) noexcept {
    detail::wr_read_row_cpu(
        [&](int s, int d) -> float {
            return unpack24(hi[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)],
                            lo[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)]);
        },
        read_logit, norm_w, out, kDim, kNumStreams, eps, seq8);
}

// Unfused wr_read of one FP32 residual row [3, 3072] (mirrors wide_res_read_rmsnorm_kernel).
inline void ref_wr_read_f32(const float* streams, const float* read_logit, const float* norm_w,
                            float* out, float eps = kRmsEps, bool seq8 = true) noexcept {
    detail::wr_read_row_cpu(
        [&](int s, int d) -> float { return streams[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)]; },
        read_logit, norm_w, out, kDim, kNumStreams, eps, seq8);
}

// Unfused wr_write of M FP24 plane rows [M, 3, 3072] (mirrors wide_res_write_f4_fp24_kernel).
inline void ref_wr_write_fp24(
    const uint16_t* hi_in, const uint8_t* lo_in,
    uint16_t* hi_out, uint8_t* lo_out,
    const float* upd1, const float* upd2,
    const float* wl, const float* retl,
    float max_forget, int M) noexcept {
    if (!hi_in || !lo_in || !hi_out || !lo_out || !upd1 || !wl || !retl || M <= 0) return;
    for (int m = 0; m < M; ++m) {
        const size_t rb = static_cast<size_t>(m) * static_cast<size_t>(kFlatDim);
        const size_t hb = static_cast<size_t>(m) * static_cast<size_t>(kDim);
        detail::wr_write_row_fp24_cpu(
            hi_in + rb, lo_in + rb, hi_out + rb, lo_out + rb,
            upd1 + hb, upd2 ? (upd2 + hb) : nullptr, wl, retl, max_forget);
    }
}

// Wave-62 CPU mirror of v4_micro_reentry_single_fp24_fused_kernel (exact pending-write + d_early_stop semantics).
inline void ref_reentry_single_fp24_fused(
    const V4MicroBankHost& bank, int pair_slot, int M,
    const uint16_t* hi_in, const uint8_t* lo_in, float* P_out,
    uint16_t* hi_out, uint8_t* lo_out,
    const float* read_logit = nullptr, const float* norm_w = nullptr, float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr, const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr, const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr,
    int pass_idx = 2) {
    if (!bank.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !hi_in || !lo_in || !P_out || !hi_out || !lo_out) return;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    if (es) {
        if (has_pending_wr) {
            ref_wr_write_fp24(hi_in, lo_in, hi_out, lo_out,
                              pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, M);
        }
        return;
    }
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    std::vector<float> p_row(kFlatDim);
    std::vector<float> y_row(kFlatDim);
    std::vector<uint16_t> tmp_hi(kFlatDim);
    std::vector<uint8_t> tmp_lo(kFlatDim);
    for (int m = 0; m < M; ++m) {
        const size_t rb = static_cast<size_t>(m) * kFlatDim;
        const size_t hb = static_cast<size_t>(m) * kDim;
        if (has_pending_wr) {
            detail::wr_write_row_fp24_cpu(
                hi_in + rb, lo_in + rb, tmp_hi.data(), tmp_lo.data(),
                pending_upd1 + hb, pending_upd2 ? (pending_upd2 + hb) : nullptr,
                pending_wl, pending_retl, pending_max_forget);
            for (int i = 0; i < kFlatDim; ++i) p_row[static_cast<size_t>(i)] = unpack24(tmp_hi[i], tmp_lo[i]);
        } else {
            for (int i = 0; i < kFlatDim; ++i) p_row[static_cast<size_t>(i)] = unpack24(hi_in[rb + i], lo_in[rb + i]);
        }
        for (int i = 0; i < kFlatDim; ++i) P_out[rb + i] = p_row[static_cast<size_t>(i)];
        ref_prepare_micro_pass_f32(bank, pass_idx, pair_slot, 1, p_row.data(), p_row.data(), y_row.data());
        for (int i = 0; i < kFlatDim; ++i) pack24(y_row[static_cast<size_t>(i)], hi_out[rb + i], lo_out[rb + i]);
        if (fused_read) {
            detail::wr_read_row_cpu(
                [&](int s, int d) -> float {
                    return ref_round24(y_row[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)]);
                },
                read_logit, norm_w, d_mixed_out + hb, kDim, kNumStreams, norm_eps, true);
        }
    }
}

// Wave-62 CPU mirror of v4_micro_combine_single_fp24_fused_dual_read_kernel (exact pending-write + d_early_stop semantics).
inline void ref_combine_single_fp24_fused_dual_read(
    const V4MicroBankHost& bank, int pair_slot, int M,
    const float* P_in, uint16_t* hi_inout, uint8_t* lo_inout,
    float micro_skip_tau = 0.0f, uint8_t* skip_flags_out = nullptr,
    const float* read_logit1 = nullptr, const float* norm_w1 = nullptr, float* out1 = nullptr,
    const float* read_logit2 = nullptr, const float* norm_w2 = nullptr, float* out2 = nullptr,
    float norm_eps = kRmsEps, bool seq_reduce = true,
    const float* pending_upd1 = nullptr, const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr, const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr,
    int pass_idx = 2) {
    if (!bank.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_inout || !lo_inout) return;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    if (es) {
        if (fused_read) {
            for (int m = 0; m < M; ++m) {
                const size_t rb = static_cast<size_t>(m) * kFlatDim;
                const size_t hb = static_cast<size_t>(m) * kDim;
                ref_wr_read_fp24(hi_inout + rb, lo_inout + rb, read_logit1, norm_w1, out1 + hb, norm_eps, seq_reduce);
                if (fused_dual) {
                    ref_wr_read_fp24(hi_inout + rb, lo_inout + rb, read_logit2, norm_w2, out2 + hb, norm_eps, seq_reduce);
                }
            }
        }
        return;
    }
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);
    std::vector<float> cand_row(kFlatDim);
    std::vector<float> out_row(kFlatDim);
    std::vector<uint16_t> tmp_hi(kFlatDim);
    std::vector<uint8_t> tmp_lo(kFlatDim);
    for (int m = 0; m < M; ++m) {
        const size_t rb = static_cast<size_t>(m) * kFlatDim;
        const size_t hb = static_cast<size_t>(m) * kDim;
        bool do_skip = false;
        if (check_skip) {
            do_skip = skip_at(micro_gate_max(bank, pair_slot, P_in + rb, pass_idx), micro_skip_tau);
            if (skip_flags_out) skip_flags_out[m] = do_skip ? 1u : 0u;
        } else if (skip_flags_out) {
            skip_flags_out[m] = 0u;
        }
        if (do_skip) {
            for (int i = 0; i < kFlatDim; ++i) {
                const float pv = P_in[rb + i];
                out_row[static_cast<size_t>(i)] = pv;
                pack24(pv, hi_inout[rb + i], lo_inout[rb + i]);
            }
        } else {
            if (has_pending_wr) {
                detail::wr_write_row_fp24_cpu(
                    hi_inout + rb, lo_inout + rb, tmp_hi.data(), tmp_lo.data(),
                    pending_upd1 + hb, pending_upd2 ? (pending_upd2 + hb) : nullptr,
                    pending_wl, pending_retl, pending_max_forget);
                for (int i = 0; i < kFlatDim; ++i) cand_row[static_cast<size_t>(i)] = unpack24(tmp_hi[i], tmp_lo[i]);
            } else {
                for (int i = 0; i < kFlatDim; ++i) cand_row[static_cast<size_t>(i)] = unpack24(hi_inout[rb + i], lo_inout[rb + i]);
            }
            ref_combine_micro_pass_f32(bank, pass_idx, pair_slot, 1, P_in + rb, cand_row.data(), P_in + rb, out_row.data());
            for (int i = 0; i < kFlatDim; ++i) pack24(out_row[static_cast<size_t>(i)], hi_inout[rb + i], lo_inout[rb + i]);
        }
        if (fused_read) {
            auto reg = [&](int s, int d) -> float {
                return ref_round24(out_row[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)]);
            };
            detail::wr_read_row_cpu(reg, read_logit1, norm_w1, out1 + hb, kDim, kNumStreams, norm_eps, seq_reduce);
            if (fused_dual) {
                detail::wr_read_row_cpu(reg, read_logit2, norm_w2, out2 + hb, kDim, kNumStreams, norm_eps, seq_reduce);
            }
        }
    }
}

// Wave-76A F4B (NEFON_V4_BANK_BF16=1): dim3(M, 12) tiled BF16 bank_micro layout constants.
inline constexpr int kBf16Tiles      = 12;                  // 48 CTAs at M=4
inline constexpr int kBf16TileCols   = kDim / kBf16Tiles;   // 256 == blockDim.x (1 col/thread across 3 streams)
inline constexpr int kBf16PartStride = 80;                  // floats per (m, tile) in tmp_part
inline constexpr int kBf16NormStride = 8;                   // floats per (m, tile) in tmp_norm
static_assert(kBf16Tiles * kBf16TileCols == kDim, "kDim must be divisible by kBf16Tiles");

// Exact IEEE-754 float -> BF16 RNE conversion. On BF16-sourced safetensors tensors,
// f32_to_bf16_rne(bf16_u16_to_f32(raw)) == raw bit-for-bit (0-bit lossless).
NEFON_V4_HD inline float bf16_u16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
#if defined(__HIPCC__) || defined(__CUDACC__)
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        const uint16_t hi = static_cast<uint16_t>(bits >> 16);
        return ((bits & 0x007FFFFFu) != 0u) ? static_cast<uint16_t>(hi | 0x0040u) : hi;
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

struct V4Bf16TmpLayout {
    size_t off_done = 0;
    size_t off_part = 0;
    size_t off_norm = 0;
    size_t off_va   = 0;
    size_t off_vb   = 0;
    size_t total_bytes = 0;
};

inline V4Bf16TmpLayout compute_v4_bf16_tmp_layout(int max_rows) noexcept {
    auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mr = static_cast<size_t>(std::max(1, max_rows));
    V4Bf16TmpLayout l{};
    l.off_done = 0;
    l.off_part = l.off_done + al256(mr * sizeof(int32_t));
    l.off_norm = l.off_part + al256(mr * kBf16Tiles * kBf16PartStride * sizeof(float));
    l.off_va   = l.off_norm + al256(mr * kBf16Tiles * kBf16NormStride * sizeof(float));
    l.off_vb   = l.off_va   + al256(mr * kFlatDim * sizeof(float));
    l.total_bytes = l.off_vb + al256(mr * kFlatDim * sizeof(float));
    return l;
}

// Host-packed BF16 bank_micro representation:
//   - 7 weight matrices stored in BF16 (0-bit lossless vs BF16 safetensors on disk!)
//   - 4 output-projected matrices ([9216, R]) transposed to [R, 9216] for coalesced 64 B warp reads
//   - tok0_w pre-folded as exact FP32 sum tok0_w_sum_f32[16, 9216] = tok0_w[:, :9216] + tok0_w[:, 9216:]
//     (same 576 KiB as BF16 [16, 18432], half the loads/unpacks, zero BF16 re-rounding loss!)
struct V4BankMicroBf16Host {
    std::vector<uint16_t> erase0_w;       // [16, 9216]
    std::vector<uint16_t> erase2_w_t;     // [16, 9216] (transposed from [9216, 16])
    std::vector<uint16_t> reentry_down_w; // [8, 9216]
    std::vector<uint16_t> reentry_up_w_t; // [8, 9216]  (transposed from [9216, 8])
    std::vector<uint16_t> delta_down_w;   // [8, 9216]
    std::vector<uint16_t> delta_up_w_t;   // [8, 9216]  (transposed from [9216, 8])
    std::vector<float>    tok0_w_sum_f32; // [16, 9216] (exact FP32 sum of the two halves)
    std::vector<uint16_t> tok2_w_t;       // [16, 9216] (transposed from [9216, 16])
};

inline bool pack_v4_bank_micro_bf16_host(
    const V4MicroBankHost& h,
    V4BankMicroBf16Host& out,
    std::string* err = nullptr)
{
    if (!h.loaded) {
        if (err) *err = "V4MicroBankHost is not loaded";
        return false;
    }
    const size_t n16 = static_cast<size_t>(kMicroHid) * kFlatDim;
    const size_t n8  = static_cast<size_t>(kMicroRank) * kFlatDim;
    if (h.erase0_w.size() != n16 || h.erase2_w.size() != n16 ||
        h.reentry_down_w.size() != n8 || h.reentry_up_w.size() != n8 ||
        h.delta_down_w.size() != n8 || h.delta_up_w.size() != n8 ||
        h.tok0_w.size() != n16 * 2u || h.tok2_w.size() != n16) {
        if (err) *err = "V4MicroBankHost matrix shape mismatch for BF16 packing";
        return false;
    }
    auto pack_row = [](const std::vector<float>& src, std::vector<uint16_t>& dst) {
        dst.resize(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16_rne(src[i]);
    };
    auto pack_tr = [](const std::vector<float>& src, int rows_flat, int cols_r, std::vector<uint16_t>& dst) {
        dst.resize(static_cast<size_t>(cols_r) * rows_flat);
        for (int idx = 0; idx < rows_flat; ++idx) {
            const size_t sbase = static_cast<size_t>(idx) * cols_r;
            for (int r = 0; r < cols_r; ++r) {
                dst[static_cast<size_t>(r) * rows_flat + idx] = f32_to_bf16_rne(src[sbase + r]);
            }
        }
    };
    pack_row(h.erase0_w, out.erase0_w);
    pack_row(h.reentry_down_w, out.reentry_down_w);
    pack_row(h.delta_down_w, out.delta_down_w);
    pack_tr(h.erase2_w, kFlatDim, kMicroHid, out.erase2_w_t);
    pack_tr(h.reentry_up_w, kFlatDim, kMicroRank, out.reentry_up_w_t);
    pack_tr(h.delta_up_w, kFlatDim, kMicroRank, out.delta_up_w_t);
    pack_tr(h.tok2_w, kFlatDim, kMicroHid, out.tok2_w_t);
    out.tok0_w_sum_f32.resize(n16);
    for (int r = 0; r < kMicroHid; ++r) {
        const size_t sbase = static_cast<size_t>(r) * (2u * kFlatDim);
        const size_t dbase = static_cast<size_t>(r) * kFlatDim;
        for (int idx = 0; idx < kFlatDim; ++idx) {
            out.tok0_w_sum_f32[dbase + idx] = h.tok0_w[sbase + idx] + h.tok0_w[sbase + kFlatDim + idx];
        }
    }
    return true;
}

// Pure-CPU exact reference matching the Wave-76A dim3(M, 12) tiled BF16 GPU kernels.
namespace bf16_cpu_detail {

inline float silu_f32(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float z = std::exp(x);
    return z / (1.0f + z);
}
inline float sigmoid_neg_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return z / (1.0f + z);
    }
    return 1.0f / (1.0f + std::exp(x));
}
inline float round24_f32(float x) noexcept {
    uint16_t h = 0;
    uint8_t l = 0;
    pack24(x, h, l);
    return unpack24(h, l);
}

inline void fused_read_cpu(
    const uint16_t* hi, const uint8_t* lo, int m,
    const float* r1, const float* norm_w1, float* out1,
    const float* r2, const float* norm_w2, float* out2,
    float norm_eps)
{
    const size_t base = static_cast<size_t>(m) * kFlatDim;
    float sq1 = 0.0f, sq2 = 0.0f;
    for (int d = 0; d < kDim; ++d) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            const float v = unpack24(hi[base + s * kDim + d], lo[base + s * kDim + d]);
            m1 = std::fma(r1[s], v, m1);
            if (out2 != nullptr && r2 != nullptr) m2 = std::fma(r2[s], v, m2);
        }
        sq1 = std::fma(m1, m1, sq1);
        sq2 = std::fma(m2, m2, sq2);
    }
    const float inv1 = 1.0f / std::sqrt(sq1 / float(kDim) + norm_eps);
    const float inv2 = (out2 != nullptr && r2 != nullptr) ? (1.0f / std::sqrt(sq2 / float(kDim) + norm_eps)) : 0.0f;
    for (int d = 0; d < kDim; ++d) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            const float v = unpack24(hi[base + s * kDim + d], lo[base + s * kDim + d]);
            m1 = std::fma(r1[s], v, m1);
            if (out2 != nullptr && r2 != nullptr) m2 = std::fma(r2[s], v, m2);
        }
        out1[static_cast<size_t>(m) * kDim + d] = m1 * inv1 * (norm_w1 ? norm_w1[d] : 1.0f);
        if (out2 != nullptr && r2 != nullptr) {
            out2[static_cast<size_t>(m) * kDim + d] = m2 * inv2 * (norm_w2 ? norm_w2[d] : 1.0f);
        }
    }
}

} // namespace bf16_cpu_detail

inline void ref_v4_bf16_reentry_t12_fp24(
    const V4MicroBankHost& w,
    const V4BankMicroBf16Host& bw,
    int pass_idx,
    int pair_slot,
    int M,
    const uint16_t* hi_in, const uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out, uint8_t* lo_out,
    const float* read_logit = nullptr, const float* norm_w = nullptr, float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr, const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr, const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* early_stop = nullptr)
{
    const bool es = (early_stop != nullptr && early_stop[0] != 0);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const float* eb = (pass_idx == 3 && !w.pass_m3.erase0_b_folded.empty())
        ? (w.pass_m3.erase0_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroHid)
        : (w.erase0_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroHid);
    const float* rb = (pass_idx == 3 && !w.pass_m3.reentry_down_b_folded.empty())
        ? (w.pass_m3.reentry_down_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroRank)
        : (w.reentry_down_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroRank);

    float wr_w[kNumStreams]{}, wr_ret[kNumStreams]{};
    if (has_pwr) {
        for (int s = 0; s < kNumStreams; ++s) {
            wr_w[s] = 2.0f * bf16_cpu_detail::sigmoid_f32(pending_wl[s]);
            wr_ret[s] = 1.0f - pending_max_forget * bf16_cpu_detail::sigmoid_neg_f32(pending_retl[s]);
        }
    }
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(M);
    std::vector<uint8_t> tmp(lay.total_bytes, 0u);
    float* tmp_part = reinterpret_cast<float*>(tmp.data() + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tmp.data() + lay.off_norm);
    float* tmp_va   = reinterpret_cast<float*>(tmp.data() + lay.off_va);
    float* tmp_vb   = reinterpret_cast<float*>(tmp.data() + lay.off_vb);

    for (int m = 0; m < M; ++m) {
        const size_t row = static_cast<size_t>(m) * kFlatDim;
        if (es) {
            if (has_pwr) {
                for (int d = 0; d < kDim; ++d) {
                    const size_t uoff = static_cast<size_t>(m) * kDim + d;
                    const float u = pending_upd1[uoff] + (pending_upd2 ? pending_upd2[uoff] : 0.0f);
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        pack24(std::fma(unpack24(hi_in[row + idx], lo_in[row + idx]), wr_ret[s], u * wr_w[s]),
                               hi_out[row + idx], lo_out[row + idx]);
                    }
                }
            }
            continue;
        }
        // S1: 12 tiles
        for (int tile = 0; tile < kBf16Tiles; ++tile) {
            float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
            for (int s = 0; s < kNumStreams; ++s) {
                float sq = 0.0f, er[kMicroHid]{}, rd[kMicroRank]{};
                for (int tid = 0; tid < kBf16TileCols; ++tid) {
                    const int d = tile * kBf16TileCols + tid;
                    const int idx = s * kDim + d;
                    float v = unpack24(hi_in[row + idx], lo_in[row + idx]);
                    if (has_pwr) {
                        const size_t uoff = static_cast<size_t>(m) * kDim + d;
                        const float u = pending_upd1[uoff] + (pending_upd2 ? pending_upd2[uoff] : 0.0f);
                        v = bf16_cpu_detail::round24_f32(std::fma(v, wr_ret[s], u * wr_w[s]));
                    }
                    P_out[row + idx] = v;
                    sq += v * v;
                    for (int r = 0; r < kMicroHid; ++r)
                        er[r] += bf16_u16_to_f32(bw.erase0_w[static_cast<size_t>(r) * kFlatDim + idx]) * v;
                    for (int r = 0; r < kMicroRank; ++r)
                        rd[r] += bf16_u16_to_f32(bw.reentry_down_w[static_cast<size_t>(r) * kFlatDim + idx]) * v;
                }
                pt[s] = sq;
                for (int r = 0; r < kMicroHid; ++r) pt[3 + s * kMicroHid + r] = er[r];
                for (int r = 0; r < kMicroRank; ++r) pt[51 + s * kMicroRank + r] = rd[r];
            }
        }
        // S2: reduce partials + compute va/vb + norms
        float inv[kNumStreams]{}, er_h[kMicroHid]{}, rd_h[kMicroRank]{};
        for (int s = 0; s < kNumStreams; ++s) {
            float sq = 0.0f;
            for (int tile = 0; tile < kBf16Tiles; ++tile)
                sq += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + s];
            inv[s] = 1.0f / std::sqrt(sq / float(kDim) + kRmsEps);
        }
        for (int r = 0; r < kMicroHid; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                float sa = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile)
                    sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 3 + s * kMicroHid + r];
                acc += sa * inv[s];
            }
            er_h[r] = bf16_cpu_detail::silu_f32(acc + eb[r]);
        }
        for (int r = 0; r < kMicroRank; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                float sa = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile)
                    sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 51 + s * kMicroRank + r];
                acc += sa * inv[s];
            }
            rd_h[r] = bf16_cpu_detail::silu_f32(acc + rb[r]);
        }
        for (int tile = 0; tile < kBf16Tiles; ++tile) {
            float b_sq[kNumStreams]{}, w_sq[kNumStreams]{};
            for (int tid = 0; tid < kBf16TileCols; ++tid) {
                const int d = tile * kBf16TileCols + tid;
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    const float pv = P_out[row + idx];
                    float wr = 0.0f;
                    for (int r = 0; r < kMicroRank; ++r)
                        wr += bf16_u16_to_f32(bw.reentry_up_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * rd_h[r];
                    float ea = w.erase2_b[idx];
                    for (int r = 0; r < kMicroHid; ++r)
                        ea += bf16_u16_to_f32(bw.erase2_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * er_h[r];
                    const float beta_e = bf16_cpu_detail::sigmoid_f32(ea) * w.abs_g_tanh;
                    tmp_va[row + idx] = (1.0f - beta_e) * pv;
                    tmp_vb[row + idx] = wr;
                    b_sq[s] += pv * pv;
                    w_sq[s] += wr * wr;
                }
            }
            float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
            for (int s = 0; s < kNumStreams; ++s) { nm[s] = b_sq[s]; nm[3 + s] = w_sq[s]; }
        }
        // Last-CTA epilogue
        float cscale[kNumStreams]{};
        for (int s = 0; s < kNumStreams; ++s) {
            float bq = 0.0f, wq = 0.0f;
            for (int tile = 0; tile < kBf16Tiles; ++tile) {
                const float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
                bq += nm[s];
                wq += nm[3 + s];
            }
            const float bn = std::max(std::sqrt(bq), kRmsEps);
            const float wn = std::max(std::sqrt(wq), kRmsEps);
            cscale[s] = std::min(1.0f, (kRldMax * bn) / wn) * w.g_tanh;
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const int idx = s * kDim + d;
                pack24(tmp_va[row + idx] + tmp_vb[row + idx] * cscale[s], hi_out[row + idx], lo_out[row + idx]);
            }
        }
        if (fused_read) {
            float r1[kNumStreams]{};
            for (int s = 0; s < kNumStreams; ++s) r1[s] = bf16_cpu_detail::sigmoid_f32(read_logit[s]);
            bf16_cpu_detail::fused_read_cpu(hi_out, lo_out, m, r1, norm_w, d_mixed_out, nullptr, nullptr, nullptr, norm_eps);
        }
    }
}

inline void ref_v4_bf16_combine_t12_fp24(
    const V4MicroBankHost& w,
    const V4BankMicroBf16Host& bw,
    int pass_idx,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_inout, uint8_t* lo_inout,
    float micro_skip_tau = 0.0f,
    uint8_t* skip_flags = nullptr,
    const float* read_logit1 = nullptr, const float* norm_w1 = nullptr, float* out1 = nullptr,
    const float* read_logit2 = nullptr, const float* norm_w2 = nullptr, float* out2 = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr, const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr, const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* early_stop = nullptr,
    bool fuse_next_reentry_m3 = false,
    float* P_m3_out = nullptr)
{
    const bool es = (early_stop != nullptr && early_stop[0] != 0);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const bool use_m3 = (pass_idx == 3 && !w.pass_m3.film_gamma.empty());
    const float* gm = (use_m3 ? w.pass_m3.film_gamma.data() : w.film_gamma_m2.data()) + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = (use_m3 ? w.pass_m3.film_beta.data() : w.film_beta_m2.data()) + static_cast<size_t>(pair_slot) * kDim;
    const float* tb = (use_m3 ? w.pass_m3.tok0_b_folded.data() : w.tok0_b_folded_m2.data()) + static_cast<size_t>(pair_slot) * kMicroHid;
    const float eta_val = use_m3 ? w.pass_m3.eta[static_cast<size_t>(pair_slot)] : w.eta_m2[static_cast<size_t>(pair_slot)];

    float wr_w[kNumStreams]{}, wr_ret[kNumStreams]{};
    if (has_pwr) {
        for (int s = 0; s < kNumStreams; ++s) {
            wr_w[s] = 2.0f * bf16_cpu_detail::sigmoid_f32(pending_wl[s]);
            wr_ret[s] = 1.0f - pending_max_forget * bf16_cpu_detail::sigmoid_neg_f32(pending_retl[s]);
        }
    }
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(M);
    std::vector<uint8_t> tmp(lay.total_bytes, 0u);
    float* tmp_part = reinterpret_cast<float*>(tmp.data() + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tmp.data() + lay.off_norm);
    float* tmp_va   = reinterpret_cast<float*>(tmp.data() + lay.off_va);
    float* tmp_vb   = reinterpret_cast<float*>(tmp.data() + lay.off_vb);

    for (int m = 0; m < M; ++m) {
        const size_t row = static_cast<size_t>(m) * kFlatDim;
        if (es) {
            if (fused_read && !fuse_next_reentry_m3) {
                float r1[kNumStreams]{}, r2[kNumStreams]{};
                for (int s = 0; s < kNumStreams; ++s) {
                    r1[s] = bf16_cpu_detail::sigmoid_f32(read_logit1[s]);
                    if (fused_dual) r2[s] = bf16_cpu_detail::sigmoid_f32(read_logit2[s]);
                }
                bf16_cpu_detail::fused_read_cpu(hi_inout, lo_inout, m, r1, norm_w1, out1,
                                                fused_dual ? r2 : nullptr, norm_w2, fused_dual ? out2 : nullptr, norm_eps);
            }
            continue;
        }
        auto load_cand = [&](int s, int d) -> float {
            const float oldv = unpack24(hi_inout[row + s * kDim + d], lo_inout[row + s * kDim + d]);
            if (!has_pwr) return oldv;
            const size_t uoff = static_cast<size_t>(m) * kDim + d;
            const float u = pending_upd1[uoff] + (pending_upd2 ? pending_upd2[uoff] : 0.0f);
            return bf16_cpu_detail::round24_f32(std::fma(oldv, wr_ret[s], u * wr_w[s]));
        };
        // S1: 12 tiles
        for (int tile = 0; tile < kBf16Tiles; ++tile) {
            float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
            for (int s = 0; s < kNumStreams; ++s) {
                float sd = 0.0f, spq = 0.0f, da[kMicroRank]{}, ta[kMicroHid]{};
                for (int tid = 0; tid < kBf16TileCols; ++tid) {
                    const int d = tile * kBf16TileCols + tid;
                    const int idx = s * kDim + d;
                    const float pv = P_in[row + idx];
                    const float dv = load_cand(s, d) - pv;
                    sd += dv * dv;
                    spq += pv * pv;
                    for (int r = 0; r < kMicroRank; ++r)
                        da[r] += bf16_u16_to_f32(bw.delta_down_w[static_cast<size_t>(r) * kFlatDim + idx]) * dv;
                    for (int r = 0; r < kMicroHid; ++r)
                        ta[r] += bw.tok0_w_sum_f32[static_cast<size_t>(r) * kFlatDim + idx] * pv;
                }
                pt[s] = sd;
                pt[3 + s] = spq;
                for (int r = 0; r < kMicroRank; ++r) pt[6 + s * kMicroRank + r] = da[r];
                for (int r = 0; r < kMicroHid; ++r) pt[30 + s * kMicroHid + r] = ta[r];
            }
        }
        // S2: reduce partials + compute z (va), g_tok (vb), norms
        float inv_d[kNumStreams]{}, inv_p[kNumStreams]{}, p_norm[kNumStreams]{}, dh[kMicroRank]{}, th[kMicroHid]{};
        for (int s = 0; s < kNumStreams; ++s) {
            float sd = 0.0f, spq = 0.0f;
            for (int tile = 0; tile < kBf16Tiles; ++tile) {
                const float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
                sd += pt[s];
                spq += pt[3 + s];
            }
            inv_d[s] = 1.0f / std::sqrt(sd / float(kDim) + kRmsEps);
            inv_p[s] = 1.0f / std::sqrt(spq / float(kDim) + kRmsEps);
            p_norm[s] = std::max(std::sqrt(spq), kRmsEps);
        }
        for (int r = 0; r < kMicroRank; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                float sa = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile)
                    sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 6 + s * kMicroRank + r];
                acc += sa * inv_d[s];
            }
            dh[r] = bf16_cpu_detail::silu_f32(acc);
        }
        for (int r = 0; r < kMicroHid; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                float sa = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile)
                    sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 30 + s * kMicroHid + r];
                acc += sa * inv_p[s];
            }
            th[r] = bf16_cpu_detail::silu_f32(acc + tb[r]);
        }
        for (int tile = 0; tile < kBf16Tiles; ++tile) {
            float z_sq[kNumStreams]{}, bad = 0.0f, max_g = 0.0f;
            for (int tid = 0; tid < kBf16TileCols; ++tid) {
                const int d = tile * kBf16TileCols + tid;
                const float dr[3] = {
                    load_cand(0, d) - P_in[row + d],
                    load_cand(1, d) - P_in[row + kDim + d],
                    load_cand(2, d) - P_in[row + 2 * kDim + d]
                };
                const float gmd = 1.0f + gm[d];
                const float btd = bt[d];
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    const float h = dr[s] + w.cross_stream[s * 3 + 0] * dr[0] +
                                    w.cross_stream[s * 3 + 1] * dr[1] + w.cross_stream[s * 3 + 2] * dr[2];
                    float du = 0.0f;
                    for (int r = 0; r < kMicroRank; ++r)
                        du += bf16_u16_to_f32(bw.delta_up_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * dh[r];
                    const float pv = P_in[row + idx];
                    const float zv = h * gmd + btd * (pv * inv_p[s]) + du;
                    float ta = w.tok2_b[idx];
                    for (int r = 0; r < kMicroHid; ++r)
                        ta += bf16_u16_to_f32(bw.tok2_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * th[r];
                    const float gt = bf16_cpu_detail::sigmoid_f32(ta);
                    if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
                        if (!std::isfinite(ta) || !std::isfinite(gt)) bad = 1.0f;
                        else max_g = std::max(max_g, gt);
                    }
                    tmp_va[row + idx] = zv;
                    tmp_vb[row + idx] = gt;
                    z_sq[s] += zv * zv;
                }
            }
            float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
            for (int s = 0; s < kNumStreams; ++s) nm[s] = z_sq[s];
            nm[3] = bad;
            nm[4] = max_g;
        }
        float tot_bad = 0.0f, blk_max_g = 0.0f, z_tot[kNumStreams]{};
        for (int tile = 0; tile < kBf16Tiles; ++tile) {
            const float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
            for (int s = 0; s < kNumStreams; ++s) z_tot[s] += nm[s];
            tot_bad += nm[3];
            blk_max_g = std::max(blk_max_g, nm[4]);
        }
        const bool do_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) &&
                             (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
        if (skip_flags != nullptr) skip_flags[m] = do_skip ? 1u : 0u;
        const float step_scale = kAlphaStep * eta_val * w.g_tanh;
        float cscale[kNumStreams]{};
        for (int s = 0; s < kNumStreams; ++s) {
            const float zn = std::max(std::sqrt(z_tot[s]), kRmsEps);
            cscale[s] = std::min(1.0f, (kRldMax * p_norm[s]) / zn) * step_scale;
        }
        if (fuse_next_reentry_m3) {
            // Fused combine(m=2) epilogue + reentry(m=3) S1+S2 without writing/reading intermediate m=2 q.
            float* p3 = (P_m3_out != nullptr) ? P_m3_out : const_cast<float*>(P_in);
            const float* eb3 = w.pass_m3.erase0_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroHid;
            const float* rb3 = w.pass_m3.reentry_down_b_folded.data() + static_cast<size_t>(pair_slot) * kMicroRank;
            for (int tile = 0; tile < kBf16Tiles; ++tile) {
                float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sq = 0.0f, er[kMicroHid]{}, rd[kMicroRank]{};
                    for (int tid = 0; tid < kBf16TileCols; ++tid) {
                        const int d = tile * kBf16TileCols + tid;
                        const int idx = s * kDim + d;
                        const float raw = do_skip ? P_in[row + idx]
                                                  : (P_in[row + idx] + cscale[s] * tmp_vb[row + idx] * tmp_va[row + idx]);
                        const float v24 = bf16_cpu_detail::round24_f32(raw);
                        p3[row + idx] = v24;
                        sq += v24 * v24;
                        for (int r = 0; r < kMicroHid; ++r)
                            er[r] += bf16_u16_to_f32(bw.erase0_w[static_cast<size_t>(r) * kFlatDim + idx]) * v24;
                        for (int r = 0; r < kMicroRank; ++r)
                            rd[r] += bf16_u16_to_f32(bw.reentry_down_w[static_cast<size_t>(r) * kFlatDim + idx]) * v24;
                    }
                    pt[s] = sq;
                    for (int r = 0; r < kMicroHid; ++r) pt[3 + s * kMicroHid + r] = er[r];
                    for (int r = 0; r < kMicroRank; ++r) pt[51 + s * kMicroRank + r] = rd[r];
                }
            }
            float inv3[kNumStreams]{}, er3[kMicroHid]{}, rd3[kMicroRank]{};
            for (int s = 0; s < kNumStreams; ++s) {
                float sq = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile)
                    sq += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + s];
                inv3[s] = 1.0f / std::sqrt(sq / float(kDim) + kRmsEps);
            }
            for (int r = 0; r < kMicroHid; ++r) {
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int tile = 0; tile < kBf16Tiles; ++tile)
                        sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 3 + s * kMicroHid + r];
                    acc += sa * inv3[s];
                }
                er3[r] = bf16_cpu_detail::silu_f32(acc + eb3[r]);
            }
            for (int r = 0; r < kMicroRank; ++r) {
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int tile = 0; tile < kBf16Tiles; ++tile)
                        sa += tmp_part[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride + 51 + s * kMicroRank + r];
                    acc += sa * inv3[s];
                }
                rd3[r] = bf16_cpu_detail::silu_f32(acc + rb3[r]);
            }
            for (int tile = 0; tile < kBf16Tiles; ++tile) {
                float b_sq[kNumStreams]{}, w_sq[kNumStreams]{};
                for (int tid = 0; tid < kBf16TileCols; ++tid) {
                    const int d = tile * kBf16TileCols + tid;
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        const float pv = p3[row + idx];
                        float wr = 0.0f;
                        for (int r = 0; r < kMicroRank; ++r)
                            wr += bf16_u16_to_f32(bw.reentry_up_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * rd3[r];
                        float ea = w.erase2_b[idx];
                        for (int r = 0; r < kMicroHid; ++r)
                            ea += bf16_u16_to_f32(bw.erase2_w_t[static_cast<size_t>(r) * kFlatDim + idx]) * er3[r];
                        const float beta_e = bf16_cpu_detail::sigmoid_f32(ea) * w.abs_g_tanh;
                        tmp_va[row + idx] = (1.0f - beta_e) * pv;
                        tmp_vb[row + idx] = wr;
                        b_sq[s] += pv * pv;
                        w_sq[s] += wr * wr;
                    }
                }
                float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
                for (int s = 0; s < kNumStreams; ++s) { nm[s] = b_sq[s]; nm[3 + s] = w_sq[s]; }
            }
            float cs3[kNumStreams]{};
            for (int s = 0; s < kNumStreams; ++s) {
                float bq = 0.0f, wq = 0.0f;
                for (int tile = 0; tile < kBf16Tiles; ++tile) {
                    const float* nm = tmp_norm + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride;
                    bq += nm[s];
                    wq += nm[3 + s];
                }
                cs3[s] = std::min(1.0f, (kRldMax * std::max(std::sqrt(bq), kRmsEps)) / std::max(std::sqrt(wq), kRmsEps)) * w.g_tanh;
            }
            for (int s = 0; s < kNumStreams; ++s) {
                for (int d = 0; d < kDim; ++d) {
                    const int idx = s * kDim + d;
                    pack24(tmp_va[row + idx] + tmp_vb[row + idx] * cs3[s], hi_inout[row + idx], lo_inout[row + idx]);
                }
            }
            if (fused_read) {
                float r1[kNumStreams]{};
                for (int s = 0; s < kNumStreams; ++s) r1[s] = bf16_cpu_detail::sigmoid_f32(read_logit1[s]);
                bf16_cpu_detail::fused_read_cpu(hi_inout, lo_inout, m, r1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps);
            }
            continue;
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const int idx = s * kDim + d;
                const float val = do_skip ? P_in[row + idx]
                                          : (P_in[row + idx] + cscale[s] * tmp_vb[row + idx] * tmp_va[row + idx]);
                pack24(val, hi_inout[row + idx], lo_inout[row + idx]);
            }
        }
        if (fused_read) {
            float r1[kNumStreams]{}, r2[kNumStreams]{};
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = bf16_cpu_detail::sigmoid_f32(read_logit1[s]);
                if (fused_dual) r2[s] = bf16_cpu_detail::sigmoid_f32(read_logit2[s]);
            }
            bf16_cpu_detail::fused_read_cpu(hi_inout, lo_inout, m, r1, norm_w1, out1,
                                            fused_dual ? r2 : nullptr, norm_w2, fused_dual ? out2 : nullptr, norm_eps);
        }
    }
}

struct V4MicroBankDevice {
    void* base = nullptr;
    size_t bytes = 0;

    // Wave-76A F4B (NEFON_V4_BANK_BF16=1): BF16 weight matrices + pre-folded FP32 tok0_w_sum.
    bool bf16_mode = false;
    const uint16_t* erase0_w_bf16 = nullptr;       // [16, 9216]
    const uint16_t* erase2_w_bf16 = nullptr;       // [16, 9216] (transposed)
    const uint16_t* reentry_down_w_bf16 = nullptr; // [8, 9216]
    const uint16_t* reentry_up_w_bf16 = nullptr;   // [8, 9216]  (transposed)
    const uint16_t* delta_down_w_bf16 = nullptr;   // [8, 9216]
    const uint16_t* delta_up_w_bf16 = nullptr;     // [8, 9216]  (transposed)
    const float*    tok0_w_sum_f32 = nullptr;      // [16, 9216]
    const uint16_t* tok2_w_bf16 = nullptr;         // [16, 9216] (transposed)

    const float* erase0_w = nullptr;
    const float* erase0_b = nullptr;       // [8, 16]
    const float* erase2_w = nullptr;
    const float* erase2_b = nullptr;       // [9216]
    const float* reentry_down_w = nullptr;
    const float* reentry_down_b = nullptr; // [8, 8]
    const float* reentry_up_w = nullptr;
    const float* delta_down_w = nullptr;
    const float* delta_up_w = nullptr;
    const float* tok0_w = nullptr;
    const float* tok0_b = nullptr;         // [8, 16]
    const float* tok2_w = nullptr;
    const float* tok2_b = nullptr;         // [9216]
    const float* film_gamma = nullptr;     // [8, 3072]
    const float* film_beta = nullptr;      // [8, 3072]
    const float* cross_stream = nullptr;   // [9]
    const float* eta = nullptr;            // [8]
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;

    // Wave-65: optional pass_idx=3 pre-folded pointers for zero-launch-overhead k_micro=3.
    const float* erase0_b_m3 = nullptr;       // [8, 16]
    const float* reentry_down_b_m3 = nullptr; // [8, 8]
    const float* tok0_b_m3 = nullptr;         // [8, 16]
    const float* film_gamma_m3 = nullptr;     // [8, 3072]
    const float* film_beta_m3 = nullptr;      // [8, 3072]
    const float* eta_m3 = nullptr;            // [8]

    bool loaded() const noexcept { return base != nullptr; }

    V4MicroBankDevice view_for_pass(int pass_idx) const noexcept {
        V4MicroBankDevice v = *this;
        if (pass_idx == 3 && erase0_b_m3 != nullptr) {
            v.erase0_b = erase0_b_m3;
            v.reentry_down_b = reentry_down_b_m3;
            v.tok0_b = tok0_b_m3;
            v.film_gamma = film_gamma_m3;
            v.film_beta = film_beta_m3;
            v.eta = eta_m3;
        }
        return v;
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    void release() noexcept {
        if (base != nullptr) {
            (void)cudaFree(base);
            base = nullptr;
        }
        bytes = 0;
        erase0_w = erase0_b = erase2_w = erase2_b = nullptr;
        reentry_down_w = reentry_down_b = reentry_up_w = nullptr;
        delta_down_w = delta_up_w = nullptr;
        tok0_w = tok0_b = tok2_w = tok2_b = nullptr;
        film_gamma = film_beta = cross_stream = eta = nullptr;
        erase0_b_m3 = reentry_down_b_m3 = tok0_b_m3 = nullptr;
        film_gamma_m3 = film_beta_m3 = eta_m3 = nullptr;
        erase0_w_bf16 = erase2_w_bf16 = nullptr;
        reentry_down_w_bf16 = reentry_up_w_bf16 = nullptr;
        delta_down_w_bf16 = delta_up_w_bf16 = nullptr;
        tok0_w_sum_f32 = nullptr;
        tok2_w_bf16 = nullptr;
        bf16_mode = false;
        g_tanh = abs_g_tanh = 0.0f;
    }
#endif
};

#if defined(__HIPCC__) || defined(__CUDACC__)

inline bool upload_v4_bank_micro(
    const V4MicroBankHost& h,
    V4MicroBankDevice& d,
    cudaStream_t stream,
    std::string* err = nullptr,
    bool use_bf16 = false)
{
    d.release();
    if (!h.loaded) {
        if (err) *err = "V4MicroBankHost is not loaded";
        return false;
    }
    auto al = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    size_t off = 0;
    auto take_f32 = [&](size_t elems) -> size_t {
        const size_t cur = off;
        off += al(elems * sizeof(float));
        return cur;
    };
    auto take_u16 = [&](size_t elems) -> size_t {
        const size_t cur = off;
        off += al(elems * sizeof(uint16_t));
        return cur;
    };

    V4BankMicroBf16Host bf16_host;
    if (use_bf16 && !pack_v4_bank_micro_bf16_host(h, bf16_host, err)) {
        return false;
    }

    const size_t o_er0_w = use_bf16 ? take_u16(bf16_host.erase0_w.size())       : take_f32(h.erase0_w.size());
    const size_t o_er0_b = take_f32(h.erase0_b_folded_m2.size());
    const size_t o_er2_w = use_bf16 ? take_u16(bf16_host.erase2_w_t.size())     : take_f32(h.erase2_w.size());
    const size_t o_er2_b = take_f32(h.erase2_b.size());
    const size_t o_rd_w  = use_bf16 ? take_u16(bf16_host.reentry_down_w.size()) : take_f32(h.reentry_down_w.size());
    const size_t o_rd_b  = take_f32(h.reentry_down_b_folded_m2.size());
    const size_t o_ru_w  = use_bf16 ? take_u16(bf16_host.reentry_up_w_t.size()) : take_f32(h.reentry_up_w.size());
    const size_t o_dd_w  = use_bf16 ? take_u16(bf16_host.delta_down_w.size())   : take_f32(h.delta_down_w.size());
    const size_t o_du_w  = use_bf16 ? take_u16(bf16_host.delta_up_w_t.size())   : take_f32(h.delta_up_w.size());
    const size_t o_t0_w  = use_bf16 ? take_f32(bf16_host.tok0_w_sum_f32.size()) : take_f32(h.tok0_w.size());
    const size_t o_t0_b  = take_f32(h.tok0_b_folded_m2.size());
    const size_t o_t2_w  = use_bf16 ? take_u16(bf16_host.tok2_w_t.size())       : take_f32(h.tok2_w.size());
    const size_t o_t2_b  = take_f32(h.tok2_b.size());
    const size_t o_fg    = take_f32(h.film_gamma_m2.size());
    const size_t o_fb    = take_f32(h.film_beta_m2.size());
    const size_t o_cs    = take_f32(h.cross_stream.size());
    const size_t o_eta   = take_f32(h.eta_m2.size());
    const bool has_m3 = !h.pass_m3.film_gamma.empty();
    const size_t o_er0_b3 = has_m3 ? take_f32(h.pass_m3.erase0_b_folded.size()) : 0u;
    const size_t o_rd_b3  = has_m3 ? take_f32(h.pass_m3.reentry_down_b_folded.size()) : 0u;
    const size_t o_t0_b3  = has_m3 ? take_f32(h.pass_m3.tok0_b_folded.size()) : 0u;
    const size_t o_fg3    = has_m3 ? take_f32(h.pass_m3.film_gamma.size()) : 0u;
    const size_t o_fb3    = has_m3 ? take_f32(h.pass_m3.film_beta.size()) : 0u;
    const size_t o_eta3   = has_m3 ? take_f32(h.pass_m3.eta.size()) : 0u;

    std::vector<uint8_t> staging(off, 0u);
    auto put_f32 = [&](size_t dst_off, const float* src, size_t elems) {
        std::memcpy(staging.data() + dst_off, src, elems * sizeof(float));
    };
    auto put_u16 = [&](size_t dst_off, const uint16_t* src, size_t elems) {
        std::memcpy(staging.data() + dst_off, src, elems * sizeof(uint16_t));
    };
    if (use_bf16) {
        put_u16(o_er0_w, bf16_host.erase0_w.data(), bf16_host.erase0_w.size());
        put_u16(o_er2_w, bf16_host.erase2_w_t.data(), bf16_host.erase2_w_t.size());
        put_u16(o_rd_w,  bf16_host.reentry_down_w.data(), bf16_host.reentry_down_w.size());
        put_u16(o_ru_w,  bf16_host.reentry_up_w_t.data(), bf16_host.reentry_up_w_t.size());
        put_u16(o_dd_w,  bf16_host.delta_down_w.data(), bf16_host.delta_down_w.size());
        put_u16(o_du_w,  bf16_host.delta_up_w_t.data(), bf16_host.delta_up_w_t.size());
        put_f32(o_t0_w,  bf16_host.tok0_w_sum_f32.data(), bf16_host.tok0_w_sum_f32.size());
        put_u16(o_t2_w,  bf16_host.tok2_w_t.data(), bf16_host.tok2_w_t.size());
    } else {
        put_f32(o_er0_w, h.erase0_w.data(), h.erase0_w.size());
        put_f32(o_er2_w, h.erase2_w.data(), h.erase2_w.size());
        put_f32(o_rd_w,  h.reentry_down_w.data(), h.reentry_down_w.size());
        put_f32(o_ru_w,  h.reentry_up_w.data(), h.reentry_up_w.size());
        put_f32(o_dd_w,  h.delta_down_w.data(), h.delta_down_w.size());
        put_f32(o_du_w,  h.delta_up_w.data(), h.delta_up_w.size());
        put_f32(o_t0_w,  h.tok0_w.data(), h.tok0_w.size());
        put_f32(o_t2_w,  h.tok2_w.data(), h.tok2_w.size());
    }
    put_f32(o_er0_b, h.erase0_b_folded_m2.data(), h.erase0_b_folded_m2.size());
    put_f32(o_er2_b, h.erase2_b.data(), h.erase2_b.size());
    put_f32(o_rd_b,  h.reentry_down_b_folded_m2.data(), h.reentry_down_b_folded_m2.size());
    put_f32(o_t0_b,  h.tok0_b_folded_m2.data(), h.tok0_b_folded_m2.size());
    put_f32(o_t2_b,  h.tok2_b.data(), h.tok2_b.size());
    put_f32(o_fg,    h.film_gamma_m2.data(), h.film_gamma_m2.size());
    put_f32(o_fb,    h.film_beta_m2.data(), h.film_beta_m2.size());
    put_f32(o_cs,    h.cross_stream.data(), h.cross_stream.size());
    put_f32(o_eta,   h.eta_m2.data(), h.eta_m2.size());
    if (has_m3) {
        put_f32(o_er0_b3, h.pass_m3.erase0_b_folded.data(), h.pass_m3.erase0_b_folded.size());
        put_f32(o_rd_b3,  h.pass_m3.reentry_down_b_folded.data(), h.pass_m3.reentry_down_b_folded.size());
        put_f32(o_t0_b3,  h.pass_m3.tok0_b_folded.data(), h.pass_m3.tok0_b_folded.size());
        put_f32(o_fg3,    h.pass_m3.film_gamma.data(), h.pass_m3.film_gamma.size());
        put_f32(o_fb3,    h.pass_m3.film_beta.data(), h.pass_m3.film_beta.size());
        put_f32(o_eta3,   h.pass_m3.eta.data(), h.pass_m3.eta.size());
    }

    void* dev = nullptr;
    if (cudaMalloc(&dev, off) != cudaSuccess || dev == nullptr) {
        if (err) *err = "cudaMalloc failed for V4MicroBankDevice";
        return false;
    }
    if (cudaMemcpyAsync(dev, staging.data(), off, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaFree(dev);
        if (err) *err = "cudaMemcpy failed for V4MicroBankDevice";
        return false;
    }
    uint8_t* b = static_cast<uint8_t*>(dev);
    auto ptr = [&](size_t ofs) noexcept -> const float* { return reinterpret_cast<const float*>(b + ofs); };
    auto ptr16 = [&](size_t ofs) noexcept -> const uint16_t* { return reinterpret_cast<const uint16_t*>(b + ofs); };
    d.base           = dev;
    d.bytes          = off;
    d.bf16_mode      = use_bf16;
    if (use_bf16) {
        d.erase0_w_bf16       = ptr16(o_er0_w);
        d.erase2_w_bf16       = ptr16(o_er2_w);
        d.reentry_down_w_bf16 = ptr16(o_rd_w);
        d.reentry_up_w_bf16   = ptr16(o_ru_w);
        d.delta_down_w_bf16   = ptr16(o_dd_w);
        d.delta_up_w_bf16     = ptr16(o_du_w);
        d.tok0_w_sum_f32      = ptr(o_t0_w);
        d.tok2_w_bf16         = ptr16(o_t2_w);
    } else {
        d.erase0_w       = ptr(o_er0_w);
        d.erase2_w       = ptr(o_er2_w);
        d.reentry_down_w = ptr(o_rd_w);
        d.reentry_up_w   = ptr(o_ru_w);
        d.delta_down_w   = ptr(o_dd_w);
        d.delta_up_w     = ptr(o_du_w);
        d.tok0_w         = ptr(o_t0_w);
        d.tok2_w         = ptr(o_t2_w);
    }
    d.erase0_b       = ptr(o_er0_b);
    d.erase2_b       = ptr(o_er2_b);
    d.reentry_down_b = ptr(o_rd_b);
    d.tok0_b         = ptr(o_t0_b);
    d.tok2_b         = ptr(o_t2_b);
    d.film_gamma     = ptr(o_fg);
    d.film_beta      = ptr(o_fb);
    d.cross_stream   = ptr(o_cs);
    d.eta            = ptr(o_eta);
    if (has_m3) {
        d.erase0_b_m3       = ptr(o_er0_b3);
        d.reentry_down_b_m3 = ptr(o_rd_b3);
        d.tok0_b_m3         = ptr(o_t0_b3);
        d.film_gamma_m3     = ptr(o_fg3);
        d.film_beta_m3      = ptr(o_fb3);
        d.eta_m3            = ptr(o_eta3);
    }
    d.g_tanh         = h.g_tanh;
    d.abs_g_tanh     = h.abs_g_tanh;
    return true;
}

namespace dev_detail {

__device__ __forceinline__ float d_silu(float x) noexcept {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) noexcept {
    if (x >= 0.0f) return 1.0f / (1.0f + __expf(-x));
    const float z = __expf(x);
    return z / (1.0f + z);
}

// Exact match to nemochonk_kernels.cu sigmoid_neg_safe for fused wide_res_write_fp24.
__device__ __forceinline__ float d_sigmoid_neg(float x) noexcept {
    if (x >= 0.0f) {
        const float z = __expf(-x);
        return z / (1.0f + z);
    }
    return 1.0f / (1.0f + __expf(x));
}

__device__ __forceinline__ float d_warp_sum_f32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
#endif
    return v;
}

__device__ __forceinline__ float d_block_sum_f32(float v, float* s_red) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
#endif
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float sum = 0.0f;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (warp == 0) {
        sum = (lane < nwarps) ? s_red[lane] : 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
#else
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
#endif
        if (lane == 0) s_red[0] = sum;
    }
    __syncthreads();
    const float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float d_block_max_f32(float v, float* s_red) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, 32));
#else
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
#endif
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float mx = -INFINITY;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (warp == 0) {
        mx = (lane < nwarps) ? s_red[lane] : -INFINITY;
#if defined(__HIP_PLATFORM_AMD__)
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down(mx, off, 32));
#else
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
#endif
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    const float res = s_red[0];
    __syncthreads();
    return res;
}

// W59B: FP24 round-trip in registers. Bit-identical to re-reading the plane bytes this thread just
// stored, so the fused read epilogue sees exactly what a separate wr_read launch would load.
__device__ __forceinline__ float d_round24(float x) noexcept {
    uint16_t h;
    uint8_t l;
    pack24(x, h, l);
    return unpack24(h, l);
}

// Cross-warp sum in the exact order of wide_res_read_rmsnorm_fp24_kernel: lane 0 of warp 0 adds the
// 8 warp partials sequentially (256-thread CTA). The shuffle-tree flavour is d_block_sum_f32, which
// matches wide_res_dual_read_rmsnorm_f4_fp24_kernel.
__device__ __forceinline__ float d_block_sum_seq8_f32(float v, float* s_red) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
#endif
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = tot;
    }
    __syncthreads();
    const float res = s_red[0];
    __syncthreads();
    return res;
}

// rsqrt(mean square + eps) of one residual stream mix, in either cross-warp reduction flavour.
__device__ __forceinline__ float d_read_inv_rms(float sq, float* s_red, float norm_eps, bool seq_reduce) noexcept {
    const float tot = seq_reduce ? d_block_sum_seq8_f32(sq, s_red) : d_block_sum_f32(sq, s_red);
    return rsqrtf(tot / float(kDim) + norm_eps);
}

// W59B: trailing wr_read / wr_dual_read epilogue shared by the K1 and K2 Stage-2 kernels.
// `load(s, d)` must return the residual value as stored by this CTA (FP24 planes after the pack, FP32
// residual after the store) so the result matches a separate wide_res_read_rmsnorm launch bit-for-bit:
//   mix[d] = fmaf(r[0], v0, fmaf(r[1], v1, fmaf(r[2], v2, 0)))      (same per-thread partials: d = tid + k*256)
//   out[d] = mix[d] * rsqrtf(sum(mix^2) / kDim + norm_eps) * (norm_w ? norm_w[d] : 1)
// sq1/sq2 are the per-thread partial sums of mix1^2 / mix2^2 accumulated by the caller's store loop.
template<class Load>
__device__ __forceinline__ void d_fused_read_epilogue(
    Load load, int tid, int m, float sq1, float sq2, float* s_red,
    const float* r1, const float* r2,
    const float* norm_w1, float* out1,
    const float* norm_w2, float* out2,
    float norm_eps, bool seq_reduce) noexcept
{
    const int nthreads = static_cast<int>(blockDim.x);
    const float inv1 = d_read_inv_rms(sq1, s_red, norm_eps, seq_reduce);
    const float inv2 = (out2 != nullptr) ? d_read_inv_rms(sq2, s_red, norm_eps, seq_reduce) : 0.0f;
    for (int d = tid; d < kDim; d += nthreads) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            const float v = load(s, d);
            mix1 = fmaf(r1[s], v, mix1);
            if (out2 != nullptr) mix2 = fmaf(r2[s], v, mix2);
        }
        out1[static_cast<size_t>(m) * kDim + d] = mix1 * inv1 * (norm_w1 != nullptr ? norm_w1[d] : 1.0f);
        if (out2 != nullptr) {
            out2[static_cast<size_t>(m) * kDim + d] = mix2 * inv2 * (norm_w2 != nullptr ? norm_w2[d] : 1.0f);
        }
    }
}

static __global__ __launch_bounds__(256) void v4_snapshot_fp24_kernel(
    const uint16_t* __restrict__ hi,
    const uint8_t* __restrict__ lo,
    float* __restrict__ P_out,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        P_out[i] = unpack24(hi[i], lo[i]);
    }
}

static __global__ __launch_bounds__(256) void v4_snapshot_fp24_f4_kernel(
    const uint16_t* __restrict__ hi,
    const uint8_t* __restrict__ lo,
    float* __restrict__ P_out,
    size_t n4)
{
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 < n4) {
        const ushort4 h4 = reinterpret_cast<const ushort4*>(hi)[i4];
        const uchar4 l4 = reinterpret_cast<const uchar4*>(lo)[i4];
        reinterpret_cast<float4*>(P_out)[i4] = make_float4(
            unpack24(h4.x, l4.x),
            unpack24(h4.y, l4.y),
            unpack24(h4.z, l4.z),
            unpack24(h4.w, l4.w));
    }
}

// K1 Stage 1: computes per-token hidden activations er_h[16] and rd_h[8] into d_h[M, 24].
// W59B: Residual == FP24Planes reads the split planes exactly once. The unpacked row is staged in
// 36 KiB static LDS for both the RMS pass and the accumulate pass, and published as the FP32 snapshot
// P_out (fusing the former v4_snapshot_fp24 launch; values are identical to unpack24(hi, lo)).
template<class Residual>
static __global__ __launch_bounds__(256) void v4_micro_reentry_s1_kernel(
    Residual s_cur,
    const float* __restrict__ erase0_w,
    const float* __restrict__ erase0_b,
    const float* __restrict__ reentry_down_w,
    const float* __restrict__ reentry_down_b,
    int pair_slot,
    float* __restrict__ d_h,
    float* __restrict__ P_out = nullptr)
{
    constexpr bool kIsFp24 = std::is_same_v<Residual, FP24Planes>;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const auto sc = s_cur + static_cast<size_t>(m) * kFlatDim;
    float* h_out = d_h + static_cast<size_t>(m) * (kMicroHid + kMicroRank);

    __shared__ float s_red[8];
    __shared__ float s_inv[kNumStreams];
    __shared__ float z24[kIsFp24 ? kFlatDim : 1];

    const size_t row_off = static_cast<size_t>(m) * kFlatDim;
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float v = sc[idx];
            if constexpr (kIsFp24) z24[idx] = v;
            if (P_out != nullptr) P_out[row_off + idx] = v;
            sq += v * v;
        }
        const float tot = d_block_sum_f32(sq, s_red);
        if (tid == 0) s_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
    }
    __syncthreads();

    auto ld = [&](int idx) -> float {
        if constexpr (kIsFp24) return z24[idx];
        else return sc[idx];
    };

    float er_acc[kMicroHid];
    float rd_acc[kMicroRank];
    for (int r = 0; r < kMicroHid; ++r) er_acc[r] = 0.0f;
    for (int r = 0; r < kMicroRank; ++r) rd_acc[r] = 0.0f;

    for (int s = 0; s < kNumStreams; ++s) {
        const float inv = s_inv[s];
        const int base = s * kDim;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const float xn = ld(base + d) * inv;
            const int c = base + d;
            for (int r = 0; r < kMicroHid; ++r) {
                er_acc[r] += erase0_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
            for (int r = 0; r < kMicroRank; ++r) {
                rd_acc[r] += reentry_down_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
        }
    }

    const float* eb = erase0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rb = reentry_down_b + static_cast<size_t>(pair_slot) * kMicroRank;
    for (int r = 0; r < kMicroHid; ++r) {
        const float sum = d_block_sum_f32(er_acc[r], s_red);
        if (tid == 0) h_out[r] = d_silu(sum + eb[r]);
    }
    for (int r = 0; r < kMicroRank; ++r) {
        const float sum = d_block_sum_f32(rd_acc[r], s_red);
        if (tid == 0) h_out[kMicroHid + r] = d_silu(sum + rb[r]);
    }
}

// Per-element K1 Stage 2 value: (1 - beta_e) * s_base + wr * c_scale (shared by both loop arrangements).
__device__ __forceinline__ float d_reentry_value(
    const float* __restrict__ sc,
    const float* __restrict__ xa,
    const float* __restrict__ reentry_up_w,
    const float* __restrict__ erase2_w,
    const float* __restrict__ erase2_b,
    const float* s_er,
    const float* s_rd,
    int idx,
    float abs_g_tanh,
    float c_scale) noexcept
{
    const float sb = (1.0f - kBetaAnchor) * sc[idx] + kBetaAnchor * xa[idx];
    float wr = 0.0f;
    const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
    for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
    float ea = erase2_b[idx];
    const float* e2_row = erase2_w + static_cast<size_t>(idx) * kMicroHid;
    for (int r = 0; r < kMicroHid; ++r) ea += e2_row[r] * s_er[r];
    const float beta_e = d_sigmoid(ea) * abs_g_tanh;
    return (1.0f - beta_e) * sb + wr * c_scale;
}
// Per-element K1 Stage 2 value (same-anchor fast path: s_cur == x_anchor, so sb == p[idx]).
__device__ __forceinline__ float d_reentry_value(
    const float* __restrict__ p,
    const float* __restrict__ reentry_up_w,
    const float* __restrict__ erase2_w,
    const float* __restrict__ erase2_b,
    const float* s_er,
    const float* s_rd,
    int idx,
    float abs_g_tanh,
    float c_scale) noexcept
{
    const float sb = p[idx];
    float wr = 0.0f;
    const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
    for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
    float ea = erase2_b[idx];
    const float* e2_row = erase2_w + static_cast<size_t>(idx) * kMicroHid;
    for (int r = 0; r < kMicroHid; ++r) ea += e2_row[r] * s_er[r];
    const float beta_e = d_sigmoid(ea) * abs_g_tanh;
    return (1.0f - beta_e) * sb + wr * c_scale;
}
// K1 Stage 2: computes wr, per-stream clip_rld(wr, s_base), erase gate, and writes s_in_out.
// Passing x_anchor == nullptr (or x_anchor == s_cur) activates the single-pointer fast path where
// sb = s_cur[idx] directly (eliminates duplicate P_in, P_in loads and redundant 0.75*p+0.25*p).
// W59B/W67A: optional trailing wr_read epilogue (read_logit + d_mixed_out). The store loop is arranged
// d-outer / stream-inner so the three stored values of column d are mixed in registers with the exact
// arithmetic of wide_res_read_rmsnorm_fp24_kernel (no extra launch, -1 launch per pair).
// kFusedRead=false is the original kernel (identical codegen to the pre-W59B version).
template<class Residual, bool kFusedRead = false>
static __global__ __launch_bounds__(256) void v4_micro_reentry_s2_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ x_anchor,
    const float* __restrict__ d_h,
    const float* __restrict__ reentry_up_w,
    const float* __restrict__ erase2_w,
    const float* __restrict__ erase2_b,
    float g_tanh,
    float abs_g_tanh,
    Residual s_in_out,
    const float* __restrict__ read_logit = nullptr,
    const float* __restrict__ norm_w = nullptr,
    float* __restrict__ d_mixed_out = nullptr,
    float norm_eps = 1e-6f)
{
    constexpr bool kIsFp24 = std::is_same_v<Residual, FP24Planes>;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const bool same_anchor = (x_anchor == nullptr) || (x_anchor == s_cur);
    const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
    const float* xa = same_anchor ? nullptr : (x_anchor + static_cast<size_t>(m) * kFlatDim);
    const auto out = s_in_out + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_er[kMicroHid];
    __shared__ float s_rd[kMicroRank];
    __shared__ float s_red[8];
    __shared__ float s_r[kNumStreams];
    const float* h_in = d_h + static_cast<size_t>(m) * (kMicroHid + kMicroRank);
    if (tid < kMicroHid) s_er[tid] = h_in[tid];
    if (tid < kMicroRank) s_rd[tid] = h_in[kMicroHid + tid];
    if constexpr (kFusedRead) {
        if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit[tid]);
    }
    __syncthreads();

    float cscale[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float b_sq = 0.0f;
        float w_sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            const int idx = base + d;
            const float sb = same_anchor ? sc[idx] : ((1.0f - kBetaAnchor) * sc[idx] + kBetaAnchor * xa[idx]);
            float wr = 0.0f;
            const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
            b_sq += sb * sb;
            w_sq += wr * wr;
        }
        const float b_norm = fmaxf(sqrtf(d_block_sum_f32(b_sq, s_red)), kRmsEps);
        const float w_norm = fmaxf(sqrtf(d_block_sum_f32(w_sq, s_red)), kRmsEps);
        cscale[s] = fminf(1.0f, (kRldMax * b_norm) / w_norm) * g_tanh;
    }

    if constexpr (kFusedRead) {
        // d-outer / stream-inner so the three stored column values are mixed in registers.
        float r1[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            float v3[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const float value = same_anchor
                    ? d_reentry_value(sc, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                      idx, abs_g_tanh, cscale[s])
                    : d_reentry_value(sc, xa, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                      idx, abs_g_tanh, cscale[s]);
                if constexpr (kIsFp24) {
                    uint16_t h;
                    uint8_t l;
                    pack24(value, h, l);
                    out.hi[idx] = h;
                    out.lo[idx] = l;
                    v3[s] = unpack24(h, l);
                } else {
                    out[idx] = value;
                    v3[s] = value;
                }
            }
            float mix = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
            sq = fmaf(mix, mix, sq);
        }
        __syncthreads();
        d_fused_read_epilogue(
            [&](int s, int d) -> float { return out[static_cast<size_t>(s) * kDim + d]; },
            tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
            norm_eps, /*seq_reduce=*/true);
    } else {
        // Original stream-outer store loop (unchanged codegen when !same_anchor).
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += nthreads) {
                const int idx = base + d;
                const float value = same_anchor
                    ? d_reentry_value(sc, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                      idx, abs_g_tanh, cscale[s])
                    : d_reentry_value(sc, xa, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                      idx, abs_g_tanh, cscale[s]);
                if constexpr (kIsFp24) out.store(idx, value);
                else out[idx] = value;
            }
        }
    }
}

// K2 Stage 1: computes per-token hidden activations d_h[8] and t_h[16] into d_h_buf[M, 24].
template<class Residual>
static __global__ __launch_bounds__(256) void v4_micro_combine_s1_kernel(
    const float* __restrict__ s_prev,
    Residual s_cand,
    const float* __restrict__ x_anchor,
    const float* __restrict__ delta_down_w,
    const float* __restrict__ tok0_w,
    const float* __restrict__ tok0_b,
    int pair_slot,
    float* __restrict__ d_h_buf,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
    const auto sc = s_cand + static_cast<size_t>(m) * kFlatDim;
    const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
    float* h_out = d_h_buf + static_cast<size_t>(m) * (kMicroRank + kMicroHid);

    __shared__ float s_red[8];
    __shared__ float s_inv_d[kNumStreams];
    __shared__ float s_inv_p[kNumStreams];
    __shared__ float s_inv_a[kNumStreams];

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sd = 0.0f, spq = 0.0f, sa = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float dv = sc[idx] - sp[idx];
            const float pv = sp[idx];
            const float av = xa[idx];
            sd += dv * dv;
            spq += pv * pv;
            sa += av * av;
        }
        const float td = d_block_sum_f32(sd, s_red);
        const float tp = d_block_sum_f32(spq, s_red);
        const float ta = d_block_sum_f32(sa, s_red);
        if (tid == 0) {
            s_inv_d[s] = rsqrtf(td / float(kDim) + kRmsEps);
            s_inv_p[s] = rsqrtf(tp / float(kDim) + kRmsEps);
            s_inv_a[s] = rsqrtf(ta / float(kDim) + kRmsEps);
        }
    }
    __syncthreads();

    float d_acc[kMicroRank];
    float t_acc[kMicroHid];
    for (int r = 0; r < kMicroRank; ++r) d_acc[r] = 0.0f;
    for (int r = 0; r < kMicroHid; ++r) t_acc[r] = 0.0f;

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        const float id = s_inv_d[s];
        const float ip = s_inv_p[s];
        const float ia = s_inv_a[s];
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float dn = (sc[idx] - sp[idx]) * id;
            const float pn = sp[idx] * ip;
            const float an = xa[idx] * ia;
            for (int r = 0; r < kMicroRank; ++r) {
                d_acc[r] += delta_down_w[static_cast<size_t>(r) * kFlatDim + idx] * dn;
            }
            for (int r = 0; r < kMicroHid; ++r) {
                const float* row = tok0_w + static_cast<size_t>(r) * (2 * kFlatDim);
                t_acc[r] += row[idx] * pn + row[kFlatDim + idx] * an;
            }
        }
    }

    const float* tb = tok0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    for (int r = 0; r < kMicroRank; ++r) {
        const float sum = d_block_sum_f32(d_acc[r], s_red);
        if (tid == 0) h_out[r] = d_silu(sum);
    }
    for (int r = 0; r < kMicroHid; ++r) {
        const float sum = d_block_sum_f32(t_acc[r], s_red);
        if (tid == 0) h_out[kMicroRank + r] = d_silu(sum + tb[r]);
    }
}

// Per-element K2 Stage 2 commit value: s_prev + c_scale * sigmoid(tok2) * z (shared by both loop arrangements).
__device__ __forceinline__ float d_combine_value(
    const float* __restrict__ sp,
    const float* z,
    const float* __restrict__ tok2_w,
    const float* __restrict__ tok2_b,
    const float* s_th,
    int idx,
    float c_scale) noexcept
{
    const float zv = z[idx];
    float ta = tok2_b[idx];
    const float* t2_row = tok2_w + static_cast<size_t>(idx) * kMicroHid;
    for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * s_th[r];
    const float g_tok = d_sigmoid(ta);
    return sp[idx] + c_scale * g_tok * zv;
}

// K2 Stage 2: builds Z[3, 3072] into out (safe even when out == s_cand!), clips per stream, and commits.
// W59B: kFusedRead/kFusedDual select the compile-time trailing wr_read / wr_dual_read epilogue
// (all pointers still runtime-nullable inside the fused specializations). Both false = original kernel.
template<class Residual, bool kFusedRead = false, bool kFusedDual = false>
static __global__ __launch_bounds__(256) void v4_micro_combine_s2_kernel(
    const float* __restrict__ s_prev,
    Residual s_cand,
    const float* __restrict__ x_anchor,
    const float* __restrict__ d_h_buf,
    const float* __restrict__ cross_stream,
    const float* __restrict__ film_gamma,
    const float* __restrict__ film_beta,
    const float* __restrict__ delta_up_w,
    const float* __restrict__ tok2_w,
    const float* __restrict__ tok2_b,
    const float* __restrict__ eta,
    float g_tanh,
    int pair_slot,
    float* s_out,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    // W59B optional trailing wr_dual_read epilogue (all nullptr = original behaviour, byte-identical).
    const float* __restrict__ read_logit1 = nullptr,
    const float* __restrict__ norm_w1 = nullptr,
    float* __restrict__ out1 = nullptr,
    const float* __restrict__ read_logit2 = nullptr,
    const float* __restrict__ norm_w2 = nullptr,
    float* __restrict__ out2 = nullptr,
    float norm_eps = 1e-6f,
    bool seq_reduce = false,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    constexpr bool kIsFp24 = std::is_same_v<Residual, FP24Planes>;
    constexpr bool fused_read = kFusedRead;
    constexpr bool fused_dual = kFusedRead && kFusedDual;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !fused_read) return;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
    const auto sc = s_cand + static_cast<size_t>(m) * kFlatDim;
    const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
    // Preserve unrounded FP32 z through RLD clipping on the FP24 specialization (36 KiB static LDS).
    __shared__ float z24[kIsFp24 ? kFlatDim : 1];
    float* out;
    if constexpr (kIsFp24) out = z24;
    else out = s_out + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_dh[kMicroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_part[kMicroRank + kMicroHid][8];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_p_inv[kNumStreams];
    __shared__ float s_p_norm[kNumStreams];
    __shared__ float s_z_norm[kNumStreams];
    __shared__ float s_r[2 * kNumStreams];
    __shared__ int s_do_skip;

    const float* h_in = d_h_buf + static_cast<size_t>(m) * (kMicroRank + kMicroHid);
    if (!es) {
        if (tid < kMicroRank) s_dh[tid] = h_in[tid];
        if (tid < kMicroHid) s_th[tid] = h_in[kMicroRank + tid];
        if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
    }
    if (fused_read) {
        if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
        if (fused_dual && tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
    }
    __syncthreads();
    [[maybe_unused]] float r1[kNumStreams];
    [[maybe_unused]] float r2[kNumStreams];
    if constexpr (kFusedRead) {
        for (int s = 0; s < kNumStreams; ++s) {
            r1[s] = s_r[s];
            r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
        }
    }
    if (es) {
        if constexpr (kFusedRead) {
            auto sc_read = [&](int s, int d) -> float {
                return sc[static_cast<size_t>(s) * kDim + d];
            };
            float sq1 = 0.0f;
            float sq2 = 0.0f;
            for (int d = tid; d < kDim; d += nthreads) {
                float m1 = 0.0f;
                float m2 = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    const float v = sc[static_cast<size_t>(s) * kDim + d];
                    m1 = fmaf(r1[s], v, m1);
                    if constexpr (kFusedDual) m2 = fmaf(r2[s], v, m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            d_fused_read_epilogue(sc_read, tid, m, sq1, sq2, s_red, r1, r2,
                                  norm_w1, out1, kFusedDual ? norm_w2 : nullptr, kFusedDual ? out2 : nullptr,
                                  norm_eps, seq_reduce);
        }
        return;
    }
    // W67A: for FP24 planes, epilogue reads the rounded value cached directly in z24 LDS (no HBM re-read).
    [[maybe_unused]] auto stored = [&](int s, int d) -> float {
        const int idx = s * kDim + d;
        if constexpr (kIsFp24) return z24[idx];
        else return s_out[static_cast<size_t>(m) * kFlatDim + idx];
    };

    if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
        float local_max_g = 0.0f;
        float local_bad = 0.0f;
        for (int idx = tid; idx < kFlatDim; idx += static_cast<int>(blockDim.x)) {
            float ta = tok2_b[idx];
            const float* t2_row = tok2_w + static_cast<size_t>(idx) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * s_th[r];
            const float g_tok = d_sigmoid(ta);
            if (!isfinite(ta) || !isfinite(g_tok)) {
                local_bad = 1.0f;
            } else {
                local_max_g = fmaxf(local_max_g, g_tok);
            }
        }
        const float tot_bad = d_block_sum_f32(local_bad, s_red);
        const float block_max_g = d_block_max_f32(local_max_g, s_red);
        if (tid == 0) {
            const bool do_skip = (tot_bad == 0.0f) && skip_at(block_max_g, micro_skip_tau);
            s_do_skip = do_skip ? 1 : 0;
            if (d_skip_flags != nullptr) d_skip_flags[m] = do_skip ? 1u : 0u;
        }
        __syncthreads();
        if (s_do_skip != 0) {
            if constexpr (kFusedRead) {
                float sq1 = 0.0f;
                float sq2 = 0.0f;
                for (int d = tid; d < kDim; d += nthreads) {
                    float v3[kNumStreams];
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        const float pv = sp[idx];
                        if constexpr (kIsFp24) {
                            uint16_t h;
                            uint8_t l;
                            pack24(pv, h, l);
                            sc.hi[idx] = h;
                            sc.lo[idx] = l;
                            const float rv = unpack24(h, l);
                            z24[idx] = rv;
                            v3[s] = rv;
                        } else {
                            out[idx] = pv;
                            v3[s] = pv;
                        }
                    }
                    float m1 = 0.0f;
                    float m2 = 0.0f;
                    for (int s = 0; s < kNumStreams; ++s) {
                        m1 = fmaf(r1[s], v3[s], m1);
                        if constexpr (kFusedDual) m2 = fmaf(r2[s], v3[s], m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    sq2 = fmaf(m2, m2, sq2);
                }
                __syncthreads();
                d_fused_read_epilogue(stored, tid, m, sq1, sq2, s_red, r1, r2,
                                      norm_w1, out1, kFusedDual ? norm_w2 : nullptr, kFusedDual ? out2 : nullptr,
                                      norm_eps, seq_reduce);
            } else {
                for (int idx = tid; idx < kFlatDim; idx += nthreads) {
                    if constexpr (kIsFp24) sc.store(idx, sp[idx]);
                    else out[idx] = sp[idx];
                }
            }
            return;
        }
    } else if (d_skip_flags != nullptr && tid == 0) {
        d_skip_flags[m] = 0u;
    }

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float psq = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const float pv = sp[base + d];
            psq += pv * pv;
        }
        const float tot = d_block_sum_f32(psq, s_red);
        if (tid == 0) {
            s_p_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
            s_p_norm[s] = fmaxf(sqrtf(tot), kRmsEps);
        }
    }
    __syncthreads();

    const float* gm = film_gamma + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = film_beta + static_cast<size_t>(pair_slot) * kDim;
    float zsq[kNumStreams] = {0.0f, 0.0f, 0.0f};

    // Pass 1: read all 3 streams of (s_cand - s_prev) at column d before overwriting out[s, d]
    // so aliasing s_out == s_cand is completely race-free.
    for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
        const float d0 = sc[d] - sp[d];
        const float d1 = sc[kDim + d] - sp[kDim + d];
        const float d2 = sc[2 * kDim + d] - sp[2 * kDim + d];
        const float dr[3] = {d0, d1, d2};
        const float gmd = 1.0f + gm[d];
        const float btd = bt[d];
        for (int s = 0; s < kNumStreams; ++s) {
            const int idx = s * kDim + d;
            const float h = dr[s] +
                s_cs[s * 3 + 0] * dr[0] +
                s_cs[s * 3 + 1] * dr[1] +
                s_cs[s * 3 + 2] * dr[2];
            float du = 0.0f;
            const float* du_row = delta_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * s_dh[r];
            const float pv = sp[idx];
            const float zv = h * gmd + btd * (pv * s_p_inv[s]) + du + kBetaAnchor * (xa[idx] - pv);
            out[idx] = zv;
            zsq[s] += zv * zv;
        }
    }
    for (int s = 0; s < kNumStreams; ++s) {
        const float ztot = d_block_sum_f32(zsq[s], s_red);
        if (tid == 0) s_z_norm[s] = fmaxf(sqrtf(ztot), kRmsEps);
    }
    __syncthreads();

    const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
    float cscale[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        cscale[s] = fminf(1.0f, (kRldMax * s_p_norm[s]) / s_z_norm[s]) * step_scale;
    }

    if constexpr (kFusedRead) {
        // Pass 2, d-outer / stream-inner: commit the clipped z per stream, then mix the three stored
        // column values in registers (exact wide_res_dual_read_rmsnorm_f4_fp24_kernel arithmetic).
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        for (int d = tid; d < kDim; d += nthreads) {
            float v3[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const float value = d_combine_value(sp, out, tok2_w, tok2_b, s_th, idx, cscale[s]);
                if constexpr (kIsFp24) {
                    uint16_t h;
                    uint8_t l;
                    pack24(value, h, l);
                    sc.hi[idx] = h;
                    sc.lo[idx] = l;
                    const float rv = unpack24(h, l);
                    z24[idx] = rv;
                    v3[s] = rv;
                } else {
                    out[idx] = value;
                    v3[s] = value;
                }
            }
            float m1 = 0.0f;
            float m2 = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                m1 = fmaf(r1[s], v3[s], m1);
                if constexpr (kFusedDual) m2 = fmaf(r2[s], v3[s], m2);
            }
            sq1 = fmaf(m1, m1, sq1);
            sq2 = fmaf(m2, m2, sq2);
        }
        __syncthreads();
        d_fused_read_epilogue(stored, tid, m, sq1, sq2, s_red, r1, r2,
                              norm_w1, out1, kFusedDual ? norm_w2 : nullptr, kFusedDual ? out2 : nullptr,
                              norm_eps, seq_reduce);
    } else {
        // Original stream-outer store loop (unchanged codegen).
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            for (int d = tid; d < kDim; d += nthreads) {
                const int idx = base + d;
                const float value = d_combine_value(sp, out, tok2_w, tok2_b, s_th, idx, cscale[s]);
                if constexpr (kIsFp24) sc.store(idx, value);
                else out[idx] = value;
            }
        }
    }
}

// Wave-62 single-CTA fused FP24 reentry (eliminates s1->s2 global tmp_buf roundtrip, -8 launches/step).
// Optionally folds pending m=1 DSA_{b+1} FFN wide_res_write_fp24 (Target 1.2, -6..-8 launches/step)
// directly in registers before K1(P), and honors d_early_stop[0] != 0:
//   - kHasPendingWr=true: flushes P = wr_write(streams, upd1, upd2, ...) to qout and skips K1/P_out/d_mixed_out.
//   - kHasPendingWr=false: returns immediately (0 reads, 0 writes).
template<bool kFusedRead = false, bool kHasPendingWr = false>
static __global__ __launch_bounds__(256) void v4_micro_reentry_single_fp24_fused_kernel(
    FP24Planes s_in,
    float* __restrict__ P_out,
    FP24Planes s_out,
    const float* __restrict__ erase0_w,
    const float* __restrict__ erase0_b,
    const float* __restrict__ reentry_down_w,
    const float* __restrict__ reentry_down_b,
    const float* __restrict__ reentry_up_w,
    const float* __restrict__ erase2_w,
    const float* __restrict__ erase2_b,
    float g_tanh,
    float abs_g_tanh,
    int pair_slot,
    const float* __restrict__ read_logit = nullptr,
    const float* __restrict__ norm_w = nullptr,
    float* __restrict__ d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* __restrict__ pending_upd1 = nullptr,
    const float* __restrict__ pending_upd2 = nullptr,
    const float* __restrict__ pending_wl = nullptr,
    const float* __restrict__ pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !kHasPendingWr) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const FP24Planes qin = s_in + static_cast<size_t>(m) * kFlatDim;
    const FP24Planes qout = s_out + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_r[kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_inv[kNumStreams];
    __shared__ float s_er[kMicroHid];
    __shared__ float s_rd[kMicroRank];
    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float z24[kFlatDim];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
    }
    if constexpr (kFusedRead) {
        if (!es && tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit[tid]);
    }
    if constexpr (kHasPendingWr || kFusedRead) {
        __syncthreads();
    }

    if (es) {
        // kHasPendingWr is guaranteed true here (early-returned above otherwise).
        if constexpr (kHasPendingWr) {
            for (int d = tid; d < kDim; d += nthreads) {
                const size_t u_off = static_cast<size_t>(m) * kDim + d;
                float u = pending_upd1[u_off];
                if (pending_upd2 != nullptr) u += pending_upd2[u_off];
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    qout.store(idx, fmaf(qin[idx], s_wr_ret[s], u * s_wr_w[s]));
                }
            }
        }
        return;
    }

    // Load residual row once (optionally folding pending m=1 wr_write rounded to FP24 for 0-ULP parity).
    if constexpr (kHasPendingWr) {
        for (int d = tid; d < kDim; d += nthreads) {
            const size_t u_off = static_cast<size_t>(m) * kDim + d;
            float u = pending_upd1[u_off];
            if (pending_upd2 != nullptr) u += pending_upd2[u_off];
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const float val = d_round24(fmaf(qin[idx], s_wr_ret[s], u * s_wr_w[s]));
                z24[idx] = val;
                if (P_out != nullptr) P_out[static_cast<size_t>(m) * kFlatDim + idx] = val;
            }
        }
    } else {
        for (int idx = tid; idx < kFlatDim; idx += nthreads) {
            const float val = qin[idx];
            z24[idx] = val;
            if (P_out != nullptr) P_out[static_cast<size_t>(m) * kFlatDim + idx] = val;
        }
    }
    __syncthreads();

    // ---- Stage 1 (in-CTA, zero global tmp_buf) ----
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            const float v = z24[base + d];
            sq += v * v;
        }
        const float tot = d_block_sum_f32(sq, s_red);
        if (tid == 0) s_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
    }
    __syncthreads();

    float er_acc[kMicroHid];
    float rd_acc[kMicroRank];
    for (int r = 0; r < kMicroHid; ++r) er_acc[r] = 0.0f;
    for (int r = 0; r < kMicroRank; ++r) rd_acc[r] = 0.0f;

    for (int s = 0; s < kNumStreams; ++s) {
        const float inv = s_inv[s];
        const int base = s * kDim;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            const int c = base + d;
            const float xn = z24[c] * inv;
            for (int r = 0; r < kMicroHid; ++r) {
                er_acc[r] += erase0_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
            for (int r = 0; r < kMicroRank; ++r) {
                rd_acc[r] += reentry_down_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
        }
    }

    const float* eb = erase0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rb = reentry_down_b + static_cast<size_t>(pair_slot) * kMicroRank;
    static_assert(kMicroHid + kMicroRank == 24, "s_part layout assumes 16 hidden + 8 rank");
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    #pragma unroll
    for (int r = 0; r < kMicroHid; ++r) {
        const float wsum = d_warp_sum_f32(er_acc[r]);
        if (lane == 0) s_part[r][warp] = wsum;
    }
    #pragma unroll
    for (int r = 0; r < kMicroRank; ++r) {
        const float wsum = d_warp_sum_f32(rd_acc[r]);
        if (lane == 0) s_part[kMicroHid + r][warp] = wsum;
    }
    __syncthreads();
    if (tid < kMicroHid + kMicroRank) {
        // Exact deterministic pairwise order matching d_block_sum_f32's __shfl_down tree over warps 0..7.
        const float p0 = (0 < nwarps) ? (s_part[tid][0] + 0.0f) : 0.0f;
        const float p1 = (1 < nwarps) ? (s_part[tid][1] + 0.0f) : 0.0f;
        const float p2 = (2 < nwarps) ? (s_part[tid][2] + 0.0f) : 0.0f;
        const float p3 = (3 < nwarps) ? (s_part[tid][3] + 0.0f) : 0.0f;
        const float p4 = (4 < nwarps) ? (s_part[tid][4] + 0.0f) : 0.0f;
        const float p5 = (5 < nwarps) ? (s_part[tid][5] + 0.0f) : 0.0f;
        const float p6 = (6 < nwarps) ? (s_part[tid][6] + 0.0f) : 0.0f;
        const float p7 = (7 < nwarps) ? (s_part[tid][7] + 0.0f) : 0.0f;
        const float sum = ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7));
        if (tid < kMicroHid) {
            s_er[tid] = d_silu(sum + eb[tid]);
        } else {
            const int rr = tid - kMicroHid;
            s_rd[rr] = d_silu(sum + rb[rr]);
        }
    }
    __syncthreads();

    // ---- Stage 2 (reads P directly from z24, zero global roundtrip) ----
    float cscale[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float b_sq = 0.0f;
        float w_sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            const int idx = base + d;
            const float sb = z24[idx];
            float wr = 0.0f;
            const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
            b_sq += sb * sb;
            w_sq += wr * wr;
        }
        const float b_norm = fmaxf(sqrtf(d_block_sum_f32(b_sq, s_red)), kRmsEps);
        const float w_norm = fmaxf(sqrtf(d_block_sum_f32(w_sq, s_red)), kRmsEps);
        cscale[s] = fminf(1.0f, (kRldMax * b_norm) / w_norm) * g_tanh;
    }

    if constexpr (kFusedRead) {
        float r1[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            float v3[kNumStreams];
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const float value = d_reentry_value(z24, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                                    idx, abs_g_tanh, cscale[s]);
                uint16_t h;
                uint8_t l;
                pack24(value, h, l);
                qout.hi[idx] = h;
                qout.lo[idx] = l;
                const float rv = unpack24(h, l);
                z24[idx] = rv;
                v3[s] = rv;
            }
            float mix = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
            sq = fmaf(mix, mix, sq);
        }
        __syncthreads();
        d_fused_read_epilogue(
            [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
            tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
            norm_eps, /*seq_reduce=*/true);
    } else {
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += nthreads) {
                const int idx = base + d;
                const float value = d_reentry_value(z24, reentry_up_w, erase2_w, erase2_b, s_er, s_rd,
                                                    idx, abs_g_tanh, cscale[s]);
                qout.store(idx, value);
            }
        }
    }
}

// Wave-62 single-CTA fused FP24 combine + dual-read (eliminates s1->s2 global tmp_buf roundtrip, -8 launches/step).
// Optionally folds pending m=2 DSA_{b+1} FFN wide_res_write_fp24 (Target 1.1, -8 launches/step) in registers
// without allocating a second 36 KiB LDS buffer (total LDS remains 36.2 KiB).
// When d_early_stop[0] != 0: skips pending m=2 write and K2 update (leaving q == X_1 untouched) AND still
// executes trailing wr_read / wr_dual_read on X_1 so Block b+2 receives valid d_mixed_ / d_sc_in_.
template<bool kFusedRead = false, bool kFusedDual = false, bool kHasPendingWr = false>
static __global__ __launch_bounds__(256) void v4_micro_combine_single_fp24_fused_dual_read_kernel(
    const float* __restrict__ s_prev,
    FP24Planes s_cand,
    const float* __restrict__ cross_stream,
    const float* __restrict__ film_gamma,
    const float* __restrict__ film_beta,
    const float* __restrict__ delta_down_w,
    const float* __restrict__ delta_up_w,
    const float* __restrict__ tok0_w,
    const float* __restrict__ tok0_b,
    const float* __restrict__ tok2_w,
    const float* __restrict__ tok2_b,
    const float* __restrict__ eta,
    float g_tanh,
    int pair_slot,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const float* __restrict__ read_logit1 = nullptr,
    const float* __restrict__ norm_w1 = nullptr,
    float* __restrict__ out1 = nullptr,
    const float* __restrict__ read_logit2 = nullptr,
    const float* __restrict__ norm_w2 = nullptr,
    float* __restrict__ out2 = nullptr,
    float norm_eps = kRmsEps,
    bool seq_reduce = true,
    const float* __restrict__ pending_upd1 = nullptr,
    const float* __restrict__ pending_upd2 = nullptr,
    const float* __restrict__ pending_wl = nullptr,
    const float* __restrict__ pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    constexpr bool fused_read = kFusedRead;
    constexpr bool fused_dual = kFusedRead && kFusedDual;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !fused_read) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
    const FP24Planes q = s_cand + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_dh[kMicroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_part[kMicroRank + kMicroHid][8];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_inv_d[kNumStreams];
    __shared__ float s_inv_p[kNumStreams];
    __shared__ float s_p_norm[kNumStreams];
    __shared__ float s_z_norm[kNumStreams];
    __shared__ float s_r[2 * kNumStreams];
    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ int s_do_skip;
    __shared__ float z24[kFlatDim];

    if constexpr (fused_read) {
        if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
        if constexpr (fused_dual) {
            if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
        }
    }
    if (!es) {
        if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
        if constexpr (kHasPendingWr) {
            if (tid < kNumStreams) {
                s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
                s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
            }
        }
    }
    __syncthreads();

    auto stored = [&](int s, int d) -> float {
        return q[static_cast<size_t>(s) * kDim + d];
    };

    if (es) {
        if constexpr (fused_read) {
            float r1[kNumStreams];
            float r2[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = s_r[s];
                r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
            }
            float sq1 = 0.0f;
            float sq2 = 0.0f;
            for (int d = tid; d < kDim; d += nthreads) {
                float m1 = 0.0f;
                float m2 = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    const float v = q[static_cast<size_t>(s) * kDim + d];
                    m1 = fmaf(r1[s], v, m1);
                    if constexpr (fused_dual) m2 = fmaf(r2[s], v, m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            d_fused_read_epilogue(stored, tid, m, sq1, sq2, s_red, r1, r2,
                                  norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                                  norm_eps, seq_reduce);
        }
        return;
    }

    auto load_cand = [&](int s, int d, float u_col) -> float {
        const int idx = s * kDim + d;
        const float oldv = q[idx];
        if constexpr (kHasPendingWr) {
            return d_round24(fmaf(oldv, s_wr_ret[s], u_col * s_wr_w[s]));
        } else {
            return oldv;
        }
    };

    // ---- Stage 1 (in-CTA, zero global tmp_buf; x_anchor == s_prev == P_in) ----
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sd = 0.0f, spq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            float u_col = 0.0f;
            if constexpr (kHasPendingWr) {
                const size_t u_off = static_cast<size_t>(m) * kDim + d;
                u_col = pending_upd1[u_off] + (pending_upd2 != nullptr ? pending_upd2[u_off] : 0.0f);
            }
            const float cv = load_cand(s, d, u_col);
            const float pv = sp[base + d];
            const float dv = cv - pv;
            sd += dv * dv;
            spq += pv * pv;
        }
        const float td = d_block_sum_f32(sd, s_red);
        const float tp = d_block_sum_f32(spq, s_red);
        if (tid == 0) {
            s_inv_d[s] = rsqrtf(td / float(kDim) + kRmsEps);
            s_inv_p[s] = rsqrtf(tp / float(kDim) + kRmsEps);
            s_p_norm[s] = fmaxf(sqrtf(tp), kRmsEps);
        }
    }
    __syncthreads();

    float d_acc[kMicroRank];
    float t_acc[kMicroHid];
    for (int r = 0; r < kMicroRank; ++r) d_acc[r] = 0.0f;
    for (int r = 0; r < kMicroHid; ++r) t_acc[r] = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        const float id = s_inv_d[s];
        const float ip = s_inv_p[s];
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            float u_col = 0.0f;
            if constexpr (kHasPendingWr) {
                const size_t u_off = static_cast<size_t>(m) * kDim + d;
                u_col = pending_upd1[u_off] + (pending_upd2 != nullptr ? pending_upd2[u_off] : 0.0f);
            }
            const int idx = base + d;
            const float cv = load_cand(s, d, u_col);
            const float pv = sp[idx];
            const float dn = (cv - pv) * id;
            const float pn = pv * ip;
            #pragma unroll 1
            for (int r = 0; r < kMicroRank; ++r) {
                d_acc[r] += delta_down_w[static_cast<size_t>(r) * kFlatDim + idx] * dn;
            }
            #pragma unroll 1
            for (int r = 0; r < kMicroHid; ++r) {
                const float* row = tok0_w + static_cast<size_t>(r) * (2 * kFlatDim);
                t_acc[r] += row[idx] * pn + row[kFlatDim + idx] * pn;
            }
        }
    }

    const float* tb = tok0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    static_assert(kMicroRank + kMicroHid == 24, "s_part layout assumes 8 rank + 16 hidden");
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    #pragma unroll
    for (int r = 0; r < kMicroRank; ++r) {
        const float wsum = d_warp_sum_f32(d_acc[r]);
        if (lane == 0) s_part[r][warp] = wsum;
    }
    #pragma unroll
    for (int r = 0; r < kMicroHid; ++r) {
        const float wsum = d_warp_sum_f32(t_acc[r]);
        if (lane == 0) s_part[kMicroRank + r][warp] = wsum;
    }
    __syncthreads();
    if (tid < kMicroRank + kMicroHid) {
        // Exact deterministic pairwise order matching d_block_sum_f32's __shfl_down tree over warps 0..7.
        const float p0 = (0 < nwarps) ? (s_part[tid][0] + 0.0f) : 0.0f;
        const float p1 = (1 < nwarps) ? (s_part[tid][1] + 0.0f) : 0.0f;
        const float p2 = (2 < nwarps) ? (s_part[tid][2] + 0.0f) : 0.0f;
        const float p3 = (3 < nwarps) ? (s_part[tid][3] + 0.0f) : 0.0f;
        const float p4 = (4 < nwarps) ? (s_part[tid][4] + 0.0f) : 0.0f;
        const float p5 = (5 < nwarps) ? (s_part[tid][5] + 0.0f) : 0.0f;
        const float p6 = (6 < nwarps) ? (s_part[tid][6] + 0.0f) : 0.0f;
        const float p7 = (7 < nwarps) ? (s_part[tid][7] + 0.0f) : 0.0f;
        const float sum = ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7));
        if (tid < kMicroRank) {
            s_dh[tid] = d_silu(sum);
        } else {
            const int rr = tid - kMicroRank;
            s_th[rr] = d_silu(sum + tb[rr]);
        }
    }
    __syncthreads();

    // ---- Stage 2 (micro-skip check, Pass 1 into z24, Pass 2 pack + fused dual read) ----
    if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
        float local_max_g = 0.0f;
        float local_bad = 0.0f;
        for (int idx = tid; idx < kFlatDim; idx += nthreads) {
            float ta = tok2_b[idx];
            const float* t2_row = tok2_w + static_cast<size_t>(idx) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * s_th[r];
            const float g_tok = d_sigmoid(ta);
            if (!isfinite(ta) || !isfinite(g_tok)) {
                local_bad = 1.0f;
            } else {
                local_max_g = fmaxf(local_max_g, g_tok);
            }
        }
        const float tot_bad = d_block_sum_f32(local_bad, s_red);
        const float block_max_g = d_block_max_f32(local_max_g, s_red);
        if (tid == 0) {
            const bool do_skip = (tot_bad == 0.0f) && skip_at(block_max_g, micro_skip_tau);
            s_do_skip = do_skip ? 1 : 0;
            if (d_skip_flags != nullptr) d_skip_flags[m] = do_skip ? 1u : 0u;
        }
        __syncthreads();
        if (s_do_skip != 0) {
            if constexpr (fused_read) {
                float r1[kNumStreams];
                float r2[kNumStreams];
                for (int s = 0; s < kNumStreams; ++s) {
                    r1[s] = s_r[s];
                    r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
                }
                float sq1 = 0.0f;
                float sq2 = 0.0f;
                for (int d = tid; d < kDim; d += nthreads) {
                    float v3[kNumStreams];
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        const float pv = sp[idx];
                        uint16_t h;
                        uint8_t l;
                        pack24(pv, h, l);
                        q.hi[idx] = h;
                        q.lo[idx] = l;
                        const float rv = unpack24(h, l);
                        z24[idx] = rv;
                        v3[s] = rv;
                    }
                    float m1 = 0.0f;
                    float m2 = 0.0f;
                    for (int s = 0; s < kNumStreams; ++s) {
                        m1 = fmaf(r1[s], v3[s], m1);
                        if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    sq2 = fmaf(m2, m2, sq2);
                }
                __syncthreads();
                d_fused_read_epilogue(
                    [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
                    tid, m, sq1, sq2, s_red, r1, r2,
                    norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                    norm_eps, seq_reduce);
            } else {
                for (int idx = tid; idx < kFlatDim; idx += nthreads) q.store(idx, sp[idx]);
            }
            return;
        }
    } else if (d_skip_flags != nullptr && tid == 0) {
        d_skip_flags[m] = 0u;
    }

    const float* gm = film_gamma + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = film_beta + static_cast<size_t>(pair_slot) * kDim;
    float zsq[kNumStreams] = {0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int d = tid; d < kDim; d += nthreads) {
        float u_col = 0.0f;
        if constexpr (kHasPendingWr) {
            const size_t u_off = static_cast<size_t>(m) * kDim + d;
            u_col = pending_upd1[u_off] + (pending_upd2 != nullptr ? pending_upd2[u_off] : 0.0f);
        }
        const float d0 = load_cand(0, d, u_col) - sp[d];
        const float d1 = load_cand(1, d, u_col) - sp[kDim + d];
        const float d2 = load_cand(2, d, u_col) - sp[2 * kDim + d];
        const float dr[3] = {d0, d1, d2};
        const float gmd = 1.0f + gm[d];
        const float btd = bt[d];
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int idx = s * kDim + d;
            const float h = dr[s] +
                s_cs[s * 3 + 0] * dr[0] +
                s_cs[s * 3 + 1] * dr[1] +
                s_cs[s * 3 + 2] * dr[2];
            float du = 0.0f;
            const float* du_row = delta_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * s_dh[r];
            const float pv = sp[idx];
            const float zv = h * gmd + btd * (pv * s_inv_p[s]) + du;
            z24[idx] = zv;
            zsq[s] += zv * zv;
        }
    }
    for (int s = 0; s < kNumStreams; ++s) {
        const float ztot = d_block_sum_f32(zsq[s], s_red);
        if (tid == 0) s_z_norm[s] = fmaxf(sqrtf(ztot), kRmsEps);
    }
    __syncthreads();

    const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
    float cscale[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        cscale[s] = fminf(1.0f, (kRldMax * s_p_norm[s]) / s_z_norm[s]) * step_scale;
    }

    if constexpr (fused_read) {
        float r1[kNumStreams];
        float r2[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            r1[s] = s_r[s];
            r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
        }
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += nthreads) {
            float v3[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const float value = d_combine_value(sp, z24, tok2_w, tok2_b, s_th, idx, cscale[s]);
                uint16_t h;
                uint8_t l;
                pack24(value, h, l);
                q.hi[idx] = h;
                q.lo[idx] = l;
                const float rv = unpack24(h, l);
                z24[idx] = rv;
                v3[s] = rv;
            }
            float m1 = 0.0f;
            float m2 = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                m1 = fmaf(r1[s], v3[s], m1);
                if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
            }
            sq1 = fmaf(m1, m1, sq1);
            sq2 = fmaf(m2, m2, sq2);
        }
        __syncthreads();
        d_fused_read_epilogue(
            [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
            tid, m, sq1, sq2, s_red, r1, r2,
            norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
            norm_eps, seq_reduce);
    } else {
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += nthreads) {
                const int idx = base + d;
                const float value = d_combine_value(sp, z24, tok2_w, tok2_b, s_th, idx, cscale[s]);
                q.store(idx, value);
            }
        }
    }
}

// ============================================================================
// Wave-76A F4B (NEFON_V4_BANK_BF16=1): dim3(M, 12) (48-CTA) tiled BF16 kernels
// + fused combine(m=2)+reentry(m=3). Zero __device__ globals, zero Arg::Opaque
// parameters (100% compatible with graph_any_order.hpp!).
// ============================================================================

__device__ __forceinline__ int d_v4_arrive_last(int* slot, int expected) noexcept {
    if (slot == nullptr || expected <= 0) return 0;
#if defined(__HIP_PLATFORM_AMD__)
    const int old = __scoped_atomic_fetch_add(slot, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old == expected - 1) ? 1 : 0;
    if (is_last) {
        __scoped_atomic_store_n(slot, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return is_last;
#else
    __threadfence();
    const int old = atomicAdd(slot, 1);
    const int is_last = (old == expected - 1) ? 1 : 0;
    if (is_last) {
        *slot = 0;
    }
    return is_last;
#endif
}

__device__ __forceinline__ void d_v4_acquire_fence() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

__device__ __forceinline__ float d_reduce_part8(const float row[8]) noexcept {
    return ((row[0] + row[4]) + (row[2] + row[6])) + ((row[1] + row[5]) + (row[3] + row[7]));
}

template<bool kHasPendingWr>
static __global__ __launch_bounds__(256) void v4_bf16_reentry_s1_t12_kernel(
    FP24Planes s_in,
    float* __restrict__ P_out,
    const uint16_t* __restrict__ erase0_w_bf16,
    const uint16_t* __restrict__ reentry_down_w_bf16,
    float* __restrict__ tmp_part,
    const float* __restrict__ pending_upd1,
    const float* __restrict__ pending_upd2,
    const float* __restrict__ pending_wl,
    const float* __restrict__ pending_retl,
    float pending_max_forget,
    const int32_t* __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tile * kBf16TileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const FP24Planes qin = s_in + row;
    float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float s_red[8];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
        __syncthreads();
    }

    float u_col = 0.0f;
    if constexpr (kHasPendingWr) {
        const size_t uoff = static_cast<size_t>(m) * kDim + d;
        u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
    }

    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float v = qin[idx];
        if constexpr (kHasPendingWr) {
            v = d_round24(fmaf(v, s_wr_ret[s], u_col * s_wr_w[s]));
        }
        if (P_out != nullptr) P_out[row + idx] = v;

        const float sq = d_warp_sum_f32(v * v);
        if (lane == 0) s_red[warp] = sq;

        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            const float w = bf16_u16_to_f32(erase0_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]);
            const float ws = d_warp_sum_f32(w * v);
            if (lane == 0) s_part[r][warp] = ws;
        }
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            const float w = bf16_u16_to_f32(reentry_down_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]);
            const float ws = d_warp_sum_f32(w * v);
            if (lane == 0) s_part[kMicroHid + r][warp] = ws;
        }
        __syncthreads();
        if (tid < kMicroHid + kMicroRank) {
            const float sum = d_reduce_part8(s_part[tid]);
            if (tid < kMicroHid) pt[3 + s * kMicroHid + tid] = sum;
            else pt[51 + s * kMicroRank + (tid - kMicroHid)] = sum;
        }
        if (tid == 0) pt[s] = d_reduce_part8(s_red);
        __syncthreads();
    }
}

template<bool kFusedRead, bool kHasPendingWr>
static __global__ __launch_bounds__(256) void v4_bf16_reentry_s2_t12_kernel(
    FP24Planes s_in,
    const float* __restrict__ P_in,
    FP24Planes s_out,
    const float* __restrict__ tmp_part,
    float* __restrict__ tmp_norm,
    float* __restrict__ tmp_va,
    float* __restrict__ tmp_vb,
    int32_t* __restrict__ tmp_done,
    const float* __restrict__ erase0_b,
    const float* __restrict__ reentry_down_b,
    const uint16_t* __restrict__ reentry_up_w_bf16,
    const uint16_t* __restrict__ erase2_w_bf16,
    const float* __restrict__ erase2_b,
    float g_tanh,
    float abs_g_tanh,
    int pair_slot,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ d_mixed_out,
    float norm_eps,
    const float* __restrict__ pending_upd1,
    const float* __restrict__ pending_upd2,
    const float* __restrict__ pending_wl,
    const float* __restrict__ pending_retl,
    float pending_max_forget,
    const int32_t* __restrict__ d_early_stop,
    const uint8_t* __restrict__ d_row_mask = nullptr)
{
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !kHasPendingWr) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tile * kBf16TileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_inv[kNumStreams];
    __shared__ float s_er[kMicroHid];
    __shared__ float s_rd[kMicroRank];
    __shared__ float s_part[6][8];
    __shared__ float s_red[8];
    __shared__ float s_r[kNumStreams];
    __shared__ int s_is_last;

    if (es) {
        if constexpr (kHasPendingWr) {
            if (tid < kNumStreams) {
                s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
                s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
            }
            __syncthreads();
            const FP24Planes qin = s_in + row;
            const FP24Planes qout = s_out + row;
            const size_t uoff = static_cast<size_t>(m) * kDim + d;
            const float u = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                qout.store(idx, fmaf(qin[idx], s_wr_ret[s], u * s_wr_w[s]));
            }
        }
        return;
    }

    // Wave-108G: native d_row_mask restore for multi-CTA c2_r3 (matches w84_v4_bf16_c2_r3_single_fp24_kernel 0-ULP).
    if (d_row_mask != nullptr && d_row_mask[m] == 0u) {
        const float* sp = P_in + row;
        const FP24Planes qout = s_out + row;
        if constexpr (kFusedRead) {
            if (tile != 0) return;
            if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit[tid]);
            __syncthreads();
            float r1[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
            float sq = 0.0f;
            #pragma unroll 1
            for (int col = tid; col < kDim; col += 256) {
                float v3[kNumStreams];
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + col;
                    uint16_t h;
                    uint8_t l;
                    pack24(sp[idx], h, l);
                    qout.hi[idx] = h;
                    qout.lo[idx] = l;
                    v3[s] = unpack24(h, l);
                }
                float mix = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
                sq = fmaf(mix, mix, sq);
            }
            __syncthreads();
            d_fused_read_epilogue(
                [&](int s, int col) -> float { return qout[static_cast<size_t>(s) * kDim + col]; },
                tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
                norm_eps, /*seq_reduce=*/true);
        } else {
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                qout.store(idx, sp[idx]);
            }
        }
        return;
    }

    const float* pt_base = tmp_part + static_cast<size_t>(m * kBf16Tiles) * kBf16PartStride;
    if (tid < kNumStreams) {
        float sq = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) sq += pt_base[t * kBf16PartStride + tid];
        s_inv[tid] = rsqrtf(sq / float(kDim) + kRmsEps);
    }
    __syncthreads();

    if (tid < kMicroHid) {
        float acc = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            float sa = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 3 + s * kMicroHid + tid];
            acc += sa * s_inv[s];
        }
        s_er[tid] = d_silu(acc + erase0_b[static_cast<size_t>(pair_slot) * kMicroHid + tid]);
    } else if (tid < kMicroHid + kMicroRank) {
        const int r = tid - kMicroHid;
        float acc = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            float sa = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 51 + s * kMicroRank + r];
            acc += sa * s_inv[s];
        }
        s_rd[r] = d_silu(acc + reentry_down_b[static_cast<size_t>(pair_slot) * kMicroRank + r]);
    }
    __syncthreads();

    const float* sp = P_in + row;
    float* va = tmp_va + row;
    float* vb = tmp_vb + row;
    #pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        const float pv = sp[idx];
        float wr = 0.0f;
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            wr += bf16_u16_to_f32(reentry_up_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]) * s_rd[r];
        }
        float ea = erase2_b[idx];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            ea += bf16_u16_to_f32(erase2_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]) * s_er[r];
        }
        const float beta_e = d_sigmoid(ea) * abs_g_tanh;
        va[idx] = (1.0f - beta_e) * pv;
        vb[idx] = wr;
        const float bs = d_warp_sum_f32(pv * pv);
        const float ws = d_warp_sum_f32(wr * wr);
        if (lane == 0) {
            s_part[s][warp] = bs;
            s_part[3 + s][warp] = ws;
        }
    }
    __syncthreads();
    if (tid < 6) {
        tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + tid] = d_reduce_part8(s_part[tid]);
    }
    __syncthreads();

    if (tid == 0) s_is_last = d_v4_arrive_last(&tmp_done[m], kBf16Tiles);
    __syncthreads();
    if (!s_is_last) return;
    d_v4_acquire_fence();

    const float* nm_base = tmp_norm + static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride;
    float cscale[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        float bq = 0.0f, wq = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) {
            bq += nm_base[t * kBf16NormStride + s];
            wq += nm_base[t * kBf16NormStride + 3 + s];
        }
        cscale[s] = fminf(1.0f, (kRldMax * fmaxf(sqrtf(bq), kRmsEps)) / fmaxf(sqrtf(wq), kRmsEps)) * g_tanh;
    }

    const FP24Planes qout = s_out + row;
    if constexpr (kFusedRead) {
        if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit[tid]);
        __syncthreads();
        float r1[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
        float sq = 0.0f;
        #pragma unroll 1
        for (int col = tid; col < kDim; col += 256) {
            float v3[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + col;
                uint16_t h;
                uint8_t l;
                pack24(va[idx] + vb[idx] * cscale[s], h, l);
                qout.hi[idx] = h;
                qout.lo[idx] = l;
                v3[s] = unpack24(h, l);
            }
            float mix = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
            sq = fmaf(mix, mix, sq);
        }
        __syncthreads();
        d_fused_read_epilogue(
            [&](int s, int col) -> float { return qout[static_cast<size_t>(s) * kDim + col]; },
            tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
            norm_eps, /*seq_reduce=*/true);
    } else {
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int col = tid; col < kDim; col += 256) {
                const int idx = base + col;
                qout.store(idx, va[idx] + vb[idx] * cscale[s]);
            }
        }
    }
}

template<bool kHasPendingWr>
static __global__ __launch_bounds__(256) void v4_bf16_combine_s1_t12_kernel(
    const float* __restrict__ P_in,
    FP24Planes s_cand,
    const uint16_t* __restrict__ delta_down_w_bf16,
    const float* __restrict__ tok0_w_sum_f32,
    float* __restrict__ tmp_part,
    const float* __restrict__ pending_upd1,
    const float* __restrict__ pending_upd2,
    const float* __restrict__ pending_wl,
    const float* __restrict__ pending_retl,
    float pending_max_forget,
    const int32_t* __restrict__ d_early_stop,
    const uint8_t* __restrict__ d_row_mask = nullptr)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int m = static_cast<int>(blockIdx.x);
    if (d_row_mask != nullptr && d_row_mask[m] == 0u) return;
    const int tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tile * kBf16TileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* sp = P_in + row;
    const FP24Planes q = s_cand + row;
    float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_part[kMicroRank + kMicroHid][8];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
        __syncthreads();
    }

    float u_col = 0.0f;
    if constexpr (kHasPendingWr) {
        const size_t uoff = static_cast<size_t>(m) * kDim + d;
        u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
    }

    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        const float pv = sp[idx];
        float cv = q[idx];
        if constexpr (kHasPendingWr) {
            cv = d_round24(fmaf(cv, s_wr_ret[s], u_col * s_wr_w[s]));
        }
        const float dv = cv - pv;
        const float sd = d_warp_sum_f32(dv * dv);
        const float spq = d_warp_sum_f32(pv * pv);
        if (lane == 0) {
            s_red0[warp] = sd;
            s_red1[warp] = spq;
        }
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            const float w = bf16_u16_to_f32(delta_down_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]);
            const float ws = d_warp_sum_f32(w * dv);
            if (lane == 0) s_part[r][warp] = ws;
        }
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            const float w = tok0_w_sum_f32[static_cast<size_t>(r) * kFlatDim + idx];
            const float ws = d_warp_sum_f32(w * pv);
            if (lane == 0) s_part[kMicroRank + r][warp] = ws;
        }
        __syncthreads();
        if (tid < kMicroRank + kMicroHid) {
            const float sum = d_reduce_part8(s_part[tid]);
            if (tid < kMicroRank) pt[6 + s * kMicroRank + tid] = sum;
            else pt[30 + s * kMicroHid + (tid - kMicroRank)] = sum;
        }
        if (tid == 0) {
            pt[s] = d_reduce_part8(s_red0);
            pt[3 + s] = d_reduce_part8(s_red1);
        }
        __syncthreads();
    }
}

template<bool kFusedRead, bool kFusedDual, bool kHasPendingWr, bool kRunEpi>
static __global__ __launch_bounds__(256) void v4_bf16_combine_s2_t12_kernel(
    const float* __restrict__ P_in,
    FP24Planes s_cand,
    const float* __restrict__ tmp_part,
    float* __restrict__ tmp_norm,
    float* __restrict__ tmp_va,
    float* __restrict__ tmp_vb,
    int32_t* __restrict__ tmp_done,
    const float* __restrict__ cross_stream,
    const float* __restrict__ film_gamma,
    const float* __restrict__ film_beta,
    const uint16_t* __restrict__ delta_up_w_bf16,
    const float* __restrict__ tok0_b,
    const uint16_t* __restrict__ tok2_w_bf16,
    const float* __restrict__ tok2_b,
    const float* __restrict__ eta,
    float g_tanh,
    int pair_slot,
    float micro_skip_tau,
    uint8_t* d_skip_flags,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    float norm_eps,
    bool seq_reduce,
    const float* __restrict__ pending_upd1,
    const float* __restrict__ pending_upd2,
    const float* __restrict__ pending_wl,
    const float* __restrict__ pending_retl,
    float pending_max_forget,
    const int32_t* __restrict__ d_early_stop,
    const uint8_t* __restrict__ d_row_mask = nullptr)
{
    constexpr bool fused_read = kRunEpi && kFusedRead;
    constexpr bool fused_dual = fused_read && kFusedDual;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !fused_read) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tile * kBf16TileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* sp = P_in + row;
    const FP24Planes q = s_cand + row;

    __shared__ float s_dh[kMicroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_inv_d[kNumStreams];
    __shared__ float s_inv_p[kNumStreams];
    __shared__ float s_p_norm[kNumStreams];
    __shared__ float s_part[5][8];
    __shared__ float s_red[8];
    __shared__ float s_r[2 * kNumStreams];
    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ int s_is_last;
    __shared__ int s_do_skip;

    if (es) {
        if constexpr (fused_read) {
            if (tile != 0) return;
            if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
            if constexpr (fused_dual) {
                if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
            }
            __syncthreads();
            float r1[kNumStreams], r2[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = s_r[s];
                r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
            }
            float sq1 = 0.0f, sq2 = 0.0f;
            for (int col = tid; col < kDim; col += 256) {
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    const float v = q[static_cast<size_t>(s) * kDim + col];
                    m1 = fmaf(r1[s], v, m1);
                    if constexpr (fused_dual) m2 = fmaf(r2[s], v, m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            d_fused_read_epilogue(
                [&](int s, int col) -> float { return q[static_cast<size_t>(s) * kDim + col]; },
                tid, m, sq1, sq2, s_red, r1, r2,
                norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                norm_eps, seq_reduce);
        }
        return;
    }

    // Wave-108G: native d_row_mask restore (eliminates v4_restore_halted_rows_fp24_kernel and
    // unlocks 12-tile multi-CTA combine for M=4..16; 0-ULP identical to w84_v4_bf16_combine_single_fp24_kernel).
    if (d_row_mask != nullptr && d_row_mask[m] == 0u) {
        if constexpr (!kRunEpi) {
            return;
        } else {
            if constexpr (fused_read) {
                if (tile != 0) return;
                if (tid == 0 && d_skip_flags != nullptr) d_skip_flags[m] = 0u;
                if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
                if constexpr (fused_dual) {
                    if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
                }
                __syncthreads();
                float r1[kNumStreams], r2[kNumStreams];
                for (int s = 0; s < kNumStreams; ++s) {
                    r1[s] = s_r[s];
                    r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
                }
                float sq1 = 0.0f, sq2 = 0.0f;
                #pragma unroll 1
                for (int col = tid; col < kDim; col += 256) {
                    float v3[kNumStreams];
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + col;
                        uint16_t h;
                        uint8_t l;
                        pack24(sp[idx], h, l);
                        q.hi[idx] = h;
                        q.lo[idx] = l;
                        v3[s] = unpack24(h, l);
                    }
                    float m1 = 0.0f, m2 = 0.0f;
                    for (int s = 0; s < kNumStreams; ++s) {
                        m1 = fmaf(r1[s], v3[s], m1);
                        if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    sq2 = fmaf(m2, m2, sq2);
                }
                __syncthreads();
                d_fused_read_epilogue(
                    [&](int s, int col) -> float { return q[static_cast<size_t>(s) * kDim + col]; },
                    tid, m, sq1, sq2, s_red, r1, r2,
                    norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                    norm_eps, seq_reduce);
            } else {
                if (tile == 0 && tid == 0 && d_skip_flags != nullptr) d_skip_flags[m] = 0u;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    q.store(idx, sp[idx]);
                }
            }
            return;
        }
    }

    if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid] = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
    }
    const float* pt_base = tmp_part + static_cast<size_t>(m * kBf16Tiles) * kBf16PartStride;
    if (tid < kNumStreams) {
        float sd = 0.0f, spq = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) {
            sd += pt_base[t * kBf16PartStride + tid];
            spq += pt_base[t * kBf16PartStride + 3 + tid];
        }
        s_inv_d[tid] = rsqrtf(sd / float(kDim) + kRmsEps);
        s_inv_p[tid] = rsqrtf(spq / float(kDim) + kRmsEps);
        s_p_norm[tid] = fmaxf(sqrtf(spq), kRmsEps);
    }
    __syncthreads();

    if (tid < kMicroRank) {
        float acc = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            float sa = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 6 + s * kMicroRank + tid];
            acc += sa * s_inv_d[s];
        }
        s_dh[tid] = d_silu(acc);
    } else if (tid < kMicroRank + kMicroHid) {
        const int r = tid - kMicroRank;
        float acc = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            float sa = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 30 + s * kMicroHid + r];
            acc += sa * s_inv_p[s];
        }
        s_th[r] = d_silu(acc + tok0_b[static_cast<size_t>(pair_slot) * kMicroHid + r]);
    }
    __syncthreads();

    float u_col = 0.0f;
    if constexpr (kHasPendingWr) {
        const size_t uoff = static_cast<size_t>(m) * kDim + d;
        u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
    }
    auto load_cand = [&](int s) -> float {
        const float oldv = q[s * kDim + d];
        if constexpr (kHasPendingWr) return d_round24(fmaf(oldv, s_wr_ret[s], u_col * s_wr_w[s]));
        else return oldv;
    };
    const float dr[3] = {
        load_cand(0) - sp[d],
        load_cand(1) - sp[kDim + d],
        load_cand(2) - sp[2 * kDim + d]
    };
    const float gmd = 1.0f + film_gamma[static_cast<size_t>(pair_slot) * kDim + d];
    const float btd = film_beta[static_cast<size_t>(pair_slot) * kDim + d];
    float* va = tmp_va + row;
    float* vb = tmp_vb + row;
    float local_bad = 0.0f, local_max_g = 0.0f;
    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);

    #pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        const float h = dr[s] + s_cs[s * 3 + 0] * dr[0] + s_cs[s * 3 + 1] * dr[1] + s_cs[s * 3 + 2] * dr[2];
        float du = 0.0f;
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            du += bf16_u16_to_f32(delta_up_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]) * s_dh[r];
        }
        const float pv = sp[idx];
        const float zv = h * gmd + btd * (pv * s_inv_p[s]) + du;
        float ta = tok2_b[idx];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            ta += bf16_u16_to_f32(tok2_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]) * s_th[r];
        }
        const float gt = d_sigmoid(ta);
        if (check_skip) {
            if (!isfinite(ta) || !isfinite(gt)) local_bad = 1.0f;
            else local_max_g = fmaxf(local_max_g, gt);
        }
        va[idx] = zv;
        vb[idx] = gt;
        const float zs = d_warp_sum_f32(zv * zv);
        if (lane == 0) s_part[s][warp] = zs;
    }
    const float wbad = check_skip ? d_warp_sum_f32(local_bad) : 0.0f;
    float wmax = check_skip ? local_max_g : 0.0f;
    if (check_skip) {
#if defined(__HIP_PLATFORM_AMD__)
        for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_down(wmax, off, 32));
#else
        for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_down_sync(0xFFFFFFFFu, wmax, off, 32));
#endif
    }
    if (lane == 0) {
        s_part[3][warp] = wbad;
        s_part[4][warp] = wmax;
    }
    __syncthreads();
    if (tid < 4) {
        tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + tid] = d_reduce_part8(s_part[tid]);
    } else if (tid == 4) {
        float mx = s_part[4][0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_part[4][i]);
        tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + 4] = mx;
    }

    if constexpr (!kRunEpi) {
        // W80: Persist s_p_norm[m][0..2] in unused tmp_norm[m, tile=0, 5..7] so
        // v4_bf16_combine_epi_reentry_s1_t12_kernel never reads tmp_part across peer CTAs.
        if (tile == 0 && tid < kNumStreams) {
            tmp_norm[static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride + 5 + tid] = s_p_norm[tid];
        }
        return;
    } else {
        __syncthreads();
        if (tid == 0) s_is_last = d_v4_arrive_last(&tmp_done[m], kBf16Tiles);
        __syncthreads();
        if (!s_is_last) return;
        d_v4_acquire_fence();

        const float* nm_base = tmp_norm + static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride;
        float cscale[kNumStreams];
        if (tid == 0) {
            float tot_bad = 0.0f, blk_max_g = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) {
                tot_bad += nm_base[t * kBf16NormStride + 3];
                blk_max_g = fmaxf(blk_max_g, nm_base[t * kBf16NormStride + 4]);
            }
            const bool do_skip = check_skip && (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
            s_do_skip = do_skip ? 1 : 0;
            if (d_skip_flags != nullptr) d_skip_flags[m] = do_skip ? 1u : 0u;
        }
        if constexpr (fused_read) {
            if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
            if constexpr (fused_dual) {
                if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
            }
        }
        __syncthreads();
        const bool do_skip = (s_do_skip != 0);
        const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
        for (int s = 0; s < kNumStreams; ++s) {
            float zt = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) zt += nm_base[t * kBf16NormStride + s];
            cscale[s] = fminf(1.0f, (kRldMax * s_p_norm[s]) / fmaxf(sqrtf(zt), kRmsEps)) * step_scale;
        }

        if constexpr (fused_read) {
            float r1[kNumStreams], r2[kNumStreams];
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = s_r[s];
                r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
            }
            float sq1 = 0.0f, sq2 = 0.0f;
            #pragma unroll 1
            for (int col = tid; col < kDim; col += 256) {
                float v3[kNumStreams];
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + col;
                    const float val = do_skip ? sp[idx] : (sp[idx] + cscale[s] * vb[idx] * va[idx]);
                    uint16_t h;
                    uint8_t l;
                    pack24(val, h, l);
                    q.hi[idx] = h;
                    q.lo[idx] = l;
                    v3[s] = unpack24(h, l);
                }
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    m1 = fmaf(r1[s], v3[s], m1);
                    if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            d_fused_read_epilogue(
                [&](int s, int col) -> float { return q[static_cast<size_t>(s) * kDim + col]; },
                tid, m, sq1, sq2, s_red, r1, r2,
                norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                norm_eps, seq_reduce);
        } else {
            for (int s = 0; s < kNumStreams; ++s) {
                const int base = s * kDim;
                #pragma unroll 1
                for (int col = tid; col < kDim; col += 256) {
                    const int idx = base + col;
                    const float val = do_skip ? sp[idx] : (sp[idx] + cscale[s] * vb[idx] * va[idx]);
                    q.store(idx, val);
                }
            }
        }
    }
}

// Fused combine(m=2) epilogue + reentry(m=3) Stage 1: keeps m=2 output in registers (exact d_round24),
// updates P_out directly, and NEVER writes or re-reads intermediate m=2 FP24 planes!
static __global__ __launch_bounds__(256) void v4_bf16_combine_epi_reentry_s1_t12_kernel(
    float* __restrict__ P_inout,
    const float* __restrict__ tmp_norm,
    const float* __restrict__ tmp_va,
    const float* __restrict__ tmp_vb,
    const uint16_t* __restrict__ erase0_w_bf16,
    const uint16_t* __restrict__ reentry_down_w_bf16,
    const float* __restrict__ eta_m2,
    float g_tanh,
    int pair_slot,
    float micro_skip_tau,
    uint8_t* d_skip_flags,
    float* __restrict__ tmp_part,
    const int32_t* __restrict__ d_early_stop,
    const uint8_t* __restrict__ d_row_mask = nullptr)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (d_row_mask != nullptr && d_row_mask[m] == 0u) {
        if (tile == 0 && tid == 0 && d_skip_flags != nullptr) d_skip_flags[m] = 0u;
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tile * kBf16TileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float s_red[8];
    __shared__ float s_cscale[kNumStreams];
    __shared__ int s_do_skip;

    // W80: Read p_norm[0..2] from tmp_norm[m, 0, 5..7] written by combine_s2_t12_kernel<!kRunEpi>.
    // Do NOT read tmp_part across peer tiles: tiles below overwrite tmp_part[m, tile, ...] concurrently (WAR/NaN race).
    const float* nm_base = tmp_norm + static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride;
    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);
    if (tid == 0) {
        float tot_bad = 0.0f, blk_max_g = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) {
            tot_bad += nm_base[t * kBf16NormStride + 3];
            blk_max_g = fmaxf(blk_max_g, nm_base[t * kBf16NormStride + 4]);
        }
        const bool do_skip = check_skip && (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
        s_do_skip = do_skip ? 1 : 0;
        if (tile == 0 && d_skip_flags != nullptr) d_skip_flags[m] = do_skip ? 1u : 0u;
    }
    if (tid < kNumStreams) {
        float zt = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) {
            zt += nm_base[t * kBf16NormStride + tid];
        }
        const float p_norm = nm_base[5 + tid];
        const float step_scale = kAlphaStep * eta_m2[pair_slot] * g_tanh;
        s_cscale[tid] = fminf(1.0f, (kRldMax * p_norm) / fmaxf(sqrtf(zt), kRmsEps)) * step_scale;
    }
    __syncthreads();

    // Load and compute m=2 values for all 3 streams into registers BEFORE overwriting tmp_part.
    const bool do_skip = (s_do_skip != 0);
    float v24[kNumStreams];
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        const float pv = P_inout[row + idx];
        const float val = do_skip ? pv : (pv + s_cscale[s] * tmp_vb[row + idx] * tmp_va[row + idx]);
        v24[s] = d_round24(val);
        P_inout[row + idx] = v24[s];
    }

    float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        const float v = v24[s];
        const float sq = d_warp_sum_f32(v * v);
        if (lane == 0) s_red[warp] = sq;

        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            const float w = bf16_u16_to_f32(erase0_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]);
            const float ws = d_warp_sum_f32(w * v);
            if (lane == 0) s_part[r][warp] = ws;
        }
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            const float w = bf16_u16_to_f32(reentry_down_w_bf16[static_cast<size_t>(r) * kFlatDim + idx]);
            const float ws = d_warp_sum_f32(w * v);
            if (lane == 0) s_part[kMicroHid + r][warp] = ws;
        }
        __syncthreads();
        if (tid < kMicroHid + kMicroRank) {
            const float sum = d_reduce_part8(s_part[tid]);
            if (tid < kMicroHid) pt[3 + s * kMicroHid + tid] = sum;
            else pt[51 + s * kMicroRank + (tid - kMicroHid)] = sum;
        }
        if (tid == 0) pt[s] = d_reduce_part8(s_red);
        __syncthreads();
    }
}

// ============================================================================
// Wave-80C (NEFON_V4_W80_FUSED=1): M-shared BF16 bank_micro (grid=12, M<=4),
// native d_row_mask restoration, fold_m2_wr(u1+u2) for LC-DMoE, and WAR-free
// combine_epi_reentry_s1 (p_norm stored in tmp_norm[m, tile=0, 5..7]).
// All kernel signatures use raw pointers & scalars only (0 Arg::Opaque, 0 globals).
// ============================================================================

__device__ __forceinline__ float d_warp_max_f32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, 32));
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off, 32));
#endif
    return v;
}

template <bool kHasPendingWr, int M_CAP>
static __global__ __launch_bounds__(256) void w80_v4_bf16_reentry_mshared_s1_kernel(
    const uint16_t* __restrict__ s_in_hi,
    const uint8_t*  __restrict__ s_in_lo,
    float*          __restrict__ P_out,
    const uint16_t* __restrict__ erase0_bf16,
    const uint16_t* __restrict__ reentry_down_bf16,
    float*          __restrict__ tmp_part,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    int             M,
    const int32_t*  __restrict__ d_early_stop)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d    = tile * kBf16TileCols + tid;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float s_red[8];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid]   = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
        __syncthreads();
    }

    float u_col[M_CAP];
    if constexpr (kHasPendingWr) {
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                u_col[m] = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            } else {
                u_col[m] = 0.0f;
            }
        }
    }

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float v[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(idx);
                float val = unpack24(s_in_hi[off], s_in_lo[off]);
                if constexpr (kHasPendingWr) val = d_round24(fmaf(val, s_wr_ret[s], u_col[m] * s_wr_w[s]));
                v[m] = val;
                if (P_out != nullptr) P_out[off] = val;
            } else {
                v[m] = 0.0f;
            }
        }
        float e0_w[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r)
            e0_w[r] = bf16_u16_to_f32(erase0_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        float rd_w[kMicroRank];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r)
            rd_w[r] = bf16_u16_to_f32(reentry_down_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);

        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
            const float vm = v[m];
            const float sq = d_warp_sum_f32(vm * vm);
            if (lane == 0) s_red[warp] = sq;
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                const float ws = d_warp_sum_f32(e0_w[r] * vm);
                if (lane == 0) s_part[r][warp] = ws;
            }
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                const float ws = d_warp_sum_f32(rd_w[r] * vm);
                if (lane == 0) s_part[kMicroHid + r][warp] = ws;
            }
            __syncthreads();
            if (tid < kMicroHid + kMicroRank) {
                const float sum = d_reduce_part8(s_part[tid]);
                if (tid < kMicroHid) pt[3 + s * kMicroHid + tid] = sum;
                else pt[51 + s * kMicroRank + (tid - kMicroHid)] = sum;
            }
            if (tid == 0) pt[s] = d_reduce_part8(s_red);
            __syncthreads();
        }
    }
}

template <bool kFusedRead, bool kHasPendingWr, int M_CAP>
static __global__ __launch_bounds__(256) void w80_v4_bf16_reentry_mshared_s2_kernel(
    const uint16_t* s_in_hi,
    const uint8_t*  s_in_lo,
    const float*    __restrict__ P_in,
    uint16_t*       s_out_hi,
    uint8_t*        s_out_lo,
    const float*    __restrict__ tmp_part,
    float*          __restrict__ tmp_norm,
    float*          __restrict__ tmp_va,
    float*          __restrict__ tmp_vb,
    int32_t*        __restrict__ tmp_done,
    const float*    __restrict__ erase0_b,
    const float*    __restrict__ reentry_down_b,
    const uint16_t* __restrict__ reentry_up_bf16,
    const uint16_t* __restrict__ erase2_bf16,
    const float*    __restrict__ erase2_b,
    float           g_tanh,
    float           abs_g_tanh,
    int             pair_slot,
    int             M,
    const float*    __restrict__ read_logit,
    const float*    __restrict__ norm_w,
    float*          __restrict__ d_mixed_out,
    float           norm_eps,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    const int32_t*  __restrict__ d_early_stop)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !kHasPendingWr) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d    = tile * kBf16TileCols + tid;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_inv[M_CAP][kNumStreams];
    __shared__ float s_er[M_CAP][kMicroHid];
    __shared__ float s_rd[M_CAP][kMicroRank];
    __shared__ float s_part[2][8];
    __shared__ float s_red[8];
    __shared__ float s_r[kNumStreams];
    __shared__ int   s_is_last;

    if (es) {
        if constexpr (kHasPendingWr) {
            if (tid < kNumStreams) {
                s_wr_w[tid]   = 2.0f * d_sigmoid(pending_wl[tid]);
                s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
            }
            __syncthreads();
            for (int m = 0; m < M; ++m) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                const float u = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                for (int s = 0; s < kNumStreams; ++s) {
                    const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                    const float cur = unpack24(s_in_hi[off], s_in_lo[off]);
                    uint16_t h; uint8_t l;
                    pack24(fmaf(cur, s_wr_ret[s], u * s_wr_w[s]), h, l);
                    s_out_hi[off] = h; s_out_lo[off] = l;
                }
            }
        }
        return;
    }

    if (tid < M_CAP * kNumStreams) {
        const int rm = tid / kNumStreams, rs = tid - rm * kNumStreams;
        if (rm < M) {
            const float* pt_base = tmp_part + static_cast<size_t>(rm * kBf16Tiles) * kBf16PartStride;
            float sq = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) sq += pt_base[t * kBf16PartStride + rs];
            s_inv[rm][rs] = rsqrtf(sq / static_cast<float>(kDim) + kRmsEps);
        }
    }
    __syncthreads();

    if (tid < M_CAP * (kMicroHid + kMicroRank)) {
        const int rm = tid / (kMicroHid + kMicroRank), rr = tid - rm * (kMicroHid + kMicroRank);
        if (rm < M) {
            const float* pt_base = tmp_part + static_cast<size_t>(rm * kBf16Tiles) * kBf16PartStride;
            if (rr < kMicroHid) {
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 3 + s * kMicroHid + rr];
                    acc += sa * s_inv[rm][s];
                }
                s_er[rm][rr] = d_silu(acc + erase0_b[static_cast<size_t>(pair_slot) * kMicroHid + rr]);
            } else {
                const int rk = rr - kMicroHid;
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 51 + s * kMicroRank + rk];
                    acc += sa * s_inv[rm][s];
                }
                s_rd[rm][rk] = d_silu(acc + reentry_down_b[static_cast<size_t>(pair_slot) * kMicroRank + rk]);
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float ru_w[kMicroRank], e2_w[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r)
            ru_w[r] = bf16_u16_to_f32(reentry_up_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r)
            e2_w[r] = bf16_u16_to_f32(erase2_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        const float eb = erase2_b[idx];

        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(idx);
            const float pv = P_in[off];
            float wr = 0.0f;
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) wr = fmaf(ru_w[r], s_rd[m][r], wr);
            float ea = eb;
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) ea = fmaf(e2_w[r], s_er[m][r], ea);
            const float beta_e = d_sigmoid(ea) * abs_g_tanh;
            tmp_va[off] = (1.0f - beta_e) * pv;
            tmp_vb[off] = wr;
            const float bs = d_warp_sum_f32(pv * pv);
            const float ws = d_warp_sum_f32(wr * wr);
            if (lane == 0) { s_part[0][warp] = bs; s_part[1][warp] = ws; }
            __syncthreads();
            if (tid == 0) tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + s]     = d_reduce_part8(s_part[0]);
            if (tid == 1) tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + 3 + s] = d_reduce_part8(s_part[1]);
            __syncthreads();
        }
    }

    if (tid == 0) s_is_last = d_v4_arrive_last(&tmp_done[0], kBf16Tiles);
    __syncthreads();
    if (!s_is_last) return;
    d_v4_acquire_fence();

    if constexpr (kFusedRead) {
        if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit[tid]);
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) {
        const float* nm_base = tmp_norm + static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride;
        float cscale[kNumStreams];
        #pragma unroll
        for (int s = 0; s < kNumStreams; ++s) {
            float bq = 0.0f, wq = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) {
                bq += nm_base[t * kBf16NormStride + s];
                wq += nm_base[t * kBf16NormStride + 3 + s];
            }
            cscale[s] = fminf(1.0f, (kRldMax * fmaxf(sqrtf(bq), kRmsEps)) / fmaxf(sqrtf(wq), kRmsEps)) * g_tanh;
        }
        const size_t row = static_cast<size_t>(m) * kFlatDim;
        if constexpr (kFusedRead) {
            float sq = 0.0f;
            for (int col = tid; col < kDim; col += 256) {
                float mix = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                    uint16_t h; uint8_t l;
                    pack24(tmp_va[off] + tmp_vb[off] * cscale[s], h, l);
                    s_out_hi[off] = h; s_out_lo[off] = l;
                    mix = fmaf(s_r[s], unpack24(h, l), mix);
                }
                sq = fmaf(mix, mix, sq);
            }
            sq = d_warp_sum_f32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (tid == 0) s_red[0] = rsqrtf(d_reduce_part8(s_red) / static_cast<float>(kDim) + norm_eps);
            __syncthreads();
            const float inv = s_red[0];
            for (int col = tid; col < kDim; col += 256) {
                float mix = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                    mix = fmaf(s_r[s], unpack24(s_out_hi[off], s_out_lo[off]), mix);
                }
                d_mixed_out[static_cast<size_t>(m) * kDim + static_cast<size_t>(col)] =
                    mix * inv * (norm_w != nullptr ? norm_w[col] : 1.0f);
            }
            __syncthreads();
        } else {
            for (int s = 0; s < kNumStreams; ++s) {
                for (int col = tid; col < kDim; col += 256) {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                    uint16_t h; uint8_t l;
                    pack24(tmp_va[off] + tmp_vb[off] * cscale[s], h, l);
                    s_out_hi[off] = h; s_out_lo[off] = l;
                }
            }
        }
    }
}

template <bool kHasPendingWr, int M_CAP>
static __global__ __launch_bounds__(256) void w80_v4_bf16_combine_mshared_s1_kernel(
    const float*    __restrict__ P_in,
    const uint16_t* __restrict__ s_cand_hi,
    const uint8_t*  __restrict__ s_cand_lo,
    const uint16_t* __restrict__ delta_down_bf16,
    const float*    __restrict__ tok0_w_sum_f32,
    float*          __restrict__ tmp_part,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    int             M,
    const int32_t*  __restrict__ d_early_stop)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d    = tile * kBf16TileCols + tid;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_part[kMicroRank + kMicroHid][8];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid]   = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
        __syncthreads();
    }

    float u_col[M_CAP];
    if constexpr (kHasPendingWr) {
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                u_col[m] = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            } else {
                u_col[m] = 0.0f;
            }
        }
    }

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float pv[M_CAP], dv[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(idx);
                pv[m] = P_in[off];
                float cv = unpack24(s_cand_hi[off], s_cand_lo[off]);
                if constexpr (kHasPendingWr) {
                    cv = d_round24(fmaf(cv, s_wr_ret[s], u_col[m] * s_wr_w[s]));
                }
                dv[m] = cv - pv[m];
            } else {
                pv[m] = 0.0f; dv[m] = 0.0f;
            }
        }
        float dd_w[kMicroRank], t0_w[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r)
            dd_w[r] = bf16_u16_to_f32(delta_down_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r)
            t0_w[r] = tok0_w_sum_f32[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)];

        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            float* pt = tmp_part + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
            const float dvm = dv[m], pvm = pv[m];
            const float sd  = d_warp_sum_f32(dvm * dvm);
            const float spq = d_warp_sum_f32(pvm * pvm);
            if (lane == 0) { s_red0[warp] = sd; s_red1[warp] = spq; }
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                const float ws = d_warp_sum_f32(dd_w[r] * dvm);
                if (lane == 0) s_part[r][warp] = ws;
            }
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                const float ws = d_warp_sum_f32(t0_w[r] * pvm);
                if (lane == 0) s_part[kMicroRank + r][warp] = ws;
            }
            __syncthreads();
            if (tid < kMicroRank + kMicroHid) {
                const float sum = d_reduce_part8(s_part[tid]);
                if (tid < kMicroRank) pt[6 + s * kMicroRank + tid] = sum;
                else pt[30 + s * kMicroHid + (tid - kMicroRank)] = sum;
            }
            if (tid == 0) {
                pt[s]     = d_reduce_part8(s_red0);
                pt[3 + s] = d_reduce_part8(s_red1);
            }
            __syncthreads();
        }
    }
}

template <bool kFusedRead, bool kFusedDual, bool kHasPendingWr, bool kRunEpi, int M_CAP>
static __global__ __launch_bounds__(256) void w80_v4_bf16_combine_mshared_s2_kernel(
    const float*    __restrict__ P_in,
    uint16_t*       __restrict__ s_cand_hi,
    uint8_t*        __restrict__ s_cand_lo,
    const float*    __restrict__ tmp_part,
    float*          __restrict__ tmp_norm,
    float*          __restrict__ tmp_va,
    float*          __restrict__ tmp_vb,
    int32_t*        __restrict__ tmp_done,
    const float*    __restrict__ cross_stream,
    const float*    __restrict__ film_gamma,
    const float*    __restrict__ film_beta,
    const uint16_t* __restrict__ delta_up_bf16,
    const float*    __restrict__ tok0_b,
    const uint16_t* __restrict__ tok2_bf16,
    const float*    __restrict__ tok2_b,
    const float*    __restrict__ eta,
    float           g_tanh,
    int             pair_slot,
    int             M,
    float           micro_skip_tau,
    uint8_t*        __restrict__ d_skip_flags,
    const uint8_t*  __restrict__ d_row_mask,
    const float*    __restrict__ read_logit1,
    const float*    __restrict__ norm_w1,
    float*          __restrict__ out1,
    const float*    __restrict__ read_logit2,
    const float*    __restrict__ norm_w2,
    float*          __restrict__ out2,
    float           norm_eps,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    const int32_t*  __restrict__ d_early_stop)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    constexpr bool fused_read = kRunEpi && kFusedRead;
    constexpr bool fused_dual = fused_read && kFusedDual;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !fused_read) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d    = tile * kBf16TileCols + tid;

    __shared__ float s_dh[M_CAP][kMicroRank];
    __shared__ float s_th[M_CAP][kMicroHid];
    __shared__ float s_inv_d[M_CAP][kNumStreams];
    __shared__ float s_inv_p[M_CAP][kNumStreams];
    __shared__ float s_p_norm[M_CAP][kNumStreams];
    __shared__ float s_cs[9];
    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_part[2][8];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_r[2 * kNumStreams];
    __shared__ int   s_is_last;
    __shared__ int   s_row_skip[M_CAP];

    if (es) {
        if constexpr (fused_read) {
            if (tile != 0) return;
            if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
            if constexpr (fused_dual) {
                if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
            }
            __syncthreads();
            for (int m = 0; m < M; ++m) {
                const size_t row = static_cast<size_t>(m) * kFlatDim;
                float sq1 = 0.0f, sq2 = 0.0f;
                for (int col = tid; col < kDim; col += 256) {
                    float m1 = 0.0f, m2 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                        const float v = unpack24(s_cand_hi[off], s_cand_lo[off]);
                        m1 = fmaf(s_r[s], v, m1);
                        if constexpr (fused_dual) m2 = fmaf(s_r[kNumStreams + s], v, m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
                }
                sq1 = d_warp_sum_f32(sq1);
                if (lane == 0) s_red1[warp] = sq1;
                if constexpr (fused_dual) {
                    sq2 = d_warp_sum_f32(sq2);
                    if (lane == 0) s_red2[warp] = sq2;
                }
                __syncthreads();
                if (tid == 0) {
                    s_red1[0] = rsqrtf(d_reduce_part8(s_red1) / static_cast<float>(kDim) + norm_eps);
                    if constexpr (fused_dual)
                        s_red2[0] = rsqrtf(d_reduce_part8(s_red2) / static_cast<float>(kDim) + norm_eps);
                }
                __syncthreads();
                const float inv1 = s_red1[0];
                const float inv2 = fused_dual ? s_red2[0] : 0.0f;
                for (int col = tid; col < kDim; col += 256) {
                    float m1 = 0.0f, m2 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                        const float v = unpack24(s_cand_hi[off], s_cand_lo[off]);
                        m1 = fmaf(s_r[s], v, m1);
                        if constexpr (fused_dual) m2 = fmaf(s_r[kNumStreams + s], v, m2);
                    }
                    const size_t dst_off = static_cast<size_t>(m) * kDim + static_cast<size_t>(col);
                    out1[dst_off] = m1 * inv1 * (norm_w1 != nullptr ? norm_w1[col] : 1.0f);
                    if constexpr (fused_dual)
                        out2[dst_off] = m2 * inv2 * (norm_w2 != nullptr ? norm_w2[col] : 1.0f);
                }
                __syncthreads();
            }
        }
        return;
    }

    if (tid < 9) s_cs[tid] = cross_stream[tid];
    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid]   = 2.0f * d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * d_sigmoid_neg(pending_retl[tid]);
        }
    }

    if (tid < M_CAP * kNumStreams) {
        const int rm = tid / kNumStreams, rs = tid - rm * kNumStreams;
        if (rm < M) {
            const float* pt_base = tmp_part + static_cast<size_t>(rm * kBf16Tiles) * kBf16PartStride;
            float sd = 0.0f, spq = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) {
                sd  += pt_base[t * kBf16PartStride + rs];
                spq += pt_base[t * kBf16PartStride + 3 + rs];
            }
            s_inv_d[rm][rs]  = rsqrtf(sd / static_cast<float>(kDim) + kRmsEps);
            s_inv_p[rm][rs]  = rsqrtf(spq / static_cast<float>(kDim) + kRmsEps);
            const float pnorm = fmaxf(sqrtf(spq), kRmsEps);
            s_p_norm[rm][rs] = pnorm;
            // Save p_norm into tmp_norm[rm, tile=0, 5 + rs] so combine_epi_reentry_s1 NEVER reads tmp_part (0 WAR race!)
            if constexpr (!kRunEpi) {
                if (tile == 0) tmp_norm[static_cast<size_t>(rm * kBf16Tiles) * kBf16NormStride + 5 + rs] = pnorm;
            }
        }
    }
    __syncthreads();

    if (tid < M_CAP * (kMicroRank + kMicroHid)) {
        const int rm = tid / (kMicroRank + kMicroHid), rr = tid - rm * (kMicroRank + kMicroHid);
        if (rm < M) {
            const float* pt_base = tmp_part + static_cast<size_t>(rm * kBf16Tiles) * kBf16PartStride;
            if (rr < kMicroRank) {
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 6 + s * kMicroRank + rr];
                    acc += sa * s_inv_d[rm][s];
                }
                s_dh[rm][rr] = d_silu(acc);
            } else {
                const int rh = rr - kMicroRank;
                float acc = 0.0f;
                for (int s = 0; s < kNumStreams; ++s) {
                    float sa = 0.0f;
                    for (int t = 0; t < kBf16Tiles; ++t) sa += pt_base[t * kBf16PartStride + 30 + s * kMicroHid + rh];
                    acc += sa * s_inv_p[rm][s];
                }
                s_th[rm][rh] = d_silu(acc + tok0_b[static_cast<size_t>(pair_slot) * kMicroHid + rh]);
            }
        }
    }
    __syncthreads();

    const float gmd = 1.0f + film_gamma[static_cast<size_t>(pair_slot) * kDim + static_cast<size_t>(d)];
    const float btd = film_beta[static_cast<size_t>(pair_slot) * kDim + static_cast<size_t>(d)];
    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);

    float dr0[M_CAP], dr1[M_CAP], dr2[M_CAP];
    float loc_bad[M_CAP], loc_max[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        dr0[m] = 0.0f; dr1[m] = 0.0f; dr2[m] = 0.0f;
        loc_bad[m] = 0.0f; loc_max[m] = 0.0f;
        if (m < M) {
            float u_col = 0.0f;
            if constexpr (kHasPendingWr) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            }
            const size_t row = static_cast<size_t>(m) * kFlatDim;
            const size_t off0 = row + static_cast<size_t>(d);
            const size_t off1 = row + static_cast<size_t>(kDim + d);
            const size_t off2 = row + static_cast<size_t>(2 * kDim + d);
            float c0 = unpack24(s_cand_hi[off0], s_cand_lo[off0]);
            float c1 = unpack24(s_cand_hi[off1], s_cand_lo[off1]);
            float c2 = unpack24(s_cand_hi[off2], s_cand_lo[off2]);
            if constexpr (kHasPendingWr) {
                c0 = d_round24(fmaf(c0, s_wr_ret[0], u_col * s_wr_w[0]));
                c1 = d_round24(fmaf(c1, s_wr_ret[1], u_col * s_wr_w[1]));
                c2 = d_round24(fmaf(c2, s_wr_ret[2], u_col * s_wr_w[2]));
            }
            dr0[m] = c0 - P_in[off0];
            dr1[m] = c1 - P_in[off1];
            dr2[m] = c2 - P_in[off2];
        }
    }

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float du_w[kMicroRank], t2_w[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r)
            du_w[r] = bf16_u16_to_f32(delta_up_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r)
            t2_w[r] = bf16_u16_to_f32(tok2_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        const float tb = tok2_b[idx];
        const float cs0 = s_cs[s * 3 + 0];
        const float cs1 = s_cs[s * 3 + 1];
        const float cs2 = s_cs[s * 3 + 2];

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const float dr_s = (s == 0) ? dr0[m] : ((s == 1) ? dr1[m] : dr2[m]);
                const float h = dr_s + cs0 * dr0[m] + cs1 * dr1[m] + cs2 * dr2[m];
                float du = 0.0f;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) du = fmaf(du_w[r], s_dh[m][r], du);
                const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(idx);
                const float pv = P_in[off];
                const float zv = h * gmd + btd * (pv * s_inv_p[m][s]) + du;
                float ta = tb;
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) ta = fmaf(t2_w[r], s_th[m][r], ta);
                const float gt = d_sigmoid(ta);
                if (check_skip) {
                    if (!isfinite(ta) || !isfinite(gt)) loc_bad[m] = 1.0f;
                    else loc_max[m] = fmaxf(loc_max[m], gt);
                }
                tmp_va[off] = zv;
                tmp_vb[off] = gt;
                const float zs = d_warp_sum_f32(zv * zv);
                if (lane == 0) s_part[0][warp] = zs;
                __syncthreads();
                if (tid == 0) {
                    tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + s] = d_reduce_part8(s_part[0]);
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
            const float wb = check_skip ? d_warp_sum_f32(loc_bad[m]) : 0.0f;
            const float wm = check_skip ? d_warp_max_f32(loc_max[m]) : 0.0f;
            if (lane == 0) { s_part[0][warp] = wb; s_part[1][warp] = wm; }
            __syncthreads();
            if (tid == 0) {
                tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + 3] = d_reduce_part8(s_part[0]);
            } else if (tid == 1) {
                float mx = s_part[1][0];
                for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_part[1][i]);
                tmp_norm[static_cast<size_t>(m * kBf16Tiles + tile) * kBf16NormStride + 4] = mx;
            }
            __syncthreads();
        }
    }

    if constexpr (!kRunEpi) {
        return;
    } else {
        if (tid == 0) s_is_last = d_v4_arrive_last(&tmp_done[0], kBf16Tiles);
        __syncthreads();
        if (!s_is_last) return;
        d_v4_acquire_fence();

        if constexpr (fused_read) {
            if (tid < kNumStreams) s_r[tid] = d_sigmoid(read_logit1[tid]);
            if constexpr (fused_dual) {
                if (tid < kNumStreams) s_r[kNumStreams + tid] = d_sigmoid(read_logit2[tid]);
            }
        }
        if (tid < M) {
            const float* nm_base = tmp_norm + static_cast<size_t>(tid * kBf16Tiles) * kBf16NormStride;
            float tot_bad = 0.0f, blk_max_g = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) {
                tot_bad   += nm_base[t * kBf16NormStride + 3];
                blk_max_g  = fmaxf(blk_max_g, nm_base[t * kBf16NormStride + 4]);
            }
            const bool micro_skip = check_skip && (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
            if (d_skip_flags != nullptr) d_skip_flags[tid] = micro_skip ? 1u : 0u;
            const bool mask_restore = (d_row_mask != nullptr) && (d_row_mask[tid] == 0u);
            s_row_skip[tid] = (micro_skip || mask_restore) ? 1 : 0;
        }
        __syncthreads();

        const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
        for (int m = 0; m < M; ++m) {
            const bool do_skip = (s_row_skip[m] != 0);
            const float* nm_base = tmp_norm + static_cast<size_t>(m * kBf16Tiles) * kBf16NormStride;
            float cscale[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                float zt = 0.0f;
                for (int t = 0; t < kBf16Tiles; ++t) zt += nm_base[t * kBf16NormStride + s];
                cscale[s] = fminf(1.0f, (kRldMax * s_p_norm[m][s]) / fmaxf(sqrtf(zt), kRmsEps)) * step_scale;
            }
            const size_t row = static_cast<size_t>(m) * kFlatDim;
            if constexpr (fused_read) {
                float sq1 = 0.0f, sq2 = 0.0f;
                for (int col = tid; col < kDim; col += 256) {
                    float m1 = 0.0f, m2 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                        const float pv = P_in[off];
                        const float val = do_skip ? pv : (pv + cscale[s] * tmp_vb[off] * tmp_va[off]);
                        uint16_t h; uint8_t l;
                        pack24(val, h, l);
                        s_cand_hi[off] = h; s_cand_lo[off] = l;
                        const float rv = unpack24(h, l);
                        m1 = fmaf(s_r[s], rv, m1);
                        if constexpr (fused_dual) m2 = fmaf(s_r[kNumStreams + s], rv, m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
                }
                sq1 = d_warp_sum_f32(sq1);
                if (lane == 0) s_red1[warp] = sq1;
                if constexpr (fused_dual) {
                    sq2 = d_warp_sum_f32(sq2);
                    if (lane == 0) s_red2[warp] = sq2;
                }
                __syncthreads();
                if (tid == 0) {
                    s_red1[0] = rsqrtf(d_reduce_part8(s_red1) / static_cast<float>(kDim) + norm_eps);
                    if constexpr (fused_dual)
                        s_red2[0] = rsqrtf(d_reduce_part8(s_red2) / static_cast<float>(kDim) + norm_eps);
                }
                __syncthreads();
                const float inv1 = s_red1[0];
                const float inv2 = fused_dual ? s_red2[0] : 0.0f;
                for (int col = tid; col < kDim; col += 256) {
                    float m1 = 0.0f, m2 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                        const float rv = unpack24(s_cand_hi[off], s_cand_lo[off]);
                        m1 = fmaf(s_r[s], rv, m1);
                        if constexpr (fused_dual) m2 = fmaf(s_r[kNumStreams + s], rv, m2);
                    }
                    const size_t dst_off = static_cast<size_t>(m) * kDim + static_cast<size_t>(col);
                    out1[dst_off] = m1 * inv1 * (norm_w1 != nullptr ? norm_w1[col] : 1.0f);
                    if constexpr (fused_dual)
                        out2[dst_off] = m2 * inv2 * (norm_w2 != nullptr ? norm_w2[col] : 1.0f);
                }
                __syncthreads();
            } else {
                for (int s = 0; s < kNumStreams; ++s) {
                    for (int col = tid; col < kDim; col += 256) {
                        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
                        const float pv = P_in[off];
                        const float val = do_skip ? pv : (pv + cscale[s] * tmp_vb[off] * tmp_va[off]);
                        uint16_t h; uint8_t l;
                        pack24(val, h, l);
                        s_cand_hi[off] = h; s_cand_lo[off] = l;
                    }
                }
            }
        }
    }
}

template <int M_CAP>
static __global__ __launch_bounds__(256) void w80_v4_bf16_combine_epi_reentry_s1_mshared_kernel(
    float*          __restrict__ P_inout,
    const float*    __restrict__ tmp_norm,
    const float*    __restrict__ tmp_va,
    const float*    __restrict__ tmp_vb,
    const uint16_t* __restrict__ erase0_bf16,
    const uint16_t* __restrict__ reentry_down_bf16,
    const float*    __restrict__ eta_m2,
    float           g_tanh,
    int             pair_slot,
    int             M,
    float           micro_skip_tau,
    uint8_t*        __restrict__ d_skip_flags,
    const uint8_t*  __restrict__ d_row_mask,
    float*          __restrict__ tmp_part_out,
    const int32_t*  __restrict__ d_early_stop)
{
    static_assert(M_CAP >= 1 && M_CAP <= 4, "M_CAP in [1, 4]");
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d    = tile * kBf16TileCols + tid;

    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float s_red[8];
    __shared__ float s_cscale[M_CAP][kNumStreams];
    __shared__ int   s_row_skip[M_CAP];

    const bool check_skip = (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f);
    if (tid < M) {
        const float* nm_base = tmp_norm + static_cast<size_t>(tid * kBf16Tiles) * kBf16NormStride;
        float tot_bad = 0.0f, blk_max_g = 0.0f;
        for (int t = 0; t < kBf16Tiles; ++t) {
            tot_bad   += nm_base[t * kBf16NormStride + 3];
            blk_max_g  = fmaxf(blk_max_g, nm_base[t * kBf16NormStride + 4]);
        }
        const bool micro_skip = check_skip && (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
        if (tile == 0 && d_skip_flags != nullptr) d_skip_flags[tid] = micro_skip ? 1u : 0u;
        const bool mask_restore = (d_row_mask != nullptr) && (d_row_mask[tid] == 0u);
        s_row_skip[tid] = (micro_skip || mask_restore) ? 1 : 0;
    }
    if (tid < M_CAP * kNumStreams) {
        const int rm = tid / kNumStreams, rs = tid - rm * kNumStreams;
        if (rm < M) {
            const float* nm_base = tmp_norm + static_cast<size_t>(rm * kBf16Tiles) * kBf16NormStride;
            const float pnorm = nm_base[5 + rs]; // read-only from combine_s2! Zero WAR hazard on tmp_part_out!
            float zt = 0.0f;
            for (int t = 0; t < kBf16Tiles; ++t) zt += nm_base[t * kBf16NormStride + rs];
            const float step_scale = kAlphaStep * eta_m2[pair_slot] * g_tanh;
            s_cscale[rm][rs] = fminf(1.0f, (kRldMax * pnorm) / fmaxf(sqrtf(zt), kRmsEps)) * step_scale;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int idx = s * kDim + d;
        float e0_w[kMicroHid], rd_w[kMicroRank];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r)
            e0_w[r] = bf16_u16_to_f32(erase0_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r)
            rd_w[r] = bf16_u16_to_f32(reentry_down_bf16[static_cast<size_t>(r) * kFlatDim + static_cast<size_t>(idx)]);

        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            const size_t off = static_cast<size_t>(m) * kFlatDim + static_cast<size_t>(idx);
            const float pv = P_inout[off];
            const float val = (s_row_skip[m] != 0) ? pv : (pv + s_cscale[m][s] * tmp_vb[off] * tmp_va[off]);
            const float v = d_round24(val);
            P_inout[off] = v;

            float* pt = tmp_part_out + static_cast<size_t>(m * kBf16Tiles + tile) * kBf16PartStride;
            const float sq = d_warp_sum_f32(v * v);
            if (lane == 0) s_red[warp] = sq;
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                const float ws = d_warp_sum_f32(e0_w[r] * v);
                if (lane == 0) s_part[r][warp] = ws;
            }
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                const float ws = d_warp_sum_f32(rd_w[r] * v);
                if (lane == 0) s_part[kMicroHid + r][warp] = ws;
            }
            __syncthreads();
            if (tid < kMicroHid + kMicroRank) {
                const float sum = d_reduce_part8(s_part[tid]);
                if (tid < kMicroHid) pt[3 + s * kMicroHid + tid] = sum;
                else pt[51 + s * kMicroRank + (tid - kMicroHid)] = sum;
            }
            if (tid == 0) pt[s] = d_reduce_part8(s_red);
            __syncthreads();
        }
    }
}

} // namespace dev_detail

// d_scratch_tmp must hold at least M * 24 floats (96 B / token).
inline void launch_v4_micro_reentry_f32(
    const V4MicroBankDevice& w,
    int pair_slot,
    int M,
    const float* d_s_cur,
    const float* d_x_anchor,
    float* d_s_in_out,
    float* d_scratch_tmp,
    cudaStream_t stream)
{
    if (!w.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_cur, w.erase0_w, w.erase0_b, w.reentry_down_w, w.reentry_down_b, pair_slot, d_scratch_tmp, nullptr);
    dev_detail::v4_micro_reentry_s2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_cur, d_x_anchor, d_scratch_tmp, w.reentry_up_w, w.erase2_w, w.erase2_b,
        w.g_tanh, w.abs_g_tanh, d_s_in_out);
}

// d_scratch_tmp must hold at least M * 24 floats (96 B / token).
// Safe when d_s_out == d_s_cand.
inline void launch_v4_micro_combine_f32(
    const V4MicroBankDevice& w,
    int pair_slot,
    int M,
    const float* d_s_prev,
    const float* d_s_cand,
    const float* d_x_anchor,
    float* d_s_out,
    float* d_scratch_tmp,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr)
{
    if (!w.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    dev_detail::v4_micro_combine_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_prev, d_s_cand, d_x_anchor, w.delta_down_w, w.tok0_w, w.tok0_b, pair_slot, d_scratch_tmp,
        d_early_stop);
    dev_detail::v4_micro_combine_s2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_prev, d_s_cand, d_x_anchor, d_scratch_tmp, w.cross_stream,
        w.film_gamma, w.film_beta, w.delta_up_w, w.tok2_w, w.tok2_b, w.eta,
        w.g_tanh, pair_slot, d_s_out, 0.0f, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f, false, d_early_stop);
}

// Unpacks split-plane FP24 wide residual [M, 3, 3072] into immutable FP32 snapshot P_out.
inline void launch_v4_snapshot_fp24(
    const uint16_t* hi,
    const uint8_t* lo,
    float* P_out,
    int M,
    cudaStream_t stream)
{
    if (!hi || !lo || !P_out || M <= 0) return;
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(kFlatDim);
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(hi) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(lo) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(P_out) & 15u) == 0u);
    if (aligned4) {
        const size_t n4 = n >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255u) / 256u);
        dev_detail::v4_snapshot_fp24_f4_kernel<<<blocks, 256, 0, stream>>>(hi, lo, P_out, n4);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255u) / 256u);
        dev_detail::v4_snapshot_fp24_kernel<<<blocks, 256, 0, stream>>>(hi, lo, P_out, n);
    }
}

// FP24 split-plane reentry: Stage 1 reads immutable FP32 P_in, Stage 2 packs output into (hi_out, lo_out).
// tmp_buf must hold at least M * 24 floats (96 B / token).
inline void launch_v4_micro_reentry_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_out,
    uint8_t* lo_out,
    float* tmp_buf,
    cudaStream_t stream)
{
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_out || !lo_out || !tmp_buf) return;
    const FP24Planes q{hi_out, lo_out};
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        P_in, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b, pair_slot, tmp_buf, nullptr);
    dev_detail::v4_micro_reentry_s2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        P_in, nullptr, tmp_buf, bank.reentry_up_w, bank.erase2_w, bank.erase2_b,
        bank.g_tanh, bank.abs_g_tanh, q);
}

// W67A: FP24 split-plane reentry with snapshot fused directly into Stage 1 (kills v4_snapshot_fp24 launch)
// and duplicate P_in, P_in eliminated in Stage 2 (+ optional fused trailing wr_read).
inline void launch_v4_micro_reentry_fp24_snap(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    uint16_t* hi_in,
    uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    float* tmp_buf,
    cudaStream_t stream,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps)
{
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !hi_in || !lo_in || !P_out || !hi_out || !lo_out || !tmp_buf) return;
    const FP24Planes qin{hi_in, lo_in};
    const FP24Planes qout{hi_out, lo_out};
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        qin, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b, pair_slot, tmp_buf, P_out);
    if (d_mixed_out != nullptr && read_logit != nullptr) {
        dev_detail::v4_micro_reentry_s2_kernel<FP24Planes, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_out, nullptr, tmp_buf, bank.reentry_up_w, bank.erase2_w, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, qout, read_logit, norm_w, d_mixed_out, norm_eps);
    } else {
        dev_detail::v4_micro_reentry_s2_kernel<FP24Planes><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_out, nullptr, tmp_buf, bank.reentry_up_w, bank.erase2_w, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, qout);
    }
}

// FP24 split-plane combine: Stage 1 unpacks Q from (hi_inout, lo_inout), Stage 2 holds unrounded FP32 z
// in per-CTA static LDS (36 KiB), then packs final output (or P_in when micro_skip_tau skips) into (hi_inout, lo_inout).
// W67A: optional trailing wr_read / wr_dual_read fused into Stage 2 (all trailing args default to nullptr).
// tmp_buf must hold at least M * 24 floats (96 B / token).
inline void launch_v4_micro_combine_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    float* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const float* read_logit1 = nullptr,
    const float* norm_w1 = nullptr,
    float* out1 = nullptr,
    const float* read_logit2 = nullptr,
    const float* norm_w2 = nullptr,
    float* out2 = nullptr,
    float norm_eps = kRmsEps,
    bool seq_reduce = true,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_inout || !lo_inout || !tmp_buf) return;
    const FP24Planes q{hi_inout, lo_inout};
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    dev_detail::v4_micro_combine_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        P_in, q, P_in, bank.delta_down_w, bank.tok0_w, bank.tok0_b, pair_slot, tmp_buf, d_early_stop);
    if (fused_read && fused_dual) {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes, true, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr,
            micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, norm_eps, seq_reduce,
            d_early_stop);
    } else if (fused_read) {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes, true, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr,
            micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
            d_early_stop);
    } else {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr,
            micro_skip_tau, d_skip_flags,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
            d_early_stop);
    }
}

// Convenience FP24Planes view overloads forwarding to the explicit (hi, lo) launchers above.
inline void launch_v4_micro_reentry_fp24(const V4MicroBankDevice& w, int pair_slot, int M,
                                         const float* p, FP24Planes q, float* tmp, cudaStream_t stream) {
    launch_v4_micro_reentry_fp24(w, pair_slot, M, p, q.hi, q.lo, tmp, stream);
}

inline void launch_v4_micro_combine_fp24(const V4MicroBankDevice& w, int pair_slot, int M,
                                         const float* p, FP24Planes q, float* tmp, cudaStream_t stream) {
    launch_v4_micro_combine_fp24(w, pair_slot, M, p, q.hi, q.lo, tmp, stream);
}

// Wave-62 single-CTA fused FP24 reentry (1 launch instead of 2; 0 global tmp_buf roundtrip; tmp_buf unused).
// Supports optional pending m=1 wide_res_write_fp24 fold (Target 1.2) and zero-sync d_early_stop.
// All trailing parameters default to nullptr/0 so existing call sites stay 100% source-compatible.
inline void launch_v4_micro_reentry_fp24_fused_single(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    uint16_t* hi_in,
    uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    float* /*tmp_buf*/,
    cudaStream_t stream,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !hi_in || !lo_in || !P_out || !hi_out || !lo_out) return;
    const FP24Planes qin{hi_in, lo_in};
    const FP24Planes qout{hi_out, lo_out};
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const unsigned grid = static_cast<unsigned>(M);
    if (fused_read && has_pending_wr) {
        dev_detail::v4_micro_reentry_single_fp24_fused_kernel<true, true><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b,
            bank.reentry_up_w, bank.erase2_w, bank.erase2_b, bank.g_tanh, bank.abs_g_tanh, pair_slot,
            read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else if (fused_read) {
        dev_detail::v4_micro_reentry_single_fp24_fused_kernel<true, false><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b,
            bank.reentry_up_w, bank.erase2_w, bank.erase2_b, bank.g_tanh, bank.abs_g_tanh, pair_slot,
            read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else if (has_pending_wr) {
        dev_detail::v4_micro_reentry_single_fp24_fused_kernel<false, true><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b,
            bank.reentry_up_w, bank.erase2_w, bank.erase2_b, bank.g_tanh, bank.abs_g_tanh, pair_slot,
            nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        dev_detail::v4_micro_reentry_single_fp24_fused_kernel<false, false><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b,
            bank.reentry_up_w, bank.erase2_w, bank.erase2_b, bank.g_tanh, bank.abs_g_tanh, pair_slot,
            nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

// W59B fused FP24 reentry: Wave-62 auto-dispatches single-CTA (1 launch, 0 tmp_buf) when M <= 8
// or when pending-write fold / d_early_stop is active; preserves legacy s1/s2 for M > 8 without them.
inline void launch_v4_micro_reentry_fp24_fused(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    uint16_t* hi_in,
    uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    float* tmp_buf,
    cudaStream_t stream,
    const float* read_logit,
    const float* norm_w,
    float* d_mixed_out,
    float norm_eps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    if (M <= 8 || has_pending_wr || d_early_stop != nullptr) {
        launch_v4_micro_reentry_fp24_fused_single(
            bank, pair_slot, M, hi_in, lo_in, P_out, hi_out, lo_out, tmp_buf, stream,
            read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        return;
    }
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !hi_in || !lo_in || !P_out || !hi_out || !lo_out || !tmp_buf) return;
    const FP24Planes qin{hi_in, lo_in};
    const FP24Planes qout{hi_out, lo_out};
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        qin, bank.erase0_w, bank.erase0_b, bank.reentry_down_w, bank.reentry_down_b, pair_slot, tmp_buf, P_out);
    if (read_logit != nullptr && d_mixed_out != nullptr) {
        dev_detail::v4_micro_reentry_s2_kernel<FP24Planes, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_out, nullptr, tmp_buf, bank.reentry_up_w, bank.erase2_w, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, qout, read_logit, norm_w, d_mixed_out, norm_eps);
    } else {
        dev_detail::v4_micro_reentry_s2_kernel<FP24Planes><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_out, nullptr, tmp_buf, bank.reentry_up_w, bank.erase2_w, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, qout);
    }
}

// W59B FP32 reentry with the trailing wr_read fused into Stage 2 (1 launch instead of 2). With
// read_logit == nullptr or d_mixed_out == nullptr this is launch_v4_micro_reentry_f32 unchanged.
// d_mixed_out must not alias d_s_in_out / d_s_cur / d_x_anchor.
inline void launch_v4_micro_reentry_f32_fused_read(
    const V4MicroBankDevice& w,
    int pair_slot,
    int M,
    const float* d_s_cur,
    const float* d_x_anchor,
    float* d_s_in_out,
    float* d_scratch_tmp,
    cudaStream_t stream,
    const float* read_logit,
    const float* norm_w,
    float* d_mixed_out,
    float norm_eps)
{
    if (!w.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_cur, w.erase0_w, w.erase0_b, w.reentry_down_w, w.reentry_down_b, pair_slot, d_scratch_tmp, nullptr);
    if (read_logit != nullptr && d_mixed_out != nullptr) {
        dev_detail::v4_micro_reentry_s2_kernel<float*, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_s_cur, d_x_anchor, d_scratch_tmp, w.reentry_up_w, w.erase2_w, w.erase2_b,
            w.g_tanh, w.abs_g_tanh, d_s_in_out, read_logit, norm_w, d_mixed_out, norm_eps);
    } else {
        dev_detail::v4_micro_reentry_s2_kernel<float*><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_s_cur, d_x_anchor, d_scratch_tmp, w.reentry_up_w, w.erase2_w, w.erase2_b,
            w.g_tanh, w.abs_g_tanh, d_s_in_out);
    }
}

// Wave-62 single-CTA fused FP24 combine + dual-read (1 launch instead of 2; 0 global tmp_buf roundtrip; tmp_buf unused).
// Supports optional pending m=2 wide_res_write_fp24 fold (Target 1.1) and zero-sync d_early_stop.
// All trailing parameters default to nullptr/0 so existing call sites stay 100% source-compatible.
inline void launch_v4_micro_combine_fp24_fused_dual_read_single(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    float* /*tmp_buf*/,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const float* read_logit1 = nullptr,
    const float* norm_w1 = nullptr,
    float* out1 = nullptr,
    const float* read_logit2 = nullptr,
    const float* norm_w2 = nullptr,
    float* out2 = nullptr,
    float norm_eps = kRmsEps,
    bool seq_reduce = true,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_inout || !lo_inout) return;
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const FP24Planes q{hi_inout, lo_inout};
    const unsigned grid = static_cast<unsigned>(M);
    const float* rl2 = fused_dual ? read_logit2 : nullptr;
    const float* nw2 = fused_dual ? norm_w2 : nullptr;
    float* o2 = fused_dual ? out2 : nullptr;
    if (fused_read && fused_dual) {
        if (has_pending_wr) {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<true, true, true><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<true, true, false><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else if (fused_read) {
        if (has_pending_wr) {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<true, false, true><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<true, false, false><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else {
        if (has_pending_wr) {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<false, false, false><<<grid, 256, 0, stream>>>(
                P_in, q, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w, bank.delta_up_w, bank.tok0_w, bank.tok0_b,
                bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    }
}

// W59B fused FP24 combine + trailing wr_dual_read: Wave-62 auto-dispatches single-CTA (1 launch, 0 tmp_buf)
// when M <= 8 or when pending-write fold / d_early_stop is active; preserves legacy s1/s2 for M > 8 without them.
inline void launch_v4_micro_combine_fp24_fused_dual_read(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    float* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau,
    uint8_t* d_skip_flags,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    float norm_eps,
    bool seq_reduce,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    const bool has_pending_wr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    if (M <= 8 || has_pending_wr || d_early_stop != nullptr) {
        launch_v4_micro_combine_fp24_fused_dual_read_single(
            bank, pair_slot, M, P_in, hi_inout, lo_inout, tmp_buf, stream,
            micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            norm_eps, seq_reduce,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        return;
    }
    if (!bank.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_inout || !lo_inout || !tmp_buf) return;
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const FP24Planes q{hi_inout, lo_inout};
    dev_detail::v4_micro_combine_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        P_in, q, P_in, bank.delta_down_w, bank.tok0_w, bank.tok0_b, pair_slot, tmp_buf, d_early_stop);
    const float* rl2 = fused_dual ? read_logit2 : nullptr;
    const float* nw2 = fused_dual ? norm_w2 : nullptr;
    float* o2 = fused_dual ? out2 : nullptr;
    if (fused_read && fused_dual) {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes, true, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr,
            micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps, seq_reduce,
            d_early_stop);
    } else if (fused_read) {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes, true, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr,
            micro_skip_tau, d_skip_flags, read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
            d_early_stop);
    } else {
        dev_detail::v4_micro_combine_s2_kernel<FP24Planes><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            P_in, q, P_in, tmp_buf, bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w,
            bank.tok2_w, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, nullptr, micro_skip_tau, d_skip_flags,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
            d_early_stop);
    }
}

// ============================================================================
// Wave-76A F4B launchers (NEFON_V4_BANK_BF16=1, dim3(M, 12) 48-CTA BF16)
// ============================================================================

inline void launch_v4_micro_reentry_bf16_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    uint16_t* hi_in,
    uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    void* tmp_buf,
    cudaStream_t stream,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !hi_in || !lo_in || !P_out || !hi_out || !lo_out || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va   = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb   = reinterpret_cast<float*>(tb + lay.off_vb);
    const FP24Planes qin{hi_in, lo_in};
    const FP24Planes qout{hi_out, lo_out};
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kBf16Tiles), 1u);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);

    if (has_pwr) {
        dev_detail::v4_bf16_reentry_s1_t12_kernel<true><<<grid, 256, 0, stream>>>(
            qin, P_out, bank.erase0_w_bf16, bank.reentry_down_w_bf16, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        dev_detail::v4_bf16_reentry_s1_t12_kernel<false><<<grid, 256, 0, stream>>>(
            qin, P_out, bank.erase0_w_bf16, bank.reentry_down_w_bf16, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
    if (fused_read && has_pwr) {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<true, true><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else if (fused_read) {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<true, false><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else if (has_pwr) {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<false, true><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<false, false><<<grid, 256, 0, stream>>>(
            qin, P_out, qout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

inline void launch_v4_micro_combine_bf16_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    void* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const float* read_logit1 = nullptr,
    const float* norm_w1 = nullptr,
    float* out1 = nullptr,
    const float* read_logit2 = nullptr,
    const float* norm_w2 = nullptr,
    float* out2 = nullptr,
    float norm_eps = kRmsEps,
    bool seq_reduce = true,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr,
    const uint8_t* d_row_mask = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_in || !hi_inout || !lo_inout || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va   = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb   = reinterpret_cast<float*>(tb + lay.off_vb);
    const FP24Planes q{hi_inout, lo_inout};
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kBf16Tiles), 1u);
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);

    if (has_pwr) {
        dev_detail::v4_bf16_combine_s1_t12_kernel<true><<<grid, 256, 0, stream>>>(
            P_in, q, bank.delta_down_w_bf16, bank.tok0_w_sum_f32, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
    } else {
        dev_detail::v4_bf16_combine_s1_t12_kernel<false><<<grid, 256, 0, stream>>>(
            P_in, q, bank.delta_down_w_bf16, bank.tok0_w_sum_f32, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
    }
    const float* rl2 = fused_dual ? read_logit2 : nullptr;
    const float* nw2 = fused_dual ? norm_w2 : nullptr;
    float* o2 = fused_dual ? out2 : nullptr;
    if (fused_read && fused_dual) {
        if (has_pwr) {
            dev_detail::v4_bf16_combine_s2_t12_kernel<true, true, true, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
        } else {
            dev_detail::v4_bf16_combine_s2_t12_kernel<true, true, false, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
        }
    } else if (fused_read) {
        if (has_pwr) {
            dev_detail::v4_bf16_combine_s2_t12_kernel<true, false, true, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
        } else {
            dev_detail::v4_bf16_combine_s2_t12_kernel<true, false, false, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
        }
    } else {
        if (has_pwr) {
            dev_detail::v4_bf16_combine_s2_t12_kernel<false, false, true, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
        } else {
            dev_detail::v4_bf16_combine_s2_t12_kernel<false, false, false, true><<<grid, 256, 0, stream>>>(
                P_in, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, seq_reduce,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
        }
    }
}

// Fused combine(m=2) + reentry(m=3): eliminates intermediate m=2 FP24 global write/re-read across all 8 pairs.
inline void launch_v4_micro_bf16_combine_and_reentry_fp24(
    const V4MicroBankDevice& bank_m2,
    const V4MicroBankDevice& bank_m3,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    float* P_inout,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    void* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr,
    const uint8_t* d_row_mask = nullptr)
{
    if (!bank_m2.loaded() || !bank_m2.bf16_mode || !bank_m3.loaded() || !bank_m3.bf16_mode ||
        pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0 ||
        !P_inout || !hi_inout || !lo_inout || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va   = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb   = reinterpret_cast<float*>(tb + lay.off_vb);
    const FP24Planes q{hi_inout, lo_inout};
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kBf16Tiles), 1u);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);

    if (has_pwr) {
        dev_detail::v4_bf16_combine_s1_t12_kernel<true><<<grid, 256, 0, stream>>>(
            P_inout, q, bank_m2.delta_down_w_bf16, bank_m2.tok0_w_sum_f32, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
        dev_detail::v4_bf16_combine_s2_t12_kernel<false, false, true, false><<<grid, 256, 0, stream>>>(
            P_inout, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta, bank_m2.delta_up_w_bf16, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, true,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop, d_row_mask);
    } else {
        dev_detail::v4_bf16_combine_s1_t12_kernel<false><<<grid, 256, 0, stream>>>(
            P_inout, q, bank_m2.delta_down_w_bf16, bank_m2.tok0_w_sum_f32, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
        dev_detail::v4_bf16_combine_s2_t12_kernel<false, false, false, false><<<grid, 256, 0, stream>>>(
            P_inout, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta, bank_m2.delta_up_w_bf16, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh, pair_slot, micro_skip_tau, d_skip_flags,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps, true,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
    }
    dev_detail::v4_bf16_combine_epi_reentry_s1_t12_kernel<<<grid, 256, 0, stream>>>(
        P_inout, tmp_norm, tmp_va, tmp_vb, bank_m3.erase0_w_bf16, bank_m3.reentry_down_w_bf16,
        bank_m2.eta, bank_m2.g_tanh, pair_slot, micro_skip_tau, d_skip_flags, tmp_part, d_early_stop, d_row_mask);
    if (fused_read) {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<true, false><<<grid, 256, 0, stream>>>(
            q, P_inout, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m3.erase0_b, bank_m3.reentry_down_b, bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
    } else {
        dev_detail::v4_bf16_reentry_s2_t12_kernel<false, false><<<grid, 256, 0, stream>>>(
            q, P_inout, q, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m3.erase0_b, bank_m3.reentry_down_b, bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop, d_row_mask);
    }
}

// ============================================================================
// Wave-80C launchers (NEFON_V4_W80_FUSED=1, M in [1, 4], grid=12 M-shared)
// ============================================================================

inline void launch_w80_v4_micro_reentry_bf16_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    const uint16_t* hi_in,
    const uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    void* tmp_buf,
    cudaStream_t stream,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs ||
        M < 1 || M > 4 || !hi_in || !lo_in || !P_out || !hi_out || !lo_out || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part   = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm   = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va     = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb     = reinterpret_cast<float*>(tb + lay.off_vb);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);

    if (has_pwr) {
        dev_detail::w80_v4_bf16_reentry_mshared_s1_kernel<true, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, bank.erase0_w_bf16, bank.reentry_down_w_bf16, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, M, d_early_stop);
    } else {
        dev_detail::w80_v4_bf16_reentry_mshared_s1_kernel<false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, bank.erase0_w_bf16, bank.reentry_down_w_bf16, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, M, d_early_stop);
    }
    if (fused_read && has_pwr) {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<true, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, M, read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else if (fused_read) {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<true, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, M, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else if (has_pwr) {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<false, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, M, nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<false, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank.erase0_b, bank.reentry_down_b, bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, M, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

inline void launch_w80_v4_micro_combine_bf16_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    void* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const uint8_t* d_row_mask = nullptr,
    const float* read_logit1 = nullptr,
    const float* norm_w1 = nullptr,
    float* out1 = nullptr,
    const float* read_logit2 = nullptr,
    const float* norm_w2 = nullptr,
    float* out2 = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs ||
        M < 1 || M > 4 || !P_in || !hi_inout || !lo_inout || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part   = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm   = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va     = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb     = reinterpret_cast<float*>(tb + lay.off_vb);
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);

    if (has_pwr) {
        dev_detail::w80_v4_bf16_combine_mshared_s1_kernel<true, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_in, hi_inout, lo_inout, bank.delta_down_w_bf16, bank.tok0_w_sum_f32, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, M, d_early_stop);
    } else {
        dev_detail::w80_v4_bf16_combine_mshared_s1_kernel<false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_in, hi_inout, lo_inout, bank.delta_down_w_bf16, bank.tok0_w_sum_f32, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, M, d_early_stop);
    }
    const float* rl2 = fused_dual ? read_logit2 : nullptr;
    const float* nw2 = fused_dual ? norm_w2 : nullptr;
    float* o2 = fused_dual ? out2 : nullptr;
    if (fused_read && fused_dual) {
        if (has_pwr) {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<true, true, true, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<true, true, false, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else if (fused_read) {
        if (has_pwr) {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<true, false, true, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<true, false, false, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else {
        if (has_pwr) {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<false, false, true, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<false, false, false, true, 4><<<kBf16Tiles, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
                bank.cross_stream, bank.film_gamma, bank.film_beta, bank.delta_up_w_bf16, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot, M,
                micro_skip_tau, d_skip_flags, d_row_mask,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    }
}

inline void launch_w80_v4_micro_bf16_combine_and_reentry_fp24(
    const V4MicroBankDevice& bank_m2,
    const V4MicroBankDevice& bank_m3,
    int pair_slot,
    int M,
    int tmp_cap_rows,
    float* P_inout,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    void* tmp_buf,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const uint8_t* d_row_mask = nullptr,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank_m2.loaded() || !bank_m2.bf16_mode || !bank_m3.loaded() || !bank_m3.bf16_mode ||
        pair_slot < 0 || pair_slot >= kNumL3Pairs || M < 1 || M > 4 ||
        !P_inout || !hi_inout || !lo_inout || !tmp_buf) return;
    const V4Bf16TmpLayout lay = compute_v4_bf16_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    int32_t* tmp_done = reinterpret_cast<int32_t*>(tb + lay.off_done);
    float* tmp_part   = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm   = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_va     = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_vb     = reinterpret_cast<float*>(tb + lay.off_vb);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);

    if (has_pwr) {
        dev_detail::w80_v4_bf16_combine_mshared_s1_kernel<true, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout, bank_m2.delta_down_w_bf16, bank_m2.tok0_w_sum_f32, tmp_part,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, M, d_early_stop);
        dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<false, false, true, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta, bank_m2.delta_up_w_bf16, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh, pair_slot, M,
            micro_skip_tau, d_skip_flags, d_row_mask,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        dev_detail::w80_v4_bf16_combine_mshared_s1_kernel<false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout, bank_m2.delta_down_w_bf16, bank_m2.tok0_w_sum_f32, tmp_part,
            nullptr, nullptr, nullptr, nullptr, 0.0f, M, d_early_stop);
        dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<false, false, false, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta, bank_m2.delta_up_w_bf16, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh, pair_slot, M,
            micro_skip_tau, d_skip_flags, d_row_mask,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
    dev_detail::w80_v4_bf16_combine_epi_reentry_s1_mshared_kernel<4><<<kBf16Tiles, 256, 0, stream>>>(
        P_inout, tmp_norm, tmp_va, tmp_vb, bank_m3.erase0_w_bf16, bank_m3.reentry_down_w_bf16,
        bank_m2.eta, bank_m2.g_tanh, pair_slot, M, micro_skip_tau, d_skip_flags, d_row_mask, tmp_part, d_early_stop);
    if (fused_read) {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<true, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_inout, lo_inout, P_inout, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m3.erase0_b, bank_m3.reentry_down_b, bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot, M, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else {
        dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<false, false, 4><<<kBf16Tiles, 256, 0, stream>>>(
            hi_inout, lo_inout, P_inout, hi_inout, lo_inout, tmp_part, tmp_norm, tmp_va, tmp_vb, tmp_done,
            bank_m3.erase0_b, bank_m3.reentry_down_b, bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot, M, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

// ============================================================================
// Wave-84 Track A (NEFON_V4_W84_FUSED_M4=1): Single-launch BF16 fused per-row
// kernels (grid=M, block=256, ~38 KiB LDS, 0 global tmp_buf round-trip,
// 0 intermediate m=2 FP24 round-trip, 0 cross-CTA atomics/spin-waits,
// raw pointer/scalar signatures -> 0 Arg::Opaque, 0 __device__ globals).
//
// Targets M=4..6 (and valid for any M>=1), keeping full BF16 bank_micro
// (~2.0 MiB) L2-resident while collapsing:
//   - reentry(m=2):          2 launches -> 1 launch (-8 barriers/step)
//   - combine(m=2)+reentry(3)+restore: 5 launches -> 1 launch (-32 barriers/step)
//   - combine(m=3)+restore+dual_read:  4 launches -> 1 launch (-24 barriers/step)
//   - fold_m2_wr(u1+u2):     eliminates 16 wide_res_write_f4 launches (-16 barriers/step)
// Total V4 3x1 M=4 delta: -80 barriers (-88 launches, -104 w/ routed_up fused_reduce).
// ============================================================================

namespace w84_detail {

// Helper: deterministic pairwise warp tree sum matching d_block_sum_f32 over 8 warps.
__device__ __forceinline__ float d_reduce_part8_tree(const float row[8], int nwarps) noexcept {
    const float p0 = (0 < nwarps) ? (row[0] + 0.0f) : 0.0f;
    const float p1 = (1 < nwarps) ? (row[1] + 0.0f) : 0.0f;
    const float p2 = (2 < nwarps) ? (row[2] + 0.0f) : 0.0f;
    const float p3 = (3 < nwarps) ? (row[3] + 0.0f) : 0.0f;
    const float p4 = (4 < nwarps) ? (row[4] + 0.0f) : 0.0f;
    const float p5 = (5 < nwarps) ? (row[5] + 0.0f) : 0.0f;
    const float p6 = (6 < nwarps) ? (row[6] + 0.0f) : 0.0f;
    const float p7 = (7 < nwarps) ? (row[7] + 0.0f) : 0.0f;
    return ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7));
}

template <bool kFusedRead, bool kHasPendingWr>
static __global__ __launch_bounds__(256) void w84_v4_bf16_reentry_single_fp24_kernel(
    const uint16_t* __restrict__ s_in_hi,
    const uint8_t*  __restrict__ s_in_lo,
    float*          __restrict__ P_out,
    uint16_t*       __restrict__ s_out_hi,
    uint8_t*        __restrict__ s_out_lo,
    const uint16_t* __restrict__ erase0_bf16,
    const float*    __restrict__ erase0_b,
    const uint16_t* __restrict__ reentry_down_bf16,
    const float*    __restrict__ reentry_down_b,
    const uint16_t* __restrict__ reentry_up_bf16,
    const uint16_t* __restrict__ erase2_bf16,
    const float*    __restrict__ erase2_b,
    float           g_tanh,
    float           abs_g_tanh,
    int             pair_slot,
    const float*    __restrict__ read_logit,
    const float*    __restrict__ norm_w,
    float*          __restrict__ d_mixed_out,
    float           norm_eps,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    const int32_t*  __restrict__ d_early_stop)
{
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !kHasPendingWr) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const size_t row = static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ float s_r[kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_inv[kNumStreams];
    __shared__ float s_er[kMicroHid];
    __shared__ float s_rd[kMicroRank];
    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float z24[kFlatDim];

    if constexpr (kHasPendingWr) {
        if (tid < kNumStreams) {
            s_wr_w[tid] = 2.0f * dev_detail::d_sigmoid(pending_wl[tid]);
            s_wr_ret[tid] = 1.0f - pending_max_forget * dev_detail::d_sigmoid_neg(pending_retl[tid]);
        }
    }
    if constexpr (kFusedRead) {
        if (!es && tid < kNumStreams) s_r[tid] = dev_detail::d_sigmoid(read_logit[tid]);
    }
    if constexpr (kHasPendingWr || kFusedRead) __syncthreads();

    if (es) {
        if constexpr (kHasPendingWr) {
            for (int d = tid; d < kDim; d += 256) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                const float u = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                    uint16_t h;
                    uint8_t l;
                    pack24(fmaf(unpack24(s_in_hi[off], s_in_lo[off]), s_wr_ret[s], u * s_wr_w[s]), h, l);
                    s_out_hi[off] = h;
                    s_out_lo[off] = l;
                }
            }
        }
        return;
    }

    if constexpr (kHasPendingWr) {
        for (int d = tid; d < kDim; d += 256) {
            const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
            const float u = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                const size_t off = row + static_cast<size_t>(idx);
                const float val = dev_detail::d_round24(
                    fmaf(unpack24(s_in_hi[off], s_in_lo[off]), s_wr_ret[s], u * s_wr_w[s]));
                z24[idx] = val;
                if (P_out != nullptr) P_out[off] = val;
            }
        }
    } else {
        for (int idx = tid; idx < kFlatDim; idx += 256) {
            const size_t off = row + static_cast<size_t>(idx);
            const float val = unpack24(s_in_hi[off], s_in_lo[off]);
            z24[idx] = val;
            if (P_out != nullptr) P_out[off] = val;
        }
    }
    __syncthreads();

    // Stage 1: per-stream RMSNorm scale + BF16 erase0 / reentry_down projections.
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += 256) {
            const float v = z24[base + d];
            sq = fmaf(v, v, sq);
        }
        const float tot = dev_detail::d_block_sum_f32(sq, s_red);
        if (tid == 0) s_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
    }
    __syncthreads();

    {
        float er_acc[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) er_acc[r] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const float inv = s_inv[s];
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int c = base + d;
                const float xn = z24[c] * inv;
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    er_acc[r] = fmaf(bf16_u16_to_f32(erase0_bf16[static_cast<size_t>(r) * kFlatDim + c]), xn, er_acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            const float wsum = dev_detail::d_warp_sum_f32(er_acc[r]);
            if (lane == 0) s_part[r][warp] = wsum;
        }
    }
    {
        float rd_acc[kMicroRank];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) rd_acc[r] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const float inv = s_inv[s];
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int c = base + d;
                const float xn = z24[c] * inv;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) {
                    rd_acc[r] = fmaf(bf16_u16_to_f32(reentry_down_bf16[static_cast<size_t>(r) * kFlatDim + c]), xn, rd_acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            const float wsum = dev_detail::d_warp_sum_f32(rd_acc[r]);
            if (lane == 0) s_part[kMicroHid + r][warp] = wsum;
        }
    }
    __syncthreads();

    if (tid < kMicroHid + kMicroRank) {
        const float sum = d_reduce_part8_tree(s_part[tid], nwarps);
        if (tid < kMicroHid) {
            s_er[tid] = dev_detail::d_silu(sum + erase0_b[static_cast<size_t>(pair_slot) * kMicroHid + tid]);
        } else {
            const int rr = tid - kMicroHid;
            s_rd[rr] = dev_detail::d_silu(sum + reentry_down_b[static_cast<size_t>(pair_slot) * kMicroRank + rr]);
        }
    }
    __syncthreads();

    // Stage 2: RLD clip norms + BF16 reentry_up / erase2 + FP24 pack + optional fused wr_read.
    float cscale[kNumStreams];
    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float b_sq = 0.0f;
        float w_sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += 256) {
            const int idx = base + d;
            const float sb = z24[idx];
            float wr = 0.0f;
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                wr = fmaf(bf16_u16_to_f32(reentry_up_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_rd[r], wr);
            }
            b_sq = fmaf(sb, sb, b_sq);
            w_sq = fmaf(wr, wr, w_sq);
        }
        const float b_norm = fmaxf(sqrtf(dev_detail::d_block_sum_f32(b_sq, s_red)), kRmsEps);
        const float w_norm = fmaxf(sqrtf(dev_detail::d_block_sum_f32(w_sq, s_red)), kRmsEps);
        cscale[s] = fminf(1.0f, (kRldMax * b_norm) / w_norm) * g_tanh;
    }

    if constexpr (kFusedRead) {
        float r1[kNumStreams];
        #pragma unroll
        for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
        float sq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += 256) {
            float v3[kNumStreams];
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                float wr = 0.0f;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) {
                    wr = fmaf(bf16_u16_to_f32(reentry_up_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_rd[r], wr);
                }
                float ea = erase2_b[idx];
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    ea = fmaf(bf16_u16_to_f32(erase2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_er[r], ea);
                }
                const float beta_e = dev_detail::d_sigmoid(ea) * abs_g_tanh;
                const float val = (1.0f - beta_e) * z24[idx] + wr * cscale[s];
                uint16_t h;
                uint8_t l;
                pack24(val, h, l);
                const size_t off = row + static_cast<size_t>(idx);
                s_out_hi[off] = h;
                s_out_lo[off] = l;
                const float rv = unpack24(h, l);
                z24[idx] = rv;
                v3[s] = rv;
            }
            float mix = 0.0f;
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
            sq = fmaf(mix, mix, sq);
        }
        __syncthreads();
        dev_detail::d_fused_read_epilogue(
            [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
            tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
            norm_eps, /*seq_reduce=*/true);
    } else {
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int idx = base + d;
                float wr = 0.0f;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) {
                    wr = fmaf(bf16_u16_to_f32(reentry_up_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_rd[r], wr);
                }
                float ea = erase2_b[idx];
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    ea = fmaf(bf16_u16_to_f32(erase2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_er[r], ea);
                }
                const float beta_e = dev_detail::d_sigmoid(ea) * abs_g_tanh;
                const float val = (1.0f - beta_e) * z24[idx] + wr * cscale[s];
                uint16_t h;
                uint8_t l;
                pack24(val, h, l);
                const size_t off = row + static_cast<size_t>(idx);
                s_out_hi[off] = h;
                s_out_lo[off] = l;
            }
        }
    }
}

template <bool kFusedRead, bool kFusedDual, bool kHasPendingWr>
static __global__ __launch_bounds__(256) void w84_v4_bf16_combine_single_fp24_kernel(
    const float*    __restrict__ P_in,
    uint16_t*       __restrict__ s_cand_hi,
    uint8_t*        __restrict__ s_cand_lo,
    const float*    __restrict__ cross_stream,
    const float*    __restrict__ film_gamma,
    const float*    __restrict__ film_beta,
    const uint16_t* __restrict__ delta_down_bf16,
    const uint16_t* __restrict__ delta_up_bf16,
    const float*    __restrict__ tok0_w_sum_f32,
    const float*    __restrict__ tok0_b,
    const uint16_t* __restrict__ tok2_bf16,
    const float*    __restrict__ tok2_b,
    const float*    __restrict__ eta,
    float           g_tanh,
    int             pair_slot,
    float           micro_skip_tau,
    uint8_t*        __restrict__ d_skip_flags,
    const uint8_t*  __restrict__ d_row_mask,
    const float*    __restrict__ read_logit1,
    const float*    __restrict__ norm_w1,
    float*          __restrict__ out1,
    const float*    __restrict__ read_logit2,
    const float*    __restrict__ norm_w2,
    float*          __restrict__ out2,
    float           norm_eps,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    const int32_t*  __restrict__ d_early_stop)
{
    constexpr bool fused_read = kFusedRead;
    constexpr bool fused_dual = kFusedRead && kFusedDual;
    const bool es = (d_early_stop != nullptr && d_early_stop[0] != 0);
    if (es && !fused_read) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* sp = P_in + row;

    __shared__ float s_dh[kMicroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_part[kMicroRank + kMicroHid][8];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_inv_d[kNumStreams];
    __shared__ float s_inv_p[kNumStreams];
    __shared__ float s_p_norm[kNumStreams];
    __shared__ float s_z_norm[kNumStreams];
    __shared__ float s_r[2 * kNumStreams];
    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ int s_do_skip;
    __shared__ float z24[kFlatDim];

    if constexpr (fused_read) {
        if (tid < kNumStreams) s_r[tid] = dev_detail::d_sigmoid(read_logit1[tid]);
        if constexpr (fused_dual) {
            if (tid < kNumStreams) s_r[kNumStreams + tid] = dev_detail::d_sigmoid(read_logit2[tid]);
        }
    }
    if (!es) {
        if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
        if constexpr (kHasPendingWr) {
            if (tid < kNumStreams) {
                s_wr_w[tid] = 2.0f * dev_detail::d_sigmoid(pending_wl[tid]);
                s_wr_ret[tid] = 1.0f - pending_max_forget * dev_detail::d_sigmoid_neg(pending_retl[tid]);
            }
        }
    }
    __syncthreads();

    if (es) {
        if constexpr (fused_read) {
            float r1[kNumStreams], r2[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = s_r[s];
                r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
            }
            float sq1 = 0.0f, sq2 = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float m1 = 0.0f, m2 = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                    const float v = unpack24(s_cand_hi[off], s_cand_lo[off]);
                    m1 = fmaf(r1[s], v, m1);
                    if constexpr (fused_dual) m2 = fmaf(r2[s], v, m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            dev_detail::d_fused_read_epilogue(
                [&](int s, int d) -> float {
                    const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                    return unpack24(s_cand_hi[off], s_cand_lo[off]);
                },
                tid, m, sq1, sq2, s_red, r1, r2,
                norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                norm_eps, /*seq_reduce=*/true);
        }
        return;
    }

    // Native d_row_mask restore (eliminates standalone v4_restore_halted_rows_fp24_kernel).
    const bool mask_restore = (d_row_mask != nullptr) && (d_row_mask[m] == 0u);
    if (mask_restore) {
        if (d_skip_flags != nullptr && tid == 0) d_skip_flags[m] = 0u;
        if constexpr (fused_read) {
            float r1[kNumStreams], r2[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                r1[s] = s_r[s];
                r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
            }
            float sq1 = 0.0f, sq2 = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float v3[kNumStreams];
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    uint16_t h;
                    uint8_t l;
                    pack24(sp[idx], h, l);
                    s_cand_hi[row + idx] = h;
                    s_cand_lo[row + idx] = l;
                    const float rv = unpack24(h, l);
                    z24[idx] = rv;
                    v3[s] = rv;
                }
                float m1 = 0.0f, m2 = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    m1 = fmaf(r1[s], v3[s], m1);
                    if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
                }
                sq1 = fmaf(m1, m1, sq1);
                if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
            }
            __syncthreads();
            dev_detail::d_fused_read_epilogue(
                [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
                tid, m, sq1, sq2, s_red, r1, r2,
                norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                norm_eps, /*seq_reduce=*/true);
        } else {
            for (int idx = tid; idx < kFlatDim; idx += 256) {
                uint16_t h;
                uint8_t l;
                pack24(sp[idx], h, l);
                s_cand_hi[row + idx] = h;
                s_cand_lo[row + idx] = l;
            }
        }
        return;
    }

    auto load_cand = [&](int s, int d, float u_col) -> float {
        const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
        const float oldv = unpack24(s_cand_hi[off], s_cand_lo[off]);
        if constexpr (kHasPendingWr) return dev_detail::d_round24(fmaf(oldv, s_wr_ret[s], u_col * s_wr_w[s]));
        else return oldv;
    };

    // Stage 1: compute rms scales & BF16 delta_down + FP32 tok0_w_sum projections.
    #pragma unroll 1
    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sd = 0.0f, spq = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += 256) {
            float u_col = 0.0f;
            if constexpr (kHasPendingWr) {
                const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
            }
            const float cv = load_cand(s, d, u_col);
            const float pv = sp[base + d];
            const float dv = cv - pv;
            sd = fmaf(dv, dv, sd);
            spq = fmaf(pv, pv, spq);
        }
        const float td = dev_detail::d_block_sum_f32(sd, s_red);
        const float tp = dev_detail::d_block_sum_f32(spq, s_red);
        if (tid == 0) {
            s_inv_d[s] = rsqrtf(td / float(kDim) + kRmsEps);
            s_inv_p[s] = rsqrtf(tp / float(kDim) + kRmsEps);
            s_p_norm[s] = fmaxf(sqrtf(tp), kRmsEps);
        }
    }
    __syncthreads();

    {
        float d_acc[kMicroRank];
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) d_acc[r] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            const float id = s_inv_d[s];
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float u_col = 0.0f;
                if constexpr (kHasPendingWr) {
                    const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                    u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                }
                const int idx = base + d;
                const float dn = (load_cand(s, d, u_col) - sp[idx]) * id;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) {
                    d_acc[r] = fmaf(bf16_u16_to_f32(delta_down_bf16[static_cast<size_t>(r) * kFlatDim + idx]), dn, d_acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kMicroRank; ++r) {
            const float wsum = dev_detail::d_warp_sum_f32(d_acc[r]);
            if (lane == 0) s_part[r][warp] = wsum;
        }
    }
    {
        float t_acc[kMicroHid];
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) t_acc[r] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            const float ip = s_inv_p[s];
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int idx = base + d;
                const float pn = sp[idx] * ip;
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    t_acc[r] = fmaf(tok0_w_sum_f32[static_cast<size_t>(r) * kFlatDim + idx], pn, t_acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kMicroHid; ++r) {
            const float wsum = dev_detail::d_warp_sum_f32(t_acc[r]);
            if (lane == 0) s_part[kMicroRank + r][warp] = wsum;
        }
    }
    __syncthreads();

    if (tid < kMicroRank + kMicroHid) {
        const float sum = d_reduce_part8_tree(s_part[tid], nwarps);
        if (tid < kMicroRank) {
            s_dh[tid] = dev_detail::d_silu(sum);
        } else {
            const int rr = tid - kMicroRank;
            s_th[rr] = dev_detail::d_silu(sum + tok0_b[static_cast<size_t>(pair_slot) * kMicroHid + rr]);
        }
    }
    __syncthreads();

    // Optional micro-skip check.
    if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
        float local_max_g = 0.0f;
        float local_bad = 0.0f;
        #pragma unroll 1
        for (int idx = tid; idx < kFlatDim; idx += 256) {
            float ta = tok2_b[idx];
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                ta = fmaf(bf16_u16_to_f32(tok2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_th[r], ta);
            }
            const float gt = dev_detail::d_sigmoid(ta);
            if (!isfinite(ta) || !isfinite(gt)) local_bad = 1.0f;
            else local_max_g = fmaxf(local_max_g, gt);
        }
        const float tot_bad = dev_detail::d_block_sum_f32(local_bad, s_red);
        const float blk_max_g = dev_detail::d_block_max_f32(local_max_g, s_red);
        if (tid == 0) {
            const bool do_skip = (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
            s_do_skip = do_skip ? 1 : 0;
            if (d_skip_flags != nullptr) d_skip_flags[m] = do_skip ? 1u : 0u;
        }
        __syncthreads();
        if (s_do_skip != 0) {
            if constexpr (fused_read) {
                float r1[kNumStreams], r2[kNumStreams];
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    r1[s] = s_r[s];
                    r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
                }
                float sq1 = 0.0f, sq2 = 0.0f;
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    float v3[kNumStreams];
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        uint16_t h;
                        uint8_t l;
                        pack24(sp[idx], h, l);
                        s_cand_hi[row + idx] = h;
                        s_cand_lo[row + idx] = l;
                        const float rv = unpack24(h, l);
                        z24[idx] = rv;
                        v3[s] = rv;
                    }
                    float m1 = 0.0f, m2 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kNumStreams; ++s) {
                        m1 = fmaf(r1[s], v3[s], m1);
                        if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
                    }
                    sq1 = fmaf(m1, m1, sq1);
                    if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
                }
                __syncthreads();
                dev_detail::d_fused_read_epilogue(
                    [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
                    tid, m, sq1, sq2, s_red, r1, r2,
                    norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
                    norm_eps, /*seq_reduce=*/true);
            } else {
                for (int idx = tid; idx < kFlatDim; idx += 256) {
                    uint16_t h;
                    uint8_t l;
                    pack24(sp[idx], h, l);
                    s_cand_hi[row + idx] = h;
                    s_cand_lo[row + idx] = l;
                }
            }
            return;
        }
    } else if (d_skip_flags != nullptr && tid == 0) {
        d_skip_flags[m] = 0u;
    }

    // Stage 2 Pass 1: build unclipped z into z24 (LDS) and compute stream z-norms.
    const float* gm = film_gamma + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = film_beta + static_cast<size_t>(pair_slot) * kDim;
    float zsq[kNumStreams] = {0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int d = tid; d < kDim; d += 256) {
        float u_col = 0.0f;
        if constexpr (kHasPendingWr) {
            const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
            u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
        }
        const float dr[3] = {
            load_cand(0, d, u_col) - sp[d],
            load_cand(1, d, u_col) - sp[kDim + d],
            load_cand(2, d, u_col) - sp[2 * kDim + d]
        };
        const float gmd = 1.0f + gm[d];
        const float btd = bt[d];
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int idx = s * kDim + d;
            const float h = dr[s] + s_cs[s * 3 + 0] * dr[0] + s_cs[s * 3 + 1] * dr[1] + s_cs[s * 3 + 2] * dr[2];
            float du = 0.0f;
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                du = fmaf(bf16_u16_to_f32(delta_up_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_dh[r], du);
            }
            const float pv = sp[idx];
            const float zv = h * gmd + btd * (pv * s_inv_p[s]) + du;
            z24[idx] = zv;
            zsq[s] = fmaf(zv, zv, zsq[s]);
        }
    }
    for (int s = 0; s < kNumStreams; ++s) {
        const float ztot = dev_detail::d_block_sum_f32(zsq[s], s_red);
        if (tid == 0) s_z_norm[s] = fmaxf(sqrtf(ztot), kRmsEps);
    }
    __syncthreads();

    const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
    float cscale[kNumStreams];
    #pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        cscale[s] = fminf(1.0f, (kRldMax * s_p_norm[s]) / s_z_norm[s]) * step_scale;
    }

    // Stage 2 Pass 2: BF16 tok2 gate + FP24 pack + optional fused single/dual wr_read.
    if constexpr (fused_read) {
        float r1[kNumStreams], r2[kNumStreams];
        #pragma unroll
        for (int s = 0; s < kNumStreams; ++s) {
            r1[s] = s_r[s];
            r2[s] = fused_dual ? s_r[kNumStreams + s] : 0.0f;
        }
        float sq1 = 0.0f, sq2 = 0.0f;
        #pragma unroll 1
        for (int d = tid; d < kDim; d += 256) {
            float v3[kNumStreams];
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int idx = s * kDim + d;
                float ta = tok2_b[idx];
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    ta = fmaf(bf16_u16_to_f32(tok2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_th[r], ta);
                }
                const float val = sp[idx] + cscale[s] * dev_detail::d_sigmoid(ta) * z24[idx];
                uint16_t h;
                uint8_t l;
                pack24(val, h, l);
                s_cand_hi[row + idx] = h;
                s_cand_lo[row + idx] = l;
                const float rv = unpack24(h, l);
                z24[idx] = rv;
                v3[s] = rv;
            }
            float m1 = 0.0f, m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                m1 = fmaf(r1[s], v3[s], m1);
                if constexpr (fused_dual) m2 = fmaf(r2[s], v3[s], m2);
            }
            sq1 = fmaf(m1, m1, sq1);
            if constexpr (fused_dual) sq2 = fmaf(m2, m2, sq2);
        }
        __syncthreads();
        dev_detail::d_fused_read_epilogue(
            [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
            tid, m, sq1, sq2, s_red, r1, r2,
            norm_w1, out1, fused_dual ? norm_w2 : nullptr, fused_dual ? out2 : nullptr,
            norm_eps, /*seq_reduce=*/true);
    } else {
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int idx = base + d;
                float ta = tok2_b[idx];
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    ta = fmaf(bf16_u16_to_f32(tok2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_th[r], ta);
                }
                const float val = sp[idx] + cscale[s] * dev_detail::d_sigmoid(ta) * z24[idx];
                uint16_t h;
                uint8_t l;
                pack24(val, h, l);
                s_cand_hi[row + idx] = h;
                s_cand_lo[row + idx] = l;
            }
        }
    }
}

// Single-launch BF16 fused combine(m=2) + native d_row_mask + reentry(m=3) + fused wr_read(m=3 GDP_b).
// Eliminates: combine_s1 + combine_s2 + restore_halted_rows + reentry_s1 + reentry_s2 (5 -> 1 launch!),
// intermediate m=2 FP24 global write/re-read, and global tmp_buf round-trips.
template <bool kFusedRead, bool kHasPendingWr>
static __global__ __launch_bounds__(256) void w84_v4_bf16_c2_r3_single_fp24_kernel(
    float*          __restrict__ P_inout,
    uint16_t*       __restrict__ s_inout_hi,
    uint8_t*        __restrict__ s_inout_lo,
    const float*    __restrict__ cross_stream_m2,
    const float*    __restrict__ film_gamma_m2,
    const float*    __restrict__ film_beta_m2,
    const uint16_t* __restrict__ delta_down_m2_bf16,
    const uint16_t* __restrict__ delta_up_m2_bf16,
    const float*    __restrict__ tok0_w_sum_m2_f32,
    const float*    __restrict__ tok0_b_m2,
    const uint16_t* __restrict__ tok2_m2_bf16,
    const float*    __restrict__ tok2_b_m2,
    const float*    __restrict__ eta_m2,
    float           g_tanh_m2,
    const uint16_t* __restrict__ erase0_m3_bf16,
    const float*    __restrict__ erase0_b_m3,
    const uint16_t* __restrict__ reentry_down_m3_bf16,
    const float*    __restrict__ reentry_down_b_m3,
    const uint16_t* __restrict__ reentry_up_m3_bf16,
    const uint16_t* __restrict__ erase2_m3_bf16,
    const float*    __restrict__ erase2_b_m3,
    float           g_tanh_m3,
    float           abs_g_tanh_m3,
    int             pair_slot,
    float           micro_skip_tau,
    uint8_t*        __restrict__ d_skip_flags,
    const uint8_t*  __restrict__ d_row_mask,
    const float*    __restrict__ read_logit,
    const float*    __restrict__ norm_w,
    float*          __restrict__ d_mixed_out,
    float           norm_eps,
    const float*    __restrict__ pending_upd1,
    const float*    __restrict__ pending_upd2,
    const float*    __restrict__ pending_wl,
    const float*    __restrict__ pending_retl,
    float           pending_max_forget,
    const int32_t*  __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    float* sp = P_inout + row;

    __shared__ float s_part[kMicroHid + kMicroRank][8];
    __shared__ float s_red[8];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_inv_a[kNumStreams];
    __shared__ float s_inv_b[kNumStreams];
    __shared__ float s_norm_a[kNumStreams];
    __shared__ float s_norm_b[kNumStreams];
    __shared__ float s_h16[kMicroHid];
    __shared__ float s_h8[kMicroRank];
    __shared__ float s_r[kNumStreams];
    __shared__ float s_wr_w[kNumStreams];
    __shared__ float s_wr_ret[kNumStreams];
    __shared__ int s_do_skip;
    __shared__ float z24[kFlatDim];

    if constexpr (kFusedRead) {
        if (tid < kNumStreams) s_r[tid] = dev_detail::d_sigmoid(read_logit[tid]);
    }
    const bool mask_restore = (d_row_mask != nullptr) && (d_row_mask[m] == 0u);
    if (mask_restore) {
        if (d_skip_flags != nullptr && tid == 0) d_skip_flags[m] = 0u;
        if constexpr (kFusedRead) __syncthreads();
        if constexpr (kFusedRead) {
            float r1[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
            float sq = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float v3[kNumStreams];
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    uint16_t h;
                    uint8_t l;
                    pack24(sp[idx], h, l);
                    s_inout_hi[row + idx] = h;
                    s_inout_lo[row + idx] = l;
                    const float rv = unpack24(h, l);
                    z24[idx] = rv;
                    v3[s] = rv;
                }
                float mix = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
                sq = fmaf(mix, mix, sq);
            }
            __syncthreads();
            dev_detail::d_fused_read_epilogue(
                [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
                tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
                norm_eps, /*seq_reduce=*/true);
        } else {
            for (int idx = tid; idx < kFlatDim; idx += 256) {
                uint16_t h;
                uint8_t l;
                pack24(sp[idx], h, l);
                s_inout_hi[row + idx] = h;
                s_inout_lo[row + idx] = l;
            }
        }
        return;
    }

    // ---- Phase A: combine(m=2) -> keep rounded FP24 result in z24 (LDS) AND P_inout ----
    {
        if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream_m2[tid];
        if constexpr (kHasPendingWr) {
            if (tid < kNumStreams) {
                s_wr_w[tid] = 2.0f * dev_detail::d_sigmoid(pending_wl[tid]);
                s_wr_ret[tid] = 1.0f - pending_max_forget * dev_detail::d_sigmoid_neg(pending_retl[tid]);
            }
        }
        __syncthreads();

        auto load_cand = [&](int s, int d, float u_col) -> float {
            const size_t off = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
            const float oldv = unpack24(s_inout_hi[off], s_inout_lo[off]);
            if constexpr (kHasPendingWr) return dev_detail::d_round24(fmaf(oldv, s_wr_ret[s], u_col * s_wr_w[s]));
            else return oldv;
        };

        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            float sd = 0.0f, spq = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float u_col = 0.0f;
                if constexpr (kHasPendingWr) {
                    const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                    u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                }
                const float cv = load_cand(s, d, u_col);
                const float pv = sp[base + d];
                const float dv = cv - pv;
                sd = fmaf(dv, dv, sd);
                spq = fmaf(pv, pv, spq);
            }
            const float td = dev_detail::d_block_sum_f32(sd, s_red);
            const float tp = dev_detail::d_block_sum_f32(spq, s_red);
            if (tid == 0) {
                s_inv_a[s] = rsqrtf(td / float(kDim) + kRmsEps);
                s_inv_b[s] = rsqrtf(tp / float(kDim) + kRmsEps);
                s_norm_a[s] = fmaxf(sqrtf(tp), kRmsEps);
            }
        }
        __syncthreads();

        {
            float d_acc[kMicroRank];
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) d_acc[r] = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int base = s * kDim;
                const float id = s_inv_a[s];
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    float u_col = 0.0f;
                    if constexpr (kHasPendingWr) {
                        const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                        u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                    }
                    const int idx = base + d;
                    const float dn = (load_cand(s, d, u_col) - sp[idx]) * id;
                    #pragma unroll
                    for (int r = 0; r < kMicroRank; ++r) {
                        d_acc[r] = fmaf(bf16_u16_to_f32(delta_down_m2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), dn, d_acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                const float wsum = dev_detail::d_warp_sum_f32(d_acc[r]);
                if (lane == 0) s_part[r][warp] = wsum;
            }
        }
        {
            float t_acc[kMicroHid];
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) t_acc[r] = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int base = s * kDim;
                const float ip = s_inv_b[s];
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    const int idx = base + d;
                    const float pn = sp[idx] * ip;
                    #pragma unroll
                    for (int r = 0; r < kMicroHid; ++r) {
                        t_acc[r] = fmaf(tok0_w_sum_m2_f32[static_cast<size_t>(r) * kFlatDim + idx], pn, t_acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                const float wsum = dev_detail::d_warp_sum_f32(t_acc[r]);
                if (lane == 0) s_part[kMicroRank + r][warp] = wsum;
            }
        }
        __syncthreads();

        if (tid < kMicroRank + kMicroHid) {
            const float sum = d_reduce_part8_tree(s_part[tid], nwarps);
            if (tid < kMicroRank) {
                s_h8[tid] = dev_detail::d_silu(sum);
            } else {
                const int rr = tid - kMicroRank;
                s_h16[rr] = dev_detail::d_silu(sum + tok0_b_m2[static_cast<size_t>(pair_slot) * kMicroHid + rr]);
            }
        }
        __syncthreads();

        bool do_skip = false;
        if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
            float local_max_g = 0.0f;
            float local_bad = 0.0f;
            #pragma unroll 1
            for (int idx = tid; idx < kFlatDim; idx += 256) {
                float ta = tok2_b_m2[idx];
                #pragma unroll
                for (int r = 0; r < kMicroHid; ++r) {
                    ta = fmaf(bf16_u16_to_f32(tok2_m2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h16[r], ta);
                }
                const float gt = dev_detail::d_sigmoid(ta);
                if (!isfinite(ta) || !isfinite(gt)) local_bad = 1.0f;
                else local_max_g = fmaxf(local_max_g, gt);
            }
            const float tot_bad = dev_detail::d_block_sum_f32(local_bad, s_red);
            const float blk_max_g = dev_detail::d_block_max_f32(local_max_g, s_red);
            if (tid == 0) {
                const bool sk = (tot_bad == 0.0f) && skip_at(blk_max_g, micro_skip_tau);
                s_do_skip = sk ? 1 : 0;
                if (d_skip_flags != nullptr) d_skip_flags[m] = sk ? 1u : 0u;
            }
            __syncthreads();
            do_skip = (s_do_skip != 0);
        } else if (d_skip_flags != nullptr && tid == 0) {
            d_skip_flags[m] = 0u;
        }

        if (do_skip) {
            #pragma unroll 1
            for (int idx = tid; idx < kFlatDim; idx += 256) {
                const float v24 = dev_detail::d_round24(sp[idx]);
                z24[idx] = v24;
                sp[idx] = v24;
            }
        } else {
            const float* gm = film_gamma_m2 + static_cast<size_t>(pair_slot) * kDim;
            const float* bt = film_beta_m2 + static_cast<size_t>(pair_slot) * kDim;
            float zsq[kNumStreams] = {0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float u_col = 0.0f;
                if constexpr (kHasPendingWr) {
                    const size_t uoff = static_cast<size_t>(m) * kDim + static_cast<size_t>(d);
                    u_col = pending_upd1[uoff] + (pending_upd2 != nullptr ? pending_upd2[uoff] : 0.0f);
                }
                const float dr[3] = {
                    load_cand(0, d, u_col) - sp[d],
                    load_cand(1, d, u_col) - sp[kDim + d],
                    load_cand(2, d, u_col) - sp[2 * kDim + d]
                };
                const float gmd = 1.0f + gm[d];
                const float btd = bt[d];
                #pragma unroll 1
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    const float h = dr[s] + s_cs[s * 3 + 0] * dr[0] + s_cs[s * 3 + 1] * dr[1] + s_cs[s * 3 + 2] * dr[2];
                    float du = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < kMicroRank; ++r) {
                        du = fmaf(bf16_u16_to_f32(delta_up_m2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h8[r], du);
                    }
                    const float pv = sp[idx];
                    const float zv = h * gmd + btd * (pv * s_inv_b[s]) + du;
                    z24[idx] = zv;
                    zsq[s] = fmaf(zv, zv, zsq[s]);
                }
            }
            for (int s = 0; s < kNumStreams; ++s) {
                const float ztot = dev_detail::d_block_sum_f32(zsq[s], s_red);
                if (tid == 0) s_norm_b[s] = fmaxf(sqrtf(ztot), kRmsEps);
            }
            __syncthreads();

            const float step_scale = kAlphaStep * eta_m2[pair_slot] * g_tanh_m2;
            float cscale[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                cscale[s] = fminf(1.0f, (kRldMax * s_norm_a[s]) / s_norm_b[s]) * step_scale;
            }
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int base = s * kDim;
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    const int idx = base + d;
                    float ta = tok2_b_m2[idx];
                    #pragma unroll
                    for (int r = 0; r < kMicroHid; ++r) {
                        ta = fmaf(bf16_u16_to_f32(tok2_m2_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h16[r], ta);
                    }
                    const float v24 = dev_detail::d_round24(sp[idx] + cscale[s] * dev_detail::d_sigmoid(ta) * z24[idx]);
                    z24[idx] = v24;
                    sp[idx] = v24;
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase B: reentry(m=3) reading exact FP24 m=2 output directly from z24 (LDS) ----
    {
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            float sq = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const float v = z24[base + d];
                sq = fmaf(v, v, sq);
            }
            const float tot = dev_detail::d_block_sum_f32(sq, s_red);
            if (tid == 0) s_inv_a[s] = rsqrtf(tot / float(kDim) + kRmsEps);
        }
        __syncthreads();

        {
            float er_acc[kMicroHid];
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) er_acc[r] = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const float inv = s_inv_a[s];
                const int base = s * kDim;
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    const int c = base + d;
                    const float xn = z24[c] * inv;
                    #pragma unroll
                    for (int r = 0; r < kMicroHid; ++r) {
                        er_acc[r] = fmaf(bf16_u16_to_f32(erase0_m3_bf16[static_cast<size_t>(r) * kFlatDim + c]), xn, er_acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kMicroHid; ++r) {
                const float wsum = dev_detail::d_warp_sum_f32(er_acc[r]);
                if (lane == 0) s_part[r][warp] = wsum;
            }
        }
        {
            float rd_acc[kMicroRank];
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) rd_acc[r] = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const float inv = s_inv_a[s];
                const int base = s * kDim;
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    const int c = base + d;
                    const float xn = z24[c] * inv;
                    #pragma unroll
                    for (int r = 0; r < kMicroRank; ++r) {
                        rd_acc[r] = fmaf(bf16_u16_to_f32(reentry_down_m3_bf16[static_cast<size_t>(r) * kFlatDim + c]), xn, rd_acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kMicroRank; ++r) {
                const float wsum = dev_detail::d_warp_sum_f32(rd_acc[r]);
                if (lane == 0) s_part[kMicroHid + r][warp] = wsum;
            }
        }
        __syncthreads();

        if (tid < kMicroHid + kMicroRank) {
            const float sum = d_reduce_part8_tree(s_part[tid], nwarps);
            if (tid < kMicroHid) {
                s_h16[tid] = dev_detail::d_silu(sum + erase0_b_m3[static_cast<size_t>(pair_slot) * kMicroHid + tid]);
            } else {
                const int rr = tid - kMicroHid;
                s_h8[rr] = dev_detail::d_silu(sum + reentry_down_b_m3[static_cast<size_t>(pair_slot) * kMicroRank + rr]);
            }
        }
        __syncthreads();

        float cscale[kNumStreams];
        #pragma unroll 1
        for (int s = 0; s < kNumStreams; ++s) {
            const int base = s * kDim;
            float b_sq = 0.0f, w_sq = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                const int idx = base + d;
                const float sb = z24[idx];
                float wr = 0.0f;
                #pragma unroll
                for (int r = 0; r < kMicroRank; ++r) {
                    wr = fmaf(bf16_u16_to_f32(reentry_up_m3_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h8[r], wr);
                }
                b_sq = fmaf(sb, sb, b_sq);
                w_sq = fmaf(wr, wr, w_sq);
            }
            const float b_norm = fmaxf(sqrtf(dev_detail::d_block_sum_f32(b_sq, s_red)), kRmsEps);
            const float w_norm = fmaxf(sqrtf(dev_detail::d_block_sum_f32(w_sq, s_red)), kRmsEps);
            cscale[s] = fminf(1.0f, (kRldMax * b_norm) / w_norm) * g_tanh_m3;
        }

        if constexpr (kFusedRead) {
            float r1[kNumStreams];
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) r1[s] = s_r[s];
            float sq = 0.0f;
            #pragma unroll 1
            for (int d = tid; d < kDim; d += 256) {
                float v3[kNumStreams];
                #pragma unroll 1
                for (int s = 0; s < kNumStreams; ++s) {
                    const int idx = s * kDim + d;
                    float wr = 0.0f;
                    #pragma unroll 1
                    for (int r = 0; r < kMicroRank; ++r) {
                        wr = fmaf(bf16_u16_to_f32(reentry_up_m3_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h8[r], wr);
                    }
                    float ea = erase2_b_m3[idx];
                    #pragma unroll 1
                    for (int r = 0; r < kMicroHid; ++r) {
                        ea = fmaf(bf16_u16_to_f32(erase2_m3_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h16[r], ea);
                    }
                    const float beta_e = dev_detail::d_sigmoid(ea) * abs_g_tanh_m3;
                    const float val = (1.0f - beta_e) * z24[idx] + wr * cscale[s];
                    uint16_t h;
                    uint8_t l;
                    pack24(val, h, l);
                    s_inout_hi[row + idx] = h;
                    s_inout_lo[row + idx] = l;
                    const float rv = unpack24(h, l);
                    z24[idx] = rv;
                    v3[s] = rv;
                }
                float mix = 0.0f;
                #pragma unroll
                for (int s = 0; s < kNumStreams; ++s) mix = fmaf(r1[s], v3[s], mix);
                sq = fmaf(mix, mix, sq);
            }
            __syncthreads();
            dev_detail::d_fused_read_epilogue(
                [&](int s, int d) -> float { return z24[static_cast<size_t>(s) * kDim + d]; },
                tid, m, sq, 0.0f, s_red, r1, nullptr, norm_w, d_mixed_out, nullptr, nullptr,
                norm_eps, /*seq_reduce=*/true);
        } else {
            #pragma unroll 1
            for (int s = 0; s < kNumStreams; ++s) {
                const int base = s * kDim;
                #pragma unroll 1
                for (int d = tid; d < kDim; d += 256) {
                    const int idx = base + d;
                    float wr = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < kMicroRank; ++r) {
                        wr = fmaf(bf16_u16_to_f32(reentry_up_m3_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h8[r], wr);
                    }
                    float ea = erase2_b_m3[idx];
                    #pragma unroll
                    for (int r = 0; r < kMicroHid; ++r) {
                        ea = fmaf(bf16_u16_to_f32(erase2_m3_bf16[static_cast<size_t>(r) * kFlatDim + idx]), s_h16[r], ea);
                    }
                    const float beta_e = dev_detail::d_sigmoid(ea) * abs_g_tanh_m3;
                    const float val = (1.0f - beta_e) * z24[idx] + wr * cscale[s];
                    uint16_t h;
                    uint8_t l;
                    pack24(val, h, l);
                    s_inout_hi[row + idx] = h;
                    s_inout_lo[row + idx] = l;
                }
            }
        }
    }
}

} // namespace w84_detail

// Wave-84 Track A launchers (NEFON_V4_W84_FUSED_M4=1, single launch per boundary, M>=1).
inline void launch_w84_v4_micro_reentry_bf16_single_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const uint16_t* hi_in,
    const uint8_t* lo_in,
    float* P_out,
    uint16_t* hi_out,
    uint8_t* lo_out,
    cudaStream_t stream,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs ||
        M < 1 || !hi_in || !lo_in || !P_out || !hi_out || !lo_out) return;
    const unsigned grid = static_cast<unsigned>(M);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    if (fused_read && has_pwr) {
        w84_detail::w84_v4_bf16_reentry_single_fp24_kernel<true, true><<<grid, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out,
            bank.erase0_w_bf16, bank.erase0_b, bank.reentry_down_w_bf16, bank.reentry_down_b,
            bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else if (fused_read) {
        w84_detail::w84_v4_bf16_reentry_single_fp24_kernel<true, false><<<grid, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out,
            bank.erase0_w_bf16, bank.erase0_b, bank.reentry_down_w_bf16, bank.reentry_down_b,
            bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else if (has_pwr) {
        w84_detail::w84_v4_bf16_reentry_single_fp24_kernel<false, true><<<grid, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out,
            bank.erase0_w_bf16, bank.erase0_b, bank.reentry_down_w_bf16, bank.reentry_down_b,
            bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        w84_detail::w84_v4_bf16_reentry_single_fp24_kernel<false, false><<<grid, 256, 0, stream>>>(
            hi_in, lo_in, P_out, hi_out, lo_out,
            bank.erase0_w_bf16, bank.erase0_b, bank.reentry_down_w_bf16, bank.reentry_down_b,
            bank.reentry_up_w_bf16, bank.erase2_w_bf16, bank.erase2_b,
            bank.g_tanh, bank.abs_g_tanh, pair_slot, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

inline void launch_w84_v4_micro_combine_bf16_single_fp24(
    const V4MicroBankDevice& bank,
    int pair_slot,
    int M,
    const float* P_in,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const uint8_t* d_row_mask = nullptr,
    const float* read_logit1 = nullptr,
    const float* norm_w1 = nullptr,
    float* out1 = nullptr,
    const float* read_logit2 = nullptr,
    const float* norm_w2 = nullptr,
    float* out2 = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank.loaded() || !bank.bf16_mode || pair_slot < 0 || pair_slot >= kNumL3Pairs ||
        M < 1 || !P_in || !hi_inout || !lo_inout) return;
    const unsigned grid = static_cast<unsigned>(M);
    const bool fused_read = (read_logit1 != nullptr && out1 != nullptr);
    const bool fused_dual = fused_read && (read_logit2 != nullptr && out2 != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    const float* rl2 = fused_dual ? read_logit2 : nullptr;
    const float* nw2 = fused_dual ? norm_w2 : nullptr;
    float* o2 = fused_dual ? out2 : nullptr;
    if (fused_read && fused_dual) {
        if (has_pwr) {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<true, true, true><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<true, true, false><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, rl2, nw2, o2, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else if (fused_read) {
        if (has_pwr) {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<true, false, true><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<true, false, false><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                read_logit1, norm_w1, out1, nullptr, nullptr, nullptr, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    } else {
        if (has_pwr) {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
                pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
        } else {
            w84_detail::w84_v4_bf16_combine_single_fp24_kernel<false, false, false><<<grid, 256, 0, stream>>>(
                P_in, hi_inout, lo_inout, bank.cross_stream, bank.film_gamma, bank.film_beta,
                bank.delta_down_w_bf16, bank.delta_up_w_bf16, bank.tok0_w_sum_f32, bank.tok0_b,
                bank.tok2_w_bf16, bank.tok2_b, bank.eta, bank.g_tanh, pair_slot,
                micro_skip_tau, d_skip_flags, d_row_mask,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, norm_eps,
                nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
        }
    }
}

inline void launch_w84_v4_micro_bf16_c2_r3_single_fp24(
    const V4MicroBankDevice& bank_m2,
    const V4MicroBankDevice& bank_m3,
    int pair_slot,
    int M,
    float* P_inout,
    uint16_t* hi_inout,
    uint8_t* lo_inout,
    cudaStream_t stream,
    float micro_skip_tau = 0.0f,
    uint8_t* d_skip_flags = nullptr,
    const uint8_t* d_row_mask = nullptr,
    const float* read_logit = nullptr,
    const float* norm_w = nullptr,
    float* d_mixed_out = nullptr,
    float norm_eps = kRmsEps,
    const float* pending_upd1 = nullptr,
    const float* pending_upd2 = nullptr,
    const float* pending_wl = nullptr,
    const float* pending_retl = nullptr,
    float pending_max_forget = 0.0f,
    const int32_t* d_early_stop = nullptr)
{
    if (!bank_m2.loaded() || !bank_m2.bf16_mode || !bank_m3.loaded() || !bank_m3.bf16_mode ||
        pair_slot < 0 || pair_slot >= kNumL3Pairs || M < 1 || !P_inout || !hi_inout || !lo_inout) return;
    const unsigned grid = static_cast<unsigned>(M);
    const bool fused_read = (read_logit != nullptr && d_mixed_out != nullptr);
    const bool has_pwr = (pending_upd1 != nullptr && pending_wl != nullptr && pending_retl != nullptr);
    if (fused_read && has_pwr) {
        w84_detail::w84_v4_bf16_c2_r3_single_fp24_kernel<true, true><<<grid, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta,
            bank_m2.delta_down_w_bf16, bank_m2.delta_up_w_bf16, bank_m2.tok0_w_sum_f32, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh,
            bank_m3.erase0_w_bf16, bank_m3.erase0_b, bank_m3.reentry_down_w_bf16, bank_m3.reentry_down_b,
            bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot,
            micro_skip_tau, d_skip_flags, d_row_mask, read_logit, norm_w, d_mixed_out, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else if (fused_read) {
        w84_detail::w84_v4_bf16_c2_r3_single_fp24_kernel<true, false><<<grid, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta,
            bank_m2.delta_down_w_bf16, bank_m2.delta_up_w_bf16, bank_m2.tok0_w_sum_f32, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh,
            bank_m3.erase0_w_bf16, bank_m3.erase0_b, bank_m3.reentry_down_w_bf16, bank_m3.reentry_down_b,
            bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot,
            micro_skip_tau, d_skip_flags, d_row_mask, read_logit, norm_w, d_mixed_out, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    } else if (has_pwr) {
        w84_detail::w84_v4_bf16_c2_r3_single_fp24_kernel<false, true><<<grid, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta,
            bank_m2.delta_down_w_bf16, bank_m2.delta_up_w_bf16, bank_m2.tok0_w_sum_f32, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh,
            bank_m3.erase0_w_bf16, bank_m3.erase0_b, bank_m3.reentry_down_w_bf16, bank_m3.reentry_down_b,
            bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot,
            micro_skip_tau, d_skip_flags, d_row_mask, nullptr, nullptr, nullptr, norm_eps,
            pending_upd1, pending_upd2, pending_wl, pending_retl, pending_max_forget, d_early_stop);
    } else {
        w84_detail::w84_v4_bf16_c2_r3_single_fp24_kernel<false, false><<<grid, 256, 0, stream>>>(
            P_inout, hi_inout, lo_inout,
            bank_m2.cross_stream, bank_m2.film_gamma, bank_m2.film_beta,
            bank_m2.delta_down_w_bf16, bank_m2.delta_up_w_bf16, bank_m2.tok0_w_sum_f32, bank_m2.tok0_b,
            bank_m2.tok2_w_bf16, bank_m2.tok2_b, bank_m2.eta, bank_m2.g_tanh,
            bank_m3.erase0_w_bf16, bank_m3.erase0_b, bank_m3.reentry_down_w_bf16, bank_m3.reentry_down_b,
            bank_m3.reentry_up_w_bf16, bank_m3.erase2_w_bf16, bank_m3.erase2_b,
            bank_m3.g_tanh, bank_m3.abs_g_tanh, pair_slot,
            micro_skip_tau, d_skip_flags, d_row_mask, nullptr, nullptr, nullptr, norm_eps,
            nullptr, nullptr, nullptr, nullptr, 0.0f, d_early_stop);
    }
}

#endif // __HIPCC__ || __CUDACC__

// ============================================================================
// Wave-77 F4C: Device upload & 48-CTA (dim3(M, 12), 256) zero-spill FP24
// macro-pass kernels (`bank_p2` r=2, `bank_ref` r=3..4). All kernel signatures
// use raw pointers/scalars exclusively (0 Arg::Opaque, 0 __device__ globals).
// ============================================================================

#if defined(__HIPCC__) || defined(__CUDACC__)

inline bool upload_v4_macro_bank(
    const V4MacroBankHost& h,
    int pass_r,
    V4MacroBankDevice& d,
    cudaStream_t stream,
    std::string* err = nullptr)
{
    d.release();
    if (!h.loaded) {
        if (err) *err = "V4MacroBankHost is not loaded";
        return false;
    }
    V4MacroPassConsts pc{};
    if (!prefold_macro_pass(h, pass_r, pc)) {
        if (err) *err = "prefold_macro_pass failed for pass_r=" + std::to_string(pass_r);
        return false;
    }
    auto transpose_f32 = [](const std::vector<float>& src, int rows, int cols, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                dst[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                    src[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
            }
        }
    };
    std::vector<float> er2_t, ru_t, du_t, tk2_t;
    transpose_f32(h.erase2_w,     kFlatDim, kMacroHid,  er2_t);
    transpose_f32(h.reentry_up_w, kFlatDim, kMacroRank, ru_t);
    transpose_f32(h.delta_up_w,   kFlatDim, kMacroRank, du_t);
    transpose_f32(h.tok2_w,       kFlatDim, kMicroHid,  tk2_t);

    auto al = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    size_t off = 0;
    auto take_f32 = [&](size_t elems) -> size_t {
        const size_t cur = off;
        off += al(elems * sizeof(float));
        return cur;
    };
    const size_t o_er0_w = take_f32(h.erase0_w.size());
    const size_t o_er0_b = take_f32(pc.erase0_b_folded.size());
    const size_t o_er2_w = take_f32(er2_t.size());
    const size_t o_er2_b = take_f32(h.erase2_b.size());
    const size_t o_rd_w  = take_f32(h.reentry_down_w.size());
    const size_t o_rd_b  = take_f32(pc.reentry_down_b_folded.size());
    const size_t o_ru_w  = take_f32(ru_t.size());
    const size_t o_dd_w  = take_f32(h.delta_down_w.size());
    const size_t o_du_w  = take_f32(du_t.size());
    const size_t o_t0_w  = take_f32(h.tok0_w.size());
    const size_t o_t0_b  = take_f32(pc.tok0_b_folded.size());
    const size_t o_t2_w  = take_f32(tk2_t.size());
    const size_t o_t2_b  = take_f32(h.tok2_b.size());
    const size_t o_fg    = take_f32(pc.film_gamma.size());
    const size_t o_fb    = take_f32(pc.film_beta.size());
    const size_t o_cs    = take_f32(h.cross_stream.size());

    std::vector<uint8_t> staging(off, 0u);
    auto put_f32 = [&](size_t dst_off, const float* src, size_t elems) {
        std::memcpy(staging.data() + dst_off, src, elems * sizeof(float));
    };
    put_f32(o_er0_w, h.erase0_w.data(), h.erase0_w.size());
    put_f32(o_er0_b, pc.erase0_b_folded.data(), pc.erase0_b_folded.size());
    put_f32(o_er2_w, er2_t.data(), er2_t.size());
    put_f32(o_er2_b, h.erase2_b.data(), h.erase2_b.size());
    put_f32(o_rd_w,  h.reentry_down_w.data(), h.reentry_down_w.size());
    put_f32(o_rd_b,  pc.reentry_down_b_folded.data(), pc.reentry_down_b_folded.size());
    put_f32(o_ru_w,  ru_t.data(), ru_t.size());
    put_f32(o_dd_w,  h.delta_down_w.data(), h.delta_down_w.size());
    put_f32(o_du_w,  du_t.data(), du_t.size());
    put_f32(o_t0_w,  h.tok0_w.data(), h.tok0_w.size());
    put_f32(o_t0_b,  pc.tok0_b_folded.data(), pc.tok0_b_folded.size());
    put_f32(o_t2_w,  tk2_t.data(), tk2_t.size());
    put_f32(o_t2_b,  h.tok2_b.data(), h.tok2_b.size());
    put_f32(o_fg,    pc.film_gamma.data(), pc.film_gamma.size());
    put_f32(o_fb,    pc.film_beta.data(), pc.film_beta.size());
    put_f32(o_cs,    h.cross_stream.data(), h.cross_stream.size());

    void* dev = nullptr;
    if (cudaMalloc(&dev, off) != cudaSuccess || dev == nullptr) {
        if (err) *err = "cudaMalloc failed for V4MacroBankDevice";
        return false;
    }
    if (cudaMemcpyAsync(dev, staging.data(), off, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaFree(dev);
        if (err) *err = "cudaMemcpy failed for V4MacroBankDevice";
        return false;
    }
    uint8_t* b = static_cast<uint8_t*>(dev);
    auto ptr = [&](size_t ofs) noexcept -> const float* { return reinterpret_cast<const float*>(b + ofs); };
    d.base           = dev;
    d.bytes          = off;
    d.erase0_w       = ptr(o_er0_w);
    d.erase0_b       = ptr(o_er0_b);
    d.erase2_w_t     = ptr(o_er2_w);
    d.erase2_b       = ptr(o_er2_b);
    d.reentry_down_w = ptr(o_rd_w);
    d.reentry_down_b = ptr(o_rd_b);
    d.reentry_up_w_t = ptr(o_ru_w);
    d.delta_down_w   = ptr(o_dd_w);
    d.delta_up_w_t   = ptr(o_du_w);
    d.tok0_w         = ptr(o_t0_w);
    d.tok0_b         = ptr(o_t0_b);
    d.tok2_w_t       = ptr(o_t2_w);
    d.tok2_b         = ptr(o_t2_b);
    d.film_gamma     = ptr(o_fg);
    d.film_beta      = ptr(o_fb);
    d.cross_stream   = ptr(o_cs);
    d.beta_anchor    = h.beta_anchor;
    const detail::MacroRescueScalars rs = detail::macro_rescue_scalars(h); // Wave-82 P0
    d.combine_anchor = rs.combine_anchor;
    d.erase_gate     = rs.erase_gate;
    d.wr_gate        = rs.wr_gate;
    d.alpha_step     = h.alpha_step;
    d.eta            = pc.eta;
    d.g_tanh         = h.g_tanh;
    d.abs_g_tanh     = h.abs_g_tanh;
    d.pass_r         = pass_r;
    return true;
}

namespace dev_detail {

__device__ __forceinline__ float macro_cta_sum_256(float v, float* s_wsum) noexcept {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_wsum[lane] : 0.0f;
        t += __shfl_down_sync(0xffffffffu, t, 4);
        t += __shfl_down_sync(0xffffffffu, t, 2);
        t += __shfl_down_sync(0xffffffffu, t, 1);
        if (lane == 0) s_wsum[0] = t;
    }
    __syncthreads();
    const float res = s_wsum[0];
    __syncthreads();
    return res;
}

// Snapshot FP24 wide residual streams -> FP32 [M, 9216].
static __global__ __launch_bounds__(256) void v4_macro_snapshot_fp24_to_f32_kernel(
    const uint16_t* __restrict__ hi_in,
    const uint8_t* __restrict__ lo_in,
    float* __restrict__ out_f32,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int col = t * kMacroTileCols + static_cast<int>(threadIdx.x);
    const size_t row = static_cast<size_t>(m) * kFlatDim;
#pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const size_t idx = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        out_f32[idx] = unpack24(hi_in[idx], lo_in[idx]);
    }
}

// Macro reentry Stage 1 (grid: dim3(M, 12), block: 256).
// tmp_part layout per (m, tile): [ss_sc(3), er(3*32=96), rd(3*16=48)] = 147 floats <= 160.
static __global__ __launch_bounds__(256) void v4_macro_reentry_s1_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ erase0_w,
    const float* __restrict__ reentry_down_w,
    float* __restrict__ tmp_part,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    float* part = tmp_part + (static_cast<size_t>(m) * kMacroTiles + static_cast<size_t>(t)) * kMacroPartStride;
    __shared__ float s_wsum[8];

    for (int s = 0; s < kNumStreams; ++s) {
        const size_t fidx = static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float v = s_cur[row + fidx];
        const float ss = macro_cta_sum_256(v * v, s_wsum);
        if (tid == 0) part[s] = ss;
        for (int r = 0; r < kMacroHid; ++r) {
            const float prod = erase0_w[static_cast<size_t>(r) * kFlatDim + fidx] * v;
            const float ps = macro_cta_sum_256(prod, s_wsum);
            if (tid == 0) part[3 + s * kMacroHid + r] = ps;
        }
        for (int r = 0; r < kMacroRank; ++r) {
            const float prod = reentry_down_w[static_cast<size_t>(r) * kFlatDim + fidx] * v;
            const float ps = macro_cta_sum_256(prod, s_wsum);
            if (tid == 0) part[3 + 3 * kMacroHid + s * kMacroRank + r] = ps;
        }
    }
}

// Macro reentry Stage 2 (grid: dim3(M, 12), block: 256).
static __global__ __launch_bounds__(256) void v4_macro_reentry_s2_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ x_entry,
    const float* __restrict__ tmp_part,
    const float* __restrict__ erase0_b,
    const float* __restrict__ reentry_down_b,
    const float* __restrict__ reentry_up_w_t,
    const float* __restrict__ erase2_w_t,
    const float* __restrict__ erase2_b,
    float* __restrict__ tmp_wr,
    float* __restrict__ tmp_beta,
    float* __restrict__ tmp_norm,
    float beta_anchor,
    float abs_g_tanh,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* part_m = tmp_part + static_cast<size_t>(m) * kMacroTiles * kMacroPartStride;
    float* norm_t = tmp_norm + (static_cast<size_t>(m) * kMacroTiles + static_cast<size_t>(t)) * kMacroNormStride;
    __shared__ float s_inv[kNumStreams];
    __shared__ float s_er[kMacroHid];
    __shared__ float s_rd[kMacroRank];
    __shared__ float s_wsum[8];

    if (tid < kNumStreams) {
        float ss = 0.0f;
        for (int tt = 0; tt < kMacroTiles; ++tt) {
            ss += part_m[static_cast<size_t>(tt) * kMacroPartStride + tid];
        }
        s_inv[tid] = rsqrtf(ss / static_cast<float>(kDim) + kRmsEps);
    }
    __syncthreads();
    if (tid < kMacroHid) {
        float acc = erase0_b[tid];
        for (int s = 0; s < kNumStreams; ++s) {
            float ps = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) {
                ps += part_m[static_cast<size_t>(tt) * kMacroPartStride + 3 + s * kMacroHid + tid];
            }
            acc += ps * s_inv[s];
        }
        s_er[tid] = d_silu(acc);
    }
    if (tid >= kMacroHid && tid < kMacroHid + kMacroRank) {
        const int r = tid - kMacroHid;
        float acc = reentry_down_b[r];
        for (int s = 0; s < kNumStreams; ++s) {
            float ps = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) {
                ps += part_m[static_cast<size_t>(tt) * kMacroPartStride + 3 + 3 * kMacroHid + s * kMacroRank + r];
            }
            acc += ps * s_inv[s];
        }
        s_rd[r] = d_silu(acc);
    }
    __syncthreads();

    for (int s = 0; s < kNumStreams; ++s) {
        const size_t fidx = static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float sc = s_cur[row + fidx];
        const float xe = x_entry[row + fidx];
        const float sb = (beta_anchor > 0.0f) ? ((1.0f - beta_anchor) * sc + beta_anchor * xe) : sc;
        float wr = 0.0f;
        for (int r = 0; r < kMacroRank; ++r) {
            wr += reentry_up_w_t[static_cast<size_t>(r) * kFlatDim + fidx] * s_rd[r];
        }
        float ea = erase2_b[fidx];
        for (int r = 0; r < kMacroHid; ++r) {
            ea += erase2_w_t[static_cast<size_t>(r) * kFlatDim + fidx] * s_er[r];
        }
        tmp_wr[row + fidx] = wr;
        tmp_beta[row + fidx] = d_sigmoid(ea) * abs_g_tanh;
        const float n_wr = macro_cta_sum_256(wr * wr, s_wsum);
        const float n_sb = macro_cta_sum_256(sb * sb, s_wsum);
        if (tid == 0) {
            norm_t[s] = n_wr;
            norm_t[kNumStreams + s] = n_sb;
        }
    }
}

// Macro reentry Stage 3 (grid: dim3(M, 12), block: 256): exact RLD clip + FP24 write.
static __global__ __launch_bounds__(256) void v4_macro_reentry_s3_fp24_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ x_entry,
    const float* __restrict__ tmp_wr,
    const float* __restrict__ tmp_beta,
    const float* __restrict__ tmp_norm,
    uint16_t* __restrict__ hi_out,
    uint8_t* __restrict__ lo_out,
    float beta_anchor,
    float g_tanh,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* norm_m = tmp_norm + static_cast<size_t>(m) * kMacroTiles * kMacroNormStride;
    __shared__ float s_rld[kNumStreams];
    if (tid < kNumStreams) {
        float dsq = 0.0f, rsq = 0.0f;
        for (int tt = 0; tt < kMacroTiles; ++tt) {
            const float* nt = norm_m + static_cast<size_t>(tt) * kMacroNormStride;
            dsq += nt[tid];
            rsq += nt[kNumStreams + tid];
        }
        const float dn = fmaxf(sqrtf(dsq), kRmsEps);
        const float rn = fmaxf(sqrtf(rsq), kRmsEps);
        s_rld[tid] = fminf(1.0f, (kRldMax * rn) / dn);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const size_t idx = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float sc = s_cur[idx];
        const float xe = x_entry[idx];
        const float sb = (beta_anchor > 0.0f) ? ((1.0f - beta_anchor) * sc + beta_anchor * xe) : sc;
        const float wr_c = tmp_wr[idx] * s_rld[s];
        const float beta_e = tmp_beta[idx];
        const float out = (1.0f - beta_e) * sb + g_tanh * wr_c;
        uint16_t hi = 0;
        uint8_t lo = 0;
        pack24(out, hi, lo);
        hi_out[idx] = hi;
        lo_out[idx] = lo;
    }
}

// Macro combine Stage 1 (grid: dim3(M, 12), block: 256).
// tmp_part layout per (m, tile): [ss_dr(3), ss_sp(3), ss_xa(3), dd(3*16=48), tk_sp(3*16=48), tk_xa(3*16=48)] = 153 <= 160.
static __global__ __launch_bounds__(256) void v4_macro_combine_s1_kernel(
    const float* __restrict__ s_prev,
    const uint16_t* __restrict__ hi_cand,
    const uint8_t* __restrict__ lo_cand,
    const float* __restrict__ x_entry,
    const float* __restrict__ delta_down_w,
    const float* __restrict__ tok0_w,
    float* __restrict__ tmp_part,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    float* part = tmp_part + (static_cast<size_t>(m) * kMacroTiles + static_cast<size_t>(t)) * kMacroPartStride;
    __shared__ float s_wsum[8];

    for (int s = 0; s < kNumStreams; ++s) {
        const size_t fidx = static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float sp = s_prev[row + fidx];
        const float sc = unpack24(hi_cand[row + fidx], lo_cand[row + fidx]);
        const float dr = sc - sp;
        const float xa = x_entry[row + fidx];
        const float ss_dr = macro_cta_sum_256(dr * dr, s_wsum);
        const float ss_sp = macro_cta_sum_256(sp * sp, s_wsum);
        const float ss_xa = macro_cta_sum_256(xa * xa, s_wsum);
        if (tid == 0) {
            part[s] = ss_dr;
            part[3 + s] = ss_sp;
            part[6 + s] = ss_xa;
        }
        for (int r = 0; r < kMacroRank; ++r) {
            const float ps = macro_cta_sum_256(delta_down_w[static_cast<size_t>(r) * kFlatDim + fidx] * dr, s_wsum);
            if (tid == 0) part[9 + s * kMacroRank + r] = ps;
        }
        for (int r = 0; r < kMicroHid; ++r) {
            const float* tk_row = tok0_w + static_cast<size_t>(r) * (2 * kFlatDim);
            const float p_sp = macro_cta_sum_256(tk_row[fidx] * sp, s_wsum);
            const float p_xa = macro_cta_sum_256(tk_row[kFlatDim + fidx] * xa, s_wsum);
            if (tid == 0) {
                part[57 + s * kMicroHid + r] = p_sp;
                part[105 + s * kMicroHid + r] = p_xa;
            }
        }
    }
}

// Macro combine Stage 2 (grid: dim3(M, 12), block: 256).
static __global__ __launch_bounds__(256) void v4_macro_combine_s2_kernel(
    const float* __restrict__ s_prev,
    const uint16_t* __restrict__ hi_cand,
    const uint8_t* __restrict__ lo_cand,
    const float* __restrict__ x_entry,
    const float* __restrict__ tmp_part,
    const float* __restrict__ cross_stream,
    const float* __restrict__ film_gamma,
    const float* __restrict__ film_beta,
    const float* __restrict__ delta_up_w_t,
    const float* __restrict__ tok0_b,
    const float* __restrict__ tok2_w_t,
    const float* __restrict__ tok2_b,
    float* __restrict__ tmp_z,
    float* __restrict__ tmp_gtok,
    float* __restrict__ tmp_norm,
    float beta_anchor,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const float* part_m = tmp_part + static_cast<size_t>(m) * kMacroTiles * kMacroPartStride;
    float* norm_t = tmp_norm + (static_cast<size_t>(m) * kMacroTiles + static_cast<size_t>(t)) * kMacroNormStride;
    __shared__ float s_inv_dr[kNumStreams];
    __shared__ float s_inv_sp[kNumStreams];
    __shared__ float s_inv_xa[kNumStreams];
    __shared__ float s_dh[kMacroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_wsum[8];

    if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
    if (tid < kNumStreams) {
        float sd = 0.0f, ss = 0.0f, sx = 0.0f;
        for (int tt = 0; tt < kMacroTiles; ++tt) {
            const float* pt = part_m + static_cast<size_t>(tt) * kMacroPartStride;
            sd += pt[tid];
            ss += pt[3 + tid];
            sx += pt[6 + tid];
        }
        s_inv_dr[tid] = rsqrtf(sd / static_cast<float>(kDim) + kRmsEps);
        s_inv_sp[tid] = rsqrtf(ss / static_cast<float>(kDim) + kRmsEps);
        s_inv_xa[tid] = rsqrtf(sx / static_cast<float>(kDim) + kRmsEps);
    }
    __syncthreads();
    if (tid < kMacroRank) {
        float acc = 0.0f;
        for (int s = 0; s < kNumStreams; ++s) {
            float ps = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) {
                ps += part_m[static_cast<size_t>(tt) * kMacroPartStride + 9 + s * kMacroRank + tid];
            }
            acc += ps * s_inv_dr[s];
        }
        s_dh[tid] = d_silu(acc);
    }
    if (tid >= kMacroRank && tid < kMacroRank + kMicroHid) {
        const int r = tid - kMacroRank;
        float acc = tok0_b[r];
        for (int s = 0; s < kNumStreams; ++s) {
            float p_sp = 0.0f, p_xa = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) {
                const float* pt = part_m + static_cast<size_t>(tt) * kMacroPartStride;
                p_sp += pt[57 + s * kMicroHid + r];
                p_xa += pt[105 + s * kMicroHid + r];
            }
            acc += p_sp * s_inv_sp[s] + p_xa * s_inv_xa[s];
        }
        s_th[r] = d_silu(acc);
    }
    __syncthreads();

    float dr_v[kNumStreams];
#pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const size_t idx = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        dr_v[s] = unpack24(hi_cand[idx], lo_cand[idx]) - s_prev[idx];
    }
    const float fg = film_gamma[col];
    const float fb = film_beta[col];
    for (int s = 0; s < kNumStreams; ++s) {
        const size_t fidx = static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float sp = s_prev[row + fidx];
        const float xe = x_entry[row + fidx];
        float h = dr_v[s];
#pragma unroll
        for (int k = 0; k < kNumStreams; ++k) {
            h += s_cs[s * kNumStreams + k] * dr_v[k];
        }
        float du = 0.0f;
        for (int r = 0; r < kMacroRank; ++r) {
            du += delta_up_w_t[static_cast<size_t>(r) * kFlatDim + fidx] * s_dh[r];
        }
        const float anc = (beta_anchor > 0.0f) ? (beta_anchor * (xe - sp)) : 0.0f;
        const float zv = h * (1.0f + fg) + fb * (sp * s_inv_sp[s]) + du + anc;
        float ta = tok2_b[fidx];
        for (int r = 0; r < kMicroHid; ++r) {
            ta += tok2_w_t[static_cast<size_t>(r) * kFlatDim + fidx] * s_th[r];
        }
        tmp_z[row + fidx] = zv;
        tmp_gtok[row + fidx] = d_sigmoid(ta);
        const float n_z  = macro_cta_sum_256(zv * zv, s_wsum);
        const float n_sp = macro_cta_sum_256(sp * sp, s_wsum);
        if (tid == 0) {
            norm_t[s] = n_z;
            norm_t[kNumStreams + s] = n_sp;
        }
    }
}

// Macro combine Stage 3 (grid: dim3(M, 12), block: 256): exact RLD clip + optional selective mask + FP24 write.
static __global__ __launch_bounds__(256) void v4_macro_combine_s3_fp24_kernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ tmp_z,
    const float* __restrict__ tmp_gtok,
    const float* __restrict__ tmp_norm,
    const uint8_t* __restrict__ row_mask,
    uint16_t* __restrict__ hi_out,
    uint8_t* __restrict__ lo_out,
    float step_scale,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (m >= M || t >= kMacroTiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int col = t * kMacroTileCols + tid;
    const size_t row = static_cast<size_t>(m) * kFlatDim;
    const bool keep_prev = (row_mask != nullptr && row_mask[m] == 0u);
    const float* norm_m = tmp_norm + static_cast<size_t>(m) * kMacroTiles * kMacroNormStride;
    __shared__ float s_rld[kNumStreams];
    if (!keep_prev && tid < kNumStreams) {
        float dsq = 0.0f, rsq = 0.0f;
        for (int tt = 0; tt < kMacroTiles; ++tt) {
            const float* nt = norm_m + static_cast<size_t>(tt) * kMacroNormStride;
            dsq += nt[tid];
            rsq += nt[kNumStreams + tid];
        }
        const float dn = fmaxf(sqrtf(dsq), kRmsEps);
        const float rn = fmaxf(sqrtf(rsq), kRmsEps);
        s_rld[tid] = fminf(1.0f, (kRldMax * rn) / dn);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < kNumStreams; ++s) {
        const size_t idx = row + static_cast<size_t>(s) * kDim + static_cast<size_t>(col);
        const float sp = s_prev[idx];
        const float out = keep_prev ? sp : (sp + step_scale * tmp_gtok[idx] * (tmp_z[idx] * s_rld[s]));
        uint16_t hi = 0;
        uint8_t lo = 0;
        pack24(out, hi, lo);
        hi_out[idx] = hi;
        lo_out[idx] = lo;
    }
}

// Single-CTA deterministic Stage-1.5 halt gate for selective NEFON_V4_MACRO_TAU escalation.
// Fail-open to escalate (mask=1) if p_halt is non-finite or weights absent.
// Writes row_mask[0..M-1] and escalate_flag[0] (1 iff any row escalated) without atomics or globals.
static __global__ __launch_bounds__(256) void v4_macro_halt_gate_kernel(
    const float* __restrict__ w0,
    const float* __restrict__ b0,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const float* __restrict__ h_d,
    uint8_t* __restrict__ row_mask,
    int32_t* __restrict__ escalate_flag,
    float macro_tau,
    int M)
{
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_wsum[8];
    int any_esc = 0;
    for (int m = 0; m < M; ++m) {
        const bool has_head = (w0 != nullptr && b0 != nullptr && w2 != nullptr && b2 != nullptr && h_d != nullptr);
        float logit = has_head ? b2[0] : 0.0f;
        if (has_head) {
            const float* hm = h_d + static_cast<size_t>(m) * kDim;
            for (int r = 0; r < kHaltHidden; ++r) {
                const float* wr = w0 + static_cast<size_t>(r) * kDim;
                float part = 0.0f;
                for (int i = tid; i < kDim; i += 256) {
                    part += wr[i] * hm[i];
                }
                const float dot = macro_cta_sum_256(part, s_wsum);
                if (tid == 0) {
                    const float x = b0[r] + dot;
                    logit += w2[r] * d_silu(x);
                }
            }
        }
        if (tid == 0) {
            const float p_halt = has_head ? d_sigmoid(logit) : NAN;
            const bool halt_now = isfinite(p_halt) && halt_at(p_halt, macro_tau);
            const uint8_t esc = halt_now ? 0u : 1u;
            row_mask[m] = esc;
            if (esc != 0u) any_esc = 1;
        }
        __syncthreads();
    }
    if (tid == 0 && escalate_flag != nullptr) {
        *escalate_flag = any_esc;
    }
}

} // namespace dev_detail

inline void launch_v4_macro_snapshot_fp24_to_f32(
    const uint16_t* hi_in,
    const uint8_t* lo_in,
    float* out_f32,
    int M,
    cudaStream_t stream)
{
    if (!hi_in || !lo_in || !out_f32 || M <= 0) return;
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kMacroTiles), 1u);
    dev_detail::v4_macro_snapshot_fp24_to_f32_kernel<<<grid, 256, 0, stream>>>(hi_in, lo_in, out_f32, M);
}

inline void launch_v4_macro_reentry_fp24(
    const V4MacroBankDevice& bank,
    int M,
    int tmp_cap_rows,
    const float* s_cur,
    const float* x_entry,
    uint16_t* hi_out,
    uint8_t* lo_out,
    void* tmp_buf,
    cudaStream_t stream)
{
    if (!bank.loaded() || M <= 0 || !s_cur || !x_entry || !hi_out || !lo_out || !tmp_buf) return;
    const V4MacroTmpLayout lay = compute_v4_macro_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    float* tmp_part = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_wr   = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_beta = reinterpret_cast<float*>(tb + lay.off_vb);
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kMacroTiles), 1u);
    dev_detail::v4_macro_reentry_s1_kernel<<<grid, 256, 0, stream>>>(
        s_cur, bank.erase0_w, bank.reentry_down_w, tmp_part, M);
    dev_detail::v4_macro_reentry_s2_kernel<<<grid, 256, 0, stream>>>(
        s_cur, x_entry, tmp_part, bank.erase0_b, bank.reentry_down_b,
        bank.reentry_up_w_t, bank.erase2_w_t, bank.erase2_b,
        tmp_wr, tmp_beta, tmp_norm, bank.beta_anchor, bank.erase_gate, M);
    dev_detail::v4_macro_reentry_s3_fp24_kernel<<<grid, 256, 0, stream>>>(
        s_cur, x_entry, tmp_wr, tmp_beta, tmp_norm, hi_out, lo_out,
        bank.beta_anchor, bank.wr_gate, M);
}

inline void launch_v4_macro_combine_fp24(
    const V4MacroBankDevice& bank,
    int M,
    int tmp_cap_rows,
    const float* s_prev,
    const uint16_t* hi_cand,
    const uint8_t* lo_cand,
    const float* x_entry,
    uint16_t* hi_out,
    uint8_t* lo_out,
    void* tmp_buf,
    const uint8_t* row_mask,
    cudaStream_t stream)
{
    if (!bank.loaded() || M <= 0 || !s_prev || !hi_cand || !lo_cand || !x_entry || !hi_out || !lo_out || !tmp_buf) return;
    const V4MacroTmpLayout lay = compute_v4_macro_tmp_layout(std::max(M, tmp_cap_rows));
    uint8_t* tb = static_cast<uint8_t*>(tmp_buf);
    float* tmp_part = reinterpret_cast<float*>(tb + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tb + lay.off_norm);
    float* tmp_z    = reinterpret_cast<float*>(tb + lay.off_va);
    float* tmp_gtok = reinterpret_cast<float*>(tb + lay.off_vb);
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kMacroTiles), 1u);
    const float step_scale = bank.alpha_step * bank.eta * bank.g_tanh;
    dev_detail::v4_macro_combine_s1_kernel<<<grid, 256, 0, stream>>>(
        s_prev, hi_cand, lo_cand, x_entry, bank.delta_down_w, bank.tok0_w, tmp_part, M);
    dev_detail::v4_macro_combine_s2_kernel<<<grid, 256, 0, stream>>>(
        s_prev, hi_cand, lo_cand, x_entry, tmp_part, bank.cross_stream,
        bank.film_gamma, bank.film_beta, bank.delta_up_w_t, bank.tok0_b,
        bank.tok2_w_t, bank.tok2_b, tmp_z, tmp_gtok, tmp_norm, bank.combine_anchor, M);
    dev_detail::v4_macro_combine_s3_fp24_kernel<<<grid, 256, 0, stream>>>(
        s_prev, tmp_z, tmp_gtok, tmp_norm, row_mask, hi_out, lo_out, step_scale, M);
}

namespace dev_detail {

__device__ __forceinline__ float p0b_f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            f_bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ float p0b_warp_sum_32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
#endif
    return v;
}

__device__ __forceinline__ bool marlin_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    if (isnan(va)) return false;
    if (ib < 0) return ia >= 0;
    if (va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ void marlin_insert_candidates_256(
    int tid, int K,
    float* s_topk_v, int32_t* s_topk_i,
    float& s_min_v, int32_t& s_min_i, int& s_min_slot,
    const float* s_cand_v, const int32_t* s_cand_i, int& s_any) noexcept
{
    if (tid == 0 && s_any != 0) {
        float mv = s_min_v;
        int32_t mi = s_min_i;
        int ms = s_min_slot;
        for (int t = 0; t < 256; ++t) {
            const int32_t ci = s_cand_i[t];
            if (ci < 0) continue;
            const float cv = s_cand_v[t];
            if (marlin_better(cv, ci, mv, mi)) {
                s_topk_v[ms] = cv;
                s_topk_i[ms] = ci;
                int ns = 0;
                float nv = s_topk_v[0];
                int32_t ni = s_topk_i[0];
                for (int k = 1; k < K; ++k) {
                    if (marlin_better(nv, ni, s_topk_v[k], s_topk_i[k])) {
                        nv = s_topk_v[k];
                        ni = s_topk_i[k];
                        ns = k;
                    }
                }
                mv = nv;
                mi = ni;
                ms = ns;
            }
        }
        s_min_v = mv;
        s_min_i = mi;
        s_min_slot = ms;
        s_any = 0;
    }
}

static __global__ __launch_bounds__(256) void v4_macro_pass_attnres_r2_kernel(
    const float* __restrict__ x_entry, const float* __restrict__ s_cur,
    const float* __restrict__ queries, const float* __restrict__ key_norm_w,
    float scale, float g_tanh, float* __restrict__ s_out, int M)
{
    const int m = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    if (m >= M || s >= kNumStreams) return;
    const size_t off = size_t(m) * kFlatDim + size_t(s) * kDim, p_off = size_t(s) * kDim;
    __shared__ float s_wsum[8];
    float sq0 = 0.0f, sq1 = 0.0f;
    for (int d = tid; d < kDim; d += 256) {
        const float v0 = x_entry[off + d], v1 = s_cur[off + d];
        sq0 = fmaf(v0, v0, sq0); sq1 = fmaf(v1, v1, sq1);
    }
    const float inv0 = rsqrtf(macro_cta_sum_256(sq0, s_wsum) / float(kDim) + kRmsEps);
    const float inv1 = rsqrtf(macro_cta_sum_256(sq1, s_wsum) / float(kDim) + kRmsEps);
    float dot0 = 0.0f, dot1 = 0.0f;
    for (int d = tid; d < kDim; d += 256) {
        const float kq = key_norm_w[p_off + d] * queries[p_off + d];
        dot0 = fmaf(x_entry[off + d] * inv0, kq, dot0);
        dot1 = fmaf(s_cur[off + d] * inv1, kq, dot1);
    }
    const float l0 = macro_cta_sum_256(dot0, s_wsum) * scale;
    const float l1 = macro_cta_sum_256(dot1, s_wsum) * scale;
    const float lm = fmaxf(l0, l1), e0 = expf(l0 - lm), e1 = expf(l1 - lm);
    const float a0 = e0 / (e0 + e1), a1 = e1 / (e0 + e1);
    for (int d = tid; d < kDim; d += 256) {
        const float x0 = x_entry[off + d], x1 = s_cur[off + d];
        s_out[off + d] = x1 + g_tanh * ((a0 * x0 + a1 * x1) - x1);
    }
}

static __global__ __launch_bounds__(256) void v4_macro_pass_film_r2_fp24_kernel(
    const float* __restrict__ gamma, const float* __restrict__ beta,
    uint16_t* __restrict__ hi, uint8_t* __restrict__ lo, int M)
{
    const int m = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    if (m >= M || s >= kNumStreams) return;
    const size_t off = size_t(m) * kFlatDim + size_t(s) * kDim;
    __shared__ float s_wsum[8];
    float vals[kDim / 256], sq = 0.0f;
#pragma unroll
    for (int it = 0; it < kDim / 256; ++it) {
        const int d = tid + it * 256;
        const float v = unpack24(hi[off + d], lo[off + d]);
        vals[it] = v; sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(macro_cta_sum_256(sq, s_wsum) / float(kDim) + kRmsEps);
#pragma unroll
    for (int it = 0; it < kDim / 256; ++it) {
        const int d = tid + it * 256;
        const float v = vals[it];
        pack24(v * (1.0f + gamma[d]) + beta[d] * (v * inv), hi[off + d], lo[off + d]);
    }
}

static __global__ __launch_bounds__(256) void v4_macro_mean_streams_kernel(
    const float* __restrict__ s_in, float* __restrict__ h_out, int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d >= kDim) return;
    const float* base = s_in + size_t(m) * kFlatDim;
    h_out[size_t(m) * kDim + size_t(d)] = (base[d] + base[kDim + d] + base[2 * kDim + d]) * (1.0f / float(kNumStreams));
}

static __global__ __launch_bounds__(256) void v4_macro_marlin_topk_stage1_kernel(
    const float* __restrict__ logits, int V, int K,
    float* __restrict__ part_v, int32_t* __restrict__ part_i, int M)
{
    const int sp = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (sp >= kMarlinTopkSplits || m >= M) return;

    __shared__ float s_topk_v[kMaxMarlinShortlist];
    __shared__ int32_t s_topk_i[kMaxMarlinShortlist];
    __shared__ float s_cand_v[256];
    __shared__ int32_t s_cand_i[256];
    __shared__ float s_min_v;
    __shared__ int32_t s_min_i;
    __shared__ int s_min_slot;
    __shared__ int s_any;

    if (tid < K) {
        s_topk_v[tid] = -INFINITY;
        s_topk_i[tid] = -1;
    }
    if (tid == 0) {
        s_min_v = -INFINITY;
        s_min_i = -1;
        s_min_slot = 0;
        s_any = 0;
    }
    __syncthreads();

    const int chunk = (V + kMarlinTopkSplits - 1) / kMarlinTopkSplits;
    const int v_beg = sp * chunk;
    const int v_end = (v_beg + chunk < V) ? (v_beg + chunk) : V;
    const float* row = logits + size_t(m) * size_t(V);
    for (int base = v_beg; base < v_end; base += 256) {
        const int idx = base + tid;
        bool cand = false;
        float v = -INFINITY;
        if (idx < v_end) {
            v = row[idx];
            cand = marlin_better(v, idx, s_min_v, s_min_i);
        }
        s_cand_v[tid] = v;
        s_cand_i[tid] = cand ? idx : -1;
        if (cand) atomicOr(&s_any, 1);
        __syncthreads();
        marlin_insert_candidates_256(
            tid, K, s_topk_v, s_topk_i, s_min_v, s_min_i, s_min_slot, s_cand_v, s_cand_i, s_any);
        __syncthreads();
    }

    const size_t out_off = (size_t(m) * kMarlinTopkSplits + size_t(sp)) * size_t(kMaxMarlinShortlist);
    if (tid < K) {
        part_v[out_off + tid] = s_topk_v[tid];
        part_i[out_off + tid] = s_topk_i[tid];
    }
}

template <int EMB_DTYPE_CODE>
static __global__ __launch_bounds__(256) void v4_macro_marlin_softdecode_stage2_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ x_entry,
    const float* __restrict__ down_w,
    const float* __restrict__ up_w,
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    const void* __restrict__ emb,
    int V, int rank, int K,
    float inv_temp, float anchor_beta, float g_tanh,
    float* __restrict__ s_out, int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M) return;

    __shared__ float s_src[kDim];
    __shared__ float s_topk_v[kMaxMarlinShortlist];
    __shared__ int32_t s_topk_i[kMaxMarlinShortlist];
    __shared__ float s_cand_v[256];
    __shared__ int32_t s_cand_i[256];
    __shared__ float s_prob[kMaxMarlinShortlist];
    __shared__ float s_hmid[kMaxMarlinRank];
    __shared__ float s_wsum[8];
    __shared__ float s_min_v;
    __shared__ int32_t s_min_i;
    __shared__ int s_min_slot;
    __shared__ int s_any;

    const float* sc = s_cur + size_t(m) * kFlatDim;
    const float* xe = x_entry + size_t(m) * kFlatDim;
    float* so = s_out + size_t(m) * kFlatDim;

    const bool use_soft = (part_v != nullptr && part_i != nullptr && emb != nullptr && V > 0 && K > 0);
    if (use_soft) {
        if (tid < K) {
            s_topk_v[tid] = -INFINITY;
            s_topk_i[tid] = -1;
        }
        if (tid == 0) {
            s_min_v = -INFINITY;
            s_min_i = -1;
            s_min_slot = 0;
            s_any = 0;
        }
        __syncthreads();

        const int total_pairs = kMarlinTopkSplits * K;
        const size_t p_base = size_t(m) * kMarlinTopkSplits * kMaxMarlinShortlist;
        for (int base = 0; base < total_pairs; base += 256) {
            const int p = base + tid;
            bool cand = false;
            float v = -INFINITY;
            int32_t idx = -1;
            if (p < total_pairs) {
                const int sp = p / K;
                const int j = p - sp * K;
                const size_t off = p_base + size_t(sp) * kMaxMarlinShortlist + size_t(j);
                v = part_v[off];
                idx = part_i[off];
                if (idx >= 0) cand = marlin_better(v, idx, s_min_v, s_min_i);
            }
            s_cand_v[tid] = v;
            s_cand_i[tid] = cand ? idx : -1;
            if (cand) atomicOr(&s_any, 1);
            __syncthreads();
            marlin_insert_candidates_256(
                tid, K, s_topk_v, s_topk_i, s_min_v, s_min_i, s_min_slot, s_cand_v, s_cand_i, s_any);
            __syncthreads();
        }

        if (tid == 0) {
            float max_v = -INFINITY;
            for (int k = 0; k < K; ++k) {
                if (s_topk_i[k] >= 0 && s_topk_v[k] > max_v) max_v = s_topk_v[k];
            }
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_topk_i[k] >= 0) {
                    const float p = expf((s_topk_v[k] - max_v) * inv_temp);
                    s_prob[k] = p;
                    sum_p += p;
                } else {
                    s_prob[k] = 0.0f;
                }
            }
            const float inv_p = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
            for (int k = 0; k < K; ++k) s_prob[k] *= inv_p;
        }
        __syncthreads();

        float sq_e = 0.0f;
        for (int d = tid; d < kDim; d += 256) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int32_t tok = s_topk_i[k];
                if (tok < 0) continue;
                const size_t e_idx = size_t(tok) * kDim + size_t(d);
                float ev = 0.0f;
                if constexpr (EMB_DTYPE_CODE == 0) {
                    ev = __uint_as_float(uint32_t(static_cast<const uint16_t*>(emb)[e_idx]) << 16);
                } else if constexpr (EMB_DTYPE_CODE == 1) {
                    ev = static_cast<const float*>(emb)[e_idx];
                } else {
                    ev = p0b_f16_bits_to_f32(static_cast<const uint16_t*>(emb)[e_idx]);
                }
                acc = fmaf(s_prob[k], ev, acc);
            }
            s_src[d] = acc;
            sq_e = fmaf(acc, acc, sq_e);
        }
        const float inv_e = rsqrtf(macro_cta_sum_256(sq_e, s_wsum) / float(kDim) + kRmsEps);
        for (int d = tid; d < kDim; d += 256) s_src[d] *= inv_e;
        __syncthreads();
    } else {
        float sq_hm = 0.0f;
        for (int d = tid; d < kDim; d += 256) {
            const float hm = (sc[d] + sc[kDim + d] + sc[2 * kDim + d]) * (1.0f / float(kNumStreams));
            s_src[d] = hm;
            sq_hm = fmaf(hm, hm, sq_hm);
        }
        const float inv_hm = rsqrtf(macro_cta_sum_256(sq_hm, s_wsum) / float(kDim) + kRmsEps);
        for (int d = tid; d < kDim; d += 256) s_src[d] *= inv_hm;
        __syncthreads();
    }

    for (int r = warp; r < rank; r += 8) {
        const float* dr = down_w + size_t(r) * kDim;
        float acc = 0.0f;
        for (int d = lane; d < kDim; d += 32) acc = fmaf(dr[d], s_src[d], acc);
        acc = p0b_warp_sum_32(acc);
        if (lane == 0) s_hmid[r] = d_silu(acc);
    }
    __syncthreads();

    float sq_p = 0.0f;
    float sq_hm = 0.0f;
    for (int d = tid; d < kDim; d += 256) {
        const float* ur = up_w + size_t(d) * size_t(rank);
        float pv = 0.0f;
        for (int r = 0; r < rank; ++r) pv = fmaf(ur[r], s_hmid[r], pv);
        s_src[d] = pv;
        sq_p = fmaf(pv, pv, sq_p);
        const float hm = (sc[d] + sc[kDim + d] + sc[2 * kDim + d]) * (1.0f / float(kNumStreams));
        sq_hm = fmaf(hm, hm, sq_hm);
    }
    const float d_norm = fmaxf(sqrtf(macro_cta_sum_256(sq_p, s_wsum)), kRmsEps);
    const float r_norm = fmaxf(sqrtf(macro_cta_sum_256(sq_hm, s_wsum)), kRmsEps);
    const float gp = g_tanh * fminf(1.0f, (kRldMax * r_norm) / d_norm);
    const float one_m_b = 1.0f - anchor_beta;
    for (int d = tid; d < kDim; d += 256) {
        const float p = gp * s_src[d];
#pragma unroll
        for (int s = 0; s < kNumStreams; ++s) {
            const size_t idx = size_t(s) * kDim + size_t(d);
            const float anc = (anchor_beta > 0.0f) ? (one_m_b * sc[idx] + anchor_beta * xe[idx]) : sc[idx];
            so[idx] = anc + p;
        }
    }
}

static __global__ __launch_bounds__(256) void v4_macro_dsa_q_p0b_kernel(
    const float* __restrict__ x_mix,
    float* __restrict__ q_io,
    int q_dim,
    const float* __restrict__ qa,
    const float* __restrict__ qb,
    int qo_rank,
    const float* __restrict__ gr_w0,
    const float* __restrict__ gr_b0,
    const float* __restrict__ gr_w2,
    const float* __restrict__ gr_b2,
    int gr_rank,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M) return;

    __shared__ float s_qa[kMaxDsaQoRank];
    __shared__ float s_gr_h[kMaxGrRank];
    __shared__ float s_rg;

    const float* xm = x_mix + size_t(m) * kDim;
    const bool has_qo = (qa != nullptr && qb != nullptr && qo_rank > 0);
    const bool has_gr = (gr_w0 != nullptr && gr_b0 != nullptr && gr_w2 != nullptr && gr_b2 != nullptr && gr_rank > 0);

    if (has_qo) {
        for (int r = warp; r < qo_rank; r += 8) {
            const float* row = qa + size_t(r) * kDim;
            float acc = 0.0f;
            for (int d = lane; d < kDim; d += 32) acc = fmaf(row[d], xm[d], acc);
            acc = p0b_warp_sum_32(acc);
            if (lane == 0) s_qa[r] = acc;
        }
    }
    if (has_gr) {
        for (int h = warp; h < gr_rank; h += 8) {
            const float* row = gr_w0 + size_t(h) * kDim;
            float acc = 0.0f;
            for (int d = lane; d < kDim; d += 32) acc = fmaf(row[d], xm[d], acc);
            acc = p0b_warp_sum_32(acc);
            if (lane == 0) s_gr_h[h] = d_silu(acc + gr_b0[h]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float rg = 1.0f;
        if (has_gr) {
            float logit = *gr_b2;
            for (int h = 0; h < gr_rank; ++h) logit = fmaf(gr_w2[h], s_gr_h[h], logit);
            rg = d_sigmoid(logit);
        }
        s_rg = rg;
    }
    __syncthreads();

    float* qm = q_io + size_t(m) * size_t(q_dim);
    const float rg = s_rg;
    for (int j = tid; j < q_dim; j += 256) {
        float qv = qm[j];
        if (has_qo) {
            const float* qbr = qb + size_t(j) * size_t(qo_rank);
            for (int r = 0; r < qo_rank; ++r) qv = fmaf(qbr[r], s_qa[r], qv);
        }
        qm[j] = qv * rg;
    }
}

static __global__ __launch_bounds__(256) void v4_macro_dsa_o_delta_kernel(
    const float* __restrict__ attn_flat,
    float* __restrict__ y_io,
    int q_dim,
    const float* __restrict__ oa,
    const float* __restrict__ ob,
    int qo_rank,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M) return;

    __shared__ float s_oa[kMaxDsaQoRank];
    const float* am = attn_flat + size_t(m) * size_t(q_dim);
    for (int r = warp; r < qo_rank; r += 8) {
        const float* row = oa + size_t(r) * size_t(q_dim);
        float acc = 0.0f;
        for (int j = lane; j < q_dim; j += 32) acc = fmaf(row[j], am[j], acc);
        acc = p0b_warp_sum_32(acc);
        if (lane == 0) s_oa[r] = acc;
    }
    __syncthreads();

    float* ym = y_io + size_t(m) * kDim;
    for (int d = tid; d < kDim; d += 256) {
        const float* obr = ob + size_t(d) * size_t(qo_rank);
        float delta = 0.0f;
        for (int r = 0; r < qo_rank; ++r) delta = fmaf(obr[r], s_oa[r], delta);
        ym[d] += delta;
    }
}

static __global__ __launch_bounds__(256) void v4_macro_good_readers_write_kernel(
    const float* __restrict__ x_mix,
    float* __restrict__ k_io,
    float* __restrict__ v_io,
    int kv_dim,
    const float* __restrict__ gr_w0,
    const float* __restrict__ gr_b0,
    const float* __restrict__ gr_w2,
    const float* __restrict__ gr_b2,
    int gr_rank,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M) return;

    __shared__ float s_gr_h[kMaxGrRank];
    __shared__ float s_wg;
    const float* xm = x_mix + size_t(m) * kDim;
    for (int h = warp; h < gr_rank; h += 8) {
        const float* row = gr_w0 + size_t(h) * kDim;
        float acc = 0.0f;
        for (int d = lane; d < kDim; d += 32) acc = fmaf(row[d], xm[d], acc);
        acc = p0b_warp_sum_32(acc);
        if (lane == 0) s_gr_h[h] = d_silu(acc + gr_b0[h]);
    }
    __syncthreads();
    if (tid == 0) {
        float logit = *gr_b2;
        for (int h = 0; h < gr_rank; ++h) logit = fmaf(gr_w2[h], s_gr_h[h], logit);
        s_wg = d_sigmoid(logit);
    }
    __syncthreads();
    const float wg = s_wg;
    float* km = k_io + size_t(m) * size_t(kv_dim);
    float* vm = v_io + size_t(m) * size_t(kv_dim);
    for (int j = tid; j < kv_dim; j += 256) {
        km[j] *= wg;
        vm[j] *= wg;
    }
}

static __global__ __launch_bounds__(256) void v4_macro_sinkloop_key_affine_kernel(
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ k_io,
    int n_kv_heads,
    int head_dim,
    int M)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const int total = n_kv_heads * head_dim;
    float* km = k_io + size_t(m) * size_t(total);
    for (int idx = tid; idx < total; idx += 256) {
        const int d = idx % head_dim;
        km[idx] = fmaf(km[idx], scale[d], shift[d]);
    }
}

} // namespace dev_detail

inline bool upload_v4_macro_p0b(
    const V4MacroP0bHost& h, V4MacroP0bDevice& d, cudaStream_t stream,
    std::string* err = nullptr, bool include_ref_on_device = false)
{
    d = V4MacroP0bDevice{};
    const bool need_ref_qo = include_ref_on_device && h.has_dsa_qo_ref;
    const bool need_ref_sl = include_ref_on_device && h.has_sinkloop_affine && !h.sinkloop_scale_ref.empty();
    if (!h.has_pass_attnres && !h.has_pass_film && !h.has_dsa_qo_p2 && !need_ref_qo &&
        !h.has_marlin_bridge && !h.has_good_readers && !h.has_sinkloop_affine) {
        return true;
    }
    auto a256 = [](size_t x) noexcept { return (x + 255u) & ~size_t(255u); };
    size_t off = 0;
    auto take = [&](size_t n) { const size_t r = off; off = a256(off + n * sizeof(float)); return r; };

    size_t o_q = 0, o_kn = 0, o_fg = 0, o_fb = 0;
    size_t o_p2_qa = 0, o_p2_qb = 0, o_p2_oa = 0, o_p2_ob = 0;
    size_t o_rf_qa = 0, o_rf_qb = 0, o_rf_oa = 0, o_rf_ob = 0;
    size_t o_md = 0, o_mu = 0;
    size_t o_gww0 = 0, o_gwb0 = 0, o_gww2 = 0, o_gwb2 = 0;
    size_t o_grw0 = 0, o_grb0 = 0, o_grw2 = 0, o_grb2 = 0;
    size_t o_slsc = 0, o_slsh = 0, o_slscr = 0, o_slshr = 0;

    if (h.has_pass_attnres) { o_q = take(h.ar_queries.size()); o_kn = take(h.ar_key_norm_w.size()); }
    if (h.has_pass_film)    { o_fg = take(h.film_gamma.size()); o_fb = take(h.film_beta.size()); }
    if (h.has_dsa_qo_p2) {
        o_p2_qa = take(h.dsa_qo_p2_qa.size()); o_p2_qb = take(h.dsa_qo_p2_qb.size());
        o_p2_oa = take(h.dsa_qo_p2_oa.size()); o_p2_ob = take(h.dsa_qo_p2_ob.size());
    }
    size_t ref_start = off;
    if (need_ref_qo) {
        o_rf_qa = take(h.dsa_qo_ref_qa.size()); o_rf_qb = take(h.dsa_qo_ref_qb.size());
        o_rf_oa = take(h.dsa_qo_ref_oa.size()); o_rf_ob = take(h.dsa_qo_ref_ob.size());
    }
    const size_t ref_bytes = need_ref_qo ? (off - ref_start) : 0u;
    if (h.has_marlin_bridge) { o_md = take(h.marlin_down.size()); o_mu = take(h.marlin_up.size()); }
    if (h.has_good_readers) {
        o_gww0 = take(h.gr_w_w0.size()); o_gwb0 = take(h.gr_w_b0.size());
        o_gww2 = take(h.gr_w_w2.size()); o_gwb2 = take(h.gr_w_b2.size());
        o_grw0 = take(h.gr_r_w0.size()); o_grb0 = take(h.gr_r_b0.size());
        o_grw2 = take(h.gr_r_w2.size()); o_grb2 = take(h.gr_r_b2.size());
    }
    if (h.has_sinkloop_affine) {
        o_slsc = take(h.sinkloop_scale.size());
        o_slsh = take(h.sinkloop_shift.size());
        if (need_ref_sl) {
            o_slscr = take(h.sinkloop_scale_ref.size());
            o_slshr = take(h.sinkloop_shift_ref.size());
        }
    }

    std::vector<uint8_t> stg(off, 0u);
    auto put = [&](size_t offset, const std::vector<float>& v) {
        if (!v.empty()) std::memcpy(stg.data() + offset, v.data(), v.size() * sizeof(float));
    };
    if (h.has_pass_attnres) { put(o_q, h.ar_queries); put(o_kn, h.ar_key_norm_w); }
    if (h.has_pass_film)    { put(o_fg, h.film_gamma); put(o_fb, h.film_beta); }
    if (h.has_dsa_qo_p2) {
        put(o_p2_qa, h.dsa_qo_p2_qa); put(o_p2_qb, h.dsa_qo_p2_qb);
        put(o_p2_oa, h.dsa_qo_p2_oa); put(o_p2_ob, h.dsa_qo_p2_ob);
    }
    if (need_ref_qo) {
        put(o_rf_qa, h.dsa_qo_ref_qa); put(o_rf_qb, h.dsa_qo_ref_qb);
        put(o_rf_oa, h.dsa_qo_ref_oa); put(o_rf_ob, h.dsa_qo_ref_ob);
    }
    if (h.has_marlin_bridge) { put(o_md, h.marlin_down); put(o_mu, h.marlin_up); }
    if (h.has_good_readers) {
        put(o_gww0, h.gr_w_w0); put(o_gwb0, h.gr_w_b0); put(o_gww2, h.gr_w_w2); put(o_gwb2, h.gr_w_b2);
        put(o_grw0, h.gr_r_w0); put(o_grb0, h.gr_r_b0); put(o_grw2, h.gr_r_w2); put(o_grb2, h.gr_r_b2);
    }
    if (h.has_sinkloop_affine) {
        put(o_slsc, h.sinkloop_scale);
        put(o_slsh, h.sinkloop_shift);
        if (need_ref_sl) { put(o_slscr, h.sinkloop_scale_ref); put(o_slshr, h.sinkloop_shift_ref); }
    }

    void* dev = nullptr;
    if (cudaMalloc(&dev, off) != cudaSuccess || !dev) {
        if (err) *err = "cudaMalloc failed for V4MacroP0bDevice";
        return false;
    }
    if (cudaMemcpyAsync(dev, stg.data(), off, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaFree(dev);
        if (err) *err = "cudaMemcpy failed for V4MacroP0bDevice";
        return false;
    }
    uint8_t* b = static_cast<uint8_t*>(dev);
    auto ptr = [&](size_t offset) { return reinterpret_cast<const float*>(b + offset); };
    d.base = dev;
    d.bytes = off;
    d.dsa_qo_ref_bytes = ref_bytes;
    if (h.has_pass_attnres) {
        d.has_pass_attnres = true;
        d.ar_queries = ptr(o_q);
        d.ar_key_norm_w = ptr(o_kn);
        d.ar_scale = std::exp(std::clamp(h.ar_logit_scale, -2.0f, 2.0f)) / std::sqrt(float(kDim));
        d.ar_g_tanh = std::tanh(h.ar_gate);
    }
    if (h.has_pass_film) {
        d.has_pass_film = true;
        d.film_gamma = ptr(o_fg);
        d.film_beta = ptr(o_fb);
    }
    if (h.has_dsa_qo_p2) {
        d.has_dsa_qo_p2 = true;
        d.dsa_qo_p2_rank = h.dsa_qo_p2_rank;
        d.dsa_qo_p2_qa = ptr(o_p2_qa); d.dsa_qo_p2_qb = ptr(o_p2_qb);
        d.dsa_qo_p2_oa = ptr(o_p2_oa); d.dsa_qo_p2_ob = ptr(o_p2_ob);
    }
    if (need_ref_qo) {
        d.has_dsa_qo_ref = true;
        d.dsa_qo_ref_rank = h.dsa_qo_ref_rank;
        d.dsa_qo_ref_qa = ptr(o_rf_qa); d.dsa_qo_ref_qb = ptr(o_rf_qb);
        d.dsa_qo_ref_oa = ptr(o_rf_oa); d.dsa_qo_ref_ob = ptr(o_rf_ob);
    }
    if (h.has_marlin_bridge) {
        d.has_marlin_bridge = true;
        d.marlin_rank = h.marlin_rank;
        d.marlin_shortlist_k = h.marlin_shortlist_k;
        d.marlin_temp = std::max(0.05f, h.marlin_temp);
        d.marlin_anchor_beta = h.marlin_anchor_beta;
        d.marlin_g_tanh = std::tanh(h.marlin_gate);
        d.marlin_apply_readout_norm = h.marlin_apply_readout_norm;
        d.marlin_down = ptr(o_md);
        d.marlin_up = ptr(o_mu);
    }
    if (h.has_good_readers) {
        d.has_good_readers = true;
        d.gr_rank = h.gr_rank;
        d.gr_w_w0 = ptr(o_gww0); d.gr_w_b0 = ptr(o_gwb0); d.gr_w_w2 = ptr(o_gww2); d.gr_w_b2 = ptr(o_gwb2);
        d.gr_r_w0 = ptr(o_grw0); d.gr_r_b0 = ptr(o_grb0); d.gr_r_w2 = ptr(o_grw2); d.gr_r_b2 = ptr(o_grb2);
    }
    if (h.has_sinkloop_affine) {
        d.has_sinkloop_affine = true;
        d.sinkloop_scale = ptr(o_slsc);
        d.sinkloop_shift = ptr(o_slsh);
        if (need_ref_sl) {
            d.sinkloop_scale_ref = ptr(o_slscr);
            d.sinkloop_shift_ref = ptr(o_slshr);
        }
    }
    return true;
}

inline void launch_v4_macro_pass_attnres_r2(
    const V4MacroP0bDevice& p, int M, const float* x_entry, const float* s_cur, float* s_out, cudaStream_t stream)
{
    if (!p.has_pass_attnres || M <= 0 || !x_entry || !s_cur || !s_out) return;
    dev_detail::v4_macro_pass_attnres_r2_kernel<<<dim3(unsigned(M), kNumStreams, 1u), 256, 0, stream>>>(
        x_entry, s_cur, p.ar_queries, p.ar_key_norm_w, p.ar_scale, p.ar_g_tanh, s_out, M);
}

inline void launch_v4_macro_pass_film_r2_fp24(
    const V4MacroP0bDevice& p, int bi, int M, uint16_t* hi, uint8_t* lo, cudaStream_t stream)
{
    if (!p.has_pass_film || bi < 0 || bi >= kMacroSpanBlocks || M <= 0 || !hi || !lo) return;
    dev_detail::v4_macro_pass_film_r2_fp24_kernel<<<dim3(unsigned(M), kNumStreams, 1u), 256, 0, stream>>>(
        p.film_gamma + size_t(bi) * kDim, p.film_beta + size_t(bi) * kDim, hi, lo, M);
}

inline void launch_v4_macro_mean_streams(
    const float* s_in, float* h_out, int M, cudaStream_t stream)
{
    if (!s_in || !h_out || M <= 0) return;
    dev_detail::v4_macro_mean_streams_kernel<<<dim3(unsigned(M), unsigned((kDim + 255) / 256), 1u), 256, 0, stream>>>(
        s_in, h_out, M);
}

inline void launch_v4_macro_marlin_bridge(
    const V4MacroP0bDevice& p,
    int M,
    int V,
    const float* s_cur,
    const float* x_entry,
    const float* d_logits,
    const void* d_emb,
    int emb_dtype_code,
    float* d_part_v,
    int32_t* d_part_i,
    float* s_out,
    cudaStream_t stream)
{
    if (!p.has_marlin_bridge || M <= 0 || p.marlin_rank <= 0 || p.marlin_rank > kMaxMarlinRank ||
        !s_cur || !x_entry || !s_out) return;
    const bool use_soft = (d_logits != nullptr && d_emb != nullptr && d_part_v != nullptr &&
                           d_part_i != nullptr && V > 0 && p.marlin_shortlist_k > 0);
    const int K = use_soft ? std::min(std::min(p.marlin_shortlist_k, V), kMaxMarlinShortlist) : 0;
    if (use_soft) {
        dev_detail::v4_macro_marlin_topk_stage1_kernel<<<dim3(kMarlinTopkSplits, unsigned(M), 1u), 256, 0, stream>>>(
            d_logits, V, K, d_part_v, d_part_i, M);
    }
    const float inv_temp = 1.0f / std::max(0.05f, p.marlin_temp);
    if (!use_soft || emb_dtype_code == 0) {
        dev_detail::v4_macro_marlin_softdecode_stage2_kernel<0><<<unsigned(M), 256, 0, stream>>>(
            s_cur, x_entry, p.marlin_down, p.marlin_up,
            use_soft ? d_part_v : nullptr, use_soft ? d_part_i : nullptr, use_soft ? d_emb : nullptr,
            V, p.marlin_rank, K, inv_temp, p.marlin_anchor_beta, p.marlin_g_tanh, s_out, M);
    } else if (emb_dtype_code == 1) {
        dev_detail::v4_macro_marlin_softdecode_stage2_kernel<1><<<unsigned(M), 256, 0, stream>>>(
            s_cur, x_entry, p.marlin_down, p.marlin_up,
            d_part_v, d_part_i, d_emb,
            V, p.marlin_rank, K, inv_temp, p.marlin_anchor_beta, p.marlin_g_tanh, s_out, M);
    } else {
        dev_detail::v4_macro_marlin_softdecode_stage2_kernel<2><<<unsigned(M), 256, 0, stream>>>(
            s_cur, x_entry, p.marlin_down, p.marlin_up,
            d_part_v, d_part_i, d_emb,
            V, p.marlin_rank, K, inv_temp, p.marlin_anchor_beta, p.marlin_g_tanh, s_out, M);
    }
}

inline void launch_v4_macro_dsa_q_p0b(
    const V4MacroP0bDevice& p, int qo, int M, int q_dim,
    const float* x_mix, float* q_io, cudaStream_t stream, bool use_ref = false)
{
    if (qo < 0 || qo >= kNumL3Pairs || M <= 0 || q_dim != kDsaQDim || !x_mix || !q_io) return;
    const bool has_qo = use_ref ? p.has_dsa_qo_ref : p.has_dsa_qo_p2;
    const bool has_gr = p.has_good_readers;
    if (!has_qo && !has_gr) return;
    const int qr = has_qo ? (use_ref ? p.dsa_qo_ref_rank : p.dsa_qo_p2_rank) : 0;
    if (has_qo && (qr <= 0 || qr > kMaxDsaQoRank)) return;
    const float* qa = has_qo ? ((use_ref ? p.dsa_qo_ref_qa : p.dsa_qo_p2_qa) + size_t(qo) * size_t(qr) * kDim) : nullptr;
    const float* qb = has_qo ? ((use_ref ? p.dsa_qo_ref_qb : p.dsa_qo_p2_qb) + size_t(qo) * kDsaQDim * size_t(qr)) : nullptr;
    const int gr = has_gr ? p.gr_rank : 0;
    if (has_gr && (gr <= 0 || gr > kMaxGrRank)) return;
    const float* gw0 = has_gr ? (p.gr_r_w0 + size_t(qo) * size_t(gr) * kDim) : nullptr;
    const float* gb0 = has_gr ? (p.gr_r_b0 + size_t(qo) * size_t(gr)) : nullptr;
    const float* gw2 = has_gr ? (p.gr_r_w2 + size_t(qo) * size_t(gr)) : nullptr;
    const float* gb2 = has_gr ? (p.gr_r_b2 + size_t(qo)) : nullptr;
    dev_detail::v4_macro_dsa_q_p0b_kernel<<<unsigned(M), 256, 0, stream>>>(
        x_mix, q_io, q_dim, qa, qb, qr, gw0, gb0, gw2, gb2, gr, M);
}

inline void launch_v4_macro_dsa_o_delta(
    const V4MacroP0bDevice& p, int qo, int M, int q_dim,
    const float* attn_flat, float* y_io, cudaStream_t stream, bool use_ref = false)
{
    if (qo < 0 || qo >= kNumL3Pairs || M <= 0 || q_dim != kDsaQDim || !attn_flat || !y_io) return;
    const bool has_qo = use_ref ? p.has_dsa_qo_ref : p.has_dsa_qo_p2;
    if (!has_qo) return;
    const int qr = use_ref ? p.dsa_qo_ref_rank : p.dsa_qo_p2_rank;
    if (qr <= 0 || qr > kMaxDsaQoRank) return;
    const float* oa = (use_ref ? p.dsa_qo_ref_oa : p.dsa_qo_p2_oa) + size_t(qo) * size_t(qr) * kDsaQDim;
    const float* ob = (use_ref ? p.dsa_qo_ref_ob : p.dsa_qo_p2_ob) + size_t(qo) * kDim * size_t(qr);
    dev_detail::v4_macro_dsa_o_delta_kernel<<<unsigned(M), 256, 0, stream>>>(
        attn_flat, y_io, q_dim, oa, ob, qr, M);
}

inline void launch_v4_macro_good_readers_write(
    const V4MacroP0bDevice& p, int qo, int M, int kv_dim,
    const float* x_mix, float* k_io, float* v_io, cudaStream_t stream)
{
    if (!p.has_good_readers || qo < 0 || qo >= kNumL3Pairs || M <= 0 || kv_dim <= 0 || !x_mix || !k_io || !v_io) return;
    const int gr = p.gr_rank;
    if (gr <= 0 || gr > kMaxGrRank) return;
    dev_detail::v4_macro_good_readers_write_kernel<<<unsigned(M), 256, 0, stream>>>(
        x_mix, k_io, v_io, kv_dim,
        p.gr_w_w0 + size_t(qo) * size_t(gr) * kDim,
        p.gr_w_b0 + size_t(qo) * size_t(gr),
        p.gr_w_w2 + size_t(qo) * size_t(gr),
        p.gr_w_b2 + size_t(qo), gr, M);
}

inline void launch_v4_macro_sinkloop_key_affine(
    const V4MacroP0bDevice& p, int qo, int M, int n_kv_heads, int head_dim,
    float* k_io, cudaStream_t stream, bool use_ref = false)
{
    if (!p.has_sinkloop_affine || qo < 0 || qo >= kNumL3Pairs || M <= 0 ||
        n_kv_heads <= 0 || head_dim <= 0 || head_dim > kDsaHeadDim || !k_io) return;
    const float* sc_base = use_ref ? p.sinkloop_scale_ref : p.sinkloop_scale;
    const float* sh_base = use_ref ? p.sinkloop_shift_ref : p.sinkloop_shift;
    if (!sc_base || !sh_base) return;
    dev_detail::v4_macro_sinkloop_key_affine_kernel<<<unsigned(M), 256, 0, stream>>>(
        sc_base + size_t(qo) * kDsaHeadDim, sh_base + size_t(qo) * kDsaHeadDim, k_io, n_kv_heads, head_dim, M);
}

inline void launch_v4_macro_halt_gate(
    const HaltHeadView& halt,
    int M,
    const float* h_d,
    float macro_tau,
    uint8_t* row_mask,
    int32_t* escalate_flag,
    cudaStream_t stream)
{
    if (M <= 0 || !row_mask || !escalate_flag) return;
    dev_detail::v4_macro_halt_gate_kernel<<<1, 256, 0, stream>>>(
        halt.w0, halt.b0, halt.w2, halt.b2, h_d, row_mask, escalate_flag, macro_tau, M);
}

#endif // __HIPCC__ || __CUDACC__

// ============================================================================
// Wave-87 T2 (Invention G): Zero-LMHead V4 Self-Verification & Certified Pass-3 Skip
// Grounded 1:1 in n2_6_neon_wave2_4_inventions.md & CoreV8Wave2InventionsProofs.lean (T11-T15):
//   - T11: Row-ball logit oscillation M <= 2 * R_max * ||delta||_2 (0 lm_head passes)
//   - T12: Popoviciu KL <= (R_max^2/2)||d||^2, JS <= (R_max^2/4)||d||^2, TV <= (R_max/2)||d||
//   - T13: Global / Local / Top-K+Tail exact argmax-margin Pass-3 skip certificate
//   - T14: Banach infinite-horizon geometric tail multiplier L / (1 - L) for L in [0, 1)
//   - T15: WideRes 3-stream readout contraction ||dh||_2 <= ||alpha||_2 * ||ds||_F, ||alpha||_2 <= 1
// Strictly default-off (NEFON_V4_ZERO_LMHEAD_CERT_SKIP=0), fail-closed when uncalibrated.
// ============================================================================
namespace zero_lmhead {

struct ZeroLmHeadBounds {
    float kl_ub = 0.0f;
    float js_ub = 0.0f;
    float tv_ub = 0.0f;
    float delta_h_norm = 0.0f;
    float delta_s_norm = 0.0f;
    float alpha_l2 = 1.0f;
    float eff_step_norm = 0.0f;
    bool finite = false;
};

NEFON_V4_HD inline bool zlh_isfinite(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}

NEFON_V4_HD inline float zlh_banach_mult(float banach_l) noexcept {
    // T14: sum_{k>=1} L^k = L / (1 - L) for L in [0, 1). Default 0.6 => 1.5x safety factor.
    // Fail-conservative to 1.0 if out of range / non-finite.
    if (!zlh_isfinite(banach_l) || banach_l < 0.0f || banach_l >= 1.0f) return 1.0f;
    return banach_l / (1.0f - banach_l);
}

NEFON_V4_HD inline void compute_wideres_softmax_alpha(
    const float* read_logit,
    float alpha_out[kNumStreams],
    float& alpha_l2_out) noexcept
{
    if (read_logit == nullptr) {
        alpha_out[0] = 0.0f;
        alpha_out[1] = 0.0f;
        alpha_out[2] = 0.0f;
        alpha_l2_out = 1.0f;
        return;
    }
    float mx = read_logit[0];
    for (int s = 1; s < kNumStreams; ++s) {
        if (read_logit[s] > mx) mx = read_logit[s];
    }
    float es[kNumStreams];
    float sum_e = 0.0f;
    for (int s = 0; s < kNumStreams; ++s) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        es[s] = expf(read_logit[s] - mx);
#else
        es[s] = std::exp(read_logit[s] - mx);
#endif
        sum_e += es[s];
    }
    const float inv = (sum_e > 0.0f && zlh_isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
    float norm_sq = 0.0f;
    for (int s = 0; s < kNumStreams; ++s) {
        alpha_out[s] = es[s] * inv;
        norm_sq += alpha_out[s] * alpha_out[s];
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    alpha_l2_out = sqrtf(fminf(1.0f, fmaxf(0.0f, norm_sq)));
#else
    alpha_l2_out = std::sqrt(std::min(1.0f, std::max(0.0f, norm_sq)));
#endif
}

NEFON_V4_HD inline ZeroLmHeadBounds eval_bounds(
    float delta_h_norm,
    float delta_s_norm,
    float alpha_l2,
    float r_max,
    float banach_l) noexcept
{
    ZeroLmHeadBounds out{};
    out.delta_h_norm = delta_h_norm;
    out.delta_s_norm = delta_s_norm;
    out.alpha_l2 = alpha_l2;
    if (!zlh_isfinite(delta_h_norm) || !zlh_isfinite(delta_s_norm) ||
        !zlh_isfinite(r_max) || !zlh_isfinite(alpha_l2) ||
        delta_h_norm < 0.0f || r_max <= 0.0f) {
        out.finite = false;
        return out;
    }
    const float mult = zlh_banach_mult(banach_l);
    const float d_eff = mult * delta_h_norm;
    const float rd = r_max * d_eff;
    const float rd2 = rd * rd;
    out.eff_step_norm = d_eff;
    out.tv_ub = 0.5f * rd;
    out.kl_ub = 0.5f * rd2;
    out.js_ub = 0.25f * rd2;
    out.finite = zlh_isfinite(out.tv_ub) && zlh_isfinite(out.kl_ub) && zlh_isfinite(out.js_ub);
    return out;
}

// Fail-closed TV ceiling check (T12): TV <= eps => JS <= eps^2, KL <= 2*eps^2.
NEFON_V4_HD inline bool certify_pass3_skip_tv(
    const ZeroLmHeadBounds& b,
    float r_max,
    float eps_tv) noexcept
{
    if (!b.finite || !zlh_isfinite(r_max) || !zlh_isfinite(eps_tv) ||
        r_max <= 0.0f || eps_tv <= 0.0f) {
        return false;
    }
    return b.tv_ub <= eps_tv;
}

// Exact Theorem 11/13 Global (0 B) or Local (+576 KiB row-norm) argmax-margin Pass-3 skip certificate.
NEFON_V4_HD inline bool certify_pass3_skip_margin(
    float delta_h_norm,
    float r_max,
    float banach_l,
    float margin_12,
    bool has_local_w1,
    float w1_row_norm) noexcept
{
    if (!zlh_isfinite(delta_h_norm) || !zlh_isfinite(r_max) || !zlh_isfinite(margin_12) ||
        delta_h_norm < 0.0f || r_max <= 0.0f || margin_12 <= 0.0f) {
        return false;
    }
    float radius = 2.0f * r_max;
    if (has_local_w1) {
        if (!zlh_isfinite(w1_row_norm) || w1_row_norm < 0.0f) return false;
        radius = w1_row_norm + r_max;
    }
    const float d_eff = zlh_banach_mult(banach_l) * delta_h_norm;
    const float rhs = radius * d_eff;
    return zlh_isfinite(rhs) && (rhs < margin_12);
}

// Exact Theorem 13 Top-K + Tail certificate:
//   - For k = 0..num_competitors-1: w_diff_norms[k] * d_eff < competitor_margins[k]
//   - Tail (all remaining vocab tokens): (w1_row_norm + r_max) * d_eff < tail_margin
NEFON_V4_HD inline bool certify_pass3_skip_topk(
    float delta_h_norm,
    float r_max,
    float banach_l,
    float w1_row_norm,
    int num_competitors,
    const float* w_diff_norms,
    const float* competitor_margins,
    float tail_margin) noexcept
{
    if (!zlh_isfinite(delta_h_norm) || !zlh_isfinite(r_max) || !zlh_isfinite(w1_row_norm) ||
        !zlh_isfinite(tail_margin) || delta_h_norm < 0.0f || r_max <= 0.0f ||
        w1_row_norm < 0.0f || tail_margin <= 0.0f) {
        return false;
    }
    const float d_eff = zlh_banach_mult(banach_l) * delta_h_norm;
    if (!zlh_isfinite(d_eff)) return false;
    if (num_competitors > 0 && (!w_diff_norms || !competitor_margins)) return false;
    for (int k = 0; k < num_competitors; ++k) {
        const float wd = w_diff_norms[k];
        const float mg = competitor_margins[k];
        if (!zlh_isfinite(wd) || !zlh_isfinite(mg) || wd < 0.0f || mg <= 0.0f) return false;
        if (!(wd * d_eff < mg)) return false;
    }
    return ((w1_row_norm + r_max) * d_eff) < tail_margin;
}

// Host boot-time exact FP64-accumulated origin row-norm upper bound max_r ||w_r||_2.
inline float compute_f32_row_norm_max(const float* w, int rows, int cols, float* out_row_norms = nullptr) noexcept {
    if (!w || rows <= 0 || cols <= 0) return 0.0f;
    double rmax = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* row = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double v = static_cast<double>(row[c]);
            if (!std::isfinite(v)) return 0.0f;
            ss += v * v;
        }
        const double rn = std::sqrt(ss);
        if (out_row_norms) out_row_norms[r] = static_cast<float>(rn);
        if (rn > rmax) rmax = rn;
    }
    return (rmax > 0.0 && std::isfinite(rmax)) ? static_cast<float>(rmax) : 0.0f;
}

inline float compute_bf16_row_norm_max(const uint16_t* w, int rows, int cols, float* out_row_norms = nullptr) noexcept {
    if (!w || rows <= 0 || cols <= 0) return 0.0f;
    double rmax = 0.0;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const uint32_t bits = static_cast<uint32_t>(row[c]) << 16;
            float vf = 0.0f;
            std::memcpy(&vf, &bits, sizeof(vf));
            const double v = static_cast<double>(vf);
            if (!std::isfinite(v)) return 0.0f;
            ss += v * v;
        }
        const double rn = std::sqrt(ss);
        if (out_row_norms) out_row_norms[r] = static_cast<float>(rn);
        if (rn > rmax) rmax = rn;
    }
    return (rmax > 0.0 && std::isfinite(rmax)) ? static_cast<float>(rmax) : 0.0f;
}

} // namespace zero_lmhead

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace dev_detail {

// Single-CTA deterministic Zero-LMHead certified Pass-3 skip gate (0 host syncs, 0 extra lm_head, 0 Arg::Opaque).
// Reads Pass-1 FP32 snapshot `s_prev` (d_v4_pair_p_) and Pass-2 FP24 streams `hi_cur/lo_cur`.
// Applies exact WideRes 3-stream readout softmax + optional RMSNorm (final_norm_w) in registers (12 elems/thread).
// Writes pair-local `cert_mask[0..M-1]` (1=run Pass 3, 0=keep Pass 2) and `p3_skip_all[0]` (1 iff all rows skipped).
static __global__ __launch_bounds__(256) void v4_zero_lmhead_cert_skip_gate_kernel(
    const float* __restrict__ s_prev,
    const uint16_t* __restrict__ hi_cur,
    const uint8_t* __restrict__ lo_cur,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float norm_eps,
    const uint8_t* __restrict__ pre_mask,
    const int32_t* __restrict__ pair_es,
    uint8_t* __restrict__ cert_mask,
    int32_t* __restrict__ p3_skip_all,
    float r_max,
    float eps_tv,
    float banach_l,
    int M)
{
    static_assert(kDim == 12 * 256, "v4_zero_lmhead_cert_skip_gate_kernel expects kDim==3072");
    const int tid = static_cast<int>(threadIdx.x);
    if (M <= 0 || cert_mask == nullptr || p3_skip_all == nullptr) return;
    if (pair_es != nullptr && pair_es[0] != 0) {
        if (tid < M) cert_mask[tid] = 0u;
        if (tid == 0) *p3_skip_all = 1;
        return;
    }

    __shared__ float s_wsum[8];
    __shared__ float s_alpha[kNumStreams];
    __shared__ float s_alpha_l2;
    if (tid == 0) {
        zero_lmhead::compute_wideres_softmax_alpha(read_logit, s_alpha, s_alpha_l2);
    }
    __syncthreads();

    const bool use_read = (read_logit != nullptr);
    const bool use_norm = use_read && (norm_w != nullptr);
    const float inv_dim = 1.0f / static_cast<float>(kDim);
    int any_active = 0;

    for (int m = 0; m < M; ++m) {
        const uint8_t pre_a = (pre_mask != nullptr) ? pre_mask[m] : 1u;
        if (pre_a == 0u) {
            if (tid == 0) cert_mask[m] = 0u;
            __syncthreads();
            continue;
        }
        const size_t row = static_cast<size_t>(m) * static_cast<size_t>(kFlatDim);
        float ds_sq = 0.0f;
        float r1_reg[12];
        float r2_reg[12];
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        float dh_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int col = tid + k * 256;
            float r1 = 0.0f;
            float r2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < kNumStreams; ++s) {
                const size_t idx = row + static_cast<size_t>(s) * static_cast<size_t>(kDim) + static_cast<size_t>(col);
                const float v1 = s_prev[idx];
                const float v2 = unpack24(hi_cur[idx], lo_cur[idx]);
                const float dv = v2 - v1;
                ds_sq += dv * dv;
                if (use_read) {
                    const float a = s_alpha[s];
                    r1 += a * v1;
                    r2 += a * v2;
                }
            }
            if (use_read) {
                r1_reg[k] = r1;
                r2_reg[k] = r2;
                if (use_norm) {
                    ss1 += r1 * r1;
                    ss2 += r2 * r2;
                } else {
                    const float dr = r2 - r1;
                    dh_sq += dr * dr;
                }
            }
        }
        const float ds_tot = macro_cta_sum_256(ds_sq, s_wsum);
        float dh_tot = ds_tot;
        if (use_read) {
            if (use_norm) {
                const float sum1 = macro_cta_sum_256(ss1, s_wsum);
                const float sum2 = macro_cta_sum_256(ss2, s_wsum);
                const float inv1 = rsqrtf(fmaxf(sum1 * inv_dim + norm_eps, 1.0e-12f));
                const float inv2 = rsqrtf(fmaxf(sum2 * inv_dim + norm_eps, 1.0e-12f));
                float n_sq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 12; ++k) {
                    const int col = tid + k * 256;
                    const float drn = (r2_reg[k] * inv2 - r1_reg[k] * inv1) * norm_w[col];
                    n_sq += drn * drn;
                }
                dh_tot = macro_cta_sum_256(n_sq, s_wsum);
            } else {
                dh_tot = macro_cta_sum_256(dh_sq, s_wsum);
            }
        }
        if (tid == 0) {
            const float ds_norm = (ds_tot >= 0.0f && isfinite(ds_tot)) ? sqrtf(ds_tot) : NAN;
            const float dh_norm = (dh_tot >= 0.0f && isfinite(dh_tot)) ? sqrtf(dh_tot) : NAN;
            const zero_lmhead::ZeroLmHeadBounds bd =
                zero_lmhead::eval_bounds(dh_norm, ds_norm, s_alpha_l2, r_max, banach_l);
            const bool skip = zero_lmhead::certify_pass3_skip_tv(bd, r_max, eps_tv);
            const uint8_t keep_p3 = skip ? 0u : 1u;
            cert_mask[m] = keep_p3;
            if (keep_p3 != 0u) any_active = 1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *p3_skip_all = (any_active == 0) ? 1 : 0;
    }
}

} // namespace dev_detail

inline void launch_v4_zero_lmhead_cert_skip_gate(
    const float* s_prev,
    const uint16_t* hi_cur,
    const uint8_t* lo_cur,
    const float* read_logit,
    const float* norm_w,
    float norm_eps,
    const uint8_t* pre_mask,
    const int32_t* pair_es,
    uint8_t* cert_mask,
    int32_t* p3_skip_all,
    float r_max,
    float eps_tv,
    float banach_l,
    int M,
    cudaStream_t stream)
{
    if (!s_prev || !hi_cur || !lo_cur || !cert_mask || !p3_skip_all || M <= 0) return;
    dev_detail::v4_zero_lmhead_cert_skip_gate_kernel<<<1, 256, 0, stream>>>(
        s_prev, hi_cur, lo_cur, read_logit, norm_w, norm_eps,
        pre_mask, pair_es, cert_mask, p3_skip_all, r_max, eps_tv, banach_l, M);
}

#endif // __HIPCC__ || __CUDACC__

#undef NEFON_V4_HD
} // namespace hf::nemochonk::v4_nested

// Wave-76A IntactKV: strict 32-hex parser for NEFON_PREFIX_FP_OVERRIDE (128-bit Hash128 hi:lo).
namespace hf::nemochonk {
inline bool parse_prefix_fp_override_hex32(const char* s, uint64_t& hi_out, uint64_t& lo_out) noexcept {
    if (!s) return false;
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 32; ++i) {
        const char c = s[i];
        uint64_t nib = 0;
        if (c >= '0' && c <= '9') nib = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nib = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') nib = static_cast<uint64_t>(c - 'A' + 10);
        else return false;
        if (i < 16) hi = (hi << 4) | nib;
        else lo = (lo << 4) | nib;
    }
    if (s[32] != '\0') return false;
    hi_out = hi;
    lo_out = lo;
    return true;
}
} // namespace hf::nemochonk
