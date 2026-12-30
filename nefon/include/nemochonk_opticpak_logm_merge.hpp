#pragma once
// Invention X: OpticPak-Patch-Prune-RD (NoPE-DSA Weighted-LogM +ln(m) KV Merge)
// Formal specification: n8_5_neon_wave8_inventions_xyz.md & CoreV8Wave8InventionsProofs.lean (X1-X5)
// Ported from nemochonk-lab Carbon-hardened reference (e8fda8a) for MegaSlot Wave-95.
//
// Dependency-free C++20 / HIP-ready header implementing:
//   - LogMMergeConfig with fail-closed validation blocking naive_drop (X1),
//     pre_trunk_global (X4 / GDP-H3 2D UI grounding), vit_rope_internal (X4),
//     and un-opted-in Row-RLE (gated on ScreenSpot-v2 click accuracy).
//   - compute_gdp_beta_eff(beta, m) = 1 - (1 - beta)^m via -expm1(m * log1p(-beta))
//     for IEEE-754 FP64 accuracy down to ~1e-16 (Theorem X4 Part 3).
//   - merge_nope_dsa_kv_post_prefill_raw(...) with exact zero-error identity at delta = 0 (X1),
//     FP64-accumulated mean values v_c for second-order O(eta^2) cancellation (X2),
//     key centroids k_bar minimizing variance and canceling O(delta_k) bias (X3),
//     and log_m_bias = logf(float(m_c)).
//   - MegaSlot host codec & span helpers:
//       * Exact bit-compatible K4V2 / EDEN-K4V2 256-byte row unpack/pack (240 B payload, 0 ABI change)
//       * Per-frame [IMG]=10 span extractor (never drops text, [IMG_BREAK]=12, [IMG_END]=13)
//       * Contiguous [IMG] run extractor (for future in-stream Row-RLE)
//       * In-place canonical-anchor + -inf tombstone span merger & compacted visual KV builder
//       * Registry delta range clamp helper ([0.0, 0.25] env -> [0.0, kSafeDeltaMax=0.05])

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <algorithm>
#include <utility>
#include <vector>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEMOCHONK_OPTICPAK_HD __host__ __device__
#else
#define NEMOCHONK_OPTICPAK_HD
#endif

namespace hf::nemochonk::opticpak_logm {

// Exact OpticPak 756x756 / Core v7.5-S / v8 NoPE-DSA constants (§1.1).
inline constexpr uint32_t kPatchSize = 14u;
inline constexpr uint32_t kSpatialMerge = 2u;
inline constexpr uint32_t kMergeUnitPx = kPatchSize * kSpatialMerge;  // 28 px
inline constexpr uint32_t kDefaultImgTokensPerFrame = 27u * 17u;      // 459 [IMG]
inline constexpr uint32_t kImgTokenId = 10u;
inline constexpr uint32_t kImgBreakTokenId = 12u;
inline constexpr uint32_t kImgEndTokenId = 13u;

inline constexpr uint32_t kNoPeDsaLayers = 8u;
inline constexpr uint32_t kGdpH3Layers = 32u;
inline constexpr uint32_t kNoPeDsaHeadDim = 256u;
inline constexpr uint32_t kNoPeDsaRopeHeadDim = 0u;
inline constexpr uint32_t kK4V2BytesPerTokLayer = 240u;
inline constexpr uint32_t kK4V2RowStrideBytes = 256u;
inline constexpr uint32_t kInt4IdxBytesPerTokLayer = 72u;
inline constexpr uint32_t kTotalBytesPerTok =
    kNoPeDsaLayers * (kK4V2BytesPerTokLayer + kInt4IdxBytesPerTokLayer);  // 2496 B/tok

inline constexpr double kDefaultDeltaMax = 0.03;
inline constexpr double kSafeDeltaMin = 0.0;
inline constexpr double kSafeDeltaMax = 0.05;
inline constexpr double kRegistryDeltaMax = 0.25;
inline constexpr double kDefaultEnvDelta = 0.05;
inline constexpr uint32_t kDefaultMaxMergeRun = 4096u;
inline constexpr float kLogmTombstoneBias = -std::numeric_limits<float>::infinity();
inline constexpr int32_t kLogmCanonKeep = -1;
inline constexpr uint32_t kAvDefaultMCap = 2u;
inline constexpr double kAvDefaultEnvDelta = 0.05;
inline constexpr uint32_t kAvCompactSigDim = 8u;              // 8 band-pooled FP16 values = 16 B/cell/layer
inline constexpr std::size_t kAvMaxTrackedAliases = 1024u;  // <= 8 KiB bounded 1-hop alias table

// Exact EDEN-unbiased Lloyd-Max codebooks matching nemochonk_kernels.cu (0-bit ABI change).
inline constexpr float kEdenLloydMax2b[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr float kEdenLloydMax4b[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

enum class MergeMode : uint8_t {
    PostPrefillNoPeLogM = 0,  // UNCONDITIONAL GO (0 training, 0 grounding risk)
    RowRleNoPeGdpH3 = 1,      // CONDITIONAL GO (requires enable_row_rle = true)
    NaiveDrop = 2,            // HARD KILL (violates X1: omits +ln(m) bias)
    PreTrunkGlobal = 3,       // HARD KILL (violates X4 / GDP-H3 2D UI grounding)
    VitRopeInternal = 4,      // HARD KILL (violates X4: 2D-RoPE phase-dispersion floor)
};

enum class MergeStatus : uint8_t {
    Ok = 0,
    ErrInvalidDelta = 1,
    ErrInvalidMaxMergeRun = 2,
    ErrKilledNaiveDrop = 3,
    ErrKilledPreTrunkGlobal = 4,
    ErrKilledVitRopeInternal = 5,
    ErrRowRleNotEnabled = 6,
    ErrInvalidMode = 7,
    ErrModeMismatch = 8,
    ErrInvalidShape = 9,
    ErrNullPointer = 10,
    ErrInsufficientCapacity = 11,
    ErrNonFiniteInput = 12,
};

[[nodiscard]] NEMOCHONK_OPTICPAK_HD constexpr std::string_view status_message(MergeStatus status) noexcept {
    switch (status) {
        case MergeStatus::Ok:
            return "ok";
        case MergeStatus::ErrInvalidDelta:
            return "delta_max must be finite and within safe range [0.0, 0.05]";
        case MergeStatus::ErrInvalidMaxMergeRun:
            return "max_merge_run must be >= 1";
        case MergeStatus::ErrKilledNaiveDrop:
            return "HARD KILL (Theorem X1): naive_drop omits +ln(m) logit bias and corrupts attention";
        case MergeStatus::ErrKilledPreTrunkGlobal:
            return "HARD KILL (Theorem X4): pre_trunk_global breaks GDP-H3 sequential 2D (x,y) UI grounding";
        case MergeStatus::ErrKilledVitRopeInternal:
            return "HARD KILL (Theorem X4): vit_rope_internal hits 2D-RoPE dispersion floor (1-gamma)*||k||^2";
        case MergeStatus::ErrRowRleNotEnabled:
            return "Row-RLE is CONDITIONAL GO (ScreenSpot-v2 click gate): set enable_row_rle = true explicitly";
        case MergeStatus::ErrInvalidMode:
            return "unknown MergeMode";
        case MergeStatus::ErrModeMismatch:
            return "config.mode does not match the invoked merge entry point";
        case MergeStatus::ErrInvalidShape:
            return "d_k and d_v must be >= 1";
        case MergeStatus::ErrNullPointer:
            return "non-null buffer required when num_tokens > 0";
        case MergeStatus::ErrInsufficientCapacity:
            return "caller-provided scratch or output buffer capacity is too small";
        case MergeStatus::ErrNonFiniteInput:
            return "input keys/values contain NaN or Inf";
    }
    return "unknown MergeStatus";
}

[[nodiscard]] NEMOCHONK_OPTICPAK_HD constexpr bool is_finite_double(double x) noexcept {
    // Constexpr-safe IEEE-754 finiteness check (handles NaN, +Inf, -Inf in constant expressions on GCC/Clang/HIP).
    return (x == x) &&
           (x < std::numeric_limits<double>::infinity()) &&
           (x > -std::numeric_limits<double>::infinity());
}

// Clamp NEFON_OPTICPAK_LOGM_DELTA (registry range [0.0, 0.25]) into the proven safe range [0.0, kSafeDeltaMax].
// Non-finite inputs fail closed to kDefaultEnvDelta (0.05) and set *was_clamped = true.
[[nodiscard]] NEMOCHONK_OPTICPAK_HD constexpr double clamp_env_delta_to_safe(
    double raw_delta, bool* was_clamped = nullptr) noexcept {
    if (!is_finite_double(raw_delta)) {
        if (was_clamped != nullptr) *was_clamped = true;
        return kDefaultEnvDelta;
    }
    if (raw_delta < kSafeDeltaMin) {
        if (was_clamped != nullptr) *was_clamped = true;
        return kSafeDeltaMin;
    }
    if (raw_delta > kSafeDeltaMax) {
        if (was_clamped != nullptr) *was_clamped = true;
        return kSafeDeltaMax;
    }
    if (was_clamped != nullptr) *was_clamped = false;
    return raw_delta;
}

struct LogMMergeConfig {
    double delta_max = kDefaultDeltaMax;
    uint32_t max_merge_run = kDefaultMaxMergeRun;
    bool enable_row_rle = false;
    MergeMode mode = MergeMode::PostPrefillNoPeLogM;

    [[nodiscard]] NEMOCHONK_OPTICPAK_HD constexpr MergeStatus fail_closed_validate() const noexcept {
        switch (mode) {
            case MergeMode::NaiveDrop:
                return MergeStatus::ErrKilledNaiveDrop;
            case MergeMode::PreTrunkGlobal:
                return MergeStatus::ErrKilledPreTrunkGlobal;
            case MergeMode::VitRopeInternal:
                return MergeStatus::ErrKilledVitRopeInternal;
            case MergeMode::RowRleNoPeGdpH3:
                if (!enable_row_rle) {
                    return MergeStatus::ErrRowRleNotEnabled;
                }
                break;
            case MergeMode::PostPrefillNoPeLogM:
                break;
            default:
                return MergeStatus::ErrInvalidMode;
        }
        if (!is_finite_double(delta_max) || delta_max < kSafeDeltaMin || delta_max > kSafeDeltaMax) {
            return MergeStatus::ErrInvalidDelta;
        }
        if (max_merge_run < 1u) {
            return MergeStatus::ErrInvalidMaxMergeRun;
        }
        return MergeStatus::Ok;
    }
};

// Exact GDP-H3 consecutive run-length write gate (Theorem X4 Part 3):
//   beta_eff(m) = 1 - (1 - beta)^m = -expm1(m * log1p(-beta))
// Avoids catastrophic cancellation for tiny beta (FP64 precision down to ~1e-16).
[[nodiscard]] NEMOCHONK_OPTICPAK_HD inline double compute_gdp_beta_eff(double beta, uint32_t m) noexcept {
    if (!is_finite_double(beta) || beta < 0.0 || beta > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (m == 0u || beta == 0.0) {
        return 0.0;
    }
    if (m == 1u || beta == 1.0) {
        return beta;
    }
    const double result = -std::expm1(static_cast<double>(m) * std::log1p(-beta));
    if (result < 0.0) {
        return 0.0;
    }
    if (result > 1.0) {
        return 1.0;
    }
    return result;
}

// Exact log-multiplicity logit bias ln(m_c) (Theorem X1).
[[nodiscard]] NEMOCHONK_OPTICPAK_HD inline float compute_log_m_bias_f32(uint32_t m_c) noexcept {
    return (m_c <= 1u) ? 0.0f : std::log(static_cast<float>(m_c));
}

// Allocation-free, HIP-friendly core for Post-Prefill NoPE-DSA Weighted-LogM KV merging.
//
// Buffer requirements (when num_tokens > 0):
//   - keys:                  [num_tokens * d_k]
//   - values:                [num_tokens * d_v]
//   - out_keys:              capacity >= num_tokens * d_k
//   - out_values:            capacity >= num_tokens * d_v
//   - out_multiplicities:    capacity >= num_tokens
//   - out_log_m_bias:        capacity >= num_tokens
//   - out_token_to_cluster:  optional (may be nullptr), else capacity >= num_tokens
//   - scratch_anchors:       capacity >= num_tokens * d_k
//   - scratch_k_sum_f64:     capacity >= num_tokens * d_k
//   - scratch_v_sum_f64:     capacity >= num_tokens * d_v
//   - out_merged_count:      non-null output scalar
//
// Guarantees:
//   - Calls cfg.fail_closed_validate() first; leaves outputs untouched on error.
//   - Enforces cfg.mode == MergeMode::PostPrefillNoPeLogM.
//   - Overflow-checks num_tokens * d_k and num_tokens * d_v before indexing.
//   - At delta_max == 0.0: exact key equality (dist_sq == 0.0), verbatim anchor keys,
//     exact FP64-accumulated mean values (X2 second-order cancellation), exact ln(m_c) bias (X1).
//   - At 0.0 < delta_max <= 0.05: greedy nearest-eligible anchor ball (||k_i - anchor||_2 <= delta_max),
//     centroid keys k_bar (X3 Pythagoras & first-order partition cancellation), mean values v_c (X2).
[[nodiscard]] NEMOCHONK_OPTICPAK_HD inline MergeStatus merge_nope_dsa_kv_post_prefill_raw(
    const float* keys,
    const float* values,
    std::size_t num_tokens,
    std::size_t d_k,
    std::size_t d_v,
    const LogMMergeConfig& cfg,
    float* out_keys,
    float* out_values,
    uint32_t* out_multiplicities,
    float* out_log_m_bias,
    uint32_t* out_token_to_cluster,
    float* scratch_anchors,
    double* scratch_k_sum_f64,
    double* scratch_v_sum_f64,
    std::size_t* out_merged_count) noexcept {
    const MergeStatus cfg_status = cfg.fail_closed_validate();
    if (cfg_status != MergeStatus::Ok) {
        return cfg_status;
    }
    if (cfg.mode != MergeMode::PostPrefillNoPeLogM) {
        return MergeStatus::ErrModeMismatch;
    }
    if (out_merged_count == nullptr) {
        return MergeStatus::ErrNullPointer;
    }
    if (d_k == 0u || d_v == 0u) {
        return MergeStatus::ErrInvalidShape;
    }
    if (num_tokens == 0u) {
        *out_merged_count = 0u;
        return MergeStatus::Ok;
    }
    if (num_tokens > std::numeric_limits<uint32_t>::max() ||
        num_tokens > std::numeric_limits<std::size_t>::max() / d_k ||
        num_tokens > std::numeric_limits<std::size_t>::max() / d_v) {
        return MergeStatus::ErrInsufficientCapacity;
    }
    if (keys == nullptr || values == nullptr || out_keys == nullptr || out_values == nullptr ||
        out_multiplicities == nullptr || out_log_m_bias == nullptr ||
        scratch_anchors == nullptr || scratch_k_sum_f64 == nullptr ||
        scratch_v_sum_f64 == nullptr) {
        return MergeStatus::ErrNullPointer;
    }

    // Fail-closed finiteness validation over inputs before mutating any outputs.
    const std::size_t total_k = num_tokens * d_k;
    const std::size_t total_v = num_tokens * d_v;
    for (std::size_t i = 0u; i < total_k; ++i) {
        if (!std::isfinite(keys[i])) {
            return MergeStatus::ErrNonFiniteInput;
        }
    }
    for (std::size_t i = 0u; i < total_v; ++i) {
        if (!std::isfinite(values[i])) {
            return MergeStatus::ErrNonFiniteInput;
        }
    }

    const bool exact_zero = (cfg.delta_max == 0.0);
    const double delta_sq = cfg.delta_max * cfg.delta_max;
    std::size_t n_clusters = 0u;

    for (std::size_t i = 0u; i < num_tokens; ++i) {
        const float* ki = keys + i * d_k;
        const float* vi = values + i * d_v;

        std::size_t best_c = n_clusters;
        double best_dist_sq = std::numeric_limits<double>::infinity();

        for (std::size_t c = 0u; c < n_clusters; ++c) {
            if (out_multiplicities[c] >= cfg.max_merge_run) {
                continue;
            }
            const float* ac = scratch_anchors + c * d_k;
            double d2 = 0.0;
            bool match = true;
            for (std::size_t j = 0u; j < d_k; ++j) {
                const double diff = static_cast<double>(ki[j]) - static_cast<double>(ac[j]);
                if (exact_zero && diff != 0.0) {
                    match = false;
                    break;
                }
                d2 += diff * diff;
            }
            if (!match) {
                continue;
            }
            if (exact_zero) {
                best_c = c;
                best_dist_sq = 0.0;
                break;
            }
            if (d2 <= delta_sq && d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_c = c;
            }
        }

        if (best_c == n_clusters) {
            float* ac = scratch_anchors + n_clusters * d_k;
            double* ks = scratch_k_sum_f64 + n_clusters * d_k;
            double* vs = scratch_v_sum_f64 + n_clusters * d_v;
            for (std::size_t j = 0u; j < d_k; ++j) {
                ac[j] = ki[j];
                ks[j] = static_cast<double>(ki[j]);
            }
            for (std::size_t j = 0u; j < d_v; ++j) {
                vs[j] = static_cast<double>(vi[j]);
            }
            out_multiplicities[n_clusters] = 1u;
            if (out_token_to_cluster != nullptr) {
                out_token_to_cluster[i] = static_cast<uint32_t>(n_clusters);
            }
            ++n_clusters;
        } else {
            double* ks = scratch_k_sum_f64 + best_c * d_k;
            double* vs = scratch_v_sum_f64 + best_c * d_v;
            for (std::size_t j = 0u; j < d_k; ++j) {
                ks[j] += static_cast<double>(ki[j]);
            }
            for (std::size_t j = 0u; j < d_v; ++j) {
                vs[j] += static_cast<double>(vi[j]);
            }
            out_multiplicities[best_c] += 1u;
            if (out_token_to_cluster != nullptr) {
                out_token_to_cluster[i] = static_cast<uint32_t>(best_c);
            }
        }
    }

    // Finalize exact representatives:
    //   - m_c == 1 or exact_zero: preserve anchor keys verbatim (zero rounding drift at delta = 0).
    //   - m_c > 1 and delta_max > 0: centroid key k_bar = sum(k) / m_c (Theorem X3).
    //   - Always mean value v_c = sum(v) / m_c (Theorem X2 second-order cancellation).
    //   - log_m_bias[c] = logf(float(m_c)) (Theorem X1).
    for (std::size_t c = 0u; c < n_clusters; ++c) {
        const uint32_t m_c = out_multiplicities[c];
        const double m_d = static_cast<double>(m_c);
        const float* ac = scratch_anchors + c * d_k;
        const double* ks = scratch_k_sum_f64 + c * d_k;
        const double* vs = scratch_v_sum_f64 + c * d_v;
        float* ko = out_keys + c * d_k;
        float* vo = out_values + c * d_v;

        if (m_c == 1u || exact_zero) {
            for (std::size_t j = 0u; j < d_k; ++j) {
                ko[j] = ac[j];
            }
        } else {
            for (std::size_t j = 0u; j < d_k; ++j) {
                ko[j] = static_cast<float>(ks[j] / m_d);
            }
        }
        if (m_c == 1u) {
            for (std::size_t j = 0u; j < d_v; ++j) {
                vo[j] = static_cast<float>(vs[j]);
            }
        } else {
            for (std::size_t j = 0u; j < d_v; ++j) {
                vo[j] = static_cast<float>(vs[j] / m_d);
            }
        }
        out_log_m_bias[c] = compute_log_m_bias_f32(m_c);
    }

    *out_merged_count = n_clusters;
    return MergeStatus::Ok;
}

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

namespace detail {

inline uint16_t logm_f32_to_fp16_rne(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu);
    const uint32_t man = x & 0x007FFFFFu;
    if (exp == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    const int32_t e10 = exp - 127 + 15;
    if (e10 >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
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

inline float logm_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h & 0x7C00u) >> 10;
    const uint32_t man = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t m = man;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                ++e;
            }
            bits = sign | ((127u - 15u - e + 1u) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int logm_round_clamp_int(float x, float lo, float hi) noexcept {
    const float c = std::min(std::max(x, lo), hi);
    return static_cast<int>(std::rint(c));
}

inline uint32_t logm_eden_quantize_2b(float u) noexcept {
    if (u < 0.0f) return (u < -0.9815988f) ? 0u : 1u;
    return (u < 0.9815988f) ? 2u : 3u;
}

inline uint32_t logm_eden_quantize_4b(float u) noexcept {
    if (u < 0.0f) {
        if (u < -1.0992858f) {
            if (u < -1.8435318f) return (u < -2.4008034f) ? 0u : 1u;
            return (u < -1.4371388f) ? 2u : 3u;
        }
        if (u < -0.5224037f) return (u < -0.7995498f) ? 4u : 5u;
        return (u < -0.2582217f) ? 6u : 7u;
    }
    if (u < 1.0992858f) {
        if (u < 0.5224037f) return (u < 0.2582217f) ? 8u : 9u;
        return (u < 0.7995498f) ? 10u : 11u;
    }
    if (u < 1.8435318f) return (u < 1.4371388f) ? 12u : 13u;
    return (u < 2.4008034f) ? 14u : 15u;
}

}  // namespace detail

// Unpack a 256-byte uniform K4V2 row (240 B payload + 16 B pad) matching nemochonk_kernels.cu.
[[nodiscard]] inline bool unpack_k4v2_uniform_row_256(
    const uint8_t row[kK4V2RowStrideBytes],
    float k_out[kNoPeDsaHeadDim],
    float v_out[kNoPeDsaHeadDim]) noexcept {
    if (row == nullptr || k_out == nullptr || v_out == nullptr) return false;
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint16_t ks_bits = 0u, vs_bits = 0u, vz_bits = 0u;
        std::memcpy(&ks_bits, row + 192u + g * 2u, sizeof(uint16_t));
        std::memcpy(&vs_bits, row + 208u + g * 2u, sizeof(uint16_t));
        std::memcpy(&vz_bits, row + 224u + g * 2u, sizeof(uint16_t));
        const float ks = detail::logm_fp16_to_f32(ks_bits);
        const float vs = detail::logm_fp16_to_f32(vs_bits);
        const float vz = detail::logm_fp16_to_f32(vz_bits);
        if (!std::isfinite(ks) || !std::isfinite(vs) || !std::isfinite(vz)) return false;
        for (uint32_t t = 0u; t < 32u; ++t) {
            const uint32_t d = g * 32u + t;
            const uint32_t lane = d >> 3;
            const uint32_t i = d & 7u;
            uint32_t k_raw = 0u;
            uint16_t v_raw = 0u;
            std::memcpy(&k_raw, row + lane * 4u, sizeof(uint32_t));
            std::memcpy(&v_raw, row + 128u + lane * 2u, sizeof(uint16_t));
            k_out[d] = (static_cast<float>((k_raw >> (i * 4u)) & 0xFu) - 8.0f) * ks;
            v_out[d] = std::fma(static_cast<float>((v_raw >> (i * 2u)) & 3u), vs, vz);
        }
    }
    return true;
}

// Pack 256-dim (k, v) into exact 256-byte uniform K4V2 row (240 B payload + 16 B zero pad).
[[nodiscard]] inline bool pack_k4v2_uniform_row_256(
    const float k_in[kNoPeDsaHeadDim],
    const float v_in[kNoPeDsaHeadDim],
    uint8_t row_out[kK4V2RowStrideBytes]) noexcept {
    if (k_in == nullptr || v_in == nullptr || row_out == nullptr) return false;
    std::memset(row_out, 0, kK4V2RowStrideBytes);
    for (uint32_t d = 0u; d < kNoPeDsaHeadDim; ++d) {
        if (!std::isfinite(k_in[d]) || !std::isfinite(v_in[d])) return false;
    }
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t base = g * 32u;
        float amax = 0.0f;
        float vmin = v_in[base];
        float vmax = v_in[base];
        for (uint32_t t = 0u; t < 32u; ++t) {
            const float kv = k_in[base + t];
            const float vv = v_in[base + t];
            amax = std::max(amax, std::fabs(kv));
            vmin = std::min(vmin, vv);
            vmax = std::max(vmax, vv);
        }
        const float raw_ks = std::min(std::max(amax * (1.0f / 7.0f), 1e-6f), 65504.0f);
        const uint16_t ks_bits = detail::logm_f32_to_fp16_rne(raw_ks);
        const float ks = detail::logm_fp16_to_f32(ks_bits);
        const float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        const uint16_t vz_bits = detail::logm_f32_to_fp16_rne(std::min(std::max(vmin, -65504.0f), 65504.0f));
        const float vz = detail::logm_fp16_to_f32(vz_bits);
        const float raw_vs = std::min(std::max((vmax - vz) * (1.0f / 3.0f), 1e-6f), 65504.0f);
        const uint16_t vs_bits = detail::logm_f32_to_fp16_rne(raw_vs);
        const float vs = detail::logm_fp16_to_f32(vs_bits);
        const float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        std::memcpy(row_out + 192u + g * 2u, &ks_bits, sizeof(uint16_t));
        std::memcpy(row_out + 208u + g * 2u, &vs_bits, sizeof(uint16_t));
        std::memcpy(row_out + 224u + g * 2u, &vz_bits, sizeof(uint16_t));

        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t lane = g * 4u + sub;
            const uint32_t d0 = lane * 8u;
            uint32_t k_packed = 0u;
            uint16_t v_packed = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t qk = static_cast<uint32_t>(
                    detail::logm_round_clamp_int(k_in[d0 + i] * inv_ks, -7.0f, 7.0f) + 8) & 0xFu;
                const uint32_t qv = static_cast<uint32_t>(
                    detail::logm_round_clamp_int((v_in[d0 + i] - vz) * inv_vs, 0.0f, 3.0f)) & 3u;
                k_packed |= (qk << (i * 4u));
                v_packed |= static_cast<uint16_t>(qv << (i * 2u));
            }
            std::memcpy(row_out + lane * 4u, &k_packed, sizeof(uint32_t));
            std::memcpy(row_out + 128u + lane * 2u, &v_packed, sizeof(uint16_t));
        }
    }
    return true;
}

// Unpack a 256-byte EDEN-K4V2 row directly in its WHT-256 rotated basis.
// Because FWHT-256 * Rademacher is an orthogonal isometry, L2 distances and centroids
// in the rotated basis are mathematically identical to the unrotated basis.
[[nodiscard]] inline bool unpack_k4v2_eden_row_256(
    const uint8_t row[kK4V2RowStrideBytes],
    float k_rot_out[kNoPeDsaHeadDim],
    float v_rot_out[kNoPeDsaHeadDim]) noexcept {
    if (row == nullptr || k_rot_out == nullptr || v_rot_out == nullptr) return false;
    uint16_t ks_bits = 0u, vs_bits = 0u;
    std::memcpy(&ks_bits, row + 192u, sizeof(uint16_t));
    std::memcpy(&vs_bits, row + 208u, sizeof(uint16_t));
    float ks = detail::logm_fp16_to_f32(ks_bits);
    float vs = detail::logm_fp16_to_f32(vs_bits);
    if (!std::isfinite(ks)) ks = 0.0f;
    if (!std::isfinite(vs)) vs = 0.0f;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t k_raw = 0u;
        uint16_t v_raw = 0u;
        std::memcpy(&k_raw, row + lane * 4u, sizeof(uint32_t));
        std::memcpy(&v_raw, row + 128u + lane * 2u, sizeof(uint16_t));
        for (uint32_t i = 0u; i < 8u; ++i) {
            k_rot_out[lane * 8u + i] = kEdenLloydMax4b[(k_raw >> (i * 4u)) & 0xFu] * ks;
            v_rot_out[lane * 8u + i] = kEdenLloydMax2b[(v_raw >> (i * 2u)) & 3u] * vs;
        }
    }
    return true;
}

// Pack already-WHT-rotated (k_rot, v_rot) into exact 256-byte EDEN-K4V2 row (240 B payload + 16 B 0).
[[nodiscard]] inline bool pack_k4v2_eden_row_256(
    const float k_rot_in[kNoPeDsaHeadDim],
    const float v_rot_in[kNoPeDsaHeadDim],
    uint8_t row_out[kK4V2RowStrideBytes]) noexcept {
    if (k_rot_in == nullptr || v_rot_in == nullptr || row_out == nullptr) return false;
    std::memset(row_out, 0, kK4V2RowStrideBytes);
    for (uint32_t d = 0u; d < kNoPeDsaHeadDim; ++d) {
        if (!std::isfinite(k_rot_in[d]) || !std::isfinite(v_rot_in[d])) return false;
    }

    auto pack_vec = [&](const float* src, bool is_key) noexcept -> uint16_t {
        double ss = 0.0;
        for (uint32_t d = 0u; d < kNoPeDsaHeadDim; ++d) {
            const double y = static_cast<double>(src[d]);
            ss += y * y;
        }
        const double sigma = std::sqrt(ss) * 0.0625;  // / sqrt(256)
        if (!(sigma > 1.0e-12) || !std::isfinite(sigma)) {
            return 0u;
        }
        const double inv_sigma = 1.0 / sigma;
        double uu = 0.0;
        double u_uhat = 0.0;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t k_packed = 0u;
            uint16_t v_packed = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const double u = static_cast<double>(src[lane * 8u + i]) * inv_sigma;
                uu += u * u;
                if (is_key) {
                    const uint32_t c = detail::logm_eden_quantize_4b(static_cast<float>(u));
                    k_packed |= (c & 0x0Fu) << (i * 4u);
                    u_uhat += u * static_cast<double>(kEdenLloydMax4b[c]);
                } else {
                    const uint32_t c = detail::logm_eden_quantize_2b(static_cast<float>(u));
                    v_packed |= static_cast<uint16_t>((c & 0x03u) << (i * 2u));
                    u_uhat += u * static_cast<double>(kEdenLloydMax2b[c]);
                }
            }
            if (is_key) {
                std::memcpy(row_out + lane * 4u, &k_packed, sizeof(uint32_t));
            } else {
                std::memcpy(row_out + 128u + lane * 2u, &v_packed, sizeof(uint16_t));
            }
        }
        double alpha = 1.0;
        if (std::isfinite(uu) && std::isfinite(u_uhat) && u_uhat > 1.0e-12) {
            alpha = uu / u_uhat;
        }
        if (!std::isfinite(alpha)) alpha = 1.0;
        alpha = std::min(std::max(alpha, 0.5), 2.0);
        double s_eff = alpha * sigma;
        if (!std::isfinite(s_eff)) s_eff = 0.0;
        s_eff = std::min(std::max(s_eff, 0.0), 65504.0);
        return detail::logm_f32_to_fp16_rne(static_cast<float>(s_eff));
    };

    const uint16_t ks_bits = pack_vec(k_rot_in, true);
    const uint16_t vs_bits = pack_vec(v_rot_in, false);
    for (uint32_t g = 0u; g < 8u; ++g) {
        std::memcpy(row_out + 192u + g * 2u, &ks_bits, sizeof(uint16_t));
        std::memcpy(row_out + 208u + g * 2u, &vs_bits, sizeof(uint16_t));
    }
    return true;
}

struct ImgTokenRun {
    int32_t start = 0;  // inclusive token index in prompt_ids
    int32_t len = 0;    // count of contiguous [IMG]=10 tokens
};

// Extract strictly contiguous [IMG]=10 runs inside [span_start, span_start + span_len).
// Never includes [IMG_BREAK]=12, [IMG_END]=13, text, or special tokens.
inline void extract_contiguous_img_runs(
    const int64_t* tokens,
    int n_tokens,
    int32_t span_start,
    int32_t span_len,
    std::vector<ImgTokenRun>& out_runs) {
    out_runs.clear();
    if (tokens == nullptr || n_tokens <= 0 || span_start < 0 || span_len <= 0) return;
    if (span_start >= n_tokens) return;
    const int32_t clamped_len = std::min(span_len, n_tokens - span_start);
    const int32_t end = span_start + clamped_len;
    int32_t p = span_start;
    while (p < end) {
        if (tokens[p] != static_cast<int64_t>(kImgTokenId)) {
            ++p;
            continue;
        }
        const int32_t run_start = p;
        while (p < end && tokens[p] == static_cast<int64_t>(kImgTokenId)) {
            ++p;
        }
        out_runs.push_back(ImgTokenRun{run_start, p - run_start});
    }
}

// Extract strictly verified [IMG]=10 positions belonging to one image span.
// Cross-checks against override_seq_pos when provided, and never includes
// [IMG_BREAK]=12, [IMG_END]=13, text, or special tokens.
inline bool extract_frame_img_positions(
    const int64_t* tokens,
    int n_tokens,
    int32_t span_start,
    int32_t span_len,
    const std::vector<int32_t>* override_seq_pos,
    std::vector<int32_t>& out_positions) {
    out_positions.clear();
    if (tokens == nullptr || n_tokens <= 0 || span_start < 0 || span_len <= 0) return false;
    if (span_start >= n_tokens || span_len > n_tokens - span_start) return false;
    const int32_t span_end = span_start + span_len;
    if (override_seq_pos != nullptr) {
        for (int32_t p : *override_seq_pos) {
            if (p < span_start) continue;
            if (p >= span_end) break;
            if (p < 0 || p >= n_tokens || tokens[p] != static_cast<int64_t>(kImgTokenId)) {
                out_positions.clear();
                return false;
            }
            if (!out_positions.empty() && p <= out_positions.back()) {
                out_positions.clear();
                return false;
            }
            out_positions.push_back(p);
        }
    } else {
        for (int32_t p = span_start; p < span_end; ++p) {
            if (tokens[p] == static_cast<int64_t>(kImgTokenId)) {
                out_positions.push_back(p);
            }
        }
    }
    return true;
}

struct LogmSpanMergeStats {
    std::size_t input_img_tokens = 0u;
    std::size_t merged_img_tokens = 0u;
    std::size_t dropped_img_tokens = 0u;
    std::size_t input_kv_bytes = 0u;   // payload bytes (240 B/tok/layer)
    std::size_t merged_kv_bytes = 0u;  // payload bytes + 4 B/tok/layer log_m_bias side array
    std::size_t saved_kv_bytes = 0u;

    [[nodiscard]] double token_reduction_pct() const noexcept {
        if (input_img_tokens == 0u) return 0.0;
        return 100.0 * static_cast<double>(dropped_img_tokens) / static_cast<double>(input_img_tokens);
    }

    [[nodiscard]] double kv_byte_reduction_pct() const noexcept {
        if (input_kv_bytes == 0u || merged_kv_bytes >= input_kv_bytes) return 0.0;
        return 100.0 * static_cast<double>(input_kv_bytes - merged_kv_bytes) / static_cast<double>(input_kv_bytes);
    }
};

// Host C++20 convenience wrapper allocating scratch and resizing outputs tightly.
struct MergedNoPeDsaKv {
    std::size_t num_input_tokens = 0u;
    std::size_t num_merged_tokens = 0u;
    std::size_t d_k = 0u;
    std::size_t d_v = 0u;
    std::vector<float> keys;                  // [num_merged_tokens * d_k]
    std::vector<float> values;                // [num_merged_tokens * d_v]
    std::vector<uint32_t> multiplicities;     // [num_merged_tokens]
    std::vector<float> log_m_bias;            // [num_merged_tokens], logf(float(m_c))
    std::vector<uint32_t> token_to_cluster;   // [num_input_tokens]
};

[[nodiscard]] inline MergeStatus merge_nope_dsa_kv_post_prefill(
    const float* keys,
    const float* values,
    std::size_t num_tokens,
    std::size_t d_k,
    std::size_t d_v,
    const LogMMergeConfig& cfg,
    MergedNoPeDsaKv& result) {
    const MergeStatus cfg_status = cfg.fail_closed_validate();
    if (cfg_status != MergeStatus::Ok) {
        return cfg_status;
    }
    if (cfg.mode != MergeMode::PostPrefillNoPeLogM) {
        return MergeStatus::ErrModeMismatch;
    }
    if (d_k == 0u || d_v == 0u) {
        return MergeStatus::ErrInvalidShape;
    }
    if (num_tokens == 0u) {
        result = MergedNoPeDsaKv{};
        result.d_k = d_k;
        result.d_v = d_v;
        return MergeStatus::Ok;
    }
    if (num_tokens > std::numeric_limits<uint32_t>::max() ||
        num_tokens > std::numeric_limits<std::size_t>::max() / d_k ||
        num_tokens > std::numeric_limits<std::size_t>::max() / d_v) {
        return MergeStatus::ErrInsufficientCapacity;
    }

    std::vector<float> out_keys(num_tokens * d_k);
    std::vector<float> out_values(num_tokens * d_v);
    std::vector<uint32_t> out_mult(num_tokens, 0u);
    std::vector<float> out_logm(num_tokens, 0.0f);
    std::vector<uint32_t> out_map(num_tokens, 0u);
    std::vector<float> scratch_anchors(num_tokens * d_k);
    std::vector<double> scratch_k_sum(num_tokens * d_k, 0.0);
    std::vector<double> scratch_v_sum(num_tokens * d_v, 0.0);
    std::size_t merged_count = 0u;

    const MergeStatus st = merge_nope_dsa_kv_post_prefill_raw(
        keys,
        values,
        num_tokens,
        d_k,
        d_v,
        cfg,
        out_keys.data(),
        out_values.data(),
        out_mult.data(),
        out_logm.data(),
        out_map.data(),
        scratch_anchors.data(),
        scratch_k_sum.data(),
        scratch_v_sum.data(),
        &merged_count);
    if (st != MergeStatus::Ok) {
        return st;
    }

    out_keys.resize(merged_count * d_k);
    out_values.resize(merged_count * d_v);
    out_mult.resize(merged_count);
    out_logm.resize(merged_count);

    result.num_input_tokens = num_tokens;
    result.num_merged_tokens = merged_count;
    result.d_k = d_k;
    result.d_v = d_v;
    result.keys = std::move(out_keys);
    result.values = std::move(out_values);
    result.multiplicities = std::move(out_mult);
    result.log_m_bias = std::move(out_logm);
    result.token_to_cluster = std::move(out_map);
    return MergeStatus::Ok;
}

// Merge one image span's [IMG]=10 K4V2/EDEN-K4V2 256-byte KV rows in-place for a single NoPE-DSA layer.
// - span_kv:     [span_width * 256 B], covering logical positions [span_base_pos, span_base_pos + span_width)
// - span_bias:   [span_width], float logit bias (+ln(m_c) on cluster anchors, -inf on absorbed dups, 0.0f untouched)
// - span_canon:  [span_width], int32 canonical anchor pos (-1 on active/untouched, anchor_pos on absorbed dups)
// - img_pos:     strictly ascending logical positions of [IMG]=10 tokens within [span_base_pos, span_base_pos + span_width)
// Guarantees:
//   - Non-[IMG] positions (including [IMG_BREAK], [IMG_END], text) are NEVER modified.
//   - Exact duplicate clusters (all member raw 256B rows byte-identical) keep anchor raw bytes verbatim (0-ULP).
//   - Cluster anchor is always the smallest logical position in the cluster (preserves causality).
//   - On any validation/non-finite error, leaves span_kv/span_bias/span_canon untouched.
[[nodiscard]] inline MergeStatus merge_span_kv_k4v2_host(
    uint8_t* span_kv,
    float* span_bias,
    int32_t* span_canon,
    int32_t span_base_pos,
    int32_t span_width,
    const std::vector<int32_t>& img_pos,
    bool eden_unbiased,
    const LogMMergeConfig& cfg,
    LogmSpanMergeStats* out_stats = nullptr) {
    const MergeStatus cfg_st = cfg.fail_closed_validate();
    if (cfg_st != MergeStatus::Ok) return cfg_st;
    if (cfg.mode != MergeMode::PostPrefillNoPeLogM) return MergeStatus::ErrModeMismatch;
    if (span_base_pos < 0 || span_width < 0) return MergeStatus::ErrInvalidShape;
    const std::size_t n_img = img_pos.size();
    if (n_img == 0u) {
        if (out_stats != nullptr) *out_stats = LogmSpanMergeStats{};
        return MergeStatus::Ok;
    }
    if (span_kv == nullptr || span_bias == nullptr || span_canon == nullptr) {
        return MergeStatus::ErrNullPointer;
    }
    if (n_img > static_cast<std::size_t>(span_width)) {
        return MergeStatus::ErrInvalidShape;
    }
    for (std::size_t i = 0u; i < n_img; ++i) {
        const int32_t p = img_pos[i];
        if (p < span_base_pos || p - span_base_pos >= span_width) {
            return MergeStatus::ErrInvalidShape;
        }
        if (i > 0u && p <= img_pos[i - 1u]) {
            return MergeStatus::ErrInvalidShape;
        }
    }

    constexpr std::size_t D = kNoPeDsaHeadDim;
    if (n_img > std::numeric_limits<std::size_t>::max() / D) {
        return MergeStatus::ErrInsufficientCapacity;
    }
    std::vector<float> keys(n_img * D);
    std::vector<float> vals(n_img * D);
    for (std::size_t i = 0u; i < n_img; ++i) {
        const std::size_t rel = static_cast<std::size_t>(img_pos[i] - span_base_pos);
        const uint8_t* row = span_kv + rel * kK4V2RowStrideBytes;
        const bool ok = eden_unbiased
            ? unpack_k4v2_eden_row_256(row, keys.data() + i * D, vals.data() + i * D)
            : unpack_k4v2_uniform_row_256(row, keys.data() + i * D, vals.data() + i * D);
        if (!ok) {
            return MergeStatus::ErrNonFiniteInput;
        }
    }

    MergedNoPeDsaKv merged;
    const MergeStatus mst = merge_nope_dsa_kv_post_prefill(
        keys.data(), vals.data(), n_img, D, D, cfg, merged);
    if (mst != MergeStatus::Ok) {
        return mst;
    }

    const std::size_t n_clusters = merged.num_merged_tokens;
    std::vector<int32_t> anchor_idx(n_clusters, -1);
    std::vector<uint8_t> cluster_raw_equal(n_clusters, 1u);
    std::vector<uint8_t> cluster_v_equal(n_clusters, 1u);
    for (std::size_t i = 0u; i < n_img; ++i) {
        const std::size_t c = merged.token_to_cluster[i];
        const std::size_t rel_i = static_cast<std::size_t>(img_pos[i] - span_base_pos);
        if (anchor_idx[c] < 0) {
            anchor_idx[c] = static_cast<int32_t>(i);
        } else {
            const std::size_t a_i = static_cast<std::size_t>(anchor_idx[c]);
            const std::size_t rel_a = static_cast<std::size_t>(img_pos[a_i] - span_base_pos);
            if (std::memcmp(span_kv + rel_i * kK4V2RowStrideBytes,
                            span_kv + rel_a * kK4V2RowStrideBytes,
                            kK4V2RowStrideBytes) != 0) {
                cluster_raw_equal[c] = 0u;
                for (std::size_t d = 0u; d < D; ++d) {
                    if (vals[i * D + d] != vals[a_i * D + d]) {
                        cluster_v_equal[c] = 0u;
                        break;
                    }
                }
            }
        }
    }

    // Pre-pack all modified cluster centroids before mutating span_kv (fail-closed atomicity).
    std::vector<uint8_t> packed_rows(n_clusters * kK4V2RowStrideBytes, 0u);
    std::vector<uint8_t> use_packed(n_clusters, 0u);
    for (std::size_t c = 0u; c < n_clusters; ++c) {
        const uint32_t m_c = merged.multiplicities[c];
        if (m_c <= 1u || cluster_raw_equal[c] != 0u ||
            (cfg.delta_max == 0.0 && cluster_v_equal[c] != 0u)) {
            continue;
        }
        uint8_t* dst = packed_rows.data() + c * kK4V2RowStrideBytes;
        const bool ok = eden_unbiased
            ? pack_k4v2_eden_row_256(merged.keys.data() + c * D, merged.values.data() + c * D, dst)
            : pack_k4v2_uniform_row_256(merged.keys.data() + c * D, merged.values.data() + c * D, dst);
        if (!ok) {
            return MergeStatus::ErrNonFiniteInput;
        }
        use_packed[c] = 1u;
    }

    // Commit cluster anchors and -inf tombstones.
    for (std::size_t c = 0u; c < n_clusters; ++c) {
        const std::size_t a_i = static_cast<std::size_t>(anchor_idx[c]);
        const std::size_t rel_a = static_cast<std::size_t>(img_pos[a_i] - span_base_pos);
        if (use_packed[c] != 0u) {
            std::memcpy(span_kv + rel_a * kK4V2RowStrideBytes,
                        packed_rows.data() + c * kK4V2RowStrideBytes,
                        kK4V2RowStrideBytes);
        }
        span_bias[rel_a] = merged.log_m_bias[c];
        span_canon[rel_a] = kLogmCanonKeep;
    }
    for (std::size_t i = 0u; i < n_img; ++i) {
        const std::size_t c = merged.token_to_cluster[i];
        const std::size_t a_i = static_cast<std::size_t>(anchor_idx[c]);
        if (i == a_i) continue;
        const std::size_t rel_i = static_cast<std::size_t>(img_pos[i] - span_base_pos);
        span_bias[rel_i] = kLogmTombstoneBias;
        span_canon[rel_i] = img_pos[a_i];
    }

    if (out_stats != nullptr) {
        LogmSpanMergeStats st{};
        st.input_img_tokens = n_img;
        st.merged_img_tokens = n_clusters;
        st.dropped_img_tokens = n_img - n_clusters;
        st.input_kv_bytes = n_img * kK4V2BytesPerTokLayer;
        st.merged_kv_bytes = n_clusters * (kK4V2BytesPerTokLayer + sizeof(float));
        st.saved_kv_bytes = (st.input_kv_bytes > st.merged_kv_bytes)
            ? (st.input_kv_bytes - st.merged_kv_bytes)
            : 0u;
        *out_stats = st;
    }
    return MergeStatus::Ok;
}

// ============================================================================
// Wave-97: Invention AV (AV-BackSub) — Multi-Turn Playwright Visual-Diff Merge
// ============================================================================
// Composes directly on top of Wave-95 Invention X's d_kv_logm_bias_ and d_kv_logm_canon_
// buffers (0 B new VRAM, 0 new GPU kernels):
//   - Turn t (newest screenshot) stays 100% FRESH (0.000 forward deletion, 0.000000 px drift).
//   - Unchanged (r, c) patches in Turn t-1 are tombstoned (-inf bias) and redirected to
//     Turn t's live canonical slot, transferring multiplicity m_new = min(m_cap, m_t + m_{t-1})
//     with m_cap = 2 default (prevents static chrome/navbar logit over-weighting over 20+ turns).
//   - Preserves [IMG_BREAK]=12, [IMG_END]=13, text tokens, and all changed (r, c) regions verbatim.
//   - Strict fail-closed on resized frames (grid_rows/grid_cols mismatch), invalid metadata,
//     disabled flags, and reset/truncate/load transitions.

struct AvBackSubConfig {
    bool enabled = false;
    double av_delta = kAvDefaultEnvDelta;  // clamped to [0.0, kSafeDeltaMax=0.05]
    uint32_t m_cap = kAvDefaultMCap;       // 2u default; 0u = unbounded lossless (Theorem AV1)

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return is_finite_double(av_delta) && av_delta >= kSafeDeltaMin && av_delta <= kSafeDeltaMax;
    }
};

struct AvFrameMeta {
    int32_t grid_rows = 0;
    int32_t grid_cols = 0;
    int32_t num_layers = 0;
    int32_t span_start = 0;
    int32_t span_len = 0;
    int32_t span_base = 0;
    int32_t span_width = 0;
    std::vector<int32_t> img_pos;                 // [n_cells] strictly ascending [IMG]=10 positions
    std::vector<uint64_t> patch_key_hash;         // [num_layers * n_cells]
    std::vector<uint16_t> patch_compact_fp16;     // [num_layers * n_cells * kAvCompactSigDim]
    std::vector<uint16_t> cell_mult;              // [num_layers * n_cells]
    std::vector<int32_t> cell_canon_slot;         // [num_layers * n_cells] effective live slot

    [[nodiscard]] bool empty() const noexcept {
        return grid_rows <= 0 || grid_cols <= 0 || num_layers <= 0 || img_pos.empty();
    }

    [[nodiscard]] std::size_t n_cells() const noexcept {
        return img_pos.size();
    }

    [[nodiscard]] std::size_t host_bytes() const noexcept {
        return sizeof(*this) +
               img_pos.size() * sizeof(int32_t) +
               patch_key_hash.size() * sizeof(uint64_t) +
               patch_compact_fp16.size() * sizeof(uint16_t) +
               cell_mult.size() * sizeof(uint16_t) +
               cell_canon_slot.size() * sizeof(int32_t);
    }

    void clear() noexcept {
        grid_rows = 0;
        grid_cols = 0;
        num_layers = 0;
        span_start = 0;
        span_len = 0;
        span_base = 0;
        span_width = 0;
        img_pos.clear();
        patch_key_hash.clear();
        patch_compact_fp16.clear();
        cell_mult.clear();
        cell_canon_slot.clear();
    }

    void prepare(int32_t rows, int32_t cols, int32_t layers,
                 int32_t s_start, int32_t s_len,
                 const std::vector<int32_t>& positions) {
        clear();
        if (rows <= 0 || cols <= 0 || layers <= 0 || positions.empty()) return;
        const std::size_t cells = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        if (cells != positions.size()) return;
        const std::size_t nl = static_cast<std::size_t>(layers);
        if (cells > std::numeric_limits<std::size_t>::max() / nl) return;
        const std::size_t tot = nl * cells;
        if (tot > std::numeric_limits<std::size_t>::max() / kAvCompactSigDim) return;

        grid_rows = rows;
        grid_cols = cols;
        num_layers = layers;
        span_start = s_start;
        span_len = s_len;
        span_base = positions.front();
        span_width = positions.back() + 1 - span_base;
        img_pos = positions;
        patch_key_hash.assign(tot, 0u);
        patch_compact_fp16.assign(tot * kAvCompactSigDim, 0u);
        cell_mult.assign(tot, 1u);
        cell_canon_slot.assign(tot, -1);
    }
};

struct AvRedirectPatch {
    int32_t pos = -1;
    float new_bias = 0.0f;
    int32_t new_canon = kLogmCanonKeep;
};

struct AvBackSubStats {
    std::size_t grid_cells = 0u;
    std::size_t subsumed_prev_anchors = 0u;
    std::size_t subsumed_prev_cells = 0u;
    std::size_t kept_prev_anchors = 0u;
    std::size_t cur_active_anchors = 0u;
    std::size_t cur_img_tokens = 0u;
    uint32_t max_multiplicity_seen = 1u;
    bool skipped_resize_mismatch = false;
    bool skipped_invalid_meta = false;
};

namespace detail {

[[nodiscard]] inline uint64_t av_hash_row_256(const uint8_t row[kK4V2RowStrideBytes]) noexcept {
    // 64-bit FNV-1a mixed with SplitMix64 finalizer over the full 256-byte row.
    uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0u; i < kK4V2RowStrideBytes; ++i) {
        h ^= static_cast<uint64_t>(row[i]);
        h *= 1099511628211ULL;
    }
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

inline void av_compute_compact_sig_fp16(
    const float k_vec[kNoPeDsaHeadDim],
    uint16_t sig_out[kAvCompactSigDim]) noexcept {
    constexpr uint32_t kBand = kNoPeDsaHeadDim / kAvCompactSigDim;  // 32 dims/band
    for (uint32_t b = 0u; b < kAvCompactSigDim; ++b) {
        double acc = 0.0;
        const uint32_t base = b * kBand;
        for (uint32_t i = 0u; i < kBand; ++i) {
            acc += static_cast<double>(k_vec[base + i]);
        }
        sig_out[b] = logm_f32_to_fp16_rne(static_cast<float>(acc / static_cast<double>(kBand)));
    }
}

[[nodiscard]] inline bool av_compact_sig_match(
    const uint16_t a[kAvCompactSigDim],
    const uint16_t b[kAvCompactSigDim],
    double av_delta) noexcept {
    if (av_delta == 0.0) {
        return std::memcmp(a, b, kAvCompactSigDim * sizeof(uint16_t)) == 0;
    }
    double d2 = 0.0;
    for (uint32_t i = 0u; i < kAvCompactSigDim; ++i) {
        const double diff = static_cast<double>(logm_fp16_to_f32(a[i])) -
                            static_cast<double>(logm_fp16_to_f32(b[i]));
        d2 += diff * diff;
    }
    return d2 <= av_delta * av_delta;
}

[[nodiscard]] inline bool av_kv_rows_match(
    const uint8_t prev_row[kK4V2RowStrideBytes],
    const uint8_t cur_row[kK4V2RowStrideBytes],
    bool eden_unbiased,
    double av_delta) noexcept {
    if (std::memcmp(prev_row, cur_row, kK4V2RowStrideBytes) == 0) {
        return true;
    }
    if (av_delta <= 0.0) {
        return false;
    }
    float pk[kNoPeDsaHeadDim], pv[kNoPeDsaHeadDim];
    float ck[kNoPeDsaHeadDim], cv[kNoPeDsaHeadDim];
    const bool ok_p = eden_unbiased ? unpack_k4v2_eden_row_256(prev_row, pk, pv)
                                    : unpack_k4v2_uniform_row_256(prev_row, pk, pv);
    const bool ok_c = eden_unbiased ? unpack_k4v2_eden_row_256(cur_row, ck, cv)
                                    : unpack_k4v2_uniform_row_256(cur_row, ck, cv);
    if (!ok_p || !ok_c) {
        return false;
    }
    double dk2 = 0.0;
    double dv2 = 0.0;
    for (uint32_t d = 0u; d < kNoPeDsaHeadDim; ++d) {
        const double dk = static_cast<double>(pk[d]) - static_cast<double>(ck[d]);
        const double dv = static_cast<double>(pv[d]) - static_cast<double>(cv[d]);
        dk2 += dk * dk;
        dv2 += dv * dv;
    }
    const double d2_lim = av_delta * av_delta;
    return (dk2 <= d2_lim) && (dv2 <= d2_lim);
}

[[nodiscard]] inline uint32_t av_bias_to_mult(float bias) noexcept {
    if (!std::isfinite(bias) || bias <= 0.0f) return 1u;
    const double m = std::exp(static_cast<double>(bias));
    if (!std::isfinite(m) || m < 1.0) return 1u;
    const double clamped = std::min(m, 65535.0);
    return static_cast<uint32_t>(std::max<long>(1L, std::lround(clamped)));
}

[[nodiscard]] inline uint32_t av_combine_mult(uint32_t m_cur, uint32_t m_prev, uint32_t m_cap) noexcept {
    const uint64_t sum = static_cast<uint64_t>(std::max(1u, m_cur)) +
                         static_cast<uint64_t>(std::max(1u, m_prev));
    if (m_cap == 0u) {
        return static_cast<uint32_t>(std::min<uint64_t>(sum, 65535ULL));
    }
    // Preserve intra-frame Invention X multiplicity if m_cur already exceeds m_cap;
    // cap cross-turn accumulation strictly at m_cap (default 2).
    if (m_cur >= m_cap) {
        return m_cur;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(sum, static_cast<uint64_t>(m_cap)));
}

}  // namespace detail

class AvBackSubSession {
public:
    struct AliasLink {
        int32_t old_pos = -1;
        int32_t target_pos = -1;
    };

    void clear() noexcept {
        prev_.clear();
        for (auto& v : aliases_) v.clear();
        aliases_.clear();
        total_subsumed_anchors_ = 0u;
        total_turns_processed_ = 0u;
        total_resize_resets_ = 0u;
    }

    [[nodiscard]] bool has_prev_frame() const noexcept { return !prev_.empty(); }
    [[nodiscard]] const AvFrameMeta& prev_frame() const noexcept { return prev_; }
    [[nodiscard]] uint64_t total_subsumed_anchors() const noexcept { return total_subsumed_anchors_; }
    [[nodiscard]] uint64_t total_turns_processed() const noexcept { return total_turns_processed_; }
    [[nodiscard]] uint64_t total_resize_resets() const noexcept { return total_resize_resets_; }

    [[nodiscard]] std::size_t host_memory_bytes() const noexcept {
        std::size_t alias_bytes = 0u;
        for (const auto& v : aliases_) alias_bytes += v.size() * sizeof(AliasLink);
        return sizeof(*this) + prev_.host_bytes() + alias_bytes;
    }

    void commit_frame(AvFrameMeta&& next_frame, bool had_resize_reset = false) {
        if (had_resize_reset) {
            ++total_resize_resets_;
            for (auto& v : aliases_) v.clear();
        }
        prev_ = std::move(next_frame);
        if (prev_.num_layers > 0 && aliases_.size() != static_cast<std::size_t>(prev_.num_layers)) {
            aliases_.assign(static_cast<std::size_t>(prev_.num_layers), {});
        }
        ++total_turns_processed_;
    }

    // Apply AV-BackSub for a single NoPE-DSA layer `qo` on top of Turn t's already-prefilled
    // (and optionally Invention-X intra-merged) K4V2/EDEN KV + bias + canon arrays.
    // Turn t's K/V bytes and cur_span_canon are NEVER modified (0.000 forward deletion, 0.0 px drift).
    [[nodiscard]] MergeStatus apply_turn_backsub_layer(
        int qo,
        const AvBackSubConfig& cfg,
        int32_t grid_rows,
        int32_t grid_cols,
        int32_t cur_span_start,
        int32_t cur_span_len,
        const std::vector<int32_t>& cur_img_pos,
        const uint8_t* cur_span_kv,
        float* cur_span_bias,
        const int32_t* cur_span_canon,
        const uint8_t* prev_span_kv,
        float* prev_span_bias,
        int32_t* prev_span_canon,
        bool eden_unbiased,
        AvFrameMeta& next_frame_io,
        std::vector<AvRedirectPatch>& out_extra_chain_patches,
        AvBackSubStats* out_stats = nullptr) {
        if (out_stats != nullptr) *out_stats = AvBackSubStats{};
        out_extra_chain_patches.clear();
        if (!cfg.enabled) return MergeStatus::Ok;
        if (!cfg.is_valid()) return MergeStatus::ErrInvalidDelta;
        if (qo < 0 || next_frame_io.num_layers <= 0 || qo >= next_frame_io.num_layers) {
            return MergeStatus::ErrInvalidShape;
        }
        if (grid_rows <= 0 || grid_cols <= 0 || cur_img_pos.empty()) {
            if (out_stats != nullptr) out_stats->skipped_invalid_meta = true;
            return MergeStatus::ErrInvalidShape;
        }
        const std::size_t n_cells = static_cast<std::size_t>(grid_rows) * static_cast<std::size_t>(grid_cols);
        if (n_cells != cur_img_pos.size() || cur_span_kv == nullptr ||
            cur_span_bias == nullptr || cur_span_canon == nullptr) {
            if (out_stats != nullptr) out_stats->skipped_invalid_meta = true;
            return MergeStatus::ErrInvalidShape;
        }
        for (std::size_t i = 0u; i < n_cells; ++i) {
            if (cur_img_pos[i] < 0 || (i > 0u && cur_img_pos[i] <= cur_img_pos[i - 1u])) {
                if (out_stats != nullptr) out_stats->skipped_invalid_meta = true;
                return MergeStatus::ErrInvalidShape;
            }
        }
        if (next_frame_io.empty()) {
            next_frame_io.prepare(grid_rows, grid_cols, next_frame_io.num_layers,
                                  cur_span_start, cur_span_len, cur_img_pos);
        }
        if (next_frame_io.grid_rows != grid_rows || next_frame_io.grid_cols != grid_cols ||
            next_frame_io.n_cells() != n_cells) {
            if (out_stats != nullptr) out_stats->skipped_invalid_meta = true;
            return MergeStatus::ErrInvalidShape;
        }

        const std::size_t l = static_cast<std::size_t>(qo);
        const std::size_t l_off = l * n_cells;
        const int32_t cur_base = cur_img_pos.front();
        const int32_t cur_width = cur_img_pos.back() + 1 - cur_base;

        // Snapshot Turn t's per-cell metadata (NEVER mutates cur_span_kv or cur_span_canon).
        std::vector<int32_t> cur_eff_slots(n_cells, -1);
        std::vector<uint32_t> cur_anchor_mult(static_cast<std::size_t>(cur_width), 1u);
        std::vector<uint8_t> cur_is_active_anchor(static_cast<std::size_t>(cur_width), 0u);
        float k_tmp[kNoPeDsaHeadDim], v_tmp[kNoPeDsaHeadDim];
        std::size_t cur_active_count = 0u;

        for (std::size_t idx = 0u; idx < n_cells; ++idx) {
            const int32_t pos = cur_img_pos[idx];
            const int32_t rel = pos - cur_base;
            if (rel < 0 || rel >= cur_width) return MergeStatus::ErrInvalidShape;
            const uint8_t* row = cur_span_kv + static_cast<std::size_t>(rel) * kK4V2RowStrideBytes;
            next_frame_io.patch_key_hash[l_off + idx] = detail::av_hash_row_256(row);
            const bool unpack_ok = eden_unbiased ? unpack_k4v2_eden_row_256(row, k_tmp, v_tmp)
                                                 : unpack_k4v2_uniform_row_256(row, k_tmp, v_tmp);
            if (!unpack_ok) {
                return MergeStatus::ErrNonFiniteInput;
            }
            detail::av_compute_compact_sig_fp16(
                k_tmp, next_frame_io.patch_compact_fp16.data() + (l_off + idx) * kAvCompactSigDim);

            const int32_t c_slot = (cur_span_canon[rel] >= 0) ? cur_span_canon[rel] : pos;
            cur_eff_slots[idx] = c_slot;
            next_frame_io.cell_canon_slot[l_off + idx] = c_slot;
            if (c_slot >= cur_base && c_slot < cur_base + cur_width) {
                const int32_t crel = c_slot - cur_base;
                if (cur_span_canon[crel] < 0) {
                    const uint32_t m_c = detail::av_bias_to_mult(cur_span_bias[crel]);
                    cur_anchor_mult[static_cast<std::size_t>(crel)] = m_c;
                    if (!cur_is_active_anchor[static_cast<std::size_t>(crel)]) {
                        cur_is_active_anchor[static_cast<std::size_t>(crel)] = 1u;
                        ++cur_active_count;
                    }
                    next_frame_io.cell_mult[l_off + idx] = static_cast<uint16_t>(std::min<uint32_t>(m_c, 65535u));
                }
            }
        }

        if (out_stats != nullptr) {
            out_stats->grid_cells = n_cells;
            out_stats->cur_img_tokens = n_cells;
            out_stats->cur_active_anchors = cur_active_count;
        }

        // Fail closed if no previous frame or frame dimensions changed (resize mismatch).
        if (!has_prev_frame() || prev_span_bias == nullptr || prev_span_canon == nullptr) {
            if (out_stats != nullptr) {
                for (std::size_t idx = 0u; idx < n_cells; ++idx) {
                    out_stats->max_multiplicity_seen = std::max(
                        out_stats->max_multiplicity_seen,
                        static_cast<uint32_t>(next_frame_io.cell_mult[l_off + idx]));
                }
            }
            return MergeStatus::Ok;
        }
        if (prev_.grid_rows != grid_rows || prev_.grid_cols != grid_cols ||
            prev_.num_layers != next_frame_io.num_layers || prev_.n_cells() != n_cells) {
            if (out_stats != nullptr) {
                out_stats->skipped_resize_mismatch = true;
            }
            return MergeStatus::Ok;
        }
        if (prev_.span_base + prev_.span_width > cur_base) {
            // Overlapping/non-monotonic spans fail closed.
            if (out_stats != nullptr) {
                out_stats->skipped_invalid_meta = true;
            }
            return MergeStatus::Ok;
        }

        // Group Turn t-1's cells by their effective live canonical anchor `p_prev_eff`.
        const int32_t prev_base = prev_.span_base;
        const int32_t prev_width = prev_.span_width;
        std::vector<uint8_t> visited(n_cells, 0u);
        std::size_t subsumed_anchors = 0u;
        std::size_t subsumed_cells = 0u;
        std::size_t kept_anchors = 0u;

        // Track updated cur_anchor_mult so multiple merges into one cur slot never exceed m_cap.
        std::vector<std::pair<int32_t, int32_t>> subsumed_pairs;  // (prev_anchor_pos, cur_anchor_pos)

        for (std::size_t i = 0u; i < n_cells; ++i) {
            if (visited[i]) continue;
            const int32_t p_prev_eff = prev_.cell_canon_slot[l_off + i];
            if (p_prev_eff < prev_base || p_prev_eff >= prev_base + prev_width) {
                visited[i] = 1u;
                continue;
            }
            const int32_t prev_rel = p_prev_eff - prev_base;
            if (prev_span_canon[prev_rel] >= 0 || !std::isfinite(prev_span_bias[prev_rel])) {
                visited[i] = 1u;
                continue;
            }

            // Collect all Turn t-1 cells belonging to anchor `p_prev_eff`.
            std::vector<std::size_t> group;
            group.push_back(i);
            visited[i] = 1u;
            for (std::size_t j = i + 1u; j < n_cells; ++j) {
                if (!visited[j] && prev_.cell_canon_slot[l_off + j] == p_prev_eff) {
                    group.push_back(j);
                    visited[j] = 1u;
                }
            }

            // Subsumption safety: every cell in `p_prev_eff` must map to the SAME single live
            // canonical anchor in Turn t AND pass the exact / delta patch-match predicate.
            const int32_t p_cur_eff = cur_eff_slots[group[0]];
            bool can_subsume = (p_cur_eff >= cur_base && p_cur_eff < cur_base + cur_width);
            if (can_subsume) {
                can_subsume = (cur_span_canon[p_cur_eff - cur_base] < 0);
            }
            for (std::size_t g = 0u; g < group.size() && can_subsume; ++g) {
                const std::size_t idx = group[g];
                if (cur_eff_slots[idx] != p_cur_eff) {
                    can_subsume = false;
                    break;
                }
                const int32_t cur_rel = p_cur_eff - cur_base;
                if (prev_span_kv != nullptr) {
                    const uint8_t* pr = prev_span_kv + static_cast<std::size_t>(prev_rel) * kK4V2RowStrideBytes;
                    const uint8_t* cr = cur_span_kv + static_cast<std::size_t>(cur_rel) * kK4V2RowStrideBytes;
                    if (!detail::av_kv_rows_match(pr, cr, eden_unbiased, cfg.av_delta)) {
                        can_subsume = false;
                    }
                } else {
                    if (cfg.av_delta == 0.0) {
                        if (prev_.patch_key_hash[l_off + idx] != next_frame_io.patch_key_hash[l_off + idx]) {
                            can_subsume = false;
                        }
                    } else {
                        const uint16_t* ps = prev_.patch_compact_fp16.data() + (l_off + idx) * kAvCompactSigDim;
                        const uint16_t* cs = next_frame_io.patch_compact_fp16.data() + (l_off + idx) * kAvCompactSigDim;
                        if (!detail::av_compact_sig_match(ps, cs, cfg.av_delta)) {
                            can_subsume = false;
                        }
                    }
                }
            }

            if (!can_subsume) {
                ++kept_anchors;
                continue;
            }

            // Backward-subsume Turn t-1's anchor into Turn t's live canonical anchor.
            const uint32_t m_prev = std::max<uint32_t>(
                1u, static_cast<uint32_t>(prev_.cell_mult[l_off + group[0]]));
            const int32_t cur_crel = p_cur_eff - cur_base;
            const uint32_t m_cur = cur_anchor_mult[static_cast<std::size_t>(cur_crel)];
            const uint32_t m_new = detail::av_combine_mult(m_cur, m_prev, cfg.m_cap);

            prev_span_bias[prev_rel] = kLogmTombstoneBias;
            prev_span_canon[prev_rel] = p_cur_eff;
            // Keep any Turn t-1 intra-frame duplicates pointing directly at Turn t (1-hop).
            for (std::size_t idx : group) {
                const int32_t irel = prev_.img_pos[idx] - prev_base;
                if (irel >= 0 && irel < prev_width && irel != prev_rel &&
                    prev_span_canon[irel] == p_prev_eff) {
                    prev_span_canon[irel] = p_cur_eff;
                }
            }

            cur_anchor_mult[static_cast<std::size_t>(cur_crel)] = m_new;
            cur_span_bias[cur_crel] = compute_log_m_bias_f32(m_new);
            for (std::size_t idx = 0u; idx < n_cells; ++idx) {
                if (cur_eff_slots[idx] == p_cur_eff) {
                    next_frame_io.cell_mult[l_off + idx] = static_cast<uint16_t>(std::min<uint32_t>(m_new, 65535u));
                }
            }
            subsumed_pairs.push_back({p_prev_eff, p_cur_eff});
            ++subsumed_anchors;
            subsumed_cells += group.size();
        }

        // Maintain bounded 1-hop alias redirect list across turns (<= kAvMaxTrackedAliases total).
        if (!subsumed_pairs.empty()) {
            if (aliases_.size() != static_cast<std::size_t>(next_frame_io.num_layers)) {
                aliases_.assign(static_cast<std::size_t>(next_frame_io.num_layers), {});
            }
            auto& la = aliases_[l];
            for (const auto& sp : subsumed_pairs) {
                for (auto& al : la) {
                    if (al.target_pos == sp.first) {
                        al.target_pos = sp.second;
                        out_extra_chain_patches.push_back(
                            AvRedirectPatch{al.old_pos, kLogmTombstoneBias, sp.second});
                    }
                }
            }
            const std::size_t per_layer_cap =
                std::max<std::size_t>(1u, kAvMaxTrackedAliases / static_cast<std::size_t>(next_frame_io.num_layers));
            for (const auto& sp : subsumed_pairs) {
                if (la.size() < per_layer_cap) {
                    la.push_back(AliasLink{sp.first, sp.second});
                }
            }
        }

        total_subsumed_anchors_ += static_cast<uint64_t>(subsumed_anchors);
        if (out_stats != nullptr) {
            out_stats->subsumed_prev_anchors = subsumed_anchors;
            out_stats->subsumed_prev_cells = subsumed_cells;
            out_stats->kept_prev_anchors = kept_anchors;
            uint32_t max_m = 1u;
            for (std::size_t idx = 0u; idx < n_cells; ++idx) {
                max_m = std::max(max_m, static_cast<uint32_t>(next_frame_io.cell_mult[l_off + idx]));
            }
            out_stats->max_multiplicity_seen = max_m;
        }
        return MergeStatus::Ok;
    }

private:
    AvFrameMeta prev_;
    std::vector<std::vector<AliasLink>> aliases_;
    uint64_t total_subsumed_anchors_ = 0u;
    uint64_t total_turns_processed_ = 0u;
    uint64_t total_resize_resets_ = 0u;
};

#endif  // !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

}  // namespace hf::nemochonk::opticpak_logm
