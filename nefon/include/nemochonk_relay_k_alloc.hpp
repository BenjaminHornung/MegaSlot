#pragma once

// ============================================================================
// Block-5: Homothetic + Layer-Allocated k (5A) & RELAY Multi-Hop Replay (5B)
// Pure C++20 header (zero CUDA/HIP dependency, zero process-spawning calls).
//
// Core v6 geometry (1x RX 7900 XTX gfx1100):
//   - 8 trunk NoPE-DSA layers at indices {5, 12, 21, 30, 39, 48, 57, 64}
//   - 1 MTP DSA layer
//   - MQA 16Q/1KV (n_heads = 16, n_kv_heads = 1, head_dim = 256)
//   - K4V2 KV footprint: 240 B / token / layer
//
// Feature gates (MEGASLOT_* takes precedence over NEFON_* via hf::env::get()):
//   - NEFON_DSA_HOMOTHETIC_K   (default 0, opt-in)
//   - NEFON_DSA_LAYER_ALLOC_K  (default 0, opt-in)
//   - NEFON_DSA_RELAY          (default 0, opt-in)
// ============================================================================

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// ============================================================================
// Core v6 Hardware & Architectural Constants
// ============================================================================

inline constexpr int kRelayNumTrunkDsaLayers = 8;
inline constexpr std::array<int, kRelayNumTrunkDsaLayers> kRelayTrunkDsaLayerIndices = {
    5, 12, 21, 30, 39, 48, 57, 64
};
inline constexpr int    kRelayNumMtpDsaLayers          = 1;
inline constexpr int    kRelayNumQueryHeads            = 16;
inline constexpr int    kRelayNumKvHeads               = 1;
inline constexpr int    kRelayHeadDim                  = 256;
inline constexpr size_t kRelayK4v2BytesPerTokLayer     = 240ULL;

inline constexpr int    kRelayPrefillK                 = 2048;
inline constexpr int    kRelayMinK                     = 512;
inline constexpr int    kRelayMaxK                     = 8192;
inline constexpr int    kRelayAlignK                   = 64;

inline constexpr size_t kRelayAnchorCtx256K            = 262144ULL;   // 256 Ki
inline constexpr size_t kRelayAnchorCtx1M              = 1048576ULL;  // 1 Mi
inline constexpr size_t kRelayAnchorCtx4M              = 4194304ULL;  // 4 Mi

inline constexpr size_t kRelayRdna3LdsSweetSpotBytes   = 32768ULL;    // 32 KiB
inline constexpr size_t kRelayLdsPairBytes             = 8ULL;        // (val, idx)
inline constexpr size_t kRelayLdsIndexOnlyBytes        = 4ULL;        // idx only

inline constexpr int    kRelayMaxSpansHardCap          = 8;
inline constexpr int    kRelayMaxReplayTokensHardCap   = 512;
inline constexpr int    kRelayDefaultMaxHops           = 3;
inline constexpr int    kRelayDefaultSpanLen           = 64;
inline constexpr int    kRelayDefaultStride            = 32;
inline constexpr int    kRelayScoreTopWindow           = 4;
inline constexpr int    kRelayScoreTopTail             = 8;
inline constexpr float  kRelayScoreTailWeight          = 0.25f;

// Cold-start Core v6 retrieval-head demand profile across {5,12,21,30,39,48,57,64}.
// Mid trunk layers carry stronger long-range retrieval heads; mean == 1.0f.
inline constexpr std::array<float, kRelayNumTrunkDsaLayers> kDefaultCoreV6LayerProfile = {
    0.65f, 0.90f, 1.35f, 1.50f, 1.35f, 1.05f, 0.70f, 0.50f
};

// ============================================================================
// Pure Env Flag Parser & Feature Gates (MEGASLOT_* > NEFON_*, default 0)
// ============================================================================

inline char relay_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool relay_ieq(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (relay_ascii_lower(a[i]) != relay_ascii_lower(b[i])) return false;
    }
    return true;
}

inline bool parse_block5_bool_flag(const char* value, bool default_val = false) noexcept {
    if (value == nullptr) return default_val;
    std::string_view sv(value);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) return default_val;
    if (relay_ieq(sv, "1") || relay_ieq(sv, "true") || relay_ieq(sv, "yes") || relay_ieq(sv, "on")) {
        return true;
    }
    if (relay_ieq(sv, "0") || relay_ieq(sv, "false") || relay_ieq(sv, "no") || relay_ieq(sv, "off")) {
        return false;
    }
    bool all_digits = true;
    bool any_nonzero = false;
    for (char c : sv) {
        if (c < '0' || c > '9') {
            all_digits = false;
            break;
        }
        if (c != '0') any_nonzero = true;
    }
    if (all_digits) return any_nonzero;
    return default_val;
}

inline bool homothetic_k_env_enabled_uncached() noexcept {
    return parse_block5_bool_flag(hf::env::get("NEFON_DSA_HOMOTHETIC_K"), false);
}

inline bool layer_alloc_k_env_enabled_uncached() noexcept {
    return parse_block5_bool_flag(hf::env::get("NEFON_DSA_LAYER_ALLOC_K"), false);
}

inline bool relay_env_enabled_uncached() noexcept {
    return parse_block5_bool_flag(hf::env::get("NEFON_DSA_RELAY"), false);
}

inline bool homothetic_k_env_enabled() noexcept {
    static const bool enabled = homothetic_k_env_enabled_uncached();
    return enabled;
}

inline bool layer_alloc_k_env_enabled() noexcept {
    static const bool enabled = layer_alloc_k_env_enabled_uncached();
    return enabled;
}

inline bool relay_env_enabled() noexcept {
    static const bool enabled = relay_env_enabled_uncached();
    return enabled;
}

// ============================================================================
// Component 5A: RDNA3 LDS Footprint & Homothetic + Layer-Allocated k
// ============================================================================

enum class DsaLdsLayout : uint8_t {
    ValIdxPairs = 0, // 8 B/entry: single-pass LDS up to k = 4096 (32 KiB)
    IndexOnly   = 1, // 4 B/entry: single-pass index LDS up to k = 8192 (32 KiB), two-pass merge
};

inline constexpr size_t dsa_lds_bytes(int k, DsaLdsLayout layout) noexcept {
    if (k <= 0) return 0ULL;
    const size_t elem_bytes =
        (layout == DsaLdsLayout::ValIdxPairs) ? kRelayLdsPairBytes : kRelayLdsIndexOnlyBytes;
    return static_cast<size_t>(k) * elem_bytes;
}

inline constexpr DsaLdsLayout recommended_lds_layout(int k) noexcept {
    return (dsa_lds_bytes(k, DsaLdsLayout::ValIdxPairs) <= kRelayRdna3LdsSweetSpotBytes)
        ? DsaLdsLayout::ValIdxPairs
        : DsaLdsLayout::IndexOnly;
}

inline constexpr bool lds_fits_rdna3_sweet_spot(int k, DsaLdsLayout layout) noexcept {
    return dsa_lds_bytes(k, layout) <= kRelayRdna3LdsSweetSpotBytes;
}

inline constexpr size_t dsa_k4v2_read_bytes(size_t sum_k) noexcept {
    return sum_k * kRelayK4v2BytesPerTokLayer;
}

inline int round_nearest_64(double x) noexcept {
    if (!(x > 0.0) || !std::isfinite(x)) return 0;
    const double q = std::floor(x / static_cast<double>(kRelayAlignK) + 0.5);
    if (q <= 0.0) return 0;
    const double max_q = static_cast<double>(std::numeric_limits<int>::max() / kRelayAlignK);
    if (q >= max_q) return (std::numeric_limits<int>::max() / kRelayAlignK) * kRelayAlignK;
    return static_cast<int>(q) * kRelayAlignK;
}

// Unclamped-to-L homothetic base curve on [2048, 8192], aligned to multiples of 64:
//   L <= 262,144   -> 2048 (exact anchor)
//   L  = 1,048,576 -> 4096 (exact anchor)
//   L >= 4,194,304 -> 8192 (exact anchor)
//   in between     -> clamp(round64(2048 * sqrt(L / 262144)), 2048, 8192)
// Provably monotonically non-decreasing in L.
inline int compute_homothetic_base_k_unclamped_len(size_t active_ctx_len) noexcept {
    if (active_ctx_len <= kRelayAnchorCtx256K) return kRelayPrefillK;
    if (active_ctx_len >= kRelayAnchorCtx4M)   return kRelayMaxK;
    const double ratio = static_cast<double>(active_ctx_len) / static_cast<double>(kRelayAnchorCtx256K);
    const double raw   = static_cast<double>(kRelayPrefillK) * std::sqrt(ratio);
    return std::clamp(round_nearest_64(raw), kRelayPrefillK, kRelayMaxK);
}

// Effective k_base respecting prefill lock (0 s extra document prefill!) and <= L clamp.
inline int compute_homothetic_base_k(
    size_t active_ctx_len,
    bool   is_query_or_decode,
    bool   homothetic_enabled) noexcept
{
    if (active_ctx_len == 0ULL) return 0;
    const int base = (is_query_or_decode && homothetic_enabled)
        ? compute_homothetic_base_k_unclamped_len(active_ctx_len)
        : kRelayPrefillK;
    return static_cast<int>(std::min<size_t>(active_ctx_len, static_cast<size_t>(base)));
}

// Helper to turn a concentration ratio c in [0, 1] (1 = hyper-focused, 0 = diffuse)
// into a non-negative k-demand score e_l in [0, 1].
inline float demand_score_from_concentration(float concentration_ratio) noexcept {
    if (!std::isfinite(concentration_ratio)) return 0.0f;
    return 1.0f - std::clamp(concentration_ratio, 0.0f, 1.0f);
}

// Update online per-layer concentration/entropy EMA without allocation.
inline void update_layer_score_ema(
    std::array<float, kRelayNumTrunkDsaLayers>& ema,
    const std::array<float, kRelayNumTrunkDsaLayers>& obs,
    float alpha) noexcept
{
    const float a = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
    for (size_t i = 0; i < ema.size(); ++i) {
        const float v = (std::isfinite(obs[i]) && obs[i] > 0.0f) ? obs[i] : 0.0f;
        const float prev = (std::isfinite(ema[i]) && ema[i] > 0.0f) ? ema[i] : 0.0f;
        ema[i] = (1.0f - a) * prev + a * v;
    }
}

struct DsaKAllocationPlan {
    size_t active_ctx_len      = 0ULL;
    bool   is_query_or_decode  = false;
    bool   homothetic_active   = false;
    bool   layer_alloc_active  = false;

    int    k_base              = 0;
    size_t total_k             = 0ULL;
    size_t budget_cap          = 0ULL; // 8 * k_base
    bool   exact_conservation  = false;
    bool   all_aligned_64      = false;
    bool   all_within_bounds   = false;
    bool   lds_sweet_spot_ok   = false;
    size_t max_lds_bytes       = 0ULL;
    size_t total_kv_read_bytes = 0ULL; // total_k * 240 B (K4V2)

    std::array<int, kRelayNumTrunkDsaLayers>          k_per_layer{};
    std::array<DsaLdsLayout, kRelayNumTrunkDsaLayers> lds_layout_per_layer{};
    std::array<size_t, kRelayNumTrunkDsaLayers>       lds_bytes_per_layer{};
};

// Exact water-filling + Hamilton (largest-remainder) apportionment in 64-token quanta.
// Guarantees:
//   - When L >= 64: every k_l is a multiple of 64 and <= min(k_max, L).
//   - When L >= k_min and k_base >= k_min: every k_l in [k_min, min(k_max, L)].
//   - Always: sum_{l=0..7} k_l <= 8 * k_base.
//   - Exact equality sum_{l=0..7} k_l == 8 * k_base whenever k_base % 64 == 0 and
//     8 * lo <= (8 * k_base) / 64 <= 8 * hi.
//   - Zero heap allocations.
inline std::array<int, kRelayNumTrunkDsaLayers> allocate_layer_k_quanta(
    size_t active_ctx_len,
    int    k_base,
    const std::array<float, kRelayNumTrunkDsaLayers>& demand_scores,
    int    k_min = kRelayMinK,
    int    k_max = kRelayMaxK) noexcept
{
    constexpr int N = kRelayNumTrunkDsaLayers;
    std::array<int, N> out{};
    if (active_ctx_len == 0ULL || k_base <= 0) {
        return out;
    }

    const int eff_min = std::max(0, std::min(k_min, k_max));
    const int eff_max = std::max(eff_min, k_max);
    const size_t clamped_base_sz = std::min<size_t>(
        std::min<size_t>(active_ctx_len, static_cast<size_t>(eff_max)),
        static_cast<size_t>(k_base));
    const int clamped_base = static_cast<int>(clamped_base_sz);

    // Sub-quantum context (< 64 tokens): cannot align positive counts to 64.
    if (active_ctx_len < static_cast<size_t>(kRelayAlignK)) {
        out.fill(clamped_base);
        return out;
    }

    const int hi_u = static_cast<int>(
        std::min<size_t>(active_ctx_len, static_cast<size_t>(eff_max)) / static_cast<size_t>(kRelayAlignK));
    const size_t budget_tokens = static_cast<size_t>(N) * static_cast<size_t>(k_base);
    const int budget_u_raw = static_cast<int>(budget_tokens / static_cast<size_t>(kRelayAlignK));
    const int u_target = std::min(budget_u_raw, N * hi_u);

    if (u_target <= 0 || hi_u <= 0) {
        return out;
    }

    int lo_u = std::min(eff_min / kRelayAlignK, hi_u);
    if (N * lo_u > u_target) {
        // Budget conservation strictly dominates k_min if caller passed k_base < k_min.
        lo_u = u_target / N;
    }

    // Sanitize and normalize weights; drop negligible weights (< 1e-12 relative) to avoid underflow.
    std::array<double, N> w{};
    double max_w = 0.0;
    for (int i = 0; i < N; ++i) {
        const float s = demand_scores[static_cast<size_t>(i)];
        if (std::isfinite(s) && s > 0.0f) {
            const double d = static_cast<double>(s);
            w[static_cast<size_t>(i)] = d;
            if (d > max_w) max_w = d;
        }
    }

    int pos_count = 0;
    if (max_w > 0.0) {
        for (int i = 0; i < N; ++i) {
            w[static_cast<size_t>(i)] /= max_w;
            if (w[static_cast<size_t>(i)] < 1e-12) {
                w[static_cast<size_t>(i)] = 0.0;
            } else {
                ++pos_count;
            }
        }
    }

    // Continuous constrained water-filling x_i in [lo_u, hi_u] with sum(x_i) == u_target.
    std::array<double, N> x{};
    const double d_lo = static_cast<double>(lo_u);
    const double d_hi = static_cast<double>(hi_u);
    const double d_target = static_cast<double>(u_target);

    if (u_target == N * lo_u) {
        x.fill(d_lo);
    } else if (u_target == N * hi_u) {
        x.fill(d_hi);
    } else if (pos_count == 0) {
        x.fill(d_target / static_cast<double>(N));
    } else {
        const int zero_count = N - pos_count;
        const double max_pos_sum =
            static_cast<double>(pos_count) * d_hi + static_cast<double>(zero_count) * d_lo;
        if (max_pos_sum <= d_target) {
            // Saturate all positive-weight layers at hi_u; share remainder equally across zero-weight layers.
            const double rem_zero = (zero_count > 0)
                ? ((d_target - static_cast<double>(pos_count) * d_hi) / static_cast<double>(zero_count))
                : d_hi;
            for (int i = 0; i < N; ++i) {
                x[static_cast<size_t>(i)] = (w[static_cast<size_t>(i)] > 0.0)
                    ? d_hi
                    : std::clamp(rem_zero, d_lo, d_hi);
            }
        } else {
            // Exact piecewise-linear breakpoint solve for f(lam) = sum clamp(lam * w_i, lo_u, hi_u) = u_target.
            std::array<double, 2 * N> breaks{};
            int nb = 0;
            for (int i = 0; i < N; ++i) {
                const double wi = w[static_cast<size_t>(i)];
                if (wi > 0.0) {
                    breaks[static_cast<size_t>(nb++)] = d_lo / wi;
                    breaks[static_cast<size_t>(nb++)] = d_hi / wi;
                }
            }
            std::sort(breaks.begin(), breaks.begin() + nb);

            auto eval_f = [&](double lam) noexcept -> double {
                double s = 0.0;
                for (int i = 0; i < N; ++i) {
                    s += std::clamp(lam * w[static_cast<size_t>(i)], d_lo, d_hi);
                }
                return s;
            };

            double lam_opt = breaks[static_cast<size_t>(nb - 1)];
            // Evaluate intervals [breaks[j], breaks[j+1]] where f(lam) is strictly linear.
            for (int j = 0; j + 1 < nb; ++j) {
                const double a = breaks[static_cast<size_t>(j)];
                const double b = breaks[static_cast<size_t>(j + 1)];
                if (b <= a) continue;
                const double fa = eval_f(a);
                const double fb = eval_f(b);
                if (fa <= d_target && d_target <= fb) {
                    const double mid = 0.5 * (a + b);
                    double const_sum = 0.0;
                    double slope_sum = 0.0;
                    for (int i = 0; i < N; ++i) {
                        const double wi = w[static_cast<size_t>(i)];
                        if (wi <= 0.0) {
                            const_sum += d_lo;
                        } else {
                            const double v = mid * wi;
                            if (v <= d_lo) {
                                const_sum += d_lo;
                            } else if (v >= d_hi) {
                                const_sum += d_hi;
                            } else {
                                slope_sum += wi;
                            }
                        }
                    }
                    lam_opt = (slope_sum > 0.0) ? ((d_target - const_sum) / slope_sum) : a;
                    lam_opt = std::clamp(lam_opt, a, b);
                    break;
                }
            }
            for (int i = 0; i < N; ++i) {
                x[static_cast<size_t>(i)] = std::clamp(lam_opt * w[static_cast<size_t>(i)], d_lo, d_hi);
            }
        }
    }

    // Hamilton (largest-remainder) rounding to integer quanta in [lo_u, hi_u] summing to u_target.
    std::array<int, N> u{};
    std::array<double, N> frac{};
    int sum_u = 0;
    for (int i = 0; i < N; ++i) {
        const double xi = std::clamp(x[static_cast<size_t>(i)], d_lo, d_hi);
        const double fi = std::floor(xi);
        const int ui = std::clamp(static_cast<int>(fi), lo_u, hi_u);
        u[static_cast<size_t>(i)] = ui;
        frac[static_cast<size_t>(i)] = xi - static_cast<double>(ui);
        sum_u += ui;
    }

    std::array<int, N> order{};
    for (int i = 0; i < N; ++i) order[static_cast<size_t>(i)] = i;

    if (sum_u < u_target) {
        std::sort(order.begin(), order.end(), [&](int a, int b) noexcept {
            const auto ia = static_cast<size_t>(a);
            const auto ib = static_cast<size_t>(b);
            if (std::fabs(frac[ia] - frac[ib]) > 1e-12) return frac[ia] > frac[ib];
            if (std::fabs(w[ia] - w[ib]) > 1e-12) return w[ia] > w[ib];
            return a < b;
        });
        int need = u_target - sum_u;
        for (int pass = 0; pass < 2 && need > 0; ++pass) {
            for (int idx : order) {
                const auto i = static_cast<size_t>(idx);
                if (u[i] < hi_u && (pass == 1 || (pos_count == 0 || w[i] > 0.0))) {
                    ++u[i];
                    --need;
                    if (need == 0) break;
                }
            }
        }
    } else if (sum_u > u_target) {
        std::sort(order.begin(), order.end(), [&](int a, int b) noexcept {
            const auto ia = static_cast<size_t>(a);
            const auto ib = static_cast<size_t>(b);
            if (std::fabs(frac[ia] - frac[ib]) > 1e-12) return frac[ia] < frac[ib];
            if (std::fabs(w[ia] - w[ib]) > 1e-12) return w[ia] < w[ib];
            return a > b;
        });
        int excess = sum_u - u_target;
        for (int idx : order) {
            const auto i = static_cast<size_t>(idx);
            if (u[i] > lo_u) {
                --u[i];
                --excess;
                if (excess == 0) break;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        out[static_cast<size_t>(i)] = u[static_cast<size_t>(i)] * kRelayAlignK;
    }
    return out;
}

inline DsaKAllocationPlan plan_dsa_k(
    size_t active_ctx_len,
    bool   is_query_or_decode,
    const std::array<float, kRelayNumTrunkDsaLayers>* layer_scores = nullptr,
    bool   homothetic_enabled = homothetic_k_env_enabled(),
    bool   layer_alloc_enabled = layer_alloc_k_env_enabled(),
    int    k_min = kRelayMinK,
    int    k_max = kRelayMaxK) noexcept
{
    DsaKAllocationPlan p{};
    p.active_ctx_len     = active_ctx_len;
    p.is_query_or_decode = is_query_or_decode;
    p.homothetic_active  = is_query_or_decode && homothetic_enabled;
    p.layer_alloc_active = is_query_or_decode && layer_alloc_enabled;
    p.k_base             = compute_homothetic_base_k(active_ctx_len, is_query_or_decode, homothetic_enabled);
    p.budget_cap         = static_cast<size_t>(kRelayNumTrunkDsaLayers) * static_cast<size_t>(p.k_base);

    if (p.layer_alloc_active) {
        const auto& scores = (layer_scores != nullptr) ? *layer_scores : kDefaultCoreV6LayerProfile;
        p.k_per_layer = allocate_layer_k_quanta(active_ctx_len, p.k_base, scores, k_min, k_max);
    } else {
        p.k_per_layer.fill(p.k_base);
    }

    p.total_k           = 0ULL;
    p.all_aligned_64    = true;
    p.all_within_bounds = true;
    p.lds_sweet_spot_ok = true;
    p.max_lds_bytes     = 0ULL;

    const int eff_min = std::max(0, std::min(k_min, k_max));
    const int eff_max = std::max(eff_min, k_max);
    const bool check_min = p.layer_alloc_active &&
                           active_ctx_len >= static_cast<size_t>(eff_min) &&
                           p.k_base >= eff_min;

    for (size_t i = 0; i < kRelayNumTrunkDsaLayers; ++i) {
        const int kl = p.k_per_layer[i];
        p.total_k += static_cast<size_t>(std::max(0, kl));
        if (active_ctx_len >= static_cast<size_t>(kRelayAlignK) && (kl % kRelayAlignK) != 0) {
            p.all_aligned_64 = false;
        }
        if (kl < 0 || static_cast<size_t>(kl) > active_ctx_len || kl > eff_max) {
            p.all_within_bounds = false;
        }
        if (check_min && kl < eff_min) {
            p.all_within_bounds = false;
        }
        const DsaLdsLayout layout = recommended_lds_layout(kl);
        const size_t bytes = dsa_lds_bytes(kl, layout);
        p.lds_layout_per_layer[i] = layout;
        p.lds_bytes_per_layer[i]  = bytes;
        if (bytes > p.max_lds_bytes) p.max_lds_bytes = bytes;
        if (!lds_fits_rdna3_sweet_spot(kl, layout)) p.lds_sweet_spot_ok = false;
    }

    p.exact_conservation  = (p.total_k == p.budget_cap);
    p.total_kv_read_bytes = dsa_k4v2_read_bytes(p.total_k);
    return p;
}

// ============================================================================
// Component 5B: External-Carbon-Amended RELAY Multi-Hop Evidence Replay
//
// 1. 0.0 ms Chat-Delimiter Self-Sink Baseline (NO external dummy prompt!):
//      - sink_ratio_{l,h} = sink_mass_{l,h} / total_mass_{l,h}
//      - w_{l,h} = max(0, 1 - sink_ratio_{l,h})^2, normalized per layer l
//      - raw_sig_{l,t} = sum_h w_{l,h} * attn_{l,h,t}
//      - self_sink_baseline_l = median of raw_sig_{l,t} over observed structural
//        & punctuation anchors ([BOS],[INST],[/INST],[THINK],[/THINK],\n,.,:,;,.)
//      - punct_baseline_l = max(self_sink_baseline_l, mean of observed punct signals)
//      - a_{l,t} = max(0, raw_sig_{l,t} - baseline_{l,t})
//      - a_t = sum_l layer_w_l * a_{l,t}
// 2. Sharp-needle span score (replaces naive sum-64!):
//      Score(span) = max_{4-tok window in span} mean(a_w) + 0.25 * mean(Top-8 in span)
// 3. Hop >= 2 anti-echo masking:
//      Strictly masks every span overlapping previously replayed intervals OR
//      any [RELAY_EVIDENCE] buffer range [buf_start, buf_end).
// 4. Non-overlapping NMS top-R (R <= 8, replay budget <= 512 tok), multi-hop
//    novelty stopping criterion (max_hops = 3), activate_homothetic_k_on_replay.
// ============================================================================

enum class RelayTokenKind : uint8_t {
    Document          = 0,
    PunctOrDelim      = 1, // \n, ., ,, :, ;
    StructuralControl = 2, // [BOS], [INST], [/INST], [THINK], [/THINK]
    RelayBuffer       = 3, // inside [RELAY_EVIDENCE]
};

inline RelayTokenKind classify_self_sink_token(std::string_view token) noexcept {
    if (token == "[BOS]" || token == "<s>" || token == "<bos>" ||
        token == "[INST]" || token == "[/INST]" ||
        token == "[THINK]" || token == "[/THINK]") {
        return RelayTokenKind::StructuralControl;
    }
    if (token == "\n" || token == "\r\n" || token == "\r" ||
        token == "." || token == "," || token == ":" || token == ";") {
        return RelayTokenKind::PunctOrDelim;
    }
    return RelayTokenKind::Document;
}

struct RelayAttnEntry {
    uint32_t       layer  = 0;
    uint32_t       head   = 0;
    uint32_t       pos    = 0;
    float          weight = 0.0f;
    RelayTokenKind kind   = RelayTokenKind::Document;
};

struct RelayInterval {
    uint32_t start = 0; // inclusive
    uint32_t end   = 0; // exclusive

    inline bool valid() const noexcept { return start < end; }
    inline uint32_t length() const noexcept { return valid() ? (end - start) : 0u; }
    inline bool overlaps(const RelayInterval& other) const noexcept {
        return valid() && other.valid() && (start < other.end) && (other.start < end);
    }
};

struct RelayScoredSpan {
    uint32_t start     = 0;
    uint32_t end       = 0;
    float    score     = 0.0f;
    float    max4_mean = 0.0f;
    float    top8_mean = 0.0f;
};

enum class RelayStopReason : uint8_t {
    None                  = 0,
    DisabledByFlag        = 1,
    MaxHopsReached        = 2,
    ReplayBudgetExhausted = 3,
    NoPositiveSignal      = 4,
    BelowNoveltyThreshold = 5,
    InvalidRange          = 6,
};

struct RelayConfig {
    uint32_t num_layers           = kRelayNumTrunkDsaLayers;
    uint32_t num_heads            = kRelayNumQueryHeads;
    uint32_t span_len             = kRelayDefaultSpanLen;
    uint32_t stride               = kRelayDefaultStride;
    uint32_t max_spans_per_hop    = 2u;    // clamped to [1, 8]
    uint32_t max_total_spans      = kRelayMaxSpansHardCap;        // hard-clamped <= 8
    uint32_t max_total_replay_tok = kRelayMaxReplayTokensHardCap; // hard-clamped <= 512
    uint32_t max_hops             = kRelayDefaultMaxHops;         // default 3
    float    min_novelty_ratio    = 0.15f; // stop when best novel score < ratio * hop1_top_score
    bool     enabled              = false; // caller passes relay_env_enabled() or explicit override
    bool     use_default_layer_weights = false; // false = uniform 1/num_layers
    std::array<float, kRelayNumTrunkDsaLayers> layer_weights{};
};

struct RelaySessionState {
    uint32_t hop                   = 0;
    uint32_t total_replayed_tokens = 0;
    float    hop1_top_score        = 0.0f;
    std::vector<RelayInterval> replayed_intervals;
    std::vector<RelayInterval> relay_buffer_ranges;

    void reset() noexcept {
        hop = 0;
        total_replayed_tokens = 0;
        hop1_top_score = 0.0f;
        replayed_intervals.clear();
        relay_buffer_ranges.clear();
    }

    void register_relay_buffer(uint32_t buf_start, uint32_t buf_end) {
        if (buf_start < buf_end) {
            relay_buffer_ranges.push_back(RelayInterval{buf_start, buf_end});
        }
    }

    bool overlaps_replayed(RelayInterval span) const noexcept {
        for (const auto& iv : replayed_intervals) {
            if (span.overlaps(iv)) return true;
        }
        return false;
    }

    bool overlaps_relay_buffer(RelayInterval span) const noexcept {
        for (const auto& iv : relay_buffer_ranges) {
            if (span.overlaps(iv)) return true;
        }
        return false;
    }
};

struct RelayStepResult {
    bool            executed                        = false;
    bool            activate_homothetic_k_on_replay = false;
    uint32_t        hop_index                       = 0; // 1-based when executed
    RelayStopReason stop_reason                     = RelayStopReason::None;
    uint32_t        masked_echo_spans               = 0;
    uint32_t        selected_tokens                 = 0;
    float           top_candidate_score             = 0.0f;

    std::array<float, kRelayNumTrunkDsaLayers> self_sink_baseline{};
    std::array<float, kRelayNumTrunkDsaLayers> punct_baseline{};
    std::array<std::array<float, kRelayNumQueryHeads>, kRelayNumTrunkDsaLayers> head_weights{};
    std::vector<RelayScoredSpan> selected_spans;
    DsaKAllocationPlan recommended_k_plan{};
};

// Pure span scoring function matching the External-Carbon-amended specification:
//   Score(span) = max_{w in 4-tok windows in span} mean(a_w) + 0.25 * mean(Top-8 tokens in span)
// Uses fixed denominators 4.0f and 8.0f (zero-padded when span has <4 or <8 active tokens).
inline void score_relay_span_values(
    const float* values,
    size_t       len,
    float&       out_score,
    float&       out_max4_mean,
    float&       out_top8_mean) noexcept
{
    out_score     = 0.0f;
    out_max4_mean = 0.0f;
    out_top8_mean = 0.0f;
    if (values == nullptr || len == 0ULL) return;

    // 1. max_{w in 4-token windows} mean(a_w)
    float max_win4 = 0.0f;
    if (len <= static_cast<size_t>(kRelayScoreTopWindow)) {
        float s = 0.0f;
        for (size_t i = 0; i < len; ++i) {
            if (values[i] > 0.0f) s += values[i];
        }
        max_win4 = s;
    } else {
        float cur = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(kRelayScoreTopWindow); ++i) {
            cur += (values[i] > 0.0f) ? values[i] : 0.0f;
        }
        max_win4 = cur;
        for (size_t i = static_cast<size_t>(kRelayScoreTopWindow); i < len; ++i) {
            const float add = (values[i] > 0.0f) ? values[i] : 0.0f;
            const float sub = (values[i - static_cast<size_t>(kRelayScoreTopWindow)] > 0.0f)
                ? values[i - static_cast<size_t>(kRelayScoreTopWindow)]
                : 0.0f;
            cur += add - sub;
            if (cur > max_win4) max_win4 = cur;
        }
    }
    out_max4_mean = max_win4 / static_cast<float>(kRelayScoreTopWindow);

    // 2. mean(Top-8 tokens in span), zero-padded to 8.
    std::array<float, kRelayScoreTopTail> top8{};
    for (size_t i = 0; i < len; ++i) {
        const float v = values[i];
        if (v > top8[kRelayScoreTopTail - 1]) {
            size_t pos = kRelayScoreTopTail - 1;
            while (pos > 0 && v > top8[pos - 1]) {
                top8[pos] = top8[pos - 1];
                --pos;
            }
            top8[pos] = v;
        }
    }
    float sum_top8 = 0.0f;
    for (float v : top8) sum_top8 += v;
    out_top8_mean = sum_top8 / static_cast<float>(kRelayScoreTopTail);
    out_score     = out_max4_mean + kRelayScoreTailWeight * out_top8_mean;
}

// Compute naive sum-64 baseline (for A/B comparisons and unit tests only; NOT used by RELAY).
inline float score_span_sum64_baseline(const float* values, size_t len) noexcept {
    if (values == nullptr || len == 0ULL) return 0.0f;
    float s = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        if (std::isfinite(values[i]) && values[i] > 0.0f) s += values[i];
    }
    return s;
}

inline float relay_median_inplace(std::vector<float>& vals) noexcept {
    if (vals.empty()) return 0.0f;
    const size_t n = vals.size();
    const size_t mid = n / 2ULL;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    const float hi = vals[mid];
    if ((n & 1ULL) == 1ULL) return hi;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid - 1ULL),
                     vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5f * (vals[mid - 1ULL] + hi);
}

// Execute one RELAY hop over sparse DSA attention entries (O(entries log entries), zero dense L allocation).
// Safe at L = 4,194,304+ (4M tokens) in sub-millisecond CPU time.
inline RelayStepResult run_relay_hop(
    const std::vector<RelayAttnEntry>& entries,
    uint32_t           doc_start,
    uint32_t           doc_end,
    size_t             active_ctx_len,
    const RelayConfig& cfg,
    RelaySessionState& state,
    bool               homothetic_enabled_on_replay = true,
    bool               layer_alloc_enabled_on_replay = false,
    const std::array<float, kRelayNumTrunkDsaLayers>* layer_k_scores = nullptr)
{
    RelayStepResult res{};
    if (!cfg.enabled) {
        res.stop_reason = RelayStopReason::DisabledByFlag;
        return res;
    }
    const uint32_t max_hops = (cfg.max_hops == 0u) ? 1u : cfg.max_hops;
    if (state.hop >= max_hops) {
        res.stop_reason = RelayStopReason::MaxHopsReached;
        return res;
    }
    const uint32_t max_total_spans = std::min<uint32_t>(
        cfg.max_total_spans == 0u ? 1u : cfg.max_total_spans,
        static_cast<uint32_t>(kRelayMaxSpansHardCap));
    const uint32_t max_total_replay_tok = std::min<uint32_t>(
        cfg.max_total_replay_tok,
        static_cast<uint32_t>(kRelayMaxReplayTokensHardCap));
    if (state.replayed_intervals.size() >= max_total_spans ||
        state.total_replayed_tokens >= max_total_replay_tok) {
        res.stop_reason = RelayStopReason::ReplayBudgetExhausted;
        return res;
    }
    if (doc_start >= doc_end || cfg.span_len == 0u || cfg.stride == 0u ||
        cfg.num_layers == 0u || cfg.num_heads == 0u) {
        res.stop_reason = RelayStopReason::InvalidRange;
        return res;
    }

    const uint32_t L_eff = std::min<uint32_t>(cfg.num_layers, static_cast<uint32_t>(kRelayNumTrunkDsaLayers));
    const uint32_t H_eff = std::min<uint32_t>(cfg.num_heads, static_cast<uint32_t>(kRelayNumQueryHeads));
    const uint32_t max_spans_hop = std::min<uint32_t>(
        std::max<uint32_t>(1u, cfg.max_spans_per_hop),
        max_total_spans - static_cast<uint32_t>(state.replayed_intervals.size()));

    // Normalize layer aggregation weights.
    std::array<float, kRelayNumTrunkDsaLayers> lw{};
    float lw_sum = 0.0f;
    bool has_custom_lw = false;
    for (uint32_t l = 0; l < L_eff; ++l) {
        const float v = cfg.layer_weights[l];
        if (std::isfinite(v) && v > 0.0f) {
            lw[l] = v;
            lw_sum += v;
            has_custom_lw = true;
        }
    }
    if (!has_custom_lw) {
        if (cfg.use_default_layer_weights) {
            for (uint32_t l = 0; l < L_eff; ++l) {
                lw[l] = kDefaultCoreV6LayerProfile[l];
                lw_sum += lw[l];
            }
        } else {
            for (uint32_t l = 0; l < L_eff; ++l) lw[l] = 1.0f;
            lw_sum = static_cast<float>(L_eff);
        }
    }
    if (lw_sum > 0.0f) {
        for (uint32_t l = 0; l < L_eff; ++l) lw[l] /= lw_sum;
    }

    // Step 1: Compute per-(layer, head) sink ratio and non-sink weight w_h = max(0, 1 - sink_ratio_h)^2.
    std::array<std::array<double, kRelayNumQueryHeads>, kRelayNumTrunkDsaLayers> total_mass{};
    std::array<std::array<double, kRelayNumQueryHeads>, kRelayNumTrunkDsaLayers> sink_mass{};

    for (const auto& e : entries) {
        if (e.layer >= L_eff || e.head >= H_eff) continue;
        if (!std::isfinite(e.weight) || e.weight <= 0.0f) continue;
        const double w = static_cast<double>(e.weight);
        total_mass[e.layer][e.head] += w;
        if (e.kind == RelayTokenKind::PunctOrDelim || e.kind == RelayTokenKind::StructuralControl) {
            sink_mass[e.layer][e.head] += w;
        }
    }

    for (uint32_t l = 0; l < L_eff; ++l) {
        double z = 0.0;
        for (uint32_t h = 0; h < H_eff; ++h) {
            const double tm = total_mass[l][h];
            if (tm <= 0.0) {
                res.head_weights[l][h] = 0.0f;
                continue;
            }
            const double sr = std::clamp(sink_mass[l][h] / tm, 0.0, 1.0);
            const double ns = std::max(0.0, 1.0 - sr);
            const double rw = ns * ns;
            res.head_weights[l][h] = static_cast<float>(rw);
            z += rw;
        }
        if (z > 0.0) {
            for (uint32_t h = 0; h < H_eff; ++h) {
                res.head_weights[l][h] = static_cast<float>(static_cast<double>(res.head_weights[l][h]) / z);
            }
        }
    }

    // Step 2: Collapse heads into head-weighted per-(layer, pos) raw signals.
    struct LayerPosSig {
        uint32_t       layer  = 0;
        uint32_t       pos    = 0;
        float          sig    = 0.0f;
        RelayTokenKind kind   = RelayTokenKind::Document;
    };
    std::vector<LayerPosSig> lps;
    lps.reserve(entries.size());
    for (const auto& e : entries) {
        if (e.layer >= L_eff || e.head >= H_eff) continue;
        if (!std::isfinite(e.weight) || e.weight <= 0.0f) continue;
        const float wh = res.head_weights[e.layer][e.head];
        if (wh <= 0.0f) continue;
        lps.push_back(LayerPosSig{e.layer, e.pos, wh * e.weight, e.kind});
    }
    std::sort(lps.begin(), lps.end(), [](const LayerPosSig& a, const LayerPosSig& b) noexcept {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.pos < b.pos;
    });

    // Merge duplicate (layer, pos) entries while preserving highest sink kind rank.
    size_t write_idx = 0;
    for (size_t i = 0; i < lps.size(); ++i) {
        if (write_idx > 0 && lps[i].layer == lps[write_idx - 1].layer && lps[i].pos == lps[write_idx - 1].pos) {
            lps[write_idx - 1].sig += lps[i].sig;
            if (static_cast<uint8_t>(lps[i].kind) > static_cast<uint8_t>(lps[write_idx - 1].kind)) {
                lps[write_idx - 1].kind = lps[i].kind;
            }
        } else {
            lps[write_idx++] = lps[i];
        }
    }
    lps.resize(write_idx);

    // Step 3: 0.0 ms Chat-Delimiter Self-Sink Baseline per layer (NO external dummy prompt!).
    std::array<std::vector<float>, kRelayNumTrunkDsaLayers> anchor_sigs;
    std::array<double, kRelayNumTrunkDsaLayers> punct_sum{};
    std::array<size_t, kRelayNumTrunkDsaLayers> punct_cnt{};
    for (const auto& item : lps) {
        if (item.kind == RelayTokenKind::PunctOrDelim || item.kind == RelayTokenKind::StructuralControl) {
            anchor_sigs[item.layer].push_back(item.sig);
            if (item.kind == RelayTokenKind::PunctOrDelim) {
                punct_sum[item.layer] += static_cast<double>(item.sig);
                ++punct_cnt[item.layer];
            }
        }
    }
    for (uint32_t l = 0; l < L_eff; ++l) {
        const float med = relay_median_inplace(anchor_sigs[l]);
        res.self_sink_baseline[l] = std::max(0.0f, med);
        const float pmean = (punct_cnt[l] > 0ULL)
            ? static_cast<float>(punct_sum[l] / static_cast<double>(punct_cnt[l]))
            : 0.0f;
        res.punct_baseline[l] = std::max(res.self_sink_baseline[l], pmean);
    }

    // Step 4: Subtract self-sink baseline and aggregate across layers for eligible document positions.
    struct PosSignal {
        uint32_t pos = 0;
        float    val = 0.0f;
    };
    std::vector<PosSignal> doc_sig;
    doc_sig.reserve(lps.size());
    for (const auto& item : lps) {
        if (item.kind == RelayTokenKind::StructuralControl || item.kind == RelayTokenKind::RelayBuffer) {
            continue;
        }
        if (item.pos < doc_start || item.pos >= doc_end) continue;
        const float base = (item.kind == RelayTokenKind::PunctOrDelim)
            ? res.punct_baseline[item.layer]
            : res.self_sink_baseline[item.layer];
        const float clean = item.sig - base;
        if (clean > 0.0f) {
            doc_sig.push_back(PosSignal{item.pos, lw[item.layer] * clean});
        }
    }
    std::sort(doc_sig.begin(), doc_sig.end(), [](const PosSignal& a, const PosSignal& b) noexcept {
        return a.pos < b.pos;
    });
    size_t dw = 0;
    for (size_t i = 0; i < doc_sig.size(); ++i) {
        if (dw > 0 && doc_sig[i].pos == doc_sig[dw - 1].pos) {
            doc_sig[dw - 1].val += doc_sig[i].val;
        } else {
            doc_sig[dw++] = doc_sig[i];
        }
    }
    doc_sig.resize(dw);

    // Step 5: Map active document tokens to overlapping strided candidate spans (sparse, O(active)).
    const uint32_t doc_len = doc_end - doc_start;
    const uint32_t last_span_idx = (doc_len > cfg.span_len)
        ? ((doc_len - cfg.span_len + cfg.stride - 1u) / cfg.stride)
        : 0u;

    struct SpanTok {
        uint32_t span_idx = 0;
        uint32_t offset   = 0;
        float    val      = 0.0f;
    };
    std::vector<SpanTok> span_toks;
    span_toks.reserve(doc_sig.size() * static_cast<size_t>((cfg.span_len + cfg.stride - 1u) / cfg.stride));

    for (const auto& ps : doc_sig) {
        const uint32_t rel = ps.pos - doc_start;
        // Candidate span starts at doc_start + s * stride covering rel:
        //   s * stride <= rel < s * stride + span_len
        const uint32_t s_hi = std::min(last_span_idx, rel / cfg.stride);
        const uint32_t min_start_rel = (rel >= cfg.span_len - 1u) ? (rel - (cfg.span_len - 1u)) : 0u;
        const uint32_t s_lo = (min_start_rel + cfg.stride - 1u) / cfg.stride;
        for (uint32_t s = s_lo; s <= s_hi; ++s) {
            const uint32_t s_rel = s * cfg.stride;
            if (rel >= s_rel && rel < s_rel + cfg.span_len) {
                const uint32_t sp_start = doc_start + s_rel;
                const uint32_t sp_end   = std::min<uint32_t>(doc_end, sp_start + cfg.span_len);
                if (rel < sp_end - doc_start) {
                    span_toks.push_back(SpanTok{s, rel - s_rel, ps.val});
                }
            }
        }
    }

    std::sort(span_toks.begin(), span_toks.end(), [](const SpanTok& a, const SpanTok& b) noexcept {
        if (a.span_idx != b.span_idx) return a.span_idx < b.span_idx;
        return a.offset < b.offset;
    });

    // Step 6: Score candidate spans & apply Hop >= 2 Anti-Echo + [RELAY_EVIDENCE] masking.
    std::vector<RelayScoredSpan> candidates;
    std::vector<float> span_buf(cfg.span_len, 0.0f);

    size_t i = 0;
    while (i < span_toks.size()) {
        const uint32_t s_idx = span_toks[i].span_idx;
        size_t j = i;
        while (j < span_toks.size() && span_toks[j].span_idx == s_idx) ++j;

        const uint32_t sp_start = doc_start + s_idx * cfg.stride;
        const uint32_t sp_end   = std::min<uint32_t>(doc_end, sp_start + cfg.span_len);
        const RelayInterval iv{sp_start, sp_end};

        if (state.overlaps_relay_buffer(iv) || state.overlaps_replayed(iv)) {
            ++res.masked_echo_spans;
            i = j;
            continue;
        }

        const uint32_t actual_len = sp_end - sp_start;
        std::fill_n(span_buf.data(), actual_len, 0.0f);
        for (size_t t = i; t < j; ++t) {
            if (span_toks[t].offset < actual_len) {
                span_buf[span_toks[t].offset] = span_toks[t].val;
            }
        }

        float sc = 0.0f, m4 = 0.0f, t8 = 0.0f;
        score_relay_span_values(span_buf.data(), actual_len, sc, m4, t8);
        if (sc > 0.0f) {
            candidates.push_back(RelayScoredSpan{sp_start, sp_end, sc, m4, t8});
        }
        i = j;
    }

    std::sort(candidates.begin(), candidates.end(), [](const RelayScoredSpan& a, const RelayScoredSpan& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.start < b.start;
    });

    if (candidates.empty()) {
        res.stop_reason = RelayStopReason::NoPositiveSignal;
        return res;
    }

    res.top_candidate_score = candidates[0].score;

    // Step 7: Multi-hop novelty stopping criterion.
    if (state.hop >= 1u) {
        const float ratio = std::isfinite(cfg.min_novelty_ratio)
            ? std::clamp(cfg.min_novelty_ratio, 0.0f, 1.0f)
            : 0.0f;
        if (res.top_candidate_score < ratio * state.hop1_top_score) {
            res.stop_reason = RelayStopReason::BelowNoveltyThreshold;
            return res;
        }
    }

    // Step 8: Non-overlapping NMS selection respecting R <= 8 and total replay tokens <= 512.
    uint32_t rem_tok = max_total_replay_tok - state.total_replayed_tokens;
    for (const auto& cand : candidates) {
        if (res.selected_spans.size() >= max_spans_hop) break;
        const RelayInterval iv{cand.start, cand.end};
        if (iv.length() > rem_tok) continue;
        bool overlaps_sel = false;
        for (const auto& picked : res.selected_spans) {
            if (iv.overlaps(RelayInterval{picked.start, picked.end})) {
                overlaps_sel = true;
                break;
            }
        }
        if (overlaps_sel) continue;
        res.selected_spans.push_back(cand);
        rem_tok -= iv.length();
        res.selected_tokens += iv.length();
    }

    if (res.selected_spans.empty()) {
        res.stop_reason = RelayStopReason::ReplayBudgetExhausted;
        return res;
    }

    // Commit state update & trigger homothetic k on replay!
    if (state.hop == 0u) {
        state.hop1_top_score = res.selected_spans[0].score;
    }
    ++state.hop;
    res.hop_index = state.hop;
    res.executed = true;
    res.activate_homothetic_k_on_replay = true;
    for (const auto& picked : res.selected_spans) {
        state.replayed_intervals.push_back(RelayInterval{picked.start, picked.end});
    }
    state.total_replayed_tokens += res.selected_tokens;
    res.recommended_k_plan = plan_dsa_k(
        active_ctx_len,
        /*is_query_or_decode=*/true,
        layer_k_scores,
        homothetic_enabled_on_replay,
        layer_alloc_enabled_on_replay);
    return res;
}

}  // namespace nemochonk
}  // namespace hf
