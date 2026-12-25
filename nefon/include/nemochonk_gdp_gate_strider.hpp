#pragma once

// ============================================================================
// W29-7: GDP-Gate-Strider + IndexCache Cross-Layer Overlap Monitor
// ============================================================================
// Core v7 512E-QAD (95B hybrid: 32 GDP-H3 + 8 DSA, n_heads=16, n_kv_heads=1,
// head_dim=256, top_k=2048, 240 B/tok/layer EDEN-unbiased WHT-256 K4V2).
//
// Sources:
//   * Scout-1 Invention #2: GDP-Gate-Strider
//       Between DSA layer l-1 and DSA layer l, the 4 preceding GDP-H3 layers
//       compute retention gates alpha_{j,t} in (0, 1) and recurrent state-
//       update norms ||Delta S_{j,t}||_F in registers (~1.0-1.6 ms GPU
//       compute window, easily hiding 480 KiB async PCIe prefetch).
//
//       Surprise metric:
//         eta_l(t) = (1/4) * sum_{j in GDP(l)} (
//             (1 - mean_alpha_{j,t})
//             + beta * ||Delta S_{j,t}||_F / (||S_{j,t-1}||_F + eps)
//         )
//
//       Policy:
//         - Stationary (eta_l < theta_low): extend effective stride up to
//           s_max = 4 (0 PCIe bytes transferred on skipped steps).
//         - Intermediate (theta_low <= eta_l < theta_high): conservative
//           stride s_mid (default 2).
//         - Surprise (eta_l >= theta_high): fire async PCIe prefetch up to
//           4 GDP layers early (hidden behind GDP-H3 GPU compute).
//         - Monotonic safety cap: never exceed s_max steps without a refresh.
//         - Sink + recent-window invariant: exact sink tokens and the most
//           recent window (default 256 tokens) are always resident in MALL.
//
//   * DS-Web-2 #1 caveat (IndexCache arXiv:2603.12201, LatentIndex
//     arXiv:2610.04635, SPIN arXiv:2610.09025, Intel arXiv:2603.13430):
//       Distilled indexers can exhibit as little as 36% inter-layer top-k
//       overlap while native DSA indexers can exceed 80%. Because Core v7's
//       8 DSA layers are separated by 4 GDP-H3 blocks, cross-layer index
//       sharing MUST be gated by measured overlap.
//
//       IndexCacheOverlapGuard<8> computes exact O(K) Jaccard overlap for
//       adjacent DSA layer pairs (l-1, l), maintains a rolling EMA overlap,
//       enables sharing ONLY when overlap >= tau_jaccard (default 0.80), and
//       fails closed (share = false) on cold start, layer 0, invalid/non-
//       finite inputs, or any drop below threshold.
//
// Header-only C++20, hipcc host+device safe, zero heap allocation,
// < 16 KiB combined persistent state footprint.
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NC_GDP_STRIDER_HD __host__ __device__
#else
#define NC_GDP_STRIDER_HD
#endif

namespace hf::nemochonk::gdp_strider {

// ============================================================================
// Architectural Constants (Core v7 512E-QAD)
// ============================================================================

inline constexpr std::size_t kNumDsaLayers = 8u;
inline constexpr std::size_t kGdpLayersPerDsa = 4u;
inline constexpr std::size_t kMaxGdpLayersPerDsa = 8u;
inline constexpr std::size_t kTopK = 2048u;
inline constexpr std::size_t kKvBytesPerTokPerLayer = 240u;
inline constexpr std::size_t kActiveWorkingSetBytesPerLayer =
    kTopK * kKvBytesPerTokPerLayer;  // 491,520 B = 480 KiB
inline constexpr std::size_t kTotalActiveWorkingSetBytes =
    kNumDsaLayers * kActiveWorkingSetBytesPerLayer;  // 3.75 MiB

inline constexpr uint32_t kHardMaxStride = 4u;
inline constexpr uint32_t kDefaultMidStride = 2u;
inline constexpr uint32_t kDefaultSinkTokens = 4u;
inline constexpr uint32_t kDefaultRecentWindowTokens = 256u;

inline constexpr float kDefaultGdpWindowMinMs = 1.0f;
inline constexpr float kDefaultGdpWindowMaxMs = 1.6f;
inline constexpr float kDefaultPcieIdealMs = 0.02f;       // 480 KiB @ 24 GB/s
inline constexpr float kDefaultTauJaccard = 0.80f;
inline constexpr float kDefaultTauDrop = 0.70f;
inline constexpr std::size_t kTotalStateBudgetBytes = 16u * 1024u;  // 16 KiB

// ============================================================================
// Portable Scalar Helpers (hipcc host+device safe)
// ============================================================================

namespace detail {

NC_GDP_STRIDER_HD inline bool is_finite_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

NC_GDP_STRIDER_HD inline float clamp_f32(float x, float lo, float hi) noexcept {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

NC_GDP_STRIDER_HD inline float max_f32(float a, float b) noexcept {
    return (a > b) ? a : b;
}

NC_GDP_STRIDER_HD inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

NC_GDP_STRIDER_HD inline uint32_t max_u32(uint32_t a, uint32_t b) noexcept {
    return (a > b) ? a : b;
}

NC_GDP_STRIDER_HD inline uint32_t clamp_u32(uint32_t x, uint32_t lo,
                                            uint32_t hi) noexcept {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

NC_GDP_STRIDER_HD inline uint64_t min_u64(uint64_t a, uint64_t b) noexcept {
    return (a < b) ? a : b;
}

NC_GDP_STRIDER_HD inline uint64_t max_u64(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? a : b;
}

NC_GDP_STRIDER_HD inline bool is_power_of_two(std::size_t n) noexcept {
    return (n > 0u) && ((n & (n - 1u)) == 0u);
}

// SplitMix32-style finalizer for uniform hashing of sequential/strided token IDs.
NC_GDP_STRIDER_HD inline uint32_t mix_hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

}  // namespace detail

// ============================================================================
// GDP-Gate-Strider Types & Config
// ============================================================================

enum class StrideAction : uint8_t {
    Reuse = 0,
    AsyncPrefetchNow = 1,
    SyncRefresh = 2,
};

enum class EarlyPrefetchReason : uint8_t {
    None = 0,
    Surprise = 1,
    InvalidInput = 2,
};

struct GdpGateStriderConfig {
    // Weight on normalized Frobenius state delta: ||Delta S|| / (||S_prev|| + eps).
    float beta = 0.5f;
    // Denominator epsilon to keep norm ratio well-conditioned near zero state.
    float eps = 1e-6f;
    // Stationary threshold: eta < theta_low extends stride toward s_max.
    float theta_low = 0.12f;
    // Surprise threshold: eta >= theta_high fires early async PCIe prefetch.
    float theta_high = 0.35f;
    // Diagnostic EMA smoothing factor for eta_ema.
    float ema_alpha = 0.25f;
    // Monotonic safety cap (hard-clamped to [1, kHardMaxStride]).
    uint32_t s_max = kHardMaxStride;
    // Conservative stride in the intermediate band [theta_low, theta_high).
    uint32_t s_mid = kDefaultMidStride;
    // Number of GDP-H3 blocks preceding each DSA layer (Core v7 = 4).
    uint32_t gdp_layers_per_dsa = static_cast<uint32_t>(kGdpLayersPerDsa);
    // Always-resident sink token count pinned in MALL [0, min(cur_pos, sink)).
    uint32_t sink_tokens = kDefaultSinkTokens;
    // Always-resident recent window pinned in MALL [cur_pos - W, cur_pos).
    uint32_t recent_window_tokens = kDefaultRecentWindowTokens;
    // If true, a single GDP block exceeding theta_high fires early prefetch
    // even if the running mean of prior blocks in the window is still lower.
    bool trigger_on_single_block = false;
};

struct GdpObserveResult {
    bool fire_async_prefetch_now = false;
    bool transition_detected = false;
    EarlyPrefetchReason reason = EarlyPrefetchReason::None;
    uint8_t gdp_block_idx = 0u;
    uint8_t layers_ahead = 0u;
    float eta_block = 0.0f;
    float eta_running = 0.0f;
};

struct ResidentRanges {
    uint64_t sink_begin = 0u;
    uint64_t sink_end = 0u;
    uint64_t recent_begin = 0u;
    uint64_t recent_end = 0u;

    NC_GDP_STRIDER_HD bool covers_all(uint64_t cur_pos) const noexcept {
        return (cur_pos == 0u) || (sink_end >= recent_begin && recent_end >= cur_pos);
    }

    NC_GDP_STRIDER_HD bool contains(uint64_t token_pos) const noexcept {
        const bool in_sink = (token_pos >= sink_begin && token_pos < sink_end);
        const bool in_recent = (token_pos >= recent_begin && token_pos < recent_end);
        return in_sink || in_recent;
    }
};

struct StrideDecision {
    StrideAction action = StrideAction::SyncRefresh;
    uint32_t effective_stride = 1u;
    float eta = 0.0f;
    float eta_ema = 0.0f;
    bool prefetch_already_fired = false;
    bool cap_enforced = false;
    bool invalid_input = false;
    uint8_t active_buffer = 0u;
    uint8_t prefetch_layers_ahead = 0u;
    uint32_t steps_since_refresh = 0u;
    ResidentRanges resident{};
};

struct GdpLayerStats {
    float last_eta = 0.0f;
    float eta_ema = 0.0f;
    uint64_t last_refresh_pos = 0u;
    uint32_t steps_since_refresh = 0u;
    uint32_t stationary_streak = 0u;
    uint32_t effective_stride = 1u;
    uint32_t total_steps = 0u;
    uint32_t total_reuses = 0u;
    uint32_t total_early_prefetches = 0u;
    uint32_t total_sync_refreshes = 0u;
    uint32_t total_cap_refreshes = 0u;
    uint32_t total_transitions = 0u;
    uint8_t active_buffer = 0u;
    bool initialized = false;
};

// Returns true if the 480 KiB PCIe prefetch is completely hidden behind the
// intervening 4-layer GDP-H3 GPU compute window.
NC_GDP_STRIDER_HD inline bool is_prefetch_hidden(
    float pcie_transfer_ms = kDefaultPcieIdealMs,
    float gdp_window_ms = kDefaultGdpWindowMinMs) noexcept {
    if (!detail::is_finite_f32(pcie_transfer_ms) ||
        !detail::is_finite_f32(gdp_window_ms)) {
        return false;
    }
    return (pcie_transfer_ms >= 0.0f) && (gdp_window_ms > 0.0f) &&
           (pcie_transfer_ms <= gdp_window_ms);
}

// Computes exact normalized GDP block surprise term:
//   (1 - clamp(mean_alpha, 0, 1)) + beta * (max(delta_s_norm, 0) / (max(prev_s_norm, 0) + eps))
// Returns false if any input is non-finite (caller must fail closed).
NC_GDP_STRIDER_HD inline bool compute_gdp_block_surprise(
    float mean_alpha, float delta_s_norm, float prev_s_norm, float beta,
    float eps, float* out_term) noexcept {
    if (!detail::is_finite_f32(mean_alpha) ||
        !detail::is_finite_f32(delta_s_norm) ||
        !detail::is_finite_f32(prev_s_norm) || !detail::is_finite_f32(beta) ||
        !detail::is_finite_f32(eps) || eps <= 0.0f) {
        if (out_term != nullptr) {
            *out_term = std::numeric_limits<float>::infinity();
        }
        return false;
    }
    const float a = detail::clamp_f32(mean_alpha, 0.0f, 1.0f);
    const float ds = detail::max_f32(delta_s_norm, 0.0f);
    const float ps = detail::max_f32(prev_s_norm, 0.0f);
    const float b = detail::max_f32(beta, 0.0f);
    const float ratio = ds / (ps + eps);
    const float term = (1.0f - a) + b * ratio;
    if (!detail::is_finite_f32(term)) {
        if (out_term != nullptr) {
            *out_term = std::numeric_limits<float>::infinity();
        }
        return false;
    }
    if (out_term != nullptr) {
        *out_term = term;
    }
    return true;
}

// ============================================================================
// GdpGateStrider<NumDsaLayers>
// ============================================================================

template <std::size_t NumDsaLayers = kNumDsaLayers>
class GdpGateStrider {
    static_assert(NumDsaLayers >= 1u, "NumDsaLayers must be >= 1");

public:
    static constexpr std::size_t kLayers = NumDsaLayers;

    NC_GDP_STRIDER_HD GdpGateStrider() noexcept {
        sanitize_config();
        reset();
    }

    NC_GDP_STRIDER_HD explicit GdpGateStrider(
        const GdpGateStriderConfig& cfg) noexcept
        : cfg_(cfg) {
        sanitize_config();
        reset();
    }

    NC_GDP_STRIDER_HD void set_config(const GdpGateStriderConfig& cfg) noexcept {
        cfg_ = cfg;
        sanitize_config();
    }

    NC_GDP_STRIDER_HD const GdpGateStriderConfig& config() const noexcept {
        return cfg_;
    }

    NC_GDP_STRIDER_HD void reset() noexcept {
        for (std::size_t i = 0u; i < NumDsaLayers; ++i) {
            reset_layer(i);
        }
    }

    NC_GDP_STRIDER_HD void reset_layer(std::size_t dsa_idx) noexcept {
        if (dsa_idx >= NumDsaLayers) return;
        layers_[dsa_idx] = LayerState{};
    }

    // Returns always-resident sink + recent-window ranges pinned in MALL for
    // the given sequence position cur_pos.
    NC_GDP_STRIDER_HD ResidentRanges
    compute_resident_ranges(uint64_t cur_pos) const noexcept {
        ResidentRanges r{};
        r.sink_begin = 0u;
        r.sink_end = detail::min_u64(cur_pos, static_cast<uint64_t>(cfg_.sink_tokens));
        const uint64_t win = static_cast<uint64_t>(cfg_.recent_window_tokens);
        r.recent_begin = (cur_pos > win) ? (cur_pos - win) : 0u;
        r.recent_end = cur_pos;
        return r;
    }

    // Observe one GDP-H3 block directly preceding DSA layer `dsa_idx`.
    // Call up to `gdp_layers_per_dsa` times (4 in Core v7) before calling
    // `decide_prefetch_and_stride(dsa_idx, cur_pos)`.
    //
    // When surprise exceeds `theta_high` (or an input is non-finite), this
    // returns `fire_async_prefetch_now = true` immediately so the host/engine
    // can launch the 480 KiB async PCIe prefetch while the remaining GDP-H3
    // blocks execute on the GPU (`layers_ahead` reports remaining blocks).
    NC_GDP_STRIDER_HD GdpObserveResult observe_gdp_block(
        std::size_t dsa_idx, float mean_alpha, float delta_s_norm,
        float prev_s_norm) noexcept {
        GdpObserveResult res{};
        if (dsa_idx >= NumDsaLayers) {
            res.fire_async_prefetch_now = true;
            res.transition_detected = true;
            res.reason = EarlyPrefetchReason::InvalidInput;
            res.eta_block = std::numeric_limits<float>::infinity();
            res.eta_running = std::numeric_limits<float>::infinity();
            return res;
        }

        LayerState& st = layers_[dsa_idx];

        // If caller starts a fresh batch beyond gdp_layers_per_dsa without an
        // intervening decide call, keep accumulator bounded by resetting window.
        if (st.accum_count >= cfg_.gdp_layers_per_dsa) {
            clear_window(st);
        }

        const uint8_t blk_idx = st.accum_count;
        res.gdp_block_idx = blk_idx;
        res.layers_ahead = static_cast<uint8_t>(
            cfg_.gdp_layers_per_dsa - static_cast<uint32_t>(blk_idx));

        float term = 0.0f;
        const bool ok = compute_gdp_block_surprise(
            mean_alpha, delta_s_norm, prev_s_norm, cfg_.beta, cfg_.eps, &term);

        if (!ok) {
            st.poisoned = 1u;
            st.accum_count = static_cast<uint8_t>(st.accum_count + 1u);
            res.eta_block = std::numeric_limits<float>::infinity();
            res.eta_running = std::numeric_limits<float>::infinity();
            res.transition_detected = true;
            res.reason = EarlyPrefetchReason::InvalidInput;
            if (!st.early_prefetch_fired) {
                st.early_prefetch_fired = 1u;
                st.early_fire_layers_ahead = res.layers_ahead;
                res.fire_async_prefetch_now = true;
            }
            return res;
        }

        st.accum_sum += term;
        st.accum_count = static_cast<uint8_t>(st.accum_count + 1u);
        const float running_eta =
            st.accum_sum / static_cast<float>(st.accum_count);

        res.eta_block = term;
        res.eta_running =
            st.poisoned ? std::numeric_limits<float>::infinity() : running_eta;

        const bool trigger_mean = (running_eta >= cfg_.theta_high);
        const bool trigger_single =
            cfg_.trigger_on_single_block && (term >= cfg_.theta_high);

        if (st.poisoned || trigger_mean || trigger_single) {
            res.transition_detected = true;
            res.reason = st.poisoned ? EarlyPrefetchReason::InvalidInput
                                     : EarlyPrefetchReason::Surprise;
            if (!st.early_prefetch_fired) {
                st.early_prefetch_fired = 1u;
                st.early_fire_layers_ahead = res.layers_ahead;
                res.fire_async_prefetch_now = true;
            }
        }
        return res;
    }

    // Finalize the stride & prefetch decision at DSA layer `dsa_idx` for
    // sequence position `cur_pos`. Clears the per-step GDP accumulator.
    NC_GDP_STRIDER_HD StrideDecision
    decide_prefetch_and_stride(std::size_t dsa_idx, uint64_t cur_pos) noexcept {
        StrideDecision dec{};
        dec.resident = compute_resident_ranges(cur_pos);

        if (dsa_idx >= NumDsaLayers) {
            dec.action = StrideAction::SyncRefresh;
            dec.effective_stride = 1u;
            dec.eta = std::numeric_limits<float>::infinity();
            dec.invalid_input = true;
            return dec;
        }

        LayerState& st = layers_[dsa_idx];
        ++st.total_steps;

        const bool missing_obs = (st.accum_count == 0u);
        const bool invalid = missing_obs || (st.poisoned != 0u);
        const bool early_fired = (st.early_prefetch_fired != 0u);
        const uint8_t early_ahead = st.early_fire_layers_ahead;

        float eta = std::numeric_limits<float>::infinity();
        if (!invalid) {
            eta = st.accum_sum / static_cast<float>(st.accum_count);
            if (!detail::is_finite_f32(eta)) {
                eta = std::numeric_limits<float>::infinity();
            }
        }
        const bool eta_finite = detail::is_finite_f32(eta);

        // Update diagnostic EMA only on valid finite observations.
        if (eta_finite) {
            if (!st.ema_initialized) {
                st.eta_ema = eta;
                st.ema_initialized = 1u;
            } else {
                st.eta_ema = (1.0f - cfg_.ema_alpha) * st.eta_ema +
                             cfg_.ema_alpha * eta;
            }
        }
        st.last_eta = eta;
        dec.eta = eta;
        dec.eta_ema = st.eta_ema;
        dec.invalid_input = invalid || !eta_finite;

        // Clear GDP accumulator before any return path.
        clear_window(st);

        // Detect cold start or context rewind (cur_pos moved backwards).
        const bool cold_or_rewind =
            (!st.initialized) || (cur_pos < st.last_decision_pos) ||
            (cur_pos < st.last_refresh_pos);

        if (cold_or_rewind || dec.invalid_input) {
            if (early_fired && !cold_or_rewind) {
                dec.action = StrideAction::AsyncPrefetchNow;
                dec.prefetch_already_fired = true;
                dec.prefetch_layers_ahead = early_ahead;
                ++st.total_early_prefetches;
            } else {
                dec.action = StrideAction::SyncRefresh;
                ++st.total_sync_refreshes;
            }
            if (dec.invalid_input && st.initialized) {
                ++st.total_transitions;
            }
            dec.effective_stride = 1u;
            commit_refresh(st, cur_pos, 1u);
            dec.active_buffer = st.active_buffer;
            dec.steps_since_refresh = st.steps_since_refresh;
            return dec;
        }

        // Compute steps elapsed since last refresh (monotonic position delta).
        const uint64_t delta64 = cur_pos - st.last_refresh_pos;
        const uint32_t steps_since =
            (delta64 >= static_cast<uint64_t>(cfg_.s_max))
                ? cfg_.s_max
                : static_cast<uint32_t>(delta64);
        st.last_decision_pos = cur_pos;
        st.steps_since_refresh = steps_since;

        // Regime 1: Surprise transition (eta >= theta_high or early trigger).
        if (eta >= cfg_.theta_high || early_fired) {
            ++st.total_transitions;
            dec.effective_stride = 1u;
            if (early_fired) {
                dec.action = StrideAction::AsyncPrefetchNow;
                dec.prefetch_already_fired = true;
                dec.prefetch_layers_ahead = early_ahead;
                ++st.total_early_prefetches;
            } else {
                dec.action = StrideAction::SyncRefresh;
                ++st.total_sync_refreshes;
            }
            commit_refresh(st, cur_pos, 1u);
            dec.active_buffer = st.active_buffer;
            dec.steps_since_refresh = st.steps_since_refresh;
            return dec;
        }

        // Regime 2: Stationary (eta < theta_low) -> extend stride up to s_max.
        uint32_t target_stride = 1u;
        if (eta < cfg_.theta_low) {
            const uint32_t next_streak = (st.stationary_streak < UINT32_MAX)
                                             ? (st.stationary_streak + 1u)
                                             : UINT32_MAX;
            st.stationary_streak = next_streak;
            // Monotonic ramp: 1 -> 2 -> 3 -> 4 (capped strictly at s_max).
            const uint32_t ramped = (next_streak >= cfg_.s_max)
                                        ? cfg_.s_max
                                        : (next_streak + 1u);
            target_stride = detail::clamp_u32(ramped, 1u, cfg_.s_max);
        } else {
            // Regime 3: Intermediate (theta_low <= eta < theta_high).
            st.stationary_streak = 0u;
            target_stride = detail::clamp_u32(cfg_.s_mid, 1u, cfg_.s_max);
        }

        st.effective_stride = target_stride;
        dec.effective_stride = target_stride;

        // Monotonic s_max safety cap ALWAYS wins.
        if (delta64 >= static_cast<uint64_t>(cfg_.s_max)) {
            dec.action = StrideAction::SyncRefresh;
            dec.cap_enforced = true;
            ++st.total_cap_refreshes;
            ++st.total_sync_refreshes;
            // Preserve stationary_streak if stationary so cadence stays smooth.
            const uint32_t keep_streak = st.stationary_streak;
            commit_refresh(st, cur_pos, target_stride);
            st.stationary_streak = (eta < cfg_.theta_low) ? keep_streak : 0u;
            dec.active_buffer = st.active_buffer;
            dec.steps_since_refresh = st.steps_since_refresh;
            return dec;
        }

        // Skip refresh (0 PCIe bytes!) when still inside effective stride.
        if (steps_since < target_stride) {
            dec.action = StrideAction::Reuse;
            dec.active_buffer = st.active_buffer;
            dec.steps_since_refresh = steps_since;
            ++st.total_reuses;
            return dec;
        }

        // Stride elapsed -> refresh now.
        dec.action = StrideAction::SyncRefresh;
        ++st.total_sync_refreshes;
        const uint32_t keep_streak = st.stationary_streak;
        commit_refresh(st, cur_pos, target_stride);
        st.stationary_streak = (eta < cfg_.theta_low) ? keep_streak : 0u;
        dec.active_buffer = st.active_buffer;
        dec.steps_since_refresh = st.steps_since_refresh;
        return dec;
    }

    NC_GDP_STRIDER_HD GdpLayerStats layer_stats(std::size_t dsa_idx) const noexcept {
        GdpLayerStats out{};
        if (dsa_idx >= NumDsaLayers) return out;
        const LayerState& st = layers_[dsa_idx];
        out.last_eta = st.last_eta;
        out.eta_ema = st.eta_ema;
        out.last_refresh_pos = st.last_refresh_pos;
        out.steps_since_refresh = st.steps_since_refresh;
        out.stationary_streak = st.stationary_streak;
        out.effective_stride = st.effective_stride;
        out.total_steps = st.total_steps;
        out.total_reuses = st.total_reuses;
        out.total_early_prefetches = st.total_early_prefetches;
        out.total_sync_refreshes = st.total_sync_refreshes;
        out.total_cap_refreshes = st.total_cap_refreshes;
        out.total_transitions = st.total_transitions;
        out.active_buffer = st.active_buffer;
        out.initialized = (st.initialized != 0u);
        return out;
    }

private:
    struct LayerState {
        float accum_sum = 0.0f;
        float last_eta = 0.0f;
        float eta_ema = 0.0f;
        uint64_t last_refresh_pos = 0u;
        uint64_t last_decision_pos = 0u;
        uint32_t steps_since_refresh = 0u;
        uint32_t stationary_streak = 0u;
        uint32_t effective_stride = 1u;
        uint32_t total_steps = 0u;
        uint32_t total_reuses = 0u;
        uint32_t total_early_prefetches = 0u;
        uint32_t total_sync_refreshes = 0u;
        uint32_t total_cap_refreshes = 0u;
        uint32_t total_transitions = 0u;
        uint8_t accum_count = 0u;
        uint8_t active_buffer = 0u;
        uint8_t early_prefetch_fired = 0u;
        uint8_t early_fire_layers_ahead = 0u;
        uint8_t poisoned = 0u;
        uint8_t initialized = 0u;
        uint8_t ema_initialized = 0u;
        uint8_t reserved = 0u;
    };

    NC_GDP_STRIDER_HD static void clear_window(LayerState& st) noexcept {
        st.accum_sum = 0.0f;
        st.accum_count = 0u;
        st.early_prefetch_fired = 0u;
        st.early_fire_layers_ahead = 0u;
        st.poisoned = 0u;
    }

    NC_GDP_STRIDER_HD static void commit_refresh(LayerState& st,
                                                 uint64_t cur_pos,
                                                 uint32_t new_stride) noexcept {
        st.active_buffer = static_cast<uint8_t>(st.active_buffer ^ 1u);
        st.last_refresh_pos = cur_pos;
        st.last_decision_pos = cur_pos;
        st.steps_since_refresh = 0u;
        st.stationary_streak = 0u;
        st.effective_stride = new_stride;
        st.initialized = 1u;
    }

    NC_GDP_STRIDER_HD void sanitize_config() noexcept {
        if (!detail::is_finite_f32(cfg_.beta) || cfg_.beta < 0.0f) {
            cfg_.beta = 0.5f;
        }
        if (!detail::is_finite_f32(cfg_.eps) || cfg_.eps <= 0.0f) {
            cfg_.eps = 1e-6f;
        }
        if (!detail::is_finite_f32(cfg_.theta_low) || cfg_.theta_low < 0.0f) {
            cfg_.theta_low = 0.12f;
        }
        if (!detail::is_finite_f32(cfg_.theta_high) ||
            cfg_.theta_high < cfg_.theta_low) {
            cfg_.theta_high = detail::max_f32(cfg_.theta_low, 0.35f);
        }
        if (!detail::is_finite_f32(cfg_.ema_alpha)) {
            cfg_.ema_alpha = 0.25f;
        } else {
            cfg_.ema_alpha = detail::clamp_f32(cfg_.ema_alpha, 0.01f, 1.0f);
        }
        cfg_.s_max = detail::clamp_u32(cfg_.s_max, 1u, kHardMaxStride);
        cfg_.s_mid = detail::clamp_u32(cfg_.s_mid, 1u, cfg_.s_max);
        cfg_.gdp_layers_per_dsa = detail::clamp_u32(
            cfg_.gdp_layers_per_dsa, 1u,
            static_cast<uint32_t>(kMaxGdpLayersPerDsa));
    }

    GdpGateStriderConfig cfg_{};
    std::array<LayerState, NumDsaLayers> layers_{};
};

// ============================================================================
// Exact O(K) Jaccard Overlap Estimators
// ============================================================================

struct JaccardDetail {
    std::size_t intersection = 0u;
    std::size_t union_size = 0u;
    std::size_t unique_a = 0u;
    std::size_t unique_b = 0u;
    bool valid = false;
};

// Checks non-decreasing sort order in O(n).
NC_GDP_STRIDER_HD inline bool is_sorted_nondecreasing(const uint32_t* ids,
                                                      std::size_t n) noexcept {
    if (n > 0u && ids == nullptr) return false;
    for (std::size_t i = 1u; i < n; ++i) {
        if (ids[i] < ids[i - 1u]) return false;
    }
    return true;
}

// Exact O(|A| + |B|) two-pointer Jaccard overlap over sorted non-decreasing
// uint32_t index arrays. Deduplicates repeated IDs automatically.
// Returns -1.0f if either input is null (with n > 0) or unsorted; returns
// 0.0f (fail-closed) when both sets are empty.
NC_GDP_STRIDER_HD inline float exact_jaccard_sorted(
    const uint32_t* a, std::size_t na, const uint32_t* b, std::size_t nb,
    JaccardDetail* out = nullptr) noexcept {
    if (out != nullptr) *out = JaccardDetail{};
    if ((na > 0u && a == nullptr) || (nb > 0u && b == nullptr)) return -1.0f;
    if (!is_sorted_nondecreasing(a, na) || !is_sorted_nondecreasing(b, nb)) {
        return -1.0f;
    }

    std::size_t i = 0u;
    std::size_t j = 0u;
    std::size_t inter = 0u;
    std::size_t uniq_a = 0u;
    std::size_t uniq_b = 0u;

    while (i < na && j < nb) {
        const uint32_t va = a[i];
        const uint32_t vb = b[j];
        if (va == vb) {
            ++inter;
            ++uniq_a;
            ++uniq_b;
            while (i < na && a[i] == va) ++i;
            while (j < nb && b[j] == vb) ++j;
        } else if (va < vb) {
            ++uniq_a;
            while (i < na && a[i] == va) ++i;
        } else {
            ++uniq_b;
            while (j < nb && b[j] == vb) ++j;
        }
    }
    while (i < na) {
        const uint32_t va = a[i];
        ++uniq_a;
        while (i < na && a[i] == va) ++i;
    }
    while (j < nb) {
        const uint32_t vb = b[j];
        ++uniq_b;
        while (j < nb && b[j] == vb) ++j;
    }

    const std::size_t uni = uniq_a + uniq_b - inter;
    if (out != nullptr) {
        out->intersection = inter;
        out->union_size = uni;
        out->unique_a = uniq_a;
        out->unique_b = uniq_b;
        out->valid = true;
    }
    if (uni == 0u) return 0.0f;
    return static_cast<float>(static_cast<double>(inter) /
                              static_cast<double>(uni));
}

// Exact O(|A| + |B|) bitset Jaccard overlap for bounded IDs (< num_words * 64).
// Uses sparse clearing so runtime depends only on |A| + |B|, NOT num_words.
// Caller owns zero-initialized `bitset_a[num_words]` and `bitset_b[num_words]`;
// both arrays are restored to all zeros before returning.
// Returns -1.0f if any ID >= num_words * 64 or pointers are invalid.
NC_GDP_STRIDER_HD inline float exact_jaccard_bitset(
    const uint32_t* a, std::size_t na, const uint32_t* b, std::size_t nb,
    uint64_t* bitset_a, uint64_t* bitset_b, std::size_t num_words,
    JaccardDetail* out = nullptr) noexcept {
    if (out != nullptr) *out = JaccardDetail{};
    if ((na > 0u && a == nullptr) || (nb > 0u && b == nullptr)) return -1.0f;
    if ((na > 0u || nb > 0u) &&
        (bitset_a == nullptr || bitset_b == nullptr || num_words == 0u)) {
        return -1.0f;
    }
    if (na == 0u && nb == 0u) {
        if (out != nullptr) out->valid = true;
        return 0.0f;
    }

    const uint64_t max_id_excl = static_cast<uint64_t>(num_words) * 64ULL;
    std::size_t uniq_a = 0u;
    std::size_t uniq_b = 0u;
    std::size_t inter = 0u;
    bool overflow = false;

    for (std::size_t i = 0u; i < na; ++i) {
        const uint32_t id = a[i];
        if (static_cast<uint64_t>(id) >= max_id_excl) {
            overflow = true;
            break;
        }
        const std::size_t w = static_cast<std::size_t>(id >> 6u);
        const uint64_t bit = 1ULL << (id & 63u);
        if ((bitset_a[w] & bit) == 0ULL) {
            bitset_a[w] |= bit;
            ++uniq_a;
        }
    }

    if (!overflow) {
        for (std::size_t j = 0u; j < nb; ++j) {
            const uint32_t id = b[j];
            if (static_cast<uint64_t>(id) >= max_id_excl) {
                overflow = true;
                break;
            }
            const std::size_t w = static_cast<std::size_t>(id >> 6u);
            const uint64_t bit = 1ULL << (id & 63u);
            if ((bitset_b[w] & bit) == 0ULL) {
                bitset_b[w] |= bit;
                ++uniq_b;
                if ((bitset_a[w] & bit) != 0ULL) {
                    ++inter;
                }
            }
        }
    }

    // Sparse O(|A| + |B|) cleanup back to all zeros.
    for (std::size_t i = 0u; i < na; ++i) {
        const uint32_t id = a[i];
        if (static_cast<uint64_t>(id) < max_id_excl) {
            bitset_a[static_cast<std::size_t>(id >> 6u)] = 0ULL;
        } else {
            break;
        }
    }
    for (std::size_t j = 0u; j < nb; ++j) {
        const uint32_t id = b[j];
        if (static_cast<uint64_t>(id) < max_id_excl) {
            bitset_b[static_cast<std::size_t>(id >> 6u)] = 0ULL;
        } else {
            break;
        }
    }

    if (overflow) return -1.0f;

    const std::size_t uni = uniq_a + uniq_b - inter;
    if (out != nullptr) {
        out->intersection = inter;
        out->union_size = uni;
        out->unique_a = uniq_a;
        out->unique_b = uniq_b;
        out->valid = true;
    }
    if (uni == 0u) return 0.0f;
    return static_cast<float>(static_cast<double>(inter) /
                              static_cast<double>(uni));
}

// Exact O(|A| + |B|) expected open-addressing hash Jaccard overlap for
// arbitrary 32-bit token IDs (supports 8M+ contexts and full [0..UINT32_MAX]).
// Requirements: `cap` must be a power of two and `cap >= na + nb` (recommended
// `cap >= 2 * (na + nb)` for <= 0.5 load factor).
// State encoding: 0 = empty, 1 = in A, 2 = in B, 3 = in both A and B.
NC_GDP_STRIDER_HD inline float exact_jaccard_hash(
    const uint32_t* a, std::size_t na, const uint32_t* b, std::size_t nb,
    uint32_t* keys, uint8_t* states, std::size_t cap,
    JaccardDetail* out = nullptr) noexcept {
    if (out != nullptr) *out = JaccardDetail{};
    if ((na > 0u && a == nullptr) || (nb > 0u && b == nullptr)) return -1.0f;
    if (na == 0u && nb == 0u) {
        if (out != nullptr) out->valid = true;
        return 0.0f;
    }
    if (keys == nullptr || states == nullptr || !detail::is_power_of_two(cap) ||
        cap < (na + nb)) {
        return -1.0f;
    }

    const std::size_t mask = cap - 1u;
    for (std::size_t i = 0u; i < cap; ++i) {
        states[i] = 0u;
    }

    std::size_t uniq_a = 0u;
    std::size_t uniq_b = 0u;
    std::size_t inter = 0u;

    for (std::size_t i = 0u; i < na; ++i) {
        const uint32_t id = a[i];
        std::size_t slot = static_cast<std::size_t>(detail::mix_hash_u32(id)) & mask;
        for (;;) {
            const uint8_t st = states[slot];
            if (st == 0u) {
                keys[slot] = id;
                states[slot] = 1u;
                ++uniq_a;
                break;
            }
            if (keys[slot] == id) {
                break;  // Duplicate inside A.
            }
            slot = (slot + 1u) & mask;
        }
    }

    for (std::size_t j = 0u; j < nb; ++j) {
        const uint32_t id = b[j];
        std::size_t slot = static_cast<std::size_t>(detail::mix_hash_u32(id)) & mask;
        for (;;) {
            const uint8_t st = states[slot];
            if (st == 0u) {
                keys[slot] = id;
                states[slot] = 2u;
                ++uniq_b;
                break;
            }
            if (keys[slot] == id) {
                if (st == 1u) {
                    states[slot] = 3u;
                    ++uniq_b;
                    ++inter;
                }
                break;  // Already counted in B if st == 2 or 3.
            }
            slot = (slot + 1u) & mask;
        }
    }

    const std::size_t uni = uniq_a + uniq_b - inter;
    if (out != nullptr) {
        out->intersection = inter;
        out->union_size = uni;
        out->unique_a = uniq_a;
        out->unique_b = uniq_b;
        out->valid = true;
    }
    if (uni == 0u) return 0.0f;
    return static_cast<float>(static_cast<double>(inter) /
                              static_cast<double>(uni));
}

// ============================================================================
// IndexCache Cross-Layer Overlap Guard
// ============================================================================

struct IndexCacheOverlapConfig {
    // Rolling EMA overlap threshold required to enable cross-layer sharing.
    float tau_jaccard = kDefaultTauJaccard;  // 0.80
    // Immediate cliff-drop disable threshold (clamped <= tau_jaccard).
    float tau_drop = kDefaultTauDrop;        // 0.70
    // Rolling EMA smoothing factor.
    float ema_alpha = 0.25f;
    // Minimum valid observations before sharing may be enabled (fail-closed).
    uint32_t min_observations = 4u;
    // Consecutive observations >= tau_jaccard required to turn sharing ON.
    uint32_t enable_hysteresis = 2u;
};

struct OverlapLayerStats {
    float ema_jaccard = 0.0f;
    float last_jaccard = 0.0f;
    float min_jaccard = 0.0f;
    float max_jaccard = 0.0f;
    uint32_t obs_count = 0u;
    uint32_t above_streak = 0u;
    uint32_t below_streak = 0u;
    uint32_t invalid_obs = 0u;
    uint32_t share_enable_count = 0u;
    uint32_t share_disable_count = 0u;
    bool share_enabled = false;
};

template <std::size_t NumDsaLayers = kNumDsaLayers, std::size_t MaxTopK = kTopK>
class IndexCacheOverlapGuard {
    static_assert(NumDsaLayers >= 1u, "NumDsaLayers must be >= 1");
    static_assert(MaxTopK >= 1u, "MaxTopK must be >= 1");

public:
    static constexpr std::size_t kLayers = NumDsaLayers;
    static constexpr std::size_t kMaxTopK = MaxTopK;

    NC_GDP_STRIDER_HD IndexCacheOverlapGuard() noexcept {
        sanitize_config();
        reset();
    }

    NC_GDP_STRIDER_HD explicit IndexCacheOverlapGuard(
        const IndexCacheOverlapConfig& cfg) noexcept
        : cfg_(cfg) {
        sanitize_config();
        reset();
    }

    NC_GDP_STRIDER_HD void set_config(
        const IndexCacheOverlapConfig& cfg) noexcept {
        cfg_ = cfg;
        sanitize_config();
        // Re-check all active layers against the updated threshold (fail closed).
        for (std::size_t i = 1u; i < NumDsaLayers; ++i) {
            LayerOverlapState& st = layers_[i];
            if (st.share_enabled &&
                (!st.ema_initialized || st.ema_jaccard < cfg_.tau_jaccard ||
                 st.last_jaccard < cfg_.tau_drop ||
                 st.obs_count < cfg_.min_observations)) {
                st.share_enabled = 0u;
                ++st.share_disable_count;
                st.above_streak = 0u;
            }
        }
    }

    NC_GDP_STRIDER_HD const IndexCacheOverlapConfig& config() const noexcept {
        return cfg_;
    }

    NC_GDP_STRIDER_HD void reset() noexcept {
        for (std::size_t i = 0u; i < NumDsaLayers; ++i) {
            layers_[i] = LayerOverlapState{};
        }
        prev_step_id_ = 0u;
        prev_count_ = 0u;
        prev_layer_idx_ = 0u;
        prev_valid_ = 0u;
    }

    NC_GDP_STRIDER_HD void reset_layer(std::size_t dsa_idx) noexcept {
        if (dsa_idx >= NumDsaLayers) return;
        layers_[dsa_idx] = LayerOverlapState{};
        if (prev_valid_ && prev_layer_idx_ == dsa_idx) {
            prev_valid_ = 0u;
            prev_count_ = 0u;
        }
    }

    // Fail-closed gate: returns true ONLY when `dsa_idx in [1, NumDsaLayers)`
    // AND its rolling Jaccard overlap vs `dsa_idx - 1` satisfies tau_jaccard
    // after warmup and hysteresis. Layer 0 and out-of-range always return false.
    NC_GDP_STRIDER_HD bool can_reuse_prev_layer(
        std::size_t dsa_idx) const noexcept {
        if (dsa_idx == 0u || dsa_idx >= NumDsaLayers) return false;
        return layers_[dsa_idx].share_enabled != 0u;
    }

    // Bitmask of DSA layers currently approved to reuse layer (l - 1)'s index.
    NC_GDP_STRIDER_HD uint32_t shareable_mask() const noexcept {
        uint32_t mask = 0u;
        for (std::size_t i = 1u; i < NumDsaLayers && i < 32u; ++i) {
            if (layers_[i].share_enabled != 0u) {
                mask |= (1u << static_cast<uint32_t>(i));
            }
        }
        return mask;
    }

    // Inject an already-computed Jaccard overlap in [0, 1] for pair (l-1, l).
    // Invalid / NaN / out-of-range values fail closed immediately.
    NC_GDP_STRIDER_HD bool observe_overlap_ratio(std::size_t dsa_idx,
                                                 float raw_jaccard) noexcept {
        if (dsa_idx == 0u || dsa_idx >= NumDsaLayers) return false;
        LayerOverlapState& st = layers_[dsa_idx];

        if (!detail::is_finite_f32(raw_jaccard) || raw_jaccard < 0.0f ||
            raw_jaccard > 1.0f) {
            fail_closed(st);
            return false;
        }

        st.last_jaccard = raw_jaccard;
        if (!st.ema_initialized) {
            st.ema_jaccard = raw_jaccard;
            st.min_jaccard = raw_jaccard;
            st.max_jaccard = raw_jaccard;
            st.ema_initialized = 1u;
        } else {
            st.ema_jaccard = (1.0f - cfg_.ema_alpha) * st.ema_jaccard +
                             cfg_.ema_alpha * raw_jaccard;
            if (raw_jaccard < st.min_jaccard) st.min_jaccard = raw_jaccard;
            if (raw_jaccard > st.max_jaccard) st.max_jaccard = raw_jaccard;
        }
        if (st.obs_count < UINT32_MAX) ++st.obs_count;

        const bool raw_above = (raw_jaccard >= cfg_.tau_jaccard);
        const bool ema_above = (st.ema_jaccard >= cfg_.tau_jaccard);

        if (raw_above) {
            if (st.above_streak < UINT32_MAX) ++st.above_streak;
            st.below_streak = 0u;
        } else {
            st.above_streak = 0u;
            if (st.below_streak < UINT32_MAX) ++st.below_streak;
        }

        // Fail-closed disable: immediate drop if EMA dips below tau_jaccard OR
        // raw observation drops below tau_drop (catches sudden 85% -> 36% cliff).
        if (st.share_enabled != 0u) {
            if (!ema_above || raw_jaccard < cfg_.tau_drop) {
                st.share_enabled = 0u;
                ++st.share_disable_count;
            }
        } else {
            // Enable ONLY when warmup, EMA, raw, and hysteresis all pass.
            if (st.obs_count >= cfg_.min_observations && ema_above && raw_above &&
                st.above_streak >= cfg_.enable_hysteresis) {
                st.share_enabled = 1u;
                ++st.share_enable_count;
            }
        }

        return st.share_enabled != 0u;
    }

    // Sequential single-buffer API (uses only 8 KiB internal buffer for
    // MaxTopK=2048). Call in ascending DSA layer order 0, 1, ..., 7 for each
    // decode/prefill `step_id` with sorted non-decreasing top-k IDs.
    // Returns updated `can_reuse_prev_layer(dsa_idx)`.
    NC_GDP_STRIDER_HD bool observe_layer_sorted(
        std::size_t dsa_idx, const uint32_t* sorted_ids, std::size_t count,
        uint64_t step_id, JaccardDetail* detail_out = nullptr) noexcept {
        if (detail_out != nullptr) *detail_out = JaccardDetail{};
        if (dsa_idx >= NumDsaLayers) return false;

        if (count > MaxTopK || (count > 0u && sorted_ids == nullptr) ||
            !is_sorted_nondecreasing(sorted_ids, count)) {
            if (dsa_idx > 0u) fail_closed(layers_[dsa_idx]);
            prev_valid_ = 0u;
            prev_count_ = 0u;
            return false;
        }

        bool share = false;
        if (dsa_idx > 0u) {
            if (prev_valid_ != 0u && prev_step_id_ == step_id &&
                prev_layer_idx_ == (dsa_idx - 1u)) {
                const float j = exact_jaccard_sorted(
                    prev_ids_.data(), static_cast<std::size_t>(prev_count_),
                    sorted_ids, count, detail_out);
                if (j < 0.0f) {
                    fail_closed(layers_[dsa_idx]);
                    share = false;
                } else {
                    share = observe_overlap_ratio(dsa_idx, j);
                }
            } else {
                // Missing or stale adjacent layer -> fail closed, do not poison
                // EMA with cross-step or non-adjacent comparisons.
                share = can_reuse_prev_layer(dsa_idx);
            }
        }

        for (std::size_t i = 0u; i < count; ++i) {
            prev_ids_[i] = sorted_ids[i];
        }
        prev_count_ = static_cast<uint32_t>(count);
        prev_layer_idx_ = static_cast<uint8_t>(dsa_idx);
        prev_step_id_ = step_id;
        prev_valid_ = 1u;
        return share;
    }

    // Direct sorted pair observation for adjacent pair (dsa_idx - 1, dsa_idx).
    // Returns exact Jaccard in [0, 1], or -1.0f on invalid/unsorted input.
    NC_GDP_STRIDER_HD float observe_pair_sorted(
        std::size_t dsa_idx, const uint32_t* prev_sorted, std::size_t prev_n,
        const uint32_t* cur_sorted, std::size_t cur_n,
        JaccardDetail* detail_out = nullptr) noexcept {
        if (dsa_idx == 0u || dsa_idx >= NumDsaLayers) {
            if (detail_out != nullptr) *detail_out = JaccardDetail{};
            return -1.0f;
        }
        const float j = exact_jaccard_sorted(prev_sorted, prev_n, cur_sorted,
                                             cur_n, detail_out);
        if (j < 0.0f) {
            fail_closed(layers_[dsa_idx]);
            return -1.0f;
        }
        (void)observe_overlap_ratio(dsa_idx, j);
        return j;
    }

    // Direct unsorted pair observation using caller-provided bitsets (O(K)).
    NC_GDP_STRIDER_HD float observe_pair_bitset(
        std::size_t dsa_idx, const uint32_t* prev_ids, std::size_t prev_n,
        const uint32_t* cur_ids, std::size_t cur_n, uint64_t* bitset_a,
        uint64_t* bitset_b, std::size_t num_words,
        JaccardDetail* detail_out = nullptr) noexcept {
        if (dsa_idx == 0u || dsa_idx >= NumDsaLayers) {
            if (detail_out != nullptr) *detail_out = JaccardDetail{};
            return -1.0f;
        }
        const float j = exact_jaccard_bitset(prev_ids, prev_n, cur_ids, cur_n,
                                             bitset_a, bitset_b, num_words,
                                             detail_out);
        if (j < 0.0f) {
            fail_closed(layers_[dsa_idx]);
            return -1.0f;
        }
        (void)observe_overlap_ratio(dsa_idx, j);
        return j;
    }

    // Direct unsorted pair observation using caller-provided hash table (O(K)).
    NC_GDP_STRIDER_HD float observe_pair_hash(
        std::size_t dsa_idx, const uint32_t* prev_ids, std::size_t prev_n,
        const uint32_t* cur_ids, std::size_t cur_n, uint32_t* keys,
        uint8_t* states, std::size_t cap,
        JaccardDetail* detail_out = nullptr) noexcept {
        if (dsa_idx == 0u || dsa_idx >= NumDsaLayers) {
            if (detail_out != nullptr) *detail_out = JaccardDetail{};
            return -1.0f;
        }
        const float j = exact_jaccard_hash(prev_ids, prev_n, cur_ids, cur_n,
                                           keys, states, cap, detail_out);
        if (j < 0.0f) {
            fail_closed(layers_[dsa_idx]);
            return -1.0f;
        }
        (void)observe_overlap_ratio(dsa_idx, j);
        return j;
    }

    NC_GDP_STRIDER_HD OverlapLayerStats
    layer_stats(std::size_t dsa_idx) const noexcept {
        OverlapLayerStats out{};
        if (dsa_idx >= NumDsaLayers) return out;
        const LayerOverlapState& st = layers_[dsa_idx];
        out.ema_jaccard = st.ema_jaccard;
        out.last_jaccard = st.last_jaccard;
        out.min_jaccard = st.min_jaccard;
        out.max_jaccard = st.max_jaccard;
        out.obs_count = st.obs_count;
        out.above_streak = st.above_streak;
        out.below_streak = st.below_streak;
        out.invalid_obs = st.invalid_obs;
        out.share_enable_count = st.share_enable_count;
        out.share_disable_count = st.share_disable_count;
        out.share_enabled = (st.share_enabled != 0u);
        return out;
    }

private:
    struct LayerOverlapState {
        float ema_jaccard = 0.0f;
        float last_jaccard = 0.0f;
        float min_jaccard = 0.0f;
        float max_jaccard = 0.0f;
        uint32_t obs_count = 0u;
        uint32_t above_streak = 0u;
        uint32_t below_streak = 0u;
        uint32_t invalid_obs = 0u;
        uint32_t share_enable_count = 0u;
        uint32_t share_disable_count = 0u;
        uint8_t share_enabled = 0u;
        uint8_t ema_initialized = 0u;
        uint8_t reserved[2] = {0u, 0u};
    };

    NC_GDP_STRIDER_HD static void fail_closed(LayerOverlapState& st) noexcept {
        if (st.share_enabled != 0u) {
            st.share_enabled = 0u;
            ++st.share_disable_count;
        }
        st.above_streak = 0u;
        if (st.below_streak < UINT32_MAX) ++st.below_streak;
        if (st.invalid_obs < UINT32_MAX) ++st.invalid_obs;
    }

    NC_GDP_STRIDER_HD void sanitize_config() noexcept {
        if (!detail::is_finite_f32(cfg_.tau_jaccard)) {
            cfg_.tau_jaccard = kDefaultTauJaccard;
        } else {
            cfg_.tau_jaccard = detail::clamp_f32(cfg_.tau_jaccard, 0.0f, 1.0f);
        }
        if (!detail::is_finite_f32(cfg_.tau_drop)) {
            cfg_.tau_drop = detail::clamp_f32(kDefaultTauDrop, 0.0f,
                                              cfg_.tau_jaccard);
        } else {
            cfg_.tau_drop = detail::clamp_f32(cfg_.tau_drop, 0.0f,
                                              cfg_.tau_jaccard);
        }
        if (!detail::is_finite_f32(cfg_.ema_alpha)) {
            cfg_.ema_alpha = 0.25f;
        } else {
            cfg_.ema_alpha = detail::clamp_f32(cfg_.ema_alpha, 0.01f, 1.0f);
        }
        cfg_.min_observations = detail::max_u32(cfg_.min_observations, 1u);
        cfg_.enable_hysteresis = detail::max_u32(cfg_.enable_hysteresis, 1u);
    }

    IndexCacheOverlapConfig cfg_{};
    std::array<LayerOverlapState, NumDsaLayers> layers_{};
    std::array<uint32_t, MaxTopK> prev_ids_{};
    uint64_t prev_step_id_ = 0u;
    uint32_t prev_count_ = 0u;
    uint8_t prev_layer_idx_ = 0u;
    uint8_t prev_valid_ = 0u;
    uint8_t reserved_[2] = {0u, 0u};
};

// ============================================================================
// Compile-Time Footprint Verification (< 16 KiB Combined State)
// ============================================================================

inline constexpr std::size_t kCombinedCoreV7StateBytes =
    sizeof(GdpGateStrider<kNumDsaLayers>) +
    sizeof(IndexCacheOverlapGuard<kNumDsaLayers, kTopK>);

static_assert(sizeof(GdpGateStrider<kNumDsaLayers>) < 2048u,
              "GdpGateStrider<8> must remain compact (< 2 KiB)");
static_assert(kCombinedCoreV7StateBytes < kTotalStateBudgetBytes,
              "Combined GDP-Gate-Strider + IndexCacheOverlapGuard state must "
              "fit strictly below 16 KiB");

}  // namespace hf::nemochonk::gdp_strider
