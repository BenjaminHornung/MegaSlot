#pragma once

// ============================================================================
// W28-2: DeepConf-CB4 + Self-Certainty Standalone Confidence Module
//        (Scout-4 Invention #1, 0 CU, zero-weight, header-only C++20)
//
// Consumes hf::nemochonk::TopKLogprobRowOut (176 B/row, 20 top logprobs)
// directly from the GPU Top-K logprob readout without any conversion or D2H
// copy. CPU-only / host-safe; also compiles as a header inside hipcc/CUDA TUs.
//
// References:
//   - DeepConf: arXiv:2508.15260 (Fu et al., 2025)
//       Token confidence  C_t = -(1/k) sum_{i=1..k} log P_t(i)     (Eq. 2)
//       Group confidence  G_t = (1/W) sum_{j=t-W+1..t} C_j         (Eq. 4)
//       Lowest group conf L   = min over full windows of G          (Eq. 6)
//       Tail confidence   T   = mean C_t over last tail_n tokens    (Eq. 7)
//       Online threshold  s   = Percentile_{100-eta}(warmup L)
//         DeepConf-low  eta = 10% -> 90th percentile (aggressive)
//         DeepConf-high eta = 90% -> 10th percentile (conservative)
//   - Self-Certainty: arXiv:2502.18581 (Kang et al., NeurIPS 2025)
//       SC_t = KL(U || p_t) = -(1/V) sum_v log(V * p_v)
//       Higher = sharper / more confident; reward-free Best-of-N score.
//
// Provides:
//   1. Per-token metrics from Top-K logprobs + vocab size V:
//        token_confidence_from_topk / self_certainty_from_topk /
//        shannon_entropy_from_topk (+ direct TopKLogprobRowOut overloads)
//   2. DeepConfSlotTracker: zero-allocation fixed ring buffer (W <= 256) with
//      group_conf, lowest_group_conf, tail_conf, mean_self_certainty,
//      token_count, warmup gating and snapshot_state()/restore_state().
//   3. DeepConfBatchCoordinator<MAX_SLOTS=8>: online DeepConf-low / -high
//      threshold calibration, mid-generation prune decision, best live refork
//      donor selection and offline confidence-weighted voting / Best-of-N.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

// Under a CUDA/HIP compiler pull in the real GPU readout struct (idempotent;
// pragma-once header). Pure host C++ builds use the byte-identical fallback
// below so unit tests compile without CUDA toolkits.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__) || \
    defined(__CUDA_ARCH__)
#include "nemochonk_kernels.cuh"
#define NEMOCHONK_DEEPCONF_KERNELS_HEADER_INCLUDED 1
#endif

namespace hf {
namespace nemochonk {

#if !defined(NEMOCHONK_DEEPCONF_KERNELS_HEADER_INCLUDED)
// Byte-identical host fallback of nemochonk_kernels.cuh TopKLogprobRowOut.
struct alignas(16) TopKLogprobRowOut {
    int32_t target_id;
    float   target_logprob;
    int32_t top_ids[20];
    float   top_logprobs[20];
};
#endif

static_assert(sizeof(TopKLogprobRowOut) == 176u,
              "TopKLogprobRowOut must remain 176 B/row (20 top logprobs)");
static_assert(alignof(TopKLogprobRowOut) == 16u,
              "TopKLogprobRowOut must remain 16-byte aligned");
static_assert(offsetof(TopKLogprobRowOut, target_logprob) == 4u,
              "TopKLogprobRowOut::target_logprob offset changed");
static_assert(offsetof(TopKLogprobRowOut, top_ids) == 8u,
              "TopKLogprobRowOut::top_ids offset changed");
static_assert(offsetof(TopKLogprobRowOut, top_logprobs) == 88u,
              "TopKLogprobRowOut::top_logprobs offset changed");

}  // namespace nemochonk
}  // namespace hf

namespace hf::nemochonk::deepconf {

// ----------------------------------------------------------------------------
// Constants
// ----------------------------------------------------------------------------
inline constexpr int kDeepConfMaxTopK = 20;          // TopKLogprobRowOut::top_logprobs[20]
inline constexpr size_t kDeepConfMaxWindow = 256;    // max sliding window / ring capacity
inline constexpr size_t kDeepConfDefaultWindow = 128;// default DeepConf group window W
inline constexpr size_t kDeepConfDefaultTail = 64;   // default tail confidence length
inline constexpr uint32_t kDeepConfDefaultMinTokens = 64;  // default warmup gate
inline constexpr double kDeepConfTailMassEps = 1e-12;      // residual tail mass floor
inline constexpr size_t kDeepConfMaxWarmupTraces = 256;    // fixed warmup buffer cap
inline constexpr double kDeepConfDefaultVoteGamma = 2.0;   // exp(gamma * z) sharpness
inline constexpr double kDeepConfLowKeepRatio = 0.10;      // DeepConf-low  eta = 10%
inline constexpr double kDeepConfHighKeepRatio = 0.90;     // DeepConf-high eta = 90%

// ----------------------------------------------------------------------------
// Public token metrics container
// ----------------------------------------------------------------------------
struct TokenMetrics {
    // DeepConf Eq. 2: C_t = -(1/k) sum_{i=1..k} log p_i  (higher = more confident)
    double token_confidence = std::numeric_limits<double>::quiet_NaN();
    // Self-Certainty: KL(U || q_t) over top-k + uniform tail (higher = sharper)
    double self_certainty = std::numeric_limits<double>::quiet_NaN();
    // Top-k + uniform tail Shannon entropy estimate in nats (0..log V)
    double shannon_entropy = std::numeric_limits<double>::quiet_NaN();
    // Residual tail mass max(1 - sum_{i=1..k} p_i, 0)
    double tail_mass = std::numeric_limits<double>::quiet_NaN();
    int valid_k = 0;       // number of finite top-k entries actually consumed
    int requested_k = 0;   // requested k after clamping to [0, kDeepConfMaxTopK]
    bool valid = false;    // true when at least one finite top-k entry was seen
};

namespace detail {

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kPosInf = std::numeric_limits<double>::infinity();

// Clamp a valid log-probability into (-inf, 0]. Float readouts can round a
// theoretical 0.0 logprob to +1e-7; treat any positive value as 0.
inline double clamp_logprob(double lp) noexcept {
    return (lp > 0.0) ? 0.0 : lp;
}

// Core Top-K metric engine. Consumes at most kDeepConfMaxTopK entries from
// top_logprobs[]. NaN / +Inf / -Inf entries are skipped (the GPU kernel pads
// unused top_ids/top_logprobs slots with -Inf). Empty or all-invalid inputs
// leave TokenMetrics::valid == false with NaN outputs.
//
// Let the finite entries be l_i (i = 1..n), p_i = exp(l_i), S = sum p_i:
//   token_confidence = -(1/n) sum l_i
//   r                = max(1 - S, eps)        residual tail mass
//   p_tail           = r / (V - n)            uniform per-token tail prob
//   entropy          = -sum p_i l_i - (1 - max(1 - S, 0)) as tail term
//                    = -sum p_i l_i - r_raw * log(r_raw / (V - n))
//   self_certainty   = -(1/V) [ sum_i log(V p_i) + (V-n) log(V p_tail) ]
//                    = -(1/V) [ n log V + sum l_i
//                               + (V-n) log(V r / (V-n)) ]
// When n == V there is no tail; when V <= 0 only token confidence is computed.
inline TokenMetrics compute_topk_metrics(const float* top_logprobs, int k,
                                         int vocab_size) noexcept {
    TokenMetrics out{};
    if (top_logprobs == nullptr || k <= 0) {
        return out;
    }
    const int clamped_k = (k > kDeepConfMaxTopK) ? kDeepConfMaxTopK : k;
    int limit = clamped_k;
    if (vocab_size > 0 && vocab_size < limit) {
        limit = vocab_size;
    }
    out.requested_k = clamped_k;

    double lps[kDeepConfMaxTopK];
    double probs[kDeepConfMaxTopK];
    int n = 0;
    for (int i = 0; i < limit; ++i) {
        const double raw_lp = static_cast<double>(top_logprobs[i]);
        if (!std::isfinite(raw_lp)) {
            continue;  // skip NaN, +/-Inf (padding slots are -Inf)
        }
        const double lp = clamp_logprob(raw_lp);
        lps[n] = lp;
        probs[n] = std::exp(lp);
        ++n;
    }
    if (n == 0) {
        return out;
    }
    out.valid_k = n;
    out.valid = true;

    double sum_lp = 0.0;
    double sum_p = 0.0;
    double weighted_lp = 0.0;  // sum p_i * l_i  (<= 0)
    for (int i = 0; i < n; ++i) {
        sum_lp += lps[i];
        sum_p += probs[i];
        weighted_lp += probs[i] * lps[i];
    }
    out.token_confidence = -sum_lp / static_cast<double>(n);

    if (vocab_size <= 0) {
        return out;
    }

    const double vocab = static_cast<double>(vocab_size);
    const double log_vocab = std::log(vocab);
    const int tail_count_int = vocab_size - n;  // >= 0 since n <= limit <= V
    const double tail_count = static_cast<double>(tail_count_int);

    double rem_raw = 1.0 - sum_p;
    if (!(rem_raw > 0.0)) {
        rem_raw = 0.0;
    }
    out.tail_mass = rem_raw;

    // Fast Top-K + residual-tail Shannon entropy (nats).
    double entropy = -weighted_lp;
    if (tail_count_int > 0 && rem_raw > 0.0) {
        const double per_tail = rem_raw / tail_count;
        entropy -= rem_raw * std::log(per_tail);
    }
    if (!(entropy >= 0.0)) {
        entropy = 0.0;
    }
    if (entropy > log_vocab) {
        entropy = log_vocab;
    }
    out.shannon_entropy = entropy;

    // Self-Certainty = KL(U || q) with uniform residual tail smoothing.
    const double rem = (rem_raw > kDeepConfTailMassEps) ? rem_raw : kDeepConfTailMassEps;
    const double top_term = static_cast<double>(n) * log_vocab + sum_lp;
    double tail_term = 0.0;
    if (tail_count_int > 0) {
        const double per_tail = rem / tail_count;
        tail_term = tail_count * (log_vocab + std::log(per_tail));
    }
    double self_cert = -(top_term + tail_term) / vocab;
    if (!(self_cert > 0.0)) {
        self_cert = 0.0;  // guard tiny negative rounding (exact KL >= 0)
    }
    out.self_certainty = self_cert;
    return out;
}

// Min-max normalize v into [0, 1]; zero range or non-finite inputs map to 0.
inline double normalize_unit(double v, double min_v, double max_v) noexcept {
    if (!std::isfinite(v) || !std::isfinite(min_v) || !std::isfinite(max_v)) {
        return 0.0;
    }
    const double range = max_v - min_v;
    if (!(range > 1e-12)) {
        return 0.0;
    }
    const double z = (v - min_v) / range;
    if (z < 0.0) {
        return 0.0;
    }
    if (z > 1.0) {
        return 1.0;
    }
    return z;
}

}  // namespace detail

// ----------------------------------------------------------------------------
// Per-token metric functions (Top-K logprobs + vocab size)
// ----------------------------------------------------------------------------

// DeepConf Eq. 2: token confidence C = -(1/k) sum_{i=1..k} log p_i.
// k is clamped to [0, 20]; non-finite entries are skipped; empty -> NaN.
inline double token_confidence_from_topk(const float* top_logprobs, int k) noexcept {
    return detail::compute_topk_metrics(top_logprobs, k, 0).token_confidence;
}

// Self-Certainty: tail-smoothed KL divergence from the uniform distribution,
// SC = -(1/V) sum_v log(V p_v), with top-K probabilities exp(l_i) and the
// residual mass max(1 - sum_i p_i, eps) spread uniformly over the V-k tail
// tokens. Returns NaN for invalid/empty input (V <= 0, k <= 0, null).
inline double self_certainty_from_topk(const float* top_logprobs, int k,
                                       int vocab_size) noexcept {
    if (vocab_size <= 0) {
        return detail::kNaN;
    }
    return detail::compute_topk_metrics(top_logprobs, k, vocab_size).self_certainty;
}

// Fast Shannon entropy (nats) from Top-K probabilities plus a uniform residual
// tail over the remaining V-k tokens. Reusable for EG-Looper gating.
inline double shannon_entropy_from_topk(const float* top_logprobs, int k,
                                        int vocab_size) noexcept {
    if (vocab_size <= 0) {
        return detail::kNaN;
    }
    return detail::compute_topk_metrics(top_logprobs, k, vocab_size).shannon_entropy;
}

inline TokenMetrics token_metrics_from_topk(const float* top_logprobs, int k,
                                            int vocab_size) noexcept {
    return detail::compute_topk_metrics(top_logprobs, k, vocab_size);
}

// Direct consumption of the GPU readout row (zero conversion overhead).
inline TokenMetrics token_metrics_from_row(const TopKLogprobRowOut& row, int k,
                                           int vocab_size) noexcept {
    return detail::compute_topk_metrics(row.top_logprobs, k, vocab_size);
}

inline double token_confidence_from_row(const TopKLogprobRowOut& row,
                                        int k = kDeepConfMaxTopK) noexcept {
    return token_confidence_from_topk(row.top_logprobs, k);
}

inline double self_certainty_from_row(const TopKLogprobRowOut& row, int k,
                                      int vocab_size) noexcept {
    return self_certainty_from_topk(row.top_logprobs, k, vocab_size);
}

inline double shannon_entropy_from_row(const TopKLogprobRowOut& row, int k,
                                       int vocab_size) noexcept {
    return shannon_entropy_from_topk(row.top_logprobs, k, vocab_size);
}

// ----------------------------------------------------------------------------
// DeepConfSlotTracker configuration + fixed-size snapshot state
// ----------------------------------------------------------------------------
struct DeepConfTrackerConfig {
    uint32_t window = 128;      // sliding window W in [1, 256]
    uint32_t tail_n = 64;       // tail length in [1, 256]
    uint32_t min_tokens = 64;   // warmup gate: warmed_up() requires >= min_tokens
};

// Complete tracker state for GDP-ForkTree / live refork round-trips.
// Fixed layout (~4.2 KiB); copies are allocation-free.
struct DeepConfSlotState {
    uint32_t cap = 0;          // ring capacity == max(window, tail_n)
    uint32_t window = 0;       // sliding window W
    uint32_t tail_n = 0;       // tail length
    uint32_t min_tokens = 0;   // warmup gate
    uint64_t token_count = 0;  // total accepted tokens pushed since reset
    uint64_t sc_count = 0;     // tokens with a valid self-certainty value
    double window_sum = 0.0;
    double tail_sum = 0.0;
    double all_conf_sum = 0.0;
    double sc_sum = 0.0;
    double lowest_group_conf = 0.0;  // valid iff has_lowest
    bool has_lowest = false;
    std::array<double, kDeepConfMaxWindow> ring_conf{};
    std::array<double, kDeepConfMaxWindow> ring_sc{};  // NaN marks invalid SC
};

// ----------------------------------------------------------------------------
// DeepConfSlotTracker: zero-allocation sliding-window confidence tracker
// ----------------------------------------------------------------------------
class DeepConfSlotTracker {
public:
    DeepConfSlotTracker() noexcept { reconfigure(DeepConfTrackerConfig{}); }

    explicit DeepConfSlotTracker(const DeepConfTrackerConfig& cfg) noexcept {
        reconfigure(cfg);
    }

    static DeepConfTrackerConfig sanitize_config(DeepConfTrackerConfig cfg) noexcept {
        if (cfg.window < 1) {
            cfg.window = 1;
        }
        if (cfg.window > static_cast<uint32_t>(kDeepConfMaxWindow)) {
            cfg.window = static_cast<uint32_t>(kDeepConfMaxWindow);
        }
        if (cfg.tail_n < 1) {
            cfg.tail_n = 1;
        }
        if (cfg.tail_n > static_cast<uint32_t>(kDeepConfMaxWindow)) {
            cfg.tail_n = static_cast<uint32_t>(kDeepConfMaxWindow);
        }
        return cfg;
    }

    void reconfigure(const DeepConfTrackerConfig& cfg) noexcept {
        cfg_ = sanitize_config(cfg);
        cap_ = std::max(cfg_.window, cfg_.tail_n);
        reset();
    }

    const DeepConfTrackerConfig& config() const noexcept { return cfg_; }
    uint32_t ring_capacity() const noexcept { return cap_; }

    void reset() noexcept {
        token_count_ = 0;
        sc_count_ = 0;
        window_sum_ = 0.0;
        tail_sum_ = 0.0;
        all_conf_sum_ = 0.0;
        sc_sum_ = 0.0;
        lowest_group_conf_ = 0.0;
        has_lowest_ = false;
        ring_conf_.fill(0.0);
        ring_sc_.fill(detail::kNaN);
    }

    // Primitive push (allocation-free hot path). token_conf must be finite;
    // self_certainty may be NaN when the vocabulary size is unknown.
    bool push_metrics(double token_conf, double self_certainty) noexcept {
        if (!std::isfinite(token_conf)) {
            return false;
        }
        const uint32_t p = static_cast<uint32_t>(token_count_ % cap_);
        const bool was_full = (token_count_ >= cap_);
        const double evicted_conf = was_full ? ring_conf_[p] : 0.0;

        ring_conf_[p] = token_conf;
        const bool sc_valid = std::isfinite(self_certainty);
        ring_sc_[p] = sc_valid ? self_certainty : detail::kNaN;

        ++token_count_;
        // Full-trace sums (mean_conf / mean_self_certainty) are never evicted.
        all_conf_sum_ += token_conf;
        if (sc_valid) {
            sc_sum_ += self_certainty;
            ++sc_count_;
        }

        // Sliding-window running sum (removes the token leaving the window).
        window_sum_ += token_conf;
        if (token_count_ > cfg_.window) {
            const size_t rem_idx =
                static_cast<size_t>((token_count_ - 1u - cfg_.window) % cap_);
            const double removed =
                (was_full && static_cast<uint32_t>(rem_idx) == p)
                    ? evicted_conf
                    : ring_conf_[rem_idx];
            window_sum_ -= removed;
        }

        // Tail running sum (removes the token leaving the tail).
        tail_sum_ += token_conf;
        if (token_count_ > cfg_.tail_n) {
            const size_t rem_idx =
                static_cast<size_t>((token_count_ - 1u - cfg_.tail_n) % cap_);
            const double removed =
                (was_full && static_cast<uint32_t>(rem_idx) == p)
                    ? evicted_conf
                    : ring_conf_[rem_idx];
            tail_sum_ -= removed;
        }

        // Lowest group confidence over full windows only (DeepConf Eq. 6).
        if (token_count_ >= cfg_.window) {
            const double g = window_sum_ / static_cast<double>(cfg_.window);
            if (!has_lowest_ || g < lowest_group_conf_) {
                lowest_group_conf_ = g;
                has_lowest_ = true;
            }
        }
        return true;
    }

    // Push directly from Top-K logprobs + vocab size V.
    bool push_token(const float* top_lp, int k, int vocab_size) noexcept {
        const TokenMetrics m = token_metrics_from_topk(top_lp, k, vocab_size);
        if (!m.valid) {
            return false;
        }
        return push_metrics(m.token_confidence, m.self_certainty);
    }

    // Push directly from the GPU 176 B readout row (zero conversion).
    bool push_token(const TopKLogprobRowOut& row, int k, int vocab_size) noexcept {
        const TokenMetrics m = token_metrics_from_row(row, k, vocab_size);
        if (!m.valid) {
            return false;
        }
        return push_metrics(m.token_confidence, m.self_certainty);
    }

    // ---- Observers -------------------------------------------------------
    uint64_t token_count() const noexcept { return token_count_; }
    uint64_t sc_token_count() const noexcept { return sc_count_; }
    bool has_tokens() const noexcept { return token_count_ > 0; }
    bool has_full_window() const noexcept { return token_count_ >= cfg_.window; }
    bool warmed_up() const noexcept { return token_count_ >= cfg_.min_tokens; }
    bool has_lowest_group_conf() const noexcept { return has_lowest_; }

    // Sliding-window mean token confidence G_t (over available tokens until W
    // tokens have been observed); NaN with zero tokens.
    double group_conf() const noexcept {
        if (token_count_ == 0) {
            return detail::kNaN;
        }
        const uint64_t n = std::min<uint64_t>(token_count_, cfg_.window);
        return window_sum_ / static_cast<double>(n);
    }

    // Running minimum of group_conf over full windows; NaN before a full window.
    double lowest_group_conf() const noexcept {
        return has_lowest_ ? lowest_group_conf_ : detail::kNaN;
    }

    // Lowest group confidence when available, else the warmup group mean.
    double effective_lowest_group_conf() const noexcept {
        return has_lowest_ ? lowest_group_conf_ : group_conf();
    }

    // Mean token confidence over the last min(token_count, tail_n) tokens.
    double tail_conf() const noexcept {
        if (token_count_ == 0) {
            return detail::kNaN;
        }
        const uint64_t n = std::min<uint64_t>(token_count_, cfg_.tail_n);
        return tail_sum_ / static_cast<double>(n);
    }

    // Mean token confidence over the entire trace.
    double mean_conf() const noexcept {
        if (token_count_ == 0) {
            return detail::kNaN;
        }
        return all_conf_sum_ / static_cast<double>(token_count_);
    }

    // Mean Self-Certainty over all tokens with a valid SC value.
    double mean_self_certainty() const noexcept {
        if (sc_count_ == 0) {
            return detail::kNaN;
        }
        return sc_sum_ / static_cast<double>(sc_count_);
    }

    // Mean Self-Certainty over the last min(token_count, tail_n) tokens.
    double tail_self_certainty() const noexcept {
        if (token_count_ == 0 || sc_count_ == 0) {
            return detail::kNaN;
        }
        const uint64_t n = std::min<uint64_t>(token_count_, cfg_.tail_n);
        const uint64_t last = token_count_ - 1u;
        double sum = 0.0;
        uint64_t count = 0;
        for (uint64_t j = 0; j < n; ++j) {
            const size_t idx = static_cast<size_t>((last - j) % cap_);
            const double v = ring_sc_[idx];
            if (std::isfinite(v)) {
                sum += v;
                ++count;
            }
        }
        if (count == 0) {
            return detail::kNaN;
        }
        return sum / static_cast<double>(count);
    }

    // ---- Snapshot / restore (GDP-ForkTree, live refork) ------------------
    DeepConfSlotState snapshot_state() const noexcept {
        DeepConfSlotState s{};
        s.cap = cap_;
        s.window = cfg_.window;
        s.tail_n = cfg_.tail_n;
        s.min_tokens = cfg_.min_tokens;
        s.token_count = token_count_;
        s.sc_count = sc_count_;
        s.window_sum = window_sum_;
        s.tail_sum = tail_sum_;
        s.all_conf_sum = all_conf_sum_;
        s.sc_sum = sc_sum_;
        s.lowest_group_conf = lowest_group_conf_;
        s.has_lowest = has_lowest_;
        s.ring_conf = ring_conf_;
        s.ring_sc = ring_sc_;
        return s;
    }

    // Restores exact tracker behavior from a snapshot. Returns false (without
    // mutating state) when the snapshot is structurally inconsistent.
    bool restore_state(const DeepConfSlotState& s) noexcept {
        const uint32_t max_cap = static_cast<uint32_t>(kDeepConfMaxWindow);
        if (s.window < 1 || s.window > max_cap) {
            return false;
        }
        if (s.tail_n < 1 || s.tail_n > max_cap) {
            return false;
        }
        const uint32_t cap = std::max(s.window, s.tail_n);
        if (s.cap != cap) {
            return false;
        }
        if (s.sc_count > s.token_count) {
            return false;
        }
        cfg_.window = s.window;
        cfg_.tail_n = s.tail_n;
        cfg_.min_tokens = s.min_tokens;
        cap_ = cap;
        token_count_ = s.token_count;
        sc_count_ = s.sc_count;
        window_sum_ = s.window_sum;
        tail_sum_ = s.tail_sum;
        all_conf_sum_ = s.all_conf_sum;
        sc_sum_ = s.sc_sum;
        lowest_group_conf_ = s.lowest_group_conf;
        has_lowest_ = s.has_lowest;
        ring_conf_ = s.ring_conf;
        ring_sc_ = s.ring_sc;
        return true;
    }

private:
    DeepConfTrackerConfig cfg_{};
    uint32_t cap_ = 128;
    uint64_t token_count_ = 0;
    uint64_t sc_count_ = 0;
    double window_sum_ = 0.0;
    double tail_sum_ = 0.0;
    double all_conf_sum_ = 0.0;
    double sc_sum_ = 0.0;
    double lowest_group_conf_ = 0.0;
    bool has_lowest_ = false;
    std::array<double, kDeepConfMaxWindow> ring_conf_{};
    std::array<double, kDeepConfMaxWindow> ring_sc_{};
};

// ----------------------------------------------------------------------------
// Coordinator enums + offline scoring helpers
// ----------------------------------------------------------------------------
enum class DeepConfVariant : uint8_t {
    Low = 0,   // eta = 10% retained -> 90th percentile threshold (aggressive)
    High = 1,  // eta = 90% retained -> 10th percentile threshold (conservative)
};

inline constexpr double variant_keep_ratio(DeepConfVariant variant) noexcept {
    return (variant == DeepConfVariant::Low) ? kDeepConfLowKeepRatio
                                             : kDeepConfHighKeepRatio;
}

// DeepConf Eq. threshold percentile: s = Percentile_{100-eta}(warmup L).
inline constexpr double variant_threshold_percentile(DeepConfVariant variant) noexcept {
    return 100.0 * (1.0 - variant_keep_ratio(variant));
}

enum class DeepConfScoreMode : uint8_t {
    LowestGroupConf = 0,  // DeepConf lowest group confidence (fallback group mean)
    TailConf = 1,         // DeepConf tail confidence
    SelfCertainty = 2,    // mean Self-Certainty KL(U || p_t)
    MeanConf = 3,         // mean token confidence over the full trace
    Composite = 4,        // identity min-max fusion of lowest + tail + self-certainty
};

// Linear-interpolation percentile over the finite entries of values (numpy
// default method), capped to the first kDeepConfMaxWarmupTraces finite values.
// Returns NaN when no finite value is present.
inline double percentile_linear(std::span<const double> values, double percentile) noexcept {
    if (!std::isfinite(percentile)) {
        return detail::kNaN;
    }
    std::array<double, kDeepConfMaxWarmupTraces> buf{};
    size_t n = 0;
    for (double v : values) {
        if (!std::isfinite(v)) {
            continue;
        }
        if (n >= kDeepConfMaxWarmupTraces) {
            break;
        }
        buf[n++] = v;
    }
    if (n == 0) {
        return detail::kNaN;
    }
    std::sort(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n));
    if (n == 1) {
        return buf[0];
    }
    double p = percentile;
    if (p < 0.0) {
        p = 0.0;
    }
    if (p > 100.0) {
        p = 100.0;
    }
    const double rank = (p / 100.0) * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    if (lo >= n - 1) {
        return buf[n - 1];
    }
    const double frac = rank - static_cast<double>(lo);
    return buf[lo] + frac * (buf[lo + 1] - buf[lo]);
}

// Single-trace raw confidence metric (NaN when unavailable). Composite is a
// cross-candidate normalization and therefore returns NaN here; use
// DeepConfBatchCoordinator::select_best_of_n / weighted_vote for Composite.
inline double trace_metric(const DeepConfSlotTracker& tr,
                           DeepConfScoreMode mode) noexcept {
    if (tr.token_count() == 0) {
        return detail::kNaN;
    }
    switch (mode) {
        case DeepConfScoreMode::LowestGroupConf:
            return tr.effective_lowest_group_conf();
        case DeepConfScoreMode::TailConf:
            return tr.tail_conf();
        case DeepConfScoreMode::SelfCertainty:
            return tr.mean_self_certainty();
        case DeepConfScoreMode::MeanConf:
            return tr.mean_conf();
        case DeepConfScoreMode::Composite:
        default:
            return detail::kNaN;
    }
}

struct DeepConfVoteResult {
    int32_t answer = -1;          // winning answer id
    double weight = 0.0;          // summed weight of the winning answer
    double total_weight = 0.0;    // summed weight of all valid voters
    double consensus = 0.0;       // weight / total_weight
    int best_slot = -1;           // highest-weight voter for the winner
    int voters = 0;               // kept candidates that voted (answer >= 0)
    int winning_voters = 0;       // kept candidates voting for the winner
    bool valid = false;
};

struct DeepConfCoordinatorConfig {
    DeepConfTrackerConfig tracker{};
    DeepConfVariant variant = DeepConfVariant::Low;
    // Finite value overrides warmup calibration and is used as tau directly.
    double explicit_tau = std::numeric_limits<double>::quiet_NaN();
    // Offline vote weight = exp(vote_gamma * z), z in [0, 1].
    double vote_gamma = kDeepConfDefaultVoteGamma;
    // Offline confidence filtering: retain top fraction (1.0 keeps all).
    double vote_keep_ratio = 1.0;
    // Composite fusion weights for lowest_group_conf / tail_conf / self_certainty.
    double composite_lowest_weight = 0.45;
    double composite_tail_weight = 0.35;
    double composite_sc_weight = 0.20;
};

namespace detail {

struct TraceMetrics {
    double lowest_group_conf = kNaN;
    double tail_conf = kNaN;
    double self_certainty = kNaN;
    double mean_conf = kNaN;
    bool has_tokens = false;
};

inline TraceMetrics collect_trace_metrics(const DeepConfSlotTracker& tr) noexcept {
    TraceMetrics m{};
    if (tr.token_count() == 0) {
        return m;
    }
    m.has_tokens = true;
    m.lowest_group_conf = tr.effective_lowest_group_conf();
    m.tail_conf = tr.tail_conf();
    m.self_certainty = tr.mean_self_certainty();
    m.mean_conf = tr.mean_conf();
    return m;
}

}  // namespace detail

// ----------------------------------------------------------------------------
// DeepConfBatchCoordinator<MAX_SLOTS>: online pruning + refork + voting
// ----------------------------------------------------------------------------
template <size_t MAX_SLOTS = 8>
class DeepConfBatchCoordinator {
public:
    static_assert(MAX_SLOTS >= 1 && MAX_SLOTS <= 32,
                  "MAX_SLOTS must fit a uint32_t active_mask (1..32)");
    static constexpr size_t kMaxVoteCandidates = 64;

    explicit DeepConfBatchCoordinator(
        const DeepConfCoordinatorConfig& cfg = DeepConfCoordinatorConfig{}) noexcept
        : cfg_(sanitize_config(cfg)) {
        for (auto& tr : trackers_) {
            tr.reconfigure(cfg_.tracker);
        }
        clear_threshold();
        calibrated_variant_ = cfg_.variant;
        if (std::isfinite(cfg_.explicit_tau)) {
            threshold_ = cfg_.explicit_tau;
            threshold_valid_ = true;
            threshold_explicit_ = true;
        }
    }

    static constexpr size_t max_slots() noexcept { return MAX_SLOTS; }

    static constexpr uint32_t all_slots_mask() noexcept {
        if constexpr (MAX_SLOTS >= 32) {
            return 0xFFFFFFFFu;
        } else {
            return (uint32_t{1} << MAX_SLOTS) - 1u;
        }
    }

    static constexpr bool valid_slot(int slot) noexcept {
        return slot >= 0 && static_cast<size_t>(slot) < MAX_SLOTS;
    }

    // ---- Configuration / lifecycle --------------------------------------
    const DeepConfCoordinatorConfig& config() const noexcept { return cfg_; }

    void configure(const DeepConfCoordinatorConfig& cfg) noexcept {
        cfg_ = sanitize_config(cfg);
        for (auto& tr : trackers_) {
            tr.reconfigure(cfg_.tracker);
        }
        clear_threshold();
        calibrated_variant_ = cfg_.variant;
        if (std::isfinite(cfg_.explicit_tau)) {
            threshold_ = cfg_.explicit_tau;
            threshold_valid_ = true;
            threshold_explicit_ = true;
        }
    }

    DeepConfSlotTracker& tracker(int slot) noexcept {
        return trackers_[static_cast<size_t>(slot)];
    }

    const DeepConfSlotTracker& tracker(int slot) const noexcept {
        return trackers_[static_cast<size_t>(slot)];
    }

    DeepConfSlotTracker* tracker_ptr(int slot) noexcept {
        return valid_slot(slot) ? &trackers_[static_cast<size_t>(slot)] : nullptr;
    }

    const DeepConfSlotTracker* tracker_ptr(int slot) const noexcept {
        return valid_slot(slot) ? &trackers_[static_cast<size_t>(slot)] : nullptr;
    }

    void reset_slot(int slot) noexcept {
        if (valid_slot(slot)) {
            trackers_[static_cast<size_t>(slot)].reset();
        }
    }

    void reset_trackers() noexcept {
        for (auto& tr : trackers_) {
            tr.reset();
        }
    }

    // Fresh prompt: clears every tracker and the calibrated threshold.
    void reset_all() noexcept {
        reset_trackers();
        clear_threshold();
        calibrated_variant_ = cfg_.variant;
        if (std::isfinite(cfg_.explicit_tau)) {
            threshold_ = cfg_.explicit_tau;
            threshold_valid_ = true;
            threshold_explicit_ = true;
        }
    }

    // ---- Per-token feeding ----------------------------------------------
    bool push_token(int slot, const float* top_lp, int k, int vocab_size) noexcept {
        return valid_slot(slot) &&
               trackers_[static_cast<size_t>(slot)].push_token(top_lp, k, vocab_size);
    }

    bool push_token_row(int slot, const TopKLogprobRowOut& row, int k,
                        int vocab_size) noexcept {
        return valid_slot(slot) &&
               trackers_[static_cast<size_t>(slot)].push_token(row, k, vocab_size);
    }

    // ---- Online DeepConf-low / -high threshold calibration ---------------
    bool calibrate_from_warmup(std::span<const double> warmup_scores,
                               DeepConfVariant variant) noexcept {
        const double pct = variant_threshold_percentile(variant);
        const double tau = percentile_linear(warmup_scores, pct);
        if (!std::isfinite(tau)) {
            return false;
        }
        threshold_ = tau;
        threshold_valid_ = true;
        threshold_explicit_ = false;
        calibrated_variant_ = variant;
        warmup_samples_ = count_usable(warmup_scores);
        return true;
    }

    bool calibrate_from_warmup(std::span<const double> warmup_scores) noexcept {
        return calibrate_from_warmup(warmup_scores, cfg_.variant);
    }

    // Explicit percentile variant (e.g. 90.0 for DeepConf-low, 10.0 for -high).
    bool calibrate_threshold_percentile(std::span<const double> warmup_scores,
                                        double percentile) noexcept {
        const double tau = percentile_linear(warmup_scores, percentile);
        if (!std::isfinite(tau)) {
            return false;
        }
        threshold_ = tau;
        threshold_valid_ = true;
        threshold_explicit_ = false;
        calibrated_variant_ = cfg_.variant;
        warmup_samples_ = count_usable(warmup_scores);
        return true;
    }

    // Scores each completed warmup trace by its lowest group confidence
    // (falling back to group_conf() for traces shorter than one full window).
    bool calibrate_from_trackers(
        std::span<const DeepConfSlotTracker* const> warmup_trackers,
        DeepConfVariant variant) noexcept {
        std::array<double, kDeepConfMaxWarmupTraces> scores{};
        size_t n = 0;
        for (const DeepConfSlotTracker* tr : warmup_trackers) {
            if (tr == nullptr || n >= kDeepConfMaxWarmupTraces) {
                continue;
            }
            if (tr->token_count() == 0) {
                continue;
            }
            const double score = tr->effective_lowest_group_conf();
            if (std::isfinite(score)) {
                scores[n++] = score;
            }
        }
        return calibrate_from_warmup(std::span<const double>(scores.data(), n), variant);
    }

    bool calibrate_from_trackers(
        std::span<const DeepConfSlotTracker* const> warmup_trackers) noexcept {
        return calibrate_from_trackers(warmup_trackers, cfg_.variant);
    }

    bool set_explicit_threshold(double tau) noexcept {
        if (!std::isfinite(tau)) {
            return false;
        }
        threshold_ = tau;
        threshold_valid_ = true;
        threshold_explicit_ = true;
        warmup_samples_ = 0;
        return true;
    }

    void clear_threshold() noexcept {
        threshold_ = detail::kNaN;
        threshold_valid_ = false;
        threshold_explicit_ = false;
        warmup_samples_ = 0;
    }

    bool has_threshold() const noexcept { return threshold_valid_; }
    bool threshold_is_explicit() const noexcept {
        return threshold_valid_ && threshold_explicit_;
    }
    double threshold() const noexcept { return threshold_; }
    DeepConfVariant calibrated_variant() const noexcept { return calibrated_variant_; }
    size_t warmup_samples() const noexcept { return warmup_samples_; }

    // ---- Mid-generation prune decision -----------------------------------
    // DeepConf online early stop: once a full window exists and the trace has
    // passed warmup, prune when the lowest group confidence falls below tau.
    // Without a calibrated threshold, or during warmup, never prunes.
    bool should_prune(int slot) const noexcept {
        if (!valid_slot(slot) || !threshold_valid_) {
            return false;
        }
        const DeepConfSlotTracker& tr = trackers_[static_cast<size_t>(slot)];
        if (!tr.warmed_up() || !tr.has_full_window()) {
            return false;
        }
        const double lowest = tr.lowest_group_conf();
        if (!std::isfinite(lowest)) {
            return false;
        }
        return lowest < threshold_;
    }

    uint32_t prune_mask(uint32_t active_mask) const noexcept {
        uint32_t out = 0;
        for (int i = 0; i < static_cast<int>(MAX_SLOTS); ++i) {
            const uint32_t bit = uint32_t{1} << i;
            if ((active_mask & bit) != 0 && should_prune(i)) {
                out |= bit;
            }
        }
        return out;
    }

    // ---- Best live donor selection for refork ----------------------------
    // Picks the active slot with the highest current group_conf. Warmed-up
    // slots with a full window are preferred over unwarmed ones. Ties break
    // deterministically toward the lowest slot index. Returns -1 if no active
    // slot has any tokens.
    int select_refork_donor(uint32_t active_mask) const noexcept {
        int best_warm = -1;
        double best_warm_score = -detail::kPosInf;
        int best_any = -1;
        double best_any_score = -detail::kPosInf;
        for (int i = 0; i < static_cast<int>(MAX_SLOTS); ++i) {
            if ((active_mask & (uint32_t{1} << i)) == 0) {
                continue;
            }
            const DeepConfSlotTracker& tr = trackers_[static_cast<size_t>(i)];
            if (tr.token_count() == 0) {
                continue;
            }
            const double score = tr.group_conf();
            if (!std::isfinite(score)) {
                continue;
            }
            if (score > best_any_score) {
                best_any = i;
                best_any_score = score;
            }
            const bool warm = tr.warmed_up() && tr.has_full_window();
            if (warm && score > best_warm_score) {
                best_warm = i;
                best_warm_score = score;
            }
        }
        return (best_warm >= 0) ? best_warm : best_any;
    }

    // ---- Offline Best-of-N / confidence-weighted voting -------------------
    // Best-of-N winner index into candidates[] (or -1 when none eligible).
    int select_best_of_n(
        std::span<const DeepConfSlotTracker* const> candidates,
        DeepConfScoreMode mode = DeepConfScoreMode::Composite) const noexcept {
        std::array<CandidateInput, kMaxVoteCandidates> in{};
        const size_t take = std::min(candidates.size(), kMaxVoteCandidates);
        for (size_t i = 0; i < take; ++i) {
            in[i].tracker = candidates[i];
            in[i].answer = -1;
            in[i].slot = static_cast<int>(i);
        }
        std::array<ScoredCandidate, kMaxVoteCandidates> scored{};
        const size_t n = build_scored(in, take, mode, scored);
        if (n == 0) {
            return -1;
        }
        size_t best = 0;
        for (size_t i = 1; i < n; ++i) {
            if (scored[i].z > scored[best].z) {
                best = i;
            }
        }
        return scored[best].slot;
    }

    // Best-of-N winner slot among active_mask bits (or -1 when none eligible).
    int select_best_slot(uint32_t active_mask = all_slots_mask(),
                         DeepConfScoreMode mode = DeepConfScoreMode::Composite) const noexcept {
        std::array<CandidateInput, kMaxVoteCandidates> in{};
        size_t count = 0;
        for (int i = 0; i < static_cast<int>(MAX_SLOTS) && count < kMaxVoteCandidates; ++i) {
            if ((active_mask & (uint32_t{1} << i)) == 0) {
                continue;
            }
            in[count].tracker = &trackers_[static_cast<size_t>(i)];
            in[count].answer = -1;
            in[count].slot = i;
            ++count;
        }
        std::array<ScoredCandidate, kMaxVoteCandidates> scored{};
        const size_t n = build_scored(in, count, mode, scored);
        if (n == 0) {
            return -1;
        }
        size_t best = 0;
        for (size_t i = 1; i < n; ++i) {
            if (scored[i].z > scored[best].z) {
                best = i;
            }
        }
        return scored[best].slot;
    }

    // Confidence-weighted majority vote over coordinator slots. slot_answers[i]
    // is the final answer extracted from slot i (< 0 = no answer). Returns
    // best_slot = coordinator slot index.
    DeepConfVoteResult weighted_vote(
        std::span<const int32_t> slot_answers,
        uint32_t active_mask = all_slots_mask(),
        DeepConfScoreMode mode = DeepConfScoreMode::Composite) const noexcept {
        std::array<CandidateInput, kMaxVoteCandidates> in{};
        const size_t take = std::min(slot_answers.size(), MAX_SLOTS);
        size_t count = 0;
        for (size_t i = 0; i < take; ++i) {
            if ((active_mask & (uint32_t{1} << i)) == 0) {
                continue;
            }
            if (slot_answers[i] < 0) {
                continue;
            }
            in[count].tracker = &trackers_[i];
            in[count].answer = slot_answers[i];
            in[count].slot = static_cast<int>(i);
            ++count;
        }
        return vote_from_inputs(in, count, mode);
    }

    // Confidence-weighted majority vote over external trackers. best_slot in
    // the result is the candidate index into trackers[]/answers[].
    DeepConfVoteResult weighted_vote(
        std::span<const DeepConfSlotTracker* const> candidates,
        std::span<const int32_t> answers,
        DeepConfScoreMode mode = DeepConfScoreMode::Composite) const noexcept {
        if (candidates.size() != answers.size()) {
            return DeepConfVoteResult{};
        }
        std::array<CandidateInput, kMaxVoteCandidates> in{};
        const size_t take = std::min(candidates.size(), kMaxVoteCandidates);
        size_t count = 0;
        for (size_t i = 0; i < take; ++i) {
            if (candidates[i] == nullptr || answers[i] < 0) {
                continue;
            }
            in[count].tracker = candidates[i];
            in[count].answer = answers[i];
            in[count].slot = static_cast<int>(i);
            ++count;
        }
        return vote_from_inputs(in, count, mode);
    }

private:
    struct CandidateInput {
        const DeepConfSlotTracker* tracker = nullptr;
        int32_t answer = -1;
        int slot = -1;
    };

    struct ScoredCandidate {
        const DeepConfSlotTracker* tracker = nullptr;
        int32_t answer = -1;
        int slot = -1;
        detail::TraceMetrics metrics{};
        double raw = 0.0;
        double z = 0.0;
    };

    static DeepConfCoordinatorConfig sanitize_config(
        DeepConfCoordinatorConfig cfg) noexcept {
        cfg.tracker = DeepConfSlotTracker::sanitize_config(cfg.tracker);
        if (!std::isfinite(cfg.vote_gamma) || cfg.vote_gamma < 0.0) {
            cfg.vote_gamma = kDeepConfDefaultVoteGamma;
        }
        if (cfg.vote_gamma > 30.0) {
            cfg.vote_gamma = 30.0;  // exp(30) stays finite
        }
        if (!std::isfinite(cfg.vote_keep_ratio) || cfg.vote_keep_ratio > 1.0) {
            cfg.vote_keep_ratio = 1.0;
        }
        if (cfg.vote_keep_ratio < 0.0) {
            cfg.vote_keep_ratio = 0.0;
        }
        auto clean_weight = [](double w) noexcept {
            return (std::isfinite(w) && w > 0.0) ? w : 0.0;
        };
        cfg.composite_lowest_weight = clean_weight(cfg.composite_lowest_weight);
        cfg.composite_tail_weight = clean_weight(cfg.composite_tail_weight);
        cfg.composite_sc_weight = clean_weight(cfg.composite_sc_weight);
        if (cfg.composite_lowest_weight + cfg.composite_tail_weight +
                cfg.composite_sc_weight <= 0.0) {
            cfg.composite_lowest_weight = 0.45;
            cfg.composite_tail_weight = 0.35;
            cfg.composite_sc_weight = 0.20;
        }
        return cfg;
    }

    static size_t count_usable(std::span<const double> values) noexcept {
        size_t n = 0;
        for (double v : values) {
            if (std::isfinite(v)) {
                if (n >= kDeepConfMaxWarmupTraces) {
                    break;
                }
                ++n;
            }
        }
        return n;
    }

    // Fill out[] with eligible candidates and compute their normalized score
    // z in [0, 1] (plus `raw`: chosen raw metric, or fused Composite value).
    size_t build_scored(const std::array<CandidateInput, kMaxVoteCandidates>& in,
                        size_t in_count, DeepConfScoreMode mode,
                        std::array<ScoredCandidate, kMaxVoteCandidates>& out) const noexcept {
        size_t n = 0;
        for (size_t idx = 0; idx < in_count && idx < kMaxVoteCandidates; ++idx) {
            const CandidateInput& ci = in[idx];
            if (ci.tracker == nullptr) {
                continue;
            }
            const detail::TraceMetrics tm = detail::collect_trace_metrics(*ci.tracker);
            if (!tm.has_tokens) {
                continue;
            }
            ScoredCandidate sc{};
            sc.tracker = ci.tracker;
            sc.answer = ci.answer;
            sc.slot = ci.slot;
            sc.metrics = tm;
            switch (mode) {
                case DeepConfScoreMode::LowestGroupConf:
                    sc.raw = tm.lowest_group_conf;
                    break;
                case DeepConfScoreMode::TailConf:
                    sc.raw = tm.tail_conf;
                    break;
                case DeepConfScoreMode::SelfCertainty:
                    sc.raw = tm.self_certainty;
                    break;
                case DeepConfScoreMode::MeanConf:
                    sc.raw = tm.mean_conf;
                    break;
                case DeepConfScoreMode::Composite:
                default:
                    sc.raw = 0.0;  // fused below
                    break;
            }
            if (mode != DeepConfScoreMode::Composite) {
                if (!std::isfinite(sc.raw)) {
                    continue;
                }
            } else if (!std::isfinite(tm.lowest_group_conf) &&
                       !std::isfinite(tm.tail_conf) &&
                       !std::isfinite(tm.self_certainty)) {
                continue;
            }
            out[n++] = sc;
        }
        if (n == 0) {
            return 0;
        }

        if (mode == DeepConfScoreMode::Composite) {
            auto minmax = [&](double detail::TraceMetrics::*field,
                              double& mn, double& mx) noexcept {
                mn = detail::kPosInf;
                mx = -detail::kPosInf;
                for (size_t i = 0; i < n; ++i) {
                    const double v = out[i].metrics.*field;
                    if (!std::isfinite(v)) {
                        continue;
                    }
                    if (v < mn) {
                        mn = v;
                    }
                    if (v > mx) {
                        mx = v;
                    }
                }
            };
            double lo_min = 0.0, lo_max = 0.0;
            double ta_min = 0.0, ta_max = 0.0;
            double sc_min = 0.0, sc_max = 0.0;
            minmax(&detail::TraceMetrics::lowest_group_conf, lo_min, lo_max);
            minmax(&detail::TraceMetrics::tail_conf, ta_min, ta_max);
            minmax(&detail::TraceMetrics::self_certainty, sc_min, sc_max);

            const double wl = cfg_.composite_lowest_weight;
            const double wt = cfg_.composite_tail_weight;
            const double ws = cfg_.composite_sc_weight;
            const double wsum = wl + wt + ws;
            const double inv_sum = (wsum > 0.0) ? (1.0 / wsum) : 0.0;

            double comp_min = detail::kPosInf;
            double comp_max = -detail::kPosInf;
            for (size_t i = 0; i < n; ++i) {
                const auto& tm = out[i].metrics;
                const double zl = detail::normalize_unit(tm.lowest_group_conf, lo_min, lo_max);
                const double zt = detail::normalize_unit(tm.tail_conf, ta_min, ta_max);
                const double zs = detail::normalize_unit(tm.self_certainty, sc_min, sc_max);
                const double fused = (wl * zl + wt * zt + ws * zs) * inv_sum;
                out[i].raw = fused;
                if (fused < comp_min) {
                    comp_min = fused;
                }
                if (fused > comp_max) {
                    comp_max = fused;
                }
            }
            for (size_t i = 0; i < n; ++i) {
                out[i].z = detail::normalize_unit(out[i].raw, comp_min, comp_max);
            }
            return n;
        }

        double mn = detail::kPosInf;
        double mx = -detail::kPosInf;
        for (size_t i = 0; i < n; ++i) {
            if (out[i].raw < mn) {
                mn = out[i].raw;
            }
            if (out[i].raw > mx) {
                mx = out[i].raw;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            out[i].z = detail::normalize_unit(out[i].raw, mn, mx);
        }
        return n;
    }

    DeepConfVoteResult vote_from_inputs(
        const std::array<CandidateInput, kMaxVoteCandidates>& in, size_t in_count,
        DeepConfScoreMode mode) const noexcept {
        DeepConfVoteResult res{};
        std::array<ScoredCandidate, kMaxVoteCandidates> scored{};
        const size_t n = build_scored(in, in_count, mode, scored);
        if (n == 0) {
            return res;
        }

        // Candidate order (optionally truncated to the top vote_keep_ratio).
        std::array<size_t, kMaxVoteCandidates> order{};
        for (size_t i = 0; i < n; ++i) {
            order[i] = i;
        }
        size_t keep = n;
        const double ratio = cfg_.vote_keep_ratio;
        if (ratio < 1.0) {
            const double raw_keep = std::ceil(ratio * static_cast<double>(n) - 1e-12);
            if (raw_keep >= 1.0 && raw_keep < static_cast<double>(n)) {
                keep = static_cast<size_t>(raw_keep);
            } else if (raw_keep < 1.0) {
                keep = 1;
            }
        }
        if (keep < n) {
            std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
                      [&scored](size_t a, size_t b) {
                          if (scored[a].z != scored[b].z) {
                              return scored[a].z > scored[b].z;
                          }
                          return a < b;
                      });
        }

        // Aggregate exp(gamma * z) weights per answer id (fixed arrays).
        std::array<int32_t, kMaxVoteCandidates> bucket_answer{};
        std::array<double, kMaxVoteCandidates> bucket_weight{};
        std::array<int, kMaxVoteCandidates> bucket_count{};
        std::array<double, kMaxVoteCandidates> bucket_best_weight{};
        std::array<int, kMaxVoteCandidates> bucket_best_slot{};
        size_t num_buckets = 0;
        double total_weight = 0.0;
        int voters = 0;
        const double gamma = cfg_.vote_gamma;

        for (size_t pos = 0; pos < keep; ++pos) {
            const ScoredCandidate& c = scored[order[pos]];
            if (c.answer < 0) {
                continue;
            }
            const double w = std::exp(gamma * c.z);
            if (!std::isfinite(w) || !(w > 0.0)) {
                continue;
            }
            size_t bi = num_buckets;
            for (size_t j = 0; j < num_buckets; ++j) {
                if (bucket_answer[j] == c.answer) {
                    bi = j;
                    break;
                }
            }
            if (bi == num_buckets) {
                bucket_answer[num_buckets] = c.answer;
                bucket_weight[num_buckets] = 0.0;
                bucket_count[num_buckets] = 0;
                bucket_best_weight[num_buckets] = -1.0;
                bucket_best_slot[num_buckets] = -1;
                ++num_buckets;
            }
            bucket_weight[bi] += w;
            ++bucket_count[bi];
            if (w > bucket_best_weight[bi]) {
                bucket_best_weight[bi] = w;
                bucket_best_slot[bi] = c.slot;
            }
            total_weight += w;
            ++voters;
        }
        if (num_buckets == 0 || !(total_weight > 0.0) || !std::isfinite(total_weight)) {
            return res;
        }

        // Deterministic bucket comparison: weight, then count, then best single
        // voter weight, then smaller answer id.
        auto bucket_better = [&](size_t a, size_t b) noexcept {
            const double wa = bucket_weight[a];
            const double wb = bucket_weight[b];
            const double wscale = std::max(1.0, std::max(std::abs(wa), std::abs(wb)));
            const double weps = 1e-12 * wscale;
            if (wa > wb + weps) {
                return true;
            }
            if (wb > wa + weps) {
                return false;
            }
            if (bucket_count[a] != bucket_count[b]) {
                return bucket_count[a] > bucket_count[b];
            }
            const double ba = bucket_best_weight[a];
            const double bb = bucket_best_weight[b];
            const double bscale = std::max(1.0, std::max(std::abs(ba), std::abs(bb)));
            const double beps = 1e-12 * bscale;
            if (ba > bb + beps) {
                return true;
            }
            if (bb > ba + beps) {
                return false;
            }
            return bucket_answer[a] < bucket_answer[b];
        };
        size_t win = 0;
        for (size_t j = 1; j < num_buckets; ++j) {
            if (bucket_better(j, win)) {
                win = j;
            }
        }

        res.answer = bucket_answer[win];
        res.weight = bucket_weight[win];
        res.total_weight = total_weight;
        res.consensus = res.weight / total_weight;
        res.best_slot = bucket_best_slot[win];
        res.voters = voters;
        res.winning_voters = bucket_count[win];
        res.valid = true;
        return res;
    }

    DeepConfCoordinatorConfig cfg_{};
    std::array<DeepConfSlotTracker, MAX_SLOTS> trackers_{};
    double threshold_ = detail::kNaN;
    bool threshold_valid_ = false;
    bool threshold_explicit_ = false;
    DeepConfVariant calibrated_variant_ = DeepConfVariant::Low;
    size_t warmup_samples_ = 0;
};

}  // namespace hf::nemochonk::deepconf
