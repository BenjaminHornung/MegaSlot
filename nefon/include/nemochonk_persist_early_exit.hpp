#pragma once

// ============================================================================
// PERSIST v3 Early-Exit & Anytime-Valid Stopper Hardening
//
// Header-only C++20 implementation (stdlib only, zero macros, zero globals).
// Based on Deep Research #1 (2024-2026 Hybrid Long-Context & Passive
// Reasoning Early-Exit survey):
//
//   1. ThinkBrakeMonitor (arXiv:2510.00546 + CGRS Wait-Suppression):
//      Tracks per-step logit margin `margin_t = top1_logit - close_think_logit`
//      with EMA smoothing and consecutive low-margin streak gating.
//      Defaults to pure observation / shadow mode (`enabled = false`,
//      `shadow_only = true`). Includes deterministic `snapshot()` / `restore()`
//      for speculative rollback and checkpointing.
//
//   2. MtpAcceptAnomalyMonitor:
//      Sliding-window anomaly classifier over `(accepted, proposed, entropy)`
//      that emits strictly {Normal, LoopSuspected, HighDifficulty}.
//      Raw untrained MTP draft acceptance rate MUST NOT be used alone as a
//      "converged" early-exit signal (it drifts down over long valid traces
//      and spikes to ~1.0 during degenerate repetition loops).
//
//   3. BetaMixtureEValueStopper (arXiv:2612.04034):
//      Exact reward-free anytime-valid sequential majority-lead test using
//      the symmetric Beta-mixture e-value:
//          E_m = 2^m * B(a + n_1, a + n_2) / B(a, a)
//      Computed strictly in log-space via `std::lgamma` so it is overflow-safe
//      for m = 100,000+. Under H_0: p = 0.5, E_m is an exact nonnegative
//      martingale with E[E_m] = 1, guaranteeing P_H0(exists m: E_m >= 1/eps)
//      <= eps at any stopping time by Ville's inequality.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace nefon::nemochonk::persist {

// ============================================================================
// 1. ThinkBrakeMonitor (arXiv:2510.00546) + CGRS High-Certainty Guard
// ============================================================================

struct ThinkBrakeConfig {
    bool enabled = false;
    bool shadow_only = true;
    double margin_threshold = 0.50;
    double ema_alpha = 0.25;
    uint32_t min_think_tokens = 32;
    uint32_t min_streak = 4;
    double cgrs_prob_threshold = 0.90;
    double cgrs_margin_threshold = 0.50;
};

struct ThinkBrakeSnapshot {
    uint64_t total_steps = 0;
    uint32_t low_margin_streak = 0;
    double last_margin = 0.0;
    double ema_margin = 0.0;
    bool has_observation = false;
    bool triggered_ever = false;
};

struct ThinkBrakeDecision {
    double margin = 0.0;
    double ema_margin = 0.0;
    uint64_t step = 0;
    uint32_t low_margin_streak = 0;
    bool would_trigger = false;
    bool should_exit = false;
    bool shadow_only = true;
};

class ThinkBrakeMonitor {
public:
    explicit ThinkBrakeMonitor(const ThinkBrakeConfig& cfg = {}) noexcept
        : cfg_(sanitize_config(cfg)) {}

    void reset() noexcept {
        state_ = ThinkBrakeSnapshot{};
    }

    ThinkBrakeSnapshot snapshot() const noexcept {
        return state_;
    }

    void restore(const ThinkBrakeSnapshot& snap) noexcept {
        state_ = snap;
    }

    const ThinkBrakeConfig& config() const noexcept {
        return cfg_;
    }

    ThinkBrakeDecision observe(double top1_logit, double close_think_logit) noexcept {
        ThinkBrakeDecision out{};
        out.shadow_only = cfg_.shadow_only || !cfg_.enabled;

        if (!std::isfinite(top1_logit) || !std::isfinite(close_think_logit)) {
            state_.low_margin_streak = 0;
            out.margin = state_.last_margin;
            out.ema_margin = state_.ema_margin;
            out.step = state_.total_steps;
            out.low_margin_streak = 0;
            return out;
        }

        const double margin = top1_logit - close_think_logit;
        if (!std::isfinite(margin)) {
            state_.low_margin_streak = 0;
            out.margin = state_.last_margin;
            out.ema_margin = state_.ema_margin;
            out.step = state_.total_steps;
            out.low_margin_streak = 0;
            return out;
        }

        ++state_.total_steps;
        state_.last_margin = margin;

        if (!state_.has_observation) {
            state_.ema_margin = margin;
            state_.has_observation = true;
        } else {
            state_.ema_margin =
                cfg_.ema_alpha * margin + (1.0 - cfg_.ema_alpha) * state_.ema_margin;
        }

        if (margin <= cfg_.margin_threshold) {
            if (state_.low_margin_streak < std::numeric_limits<uint32_t>::max()) {
                ++state_.low_margin_streak;
            }
        } else {
            state_.low_margin_streak = 0;
        }

        const bool would_trigger =
            (state_.total_steps >= static_cast<uint64_t>(cfg_.min_think_tokens)) &&
            (state_.low_margin_streak >= cfg_.min_streak);

        if (would_trigger) {
            state_.triggered_ever = true;
        }

        out.margin = margin;
        out.ema_margin = state_.ema_margin;
        out.step = state_.total_steps;
        out.low_margin_streak = state_.low_margin_streak;
        out.would_trigger = would_trigger;
        out.should_exit = (cfg_.enabled && !cfg_.shadow_only && would_trigger);
        return out;
    }

    // CGRS guard: suppress reflective hesitation tokens ("Wait", "Actually",
    // "Hold on", "Moment", "Warte") ONLY when top-1 probability exceeds high
    // certainty AND the </think> margin is already small.
    bool should_suppress_wait_token(double top1_prob,
                                    double margin_t,
                                    bool candidate_is_wait_token) const noexcept {
        if (!candidate_is_wait_token) {
            return false;
        }
        if (!std::isfinite(top1_prob) || !std::isfinite(margin_t)) {
            return false;
        }
        return (top1_prob >= cfg_.cgrs_prob_threshold) &&
               (margin_t <= cfg_.cgrs_margin_threshold);
    }

private:
    static ThinkBrakeConfig sanitize_config(ThinkBrakeConfig cfg) noexcept {
        if (!std::isfinite(cfg.ema_alpha) || cfg.ema_alpha <= 0.0 || cfg.ema_alpha > 1.0) {
            cfg.ema_alpha = 0.25;
        }
        if (!std::isfinite(cfg.margin_threshold)) {
            cfg.margin_threshold = 0.50;
        }
        if (!std::isfinite(cfg.cgrs_prob_threshold) ||
            cfg.cgrs_prob_threshold < 0.0 ||
            cfg.cgrs_prob_threshold > 1.0) {
            cfg.cgrs_prob_threshold = 0.90;
        }
        if (!std::isfinite(cfg.cgrs_margin_threshold)) {
            cfg.cgrs_margin_threshold = cfg.margin_threshold;
        }
        return cfg;
    }

    ThinkBrakeConfig cfg_{};
    ThinkBrakeSnapshot state_{};
};

// ============================================================================
// 2. MtpAcceptAnomalyMonitor (Loop-Breaking & Difficulty-Escalation Only)
// ============================================================================

enum class MtpAnomalyState : uint8_t {
    Normal = 0,
    LoopSuspected = 1,
    HighDifficulty = 2,
};

struct MtpAnomalyConfig {
    size_t window_size = 16;
    uint32_t min_observations = 4;
    double loop_accept_threshold = 0.90;
    double loop_entropy_threshold = 0.25;
    double difficulty_accept_threshold = 0.25;
};

struct MtpAnomalySample {
    uint32_t accepted = 0;
    uint32_t proposed = 0;
    double entropy = 0.0;
};

struct MtpAnomalyReport {
    MtpAnomalyState state = MtpAnomalyState::Normal;
    size_t window_count = 0;
    uint64_t total_accepted = 0;
    uint64_t total_proposed = 0;
    double mean_accept_rate = 0.0;
    double mean_entropy = 0.0;
};

struct MtpAnomalySnapshot {
    std::vector<MtpAnomalySample> ring;
    size_t head = 0;
    size_t count = 0;
};

class MtpAcceptAnomalyMonitor {
public:
    explicit MtpAcceptAnomalyMonitor(const MtpAnomalyConfig& cfg = {})
        : cfg_(sanitize_config(cfg)), ring_(cfg_.window_size) {}

    void reset() noexcept {
        std::fill(ring_.begin(), ring_.end(), MtpAnomalySample{});
        head_ = 0;
        count_ = 0;
    }

    MtpAnomalySnapshot snapshot() const {
        return MtpAnomalySnapshot{ring_, head_, count_};
    }

    void restore(const MtpAnomalySnapshot& snap) {
        if (snap.ring.size() == cfg_.window_size && snap.head < cfg_.window_size &&
            snap.count <= cfg_.window_size) {
            ring_ = snap.ring;
            head_ = snap.head;
            count_ = snap.count;
        }
    }

    const MtpAnomalyConfig& config() const noexcept {
        return cfg_;
    }

    MtpAnomalyReport observe(uint32_t accepted_draft_tokens,
                             uint32_t proposed_draft_tokens,
                             double token_entropy) noexcept {
        if (proposed_draft_tokens == 0 || !std::isfinite(token_entropy)) {
            return evaluate();
        }

        const uint32_t clamped_accepted =
            std::min(accepted_draft_tokens, proposed_draft_tokens);
        const double clamped_entropy = std::max(0.0, token_entropy);

        ring_[head_] = MtpAnomalySample{
            clamped_accepted,
            proposed_draft_tokens,
            clamped_entropy,
        };
        head_ = (head_ + 1) % cfg_.window_size;
        if (count_ < cfg_.window_size) {
            ++count_;
        }

        return evaluate();
    }

    MtpAnomalyReport evaluate() const noexcept {
        MtpAnomalyReport report{};
        report.window_count = count_;

        if (count_ == 0) {
            return report;
        }

        uint64_t sum_accepted = 0;
        uint64_t sum_proposed = 0;
        double sum_entropy = 0.0;

        for (size_t i = 0; i < count_; ++i) {
            const size_t idx =
                (head_ + cfg_.window_size - count_ + i) % cfg_.window_size;
            sum_accepted += ring_[idx].accepted;
            sum_proposed += ring_[idx].proposed;
            sum_entropy += ring_[idx].entropy;
        }

        report.total_accepted = sum_accepted;
        report.total_proposed = sum_proposed;
        report.mean_accept_rate = (sum_proposed > 0)
            ? static_cast<double>(sum_accepted) / static_cast<double>(sum_proposed)
            : 0.0;
        report.mean_entropy = sum_entropy / static_cast<double>(count_);

        if (count_ < static_cast<size_t>(cfg_.min_observations) || sum_proposed == 0) {
            report.state = MtpAnomalyState::Normal;
            return report;
        }

        // Explicitly ONLY classifies LoopSuspected or HighDifficulty.
        // Never emits a "converged / early-exit" signal.
        if (report.mean_accept_rate >= cfg_.loop_accept_threshold &&
            report.mean_entropy <= cfg_.loop_entropy_threshold) {
            report.state = MtpAnomalyState::LoopSuspected;
        } else if (report.mean_accept_rate <= cfg_.difficulty_accept_threshold) {
            report.state = MtpAnomalyState::HighDifficulty;
        } else {
            report.state = MtpAnomalyState::Normal;
        }

        return report;
    }

private:
    static MtpAnomalyConfig sanitize_config(MtpAnomalyConfig cfg) noexcept {
        if (cfg.window_size == 0) {
            cfg.window_size = 1;
        }
        if (!std::isfinite(cfg.loop_accept_threshold)) {
            cfg.loop_accept_threshold = 0.90;
        }
        if (!std::isfinite(cfg.loop_entropy_threshold)) {
            cfg.loop_entropy_threshold = 0.25;
        }
        if (!std::isfinite(cfg.difficulty_accept_threshold)) {
            cfg.difficulty_accept_threshold = 0.25;
        }
        return cfg;
    }

    MtpAnomalyConfig cfg_{};
    std::vector<MtpAnomalySample> ring_;
    size_t head_ = 0;
    size_t count_ = 0;
};

// ============================================================================
// 3. BetaMixtureEValueStopper (arXiv:2612.04034)
//    Anytime-Valid Majority-Lead Sequential Test (Ville's Inequality)
// ============================================================================

struct MultiCandidateStopResult {
    bool can_stop = false;
    size_t leader_index = 0;
    size_t runner_up_index = 0;
    uint32_t n_lead = 0;
    uint32_t n_runner_up = 0;
    uint64_t pairwise_total = 0;
    uint64_t total_votes = 0;
    double log_e_value = 0.0;
    double e_value = 1.0;
};

class BetaMixtureEValueStopper {
public:
    static constexpr double kLn2 = 0.693147180559945309417232121458176568;
    static constexpr double kDefaultAlpha = 0.5;   // Jeffreys symmetric prior
    static constexpr double kMaxSafeExpArg = 709.0;

    explicit BetaMixtureEValueStopper(double alpha_prior = kDefaultAlpha) noexcept
        : alpha_prior_(sanitize_alpha(alpha_prior)) {}

    double alpha_prior() const noexcept {
        return alpha_prior_;
    }

    // Exact log-space Beta-mixture e-value for symmetric Beta(a, a) prior:
    //   log E_m = m * ln(2)
    //           + lgamma(a + n_lead) + lgamma(a + n_runner_up) - lgamma(2a + m)
    //           - (2 * lgamma(a) - lgamma(2a))
    static double log_e_value(uint64_t n_lead,
                              uint64_t n_runner_up,
                              double alpha_prior = kDefaultAlpha) noexcept {
        const double a = sanitize_alpha(alpha_prior);
        if (n_lead == 0 && n_runner_up == 0) {
            return 0.0;
        }
        const double m = static_cast<double>(n_lead) + static_cast<double>(n_runner_up);
        const double d1 = static_cast<double>(n_lead);
        const double d2 = static_cast<double>(n_runner_up);
        const double two_a = 2.0 * a;

        const double log_num =
            m * kLn2 + std::lgamma(a + d1) + std::lgamma(a + d2) - std::lgamma(two_a + m);
        const double log_den = 2.0 * std::lgamma(a) - std::lgamma(two_a);
        return log_num - log_den;
    }

    // Overflow-safe e-value; returns +inf when log_e_value exceeds IEEE-754 exp range.
    static double e_value(uint64_t n_lead,
                          uint64_t n_runner_up,
                          double alpha_prior = kDefaultAlpha) noexcept {
        const double log_e = log_e_value(n_lead, n_runner_up, alpha_prior);
        if (log_e > kMaxSafeExpArg) {
            return std::numeric_limits<double>::infinity();
        }
        return std::exp(log_e);
    }

    // Anytime-valid stop predicate (comparison strictly in log-space).
    static bool can_stop(uint64_t n_lead,
                         uint64_t n_runner_up,
                         double eps,
                         uint64_t min_votes = 1,
                         double alpha_prior = kDefaultAlpha) noexcept {
        if (!std::isfinite(eps) || eps <= 0.0 || eps >= 1.0) {
            return false;
        }
        if (n_lead <= n_runner_up) {
            return false;
        }
        const uint64_t m = n_lead + n_runner_up;
        if (m < min_votes) {
            return false;
        }
        const double threshold = -std::log(eps);
        return log_e_value(n_lead, n_runner_up, alpha_prior) >= threshold;
    }

    // Returns the smallest positive integer lead S_m = n_1 - n_2 (same parity
    // as m) such that E_m >= 1/eps. Returns 0 if no split achieves threshold.
    static uint64_t min_lead_for_total(uint64_t m,
                                       double eps,
                                       double alpha_prior = kDefaultAlpha) noexcept {
        if (m == 0 || !std::isfinite(eps) || eps <= 0.0 || eps >= 1.0) {
            return 0;
        }
        const double a = sanitize_alpha(alpha_prior);
        const double threshold = -std::log(eps);

        // Quick check at the extreme n_1 = m, n_2 = 0.
        if (log_e_value(m, 0, a) < threshold) {
            return 0;
        }

        // Smallest strictly-majority count is floor(m / 2) + 1.
        uint64_t lo = (m / 2) + 1;
        uint64_t hi = m;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            const uint64_t opp = m - mid;
            if (log_e_value(mid, opp, a) >= threshold) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const uint64_t n_lead = lo;
        const uint64_t n_opp = m - lo;
        return n_lead - n_opp;
    }

    // Evaluates top-1 vs top-2 candidate counts from a histogram of votes.
    static MultiCandidateStopResult evaluate_counts(const std::vector<uint32_t>& counts,
                                                    double eps,
                                                    uint32_t min_votes = 1,
                                                    double alpha_prior = kDefaultAlpha) noexcept {
        MultiCandidateStopResult res{};
        if (counts.empty()) {
            return res;
        }

        size_t best_idx = 0;
        uint32_t best_val = counts[0];
        size_t second_idx = 0;
        uint32_t second_val = 0;
        bool has_second = false;
        uint64_t total = counts[0];

        for (size_t i = 1; i < counts.size(); ++i) {
            total += counts[i];
            if (counts[i] > best_val) {
                second_idx = best_idx;
                second_val = best_val;
                has_second = true;
                best_idx = i;
                best_val = counts[i];
            } else if (!has_second || counts[i] > second_val) {
                second_idx = i;
                second_val = counts[i];
                has_second = true;
            }
        }

        res.leader_index = best_idx;
        res.runner_up_index = has_second ? second_idx : best_idx;
        res.n_lead = best_val;
        res.n_runner_up = has_second ? second_val : 0;
        res.pairwise_total = static_cast<uint64_t>(res.n_lead) +
                             static_cast<uint64_t>(res.n_runner_up);
        res.total_votes = total;
        res.log_e_value = log_e_value(res.n_lead, res.n_runner_up, alpha_prior);
        res.e_value = (res.log_e_value > kMaxSafeExpArg)
            ? std::numeric_limits<double>::infinity()
            : std::exp(res.log_e_value);
        res.can_stop = can_stop(res.n_lead, res.n_runner_up, eps, min_votes, alpha_prior);
        return res;
    }

    // Convenience instance wrappers bound to `alpha_prior_`.
    double log_e(uint64_t n_lead, uint64_t n_runner_up) const noexcept {
        return log_e_value(n_lead, n_runner_up, alpha_prior_);
    }

    double e(uint64_t n_lead, uint64_t n_runner_up) const noexcept {
        return e_value(n_lead, n_runner_up, alpha_prior_);
    }

    bool should_stop(uint64_t n_lead,
                     uint64_t n_runner_up,
                     double eps,
                     uint64_t min_votes = 1) const noexcept {
        return can_stop(n_lead, n_runner_up, eps, min_votes, alpha_prior_);
    }

private:
    static double sanitize_alpha(double alpha_prior) noexcept {
        if (!std::isfinite(alpha_prior) || alpha_prior <= 0.0) {
            return kDefaultAlpha;
        }
        return alpha_prior;
    }

    double alpha_prior_ = kDefaultAlpha;
};

}  // namespace nefon::nemochonk::persist
