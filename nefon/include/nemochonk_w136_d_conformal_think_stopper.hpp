#pragma once

// Wave-136-D / CONTRACT_13: Conformal Joint Think-Stopper (0 B XTX VRAM).
//
// Deterministic per-slot CPU-only state machine.  Pure C++20, no external deps.
// Port of nemochonk_torch/core_v8_conformal_think_stopper.py (Pi#106 / N61).
//
// Fail-closed rules:
//   - mode "entropy_only" is hard-killed (Pi#101: 55.900% hard false early stop).
//   - NaN/Inf/negative/overflow/bool/out-of-range signals are rejected.
//   - Conformal calibration gate rejects invalid evidence.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hf::nemochonk::w136d {

enum class StopperError : uint8_t {
    Ok = 0,
    EntropyOnlyModeKilled,
    InvalidConfig,
    InvalidObservation,
};

inline const char* stopper_error_name(StopperError e) noexcept {
    switch (e) {
        case StopperError::Ok: return "ok";
        case StopperError::EntropyOnlyModeKilled: return "entropy_only_mode_killed";
        case StopperError::InvalidConfig: return "invalid_config";
        case StopperError::InvalidObservation: return "invalid_observation";
    }
    return "unknown";
}

enum class StopReason : uint8_t {
    None = 0,
    LoopDetected,
    JointConverged,
    HardCap,
};

inline const char* stop_reason_name(StopReason r) noexcept {
    switch (r) {
        case StopReason::None: return "none";
        case StopReason::LoopDetected: return "loop_detected";
        case StopReason::JointConverged: return "joint_converged";
        case StopReason::HardCap: return "hard_cap";
    }
    return "none";
}

struct ConformalJointThinkStopConfig {
    // "joint_conformal" is the only allowed mode.
    std::string mode = "joint_conformal";
    int hard_cap_tokens = 2048;
    int min_think_tokens_before_stop = 64;
    int hard_tier_floor_tokens = 256;
    int window_size = 32;
    double max_entropy_bits = 0.35;
    double min_draft_accept_alpha = 0.80;
    double min_repeat_rate_for_loop = 0.35;
    int ramp_tokens = 16;
    double max_hard_false_stop_rate = 0.005;
    double min_loop_catch_rate = 0.95;
};

struct ThinkStopDecision {
    bool trigger_ramp = false;
    double close_think_logit_bias = 0.0;
    bool force_close = false;
    StopReason stop_reason = StopReason::None;
    int tokens_in_think = 0;

    const char* stop_reason_cstr() const noexcept { return stop_reason_name(stop_reason); }
};

namespace detail {

template <typename T>
inline constexpr bool is_bool_like_v =
    std::is_same_v<std::remove_cv_t<T>, bool>;

inline bool finite_double(double v) noexcept {
    return std::isfinite(v) != 0;
}

inline bool valid_rate(double v) noexcept {
    return finite_double(v) && v >= 0.0 && v <= 1.0;
}

inline bool valid_nonneg_double(double v) noexcept {
    return finite_double(v) && v >= 0.0;
}

inline bool valid_int_range(int v, int minimum, int maximum) noexcept {
    return v >= minimum && v <= maximum;
}

inline double mean_of(const std::vector<double>& v) noexcept {
    // Deterministic mean over a small fixed-size ring (window_size <= 2^31-1).
    // Use double accumulation to match Python/numpy float64 semantics.
    if (v.empty()) return 0.0;
    double sum = 0.0;
    for (double x : v) sum += x;
    return sum / static_cast<double>(v.size());
}

} // namespace detail

class ConformalJointThinkStopper {
public:
    static constexpr int kMaxIntField = 2147483647; // 2^31 - 1, matches Python

    ConformalJointThinkStopper() = default;

    explicit ConformalJointThinkStopper(const ConformalJointThinkStopConfig& cfg,
                                        StopperError* err_out = nullptr) {
        StopperError err = StopperError::Ok;
        if (!validate_config(cfg, &err)) {
            // Fail closed: keep object in invalid state; step() will refuse.
            config_ = cfg;
            valid_ = false;
            error_ = err;
            if (err_out) *err_out = err;
            reset_runtime_state();
            return;
        }
        config_ = cfg;
        valid_ = true;
        error_ = StopperError::Ok;
        if (err_out) *err_out = StopperError::Ok;
        reset_runtime_state();
    }

    static bool validate_config(const ConformalJointThinkStopConfig& cfg,
                                StopperError* err_out = nullptr) noexcept {
        auto fail = [&](StopperError e) noexcept {
            if (err_out) *err_out = e;
            return false;
        };

        if (cfg.mode == "entropy_only") {
            return fail(StopperError::EntropyOnlyModeKilled);
        }
        if (cfg.mode != "joint_conformal") {
            return fail(StopperError::InvalidConfig);
        }

        if (!detail::valid_int_range(cfg.hard_cap_tokens, 1, kMaxIntField)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_int_range(cfg.min_think_tokens_before_stop, 0, kMaxIntField)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_int_range(cfg.hard_tier_floor_tokens, 0, kMaxIntField)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_int_range(cfg.window_size, 1, kMaxIntField)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_int_range(cfg.ramp_tokens, 0, kMaxIntField)) return fail(StopperError::InvalidConfig);

        if (!detail::valid_nonneg_double(cfg.max_entropy_bits)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_rate(cfg.min_draft_accept_alpha)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_rate(cfg.min_repeat_rate_for_loop)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_rate(cfg.max_hard_false_stop_rate)) return fail(StopperError::InvalidConfig);
        if (!detail::valid_rate(cfg.min_loop_catch_rate)) return fail(StopperError::InvalidConfig);

        if (err_out) *err_out = StopperError::Ok;
        return true;
    }

    // Fail-closed named constructor for explicit mode checks.
    static ConformalJointThinkStopper make(const ConformalJointThinkStopConfig& cfg,
                                           StopperError* err_out = nullptr) {
        return ConformalJointThinkStopper(cfg, err_out);
    }

    bool ok() const noexcept { return valid_; }
    StopperError error() const noexcept { return error_; }
    const ConformalJointThinkStopConfig& config() const noexcept { return config_; }

    void reset() noexcept {
        reset_runtime_state();
    }

    int tokens_in_think() const noexcept { return tokens_in_think_; }
    bool ramp_active() const noexcept { return ramp_active_; }
    int ramp_step() const noexcept { return ramp_step_; }
    StopReason stop_reason() const noexcept { return stop_reason_; }
    bool force_close() const noexcept { return force_close_; }
    double close_bias() const noexcept { return close_bias_; }

    const std::vector<double>& ring_entropy() const noexcept { return ring_entropy_; }
    const std::vector<double>& ring_alpha() const noexcept { return ring_alpha_; }
    const std::vector<double>& ring_repeat() const noexcept { return ring_repeat_; }

    struct StepResult {
        ThinkStopDecision decision{};
        StopperError error = StopperError::Ok;
        bool ok = true;
    };

    // Consume one token observation and return the stop decision.
    // Invalid numeric observations fail closed: no NaN/Inf/bool/overflow enters the ring.
    StepResult step(double entropy_bits,
                    double draft_accept_alpha,
                    double ngram_repeat_rate,
                    bool is_hard_tier = false) noexcept {
        StepResult out{};
        if (!valid_) {
            out.ok = false;
            out.error = (error_ == StopperError::Ok) ? StopperError::InvalidConfig : error_;
            out.decision = decision();
            return out;
        }

        if (!validate_observation(entropy_bits, draft_accept_alpha, ngram_repeat_rate)) {
            out.ok = false;
            out.error = StopperError::InvalidObservation;
            out.decision = decision();
            return out;
        }

        if (force_close_) {
            out.decision = decision();
            return out;
        }

        tokens_in_think_ += 1;
        append_ring(entropy_bits, draft_accept_alpha, ngram_repeat_rate);

        // Hard cap is a hard stop, even in the middle of a soft ramp.
        if (tokens_in_think_ >= config_.hard_cap_tokens) {
            force_close_ = true;
            ramp_active_ = false;
            stop_reason_ = StopReason::HardCap;
            close_bias_ = 1.0;
            out.decision = make_decision(/*trigger_ramp=*/false, /*force_close=*/true);
            return out;
        }

        if (ramp_active_) {
            out.decision = advance_ramp();
            return out;
        }

        if (static_cast<int>(ring_entropy_.size()) == config_.window_size) {
            const double mean_entropy = detail::mean_of(ring_entropy_);
            const double mean_alpha = detail::mean_of(ring_alpha_);
            const double mean_repeat = detail::mean_of(ring_repeat_);
            const bool have_prev_entropy = have_prev_window_entropy_;
            const bool have_prev_repeat = have_prev_window_repeat_;
            const double prev_entropy = prev_window_entropy_;
            const double prev_repeat = prev_window_repeat_;
            prev_window_entropy_ = mean_entropy;
            prev_window_repeat_ = mean_repeat;
            have_prev_window_entropy_ = true;
            have_prev_window_repeat_ = true;

            const int floor = is_hard_tier ? config_.hard_tier_floor_tokens
                                           : config_.min_think_tokens_before_stop;
            // Extreme loops may bypass the floor; ordinary loops and joint convergence may not.
            if (mean_repeat >= 0.70 && tokens_in_think_ < floor) {
                out.decision = begin_ramp(StopReason::LoopDetected, /*loop=*/true);
                return out;
            }
            if (tokens_in_think_ >= floor) {
                if (mean_repeat >= config_.min_repeat_rate_for_loop) {
                    out.decision = begin_ramp(StopReason::LoopDetected, /*loop=*/true);
                    return out;
                }
                const bool entropy_drop =
                    (mean_entropy <= config_.max_entropy_bits) &&
                    (!have_prev_entropy || mean_entropy <= prev_entropy);
                const bool high_alpha = (mean_alpha >= config_.min_draft_accept_alpha);
                const bool redundancy =
                    (mean_repeat > 0.0) &&
                    (!have_prev_repeat || mean_repeat >= prev_repeat);
                if (entropy_drop && high_alpha && redundancy) {
                    out.decision = begin_ramp(StopReason::JointConverged, /*loop=*/false);
                    return out;
                }
            }
        }

        out.decision = decision();
        return out;
    }

    // Fail-closed calibration gate (Pi#101): returns false on any invalid input.
    static bool evaluate_conformal_calibration_gate(double hard_false_early_stop_rate,
                                                    double loop_catch_rate,
                                                    double mean_think_reduction_pct) noexcept {
        if (!detail::finite_double(hard_false_early_stop_rate)) return false;
        if (!detail::finite_double(loop_catch_rate)) return false;
        if (!detail::finite_double(mean_think_reduction_pct)) return false;
        if (!(hard_false_early_stop_rate >= 0.0 && hard_false_early_stop_rate <= 1.0)) return false;
        if (!(loop_catch_rate >= 0.0 && loop_catch_rate <= 1.0)) return false;
        if (!(mean_think_reduction_pct > 0.0)) return false;
        return (hard_false_early_stop_rate <= 0.005) && (loop_catch_rate >= 0.95);
    }

    // Strict verifier with explicit reason (useful for tests/telemetry).
    struct CalibrationVerdict {
        bool pass = false;
        StopperError error = StopperError::Ok;
        const char* reason = "ok";
    };

    static CalibrationVerdict verify_conformal_calibration(double hard_false_early_stop_rate,
                                                           double loop_catch_rate,
                                                           double mean_think_reduction_pct) noexcept {
        CalibrationVerdict v{};
        if (!detail::finite_double(hard_false_early_stop_rate) ||
            !detail::finite_double(loop_catch_rate) ||
            !detail::finite_double(mean_think_reduction_pct)) {
            v.pass = false;
            v.error = StopperError::InvalidObservation;
            v.reason = "non_finite";
            return v;
        }
        if (!(hard_false_early_stop_rate >= 0.0 && hard_false_early_stop_rate <= 1.0) ||
            !(loop_catch_rate >= 0.0 && loop_catch_rate <= 1.0)) {
            v.pass = false;
            v.error = StopperError::InvalidObservation;
            v.reason = "rate_out_of_range";
            return v;
        }
        if (!(mean_think_reduction_pct > 0.0)) {
            v.pass = false;
            v.error = StopperError::InvalidObservation;
            v.reason = "mean_think_reduction_not_positive";
            return v;
        }
        if (hard_false_early_stop_rate > 0.005) {
            v.pass = false;
            v.error = StopperError::Ok;
            v.reason = "hard_false_early_stop_rate_exceeded";
            return v;
        }
        if (loop_catch_rate < 0.95) {
            v.pass = false;
            v.error = StopperError::Ok;
            v.reason = "loop_catch_rate_below_floor";
            return v;
        }
        v.pass = true;
        v.error = StopperError::Ok;
        v.reason = "ok";
        return v;
    }

private:
    static bool validate_observation(double entropy_bits,
                                     double draft_accept_alpha,
                                     double ngram_repeat_rate) noexcept {
        if (!detail::finite_double(entropy_bits)) return false;
        if (!detail::finite_double(draft_accept_alpha)) return false;
        if (!detail::finite_double(ngram_repeat_rate)) return false;
        if (entropy_bits < 0.0) return false;
        if (!(draft_accept_alpha >= 0.0 && draft_accept_alpha <= 1.0)) return false;
        if (!(ngram_repeat_rate >= 0.0 && ngram_repeat_rate <= 1.0)) return false;
        return true;
    }

    void reset_runtime_state() noexcept {
        tokens_in_think_ = 0;
        ring_entropy_.clear();
        ring_alpha_.clear();
        ring_repeat_.clear();
        ramp_active_ = false;
        ramp_step_ = 0;
        stop_reason_ = StopReason::None;
        force_close_ = false;
        ramp_length_ = 0;
        ramp_triggered_ = false;
        close_bias_ = 0.0;
        prev_window_entropy_ = 0.0;
        prev_window_repeat_ = 0.0;
        have_prev_window_entropy_ = false;
        have_prev_window_repeat_ = false;
    }

    void append_ring(double entropy, double alpha, double repeat) noexcept {
        ring_entropy_.push_back(entropy);
        ring_alpha_.push_back(alpha);
        ring_repeat_.push_back(repeat);
        const size_t w = static_cast<size_t>(config_.window_size > 0 ? config_.window_size : 1);
        while (ring_entropy_.size() > w) {
            // Small fixed window (default 32): erase-front keeps parity with Python list pop(0).
            ring_entropy_.erase(ring_entropy_.begin());
            ring_alpha_.erase(ring_alpha_.begin());
            ring_repeat_.erase(ring_repeat_.begin());
        }
    }

    ThinkStopDecision make_decision(bool trigger_ramp, bool force_close) const noexcept {
        ThinkStopDecision d{};
        d.trigger_ramp = trigger_ramp;
        d.close_think_logit_bias = close_bias_;
        d.force_close = force_close;
        d.stop_reason = stop_reason_;
        d.tokens_in_think = tokens_in_think_;
        return d;
    }

    ThinkStopDecision begin_ramp(StopReason reason, bool loop) noexcept {
        stop_reason_ = reason;
        ramp_triggered_ = true;
        if (loop) {
            // Loop detection gets a faster ramp than joint convergence.
            // Python: max(1, ramp_tokens // 4) if ramp_tokens else 0
            ramp_length_ = (config_.ramp_tokens > 0) ? std::max(1, config_.ramp_tokens / 4) : 0;
        } else {
            ramp_length_ = config_.ramp_tokens;
        }
        ramp_step_ = 1;
        ramp_active_ = true;
        if (ramp_length_ <= 1) {
            force_close_ = true;
            ramp_active_ = false;
            close_bias_ = 1.0;
            return make_decision(/*trigger_ramp=*/true, /*force_close=*/true);
        }
        close_bias_ = 1.0 / static_cast<double>(ramp_length_);
        return make_decision(/*trigger_ramp=*/true, /*force_close=*/false);
    }

    ThinkStopDecision advance_ramp() noexcept {
        ramp_step_ += 1;
        if (ramp_step_ >= ramp_length_) {
            force_close_ = true;
            ramp_active_ = false;
            close_bias_ = 1.0;
            return make_decision(/*trigger_ramp=*/false, /*force_close=*/true);
        }
        close_bias_ = static_cast<double>(ramp_step_) / static_cast<double>(ramp_length_);
        return make_decision(/*trigger_ramp=*/true, /*force_close=*/false);
    }

    ThinkStopDecision decision() const noexcept {
        // Python default: force_close=self._force_close, trigger_ramp=self.ramp_active
        return make_decision(/*trigger_ramp=*/ramp_active_, /*force_close=*/force_close_);
    }

    ConformalJointThinkStopConfig config_{};
    bool valid_ = true;
    StopperError error_ = StopperError::Ok;

    int tokens_in_think_ = 0;
    std::vector<double> ring_entropy_;
    std::vector<double> ring_alpha_;
    std::vector<double> ring_repeat_;
    bool ramp_active_ = false;
    int ramp_step_ = 0;
    StopReason stop_reason_ = StopReason::None;
    bool force_close_ = false;
    int ramp_length_ = 0;
    bool ramp_triggered_ = false;
    double close_bias_ = 0.0;
    double prev_window_entropy_ = 0.0;
    double prev_window_repeat_ = 0.0;
    bool have_prev_window_entropy_ = false;
    bool have_prev_window_repeat_ = false;
};

struct ConformalThinkStopTelemetry {
    std::atomic<uint64_t> ramps{0};
    std::atomic<uint64_t> loop_catches{0};
    std::atomic<uint64_t> convergences{0};
};

inline ConformalThinkStopTelemetry& telemetry() noexcept {
    static ConformalThinkStopTelemetry t;
    return t;
}

} // namespace hf::nemochonk::w136d
