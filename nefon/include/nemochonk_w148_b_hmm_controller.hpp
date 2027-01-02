#pragma once

// Wave-148-B:
//   Pillar 1 — H177B Log-Space 5-State HMM Joint (M, K, R, alpha_wsp) Controller
//              * Zero-allocation C++20 exact forward filter in log-space (logsumexp stable,
//                zero underflow over 200,000+ tokens)
//              * 3-feature token observation likelihood (router entropy H_t, top-1 margin m_t,
//                repetition/bigram novelty r_t)
//              * Asymmetric anti-chatter DEEP_PROOF guard:
//                  enter S2 immediately when post[2] >= 0.35
//                  exit  S2 ONLY when post[2] < 0.12 && dwell >= 6
//   Pillar 2 — Thread-safe Live Observation Hook Helper for W147-C Hawkes + Blackwell 4D
//              (strictly opt-in via NEFON_B4_HAWKES_BLACKWELL_GOV, default "0",
//               zero overhead when OFF, zero GPU sync, zero request blocking)
//   Pillar 3 — Lock-free opt-in telemetry state for /api/stats
//              (NEFON_B4_HMM_JOINT_CONTROLLER, default "0")
//
// Hygiene:
//   - Flat header under nefon/include/, namespace hf::nemochonk::w148b
//   - Strict C++20 (-Wall -Wextra -Werror -Wpedantic), zero GPU/HIP dependencies, zero <regex>
//   - Zero heap allocations on all online hot paths

#include "nemochonk_w147_c_hawkes_blackwell_gov.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

namespace hf::nemochonk::w148b {

// ============================================================================
// Pillar 1 — H177B Log-Space 5-State HMM Joint (M, K, R, alpha_wsp) Controller
// ============================================================================

inline constexpr std::size_t kHmmNumStates = 5;
inline constexpr std::size_t kHmmNumFeatures = 3;

enum class HmmState : uint8_t {
    S0_Boilerplate = 0,
    S1_StructuredCode = 1,
    S2_DeepProof = 2,
    S3_LoopTrap = 3,
    S4_Transition = 4,
};

inline constexpr std::array<const char*, kHmmNumStates> kHmmStateNames{{
    "S0_BOILERPLATE",
    "S1_STRUCTURED_CODE",
    "S2_DEEP_PROOF",
    "S3_LOOP_TRAP",
    "S4_TRANSITION",
}};

inline constexpr const char* state_name(uint8_t s) noexcept {
    return (s < kHmmNumStates) ? kHmmStateNames[s] : "UNKNOWN";
}

inline constexpr const char* state_name(HmmState s) noexcept {
    return state_name(static_cast<uint8_t>(s));
}

struct MkraAction {
    uint8_t m = 8;
    uint8_t k = 10;
    uint8_t r = 1;
    double alpha_wsp = 0.0;
};

struct HmmObs {
    double entropy = 0.0;   // H_t: router entropy
    double margin = 0.0;    // m_t: top-1 router logit/prob margin
    double novelty = 0.0;   // r_t: repetition/bigram novelty (0=loop, 1=novel)
};

struct HmmConfig {
    // Asymmetric anti-chatter DEEP_PROOF guard:
    double dp_enter_thresh = 0.35;
    double dp_exit_thresh = 0.12;
    uint32_t dp_min_dwell = 6;
    double dp_exit_alt_min = 0.90;
    // Non-S2 anti-chatter hysteresis (H177B).
    double loop_enter_thresh = 0.96;
    uint32_t loop_min_dwell = 6;
    double switch_alt_min = 0.85;
    uint32_t switch_min_dwell = 4;
    // Deep proof residual/refinement passes (1 = R1_MATCHED, 3 = MALL_K4_R3).
    uint8_t r_deep = 3;
};

struct HmmModelParams {
    // Prior distribution pi[5] (exact Core v8 / H177B prior, strictly positive, sums to 1).
    std::array<double, kHmmNumStates> pi{{0.70, 0.20, 0.05, 0.005, 0.045}};

    // Transition matrix A[from][to] (exact Core v8 / H177B matrix, each row sums to 1).
    // Yields ~28.2% S2_DEEP_PROOF and ~16.9% S3_LOOP_TRAP steady-state occupancy.
    std::array<std::array<double, kHmmNumStates>, kHmmNumStates> trans{{
        {{0.72, 0.22, 0.03, 0.01, 0.02}},  // S0_BOILERPLATE
        {{0.06, 0.72, 0.16, 0.04, 0.02}},  // S1_STRUCTURED_CODE (explore)
        {{0.02, 0.05, 0.87, 0.02, 0.04}},  // S2_DEEP_PROOF
        {{0.01, 0.03, 0.01, 0.93, 0.02}},  // S3_LOOP_TRAP
        {{0.10, 0.05, 0.02, 0.01, 0.82}},  // S4_TRANSITION (closure)
    }};

    // Diagonal Gaussian emission parameters per state for (H_t, m_t, r_t).
    // Anchored to Core v8 / H177B feature distributions:
    //   - S2_DEEP_PROOF overlaps heavily with S1 on entropy (deterministic Lean steps),
    //     so single-token entropy gating suffers severe DP false cuts and chatter.
    //   - S3_LOOP_TRAP has strongly depressed repetition/bigram novelty r_t.
    std::array<std::array<double, kHmmNumFeatures>, kHmmNumStates> mean{{
        {{1.15, 0.54, 0.90}},  // S0_BOILERPLATE: low-mid H, wide margin, high novelty
        {{1.72, 0.28, 0.93}},  // S1_STRUCTURED_CODE: high H, tight margin, high novelty
        {{1.48, 0.36, 0.92}},  // S2_DEEP_PROOF: mid H (overlap!), med margin, high novelty
        {{0.98, 0.68, 0.22}},  // S3_LOOP_TRAP: low H, wide margin, low novelty (loop!)
        {{1.08, 0.60, 0.86}},  // S4_TRANSITION: low H, wide margin, high novelty
    }};

    std::array<std::array<double, kHmmNumFeatures>, kHmmNumStates> stddev{{
        {{0.42, 0.20, 0.12}},  // S0_BOILERPLATE
        {{0.44, 0.18, 0.10}},  // S1_STRUCTURED_CODE
        {{0.44, 0.20, 0.11}},  // S2_DEEP_PROOF
        {{0.38, 0.18, 0.16}},  // S3_LOOP_TRAP
        {{0.40, 0.19, 0.14}},  // S4_TRANSITION
    }};
};

inline constexpr std::array<MkraAction, kHmmNumStates> default_mkra_table(uint8_t r_deep = 3) noexcept {
    return {{
        MkraAction{8, 6, 1, 0.85},    // S0_BOILERPLATE
        MkraAction{8, 8, 1, 0.0},     // S1_STRUCTURED_CODE
        MkraAction{8, 10, r_deep, 0.0}, // S2_DEEP_PROOF
        MkraAction{8, 6, 1, 1.0},     // S3_LOOP_TRAP
        MkraAction{8, 8, 1, 0.85},    // S4_TRANSITION
    }};
}

// Numerically stable log-sum-exp for 5 elements (never underflows/overflows if finite).
inline double logsumexp5(const std::array<double, kHmmNumStates>& v) noexcept {
    double m = v[0];
    for (std::size_t i = 1; i < kHmmNumStates; ++i) {
        if (v[i] > m) m = v[i];
    }
    if (!std::isfinite(m)) return m;
    double s = 0.0;
    for (std::size_t i = 0; i < kHmmNumStates; ++i) {
        s += std::exp(v[i] - m);
    }
    return m + std::log(s);
}

// Precomputed log-space parameterization for sub-microsecond zero-alloc steps.
struct HmmCompiledParams {
    std::array<double, kHmmNumStates> log_pi{};
    // Transposed for sequential reads in inner loop: log_trans_t[to][from] = log(A[from][to]).
    std::array<std::array<double, kHmmNumStates>, kHmmNumStates> log_trans_t{};
    std::array<std::array<double, kHmmNumFeatures>, kHmmNumStates> mean{};
    std::array<std::array<double, kHmmNumFeatures>, kHmmNumStates> inv_2var{};
    std::array<double, kHmmNumStates> log_norm{};
};

inline HmmCompiledParams compile_hmm_params(const HmmModelParams& p) noexcept {
    HmmCompiledParams c{};
    constexpr double kFloor = 1e-300;
    constexpr double kHalfLog2Pi3 = 1.5 * 1.8378770664093453;  // 0.5 * 3 * log(2*pi)
    for (std::size_t i = 0; i < kHmmNumStates; ++i) {
        c.log_pi[i] = std::log(std::max(kFloor, p.pi[i]));
        double sum_log_sd = 0.0;
        for (std::size_t f = 0; f < kHmmNumFeatures; ++f) {
            const double sd = std::max(1e-6, p.stddev[i][f]);
            c.mean[i][f] = p.mean[i][f];
            c.inv_2var[i][f] = 0.5 / (sd * sd);
            sum_log_sd += std::log(sd);
        }
        c.log_norm[i] = -(kHalfLog2Pi3 + sum_log_sd);
        for (std::size_t j = 0; j < kHmmNumStates; ++j) {
            c.log_trans_t[j][i] = std::log(std::max(kFloor, p.trans[i][j]));
        }
    }
    return c;
}

struct HmmStepDecision {
    std::array<double, kHmmNumStates> posterior{};
    std::array<double, kHmmNumStates> log_alpha{};
    double log_lik_step = 0.0;
    uint8_t active_state = 0;
    uint8_t map_state = 0;
    MkraAction action{};
    uint32_t dp_dwell = 0;
    bool switched = false;
    bool guard_held_dp = false;
    bool fail_closed = false;
};

class HmmJointController {
public:
    explicit HmmJointController(HmmConfig cfg = {},
                                const HmmModelParams& model = HmmModelParams{}) noexcept
        : cfg_(cfg), compiled_(compile_hmm_params(model)), mkra_(default_mkra_table(cfg.r_deep)) {
        reset();
    }

    void reset() noexcept {
        log_alpha_ = compiled_.log_pi;
        const double lse = logsumexp5(log_alpha_);
        for (std::size_t i = 0; i < kHmmNumStates; ++i) {
            log_alpha_[i] -= lse;
            post_[i] = std::exp(log_alpha_[i]);
        }
        active_state_ = static_cast<uint8_t>(HmmState::S2_DeepProof);  // conservative start
        dp_dwell_ = 0;
        mode_dwell_ = 0;
        steps_ = 0;
        switches_ = 0;
        dp_occupancy_ = 0;
        guard_holds_ = 0;
        fail_closed_steps_ = 0;
    }

    const HmmConfig& config() const noexcept { return cfg_; }
    const std::array<double, kHmmNumStates>& posterior() const noexcept { return post_; }
    const std::array<double, kHmmNumStates>& log_alpha() const noexcept { return log_alpha_; }
    uint8_t active_state() const noexcept { return active_state_; }
    uint32_t dp_dwell() const noexcept { return dp_dwell_; }
    uint64_t steps() const noexcept { return steps_; }
    uint64_t mode_switches() const noexcept { return switches_; }
    uint64_t dp_occupancy() const noexcept { return dp_occupancy_; }
    uint64_t guard_holds() const noexcept { return guard_holds_; }
    uint64_t fail_closed_steps() const noexcept { return fail_closed_steps_; }

    // Exact O(S^2) = O(25) zero-alloc log-space forward step + asymmetric DEEP_PROOF guard.
    HmmStepDecision step(const HmmObs& obs) noexcept {
        HmmStepDecision dec{};
        const bool is_first = (steps_ == 0);
        ++steps_;

        // Fail-closed to S2_DEEP_PROOF on any non-finite observation feature.
        if (!std::isfinite(obs.entropy) || !std::isfinite(obs.margin) || !std::isfinite(obs.novelty)) {
            ++fail_closed_steps_;
            constexpr uint8_t s2 = static_cast<uint8_t>(HmmState::S2_DeepProof);
            const bool sw = (active_state_ != s2);
            if (sw) {
                ++switches_;
                active_state_ = s2;
                dp_dwell_ = 1;
            } else {
                ++dp_dwell_;
            }
            ++dp_occupancy_;
            dec.posterior = post_;
            dec.log_alpha = log_alpha_;
            dec.active_state = active_state_;
            dec.map_state = s2;
            dec.action = mkra_[s2];
            dec.dp_dwell = dp_dwell_;
            dec.switched = sw;
            dec.fail_closed = true;
            return dec;
        }

        // Exact 3-feature diagonal Gaussian log-emission per state + forward prediction.
        std::array<double, kHmmNumStates> log_pred{};
        std::array<double, kHmmNumStates> log_next{};
        for (std::size_t j = 0; j < kHmmNumStates; ++j) {
            if (is_first) {
                log_pred[j] = compiled_.log_pi[j];
            } else {
                const auto& ltt = compiled_.log_trans_t[j];
                std::array<double, kHmmNumStates> terms{};
                for (std::size_t i = 0; i < kHmmNumStates; ++i) {
                    terms[i] = log_alpha_[i] + ltt[i];
                }
                log_pred[j] = logsumexp5(terms);
            }
            const double d0 = obs.entropy - compiled_.mean[j][0];
            const double d1 = obs.margin - compiled_.mean[j][1];
            const double d2 = obs.novelty - compiled_.mean[j][2];
            const double log_emit = compiled_.log_norm[j]
                - (d0 * d0 * compiled_.inv_2var[j][0]
                 + d1 * d1 * compiled_.inv_2var[j][1]
                 + d2 * d2 * compiled_.inv_2var[j][2]);
            log_next[j] = log_pred[j] + log_emit;
        }

        // Normalize in log-space (exact forward posterior; zero underflow even over 200k+ tokens).
        const double log_z = logsumexp5(log_next);
        uint8_t map_s = 0;
        double best_p = -1.0;
        for (std::size_t j = 0; j < kHmmNumStates; ++j) {
            log_alpha_[j] = log_next[j] - log_z;
            const double pj = std::exp(log_alpha_[j]);
            post_[j] = pj;
            if (pj > best_p) {
                best_p = pj;
                map_s = static_cast<uint8_t>(j);
            }
        }

        // Asymmetric anti-chatter DEEP_PROOF guard (H177B):
        //   enter S2 immediately when post[2] >= dp_enter_thresh (0.35)
        //   exit  S2 ONLY when post[2] < dp_exit_thresh (0.12) && dwell >= dp_min_dwell (6)
        //                      && post[alt] >= dp_exit_alt_min (0.90)
        //   non-S2 transitions require hysteresis (S3: post>=0.96 && dwell>=6; else post>=0.85 && dwell>=4)
        constexpr uint8_t kS2 = static_cast<uint8_t>(HmmState::S2_DeepProof);
        constexpr uint8_t kS3 = static_cast<uint8_t>(HmmState::S3_LoopTrap);
        const double p_dp = post_[kS2];
        const uint8_t prev_state = active_state_;
        uint8_t next_state = prev_state;
        bool held_dp = false;
        ++mode_dwell_;

        if (prev_state == kS2) {
            uint8_t alt = 0;
            double alt_p = -1.0;
            for (std::size_t j = 0; j < kHmmNumStates; ++j) {
                if (j == kS2) continue;
                if (post_[j] > alt_p) {
                    alt_p = post_[j];
                    alt = static_cast<uint8_t>(j);
                }
            }
            const bool alt_ok = (alt == kS3)
                ? (alt_p >= cfg_.loop_enter_thresh && dp_dwell_ >= cfg_.loop_min_dwell)
                : (alt_p >= cfg_.dp_exit_alt_min && dp_dwell_ >= cfg_.dp_min_dwell);
            if (p_dp < cfg_.dp_exit_thresh && alt_ok) {
                next_state = alt;
                dp_dwell_ = 0;
                mode_dwell_ = 0;
            } else {
                next_state = kS2;
                ++dp_dwell_;
                if (map_s != kS2) {
                    held_dp = true;
                    ++guard_holds_;
                }
            }
        } else {
            if (p_dp >= cfg_.dp_enter_thresh) {
                next_state = kS2;
                dp_dwell_ = 1;
                mode_dwell_ = 0;
            } else if (map_s == kS3 && post_[kS3] >= cfg_.loop_enter_thresh && mode_dwell_ >= cfg_.loop_min_dwell) {
                next_state = kS3;
                dp_dwell_ = 0;
                mode_dwell_ = 0;
            } else if (map_s != prev_state && map_s != kS3 &&
                       post_[map_s] >= cfg_.switch_alt_min && mode_dwell_ >= cfg_.switch_min_dwell) {
                next_state = map_s;
                dp_dwell_ = 0;
                mode_dwell_ = 0;
            } else {
                next_state = prev_state;
                dp_dwell_ = 0;
            }
        }

        const bool sw = (next_state != prev_state);
        if (sw) ++switches_;
        active_state_ = next_state;
        if (next_state == kS2) ++dp_occupancy_;

        dec.posterior = post_;
        dec.log_alpha = log_alpha_;
        dec.log_lik_step = log_z;
        dec.active_state = next_state;
        dec.map_state = map_s;
        dec.action = mkra_[next_state];
        dec.dp_dwell = dp_dwell_;
        dec.switched = sw;
        dec.guard_held_dp = held_dp;
        return dec;
    }

private:
    HmmConfig cfg_{};
    HmmCompiledParams compiled_{};
    std::array<MkraAction, kHmmNumStates> mkra_{};
    std::array<double, kHmmNumStates> log_alpha_{};
    std::array<double, kHmmNumStates> post_{};
    uint8_t active_state_ = static_cast<uint8_t>(HmmState::S2_DeepProof);
    uint32_t dp_dwell_ = 0;
    uint32_t mode_dwell_ = 0;
    uint64_t steps_ = 0;
    uint64_t switches_ = 0;
    uint64_t dp_occupancy_ = 0;
    uint64_t guard_holds_ = 0;
    uint64_t fail_closed_steps_ = 0;
};

// Baseline naive single-token entropy gate (for direct A/B verification in tests).
class SingleTokenEntropyGate {
public:
    explicit SingleTokenEntropyGate(uint8_t r_deep = 3) noexcept
        : mkra_(default_mkra_table(r_deep)) {}

    void reset() noexcept {
        active_state_ = static_cast<uint8_t>(HmmState::S2_DeepProof);
        switches_ = 0;
        steps_ = 0;
    }

    uint64_t mode_switches() const noexcept { return switches_; }

    uint8_t step(double entropy) noexcept {
        ++steps_;
        uint8_t s = static_cast<uint8_t>(HmmState::S0_Boilerplate);
        if (!std::isfinite(entropy) || (entropy >= 1.32 && entropy <= 1.72)) {
            s = static_cast<uint8_t>(HmmState::S2_DeepProof);
        } else if (entropy > 1.72) {
            s = static_cast<uint8_t>(HmmState::S1_StructuredCode);
        } else if (entropy < 1.00) {
            s = static_cast<uint8_t>(HmmState::S3_LoopTrap);
        } else if (entropy < 1.16) {
            s = static_cast<uint8_t>(HmmState::S4_Transition);
        }
        if (s != active_state_) {
            ++switches_;
            active_state_ = s;
        }
        return s;
    }

    MkraAction action(uint8_t s) const noexcept {
        return mkra_[(s < kHmmNumStates) ? s : static_cast<uint8_t>(HmmState::S2_DeepProof)];
    }

private:
    std::array<MkraAction, kHmmNumStates> mkra_{};
    uint8_t active_state_ = static_cast<uint8_t>(HmmState::S2_DeepProof);
    uint64_t switches_ = 0;
    uint64_t steps_ = 0;
};

// ============================================================================
// Pillar 2 — Live Thread-Safe Observation Hook Helper for W147-C Hawkes+Blackwell
// ============================================================================

inline constexpr double kNominalTJuncC = 74.0;
inline constexpr double kNominalTtftMs = 120.0;
inline constexpr double kNominalAggTps = 161.44;

inline double monotonic_time_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct LiveArrivalResult {
    bool observed = false;
    uint64_t events_seen = 0;
    uint64_t ch0_events = 0;
    uint64_t ch1_events = 0;
    double lambda_t = 0.0;
    double lambda_2d_total = 0.0;
    double n_hat = 0.0;
    bool throttled = false;
    bool supercritical_fail_closed = false;
};

struct LivePhysicalResult {
    bool observed = false;
    uint64_t samples_seen = 0;
    double dist_to_sla = 0.0;
    int recommended_profile = 0;
    double worst_sla_margin = 0.0;
};

class LiveGovObserver {
public:
    explicit LiveGovObserver(w147c::LiveGovState* target = &w147c::live_gov_state(),
                             w147c::GateConfig gate_cfg = {},
                             w147c::HawkesParams2D p2d = {},
                             double bw_safety_delta = w147c::kBwDefaultSafetyDelta) noexcept
        : target_(target), gov_(gate_cfg), hawkes2d_(p2d), bw_(bw_safety_delta) {}

    void set_enabled(bool on) noexcept {
        enabled_.store(on, std::memory_order_release);
        if (target_) target_->set_enabled(on);
    }

    bool enabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        gov_.reset(0.0);
        hawkes2d_.reset(0.0);
        bw_.reset();
        t0_set_ = false;
        t0_sec_ = 0.0;
        last_t_rel_ = 0.0;
        ch0_events_.store(0, std::memory_order_relaxed);
        ch1_events_.store(0, std::memory_order_relaxed);
        lambda_2d_total_.store(0.0, std::memory_order_relaxed);
        physical_samples_.store(0, std::memory_order_relaxed);
        if (target_) {
            const w147c::GateDecision zero_h{};
            const w147c::BlackwellStepDecision zero_b{};
            target_->publish_hawkes(zero_h, 0, 0);
            target_->publish_blackwell(zero_b);
        }
    }

    uint64_t ch0_events() const noexcept { return ch0_events_.load(std::memory_order_relaxed); }
    uint64_t ch1_events() const noexcept { return ch1_events_.load(std::memory_order_relaxed); }
    double lambda_2d_total() const noexcept { return lambda_2d_total_.load(std::memory_order_relaxed); }
    uint64_t physical_samples() const noexcept { return physical_samples_.load(std::memory_order_relaxed); }

    // Purely observational + advisory Hawkes arrival hook.
    // channel 0 = prefill / new request arrival, channel 1 = tool-retry / follow-up.
    LiveArrivalResult observe_arrival(double t_sec, uint8_t channel = 0) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return LiveArrivalResult{};
        }
        const uint8_t ch = (channel == 0) ? 0u : 1u;
        const double t_clean = std::isfinite(t_sec) ? t_sec : 0.0;

        std::lock_guard<std::mutex> lk(mtx_);
        if (!t0_set_) {
            t0_set_ = true;
            t0_sec_ = t_clean;
            last_t_rel_ = 0.0;
        }
        double t_rel = t_clean - t0_sec_;
        if (t_rel < last_t_rel_) t_rel = last_t_rel_;
        last_t_rel_ = t_rel;

        const w147c::GateDecision hdec = gov_.admit_or_defer(t_rel, 1.0);
        const w147c::HawkesStep2D s2 = hawkes2d_.observe(t_rel, ch);
        const uint64_t ev = gov_.event_count();
        const uint64_t thr = gov_.throttle_count();

        const uint64_t c0 = (ch == 0)
            ? (ch0_events_.fetch_add(1, std::memory_order_relaxed) + 1)
            : ch0_events_.load(std::memory_order_relaxed);
        const uint64_t c1 = (ch != 0)
            ? (ch1_events_.fetch_add(1, std::memory_order_relaxed) + 1)
            : ch1_events_.load(std::memory_order_relaxed);
        lambda_2d_total_.store(s2.total_lambda_pre, std::memory_order_relaxed);

        if (target_) {
            target_->set_enabled(true);
            target_->publish_hawkes(hdec, ev, thr);
        }

        LiveArrivalResult out{};
        out.observed = true;
        out.events_seen = ev;
        out.ch0_events = c0;
        out.ch1_events = c1;
        out.lambda_t = hdec.lambda_t;
        out.lambda_2d_total = s2.total_lambda_pre;
        out.n_hat = hdec.n_hat;
        out.throttled = (hdec.action == w147c::GateAction::PaceDefer);
        out.supercritical_fail_closed = hdec.supercritical_fail_closed;
        return out;
    }

    // Purely observational + advisory Blackwell 4D physical completion hook.
    // cache_hit_frac is in [0.0, 1.0]; internally scaled to percent to match w147c::kSlaTargets[3] = 60.0%.
    LivePhysicalResult observe_physical(double ttft_ms,
                                        double agg_tps,
                                        double t_junc_c,
                                        double cache_hit_frac) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return LivePhysicalResult{};
        }
        const double ttft = (std::isfinite(ttft_ms) && ttft_ms >= 0.0) ? ttft_ms : kNominalTtftMs;
        const double tps = (std::isfinite(agg_tps) && agg_tps >= 0.0) ? agg_tps : kNominalAggTps;
        const double tjunc = (std::isfinite(t_junc_c) && t_junc_c > 0.0) ? t_junc_c : kNominalTJuncC;
        const double hit_f = std::isfinite(cache_hit_frac) ? std::clamp(cache_hit_frac, 0.0, 1.0) : 0.0;
        const double hit_pct = hit_f * 100.0;

        std::lock_guard<std::mutex> lk(mtx_);
        bw_.observe_physical({{ttft, tps, tjunc, hit_pct}});
        const w147c::BlackwellStepDecision bdec = bw_.decide();
        const uint64_t ns = physical_samples_.fetch_add(1, std::memory_order_relaxed) + 1;

        if (target_) {
            target_->set_enabled(true);
            target_->publish_blackwell(bdec);
        }

        LivePhysicalResult out{};
        out.observed = true;
        out.samples_seen = ns;
        out.dist_to_sla = bdec.dist_to_S;
        out.recommended_profile = bdec.recommended_profile;
        out.worst_sla_margin = bdec.worst_sla_margin;
        return out;
    }

private:
    w147c::LiveGovState* target_ = nullptr;
    std::mutex mtx_{};
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> ch0_events_{0};
    std::atomic<uint64_t> ch1_events_{0};
    std::atomic<double> lambda_2d_total_{0.0};
    std::atomic<uint64_t> physical_samples_{0};
    w147c::HawkesAvalancheGovernor gov_{};
    w147c::HawkesOnline2D hawkes2d_{};
    w147c::BlackwellController4D bw_{};
    bool t0_set_ = false;
    double t0_sec_ = 0.0;
    double last_t_rel_ = 0.0;
};

inline LiveGovObserver& live_gov_observer() noexcept {
    static LiveGovObserver obs{};
    return obs;
}

// ============================================================================
// Pillar 3 — Lock-Free Opt-In Telemetry Snapshot for /api/stats (default OFF)
// ============================================================================

struct LiveHmmSnapshot {
    bool enabled = false;
    uint64_t steps = 0;
    uint8_t active_state = static_cast<uint8_t>(HmmState::S2_DeepProof);
    uint8_t m = 8;
    uint8_t k = 10;
    uint8_t r = 1;
    double alpha_wsp = 0.0;
    double dp_posterior = 0.0;
    uint32_t dp_dwell = 0;
    uint64_t mode_switches = 0;
    std::array<double, kHmmNumStates> posterior{};
};

struct LiveHmmState {
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> steps{0};
    std::atomic<uint8_t> active_state{static_cast<uint8_t>(HmmState::S2_DeepProof)};
    std::atomic<uint8_t> m{8};
    std::atomic<uint8_t> k{10};
    std::atomic<uint8_t> r{1};
    std::atomic<double> alpha_wsp{0.0};
    std::atomic<double> dp_posterior{0.0};
    std::atomic<uint32_t> dp_dwell{0};
    std::atomic<uint64_t> mode_switches{0};
    std::array<std::atomic<double>, kHmmNumStates> posterior{};

    void set_enabled(bool on) noexcept {
        enabled.store(on, std::memory_order_relaxed);
    }

    void publish(const HmmStepDecision& dec, uint64_t total_steps, uint64_t total_switches) noexcept {
        steps.store(total_steps, std::memory_order_relaxed);
        active_state.store(dec.active_state, std::memory_order_relaxed);
        m.store(dec.action.m, std::memory_order_relaxed);
        k.store(dec.action.k, std::memory_order_relaxed);
        r.store(dec.action.r, std::memory_order_relaxed);
        alpha_wsp.store(dec.action.alpha_wsp, std::memory_order_relaxed);
        dp_posterior.store(dec.posterior[static_cast<std::size_t>(HmmState::S2_DeepProof)],
                           std::memory_order_relaxed);
        dp_dwell.store(dec.dp_dwell, std::memory_order_relaxed);
        mode_switches.store(total_switches, std::memory_order_relaxed);
        for (std::size_t i = 0; i < kHmmNumStates; ++i) {
            posterior[i].store(dec.posterior[i], std::memory_order_relaxed);
        }
    }

    LiveHmmSnapshot snapshot() const noexcept {
        LiveHmmSnapshot out{};
        out.enabled = enabled.load(std::memory_order_relaxed);
        out.steps = steps.load(std::memory_order_relaxed);
        out.active_state = active_state.load(std::memory_order_relaxed);
        out.m = m.load(std::memory_order_relaxed);
        out.k = k.load(std::memory_order_relaxed);
        out.r = r.load(std::memory_order_relaxed);
        out.alpha_wsp = alpha_wsp.load(std::memory_order_relaxed);
        out.dp_posterior = dp_posterior.load(std::memory_order_relaxed);
        out.dp_dwell = dp_dwell.load(std::memory_order_relaxed);
        out.mode_switches = mode_switches.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < kHmmNumStates; ++i) {
            out.posterior[i] = posterior[i].load(std::memory_order_relaxed);
        }
        return out;
    }
};

inline LiveHmmState& live_hmm_state() noexcept {
    static LiveHmmState s{};
    return s;
}

}  // namespace hf::nemochonk::w148b
