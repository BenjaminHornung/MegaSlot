#pragma once

// W7-21 (Paket #7 P4 & Packet #14 P1): Adaptive MTP Draft Length K*(alpha)
//
// Calibrated on real Core-v6 Gate-6 silicon (RX 7900 XTX, R^2 = 0.9966):
//   - MoE expert union scales as U(M) = U_1 * M^gamma with gamma = 0.7325
//     where M = K + 1 is the speculative verify batch width.
//   - Fixed K = 6 (M = 7) over-drafts German (alpha = 0.468 -> K* = 1, +35.8%)
//     and Code (alpha = 0.655 -> K* = 3, +14.8%), while Easy (alpha = 0.90)
//     keeps K* = 6 (M = 7).
//   - Expected tokens emitted per verify step for geometric acceptance alpha:
//       E[L(K, alpha)] = (1 - alpha^(K+1)) / (1 - alpha)   (K + 1 as alpha -> 1)
//   - Step latency model anchored on Core v6:
//       T_step(K) = c_base + c_moe * (K + 1)^gamma + c_draft * K
//   - Optimal draft width:
//       K*(alpha) = argmax_{K in [eff_k_min..k_max]} E[L(K, alpha)] / T_step(K)
//
// Statistical estimator note:
//   For a truncated geometric verify observation (drafted K, accepted A <= K),
//   the number of Bernoulli trials actually tested is T = (A < K) ? (A + 1) : K.
//   Tracking dual EMAs (success_ema, trial_ema) and setting
//   alpha_ema = success_ema / trial_ema avoids Jensen ratio bias and yields an
//   unbiased estimator of alpha across all K >= 1 (whereas mean(A/K) or
//   mean(A/T) severely underestimates alpha for small/medium alpha).
//
// Pure C++20 header-only, stdlib + env_compat.hpp only (0% GPU dependencies).

#include "env_compat.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hf {
namespace nemochonk {
namespace adaptive_mtp {

struct AdaptiveMtpKConfig {
    // Verified Core-v6 Gate-6 MoE expert-union exponent (M = K + 1, R^2 = 0.9966).
    double gamma = 0.7325;
    // Step latency model anchored on RX 7900 XTX Core v6 (relative ms units):
    //   c_base  = non-MoE fixed cost (dense trunk, LM-head, launch overhead)
    //   c_moe   = MoE expert-union cost coefficient multiplying (K + 1)^gamma
    //   c_draft = per-token MTP draft overhead
    // Calibrated staircase:
    //   alpha=0.100 -> K*=0 (+86.2% vs K=6)
    //   alpha=0.468 -> K*=1 (+36.0% vs K=6, Core-v6 target +35.8%)
    //   alpha=0.655 -> K*=3 (+14.4% vs K=6, Core-v6 target +14.8%)
    //   alpha=0.750 -> K*=4 (cold-start prior)
    //   alpha=0.900 -> K*=6 (+0.0% vs K=6)
    double c_base = 7.40;
    double c_moe = 1.00;
    double c_draft = 0.97;

    // Dual-EMA smoothing factor for (successes, trials).
    double ema_alpha = 0.20;
    // Cold-start acceptance prior (places initial K* at 4).
    double init_alpha = 0.75;
    // Below this acceptance rate, K = 0 (pure M=1 decode) is permitted.
    double zero_draft_alpha = 0.15;

    // Allow immediate K adjustments during initial warmup steps for fast convergence.
    int warmup_steps = 4;
    // Consecutive observations agreeing on a new K* required after warmup.
    int hysteresis_steps = 2;
    // When parked at K = 0, emit a single K = 1 probe after this many M=1 steps
    // so Hard -> Easy phase transitions recover automatically.
    int zero_probe_steps = 16;

    // Draft width bounds.
    int k_min = 1;
    int k_max = 6;
};

// Expected accepted+bonus tokens emitted in one verify step of draft width K
// under geometric per-token acceptance probability alpha in [0, 1].
inline double expected_accepted_tokens(int k, double alpha) noexcept {
    if (k <= 0) return 1.0;
    const double a = std::clamp(alpha, 0.0, 1.0);
    if (std::fabs(1.0 - a) < 1e-6) {
        return static_cast<double>(k + 1);
    }
    return (1.0 - std::pow(a, static_cast<double>(k + 1))) / (1.0 - a);
}

// Modeled verify+draft step latency for draft width K (batch width M = K + 1).
inline double step_latency(int k, const AdaptiveMtpKConfig& cfg = {}) noexcept {
    const int kk = std::max(0, k);
    const double m = static_cast<double>(kk + 1);
    return cfg.c_base + cfg.c_moe * std::pow(m, cfg.gamma) +
           cfg.c_draft * static_cast<double>(kk);
}

// Expected throughput E[L(K, alpha)] / T_step(K) in tokens per unit latency.
inline double step_throughput(int k, double alpha,
                              const AdaptiveMtpKConfig& cfg = {}) noexcept {
    const double lat = step_latency(k, cfg);
    if (!(lat > 0.0) || !std::isfinite(lat)) return 0.0;
    return expected_accepted_tokens(k, alpha) / lat;
}

// Argmax K* in [eff_k_min..eff_k_max] maximizing expected throughput.
// Ties prefer the smaller (cheaper) K.
inline int optimal_k(double alpha, int k_max_override = -1,
                     const AdaptiveMtpKConfig& cfg = {}) noexcept {
    const int eff_k_max = std::max(0, (k_max_override >= 0) ? k_max_override : cfg.k_max);
    if (eff_k_max == 0) return 0;
    const double a = std::isfinite(alpha) ? std::clamp(alpha, 0.0, 1.0) : cfg.init_alpha;
    const int raw_k_min = (a < cfg.zero_draft_alpha) ? 0 : std::max(0, cfg.k_min);
    const int eff_k_min = std::min(raw_k_min, eff_k_max);

    int best_k = eff_k_min;
    double best_tp = -1.0;
    for (int k = eff_k_min; k <= eff_k_max; ++k) {
        const double tp = step_throughput(k, a, cfg);
        if (tp > best_tp + 1e-12) {
            best_tp = tp;
            best_k = k;
        }
    }
    return best_k;
}

// Parse NEFON_MTP_ADAPTIVE_K (with MEGASLOT_MTP_ADAPTIVE_K priority via hf::env::get).
// Default is false (0 = disabled, zero change to baseline serving path).
inline bool parse_adaptive_mtp_k_env() noexcept {
    const char* raw = hf::env::get("NEFON_MTP_ADAPTIVE_K");
    if (!raw || !raw[0]) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (!raw[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a && std::isspace(static_cast<unsigned char>(*a))) ++a;
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(raw, "0") || eq_ci(raw, "false") || eq_ci(raw, "off") || eq_ci(raw, "no")) {
        return false;
    }
    if (eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes")) {
        return true;
    }
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end != raw) {
        while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end == '\0') return v != 0;
    }
    return false;
}

class AdaptiveMtpKController {
public:
    explicit AdaptiveMtpKController(const AdaptiveMtpKConfig& cfg = {}) noexcept
        : cfg_(cfg) {
        reset(cfg_.k_max);
    }

    // Reset state for a new generation request with effective draft ceiling `k_max`.
    void reset(int k_max) noexcept {
        const int cfg_cap = std::max(0, cfg_.k_max);
        k_max_ = std::clamp(k_max, 0, cfg_cap);
        const double init_a = std::isfinite(cfg_.init_alpha)
            ? std::clamp(cfg_.init_alpha, 0.0, 1.0)
            : 0.75;
        trial_ema_ = 1.0;
        success_ema_ = init_a * trial_ema_;
        alpha_ema_ = init_a;
        current_k_ = optimal_k(alpha_ema_, k_max_, cfg_);
        cand_k_ = current_k_;
        cand_count_ = 0;
        step_count_ = 0;
        k_switches_ = 0;
        zero_streak_ = 0;
    }

    // Observe one verified speculative step (or an M=1 step when drafted_k == 0)
    // and return the lossless optimal draft length K* for the next step.
    int observe_verify_step(int drafted_k, int accepted_k) noexcept {
        const int dk = std::max(0, drafted_k);
        const int acc = std::clamp(accepted_k, 0, dk);
        ++step_count_;

        if (dk > 0) {
            zero_streak_ = 0;
            const int trials = (acc < dk) ? (acc + 1) : dk;
            const double ema = (std::isfinite(cfg_.ema_alpha) && cfg_.ema_alpha > 0.0 && cfg_.ema_alpha < 1.0)
                ? cfg_.ema_alpha
                : 0.20;
            success_ema_ = (1.0 - ema) * success_ema_ + ema * static_cast<double>(acc);
            trial_ema_ = (1.0 - ema) * trial_ema_ + ema * static_cast<double>(trials);
            if (trial_ema_ > 1e-12 && std::isfinite(success_ema_) && std::isfinite(trial_ema_)) {
                alpha_ema_ = std::clamp(success_ema_ / trial_ema_, 0.0, 1.0);
            }
        } else {
            ++zero_streak_;
            if (current_k_ == 0 && cfg_.zero_probe_steps > 0 &&
                zero_streak_ >= cfg_.zero_probe_steps && k_max_ >= 1) {
                zero_streak_ = 0;
                current_k_ = 1;
                cand_k_ = 1;
                cand_count_ = 0;
                ++k_switches_;
                return current_k_;
            }
        }

        const int target_k = optimal_k(alpha_ema_, k_max_, cfg_);
        const int req_hyst = std::max(1, cfg_.hysteresis_steps);
        if (static_cast<int>(step_count_) <= std::max(0, cfg_.warmup_steps)) {
            if (target_k != current_k_) {
                current_k_ = target_k;
                ++k_switches_;
                if (current_k_ == 0) zero_streak_ = 0;
            }
            cand_k_ = current_k_;
            cand_count_ = 0;
        } else if (target_k != current_k_) {
            if (target_k == cand_k_) {
                ++cand_count_;
            } else {
                cand_k_ = target_k;
                cand_count_ = 1;
            }
            if (cand_count_ >= req_hyst) {
                current_k_ = target_k;
                cand_count_ = 0;
                ++k_switches_;
                if (current_k_ == 0) zero_streak_ = 0;
            }
        } else {
            cand_k_ = current_k_;
            cand_count_ = 0;
        }

        return current_k_;
    }

    int current_k() const noexcept { return current_k_; }
    int k_max() const noexcept { return k_max_; }
    double alpha_ema() const noexcept { return alpha_ema_; }
    uint64_t step_count() const noexcept { return step_count_; }
    uint64_t k_switches() const noexcept { return k_switches_; }
    const AdaptiveMtpKConfig& config() const noexcept { return cfg_; }

private:
    AdaptiveMtpKConfig cfg_{};
    int k_max_ = 6;
    double success_ema_ = 0.75;
    double trial_ema_ = 1.0;
    double alpha_ema_ = 0.75;
    int current_k_ = 4;
    int cand_k_ = 4;
    int cand_count_ = 0;
    uint64_t step_count_ = 0;
    uint64_t k_switches_ = 0;
    int zero_streak_ = 0;
};

}  // namespace adaptive_mtp
}  // namespace nemochonk
}  // namespace hf
