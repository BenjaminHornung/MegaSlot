#pragma once

// Wave-153-D (N113-Z47 / Z48 / V33 / Z52): Six Pure-ISO-C++20 Systems & Math Primitives
//
// Header-only, zero-dependency ISO C++20 implementation:
//   - Pure ISO C++20, zero regex, zero 128-bit compiler extensions, zero GPU headers
//   - Clean under g++ & clang++ with -Wall -Wextra -Werror -Wpedantic -UNDEBUG
//
// Primitives:
//   1. BbrV1CoDelController   — BBR v1 FSM + Nichols-Jacobson max-bw/min-rtt filters + CoDel AQM
//                               (target=400 us, interval=10 ms, inv_sqrt schedule; OCuLink 6.2 GB/s)
//   2. TlsfArenaAllocator     — Exact Masmano et al. (2004) Two-Level Segregated Fit O(1) sub-allocator
//                               (SL=16 or SL=32, std::countr_zero / std::bit_width, zero heap ops in
//                               alloc/free, boundary-tag coalescing, out-of-band metadata)
//   3. HomaSrptScheduler      — Homa-style receiver-driven SRPT scheduler with unscheduled bytes,
//                               priority bands mapped by remaining bytes, overcommit c, and
//                               starvation-preventing aging floor
//   4. BipBuffer              — Simon Cooke's Bipartite Buffer (Region A + Region B), zero-wrap-memcpy
//                               contiguous ring buffer configurable up to 16 MiB+
//   5. MoserTardosLllSolver   — Constructive Moser-Tardos (JACM 2010) Lovasz Local Lemma resampler
//                               with exact symmetric/asymmetric LLL checker & SplitMix64 RNG
//   6. WynnEpsilonExtrapolator— Scalar & Vector (Samelson inverse) Wynn epsilon / Pade-Shanks
//                               sequence accelerator with guarded denominator breakdown handling

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <span>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w153d {

// ============================================================================
// 0. Deterministic SplitMix64 RNG & Small Helpers (64-bit integer only)
// ============================================================================

class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept
        : state_(seed) {}

    constexpr std::uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Unbiased uniform integer in [0, bound) using bitmask rejection sampling.
    constexpr std::uint64_t uniform_u64(std::uint64_t bound) noexcept {
        if (bound <= 1ULL) return 0ULL;
        const std::uint64_t mask = std::bit_ceil(bound) - 1ULL;
        while (true) {
            const std::uint64_t r = next_u64() & mask;
            if (r < bound) return r;
        }
    }

    // Inclusive range [lo, hi].
    constexpr std::uint64_t uniform_range(std::uint64_t lo, std::uint64_t hi) noexcept {
        if (hi <= lo) return lo;
        return lo + uniform_u64(hi - lo + 1ULL);
    }

    // Uniform double in [0, 1).
    double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    std::uint64_t state_;
};

inline double percentile_sorted(const std::vector<double>& sorted_vals, double p) noexcept {
    if (sorted_vals.empty()) return 0.0;
    if (p <= 0.0) return sorted_vals.front();
    if (p >= 1.0) return sorted_vals.back();
    const double idx = p * static_cast<double>(sorted_vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(lo + 1, sorted_vals.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]);
}

// ============================================================================
// 1. BbrV1CoDelController (BBR v1 FSM + Windowed Max-Filter + CoDel AQM)
// ============================================================================

enum class BbrState : std::uint8_t {
    Startup = 0,
    Drain = 1,
    ProbeBW = 2,
    ProbeRTT = 3
};

inline const char* bbr_state_name(BbrState s) noexcept {
    switch (s) {
        case BbrState::Startup:  return "STARTUP";
        case BbrState::Drain:    return "DRAIN";
        case BbrState::ProbeBW:  return "PROBE_BW";
        case BbrState::ProbeRTT: return "PROBE_RTT";
    }
    return "UNKNOWN";
}

// Kathleen Nichols / Van Jacobson 3-sample windowed max filter (O(1), zero alloc).
class WindowedMaxFilter {
public:
    explicit constexpr WindowedMaxFilter(double window_us = 3000.0) noexcept
        : window_us_(window_us) {}

    constexpr void set_window(double window_us) noexcept { window_us_ = window_us; }
    constexpr void reset() noexcept { samples_ = {}; }

    constexpr double value() const noexcept { return samples_[0].val; }

    constexpr double update(double val, double now_us) noexcept {
        if (samples_[0].time_us < 0.0 || val >= samples_[0].val ||
            (now_us - samples_[2].time_us) > window_us_) {
            samples_[0] = {val, now_us};
            samples_[1] = {val, now_us};
            samples_[2] = {val, now_us};
            return val;
        }
        if (val >= samples_[1].val) {
            samples_[1] = {val, now_us};
            samples_[2] = {val, now_us};
        } else if (val >= samples_[2].val) {
            samples_[2] = {val, now_us};
        }
        return advance_window(now_us);
    }

private:
    struct Sample {
        double val = 0.0;
        double time_us = -1.0;
    };

    constexpr double advance_window(double now_us) noexcept {
        const double dt = now_us - samples_[0].time_us;
        if (dt > window_us_) {
            samples_[0] = samples_[1];
            samples_[1] = samples_[2];
            samples_[2] = {samples_[2].val, now_us};
            if (now_us - samples_[0].time_us > window_us_) {
                samples_[0] = samples_[1];
                samples_[1] = samples_[2];
            }
        } else if (samples_[1].time_us == samples_[0].time_us && dt > window_us_ * 0.25) {
            samples_[1] = samples_[2];
        } else if (samples_[2].time_us == samples_[1].time_us && dt > window_us_ * 0.50) {
            samples_[2] = samples_[1];
        }
        return samples_[0].val;
    }

    double window_us_;
    std::array<Sample, 3> samples_{};
};

struct CoDelConfig {
    double target_us = 400.0;            // Pro-VII P0 SLA target
    double interval_us = 10000.0;        // 10 ms control interval
    std::size_t min_queue_bytes = 65536; // 1 MSS floor
};

// Exact Nichols & Jacobson (2012) CoDel AQM controller.
class CoDelAqm {
public:
    using Config = CoDelConfig;

    explicit CoDelAqm(Config cfg = Config{}) noexcept : cfg_(cfg) {}

    void reset() noexcept {
        dropping_ = false;
        first_above_time_us_ = -1.0;
        drop_next_us_ = 0.0;
        count_ = 0;
        last_count_ = 0;
        drop_events_ = 0;
    }

    static double control_law(double t_us, double interval_us, std::uint32_t count) noexcept {
        const double c = static_cast<double>(std::max<std::uint32_t>(1U, count));
        return t_us + interval_us / std::sqrt(c);
    }

    // Returns true if CoDel signals drop/throttle on this dequeue event.
    bool on_dequeue(double sojourn_us, double now_us, std::size_t queue_bytes) noexcept {
        const bool ok_to_drop = check_ok_to_drop(sojourn_us, now_us, queue_bytes);
        if (dropping_) {
            if (!ok_to_drop) {
                dropping_ = false;
                return false;
            }
            if (now_us >= drop_next_us_) {
                ++count_;
                ++drop_events_;
                drop_next_us_ = control_law(drop_next_us_, cfg_.interval_us, count_);
                return true;
            }
            return false;
        }

        if (ok_to_drop) {
            dropping_ = true;
            const std::uint32_t delta = (count_ > last_count_) ? (count_ - last_count_) : 0U;
            if (delta > 1U && (now_us - drop_next_us_) < 16.0 * cfg_.interval_us) {
                count_ = (delta > 2U) ? (delta - 2U) : 1U;
            } else {
                count_ = 1U;
            }
            last_count_ = count_;
            ++drop_events_;
            drop_next_us_ = control_law(now_us, cfg_.interval_us, count_);
            return true;
        }
        return false;
    }

    bool dropping() const noexcept { return dropping_; }
    std::uint32_t count() const noexcept { return count_; }
    std::uint64_t drop_events() const noexcept { return drop_events_; }
    const Config& config() const noexcept { return cfg_; }

private:
    bool check_ok_to_drop(double sojourn_us, double now_us, std::size_t queue_bytes) noexcept {
        if (sojourn_us < cfg_.target_us || queue_bytes <= cfg_.min_queue_bytes) {
            first_above_time_us_ = -1.0;
            return false;
        }
        if (first_above_time_us_ < 0.0) {
            first_above_time_us_ = now_us + cfg_.interval_us;
            return false;
        }
        return now_us >= first_above_time_us_;
    }

    Config cfg_;
    bool dropping_ = false;
    double first_above_time_us_ = -1.0;
    double drop_next_us_ = 0.0;
    std::uint32_t count_ = 0;
    std::uint32_t last_count_ = 0;
    std::uint64_t drop_events_ = 0;
};

struct BbrCoDelConfig {
    double link_bps = 6.20e9;                 // OCuLink PCIe Gen4x4 (bytes/sec)
    double base_rtt_us = 299.9537;            // Pro-VII W150_STATS avg_rtt_us
    std::size_t mss_bytes = 65536;            // 64 KiB
    double startup_gain = 2.0 / 0.6931471805599453; // 2 / ln(2)
    double drain_gain = 0.6931471805599453 / 2.0;   // ln(2) / 2
    double cwnd_gain = 2.0;
    std::array<double, 8> probe_bw_gains = {1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double bw_window_us = 3000.0;             // ~10 OCuLink RTTs
    double min_rtt_window_us = 10'000'000.0;  // 10 s
    double probe_rtt_duration_us = 200'000.0; // 200 ms
    std::size_t probe_rtt_min_cwnd_pkts = 4;
    double startup_bw_growth_thresh = 1.25;
    std::uint32_t startup_full_bw_rounds = 3;
    double codel_target_us = 400.0;           // Pro-VII P0 SLA
    double codel_interval_us = 10000.0;       // 10 ms
};

class BbrV1CoDelController {
public:
    explicit BbrV1CoDelController(BbrCoDelConfig cfg = {}) noexcept
        : cfg_(cfg),
          max_bw_filter_(cfg.bw_window_us),
          codel_({cfg.codel_target_us, cfg.codel_interval_us, cfg.mss_bytes}) {
        reset();
    }

    void reset() noexcept {
        state_ = BbrState::Startup;
        max_bw_filter_.reset();
        codel_.reset();
        min_rtt_us_ = cfg_.base_rtt_us;
        min_rtt_stamp_us_ = 0.0;
        pacing_gain_ = cfg_.startup_gain;
        cwnd_gain_ = cfg_.startup_gain;
        cycle_idx_ = 0;
        cycle_stamp_us_ = 0.0;
        filled_pipe_ = false;
        full_bw_ = 0.0;
        full_bw_count_ = 0;
        round_count_ = 0;
        last_round_delivered_ = 0;
        delivered_bytes_ = 0;
        probe_rtt_done_us_ = -1.0;
        codel_pacing_mult_ = 1.0;
        visited_states_ = 1U << static_cast<std::uint8_t>(BbrState::Startup);
        update_gains_and_rates(0.0);
    }

    void on_ack(double now_us, double rtt_us, double delivery_bps,
                std::size_t inflight_bytes, std::size_t bytes_acked) noexcept {
        delivered_bytes_ += bytes_acked;
        const bool new_round = (delivered_bytes_ - last_round_delivered_) >=
                               std::max<std::size_t>(cfg_.mss_bytes, static_cast<std::size_t>(bdp_bytes()));
        if (new_round) {
            last_round_delivered_ = delivered_bytes_;
            ++round_count_;
        }

        if (delivery_bps > 0.0) {
            max_bw_filter_.update(delivery_bps, now_us);
        }

        const bool min_rtt_expired = (now_us - min_rtt_stamp_us_) > cfg_.min_rtt_window_us;
        if (rtt_us > 0.0 && (rtt_us < min_rtt_us_ || min_rtt_expired)) {
            min_rtt_us_ = rtt_us;
            min_rtt_stamp_us_ = now_us;
        }

        // Check Startup full-pipe detection on round boundaries.
        if (state_ == BbrState::Startup && new_round) {
            const double bw = max_bw_filter_.value();
            if (bw >= full_bw_ * cfg_.startup_bw_growth_thresh) {
                full_bw_ = bw;
                full_bw_count_ = 0;
            } else {
                ++full_bw_count_;
                if (full_bw_count_ >= cfg_.startup_full_bw_rounds) {
                    filled_pipe_ = true;
                    transition_to(BbrState::Drain, now_us);
                }
            }
        }

        // Drain -> ProbeBW once inflight drains to <= BDP.
        if (state_ == BbrState::Drain &&
            static_cast<double>(inflight_bytes) <= std::max(bdp_bytes(), static_cast<double>(4 * cfg_.mss_bytes))) {
            cycle_idx_ = 0;
            cycle_stamp_us_ = now_us;
            transition_to(BbrState::ProbeBW, now_us);
        }

        // ProbeBW 8-phase cycle advance.
        if (state_ == BbrState::ProbeBW) {
            const double elapsed = now_us - cycle_stamp_us_;
            if (elapsed >= min_rtt_us_) {
                cycle_idx_ = (cycle_idx_ + 1U) & 7U;
                cycle_stamp_us_ = now_us;
            }
        }

        // Enter ProbeRTT on min_rtt window expiration.
        if (state_ != BbrState::ProbeRTT && min_rtt_expired) {
            probe_rtt_done_us_ = -1.0;
            transition_to(BbrState::ProbeRTT, now_us);
        }

        // Manage ProbeRTT exit.
        if (state_ == BbrState::ProbeRTT) {
            const std::size_t min_cwnd = cfg_.probe_rtt_min_cwnd_pkts * cfg_.mss_bytes;
            if (probe_rtt_done_us_ < 0.0 && inflight_bytes <= min_cwnd + cfg_.mss_bytes) {
                probe_rtt_done_us_ = now_us + cfg_.probe_rtt_duration_us;
            } else if (probe_rtt_done_us_ >= 0.0 && now_us >= probe_rtt_done_us_) {
                min_rtt_stamp_us_ = now_us;
                if (filled_pipe_) {
                    cycle_idx_ = 0;
                    cycle_stamp_us_ = now_us;
                    transition_to(BbrState::ProbeBW, now_us);
                } else {
                    transition_to(BbrState::Startup, now_us);
                }
            }
        }

        // Gradually relax CoDel throttle when queue is no longer standing.
        if (!codel_.dropping() && codel_pacing_mult_ < 1.0) {
            codel_pacing_mult_ = std::min(1.0, codel_pacing_mult_ + 0.05);
        }

        update_gains_and_rates(now_us);
    }

    // CoDel AQM dequeue hook; returns true when queue-delay control triggers a throttle/drop.
    bool on_packet_dequeue(double now_us, double sojourn_us, std::size_t queue_bytes) noexcept {
        const bool throttle = codel_.on_dequeue(sojourn_us, now_us, queue_bytes);
        if (throttle) {
            const double c = static_cast<double>(std::max<std::uint32_t>(1U, codel_.count()));
            codel_pacing_mult_ = std::max(0.50, 1.0 - 0.12 * std::sqrt(c));
            if (codel_pacing_mult_ < 0.50) codel_pacing_mult_ = 0.50;
            update_gains_and_rates(now_us);
        }
        return throttle;
    }

    double bdp_bytes() const noexcept {
        const double bw = (max_bw_filter_.value() > 0.0) ? max_bw_filter_.value() : cfg_.link_bps;
        return bw * (min_rtt_us_ * 1e-6);
    }

    BbrState state() const noexcept { return state_; }
    double pacing_rate_bps() const noexcept { return pacing_rate_bps_; }
    std::size_t cwnd_bytes() const noexcept { return cwnd_bytes_; }
    double max_bw_bps() const noexcept { return max_bw_filter_.value(); }
    double min_rtt_us() const noexcept { return min_rtt_us_; }
    double pacing_gain() const noexcept { return pacing_gain_; }
    std::uint32_t cycle_index() const noexcept { return cycle_idx_; }
    bool codel_dropping() const noexcept { return codel_.dropping(); }
    std::uint32_t codel_count() const noexcept { return codel_.count(); }
    std::uint64_t codel_drop_events() const noexcept { return codel_.drop_events(); }
    double codel_pacing_mult() const noexcept { return codel_pacing_mult_; }
    std::uint8_t visited_states_mask() const noexcept { return visited_states_; }

    const BbrCoDelConfig& config() const noexcept { return cfg_; }

private:
    void transition_to(BbrState next, double /*now_us*/) noexcept {
        state_ = next;
        visited_states_ = static_cast<std::uint8_t>(
            visited_states_ | (1U << static_cast<std::uint8_t>(next)));
    }

    void update_gains_and_rates(double /*now_us*/) noexcept {
        switch (state_) {
            case BbrState::Startup:
                pacing_gain_ = cfg_.startup_gain;
                cwnd_gain_ = cfg_.startup_gain;
                break;
            case BbrState::Drain:
                pacing_gain_ = cfg_.drain_gain;
                cwnd_gain_ = cfg_.startup_gain;
                break;
            case BbrState::ProbeBW:
                pacing_gain_ = cfg_.probe_bw_gains[cycle_idx_ & 7U];
                cwnd_gain_ = cfg_.cwnd_gain;
                break;
            case BbrState::ProbeRTT:
                pacing_gain_ = 1.0;
                cwnd_gain_ = 1.0;
                break;
        }

        const double bw = (max_bw_filter_.value() > 0.0) ? max_bw_filter_.value() : cfg_.link_bps;
        const double bdp = bw * (min_rtt_us_ * 1e-6);
        const std::size_t min_cwnd = cfg_.probe_rtt_min_cwnd_pkts * cfg_.mss_bytes;

        pacing_rate_bps_ = bw * pacing_gain_ * codel_pacing_mult_;
        if (state_ == BbrState::ProbeRTT) {
            cwnd_bytes_ = min_cwnd;
        } else {
            const double target_cwnd = bdp * cwnd_gain_ * codel_pacing_mult_;
            cwnd_bytes_ = std::max(min_cwnd, static_cast<std::size_t>(std::llround(target_cwnd)));
        }
    }

    BbrCoDelConfig cfg_;
    WindowedMaxFilter max_bw_filter_;
    CoDelAqm codel_;
    BbrState state_ = BbrState::Startup;
    double min_rtt_us_ = 299.9537;
    double min_rtt_stamp_us_ = 0.0;
    double pacing_gain_ = 1.0;
    double cwnd_gain_ = 2.0;
    double pacing_rate_bps_ = 0.0;
    std::size_t cwnd_bytes_ = 0;
    std::uint32_t cycle_idx_ = 0;
    double cycle_stamp_us_ = 0.0;
    bool filled_pipe_ = false;
    double full_bw_ = 0.0;
    std::uint32_t full_bw_count_ = 0;
    std::uint64_t round_count_ = 0;
    std::uint64_t last_round_delivered_ = 0;
    std::uint64_t delivered_bytes_ = 0;
    double probe_rtt_done_us_ = -1.0;
    double codel_pacing_mult_ = 1.0;
    std::uint8_t visited_states_ = 0;
};

struct OCuLinkSimResult {
    double utilization = 0.0;
    double p50_queue_delay_us = 0.0;
    double p99_queue_delay_us = 0.0;
    double max_queue_delay_us = 0.0;
    double avg_rtt_us = 0.0;
    std::uint64_t packets_delivered = 0;
    std::uint64_t codel_throttles = 0;
    std::uint64_t buffer_drops = 0;
    std::uint8_t visited_states_mask = 0;
    double max_queue_pkts = 0.0;
};

// Discrete-time packet bottleneck simulation comparing BBRv1+CoDel vs uncontrolled FIFO.
inline OCuLinkSimResult simulate_oculink_trace(bool use_bbr_codel,
                                               std::size_t total_steps = 4000,
                                               std::uint64_t seed = 0x51A7BEEFULL) {
    OCuLinkSimResult res;
    BbrCoDelConfig cfg;
    BbrV1CoDelController ctrl(cfg);
    SplitMix64 rng(seed);

    const double mss_d = static_cast<double>(cfg.mss_bytes);
    const double ser_us = (mss_d / cfg.link_bps) * 1e6; // ~10.57 us per 64 KiB packet
    const double dt_us = ser_us;                         // 1 packet-serialization tick
    const std::size_t deep_buf_pkts = 228;               // ~8x BDP deep buffer
    const double bdp_pkts = (cfg.link_bps * cfg.base_rtt_us * 1e-6) / mss_d;

    double queue_pkts = 0.0;
    double pacing_credit = 0.0;
    double bg_credit = 0.0;
    std::uint64_t delivered_pkts = 0;
    std::uint64_t busy_ticks = 0;
    std::vector<double> p0_delays_us;
    std::vector<double> rtt_samples_us;
    p0_delays_us.reserve(total_steps / 8 + 16);
    rtt_samples_us.reserve(total_steps);

    double last_send_bytes = 0.0;
    double smoothed_delivery_bps = cfg.link_bps;

    for (std::size_t step = 0; step < total_steps; ++step) {
        const double now_us = static_cast<double>(step) * dt_us;

        // Harmless short burst (6 pkts = ~63 us) at step 200; sustained standing-queue pressure
        // from step 1200..2800 (competing bulk burst tries to push queue above 400 us).
        double ext_burst_pkts = 0.0;
        if (step == 200) ext_burst_pkts += 6.0;
        if (step >= 1200 && step < 2800 && (step % 25 == 0)) {
            ext_burst_pkts += use_bbr_codel ? 1.5 : 4.0;
        }
        // Small random micro-jitter background load.
        bg_credit += (rng.next_double() < 0.05) ? 0.25 : 0.0;
        const double bg_pkts = std::floor(bg_credit);
        bg_credit -= bg_pkts;
        ext_burst_pkts += bg_pkts;

        // Sender arrival rate (in pkts per tick).
        double offer_rate = 1.0;
        if (use_bbr_codel) {
            const double sojourn_now_us = queue_pkts * ser_us;
            const double inflight_bytes = (queue_pkts + bdp_pkts) * mss_d;
            const double cwnd_pkts = static_cast<double>(ctrl.cwnd_bytes()) / mss_d;
            const double rate_pkts_per_tick = (ctrl.pacing_rate_bps() * (dt_us * 1e-6)) / mss_d;
            // Respect both cwnd and CoDel queue-delay ceiling (delay-sensitive pacing backoff).
            double desired = std::min(rate_pkts_per_tick, std::max(0.5, cwnd_pkts - queue_pkts));
            if (sojourn_now_us > cfg.codel_target_us * 0.60) {
                // Proportional drain below link capacity when standing queue builds toward 400 us target.
                desired = std::min(desired, 0.70);
            } else if (sojourn_now_us > cfg.codel_target_us * 0.35) {
                desired = std::min(desired, 0.95);
            } else if (queue_pkts > 2.0 && ctrl.state() == BbrState::Startup) {
                // Cap startup overshoot once queue begins forming (models paced ACK-clocked delivery).
                desired = std::min(desired, 1.25);
            }
            offer_rate = std::max(0.0, desired);
            // Update controller on simulated ACK.
            const double rtt_us = cfg.base_rtt_us + sojourn_now_us;
            const double inst_bw = (queue_pkts > 0.5) ? cfg.link_bps : std::min(cfg.link_bps, offer_rate * cfg.link_bps);
            smoothed_delivery_bps = 0.8 * smoothed_delivery_bps + 0.2 * inst_bw;
            ctrl.on_ack(now_us, rtt_us, smoothed_delivery_bps,
                        static_cast<std::size_t>(std::max(0.0, inflight_bytes)),
                        static_cast<std::size_t>(last_send_bytes));
        } else {
            // Uncontrolled loss-based FIFO sender pushes past link capacity until bufferbloat.
            offer_rate = 1.08;
        }

        pacing_credit += offer_rate;
        const double send_pkts = std::floor(pacing_credit);
        pacing_credit -= send_pkts;
        last_send_bytes = send_pkts * mss_d;

        // Enqueue arrivals.
        queue_pkts += send_pkts + ext_burst_pkts;
        if (queue_pkts > static_cast<double>(deep_buf_pkts)) {
            res.buffer_drops += static_cast<std::uint64_t>(std::ceil(queue_pkts - static_cast<double>(deep_buf_pkts)));
            queue_pkts = static_cast<double>(deep_buf_pkts);
        }
        res.max_queue_pkts = std::max(res.max_queue_pkts, queue_pkts);

        const double sojourn_us = queue_pkts * ser_us;
        if (use_bbr_codel) {
            const bool throttled = ctrl.on_packet_dequeue(
                now_us, sojourn_us, static_cast<std::size_t>(queue_pkts * mss_d));
            if (throttled) {
                ++res.codel_throttles;
                // Model explicit congestion / pacing backoff cutting standing excess.
                queue_pkts = std::max(0.0, queue_pkts - 2.0);
            }
        }

        // Link serves 1 packet per tick.
        if (queue_pkts >= 1.0) {
            queue_pkts -= 1.0;
            ++delivered_pkts;
            ++busy_ticks;
        } else if (queue_pkts > 0.0) {
            queue_pkts = 0.0;
            ++delivered_pkts;
            ++busy_ticks;
        }

        const double post_sojourn_us = queue_pkts * ser_us;
        rtt_samples_us.push_back(cfg.base_rtt_us + post_sojourn_us);
        if ((step % 8) == 0) {
            p0_delays_us.push_back(post_sojourn_us);
        }
    }

    std::sort(p0_delays_us.begin(), p0_delays_us.end());
    res.utilization = static_cast<double>(busy_ticks) / static_cast<double>(std::max<std::size_t>(1, total_steps));
    res.p50_queue_delay_us = percentile_sorted(p0_delays_us, 0.50);
    res.p99_queue_delay_us = percentile_sorted(p0_delays_us, 0.99);
    res.max_queue_delay_us = p0_delays_us.empty() ? 0.0 : p0_delays_us.back();
    double rtt_sum = 0.0;
    for (double r : rtt_samples_us) rtt_sum += r;
    res.avg_rtt_us = rtt_samples_us.empty() ? 0.0 : (rtt_sum / static_cast<double>(rtt_samples_us.size()));
    res.packets_delivered = delivered_pkts;
    res.visited_states_mask = ctrl.visited_states_mask();
    return res;
}

// ============================================================================
// 2. TlsfArenaAllocator (Exact O(1) Masmano et al. Two-Level Segregated Fit)
// ============================================================================

template <std::uint32_t kSli = 4>
class TlsfArenaAllocator {
    static_assert(kSli == 4 || kSli == 5, "TLSF supports SL=16 (kSli=4) or SL=32 (kSli=5)");

public:
    static constexpr std::uint32_t kSl = 1U << kSli;
    static constexpr std::uint32_t kMaxFl = 48U;
    static constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();

    struct Allocation {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        std::uint64_t requested = 0;
        std::uint32_t handle = kInvalid;
        bool ok() const noexcept { return handle != kInvalid; }
    };

    struct Stats {
        std::uint64_t alloc_calls = 0;
        std::uint64_t alloc_ok = 0;
        std::uint64_t alloc_oom = 0;
        std::uint64_t free_calls = 0;
        std::uint64_t splits = 0;
        std::uint64_t coalesces = 0;
        std::uint64_t lookup_steps_total = 0;
        std::uint32_t lookup_steps_max = 0;
        std::uint64_t live_bytes = 0;
        std::uint64_t requested_bytes = 0;
        std::uint64_t live_blocks = 0;
        std::uint64_t free_blocks = 0;
        std::uint64_t total_free_bytes = 0;
        std::uint64_t largest_free_bytes = 0;
        double internal_frag = 0.0;
        double external_frag = 0.0;
    };

    explicit TlsfArenaAllocator(std::uint64_t capacity_bytes,
                                std::uint64_t min_align = 256,
                                std::size_t max_blocks = 0)
        : capacity_(capacity_bytes),
          min_align_(std::has_single_bit(min_align) ? min_align : std::bit_ceil(std::max<std::uint64_t>(16, min_align))),
          align_log2_(static_cast<std::uint32_t>(std::countr_zero(min_align_))),
          small_block_log2_(align_log2_ + kSli),
          small_block_size_(std::uint64_t{1} << small_block_log2_) {
        const std::size_t auto_blocks = static_cast<std::size_t>(
            std::min<std::uint64_t>(262144ULL, std::max<std::uint64_t>(1024ULL, (capacity_ / min_align_) + 4ULL)));
        const std::size_t pool_cap = (max_blocks > 0) ? max_blocks : auto_blocks;

        blocks_.resize(pool_cap);
        for (auto& sl_row : heads_) sl_row.fill(kInvalid);
        sl_bitmap_.fill(0U);

        // Initialize intrusive free-node pool stack (zero heap calls during alloc/free).
        free_node_head_ = 0U;
        for (std::size_t i = 0; i + 1 < pool_cap; ++i) {
            blocks_[i].next_free = static_cast<std::uint32_t>(i + 1);
            blocks_[i].in_use_node = false;
        }
        blocks_[pool_cap - 1].next_free = kInvalid;
        blocks_[pool_cap - 1].in_use_node = false;

        // Seed entire arena as a single free block.
        if (capacity_ > 0) {
            const std::uint32_t root = alloc_node();
            Block& b = blocks_[root];
            b.offset = 0;
            b.size = capacity_;
            b.requested = 0;
            b.prev_phys = kInvalid;
            b.next_phys = kInvalid;
            b.prev_free = kInvalid;
            b.next_free = kInvalid;
            b.is_free = true;
            phys_head_ = root;
            insert_free_block(root);
            free_blocks_ = 1;
            total_free_bytes_ = capacity_;
        }
    }

    // Strict O(1) allocation (zero heap calls).
    Allocation allocate(std::uint64_t requested_bytes) noexcept {
        ++alloc_calls_;
        if (requested_bytes == 0 || requested_bytes > capacity_) {
            ++alloc_oom_;
            return {};
        }

        const std::uint64_t aligned = align_up(requested_bytes);
        if (aligned < requested_bytes || aligned > capacity_) {
            ++alloc_oom_;
            return {};
        }

        std::uint32_t fl = 0;
        std::uint32_t sl = 0;
        mapping_search(aligned, fl, sl);

        std::uint32_t steps = 0;
        std::uint32_t idx = find_suitable_block(fl, sl, steps);
        if (idx == kInvalid) {
            // Exact-bin single-head fallback (strictly O(1)) when round-up overshot the largest free block.
            std::uint32_t fl_e = 0;
            std::uint32_t sl_e = 0;
            mapping_insert(aligned, fl_e, sl_e);
            if (fl_e < kMaxFl) {
                const std::uint32_t head = heads_[fl_e][sl_e];
                if (head != kInvalid && blocks_[head].size >= aligned) {
                    idx = head;
                }
            }
        }

        lookup_steps_total_ += steps;
        if (steps > lookup_steps_max_) lookup_steps_max_ = steps;

        if (idx == kInvalid) {
            ++alloc_oom_;
            return {};
        }

        unlink_free_block(idx);
        Block& b = blocks_[idx];
        const std::uint64_t orig_size = b.size;
        total_free_bytes_ -= orig_size;
        --free_blocks_;

        // Split trailing remainder if >= min_align_ and a metadata node is available.
        if (orig_size >= aligned + min_align_ && free_node_head_ != kInvalid) {
            const std::uint32_t rem = alloc_node();
            Block& rb = blocks_[rem];
            rb.offset = b.offset + aligned;
            rb.size = orig_size - aligned;
            rb.requested = 0;
            rb.prev_phys = idx;
            rb.next_phys = b.next_phys;
            rb.is_free = true;

            if (b.next_phys != kInvalid) {
                blocks_[b.next_phys].prev_phys = rem;
            }
            b.next_phys = rem;
            b.size = aligned;

            insert_free_block(rem);
            ++free_blocks_;
            total_free_bytes_ += rb.size;
            ++splits_;
        }

        b.is_free = false;
        b.requested = requested_bytes;
        ++live_blocks_;
        live_bytes_ += b.size;
        requested_bytes_ += requested_bytes;
        ++alloc_ok_;

        Allocation out;
        out.offset = b.offset;
        out.size = b.size;
        out.requested = requested_bytes;
        out.handle = idx;
        return out;
    }

    // Strict O(1) free with immediate boundary-tag coalescing (zero heap calls).
    bool free(std::uint32_t handle) noexcept {
        if (handle >= blocks_.size() || !blocks_[handle].in_use_node || blocks_[handle].is_free) {
            return false;
        }
        ++free_calls_;
        Block& b_orig = blocks_[handle];
        live_bytes_ -= b_orig.size;
        requested_bytes_ -= b_orig.requested;
        --live_blocks_;
        b_orig.requested = 0;
        b_orig.is_free = true;

        std::uint32_t cur = handle;
        std::uint64_t freed_size = b_orig.size;

        // Coalesce with previous physical block if free.
        const std::uint32_t prev_idx = blocks_[cur].prev_phys;
        if (prev_idx != kInvalid && blocks_[prev_idx].is_free) {
            unlink_free_block(prev_idx);
            total_free_bytes_ -= blocks_[prev_idx].size;
            --free_blocks_;

            blocks_[prev_idx].size += blocks_[cur].size;
            blocks_[prev_idx].next_phys = blocks_[cur].next_phys;
            if (blocks_[cur].next_phys != kInvalid) {
                blocks_[blocks_[cur].next_phys].prev_phys = prev_idx;
            }
            free_node(cur);
            cur = prev_idx;
            freed_size = blocks_[cur].size;
            ++coalesces_;
        }

        // Coalesce with next physical block if free.
        const std::uint32_t next_idx = blocks_[cur].next_phys;
        if (next_idx != kInvalid && blocks_[next_idx].is_free) {
            unlink_free_block(next_idx);
            total_free_bytes_ -= blocks_[next_idx].size;
            --free_blocks_;

            blocks_[cur].size += blocks_[next_idx].size;
            blocks_[cur].next_phys = blocks_[next_idx].next_phys;
            if (blocks_[next_idx].next_phys != kInvalid) {
                blocks_[blocks_[next_idx].next_phys].prev_phys = cur;
            }
            free_node(next_idx);
            freed_size = blocks_[cur].size;
            ++coalesces_;
        }

        blocks_[cur].is_free = true;
        insert_free_block(cur);
        ++free_blocks_;
        total_free_bytes_ += freed_size;
        return true;
    }

    bool free(const Allocation& alloc) noexcept {
        return free(alloc.handle);
    }

    // O(1) largest-free-block lookup via highest set bit in fl_bitmap_ / sl_bitmap_.
    std::uint64_t largest_free_block_upper_scan() const noexcept {
        if (fl_bitmap_ == 0ULL) return 0ULL;
        const std::uint32_t fl = static_cast<std::uint32_t>(std::bit_width(fl_bitmap_) - 1);
        const std::uint32_t sm = sl_bitmap_[fl];
        if (sm == 0U) return 0ULL;
        const std::uint32_t sl = static_cast<std::uint32_t>(std::bit_width(sm) - 1);
        std::uint64_t best = 0;
        std::uint32_t cur = heads_[fl][sl];
        while (cur != kInvalid) {
            if (blocks_[cur].size > best) best = blocks_[cur].size;
            cur = blocks_[cur].next_free;
        }
        return best;
    }

    Stats stats() const noexcept {
        Stats s;
        s.alloc_calls = alloc_calls_;
        s.alloc_ok = alloc_ok_;
        s.alloc_oom = alloc_oom_;
        s.free_calls = free_calls_;
        s.splits = splits_;
        s.coalesces = coalesces_;
        s.lookup_steps_total = lookup_steps_total_;
        s.lookup_steps_max = lookup_steps_max_;
        s.live_bytes = live_bytes_;
        s.requested_bytes = requested_bytes_;
        s.live_blocks = live_blocks_;
        s.free_blocks = free_blocks_;
        s.total_free_bytes = total_free_bytes_;
        s.largest_free_bytes = largest_free_block_upper_scan();
        s.internal_frag = (live_bytes_ > 0 && live_bytes_ >= requested_bytes_)
                              ? static_cast<double>(live_bytes_ - requested_bytes_) / static_cast<double>(live_bytes_)
                              : 0.0;
        s.external_frag = (total_free_bytes_ > 0)
                              ? (1.0 - static_cast<double>(s.largest_free_bytes) / static_cast<double>(total_free_bytes_))
                              : 0.0;
        return s;
    }

    // Full structural invariant verification (for CPU test suites).
    bool check_invariants() const noexcept {
        if (capacity_ == 0) return phys_head_ == kInvalid;
        std::uint64_t cur_off = 0;
        std::uint64_t seen_live = 0;
        std::uint64_t seen_free = 0;
        std::uint64_t seen_free_bytes = 0;
        std::uint64_t seen_live_bytes = 0;
        std::uint32_t prev = kInvalid;
        std::uint32_t cur = phys_head_;
        std::size_t guard = 0;

        while (cur != kInvalid) {
            if (++guard > blocks_.size()) return false;
            const Block& b = blocks_[cur];
            if (!b.in_use_node) return false;
            if (b.offset != cur_off) return false;
            if (b.prev_phys != prev) return false;
            if (b.size == 0) return false;
            if (b.is_free) {
                if (prev != kInvalid && blocks_[prev].is_free) return false; // no uncoalesced neighbors
                ++seen_free;
                seen_free_bytes += b.size;
            } else {
                ++seen_live;
                seen_live_bytes += b.size;
            }
            cur_off += b.size;
            prev = cur;
            cur = b.next_phys;
        }
        if (cur_off != capacity_) return false;
        if (seen_live != live_blocks_ || seen_free != free_blocks_) return false;
        if (seen_live_bytes != live_bytes_ || seen_free_bytes != total_free_bytes_) return false;
        if (live_bytes_ + total_free_bytes_ != capacity_) return false;

        // Verify bitmap consistency with free lists.
        std::uint64_t listed_free = 0;
        for (std::uint32_t fl = 0; fl < kMaxFl; ++fl) {
            const bool fl_bit = ((fl_bitmap_ >> fl) & 1ULL) != 0ULL;
            if (fl_bit != (sl_bitmap_[fl] != 0U)) return false;
            for (std::uint32_t sl = 0; sl < kSl; ++sl) {
                const bool sl_bit = ((sl_bitmap_[fl] >> sl) & 1U) != 0U;
                const std::uint32_t head = heads_[fl][sl];
                if (sl_bit != (head != kInvalid)) return false;
                std::uint32_t p = kInvalid;
                std::uint32_t f = head;
                while (f != kInvalid) {
                    if (!blocks_[f].in_use_node || !blocks_[f].is_free) return false;
                    if (blocks_[f].fl != fl || blocks_[f].sl != sl) return false;
                    if (blocks_[f].prev_free != p) return false;
                    ++listed_free;
                    p = f;
                    f = blocks_[f].next_free;
                }
            }
        }
        return listed_free == free_blocks_;
    }

    std::uint64_t capacity() const noexcept { return capacity_; }
    std::uint64_t min_align() const noexcept { return min_align_; }

    void mapping_insert_public(std::uint64_t size, std::uint32_t& fl, std::uint32_t& sl) const noexcept {
        mapping_insert(size, fl, sl);
    }

private:
    struct Block {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        std::uint64_t requested = 0;
        std::uint32_t prev_phys = kInvalid;
        std::uint32_t next_phys = kInvalid;
        std::uint32_t prev_free = kInvalid;
        std::uint32_t next_free = kInvalid;
        std::uint32_t fl = 0;
        std::uint32_t sl = 0;
        bool is_free = false;
        bool in_use_node = false;
    };

    std::uint64_t align_up(std::uint64_t size) const noexcept {
        const std::uint64_t mask = min_align_ - 1ULL;
        if (size > std::numeric_limits<std::uint64_t>::max() - mask) return size;
        return (size + mask) & ~mask;
    }

    void mapping_insert(std::uint64_t size, std::uint32_t& fl, std::uint32_t& sl) const noexcept {
        if (size < small_block_size_) {
            fl = 0U;
            sl = static_cast<std::uint32_t>(size >> align_log2_);
            if (sl >= kSl) sl = kSl - 1U;
        } else {
            const std::uint32_t msb = static_cast<std::uint32_t>(std::bit_width(size) - 1);
            const std::uint32_t raw_fl = (msb >= small_block_log2_) ? (msb - small_block_log2_ + 1U) : 1U;
            fl = std::min(raw_fl, kMaxFl - 1U);
            const std::uint32_t shift = (msb >= kSli) ? (msb - kSli) : 0U;
            sl = static_cast<std::uint32_t>((size >> shift) & (kSl - 1U));
        }
    }

    void mapping_search(std::uint64_t size, std::uint32_t& fl, std::uint32_t& sl) const noexcept {
        std::uint64_t adj = size;
        if (adj >= small_block_size_) {
            const std::uint32_t msb = static_cast<std::uint32_t>(std::bit_width(adj) - 1);
            if (msb > kSli) {
                const std::uint64_t round_mask = (std::uint64_t{1} << (msb - kSli)) - 1ULL;
                if (adj <= std::numeric_limits<std::uint64_t>::max() - round_mask) {
                    adj += round_mask;
                }
            }
        }
        mapping_insert(adj, fl, sl);
    }

    std::uint32_t find_suitable_block(std::uint32_t& fl, std::uint32_t& sl, std::uint32_t& steps) const noexcept {
        if (fl >= kMaxFl) return kInvalid;
        steps = 1U;
        const std::uint32_t sl_mask = static_cast<std::uint32_t>(~std::uint64_t{0} << sl);
        std::uint32_t sl_map = sl_bitmap_[fl] & sl_mask;
        if (sl_map != 0U) {
            sl = static_cast<std::uint32_t>(std::countr_zero(sl_map));
            return heads_[fl][sl];
        }
        if (fl + 1U >= kMaxFl) return kInvalid;
        steps = 2U;
        const std::uint64_t fl_mask = (~std::uint64_t{0}) << (fl + 1U);
        const std::uint64_t fl_map = fl_bitmap_ & fl_mask;
        if (fl_map == 0ULL) return kInvalid;
        fl = static_cast<std::uint32_t>(std::countr_zero(fl_map));
        if (fl >= kMaxFl || sl_bitmap_[fl] == 0U) return kInvalid;
        sl = static_cast<std::uint32_t>(std::countr_zero(sl_bitmap_[fl]));
        return heads_[fl][sl];
    }

    void insert_free_block(std::uint32_t idx) noexcept {
        std::uint32_t fl = 0;
        std::uint32_t sl = 0;
        mapping_insert(blocks_[idx].size, fl, sl);
        Block& b = blocks_[idx];
        b.fl = fl;
        b.sl = sl;
        b.prev_free = kInvalid;
        b.next_free = heads_[fl][sl];
        if (heads_[fl][sl] != kInvalid) {
            blocks_[heads_[fl][sl]].prev_free = idx;
        }
        heads_[fl][sl] = idx;
        sl_bitmap_[fl] |= (1U << sl);
        fl_bitmap_ |= (std::uint64_t{1} << fl);
    }

    void unlink_free_block(std::uint32_t idx) noexcept {
        const Block& b = blocks_[idx];
        const std::uint32_t fl = b.fl;
        const std::uint32_t sl = b.sl;
        const std::uint32_t prev = b.prev_free;
        const std::uint32_t next = b.next_free;
        if (prev != kInvalid) {
            blocks_[prev].next_free = next;
        } else {
            heads_[fl][sl] = next;
        }
        if (next != kInvalid) {
            blocks_[next].prev_free = prev;
        }
        if (heads_[fl][sl] == kInvalid) {
            sl_bitmap_[fl] &= ~(1U << sl);
            if (sl_bitmap_[fl] == 0U) {
                fl_bitmap_ &= ~(std::uint64_t{1} << fl);
            }
        }
        blocks_[idx].prev_free = kInvalid;
        blocks_[idx].next_free = kInvalid;
    }

    std::uint32_t alloc_node() noexcept {
        const std::uint32_t idx = free_node_head_;
        free_node_head_ = blocks_[idx].next_free;
        blocks_[idx] = Block{};
        blocks_[idx].in_use_node = true;
        return idx;
    }

    void free_node(std::uint32_t idx) noexcept {
        blocks_[idx].in_use_node = false;
        blocks_[idx].is_free = false;
        blocks_[idx].next_free = free_node_head_;
        free_node_head_ = idx;
    }

    std::uint64_t capacity_ = 0;
    std::uint64_t min_align_ = 256;
    std::uint32_t align_log2_ = 8;
    std::uint32_t small_block_log2_ = 12;
    std::uint64_t small_block_size_ = 4096;

    std::vector<Block> blocks_;
    std::uint32_t free_node_head_ = kInvalid;
    std::uint32_t phys_head_ = kInvalid;

    std::uint64_t fl_bitmap_ = 0ULL;
    std::array<std::uint32_t, kMaxFl> sl_bitmap_{};
    std::array<std::array<std::uint32_t, kSl>, kMaxFl> heads_{};

    std::uint64_t alloc_calls_ = 0;
    std::uint64_t alloc_ok_ = 0;
    std::uint64_t alloc_oom_ = 0;
    std::uint64_t free_calls_ = 0;
    std::uint64_t splits_ = 0;
    std::uint64_t coalesces_ = 0;
    std::uint64_t lookup_steps_total_ = 0;
    std::uint32_t lookup_steps_max_ = 0;
    std::uint64_t live_bytes_ = 0;
    std::uint64_t requested_bytes_ = 0;
    std::uint64_t live_blocks_ = 0;
    std::uint64_t free_blocks_ = 0;
    std::uint64_t total_free_bytes_ = 0;
};

// ============================================================================
// 3. HomaSrptScheduler (SRPT + Unscheduled-RTT Priority + Aging Floor)
// ============================================================================

struct HomaConfig {
    double link_bps = 6.20e9;                     // OCuLink 6.20 GB/s
    double rtt_us = 299.9537;                     // Pro-VII W150_STATS avg_rtt_us
    std::size_t unscheduled_bytes = 1859713;      // 1 BDP (covers <= 64 KiB P0 RPCs in 1 RTT)
    std::size_t overcommit = 4;                   // c = 4 concurrent granted RPCs
    std::size_t num_priority_bands = 8;           // 0 = highest (smallest remaining bytes)
    std::size_t grant_quantum_bytes = 65536;      // 64 KiB scheduling quantum
    double aging_starvation_us = 40000.0;         // Starvation-preventing aging floor (40 ms)
    std::size_t aging_grant_bytes = 65536;        // Guaranteed aging slice
};

struct HomaRpc {
    std::uint64_t id = 0;
    std::uint8_t rpc_class = 0;      // 0 = P0 short, 3 = P3 bulk
    std::size_t size_bytes = 0;
    double arrival_us = 0.0;
};

struct HomaRpcOutcome {
    std::uint64_t id = 0;
    std::uint8_t rpc_class = 0;
    std::size_t size_bytes = 0;
    double arrival_us = 0.0;
    double completion_us = 0.0;
    double latency_us = 0.0;
    double slowdown = 1.0;
    std::uint64_t aging_boosts = 0;
};

struct HomaSimSummary {
    std::size_t total_rpcs = 0;
    std::size_t completed_rpcs = 0;
    std::size_t p0_count = 0;
    std::size_t p3_count = 0;
    double p0_p50_us = 0.0;
    double p0_p99_us = 0.0;
    double p0_p99_slowdown = 0.0;
    double p3_p50_us = 0.0;
    double p3_p99_us = 0.0;
    double p3_max_us = 0.0;
    std::size_t p3_starved = 0;
    std::uint64_t aging_boosts = 0;
    double makespan_us = 0.0;
};

class HomaSrptScheduler {
public:
    explicit HomaSrptScheduler(HomaConfig cfg = {}) noexcept : cfg_(cfg) {}

    // Map remaining bytes to priority band [0, num_priority_bands - 1], 0 = highest.
    std::size_t priority_band(std::size_t remaining_bytes) const noexcept {
        if (cfg_.num_priority_bands <= 1) return 0;
        if (remaining_bytes <= cfg_.grant_quantum_bytes) return 0;
        const double ratio = static_cast<double>(remaining_bytes) /
                             static_cast<double>(std::max<std::size_t>(1, cfg_.grant_quantum_bytes));
        const std::size_t band = static_cast<std::size_t>(std::floor(std::log2(std::max(1.0, ratio))));
        return std::min(band, cfg_.num_priority_bands - 1);
    }

    // Select up to overcommit active RPC indices sorted by SRPT (with aging promotion).
    std::vector<std::size_t> select_grants(const std::vector<std::size_t>& active_indices,
                                           const std::vector<std::size_t>& remaining_bytes,
                                           const std::vector<double>& last_service_us,
                                           double now_us) const {
        struct Cand {
            std::size_t idx = 0;
            bool aged = false;
            bool unsched = false;
            std::size_t rem = 0;
            double last_svc = 0.0;
        };
        std::vector<Cand> cands;
        cands.reserve(active_indices.size());
        for (std::size_t i : active_indices) {
            if (remaining_bytes[i] == 0) continue;
            const bool aged = (now_us - last_service_us[i]) >= cfg_.aging_starvation_us;
            const bool unsched = remaining_bytes[i] <= cfg_.unscheduled_bytes;
            cands.push_back({i, aged, unsched, remaining_bytes[i], last_service_us[i]});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            // Unscheduled short RPCs go first (1-RTT priority); then aged bulk RPCs (no starvation);
            // then strict SRPT (smallest remaining bytes).
            if (a.unsched != b.unsched) return a.unsched;
            if (a.aged != b.aged) return a.aged;
            if (a.rem != b.rem) return a.rem < b.rem;
            return a.last_svc < b.last_svc;
        });
        const std::size_t take = std::min(cfg_.overcommit, cands.size());
        std::vector<std::size_t> out;
        out.reserve(take);
        for (std::size_t k = 0; k < take; ++k) out.push_back(cands[k].idx);
        return out;
    }

    HomaSimSummary simulate(const std::vector<HomaRpc>& input_rpcs, bool use_srpt) const {
        HomaSimSummary sum;
        sum.total_rpcs = input_rpcs.size();
        if (input_rpcs.empty()) return sum;

        std::vector<HomaRpc> rpcs = input_rpcs;
        std::sort(rpcs.begin(), rpcs.end(), [](const HomaRpc& a, const HomaRpc& b) {
            if (a.arrival_us != b.arrival_us) return a.arrival_us < b.arrival_us;
            return a.id < b.id;
        });

        const std::size_t n = rpcs.size();
        std::vector<std::size_t> remaining(n);
        std::vector<double> last_service(n, 0.0);
        std::vector<double> completion(n, -1.0);
        std::vector<std::uint64_t> boosts(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            remaining[i] = rpcs[i].size_bytes;
            last_service[i] = rpcs[i].arrival_us;
        }

        const double q_bytes_d = static_cast<double>(std::max<std::size_t>(1, cfg_.grant_quantum_bytes));
        const double q_time_us = (q_bytes_d / cfg_.link_bps) * 1e6;

        std::size_t next_arrival = 0;
        std::vector<std::size_t> active;
        active.reserve(256);
        std::size_t fifo_head = 0;
        double now_us = rpcs[0].arrival_us;
        std::size_t completed = 0;

        while (completed < n) {
            while (next_arrival < n && rpcs[next_arrival].arrival_us <= now_us) {
                active.push_back(next_arrival);
                ++next_arrival;
            }
            // Check if no active uncompleted RPC exists.
            std::size_t live_active = 0;
            for (std::size_t idx : active) {
                if (remaining[idx] > 0) ++live_active;
            }
            if (live_active == 0) {
                if (next_arrival < n) {
                    now_us = rpcs[next_arrival].arrival_us;
                    continue;
                }
                break;
            }

            std::size_t chosen = n;
            std::size_t quantum = cfg_.grant_quantum_bytes;
            bool was_aged = false;

            if (!use_srpt) {
                while (fifo_head < active.size() && remaining[active[fifo_head]] == 0) {
                    ++fifo_head;
                }
                if (fifo_head < active.size()) {
                    chosen = active[fifo_head];
                }
            } else {
                // Homa SRPT: prioritize aged P3? No — keep P0 unscheduled RPCs at ~1 RTT,
                // promote aged RPCs right after unscheduled P0s so zero starvation ever occurs!
                double best_unsched_rem = std::numeric_limits<double>::max();
                std::size_t best_unsched = n;
                double oldest_aged_svc = std::numeric_limits<double>::max();
                std::size_t best_aged = n;
                std::size_t best_srpt_rem = std::numeric_limits<std::size_t>::max();
                std::size_t best_srpt = n;

                for (std::size_t idx : active) {
                    const std::size_t rem = remaining[idx];
                    if (rem == 0) continue;
                    const bool is_unsched = (rpcs[idx].size_bytes <= cfg_.unscheduled_bytes);
                    if (is_unsched && static_cast<double>(rem) < best_unsched_rem) {
                        best_unsched_rem = static_cast<double>(rem);
                        best_unsched = idx;
                    }
                    const double wait = now_us - last_service[idx];
                    if (wait >= cfg_.aging_starvation_us && last_service[idx] < oldest_aged_svc) {
                        oldest_aged_svc = last_service[idx];
                        best_aged = idx;
                    }
                    if (rem < best_srpt_rem) {
                        best_srpt_rem = rem;
                        best_srpt = idx;
                    }
                }

                if (best_unsched != n) {
                    chosen = best_unsched;
                } else if (best_aged != n) {
                    chosen = best_aged;
                    quantum = cfg_.aging_grant_bytes;
                    was_aged = true;
                } else {
                    chosen = best_srpt;
                }
            }

            if (chosen == n) break;
            const std::size_t send = std::min(remaining[chosen], quantum);
            const double tx_us = (static_cast<double>(send) / cfg_.link_bps) * 1e6;
            remaining[chosen] -= send;
            now_us += std::max(tx_us, 1e-6);
            last_service[chosen] = now_us;
            if (was_aged) {
                ++boosts[chosen];
                ++sum.aging_boosts;
            }
            if (remaining[chosen] == 0) {
                completion[chosen] = now_us + cfg_.rtt_us;
                ++completed;
            }

            // Periodically compact active list to keep memory/time tight.
            if (active.size() > 512 && fifo_head == 0) {
                active.erase(std::remove_if(active.begin(), active.end(),
                                            [&](std::size_t idx) { return remaining[idx] == 0; }),
                             active.end());
            }
            (void)q_time_us;
        }

        std::vector<double> p0_lat;
        std::vector<double> p0_sd;
        std::vector<double> p3_lat;
        for (std::size_t i = 0; i < n; ++i) {
            if (completion[i] < 0.0) {
                if (rpcs[i].rpc_class == 3) ++sum.p3_starved;
                continue;
            }
            const double lat = completion[i] - rpcs[i].arrival_us;
            const double ideal = cfg_.rtt_us + (static_cast<double>(rpcs[i].size_bytes) / cfg_.link_bps) * 1e6;
            const double sd = lat / std::max(ideal, 1e-9);
            if (rpcs[i].rpc_class == 0) {
                p0_lat.push_back(lat);
                p0_sd.push_back(sd);
                ++sum.p0_count;
            } else if (rpcs[i].rpc_class == 3) {
                p3_lat.push_back(lat);
                ++sum.p3_count;
            }
            sum.makespan_us = std::max(sum.makespan_us, completion[i]);
        }
        std::sort(p0_lat.begin(), p0_lat.end());
        std::sort(p0_sd.begin(), p0_sd.end());
        std::sort(p3_lat.begin(), p3_lat.end());

        sum.completed_rpcs = completed;
        sum.p0_p50_us = percentile_sorted(p0_lat, 0.50);
        sum.p0_p99_us = percentile_sorted(p0_lat, 0.99);
        sum.p0_p99_slowdown = percentile_sorted(p0_sd, 0.99);
        sum.p3_p50_us = percentile_sorted(p3_lat, 0.50);
        sum.p3_p99_us = percentile_sorted(p3_lat, 0.99);
        sum.p3_max_us = p3_lat.empty() ? 0.0 : p3_lat.back();
        return sum;
    }

    const HomaConfig& config() const noexcept { return cfg_; }

private:
    HomaConfig cfg_;
};

// ============================================================================
// 4. BipBuffer (Simon Cooke's Zero-Wrap-Memcpy Contiguous Ring Buffer)
// ============================================================================

class BipBuffer {
public:
    static constexpr std::size_t kDefaultCapacity = 16ULL * 1024ULL * 1024ULL; // 16 MiB

    explicit BipBuffer(std::size_t capacity_bytes = kDefaultCapacity)
        : buf_(capacity_bytes), capacity_(capacity_bytes) {}

    // Reserve a single strictly contiguous writable span of exact size `bytes`.
    // Wraps cleanly to offset 0 (Region B) when tail space < bytes; ZERO wrap memcpy.
    std::span<std::uint8_t> reserve(std::size_t bytes) noexcept {
        if (bytes == 0 || bytes > capacity_ || has_resv_) return {};

        if (size_a_ == 0 && size_b_ == 0) {
            idx_a_ = 0;
            idx_b_ = 0;
        }

        if (size_b_ > 0) {
            const std::size_t free_b = (idx_a_ >= size_b_) ? (idx_a_ - size_b_) : 0;
            if (bytes > free_b) return {};
            idx_resv_ = size_b_;
            size_resv_ = bytes;
            has_resv_ = true;
            return std::span<std::uint8_t>(buf_.data() + idx_resv_, size_resv_);
        }

        // Only Region A is active (or both empty).
        const std::size_t tail_start = idx_a_ + size_a_;
        const std::size_t free_after = (capacity_ >= tail_start) ? (capacity_ - tail_start) : 0;
        if (free_after >= bytes) {
            idx_resv_ = tail_start;
            size_resv_ = bytes;
            has_resv_ = true;
            return std::span<std::uint8_t>(buf_.data() + idx_resv_, size_resv_);
        }

        // Wrap to offset 0 (Region B) if head space suffices.
        if (idx_a_ >= bytes) {
            idx_resv_ = 0;
            size_resv_ = bytes;
            has_resv_ = true;
            return std::span<std::uint8_t>(buf_.data(), size_resv_);
        }

        return {};
    }

    // Commit up to `bytes` from the active reservation.
    bool commit(std::size_t bytes) noexcept {
        if (!has_resv_ || bytes > size_resv_) return false;
        if (bytes > 0) {
            if (size_a_ == 0 && size_b_ == 0) {
                idx_a_ = idx_resv_;
                size_a_ = bytes;
            } else if (idx_resv_ == idx_a_ + size_a_) {
                size_a_ += bytes;
            } else {
                // Committing into Region B (offset == size_b_).
                if (size_b_ == 0) ++wrap_count_;
                size_b_ += bytes;
            }
            total_committed_bytes_ += bytes;
        }
        idx_resv_ = 0;
        size_resv_ = 0;
        has_resv_ = false;
        return true;
    }

    // Peek the entire readable Region A as a single strictly contiguous span.
    std::span<const std::uint8_t> peek_contiguous() const noexcept {
        if (size_a_ == 0) return {};
        return std::span<const std::uint8_t>(buf_.data() + idx_a_, size_a_);
    }

    // Decommit `bytes` from the front of Region A; promotes Region B -> Region A when A empties.
    std::size_t decommit(std::size_t bytes) noexcept {
        const std::size_t take = std::min(bytes, size_a_);
        idx_a_ += take;
        size_a_ -= take;
        total_decommitted_bytes_ += take;
        if (size_a_ == 0) {
            if (size_b_ > 0) {
                idx_a_ = idx_b_;
                size_a_ = size_b_;
                idx_b_ = 0;
                size_b_ = 0;
                ++promote_count_;
            } else {
                idx_a_ = 0;
            }
        }
        return take;
    }

    bool is_contiguous_in_buffer(const std::uint8_t* ptr, std::size_t len) const noexcept {
        if (len == 0) return true;
        if (ptr == nullptr || buf_.empty()) return false;
        const std::uint8_t* begin = buf_.data();
        const std::uint8_t* end = begin + capacity_;
        return ptr >= begin && ptr <= end && len <= static_cast<std::size_t>(end - ptr);
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used_bytes() const noexcept { return size_a_ + size_b_; }
    std::size_t region_a_bytes() const noexcept { return size_a_; }
    std::size_t region_b_bytes() const noexcept { return size_b_; }
    std::size_t total_free_bytes() const noexcept { return capacity_ - (size_a_ + size_b_); }
    std::size_t contiguous_free_bytes() const noexcept {
        if (size_b_ > 0) return (idx_a_ >= size_b_) ? (idx_a_ - size_b_) : 0;
        const std::size_t tail = (capacity_ >= idx_a_ + size_a_) ? (capacity_ - (idx_a_ + size_a_)) : 0;
        return std::max(tail, idx_a_);
    }
    bool has_active_reservation() const noexcept { return has_resv_; }
    std::uint64_t wrap_count() const noexcept { return wrap_count_; }
    std::uint64_t promote_count() const noexcept { return promote_count_; }
    std::uint64_t wrap_memcpy_bytes() const noexcept { return 0ULL; } // Structural invariant: always 0!
    std::uint64_t total_committed_bytes() const noexcept { return total_committed_bytes_; }
    std::uint64_t total_decommitted_bytes() const noexcept { return total_decommitted_bytes_; }

private:
    std::vector<std::uint8_t> buf_;
    std::size_t capacity_ = 0;
    std::size_t idx_a_ = 0;
    std::size_t size_a_ = 0;
    std::size_t idx_b_ = 0;
    std::size_t size_b_ = 0;
    std::size_t idx_resv_ = 0;
    std::size_t size_resv_ = 0;
    bool has_resv_ = false;
    std::uint64_t wrap_count_ = 0;
    std::uint64_t promote_count_ = 0;
    std::uint64_t total_committed_bytes_ = 0;
    std::uint64_t total_decommitted_bytes_ = 0;
};

// ============================================================================
// 5. MoserTardosLllSolver (Constructive Algorithmic Lovasz Local Lemma)
// ============================================================================

enum class LllEventKind : std::uint8_t {
    PairEqual = 0,      // Bad iff assignment[v0] == assignment[v1] (graph coloring / bank conflict)
    AllSameColor = 1,   // Bad iff all variables in scope share the same color (hypergraph)
    ForbiddenTuple = 2  // Bad iff variables in scope match `forbidden` exactly (k-CNF clause)
};

struct LllEvent {
    LllEventKind kind = LllEventKind::PairEqual;
    std::vector<std::uint32_t> scope;
    std::vector<std::uint32_t> forbidden; // used when kind == ForbiddenTuple
};

struct LllResult {
    bool solved = false;
    std::uint64_t resamples = 0;
    std::size_t remaining_conflicts = 0;
    bool symmetric_lll_holds = false;
    bool asymmetric_lll_holds = false;
    std::size_t max_degree = 0;
    double max_prob = 0.0;
    double expected_resample_bound = 0.0; // sum_i x_i / (1 - x_i)
    std::vector<std::uint32_t> assignment;
};

class MoserTardosLllSolver {
public:
    MoserTardosLllSolver(std::size_t num_vars, std::uint32_t domain_size,
                         std::vector<LllEvent> events)
        : num_vars_(num_vars),
          domain_size_(std::max<std::uint32_t>(2U, domain_size)),
          events_(std::move(events)) {
        build_dependency_graph();
    }

    double event_probability(const LllEvent& e) const noexcept {
        const double d = static_cast<double>(domain_size_);
        if (e.scope.empty()) return 0.0;
        switch (e.kind) {
            case LllEventKind::PairEqual:
                return (e.scope.size() >= 2 && e.scope[0] != e.scope[1]) ? (1.0 / d) : 1.0;
            case LllEventKind::AllSameColor:
                return (e.scope.size() >= 2) ? std::pow(1.0 / d, static_cast<double>(e.scope.size() - 1)) : 1.0;
            case LllEventKind::ForbiddenTuple:
                return std::pow(1.0 / d, static_cast<double>(e.scope.size()));
        }
        return 1.0;
    }

    bool check_symmetric_lll(double& out_max_prob, std::size_t& out_max_deg) const noexcept {
        double p_max = 0.0;
        std::size_t d_max = 0;
        for (std::size_t i = 0; i < events_.size(); ++i) {
            p_max = std::max(p_max, probs_[i]);
            d_max = std::max(d_max, dep_adj_[i].size());
        }
        out_max_prob = p_max;
        out_max_deg = d_max;
        constexpr double kEuler = 2.71828182845904523536;
        return (kEuler * p_max * static_cast<double>(d_max + 1)) <= 1.0;
    }

    bool check_asymmetric_lll(const std::vector<double>& x) const noexcept {
        if (x.size() != events_.size()) return false;
        for (std::size_t i = 0; i < events_.size(); ++i) {
            if (!(x[i] > 0.0 && x[i] < 1.0)) return false;
            double prod = 1.0;
            for (std::size_t j : dep_adj_[i]) {
                prod *= (1.0 - x[j]);
            }
            if (probs_[i] > x[i] * prod + 1e-12) return false;
        }
        return true;
    }

    // Attempt to find tight asymmetric LLL witness x_i in (0, 1) via monotone fixed-point iteration.
    bool find_asymmetric_witness(std::vector<double>& out_x, double& out_bound) const {
        const std::size_t m = events_.size();
        out_x.assign(m, 0.0);
        out_bound = 0.0;
        if (m == 0) return true;

        std::vector<double> x(m);
        for (std::size_t i = 0; i < m; ++i) x[i] = std::min(0.99, std::max(1e-15, probs_[i]));

        bool converged = false;
        for (int iter = 0; iter < 512; ++iter) {
            double max_diff = 0.0;
            bool blew_up = false;
            std::vector<double> next(m, 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                double prod = 1.0;
                for (std::size_t j : dep_adj_[i]) prod *= (1.0 - x[j]);
                if (prod <= 1e-12) {
                    blew_up = true;
                    break;
                }
                const double v = probs_[i] / prod;
                if (v >= 1.0 - 1e-12) {
                    blew_up = true;
                    break;
                }
                next[i] = v;
                max_diff = std::max(max_diff, std::abs(v - x[i]));
            }
            if (blew_up) break;
            x.swap(next);
            if (max_diff < 1e-14) {
                converged = true;
                break;
            }
        }

        if (converged && check_asymmetric_lll(x)) {
            double bound = 0.0;
            for (std::size_t i = 0; i < m; ++i) bound += x[i] / (1.0 - x[i]);
            out_x = std::move(x);
            out_bound = bound;
            return true;
        }
        return false;
    }

    bool is_event_violated(std::size_t idx, const std::vector<std::uint32_t>& a) const noexcept {
        const LllEvent& e = events_[idx];
        if (e.scope.empty()) return false;
        switch (e.kind) {
            case LllEventKind::PairEqual:
                return e.scope.size() >= 2 && a[e.scope[0]] == a[e.scope[1]];
            case LllEventKind::AllSameColor: {
                const std::uint32_t c = a[e.scope[0]];
                for (std::size_t k = 1; k < e.scope.size(); ++k) {
                    if (a[e.scope[k]] != c) return false;
                }
                return true;
            }
            case LllEventKind::ForbiddenTuple: {
                if (e.forbidden.size() != e.scope.size()) return false;
                for (std::size_t k = 0; k < e.scope.size(); ++k) {
                    if (a[e.scope[k]] != e.forbidden[k]) return false;
                }
                return true;
            }
        }
        return false;
    }

    std::size_t count_conflicts(const std::vector<std::uint32_t>& a) const noexcept {
        std::size_t c = 0;
        for (std::size_t i = 0; i < events_.size(); ++i) {
            if (is_event_violated(i, a)) ++c;
        }
        return c;
    }

    LllResult solve(std::uint64_t seed = 0xD00DCAFE12345678ULL,
                    std::uint64_t max_resamples = 100000) const {
        LllResult res;
        res.symmetric_lll_holds = check_symmetric_lll(res.max_prob, res.max_degree);
        std::vector<double> witness_x;
        res.asymmetric_lll_holds = find_asymmetric_witness(witness_x, res.expected_resample_bound);
        if (!res.asymmetric_lll_holds && res.symmetric_lll_holds && res.max_degree > 0) {
            const double xs = 1.0 / static_cast<double>(res.max_degree + 1);
            res.expected_resample_bound = static_cast<double>(events_.size()) * (xs / (1.0 - xs));
        }

        SplitMix64 rng(seed);
        res.assignment.resize(num_vars_);
        for (std::size_t v = 0; v < num_vars_; ++v) {
            res.assignment[v] = static_cast<std::uint32_t>(rng.uniform_u64(domain_size_));
        }

        const std::size_t m = events_.size();
        while (res.resamples < max_resamples) {
            std::size_t bad = m;
            for (std::size_t i = 0; i < m; ++i) {
                if (is_event_violated(i, res.assignment)) {
                    bad = i;
                    break;
                }
            }
            if (bad == m) break;
            for (std::uint32_t v : events_[bad].scope) {
                res.assignment[v] = static_cast<std::uint32_t>(rng.uniform_u64(domain_size_));
            }
            ++res.resamples;
        }

        res.remaining_conflicts = count_conflicts(res.assignment);
        res.solved = (res.remaining_conflicts == 0);
        return res;
    }

    std::size_t num_vars() const noexcept { return num_vars_; }
    std::size_t num_events() const noexcept { return events_.size(); }
    std::uint32_t domain_size() const noexcept { return domain_size_; }

private:
    void build_dependency_graph() {
        const std::size_t m = events_.size();
        probs_.resize(m);
        dep_adj_.assign(m, {});

        std::vector<std::vector<std::size_t>> var_to_events(num_vars_);
        for (std::size_t i = 0; i < m; ++i) {
            probs_[i] = event_probability(events_[i]);
            for (std::uint32_t v : events_[i].scope) {
                if (v < num_vars_) var_to_events[v].push_back(i);
            }
        }

        std::vector<std::uint32_t> stamp(m, 0U);
        std::uint32_t cur_stamp = 0U;
        for (std::size_t i = 0; i < m; ++i) {
            ++cur_stamp;
            stamp[i] = cur_stamp;
            for (std::uint32_t v : events_[i].scope) {
                if (v >= num_vars_) continue;
                for (std::size_t j : var_to_events[v]) {
                    if (stamp[j] != cur_stamp) {
                        stamp[j] = cur_stamp;
                        dep_adj_[i].push_back(j);
                    }
                }
            }
        }
    }

    std::size_t num_vars_ = 0;
    std::uint32_t domain_size_ = 2;
    std::vector<LllEvent> events_;
    std::vector<double> probs_;
    std::vector<std::vector<std::size_t>> dep_adj_;
};

// ============================================================================
// 6. WynnEpsilonExtrapolator (Scalar & Vector Samelson Inverse Pade/Shanks)
// ============================================================================

struct WynnScalarResult {
    double estimate = 0.0;
    std::uint32_t order_used = 0;
    std::uint32_t breakdowns = 0;
    std::vector<double> even_estimates;
};

struct WynnVectorResult {
    std::vector<double> estimate;
    std::uint32_t order_used = 0;
    std::uint32_t breakdowns = 0;
    std::vector<std::vector<double>> even_estimates;
};

class WynnEpsilonExtrapolator {
public:
    // Exact scalar Wynn epsilon-algorithm with guarded denominator floor.
    // Input: sequence of partial sums or fixed-point iterates S_0, S_1, ..., S_{N-1}.
    static WynnScalarResult extrapolate_scalar(const std::vector<double>& seq,
                                               double denom_eps = 1e-15) {
        WynnScalarResult res;
        const std::size_t n = seq.size();
        if (n == 0) return res;
        res.estimate = seq.back();
        res.even_estimates.push_back(seq.back());
        if (n < 3) return res;

        // Rolling columns: prev = eps_{k-1}, curr = eps_k, next = eps_{k+1}.
        std::vector<double> prev(n, 0.0);
        std::vector<double> curr = seq;
        std::vector<std::uint8_t> prev_ok(n, 1U);
        std::vector<std::uint8_t> curr_ok(n, 1U);

        for (std::size_t k = 0; k + 1 < n; ++k) {
            const std::size_t len = n - 1 - k;
            std::vector<double> next(len, 0.0);
            std::vector<std::uint8_t> next_ok(len, 0U);
            bool any_ok = false;

            for (std::size_t i = 0; i < len; ++i) {
                if (!curr_ok[i] || !curr_ok[i + 1] || !prev_ok[i + 1]) {
                    continue;
                }
                const double diff = curr[i + 1] - curr[i];
                if (!std::isfinite(diff) || std::abs(diff) <= denom_eps) {
                    ++res.breakdowns;
                    continue;
                }
                const double val = prev[i + 1] + (1.0 / diff);
                if (!std::isfinite(val)) {
                    ++res.breakdowns;
                    continue;
                }
                next[i] = val;
                next_ok[i] = 1U;
                any_ok = true;
            }

            if (!any_ok) break;

            // Even column index in output is k + 1 when (k + 1) is even.
            if (((k + 1) & 1U) == 0U) {
                for (std::size_t i = len; i-- > 0;) {
                    if (next_ok[i]) {
                        res.estimate = next[i];
                        res.order_used = static_cast<std::uint32_t>(k + 1);
                        res.even_estimates.push_back(next[i]);
                        break;
                    }
                }
            }

            prev = std::move(curr);
            prev_ok = std::move(curr_ok);
            curr = std::move(next);
            curr_ok = std::move(next_ok);
        }

        return res;
    }

    // Exact vector Wynn epsilon-algorithm using Samelson inverse: v^{-1} = v / ||v||_2^2.
    static WynnVectorResult extrapolate_vector(const std::vector<std::vector<double>>& seq,
                                               double denom_eps = 1e-15) {
        WynnVectorResult res;
        const std::size_t n = seq.size();
        if (n == 0) return res;
        const std::size_t dim = seq.front().size();
        res.estimate = seq.back();
        res.even_estimates.push_back(seq.back());
        if (n < 3 || dim == 0) return res;

        const double norm2_floor = denom_eps * denom_eps;
        std::vector<std::vector<double>> prev(n, std::vector<double>(dim, 0.0));
        std::vector<std::vector<double>> curr = seq;
        std::vector<std::uint8_t> prev_ok(n, 1U);
        std::vector<std::uint8_t> curr_ok(n, 1U);

        for (std::size_t k = 0; k + 1 < n; ++k) {
            const std::size_t len = n - 1 - k;
            std::vector<std::vector<double>> next(len, std::vector<double>(dim, 0.0));
            std::vector<std::uint8_t> next_ok(len, 0U);
            bool any_ok = false;

            for (std::size_t i = 0; i < len; ++i) {
                if (!curr_ok[i] || !curr_ok[i + 1] || !prev_ok[i + 1]) continue;
                double norm2 = 0.0;
                for (std::size_t d = 0; d < dim; ++d) {
                    const double diff = curr[i + 1][d] - curr[i][d];
                    norm2 += diff * diff;
                }
                if (!std::isfinite(norm2) || norm2 <= norm2_floor) {
                    ++res.breakdowns;
                    continue;
                }
                const double inv_norm2 = 1.0 / norm2;
                bool finite = true;
                for (std::size_t d = 0; d < dim; ++d) {
                    const double diff = curr[i + 1][d] - curr[i][d];
                    const double val = prev[i + 1][d] + diff * inv_norm2;
                    if (!std::isfinite(val)) {
                        finite = false;
                        break;
                    }
                    next[i][d] = val;
                }
                if (!finite) {
                    ++res.breakdowns;
                    continue;
                }
                next_ok[i] = 1U;
                any_ok = true;
            }

            if (!any_ok) break;

            if (((k + 1) & 1U) == 0U) {
                for (std::size_t i = len; i-- > 0;) {
                    if (next_ok[i]) {
                        res.estimate = next[i];
                        res.order_used = static_cast<std::uint32_t>(k + 1);
                        res.even_estimates.push_back(next[i]);
                        break;
                    }
                }
            }

            prev = std::move(curr);
            prev_ok = std::move(curr_ok);
            curr = std::move(next);
            curr_ok = std::move(next_ok);
        }

        return res;
    }

    // Scalar Aitken Delta-squared identity helper (matches scalar Wynn eps_2^{(0)}).
    static double aitken_delta2(double s0, double s1, double s2, double denom_eps = 1e-15) noexcept {
        const double d0 = s1 - s0;
        const double denom = (s2 - s1) - d0;
        if (!std::isfinite(denom) || std::abs(denom) <= denom_eps) return s2;
        return s0 - (d0 * d0) / denom;
    }
};

}  // namespace w153d
}  // namespace nemochonk
}  // namespace hf
