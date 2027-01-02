#pragma once

#include <algorithm>
#include <cstdint>

namespace hf::nemochonk::w138f {

// Wave-138-F (A): 24h+ Zero-VRAM-Drift Self-Healing for spilled B=4 HIP graph
// pool fragmentation (0 B extra VRAM, default OFF).
//
// Policy is pure C++20 / host-only / zero GPU allocs so the eviction/trim/reset
// decisions are fully unit-testable on CPU. The engine performs the actual
// hipDeviceGraphMemTrim(0) / graph-cache destroy only at a provably
// stream-synchronized, non-capturing point and only when this controller asks.

inline constexpr int kDefaultGraphMemTrimInterval = 0;      // 0 = OFF
inline constexpr int kDefaultGraphResetMinFreeMib = 0;      // 0 = OFF
inline constexpr int kDefaultGraphMemCheckSteps = 128;
inline constexpr uint64_t kGraphMemResetCooldownMs = 60ull * 1000ull;

[[nodiscard]] inline int clamp_graph_mem_trim_interval(int raw) noexcept {
    // 0 = OFF. >0 => clamp to [1, 1'000'000] (defensive; avoids absurd wrap logic).
    if (raw <= 0) return 0;
    return std::clamp(raw, 1, 1'000'000);
}

[[nodiscard]] inline int clamp_graph_mem_reset_min_free_mib(int raw) noexcept {
    // 0 = OFF. >0 => clamp to [1, 1'048'576] MiB (1 TiB upper bound, defensive).
    if (raw <= 0) return 0;
    return std::clamp(raw, 1, 1024 * 1024);
}

[[nodiscard]] inline int clamp_graph_mem_check_steps(int raw) noexcept {
    // Throttle knob: clamp to [1, 1'000'000]. Default is 128.
    if (raw <= 0) return kDefaultGraphMemCheckSteps;
    return std::clamp(raw, 1, 1'000'000);
}

struct GraphMemHealerConfig {
    int trim_interval = kDefaultGraphMemTrimInterval;         // NEFON_B4_GRAPH_MEM_TRIM_INTERVAL
    int reset_min_free_mib = kDefaultGraphResetMinFreeMib; // NEFON_B4_GRAPH_RESET_MIN_FREE_MIB
    int check_steps = kDefaultGraphMemCheckSteps;             // NEFON_B4_GRAPH_MEM_CHECK_STEPS
};

struct GraphMemHealerStats {
    uint64_t trim_calls = 0;
    uint64_t low_vram_resets = 0;
    uint64_t last_free_mib = 0;
};

enum class GraphMemHealerAction : uint8_t {
    None = 0,
    Trim = 1,          // hipDeviceGraphMemTrim(0) only
    ResetAndTrim = 2,  // destroy cached b4 spill graphs, then hipDeviceGraphMemTrim(0)
};

struct GraphMemHealerDecision {
    GraphMemHealerAction action = GraphMemHealerAction::None;
    bool need_free_mib_sample = false; // caller should query free VRAM and call observe_free_vram()
};

class GraphMemHealer {
public:
    GraphMemHealer() = default;
    explicit GraphMemHealer(const GraphMemHealerConfig& cfg) { configure(cfg); }

    void configure(const GraphMemHealerConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.trim_interval = clamp_graph_mem_trim_interval(cfg.trim_interval);
        cfg_.reset_min_free_mib = clamp_graph_mem_reset_min_free_mib(cfg.reset_min_free_mib);
        cfg_.check_steps = clamp_graph_mem_check_steps(cfg.check_steps);
    }

    [[nodiscard]] const GraphMemHealerConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const GraphMemHealerStats& stats() const noexcept { return stats_; }

    // Evaluate one post-sync, non-capturing engine step. `stream_synced` and
    // `stream_capturing` are explicit so callers/tests can prove the safety
    // preconditions; when not synced or capturing, this is a strict no-op.
    //
    // When the decision requests a free-VRAM sample (need_free_mib_sample=true),
    // the caller must query free VRAM and then call observe_free_vram(). This
    // keeps hipMemGetInfo out of the pure controller and throttles the query to
    // every check_steps post-sync steps.
    [[nodiscard]] GraphMemHealerDecision evaluate_post_sync_step(
        uint64_t eviction_total,
        bool stream_synced,
        bool stream_capturing) noexcept {
        GraphMemHealerDecision out{};
        if (!stream_synced || stream_capturing) {
            return out; // fail-closed: never trim/reset during capture or before sync
        }
        if (cfg_.trim_interval <= 0 && cfg_.reset_min_free_mib <= 0) {
            return out; // default OFF: bit-identical legacy, no state churn
        }

        // Periodic trim by global eviction delta.
        if (cfg_.trim_interval > 0) {
            const uint64_t delta = eviction_total - last_trim_eviction_total_;
            if (delta >= static_cast<uint64_t>(cfg_.trim_interval)) {
                out.action = GraphMemHealerAction::Trim;
                last_trim_eviction_total_ = eviction_total;
                ++stats_.trim_calls;
                eviction_trim_planned_ = true;
            } else {
                eviction_trim_planned_ = false;
            }
        } else {
            eviction_trim_planned_ = false;
        }

        // Throttled low-free-VRAM reset check.
        if (cfg_.reset_min_free_mib > 0) {
            ++steps_since_check_;
            if (steps_since_check_ >= static_cast<uint64_t>(cfg_.check_steps)) {
                steps_since_check_ = 0;
                out.need_free_mib_sample = true;
            }
        }
        return out;
    }

    // Apply a free-VRAM sample taken after evaluate_post_sync_step() requested it.
    // Returns ResetAndTrim when the low-VRAM reset condition is satisfied and the
    // cooldown has elapsed. The caller is responsible for destroying cached b4
    // spill graphs and then calling hipDeviceGraphMemTrim(0).
    //
    // If an eviction-triggered Trim was already planned by evaluate_post_sync_step(),
    // pass eviction_total so the reset can refresh the trim baseline and avoid a
    // redundant follow-up trim; the trim_calls counter is not double-incremented.
    [[nodiscard]] GraphMemHealerDecision observe_free_vram(
        uint64_t free_mib_sample,
        uint64_t now_ms,
        bool stream_synced,
        bool stream_capturing,
        uint64_t eviction_total = 0) noexcept {
        GraphMemHealerDecision out{};
        stats_.last_free_mib = free_mib_sample;
        if (!stream_synced || stream_capturing) {
            return out; // fail-closed
        }
        if (cfg_.reset_min_free_mib <= 0) {
            return out;
        }
        if (free_mib_sample >= static_cast<uint64_t>(cfg_.reset_min_free_mib)) {
            return out;
        }
        if (have_last_reset_ && now_ms >= last_reset_ms_) {
            const uint64_t elapsed = now_ms - last_reset_ms_;
            if (elapsed < kGraphMemResetCooldownMs) {
                return out; // cooldown anti-thrashing
            }
        }
        // Cooldown elapsed (or first reset). Request reset+trim.
        have_last_reset_ = true;
        last_reset_ms_ = now_ms;
        ++stats_.low_vram_resets;
        if (!eviction_trim_planned_) {
            ++stats_.trim_calls; // reset performs a trim
        }
        // Refresh eviction baseline so a reset does not trigger an immediate
        // redundant eviction-interval trim on the next step.
        last_trim_eviction_total_ = eviction_total;
        eviction_trim_planned_ = false;
        out.action = GraphMemHealerAction::ResetAndTrim;
        return out;
    }

    // Test/engine helper: force-reset the throttling step counter (does not
    // touch counters/telemetry). Not used by production paths.
    void reset_step_counter_for_test() noexcept { steps_since_check_ = 0; }

private:
    GraphMemHealerConfig cfg_{};
    GraphMemHealerStats stats_{};
    uint64_t last_trim_eviction_total_ = 0;
    uint64_t steps_since_check_ = 0;
    uint64_t last_reset_ms_ = 0;
    bool have_last_reset_ = false;
    bool eviction_trim_planned_ = false;
};

} // namespace hf::nemochonk::w138f
