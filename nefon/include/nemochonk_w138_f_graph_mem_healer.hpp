#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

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

// ---- W138F fix: true SYSFS free-VRAM reader (RX 7900 XTX / 0x744c) ----
// Zero explicit heap allocations. Scans drm_root once (on first uncached call)
// to resolve the card whose device/vendor matches AMD 0x1002 / device 0x744c,
// caches the resolved mem_info_vram_{total,used} paths, then reads them on
// each call. Returns false when unavailable/unreadable (caller falls back to
// hipMemGetInfo). For tests, pass a non-null drm_root_override and the function
// bypasses the static cache so mock sysfs trees are honored.
namespace detail {

inline bool read_small_sysfs_u64(const char* path, uint64_t& out) noexcept {
    if (!path || !*path) return false;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[64];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    char* end = nullptr;
    const unsigned long long v = std::strtoull(buf, &end, 0);
    if (end == buf) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool read_small_sysfs_hex_u32(const char* path, uint32_t& out) noexcept {
    uint64_t v = 0;
    if (!read_small_sysfs_u64(path, v)) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

struct SysfsVramPaths {
    char total[320]{};
    char used[320]{};
    bool resolved = false;
    bool available = false;
};

inline bool resolve_sysfs_vram_paths(const char* drm_root,
                                     uint32_t vendor_id,
                                     uint32_t device_id,
                                     SysfsVramPaths& out) noexcept {
    out = SysfsVramPaths{};
    out.resolved = true;
    if (!drm_root || !*drm_root) return false;
    DIR* dir = ::opendir(drm_root);
    if (!dir) return false;
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        const char* name = ent->d_name;
        if (!name || std::strncmp(name, "card", 4) != 0) continue;
        // Skip "cardX-..." connector entries; we want "cardN" only.
        bool digits_only = true;
        for (const char* p = name + 4; *p; ++p) {
            if (*p < '0' || *p > '9') { digits_only = false; break; }
        }
        if (!digits_only) continue;
        char dev_path[320];
        char ven_path[320];
        const int nd = std::snprintf(dev_path, sizeof(dev_path), "%s/%s/device/device", drm_root, name);
        const int nv = std::snprintf(ven_path, sizeof(ven_path), "%s/%s/device/vendor", drm_root, name);
        if (nd < 0 || static_cast<size_t>(nd) >= sizeof(dev_path)) continue;
        if (nv < 0 || static_cast<size_t>(nv) >= sizeof(ven_path)) continue;
        uint32_t vid = 0, did = 0;
        if (!read_small_sysfs_hex_u32(ven_path, vid)) continue;
        if (!read_small_sysfs_hex_u32(dev_path, did)) continue;
        if (vid != vendor_id || did != device_id) continue;
        const int nt = std::snprintf(out.total, sizeof(out.total), "%s/%s/device/mem_info_vram_total", drm_root, name);
        const int nu = std::snprintf(out.used,  sizeof(out.used),  "%s/%s/device/mem_info_vram_used",  drm_root, name);
        if (nt < 0 || static_cast<size_t>(nt) >= sizeof(out.total) ||
            nu < 0 || static_cast<size_t>(nu) >= sizeof(out.used)) {
            out.total[0] = '\0';
            out.used[0] = '\0';
            continue;
        }
        // Validate readability now (fail-safe: if unreadable, report unavailable).
        uint64_t tv = 0, uv = 0;
        if (!read_small_sysfs_u64(out.total, tv) || !read_small_sysfs_u64(out.used, uv)) {
            out.total[0] = '\0';
            out.used[0] = '\0';
            out.available = false;
            ::closedir(dir);
            return false;
        }
        out.available = true;
        ::closedir(dir);
        return true;
    }
    ::closedir(dir);
    return false;
}

} // namespace detail

// Read sysfs VRAM free MiB from a specific drm root (e.g. /sys/class/drm or a /tmp mock).
// No static cache: intended for tests and for explicit-root calls.
[[nodiscard]] inline bool read_sysfs_vram_free_mib_from_root(const char* drm_root,
                                                             uint32_t vendor_id,
                                                             uint32_t device_id,
                                                             uint64_t& out_free_mib) noexcept {
    out_free_mib = 0;
    detail::SysfsVramPaths paths;
    if (!detail::resolve_sysfs_vram_paths(drm_root, vendor_id, device_id, paths)) return false;
    if (!paths.available) return false;
    uint64_t total = 0, used = 0;
    if (!detail::read_small_sysfs_u64(paths.total, total)) return false;
    if (!detail::read_small_sysfs_u64(paths.used, used)) return false;
    if (used > total) return false;
    out_free_mib = static_cast<uint64_t>((total - used) / (1024ull * 1024ull));
    return true;
}

// Read sysfs VRAM free MiB for AMD RX 7900 XTX (0x1002:0x744c).
// Caches resolved sysfs paths on first successful/attempted scan (zero per-step allocs).
// Returns false when unavailable/unreadable; caller must fall back to hipMemGetInfo.
[[nodiscard]] inline bool read_sysfs_vram_free_mib(uint64_t& out_free_mib) noexcept {
    out_free_mib = 0;
    static std::atomic<bool> s_resolved{false};
    static std::atomic<bool> s_available{false};
    static char s_total[320]{};
    static char s_used[320]{};
    // Simple one-time resolution. Benign race: at worst we resolve twice; paths are identical.
    if (!s_resolved.load(std::memory_order_acquire)) {
        detail::SysfsVramPaths paths;
        (void)detail::resolve_sysfs_vram_paths("/sys/class/drm", 0x1002u, 0x744cu, paths);
        if (paths.available) {
            std::memcpy(s_total, paths.total, sizeof(s_total));
            std::memcpy(s_used,  paths.used,  sizeof(s_used));
            s_available.store(true, std::memory_order_release);
        } else {
            s_available.store(false, std::memory_order_release);
        }
        s_resolved.store(true, std::memory_order_release);
    }
    if (!s_available.load(std::memory_order_acquire)) return false;
    uint64_t total = 0, used = 0;
    if (!detail::read_small_sysfs_u64(s_total, total)) return false;
    if (!detail::read_small_sysfs_u64(s_used, used)) return false;
    if (used > total) return false;
    out_free_mib = static_cast<uint64_t>((total - used) / (1024ull * 1024ull));
    return true;
}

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

[[nodiscard]] inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t s = a + b;
    return (s < a) ? static_cast<uint64_t>(~uint64_t{0}) : s;
}

[[nodiscard]] inline int clamp_seg8m_graph_cache_cap(int raw) noexcept {
    // 0 = legacy uncapped. >0 => clamp to [1, 4096] (defensive; bounds host/driver churn).
    if (raw <= 0) return 0;
    return std::clamp(raw, 1, 4096);
}

[[nodiscard]] inline uint64_t recovered_mib_between(uint64_t free_before_mib,
                                                    uint64_t free_after_mib) noexcept {
    // Only positive recovery counts; negative/zero deltas clamp to 0.
    return (free_after_mib > free_before_mib) ? (free_after_mib - free_before_mib) : 0;
}

struct GraphMemHealerConfig {
    int trim_interval = kDefaultGraphMemTrimInterval;         // NEFON_B4_GRAPH_MEM_TRIM_INTERVAL
    int reset_min_free_mib = kDefaultGraphResetMinFreeMib; // NEFON_B4_GRAPH_RESET_MIN_FREE_MIB
    int check_steps = kDefaultGraphMemCheckSteps;             // NEFON_B4_GRAPH_MEM_CHECK_STEPS
};

struct GraphMemHealerStats {
    uint64_t trim_calls = 0;
    uint64_t low_vram_resets = 0;
    uint64_t last_free_mib = 0;        // effective free MiB used for decisions (min(hip,sysfs) when sysfs available)
    uint64_t last_hip_free_mib = 0;    // last hipMemGetInfo-reported free MiB (0 when not sampled)
    uint64_t last_sysfs_free_mib = 0;  // last kernel SYSFS-reported free MiB (0 when unavailable/not sampled)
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
    //
    // Wave-140C: `extra_signal_total` (default 0) adds optional bounded-cache
    // pressure signals (e.g. seg8m_graph_evictions / total_captures) to the
    // trim-delta basis. Default 0 preserves legacy bit-identical behavior.
    [[nodiscard]] GraphMemHealerDecision evaluate_post_sync_step(
        uint64_t eviction_total,
        bool stream_synced,
        bool stream_capturing,
        uint64_t extra_signal_total = 0) noexcept {
        GraphMemHealerDecision out{};
        if (!stream_synced || stream_capturing) {
            return out; // fail-closed: never trim/reset during capture or before sync
        }
        if (cfg_.trim_interval <= 0 && cfg_.reset_min_free_mib <= 0) {
            return out; // default OFF: bit-identical legacy, no state churn
        }

        // Periodic trim by global eviction/signal delta (W140C: extra_signal_total is additive).
        const uint64_t signal_total = saturating_add_u64(eviction_total, extra_signal_total);
        if (cfg_.trim_interval > 0) {
            const uint64_t delta = (signal_total >= last_trim_eviction_total_)
                ? (signal_total - last_trim_eviction_total_)
                : signal_total; // wrapped/renamed counter: fail-safe trigger
            if (delta >= static_cast<uint64_t>(cfg_.trim_interval)) {
                out.action = GraphMemHealerAction::Trim;
                last_trim_eviction_total_ = signal_total;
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
    //
    // W138F-fix: free_mib_sample is the EFFECTIVE free MiB used for the decision
    // (min(hip,sysfs) when sysfs is available). hip/sysfs breakdown is recorded
    // for /api/stats observability (defaults 0 for legacy callers).
    [[nodiscard]] GraphMemHealerDecision observe_free_vram(
        uint64_t free_mib_sample,
        uint64_t now_ms,
        bool stream_synced,
        bool stream_capturing,
        uint64_t eviction_total = 0,
        uint64_t hip_free_mib_sample = 0,
        uint64_t sysfs_free_mib_sample = 0,
        uint64_t extra_signal_total = 0) noexcept {
        GraphMemHealerDecision out{};
        stats_.last_free_mib = free_mib_sample;
        stats_.last_hip_free_mib = hip_free_mib_sample;
        stats_.last_sysfs_free_mib = sysfs_free_mib_sample;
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
        // Refresh eviction/signal baseline so a reset does not trigger an immediate
        // redundant eviction-interval trim on the next step (W140C: include extra_signal_total).
        last_trim_eviction_total_ = saturating_add_u64(eviction_total, extra_signal_total);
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
