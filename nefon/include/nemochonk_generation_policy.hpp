#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>

#include "nemochonk_w110_b4_spec_revive.hpp"

namespace hf::nemochonk {

struct RuntimeLoRAState {
    bool loaded;
    int active_index;
    bool slot0;
    bool slot1;

    constexpr bool has_any_runtime_lora() const noexcept { return loaded || slot0 || slot1; }
    constexpr bool has_active_runtime_lora() const noexcept { return active_index != 0; }
    constexpr bool has_effective_runtime_lora() const noexcept {
        return slot0 || slot1 || has_active_runtime_lora();
    }
    constexpr bool is_effective_for_batch(bool lora_batch_active, bool in_v4_micro_m2 = false) const noexcept {
        return !in_v4_micro_m2 && (slot0 || slot1 || (loaded && lora_batch_active));
    }
};

// Bulk VRAM stage eligibility shared by NemoChonkEngine::mqa_vram_stage_eligible()
// and standalone CPU tests (0 B extra VRAM: stages visible K4V2 rows into idle d_scratch_bf16_).
inline constexpr bool mqa_vram_stage_eligible_policy(
    int env_val, bool kv_is_host, bool pageable_8m, int m_rows, bool sparse,
    bool have_stage, bool prefetch_active, bool capturing,
    size_t visible_end_rows, size_t row_bytes, size_t stage_cap_bytes,
    bool kv_native_pool = false, bool runtime_lora_active = false) noexcept {
    const bool pool_ok = !pageable_8m || kv_native_pool;
    const bool on = (env_val == 1) || (env_val < 0 && kv_is_host && pool_ok);
    if (!on || !kv_is_host || !pool_ok || m_rows < 16 || !sparse ||
        !have_stage || prefetch_active || capturing || runtime_lora_active) {
        return false;
    }
    if (row_bytes == 0 || visible_end_rows == 0) return false;
    return visible_end_rows <= stage_cap_bytes / row_bytes;
}

inline constexpr bool should_bypass_hetero_for_solo(
    bool bypass_enabled, size_t hetero_active, size_t hetero_pending, size_t in_flight_reqs) noexcept {
    return bypass_enabled && !hetero_active && !hetero_pending && in_flight_reqs <= 1;
}

// Wave-110 C: 1200..1500 us let the first of 4 staggered arrivals (~2-6 ms across parse +
// tokenization) time out into solo_bypass (live peak=3). Default 6000 us, cap 8000 us; an
// explicit NEFON_HETERO_SOLO_BYPASS_COALESCE_US=0 still disables the window.
inline constexpr int kMaxSoloBypassCoalesceUs = hf::nemochonk::w110c::kMaxSoloBypassCoalesceUs;
inline constexpr int kDefaultSoloBypassCoalesceUs = hf::nemochonk::w110c::kDefaultSoloBypassCoalesceUs;

class SoloBypassCoalescer {
public:
    explicit SoloBypassCoalescer(int window_us) : window_(window_us) {}

    bool enabled() const noexcept { return window_.count() > 0; }

    void request_arrived(std::atomic<size_t>& in_flight) {
        if (!enabled()) {
            ++in_flight;
            return;
        }
        {
            std::lock_guard lock(mutex_);
            ++in_flight;
            ++arrivals_;
        }
        cv_.notify_one();
    }

    bool remains_solo(const std::atomic<size_t>& in_flight) {
        if (!enabled()) return true;
        const auto deadline = std::chrono::steady_clock::now() + window_;
        std::unique_lock lock(mutex_);
        if (in_flight.load() > 1) return false;
        const size_t arrivals = arrivals_;
        // An HTTP request can finish validation and leave before the waiter runs.
        return !cv_.wait_until(lock, deadline, [this, arrivals] { return arrivals_ != arrivals; });
    }

private:
    const std::chrono::microseconds window_;
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t arrivals_ = 0;
};

struct GenerationRequestGuard {
    std::atomic<size_t>& count;
    explicit GenerationRequestGuard(std::atomic<size_t>& n) noexcept : count(n) { ++count; }
    GenerationRequestGuard(std::atomic<size_t>& n, SoloBypassCoalescer& coalescer) : count(n) {
        coalescer.request_arrived(count);
    }
    ~GenerationRequestGuard() { --count; }
    GenerationRequestGuard(const GenerationRequestGuard&) = delete;
    GenerationRequestGuard& operator=(const GenerationRequestGuard&) = delete;
};

} // namespace hf::nemochonk
