#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace hf::nemochonk::w124_idle {

// Snapshot before servicing slots. A resume, enqueue or stop between that
// snapshot and wait must not be lost, even if an old job is still pending.
class ProgressWake {
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> generation_{0};
public:
    uint64_t snapshot() const noexcept {
        return generation_.load(std::memory_order_acquire);
    }
    void notify() {
        {
            std::lock_guard lock(mu_);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool wait(uint64_t seen, const std::atomic<bool>& stop) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::milliseconds(2), [&] {
            return stop.load(std::memory_order_acquire) || snapshot() != seen;
        });
    }
};

// Only the relay owns these private counters. The public SHM rings never reset.
struct Relay {
    uint64_t submitted = 0, drained = 0, cached_head = 0;
    bool parked = false;

    unsigned delay_us(uint64_t idle_ns) const noexcept {
        if (submitted != drained || idle_ns < 200'000) return 0;
        if (idle_ns < 2'000'000) return 50;
        if (idle_ns < 10'000'000) return 500;
        if (idle_ns <= 50'000'000) return 2000;
        return 8000;
    }

    template<class StopAndJoin>
    bool park(StopAndJoin stop_and_join) {
        if (parked) return true;
        if (submitted != drained || !stop_and_join()) return false;
        submitted = drained = cached_head = 0;
        parked = true;
        return true;
    }

    template<class Restart>
    bool wake(Restart restart) {
        if (parked && !restart()) return false;
        parked = false;
        return true;
    }
};

// A shared futex, never FUTEX_PRIVATE. The producer exchanges even when
// unarmed so a later arm acquires the preceding ring publication.
inline void notify(uint32_t& word) noexcept {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    if (std::atomic_ref<uint32_t>(word).exchange(0, std::memory_order_acq_rel))
        ::syscall(SYS_futex, &word, FUTEX_WAKE, 1, nullptr, nullptr, 0);
#else
    (void)word;
#endif
}

template<class Ready>
void wait_rpc(uint32_t& word, unsigned us, Ready ready) noexcept {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    std::atomic_ref<uint32_t> armed(word);
    armed.exchange(1, std::memory_order_acq_rel);
    if (!ready()) {
        const timespec ts{0, static_cast<long>(us) * 1000};
        ::syscall(SYS_futex, &word, FUTEX_WAIT, 1, &ts, nullptr, 0);
    }
    armed.store(0, std::memory_order_release);
#else
    (void)word;
    if (!ready()) std::this_thread::sleep_for(std::chrono::microseconds(us));
#endif
}

} // namespace hf::nemochonk::w124_idle
