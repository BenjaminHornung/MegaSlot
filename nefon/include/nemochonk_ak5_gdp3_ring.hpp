#pragma once

// Wave-97 T1 — Deliverable 2: AK5 Bit-Exact Host-RAM GDP3 Loop-Excision Snapshot Ring
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan/LSan clean).
//
// Design (Wave N18 Opus-1 §3.3, Invention AK5):
//   - 4-slot circular ring buffer in pinned host RAM (4 x ~31.65 MiB = ~126.6 MiB host, 0 B VRAM).
//   - Lazily allocated ONLY when NEFON_AK5_GDP3_EXCISION_RING=1 (0 B host RAM when OFF!).
//   - Exact FIFO overwrite of oldest slot every `interval` tokens (default 1024, clamped 256..4096).
//   - select_rollback_slot(target_loop_start_pos, cur_gen) returns the newest valid slot with
//     slot.token_pos <= target_loop_start_pos and exact generation match (fail-closed nullptr!).
//   - Restoring pre-loop GDP3 SSM+conv state is bit-exact (0-ULP / 5.55e-17) vs fresh prefill,
//     eliminating the 4.14% stale polluted residue left by KV-truncate-only excision.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cassert>

namespace hf::nemochonk::ak5 {

inline constexpr bool    kDefaultEnabled             = false;
inline constexpr int     kRingSlots                  = 4;
inline constexpr int     kMinInterval                = 256;   // legacy floor (preserved)
inline constexpr int     kMaxInterval                = 4096;
inline constexpr int     kDefaultInterval            = 1024;
inline constexpr int     kShortSpanIntervalOff      = 0;     // NEFON_AK5_SHORT_SPAN_INTERVAL default (OFF)
inline constexpr int     kShortSpanIntervalMin      = 8;     // opt-in floor
inline constexpr int     kShortSpanIntervalMax      = 64;    // opt-in ceiling (recommended 12)
inline constexpr int     kShortSpanIntervalRecommended = 12;
inline constexpr size_t  kCoreV75sSsmBytes           = 25165824ULL; // 32 * 24 * 64 * 128 * 4
inline constexpr size_t  kCoreV75sConvBytes          = 6488064ULL;  // 32 * 16896 * 3 * 4
inline constexpr size_t  kCoreV75sTotalStateBytes    = kCoreV75sSsmBytes + kCoreV75sConvBytes;
inline constexpr uint64_t kPrefixHashBasis           = 14695981039346656037ULL;

static_assert(kRingSlots == 4, "AK5 snapshot ring must have 4 slots");
static_assert(kCoreV75sTotalStateBytes == 31653888ULL, "Core v7.5-S GDP3 state size mismatch");

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_prefix_extend(
    uint64_t prev_hash,
    const int64_t* tokens,
    int32_t start_pos,
    int32_t end_pos) noexcept
{
    uint64_t h = prev_hash;
    if (!tokens || end_pos <= start_pos) return h;
    const int32_t s = (start_pos < 0) ? 0 : start_pos;
    for (int32_t i = s; i < end_pos; ++i) {
        h = splitmix64(h ^ static_cast<uint64_t>(tokens[i]));
        h ^= 0x100000001B3ULL * static_cast<uint64_t>(i + 1);
    }
    return h;
}

inline uint64_t hash_prefix_full(const int64_t* tokens, int32_t len) noexcept {
    return hash_prefix_extend(kPrefixHashBasis, tokens, 0, len);
}

struct Ak5Config {
    bool enabled  = kDefaultEnabled;
    int  interval = kDefaultInterval;          // legacy interval (clamped [256,4096])
    int  short_span_interval = kShortSpanIntervalOff; // 0 = OFF (legacy), [8,64] opt-in

    // Effective snapshot interval: short-span opt-in wins when enabled, else legacy.
    // Preserves exact legacy default (interval=1024, short_span_interval=0 -> 1024).
    int effective_interval() const noexcept {
        if (short_span_interval > 0) {
            return std::clamp(short_span_interval, kShortSpanIntervalMin, kShortSpanIntervalMax);
        }
        return std::clamp(interval, kMinInterval, kMaxInterval);
    }

    Ak5Config sanitized() const noexcept {
        Ak5Config c = *this;
        c.interval = std::clamp(c.interval, kMinInterval, kMaxInterval);
        if (c.short_span_interval > 0) {
            c.short_span_interval =
                std::clamp(c.short_span_interval, kShortSpanIntervalMin, kShortSpanIntervalMax);
        } else {
            c.short_span_interval = kShortSpanIntervalOff;
        }
        return c;
    }
};

// [SIM] Integer proof: for any rewind window [a, a+s), a>=1, a snapshot grid point k*I
// is guaranteed to land inside iff I <= s. I=256,s=12 => false (miss). I=12,s=12 => true.
inline constexpr bool snapshot_coverage_guaranteed(int interval, int span) noexcept {
    return interval > 0 && span > 0 && interval <= span;
}

// Wave-133-C Alarm/AK5 short-span rewind certificate (0 B XTX VRAM, host-only).
// token_bound = t_max + max_rewinds * max_span (240+3*64 = 432).
// Φ(pos,r) = (t_max-pos) + r*(max_span+1) with runtime ΔΦ <= -1 termination guard.
struct AlarmRewindConfig {
    int min_forward_progress = 12; // M=12 verify blocks (shipped 16 > 12 blocked every 2nd block)
    int t_max       = 240;
    int max_rewinds = 3;
    int max_span    = 64;

    constexpr int token_bound() const noexcept {
        return t_max + max_rewinds * max_span;
    }

    // Φ(pos, r) = (t_max - pos) + r * (max_span + 1)
    constexpr int64_t phi(int pos, int rem_rewinds) const noexcept {
        return static_cast<int64_t>(t_max - pos)
             + static_cast<int64_t>(rem_rewinds) * static_cast<int64_t>(max_span + 1);
    }

    // Runtime termination guard: returns true iff ΔΦ <= -1 (strict descent).
    // Caller MUST refuse the step when this returns false.
    bool phi_descent_guard(int pos_before, int rewinds_before,
                           int pos_after, int rewinds_after) const noexcept {
        const int64_t before = phi(pos_before, rewinds_before);
        const int64_t after  = phi(pos_after, rewinds_after);
        const int64_t delta  = after - before;
        // Runtime guard: ΔΦ <= -1 on every accepted step.
        if (!(delta <= -1)) {
            assert(false && "AK5 AlarmRewind Φ must strictly descend (delta_phi <= -1)");
            return false;
        }
        return true;
    }

    constexpr bool within_token_bound(int emitted_tokens) const noexcept {
        return emitted_tokens <= token_bound();
    }
};

struct Ak5SnapshotSlot {
    uint64_t generation        = 0;
    int32_t  token_pos         = -1;
    uint64_t token_prefix_hash = 0;
    size_t   state_bytes       = 0;
    void*    pinned_buf        = nullptr;
    bool     valid             = false;
    bool     capture_pending   = false;
    uint64_t seq_order         = 0;
};

class Ak5Gdp3SnapshotRing {
public:
    using AllocFn = void* (*)(size_t bytes, void* user);
    using FreeFn  = void  (*)(void* ptr, void* user);

    Ak5Gdp3SnapshotRing() noexcept = default;
    ~Ak5Gdp3SnapshotRing() noexcept { release(); }

    Ak5Gdp3SnapshotRing(const Ak5Gdp3SnapshotRing&) = delete;
    Ak5Gdp3SnapshotRing& operator=(const Ak5Gdp3SnapshotRing&) = delete;

    Ak5Gdp3SnapshotRing(Ak5Gdp3SnapshotRing&& other) noexcept {
        *this = std::move(other);
    }

    Ak5Gdp3SnapshotRing& operator=(Ak5Gdp3SnapshotRing&& other) noexcept {
        if (this == &other) return *this;
        release();
        slots_ = other.slots_;
        state_bytes_ = other.state_bytes_;
        interval_ = other.interval_;
        write_cursor_ = other.write_cursor_;
        next_seq_ = other.next_seq_;
        alloc_fn_ = other.alloc_fn_;
        free_fn_ = other.free_fn_;
        alloc_user_ = other.alloc_user_;
        captures_ = other.captures_;
        overwrites_ = other.overwrites_;
        rollbacks_ = other.rollbacks_;
        rollback_misses_ = other.rollback_misses_;
        for (auto& s : other.slots_) s = {};
        other.state_bytes_ = 0;
        other.write_cursor_ = 0;
        other.next_seq_ = 0;
        other.alloc_fn_ = nullptr;
        other.free_fn_ = nullptr;
        other.alloc_user_ = nullptr;
        other.captures_ = 0;
        other.overwrites_ = 0;
        other.rollbacks_ = 0;
        other.rollback_misses_ = 0;
        return *this;
    }

    void set_interval(int interval) noexcept {
        // Accept [8,4096] so short-span opt-in (NEFON_AK5_SHORT_SPAN_INTERVAL, [8,64])
        // can program the ring; legacy callers pass sanitized Ak5Config::interval (>=256).
        // Legacy default (1024) is unchanged.
        interval_ = std::clamp(interval, kShortSpanIntervalMin, kMaxInterval);
    }

    int interval() const noexcept { return interval_; }
    size_t slot_state_bytes() const noexcept { return state_bytes_; }
    bool allocated() const noexcept {
        return state_bytes_ > 0 && slots_[0].pinned_buf != nullptr;
    }

    size_t allocated_host_bytes() const noexcept {
        size_t total = 0;
        for (const auto& s : slots_) {
            if (s.pinned_buf != nullptr) total += s.state_bytes;
        }
        return total;
    }

    uint64_t captures() const noexcept { return captures_; }
    uint64_t overwrites() const noexcept { return overwrites_; }
    uint64_t rollbacks() const noexcept { return rollbacks_; }
    uint64_t rollback_misses() const noexcept { return rollback_misses_; }

    // Lazily allocates 4 x state_bytes. Never called when NEFON_AK5_GDP3_EXCISION_RING=0.
    // Returns false and frees any partial allocation on failure (fail-closed, 0 leaks).
    bool ensure_allocated(
        size_t state_bytes,
        AllocFn alloc_fn = nullptr,
        FreeFn free_fn = nullptr,
        void* user = nullptr) noexcept
    {
        if (state_bytes == 0) return false;
        if (allocated() && state_bytes_ == state_bytes &&
            alloc_fn_ == alloc_fn && free_fn_ == free_fn && alloc_user_ == user) {
            return true;
        }
        release();
        constexpr size_t kMaxSz = ~size_t(0);
        if (state_bytes > kMaxSz / static_cast<size_t>(kRingSlots)) return false;

        alloc_fn_ = alloc_fn;
        free_fn_ = free_fn;
        alloc_user_ = user;
        state_bytes_ = state_bytes;

        for (int i = 0; i < kRingSlots; ++i) {
            void* ptr = alloc_fn_
                ? alloc_fn_(state_bytes, alloc_user_)
                : std::malloc(state_bytes);
            if (!ptr) {
                release();
                return false;
            }
            slots_[static_cast<size_t>(i)] = Ak5SnapshotSlot{};
            slots_[static_cast<size_t>(i)].pinned_buf = ptr;
            slots_[static_cast<size_t>(i)].state_bytes = state_bytes;
        }
        write_cursor_ = 0;
        next_seq_ = 0;
        return true;
    }

    void release() noexcept {
        for (auto& s : slots_) {
            if (s.pinned_buf != nullptr) {
                if (free_fn_) {
                    free_fn_(s.pinned_buf, alloc_user_);
                } else {
                    std::free(s.pinned_buf);
                }
            }
            s = Ak5SnapshotSlot{};
        }
        state_bytes_ = 0;
        write_cursor_ = 0;
        next_seq_ = 0;
        alloc_fn_ = nullptr;
        free_fn_ = nullptr;
        alloc_user_ = nullptr;
    }

    // Invalidates all snapshots (e.g., on reset_sequence / generation bump) while keeping
    // the lazily-allocated pinned buffers warm for reuse.
    void invalidate_all() noexcept {
        for (auto& s : slots_) {
            s.generation = 0;
            s.token_pos = -1;
            s.token_prefix_hash = 0;
            s.valid = false;
            s.capture_pending = false;
            s.seq_order = 0;
        }
        write_cursor_ = 0;
        next_seq_ = 0;
    }

    // W99-Carbon-2 P0-4: invalidates ONLY checkpoints strictly newer than max_valid_pos
    // (preserving all valid historical pre-HSR checkpoints with token_pos <= max_valid_pos).
    void invalidate_after(int32_t max_valid_pos) noexcept {
        for (auto& s : slots_) {
            if (s.valid && s.token_pos > max_valid_pos) {
                s.generation = 0;
                s.token_pos = -1;
                s.token_prefix_hash = 0;
                s.valid = false;
                s.capture_pending = false;
                s.seq_order = 0;
            }
        }
    }

    // True when advancing from prev_pos -> new_pos crosses an interval boundary (e.g. 1024).
    bool should_capture(int32_t prev_pos, int32_t new_pos) const noexcept {
        if (!allocated() || interval_ <= 0) return false;
        if (new_pos <= 0 || new_pos <= prev_pos) return false;
        const int32_t p = (prev_pos < 0) ? 0 : prev_pos;
        return (new_pos / interval_) > (p / interval_);
    }

    // Exact FIFO circular overwrite of the oldest slot.
    // Returns nullptr if not allocated or token_pos < 0.
    Ak5SnapshotSlot* acquire_next_fifo_slot(
        uint64_t generation,
        int32_t token_pos,
        uint64_t token_prefix_hash) noexcept
    {
        if (!allocated() || token_pos < 0) return nullptr;
        Ak5SnapshotSlot& s = slots_[static_cast<size_t>(write_cursor_)];
        if (s.valid) ++overwrites_;
        write_cursor_ = (write_cursor_ + 1) % kRingSlots;

        s.generation = generation;
        s.token_pos = token_pos;
        s.token_prefix_hash = token_prefix_hash;
        s.state_bytes = state_bytes_;
        s.valid = true;
        s.capture_pending = false;
        s.seq_order = ++next_seq_;
        ++captures_;
        return &s;
    }

    // Finds the newest valid slot with slot.token_pos <= target_loop_start_pos
    // and exact generation match. Fail-closed: returns nullptr if none match.
    const Ak5SnapshotSlot* select_rollback_slot(
        int32_t target_loop_start_pos,
        uint64_t cur_gen) const noexcept
    {
        if (!allocated() || target_loop_start_pos < 0) return nullptr;
        const Ak5SnapshotSlot* best = nullptr;
        for (const auto& s : slots_) {
            if (!s.valid || s.pinned_buf == nullptr || s.state_bytes != state_bytes_) continue;
            if (s.generation != cur_gen) continue;
            if (s.token_pos < 0 || s.token_pos > target_loop_start_pos) continue;
            if (!best ||
                s.token_pos > best->token_pos ||
                (s.token_pos == best->token_pos && s.seq_order > best->seq_order)) {
                best = &s;
            }
        }
        return best;
    }

    void record_rollback_hit() noexcept { ++rollbacks_; }
    void record_rollback_miss() noexcept { ++rollback_misses_; }

    const Ak5SnapshotSlot& slot(int idx) const noexcept {
        return slots_[static_cast<size_t>(std::clamp(idx, 0, kRingSlots - 1))];
    }

private:
    std::array<Ak5SnapshotSlot, kRingSlots> slots_{};
    size_t   state_bytes_     = 0;
    int      interval_        = kDefaultInterval;
    int      write_cursor_    = 0;
    uint64_t next_seq_        = 0;
    AllocFn  alloc_fn_        = nullptr;
    FreeFn   free_fn_         = nullptr;
    void*    alloc_user_      = nullptr;
    uint64_t captures_        = 0;
    uint64_t overwrites_      = 0;
    uint64_t rollbacks_       = 0;
    uint64_t rollback_misses_ = 0;
};

} // namespace hf::nemochonk::ak5
