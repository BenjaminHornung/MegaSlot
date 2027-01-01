#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace hf::nemochonk::w124 {

inline int slice_budget(const char* raw) noexcept {
    if (!raw) return 2048;
    int n = 0;
    const auto end = raw + std::strlen(raw);
    auto result = std::from_chars(raw, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 256 || n > 262144) return 2048;
    return n - n % 256;
}

struct Prefill {
    int total = 0;
    int cursor = 0;
    int restored = 0;
    int v4_tail = 0;   // W124-D: V4 full-tail tokens when turbo && !skip (e.g. 256), else 0
    bool turbo = false;
    bool skip = false;
    uint8_t phase = 0;
    bool think = false;
    int mtp_pos = -1, mtp_logical = 0, mtp_begin = 0;
    std::shared_ptr<std::vector<uint8_t>> aligned_state;

    int next_end(bool decoding, int budget) const noexcept {
        return decoding && budget > 0 ? cursor + std::min(total - cursor, budget) : total;
    }
    // W124-D: under turbo + V4 tail, checkpoint at the last 256-aligned boundary <= total - v4_tail
    // so zero full-V4 tail tokens contaminate cached blocks -> state is 100% invariant to total.
    int aligned() const noexcept {
        const int safe = (turbo && !skip && v4_tail > 0) ? std::max(0, total - v4_tail) : total;
        return safe - safe % 256;
    }
    // As in W122's separate aligned pass, [/INST] must not depend on an unhashed suffix.
    int64_t peek(const int64_t* ids, int next, bool cache) const noexcept {
        return next < total && !(cache && next == aligned()) ? ids[next] : -1;
    }
    // W124-D: omit `total` from cache_tag(); aligned() <= total - v4_tail guarantees pure k=1
    // prefix-bypass blocks independent of prompt length, enabling multi-turn B=4 cache hits.
    uint64_t cache_tag() const noexcept {
        return turbo ? (0x5731323400000000ULL | (uint64_t(skip) << 31)) : 0;
    }
};

inline constexpr bool skip_v4(bool none, bool persistent) { return none && !persistent; }

inline constexpr int prefix_limit(int total, bool v4, bool skip, bool compatible, int tail) {
    if (!v4 || skip) return total;
    return compatible && tail > 0 ? std::max(0, total - tail) : 0;
}

enum class Result { Cancelled, Yield, Complete };

inline Result advance(Prefill& p, bool decoding, int budget, auto cancelled, auto run, auto save) {
    if (cancelled()) return Result::Cancelled;
    const int end = p.next_end(decoding, budget);
    if (end > p.cursor) run(p.cursor, end);
    p.cursor = end;
    if (cancelled()) return Result::Cancelled;
    if (end < p.total) return Result::Yield;
    // W122 stores full blocks only. Never label post-tail GDP as the preceding block.
    if (p.aligned() > p.restored && (end == p.aligned() || p.aligned_state)) save();
    return Result::Complete;
}

struct Tier {
    bool hot, spilled;
    int stride, hot_cap, slot, gdp_slot;
    size_t offset;

    bool permits(int pos, int rows) const noexcept {
        return hot != spilled && slot >= 0 && gdp_slot == slot && stride > 0 &&
               offset == size_t(slot) * size_t(stride) && pos >= 0 && rows > 0 &&
               pos <= stride - rows && (!hot || stride == hot_cap) &&
               !(pos < hot_cap && rows > hot_cap - pos);
    }
};

enum class Reject { ok, mtp, resume, trunk, lora, stride, audit, scratch, alignment,
                    tail, short_range, tier, straddle, decensor_mode, count };
inline constexpr const char* reasons[] = {"ok", "mtp", "resume", "trunk", "lora", "stride",
    "audit", "scratch", "alignment", "tail", "short_range", "tier", "straddle", "decensor_mode"};
static_assert(std::size(reasons) == size_t(Reject::count));

inline constexpr bool prefill_lora(bool fixed, bool selected, bool suppressed) noexcept {
    return fixed || (selected && !suppressed);
}

// A wide call applies one decensor mode to every row. Leave transitions to eager chunks.
inline int stable_rows(const int64_t* ids, int rows, bool think, int64_t open, int64_t close) {
    const auto change = think ? close : open;
    if (change < 0) return rows;
    const int n = int(std::find(ids, ids + rows, change) - ids);
    return n - n % 256;
}

inline int wide_rows(Reject& reason, Tier tier, int pos, int end, int prefix_end,
                     int wide, int chunk, const int64_t* ids = nullptr, bool think = false,
                     int64_t open = -1, int64_t close = -1) noexcept {
    if (reason != Reject::ok) return 0;
    if (chunk < 256 || wide / chunk < 2) reason = Reject::scratch;
    else if (pos < 0 || pos % 256) reason = Reject::alignment;
    else if (prefix_end <= pos) reason = Reject::tail;
    if (reason != Reject::ok) return 0;
    const int n = std::min({4096, wide, end - pos, prefix_end - pos});
    int rows = n - n % 256;
    if (rows < 512) reason = Reject::short_range;
    else if (pos < tier.hot_cap && rows > tier.hot_cap - pos) reason = Reject::straddle;
    else if (!tier.permits(pos, rows)) reason = Reject::tier;
    else if (ids && (rows = stable_rows(ids, rows, think, open, close)) < 512)
        reason = Reject::decensor_mode;
    return reason == Reject::ok ? rows : 0;
}

// Non-MoE superbatch loop writes next_out1 (d_mixed_) at the end of off==0, then
// immediately overwrites d_mixed_ at the start of off==S (wr_read). Fusing the next
// block's chunk-0 read is therefore only safe when off==0 is the sole micro-batch
// (is_first && is_last, i.e. M_wide <= S), or when neither next_out aliases d_mixed_.
inline constexpr bool non_moe_sb_can_fuse_next_read(
    bool is_first, bool is_last,
    const void* next_r1, const void* next_out1,
    const void* next_out2, const void* mixed_buf) noexcept {
    if (!is_first || !next_r1 || !next_out1) return false;
    if (is_last) return true;
    return next_out1 != mixed_buf && next_out2 != mixed_buf;
}

struct Counters {
    std::atomic<uint64_t> chunks{}, tokens{}, fallbacks{}, slices{}, yields{};
    std::atomic<uint64_t> steps{}, verified{}, accepted{};
    std::array<std::atomic<uint64_t>, size_t(Reject::count)> rejects{};
    std::atomic<Reject> last{Reject::ok};

    void reject(Reject reason) noexcept {
        ++fallbacks;
        ++rejects[size_t(reason)];
        last.store(reason);
    }

    void verify(int drafted, int kept) noexcept {
        if (drafted <= 0) return;
        steps.fetch_add(1, std::memory_order_relaxed);
        verified.fetch_add(drafted, std::memory_order_relaxed);
        accepted.fetch_add(std::clamp(kept, 0, drafted), std::memory_order_relaxed);
    }
};
inline Counters stats;

} // namespace hf::nemochonk::w124
