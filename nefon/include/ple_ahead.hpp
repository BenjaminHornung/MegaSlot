#pragma once

#include "env_compat.hpp"

// PLE-AHEAD: overlap the next decode token's PLE (engram) row packing with the
// GPU work that finishes the current step. Opt-in: NEFON_PLE_AHEAD=1.
//
// Every M=1 step needs two host reads before it can launch its graph: the
// 4 KiB BF16 `embed_tokens` row and the 16 EXL3-4bpw n-gram rows of the pending
// token. Today the engine does both synchronously in the caller thread, right
// before the H2D, so the CPU gather sits on the critical path between two graph
// launches. The tokens of the *next* step are already known once verification
// accepts (the last emitted token is the next pending token), so a worker thread
// can do the packing while the engine still commits state, refreshes the MTP KV
// and runs the sampler.
//
// The engine binds the actual packer (HostHugePageDma::pack_m1_token_host); this
// class only owns the lookaside ring, the worker and the key matching. A request
// is consumed only on an exact 3-token key match, so a mispredicted token can
// never be handed to the model - the caller falls back to the synchronous pack.
//
// Header-only, type-free (raw host pointers, no CUDA types) so the CPU unit test
// tests/test_poly_batch_spec_moe.cpp exercises exactly this code.

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace hf::pleahead {

using PackFn = std::function<void(const int64_t hist3[3], void* embed_dst, void* ngram_dst)>;

struct Stats {
    uint64_t requests = 0;
    uint64_t packs    = 0;
    uint64_t hits     = 0;
    uint64_t misses   = 0;
    uint64_t dropped  = 0;
};

inline bool parse_flag(const char* value) noexcept {
    if (value == nullptr || *value == '\0') return false;
    const char c = *value;
    return !(c == '0' || c == 'n' || c == 'N' || c == 'f' || c == 'F');
}

inline bool enabled_from_env() noexcept {
    static const bool on = parse_flag(hf::env::get("NEFON_PLE_AHEAD"));
    return on;
}

class PleAheadWorker {
public:
    static constexpr int MAX_SLOTS = 4;

    PleAheadWorker() = default;
    ~PleAheadWorker() { stop(); }

    PleAheadWorker(const PleAheadWorker&) = delete;
    PleAheadWorker& operator=(const PleAheadWorker&) = delete;

    // Reserve the lookaside buffers and remember the packer. `embed_bytes` /
    // `ngram_bytes` are the exact sizes of one packed packet. With
    // `enabled == false` nothing is allocated and every call is a no-op.
    void configure(bool enabled, size_t embed_bytes, size_t ngram_bytes, int slots = 2) {
        stop();
        std::lock_guard<std::mutex> lk(mtx_);
        enabled_     = enabled;
        embed_bytes_ = embed_bytes;
        ngram_bytes_ = ngram_bytes;
        slots_       = (slots < 1) ? 1 : (slots > MAX_SLOTS ? MAX_SLOTS : slots);
        ring_.assign(static_cast<size_t>(slots_), Slot{});
        if (enabled_) {
            for (auto& s : ring_) {
                s.embed.assign(embed_bytes_, 0);
                s.ngram.assign(ngram_bytes_, 0);
            }
        }
        stats_ = Stats{};
    }

    void set_packer(PackFn fn) {
        std::lock_guard<std::mutex> lk(mtx_);
        pack_ = std::move(fn);
    }

    // Starts the worker thread. No thread is created when disabled, so the
    // opt-out costs a single branch per step.
    void start() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!enabled_ || thread_.joinable() || !pack_) return;
        stop_.store(false, std::memory_order_relaxed);
        thread_ = std::thread([this] { run_(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_relaxed);
            pending_valid_ = false;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        std::lock_guard<std::mutex> lk(mtx_);
        thread_done_ = true;
    }

    bool enabled() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return enabled_;
    }

    // Queues (or replaces) the single pending request. Latest request wins: the
    // engine only ever wants the next step, so a queue deeper than one is waste.
    bool request(const int64_t hist3[3]) {
        if (hist3 == nullptr) return false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!enabled_) return false;
            if (pending_valid_) ++stats_.dropped;
            std::memcpy(pending_, hist3, sizeof(pending_));
            pending_valid_ = true;
            ++stats_.requests;
        }
        cv_.notify_one();
        return true;
    }

    // Takes the prefetched packet when `hist3` matches exactly. On a hit the
    // buffers are copied into the caller's destinations (the engine keeps using
    // its own packet ring) and the entry is consumed.
    bool take(const int64_t hist3[3], void* embed_dst, size_t embed_bytes,
              void* ngram_dst, size_t ngram_bytes) {
        if (hist3 == nullptr || embed_dst == nullptr || ngram_dst == nullptr) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (!enabled_) return false;
        for (auto& s : ring_) {
            if (!s.ready) continue;
            if (s.key[0] != hist3[0] || s.key[1] != hist3[1] || s.key[2] != hist3[2]) continue;
            if (embed_bytes != s.embed.size() || ngram_bytes != s.ngram.size()) continue;
            std::memcpy(embed_dst, s.embed.data(), embed_bytes);
            std::memcpy(ngram_dst, s.ngram.data(), ngram_bytes);
            s.ready = false;
            ++stats_.hits;
            return true;
        }
        ++stats_.misses;
        return false;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

    // Test hook: packs synchronously on the calling thread (identical code path
    // the worker runs) so the CPU test can validate key matching without timing
    // assumptions.
    bool pump_once() {
        PackFn fn;
        int64_t key[3] = {};
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!enabled_ || !pending_valid_ || !pack_) return false;
            std::memcpy(key, pending_, sizeof(key));
            pending_valid_ = false;
            fn = pack_;
        }
        pack_into_(key, fn);
        return true;
    }

private:
    struct Slot {
        int64_t              key[3] = {0, 0, 0};
        std::vector<uint8_t> embed;
        std::vector<uint8_t> ngram;
        bool                 ready = false;
    };

    void pack_into_(const int64_t key[3], const PackFn& fn) {
        // Pick a free ring slot; the worker is the only writer.
        size_t idx = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (size_t i = 0; i < ring_.size(); ++i) {
                if (!ring_[i].ready) { idx = i; break; }
            }
        }
        Slot scratch;
        scratch.embed.assign(embed_bytes_, 0);
        scratch.ngram.assign(ngram_bytes_, 0);
        fn(key, scratch.embed.data(), scratch.ngram.data());
        {
            std::lock_guard<std::mutex> lk(mtx_);
            Slot& dst = ring_[idx];
            dst.key[0] = key[0];
            dst.key[1] = key[1];
            dst.key[2] = key[2];
            if (dst.embed.size() == scratch.embed.size()) std::memcpy(dst.embed.data(), scratch.embed.data(), scratch.embed.size());
            else dst.embed = std::move(scratch.embed);
            if (dst.ngram.size() == scratch.ngram.size()) std::memcpy(dst.ngram.data(), scratch.ngram.data(), scratch.ngram.size());
            else dst.ngram = std::move(scratch.ngram);
            dst.ready = true;
            ++stats_.packs;
        }
    }

    void run_() {
        for (;;) {
            int64_t key[3] = {};
            PackFn  fn;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this] {
                    return stop_.load(std::memory_order_relaxed) || (pending_valid_ && pack_);
                });
                if (stop_.load(std::memory_order_relaxed)) return;
                std::memcpy(key, pending_, sizeof(key));
                pending_valid_ = false;
                fn = pack_;
            }
            if (fn) pack_into_(key, fn);
        }
    }

    mutable std::mutex      mtx_;
    std::condition_variable cv_;
    std::thread             thread_;
    bool                    thread_done_ = false;
    std::atomic<bool>       stop_{false};
    bool                    enabled_     = false;
    size_t                  embed_bytes_ = 0;
    size_t                  ngram_bytes_ = 0;
    int                     slots_       = 0;
    bool                    pending_valid_ = false;
    int64_t                 pending_[3] = {0, 0, 0};
    std::vector<Slot>       ring_;
    PackFn                  pack_;
    Stats                   stats_{};
};

} // namespace hf::pleahead
