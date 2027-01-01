#pragma once

#include "prefix_hash.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace hf::nemochonk::w119b {

// Serialized blocks store all KV layers followed by all index layers.
inline bool same_block(std::span<const uint8_t> src, size_t b, size_t layers,
                       const uint8_t* kv_base, size_t kv_stride, size_t kv,
                       const uint8_t* idx_base, size_t idx_stride, size_t idx) noexcept {
    if (src.size() < layers * (kv + idx) || (b + 1) * kv > kv_stride ||
        (b + 1) * idx > idx_stride) return false;
    for (size_t l = 0; l < layers; ++l) {
        if (std::memcmp(src.data() + l * kv, kv_base + l * kv_stride + b * kv, kv) ||
            std::memcmp(src.data() + layers * kv + l * idx, idx_base + l * idx_stride + b * idx, idx))
            return false;
    }
    return true;
}

// One owner per slot. The engine thread stages token identities before final
// upload. Only the joined, acknowledged minimum over ALL layers grants reuse.
struct ResidentPrefix {
    static constexpr uint32_t block = 256;
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> hits{0}, saved{0}, fallbacks{0};

    void invalidate() noexcept { chain.clear(); }

    void clamp_to(uint32_t new_len) noexcept {
        if (!new_len || owner != 0) invalidate();
        else if (chain.size() > new_len / block) chain.resize(new_len / block);
    }

    // A logical lazy frontier is not an acknowledgement from the sidecar.
    template<class Client, class Rows>
    static bool ready_for_restore(Client& client, const Rows& rows) noexcept {
        return client.flush_lazy_truncates() && client.solo_prefix_ready(rows);
    }

    template<class ChainStep>
    void stage(uint32_t slot, uint64_t epoch, Hash128 seed,
               std::span<const int64_t> tokens, bool from_zero, ChainStep step) {
        if (!enabled) return;
        if (from_zero) {
            invalidate();
            owner = slot;
            generation = epoch;
            root = seed;
        } else if (chain.empty() || slot != owner || epoch != generation || root != seed) {
            invalidate();
            return;
        }
        while (chain.size() < tokens.size() / block) {
            const auto parent = chain.empty() ? seed : chain.back();
            chain.push_back(step(parent, tokens.data() + chain.size() * block, block));
        }
    }

    template<class SamePayload>
    uint32_t match(uint32_t slot, uint64_t epoch, std::span<const uint32_t> synced,
                   uint32_t common, std::span<const Hash128> restored, SamePayload same) const {
        if (!enabled || slot != owner || epoch != generation || synced.empty()) return 0;
        const auto limit = std::min(common, *std::min_element(synced.begin(), synced.end()));
        const auto n = std::min({chain.size(), restored.size(), size_t(limit / block)});
        size_t b = 0;
        while (b < n && chain[b] == restored[b]) {
            if (!same(b)) return 0; // same identity but different bytes => distrust the mirror
            ++b;
        }
        return uint32_t(b) * block;
    }

    bool available() const noexcept { return enabled && !chain.empty(); }

    void finish(uint32_t rows) noexcept {
        if (!enabled) return;
        if (!rows || rows % block || rows / block > chain.size()) {
            invalidate();
            fallbacks.fetch_add(1, std::memory_order_relaxed);
        } else {
            chain.resize(rows / block);
            hits.fetch_add(1, std::memory_order_relaxed);
            saved.fetch_add(rows, std::memory_order_relaxed);
        }
    }

private:
    uint32_t owner = 0;
    uint64_t generation = 0;
    Hash128 root{};
    std::vector<Hash128> chain;
};

} // namespace hf::nemochonk::w119b
