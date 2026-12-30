#pragma once
// ============================================================================
// Native-Linux pack / I: exact token cache for chat segments (NEFON_PROMPT_CPU_CACHE_MIB=64)
//
// An agent client sends the whole conversation with every call, and the server tokenizes all of it again: at 230,000
// tokens that was two thirds of the CPU time between a request and the first GPU work. Everything but the last few
// messages is unchanged. Tokens of a segment depend on nothing but its text and the allow_special flag, so a lookup by
// the complete text returns exactly what the encoder would.
//
// Thread-safe, least recently used entries go first, limited by bytes. Pure C++.
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hf {

class SegmentTokenCache {
public:
    static constexpr size_t kMinText = 64; // tags and other short segments are cheap to encode

    struct Stats { uint64_t hits = 0, misses = 0, hit_bytes = 0, evicted = 0; size_t bytes = 0, entries = 0; };

    void set_limit(size_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_ = max_bytes;
        trim();
    }
    void set_max_msg_bytes(size_t max_msg_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_msg_bytes_ = max_msg_bytes;
    }
    size_t max_msg_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return max_msg_bytes_;
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        index_.clear();
        lru_.clear();
        bytes_ = 0;
    }
    // Appends the tokens of `text` to `out` and returns true if they are known.
    bool find(std::string_view text, bool special, std::vector<int64_t>& out) {
        if (text.size() < kMinText) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (max_ == 0) return false;
        const auto it = index_.find(Key{text, special});
        if (it == index_.end()) { ++stats_.misses; return false; }
        lru_.splice(lru_.begin(), lru_, it->second);
        const Entry& e = *it->second;
        out.insert(out.end(), e.ids.begin(), e.ids.end());
        ++stats_.hits;
        stats_.hit_bytes += text.size();
        return true;
    }
    void insert(std::string_view text, bool special, const int64_t* ids, size_t n) {
        if (text.size() < kMinText) return;
        const size_t cost = text.size() + n * sizeof(int32_t) + kOverhead;
        std::lock_guard<std::mutex> lk(mu_);
        if (max_ == 0 || cost > max_ || (max_msg_bytes_ > 0 && cost > max_msg_bytes_) ||
            index_.count(Key{text, special}) != 0) return;
        lru_.emplace_front();
        Entry& e = lru_.front();
        e.text.assign(text);
        e.special = special;
        e.ids.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < INT32_MIN || ids[i] > INT32_MAX) { lru_.pop_front(); return; }
            e.ids[i] = static_cast<int32_t>(ids[i]);
        }
        e.cost = cost;
        index_.emplace(Key{e.text, special}, lru_.begin()); // the key points into the list node, which never moves
        bytes_ += cost;
        trim();
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s = stats_;
        s.bytes = bytes_;
        s.entries = lru_.size();
        return s;
    }

private:
    static constexpr size_t kOverhead = 160; // list node, map node, string and vector headers
    struct Entry { std::string text; std::vector<int32_t> ids; size_t cost = 0; bool special = false; };
    struct Key {
        std::string_view text;
        bool special;
        bool operator==(const Key& o) const noexcept { return special == o.special && text == o.text; }
    };
    struct Hash {
        size_t operator()(const Key& k) const noexcept { return std::hash<std::string_view>{}(k.text) * 2 + (k.special ? 1 : 0); }
    };
    void trim() {
        while (bytes_ > max_ && !lru_.empty()) {
            const Entry& e = lru_.back();
            index_.erase(Key{e.text, e.special});
            bytes_ -= e.cost;
            ++stats_.evicted;
            lru_.pop_back();
        }
    }
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<Key, std::list<Entry>::iterator, Hash> index_;
    size_t max_ = 0, max_msg_bytes_ = 0, bytes_ = 0;
    Stats stats_;
};

} // namespace hf
