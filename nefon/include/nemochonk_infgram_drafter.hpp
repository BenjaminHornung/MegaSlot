#pragma once

// ============================================================================
// nemochonk_infgram_drafter.hpp — Paket #5 Problem 5
//
// Lock-free inf-Gram Suffix/Continuation Drafter + Lossless Fixed-Share(1/T)
// Speculative Verification Contracts A & B.
//
// Components:
//   1. ContinuationSlot (256 B, alignas(64)) & ContinuationPage (4096 B,
//      alignas(4096), 16 slots/page).
//   2. SplitMix64 context hashing across multi-scale k in {4, 8, 16, 32}.
//   3. Prefilter8: in-memory blocked 8-bit Bloom prefilter (zero false
//      negatives, O(1) single cache-line probe, >99% OOD rejection before I/O).
//   4. InfGramIndex: 2-tier base index (in-memory or 4 KiB-aligned disk file
//      with POSIX pread / portable Windows fallback) + lock-free RCU LSM-Delta
//      via std::atomic<std::shared_ptr<const DeltaSnapshot>> with file-ID
//      tombstones for incremental git-diff updates.
//   5. FixedShareMixer: Herbster-Warmuth Fixed-Share(alpha = 1/T) over K <= 5
//      experts with numerically stable log-space posterior updates:
//        - Contract A (fixed_share_enabled == false): exact Leviathan
//          speculative verification against p_LM (TVD(p_out, p_LM) == 0).
//        - Contract B (fixed_share_enabled == true): causal sequential M-step
//          Fixed-Share recursion across draft positions t+1..t+M BEFORE
//          speculative rejection sampling against p_mix_{t+m}
//          (TVD(p_out, p_mix) == 0 exact!), plus rollback_to_accepted(n) so
//          rejected draft positions never pollute mixer weights.
//
// Pure C++20, zero external dependencies beyond stdlib (POSIX pread behind
// #ifdef __unix__, portable fallback on Windows).
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __unix__
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {
namespace infgram {

// ----------------------------------------------------------------------------
// Constants & Packed 4 KiB Page Layout
// ----------------------------------------------------------------------------

inline constexpr uint32_t kPageBytes      = 4096;
inline constexpr uint32_t kSlotsPerPage   = 16;
inline constexpr uint32_t kSlotBytes      = 256;
inline constexpr uint32_t kMaxNextTokens  = 16;
inline constexpr uint32_t kMaxDraftTokens = 32;
inline constexpr std::array<uint32_t, 4> kScales = {4, 8, 16, 32};

// Exact 256-byte packed continuation slot (16 slots = exact 4096 B page).
struct alignas(64) ContinuationSlot {
    uint64_t key_hash;                       // 8 B: 64-bit SplitMix hash of (k, ctx[-k:])
    uint32_t total_count;                    // 4 B: total occurrences across corpus
    uint32_t file_id;                        // 4 B: primary source file id (tombstone key, >65535 files)
    uint32_t next_tok[kMaxNextTokens];       // 64 B: top-16 next tokens
    uint16_t next_cnt[kMaxNextTokens];       // 32 B: empirical counts for top-16 next tokens
    uint32_t draft_tok[kMaxDraftTokens];     // 128 B: up to 32 verbatim continuation tokens
    uint16_t draft_len;                      // 2 B: valid draft length <= 32
    uint16_t flags;                          // 2 B: metadata flags
    uint16_t scale_k;                        // 2 B: k in {4, 8, 16, 32}
    uint16_t reserved;                       // 2 B: reserved (0)
    uint32_t pad[2];                         // 8 B: pad to exact 256 B

    // Empirical probability for a specific next token within top-K.
    double empirical_prob(uint32_t tok) const noexcept {
        uint64_t denom = 0;
        uint64_t numer = 0;
        for (uint32_t i = 0; i < kMaxNextTokens; ++i) {
            if (next_cnt[i] == 0) break;
            denom += next_cnt[i];
            if (next_tok[i] == tok) numer = next_cnt[i];
        }
        return (denom > 0) ? (static_cast<double>(numer) / static_cast<double>(denom)) : 0.0;
    }

    // Returns number of populated top-K next-token entries.
    uint32_t num_next() const noexcept {
        uint32_t c = 0;
        for (uint32_t i = 0; i < kMaxNextTokens; ++i) {
            if (next_cnt[i] == 0) break;
            ++c;
        }
        return c;
    }

    // Exact field-wise equality helper (ignores padding).
    bool equals(const ContinuationSlot& o) const noexcept {
        if (key_hash != o.key_hash || total_count != o.total_count ||
            scale_k != o.scale_k || file_id != o.file_id ||
            draft_len != o.draft_len || flags != o.flags) {
            return false;
        }
        if (std::memcmp(next_tok, o.next_tok, sizeof(next_tok)) != 0) return false;
        if (std::memcmp(next_cnt, o.next_cnt, sizeof(next_cnt)) != 0) return false;
        if (std::memcmp(draft_tok, o.draft_tok, sizeof(draft_tok)) != 0) return false;
        return true;
    }
};
static_assert(sizeof(ContinuationSlot) == kSlotBytes, "ContinuationSlot must be exactly 256 bytes");

struct alignas(4096) ContinuationPage {
    ContinuationSlot slots[kSlotsPerPage];
};
static_assert(sizeof(ContinuationPage) == kPageBytes, "ContinuationPage must be exactly 4096 bytes");

// ----------------------------------------------------------------------------
// Deterministic SplitMix64 Context Hashing
// ----------------------------------------------------------------------------

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Hashes the k-gram ending at `pos` (i.e. toks[pos - k .. pos - 1]).
inline uint64_t hash_kgram(const uint32_t* toks, size_t pos, uint32_t k) noexcept {
    uint64_t h = splitmix64(static_cast<uint64_t>(k) * 0x517cc1b727220a95ULL);
    for (uint32_t i = 0; i < k; ++i) {
        h = splitmix64(h ^ (static_cast<uint64_t>(toks[pos - k + i]) +
                              0x9e3779b9ULL * static_cast<uint64_t>(i + 1)));
    }
    return h;
}

// ----------------------------------------------------------------------------
// In-Memory Blocked 8-bit Bloom Prefilter (O(1) single cache-line OOD reject)
// ----------------------------------------------------------------------------

class Prefilter8 {
public:
    static constexpr size_t kBlockBytes = 64;             // 1 cache line = 512 bits
    static constexpr size_t kBlockBits  = kBlockBytes * 8;

    void clear() noexcept {
        data_.clear();
        num_blocks_ = 0;
        block_mask_ = 0;
    }

    // Builds the filter using `bytes_per_key` bytes per key (default 2 B = 16 bits/key,
    // 5 intra-block hash probes -> ~0.18% FP rate -> >99.8% OOD rejection, 0% FN rate).
    void build(const std::vector<uint64_t>& keys, size_t bytes_per_key = 2) {
        if (keys.empty()) {
            clear();
            return;
        }
        const size_t min_bytes = std::max<size_t>(kBlockBytes, keys.size() * std::max<size_t>(1, bytes_per_key));
        size_t blocks = 1;
        while (blocks * kBlockBytes < min_bytes) {
            blocks <<= 1;
        }
        num_blocks_ = blocks;
        block_mask_ = blocks - 1;
        data_.assign(blocks * kBlockBytes, 0);

        for (uint64_t k : keys) {
            insert(k);
        }
    }

    void insert(uint64_t key) noexcept {
        if (num_blocks_ == 0) return;
        const uint64_t h1 = splitmix64(key);
        const uint64_t h2 = splitmix64(key ^ 0xd6e8feb86659fd93ULL);
        const uint64_t step = (h2 >> 17) | 1ULL;
        uint8_t* blk = data_.data() + (static_cast<size_t>(h1) & block_mask_) * kBlockBytes;
        for (uint32_t i = 0; i < 5; ++i) {
            const size_t bit = static_cast<size_t>((h2 + static_cast<uint64_t>(i) * step) & (kBlockBits - 1));
            blk[bit >> 3] = static_cast<uint8_t>(blk[bit >> 3] | static_cast<uint8_t>(1u << (bit & 7u)));
        }
    }

    bool may_contain(uint64_t key) const noexcept {
        if (num_blocks_ == 0) return false;
        const uint64_t h1 = splitmix64(key);
        const uint64_t h2 = splitmix64(key ^ 0xd6e8feb86659fd93ULL);
        const uint64_t step = (h2 >> 17) | 1ULL;
        const uint8_t* blk = data_.data() + (static_cast<size_t>(h1) & block_mask_) * kBlockBytes;
        for (uint32_t i = 0; i < 5; ++i) {
            const size_t bit = static_cast<size_t>((h2 + static_cast<uint64_t>(i) * step) & (kBlockBits - 1));
            if ((blk[bit >> 3] & static_cast<uint8_t>(1u << (bit & 7u))) == 0) {
                return false;
            }
        }
        return true;
    }

    size_t bytes() const noexcept { return data_.size(); }
    bool empty() const noexcept { return data_.empty(); }

private:
    std::vector<uint8_t> data_;
    size_t num_blocks_ = 0;
    size_t block_mask_ = 0;
};

// ----------------------------------------------------------------------------
// Immutable RCU LSM-Delta Snapshot
// ----------------------------------------------------------------------------

struct DeltaSnapshot {
    std::unordered_map<uint64_t, ContinuationSlot> map;
    std::unordered_set<uint32_t> tombstoned_files;
    uint64_t epoch = 0;

    // O(|diff|) incremental RCU overlay metadata (bounded chain depth).
    // When is_overlay == true, this node stores ONLY the keys inserted/updated
    // and the optional single tombstoned file_id introduced at `epoch`.
    // Walking `parent` newest-to-oldest gives exact latest-writer-wins lookup
    // without copying prior snapshot maps on every single-file edit.
    std::shared_ptr<const DeltaSnapshot> parent{};
    uint32_t overlay_tombstone_file = 0;
    bool has_overlay_tombstone = false;
    bool is_overlay = false;
    uint32_t chain_depth = 0;
    size_t total_delta_entries = 0;
};

// ----------------------------------------------------------------------------
// InfGramIndex: 2-Tier Base Index + Lock-Free RCU LSM-Delta
// ----------------------------------------------------------------------------

class InfGramIndex {
public:
    struct BuildOptions {
        uint32_t stride_k4  = 1;
        uint32_t stride_k8  = 1;
        uint32_t stride_k16 = 1;
        uint32_t stride_k32 = 1;
        size_t   filter_bytes_per_key = 2; // 16 bits/key blocked Bloom (~0.18% FP)
        bool     retain_in_memory = true;  // keep ContinuationPage copy for parity/RAM lookup
        size_t   min_freq_small_k = 1;     // min frequency filter for k in {4, 8}
    };

    InfGramIndex() = default;
    ~InfGramIndex() { close_disk(); }

    InfGramIndex(const InfGramIndex&) = delete;
    InfGramIndex& operator=(const InfGramIndex&) = delete;

    static constexpr uint32_t kMaxOverlayDepth = 64;

    // Builds the immutable base index from `(file_id, tokens)` pairs (uint32_t file_id).
    // Supports > 65,535 files (up to 4,294,967,295).
    // If `disk_path` is non-empty, writes exact 4 KiB-aligned ContinuationPages
    // and opens the file read-only for pread/seek lookups.
    // Returns build latency in milliseconds.
    double build(const std::vector<std::pair<uint32_t, std::vector<uint32_t>>>& files,
                 const std::string& disk_path = "") {
        return build(files, disk_path, BuildOptions{});
    }

    // Backward-compatible uint16_t overloads for existing callers (e.g. nemochonk_http_server.hpp).
    double build(const std::vector<std::pair<uint16_t, std::vector<uint32_t>>>& files,
                 const std::string& disk_path = "") {
        return build(files, disk_path, BuildOptions{});
    }

    double build(const std::vector<std::pair<uint16_t, std::vector<uint32_t>>>& files,
                 const std::string& disk_path,
                 const BuildOptions& opts) {
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> wide;
        wide.reserve(files.size());
        for (const auto& [fid, toks] : files) {
            wide.emplace_back(static_cast<uint32_t>(fid), toks);
        }
        return build(wide, disk_path, opts);
    }

    double build(const std::vector<std::pair<uint32_t, std::vector<uint32_t>>>& files,
                 const std::string& disk_path,
                 const BuildOptions& opts) {
        const auto t0 = std::chrono::steady_clock::now();
        close_disk();
        delta_.store(std::shared_ptr<const DeltaSnapshot>{}, std::memory_order_release);

        struct Accum {
            uint16_t scale_k = 0;
            uint32_t file_id = 0;
            uint32_t total   = 0;
            std::unordered_map<uint32_t, uint32_t> next_counts;
            std::vector<uint32_t> best_draft;
        };

        std::unordered_map<uint64_t, Accum> agg;
        size_t est_keys = 0;
        for (const auto& [fid, toks] : files) {
            (void)fid;
            est_keys += toks.size();
        }
        agg.reserve(std::min<size_t>(est_keys * 2 + 16, 2000000));

        const std::array<uint32_t, 4> strides = {
            std::max<uint32_t>(1, opts.stride_k4),
            std::max<uint32_t>(1, opts.stride_k8),
            std::max<uint32_t>(1, opts.stride_k16),
            std::max<uint32_t>(1, opts.stride_k32),
        };

        for (const auto& [fid, toks] : files) {
            const size_t n = toks.size();
            for (size_t si = 0; si < kScales.size(); ++si) {
                const uint32_t k = kScales[si];
                const uint32_t stride = strides[si];
                if (n <= k) continue;
                for (size_t pos = k; pos < n; pos += stride) {
                    const uint64_t h = hash_kgram(toks.data(), pos, k);
                    auto& a = agg[h];
                    if (a.total == 0) {
                        a.scale_k = static_cast<uint16_t>(k);
                        a.file_id = fid;
                        const size_t dlen = std::min<size_t>(kMaxDraftTokens, n - pos);
                        a.best_draft.assign(toks.begin() + static_cast<std::ptrdiff_t>(pos),
                                            toks.begin() + static_cast<std::ptrdiff_t>(pos + dlen));
                    }
                    ++a.total;
                    ++a.next_counts[toks[pos]];
                }
            }
        }

        std::vector<ContinuationSlot> slots;
        slots.reserve(agg.size());
        for (auto& [h, a] : agg) {
            if (a.scale_k <= 8 && a.total < opts.min_freq_small_k) continue;
            ContinuationSlot sl{};
            sl.key_hash    = h;
            sl.total_count = a.total;
            sl.scale_k     = a.scale_k;
            sl.file_id     = a.file_id;

            std::vector<std::pair<uint32_t, uint32_t>> nc(a.next_counts.begin(), a.next_counts.end());
            std::sort(nc.begin(), nc.end(), [](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second > y.second;
                return x.first < y.first;
            });
            const size_t m = std::min<size_t>(kMaxNextTokens, nc.size());
            for (size_t i = 0; i < m; ++i) {
                sl.next_tok[i] = nc[i].first;
                sl.next_cnt[i] = static_cast<uint16_t>(std::min<uint32_t>(65535u, nc[i].second));
            }
            sl.draft_len = static_cast<uint16_t>(std::min<size_t>(kMaxDraftTokens, a.best_draft.size()));
            for (uint16_t i = 0; i < sl.draft_len; ++i) {
                sl.draft_tok[i] = a.best_draft[i];
            }
            slots.push_back(sl);
        }

        std::sort(slots.begin(), slots.end(), [](const ContinuationSlot& a, const ContinuationSlot& b) {
            return a.key_hash < b.key_hash;
        });

        total_entries_ = slots.size();

        std::vector<uint64_t> all_keys;
        all_keys.reserve(slots.size());
        for (const auto& s : slots) all_keys.push_back(s.key_hash);
        prefilter_.build(all_keys, opts.filter_bytes_per_key);

        num_pages_ = static_cast<uint32_t>((slots.size() + kSlotsPerPage - 1) / kSlotsPerPage);
        page_max_hash_.assign(num_pages_, 0);
        in_memory_pages_.clear();
        if (opts.retain_in_memory || disk_path.empty()) {
            in_memory_pages_.resize(num_pages_);
        }

        const bool write_disk = !disk_path.empty();
        if (write_disk) {
            disk_path_ = disk_path;
        } else {
            disk_path_.clear();
        }

#ifdef __unix__
        int wfd = -1;
        if (write_disk) {
            wfd = ::open(disk_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (wfd < 0) {
                throw std::runtime_error("InfGramIndex: failed to open disk file for write: " + disk_path);
            }
        }
#else
        std::ofstream ofs;
        if (write_disk) {
            ofs.open(disk_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                throw std::runtime_error("InfGramIndex: failed to open disk file for write: " + disk_path);
            }
        }
#endif

        ContinuationPage tmp_page{};
        for (uint32_t p = 0; p < num_pages_; ++p) {
            ContinuationPage& pg = (opts.retain_in_memory || !write_disk) ? in_memory_pages_[p] : tmp_page;
            std::memset(&pg, 0, sizeof(pg));
            uint64_t last_h = 0;
            for (uint32_t j = 0; j < kSlotsPerPage; ++j) {
                const size_t idx = static_cast<size_t>(p) * kSlotsPerPage + j;
                if (idx < slots.size()) {
                    pg.slots[j] = slots[idx];
                    last_h = slots[idx].key_hash;
                } else {
                    pg.slots[j].key_hash = std::numeric_limits<uint64_t>::max();
                }
            }
            page_max_hash_[p] = last_h;

            if (write_disk) {
#ifdef __unix__
                const char* ptr = reinterpret_cast<const char*>(&pg);
                size_t rem = kPageBytes;
                while (rem > 0) {
                    const ssize_t wr = ::write(wfd, ptr, rem);
                    if (wr <= 0) {
                        ::close(wfd);
                        throw std::runtime_error("InfGramIndex: short write to disk file: " + disk_path);
                    }
                    ptr += wr;
                    rem -= static_cast<size_t>(wr);
                }
#else
                ofs.write(reinterpret_cast<const char*>(&pg), static_cast<std::streamsize>(kPageBytes));
                if (!ofs) {
                    throw std::runtime_error("InfGramIndex: write failed: " + disk_path);
                }
#endif
            }
        }

        if (write_disk) {
#ifdef __unix__
            ::close(wfd);
#else
            ofs.close();
#endif
            open_disk(disk_path);
        }

        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void open_disk(const std::string& disk_path) {
        close_disk();
        disk_path_ = disk_path;
#ifdef __unix__
        disk_fd_ = ::open(disk_path.c_str(), O_RDONLY);
        if (disk_fd_ < 0) {
            throw std::runtime_error("InfGramIndex: failed to open disk file for read: " + disk_path);
        }
#else
        std::lock_guard<std::mutex> lock(fallback_io_mu_);
        fallback_stream_.open(disk_path, std::ios::binary);
        if (!fallback_stream_) {
            throw std::runtime_error("InfGramIndex: failed to open disk file for read: " + disk_path);
        }
        disk_open_ = true;
#endif
    }

    void close_disk() noexcept {
#ifdef __unix__
        if (disk_fd_ >= 0) {
            ::close(disk_fd_);
            disk_fd_ = -1;
        }
#else
        std::lock_guard<std::mutex> lock(fallback_io_mu_);
        if (fallback_stream_.is_open()) {
            fallback_stream_.close();
        }
        disk_open_ = false;
#endif
    }

    bool has_disk_backing() const noexcept {
#ifdef __unix__
        return disk_fd_ >= 0;
#else
        return disk_open_;
#endif
    }

    // Flattens a DeltaSnapshot overlay chain into a single compacted root snapshot.
    // Walks newest-to-oldest, preserving latest-writer-wins semantics and exact
    // tombstone shadowing (zero resurrection).
    static std::shared_ptr<DeltaSnapshot> flatten_delta_snapshot(
        const std::shared_ptr<const DeltaSnapshot>& snap) {
        auto flat = std::make_shared<DeltaSnapshot>();
        if (!snap) return flat;

        flat->epoch = snap->epoch;
        flat->is_overlay = false;
        flat->chain_depth = 0;
        flat->parent.reset();
        flat->map.reserve(std::max<size_t>(16, snap->total_delta_entries));

        std::unordered_set<uint32_t> seen_tombs;
        const DeltaSnapshot* cur = snap.get();
        while (cur) {
            for (const auto& [h, slot] : cur->map) {
                if (seen_tombs.count(slot.file_id) != 0) continue;
                if (flat->map.find(h) == flat->map.end()) {
                    flat->map.emplace(h, slot);
                }
            }
            if (cur->has_overlay_tombstone) {
                seen_tombs.insert(cur->overlay_tombstone_file);
                flat->tombstoned_files.insert(cur->overlay_tombstone_file);
            }
            if (!cur->tombstoned_files.empty()) {
                for (uint32_t tf : cur->tombstoned_files) {
                    seen_tombs.insert(tf);
                    flat->tombstoned_files.insert(tf);
                }
            }
            cur = cur->parent.get();
        }
        flat->total_delta_entries = flat->map.size();
        return flat;
    }

    // O(|diff|) incremental RCU overlay helper:
    //   - Publishes an immutable overlay node containing ONLY `new_toks` k-grams
    //     and tombstoning `modified_file_id` (no full `old_snap->map` copy!).
    //   - Automatically flattens once `chain_depth >= kMaxOverlayDepth` to bound
    //     reader lookup depth and avoid deep destructor chains.
    // Returns update latency in milliseconds.
    double apply_delta_overlay_update(uint32_t modified_file_id,
                                      const std::vector<uint32_t>& new_toks,
                                      uint32_t stride = 1) {
        const auto t0 = std::chrono::steady_clock::now();
        stride = std::max<uint32_t>(1, stride);

        std::shared_ptr<const DeltaSnapshot> old_snap = delta_.load(std::memory_order_acquire);
        auto next_snap = std::make_shared<DeltaSnapshot>();

        if (old_snap && old_snap->chain_depth >= kMaxOverlayDepth) {
            old_snap = flatten_delta_snapshot(old_snap);
        }

        next_snap->epoch = old_snap ? (old_snap->epoch + 1) : 1;
        next_snap->parent = old_snap;
        next_snap->is_overlay = true;
        next_snap->has_overlay_tombstone = true;
        next_snap->overlay_tombstone_file = modified_file_id;
        next_snap->chain_depth = old_snap ? (old_snap->chain_depth + 1) : 1;

        const size_t n = new_toks.size();
        size_t est_keys = 0;
        for (uint32_t k : kScales) {
            if (n > k) est_keys += (n - k + stride - 1) / stride;
        }
        next_snap->map.reserve(std::max<size_t>(16, est_keys));

        for (uint32_t k : kScales) {
            if (n <= k) continue;
            for (size_t pos = k; pos < n; pos += stride) {
                const uint64_t h = hash_kgram(new_toks.data(), pos, k);
                auto& sl = next_snap->map[h];
                if (sl.total_count == 0) {
                    sl.key_hash  = h;
                    sl.scale_k   = static_cast<uint16_t>(k);
                    sl.file_id   = modified_file_id;
                    sl.draft_len = static_cast<uint16_t>(std::min<size_t>(kMaxDraftTokens, n - pos));
                    for (uint16_t i = 0; i < sl.draft_len; ++i) {
                        sl.draft_tok[i] = new_toks[pos + i];
                    }
                }
                ++sl.total_count;
                const uint32_t nxt = new_toks[pos];
                for (uint32_t j = 0; j < kMaxNextTokens; ++j) {
                    if (sl.next_cnt[j] == 0) {
                        sl.next_tok[j] = nxt;
                        sl.next_cnt[j] = 1;
                        break;
                    }
                    if (sl.next_tok[j] == nxt) {
                        if (sl.next_cnt[j] < 65535u) ++sl.next_cnt[j];
                        break;
                    }
                }
            }
        }

        next_snap->total_delta_entries =
            (old_snap ? old_snap->total_delta_entries : 0) + next_snap->map.size();

        delta_.store(std::move(next_snap), std::memory_order_release);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Lock-free incremental git-diff update (delegates to O(|diff|) RCU overlay).
    // Supports full uint32_t file_id (> 65,535 files).
    double apply_delta_update(uint32_t modified_file_id,
                              const std::vector<uint32_t>& new_toks,
                              uint32_t stride = 1) {
        return apply_delta_overlay_update(modified_file_id, new_toks, stride);
    }

    // O(1) incremental RCU tombstone overlay helper (zero full-map copy).
    void tombstone_file_overlay(uint32_t file_id) {
        std::shared_ptr<const DeltaSnapshot> old_snap = delta_.load(std::memory_order_acquire);
        if (old_snap && old_snap->chain_depth >= kMaxOverlayDepth) {
            old_snap = flatten_delta_snapshot(old_snap);
        }
        auto next_snap = std::make_shared<DeltaSnapshot>();
        next_snap->epoch = old_snap ? (old_snap->epoch + 1) : 1;
        next_snap->parent = old_snap;
        next_snap->is_overlay = true;
        next_snap->has_overlay_tombstone = true;
        next_snap->overlay_tombstone_file = file_id;
        next_snap->chain_depth = old_snap ? (old_snap->chain_depth + 1) : 1;
        next_snap->total_delta_entries = old_snap ? old_snap->total_delta_entries : 0;
        delta_.store(std::move(next_snap), std::memory_order_release);
    }

    // Tombstones a file ID without inserting replacement tokens (O(1) RCU overlay).
    void tombstone_file(uint32_t file_id) {
        tombstone_file_overlay(file_id);
    }

    // Explicitly flattens the live RCU overlay chain into a single compacted root snapshot.
    void compact_delta_overlays() {
        std::shared_ptr<const DeltaSnapshot> old_snap = delta_.load(std::memory_order_acquire);
        if (!old_snap || !old_snap->is_overlay) return;
        delta_.store(flatten_delta_snapshot(old_snap), std::memory_order_release);
    }

    // Longest-scale lookup (k = 32, 16, 8, 4). Zero locks on POSIX pread path.
    bool query_position(const uint32_t* ctx,
                        size_t len,
                        ContinuationSlot& out_slot,
                        int* out_disk_reads = nullptr,
                        bool force_in_memory = false) const {
        if (out_disk_reads) *out_disk_reads = 0;
        if (!ctx || len == 0) return false;

        const std::shared_ptr<const DeltaSnapshot> snap = delta_.load(std::memory_order_acquire);

        // Stack-resident tombstone shadow buffer for zero-allocation RCU overlay walks.
        // Holds at most kMaxOverlayDepth + 1 overlay tombstones (<= 260 bytes on stack).
        std::array<uint32_t, kMaxOverlayDepth + 2> overlay_tombs{};
        size_t num_overlay_tombs = 0;
        const DeltaSnapshot* root_snap = nullptr;
        bool overlay_tombs_overflow = false;

        if (snap) {
            const DeltaSnapshot* cur = snap.get();
            while (cur) {
                if (cur->has_overlay_tombstone) {
                    if (num_overlay_tombs < overlay_tombs.size()) {
                        overlay_tombs[num_overlay_tombs++] = cur->overlay_tombstone_file;
                    } else {
                        overlay_tombs_overflow = true;
                    }
                }
                if (!cur->parent) {
                    root_snap = cur;
                    break;
                }
                cur = cur->parent.get();
            }
        }

        auto is_tombstoned_in_chain = [&](uint32_t fid, const DeltaSnapshot* from_node) -> bool {
            // Fast check for overlay tombstones strictly newer than `from_node` (or all if null).
            const DeltaSnapshot* cur = snap.get();
            size_t idx = 0;
            while (cur && cur != from_node) {
                if (cur->has_overlay_tombstone && cur->overlay_tombstone_file == fid) {
                    return true;
                }
                if (!cur->tombstoned_files.empty() && cur->tombstoned_files.count(fid) != 0) {
                    return true;
                }
                cur = cur->parent.get();
                ++idx;
            }
            (void)idx;
            return false;
        };

        auto is_tombstoned_for_base = [&](uint32_t fid) -> bool {
            if (!snap) return false;
            if (!overlay_tombs_overflow) {
                for (size_t i = 0; i < num_overlay_tombs; ++i) {
                    if (overlay_tombs[i] == fid) return true;
                }
                if (root_snap && !root_snap->tombstoned_files.empty() &&
                    root_snap->tombstoned_files.count(fid) != 0) {
                    return true;
                }
                return false;
            }
            return is_tombstoned_in_chain(fid, nullptr);
        };

        for (int si = static_cast<int>(kScales.size()) - 1; si >= 0; --si) {
            const uint32_t k = kScales[static_cast<size_t>(si)];
            if (len < k) continue;
            const uint64_t h = hash_kgram(ctx, len, k);

            // 1) Lock-free RAM LSM-Delta overlay walk (newest-to-oldest).
            if (snap) {
                const DeltaSnapshot* cur = snap.get();
                // Track overlay tombstones seen strictly above `cur` (zero-alloc).
                std::array<uint32_t, kMaxOverlayDepth + 2> seen_above{};
                size_t num_above = 0;
                bool above_overflow = false;
                while (cur) {
                    const auto it = cur->map.find(h);
                    if (it != cur->map.end()) {
                        const uint32_t cand_fid = it->second.file_id;
                        bool shadowed = false;
                        if (!above_overflow) {
                            for (size_t i = 0; i < num_above; ++i) {
                                if (seen_above[i] == cand_fid) {
                                    shadowed = true;
                                    break;
                                }
                            }
                        } else {
                            shadowed = is_tombstoned_in_chain(cand_fid, cur);
                        }
                        if (!shadowed) {
                            out_slot = it->second;
                            return true;
                        }
                    }
                    if (cur->has_overlay_tombstone) {
                        if (num_above < seen_above.size()) {
                            seen_above[num_above++] = cur->overlay_tombstone_file;
                        } else {
                            above_overflow = true;
                        }
                    }
                    if (!cur->tombstoned_files.empty() && !cur->is_overlay) {
                        // Compacted root node: its own `tombstoned_files` apply only to base index.
                        break;
                    }
                    cur = cur->parent.get();
                }
            }

            // 2) O(1) in-memory Bloom prefilter (rejects >99% OOD queries with 0 I/O).
            if (!prefilter_.may_contain(h)) continue;

            // 3) Single-page separator lookup.
            if (page_max_hash_.empty()) continue;
            const auto it_p = std::lower_bound(page_max_hash_.begin(), page_max_hash_.end(), h);
            if (it_p == page_max_hash_.end()) continue;
            const uint32_t pid = static_cast<uint32_t>(it_p - page_max_hash_.begin());

            // 4) Load exact single 4 KiB page.
            ContinuationPage page_buf{};
            const ContinuationPage* pg = nullptr;
            if ((force_in_memory || !has_disk_backing()) && pid < in_memory_pages_.size()) {
                pg = &in_memory_pages_[pid];
            } else if (has_disk_backing()) {
                if (!read_page_from_disk(pid, page_buf)) continue;
                if (out_disk_reads) ++(*out_disk_reads);
                pg = &page_buf;
            } else {
                continue;
            }

            // 5) Binary search 16 sorted slots inside the 4 KiB page.
            int lo = 0;
            int hi = static_cast<int>(kSlotsPerPage) - 1;
            while (lo <= hi) {
                const int mid = lo + ((hi - lo) >> 1);
                const uint64_t mh = pg->slots[mid].key_hash;
                if (mh == h) {
                    if (is_tombstoned_for_base(pg->slots[mid].file_id)) {
                        break; // tombstoned file -> fall through to shorter scale / miss
                    }
                    out_slot = pg->slots[mid];
                    return true;
                }
                if (mh < h) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }
        return false;
    }

    uint32_t num_pages() const noexcept { return num_pages_; }
    uint64_t total_entries() const noexcept { return total_entries_; }
    size_t filter_bytes() const noexcept { return prefilter_.bytes(); }
    size_t separator_bytes() const noexcept { return page_max_hash_.size() * sizeof(uint64_t); }
    uint64_t delta_epoch() const noexcept {
        const auto snap = delta_.load(std::memory_order_acquire);
        return snap ? snap->epoch : 0;
    }
    uint32_t delta_chain_depth() const noexcept {
        const auto snap = delta_.load(std::memory_order_acquire);
        return snap ? snap->chain_depth : 0;
    }
    bool delta_is_overlay() const noexcept {
        const auto snap = delta_.load(std::memory_order_acquire);
        return snap ? snap->is_overlay : false;
    }

private:
    bool read_page_from_disk(uint32_t pid, ContinuationPage& out_page) const noexcept {
#ifdef __unix__
        char* dst = reinterpret_cast<char*>(&out_page);
        size_t rem = kPageBytes;
        off_t off = static_cast<off_t>(pid) * static_cast<off_t>(kPageBytes);
        while (rem > 0) {
            const ssize_t rd = ::pread(disk_fd_, dst, rem, off);
            if (rd <= 0) return false;
            dst += rd;
            off += static_cast<off_t>(rd);
            rem -= static_cast<size_t>(rd);
        }
        return true;
#else
        std::lock_guard<std::mutex> lock(fallback_io_mu_);
        if (!disk_open_) return false;
        fallback_stream_.clear();
        fallback_stream_.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(pid) * kPageBytes),
                               std::ios::beg);
        fallback_stream_.read(reinterpret_cast<char*>(&out_page), static_cast<std::streamsize>(kPageBytes));
        return fallback_stream_.gcount() == static_cast<std::streamsize>(kPageBytes);
#endif
    }

    Prefilter8 prefilter_;
    std::vector<uint64_t> page_max_hash_;
    std::vector<ContinuationPage> in_memory_pages_;
    std::string disk_path_;
    uint32_t num_pages_ = 0;
    uint64_t total_entries_ = 0;

    std::atomic<std::shared_ptr<const DeltaSnapshot>> delta_{};

#ifdef __unix__
    int disk_fd_ = -1;
#else
    mutable std::mutex fallback_io_mu_;
    mutable std::ifstream fallback_stream_;
    bool disk_open_ = false;
#endif
};

// ----------------------------------------------------------------------------
// FixedShareMixer: Herbster-Warmuth Fixed-Share(alpha = 1/T) + Spec Contracts
// ----------------------------------------------------------------------------
// Expert convention:
//   Expert 0 is always p_LM.
//   Experts 1..K-1 can be e.g. {FastMTP, InfGram_local, InfGram_repo, Session}.
//
// Contract A (fixed_share_enabled == false):
//   Target distribution is exact p_LM. Speculative rejection sampling verifies
//   against p_LM -> exact TVD(p_out, p_LM) == 0.
//
// Contract B (fixed_share_enabled == true):
//   Target distribution at draft position t+m is causal p_mix_{t+m} computed
//   using weights updated strictly from emitted/accepted prefix tokens
//   t..t+m-1. Calling begin_spec_round() + advance_spec_step(...) before/during
//   verification and rollback_to_accepted(accepted_count) afterward guarantees
//   exact TVD(p_out, p_mix) == 0 and zero weight pollution from rejected drafts.

class FixedShareMixer {
public:
    static constexpr size_t kMaxExperts = 5;
    static constexpr double kMinProb    = 1e-300;

    explicit FixedShareMixer(size_t num_experts = 5,
                             double horizon_T = 4096.0,
                             bool fixed_share_enabled = true)
        : num_experts_(std::clamp<size_t>(num_experts, 1, kMaxExperts)),
          alpha_(horizon_T > 0.0 ? std::clamp(1.0 / horizon_T, 0.0, 1.0) : 0.0),
          fixed_share_enabled_(fixed_share_enabled) {
        reset();
    }

    void reset() noexcept {
        w_.fill(0.0);
        const double u = 1.0 / static_cast<double>(num_experts_);
        for (size_t i = 0; i < num_experts_; ++i) {
            w_[i] = u;
        }
        spec_history_.clear();
    }

    void set_enabled(bool enabled) noexcept { fixed_share_enabled_ = enabled; }
    bool enabled() const noexcept { return fixed_share_enabled_; }
    size_t num_experts() const noexcept { return num_experts_; }
    double alpha() const noexcept { return alpha_; }
    const std::array<double, kMaxExperts>& weights() const noexcept { return w_; }

    // Predicts mixture distribution over `vocab_size`.
    // `expert_probs_matrix` is row-major [num_experts_][vocab_size].
    // Under Contract A (disabled), copies expert 0 (exact p_LM).
    // Under Contract B (enabled), computes exact sum_k w_[k] * p_k(v).
    void predict_mix(const double* expert_probs_matrix,
                     size_t vocab_size,
                     double* out_mix) const noexcept {
        if (!fixed_share_enabled_ || num_experts_ == 1) {
            std::copy(expert_probs_matrix, expert_probs_matrix + vocab_size, out_mix);
            return;
        }
        for (size_t v = 0; v < vocab_size; ++v) {
            double acc = 0.0;
            for (size_t k = 0; k < num_experts_; ++k) {
                acc += w_[k] * expert_probs_matrix[k * vocab_size + v];
            }
            out_mix[v] = acc;
        }
    }

    // Numerically stable log-space Herbster-Warmuth Fixed-Share(alpha) update.
    // `expert_probs_at_tok` holds K probabilities [p_0(tok), ..., p_{K-1}(tok)].
    // Returns the causal mixture probability assigned to `tok` before updating.
    double observe_token(size_t /*tok*/,
                         const double* expert_probs_at_tok,
                         bool save_snapshot = false) noexcept {
        double p_mix_tok = 0.0;
        for (size_t k = 0; k < num_experts_; ++k) {
            p_mix_tok += w_[k] * std::max(0.0, expert_probs_at_tok[k]);
        }

        if (save_snapshot) {
            spec_history_.push_back(w_);
        }

        if (num_experts_ == 1) {
            w_[0] = 1.0;
            return p_mix_tok;
        }

        // Log-space posterior update for numerical stability even when p_k ~ 1e-300.
        std::array<double, kMaxExperts> log_post{};
        double max_log = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < num_experts_; ++k) {
            const double wk = std::max(w_[k], kMinProb);
            const double pk = std::max(expert_probs_at_tok[k], kMinProb);
            const double lp = std::log(wk) + std::log(pk);
            log_post[k] = lp;
            if (lp > max_log) max_log = lp;
        }

        std::array<double, kMaxExperts> w_post{};
        double sum_exp = 0.0;
        for (size_t k = 0; k < num_experts_; ++k) {
            const double e = std::exp(log_post[k] - max_log);
            w_post[k] = e;
            sum_exp += e;
        }
        const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
        for (size_t k = 0; k < num_experts_; ++k) {
            w_post[k] *= inv_sum;
        }

        // Herbster-Warmuth Fixed-Share mixing step (exact mass conservation = 1.0).
        const double share_other = alpha_ / static_cast<double>(num_experts_ - 1);
        double w_sum = 0.0;
        for (size_t k = 0; k < num_experts_; ++k) {
            const double wn = (1.0 - alpha_) * w_post[k] + share_other * (1.0 - w_post[k]);
            w_[k] = wn;
            w_sum += wn;
        }
        if (w_sum > 0.0) {
            const double inv_w = 1.0 / w_sum;
            for (size_t k = 0; k < num_experts_; ++k) {
                w_[k] *= inv_w;
            }
        }
        return p_mix_tok;
    }

    double observe_token_from_matrix(size_t tok,
                                     const double* expert_probs_matrix,
                                     size_t vocab_size,
                                     bool save_snapshot = false) noexcept {
        std::array<double, kMaxExperts> pk{};
        for (size_t k = 0; k < num_experts_; ++k) {
            pk[k] = expert_probs_matrix[k * vocab_size + tok];
        }
        return observe_token(tok, pk.data(), save_snapshot);
    }

    // Speculative draft round checkpointing for Contract B.
    // Call `begin_spec_round()` at round start (saves state index 0).
    // For each draft position m = 0..M-1:
    //   1. Call `predict_mix(...)` to get causal target p_mix_{t+m}.
    //   2. Call `advance_spec_step(...)` with draft_tok[m]'s expert probs
    //      (saves post-accept state index m+1).
    // After verifying and accepting `accepted_count` prefix tokens, call
    // `rollback_to_accepted(accepted_count)` to restore the exact mixer state
    // matching the accepted prefix (zero pollution from rejected drafts).
    void begin_spec_round() {
        spec_history_.clear();
        spec_history_.push_back(w_);
    }

    double advance_spec_step(size_t tok, const double* expert_probs_at_tok) {
        if (spec_history_.empty()) {
            spec_history_.push_back(w_);
        }
        const double p_mix = observe_token(tok, expert_probs_at_tok, false);
        spec_history_.push_back(w_);
        return p_mix;
    }

    double advance_spec_step_from_matrix(size_t tok,
                                         const double* expert_probs_matrix,
                                         size_t vocab_size) {
        std::array<double, kMaxExperts> pk{};
        for (size_t k = 0; k < num_experts_; ++k) {
            pk[k] = expert_probs_matrix[k * vocab_size + tok];
        }
        return advance_spec_step(tok, pk.data());
    }

    void rollback_to_accepted(size_t accepted_count) noexcept {
        if (spec_history_.empty()) return;
        const size_t idx = std::min(accepted_count, spec_history_.size() - 1);
        w_ = spec_history_[idx];
        spec_history_.clear();
    }

    size_t spec_history_size() const noexcept { return spec_history_.size(); }

    // ------------------------------------------------------------------------
    // Exact Leviathan Speculative Sampling / Verification Helpers
    // ------------------------------------------------------------------------

    static size_t sample_categorical(const double* p, size_t vocab_size, double u) noexcept {
        double cdf = 0.0;
        for (size_t i = 0; i + 1 < vocab_size; ++i) {
            cdf += p[i];
            if (u < cdf) return i;
        }
        return (vocab_size > 0) ? (vocab_size - 1) : 0;
    }

    // Verifies a single draft token `draft_tok` proposed from `proposal_q`
    // against target distribution `target_p`.
    // `u_acc`, `u_res` must be independent Uniform[0, 1) draws.
    static size_t verify_draft_token(size_t draft_tok,
                                     const double* target_p,
                                     const double* proposal_q,
                                     size_t vocab_size,
                                     double u_acc,
                                     double u_res,
                                     bool& accepted_out) noexcept {
        const double qd = proposal_q[draft_tok];
        const double pd = target_p[draft_tok];
        const double acc_prob = (qd > 0.0) ? std::min(1.0, pd / qd) : 0.0;
        if (u_acc < acc_prob) {
            accepted_out = true;
            return draft_tok;
        }
        accepted_out = false;
        double res_sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double d = target_p[i] - proposal_q[i];
            if (d > 0.0) res_sum += d;
        }
        if (res_sum <= 0.0) {
            return sample_categorical(target_p, vocab_size, u_res);
        }
        double cdf = 0.0;
        const double target = u_res * res_sum;
        size_t last_pos = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double d = target_p[i] - proposal_q[i];
            if (d > 0.0) {
                last_pos = i;
                cdf += d;
                if (target < cdf) return i;
            }
        }
        return last_pos;
    }

private:
    size_t num_experts_;
    double alpha_;
    bool fixed_share_enabled_;
    std::array<double, kMaxExperts> w_{};
    std::vector<std::array<double, kMaxExperts>> spec_history_;
};

// ----------------------------------------------------------------------------
// IM-Pack16: Zero-Allocation M <= 16 Hybrid (1-Step MTP + CPU InfGram)
//            Tree Packer with Exact Ancestor Bitmasks (uint16_t[16])
// ----------------------------------------------------------------------------
// Designed for Wave-29B hookup in nemochonk_engine.cu:
//   - Caps serial GPU MTP drafting at 1 step.
//   - Overlaps CPU InfGram S_0 query (from ctx) with the GPU MTP step, then
//     chains S_1 (from ctx + [MTP_top1]) + optional alt/recycle branches.
//   - Deduplicates shared prefixes into a compact trie inside M <= 16 slots,
//     BFS-canonicalizes nodes so children are strictly contiguous, parent[i] < i,
//     depth[i] is non-decreasing, and parent_mask[i] holds the exact ancestor
//     bitmask (bit j == 1 iff j is an ancestor of i, including i and root 0).
//   - Exports spec_active[16] and row_depth_i32[16] directly consumable by
//     NemoChonkMoePool::apply_cg_ass_dead_lane_mask(...) for fixed-M=16 graphs.
//   - Zero heap allocations anywhere in the hot path.

inline constexpr uint32_t kImPack16MaxNodes      = 16;
inline constexpr uint32_t kImPack16MaxBranchLen  = 15;
inline constexpr uint32_t kImPack16MaxBranches   = 8;

enum class ImPack16Source : uint8_t {
    Root            = 0,
    MtpTop1         = 1,
    InfGramRoot     = 2, // S_0: continuation from context ending at root_tok
    InfGramAfterMtp = 3, // S_1: continuation from context + [mtp_tok]
    Recycle         = 4, // R_0: optional Token Recycling fallback chain
    InfGramAlt      = 5, // Secondary next_tok branch from InfGram slot
};

struct ImPack16Chain {
    uint32_t       tokens[kImPack16MaxBranchLen]{};
    uint8_t        len         = 0;
    int8_t         attach_node = 0; // 0 = root, 1 = MTP_top1 (skipped if !has_mtp)
    ImPack16Source source      = ImPack16Source::InfGramRoot;
    float          base_conf   = 0.5f;
    float          decay       = 0.90f; // multiplicative confidence decay per step
};

struct ImPack16Config {
    uint32_t max_nodes           = kImPack16MaxNodes; // clamped to [1, 16]
    uint32_t max_s0_len          = 8;
    uint32_t max_s1_len          = 8;
    uint32_t max_alt_branches    = 2;
    uint32_t max_alt_len         = 3;
    uint32_t min_infgram_count   = 1;
    uint32_t min_infgram_scale_k = 4;
    float    min_branch_conf     = 0.0f;
    bool     interleave_s1_first = true;
    bool     pad_fixed_m16       = false;
};

struct ImPack16Tree {
    uint32_t       num_nodes                      = 0; // real packed nodes in [1, 16]
    uint32_t       max_depth                      = 0; // max depth from root (0..15)
    uint32_t       tokens[kImPack16MaxNodes]{};        // tokens[0] = root
    int8_t         parent[kImPack16MaxNodes]{};        // -1 for root, else 0..i-1
    uint8_t        depth[kImPack16MaxNodes]{};         // 0 for root, depth[parent[i]] + 1
    uint16_t       parent_mask[kImPack16MaxNodes]{};   // bit j=1 iff j is ancestor of i (incl. i & 0)
    uint8_t        first_child[kImPack16MaxNodes]{};   // contiguous child range start
    uint8_t        num_children[kImPack16MaxNodes]{};  // out-degree
    uint8_t        child_rank[kImPack16MaxNodes]{};    // sibling rank [0..num_children[p]-1]
    ImPack16Source source[kImPack16MaxNodes]{};        // provenance tag per node
    float          node_conf[kImPack16MaxNodes]{};     // merged confidence in [0, 1]
    uint8_t        spec_active[kImPack16MaxNodes]{};   // 1 for packed nodes, 0 for unused/pad
    int32_t        row_depth_i32[kImPack16MaxNodes]{}; // direct CG-ASS d_row_depth[M] view
    int32_t        branch_id[kImPack16MaxNodes]{};     // -1 root, 0 MTP, 1+ branch index
    uint8_t        mtp_node                       = 0; // canonical node id of MTP_top1 (1 if present)
    uint8_t        num_infgram_nodes              = 0;
    uint8_t        num_recycle_nodes              = 0;
    uint8_t        dedup_merged                   = 0;

    constexpr bool has_ancestor(uint32_t node, uint32_t candidate_ancestor) const noexcept {
        if (node >= num_nodes || candidate_ancestor >= num_nodes) return false;
        return ((parent_mask[node] >> candidate_ancestor) & 1u) != 0u;
    }

    constexpr bool is_tree_causal(int key_pos, int eff_past, int query_node) const noexcept {
        if (key_pos < 0 || query_node < 0 || query_node >= static_cast<int>(num_nodes)) {
            return false;
        }
        if (key_pos < eff_past) return true;
        const int s = key_pos - eff_past;
        return (s < static_cast<int>(kImPack16MaxNodes)) &&
               (((parent_mask[query_node] >> s) & 1u) != 0u);
    }

    constexpr uint32_t ancestor_path(uint32_t node,
                                     uint32_t out_path[kImPack16MaxNodes]) const noexcept {
        if (node >= num_nodes) return 0;
        uint32_t rev[kImPack16MaxNodes]{};
        uint32_t len = 0;
        int cur = static_cast<int>(node);
        while (cur >= 0 && len < kImPack16MaxNodes) {
            rev[len++] = static_cast<uint32_t>(cur);
            cur = parent[cur];
        }
        for (uint32_t i = 0; i < len; ++i) {
            out_path[i] = rev[len - 1u - i];
        }
        return len;
    }

    constexpr int32_t find_child(uint32_t parent_node, uint32_t tok) const noexcept {
        if (parent_node >= num_nodes) return -1;
        const uint32_t beg = first_child[parent_node];
        const uint32_t end = beg + num_children[parent_node];
        for (uint32_t c = beg; c < end && c < num_nodes; ++c) {
            if (tokens[c] == tok) return static_cast<int32_t>(c);
        }
        return -1;
    }

    // Exact greedy verification walk against target_argmax[0..num_nodes-1].
    // Emits accepted draft tokens + final bonus token into out_emitted_tokens[0..n-1]
    // and the accepted node path (starting at root 0) into out_path_nodes[0..n-1]
    // (guaranteed out_path_nodes[t] >= t for clobber-free in-place KV compaction).
    constexpr uint32_t verify_greedy_path(
        const uint32_t* target_argmax,
        uint32_t out_emitted_tokens[kImPack16MaxNodes],
        uint32_t out_path_nodes[kImPack16MaxNodes]) const noexcept
    {
        if (!target_argmax || num_nodes == 0) return 0;
        uint32_t cur = 0;
        uint32_t n_emit = 0;
        out_path_nodes[0] = 0;
        while (n_emit < kImPack16MaxNodes) {
            const uint32_t pred = target_argmax[cur];
            out_emitted_tokens[n_emit] = pred;
            ++n_emit;
            const int32_t nxt = find_child(cur, pred);
            if (nxt < 0) break;
            cur = static_cast<uint32_t>(nxt);
            if (n_emit < kImPack16MaxNodes) {
                out_path_nodes[n_emit] = cur;
            }
        }
        return n_emit;
    }
};

namespace detail {

inline float clamp_unit_conf(float c) noexcept {
    if (!std::isfinite(c) || c <= 0.0f) return 0.0f;
    return (c >= 1.0f) ? 1.0f : c;
}

inline float merge_noisy_or(float a, float b) noexcept {
    const float ca = clamp_unit_conf(a);
    const float cb = clamp_unit_conf(b);
    return 1.0f - (1.0f - ca) * (1.0f - cb);
}

inline float slot_empirical_conf(const ContinuationSlot& slot) noexcept {
    if (slot.total_count == 0) return 0.0f;
    uint32_t best_cnt = 0;
    uint64_t denom = 0;
    for (uint32_t i = 0; i < kMaxNextTokens; ++i) {
        if (slot.next_cnt[i] == 0) break;
        denom += slot.next_cnt[i];
        if (slot.next_cnt[i] > best_cnt) best_cnt = slot.next_cnt[i];
    }
    if (denom == 0) return 0.0f;
    const float p_top = static_cast<float>(best_cnt) / static_cast<float>(denom);
    const float scale_boost = (slot.scale_k >= 16) ? 1.0f : ((slot.scale_k >= 8) ? 0.90f : 0.75f);
    const float support = std::min(1.0f, static_cast<float>(slot.total_count) / 4.0f);
    return clamp_unit_conf(p_top * scale_boost * (0.5f + 0.5f * support));
}

inline void fill_impack16_chain_from_slot(
    const ContinuationSlot& slot,
    int8_t attach_node,
    ImPack16Source source,
    uint32_t max_len,
    const ImPack16Config& cfg,
    ImPack16Chain& out_chain) noexcept
{
    out_chain = ImPack16Chain{};
    if (slot.total_count < cfg.min_infgram_count || slot.scale_k < cfg.min_infgram_scale_k) {
        return;
    }
    const float conf = slot_empirical_conf(slot);
    if (conf < cfg.min_branch_conf) return;
    const uint32_t n = std::min<uint32_t>({
        static_cast<uint32_t>(slot.draft_len),
        max_len,
        kImPack16MaxBranchLen
    });
    if (n == 0) return;
    out_chain.attach_node = attach_node;
    out_chain.source      = source;
    out_chain.base_conf   = conf;
    out_chain.decay       = (slot.scale_k >= 16) ? 0.95f : ((slot.scale_k >= 8) ? 0.90f : 0.82f);
    out_chain.len         = static_cast<uint8_t>(n);
    for (uint32_t i = 0; i < n; ++i) {
        out_chain.tokens[i] = slot.draft_tok[i];
    }
}

} // namespace detail

// Pure zero-allocation M <= 16 trie/tree packer combining 1-step MTP + up to 8 draft chains.
// Deduplicates shared prefixes, interleaves S_1/S_0 when enabled so neither chain starves the
// other, and BFS-canonicalizes node order so children are contiguous and parent_mask[16] is exact.
inline void pack_impack16_tree(
    uint32_t root_tok,
    bool has_mtp,
    uint32_t mtp_tok,
    float mtp_conf,
    const ImPack16Chain* branches,
    size_t num_branches,
    ImPack16Tree& out_tree,
    const ImPack16Config& cfg = ImPack16Config{}) noexcept
{
    out_tree = ImPack16Tree{};
    const uint32_t cap = std::clamp<uint32_t>(cfg.max_nodes, 1u, kImPack16MaxNodes);

    // Scratch build table (strictly stack-resident, zero heap allocs).
    uint32_t       b_tok[kImPack16MaxNodes]{};
    int8_t         b_par[kImPack16MaxNodes]{};
    uint8_t        b_dep[kImPack16MaxNodes]{};
    ImPack16Source b_src[kImPack16MaxNodes]{};
    float          b_cnf[kImPack16MaxNodes]{};
    int32_t        b_bid[kImPack16MaxNodes]{};
    uint32_t       b_cnt = 1;
    uint8_t        dedup_merged = 0;

    b_tok[0] = root_tok;
    b_par[0] = -1;
    b_dep[0] = 0;
    b_src[0] = ImPack16Source::Root;
    b_cnf[0] = 1.0f;
    b_bid[0] = -1;

    uint32_t raw_mtp_idx = 0;
    if (has_mtp && cap > 1) {
        raw_mtp_idx = 1;
        b_tok[1] = mtp_tok;
        b_par[1] = 0;
        b_dep[1] = 1;
        b_src[1] = ImPack16Source::MtpTop1;
        b_cnf[1] = detail::clamp_unit_conf(mtp_conf);
        b_bid[1] = 0;
        b_cnt = 2;
    }

    auto find_raw_child = [&](uint32_t p, uint32_t tok) noexcept -> int32_t {
        for (uint32_t i = p + 1; i < b_cnt; ++i) {
            if (b_par[i] == static_cast<int8_t>(p) && b_tok[i] == tok) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    auto insert_step = [&](uint32_t parent_idx, uint32_t tok, ImPack16Source src,
                           float conf, int32_t bid) noexcept -> int32_t {
        if (parent_idx >= b_cnt) return -1;
        const int32_t existing = find_raw_child(parent_idx, tok);
        if (existing >= 0) {
            b_cnf[existing] = detail::merge_noisy_or(b_cnf[existing], conf);
            if (dedup_merged < 255u) ++dedup_merged;
            return existing;
        }
        if (b_cnt >= cap) return -1;
        const uint32_t id = b_cnt++;
        b_tok[id] = tok;
        b_par[id] = static_cast<int8_t>(parent_idx);
        b_dep[id] = static_cast<uint8_t>(b_dep[parent_idx] + 1u);
        b_src[id] = src;
        b_cnf[id] = detail::clamp_unit_conf(conf);
        b_bid[id] = bid;
        return static_cast<int32_t>(id);
    };

    const size_t n_br = (branches != nullptr) ? std::min<size_t>(num_branches, kImPack16MaxBranches) : 0;
    int32_t cur_node[kImPack16MaxBranches]{};
    uint8_t cur_pos[kImPack16MaxBranches]{};
    float   cur_conf[kImPack16MaxBranches]{};
    bool    br_done[kImPack16MaxBranches]{};

    for (size_t b = 0; b < n_br; ++b) {
        const ImPack16Chain& ch = branches[b];
        if (ch.len == 0) {
            br_done[b] = true;
            continue;
        }
        const float bc = detail::clamp_unit_conf(ch.base_conf);
        if (bc < cfg.min_branch_conf) {
            br_done[b] = true;
            continue;
        }
        if (ch.attach_node == 0) {
            cur_node[b] = 0;
        } else if (ch.attach_node == 1 && raw_mtp_idx > 0) {
            cur_node[b] = static_cast<int32_t>(raw_mtp_idx);
        } else {
            br_done[b] = true;
            continue;
        }
        cur_pos[b] = 0;
        cur_conf[b] = bc;
    }

    auto advance_branch = [&](size_t b) noexcept -> bool {
        if (br_done[b]) return false;
        const ImPack16Chain& ch = branches[b];
        if (cur_pos[b] >= ch.len || cur_pos[b] >= kImPack16MaxBranchLen) {
            br_done[b] = true;
            return false;
        }
        const float step_conf = detail::clamp_unit_conf(cur_conf[b]);
        if (step_conf < cfg.min_branch_conf) {
            br_done[b] = true;
            return false;
        }
        const int32_t nxt = insert_step(
            static_cast<uint32_t>(cur_node[b]),
            ch.tokens[cur_pos[b]],
            ch.source,
            step_conf,
            static_cast<int32_t>(b + 1));
        if (nxt < 0) {
            br_done[b] = true;
            return false;
        }
        cur_node[b] = nxt;
        ++cur_pos[b];
        const float d = std::clamp(ch.decay, 0.0f, 1.0f);
        cur_conf[b] = step_conf * d;
        if (cur_pos[b] >= ch.len) br_done[b] = true;
        return true;
    };

    if (cfg.interleave_s1_first && n_br > 0) {
        // Interleave S_1 / S_0 primary InfGram chains round-robin so both get deep coverage
        // when they disagree and total budget is capped at M <= 16.
        int32_t idx_s1 = -1;
        int32_t idx_s0 = -1;
        for (size_t b = 0; b < n_br; ++b) {
            if (br_done[b]) continue;
            if (idx_s1 < 0 && branches[b].source == ImPack16Source::InfGramAfterMtp) {
                idx_s1 = static_cast<int32_t>(b);
            } else if (idx_s0 < 0 && branches[b].source == ImPack16Source::InfGramRoot) {
                idx_s0 = static_cast<int32_t>(b);
            }
        }
        bool progressed = true;
        while (progressed && (idx_s1 >= 0 || idx_s0 >= 0)) {
            progressed = false;
            if (idx_s1 >= 0 && advance_branch(static_cast<size_t>(idx_s1))) progressed = true;
            if (idx_s0 >= 0 && advance_branch(static_cast<size_t>(idx_s0))) progressed = true;
        }
    }

    // Drain any remaining branches (or all branches sequentially when interleave_s1_first=false).
    for (size_t b = 0; b < n_br; ++b) {
        while (!br_done[b]) {
            if (!advance_branch(b)) break;
        }
    }

    // BFS canonicalization: guarantees
    //   1) node 0 is root (and node 1 is MTP_top1 if present),
    //   2) parent[i] < i and depth[i] is non-decreasing,
    //   3) children of every node occupy contiguous indices [first_child, first_child + num_children).
    uint32_t bfs_order[kImPack16MaxNodes]{};
    int8_t   raw_to_canon[kImPack16MaxNodes]{};
    for (uint32_t i = 0; i < kImPack16MaxNodes; ++i) raw_to_canon[i] = -1;

    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    bfs_order[q_tail++] = 0;
    raw_to_canon[0] = 0;
    while (q_head < q_tail) {
        const uint32_t u = bfs_order[q_head++];
        for (uint32_t c = u + 1; c < b_cnt; ++c) {
            if (b_par[c] == static_cast<int8_t>(u)) {
                raw_to_canon[c] = static_cast<int8_t>(q_tail);
                bfs_order[q_tail++] = c;
            }
        }
    }

    out_tree.num_nodes = q_tail;
    out_tree.dedup_merged = dedup_merged;
    uint32_t max_d = 0;
    uint8_t n_ig = 0;
    uint8_t n_rc = 0;
    for (uint32_t ci = 0; ci < q_tail; ++ci) {
        const uint32_t ri = bfs_order[ci];
        out_tree.tokens[ci]        = b_tok[ri];
        out_tree.source[ci]        = b_src[ri];
        out_tree.node_conf[ci]     = b_cnf[ri];
        out_tree.branch_id[ci]     = b_bid[ri];
        out_tree.spec_active[ci]   = 1u;
        if (ci == 0) {
            out_tree.parent[0]        = -1;
            out_tree.depth[0]         = 0;
            out_tree.row_depth_i32[0] = 0;
            out_tree.parent_mask[0]   = 1u;
        } else {
            const int8_t cp = raw_to_canon[static_cast<uint32_t>(b_par[ri])];
            const uint32_t cpu = static_cast<uint32_t>(cp);
            const uint8_t d = static_cast<uint8_t>(out_tree.depth[cpu] + 1u);
            out_tree.parent[ci]        = cp;
            out_tree.depth[ci]         = d;
            out_tree.row_depth_i32[ci] = static_cast<int32_t>(d);
            out_tree.parent_mask[ci]   = static_cast<uint16_t>(out_tree.parent_mask[cpu] | (1u << ci));
            if (out_tree.num_children[cpu] == 0) {
                out_tree.first_child[cpu] = static_cast<uint8_t>(ci);
            }
            out_tree.child_rank[ci] = out_tree.num_children[cpu];
            out_tree.num_children[cpu] = static_cast<uint8_t>(out_tree.num_children[cpu] + 1u);
            if (d > max_d) max_d = d;
        }
        if (out_tree.source[ci] == ImPack16Source::InfGramRoot ||
            out_tree.source[ci] == ImPack16Source::InfGramAfterMtp ||
            out_tree.source[ci] == ImPack16Source::InfGramAlt) {
            ++n_ig;
        } else if (out_tree.source[ci] == ImPack16Source::Recycle) {
            ++n_rc;
        }
    }
    out_tree.max_depth         = max_d;
    out_tree.mtp_node          = (raw_mtp_idx > 0 && raw_to_canon[raw_mtp_idx] >= 0)
                                 ? static_cast<uint8_t>(raw_to_canon[raw_mtp_idx])
                                 : 0u;
    out_tree.num_infgram_nodes = n_ig;
    out_tree.num_recycle_nodes = n_rc;

    if (cfg.pad_fixed_m16) {
        for (uint32_t ci = q_tail; ci < kImPack16MaxNodes; ++ci) {
            out_tree.tokens[ci]        = root_tok;
            out_tree.parent[ci]        = 0;
            out_tree.depth[ci]         = 1;
            out_tree.row_depth_i32[ci] = 1;
            out_tree.parent_mask[ci]   = static_cast<uint16_t>(1u | (1u << ci));
            out_tree.spec_active[ci]   = 0u;
            out_tree.branch_id[ci]     = -1;
        }
    }
}

// End-to-end zero-allocation IM-Pack16 builder directly querying InfGramIndex.
// Callers overlapping S_0 with the GPU MTP step may pass `prefetched_s0` (non-null)
// so only S_1 (from ctx + [mtp_tok]) runs after the MTP step completes.
// Assumption: when ctx_len > 0, ctx_toks[ctx_len - 1] == root_tok.
inline void build_impack16_from_index(
    const InfGramIndex& index,
    const uint32_t* ctx_toks,
    size_t ctx_len,
    uint32_t root_tok,
    bool has_mtp,
    uint32_t mtp_tok,
    float mtp_conf,
    ImPack16Tree& out_tree,
    const ImPack16Config& cfg = ImPack16Config{},
    const ContinuationSlot* prefetched_s0 = nullptr,
    const uint32_t* recycle_toks = nullptr,
    size_t recycle_len = 0,
    float recycle_conf = 0.25f,
    bool force_in_memory = false)
{
    ImPack16Chain branches[kImPack16MaxBranches]{};
    size_t n_br = 0;

    // 1) S_0: continuation from current context ending at root_tok
    ContinuationSlot s0_local{};
    bool has_s0 = false;
    if (prefetched_s0 != nullptr) {
        s0_local = *prefetched_s0;
        has_s0 = (s0_local.draft_len > 0);
    } else if (ctx_toks != nullptr && ctx_len > 0) {
        has_s0 = index.query_position(ctx_toks, ctx_len, s0_local, nullptr, force_in_memory);
    }

    // 2) S_1: speculative suffix continuation from context + [mtp_tok] (stack-only <= 32 tokens!)
    ContinuationSlot s1_local{};
    bool has_s1 = false;
    if (has_mtp && ctx_toks != nullptr && ctx_len > 0) {
        uint32_t s1_ctx[32]{};
        const size_t keep = std::min<size_t>(ctx_len, 31u);
        const size_t start = ctx_len - keep;
        for (size_t i = 0; i < keep; ++i) s1_ctx[i] = ctx_toks[start + i];
        s1_ctx[keep] = mtp_tok;
        has_s1 = index.query_position(s1_ctx, keep + 1u, s1_local, nullptr, force_in_memory);
    }

    if (has_s1 && n_br < kImPack16MaxBranches) {
        detail::fill_impack16_chain_from_slot(
            s1_local, /*attach_node=*/1, ImPack16Source::InfGramAfterMtp,
            cfg.max_s1_len, cfg, branches[n_br]);
        if (branches[n_br].len > 0) ++n_br;
    }
    if (has_s0 && n_br < kImPack16MaxBranches) {
        detail::fill_impack16_chain_from_slot(
            s0_local, /*attach_node=*/0, ImPack16Source::InfGramRoot,
            cfg.max_s0_len, cfg, branches[n_br]);
        if (branches[n_br].len > 0) ++n_br;
    }

    // 3) Secondary InfGram next_tok sibling branches (when slot offers distinct high-prob alternatives)
    uint32_t alts_added = 0;
    auto push_slot_alts = [&](const ContinuationSlot& sl, int8_t attach) noexcept {
        if (sl.total_count < cfg.min_infgram_count || sl.scale_k < cfg.min_infgram_scale_k) return;
        const uint32_t n_nxt = sl.num_next();
        for (uint32_t i = 0; i < n_nxt && alts_added < cfg.max_alt_branches && n_br < kImPack16MaxBranches; ++i) {
            const uint32_t cand = sl.next_tok[i];
            if (sl.draft_len > 0 && cand == sl.draft_tok[0]) continue;
            const float prob = static_cast<float>(sl.empirical_prob(cand));
            if (prob < cfg.min_branch_conf) continue;
            ImPack16Chain& ch = branches[n_br++];
            ch.attach_node = attach;
            ch.source      = ImPack16Source::InfGramAlt;
            ch.base_conf   = prob;
            ch.decay       = 0.80f;
            ch.tokens[0]   = cand;
            ch.len         = 1;
            ++alts_added;
        }
    };
    if (has_s1 && cfg.max_alt_branches > 0) push_slot_alts(s1_local, 1);
    if (has_s0 && cfg.max_alt_branches > 0) push_slot_alts(s0_local, 0);

    // 4) Optional Token Recycling fallback chain (R_0) when supplied
    if (recycle_toks != nullptr && recycle_len > 0 &&
        recycle_conf >= cfg.min_branch_conf && n_br < kImPack16MaxBranches) {
        const uint32_t rlen = static_cast<uint32_t>(std::min<size_t>({
            recycle_len, static_cast<size_t>(cfg.max_alt_len), static_cast<size_t>(kImPack16MaxBranchLen)
        }));
        if (rlen > 0) {
            ImPack16Chain& ch = branches[n_br++];
            ch.attach_node = 0;
            ch.source      = ImPack16Source::Recycle;
            ch.base_conf   = detail::clamp_unit_conf(recycle_conf);
            ch.decay       = 0.80f;
            ch.len         = static_cast<uint8_t>(rlen);
            for (uint32_t i = 0; i < rlen; ++i) ch.tokens[i] = recycle_toks[i];
        }
    }

    pack_impack16_tree(root_tok, has_mtp, mtp_tok, mtp_conf, branches, n_br, out_tree, cfg);
}

} // namespace infgram
} // namespace nemochonk
} // namespace hf
