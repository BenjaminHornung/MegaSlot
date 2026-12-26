#pragma once

// ============================================================================
// nemochonk_memory_algebra_100m.hpp — R10-6
//
// 100M-Token Zero-Forget Memory Algebra (Pure C++20, stdlib-only).
//
// Implements the algebra corresponding to the 81-theorem Lean-4 specification:
//   1. Exact FIPS 180-4 SHA-256 (256-bit content digests) + path:line citation
//      verification.
//   2. 5-Level Absorbing Taint Lattice: TRUSTED(0) .. TAINT_WEB(4) with
//      absorbing join = max, meet = min, partial order <=.
//   3. Monotone-Epoch CRDT Tombstone Set (earliest-death-epoch min-semilattice):
//      Associative, Commutative, Idempotent (ACI) join with exact
//      zero-resurrection theorem:
//          is_tombstoned(join(A, B), x, q) ==
//              is_tombstoned(A, x, q) || is_tombstoned(B, x, q)
//   4. Immutable Append-Only Span Store:
//      (span_id, file_id_u32, line_start, line_end, birth_epoch, death_epoch,
//       sha256_256bit, taint_level).
//      - O(|diff|) edits (tombstone old span at e, append new span born at e).
//      - Logical append-only rollback (NEVER erases history; clones only
//        changed target-epoch spans at a new epoch e_rb).
//      - Exact as_of(epoch) time-travel queries.
//   5. Prefilter8: blocked 8-bit cache-line Bloom prefilter (0% false negatives).
//   6. Pre-Top-K Filtering + 4-Channel RRF Fusion (guarantees zero stale or
//      tombstoned citations ever enter Top-K, even under adversarial injection).
//   7. ZeroChangeCertificate (safe_top_k): mathematically sound certificate
//      skipping recomputation when an epoch delta cannot alter Top-K.
//   8. Exact 100M-Token Hot-RAM / NVMe Budget Validator (<= 1.5 GiB Hot RAM for
//      100M tokens / 400K chunks / 120K files).
//
// Zero external dependencies beyond C++20 stdlib. 0% GPU.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace mem100m {

// ----------------------------------------------------------------------------
// 1. Constants & Deterministic Hashing + FIPS 180-4 SHA-256
// ----------------------------------------------------------------------------

inline constexpr uint64_t kEpochAlive = std::numeric_limits<uint64_t>::max();
inline constexpr size_t   kNumChannels = 4;

using Sha256Digest = std::array<uint8_t, 32>;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

namespace detail {

inline constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline void sha256_transform(std::array<uint32_t, 8>& h, const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
               (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

    for (size_t i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        hh = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

} // namespace detail

inline Sha256Digest compute_sha256(const uint8_t* data, size_t len) noexcept {
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    size_t offset = 0;
    while (len - offset >= 64) {
        detail::sha256_transform(h, data + offset);
        offset += 64;
    }

    uint8_t tail[128]{};
    const size_t rem = len - offset;
    if (rem > 0) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;

    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (size_t i = 0; i < 8; ++i) {
        tail[pad_len - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }

    detail::sha256_transform(h, tail);
    if (pad_len == 128) {
        detail::sha256_transform(h, tail + 64);
    }

    Sha256Digest out{};
    for (size_t i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8)  & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
    return out;
}

inline Sha256Digest compute_sha256(std::string_view sv) noexcept {
    return compute_sha256(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
}

inline std::string sha256_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(d[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = kHex[d[i] & 0x0fu];
    }
    return out;
}

// ----------------------------------------------------------------------------
// 2. 5-Level Absorbing Taint Lattice (TRUSTED=0 .. TAINT_WEB=4)
// ----------------------------------------------------------------------------

enum class TaintLevel : uint8_t {
    TRUSTED          = 0, // Verified local repo / compiler-checked
    TAINT_INTERNAL   = 1, // Local generated / derived artifact
    TAINT_UNVERIFIED = 2, // Unverified local / tool output
    TAINT_EXTERNAL   = 3, // External package / docs / API
    TAINT_WEB        = 4  // Untrusted web content (TOP / absorbing element)
};

inline constexpr size_t kNumTaintLevels = 5;

inline constexpr TaintLevel taint_bottom() noexcept { return TaintLevel::TRUSTED; }
inline constexpr TaintLevel taint_top() noexcept    { return TaintLevel::TAINT_WEB; }

inline constexpr TaintLevel taint_join(TaintLevel a, TaintLevel b) noexcept {
    return (static_cast<uint8_t>(a) >= static_cast<uint8_t>(b)) ? a : b;
}

inline constexpr TaintLevel taint_meet(TaintLevel a, TaintLevel b) noexcept {
    return (static_cast<uint8_t>(a) <= static_cast<uint8_t>(b)) ? a : b;
}

inline constexpr bool taint_leq(TaintLevel a, TaintLevel b) noexcept {
    return static_cast<uint8_t>(a) <= static_cast<uint8_t>(b);
}

inline constexpr bool requires_quarantine(TaintLevel t) noexcept {
    return t == TaintLevel::TAINT_WEB;
}

inline constexpr const char* taint_name(TaintLevel t) noexcept {
    switch (t) {
        case TaintLevel::TRUSTED:          return "TRUSTED";
        case TaintLevel::TAINT_INTERNAL:   return "TAINT_INTERNAL";
        case TaintLevel::TAINT_UNVERIFIED: return "TAINT_UNVERIFIED";
        case TaintLevel::TAINT_EXTERNAL:   return "TAINT_EXTERNAL";
        case TaintLevel::TAINT_WEB:        return "TAINT_WEB";
    }
    return "UNKNOWN";
}

// ----------------------------------------------------------------------------
// 3. Prefilter8 — Cache-Line Blocked 8-bit Bloom Filter (0% False Negatives)
// ----------------------------------------------------------------------------

class Prefilter8 {
public:
    static constexpr size_t kBlockBytes = 64;
    static constexpr size_t kBlockBits  = kBlockBytes * 8;

    void clear() noexcept {
        data_.clear();
        num_blocks_ = 0;
        block_mask_ = 0;
    }

    void reserve_for_keys(size_t expected_keys, size_t bytes_per_key = 2) {
        if (expected_keys == 0) {
            clear();
            return;
        }
        const size_t min_bytes = std::max<size_t>(
            kBlockBytes, expected_keys * std::max<size_t>(1, bytes_per_key));
        size_t blocks = 1;
        while (blocks * kBlockBytes < min_bytes) {
            blocks <<= 1;
        }
        num_blocks_ = blocks;
        block_mask_ = blocks - 1;
        data_.assign(blocks * kBlockBytes, 0);
    }

    void build(const std::vector<uint64_t>& keys, size_t bytes_per_key = 2) {
        if (keys.empty()) {
            clear();
            return;
        }
        reserve_for_keys(keys.size(), bytes_per_key);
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
// 4. CRDT Monotone-Epoch Tombstone Set (ACI min-semilattice, Zero Resurrection)
// ----------------------------------------------------------------------------

class TombstoneSet {
public:
    // Marks `span_id` dead starting at `epoch`.
    // Monotone law: earliest known death wins (`min(existing, epoch)`).
    void tombstone_span(uint64_t span_id, uint64_t epoch) {
        auto [it, inserted] = span_deaths_.emplace(span_id, epoch);
        if (!inserted && epoch < it->second) {
            it->second = epoch;
        }
    }

    // Marks `file_id` dead starting at `epoch`.
    void tombstone_file(uint32_t file_id, uint64_t epoch) {
        auto [it, inserted] = file_deaths_.emplace(file_id, epoch);
        if (!inserted && epoch < it->second) {
            it->second = epoch;
        }
    }

    // Exact earliest death epoch of `span_id` (kEpochAlive if absent).
    uint64_t span_death_epoch(uint64_t span_id) const noexcept {
        const auto it = span_deaths_.find(span_id);
        return (it != span_deaths_.end()) ? it->second : kEpochAlive;
    }

    // Exact earliest death epoch of `file_id` (kEpochAlive if absent).
    uint64_t file_death_epoch(uint32_t file_id) const noexcept {
        const auto it = file_deaths_.find(file_id);
        return (it != file_deaths_.end()) ? it->second : kEpochAlive;
    }

    bool is_span_tombstoned_at(uint64_t span_id, uint64_t query_epoch) const noexcept {
        return span_death_epoch(span_id) <= query_epoch;
    }

    bool is_file_tombstoned_at(uint32_t file_id, uint64_t query_epoch) const noexcept {
        return file_death_epoch(file_id) <= query_epoch;
    }

    bool is_tombstoned_at(uint64_t span_id, uint32_t file_id, uint64_t query_epoch) const noexcept {
        return is_span_tombstoned_at(span_id, query_epoch) ||
               is_file_tombstoned_at(file_id, query_epoch);
    }

    // CRDT Join (ACI: Associative, Commutative, Idempotent; Zero-Resurrection).
    // Satisfies exact homomorphism:
    //   is_tombstoned(join(A, B), x, q) == (is_tombstoned(A, x, q) || is_tombstoned(B, x, q))
    void merge_from(const TombstoneSet& other) {
        for (const auto& [sid, ep] : other.span_deaths_) {
            tombstone_span(sid, ep);
        }
        for (const auto& [fid, ep] : other.file_deaths_) {
            tombstone_file(fid, ep);
        }
    }

    static TombstoneSet join(const TombstoneSet& a, const TombstoneSet& b) {
        TombstoneSet out = a;
        out.merge_from(b);
        return out;
    }

    bool equals(const TombstoneSet& other) const noexcept {
        return span_deaths_ == other.span_deaths_ && file_deaths_ == other.file_deaths_;
    }

    bool operator==(const TombstoneSet& other) const noexcept { return equals(other); }
    bool operator!=(const TombstoneSet& other) const noexcept { return !equals(other); }

    size_t span_count() const noexcept { return span_deaths_.size(); }
    size_t file_count() const noexcept { return file_deaths_.size(); }

    const std::unordered_map<uint64_t, uint64_t>& span_map() const noexcept { return span_deaths_; }
    const std::unordered_map<uint32_t, uint64_t>& file_map() const noexcept { return file_deaths_; }

private:
    std::unordered_map<uint64_t, uint64_t> span_deaths_;
    std::unordered_map<uint32_t, uint64_t> file_deaths_;
};

// ----------------------------------------------------------------------------
// 5. Immutable Append-Only Span Store with Exact Time-Travel & Rollback
// ----------------------------------------------------------------------------

struct SpanRecord {
    uint64_t     span_id = 0;
    uint32_t     file_id = 0;              // supports > 4B files (>> 120K target)
    uint32_t     line_start = 0;           // 1-indexed inclusive
    uint32_t     line_end = 0;             // 1-indexed inclusive
    uint64_t     birth_epoch = 0;          // immutable once appended
    uint64_t     death_epoch = kEpochAlive;// monotone: only transitions downward via min()
    Sha256Digest sha256{};                 // exact 256-bit content digest
    TaintLevel   taint = TaintLevel::TRUSTED;
    uint64_t     origin_span_id = 0;       // lineage pointer (edit/rollback source)
    uint32_t     token_count = 0;
    uint32_t     flags = 0;

    // Exact interval liveness check: [birth_epoch, death_epoch).
    bool is_live_interval(uint64_t query_epoch) const noexcept {
        return birth_epoch <= query_epoch && query_epoch < death_epoch;
    }

    // Content identity equality (ignores span_id / epoch lifecycle fields).
    bool same_content_identity(const SpanRecord& o) const noexcept {
        return file_id == o.file_id &&
               line_start == o.line_start &&
               line_end == o.line_end &&
               taint == o.taint &&
               sha256 == o.sha256;
    }
};

struct SpanContentKey {
    uint32_t     file_id = 0;
    uint32_t     line_start = 0;
    uint32_t     line_end = 0;
    TaintLevel   taint = TaintLevel::TRUSTED;
    Sha256Digest sha256{};

    bool operator==(const SpanContentKey& o) const noexcept {
        return file_id == o.file_id &&
               line_start == o.line_start &&
               line_end == o.line_end &&
               taint == o.taint &&
               sha256 == o.sha256;
    }
};

struct SpanContentKeyHash {
    size_t operator()(const SpanContentKey& k) const noexcept {
        uint64_t h = splitmix64(k.file_id);
        h = splitmix64(h ^ (static_cast<uint64_t>(k.line_start) << 32 | k.line_end));
        h = splitmix64(h ^ static_cast<uint64_t>(k.taint));
        uint64_t d0 = 0, d1 = 0;
        std::memcpy(&d0, k.sha256.data(), 8);
        std::memcpy(&d1, k.sha256.data() + 8, 8);
        return static_cast<size_t>(splitmix64(h ^ d0 ^ splitmix64(d1)));
    }
};

struct EpochDeltaEntry {
    uint64_t epoch = 0;
    std::vector<uint64_t> born_span_ids;
    std::vector<uint64_t> killed_span_ids;
    std::vector<uint32_t> killed_file_ids;
    bool is_rollback = false;
    uint64_t rollback_target_epoch = 0;
};

class SpanStore {
public:
    SpanStore() = default;

    // File registry (uint32_t file_id -> path).
    void register_file(uint32_t file_id, std::string path) {
        file_paths_[file_id] = std::move(path);
    }

    std::string file_path(uint32_t file_id) const {
        const auto it = file_paths_.find(file_id);
        return (it != file_paths_.end()) ? it->second : ("<file:" + std::to_string(file_id) + ">");
    }

    // Explicitly advances epoch by 1 and returns the new epoch number.
    uint64_t advance_epoch() {
        ++current_epoch_;
        ensure_epoch_entry(current_epoch_);
        return current_epoch_;
    }

    uint64_t current_epoch() const noexcept { return current_epoch_; }

    // Appends an immutable SpanRecord at `epoch` (defaults to current epoch, min 1).
    uint64_t append_span(uint32_t file_id,
                         uint32_t line_start,
                         uint32_t line_end,
                         std::string_view content,
                         TaintLevel taint = TaintLevel::TRUSTED,
                         uint32_t token_count = 0,
                         uint64_t explicit_epoch = 0,
                         uint64_t origin_span_id = 0) {
        const uint64_t ep = (explicit_epoch > 0) ? explicit_epoch : (current_epoch_ > 0 ? current_epoch_ : 1);
        if (ep > current_epoch_) current_epoch_ = ep;

        SpanRecord rec{};
        rec.span_id = next_span_id_++;
        rec.file_id = file_id;
        rec.line_start = line_start;
        rec.line_end = line_end;
        rec.birth_epoch = ep;
        rec.death_epoch = kEpochAlive;
        rec.sha256 = compute_sha256(content);
        rec.taint = taint;
        rec.origin_span_id = origin_span_id;
        rec.token_count = token_count;

        const size_t idx = records_.size();
        records_.push_back(rec);
        id_to_idx_.emplace(rec.span_id, idx);
        ensure_epoch_entry(ep).born_span_ids.push_back(rec.span_id);
        return rec.span_id;
    }

    // O(|diff|) edit:
    //   - Marks `old_span_id` dead at epoch `e` (monotone, NEVER deletes history).
    //   - Appends a brand-new SpanRecord born at `e`.
    //   - If `propagate_taint == true`, enforces monotone absorbing taint join.
    uint64_t edit_span(uint64_t old_span_id,
                       uint32_t new_line_start,
                       uint32_t new_line_end,
                       std::string_view new_content,
                       TaintLevel new_taint = TaintLevel::TRUSTED,
                       uint32_t new_token_count = 0,
                       bool propagate_taint = true,
                       uint64_t explicit_epoch = 0) {
        const SpanRecord* old = find(old_span_id);
        if (!old) return 0;

        const uint32_t fid = old->file_id;
        const TaintLevel effective_taint = propagate_taint ? taint_join(old->taint, new_taint) : new_taint;
        const uint64_t ep = (explicit_epoch > 0) ? explicit_epoch : advance_epoch();
        if (ep > current_epoch_) current_epoch_ = ep;

        kill_span_monotone(old_span_id, ep);
        return append_span(fid, new_line_start, new_line_end, new_content,
                           effective_taint, new_token_count, ep, old_span_id);
    }

    // Tombstones a single span at `explicit_epoch` (or new epoch).
    bool tombstone_span(uint64_t span_id, uint64_t explicit_epoch = 0) {
        if (!find(span_id)) return false;
        const uint64_t ep = (explicit_epoch > 0) ? explicit_epoch : advance_epoch();
        if (ep > current_epoch_) current_epoch_ = ep;
        kill_span_monotone(span_id, ep);
        return true;
    }

    // Tombstones an entire file at `explicit_epoch` (or new epoch).
    void tombstone_file(uint32_t file_id, uint64_t explicit_epoch = 0) {
        const uint64_t ep = (explicit_epoch > 0) ? explicit_epoch : advance_epoch();
        if (ep > current_epoch_) current_epoch_ = ep;
        tombstones_.tombstone_file(file_id, ep);
        ensure_epoch_entry(ep).killed_file_ids.push_back(file_id);
    }

    // Logical append-only rollback to `target_epoch`:
    //   - NEVER erases any historical SpanRecord or EpochDeltaEntry.
    //   - Advances to a fresh epoch `e_rb = advance_epoch()`.
    //   - Computes exact diff between currently-live spans (at e_rb - 1) and
    //     spans that were live at `target_epoch`.
    //   - Tombstones spans not present at `target_epoch` at `e_rb`.
    //   - Appends fresh SpanRecord clones (born at `e_rb`, origin_span_id set)
    //     for spans present at `target_epoch` but absent currently.
    //   - Guarantees:
    //       * as_of(target_epoch) and all prior epochs remain 100% unchanged!
    //       * For span-level edits/tombstones (non-file-tombstoned files),
    //         as_of(e_rb) has the exact same content-identity set as
    //         as_of(target_epoch).
    //       * File-level CRDT tombstones remain permanently absorbing (zero
    //         resurrection): spans of a tombstoned file are not cloned back.
    uint64_t rollback_to(uint64_t target_epoch) {
        const uint64_t prev_epoch = current_epoch_;
        const uint64_t rb_epoch = advance_epoch();
        auto& delta = ensure_epoch_entry(rb_epoch);
        delta.is_rollback = true;
        delta.rollback_target_epoch = target_epoch;

        const std::vector<const SpanRecord*> live_now = as_of(prev_epoch);
        const std::vector<const SpanRecord*> live_tgt = as_of(target_epoch);

        std::unordered_map<SpanContentKey, size_t, SpanContentKeyHash> now_counts;
        now_counts.reserve(live_now.size() * 2 + 8);
        for (const SpanRecord* r : live_now) {
            ++now_counts[make_content_key(*r)];
        }

        std::unordered_map<SpanContentKey, size_t, SpanContentKeyHash> tgt_counts;
        tgt_counts.reserve(live_tgt.size() * 2 + 8);
        for (const SpanRecord* r : live_tgt) {
            if (tombstones_.is_file_tombstoned_at(r->file_id, rb_epoch)) continue;
            ++tgt_counts[make_content_key(*r)];
        }

        // Tombstone surplus currently-live spans at rb_epoch.
        std::unordered_map<SpanContentKey, size_t, SpanContentKeyHash> kept_counts;
        kept_counts.reserve(live_now.size() * 2 + 8);
        for (const SpanRecord* r : live_now) {
            const SpanContentKey ck = make_content_key(*r);
            const auto tit = tgt_counts.find(ck);
            const size_t need = (tit != tgt_counts.end()) ? tit->second : 0;
            size_t& kept = kept_counts[ck];
            if (kept < need) {
                ++kept;
            } else {
                kill_span_monotone(r->span_id, rb_epoch);
            }
        }

        // Re-append missing target-epoch spans as brand-new immutable records at rb_epoch.
        // W46A / Astra #10 P1: snapshot the target ids before any clone is appended. Each clone
        // push_backs into records_, which can reallocate the vector and dangle every SpanRecord*
        // held by live_tgt (use-after-free once capacity == size; two clones suffice to trigger it).
        std::vector<uint64_t> target_ids;
        target_ids.reserve(live_tgt.size());
        for (const SpanRecord* target : live_tgt) target_ids.push_back(target->span_id);
        for (uint64_t id : target_ids) {
            const SpanRecord* r = find(id);
            if (tombstones_.is_file_tombstoned_at(r->file_id, rb_epoch)) continue;
            const SpanContentKey ck = make_content_key(*r);
            size_t& kept = kept_counts[ck];
            const size_t need = tgt_counts[ck];
            if (kept < need) {
                ++kept;
                SpanRecord clone{};
                clone.span_id = next_span_id_++;
                clone.file_id = r->file_id;
                clone.line_start = r->line_start;
                clone.line_end = r->line_end;
                clone.birth_epoch = rb_epoch;
                clone.death_epoch = kEpochAlive;
                clone.sha256 = r->sha256;
                clone.taint = r->taint;
                clone.origin_span_id = r->span_id;
                clone.token_count = r->token_count;
                clone.flags = r->flags;

                const size_t idx = records_.size();
                records_.push_back(clone);
                id_to_idx_.emplace(clone.span_id, idx);
                ensure_epoch_entry(rb_epoch).born_span_ids.push_back(clone.span_id);
            }
        }

        return rb_epoch;
    }

    const SpanRecord* find(uint64_t span_id) const noexcept {
        const auto it = id_to_idx_.find(span_id);
        if (it == id_to_idx_.end()) return nullptr;
        return &records_[it->second];
    }

    // Exact liveness predicate at `query_epoch`.
    // Zero-resurrection: checks BOTH interval [birth, death) AND CRDT TombstoneSet.
    bool is_live_at(uint64_t span_id, uint64_t query_epoch) const noexcept {
        const SpanRecord* r = find(span_id);
        if (!r) return false;
        if (!r->is_live_interval(query_epoch)) return false;
        if (tombstones_.is_tombstoned_at(r->span_id, r->file_id, query_epoch)) return false;
        return true;
    }

    // Exact time-travel query returning all spans live at `query_epoch`.
    std::vector<const SpanRecord*> as_of(uint64_t query_epoch) const {
        std::vector<const SpanRecord*> out;
        for (const SpanRecord& r : records_) {
            if (r.is_live_interval(query_epoch) &&
                !tombstones_.is_tombstoned_at(r.span_id, r.file_id, query_epoch)) {
                out.push_back(&r);
            }
        }
        return out;
    }

    // Exact citation string "<path>:<line_start>-<line_end>".
    std::string format_citation(uint64_t span_id) const {
        const SpanRecord* r = find(span_id);
        if (!r) return "";
        const std::string p = file_path(r->file_id);
        if (r->line_start == r->line_end) {
            return p + ":" + std::to_string(r->line_start);
        }
        return p + ":" + std::to_string(r->line_start) + "-" + std::to_string(r->line_end);
    }

    // Exact cryptographic + path:line citation verification.
    bool verify_citation(uint64_t span_id,
                         std::string_view expected_path,
                         uint32_t expected_line_start,
                         uint32_t expected_line_end,
                         std::string_view content) const noexcept {
        const SpanRecord* r = find(span_id);
        if (!r) return false;
        const auto pit = file_paths_.find(r->file_id);
        if (pit == file_paths_.end() || pit->second != expected_path) return false;
        if (r->line_start != expected_line_start || r->line_end != expected_line_end) return false;
        return compute_sha256(content) == r->sha256;
    }

    // Collects all span IDs born in (from_epoch_excl, to_epoch_incl].
    std::vector<uint64_t> born_in_range(uint64_t from_epoch_excl, uint64_t to_epoch_incl) const {
        std::vector<uint64_t> out;
        if (to_epoch_incl <= from_epoch_excl) return out;
        for (const auto& [ep, delta] : epoch_log_) {
            if (ep > from_epoch_excl && ep <= to_epoch_incl) {
                out.insert(out.end(), delta.born_span_ids.begin(), delta.born_span_ids.end());
            }
        }
        return out;
    }

    // Monotone CRDT merge of remote TombstoneSet (never resurrects any span).
    // W46A / Astra #10 P1: mapped CRDT import (never resurrects any span). Remote identities are
    // immutable and are translated through caller-supplied maps (remote span id -> local span id,
    // remote file id -> local file id) in one shared epoch domain. Every entry is validated BEFORE
    // any mutation: an unknown mapping, a local id that does not exist, or a non-epoch value
    // (0 / kEpochAlive) rejects the whole import atomically and leaves the store untouched.
    // Kills go through kill_span_monotone / tombstone_file so the epoch log records them, which
    // the ZeroChangeCertificate depends on (writes_through). Returns true on success.
    bool merge_tombstones(const TombstoneSet& remote,
                          const std::unordered_map<uint64_t, uint64_t>& spans,
                          const std::unordered_map<uint32_t, uint32_t>& files) {
        for (const auto& [id, ep] : remote.span_map()) {
            if (!spans.count(id) || !find(spans.at(id)) || ep == 0u || ep == kEpochAlive) return false;
        }
        for (const auto& [id, ep] : remote.file_map()) {
            if (!files.count(id) || ep == 0u || ep == kEpochAlive) return false;
        }
        for (const auto& [id, ep] : remote.span_map()) {
            const uint64_t sid = spans.at(id);
            if (ep < tombstones_.span_death_epoch(sid)) kill_span_monotone(sid, ep);
            current_epoch_ = std::max(current_epoch_, ep);
        }
        for (const auto& [id, ep] : remote.file_map()) {
            const uint32_t fid = files.at(id);
            if (ep < tombstones_.file_death_epoch(fid)) tombstone_file(fid, ep);
            current_epoch_ = std::max(current_epoch_, ep);
        }
        return true;
    }

    // W46A / Astra #10 P1: number of logged writes (born spans, killed spans, killed files) with
    // epoch <= `epoch`. A certificate is only valid while this count is unchanged: a same-epoch
    // birth/death or a backdated kill (logged at an earlier epoch) all change it. O(logged epochs).
    size_t writes_through(uint64_t epoch) const noexcept {
        size_t n = 0;
        for (const auto& [ep, d] : epoch_log_) {
            if (ep <= epoch) {
                n += d.born_span_ids.size() + d.killed_span_ids.size() + d.killed_file_ids.size();
            }
        }
        return n;
    }
    size_t total_records() const noexcept { return records_.size(); }
    const std::vector<SpanRecord>& records() const noexcept { return records_; }
    const TombstoneSet& tombstones() const noexcept { return tombstones_; }
    const std::unordered_map<uint64_t, EpochDeltaEntry>& epoch_log() const noexcept { return epoch_log_; }

    static SpanContentKey make_content_key(const SpanRecord& r) noexcept {
        return SpanContentKey{r.file_id, r.line_start, r.line_end, r.taint, r.sha256};
    }

private:
    EpochDeltaEntry& ensure_epoch_entry(uint64_t ep) {
        auto [it, inserted] = epoch_log_.try_emplace(ep);
        if (inserted) it->second.epoch = ep;
        return it->second;
    }

    void kill_span_monotone(uint64_t span_id, uint64_t ep) {
        tombstones_.tombstone_span(span_id, ep);
        const auto it = id_to_idx_.find(span_id);
        if (it != id_to_idx_.end() && ep < records_[it->second].death_epoch) {
            records_[it->second].death_epoch = ep;
        }
        ensure_epoch_entry(ep).killed_span_ids.push_back(span_id);
    }

    std::vector<SpanRecord> records_;
    std::unordered_map<uint64_t, size_t> id_to_idx_;
    std::unordered_map<uint32_t, std::string> file_paths_;
    std::unordered_map<uint64_t, EpochDeltaEntry> epoch_log_;
    TombstoneSet tombstones_;
    uint64_t current_epoch_ = 0;
    uint64_t next_span_id_ = 1;
};

// ----------------------------------------------------------------------------
// 6. Pre-Top-K Filtering + 4-Channel RRF Fusion
// ----------------------------------------------------------------------------

struct RrfConfig {
    double k_rrf = 60.0;
    std::array<double, kNumChannels> weights = {1.0, 1.0, 1.0, 1.0};
    size_t top_k = 10;
    TaintLevel max_taint = TaintLevel::TAINT_WEB;
};

struct RrfResultItem {
    uint64_t     span_id = 0;
    uint32_t     file_id = 0;
    uint32_t     line_start = 0;
    uint32_t     line_end = 0;
    double       score = 0.0;
    TaintLevel   taint = TaintLevel::TRUSTED;
    Sha256Digest sha256{};
};

inline double max_possible_rrf_score(const RrfConfig& cfg) noexcept {
    double s = 0.0;
    for (size_t c = 0; c < kNumChannels; ++c) {
        if (cfg.weights[c] > 0.0) {
            s += cfg.weights[c] / (cfg.k_rrf + 1.0);
        }
    }
    return s;
}

// Pre-Top-K 4-Channel Reciprocal Rank Fusion:
//   - Every candidate in every channel is filtered by:
//       1) store.is_live_at(span_id, query_epoch)  [interval + CRDT tombstones]
//       2) taint_leq(rec.taint, cfg.max_taint)     [5-level taint lattice gate]
//     BEFORE rank assignment and BEFORE entering the Top-K sort.
//   - Duplicate span IDs inside the same channel keep only their best (earliest) rank.
//   - Theorem: ZERO stale or tombstoned citations ever enter the returned Top-K,
//     even under adversarial tombstoned rank-0 injection across all 4 channels.
inline std::vector<RrfResultItem> pre_topk_rrf_fuse(
    const std::array<std::vector<uint64_t>, kNumChannels>& channels,
    const SpanStore& store,
    uint64_t query_epoch,
    const RrfConfig& cfg) {
    if (cfg.top_k == 0) return {};

    std::unordered_map<uint64_t, double> scores;
    scores.reserve(64);

    for (size_t c = 0; c < kNumChannels; ++c) {
        const double w = cfg.weights[c];
        if (w <= 0.0) continue;

        std::unordered_set<uint64_t> seen_in_channel;
        size_t live_rank = 0; // 1-indexed after live+taint filtering
        for (uint64_t sid : channels[c]) {
            if (!store.is_live_at(sid, query_epoch)) continue;
            const SpanRecord* rec = store.find(sid);
            if (!rec) continue;
            if (!taint_leq(rec->taint, cfg.max_taint)) continue;
            if (!seen_in_channel.insert(sid).second) continue;

            ++live_rank;
            scores[sid] += w / (cfg.k_rrf + static_cast<double>(live_rank));
        }
    }

    std::vector<RrfResultItem> out;
    out.reserve(scores.size());
    for (const auto& [sid, sc] : scores) {
        const SpanRecord* rec = store.find(sid);
        if (!rec) continue; // unreachable invariant guard
        RrfResultItem item{};
        item.span_id = sid;
        item.file_id = rec->file_id;
        item.line_start = rec->line_start;
        item.line_end = rec->line_end;
        item.score = sc;
        item.taint = rec->taint;
        item.sha256 = rec->sha256;
        out.push_back(item);
    }

    std::sort(out.begin(), out.end(), [](const RrfResultItem& a, const RrfResultItem& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.span_id < b.span_id;
    });

    if (out.size() > cfg.top_k) {
        out.resize(cfg.top_k);
    }
    return out;
}

// ----------------------------------------------------------------------------
// 7. ZeroChangeCertificate (safe_top_k)
// ----------------------------------------------------------------------------

struct ZeroChangeCertificate {
    // W46A / Astra #10 P1: a certificate is scoped to ONE live store and to the exact write
    // history it was issued against. `source == nullptr` (set by update) invalidates it until
    // safe_top_k re-arms both fields; a different store, or any logged write with epoch <= the
    // certificate epoch (same-epoch birth/death, backdated merge), forces recomputation.
    const SpanStore* source = nullptr;
    size_t   writes = 0;
    uint64_t cert_epoch = 0;
    size_t   top_k = 0;
    TaintLevel max_taint = TaintLevel::TAINT_WEB;
    double   kth_score = 0.0;
    double   k_rrf = 60.0;
    std::array<double, kNumChannels> weights = {1.0, 1.0, 1.0, 1.0};
    std::vector<RrfResultItem> results;
    bool valid = false;

    void update(uint64_t epoch, const RrfConfig& cfg, const std::vector<RrfResultItem>& res) {
        cert_epoch = epoch;
        source = nullptr;   // W46A: armed again only by safe_top_k after a fresh recomputation
        top_k = cfg.top_k;
        max_taint = cfg.max_taint;
        kth_score = res.empty() ? 0.0 : res.back().score;
        k_rrf = cfg.k_rrf;
        weights = cfg.weights;
        results = res;
        valid = true;
    }

    bool config_matches(const RrfConfig& cfg) const noexcept {
        return top_k == cfg.top_k &&
               max_taint == cfg.max_taint &&
               k_rrf == cfg.k_rrf &&
               weights == cfg.weights;
    }
};

struct SafeTopKOutput {
    std::vector<RrfResultItem> results;
    bool certified_cache_hit = false;
};

// Certifies whether a cached Top-K from `cert.cert_epoch` is provably IDENTICAL
// at `query_epoch`.
//
// `born_upper_bound(span_id)` MUST return a sound upper bound on the RRF score
// contribution that `span_id` could achieve if ranked in the 4 channels at
// `query_epoch` (0.0 if `span_id` is absent from all channels / rejected by
// Prefilter8).
template <typename UpperBoundFn>
bool can_certify_unchanged(const ZeroChangeCertificate& cert,
                           const SpanStore& store,
                           uint64_t query_epoch,
                           const RrfConfig& cfg,
                           UpperBoundFn&& born_upper_bound) {
    if (!cert.valid || !cert.config_matches(cfg)) return false;
    // W46A / Astra #10 P1: reject certificates from another store or with a changed write history.
    if (cert.source != &store || cert.writes != store.writes_through(cert.cert_epoch)) return false;
    if (cert.cert_epoch == query_epoch) return true;
    if (query_epoch < cert.cert_epoch) return false;

    // If previous Top-K wasn't full, ANY newly born live item could enter Top-K.
    if (cert.results.size() < cfg.top_k) return false;

    // 1) No item in the certified Top-K may have died or violated the taint gate.
    for (const RrfResultItem& item : cert.results) {
        if (!store.is_live_at(item.span_id, query_epoch)) return false;
        const SpanRecord* rec = store.find(item.span_id);
        if (!rec || !taint_leq(rec->taint, cfg.max_taint)) return false;
    }

    // 2) No span killed in (cert_epoch, query_epoch] that could have ranked above
    //    existing live items alters ranks? Wait: removing a *non-Top-K* item ranked
    //    BELOW all Top-K items in every channel cannot shift any Top-K rank upward.
    //    To be 100% unconditionally sound WITHOUT scanning full channel lists, we
    //    check if any kill occurred in (cert_epoch, query_epoch]: wait — if a non-Top-K
    //    item at rank r < rank(Top-K_item) in some channel was killed, that Top-K item's
    //    rank improves from r to r-1, which changes its exact score!
    //    So for exact score+order preservation we require no kills affecting channels
    //    AND for every newly born live span in (cert_epoch, query_epoch], its upper
    //    bound score MUST be strictly below `cert.kth_score`.
    const std::vector<uint64_t> born = store.born_in_range(cert.cert_epoch, query_epoch);
    for (uint64_t sid : born) {
        if (!store.is_live_at(sid, query_epoch)) continue;
        const SpanRecord* rec = store.find(sid);
        if (!rec || !taint_leq(rec->taint, cfg.max_taint)) continue;
        const double ub = born_upper_bound(sid);
        if (!(ub < cert.kth_score)) {
            return false;
        }
    }

    // Check kills in (cert_epoch, query_epoch]: if any span/file was killed that
    // could pass `born_upper_bound` (> 0.0), invalidate so exact RRF ranks/scores
    // stay 100% identical to fresh recomputation.
    for (const auto& [ep, delta] : store.epoch_log()) {
        if (ep <= cert.cert_epoch || ep > query_epoch) continue;
        if (!delta.killed_file_ids.empty()) return false;
        for (uint64_t ksid : delta.killed_span_ids) {
            if (born_upper_bound(ksid) > 0.0) {
                return false;
            }
        }
    }

    return true;
}

template <typename UpperBoundFn>
SafeTopKOutput safe_top_k(
    ZeroChangeCertificate& cert,
    const std::array<std::vector<uint64_t>, kNumChannels>& channels,
    const SpanStore& store,
    uint64_t query_epoch,
    const RrfConfig& cfg,
    UpperBoundFn&& born_upper_bound) {
    if (can_certify_unchanged(cert, store, query_epoch, cfg, std::forward<UpperBoundFn>(born_upper_bound))) {
        return SafeTopKOutput{cert.results, /*certified_cache_hit=*/true};
    }
    std::vector<RrfResultItem> fresh = pre_topk_rrf_fuse(channels, store, query_epoch, cfg);
    cert.update(query_epoch, cfg, fresh);
    cert.source  = &store;                               // W46A: arm the certificate for this store
    cert.writes  = store.writes_through(query_epoch);    //      and this exact write history
    return SafeTopKOutput{std::move(fresh), /*certified_cache_hit=*/false};
}

// ----------------------------------------------------------------------------
// 8. Exact 100M-Token Hot-RAM / NVMe Budget Validator (<= 1.5 GiB Hot RAM)
// ----------------------------------------------------------------------------

struct BudgetConfig {
    uint64_t total_tokens = 100'000'000ULL;
    uint64_t num_chunks   = 400'000ULL;
    uint64_t num_files    = 120'000ULL;
    uint64_t hot_ram_limit_bytes = 1'610'612'736ULL; // exact 1.5 GiB (1536 MiB)

    // Hot RAM sizing parameters (bytes)
    uint64_t span_meta_bytes_per_chunk = sizeof(SpanRecord); // exact live struct size
    uint64_t file_entry_bytes          = 128ULL;             // path/hash/metadata table
    uint64_t dense_int8_dim            = 768ULL;             // quantized hot semantic vector
    uint64_t hnsw_neighbors_per_chunk  = 16ULL;              // M=16 x uint32_t neighbor IDs
    uint64_t bm25_hot_bytes_per_chunk  = 384ULL;             // compressed posting offsets & vocab
    uint64_t prefilter_bytes_per_token = 2ULL;               // 16 bits/token blocked Bloom (~0.18% FP)
    uint64_t infgram_slots_per_token   = 1ULL;               // NVMe 4 KiB page index (16 slots/page)
    uint64_t delta_lsm_reserve_bytes   = 64ULL * 1024ULL * 1024ULL;  // 64 MiB hot overlay
    uint64_t tombstone_reserve_bytes   = 16ULL * 1024ULL * 1024ULL;  // 16 MiB CRDT tombstones

    // NVMe cold storage parameters
    uint64_t raw_token_bytes_per_token = 4ULL;   // uint32_t token IDs on NVMe
    uint64_t dense_fp16_dim            = 768ULL; // full fp16 embeddings on NVMe
    uint64_t audit_log_bytes_per_chunk = 512ULL; // append-only span history + SHA-256 log
};

struct BudgetReport {
    // Hot RAM breakdown (bytes)
    uint64_t span_table_bytes = 0;
    uint64_t file_table_bytes = 0;
    uint64_t dense_int8_bytes = 0;
    uint64_t hnsw_graph_bytes = 0;
    uint64_t bm25_hot_bytes = 0;
    uint64_t prefilter_bytes = 0;
    uint64_t page_separator_bytes = 0;
    uint64_t delta_lsm_bytes = 0;
    uint64_t tombstone_bytes = 0;
    uint64_t hot_ram_total_bytes = 0;
    uint64_t hot_ram_limit_bytes = 0;
    bool     fits_hot_ram = false;
    int64_t  headroom_bytes = 0;
    double   hot_ram_gib = 0.0;
    double   utilization_ratio = 0.0;

    // NVMe cold breakdown (bytes)
    uint64_t nvme_raw_tokens_bytes = 0;
    uint64_t nvme_dense_fp16_bytes = 0;
    uint64_t nvme_infgram_pages_bytes = 0;
    uint64_t nvme_audit_log_bytes = 0;
    uint64_t nvme_total_bytes = 0;
    double   nvme_gib = 0.0;
};

inline BudgetReport validate_budget_100m(const BudgetConfig& cfg = BudgetConfig{}) noexcept {
    constexpr uint64_t kInfGramSlotsPerPage = 16ULL;
    constexpr uint64_t kInfGramPageBytes    = 4096ULL;
    constexpr double   kGiB                 = 1024.0 * 1024.0 * 1024.0;

    BudgetReport r{};
    r.hot_ram_limit_bytes = cfg.hot_ram_limit_bytes;

    r.span_table_bytes     = cfg.num_chunks * cfg.span_meta_bytes_per_chunk;
    r.file_table_bytes     = cfg.num_files * cfg.file_entry_bytes;
    r.dense_int8_bytes     = cfg.num_chunks * cfg.dense_int8_dim;
    r.hnsw_graph_bytes     = cfg.num_chunks * cfg.hnsw_neighbors_per_chunk * sizeof(uint32_t);
    r.bm25_hot_bytes       = cfg.num_chunks * cfg.bm25_hot_bytes_per_chunk;
    r.prefilter_bytes      = cfg.total_tokens * cfg.prefilter_bytes_per_token;

    const uint64_t infgram_slots = cfg.total_tokens * cfg.infgram_slots_per_token;
    const uint64_t infgram_pages = (infgram_slots + kInfGramSlotsPerPage - 1ULL) / kInfGramSlotsPerPage;
    r.page_separator_bytes = infgram_pages * sizeof(uint64_t);
    r.delta_lsm_bytes      = cfg.delta_lsm_reserve_bytes;
    r.tombstone_bytes      = cfg.tombstone_reserve_bytes;

    r.hot_ram_total_bytes =
        r.span_table_bytes +
        r.file_table_bytes +
        r.dense_int8_bytes +
        r.hnsw_graph_bytes +
        r.bm25_hot_bytes +
        r.prefilter_bytes +
        r.page_separator_bytes +
        r.delta_lsm_bytes +
        r.tombstone_bytes;

    r.fits_hot_ram = (r.hot_ram_total_bytes <= r.hot_ram_limit_bytes);
    r.headroom_bytes = static_cast<int64_t>(r.hot_ram_limit_bytes) -
                       static_cast<int64_t>(r.hot_ram_total_bytes);
    r.hot_ram_gib = static_cast<double>(r.hot_ram_total_bytes) / kGiB;
    r.utilization_ratio = (r.hot_ram_limit_bytes > 0)
        ? (static_cast<double>(r.hot_ram_total_bytes) / static_cast<double>(r.hot_ram_limit_bytes))
        : 0.0;

    r.nvme_raw_tokens_bytes    = cfg.total_tokens * cfg.raw_token_bytes_per_token;
    r.nvme_dense_fp16_bytes    = cfg.num_chunks * cfg.dense_fp16_dim * sizeof(uint16_t);
    r.nvme_infgram_pages_bytes = infgram_pages * kInfGramPageBytes;
    r.nvme_audit_log_bytes     = cfg.num_chunks * cfg.audit_log_bytes_per_chunk;
    r.nvme_total_bytes =
        r.nvme_raw_tokens_bytes +
        r.nvme_dense_fp16_bytes +
        r.nvme_infgram_pages_bytes +
        r.nvme_audit_log_bytes;
    r.nvme_gib = static_cast<double>(r.nvme_total_bytes) / kGiB;

    return r;
}

} // namespace mem100m
} // namespace nemochonk
} // namespace hf
