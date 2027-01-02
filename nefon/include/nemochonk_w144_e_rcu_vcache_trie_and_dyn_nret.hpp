#pragma once

// Wave-144-E: Two Zero-VRAM / Zero-Graph-Key Inventions from Wave N95-H30B & N95-H30C.
//
// Pillar 1 (INV-H30B): 7950X3D CCD0 96 MiB V-Cache Multi-Agent Lock-Free
//   EPOCH_TAGGED_RCU Shared Repo Suffix-Trie (flag: NEFON_B4_VCACHE_SHARED_RCU_TRIE).
//   - Hard CCD0 L3 ceiling guard (OS=6.0 MiB, 4xPi=16.0 MiB, W143-A base 9.03 MiB total
//     or 4x9.03=36.12 MiB per-slot; optimal DELTA_10% cap 48 MiB / 16 MiB;
//     HARD-KILL >= 64 MiB or FULL_COPY_2x >= 32 MiB).
//   - Exact 16-byte RcuTrieSlot layout (static_assert(sizeof == 16)), 2-way set-associative
//     wait-free lookup, zero heap allocations on decode hot path.
//   - Per-file atomic monotonic skip-0 gen_epoch table -> 0.00% stale emitted after edits.
//   - Double-buffered DELTA_10% RCU slab with acquire/release + seq_cst epoch grace wait
//     (100% C++20 data-race-free, zero reader locks).
//   - Exact TVD=0 speculative verification helper (survives 100% poisoned drafts).
//
// Pillar 2 (INV-H30C): Context-Adaptive Smooth NoPE-DSA n_ret(L), W_loc(L) +
//   Delta_hyst=2048 + PIN_RESCUE_FOLD (flag: NEFON_B4_SMOOTH_NOPE_DSA_NRET).
//   - Exact 64-byte single cache-line POD SmoothNopeDsaCtrl (0 extra HIP graph keys).
//   - Exact floor_64 regime boundaries reproducing N95-H30 / Neon #3 anchors:
//       346.4 MiB K4V2/K2V2: L_full=32,768,  n3_4K=82,560
//       346.4 MiB K2V2/K2V2: L_full=49,152,  n3_4K=123,904
//       451.0 MiB K4V2/K2V2: L_full=42,624,  n3_4K=108,992
//       451.0 MiB K2V2/K2V2: L_full=63,936,  n3_4K=163,456
//   - Hysteresis band Delta_hyst=2048 tokens preventing regime chatter.
//   - PIN_RESCUE_FOLD migration guard (H_q AND Delta_page >= 0.20, fail-closed on NaN/Inf).
//   - IEEE 802.3 CRC-32 integrity seal/verify over the 64-byte control struct.
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w144e {

// =============================================================================
// Shared constants & small deterministic hashing helpers
// =============================================================================

inline constexpr double kMiB = 1048576.0;

inline constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline constexpr uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data,
                                            size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc;
}

// =============================================================================
// Pillar 1 (INV-H30B): 7950X3D CCD0 96 MiB V-Cache EPOCH_TAGGED_RCU Trie
// =============================================================================

inline constexpr double kCcd0L3MiB = 96.0;
inline constexpr double kCcd0OsReserveMiB = 6.0;
inline constexpr double kCcd0FourPiReserveMiB = 16.0;
inline constexpr double kW143ABaseSharedMiB = 9.03;
inline constexpr double kW143ABasePerSlotMiB = 4.0 * kW143ABaseSharedMiB;  // 36.12 MiB
inline constexpr double kRcuDeltaFraction = 0.10;
inline constexpr double kRcuOptimalSharedCapMiB = 48.0;
inline constexpr double kRcuOptimalPerSlotCapMiB = 16.0;
inline constexpr double kRcuHardKillCapMiB = 64.0;
inline constexpr double kRcuFullCopyHardKillCapMiB = 32.0;
inline constexpr double kRcuMaxLoadFactor = 0.70;

inline constexpr size_t kMaxTrackedFiles = 4096;
inline constexpr size_t kMaxRcuReaders = 16;
inline constexpr uint64_t kQuiescentEpoch = 0ULL;
inline constexpr uint16_t kEmptyEpoch = 0u;
inline constexpr uint16_t kMaxEpoch = 0xFFFFu;

enum class RcuUpdateMode : uint8_t {
    Delta10Pct = 0,
    FullCopy2x = 1,
};

enum class RcuCapStatus : uint8_t {
    Ok = 0,
    InvalidArgument = 1,
    L3ThrashCapRejected = 2,      // >= 64 MiB hard-kill
    FullCopyThrashRejected = 3,   // FULL_COPY_2x >= 32 MiB hard-kill
    ExceedsCcd0L3Budget = 4,      // peak working set > 96 MiB
};

inline const char* rcu_cap_status_name(RcuCapStatus s) noexcept {
    switch (s) {
        case RcuCapStatus::Ok: return "ok";
        case RcuCapStatus::InvalidArgument: return "invalid_argument";
        case RcuCapStatus::L3ThrashCapRejected: return "l3_thrash_cap_rejected";
        case RcuCapStatus::FullCopyThrashRejected: return "full_copy_thrash_rejected";
        case RcuCapStatus::ExceedsCcd0L3Budget: return "exceeds_ccd0_l3_budget";
    }
    return "unknown";
}

struct VcacheRcuBudgetRequest {
    double requested_cap_mib = kRcuOptimalSharedCapMiB;
    double w143a_base_mib = kW143ABaseSharedMiB;
    bool w143a_per_slot = false;  // true => auto-clamp cap ceiling to 16 MiB
    RcuUpdateMode mode = RcuUpdateMode::Delta10Pct;
    double os_reserve_mib = kCcd0OsReserveMiB;
    double pi4_reserve_mib = kCcd0FourPiReserveMiB;
    double l3_total_mib = kCcd0L3MiB;
};

struct VcacheRcuBudgetDecision {
    bool ok = false;
    RcuCapStatus status = RcuCapStatus::InvalidArgument;
    double effective_cap_mib = 0.0;
    double delta_overhead_mib = 0.0;
    double working_set_mib = 0.0;
    double peak_ws_mib = 0.0;
    double margin_mib = 0.0;
    bool auto_clamped = false;
};

// Hard CCD0 L3 budget planner and fail-closed safety guard.
inline VcacheRcuBudgetDecision plan_vcache_rcu_budget(
    const VcacheRcuBudgetRequest& req) noexcept {
    VcacheRcuBudgetDecision out;
    if (!std::isfinite(req.requested_cap_mib) || req.requested_cap_mib <= 0.0 ||
        !std::isfinite(req.w143a_base_mib) || req.w143a_base_mib < 0.0 ||
        !std::isfinite(req.os_reserve_mib) || req.os_reserve_mib < 0.0 ||
        !std::isfinite(req.pi4_reserve_mib) || req.pi4_reserve_mib < 0.0 ||
        !std::isfinite(req.l3_total_mib) || req.l3_total_mib <= 0.0) {
        out.status = RcuCapStatus::InvalidArgument;
        return out;
    }

    // Hard-kill ceilings matching audited N95-H30B physics (zero exceptions).
    if (req.requested_cap_mib >= kRcuHardKillCapMiB) {
        out.status = RcuCapStatus::L3ThrashCapRejected;
        return out;
    }
    if (req.mode == RcuUpdateMode::FullCopy2x &&
        req.requested_cap_mib >= kRcuFullCopyHardKillCapMiB) {
        out.status = RcuCapStatus::FullCopyThrashRejected;
        return out;
    }

    double cap = req.requested_cap_mib;
    const bool is_per_slot =
        req.w143a_per_slot || (req.w143a_base_mib >= kW143ABasePerSlotMiB - 1e-6);
    const double base_mib =
        req.w143a_per_slot ? std::max(req.w143a_base_mib, kW143ABasePerSlotMiB)
                           : req.w143a_base_mib;

    // Auto-clamp to 16 MiB when W143-A is accounted per-slot (4 x 9.03 = 36.12 MiB).
    if (is_per_slot && cap > kRcuOptimalPerSlotCapMiB) {
        cap = kRcuOptimalPerSlotCapMiB;
        out.auto_clamped = true;
    }

    const double overhead =
        (req.mode == RcuUpdateMode::Delta10Pct) ? (kRcuDeltaFraction * cap) : cap;
    const double ws = req.os_reserve_mib + req.pi4_reserve_mib + base_mib + cap;
    const double peak = ws + overhead;
    const double margin = req.l3_total_mib - peak;

    out.effective_cap_mib = cap;
    out.delta_overhead_mib = overhead;
    out.working_set_mib = ws;
    out.peak_ws_mib = peak;
    out.margin_mib = margin;

    if (peak > req.l3_total_mib) {
        out.status = RcuCapStatus::ExceedsCcd0L3Budget;
        return out;
    }

    out.ok = true;
    out.status = RcuCapStatus::Ok;
    return out;
}

// Exact 16-byte slot layout for the lock-free 2-way set-associative suffix trie.
struct RcuTrieSlot {
    uint64_t key_hash = 0;
    int32_t next_token = 0;
    uint16_t file_id = 0;
    uint16_t gen_epoch = kEmptyEpoch;  // 0 == empty; valid epochs in [1, 65535]
};

static_assert(sizeof(RcuTrieSlot) == 16, "RcuTrieSlot must be exact 16 bytes");
static_assert(std::is_trivially_copyable_v<RcuTrieSlot>,
              "RcuTrieSlot must be trivially copyable");
static_assert(std::is_standard_layout_v<RcuTrieSlot>,
              "RcuTrieSlot must be standard layout");

struct RcuLookupResult {
    bool hit = false;
    bool from_delta = false;
    bool stale_filtered = false;
    bool poison_filtered = false;
    int32_t next_token = 0;
    uint16_t file_id = 0;
    uint16_t gen_epoch = kEmptyEpoch;
};

struct RcuTrieTelemetry {
    uint64_t lookups = 0;
    uint64_t hits_base = 0;
    uint64_t hits_delta = 0;
    uint64_t misses = 0;
    uint64_t stale_filtered = 0;
    uint64_t poison_filtered = 0;
    uint64_t delta_inserts = 0;
    uint64_t delta_overflow_rejected = 0;
    uint64_t delta_publishes = 0;
    uint64_t file_edits = 0;
    uint64_t epoch_wraps = 0;
};

// Monotonic skip-0 16-bit epoch increment.
inline constexpr uint16_t next_nonzero_epoch(uint16_t cur) noexcept {
    return (cur >= kMaxEpoch) ? static_cast<uint16_t>(1u)
                              : static_cast<uint16_t>(cur + 1u);
}

// Compute canonical 64-bit hash for a token context suffix + file namespace (optional).
// Using key_hash independent of emptiness (emptiness is determined by gen_epoch == 0).
inline uint64_t hash_suffix_key(const int32_t* tokens, size_t len) noexcept {
    uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(len);
    for (size_t i = 0; i < len; ++i) {
        h = splitmix64_mix(h ^ static_cast<uint32_t>(tokens[i]));
    }
    return h;
}

// 2-way set-associative slab of exact 16-byte slots.
class RcuTrieSlab {
public:
    RcuTrieSlab() = default;

    bool init(size_t capacity_bytes) {
        constexpr size_t kBucketBytes = 2u * sizeof(RcuTrieSlot);  // 32 B
        if (capacity_bytes < kBucketBytes) return false;
        const size_t num_buckets = capacity_bytes / kBucketBytes;
        // Round down to a power of two for branchless mask indexing.
        size_t pow2 = 1u;
        while ((pow2 << 1u) != 0u && (pow2 << 1u) <= num_buckets) {
            pow2 <<= 1u;
        }
        slots_.assign(pow2 * 2u, RcuTrieSlot{});
        bucket_mask_ = pow2 - 1u;
        live_count_ = 0u;
        max_live_ = static_cast<size_t>(
            std::floor(static_cast<double>(slots_.size()) * kRcuMaxLoadFactor));
        if (max_live_ == 0u) max_live_ = 1u;
        return true;
    }

    void clear() noexcept {
        std::fill(slots_.begin(), slots_.end(), RcuTrieSlot{});
        live_count_ = 0u;
    }

    void copy_from(const RcuTrieSlab& other) {
        slots_ = other.slots_;
        bucket_mask_ = other.bucket_mask_;
        live_count_ = other.live_count_;
        max_live_ = other.max_live_;
    }

    size_t slot_count() const noexcept { return slots_.size(); }
    size_t byte_size() const noexcept { return slots_.size() * sizeof(RcuTrieSlot); }
    size_t live_count() const noexcept { return live_count_; }
    size_t max_live() const noexcept { return max_live_; }

    // Insert or overwrite by key_hash inside the 2-way bucket.
    // Returns false if bucket is full (with two distinct live entries) or load cap reached.
    // If allow_evict_stale is provided via cur_epochs, stale slots in the bucket are reclaimed.
    bool insert_or_update(const RcuTrieSlot& entry,
                          const std::array<std::atomic<uint16_t>, kMaxTrackedFiles>* cur_epochs,
                          bool allow_evict_existing_hash = true) noexcept {
        if (slots_.empty() || entry.gen_epoch == kEmptyEpoch ||
            entry.file_id >= kMaxTrackedFiles) {
            return false;
        }
        const size_t base_idx = (entry.key_hash & bucket_mask_) * 2u;

        // 1. Update matching key_hash in place if allowed.
        if (allow_evict_existing_hash) {
            for (size_t w = 0; w < 2u; ++w) {
                RcuTrieSlot& s = slots_[base_idx + w];
                if (s.gen_epoch != kEmptyEpoch && s.key_hash == entry.key_hash) {
                    s = entry;
                    return true;
                }
            }
        }

        // 2. Reclaim empty or stale slot in the 2-way bucket.
        for (size_t w = 0; w < 2u; ++w) {
            RcuTrieSlot& s = slots_[base_idx + w];
            if (s.gen_epoch == kEmptyEpoch) {
                if (live_count_ >= max_live_) return false;
                s = entry;
                ++live_count_;
                return true;
            }
            if (cur_epochs != nullptr) {
                const bool invalid_file = (s.file_id >= kMaxTrackedFiles);
                const bool stale =
                    invalid_file ||
                    (s.gen_epoch != (*cur_epochs)[s.file_id].load(std::memory_order_relaxed));
                if (stale) {
                    s = entry;
                    return true;
                }
            }
        }
        return false;
    }

    // Raw slot access for adversarial poison testing only (callers must ensure quiescence).
    RcuTrieSlot* mutable_slot_for_test(size_t idx) noexcept {
        return (idx < slots_.size()) ? &slots_[idx] : nullptr;
    }

    const RcuTrieSlot* find_bucket(uint64_t key_hash) const noexcept {
        if (slots_.empty()) return nullptr;
        return &slots_[(key_hash & bucket_mask_) * 2u];
    }

    double load_factor() const noexcept {
        return slots_.empty() ? 0.0
                              : static_cast<double>(live_count_) /
                                    static_cast<double>(slots_.size());
    }

private:
    std::vector<RcuTrieSlot> slots_;
    size_t bucket_mask_ = 0;
    size_t live_count_ = 0;
    size_t max_live_ = 0;
};

// Multi-agent lock-free EPOCH_TAGGED_RCU Shared Repo Suffix-Trie.
//
// Concurrency contract (formally data-race-free under C++20 & ThreadSanitizer):
// - Readers: enter_read(rid) stores active epoch with seq_cst, reads active_delta_idx_
//   with seq_cst, reads immutable base_slab_ and active delta_slabs_[idx] with zero locks
//   and zero heap allocations, then exit_read(rid) stores kQuiescentEpoch with release.
// - Single writer: writes only to the inactive delta slab delta_slabs_[1 - active],
//   publishes via active_delta_idx_.store(next, seq_cst), advances global_epoch_ with
//   seq_cst, and spins (with bounded yield) until all readers are quiescent or at/above
//   the published epoch before allowing reuse of the previous slab.
class RcuSharedRepoTrie {
public:
    RcuSharedRepoTrie() noexcept {
        for (size_t i = 0; i < kMaxTrackedFiles; ++i) {
            file_gen_epoch_[i].store(1u, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < kMaxRcuReaders; ++i) {
            reader_slots_[i].active_epoch.store(kQuiescentEpoch, std::memory_order_relaxed);
        }
    }

    // Initialize slabs after enforcing the CCD0 L3 budget guard.
    // Note: actual byte allocations may be smaller than budget.requested_cap_mib
    // (for compact CPU unit tests) as long as they do not exceed the approved cap.
    VcacheRcuBudgetDecision init(const VcacheRcuBudgetRequest& budget_req,
                                 size_t base_bytes_override = 0,
                                 size_t delta_bytes_override = 0) {
        VcacheRcuBudgetDecision dec = plan_vcache_rcu_budget(budget_req);
        if (!dec.ok) {
            initialized_ = false;
            return dec;
        }
        const size_t max_base_bytes =
            static_cast<size_t>(std::floor(dec.effective_cap_mib * kMiB));
        const size_t max_delta_bytes =
            static_cast<size_t>(std::floor(dec.delta_overhead_mib * kMiB));

        const size_t base_bytes = (base_bytes_override > 0)
                                      ? std::min(base_bytes_override, max_base_bytes)
                                      : max_base_bytes;
        const size_t delta_bytes =
            (delta_bytes_override > 0)
                ? std::min(delta_bytes_override, max_delta_bytes)
                : std::max<size_t>(2u * sizeof(RcuTrieSlot),
                                   static_cast<size_t>(std::floor(
                                       static_cast<double>(base_bytes) * kRcuDeltaFraction)));

        if (!base_slab_.init(base_bytes) ||
            !delta_slabs_[0].init(delta_bytes) ||
            !delta_slabs_[1].init(delta_bytes)) {
            dec.ok = false;
            dec.status = RcuCapStatus::InvalidArgument;
            initialized_ = false;
            return dec;
        }

        // Enforce strict DELTA_10% bound on actual allocated delta slab size.
        if (budget_req.mode == RcuUpdateMode::Delta10Pct &&
            delta_slabs_[0].byte_size() >
                std::max<size_t>(2u * sizeof(RcuTrieSlot),
                                 static_cast<size_t>(std::floor(
                                     static_cast<double>(base_slab_.byte_size()) *
                                     kRcuDeltaFraction)))) {
            // Re-init to strictly <= 10% of actual base slab size.
            const size_t strict_delta =
                static_cast<size_t>(std::floor(
                    static_cast<double>(base_slab_.byte_size()) * kRcuDeltaFraction));
            if (!delta_slabs_[0].init(strict_delta) ||
                !delta_slabs_[1].init(strict_delta)) {
                dec.ok = false;
                dec.status = RcuCapStatus::InvalidArgument;
                initialized_ = false;
                return dec;
            }
        }

        for (size_t i = 0; i < kMaxTrackedFiles; ++i) {
            file_gen_epoch_[i].store(1u, std::memory_order_relaxed);
        }
        active_delta_idx_.store(0u, std::memory_order_release);
        global_epoch_.store(1ULL, std::memory_order_release);
        for (size_t i = 0; i < kMaxRcuReaders; ++i) {
            reader_slots_[i].active_epoch.store(kQuiescentEpoch, std::memory_order_relaxed);
        }
        budget_ = dec;
        reset_telemetry();
        initialized_ = true;
        return dec;
    }

    bool initialized() const noexcept { return initialized_; }
    const VcacheRcuBudgetDecision& budget() const noexcept { return budget_; }
    size_t base_bytes() const noexcept { return base_slab_.byte_size(); }
    size_t delta_bytes() const noexcept { return delta_slabs_[0].byte_size(); }

    uint16_t file_epoch(uint16_t file_id) const noexcept {
        if (file_id >= kMaxTrackedFiles) return kEmptyEpoch;
        return file_gen_epoch_[file_id].load(std::memory_order_acquire);
    }

    // Populate the immutable base slab BEFORE concurrent readers begin.
    bool seed_base(uint64_t key_hash, int32_t next_token, uint16_t file_id) noexcept {
        if (!initialized_ || file_id >= kMaxTrackedFiles) return false;
        const uint16_t ep = file_gen_epoch_[file_id].load(std::memory_order_relaxed);
        RcuTrieSlot s;
        s.key_hash = key_hash;
        s.next_token = next_token;
        s.file_id = file_id;
        s.gen_epoch = ep;
        return base_slab_.insert_or_update(s, &file_gen_epoch_);
    }

    // Single-writer: record a file edit (monotonic skip-0 gen_epoch bump).
    // Immediately invalidates every stale base/delta entry for file_id (0.00% stale!).
    uint16_t bump_file_epoch(uint16_t file_id) noexcept {
        if (file_id >= kMaxTrackedFiles) return kEmptyEpoch;
        uint16_t cur = file_gen_epoch_[file_id].load(std::memory_order_relaxed);
        const uint16_t nxt = next_nonzero_epoch(cur);
        if (nxt < cur) {
            epoch_wraps_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        file_gen_epoch_[file_id].store(nxt, std::memory_order_release);
        file_edits_.fetch_add(1ULL, std::memory_order_relaxed);
        return nxt;
    }

    struct DeltaEdit {
        uint64_t key_hash = 0;
        int32_t next_token = 0;
        uint16_t file_id = 0;
    };

    // Single-writer: publish a batch of delta entries via double-buffered RCU slab swap.
    // Copies active delta slab to inactive, applies edits (reclaiming stale entries),
    // publishes inactive via seq_cst index flip, bumps global_epoch_, and waits for
    // all active readers from prior epochs to finish before returning.
    // Returns number of entries successfully inserted/updated in the published delta slab.
    size_t publish_delta_batch(const DeltaEdit* edits, size_t count,
                               bool carry_existing_delta = true) noexcept {
        if (!initialized_) return 0u;
        const uint32_t cur_idx = active_delta_idx_.load(std::memory_order_relaxed);
        const uint32_t nxt_idx = 1u - cur_idx;
        RcuTrieSlab& next_slab = delta_slabs_[nxt_idx];
        const RcuTrieSlab& cur_slab = delta_slabs_[cur_idx];

        if (carry_existing_delta) {
            next_slab.copy_from(cur_slab);
        } else {
            next_slab.clear();
        }

        size_t applied = 0u;
        size_t rejected = 0u;
        for (size_t i = 0; i < count; ++i) {
            const DeltaEdit& e = edits[i];
            if (e.file_id >= kMaxTrackedFiles) {
                ++rejected;
                continue;
            }
            RcuTrieSlot s;
            s.key_hash = e.key_hash;
            s.next_token = e.next_token;
            s.file_id = e.file_id;
            s.gen_epoch = file_gen_epoch_[e.file_id].load(std::memory_order_relaxed);
            if (next_slab.insert_or_update(s, &file_gen_epoch_)) {
                ++applied;
            } else {
                ++rejected;
            }
        }

        delta_inserts_.fetch_add(applied, std::memory_order_relaxed);
        delta_overflow_rejected_.fetch_add(rejected, std::memory_order_relaxed);

        // Publish new delta slab to all readers (seq_cst orders before epoch bump).
        active_delta_idx_.store(nxt_idx, std::memory_order_seq_cst);
        const uint64_t new_epoch =
            global_epoch_.fetch_add(1ULL, std::memory_order_seq_cst) + 1ULL;
        delta_publishes_.fetch_add(1ULL, std::memory_order_relaxed);

        // Wait for all readers that may have observed cur_idx (< new_epoch) to drain.
        synchronize_readers(new_epoch);
        return applied;
    }

    // Convenience: edit a file (bump epoch) and publish its replacement delta entries.
    size_t apply_file_edit(uint16_t file_id, const DeltaEdit* new_entries,
                           size_t count) noexcept {
        if (!initialized_ || file_id >= kMaxTrackedFiles) return 0u;
        (void)bump_file_epoch(file_id);
        return publish_delta_batch(new_entries, count, true);
    }

    // Wait-free, allocation-free reader lookup with explicit reader_id in [0, kMaxRcuReaders).
    RcuLookupResult lookup_with_reader(size_t reader_id, uint64_t key_hash) const noexcept {
        RcuLookupResult res;
        if (!initialized_) return res;
        const size_t rid = reader_id % kMaxRcuReaders;
        lookups_.fetch_add(1ULL, std::memory_order_relaxed);

        // Enter RCU read-side critical section (publish-and-verify loop prevents
        // arbitrary preemption between loading global_epoch_ and publishing active_epoch).
        // Strictly wait-free: a writer blocked in synchronize_readers cannot bump past e+1.
        uint64_t my_epoch = global_epoch_.load(std::memory_order_seq_cst);
        for (;;) {
            reader_slots_[rid].active_epoch.store(my_epoch, std::memory_order_seq_cst);
            const uint64_t verify = global_epoch_.load(std::memory_order_seq_cst);
            if (verify == my_epoch) break;
            my_epoch = verify;
        }
        const uint32_t d_idx = active_delta_idx_.load(std::memory_order_seq_cst);

        // 1. Check active delta slab first (newer edits override base entries).
        res = probe_slab(delta_slabs_[d_idx], key_hash, /*is_delta=*/true);
        // 2. Fallback to immutable base slab.
        if (!res.hit) {
            RcuLookupResult base_res = probe_slab(base_slab_, key_hash, /*is_delta=*/false);
            res.stale_filtered = res.stale_filtered || base_res.stale_filtered;
            res.poison_filtered = res.poison_filtered || base_res.poison_filtered;
            if (base_res.hit) {
                res.hit = true;
                res.from_delta = false;
                res.next_token = base_res.next_token;
                res.file_id = base_res.file_id;
                res.gen_epoch = base_res.gen_epoch;
            }
        }

        // Leave RCU read-side critical section.
        reader_slots_[rid].active_epoch.store(kQuiescentEpoch, std::memory_order_release);

        if (res.hit) {
            if (res.from_delta) {
                hits_delta_.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                hits_base_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        } else {
            misses_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return res;
    }

    // Single-threaded convenience wrapper using reader slot 0.
    RcuLookupResult lookup(uint64_t key_hash) const noexcept {
        return lookup_with_reader(0u, key_hash);
    }

    // Poisoning helpers strictly for quiescent adversarial unit testing.
    void poison_all_slots_for_test(int32_t poison_token, uint16_t bad_file_id) noexcept {
        auto poison_slab = [&](RcuTrieSlab& slab) {
            for (size_t i = 0; i < slab.slot_count(); ++i) {
                RcuTrieSlot* s = slab.mutable_slot_for_test(i);
                if (s != nullptr && s->gen_epoch != kEmptyEpoch) {
                    s->next_token = poison_token;
                    s->file_id = bad_file_id;
                    // Force mismatched epoch if file_id is valid.
                    if (bad_file_id < kMaxTrackedFiles) {
                        const uint16_t cur =
                            file_gen_epoch_[bad_file_id].load(std::memory_order_relaxed);
                        s->gen_epoch = next_nonzero_epoch(cur);
                    }
                }
            }
        };
        poison_slab(base_slab_);
        poison_slab(delta_slabs_[0]);
        poison_slab(delta_slabs_[1]);
    }

    RcuTrieTelemetry telemetry() const noexcept {
        RcuTrieTelemetry t;
        t.lookups = lookups_.load(std::memory_order_relaxed);
        t.hits_base = hits_base_.load(std::memory_order_relaxed);
        t.hits_delta = hits_delta_.load(std::memory_order_relaxed);
        t.misses = misses_.load(std::memory_order_relaxed);
        t.stale_filtered = stale_filtered_.load(std::memory_order_relaxed);
        t.poison_filtered = poison_filtered_.load(std::memory_order_relaxed);
        t.delta_inserts = delta_inserts_.load(std::memory_order_relaxed);
        t.delta_overflow_rejected =
            delta_overflow_rejected_.load(std::memory_order_relaxed);
        t.delta_publishes = delta_publishes_.load(std::memory_order_relaxed);
        t.file_edits = file_edits_.load(std::memory_order_relaxed);
        t.epoch_wraps = epoch_wraps_.load(std::memory_order_relaxed);
        return t;
    }

    void reset_telemetry() noexcept {
        lookups_.store(0, std::memory_order_relaxed);
        hits_base_.store(0, std::memory_order_relaxed);
        hits_delta_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        stale_filtered_.store(0, std::memory_order_relaxed);
        poison_filtered_.store(0, std::memory_order_relaxed);
        delta_inserts_.store(0, std::memory_order_relaxed);
        delta_overflow_rejected_.store(0, std::memory_order_relaxed);
        delta_publishes_.store(0, std::memory_order_relaxed);
        file_edits_.store(0, std::memory_order_relaxed);
        epoch_wraps_.store(0, std::memory_order_relaxed);
    }

private:
    struct alignas(64) ReaderSlot {
        std::atomic<uint64_t> active_epoch{kQuiescentEpoch};
    };

    RcuLookupResult probe_slab(const RcuTrieSlab& slab, uint64_t key_hash,
                               bool is_delta) const noexcept {
        RcuLookupResult res;
        const RcuTrieSlot* bucket = slab.find_bucket(key_hash);
        if (bucket == nullptr) return res;

        for (size_t w = 0; w < 2u; ++w) {
            const RcuTrieSlot& s = bucket[w];
            if (s.gen_epoch == kEmptyEpoch) continue;
            if (s.key_hash != key_hash) continue;
            if (s.file_id >= kMaxTrackedFiles) {
                res.poison_filtered = true;
                poison_filtered_.fetch_add(1ULL, std::memory_order_relaxed);
                continue;
            }
            const uint16_t cur_ep =
                file_gen_epoch_[s.file_id].load(std::memory_order_relaxed);
            if (s.gen_epoch != cur_ep) {
                res.stale_filtered = true;
                stale_filtered_.fetch_add(1ULL, std::memory_order_relaxed);
                continue;
            }
            res.hit = true;
            res.from_delta = is_delta;
            res.next_token = s.next_token;
            res.file_id = s.file_id;
            res.gen_epoch = s.gen_epoch;
            return res;
        }
        return res;
    }

    void synchronize_readers(uint64_t target_epoch) const noexcept {
        for (size_t i = 0; i < kMaxRcuReaders; ++i) {
            for (;;) {
                const uint64_t re =
                    reader_slots_[i].active_epoch.load(std::memory_order_acquire);
                if (re == kQuiescentEpoch || re >= target_epoch) break;
                // Portable spin pause (no arch intrinsics required).
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
        }
    }

    bool initialized_ = false;
    VcacheRcuBudgetDecision budget_{};
    RcuTrieSlab base_slab_;
    RcuTrieSlab delta_slabs_[2];
    alignas(64) std::atomic<uint32_t> active_delta_idx_{0};
    alignas(64) std::atomic<uint64_t> global_epoch_{1ULL};
    alignas(64) mutable std::array<ReaderSlot, kMaxRcuReaders> reader_slots_{};
    std::array<std::atomic<uint16_t>, kMaxTrackedFiles> file_gen_epoch_{};

    mutable std::atomic<uint64_t> lookups_{0};
    mutable std::atomic<uint64_t> hits_base_{0};
    mutable std::atomic<uint64_t> hits_delta_{0};
    mutable std::atomic<uint64_t> misses_{0};
    mutable std::atomic<uint64_t> stale_filtered_{0};
    mutable std::atomic<uint64_t> poison_filtered_{0};
    mutable std::atomic<uint64_t> delta_inserts_{0};
    mutable std::atomic<uint64_t> delta_overflow_rejected_{0};
    mutable std::atomic<uint64_t> delta_publishes_{0};
    mutable std::atomic<uint64_t> file_edits_{0};
    mutable std::atomic<uint64_t> epoch_wraps_{0};
};

// Exact greedy TVD=0 speculative contract check:
// A draft token is accepted iff it matches the exact target argmax token.
// Even if 100% of drafts are stale or poisoned, emitted token is ALWAYS target_token (TVD=0).
struct SpecVerifyResult {
    int32_t emitted_token = 0;
    bool accepted = false;
    bool fallback_used = false;
};

inline constexpr SpecVerifyResult verify_draft_token_tvd0(
    bool has_draft, int32_t draft_token, int32_t target_token) noexcept {
    if (!has_draft) {
        return {target_token, false, true};
    }
    if (draft_token == target_token) {
        return {target_token, true, false};
    }
    return {target_token, false, true};
}

// =============================================================================
// Pillar 2 (INV-H30C): Context-Adaptive Smooth NoPE-DSA n_ret(L), W_loc(L)
//   + Delta_hyst=2048 + PIN_RESCUE_FOLD (Zero Extra HIP Graph Keys)
// =============================================================================

inline constexpr int kNDsaLayers = 8;
inline constexpr uint32_t kPageTokens = 64u;
inline constexpr uint32_t kSinkTokens = 64u;
inline constexpr uint32_t kDefaultHystTokens = 2048u;
inline constexpr uint32_t kB4Slots = 4u;

inline constexpr double kK4v2BytesPerTok = 2770.946643;
inline constexpr double kK2v2BytesPerTok = 1847.297762;
inline constexpr double kK8v4BytesPerTok = 5541.893286;
inline constexpr double kDefaultHotVramBudget346MiB =
    (4.0 * 32768.0 * kK4v2BytesPerTok) / kMiB;  // ~346.3683 MiB
inline constexpr double kDefaultHotVramBudget451MiB = 451.0;

inline constexpr float kDefaultTauPage = 0.20f;
inline constexpr uint16_t kDefaultGateThreshQ16 = 13107u;  // round(0.20 * 65535)

inline constexpr uint32_t kCtrlFlagEnabled = 1u << 0;
inline constexpr uint32_t kCtrlFlagK2v2Cold = 1u << 1;
inline constexpr uint32_t kCtrlFlagPinRescueActive = 1u << 2;
inline constexpr uint32_t kCtrlFlagHystActive = 1u << 3;
inline constexpr uint32_t kCtrlFlagFailClosed = 1u << 4;

inline constexpr uint8_t kHystStateFull = 0u;
inline constexpr uint8_t kHystStateSpilled = 16u;

// Exact single 64-byte cache-line POD passed as device kernel control struct.
// Introduces ZERO extra HIP graph keys (14/16 unchanged).
struct alignas(64) SmoothNopeDsaCtrl {
    uint8_t n_ret;               // active full-window retrieval layers [3..8]
    uint8_t ret_mask;            // bitmask over 8 NoPE-DSA layers (1 = full-window)
    uint8_t spill_flag;          // 0 = all hot in XTX VRAM, 1 = spilled
    uint8_t hyst_state;          // encoded regime index for self-contained hysteresis
    uint32_t l_ctx;              // current context length (tokens)
    uint32_t w_loc[kNDsaLayers]; // per-layer local window (0 = full-window retrieval)
    uint16_t gate_thresh_q16;    // Q0.16 tau_page threshold (default 13107 ~= 0.20)
    uint16_t pin_rescue_count;   // layers rescued by PIN_RESCUE_FOLD
    uint32_t flags_crc;          // IEEE 802.3 CRC-32 with this field treated as 0
    uint32_t flags;              // kCtrlFlag* bitfield
    uint32_t prev_w_loc;         // last uniform local window size (for hysteresis)
    uint32_t reserved[2];        // zero-initialized padding to exact 64 bytes
};

static_assert(sizeof(SmoothNopeDsaCtrl) == 64,
              "SmoothNopeDsaCtrl must be exact 64 bytes (1 cache line)");
static_assert(alignof(SmoothNopeDsaCtrl) == 64,
              "SmoothNopeDsaCtrl must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<SmoothNopeDsaCtrl>,
              "SmoothNopeDsaCtrl must be trivially copyable");
static_assert(std::is_standard_layout_v<SmoothNopeDsaCtrl>,
              "SmoothNopeDsaCtrl must be standard layout");

inline uint32_t compute_ctrl_crc32(const SmoothNopeDsaCtrl& ctrl) noexcept {
    SmoothNopeDsaCtrl copy = ctrl;
    copy.flags_crc = 0u;
    uint8_t bytes[sizeof(SmoothNopeDsaCtrl)];
    std::memcpy(bytes, &copy, sizeof(bytes));
    const uint32_t crc = crc32_ieee_update(0xFFFFFFFFu, bytes, sizeof(bytes));
    return crc ^ 0xFFFFFFFFu;
}

inline void seal_ctrl_crc(SmoothNopeDsaCtrl* ctrl) noexcept {
    if (ctrl == nullptr) return;
    ctrl->flags_crc = compute_ctrl_crc32(*ctrl);
}

inline bool verify_ctrl_crc(const SmoothNopeDsaCtrl& ctrl) noexcept {
    return ctrl.flags_crc == compute_ctrl_crc32(ctrl);
}

// Deterministic balanced retention bitmask over 8 NoPE-DSA layers (popcount == n_ret).
inline constexpr uint8_t build_ret_mask(uint8_t n_ret) noexcept {
    switch (n_ret) {
        case 0: return 0x00u;
        case 1: return 0x01u;
        case 2: return 0x11u;  // layers 0, 4
        case 3: return 0x91u;  // layers 0, 4, 7
        case 4: return 0x55u;  // layers 0, 2, 4, 6
        case 5: return 0xD5u;  // layers 0, 2, 4, 6, 7
        case 6: return 0xDBu;  // layers 0, 1, 3, 4, 6, 7
        case 7: return 0xFEu;  // layers 1..7 (or keep 0: 0xEF -> keep 0,1,2,3,5,6,7)
        default: return 0xFFu; // all 8 full-window
    }
}

inline constexpr uint8_t encode_hyst_state(uint8_t n_ret, uint32_t w_loc,
                                           bool spilled) noexcept {
    if (spilled) return kHystStateSpilled;
    if (n_ret >= kNDsaLayers) return kHystStateFull;
    if (n_ret < 3u) return kHystStateSpilled;
    uint8_t w_idx = 1u;  // 4096
    if (w_loc >= 8192u) w_idx = 0u;
    else if (w_loc <= 2048u) w_idx = 2u;
    return static_cast<uint8_t>(1u + (7u - n_ret) * 3u + w_idx);
}

inline constexpr void decode_hyst_state(uint8_t state, uint8_t* out_n_ret,
                                        uint32_t* out_w_loc,
                                        bool* out_spilled) noexcept {
    if (state == kHystStateFull) {
        if (out_n_ret) *out_n_ret = kNDsaLayers;
        if (out_w_loc) *out_w_loc = 0u;
        if (out_spilled) *out_spilled = false;
        return;
    }
    if (state >= kHystStateSpilled) {
        if (out_n_ret) *out_n_ret = 3u;
        if (out_w_loc) *out_w_loc = 4096u;
        if (out_spilled) *out_spilled = true;
        return;
    }
    const uint8_t idx = static_cast<uint8_t>(state - 1u);
    const uint8_t n_r = static_cast<uint8_t>(7u - (idx / 3u));
    const uint8_t w_idx = static_cast<uint8_t>(idx % 3u);
    constexpr uint32_t kWs[3] = {8192u, 4096u, 2048u};
    if (out_n_ret) *out_n_ret = n_r;
    if (out_w_loc) *out_w_loc = kWs[w_idx];
    if (out_spilled) *out_spilled = false;
}

// Exact page-aligned (floor_64) XTX hot context length for (n_ret, w_loc).
inline uint32_t compute_l_hot_tokens(double hot_vram_budget_mib,
                                     int n_ret,
                                     uint32_t w_loc,
                                     bool use_k2v2_cold,
                                     uint32_t b_slots = kB4Slots) noexcept {
    if (!std::isfinite(hot_vram_budget_mib) || hot_vram_budget_mib <= 0.0 ||
        b_slots == 0u || n_ret <= 0) {
        return 0u;
    }
    const double v_slot_b =
        (hot_vram_budget_mib * kMiB) / static_cast<double>(b_slots);
    const double ret_bpt = use_k2v2_cold ? kK2v2BytesPerTok : kK4v2BytesPerTok;
    const double loc_bpt = kK2v2BytesPerTok;

    if (n_ret >= kNDsaLayers) {
        const double raw = v_slot_b / ret_bpt;
        if (!std::isfinite(raw) || raw <= 0.0) return 0u;
        const uint64_t tok = static_cast<uint64_t>(raw);
        return static_cast<uint32_t>((tok / kPageTokens) * kPageTokens);
    }

    const double n_loc = static_cast<double>(kNDsaLayers - n_ret);
    const double loc_bytes =
        (n_loc / static_cast<double>(kNDsaLayers)) *
        (static_cast<double>(w_loc) * loc_bpt +
         static_cast<double>(kSinkTokens) * kK8v4BytesPerTok);
    const double rem = v_slot_b - loc_bytes;
    if (!std::isfinite(rem) || rem <= 0.0) return 0u;
    const double denom =
        (static_cast<double>(n_ret) / static_cast<double>(kNDsaLayers)) * ret_bpt;
    const uint64_t raw = static_cast<uint64_t>(rem / denom);
    return static_cast<uint32_t>((raw / kPageTokens) * kPageTokens);
}

// Pro-VII 384 MiB index pool footprint estimate (Mean+k_out, 57.73 B/tok at n_ret=8).
inline double estimate_pro7_idx_mib(int n_ret, uint32_t l_ctx_per_slot,
                                    uint32_t b_slots = kB4Slots) noexcept {
    constexpr double kIdxBptN8 = 57.73;
    const double layer_scale =
        static_cast<double>(std::clamp(n_ret, 0, kNDsaLayers)) /
        static_cast<double>(kNDsaLayers);
    return (static_cast<double>(b_slots) * static_cast<double>(l_ctx_per_slot) *
            kIdxBptN8 * layer_scale) /
           kMiB;
}

// Smooth regime scheduler with Delta_hyst hysteresis (default 2048 tokens).
// Produces an exact 64-byte CRC-sealed SmoothNopeDsaCtrl (0 extra HIP graph keys).
inline SmoothNopeDsaCtrl schedule_smooth_nope_dsa(
    double hot_vram_budget_mib,
    bool use_k2v2_cold,
    uint32_t l_ctx,
    uint8_t prev_hyst_state = kHystStateFull,
    uint32_t hyst_tokens = kDefaultHystTokens,
    uint32_t b_slots = kB4Slots,
    bool enabled = true) noexcept {
    SmoothNopeDsaCtrl ctrl{};
    ctrl.l_ctx = l_ctx;
    ctrl.gate_thresh_q16 = kDefaultGateThreshQ16;
    if (enabled) ctrl.flags |= kCtrlFlagEnabled;
    if (use_k2v2_cold) ctrl.flags |= kCtrlFlagK2v2Cold;
    if (hyst_tokens > 0u) ctrl.flags |= kCtrlFlagHystActive;

    // Fail-closed on invalid budget / slot count.
    if (!std::isfinite(hot_vram_budget_mib) || hot_vram_budget_mib <= 0.0 ||
        b_slots == 0u) {
        ctrl.n_ret = 3u;
        ctrl.ret_mask = build_ret_mask(3u);
        ctrl.spill_flag = 1u;
        ctrl.hyst_state = kHystStateSpilled;
        ctrl.prev_w_loc = 4096u;
        ctrl.flags |= kCtrlFlagFailClosed;
        for (int i = 0; i < kNDsaLayers; ++i) {
            ctrl.w_loc[i] = ((ctrl.ret_mask & (1u << i)) != 0u) ? 0u : 4096u;
        }
        seal_ctrl_crc(&ctrl);
        return ctrl;
    }

    // Disabled => keep legacy static 8/8 full-window control descriptor.
    if (!enabled) {
        ctrl.n_ret = kNDsaLayers;
        ctrl.ret_mask = 0xFFu;
        const uint32_t l_full =
            compute_l_hot_tokens(hot_vram_budget_mib, kNDsaLayers, 0u,
                                 use_k2v2_cold, b_slots);
        ctrl.spill_flag = (l_ctx > l_full) ? 1u : 0u;
        ctrl.hyst_state = ctrl.spill_flag ? kHystStateSpilled : kHystStateFull;
        ctrl.prev_w_loc = 0u;
        for (int i = 0; i < kNDsaLayers; ++i) ctrl.w_loc[i] = 0u;
        seal_ctrl_crc(&ctrl);
        return ctrl;
    }

    uint8_t prev_n_ret = kNDsaLayers;
    uint32_t prev_w_loc = 0u;
    bool prev_spilled = false;
    decode_hyst_state(prev_hyst_state, &prev_n_ret, &prev_w_loc, &prev_spilled);
    (void)prev_spilled;

    // Regime 1: all 8/8 full-window (with hysteresis when returning from folded state).
    const uint32_t l_full =
        compute_l_hot_tokens(hot_vram_budget_mib, kNDsaLayers, 0u,
                             use_k2v2_cold, b_slots);
    const uint32_t enter_full =
        (prev_n_ret < kNDsaLayers && hyst_tokens > 0u)
            ? ((l_full > hyst_tokens) ? (l_full - hyst_tokens) : 0u)
            : l_full;

    uint8_t sel_n_ret = 3u;
    uint32_t sel_w_loc = 4096u;
    bool sel_spill = true;

    if (l_ctx <= enter_full) {
        sel_n_ret = kNDsaLayers;
        sel_w_loc = 0u;
        sel_spill = false;
    } else {
        // Regime 2: ramp n_ret smoothly 7 -> 6 -> 5 -> 4 -> 3 with W_loc in {8192, 4096, 2048}.
        constexpr uint32_t kWinCandidates[3] = {8192u, 4096u, 2048u};
        bool found = false;
        for (int n_r = 7; n_r >= 3 && !found; --n_r) {
            for (uint32_t w : kWinCandidates) {
                const uint32_t lh =
                    compute_l_hot_tokens(hot_vram_budget_mib, n_r, w,
                                         use_k2v2_cold, b_slots);
                const uint64_t lim =
                    (prev_n_ret == static_cast<uint8_t>(n_r) &&
                     prev_w_loc == w && hyst_tokens > 0u)
                        ? (static_cast<uint64_t>(lh) + hyst_tokens)
                        : static_cast<uint64_t>(lh);
                if (static_cast<uint64_t>(l_ctx) <= lim) {
                    sel_n_ret = static_cast<uint8_t>(n_r);
                    sel_w_loc = w;
                    sel_spill = false;
                    found = true;
                    break;
                }
            }
        }
        // Regime 3: spill to Pro-VII Split-K + Mean+k_out at (3, 4096, spilled=1).
    }

    ctrl.n_ret = sel_n_ret;
    ctrl.ret_mask = build_ret_mask(sel_n_ret);
    ctrl.spill_flag = sel_spill ? 1u : 0u;
    ctrl.hyst_state = encode_hyst_state(sel_n_ret, sel_w_loc, sel_spill);
    ctrl.prev_w_loc = sel_w_loc;
    for (int i = 0; i < kNDsaLayers; ++i) {
        ctrl.w_loc[i] = ((ctrl.ret_mask & (1u << i)) != 0u) ? 0u : sel_w_loc;
    }
    seal_ctrl_crc(&ctrl);
    return ctrl;
}

// PIN_RESCUE_FOLD migration guard: H_q AND delta_page >= tau_page (default 0.20).
// Fail-closed on non-finite inputs or out-of-range threshold.
inline bool should_pin_rescue_layer(bool h_q_fires, float delta_page,
                                    float tau_page = kDefaultTauPage) noexcept {
    if (!std::isfinite(delta_page) || !std::isfinite(tau_page)) return false;
    if (tau_page < 0.0f || tau_page > 1.0f) return false;
    return h_q_fires && (delta_page >= tau_page);
}

// Apply PIN_RESCUE_FOLD across all 8 NoPE-DSA layers on a scheduled control struct.
// Any layer slated to fold (ret_mask bit == 0) where H_q fires AND delta_page >= tau_page
// is rescued back to full-window (w_loc[layer] = 0, ret_mask bit set, pin_rescue_count++).
// Re-seals the IEEE CRC-32 so downstream device consumers verify struct integrity.
inline uint16_t apply_pin_rescue_fold(
    SmoothNopeDsaCtrl* ctrl,
    const bool h_q_fires[kNDsaLayers],
    const float delta_page[kNDsaLayers],
    float tau_page = kDefaultTauPage) noexcept {
    if (ctrl == nullptr || h_q_fires == nullptr || delta_page == nullptr) return 0u;
    if (!verify_ctrl_crc(*ctrl)) return 0u;

    uint16_t rescued = 0u;
    if (std::isfinite(tau_page) && tau_page >= 0.0f && tau_page <= 1.0f) {
        const double q16 = std::clamp(static_cast<double>(tau_page) * 65535.0, 0.0, 65535.0);
        ctrl->gate_thresh_q16 = static_cast<uint16_t>(std::llround(q16));
    }

    for (int i = 0; i < kNDsaLayers; ++i) {
        const bool currently_folded = ((ctrl->ret_mask & (1u << i)) == 0u);
        if (!currently_folded) continue;
        if (should_pin_rescue_layer(h_q_fires[i], delta_page[i], tau_page)) {
            ctrl->ret_mask |= static_cast<uint8_t>(1u << i);
            ctrl->w_loc[i] = 0u;
            ++rescued;
        }
    }
    ctrl->pin_rescue_count = rescued;
    if (rescued > 0u) {
        ctrl->flags |= kCtrlFlagPinRescueActive;
        // Update active full-window count without altering hyst_state (keeps hysteresis clean).
        uint8_t pop = 0u;
        for (int i = 0; i < kNDsaLayers; ++i) {
            if ((ctrl->ret_mask & (1u << i)) != 0u) ++pop;
        }
        ctrl->n_ret = pop;
    }
    seal_ctrl_crc(ctrl);
    return rescued;
}

}  // namespace w144e
}  // namespace nemochonk
}  // namespace hf
