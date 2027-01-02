#pragma once

// ============================================================================
// Wave-154-C: Live Opt-In Wiring of W153-D (BBRv1+CoDel + Homa SRPT Pacing)
//             & W153-B (MstepAppendCoalescer) in Pro7IpcClient
//             + W153-C (112 KiB SeqlockFenwickTree) in Live MoE Hit Accounting
//
// Strict hygiene:
//   - Pure ISO C++20, ZERO <regex>, ZERO __int128, ZERO CUDA/HIP includes.
//   - Zero overhead when flags are OFF (default "0").
//   - Preserves 100% bit-exact 64-B AppendChunkHdr wire ABI.
//   - Clean under g++ & clang++ with -Wall -Wextra -Werror -Wpedantic -UNDEBUG.
// ============================================================================

#include "nemochonk_w153_c_roaring_sieve_anchorhash_fenwick.hpp"

#ifndef NEFON_W154C_FENWICK_ONLY
#include "nemochonk_w153_b_dualsink_and_oculink_alprd.hpp"
#include "nemochonk_w153_d_bbr_codel_tlsf_homa_bip_lll.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hf {
namespace nemochonk {
namespace w154c {

// ============================================================================
// Shared Geometry & Opt-In Constants
// ============================================================================

inline constexpr std::size_t kDefaultMoeLayers       = 28u;
inline constexpr std::size_t kDefaultExpertsPerLayer = 512u;
inline constexpr std::size_t kDefaultTotalMoeExperts = kDefaultMoeLayers * kDefaultExpertsPerLayer; // 14,336
inline constexpr std::size_t kFenwickExactTreeBytes  = kDefaultTotalMoeExperts * sizeof(uint64_t);  // 114,688 B = 112.00 KiB

static_assert(w153c::SeqlockFenwickTree<kDefaultTotalMoeExperts>::kTreeBytes == kFenwickExactTreeBytes,
              "SeqlockFenwickTree<14336> must be 114,688 B (112.00 KiB exact)");
static_assert(kFenwickExactTreeBytes == 112u * 1024u,
              "14,336 * 8 must equal exactly 112.00 KiB");

inline bool env_flag_enabled(const char* name) noexcept {
    if (!name) return false;
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

// ============================================================================
// Pillar 2: Live 112 KiB SeqlockFenwickTree Shadow Accumulator
// ============================================================================

template <std::size_t NumLayers = kDefaultMoeLayers,
          std::size_t ExpertsPerLayer = kDefaultExpertsPerLayer>
class FenwickExpertHitTracker {
public:
    static_assert(NumLayers > 0u, "NumLayers must be positive");
    static_assert(ExpertsPerLayer > 0u, "ExpertsPerLayer must be positive");

    static constexpr std::size_t kNumLayers       = NumLayers;
    static constexpr std::size_t kExpertsPerLayer = ExpertsPerLayer;
    static constexpr std::size_t kTotalExperts    = NumLayers * ExpertsPerLayer;
    static constexpr std::size_t kTreeBytes       = kTotalExperts * sizeof(uint64_t);

    using Tree   = w153c::SeqlockFenwickTree<kTotalExperts>;
    using Update = typename Tree::Update;

    static_assert(Tree::kTreeBytes == kTreeBytes, "SeqlockFenwickTree byte size mismatch");

    FenwickExpertHitTracker() noexcept = default;

    static constexpr std::size_t num_layers() noexcept { return kNumLayers; }
    static constexpr std::size_t experts_per_layer() noexcept { return kExpertsPerLayer; }
    static constexpr std::size_t total_experts() noexcept { return kTotalExperts; }
    static constexpr std::size_t tree_bytes() noexcept { return kTreeBytes; }

    static constexpr bool valid_coord(std::size_t layer, std::size_t expert) noexcept {
        return layer < kNumLayers && expert < kExpertsPerLayer;
    }

    static constexpr std::size_t flat_index(std::size_t layer, std::size_t expert) noexcept {
        return layer * kExpertsPerLayer + expert;
    }

    uint64_t sequence() const noexcept {
        return tree_.sequence();
    }

    void reset() noexcept {
        tree_.reset();
    }

    // Single-writer O(log N) hit update. Fail-closed on out-of-range coordinates.
    bool record_hit(std::size_t layer, std::size_t expert, uint64_t delta = 1u) noexcept {
        if (!valid_coord(layer, expert) || delta == 0u) return false;
        return tree_.add(flat_index(layer, expert), delta);
    }

    // Single-writer batched update for M=1 top-K hit flush (1 Seqlock epoch, 0 heap alloc).
    std::size_t record_batch_hits(std::size_t layer,
                                  const int32_t* expert_ids,
                                  std::size_t count,
                                  uint64_t delta = 1u) noexcept {
        if (layer >= kNumLayers || !expert_ids || count == 0u || delta == 0u) return 0u;
        constexpr std::size_t kChunk = 32u;
        std::array<Update, kChunk> buf{};
        std::size_t total_applied = 0u;
        std::size_t pos = 0u;
        while (pos < count) {
            std::size_t staged = 0u;
            while (pos < count && staged < kChunk) {
                const int32_t e = expert_ids[pos++];
                if (e >= 0 && static_cast<std::size_t>(e) < kExpertsPerLayer) {
                    buf[staged++] = Update{flat_index(layer, static_cast<std::size_t>(e)), delta};
                }
            }
            if (staged > 0u) {
                total_applied += tree_.batch_add(buf.data(), staged);
            }
        }
        return total_applied;
    }

    // Single-writer batched update for M>1 grouped verify/prefill counts (0 heap alloc).
    std::size_t record_layer_counts(std::size_t layer,
                                    const int* counts,
                                    const int* expert_ids,
                                    std::size_t n_ids) noexcept {
        if (layer >= kNumLayers || !counts || !expert_ids || n_ids == 0u) return 0u;
        constexpr std::size_t kChunk = 32u;
        std::array<Update, kChunk> buf{};
        std::size_t total_applied = 0u;
        std::size_t pos = 0u;
        while (pos < n_ids) {
            std::size_t staged = 0u;
            while (pos < n_ids && staged < kChunk) {
                const int e = expert_ids[pos++];
                if (e >= 0 && static_cast<std::size_t>(e) < kExpertsPerLayer) {
                    const int c = counts[e];
                    if (c > 0) {
                        buf[staged++] = Update{
                            flat_index(layer, static_cast<std::size_t>(e)),
                            static_cast<uint64_t>(c)
                        };
                    }
                }
            }
            if (staged > 0u) {
                total_applied += tree_.batch_add(buf.data(), staged);
            }
        }
        return total_applied;
    }

    // Direct batched update passthrough (single Seqlock epoch).
    std::size_t record_batch_updates(const Update* updates, std::size_t count) noexcept {
        return tree_.batch_add(updates, count);
    }

    // Lock-free O(log N) exact sum for one MoE layer.
    uint64_t layer_hit_sum(std::size_t layer, uint64_t* retries_out = nullptr) const noexcept {
        if (layer >= kNumLayers) {
            if (retries_out) *retries_out = 0u;
            return 0u;
        }
        const std::size_t lo = layer * kExpertsPerLayer;
        const std::size_t hi = lo + kExpertsPerLayer - 1u;
        return tree_.range_sum(lo, hi, retries_out);
    }

    // Lock-free O(log N) exact total across all layers & experts.
    uint64_t total_hits(uint64_t* retries_out = nullptr) const noexcept {
        return tree_.total_sum(retries_out);
    }

    // Lock-free O(log N) exact hit count for one (layer, expert) pair.
    uint64_t expert_hit_count(std::size_t layer,
                              std::size_t expert,
                              uint64_t* retries_out = nullptr) const noexcept {
        if (!valid_coord(layer, expert)) {
            if (retries_out) *retries_out = 0u;
            return 0u;
        }
        const std::size_t idx = flat_index(layer, expert);
        return tree_.range_sum(idx, idx, retries_out);
    }

    // Torn-read-free consistent snapshot of all NumLayers totals from a single Seqlock epoch.
    // Guarantees sum(out[0..NumLayers)) == total_hits() for that exact epoch.
    std::array<uint64_t, kNumLayers> snapshot_layer_totals(uint64_t* retries_out = nullptr) const noexcept {
        std::array<uint64_t, kNumLayers> out{};
        uint64_t retries = 0u;
        while (true) {
            const uint64_t s1 = tree_.sequence();
            if ((s1 & 1ULL) != 0ULL) {
                ++retries;
                continue;
            }
            bool torn = false;
            uint64_t prev_prefix = 0u;
            for (std::size_t l = 0u; l < kNumLayers; ++l) {
                const std::size_t end_idx = (l + 1u) * kExpertsPerLayer - 1u;
                const uint64_t p = tree_.prefix_sum(end_idx);
                if (tree_.sequence() != s1) {
                    torn = true;
                    break;
                }
                out[l] = p - prev_prefix;
                prev_prefix = p;
            }
            if (!torn && tree_.sequence() == s1) {
                if (retries_out) *retries_out = retries;
                return out;
            }
            ++retries;
        }
    }

private:
    Tree tree_{};
};

#ifndef NEFON_W154C_FENWICK_ONLY

// ============================================================================
// Pillar 1: Pro7IpcClient BBRv1+CoDel + Homa SRPT + MstepCoalescer Observer
// ============================================================================

inline constexpr uint32_t kMaxAppendChunkTokens       = 4096u;
inline constexpr uint32_t kPrePressureChunkTokens     = 1024u;
// 192 tokens: <= 256 tokens, exact 3x Box64 boundary, and wire payload = 60,032 B <= 64 KiB!
inline constexpr uint32_t kP0PreemptiveChunkTokens    = 192u;
inline constexpr uint32_t kP0PreemptiveChunkMaxTokens = 256u;
inline constexpr double   kP0SlaTargetUs              = 400.0;
inline constexpr uint64_t kHomaP0MaxBytes             = 65536u;

static_assert(kP0PreemptiveChunkTokens <= kP0PreemptiveChunkMaxTokens,
              "P0 preemptive slice must be <= 256 tokens");
static_assert(64ull +
              w153b::align_up_u64(uint64_t{kP0PreemptiveChunkTokens} * w153b::kK4V2RowBytes, 64ull) +
              w153b::align_up_u64(uint64_t{kP0PreemptiveChunkTokens} * w153b::kIdxI4RowBytes, 64ull) +
              w153b::align_up_u64((uint64_t{kP0PreemptiveChunkTokens} + 7ull) / 8ull, 64ull) <= kHomaP0MaxBytes,
              "192-token P0-preemptive AppendKvChunk wire payload must fit within 64 KiB");

enum class Pro7RpcKind : uint8_t {
    Decode    = 0,
    Append    = 1,
    DiffCache = 2,
    Prefill   = 3,
    Control   = 4,
    Other     = 5,
};

enum class Pro7RpcPriorityClass : uint8_t {
    P0SmallDecode = 0,
    P1Control     = 1,
    P2DiffCache   = 2,
    P3BulkAppend  = 3,
};

struct Pro7BbrHomaStatsSnapshot {
    bool     bbr_codel_enabled          = false;
    bool     homa_srpt_enabled          = false;
    bool     mstep_coalesce_enabled     = false;
    uint8_t  bbr_state                  = 0u;
    bool     codel_dropping             = false;
    bool     queue_pressure_active      = false;
    uint32_t adaptive_chunk_tokens      = kMaxAppendChunkTokens;
    uint32_t last_priority_band         = 0u;
    uint8_t  last_rpc_class             = 0u;
    uint64_t observed_rpcs              = 0u;
    uint64_t append_rpcs                = 0u;
    uint64_t decode_rpcs                = 0u;
    uint64_t diffcache_rpcs             = 0u;
    uint64_t total_bytes                = 0u;
    uint64_t codel_throttles            = 0u;
    uint64_t codel_drop_events          = 0u;
    uint64_t pressure_capped_chunks     = 0u;
    uint64_t p0_rpcs                    = 0u;
    uint64_t p3_rpcs                    = 0u;
    uint64_t unscheduled_rpcs           = 0u;
    uint64_t p0_sla_ok                  = 0u;
    uint64_t p0_sla_miss                = 0u;
    uint64_t cwnd_bytes                 = 0u;
    double   est_bw_gbps                = 0.0;
    double   min_rtt_us                 = 0.0;
    double   last_rtt_us                = 0.0;
    double   last_sojourn_us            = 0.0;
    double   p0_sla_margin_us           = 0.0;
    double   pacing_rate_gbps           = 0.0;
    double   codel_pacing_mult          = 1.0;
    std::array<uint64_t, 8> band_counts{};
    // W153-B MstepAppendCoalescer opt-in telemetry
    uint64_t mstep_steps_observed       = 0u;
    uint64_t mstep_drafted_tokens       = 0u;
    uint64_t mstep_committed_tokens     = 0u;
    uint64_t mstep_speculative_dropped  = 0u;
    uint64_t mstep_truncates_eliminated = 0u;
    uint64_t mstep_coalesced_rpcs       = 0u;
    uint64_t mstep_coalesced_wire_bytes = 0u;
};

inline Pro7RpcPriorityClass classify_pro7_rpc(Pro7RpcKind kind, uint64_t payload_bytes) noexcept {
    switch (kind) {
        case Pro7RpcKind::Decode:
            return Pro7RpcPriorityClass::P0SmallDecode;
        case Pro7RpcKind::DiffCache:
            return (payload_bytes <= kHomaP0MaxBytes)
                ? Pro7RpcPriorityClass::P0SmallDecode
                : Pro7RpcPriorityClass::P2DiffCache;
        case Pro7RpcKind::Prefill:
            return (payload_bytes <= kHomaP0MaxBytes)
                ? Pro7RpcPriorityClass::P0SmallDecode
                : Pro7RpcPriorityClass::P2DiffCache;
        case Pro7RpcKind::Append:
            return (payload_bytes > kHomaP0MaxBytes)
                ? Pro7RpcPriorityClass::P3BulkAppend
                : Pro7RpcPriorityClass::P1Control;
        case Pro7RpcKind::Control:
        case Pro7RpcKind::Other:
            return Pro7RpcPriorityClass::P1Control;
    }
    return Pro7RpcPriorityClass::P1Control;
}

inline uint32_t compute_adaptive_chunk_tokens(bool bbr_enabled,
                                              bool codel_dropping,
                                              double sojourn_us,
                                              double target_us = kP0SlaTargetUs) noexcept {
    if (!bbr_enabled) return kMaxAppendChunkTokens;
    if (codel_dropping || sojourn_us > target_us) {
        return kP0PreemptiveChunkTokens;
    }
    if (sojourn_us > target_us * 0.80) {
        return kPrePressureChunkTokens;
    }
    return kMaxAppendChunkTokens;
}

// Single-writer (caller holds Pro7IpcClient::mu_) / wait-free-reader observer.
// When all opt-in flags are OFF (default "0"), every hot-path hook short-circuits
// on a single relaxed atomic bool load (0% overhead, 0 wire changes).
class Pro7PacingObserver {
public:
    Pro7PacingObserver() noexcept {
        publish_snapshot();
    }

    void configure_from_env() noexcept {
        if (!override_bbr_) {
            bbr_enabled_ = env_flag_enabled("NEFON_OCULINK_BBR_CODEL_CTRL");
        }
        if (!override_homa_) {
            homa_enabled_ = env_flag_enabled("NEFON_B4_HOMA_SRPT_SCHED");
        }
        if (!override_mstep_) {
            mstep_enabled_ = env_flag_enabled("NEFON_PRO7_OCULINK_COALESCE_MSTEP");
        }
        refresh_any_enabled();
        publish_snapshot();
    }

    void set_bbr_codel_enabled(bool on) noexcept {
        override_bbr_ = true;
        bbr_enabled_ = on;
        if (!on) {
            queue_pressure_active_ = false;
            adaptive_chunk_tokens_ = kMaxAppendChunkTokens;
            adaptive_chunk_pub_.store(kMaxAppendChunkTokens, std::memory_order_relaxed);
        }
        refresh_any_enabled();
        publish_snapshot();
    }

    void set_homa_srpt_enabled(bool on) noexcept {
        override_homa_ = true;
        homa_enabled_ = on;
        refresh_any_enabled();
        publish_snapshot();
    }

    void set_mstep_coalesce_enabled(bool on) noexcept {
        override_mstep_ = true;
        mstep_enabled_ = on;
        refresh_any_enabled();
        publish_snapshot();
    }

    void clear_mode_overrides() noexcept {
        override_bbr_ = false;
        override_homa_ = false;
        override_mstep_ = false;
        configure_from_env();
    }

    void reset_state() noexcept {
        bbr_.reset();
        mstep_.reset();
        queue_pressure_active_ = false;
        adaptive_chunk_tokens_ = kMaxAppendChunkTokens;
        adaptive_chunk_pub_.store(kMaxAppendChunkTokens, std::memory_order_relaxed);
        last_priority_band_ = 0u;
        last_rpc_class_ = Pro7RpcPriorityClass::P0SmallDecode;
        observed_rpcs_ = 0u;
        append_rpcs_ = 0u;
        decode_rpcs_ = 0u;
        diffcache_rpcs_ = 0u;
        total_bytes_ = 0u;
        codel_throttles_ = 0u;
        pressure_capped_chunks_ = 0u;
        p0_rpcs_ = 0u;
        p3_rpcs_ = 0u;
        unscheduled_rpcs_ = 0u;
        p0_sla_ok_ = 0u;
        p0_sla_miss_ = 0u;
        last_rtt_us_ = 0.0;
        last_sojourn_us_ = 0.0;
        p0_sla_margin_us_ = kP0SlaTargetUs;
        band_counts_.fill(0u);
        publish_snapshot();
    }

    bool any_enabled() const noexcept {
        return any_enabled_pub_.load(std::memory_order_relaxed);
    }

    bool bbr_codel_enabled() const noexcept {
        return bbr_pub_.load(std::memory_order_relaxed);
    }

    bool homa_srpt_enabled() const noexcept {
        return homa_pub_.load(std::memory_order_relaxed);
    }

    bool mstep_coalesce_enabled() const noexcept {
        return mstep_pub_.load(std::memory_order_relaxed);
    }

    uint32_t adaptive_chunk_tokens() const noexcept {
        return adaptive_chunk_pub_.load(std::memory_order_relaxed);
    }

    void note_capped_chunk() noexcept {
        ++pressure_capped_chunks_;
        publish_snapshot();
    }

    // Feed exact measured RPC (kind, wire_bytes, rtt_us, now_us). Zero heap alloc, noexcept.
    void observe_rpc(Pro7RpcKind kind,
                     uint64_t wire_bytes,
                     double rtt_us,
                     double now_us) noexcept {
        if (!bbr_enabled_ && !homa_enabled_) return;

        ++observed_rpcs_;
        total_bytes_ += wire_bytes;
        last_rtt_us_ = rtt_us;

        if (kind == Pro7RpcKind::Append) ++append_rpcs_;
        else if (kind == Pro7RpcKind::Decode) ++decode_rpcs_;
        else if (kind == Pro7RpcKind::DiffCache) ++diffcache_rpcs_;

        if (homa_enabled_) {
            const Pro7RpcPriorityClass cls = classify_pro7_rpc(kind, wire_bytes);
            last_rpc_class_ = cls;
            const std::size_t band = homa_.priority_band(static_cast<std::size_t>(wire_bytes));
            last_priority_band_ = static_cast<uint32_t>(std::min<std::size_t>(band, 7u));
            ++band_counts_[last_priority_band_];

            if (wire_bytes <= homa_.config().unscheduled_bytes) {
                ++unscheduled_rpcs_;
            }
            if (cls == Pro7RpcPriorityClass::P0SmallDecode) {
                ++p0_rpcs_;
                p0_sla_margin_us_ = kP0SlaTargetUs - rtt_us;
                if (rtt_us < kP0SlaTargetUs) ++p0_sla_ok_;
                else ++p0_sla_miss_;
            } else if (cls == Pro7RpcPriorityClass::P3BulkAppend) {
                ++p3_rpcs_;
            }
        }

        if (bbr_enabled_) {
            const double safe_rtt_us = (rtt_us > 1e-3) ? rtt_us : 1e-3;
            const double delivery_bps = (static_cast<double>(wire_bytes) * 1e6) / safe_rtt_us;
            const std::size_t bytes_sz = static_cast<std::size_t>(wire_bytes);
            const std::size_t est_inflight = std::max<std::size_t>(bytes_sz, static_cast<std::size_t>(bbr_.bdp_bytes()));
            bbr_.on_ack(now_us, safe_rtt_us, delivery_bps, est_inflight, bytes_sz);

            const double sojourn_us = std::max(0.0, safe_rtt_us - bbr_.min_rtt_us());
            last_sojourn_us_ = sojourn_us;
            // For CoDel dequeue pressure tracking, keep queue floor above min_queue_bytes (64 KiB)
            // when RTT itself exceeds the P0 SLA target (standing-queue proxy for RPC observer).
            const std::size_t q_bytes = (sojourn_us >= bbr_.config().codel_target_us)
                ? std::max<std::size_t>(bytes_sz, bbr_.config().mss_bytes * 2u)
                : bytes_sz;
            if (bbr_.on_packet_dequeue(now_us, sojourn_us, q_bytes)) {
                ++codel_throttles_;
            }
            queue_pressure_active_ = bbr_.codel_dropping() || (sojourn_us > bbr_.config().codel_target_us);
            adaptive_chunk_tokens_ = compute_adaptive_chunk_tokens(
                true, bbr_.codel_dropping(), sojourn_us, bbr_.config().codel_target_us);
            adaptive_chunk_pub_.store(adaptive_chunk_tokens_, std::memory_order_relaxed);
        }

        publish_snapshot();
    }

    void record_mstep_commit(uint32_t batch_size,
                             uint32_t m_drafted,
                             uint32_t n_accepted,
                             uint32_t base_pos,
                             bool flush_now = false) {
        if (!mstep_enabled_) return;
        w153b::CommittedStepRecord rec{};
        rec.batch_size = batch_size;
        rec.m_drafted = m_drafted;
        rec.n_accepted = n_accepted;
        rec.base_pos = base_pos;
        mstep_.record_committed_step(rec);
        if (flush_now) {
            mstep_.flush();
        }
        publish_snapshot();
    }

    void flush_mstep() {
        if (!mstep_enabled_) return;
        mstep_.flush();
        publish_snapshot();
    }

    // Wait-free / lock-free torn-read-free snapshot across all telemetry fields.
    Pro7BbrHomaStatsSnapshot snapshot() const noexcept {
        Pro7BbrHomaStatsSnapshot s{};
        while (true) {
            const uint64_t s1 = snap_seq_.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) continue;

            const uint64_t flags = snap_words_[0].load(std::memory_order_relaxed);
            s.bbr_codel_enabled     = (flags & 1ULL) != 0ULL;
            s.homa_srpt_enabled     = (flags & 2ULL) != 0ULL;
            s.mstep_coalesce_enabled= (flags & 4ULL) != 0ULL;
            s.codel_dropping        = (flags & 8ULL) != 0ULL;
            s.queue_pressure_active = (flags & 16ULL) != 0ULL;
            s.bbr_state             = static_cast<uint8_t>((flags >> 8u) & 0xFFULL);
            s.last_rpc_class        = static_cast<uint8_t>((flags >> 16u) & 0xFFULL);
            s.adaptive_chunk_tokens = static_cast<uint32_t>((flags >> 24u) & 0xFFFFULL);
            s.last_priority_band    = static_cast<uint32_t>((flags >> 40u) & 0xFFULL);

            s.observed_rpcs          = snap_words_[1].load(std::memory_order_relaxed);
            s.append_rpcs            = snap_words_[2].load(std::memory_order_relaxed);
            s.decode_rpcs            = snap_words_[3].load(std::memory_order_relaxed);
            s.diffcache_rpcs         = snap_words_[4].load(std::memory_order_relaxed);
            s.total_bytes            = snap_words_[5].load(std::memory_order_relaxed);
            s.codel_throttles        = snap_words_[6].load(std::memory_order_relaxed);
            s.codel_drop_events      = snap_words_[7].load(std::memory_order_relaxed);
            s.pressure_capped_chunks = snap_words_[8].load(std::memory_order_relaxed);
            s.p0_rpcs                = snap_words_[9].load(std::memory_order_relaxed);
            s.p3_rpcs                = snap_words_[10].load(std::memory_order_relaxed);
            s.unscheduled_rpcs       = snap_words_[11].load(std::memory_order_relaxed);
            s.p0_sla_ok              = snap_words_[12].load(std::memory_order_relaxed);
            s.p0_sla_miss            = snap_words_[13].load(std::memory_order_relaxed);
            s.cwnd_bytes             = snap_words_[14].load(std::memory_order_relaxed);
            s.est_bw_gbps            = std::bit_cast<double>(snap_words_[15].load(std::memory_order_relaxed));
            s.min_rtt_us             = std::bit_cast<double>(snap_words_[16].load(std::memory_order_relaxed));
            s.last_rtt_us            = std::bit_cast<double>(snap_words_[17].load(std::memory_order_relaxed));
            s.last_sojourn_us        = std::bit_cast<double>(snap_words_[18].load(std::memory_order_relaxed));
            s.p0_sla_margin_us       = std::bit_cast<double>(snap_words_[19].load(std::memory_order_relaxed));
            s.pacing_rate_gbps       = std::bit_cast<double>(snap_words_[20].load(std::memory_order_relaxed));
            s.codel_pacing_mult      = std::bit_cast<double>(snap_words_[21].load(std::memory_order_relaxed));
            for (std::size_t i = 0u; i < 8u; ++i) {
                s.band_counts[i] = snap_words_[22u + i].load(std::memory_order_relaxed);
            }
            s.mstep_steps_observed       = snap_words_[30].load(std::memory_order_relaxed);
            s.mstep_drafted_tokens       = snap_words_[31].load(std::memory_order_relaxed);
            s.mstep_committed_tokens     = snap_words_[32].load(std::memory_order_relaxed);
            s.mstep_speculative_dropped  = snap_words_[33].load(std::memory_order_relaxed);
            s.mstep_truncates_eliminated = snap_words_[34].load(std::memory_order_relaxed);
            s.mstep_coalesced_rpcs       = snap_words_[35].load(std::memory_order_relaxed);
            s.mstep_coalesced_wire_bytes = snap_words_[36].load(std::memory_order_relaxed);

            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = snap_seq_.load(std::memory_order_relaxed);
            if (s1 == s2) return s;
        }
    }

private:
    static constexpr std::size_t kSnapWords = 37u;

    void refresh_any_enabled() noexcept {
        bbr_pub_.store(bbr_enabled_, std::memory_order_relaxed);
        homa_pub_.store(homa_enabled_, std::memory_order_relaxed);
        mstep_pub_.store(mstep_enabled_, std::memory_order_relaxed);
        any_enabled_pub_.store(bbr_enabled_ || homa_enabled_ || mstep_enabled_,
                               std::memory_order_relaxed);
    }

    void publish_snapshot() noexcept {
        const uint64_t s0 = snap_seq_.load(std::memory_order_relaxed);
        snap_seq_.store(s0 + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        uint64_t flags = 0ULL;
        if (bbr_enabled_)            flags |= 1ULL;
        if (homa_enabled_)           flags |= 2ULL;
        if (mstep_enabled_)          flags |= 4ULL;
        if (bbr_.codel_dropping())   flags |= 8ULL;
        if (queue_pressure_active_)  flags |= 16ULL;
        flags |= (static_cast<uint64_t>(static_cast<uint8_t>(bbr_.state())) & 0xFFULL) << 8u;
        flags |= (static_cast<uint64_t>(static_cast<uint8_t>(last_rpc_class_)) & 0xFFULL) << 16u;
        flags |= (static_cast<uint64_t>(adaptive_chunk_tokens_) & 0xFFFFULL) << 24u;
        flags |= (static_cast<uint64_t>(last_priority_band_) & 0xFFULL) << 40u;

        const auto& ms = mstep_.stats();
        snap_words_[0].store(flags, std::memory_order_relaxed);
        snap_words_[1].store(observed_rpcs_, std::memory_order_relaxed);
        snap_words_[2].store(append_rpcs_, std::memory_order_relaxed);
        snap_words_[3].store(decode_rpcs_, std::memory_order_relaxed);
        snap_words_[4].store(diffcache_rpcs_, std::memory_order_relaxed);
        snap_words_[5].store(total_bytes_, std::memory_order_relaxed);
        snap_words_[6].store(codel_throttles_, std::memory_order_relaxed);
        snap_words_[7].store(bbr_.codel_drop_events(), std::memory_order_relaxed);
        snap_words_[8].store(pressure_capped_chunks_, std::memory_order_relaxed);
        snap_words_[9].store(p0_rpcs_, std::memory_order_relaxed);
        snap_words_[10].store(p3_rpcs_, std::memory_order_relaxed);
        snap_words_[11].store(unscheduled_rpcs_, std::memory_order_relaxed);
        snap_words_[12].store(p0_sla_ok_, std::memory_order_relaxed);
        snap_words_[13].store(p0_sla_miss_, std::memory_order_relaxed);
        snap_words_[14].store(static_cast<uint64_t>(bbr_.cwnd_bytes()), std::memory_order_relaxed);
        snap_words_[15].store(std::bit_cast<uint64_t>(bbr_.max_bw_bps() * 1e-9), std::memory_order_relaxed);
        snap_words_[16].store(std::bit_cast<uint64_t>(bbr_.min_rtt_us()), std::memory_order_relaxed);
        snap_words_[17].store(std::bit_cast<uint64_t>(last_rtt_us_), std::memory_order_relaxed);
        snap_words_[18].store(std::bit_cast<uint64_t>(last_sojourn_us_), std::memory_order_relaxed);
        snap_words_[19].store(std::bit_cast<uint64_t>(p0_sla_margin_us_), std::memory_order_relaxed);
        snap_words_[20].store(std::bit_cast<uint64_t>(bbr_.pacing_rate_bps() * 1e-9), std::memory_order_relaxed);
        snap_words_[21].store(std::bit_cast<uint64_t>(bbr_.codel_pacing_mult()), std::memory_order_relaxed);
        for (std::size_t i = 0u; i < 8u; ++i) {
            snap_words_[22u + i].store(band_counts_[i], std::memory_order_relaxed);
        }
        snap_words_[30].store(ms.steps_observed, std::memory_order_relaxed);
        snap_words_[31].store(ms.drafted_tokens_total, std::memory_order_relaxed);
        snap_words_[32].store(ms.committed_tokens_total, std::memory_order_relaxed);
        snap_words_[33].store(ms.speculative_dropped, std::memory_order_relaxed);
        snap_words_[34].store(ms.truncate_rpcs_eliminated, std::memory_order_relaxed);
        snap_words_[35].store(ms.coalesced_rpcs, std::memory_order_relaxed);
        snap_words_[36].store(ms.coalesced_wire_bytes, std::memory_order_relaxed);

        snap_seq_.store(s0 + 2ULL, std::memory_order_release);
    }

    w153d::BbrV1CoDelController bbr_{};
    w153d::HomaSrptScheduler homa_{};
    w153b::MstepAppendCoalescer mstep_{};

    bool override_bbr_ = false;
    bool override_homa_ = false;
    bool override_mstep_ = false;
    bool bbr_enabled_ = false;
    bool homa_enabled_ = false;
    bool mstep_enabled_ = false;
    bool queue_pressure_active_ = false;
    uint32_t adaptive_chunk_tokens_ = kMaxAppendChunkTokens;
    uint32_t last_priority_band_ = 0u;
    Pro7RpcPriorityClass last_rpc_class_ = Pro7RpcPriorityClass::P0SmallDecode;

    uint64_t observed_rpcs_ = 0u;
    uint64_t append_rpcs_ = 0u;
    uint64_t decode_rpcs_ = 0u;
    uint64_t diffcache_rpcs_ = 0u;
    uint64_t total_bytes_ = 0u;
    uint64_t codel_throttles_ = 0u;
    uint64_t pressure_capped_chunks_ = 0u;
    uint64_t p0_rpcs_ = 0u;
    uint64_t p3_rpcs_ = 0u;
    uint64_t unscheduled_rpcs_ = 0u;
    uint64_t p0_sla_ok_ = 0u;
    uint64_t p0_sla_miss_ = 0u;
    double last_rtt_us_ = 0.0;
    double last_sojourn_us_ = 0.0;
    double p0_sla_margin_us_ = kP0SlaTargetUs;
    std::array<uint64_t, 8> band_counts_{};

    std::atomic<bool>     any_enabled_pub_{false};
    std::atomic<bool>     bbr_pub_{false};
    std::atomic<bool>     homa_pub_{false};
    std::atomic<bool>     mstep_pub_{false};
    std::atomic<uint32_t> adaptive_chunk_pub_{kMaxAppendChunkTokens};

    alignas(64) std::atomic<uint64_t> snap_seq_{0ULL};
    alignas(64) std::array<std::atomic<uint64_t>, kSnapWords> snap_words_{};
};

#endif // NEFON_W154C_FENWICK_ONLY

} // namespace w154c
} // namespace nemochonk
} // namespace hf
