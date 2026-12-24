#pragma once

// ============================================================================
// Wave-7D #4 — Paket #6 Prefill Planner & Workstation Preflight Doctor
// ----------------------------------------------------------------------------
// Header-only C++20, stdlib-only (0% GPU, ASan/UBSan clean).
//
// Part A: Superblock4096MoESorter (Paket #6 Lever C)
//   - Zero-allocation-per-call O(M_sb * K_e + E) CSR MoE router bucket sorter
//     for M_sb <= 4096 superblocks (top_k = 10) lifting RDNA3 WMMA 16-row tile
//     occupancy from ~75% (M=512 chunks) to ~94% (M=4096 superblocks).
//
// Part B: LayerStreamKvH2DSchedule (Paket #6 Lever B + DIG-MTP -72 MiB VRAM)
//   - Exact double-buffered PCIe 4.0 (24 GB/s) KV H2D overlap planner hiding
//     layer-L KV staging behind the 4 preceding GDP-H3 blocks (32 GDP + 8 DSA),
//     cutting 1M H2D 168 -> 84 ms and 131K H2D 168 -> 10.5 ms with 0 ms stall
//     when t_h2d(L) <= t_gdp_window, plus exact DIG-MTP (2048-window) VRAM
//     savings (-72.0 MiB at 1M by dropping the 9th idx_int4 layer).
//
// Part C: WorkstationPreflightDoctor
//   - Pure-logic diagnostic evaluator (inspired by upstream preflight_doctor.hpp
//     5be8b7d) tailored to RX 7900 XTX (24 GiB) + WSL2 + Ryzen 9 7950X3D:
//     catches missing HIP_VISIBLE_DEVICES=1 iGPU trap, WSL2 RAM < 40 GiB for
//     8M, > 8 threads crossing the 7950X3D 3D V-Cache CCD boundary, WSL2 9.5 GiB
//     pinned cap overflow without Door 2, and VRAM arena overshoot.
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::prefill_plan {

// ============================================================================
// Shared Architectural Constants (NemoChonk Core-v6 / RX 7900 XTX + 7950X3D)
// ============================================================================

inline constexpr uint32_t kMaxSuperblockTokens              = 4096u;
inline constexpr uint32_t kDefaultTopK                      = 10u;
inline constexpr uint32_t kDefaultNumExperts                = 352u; // Core-v6 REAP-352
inline constexpr uint32_t kStockNumExperts                  = 512u; // Stock NemoChonk-512
inline constexpr uint32_t kWmmaTileRows                     = 16u;  // RDNA3 WMMA 16-row tile

inline constexpr uint32_t kGdpBlocksTotal                   = 32u;
inline constexpr uint32_t kDsaLayersTrunk                   = 8u;
inline constexpr uint32_t kDsaLayersWithMtp                 = 9u;
inline constexpr uint32_t kGdpBlocksPerDsaWindow            = 4u;   // 32 / 8 = 4 GDP-H3 blocks per DSA

inline constexpr uint32_t kDefaultKvBytesPerTokPerLayer     = 240u; // WHT K4V2 exact payload
inline constexpr uint32_t kBaselineKvBytesPerTokPerLayer    = 480u; // Naive full-1M baseline (168 ms @ 24 GB/s)
inline constexpr uint32_t kDefaultIdxInt4BytesPerTokPerLayer = 72u; // INT4 WHT-128 exact payload (72 MiB @ 1M)
inline constexpr uint32_t kDefaultDigMtpWindow              = 2048u;
inline constexpr double   kDefaultPcieBwGBs                 = 24.0; // PCIe 4.0 x16 H2D (24 GB/s)

inline constexpr uint32_t kNative1MContext                  = 1048576u; // 2^20
inline constexpr uint32_t kExtrap4MContext                  = 4194304u; // 2^22
inline constexpr uint32_t kExtrap8MContext                  = 8388608u; // 2^23

inline constexpr double   kBytesPerMiB                      = 1024.0 * 1024.0;
inline constexpr double   kBytesPerGiB                      = 1024.0 * 1024.0 * 1024.0;

inline constexpr double   kRx7900XtxVramMiB                 = 24576.0; // 24 GiB nominal
inline constexpr double   kWsl2PinnedCapGiB                 = 9.5;     // Verified WSL2 zero-copy cap
inline constexpr double   kWsl2MinRam8MGiB                  = 40.0;    // Minimum WSL2 RAM for 8M
inline constexpr double   kDoor2PinnedStagingMiB            = 32.0;    // 2 x 16 MiB ping-pong slabs
inline constexpr uint32_t kRyzen7950X3DCcdCores             = 8u;      // Single 3D V-Cache CCD (CCD0)

// ============================================================================
// Part A: Superblock4096MoESorter (Paket #6 Lever C)
// ============================================================================

struct SuperblockSortStats {
    bool     valid                     = false;
    uint32_t num_tokens                = 0;
    uint32_t top_k                     = 0;
    uint32_t num_experts               = 0;
    uint32_t total_assignments         = 0;
    uint32_t active_experts            = 0;
    uint32_t wmma_tiles_total          = 0;
    uint32_t wmma_padded_rows          = 0;
    uint32_t wmma_wasted_rows          = 0;
    uint32_t max_expert_load           = 0;
    double   mean_active_load          = 0.0;
    double   wmma_occupancy            = 0.0; // exact active rows / padded 16-row WMMA rows
    double   ungrouped_chunk_occupancy = 0.0; // exact WMMA occupancy for reference chunk size (e.g. 512)
    double   occupancy_gain_pp         = 0.0; // (wmma_occupancy - ungrouped_chunk_occupancy) * 100
};

class Superblock4096MoESorter {
public:
    explicit Superblock4096MoESorter(uint32_t max_experts = kDefaultNumExperts,
                                     uint32_t max_tokens  = kMaxSuperblockTokens,
                                     uint32_t max_top_k   = kDefaultTopK)
        : max_experts_(std::max(1u, max_experts)),
          max_tokens_(std::max(1u, max_tokens)),
          max_top_k_(std::max(1u, max_top_k)),
          max_assignments_(static_cast<size_t>(max_tokens_) * static_cast<size_t>(max_top_k_)),
          expert_offsets_(static_cast<size_t>(max_experts_) + 1u, 0u),
          write_cursor_(static_cast<size_t>(max_experts_), 0u),
          chunk_counts_(static_cast<size_t>(max_experts_), 0u),
          sorted_token_ids_(max_assignments_, 0u),
          sorted_weights_(max_assignments_, 0.0f),
          sorted_slot_k_(max_assignments_, 0u) {}

    // Build compact CSR expert buckets:
    //   expert_offsets[0..num_experts], sorted_token_ids[0..M*K), sorted_weights[0..M*K)
    // Strictly O(M_sb * K_e + E) with ZERO dynamic heap allocations per call.
    //
    // Parameters:
    //   token_ids           - optional [num_tokens]; nullptr means implicit 0..num_tokens-1
    //   expert_ids          - required [num_tokens * top_k], row-major [t * top_k + k]
    //   weights             - required [num_tokens * top_k], row-major [t * top_k + k]
    //   num_tokens          - M_sb <= max_tokens()
    //   top_k               - K_e  <= max_top_k()
    //   num_experts         - E    <= max_experts() (0 => use max_experts())
    //   compare_chunk_size  - chunk size for ungrouped WMMA occupancy baseline (0 => skip)
    SuperblockSortStats sort(const uint32_t* token_ids,
                             const uint32_t* expert_ids,
                             const float*    weights,
                             uint32_t        num_tokens,
                             uint32_t        top_k               = kDefaultTopK,
                             uint32_t        num_experts         = 0u,
                             uint32_t        compare_chunk_size  = 512u) noexcept {
        SuperblockSortStats stats{};
        const uint32_t E = (num_experts == 0u) ? max_experts_ : num_experts;

        if (E == 0u || E > max_experts_ || num_tokens > max_tokens_ || top_k > max_top_k_) {
            last_num_experts_ = 0u;
            last_num_assignments_ = 0u;
            return stats;
        }

        const size_t total = static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k);
        if (total > max_assignments_) {
            last_num_experts_ = 0u;
            last_num_assignments_ = 0u;
            return stats;
        }
        if (total > 0u && (expert_ids == nullptr || weights == nullptr)) {
            last_num_experts_ = 0u;
            last_num_assignments_ = 0u;
            return stats;
        }

        // Zero histogram [0..E]
        uint32_t* offsets = expert_offsets_.data();
        std::fill_n(offsets, static_cast<size_t>(E) + 1u, 0u);

        // Pass 1: count assignments per expert, validating expert_id < E
        for (size_t i = 0; i < total; ++i) {
            const uint32_t e = expert_ids[i];
            if (e >= E) {
                last_num_experts_ = 0u;
                last_num_assignments_ = 0u;
                return stats;
            }
            ++offsets[e + 1u];
        }

        // Prefix sum + exact WMMA 16-row tile occupancy computation
        uint32_t* cursor = write_cursor_.data();
        uint32_t active = 0u;
        uint32_t tiles  = 0u;
        uint32_t max_ld = 0u;
        uint32_t running = 0u;

        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c = offsets[e + 1u];
            offsets[e] = running;
            cursor[e]  = running;
            running   += c;
            if (c > 0u) {
                ++active;
                tiles += (c + (kWmmaTileRows - 1u)) / kWmmaTileRows;
                if (c > max_ld) {
                    max_ld = c;
                }
            }
        }
        offsets[E] = running;

        // Pass 2: stable scatter into CSR expert buckets
        uint32_t* out_toks = sorted_token_ids_.data();
        float*    out_w    = sorted_weights_.data();
        uint16_t* out_k    = sorted_slot_k_.data();

        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const uint32_t tok = (token_ids != nullptr) ? token_ids[t] : t;
            const size_t base  = static_cast<size_t>(t) * static_cast<size_t>(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const size_t   idx = base + static_cast<size_t>(k);
                const uint32_t e   = expert_ids[idx];
                const uint32_t dst = cursor[e]++;
                out_toks[dst] = tok;
                out_w[dst]    = weights[idx];
                out_k[dst]    = static_cast<uint16_t>(k);
            }
        }

        last_num_experts_     = E;
        last_num_assignments_ = static_cast<uint32_t>(total);

        const uint32_t padded_rows = tiles * kWmmaTileRows;
        stats.valid             = true;
        stats.num_tokens        = num_tokens;
        stats.top_k             = top_k;
        stats.num_experts       = E;
        stats.total_assignments = static_cast<uint32_t>(total);
        stats.active_experts    = active;
        stats.wmma_tiles_total  = tiles;
        stats.wmma_padded_rows  = padded_rows;
        stats.wmma_wasted_rows  = (padded_rows >= stats.total_assignments)
                                      ? (padded_rows - stats.total_assignments)
                                      : 0u;
        stats.max_expert_load   = max_ld;
        stats.mean_active_load  = (active > 0u)
                                      ? (static_cast<double>(total) / static_cast<double>(active))
                                      : 0.0;
        stats.wmma_occupancy    = (padded_rows > 0u)
                                      ? (static_cast<double>(total) / static_cast<double>(padded_rows))
                                      : 0.0;

        if (compare_chunk_size > 0u && total > 0u) {
            stats.ungrouped_chunk_occupancy = compute_chunked_wmma_occupancy(
                expert_ids, num_tokens, top_k, E, compare_chunk_size);
            stats.occupancy_gain_pp =
                (stats.wmma_occupancy - stats.ungrouped_chunk_occupancy) * 100.0;
        }

        return stats;
    }

    // Compute exact WMMA 16-row tile occupancy if the same [num_tokens, top_k] routing
    // were dispatched as independent chunks of `chunk_size` tokens (zero dynamic alloc).
    double compute_chunked_wmma_occupancy(const uint32_t* expert_ids,
                                          uint32_t        num_tokens,
                                          uint32_t        top_k,
                                          uint32_t        num_experts,
                                          uint32_t        chunk_size) noexcept {
        if (expert_ids == nullptr || num_tokens == 0u || top_k == 0u ||
            num_experts == 0u || num_experts > max_experts_ || chunk_size == 0u) {
            return 0.0;
        }

        uint32_t* counts = chunk_counts_.data();
        uint64_t total_active_rows = 0u;
        uint64_t total_padded_rows = 0u;

        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += chunk_size) {
            const uint32_t t1 = std::min(num_tokens, t0 + chunk_size);
            std::fill_n(counts, static_cast<size_t>(num_experts), 0u);

            for (uint32_t t = t0; t < t1; ++t) {
                const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t e = expert_ids[base + static_cast<size_t>(k)];
                    if (e >= num_experts) {
                        return 0.0;
                    }
                    ++counts[e];
                }
            }

            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint32_t c = counts[e];
                if (c > 0u) {
                    total_active_rows += static_cast<uint64_t>(c);
                    total_padded_rows +=
                        static_cast<uint64_t>((c + (kWmmaTileRows - 1u)) / kWmmaTileRows) *
                        static_cast<uint64_t>(kWmmaTileRows);
                }
            }
        }

        return (total_padded_rows > 0u)
                   ? (static_cast<double>(total_active_rows) / static_cast<double>(total_padded_rows))
                   : 0.0;
    }

    // Zero-copy read-only views into reusable workspace buffers
    std::span<const uint32_t> expert_offsets() const noexcept {
        const size_t n = (last_num_experts_ > 0u) ? (static_cast<size_t>(last_num_experts_) + 1u) : 0u;
        return {expert_offsets_.data(), n};
    }

    std::span<const uint32_t> sorted_token_ids() const noexcept {
        return {sorted_token_ids_.data(), static_cast<size_t>(last_num_assignments_)};
    }

    std::span<const float> sorted_weights() const noexcept {
        return {sorted_weights_.data(), static_cast<size_t>(last_num_assignments_)};
    }

    std::span<const uint16_t> sorted_slot_k() const noexcept {
        return {sorted_slot_k_.data(), static_cast<size_t>(last_num_assignments_)};
    }

    // Slice of tokens/weights routed to a specific expert bucket `e`
    std::span<const uint32_t> expert_token_bucket(uint32_t e) const noexcept {
        if (e >= last_num_experts_) {
            return {};
        }
        const uint32_t begin = expert_offsets_[e];
        const uint32_t end   = expert_offsets_[e + 1u];
        return {sorted_token_ids_.data() + begin, static_cast<size_t>(end - begin)};
    }

    std::span<const float> expert_weight_bucket(uint32_t e) const noexcept {
        if (e >= last_num_experts_) {
            return {};
        }
        const uint32_t begin = expert_offsets_[e];
        const uint32_t end   = expert_offsets_[e + 1u];
        return {sorted_weights_.data() + begin, static_cast<size_t>(end - begin)};
    }

    uint32_t max_experts() const noexcept { return max_experts_; }
    uint32_t max_tokens() const noexcept { return max_tokens_; }
    uint32_t max_top_k() const noexcept { return max_top_k_; }
    size_t   workspace_bytes() const noexcept {
        return expert_offsets_.capacity() * sizeof(uint32_t) +
               write_cursor_.capacity() * sizeof(uint32_t) +
               chunk_counts_.capacity() * sizeof(uint32_t) +
               sorted_token_ids_.capacity() * sizeof(uint32_t) +
               sorted_weights_.capacity() * sizeof(float) +
               sorted_slot_k_.capacity() * sizeof(uint16_t);
    }

    // Exposed pointers for zero-reallocation invariance verification in unit tests
    const uint32_t* expert_offsets_storage_ptr() const noexcept { return expert_offsets_.data(); }
    const uint32_t* sorted_token_ids_storage_ptr() const noexcept { return sorted_token_ids_.data(); }
    const float*    sorted_weights_storage_ptr() const noexcept { return sorted_weights_.data(); }

private:
    uint32_t              max_experts_          = kDefaultNumExperts;
    uint32_t              max_tokens_           = kMaxSuperblockTokens;
    uint32_t              max_top_k_            = kDefaultTopK;
    size_t                max_assignments_      = 0u;
    uint32_t              last_num_experts_     = 0u;
    uint32_t              last_num_assignments_ = 0u;

    std::vector<uint32_t> expert_offsets_;
    std::vector<uint32_t> write_cursor_;
    std::vector<uint32_t> chunk_counts_;
    std::vector<uint32_t> sorted_token_ids_;
    std::vector<float>    sorted_weights_;
    std::vector<uint16_t> sorted_slot_k_;
};

// ============================================================================
// Part B: LayerStreamKvH2DSchedule (Paket #6 Lever B + DIG-MTP -72 MiB VRAM)
// ============================================================================

struct LayerStreamConfig {
    uint32_t seq_len                             = kNative1MContext;
    uint32_t max_ctx_len                         = kNative1MContext;
    uint32_t num_gdp_blocks                      = kGdpBlocksTotal;
    uint32_t num_dsa_layers                      = kDsaLayersTrunk;
    uint32_t gdp_blocks_per_window               = kGdpBlocksPerDsaWindow;
    uint32_t kv_bytes_per_tok_per_layer          = kDefaultKvBytesPerTokPerLayer;
    uint32_t baseline_kv_bytes_per_tok_per_layer = kBaselineKvBytesPerTokPerLayer;
    uint32_t idx_int4_bytes_per_tok_per_layer    = kDefaultIdxInt4BytesPerTokPerLayer;
    double   pcie_bw_gb_s                        = kDefaultPcieBwGBs;
    double   gdp_block_compute_ms                = 12.0; // ~48 ms window per 4 GDP-H3 blocks @ M_sb=4096
    bool     enable_dig_mtp                      = true;
    uint32_t dig_mtp_window                      = kDefaultDigMtpWindow;
    uint32_t mtp_dsa_topk                        = kDefaultDigMtpWindow;
    bool     has_mtp_layer                       = true;
    bool     prefetch_layer0_overlapped          = true;
};

struct LayerH2DSlot {
    uint32_t dsa_layer              = 0;
    uint8_t  ping_pong_buf          = 0; // strictly alternates 0 / 1 (double-buffered)
    uint32_t gdp_window_start_block = 0;
    uint32_t gdp_window_blocks      = 0;
    uint64_t kv_bytes               = 0;
    double   t_h2d_ms               = 0.0;
    double   t_gdp_window_ms        = 0.0;
    double   stall_ms               = 0.0; // max(0, t_h2d_ms - t_gdp_window_ms)
    double   slack_ms               = 0.0; // t_gdp_window_ms - t_h2d_ms
    bool     hidden                 = false;
};

struct DigMtpVramDelta {
    uint64_t idx_vram_before_bytes = 0;
    uint64_t idx_vram_after_bytes  = 0;
    int64_t  idx_vram_delta_bytes  = 0; // negative = VRAM saved (e.g., -75,497,472 B = -72.0 MiB)
    double   idx_vram_before_mib   = 0.0;
    double   idx_vram_after_mib    = 0.0;
    double   idx_vram_delta_mib    = 0.0; // exact -72.0 MiB at 1M when 9th idx_int4 layer is dropped
    double   idx_vram_saved_mib    = 0.0; // exact +72.0 MiB at 1M
    bool     mtp_idx_layer_dropped = false;
};

struct LayerStreamScheduleResult {
    bool                      valid                    = false;
    uint32_t                  seq_len                  = 0;
    uint32_t                  max_ctx_len              = 0;
    uint64_t                  kv_bytes_per_layer       = 0;
    uint64_t                  kv_bytes_all_layers      = 0;
    uint64_t                  double_buffer_vram_bytes = 0;
    double                    double_buffer_vram_mib   = 0.0;
    double                    baseline_total_h2d_ms    = 0.0; // static full-1M baseline (~168 ms)
    double                    streamed_total_h2d_ms    = 0.0; // active-seq K4V2 (~84 ms @ 1M, ~10.5 ms @ 131K)
    double                    h2d_speedup              = 0.0;
    double                    total_stall_ms           = 0.0;
    double                    max_layer_h2d_ms         = 0.0;
    double                    min_gdp_window_ms        = 0.0;
    bool                      zero_stall               = false;
    DigMtpVramDelta           dig_mtp{};
    std::vector<LayerH2DSlot> slots;
};

class LayerStreamKvH2DSchedule {
public:
    static constexpr double compute_h2d_ms(uint64_t bytes,
                                           double   pcie_bw_gb_s = kDefaultPcieBwGBs) noexcept {
        if (pcie_bw_gb_s <= 0.0) {
            return 0.0;
        }
        // Decimal GB/s (10^9 B/s) -> bytes / (GB/s * 10^6) = ms
        return static_cast<double>(bytes) / (pcie_bw_gb_s * 1.0e6);
    }

    static DigMtpVramDelta compute_dig_mtp_vram_delta(
        uint32_t max_ctx_len,
        uint32_t num_dsa_layers    = kDsaLayersTrunk,
        bool     has_mtp_layer     = true,
        bool     enable_dig_mtp    = true,
        uint32_t dig_mtp_window    = kDefaultDigMtpWindow,
        uint32_t mtp_dsa_topk      = kDefaultDigMtpWindow,
        uint32_t idx_bytes_per_tok = kDefaultIdxInt4BytesPerTokPerLayer) noexcept {
        DigMtpVramDelta d{};
        const uint64_t layer_bytes =
            static_cast<uint64_t>(max_ctx_len) * static_cast<uint64_t>(idx_bytes_per_tok);
        const uint64_t trunk_bytes = layer_bytes * static_cast<uint64_t>(num_dsa_layers);
        const uint64_t mtp_before  = has_mtp_layer ? layer_bytes : 0ull;

        d.idx_vram_before_bytes = trunk_bytes + mtp_before;

        uint64_t mtp_after = mtp_before;
        if (has_mtp_layer && enable_dig_mtp) {
            if (dig_mtp_window <= mtp_dsa_topk) {
                // DIG-MTP attends densely over <= 2048 window -> 9th idx_int4 layer is 100% dropped!
                mtp_after = 0ull;
                d.mtp_idx_layer_dropped = true;
            } else {
                const uint32_t eff_window = std::min(dig_mtp_window, max_ctx_len);
                mtp_after = static_cast<uint64_t>(eff_window) * static_cast<uint64_t>(idx_bytes_per_tok);
                d.mtp_idx_layer_dropped = false;
            }
        }

        d.idx_vram_after_bytes = trunk_bytes + mtp_after;
        d.idx_vram_delta_bytes =
            static_cast<int64_t>(d.idx_vram_after_bytes) -
            static_cast<int64_t>(d.idx_vram_before_bytes);
        d.idx_vram_before_mib = static_cast<double>(d.idx_vram_before_bytes) / kBytesPerMiB;
        d.idx_vram_after_mib  = static_cast<double>(d.idx_vram_after_bytes) / kBytesPerMiB;
        d.idx_vram_delta_mib  = static_cast<double>(d.idx_vram_delta_bytes) / kBytesPerMiB;
        d.idx_vram_saved_mib  = -d.idx_vram_delta_mib;
        return d;
    }

    static LayerStreamScheduleResult plan(const LayerStreamConfig& cfg) {
        LayerStreamScheduleResult res{};
        if (cfg.seq_len == 0u || cfg.max_ctx_len == 0u || cfg.seq_len > cfg.max_ctx_len ||
            cfg.num_dsa_layers == 0u || cfg.kv_bytes_per_tok_per_layer == 0u ||
            !std::isfinite(cfg.pcie_bw_gb_s) || cfg.pcie_bw_gb_s <= 0.0 ||
            !std::isfinite(cfg.gdp_block_compute_ms) || cfg.gdp_block_compute_ms < 0.0) {
            return res;
        }

        res.valid       = true;
        res.seq_len     = cfg.seq_len;
        res.max_ctx_len = cfg.max_ctx_len;

        res.kv_bytes_per_layer =
            static_cast<uint64_t>(cfg.seq_len) * static_cast<uint64_t>(cfg.kv_bytes_per_tok_per_layer);
        res.kv_bytes_all_layers =
            res.kv_bytes_per_layer * static_cast<uint64_t>(cfg.num_dsa_layers);
        res.double_buffer_vram_bytes = res.kv_bytes_per_layer * 2ull;
        res.double_buffer_vram_mib =
            static_cast<double>(res.double_buffer_vram_bytes) / kBytesPerMiB;

        const uint64_t baseline_bytes =
            static_cast<uint64_t>(cfg.max_ctx_len) *
            static_cast<uint64_t>(cfg.baseline_kv_bytes_per_tok_per_layer) *
            static_cast<uint64_t>(cfg.num_dsa_layers);
        res.baseline_total_h2d_ms = compute_h2d_ms(baseline_bytes, cfg.pcie_bw_gb_s);

        res.slots.reserve(cfg.num_dsa_layers);

        const uint32_t nominal_window =
            (cfg.gdp_blocks_per_window > 0u)
                ? cfg.gdp_blocks_per_window
                : (cfg.num_gdp_blocks / cfg.num_dsa_layers);

        double total_h2d_ms   = 0.0;
        double total_stall_ms = 0.0;
        double max_h2d_ms     = 0.0;
        double min_window_ms  = std::numeric_limits<double>::infinity();
        bool   all_hidden     = true;

        for (uint32_t l = 0u; l < cfg.num_dsa_layers; ++l) {
            LayerH2DSlot slot{};
            slot.dsa_layer     = l;
            slot.ping_pong_buf = static_cast<uint8_t>(l & 1u);

            // Distribute preceding GDP-H3 blocks across the 8 DSA layers (4 GDP blocks per window for 32/8).
            const uint32_t start_blk = l * nominal_window;
            uint32_t window_blks = nominal_window;
            if (start_blk >= cfg.num_gdp_blocks) {
                window_blks = 0u;
            } else if (start_blk + window_blks > cfg.num_gdp_blocks) {
                window_blks = cfg.num_gdp_blocks - start_blk;
            }
            if (l == 0u && !cfg.prefetch_layer0_overlapped) {
                window_blks = 0u;
            }

            slot.gdp_window_start_block = start_blk;
            slot.gdp_window_blocks      = window_blks;
            slot.kv_bytes               = res.kv_bytes_per_layer;
            slot.t_h2d_ms               = compute_h2d_ms(slot.kv_bytes, cfg.pcie_bw_gb_s);
            slot.t_gdp_window_ms        = static_cast<double>(window_blks) * cfg.gdp_block_compute_ms;
            slot.slack_ms               = slot.t_gdp_window_ms - slot.t_h2d_ms;
            slot.stall_ms               = (slot.t_h2d_ms > slot.t_gdp_window_ms)
                                              ? (slot.t_h2d_ms - slot.t_gdp_window_ms)
                                              : 0.0;
            slot.hidden                 = (slot.t_h2d_ms <= slot.t_gdp_window_ms);

            total_h2d_ms   += slot.t_h2d_ms;
            total_stall_ms += slot.stall_ms;
            if (slot.t_h2d_ms > max_h2d_ms) {
                max_h2d_ms = slot.t_h2d_ms;
            }
            if (slot.t_gdp_window_ms < min_window_ms) {
                min_window_ms = slot.t_gdp_window_ms;
            }
            all_hidden = all_hidden && slot.hidden;

            res.slots.push_back(slot);
        }

        res.streamed_total_h2d_ms = total_h2d_ms;
        res.h2d_speedup           = (total_h2d_ms > 0.0) ? (res.baseline_total_h2d_ms / total_h2d_ms) : 0.0;
        res.total_stall_ms        = total_stall_ms;
        res.max_layer_h2d_ms      = max_h2d_ms;
        res.min_gdp_window_ms     = std::isfinite(min_window_ms) ? min_window_ms : 0.0;
        res.zero_stall            = all_hidden && (total_stall_ms == 0.0);

        res.dig_mtp = compute_dig_mtp_vram_delta(cfg.max_ctx_len,
                                                 cfg.num_dsa_layers,
                                                 cfg.has_mtp_layer,
                                                 cfg.enable_dig_mtp,
                                                 cfg.dig_mtp_window,
                                                 cfg.mtp_dsa_topk,
                                                 cfg.idx_int4_bytes_per_tok_per_layer);
        return res;
    }

    static constexpr double estimate_prefill_minutes(double   superblock_compute_ms,
                                                     double   stall_per_superblock_ms,
                                                     uint32_t total_tokens      = kNative1MContext,
                                                     uint32_t superblock_tokens = kMaxSuperblockTokens) noexcept {
        if (superblock_tokens == 0u || total_tokens == 0u) {
            return 0.0;
        }
        const uint32_t num_superblocks =
            (total_tokens + superblock_tokens - 1u) / superblock_tokens;
        const double total_ms =
            static_cast<double>(num_superblocks) * (superblock_compute_ms + stall_per_superblock_ms);
        return total_ms / 60000.0;
    }
};

// ============================================================================
// Part C: WorkstationPreflightDoctor (RX 7900 XTX + WSL2 + 7950X3D)
// ============================================================================

enum class CheckStatus : uint8_t {
    Pass = 0,
    Warn = 1,
    Fail = 2,
};

inline constexpr const char* to_string(CheckStatus s) noexcept {
    switch (s) {
        case CheckStatus::Pass: return "PASS";
        case CheckStatus::Warn: return "WARN";
        case CheckStatus::Fail: return "FAIL";
    }
    return "UNKNOWN";
}

struct WorkstationProbeMetrics {
    double      wsl_ram_gib           = 47.04;
    double      pinned_budget_gib     = kWsl2PinnedCapGiB;
    double      vram_total_mib        = kRx7900XtxVramMiB;
    uint32_t    target_ctx            = kNative1MContext;
    uint32_t    kv_bytes_per_tok      = kDefaultKvBytesPerTokPerLayer;
    bool        enable_door2          = false;
    std::string hip_visible_devices   = "1";
    uint32_t    cpu_threads           = kRyzen7950X3DCcdCores;

    // Optional workstation tuning parameters (Core-v6 RX 7900 XTX defaults)
    double      vram_arena_mib        = 23300.0;
    double      vram_weights_mib      = 20000.0;
    double      vram_headroom_min_mib = 512.0;
    uint32_t    num_dsa_layers        = kDsaLayersTrunk;
    bool        has_mtp_layer         = true;
    bool        enable_dig_mtp        = true;
    uint32_t    idx_bytes_per_tok     = kDefaultIdxInt4BytesPerTokPerLayer;
    bool        igpu_present          = true;
};

struct PreflightCheck {
    std::string id;
    CheckStatus status = CheckStatus::Pass;
    std::string summary;
    std::string remediation;
};

struct PreflightReport {
    CheckStatus                 overall_status            = CheckStatus::Pass;
    uint32_t                    pass_count                = 0;
    uint32_t                    warn_count                = 0;
    uint32_t                    fail_count                = 0;
    double                      estimated_vram_mib        = 0.0;
    double                      estimated_host_pageable_gib = 0.0;
    double                      estimated_host_pinned_gib = 0.0;
    std::vector<PreflightCheck> checks;

    bool ok() const noexcept { return fail_count == 0u; }
    bool clean_pass() const noexcept { return fail_count == 0u && warn_count == 0u; }

    const PreflightCheck* find(std::string_view id) const noexcept {
        for (const auto& c : checks) {
            if (c.id == id) {
                return &c;
            }
        }
        return nullptr;
    }

    std::string format_summary() const {
        std::ostringstream oss;
        oss << "WorkstationPreflightDoctor [" << to_string(overall_status) << "] "
            << "pass=" << pass_count << " warn=" << warn_count << " fail=" << fail_count
            << " | est_vram=" << static_cast<uint64_t>(std::llround(estimated_vram_mib)) << " MiB"
            << " | host_pageable=" << estimated_host_pageable_gib << " GiB"
            << " | host_pinned=" << estimated_host_pinned_gib << " GiB\n";
        for (const auto& c : checks) {
            oss << "  [" << to_string(c.status) << "] " << c.id << ": " << c.summary;
            if (!c.remediation.empty()) {
                oss << " -> " << c.remediation;
            }
            oss << "\n";
        }
        return oss.str();
    }
};

class WorkstationPreflightDoctor {
public:
    static WorkstationProbeMetrics rx7900xtx_wsl2_1m_profile() {
        WorkstationProbeMetrics m{};
        m.wsl_ram_gib         = 47.04;
        m.pinned_budget_gib   = kWsl2PinnedCapGiB;
        m.vram_total_mib      = kRx7900XtxVramMiB;
        m.target_ctx          = kNative1MContext;
        m.kv_bytes_per_tok    = kDefaultKvBytesPerTokPerLayer;
        m.enable_door2        = false;
        m.hip_visible_devices = "1";
        m.cpu_threads         = kRyzen7950X3DCcdCores;
        return m;
    }

    static WorkstationProbeMetrics rx7900xtx_wsl2_8m_profile() {
        WorkstationProbeMetrics m = rx7900xtx_wsl2_1m_profile();
        m.target_ctx   = kExtrap8MContext;
        m.enable_door2 = true;
        return m;
    }

    static PreflightReport evaluate(const WorkstationProbeMetrics& m) {
        PreflightReport report{};

        auto add_check = [&](std::string id,
                             CheckStatus status,
                             std::string summary,
                             std::string remediation = {}) {
            switch (status) {
                case CheckStatus::Pass: ++report.pass_count; break;
                case CheckStatus::Warn: ++report.warn_count; break;
                case CheckStatus::Fail: ++report.fail_count; break;
            }
            if (static_cast<uint8_t>(status) > static_cast<uint8_t>(report.overall_status)) {
                report.overall_status = status;
            }
            report.checks.push_back(PreflightCheck{
                std::move(id), status, std::move(summary), std::move(remediation)});
        };

        // ---- 1. HIP_VISIBLE_DEVICES / iGPU Trap ----
        {
            const std::string hip_dev = trim_ascii(m.hip_visible_devices);
            if (hip_dev.empty()) {
                add_check(
                    "hip_visible_devices",
                    CheckStatus::Fail,
                    "HIP_VISIBLE_DEVICES is empty/unset (Ryzen 7950X3D iGPU trap)",
                    "Export HIP_VISIBLE_DEVICES=1 to pin the discrete RX 7900 XTX and avoid binding to the integrated RDNA2 iGPU.");
            } else if (m.igpu_present && hip_dev == "0") {
                add_check(
                    "hip_visible_devices",
                    CheckStatus::Warn,
                    "HIP_VISIBLE_DEVICES=0 while iGPU is present may select integrated RDNA2 graphics",
                    "Use HIP_VISIBLE_DEVICES=1 on dual-GPU hosts (or set igpu_present=false if WSL2 /dev/dxg hides the iGPU).");
            } else if (m.igpu_present && hip_dev.find(',') != std::string::npos) {
                add_check(
                    "hip_visible_devices",
                    CheckStatus::Warn,
                    "HIP_VISIBLE_DEVICES='" + hip_dev + "' exposes multiple GPUs including iGPU",
                    "Pin a single discrete GPU ordinal (HIP_VISIBLE_DEVICES=1).");
            } else {
                add_check(
                    "hip_visible_devices",
                    CheckStatus::Pass,
                    "Discrete GPU pinned via HIP_VISIBLE_DEVICES=" + hip_dev);
            }
        }

        // ---- Precompute exact KV / Indexer / VRAM footprints ----
        const uint32_t active_kv_layers =
            m.num_dsa_layers + ((m.has_mtp_layer && !m.enable_dig_mtp) ? 1u : 0u);
        const uint32_t active_idx_layers =
            m.num_dsa_layers + ((m.has_mtp_layer && !m.enable_dig_mtp) ? 1u : 0u);

        const double kv_total_bytes =
            static_cast<double>(active_kv_layers) *
            static_cast<double>(m.target_ctx) *
            static_cast<double>(m.kv_bytes_per_tok);
        const double kv_total_gib = kv_total_bytes / kBytesPerGiB;

        const double idx_total_bytes =
            static_cast<double>(active_idx_layers) *
            static_cast<double>(m.target_ctx) *
            static_cast<double>(m.idx_bytes_per_tok);
        const double idx_total_mib = idx_total_bytes / kBytesPerMiB;
        const double idx_total_gib = idx_total_bytes / kBytesPerGiB;

        const bool idx_spills_to_host = (m.target_ctx > kNative1MContext);

        double host_pageable_gib = 0.0;
        double host_pinned_gib   = 0.0;
        if (m.enable_door2) {
            // Door 2: pageable DDR5 LazyChunkedKvPool + fixed 32 MiB pinned staging ring
            host_pageable_gib = kv_total_gib;
            host_pinned_gib   = kDoor2PinnedStagingMiB / 1024.0;
            if (idx_spills_to_host) {
                // Split-ORVQ / INT4 indexer lives in host RAM; cap pinned portion at <= 4.5 GiB
                host_pinned_gib += idx_total_gib;
            }
        } else {
            // Door 1: zero-copy pinned KV + (for >1M) pinned indexer
            host_pinned_gib = kv_total_gib + (idx_spills_to_host ? idx_total_gib : 0.0);
        }

        // Resident VRAM estimate: weights + (<=1M VRAM idx_int4) + KV staging/hot-cache
        const double kv_per_layer_mib =
            (static_cast<double>(m.target_ctx) * static_cast<double>(m.kv_bytes_per_tok)) / kBytesPerMiB;
        const double vram_kv_staging_mib = m.enable_door2
            ? (static_cast<double>(m.num_dsa_layers) * 32768.0 * static_cast<double>(m.kv_bytes_per_tok) / kBytesPerMiB)
            : std::min(2.0 * kv_per_layer_mib, 512.0);
        const double vram_idx_mib = idx_spills_to_host
            ? (m.enable_door2 ? 512.0 : 0.0) // <= 512 MiB Split-ORVQ L1 sketch in VRAM for 8M Door 2
            : idx_total_mib;
        const double est_vram_mib = m.vram_weights_mib + vram_idx_mib + vram_kv_staging_mib;

        report.estimated_vram_mib          = est_vram_mib;
        report.estimated_host_pageable_gib = host_pageable_gib;
        report.estimated_host_pinned_gib   = host_pinned_gib;

        // ---- 2. WSL2 Host RAM Capacity ----
        {
            if (!std::isfinite(m.wsl_ram_gib) || m.wsl_ram_gib <= 0.0) {
                add_check(
                    "wsl2_ram_cap",
                    CheckStatus::Fail,
                    "Invalid WSL2 RAM probe value",
                    "Verify /proc/meminfo inside WSL2.");
            } else if (m.target_ctx > kExtrap4MContext) {
                // 8M context tier requires >= 40 GiB WSL2 RAM
                if (m.wsl_ram_gib < kWsl2MinRam8MGiB) {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Fail,
                        format_buf("WSL2 RAM %.2f GiB < %.1f GiB minimum required for %u-token (8M) context",
                                   m.wsl_ram_gib, kWsl2MinRam8MGiB, m.target_ctx),
                        "Increase memory in %USERPROFILE%\\.wslconfig to >= 47 GiB and restart WSL2.");
                } else if (m.wsl_ram_gib < 44.0) {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Warn,
                        format_buf("WSL2 RAM %.2f GiB meets 40 GiB floor for 8M but has tight page-cache headroom",
                                   m.wsl_ram_gib),
                        "Recommend >= 47 GiB WSL2 RAM for sustained 8M sessions.");
                } else {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Pass,
                        format_buf("WSL2 RAM %.2f GiB sufficient for 8M context (KV pageable %.2f GiB)",
                                   m.wsl_ram_gib, host_pageable_gib));
                }
            } else {
                const double min_ram = (m.target_ctx > kNative1MContext) ? 24.0 : 16.0;
                if (m.wsl_ram_gib < min_ram) {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Fail,
                        format_buf("WSL2 RAM %.2f GiB < %.1f GiB required for %u-token context",
                                   m.wsl_ram_gib, min_ram, m.target_ctx),
                        "Raise .wslconfig memory limit.");
                } else if (m.wsl_ram_gib < min_ram + 4.0) {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Warn,
                        format_buf("WSL2 RAM %.2f GiB is close to %.1f GiB floor", m.wsl_ram_gib, min_ram),
                        "Increase .wslconfig memory for prefix cache headroom.");
                } else {
                    add_check(
                        "wsl2_ram_cap",
                        CheckStatus::Pass,
                        format_buf("WSL2 RAM %.2f GiB sufficient for %u-token context",
                                   m.wsl_ram_gib, m.target_ctx));
                }
            }
        }

        // ---- 3. Pinned Host Budget & Door 2 Policy ----
        {
            if (!std::isfinite(m.pinned_budget_gib) || m.pinned_budget_gib <= 0.0) {
                add_check(
                    "pinned_budget",
                    CheckStatus::Fail,
                    "Invalid WSL2 pinned host budget",
                    "Probe hipHostMallocMapped ceiling (expected ~9.5 GiB on WSL2 /dev/dxg).");
            } else if (host_pinned_gib > m.pinned_budget_gib) {
                std::string rem = m.enable_door2
                    ? "Reduce target_ctx or spill indexer to pageable DDR5."
                    : "Enable Door 2 (pageable DDR5 LazyChunkedKvPool + 32 MiB pinned staging) to stay under the 9.5 GiB WSL2 pinned cap.";
                add_check(
                    "pinned_budget",
                    CheckStatus::Fail,
                    format_buf("Pinned host demand %.2f GiB exceeds WSL2 pinned budget %.2f GiB (door2=%s)",
                               host_pinned_gib, m.pinned_budget_gib, m.enable_door2 ? "on" : "off"),
                    std::move(rem));
            } else if (m.pinned_budget_gib > 9.85) {
                add_check(
                    "pinned_budget",
                    CheckStatus::Warn,
                    format_buf("Configured pinned budget %.2f GiB exceeds verified 9.5-9.84 GiB WSL2 /dev/dxg ceiling",
                               m.pinned_budget_gib),
                    "Clamp pinned_budget_gib to <= 9.5 GiB on WSL2.");
            } else {
                add_check(
                    "pinned_budget",
                    CheckStatus::Pass,
                    format_buf("Pinned host demand %.2f GiB fits within %.2f GiB WSL2 budget (door2=%s)",
                               host_pinned_gib, m.pinned_budget_gib, m.enable_door2 ? "on" : "off"));
            }
        }

        // ---- 4. Ryzen 9 7950X3D V-Cache CCD Boundary ----
        {
            if (m.cpu_threads == 0u) {
                add_check(
                    "cpu_ccd_affinity",
                    CheckStatus::Fail,
                    "cpu_threads is 0",
                    "Set cpu_threads in [1, 8] pinned to 7950X3D CCD0 (3D V-Cache).");
            } else if (m.cpu_threads > kRyzen7950X3DCcdCores) {
                add_check(
                    "cpu_ccd_affinity",
                    CheckStatus::Warn,
                    format_buf("cpu_threads=%u exceeds 7950X3D single-CCD limit (%u cores), crossing CCD0->CCD1 boundary for V-Cache reduces",
                               m.cpu_threads, kRyzen7950X3DCcdCores),
                    "Pin CPU reduce/indexer worker pool to <= 8 threads on CCD0 (96 MiB 3D V-Cache).");
            } else {
                add_check(
                    "cpu_ccd_affinity",
                    CheckStatus::Pass,
                    format_buf("cpu_threads=%u stays within single 7950X3D 3D V-Cache CCD (<= %u cores)",
                               m.cpu_threads, kRyzen7950X3DCcdCores));
            }
        }

        // ---- 5. VRAM Arena & Resident Footprint Overshoot ----
        {
            const double safe_vram_limit_mib = m.vram_total_mib - m.vram_headroom_min_mib;
            if (!std::isfinite(m.vram_total_mib) || m.vram_total_mib <= 0.0 ||
                !std::isfinite(m.vram_arena_mib) || m.vram_arena_mib <= 0.0) {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Fail,
                    "Invalid VRAM total or arena MiB parameter",
                    "Verify hipMemGetInfo and --vram-arena-mib.");
            } else if (m.vram_arena_mib > m.vram_total_mib) {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Fail,
                    format_buf("VRAM arena overshoot: requested %.1f MiB > physical VRAM %.1f MiB",
                               m.vram_arena_mib, m.vram_total_mib),
                    "Lower --vram-arena-mib to <= 23300 MiB on RX 7900 XTX (24 GiB).");
            } else if (est_vram_mib > m.vram_total_mib) {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Fail,
                    format_buf("Estimated resident VRAM %.1f MiB overshoots physical VRAM %.1f MiB",
                               est_vram_mib, m.vram_total_mib),
                    "Enable DIG-MTP (-72 MiB), K4V2 KV, or Door 2 host offload.");
            } else if (est_vram_mib > m.vram_arena_mib) {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Fail,
                    format_buf("Estimated resident VRAM %.1f MiB exceeds configured arena %.1f MiB",
                               est_vram_mib, m.vram_arena_mib),
                    "Raise --vram-arena-mib (up to 23300 MiB) or enable DIG-MTP / Door 2.");
            } else if (m.vram_arena_mib > safe_vram_limit_mib) {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Warn,
                    format_buf("VRAM arena %.1f MiB leaves only %.1f MiB headroom (< %.1f MiB minimum)",
                               m.vram_arena_mib, m.vram_total_mib - m.vram_arena_mib, m.vram_headroom_min_mib),
                    "Keep >= 512 MiB driver/WDDM headroom (--vram-arena-mib 23300 on RX 7900 XTX).");
            } else {
                add_check(
                    "vram_arena_budget",
                    CheckStatus::Pass,
                    format_buf("VRAM fits cleanly: est %.1f MiB <= arena %.1f MiB <= %.1f MiB safe cap (total %.1f MiB)",
                               est_vram_mib, m.vram_arena_mib, safe_vram_limit_mib, m.vram_total_mib));
            }
        }

        // ---- 6. KV Format Efficiency ----
        {
            if (m.kv_bytes_per_tok == 0u) {
                add_check(
                    "kv_format_efficiency",
                    CheckStatus::Fail,
                    "kv_bytes_per_tok is 0",
                    "Set kv_bytes_per_tok=240 (WHT K4V2).");
            } else if (m.target_ctx >= kNative1MContext && m.kv_bytes_per_tok > 256u) {
                add_check(
                    "kv_format_efficiency",
                    CheckStatus::Warn,
                    format_buf("kv_bytes_per_tok=%u exceeds K4V2 240 B/tok/layer at >= 1M context (total KV %.2f GiB)",
                               m.kv_bytes_per_tok, kv_total_gib),
                    "Use --kv-cache k4v2 (240 B/tok/layer) to halve H2D latency and DDR5 footprint.");
            } else {
                add_check(
                    "kv_format_efficiency",
                    CheckStatus::Pass,
                    format_buf("KV row size %u B/tok/layer is optimal for %u-token context (total KV %.2f GiB)",
                               m.kv_bytes_per_tok, m.target_ctx, kv_total_gib));
            }
        }

        return report;
    }

private:
    static std::string trim_ascii(std::string_view sv) {
        size_t b = 0;
        while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) {
            ++b;
        }
        size_t e = sv.size();
        while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1u]))) {
            --e;
        }
        return std::string(sv.substr(b, e - b));
    }

    template <typename... Args>
    static std::string format_buf(const char* fmt, Args... args) {
        char buf[512];
        const int n = std::snprintf(buf, sizeof(buf), fmt, args...);
        if (n <= 0) {
            return {};
        }
        const size_t len = (static_cast<size_t>(n) < sizeof(buf)) ? static_cast<size_t>(n) : (sizeof(buf) - 1u);
        return std::string(buf, len);
    }
};

} // namespace hf::nemochonk::prefill_plan
