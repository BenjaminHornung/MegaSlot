#pragma once

// ============================================================================
// W7-20 — Core-v6/v7 Superblock-4096 MoE Dispatch Planner &
//         SpecFork-GDP 7-Slot Engine Bridge
// ----------------------------------------------------------------------------
// Header-only C++20, stdlib-only (0% GPU, ASan/UBSan clean, zero heap
// allocations in hot loops).
//
// Part A: SuperblockMoEDispatchPlan
//   - Supports BOTH Core v6 (E=352, K_e=6, H_latent=768, d_ff=2048) AND
//     unpruned Core v7 (E=512, K_e=6, H_latent=768, d_ff=2048), plus general
//     (E, K_e, H_latent, d_ff) configurations.
//   - Splits arbitrary prefill chunks M_total (512, 2048, 4096, 8192, ...)
//     into Superblock-4096 tiles, groups routed (token, expert, weight)
//     assignments via prefill_plan::Superblock4096MoESorter, emits compact
//     WMMA-16 (tile_m=16) micro-batch descriptors ExpertTileDesc skipping
//     empty experts (count == 0), and computes exact padded-FLOP overhead
//     and tile occupancy vs an ungrouped chunk=512 baseline.
//   - Provides exact zero-alloc scatter_weighted_accumulate & grouped MoE CPU
//     reference verifying < 1e-6 numerical drift vs naive per-token MoE order.
//
// Part B: SpecForkGdp7SlotAdapter
//   - Maps specfork::SpecForkTopology (7 slots: root 0, Branch A 1->2->3,
//     Branch B 4->5->6; parent_slot={-1,0,1,2,0,4,5};
//     tree_mask={0x01,0x03,0x07,0x0F,0x11,0x31,0x71}) directly onto
//     NemoChonkEngine's existing 7-slot verify ring buffers (0 B extra VRAM).
//   - Generates exact per-slot gdp_parent_state_idx[7],
//     dsa_causal_mask_bits[7], position_offset[7]={0,1,2,3,1,2,3}, and
//     circular 7-slot ring indices.
//   - Generates exact CommitPlan { commit_slot, num_committed_tokens,
//     committed_token_ids[4], new_kv_len, rollback_needed } plus exact
//     Branch B KV compaction plans for ALL 7 verification outcomes.
// ============================================================================

#include "nemochonk_prefill_planner.hpp"
#include "nemochonk_specfork_gdp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace hf::nemochonk::v7_dispatch {

// ============================================================================
// Core v6 / Core v7 MoE Architectural Constants
// ============================================================================

inline constexpr uint32_t kCoreV6NumExperts      = 352u;
inline constexpr uint32_t kCoreV7NumExperts      = 512u;
inline constexpr uint32_t kCoreV6V7TopK          = 6u;
inline constexpr uint32_t kCoreV6V7LatentDim     = 768u;
inline constexpr uint32_t kCoreV6V7ExpertFFDim   = 2048u;
inline constexpr uint32_t kSuperblockTileTokens  = 4096u;
inline constexpr uint32_t kBaselineChunkTokens   = 512u;
inline constexpr uint32_t kWmmaTileM             = 16u;

inline constexpr size_t   kSpecForkSlots         = specfork::kNumSlots;      // 7
inline constexpr size_t   kMaxCommittedPerRound  = specfork::kBranchDepth + 1u; // 4
inline constexpr size_t   kMaxKvCompactCopies    = specfork::kBranchDepth;   // 3

// ============================================================================
// Part A: SuperblockMoEDispatchPlan
// ============================================================================

struct MoEArchConfig {
    uint32_t num_experts           = kCoreV6NumExperts;
    uint32_t top_k                 = kCoreV6V7TopK;
    uint32_t latent_dim            = kCoreV6V7LatentDim;
    uint32_t expert_ff_dim         = kCoreV6V7ExpertFFDim;
    uint32_t superblock_tokens     = kSuperblockTileTokens;
    uint32_t baseline_chunk_tokens = kBaselineChunkTokens;
    uint32_t wmma_tile_m           = kWmmaTileM;

    static constexpr MoEArchConfig core_v6() noexcept {
        return MoEArchConfig{
            kCoreV6NumExperts,
            kCoreV6V7TopK,
            kCoreV6V7LatentDim,
            kCoreV6V7ExpertFFDim,
            kSuperblockTileTokens,
            kBaselineChunkTokens,
            kWmmaTileM
        };
    }

    static constexpr MoEArchConfig core_v7() noexcept {
        return MoEArchConfig{
            kCoreV7NumExperts,
            kCoreV6V7TopK,
            kCoreV6V7LatentDim,
            kCoreV6V7ExpertFFDim,
            kSuperblockTileTokens,
            kBaselineChunkTokens,
            kWmmaTileM
        };
    }

    // NemoChonk squared-ReLU MoE FFN: W1 [H_latent -> d_ff] + W2 [d_ff -> H_latent]
    // Exact FMA FLOPs per (token, expert) row = 2*H*d_ff + 2*d_ff*H = 4 * H_latent * d_ff.
    constexpr uint64_t flops_per_row() const noexcept {
        return 4ULL * static_cast<uint64_t>(latent_dim) * static_cast<uint64_t>(expert_ff_dim);
    }

    constexpr bool valid() const noexcept {
        return num_experts > 0u &&
               top_k > 0u &&
               top_k <= num_experts &&
               latent_dim > 0u &&
               expert_ff_dim > 0u &&
               superblock_tokens > 0u &&
               superblock_tokens <= prefill_plan::kMaxSuperblockTokens &&
               wmma_tile_m > 0u;
    }
};

struct ExpertTileDesc {
    uint32_t expert_id  = 0u;
    uint32_t offset     = 0u; // start index in plan.sorted_token_ids() / plan.sorted_weights()
    uint32_t count      = 0u; // strictly > 0 (empty experts are omitted)
    uint32_t padded_m16 = 0u; // ceil(count / tile_m) * tile_m
};

struct SuperblockTileSummary {
    uint32_t tile_index         = 0u;
    uint32_t token_begin        = 0u;
    uint32_t token_count        = 0u;
    uint32_t assignment_begin   = 0u;
    uint32_t assignment_count   = 0u;
    uint32_t desc_begin         = 0u;
    uint32_t desc_count         = 0u; // active (non-empty) experts in this tile
    uint32_t wmma_tiles         = 0u;
    uint32_t padded_rows        = 0u;
    uint32_t wasted_rows        = 0u;
    uint32_t max_expert_load    = 0u;
    double   wmma_occupancy     = 0.0;
    double   baseline_occupancy = 0.0;
    double   occupancy_gain_pp  = 0.0;
};

struct SuperblockDispatchStats {
    bool     valid                             = false;
    uint32_t num_tokens                        = 0u;
    uint32_t num_superblocks                   = 0u;
    uint32_t num_experts                       = 0u;
    uint32_t top_k                             = 0u;
    uint32_t latent_dim                        = 0u;
    uint32_t expert_ff_dim                     = 0u;
    uint32_t wmma_tile_m                       = kWmmaTileM;
    uint32_t baseline_chunk_tokens             = kBaselineChunkTokens;

    uint64_t total_assignments                 = 0ULL;
    uint32_t total_descriptors                 = 0u; // strictly active (count > 0)
    uint64_t total_wmma_tiles                  = 0ULL;
    uint64_t total_padded_rows                 = 0ULL;
    uint64_t total_wasted_rows                 = 0ULL;
    double   wmma_occupancy                    = 0.0; // total_assignments / total_padded_rows

    uint64_t baseline_wmma_tiles               = 0ULL;
    uint64_t baseline_padded_rows              = 0ULL;
    uint64_t baseline_wasted_rows              = 0ULL;
    double   baseline_wmma_occupancy           = 0.0; // total_assignments / baseline_padded_rows
    double   occupancy_gain_pp                 = 0.0; // (wmma_occupancy - baseline_wmma_occupancy) * 100

    uint64_t active_flops                      = 0ULL;
    uint64_t padded_flops                      = 0ULL;
    uint64_t wasted_flops                      = 0ULL;
    double   padded_flop_overhead_ratio        = 0.0; // wasted_flops / active_flops
    double   padded_flop_overhead_pct          = 0.0;

    uint64_t baseline_padded_flops             = 0ULL;
    uint64_t baseline_wasted_flops             = 0ULL;
    double   baseline_padded_flop_overhead_pct = 0.0;
    double   padded_flop_reduction_pct         = 0.0; // (baseline_padded - padded) / baseline_padded * 100
    double   padded_flop_speedup               = 0.0; // baseline_padded_flops / padded_flops
};

class SuperblockMoEDispatchPlan {
public:
    explicit SuperblockMoEDispatchPlan(uint32_t max_total_tokens      = 8192u,
                                       uint32_t max_experts           = kCoreV7NumExperts,
                                       uint32_t max_top_k             = prefill_plan::kDefaultTopK,
                                       uint32_t max_superblock_tokens = kSuperblockTileTokens)
        : max_total_tokens_(std::max(1u, max_total_tokens)),
          max_experts_(std::max(1u, max_experts)),
          max_top_k_(std::max(1u, max_top_k)),
          max_superblock_tokens_(std::clamp(max_superblock_tokens, 1u, prefill_plan::kMaxSuperblockTokens)),
          max_tiles_((max_total_tokens_ + max_superblock_tokens_ - 1u) / max_superblock_tokens_),
          max_assignments_(static_cast<size_t>(max_total_tokens_) * static_cast<size_t>(max_top_k_)),
          max_descriptors_(static_cast<size_t>(max_tiles_) * static_cast<size_t>(max_experts_)),
          sorter_(max_experts_, max_superblock_tokens_, max_top_k_),
          tiles_(max_tiles_),
          descriptors_(max_descriptors_),
          sorted_token_ids_(max_assignments_, 0u),
          sorted_weights_(max_assignments_, 0.0f),
          sorted_slot_k_(max_assignments_, 0u),
          baseline_counts_(max_experts_, 0u) {}

    // Build Superblock-4096 grouped WMMA-16 dispatch plan for an arbitrary
    // prefill chunk of `num_tokens` tokens.
    // Strictly ZERO heap allocations per call.
    //
    // Parameters:
    //   expert_ids - required [num_tokens * cfg.top_k], row-major [t * K + k]
    //   weights    - required [num_tokens * cfg.top_k], row-major [t * K + k]
    //   num_tokens - M_total <= max_total_tokens()
    //   cfg        - architecture config (Core v6 E=352 or Core v7 E=512, etc.)
    //   token_ids  - optional [num_tokens]; nullptr => implicit 0..num_tokens-1
    SuperblockDispatchStats build(const uint32_t*      expert_ids,
                                  const float*         weights,
                                  uint32_t             num_tokens,
                                  const MoEArchConfig& cfg       = MoEArchConfig::core_v6(),
                                  const uint32_t*      token_ids = nullptr) noexcept {
        clear_active_state();
        SuperblockDispatchStats stats{};

        if (!cfg.valid() ||
            cfg.num_experts > max_experts_ ||
            cfg.top_k > max_top_k_ ||
            cfg.superblock_tokens > max_superblock_tokens_ ||
            num_tokens > max_total_tokens_) {
            last_stats_ = stats;
            return stats;
        }

        const uint32_t E      = cfg.num_experts;
        const uint32_t K      = cfg.top_k;
        const uint32_t tile_m = cfg.wmma_tile_m;
        const uint32_t sb_cap = cfg.superblock_tokens;

        const size_t total_assign = static_cast<size_t>(num_tokens) * static_cast<size_t>(K);
        if (total_assign > max_assignments_) {
            last_stats_ = stats;
            return stats;
        }
        if (total_assign > 0u && (expert_ids == nullptr || weights == nullptr)) {
            last_stats_ = stats;
            return stats;
        }

        const uint32_t needed_tiles = (num_tokens == 0u)
            ? 0u
            : ((num_tokens + sb_cap - 1u) / sb_cap);
        if (needed_tiles > max_tiles_ ||
            static_cast<size_t>(needed_tiles) * static_cast<size_t>(E) > max_descriptors_) {
            last_stats_ = stats;
            return stats;
        }

        stats.num_tokens            = num_tokens;
        stats.num_superblocks       = needed_tiles;
        stats.num_experts           = E;
        stats.top_k                 = K;
        stats.latent_dim            = cfg.latent_dim;
        stats.expert_ff_dim         = cfg.expert_ff_dim;
        stats.wmma_tile_m           = tile_m;
        stats.baseline_chunk_tokens = cfg.baseline_chunk_tokens;
        stats.total_assignments     = static_cast<uint64_t>(total_assign);

        if (num_tokens == 0u) {
            stats.valid = true;
            last_cfg_   = cfg;
            last_stats_ = stats;
            return stats;
        }

        uint32_t*       flat_toks  = sorted_token_ids_.data();
        float*          flat_w     = sorted_weights_.data();
        uint16_t*       flat_k     = sorted_slot_k_.data();
        ExpertTileDesc* flat_descs = descriptors_.data();
        SuperblockTileSummary* tile_arr = tiles_.data();

        uint32_t desc_cursor   = 0u;
        uint32_t assign_cursor = 0u;
        uint32_t tile_idx      = 0u;

        uint64_t sum_wmma_tiles  = 0ULL;
        uint64_t sum_padded_rows = 0ULL;

        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += sb_cap) {
            const uint32_t m_sb = std::min(sb_cap, num_tokens - t0);
            const size_t   in_base = static_cast<size_t>(t0) * static_cast<size_t>(K);
            const uint32_t* sb_tok_ptr = (token_ids != nullptr) ? (token_ids + t0) : nullptr;

            const prefill_plan::SuperblockSortStats s_stat = sorter_.sort(
                sb_tok_ptr,
                expert_ids + in_base,
                weights + in_base,
                m_sb,
                K,
                E,
                /*compare_chunk_size=*/0u);

            if (!s_stat.valid) {
                clear_active_state();
                last_stats_ = SuperblockDispatchStats{};
                return last_stats_;
            }

            const auto offsets = sorter_.expert_offsets();
            const auto sb_toks = sorter_.sorted_token_ids();
            const auto sb_w    = sorter_.sorted_weights();
            const auto sb_k    = sorter_.sorted_slot_k();
            const uint32_t sb_assign = s_stat.total_assignments;

            // Copy sorted bucket payload into flat zero-alloc buffer.
            // When token_ids == nullptr, shift local [0..m_sb-1] -> global [t0..t0+m_sb-1].
            if (token_ids == nullptr && t0 > 0u) {
                for (uint32_t i = 0u; i < sb_assign; ++i) {
                    flat_toks[assign_cursor + i] = sb_toks[i] + t0;
                }
            } else if (sb_assign > 0u) {
                std::memcpy(flat_toks + assign_cursor, sb_toks.data(),
                            static_cast<size_t>(sb_assign) * sizeof(uint32_t));
            }
            if (sb_assign > 0u) {
                std::memcpy(flat_w + assign_cursor, sb_w.data(),
                            static_cast<size_t>(sb_assign) * sizeof(float));
                std::memcpy(flat_k + assign_cursor, sb_k.data(),
                            static_cast<size_t>(sb_assign) * sizeof(uint16_t));
            }

            // Build exact WMMA-16 ExpertTileDesc entries, strictly skipping empty experts (count == 0).
            const uint32_t desc_begin = desc_cursor;
            uint32_t sb_tiles   = 0u;
            uint32_t sb_padded  = 0u;
            uint32_t sb_max_ld  = 0u;

            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t b = offsets[e];
                const uint32_t end = offsets[e + 1u];
                const uint32_t c = end - b;
                if (c == 0u) {
                    continue;
                }
                const uint32_t n_tiles_e = (c + (tile_m - 1u)) / tile_m;
                const uint32_t pad_m     = n_tiles_e * tile_m;

                flat_descs[desc_cursor++] = ExpertTileDesc{
                    e,
                    assign_cursor + b,
                    c,
                    pad_m
                };

                sb_tiles  += n_tiles_e;
                sb_padded += pad_m;
                if (c > sb_max_ld) {
                    sb_max_ld = c;
                }
            }

            const uint32_t sb_wasted = (sb_padded >= sb_assign) ? (sb_padded - sb_assign) : 0u;
            const double   sb_occ    = (sb_padded > 0u)
                ? (static_cast<double>(sb_assign) / static_cast<double>(sb_padded))
                : 0.0;

            double sb_base_occ = 0.0;
            if (cfg.baseline_chunk_tokens > 0u) {
                uint64_t b_tiles = 0ULL;
                uint64_t b_padded = 0ULL;
                compute_chunked_baseline_tiles(
                    expert_ids + in_base, m_sb, K, E,
                    cfg.baseline_chunk_tokens, tile_m,
                    b_tiles, b_padded);
                sb_base_occ = (b_padded > 0ULL)
                    ? (static_cast<double>(sb_assign) / static_cast<double>(b_padded))
                    : 0.0;
            }

            tile_arr[tile_idx] = SuperblockTileSummary{
                tile_idx,
                t0,
                m_sb,
                assign_cursor,
                sb_assign,
                desc_begin,
                desc_cursor - desc_begin,
                sb_tiles,
                sb_padded,
                sb_wasted,
                sb_max_ld,
                sb_occ,
                sb_base_occ,
                (sb_occ - sb_base_occ) * 100.0
            };

            sum_wmma_tiles  += static_cast<uint64_t>(sb_tiles);
            sum_padded_rows += static_cast<uint64_t>(sb_padded);
            assign_cursor   += sb_assign;
            ++tile_idx;
        }

        // Compute exact ungrouped baseline across the full M_total chunked by baseline_chunk_tokens.
        uint64_t base_wmma_tiles  = 0ULL;
        uint64_t base_padded_rows = 0ULL;
        if (cfg.baseline_chunk_tokens > 0u) {
            compute_chunked_baseline_tiles(
                expert_ids, num_tokens, K, E,
                cfg.baseline_chunk_tokens, tile_m,
                base_wmma_tiles, base_padded_rows);
        }

        const uint64_t fpr = cfg.flops_per_row();
        const uint64_t active_rows = static_cast<uint64_t>(total_assign);
        const uint64_t wasted_rows = (sum_padded_rows >= active_rows)
            ? (sum_padded_rows - active_rows)
            : 0ULL;
        const uint64_t base_wasted_rows = (base_padded_rows >= active_rows)
            ? (base_padded_rows - active_rows)
            : 0ULL;

        stats.valid               = true;
        stats.total_descriptors   = desc_cursor;
        stats.total_wmma_tiles    = sum_wmma_tiles;
        stats.total_padded_rows   = sum_padded_rows;
        stats.total_wasted_rows   = wasted_rows;
        stats.wmma_occupancy      = (sum_padded_rows > 0ULL)
            ? (static_cast<double>(active_rows) / static_cast<double>(sum_padded_rows))
            : 0.0;

        stats.baseline_wmma_tiles     = base_wmma_tiles;
        stats.baseline_padded_rows    = base_padded_rows;
        stats.baseline_wasted_rows    = base_wasted_rows;
        stats.baseline_wmma_occupancy = (base_padded_rows > 0ULL)
            ? (static_cast<double>(active_rows) / static_cast<double>(base_padded_rows))
            : 0.0;
        stats.occupancy_gain_pp = (stats.wmma_occupancy - stats.baseline_wmma_occupancy) * 100.0;

        stats.active_flops               = active_rows * fpr;
        stats.padded_flops               = sum_padded_rows * fpr;
        stats.wasted_flops               = wasted_rows * fpr;
        stats.padded_flop_overhead_ratio = (stats.active_flops > 0ULL)
            ? (static_cast<double>(stats.wasted_flops) / static_cast<double>(stats.active_flops))
            : 0.0;
        stats.padded_flop_overhead_pct   = stats.padded_flop_overhead_ratio * 100.0;

        stats.baseline_padded_flops = base_padded_rows * fpr;
        stats.baseline_wasted_flops = base_wasted_rows * fpr;
        stats.baseline_padded_flop_overhead_pct = (stats.active_flops > 0ULL)
            ? (static_cast<double>(stats.baseline_wasted_flops) / static_cast<double>(stats.active_flops) * 100.0)
            : 0.0;
        stats.padded_flop_reduction_pct = (stats.baseline_padded_flops > 0ULL)
            ? ((static_cast<double>(stats.baseline_padded_flops) - static_cast<double>(stats.padded_flops)) /
               static_cast<double>(stats.baseline_padded_flops) * 100.0)
            : 0.0;
        stats.padded_flop_speedup = (stats.padded_flops > 0ULL)
            ? (static_cast<double>(stats.baseline_padded_flops) / static_cast<double>(stats.padded_flops))
            : 0.0;

        num_tiles_         = tile_idx;
        num_descriptors_   = desc_cursor;
        total_assignments_ = assign_cursor;
        last_cfg_          = cfg;
        last_stats_        = stats;
        return stats;
    }

    // Exact CPU weighted scatter-accumulate over grouped Superblock descriptors.
    // Zero heap allocations. Padded WMMA tail rows [count..padded_m16) are never
    // read or accumulated into y_out.
    //
    // sorted_expert_outputs: [total_assignments(), dim] row-major FP32
    // y_out:                 [num_tokens, dim] row-major FP32
    // Requires sorted_token_ids() entries to be valid indices in [0, num_tokens).
    bool scatter_weighted_accumulate(const float* sorted_expert_outputs,
                                     float*       y_out,
                                     uint32_t     num_tokens,
                                     uint32_t     dim,
                                     bool         zero_output = true) const noexcept {
        if (!last_stats_.valid || dim == 0u) {
            return false;
        }
        if (num_tokens > 0u && y_out == nullptr) {
            return false;
        }
        if (total_assignments_ > 0u && sorted_expert_outputs == nullptr) {
            return false;
        }
        if (zero_output && num_tokens > 0u) {
            std::fill_n(y_out, static_cast<size_t>(num_tokens) * static_cast<size_t>(dim), 0.0f);
        }

        const uint32_t*       toks  = sorted_token_ids_.data();
        const float*          w_arr = sorted_weights_.data();
        const ExpertTileDesc* descs = descriptors_.data();

        for (uint32_t di = 0u; di < num_descriptors_; ++di) {
            const ExpertTileDesc& d = descs[di];
            for (uint32_t i = 0u; i < d.count; ++i) {
                const uint32_t idx = d.offset + i;
                const uint32_t tok = toks[idx];
                if (tok >= num_tokens) {
                    return false;
                }
                const float  w   = w_arr[idx];
                const float* src = sorted_expert_outputs + static_cast<size_t>(idx) * static_cast<size_t>(dim);
                float*       dst = y_out + static_cast<size_t>(tok) * static_cast<size_t>(dim);
                for (uint32_t c = 0u; c < dim; ++c) {
                    dst[c] += w * src[c];
                }
            }
        }
        return true;
    }

    // Full grouped Superblock-4096 MoE CPU reference:
    //   1) Iterates active ExpertTileDesc micro-batches (skipping count == 0).
    //   2) Evaluates expert_fn(expert_id, x_row, tmp_row, dim) for each active row
    //      (ignoring padded WMMA rows [count..padded_m16)).
    //   3) Scatters weighted output into y_out[tok, :] with zero heap allocations.
    // tmp_row must point to caller-supplied scratch of at least `dim` floats.
    template <typename ExpertFn>
    bool execute_grouped_moe_cpu(const float* x_in,
                                 float*       y_out,
                                 float*       tmp_row,
                                 uint32_t     num_tokens,
                                 uint32_t     dim,
                                 ExpertFn&&   expert_fn) const noexcept {
        if (!last_stats_.valid || dim == 0u) {
            return false;
        }
        if (num_tokens == 0u) {
            return true;
        }
        if (x_in == nullptr || y_out == nullptr || tmp_row == nullptr) {
            return false;
        }

        std::fill_n(y_out, static_cast<size_t>(num_tokens) * static_cast<size_t>(dim), 0.0f);

        const uint32_t*       toks  = sorted_token_ids_.data();
        const float*          w_arr = sorted_weights_.data();
        const ExpertTileDesc* descs = descriptors_.data();

        for (uint32_t di = 0u; di < num_descriptors_; ++di) {
            const ExpertTileDesc& d = descs[di];
            for (uint32_t i = 0u; i < d.count; ++i) {
                const uint32_t idx = d.offset + i;
                const uint32_t tok = toks[idx];
                if (tok >= num_tokens) {
                    return false;
                }
                const float* x_row = x_in + static_cast<size_t>(tok) * static_cast<size_t>(dim);
                expert_fn(d.expert_id, x_row, tmp_row, dim);
                const float w = w_arr[idx];
                float* dst = y_out + static_cast<size_t>(tok) * static_cast<size_t>(dim);
                for (uint32_t c = 0u; c < dim; ++c) {
                    dst[c] += w * tmp_row[c];
                }
            }
        }
        return true;
    }

    // Naive per-token MoE reference (for numerical drift verification against grouped order).
    // Zero heap allocations; tmp_row must have at least `dim` floats.
    template <typename ExpertFn>
    static bool execute_naive_per_token_moe_cpu(const float*    x_in,
                                                const uint32_t* expert_ids,
                                                const float*    weights,
                                                float*          y_out,
                                                float*          tmp_row,
                                                uint32_t        num_tokens,
                                                uint32_t        top_k,
                                                uint32_t        dim,
                                                ExpertFn&&      expert_fn) noexcept {
        if (dim == 0u || top_k == 0u) {
            return false;
        }
        if (num_tokens == 0u) {
            return true;
        }
        if (x_in == nullptr || expert_ids == nullptr || weights == nullptr ||
            y_out == nullptr || tmp_row == nullptr) {
            return false;
        }

        std::fill_n(y_out, static_cast<size_t>(num_tokens) * static_cast<size_t>(dim), 0.0f);

        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const float* x_row = x_in + static_cast<size_t>(t) * static_cast<size_t>(dim);
            float*       dst   = y_out + static_cast<size_t>(t) * static_cast<size_t>(dim);
            const size_t base  = static_cast<size_t>(t) * static_cast<size_t>(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = expert_ids[base + k];
                const float    w = weights[base + k];
                expert_fn(e, x_row, tmp_row, dim);
                for (uint32_t c = 0u; c < dim; ++c) {
                    dst[c] += w * tmp_row[c];
                }
            }
        }
        return true;
    }

    static double max_abs_diff(const float* a, const float* b, size_t n) noexcept {
        if (n == 0u) {
            return 0.0;
        }
        if (a == nullptr || b == nullptr) {
            return std::numeric_limits<double>::infinity();
        }
        double mx = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (!std::isfinite(d)) {
                return std::numeric_limits<double>::infinity();
            }
            if (d > mx) {
                mx = d;
            }
        }
        return mx;
    }

    // Zero-copy read-only views into preallocated buffers
    std::span<const SuperblockTileSummary> tiles() const noexcept {
        return {tiles_.data(), static_cast<size_t>(num_tiles_)};
    }

    std::span<const ExpertTileDesc> descriptors() const noexcept {
        return {descriptors_.data(), static_cast<size_t>(num_descriptors_)};
    }

    std::span<const ExpertTileDesc> tile_descriptors(uint32_t tile_idx) const noexcept {
        if (tile_idx >= num_tiles_) {
            return {};
        }
        const auto& t = tiles_[tile_idx];
        return {descriptors_.data() + t.desc_begin, static_cast<size_t>(t.desc_count)};
    }

    std::span<const uint32_t> sorted_token_ids() const noexcept {
        return {sorted_token_ids_.data(), static_cast<size_t>(total_assignments_)};
    }

    std::span<const float> sorted_weights() const noexcept {
        return {sorted_weights_.data(), static_cast<size_t>(total_assignments_)};
    }

    std::span<const uint16_t> sorted_slot_k() const noexcept {
        return {sorted_slot_k_.data(), static_cast<size_t>(total_assignments_)};
    }

    const SuperblockDispatchStats& stats() const noexcept { return last_stats_; }
    const MoEArchConfig&           config() const noexcept { return last_cfg_; }

    uint32_t max_total_tokens() const noexcept { return max_total_tokens_; }
    uint32_t max_experts() const noexcept { return max_experts_; }
    uint32_t max_top_k() const noexcept { return max_top_k_; }
    uint32_t max_superblock_tokens() const noexcept { return max_superblock_tokens_; }

    size_t workspace_bytes() const noexcept {
        return sorter_.workspace_bytes() +
               tiles_.capacity() * sizeof(SuperblockTileSummary) +
               descriptors_.capacity() * sizeof(ExpertTileDesc) +
               sorted_token_ids_.capacity() * sizeof(uint32_t) +
               sorted_weights_.capacity() * sizeof(float) +
               sorted_slot_k_.capacity() * sizeof(uint16_t) +
               baseline_counts_.capacity() * sizeof(uint32_t);
    }

    // Storage pointers exposed for zero-allocation invariance assertions
    const SuperblockTileSummary* tiles_storage_ptr() const noexcept { return tiles_.data(); }
    const ExpertTileDesc*        descriptors_storage_ptr() const noexcept { return descriptors_.data(); }
    const uint32_t*              sorted_token_ids_storage_ptr() const noexcept { return sorted_token_ids_.data(); }
    const float*                 sorted_weights_storage_ptr() const noexcept { return sorted_weights_.data(); }

private:
    void clear_active_state() noexcept {
        num_tiles_         = 0u;
        num_descriptors_   = 0u;
        total_assignments_ = 0u;
    }

    void compute_chunked_baseline_tiles(const uint32_t* expert_ids,
                                        uint32_t        num_tokens,
                                        uint32_t        top_k,
                                        uint32_t        num_experts,
                                        uint32_t        chunk_size,
                                        uint32_t        tile_m,
                                        uint64_t&       out_tiles,
                                        uint64_t&       out_padded_rows) noexcept {
        out_tiles       = 0ULL;
        out_padded_rows = 0ULL;
        if (expert_ids == nullptr || num_tokens == 0u || top_k == 0u ||
            num_experts == 0u || num_experts > max_experts_ ||
            chunk_size == 0u || tile_m == 0u) {
            return;
        }

        uint32_t* counts = baseline_counts_.data();
        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += chunk_size) {
            const uint32_t t1 = std::min(num_tokens, t0 + chunk_size);
            std::fill_n(counts, static_cast<size_t>(num_experts), 0u);
            for (uint32_t t = t0; t < t1; ++t) {
                const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t e = expert_ids[base + k];
                    if (e < num_experts) {
                        ++counts[e];
                    }
                }
            }
            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint32_t c = counts[e];
                if (c > 0u) {
                    const uint64_t nt = static_cast<uint64_t>((c + (tile_m - 1u)) / tile_m);
                    out_tiles       += nt;
                    out_padded_rows += nt * static_cast<uint64_t>(tile_m);
                }
            }
        }
    }

    uint32_t max_total_tokens_      = 8192u;
    uint32_t max_experts_           = kCoreV7NumExperts;
    uint32_t max_top_k_             = prefill_plan::kDefaultTopK;
    uint32_t max_superblock_tokens_ = kSuperblockTileTokens;
    uint32_t max_tiles_             = 2u;
    size_t   max_assignments_       = 0u;
    size_t   max_descriptors_       = 0u;

    uint32_t num_tiles_             = 0u;
    uint32_t num_descriptors_       = 0u;
    uint32_t total_assignments_     = 0u;

    MoEArchConfig           last_cfg_{};
    SuperblockDispatchStats last_stats_{};

    prefill_plan::Superblock4096MoESorter sorter_;
    std::vector<SuperblockTileSummary>    tiles_;
    std::vector<ExpertTileDesc>           descriptors_;
    std::vector<uint32_t>                 sorted_token_ids_;
    std::vector<float>                    sorted_weights_;
    std::vector<uint16_t>                 sorted_slot_k_;
    std::vector<uint32_t>                 baseline_counts_;
};

// ============================================================================
// Part B: SpecForkGdp7SlotAdapter
// ============================================================================

struct VerifySlotPlan {
    bool valid = false;

    // Exact SpecFork-GDP per-slot routing metadata (0 B extra VRAM on NemoChonkEngine):
    //   gdp_parent_state_idx = {-1, 0, 1, 2, 0, 4, 5}
    //   dsa_causal_mask_bits = {0x01, 0x03, 0x07, 0x0F, 0x11, 0x31, 0x71}
    //   position_offset      = {0, 1, 2, 3, 1, 2, 3}
    std::array<int8_t,   kSpecForkSlots> gdp_parent_state_idx{};
    std::array<uint8_t,  kSpecForkSlots> dsa_causal_mask_bits{};
    std::array<uint8_t,  kSpecForkSlots> position_offset{};

    // Direct mapping onto NemoChonkEngine's existing 7-slot circular GDP-H3 state ring
    // (d_gdp_state_[0..6], d_gdp_conv_state_[0..6]):
    //   write_ring_slot[s]  = (base_ring_slot + s) % 7
    //   parent_ring_slot[0] = base_ring_slot (pre-step committed state; slot 0 updates in-place)
    //   parent_ring_slot[s] = (base_ring_slot + gdp_parent_state_idx[s]) % 7 for s = 1..6
    uint8_t  base_ring_slot = 0u;
    uint32_t base_kv_len    = 0u;
    std::array<uint8_t,  kSpecForkSlots> gdp_parent_ring_slot{};
    std::array<uint8_t,  kSpecForkSlots> gdp_write_ring_slot{};

    // Absolute DSA sequence positions = base_kv_len + position_offset[s]
    // (Branch B starts at base_kv_len + 1, NOT base_kv_len + 4!)
    std::array<uint32_t, kSpecForkSlots> absolute_positions{};

    // Packed 7-slot token IDs: {x_0, a_1, a_2, a_3, b_1, b_2, b_3}
    std::array<uint32_t, kSpecForkSlots> slot_token_ids{};

    size_t extra_vram_bytes = 0u;

    constexpr bool attends_verify_slot(size_t q_slot, size_t kv_slot) const noexcept {
        if (!valid || q_slot >= kSpecForkSlots || kv_slot >= kSpecForkSlots) {
            return false;
        }
        return ((dsa_causal_mask_bits[q_slot] >> kv_slot) & 1u) != 0u;
    }
};

struct CommitPlan {
    // Exact commit descriptor for all 7 verification outcomes:
    //   - Branch A accepts 0 (residual != b_1): commit_slot = 0, num_committed = 1
    //   - Branch A accepts 1/2/3:               commit_slot = 1/2/3, num_committed = 2/3/4
    //   - Branch B salvages 1/2/3 on a_1 rej:   commit_slot = 4/5/6, num_committed = 2/3/4
    uint8_t                                   commit_slot          = 0u;
    uint8_t                                   num_committed_tokens = 0u;
    std::array<uint32_t, kMaxCommittedPerRound> committed_token_ids{};
    uint32_t                                  new_kv_len           = 0u;
    bool                                      rollback_needed      = false;

    // Engine ring & KV compaction metadata (zero-copy GDP state ring commit!)
    uint8_t                 new_gdp_ring_slot    = 0u;
    uint8_t                 accepted_draft_count = 0u; // 0..3
    uint32_t                next_pending_token   = 0u; // token to feed as slot 0 of next round
    specfork::WinningBranch winning_branch       = specfork::WinningBranch::ResidualFallback;

    // Branch B salvage KV compaction: copies verify buffer slots {4..commit_slot}
    // into contiguous KV positions {base_kv_len + 1 .. base_kv_len + accepted_draft_count},
    // preventing ANY Branch A KV entry from leaking into Branch B positions.
    bool                                     kv_compaction_needed = false;
    uint8_t                                  kv_copy_count        = 0u;
    std::array<uint8_t, kMaxKvCompactCopies> kv_copy_src_slot{};   // verify slot in {4,5,6}
    std::array<uint8_t, kMaxKvCompactCopies> kv_copy_dst_offset{}; // offset from base_kv_len in {1,2,3}
    bool                                     valid                = false;
};

class SpecForkGdp7SlotAdapter {
public:
    explicit constexpr SpecForkGdp7SlotAdapter(
        specfork::SpecForkTopology topo = specfork::SpecForkTopology::make_default_7slot()) noexcept
        : topo_(topo) {}

    static constexpr size_t extra_vram_bytes() noexcept {
        return specfork::SpecForkTopology::extra_vram_bytes(); // 0 B
    }

    static constexpr size_t required_ring_slots() noexcept {
        return kSpecForkSlots; // matches NemoChonkEngine::MAX_SPEC_K + 1 == 7
    }

    constexpr const specfork::SpecForkTopology& topology() const noexcept { return topo_; }

    // Map SpecForkTopology directly onto NemoChonkEngine's 7-slot verify buffers.
    // Zero heap allocations; constexpr-capable.
    constexpr VerifySlotPlan build_verify_plan(
        uint32_t                                     base_kv_len,
        uint8_t                                      base_ring_slot,
        const std::array<uint32_t, kSpecForkSlots>&  slot_tokens) const noexcept {
        VerifySlotPlan plan{};
        if (!topo_.valid || !topo_.is_causal_ancestor_closed() || !topo_.is_branch_isolated()) {
            return plan;
        }
        if (base_ring_slot >= kSpecForkSlots ||
            base_kv_len > std::numeric_limits<uint32_t>::max() - static_cast<uint32_t>(kSpecForkSlots)) {
            return plan;
        }

        plan.base_ring_slot   = base_ring_slot;
        plan.base_kv_len      = base_kv_len;
        plan.slot_token_ids   = slot_tokens;
        plan.extra_vram_bytes = 0u;

        for (size_t s = 0u; s < kSpecForkSlots; ++s) {
            plan.gdp_parent_state_idx[s] = topo_.parent_slot[s];
            plan.dsa_causal_mask_bits[s] = topo_.tree_mask[s];
            plan.position_offset[s]      = topo_.depth[s]; // {0, 1, 2, 3, 1, 2, 3}
            plan.absolute_positions[s]   = base_kv_len + static_cast<uint32_t>(topo_.depth[s]);
            plan.gdp_write_ring_slot[s]  = static_cast<uint8_t>((base_ring_slot + s) % kSpecForkSlots);

            if (s == 0u) {
                plan.gdp_parent_ring_slot[0] = base_ring_slot;
            } else {
                const uint8_t p = static_cast<uint8_t>(topo_.parent_slot[s]);
                plan.gdp_parent_ring_slot[s] = static_cast<uint8_t>((base_ring_slot + p) % kSpecForkSlots);
            }
        }

        plan.valid = true;
        return plan;
    }

    // Convenience helper to pack {x_0, a_1, a_2, a_3, b_1, b_2, b_3}.
    static constexpr std::array<uint32_t, kSpecForkSlots> pack_slot_tokens(
        uint32_t root_token,
        const std::array<uint32_t, 3>& branch_a_tokens,
        const std::array<uint32_t, 3>& branch_b_tokens) noexcept {
        return {
            root_token,
            branch_a_tokens[0], branch_a_tokens[1], branch_a_tokens[2],
            branch_b_tokens[0], branch_b_tokens[1], branch_b_tokens[2]
        };
    }

    // Build exact CommitPlan from a verification outcome (winning branch +
    // accepted draft count + next pending token). Zero heap allocations.
    constexpr CommitPlan build_commit_plan_from_outcome(
        const VerifySlotPlan&   verify_plan,
        specfork::WinningBranch winning_branch,
        uint8_t                 accepted_draft_count,
        uint32_t                next_pending_token) const noexcept {
        CommitPlan cp{};
        if (!verify_plan.valid || !topo_.valid) {
            return cp;
        }
        if (accepted_draft_count > specfork::kBranchDepth) {
            return cp;
        }

        uint8_t branch_idx = 0u;
        if (winning_branch == specfork::WinningBranch::ResidualFallback) {
            if (accepted_draft_count != 0u) {
                return cp;
            }
            branch_idx = 0u;
        } else if (winning_branch == specfork::WinningBranch::BranchA) {
            if (accepted_draft_count == 0u) {
                return cp;
            }
            branch_idx = 0u;
        } else if (winning_branch == specfork::WinningBranch::BranchB) {
            if (accepted_draft_count == 0u) {
                return cp;
            }
            branch_idx = 1u;
        } else {
            return cp;
        }

        const size_t cslot = topo_.rollback_commit_slot(branch_idx, accepted_draft_count);
        if (cslot >= kSpecForkSlots) {
            return cp;
        }

        size_t path_len = 0u;
        const auto path = topo_.ancestor_path(cslot, path_len);
        if (path_len == 0u || path_len > kMaxCommittedPerRound ||
            path_len != static_cast<size_t>(accepted_draft_count) + 1u) {
            return cp;
        }

        cp.commit_slot          = static_cast<uint8_t>(cslot);
        cp.num_committed_tokens = static_cast<uint8_t>(path_len);
        cp.committed_token_ids.fill(0u);
        for (size_t i = 0u; i < path_len; ++i) {
            const size_t s = static_cast<size_t>(path[i]);
            cp.committed_token_ids[i] = verify_plan.slot_token_ids[s];
        }

        cp.new_kv_len           = verify_plan.base_kv_len + static_cast<uint32_t>(path_len);
        cp.new_gdp_ring_slot    = verify_plan.gdp_write_ring_slot[cslot];
        cp.accepted_draft_count = accepted_draft_count;
        cp.next_pending_token   = next_pending_token;
        cp.winning_branch       = winning_branch;

        // Rollback is unnecessary ONLY when the full primary Branch A path
        // [0, 1, 2, 3] is accepted contiguously (commit_slot == 3).
        // Any shorter Branch A commit (0/1/2) rolls back rejected tail drafts,
        // and any Branch B salvage (4/5/6) discards Branch A and compacts KV.
        cp.rollback_needed = (cslot != specfork::kBranchASlots[specfork::kBranchDepth - 1u]);

        if (winning_branch == specfork::WinningBranch::BranchB) {
            cp.kv_compaction_needed = true;
            cp.kv_copy_count        = accepted_draft_count;
            for (uint8_t i = 0u; i < accepted_draft_count; ++i) {
                // path[1 + i] is in {4, 5, 6}; destination offset relative to base_kv_len is 1 + i.
                cp.kv_copy_src_slot[i]   = static_cast<uint8_t>(path[1u + i]);
                cp.kv_copy_dst_offset[i] = static_cast<uint8_t>(1u + i);
            }
        } else {
            cp.kv_compaction_needed = false;
            cp.kv_copy_count        = 0u;
        }

        cp.valid = true;
        return cp;
    }

    // Bridge directly from specfork::SpecForkVerifier::verify(...) output.
    // Zero heap allocations.
    CommitPlan build_commit_plan(const VerifySlotPlan&         verify_plan,
                                 const specfork::SpecForkResult& verify_res) const noexcept {
        if (!verify_res.valid || verify_res.tokens.empty() ||
            verify_res.accepted_draft_count > specfork::kBranchDepth) {
            return CommitPlan{};
        }
        const uint32_t next_tok = verify_res.tokens.back();
        CommitPlan cp = build_commit_plan_from_outcome(
            verify_plan,
            verify_res.winning_branch,
            static_cast<uint8_t>(verify_res.accepted_draft_count),
            next_tok);
        if (!cp.valid || static_cast<size_t>(cp.commit_slot) != verify_res.commit_slot) {
            return CommitPlan{};
        }
        return cp;
    }

    // Greedy 7-slot verification bridge matching NemoChonkEngine::verify_draft_tokens
    // (deterministic argmax per verify slot). Zero heap allocations; constexpr.
    constexpr CommitPlan build_commit_plan_greedy(
        const VerifySlotPlan&                       verify_plan,
        const std::array<uint32_t, kSpecForkSlots>& target_argmax,
        bool                                        enable_branch_b = true) const noexcept {
        if (!verify_plan.valid) {
            return CommitPlan{};
        }

        const auto& toks = verify_plan.slot_token_ids;
        const uint32_t x1 = target_argmax[0];

        // 1) Branch A check: a_1 == argmax(slot 0)
        if (x1 == toks[1]) {
            uint8_t acc = 1u;
            if (target_argmax[1] == toks[2]) {
                acc = 2u;
                if (target_argmax[2] == toks[3]) {
                    acc = 3u;
                }
            }
            const uint8_t tip_slot = static_cast<uint8_t>(specfork::kBranchASlots[acc - 1u]);
            return build_commit_plan_from_outcome(
                verify_plan, specfork::WinningBranch::BranchA, acc, target_argmax[tip_slot]);
        }

        // 2) Branch B salvage on a_1 rejection: b_1 == x1 and b_1 != a_1
        if (enable_branch_b && x1 == toks[4] && toks[4] != toks[1]) {
            uint8_t acc = 1u;
            if (target_argmax[4] == toks[5]) {
                acc = 2u;
                if (target_argmax[5] == toks[6]) {
                    acc = 3u;
                }
            }
            const uint8_t tip_slot = static_cast<uint8_t>(specfork::kBranchBSlots[acc - 1u]);
            return build_commit_plan_from_outcome(
                verify_plan, specfork::WinningBranch::BranchB, acc, target_argmax[tip_slot]);
        }

        // 3) Residual fallback -> commit root slot 0 only, next token is x1
        return build_commit_plan_from_outcome(
            verify_plan, specfork::WinningBranch::ResidualFallback, 0u, x1);
    }

    // Apply exact KV compaction on a row-indexed KV cache buffer so that
    // Branch B KV slots {4..commit_slot} cleanly overwrite {base+1..base+k}
    // and no rejected Branch A entries remain in [0..new_kv_len).
    // Zero heap allocations.
    template <typename KvEntry>
    static bool apply_kv_compaction(const VerifySlotPlan& verify_plan,
                                    const CommitPlan&     commit_plan,
                                    KvEntry*              kv_buf,
                                    size_t                kv_capacity,
                                    const KvEntry*        scrub_sentinel = nullptr) noexcept {
        if (!verify_plan.valid || !commit_plan.valid || kv_buf == nullptr) {
            return false;
        }
        const size_t base = static_cast<size_t>(verify_plan.base_kv_len);
        if (base + kSpecForkSlots > kv_capacity) {
            return false;
        }
        if (commit_plan.kv_compaction_needed) {
            for (uint8_t i = 0u; i < commit_plan.kv_copy_count; ++i) {
                const size_t src_idx = base + static_cast<size_t>(commit_plan.kv_copy_src_slot[i]);
                const size_t dst_idx = base + static_cast<size_t>(commit_plan.kv_copy_dst_offset[i]);
                // dst_offset (1,2,3) < src_slot (4,5,6) strictly -> non-overlapping forward copy.
                kv_buf[dst_idx] = kv_buf[src_idx];
            }
        }
        if (scrub_sentinel != nullptr) {
            const size_t new_len = static_cast<size_t>(commit_plan.new_kv_len);
            for (size_t idx = new_len; idx < base + kSpecForkSlots; ++idx) {
                kv_buf[idx] = *scrub_sentinel;
            }
        }
        return true;
    }

private:
    specfork::SpecForkTopology topo_{};
};

} // namespace hf::nemochonk::v7_dispatch
