#pragma once

// ============================================================================
// Wave-100 Patch 04: Pure C++20 Prefill 10K+ tok/s Wall-Breaker Planner.
//
// Zero CUDA/HIP dependencies (ASan/UBSan/LSan CPU-testable). Covers:
//   1. Wall #1: SB=8192 budget-safe superbatch sizing (0 B extra permanent VRAM,
//      pairs cleanly with W98-T4 WideRes <= 2048 MALL sub-tiling) and dynamic
//      BM=32/64 (with 16-row n_m16 early exit) W2-IU8 bucket(0) tile planning
//      (0% bucket(0) FP16 fallback).
//   2. Wall #3A: GDP-WY compact 1,064-insn from_prep dispatch gate for M >= 1024.
//   3. Wall #3B: SDMA0 dedicated side-stream double-buffered Box64-filtered
//      Key-Outer (IdxK + K4V2) prefetch schedule & hazard-free simulator.
//   4. Tier-2 Opt-In: Prefill WSS-MoE tail pruning (NEFON_PREFILL_WSS_MOE_K)
//      strictly pinning k = 10 on [0..256), [T-512..T), and 100% of decode steps.
// ============================================================================

#include "nemochonk_wideres_mall_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::prefill_w100 {

inline constexpr int    kDefaultSuperBatch           = 4096;
inline constexpr int    kTargetSuperBatch            = 8192;
inline constexpr int    kMaxWideResMallTileRows      = wideres_mall_tile::kWideResMallMaxTileRows; // 2048
inline constexpr int    kCoreFF                      = 4096;
inline constexpr int    kCoreL                       = 768;
inline constexpr int    kCoreE                       = 512;
inline constexpr int    kCoreTopK                    = 10;
inline constexpr int    kCoreDsaLayers               = 8;

inline constexpr int    kGdpWyFromPrepMinM           = 1024;

inline constexpr int    kPwssDefaultSinkGuard        = 256;
inline constexpr int    kPwssDefaultQueryTailGuard   = 512;
inline constexpr int    kPwssMinK                    = 6;
inline constexpr int    kPwssMaxK                    = 9;

inline constexpr int    kSdmaNumBuffers              = 2;
inline constexpr int    kBox64BlockTokens            = 64;
inline constexpr int    kBox64SlabTokens             = 4096;
inline constexpr size_t kIdxKRowBytes                = 72ULL;
inline constexpr size_t kK4V2RowBytes                = 144ULL;
inline constexpr size_t kKeyOuterRowBytes            = kIdxKRowBytes + kK4V2RowBytes; // 216 B/tok
inline constexpr double kPcie4x16SustainedGBps       = 25.5;
inline constexpr double kNonDsaWindowMs4K            = 58.0; // 9 non-DSA blocks (~58 ms @ 4K chunk)

// ----------------------------------------------------------------------------
// 1. Wall #1: SB=8192 budget-safe sizing + dynamic BM=32/64 W2-IU8 planner
// ----------------------------------------------------------------------------

struct Sb8192PlanResult {
    int    selected_sb        = 0;
    int    wideres_tile_rows  = 0;
    size_t wideres_tile_bytes = 0;
    bool   used_sb8192        = false;
    bool   stepped_down       = false;
};

template <typename EstBytesFn>
inline Sb8192PlanResult plan_sb8192_budget_safe(
    int requested_sb,
    int max_chunk,
    int max_seq_len,
    size_t arena_free_bytes,
    size_t min_moe_headroom,
    bool w100_enabled,
    int H,
    int num_res,
    bool wide_res_fp24,
    bool wideres_mall_tile_requested,
    EstBytesFn&& est_step5_bytes) noexcept {
    Sb8192PlanResult out{};
    const bool enable_wr_tile = wideres_mall_tile_requested || w100_enabled;
    out.wideres_tile_rows = wideres_mall_tile::resolve_wideres_mall_tile_rows(
        H, num_res, wide_res_fp24, enable_wr_tile, kMaxWideResMallTileRows);
    out.wideres_tile_bytes = (out.wideres_tile_rows > 0)
        ? wideres_mall_tile::wideres_working_set_bytes(out.wideres_tile_rows, H, num_res, wide_res_fp24)
        : 0ULL;

    if (!w100_enabled || max_chunk <= 0 || max_seq_len <= 0) {
        out.selected_sb = requested_sb;
        return out;
    }

    int target = std::max(requested_sb, kTargetSuperBatch);
    target = std::min(target, max_seq_len);
    if (target >= max_chunk) {
        target = (target / max_chunk) * max_chunk;
    }
    if (target < 2 * max_chunk) {
        out.selected_sb = (requested_sb >= 2 * max_chunk) ? requested_sb : 0;
        return out;
    }

    auto fits = [&](int mw) -> bool {
        const size_t need = est_step5_bytes(max_chunk, mw);
        if (need > std::numeric_limits<size_t>::max() - min_moe_headroom) return false;
        return (need + min_moe_headroom) <= arena_free_bytes;
    };

    int cand = target;
    while (cand >= 2 * max_chunk && !fits(cand)) {
        out.stepped_down = true;
        int next = (cand > 8192) ? 8192
                 : (cand > 6144) ? 6144
                 : (cand > 4096) ? 4096
                 : (cand > 2048) ? 2048
                 : (cand > 1024) ? 1024 : 0;
        // W108-F: keep every step-down candidate an exact multiple of max_chunk
        // (prevents e.g. max_chunk=4096 stepping 8192->6144 non-multiple).
        if (next >= max_chunk) {
            next = (next / max_chunk) * max_chunk;
        }
        if (next >= cand) {
            next = cand - max_chunk;
        }
        if (next <= 0) {
            cand = 0;
            break;
        }
        cand = next;
    }
    if (cand < 2 * max_chunk) {
        out.selected_sb = 0;
        return out;
    }
    out.selected_sb = cand;
    out.used_sb8192 = (cand == kTargetSuperBatch);
    return out;
}

// W108-F: Joint budget-safe (chunk, super-batch) planner for B=4 HOT=65536 + W100_WALLS=1.
// Fixes the step-down trap where requesting (chunk=2048, W100_WALLS=1 -> SB=8192) inside a
// tight B=4 arena caused plan_sb8192_budget_safe() to zero out SB=0 before chunk stepped down
// 2048->1024, leaving super-batch & prefill chunk graphs permanently disabled!
// Priority order:
//   1. Requested chunk (e.g. 2048) with largest fitting SB multiple (8192->6144->4096).
//   2. If requested chunk cannot fit any SB >= 2*chunk, gracefully step chunk down
//      (4096->2048->1024->512) and re-plan SB (preserving super-batch & prefill chunk graphs!).
//   3. Only disable SB (selected_sb=0) if even (min_chunk, 2*min_chunk) exceeds arena budget.
struct ChunkSbBudgetPlan {
    int    selected_chunk     = 0;
    int    selected_sb        = 0;
    int    wideres_tile_rows  = 0;
    size_t wideres_tile_bytes = 0;
    size_t est_step5_bytes    = 0;
    bool   used_sb8192        = false;
    bool   stepped_down_sb    = false;
    bool   stepped_down_chunk = false;
};

template <typename EstBytesFn>
inline ChunkSbBudgetPlan plan_chunk_and_sb_budget_safe(
    int requested_chunk,
    int requested_sb,
    int max_seq_len,
    size_t arena_free_bytes,
    size_t min_moe_headroom,
    bool w100_enabled,
    int H,
    int num_res,
    bool wide_res_fp24,
    bool wideres_mall_tile_requested,
    EstBytesFn&& est_step5_bytes,
    int min_chunk = 512) noexcept {
    ChunkSbBudgetPlan out{};
    const bool enable_wr_tile = wideres_mall_tile_requested || w100_enabled;
    out.wideres_tile_rows = wideres_mall_tile::resolve_wideres_mall_tile_rows(
        H, num_res, wide_res_fp24, enable_wr_tile, kMaxWideResMallTileRows);
    out.wideres_tile_bytes = (out.wideres_tile_rows > 0)
        ? wideres_mall_tile::wideres_working_set_bytes(out.wideres_tile_rows, H, num_res, wide_res_fp24)
        : 0ULL;

    if (requested_chunk <= 0 || max_seq_len <= 0) {
        out.selected_chunk = requested_chunk;
        out.selected_sb = requested_sb;
        return out;
    }

    const int eff_min_chunk = std::max(1, std::min(min_chunk, requested_chunk));
    auto fits = [&](int ms, int mw) -> bool {
        const size_t need = est_step5_bytes(ms, mw);
        if (need > std::numeric_limits<size_t>::max() - min_moe_headroom) return false;
        return (need + min_moe_headroom) <= arena_free_bytes;
    };

    auto next_smaller_chunk = [&](int c) noexcept -> int {
        if (c > 4096) return 4096;
        if (c > 2048) return 2048;
        if (c > 1024) return 1024;
        if (c > 512)  return 512;
        return 0;
    };

    // Pass 1: Find highest chunk <= requested_chunk that fits a valid super-batch (>= 2*chunk).
    int chunk = requested_chunk;
    while (chunk >= eff_min_chunk) {
        const Sb8192PlanResult sb_plan = plan_sb8192_budget_safe(
            requested_sb, chunk, max_seq_len, arena_free_bytes, min_moe_headroom,
            w100_enabled, H, num_res, wide_res_fp24, wideres_mall_tile_requested, est_step5_bytes);
        if (sb_plan.selected_sb >= 2 * chunk && fits(chunk, sb_plan.selected_sb)) {
            out.selected_chunk     = chunk;
            out.selected_sb        = sb_plan.selected_sb;
            out.est_step5_bytes    = est_step5_bytes(chunk, sb_plan.selected_sb);
            out.used_sb8192        = sb_plan.used_sb8192;
            out.stepped_down_sb    = sb_plan.stepped_down || (sb_plan.selected_sb < requested_sb);
            out.stepped_down_chunk = (chunk < requested_chunk);
            return out;
        }
        const int nxt = next_smaller_chunk(chunk);
        if (nxt <= 0 || nxt >= chunk || nxt < eff_min_chunk) break;
        chunk = nxt;
    }

    // Pass 2: Even (min_chunk, 2*min_chunk) exceeds budget -> pick highest single-chunk without SB.
    chunk = requested_chunk;
    while (chunk >= eff_min_chunk) {
        if (fits(chunk, chunk)) {
            out.selected_chunk     = chunk;
            out.selected_sb        = 0;
            out.est_step5_bytes    = est_step5_bytes(chunk, chunk);
            out.used_sb8192        = false;
            out.stepped_down_sb    = (requested_sb > 0 || w100_enabled);
            out.stepped_down_chunk = (chunk < requested_chunk);
            return out;
        }
        const int nxt = next_smaller_chunk(chunk);
        if (nxt <= 0 || nxt >= chunk || nxt < eff_min_chunk) break;
        chunk = nxt;
    }

    // Last resort: clamp to eff_min_chunk without SB.
    out.selected_chunk     = eff_min_chunk;
    out.selected_sb        = 0;
    out.est_step5_bytes    = est_step5_bytes(eff_min_chunk, eff_min_chunk);
    out.stepped_down_sb    = true;
    out.stepped_down_chunk = (eff_min_chunk < requested_chunk);
    return out;
}

// Dynamic BM=32 vs BM=64 tile selection for bucket(0) (1 <= cnt <= 64).
// Returns 0 for empty/invalid, 32 for cnt in [1..32], 64 for cnt in [33..64].
inline constexpr int select_w2_iu8_b0_tile_m(int cnt) noexcept {
    if (cnt <= 0) return 0;
    if (cnt <= 32) return 32;
    return 64;
}

// Exact number of 16-row WMMA strips active for bucket(0) (1 <= cnt <= 64).
// Returns 0 for empty, 1 (16 rows) for 1..16, 2 (32) for 17..32,
// 3 (48) for 33..48, 4 (64) for 49..64.
inline constexpr int select_w2_iu8_b0_m16_tiles(int cnt) noexcept {
    if (cnt <= 0) return 0;
    const int n = (cnt + 15) >> 4;
    return (n > 4) ? 4 : n;
}

// Unified W2-IU8 bucket selector when NEFON_PREFILL_W100_WALLS=1.
// Returns 0 (empty), 32 (cnt 1..32), 64 (cnt 33..64), 128 (cnt 65..128), or 256 (cnt >= 129).
// Eliminates 100% of bucket(0) FP16 fallback (every cnt >= 1 routes to IU8).
inline constexpr int select_w2_iu8_bucket_bm(int cnt) noexcept {
    if (cnt <= 0) return 0;
    if (cnt <= 32) return 32;
    if (cnt <= 64) return 64;
    if (cnt <= 128) return 128;
    return 256;
}

inline constexpr bool w100_w2_iu8_b0_shape_eligible(
    bool flag_on,
    int FF,
    int L,
    int E,
    int grid_u,
    int w2_mode,
    int out_mode,
    bool has_topk_w,
    int K,
    bool has_w2_bits_off,
    bool k_grid2_eq_1,
    bool nblock_outer) noexcept {
    if (!flag_on || nblock_outer || !k_grid2_eq_1) return false;
    if (FF != kCoreFF || L != kCoreL) return false;
    if (E <= 0 || grid_u <= 0) return false;
    if (w2_mode != 15 && w2_mode != 2 && w2_mode != 215) return false;
    if (w2_mode == 215 && !has_w2_bits_off) return false;
    if (out_mode < 0 || out_mode > 3) return false;
    if (out_mode == 3 && (!has_topk_w || K <= 0)) return false;
    return true;
}

struct ZipfTilePaddingStats {
    uint64_t real_pairs                 = 0;
    uint64_t total_tiles                = 0;
    uint64_t b0_tiles                   = 0;
    uint64_t b1_tiles                   = 0;
    uint64_t b2_tiles                   = 0;
    uint64_t b0_fp16_fallback_legacy    = 0;
    uint64_t b0_fp16_fallback_w100      = 0;
    uint64_t padded_rows_legacy         = 0;
    uint64_t padded_rows_bm32_64        = 0;
    uint64_t padded_rows_dyn16_b0       = 0;
    uint64_t padded_rows_dyn16_all      = 0;

    double b0_tile_share() const noexcept {
        return total_tiles ? (double(b0_tiles) / double(total_tiles)) : 0.0;
    }
    double pad_factor_legacy() const noexcept {
        return real_pairs ? (double(padded_rows_legacy) / double(real_pairs)) : 1.0;
    }
    double pad_factor_bm32_64() const noexcept {
        return real_pairs ? (double(padded_rows_bm32_64) / double(real_pairs)) : 1.0;
    }
    double pad_factor_dyn16_b0() const noexcept {
        return real_pairs ? (double(padded_rows_dyn16_b0) / double(real_pairs)) : 1.0;
    }
    double pad_factor_dyn16_all() const noexcept {
        return real_pairs ? (double(padded_rows_dyn16_all) / double(real_pairs)) : 1.0;
    }
    double row_util_dyn16_all() const noexcept {
        return padded_rows_dyn16_all ? (double(real_pairs) / double(padded_rows_dyn16_all)) : 1.0;
    }
};

inline ZipfTilePaddingStats compute_tile_padding_stats(const std::vector<int>& expert_counts) noexcept {
    ZipfTilePaddingStats st{};
    for (int raw_c : expert_counts) {
        if (raw_c <= 0) continue;
        st.real_pairs += static_cast<uint64_t>(raw_c);
        int rem = raw_c;
        while (rem >= 129) {
            st.padded_rows_legacy   += 256u;
            st.padded_rows_bm32_64  += 256u;
            st.padded_rows_dyn16_b0 += 256u;
            rem = (rem > 256) ? (rem - 256) : 0;
            ++st.total_tiles;
            ++st.b2_tiles;
        }
        if (rem >= 65) {
            st.padded_rows_legacy   += 128u;
            st.padded_rows_bm32_64  += 128u;
            st.padded_rows_dyn16_b0 += 128u;
            ++st.total_tiles;
            ++st.b1_tiles;
        } else if (rem >= 1) {
            st.padded_rows_legacy   += 64u;
            st.padded_rows_bm32_64  += static_cast<uint64_t>(select_w2_iu8_b0_tile_m(rem));
            st.padded_rows_dyn16_b0 += static_cast<uint64_t>(select_w2_iu8_b0_m16_tiles(rem) * 16);
            ++st.total_tiles;
            ++st.b0_tiles;
            ++st.b0_fp16_fallback_legacy;
            // b0_fp16_fallback_w100 remains 0: 100% routed to W100 IU8.
        }
        int rem_all = raw_c;
        while (rem_all >= 256) {
            st.padded_rows_dyn16_all += 256u;
            rem_all -= 256;
        }
        if (rem_all > 0) {
            st.padded_rows_dyn16_all += static_cast<uint64_t>(((rem_all + 15) >> 4) * 16);
        }
    }
    return st;
}

// ----------------------------------------------------------------------------
// 2. Wall #3A: GDP-WY compact 1,064-insn from_prep dispatch gate
// ----------------------------------------------------------------------------

inline constexpr bool gdp_wy_should_use_from_prep(
    int M, int H_QK, int H_V, bool w100_enabled, bool affine_on) noexcept {
    if (!w100_enabled || affine_on) return false;
    if (M < kGdpWyFromPrepMinM) return false;
    if (H_QK <= 0 || H_V <= 0 || H_QK != H_V) return false;
    return true;
}

// ----------------------------------------------------------------------------
// 3. Wall #3B: SDMA0 double-buffer Box64 Key-Outer prefetch planner
// ----------------------------------------------------------------------------

struct SdmaSlabRun {
    int start_row = 0;
    int rows      = 0;
};

// Coalesce contiguous active Box64 slabs (slab_mask[s] != 0) into minimal DMA runs.
inline std::vector<SdmaSlabRun> coalesce_box64_slab_runs(
    const uint8_t* slab_mask,
    int num_slabs,
    int total_rows,
    int slab_tokens = kBox64SlabTokens) {
    std::vector<SdmaSlabRun> runs;
    if (!slab_mask || num_slabs <= 0 || total_rows <= 0 || slab_tokens <= 0) return runs;
    int cur_start = -1;
    int cur_end   = -1;
    for (int s = 0; s < num_slabs; ++s) {
        if (slab_mask[s] == 0u) continue;
        const int lo = s * slab_tokens;
        if (lo >= total_rows) break;
        const int hi = std::min(total_rows, lo + slab_tokens);
        if (hi <= lo) continue;
        if (cur_start < 0) {
            cur_start = lo;
            cur_end   = hi;
        } else if (lo == cur_end) {
            cur_end = hi;
        } else {
            runs.push_back(SdmaSlabRun{cur_start, cur_end - cur_start});
            cur_start = lo;
            cur_end   = hi;
        }
    }
    if (cur_start >= 0) {
        runs.push_back(SdmaSlabRun{cur_start, cur_end - cur_start});
    }
    return runs;
}

struct SdmaPrefetchSlot {
    bool     in_flight        = false;
    int      step             = -1;
    int      layer_ordinal    = -1;
    int      rows             = 0;
    size_t   idx_bytes        = 0;
    size_t   kv_bytes         = 0;
    size_t   total_bytes      = 0;
    double   submit_ms        = 0.0;
    double   dma_done_ms      = 0.0;
    double   consume_start_ms = 0.0;
    double   consume_end_ms   = 0.0;
};

struct SdmaSimSummary {
    int    steps                 = 0;
    int    buffer_hazards        = 0;
    double max_layer_dma_ms      = 0.0;
    double total_pcie_bytes_mb   = 0.0;
    double total_pcie_stall_ms   = 0.0;
    double hidden_pct            = 100.0;
};

// Simulates an 8-layer double-buffered SDMA0 ping-pong prefetch schedule across
// [512K..8M] token prompts with Box64-filtered Key-Outer (IdxK + K4V2) payloads.
inline SdmaSimSummary simulate_sdma_key_outer_schedule(
    int num_dsa_layers,
    int total_tokens,
    double survive_ratio = 0.125,
    double pcie_gbps = kPcie4x16SustainedGBps,
    double compute_window_ms = kNonDsaWindowMs4K,
    double dsa_compute_ms = 2.0,
    size_t row_bytes = kKeyOuterRowBytes) noexcept {
    SdmaSimSummary sum{};
    if (num_dsa_layers <= 0 || total_tokens <= 0 || pcie_gbps <= 0.0) return sum;
    const double clamped_surv = std::clamp(survive_ratio, 0.0, 1.0);
    // Mean causal history attended across a prompt of length T is T / 2.
    const double mean_causal_rows = 0.5 * static_cast<double>(total_tokens);
    const double active_rows = std::ceil(mean_causal_rows * clamped_surv);
    const size_t layer_bytes = static_cast<size_t>(active_rows) * row_bytes;
    const double bytes_mb = static_cast<double>(layer_bytes) / 1.0e6;
    const double dma_ms = bytes_mb / pcie_gbps; // GB/s == MB/ms

    SdmaPrefetchSlot slots[kSdmaNumBuffers]{};
    // Layer 0 is preceded by the first non-DSA compute window (GDP+MoE blocks).
    double gpu_time_ms = compute_window_ms;
    double sdma_free_ms = 0.0;
    double total_dma_ms = 0.0;

    for (int step = 0; step < num_dsa_layers; ++step) {
        const int slot = step & 1;
        // Hazard check 1: SDMA must not overwrite slot until prior consumer finished.
        const double slot_ready_ms = slots[slot].in_flight ? slots[slot].consume_end_ms : 0.0;
        // Issue prefetch for layer `step` immediately after layer `step-1`'s DSA phase begins
        // the intervening non-DSA compute window (for step 0, before window 0 starts).
        const double submit_ms = (step == 0) ? 0.0 : (gpu_time_ms - compute_window_ms);
        if (slots[slot].in_flight && submit_ms < slots[slot].consume_end_ms - 1e-9) {
            ++sum.buffer_hazards;
        }
        const double dma_start_ms = std::max({submit_ms, sdma_free_ms, slot_ready_ms});
        const double dma_done_ms  = dma_start_ms + dma_ms;
        sdma_free_ms = dma_done_ms;

        // Hazard check 2: compute waits for ev_sdma_pf_done_[slot].
        const double consume_start_ms = std::max(gpu_time_ms, dma_done_ms);
        const double stall_ms = std::max(0.0, consume_start_ms - gpu_time_ms);
        if (consume_start_ms < dma_done_ms - 1e-9) {
            ++sum.buffer_hazards;
        }
        const double consume_end_ms = consume_start_ms + dsa_compute_ms;

        slots[slot] = SdmaPrefetchSlot{
            true, step, step, static_cast<int>(active_rows),
            static_cast<size_t>(active_rows) * kIdxKRowBytes,
            static_cast<size_t>(active_rows) * kK4V2RowBytes,
            layer_bytes, submit_ms, dma_done_ms, consume_start_ms, consume_end_ms
        };

        // Advance GPU clock through DSA compute + next non-DSA compute window.
        gpu_time_ms = consume_end_ms + compute_window_ms;
        sum.total_pcie_stall_ms += stall_ms;
        sum.max_layer_dma_ms = std::max(sum.max_layer_dma_ms, dma_ms);
        sum.total_pcie_bytes_mb += bytes_mb;
        total_dma_ms += dma_ms;
        ++sum.steps;
    }
    sum.hidden_pct = (total_dma_ms > 0.0)
        ? std::clamp(100.0 * (1.0 - sum.total_pcie_stall_ms / total_dma_ms), 0.0, 100.0)
        : 100.0;
    return sum;
}

// ----------------------------------------------------------------------------
// 4. Tier-2 Opt-In: Prefill WSS-MoE tail pruning (NEFON_PREFILL_WSS_MOE_K)
// ----------------------------------------------------------------------------

inline constexpr int resolve_pwss_k_pf(int env_k, int model_k = kCoreTopK) noexcept {
    if (env_k < kPwssMinK || env_k > kPwssMaxK) return 0;
    if (model_k <= 0 || env_k >= model_k) return 0;
    return env_k;
}

struct PwssTokenDecision {
    int  effective_k     = kCoreTopK;
    bool is_pruned       = false;
    bool is_sink_pinned  = false;
    bool is_tail_pinned  = false;
    bool is_decode_pinned = false;
};

inline constexpr PwssTokenDecision pwss_effective_k_for_token(
    int abs_pos,
    int total_prompt_tokens,
    bool is_decode,
    int model_k = kCoreTopK,
    int k_pf = 0,
    int sink_guard = kPwssDefaultSinkGuard,
    int query_tail_guard = kPwssDefaultQueryTailGuard) noexcept {
    PwssTokenDecision d{};
    d.effective_k = model_k;
    if (is_decode) {
        d.is_decode_pinned = true;
        return d;
    }
    const int eff_k_pf = resolve_pwss_k_pf(k_pf, model_k);
    if (eff_k_pf <= 0 || total_prompt_tokens <= 0 || abs_pos < 0) {
        return d;
    }
    const int s_guard = (sink_guard > 0) ? sink_guard : 0;
    const int t_guard = (query_tail_guard > 0) ? query_tail_guard : 0;
    if (total_prompt_tokens <= s_guard + t_guard) {
        d.is_sink_pinned = (abs_pos < s_guard);
        d.is_tail_pinned = (abs_pos >= total_prompt_tokens - t_guard);
        return d;
    }
    if (abs_pos < s_guard) {
        d.is_sink_pinned = true;
        return d;
    }
    if (abs_pos >= total_prompt_tokens - t_guard) {
        d.is_tail_pinned = true;
        return d;
    }
    d.effective_k = eff_k_pf;
    d.is_pruned = true;
    return d;
}

// Exact CPU mirror of `nemochonk_w100_pwss_prefill_prune_kernel`.
// Keeps the top `eff_k` experts ranked by Wiener-weighted mass |w_j| * phi[e_j]
// (deterministic tie-break: smaller expert id wins), sets dropped tail slots
// to (-1, 0.0f), and renormalizes surviving weights so sum(kept) == sum(orig).
inline bool pwss_prune_row_cpu(
    int32_t* topk_ids,
    float* topk_weights,
    const float* phi_row,
    int num_experts,
    int top_k,
    int abs_pos,
    int total_prompt_tokens,
    bool is_decode,
    int k_pf,
    int sink_guard = kPwssDefaultSinkGuard,
    int query_tail_guard = kPwssDefaultQueryTailGuard) noexcept {
    if (!topk_ids || !topk_weights || top_k <= 0 || top_k > 16) return false;
    const PwssTokenDecision dec = pwss_effective_k_for_token(
        abs_pos, total_prompt_tokens, is_decode, top_k, k_pf, sink_guard, query_tail_guard);
    if (!dec.is_pruned) return false;

    const int eff_k = dec.effective_k;
    int valid_cnt = 0;
    float sum_orig = 0.0f;
    float scores[16]{};
    bool kept[16]{};
    for (int j = 0; j < top_k; ++j) {
        const int32_t eid = topk_ids[j];
        if (eid >= 0 && (num_experts <= 0 || eid < num_experts)) {
            const float phi = (phi_row && num_experts > 0) ? phi_row[eid] : 1.0f;
            scores[j] = std::fabs(topk_weights[j]) * phi;
            sum_orig += topk_weights[j];
            ++valid_cnt;
        } else {
            scores[j] = -1.0f;
        }
    }
    if (valid_cnt <= eff_k) return false;

    for (int pick = 0; pick < eff_k; ++pick) {
        int best_j = -1;
        float best_s = -1.0f;
        int32_t best_e = std::numeric_limits<int32_t>::max();
        for (int j = 0; j < top_k; ++j) {
            if (kept[j] || scores[j] < 0.0f) continue;
            const int32_t eid = topk_ids[j];
            if (scores[j] > best_s || (scores[j] == best_s && eid < best_e)) {
                best_s = scores[j];
                best_e = eid;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        kept[best_j] = true;
    }

    float sum_kept = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        if (kept[j]) {
            sum_kept += topk_weights[j];
        } else {
            topk_ids[j] = -1;
            topk_weights[j] = 0.0f;
        }
    }
    if (sum_kept > 0.0f) {
        const float inv = sum_orig / sum_kept;
        for (int j = 0; j < top_k; ++j) {
            if (kept[j]) topk_weights[j] *= inv;
        }
    }
    return true;
}

} // namespace hf::nemochonk::prefill_w100
