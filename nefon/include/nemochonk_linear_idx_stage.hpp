#pragma once

// Wave-110 Track D: Pure C++20 planner for double-buffered linear pinned-bounce
// INT4 idx-K staging into d_scratch_bf16_ on the unpinned pageable_8m DSA *indexer* leg.
//
// Wave-109 Track D (nemochonk_linear_kv_stage.hpp) only covers the MQA KV leg. Above
// pageable_idx_bounce_rows_ (16 MiB / 72 B = 233,016 rows) the indexer still fell back to
// the CPU AVX-512 brute-force top-K for every prefill query (950 queries x 328K keys x 8
// layers = 5.9 s on live Wave-109 silicon), or to the W50 GSK slab Key-Outer scan over PCIe.
// This planner streams h_idx_layer[0..total_pos) linearly through the existing 2 x 8 MiB
// h_pageable_idx_bounce_ ping-pong halves into d_scratch_bf16_ (92.5 MiB = 1,347,000 rows
// at 72 B/row) so the exact GPU scan (Opus K2 / WMMA) runs 100% on VRAM-resident keys:
//   - 0 B extra VRAM (reuses existing d_scratch_bf16_)
//   - 0 B extra pinned host RAM (reuses existing 16 MiB h_pageable_idx_bounce_)
//
// Chunk math is shared with the KV stage planner (same row/byte layout, same halves).
// Zero CUDA/HIP dependencies (ASan/UBSan CPU-testable).

#include "nemochonk_linear_kv_stage.hpp"

#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::linear_idx_stage {

using LinearIdxStagePlan  = linear_kv_stage::LinearKvStagePlan;
using LinearIdxStageChunk = linear_kv_stage::LinearKvStageChunk;
using linear_kv_stage::chunk_at;
using linear_kv_stage::materialize_chunks;

// Decode-sized passes (M <= 16) keep the incremental CPU AVX-512 / mFlashKV / VCache path:
// a single query over host rows is cheaper than re-staging a whole layer per step.
inline constexpr int kMaxCpuDecodeM = 16;

struct LinearIdxStageInput {
    bool   enabled                 = false; // NEFON_PREFILL_LINEAR_IDX_STAGE
    bool   idx_pageable             = false; // unpinned DDR5 idx pool serves this pass (!idx_native)
    bool   stream_capturing         = false; // graph capture: event record/sync is illegal
    bool   kv_prefetch_active       = false; // d_scratch_bf16_ is (partly) in flight on kv_stage_stream_
    bool   is_batch_packet          = false; // d_batch_pkt != nullptr: slot rows are not one contiguous layer
    bool   has_scratch_bf16         = false;
    bool   has_bounce_host          = false; // h_pageable_idx_bounce_
    bool   has_host_idx_layer       = false; // h_idx_layer
    bool   use_sparse               = false;
    int    M                        = 0;
    int    total_pos                = 0;
    int    dsa_topk                 = 0;
    size_t row_bytes                = 0;    // dsa_idx_k_row_bytes_ (72 for INT4/128)
    size_t bounce_bytes             = 0;    // pageable_idx_bounce_bytes_ (16 MiB)
    size_t scratch_bytes            = 0;    // scratch_bf16_elems_ * sizeof(__nv_bfloat16)
    bool local_verify = false; // Opt-in solo verify can stage even below the bounce limit.
};

// Eligible only when the full layer exceeds the single-shot bounce (the CPU / GSK region,
// i.e. total_pos > pageable_idx_bounce_rows_) and fits cleanly inside d_scratch_bf16_.
inline LinearIdxStagePlan plan_linear_idx_stage(const LinearIdxStageInput& in) noexcept {
    LinearIdxStagePlan plan{};
    if (!in.enabled || !in.idx_pageable || in.stream_capturing || in.kv_prefetch_active ||
        in.is_batch_packet || !in.has_scratch_bf16 || !in.has_bounce_host ||
        !in.has_host_idx_layer || !in.use_sparse) {
        return plan;
    }
    const bool verify = in.local_verify && in.M >= 2 && in.M <= 8 && in.row_bytes == 72;
    if ((!verify && in.M <= kMaxCpuDecodeM) || in.total_pos <= 0 || in.total_pos <= in.dsa_topk ||
        in.row_bytes == 0u || in.bounce_bytes < 2u * in.row_bytes || in.scratch_bytes == 0u) {
        return plan;
    }
    size_t full_bytes = 0u;
    if (linear_kv_stage::safe_mul_overflow(static_cast<size_t>(in.total_pos), in.row_bytes, full_bytes)) {
        return plan;
    }
    if ((!verify && full_bytes <= in.bounce_bytes) || full_bytes > in.scratch_bytes) {
        return plan;
    }
    const size_t raw_half_bytes = in.bounce_bytes / 2u;
    const size_t half_rows = raw_half_bytes / in.row_bytes;
    if (half_rows == 0u) return plan;
    size_t half_bytes = 0u;
    if (linear_kv_stage::safe_mul_overflow(half_rows, in.row_bytes, half_bytes) || half_bytes == 0u) {
        return plan;
    }
    const size_t total_rows = static_cast<size_t>(in.total_pos);
    plan.eligible   = true;
    plan.full_bytes = full_bytes;
    plan.half_bytes = half_bytes;
    plan.half_rows  = half_rows;
    plan.total_rows = total_rows;
    plan.num_chunks = (total_rows + half_rows - 1u) / half_rows;
    return plan;
}

} // namespace hf::nemochonk::linear_idx_stage
