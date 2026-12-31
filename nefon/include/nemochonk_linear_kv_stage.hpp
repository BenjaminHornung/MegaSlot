#pragma once

// Wave-109 Track D: Pure C++20 planner for double-buffered linear pinned-bounce
// KV staging into d_scratch_bf16_ when !kv_native_pinned (e.g. B=4 mode).
//
// Zero CUDA/HIP dependencies (ASan/UBSan CPU-testable).
// Eliminates the expensive CPU 8-thread random tiled gather + index dedup +
// overlapping re-copies on [70K..404K] token contexts in B=4 mode with:
//   - 0 B extra VRAM (reuses existing d_scratch_bf16_)
//   - 0 B extra pinned host RAM (reuses existing 16 MiB h_pageable_kv_bounce_)
//   - Linear sequential memcpy + ping-pong async H2D + single MQA launch.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::linear_kv_stage {

struct LinearKvStageInput {
    bool   enabled                 = false;
    bool   kv_pageable             = false;
    bool   kv_native               = false;
    bool   kv_prefetch_active      = false;
    bool   has_scratch_bf16        = false;
    bool   has_bounce_host         = false;
    bool   has_host_kv_layer       = false;
    bool   has_host_sel            = false;
    bool   use_sparse              = false;
    int    M                       = 0;
    int    total_pos               = 0;
    int    dsa_topk                = 0;
    size_t row_bytes               = 0;
    size_t bounce_bytes            = 0;
    size_t scratch_bytes           = 0;
};

struct LinearKvStageChunk {
    size_t row_off    = 0;
    size_t rows       = 0;
    size_t byte_off   = 0;
    size_t byte_count = 0;
    int    half_idx   = 0; // 0 or 1 ping-pong slot inside h_pageable_kv_bounce_
};

struct LinearKvStagePlan {
    bool   eligible         = false;
    size_t full_bytes       = 0;
    size_t half_bytes       = 0;
    size_t half_rows        = 0;
    size_t total_rows       = 0;
    size_t num_chunks       = 0;
};

inline constexpr bool safe_mul_overflow(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return false;
    }
    if (a > std::numeric_limits<size_t>::max() / b) {
        out = 0u;
        return true;
    }
    out = a * b;
    return false;
}

inline LinearKvStagePlan plan_linear_kv_stage(const LinearKvStageInput& in) noexcept {
    LinearKvStagePlan plan{};
    if (!in.enabled || !in.kv_pageable || in.kv_native || in.kv_prefetch_active ||
        !in.has_scratch_bf16 || !in.has_bounce_host || !in.has_host_kv_layer) {
        return plan;
    }
    if (in.M <= 16 || in.total_pos <= 0 || in.row_bytes == 0u ||
        in.bounce_bytes < 2u * in.row_bytes || in.scratch_bytes == 0u) {
        return plan;
    }
    // Sparse prefill MQA needs host top-k/count pointers to upload once async.
    if (in.use_sparse && in.total_pos > in.dsa_topk && !in.has_host_sel) {
        return plan;
    }
    size_t full_bytes = 0u;
    if (safe_mul_overflow(static_cast<size_t>(in.total_pos), in.row_bytes, full_bytes)) {
        return plan;
    }
    // Only engage when full layer KV exceeds single-shot bounce (already handled fast)
    // and fits cleanly inside existing d_scratch_bf16_ (0 B extra VRAM).
    if (full_bytes <= in.bounce_bytes || full_bytes > in.scratch_bytes) {
        return plan;
    }
    // Half-buffer sizing aligned to whole rows and 4 KiB-friendly boundary where possible.
    const size_t raw_half_bytes = in.bounce_bytes / 2u;
    const size_t half_rows = raw_half_bytes / in.row_bytes;
    if (half_rows == 0u) return plan;
    size_t half_bytes = 0u;
    if (safe_mul_overflow(half_rows, in.row_bytes, half_bytes) || half_bytes == 0u) {
        return plan;
    }
    const size_t total_rows = static_cast<size_t>(in.total_pos);
    const size_t num_chunks = (total_rows + half_rows - 1u) / half_rows;
    plan.eligible   = true;
    plan.full_bytes = full_bytes;
    plan.half_bytes = half_bytes;
    plan.half_rows  = half_rows;
    plan.total_rows = total_rows;
    plan.num_chunks = num_chunks;
    return plan;
}

inline LinearKvStageChunk chunk_at(const LinearKvStagePlan& plan, size_t idx) noexcept {
    LinearKvStageChunk c{};
    if (!plan.eligible || idx >= plan.num_chunks || plan.half_rows == 0u) return c;
    const size_t row_bytes = plan.half_bytes / plan.half_rows;
    const size_t row_off = idx * plan.half_rows;
    const size_t rows = std::min(plan.half_rows, plan.total_rows - row_off);
    c.row_off    = row_off;
    c.rows       = rows;
    c.byte_off   = row_off * row_bytes;
    c.byte_count = rows * row_bytes;
    c.half_idx   = static_cast<int>(idx & 1u);
    return c;
}

inline std::vector<LinearKvStageChunk> materialize_chunks(const LinearKvStagePlan& plan) {
    std::vector<LinearKvStageChunk> out;
    if (!plan.eligible) return out;
    out.reserve(plan.num_chunks);
    for (size_t i = 0; i < plan.num_chunks; ++i) {
        out.push_back(chunk_at(plan, i));
    }
    return out;
}

} // namespace hf::nemochonk::linear_kv_stage
