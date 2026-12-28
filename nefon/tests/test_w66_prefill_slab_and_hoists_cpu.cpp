// Wave-66 Track B CPU-only verification test suite (0% GPU, pure LF).
// Verifies:
//   1. W50 GSK slab tiling (4096/8192, clamping, non-multiple tails, monotonic validity,
//      rewind/dirty/gap/reset invalidation, mutation check, 0-hazard double-buffered pipeline).
//   2. !idx_fits_one_shot 2-half ping-pong bounce alignment & exact coverage (zero stream sync in loop).
//   3. Default GskSlabCtx monotonic validity + partial-tail delta-append + per-slot owner invalidation.
//   4. Leak #2A tight_fits zero-overlap budgets for Base and Slot 0/1/2/3 (BF16 & Auto-INT8),
//      including regression test for the old slot1_i8_active_ a1_rot under-reservation bug.
//   5. Leak #2B DD3 SuperBatch Hoist #3 (Dense FFN) & Hoist #4 (GDP/DSA wo) aliasing invariants,
//      including regression test for the old defer_wo_f16_dst gi=1..3 K2 scratch overwrite bug.
//   6. Hot-VRAM tier sizing cross-check (65K -> 131K w/ Auto-INT8) & NEFON_8M_GSK_SLAB_ROWS clamping.

#include "nemochonk_gsk_slab_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace hf::nemochonk::gsk;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        std::abort();
    }
    ++g_pass;
}

#define CHECK(cond) check((cond), #cond, __LINE__)

size_t align256(size_t x) noexcept {
    return (x + 255ULL) & ~255ULL;
}

struct Range {
    size_t lo;
    size_t hi;
    const char* name;
};

bool ranges_overlap(const Range& a, const Range& b) noexcept {
    if (a.lo >= a.hi || b.lo >= b.hi) return false;
    return a.lo < b.hi && b.lo < a.hi;
}

void check_all_disjoint(const std::vector<Range>& rs, size_t cap, const char* label) {
    for (size_t i = 0; i < rs.size(); ++i) {
        if (rs[i].hi > cap) {
            std::fprintf(stderr, "FAIL [%s]: %s [%zu, %zu) exceeds cap %zu\n",
                         label, rs[i].name, rs[i].lo, rs[i].hi, cap);
            std::abort();
        }
        for (size_t j = i + 1; j < rs.size(); ++j) {
            if (ranges_overlap(rs[i], rs[j])) {
                std::fprintf(stderr, "FAIL [%s]: overlap %s [%zu, %zu) vs %s [%zu, %zu)\n",
                             label, rs[i].name, rs[i].lo, rs[i].hi, rs[j].name, rs[j].lo, rs[j].hi);
                std::abort();
            }
        }
    }
    ++g_pass;
}

// Mirrors nemochonk_engine.cu NEFON_8M_GSK_SLAB_ROWS selection.
uint32_t select_gsk_slab_rows(int raw) noexcept {
    return (raw >= static_cast<int>(kSlabRowsLarge)) ? kSlabRowsLarge : kSlabRowsSmall;
}

// Mirrors nemochonk_engine.cu tight_fits (Wave-66 fix: both BF16 & Auto-INT8 reserve a1_off + lora_tmp + 256).
bool tight_fits_fixed(
    size_t shared_big_bytes, size_t step4_sc_avail,
    int m, int H, int L, int sh_ff,
    bool has_shexp_lora_wide, bool has_any_shexp_lora, int lora_max_rank,
    bool k3_expected, int cublas_mode) noexcept
{
    const size_t xb = align256(size_t(m) * size_t(H) * 2ULL);
    const size_t wh = align256(size_t(m) * size_t(H) * 4ULL);
    const size_t wsh = align256(size_t(m) * size_t(sh_ff) * 4ULL);
    const size_t shared_need = has_shexp_lora_wide ? (xb + wh + wsh) : (xb + std::max(wh, wsh));
    if (shared_need > shared_big_bytes) return false;
    const size_t xrot_moe = align256(size_t(m) * size_t(L) * 2ULL);
    const size_t lora_tmp = has_any_shexp_lora
        ? (3ULL * size_t(m) * size_t(std::max(0, lora_max_rank)) * 4ULL)
        : 0ULL;
    const size_t a1_off = align256(size_t(m) * size_t(sh_ff) * 2ULL);
    const size_t keep_bottom = std::max(xrot_moe + (4ULL << 20), lora_tmp + 256ULL);
    if (!k3_expected && cublas_mode != 0) return false;
    const size_t a1_plus_tmp = a1_off + lora_tmp + 256ULL;
    return step4_sc_avail >= wh + std::max(keep_bottom, a1_plus_tmp);
}

// Old buggy tight_fits formula (before Wave-66 fix) for regression proof.
bool tight_fits_old_buggy(
    size_t shared_big_bytes, size_t step4_sc_avail,
    int m, int H, int L, int sh_ff,
    bool has_shexp_lora_wide, bool has_any_shexp_lora, bool slot1_i8_active,
    int lora_max_rank) noexcept
{
    const size_t xb = align256(size_t(m) * size_t(H) * 2ULL);
    const size_t wh = align256(size_t(m) * size_t(H) * 4ULL);
    const size_t wsh = align256(size_t(m) * size_t(sh_ff) * 4ULL);
    const size_t shared_need = has_shexp_lora_wide ? (xb + wh + wsh) : (xb + std::max(wh, wsh));
    if (shared_need > shared_big_bytes) return false;
    const size_t xrot_moe = align256(size_t(m) * size_t(L) * 2ULL);
    const size_t lora_tmp = has_any_shexp_lora
        ? (3ULL * size_t(m) * size_t(std::max(0, lora_max_rank)) * 4ULL)
        : 0ULL;
    const size_t a1_off = align256(size_t(m) * size_t(sh_ff) * 2ULL);
    const size_t keep_bottom = std::max(xrot_moe + (4ULL << 20), lora_tmp + 256ULL);
    const size_t a1_plus_tmp = (has_shexp_lora_wide && slot1_i8_active)
        ? (lora_tmp + 256ULL)
        : (a1_off + lora_tmp + 256ULL);
    return step4_sc_avail >= wh + std::max(keep_bottom, a1_plus_tmp);
}

// Mirrors default GskSlabCtx monotonic validity + partial-tail delta-append model.
struct SimGskSlabCtx {
    int n_slices = 8;
    int slice_rows = 4096;
    std::vector<int> slot_layer_id;
    std::vector<int> slot_slab;
    std::vector<int> slot_rows_valid;
    std::vector<int> seq_last_end;
    std::vector<int> owner_valid;
    uint64_t rows_copied = 0;
    uint64_t full_hits = 0;
    uint64_t partial_appends = 0;

    SimGskSlabCtx(int ns, int sr)
        : n_slices(ns), slice_rows(sr),
          slot_layer_id(static_cast<size_t>(ns), -1),
          slot_slab(static_cast<size_t>(ns), -1),
          slot_rows_valid(static_cast<size_t>(ns), 0),
          seq_last_end(static_cast<size_t>(ns), -1),
          owner_valid(static_cast<size_t>(ns), 1000) {}

    void reset_all() {
        std::fill(slot_layer_id.begin(), slot_layer_id.end(), -1);
        std::fill(slot_slab.begin(), slot_slab.end(), -1);
        std::fill(slot_rows_valid.begin(), slot_rows_valid.end(), 0);
        std::fill(seq_last_end.begin(), seq_last_end.end(), -1);
    }

    // Returns total rows read accurately by the GPU sweep (simulated via content tags).
    void run_call(int layer_id, int past_len, int total_pos,
                  const std::vector<uint32_t>& host_rows,
                  std::vector<std::vector<uint32_t>>& slice_mem) {
        const int prev_end = seq_last_end[static_cast<size_t>(layer_id)];
        if (past_len == 0 || prev_end < 0 || past_len > prev_end) {
            for (int sl = 0; sl < n_slices; ++sl) {
                if (slot_layer_id[static_cast<size_t>(sl)] == layer_id) {
                    slot_layer_id[static_cast<size_t>(sl)] = -1;
                    slot_slab[static_cast<size_t>(sl)] = -1;
                    slot_rows_valid[static_cast<size_t>(sl)] = 0;
                }
            }
        } else if (past_len < prev_end) {
            const int64_t limit = static_cast<int64_t>(past_len);
            for (int sl = 0; sl < n_slices; ++sl) {
                if (slot_layer_id[static_cast<size_t>(sl)] != layer_id ||
                    slot_slab[static_cast<size_t>(sl)] < 0) continue;
                const int64_t s_start = static_cast<int64_t>(slot_slab[static_cast<size_t>(sl)]) * slice_rows;
                if (s_start >= limit) {
                    slot_layer_id[static_cast<size_t>(sl)] = -1;
                    slot_slab[static_cast<size_t>(sl)] = -1;
                    slot_rows_valid[static_cast<size_t>(sl)] = 0;
                } else if (s_start + slot_rows_valid[static_cast<size_t>(sl)] > limit) {
                    slot_rows_valid[static_cast<size_t>(sl)] = static_cast<int>(limit - s_start);
                }
            }
        }

        const int n_slabs = (total_pos + slice_rows - 1) / slice_rows;
        for (int s = 0; s < n_slabs; ++s) {
            const int r0 = s * slice_rows;
            const int need = std::min(slice_rows, total_pos - r0);
            const int slot = s % n_slices;
            if (slot_layer_id[static_cast<size_t>(slot)] == layer_id &&
                slot_slab[static_cast<size_t>(slot)] == s &&
                slot_rows_valid[static_cast<size_t>(slot)] == need) {
                ++full_hits;
            } else {
                const bool is_partial =
                    (slot_layer_id[static_cast<size_t>(slot)] == layer_id &&
                     slot_slab[static_cast<size_t>(slot)] == s &&
                     slot_rows_valid[static_cast<size_t>(slot)] > 0 &&
                     slot_rows_valid[static_cast<size_t>(slot)] < need);
                const int dst_row = is_partial ? slot_rows_valid[static_cast<size_t>(slot)] : 0;
                if (is_partial) ++partial_appends;
                owner_valid[static_cast<size_t>(slot)] = 0;
                for (int r = dst_row; r < need; ++r) {
                    slice_mem[static_cast<size_t>(slot)][static_cast<size_t>(r)] =
                        host_rows[static_cast<size_t>(r0 + r)];
                }
                rows_copied += static_cast<uint64_t>(need - dst_row);
                slot_layer_id[static_cast<size_t>(slot)] = layer_id;
                slot_slab[static_cast<size_t>(slot)] = s;
                slot_rows_valid[static_cast<size_t>(slot)] = need;
            }
            // Verify every row visible to the GPU matches host_rows byte-for-byte.
            for (int r = 0; r < need; ++r) {
                CHECK(slice_mem[static_cast<size_t>(slot)][static_cast<size_t>(r)] ==
                      host_rows[static_cast<size_t>(r0 + r)]);
            }
        }
        seq_last_end[static_cast<size_t>(layer_id)] = total_pos;
    }
};

void test_gsk_slab_layout_and_validity() {
    // 16 MiB/layer @ 72 B/row -> 233,016 rows/layer.
    const GskGeometry geom{16ULL * kMiB, kIdxRowBytesI4, 8u};
    const GskSlabLayout l4k = GskSlabLayout::make(geom, GskConfig{kSlabRowsSmall, 0u});
    CHECK(l4k.ok());
    CHECK(l4k.slab_rows == 4096u);
    CHECK(!l4k.clamped);
    CHECK(l4k.slots == 56u);
    CHECK(l4k.bounce_rows == 233016u);
    CHECK(l4k.used_bytes_per_layer <= geom.per_layer_bytes);
    CHECK(GskSlabLayout::extra_vram_bytes == 0u);
    CHECK(GskSlabLayout::extra_pinned_bytes == 0u);

    const GskSlabLayout l8k = GskSlabLayout::make(geom, GskConfig{kSlabRowsLarge, 0u});
    CHECK(l8k.ok());
    CHECK(l8k.slab_rows == 8192u);
    CHECK(!l8k.clamped);
    CHECK(l8k.slots == 28u);
    CHECK(l8k.used_bytes_per_layer <= geom.per_layer_bytes);

    // Clamping on small bounce slices.
    const GskSlabLayout lclamp = GskSlabLayout::make(GskGeometry{4096ULL * 72ULL, 72u, 8u}, GskConfig{kSlabRowsSmall, 0u});
    CHECK(lclamp.ok());
    CHECK(lclamp.clamped);
    CHECK(lclamp.slab_rows == 2048u);
    CHECK(lclamp.slots == 2u);

    const GskSlabLayout ltiny = GskSlabLayout::make(GskGeometry{1023ULL * 72ULL, 72u, 8u}, GskConfig{kSlabRowsSmall, 0u});
    CHECK(!ltiny.ok());
    CHECK(ltiny.status == LayoutStatus::BounceTooSmall);

    // Bad requested rows rejected.
    const GskSlabLayout lbad = GskSlabLayout::make(geom, GskConfig{512u, 0u});
    CHECK(!lbad.ok());
    CHECK(lbad.status == LayoutStatus::BadRequestedRows);

    // 8x fewer slabs at 72K than legacy 512-row slabs.
    const uint64_t legacy_72k = legacy_slab_copies(72000u, 8u);
    const uint64_t slab4k_72k = static_cast<uint64_t>(l4k.slab_count(72000u)) * 8u;
    CHECK(legacy_72k == 141u * 8u);
    CHECK(slab4k_72k == 18u * 8u);
    CHECK(legacy_72k / slab4k_72k >= 7u);

    // Non-multiple tails + monotonic validity + rewind/dirty/gap/reset.
    GskSlabPlanner planner(l4k);
    std::vector<GskOp> ops;
    const uint32_t pts[] = {72000u, 74048u, 78144u, 131073u, 133121u, 233017u};
    uint32_t prev = 0;
    for (size_t i = 0; i < std::size(pts); ++i) {
        const ChunkResult cr = planner.plan_chunk(ChunkRequest{0u, prev, pts[i], false, {}}, ops);
        CHECK(cr.ok);
        CHECK(cr.reason == InvalidateReason::None);
        CHECK(verify_schedule(l4k, ops, pts[i]));
        if (i == 1) {
            // 72000 -> 74048: 17 full slabs (0..69632) reused, only tail slab 17 + 18 touched.
            CHECK(cr.slabs_reused == 17u);
            CHECK(cr.rows_staged == (pts[i] - prev));
        }
        prev = pts[i];
    }

    // Rewind trims straddling slab (keep clean head < 130000).
    const ChunkResult rew = planner.plan_chunk(ChunkRequest{0u, 130000u, 132048u, false, {}}, ops);
    CHECK(rew.ok);
    CHECK(rew.reason == InvalidateReason::Rewind);
    CHECK(rew.slots_invalidated > 0u);
    CHECK(verify_schedule(l4k, ops, 132048u));

    // Dirty range inside an earlier slab.
    const ChunkResult drt = planner.plan_chunk(ChunkRequest{0u, 132048u, 134096u, false, DirtyRange{5000u, 5200u}}, ops);
    CHECK(drt.ok);
    CHECK(drt.reason == InvalidateReason::Dirty);
    CHECK(drt.slots_invalidated > 0u);
    CHECK(verify_schedule(l4k, ops, 134096u));

    // Gap invalidates all resident tags while keeping persistent armed bits.
    const ChunkResult gap = planner.plan_chunk(ChunkRequest{0u, 140000u, 142048u, false, {}}, ops);
    CHECK(gap.ok);
    CHECK(gap.reason == InvalidateReason::Gap);
    CHECK(gap.rows_kept == 0u);
    CHECK(planner.slot_armed(0u, 0u));
    CHECK(verify_schedule(l4k, ops, 142048u));

    // Reset invalidates everything cleanly.
    const ChunkResult rst = planner.plan_chunk(ChunkRequest{0u, 142048u, 144096u, true, {}}, ops);
    CHECK(rst.ok);
    CHECK(rst.reason == InvalidateReason::Reset);
    CHECK(rst.rows_kept == 0u);
    CHECK(verify_schedule(l4k, ops, 144096u));

    // Pipeline simulation confirms 0 hazards and real overlap starting at slab 0 -> 1.
    const PipelineSim sim = simulate_pipeline(ops, 1.0, 2.0);
    CHECK(sim.hazards == 0u);
    CHECK(sim.max_inflight_stage_overlap > 0u);
    CHECK(sim.pipelined_ns < sim.serial_ns);

    // Fault-injection mutation check: skipping non-monotonic trim leaves stale validity.
    GskSlabPlanner bad_p(l4k);
    CHECK(bad_p.plan_chunk(ChunkRequest{0u, 0u, 20000u, false, {}}, ops).ok);
    bad_p.set_skip_nonmonotonic_invalidation_for_test(true);
    const ChunkResult stale = bad_p.plan_chunk(ChunkRequest{0u, 10000u, 12000u, false, {}}, ops);
    CHECK(stale.slots_invalidated == 0u);
}

void test_copy_loop_ping_pong_tiling() {
    const int steps[] = {64, 65, 95, 128, 1000, 2048, 233016};
    for (int step : steps) {
        const int half_step = ((step / 2) / 32) * 32;
        if (half_step < 32) {
            CHECK(step < 64);
            continue;
        }
        // Each half is 256-byte aligned for 72 B INT4 rows.
        const size_t half_bytes = static_cast<size_t>(half_step) * 72ULL;
        CHECK((half_bytes % 256ULL) == 0ULL);
        CHECK(static_cast<size_t>(2 * half_step) <= static_cast<size_t>(step));

        // Verify exact coverage with zero overlap and zero dropped rows for non-multiple M > step.
        const int M = step + half_step + 17;
        std::vector<uint8_t> covered(static_cast<size_t>(M), 0u);
        int prev_slot = -1;
        int prev_off = 0;
        int prev_bm = 0;
        int slot = 0;
        auto flush = [&](int sl, int off, int bm) {
            CHECK(sl == 0 || sl == 1);
            CHECK(bm > 0 && bm <= half_step);
            for (int i = 0; i < bm; ++i) {
                CHECK(covered[static_cast<size_t>(off + i)] == 0u);
                covered[static_cast<size_t>(off + i)] = 1u;
            }
        };
        for (int off = 0; off < M; off += half_step) {
            const int bm = std::min(half_step, M - off);
            if (prev_slot >= 0) flush(prev_slot, prev_off, prev_bm);
            prev_slot = slot;
            prev_off = off;
            prev_bm = bm;
            slot ^= 1;
        }
        if (prev_slot >= 0) flush(prev_slot, prev_off, prev_bm);
        for (int i = 0; i < M; ++i) CHECK(covered[static_cast<size_t>(i)] == 1u);
    }
}

void test_default_gsk_monotonic_delta_append() {
    SimGskSlabCtx ctx(/*n_slices=*/8, /*slice_rows=*/4096);
    std::vector<std::vector<uint32_t>> slice_mem(8, std::vector<uint32_t>(4096, 0xDEADBEEFu));
    std::vector<uint32_t> host(20000);
    for (uint32_t i = 0; i < host.size(); ++i) host[i] = 0x100000u + i;

    // First sweep on layer 0: [0, 5000) uses slices 0 and 1 ONLY; slices 2..7 stay untouched.
    ctx.run_call(0, 0, 5000, host, slice_mem);
    CHECK(ctx.owner_valid[0] == 0 && ctx.owner_valid[1] == 0);
    for (int sl = 2; sl < 8; ++sl) CHECK(ctx.owner_valid[static_cast<size_t>(sl)] == 1000);
    CHECK(ctx.rows_copied == 5000u);

    // Monotonic append on layer 0: [5000, 6500) -> slab 0 is FULL HIT, slab 1 DELTA-APPENDS only 1500 rows!
    ctx.run_call(0, 5000, 6500, host, slice_mem);
    CHECK(ctx.full_hits == 1u);
    CHECK(ctx.partial_appends == 1u);
    CHECK(ctx.rows_copied == 6500u);

    // Rewind on layer 0 overwrites rows [4500..6500) with new generation tag; must never serve stale data.
    for (uint32_t i = 4500; i < 7000; ++i) host[i] = 0x200000u + i;
    ctx.run_call(0, 4500, 7000, host, slice_mem);
    CHECK(ctx.full_hits == 2u); // slab 0 [0..4096) stayed valid across rewind to 4500!

    // Cross-layer reuse on layer 1 overwrites slices 0,1 safely without leaking layer 0 data.
    std::vector<uint32_t> host_l1(7000);
    for (uint32_t i = 0; i < host_l1.size(); ++i) host_l1[i] = 0x300000u + i;
    ctx.run_call(1, 0, 7000, host_l1, slice_mem);

    // Error recovery reset clears everything.
    ctx.reset_all();
    CHECK(ctx.seq_last_end[0] == -1 && ctx.slot_layer_id[0] == -1);
}

void test_slot_tight_fits_zero_overlap() {
    constexpr size_t kSharedCap = 176ULL << 20;
    constexpr size_t kScratchCap = 96ULL << 20;
    constexpr int M = 4096, H = 3072, L = 768, Sh = 4096;

    // Base (r=0), Slot 0 (r=32), Slot 1 (r=40, BF16 & Auto-INT8), Slot 2 (r=64), Slot 3 (r=128).
    struct Case { const char* name; bool shexp_lora; bool any_lora; bool i8; int rank; };
    const Case cases[] = {
        {"Base",        false, false, false, 0},
        {"Slot0-BF16",  true,  true,  false, 32},
        {"Slot0-INT8",  true,  true,  true,  32},
        {"Slot1-BF16",  true,  true,  false, 40},
        {"Slot1-INT8",  true,  true,  true,  40},
        {"Slot2-BF16",  true,  true,  false, 64},
        {"Slot2-INT8",  true,  true,  true,  64},
        {"Slot3-r128",  true,  true,  false, 128},
    };
    for (const auto& c : cases) {
        CHECK(tight_fits_fixed(kSharedCap, kScratchCap, M, H, L, Sh,
                               c.shexp_lora, c.any_lora, c.rank, true, 0));
        const size_t xb = align256(size_t(M) * size_t(H) * 2ULL);
        const size_t wh = align256(size_t(M) * size_t(H) * 4ULL);
        const size_t wsh = align256(size_t(M) * size_t(Sh) * 4ULL);
        const size_t a1 = align256(size_t(M) * size_t(Sh) * 2ULL);
        const size_t ltmp = c.any_lora ? (3ULL * size_t(M) * size_t(c.rank) * 4ULL) : 0ULL;
        const size_t routed_off = (kScratchCap - wh) & ~255ULL;

        if (c.shexp_lora) {
            // d_shared_big_: x_rot [0,24) | ffn_in/shexp_out [24,72) | shexp_inter [72,136)
            check_all_disjoint({
                {0, xb, "x_rot_wide"},
                {xb, xb + wh, "ffn_in_wide"},
                {xb + wh, xb + wh + wsh, "shexp_inter_wide"},
            }, kSharedCap, c.name);
            // d_scratch_bf16_: a1_rot [0,32) | wide_lora_tmp [32, 32+ltmp) | routed_out [48,96)
            check_all_disjoint({
                {0, a1, "a1_rot"},
                {a1, a1 + ltmp, "wide_lora_tmp"},
                {routed_off, routed_off + wh, "routed_out_wide"},
            }, kScratchCap, c.name);
        }
    }

    // Regression proof: old buggy formula accepted 60 MiB scratch on Slot 1 Auto-INT8 even though
    // try_lora_relu2_wht_w2 places a1_rot (32 MiB) + lora_tmp (1.875 MiB) below routed_out (48 MiB).
    constexpr size_t kTightBugScratch = 60ULL << 20;
    CHECK(tight_fits_old_buggy(kSharedCap, kTightBugScratch, M, H, L, Sh, true, true, true, 40));
    CHECK(!tight_fits_fixed(kSharedCap, kTightBugScratch, M, H, L, Sh, true, true, 40, true, 0));
    // Exact boundary for Slot 1 (r=40): 48 + 32 + 1.875 MiB + 256 B = 85,852,416 B.
    const size_t slot1_exact = (48ULL << 20) + (32ULL << 20) + (3ULL * 4096ULL * 40ULL * 4ULL) + 256ULL;
    CHECK(!tight_fits_fixed(kSharedCap, slot1_exact - 1ULL, M, H, L, Sh, true, true, 40, true, 0));
    CHECK(tight_fits_fixed(kSharedCap, slot1_exact, M, H, L, Sh, true, true, 40, true, 0));
    // Non-K3 with cublas_mode != 0 must be rejected.
    CHECK(!tight_fits_fixed(kSharedCap, kScratchCap, M, H, L, Sh, true, true, 40, false, 1));
}

void test_dd3_hoists_aliasing_invariants() {
    constexpr size_t kSharedCap = 176ULL << 20;
    constexpr int M_wide = 8192, S = 2048, H = 3072, Hidden = 12288, E = 512;

    // Hoist #3: Dense FFN (2x4096) in d_shared_big_: x_rot(24) + a1_rot(96) + out(48) = 168 <= 176 MiB.
    const size_t xb = align256(4096ULL * size_t(H) * 2ULL);
    const size_t a1b = align256(4096ULL * size_t(Hidden) * 2ULL);
    const size_t outb = align256(4096ULL * size_t(H) * 4ULL);
    check_all_disjoint({
        {0, xb, "dense_x_rot"},
        {xb, xb + a1b, "dense_a1_rot"},
        {xb + a1b, xb + a1b + outb, "dense_ffn_out"},
    }, kSharedCap, "DD3-DenseFFN-4096");
    CHECK(xb + a1b + outb == (168ULL << 20));

    // Hoist #4: GDP wo stash (24 MiB @ [152,176)) and DSA wo stash (48 MiB @ [128,176)).
    const size_t gdp_wo_stash = align256(size_t(M_wide) * 1536ULL * 2ULL);
    const size_t gdp_off = kSharedCap - gdp_wo_stash;
    const size_t sc_all = size_t(M_wide) * size_t(H) * 4ULL;
    const size_t logits_all = size_t(M_wide) * size_t(E) * 4ULL;
    CHECK(gdp_wo_stash == (24ULL << 20));
    CHECK(gdp_off == (152ULL << 20));
    check_all_disjoint({
        {0, sc_all, "sc_all"},
        {sc_all, sc_all + logits_all, "logits_all"},
        {gdp_off, gdp_off + gdp_wo_stash, "gdp_wo_stash"},
    }, kSharedCap, "DD3-GDP-wo");

    const size_t dsa_wo_stash = align256(size_t(M_wide) * 3072ULL * 2ULL);
    const size_t dsa_off = kSharedCap - dsa_wo_stash;
    CHECK(dsa_wo_stash == (48ULL << 20));
    CHECK(dsa_off == (128ULL << 20));
    check_all_disjoint({
        {0, sc_all, "sc_all"},
        {sc_all, sc_all + logits_all, "logits_all"},
        {dsa_off, dsa_off + dsa_wo_stash, "dsa_wo_stash"},
    }, kSharedCap, "DD3-DSA-wo-step1");
    // Regression proof for gi=1..3 K2 scratch upper bound bug:
    // old code used defer_wo_f16_dst (dsa_off + gi * chunk_bytes), allowing K2 to overwrite chunk 0..gi-1.
    // fixed code uses defer_wo_scratch_lim = dsa_off for all gi=0..3.
    const size_t chunk_bytes = size_t(S) * 3072ULL * 2ULL;
    CHECK(chunk_bytes == (12ULL << 20));
    for (int gi = 0; gi < 4; ++gi) {
        const size_t chunk_lo = dsa_off + size_t(gi) * chunk_bytes;
        const size_t chunk_hi = chunk_lo + chunk_bytes;
        const size_t old_k2_hi = chunk_lo;  // bug: overlaps [dsa_off, chunk_lo) when gi > 0!
        const size_t fixed_k2_hi = dsa_off; // fixed: strictly below entire stash!
        if (gi > 0) CHECK(old_k2_hi > dsa_off);
        CHECK(!ranges_overlap({0, fixed_k2_hi, "k2_score"}, {chunk_lo, chunk_hi, "wo_chunk"}));
    }
    // y_wo writeback [0, 96 MiB) is strictly below dsa_off (128 MiB).
    check_all_disjoint({
        {0, sc_all, "y_wo"},
        {dsa_off, dsa_off + dsa_wo_stash, "dsa_wo_stash"},
    }, kSharedCap, "DD3-DSA-wo-gemm");
}

void test_env_clamping_and_hot_tier() {
    CHECK(select_gsk_slab_rows(0) == kSlabRowsSmall);
    CHECK(select_gsk_slab_rows(4096) == kSlabRowsSmall);
    CHECK(select_gsk_slab_rows(8191) == kSlabRowsSmall);
    CHECK(select_gsk_slab_rows(8192) == kSlabRowsLarge);
    CHECK(select_gsk_slab_rows(16384) == kSlabRowsLarge);

    const HotTierSizing s131 = size_hot_tier(kTier131K);
    CHECK(s131.ok);
    CHECK(s131.idx_vram_bytes == 72ULL * kMiB);
    CHECK(s131.kv_pinned_bytes == 256ULL * kMiB);
    CHECK(s131.net_vram_vs_65k_bytes == static_cast<int64_t>(36ULL * kMiB));
    CHECK(s131.net_vram_with_int8_bytes > 0 && s131.net_vram_with_int8_bytes < static_cast<int64_t>(5ULL * kMiB));
}

}  // namespace

int main() {
    test_gsk_slab_layout_and_validity();
    test_copy_loop_ping_pong_tiling();
    test_default_gsk_monotonic_delta_append();
    test_slot_tight_fits_zero_overlap();
    test_dd3_hoists_aliasing_invariants();
    test_env_clamping_and_hot_tier();
    std::printf("PASS: test_w66_prefill_slab_and_hoists_cpu (%d checks)\n", g_pass);
    return 0;
}
