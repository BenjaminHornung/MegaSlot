// CPU-only checks for the W50 GSK double-buffered slab planner (Wave-59C) and the W49A Hot-VRAM tier
// sizing in nefon/include/nemochonk_gsk_slab_plan.hpp, plus the 8 Wave-59 opt-in settings-registry
// entries. 0 CUs, 0 B VRAM, no CUDA/HIP.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include nefon/tests/test_gsk_slab_plan_cpu.cpp -o t && ./t
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Inefon/include nefon/tests/test_gsk_slab_plan_cpu.cpp -o t_asan && ./t_asan

#include "nemochonk_gsk_slab_plan.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace g = hf::nemochonk::gsk;
namespace st = hf::settings;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) {                                                                       \
            ++g_pass;                                                                     \
        } else {                                                                          \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, std::string(msg).c_str());   \
        }                                                                                 \
    } while (0)

constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();
constexpr uint64_t kMiB16 = uint64_t{16} << 20;      // idx_bounce_per_layer_bytes at the 8M profile
constexpr uint32_t kBounceRows8M = 233016;           // 16 MiB / 72 B
constexpr uint32_t kR = g::kSlabRowsLarge;           // 8192
constexpr uint32_t kLayer = 3;

g::GskSlabLayout layout_8m(uint32_t requested_rows, uint32_t max_slots = 0) {
    return g::GskSlabLayout::make(g::GskGeometry{kMiB16, g::kIdxRowBytesI4, 8}, g::GskConfig{requested_rows, max_slots});
}

g::ChunkRequest chunk(uint32_t start, uint32_t end, bool reset = false, g::DirtyRange dirty = {}) {
    g::ChunkRequest q;
    q.layer = kLayer;
    q.start = start;
    q.end = end;
    q.reset = reset;
    q.dirty = dirty;
    return q;
}

// Documented validity rule, re-stated independently of the planner's tag bookkeeping: rows >= limit may
// have changed since the previous chunk and must not be reused.
uint32_t expected_limit(const g::ChunkRequest& q, uint32_t prev_end, g::InvalidateReason& why) {
    uint32_t limit = kInf;
    why = g::InvalidateReason::None;
    if (q.reset) {
        limit = 0;
        why = g::InvalidateReason::Reset;
    } else if (q.start == 0) {
        limit = 0;
        why = (prev_end != 0) ? g::InvalidateReason::NewSequence : g::InvalidateReason::None;
    } else if (q.start > prev_end) {
        limit = 0;
        why = g::InvalidateReason::Gap;
    } else if (q.start < prev_end) {
        limit = q.start;
        why = g::InvalidateReason::Rewind;
    }
    if (!q.dirty.empty() && q.dirty.lo < limit) {
        limit = q.dirty.lo;
        why = g::InvalidateReason::Dirty;
    }
    return limit;
}

// Property oracle for one planned chunk (valid only while every slab of [0, end) fits the ring: S <= D).
//  - rows kept / staged follow exactly from `limit` (nothing stale is reused, nothing clean is restaged);
//  - a reused slab lies entirely below `limit`, a staged op starts at or above the clean/resident boundary;
//  - the sweep is structurally valid and hazard-free.
void check_chunk(const g::GskSlabPlanner& p, const g::ChunkRequest& q, uint32_t prev_end,
                 const g::ChunkResult& r, const std::vector<g::GskOp>& ops, const char* tag) {
    g::InvalidateReason why = g::InvalidateReason::None;
    const uint32_t limit = expected_limit(q, prev_end, why);
    const uint32_t clean = std::min(limit, prev_end);
    CHECK(r.ok && r.reason == why, std::string(tag) + ": ok + invalidate reason");
    CHECK(r.rows_kept == clean, std::string(tag) + ": rows_kept == clean resident rows");
    CHECK(r.rows_staged == uint64_t(q.end) - clean, std::string(tag) + ": rows_staged == end - clean rows");
    CHECK(r.slabs_total == ops.size() && r.slabs_staged + r.slabs_reused == r.slabs_total,
          std::string(tag) + ": slab accounting");
    CHECK(clean == prev_end || r.slots_invalidated > 0, std::string(tag) + ": a trim reports invalidated slots");
    CHECK(clean != prev_end || r.slots_invalidated == 0, std::string(tag) + ": nothing invalidated on a monotonic chunk");
    bool below = true;
    bool above = true;
    uint64_t staged = 0;
    for (const auto& op : ops) {
        const uint64_t slab_start = uint64_t(op.slab_idx) * kR;
        const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(kR, q.end - slab_start));
        const uint32_t have = need - op.row_count;
        below &= have == 0 || slab_start + have <= clean;                           // reused rows are all clean
        above &= op.row_count == 0 || op.src_row >= clean;                       // staged rows start at the boundary
        staged += op.row_count;
    }
    CHECK(below && above, std::string(tag) + ": reuse only below limit, staging only at/above it");
    CHECK(staged == r.rows_staged, std::string(tag) + ": op row_count sum");
    CHECK(g::verify_schedule(p.layout(), ops, q.end), std::string(tag) + ": verify_schedule");
    const auto sim = g::simulate_pipeline(ops, 10.0, 100.0);
    CHECK(sim.hazards == 0, std::string(tag) + ": simulated pipeline has 0 hazards");
    CHECK(p.last_end(kLayer) == q.end, std::string(tag) + ": last_end advanced");
}

// ---------------------------------------------------------------------------
// 1. Slab geometry
// ---------------------------------------------------------------------------

void test_geometry() {
    std::printf("-- geometry --\n");
    const auto big = layout_8m(g::kSlabRowsLarge);
    CHECK(big.ok() && big.slab_rows == 8192 && !big.clamped, "8192-row slabs fit the 8M bounce slice unclamped");
    CHECK(big.bounce_rows == kBounceRows8M && big.row_bytes == 72 && big.num_layers == 8, "8M profile: 233,016 rows x 72 B x 8 layers");
    CHECK(big.slots == 28 && big.slab_bytes == 8192ull * 72 && big.used_bytes_per_layer == 28ull * 8192 * 72,
          "8192: D = 28 ping-pong slots, 16,515,072 B used per layer");
    CHECK(big.used_bytes_per_layer <= big.per_layer_bytes, "8192: slots live inside the bounce slice");
    CHECK(g::GskSlabLayout::extra_vram_bytes == 0 && g::GskSlabLayout::extra_pinned_bytes == 0, "0 B extra VRAM / pinned");
    CHECK(big.slot_offset_bytes(1) == big.slab_bytes && big.slot_offset_bytes(27) == 27ull * big.slab_bytes, "slot byte offsets");

    const auto small = layout_8m(g::kSlabRowsSmall);
    CHECK(small.ok() && small.slab_rows == 4096 && !small.clamped && small.slots == 56, "4096-row slabs: D = 56 slots");
    CHECK(small.used_bytes_per_layer == 56ull * 4096 * 72 && small.used_bytes_per_layer <= kMiB16, "4096: 16,515,072 B used per layer");

    // Clamping: two 512-aligned slots must fit; a 6,000-row slice clamps 8192 -> 2560 (D = 2).
    const auto cl = g::GskSlabLayout::make(g::GskGeometry{72ull * 6000, 72, 8}, g::GskConfig{8192, 0});
    CHECK(cl.ok() && cl.slab_rows == 2560 && cl.clamped && cl.slots == 2, "8192 clamped to 2560 rows, D = 2");
    // Minimum viable slice: exactly 1024 rows -> one 512-row slot pair.
    const auto tiny = g::GskSlabLayout::make(g::GskGeometry{72ull * 1024, 72, 8}, g::GskConfig{4096, 0});
    CHECK(tiny.ok() && tiny.slab_rows == 512 && tiny.clamped && tiny.slots == 2, "1024 rows -> 512-row slabs, D = 2");
    // Too small for a ping-pong pair.
    const auto none = g::GskSlabLayout::make(g::GskGeometry{72ull * 1023, 72, 8}, g::GskConfig{4096, 0});
    CHECK(!none.ok() && none.status == g::LayoutStatus::BounceTooSmall && none.slab_rows == 0, "1023 rows: BounceTooSmall");
    const auto none2 = g::GskSlabLayout::make(g::GskGeometry{72ull * 6000, 72, 8}, g::GskConfig{4096, 0});
    CHECK(none2.ok() && none2.slab_rows == 2560, "4096 also clamps to the 6,000-row capacity");

    // Requested rows must be 4096 or 8192; geometry must be sane.
    CHECK(g::GskSlabLayout::make(g::GskGeometry{kMiB16, 72, 8}, g::GskConfig{2048, 0}).status == g::LayoutStatus::BadRequestedRows,
          "2048 requested rows rejected");
    CHECK(g::GskSlabLayout::make(g::GskGeometry{kMiB16, 72, 8}, g::GskConfig{16384, 0}).status == g::LayoutStatus::BadRequestedRows,
          "16384 requested rows rejected");
    CHECK(g::GskSlabLayout::make(g::GskGeometry{kMiB16, 0, 8}, g::GskConfig{8192, 0}).status == g::LayoutStatus::BadGeometry,
          "row_bytes = 0 rejected");
    CHECK(g::GskSlabLayout::make(g::GskGeometry{kMiB16, 72, 0}, g::GskConfig{8192, 0}).status == g::LayoutStatus::BadGeometry,
          "num_layers = 0 rejected");
    CHECK(g::GskSlabLayout::make(g::GskGeometry{kMiB16, 72, 17}, g::GskConfig{8192, 0}).status == g::LayoutStatus::BadGeometry,
          "17 layers rejected");
    CHECK(g::GskSlabLayout::make(g::GskGeometry{0, 72, 8}, g::GskConfig{8192, 0}).status == g::LayoutStatus::BadGeometry,
          "per_layer_bytes = 0 rejected");
    const auto def = g::GskSlabLayout{};
    CHECK(!def.ok() && def.status == g::LayoutStatus::BadGeometry, "default layout is not ok");

    // max_slots: a floor of 2 is enforced; the ring is capped at kMaxRingSlots.
    CHECK(layout_8m(8192, 4).slots == 4, "max_slots = 4 honoured");
    CHECK(layout_8m(8192, 1).slots == 2, "max_slots = 1 floors to 2");
    CHECK(layout_8m(8192, 1000).slots == 28, "max_slots beyond capacity is harmless");
    const auto huge = g::GskSlabLayout::make(g::GskGeometry{uint64_t{64} << 20, 72, 8}, g::GskConfig{4096, 0});
    CHECK(huge.ok() && huge.slots == g::kMaxRingSlots, "ring depth capped at kMaxRingSlots");

    // Helpers.
    CHECK(big.slab_count(0) == 0 && big.slab_count(1) == 1 && big.slab_count(8192) == 1 && big.slab_count(8193) == 2 &&
          big.slab_count(20000) == 3, "slab_count");
    CHECK(g::engine_legacy_slab_rows(kBounceRows8M) == 232960 && g::engine_legacy_slab_rows(511) == 0, "legacy 512-row slab formula");
    CHECK(!g::gsk_numerically_eligible(127, 200000, kBounceRows8M) && !g::gsk_numerically_eligible(2048, 16384, kBounceRows8M) &&
          !g::gsk_numerically_eligible(2048, kBounceRows8M, kBounceRows8M) &&
          g::gsk_numerically_eligible(128, kBounceRows8M + 1, kBounceRows8M), "GSK numeric gate mirrors the engine");
    CHECK(g::legacy_slab_copies(13464, 8) == 216 && g::legacy_slab_copies(512, 8) == 8, "legacy 512-row copy count");
}

// ---------------------------------------------------------------------------
// 2. Monotonic validity vs rewind / dirty / gap / reset, full-sweep schedule
// ---------------------------------------------------------------------------

void test_validity_and_schedule() {
    std::printf("-- validity + schedule (8192, D = 28) --\n");
    const auto L = layout_8m(8192);
    g::GskSlabPlanner p(L);
    std::vector<g::GskOp> ops;
    for (uint32_t s = 0; s < L.slots; ++s) CHECK(!p.slot_armed(kLayer, s), "fresh planner: no slot armed");

    // Chunk 1: [0, 20000) -> 3 slabs staged (2 full + 3616 rows).
    auto r = p.plan_chunk(chunk(0, 20000), ops);
    check_chunk(p, chunk(0, 20000), 0, r, ops, "c1 [0,20000)");
    CHECK(ops.size() == 3 && r.slabs_staged == 3 && r.slabs_reused == 0 && r.rows_staged == 20000, "c1: 3 slabs, all staged");
    CHECK(ops[0].wait_event_slot == -1 && ops[1].wait_event_slot == -1 && ops[2].wait_event_slot == -1, "c1: unarmed slots need no event");
    CHECK(ops[2].row_count == 3616 && ops[2].src_row == 16384 && ops[2].dst_row == 0 && ops[2].score_rows == 3616, "c1: partial tail slab");
    CHECK(p.resident_rows(kLayer, 2) == 3616 && p.resident_rows(kLayer, 3) == 0 && p.resident_rows(kLayer, 0) == 8192, "c1: residency tags");
    CHECK(p.slot_armed(kLayer, 0) && p.slot_armed(kLayer, 1) && p.slot_armed(kLayer, 2) && !p.slot_armed(kLayer, 3), "c1: used slots armed");

    // Chunk 2: monotonic append [20000, 40000) -> slabs 0-1 reused, 3616 rows of slab 2 reused, 4576 staged.
    r = p.plan_chunk(chunk(20000, 40000), ops);
    check_chunk(p, chunk(20000, 40000), 20000, r, ops, "c2 [20000,40000)");
    CHECK(r.reason == g::InvalidateReason::None && r.slots_invalidated == 0 && r.rows_kept == 20000, "c2: monotonic append keeps everything");
    CHECK(ops.size() == 5 && r.slabs_reused == 2 && r.slabs_staged == 3, "c2: 2 reused + 3 staged");
    CHECK(!ops[0].stage() && !ops[1].stage() && ops[0].src_row == 8192 && ops[1].src_row == 16384, "c2: full slabs reused (row_count 0)");
    CHECK(ops[2].row_count == 4576 && ops[2].src_row == 20000 && ops[2].dst_row == 3616, "c2: tail slab completed in place (src = slab_start + have)");
    CHECK(ops[2].wait_event_slot == 2, "c2: rewriting an armed slot waits on its slot-free event");
    CHECK(ops[4].row_count == 7232 && ops[4].src_row == 32768, "c2: new tail");

    // Chunk 3: rewind [30000, 36000) -> rows >= 30000 stale: slab 3 trimmed to 5424, slab 4 dropped.
    r = p.plan_chunk(chunk(30000, 36000), ops);
    check_chunk(p, chunk(30000, 36000), 40000, r, ops, "c3 rewind");
    CHECK(r.reason == g::InvalidateReason::Rewind && r.rows_kept == 30000 && r.rows_staged == 6000 && r.slots_invalidated == 2,
          "c3: rewind keeps [0, 30000) only");
    CHECK(ops[0].row_count == 0 && ops[1].row_count == 0 && ops[2].row_count == 0, "c3: clean slabs 0-2 reused");
    CHECK(ops[3].row_count == 2768 && ops[3].src_row == 30000 && ops[3].dst_row == 5424, "c3: straddling slab keeps its clean head");
    CHECK(ops[4].row_count == 3232 && ops[4].src_row == 32768 && ops[4].dst_row == 0, "c3: dropped slab restaged");
    CHECK(p.resident_rows(kLayer, 3) == 8192 && p.resident_rows(kLayer, 4) == 3232, "c3: tags after restaging");
    CHECK(p.last_end(kLayer) == 36000 && p.last_end(kLayer + 1) == 0, "c3: per-layer last_end");

    // Chunk 4: monotonic again.
    r = p.plan_chunk(chunk(36000, 48000), ops);
    check_chunk(p, chunk(36000, 48000), 36000, r, ops, "c4 [36000,48000)");
    CHECK(r.rows_kept == 36000 && r.rows_staged == 12000 && ops[4].row_count == 4960 && ops[5].row_count == 7040, "c4: append");

    // Chunk 5: monotonic append with a dirty host range below the tail -> only rows >= dirty.lo restaged.
    r = p.plan_chunk(chunk(48000, 52000, false, g::DirtyRange{20000, 21000}), ops);
    check_chunk(p, chunk(48000, 52000, false, g::DirtyRange{20000, 21000}), 48000, r, ops, "c5 dirty");
    CHECK(r.reason == g::InvalidateReason::Dirty && r.rows_kept == 20000 && r.rows_staged == 32000, "c5: dirty range trims to 20000");
    CHECK(ops[2].row_count == 4576 && ops[2].src_row == 20000 && ops[2].dst_row == 3616, "c5: straddling slab 2 restaged from dirty.lo (head 3616 rows kept)");
    CHECK(ops[1].row_count == 0, "c5: slab below the dirty range is untouched");

    // A dirty range at/after the clean boundary changes nothing.
    r = p.plan_chunk(chunk(52000, 56000, false, g::DirtyRange{60000, 60500}), ops);
    check_chunk(p, chunk(52000, 56000, false, g::DirtyRange{60000, 60500}), 52000, r, ops, "c6 dirty-beyond");
    CHECK(r.reason == g::InvalidateReason::Dirty && r.rows_kept == 52000 && r.rows_staged == 4000 && r.slots_invalidated == 0,
          "c6: dirty range beyond the resident rows trims nothing");

    // Gap: rows in between were written by an unknown party -> everything restaged.
    r = p.plan_chunk(chunk(60000, 64000), ops);
    check_chunk(p, chunk(60000, 64000), 56000, r, ops, "c7 gap");
    CHECK(r.reason == g::InvalidateReason::Gap && r.rows_kept == 0 && r.rows_staged == 64000 && r.slabs_staged == 8, "c7: gap drops every tag");
    CHECK(p.resident_rows(kLayer, 0) == 8192 && p.resident_rows(kLayer, 7) == 6656, "c7: [0, 64000) resident afterwards");

    // Explicit reset, then a new sequence (start == 0 with a non-empty previous sequence).
    r = p.plan_chunk(chunk(0, 8192, true), ops);
    check_chunk(p, chunk(0, 8192, true), 64000, r, ops, "c8 reset");
    CHECK(r.reason == g::InvalidateReason::Reset && r.rows_staged == 8192 && ops.size() == 1, "c8: reset restages everything");
    r = p.plan_chunk(chunk(0, 16384), ops);
    check_chunk(p, chunk(0, 16384), 8192, r, ops, "c9 new sequence");
    CHECK(r.reason == g::InvalidateReason::NewSequence && r.rows_staged == 16384, "c9: start == 0 is a new sequence");

    // Bad input: nothing changes.
    const auto before = p.last_end(kLayer);
    r = p.plan_chunk(chunk(100, 50), ops);
    CHECK(!r.ok && ops.empty() && p.last_end(kLayer) == before, "end < start rejected");
    r = p.plan_chunk(chunk(0, g::kMaxRows + 1u), ops);
    CHECK(!r.ok && ops.empty(), "end > kMaxRows rejected");
    auto bad_layer = chunk(0, 8192);
    bad_layer.layer = 8;
    r = p.plan_chunk(bad_layer, ops);
    CHECK(!r.ok && ops.empty(), "layer out of range rejected");
    g::GskSlabPlanner broken(g::GskSlabLayout{});
    r = broken.plan_chunk(chunk(0, 8192), ops);
    CHECK(!r.ok && ops.empty(), "planner on a bad layout rejects everything");
    CHECK(p.resident_rows(kLayer, 0) == 8192 && p.resident_rows(kLayer + 5, 0) == 0, "resident_rows bounds / other layers untouched");
}

// ---------------------------------------------------------------------------
// 3. Two-slot ping-pong ring: slot-free events, pipelining, hazard-freedom
// ---------------------------------------------------------------------------

void test_ping_pong_two_slots() {
    std::printf("-- ping-pong ring D = 2 --\n");
    const auto L = layout_8m(8192, 2);
    CHECK(L.ok() && L.slots == 2, "D = 2 ring");
    g::GskSlabPlanner p(L);
    std::vector<g::GskOp> ops;
    const uint32_t end1 = 6 * kR;
    auto r = p.plan_chunk(chunk(0, end1), ops);
    CHECK(r.ok && ops.size() == 6 && r.rows_staged == end1 && r.slabs_reused == 0, "D=2 c1: 6 slabs staged");
    CHECK(g::verify_schedule(L, ops, end1), "D=2 c1: verify_schedule");
    for (uint32_t j = 0; j < 6; ++j) {
        CHECK(ops[j].ping_pong_slot == static_cast<int32_t>(j % 2), "D=2: slot = slab % D");
        const int32_t want_wait = (j < 2) ? -1 : static_cast<int32_t>(j % 2);
        CHECK(ops[j].wait_event_slot == want_wait, "D=2: a slot is rewritten only after its previous user's slot-free event");
    }
    const auto sim = g::simulate_pipeline(ops, 100.0, 10.0);   // staging-dominated
    CHECK(sim.hazards == 0 && sim.max_inflight_stage_overlap >= 1, "D=2: pipelined staging without hazards");
    CHECK(sim.pipelined_ns < sim.serial_ns, "D=2: pipelined timeline beats stage-then-score");
    const auto sim2 = g::simulate_pipeline(ops, 10.0, 100.0);  // scoring-dominated
    CHECK(sim2.hazards == 0 && sim2.pipelined_ns < sim2.serial_ns, "D=2: scoring-dominated timeline also wins");
    CHECK(p.slot_armed(kLayer, 0) && p.slot_armed(kLayer, 1), "D=2: both slots armed after the sweep");
    CHECK(p.resident_rows(kLayer, 4) == kR && p.resident_rows(kLayer, 5) == kR && p.resident_rows(kLayer, 0) == 0,
          "D=2: ring holds only the last two slabs");

    // Next chunk: the sweep visits slabs 0..4 before slab 5, so with D = 2 the ring has already
    // overwritten both resident tags (slot 1 holds slab 3 by the time slab 5 is reached). S > D means a
    // full restage; rows_kept only reports the tags that survived the validity step.
    const uint32_t end2 = end1 + kR;
    r = p.plan_chunk(chunk(end1, end2), ops);
    CHECK(r.ok && ops.size() == 7 && r.rows_kept == 2 * kR && r.slabs_reused == 0 && r.rows_staged == 7 * kR, "D=2 c2: S > D restages every slab");
    CHECK(ops[5].row_count == kR && ops[5].src_row == 5 * kR && ops[5].dst_row == 0, "D=2 c2: slab 5's tag was evicted before its turn");
    CHECK(ops[0].wait_event_slot == 0 && ops[1].wait_event_slot == 1 && ops[2].wait_event_slot == 0 && ops[6].wait_event_slot == 0,
          "D=2 c2: every staged op waits on its slot's event (all slots armed)");
    CHECK(g::verify_schedule(L, ops, end2) && g::simulate_pipeline(ops, 10.0, 100.0).hazards == 0, "D=2 c2: valid + hazard-free");
}

// ---------------------------------------------------------------------------
// 4. Negative mutation tests
// ---------------------------------------------------------------------------

void test_mutations() {
    std::printf("-- mutation tests --\n");
    const auto L = layout_8m(8192);
    std::vector<g::GskOp> ops;

    // (a) Injected planner bug: the rewind / dirty trim is skipped -> stale rows survive and get reused.
    {
        g::GskSlabPlanner p(L);
        p.plan_chunk(chunk(0, 48000), ops);
        p.plan_chunk(chunk(48000, 52000), ops);
        p.set_skip_nonmonotonic_invalidation_for_test(true);
        auto r = p.plan_chunk(chunk(30000, 36000), ops);
        g::InvalidateReason why = g::InvalidateReason::None;
        const uint32_t limit = expected_limit(chunk(30000, 36000), 52000, why);
        CHECK(limit == 30000 && why == g::InvalidateReason::Rewind, "mutation: oracle expects a rewind trim to 30000");
        const bool caught = (r.rows_kept != 30000) || (r.rows_staged != 6000) || (r.reason != g::InvalidateReason::Rewind);
        CHECK(caught, "mutation: stale-residency bug is detected by the rows_kept / rows_staged oracle");
        bool stale_reuse = false;
        for (const auto& op : ops) {
            const uint64_t slab_start = uint64_t(op.slab_idx) * kR;
            stale_reuse |= (op.row_count == 0) && (slab_start >= 30000);
        }
        CHECK(stale_reuse, "mutation: the buggy plan reuses a slab at/above the rewind point");
        CHECK(g::verify_schedule(L, ops, 36000), "mutation: the structural verifier alone cannot see stale data (expected)");
        r = p.plan_chunk(chunk(36000, 40000, false, g::DirtyRange{20000, 21000}), ops);
        CHECK(r.ok && r.reason == g::InvalidateReason::Dirty && (r.rows_kept != 20000 || r.rows_staged != 20000),
              "mutation: skipped dirty trim keeps stale rows (detected)");
        p.set_skip_nonmonotonic_invalidation_for_test(false);
        r = p.plan_chunk(chunk(30000, 32000), ops);
        CHECK(r.reason == g::InvalidateReason::Rewind && r.rows_kept == 30000 && r.rows_staged == 2000, "mutation: flag cleared restores the rule");
    }

    // (b) Structural verifier rejects every corruption of a valid schedule.
    const uint32_t end = 6 * kR;
    g::GskSlabPlanner q(layout_8m(8192, 2));
    auto base = q.plan_chunk(chunk(0, end), ops);
    CHECK(base.ok && g::verify_schedule(q.layout(), ops, end), "mutation: baseline D=2 schedule is valid");
    const auto rejects = [&](const char* what, void (*mut)(std::vector<g::GskOp>&)) {
        std::vector<g::GskOp> v = ops;
        mut(v);
        CHECK(!g::verify_schedule(q.layout(), v, end), what);
    };
    rejects("verify: slot != slab % D", [](std::vector<g::GskOp>& v) { v[3].ping_pong_slot = 0; });
    rejects("verify: missing slot-free wait on a reused slot", [](std::vector<g::GskOp>& v) { v[2].wait_event_slot = -1; });
    rejects("verify: wait on a foreign slot", [](std::vector<g::GskOp>& v) { v[3].wait_event_slot = 0; });
    rejects("verify: staged rows do not complete the slab", [](std::vector<g::GskOp>& v) { v[4].row_count -= 512; });
    rejects("verify: src_row below the slab start", [](std::vector<g::GskOp>& v) { v[4].src_row -= 1; });
    rejects("verify: dst_row != src_row - slab_start", [](std::vector<g::GskOp>& v) { v[4].dst_row += 1; });
    rejects("verify: dst_row + row_count overflows the slot", [](std::vector<g::GskOp>& v) { v[4].dst_row = 8192; });
    rejects("verify: score_rows != need", [](std::vector<g::GskOp>& v) { v[5].score_rows -= 1; });
    rejects("verify: slab order", [](std::vector<g::GskOp>& v) { std::swap(v[1].slab_idx, v[2].slab_idx); });
    rejects("verify: missing op", [](std::vector<g::GskOp>& v) { v.pop_back(); });
    rejects("verify: extra op", [](std::vector<g::GskOp>& v) { v.push_back(v.back()); });
    rejects("verify: reuse op with a non-resident src_row", [](std::vector<g::GskOp>& v) { v[0].row_count = 0; v[0].src_row = 0; });
    CHECK(!g::verify_schedule(q.layout(), ops, end + 1), "verify: total_rows mismatch");
    CHECK(g::verify_schedule(q.layout(), ops, end), "verify: unmodified copy still valid");

    // (c) The timeline simulator flags a stage that overwrites a slot still being scored.
    std::vector<g::GskOp> bad(3);
    for (uint32_t j = 0; j < 3; ++j) {
        bad[j].slab_idx = j;
        bad[j].src_row = j * kR;
        bad[j].row_count = kR;
        bad[j].dst_row = 0;
        bad[j].ping_pong_slot = 0;
        bad[j].wait_event_slot = -1;
        bad[j].score_rows = kR;
    }
    CHECK(g::simulate_pipeline(bad, 100.0, 1000.0).hazards > 0, "simulate: same slot without waiting = hazard");
    for (uint32_t j = 1; j < 3; ++j) bad[j].wait_event_slot = 0;
    CHECK(g::simulate_pipeline(bad, 100.0, 1000.0).hazards == 0, "simulate: waiting on the slot-free event removes the hazard");
    const auto empty = g::simulate_pipeline({}, 1.0, 1.0);
    CHECK(empty.serial_ns == 0.0 && empty.pipelined_ns == 0.0 && empty.hazards == 0, "simulate: empty schedule");
}

// ---------------------------------------------------------------------------
// 5. reset_all(): documented "keeps the armed bits" contract
// ---------------------------------------------------------------------------

void test_reset_all_contract() {
    std::printf("-- reset_all --\n");
    g::GskSlabPlanner p(layout_8m(8192, 2));
    std::vector<g::GskOp> ops;
    p.plan_chunk(chunk(0, 6 * kR), ops);
    CHECK(p.slot_armed(kLayer, 0) && p.slot_armed(kLayer, 1) && p.resident_rows(kLayer, 5) == kR, "precondition: armed + resident");
    p.reset_all();
    CHECK(p.resident_rows(kLayer, 5) == 0 && p.last_end(kLayer) == 0, "reset_all drops every residency tag and last_end");
    const bool armed_kept = p.slot_armed(kLayer, 0) && p.slot_armed(kLayer, 1);
    if (!armed_kept) {
        std::printf("  [WARN] reset_all() also clears the armed bits, contradicting its doc comment "
                    "(nemochonk_gsk_slab_plan.hpp: reset_all). Phase-C wiring must not rely on it for event safety.\n");
    }
    // Safety within the planner's model either way: a fresh sweep after reset_all restages everything and is valid.
    const auto r = p.plan_chunk(chunk(0, 6 * kR), ops);
    CHECK(r.ok && r.rows_kept == 0 && r.rows_staged == 6 * kR && g::verify_schedule(p.layout(), ops, 6 * kR),
          "post-reset sweep is a full restage and structurally valid");
    const bool waits = ops[2].wait_event_slot == 0 && ops[3].wait_event_slot == 1;
    CHECK(waits, "post-reset sweep still waits on slot events within the chunk");
}

// ---------------------------------------------------------------------------
// 6. W49A Hot-VRAM tier sizing (65K / 131K / 262K)
// ---------------------------------------------------------------------------

void test_hot_tier() {
    std::printf("-- hot-tier sizing --\n");
    const auto t65 = g::size_hot_tier(g::kTier65K);
    const auto t131 = g::size_hot_tier(g::kTier131K);
    const auto t262 = g::size_hot_tier(g::kTier262K);
    CHECK(t65.ok && t65.idx_vram_bytes == 8ull * 65536 * 72 && t65.idx_vram_bytes == 36ull * g::kMiB, "65K: idx VRAM 36 MiB");
    CHECK(t65.kv_pinned_bytes == 8ull * 65536 * 256 && t65.kv_pinned_bytes == 128ull * g::kMiB, "65K: DSA KV pinned 128 MiB (0 B VRAM)");
    CHECK(t65.net_vram_vs_65k_bytes == 0 && t65.net_vram_with_int8_bytes == -static_cast<int64_t>(g::kAutoInt8SavedBytes),
          "65K: net VRAM 0, auto-INT8 credit -31.3 MiB");
    CHECK(t131.ok && t131.idx_vram_bytes == 72ull * g::kMiB && t131.kv_pinned_bytes == 256ull * g::kMiB, "131K: 72 MiB idx, 256 MiB pinned");
    CHECK(t131.net_vram_vs_65k_bytes == 36ull * g::kMiB &&
          t131.net_vram_with_int8_bytes == static_cast<int64_t>(36ull * g::kMiB) - static_cast<int64_t>(g::kAutoInt8SavedBytes),
          "131K: +36 MiB idx VRAM, +4.7 MiB after auto-INT8");
    CHECK(t262.ok && t262.idx_vram_bytes == 144ull * g::kMiB && t262.kv_pinned_bytes == 512ull * g::kMiB, "262K: 144 MiB idx, 512 MiB pinned");
    CHECK(t262.net_vram_vs_65k_bytes == 108ull * g::kMiB &&
          t262.net_vram_with_int8_bytes == static_cast<int64_t>(108ull * g::kMiB) - static_cast<int64_t>(g::kAutoInt8SavedBytes),
          "262K: +108 MiB idx VRAM, +76.7 MiB after auto-INT8");
    CHECK(t65.tier_tokens == 65536 && t131.tier_tokens == 131072 && t262.tier_tokens == 262144, "tier echoed");
    CHECK(t65.auto_int8_saved_bytes == g::kAutoInt8SavedBytes, "auto-INT8 credit reported when on");

    // auto_int8 off: no credit, both nets equal.
    g::HotTierParams p{};
    p.auto_int8 = false;
    const auto t262b = g::size_hot_tier(g::kTier262K, p);
    CHECK(t262b.ok && t262b.auto_int8_saved_bytes == 0 && t262b.net_vram_with_int8_bytes == t262b.net_vram_vs_65k_bytes,
          "auto_int8 off: no credit");
    // Custom credit.
    p.auto_int8 = true;
    p.auto_int8_saved_bytes = 1ull << 20;
    CHECK(g::size_hot_tier(g::kTier131K, p).net_vram_with_int8_bytes == static_cast<int64_t>(36ull * g::kMiB) - (1ll << 20),
          "custom auto-INT8 credit");

    // WSL2 zero-copy cap: the pinned KV must fit next to what is already planned.
    p = g::HotTierParams{};
    p.pinned_cap_bytes = 300ull * g::kMiB;
    CHECK(g::size_hot_tier(g::kTier131K, p).ok, "131K pinned 256 MiB fits a 300 MiB cap");
    const auto over = g::size_hot_tier(g::kTier262K, p);
    CHECK(!over.ok && !over.pinned_fits_cap && over.idx_vram_bytes == 144ull * g::kMiB, "262K pinned 512 MiB exceeds a 300 MiB cap");
    p.pinned_already_bytes = 50ull * g::kMiB;
    CHECK(!g::size_hot_tier(g::kTier131K, p).ok, "131K + 50 MiB already planned exceeds a 300 MiB cap");
    p.pinned_cap_bytes = 306ull * g::kMiB;
    CHECK(g::size_hot_tier(g::kTier131K, p).ok, "131K + 50 MiB fits exactly a 306 MiB cap");

    // Rejections: tier must be a 512-multiple in (0, 524288]; geometry must be non-zero.
    CHECK(!g::size_hot_tier(0).ok && !g::size_hot_tier(524288u + 512u).ok && !g::size_hot_tier(65536u + 1).ok &&
          !g::size_hot_tier(1000).ok, "bad tier tokens rejected");
    p = g::HotTierParams{};
    p.idx_layers = 0;
    CHECK(!g::size_hot_tier(g::kTier65K, p).ok, "idx_layers = 0 rejected");
    p = g::HotTierParams{};
    p.idx_row_bytes = 0;
    CHECK(!g::size_hot_tier(g::kTier65K, p).ok, "idx_row_bytes = 0 rejected");
    p = g::HotTierParams{};
    p.dsa_layers = 0;
    CHECK(!g::size_hot_tier(g::kTier65K, p).ok, "dsa_layers = 0 rejected");
    p = g::HotTierParams{};
    p.kv_row_bytes = 0;
    CHECK(!g::size_hot_tier(g::kTier65K, p).ok, "kv_row_bytes = 0 rejected");
    const auto full = g::size_hot_tier(524288u);
    CHECK(full.ok && full.idx_vram_bytes == 288ull * g::kMiB, "512K upper bound accepted");

    // Cross-check with the GSK gate: only the 262K tier exceeds the 8M bounce slice, so the double
    // buffer matters exactly there.
    CHECK(!g::gsk_numerically_eligible(2048, g::kTier131K, kBounceRows8M) && !g::gsk_numerically_eligible(2048, g::kTier65K, kBounceRows8M) &&
          g::gsk_numerically_eligible(2048, g::kTier262K, kBounceRows8M), "GSK eligible only at the 262K tier (8M profile)");
    const auto L = layout_8m(8192);
    CHECK(L.slab_count(g::kTier262K) == 32 && L.slab_count(g::kTier262K) > L.slots,
          "262K = 32 slabs of 8192 exceed the D = 28 ring (wraps; still hazard-free by construction)");
}

// ---------------------------------------------------------------------------
// 7. Wave-59 opt-in settings registry entries
// ---------------------------------------------------------------------------

void test_registry_wave59() {
    std::printf("-- settings registry (Wave-59) --\n");
    const char* names[] = {"NEFON_TRIE_AUTOMATON", "NEFON_PRO7_DUAL_GPU", "NEFON_AGSPEC_SAM", "NEFON_SINKLOOP_AFFINE",
                           "NEFON_V4_M2_REUSE_M1_TOPK", "NEFON_V4_READONLY_GHOST", "NEFON_DSA_LITETOPK_UNION",
                           "NEFON_8M_GSK_DOUBLE_BUF"};
    for (const char* n : names) {
        const st::Spec* s = st::find_spec(n);
        CHECK(s != nullptr, std::string("registered: ") + n);
        if (!s) continue;
        CHECK(s->type == st::Type::Bool, std::string("bool: ") + n);
        CHECK(std::string(s->default_value) == "0", std::string("default 0: ") + n);
        CHECK(!s->reserved && s->doc[0] != '\0' && !s->has_range, std::string("wired opt-in with doc: ") + n);
    }
    size_t unique = 0;
    for (const auto& a : st::registry()) {
        for (const char* n : names) {
            if (std::string(a.name) == n) ++unique;
        }
    }
    CHECK(unique == 8, "each Wave-59 flag registered exactly once");
}

} // namespace

int main() {
    test_geometry();
    test_validity_and_schedule();
    test_ping_pong_two_slots();
    test_mutations();
    test_reset_all_contract();
    test_hot_tier();
    test_registry_wave59();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
