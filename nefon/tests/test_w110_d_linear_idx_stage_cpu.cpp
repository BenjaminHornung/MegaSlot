// Wave-110 Track D (CPU-only, ASan+UBSan clean, -Wall -Wextra -Werror):
//   1. NEFON_PREFILL_LINEAR_IDX_STAGE planner: 233K -> 1.3M row staging/tiling + byte-exact staged parity.
//   2. GDP snapshot planner: VRAM tail slice fails on the live 56 MiB d_shared_big_, host fallback is exact.
//   3. Solo-B4 VRAM KV mirror step eligibility truth table (kv_mirror_rows=12288 actually used?).
//   4. Settings registry: the new flag is registered (Bool, default "1", unique).

#include "nemochonk_linear_idx_stage.hpp"
#include "nemochonk_linear_kv_stage.hpp"
#include "nemochonk_hsr_controller.hpp"
#include "nemochonk_kv_scratch_mirror.hpp"
#include "settings_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

constexpr size_t kMiB = 1024ULL * 1024ULL;
// Live Wave-109 silicon (w109_rocket, B=4, arena=22700, HOT=131072): INT4 idx rows are 72 B, the pinned
// idx bounce is 16 MiB (pageable_idx_bounce_rows_ = 16,777,216 / 72 = 233,016) and d_scratch_bf16_ is
// 92.50 MiB (prefill scratch line: scratch_bf16=92.50 MiB).
constexpr size_t kRowBytes    = 72ULL;
constexpr size_t kBounceBytes = 16ULL * kMiB;
constexpr size_t kScratchBytes = (925ULL * kMiB) / 10ULL;     // 96,993,280 B = 92.5 MiB
constexpr int    kBounceRows  = static_cast<int>(kBounceBytes / kRowBytes); // 233,016
constexpr int    kTopK        = 2048;

hf::nemochonk::linear_idx_stage::LinearIdxStageInput live_input(int M, int total_pos) {
    hf::nemochonk::linear_idx_stage::LinearIdxStageInput in{};
    in.enabled            = true;
    in.idx_pageable       = true;
    in.stream_capturing   = false;
    in.kv_prefetch_active = false;
    in.is_batch_packet    = false;
    in.has_scratch_bf16   = true;
    in.has_bounce_host    = true;
    in.has_host_idx_layer = true;
    in.use_sparse         = true;
    in.M                  = M;
    in.total_pos          = total_pos;
    in.dsa_topk           = kTopK;
    in.row_bytes          = kRowBytes;
    in.bounce_bytes       = kBounceBytes;
    in.scratch_bytes      = kScratchBytes;
    return in;
}

void test_idx_stage_eligibility_matrix() {
    using namespace hf::nemochonk::linear_idx_stage;
    check(kBounceRows == 233016, "live bounce rows = 233,016 (16 MiB / 72 B)");
    check(kScratchBytes / kRowBytes == 1347128u, "scratch holds 1,347,128 INT4 rows (92.5 MiB / 72 B)");

    // Exactly the single-shot bounce capacity is still served by the 16 MiB bounce: not eligible.
    check(!plan_linear_idx_stage(live_input(950, kBounceRows)).eligible,
          "total_pos == pageable_idx_bounce_rows_ stays on the one-shot bounce");
    // One row beyond: eligible (this is the CPU AVX-512 / GSK collapse region).
    {
        const auto p = plan_linear_idx_stage(live_input(950, kBounceRows + 1));
        check(p.eligible, "total_pos = 233,017 is eligible");
        check(p.full_bytes == 16777224u, "full_bytes = 233,017 x 72");
        check(p.half_rows == 116508u, "half_rows = 8 MiB / 72 = 116,508");
        check(p.half_bytes == 8388576u, "half_bytes aligned to whole rows (8,388,576 B)");
        check(p.num_chunks == 3u, "233,017 rows -> 3 ping-pong chunks");
    }
    // rid=45: 950 replayed tokens at 328K context (327,072 + 950 = 328,022 rows, 23.6 MiB).
    {
        const auto p = plan_linear_idx_stage(live_input(950, 328022));
        check(p.eligible, "rid=45 (328,022 rows) eligible");
        check(p.full_bytes == 23617584u, "rid=45 full_bytes = 23,617,584 B (22.5 MiB)");
        check(p.num_chunks == 3u, "rid=45 -> 3 chunks");
    }
    // Top of the region: the last row count that still fits in 92.5 MiB, then one row too many.
    check(plan_linear_idx_stage(live_input(1024, 1347128)).eligible, "1,347,128 rows (96,993,216 B) fit");
    {
        const auto p = plan_linear_idx_stage(live_input(1024, 1347129));
        check(!p.eligible, "1,347,129 rows exceed d_scratch_bf16_ -> GSK / legacy fallback");
        check(!p.eligible && p.num_chunks == 0u, "ineligible plan is fully zeroed");
    }
    // Decode-sized passes keep the incremental CPU AVX-512 path (single query is cheaper than a re-stage).
    check(!plan_linear_idx_stage(live_input(hf::nemochonk::linear_idx_stage::kMaxCpuDecodeM, 328022)).eligible,
          "M = 16 keeps the CPU decode path");
    check(plan_linear_idx_stage(live_input(hf::nemochonk::linear_idx_stage::kMaxCpuDecodeM + 1, 328022)).eligible,
          "M = 17 is the first staged pass");
    // Every gate fails closed.
    {
        auto in = live_input(950, 328022);
        in.enabled = false;
        check(!plan_linear_idx_stage(in).eligible, "NEFON_PREFILL_LINEAR_IDX_STAGE=0 disables");
        in = live_input(950, 328022); in.idx_pageable = false;
        check(!plan_linear_idx_stage(in).eligible, "idx_native / hot tier passes are not staged");
        in = live_input(950, 328022); in.stream_capturing = true;
        check(!plan_linear_idx_stage(in).eligible, "graph capture never records/syncs events");
        in = live_input(950, 328022); in.kv_prefetch_active = true;
        check(!plan_linear_idx_stage(in).eligible, "kv prefetch in flight owns the scratch top");
        in = live_input(950, 328022); in.is_batch_packet = true;
        check(!plan_linear_idx_stage(in).eligible, "d_batch_pkt slot rows are not one contiguous layer");
        in = live_input(950, 328022); in.has_scratch_bf16 = false;
        check(!plan_linear_idx_stage(in).eligible, "no d_scratch_bf16_");
        in = live_input(950, 328022); in.has_bounce_host = false;
        check(!plan_linear_idx_stage(in).eligible, "no pinned bounce");
        in = live_input(950, 328022); in.has_host_idx_layer = false;
        check(!plan_linear_idx_stage(in).eligible, "no host idx layer");
        in = live_input(950, 328022); in.use_sparse = false;
        check(!plan_linear_idx_stage(in).eligible, "dense DSA never stages");
        in = live_input(950, 328022); in.total_pos = 0;
        check(!plan_linear_idx_stage(in).eligible, "total_pos = 0");
        in = live_input(950, 328022); in.total_pos = in.dsa_topk;
        check(!plan_linear_idx_stage(in).eligible, "total_pos <= dsa_topk (dense counts)");
        in = live_input(950, 328022); in.row_bytes = 0;
        check(!plan_linear_idx_stage(in).eligible, "row_bytes = 0");
        in = live_input(950, 328022); in.bounce_bytes = 2 * kRowBytes - 1;
        check(!plan_linear_idx_stage(in).eligible, "bounce < 2 rows");
        in = live_input(950, 328022); in.scratch_bytes = 0;
        check(!plan_linear_idx_stage(in).eligible, "scratch_bytes = 0");
        in = live_input(950, 328022); in.row_bytes = (1ULL << 40);
        check(!plan_linear_idx_stage(in).eligible, "oversized rows fail closed (no overflow)");
    }
    {
        size_t out = 0;
        check(hf::nemochonk::linear_kv_stage::safe_mul_overflow(
                  std::numeric_limits<size_t>::max(), 2u, out) && out == 0u, "safe_mul_overflow guards size_t");
        check(!hf::nemochonk::linear_kv_stage::safe_mul_overflow(0u, 7u, out) && out == 0u, "0 x 7 is not an overflow");
    }
}

void test_idx_stage_chunk_tiling() {
    using namespace hf::nemochonk::linear_idx_stage;
    check(std::is_same_v<LinearIdxStagePlan, hf::nemochonk::linear_kv_stage::LinearKvStagePlan>,
          "idx plan reuses the KV stage chunk math (same row/byte layout)");
    for (const int total_pos : {233017, 328022, 342285, 1000000, 1347128}) {
        const auto p = plan_linear_idx_stage(live_input(1024, total_pos));
        check(p.eligible, "tiling case eligible");
        const auto chunks = materialize_chunks(p);
        check(chunks.size() == p.num_chunks, "materialize_chunks count");
        check(p.num_chunks == (p.total_rows + p.half_rows - 1u) / p.half_rows, "num_chunks = ceil(rows / half_rows)");
        size_t expect_off = 0;
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto& c = chunks[i];
            check(c.row_off == expect_off, "chunks are contiguous (row_off)");
            check(c.byte_off == c.row_off * kRowBytes, "byte_off = row_off x 72");
            check(c.rows == std::min(p.half_rows, p.total_rows - c.row_off), "rows = min(half_rows, rest)");
            check(c.byte_count == c.rows * kRowBytes, "byte_count = rows x 72");
            check(c.half_idx == static_cast<int>(i & 1u), "ping-pong half index alternates");
            check(c.byte_count > 0u && c.byte_count <= p.half_bytes, "chunk fits its half");
            expect_off += c.rows;
        }
        check(expect_off == p.total_rows, "chunks cover [0, total_pos) exactly once");
        // The KV planner's chunk math is the same function object: identical for identical plan fields.
        const auto kv_plan = hf::nemochonk::linear_kv_stage::LinearKvStagePlan{
            true, p.full_bytes, p.half_bytes, p.half_rows, p.total_rows, p.num_chunks};
        for (size_t i = 0; i < p.num_chunks; ++i) {
            const auto a = chunk_at(p, i);
            const auto b = hf::nemochonk::linear_kv_stage::chunk_at(kv_plan, i);
            check(a.row_off == b.row_off && a.byte_off == b.byte_off &&
                  a.rows == b.rows && a.byte_count == b.byte_count && a.half_idx == b.half_idx,
                  "idx chunk_at == KV chunk_at (parity)");
        }
        const auto past_end = chunk_at(p, p.num_chunks);
        check(past_end.row_off == 0u && past_end.rows == 0u && past_end.byte_count == 0u,
              "chunk_at(num_chunks) is empty (no OOB)");
    }
    {
        // rid=45 shape: 328,022 rows = 116,508 + 116,508 + 95,006.
        const auto p = plan_linear_idx_stage(live_input(950, 328022));
        const auto c0 = chunk_at(p, 0), c1 = chunk_at(p, 1), c2 = chunk_at(p, 2);
        check(c0.rows == 116508u && c1.rows == 116508u && c2.rows == 95006u, "rid=45 chunk rows");
        check(c2.byte_off == 233016u * 72u, "rid=45 last chunk starts at row 233,016 (the old bounce limit)");
        check(c0.half_idx == 0 && c1.half_idx == 1 && c2.half_idx == 0, "rid=45 ping-pong order 0,1,0");
    }
}

// Deterministic idx row: byte j of row r = (r * 131 + j * 17 + (r >> 9)) & 0xFF.
inline uint8_t row_byte(size_t r, size_t j) noexcept {
    return static_cast<uint8_t>((r * 131u + j * 17u + (r >> 9)) & 0xFFu);
}

// Simulates the engine loop of nemochonk_engine.cu (Wave-110 linear idx stage): CPU memcpy into the
// pinned half, async H2D into d_scratch_bf16_, event record per half, event wait only from chunk 2 on.
struct SimStage {
    std::vector<uint8_t> host_layer;   // h_idx_layer[0..total_pos)
    std::vector<uint8_t> bounce;       // h_pageable_idx_bounce_ (2 halves)
    std::vector<uint8_t> dev_stage;    // d_scratch_bf16_ (scratch_bytes, sentinel filled)
    bool half_in_flight[2] = {false, false};
    bool raced = false;
    int waits = 0;

    void run(const hf::nemochonk::linear_idx_stage::LinearIdxStagePlan& p, size_t half_bytes) {
        for (size_t ci = 0; ci < p.num_chunks; ++ci) {
            const auto ch = hf::nemochonk::linear_idx_stage::chunk_at(p, ci);
            uint8_t* const h_half = bounce.data() + static_cast<size_t>(ch.half_idx) * half_bytes;
            if (ci >= 2u) {
                // cudaEventSynchronize(ev_idx_copy_half[half]): the previous H2D from this half is done.
                ++waits;
                half_in_flight[ch.half_idx] = false;
            } else if (half_in_flight[ch.half_idx]) {
                raced = true; // would overwrite a half whose H2D is still in flight
            }
            if (half_in_flight[ch.half_idx]) raced = true;
            std::memcpy(h_half, host_layer.data() + ch.byte_off, ch.byte_count);
            // cudaMemcpyAsync(d_idx_stage + byte_off <- h_half) on stream_ + cudaEventRecord(half)
            std::memcpy(dev_stage.data() + ch.byte_off, h_half, ch.byte_count);
            half_in_flight[ch.half_idx] = true;
        }
        // Tail syncs of the last two events (engine: num_chunks-1 and num_chunks-2).
        if (p.num_chunks >= 1u) half_in_flight[(p.num_chunks - 1u) & 1u] = false;
        if (p.num_chunks >= 2u) half_in_flight[(p.num_chunks - 2u) & 1u] = false;
    }
};

void test_idx_stage_byte_exact_parity(int total_pos, const char* tag) {
    using namespace hf::nemochonk::linear_idx_stage;
    const auto p = plan_linear_idx_stage(live_input(1024, total_pos));
    check(p.eligible, "parity case eligible");
    SimStage sim;
    sim.host_layer.assign(static_cast<size_t>(total_pos) * kRowBytes, 0u);
    for (size_t r = 0; r < static_cast<size_t>(total_pos); ++r) {
        uint8_t* row = sim.host_layer.data() + r * kRowBytes;
        for (size_t j = 0; j < kRowBytes; ++j) row[j] = row_byte(r, j);
    }
    sim.bounce.assign(kBounceBytes, 0xEE);
    sim.dev_stage.assign(kScratchBytes, 0xA5);
    sim.run(p, p.half_bytes);
    check(!sim.raced, "ping-pong never overwrites an in-flight half");
    check(std::memcmp(sim.dev_stage.data(), sim.host_layer.data(), p.full_bytes) == 0, tag);
    for (size_t b = p.full_bytes; b < kScratchBytes; ++b) {
        if (sim.dev_stage[b] != 0xA5) { check(false, "staging never writes past full_bytes"); break; }
    }
    check(sim.waits == (p.num_chunks > 2u ? static_cast<int>(p.num_chunks) - 2 : 0),
          "event waits happen exactly for chunks >= 2 (overlap for the first two)");
    check(!sim.half_in_flight[0] && !sim.half_in_flight[1], "both halves reclaimed after the tail syncs");
    // Row-exact: a few sampled rows deep inside the layer (the rows the old 16 MiB bounce could not hold).
    const size_t samples[3] = {static_cast<size_t>(kBounceRows), static_cast<size_t>(kBounceRows) + 1u,
                               static_cast<size_t>(total_pos) - 1u};
    for (const size_t r : samples) {
        if (r >= static_cast<size_t>(total_pos)) continue;
        uint8_t expect[kRowBytes];
        for (size_t j = 0; j < kRowBytes; ++j) expect[j] = row_byte(r, j);
        check(std::memcmp(sim.dev_stage.data() + r * kRowBytes, expect, kRowBytes) == 0,
              "row beyond the 16 MiB bounce is staged byte-exact");
    }
}

void test_gdp_snapshot_planner_fallback() {
    using namespace hf::nemochonk::hsr;
    const size_t ssm = kCoreV75sSsmBytes, conv = kCoreV75sConvBytes;
    const size_t v4_ssm = kCoreV75sV4SsmBytes, v4_conv = kCoreV75sV4ConvBytes;
    const size_t sb_56 = 56ULL * kMiB;        // live d_shared_big_ with KEY_BLOCK=65536 + chunk=1024
    const size_t alias_40 = 40ULL * kMiB;     // d_idx_scores_ start (DSA aliases: 32 MiB q/out + 8 MiB topk)

    // The VRAM tail slice can never be valid on the live pool (floor 144 MiB; 16 MiB tail < 37.7 MiB).
    const auto vram = plan_shared_big_gdp_snapshot_slice(sb_56, alias_40, ssm, conv, v4_ssm, v4_conv);
    check(!vram.valid, "56 MiB d_shared_big_ cannot host the GDP snapshot slice (begin_failed root cause)");
    check(!plan_shared_big_gdp_snapshot_slice(sb_56, 0u, ssm, conv).valid,
          "even with zero aliases the 56 MiB pool is below the 144 MiB floor");
    // Host fallback: valid, flagged, exact byte layout.
    const auto host = plan_host_gdp_snapshot(ssm, conv, v4_ssm, v4_conv);
    check(host.valid && host.host_backed, "host fallback plan is valid and flagged host_backed");
    check(host.total_slice_bytes == kCoreV75sTotalWithV4Bytes, "host total = 39,567,360 B (Base + V4 GDP3 state)");
    check(host.ssm_offset == 0u && host.ssm_bytes == ssm, "host ssm at 0");
    check(host.conv_offset == 25165824u && host.conv_bytes == conv, "host conv right after ssm");
    check(host.v4_ssm_offset == 31653888u && host.v4_ssm_bytes == v4_ssm, "host v4 ssm after conv");
    check(host.v4_conv_offset == 37945344u && host.v4_conv_bytes == v4_conv, "host v4 conv last");
    check(host.slice_offset == 0u, "host slice starts at 0");
    // Layout parity with a (hypothetical) big VRAM pool: same parts, same relative offsets.
    const size_t sb_144 = 144ULL * kMiB;
    const auto big = plan_shared_big_gdp_snapshot_slice(sb_144, 56ULL * kMiB, ssm, conv, v4_ssm, v4_conv);
    check(big.valid && !big.host_backed, "144 MiB pool keeps the VRAM tail slice (no fallback needed)");
    check(big.total_slice_bytes == host.total_slice_bytes, "VRAM and host totals match");
    check(big.ssm_offset - big.slice_offset == host.ssm_offset - host.slice_offset &&
          big.conv_offset - big.slice_offset == host.conv_offset &&
          big.v4_ssm_offset - big.slice_offset == host.v4_ssm_offset &&
          big.v4_conv_offset - big.slice_offset == host.v4_conv_offset,
          "relative part layout is identical (restore code only swaps base pointer + copy kind)");
    check(big.slice_offset >= 56ULL * kMiB, "VRAM slice sits above the 16 MiB score tail");
    // Base-only (no V4 banks) and fail-closed shapes.
    const auto host_b = plan_host_gdp_snapshot(ssm, conv, 0u, 0u);
    check(host_b.valid && host_b.total_slice_bytes == kCoreV75sTotalGdpStateBytes &&
          host_b.v4_ssm_bytes == 0u && host_b.v4_conv_bytes == 0u, "base-only host snapshot");
    check(!plan_host_gdp_snapshot(0u, conv).valid, "ssm_bytes = 0 rejected");
    check(!plan_host_gdp_snapshot(ssm, 0u).valid, "conv_bytes = 0 rejected");
    check(!plan_host_gdp_snapshot(ssm, conv, v4_ssm, 0u).valid, "partial V4 pair (ssm only) rejected");
    check(!plan_host_gdp_snapshot(ssm, conv, 0u, v4_conv).valid, "partial V4 pair (conv only) rejected");
    check(!plan_host_gdp_snapshot(std::numeric_limits<size_t>::max() - 10u, conv).valid,
          "align overflow rejected");
    check(!plan_shared_big_gdp_snapshot_slice(sb_56, alias_40, ssm, conv, v4_ssm).valid,
          "VRAM planner rejects a partial V4 pair too");
}

void test_solo_b4_mirror_eligibility() {
    using hf::nemochonk::KvScratchMirror;
    using B = KvScratchMirror::StepBlocker;
    // Live solo decode inside B=4 (none_python etc.): hot tier active, short context, ring slot 0, no batch.
    struct Live {
        bool enabled = true, fits = true, host = true, dev = true, off0 = true, guest = false,
             pageable = false, cpu_mqa = false, slab = false, other = false, pkt_null = true;
        int m = 4, keep = 1024, ring = 0;
    } L;
    const auto blk = [](const Live& l) {
        return KvScratchMirror::step_blocker(l.enabled, l.fits, l.m, l.keep, l.host, l.dev, l.off0, l.guest,
                                             l.pageable, l.cpu_mqa, l.slab, l.other, l.ring, l.pkt_null);
    };
    const auto elig = [](const Live& l) {
        return KvScratchMirror::eligible_for_step(l.enabled, l.fits, l.m, l.keep, l.host, l.dev, l.off0,
                                                  l.guest, l.pageable, l.cpu_mqa, l.slab, l.other, l.ring,
                                                  l.pkt_null);
    };
    check(blk(L) == B::None && elig(L), "live solo short decode uses the VRAM mirror");
    {
        Live l = L; l.other = true;   // stale batch slot 1..3 phase after a B=4 session
        check(blk(l) == B::OtherSlotActive && !elig(l), "another active batch slot refuses the mirror");
    }
    {
        Live l = L; l.pageable = true;  // hot tier spilled (e.g. after a >131K request without re-arm)
        check(blk(l) == B::Pageable8m && !elig(l), "spilled pageable_8m refuses the mirror");
    }
    {
        Live l = L; l.ring = 2;
        check(blk(l) == B::RingSlot && !elig(l), "gdp_ring_slot != 0 refuses the mirror");
    }
    {
        Live l = L; l.fits = false;    // past_len + M > 12288 rows
        check(blk(l) == B::DoesNotFit && !elig(l), "context beyond kv_mirror_rows refuses the mirror");
    }
    {
        Live l = L; l.m = 1025;
        check(blk(l) == B::MOverKeep && !elig(l), "M > keep_rows refuses the mirror");
    }
    {
        Live l = L; l.enabled = false;
        check(blk(l) == B::Disabled && !elig(l), "mirror disabled");
    }
    // Truth-table parity: eligible_for_step <=> step_blocker == None for every single-flag perturbation.
    for (int t = 0; t < 14; ++t) {
        Live l = L;
        switch (t) {
            case 0: l.enabled = false; break;
            case 1: l.fits = false; break;
            case 2: l.m = l.keep + 1; break;
            case 3: l.host = false; break;
            case 4: l.dev = false; break;
            case 5: l.off0 = false; break;
            case 6: l.guest = true; break;
            case 7: l.pageable = true; break;
            case 8: l.cpu_mqa = true; break;
            case 9: l.slab = true; break;
            case 10: l.other = true; break;
            case 11: l.ring = 1; break;
            case 12: l.pkt_null = false; break;
            default: break;
        }
        check(elig(l) == (blk(l) == B::None), "eligible_for_step == (step_blocker == None)");
        check(elig(l) == (t == 13), "only the untouched live configuration is eligible");
        const char* name = KvScratchMirror::step_blocker_name(blk(l));
        check(name != nullptr && name[0] != '\0', "blocker name is non-empty");
    }
    check(std::string(KvScratchMirror::step_blocker_name(B::OtherSlotActive)) == "other_batch_slot_active",
          "blocker name for the stale-slot case");
    check(std::string(KvScratchMirror::step_blocker_name(B::Pageable8m)) == "pageable_8m_spilled",
          "blocker name for the spilled case");
    // Mirror rows: 12,288 rows/layer at 240 B/row for 8 layers live in the idle prefill scratch tails.
    {
        hf::nemochonk::KvScratchMirror m;
        check(!m.enabled() && !m.active(), "default mirror is disabled");
        check(KvScratchMirror::plan_rows({}, 8, 240u) == 0, "no spans -> 0 rows");
    }
}

void test_settings_registry() {
    const auto* s = hf::settings::find_spec("NEFON_PREFILL_LINEAR_IDX_STAGE");
    check(s != nullptr, "NEFON_PREFILL_LINEAR_IDX_STAGE is registered");
    if (s) {
        check(s->type == hf::settings::Type::Bool, "flag is Bool");
        check(std::string(s->default_value) == "1", "flag defaults to 1");
        check(!s->reserved, "flag is wired (not reserved)");
        check(std::string(s->doc).find("233,016") != std::string::npos, "doc states the 233,016-row threshold");
    }
    std::unordered_set<std::string> names;
    for (const auto& spec : hf::settings::registry()) {
        check(names.insert(std::string(spec.name)).second, "registry names are unique");
    }
}

} // namespace

int main() {
    test_idx_stage_eligibility_matrix();
    test_idx_stage_chunk_tiling();
    // rid=45 (328K) and the 1.3M-row ceiling: 233K -> 1.3M staging is byte-exact and race-free.
    test_idx_stage_byte_exact_parity(328022, "rid=45: 328,022 staged rows are byte-exact");
    test_idx_stage_byte_exact_parity(233017, "first row beyond the 16 MiB bounce is byte-exact");
    test_idx_stage_byte_exact_parity(1347128, "1,347,128 rows (92.5 MiB ceiling) staged byte-exact");
    test_gdp_snapshot_planner_fallback();
    test_solo_b4_mirror_eligibility();
    test_settings_registry();
    std::printf("test_w110_d_linear_idx_stage_cpu: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
