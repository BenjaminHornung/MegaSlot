// ============================================================================
// Wave-119 Track A CPU regression test. 0 % GPU. Build with
// -std=c++20 -march=native -fsanitize=address,undefined.
//
// Models the live transition  solo 432,273-token spilled turn  ->  reset_sequence()  ->
// W49A Hot-VRAM re-arm  ->  B=4 4 x 68,285 cohort (CoW Root(slot0,[0,256)) in Hot-VRAM, Fork 0->1..3,
// W108-A multi-slot spill, Suffix(s,[256,68285)) in the native pinned pool, W115 decode idx route).
//
// Engine members are mirrored by name; the REAL avx512_idx indexer, summary builder and superblock
// registry are used, and the REAL w119a policy header (the one the engine calls) decides the scrub.
//
//   (a) live inputs make reset_sequence() take the cow_preserve_spilled branch (no summary purge).
//   (b) LEGACY (4af65a2) re-arm: solo-derived offset-0 state survives into the cohort:
//       cpu_idx_built_blocks_ / sid_gpu_built_blocks_ / sid64 built + warm tau / idx-bounce watermark /
//       superblock registry entry keyed by slot0's summary base / P1-C hot-alias bytes in the hot idx tier.
//       A Wire-B / build_prefill_sid_prune style reader (first_blk = built, no past_len clamp) then
//       scores slot0 against blocks summarised from the SOLO document.
//   (c) FIXED re-arm: every one of those equals a fresh boot run through the identical cohort.
//   (d) 4/4 isolation: after the cohort, fixed == fresh for every slot (pool bytes [0,row_len),
//       W115 summaries, built counters) and the W115 decode top-k == brute force for all 4 slots.
//   (e) honesty: slots 1..3 never read the offset-0 caches; the W115 route is exact even on LEGACY
//       (matches W118: "both idx routes fail identically" -> the leak does not act through decode idx).
// ============================================================================

#include "nemochonk_avx512_indexer.hpp"
#include "nemochonk_w115_b4_spill_idx.hpp"
#include "nemochonk_w119_rearm_scrub.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <vector>

namespace aidx = hf::nemochonk::avx512_idx;
namespace w115 = hf::nemochonk::w115;
namespace w119a = hf::nemochonk::w119a;

namespace {

int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) { ++g_pass; } else { ++g_fail; std::printf("  FAIL: %s\n", what); }
}

constexpr int kSlots = 4;
constexpr int kSoloRows = 432273;           // live solo turn rows [M] (W117 log: P1-C rows=432273)
constexpr int kPos = 68285;                 // live per-slot prompt length [M]
constexpr int kRoot = 256;                  // CoW root (one full prefix block) [M] (W118 P1-C rows=2304 = 256 + 2048)
constexpr int kSlotHotCap = 32768;          // slot_hot_vram_cap_ [M]
constexpr int kStride = 524288;             // test pageable_slot_cap_ (>= kSoloRows; live 2,097,152)
constexpr int kMaxSeq = 1048576;            // summary array rows (single-seq summaries, max_seq_len_)
constexpr int kTopK = 2048;
constexpr int kBlk = aidx::kBlockSize;      // 256
constexpr int kSidGpuBlk = 256;             // sid_gpu_block_size_
constexpr int kSid64Blk = 64;
constexpr size_t kRb = static_cast<size_t>(aidx::kRowBytesI4); // 72

constexpr int kTagNone = -1;
constexpr int kTagSolo = 99;

int needle_row(int slot) { return 34142 + 97 * slot; } // live needle ~34,142 (paragraph 525)

struct Content {
    std::vector<uint8_t> solo;                   // solo document idx rows [0, kSoloRows)
    std::vector<std::vector<uint8_t>> slot;      // per-slot prompt rows [0, kPos)
    std::vector<float> q, iw;                    // per-slot decode query
};

Content make_content() {
    Content c;
    std::mt19937 rng(119u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float vals[aidx::kHeadDim];
    c.solo.resize(static_cast<size_t>(kSoloRows) * kRb);
    for (int r = 0; r < kSoloRows; ++r) {
        for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 0.3f * nd(rng);
        aidx::pack_i4_row(vals, c.solo.data() + static_cast<size_t>(r) * kRb);
    }
    c.slot.assign(kSlots, {});
    c.q.resize(static_cast<size_t>(kSlots) * aidx::kNumHeads * aidx::kHeadDim);
    c.iw.resize(static_cast<size_t>(kSlots) * aidx::kNumHeads);
    // Shared root rows [0, kRoot): identical tokens in all 4 prompts.
    std::vector<uint8_t> root(static_cast<size_t>(kRoot) * kRb);
    for (int r = 0; r < kRoot; ++r) {
        for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 0.3f * nd(rng);
        aidx::pack_i4_row(vals, root.data() + static_cast<size_t>(r) * kRb);
    }
    for (int s = 0; s < kSlots; ++s) {
        float dir[aidx::kHeadDim];
        float n2 = 0.0f;
        for (int d = 0; d < aidx::kHeadDim; ++d) { dir[d] = nd(rng); n2 += dir[d] * dir[d]; }
        const float inv = 1.0f / std::sqrt(n2);
        for (int d = 0; d < aidx::kHeadDim; ++d) dir[d] *= inv;
        for (int h = 0; h < aidx::kNumHeads; ++h) {
            for (int d = 0; d < aidx::kHeadDim; ++d)
                c.q[(static_cast<size_t>(s) * aidx::kNumHeads + h) * aidx::kHeadDim + d] = 4.0f * dir[d];
            c.iw[static_cast<size_t>(s) * aidx::kNumHeads + h] = 0.25f;
        }
        auto& v = c.slot[static_cast<size_t>(s)];
        v.resize(static_cast<size_t>(kPos) * kRb);
        std::memcpy(v.data(), root.data(), root.size());
        for (int r = kRoot; r < kPos; ++r) {
            for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 0.3f * nd(rng);
            if (r == needle_row(s)) for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 3.0f * dir[d];
            aidx::pack_i4_row(vals, v.data() + static_cast<size_t>(r) * kRb);
        }
    }
    return c;
}

enum class RearmKind { Legacy, Fixed };

// Engine state that matters for the transition (one indexer layer; names mirror NemoChonkEngine).
struct MockEngine {
    std::vector<uint8_t> idx_pageable;               // h_dsa_idx_k_pageable_ (native pinned, never MADV'd)
    std::vector<uint8_t> idx_hot;                    // d_dsa_idx_k_hot_ (kSlots x kSlotHotCap rows)
    std::vector<aidx::Avx512BlockSummary> cpu_idx_summaries;  // cpu_idx_summaries_[0]
    int32_t cpu_idx_built = 0;                       // cpu_idx_built_blocks_ (n_s = 1 under W49A)
    int32_t sid_gpu_built = 0;                       // sid_gpu_built_blocks_[0]
    std::vector<int> sid_gpu_tag;                    // which content d_sid_gpu_summaries_[b] describes
    int32_t sid64_built = 0;                         // sid64_host_built_blocks_[0]
    float   sid64_warm_tau = 0.0f;                   // sid64 warm tau (device)
    int     idx_bounce_valid = 0;                    // cpu_mqa_state_->pageable_idx_bounce_valid_rows_[0]
    int     dual_zone_valid = 0;                     // hot_vram_dual_zone_valid_rows_
    int     p1c_owner_rows = 0;                      // p1c_slab_owner_rows_
    std::vector<std::vector<aidx::Avx512BlockSummary>> w115_sums;  // w115_b4_idx_sums_[slot]
    std::vector<int32_t> w115_built;                 // w115_b4_idx_built_[slot]
    bool cow_arena_live = false;
    bool resident_live = false;
    bool hot_active = true;
    bool spilled = false;
    int  cur_pos = 0;

    MockEngine() {
        idx_pageable.assign(static_cast<size_t>(kSlots) * kStride * kRb, 0);
        idx_hot.assign(static_cast<size_t>(kSlots) * kSlotHotCap * kRb, 0);
        cpu_idx_summaries.resize(static_cast<size_t>(kMaxSeq / kBlk));
        sid_gpu_tag.assign(static_cast<size_t>(kMaxSeq / kSidGpuBlk), kTagNone);
        const int32_t bps = w115::b4_blocks_per_slot(kStride, kBlk);
        w115_sums.assign(kSlots, {});
        for (auto& v : w115_sums) v.reserve(static_cast<size_t>(bps));
        w115_built.assign(kSlots, 0);
    }
    uint8_t* slot_rows(int s) { return idx_pageable.data() + w115::b4_slot_row_base(s, kStride) * kRb; }
    uint8_t* hot_rows(int s) { return idx_hot.data() + static_cast<size_t>(s) * kSlotHotCap * kRb; }

    // NemoChonkEngine::invalidate_sid_block_summaries()
    void invalidate_sid_block_summaries() {
        cpu_idx_built = 0;
        sid_gpu_built = 0;
        dual_zone_valid = 0;
        p1c_owner_rows = 0;
        sid64_built = 0;
        sid64_warm_tau = 0.0f;
        idx_bounce_valid = 0;
    }
    std::vector<const aidx::Avx512BlockSummary*> summary_bases() const {
        std::vector<const aidx::Avx512BlockSummary*> b{cpu_idx_summaries.data()};
        for (const auto& v : w115_sums) if (v.data()) b.push_back(v.data());
        return b;
    }
    size_t registry_entries_for_cpu_base() const {
        std::lock_guard<std::mutex> lk(aidx::super_detail::registry_mutex());
        size_t n = 0;
        for (const auto& e : aidx::super_detail::registry()) if (e && e->base == cpu_idx_summaries.data()) ++n;
        return n;
    }
    int32_t registry_n_built_for_cpu_base() const {
        std::lock_guard<std::mutex> lk(aidx::super_detail::registry_mutex());
        for (const auto& e : aidx::super_detail::registry())
            if (e && e->base == cpu_idx_summaries.data()) return e->n_built;
        return 0;
    }

    // --- Solo 432K turn: spilled W49A single sequence at row offset 0 -----------------------------
    void run_solo(const Content& c) {
        hot_active = false;
        spilled = true;                                           // W49A 2-Tier SPILL rows=0
        std::memcpy(slot_rows(0), c.solo.data(), c.solo.size());  // prefix restore -> slot0 partition
        // P1-C hot alias: single-shot slab over d_dsa_idx_k_hot_ (log: hot_alias=1, rows=432273/1048576)
        std::memcpy(idx_hot.data(), c.solo.data(), std::min(idx_hot.size(), c.solo.size()));
        p1c_owner_rows = kSoloRows;
        // Decode-time readers build their offset-0 caches over the solo document.
        const int32_t n_full = kSoloRows / kBlk;
        for (int32_t b = 0; b < n_full; ++b)
            aidx::build_block_summary_i4(slot_rows(0), kSoloRows, b, kBlk, cpu_idx_summaries[static_cast<size_t>(b)], false);
        cpu_idx_built = n_full;
        int32_t n_super = 0;
        (void)aidx::superblock_view(cpu_idx_summaries.data(), n_full, n_super);   // registers the base
        sid_gpu_built = kSoloRows / kSidGpuBlk;
        for (int32_t b = 0; b <= (kSoloRows - 1) / kSidGpuBlk; ++b) sid_gpu_tag[static_cast<size_t>(b)] = kTagSolo;
        sid64_built = kSoloRows / kSid64Blk;
        sid64_warm_tau = 1.75f;
        idx_bounce_valid = kSoloRows;
        cur_pos = kSoloRows + 220;
    }

    // --- NemoChonkEngine::reset_sequence() (4af65a2 branch structure) ------------------------------
    bool reset_sequence_live() {
        w119a::ResetPreserveInput in{};
        in.hot_vram_tier_spilled = spilled;
        in.prefix_cow_spilled_reuse_enabled = true;   // log: NEFON_PREFIX_COW_SPILLED_REUSE=1
        in.pageable_8m_runtime_active = spilled;
        in.has_kv_pageable = true;
        in.has_idx_pageable = true;
        in.mtp_window_tokens = 0;                     // NEFON_MTP_WINDOW_TOKENS=0
        in.cur_pos = cur_pos;
        const bool preserve = w119a::reset_preserves_spilled_state(in);
        if (preserve) {
            cow_arena_live = true;                    // on_reset_preserve_spilled(); summaries kept
        } else {
            cow_arena_live = false;
            invalidate_sid_block_summaries();
            std::lock_guard<std::mutex> lk(aidx::super_detail::registry_mutex());
            (void)w119a::purge_registry_bases(aidx::super_detail::registry(),
                std::vector<const aidx::Avx512BlockSummary*>{cpu_idx_summaries.data()});
            resident_live = false;
        }
        cur_pos = 0;
        return preserve;
    }

    // --- NemoChonkEngine::rearm_hot_vram_tier_from_spilled() ----------------------------------------
    void rearm(RearmKind kind) {
        p1c_owner_rows = 0;                           // invalidate_p1c_vram_slab_tag()
        cow_arena_live = false;                       // cow_prefix_arena_.clear()
        resident_live = false;                        // resident_.clear()
        hot_active = true;                            // activate_hot_vram_tier_pointers()
        spilled = false;
        dual_zone_valid = 0;
        if (kind == RearmKind::Fixed) {               // scrub_solo_spill_state_for_rearm()
            const auto plan = w119a::plan_rearm_scrub(true, true, false);
            if (plan.sid_block_summaries) invalidate_sid_block_summaries();
            if (plan.superblock_registry) {
                std::lock_guard<std::mutex> lk(aidx::super_detail::registry_mutex());
                (void)w119a::purge_registry_bases(aidx::super_detail::registry(), summary_bases());
            }
            if (plan.w115_built) std::fill(w115_built.begin(), w115_built.end(), 0);
            if (plan.zero_hot_idx) std::fill(idx_hot.begin(), idx_hot.end(), 0);
        }
    }

    // --- B=4 cohort ----------------------------------------------------------------------------------
    void cohort_root_fork_spill(const Content& c) {
        // Root(slot0,[0,256)) fresh in Hot-VRAM: cpu_idx_built_blocks_at(io,0)=0, w115 slot reset.
        cpu_idx_built = 0;
        w115_built[0] = 0;
        std::memcpy(hot_rows(0), c.slot[0].data(), static_cast<size_t>(kRoot) * kRb);
        // Fork 0 -> 1..3 (copy_slot_prefix_from): hot rows [0,256), built counters zeroed.
        for (int s = 1; s < kSlots; ++s) {
            std::memcpy(hot_rows(s), hot_rows(0), static_cast<size_t>(kRoot) * kRb);
            cpu_idx_built = 0;
            w115_built[static_cast<size_t>(s)] = 0;
        }
        // W108-A multi-slot spill: copy slot_hot_vram_cap_ rows per slot, w115_b4_idx_invalidate_all().
        for (int s = 0; s < kSlots; ++s)
            std::memcpy(slot_rows(s), hot_rows(s), static_cast<size_t>(kSlotHotCap) * kRb);
        std::fill(w115_built.begin(), w115_built.end(), 0);
        hot_active = false;
        spilled = true;
    }
    void cohort_suffix(const Content& c) {
        for (int s = 0; s < kSlots; ++s)
            std::memcpy(slot_rows(s) + static_cast<size_t>(kRoot) * kRb,
                        c.slot[static_cast<size_t>(s)].data() + static_cast<size_t>(kRoot) * kRb,
                        static_cast<size_t>(kPos - kRoot) * kRb);
    }

    // Reader model: Wire-B decode / build_prefill_sid_prune (engine.cu 30100): first_blk = built,
    // clamped only to last_blk -> blocks [0, last_blk) keep whatever they described before.
    // Returns the number of slot0 blocks that are scored with SOLO summaries.
    int sid_gpu_reader_slot0(int total_pos) {
        const int32_t last_blk = (total_pos - 1) / kSidGpuBlk;
        int32_t first_blk = sid_gpu_built;
        if (first_blk > last_blk) first_blk = last_blk;
        for (int32_t b = first_blk; b <= last_blk; ++b) sid_gpu_tag[static_cast<size_t>(b)] = 0;
        sid_gpu_built = total_pos / kSidGpuBlk;
        int stale = 0;
        for (int32_t b = 0; b <= last_blk; ++b) stale += (sid_gpu_tag[static_cast<size_t>(b)] != 0) ? 1 : 0;
        return stale;
    }
    // Reader model: SID64 prefill builder (engine.cu 43844): resets when built > past_full.
    int32_t sid64_reader_slot0_first_build(int past_len) {
        const int32_t past_full = std::max(0, past_len) / kSid64Blk;
        if (sid64_built > past_full) { sid64_built = 0; sid64_warm_tau = 0.0f; }
        return sid64_built;
    }
    // Reader model: idx layer bounce (engine.cu 39639): self-checking watermark.
    bool idx_bounce_reader_trusts(int past_len) {
        if (past_len == 0 || past_len != idx_bounce_valid) idx_bounce_valid = 0;
        return idx_bounce_valid > 0 && past_len == idx_bounce_valid;
    }

    // Live decode route (W115 run_avx512_slab_batch_idx, fixed stride) -> top-k ids per slot.
    std::vector<std::vector<int32_t>> w115_decode(aidx::Avx512SidIndexer& ix, const Content& c) {
        const int32_t bps = w115::b4_blocks_per_slot(kStride, kBlk);
        std::vector<std::vector<int32_t>> res(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            const uint8_t* p = slot_rows(s);
            const int32_t n_full = w115::b4_full_blocks(kPos, kBlk, bps);
            const int32_t exp = w115::b4_expected_blocks(kPos, kBlk, bps);
            auto& v = w115_sums[static_cast<size_t>(s)];
            if (v.size() < static_cast<size_t>(exp)) v.resize(static_cast<size_t>(exp));
            int32_t& built = w115_built[static_cast<size_t>(s)];
            built = w115::b4_clamp_built(built, kPos, kBlk);
            for (int32_t b = built; b < n_full; ++b) aidx::build_block_summary_i4(p, kPos, b, kBlk, v[static_cast<size_t>(b)], false);
            built = n_full;
            if (exp > n_full) {
                v[static_cast<size_t>(n_full)].valid_count = static_cast<uint32_t>(kPos - n_full * kBlk);
                v[static_cast<size_t>(n_full)].flags = aidx::kFlagMutableTail;
            }
            std::vector<int32_t> ids(kTopK, -1);
            const int32_t cnt = ix.query_topk_single_layer(
                c.q.data() + static_cast<size_t>(s) * aidx::kNumHeads * aidx::kHeadDim,
                c.iw.data() + static_cast<size_t>(s) * aidx::kNumHeads,
                p, v.data(), kPos, exp, kTopK, ids.data(), nullptr, nullptr,
                aidx::ScoreMode::ExactF32, true, false);
            ids.resize(static_cast<size_t>(std::max(0, cnt)));
            res[static_cast<size_t>(s)] = ids;
        }
        return res;
    }
};

std::set<int32_t> brute_topk(const Content& c, int s, int k) {
    aidx::PreparedQuery pq;
    aidx::prepare_query(c.q.data() + static_cast<size_t>(s) * aidx::kNumHeads * aidx::kHeadDim,
                        c.iw.data() + static_cast<size_t>(s) * aidx::kNumHeads, pq);
    const uint8_t* base = c.slot[static_cast<size_t>(s)].data();
    std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(kPos));
    for (int r = 0; r < kPos; ++r) sc[static_cast<size_t>(r)] = {aidx::score_row_exact_avx512(pq, base + static_cast<size_t>(r) * kRb), r};
    std::partial_sort(sc.begin(), sc.begin() + k, sc.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    std::set<int32_t> out;
    for (int i = 0; i < k; ++i) out.insert(sc[static_cast<size_t>(i)].second);
    return out;
}

struct Snapshot {   // slot0-visible solo-derived state at the start of Suffix(slot0)
    int32_t cpu_idx_built, sid_gpu_built, sid64_built;
    float sid64_warm_tau;
    int idx_bounce_valid;
    size_t registry_cpu_entries;
    int32_t registry_n_built;
    size_t hot_solo_bytes_slot0;       // slot0 partition rows [256, 32768) equal to solo bytes after spill
    size_t hot_nonzero_bytes_slots123; // slots 1..3 partitions rows [256, 32768) non-zero after spill
};

size_t count_equal(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) k += (a[i] == b[i] && a[i] != 0) ? 1 : 0;
    return k;
}
size_t count_nonzero(const uint8_t* a, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) k += a[i] != 0 ? 1 : 0;
    return k;
}

struct RunResult {
    Snapshot snap{};
    int sid_gpu_stale_blocks = 0;
    int32_t sid64_first_build_from = 0;
    bool bounce_trusted = false;
    std::vector<std::vector<int32_t>> topk;
    std::vector<std::vector<uint8_t>> pool_rows;   // per slot [0, kPos)
    std::vector<int32_t> w115_built;
};

RunResult run(const Content& c, bool with_solo, RearmKind kind, aidx::Avx512SidIndexer& ix, bool* preserve_out) {
    auto eng = std::make_unique<MockEngine>();
    RunResult r;
    if (with_solo) {
        eng->run_solo(c);
        const bool preserve = eng->reset_sequence_live();
        if (preserve_out) *preserve_out = preserve;
        eng->rearm(kind);
    }
    eng->cohort_root_fork_spill(c);
    const size_t span = static_cast<size_t>(kSlotHotCap - kRoot) * kRb;
    r.snap.cpu_idx_built = eng->cpu_idx_built;
    r.snap.sid_gpu_built = eng->sid_gpu_built;
    r.snap.sid64_built = eng->sid64_built;
    r.snap.sid64_warm_tau = eng->sid64_warm_tau;
    r.snap.idx_bounce_valid = eng->idx_bounce_valid;
    r.snap.registry_cpu_entries = eng->registry_entries_for_cpu_base();
    r.snap.registry_n_built = eng->registry_n_built_for_cpu_base();
    r.snap.hot_solo_bytes_slot0 = count_equal(eng->slot_rows(0) + static_cast<size_t>(kRoot) * kRb,
                                              c.solo.data() + static_cast<size_t>(kRoot) * kRb, span);
    r.snap.hot_nonzero_bytes_slots123 = 0;
    for (int s = 1; s < kSlots; ++s)
        r.snap.hot_nonzero_bytes_slots123 += count_nonzero(eng->slot_rows(s) + static_cast<size_t>(kRoot) * kRb, span);
    // Suffix(slot0) starts at past_len = 256: the offset-0 readers run here.
    r.sid64_first_build_from = eng->sid64_reader_slot0_first_build(kRoot);
    r.bounce_trusted = eng->idx_bounce_reader_trusts(kRoot);
    eng->cohort_suffix(c);
    r.sid_gpu_stale_blocks = eng->sid_gpu_reader_slot0(kPos);
    r.topk = eng->w115_decode(ix, c);
    r.w115_built = eng->w115_built;
    for (int s = 0; s < kSlots; ++s)
        r.pool_rows.emplace_back(eng->slot_rows(s), eng->slot_rows(s) + static_cast<size_t>(kPos) * kRb);
    // Purge this engine's registry entries before its arrays are freed (the engine does the same on reset).
    {
        std::lock_guard<std::mutex> lk(aidx::super_detail::registry_mutex());
        (void)w119a::purge_registry_bases(aidx::super_detail::registry(), eng->summary_bases());
    }
    return r;
}

} // namespace

int main() {
    std::printf("[w119a] building content: solo=%d rows, 4 x %d rows, needle rows ~%d\n", kSoloRows, kPos, needle_row(0));
    const Content c = make_content();
    aidx::Avx512SidIndexer ix(4, kBlk, w115::b4_blocks_per_slot(kStride, kBlk), kTopK, false);

    // (0) policy header invariants
    {
        w119a::ResetPreserveInput in{};
        in.hot_vram_tier_spilled = true; in.prefix_cow_spilled_reuse_enabled = true;
        in.pageable_8m_runtime_active = true; in.has_kv_pageable = true; in.has_idx_pageable = true;
        in.cur_pos = kSoloRows;
        check(w119a::reset_preserves_spilled_state(in), "policy: live solo 432K reset takes cow_preserve_spilled");
        in.prefix_cow_spilled_reuse_enabled = false;
        check(!w119a::reset_preserves_spilled_state(in), "policy: COW_SPILLED_REUSE=0 -> full reset");
        const auto p = w119a::plan_rearm_scrub(true, true, false);
        check(p.sid_block_summaries && p.superblock_registry && p.w115_built && p.zero_hot_idx, "policy: rearm scrubs all");
        const auto pc = w119a::plan_rearm_scrub(true, true, true);
        check(!pc.zero_hot_idx && pc.sid_block_summaries, "policy: no device memset while capturing");
        check(!w119a::plan_rearm_scrub(false, true, false).sid_block_summaries, "policy: no rearm -> no scrub");
    }

    bool preserve_legacy = false, preserve_fixed = false;
    const RunResult fresh = run(c, /*with_solo=*/false, RearmKind::Fixed, ix, nullptr);
    const RunResult legacy = run(c, /*with_solo=*/true, RearmKind::Legacy, ix, &preserve_legacy);
    const RunResult fixed = run(c, /*with_solo=*/true, RearmKind::Fixed, ix, &preserve_fixed);

    std::printf("[w119a] (a) reset_sequence preserve branch: legacy=%d fixed=%d\n", preserve_legacy, preserve_fixed);
    check(preserve_legacy && preserve_fixed, "(a) live inputs -> cow_preserve_spilled (summaries NOT purged by reset)");

    auto dump = [](const char* n, const RunResult& r) {
        std::printf("[w119a] %-6s cpu_built=%d sid_gpu_built=%d sid64_built=%d warm_tau=%.2f bounce=%d reg_entries=%zu reg_n_built=%d "
                    "solo_bytes_in_slot0[256,32768)=%zu nonzero_slots123=%zu | sid_gpu_stale_blocks=%d sid64_from=%d bounce_trusted=%d\n",
                    n, r.snap.cpu_idx_built, r.snap.sid_gpu_built, r.snap.sid64_built, r.snap.sid64_warm_tau,
                    r.snap.idx_bounce_valid, r.snap.registry_cpu_entries, r.snap.registry_n_built,
                    r.snap.hot_solo_bytes_slot0, r.snap.hot_nonzero_bytes_slots123,
                    r.sid_gpu_stale_blocks, r.sid64_first_build_from, r.bounce_trusted ? 1 : 0);
    };
    dump("fresh", fresh);
    dump("legacy", legacy);
    dump("fixed", fixed);

    // (b) LEGACY leaks solo state into slot0's offset-0 caches.
    check(legacy.snap.sid_gpu_built == kSoloRows / kSidGpuBlk, "(b) legacy: sid_gpu_built_blocks_ = solo value");
    check(legacy.snap.sid64_built == kSoloRows / kSid64Blk && legacy.snap.sid64_warm_tau > 0.0f, "(b) legacy: sid64 built + warm tau = solo");
    check(legacy.snap.idx_bounce_valid == kSoloRows, "(b) legacy: idx bounce watermark = solo rows");
    check(legacy.snap.registry_cpu_entries == 1 && legacy.snap.registry_n_built > 0, "(b) legacy: superblock registry keeps solo entry for slot0 base");
    check(legacy.snap.hot_solo_bytes_slot0 > 0, "(b) legacy: P1-C hot-alias solo bytes copied into slot0 partition by multi-slot spill");
    check(legacy.sid_gpu_stale_blocks > 0, "(b) legacy: Wire-B/SID-prune reader scores slot0 with SOLO block summaries");
    std::printf("[w119a] (b) legacy slot0 blocks described by the SOLO document: %d of %d\n",
                legacy.sid_gpu_stale_blocks, (kPos - 1) / kSidGpuBlk + 1);

    // (c) FIXED == fresh boot for every solo-derived field.
    check(fixed.snap.cpu_idx_built == fresh.snap.cpu_idx_built, "(c) fixed: cpu_idx_built == fresh");
    check(fixed.snap.sid_gpu_built == fresh.snap.sid_gpu_built && fixed.snap.sid_gpu_built == 0, "(c) fixed: sid_gpu_built == fresh == 0");
    check(fixed.snap.sid64_built == 0 && fixed.snap.sid64_warm_tau == 0.0f, "(c) fixed: sid64 == fresh");
    check(fixed.snap.idx_bounce_valid == 0, "(c) fixed: idx bounce watermark == fresh");
    check(fixed.snap.registry_cpu_entries == fresh.snap.registry_cpu_entries && fixed.snap.registry_cpu_entries == 0, "(c) fixed: no stale registry entry");
    check(fixed.snap.hot_solo_bytes_slot0 == 0 && fixed.snap.hot_nonzero_bytes_slots123 == fresh.snap.hot_nonzero_bytes_slots123,
          "(c) fixed: hot idx tier carries no solo bytes (== fresh)");
    check(fixed.sid_gpu_stale_blocks == 0 && fresh.sid_gpu_stale_blocks == 0, "(c) fixed: Wire-B/SID-prune reader sees only slot0 summaries");

    // (d) 4/4 isolation: fixed == fresh for every slot, decode top-k == brute force.
    int clean = 0;
    for (int s = 0; s < kSlots; ++s) {
        const bool rows_eq = fixed.pool_rows[static_cast<size_t>(s)] == fresh.pool_rows[static_cast<size_t>(s)];
        const bool rows_ok = std::memcmp(fixed.pool_rows[static_cast<size_t>(s)].data(), c.slot[static_cast<size_t>(s)].data(),
                                         static_cast<size_t>(kPos) * kRb) == 0;
        const auto ref = brute_topk(c, s, kTopK);
        const std::set<int32_t> got_f(fixed.topk[static_cast<size_t>(s)].begin(), fixed.topk[static_cast<size_t>(s)].end());
        const std::set<int32_t> got_0(fresh.topk[static_cast<size_t>(s)].begin(), fresh.topk[static_cast<size_t>(s)].end());
        const bool needle = got_f.count(needle_row(s)) == 1;
        const bool ok = rows_eq && rows_ok && got_f == ref && got_0 == ref && needle &&
                        fixed.w115_built[static_cast<size_t>(s)] == fresh.w115_built[static_cast<size_t>(s)];
        clean += ok ? 1 : 0;
        check(ok, "(d) fixed slot == fresh slot (rows, W115 built, top-k == brute force, needle)");
    }
    std::printf("[w119a] (d) fixed clean slots: %d/4\n", clean);
    check(clean == 4, "(d) 4/4 clean isolation after fix");

    // (e) honesty: LEGACY W115 decode route is exact too, and slots 1..3 are not offset-0 readers.
    int legacy_exact = 0;
    for (int s = 0; s < kSlots; ++s) {
        const std::set<int32_t> got(legacy.topk[static_cast<size_t>(s)].begin(), legacy.topk[static_cast<size_t>(s)].end());
        legacy_exact += (got == brute_topk(c, s, kTopK)) ? 1 : 0;
    }
    std::printf("[w119a] (e) legacy W115 decode top-k exact: %d/4 (leak does NOT act through the decode idx route)\n", legacy_exact);
    check(legacy_exact == 4, "(e) legacy W115 decode route unaffected (matches W118 finding)");
    check(legacy.bounce_trusted == false && legacy.sid64_first_build_from == 0,
          "(e) self-checking readers (idx bounce, SID64 prefill) heal the stale watermark");

    std::printf("[w119a] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
