// ============================================================================
// Wave-123-E CPU regression test (0 % GPU). Build with
// -std=c++20 -UNDEBUG -Wall -Wextra -Werror -fsanitize=address,undefined.
//
// Astra 6.3 High Rank A + Rank B on d6f3021:
//   Fix A1  NEFON_B4_LOCAL_TOPK_REUSE     -- an idle / structurally unusable Pro VII multi-slot
//           sidecar must not veto the local V4_M2_REUSE_M1_TOPK stash (24 -> 8 PCIe index scans).
//   Fix B1  NEFON_B4_ACTIVE_LEN_SCAN_GRID -- the spilled B=4 stream-index scan must not schedule the
//           192-CTA ceiling for an 8,192-row slot (physical slot_cap 2,097,152 passed as max_seq_cap).
//   Fix A2  /api/stats telemetry keys.
//
// Proves:
//   (1) settings registry: both flags registered, default "0", 0 duplicate names (test_w108_a invariant).
//   (2) b4_packet_will_use_pro7 truth table: M=12 -> false, M=4 below crossover -> false, M=4 above
//       crossover with a connected multi-slot sidecar -> true, sidecar disconnected -> false, every
//       single gate flipped -> false, boundary row_len == crossover (strict >) -> false.
//   (3) NEFON_B4_LOCAL_TOPK_REUSE=0 reproduces the legacy d6f3021 veto expression bit-for-bit for all
//       input combinations; flag ON vetoes iff the RPC would fire.
//   (4) stash contract: exact match passes (hit), changed slot order / row length / last pos / layer /
//       generation / M / prefix / base / slab / mask fails closed (veto_mismatch).
//   (5) grid: slot_cap 2,097,152, topk 2,048: active 8,192 -> <= 8 CTAs (legacy 192), 68,000 ->
//       proportional, 262,144 -> <= 192, flag OFF -> legacy count for every length, buffer bound kept,
//       and the right-sized grid is bit-identical to the legacy grid (exact GPU merge oracle).
//   (6) explicit idx residency flag table.
// ============================================================================

#include "nemochonk_stream_index.hpp"
#include "nemochonk_w123_b4_reuse_and_grid.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string_view>
#include <vector>

namespace w123 = hf::nemochonk::w123;
namespace si  = hf::nemochonk;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    }
}

// Live W108-A dual profile [C]: 4 x 1,550,208 Pro VII slots, hot tier 32,768/slot, native-auto
// crossover 393,216 (E 32506-32535 strict >), physical pageable stride 2,097,152 (Live 145-149 [M]).
constexpr uint32_t kPro7Slots     = 4u;
constexpr uint64_t kPro7Stride    = 1550208ull;
constexpr int      kHotCap        = 32768;
constexpr int      kMinPos        = 393216;
constexpr int      kTopK          = 2048;
constexpr int      kSlotCap       = 2097152;
constexpr size_t   kScoresBuf8MiB  = 8ull << 20;   // d_idx_scores_ at B_K = 65,536 (64 rows x 64K x BF16)
constexpr size_t   kScoresBuf32MiB = 32ull << 20;  // B_K = 262,144: the 192 ceiling binds for every m_now

w123::B4Pro7RouteInput ready_input(int M, const int32_t* slots, const int32_t* lens) {
    w123::B4Pro7RouteInput in{};
    in.multi_slot_active    = true;
    in.pkt_valid            = true;
    in.sparse_mode          = true;
    in.pageable_ptrs_ok     = true;
    in.residency_ok         = true;
    in.mode_ok              = true;
    in.layer_ok             = true;
    in.dev_ptrs_ok          = true;
    in.M                    = M;
    in.slot_phys_stride     = static_cast<uint64_t>(kSlotCap);
    in.gdp_slots            = slots;
    in.row_lens             = lens;
    in.n_rows               = M;
    in.dsa_topk             = kTopK;
    in.slot_hot_vram_cap    = kHotCap;
    in.pro7_min_pos         = kMinPos;
    in.pro7_num_slots       = kPro7Slots;
    in.pro7_slot_stride     = kPro7Stride;
    in.hot_vram_tier_active = true;
    return in;
}

bool pairs_equal(const std::vector<si::ScorePair>& a, const std::vector<si::ScorePair>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].key != b[i].key || a[i].idx != b[i].idx) return false;
    }
    return true;
}
// ---------------------------------------------------------------------------
// (1) settings registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    std::printf("[1] settings registry\n");
    const auto& specs = hf::settings::registry();
    std::set<std::string_view> seen;
    int n_local = 0, n_grid = 0;
    for (const auto& s : specs) {
        const std::string_view nm(s.name ? s.name : "");
        const std::string_view dv(s.default_value ? s.default_value : "");
        check(seen.insert(nm).second, "0 duplicate setting names (test_w108_a invariant)");
        if (nm == "NEFON_B4_LOCAL_TOPK_REUSE") {
            ++n_local;
            check(dv == "0", "NEFON_B4_LOCAL_TOPK_REUSE default 0");
        } else if (nm == "NEFON_B4_ACTIVE_LEN_SCAN_GRID") {
            ++n_grid;
            check(dv == "0", "NEFON_B4_ACTIVE_LEN_SCAN_GRID default 0");
        }
    }
    check(n_local == 1 && n_grid == 1, "both W123-E flags registered exactly once");
}

// ---------------------------------------------------------------------------
// (2) b4_packet_will_use_pro7 truth table
// ---------------------------------------------------------------------------
void test_pro7_route_truth_table() {
    std::printf("[2] b4_packet_will_use_pro7 truth table\n");
    const std::vector<int32_t> s4{0, 1, 2, 3};
    const std::vector<int32_t> long4{kMinPos + 1, kMinPos + 1, kMinPos + 1, kMinPos + 1};
    const std::vector<int32_t> short4{8192, 8192, 8192, 8192};

    // M=12 (full B=4, K=2): can never use the sidecar (kMaxPro7Slots = 4).
    {
        std::vector<int32_t> s12(12), l12(12, kMinPos + 1);
        for (int i = 0; i < 12; ++i) s12[static_cast<size_t>(i)] = i & 3;
        auto in = ready_input(12, s12.data(), l12.data());
        check(!w123::b4_packet_will_use_pro7(in), "M=12 above crossover -> false (RPC refuses M > 4)");
        check(hf::pro7_sidecar::kMaxPro7Slots == 4u, "kMaxPro7Slots is 4 [C]");
    }
    // M=4, every slot below the crossover -> false (no row routes to Pro7Hbm2).
    {
        auto in = ready_input(4, s4.data(), short4.data());
        check(!w123::b4_packet_will_use_pro7(in), "M=4 below crossover -> false");
    }
    // M=4 above the crossover, connected multi-slot -> true.
    {
        auto in = ready_input(4, s4.data(), long4.data());
        check(w123::b4_packet_will_use_pro7(in), "M=4 above crossover + connected multi-slot -> true");
    }
    // Mixed: one row above, three below -> true (any_spilled).
    {
        const std::vector<int32_t> mixed{kMinPos + 7, 100, 100, 100};
        auto in = ready_input(4, s4.data(), mixed.data());
        check(w123::b4_packet_will_use_pro7(in), "one spilled row -> true (any_spilled)");
    }
    // Sidecar disconnected -> false even with long rows.
    {
        auto in = ready_input(4, s4.data(), long4.data());
        in.multi_slot_active = false;
        check(!w123::b4_packet_will_use_pro7(in), "sidecar disconnected -> false");
    }
    // Strict crossover (E 32532 `row_len > gate`): row_len == min_pos -> false; min_pos + 1 -> true.
    {
        const std::vector<int32_t> at{kMinPos, 100, 100, 100};
        auto in = ready_input(4, s4.data(), at.data());
        check(!w123::b4_packet_will_use_pro7(in), "row_len == crossover -> false (strict >)");
    }
    {
        const std::vector<int32_t> above{kMinPos + 1, 100, 100, 100};
        auto in = ready_input(4, s4.data(), above.data());
        check(w123::b4_packet_will_use_pro7(in), "row_len == crossover + 1 -> true");
    }
    // Hot-VRAM tier: row_len <= slot_hot_vram_cap routes LocalHotVram -> false even if "pro7 ready".
    {
        const std::vector<int32_t> s2{0, 1};
        const std::vector<int32_t> hot{kHotCap, kHotCap - 1};
        auto in = ready_input(2, s2.data(), hot.data());
        in.pro7_min_pos = 0;  // force gate = max(hot_cap, topk) path
        check(!w123::b4_packet_will_use_pro7(in), "rows inside hot tier -> false (LocalHotVram)");
    }
    // dsa_topk is clamped exactly like the RPC (clamp(cfg_.dsa_topk, 1, kMaxTopK)) and the
    // no-tier gate is max(slot_hot_vram_cap, dsa_topk).
    {
        const std::vector<int32_t> s2{0, 1};
        const std::vector<int32_t> just_above{kTopK + 1, 1};
        const std::vector<int32_t> at_topk{kTopK, 1};
        auto in = ready_input(2, s2.data(), just_above.data());
        in.hot_vram_tier_active = false;
        in.pro7_min_pos = 0;
        in.slot_hot_vram_cap = 0;               // gate = dsa_topk = 2,048
        check(w123::b4_packet_will_use_pro7(in), "no tier: row_len = topk + 1 > gate(topk) -> true");
        in.row_lens = at_topk.data();
        check(!w123::b4_packet_will_use_pro7(in), "no tier: row_len == topk -> false (strict >)");
        in.row_lens = just_above.data();
        in.dsa_topk = 99999;                    // clamped to kMaxTopK (4,096)
        check(!w123::b4_packet_will_use_pro7(in), "dsa_topk clamped to kMaxTopK: 2,049 !> 4,096 -> false");
        in.dsa_topk = 0;                        // clamped to 1
        check(w123::b4_packet_will_use_pro7(in), "dsa_topk clamped to 1: 2,049 > 1 -> true");
        in.dsa_topk = kTopK;
    }
    // Every single gate flipped -> false.
    {
        auto base = ready_input(4, s4.data(), long4.data());
        check(w123::b4_packet_will_use_pro7(base), "baseline true before gate flips");
        struct Flip { const char* name; void (*fn)(w123::B4Pro7RouteInput&); };
        const Flip flips[] = {
            {"multi_slot_active",       [](w123::B4Pro7RouteInput& i) { i.multi_slot_active = false; }},
            {"pkt_valid",               [](w123::B4Pro7RouteInput& i) { i.pkt_valid = false; }},
            {"sparse_mode",             [](w123::B4Pro7RouteInput& i) { i.sparse_mode = false; }},
            {"pageable_ptrs_ok",        [](w123::B4Pro7RouteInput& i) { i.pageable_ptrs_ok = false; }},
            {"residency_ok",            [](w123::B4Pro7RouteInput& i) { i.residency_ok = false; }},
            {"mode_ok",                 [](w123::B4Pro7RouteInput& i) { i.mode_ok = false; }},
            {"layer_ok",                [](w123::B4Pro7RouteInput& i) { i.layer_ok = false; }},
            {"dev_ptrs_ok",             [](w123::B4Pro7RouteInput& i) { i.dev_ptrs_ok = false; }},
            {"M=5",                     [](w123::B4Pro7RouteInput& i) { i.M = 5; i.n_rows = 5; }},
            {"M=0",                     [](w123::B4Pro7RouteInput& i) { i.M = 0; }},
            {"slot_phys_stride=0",      [](w123::B4Pro7RouteInput& i) { i.slot_phys_stride = 0; }},
            {"gdp_slots=null",          [](w123::B4Pro7RouteInput& i) { i.gdp_slots = nullptr; }},
            {"row_lens=null",           [](w123::B4Pro7RouteInput& i) { i.row_lens = nullptr; }},
            {"n_rows<M",                [](w123::B4Pro7RouteInput& i) { i.n_rows = 3; }},
            {"pro7_num_slots=0",        [](w123::B4Pro7RouteInput& i) { i.pro7_num_slots = 0; }},
            {"pro7_slot_stride=0",      [](w123::B4Pro7RouteInput& i) { i.pro7_slot_stride = 0; }},
        };
        for (const auto& f : flips) {
            auto in = base;
            f.fn(in);
            check(!w123::b4_packet_will_use_pro7(in), f.name);
        }
    }
    // Per-row packet guards (E 32513-32520): slot out of range / negative row_len / row_len > stride.
    {
        auto in = ready_input(4, s4.data(), long4.data());
        in.pro7_num_slots = 3;  // slot 3 out of range
        check(!w123::b4_packet_will_use_pro7(in), "slot >= pro7_num_slots -> false");
        in = ready_input(4, s4.data(), long4.data());
        in.pro7_slot_stride = kMinPos;  // row_len > pro7_stride
        check(!w123::b4_packet_will_use_pro7(in), "row_len > pro7_stride -> false");
        const std::vector<int32_t> bad{0, 1, 2, -1};
        in = ready_input(4, bad.data(), long4.data());
        check(!w123::b4_packet_will_use_pro7(in), "negative slot id -> false");
        const std::vector<int32_t> zero{0, 1, 2, 0};
        in = ready_input(4, s4.data(), zero.data());
        check(!w123::b4_packet_will_use_pro7(in), "row_len == 0 -> false");
        const std::vector<int32_t> neglen{0, 1, 2, -5};
        in = ready_input(4, s4.data(), neglen.data());
        check(!w123::b4_packet_will_use_pro7(in), "negative row_len -> false");
    }
}

// ---------------------------------------------------------------------------
// (3) legacy veto bit-for-bit
// ---------------------------------------------------------------------------
void test_legacy_veto_bit_for_bit() {
    std::printf("[3] legacy veto bit-for-bit (NEFON_B4_LOCAL_TOPK_REUSE=0)\n");
    // Legacy E:42790: (d_batch_pkt == nullptr || !pro7_b4_multi_slot_active()).
    // New:            (d_batch_pkt == nullptr || !b4_reuse_veto_pro7(flag, msa, route)).
    for (int pkt = 0; pkt < 2; ++pkt) {
        for (int msa = 0; msa < 2; ++msa) {
            for (int route = 0; route < 2; ++route) {
                for (int flag = 0; flag < 2; ++flag) {
                    const bool d_batch_pkt = pkt != 0;
                    const bool legacy_allow = (d_batch_pkt ? false : true) || (msa == 0);
                    const bool veto = w123::b4_reuse_veto_pro7(flag != 0, msa != 0, route != 0);
                    const bool new_allow = (!d_batch_pkt) || (!veto);
                    if (flag == 0) {
                        check(new_allow == legacy_allow, "flag OFF: new expression == legacy for all inputs");
                    } else {
                        const bool expect_allow = (!d_batch_pkt) || (route == 0);
                        check(new_allow == expect_allow, "flag ON: veto iff the RPC would fire");
                        if (route != 0) check(veto, "flag ON + RPC fires -> veto (fresh queries for the sidecar)");
                        if (route == 0 && msa != 0) check(!veto, "flag ON + idle sidecar -> no veto (the 24 -> 8 fix)");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (4) stash contract
// ---------------------------------------------------------------------------
void test_stash_contract() {
    std::printf("[4] stash contract\n");
    w123::B4TopkStashRecord rec{};
    std::vector<int32_t> slots{0, 1, 2, 3};
    std::vector<int32_t> bases{0, kSlotCap, 2 * kSlotCap, 3 * kSlotCap};
    std::vector<int32_t> lens{68285, 68285, 68285, 68285};
    std::vector<int32_t> last{68284, 68284, 68284, 68284};
    std::vector<int32_t> pfx{0, 0, 0, 0};
    w123::B4PktRows rows{slots.data(), bases.data(), lens.data(), last.data(), pfx.data()};
    constexpr uint64_t kSeq = 12345ull;
    check(w123::b4_stash_record_capture(rec, rows, 4, /*slab_mode=*/1u, kSeq, /*qo=*/3, false, false),
          "capture ok");
    check(rec.valid, "record valid after capture");
    // Exact match -> hit.
    int hits = 0, mism = 0;
    if (w123::b4_stash_record_matches(rec, rows, 4, 1u, kSeq, 3, false, false)) ++hits; else ++mism;
    check(hits == 1 && mism == 0, "exact match passes (hits++)");
    check(w123::b4_classify_reuse(/*reuse_here=*/true, false, true) == w123::B4ReuseDecision::Hit,
          "classify: hit");
    // Row-order / slot permutation.
    {
        auto s2 = slots; std::swap(s2[0], s2[1]);
        w123::B4PktRows r2{s2.data(), bases.data(), lens.data(), last.data(), pfx.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed slot order -> mismatch");
    }
    // Each single-field mutation fails closed.
    {
        auto l2 = lens; l2[2] += 1;
        w123::B4PktRows r2{slots.data(), bases.data(), l2.data(), last.data(), pfx.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed row length -> mismatch");
    }
    {
        auto p2 = last; p2[3] -= 1;
        w123::B4PktRows r2{slots.data(), bases.data(), lens.data(), p2.data(), pfx.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed row_last_pos (visibility) -> mismatch");
    }
    {
        auto b2 = bases; b2[1] += 7;
        w123::B4PktRows r2{slots.data(), b2.data(), lens.data(), last.data(), pfx.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed slot_phys_base -> mismatch");
    }
    {
        auto q2 = pfx; q2[0] = 5;
        w123::B4PktRows r2{slots.data(), bases.data(), lens.data(), last.data(), q2.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed prefix_lens -> mismatch");
    }
    {
        auto s3 = slots; s3[2] = 7;
        w123::B4PktRows r2{s3.data(), bases.data(), lens.data(), last.data(), pfx.data()};
        check(!w123::b4_stash_record_matches(rec, r2, 4, 1u, kSeq, 3, false, false), "changed slot id -> mismatch");
    }
    check(!w123::b4_stash_record_matches(rec, rows, 4, 1u, kSeq, 4, false, false), "changed layer -> mismatch");
    check(!w123::b4_stash_record_matches(rec, rows, 4, 1u, kSeq + 1, 3, false, false), "changed generation -> mismatch");
    check(!w123::b4_stash_record_matches(rec, rows, 3, 1u, kSeq, 3, false, false), "changed M -> mismatch");
    check(!w123::b4_stash_record_matches(rec, rows, 4, 0u, kSeq, 3, false, false), "changed slab mode -> mismatch");
    check(!w123::b4_stash_record_matches(rec, rows, 4, 1u, kSeq, 3, true, false), "span mask armed -> mismatch");
    check(!w123::b4_stash_record_matches(rec, rows, 4, 1u, kSeq, 3, false, true), "tombstone armed -> mismatch");
    check(w123::b4_classify_reuse(false, false, false) == w123::B4ReuseDecision::VetoMismatch, "classify: mismatch");
    check(w123::b4_classify_reuse(false, true, false) == w123::B4ReuseDecision::VetoPro7, "classify: pro7 veto wins");
    // Invalid / never-captured record and null rows fail closed.
    {
        w123::B4TopkStashRecord empty{};
        check(!w123::b4_stash_record_matches(empty, rows, 4, 1u, kSeq, 3, false, false), "never captured -> mismatch");
        w123::B4TopkStashRecord bad{};
        check(!w123::b4_stash_record_capture(bad, rows, w123::kB4StashMaxRows + 1, 1u, kSeq, 3, false, false) && !bad.valid,
              "capture refuses M > kB4StashMaxRows and clears the record");
        w123::B4PktRows nullrows{};
        check(!w123::b4_stash_record_capture(bad, nullrows, 4, 1u, kSeq, 3, false, false) && !bad.valid,
              "capture with null arrays clears the record");
        check(!w123::b4_stash_record_matches(rec, nullrows, 4, 1u, kSeq, 3, false, false), "null rows -> mismatch");
    }
    // Rows beyond M are ignored (stale tail cannot cause a false mismatch or a false match).
    {
        std::vector<int32_t> l2 = lens; l2[3] = 1;  // only first 3 rows matter for M=3
        w123::B4PktRows r3{slots.data(), bases.data(), l2.data(), last.data(), pfx.data()};
        w123::B4TopkStashRecord rec3{};
        check(w123::b4_stash_record_capture(rec3, r3, 3, 1u, kSeq, 3, false, false), "capture M=3");
        check(w123::b4_stash_record_matches(rec3, r3, 3, 1u, kSeq, 3, false, false), "M=3 exact");
        l2[3] = 999;  // row 3 outside M
        check(w123::b4_stash_record_matches(rec3, r3, 3, 1u, kSeq, 3, false, false), "row outside M ignored");
    }
}

// ---------------------------------------------------------------------------
// (5) stream-index grid sizing + bit-exactness
// ---------------------------------------------------------------------------
int legacy_partitions(int m_now, size_t buf) {
    return si::compute_stream_decode_partitions(buf, m_now, kTopK, si::kStreamIndexMaxDecodeP,
                                                static_cast<size_t>(kSlotCap));
}
int new_partitions(int scan_len, int m_now, size_t buf, bool enabled) {
    w123::B4ActiveLenGridInput in{};
    in.enabled = enabled; in.scan_len = scan_len; in.slot_cap = kSlotCap; in.topk = kTopK;
    in.scores_buf_bytes = buf; in.m_now = m_now;
    return w123::b4_active_len_partitions(in);
}

void test_grid_sizing() {
    std::printf("[5] stream-index active-length grid\n");
    check(si::kStreamIndexMaxDecodeP == 192, "partition ceiling is 192 [C]");
    // Legacy: physical slot_cap 2,097,152 / 2,048 = 1,024 >= 192 -> the 192 ceiling for ANY live length
    // whenever the score buffer allows 192 * (M+1) * topk * 8 B (12 MiB at m_now = 3).
    constexpr size_t kBuf = kScoresBuf32MiB;
    const int leg = legacy_partitions(3, kBuf);
    check(leg == 192, "legacy grid = 192 CTAs at slot_cap 2,097,152 (Astra: 192 for an 8,192-token slot)");
    // 8,192-token slot: <= 8 CTAs (Astra: length-based cap gives 4; we keep a floor of 8).
    const int p8k = new_partitions(8192, 3, kBuf, true);
    check(p8k >= 1 && p8k <= 8, "active_len 8,192 -> <= 8 partitions");
    check(p8k == w123::kB4ActiveLenMinPartitions, "active_len 8,192 hits the minimum partition floor (8)");
    // 68,000: proportional (ceil(68,000 / 2,048) = 34).
    const int p68 = new_partitions(68000, 3, kBuf, true);
    check(p68 == 34, "active_len 68,000 -> 34 partitions (proportional)");
    check(p68 > p8k && p68 < leg, "monotone between 8K and legacy");
    // 262,144 (operator ceiling): 128 <= 192.
    const int p262 = new_partitions(262144, 3, kBuf, true);
    check(p262 == 128 && p262 <= 192, "active_len 262,144 -> 128 (<= 192)");
    // Full stride: clamped to slot_cap -> legacy 192.
    const int pmax = new_partitions(kSlotCap * 2, 3, kBuf, true);  // impossible, must clamp
    check(pmax == leg, "scan_len beyond slot_cap clamps to the legacy count");
    check(new_partitions(kSlotCap, 3, kBuf, true) == leg, "scan_len == slot_cap -> legacy count");
    // Flag OFF preserves the legacy count for every length.
    for (int len : {1, 8192, 68000, 262144, kSlotCap}) {
        check(new_partitions(len, 3, kBuf, false) == legacy_partitions(3, kBuf),
              "flag OFF -> legacy partition count for every length");
    }
    // Buffer pressure (8 MiB score buffer, B_K = 65,536): legacy is buffer-bound at 128 for m_now = 3
    // and 192 for m_now = 1; the active-length grid still lands at the 8-CTA floor for an 8K slot.
    {
        check(legacy_partitions(3, kScoresBuf8MiB) == 128, "8 MiB buffer: legacy m=3 is buffer-bound at 128");
        check(legacy_partitions(1, kScoresBuf8MiB) == 192, "8 MiB buffer: legacy m=1 hits the 192 ceiling");
        check(new_partitions(8192, 3, kScoresBuf8MiB, true) == 8, "8 MiB buffer: 8K slot m=3 -> 8 (128 -> 8)");
        check(new_partitions(8192, 1, kScoresBuf8MiB, true) == 8, "8 MiB buffer: 8K slot m=1 -> 8 (192 -> 8)");
        check(new_partitions(68000, 3, kScoresBuf8MiB, true) == 34, "8 MiB buffer: 68K slot m=3 -> 34 (proportional)");
    }
    // seq_cap contract: flag OFF returns slot_cap verbatim (bit-for-bit argument into the launcher).
    {
        w123::B4ActiveLenGridInput in{};
        in.enabled = false; in.scan_len = 8192; in.slot_cap = kSlotCap; in.topk = kTopK;
        check(w123::b4_active_len_seq_cap(in) == kSlotCap, "flag OFF: max_seq_cap == batch_slot_cap verbatim");
        in.enabled = true;
        check(w123::b4_active_len_seq_cap(in) == 8 * kTopK, "flag ON 8,192: cap lifted to the 8-CTA floor (16,384)");
        check(w123::b4_active_len_seq_cap(in) >= in.scan_len, "cap never below the live scan length (dense fallback exact)");
        in.scan_len = 68000;
        check(w123::b4_active_len_seq_cap(in) == 34 * kTopK && w123::b4_active_len_seq_cap(in) >= 68000,
              "cap rounded up to a topk multiple and >= scan_len");
        in.scan_len = kSlotCap * 2;
        check(w123::b4_active_len_seq_cap(in) == kSlotCap, "cap clamped to slot_cap");
        in.scan_len = 0;
        check(w123::b4_active_len_seq_cap(in) == kSlotCap, "unknown scan_len -> legacy cap (fail-closed to old grid)");
        in.slot_cap = 0; in.scan_len = 8192;
        check(w123::b4_active_len_seq_cap(in) == 0, "slot_cap 0 -> legacy 0 (partitioner returns 0 as before)");
        in.slot_cap = 4096;  // tiny slot cap below the floor
        check(w123::b4_active_len_seq_cap(in) == 4096, "floor never exceeds slot_cap");
    }
    // Buffer bound is still respected: a 1 MiB score buffer caps P below the length-derived value.
    {
        const size_t small = 1ull << 20;
        const int p_small = new_partitions(262144, 3, small, true);
        const int p_buf   = si::compute_stream_decode_partitions(small, 3, kTopK, si::kStreamIndexMaxDecodeP, SIZE_MAX);
        check(p_small == p_buf, "score-buffer bound still caps P (buf wins over length)");
        check(new_partitions(8192, 3, 0, true) == 0, "no score buffer -> 0 partitions (launcher throws as before)");
    }
    // Monotonicity over a sweep of live lengths.
    {
        int prev = 0;
        for (int len = 1;; len = std::min(kSlotCap, len * 2 + 1)) {
            const int p = new_partitions(len, 3, kScoresBuf32MiB, true);
            check(p >= prev && p >= 1 && p <= 192, "monotone non-decreasing, bounded [1, 192]");
            prev = p;
            if (len == kSlotCap) break;
        }
        check(prev == leg, "sweep ends at the legacy 192");
    }
}

// The right-sized grid must be bit-identical to the legacy grid: partitions only split the same
// [0, seq_len) key range and the GPU merge is exact under the strict total order. Use the CPU
// oracle of the exact GPU StreamIndex decode filter+merge (stream_decode_filter_merge_cpu) with
// the i4-fast M<=4 batch cap (512) and compare against the exact global top-K and against P=192.
void test_grid_bit_exact_topk() {
    std::printf("[5b] right-sized grid is bit-identical to the legacy grid\n");
    std::mt19937 rng(20260309u);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float ninf  = -std::numeric_limits<float>::infinity();
    const float pinf  = std::numeric_limits<float>::infinity();
    struct Case { int T; int P; const char* label; };
    const Case cases[] = {
        {8192, 8, "8K slot -> P=8 vs legacy 192"},
        {68000, 34, "68K slot -> P=34 vs legacy 192"},
        {262144, 128, "262K slot -> P=128 vs legacy 192"},
        {4096, 8, "4K slot (floor) vs legacy 192"},
    };
    for (const auto& c : cases) {
        for (int variant = 0; variant < 4; ++variant) {
            std::vector<float> s(static_cast<size_t>(c.T));
            for (int i = 0; i < c.T; ++i) {
                switch (variant) {
                    case 0: s[static_cast<size_t>(i)] = std::uniform_real_distribution<float>(-50.f, 50.f)(rng); break;
                    case 1: s[static_cast<size_t>(i)] = static_cast<float>(i & 7); break;   // massive ties
                    case 2: s[static_cast<size_t>(i)] = (i % 1000 == 0) ? nan_v : ((i % 997 == 0) ? pinf : ((i % 991 == 0) ? ninf : std::uniform_real_distribution<float>(-1.f, 1.f)(rng))); break;
                    default: s[static_cast<size_t>(i)] = std::uniform_real_distribution<float>(-1.f, 1.f)(rng); break;
                }
            }
            std::vector<si::ScorePair> items(s.size());
            for (size_t i = 0; i < s.size(); ++i) items[i] = si::ScorePair{si::f32_to_sortable_u32_host(s[i]), static_cast<int32_t>(i)};
            const auto ref  = si::exact_global_topk_pairs_cpu(items.data(), items.size(), kTopK);
            const auto p192 = si::stream_decode_filter_merge_cpu(s.data(), c.T, kTopK, 192, 512);
            const auto pNew = si::stream_decode_filter_merge_cpu(s.data(), c.T, kTopK, c.P, 512);
            const bool same = (p192.size() == static_cast<size_t>(kTopK)) &&
                              (pNew.size() == static_cast<size_t>(kTopK)) && pairs_equal(p192, pNew);
            check(same, c.label);
            check(pairs_equal(ref, p192), "legacy grid == exact global top-K (oracle sanity)");
        }
    }
}

// ---------------------------------------------------------------------------
// (6) explicit residency flag
// ---------------------------------------------------------------------------
void test_idx_residency_flag() {
    std::printf("[6] explicit idx residency\n");
    check(w123::b4_idx_is_vram(/*idx_native=*/true, /*dsa_idx_is_host=*/true) == 0, "native pinned pool -> host (0)");
    check(w123::b4_idx_is_vram(/*idx_native=*/true, /*dsa_idx_is_host=*/false) == 0, "native pool -> host even if flag lagging (0)");
    check(w123::b4_idx_is_vram(/*idx_native=*/false, /*dsa_idx_is_host=*/true) == 0, "host-flagged pool -> host (0)");
    check(w123::b4_idx_is_vram(/*idx_native=*/false, /*dsa_idx_is_host=*/false) == 1, "arena idx -> VRAM (1)");
    // Every value is an explicit 0/1 (never -1), so the launcher never probes hipPointerGetAttributes.
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int v = w123::b4_idx_is_vram(a != 0, b != 0);
            check(v == 0 || v == 1, "explicit residency is never the probe sentinel (-1)");
        }
}

} // namespace

int main() {
    test_settings_registry();
    test_pro7_route_truth_table();
    test_legacy_veto_bit_for_bit();
    test_stash_contract();
    test_grid_sizing();
    test_grid_bit_exact_topk();
    test_idx_residency_flag();
    std::printf("[W123-E B=4 reuse & idx grid CPU] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
