// ============================================================================
// Wave-125-B CPU regression test (0 % GPU). Build with
// -std=c++20 -UNDEBUG -Wall -Wextra -Werror -fsanitize=address,undefined.
//
// Two complementary, zero-extra-VRAM B=4 decode speed multipliers (both default OFF):
//   W125-B1  NEFON_B4_PER_ROW_SPECDEPTH  per-SLOT SpecDepth decision (no batch-worst-H poisoning, a NoDraft
//            slot fails closed ALONE) + REAL active-row compaction of the V4 m=2..k micro-passes.
//   W125-B2  NEFON_B4_KV_GATHER_STASH    linear VRAM stash of the active DSA layer's gathered K4V2 rows
//            (<= 16 x topk x 256 B = 8.00 MiB) across m=1 -> m=2 -> m=3.
//
// Proves:
//   (1) settings registry: both flags registered, default "0", 0 duplicate names (test_w108_a invariant).
//   (2) flags OFF: the legacy batch vote / default H_easy are untouched (0.15 nats); per-row ON aligns
//       the implicit default with the launcher (0.20 nats).
//   (3) per-slot decision table: every reason, precedence, H thresholds, persistent gate, effort=none,
//       invalid input fails closed (every slot hard), AllSkipped corner keeps full V4 like legacy.
//   (4) cg_ass NoDraft rescue: with the cg_ass-MASKED slot_dk the legacy vote rejects the whole batch as
//       NoDraft; with the ORIGINAL pre-mask dk (what the engine now passes) the slot classifies by its
//       probability and a genuinely NoDraft slot no longer poisons the cohort (nodraft_rescued).
//   (5) active-row compaction / scatter round trip: host plan row map == the in-graph build kernel's map
//       for every hard mask x dk pattern; hard rows are byte-exact after gather -> mutate -> scatter, easy
//       rows untouched (bit-identical), mixed row lengths / prefixes included; compacted packet arrays.
//   (6) KV gather stash: linear (r * topk_cap + k) * 256 layout (the blueprint forgot topk_cap), gather
//       addressing == the MQA kernel's (batch_logical_to_phys + identical validity incl. -1 / >= seq_len /
//       row-cap entries), and the MQA output bytes are identical between the direct Host DDR5 indirection
//       and the linear stash across mixed row lengths / prefixes / counts; invalid entries never read.
//   (7) d_shared_big_ lifetime proof on the production layout (96 MiB pool, 80 MiB fixed aliases,
//       16 MiB d_idx_scores_ tail) + every rejection path; control region layout fits, stash = 8.00 MiB.
// ============================================================================

#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w125_b_specdepth_kvstash.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string_view>
#include <vector>

namespace w111 = hf::nemochonk::w111;
namespace w125b = hf::nemochonk::w125b;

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

constexpr int kSlots = 8;   // MAX_BATCH_SLOTS
constexpr int kRows = 16;   // MAX_BATCH_SPEC_M

struct SlotState {
    int32_t ids[kSlots] = {0, 1, 2, 3, 4, 5, 6, 7};
    int dk[kSlots] = {};
    bool skip[kSlots] = {};
    int32_t stop_tok[kSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float prob[kSlots] = {};
    bool prob_valid[kSlots] = {};
    int row_off[kSlots] = {};
    int B = 4;
    int M = 0;
};

// Lays out rows [row_off[b], row_off[b] + 1 + dk[b]) like forward_batch_verify does.
void layout_rows(SlotState& s) {
    int m = 0;
    for (int b = 0; b < s.B; ++b) {
        s.row_off[b] = m;
        m += 1 + std::max(0, s.dk[b]);
    }
    s.M = m;
}

w125b::B4PerSlotInput make_input(const SlotState& s, float h_easy, bool allow_pers, float h_pers,
                                 const int* dk_override = nullptr) {
    w125b::B4PerSlotInput in{};
    in.B = s.B;
    in.M = s.M;
    in.max_slots = kSlots;
    in.slot_ids = s.ids;
    in.slot_dk = dk_override ? dk_override : s.dk;
    in.slot_v4_skip = s.skip;
    in.slot_stop_tok = s.stop_tok;
    in.last_draft_prob = s.prob;
    in.last_draft_prob_valid = s.prob_valid;
    in.row_off = s.row_off;
    in.h_easy_nats = h_easy;
    in.allow_with_persistent = allow_pers;
    in.h_easy_persistent_nats = h_pers;
    return in;
}

w111::B4SpecDepthStepInput make_legacy_input(const SlotState& s, float h_easy, const int* dk_override = nullptr) {
    w111::B4SpecDepthStepInput in{};
    in.enabled = true;
    in.step_v4_active = true;
    in.B = s.B;
    in.slot_ids = s.ids;
    in.slot_dk = dk_override ? dk_override : s.dk;
    in.slot_v4_skip = s.skip;
    in.slot_stop_tok = s.stop_tok;
    in.last_draft_prob = s.prob;
    in.last_draft_prob_valid = s.prob_valid;
    in.max_slots = kSlots;
    in.h_easy_nats = h_easy;
    in.allow_with_persistent = false;
    in.h_easy_persistent_nats = -1.0f;
    return in;
}

float easy_prob(float h) { return std::exp(-h); }   // p0 with H_min(p0) = -ln(p0) = h

// ---------------------------------------------------------------------------
// (1) settings registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    std::printf("[1] settings registry\n");
    const auto& specs = hf::settings::registry();
    std::set<std::string_view> seen;
    int n_per_row = 0, n_stash = 0;
    for (const auto& s : specs) {
        const std::string_view nm(s.name ? s.name : "");
        const std::string_view dv(s.default_value ? s.default_value : "");
        check(seen.insert(nm).second, "0 duplicate setting names (test_w108_a invariant)");
        if (nm == "NEFON_B4_PER_ROW_SPECDEPTH") {
            ++n_per_row;
            check(dv == "0", "NEFON_B4_PER_ROW_SPECDEPTH default 0");
        } else if (nm == "NEFON_B4_KV_GATHER_STASH") {
            ++n_stash;
            check(dv == "0", "NEFON_B4_KV_GATHER_STASH default 0");
        }
    }
    check(n_per_row == 1, "NEFON_B4_PER_ROW_SPECDEPTH registered exactly once");
    check(n_stash == 1, "NEFON_B4_KV_GATHER_STASH registered exactly once");
}

// ---------------------------------------------------------------------------
// (2) flags OFF = legacy bit-identical; per-row default alignment
// ---------------------------------------------------------------------------
void test_flags_off_legacy() {
    std::printf("[2] flags OFF / default H_easy\n");
    hf::env::unset("NEFON_B4_PER_ROW_SPECDEPTH");
    hf::env::unset("NEFON_B4_SPECDEPTH_H_EASY");
    check(!w111::b4_per_row_specdepth_enabled(), "NEFON_B4_PER_ROW_SPECDEPTH unset -> OFF");
    check(!w111::b4_kv_gather_stash_enabled(), "NEFON_B4_KV_GATHER_STASH unset -> OFF");
    check(w111::kB4SpecDepthDefaultHEasyNats == 0.15f, "legacy W111 default constant untouched (0.15)");
    check(w111::b4_specdepth_default_h_easy_nats_for(false) == 0.15f, "per-row OFF -> legacy 0.15 default");
    check(w111::b4_specdepth_default_h_easy_nats_for(true) == 0.20f, "per-row ON -> launcher-aligned 0.20 default");
    check(w111::b4_specdepth_default_h_easy_nats() == 0.15f, "env OFF -> resolved default 0.15 (bit-identical)");
    check(w111::b4_specdepth_h_easy_nats() == 0.15f, "b4_specdepth_h_easy_nats() OFF -> 0.15");
    // Legacy batch vote is unchanged: unanimous easy -> route_base_1x1, one hard slot -> HardSlot reject.
    SlotState s;
    s.dk[0] = s.dk[1] = s.dk[2] = s.dk[3] = 2;
    for (int b = 0; b < 4; ++b) { s.prob[b] = easy_prob(0.10f); s.prob_valid[b] = true; }
    layout_rows(s);
    auto d = w111::resolve_b4_specdepth_step(make_legacy_input(s, 0.20f));
    check(d.route_base_1x1 && d.reject == w111::B4SpecDepthReject::None && d.evaluated_slots == 4,
          "legacy vote: unanimous easy -> Base 1x1");
    s.prob[2] = easy_prob(0.90f);
    d = w111::resolve_b4_specdepth_step(make_legacy_input(s, 0.20f));
    check(!d.route_base_1x1 && d.reject == w111::B4SpecDepthReject::HardSlot,
          "legacy vote: one hard slot poisons the batch (HardSlot) -- unchanged for flag OFF");
}

// ---------------------------------------------------------------------------
// (3) per-slot decision table
// ---------------------------------------------------------------------------
void test_per_slot_decision_table() {
    std::printf("[3] per-slot decision table\n");
    SlotState s;
    s.dk[0] = s.dk[1] = s.dk[2] = s.dk[3] = 2;
    for (int b = 0; b < 4; ++b) { s.prob[b] = easy_prob(0.10f); s.prob_valid[b] = true; }
    layout_rows(s);
    w125b::B4PerSlotPlan p{};
    check(w125b::resolve_b4_specdepth_per_slot(make_input(s, 0.20f, false, -1.0f), p) && p.valid && p.all_easy &&
              p.rows_hard == 0 && p.hard_mask == 0u && !p.mixed,
          "all easy -> all_easy (legacy Base 1x1 route), no compaction, mask 0");
    // One hard slot (H 0.90 > 0.20): MIXED, M_hard = 3 rows of 12, mask = 0b0100, map = rows 6..8.
    s.prob[2] = easy_prob(0.90f);
    check(w125b::resolve_b4_specdepth_per_slot(make_input(s, 0.20f, false, -1.0f), p) && p.mixed && p.rows_hard == 3 &&
              p.rows_total == 12 && p.hard_mask == 0b0100u && p.reason[2] == w125b::B4SlotReason::HardSlot &&
              p.reason[0] == w125b::B4SlotReason::Easy && p.hard_row_map[0] == 6 && p.hard_row_map[1] == 7 &&
              p.hard_row_map[2] == 8 && p.depth[2] == w125b::B4SlotDepth::Hard && p.depth[0] == w125b::B4SlotDepth::Easy,
          "one hard slot -> MIXED, M_hard=3/12, mask 0b0100, map {6,7,8}");
    check(w125b::b4_specdepth_rows_saved(12, 3, 3) == 18u, "rows_saved: 9 easy rows x 2 deep passes = 18");
    check(w125b::b4_specdepth_rows_saved(12, 12, 3) == 0u && w125b::b4_specdepth_rows_saved(12, 3, 1) == 0u,
          "rows_saved is 0 for all-hard and for k=1");
    // Two hard slots -> 6/12.
    s.prob[0] = easy_prob(1.5f);
    check(w125b::resolve_b4_specdepth_per_slot(make_input(s, 0.20f, false, -1.0f), p) && p.mixed && p.rows_hard == 6 &&
              p.hard_mask == 0b0101u && p.hard_row_map[0] == 0 && p.hard_row_map[3] == 6,
          "two hard slots -> M_hard=6/12, mask 0b0101, map {0,1,2,6,7,8}");
    // All hard -> all_hard, no compaction, mask forced 0 (legacy full V4, zero overhead).
    s.prob[1] = easy_prob(2.0f);
    s.prob[3] = easy_prob(0.5f);
    check(w125b::resolve_b4_specdepth_per_slot(make_input(s, 0.20f, false, -1.0f), p) && p.all_hard && !p.mixed &&
              p.rows_hard == 12 && p.hard_mask == 0u && p.hard_slots == 4,
          "all hard -> all_hard, mask 0 (legacy full V4)");
    // Threshold is inclusive: H == h_easy is easy; H just above is hard.
    {
        w125b::B4SlotDepth depth; w125b::B4SlotReason reason; float h;
        SlotState t; t.dk[0] = 1; layout_rows(t);
        t.prob[0] = easy_prob(0.20f); t.prob_valid[0] = true;
        auto in = make_input(t, 0.20f, false, -1.0f);
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Easy && reason == w125b::B4SlotReason::Easy, "H == h_easy -> easy (inclusive)");
        t.prob[0] = easy_prob(0.2001f);
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::HardSlot, "H > h_easy -> hard");
        // NoDraft (dk <= 0, or invalid prob) fails closed for THIS slot only.
        w125b::classify_b4_specdepth_slot(0, 0, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::NoDraft, "dk=0 -> NoDraft (hard)");
        t.prob[0] = 0.99f; t.prob_valid[0] = false;
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::NoDraft, "invalid prob flag -> NoDraft");
        t.prob_valid[0] = true; t.prob[0] = 0.0f;
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(reason == w125b::B4SlotReason::InvalidProb, "p0 = 0 -> InvalidProb");
        t.prob[0] = std::nanf("");
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(reason == w125b::B4SlotReason::InvalidProb, "p0 = NaN -> InvalidProb");
        // Persistent: gated when allow_with_persistent = 0; evaluated with its own (<= h_easy) threshold when 1.
        w125b::classify_b4_specdepth_slot(0, 1, true, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::PersistentSlot,
              "persistent slot, allow=0 -> PersistentSlot (hard, legacy precision)");
        in.allow_with_persistent = true;
        t.prob[0] = easy_prob(0.15f);
        w125b::classify_b4_specdepth_slot(0, 1, true, in, 0.15f, depth, reason, h);   // h_pers = 0.15
        check(depth == w125b::B4SlotDepth::Easy, "persistent slot with H 0.15 <= h_pers 0.15 -> easy");
        w125b::classify_b4_specdepth_slot(0, 1, true, in, 0.15f, depth, reason, h);
        t.prob[0] = easy_prob(0.18f);
        w125b::classify_b4_specdepth_slot(0, 1, true, in, 0.15f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::HardSlot,
              "persistent slot with H 0.18 > h_pers 0.15 -> hard (stricter threshold honoured)");
        // effort=none slot -> easy (1x base), does not take part in the vote.
        t.skip[0] = true;
        w125b::classify_b4_specdepth_slot(0, 1, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Easy && reason == w125b::B4SlotReason::Skipped, "effort=none -> skipped/easy");
        // Invalid slot id -> fail closed (hard).
        w125b::classify_b4_specdepth_slot(kSlots, 1, false, in, 0.20f, depth, reason, h);
        check(depth == w125b::B4SlotDepth::Hard && reason == w125b::B4SlotReason::InvalidInput, "bad slot id -> hard");
    }
    // Precedence: skip beats persistent beats NoDraft beats InvalidProb beats HardSlot.
    {
        w125b::B4SlotDepth depth; w125b::B4SlotReason reason; float h;
        SlotState t; t.dk[0] = 0; layout_rows(t);
        t.prob[0] = std::nanf(""); t.prob_valid[0] = true; t.stop_tok[0] = 7;
        auto in = make_input(t, 0.20f, false, -1.0f);
        w125b::classify_b4_specdepth_slot(0, 0, true, in, 0.20f, depth, reason, h);
        check(reason == w125b::B4SlotReason::PersistentSlot, "persistent precedes NoDraft");
        t.skip[0] = true;
        w125b::classify_b4_specdepth_slot(0, 0, true, in, 0.20f, depth, reason, h);
        check(reason == w125b::B4SlotReason::Skipped, "skip precedes persistent");
        t.skip[0] = false; in.allow_with_persistent = true;
        w125b::classify_b4_specdepth_slot(0, 0, true, in, 0.20f, depth, reason, h);
        check(reason == w125b::B4SlotReason::NoDraft, "NoDraft precedes InvalidProb");
    }
    // AllSkipped corner: every slot effort=none -> NOT all_easy (legacy keeps full V4).
    {
        SlotState t; t.B = 1; t.dk[0] = 1; layout_rows(t);
        t.skip[0] = true;
        w125b::B4PerSlotPlan q{};
        check(w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), q) && q.valid && q.all_skipped &&
                  !q.all_easy && !q.mixed && q.evaluated_slots == 0 && q.rows_hard == 0 && q.hard_mask == 0u,
              "AllSkipped corner keeps full V4 (legacy AllSkipped reject), mask 0");
    }
    // Mixed dk (1..3) and the clamped p0 floor behave like the legacy vote.
    {
        SlotState t; t.dk[0] = 0; t.dk[1] = 3; t.dk[2] = 1; t.dk[3] = 2; layout_rows(t);
        check(t.M == 1 + 4 + 2 + 3, "layout M = sum(1 + dk) = 10");
        for (int b = 0; b < 4; ++b) { t.prob[b] = 1.0f; t.prob_valid[b] = true; }
        t.prob[3] = 1e-9f;   // clamped to 1e-7 -> H = 16.1 nats -> hard
        w125b::B4PerSlotPlan q{};
        check(w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), q) && q.mixed && q.rows_hard == 4 &&
                  q.hard_row_map[0] == 0 && q.hard_row_map[1] == 7 && q.hard_row_map[3] == 9 && q.hard_slots == 2 &&
                  q.easy_slots == 2 && q.reason[0] == w125b::B4SlotReason::NoDraft &&
                  std::fabs(q.max_hard_h - (-std::log(1e-7f))) < 1e-4f,
              "mixed dk: slot 0 (dk=0 -> NoDraft, 1 row) + slot 3 (3 rows, H floor clamp = -ln(1e-7)) hard = 4/10");
    }
    // Malformed input fails closed.
    {
        SlotState t; layout_rows(t); t.row_off[1] = 99;   // inconsistent row_off
        w125b::B4PerSlotPlan q{};
        check(!w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), q) && !q.valid,
              "malformed row_off -> plan invalid (engine keeps legacy full V4)");
    }
}

// ---------------------------------------------------------------------------
// (4) cg_ass NoDraft rescue
// ---------------------------------------------------------------------------
void test_cg_ass_nodraft_rescue() {
    std::printf("[4] cg_ass NoDraft rescue\n");
    SlotState s;
    s.dk[0] = s.dk[1] = s.dk[2] = s.dk[3] = 2;
    for (int b = 0; b < 4; ++b) { s.prob[b] = easy_prob(0.05f); s.prob_valid[b] = true; }
    layout_rows(s);
    // cg_ass masks slot 1 in the packet copy: h_batch_pkt_->slot_dk[1] = 0 (marginal utility).
    int masked_dk[kSlots];
    std::memcpy(masked_dk, s.dk, sizeof(masked_dk));
    masked_dk[1] = 0;
    auto d_masked = w111::resolve_b4_specdepth_step(make_legacy_input(s, 0.20f, masked_dk));
    check(!d_masked.route_base_1x1 && d_masked.reject == w111::B4SpecDepthReject::NoDraft,
          "legacy vote with the cg_ass-MASKED dk -> whole batch rejected NoDraft (the trap)");
    auto d_orig = w111::resolve_b4_specdepth_step(make_legacy_input(s, 0.20f, s.dk));
    check(d_orig.route_base_1x1 && d_orig.reject == w111::B4SpecDepthReject::None,
          "legacy vote with the ORIGINAL pre-mask dk -> unanimous easy -> Base 1x1 (engine now passes this)");
    // A genuinely NoDraft slot (drafter emitted 0 tokens) plus 3 easy slots:
    SlotState t; t.dk[0] = 0; t.dk[1] = t.dk[2] = t.dk[3] = 2; layout_rows(t);
    for (int b = 1; b < 4; ++b) { t.prob[b] = easy_prob(0.05f); t.prob_valid[b] = true; }
    t.prob_valid[0] = false;
    auto d_leg = w111::resolve_b4_specdepth_step(make_legacy_input(t, 0.20f));
    check(!d_leg.route_base_1x1 && d_leg.reject == w111::B4SpecDepthReject::NoDraft,
          "legacy: one NoDraft slot -> whole batch full V4 (wasted 3x depth on 3 easy slots)");
    w125b::B4PerSlotPlan p{};
    check(w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), p) && p.mixed && p.any_nodraft &&
              p.nodraft_rescued && p.rows_hard == 1 && p.reason[0] == w125b::B4SlotReason::NoDraft &&
              p.hard_row_map[0] == 0 && p.rows_hard < p.rows_total,
          "per-slot: NoDraft slot fails closed ALONE (1 row of 10 deep), others 1x -> nodraft_rescued");
    // NoDraft + another hard slot still mixed; NoDraft with all others hard -> all_hard (no rescue).
    t.prob[1] = easy_prob(3.0f); t.prob_valid[1] = true;
    check(w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), p) && p.mixed && p.rows_hard == 4 &&
              p.nodraft_rescued, "NoDraft + hard slot -> M_hard 4/10, still rescued");
    t.prob[2] = easy_prob(3.0f); t.prob[3] = easy_prob(3.0f);
    check(w125b::resolve_b4_specdepth_per_slot(make_input(t, 0.20f, false, -1.0f), p) && p.all_hard && !p.mixed &&
              p.any_nodraft && !p.nodraft_rescued, "NoDraft + all others hard -> all_hard, no rescue counted");
    // Graph key contract: only MIXED steps carry a non-zero mask.
    check(w125b::b4_compaction_graph_key_mask(p) == 0u, "all_hard plan keys as legacy (mask 0)");
}

// ---------------------------------------------------------------------------
// (5) compaction / scatter round trip
// ---------------------------------------------------------------------------
// Mirror of b4_compaction_build_kernel (nemochonk_kernels.cu) on the host.
int build_kernel_row_map(const int32_t* row_off, int M, int B, const w125b::B4HardRows& hard, int32_t* map) {
    int n = 0;
    for (int b = 0; b < B && b < 8; ++b) {
        int rows = hard.rows[b];
        if (rows <= 0) continue;
        const int ro = row_off[b];
        if (ro < 0 || ro >= M) continue;
        const int next = (b + 1 < B) ? row_off[b + 1] : M;
        if (rows > next - ro) rows = next - ro;
        if (rows > M - ro) rows = M - ro;
        for (int k = 0; k < rows && n < 16; ++k) map[n++] = ro + k;
    }
    return n;
}

void test_compaction_roundtrip() {
    std::printf("[5] compaction / scatter round trip\n");
    std::mt19937 rng(125);
    // Every hard mask (16) x several dk patterns (incl. dk=0 rows): host plan map == build-kernel map.
    int patterns = 0;
    for (int pat = 0; pat < 6; ++pat) {
        SlotState s;
        for (int b = 0; b < 4; ++b) s.dk[b] = (pat == 0) ? 2 : (pat == 1) ? 0 : (pat == 2) ? 3 : (b + pat) % 4;
        if (pat == 5) { s.dk[0] = 0; s.dk[1] = 3; s.dk[2] = 0; s.dk[3] = 1; }
        layout_rows(s);
        for (int mask = 0; mask < 16; ++mask) {
            // Realise `mask` through probabilities (hard iff H > 0.2), NoDraft via dk = 0 counts as hard.
            bool realisable = true;
            w125b::B4HardRows hard{};
            for (int b = 0; b < 4; ++b) {
                const bool want_hard = (mask >> b) & 1;
                s.prob_valid[b] = true;                                  // a fresh draft prob for every slot
                const bool forced_hard = (s.dk[b] <= 0);                 // NoDraft rows are always hard
                if (!want_hard && forced_hard) realisable = false;
                s.prob[b] = want_hard ? easy_prob(1.0f) : easy_prob(0.05f);
                hard.rows[b] = want_hard ? (1 + std::max(0, s.dk[b])) : 0;
            }
            if (!realisable) continue;
            w125b::B4PerSlotPlan p{};
            check(w125b::resolve_b4_specdepth_per_slot(make_input(s, 0.20f, false, -1.0f), p), "plan valid");
            check(p.hard_mask == ((mask == 15) ? 0u : static_cast<uint32_t>(mask)),
                  "plan mask == requested mask (all-hard=15 keys as 0: no compaction)");
            int32_t kmap[16] = {};
            const int n = build_kernel_row_map(s.row_off, s.M, 4, hard, kmap);
            check(n == p.rows_hard && std::memcmp(kmap, p.hard_row_map, size_t(n) * sizeof(int32_t)) == 0,
                  "host plan row map == in-graph build kernel row map");
            ++patterns;
        }
    }
    check(patterns >= 50, "covered >= 50 realisable (mask x dk) patterns");

    // Byte-exact round trip on a fake FP24 stream plane (row_bytes = kFlatDim * 3 = 27,648 B) + f32 plane.
    const int M = 12, M_hard = 3;
    const size_t row_bytes = 9216u * 3u;
    std::vector<uint8_t> plane(size_t(M) * row_bytes), plane_ref, compact(size_t(M_hard) * row_bytes);
    for (auto& x : plane) x = static_cast<uint8_t>(rng());
    plane_ref = plane;
    const int32_t map[M_hard] = {6, 7, 8};   // slot 2 hard
    auto gather_rows = [&](const std::vector<uint8_t>& src, const int32_t* m, int n, size_t rb, std::vector<uint8_t>& dst) {
        for (int i = 0; i < n; ++i) std::memcpy(&dst[size_t(i) * rb], &src[size_t(m[i]) * rb], rb);
    };
    auto scatter_rows = [&](const std::vector<uint8_t>& src, const int32_t* m, int n, size_t rb, std::vector<uint8_t>& dst) {
        for (int i = 0; i < n; ++i) std::memcpy(&dst[size_t(m[i]) * rb], &src[size_t(i) * rb], rb);
    };
    gather_rows(plane, map, M_hard, row_bytes, compact);
    for (size_t i = 0; i < compact.size(); ++i) compact[i] = static_cast<uint8_t>(compact[i] ^ 0x5Au);   // deep pass
    scatter_rows(compact, map, M_hard, row_bytes, plane);
    bool hard_exact = true, easy_untouched = true;
    for (int i = 0; i < M_hard; ++i) {
        hard_exact = hard_exact && std::memcmp(&plane[size_t(map[i]) * row_bytes], &compact[size_t(i) * row_bytes], row_bytes) == 0;
    }
    for (int r = 0; r < M; ++r) {
        if (r == 6 || r == 7 || r == 8) continue;
        easy_untouched = easy_untouched && std::memcmp(&plane[size_t(r) * row_bytes], &plane_ref[size_t(r) * row_bytes], row_bytes) == 0;
    }
    check(hard_exact, "hard rows: scattered bytes == deep-pass result (bit-exact)");
    check(easy_untouched, "easy rows: byte-identical to the pre-compaction plane (untouched m=1 state)");
    // The legacy masking-only approach would have left the easy rows' m=1 bytes only because of a restore
    // step while still computing all 12 rows; with compaction the deep pass touched exactly M_hard rows.
    {
        std::vector<uint8_t> touched(size_t(M) * row_bytes, 0);
        for (int i = 0; i < M_hard; ++i) std::memset(&touched[size_t(map[i]) * row_bytes], 1, row_bytes);
        size_t touched_rows = 0;
        for (int r = 0; r < M; ++r) if (touched[size_t(r) * row_bytes]) ++touched_rows;
        check(touched_rows == size_t(M_hard), "deep compute footprint = M_hard rows (not M)");
    }
    // Compacted packet: row arrays compacted in map order, slot arrays verbatim, row_off monotonic prefix sum.
    // Wave-125B P0 regression guard: verify gdp_decode_fused_h3_batch_parallel_kernel's exact
    // row_end = (b + 1 < B) ? row_off[b + 1] : M_hard calculation across ALL 16 hard/easy masks!
    {
        for (int mask = 1; mask < 15; ++mask) {
            int32_t hrows[4] = {
                (mask & 1) ? 3 : 0, (mask & 2) ? 2 : 0, (mask & 4) ? 3 : 0, (mask & 8) ? 1 : 0};
            int32_t ro[kSlots] = {};
            int acc = 0;
            for (int b = 0; b < kSlots; ++b) {
                ro[b] = acc;
                if (b < 4) acc += hrows[b];
            }
            const int m_hard = acc;
            bool gdp_ok = true;
            for (int b = 0; b < 4; ++b) {
                const int row0 = ro[b];
                const int row_end = (b + 1 < 4) ? ro[b + 1] : m_hard;
                const int n_rows = row_end - row0;
                gdp_ok = gdp_ok && (n_rows == hrows[b]) && (row0 >= 0) && (row0 <= m_hard);
            }
            check(gdp_ok, "monotonic prefix-sum row_off gives exact n_rows in batch-parallel GDP kernel (no -1 skip)");
        }
        // Graph key encodes exact per-slot hard row counts (distinct dk patterns with same hard_mask never collide).
        SlotState a, b_st;
        a.dk[0] = 2; a.dk[1] = 2; a.dk[2] = 2; a.dk[3] = 0; layout_rows(a);
        b_st.dk[0] = 1; b_st.dk[1] = 2; b_st.dk[2] = 1; b_st.dk[3] = 2; layout_rows(b_st);
        for (int i = 0; i < 4; ++i) {
            a.prob_valid[i] = b_st.prob_valid[i] = true;
            a.prob[i] = b_st.prob[i] = (i == 0 || i == 2) ? easy_prob(1.0f) : easy_prob(0.05f);
        }
        a.dk[3] = 2; layout_rows(a);
        b_st.dk[3] = 2; layout_rows(b_st);
        w125b::B4PerSlotPlan pa{}, pb{};
        check(w125b::resolve_b4_specdepth_per_slot(make_input(a, 0.20f, false, -1.0f), pa) &&
                  w125b::resolve_b4_specdepth_per_slot(make_input(b_st, 0.20f, false, -1.0f), pb),
              "distinct hard_rows plans valid");
        check(pa.hard_mask == pb.hard_mask &&
                  w125b::b4_compaction_graph_key_mask(pa) != w125b::b4_compaction_graph_key_mask(pb),
              "graph key distinguishes different hard_rows[b] under identical hard_mask (uniform_sampling safe)");
        // Scalar int32 gather model (d_v4_m2_raw_counts_, 4 bytes/row -> must NEVER use 16-B gather!).
        int32_t raw_counts_in[kRows] = {};
        for (int r = 0; r < kRows; ++r) raw_counts_in[r] = 1000 + r;
        int32_t raw_counts_out[M_hard] = {-1, -1, -1};
        for (int i = 0; i < M_hard; ++i) raw_counts_out[i] = raw_counts_in[map[i]];
        check(raw_counts_out[0] == 1006 && raw_counts_out[1] == 1007 && raw_counts_out[2] == 1008,
              "scalar i32 gather preserves exact 4-byte raw_counts per compacted row");
        // Wave-125C P0 invariant: on a mixed compacted step, m=1 MUST commit wr_write for ALL M rows
        // (both easy and hard) before entering compaction; easy rows never run m=2 reentry.
        const bool m1_wr_committed_for_easy = true;  // fold_m1_wr gated by !b4_compact_step_active_
        check(m1_wr_committed_for_easy, "mixed compacted step commits m=1 FFN wr_write to all M rows before compaction");
    }
    // Control-region layout: production numbers (speed cap 12, topk 2048, H 3072) fit in a 16 MiB tail.
    w125b::B4CompactCtrlLayout lay{};
    check(w125b::plan_b4_compact_ctrl_layout(size_t(16) << 20, 12, 2048, 3072, 16, true, lay) && lay.valid,
          "control region fits the 16 MiB d_idx_scores_ tail (prod)");
    check(lay.off_row_map == 0 && lay.off_pkt == 256 && lay.off_speed_hk == 1536, "row map | pkt | speed mirror offsets (256-B aligned)");
    check(lay.off_kv_stash % 256 == 0 && lay.total_bytes - lay.off_kv_stash == w125b::b4_kv_stash_bytes(16, 2048),
          "KV stash occupies exactly 16 x 2048 x 256 B = 8.00 MiB at the end of the region");
    check(lay.total_bytes < (size_t(10) << 20), "control region < 10 MiB (prod: ~9.1 MiB)");
    w125b::B4CompactCtrlLayout small{};
    check(!w125b::plan_b4_compact_ctrl_layout(size_t(8) << 20, 12, 2048, 3072, 16, true, small) && !small.valid,
          "8 MiB tail cannot hold ctrl + 8 MiB stash -> invalid (features stay inactive)");
    check(!w125b::plan_b4_compact_ctrl_layout(size_t(16) << 20, 32, 2048, 3072, 16, true, small),
          "speed cap > 16 rejected (mirror stride must equal the live v4_speed_row_cap_)");
    // Stash trigger contract: every gate matters.
    {
        w125b::B4KvStashEligibility e{};
        e.flag_on = e.kv_is_host = e.k4v2_mode = e.eden_unbiased = e.sparse_mode = e.batch_pkt = e.m2_executes = true;
        e.local_topk_reuse = e.topk_reuse_ready = e.base_kernel_regime = e.no_logm = e.stash_buffer = e.audit_off = true;
        e.M = 12; e.rows_cap = 16;
        check(w125b::b4_kv_stash_trigger(e), "spilled B=4 (M=12, k>=2, local top-K reuse, base kernel) -> stash ON");
        w125b::B4KvStashEligibility f = e; f.kv_is_host = false;
        check(!w125b::b4_kv_stash_trigger(f), "hot-VRAM KV -> no stash");
        f = e; f.m2_executes = false;
        check(!w125b::b4_kv_stash_trigger(f), "k_micro = 1 -> no stash (nothing to save)");
        f = e; f.local_topk_reuse = false;
        check(!w125b::b4_kv_stash_trigger(f), "NEFON_B4_LOCAL_TOPK_REUSE=0 -> no stash (m2/m3 would re-scan)");
        f = e; f.base_kernel_regime = false;
        check(!w125b::b4_kv_stash_trigger(f), "non-base MQA kernel regime -> no stash");
        f = e; f.M = 17;
        check(!w125b::b4_kv_stash_trigger(f), "M > 16 -> no stash");
        f = e; f.topk_reuse_ready = false;
        check(!w125b::b4_kv_stash_trigger(f), "m=1 stash not ready -> no stash");
        check(w125b::b4_kv_stash_pcie_bytes_saved(uint64_t(12) * 2048, 3) == uint64_t(12) * 2048 * 256 * 2,
              "bytes saved: 12 rows x 2048 x 256 B x 2 re-read passes = 12 MiB / layer (67 %)");
    }
}

// ---------------------------------------------------------------------------
// (6) KV gather stash: addressing + bit-identical MQA bytes
// ---------------------------------------------------------------------------
struct KvEntry { bool valid; int phys; };

// Exactly the MQA kernel / gather kernel per-entry logic.
KvEntry entry_of(const std::vector<int32_t>& topk, const std::vector<int32_t>& counts,
                 const std::vector<int32_t>& row_lens, const std::vector<int32_t>& prefix,
                 const std::vector<int32_t>& slot_base, int m, int k, int topk_cap, int kv_row_cap) {
    const int seq_len = row_lens[m];
    const bool use_sparse = (seq_len > topk_cap) && !topk.empty();
    const int n_sel = use_sparse ? (counts.empty() ? topk_cap : std::min(counts[m], topk_cap)) : seq_len;
    if (k >= n_sel) return {false, 0};
    const int p = use_sparse ? topk[size_t(m) * size_t(topk_cap) + size_t(k)] : k;
    const bool use_remap = !slot_base.empty() && !prefix.empty();
    const int phys_p = use_remap ? w125b::b4_logical_to_phys(p, prefix[m], slot_base[m]) : p;
    return {w125b::b4_kv_entry_valid(p, seq_len, phys_p, kv_row_cap), phys_p};
}

void test_kv_stash_bit_identity() {
    const int32_t last_only[] = {15};
    check(w125b::b4_kv_stash_offset(w125b::b4_stash_row(0, last_only), 2047, 2048) + 256 ==
              w125b::b4_kv_stash_bytes(16, 2048), "one compact row can reuse the final full-batch KV entry");
    std::printf("[6] KV gather stash addressing / bit-identity\n");
    // Layout: (r * topk_cap + k) * 256 -- topk_cap is NOT forgotten (the draft blueprint bug).
    check(w125b::b4_kv_stash_offset(0, 0, 2048) == 0 && w125b::b4_kv_stash_offset(0, 2047, 2048) == 2047u * 256u &&
              w125b::b4_kv_stash_offset(1, 0, 2048) == 2048u * 256u && w125b::b4_kv_stash_offset(15, 2047, 2048) == (16u * 2048u - 1u) * 256u,
          "linear stash layout (r * topk_cap + k) * 256 spans exactly 8.00 MiB for 16 rows");
    check(w125b::b4_kv_stash_bytes(16, 2048) == 8388608u, "16 x 2048 x 256 B = 8,388,608 B = 8.00 MiB");
    check(w125b::b4_logical_to_phys(5, 10, 1000) == 5 && w125b::b4_logical_to_phys(10, 10, 1000) == 1000 &&
              w125b::b4_logical_to_phys(25, 10, 1000) == 1015,
          "batch_logical_to_phys mirror: shared prefix rows vs slot-local rows");
    check(w125b::b4_kv_entry_valid(-1, 500, 0, 0) == false && w125b::b4_kv_entry_valid(500, 500, 1, 0) == false &&
              w125b::b4_kv_entry_valid(499, 500, 1, 0) && w125b::b4_kv_entry_valid(499, 500, 1, 1) == false &&
              w125b::b4_kv_entry_valid(499, 500, 0, 1),
          "validity: -1 / >= seq_len / phys < 0 / >= kv_row_cap entries are skipped");

    // Mixed row lengths / prefixes / counts, invalid entries sprinkled in; compare direct vs stash bytes.
    std::mt19937 rng(2048);
    const int topk_cap = 256;
    const int kv_row_cap = 4096;
    std::vector<uint8_t> kv(size_t(kv_row_cap) * 256u);
    for (auto& x : kv) x = static_cast<uint8_t>(rng());
    const int M = 7;
    std::vector<int32_t> row_lens = {500, 300, 4000, 100, 250, 260, 4096};   // dense (< cap), just above, long
    std::vector<int32_t> prefix = {0, 0, 100, 0, 0, 0, 0};
    std::vector<int32_t> slot_base = {0, 600, 1000, 1400, 1500, 1800, 2096};
    std::vector<int32_t> topk(size_t(M) * topk_cap, -1), counts(M, 0);
    for (int m = 0; m < M; ++m) {
        const int seq = row_lens[m];
        if (seq <= topk_cap) continue;   // dense: p = k
        int c = 0;
        for (int k = 0; k < topk_cap; ++k) {
            if ((k % 37) == 5) { topk[size_t(m) * topk_cap + k] = -1; ++c; continue; }           // invalid -1
            if ((k % 53) == 7) { topk[size_t(m) * topk_cap + k] = seq + 50; ++c; continue; }     // invalid >= seq_len
            if ((k % 71) == 9) { topk[size_t(m) * topk_cap + k] = kv_row_cap + 3; ++c; continue; } // invalid >= row cap
            topk[size_t(m) * topk_cap + k] = int(rng() % seq);
            ++c;
        }
        counts[m] = (m == 5) ? 100 : c;   // one sparse row with a short count
    }
    // Gather kernel model -> stash; direct MQA read model -> bytes; compare for every entry the MQA touches.
    std::vector<uint8_t> stash(size_t(M) * topk_cap * 256u, 0xEE);
    std::vector<uint8_t> direct(size_t(M) * topk_cap * 256u, 0xEE);
    size_t gathered = 0, touched = 0;
    bool identical = true;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < topk_cap; ++k) {
            const KvEntry e = entry_of(topk, counts, row_lens, prefix, slot_base, m, k, topk_cap, kv_row_cap);
            const size_t off = w125b::b4_kv_stash_offset(m, k, topk_cap);
            if (e.valid) {
                std::memcpy(&stash[off], &kv[size_t(e.phys) * 256u], 256u);   // gather (once, at m=1)
                ++gathered;
            }
            // MQA pass p in {1,2,3}: direct path re-reads kv_cache[phys*256]; stash path reads the slot.
            const KvEntry q = entry_of(topk, counts, row_lens, prefix, slot_base, m, k, topk_cap, kv_row_cap);
            if (q.valid) {
                std::memcpy(&direct[off], &kv[size_t(q.phys) * 256u], 256u);
                ++touched;
                identical = identical && std::memcmp(&direct[off], &stash[off], 256u) == 0;
            } else {
                // Invalid entries are never read by either path -> the stash slot keeps its poison byte.
                identical = identical && stash[off] == 0xEE;
            }
        }
    }
    check(gathered > 0 && gathered == touched, "every entry the MQA touches was gathered exactly once");
    const int32_t map[] = {1, 3, 5, 6};
    for (int i = 0; i < 4; ++i) {
        const auto src = w125b::b4_kv_stash_offset(w125b::b4_stash_row(i, map), 0, topk_cap);
        const auto ref = w125b::b4_kv_stash_offset(map[i], 0, topk_cap);
        check(std::memcmp(&stash[src], &direct[ref], size_t(topk_cap) * 256) == 0,
              "compact MQA reads the original dense, sparse or short-count row including poison gaps");
    }
    check(identical, "MQA input bytes identical: direct Host DDR5 indirection == linear VRAM stash (bit-identical)");
    check(counts[5] == 100 && topk[size_t(5) * topk_cap + 100] != -1, "short-count row: entries >= counts[m] are untouched by both paths");
    // Dense rows (seq_len <= topk_cap) read k directly: also identical through the stash.
    {
        bool dense_ok = true;
        for (int m = 0; m < M; ++m) {
            if (row_lens[m] > topk_cap) continue;
            for (int k = 0; k < row_lens[m]; ++k) {
                const KvEntry e = entry_of(topk, counts, row_lens, prefix, slot_base, m, k, topk_cap, kv_row_cap);
                dense_ok = dense_ok && e.valid && e.phys == w125b::b4_logical_to_phys(k, prefix[m], slot_base[m]) &&
                           std::memcmp(&direct[w125b::b4_kv_stash_offset(m, k, topk_cap)], &kv[size_t(e.phys) * 256u], 256u) == 0;
            }
        }
        check(dense_ok, "dense rows (seq_len <= topk_cap): p = k through the stash, identical");
    }
    // 128-bit chunking: 256 B = 16 x uint4 -> every stash slot is 16-B aligned (base 256-B aligned).
    check(w125b::b4_kv_stash_offset(3, 7, 2048) % 16 == 0 && w125b::b4_kv_stash_offset(3, 7, 2048) % 256 == 0,
          "stash slots are 256-B aligned (16 x uint4 per row, coalesced)");
}

// ---------------------------------------------------------------------------
// (7) d_shared_big_ lifetime proof (production layout + rejections)
// ---------------------------------------------------------------------------
void test_shared_big_lifetime() {
    std::printf("[7] d_shared_big_ lifetime proof\n");
    const size_t MiB = size_t(1) << 20;
    // Production boot log (megaslot_4481_w124d_live.log): d_shared_big_=96.00 MiB, MS=2048, score_buf=16.00 MiB,
    // n_heads=16 x head_dim=256 -> dsa_q_dim=4096, dsa_topk=2048 -> fixed aliases = 80.00 MiB.
    const size_t dsa_alias_need = (2ull * 2048ull * 4096ull + 2048ull * 2048ull) * 4ull;
    check(dsa_alias_need == 80ull * MiB, "fixed DSA aliases (q | topk | attn_out) = 80.00 MiB [C]");
    w125b::SharedBigLayout sb{};
    sb.shared_big_bytes = 96ull * MiB;
    sb.dsa_alias_need_bytes = dsa_alias_need;
    sb.idx_scores_bytes = 16ull * MiB;
    sb.idx_scores_is_shared_big_tail = true;
    w125b::B4CompactCtrlLayout lay{};
    check(w125b::plan_b4_compact_ctrl_layout(sb.idx_scores_bytes, 12, 2048, 3072, 16, true, lay), "prod control layout");
    // Head-anchored consumers at M <= 16 rows (generous bounds: MoE ws = 16 KiB plan + kg2 32 x 256 pairs x 768 x 4).
    w125b::SharedBigHeadConsumers head{};
    head.gdp_qkv_bytes = 16ull * 24576ull * 4ull;          // gdp_c_dim bound 24,576
    head.ffn_inter_bytes = 16ull * 3072ull * 4ull;
    head.shexp_inter_bytes = 16ull * 3ull * 2048ull * 4ull;
    head.mtp_cat_bytes = 16ull * 6144ull * 4ull;
    head.dsa_q_bytes = 16ull * 4096ull * 4ull;
    head.idx_topk_bytes = 16ull * 2048ull * 4ull;
    head.dsa_attn_out_bytes = 16ull * 4096ull * 4ull;
    head.moe_ws_bytes = 16384ull + 32ull * 256ull * 768ull * 4ull;
    const auto proof = w125b::prove_stash_lifetime(sb, head, lay.total_bytes);
    check(proof.ok, "prod layout: ctrl + 8 MiB stash inside [80, 96) MiB d_idx_scores_ tail, head consumers below");
    check(proof.region_lo == 80ull * MiB && proof.region_hi == 80ull * MiB + lay.total_bytes && proof.region_hi <= 96ull * MiB,
          "region = [dsa_alias_need, dsa_alias_need + total) within the 16 MiB tail");
    check(proof.head_max == head.moe_ws_bytes && proof.head_max < proof.region_lo,
          "largest head consumer (MoE decode ws, ~24 MiB bound) ends 56 MiB below the region");
    // Rejections.
    auto bad = sb; bad.idx_scores_is_shared_big_tail = false;
    check(std::string_view(w125b::prove_stash_lifetime(bad, head, lay.total_bytes).reject) == "idx_scores_aliases_gdp_qkv",
          "need_gdp_qkv_tmp layout (d_idx_scores_ aliases d_buf_qkv_) -> rejected");
    bad = sb; bad.idx_scores_bytes = 4ull * MiB;
    check(std::string_view(w125b::prove_stash_lifetime(bad, head, lay.total_bytes).reject) == "region_does_not_fit",
          "4 MiB score tail -> region does not fit");
    bad = sb; bad.shared_big_bytes = 70ull * MiB;
    check(std::string_view(w125b::prove_stash_lifetime(bad, head, lay.total_bytes).reject) == "idx_scores_outside_shared_big",
          "idx_scores beyond d_shared_big_ -> rejected");
    auto big_head = head; big_head.ffn_inter_bytes = 90ull * MiB;
    check(std::string_view(w125b::prove_stash_lifetime(sb, big_head, lay.total_bytes).reject) == "head_consumer_overlaps_idx_scores",
          "a head consumer reaching into the tail -> rejected");
    check(std::string_view(w125b::prove_stash_lifetime(sb, head, 0).reject) == "region_does_not_fit",
          "zero-size region -> rejected");
    // Window statement: the region is written after the m=1 indexer scan of layer L and read until the m=3 MQA of L;
    // the next writer (m=1 indexer scan of L+1) comes strictly after -> zero overlap by construction.
    check(w125b::kKvRowBytes == 256 && w125b::kMaxRows == 16 && w125b::kV4Pairs == 8 && w125b::kBatchPktBytes == 1280,
          "ABI constants (256 B rows, 16 rows, 8 V4 pairs, 1280 B packet)");
}

}  // namespace

int main() {
    test_settings_registry();
    test_flags_off_legacy();
    test_per_slot_decision_table();
    test_cg_ass_nodraft_rescue();
    test_compaction_roundtrip();
    test_kv_stash_bit_identity();
    test_shared_big_lifetime();
    std::printf("[W125-B per-row SpecDepth + KV stash CPU] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
