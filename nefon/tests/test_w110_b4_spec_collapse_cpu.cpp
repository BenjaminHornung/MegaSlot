// Wave-110 Track C CPU-only ASan/UBSan/LSan unit test (0% GPU, no HIP).
//
// Reproduces the live aad087c B=4 spec-acceptance collapse (4x_max_slot3a: spec 0.58 vs
// solo 2.44) at the policy level and proves the fix:
//   1. In isolated-DIG per-slot MTP mode the prefill populated the prompt's MTP rows with the
//      SOLO ring layout (q % 8192) -- never inside the slot's slice -- and the runner started
//      every slot at mtp_suffix_len = 0, so draft_mtp_batch scanned ONE context-free row.
//   2. The deferred Hot-VRAM re-arm flag was cleared by the first non-fitting request.
//   3. The solo-bypass coalescer window (1200..1500 us) was shorter than the 4-way arrival stagger.
//   4. Mixed hot-pool-resident :answer cassettes need a per-step adapter choice (one active table).
// plus settings_registry.hpp registration of the three new NEFON_* flags.

#include "nemochonk_batch_mtp_slots.hpp"
#include "nemochonk_engine.hpp" // w78_t3a::dig_mtp_batch_write_slices (pure C++)
#include "nemochonk_generation_policy.hpp" // kDefault/kMaxSoloBypassCoalesceUs aliases
#include "nemochonk_w110_b4_spec_revive.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "nemochonk_auto_route_and_memcards.hpp" // auto_route::parse_int_clamped

namespace {

using namespace hf::nemochonk::batch_mtp_iso;
using namespace hf::nemochonk::w110c;

long g_checks = 0;
long g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// ---------------------------------------------------------------------------
// Simulated MTP KV ring backing: 4 slots x W rows inside an 8192-row cache.
// ---------------------------------------------------------------------------
struct RingSim {
    static constexpr int kW = 2048;
    static constexpr int kSlots = 4;
    static constexpr int kCache = kW * kSlots; // live: mtp_kv_cap_ = 8192

    // row -> (owner slot by logical position, logical position) or (-1, -1) when untouched
    std::array<std::pair<int, int>, kCache> rows{};

    void clear() { rows.fill({-1, -1}); }

    bool in_slice(int slot, int phys) const {
        return phys >= slot * kW && phys < (slot + 1) * kW;
    }

    // Prefill populate of prompt rows q in [q_begin, q_end) for `slot`, honouring the
    // production row convention (row q = MTP(t[q+1], h[q])) and the destination policy.
    void populate(int slot, int q_begin, int q_end, bool redirect) {
        const auto tgt = populate_target(redirect, slot * kW, kW, true, true);
        // Legacy destination: w78_t3a::dig_mtp_batch_write_slices(q, 1, mtp_kv_cap_=8192, sink=0)
        // Fixed destination : base + (q % W)  (the redirect with cap = W).
        for (int q = q_begin; q < q_end; ++q) {
            int phys = -1;
            if (tgt.cap > 0) {
                phys = ring_phys_row(q, tgt.cap, tgt.base);
            } else {
                hf::nemochonk::w78_t3a::DigMtpBatchSlice sl[3];
                const int n = hf::nemochonk::w78_t3a::dig_mtp_batch_write_slices(q, 1, kCache, 0, sl);
                for (int i = 0; i < n; ++i) {
                    for (int r = 0; r < sl[i].len; ++r) phys = sl[i].dst_slot + r;
                }
            }
            if (phys >= 0 && phys < kCache) rows[static_cast<size_t>(phys)] = {slot, q};
        }
    }

    // draft_mtp_batch step-0 for `slot` at logical cursor: BatchMtpDraftCtrl::set_dig_row()
    // writes at base + (cursor % W) and the indexer/MQA scan physical rows
    // [base, base + min(cursor, W - 1)]. Returns (write_phys, scanned, prompt_rows_scanned).
    std::tuple<int, int, int> draft_scan(int slot, int cursor, int prompt_q_end) const {
        const int base = slot * kW;
        const int write = ring_phys_row(cursor, kW, base);
        const int n = draft_scan_rows(cursor, kW);
        int prompt_rows = 0;
        for (int r = 0; r < n; ++r) {
            const auto& cell = rows[static_cast<size_t>(base + r)];
            if (cell.first == slot && cell.second >= 0 && cell.second < prompt_q_end) ++prompt_rows;
        }
        return {write, n, prompt_rows};
    }
};

// ---------------------------------------------------------------------------
// 1. Spec-acceptance collapse: context-free drafting in isolated-DIG B=4
// ---------------------------------------------------------------------------
void test_spec_collapse_root_cause() {
    constexpr int kW = RingSim::kW;
    const int prompts[4] = {15001, 16234, 15300, 14700}; // live Pi requests (15K-17K)
    // Production state manager in the live configuration (isolated DIG ring W=2048, sink=0).
    BatchMtpSlotStateManager mgr;
    BatchMtpSlotStateManager::Config cfg{};
    cfg.max_batch_slots = 4;
    cfg.max_draft_k = 2;
    cfg.mtp_kv_cap = RingSim::kCache;
    cfg.mtp_idx_cap = RingSim::kCache;
    cfg.dig_window = kW;
    cfg.dig_sink = 0;
    cfg.dig_active = true;
    cfg.isolated_mode = true;
    mgr.configure(cfg);
    check(mgr.validate_config(), "isolated DIG config validates");
    check(slot_ring_prefill_active(true, true, mgr.mtp_slice_cap(), true), "ring prefill active in live config");
    check(!slot_ring_prefill_active(true, true, mgr.mtp_slice_cap(), false), "NEFON_B4_MTP_SLOT_RING_PREFILL=0 disables");
    check(!slot_ring_prefill_active(false, true, mgr.mtp_slice_cap(), true), "non-isolated keeps legacy (linear slices)");
    check(!slot_ring_prefill_active(true, false, 0, true), "no DIG window -> legacy");

    // --- DEFECT (aad087c): solo-layout populate (slot-agnostic) + runner cursor 0 ---------
    {
        // Two different slots with the same prompt tail write IDENTICAL physical rows
        // (q % 8192 ignores the slot id), so the four prefills clobber each other's rows and a
        // slot's slice is not a function of its own prompt.
        RingSim a{}, b{};
        a.clear();
        b.clear();
        for (int q = 12951; q <= 14998; ++q) {
            a.populate(1, q, q + 1, false);
            b.populate(3, q, q + 1, false);
        }
        int same_pos = 0, rows = 0;
        for (int r = 0; r < RingSim::kCache; ++r) {
            if (a.rows[static_cast<size_t>(r)].second < 0) continue;
            ++rows;
            if (a.rows[static_cast<size_t>(r)].second == b.rows[static_cast<size_t>(r)].second) ++same_pos;
        }
        check(rows > 0 && same_pos == rows, "defect: legacy populate destination ignores the slot id");
        // ... so the later slot's prefill overwrites the earlier slot's MTP rows.
        for (int q = 12951; q <= 14998; ++q) a.populate(3, q, q + 1, false);
        int owner1_left = 0;
        for (const auto& c : a.rows) if (c.first == 1) ++owner1_left;
        check(owner1_left == 0, "defect: slot 1's prompt MTP rows are clobbered by slot 3's prefill");
        // And the runner started every slot at cursor 0 -> the draft scanned ONE row (its own
        // fresh write), whatever the slice held: a context-free draft head for the whole generation.
        const auto [lw, lscan, lprompt] = a.draft_scan(1, /*legacy cursor*/ 0, 14998);
        (void)lprompt;
        check(lscan == 1, "defect: draft scans exactly 1 MTP row (its own fresh write) at cursor 0");
        check(lw == ring_phys_row(0, kW, 1 * kW), "defect: step-0 write lands on ring row 0 (not the prompt tail)");
    }

    for (int s = 0; s < 4; ++s) {
        const int n = prompts[s];
        const int count = n - 1; // prefill_into_slot(slot, prompt, n - 1)
        const int tail = std::max(0, count - 1 - kW); // dig_mtp_prefill_skip_window tail
        // --- FIX: slot-slice redirect + cursor = count - 1 ------------------------------
        RingSim fixed{};
        fixed.clear();
        for (int q = tail; q <= count - 2; ++q) fixed.populate(s, q, q + 1, /*redirect=*/true);
        const int cursor = post_prefill_mtp_suffix_len(true, n);
        check(cursor == count - 1, "fixed cursor == prefill count - 1 (next write row)");
        // Must agree with the production per-slot state manager's fresh-prompt cursor.
        mgr.reset_slot_for_fresh_prompt(s, count, 0u);
        check(mgr.slot(s).mtp_suffix_len == cursor, "runner cursor == BatchMtpSlotStateManager fresh cursor");
        check(mgr.slot(s).dsa_suffix_len == n - 1, "DSA suffix == prompt_len - 1");
        const auto [fw, fscan, fprompt] = fixed.draft_scan(s, cursor, count - 1);
        check(fscan == kW, "fixed: draft attends the full W-row ring");
        check(fprompt == kW, "fixed: every attended row is a prompt MTP row (tail window)");
        // Draft write row == verify write row for k=0 (same physical slot, same convention).
        check(fw == mgr.mtp_global_phys_slot(s, cursor, 0), "draft write row == state manager physical slot");
        check(fixed.in_slice(s, fw), "write row stays inside the slot slice");
        // The step-0 write evicts exactly the oldest tail row (ring semantics).
        const int oldest = tail;
        check(fw == ring_phys_row(oldest, kW, s * kW), "step-0 write evicts the oldest ring row");
        // A full verify packet for this slot writes rows cursor..cursor+dk inside the slice.
        int32_t sids[1] = {s};
        int32_t dk[1] = {2};
        int32_t suf[1] = {n - 1};
        int32_t msuf[1] = {cursor};
        BatchMtpSlotStateManager::VerifyPlan vp{};
        check(mgr.plan_verify_step(sids, dk, suf, msuf, 0, 1, vp), "verify plan ok at prompt-tail cursor");
        check(vp.all_mtp_fit, "all rows fit the ring (no linear cap)");
        for (int r = 0; r < vp.total_m; ++r) {
            check(fixed.in_slice(s, vp.mtp_write_pos[r]), "verify write row inside slot slice");
            check(vp.mtp_logical_pos[r] == cursor + r, "verify logical positions advance from the cursor");
        }
        // Linear (non-isolated W49A hot) mode must keep the legacy cursor 0.
        check(post_prefill_mtp_suffix_len(false, n) == 0, "linear mode keeps mtp_suffix_len = 0");
    }
    // Short prompt (n < W): partially filled ring, scan covers exactly the populated rows + 1.
    {
        RingSim rs{};
        rs.clear();
        const int n = 300;
        for (int q = 0; q <= n - 3; ++q) rs.populate(2, q, q + 1, true);
        const int c = post_prefill_mtp_suffix_len(true, n);
        check(c == n - 2, "short prompt cursor == n - 2");
        const auto [w, scan, pr] = rs.draft_scan(2, c, n - 2);
        check(scan == n - 1 && pr == n - 2, "short prompt: scans populated rows + the fresh write");
        check(w == ring_phys_row(n - 2, kW, 2 * kW), "short prompt write row");
    }
    check(post_prefill_mtp_suffix_len(true, 2) == 0, "n=2 -> cursor 0");
    check(post_prefill_mtp_suffix_len(true, 0) == 0, "n=0 clamps to 0");
    // populate_target fails closed to legacy when either cache is absent.
    check(populate_target(true, 2048, 2048, true, false).cap == 0, "idx cache missing -> legacy");
    check(populate_target(true, 2048, 2048, false, true).cap == 0, "kv cache missing -> legacy");
    check(populate_target(true, -1, 2048, true, true).base == 0, "bad slice begin -> legacy");
    // CoW continuation: cursor starts at start_tok (row-0 h_prev dependency skipped), rows append.
    check(prefill_mtp_cursor_start(4096) == 4096, "continuation cursor == start_tok");
    check(prefill_mtp_cursor_start(0) == 0, "fresh continuation cursor == 0");
    {
        RingSim rs{};
        rs.clear();
        // A 10-token continuation (start_tok..start_tok+9) skips row 0 (no h_prev) and
        // populates rows start_tok..start_tok+8; the next write is start_tok+9 == end_tok-1.
        const int start_tok = 4096;
        const int end_tok = start_tok + 10;
        for (int q = start_tok; q <= end_tok - 2; ++q) rs.populate(1, q, q + 1, true);
        int appended = 0;
        for (const auto& c : rs.rows) if (c.first == 1 && c.second >= start_tok) ++appended;
        check(appended == end_tok - 1 - start_tok, "continuation rows land in the slot slice");
        const int c = post_prefill_mtp_suffix_len(true, end_tok + 1);
        check(c == end_tok - 1, "post-continuation cursor == end_tok - 1");
        // A forked slot copies the whole src slice (identical logical -> physical mapping).
        RingSim fork{};
        for (int r = 1 * kW; r < 2 * kW; ++r) fork.rows[static_cast<size_t>(r)] = rs.rows[static_cast<size_t>(r)];
        int copied = 0;
        for (int r = kW; r < 2 * kW; ++r) if (fork.rows[static_cast<size_t>(r)].second >= start_tok) ++copied;
        check(copied == end_tok - 1 - start_tok, "CoW fork inherits the shared-prefix ring rows");
    }
}

// ---------------------------------------------------------------------------
// 2. Sticky Hot-VRAM re-arm (Opus 2.4)
// ---------------------------------------------------------------------------
void test_sticky_hot_vram_rearm() {
    constexpr int kHot = 131072; // live hot_vram_tokens
    bool pending = false, active = true;
    auto spill = [&] { active = false; pending = true; };
    // 326K solo turn spills the tier.
    spill();
    check(pending && !active, "spill sets the deferred re-arm");
    // A subsequent 351K solo request does not fit: legacy cleared the flag here.
    const bool long_now = should_rearm_hot_vram_now(pending, active, 351273, kHot);
    check(!long_now, "long request: no re-arm");
    // Legacy inline logic (aad087c): `else hot_vram_rearm_pending_ = false;`
    bool legacy_pending = pending;
    legacy_pending = false; // the aad087c else-branch
    // Next short Pi request (15K): legacy stayed pageable, fixed re-arms.
    const bool short_now_fixed = should_rearm_hot_vram_now(pending, active, 15678, kHot);
    const bool short_now_legacy = should_rearm_hot_vram_now(legacy_pending, active, 15678, kHot);
    check(short_now_fixed, "fixed: short request after a long one re-arms the hot tier");
    check(!short_now_legacy, "defect: aad087c left the short request in pageable mode");
    check(should_rearm_hot_vram_now(pending, active, kHot, kHot), "target == hot tokens fits");
    check(!should_rearm_hot_vram_now(pending, active, kHot + 1, kHot), "target > hot tokens does not fit");
    check(!should_rearm_hot_vram_now(pending, /*tier_active=*/true, 10, kHot), "never re-arm an active tier");
    check(!should_rearm_hot_vram_now(/*pending=*/false, active, 10, kHot), "nothing pending -> no-op");
    check(!should_rearm_hot_vram_now(pending, active, 10, 0), "hot tier disabled -> no-op");
    // Drain-time re-arm (runner idle under the lease).
    check(should_rearm_on_runner_drain(pending, active, true), "drain: pending + spilled -> re-arm");
    check(!should_rearm_on_runner_drain(pending, active, false), "NEFON_W49A_REARM_ON_DRAIN=0 disables");
    check(!should_rearm_on_runner_drain(false, active, true), "drain: nothing pending -> no-op");
    check(!should_rearm_on_runner_drain(pending, true, true), "drain: tier active -> no-op");
    check(kDefaultRearmOnDrain, "drain re-arm defaults on");
}

// ---------------------------------------------------------------------------
// 3. Solo-bypass coalescer window (peak=3 burst race)
// ---------------------------------------------------------------------------
void test_coalesce_window() {
    check(kDefaultSoloBypassCoalesceUs == 6000, "default window 6000 us");
    check(kMaxSoloBypassCoalesceUs == 8000, "cap raised to 8000 us");
    check(hf::nemochonk::kDefaultSoloBypassCoalesceUs == 6000 &&
              hf::nemochonk::kMaxSoloBypassCoalesceUs == 8000,
          "generation_policy.hpp aliases the W110-C constants");
    // The server constructor: parse_int_clamped(env, default, 0, max)
    check(hf::nemochonk::auto_route::parse_int_clamped(nullptr, hf::nemochonk::kDefaultSoloBypassCoalesceUs,
                                                       0, hf::nemochonk::kMaxSoloBypassCoalesceUs) == 6000,
          "unset -> 6000 us");
    check(hf::nemochonk::auto_route::parse_int_clamped("", hf::nemochonk::kDefaultSoloBypassCoalesceUs,
                                                       0, hf::nemochonk::kMaxSoloBypassCoalesceUs) == 6000,
          "empty -> 6000 us");
    check(hf::nemochonk::auto_route::parse_int_clamped("0", hf::nemochonk::kDefaultSoloBypassCoalesceUs,
                                                       0, hf::nemochonk::kMaxSoloBypassCoalesceUs) == 0,
          "explicit 0 still disables the window");
    check(hf::nemochonk::auto_route::parse_int_clamped("1200", hf::nemochonk::kDefaultSoloBypassCoalesceUs,
                                                       0, hf::nemochonk::kMaxSoloBypassCoalesceUs) == 1200,
          "explicit 1200 preserved (W109-B control)");
    check(hf::nemochonk::auto_route::parse_int_clamped("99999", hf::nemochonk::kDefaultSoloBypassCoalesceUs,
                                                       0, hf::nemochonk::kMaxSoloBypassCoalesceUs) == 8000,
          "clamped to 8000");
    // Observed stagger: the first arrival must still be waiting when the fourth arrives.
    const int stagger_us = 6000; // ~2-6 ms across parse + tokenization
    check(1200 < stagger_us, "defect: 1200 us window expires before the 4th arrival");
    check(kDefaultSoloBypassCoalesceUs >= stagger_us, "6000 us covers the stagger");
}

// ---------------------------------------------------------------------------
// 4. Per-step resident-LoRA selection for mixed :answer cohorts
// ---------------------------------------------------------------------------
void test_mixed_resident_lora_policy() {
    constexpr int kAnswerGate = 1 << 2; // LoRAPhaseGate::AnswerOnly bitmask
    auto slot = [](int s, int phase, int idx) {
        SlotLoraStep st{};
        st.slot = s;
        st.phase = phase;
        st.lora_idx = idx;
        st.gate_mask = idx > 0 ? kAnswerGate : 0;
        st.applies = lora_gate_applies(phase, st.gate_mask, idx);
        return st;
    };
    // All four in [THINK] with three different cassettes: nothing applies, active = Base, nobody parked.
    {
        SlotLoraStep s[4] = {slot(0, 1, 1), slot(1, 1, 2), slot(2, 1, 3), slot(3, 1, 0)};
        uint8_t park[4] = {};
        const auto c = choose_step_lora_adapter(s, 4, park);
        check(c.distinct == 0 && c.chosen_idx == 0 && !c.park_any, "all-think: Base active, no parking");
        check(park[0] == 0 && park[1] == 0 && park[2] == 0 && park[3] == 0, "all-think: no park flags");
    }
    // One slot answering (slot3a), others thinking on other cassettes: slot3a active, no parking.
    {
        SlotLoraStep s[4] = {slot(0, 1, 2), slot(1, 2, 1), slot(2, 1, 3), slot(3, 1, 0)};
        uint8_t park[4] = {};
        const auto c = choose_step_lora_adapter(s, 4, park);
        check(c.distinct == 1 && c.chosen_idx == 1 && !c.park_any, "one answer: its cassette active, no parking");
    }
    // Two slots answering on slot3a + slot3b: majority 1 vs 1 -> lower id (slot3a=1) keeps, slot3b parked this tick.
    {
        SlotLoraStep s[3] = {slot(0, 2, 2), slot(1, 1, 1), slot(2, 2, 1)};
        uint8_t park[3] = {};
        const auto c = choose_step_lora_adapter(s, 3, park);
        check(c.chosen_idx == 1 && c.park_any, "conflict: most rows (tie -> lower id) kept");
        check(park[0] == 1 && park[1] == 0 && park[2] == 0, "conflict: only the minority answer slot parked");
    }
    // Base answer row next to a slot3a answer row: Base would receive slot3a -> parked.
    {
        SlotLoraStep s[2] = {slot(0, 2, 1), slot(1, 2, 0)};
        uint8_t park[2] = {};
        const auto c = choose_step_lora_adapter(s, 2, park);
        check(c.chosen_idx == 1 && park[1] == 1 && park[0] == 0, "Base answer row parked under an active cassette");
    }
    // Base answer rows only (active cassette left over from a prefill): nothing applies -> Base.
    {
        SlotLoraStep s[2] = {slot(0, 2, 0), slot(1, 1, 0)};
        uint8_t park[2] = {};
        const auto c = choose_step_lora_adapter(s, 2, park);
        check(c.distinct == 0 && c.chosen_idx == 0 && !c.park_any, "Base-only: active must be Base");
    }
    // Base think rows are never parked by an :answer cassette (gate excludes phase 1).
    {
        SlotLoraStep s[3] = {slot(0, 2, 2), slot(1, 1, 0), slot(2, 1, 0)};
        uint8_t park[3] = {};
        const auto c = choose_step_lora_adapter(s, 3, park);
        check(c.chosen_idx == 2 && !c.park_any, "Base [THINK] rows safe next to a slot3b answer row");
    }
    // Three applying cassettes: the one with the most rows wins, the others park.
    {
        SlotLoraStep s[5] = {slot(0, 2, 3), slot(1, 2, 3), slot(2, 2, 1), slot(3, 2, 2), slot(4, 1, 1)};
        uint8_t park[5] = {};
        const auto c = choose_step_lora_adapter(s, 5, park);
        check(c.distinct == 3 && c.chosen_idx == 3, "3-way: majority cassette (idx 3) kept");
        check(park[2] == 1 && park[3] == 1 && park[0] == 0 && park[1] == 0 && park[4] == 0,
              "3-way: minority answer rows parked, think row untouched");
    }
    // An All-gate cassette (0x7) applies in [THINK] too: it conflicts with any think row of Base.
    {
        SlotLoraStep a = slot(0, 1, 1);
        a.gate_mask = 0x7;
        a.applies = lora_gate_applies(1, 0x7, 1);
        SlotLoraStep b = slot(1, 1, 0);
        SlotLoraStep s[2] = {a, b};
        uint8_t park[2] = {};
        const auto c = choose_step_lora_adapter(s, 2, park);
        check(c.chosen_idx == 1 && park[1] == 1, "All-gate cassette parks a Base think row");
    }
    check(!lora_gate_applies(2, kAnswerGate, 0), "Base never applies LoRA");
    check(!lora_gate_applies(1, kAnswerGate, 1), ":answer cassette does not apply in [THINK]");
    check(!lora_gate_applies(3, kAnswerGate, 1), "phase out of range");
    check(!kDefaultB4MixedResidentLora, "mixed resident LoRA is opt-in (default 0)");
    // Degenerate inputs.
    uint8_t park[1] = {9};
    check(choose_step_lora_adapter(nullptr, 1, park).distinct == 0, "null slots -> no-op");
    check(choose_step_lora_adapter(nullptr, 1, park).park_any == false, "null slots: no parking");
}

// ---------------------------------------------------------------------------
// 5. Settings registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const hf::settings::Spec* s = nullptr;
    s = hf::settings::find_spec("NEFON_B4_MTP_SLOT_RING_PREFILL");
    check(s && std::strcmp(s->default_value, "1") == 0, "NEFON_B4_MTP_SLOT_RING_PREFILL registered (default 1)");
    s = hf::settings::find_spec("NEFON_W49A_REARM_ON_DRAIN");
    check(s && std::strcmp(s->default_value, "1") == 0, "NEFON_W49A_REARM_ON_DRAIN registered (default 1)");
    s = hf::settings::find_spec("NEFON_B4_MIXED_RESIDENT_LORA");
    check(s && std::strcmp(s->default_value, "0") == 0, "NEFON_B4_MIXED_RESIDENT_LORA registered (default 0)");
    s = hf::settings::find_spec("NEFON_HETERO_SOLO_BYPASS_COALESCE_US");
    check(s && std::strcmp(s->default_value, "6000") == 0, "coalesce default registered as 6000");
    check(s && s->has_range && s->max_value == 8000.0, "coalesce range max registered as 8000");
    // Uniqueness of the new names.
    for (const char* name : {"NEFON_B4_MTP_SLOT_RING_PREFILL", "NEFON_W49A_REARM_ON_DRAIN",
                             "NEFON_B4_MIXED_RESIDENT_LORA"}) {
        int hits = 0;
        for (const auto& spec : hf::settings::registry()) {
            if (std::strcmp(spec.name, name) == 0) ++hits;
        }
        check(hits == 1, "new flag registered exactly once");
    }
}

} // namespace

int main() {
    test_spec_collapse_root_cause();
    test_sticky_hot_vram_rearm();
    test_coalesce_window();
    test_mixed_resident_lora_policy();
    test_settings_registry();
    std::printf("test_w110_b4_spec_collapse_cpu: %ld checks, %ld failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
