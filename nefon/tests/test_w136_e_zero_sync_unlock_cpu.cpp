/* Wave-136-E: Live Zero-Sync LoraBatchActive unlock + reject-reason histogram (0% GPU).
 *
 * [T1] 20,000 random homogeneous single-adapter (AnswerOnly/ThinkOnly, per_row_active_=false)
 *      states (all-Think / mixed Think-Answer / all-Answer, root=</think>, draft0=</think>,
 *      splice=</think>) vs the EXACT legacy host lora_batch_active_ computation: 0 mismatches
 *      whenever the (refined) classification is deterministic.
 * [T2] Root-row Case-A proof: when any root row satisfies the gate the refined classification is
 *      RootRowGuaranteedActive and the legacy host loop (placeholders or real drafts) is active.
 * [T3] Genuinely-ambiguous cases (root does NOT satisfy gate but a draft can cross) stay
 *      Ambiguous (fail-closed) and the guard would reject them -- never misclassified as deterministic.
 * [T4] Reject-reason histogram: every Ineligible reason maps to a stable name+index and the
 *      "count on fallback" rule tallies exactly once per evaluated ineligible decision.
 * [T5] Existing w134c/w135c invariants still hold (ineligible_name coverage, classify matrix).
 */
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"

namespace {

using hf::nemochonk::w134c::Ineligible;
namespace w134c = hf::nemochonk::w134c;
namespace w135c = hf::nemochonk::w135c;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[w136e][FAIL] %s  (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t u32() {
        // xorshift64*
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 2685821657736338717ULL) >> 32);
    }
    int range(int lo, int hi) { // inclusive
        const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
        return lo + static_cast<int>(u32() % span);
    }
    bool bit() { return (u32() & 1u) != 0; }
};

static constexpr uint8_t kPhaseNone = 0;
static constexpr uint8_t kPhaseThink = 1;
static constexpr uint8_t kPhaseAnswer = 2;

static uint8_t gate_bitmask(int gate) {
    if (gate == 1) return 1u << 1;
    if (gate == 2) return 1u << 2;
    return 0x7u;
}

// EXACT legacy host lora_batch_active_ computation (nemochonk_engine.cu:39768-39801):
// OR the phase bit over ALL rows (root k==0 + draft rows k>=1) using the REAL token ids.
static bool legacy_lora_batch_active(
    const w135c::Markers& m,
    int gate,
    int B,
    const uint8_t* phase0,        // [B] batch_slot_phase_[slot]
    const int64_t* pending,       // [B] sanitized pending token (row 0)
    const int32_t* dk,            // [B] effective draft count
    const int32_t draft_ids[][w134c::kMaxDraftK]) // [B][4]
{
    uint8_t batch_mask = 0u;
    for (int b = 0; b < B; ++b) {
        uint8_t ph = phase0[b];
        for (int k = 0; k <= dk[b]; ++k) {
            const int64_t tid = (k == 0) ? pending[b] : static_cast<int64_t>(draft_ids[b][k - 1]);
            ph = w135c::phase_step(ph, tid, m);
            batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
        }
    }
    return (batch_mask & gate_bitmask(gate)) != 0u;
}

// Host-loop lora_batch_active_ as it would look on a zero-sync step with PLACEHOLDER 0 drafts
// (row 0 real, rows >=1 placeholder 0) -- this is what the guard compares against.
static bool placeholder_lora_batch_active(
    const w135c::Markers& m,
    int gate,
    int B,
    const uint8_t* phase0,
    const int64_t* pending,
    const int32_t* dk)
{
    uint8_t batch_mask = 0u;
    for (int b = 0; b < B; ++b) {
        uint8_t ph = phase0[b];
        for (int k = 0; k <= dk[b]; ++k) {
            const int64_t tid = (k == 0) ? pending[b] : int64_t{0};
            ph = w135c::phase_step(ph, tid, m);
            batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
        }
    }
    return (batch_mask & gate_bitmask(gate)) != 0u;
}

static bool any_root_satisfies(
    const w135c::Markers& m, int gate, int B, const uint8_t* phase0, const int64_t* pending)
{
    for (int b = 0; b < B; ++b) {
        if (w135c::root_row_satisfies_phase_gate(phase0[b], pending[b], m, gate)) return true;
    }
    return false;
}

static void test_root_row_helper() {
    w135c::Markers m{};
    m.think_open = 100;
    m.think_close = 101;
    m.inst_open = 200;
    m.inst_close = 201;
    m.phase_eos = 202;
    m.expect_think = true;
    // AnswerOnly gate (2): satisfied when phase becomes 2.
    CHECK(w135c::root_row_satisfies_phase_gate(/*phase0=*/1, /*pending=*/101, m, /*gate=*/2),
          "think_close from Think -> Answer satisfies AnswerOnly");
    CHECK(!w135c::root_row_satisfies_phase_gate(/*phase0=*/1, /*pending=*/999, m, /*gate=*/2),
          "plain token in Think does not satisfy AnswerOnly");
    CHECK(w135c::root_row_satisfies_phase_gate(/*phase0=*/2, /*pending=*/999, m, /*gate=*/2),
          "already in Answer stays Answer on plain token");
    CHECK(!w135c::root_row_satisfies_phase_gate(/*phase0=*/2, /*pending=*/100, m, /*gate=*/2),
          "think_open from Answer moves to Think, not AnswerOnly");
    // ThinkOnly gate (1).
    CHECK(w135c::root_row_satisfies_phase_gate(/*phase0=*/0, /*pending=*/100, m, /*gate=*/1),
          "think_open from None -> Think satisfies ThinkOnly");
    CHECK(w135c::root_row_satisfies_phase_gate(/*phase0=*/1, /*pending=*/999, m, /*gate=*/1),
          "staying in Think satisfies ThinkOnly");
    CHECK(!w135c::root_row_satisfies_phase_gate(/*phase0=*/1, /*pending=*/101, m, /*gate=*/1),
          "think_close leaves Think");
    // Gate All (0) is never ambiguous; helper returns false (fail-closed, irrelevant).
    CHECK(!w135c::root_row_satisfies_phase_gate(/*phase0=*/2, /*pending=*/999, m, /*gate=*/0),
          "gate All returns false (never ambiguous case)");
}

static void test_classify_with_root() {
    using w135c::LoraBatchActive;
    // Base cases unchanged.
    CHECK(w135c::classify_lora_batch_active(false, false, true, 2) == LoraBatchActive::AlwaysFalse, "tracking off");
    CHECK(w135c::classify_lora_batch_active(true, true, true, 2) == LoraBatchActive::AlwaysTrue, "per-row");
    CHECK(w135c::classify_lora_batch_active(true, false, false, 2) == LoraBatchActive::AlwaysFalse, "no adapter");
    CHECK(w135c::classify_lora_batch_active(true, false, true, 0) == LoraBatchActive::GateAllTrue, "gate all");
    CHECK(w135c::classify_lora_batch_active(true, false, true, 1) == LoraBatchActive::Ambiguous, "think ambiguous");
    CHECK(w135c::classify_lora_batch_active(true, false, true, 2) == LoraBatchActive::Ambiguous, "answer ambiguous");

    // Refined: ambiguous + root guaranteed -> RootRowGuaranteedActive.
    CHECK(w135c::classify_lora_batch_active_with_root(true, false, true, 2, /*root=*/true) ==
              LoraBatchActive::RootRowGuaranteedActive,
          "answer ambiguous lifted by root");
    CHECK(w135c::classify_lora_batch_active_with_root(true, false, true, 1, /*root=*/true) ==
              LoraBatchActive::RootRowGuaranteedActive,
          "think ambiguous lifted by root");
    // Refined: ambiguous + no root guarantee -> stays Ambiguous.
    CHECK(w135c::classify_lora_batch_active_with_root(true, false, true, 2, /*root=*/false) ==
              LoraBatchActive::Ambiguous,
          "answer ambiguous stays when root not guaranteed");
    // Deterministic cases pass through even if root=true.
    CHECK(w135c::classify_lora_batch_active_with_root(true, true, true, 2, /*root=*/true) == LoraBatchActive::AlwaysTrue,
          "per-row stays AlwaysTrue");
    CHECK(w135c::classify_lora_batch_active_with_root(true, false, false, 2, /*root=*/true) == LoraBatchActive::AlwaysFalse,
          "no-adapter stays AlwaysFalse");
    CHECK(w135c::classify_lora_batch_active_with_root(true, false, true, 0, /*root=*/true) == LoraBatchActive::GateAllTrue,
          "gate-all stays GateAllTrue");

    // Deterministic-value helper.
    CHECK(!w135c::lora_batch_active_is_ambiguous(LoraBatchActive::RootRowGuaranteedActive), "root-guaranteed not ambiguous");
    CHECK(w135c::lora_batch_active_deterministic_value(LoraBatchActive::RootRowGuaranteedActive), "root-guaranteed is active");
    CHECK(w135c::lora_batch_active_deterministic_value(LoraBatchActive::AlwaysTrue), "always true active");
    CHECK(!w135c::lora_batch_active_deterministic_value(LoraBatchActive::AlwaysFalse), "always false not active");
    CHECK(w135c::lora_batch_active_is_ambiguous(LoraBatchActive::Ambiguous), "ambiguous is ambiguous");
}

struct Case {
    w135c::Markers m{};
    int gate = 2; // 1=ThinkOnly, 2=AnswerOnly
    int B = 4;
    uint8_t phase0[8] = {};
    int64_t pending[8] = {};
    int32_t dk[8] = {};
    int32_t ids[8][w134c::kMaxDraftK] = {};
};

static int64_t sanitize_pending(int64_t t, int vocab) {
    return (t >= 0 && t < vocab) ? t : int64_t{0};
}

static void run_case(const Case& c, uint64_t& n_det, uint64_t& n_ambig, uint64_t& n_root_lift) {
    // Sanitize pending like the engine does.
    int64_t pending[8] = {};
    for (int b = 0; b < c.B; ++b) pending[b] = sanitize_pending(c.pending[b], /*vocab*/ 200000);

    const bool root_ok = any_root_satisfies(c.m, c.gate, c.B, c.phase0, pending);
    const auto base = w135c::classify_lora_batch_active(/*phase_tracking=*/true, /*per_row=*/false,
                                                        /*slot2_active=*/true, c.gate);
    const auto det = w135c::classify_lora_batch_active_with_root(/*phase_tracking=*/true, /*per_row=*/false,
                                                                 /*slot2_active=*/true, c.gate, root_ok);

    const bool legacy = legacy_lora_batch_active(c.m, c.gate, c.B, c.phase0, pending, c.dk, c.ids);
    const bool ph_loop = placeholder_lora_batch_active(c.m, c.gate, c.B, c.phase0, pending, c.dk);

    if (base == w135c::LoraBatchActive::Ambiguous && root_ok) {
        CHECK(det == w135c::LoraBatchActive::RootRowGuaranteedActive, "root lift gives RootRowGuaranteedActive");
        ++n_root_lift;
    }

    if (w135c::lora_batch_active_is_ambiguous(det)) {
        ++n_ambig;
        // Ambiguous is only allowed when root does NOT satisfy the gate.
        CHECK(!root_ok, "ambiguous but root satisfied gate (should have been lifted)");
        // It must be genuinely possible for the result to differ from a placeholder-only view? Not required,
        // but the classification must be conservative. No false-deterministic allowed.
        (void)legacy;
        (void)ph_loop;
        return;
    }

    ++n_det;
    const bool want = w135c::lora_batch_active_deterministic_value(det);
    // THE key invariant: deterministic classification matches EXACT legacy host computation.
    CHECK(want == legacy, "deterministic classification mismatches legacy lora_batch_active_");

    // For RootRowGuaranteedActive specifically, the placeholder host loop must also be active
    // (row 0 is real) -- this is the forward_batch_verify guard's contract.
    if (det == w135c::LoraBatchActive::RootRowGuaranteedActive) {
        CHECK(want == true, "RootRowGuaranteedActive means active");
        CHECK(ph_loop == true, "placeholder host loop must be active when root row guarantees active");
        CHECK(legacy == true, "legacy must be active when root row guarantees active");
    }
    // For deterministic cases the placeholder loop should also agree with the deterministic value,
    // except Ambiguous (which we excluded). GateAllTrue/Always* are trivially consistent.
    if (det == w135c::LoraBatchActive::GateAllTrue || det == w135c::LoraBatchActive::AlwaysTrue) {
        CHECK(want == true, "GateAllTrue/AlwaysTrue means active");
    }
}

static void fill_random_case(Rng& rng, Case& c, int forced_gate, int phase_mode, int root_mode, int draft_mode, int splice_mode) {
    c = Case{};
    c.m.think_open = 100;
    c.m.think_close = 101;
    c.m.inst_open = 200;
    c.m.inst_close = 201;
    c.m.tool_calls = 202;
    c.m.phase_eos = 203;
    c.m.answer_skip_tool_calls = rng.bit();
    c.m.expect_think = rng.bit();

    c.gate = (forced_gate != 0) ? forced_gate : (rng.bit() ? 2 : 1);
    c.B = rng.range(1, 4);

    for (int b = 0; b < c.B; ++b) {
        // Phase0 selection.
        if (phase_mode == 0) { // all-Think
            c.phase0[b] = kPhaseThink;
        } else if (phase_mode == 1) { // all-Answer
            c.phase0[b] = kPhaseAnswer;
        } else if (phase_mode == 2) { // all-None
            c.phase0[b] = kPhaseNone;
        } else if (phase_mode == 3) { // mixed
            c.phase0[b] = static_cast<uint8_t>(rng.range(0, 2));
        } else {
            // random but biased to the live case (AnswerOnly cohorts often in Answer).
            const int r = rng.range(0, 9);
            if (r < 5) c.phase0[b] = kPhaseAnswer;
            else if (r < 8) c.phase0[b] = kPhaseThink;
            else c.phase0[b] = kPhaseNone;
        }

        // Pending token.
        const int64_t vocab = 200000;
        int64_t ptok = static_cast<int64_t>(rng.range(0, 5000));
        if (root_mode == 1) ptok = c.m.think_close;        // root=</think>
        else if (root_mode == 2) ptok = c.m.think_open;    // root=<think>
        else if (root_mode == 3) ptok = c.m.inst_close;
        else if (root_mode == 4) ptok = c.m.inst_open;
        else if (root_mode == 5) ptok = c.m.phase_eos;
        else if (root_mode == 6) ptok = c.m.tool_calls;
        else if (root_mode == 7) ptok = static_cast<int64_t>(rng.range(0, 4) == 0 ? c.m.think_close : rng.range(0, 5000));
        // small chance of out-of-vocab / negative
        if (root_mode == 0 && rng.range(0, 19) == 0) ptok = -1;
        if (root_mode == 0 && rng.range(0, 19) == 0) ptok = vocab + 5;
        c.pending[b] = ptok;

        // Draft count and ids.
        c.dk[b] = static_cast<int32_t>(rng.range(0, 4));
        for (int j = 0; j < 4; ++j) {
            int64_t t = static_cast<int64_t>(rng.range(0, 5000));
            if (draft_mode == 1 && j == 0) t = c.m.think_close; // draft0=</think>
            else if (draft_mode == 2 && j == 0) t = c.m.think_open;
            else if (draft_mode == 3 && j == 0) t = c.m.inst_close;
            else if (draft_mode == 4 && rng.range(0, 3) == 0) t = c.m.think_close;
            else if (draft_mode == 5 && rng.range(0, 3) == 0) t = c.m.think_open;
            else if (draft_mode == 6 && rng.range(0, 5) == 0) {
                // random control token
                const int64_t ctl[] = {c.m.think_open, c.m.think_close, c.m.inst_open, c.m.inst_close, c.m.tool_calls, c.m.phase_eos};
                t = ctl[rng.range(0, 5)];
            }
            // Occasional invalid id (-1) to exercise resolve_effective_dk-like truncation? No, dk is the
            // effective count here. Keep ids valid.
            c.ids[b][j] = static_cast<int32_t>(t);
        }

        // Splice override: replace effective draft ids with splice ids (simulates w135c splice merge).
        if (splice_mode == 1 || (splice_mode == 2 && rng.bit())) {
            const int sk = rng.range(2, 4);
            const int use_k = std::min(sk, (int)c.dk[b] > 0 ? (int)c.dk[b] : sk);
            c.dk[b] = static_cast<int32_t>(use_k);
            for (int j = 0; j < use_k; ++j) {
                int64_t t = static_cast<int64_t>(rng.range(0, 5000));
                if (j == 0 && (splice_mode == 1 || rng.range(0, 2) == 0)) t = c.m.think_close; // splice=</think>
                c.ids[b][j] = static_cast<int32_t>(t);
            }
        }
    }
}

static void test_random_20000() {
    Rng rng(0x136E136E5A5A0001ULL);
    uint64_t n_det = 0, n_ambig = 0, n_root_lift = 0;

    // Named explicit cases first.
    {
        // Homogeneous slot3a AnswerOnly, all in Answer phase, pending is plain token -> root guarantees active.
        Case c{};
        c.m = {};
        c.m.think_open = 151648; c.m.think_close = 151649;
        c.m.inst_open = 151644; c.m.inst_close = 151645; c.m.tool_calls = 151657; c.m.phase_eos = 151643;
        c.m.answer_skip_tool_calls = true; c.m.expect_think = true;
        c.gate = 2; c.B = 4;
        for (int b = 0; b < 4; ++b) { c.phase0[b] = kPhaseAnswer; c.pending[b] = 42; c.dk[b] = 3; for(int j=0;j<3;++j) c.ids[b][j]=1000+j; }
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // Homogeneous slot3a AnswerOnly, all in Think phase, root is plain -> NOT root-guaranteed.
        // draft0 is </think> -> legacy becomes active but classification must be Ambiguous (fail-closed).
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.m.inst_open = 200; c.m.inst_close = 201; c.m.phase_eos = 202;
        c.m.expect_think = true; c.gate = 2; c.B = 4;
        for (int b = 0; b < 4; ++b) { c.phase0[b] = kPhaseThink; c.pending[b] = 999; c.dk[b] = 2; c.ids[b][0] = 101; c.ids[b][1] = 999; }
        // legacy is active (draft0 is think_close -> phase becomes Answer)
        CHECK(legacy_lora_batch_active(c.m, c.gate, c.B, c.phase0, c.pending, c.dk, c.ids) == true, "draft0 </think> makes legacy active");
        // but root does NOT satisfy AnswerOnly
        CHECK(any_root_satisfies(c.m, c.gate, c.B, c.phase0, c.pending) == false, "root does not satisfy AnswerOnly here");
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // root=</think> while in Think phase, AnswerOnly gate -> root guaranteed active.
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 2; c.B = 4;
        for (int b = 0; b < 4; ++b) { c.phase0[b] = kPhaseThink; c.pending[b] = 101; c.dk[b] = 1; c.ids[b][0] = 555; }
        CHECK(any_root_satisfies(c.m, c.gate, c.B, c.phase0, c.pending) == true, "root </think> satisfies AnswerOnly");
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // root=<think> while in Answer phase, ThinkOnly gate -> root guaranteed active.
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 1; c.B = 2;
        for (int b = 0; b < 2; ++b) { c.phase0[b] = kPhaseAnswer; c.pending[b] = 100; c.dk[b] = 4; for(int j=0;j<4;++j) c.ids[b][j]=777; }
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // Mixed phases: one slot already in Answer, others in Think, AnswerOnly gate -> root guaranteed.
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 2; c.B = 4;
        c.phase0[0] = kPhaseThink; c.phase0[1] = kPhaseAnswer; c.phase0[2] = kPhaseThink; c.phase0[3] = kPhaseNone;
        for (int b=0;b<4;++b){ c.pending[b]=999; c.dk[b]=2; c.ids[b][0]=500; c.ids[b][1]=501; }
        CHECK(any_root_satisfies(c.m, c.gate, c.B, c.phase0, c.pending) == true, "mixed: one Answer slot is enough");
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // All-None, AnswerOnly, root plain, draft0 is think_open then draft1 think_close -> ambiguous (draft crosses).
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 2; c.B = 1;
        c.phase0[0] = kPhaseNone; c.pending[0] = 999; c.dk[0] = 2; c.ids[0][0] = 100; c.ids[0][1] = 101;
        CHECK(legacy_lora_batch_active(c.m, c.gate, c.B, c.phase0, c.pending, c.dk, c.ids) == true, "draft crosses to Answer");
        CHECK(any_root_satisfies(c.m, c.gate, c.B, c.phase0, c.pending) == false, "root is None");
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // splice=</think> case: splice replaces drafts with think_close at d0.
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 2; c.B = 2;
        for(int b=0;b<2;++b){ c.phase0[b]=kPhaseThink; c.pending[b]=999; c.dk[b]=2; c.ids[b][0]=101; c.ids[b][1]=777; }
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // splice=</think> but root NOT in target phase: still ambiguous (splice is a draft-row effect).
        Case c{};
        c.m.think_open = 100; c.m.think_close = 101; c.gate = 2; c.B = 4;
        for(int b=0;b<4;++b){ c.phase0[b]=kPhaseThink; c.pending[b]=999; c.dk[b]=1; c.ids[b][0]=101; }
        CHECK(any_root_satisfies(c.m, c.gate, c.B, c.phase0, c.pending) == false, "splice case root not satisfying");
        CHECK(legacy_lora_batch_active(c.m, c.gate, c.B, c.phase0, c.pending, c.dk, c.ids) == true, "splice makes legacy active");
        run_case(c, n_det, n_ambig, n_root_lift);
    }
    {
        // Root is </think> (think_close) from Think phase -> AnswerOnly guaranteed active (Case A, the live unlock).
        Case c{};
        c.m.think_open = 151648; c.m.think_close = 151649; c.m.inst_open=151644; c.m.inst_close=151645; c.m.tool_calls=151657; c.m.phase_eos=151643;
        c.m.answer_skip_tool_calls = true; c.m.expect_think = true;
        c.gate = 2; c.B = 4;
        for(int b=0;b<4;++b){ c.phase0[b]=kPhaseThink; c.pending[b]=151649; c.dk[b]=2; c.ids[b][0]=42; c.ids[b][1]=43; }
        run_case(c, n_det, n_ambig, n_root_lift);
    }

    const uint64_t named_det = n_det;
    const uint64_t named_ambig = n_ambig;
    (void)named_det; (void)named_ambig;

    // 20,000 random states.
    const int N = 20000;
    for (int i = 0; i < N; ++i) {
        Case c{};
        const int gate = (i % 2 == 0) ? 2 : 1; // alternate AnswerOnly / ThinkOnly
        int phase_mode;
        if (i < 3000) phase_mode = 0;        // all-Think
        else if (i < 6000) phase_mode = 1;   // all-Answer
        else if (i < 8000) phase_mode = 2;   // all-None
        else if (i < 12000) phase_mode = 3;  // mixed
        else phase_mode = 4;                 // biased random

        int root_mode = 0;
        if (i % 200 == 0) root_mode = 1;      // root=</think>
        else if (i % 200 == 1) root_mode = 2; // root=<think>
        else if (i % 200 == 2) root_mode = 3; // root=inst_close
        else if (i % 200 == 3) root_mode = 4; // root=inst_open
        else if (i % 200 == 4) root_mode = 5; // root=eos
        else if (i % 200 == 5) root_mode = 6; // root=tool_calls
        else root_mode = 7;                   // random

        int draft_mode = 0;
        if (i % 150 == 0) draft_mode = 1;      // draft0=</think>
        else if (i % 150 == 1) draft_mode = 2; // draft0=<think>
        else if (i % 150 == 2) draft_mode = 3; // draft0=inst_close
        else if (i % 150 == 3) draft_mode = 4; // random think_close in drafts
        else if (i % 150 == 4) draft_mode = 5; // random think_open in drafts
        else draft_mode = 6;                   // random control tokens

        int splice_mode = 0;
        if (i % 300 == 0) splice_mode = 1;     // force splice with </think>
        else if (i % 300 == 1) splice_mode = 2; // maybe splice

        fill_random_case(rng, c, gate, phase_mode, root_mode, draft_mode, splice_mode);
        run_case(c, n_det, n_ambig, n_root_lift);
    }

    std::fprintf(stderr,
        "[w136e] random states=%d  deterministic=%llu  ambiguous=%llu  root_lift=%llu  mismatches=%d\n",
        N, (unsigned long long)n_det, (unsigned long long)n_ambig, (unsigned long long)n_root_lift, g_fail);
    CHECK(n_det > 0, "some deterministic cases");
    CHECK(n_ambig > 0, "some ambiguous cases (genuinely ambiguous must remain fail-closed)");
    CHECK(n_root_lift > 0, "some root-lift cases");
}

static void test_reject_hist() {
    // Every Ineligible reason must have a stable non-unknown name and a unique index.
    CHECK(w134c::kIneligibleCount == static_cast<int>(Ineligible::LoraBatchActiveAmbiguous) + 1,
          "kIneligibleCount matches enum");
    CHECK(w134c::kIneligibleCount == 14, "14 ineligible reasons");

    bool seen[64] = {};
    for (int i = 0; i < w134c::kIneligibleCount; ++i) {
        const char* n = w134c::ineligible_name(static_cast<Ineligible>(i));
        CHECK(n != nullptr, "name not null");
        CHECK(std::string_view(n) != "unknown", "name not unknown");
        CHECK(i >= 0 && i < 64, "index in range");
        CHECK(!seen[i], "unique index");
        seen[i] = true;
    }
    CHECK(std::string_view(w134c::ineligible_name(Ineligible::Ok)) == "ok", "ok name");
    CHECK(std::string_view(w134c::ineligible_name(Ineligible::LoraBatchActiveAmbiguous)) == "lora_batch_active_ambiguous",
          "ambiguous name");
    CHECK(std::string_view(w134c::ineligible_name(Ineligible::NotGraphPath)) == "not_graph_path", "not_graph_path name");
    CHECK(std::string_view(w134c::ineligible_name(Ineligible::W49aHotTier)) == "w49a_hot_tier", "w49a name");
    CHECK(std::string_view(w134c::ineligible_name(Ineligible::HostSpliceEnabled)) == "host_splice_enabled", "splice name");

    // Simulate the engine's "count on fallback" rule exactly:
    //   if (!w134c_zero_sync) { fallbacks++; reject_counts[reason]++; }
    // and the NotGraphPath pre-check.
    uint64_t counts[w134c::kIneligibleCount] = {};
    uint64_t fallbacks = 0;

    auto record = [&](Ineligible reason) {
        fallbacks += 1;
        const int rr = static_cast<int>(reason);
        if (rr >= 0 && rr < w134c::kIneligibleCount) counts[rr] += 1;
    };

    // A few simulated fallbacks.
    record(Ineligible::NotGraphPath);           // can_graph false
    record(Ineligible::LoraBatchActiveAmbiguous); // the old prime blocker
    record(Ineligible::LoraBatchActiveAmbiguous);
    record(Ineligible::W49aHotTier);
    record(Ineligible::HostSpliceEnabled);
    record(Ineligible::DecensorLoaded);
    record(Ineligible::NonUniformWantK);
    record(Ineligible::NotGraphPath);

    CHECK(fallbacks == 8, "fallback total");
    CHECK(counts[static_cast<int>(Ineligible::NotGraphPath)] == 2, "not_graph_path counted twice");
    CHECK(counts[static_cast<int>(Ineligible::LoraBatchActiveAmbiguous)] == 2, "ambiguous counted twice");
    CHECK(counts[static_cast<int>(Ineligible::W49aHotTier)] == 1, "w49a counted");
    CHECK(counts[static_cast<int>(Ineligible::HostSpliceEnabled)] == 1, "splice counted");
    CHECK(counts[static_cast<int>(Ineligible::DecensorLoaded)] == 1, "decensor counted");
    CHECK(counts[static_cast<int>(Ineligible::NonUniformWantK)] == 1, "nonuniform counted");
    CHECK(counts[static_cast<int>(Ineligible::Ok)] == 0, "ok never counted");

    // Sum of histogram == fallbacks.
    uint64_t sum = 0;
    for (int i = 0; i < w134c::kIneligibleCount; ++i) sum += counts[i];
    CHECK(sum == fallbacks, "histogram sum == fallbacks");

    // Telemetry struct carries the histogram (API surface).
    w134c::Telemetry t{};
    t.enabled = true;
    t.steps = 42;
    t.fallbacks = fallbacks;
    t.syncs_saved = 42;
    for (int i = 0; i < w134c::kIneligibleCount; ++i) t.reject_counts[i] = counts[i];
    CHECK(t.reject_counts[static_cast<int>(Ineligible::LoraBatchActiveAmbiguous)] == 2, "telemetry carries hist");
    CHECK(t.reject_counts[static_cast<int>(Ineligible::Ok)] == 0, "telemetry ok zero");
}

static void test_eligibility_lift() {
    // The actual eligibility function must allow a step that would have been blocked ONLY by
    // LoraBatchActiveAmbiguous when we pass lora_batch_active_ambiguous=false (Case A lifted).
    // Use B=4,K=3 (M=16 == kHardMaxSpecM) — the live B=4,K=4 case is M=20 > 16 and is blocked by
    // MCapacity (a separate, real blocker reported by the histogram).
    w134c::EligibilityInput in{};
    in.flag_enabled = true;
    in.graph_draft_path = true;
    in.has_draft_ctrl = true;
    in.dev_emb = true;
    in.B = 4;
    in.chain_k = 3;
    int32_t want[4] = {3, 3, 3, 3};
    in.want_k = want;
    in.batch_mtp_max_k = 4;
    in.max_spec_m = 32;
    in.max_chunk = 4096;
    in.drafts_cap = 64;
    in.drafts_cap_applies = false;
    in.all_slots_live = true;
    in.decensor_loaded = false;
    in.per_row_phase_lora = false;
    in.w49a_hot_active = false;
    in.host_splice_enabled = false;
    in.lora_batch_active_ambiguous = false; // W136-E Case A lifted
    auto d = w134c::evaluate_eligibility(in);
    CHECK(d.eligible, "lifted case is eligible (B=4,K=3,M=16)");
    CHECK(d.reason == Ineligible::Ok, "lifted case reason ok");

    // But if still ambiguous (no root guarantee), it must remain ineligible.
    in.lora_batch_active_ambiguous = true;
    d = w134c::evaluate_eligibility(in);
    CHECK(!d.eligible, "ambiguous case remains ineligible");
    CHECK(d.reason == Ineligible::LoraBatchActiveAmbiguous, "ambiguous reason preserved");

    // W49A hot is still a blocker (not lifted) - important for audit.
    in.lora_batch_active_ambiguous = false;
    in.w49a_hot_active = true;
    d = w134c::evaluate_eligibility(in);
    CHECK(!d.eligible, "w49a hot still blocks");
    CHECK(d.reason == Ineligible::W49aHotTier, "w49a reason");

    // B=4,K=4 => M=20 > kHardMaxSpecM(16): real MCapacity blocker (histogram will show it).
    in.w49a_hot_active = false;
    in.chain_k = 4;
    int32_t want4[4] = {4, 4, 4, 4};
    in.want_k = want4;
    d = w134c::evaluate_eligibility(in);
    CHECK(!d.eligible, "B=4,K=4 blocked by MCapacity");
    CHECK(d.reason == Ineligible::MCapacity, "MCapacity reason for B=4,K=4 (M=20>16)");
}

static int run_all() {
    test_root_row_helper();
    test_classify_with_root();
    test_random_20000();
    test_reject_hist();
    test_eligibility_lift();

    if (g_fail != 0) {
        std::fprintf(stderr, "[w136e] FAILED %d checks\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "[w136e] PASS\n");
    return 0;
}
} // namespace

int main() { return run_all(); }
