/* Wave-137-D: 99.9% Live Zero-Sync (2->1 host sync/step) CPU tests. 0% GPU.
 *
 * Fix 1 (NEFON_B4_ZERO_SYNC_PHASE_BARRIER, default OFF):
 *   - MTP gate stops BEFORE emitting a phase-change token (think_open/think_close and
 *     gate-specific inst_close when !expect_think) so no draft row can cross into a gated
 *     LoRA phase. Matches apply_speculative_phase_barrier semantics.
 *   - Adds AllSlotsGuaranteedInactive: when the barrier is armed and NO root row satisfies
 *     the gated phase, lora_batch_active_ is deterministically FALSE for all rows 0..M-1.
 *
 * Fix 2 (NEFON_B4_ZERO_SYNC_RAGGED_WANT_K, default OFF):
 *   - Per-slot want_k layout (row_off/M/pack/SpecSplice/replay) is bit-identical to legacy
 *     2-sync for non-uniform want_k (e.g. {2,2,0,2}, {2,1,2,2}, {0,2,0,1}, {3,1,2,0}).
 *
 * [T1] 20,000 random Think-phase homogeneous slot3a AnswerOnly/ThinkOnly trials with
 *      phase-barrier stop: AllSlotsGuaranteedInactive lifts 100% of Think-phase steps and
 *      lora_batch_active_ is 100.000% bit-identical (0 mismatches) vs legacy host loop.
 *      Fail-closed when root token transitions into gated phase (RootRowGuaranteedActive)
 *      or flag OFF (Ambiguous).
 * [T2] 20,000 random non-uniform want_k trials: row_off/M/pack_verify_draft_slot/
 *      SpecSplice per-slot clamp + post-Verify replay are 100.000% bit-identical to legacy 2-sync.
 * [T3] Settings registry uniqueness check (0 duplicates) for both new flags.
 */
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 33);
    }
    int below(int n) { return static_cast<int>(next() % static_cast<uint32_t>(n)); }
    bool coin() { return (next() & 1u) != 0u; }
};

namespace w = hf::nemochonk::w135c;
namespace w134c = hf::nemochonk::w134c;
namespace w132a = hf::nemochonk::w132a;
using w132a::RuntimeLoRASlotDesc;

constexpr int kSlots = 8;
constexpr int kRows = 16;
constexpr int kVocab = 1000;
constexpr int64_t kThinkOpen = 11, kThinkClose = 12, kInstOpen = 13, kInstClose = 14, kToolCalls = 15, kEos = 16;

struct MockCtrl {
    int32_t n_emit[kSlots] = {};
    int32_t want_k[kSlots] = {};
    int32_t slot_ids[kSlots] = {};
    int32_t out_draft_ids[kSlots][4] = {};
};

struct MockPkt {
    int32_t token_ids[kRows] = {};
    int32_t verify_draft_ids[kRows] = {};
    int32_t row_off[kSlots] = {};
    int32_t slot_dk[kSlots] = {};
    int32_t slot_ids[kSlots] = {};
    float decensor_mode_s[kRows] = {};
    uint8_t lora_phase[kRows] = {};
    const RuntimeLoRASlotDesc* row_tables[kRows] = {};
};

static w::Markers make_markers(bool expect_think, bool answer_skip_tool_calls) {
    w::Markers m{};
    m.think_open = kThinkOpen;
    m.think_close = kThinkClose;
    m.inst_open = kInstOpen;
    m.inst_close = kInstClose;
    m.tool_calls = kToolCalls;
    m.phase_eos = kEos;
    m.answer_skip_tool_calls = answer_skip_tool_calls;
    m.expect_think = expect_think;
    return m;
}

static uint8_t gate_bitmask(int gate) {
    if (gate == 1) return 1u << 1;
    if (gate == 2) return 1u << 2;
    return 0x7u;
}

// EXACT legacy host lora_batch_active_ computation (nemochonk_engine.cu:39768-39801):
// OR the phase bit over ALL rows (root k==0 + draft rows k>=1) using the REAL token ids.
static bool legacy_lora_batch_active(
    const w::Markers& m, int gate, int B,
    const uint8_t* phase0, const int64_t* pending,
    const int32_t* dk, const int32_t draft_ids[][w134c::kMaxDraftK])
{
    uint8_t batch_mask = 0u;
    for (int b = 0; b < B; ++b) {
        uint8_t ph = phase0[b];
        for (int k = 0; k <= dk[b]; ++k) {
            const int64_t tid = (k == 0) ? pending[b] : static_cast<int64_t>(draft_ids[b][k - 1]);
            ph = w::phase_step(ph, tid, m);
            batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
        }
    }
    return (batch_mask & gate_bitmask(gate)) != 0u;
}

static bool any_root_satisfies(const w::Markers& m, int gate, int B, const uint8_t* phase0, const int64_t* pending) {
    for (int b = 0; b < B; ++b) {
        if (w::root_row_satisfies_phase_gate(phase0[b], pending[b], m, gate)) return true;
    }
    return false;
}

// Gate-aware phase barrier (matches engine selection in w137d patch).
static void gate_phase_stop_tokens(const w::Markers& m, int gate, int32_t& tok_a, int32_t& tok_b) {
    tok_a = -1;
    tok_b = -1;
    if (gate == 1) {
        tok_a = static_cast<int32_t>(m.think_open);
    } else if (gate == 2) {
        tok_a = static_cast<int32_t>(m.think_close);
        const bool has_chat = (m.inst_open >= 0 && m.inst_close >= 0);
        if (!m.expect_think && has_chat) tok_b = static_cast<int32_t>(m.inst_close);
    } else {
        tok_a = static_cast<int32_t>(m.think_open);
        tok_b = static_cast<int32_t>(m.think_close);
    }
}

// Apply phase barrier to a draft chain (truncate BEFORE first phase-stop token).
static int apply_phase_barrier(const int32_t* ids, int n, int32_t tok_a, int32_t tok_b) {
    for (int i = 0; i < n; ++i) {
        if ((tok_a >= 0 && ids[i] == tok_a) || (tok_b >= 0 && ids[i] == tok_b)) return i;
    }
    return n;
}

// Reference: legacy 2-sync per-slot pack (uniform or ragged) + host replay.
static void legacy_pack_and_replay(
    const MockCtrl& dc, int B, const int32_t* want_k_per_slot, int vocab,
    const w::LivePhaseArgs& a, bool use_splice, const w::SpliceOverride& sp,
    int32_t token_ids[kRows], int32_t verify_draft_ids[kRows], int32_t row_off[kSlots], int32_t slot_dk[kSlots],
    float decensor_mode_s[kRows], uint8_t lora_phase[kRows], const RuntimeLoRASlotDesc* row_tables[kRows],
    uint8_t row_phase_post[kRows], bool row_decensor_post[kRows])
{
    std::memset(token_ids, 0, sizeof(int32_t) * kRows);
    std::fill(verify_draft_ids, verify_draft_ids + kRows, -1);
    std::fill(row_off, row_off + kSlots, 0);
    std::fill(slot_dk, slot_dk + kSlots, 0);
    std::fill(decensor_mode_s, decensor_mode_s + kRows, 0.0f);
    std::fill(lora_phase, lora_phase + kRows, uint8_t{0});
    std::fill(row_tables, row_tables + kRows, nullptr);
    std::fill(row_phase_post, row_phase_post + kRows, uint8_t{0});
    std::fill(row_decensor_post, row_decensor_post + kRows, false);

    // Compute row_off/M (ragged layout).
    int M = 0;
    for (int b = 0; b < B; ++b) {
        row_off[b] = M;
        M += 1 + std::max(0, want_k_per_slot[b]);
    }
    (void)M;

    // Per-slot effective dk (legacy host decision) then merge splice per legacy select() rule.
    int32_t merged_k[kSlots] = {};
    for (int b = 0; b < B; ++b) merged_k[b] = w::clamp_slot_n_emit(dc, b);
    if (use_splice) {
        w::resolve_splice_merge(dc, sp, merged_k);
    }

    // Build token_ids/verify_draft_ids as legacy host would (before sync).
    for (int b = 0; b < B; ++b) {
        const int K = want_k_per_slot[b];
        const int ro = row_off[b];
        token_ids[ro] = static_cast<int32_t>(a.slot[b].pending); // root row always exists
        if (K <= 0) {
            slot_dk[b] = 0;
            // Root-only: legacy host still computes row 0 phase/decensor.
            bool in_think = a.slot[b].think0;
            uint8_t ph = a.slot[b].phase0;
            const int64_t tid = a.slot[b].pending;
            if (a.do_decensor) {
                in_think = w::think_step(in_think, tid, a.m);
                decensor_mode_s[ro] = in_think ? a.dec_s_true : a.dec_s_false;
                row_decensor_post[ro] = in_think;
            }
            if (a.do_phase) {
                ph = w::phase_step(ph, tid, a.m);
                lora_phase[ro] = ph;
                row_phase_post[ro] = ph;
                if (a.per_row) {
                    row_tables[ro] = static_cast<const RuntimeLoRASlotDesc*>(
                        w::resolve_row_table(a.slot[b].desc, ph, a.slot[b].gate, a.slot[b].table));
                }
            }
            continue;
        }
        int32_t ids[w134c::kMaxDraftK];
        int dk_eff = 0;
        if (use_splice && merged_k[b] >= 2 && merged_k[b] <= K) {
            for (int j = 0; j < merged_k[b]; ++j) ids[j] = sp.suffix_ids[b][j];
            dk_eff = w134c::resolve_effective_dk(ids, merged_k[b], K, vocab);
        } else {
            for (int j = 0; j < K; ++j) ids[j] = dc.out_draft_ids[b][j];
            dk_eff = w134c::resolve_effective_dk(ids, dc.n_emit[b], K, vocab);
        }
        for (int j = 0; j < dk_eff; ++j) {
            token_ids[ro + j + 1] = ids[j];
            verify_draft_ids[ro + j] = ids[j];
        }
        slot_dk[b] = dk_eff;

        // Legacy host per-row loops (decensor/phase) over row_tok_hist (root + drafts).
        bool in_think = a.slot[b].think0;
        uint8_t ph = a.slot[b].phase0;
        for (int k = 0; k <= dk_eff; ++k) {
            const int64_t tid = (k == 0) ? a.slot[b].pending : static_cast<int64_t>(ids[k - 1]);
            if (a.do_decensor) {
                in_think = w::think_step(in_think, tid, a.m);
                decensor_mode_s[ro + k] = in_think ? a.dec_s_true : a.dec_s_false;
                row_decensor_post[ro + k] = in_think;
            }
            if (a.do_phase) {
                ph = w::phase_step(ph, tid, a.m);
                lora_phase[ro + k] = ph;
                row_phase_post[ro + k] = ph;
                if (a.per_row) {
                    row_tables[ro + k] = static_cast<const RuntimeLoRASlotDesc*>(
                        w::resolve_row_table(a.slot[b].desc, ph, a.slot[b].gate, a.slot[b].table));
                }
            }
        }
    }
}

static void test_phase_barrier_allslots_inactive() {
    // 20,000 random trials: homogeneous slot3a AnswerOnly/ThinkOnly with phase-barrier stop.
    // Proves: (a) AllSlotsGuaranteedInactive lifts 100% of Think-phase AnswerOnly steps
    // (root not in gated phase, barrier armed); (b) legacy lora_batch_active_ is 100.000%
    // bit-identical (0 mismatches) when classification is deterministic; (c) fail-closed when
    // root transitions into gated phase (RootRowGuaranteedActive) or flag OFF (Ambiguous).
    Lcg rng(137001);
    int trials = 0;
    int think_phase_answeronly_lifted = 0;
    int thinkonly_root_active = 0;
    int ambiguous_flag_off = 0;
    int ambiguous_root_cross = 0;
    int deterministic = 0;
    int mismatches = 0;

    for (int t = 0; t < 20000; ++t) {
        const int gate = (rng.coin() ? 1 : 2); // ThinkOnly or AnswerOnly
        const int B = 1 + rng.below(4);        // 1..4 slots
        const bool expect_think = (rng.below(20) != 0); // 95% true (think-mode production)
        const bool answer_skip_tool_calls = rng.coin();
        const w::Markers m = make_markers(expect_think, answer_skip_tool_calls);

        uint8_t phase0[kSlots] = {};
        int64_t pending[kSlots] = {};
        int32_t dk[kSlots] = {};
        int32_t draft_ids[kSlots][w134c::kMaxDraftK] = {};

        // Build a "Think-phase homogeneous" base: phase0 = Think (1) for all slots.
        // Pending token is usually a normal token (keeps phase in Think), but sometimes
        // a phase marker to exercise root-transition cases.
        for (int b = 0; b < B; ++b) {
            phase0[b] = 1u; // Think-phase homogeneous
            dk[b] = 1 + rng.below(4); // 1..4
            // pending: mostly normal tokens; sometimes think_close / think_open / inst_close.
            const int r = rng.below(100);
            if (r < 70) pending[b] = 100 + rng.below(800);      // normal
            else if (r < 80) pending[b] = kThinkClose;
            else if (r < 88) pending[b] = kThinkOpen;
            else if (r < 94) pending[b] = kInstClose;
            else if (r < 97) pending[b] = kInstOpen;
            else pending[b] = kEos;

            // Draft tokens: random mix including phase markers.
            for (int j = 0; j < dk[b]; ++j) {
                const int x = rng.below(100);
                if (x < 65) draft_ids[b][j] = static_cast<int32_t>(100 + rng.below(800));
                else if (x < 75) draft_ids[b][j] = static_cast<int32_t>(kThinkClose);
                else if (x < 82) draft_ids[b][j] = static_cast<int32_t>(kThinkOpen);
                else if (x < 88) draft_ids[b][j] = static_cast<int32_t>(kInstClose);
                else if (x < 93) draft_ids[b][j] = static_cast<int32_t>(kInstOpen);
                else if (x < 96) draft_ids[b][j] = static_cast<int32_t>(kToolCalls);
                else draft_ids[b][j] = static_cast<int32_t>(kEos);
            }
        }

        // Apply phase barrier (engine gate-aware tokens) to draft chains.
        int32_t tok_a = -1, tok_b = -1;
        gate_phase_stop_tokens(m, gate, tok_a, tok_b);
        int32_t barrier_dk[kSlots] = {};
        int32_t barrier_ids[kSlots][w134c::kMaxDraftK] = {};
        for (int b = 0; b < B; ++b) {
            barrier_dk[b] = apply_phase_barrier(draft_ids[b], dk[b], tok_a, tok_b);
            for (int j = 0; j < barrier_dk[b]; ++j) barrier_ids[b][j] = draft_ids[b][j];
            for (int j = barrier_dk[b]; j < w134c::kMaxDraftK; ++j) barrier_ids[b][j] = -1;
        }

        const bool root_hits = any_root_satisfies(m, gate, B, phase0, pending);
        const bool barrier_armed = true;
        const auto cls = w::classify_lora_batch_active_with_phase_barrier(
            /*phase_tracking=*/true, /*per_row_active=*/false, /*slot2_active=*/true,
            gate, root_hits, barrier_armed,
            m.expect_think, (m.inst_open >= 0 && m.inst_close >= 0), m.inst_close);

        const bool legacy_barrier = legacy_lora_batch_active(m, gate, B, phase0, pending, barrier_dk, barrier_ids);

        ++trials;
        if (!w::lora_batch_active_is_ambiguous(cls)) {
            ++deterministic;
            const bool det = w::lora_batch_active_deterministic_value(cls);
            if (det != legacy_barrier) ++mismatches;
        }

        // (a) Think-phase AnswerOnly, root does not satisfy gate => AllSlotsGuaranteedInactive.
        // Conservative exception: !expect_think && has_chat_markers means inst_close can enter
        // phase 2 and SpecSplice (http barrier) does not block inst_close, so stay Ambiguous.
        if (gate == 2 && !root_hits) {
            const bool inst_close_risk = (!m.expect_think && (m.inst_open >= 0 && m.inst_close >= 0) && m.inst_close >= 0);
            if (!inst_close_risk) {
                check(cls == w::LoraBatchActive::AllSlotsGuaranteedInactive,
                      "T1: AnswerOnly think-phase root-not-gated must be AllSlotsGuaranteedInactive");
                check(legacy_barrier == false,
                      "T1: AnswerOnly think-phase barriered legacy must be inactive");
                if (cls == w::LoraBatchActive::AllSlotsGuaranteedInactive) ++think_phase_answeronly_lifted;
            } else {
                check(cls == w::LoraBatchActive::Ambiguous,
                      "T1: AnswerOnly !expect_think+chat inst_close_risk => conservatively Ambiguous");
            }
        }

        // ThinkOnly: a think-phase root (phase0==1, pending not a phase-close) satisfies gate 1.
        if (gate == 1 && root_hits) {
            check(cls == w::LoraBatchActive::RootRowGuaranteedActive,
                  "T1: ThinkOnly root-in-gated-phase must be RootRowGuaranteedActive");
            check(legacy_barrier == true,
                  "T1: ThinkOnly root-in-gated-phase legacy must be active");
            if (cls == w::LoraBatchActive::RootRowGuaranteedActive) ++thinkonly_root_active;
        }

        // Fail-closed: flag OFF => Ambiguous when root does not satisfy gate.
        if (!root_hits) {
            const auto cls_off = w::classify_lora_batch_active_with_phase_barrier(
                true, false, true, gate, /*root_row_guaranteed_active=*/false, /*phase_barrier_armed=*/false,
                m.expect_think, (m.inst_open >= 0 && m.inst_close >= 0), m.inst_close);
            check(cls_off == w::LoraBatchActive::Ambiguous,
                  "T1: flag OFF + root-not-gated must remain Ambiguous (fail-closed)");
            if (cls_off == w::LoraBatchActive::Ambiguous) ++ambiguous_flag_off;
        }

        // Fail-closed: root transitions into gated phase is never classified as Inactive.
        if (root_hits) {
            check(cls != w::LoraBatchActive::AllSlotsGuaranteedInactive,
                  "T1: root-in-gated-phase must NOT be AllSlotsGuaranteedInactive");
            check(cls == w::LoraBatchActive::RootRowGuaranteedActive,
                  "T1: root-in-gated-phase must be RootRowGuaranteedActive");
            ++ambiguous_root_cross; // count checked root-cross cases
        }

        // Extra: if barrier is armed and classification is AllSlotsGuaranteedInactive,
        // verify NO draft token in barriered chain is a phase-entry token for this gate.
        if (cls == w::LoraBatchActive::AllSlotsGuaranteedInactive) {
            for (int b = 0; b < B; ++b) {
                check(!w::root_row_satisfies_phase_gate(phase0[b], pending[b], m, gate),
                      "T1: inactive classification requires root outside gate");
                for (int j = 0; j < barrier_dk[b]; ++j) {
                    const int32_t tok = barrier_ids[b][j];
                    check(!(tok_a >= 0 && tok == tok_a), "T1: barriered draft must not contain tok_a");
                    check(!(tok_b >= 0 && tok == tok_b), "T1: barriered draft must not contain tok_b");
                }
            }
        }
    }

    std::printf("[w137d][T1] trials=%d deterministic=%d mismatches=%d think_phase_answeronly_lifted=%d thinkonly_root_active=%d ambiguous_flag_off=%d root_cross_cases=%d\n",
                trials, deterministic, mismatches, think_phase_answeronly_lifted, thinkonly_root_active,
                ambiguous_flag_off, ambiguous_root_cross);
    check(trials == 20000, "T1: 20000 trials");
    check(mismatches == 0, "T1: 0 mismatches (100.000% bit-identical)");
    check(think_phase_answeronly_lifted > 0, "T1: lifted some AnswerOnly think-phase steps");
    check(ambiguous_flag_off > 0, "T1: exercised flag-off fail-closed");
    check(ambiguous_root_cross > 0, "T1: exercised root-cross fail-closed");
}

static void test_ragged_want_k_parity() {
    // 20,000 random trials: non-uniform want_k {2,2,0,2}, {2,1,2,2}, {0,2,0,1}, {3,1,2,0}, etc.
    // Verify row_off/M, pack_verify_draft_slot, SpecSplice per-slot clamp, and post-Verify
    // host replay are 100.000% bit-identical to legacy 2-sync.
    Lcg rng(137002);
    int trials = 0;
    int mismatches = 0;
    int splice_cases = 0;

    const int32_t patterns[][4] = {
        {2, 2, 0, 2},
        {2, 1, 2, 2},
        {0, 2, 0, 1},
        {3, 1, 2, 0},
        {1, 0, 3, 2},
        {0, 1, 0, 2},
        {4, 0, 1, 3},
        {2, 2, 2, 2}, // uniform control
        {0, 0, 1, 0},
        {3, 3, 2, 1},
    };

    for (int t = 0; t < 20000; ++t) {
        const int B = 1 + rng.below(4); // 1..4
        int32_t want_k[kSlots] = {};
        // 50% from fixed patterns, 50% random.
        if (rng.coin()) {
            const int p = rng.below(10);
            for (int b = 0; b < B; ++b) want_k[b] = patterns[p][b % 4];
        } else {
            for (int b = 0; b < B; ++b) want_k[b] = static_cast<int32_t>(rng.below(5)); // 0..4
        }
        // ensure at least one nonzero sometimes
        if (t < 8) {
            for (int b = 0; b < B && b < 4; ++b) want_k[b] = patterns[t % 10][b];
        }
        // Cap to M <= kRows (MAX_BATCH_SPEC_M=16).
        int Mcheck = 0;
        for (int b = 0; b < B; ++b) Mcheck += 1 + std::max(0, static_cast<int>(want_k[b]));
        while (Mcheck > kRows) {
            int bi = 0;
            for (int b = 1; b < B; ++b) if (want_k[b] > want_k[bi]) bi = b;
            if (want_k[bi] <= 0) break;
            --want_k[bi];
            Mcheck = 0;
            for (int b = 0; b < B; ++b) Mcheck += 1 + std::max(0, static_cast<int>(want_k[b]));
        }

        // Build ctrl (device-side draft result).
        MockCtrl dc{};
        for (int b = 0; b < B; ++b) {
            dc.want_k[b] = want_k[b];
            dc.slot_ids[b] = 100 + b;
            // n_emit can be <, ==, > want_k
            const int mode = rng.below(4);
            if (mode == 0) dc.n_emit[b] = std::max(0, want_k[b] - 1);
            else if (mode == 1) dc.n_emit[b] = want_k[b];
            else if (mode == 2) dc.n_emit[b] = want_k[b] + 1;
            else dc.n_emit[b] = rng.below(6);
            for (int j = 0; j < 4; ++j) {
                // mostly valid ids; sometimes invalid tail
                const int r = rng.below(100);
                if (r < 85) dc.out_draft_ids[b][j] = static_cast<int32_t>(10 + rng.below(kVocab - 20));
                else if (r < 92) dc.out_draft_ids[b][j] = -1;
                else dc.out_draft_ids[b][j] = static_cast<int32_t>(kVocab + rng.below(10)); // out of vocab
            }
        }

        // Splice override (randomly active).
        w::SpliceOverride sp{};
        const bool use_splice = rng.coin();
        if (use_splice) {
            sp.valid = true;
            sp.B = B;
            sp.keep_shape = rng.coin();
            // budget: random
            sp.budget = rng.below(8);
            for (int b = 0; b < B; ++b) {
                sp.slot_ids[b] = dc.slot_ids[b];
                sp.suffix_k[b] = static_cast<int32_t>(rng.below(5)); // 0..4
                // sometimes exceed want_k[b] (must be rejected by override_ok / clamp)
                if (rng.below(100) < 10) sp.suffix_k[b] = static_cast<int32_t>(want_k[b] + 1 + rng.below(2));
                for (int j = 0; j < 4; ++j) {
                    const int r = rng.below(100);
                    if (r < 90) sp.suffix_ids[b][j] = static_cast<int32_t>(20 + rng.below(kVocab - 30));
                    else sp.suffix_ids[b][j] = -1;
                }
            }
        }

        // Live phase args (for replay/pack parity).
        w::LivePhaseArgs a{};
        a.do_phase = true;
        a.per_row = false;
        a.splice = use_splice;
        a.m = make_markers(/*expect_think=*/true, /*answer_skip_tool_calls=*/true);
        a.sp = sp;
        for (int b = 0; b < B; ++b) {
            a.slot[b].pending = static_cast<int64_t>(10 + rng.below(900));
            a.slot[b].phase0 = static_cast<uint8_t>(rng.below(3)); // 0/1/2
            a.slot[b].think0 = (a.slot[b].phase0 == 1u);
        }

        // Legacy reference.
        int32_t ref_token_ids[kRows] = {};
        int32_t ref_verify[kRows] = {};
        int32_t ref_row_off[kSlots] = {};
        int32_t ref_slot_dk[kSlots] = {};
        float ref_dec_s[kRows] = {};
        uint8_t ref_lora_phase[kRows] = {};
        const RuntimeLoRASlotDesc* ref_row_tables[kRows] = {};
        uint8_t ref_phase_post[kRows] = {};
        bool ref_dec_post[kRows] = {};
        legacy_pack_and_replay(dc, B, want_k, kVocab, a, use_splice, sp,
                               ref_token_ids, ref_verify, ref_row_off, ref_slot_dk,
                               ref_dec_s, ref_lora_phase, ref_row_tables,
                               ref_phase_post, ref_dec_post);

        // W137-D ragged pack (per-slot want_k via slot_dk[b]).
        MockPkt pkt{};
        for (int b = 0; b < B; ++b) {
            pkt.slot_ids[b] = 100 + b;
            pkt.slot_dk[b] = want_k[b];
        }
        // row_off computed as engine does: sum(1+want_k[i])
        int M = 0;
        for (int b = 0; b < B; ++b) { pkt.row_off[b] = M; M += (1 + std::max(0, want_k[b])); }
        // init token_ids with pending (row 0) and -1 verify like engine
        for (int r = 0; r < kRows; ++r) pkt.verify_draft_ids[r] = -1;
        for (int b = 0; b < B; ++b) {
            const int ro = pkt.row_off[b];
            pkt.token_ids[ro] = static_cast<int32_t>(a.slot[b].pending);
        }
        // Host pre-computes phase/decensor for all rows (legacy loop) before pack kernel.
        // The pack kernel overwrites live rows for slots with slot_dk[b] > 0 and skips slot_dk[b] <= 0.
        for (int b = 0; b < B; ++b) {
            const int ro = pkt.row_off[b];
            const int K = want_k[b];
            bool in_think = a.slot[b].think0;
            uint8_t ph = a.slot[b].phase0;
            for (int k = 0; k <= K && (ro + k) < kRows; ++k) {
                const int64_t tid = (k == 0) ? a.slot[b].pending : int64_t{0}; // placeholder for drafts
                if (a.do_decensor) {
                    in_think = w::think_step(in_think, tid, a.m);
                    pkt.decensor_mode_s[ro + k] = in_think ? a.dec_s_true : a.dec_s_false;
                }
                if (a.do_phase) {
                    ph = w::phase_step(ph, tid, a.m);
                    pkt.lora_phase[ro + k] = ph;
                }
            }
        }

        // Call the actual pack function (per-slot K = pkt.slot_dk[b]).
        for (int b = 0; b < B; ++b) {
            const int K_b = pkt.slot_dk[b]; // per-slot want_k
            const int k_sp = (use_splice && sp.valid) ? w::resolve_splice_merge_slot(dc, sp, b) : 0;
            w::pack_verify_draft_slot_live(pkt, dc, b, K_b, kVocab, a, k_sp);
        }

        // Compare against reference (live rows 0..dk_eff per slot, the only consulted rows).
        bool ok = true;
        for (int b = 0; b < B; ++b) {
            if (pkt.row_off[b] != ref_row_off[b]) ok = false;
            if (pkt.slot_dk[b] != ref_slot_dk[b]) ok = false;
        }
        for (int b = 0; b < B; ++b) {
            const int ro = pkt.row_off[b];
            const int dk_eff = pkt.slot_dk[b];
            for (int k = 0; k <= dk_eff && (ro + k) < kRows; ++k) {
                const int r = ro + k;
                if (pkt.token_ids[r] != ref_token_ids[r]) ok = false;
                if (pkt.verify_draft_ids[r] != ref_verify[r]) ok = false;
                if (pkt.lora_phase[r] != ref_lora_phase[r]) ok = false;
            }
        }

        // Post-verify host replay parity (engine rebuilds row_phase_post from effective ids).
        for (int b = 0; b < B; ++b) {
            const int ro = pkt.row_off[b];
            const int dk_eff = pkt.slot_dk[b];
            w::replay_slot_rows(a.slot[b].phase0, a.slot[b].think0, a.slot[b].pending,
                                /*ids=*/pkt.token_ids + ro + 1, dk_eff, a.m,
                                /*do_decensor=*/false, /*do_phase=*/true,
                                [&](int k, bool /*in_think*/, uint8_t ph) {
                                    if (ph != ref_phase_post[ro + k]) ok = false;
                                });
        }

        // SpecSplice per-slot clamp check (w135c_splice_override_ok semantics).
        if (use_splice && sp.valid) {
            ++splice_cases;
            for (int b = 0; b < B; ++b) {
                const bool per_slot_ok = (sp.suffix_k[b] >= 0 && sp.suffix_k[b] <= want_k[b]);
                // The actual engine check is per-slot: suffix_k[b] <= want_k[b].
                // Also verify our clamp logic: merged k_sp must be <= want_k[b].
                const int k_sp = w::resolve_splice_merge_slot(dc, sp, b);
                if (per_slot_ok) {
                    check(k_sp <= want_k[b], "T2: splice merged k must be <= per-slot want_k");
                }
                // When not per_slot_ok, engine would reject the override (not take zero-sync splice).
                (void)per_slot_ok;
            }
        }

        if (!ok) {
            ++mismatches;
            if (mismatches <= 5) {
                std::printf("[w137d][T2] MISMATCH t=%d B=%d want_k={%d,%d,%d,%d}\n",
                            t, B, want_k[0], want_k[1], want_k[2], want_k[3]);
            }
        }
        ++trials;
    }

    std::printf("[w137d][T2] trials=%d mismatches=%d splice_cases=%d\n", trials, mismatches, splice_cases);
    check(trials == 20000, "T2: 20000 trials");
    check(mismatches == 0, "T2: 0 mismatches (100.000% bit-identical to legacy 2-sync)");
    check(splice_cases > 0, "T2: exercised splice cases");
}

static void test_ragged_eligibility() {
    // Fix 2: non-uniform want_k is eligible when ragged_want_k flag is on.
    w134c::EligibilityInput in{};
    in.flag_enabled = true;
    in.graph_draft_path = true;
    in.has_draft_ctrl = true;
    in.dev_emb = true;
    in.B = 4;
    const int32_t wk[4] = {2, 2, 0, 2};
    in.want_k = wk;
    in.chain_k = 2;
    in.batch_mtp_max_k = 4;
    in.max_spec_m = 16;
    in.max_chunk = 16;
    in.drafts_cap = 16;
    in.drafts_cap_applies = false;
    in.all_slots_live = true;
    in.ragged_want_k = false;

    auto d = w134c::evaluate_eligibility(in);
    check(!d.eligible && d.reason == w134c::Ineligible::NonUniformWantK,
          "T2b: ragged want_k rejected when flag OFF");

    in.ragged_want_k = true;
    d = w134c::evaluate_eligibility(in);
    check(d.eligible, "T2b: ragged want_k accepted when flag ON");
    check(d.M == (1+2) + (1+2) + (1+0) + (1+2), "T2b: ragged M is sum(1+want_k[b])");
    check(d.K == 2, "T2b: K is max want_k");

    // {2,1,2,2}
    const int32_t wk2[4] = {2, 1, 2, 2};
    in.want_k = wk2; in.chain_k = 2;
    d = w134c::evaluate_eligibility(in);
    check(d.eligible && d.M == 11, "T2b: {2,1,2,2} eligible M=11");

    // {0,2,0,1}
    const int32_t wk3[4] = {0, 2, 0, 1};
    in.want_k = wk3; in.chain_k = 2;
    d = w134c::evaluate_eligibility(in);
    check(d.eligible && d.M == 7, "T2b: {0,2,0,1} eligible M=7");

    // {3,1,2,0}
    const int32_t wk4[4] = {3, 1, 2, 0};
    in.want_k = wk4; in.chain_k = 3;
    d = w134c::evaluate_eligibility(in);
    check(d.eligible && d.M == 10, "T2b: {3,1,2,0} eligible M=10");

    // M capacity guard
    in.max_spec_m = 9;
    d = w134c::evaluate_eligibility(in);
    check(!d.eligible && d.reason == w134c::Ineligible::MCapacity, "T2b: M capacity reject");

    // drafts cap
    in.max_spec_m = 16;
    in.drafts_cap_applies = true;
    in.drafts_cap = 5; // total drafts = 6
    d = w134c::evaluate_eligibility(in);
    check(!d.eligible && d.reason == w134c::Ineligible::DraftsCapacity, "T2b: drafts cap reject");

    // chain_k cap
    in.drafts_cap = 2; // chain_k == 3 > 2
    d = w134c::evaluate_eligibility(in);
    check(!d.eligible && d.reason == w134c::Ineligible::DraftsCapacity, "T2b: chain_k cap reject");

    // uniform still works
    const int32_t wk_u[4] = {2, 2, 2, 2};
    in.want_k = wk_u; in.chain_k = 2; in.drafts_cap = 16; in.ragged_want_k = false;
    d = w134c::evaluate_eligibility(in);
    check(d.eligible && d.M == 12, "T2b: uniform still eligible when ragged flag off");

    std::printf("[w137d][T2b] ragged eligibility checks OK\n");
}

static void test_settings_registry() {
    // T3: settings registry uniqueness check (0 duplicates) for both new flags.
    const auto& specs = hf::settings::registry();
    int n_phase = 0;
    int n_ragged = 0;
    std::vector<std::string> names;
    names.reserve(specs.size());
    for (const auto& s : specs) {
        names.emplace_back(s.name);
        if (std::string_view(s.name) == "NEFON_B4_ZERO_SYNC_PHASE_BARRIER") {
            ++n_phase;
            check(s.type == hf::settings::Type::Bool, "T3: phase barrier is Bool");
            check(std::string_view(s.default_value) == "0", "T3: phase barrier default OFF");
        }
        if (std::string_view(s.name) == "NEFON_B4_ZERO_SYNC_RAGGED_WANT_K") {
            ++n_ragged;
            check(s.type == hf::settings::Type::Bool, "T3: ragged want_k is Bool");
            check(std::string_view(s.default_value) == "0", "T3: ragged want_k default OFF");
        }
    }
    check(n_phase == 1, "T3: NEFON_B4_ZERO_SYNC_PHASE_BARRIER exactly once");
    check(n_ragged == 1, "T3: NEFON_B4_ZERO_SYNC_RAGGED_WANT_K exactly once");

    std::sort(names.begin(), names.end());
    auto it = std::adjacent_find(names.begin(), names.end());
    if (it != names.end()) {
        std::printf("[w137d][T3] DUPLICATE: %s\n", it->c_str());
    }
    check(it == names.end(), "T3: no duplicate setting names");

    std::printf("[w137d][T3] settings registry OK (phase=%d ragged=%d total=%zu)\n",
                n_phase, n_ragged, specs.size());
}

} // namespace

int main() {
    std::printf("[w137d] Wave-137-D 99.9%% Live Zero-Sync CPU tests\n");
    test_phase_barrier_allslots_inactive();
    test_ragged_want_k_parity();
    test_ragged_eligibility();
    test_settings_registry();
    std::printf("[w137d] checks=%d fails=%d\n", g_checks, g_fails);
    if (g_fails != 0) {
        std::printf("[w137d] FAIL\n");
        return 1;
    }
    std::printf("[w137d] PASS\n");
    return 0;
}
