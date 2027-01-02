// Wave-135-C: Full-Live Zero-Sync (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE) CPU tests. 0% GPU.
//
// Exercises the ONE shared implementation (nemochonk_w135_c_zero_sync_live_phase.hpp) that the HIP kernel
// (w134c_pack_verify_draft_pkt_kernel, live_on branch), the engine host post-Verify-sync replay and this
// oracle use, against INDEPENDENT literal transcriptions of the legacy host code:
//
//   [T1] settings_registry: unique names, the W135-C flag is Bool + default "0" + not reserved, and the
//        W134-C <-> NEFON_B4_SPECSPLICE_K4 conflict text mentions the W135-C lift.
//   [T2] eligibility: the new Ineligible::LoraBatchActiveAmbiguous fires only when set (W134-C default
//        behaviour untouched), and the engine's live-phase mapping lifts decensor / per-row LoRA / splice
//        while keeping the ambiguous-LoRA and bad-splice corners closed.
//   [T3] classify_lora_batch_active: the full determinism matrix (graph-key safety).
//   [T4] think_step / phase_step: parity with the legacy host loops over random markers, states and token
//        ids (all of [THINK], [/THINK], [INST], [/INST], eos, [TOOL_CALLS], absent markers, both flags).
//   [T5] device pack vs legacy host loop: 100% bit-exact decensor_mode_s (float bits), lora_phase,
//        row_tables (pointer identity vs w132a::resolve_row), token_ids / verify_draft_ids / slot_dk over
//        mixed slot3a / slot3b / Base cohorts, n_emit < K, n_emit > K, invalid tails, masked slots,
//        SpecSplice merged / MTP mixed, keep_shape, budget pressure, all B x K shapes (>= 10k trials).
//   [T6] SpecSplice merge: array form == per-slot prefix form == literal b4_splice::Round::select.
//   [T7] post-Verify-sync host replay: 10,000 random transitions -- committed batch_slot_phase_ /
//        batch_slot_decensor_think_ bit-exact vs the legacy commit row_*_post[ro + acc].
//   [T8] all-off LivePhaseArgs == W134-C pack_verify_draft_slot (bit-identical when the sub-flag is off).
//   [T9] Telemetry defaults.
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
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

// Deterministic PRNG (no <random> header dependency, reproducible across libstdc++ versions).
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

constexpr int kSlots = 8;   // MAX_BATCH_SLOTS
constexpr int kRows = 16;   // MAX_BATCH_SPEC_M
constexpr int kVocab = 1000;
// Marker token ids inside the vocab.
constexpr int64_t kThinkOpen = 11, kThinkClose = 12, kInstOpen = 13, kInstClose = 14, kToolCalls = 15, kEos = 16;
constexpr int kNTables = 3;  // tables[0] = base (nullptr), [1] = slot3a adapter, [2] = slot3b adapter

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

// ---- LEGACY ORACLES: literal transcriptions of nemochonk_engine.cu forward_batch_verify -------------

struct LegacyMarkers {
    int64_t think_open = -1, think_close = -1, inst_open = -1, inst_close = -1, tool_calls_id = -1, phase_eos_id = -1;
    bool lora_answer_skip_tool_calls = false;
    bool lora_expect_think_ = false;
};

w::Markers to_w135c(const LegacyMarkers& l) {
    w::Markers m{};
    m.think_open = l.think_open;
    m.think_close = l.think_close;
    m.inst_open = l.inst_open;
    m.inst_close = l.inst_close;
    m.tool_calls = l.tool_calls_id;
    m.phase_eos = l.phase_eos_id;
    m.answer_skip_tool_calls = l.lora_answer_skip_tool_calls;
    m.expect_think = l.lora_expect_think_;
    return m;
}

// `if (has_decensor_loaded())` loop, one slot.
void legacy_decensor_rows(const LegacyMarkers& mk, bool in_think0, const int64_t* row_tok, int n_rows, bool* out) {
    bool in_think = in_think0;
    for (int k = 0; k <= n_rows; ++k) {
        const int64_t tid = row_tok[k];
        if (mk.think_open >= 0 && tid == mk.think_open) {
            in_think = true;
        } else if (mk.think_close >= 0 && tid == mk.think_close) {
            in_think = false;
        }
        out[k] = in_think;
    }
}

// `(per_row_active_ || has_effective_runtime_lora()) && ...` loop, one slot; returns the batch_mask bits.
uint8_t legacy_phase_rows(const LegacyMarkers& mk, uint8_t ph0, const int64_t* row_tok, int n_rows, uint8_t* out) {
    const bool has_chat_markers = (mk.inst_open >= 0 && mk.inst_close >= 0);
    uint8_t ph = ph0;
    uint8_t mask = 0;
    for (int k = 0; k <= n_rows; ++k) {
        const int64_t tid = row_tok[k];
        if (mk.think_open >= 0 && tid == mk.think_open) {
            ph = 1u;
        } else if (mk.think_close >= 0 && tid == mk.think_close) {
            ph = 2u;
        } else if (mk.lora_answer_skip_tool_calls && mk.tool_calls_id >= 0 && tid == mk.tool_calls_id) {
            ph = 0u;
        } else if (has_chat_markers) {
            if (tid == mk.inst_open || (mk.phase_eos_id >= 0 && tid == mk.phase_eos_id)) {
                ph = 0u;
            } else if (tid == mk.inst_close) {
                ph = mk.lora_expect_think_ ? 0u : 2u;
            }
        }
        out[k] = ph;
        mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
    }
    return mask;
}

// Legacy NemoChonkEngine::set_row_table(row, slot, phase) body.
const RuntimeLoRASlotDesc* legacy_set_row_table(
    RuntimeLoRASlotDesc desc, uint8_t phase, const std::vector<uint32_t>& gates,
    const std::vector<const RuntimeLoRASlotDesc*>& tables) {
    const auto gate = desc.lora_idx ? gates[size_t(desc.lora_idx - 1)] : 0u;
    return w132a::resolve_row(desc, phase, gate, tables.data());
}

// Legacy b4_splice::Round::select, skip == false branch, on the post-Draft-sync draft_mtp_batch result.
// Returns merged k per slot (`merged_k`) and the merged ids (`ids`).
void legacy_select(int B, int budget, bool keep_shape, const MockCtrl& dc, const w::SpliceOverride& sp,
                   int* merged_k, int32_t (*ids)[4]) {
    int result_k[kSlots] = {};
    for (int b = 0; b < B; ++b) {
        result_k[b] = w134c::clamp_n_emit(dc.n_emit[b], dc.want_k[b]);  // draft_mtp_batch: res.draft_k
        for (int j = 0; j < 4; ++j) ids[b][j] = dc.out_draft_ids[b][j];
    }
    for (int b = 0; b < B; ++b) budget -= result_k[b];
    for (int b = 0; b < B; ++b) {
        const int old = result_k[b];
        int& k = merged_k[b];
        k = sp.suffix_k[b];
        k = std::min(k, old + (keep_shape ? 0 : std::max(0, budget)));
        if (k < 2 || (keep_shape && k != old) || budget < 0) {
            k = 0;
            continue;
        }
        budget += old - k;
        result_k[b] = k;
        std::copy_n(sp.suffix_ids[b], k, ids[b]);
    }
}

// Legacy forward_batch_verify "drop an invalid draft tail" on top of clamp(draft_k, 0, max_k) with max_k >= K.
int legacy_verify_dk(const int32_t* ids_b, int dk) {
    for (int k = 0; k < dk; ++k) {
        if (ids_b[k] < 0 || ids_b[k] >= kVocab) return k;
    }
    return dk;
}

// ---- scenario model shared by [T5] / [T7] -----------------------------------------------------------

struct Scenario {
    int B = 0, K = 0;
    MockCtrl dc{};
    MockPkt pkt{};                 // host-built fixed layout (placeholder draft rows), as the engine uploads it
    int64_t pending[kSlots] = {};  // sanitized
    bool masked[kSlots] = {};
    LegacyMarkers lm{};
    bool do_decensor = false, do_phase = false, per_row = false;
    float s_false = 0.f, s_true = 0.f;
    uint8_t phase0[kSlots] = {};
    bool think0[kSlots] = {};
    RuntimeLoRASlotDesc desc[kSlots] = {};
    std::vector<uint32_t> gates;                       // per adapter (index lora_idx - 1)
    std::vector<const RuntimeLoRASlotDesc*> tables;    // [kNTables]
    bool splice = false;
    w::SpliceOverride sp{};
};

Scenario random_scenario(Lcg& rng, int B, int K) {
    Scenario s{};
    s.B = B;
    s.K = K;
    s.gates.assign(size_t(kNTables), 0u);
    s.tables.assign(size_t(kNTables), nullptr);
    // Adapter tables: distinct non-null pointers so pointer identity is observable.
    static RuntimeLoRASlotDesc storage[kNTables][4];
    for (int t = 1; t < kNTables; ++t) s.tables[size_t(t)] = &storage[t][0];
    for (int t = 0; t < kNTables - 1; ++t) s.gates[size_t(t)] = static_cast<uint32_t>(rng.below(3));  // 0/1/2
    for (int b = 0; b < B; ++b) {
        s.dc.want_k[b] = K;
        s.dc.slot_ids[b] = 3 + b;
        const int r = rng.below(10);
        s.dc.n_emit[b] = (r < 2) ? -1 + rng.below(2)  // -1 / 0
                        : (r < 6) ? rng.below(K + 1)   // 0..K (n_emit < K included)
                                  : K + rng.below(2);   // K / K+1 (clamp)
        for (int j = 0; j < 4; ++j) {
            const int x = rng.below(40);
            s.dc.out_draft_ids[b][j] = (x == 0) ? -1 : (x == 1) ? kVocab : rng.below(kVocab);
        }
        int64_t p = rng.below(kVocab);
        if (rng.below(12) == 0) p = rng.coin() ? -5 : kVocab + 3;  // out-of-vocab pending -> sanitized to 0
        s.pending[b] = (p < 0 || p >= kVocab) ? 0 : p;
        s.masked[b] = (rng.below(8) == 0);
        s.phase0[b] = static_cast<uint8_t>(rng.below(3));
        s.think0[b] = rng.coin();
        // Cohort: Base (no LoRA) / slot3a (adapter 1) / slot3b (adapter 2); enabled+rank per can_unpark.
        const int cohort = rng.below(3);
        if (cohort > 0) {
            s.desc[b] = RuntimeLoRASlotDesc{static_cast<uint8_t>(cohort), static_cast<uint8_t>(1 + rng.below(64)),
                                            static_cast<uint8_t>(rng.coin() ? 1 : 0), 0};
        }
    }
    // Markers: mostly present, sometimes absent (-1).
    s.lm.think_open = rng.below(8) == 0 ? -1 : kThinkOpen;
    s.lm.think_close = rng.below(8) == 0 ? -1 : kThinkClose;
    s.lm.inst_open = rng.below(4) == 0 ? -1 : kInstOpen;
    s.lm.inst_close = rng.below(4) == 0 ? -1 : kInstClose;
    s.lm.tool_calls_id = rng.below(4) == 0 ? -1 : kToolCalls;
    s.lm.phase_eos_id = rng.below(4) == 0 ? -1 : kEos;
    s.lm.lora_answer_skip_tool_calls = rng.coin();
    s.lm.lora_expect_think_ = rng.coin();
    s.do_decensor = rng.coin();
    s.do_phase = rng.coin();
    s.per_row = s.do_phase && rng.coin();
    s.s_false = rng.coin() ? 0.0f : 0.25f + 0.5f * static_cast<float>(rng.below(8));
    s.s_true = rng.coin() ? 0.0f : 0.1f * static_cast<float>(1 + rng.below(9));
    s.splice = rng.coin();
    s.sp.valid = true;
    s.sp.B = B;
    s.sp.budget = rng.below(13);
    s.sp.keep_shape = rng.coin();
    for (int b = 0; b < B; ++b) {
        s.sp.slot_ids[b] = s.dc.slot_ids[b];
        s.sp.suffix_k[b] = (K >= 2 && rng.below(3) != 0) ? 2 + rng.below(K - 1) : 0;  // 0 or 2..K (eligibility: <= K)
        for (int j = 0; j < 4; ++j) s.sp.suffix_ids[b][j] = rng.below(kVocab);
    }
    // Host-built fixed layout, exactly like forward_batch_verify on a zero-sync step: the packet rows AND
    // the two host loops' per-row outputs over the HOST row_tok_hist (row 0 = pending, draft rows = the
    // placeholder 0 the host uploads when the ids are still on device). This is what gets uploaded.
    int M = 0;
    for (int r = 0; r < kRows; ++r) s.pkt.verify_draft_ids[r] = w134c::kInvalidDraftId;
    for (int b = 0; b < B; ++b) {
        s.pkt.slot_ids[b] = s.dc.slot_ids[b];
        s.pkt.row_off[b] = M;
        s.pkt.slot_dk[b] = s.masked[b] ? 0 : K;
        s.pkt.token_ids[M] = static_cast<int32_t>(s.pending[b]);
        for (int k = 1; k <= K; ++k) s.pkt.token_ids[M + k] = 0;  // placeholder draft rows
        int64_t row_tok[5] = {s.pending[b], 0, 0, 0, 0};
        bool th[5] = {};
        uint8_t ph[5] = {};
        if (s.do_decensor) legacy_decensor_rows(s.lm, s.think0[b], row_tok, K, th);
        if (s.do_phase) legacy_phase_rows(s.lm, s.phase0[b], row_tok, K, ph);
        for (int k = 0; k <= K; ++k) {
            if (s.do_decensor) s.pkt.decensor_mode_s[M + k] = th[k] ? s.s_true : s.s_false;
            if (s.do_phase) {
                s.pkt.lora_phase[M + k] = ph[k];
                if (s.per_row) {
                    const auto gate = s.desc[b].lora_idx ? s.gates[size_t(s.desc[b].lora_idx - 1)] : 0u;
                    s.pkt.row_tables[M + k] = w132a::resolve_row(s.desc[b], ph[k], gate, s.tables.data());
                }
            }
        }
        M += K + 1;
    }
    return s;
}

w::LivePhaseArgs build_args(const Scenario& s) {
    w::LivePhaseArgs a{};
    a.do_decensor = s.do_decensor;
    a.do_phase = s.do_phase;
    a.per_row = s.per_row;
    a.splice = s.splice;
    a.dec_s_false = s.s_false;
    a.dec_s_true = s.s_true;
    a.m = to_w135c(s.lm);
    a.sp = s.sp;
    for (int b = 0; b < s.B; ++b) {
        auto& c = a.slot[b];
        c.pending = s.pending[b];
        c.phase0 = s.phase0[b];
        c.think0 = s.think0[b];
        c.desc = s.desc[b];
        c.gate = s.desc[b].lora_idx ? s.gates[size_t(s.desc[b].lora_idx - 1)] : 0u;
        c.table = s.desc[b].lora_idx ? s.tables[size_t(s.desc[b].lora_idx)] : nullptr;
    }
    return a;
}

// ---- [T1] -----------------------------------------------------------------------------------------

void test_settings_registry() {
    std::set<std::string_view> names;
    const hf::settings::Spec* spec = nullptr;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry: duplicate setting name");
        if (nm == w::kEnvName) spec = &s;
    }
    check(spec != nullptr, "NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE must be registered");
    if (spec) {
        check(spec->type == hf::settings::Type::Bool, "W135-C flag must be Bool");
        check(std::string_view(spec->default_value) == "0", "W135-C flag MUST default to \"0\" (legacy bit-identical)");
        check(!spec->reserved, "W135-C flag must be wired (not reserved)");
        check(std::string_view(spec->doc).find("Wave-135-C") != std::string_view::npos, "W135-C doc string");
        check(std::string_view(spec->doc).find("NEFON_B4_ZERO_SYNC_DRAFT_VERIFY") != std::string_view::npos,
              "W135-C doc names its W134-C parent flag");
    }
    bool conflict = false;
    for (const auto& c : hf::settings::conflicts()) {
        const std::string_view a(c.a), b(c.b);
        if ((a == w134c::kEnvName && b == "NEFON_B4_SPECSPLICE_K4") ||
            (b == w134c::kEnvName && a == "NEFON_B4_SPECSPLICE_K4")) {
            conflict = true;
            check(std::string_view(c.message).find(w::kEnvName) != std::string_view::npos,
                  "W134-C/SpecSplice conflict text mentions the W135-C lift");
        }
    }
    check(conflict, "Conflict(NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, NEFON_B4_SPECSPLICE_K4) must be registered");
    std::printf("[T1] settings_registry unique (%zu total), W135-C Bool + default \"0\", conflict text updated\n",
                names.size());
}

// ---- [T2] -----------------------------------------------------------------------------------------

w134c::EligibilityInput eligible_input(int B, int K) {
    w134c::EligibilityInput in{};
    in.flag_enabled = true;
    in.graph_draft_path = true;
    in.has_draft_ctrl = true;
    in.dev_emb = true;
    in.B = B;
    in.chain_k = K;
    static std::vector<int32_t> wk;
    wk.assign(8, K);  // uniform want_k == K
    in.want_k = wk.data();
    in.batch_mtp_max_k = 3;
    in.max_spec_m = 16;
    in.max_chunk = 512;
    in.drafts_cap = 12;
    in.drafts_cap_applies = true;
    in.all_slots_live = true;
    return in;
}

void test_eligibility() {
    using w134c::EligibilityInput;
    using w134c::Ineligible;
    const auto reason_of = [](const EligibilityInput& in) { return w134c::evaluate_eligibility(in).reason; };
    // W134-C defaults are untouched by the new field (never set -> false).
    for (int B = 1; B <= 4; ++B) {
        for (int K = 1; K <= 3; ++K) {
            auto in = eligible_input(B, K);
            check(w134c::evaluate_eligibility(in).eligible, "eligible grid cell (live field default false)");
            in.decensor_loaded = true;
            check(reason_of(in) == Ineligible::DecensorLoaded, "W134-C only: decensor still ineligible");
            in = eligible_input(B, K);
            in.per_row_phase_lora = true;
            check(reason_of(in) == Ineligible::PerRowLoraPhase, "W134-C only: per-row LoRA still ineligible");
            in = eligible_input(B, K);
            in.host_splice_enabled = true;
            check(reason_of(in) == Ineligible::HostSpliceEnabled, "W134-C only: splice still ineligible");
        }
    }
    // Engine live-phase mapping (draft_mtp_batch with the sub-flag on): decensor / per-row / splice lifted,
    // ambiguous-LoRA and bad-splice stay closed, with the legacy reason precedence preserved.
    {
        auto in = eligible_input(4, 3);
        in.decensor_loaded = false;             // lifted
        in.per_row_phase_lora = false;          // lifted
        in.lora_batch_active_ambiguous = true;  // single slot-2 adapter gated Think/Answer
        in.host_splice_enabled = false;         // lifted (suffix published, suffix_k <= K)
        check(!w134c::evaluate_eligibility(in).eligible, "ambiguous lora_batch_active_ -> ineligible");
        check(reason_of(in) == Ineligible::LoraBatchActiveAmbiguous, "reason LoraBatchActiveAmbiguous");
        in.w49a_hot_active = true;
        check(reason_of(in) == Ineligible::LoraBatchActiveAmbiguous, "LoraBatchActiveAmbiguous precedes W49aHotTier");
        in.lora_batch_active_ambiguous = false;
        check(reason_of(in) == Ineligible::W49aHotTier, "W49aHotTier after the ambiguous gate");
        in.w49a_hot_active = false;
        in.host_splice_enabled = true;          // suffix missing / mismatched / longer than K
        check(reason_of(in) == Ineligible::HostSpliceEnabled, "bad splice suffix -> HostSpliceEnabled");
        in.host_splice_enabled = false;
        check(w134c::evaluate_eligibility(in).eligible, "live phase: decensor + per-row + splice all lifted");
        in.all_slots_live = false;
        check(reason_of(in) == Ineligible::SlotDone, "SlotDone still precedes the lifted gates");
    }
    // Name coverage: the 13 legacy enumerators + the new one.
    int named = 0;
    for (int r = 0; r <= static_cast<int>(Ineligible::LoraBatchActiveAmbiguous); ++r) {
        const char* n = w134c::ineligible_name(static_cast<Ineligible>(r));
        check(n != nullptr && n[0] != '\0' && std::strcmp(n, "unknown") != 0, "ineligible_name covers all");
        ++named;
    }
    check(named == 14, "14 Ineligible enumerators (13 + LoraBatchActiveAmbiguous)");
    check(std::string_view(w134c::ineligible_name(Ineligible::HostSpliceEnabled)) == "host_splice_enabled",
          "HostSpliceEnabled value unchanged (appended, not inserted)");
    std::printf("[T2] eligibility: W134-C defaults intact, live-phase lift, ambiguous-LoRA / bad-splice closed\n");
}

// ---- [T3] -----------------------------------------------------------------------------------------

void test_lora_batch_active_matrix() {
    using w::LoraBatchActive;
    // !phase_tracking -> the host loop's else-branch sets lora_batch_active_ = false regardless.
    for (int pr = 0; pr < 2; ++pr)
        for (int s2 = 0; s2 < 2; ++s2)
            for (int g = 0; g < 3; ++g)
                check(w::classify_lora_batch_active(false, pr != 0, s2 != 0, g) == LoraBatchActive::AlwaysFalse,
                      "no phase tracking -> always false");
    // phase_tracking on.
    for (int s2 = 0; s2 < 2; ++s2)
        for (int g = 0; g < 3; ++g)
            check(w::classify_lora_batch_active(true, true, s2 != 0, g) == LoraBatchActive::AlwaysTrue,
                  "per_row -> always true");
    for (int g = 0; g < 3; ++g)
        check(w::classify_lora_batch_active(true, false, false, g) == LoraBatchActive::AlwaysFalse,
              "no slot-2 adapter -> always false");
    check(w::classify_lora_batch_active(true, false, true, 0) == LoraBatchActive::GateAllTrue, "gate All -> true");
    check(w::classify_lora_batch_active(true, false, true, 1) == LoraBatchActive::Ambiguous, "gate Think -> ambiguous");
    check(w::classify_lora_batch_active(true, false, true, 2) == LoraBatchActive::Ambiguous, "gate Answer -> ambiguous");
    // The engine's lora_batch_active_ formula, evaluated over every reachable per-row phase set, agrees with
    // the classification for every NON-ambiguous class (graph-key safety proof by enumeration).
    auto legacy_formula = [](bool per_row, bool s2, int gate, uint8_t mask) {
        const uint8_t gb = gate == 0 ? 0x7u : (gate == 1 ? 0x2u : 0x4u);
        return per_row || (s2 && ((mask & gb) != 0u));
    };
    for (int pr = 0; pr < 2; ++pr)
        for (int s2 = 0; s2 < 2; ++s2)
            for (int g = 0; g < 3; ++g) {
                const auto cls = w::classify_lora_batch_active(true, pr != 0, s2 != 0, g);
                if (cls == LoraBatchActive::Ambiguous) continue;
                const bool want = (cls == LoraBatchActive::AlwaysTrue || cls == LoraBatchActive::GateAllTrue);
                // Reachable masks: any non-empty subset of bits {0,1,2} (batch_mask |= 1 << min(ph, 2), ph in 0..2).
                for (uint8_t mask = 1; mask <= 7; mask = static_cast<uint8_t>(mask + 1)) {
                    check(legacy_formula(pr != 0, s2 != 0, g, mask) == want, "legacy formula == classification");
                }
            }
    std::printf("[T3] lora_batch_active_ determinism matrix + legacy formula enumeration\n");
}

// ---- [T4] -----------------------------------------------------------------------------------------

void test_step_functions() {
    Lcg rng(13504u);
    int think_cases = 0, phase_cases = 0;
    for (int t = 0; t < 20000; ++t) {
        LegacyMarkers lm{};
        lm.think_open = rng.below(6) == 0 ? -1 : kThinkOpen;
        lm.think_close = rng.below(6) == 0 ? -1 : kThinkClose;
        lm.inst_open = rng.below(4) == 0 ? -1 : kInstOpen;
        lm.inst_close = rng.below(4) == 0 ? -1 : kInstClose;
        lm.tool_calls_id = rng.below(4) == 0 ? -1 : kToolCalls;
        lm.phase_eos_id = rng.below(4) == 0 ? -1 : kEos;
        lm.lora_answer_skip_tool_calls = rng.coin();
        lm.lora_expect_think_ = rng.coin();
        const auto m = to_w135c(lm);
        // Token ids: every marker, neighbours, and random vocab ids.
        std::vector<int64_t> tids = {kThinkOpen,      kThinkClose, kInstOpen,     kInstClose, kToolCalls, kEos,
                                     kThinkOpen + 1,  kThinkClose - 1, kInstOpen + 7, 0, 1, kVocab - 1};
        for (int i = 0; i < 6; ++i) tids.push_back(rng.below(kVocab));
        for (int64_t tid : tids) {
            {   // decensor think-state: one row
                bool in_think = rng.coin();
                int64_t row[1] = {tid};
                bool leg = false;
                legacy_decensor_rows(lm, in_think, row, 0, &leg);
                check(w::think_step(in_think, tid, m) == leg, "think_step == legacy decensor loop");
                ++think_cases;
            }
            {   // LoRA phase: one row
                uint8_t ph = static_cast<uint8_t>(rng.below(3));
                int64_t row[1] = {tid};
                uint8_t leg = 0;
                legacy_phase_rows(lm, ph, row, 0, &leg);
                check(w::phase_step(ph, tid, m) == leg, "phase_step == legacy LoRA loop");
                ++phase_cases;
            }
        }
    }
    // Row-table predicate == w132a::resolve_row != nullptr, exhaustively over the desc fields that matter.
    std::vector<const RuntimeLoRASlotDesc*> tables(kNTables, nullptr);
    static RuntimeLoRASlotDesc storage = {1, 8, 1, 0};
    tables[1] = &storage;
    for (int en = 0; en < 2; ++en)
        for (int rk = 0; rk < 2; ++rk)
            for (int idx = 0; idx < kNTables; ++idx)
                for (int ph = 0; ph < 3; ++ph)
                    for (uint32_t gate = 0; gate < 3; ++gate) {
                        const RuntimeLoRASlotDesc d{static_cast<uint8_t>(idx), static_cast<uint8_t>(rk),
                                                    static_cast<uint8_t>(en), 0};
                        const RuntimeLoRASlotDesc* want = w132a::resolve_row(d, static_cast<uint8_t>(ph), gate, tables.data());
                        const void* got = w::resolve_row_table(d, static_cast<uint8_t>(ph), gate, tables[size_t(idx)]);
                        check(got == static_cast<const void*>(want), "resolve_row_table == w132a::resolve_row");
                    }
    std::printf("[T4] think_step (%d cases) / phase_step (%d cases) / row-table predicate exhaustive\n",
                think_cases, phase_cases);
}

// ---- [T5] -----------------------------------------------------------------------------------------

void test_device_pack_parity() {
    Lcg rng(13505u);
    int trials = 0, splice_merged_slots = 0, short_draft_slots = 0, masked_slots = 0;
    bool all_ok = true;
    for (int t = 0; t < 12000; ++t) {
        const int B = 1 + rng.below(4);
        const int K = 1 + rng.below(3);
        Scenario s = random_scenario(rng, B, K);
        const auto a = build_args(s);
        // ---- device pack (what w134c_pack_verify_draft_pkt_kernel writes per thread) ----
        MockPkt dev = s.pkt;
        for (int b = 0; b < B; ++b) {
            const int k_sp = a.splice ? w::resolve_splice_merge_slot(s.dc, a.sp, b) : 0;
            w::pack_verify_draft_slot_live(dev, s.dc, b, K, kVocab, a, k_sp);
        }
        // ---- legacy host path oracle ----
        int merged_k[kSlots] = {};
        int32_t eff[kSlots][4] = {};
        if (s.splice) {
            legacy_select(B, s.sp.budget, s.sp.keep_shape, s.dc, s.sp, merged_k, eff);
        } else {
            for (int b = 0; b < B; ++b) {
                merged_k[b] = 0;
                for (int j = 0; j < 4; ++j) eff[b][j] = s.dc.out_draft_ids[b][j];
            }
        }
        bool ok = true;
        for (int b = 0; b < B && ok; ++b) {
            const int ro = s.pkt.row_off[b];
            // Legacy verify: dk = clamp(draft_k[b], 0, max_k) then drop the invalid tail.
            const int dk_pub = s.splice && merged_k[b] > 0 ? merged_k[b] : w134c::clamp_n_emit(s.dc.n_emit[b], K);
            const int dk_eff = s.pkt.slot_dk[b] > 0 ? legacy_verify_dk(eff[b], dk_pub) : 0;
            // Draft rows.
            for (int j = 0; j < K; ++j) {
                const int32_t want_tok = j < dk_eff ? eff[b][j] : 0;
                const int32_t want_vd = j < dk_eff ? eff[b][j] : w134c::kInvalidDraftId;
                ok = ok && dev.token_ids[ro + j + 1] == want_tok && dev.verify_draft_ids[ro + j] == want_vd;
            }
            ok = ok && dev.slot_dk[b] == dk_eff;
            // Per-row think / phase / row_tables over rows 0..dk_eff (row 0 = pending).
            int64_t row_tok[5] = {s.pending[b], 0, 0, 0, 0};
            for (int j = 0; j < dk_eff; ++j) row_tok[1 + j] = eff[b][j];
            bool leg_th[5] = {};
            uint8_t leg_ph[5] = {};
            if (s.do_decensor) legacy_decensor_rows(s.lm, s.think0[b], row_tok, dk_eff, leg_th);
            if (s.do_phase) legacy_phase_rows(s.lm, s.phase0[b], row_tok, dk_eff, leg_ph);
            for (int k = 0; k <= dk_eff; ++k) {
                if (s.do_decensor) {
                    const float want = leg_th[k] ? s.s_true : s.s_false;
                    ok = ok && std::memcmp(&dev.decensor_mode_s[ro + k], &want, sizeof(float)) == 0;
                } else {
                    ok = ok && dev.decensor_mode_s[ro + k] == s.pkt.decensor_mode_s[ro + k];  // untouched
                }
                if (s.do_phase) {
                    ok = ok && dev.lora_phase[ro + k] == leg_ph[k];
                    if (s.per_row) {
                        const RuntimeLoRASlotDesc* want =
                            legacy_set_row_table(s.desc[b], leg_ph[k], s.gates, s.tables);
                        ok = ok && dev.row_tables[ro + k] == want;
                    } else {
                        ok = ok && dev.row_tables[ro + k] == s.pkt.row_tables[ro + k];  // untouched
                    }
                } else {
                    ok = ok && dev.lora_phase[ro + k] == s.pkt.lora_phase[ro + k];  // untouched
                }
            }
            // Dead rows keep the uploaded placeholders in every array.
            for (int k = dk_eff + 1; k <= K; ++k) {
                ok = ok && dev.decensor_mode_s[ro + k] == s.pkt.decensor_mode_s[ro + k] &&
                     dev.lora_phase[ro + k] == s.pkt.lora_phase[ro + k] &&
                     dev.row_tables[ro + k] == s.pkt.row_tables[ro + k];
            }
            if (s.splice && merged_k[b] > 0) ++splice_merged_slots;
            if (dk_eff < K) ++short_draft_slots;
            if (s.pkt.slot_dk[b] == 0) ++masked_slots;
        }
        if (!ok) {
            all_ok = false;
            std::printf("      mismatch at trial %d (B=%d K=%d)\n", t, B, K);
        }
        ++trials;
    }
    check(all_ok, "device pack == legacy host loop for every trial (decensor_mode_s bits, lora_phase, row_tables, ids, slot_dk)");
    check(trials >= 10000, ">= 10k device-pack trials");
    check(splice_merged_slots > 0 && short_draft_slots > 0 && masked_slots > 0,
          "coverage: splice-merged slots, n_emit<K slots, masked slots all exercised");
    std::printf("[T5] device pack parity: %d trials, %d splice-merged slots, %d short-draft slots, %d masked slots\n",
                trials, splice_merged_slots, short_draft_slots, masked_slots);
}

// ---- [T6] -----------------------------------------------------------------------------------------

void test_splice_merge() {
    Lcg rng(13506u);
    int wins = 0, keep_blocked = 0;
    for (int t = 0; t < 20000; ++t) {
        const int B = 1 + rng.below(4);
        const int K = 1 + rng.below(3);
        MockCtrl dc{};
        w::SpliceOverride sp{};
        sp.valid = true;
        sp.B = B;
        sp.budget = rng.below(13);
        sp.keep_shape = rng.coin();
        for (int b = 0; b < B; ++b) {
            dc.want_k[b] = K;
            dc.n_emit[b] = rng.below(K + 2);
            sp.suffix_k[b] = rng.below(K + 1);
            for (int j = 0; j < 4; ++j) sp.suffix_ids[b][j] = rng.below(kVocab);
        }
        int32_t kf[kSlots] = {};
        w::resolve_splice_merge(dc, sp, kf);
        int merged[kSlots] = {};
        int32_t ids[kSlots][4] = {};
        legacy_select(B, sp.budget, sp.keep_shape, dc, sp, merged, ids);
        for (int b = 0; b < B; ++b) {
            check(kf[b] == merged[b], "resolve_splice_merge == legacy select (merged k)");
            check(w::resolve_splice_merge_slot(dc, sp, b) == merged[b],
                  "resolve_splice_merge_slot (device prefix form) == legacy select");
            check(merged[b] >= 0 && merged[b] <= sp.suffix_k[b], "merged k is 0 or in [2, suffix_k]");
            check(merged[b] != 1, "select never keeps k == 1");
            if (merged[b] > 0) {
                ++wins;
                check(merged[b] >= 2, "a won splice has k >= 2");
                if (sp.keep_shape) check(merged[b] == w134c::clamp_n_emit(dc.n_emit[b], K), "keep_shape: k == old");
            }
            if (merged[b] == 0 && sp.suffix_k[b] >= 2) {
                // Lost: either budget pressure (k clamped below 2 / budget < 0) or keep_shape k != old.
                if (sp.keep_shape && sp.suffix_k[b] != w134c::clamp_n_emit(dc.n_emit[b], K)) ++keep_blocked;
            }
        }
    }
    check(wins > 0, "splice wins exercised");
    check(keep_blocked > 0, "keep_shape rejections exercised");
    // Deterministic corners.
    {
        // budget 0 after reserve, n_emit 1, suffix 3 -> k = min(3, 1) = 1 -> rejected (k < 2).
        MockCtrl dc{};
        w::SpliceOverride sp{};
        sp.valid = true; sp.B = 1; sp.budget = 1; sp.keep_shape = false;
        dc.want_k[0] = 3; dc.n_emit[0] = 1; sp.suffix_k[0] = 3;
        int32_t kf[kSlots] = {};
        w::resolve_splice_merge(dc, sp, kf);
        check(kf[0] == 0, "budget-pressure corner: k=min(3,1)=1 -> rejected (legacy rule)");
        // Generous budget: k = suffix_k.
        sp.budget = 12;
        w::resolve_splice_merge(dc, sp, kf);
        check(kf[0] == 3, "generous budget: k = suffix_k");
        // keep_shape with k != old -> rejected; k == old -> win.
        sp.budget = 12; sp.keep_shape = true; sp.suffix_k[0] = 1;
        w::resolve_splice_merge(dc, sp, kf);
        check(kf[0] == 0, "keep_shape: k == 1 rejected");
        sp.suffix_k[0] = 2; dc.n_emit[0] = 2;
        w::resolve_splice_merge(dc, sp, kf);
        check(kf[0] == 2, "keep_shape: k == old == 2 wins");
        // Budget is sequential: a win on slot 0 changes slot 1's budget.
        sp = w::SpliceOverride{}; sp.valid = true; sp.B = 2; sp.budget = 3; sp.keep_shape = false;
        dc.want_k[0] = dc.want_k[1] = 3; dc.n_emit[0] = 1; dc.n_emit[1] = 1;
        sp.suffix_k[0] = 2; sp.suffix_k[1] = 4;
        w::resolve_splice_merge(dc, sp, kf);
        // reserve: 3 - 1 - 1 = 1; slot0: k = min(2, 1 + 1) = 2 -> win, budget += 1 - 2 -> 0; slot1: k = min(4, 1) = 1 -> rejected.
        check(kf[0] == 2 && kf[1] == 0, "sequential budget carry-over");
        check(w::resolve_splice_merge_slot(dc, sp, 1) == 0, "prefix form sees the slot-0 win");
    }
    std::printf("[T6] SpecSplice merge: array == prefix == legacy select (20k trials, %d wins) + corners\n", wins);
}

// ---- [T7] -----------------------------------------------------------------------------------------

void test_post_sync_replay() {
    Lcg rng(13507u);
    constexpr int kTransitions = 10000;
    int marker_rows = 0, transitions_with_drafts = 0, g_diag = 0;
    for (int t = 0; t < kTransitions; ++t) {
        const int B = 1 + rng.below(4);
        const int K = 1 + rng.below(3);
        Scenario s = random_scenario(rng, B, K);
        // Effective ids: splice merge when armed, MTP otherwise (as the host post-sync block derives them).
        int merged_k[kSlots] = {};
        int32_t eff[kSlots][4] = {};
        if (s.splice) legacy_select(B, s.sp.budget, s.sp.keep_shape, s.dc, s.sp, merged_k, eff);
        else for (int b = 0; b < B; ++b) for (int j = 0; j < 4; ++j) eff[b][j] = s.dc.out_draft_ids[b][j];
        bool all_ok = true;
        for (int b = 0; b < B; ++b) {
            const int dk_pub = s.splice && merged_k[b] > 0 ? merged_k[b] : w134c::clamp_n_emit(s.dc.n_emit[b], K);
            const int dk_eff = s.pkt.slot_dk[b] > 0 ? legacy_verify_dk(eff[b], dk_pub) : 0;
            const int acc = rng.below(dk_eff + 1);  // res.n_accepted[b] in [0, dk_eff]
            int64_t row_tok[5] = {s.pending[b], 0, 0, 0, 0};
            for (int j = 0; j < dk_eff; ++j) row_tok[1 + j] = eff[b][j];
            for (int j = 0; j <= dk_eff; ++j) {
                if (row_tok[j] == kThinkOpen || row_tok[j] == kThinkClose || row_tok[j] == kInstOpen ||
                    row_tok[j] == kInstClose || row_tok[j] == kToolCalls || row_tok[j] == kEos) {
                    ++marker_rows;
                }
            }
            if (dk_eff > 0) ++transitions_with_drafts;
            // LEGACY: the two host loops over the real row_tok_hist, then the commit reads [ro + acc].
            bool leg_th[5] = {};
            uint8_t leg_ph[5] = {};
            if (s.do_decensor) legacy_decensor_rows(s.lm, s.think0[b], row_tok, dk_eff, leg_th);
            if (s.do_phase) legacy_phase_rows(s.lm, s.phase0[b], row_tok, dk_eff, leg_ph);
            const uint8_t legacy_phase_after = s.do_phase ? leg_ph[acc] : s.phase0[b];
            const bool legacy_think_after = s.do_decensor ? leg_th[acc] : s.think0[b];
            // W135-C: the post-Verify-sync replay (rows 0..dk_eff) and the commit at acc.
            std::array<uint8_t, 5> rep_ph{};
            std::array<bool, 5> rep_th{};
            w::replay_slot_rows(
                s.phase0[b], s.think0[b], s.pending[b], eff[b], dk_eff, to_w135c(s.lm), s.do_decensor, s.do_phase,
                [&](int k, bool th, uint8_t ph) { rep_th[size_t(k)] = th; rep_ph[size_t(k)] = ph; });
            const uint8_t phase_after = s.do_phase ? rep_ph[size_t(acc)] : s.phase0[b];
            const bool think_after = s.do_decensor ? rep_th[size_t(acc)] : s.think0[b];
            all_ok = all_ok && phase_after == legacy_phase_after && think_after == legacy_think_after;
            // Every live row agrees (not only the committed one): the host mirror is bit-identical too.
            for (int k = 0; k <= dk_eff; ++k) {
                if (s.do_decensor) all_ok = all_ok && rep_th[size_t(k)] == leg_th[k];
                if (s.do_phase) all_ok = all_ok && rep_ph[size_t(k)] == leg_ph[k];
            }
            // And the DEVICE pack wrote the same per-row arrays for the live rows (same functions, same ids).
            const auto a = build_args(s);
            MockPkt dev = s.pkt;
            const int k_sp = a.splice ? w::resolve_splice_merge_slot(s.dc, a.sp, b) : 0;
            w::pack_verify_draft_slot_live(dev, s.dc, b, K, kVocab, a, k_sp);
            all_ok = all_ok && dev.slot_dk[b] == dk_eff;
            for (int k = 0; k <= dk_eff; ++k) {
                if (s.do_decensor) {
                    const float want = leg_th[k] ? s.s_true : s.s_false;
                    all_ok = all_ok && std::memcmp(&dev.decensor_mode_s[s.pkt.row_off[b] + k], &want, sizeof(float)) == 0;
                }
                if (s.do_phase) all_ok = all_ok && dev.lora_phase[s.pkt.row_off[b] + k] == leg_ph[k];
            }
        }
        if (!all_ok && g_diag++ < 3) {
            std::printf("      replay mismatch at transition %d (B=%d K=%d dec=%d ph=%d per_row=%d splice=%d)\n",
                        t, B, K, s.do_decensor, s.do_phase, s.per_row, s.splice);
        }
        check(all_ok, "post-sync replay commits the legacy batch_slot_phase_ / batch_slot_decensor_think_");
    }
    check(marker_rows > 0, "transitions exercised marker tokens");
    check(transitions_with_drafts > 0, "transitions exercised draft rows");
    std::printf("[T7] post-Verify-sync host replay: %d random transitions bit-exact (%d marker rows, %d slots with drafts)\n",
                kTransitions, marker_rows, transitions_with_drafts);
}

// ---- [T8] -----------------------------------------------------------------------------------------

void test_all_off_equals_w134c() {
    Lcg rng(13508u);
    for (int t = 0; t < 4000; ++t) {
        const int B = 1 + rng.below(4);
        const int K = 1 + rng.below(3);
        Scenario s = random_scenario(rng, B, K);
        w::LivePhaseArgs a{};  // all flags off, splice off
        for (int b = 0; b < B; ++b) a.slot[b].pending = s.pending[b];
        MockPkt dev = s.pkt;
        MockPkt ref = s.pkt;
        for (int b = 0; b < B; ++b) {
            w::pack_verify_draft_slot_live(dev, s.dc, b, K, kVocab, a, 0);
            w134c::pack_verify_draft_slot(s.dc, b, K, kVocab, ref.token_ids, ref.verify_draft_ids, ref.row_off,
                                          ref.slot_dk, ref.slot_ids);
        }
        check(std::memcmp(dev.token_ids, ref.token_ids, sizeof(dev.token_ids)) == 0, "all-off: token_ids == W134-C");
        check(std::memcmp(dev.verify_draft_ids, ref.verify_draft_ids, sizeof(dev.verify_draft_ids)) == 0,
              "all-off: verify_draft_ids == W134-C");
        check(std::memcmp(dev.slot_dk, ref.slot_dk, sizeof(dev.slot_dk)) == 0, "all-off: slot_dk == W134-C");
        check(std::memcmp(dev.decensor_mode_s, s.pkt.decensor_mode_s, sizeof(dev.decensor_mode_s)) == 0 &&
                 std::memcmp(dev.lora_phase, s.pkt.lora_phase, sizeof(dev.lora_phase)) == 0 &&
                 std::memcmp(dev.row_tables, s.pkt.row_tables, sizeof(dev.row_tables)) == 0,
              "all-off: per-row arrays untouched");
    }
    std::printf("[T8] all-off LivePhaseArgs == W134-C pack_verify_draft_slot (4000 trials)\n");
}

// ---- [T9] -----------------------------------------------------------------------------------------

void test_telemetry_defaults() {
    w::Telemetry tm{};
    check(!tm.enabled && tm.steps == 0 && tm.splice_merged_slots == 0, "Telemetry defaults");
    check(std::string_view(w::lora_batch_active_name(w::LoraBatchActive::GateAllTrue)) == "gate_all_true", "names");
    std::printf("[T9] Telemetry defaults\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_eligibility();
    test_lora_batch_active_matrix();
    test_step_functions();
    test_device_pack_parity();
    test_splice_merge();
    test_post_sync_replay();
    test_all_off_equals_w134c();
    test_telemetry_defaults();
    std::printf("%s: %d checks, %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
