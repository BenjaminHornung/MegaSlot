// Wave-134-C: Zero-Sync draft->verify device packet (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY) CPU tests.
// 0% GPU. Exercises the ONE shared implementation (nemochonk_w134_c_zero_sync_draft_verify.hpp) that the
// HIP kernel (w134c_pack_verify_draft_pkt_kernel), the engine host post-sync path and this oracle use.
//
//   [T1] settings_registry: unique names, the W134-C flag is Bool + default "0" + not reserved, and a
//        Conflict pairs it with NEFON_B4_SPECSPLICE_K4 (host splice needs the synced draft ids).
//   [T2] eligibility matrix: every Ineligible reason + the full B=1..4 x K=1..3 eligible grid.
//   [T3] packet packing bit-exactness for B=1..4 x K=1..3 (random trials): fixed layout, n_emit<K,
//        n_emit>K clamp, invalid-id tail truncation, host mask (cg_ass / stop-guard) authority,
//        want_k/slot_ids mismatch fail-closed, dead rows untouched.
//   [T4] TVD=0 accept-count parity: device accept on the packed fixed-layout packet
//        (batch_compute_accept_counts_kernel semantics: argmax[r] == token_ids[r+1], acc < slot_dk)
//        == legacy accept on the compacted host packet == host post-sync recount. Includes stop tokens.
//   [T5] b4_splice bypass: NEFON_B4_SPECSPLICE_K4=1 makes every step ineligible (legacy 2-sync path).
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"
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
};

constexpr int kSlots = 8;   // MAX_BATCH_SLOTS
constexpr int kRows = 16;   // MAX_BATCH_SPEC_M
constexpr int kVocab = 1000;

// Duck-typed mirror of BatchMtpDraftCtrl (the fields the shared pack logic reads).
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
};

void build_fixed_layout(MockPkt& p, const int32_t* slot_ids, int B, int K, const int64_t* pending) {
    p = MockPkt{};
    for (int r = 0; r < kRows; ++r) p.verify_draft_ids[r] = hf::nemochonk::w134c::kInvalidDraftId;  // legacy init: -1
    int M = 0;
    for (int b = 0; b < B; ++b) {
        p.slot_ids[b] = slot_ids[b];
        p.row_off[b] = M;
        p.slot_dk[b] = K;  // fixed layout: host assumes every slot proposes K
        for (int k = 0; k <= K; ++k) {
            p.token_ids[M] = (k == 0) ? static_cast<int32_t>(pending[b]) : 0;  // valid placeholder
            ++M;
        }
    }
}

// The device pack kernel body, run on the host over the mock arrays.
void run_pack(const MockCtrl& dc, MockPkt& p, int B, int K) {
    for (int b = 0; b < B; ++b) {
        hf::nemochonk::w134c::pack_verify_draft_slot(
            dc, b, K, kVocab, p.token_ids, p.verify_draft_ids, p.row_off, p.slot_dk, p.slot_ids);
    }
}

// ---- [T1] -----------------------------------------------------------------------------------------
void test_settings_registry() {
    std::set<std::string_view> names;
    const hf::settings::Spec* spec = nullptr;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry: duplicate setting name");
        if (nm == hf::nemochonk::w134c::kEnvName) spec = &s;
    }
    check(spec != nullptr, "NEFON_B4_ZERO_SYNC_DRAFT_VERIFY must be registered");
    if (spec) {
        check(spec->type == hf::settings::Type::Bool, "W134-C flag must be Bool");
        check(std::string_view(spec->default_value) == "0", "W134-C flag MUST default to \"0\" (legacy bit-identical)");
        check(!spec->reserved, "W134-C flag must be wired (not reserved)");
        check(std::string_view(spec->doc).find("Wave-134-C") != std::string_view::npos, "W134-C doc string");
    }
    bool conflict = false;
    for (const auto& c : hf::settings::conflicts()) {
        const std::string_view a(c.a), b(c.b);
        if ((a == hf::nemochonk::w134c::kEnvName && b == "NEFON_B4_SPECSPLICE_K4") ||
            (b == hf::nemochonk::w134c::kEnvName && a == "NEFON_B4_SPECSPLICE_K4")) {
            conflict = true;
        }
    }
    check(conflict, "Conflict(NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, NEFON_B4_SPECSPLICE_K4) must be registered");
    std::printf("[T1] settings_registry unique (%zu total), W134-C Bool + default \"0\" + SpecSplice conflict\n",
                names.size());
}

// ---- [T2] -----------------------------------------------------------------------------------------
hf::nemochonk::w134c::EligibilityInput eligible_input(int B, int K, const std::vector<int32_t>& want_k) {
    hf::nemochonk::w134c::EligibilityInput in{};
    in.flag_enabled = true;
    in.graph_draft_path = true;
    in.has_draft_ctrl = true;
    in.dev_emb = true;
    in.B = B;
    in.chain_k = K;
    in.want_k = want_k.data();
    in.batch_mtp_max_k = 3;
    in.max_spec_m = 16;
    in.max_chunk = 512;
    in.drafts_cap = 12;
    in.drafts_cap_applies = true;
    in.all_slots_live = true;
    in.decensor_loaded = false;
    in.per_row_phase_lora = false;
    in.w49a_hot_active = false;
    in.host_splice_enabled = false;
    return in;
}

void expect(const hf::nemochonk::w134c::EligibilityInput& in, bool elig,
            hf::nemochonk::w134c::Ineligible reason, const char* what) {
    const auto d = hf::nemochonk::w134c::evaluate_eligibility(in);
    check(d.eligible == elig && d.reason == reason, what);
    if (!(d.eligible == elig && d.reason == reason)) {
        std::printf("      got eligible=%d reason=%s, want eligible=%d reason=%s\n",
                    d.eligible ? 1 : 0, hf::nemochonk::w134c::ineligible_name(d.reason),
                    elig ? 1 : 0, hf::nemochonk::w134c::ineligible_name(reason));
    }
}

void test_eligibility_matrix() {
    using hf::nemochonk::w134c::EligibilityInput;
    using hf::nemochonk::w134c::Ineligible;
    namespace w = hf::nemochonk::w134c;

    // Default OFF: every other input irrelevant, reason FlagOff.
    {
        std::vector<int32_t> wk{3, 3, 3, 3};
        auto in = eligible_input(4, 3, wk);
        in.flag_enabled = false;
        expect(in, false, Ineligible::FlagOff, "flag OFF -> ineligible/FlagOff");
    }
    // Full eligible grid B=1..4 x K=1..3 (M = B*(K+1) <= 16 for every cell).
    for (int B = 1; B <= 4; ++B) {
        for (int K = 1; K <= 3; ++K) {
            std::vector<int32_t> wk(static_cast<size_t>(B), K);
            const auto d = w::evaluate_eligibility(eligible_input(B, K, wk));
            check(d.eligible && d.reason == Ineligible::Ok, "eligible grid cell");
            check(d.B == B && d.K == K && d.M == B * (K + 1), "eligible grid: B/K/M echo");
            for (int b = 0; b < B; ++b) {
                check(w::fixed_row_off(b, K) == b * (K + 1), "fixed_row_off");
            }
        }
    }
    // One reason per row (ordered exactly as the decision ladder).
    {
        std::vector<int32_t> wk{3, 3, 3, 3};
        std::vector<int32_t> wk4{4, 4, 4, 4};
        auto in = eligible_input(4, 3, wk);
        in.graph_draft_path = false;
        expect(in, false, Ineligible::NotGraphPath, "eager draft path -> NotGraphPath");
        in = eligible_input(4, 3, wk);
        in.has_draft_ctrl = false;
        expect(in, false, Ineligible::NoDraftCtrl, "no ctrl -> NoDraftCtrl");
        in = eligible_input(4, 3, wk);
        in.dev_emb = false;
        expect(in, false, Ineligible::NoDraftCtrl, "host embedding lookup path -> NoDraftCtrl (dev_emb=0)");
        in = eligible_input(4, 3, wk);
        in.B = 0;
        expect(in, false, Ineligible::KOutOfRange, "B=0 -> KOutOfRange");
        in = eligible_input(4, 3, wk);
        in.want_k = nullptr;
        expect(in, false, Ineligible::KOutOfRange, "null want_k -> KOutOfRange");
        in = eligible_input(4, 3, wk);
        in.chain_k = 0;
        expect(in, false, Ineligible::KOutOfRange, "chain_k=0 -> KOutOfRange");
        in = eligible_input(4, 4, wk);
        in.chain_k = 4;
        expect(in, false, Ineligible::KOutOfRange, "chain_k=4 > batch_mtp_max_k=3 -> KOutOfRange");
        in = eligible_input(4, 3, wk);
        in.batch_mtp_max_k = 2;
        expect(in, false, Ineligible::KOutOfRange, "K=3 > batch_mtp_max_k=2 -> KOutOfRange");
        in = eligible_input(4, 3, wk);
        wk[2] = 2;
        in.want_k = wk.data();
        expect(in, false, Ineligible::NonUniformWantK, "per-slot want_k (ragged/adaptive) -> NonUniformWantK");
        wk[2] = 3;
        in = eligible_input(4, 3, wk);
        in.max_spec_m = 15;
        expect(in, false, Ineligible::MCapacity, "M=16 > batch_mtp_max_spec_m_=15 -> MCapacity");
        in = eligible_input(4, 3, wk);
        in.max_chunk = 15;
        expect(in, false, Ineligible::MCapacity, "M=16 > max_chunk_=15 -> MCapacity");
        in = eligible_input(4, 4, wk4);
        in.chain_k = 4;
        in.batch_mtp_max_k = 4;
        expect(in, false, Ineligible::MCapacity, "B=4,K=4 -> M=20 > MAX_BATCH_SPEC_M=16 -> MCapacity");
        in = eligible_input(4, 3, wk);
        in.drafts_cap = 11;
        expect(in, false, Ineligible::DraftsCapacity, "12 drafts > cap 11 -> DraftsCapacity");
        in.drafts_cap = 11;
        in.drafts_cap_applies = false;
        expect(in, true, Ineligible::Ok, "drafts cap not applicable (no GDP/ragged) -> eligible");
        in = eligible_input(4, 3, wk);
        in.all_slots_live = false;
        expect(in, false, Ineligible::SlotDone, "eos_skip slot -> SlotDone");
        in = eligible_input(4, 3, wk);
        in.decensor_loaded = true;
        expect(in, false, Ineligible::DecensorLoaded, "decensor -> DecensorLoaded");
        in = eligible_input(4, 3, wk);
        in.per_row_phase_lora = true;
        expect(in, false, Ineligible::PerRowLoraPhase, "per-row LoRA phase -> PerRowLoraPhase");
        in = eligible_input(4, 3, wk);
        in.w49a_hot_active = true;
        expect(in, false, Ineligible::W49aHotTier, "W49A hot tier -> W49aHotTier");
        in = eligible_input(4, 3, wk);
        in.host_splice_enabled = true;
        expect(in, false, Ineligible::HostSpliceEnabled, "NEFON_B4_SPECSPLICE_K4=1 -> HostSpliceEnabled");
        // Name coverage for every enumerator.
        int named = 0;
        for (int r = 0; r <= static_cast<int>(Ineligible::HostSpliceEnabled); ++r) {
            const char* n = w::ineligible_name(static_cast<Ineligible>(r));
            check(n != nullptr && n[0] != '\0' && std::strcmp(n, "unknown") != 0, "ineligible_name covers all");
            ++named;
        }
        check(named == 13, "13 Ineligible enumerators");
    }
    std::printf("[T2] eligibility matrix: flag-off, 12-cell B=1..4 x K=1..3 grid, every Ineligible reason\n");
}

// ---- [T3] -----------------------------------------------------------------------------------------
void test_packing_bit_exactness() {
    namespace w = hf::nemochonk::w134c;
    int trials = 0;
    for (int B = 1; B <= 4; ++B) {
        for (int K = 1; K <= 3; ++K) {
            Lcg rng(static_cast<uint64_t>(B * 31 + K));
            for (int t = 0; t < 256; ++t) {
                ++trials;
                int32_t slot_ids[4] = {3, 1, 0, 2};  // arbitrary non-identity permutation
                int64_t pending[4] = {11, 22, 33, 44};
                MockCtrl dc{};
                MockPkt p{};
                build_fixed_layout(p, slot_ids, B, K, pending);
                // Random device truth.
                int dk_eff_expect[4] = {};
                for (int b = 0; b < B; ++b) {
                    dc.slot_ids[b] = slot_ids[b];
                    dc.want_k[b] = K;
                    // n_emit in [-1, K+1]: covers negative, exact, short (<K) and over-long (>K).
                    dc.n_emit[b] = static_cast<int32_t>(rng.below(K + 3)) - 1;
                    for (int j = 0; j < 4; ++j) dc.out_draft_ids[b][j] = static_cast<int32_t>(rng.below(kVocab));
                    const int n = w::clamp_n_emit(dc.n_emit[b], K);
                    // Sprinkle invalid ids (>= vocab, negative) inside the emitted tail.
                    const int mode = rng.below(6);
                    if (n > 0 && mode == 1) dc.out_draft_ids[b][n - 1] = kVocab;          // last id OOB high
                    if (n > 1 && mode == 2) dc.out_draft_ids[b][1] = -7;                  // mid id negative
                    if (n > 0 && mode == 3) dc.out_draft_ids[b][0] = kVocab + 5;          // first id OOB
                    if (n > 2 && mode == 4) dc.out_draft_ids[b][n - 2] = -1;              // late-mid negative
                    // Independent oracle: clamp, then truncate at the first invalid id.
                    int dk = n;
                    for (int j = 0; j < n; ++j) {
                        const int32_t id = dc.out_draft_ids[b][j];
                        if (id < 0 || id >= kVocab) { dk = j; break; }
                    }
                    dk_eff_expect[b] = dk;
                }
                // Host mask on one slot (cg_ass marginal utility): packet slot_dk = 0, rows already -1.
                const int masked = (t % 3 == 0) ? rng.below(B) : -1;
                if (masked >= 0) p.slot_dk[masked] = 0;
                // Mismatch guard on another slot: ctrl want_k disagrees with K (stale ctrl).
                const int stale = (t % 5 == 0 && B > 1) ? ((masked + 1) % B) : -1;  // never the masked slot
                const int stale_saved = (stale >= 0) ? dc.want_k[stale] : 0;
                if (stale >= 0) dc.want_k[stale] = K + 1;

                const MockPkt before = p;
                run_pack(dc, p, B, K);

                for (int b = 0; b < B; ++b) {
                    const int ro = p.row_off[b];
                    check(ro == w::fixed_row_off(b, K), "row_off is the fixed layout");
                    if (b == masked) {
                        check(p.slot_dk[b] == 0, "host mask kept: slot_dk stays 0");
                        for (int k = 0; k <= K; ++k) {
                            check(p.token_ids[ro + k] == before.token_ids[ro + k], "host mask kept: token_ids untouched");
                            check(p.verify_draft_ids[ro + k] == -1, "host mask kept: verify_draft_ids stay -1");
                        }
                        continue;
                    }
                    if (b == stale) {
                        check(p.slot_dk[b] == 0, "want_k mismatch fail-closed: slot_dk = 0 (accept nothing)");
                        for (int k = 0; k <= K; ++k) {
                            check(p.token_ids[ro + k] == before.token_ids[ro + k], "mismatch guard: token_ids untouched");
                            check(p.verify_draft_ids[ro + k] == -1, "mismatch guard: verify_draft_ids stay -1");
                        }
                        dc.want_k[b] = static_cast<int32_t>(stale_saved);
                        continue;
                    }
                    const int dk = dk_eff_expect[b];
                    check(p.slot_dk[b] == dk, "slot_dk == dk_eff (clamped n_emit, invalid tail dropped)");
                    check(p.token_ids[ro] == static_cast<int32_t>(pending[b]), "row 0 keeps the pending token");
                    check(p.verify_draft_ids[ro + K] == -1, "last row of the slot never carries a draft (-1)");
                    for (int j = 0; j < K; ++j) {
                        if (j < dk) {
                            check(p.token_ids[ro + j + 1] == dc.out_draft_ids[b][j], "token_ids[ro+j+1] == draft j");
                            check(p.verify_draft_ids[ro + j] == dc.out_draft_ids[b][j], "verify_draft_ids[ro+j] == draft j");
                        } else {
                            // Dead row: never consulted by the accept kernel (acc < slot_dk[b] == dk).
                            check(p.token_ids[ro + j + 1] == 0, "dead row keeps the valid placeholder 0");
                            check(p.verify_draft_ids[ro + j] == -1, "dead row keeps -1");
                        }
                    }
                    // Shared host post-sync derivation must agree with the kernel bit-for-bit.
                    check(w::resolve_effective_dk(dc.out_draft_ids[b], dc.n_emit[b], K, kVocab) == dk,
                          "host resolve_effective_dk == kernel slot_dk");
                    check(w::clamp_n_emit(dc.n_emit[b], K) == std::min(std::max(dc.n_emit[b], 0), K),
                          "clamp_n_emit == clamp(n_emit, 0, K)");
                }
                // Slots >= B untouched.
                for (int b = B; b < kSlots; ++b) check(p.slot_dk[b] == 0, "unused slots untouched");
            }
        }
    }
    // Clamp unit checks.
    check(w::clamp_n_emit(-5, 3) == 0 && w::clamp_n_emit(9, 3) == 3 && w::clamp_n_emit(2, 3) == 2 &&
          w::clamp_n_emit(9, 9) == 4 && w::clamp_n_emit(0, 0) == 0, "clamp_n_emit corners");
    std::printf("[T3] packing bit-exactness: %d random trials over B=1..4 x K=1..3 (n_emit<K, clamp, invalid tail, mask, guard)\n",
                trials);
}

// ---- [T4] -----------------------------------------------------------------------------------------
// Greedy verify oracle. `target[b][k]` is the target argmax of chain position k (input = pending for k=0,
// else draft k-1). Both layouts compute the same per-position target because the chain inputs are the
// same tokens; only the row indexing differs.
int accept_device_fixed(const MockPkt& p, const int32_t* target_row, int b, int32_t stop_tok) {
    // batch_compute_accept_counts_kernel: while (acc < slot_dk[b]) { emitted = argmax[ro+acc];
    //   if (stop_tok >= 0 && emitted == stop_tok) break; ok = emitted == token_ids[ro+acc+1]; ... }
    const int ro = p.row_off[b];
    const int dk = p.slot_dk[b];
    int acc = 0;
    while (acc < dk) {
        const int32_t emitted = target_row[ro + acc];
        if (stop_tok >= 0 && emitted == stop_tok) break;
        if (emitted != p.token_ids[ro + acc + 1]) break;
        ++acc;
    }
    return acc;
}

int accept_legacy_compacted(const MockCtrl& dc, const int32_t* slot_ids, int B, int b, int K,
                            const int32_t* target_pos, int32_t stop_tok) {
    // Legacy host packet: dk = clamp(n_emit,0,max_k), truncate at first invalid id; row ro_l + k.
    int dk = hf::nemochonk::w134c::clamp_n_emit(dc.n_emit[b], K);
    for (int k = 0; k < dk; ++k) {
        if (dc.out_draft_ids[b][k] < 0 || dc.out_draft_ids[b][k] >= kVocab) { dk = k; break; }
    }
    (void)slot_ids; (void)B;
    int acc = 0;
    while (acc < dk) {
        const int32_t emitted = target_pos[b * 5 + acc];
        if (stop_tok >= 0 && emitted == stop_tok) break;
        if (emitted != dc.out_draft_ids[b][acc]) break;
        ++acc;
    }
    return acc;
}

int accept_host_recount(const MockCtrl& dc, const int32_t* target_pos, int b, int dk_verify, int32_t stop_tok) {
    // forward_batch_verify post-sync loop: for k <= dk: t = target[k]; if k == dk break; if t == stop break;
    //   ok = (t == cmp_ids[b][k]); ...
    int acc = 0;
    for (int k = 0; k <= dk_verify; ++k) {
        const int32_t t = target_pos[b * 5 + k];
        if (k == dk_verify) break;
        if (stop_tok >= 0 && t == stop_tok) break;
        if (t != dc.out_draft_ids[b][k]) break;
        ++acc;
    }
    return acc;
}

void test_tvd0_accept_parity() {
    namespace w = hf::nemochonk::w134c;
    int steps = 0;
    int accepted_total = 0;
    int partial_steps = 0;  // steps with at least one n_emit < K (dead rows present)
    for (int B = 1; B <= 4; ++B) {
        for (int K = 1; K <= 3; ++K) {
            Lcg rng(static_cast<uint64_t>(7919 * B + K));
            for (int t = 0; t < 512; ++t) {
                ++steps;
                int32_t slot_ids[4] = {0, 1, 2, 3};
                int64_t pending[4] = {5, 6, 7, 8};
                MockCtrl dc{};
                MockPkt p{};
                build_fixed_layout(p, slot_ids, B, K, pending);
                bool any_partial = false;
                for (int b = 0; b < B; ++b) {
                    dc.slot_ids[b] = slot_ids[b];
                    dc.want_k[b] = K;
                    dc.n_emit[b] = rng.below(K + 1);  // 0..K (n_emit < K common)
                    if (dc.n_emit[b] < K) any_partial = true;
                    for (int j = 0; j < 4; ++j) dc.out_draft_ids[b][j] = static_cast<int32_t>(rng.below(kVocab));
                }
                if (any_partial) ++partial_steps;
                run_pack(dc, p, B, K);
                // Random target argmax per chain position (b, k<=K); bias some towards the draft to get accepts.
                int32_t target_pos[4][5] = {};
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k <= K; ++k) {
                        target_pos[b][k] = (k < K && rng.below(3) == 0) ? dc.out_draft_ids[b][k]
                                                                        : static_cast<int32_t>(rng.below(kVocab));
                    }
                }
                // Scatter into the fixed layout rows (row ro+k gets target_pos[b][k]).
                int32_t target_row[kRows] = {};
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k <= K; ++k) target_row[p.row_off[b] + k] = target_pos[b][k];
                }
                const int32_t stop_tok = (t % 7 == 0) ? static_cast<int32_t>(rng.below(kVocab)) : -1;
                for (int b = 0; b < B; ++b) {
                    const int acc_dev = accept_device_fixed(p, target_row, b, stop_tok);
                    const int acc_leg = accept_legacy_compacted(dc, slot_ids, B, b, K, &target_pos[0][0], stop_tok);
                    // Host post-sync: slot_dk[b] (K) -> resolve_effective_dk, compare against synced ids.
                    const int dk_verify = w::resolve_effective_dk(dc.out_draft_ids[b], dc.n_emit[b], K, kVocab);
                    const int acc_host = accept_host_recount(dc, &target_pos[0][0], b, dk_verify, stop_tok);
                    check(acc_dev == acc_leg, "TVD=0: device accept == legacy accept");
                    check(acc_dev == acc_host, "graph cross-check: device accept == host recount");
                    check(acc_dev <= dc.n_emit[b], "accept never exceeds the real n_emit (dead rows never accepted)");
                    accepted_total += acc_dev;
                }
            }
        }
    }
    check(accepted_total > 0, "parity harness produced accepts");
    check(partial_steps > 0, "parity harness exercised n_emit < K steps");
    std::printf("[T4] TVD=0 accept parity: %d steps (%d with n_emit<K), %d accepted drafts, device==legacy==host\n",
                steps, partial_steps, accepted_total);
}

// ---- [T5] -----------------------------------------------------------------------------------------
void test_b4_splice_bypass() {
    namespace w = hf::nemochonk::w134c;
    for (int B = 1; B <= 4; ++B) {
        for (int K = 1; K <= 3; ++K) {
            std::vector<int32_t> wk(static_cast<size_t>(B), K);
            auto in = eligible_input(B, K, wk);
            in.host_splice_enabled = true;
            const auto d = w::evaluate_eligibility(in);
            check(!d.eligible && d.reason == w::Ineligible::HostSpliceEnabled,
                  "b4_splice enabled -> bypass zero-sync (legacy 2-sync), every shape");
        }
    }
    // Telemetry struct default + semantics (steps == syncs_saved is maintained by the engine).
    w::Telemetry tm{};
    check(!tm.enabled && tm.steps == 0 && tm.fallbacks == 0 && tm.syncs_saved == 0, "Telemetry defaults");
    std::printf("[T5] b4_splice bypass: NEFON_B4_SPECSPLICE_K4=1 -> HostSpliceEnabled on all 12 shapes\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_eligibility_matrix();
    test_packing_bit_exactness();
    test_tvd0_accept_parity();
    test_b4_splice_bypass();
    std::printf("w134_c_zero_sync_draft_verify_cpu: %d checks, %d failures\n", g_checks, g_fails);
    std::fflush(stdout);
    return g_fails == 0 ? 0 : 1;
}
