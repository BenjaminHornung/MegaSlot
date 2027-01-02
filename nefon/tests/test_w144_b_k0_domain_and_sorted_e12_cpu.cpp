// Wave-144-B CPU test (ASan+UBSan / clang -O3, 0% GPU):
//   Pillar 1 - N91-Inv30B fail-closed domain/runlen K=0 gate (+ the #53 RevEntry high-load probe audit)
//   Pillar 2 - N92-H9B acceptance-gated hybrid fill (+ N94-H24B cost-aware Kmax "stkCA")
//   Pillar 3 - N94-H23B canonical sorted Elastic-12 keys: exact 355 -> 39 / 66 -> 11 cardinality
// Every performance number quoted in comments is the source wave's [SIM]; nothing here is measured
// on GPU. All assertions are deterministic.

#include "nemochonk_w142_a_elastic12_draft.hpp"
#include "nemochonk_w143_a_vcache_grammar_drafter.hpp"
#include "nemochonk_w144_b_k0_domain_and_sorted_e12.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace w142a = hf::nemochonk::w142a;
namespace w143a = hf::nemochonk::w143a;
namespace w144b = hf::nemochonk::w144b;
using w143a::Draft;
using w143a::DraftDomain;
using w143a::K0Config;
using w143a::K0SlotInput;

static int g_checks = 0;
static int g_fails = 0;

static void ok(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::printf("  FAIL: %s\n", what);
    }
}

static void reason_is(const char* got, const char* want, const char* what) {
    ++g_checks;
    if (!got || std::strcmp(got, want) != 0) {
        ++g_fails;
        std::printf("  FAIL: %s (reason '%s' != '%s')\n", what, got ? got : "(null)", want);
    }
}

// ---------------------------------------------------------------------------------------
// Independent cross-checks for Pillar 3 (no shared code with w144b)
// ---------------------------------------------------------------------------------------

// Number of non-increasing B-tuples with values in [kmin, kmax] and sum <= S (exact DP).
static int dp_sorted_tuples(int B, int S, int kmin, int kmax) {
    // memo[p][m][s]: p parts left, every value <= m, sum budget s.
    static int memo[5][6][40];
    static bool seen[5][6][40];
    std::memset(seen, 0, sizeof(seen));
    // Recursive lambda with explicit stack would be overkill: S <= 16, so a table DP works.
    // f[p][m][s] = sum_{v=kmin..m} f[p-1][v][s-v],  f[0][m][s] = 1 (s >= 0), f[p][m][s<0] = 0.
    for (int m = 0; m <= kmax; ++m)
        for (int s = 0; s <= S; ++s) {
            memo[0][m][s] = 1;
            seen[0][m][s] = true;
        }
    for (int p = 1; p <= B; ++p) {
        for (int m = kmin; m <= kmax; ++m) {
            for (int s = 0; s <= S; ++s) {
                int acc = 0;
                for (int v = kmin; v <= m; ++v) {
                    const int rest = s - v;
                    if (rest < 0) break;  // values are non-decreasing in v; all later v are larger
                    acc += (p == 1) ? 1 : memo[p - 1][v][rest];
                }
                memo[p][m][s] = acc;
                seen[p][m][s] = true;
            }
        }
    }
    (void)seen;
    return memo[B][kmax][S];
}

// Closed form (inclusion-exclusion) for the UNsorted count: B-tuples with values in [0, w], sum <= S.
static int closed_form_unsorted(int B, int S, int kmin, int kmax) {
    const int w = kmax - kmin;
    const long long S_eff = S - static_cast<long long>(B) * kmin;  // shift to [0, w]
    if (S_eff < 0) return 0;
    auto C = [](int n, int k) -> long long {  // binomial, small args
        if (k < 0 || k > n) return 0;
        long long r = 1;
        for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
        return r;
    };
    long long total = 0;
    for (int j = 0; j <= B; ++j) {
        const long long sign = (j % 2 == 0) ? 1 : -1;
        total += sign * C(static_cast<int>(S_eff) - j * (w + 1) + B, B) * C(B, j);
    }
    return static_cast<int>(total);
}

// ---------------------------------------------------------------------------------------
// Pillar 1: pure predicate
// ---------------------------------------------------------------------------------------
static void test_domain_predicate() {
    std::printf("[W144-B] Pillar 1: domain/runlen predicate\n");
    using DD = w144b::DraftDomain;  // same enum as w143a::DraftDomain (re-exported)
    ok(static_cast<int>(DD::Unknown) == 0 && static_cast<int>(DD::Prose) == 1 &&
           static_cast<int>(DD::Coding) == 2 && static_cast<int>(DD::Json) == 3 &&
           static_cast<int>(DD::Lean) == 4,
       "DraftDomain numeric layout 0..4");
    ok(std::is_same_v<w143a::DraftDomain, w144b::DraftDomain>, "w143a::DraftDomain is w144b::DraftDomain");
    ok(sizeof(DD) == 1, "DraftDomain is one byte");

    // Identity refusals come first, whatever runlen / host_k say.
    reason_is(w144b::k0_domain_gate(DD::Unknown, 1000, 4).reason, "domain_unknown", "Unknown fails closed");
    reason_is(w144b::k0_domain_gate(DD::Prose, 1000, 4).reason, "domain_prose", "Prose is hard-rejected");
    ok(!w144b::k0_domain_gate(DD::Prose, 1000, 4).allowed, "Prose never allowed");
    // Then run length.
    reason_is(w144b::k0_domain_gate(DD::Coding, 0, 4).reason, "runlen", "runlen 0 rejected");
    reason_is(w144b::k0_domain_gate(DD::Coding, 2, 4).reason, "runlen", "runlen 2 (< 3) rejected");
    reason_is(w144b::k0_domain_gate(DD::Lean, 1, 4).reason, "runlen", "Lean runlen 1 rejected");
    // Then domain-specific depth.
    reason_is(w144b::k0_domain_gate(DD::Coding, 3, 2).reason, "domain_depth", "Coding host_k 2 < 3");
    ok(w144b::k0_domain_gate(DD::Coding, 3, 2).required_host_k == 3, "Coding required depth is 3");
    reason_is(w144b::k0_domain_gate(DD::Json, 3, 2).reason, "domain_depth", "Json host_k 2 < 3");
    reason_is(w144b::k0_domain_gate(DD::Lean, 3, 3).reason, "domain_depth", "Lean host_k 3 < 4");
    ok(w144b::k0_domain_gate(DD::Lean, 3, 3).required_host_k == 4, "Lean required depth is 4");
    // Certify.
    ok(w144b::k0_domain_gate(DD::Coding, 3, 3).allowed, "Coding host_k 3 runlen 3 certifies");
    ok(w144b::k0_domain_gate(DD::Json, 3, 3).allowed, "Json host_k 3 runlen 3 certifies");
    ok(w144b::k0_domain_gate(DD::Lean, 3, 4).allowed, "Lean host_k 4 runlen 3 certifies");
    ok(w144b::k0_domain_gate(DD::Coding, 100000, 4).allowed, "long run certifies");
    ok(!w144b::k0_domain_gate(DD::Coding, 3, 0).allowed, "host_k 0 never certifies");
    ok(w144b::domain_required_host_k(DD::Unknown) > 4 && w144b::domain_required_host_k(DD::Prose) > 4,
       "Unknown/Prose required depth is unsatisfiable");
    ok(std::strcmp(w144b::domain_name(DD::Lean), "lean") == 0, "domain_name(Lean)");

    // Reason classification for telemetry.
    for (const char* r : {"domain_unknown", "domain_prose", "runlen", "domain_depth"}) {
        ok(w144b::is_domain_reject_reason(r), "domain reject reason recognised");
    }
    for (const char* r : {"ema_floor", "certified", "not_covered", "off", ""}) {
        ok(!w144b::is_domain_reject_reason(r), "non-domain reason not misclassified");
    }
    ok(!w144b::is_domain_reject_reason(nullptr), "null reason is not a domain reject");

    // Domain derivation from request metadata only.
    ok(w144b::derive_domain("nemochonk-core-v7.5-s-slot3a", false) == DD::Coding, "slot3a -> Coding");
    ok(w144b::derive_domain("slot3b", false) == DD::Lean, "slot3b -> Lean");
    ok(w144b::derive_domain("", false) == DD::Prose, "empty cassette -> Prose");
    ok(w144b::derive_domain("base", false) == DD::Prose, "general cassette -> Prose");
    ok(w144b::derive_domain("slot3c", false) == DD::Prose, "unknown cassette -> Prose (not Coding)");
    ok(w144b::derive_domain("slot3a", true) == DD::Json, "active JSON schema wins -> Json");
    ok(w144b::derive_domain("", true) == DD::Json, "JSON schema with no cassette -> Json");
    ok(w144b::derive_domain("SLOT3A", false) == DD::Prose, "cassette match is exact (case-sensitive)");
    // constexpr-ness (compile-time evaluated copies of the same calls).
    static_assert(w144b::k0_domain_gate(w144b::DraftDomain::Prose, 10, 4).reason == std::string_view("domain_prose"));
    static_assert(w144b::derive_domain("slot3b", false) == w144b::DraftDomain::Lean);
    static_assert(w144b::kK0MinRunlen == 3 && w144b::kK0StrictMinDraftK == 3);
}

// ---------------------------------------------------------------------------------------
// Pillar 1: decide_k0 strict path vs legacy struct defaults
// ---------------------------------------------------------------------------------------
static Draft mk_draft(int k, float conf) {
    Draft d{};
    d.k = k;
    for (int i = 0; i < k; ++i) d.ids[i] = 100 + i;
    d.confidence = conf;
    d.ready = true;
    return d;
}


static void test_decide_k0_strict() {
    std::printf("[W144-B] Pillar 1: decide_k0 strict gate\n");
    K0Config legacy{};
    legacy.enabled = true;
    ok(!legacy.domain_gate && legacy.min_draft_k == 2, "legacy struct defaults preserved (gate off, min_draft_k 2)");
    const K0Config strict = w143a::strict_gated_k0_config(legacy);
    ok(strict.domain_gate, "strict config enables the domain gate");
    ok(strict.min_draft_k == 3, "strict config floors min_draft_k at 3");
    ok(strict.enabled && strict.ema_floor == legacy.ema_floor && strict.max_consec_k0 == legacy.max_consec_k0,
       "strict config leaves the W143-A guards untouched");
    K0Config high = legacy;
    high.min_draft_k = 5;
    ok(w143a::strict_gated_k0_config(high).min_draft_k == 5, "a caller's higher min_draft_k is kept");
    ok(!K0Config{}.domain_gate, "fresh K0Config is legacy");

    // Four healthy slots: EMA, confidence, coverage all pass. Only the domain differs.
    auto healthy = [&](int want, int host) {
        std::array<K0SlotInput, w143a::kSlots> in{};
        for (auto& s : in) {
            s.want_k = want;
            s.host_k = host;
            s.acc_ema = 0.95;
            s.consec_k0 = 0;
            s.last_rejected = false;
            s.confidence = 0.9f;
            s.domain = DraftDomain::Coding;
            s.runlen = 10;
        }
        return in;
    };

    // Prose is hard-rejected even when EMA, confidence and coverage pass.
    {
        auto in = healthy(3, 3);
        in[2].domain = DraftDomain::Prose;
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "Prose never certifies K=0 under the strict gate");
        reason_is(r.reason, "domain_prose", "Prose rejection is attributed");
    }
    // Unknown metadata fails closed.
    {
        auto in = healthy(3, 3);
        in[0].domain = DraftDomain::Unknown;
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "Unknown domain fails closed");
        reason_is(r.reason, "domain_unknown", "Unknown rejection is attributed");
    }
    // Short run fails closed.
    {
        auto in = healthy(3, 3);
        in[1].runlen = 2;
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "runlen 2 fails closed");
        reason_is(r.reason, "runlen", "runlen rejection is attributed");
    }
    // Depth: coding/json need host_k >= 3, lean >= 4.
    {
        auto in = healthy(3, 2);
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "Coding host_k 2 cannot certify under the strict gate");
        reason_is(r.reason, "domain_depth", "Coding depth rejection is attributed");
    }
    {
        auto in = healthy(2, 2);  // want_k 2, host_k 2: the W143-A legacy "2-token" case
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "a 2-token host draft cannot certify under the strict gate (min_draft_k 3)");
    }
    {
        auto in = healthy(3, 3);
        for (auto& s : in) s.domain = DraftDomain::Lean;
        const auto r = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r.skip, "Lean host_k 3 cannot certify");
        reason_is(r.reason, "domain_depth", "Lean depth rejection is attributed");
    }
    // Coding / JSON at host_k 3: rows = B + 3B, so B <= 3 fits Elastic-12 and B = 4 does NOT
    // (4 + 12 = 16 > 12). FINDING: under the strict N91 gate the K=0 bypass is unreachable at B=4;
    // W143-A could only do K=0 at B=4 because min_draft_k was 2 (4 + 8 = 12).
    {
        auto in = healthy(3, 3);
        for (auto& s : in) s.domain = DraftDomain::Json;
        const auto r3 = w143a::decide_k0(strict, in.data(), 3, 12);
        ok(r3.skip && r3.total_rows == 12 && r3.k[0] == 3, "JSON host_k 3 certifies at B=3 (rows == 12)");
        const auto r4 = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r4.skip, "JSON host_k 3 at B=4 cannot fit Elastic-12 (16 > 12)");
        reason_is(r4.reason, "elastic12_ceiling", "B=4 strict K=0 is refused by the ceiling, not the domain gate");
    }
    {
        auto in = healthy(3, 3);
        const auto r3 = w143a::decide_k0(strict, in.data(), 3, 12);
        ok(r3.skip && r3.total_rows == 12 && r3.k[0] == 3 && r3.k[2] == 3, "Coding host_k 3 certifies at B=3");
        reason_is(r3.reason, "certified", "certified reason");
        const auto r4 = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r4.skip && std::strcmp(r4.reason, "elastic12_ceiling") == 0,
           "Coding host_k 3 at B=4: ceiling (strict K=0 unreachable at B=4)");
        // The legacy 2-token shape is exactly what fits B=4 (4 + 8 = 12); the strict gate refuses it.
        auto in2 = healthy(2, 2);
        const auto rl = w143a::decide_k0(legacy, in2.data(), 4, 12);
        ok(rl.skip && rl.total_rows == 12, "legacy min_draft_k 2 is the only shape that fits B=4");
        ok(!w143a::decide_k0(strict, in2.data(), 4, 12).skip, "...and the strict gate refuses it");
    }
    {
        auto in = healthy(3, 3);
        const auto r = w143a::decide_k0(strict, in.data(), 4, 11);  // budget: 11 - 8 = 3 left
        ok(!r.skip, "budget shortfall still blocks under the strict gate");
        ok(std::strcmp(r.reason, "budget_k") == 0 || std::strcmp(r.reason, "budget_reserve") == 0,
           "budget rejection attributed to the budget guard, not the domain gate");
    }
    // Lean at depth 4 fits Elastic-12 only for B <= 2 (rows = B + 4B <= 12).
    {
        auto in = healthy(4, 4);
        for (auto& s : in) s.domain = DraftDomain::Lean;
        const auto r2 = w143a::decide_k0(strict, in.data(), 2, 12);
        ok(r2.skip && r2.total_rows == 10, "Lean host_k 4 certifies at B=2 (10 <= 12)");
        const auto r4 = w143a::decide_k0(strict, in.data(), 4, 12);
        ok(!r4.skip, "Lean host_k 4 at B=4 cannot fit Elastic-12 (20 > 12)");
        // The per-slot budget runs out (8 rows for 4 x 4) before the ceiling check.
        reason_is(r4.reason, "budget_k", "B=4 Lean depth 4 is refused by the per-slot budget guard");
    }
    // Legacy path: the bare struct default still certifies the W143-A 2-token case, even for Prose.
    {
        auto in = healthy(2, 2);
        for (auto& s : in) { s.domain = DraftDomain::Prose; s.runlen = 0; }
        const auto r = w143a::decide_k0(legacy, in.data(), 4, 12);
        ok(r.skip && r.total_rows == 12, "legacy (domain_gate=false) path is bit-identical to W143-A");
    }
    // All W143-A guards remain intact under the strict gate.
    {
        auto in = healthy(3, 3);
        in[0].acc_ema = 0.10;
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "ema_floor", "EMA floor intact");
        in = healthy(3, 3);
        in[0].consec_k0 = strict.max_consec_k0;
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "anti_starvation", "anti-starvation intact");
        in = healthy(3, 3);
        in[0].last_rejected = true;
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "rejection_backoff", "backoff intact");
        in = healthy(3, 3);
        in[0].confidence = 0.1f;
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "confidence_floor", "confidence floor intact");
        in = healthy(3, 3);
        in[0].want_k = 4;  // host_k 3 < want 4
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "not_covered", "coverage intact");
        in = healthy(3, 3);
        in[0].want_k = 0;
        reason_is(w143a::decide_k0(strict, in.data(), 4, 12).reason, "not_drafting", "non-drafting intact");
        in = healthy(3, 3);
        ok(!w143a::decide_k0(strict, nullptr, 4, 12).skip, "null input fails closed (strict)");
        ok(!w143a::decide_k0(strict, in.data(), 0, 12).skip, "B=0 fails closed (strict)");
        ok(!w143a::decide_k0(strict, in.data(), 5, 12).skip, "B>4 fails closed (strict)");
        K0Config off{};
        ok(!w143a::decide_k0(off, in.data(), 4, 12).skip, "disabled flag never skips (strict config off)");
        // The domain gate precedes nothing it should not: a slot that is not drafting keeps its reason.
    }
}

// ---------------------------------------------------------------------------------------
// Pillar 1: drafter plumbing (evaluate_k0 with slot map + domains, runlen from publish_token)
// ---------------------------------------------------------------------------------------
static void test_evaluate_k0_plumbing() {
    std::printf("[W144-B] Pillar 1: evaluate_k0 plumbing\n");
    w143a::VCacheGrammarDrafter::Config c;
    c.enabled = true;
    c.spawn_worker = false;
    c.k0_enabled = true;
    K0Config on{};
    on.enabled = true;
    c.k0 = w143a::strict_gated_k0_config(on);
    w143a::VCacheGrammarDrafter dr;
    dr.start(c);
    ok(dr.k0_enabled(), "K=0 bypass armed");
    ok(dr.k0_config().domain_gate && dr.k0_config().min_draft_k == 3, "drafter runs the strict K=0 config");
    // Every slot's EMA starts at 0.75 < 0.78 floor: lift all four with one clean verify each
    // (0.15*1 + 0.85*0.75 = 0.7875), so the domain gate - not ema_floor - is what refuses below.
    for (int s = 0; s < w143a::kSlots; ++s) dr.note_verify(s, 3, 3, false);
    ok(dr.acc_ema(0) >= 0.78 && dr.acc_ema(1) >= 0.78 && dr.acc_ema(2) >= 0.78 && dr.acc_ema(3) >= 0.78,
       "one clean verify lifts every slot's EMA above the floor");

    const uint64_t dom0 = w143a::telemetry().k0_domain_rejected.load();
    const int want[4] = {3, 0, 0, 0};
    const Draft dk[4] = {mk_draft(3, 0.9f), Draft{}, Draft{}, Draft{}};
    const DraftDomain coding[4] = {DraftDomain::Coding, DraftDomain::Unknown, DraftDomain::Unknown,
                                   DraftDomain::Unknown};
    const int slot0[4] = {0, 0, 0, 0};
    const int slot2[4] = {2, 2, 2, 2};
    const int slot1[4] = {1, 1, 1, 1};

    // No metadata (nullptr domains) -> Unknown -> fail closed.
    {
        const auto r = dr.evaluate_k0(1, want, dk, 12);
        ok(!r.skip, "no domain metadata fails closed");
        reason_is(r.reason, "domain_unknown", "no metadata attributed as Unknown");
    }
    // Run length 0 -> runlen.
    {
        const auto r = dr.evaluate_k0(1, want, dk, 12, slot0, coding);
        reason_is(r.reason, "runlen", "fresh slot has runlen 0");
    }
    // Publish 2 tokens to slot 2 and 3 to slot 1 -> runlen comes from the MAPPED slot.
    for (int i = 0; i < 2; ++i) dr.publish_token(2, 7);
    for (int i = 0; i < 3; ++i) dr.publish_token(1, 7);
    {
        const auto r = dr.evaluate_k0(1, want, dk, 12, slot2, coding);
        reason_is(r.reason, "runlen", "slot 2 has runlen 2 (mapped through slot_of_row)");
    }
    {
        const auto r = dr.evaluate_k0(1, want, dk, 12, slot1, coding);
        ok(r.skip && r.k[0] == 3 && r.total_rows == 4, "slot 1 (runlen 3, Coding, host_k 3) certifies");
    }
    // Prose on the same slot is refused, and the refusal is counted.
    {
        const DraftDomain prose[4] = {DraftDomain::Prose, DraftDomain::Unknown, DraftDomain::Unknown,
                                      DraftDomain::Unknown};
        const auto r = dr.evaluate_k0(1, want, dk, 12, slot1, prose);
        reason_is(r.reason, "domain_prose", "Prose refused through the drafter");
    }
    {
        const auto r = dr.evaluate_k0(1, want, dk, 12, slot0, coding);  // runlen 0 -> domain/runlen reject
        (void)r;
    }
    const uint64_t dom1 = w143a::telemetry().k0_domain_rejected.load();
    ok(dom1 == dom0 + 5, "every domain/runlen refusal is counted exactly once (5 refusals above)");
    // Only the slot that certified advanced its consecutive-K=0 counter.
    ok(dr.consec_k0(1) == 1 && dr.consec_k0(0) == 0 && dr.consec_k0(2) == 0 && dr.consec_k0(3) == 0,
       "consec_k0 advanced only on the slot that certified");
    dr.reset_slot(1);
    reason_is(dr.evaluate_k0(1, want, dk, 12, slot1, coding).reason, "runlen", "reset_slot restarts runlen");
    // The legacy config keeps the legacy behaviour through the same API.
    dr.set_k0_config(on);
    {
        const int want2[4] = {2, 0, 0, 0};
        const Draft dk2[4] = {mk_draft(2, 0.9f), Draft{}, Draft{}, Draft{}};
        const DraftDomain prose[4] = {DraftDomain::Prose, DraftDomain::Unknown, DraftDomain::Unknown,
                                      DraftDomain::Unknown};
        const auto r = dr.evaluate_k0(1, want2, dk2, 12, slot0, prose);
        ok(r.skip && r.k[0] == 2, "legacy config: Prose + host_k 2 + runlen 0 still certifies (W143-A parity)");
    }
}

// ---------------------------------------------------------------------------------------
// Pillar 1 (#53): RevEntry reverse index at high load factor - probe depth on the LIVE table
// ---------------------------------------------------------------------------------------
static std::string unique_piece(int i) {
    static const char* digits = "0123456789abcdefghijklmnopqrstuvwxyz";
    std::string s = "z";
    unsigned v = static_cast<unsigned>(i);
    do {
        s += digits[v % 36u];
        v /= 36u;
    } while (v != 0u);
    return s;  // 2..4 bytes, ASCII, unique
}

static void test_rev_index_high_load() {
    std::printf("[W144-B] #53 RevEntry reverse index: live probe-depth audit (capacity %d, 8-probe cap)\n",
                w143a::kRevEntries);
    w143a::VCacheGrammarDrafter dr;
    w143a::VCacheGrammarDrafter::Config c;
    c.enabled = true;
    c.spawn_worker = false;
    dr.start(c);
    struct Point { int n; const char* label; };
    const Point points[] = {{32768, "alpha=0.50"}, {45875, "alpha=0.70"}, {55705, "alpha=0.85"},
                            {62259, "alpha=0.95"}, {65000, "alpha=0.99"}};
    int prev_used = 0;
    for (const Point& p : points) {
        std::vector<std::string> pieces;
        pieces.reserve(static_cast<size_t>(p.n));
        for (int i = 0; i < p.n; ++i) pieces.push_back(unique_piece(i));
        dr.bind_vocab(&pieces);
        const w143a::VCacheGrammarDrafter::RevIndexStats st = dr.rev_index_stats();
        ok(st.capacity == w143a::kRevEntries, "capacity reported");
        ok(st.used + st.dropped == p.n, "used + dropped == inserted (exact accounting)");
        ok(st.max_probe <= 7, "probe depth never exceeds the 8-probe insert bound");
        ok(st.p99_probe <= st.max_probe && st.p999_probe <= st.max_probe, "percentiles bounded by max");
        ok(st.used >= prev_used, "monotone fill");
        ok(std::fabs(st.load_factor - static_cast<double>(st.used) / w143a::kRevEntries) < 1e-12,
           "load factor is used / capacity");
        prev_used = st.used;
        std::printf("  %-11s n=%5d used=%5d dropped=%3d max_probe=%d p99=%d p99.9=%d load=%.4f\n", p.label,
                    p.n, st.used, st.dropped, st.max_probe, st.p99_probe, st.p999_probe, st.load_factor);
        // STRUCTURAL: probe depth is bounded by the 8-probe insert (<= 7), so a lookup can never miss
        // an indexed piece. The binding limit is INSERT FAILURES: deterministic regression guards on
        // the measured values (this hash + these pieces), reported in the audit .md.
        if (p.n == 32768) {
            ok(st.dropped == 170, "alpha 0.50: measured 170 dropped of 32768 (0.52%%) [regression guard]");
            ok(st.p99_probe == 5 && st.max_probe == 7, "alpha 0.50: measured p99 5 / max 7");
        } else if (p.n == 45875) {
            ok(st.dropped == 1261, "alpha 0.70: measured 1261 dropped of 45875 (2.75%%) [regression guard]");
            ok(st.p99_probe == 6 && st.max_probe == 7, "alpha 0.70: measured p99 6 / max 7");
        } else if (p.n == 55705) {
            ok(st.dropped == 3666, "alpha 0.85: measured 3666 dropped (6.58%%) [regression guard]");
        } else if (p.n == 62259) {
            ok(st.dropped == 6354, "alpha 0.95: measured 6354 dropped (10.20%%) [regression guard]");
        } else if (p.n == 65000) {
            ok(st.dropped == 7716, "alpha 0.99: measured 7716 dropped (11.87%%) [regression guard]");
            ok(st.used < w143a::kRevEntries, "the index SATURATES below capacity: it can never fill past ~87%% under the 8-probe cap");
        }
        // Every occupied entry is reachable within 8 probes BY CONSTRUCTION (depth <= 7), so a lookup
        // can never miss an indexed piece: false negatives are impossible, only (bounded) drops.
        ok(st.max_probe <= 7, "no indexed entry can be missed by the 8-probe lookup");
    }
    // Grammar still resolves after a near-full bind (the fragment table rebuilds on the live index).
    ok(dr.grammar_available(), "grammar available after high-load bind");
}

// ---------------------------------------------------------------------------------------
// Pillar 2: pure policy
// ---------------------------------------------------------------------------------------
static w144b::HybridSlotInput mk_hybrid(double p_vc, double p_mtp, int n_vc, int n_mtp, int vc_k, int mtp_k,
                                        int consec, int since, bool kmax_ok = false) {
    w144b::HybridSlotInput s{};
    s.p_vc = p_vc;
    s.p_mtp = p_mtp;
    s.n_vc = n_vc;
    s.n_mtp = n_mtp;
    s.vc_k = vc_k;
    s.mtp_k = mtp_k;
    s.consec_vc = consec;
    s.since_vc = since;
    s.kmax_ok = kmax_ok;
    return s;
}

static void test_hybrid_policy() {
    std::printf("[W144-B] Pillar 2: acceptance-gated hybrid policy\n");
    using DD = w144b::DraftDomain;
    w144b::HybridConfig off{};
    w144b::HybridConfig on{};
    on.enabled = true;
    const w144b::HybridSlotInput good = mk_hybrid(0.95, 0.80, 20, 20, 4, 4, 0, 0);
    reason_is(w144b::decide_hybrid_fill(off, good, DD::Coding).reason, "off", "disabled flag never fills");
    ok(!w144b::decide_hybrid_fill(off, good, DD::Coding).use_vc, "disabled -> MTP");
    reason_is(w144b::decide_hybrid_fill(on, good, DD::Prose).reason, "domain", "Prose never takes V-Cache");
    reason_is(w144b::decide_hybrid_fill(on, good, DD::Unknown).reason, "domain", "Unknown never takes V-Cache");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 8, 8, 2, 4, 0, 0), DD::Coding).reason,
              "coverage", "V-Cache must cover the whole MTP shape (domain depth)");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 8, 8, 4, 1, 0, 0), DD::Coding).reason,
              "coverage", "a 1-token MTP shape is never filled");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 8, 8, 3, 3, 0, 0), DD::Lean).reason,
              "coverage", "Lean needs shape >= 4");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 8, 8, 4, 4, on.max_consec_vc, 0), DD::Coding).reason,
              "stkca_probe", "after max_consec_vc V-Cache fills one MTP probe step is forced");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.75, 0.75, 0, 0, 4, 4, 0, 0), DD::Coding).reason,
              "insufficient_evidence", "no evidence -> MTP (fail closed)");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.75, 0.75, 2, 9, 4, 4, 0, 0), DD::Coding).reason,
              "insufficient_evidence", "partial V-Cache evidence -> MTP");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.75, 0.75, 9, 2, 4, 4, 0, 0), DD::Coding).reason,
              "insufficient_evidence", "partial MTP evidence -> MTP");
    {
        const auto d = w144b::decide_hybrid_fill(on, mk_hybrid(0.75, 0.75, 0, 0, 4, 4, 0, on.probe_every),
                                                 DD::Coding);
        ok(d.use_vc && d.k == 4, "bootstrap: one V-Cache exploration fill per probe_every steps");
        reason_is(d.reason, "vc_probe", "bootstrap fill is attributed as a probe");
        ok(!w144b::decide_hybrid_fill(on, mk_hybrid(0.75, 0.75, 0, 0, 4, 4, 0, on.probe_every - 1), DD::Coding).use_vc,
           "no probe before probe_every steps");
    }
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(nan, 0.5, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
                  "ema_invalid", "NaN p_vc fails closed");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.9, nan, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
                  "ema_invalid", "NaN p_mtp fails closed");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(1.5, 0.5, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
                  "ema_invalid", "out-of-range EMA fails closed");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.9, -0.1, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
                  "ema_invalid", "negative EMA fails closed");
    }
    // Cost-aware Kmax: V-Cache keeps the whole shape only when round(p_vc * shape) == shape,
    // i.e. p_vc >= (shape - 0.5) / shape: 0.875 at shape 4, 2/3 ... 0.8333 at shape 3.
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.80, 0.50, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
              "stkca_kmax", "shape 4 needs p_vc >= 0.875 (0.80 -> k_ca 3 < 4)");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.874, 0.50, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
              "stkca_kmax", "0.874 -> k_ca 3 < 4");
    {
        const auto d = w144b::decide_hybrid_fill(on, mk_hybrid(0.875, 0.50, 20, 20, 4, 4, 0, 0), DD::Coding);
        ok(d.use_vc && d.k == 4, "0.875 -> k_ca 4: shape 4 is paid for");
    }
    {
        const auto d = w144b::decide_hybrid_fill(on, mk_hybrid(0.84, 0.50, 20, 20, 3, 3, 0, 0), DD::Coding);
        ok(d.use_vc && d.k == 3, "shape 3 needs p_vc >= 0.8333 (0.84 -> k_ca 3)");
    }
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.83, 0.50, 20, 20, 3, 3, 0, 0), DD::Coding).reason,
              "stkca_kmax", "0.83 -> k_ca 2 < 3");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.82, 0.50, 20, 20, 3, 3, 0, 0), DD::Coding).reason,
              "stkca_kmax", "0.82 -> k_ca 2 < 3");
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.99, 0.50, 20, 20, 2, 2, 0, 0), DD::Coding).reason,
              "coverage", "shape 2 is below the Coding depth requirement (3)");
    {
        const auto d = w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 20, 3, 4, 0, 0), DD::Coding);
        ok(d.use_vc && d.k == 3, "shape = min(vc_k 3, mtp_k 4) = 3 is covered whole");
    }
    // Hysteresis on the Kmax bar: a drafter that has proven it pays (kmax_ok) stays through a bad sample.
    {
        const auto stay = w144b::decide_hybrid_fill(on, mk_hybrid(0.80, 0.50, 20, 20, 4, 4, 0, 0, true), DD::Coding);
        ok(stay.use_vc && stay.k == 4, "kmax_ok + p_vc 0.80 (>= 0.775): V-Cache stays (hysteresis)");
        reason_is(stay.reason, "vc_wins", "hysteresis stay is an evidence win");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.80, 0.50, 20, 20, 4, 4, 0, 0, false), DD::Coding).reason,
                  "stkca_kmax", "without the latch 0.80 is refused");
        ok(w144b::decide_hybrid_fill(on, mk_hybrid(0.72, 0.50, 20, 20, 4, 4, 0, 0, true), DD::Coding).use_vc,
           "still inside the stay band at 0.72");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.65, 0.50, 20, 20, 4, 4, 0, 0, true), DD::Coding).reason,
                  "stkca_kmax", "below the stay bar (< 0.70) the latch releases");
    }
    // The comparison itself.
    // The comparison itself (VC iff p_vc >= p_mtp + margin).
    {
        const auto d = w144b::decide_hybrid_fill(on, good, DD::Coding);
        ok(d.use_vc && d.k == 4, "p_vc 0.95 >= p_mtp 0.80 -> V-Cache wins");
        reason_is(d.reason, "vc_wins", "V-Cache win attributed");
    }
    reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.90, 0.99, 20, 20, 4, 4, 0, 0), DD::Coding).reason,
              "mtp_wins", "p_mtp 0.99 > p_vc 0.90 -> MTP keeps the slot");
    ok(!w144b::decide_hybrid_fill(on, mk_hybrid(0.90, 0.99, 20, 20, 4, 4, 0, 0), DD::Coding).use_vc, "MTP win");
    {
        const auto tie = w144b::decide_hybrid_fill(on, mk_hybrid(0.90, 0.90, 20, 20, 4, 4, 0, 0), DD::Coding);
        ok(tie.use_vc, "exact tie (p_vc == p_mtp) goes to V-Cache (>=)");
        w144b::HybridConfig marg = on;
        marg.margin = 0.05;
        ok(!w144b::decide_hybrid_fill(marg, mk_hybrid(0.92, 0.90, 20, 20, 4, 4, 0, 0), DD::Coding).use_vc,
           "margin 0.05: 0.92 vs 0.90 -> MTP (VC must beat MTP by the margin)");
        ok(w144b::decide_hybrid_fill(marg, mk_hybrid(0.96, 0.90, 20, 20, 4, 4, 0, 0), DD::Coding).use_vc,
           "margin 0.05: 0.96 vs 0.90 -> V-Cache");
    }
    // Exploration cadence: while bootstrapping every probe_every steps, afterwards every explore_every
    // steps forever, so p_vc can never go stale while MTP is winning.
    {
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 20, 4, 4, 0, on.explore_every), DD::Coding).reason,
                  "vc_probe", "after bootstrap: exploration fill every explore_every steps");
        ok(w144b::decide_hybrid_fill(on, mk_hybrid(0.60, 0.90, 20, 20, 4, 4, 0, on.explore_every), DD::Coding).use_vc,
           "...even when V-Cache is currently losing (bounded-regret exploration)");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.60, 0.90, 20, 20, 4, 4, 0, on.explore_every - 1), DD::Coding).reason,
                  "stkca_kmax", "between exploration fills the evidence rules");
        ok(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 20, 4, 4, 0, on.probe_every), DD::Coding).use_vc,
           "after bootstrap, probe_every alone does NOT trigger a fill");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 20, 4, 4, 0, on.probe_every), DD::Coding).reason,
                  "vc_wins", "...it is an evidence win instead");
        reason_is(w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 2, 4, 4, 0, 0), DD::Coding).reason,
                  "insufficient_evidence", "bootstrap done but MTP evidence missing -> MTP");
    }
    {
        const auto lean = w144b::decide_hybrid_fill(on, mk_hybrid(0.95, 0.80, 20, 20, 4, 4, 0, 0), DD::Lean);
        ok(lean.use_vc && lean.k == 4, "Lean at shape 4 certifies");
        const auto json = w144b::decide_hybrid_fill(on, mk_hybrid(0.90, 0.80, 20, 20, 3, 3, 0, 0), DD::Json);
        ok(json.use_vc && json.k == 3, "JSON at shape 3 certifies");
    }
    // EMA accountant
    {
        double e = 0.75;
        w144b::update_acceptance_ema(e, 0, 0);
        ok(e == 0.75, "no drafted tokens -> EMA untouched");
        w144b::update_acceptance_ema(e, 4, 4);
        ok(std::fabs(e - 0.7875) < 1e-12, "alpha 0.15 clean step: 0.15 + 0.85*0.75");
        w144b::update_acceptance_ema(e, 4, 2);
        ok(std::fabs(e - (0.15 * 0.5 + 0.85 * 0.7875)) < 1e-12, "half step");
        w144b::update_acceptance_ema(e, 4, 9);  // clamped
        ok(std::fabs(e - (0.15 * 1.0 + 0.85 * (0.15 * 0.5 + 0.85 * 0.7875))) < 1e-12, "accepted clamped to drafted");
    }
    // The shared accountant: regime-change weighting, hysteresis latch, cadence counters.
    {
        w144b::HybridAccountant acc{};
        for (int t = 0; t < 20; ++t) acc.note(false, 4, 2);  // MTP steps: since_vc -> 20
        ok(acc.since_vc >= w144b::kHybridStaleAfter, "V-Cache silence accumulated");
        const double before = acc.p_vc;
        acc.note(true, 4, 4);
        ok(std::fabs(acc.p_vc - (w144b::kHybridAlphaStale * 1.0 + (1.0 - w144b::kHybridAlphaStale) * before)) < 1e-12,
           "a stale V-Cache sample is weighted alpha_stale (0.40)");
        const double b2 = acc.p_vc;
        acc.note(true, 4, 4);  // since_vc == 0 -> normal alpha
        ok(std::fabs(acc.p_vc - (w144b::kHybridAlpha * 1.0 + (1.0 - w144b::kHybridAlpha) * b2)) < 1e-12,
           "a fresh V-Cache sample uses alpha 0.15");
        w144b::HybridAccountant h{};
        for (int i = 0; i < 20; ++i) h.note(true, 4, 4);
        ok(h.kmax_ok && h.p_vc >= w144b::kStkcaEnter, "latch set after clean evidence");
        h.note(true, 4, 0);
        ok(h.kmax_ok && h.p_vc >= w144b::kStkcaStay, "one bad sample does not release the latch");
        for (int i = 0; i < 4; ++i) h.note(true, 4, 0);
        ok(!h.kmax_ok, "sustained bad samples release the latch");
        h.reset_cadence();
        ok(h.consec_vc == 0 && h.since_vc == 0 && h.p_vc < 1.0 && h.n_vc == 25, "reset_cadence keeps EMA evidence");
        w144b::HybridAccountant c2{};
        c2.note(true, 4, 4);
        c2.note(true, 4, 4);
        ok(c2.consec_vc == 2 && c2.since_vc == 0 && c2.n_vc == 2, "V-Cache steps count the streak");
        c2.note(false, 4, 4);
        ok(c2.consec_vc == 0 && c2.since_vc == 1 && c2.n_mtp == 1, "MTP step resets the streak, bumps since_vc");
        c2.note(false, 0, 0);
        ok(c2.n_mtp == 1 && std::fabs(c2.p_mtp - 0.7875) < 1e-12, "no drafted tokens -> no sample");
        const auto in = c2.input(3, 2);
        ok(in.vc_k == 3 && in.mtp_k == 2 && in.kmax_ok == c2.kmax_ok && in.since_vc == c2.since_vc &&
               in.p_vc == c2.p_vc && in.p_mtp == c2.p_mtp,
           "input() mirrors the accountant");
    }
}
// [SIM] Many steps on ONE slot with fixed "true" acceptance rates for each source. The target
// accepts each drafted token independently with probability p, exactly like real speculative
// verification truncates at the first mismatch. NOT a GPU measurement.
static void hybrid_sim(double p_vc_true, double p_mtp_true, DraftDomain dom, int steps, uint32_t seed,
                       int& vc_fills, int& mtp_fills, int& probes, int& vc_tokens, int& mtp_tokens) {
    w144b::HybridConfig on{};
    on.enabled = true;
    w144b::HybridAccountant acc{};  // the SAME accountant the drafter uses
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    vc_fills = mtp_fills = probes = vc_tokens = mtp_tokens = 0;
    for (int t = 0; t < steps; ++t) {
        const int vc_k = (t % 10 == 9) ? 0 : 4;  // host draft withheld 10% of the time (coverage)
        const auto d = w144b::decide_hybrid_fill(on, acc.input(vc_k, 4), dom);
        const double p = d.use_vc ? p_vc_true : p_mtp_true;
        int accepted = 0;
        for (int j = 0; j < 4; ++j) {
            if (u(rng) < p) ++accepted; else break;
        }
        acc.note(d.use_vc, d.use_vc ? d.k : 4, accepted);
        if (d.use_vc) {
            ++vc_fills;
            if (std::strcmp(d.reason, "vc_probe") == 0) ++probes;
            vc_tokens += 1 + accepted;
        } else {
            ++mtp_fills;
            mtp_tokens += 1 + accepted;
        }
    }
}

static void test_hybrid_sim_4xcoding() {
    std::printf("[W144-B] Pillar 2: 4xCoding never-regresses [SIM] (independent-token acceptance model)\n");
    // Case A: V-Cache is WORSE than MTP. After bootstrap, V-Cache must only ever fill as a bounded
    // probe; the slot must stay on MTP. Regret vs. pure MTP is bounded by the probe cadence.
    int vc, mtp, pr, vt, mt;
    // Case A: V-Cache is WORSE than MTP. V-Cache only ever fills as a bounded exploration probe
    // (16 bootstrap + ~1 per explore_every steps); MTP keeps the slot. Regret is bounded by cadence.
    hybrid_sim(0.60, 0.90, DraftDomain::Coding, 2000, 11, vc, mtp, pr, vt, mt);
    ok(vc <= 100, "V-Cache worse: fills bounded to exploration probes (<= 100 of 2000)");
    ok(pr == vc, "every V-Cache fill while V-Cache is worse is an exploration probe");
    ok(mtp >= 1900, "MTP keeps the slot");
    std::printf("  [SIM] p_vc=0.60 p_mtp=0.90: vc_fills=%d (probes %d) mtp_fills=%d\n", vc, pr, mtp);
    // Case B: V-Cache is BETTER. After bootstrap it wins most steps, and a forced MTP probe every
    // max_consec_vc+1 steps keeps p_mtp fresh (never more than 4 consecutive V-Cache fills).
    hybrid_sim(0.98, 0.70, DraftDomain::Coding, 2000, 12, vc, mtp, pr, vt, mt);
        // Steady-state V-Cache share is capped by the policy's own cadences: 10% coverage (host draft
        // withheld), a forced MTP probe every max_consec_vc+1 = 5 steps, and 1 exploration fill per 32:
        // 0.9 * 0.8 * (1 - 1/32) ~ 70% ~ 1394 of 2000. The [SIM] asserts >= 1300 (room for one release).
        ok(vc >= 1300, "V-Cache better: fills ~70% of steps (cadence-capped)");
        ok(mtp >= 2000 / (4 + 1) - 2, "MTP probe steps keep p_mtp fresh (>= 1 in 5)");
    std::printf("  [SIM] p_vc=0.98 p_mtp=0.70: vc_fills=%d (probes %d) mtp_fills=%d\n", vc, pr, mtp);
    // Case C: Prose never takes V-Cache regardless of rates (N92: -9.2% prose trap).
    hybrid_sim(0.99, 0.10, DraftDomain::Prose, 500, 13, vc, mtp, pr, vt, mt);
    ok(vc == 0 && mtp == 500, "Prose: V-Cache never fills, MTP always");
    // Case D: V-Cache is mediocre (E ~0.66, below the depth-4 Kmax bar) but still better than MTP.
    // MTP keeps the slot except for bounded exploration; the few transient evidence wins are
    // legitimate (VC 3.64 vs MTP 2.77 tok/step), not a regression. Never-regress = Case A.
    hybrid_sim(0.84, 0.60, DraftDomain::Coding, 2000, 14, vc, mtp, pr, vt, mt);
    ok(vc <= 120, "p_vc 0.84 vs p_mtp 0.60: V-Cache fills stay bounded (<= 120 of 2000)");
    std::printf("  [SIM] p_vc=0.84 p_mtp=0.60: vc_fills=%d (probes %d) mtp_fills=%d\n", vc, pr, mtp);
    // Case E: V-Cache flips from worse to better mid-run. Exploration + hysteresis must re-discover it.
    {
        w144b::HybridConfig on{};
        on.enabled = true;
        w144b::HybridAccountant acc{};
        std::mt19937 rng(15);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        int wins_after_flip = 0;
        for (int t = 0; t < 3000; ++t) {
            const auto d = w144b::decide_hybrid_fill(on, acc.input(4, 4), DraftDomain::Coding);
            const double p = d.use_vc ? (t < 1500 ? 0.60 : 0.98) : 0.80;
            int accepted = 0;
            for (int j = 0; j < 4; ++j) {
                if (u(rng) < p) ++accepted; else break;
            }
            acc.note(d.use_vc, 4, accepted);
            if (t >= 1500 && d.use_vc && std::strcmp(d.reason, "vc_wins") == 0) ++wins_after_flip;
        }
        // Re-discovery latency is the exploration cadence: ~10 probes x 32 steps ~ 320 steps after the
        // flip before p_vc re-clears the Kmax bar, then ~70% of the remaining ~1180 steps are VC wins.
        ok(wins_after_flip >= 500, "a V-Cache drafter that becomes better is re-discovered (>= 500 evidence wins after the flip)");
        std::printf("  [SIM] flip 0.60 -> 0.98 at t=1500: evidence wins after flip=%d\n", wins_after_flip);
    }
}

// ---------------------------------------------------------------------------------------
// Pillar 2: drafter plumbing (evaluate_hybrid_fill / note_hybrid_verify / telemetry)
// ---------------------------------------------------------------------------------------
static void test_hybrid_drafter_plumbing() {
    std::printf("[W144-B] Pillar 2: drafter hybrid plumbing\n");
    // Toy vocabulary of single letters so a repeating stream yields a long suffix chain.
    std::vector<std::string> pieces;
    for (char ch = 'a'; ch <= 'z'; ++ch) pieces.push_back(std::string(1, ch));
    w143a::VCacheGrammarDrafter::Config c;
    c.enabled = true;
    c.spawn_worker = false;
    c.hybrid_enabled = true;
    w143a::VCacheGrammarDrafter dr;
    dr.start(c);
    dr.bind_vocab(&pieces);
    ok(dr.hybrid_enabled(), "hybrid armed");
    ok(w143a::telemetry().hybrid_enabled.load() == 1u, "hybrid telemetry armed");
    ok(!w143a::VCacheGrammarDrafter().hybrid_enabled(), "default config: hybrid off (bit-identical legacy)");

    // Build a real 4-token suffix draft on slot 3.
    const std::string stream = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    for (int pass = 0; pass < 6; ++pass) {
        for (char ch : stream) {
            const int64_t id = static_cast<int64_t>(ch - 'a');
            dr.publish_token(3, id);
            while (dr.drain_now(3)) {
            }
        }
    }
    const Draft d = dr.read_draft(3);
    ok(d.ready && d.k >= 3, "real suffix draft of length >= 3 available");
    const int shape = std::min(d.k, 4);

    const int mtp_k[4] = {shape, 0, 0, 0};
    const int slot3[4] = {3, 3, 3, 3};
    const DraftDomain coding[4] = {DraftDomain::Coding, DraftDomain::Unknown, DraftDomain::Unknown,
                                   DraftDomain::Unknown};
    const DraftDomain prose[4] = {DraftDomain::Prose, DraftDomain::Unknown, DraftDomain::Unknown,
                                  DraftDomain::Unknown};
    // No metadata -> Unknown -> never fills.
    {
        const auto p = dr.evaluate_hybrid_fill(1, mtp_k);
        ok(!p.use_vc[0] && p.vc_wins == 0 && p.probes == 0, "no domain metadata never fills");
    }
    {
        const auto p = dr.evaluate_hybrid_fill(1, mtp_k, slot3, prose);
        ok(!p.use_vc[0], "Prose never fills through the drafter");
    }
    // Disabled drafter never fills.
    {
        w143a::VCacheGrammarDrafter off;
        off.start(w143a::VCacheGrammarDrafter::Config{});
        const auto p = off.evaluate_hybrid_fill(1, mtp_k, slot3, coding);
        ok(!p.use_vc[0], "hybrid flag off never fills");
        ok(!off.evaluate_hybrid_fill(0, nullptr).use_vc[0], "shape guards");
    }
    // Bootstrap: 4 MTP steps with since_vc growing -> 5th step probes.
    int mtp_before = 0;
    for (int t = 0; t < 4; ++t) {
        const auto p = dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding);
        if (!p.use_vc[0]) ++mtp_before;
        dr.note_hybrid_verify(3, shape, shape, false);  // clean MTP
    }
    ok(mtp_before == 4, "no V-Cache fill before the probe cadence");
    const uint64_t probes0 = w143a::telemetry().hybrid_probes.load();
    const auto probe = dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding);
    ok(probe.use_vc[0] && probe.k[0] == shape && probe.probes == 1, "bootstrap probe fills the whole shape");
    for (int j = 0; j < shape; ++j) ok(probe.ids[0][j] == d.ids[j], "probe copies the real draft ids");
    ok(w143a::telemetry().hybrid_probes.load() == probes0 + 1, "probe counted once");
    // Give V-Cache clean evidence: one probe per probe_every MTP steps until bootstrap_samples.
    int vc_fills = 0;
    for (int t = 0; t < 200 && dr.hybrid_state(3).n_vc < dr.hybrid_config().bootstrap_samples; ++t) {
        const auto p = dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding);
        if (p.use_vc[0]) {
            ++vc_fills;
            dr.note_hybrid_verify(3, shape, shape, true);
        } else {
            dr.note_hybrid_verify(3, shape, shape / 2, false);  // MTP accepts half
        }
    }
    const auto st = dr.hybrid_state(3);
    ok(st.n_vc == dr.hybrid_config().bootstrap_samples && st.n_mtp >= 4, "both EMAs have evidence");
    ok(st.p_vc >= 0.875 && st.p_vc > st.p_mtp, "V-Cache evidence pays for the shape and beats MTP");
    ok(vc_fills == dr.hybrid_config().bootstrap_samples, "exactly bootstrap_samples exploration fills");
    const uint64_t vcw0 = w143a::telemetry().hybrid_vc_wins.load();
    const auto win = dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding);
    ok(win.use_vc[0] && win.vc_wins == 1 && win.k[0] == shape, "V-Cache wins on evidence");
    ok(w143a::telemetry().hybrid_vc_wins.load() == vcw0 + 1, "V-Cache win counted once");
    // stkCA: after max_consec_vc consecutive V-Cache fills, an MTP probe step is forced.
    int streak = 0;
    for (int t = 0; t < 8 && dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding).use_vc[0]; ++t) {
        dr.note_hybrid_verify(3, shape, shape, true);
        ++streak;
    }
    ok(streak == dr.hybrid_config().max_consec_vc - 1, "streak stopped exactly at max_consec_vc");
    ok(!dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding).use_vc[0], "consecutive V-Cache fills are capped (MTP probe forced)");
    // MTP wins: push p_mtp above p_vc while V-Cache still pays for depth (p_vc >= 0.875 at shape 4).
    for (int t = 0; t < 64; ++t) dr.note_hybrid_verify(3, shape, shape, false);  // MTP perfect
    for (int t = 0; t < 64 && dr.hybrid_state(3).p_vc > 0.90; ++t) dr.note_hybrid_verify(3, 4, 3, true);
    const auto st2 = dr.hybrid_state(3);
    ok(st2.p_mtp > st2.p_vc && st2.p_vc >= 0.875, "scenario: MTP better, V-Cache still pays for depth");
    const uint64_t mtw0 = w143a::telemetry().hybrid_mtp_wins.load();
    ok(!dr.evaluate_hybrid_fill(1, mtp_k, slot3, coding).use_vc[0], "MTP keeps the slot when it wins");
    ok(w143a::telemetry().hybrid_mtp_wins.load() == mtw0 + 1, "MTP win counted once");
    // Per-slot isolation: slot 0 has no evidence and is untouched by slot 3's history.
    const auto st0 = dr.hybrid_state(0);
    ok(st0.n_vc == 0 && st0.n_mtp == 0 && st0.p_vc == w144b::kHybridPrior, "per-slot EMAs are isolated");
    ok(dr.hybrid_state(-1).n_vc == 0 && dr.hybrid_state(4).n_vc == 0, "out-of-range slot is empty");
    // reset_slot restarts the cadence counters but keeps the EMAs (per-slot statistics persist).
    dr.reset_slot(3);
    const auto st3 = dr.hybrid_state(3);
    ok(st3.consec_vc == 0 && st3.since_vc == 0 && st3.runlen == 0 && st3.p_vc == st2.p_vc && st3.n_vc == st2.n_vc,
       "reset_slot restarts cadence, keeps EMA evidence");
}

// ---------------------------------------------------------------------------------------
// Pillar 3: canonical sorted keys (exact cardinality) + fairness floor
// ---------------------------------------------------------------------------------------
static void test_canonical_keys() {
    std::printf("[W144-B] Pillar 3: canonical sorted Elastic-12 keys\n");
    // Slot-permutation invariance.
    {
        const int a[4] = {4, 2, 2, 1};
        const int b[4] = {1, 4, 2, 2};
        const int c[4] = {2, 1, 4, 2};
        const uint32_t k = w144b::sorted_key(a, 4);
        ok(k == 0x4221u, "key packs sorted depths descending, 4 bits per slot");
        ok(k == w144b::sorted_key(b, 4) && k == w144b::sorted_key(c, 4), "every permutation -> one key");
        {
            const int e[4] = {4, 2, 1, 1};
            ok(w144b::sorted_key(a, 4) != w144b::sorted_key(e, 4), "distinct multisets -> distinct keys");
        }
        ok(w144b::sorted_key(nullptr, 4) == 0u, "null tuple -> 0");
        ok(w144b::sorted_key(a, 0) == 0u && w144b::sorted_key(a, 5) == 0u, "B out of range -> 0");
        ok(w144b::sorted_key(a, 2) == 0x42u, "B=2 keys exactly the first two entries (B nibbles)");
        // Exhaustive: all 24 permutations of every tuple give the same key.
        int perms = 0;
        for (int k0 = 0; k0 <= 4; ++k0)
            for (int k1 = 0; k1 <= 4; ++k1)
                for (int k2 = 0; k2 <= 4; ++k2)
                    for (int k3 = 0; k3 <= 4; ++k3) {
                        int t[4] = {k0, k1, k2, k3};
                        const uint32_t key = w144b::sorted_key(t, 4);
                        std::array<int, 4> idx = {0, 1, 2, 3};
                        do {
                            int p[4] = {t[idx[0]], t[idx[1]], t[idx[2]], t[idx[3]]};
                            ok(w144b::sorted_key(p, 4) == key, "permutation invariance (exhaustive 625 x 24)");
                            ++perms;
                        } while (std::next_permutation(idx.begin(), idx.end()));
                    }
        ok(perms == 625 * 24, "all 15000 permutation checks ran");
    }
    // Exact cardinality: the mission's numbers vs the Elastic-12 model, cross-checked independently.
    {
        const auto base = w144b::tuple_cardinality(4, 12, 4, 0);
        const auto floor1 = w144b::tuple_cardinality(4, 12, 4, 1);
        std::printf("  B=4 M<=12 k<=4            : unsorted=%d sorted=%d\n", base.unsorted, base.sorted);
        std::printf("  B=4 M<=12 k in [1,4] floor: unsorted=%d sorted=%d\n", floor1.unsorted, floor1.sorted);
        ok(base.unsorted == 355, "355 unsorted tuples (closed form: C(12,4) - 4 C(7,4) = 355)");
        ok(base.sorted == 39, "39 canonical sorted keys");
        ok(floor1.unsorted == 66, "66 unsorted tuples under k_min=1 (C(8,4) - 4 = 66)");
        ok(floor1.sorted == 11, "11 canonical sorted keys under k_min=1 (the fairness-floor row)");
        ok(base.sorted != 11 || floor1.sorted != 5, "mission's '11 / 5' pair is NOT this model");
        ok(w144b::canonical_key_count(false) == 39 && w144b::canonical_key_count(true) == 11,
           "canonical_key_count mirrors the enumeration");
        ok(w142a::canonical_key_count(false) == 39 && w142a::canonical_key_count(true) == 11,
           "w142a re-exports the same exact count");
        // Independent DP (sorted) and closed form (unsorted) over a sweep of shapes.
        for (int kmax = 1; kmax <= 4; ++kmax) {
            for (int kmin = 0; kmin <= kmax; ++kmin) {
                for (int M = 4; M <= 16; ++M) {
                    const auto tc = w144b::tuple_cardinality(4, M, kmax, kmin);
                    const int dp = dp_sorted_tuples(4, M - 4, kmin, kmax);
                    const int cf = closed_form_unsorted(4, M - 4, kmin, kmax);
                    ok(tc.sorted == dp, "sorted count == independent DP");
                    ok(tc.unsorted == cf, "unsorted count == closed form");
                    ok(tc.sorted <= tc.unsorted, "keys never exceed tuples");
                }
            }
        }
        // Monotone in M and in the floor direction.
        for (int M = 4; M < 16; ++M) {
            ok(w144b::tuple_cardinality(4, M + 1, 4, 0).sorted >= w144b::tuple_cardinality(4, M, 4, 0).sorted,
               "key count monotone in M");
        }
        ok(w144b::tuple_cardinality(4, 12, 4, 1).sorted < w144b::tuple_cardinality(4, 12, 4, 0).sorted,
           "the fairness floor strictly shrinks the key space");
        // The 11 floor keys, listed explicitly.
        std::set<uint32_t> keys;
        for (int a = 1; a <= 4; ++a)
            for (int b = 1; b <= 4; ++b)
                for (int c = 1; c <= 4; ++c)
                    for (int d = 1; d <= 4; ++d) {
                        const int t[4] = {a, b, c, d};
                        if (4 + a + b + c + d <= 12) keys.insert(w144b::sorted_key(t, 4));
                    }
        const std::set<uint32_t> expected = {0x1111u, 0x2111u, 0x2211u, 0x2221u, 0x2222u,
                                             0x3111u, 0x3211u, 0x3221u, 0x3311u, 0x4111u, 0x4211u};
        ok(keys == expected, "the 11 k_min=1 keys are exactly {1111,2111,2211,2221,2222,3111,3211,3221,3311,4111,4211}");
        ok(w144b::tuple_cardinality(4, 12, 4, 0).sorted == 39 && keys.size() == 11, "cardinality recap");
        // Guard rails.
        ok(w144b::tuple_cardinality(0, 12, 4, 0).sorted == 0, "B=0 -> 0");
        ok(w144b::tuple_cardinality(5, 12, 4, 0).sorted == 0, "B>4 -> 0");
        ok(w144b::tuple_cardinality(4, 3, 4, 0).sorted == 0, "M<B -> 0");
        ok(w144b::tuple_cardinality(4, 12, 3, 4).sorted == 0, "kmin>kmax -> 0");
        ok(w144b::tuple_cardinality(4, 12, 5, 0).sorted == 0, "kmax>4 -> 0");
        ok(w144b::tuple_cardinality(1, 12, 4, 0).sorted == 5, "B=1: 5 keys {0,1,2,3,4}");
        ok(w144b::tuple_cardinality(2, 12, 4, 0).sorted == 15, "B=2: 15 keys (multisets of 2 from 5)");
    }
}

static void test_fairness_floor() {
    std::printf("[W144-B] Pillar 3: fairness floor k_min=1\n");
    // (a) headroom lifts a starved drafting slot.
    {
        const int k[4] = {2, 2, 0, 2};
        const int cap[4] = {4, 4, 4, 4};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 1);
        ok(f.ok && f.k[2] == 1 && f.rows == 11 && f.lifted == 1, "headroom lifts the starved slot");
        ok(f.k[0] == 2 && f.k[1] == 2 && f.k[3] == 2, "donors untouched when headroom exists");
    }
    // (b) no headroom: take from the deepest donor.
    {
        const int k[4] = {4, 4, 0, 0};
        const int cap[4] = {4, 4, 4, 4};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 1);
        ok(f.ok && f.rows == 12, "rows stay at the Elastic-12 ceiling");
        ok(f.k[2] == 1 && f.k[3] == 1 && f.k[0] + f.k[1] == 6, "both starved slots lifted from the deepest donors");
        ok(f.lifted == 2, "two lifts");
        ok(f.k[0] >= 1 && f.k[1] >= 1, "donors never drop below the floor");
    }
    // (c) infeasible: nothing to take -> unchanged, fail closed.
    {
        const int k[4] = {1, 1, 0, 1};
        const int cap[4] = {4, 4, 4, 4};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 7, 1);  // rows == 7 == M: no headroom, donors at 1
        ok(!f.ok && f.k[0] == 1 && f.k[1] == 1 && f.k[2] == 0 && f.k[3] == 1 && f.rows == 7,
           "infeasible floor returns the plan unchanged (fail closed)");
    }
    // (d) non-drafting slots (cap 0) are never lifted.
    {
        const int k[4] = {0, 4, 4, 0};
        const int cap[4] = {0, 4, 4, 0};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 1);
        ok(f.ok && f.k[0] == 0 && f.k[3] == 0 && f.rows == 12 && f.lifted == 0, "cap=0 slots keep k=0");
    }
    // (e) an already-fair plan is a no-op; an invalid plan is unchanged.
    {
        const int k[4] = {3, 1, 1, 1};
        const int cap[4] = {4, 4, 4, 4};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 1);
        ok(f.ok && f.lifted == 0 && f.rows == 10, "fair plan untouched");
        const int bad[4] = {4, 4, 4, 4};
        const auto g = w144b::apply_fairness_floor(bad, cap, 4, 12, 1);
        ok(!g.ok && g.rows == 20 && g.k[0] == 4, "rows > M: unchanged, fail closed");
        ok(!w144b::apply_fairness_floor(nullptr, cap, 4, 12, 1).ok, "null k -> fail closed");
        ok(!w144b::apply_fairness_floor(k, nullptr, 4, 12, 1).ok, "null cap -> fail closed");
    }
    // (f) k_min = 0 is a no-op.
    {
        const int k[4] = {0, 2, 0, 2};
        const int cap[4] = {4, 4, 4, 4};
        const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 0);
        ok(f.ok && f.lifted == 0 && f.k[0] == 0, "k_min 0 lifts nothing");
    }
    // Permutation invariance of the floored multiset.
    {
        std::mt19937 rng(144);
        for (int it = 0; it < 2000; ++it) {
            int k[4], cap[4];
            for (int i = 0; i < 4; ++i) {
                cap[i] = int(rng() % 5);
                k[i] = int(rng() % (cap[i] + 1));
            }
            int rows = 4;
            for (int i = 0; i < 4; ++i) rows += k[i];
            if (rows > 12) continue;
            const auto f = w144b::apply_fairness_floor(k, cap, 4, 12, 1);
            std::array<int, 4> idx = {0, 1, 2, 3};
            std::shuffle(idx.begin(), idx.end(), rng);
            int kp[4], capp[4];
            for (int i = 0; i < 4; ++i) { kp[i] = k[idx[i]]; capp[i] = cap[idx[i]]; }
            const auto g = w144b::apply_fairness_floor(kp, capp, 4, 12, 1);
            ok(f.ok == g.ok, "floor feasibility is permutation invariant");
            if (f.ok) {
                ok(w144b::sorted_key(f.k, 4) == w144b::sorted_key(g.k, 4), "floored multiset is permutation invariant");
                ok(f.rows <= 12, "Elastic-12 invariant holds after the floor");
                for (int i = 0; i < 4; ++i) {
                    ok(f.k[i] <= std::max(cap[i], 0), "k never exceeds the slot cap");
                    ok(cap[i] < 1 || f.k[i] >= 1, "every drafting slot has k >= 1");
                }
            }
        }
    }
    // w142a integration on real allocator output: exhaustive 24-code slot space + B=1..4.
    {
        w142a::SlotSignals s[4]{};
        for (int B = 1, count = 24; B <= 4; ++B, count *= 24) {
            for (int i = 0; i < count; ++i) {
                int code = i;
                for (int b = 0; b < B; ++b, code /= 24) {
                    const int v = code % 24;
                    constexpr float confidence[] = {0.1f, 0.6f, 0.95f};
                    s[b] = {v & 1 ? 0 : 4, v & 2 ? 4 : 0, v & 4 ? 4 : 0, confidence[v / 8], 0.9f};
                }
                const auto p = w142a::allocate_elastic12(B, s, 12, 4);
                ok(p.ok, "allocator ok");
                const auto q = w142a::with_fairness_floor(p, s, B, 12, true);
                int extra = 0, rows = B;
                for (int b = 0; b < B; ++b) {
                    rows += q.k[b];
                    extra += std::max(0, q.k[b] - 2);
                    ok(q.k[b] <= s[b].cap, "floored plan respects the slot cap");
                    ok(q.k[b] >= p.k[b], "the floor never lowers a slot below the allocator's output");
                    ok(s[b].cap < 1 || q.k[b] >= 1, "every drafting slot has >= 1 row after the floor");
                }
                ok(rows == q.rows && rows <= 12, "rows == B + sum(k) <= 12");
                ok(extra == q.redistributed, "redistributed == sum(max(0, k-2)) (W142-A invariant)");
                ok(w142a::with_fairness_floor(p, s, B, 12, false).k[0] == p.k[0], "flag off: plan unchanged");
                // canonical key invariant under all B! slot permutations of the allocator inputs
                std::array<int, 4> idx = {0, 1, 2, 3};
                const uint32_t key = w142a::canonical_key(q, B);
                do {
                    w142a::SlotSignals sp[4]{};
                    for (int b = 0; b < B; ++b) sp[b] = s[idx[b]];
                    const auto pp = w142a::allocate_elastic12(B, sp, 12, 4);
                    const auto qq = w142a::with_fairness_floor(pp, sp, B, 12, true);
                    ok(w142a::canonical_key(qq, B) == key, "canonical key invariant under slot permutation");
                } while (std::next_permutation(idx.begin(), idx.begin() + B));
            }
        }
        ok(w142a::canonical_key(w142a::Elastic12Plan{}, 4) == 0u, "an invalid plan has key 0");
        // The un-floored allocator output is still keyed (no behaviour change when the flag is off).
        for (auto& x : s) x = {4, 0, 0, 0.9f, 0.95f};
        const auto p = w142a::allocate_elastic12(4, s);
        ok(w142a::canonical_key(p, 4) == 0x2222u, "(2,2,2,2) -> 0x2222");
        ok(w142a::with_fairness_floor(p, nullptr, 4, 12, true).k[0] == p.k[0], "null slots -> unchanged");
    }
}

// ---------------------------------------------------------------------------------------
// Header hygiene + settings registry
// ---------------------------------------------------------------------------------------
static std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static size_t count_occurrences(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) ++n;
    return n;
}

static void test_hygiene_and_registry() {
    std::printf("[W144-B] header hygiene + settings registry\n");
    // Source-relative paths so the test runs from any working directory (CMake build dir or repo root).
    std::string dir(__FILE__);
    size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? std::string(".") : dir.substr(0, slash);
    const std::string inc = dir + "/../include/";
    const std::string w144 = read_text_file(inc + "nemochonk_w144_b_k0_domain_and_sorted_e12.hpp");
    const std::string w143 = read_text_file(inc + "nemochonk_w143_a_vcache_grammar_drafter.hpp");
    const std::string w142 = read_text_file(inc + "nemochonk_w142_a_elastic12_draft.hpp");
    ok(!w144.empty() && !w143.empty() && !w142.empty(), "headers readable (source-relative)");
    for (const std::string* h : {&w144, &w143, &w142}) {
        ok(count_occurrences(*h, "#include <regex>") == 0, "no <regex>");
        ok(count_occurrences(*h, "#include <cuda") + count_occurrences(*h, "#include <hip") +
               count_occurrences(*h, "#include <torch") == 0,
           "no CUDA/HIP/torch includes");
        ok(count_occurrences(*h, "namespace hf::nemochonk {") == 0 &&
               count_occurrences(*h, "namespace nemochonk {") == 0,
           "never declares anything in top-level nemochonk::*");
    }
    // w144b is a leaf: only std includes.
    ok(count_occurrences(w144, "#include \"") == 0, "w144b has zero internal/external header deps");
    ok(count_occurrences(w143, "#include \"nemochonk_w144_b_k0_domain_and_sorted_e12.hpp\"") == 1,
       "w143a includes w144b exactly once");
    ok(count_occurrences(w142, "#include \"nemochonk_w144_b_k0_domain_and_sorted_e12.hpp\"") == 1,
       "w142a includes w144b exactly once");

    const std::string reg = read_text_file(inc + "settings_registry.hpp");
    ok(!reg.empty(), "settings_registry.hpp readable");
    for (const char* key : {w144b::kEnvAcceptGatedHybrid, w144b::kEnvElastic12CanonicalSort}) {
        ok(count_occurrences(reg, std::string("detail::mk_bool(\"") + key + "\"") == 1,
           "flag declared exactly once via mk_bool");
        ok(count_occurrences(reg, std::string("\"") + key + "\"") == 1, "flag name unique");
        const size_t pos = reg.find(std::string("detail::mk_bool(\"") + key + "\"");
        ok(pos != std::string::npos && reg.find(", \"0\",", pos) < pos + 200, "flag default is \"0\"");
    }
    // The W143-A registry invariants still hold (its own test re-checks them too).
    ok(count_occurrences(reg, "\"NEFON_B4_VCACHE_GRAMMAR_DRAFTER\"") == 1, "W143-A enable flag still unique");
    ok(count_occurrences(reg, "\"NEFON_B4_VCACHE_K0_MTP_BYPASS\"") == 1, "W143-A k0 flag still unique");
    ok(count_occurrences(reg, "\"NEFON_B4_ELASTIC12_DRAFT\"") == 1, "W142-A flag still unique");

    // Runtime registry: unique names, Bool type, default "0".
    std::set<std::string_view> names;
    int found_hybrid = 0, found_canon = 0;
    for (const auto& spec : hf::settings::registry()) {
        ok(names.insert(spec.name).second, "settings registry names unique");
        const std::string_view n(spec.name);
        if (n == w144b::kEnvAcceptGatedHybrid || n == w144b::kEnvElastic12CanonicalSort) {
            ok(spec.type == hf::settings::Type::Bool, "new flag is Bool");
            ok(std::string_view(spec.default_value) == "0", "new flag defaults to 0");
            (n == w144b::kEnvAcceptGatedHybrid ? found_hybrid : found_canon) += 1;
        }
    }
    ok(found_hybrid == 1 && found_canon == 1, "both flags present in the runtime registry");
}

int main() {
    std::printf("[W144-B] CPU test start (0%% GPU)\n");
    test_domain_predicate();
    test_decide_k0_strict();
    test_evaluate_k0_plumbing();
    test_rev_index_high_load();
    test_hybrid_policy();
    test_hybrid_sim_4xcoding();
    test_hybrid_drafter_plumbing();
    test_canonical_keys();
    test_fairness_floor();
    test_hygiene_and_registry();
    std::printf("[W144-B] %d/%d checks %s\n", g_checks - g_fails, g_checks, g_fails ? "FAIL" : "PASS");
    std::printf("RESULT: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
