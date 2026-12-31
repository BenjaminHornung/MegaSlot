// Wave-115 Opus-2 CPU regression test (0 % GPU). Build with -fsanitize=address,undefined.
//
//   P0 #2  FastLoop M=8 observer: eligibility uses the ACTIVE decode cohort
//          (fastloop_m8_wiring::resolve_active_batch_slots(active_batch_num_slots_)),
//          not boot-time max_batch_slots_ (=4 on :4481), so solo max/persistent steps on a
//          B=4 server report real steps / lookahead_hits / lookahead_hit_rate / rollbacks.
//   P1     B=4 SpecDepth: exact reject-reason precedence, opt-in persistent participation
//          (NEFON_B4_SPECDEPTH_ALLOW_PERSISTENT, default OFF = bit-identical to W114),
//          persistent threshold never looser than h_easy, worst-H_min histogram buckets.
//   P0 #1  SpecDepth long-context guard helper (see nemochonk_w111_b4_turbo.hpp).
#include "nemochonk_fastloop_m8_wiring.hpp"
#include "nemochonk_w111_b4_turbo.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
int g_fail = 0;
int g_pass = 0;
void check_impl(bool ok, const char* expr, int line) {
    if (ok) { ++g_pass; return; }
    ++g_fail;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

namespace fm8 = hf::nemochonk::fastloop_m8_wiring;
namespace fl = hf::nemochonk::fastloop;
namespace w111 = hf::nemochonk::w111;

// ---------------------------------------------------------------------------
// P0 #2
// ---------------------------------------------------------------------------
void test_fastloop_active_batch() {
    std::printf("[T1] FastLoop M=8 active-batch eligibility (solo on max_batch=4 server)\n");
    CHECK(fm8::resolve_active_batch_slots(0) == 1);
    CHECK(fm8::resolve_active_batch_slots(1) == 1);
    CHECK(fm8::resolve_active_batch_slots(2) == 2);
    CHECK(fm8::resolve_active_batch_slots(4) == 4);

    // Old W114 behaviour (boot-time B=4) -> always batch_gt_1 (the live [M] symptom).
    {
        fm8::EligibilityInput e{};
        e.flag_enabled = true; e.batch_slots = 4; e.M = 4; e.effort_tier = fm8::kEffortMax;
        const auto r = fm8::evaluate_fastloop_m8_eligible(e);
        CHECK(!r.eligible);
        CHECK(r.reason == fm8::RejectReason::BatchGt1);
    }
    // W115: solo step (active_batch_num_slots_ == 0 outside forward_batch_*) -> eligible for max + persistent.
    for (int tier : {fm8::kEffortMax, fm8::kEffortPersistent, fm8::kEffortHigh}) {
        fm8::EligibilityInput e{};
        e.flag_enabled = true; e.batch_slots = fm8::resolve_active_batch_slots(0);
        e.M = 4; e.effort_tier = tier;
        CHECK(fm8::evaluate_fastloop_m8_eligible(e).eligible);
    }
    // Active batched cohort still rejected.
    {
        fm8::EligibilityInput e{};
        e.flag_enabled = true; e.batch_slots = fm8::resolve_active_batch_slots(4);
        e.M = 4; e.effort_tier = fm8::kEffortMax;
        CHECK(fm8::evaluate_fastloop_m8_eligible(e).reason == fm8::RejectReason::BatchGt1);
    }
}

void test_fastloop_solo_telemetry() {
    std::printf("[T2] FastLoop M=8 controller: solo steps produce real steps/hits/rollbacks/hit_rate\n");
    fm8::Controller c;
    c.set_enabled(true);
    c.reanchor(fl::RollbackBackend::kDeltaLog, 0);
    int64_t pos = 104206;  // the live 104K HOT case
    std::vector<int64_t> toks(4, 7);
    int hits = 0, rbs = 0, fb = 0;
    for (int i = 0; i < 260; ++i) {
        fm8::StepInput in{};
        in.elig.flag_enabled = true;
        in.elig.batch_slots = fm8::resolve_active_batch_slots(/*active_batch_num_slots_=*/0);
        in.elig.effort_tier = (i & 1) ? fm8::kEffortMax : fm8::kEffortPersistent;
        // every 10th step is a short M=2 round (fallback m_not_front_window_4)
        in.elig.M = (i % 10 == 9) ? 2 : 4;
        in.K = in.elig.M - 1;
        in.n_acc = (in.elig.M == 4) ? (i % 4) : 0;
        in.base_pos = pos;
        in.toks = toks.data();
        const auto r = c.observe_verify_step(in);
        if (!r.eligible) { ++fb; pos += 1; continue; }
        if (in.n_acc == in.K) ++hits; else ++rbs;
        pos += in.n_acc + 1;
    }
    const fm8::TelemetrySnapshot t = c.telemetry();
    CHECK(t.enabled);
    CHECK(t.steps == static_cast<uint64_t>(260 - fb));
    CHECK(t.steps > 0);
    CHECK(t.fallbacks == static_cast<uint64_t>(fb));
    CHECK(t.lookahead_hits == static_cast<uint64_t>(hits));
    CHECK(t.rollbacks == static_cast<uint64_t>(rbs));
    CHECK(t.steps == t.lookahead_hits + t.rollbacks);
    const double hr = fm8::lookahead_hit_rate(t);
    CHECK(std::fabs(hr - static_cast<double>(hits) / static_cast<double>(t.steps)) < 1e-12);
    CHECK(std::string_view(t.reject_reason) == "m_not_front_window_4");
    fm8::TelemetrySnapshot z{};
    CHECK(fm8::lookahead_hit_rate(z) == 0.0);
}

// ---------------------------------------------------------------------------
// P1
// ---------------------------------------------------------------------------
struct Cohort {
    int32_t slot_ids[4] = {0, 1, 2, 3};
    int dk[4] = {3, 3, 3, 3};
    bool v4_skip[4] = {false, false, false, false};
    int32_t stop_tok[4] = {-1, -1, -1, -1};
    float prob[4] = {0.99f, 0.99f, 0.99f, 0.99f};
    bool prob_valid[4] = {true, true, true, true};
    w111::B4SpecDepthStepInput in(float h_easy = 0.15f, bool allow_p = false, float h_p = -1.0f) {
        w111::B4SpecDepthStepInput x{};
        x.enabled = true; x.step_v4_active = true; x.B = 4;
        x.slot_ids = slot_ids; x.slot_dk = dk; x.slot_v4_skip = v4_skip; x.slot_stop_tok = stop_tok;
        x.last_draft_prob = prob; x.last_draft_prob_valid = prob_valid; x.max_slots = 4;
        x.h_easy_nats = h_easy; x.allow_with_persistent = allow_p; x.h_easy_persistent_nats = h_p;
        return x;
    }
};

void test_b4sd_reasons() {
    std::printf("[T3] B=4 SpecDepth exact reject reasons + default-OFF persistent (W114 0/124 repro)\n");
    using R = w111::B4SpecDepthReject;
    {   // all easy -> base
        Cohort c;
        const auto d = w111::resolve_b4_specdepth_step(c.in());
        CHECK(d.route_base_1x1); CHECK(d.reject == R::None); CHECK(d.evaluated_slots == 4);
    }
    {   // 2x max + 2x persistent, all very confident: W114 default -> always full V4 (live 0/124)
        Cohort c; c.stop_tok[2] = 5; c.stop_tok[3] = 5;
        const auto d = w111::resolve_b4_specdepth_step(c.in());
        CHECK(!d.route_base_1x1); CHECK(d.reject == R::PersistentSlot); CHECK(d.persistent_slots == 1);
        // W115 opt-in -> base
        const auto d2 = w111::resolve_b4_specdepth_step(c.in(0.15f, true));
        CHECK(d2.route_base_1x1); CHECK(d2.reject == R::None); CHECK(d2.persistent_slots == 2);
        // stricter persistent threshold: p=0.99 -> H=0.01005 > 0.005 -> hard
        const auto d3 = w111::resolve_b4_specdepth_step(c.in(0.15f, true, 0.005f));
        CHECK(!d3.route_base_1x1); CHECK(d3.reject == R::HardSlot);
        // looser persistent threshold is clamped to h_easy: p=0.85 -> H=0.1625 > 0.15
        c.prob[2] = 0.85f;
        const auto d4 = w111::resolve_b4_specdepth_step(c.in(0.15f, true, 1.5f));
        CHECK(!d4.route_base_1x1); CHECK(d4.reject == R::HardSlot);
        // ...but passes when h_easy itself is raised (tunable) to 0.20
        const auto d5 = w111::resolve_b4_specdepth_step(c.in(0.20f, true, -1.0f));
        CHECK(d5.route_base_1x1);
    }
    {   // no draft
        Cohort c; c.dk[1] = 0;
        CHECK(w111::resolve_b4_specdepth_step(c.in()).reject == R::NoDraft);
        Cohort c2; c2.prob_valid[3] = false;
        CHECK(w111::resolve_b4_specdepth_step(c2.in()).reject == R::NoDraft);
    }
    {   // invalid prob
        Cohort c; c.prob[0] = std::nanf("");
        CHECK(w111::resolve_b4_specdepth_step(c.in()).reject == R::InvalidProb);
        Cohort c2; c2.prob[0] = 0.0f;
        CHECK(w111::resolve_b4_specdepth_step(c2.in()).reject == R::InvalidProb);
    }
    {   // hard slot + worst h tracking
        Cohort c; c.prob[1] = 0.5f;  // H = 0.693
        const auto d = w111::resolve_b4_specdepth_step(c.in());
        CHECK(d.reject == R::HardSlot);
        CHECK(std::fabs(d.max_slot_h_min - 0.6931472f) < 1e-4f);
        CHECK(w111::b4_specdepth_h_bucket(d.max_slot_h_min) == 6);
    }
    {   // all effort=none
        Cohort c; for (bool& b : c.v4_skip) b = true;
        const auto d = w111::resolve_b4_specdepth_step(c.in());
        CHECK(!d.route_base_1x1); CHECK(d.reject == R::AllSkipped);
    }
    {   // inactive
        Cohort c; auto x = c.in(); x.enabled = false;
        CHECK(w111::resolve_b4_specdepth_step(x).reject == R::Inactive);
        auto y = c.in(); y.h_easy_nats = std::nanf("");
        CHECK(w111::resolve_b4_specdepth_step(y).reject == R::Inactive);
    }
    // Precedence: persistent before no-draft (default OFF) -- matches the old early-return order.
    {
        Cohort c; c.stop_tok[0] = 1; c.dk[0] = 0;
        CHECK(w111::resolve_b4_specdepth_step(c.in()).reject == R::PersistentSlot);
        CHECK(w111::resolve_b4_specdepth_step(c.in(0.15f, true)).reject == R::NoDraft);
    }
    CHECK(std::string_view(w111::kB4SpecDepthRejectStr[static_cast<int>(R::PersistentSlot)]) == "persistent_slot");
}

void test_b4sd_default_equivalence() {
    std::printf("[T4] B=4 SpecDepth default (allow=0) route bit-identical to W114 logic (randomized)\n");
    // W114 reference implementation (copied verbatim semantics).
    auto ref = [](const w111::B4SpecDepthStepInput& in) -> bool {
        if (!in.enabled || !in.step_v4_active || in.B <= 0 || in.B > in.max_slots ||
            !in.slot_ids || !in.slot_dk || !in.last_draft_prob || !in.last_draft_prob_valid ||
            !(in.h_easy_nats >= 0.0f) || !std::isfinite(in.h_easy_nats)) return false;
        int eval_cnt = 0;
        for (int b = 0; b < in.B; ++b) {
            const int slot = in.slot_ids[b];
            if (slot < 0 || slot >= in.max_slots) return false;
            if (in.slot_v4_skip && in.slot_v4_skip[slot]) continue;
            if (in.slot_stop_tok && in.slot_stop_tok[b] >= 0) return false;
            if (in.slot_dk[b] <= 0 || !in.last_draft_prob_valid[slot]) return false;
            const float p0 = in.last_draft_prob[slot];
            if (!std::isfinite(p0) || p0 <= 0.0f) return false;
            const float h = -std::log(std::clamp(p0, 1e-7f, 1.0f));
            ++eval_cnt;
            if (h > in.h_easy_nats) return false;
        }
        return eval_cnt > 0;
    };
    uint64_t rng = 0x115115115ULL;
    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    int mismatches = 0, base_n = 0;
    for (int it = 0; it < 200000; ++it) {
        Cohort c;
        for (int b = 0; b < 4; ++b) {
            c.dk[b] = static_cast<int>(nxt() % 4);
            c.v4_skip[b] = (nxt() % 7) == 0;
            c.stop_tok[b] = (nxt() % 5) == 0 ? 3 : -1;
            c.prob[b] = 0.6f + 0.4f * static_cast<float>(nxt() % 10001) / 10000.0f;
            c.prob_valid[b] = (nxt() % 13) != 0;
        }
        const float h = 0.05f * static_cast<float>(nxt() % 8);
        const auto x = c.in(h);
        const bool got = w111::resolve_b4_specdepth_step(x).route_base_1x1;
        if (got != ref(x)) ++mismatches;
        base_n += got ? 1 : 0;
    }
    CHECK(mismatches == 0);
    CHECK(base_n > 0);
}

void test_b4sd_env_and_hist() {
    std::printf("[T5] persistent threshold parse + histogram edges\n");
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent(nullptr, 0.15f) == 0.15f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("", 0.15f) == 0.15f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("abc", 0.15f) == 0.15f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("0.05", 0.15f) == 0.05f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("0.9", 0.15f) == 0.15f);   // never looser
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("-1", 0.15f) == 0.0f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("inf", 0.15f) == 0.15f);
    CHECK(w111::resolve_b4_specdepth_h_easy_persistent("0.1", std::nanf("")) == 0.1f);
    CHECK(w111::b4_specdepth_h_bucket(0.0f) == 0);
    CHECK(w111::b4_specdepth_h_bucket(0.05f) == 0);
    CHECK(w111::b4_specdepth_h_bucket(0.0501f) == 1);
    CHECK(w111::b4_specdepth_h_bucket(0.15f) == 2);
    CHECK(w111::b4_specdepth_h_bucket(0.16f) == 3);
    CHECK(w111::b4_specdepth_h_bucket(1.0f) == 6);
    CHECK(w111::b4_specdepth_h_bucket(1.01f) == 7);
    CHECK(w111::b4_specdepth_h_bucket(std::nanf("")) == 0);
    CHECK(w111::b4_specdepth_h_bucket(-1.0f) == 0);
    // Unanimity math [SIM]: P(all 4 slots easy) = q^4. q=0.55 -> 9.2% (matches live 12/134=9.0%).
    const double q = 0.55;
    CHECK(std::fabs(std::pow(q, 4) - 0.0915) < 1e-3);
}

void test_specdepth_longctx_bypass() {
    std::printf("[T6] SpecDepth long-context bypass helper (P0 #1, default OFF)\n");
    CHECK(w111::specdepth_longctx_bypass_pos() == 0);  // env unset in test => OFF
    CHECK(!w111::specdepth_longctx_bypass(104206, 0));
    CHECK(!w111::specdepth_longctx_bypass(0, 65536));
    CHECK(!w111::specdepth_longctx_bypass(65535, 65536));
    CHECK(w111::specdepth_longctx_bypass(65536, 65536));
    CHECK(w111::specdepth_longctx_bypass(125000, 65536));
    w111::specdepth_longctx_bypass_rounds().fetch_add(2);
    CHECK(w111::specdepth_longctx_bypass_rounds().load() == 2);
}

}  // namespace

int main() {
    test_specdepth_longctx_bypass();
    test_fastloop_active_batch();
    test_fastloop_solo_telemetry();
    test_b4sd_reasons();
    test_b4sd_default_equivalence();
    test_b4sd_env_and_hist();
    std::printf("test_w115_opus2_fastloop_b4sd_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
