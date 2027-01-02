#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "nemochonk_w136_b_mtp_turbo.hpp"
#include "settings_registry.hpp"

namespace {

int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s\n", msg); \
        ++g_fail; \
    } else { \
        std::fprintf(stdout, "[PASS] %s\n", msg); \
    } \
} while (0)

void test_conf_stop_default_off() {
    // Default OFF: tau=0.0 => no conf-stop, legacy behavior.
    CHECK(!hf::nemochonk::w136b::conf_stop_enabled(0.0f), "conf_stop disabled at tau=0.0");
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.01f, 0.0f), "tau=0 does not stop low p0");
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.99f, 0.0f), "tau=0 does not stop high p0");

    auto d = hf::nemochonk::w136b::eval_conf_stop_slot(/*normal_gate_would_continue=*/true, /*step=*/0, /*want_k=*/2, 0.1f, 0.0f);
    CHECK(!d.conf_stopped && d.continue_pass2, "default OFF keeps pass-2 when gate would continue");

    auto d2 = hf::nemochonk::w136b::eval_conf_stop_slot(/*normal_gate_would_continue=*/false, /*step=*/0, /*want_k=*/2, 0.1f, 0.0f);
    CHECK(!d2.conf_stopped && !d2.continue_pass2, "default OFF preserves normal gate stop");
}

void test_conf_stop_tau_035() {
    const float tau = 0.35f;
    CHECK(hf::nemochonk::w136b::conf_stop_enabled(tau), "conf_stop enabled at tau=0.35");
    // Below tau => stop at K=1
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(0.0f, tau), "p0=0.0 < 0.35 stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(0.1f, tau), "p0=0.1 < 0.35 stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(0.3499f, tau), "p0=0.3499 < 0.35 stops");
    // At/above tau => continue to K=2
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.35f, tau), "p0==0.35 continues");
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.3501f, tau), "p0=0.3501 continues");
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.95f, tau), "p0=0.95 continues");

    auto low = hf::nemochonk::w136b::eval_conf_stop_slot(true, 0, 2, 0.10f, tau);
    CHECK(low.conf_stopped && !low.continue_pass2, "low-conf slot conf-stopped at step0");
    auto high = hf::nemochonk::w136b::eval_conf_stop_slot(true, 0, 2, 0.90f, tau);
    CHECK(!high.conf_stopped && high.continue_pass2, "high-conf slot continues to pass-2");
    // Normal gate already stopped => do not mark as conf-stop.
    auto gate_stop = hf::nemochonk::w136b::eval_conf_stop_slot(false, 0, 2, 0.10f, tau);
    CHECK(!gate_stop.conf_stopped && !gate_stop.continue_pass2, "normal gate stop not counted as conf-stop");
    // Step 1+ never conf-stopped by this rule.
    auto step1 = hf::nemochonk::w136b::eval_conf_stop_slot(true, 1, 2, 0.10f, tau);
    CHECK(!step1.conf_stopped && step1.continue_pass2, "conf-stop rule is step-0 only");
    // want_k<=1 means no pass-2 anyway.
    auto k1 = hf::nemochonk::w136b::eval_conf_stop_slot(true, 0, 1, 0.10f, tau);
    CHECK(!k1.conf_stopped && k1.continue_pass2, "want_k<=1 not conf-stopped");
}

void test_conf_stop_nan_inf_fail_closed() {
    const float tau = 0.35f;
    const float nanv = std::nanf("");
    const float infv = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(nanv, tau), "NaN p0 fail-closed stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(infv, tau), "Inf p0 fail-closed stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(ninf, tau), "-Inf p0 fail-closed stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(-0.1f, tau), "negative p0 fail-closed stops");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(1.1f, tau), "p0>1 fail-closed stops");
}

void test_full_batch_stop_detection() {
    // All slots conf-stopped => full pass skip.
    const bool conf[4] = {true, true, true, true};
    const bool stopped[4] = {true, true, true, true};
    auto st = hf::nemochonk::w136b::compute_conf_stop_step_stats(conf, stopped, 4);
    CHECK(st.conf_stop_slots == 4, "full stop counts 4 conf-stopped slots");
    CHECK(st.full_pass_skip, "all slots stopped after pass-0 => full pass skip");

    // Mixed: 2 conf-stopped, 1 gate-stopped, 1 continued => not full skip.
    const bool conf2[4] = {true, false, true, false};
    const bool stopped2[4] = {true, true, true, false};
    auto st2 = hf::nemochonk::w136b::compute_conf_stop_step_stats(conf2, stopped2, 4);
    CHECK(st2.conf_stop_slots == 2, "mixed case counts only conf-stopped slots");
    CHECK(!st2.full_pass_skip, "mixed case is not full pass skip");

    // All stopped but none by conf-stop (normal gate) => not a conf-stop full skip.
    const bool conf3[4] = {false, false, false, false};
    const bool stopped3[4] = {true, true, true, true};
    auto st3 = hf::nemochonk::w136b::compute_conf_stop_step_stats(conf3, stopped3, 4);
    CHECK(st3.conf_stop_slots == 0, "normal-gate full stop has 0 conf-stop slots");
    CHECK(!st3.full_pass_skip, "normal-gate full stop is not conf-stop full skip");
}

void test_skip_mtp_with_ema_lever1() {
    using namespace hf::nemochonk::w136b;
    const int slot_max_k[4] = {2, 2, 2, 2};
    const int splice[4] = {3, 2, 4, 2};

    // Enabled, specdepth on, nodraft EMA on, all drafting slots have splice >=2 => eligible.
    SkipMtpWithEmaInput in{};
    in.flag_skip_mtp_with_ema = true;
    in.specdepth_on = true;
    in.nodraft_ema_on = true;
    in.B = 4;
    in.budget = 8;
    in.slot_max_k = slot_max_k;
    in.splice_draft_k = splice;
    auto d = decide_skip_mtp_with_ema(in);
    CHECK(d.eligible && d.all_drafting_have_splice, "Lever1 eligible: specdepth+nodraft_ema+all spliced");

    // SpecDepth on but nodraft_ema off => fail-closed (must not skip).
    in.nodraft_ema_on = false;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 fail-closed when specdepth on but nodraft_ema off");

    // SpecDepth off is not Lever1's case (existing path handles it) => not eligible by this lever.
    in.specdepth_on = false;
    in.nodraft_ema_on = false;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 does not claim specdepth-off case (existing path owns it)");

    // Flag off => no skip.
    in.flag_skip_mtp_with_ema = false;
    in.specdepth_on = true;
    in.nodraft_ema_on = true;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 disabled when flag off");

    // One slot missing splice => no skip.
    in.flag_skip_mtp_with_ema = true;
    const int splice_missing[4] = {2, 0, 2, 2};
    in.splice_draft_k = splice_missing;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 fail-closed when any drafting slot lacks splice hit");

    // Non-drafting slot present => conservative no skip.
    const int maxk_mixed[4] = {2, 0, 2, 2};
    in.slot_max_k = maxk_mixed;
    in.splice_draft_k = splice;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 conservative when any slot is non-drafting");

    // Budget too small => no skip.
    in.slot_max_k = slot_max_k;
    in.budget = 4;
    d = decide_skip_mtp_with_ema(in);
    CHECK(!d.eligible, "Lever1 fail-closed on insufficient budget");
}

void test_step_time_sim() {
    using namespace hf::nemochonk::w136b;
    // [SIM] model: not real hardware numbers.
    const float pass0 = 2.0f;
    const float pass1 = 2.0f;
    const float verify = 3.0f;
    const float p0s[] = {0.10f, 0.20f, 0.34f, 0.35f, 0.50f, 0.80f, 0.95f};
    int stopped = 0;
    for (float p0 : p0s) {
        StepTimeSimInput in{};
        in.pass0_ms = pass0; in.pass1_ms = pass1; in.verify_ms = verify;
        in.p0 = p0; in.tau = 0.35f; in.B = 4; in.drafting_slots = 4;
        auto r = simulate_step_time(in);
        CHECK(r.baseline_ms == 7.0f, "SIM baseline = pass0+pass1+verify");
        if (p0 < 0.35f) {
            CHECK(r.pass2_skipped && std::fabs(r.confstop_ms - 5.0f) < 1e-5f, "SIM low-p0 skips pass-2 (saves 2ms)");
            ++stopped;
        } else {
            CHECK(!r.pass2_skipped && std::fabs(r.confstop_ms - 7.0f) < 1e-5f, "SIM high-p0 keeps pass-2");
        }
    }
    CHECK(stopped == 3, "SIM: 3/7 representative p0 values skip pass-2 at tau=0.35");

    // Aggregate [SIM]: 50% low-conf steps => 1ms/step average save on a 7ms baseline.
    double sum = 0.0;
    const float mix[] = {0.1f, 0.2f, 0.3f, 0.4f, 0.8f, 0.9f, 0.2f, 0.7f};
    for (float p0 : mix) {
        StepTimeSimInput in{}; in.pass0_ms=2; in.pass1_ms=2; in.verify_ms=3; in.p0=p0; in.tau=0.35f;
        sum += simulate_step_time(in).confstop_ms;
    }
    const double avg = sum / 8.0;
    CHECK(avg < 7.0 && avg > 5.0, "SIM mixed distribution yields net saving (avg between 5 and 7 ms)");
    std::fprintf(stdout, "[SIM] mixed avg step = %.3f ms (baseline 7.000 ms, saved %.3f ms/step)\n", avg, 7.0 - avg);
}

void test_settings_registry() {
    const auto& defs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& d : defs) {
        if (!seen.insert(d.name).second) ++dupes;
    }
    CHECK(dupes == 0, "settings_registry has 0 duplicate entries");

    auto find_def = [&](const char* name) -> const hf::settings::Spec* {
        for (const auto& d : defs) if (std::strcmp(d.name, name) == 0) return &d;
        return nullptr;
    };

    const auto* tau = find_def("NEFON_B4_MTP_CONF_STOP_TAU");
    CHECK(tau != nullptr, "NEFON_B4_MTP_CONF_STOP_TAU registered");
    if (tau) {
        CHECK(tau->type == hf::settings::Type::Float, "CONF_STOP_TAU is Float");
        CHECK(std::strcmp(tau->default_value, "0.0") == 0, "CONF_STOP_TAU default 0.0");
        CHECK(tau->min_value == 0.0 && tau->max_value == 0.99, "CONF_STOP_TAU range [0.0,0.99]");
    }

    const auto* sk = find_def("NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA");
    CHECK(sk != nullptr, "NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA registered");
    if (sk) {
        CHECK(sk->type == hf::settings::Type::Bool, "SKIP_MTP_WITH_EMA is Bool");
        CHECK(std::strcmp(sk->default_value, "0") == 0, "SKIP_MTP_WITH_EMA default 0");
    }
}

void test_clamp() {
    using hf::nemochonk::w136b::clamp_conf_stop_tau;
    CHECK(clamp_conf_stop_tau(0.0f) == 0.0f, "clamp 0.0");
    CHECK(clamp_conf_stop_tau(0.35f) == 0.35f, "clamp 0.35");
    CHECK(clamp_conf_stop_tau(0.99f) == 0.99f, "clamp 0.99");
    CHECK(clamp_conf_stop_tau(-1.0f) == 0.0f, "clamp negative -> 0");
    CHECK(clamp_conf_stop_tau(2.0f) == 0.99f, "clamp >max -> 0.99");
    CHECK(clamp_conf_stop_tau(std::nanf("")) == 0.0f, "clamp NaN -> 0 (OFF, fail-closed)");
    CHECK(clamp_conf_stop_tau(std::numeric_limits<float>::infinity()) == 0.0f, "clamp Inf -> 0");
}

} // namespace

int main() {
    test_conf_stop_default_off();
    test_conf_stop_tau_035();
    test_conf_stop_nan_inf_fail_closed();
    test_full_batch_stop_detection();
    test_skip_mtp_with_ema_lever1();
    test_step_time_sim();
    test_clamp();
    test_settings_registry();
    std::fprintf(stdout, "\n=== W136-B MTP Turbo CPU test: %s (%d failures) ===\n",
                 g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
