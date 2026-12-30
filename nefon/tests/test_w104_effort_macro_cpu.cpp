#include "nemochonk_perf_audit.hpp"
#include "settings_registry.hpp"
#include "v4_macro_r2_w91_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <string>

static int checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr); std::abort(); } } while (false)

int main() {
    using namespace hf::v4_macro_r2_w91;
    constexpr float base = 0.41f;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    struct Case { float high, max, persistent, expected[3]; };
    constexpr Case cases[] = {
        {-1, -1, -1, {base, base, base}},
        {0, 0, 0, {0, 0, 0}},
        {.155f, .27f, .495f, {.155f, .27f, .495f}},
        {0, -1, 1, {0, base, 1}},
        {nan, nan, nan, {base, base, base}},
        {inf, -inf, inf, {base, base, base}},
        {2, 2, 2, {1, 1, 1}},
        {-2, -2, -2, {base, base, base}},
        {-.1f, -.2f, -.3f, {base, base, base}},
    };
    for (int tier = 0; tier <= 5; ++tier)
        for (bool enabled : {false, true})
            for (bool set : {false, true})
                for (auto c : cases) {
                    auto p = resolve_effort_macro_policy(tier, set, base, enabled, c.high, c.max, c.persistent);
                    bool allowed = !set || tier > 3 || (tier == 3 && enabled);
                    CHECK(p.allow_macro == allowed);
                    CHECK(p.macro_tau == (!set ? base : allowed ? c.expected[tier - 3] : 0));
                }
    CHECK(!resolve_effort_macro_policy(6, true, base, true, 1, 1, 1).allow_macro);
    CHECK(clamp_effort_macro_tau(-2) == -1);
    CHECK(clamp_effort_macro_tau(nan) == -1);
    VerifyMacroR2GraphKey a{}, b{};
    CHECK(a == b);
    b.macro_tau_positive = true;
    CHECK(a != b && b != a);
    a.macro_tau_positive = true;
    CHECK(a == b);
    for (float tau : {0.f, .155f, .27f, .495f, 1.f}) {
        for (bool macro : {false, true})
            for (bool zlh : {false, true}) {
                bool bypass = should_bypass_leapstep_in_pass1(macro, tau, zlh);
                CHECK(!bypass == (!macro || (tau > 0 && !zlh)));
            }
        auto skip = resolve_p1_macro_skip({.w91_opt = true, .step_v4_macro_r2 = true,
                                           .macro_tau = tau, .v_mtp_spec = true});
        CHECK(skip.skip_p1_lmhead == (tau == 0));
        CHECK(skip.defer_p1_mtp == (tau > 0));
    }
    namespace audit = hf::nemochonk::perf_audit;
    for (bool parity : {false, true})
        for (bool positive : {false, true}) {
            audit::AuditInputs in{};
            in.any_v4_macro_tau_positive = positive;
            in.v4_halt_tap_parity = parity;
            auto report = audit::evaluate(in);
            CHECK((report.header_value.find("V4_HALT_MISSING_TAP_PARITY") != std::string::npos)
                  == (positive && !parity));
        }
    using namespace hf::settings;
    std::set<std::string> keys;
    for (auto& s : registry()) CHECK(keys.insert(s.name).second);
    auto high = find_spec("NEFON_V4_MACRO_ENABLE_HIGH");
    CHECK(high && high->type == Type::Bool && std::string(high->default_value) == "1");
    for (auto suffix : {"HIGH", "MAX", "PERSISTENT"}) {
        auto key = std::string("NEFON_V4_MACRO_TAU_") + suffix;
        auto s = find_spec(key);
        CHECK(s && s->type == Type::Float && std::string(s->default_value) == "-1.0");
        CHECK(s->has_range && s->min_value == -1 && s->max_value == 1);
        for (int i = -2; i <= 2; ++i) {
            auto r = validate({key + "=" + std::to_string(i)});
            auto e = r.find(key);
            CHECK(e && e->present && e->valid && e->in_range == (std::abs(i) <= 1));
        }
    }
    std::printf("PASS %d checks, %zu unique settings\n", checks, keys.size());
}
