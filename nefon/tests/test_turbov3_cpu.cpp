// Pure CPU unit test for Pillar #1 refinements:
//   - NEFON_TURBOCHIP_V3 default == "0" (opt-in)
//   - NEFON_NEMOCHONK_SPEC_ALWAYS_D0 registered (default "0", NEFON_* & MEGASLOT_*)
//   - turbo_v3_gate_step_decision() parity with spec_always_d0=false
//   - turbo_v3_gate_step_decision() with spec_always_d0=true:
//       * emits n_emit=1 when prob < spec_min
//       * stops chaining when prob < spec_chain1
//       * continues to d=1 when prob >= spec_chain1
//       * preserves spec_chain2 / d>=1 gating
//   - ZERO GPU usage.

#include "nemochonk_kernels.cuh"
#include "settings_registry.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

} // namespace

int main() {
    using hf::nemochonk::TurboV3DraftCtrl;
    using hf::nemochonk::turbo_v3_gate_step_decision;

    static_assert(sizeof(TurboV3DraftCtrl) == 128);
    check(sizeof(TurboV3DraftCtrl) == 128 && alignof(TurboV3DraftCtrl) == 64,
          "TurboV3DraftCtrl layout is 64B-aligned, 128B");

    // 1. Registry defaults for Pillar #1 flags
    {
        const auto* v3_spec = hf::settings::find_spec("NEFON_TURBOCHIP_V3");
        check(v3_spec != nullptr && std::strcmp(v3_spec->default_value, "0") == 0,
              "NEFON_TURBOCHIP_V3 registry default is \"0\" (opt-in)");

        const auto* d0_spec = hf::settings::find_spec("NEFON_NEMOCHONK_SPEC_ALWAYS_D0");
        check(d0_spec != nullptr && d0_spec->type == hf::settings::Type::Bool &&
                  std::strcmp(d0_spec->default_value, "0") == 0,
              "NEFON_NEMOCHONK_SPEC_ALWAYS_D0 registered as bool default \"0\"");

        const auto rep_n = hf::settings::validate({
            "NEFON_TURBOCHIP_V3=0",
            "NEFON_NEMOCHONK_SPEC_ALWAYS_D0=1",
            "NEFON_MTP_PROFILE=1",
        });
        check(rep_n.ok() && rep_n.warnings.empty() && rep_n.unknown.empty() &&
                  rep_n.is_active("NEFON_NEMOCHONK_SPEC_ALWAYS_D0"),
              "NEFON_* Pillar #1 flags validate cleanly");

        const auto rep_m = hf::settings::validate({
            "MEGASLOT_TURBOCHIP_V3=1",
            "MEGASLOT_NEMOCHONK_SPEC_ALWAYS_D0=1",
        });
        check(rep_m.ok() && rep_m.warnings.empty() && rep_m.unknown.empty() &&
                  rep_m.is_active("NEFON_TURBOCHIP_V3") &&
                  rep_m.is_active("NEFON_NEMOCHONK_SPEC_ALWAYS_D0"),
              "MEGASLOT_* Pillar #1 aliases map cleanly");
    }

    // 2. spec_always_d0=false keeps exact legacy d=0 abort behavior
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc = turbo_v3_gate_step_decision(
            0, 3, 0.10f, cum, n_emit,
            /*bellman_mode=*/false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/false);
        check(rc == -1 && n_emit == 0,
              "spec_always_d0=false aborts d=0 when prob=0.10 < spec_min=0.25");
    }

    // 3. spec_always_d0=true emits 1 when prob < spec_min and stops when prob < spec_chain1
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc = turbo_v3_gate_step_decision(
            0, 3, 0.10f, cum, n_emit,
            /*bellman_mode=*/false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc == 0 && n_emit == 1,
              "spec_always_d0=true emits n_emit=1 when prob=0.10 < spec_min=0.25 and stops (< spec_chain1=0.55)");
    }

    // 4. spec_always_d0=true with spec_min=0.70, spec_chain1=0.55, prob=0.60:
    //    prob < spec_min yet prob >= spec_chain1 -> emits 1 AND continues to d=1!
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc0 = turbo_v3_gate_step_decision(
            0, 3, 0.60f, cum, n_emit,
            /*bellman_mode=*/false, 0.70f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc0 == 1 && n_emit == 1,
              "spec_always_d0=true emits 1 and continues to d=1 when prob=0.60 >= spec_chain1=0.55");

        // d=1 still honors spec_chain2=0.45 (prob=0.40 < 0.45 stops with n_emit=1)
        const int rc1_stop = turbo_v3_gate_step_decision(
            1, 3, 0.40f, cum, n_emit,
            /*bellman_mode=*/false, 0.70f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc1_stop == 0 && n_emit == 1,
              "spec_always_d0=true still enforces spec_chain2 at d=1");
    }

    // 5. spec_always_d0=true with k_steps=1 stops at d=0 with n_emit=1
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc = turbo_v3_gate_step_decision(
            0, 1, 0.01f, cum, n_emit,
            /*bellman_mode=*/false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc == 0 && n_emit == 1,
              "spec_always_d0=true with k_steps=1 emits 1 and stops");
    }

    // 6. spec_always_d0=true also works cleanly when prob >= spec_chain1 and d=1 >= spec_chain2
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc0 = turbo_v3_gate_step_decision(
            0, 3, 0.80f, cum, n_emit,
            /*bellman_mode=*/false, 0.90f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        const int rc1 = turbo_v3_gate_step_decision(
            1, 3, 0.60f, cum, n_emit,
            /*bellman_mode=*/false, 0.90f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc0 == 1 && rc1 == 1 && n_emit == 2,
              "spec_always_d0=true continues through d=0 and d=1 when probabilities exceed chain gates");
    }

    // 7. Bellman mode + spec_always_d0=true forces d=0 emit even below Gate A
    {
        float cum = 1.0f;
        int32_t n_emit = 0;
        const int rc = turbo_v3_gate_step_decision(
            0, 3, 0.10f, cum, n_emit,
            /*bellman_mode=*/true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f,
            /*spec_always_d0=*/true);
        check(rc == 0 && n_emit == 1,
              "Bellman + spec_always_d0=true emits d=0 below gate_a and stops below gate_b0");
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
