// Wave-82 P1 #3: Exhaustive ASan/UBSan/LSan CPU test for NEFON_M56_FAST_PATH routing across all 5 M<=4 cliffs.
// Exercises the exact production header hf::m56 (include/m56_fast_path.hpp) and hf::settings::registry().
#include "m56_fast_path.hpp"
#include "settings_registry.hpp"
#include "graph_tail_fusion.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fail;                                                          \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                   \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

static void test_registry_and_env_parsing() {
    const auto* spec = hf::settings::find_spec("NEFON_M56_FAST_PATH");
    CHECK(spec != nullptr, "NEFON_M56_FAST_PATH missing from settings_registry.hpp");
    if (spec != nullptr) {
        CHECK(spec->type == hf::settings::Type::Bool, "NEFON_M56_FAST_PATH must be Bool");
        CHECK(std::strcmp(spec->default_value, "0") == 0, "NEFON_M56_FAST_PATH default must be '0'");
        CHECK(!spec->reserved, "NEFON_M56_FAST_PATH must not be reserved");
    }

    CHECK(!hf::m56::parse_bool_flag(nullptr), "null -> false");
    CHECK(!hf::m56::parse_bool_flag(""), "empty -> false");
    CHECK(!hf::m56::parse_bool_flag("0"), "'0' -> false");
    CHECK(!hf::m56::parse_bool_flag("false"), "'false' -> false");
    CHECK(!hf::m56::parse_bool_flag("off"), "'off' -> false");
    CHECK(!hf::m56::parse_bool_flag("OFF"), "'OFF' -> false");
    CHECK(!hf::m56::parse_bool_flag("no"), "'no' -> false");
    CHECK(hf::m56::parse_bool_flag("1"), "'1' -> true");
    CHECK(hf::m56::parse_bool_flag("true"), "'true' -> true");
    CHECK(hf::m56::parse_bool_flag("on"), "'on' -> true");
    CHECK(hf::m56::parse_bool_flag("yes"), "'yes' -> true");

    // Default unset must be false (bit-identical baseline).
    hf::env::unset("NEFON_M56_FAST_PATH");
    CHECK(hf::env::get("NEFON_M56_FAST_PATH") == nullptr, "unset NEFON_M56_FAST_PATH");
    CHECK(!hf::m56::m56_fast_path_enabled(), "m56_fast_path_enabled() defaults to false");
}

static void test_cliff1_moe_grouping_and_dispatch() {
    using hf::m56::resolve_moe_dispatch_mm;
    using hf::m56::resolve_verify_grp_max_m_policy;

    for (int M = 1; M <= 8; ++M) {
        for (int cap = 0; cap <= 1; ++cap) {
            for (int force = 0; force <= 1; ++force) {
                for (int fast = 0; fast <= 1; ++fast) {
                    const int got = resolve_verify_grp_max_m_policy(M, cap != 0, force != 0, fast != 0);
                    int want;
                    if (M <= 4) {
                        want = M;
                    } else if (cap && !force && M <= 7) {
                        want = 4;
                    } else {
                        want = (M < 8) ? M : 8;
                    }
                    CHECK(got == want, "grp_max_m(M=%d cap=%d force=%d fast=%d) got=%d want=%d",
                          M, cap, force, fast, got, want);
                }
            }
        }
        // Verify FORCE_M8 is a no-op when CAP_M4=0 (c48a721 semantics).
        CHECK(resolve_verify_grp_max_m_policy(M, false, false, false) ==
              resolve_verify_grp_max_m_policy(M, false, true, false),
              "FORCE_M8 no-op when CAP_M4=0 at M=%d", M);
    }

    // dispatch_mm routing for M=1..8
    const int want_off[9] = {0, 8, 2, 3, 4, 8, 8, 8, 8};
    const int want_on[9]  = {0, 8, 2, 3, 4, 5, 6, 8, 8};
    for (int grp = 2; grp <= 8; ++grp) {
        CHECK(resolve_moe_dispatch_mm(grp, false) == want_off[grp], "dispatch_mm off grp=%d", grp);
        CHECK(resolve_moe_dispatch_mm(grp, true)  == want_on[grp],  "dispatch_mm on grp=%d", grp);
    }
    // M=1..4 strictly unchanged regardless of flag
    for (int grp = 2; grp <= 4; ++grp) {
        CHECK(resolve_moe_dispatch_mm(grp, false) == resolve_moe_dispatch_mm(grp, true),
              "dispatch_mm M=2..4 invariant grp=%d", grp);
    }
}

static void test_cliff2_lm_head_and_dsa_indexer() {
    using hf::m56::DsaIdxScoreRoute;
    using hf::m56::LmHead654FastRoute;
    using hf::m56::resolve_dsa_idx_score_route;
    using hf::m56::resolve_lm_head_654_fast_route;

    for (int M = 1; M <= 8; ++M) {
        // LM head 6/5/4
        if (M <= 4) {
            CHECK(resolve_lm_head_654_fast_route(M, false, false) == LmHead654FastRoute::Fast1To4, "lm fast off M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, false, true)  == LmHead654FastRoute::Fast1To4, "lm fast on M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, true,  false) == LmHead654FastRoute::Dot2_1To4, "lm dot2 off M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, true,  true)  == LmHead654FastRoute::Dot2_1To4, "lm dot2 on M=%d", M);
        } else if (M == 5 || M == 6) {
            CHECK(resolve_lm_head_654_fast_route(M, false, false) == LmHead654FastRoute::Wide5To8, "lm wide off M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, true,  false) == LmHead654FastRoute::Wide5To8, "lm wide dot2 off M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, false, true)  == LmHead654FastRoute::Wide5To8, "lm wide nodot2 on M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, true,  true)  == LmHead654FastRoute::Dot2_5To6, "lm dot2 m56 on M=%d", M);
        } else {
            CHECK(resolve_lm_head_654_fast_route(M, true,  true)  == LmHead654FastRoute::Wide5To8, "lm wide M=%d", M);
            CHECK(resolve_lm_head_654_fast_route(M, false, false) == LmHead654FastRoute::Wide5To8, "lm wide off M=%d", M);
        }

        // DSA indexer
        if (M <= 4) {
            CHECK(resolve_dsa_idx_score_route(M, true,  false) == DsaIdxScoreRoute::Mt1To4, "dsa off M=%d", M);
            CHECK(resolve_dsa_idx_score_route(M, true,  true)  == DsaIdxScoreRoute::Mt1To4, "dsa on M=%d", M);
            CHECK(resolve_dsa_idx_score_route(M, false, true)  == DsaIdxScoreRoute::Mt1To4, "dsa notiled on M=%d", M);
        } else if (M == 5) {
            CHECK(resolve_dsa_idx_score_route(M, true,  false) == DsaIdxScoreRoute::Tiled8_5To8, "dsa off tiled M=5");
            CHECK(resolve_dsa_idx_score_route(M, false, false) == DsaIdxScoreRoute::Mt5To8, "dsa off mt M=5");
            CHECK(resolve_dsa_idx_score_route(M, true,  true)  == DsaIdxScoreRoute::Tiled5, "dsa on tiled5 M=5");
            CHECK(resolve_dsa_idx_score_route(M, false, true)  == DsaIdxScoreRoute::Tiled5, "dsa on notiled5 M=5");
        } else if (M == 6) {
            CHECK(resolve_dsa_idx_score_route(M, true,  false) == DsaIdxScoreRoute::Tiled8_5To8, "dsa off tiled M=6");
            CHECK(resolve_dsa_idx_score_route(M, false, false) == DsaIdxScoreRoute::Mt5To8, "dsa off mt M=6");
            CHECK(resolve_dsa_idx_score_route(M, true,  true)  == DsaIdxScoreRoute::Tiled6, "dsa on tiled6 M=6");
            CHECK(resolve_dsa_idx_score_route(M, false, true)  == DsaIdxScoreRoute::Tiled6, "dsa on notiled6 M=6");
        } else {
            CHECK(resolve_dsa_idx_score_route(M, true,  false) == DsaIdxScoreRoute::Tiled8_5To8, "dsa off M=%d", M);
            CHECK(resolve_dsa_idx_score_route(M, true,  true)  == DsaIdxScoreRoute::Tiled8_5To8, "dsa on M=%d", M);
            CHECK(resolve_dsa_idx_score_route(M, false, true)  == DsaIdxScoreRoute::Mt5To8, "dsa notiled on M=%d", M);
        }
    }
}

static void test_cliff3_and_cliff4_exl3() {
    using namespace hf::m56;

    // Cliff 3: 5B_FULLWAVE Rule 2
    CHECK(!exl3_5b_fullwave_rule2_eligible(0, true), "5b M=0 rejected");
    for (int M = 1; M <= 8; ++M) {
        CHECK(exl3_5b_fullwave_rule2_eligible(M, false) == (M <= 4), "5b off M=%d", M);
        CHECK(exl3_5b_fullwave_rule2_eligible(M, true)  == (M <= 6), "5b on M=%d", M);
    }

    // Cliff 4a: SPLITK_OPT1
    CHECK(!exl3_opt1_m_eligible(1, true), "opt1 M=1 excluded");
    for (int M = 2; M <= 8; ++M) {
        CHECK(exl3_opt1_m_eligible(M, false) == (M <= 4), "opt1 off M=%d", M);
        CHECK(exl3_opt1_m_eligible(M, true)  == (M <= 6), "opt1 on M=%d", M);
    }

    // Cliff 4b: MULTI_KG2>=2 & MULTI_BF4B
    CHECK(!exl3_multi_kg2_ge2_m_eligible(0, true), "kg2 M=0 rejected");
    CHECK(!exl3_multi_bf4b_m_eligible(1, true), "bf4b M=1 excluded");
    for (int M = 1; M <= 8; ++M) {
        CHECK(exl3_multi_kg2_ge2_m_eligible(M, false) == (M <= 4), "kg2 off M=%d", M);
        CHECK(exl3_multi_kg2_ge2_m_eligible(M, true)  == (M <= 6), "kg2 on M=%d", M);
        CHECK(exl3_multi_bf4b_m_eligible(M, false) == (M >= 2 && M <= 4), "bf4b off M=%d", M);
        CHECK(exl3_multi_bf4b_m_eligible(M, true)  == (M >= 2 && M <= 6), "bf4b on M=%d", M);
    }

    // SWIZ_M must stay even for aligned uint4 loads on rows 0..3 and 4..5.
    CHECK(exl3_multi_bf4b_swiz_m(2) == 2, "swiz M=2");
    CHECK(exl3_multi_bf4b_swiz_m(3) == 4, "swiz M=3");
    CHECK(exl3_multi_bf4b_swiz_m(4) == 4, "swiz M=4");
    CHECK(exl3_multi_bf4b_swiz_m(5) == 6, "swiz M=5");
    CHECK(exl3_multi_bf4b_swiz_m(6) == 6, "swiz M=6");
    for (int M = 2; M <= 6; ++M) {
        CHECK((exl3_multi_bf4b_swiz_m(M) & 1) == 0 && exl3_multi_bf4b_swiz_m(M) >= M,
              "swiz even >= M for M=%d", M);
    }

    // Verify Patch-J/L ProducerCaps parsing remains intact with 12-arg OPT1=true HIP_M_CAP=5/6 instantiations.
    const std::string kProj =
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
        "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
        "hf::WideResTail, hf::LoraTail)";
    for (int mcap : {4, 5, 6}) {
        const std::string m = std::to_string(mcap);
        for (int ht = 0; ht <= 1; ++ht) {
            for (int hl = 0; hl <= 1; ++hl) {
                const std::string dem =
                    "void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, true, true, false, false, " +
                    m + ", " + (ht ? "true" : "false") + ", " + (hl ? "true" : "false") + ", true>" + kProj;
                const auto sig = hf::any_order::parse_signature(dem);
                CHECK(!sig.opaque && sig.bank_arg == 15 && !sig.uses_globals,
                      "OPT1 sig bank_arg=15 mcap=%d ht=%d hl=%d", mcap, ht, hl);
                const auto caps = hf::any_order::tail_producer_caps(dem, sig);
                CHECK(caps.has_tail == (ht != 0) && caps.has_lora == (hl != 0),
                      "ProducerCaps mismatch mcap=%d ht=%d hl=%d", mcap, ht, hl);
                const auto role = hf::any_order::tail_role(dem, sig);
                CHECK(role == ((ht || hl) ? hf::any_order::TailRole::Producer : hf::any_order::TailRole::None),
                      "tail_role mismatch mcap=%d ht=%d hl=%d", mcap, ht, hl);
            }
        }
    }
}

static void test_cliff5_v4_gate_and_vram_guard() {
    using hf::m56::V4GateRoute;
    using hf::m56::resolve_v4_gate_route;
    using hf::m56::v4_k_max_m56_vram_safe;

    for (int M = 0; M <= 8; ++M) {
        CHECK(resolve_v4_gate_route(M, false, true, true) == V4GateRoute::LegacyGate, "v4 off M=%d", M);
        CHECK(resolve_v4_gate_route(M, true, false, true) == V4GateRoute::LegacyGate, "no scratch M=%d", M);
        if (M >= 1 && M <= 4) {
            CHECK(resolve_v4_gate_route(M, true, true, false) == V4GateRoute::MShared4, "mshared4 off M=%d", M);
            CHECK(resolve_v4_gate_route(M, true, true, true)  == V4GateRoute::MShared4, "mshared4 on M=%d", M);
        } else if (M == 5 || M == 6) {
            CHECK(resolve_v4_gate_route(M, true, true, false) == V4GateRoute::LegacyGate, "m56 off M=%d", M);
            CHECK(resolve_v4_gate_route(M, true, true, true)  == V4GateRoute::MShared56, "m56 on M=%d", M);
        } else {
            CHECK(resolve_v4_gate_route(M, true, true, false) == V4GateRoute::LegacyGate, "other off M=%d", M);
            CHECK(resolve_v4_gate_route(M, true, true, true)  == V4GateRoute::LegacyGate, "other on M=%d", M);
        }
    }

    // VRAM safety guard for verify_k_max > 3 on V4
    CHECK(v4_k_max_m56_vram_safe(3, false, false, true), "k=3 always safe");
    CHECK(v4_k_max_m56_vram_safe(5, false, false, false), "non-V4 safe");
    CHECK(!v4_k_max_m56_vram_safe(5, false, false, true), "V4 k=5 without both flags unsafe");
    CHECK(!v4_k_max_m56_vram_safe(5, true, false, true), "V4 k=5 without ro_ghost unsafe");
    CHECK(!v4_k_max_m56_vram_safe(5, false, true, true), "V4 k=5 without deltalog unsafe");
    CHECK(v4_k_max_m56_vram_safe(5, true, true, true), "V4 k=5 with deltalog+ro_ghost safe");
    CHECK(v4_k_max_m56_vram_safe(6, true, true, true), "V4 k=6 with deltalog+ro_ghost safe");
}

int main() {
    test_registry_and_env_parsing();
    test_cliff1_moe_grouping_and_dispatch();
    test_cliff2_lm_head_and_dsa_indexer();
    test_cliff3_and_cliff4_exl3();
    test_cliff5_v4_gate_and_vram_guard();
    std::printf("test_w82_m56_cliffs_cpu: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
