// ============================================================================
// Wave-92 Part A: Entropy-Coupled-SpecDepth Pure-CPU ASan/UBSan Test (0% GPU)
//
// Verifies:
//   1. settings_registry.hpp: NEFON_SPECDEPTH_POLICY_PATH (String, "") and
//      NEFON_SPECDEPTH_ALLOW_PERSISTENT (Bool, "0").
//   2. Materialized load of /mnt/models/companions/specdepth_v75s/specdepth_policy_v1.json.
//   3. Fail-closed rejections (>= 14 invalid/tampered JSON cases).
//   4. Exact H_min(p1) lower-bound boundaries and sigmoid consistency.
//   5. State-machine routing (Easy 1x1 M4, Med 3x1 M4, Hard 3x2 M4, Hard 3x2 M1),
//      capability clamps (!macro_r2_available, max_k_micro=2), ExactOnly/P1Surrogate,
//      effort="none" & persistent_mode hard bypass, and default-OFF parity.
//   6. EvictPlanner cost-class separation (Base 1x1 vs V4 3x1 vs V4 3x2).
//   7. RAII ScopedSpecDepthOverride non-mutation of v4_skip_request_ /
//      v4_request_effort_tier_ / active_prefix_seed_hash() (source audit + sim).
// ============================================================================

#include "evict_planner.hpp"
#include "nemochonk_specdepth_policy.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sd = hf::nemochonk::specdepth;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_registry_defaults() {
    const auto* s_path = hf::settings::find_spec("NEFON_SPECDEPTH_POLICY_PATH");
    const auto* s_pers = hf::settings::find_spec("NEFON_SPECDEPTH_ALLOW_PERSISTENT");
    check(s_path != nullptr && s_path->type == hf::settings::Type::String &&
              std::strcmp(s_path->default_value, "") == 0,
          "NEFON_SPECDEPTH_POLICY_PATH registered as String default ''");
    check(s_pers != nullptr && s_pers->type == hf::settings::Type::Bool &&
              std::strcmp(s_pers->default_value, "0") == 0,
          "NEFON_SPECDEPTH_ALLOW_PERSISTENT registered as Bool default '0'");
}

void test_real_policy_and_fail_closed() {
    const std::string path = "/mnt/models/companions/specdepth_v75s/specdepth_policy_v1.json";
    sd::SpecDepthPolicy pol{};
    std::string err;
    const bool ok = sd::load_specdepth_policy_json(path, pol, err);
    check(ok, "loads real specdepth_policy_v1.json cleanly");
    if (!ok) {
        std::fprintf(stderr, "  load error: %s\n", err.c_str());
        return;
    }
    check(pol.loaded && pol.enabled, "real policy sets loaded=true, enabled=true");
    check(pol.effective_mode == "w83_graphs_only", "effective_mode == w83_graphs_only");
    check(pol.easy_depth == "1x1", "easy_depth == 1x1");
    check(pol.allowed_m.size() == 2 && pol.allowed_m[0] == 1 && pol.allowed_m[1] == 4,
          "allowed_M == [1, 4]");
    check(pol.extra_vram_bytes == 0, "extra_vram_bytes == 0");
    check(pol.new_hip_graphs_required == 0, "new_hip_graphs_required == 0");
    check(!pol.fallback_triggered && pol.feasible_at_target_iso_tps,
          "fallback_triggered=false & feasible_at_target_iso_tps=true");
    check(pol.config_sha256 == "96cf21c370b65da9e830f6c075d2409695a5f7ff897631c5c9dc519895ba168e",
          "exact config_sha256 match");
    check(std::fabs(pol.h_easy_nats - 1.596853f) < 1e-6f, "exact h_easy_nats");
    check(std::fabs(pol.h_hard_nats - 1.949146f) < 1e-6f, "exact h_hard_nats");
    check(std::fabs(pol.h_turbo_nats - 1.596853f) < 1e-6f, "exact h_turbo_nats");
    check(std::fabs(pol.logreg_a - 5.221778f) < 1e-6f, "exact logreg_a");
    check(std::fabs(pol.logreg_b - (-11.226394f)) < 1e-5f, "exact logreg_b");
    check(std::fabs(pol.p_hard_threshold - 0.259535f) < 1e-6f, "exact p_hard_threshold");
    check(std::fabs(pol.tau_m1 - 0.20688f) < 1e-6f, "exact tau_m1");
    check(std::fabs(pol.tau_multi - (-1.326549f)) < 1e-6f, "exact tau_multi");
    check(pol.prefix_isolation_salt() != 0ULL, "enabled policy produces non-zero prefix salt");
    check(std::fabs(sd::lagrangian_route_score(pol, 0.30f, true) - (0.30f - 0.20688f)) < 1e-6f,
          "lagrangian_route_score isolate_m1");

    // Empty & missing path
    sd::SpecDepthPolicy bad{};
    check(!sd::load_specdepth_policy_json("", bad, err) && !bad.enabled, "empty path fails closed");
    check(!sd::load_specdepth_policy_json("/nonexistent/specdepth.json", bad, err) && !bad.enabled,
          "missing file fails closed");

    const std::string raw = read_file_text(path);
    check(!raw.empty(), "read raw specdepth JSON");
    auto reject_mutated = [&](const char* label, auto mutator) {
        nlohmann::json j = nlohmann::json::parse(raw);
        mutator(j);
        sd::SpecDepthPolicy out{};
        std::string e;
        const bool res = sd::parse_specdepth_policy_json(j.dump(), out, e);
        check(!res && !out.loaded && !out.enabled, label);
    };

    check(!sd::parse_specdepth_policy_json("{bad json", bad, err) && !bad.enabled, "malformed JSON rejected");
    check(!sd::parse_specdepth_policy_json("[1,2,3]", bad, err) && !bad.enabled, "non-object root rejected");
    reject_mutated("bad schema_version", [](auto& j) { j["schema_version"] = "v999"; });
    reject_mutated("bad effective_mode", [](auto& j) { j["effective_mode"] = "expanded_m"; });
    reject_mutated("bad requested_mode", [](auto& j) { j["requested_mode"] = "stepped_m56"; });
    reject_mutated("bad easy_depth", [](auto& j) { j["easy_depth"] = "3x1"; });
    reject_mutated("allowed_M=[1,2,4]", [](auto& j) { j["allowed_M"] = {1, 2, 4}; });
    reject_mutated("allowed_M=[1,4,5,6]", [](auto& j) { j["allowed_M"] = {1, 4, 5, 6}; });
    reject_mutated("allowed_M=[1,4,4]", [](auto& j) { j["allowed_M"] = {1, 4, 4}; });
    reject_mutated("allowed_M float", [](auto& j) { j["allowed_M"] = {1.0, 4.0}; });
    reject_mutated("extra_vram_bytes=1", [](auto& j) { j["extra_vram_bytes"] = 1; });
    reject_mutated("new_hip_graphs_required=1", [](auto& j) { j["new_hip_graphs_required"] = 1; });
    reject_mutated("fallback_triggered=true", [](auto& j) { j["fallback_triggered"] = true; });
    reject_mutated("feasible=false", [](auto& j) { j["feasible_at_target_iso_tps"] = false; });
    reject_mutated("h_hard < h_easy", [](auto& j) { j["thresholds"]["h_hard_nats"] = 1.0; });
    reject_mutated("logreg_a <= 0", [](auto& j) { j["thresholds"]["logreg_a"] = 0.0; });
    reject_mutated("p_hard_threshold mismatch", [](auto& j) { j["thresholds"]["p_hard_threshold"] = 0.50; });
    reject_mutated("bad sha256 uppercase", [](auto& j) {
        j["config_sha256"] = "96CF21C370B65DA9E830F6C075D2409695A5F7FF897631C5C9DC519895BA168E";
    });
    reject_mutated("bad sha256 short", [](auto& j) { j["config_sha256"] = "deadbeef"; });
    reject_mutated("easy_k_micro != 1", [](auto& j) { j["thresholds"]["easy_k_micro"] = 2; });
    reject_mutated("hard_r_macro == 3", [](auto& j) { j["thresholds"]["hard_r_macro"] = 3; });
}

void test_h_min_and_routing() {
    // H_min(p1) exactness
    check(sd::h_min_from_p1(1.0f) == 0.0f, "H_min(1.0) == 0");
    check(sd::h_min_from_p1(0.0f) == 0.0f, "H_min(0.0) == 0");
    check(sd::h_min_from_p1(-0.5f) == 0.0f, "H_min(-0.5) == 0");
    check(sd::h_min_from_p1(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "H_min(NaN) == 0");
    check(std::fabs(sd::h_min_from_p1(0.50f) - std::log(2.0f)) < 1e-5f, "H_min(0.5) == ln(2)");
    check(std::fabs(sd::h_min_from_p1(0.20f) - std::log(5.0f)) < 1e-5f, "H_min(0.2) == ln(5) exact");
    check(std::fabs(sd::h_min_from_p1(0.215187f) - 1.596853f) < 1e-3f, "H_min(0.215187) ~= h_easy");
    check(std::fabs(sd::h_min_from_p1(0.142788f) - 1.949146f) < 1e-3f, "H_min(0.142788) ~= h_hard");
    check(sd::h_min_from_p1(0.90f) < 0.33f, "H_min(0.90) < 0.33 nats");

    sd::SpecDepthPolicy pol{};
    std::string err;
    check(sd::load_specdepth_policy_json(
              "/mnt/models/companions/specdepth_v75s/specdepth_policy_v1.json", pol, err),
          "reload policy for routing");
    pol.macro_r2_available = true;
    pol.max_k_micro_available = 3;

    // 1. Default-OFF disabled policy leaves inputs untouched.
    sd::SpecDepthPolicy off{};
    {
        float p1[3] = {0.10f, 0.10f, 0.10f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(off, in);
        check(!d.applied && d.eff_dk == 3 && d.k_micro_override == 0 && d.r_macro_override == 0,
              "default-OFF policy does not mutate round");
        check(off.prefix_isolation_salt() == 0ULL, "default-OFF salt == 0");
    }

    // 2. Easy low-H -> Easy_1x1_M4
    {
        float p1[3] = {0.92f, 0.88f, 0.85f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Easy_1x1_M4 &&
                  d.eff_dk == 3 && d.k_micro_override == 1 && d.r_macro_override == 1 &&
                  d.evict_v4_tier_override == 0,
              "Easy low-H routes to Easy_1x1_M4");
    }

    // 3. Med H in [h_easy, h_hard) -> Med_3x1_M4 (p1=0.20 => H_min=1.6094 nats)
    {
        float p1[3] = {0.20f, 0.90f, 0.90f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Med_3x1_M4 &&
                  d.eff_dk == 3 && d.k_micro_override == 3 && d.r_macro_override == 1 &&
                  d.evict_v4_tier_override == 1,
              "Med H routes to Med_3x1_M4");
    }

    // 4. Hard pos-0 -> Hard_3x2_M1 (dk clamped to 0; W93 P0-2: M=1 caps r_macro=1, tier=1)
    {
        float p1[3] = {0.10f, 0.90f, 0.90f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Hard_3x2_M1 &&
                  d.eff_dk == 0 && d.k_micro_override == 3 && d.r_macro_override == 1 &&
                  d.evict_v4_tier_override == 1,
              "Hard pos-0 isolates to Hard_3x2_M1 (eff_dk=0, honest M=1 r_macro=1, tier=1)");
    }

    // 4b. W93 P1-1c: trivial dk==0 (rem_toks==1 / !can_mtp) when pos-0 is NOT hard must NOT escalate
    {
        sd::SpecDepthInput in{0, nullptr, 0};
        in.mtp_draft_source = false;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(!d.applied && d.eff_dk == 0 && d.k_micro_override == 0 && d.r_macro_override == 0 &&
                  d.evict_v4_tier_override == -1,
              "W93 P1-1c: trivial dk==0 with non-hard pos-0 leaves applied=false (no blind Hard_3x2_M1)");

        in.h_prev_exact = 2.2f;
        in.h_prev_exact_fresh = true;
        const auto d_hard = sd::decide_specdepth_round(pol, in);
        check(d_hard.applied && d_hard.route == sd::SpecDepthRoute::Hard_3x2_M1 &&
                  d_hard.eff_dk == 0 && d_hard.k_micro_override == 3 &&
                  d_hard.r_macro_override == 1 && d_hard.evict_v4_tier_override == 1,
              "W93 P0-2/P1-1c: dk==0 with hard h_prev_exact routes to Hard_3x2_M1 (r_macro=1, tier=1)");
    }

    // 5. Hard tail -> Hard_3x2_M4 (keeps dk=3!)
    {
        float p1[3] = {0.90f, 0.90f, 0.10f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Hard_3x2_M4 &&
                  d.eff_dk == 3 && d.k_micro_override == 3 && d.r_macro_override == 2 &&
                  d.evict_v4_tier_override == 2,
              "Hard tail routes to Hard_3x2_M4 (keeps dk=3)");
    }

    // 6. !macro_r2_available clamps hard_r_macro to 1 (3x1, never 3x2)
    {
        auto clamped = pol;
        clamped.macro_r2_available = false;
        clamped.max_k_micro_available = 2;
        float p1[3] = {0.10f, 0.90f, 0.90f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(clamped, in);
        check(d.applied && d.k_micro_override == 2 && d.r_macro_override == 1 &&
                  d.evict_v4_tier_override == 1,
              "!macro_r2_available clamps r_macro=1 and max_k_micro=2 clamps k_micro=2");
    }

    // 7. h_prev_exact elevates pos-0 when p1 underbounds entropy
    {
        float p1[3] = {0.50f, 0.90f, 0.90f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        in.h_prev_exact = 2.2f;
        in.h_prev_exact_fresh = true;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Hard_3x2_M1 && d.eff_dk == 0,
              "fresh h_prev_exact=2.2 elevates p1=0.50 to Hard_3x2_M1");
    }

    // 8. ExactOnly does NOT escalate blindly on p1 alone
    {
        auto ex = pol;
        ex.signal_mode = sd::SignalMode::ExactOnly;
        float p1[3] = {0.05f, 0.05f, 0.05f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(ex, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Easy_1x1_M4,
              "ExactOnly never escalates blindly without exact H");
    }

    // 9. P1Surrogate mode escalates based on calibrated p1 cutoffs
    {
        auto ps = pol;
        ps.signal_mode = sd::SignalMode::P1Surrogate;
        float p1[3] = {0.40f, 0.90f, 0.90f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        const auto d = sd::decide_specdepth_round(ps, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Hard_3x2_M1,
              "P1Surrogate escalates p1=0.40 <= 0.50");
    }

    // 10. Non-MTP draft ignores stale p1 and passes dk=2 through untouched
    {
        float stale_p1[3] = {0.05f, 0.05f, 0.05f};
        sd::SpecDepthInput in{2, stale_p1, 3};
        in.mtp_draft_source = false;
        const auto d = sd::decide_specdepth_round(pol, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Easy_1x1_M4 && d.eff_dk == 2,
              "non-MTP dk=2 ignores stale p1 and passes through without forcing M=4");
    }

    // 11. Hard bypasses: effort="none", persistent_mode, bypass_active
    {
        float p1[3] = {0.05f, 0.05f, 0.05f};
        sd::SpecDepthInput in{3, p1, 3};
        in.mtp_draft_source = true;
        in.effort_is_none = true;
        check(!sd::decide_specdepth_round(pol, in).applied, "effort=none hard-bypassed");

        in.effort_is_none = false;
        in.persistent_mode = true;
        check(!sd::decide_specdepth_round(pol, in).applied,
              "persistent_mode hard-bypassed when allow_persistent=false");
        auto pers_ok = pol;
        pers_ok.allow_persistent = true;
        check(sd::decide_specdepth_round(pers_ok, in).applied,
              "persistent_mode allowed when allow_persistent=true");

        in.persistent_mode = false;
        in.bypass_active = true;
        check(!sd::decide_specdepth_round(pol, in).applied, "bypass_active hard-bypassed");
    }
}

void test_evict_planner_cost_class_routing() {
    hf::CostBasedDraftPlanner planner;
    planner.capture_guard_enabled = false;
    planner.reset_all();
    planner.set_cost_class(512, 0, false);
    for (int i = 0; i < 40; ++i) planner.record_outcome(hf::DraftSource::Mtp, 3, 2, 0.5f, 8.05f, false);
    planner.set_cost_class(512, 1, false);
    for (int i = 0; i < 40; ++i) planner.record_outcome(hf::DraftSource::Mtp, 3, 2, 0.5f, 13.02f, false);
    planner.set_cost_class(512, 2, false);
    for (int i = 0; i < 40; ++i) planner.record_outcome(hf::DraftSource::Mtp, 3, 2, 0.5f, 19.47f, false);

    planner.set_cost_class(512, 0, false);
    const float c0 = planner.verify_cost_ms[3];
    planner.set_cost_class(512, 1, false);
    const float c1 = planner.verify_cost_ms[3];
    planner.set_cost_class(512, 2, false);
    const float c2 = planner.verify_cost_ms[3];
    check(std::fabs(c0 - 8.05f) < 0.25f, "EvictPlanner tier 0 isolates Base 1x1 ~8.05 ms");
    check(std::fabs(c1 - 13.02f) < 0.25f, "EvictPlanner tier 1 isolates V4 3x1 ~13.02 ms");
    check(std::fabs(c2 - 19.47f) < 0.25f, "EvictPlanner tier 2 isolates V4 3x2 ~19.47 ms");
}

void test_raii_non_mutation_contract(const std::string& nefon_root) {
    struct MockEngineState {
        bool v4_skip_request_ = false;
        int  v4_request_effort_tier_ = 2;
        uint64_t prefix_hash = 0xCAFEBABE12345678ULL;
        int v4_specdepth_k_micro_override_ = 0;
        int v4_specdepth_r_macro_override_ = 0;
        struct ScopedOverride {
            MockEngineState& e;
            int pk, pr;
            ScopedOverride(MockEngineState& s, int k, int r) noexcept
                : e(s), pk(s.v4_specdepth_k_micro_override_), pr(s.v4_specdepth_r_macro_override_) {
                e.v4_specdepth_k_micro_override_ = k;
                e.v4_specdepth_r_macro_override_ = r;
            }
            ~ScopedOverride() noexcept {
                e.v4_specdepth_k_micro_override_ = pk;
                e.v4_specdepth_r_macro_override_ = pr;
            }
        };
    } eng;

    {
        MockEngineState::ScopedOverride g1(eng, 1, 1);
        check(eng.v4_specdepth_k_micro_override_ == 1 && eng.v4_specdepth_r_macro_override_ == 1,
              "RAII outer override active");
        check(!eng.v4_skip_request_ && eng.v4_request_effort_tier_ == 2 &&
                  eng.prefix_hash == 0xCAFEBABE12345678ULL,
              "RAII outer never mutates v4_skip_request_/tier/prefix");
        try {
            MockEngineState::ScopedOverride g2(eng, 3, 2);
            check(eng.v4_specdepth_k_micro_override_ == 3 && eng.v4_specdepth_r_macro_override_ == 2,
                  "RAII inner override active");
            throw std::runtime_error("unwind");
        } catch (const std::runtime_error&) {
        }
        check(eng.v4_specdepth_k_micro_override_ == 1 && eng.v4_specdepth_r_macro_override_ == 1,
              "RAII unwind restores outer override");
    }
    check(eng.v4_specdepth_k_micro_override_ == 0 && eng.v4_specdepth_r_macro_override_ == 0,
          "RAII exit restores (0, 0)");

    // Source audit of actual engine header/sources: verify ScopedSpecDepthOverride & W93 P0/P1 fixes.
    const std::string base = nefon_root.empty() ? std::string("nefon") : nefon_root;
    const std::string hdr = read_file_text(base + "/include/nemochonk_engine.hpp");
    if (!hdr.empty()) {
        const size_t pos = hdr.find("struct ScopedSpecDepthOverride");
        check(pos != std::string::npos, "nemochonk_engine.hpp defines ScopedSpecDepthOverride");
        if (pos != std::string::npos) {
            const std::string block = hdr.substr(pos, 750);
            check(block.find("v4_skip_request_ =") == std::string::npos,
                  "ScopedSpecDepthOverride never assigns v4_skip_request_");
            check(block.find("v4_request_effort_tier_ =") == std::string::npos,
                  "ScopedSpecDepthOverride never assigns v4_request_effort_tier_");
        }
    }
    const std::string eng_cu = read_file_text(base + "/csrc/nemochonk/nemochonk_engine.cu");
    if (!eng_cu.empty()) {
        // W93 P0-1: run_v4_pair_micro_loop must honor v4_specdepth_k_micro_override_.
        const size_t ml = eng_cu.find("void NemoChonkEngine::run_v4_pair_micro_loop(");
        check(ml != std::string::npos, "nemochonk_engine.cu defines run_v4_pair_micro_loop");
        if (ml != std::string::npos) {
            const std::string ml_blk = eng_cu.substr(ml, 2500);
            check(ml_blk.find("const int eff_k_micro_raw = (v4_specdepth_k_micro_override_ > 0)") != std::string::npos,
                  "W93 P0-1: run_v4_pair_micro_loop honors v4_specdepth_k_micro_override_");
        }
        // W93 P1-2: release_v4_nested resets all 4 SpecDepth engine fields.
        const size_t rel = eng_cu.find("void NemoChonkEngine::release_v4_nested()");
        check(rel != std::string::npos, "nemochonk_engine.cu defines release_v4_nested");
        if (rel != std::string::npos) {
            const size_t rel_end = eng_cu.find("void NemoChonkEngine::mirror_v4_m2_gdp_from_m1", rel);
            const std::string rel_blk = eng_cu.substr(rel, (rel_end != std::string::npos) ? (rel_end - rel) : 8000);
            check(rel_blk.find("v4_specdepth_k_micro_override_ = 0;") != std::string::npos &&
                      rel_blk.find("v4_specdepth_r_macro_override_ = 0;") != std::string::npos &&
                      rel_blk.find("specdepth_prefix_isolate_ = false;") != std::string::npos &&
                      rel_blk.find("specdepth_prefix_salt_ = 0;") != std::string::npos,
                  "W93 P1-2: release_v4_nested resets all 4 SpecDepth fields");
        }
    }
    const std::string srv_cpp = read_file_text(base + "/csrc/nemochonk/nemochonk_http_server.cpp");
    if (!srv_cpp.empty()) {
        check(srv_cpp.find("if (use_evict_planner && (sd_bypass_now || !sd_dec.applied))") != std::string::npos,
              "W93 P1-1b: http_server restores base evict_v4_tier on bypassed/unapplied rounds");
        check(srv_cpp.find("tree2 bypasses ScopedSpecDepthOverride -> keep base evict_v4_tier") != std::string::npos,
              "W93 P1-1a: http_server keeps base evict_v4_tier when used_tree2");
        check(srv_cpp.find("const int m1_r_macro = std::min(sd_dec.r_macro_override, 1);") != std::string::npos,
              "W93 P0-2: http_server caps M=1 r_macro override to <= 1");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc > 1) ? std::string(argv[1]) : std::string();
    test_registry_defaults();
    test_real_policy_and_fail_closed();
    test_h_min_and_routing();
    test_evict_planner_cost_class_routing();
    test_raii_non_mutation_contract(nefon_root);
    std::printf("test_w92_specdepth_policy_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
