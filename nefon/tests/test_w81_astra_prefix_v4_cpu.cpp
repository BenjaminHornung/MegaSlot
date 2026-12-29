// Wave-81 Astra 6.3 XHigh Audit — CPU-only regression tests (0% GPU, no model weights).
//
// Covers:
//   1. Canonical V4 prefix-cache state class (Max == Persistent, all other tiers isolated,
//      eff_k and skip_req isolated) + live exact-logit V4-tier reuse key.
//   2. Unified immutable RequestEffortPlan (requested vs effective, Direct none alignment,
//      Direct none rejecting unsupported adaptive override).
//   3. 12-case PreBlock2Gate x Stage-1.5 Halt x M={1,2,4} matrix + mixed rows proving
//      monotone intersection (active = pre_active & halt_continue; Halt NEVER reactivates 0 -> 1).
//   4. Auto-tau parity across Low (0.65), High (0.375), Max (0.0), Persistent (0.0), None (1.0),
//      Medium (0.635) between v4_nested::resolve_v4_effort_policy and resolve_v4_policy_auto_tau.
//   5. X-MegaSlot-Session client-bound scheduler fairness key (identical 300-token system prompt
//      splits cleanly across distinct session IDs; omitted header stays backwards compatible).
//   6. Primary non-batching reason telemetry (batch_coalesce_reject_reason).
//   7. settings_registry.hpp VLOOKAHEAD alias deduplication, deprecation warning, conflict error,
//      Direct-none/adaptive conflict warning, and resolved telemetry formatting.

#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_near(float got, float want, const char* what) {
    ++g_checks;
    if (!(std::fabs(got - want) <= 1e-6f)) {
        std::printf("FAIL: %s (got %.6f, want %.6f)\n", what, got, want);
        ++g_fails;
    }
}

bool contains_substr(const std::vector<std::string>& vec, const std::string& needle) {
    for (const auto& s : vec) {
        if (s.find(needle) != std::string::npos) return true;
    }
    return false;
}

void test_canonical_v4_prefix_class_and_live_exact() {
    namespace vn = hf::nemochonk::v4_nested;
    using hf::nemochonk::NemoChonkEngine;
    using hf::nemochonk::NemoChonkGenParams;
    using hf::nemochonk::live_exact_v4_key_matches;
    using hf::nemochonk::resolve_canonical_v4_key_from_params;

    check(vn::canonical_v4_prefix_tier(vn::V4EffortTier::Max) ==
              vn::canonical_v4_prefix_tier(vn::V4EffortTier::Persistent),
          "canonical_v4_prefix_tier(Max) == canonical_v4_prefix_tier(Persistent)");

    constexpr uint64_t kBase = 0x123456789ABCDEF0ULL;
    const uint64_t id_none = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::None, 1, true);
    const uint64_t id_low  = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::Low, 2, false);
    const uint64_t id_med  = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::Medium, 2, false);
    const uint64_t id_high = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::High, 3, false);
    const uint64_t id_max  = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::Max, 3, false);
    const uint64_t id_per  = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::Persistent, 3, false);

    check(id_max == id_per, "Max and Persistent share identical V4 prefix-cache class ID");
    check(id_max != 0ULL, "canonical V4 prefix-cache class ID is non-zero");

    const uint64_t distinct[] = {id_none, id_low, id_med, id_high, id_max};
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            check(distinct[i] != distinct[j], "distinct V4 tiers produce distinct prefix-cache class IDs");
        }
    }

    const uint64_t id_max_k2 = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::Max, 2, false);
    const uint64_t id_none_noskip = NemoChonkEngine::compute_v4_prefix_class_id_u64(kBase, vn::V4EffortTier::None, 1, false);
    check(id_max != id_max_k2, "effective k_micro isolates V4 prefix-cache class ID");
    check(id_none != id_none_noskip, "skip_req isolates V4 prefix-cache class ID");

    // Live exact-logit key parity across Max <-> Persistent, no collision across distinct tiers.
    auto make_params = [](const char* req_eff, const char* eff_eff, bool persistent) {
        NemoChonkGenParams p;
        p.reasoning_effort = req_eff;
        p.effective_reasoning_effort = eff_eff;
        p.persistent_mode = persistent;
        return p;
    };
    bool s_max = false, s_per = false, s_low = false, s_high = false, s_none = false, s_med = false;
    const auto t_max  = resolve_canonical_v4_key_from_params(make_params("max", "max", false), false, true, s_max);
    const auto t_per  = resolve_canonical_v4_key_from_params(make_params("max", "max", true), false, true, s_per);
    const auto t_low  = resolve_canonical_v4_key_from_params(make_params("low", "low", false), false, true, s_low);
    const auto t_med  = resolve_canonical_v4_key_from_params(make_params("medium", "medium", false), false, true, s_med);
    const auto t_high = resolve_canonical_v4_key_from_params(make_params("high", "high", false), false, true, s_high);
    const auto t_none = resolve_canonical_v4_key_from_params(make_params("none", "high", false), false, true, s_none);

    check(live_exact_v4_key_matches(t_max, s_max, t_per, s_per), "live_exact allows Max <-> Persistent reuse");
    check(!live_exact_v4_key_matches(t_max, s_max, t_high, s_high), "live_exact blocks Max <-> High");
    check(!live_exact_v4_key_matches(t_low, s_low, t_med, s_med), "live_exact blocks Low <-> Medium");
    check(!live_exact_v4_key_matches(t_high, s_high, t_none, s_none), "live_exact blocks High <-> Direct none");
    check(t_none == vn::V4EffortTier::None && s_none,
          "requested none overrides cached effective header in live_exact key and keeps Direct skip");

    bool s_cap_none = false;
    const auto t_cap_none = resolve_canonical_v4_key_from_params(
        make_params("max", "none", true), false, true, s_cap_none);
    check(t_cap_none == vn::V4EffortTier::None && s_cap_none,
          "Cap-kept effective_reasoning_effort==none stays None+skip even if persistent_mode flag set");
}

void test_effort_plan_and_auto_tau_parity() {
    namespace vn = hf::nemochonk::v4_nested;
    using hf::nemochonk::resolve_request_effort_plan;

    // Immutable resolved plan keeps requested=none aligned with effective=none & start_in_think=false.
    const auto p_dir = resolve_request_effort_plan("none", "high");
    check(p_dir.requested_effort == "none" && p_dir.effective_effort == "none" && !p_dir.start_in_think,
          "Direct none forces effective_effort=none and start_in_think=false");

    const auto p_app = resolve_request_effort_plan("low", "high");
    check(p_app.requested_effort == "low" && p_app.effective_effort == "high" && p_app.start_in_think,
          "Append pending preserves cached effective=high and aligns start_in_think=true");

    const auto p_def = resolve_request_effort_plan("max", "");
    check(p_def.effective_effort == "max" && p_def.start_in_think,
          "empty effective falls back to requested");

    // Auto-tau parity between resolve_v4_effort_policy and resolve_v4_policy_auto_tau.
    const auto pol_none = vn::resolve_v4_effort_policy(vn::V4EffortTier::None);
    const auto pol_low  = vn::resolve_v4_effort_policy(vn::V4EffortTier::Low);
    const auto pol_high = vn::resolve_v4_effort_policy(vn::V4EffortTier::High);
    const auto pol_max  = vn::resolve_v4_effort_policy(vn::V4EffortTier::Max);
    const auto pol_per  = vn::resolve_v4_effort_policy(vn::V4EffortTier::Persistent);

    check_near(pol_none.pre_block2_tau, 1.0f, "None policy auto-tau == 1.0");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::None), 1.0f, "None helper auto-tau == 1.0");

    check_near(pol_low.pre_block2_tau, 0.65f, "Low policy auto-tau == 0.65 (unified with HTTP)");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Low), 0.65f, "Low helper auto-tau == 0.65");

    check_near(pol_high.pre_block2_tau, 0.375f, "High policy auto-tau == 0.375 (unified with HTTP)");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::High), 0.375f, "High helper auto-tau == 0.375");
    check(!pol_high.selective_gate, "High policy keeps selective_gate=false (cascade stays 3x1)");

    check_near(pol_max.pre_block2_tau, 0.0f, "Max policy auto-tau == 0.0");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Max), 0.0f, "Max helper auto-tau == 0.0");

    check_near(pol_per.pre_block2_tau, 0.0f, "Persistent policy auto-tau == 0.0");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Persistent), 0.0f, "Persistent helper auto-tau == 0.0");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Medium), 0.635f, "Medium helper auto-tau == 0.635");

    // Opt-in override propagates cleanly for Max/Persistent and rejects invalid values.
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Max, 0.25f), 0.25f, "Max honors valid override");
    check_near(vn::resolve_v4_policy_auto_tau(vn::V4EffortTier::Max, 1.5f), 0.0f, "Max rejects >1 override");

    // Direct effort=none rejects unsupported adaptive override cleanly.
    check(vn::resolve_v4_none_mode_supported(false, false), "none default supported");
    check(vn::resolve_v4_none_mode_supported(true, false), "Direct none supported");
    check(vn::resolve_v4_none_mode_supported(false, true), "standalone none_adaptive supported");
    check(!vn::resolve_v4_none_mode_supported(true, true), "Direct none + none_adaptive rejected");
}

void test_12_case_pregate_halt_m_monotone() {
    namespace vn = hf::nemochonk::v4_nested;
    const int ms[3] = {1, 2, 4};
    int cases = 0;

    for (uint8_t pre_v = 0; pre_v <= 1; ++pre_v) {
        for (uint8_t halt_v = 0; halt_v <= 1; ++halt_v) {
            for (int m : ms) {
                ++cases;
                std::vector<uint8_t> pre(static_cast<size_t>(m), pre_v);
                std::vector<uint8_t> halt(static_cast<size_t>(m), halt_v);
                std::vector<uint8_t> out(static_cast<size_t>(m), 0xFFu);
                int rows_masked = -1;
                bool all_zero = false;

                vn::simulate_pre_gate_halt_intersection(
                    pre.data(), halt.data(), m, out.data(), rows_masked, all_zero);

                const uint8_t expect = (pre_v && halt_v) ? 1u : 0u;
                for (int r = 0; r < m; ++r) {
                    check(out[static_cast<size_t>(r)] == expect,
                          "12-case PreGate x Halt x M monotone AND matches expected bit");
                    check(out[static_cast<size_t>(r)] <= pre[static_cast<size_t>(r)],
                          "Halt never reactivates a row gated off by PreBlock2Gate");
                }
                check(rows_masked == (expect ? 0 : m), "rows_masked matches inactive row count");
                check(all_zero == (expect == 0u), "all_zero matches intersection");
            }
        }
    }
    check(cases == 12, "executed all 12 PreGate x Halt x M basic cases");

    // Mixed-row M=4 regression: PreGate=[0,1,0,1], Halt=[1,0,0,1] -> Out=[0,0,0,1].
    const uint8_t pre_mix[4]  = {0u, 1u, 0u, 1u};
    const uint8_t halt_mix[4] = {1u, 0u, 0u, 1u};
    uint8_t out_mix[4] = {};
    int masked = 0;
    bool all_zero = true;
    vn::simulate_pre_gate_halt_intersection(pre_mix, halt_mix, 4, out_mix, masked, all_zero);
    check(out_mix[0] == 0u && out_mix[1] == 0u && out_mix[2] == 0u && out_mix[3] == 1u,
          "mixed-row PreGate x Halt intersection keeps only rows passing both stages");
    check(masked == 3 && !all_zero, "mixed-row masked count and all_zero accurate");
}

void test_session_key_and_non_batch_reason() {
    using hf::nemochonk::NemoChonkGenParams;
    using hf::nemochonk::batch_coalesce_reject_reason;
    using hf::nemochonk::batch_coalesce_request_eligible;
    using hf::nemochonk::make_scheduler_session_key;

    // Two parallel chats sharing identical 300-token system prompt and client name.
    const std::vector<int64_t> shared_sys(300, 42);
    const std::string k_no_hdr_1 = make_scheduler_session_key("studio", false, shared_sys);
    const std::string k_no_hdr_2 = make_scheduler_session_key("studio", false, shared_sys, "   ");
    const std::string k_sess_a1  = make_scheduler_session_key("studio", false, shared_sys, "chat-alpha");
    const std::string k_sess_a2  = make_scheduler_session_key("studio", false, shared_sys, " chat-alpha ");
    const std::string k_sess_b   = make_scheduler_session_key("studio", false, shared_sys, "chat-beta");
    const std::string k_other_cl = make_scheduler_session_key("pi-cli", false, shared_sys, "chat-alpha");

    check(k_no_hdr_1 == k_no_hdr_2, "empty/whitespace X-MegaSlot-Session preserves legacy key");
    check(k_sess_a1 == k_sess_a2, "trimmed X-MegaSlot-Session produces stable key");
    check(k_sess_a1 != k_sess_b, "distinct X-MegaSlot-Session splits identical long-prompt chats");
    check(k_sess_a1 != k_no_hdr_1, "explicit X-MegaSlot-Session differs from absent header");
    check(k_sess_a1 != k_other_cl, "X-MegaSlot-Session remains client-bound");

    // Primary non-batching reason telemetry.
    NemoChonkGenParams base;
    check(batch_coalesce_request_eligible(base, 128, false, false, false, false, false, false),
          "clean offline non-stream request eligible");
    check(std::string(batch_coalesce_reject_reason(base, 128, false, false, false, false, false, false)).empty(),
          "eligible request yields empty reject reason");
    check(std::string(batch_coalesce_reject_reason(base, 0, false, false, false, false, false, false)) == "empty_prompt",
          "empty_prompt reason");
    check(std::string(batch_coalesce_reject_reason(base, 128, false, false, true, false, false, false)) == "stream",
          "stream reason");
    check(std::string(batch_coalesce_reject_reason(base, 128, true, false, false, false, false, false)) == "tools",
          "tools reason");
    check(std::string(batch_coalesce_reject_reason(base, 128, false, false, false, false, true, false)) == "clm_residual",
          "clm_residual reason");

    NemoChonkGenParams pm = base;
    pm.has_media = true;
    check(std::string(batch_coalesce_reject_reason(pm, 128, false, false, false, false, false, false)) == "media",
          "media reason");

    NemoChonkGenParams pp = base;
    pp.persistent_mode = true;
    check(std::string(batch_coalesce_reject_reason(pp, 128, false, false, false, false, false, false)) == "persistent",
          "persistent reason");

    NemoChonkGenParams plp = base;
    plp.return_logprobs = true;
    check(std::string(batch_coalesce_reject_reason(plp, 128, false, false, false, false, false, false)) == "logprobs",
          "logprobs reason");

    NemoChonkGenParams pdc = base;
    pdc.deepconf = true;
    check(std::string(batch_coalesce_reject_reason(pdc, 128, false, false, false, false, false, false)) == "deepconf",
          "deepconf reason");

    NemoChonkGenParams pnw = base;
    pnw.nowait_bias = 0.25f;
    check(std::string(batch_coalesce_reject_reason(pnw, 128, false, false, false, false, false, false)) == "think_exit_or_nowait",
          "think_exit_or_nowait reason");

    NemoChonkGenParams ppen = base;
    ppen.repetition_penalty = 1.1f;
    check(std::string(batch_coalesce_reject_reason(ppen, 128, false, false, false, false, false, false)) == "penalties",
          "penalties reason");
}

void test_settings_alias_dedup_and_resolved_helper() {
    namespace hs = hf::settings;

    int canon_count = 0;
    int legacy_count = 0;
    for (const auto& sp : hs::registry()) {
        if (std::string(sp.name) == "NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD") ++canon_count;
        if (std::string(sp.name) == "NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD") ++legacy_count;
    }
    check(canon_count == 1, "canonical NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD registered exactly once");
    check(legacy_count == 0, "legacy NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD deduplicated from registry()");

    const auto rep_alias = hs::validate({"NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD=0"});
    check(rep_alias.ok() && rep_alias.unknown.empty(), "legacy alias produces 0 errors and 0 unknowns");
    check(contains_substr(rep_alias.warnings, "deprecated alias"), "legacy alias emits deprecation warning");
    check(rep_alias.value_of("NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD") == "0",
          "legacy alias maps cleanly onto canonical entry");

    const auto rep_same = hs::validate({
        "NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD=1",
        "NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD=1",
    });
    check(rep_same.ok() && contains_substr(rep_same.warnings, "deprecated alias"),
          "matching dual alias warns without error");

    const auto rep_conflict = hs::validate({
        "NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD=1",
        "NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD=0",
    });
    check(!rep_conflict.ok() && contains_substr(rep_conflict.errors, "conflicts with canonical"),
          "conflicting dual alias rejected with error");

    const auto rep_none = hs::validate({
        "NEFON_V4_SKIP_ON_EFFORT_NONE=1",
        "NEFON_V4_NONE_ADAPTIVE=1",
    });
    check(contains_substr(rep_none.warnings, "NEFON_V4_NONE_ADAPTIVE=1"),
          "Direct none + adaptive override emits registry warning");

    hs::ResolvedSetting rs;
    rs.name = "NEFON_MTP_DIG_WINDOW";
    rs.requested = "0";
    rs.origin = "env";
    rs.resolved = "2048";
    rs.eligible = true;
    rs.selected = true;
    rs.calls = 7;
    const std::string line = hs::format_resolved_setting(rs);
    check(line.find("NEFON_MTP_DIG_WINDOW") != std::string::npos &&
              line.find("resolved=2048") != std::string::npos &&
              line.find("calls=7") != std::string::npos,
          "format_resolved_setting prints resolved telemetry");

    const std::string summary = hs::format_runtime_resolved_summary(2048, 0, 524288, true, 0, "stream");
    check(summary.find("dig_window=2048") != std::string::npos &&
              summary.find("hot_vram_tokens=524288") != std::string::npos &&
              summary.find("non_batch_reason=stream") != std::string::npos,
          "format_runtime_resolved_summary prints DIG, hot-tier, and non-batch reason");
}

} // namespace

int main() {
    test_canonical_v4_prefix_class_and_live_exact();
    test_effort_plan_and_auto_tau_parity();
    test_12_case_pregate_halt_m_monotone();
    test_session_key_and_non_batch_reason();
    test_settings_alias_dedup_and_resolved_helper();

    std::printf("test_w81_astra_prefix_v4_cpu: %d checks, %d fail(s)\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
