#include "nemochonk_w125_b_specdepth_kvstash.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w133_d_pca16_lmhead_selfcost.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>

namespace w125b = hf::nemochonk::w125b;
namespace w111  = hf::nemochonk::w111;
namespace w133d = hf::nemochonk::w133d;

static void test_settings_registry_uniqueness_and_defaults() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    seen.reserve(specs.size() * 2);
    for (const auto& s : specs) {
        const std::string name = s.name ? s.name : "";
        assert(!name.empty());
        assert(seen.insert(name).second && "duplicate settings registry name");
    }

    const auto* ema = hf::settings::find_spec("NEFON_B4_SPECDEPTH_NODRAFT_EMA");
    const auto* hyst = hf::settings::find_spec("NEFON_B4_SPECDEPTH_HYSTERESIS");
    const auto* sc = hf::settings::find_spec("NEFON_B4_V4_SELFCOST_M3_SKIP");
    const auto* tau = hf::settings::find_spec("NEFON_B4_V4_SELFCOST_TAU_RATIO");
    assert(ema != nullptr);
    assert(hyst != nullptr);
    assert(sc != nullptr);
    assert(tau != nullptr);
    assert(ema->type == hf::settings::Type::Bool);
    assert(hyst->type == hf::settings::Type::Float);
    assert(sc->type == hf::settings::Type::Bool);
    assert(tau->type == hf::settings::Type::Float);
    assert(std::string(ema->default_value) == "0");
    assert(std::string(hyst->default_value) == "0.0");
    assert(std::string(sc->default_value) == "0");
    assert(std::string(tau->default_value) == "0.50");

    // Existing W133-D flags still present (regression guard).
    const auto* pca = hf::settings::find_spec("NEFON_PCA16_LMHEAD_CERT");
    const auto* selfcost = hf::settings::find_spec("NEFON_SELFCOST_LOOP_EXIT");
    assert(pca != nullptr);
    assert(selfcost != nullptr);
    assert(std::string(pca->default_value) == "0");
    assert(std::string(selfcost->default_value) == "0");
}

static w125b::B4PerSlotInput make_base_input(
        int B, const int32_t* slot_ids, const int* slot_dk,
        const bool* slot_v4_skip, const int32_t* slot_stop_tok,
        const float* last_draft_prob, const bool* last_draft_prob_valid,
        const int* row_off, int M, float h_easy) {
    w125b::B4PerSlotInput in{};
    in.B = B;
    in.M = M;
    in.max_slots = w125b::kMaxSlots;
    in.slot_ids = slot_ids;
    in.slot_dk = slot_dk;
    in.slot_v4_skip = slot_v4_skip;
    in.slot_stop_tok = slot_stop_tok;
    in.last_draft_prob = last_draft_prob;
    in.last_draft_prob_valid = last_draft_prob_valid;
    in.row_off = row_off;
    in.h_easy_nats = h_easy;
    in.allow_with_persistent = false;
    in.h_easy_persistent_nats = -1.0f;
    // W134-D defaults OFF
    in.nodraft_ema_rescue = false;
    in.slot_ema_h = nullptr;
    in.slot_ema_valid = nullptr;
    in.hysteresis_nats = 0.0f;
    in.prev_easy = nullptr;
    return in;
}

static void test_off_bit_identical_legacy() {
    // Legacy case: NoDraft => Hard (fail-closed) when EMA rescue is OFF.
    const int32_t slot_ids[1] = {0};
    const int slot_dk[1] = {0}; // NoDraft
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    const float last_draft_prob[w125b::kMaxSlots] = {};
    const bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    const int row_off[1] = {0};

    w125b::B4PerSlotInput in = make_base_input(1, slot_ids, slot_dk, slot_v4_skip,
        slot_stop_tok, last_draft_prob, last_draft_prob_valid, row_off, 1, 0.20f);

    w125b::B4PerSlotPlan plan{};
    const bool ok = w125b::resolve_b4_specdepth_per_slot(in, plan);
    assert(ok);
    assert(plan.valid);
    assert(plan.rows_hard == 1);
    assert(plan.hard_slots == 1);
    assert(plan.easy_slots == 0);
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::NoDraft);
    assert(plan.nodraft_ema_rescued_slots == 0);
    assert(plan.hysteresis_holds == 0);

    // Same input but with EMA fields present and EMA saying "easy" — still Hard because flag OFF.
    float ema_h[w125b::kMaxSlots] = {};
    bool ema_valid[w125b::kMaxSlots] = {};
    ema_h[0] = 0.05f;
    ema_valid[0] = true;
    in.slot_ema_h = ema_h;
    in.slot_ema_valid = ema_valid;
    in.nodraft_ema_rescue = false; // OFF
    w125b::B4PerSlotPlan plan2{};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan2));
    assert(plan2.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan2.reason[0] == w125b::B4SlotReason::NoDraft);
    assert(plan2.nodraft_ema_rescued_slots == 0);
}

static void test_nodraft_ema_rescue() {
    const int32_t slot_ids[1] = {0};
    const int slot_dk[1] = {0}; // NoDraft
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    const float last_draft_prob[w125b::kMaxSlots] = {};
    const bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    const int row_off[1] = {0};
    float ema_h[w125b::kMaxSlots] = {};
    bool ema_valid[w125b::kMaxSlots] = {};

    w125b::B4PerSlotInput in = make_base_input(1, slot_ids, slot_dk, slot_v4_skip,
        slot_stop_tok, last_draft_prob, last_draft_prob_valid, row_off, 1, 0.20f);
    in.nodraft_ema_rescue = true;
    in.slot_ema_h = ema_h;
    in.slot_ema_valid = ema_valid;

    // EMA invalid => fail-closed Hard.
    ema_valid[0] = false;
    ema_h[0] = 0.01f;
    w125b::B4PerSlotPlan plan{};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::NoDraft);
    assert(plan.nodraft_ema_rescued_slots == 0);

    // EMA valid but too high => fail-closed Hard.
    ema_valid[0] = true;
    ema_h[0] = 0.25f; // > h_easy 0.20
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::NoDraft);
    assert(plan.nodraft_ema_rescued_slots == 0);

    // EMA valid and easy => rescued to Easy.
    ema_h[0] = 0.10f;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Easy);
    assert(plan.reason[0] == w125b::B4SlotReason::Easy);
    assert(plan.nodraft_ema_rescued_slots == 1);
    assert(plan.easy_slots == 1);
    assert(plan.hard_slots == 0);

    // EMA exactly at threshold is allowed (<= h_easy).
    ema_h[0] = 0.20f;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Easy);
    assert(plan.nodraft_ema_rescued_slots == 1);

    // NaN EMA => fail-closed.
    ema_h[0] = std::nanf("");
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.nodraft_ema_rescued_slots == 0);
}

static void test_nodraft_ema_reset_safety() {
    // "Reset safety": after reset (ema_valid=false), NoDraft must fail-closed Hard even if stale h exists.
    const int32_t slot_ids[1] = {3};
    const int slot_dk[1] = {-1}; // NoDraft
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    const float last_draft_prob[w125b::kMaxSlots] = {};
    const bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    const int row_off[1] = {0};
    float ema_h[w125b::kMaxSlots] = {};
    bool ema_valid[w125b::kMaxSlots] = {};

    ema_h[3] = 0.01f;
    ema_valid[3] = true;
    w125b::B4PerSlotInput in = make_base_input(1, slot_ids, slot_dk, slot_v4_skip,
        slot_stop_tok, last_draft_prob, last_draft_prob_valid, row_off, 1, 0.20f);
    in.nodraft_ema_rescue = true;
    in.slot_ema_h = ema_h;
    in.slot_ema_valid = ema_valid;

    w125b::B4PerSlotPlan plan{};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Easy); // rescued before reset

    // Simulate reset.
    ema_valid[3] = false;
    ema_h[3] = 0.0f;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::NoDraft);
    assert(plan.nodraft_ema_rescued_slots == 0);
}

static void test_hysteresis_hold_and_release() {
    // Valid draft prob => h_min = -log(p0). Choose p0 so h is between h_easy and h_easy+hyst.
    const int32_t slot_ids[1] = {2};
    const int slot_dk[1] = {1};
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    float last_draft_prob[w125b::kMaxSlots] = {};
    bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    const int row_off[1] = {0};
    uint8_t prev_easy[w125b::kMaxSlots] = {};

    // h_easy=0.20, hyst=0.05 => hold band up to 0.25.
    const float h_easy = 0.20f;
    const float hyst = 0.05f;
    // p0 gives h_min ~0.223 (between 0.20 and 0.25)
    const float p0 = std::exp(-0.223f);
    last_draft_prob[2] = p0;
    last_draft_prob_valid[2] = true;

    w125b::B4PerSlotInput in = make_base_input(1, slot_ids, slot_dk, slot_v4_skip,
        slot_stop_tok, last_draft_prob, last_draft_prob_valid, row_off, 1, h_easy);
    in.hysteresis_nats = hyst;
    in.prev_easy = prev_easy;

    // Previously Hard => should be Hard (above base threshold).
    prev_easy[2] = 0;
    w125b::B4PerSlotPlan plan{};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::HardSlot);
    assert(plan.hysteresis_holds == 0);

    // Previously Easy => should stay Easy (within hysteresis band).
    prev_easy[2] = 1;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Easy);
    assert(plan.reason[0] == w125b::B4SlotReason::Easy);
    assert(plan.hysteresis_holds == 1);
    assert(plan.easy_out[0] == 1);

    // Above hysteresis band => Hard even if previously Easy.
    last_draft_prob[2] = std::exp(-0.30f); // h=0.30 > 0.25
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::HardSlot);
    assert(plan.hysteresis_holds == 0);

    // Hysteresis OFF (0.0) => legacy behavior.
    last_draft_prob[2] = std::exp(-0.223f);
    prev_easy[2] = 1;
    in.hysteresis_nats = 0.0f;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.hysteresis_holds == 0);
}

static void test_hysteresis_with_nodraft_ema_rescue() {
    // NoDraft EMA rescue should also respect hysteresis band when prev was Easy.
    const int32_t slot_ids[1] = {0};
    const int slot_dk[1] = {0}; // NoDraft
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    const float last_draft_prob[w125b::kMaxSlots] = {};
    const bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    const int row_off[1] = {0};
    float ema_h[w125b::kMaxSlots] = {};
    bool ema_valid[w125b::kMaxSlots] = {};
    uint8_t prev_easy[w125b::kMaxSlots] = {};

    ema_valid[0] = true;
    ema_h[0] = 0.23f; // above base 0.20, within 0.20+0.05=0.25

    w125b::B4PerSlotInput in = make_base_input(1, slot_ids, slot_dk, slot_v4_skip,
        slot_stop_tok, last_draft_prob, last_draft_prob_valid, row_off, 1, 0.20f);
    in.nodraft_ema_rescue = true;
    in.slot_ema_h = ema_h;
    in.slot_ema_valid = ema_valid;
    in.hysteresis_nats = 0.05f;
    in.prev_easy = prev_easy;

    // Previously Hard => EMA 0.23 > 0.20 => fail-closed Hard.
    prev_easy[0] = 0;
    w125b::B4PerSlotPlan plan{};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Hard);
    assert(plan.reason[0] == w125b::B4SlotReason::NoDraft);

    // Previously Easy => EMA 0.23 <= 0.25 => rescued.
    prev_easy[0] = 1;
    plan = {};
    assert(w125b::resolve_b4_specdepth_per_slot(in, plan));
    assert(plan.depth[0] == w125b::B4SlotDepth::Easy);
    assert(plan.nodraft_ema_rescued_slots == 1);
}

static void test_selfcost_m3_convergence_and_divergence() {
    // Convergence: E_1=1.0, E_2=0.4, tau=0.5 => early_exit => skip m=3.
    w133d::SelfCostLoopController ctrl;
    ctrl.tau_ratio = 0.5f;
    ctrl.diverge_ratio = 1.0f;
    ctrl.max_k = 3;
    const auto s1 = ctrl.step(1u, 1.0f, false);
    assert(s1.ok());
    assert(s1.has_e1);
    assert(!s1.stop);
    const auto s2 = ctrl.step(2u, 0.4f, false);
    assert(s2.ok());
    assert(s2.stop);
    assert(s2.early_exit);
    assert(!s2.divergence);

    // No convergence: E_2 too high.
    w133d::SelfCostLoopController ctrl2;
    ctrl2.tau_ratio = 0.5f;
    ctrl2.diverge_ratio = 1.0f;
    ctrl2.max_k = 3;
    assert(ctrl2.step(1u, 1.0f, false).ok());
    const auto n2 = ctrl2.step(2u, 0.6f, false);
    assert(n2.ok());
    assert(!n2.stop);
    assert(!n2.early_exit);

    // Divergence guard: E_2 > diverge_ratio * E_1.
    w133d::SelfCostLoopController ctrl3;
    ctrl3.tau_ratio = 0.5f;
    ctrl3.diverge_ratio = 0.8f;
    ctrl3.max_k = 3;
    assert(ctrl3.step(1u, 1.0f, false).ok());
    const auto d2 = ctrl3.step(2u, 0.9f, false); // > 0.8*1.0
    assert(d2.ok());
    assert(d2.stop);
    assert(d2.divergence);

    // Invalid input: negative E_k => fail-closed.
    w133d::SelfCostLoopController ctrl4;
    ctrl4.tau_ratio = 0.5f;
    ctrl4.diverge_ratio = 1.0f;
    ctrl4.max_k = 3;
    const auto bad = ctrl4.step(1u, -0.1f, false);
    assert(!bad.ok());
    assert(bad.error == w133d::Error::InvalidInput);

    // Frozen trunk => fail-closed.
    w133d::SelfCostLoopController ctrl5;
    ctrl5.tau_ratio = 0.5f;
    ctrl5.diverge_ratio = 1.0f;
    ctrl5.max_k = 3;
    const auto frozen = ctrl5.step(1u, 1.0f, true);
    assert(!frozen.ok());
    assert(frozen.error == w133d::Error::FrozenTrunkLoopKilled);

    // Nonconsecutive k => fail-closed.
    w133d::SelfCostLoopController ctrl6;
    ctrl6.tau_ratio = 0.5f;
    ctrl6.diverge_ratio = 1.0f;
    ctrl6.max_k = 3;
    const auto badk = ctrl6.step(2u, 1.0f, false);
    assert(!badk.ok());
    assert(badk.error == w133d::Error::InvalidInput);

    // Bad tau ratio => fail-closed.
    w133d::SelfCostLoopController ctrl7;
    ctrl7.tau_ratio = 1.5f;
    ctrl7.max_k = 3;
    const auto badtau = ctrl7.step(1u, 1.0f, false);
    assert(!badtau.ok());
}

static void test_w111_batch_nodraft_ema_rescue() {
    // Batch-level resolver should also benefit from NoDraft EMA rescue (W134-D).
    const int32_t slot_ids[1] = {0};
    const int slot_dk[1] = {0}; // NoDraft
    const bool slot_v4_skip[w125b::kMaxSlots] = {};
    const int32_t slot_stop_tok[1] = {-1};
    const float last_draft_prob[w125b::kMaxSlots] = {};
    const bool last_draft_prob_valid[w125b::kMaxSlots] = {};
    float ema_h[w125b::kMaxSlots] = {};
    bool ema_valid[w125b::kMaxSlots] = {};

    w111::B4SpecDepthStepInput in{};
    in.enabled = true;
    in.step_v4_active = true;
    in.B = 1;
    in.slot_ids = slot_ids;
    in.slot_dk = slot_dk;
    in.slot_v4_skip = slot_v4_skip;
    in.slot_stop_tok = slot_stop_tok;
    in.last_draft_prob = last_draft_prob;
    in.last_draft_prob_valid = last_draft_prob_valid;
    in.max_slots = w125b::kMaxSlots;
    in.h_easy_nats = 0.20f;
    in.allow_with_persistent = false;
    in.h_easy_persistent_nats = -1.0f;
    in.nodraft_ema_rescue = true;
    in.slot_ema_h = ema_h;
    in.slot_ema_valid = ema_valid;
    in.hysteresis_nats = 0.0f;
    in.prev_easy = nullptr;

    // No EMA => fail-closed.
    ema_valid[0] = false;
    auto d = w111::resolve_b4_specdepth_step(in);
    assert(!d.route_base_1x1);
    assert(d.reject == w111::B4SpecDepthReject::NoDraft);

    // EMA easy => rescued to base route.
    ema_valid[0] = true;
    ema_h[0] = 0.08f;
    d = w111::resolve_b4_specdepth_step(in);
    assert(d.route_base_1x1);
    assert(d.reject == w111::B4SpecDepthReject::None);
    assert(d.evaluated_slots == 1);

    // Flag OFF => fail-closed even with good EMA.
    in.nodraft_ema_rescue = false;
    d = w111::resolve_b4_specdepth_step(in);
    assert(!d.route_base_1x1);
    assert(d.reject == w111::B4SpecDepthReject::NoDraft);
}

int main() {
    test_settings_registry_uniqueness_and_defaults();
    test_off_bit_identical_legacy();
    test_nodraft_ema_rescue();
    test_nodraft_ema_reset_safety();
    test_hysteresis_hold_and_release();
    test_hysteresis_with_nodraft_ema_rescue();
    test_selfcost_m3_convergence_and_divergence();
    test_w111_batch_nodraft_ema_rescue();
    std::printf("test_w134_d_v4_lockin_selfcost_cpu: PASS\n");
    return 0;
}
