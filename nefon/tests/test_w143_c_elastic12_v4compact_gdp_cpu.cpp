// Wave-143-C CPU regression: Elastic-12 isolated-slot capacity, Pro-VII V4 `B4HardRows` compaction
// unlock, and the W136-C full-occupancy d_early_stop contract.
// 0% GPU, ASan + UBSan, -Wall -Wextra -Werror -Wpedantic.
//
//   [T1] settings_registry: both Wave-143-C flags exist, are Bool, default "0", names unique.
//   [T2] THE LIVE BUG: with the pre-W143-C (legacy) isolated config the asymmetric Elastic-12 plans
//        (4,2,2,0) / (3,3,2,0) / (4,4,0,0) / (2,2,2,2) fail plan_verify_step() with the exact
//        "verify draft_k exceeds configured max_draft_k" exception; with the W143-C derived config the
//        SAME plans pass plan_draft_step + plan_verify_step + commit_verify_step end to end.
//   [T3] order independence: derive_elastic12_caps() is identical whether the engine derives it
//        before (batch_mtp_max_k_ == NEFON_BATCH_MTP_K) or after (== 3/4) the Elastic-12 promotion,
//        which is exactly what the Pro-VII multi-slot reconfigure used to get wrong.
//   [T4] 120k random plans: w143c::elastic12_step_fit() agrees with the REAL manager on accept/reject
//        AND on the failure reason.
//   [T5] Pro-VII compaction unlock: pro7_compact_gate / reuse_optin / decide_pro7_compact truth
//        tables, legacy veto preserved when the unlock is 0 (0 regressions for Elastic-12=0 users).
//   [T6] W136-C d_early_stop: legacy EarlyStop rejection preserved with optin=0, eligible +
//        masked_store with optin=1, identical grid/CTA decomposition in both cases (0-ULP contract),
//        telemetry launches_saved stays honestly 0.
#include "nemochonk_batch_mtp_slots.hpp"
#include "nemochonk_w143_c_elastic12_v4compact_gdp.hpp"
#include "nemochonk_w136_c_gdp_launch_collapse.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <string_view>

namespace {

namespace iso = hf::nemochonk::batch_mtp_iso;
namespace w143c = hf::nemochonk::w143c;
namespace w136c = hf::nemochonk::w136c;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr int kDigWindow = 2048;
constexpr int kBigSlotCap = 1 << 20;

// The exact live Wave-142 configuration: B=4, NEFON_BATCH_MTP_K=2, DIG-MTP isolated, 4 slots.
iso::BatchMtpSlotStateManager::Config cfg_from(const w143c::Elastic12Caps& caps) {
    iso::BatchMtpSlotStateManager::Config c{};
    c.max_batch_slots = 4;
    c.max_draft_k = caps.max_draft_k;
    c.per_slot_max_draft_k = caps.per_slot_max_draft_k;
    c.max_total_drafts = caps.max_total_drafts;
    c.max_packed_m = caps.max_packed_m;
    c.mtp_kv_cap = 4 * kDigWindow;
    c.mtp_idx_cap = 4 * kDigWindow;
    c.dsa_slot_cap = kBigSlotCap;
    c.dig_window = kDigWindow;
    c.dig_sink = 0;
    c.dig_active = true;
    c.slab_mode = true;
    c.isolated_mode = true;
    return c;
}

void seed_slots(iso::BatchMtpSlotStateManager& mgr, int B, int dsa_prefix, int mtp_suffix) {
    for (int s = 0; s < B; ++s) {
        mgr.fork_slot_from_live(s, dsa_prefix, mtp_suffix, 0u);
    }
}

// One full packet through the real state machine: draft -> verify -> commit.
struct StepOutcome {
    bool draft_ok = false;
    bool verify_ok = false;
    bool commit_ok = false;
    std::string error;
    int total_m = 0;
    int total_drafts = 0;
    int advanced = 0;
};

StepOutcome drive_step(iso::BatchMtpSlotStateManager& mgr, const int32_t* slot_ids,
                       const int32_t k[4], int B, int dsa_suffix, int mtp_suffix) {
    StepOutcome o{};
    int32_t dsa_suf[4]{}, mtp_suf[4]{};
    for (int b = 0; b < B; ++b) {
        dsa_suf[b] = dsa_suffix;
        mtp_suf[b] = mtp_suffix;
    }
    iso::BatchMtpSlotStateManager::DraftPlan dp{};
    o.draft_ok = mgr.plan_draft_step(slot_ids, mtp_suf, dsa_suffix, B, 4, k, dp);
    if (!o.draft_ok) {
        o.error = dp.error;
        return o;
    }
    for (int b = 0; b < B; ++b) {
        // plan_draft_step clamps to the per-slot cap (4 under the Wave-143-C config).
        if (dp.active_k[b] != std::min<int>(k[b], mgr.slot_draft_k_cap())) {
            o.error = "plan_draft_step clamp mismatch";
            return o;
        }
    }
    iso::BatchMtpSlotStateManager::VerifyPlan vp{};
    o.verify_ok = mgr.plan_verify_step(slot_ids, k, dsa_suf, mtp_suf, dsa_suffix, B, vp);
    if (!o.verify_ok) {
        o.error = vp.error;
        return o;
    }
    o.total_m = vp.total_m;
    o.total_drafts = vp.total_drafts;
    int32_t accepted[4]{};
    bool fit[4]{};
    for (int b = 0; b < B; ++b) {
        accepted[b] = k[b];   // assume every draft accepted: the deepest legal commit
        fit[b] = vp.slot_mtp_fit[b];
    }
    iso::BatchMtpSlotStateManager::CommitResult cr{};
    o.commit_ok = mgr.commit_verify_step(slot_ids, k, accepted, nullptr, fit, nullptr, B, cr);
    if (!o.commit_ok) {
        o.error = cr.error;
        return o;
    }
    for (int b = 0; b < B; ++b) {
        if (cr.advanced[b] != 1 + accepted[b]) o.error = "commit advanced mismatch";
        o.advanced += cr.advanced[b];
    }
    return o;
}

// ---- [T1] ---------------------------------------------------------------------------------------
void test_settings_registry() {
    std::set<std::string_view> names;
    bool saw_unlock = false, saw_es = false;
    for (const auto& spec : hf::settings::registry()) {
        check(names.insert(std::string_view(spec.name)).second, "settings names unique");
        if (std::string_view(spec.name) == "NEFON_B4_V4_COMPACT_PRO7_UNLOCK") {
            saw_unlock = true;
            check(spec.type == hf::settings::Type::Bool, "V4_COMPACT_PRO7_UNLOCK is Bool");
            check(std::string_view(spec.default_value) == "0", "V4_COMPACT_PRO7_UNLOCK defaults to 0");
            check(std::strstr(spec.doc, "Pro-VII") != nullptr, "V4_COMPACT_PRO7_UNLOCK documents Pro-VII");
        }
        if (std::string_view(spec.name) == "NEFON_B4_GDP_FULLOCC_EARLY_STOP") {
            saw_es = true;
            check(spec.type == hf::settings::Type::Bool, "GDP_FULLOCC_EARLY_STOP is Bool");
            check(std::string_view(spec.default_value) == "0", "GDP_FULLOCC_EARLY_STOP defaults to 0");
            check(std::strstr(spec.doc, "M=12") != nullptr, "GDP_FULLOCC_EARLY_STOP documents the M=12 case");
        }
    }
    check(saw_unlock && saw_es, "both Wave-143-C flags registered");
    std::printf("[T1] settings_registry: %zu unique settings, both flags Bool/\"0\"\n", names.size());
}

// ---- [T2] the live Wave-142 bug, then its fix ----------------------------------------------------
void test_elastic12_live_bug_and_fix() {
    struct Plan {
        const char* name;
        int k[4];
        int drafts;
    } plans[] = {
        {"(4,2,2,0)", {4, 2, 2, 0}, 8},
        {"(3,3,2,0)", {3, 3, 2, 0}, 8},
        {"(4,4,0,0)", {4, 4, 0, 0}, 8},
        {"(2,2,2,2)", {2, 2, 2, 2}, 8},
    };
    const int32_t slots[4] = {0, 1, 2, 3};

    for (const auto& p : plans) {
        // (a) pre-W143-C config: the Pro-VII reconfigure latched max_draft_k = NEFON_BATCH_MTP_K = 2.
        {
            auto legacy = w143c::legacy_caps(2);
            iso::BatchMtpSlotStateManager mgr;
            auto c = cfg_from(legacy);
            c.max_packed_m = 0;
            mgr.configure(c);
            check(mgr.validate_config(), "legacy config validates");
            seed_slots(mgr, 4, 4096, 128);
            const bool deepest = (p.k[0] > 2 || p.k[1] > 2 || p.k[2] > 2 || p.k[3] > 2);
            if (deepest) {
                // Exactly the call that threw live:
                //   NemoChonkEngine::forward_batch_verify: isolated slot plan failed:
                //   verify draft_k exceeds configured max_draft_k
                int32_t dsa_suf[4] = {4096, 4096, 4096, 4096};
                int32_t mtp_suf[4] = {128, 128, 128, 128};
                iso::BatchMtpSlotStateManager::VerifyPlan vp{};
                check(!mgr.plan_verify_step(slots, p.k, dsa_suf, mtp_suf, 4096, 4, vp),
                      "legacy config rejects the K=3/4 Elastic-12 plan");
                check(vp.error == "verify draft_k exceeds configured max_draft_k",
                      "legacy rejection is the exact Wave-142 live message");
            } else {
                const auto o = drive_step(mgr, slots, p.k, 4, 4096, 128);
                check(o.verify_ok && o.commit_ok, "legacy config still serves K<=2 plans");
            }
        }
        // (b) Wave-143-C derived config, derived from the PRE-promotion K (what the Pro-VII
        //     reconfigure sees) and from the post-promotion K (what the ctor ends with). Both must
        //     behave identically: that is the root-cause fix.
        for (int engine_k : {2, 3, 4}) {
            const auto caps = w143c::derive_elastic12_caps(4, engine_k, 12, 8);
            check(caps.ok, "derive_elastic12_caps ok at B=4/spec_m=12/gdp=8");
            check(caps.per_slot_max_draft_k == 4, "per-slot cap is 4 regardless of the engine K");
            check(caps.max_packed_m == 12, "packed-M cap follows batch_mtp_max_spec_m_");
            iso::BatchMtpSlotStateManager mgr;
            mgr.configure(cfg_from(caps));
            check(mgr.validate_config(), "derived Elastic-12 config validates");
            check(mgr.slot_draft_k_cap() == 4, "manager per-slot cap == 4");
            check(mgr.packed_m_cap() == 12, "manager packed-M cap == 12");
            check(mgr.draft_budget() == 8, "manager draft budget == 8");
            seed_slots(mgr, 4, 4096, 128);
            const auto o = drive_step(mgr, slots, p.k, 4, 4096, 128);
            check(o.draft_ok && o.verify_ok && o.commit_ok, p.name);
            check(o.error.empty(), "no error text on the fixed path");
            check(o.total_m == 4 + p.drafts, "packed M == B + sum(K_b)");
            check(o.total_drafts == p.drafts, "total drafts == sum(K_b)");
            check(o.advanced == 4 + p.drafts, "commit advances 1 + accepted per slot");
        }
    }
    // Hard fail-closed boundaries of the fixed config.
    {
        const auto caps = w143c::derive_elastic12_caps(4, 2, 12, 8);
        iso::BatchMtpSlotStateManager mgr;
        mgr.configure(cfg_from(caps));
        seed_slots(mgr, 4, 4096, 128);
        int32_t dsa_suf[4] = {4096, 4096, 4096, 4096};
        int32_t mtp_suf[4] = {128, 128, 128, 128};
        const int k_bad[4] = {5, 0, 0, 0};
        iso::BatchMtpSlotStateManager::VerifyPlan vp{};
        check(!mgr.plan_verify_step(slots, k_bad, dsa_suf, mtp_suf, 4096, 4, vp),
              "K_b = 5 still rejected");
        check(vp.error == "verify draft_k exceeds configured max_draft_k", "K_b = 5 keeps the legacy message");
        const int k_over[4] = {4, 4, 4, 4};   // M = 20 > 12
        check(!mgr.plan_verify_step(slots, k_over, dsa_suf, mtp_suf, 4096, 4, vp),
              "(4,4,4,4) rejected: M would be 20");
        check(vp.error == "packed M exceeds configured max_packed_m", "packed-M cap failure is explicit");
    }
    // Elastic-12 OFF (the 0-regression claim): legacy caps leave every new knob at its default.
    {
        for (int K = 0; K <= 4; ++K) {
            const auto caps = w143c::legacy_caps(K);
            check(caps.per_slot_max_draft_k == 0 && caps.max_total_drafts == 0 && caps.max_packed_m == 0,
                  "legacy caps leave the Wave-143-C knobs at 0 (= pre-W143-C behaviour)");
            check(caps.max_draft_k == K, "legacy caps keep max_draft_k == NEFON_BATCH_MTP_K");
        }
    }
    std::printf("[T2] Elastic-12: live exception reproduced on the legacy config, impossible on the fix\n");
}

// ---- [T3] order independence ---------------------------------------------------------------------
void test_order_independence() {
    const auto pre = w143c::derive_elastic12_caps(4, 2, 12, 8);   // Pro-VII reconfigure timing
    const auto post = w143c::derive_elastic12_caps(4, 4, 12, 8);  // ctor timing, after promotion
    check(pre.per_slot_max_draft_k == post.per_slot_max_draft_k, "per-slot cap is timing independent");
    check(pre.max_total_drafts == post.max_total_drafts, "draft budget is timing independent");
    check(pre.max_packed_m == post.max_packed_m, "packed-M cap is timing independent");
    // Both orderings accept every legal Elastic-12 shape.
    std::mt19937 rng(143);
    for (int i = 0; i < 20000; ++i) {
        int k[4] = {};
        int sum = 0;
        for (int b = 0; b < 4; ++b) {
            k[b] = static_cast<int>(rng() % 5);
            sum += k[b];
        }
        const auto a = w143c::elastic12_step_fit(k, 4, pre);
        const auto b2 = w143c::elastic12_step_fit(k, 4, post);
        check(a.ok == b2.ok && std::strcmp(a.reason, b2.reason) == 0,
              "pre/post promotion derivation agree on every shape");
        if (sum <= 8) check(a.ok, "sum(K_b) <= 8 is always legal");
        else check(!a.ok, "sum(K_b) > 8 always fails closed");
    }
    // Fail-closed derivations.
    check(!w143c::derive_elastic12_caps(4, 2, 8, 8).ok, "spec_m too small for B + budget -> fail closed");
    check(!w143c::derive_elastic12_caps(0, 2, 12, 8).ok, "B < 1 -> fail closed");
    check(!w143c::derive_elastic12_caps(4, 0, 12, 8).ok, "K < 1 -> fail closed");
    check(!w143c::derive_elastic12_caps(4, 5, 12, 8).ok, "K > kMaxDraftK -> fail closed");
    std::printf("[T3] order independence: pre/post promotion caps identical over 20000 shapes\n");
}

// ---- [T4] 120k random plans: helper vs the REAL manager ------------------------------------------
void test_random_agreement() {
    const auto caps = w143c::derive_elastic12_caps(4, 2, 12, 8);
    iso::BatchMtpSlotStateManager mgr;
    mgr.configure(cfg_from(caps));
    check(mgr.validate_config(), "agreement config validates");
    seed_slots(mgr, 4, 4096, 128);
    const int32_t slots[4] = {0, 1, 2, 3};
    int32_t dsa_suf[4] = {4096, 4096, 4096, 4096};
    int32_t mtp_suf[4] = {128, 128, 128, 128};
    std::mt19937 rng(1431);
    int accepted = 0;
    for (int i = 0; i < 120000; ++i) {
        int k[4] = {};
        int32_t kk[4] = {};
        for (int b = 0; b < 4; ++b) {
            k[b] = static_cast<int>(rng() % 7);   // deliberately includes out-of-range 5/6
            kk[b] = k[b];
        }
        const auto ref = w143c::elastic12_step_fit(k, 4, caps);
        iso::BatchMtpSlotStateManager::VerifyPlan vp{};
        const bool ok = mgr.plan_verify_step(slots, kk, dsa_suf, mtp_suf, 4096, 4, vp);
        check(ok == ref.ok, "helper/manager accept-reject agreement");
        if (ok != ref.ok) {
            std::printf("  mismatch at %d: k=(%d,%d,%d,%d) helper=%d manager=%d (%s / %s)\n", i, k[0], k[1],
                        k[2], k[3], ref.ok ? 1 : 0, ok ? 1 : 0, ref.reason, vp.error.c_str());
            break;
        }
        if (!ok) {
            check(vp.error == ref.reason, "helper/manager failure reason agreement");
            if (vp.error != ref.reason) {
                std::printf("  reason mismatch: k=(%d,%d,%d,%d) '%s' vs '%s'\n", k[0], k[1], k[2], k[3],
                            ref.reason, vp.error.c_str());
                break;
            }
        } else {
            ++accepted;
            check(vp.total_m == ref.packed_m && vp.total_drafts == ref.total_drafts, "packed metrics agree");
        }
    }
    check(accepted > 10000, "a healthy share of random plans is legal");
    std::printf("[T4] random agreement: 120000 plans, %d accepted by both\n", accepted);
}

// ---- [T5] Pro-VII compaction unlock --------------------------------------------------------------
void test_pro7_compact_unlock() {
    using namespace hf::nemochonk::w143c;
    // Legacy veto: Pro-VII multi-slot + no local reuse + no unlock -> compaction disabled.
    check(!pro7_compact_gate(true, false, false), "legacy veto preserved when the unlock is 0");
    check(pro7_compact_gate(false, false, false), "no Pro-VII sidecar -> compaction allowed as before");
    check(pro7_compact_gate(true, true, false), "NEFON_B4_LOCAL_TOPK_REUSE alone still unlocks");
    check(pro7_compact_gate(true, false, true), "the unlock alone lifts the Pro-VII veto");
    check(pro7_compact_gate(true, true, true), "all three together allowed");
    // Reuse opt-in never leaks into a NON-compacted Pro-VII pass.
    check(!reuse_optin(false, true, false), "unlock does not enable reuse outside a compacted pass");
    check(reuse_optin(false, true, true), "unlock enables reuse inside a compacted pass");
    check(reuse_optin(true, false, false), "legacy reuse flag still works");
    check(!reuse_optin(false, false, true), "no flag at all -> no reuse");
    // RPC-freedom invariant.
    check(compact_pro7_rpc_free(false, false, true), "non-compacted pass is unconstrained");
    check(compact_pro7_rpc_free(true, true, false), "compacted pass reusing the stash with no route is sound");
    check(!compact_pro7_rpc_free(true, false, false), "compacted pass without reuse is NOT sound (fail loud)");
    check(!compact_pro7_rpc_free(true, true, true), "compacted pass with a live Pro-VII route is NOT sound");
    // Full decision table.
    for (int unlock = 0; unlock < 2; ++unlock)
        for (int compact = 0; compact < 2; ++compact)
            for (int pro7 = 0; pro7 < 2; ++pro7)
                for (int reuse = 0; reuse < 2; ++reuse) {
                    Pro7CompactInput in{};
                    in.unlock = unlock != 0;
                    in.compact_pass_active = compact != 0;
                    in.pro7_multi_slot_active = pro7 != 0;
                    in.local_topk_reuse = reuse != 0;
                    in.reuse_here = reuse_optin(in.local_topk_reuse, in.unlock, in.compact_pass_active);
                    const auto d = decide_pro7_compact(in);
                    check(d.reuse_effective == reuse_optin(in.local_topk_reuse, in.unlock, in.compact_pass_active),
                          "decision mirrors reuse_optin");
                    check(d.compact_gate_ok == pro7_compact_gate(in.pro7_multi_slot_active,
                                                                 in.local_topk_reuse, in.unlock),
                          "decision mirrors pro7_compact_gate");
                    // The single combination the unlock introduces: compact + no legacy flag.
                    if (unlock && compact && !reuse) {
                        check(d.reuse_effective, "unlock+compacted forces the m=1 stash reuse");
                    }
                    if (!unlock) {
                        check(d.reuse_effective == in.local_topk_reuse, "unlock=0 is byte-identical legacy");
                    }
                }
    std::printf("[T5] Pro-VII compaction unlock truth tables (legacy veto preserved at unlock=0)\n");
}

// ---- [T6] W136-C d_early_stop -------------------------------------------------------------------
void test_w136c_early_stop() {
    auto base = [](int M) {
        w136c::FulloccEligibilityInput in{};
        in.flag_on = 1;
        in.has_batch_pkt = 1;
        in.M = M;
        in.N0 = 24;
        in.N1 = 72;
        in.K = 3072;
        in.w0 = 0x1000;
        in.w1 = 0x2000;
        in.x = 0x3000;
        in.add_to_y = 0;
        return in;
    };
    // Legacy: d_early_stop != nullptr rejects the M>8 kernel (the 220,880-fallback gate).
    {
        auto in = base(12);
        in.early_stop_nonnull = 1;
        const auto d = w136c::evaluate_fullocc(in);
        check(!d.eligible && d.reason == w136c::FulloccIneligible::EarlyStop,
              "optin=0 keeps the legacy EarlyStop rejection");
    }
    // Opt-in: eligible, flagged for the masked store, identical decomposition.
    {
        auto in_null = base(12);
        const auto d_null = w136c::evaluate_fullocc(in_null);
        auto in_es = base(12);
        in_es.early_stop_nonnull = 1;
        in_es.early_stop_optin = 1;
        const auto d_es = w136c::evaluate_fullocc(in_es);
        check(d_es.eligible, "optin=1 accepts d_early_stop != nullptr");
        check(d_es.masked_store, "optin=1 records masked_store");
        check(!d_null.masked_store, "nullptr early stop does not request a masked store");
        check(d_null.eligible && d_es.eligible, "both dispatchable");
        check(d_null.grid_x == d_es.grid_x && d_null.grid_y == d_es.grid_y &&
              d_null.fullocc_ctas == d_es.fullocc_ctas,
              "grid/CTA decomposition is identical with and without a masked store (0-ULP)");
        check(d_es.fullocc_ctas == 12 * 12, "M=12/N_tot=96 -> 144 CTAs");
        check(d_es.legacy_ctas == 3, "legacy M=12 path stays ceil(M/4) = 3 CTAs (3.1% of 96 CUs)");
    }
    // M <= 8 must stay on the 96-CTA split-K kernel: no widening in Wave-143-C.
    for (int M : {4, 8}) {
        auto in = base(M);
        in.early_stop_nonnull = 1;
        in.early_stop_optin = 1;
        const auto d = w136c::evaluate_fullocc(in);
        check(!d.eligible && d.reason == w136c::FulloccIneligible::MTooSmall,
              "M<=8 is NOT rerouted (split-K path untouched)");
    }
    // Telemetry: launches_saved stays truthfully 0; the M=12 dispatch now counts instead of falling back.
    {
        auto& t = w136c::telemetry();
        t.reset();
        auto in = base(12);
        in.early_stop_nonnull = 1;
        in.early_stop_optin = 1;
        w136c::record_dispatch(w136c::evaluate_fullocc(in));
        auto in_legacy = base(12);
        in_legacy.early_stop_nonnull = 1;
        w136c::record_dispatch(w136c::evaluate_fullocc(in_legacy));
        check(t.launches_saved.load() == 0, "launches_saved stays 0 (honest counter)");
        check(t.decay_beta_fullocc_dispatches.load() == 1, "the opt-in M=12 pass is a fullocc dispatch");
        check(t.ineligible_fallbacks.load() == 1, "the legacy M=12 pass still books one fallback");
        check(t.decay_beta_fullocc_ctas_after.load() == 144, "144 CTAs at M=12");
        check(t.decay_beta_fullocc_ctas_before.load() == 3, "3 legacy CTAs at M=12");
        t.reset();
    }
    // Contract mirror (w143c) agrees with what the dispatcher must do.
    using namespace hf::nemochonk::w143c;
    {
        const auto c0 = early_stop_contract(true, false, false);
        check(c0.dispatch_fullocc && !c0.masked_store && !c0.legacy_null_only, "nullptr early stop: plain kernel");
        const auto c1 = early_stop_contract(true, true, false);
        check(!c1.dispatch_fullocc && !c1.masked_store && c1.legacy_null_only,
              "flag OFF + early stop: legacy path, exactly today");
        const auto c2 = early_stop_contract(true, true, true);
        check(c2.dispatch_fullocc && c2.masked_store && !c2.legacy_null_only,
              "flag ON + early stop: masked-store kernel");
        const auto c3 = early_stop_contract(false, false, true);
        check(!c3.dispatch_fullocc, "ineligible shape stays on the legacy dispatcher");
    }
    check(std::string_view(w136c::kEnvEarlyStopName) == "NEFON_B4_GDP_FULLOCC_EARLY_STOP",
          "W136-C early-stop env name");
    check(w136c::parse_flag("1") && !w136c::parse_flag("0"), "early-stop flag parser");
    std::printf("[T6] W136-C d_early_stop: legacy rejection kept at optin=0, M=12 now 144 CTAs\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_elastic12_live_bug_and_fix();
    test_order_independence();
    test_random_agreement();
    test_pro7_compact_unlock();
    test_w136c_early_stop();
    std::printf("w143_c_elastic12_v4compact_gdp_cpu: %d checks, %d failures\n", g_checks, g_fails);
    std::fflush(stdout);
    return g_fails == 0 ? 0 : 1;
}
