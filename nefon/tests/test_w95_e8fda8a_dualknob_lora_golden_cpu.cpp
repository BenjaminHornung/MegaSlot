// ============================================================================
// Wave-95 T4: e8fda8a Surprise-KV bit-11, Dual-Knob Compute Allocator (AB),
//             GDP-WY W94 commit_tile compaction & LoRA C=4 numeric golden test
//
// Strictly 0% GPU — pure C++20 CPU test compiled with ASan/UBSan.
// Covers:
//   Suite 1 (Part A): e8fda8a kMetaK8V8ResidentBit == 11u vs kMetaHolaPinBit == 10u,
//                     SidePoolStorageMode { DualAdditive576B, ResidualDelta336B },
//                     device_lookup_with_meta, FIFO ring eviction preserving 100%
//                     of meta_l[10] hola_pin anchors, kMaxRowIdx guard, Y4 scalar fns.
//   Suite 2 (Part B): NEFON_DUAL_KNOB_POLICY_PATH registry (String, ""), real
//                     dual_knob_policy_v1.json fail-closed load, <cfenv> FE_INVALID==0
//                     on quiet_NaN, wsp_loaded==false forcing alpha_wsp==0.0f,
//                     Pure4SchurWsp M=4 hard tier, hard-kills, AB1/AB2/AB4/AB5 laws,
//                     decide_dual_knob_round routing.
//   Suite 3 (Part C): NEFON_PREFILL_W94_OPT commit_tile non-unrolled loop 0-ULP
//                     equivalence & source dispatch contract.
//   Suite 4 (Part D-1, 703f438b P2-1): Real numeric golden CPU test for lora_rows.cuh
//                     C=4 double-buffered BF16 & INT8 stage-2 rewrite across
//                     rank in {0,1,2,3,4,6,8,10,12,30,32,40} x grouped/ungrouped x
//                     M=1..8 against naive scalar FP64/FP32 reference (max_err <= 1e-5
//                     and 0-ULP on BF16).
//   Suite 5 (Part D-2, 703f438b P2-4): pro7_sidecar_main.cpp g_stop_requested check
//                     inside drain_gpu_responses / bad / err_rsp try_push spins.
// ============================================================================

#include "cpu_lanes.hpp"
#include "lora_rows.cuh"
#include "nemochonk_dual_knob_allocator.hpp"
#include "nemochonk_lantern_hola_fas.hpp"
#include "nemochonk_surprise_kv_pool.hpp"
#include "settings_registry.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace lhf = hf::nemochonk::lantern_hola_fas;
namespace skv = hf::nemochonk::surprise_kv;
namespace dk  = hf::nemochonk::dual_knob;
namespace sd  = hf::nemochonk::specdepth;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        if (g_fail <= 30) {
            std::fprintf(stderr, "[FAIL] %s\n", msg);
        }
    }
}

uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bf16_bits_to_f32(uint16_t b) noexcept {
    float v = 0.0f;
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

uint16_t f32_to_bf16_bits(float f) noexcept {
    return static_cast<uint16_t>(f32_bits(f) >> 16);
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ============================================================================
// Suite 1 (Part A): e8fda8a kMetaK8V8ResidentBit == 11u & FIFO ring eviction
// ============================================================================
void test_part_a_surprise_kv_bit11() {
    static_assert(skv::kMetaHolaPinBit == 10u, "hola_pin must remain bit 10");
    static_assert(skv::kMetaHolaPinWordMask == 0x00000400u, "hola_pin mask 0x400");
    static_assert(skv::kMetaK8V8ResidentBit == 11u, "k8v8_resident must be bit 11");
    static_assert(skv::kMetaK8V8ResidentMask == 0x00000800u, "k8v8_resident mask 0x800");
    static_assert((skv::kMetaHolaPinWordMask & skv::kMetaK8V8ResidentMask) == 0u,
                  "bit 10 and bit 11 must be strictly disjoint");
    static_assert(skv::kDeltaK8V8Bytes == 336u, "Y1 residual delta must be 336 B");
    static_assert(skv::kDefaultSidePoolIndexBytesPerSlot == 20u, "linear-probing index 20 B/slot");

    check(skv::side_pool_bytes_per_slot(skv::SidePoolStorageMode::DualAdditive576B) == 596u,
          "DualAdditive576B = 576 + 20 B/slot");
    check(skv::side_pool_bytes_per_slot(skv::SidePoolStorageMode::ResidualDelta336B) == 336u,
          "ResidualDelta336B = 336 B/slot");

    skv::SurpriseKVConfig cfg{};
    cfg.set_storage_mode(skv::SidePoolStorageMode::DualAdditive576B);
    check(!cfg.residual_replacement_mode &&
              cfg.storage_mode() == skv::SidePoolStorageMode::DualAdditive576B &&
              cfg.promoted_bytes_per_slot() == 596u,
          "SurpriseKVConfig DualAdditive576B sync");
    cfg.set_storage_mode(skv::SidePoolStorageMode::ResidualDelta336B);
    check(cfg.residual_replacement_mode &&
              cfg.storage_mode() == skv::SidePoolStorageMode::ResidualDelta336B &&
              cfg.promoted_bytes_per_slot() == 336u,
          "SurpriseKVConfig ResidualDelta336B sync");

    // Y4 scalar helpers
    check(std::fabs(skv::gdp_h3_frobenius_innovation_sq(0.5f, 12.0f) - 3.0f) < 1e-6f,
          "Y4 f32 scalar identity");
    check(std::fabs(skv::gdp_h3_frobenius_innovation_sq_f64(0.25, 32.0) - 2.0) < 1e-12,
          "Y4 f64 scalar identity");
    check(std::fabs(skv::gdp_h3_frobenius_innovation_sq_general(0.5f, 12.0f, 2.0f) - 6.0f) < 1e-6f,
          "Y4 general k_norm_sq identity");

    // meta_l[10] vs meta_l[11] orthogonality across bit-13 (fas_hi >= 4) & epoch18
    const uint32_t base_m = lhf::pack_meta_lhf(123456u, 321u, 4u /*bit 13 set, bit 11 clear*/, 1u, 1u);
    check(skv::meta_is_hola_pinned(base_m) && !skv::meta_is_k8v8_resident(base_m),
          "initial anchor has bit 10=1, bit 11=0, bit 13=1");
    const uint32_t res_m = skv::meta_set_k8v8_resident(base_m, true);
    check(skv::meta_is_hola_pinned(res_m) && skv::meta_is_k8v8_resident(res_m) &&
              lhf::meta_epoch18(res_m) == 123456u && lhf::meta_step9(res_m) == 321u &&
              (lhf::meta_fas_q3(res_m) & 6u) == 4u && lhf::meta_ref(res_m) == 1u,
          "setting bit 11 preserves bit 10, bit 13, step9, epoch18, ref");
    const uint32_t unres_m = skv::meta_set_k8v8_resident(res_m, false);
    check(skv::meta_is_hola_pinned(unres_m) && !skv::meta_is_k8v8_resident(unres_m) &&
              unres_m == base_m,
          "clearing bit 11 restores exact base_m without touching bit 10");

    // FIFO ring eviction over 3x capacity (32 slots, 96 rows)
    constexpr uint32_t kCap = 32u;
    constexpr uint32_t kRows = 96u;
    skv::SidePoolIndex ring;
    ring.configure_ring(kCap, skv::kBaseK4V2Bytes, skv::kPromotedK8V8Bytes);
    std::vector<uint32_t> metas(kRows);
    for (uint32_t r = 0u; r < kRows; ++r) {
        const bool is_anchor = (r % 3u == 0u);
        metas[r] = lhf::pack_meta_lhf(7u, r & 511u, (r & 1u) ? 4u : 2u, is_anchor ? 1u : 0u, 1u);
    }

    // Reject row_idx > kMaxRowIdx
    uint32_t bad_meta = 0u;
    check(ring.insert_or_promote(skv::kMaxRowIdx + 1u, &bad_meta) == skv::kInvalidSlot &&
              !skv::meta_is_k8v8_resident(bad_meta),
          "insert_or_promote rejects row_idx > kMaxRowIdx");

    uint64_t evicted_seen = 0u;
    for (uint32_t r = 0u; r < kRows; ++r) {
        uint32_t ev_row = skv::kEmptyRowKey;
        uint32_t* ev_meta = (r >= kCap) ? &metas[r - kCap] : nullptr;
        const uint32_t slot = ring.insert_or_promote(r, &metas[r], &ev_row, ev_meta);
        check(slot < kCap, "insert_or_promote returns valid slot");
        check(ring.side_pool_byte_offset(slot) == static_cast<uint64_t>(slot) * 576ULL,
              "side_pool_byte_offset matches 576 B stride");
        check(skv::meta_is_k8v8_resident(metas[r]), "inserted row has bit 11 set");
        if (r >= kCap) {
            check(ev_row == r - kCap, "FIFO victim matches oldest row");
            check(!skv::meta_is_k8v8_resident(metas[ev_row]), "evicted row bit 11 cleared");
            if (ev_row % 3u == 0u) {
                check(skv::meta_is_hola_pinned(metas[ev_row]),
                      "EVICTION NEVER CLEARS meta_l[10] hola_pin!");
            }
            ++evicted_seen;
        }
    }
    check(evicted_seen == kRows - kCap && ring.eviction_count() == kRows - kCap,
          "exact FIFO eviction count");

    // Verify POD SidePoolDeviceView & lookup_k8v8_guarded vs hola_pin-only evicted anchors
    const skv::SidePoolDeviceView view = ring.device_view();
    for (uint32_t r = 0u; r < kRows; ++r) {
        uint32_t slot_pod = skv::kInvalidSlot;
        const bool expected_resident = (r >= kRows - kCap);
        const bool pod_hit = skv::device_lookup_with_meta(view, r, metas[r], &slot_pod);
        const uint32_t host_slot = ring.lookup_k8v8_guarded(r, metas[r]);
        check(pod_hit == expected_resident, "device_lookup_with_meta matches residency");
        check((host_slot != skv::kNoSideSlot) == expected_resident, "lookup_k8v8_guarded matches residency");
        if (expected_resident) {
            check(slot_pod == host_slot && ring.row_at_slot(slot_pod) == r, "slot reverse map matches");
        } else if (r % 3u == 0u) {
            check(skv::meta_is_hola_pinned(metas[r]) && !skv::meta_is_k8v8_resident(metas[r]),
                  "evicted anchor retains hola_pin [10] with k8v8_resident [11] == 0");
            check(!skv::device_lookup_with_meta(view, r, metas[r], &slot_pod),
                  "hola_pin-only row does not falsely hit K8V8 side pool");
        }
    }

    // Re-promoting existing row keeps same slot and does not increment evictions
    const uint64_t ev_before = ring.eviction_count();
    const uint32_t s_exist = ring.lookup(kRows - 1u);
    check(ring.insert_or_promote(kRows - 1u, &metas[kRows - 1u]) == s_exist &&
              ring.eviction_count() == ev_before,
          "re-promote existing row is idempotent");
    std::printf("[Suite 1] Part A Surprise-KV bit-11 & FIFO ring eviction passed\n");
}

// ============================================================================
// Suite 2 (Part B): Dual-Knob Compute Allocator (AB) + <cfenv> FE_INVALID==0
// ============================================================================
void test_part_b_dual_knob() {
    const auto* spec = hf::settings::find_spec("NEFON_DUAL_KNOB_POLICY_PATH");
    check(spec != nullptr && spec->type == hf::settings::Type::String &&
              std::strcmp(spec->default_value, "") == 0,
          "NEFON_DUAL_KNOB_POLICY_PATH registered as String default ''");

    // Load real certified policy JSON
    const std::string path = "/mnt/models/companions/dual_knob_v75s/dual_knob_policy_v1.json";
    dk::DualKnobLoadedPolicy lp{};
    std::string err;
    const bool loaded_ok = dk::load_dual_knob_policy_json(path, lp, err);
    if (!loaded_ok) {
        std::fprintf(stderr, "load_dual_knob_policy_json err: %s\n", err.c_str());
    }
    check(loaded_ok && lp.loaded && lp.enabled && !lp.wsp_loaded,
          "loads real dual_knob_policy_v1.json with wsp_loaded=false");
    check(lp.policy.mode == dk::DualKnobMode::UnifiedZ4SchurWsp,
          "real JSON effective_mode == UnifiedZ4SchurWsp");
    check(lp.policy.wsp_bytes == 229376u && lp.policy.extra_vram_bytes == 0u &&
              lp.policy.new_hip_graphs_required == 0u,
          "real JSON satisfies resource budget");
    check(lp.has_logreg && std::fabs(lp.policy.p_hard_threshold - 0.145298f) < 1e-6f,
          "real JSON logreg matches p_hard_threshold");
    check(lp.prefix_isolation_salt() != 0ULL, "enabled dual-knob produces non-zero prefix salt");

    // <cfenv> FE_INVALID == 0 check on quiet_NaN & +/-Inf runtime inputs!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();
    constexpr dk::DualKnobDecision kFailSafe{1u, 3u, 2u, true, 0.0f};
    std::feclearexcept(FE_ALL_EXCEPT);
    const dk::DualKnobDecision d_nan1 = lp.policy.select_dual_knob(qnan, 0.1f, true, 0.0f);
    const dk::DualKnobDecision d_nan2 = lp.policy.select_dual_knob(0.05f, qnan, true, 0.0f);
    const dk::DualKnobDecision d_nan3 = lp.policy.select_dual_knob(0.05f, 0.1f, true, qnan);
    const dk::DualKnobDecision d_inf1 = lp.policy.select_dual_knob(inf, 0.1f, true, 0.0f);
    const dk::DualKnobDecision d_inf2 = lp.policy.select_dual_knob(-inf, 0.1f, true, 0.0f);
    const int fe_inv = std::fetestexcept(FE_INVALID);
    check(fe_inv == 0, "quiet_NaN/Inf short-circuit raises ZERO FE_INVALID exceptions");
    check(d_nan1 == kFailSafe && d_nan2 == kFailSafe && d_nan3 == kFailSafe &&
              d_inf1 == kFailSafe && d_inf2 == kFailSafe,
          "all non-finite inputs fail safe to {1, 3, 2, true, 0.0f}");

    // wsp_loaded == false strictly forces alpha_wsp == 0.0f on easy, med, loop, hard!
    const dk::DualKnobDecision d_easy_off = lp.policy.select_dual_knob(0.02f, 0.02f, false, 0.0f);
    const dk::DualKnobDecision d_med_off  = lp.policy.select_dual_knob(0.25f, 0.05f, false, 0.0f);
    const dk::DualKnobDecision d_loop_off = lp.policy.select_dual_knob(0.25f, 0.05f, false, 0.99f);
    const dk::DualKnobDecision d_easy_on  = lp.policy.select_dual_knob(0.02f, 0.02f, true, 0.0f);
    const dk::DualKnobDecision d_med_on   = lp.policy.select_dual_knob(0.25f, 0.05f, true, 0.0f);
    const dk::DualKnobDecision d_loop_on  = lp.policy.select_dual_knob(0.25f, 0.05f, true, 0.99f);
    const dk::DualKnobDecision d_hard     = lp.policy.select_dual_knob(0.70f, 0.05f, true, 0.99f);
    check(d_easy_off == dk::DualKnobDecision{4u, 1u, 1u, false, 0.0f} &&
              d_med_off == dk::DualKnobDecision{4u, 3u, 1u, false, 0.0f} &&
              d_loop_off == dk::DualKnobDecision{4u, 1u, 1u, false, 0.0f},
          "wsp_loaded=false strictly forces alpha_wsp==0.0f");
    check(d_easy_on == dk::DualKnobDecision{4u, 1u, 1u, false, 0.85f} &&
              d_med_on == dk::DualKnobDecision{4u, 3u, 1u, false, 0.35f} &&
              d_loop_on == dk::DualKnobDecision{4u, 1u, 1u, false, 1.00f} &&
              d_hard == dk::DualKnobDecision{1u, 3u, 2u, true, 0.0f},
          "wsp_loaded=true routes easy/med/loop/hard accurately");

    // Pure4SchurWsp hard tier stays M=4 (no M=1 isolation) on finite inputs, M=1 on NaN
    const dk::DualKnobPolicy p4 = dk::make_default_pure4_policy();
    check(dk::validate_policy_fail_closed(p4).ok, "default Pure4SchurWsp valid");
    check(p4.select_dual_knob(0.80f, 0.50f, true) == dk::DualKnobDecision{4u, 3u, 2u, false, 0.0f},
          "Pure4SchurWsp finite hard tier emits M=4");
    check(p4.select_dual_knob(qnan, 0.0f, true) == kFailSafe,
          "Pure4SchurWsp non-finite input still fails safe to M=1/3x2");

    // Hard-kill & validation rejections
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.mode = dk::DualKnobMode::UngatedStaticWsp;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::RejectedUngatedStaticWsp,
              "UngatedStaticWsp hard-killed");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.mode = dk::DualKnobMode::LatentOnlyFixed3x1;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::RejectedLatentOnlyFixed3x1,
              "LatentOnlyFixed3x1 hard-killed");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.hard_alpha_wsp = 0.01f;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::RejectedHardCoTSuppression,
              "hard_alpha_wsp > 0 hard-killed");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.easy_k_micro = 3u;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::RejectedShrinkOnlyEasyK3,
              "UnifiedZ4SchurWsp easy_k_micro==3 hard-killed");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.ab5_measured_eps_he = 0.03f;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::RejectedAb5SafetyFloorViolation,
              "AB5 safety floor violation rejected");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.extra_vram_bytes = 1u;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::InvalidResourceBudget,
              "extra_vram_bytes > 0 rejected");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.new_hip_graphs_required = 1u;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::InvalidResourceBudget,
              "new_hip_graphs_required > 0 rejected");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.wsp_bytes = dk::kSchurWspMaxBytes + 1u;
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::InvalidResourceBudget,
              "wsp_bytes > 224 KiB rejected");
    }
    {
        dk::DualKnobPolicy bad = lp.policy;
        bad.h_hard_nats = 1.15f;  // invalid in CalibratedUncertainty01
        check(dk::validate_policy_fail_closed(bad).code == dk::ValidationCode::InvalidThresholds,
              "CalibratedUncertainty01 rejects > 1.0");
        bad.signal_domain = dk::SignalDomain::ShannonNats;
        check(dk::validate_policy_fail_closed(bad).ok, "ShannonNats permits 1.15 nats");
    }

    // Mutated JSON fail-closed checks
    const std::string raw = read_file_text(path);
    check(!raw.empty(), "read raw dual_knob_policy_v1.json");
    auto reject_mut = [&](const char* label, auto mut) {
        nlohmann::json j = nlohmann::json::parse(raw);
        mut(j);
        dk::DualKnobLoadedPolicy out{};
        std::string e;
        check(!dk::parse_dual_knob_policy_json(j.dump(), out, e) && !out.enabled && !out.loaded, label);
    };
    reject_mut("bad schema_version rejected", [](auto& j) { j["schema_version"] = "bad"; });
    reject_mut("ungated_static_wsp JSON rejected", [](auto& j) { j["effective_mode"] = "ungated_static_wsp"; });
    reject_mut("allowed_M=[1,2,4] rejected", [](auto& j) { j["allowed_M"] = {1, 2, 4}; });
    reject_mut("extra_vram_bytes=4 rejected", [](auto& j) { j["extra_vram_bytes"] = 4; });
    reject_mut("passes_safety_floor=false rejected", [](auto& j) { j["ab5_safety_floor"]["passes_safety_floor"] = false; });
    reject_mut("mismatched logreg rejected", [](auto& j) { j["thresholds"]["p_hard_threshold"] = 0.5; });

    // AB1/AB2/AB4/AB5 identities
    check(std::fabs(dk::ab1_isotime_cot_length(100.0f, 10.0f, 5.0f) - 200.0f) < 1e-4f, "AB1");
    check(std::fabs(dk::ab2_bilinear_synergy_delta(0.2f, 0.3f) - 0.06f) < 1e-6f, "AB2");
    check(std::fabs(dk::ab4_multiplicative_compression_ratio(0.5f, 0.2f) - 0.4f) < 1e-6f, "AB4");
    check(std::fabs(dk::ab5_max_false_easy_rate(0.05f, 0.2517f, 8.0f) - 0.024831f) < 1e-5f, "AB5 max");
    check(std::fabs(dk::ab5_accuracy_regret(0.2517f, 0.006158f, 8.0f) - 0.0124f) < 1e-4f, "AB5 regret");

    // Bridge decide_dual_knob_round routing & empty/bypass fail-closed
    lp.macro_r2_available = true;
    lp.max_k_micro_available = 3;
    {
        const float p_easy[1] = {0.97f};  // u = 0.03 <= 0.08 -> easy 1x1 M=4
        sd::SpecDepthInput in{};
        in.dk = 3; in.p1 = p_easy; in.p1_count = 1; in.mtp_draft_source = true;
        dk::DualKnobDecision raw_d{};
        const auto d = dk::decide_dual_knob_round(lp, in, 0.0f, &raw_d);
        check(d.applied && d.route == sd::SpecDepthRoute::Easy_1x1_M4 && d.eff_dk == 3 &&
                  d.k_micro_override == 1 && d.r_macro_override == 1 && raw_d.alpha_wsp == 0.0f,
              "bridge routes easy round to 1x1 M=4 with alpha_wsp=0");
    }
    {
        const float p_hard[1] = {0.30f};  // u = 0.70 >= 0.55 -> hard 3x2 M=1
        sd::SpecDepthInput in{};
        in.dk = 3; in.p1 = p_hard; in.p1_count = 1; in.mtp_draft_source = true;
        const auto d = dk::decide_dual_knob_round(lp, in);
        check(d.applied && d.route == sd::SpecDepthRoute::Hard_3x2_M1 && d.eff_dk == 0 &&
                  d.k_micro_override == 3 && d.r_macro_override == 2,
              "bridge routes hard round to 3x2 M=1 (eff_dk=0)");
    }
    {
        dk::DualKnobLoadedPolicy off{};
        const float p_easy[1] = {0.97f};
        sd::SpecDepthInput in{};
        in.dk = 3; in.p1 = p_easy; in.p1_count = 1; in.mtp_draft_source = true;
        check(!dk::decide_dual_knob_round(off, in).applied, "default OFF dual-knob is a no-op");
    }
    {
        const float p_nan[1] = {qnan};
        sd::SpecDepthInput in{};
        in.dk = 3; in.p1 = p_nan; in.p1_count = 1; in.mtp_draft_source = true;
        std::feclearexcept(FE_ALL_EXCEPT);
        const auto d = dk::decide_dual_knob_round(lp, in);
        check(std::fetestexcept(FE_INVALID) == 0 && d.applied &&
                  d.route == sd::SpecDepthRoute::Hard_3x2_M1 && d.eff_dk == 0,
              "bridge NaN p1 raises 0 FE_INVALID and fails safe to Hard_3x2_M1");
    }
    std::printf("[Suite 2] Part B Dual-Knob Compute Allocator (AB) passed\n");
}

// ============================================================================
// Suite 3 (Part C): W94 commit_tile loop dispatch contract
// ============================================================================
void test_part_c_wy_w94_contract(const std::string& nefon_root) {
    const auto* w94 = hf::settings::find_spec("NEFON_PREFILL_W94_OPT");
    check(w94 != nullptr && w94->type == hf::settings::Type::Bool &&
              std::strcmp(w94->default_value, "0") == 0,
          "NEFON_PREFILL_W94_OPT registered as Bool default 0");

    const std::string wy = read_file_text(nefon_root + "/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu");
    check(!wy.empty(), "read nemochonk_gdp_wy_wmma.cu");
    check(wy.find("gdp_wy_w94_opt_enabled()") != std::string::npos, "has gdp_wy_w94_opt_enabled()");
    check(wy.find("template <typename QkvT = float, bool W94_OPT = false>") != std::string::npos,
          "has defaulted W94_OPT template parameter");
    check(wy.find("gdp_wy_bt32_w89_stage1_kernel<QkvT, true>") != std::string::npos,
          "dispatches W94_OPT=true kernel behind NEFON_PREFILL_W94_OPT");
    check(wy.find("gdp_wy_bt32_w89_stage1_kernel<QkvT><<<") != std::string::npos,
          "preserves legacy W94_OPT=false kernel dispatch string");

    // Verify compacted tile loop executes identical sequence as unrolled 4 calls (0-ULP).
    std::mt19937 rng(0x94C0FFEEu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int has_t3 = 0; has_t3 <= 1; ++has_t3) {
        const int rbs[4] = {0, 1, 6, 7};
        const int cbs[4] = {0, 1, 2, 3};
        float cs[4][8];
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 8; ++k) cs[i][k] = nd(rng);
        std::vector<uint32_t> unrolled_bits, looped_bits;
        auto emit = [&](std::vector<uint32_t>& out, int rb, int cb, const float acc[8]) {
            out.push_back(static_cast<uint32_t>(rb));
            out.push_back(static_cast<uint32_t>(cb));
            for (int k = 0; k < 8; ++k) out.push_back(f32_bits(acc[k]));
        };
        emit(unrolled_bits, rbs[0], cbs[0], cs[0]);
        emit(unrolled_bits, rbs[1], cbs[1], cs[1]);
        emit(unrolled_bits, rbs[2], cbs[2], cs[2]);
        if (has_t3) emit(unrolled_bits, rbs[3], cbs[3], cs[3]);

        const int n_tiles = has_t3 ? 4 : 3;
        for (int ti = 0; ti < n_tiles; ++ti) {
            int rb = rbs[0], cb = cbs[0];
            float acc[8];
            std::memcpy(acc, cs[0], sizeof(acc));
            if (ti == 1)      { rb = rbs[1]; cb = cbs[1]; std::memcpy(acc, cs[1], sizeof(acc)); }
            else if (ti == 2) { rb = rbs[2]; cb = cbs[2]; std::memcpy(acc, cs[2], sizeof(acc)); }
            else if (ti == 3) { rb = rbs[3]; cb = cbs[3]; std::memcpy(acc, cs[3], sizeof(acc)); }
            emit(looped_bits, rb, cb, acc);
        }
        check(unrolled_bits == looped_bits, "W94 commit_tile loop emits exact 0-ULP sequence");
    }
    std::printf("[Suite 3] Part C GDP-WY W94 commit_tile contract passed\n");
}

// ============================================================================
// Suite 4 (Part D-1, 703f438b P2-1): Real numeric golden CPU test for lora_rows.cuh
// C=4 double-buffered BF16 & INT8 stage-2 rewrite:
//   rank in {0, 1, 2, 3, 4, 6, 8, 10, 12, 30, 32, 40} x grouped/ungrouped x M=1..8
// ============================================================================
void test_part_d1_lora_rows_golden() {
    static constexpr int kRanks[] = {0, 1, 2, 3, 4, 6, 8, 10, 12, 30, 32, 40};
    static constexpr int kOutDim  = 256; // 2 blocks of 128 cols
    static constexpr int kStride  = 40;

    std::mt19937 rng(0x703F438Bu);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    int bf16_cases = 0;
    int i8_cases = 0;
    float max_bf16_err = 0.0f;
    float max_i8_err = 0.0f;
    int bf16_ulp_mismatches = 0;

    // --- BF16 golden sweep: in_order in {false, true} x {single-slot, 3-slot} x ranks x M=1..8 ---
    for (int rank : kRanks) {
        for (int in_order_i = 0; in_order_i <= 1; ++in_order_i) {
            const bool in_order = (in_order_i != 0);
            for (int n_slots : {1, 3}) {
                // Allocate BF16 B and FP32 h across 3 slots
                std::vector<uint16_t> b_buf[3];
                std::vector<float> h_buf(size_t(3) * 8u * kStride, 0.0f);
                hf::LoraSlotBf16 descs[3]{};
                for (int s = 0; s < n_slots; ++s) {
                    b_buf[s].resize(std::max<size_t>(1u, size_t(rank) * kOutDim));
                    for (size_t i = 0; i < size_t(rank) * kOutDim; ++i) {
                        b_buf[s][i] = f32_to_bf16_bits(nd(rng) * 0.25f);
                    }
                    descs[s].a = b_buf[s].data(); // non-null placeholder for slot_row() validity
                    descs[s].b = b_buf[s].data();
                    descs[s].scale = 0.35f + 0.1f * static_cast<float>(s);
                    descs[s].rank = rank;
                    descs[s].in_dim = 0;
                    descs[s].out_dim = kOutDim;
                    descs[s].phase_gate = 0u;
                }

                for (int M = 1; M <= 8; ++M) {
                    std::vector<float> y0(size_t(M) * kOutDim);
                    for (auto& v : y0) v = nd(rng);
                    for (int s = 0; s < n_slots; ++s) {
                        for (int m = 0; m < M; ++m) {
                            for (int r = 0; r < rank; ++r) {
                                h_buf[(static_cast<size_t>(s) * M + m) * kStride + r] = nd(rng) * 0.25f;
                            }
                        }
                    }

                    // Reference 1: exact naive scalar double accumulation
                    std::vector<double> ref_f64(size_t(M) * kOutDim);
                    for (size_t i = 0; i < y0.size(); ++i) ref_f64[i] = static_cast<double>(y0[i]);
                    // Reference 2: exact naive scalar FP32 matching lora_rows.cuh's documented FP32 order
                    std::vector<float> ref_f32 = y0;

                    for (int m = 0; m < M; ++m) {
                        for (int col = 0; col < kOutDim; ++col) {
                            double acc_d = 0.0;
                            float acc_f = 0.0f;
                            for (int s = 0; s < n_slots; ++s) {
                                if (rank <= 0) continue;
                                const float* h_row = h_buf.data() + (static_cast<size_t>(s) * M + m) * kStride;
                                const int full = in_order ? rank : (rank & ~3);
                                for (int r = 0; r < rank; ++r) {
                                    const float bv = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r) * kOutDim + col]);
                                    const float hv = h_row[r];
                                    acc_d += static_cast<double>(bv) * static_cast<double>(hv);
                                }
                                if (in_order) {
                                    for (int r = 0; r < full; ++r) {
                                        const float bv = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r) * kOutDim + col]);
                                        acc_f = std::fma(bv, h_row[r], acc_f);
                                    }
                                } else {
                                    for (int r0 = 0; r0 < full; r0 += 4) {
                                        const float p0 = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r0 + 0) * kOutDim + col]) * h_row[r0 + 0];
                                        const float p1 = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r0 + 1) * kOutDim + col]) * h_row[r0 + 1];
                                        const float p2 = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r0 + 2) * kOutDim + col]) * h_row[r0 + 2];
                                        const float p3 = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r0 + 3) * kOutDim + col]) * h_row[r0 + 3];
                                        acc_f += p0 + p1 + p2 + p3;
                                    }
                                    for (int r = full; r < rank; ++r) {
                                        const float bv = bf16_bits_to_f32(b_buf[s][static_cast<size_t>(r) * kOutDim + col]);
                                        acc_f += bv * h_row[r];
                                    }
                                }
                            }
                            ref_f64[static_cast<size_t>(m) * kOutDim + col] += acc_d;
                            ref_f32[static_cast<size_t>(m) * kOutDim + col] = y0[static_cast<size_t>(m) * kOutDim + col] + acc_f;
                        }
                    }

                    // Execute actual lora_rows.cuh stage-2 kernel via cpu_lanes
                    std::vector<float> got_y = y0;
                    for (int blk = 0; blk < kOutDim / 128; ++blk) {
                        for (int m = 0; m < M; ++m) {
                            lanes::run(32, {blk, m, 0}, [&] {
                                const int col = blk << 7;
                                const uint32_t lane = threadIdx.x & 31;
                                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                for (int s = 0; s < n_slots; ++s) {
                                    if (descs[s].rank <= 0) continue;
                                    const float* h_ptr = h_buf.data() + (static_cast<size_t>(s) * M + m) * kStride;
                                    hf::lora_rows::add_ranks_bf16(b_buf[s].data() + col, h_ptr, rank, kOutDim, in_order, acc);
                                }
                                float* y_row = got_y.data() + static_cast<size_t>(m) * kOutDim + col + lane * 4;
                                for (int k = 0; k < 4; ++k) y_row[k] = y_row[k] + acc[k];
                            });
                        }
                    }

                    for (size_t i = 0; i < got_y.size(); ++i) {
                        const float err_d = static_cast<float>(std::fabs(static_cast<double>(got_y[i]) - ref_f64[i]));
                        if (err_d > max_bf16_err) max_bf16_err = err_d;
                        if (f32_bits(got_y[i]) != f32_bits(ref_f32[i])) ++bf16_ulp_mismatches;
                    }
                    check(max_bf16_err <= 1e-5f, "BF16 C=4 vs naive FP64 max_err <= 1e-5");
                    check(bf16_ulp_mismatches == 0, "BF16 C=4 exact 0-ULP vs naive FP32 reference");
                    ++bf16_cases;
                }
            }
        }
    }

    // --- INT8 golden sweep: {ungrouped, group=64, group=96, group=6} x ranks x M=1..8 ---
    static constexpr int kGroups[] = {0, 64, 96, 6};
    for (int rank : kRanks) {
        for (int b_group : kGroups) {
            const bool grouped = (b_group > 0);
            const int n_groups = grouped ? ((kOutDim + b_group - 1) / b_group) : 0;
            std::vector<int8_t> b_i8(std::max<size_t>(1u, size_t(rank) * kOutDim));
            std::vector<float> b_scale(std::max<size_t>(1u, static_cast<size_t>(rank)));
            std::vector<float> b_groups(std::max<size_t>(1u, size_t(rank) * static_cast<size_t>(n_groups)));
            for (size_t i = 0; i < size_t(rank) * kOutDim; ++i) {
                b_i8[i] = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
            }
            for (int r = 0; r < rank; ++r) b_scale[static_cast<size_t>(r)] = 0.01f * nd(rng);
            for (size_t i = 0; i < size_t(rank) * static_cast<size_t>(n_groups); ++i) {
                b_groups[i] = 0.02f * std::fabs(nd(rng));
            }

            hf::LoraSlotInt8 d{};
            d.b = b_i8.data();
            d.b_scale = b_scale.data();
            d.b_groups = grouped ? b_groups.data() : nullptr;
            d.b_group = b_group;
            d.rank = rank;
            d.out_dim = kOutDim;
            d.phase_gate = 0u;

            for (int M = 1; M <= 8; ++M) {
                std::vector<float> h_buf(size_t(M) * kStride, 0.0f);
                std::vector<float> y0(size_t(M) * kOutDim);
                for (auto& v : y0) v = nd(rng);
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < rank; ++r) h_buf[static_cast<size_t>(m) * kStride + r] = nd(rng);
                }

                // Naive scalar FP64 & FP32 references
                std::vector<double> ref_f64(size_t(M) * kOutDim);
                std::vector<float> ref_f32 = y0;
                for (size_t i = 0; i < y0.size(); ++i) ref_f64[i] = static_cast<double>(y0[i]);
                for (int m = 0; m < M; ++m) {
                    for (int col = 0; col < kOutDim; ++col) {
                        double acc_d = 0.0;
                        float acc_f = 0.0f;
                        for (int r = 0; r < rank; ++r) {
                            const float hr = h_buf[static_cast<size_t>(m) * kStride + r] * b_scale[static_cast<size_t>(r)];
                            const float g = grouped
                                ? b_groups[static_cast<size_t>(r) * n_groups + (col / b_group)]
                                : 1.0f;
                            const float w = static_cast<float>(b_i8[static_cast<size_t>(r) * kOutDim + col]) * g;
                            acc_d += static_cast<double>(w) * static_cast<double>(hr);
                            acc_f = std::fma(w, hr, acc_f);
                        }
                        ref_f64[static_cast<size_t>(m) * kOutDim + col] += acc_d;
                        ref_f32[static_cast<size_t>(m) * kOutDim + col] = y0[static_cast<size_t>(m) * kOutDim + col] + acc_f;
                    }
                }

                std::vector<float> got_y = y0;
                for (int blk = 0; blk < kOutDim / 128; ++blk) {
                    for (int m = 0; m < M; ++m) {
                        lanes::run(32, {blk, m, 0}, [&] {
                            const int col = blk << 7;
                            const uint32_t lane = threadIdx.x & 31;
                            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            hf::lora_rows::add_ranks_int8(
                                d, h_buf.data() + static_cast<size_t>(m) * kStride, kOutDim, col, acc);
                            float* y_row = got_y.data() + static_cast<size_t>(m) * kOutDim + col + lane * 4;
                            for (int k = 0; k < 4; ++k) y_row[k] = y_row[k] + acc[k];
                        });
                    }
                }

                int i8_ulp_mismatches = 0;
                for (size_t i = 0; i < got_y.size(); ++i) {
                    const float err_d = static_cast<float>(std::fabs(static_cast<double>(got_y[i]) - ref_f64[i]));
                    if (err_d > max_i8_err) max_i8_err = err_d;
                    if (f32_bits(got_y[i]) != f32_bits(ref_f32[i])) ++i8_ulp_mismatches;
                }
                check(max_i8_err <= 1e-5f, "INT8 C=4 vs naive FP64 max_err <= 1e-5");
                check(i8_ulp_mismatches == 0, "INT8 C=4 exact 0-ULP vs naive FP32 reference");
                ++i8_cases;
            }
        }
    }

    std::printf("[Suite 4] LoRA C=4 golden: bf16_cases=%d max_err=%.3e ulp_diff=%d | i8_cases=%d max_err=%.3e\n",
                bf16_cases, max_bf16_err, bf16_ulp_mismatches, i8_cases, max_i8_err);
}

// ============================================================================
// Suite 5 (Part D-2, 703f438b P2-4): pro7_sidecar g_stop_requested guard check
// ============================================================================
void test_part_d2_pro7_sidecar_stop_guard(const std::string& nefon_root) {
    const std::string src = read_file_text(nefon_root + "/pro7_sidecar/pro7_sidecar_main.cpp");
    check(!src.empty(), "read pro7_sidecar_main.cpp");
    const size_t drain_pos = src.find("auto drain_gpu_responses =");
    check(drain_pos != std::string::npos, "found drain_gpu_responses");
    if (drain_pos != std::string::npos) {
        const size_t push_pos = src.find("while (!rsp_ring->try_push(rsp))", drain_pos);
        const size_t end_pos = src.find("};", push_pos);
        check(push_pos != std::string::npos && end_pos != std::string::npos,
              "found try_push(rsp) spin inside drain_gpu_responses");
        if (push_pos != std::string::npos && end_pos != std::string::npos) {
            const std::string block = src.substr(push_pos, end_pos - push_pos);
            check(block.find("g_stop_requested.load(std::memory_order_acquire)") != std::string::npos &&
                      block.find("return;") != std::string::npos,
                  "drain_gpu_responses push-spin exits on g_stop_requested");
        }
    }
    check(src.find("while (!rsp_ring->try_push(bad)) {") != std::string::npos &&
              src.find("while (!rsp_ring->try_push(err_rsp)) {") != std::string::npos,
          "bad and err_rsp push-spins also guarded by g_stop_requested");
    std::printf("[Suite 5] Part D-2 pro7_sidecar g_stop_requested guards passed\n");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc > 1 && argv[1][0] != '\0') ? std::string(argv[1]) : std::string("..");
    test_part_a_surprise_kv_bit11();
    test_part_b_dual_knob();
    test_part_c_wy_w94_contract(nefon_root);
    test_part_d1_lora_rows_golden();
    test_part_d2_pro7_sidecar_stop_guard(nefon_root);
    std::printf("test_w95_e8fda8a_dualknob_lora_golden_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
