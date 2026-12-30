// Pure CPU/ASan/UBSan verification suite for Wave-96 Zoom-Out P0 fixes:
//   1. Settings registry: 6 new flags registered, 0 duplicates, all default "0", slab max 256
//   2. NEFON_HOT_PLUS_MFLASH_SLAB: decouples HOT_VRAM_TOKENS>=262K from NEFON_IDX_VRAM_SLAB_MIB
//   3. NEFON_CPU_GATHER_PHYSICAL_CORES: Zen4 32T dual-CCD physical core topology (0 SMT collisions)
//   4. NEFON_V4_PAIR_MALL_CACHE=2 + NEFON_W96_MALL_COLOR_OPT: b1_shexp slc bypass & <=96 MiB budget
//   5. NEFON_SPECDEPTH_EXACT_ENTROPY: OnlineSoftmaxEntropyState accuracy vs FP64 (<1e-5) + routing
//   6. NEFON_BELLMAN_SPEC_CHAIN: break-even survival S_k* on 335K & 377K regimes + fail-closed fallback
//   7. NEFON_V4_MACRO_R2_TOPK_REUSE: VerifyMacroR2GraphKey + post-spill gating predicate

#include "evict_planner.hpp"
#include "nemochonk_pageable_gather.hpp"
#include "nemochonk_specdepth_policy.hpp"
#include "settings_registry.hpp"
#include "v4_macro_r2_w91_policy.hpp"
#include "v4_pair_mall_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w78_t3b {
#include "w78_t3b_policy_block.inc"
} // namespace w78_t3b
} // namespace nemochonk
} // namespace hf

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    auto find_spec = [&](const char* name) -> const hf::settings::Spec* {
        for (const auto& s : specs) {
            if (std::string(s.name) == name) return &s;
        }
        return nullptr;
    };
    std::set<std::string> seen;
    for (const auto& s : specs) {
        const auto [it, inserted] = seen.insert(std::string(s.name));
        (void)it;
        if (!inserted) {
            std::fprintf(stderr, "[FAIL] duplicate setting in registry: %s\n", s.name);
            ++g_failures;
        }
        ++g_checks;
    }

    const char* new_flags[] = {
        "NEFON_HOT_PLUS_MFLASH_SLAB",
        "NEFON_CPU_GATHER_PHYSICAL_CORES",
        "NEFON_W96_MALL_COLOR_OPT",
        "NEFON_SPECDEPTH_EXACT_ENTROPY",
        "NEFON_BELLMAN_SPEC_CHAIN",
        "NEFON_V4_MACRO_R2_TOPK_REUSE",
    };
    for (const char* name : new_flags) {
        const auto* spec = find_spec(name);
        check(spec != nullptr, "new Wave-96 flag must exist in settings_registry");
        if (spec != nullptr) {
            check(std::string(spec->default_value) == "0",
                  "new Wave-96 flag must default to \"0\"");
            check(spec->type == hf::settings::Type::Bool,
                  "new Wave-96 flag must be Bool");
        }
    }

    const auto* slab_spec = find_spec("NEFON_IDX_VRAM_SLAB_MIB");
    check(slab_spec != nullptr, "NEFON_IDX_VRAM_SLAB_MIB must exist");
    if (slab_spec != nullptr) {
        check(slab_spec->max_value >= 135.0 && slab_spec->max_value == 256.0,
              "NEFON_IDX_VRAM_SLAB_MIB max_value must allow 132..256 MiB");
        check(std::string(slab_spec->default_value) == "72",
              "NEFON_IDX_VRAM_SLAB_MIB default must remain \"72\"");
    }

    const auto* mall_spec = find_spec("NEFON_V4_PAIR_MALL_CACHE");
    check(mall_spec != nullptr, "NEFON_V4_PAIR_MALL_CACHE must exist");
    if (mall_spec != nullptr) {
        check(mall_spec->type == hf::settings::Type::Int &&
              mall_spec->min_value == 0.0 && mall_spec->max_value == 2.0,
              "NEFON_V4_PAIR_MALL_CACHE must be Int [0, 2]");
        check(std::string(mall_spec->default_value) == "0",
              "NEFON_V4_PAIR_MALL_CACHE default must remain \"0\"");
    }
}

void test_hot_plus_mflash_slab() {
    namespace w78 = hf::nemochonk::w78_t3b;

    // Default OFF: exact legacy auto-disable at hot >= 524,288.
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, nullptr, nullptr, false, false) == 0,
          "legacy auto-disable must remain 0 when HOT_PLUS_MFLASH_SLAB=0");
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, "200", nullptr, true, false) == 128,
          "legacy clamp must remain 128 when HOT_PLUS_MFLASH_SLAB=0");
    check(w78::compute_hot_plus_mflash_slab_reserve_bytes(false, 524288, nullptr, nullptr, true, 72ULL) == 0ULL,
          "arena reserve must be 0 when HOT_PLUS_MFLASH_SLAB=0");

    // Enabled: HOT=393K..524K coexists with 132+ MiB mFlashKV-GPU + Box64 slab.
    check(w78::resolve_vram_idx_slab_mib_with_sid64(393216, nullptr, nullptr, true, true) == 132,
          "HOT_PLUS_MFLASH_SLAB=1 default slab must be 132 MiB at 393K");
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, nullptr, nullptr, true, true) == 132,
          "HOT_PLUS_MFLASH_SLAB=1 default slab must be 132 MiB at 524K");
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, "132", nullptr, true, true) == 132,
          "HOT_PLUS_MFLASH_SLAB=1 must accept explicit 132 MiB without clamping to 128");
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, "135", nullptr, true, true) == 135,
          "HOT_PLUS_MFLASH_SLAB=1 must accept explicit 135 MiB (15 x 9 MiB exact)");
    check(w78::resolve_vram_idx_slab_mib_with_sid64(524288, "512", nullptr, true, true) == 256,
          "HOT_PLUS_MFLASH_SLAB=1 must clamp upper bound at 256 MiB");

    const size_t align9m = 131072ULL * 72ULL; // 9 MiB
    const size_t res132 = w78::compute_hot_plus_mflash_slab_reserve_bytes(
        true, 524288, "132", nullptr, true, 72ULL);
    check(res132 == 14ULL * align9m,
          "132 MiB reserve must align down to 14 x 9 MiB = 126 MiB");
    const size_t res135 = w78::compute_hot_plus_mflash_slab_reserve_bytes(
        true, 524288, "135", nullptr, true, 72ULL);
    check(res135 == 15ULL * align9m,
          "135 MiB reserve must match 15 x 9 MiB = 135 MiB exactly");
    check(res132 > (66ULL << 20),
          "126 MiB aligned slab must hold 62.75 MiB mFlashKV-GPU with >60 MiB remainder");
}

void test_zen4_dual_ccd_topology() {
    namespace pg = hf::nemochonk::pageable_gather::topology;

    // Build exact Zen4 32T 7950X3D topology:
    //   CCD0 (l3_id=0): physical cores 0..7   -> logical siblings (c, c+16)
    //   CCD1 (l3_id=8): physical cores 8..15  -> logical siblings (c, c+16)
    std::vector<pg::CpuTopologyEntry> zen4;
    auto core_of_cpu = [](int cpu) noexcept { return cpu % 16; };
    auto ccd_of_core = [](int core) noexcept { return (core < 8) ? 0 : 8; };
    for (int cpu = 0; cpu < 32; ++cpu) {
        const int core = core_of_cpu(cpu);
        zen4.push_back(pg::CpuTopologyEntry{cpu, 0, core, ccd_of_core(core)});
    }

    // Confirm legacy mode reproduces the exact 4 SMT sibling collisions on 8 threads.
    std::set<int> legacy_cores;
    for (std::size_t tid = 0; tid < 8; ++tid) {
        const int cpu = pg::resolve_gather_target_cpu(tid, 8, /*spread_ccds=*/true, false, {}, 32u);
        legacy_cores.insert(core_of_cpu(cpu));
    }
    check(legacy_cores.size() == 4u,
          "legacy WSL2 (tid*4)%32 must reproduce 4 physical cores (4 SMT collisions) on Zen4 32T");

    const std::vector<int> order = pg::build_physical_dual_ccd_order(zen4, /*reserve_cpu0=*/true);
    check(order.size() == 15u, "Zen4 32T order reserving CPU 0 must have 15 physical cores");

    // Verify 0 SMT sibling collisions & balanced CCD0/CCD1 spread across worker counts.
    for (std::size_t n_threads : {std::size_t(2), std::size_t(4), std::size_t(8), std::size_t(14), std::size_t(15)}) {
        std::set<int> seen_cores;
        int ccd0 = 0;
        int ccd1 = 0;
        for (std::size_t tid = 1; tid <= n_threads; ++tid) {
            const int cpu = pg::resolve_gather_target_cpu(
                tid, n_threads + 1, /*spread_ccds=*/false, /*physical_cores_mode=*/true, order, 32u);
            check(cpu != 0, "worker must never pin onto reserved CPU 0");
            const int core = core_of_cpu(cpu);
            check(seen_cores.insert(core).second,
                  "physical dual-CCD affinity must have 0 SMT sibling collisions");
            if (ccd_of_core(core) == 0) ++ccd0;
            else ++ccd1;
        }
        check(ccd0 >= 1 && ccd1 >= 1, "workers must spread across both CCD0 and CCD1");
        if (n_threads == 8u) {
            check(ccd0 == 4 && ccd1 == 4, "8 workers must split 4/4 across CCD0 and CCD1");
        }
        if (n_threads == 14u) {
            std::set<int> expected14 = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15};
            std::set<int> actual14;
            for (std::size_t tid = 1; tid <= 14; ++tid) {
                actual14.insert(pg::resolve_gather_target_cpu(tid, 15, false, true, order, 32u));
            }
            check(actual14 == expected14,
                  "14 workers on Zen4 32T must map to exact {1..6, 8..15}");
        }
    }

    // Fallback order must match built order identically.
    check(pg::zen4_32t_fallback_order() == order,
          "Zen4 32T deterministic fallback must match topology-derived order");
    check(pg::parse_cpu_list_first("8-15,24-31") == 8 && pg::parse_cpu_list_first("0-7,16-23") == 0,
          "parse_cpu_list_first must parse Linux L3 shared_cpu_list");

    // Live host sysfs sanity check (never fails on non-32T hosts).
    const auto live_order = pg::detect_physical_dual_ccd_order();
    check(!live_order.empty(), "detect_physical_dual_ccd_order must return non-empty order on Linux");
    std::set<int> live_uniq(live_order.begin(), live_order.end());
    check(live_uniq.size() == live_order.size(), "live detected core order must have no duplicates");
}

void test_v4_pair_mall_coloring() {
    namespace mall = hf::v4_pair_mall;

    // Mode 0: legacy (-1 everywhere).
    const auto p0 = mall::resolve_v4_pair_mall_policy(
        0, 1, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, true);
    check(p0 == mall::V4PairMallNtPolicy::legacy(), "mode=0 must stay legacy even if w96=true");

    // Mode 2, w96=false: exact 0/0/1 with shexp cached on m=1,2.
    const auto p2_old_m1 = mall::resolve_v4_pair_mall_policy(
        2, 1, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, false);
    const auto p2_old_m3 = mall::resolve_v4_pair_mall_policy(
        2, 3, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, false);
    check(p2_old_m1.dense == 0 && p2_old_m1.shexp == 0 && p2_old_m1.routed_moe_experts == -1,
          "mode=2 w96=false m=1 must cache dense and shexp");
    check(p2_old_m3.dense == 1 && p2_old_m3.shexp == 1 && p2_old_m3.routed_moe_experts == -1,
          "mode=2 w96=false m=3 must NT-bypass dense and shexp");

    // Mode 2, w96=true: m=1,2 keep dense/bridge/gate cached, force b1_shexp (15 MiB) to slc (1);
    // m=3 NT-bypasses ALL pair weights (1); 512E routed MoE stays -1.
    const auto p2_w96_m1 = mall::resolve_v4_pair_mall_policy(
        2, 1, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, true);
    const auto p2_w96_m2 = mall::resolve_v4_pair_mall_policy(
        2, 2, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, true);
    const auto p2_w96_m3 = mall::resolve_v4_pair_mall_policy(
        2, 3, 3, 4, mall::V4PairFfnMode::SharedOnly, true, true, true, true);
    check(p2_w96_m1.dense == 0 && p2_w96_m1.routed_bridge == 0 && p2_w96_m1.gate == 0 &&
          p2_w96_m1.shexp == 1 && p2_w96_m1.routed_moe_experts == -1,
          "mode=2 w96=true m=1 must cache pair weights while forcing b1_shexp to slc");
    check(p2_w96_m2.dense == 0 && p2_w96_m2.shexp == 1 && p2_w96_m2.routed_moe_experts == -1,
          "mode=2 w96=true m=2 must keep dense cached and b1_shexp slc");
    check(p2_w96_m3.dense == 1 && p2_w96_m3.routed_bridge == 1 && p2_w96_m3.gate == 1 &&
          p2_w96_m3.shexp == 1 && p2_w96_m3.routed_moe_experts == -1,
          "mode=2 w96=true m=3 must NT-bypass all pair weights");

    // Footprint check: excluding b1_shexp saves exact 15,757,320 B (15.027 MiB).
    const auto fp_old = mall::compute_v4_pair_mall_footprint(
        mall::V4PairFfnMode::SharedOnly, false, true, true, mall::kCoreV7PairWeights, false);
    const auto fp_w96 = mall::compute_v4_pair_mall_footprint(
        mall::V4PairFfnMode::SharedOnly, false, true, true, mall::kCoreV7PairWeights, true);
    check(fp_old.m1_cached_bytes - fp_w96.m1_cached_bytes == mall::kCoreV7PairWeights.b1_shexp_w1_w2,
          "w96 footprint must drop by exact b1_shexp_w1_w2 bytes");
    constexpr size_t kMtpDh20kBytes = 47710208ULL; // 45.5 MiB
    check(fp_w96.m1_cached_bytes + kMtpDh20kBytes <= mall::kMallBytes,
          "w96 SharedOnly cached pair + 45.5 MiB MTP+DH20K must fit <= 96 MiB MALL");
}

double ref_shannon_entropy_f64(const std::vector<float>& logits) {
    double m = -1e300;
    for (float z : logits) {
        if (std::isfinite(z) && static_cast<double>(z) > m) m = static_cast<double>(z);
    }
    if (m <= -1e299) return 0.0;
    double sum_e = 0.0;
    for (float z : logits) {
        if (std::isfinite(z)) sum_e += std::exp(static_cast<double>(z) - m);
    }
    if (!(sum_e > 0.0)) return 0.0;
    double h = 0.0;
    for (float z : logits) {
        if (!std::isfinite(z)) continue;
        const double p = std::exp(static_cast<double>(z) - m) / sum_e;
        if (p > 0.0) h -= p * std::log(p);
    }
    return std::max(0.0, h);
}

void test_exact_entropy_and_specdepth_routing() {
    namespace sd = hf::nemochonk::specdepth;

    // 1. One-hot sharp distribution -> H = 0.
    {
        sd::OnlineSoftmaxEntropyState st;
        std::vector<float> z(1024, -100.0f);
        z[42] = 50.0f;
        for (float v : z) st.update(v);
        const double ref = ref_shannon_entropy_f64(z);
        check(std::fabs(static_cast<double>(st.finalize_entropy_nats()) - ref) < 1e-5,
              "one-hot entropy must match FP64 within 1e-5");
    }

    // 2. 50/50 hard fork -> exact H = ln(2) = 0.693147.
    {
        sd::OnlineSoftmaxEntropyState st;
        std::vector<float> z(1024, -100.0f);
        z[0] = 3.0f;
        z[1] = 3.0f;
        for (float v : z) st.update(v);
        const double ref = ref_shannon_entropy_f64(z);
        check(std::fabs(ref - std::log(2.0)) < 1e-9, "FP64 50/50 fork must equal ln(2)");
        check(std::fabs(static_cast<double>(st.finalize_entropy_nats()) - ref) < 1e-5,
              "50/50 fork exact entropy must match ln(2) within 1e-5");
    }

    // 3. 8-way flat fork -> exact H = ln(8) = 2.07944 > h_hard (1.9491).
    {
        sd::OnlineSoftmaxEntropyState st;
        std::vector<float> z(20000, -100.0f);
        for (int i = 0; i < 8; ++i) z[i] = 5.0f;
        for (float v : z) st.update(v);
        const double ref = ref_shannon_entropy_f64(z);
        check(std::fabs(static_cast<double>(st.finalize_entropy_nats()) - ref) < 1e-5,
              "8-way flat fork entropy must match FP64 within 1e-5");
        check(st.finalize_entropy_nats() > 1.949146f,
              "8-way flat fork entropy must exceed h_hard_nats (1.949146)");
    }

    // 4. Skewed fork (p1=0.50 + 50% flat across 50 tokens):
    //    H_min(0.50) = 0.6931 misroutes Easy_1x1_M4, while exact H = 2.649 > h_hard routes Hard_3x2!
    {
        std::vector<float> z(20000, -100.0f);
        z[0] = 0.0f;
        const float tail_z = -std::log(50.0f);
        for (int i = 1; i <= 50; ++i) z[i] = tail_z;
        sd::OnlineSoftmaxEntropyState p0, p1;
        for (size_t i = 0; i < 10000; ++i) p0.update(z[i]);
        for (size_t i = 10000; i < z.size(); ++i) p1.update(z[i]);
        p0.merge(p1.m_run, p1.s_run, p1.sz_run);
        const double ref = ref_shannon_entropy_f64(z);
        const float exact_h = p0.finalize_entropy_nats();
        check(std::fabs(static_cast<double>(exact_h) - ref) < 1e-5,
              "skewed fork multi-partition entropy must match FP64 within 1e-5");

        sd::SpecDepthPolicy pol{};
        pol.loaded = true;
        pol.enabled = true;
        pol.macro_r2_available = true;
        float probs[3] = {0.50f, 0.90f, 0.90f};
        float exact_arr[3] = {0.20f, exact_h, 0.20f};

        sd::SpecDepthInput in_legacy{};
        in_legacy.dk = 3;
        in_legacy.p1 = probs;
        in_legacy.p1_count = 3;
        in_legacy.mtp_draft_source = true;
        const auto d_legacy = sd::decide_specdepth_round(pol, in_legacy);
        check(d_legacy.route == sd::SpecDepthRoute::Easy_1x1_M4,
              "legacy H_min(0.50) misroutes skewed fork to Easy_1x1_M4");

        // With exact_h wired at draft step 1, SpecDepth correctly escalates to Hard_3x2_M4!
        sd::SpecDepthInput in_exact = in_legacy;
        in_exact.exact_h = exact_arr;
        in_exact.exact_h_count = 3;
        const auto d_exact = sd::decide_specdepth_round(pol, in_exact);
        check(d_exact.route == sd::SpecDepthRoute::Hard_3x2_M4 && d_exact.r_macro_override == 2,
              "exact H_DH20K must escalate skewed multi-way fork to Hard_3x2_M4");
    }

    // 5. Extreme logit range + 20,000-vocab random 8-partition merge (< 1e-5 vs FP64).
    {
        std::mt19937 rng(96042u);
        std::normal_distribution<float> dist(0.0f, 2.5f);
        double max_abs = 0.0;
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<float> z(20000);
            const float shift = (trial == 0) ? 500.0f : ((trial == 1) ? -500.0f : 0.0f);
            for (auto& v : z) v = dist(rng) + shift;
            sd::OnlineSoftmaxEntropyState merged;
            for (int p = 0; p < 8; ++p) {
                sd::OnlineSoftmaxEntropyState part;
                const size_t lo = static_cast<size_t>(p) * 2500u;
                const size_t hi = lo + 2500u;
                for (size_t i = lo; i < hi; ++i) part.update(z[i]);
                merged.merge(part.m_run, part.s_run, part.sz_run);
            }
            const double ref = ref_shannon_entropy_f64(z);
            const double got = static_cast<double>(merged.finalize_entropy_nats());
            max_abs = std::max(max_abs, std::fabs(got - ref));
        }
        check(max_abs < 1e-5,
              "20K-vocab 8-partition OnlineSoftmaxEntropyState max_abs must be < 1e-5 vs FP64");
    }
}

void test_bellman_spec_chain() {
    hf::CostBasedDraftPlanner planner;
    planner.reset_all();
    planner.set_hot_tier_max_tokens(393216);

    // OFF -> legacy fallback.
    const auto off = planner.compute_bellman_spec_chain(false, 0.35f, 0.45f);
    check(!off.active && off.chain1 == 0.35f && off.chain2 == 0.45f,
          "Bellman spec_chain OFF must return legacy (0.35, 0.45)");

    // Insufficient observations -> fail-closed fallback.
    planner.set_cost_class(335000, 0, false);
    planner.verify_cost_ms[1] = 16.90f;
    planner.verify_obs[1] = 2u; // < 4
    planner.verify_cost_ms[3] = 17.00f;
    planner.verify_obs[3] = 10u;
    const auto insuf = planner.compute_bellman_spec_chain(true, 0.35f, 0.45f);
    check(!insuf.active && insuf.chain1 == 0.35f && insuf.chain2 == 0.45f,
          "Bellman spec_chain must fail-closed when obs < min_obs");

    // 335K Hot-VRAM Base (16.90 -> 17.00 ms, delta=0.05/tok, T_draft=0.17 ms -> clamped 0.015).
    planner.verify_cost_ms[1] = 16.90f;
    planner.verify_obs[1] = 10u;
    planner.verify_cost_ms[2] = 16.95f;
    planner.verify_obs[2] = 0u; // test linear interpolation fallback from M=2 & M=4
    planner.verify_cost_ms[3] = 17.00f;
    planner.verify_obs[3] = 10u;
    const auto r335 = planner.compute_bellman_spec_chain(true, 0.35f, 0.45f, 4u, 0.17f);
    check(r335.active, "335K Bellman spec_chain must activate once M=2 & M=4 are warm");
    check(std::fabs(r335.s1_star - 0.015f) < 1e-6f && std::fabs(r335.s2_star - 0.015f) < 1e-6f,
          "335K (16.90->17.00 ms) must clamp S_1*, S_2* to 0.015");

    // 377K Spilled V4 c2 (4.2% total step delta: 25.97 -> 27.07 ms, T_draft=0.60 ms).
    planner.set_cost_class(377000, 1, false);
    planner.verify_cost_ms[1] = 25.97f;
    planner.verify_obs[1] = 64u;
    planner.verify_cost_ms[2] = 26.52f;
    planner.verify_obs[2] = 20u;
    planner.verify_cost_ms[3] = 27.07f;
    planner.verify_obs[3] = 21u;
    const auto r377_c2 = planner.compute_bellman_spec_chain(true, 0.35f, 0.45f, 4u, 0.60f);
    const float exp_c2_s1 = (26.52f - 25.97f) / (25.97f + 0.60f);
    const float exp_c2_s2 = (27.07f - 26.52f) / (26.52f + 0.60f);
    check(r377_c2.active &&
          std::fabs(r377_c2.s1_star - exp_c2_s1) < 1e-5f &&
          std::fabs(r377_c2.s2_star - exp_c2_s2) < 1e-5f &&
          r377_c2.s1_star < 0.05f,
          "377K c2 (4.2% delta) must yield exact ~0.0207 break-even survival");

    // 377K Spilled V4 c0 (18.0% total step delta: 24.04 -> 28.37 ms, T_draft=0.62 ms).
    planner.verify_cost_ms[1] = 24.04f;
    planner.verify_cost_ms[2] = 26.205f;
    planner.verify_cost_ms[3] = 28.37f;
    const auto r377_c0 = planner.compute_bellman_spec_chain(true, 0.35f, 0.45f, 4u, 0.62f);
    const float exp_c0_s1 = (26.205f - 24.04f) / (24.04f + 0.62f);
    check(r377_c0.active &&
          std::fabs(r377_c0.s1_star - exp_c0_s1) < 1e-5f &&
          r377_c0.s1_star > 0.08f && r377_c0.s1_star < 0.10f,
          "377K c0 (18% delta) must yield exact ~0.0878 break-even survival");

    // Upper clamp at 0.45.
    planner.verify_cost_ms[1] = 5.0f;
    planner.verify_cost_ms[2] = 15.0f;
    planner.verify_cost_ms[3] = 25.0f;
    const auto r_hi = planner.compute_bellman_spec_chain(true, 0.35f, 0.45f, 4u, 0.20f);
    check(r_hi.active && std::fabs(r_hi.s1_star - 0.45f) < 1e-6f,
          "extreme step delta must clamp S_1* to 0.45");

    // Quantization bounds.
    check(std::fabs(hf::CostBasedDraftPlanner::quantize_bellman_threshold(0.0878f, 0.01f) - 0.09f) < 1e-6f,
          "quantize_bellman_threshold must round to 0.01 grid");
    check(std::fabs(hf::CostBasedDraftPlanner::quantize_bellman_threshold(0.001f, 0.01f) - 0.015f) < 1e-6f,
          "quantize_bellman_threshold must enforce 0.015 lower clamp");
}

void test_macro_r2_topk_reuse() {
    namespace mr2 = hf::v4_macro_r2_w91;

    mr2::VerifyMacroR2GraphKey k0{};
    mr2::VerifyMacroR2GraphKey k1{};
    check(k0 == k1, "identical VerifyMacroR2GraphKey must compare equal");
    k1.macro_r2_topk_reuse = true;
    check(k0 != k1, "VerifyMacroR2GraphKey must distinguish macro_r2_topk_reuse");
    k1 = k0;
    k1.macro_tau_positive = true;
    check(k0 != k1, "VerifyMacroR2GraphKey must distinguish masked combine");

    check(!mr2::should_reuse_macro_r2_topk(false, true, true, 600000, 524288, true, 4, 8),
          "macro-r2 TopK reuse must stay OFF when flag=false");
    check(!mr2::should_reuse_macro_r2_topk(true, true, true, 100000, 524288, false, 4, 8),
          "macro-r2 TopK reuse must stay OFF pre-spill when cur_pos <= hot_vram_tokens");
    check(mr2::should_reuse_macro_r2_topk(true, true, true, 524289, 524288, false, 4, 8),
          "macro-r2 TopK reuse must activate when cur_pos > hot_vram_tokens");
    check(mr2::should_reuse_macro_r2_topk(true, true, true, 400000, 524288, true, 4, 8),
          "macro-r2 TopK reuse must activate when spilled=true");
    check(!mr2::should_reuse_macro_r2_topk(true, true, true, 600000, 524288, true, 9, 8),
          "macro-r2 TopK reuse must reject M > cap_m");
    check(!mr2::should_reuse_macro_r2_topk(true, true, false, 600000, 524288, true, 4, 8),
          "macro-r2 TopK reuse must reject null buffers");
}

} // namespace

int main() {
    test_settings_registry();
    test_hot_plus_mflash_slab();
    test_zen4_dual_ccd_topology();
    test_v4_pair_mall_coloring();
    test_exact_entropy_and_specdepth_routing();
    test_bellman_spec_chain();
    test_macro_r2_topk_reuse();

    std::printf("[test_w96_p0_mall_topology_specdepth_cpu] checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
