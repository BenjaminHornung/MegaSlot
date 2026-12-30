// ============================================================================
// Wave-92 Part B: Surprise-Escalated-KV Pure-CPU ASan/UBSan Test (0% GPU)
//
// Verifies:
//   1. settings_registry.hpp: NEFON_SURPRISE_KV_POLICY_PATH (String, "").
//   2. Compile-time pin: kMetaHolaPinBit == 10, kMetaHolaPinWordMask == 0x400u ==
//      lhf::kMetaPinBit, sizeof(LanternHolaLayerStats) == 64.
//   3. Materialized load of BOTH real JSONs:
//        - surprise_kv_policy_p02_v1.json (Y1 15,298,560,000 B / 14.248 GiB,
//          dual 15,532,800,000 B / 14.466 GiB fits!)
//        - surprise_kv_policy_p05_v1.json (Y1 15,782,400,000 B / 14.699 GiB fits,
//          dual 16,368,000,000 B / 15.244 GiB FAILS CLOSED!)
//   4. Fail-closed rejections: Uniform K4V4, All K8V8, p_hi > 0.07, bad meta_l,
//      bloat > 0, non-GO verdict, bad geometry, non-pareto, failed needle gate.
//   5. Exact gdp_h3_frobenius_innovation_sq identity, SidePoolIndex guarded
//      fast-path & backward-shift erase, pad[0..5] epoch reset contract.
//   6. Robbins-Monro online quantile convergence within +/-0.005 of p_hi=0.02
//      and p_hi=0.05 on heavy-tailed LogNormal + planted needles, plus 100%
//      needle recall under 4-way CLOCK pressure with pin_cap_per_set = 2!
// ============================================================================

#include "nemochonk_lantern_hola_fas.hpp"
#include "nemochonk_surprise_kv_pool.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace lhf = hf::nemochonk::lantern_hola_fas;
namespace skv = hf::nemochonk::surprise_kv;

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

void test_registry_and_static_contracts() {
    static_assert(skv::kMetaHolaPinBit == 10u, "kMetaHolaPinBit must be 10");
    static_assert(skv::kMetaHolaPinWordMask == 0x00000400u, "kMetaHolaPinWordMask must be 0x400u");
    static_assert(skv::kMetaHolaPinWordMask == lhf::kMetaPinBit, "must match W87-T3 kMetaPinBit");
    static_assert(sizeof(lhf::LanternHolaLayerStats) == 64u, "LanternHolaLayerStats must remain 64 B");

    const auto* s_path = hf::settings::find_spec("NEFON_SURPRISE_KV_POLICY_PATH");
    check(s_path != nullptr && s_path->type == hf::settings::Type::String &&
              std::strcmp(s_path->default_value, "") == 0,
          "NEFON_SURPRISE_KV_POLICY_PATH registered as String default ''");
    check(skv::kMetaHolaPinWordMask == 0x00000400u && lhf::kMetaPinBit == 0x00000400u,
          "runtime pin mask matches 0x400u");

    // Verify 32-bit meta_l round-trip preserves hola_pin bit 10 without clobbering neighbors.
    const uint32_t m = lhf::pack_meta_lhf(12345u, 333u, 6u, 1u, 1u);
    check(skv::SidePoolIndex::has_hola_pin(m), "has_hola_pin detects bit 10 == 1");
    check((m & skv::kMetaHolaPinWordMask) == 0x00000400u, "bit 10 mask set");
    const uint32_t m0 = lhf::pack_meta_lhf(12345u, 333u, 6u, 0u, 1u);
    check(!skv::SidePoolIndex::has_hola_pin(m0), "has_hola_pin detects bit 10 == 0");
    check(lhf::meta_epoch18(m0) == 12345u && lhf::meta_step9(m0) == 333u &&
              lhf::meta_fas_q3(m0) == 6u && lhf::meta_ref(m0) == 1u,
          "clearing pin leaves all other meta_l fields untouched");
}

void test_real_policies_and_exact_hbm2_math() {
    const std::string p02_path = "/mnt/models/companions/surprise_kv_v75s/surprise_kv_policy_p02_v1.json";
    const std::string p05_path = "/mnt/models/companions/surprise_kv_v75s/surprise_kv_policy_p05_v1.json";

    skv::SurpriseKVConfig c02{}, c05{};
    skv::Hbm2BudgetReport r02{}, r05{};
    std::string err;

    // p02 Y1 residual-replacement
    check(skv::load_surprise_kv_policy_json(p02_path, c02, err, &r02, /*residual=*/true),
          "loads real p02 policy (residual mode)");
    check(r02.slots_per_layer == 120000ULL, "p02 slots/layer == 120,000");
    check(r02.base_k4v2_bytes == 14976000000ULL, "p02 base_k4v2 == 14,976,000,000 B");
    check(r02.total_bytes == 15298560000ULL, "p02 Y1 total == 15,298,560,000 B (14.248 GiB)");
    check(r02.headroom_bytes == 807567360LL, "p02 Y1 headroom == 807,567,360 B");
    check(r02.dual_storage_total_bytes == 15532800000ULL, "p02 dual == 15,532,800,000 B (14.466 GiB)");
    check(r02.fits_hbm2 && r02.dual_storage_fits_hbm2, "p02 fits BOTH Y1 and dual storage");
    check(r02.uniform_k4v4_bytes == 18048000000ULL && r02.uniform_k4v4_rejected,
          "Uniform K4V4 == 18,048,000,000 B (rejected)");
    check(r02.all_k8v8_bytes == 31104000000ULL && r02.all_k8v8_rejected,
          "All K8V8 == 31,104,000,000 B (rejected)");
    check(r02.side_pool_index_table_total_bytes == 3840000ULL, "p02 compact index == 3.84 MB");

    // p02 dual-storage mode must ACCEPT
    skv::SurpriseKVConfig c02_dual{};
    skv::Hbm2BudgetReport r02_dual{};
    check(skv::load_surprise_kv_policy_json(p02_path, c02_dual, err, &r02_dual, /*residual=*/false) &&
              r02_dual.total_bytes == 15532800000ULL && r02_dual.fits_hbm2,
          "p02 dual-storage ACCEPTED at 15,532,800,000 B (14.466 GiB)");

    // p05 Y1 residual-replacement must ACCEPT
    check(skv::load_surprise_kv_policy_json(p05_path, c05, err, &r05, /*residual=*/true),
          "loads real p05 policy (residual mode)");
    check(r05.slots_per_layer == 300000ULL, "p05 slots/layer == 300,000");
    check(r05.total_bytes == 15782400000ULL, "p05 Y1 total == 15,782,400,000 B (14.699 GiB)");
    check(r05.headroom_bytes == 323727360LL, "p05 Y1 headroom == 323,727,360 B");
    check(r05.dual_storage_total_bytes == 16368000000ULL, "p05 dual == 16,368,000,000 B (15.244 GiB)");
    check(r05.fits_hbm2 && !r05.dual_storage_fits_hbm2, "p05 fits Y1 but NOT dual storage");
    check(r05.side_pool_index_table_total_bytes == 9600000ULL, "p05 compact index == 9.60 MB");

    // p05 dual-storage mode must FAIL CLOSED!
    skv::SurpriseKVConfig c05_dual{};
    skv::Hbm2BudgetReport r05_dual{};
    check(!skv::load_surprise_kv_policy_json(p05_path, c05_dual, err, &r05_dual, /*residual=*/false) &&
              !c05_dual.enabled && r05_dual.total_bytes == 16368000000ULL && !r05_dual.fits_hbm2,
          "p05 dual-storage REJECTED (fail-closed) at 16,368,000,000 B (15.244 GiB)");

    // Direct budget validator fail-closed rejections
    {
        skv::SurpriseKVConfig k4v4{};
        k4v4.b_lo_bytes = 304ULL; k4v4.b_mid_bytes = 304ULL; k4v4.b_hi_bytes = 304ULL;
        k4v4.p_hi = 0.02;
        check(!skv::validate_hbm2_budget_fail_closed(k4v4, err), "Uniform K4V4 config rejected");
    }
    {
        skv::SurpriseKVConfig k8v8{};
        k8v8.b_lo_bytes = 576ULL; k8v8.p_hi = 0.02;
        check(!skv::validate_hbm2_budget_fail_closed(k8v8, err), "All K8V8 base rejected");
    }
    {
        skv::SurpriseKVConfig k8v8_p1{};
        k8v8_p1.p_hi = 1.0;
        check(!skv::validate_hbm2_budget_fail_closed(k8v8_p1, err), "All K8V8 p_hi=1.0 rejected");
    }
    {
        skv::SurpriseKVConfig p08{};
        p08.p_hi = 0.08;
        check(!skv::validate_hbm2_budget_fail_closed(p08, err), "p_hi=0.08 > 0.07 rejected");
    }
    {
        skv::SurpriseKVConfig p05_d{};
        p05_d.p_hi = 0.05; p05_d.residual_replacement_mode = false;
        check(!skv::validate_hbm2_budget_fail_closed(p05_d, err), "direct p05 dual-storage rejected");
    }

    // Mutated JSON fail-closed checks
    const std::string raw = read_file_text(p02_path);
    check(!raw.empty(), "read raw p02 JSON");
    auto reject_mutated = [&](const char* label, auto mutator) {
        nlohmann::json j = nlohmann::json::parse(raw);
        mutator(j);
        skv::SurpriseKVConfig out{};
        std::string e;
        const bool ok = skv::parse_surprise_kv_policy_json(j.dump(), out, e);
        check(!ok && !out.loaded && !out.enabled, label);
    };
    reject_mutated("bad schema_version", [](auto& j) { j["schema_version"] = "wrong"; });
    reject_mutated("verdict != GO", [](auto& j) { j["verdict"] = "NO_GO"; });
    reject_mutated("hola_pin.bit != 10", [](auto& j) { j["meta_l_bitfield"]["hola_pin"]["bit"] = 9; });
    reject_mutated("hola_pin.word_mask wrong", [](auto& j) { j["meta_l_bitfield"]["hola_pin"]["word_mask"] = "0x00000200"; });
    reject_mutated("base_row_stride_bloat_bytes != 0", [](auto& j) { j["hbm2_budget_proof"]["side_pool_layout"]["base_row_stride_bloat_bytes"] = 4; });
    reject_mutated("pareto_dominant == false", [](auto& j) { j["pareto_dominance_gate"]["evaluation"]["pareto_dominant"] = false; });
    reject_mutated("passes_needle_mse_gate == false", [](auto& j) { j["synthetic_needle_mse_check"]["passes_needle_mse_gate"] = false; });
    reject_mutated("wrong layer_indices", [](auto& j) { j["model_geometry"]["layer_indices"] = {1, 2, 3, 4, 5, 6, 7, 8}; });
    reject_mutated("bad payload sha256", [](auto& j) { j["policy_payload_sha256"] = "abc"; });
}

void test_innovation_index_and_pad_reset() {
    // Exact Frobenius innovation identity: beta^2 * ||err||_2^2 == sum(err * (beta * err))
    const float err_v[4] = {1.5f, -2.0f, 0.25f, 3.0f};
    const float beta = 0.75f;
    const float psi = skv::gdp_h3_frobenius_innovation_sq(beta, err_v, 4);
    const float ref = beta * beta * (2.25f + 4.0f + 0.0625f + 9.0f);
    check(std::fabs(psi - ref) < 1e-5f, "gdp_h3_frobenius_innovation_sq exact identity");
    check(skv::gdp_h3_frobenius_innovation_sq(beta, nullptr, 4) == 0.0f, "null err returns 0");

    // SidePoolIndex guarded fast-path + insert/overwrite/backward-shift erase
    skv::SidePoolIndex idx(64);
    check(idx.insert(100u, 1u) && idx.insert(200u, 2u) && idx.insert(300u, 3u), "SidePoolIndex inserts");
    check(idx.lookup(200u) == 2u, "SidePoolIndex lookup hit");
    const uint32_t m_unpin = lhf::pack_meta_lhf(1u, 0u, 0u, 0u, 1u);
    const uint32_t m_pin   = lhf::pack_meta_lhf(1u, 0u, 0u, 1u, 1u);
    check(idx.lookup_guarded(200u, m_unpin) == skv::kNoSideSlot, "guarded lookup skips when meta_l[10]==0");
    check(idx.lookup_guarded(200u, m_pin) == 2u, "guarded lookup hits when meta_l[10]==1");
    check(idx.insert(200u, 9u) && idx.lookup(200u) == 9u && idx.size() == 3u, "overwrite updates slot");
    check(idx.erase(200u) && idx.lookup(200u) == skv::kNoSideSlot && idx.lookup(300u) == 3u, "erase keeps chain valid");
    check(!idx.insert(skv::kNoSideSlot, 1u), "sentinel row_idx rejected");

    // Stress insert/erase cycles checking zero lost entries
    skv::SidePoolIndex sidx(128);
    for (uint32_t i = 0; i < 128; ++i) check(sidx.insert(i * 17u + 3u, i), "stress insert");
    for (uint32_t i = 0; i < 128; i += 2) check(sidx.erase(i * 17u + 3u), "stress erase even");
    for (uint32_t i = 1; i < 128; i += 2) check(sidx.lookup(i * 17u + 3u) == i, "stress odd intact");
    check(sidx.size() == 64u, "stress remaining count == 64");

    // LanternHolaLayerStats::pad[0..5] config preservation across epoch reset
    lhf::LanternHolaLayerStats st{};
    check(!skv::rm_quantile_enabled(st), "default zeroed stats keep W87-T3 Welford (RM OFF)");
    skv::rm_set_config(st, 0.05f, 0.02f);
    check(skv::rm_quantile_enabled(st), "rm_set_config arms RM quantile controller");
    (void)skv::rm_quantile_observe_and_classify(st, 1.5f, 4u, 1e-4f);
    check(skv::rm_get_obs_cnt(st) == 1u, "obs_cnt incremented");
    skv::rm_reset_epoch_state(st);
    check(skv::rm_get_obs_cnt(st) == 0u && skv::rm_get_pin_hits(st) == 0u &&
              skv::rm_get_q_tau(st) == 0.0f && skv::rm_get_q_ema_mean(st) == 0.0f,
          "epoch reset clears mutable RM state");
    check(std::fabs(skv::rm_get_q_lr(st) - 0.05f) < 1e-7f &&
              std::fabs(skv::rm_get_target_p_hi(st) - 0.02f) < 1e-7f,
          "epoch reset preserves boot q_lr and target_p_hi");
}

void run_rm_convergence_case(double target_p, double scale_mult, uint32_t seed, const char* label) {
    lhf::LanternHolaLayerStats st{};
    skv::rm_set_config(st, skv::kDefaultQuantileLr, static_cast<float>(target_p));

    std::mt19937 rng(seed);
    std::lognormal_distribution<double> bg(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    constexpr int kTotal = 40000;
    constexpr int kBurnIn = 10000;
    int pinned = 0;
    int needles_total = 0;
    int needles_pinned = 0;

    // 4-way CLOCK set simulation (512 sets, pin_cap_per_set=2)
    constexpr uint32_t kSets = 512u;
    std::vector<std::array<uint32_t, 4>> tags(kSets);
    std::vector<std::array<uint32_t, 4>> meta(kSets);
    std::vector<uint32_t> hand(kSets, 0u);
    std::vector<uint32_t> planted_pids;

    for (int t = 0; t < kTotal; ++t) {
        const bool is_planted = (t >= kBurnIn && t < kBurnIn + 400 && (t % 40 == 0));
        const float psi = static_cast<float>((is_planted ? 80.0 : bg(rng)) * scale_mult);
        const bool pin = skv::rm_quantile_observe_and_classify(st, psi, 32u, 1e-7f);
        if (t >= kBurnIn) {
            if (pin) ++pinned;
        }
        if (is_planted) {
            ++needles_total;
            if (pin) ++needles_pinned;
            const uint32_t pid = static_cast<uint32_t>(t + 1);
            planted_pids.push_back(pid);
            const uint32_t s = pid % kSets;
            bool already = false, demoted = false;
            uint32_t eff_fas = 0u, eff_pin = 0u;
            const uint32_t w = lhf::lhf_select_victim(
                tags[s].data(), meta[s].data(), hand[s], pid, 1u, static_cast<uint32_t>(t & 511),
                0u, pin ? 1u : 0u, 0u, 2u, already, eff_fas, eff_pin, demoted);
            tags[s][w] = pid;
            meta[s][w] = lhf::pack_meta_lhf(1u, static_cast<uint32_t>(t & 511), eff_fas, eff_pin, 1u);
        } else if (t >= kBurnIn && t < kBurnIn + 6000) {
            const uint32_t pid = static_cast<uint32_t>(t + 100000);
            const uint32_t s = pid % kSets;
            bool already = false, demoted = false;
            uint32_t eff_fas = 0u, eff_pin = 0u;
            const uint32_t w = lhf::lhf_select_victim(
                tags[s].data(), meta[s].data(), hand[s], pid, 1u, static_cast<uint32_t>(t & 511),
                0u, pin ? 1u : 0u, 0u, 2u, already, eff_fas, eff_pin, demoted);
            tags[s][w] = pid;
            meta[s][w] = lhf::pack_meta_lhf(1u, static_cast<uint32_t>(t & 511), eff_fas, eff_pin, 1u);
        }
    }

    const double emp_rate = static_cast<double>(pinned) / static_cast<double>(kTotal - kBurnIn);
    const double err = std::fabs(emp_rate - target_p);
    std::printf("[RM] %s target=%.3f emp=%.5f err=%.5f needles=%d/%d\n",
                label, target_p, emp_rate, err, needles_pinned, needles_total);
    check(err <= 0.005, label);
    check(needles_pinned == needles_total, "100% of planted heavy-tail needles classified as Tier-1");

    int retained = 0;
    for (uint32_t pid : planted_pids) {
        const uint32_t s = pid % kSets;
        for (int w = 0; w < 4; ++w) {
            if (tags[s][w] == pid && lhf::meta_hola_pin(meta[s][w]) == 1u) {
                ++retained;
                break;
            }
        }
    }
    check(retained == needles_total, "100% Tier-1 needle retention under 4-way CLOCK churn");
}

void test_rm_quantile_convergence() {
    run_rm_convergence_case(0.02, 1.0,   0x92B00002u, "p_hi=0.02 LogNormal 1x");
    run_rm_convergence_case(0.05, 1.0,   0x92B00005u, "p_hi=0.05 LogNormal 1x");
    run_rm_convergence_case(0.02, 0.01,  0x92B00021u, "p_hi=0.02 LogNormal 0.01x");
    run_rm_convergence_case(0.05, 100.0, 0x92B00051u, "p_hi=0.05 LogNormal 100x");
}

} // namespace

int main() {
    test_registry_and_static_contracts();
    test_real_policies_and_exact_hbm2_math();
    test_innovation_index_and_pad_reset();
    test_rm_quantile_convergence();
    std::printf("test_w92_surprise_kv_policy_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
