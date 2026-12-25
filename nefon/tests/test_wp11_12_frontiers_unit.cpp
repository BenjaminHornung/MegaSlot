// ============================================================================
// Wave-32C Lane 2: Standalone CPU Unit Test for WP#11 + WP#12 Frontiers
//   Strictly 0% GPU. Compile & run:
//     g++ -O2 -std=c++20 -Wall -Wextra -Werror -I nefon/include
//       nefon/tests/test_wp11_12_frontiers_unit.cpp -o /tmp/test_wp11_12
// ============================================================================

#include "nemochonk_wp11_12_frontiers.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace hf::nemochonk::frontiers;

namespace {

float det_val(uint32_t seed) noexcept {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f);
}

void test_wp11_litetree_budget() {
    // Concave T_verify(M) counterexample: naive greedy stops at M=1 if p_1 drops slightly,
    // while prefix argmax discovers the higher throughput at M=4.
    float t_ver[20];
    for (int i = 0; i < 20; ++i) t_ver[i] = kCoreV7VerifyMs[i];
    float reach[20] = {};
    // m=1..4: reach values where m=2 dips slightly in marginal efficiency vs m=1,
    // yet m=3..4 stay high enough to beat m=1 under sublinear MoE Coupon-Collector cost!
    reach[0] = 1.0f;
    reach[1] = 0.055f;
    reach[2] = 0.095f;
    reach[3] = 0.095f;
    for (int i = 4; i < 20; ++i) reach[i] = 0.0f;

    const auto d = select_dfly_litetree_budget(reach, 8, 1.5f, t_ver, /*infgram_hit=*/false, 0.0079f);
    assert(d.nodes_m == 4);
    assert(d.exp_tps > 0.0f && std::isfinite(d.exp_tps));

    // All-zero reach -> stays at M=1 root bonus token.
    float z[20] = {};
    const auto d0 = select_dfly_litetree_budget(z, 20, 1.5f, t_ver, true);
    assert(d0.nodes_m == 1);

    // Null / invalid guards fail safe to {1, 0}.
    const auto dn = select_dfly_litetree_budget(nullptr, 8, 1.5f, t_ver);
    assert(dn.nodes_m == 1 && dn.exp_tps == 0.0f);
    std::cout << "[PASS] WP#11 select_dfly_litetree_budget (m*=" << d.nodes_m
              << ", tps=" << d.exp_tps << ")\n";
}

void test_wp11_dynamic_moe_k() {
    // Dominant top-6 experts -> prunes to K=6
    const float w_peaky[10] = {0.30f, 0.25f, 0.20f, 0.12f, 0.07f, 0.04f, 0.005f, 0.005f, 0.005f, 0.005f};
    const float c_unit[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    assert(select_dynamic_moe_k(w_peaky, c_unit, 3.16f, 0.32f, 6) == 6);

    // Outlier high-norm expert #9 forces keeping all 10 experts!
    const float c_out[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 20.0f};
    assert(select_dynamic_moe_k(w_peaky, c_out, 3.16f, 0.32f, 6) == 10);
    std::cout << "[PASS] WP#11 select_dynamic_moe_k (REAP norm guard)\n";
}

void test_wp12_r3s_bandit_and_dola() {
    R3SSteeringConfig cfg{};
    assert(cfg.is_zero());
    // Exact no-op check
    const float base[3] = {-1.25f, 0.5f, 2.75f};
    float out[3] = {};
    cfg.apply_read_logits(0, base, out);
    cfg.apply_ret_logits(39, base, out);
    assert(out[0] == base[0] && out[1] == base[1] && out[2] == base[2]);

    // Contraction-preserving bounds [-4.0, +2.0] on delta_ret, [-2.0, +2.0] on delta_read
    cfg.delta_read[0] = 99.0f;
    cfg.delta_read[1] = -99.0f;
    cfg.delta_ret[0] = 99.0f;
    cfg.delta_ret[1] = -99.0f;
    cfg.delta_ret[2] = std::nanf("");
    cfg.clamp_safe();
    assert(cfg.delta_read[0] == 2.0f && cfg.delta_read[1] == -2.0f);
    assert(cfg.delta_ret[0] == 2.0f && cfg.delta_ret[1] == -4.0f && cfg.delta_ret[2] == 0.0f);
    assert(R3SSteeringConfig::retention_from_logit(cfg.delta_ret[0]) < 1.0f);
    assert(R3SSteeringConfig::band_for_block(0) == 0);
    assert(R3SSteeringConfig::band_for_block(12) == 0);
    assert(R3SSteeringConfig::band_for_block(13) == 1);
    assert(R3SSteeringConfig::band_for_block(26) == 1);
    assert(R3SSteeringConfig::band_for_block(27) == 2);
    assert(R3SSteeringConfig::band_for_block(39) == 2);

    // Coordinate bandit climbs toward hidden optimum
    R3SCoordinateBandit bandit;
    float target[9] = {0.5f, -0.25f, 0.75f, 0.0f, -0.5f, 0.25f, 0.1f, -0.1f, 0.3f};
    for (int step = 0; step < 200; ++step) {
        const auto c = bandit.next_candidate();
        float err = 0.0f;
        for (int i = 0; i < 9; ++i) {
            const float dr = c.delta_read[i] - target[i];
            const float dt = c.delta_ret[i] - (-target[i]);
            err += dr * dr + dt * dt;
        }
        bandit.report(c, -err);
    }
    assert(bandit.best_score > -0.05f);

    // DoLa-APC never promotes outside V_head even with huge negative early logit:
    //   idx 0: 10.0 - 0.5*8.0 = 6.0
    //   idx 1:  9.5 - 0.5*1.0 = 9.0  (winner!)
    //   idx 2:  9.2 - 0.5*0.5 = 8.95
    //   idx 3:  2.0 < 10 + log(0.1) = 7.697 -> strictly filtered out!
    const float lf[4] = {10.0f, 9.5f, 9.2f, 2.0f};
    const float le[4] = {8.0f, 1.0f, 0.5f, -1000.0f};
    const int pick = dola_apc_select_token_host(lf, le, 4, 0.5f, 0.1f);
    assert(pick == 1);
    std::cout << "[PASS] WP#12 R3SCoordinateBandit (best_score=" << bandit.best_score
              << ") + DoLa-APC (pick=" << pick << ")\n";
}

void test_wp12_woodbury_overlay() {
    using Overlay = GdpDualStateWoodburyOverlay<32>;
    static_assert(Overlay::overlay_bytes_for_model(8, 32, 24) == 4718592ull); // 4.50 MiB exact!

    constexpr int DK = Overlay::kDK;
    constexpr int DV = Overlay::kDV;
    constexpr int R = 8;

    std::vector<float> S_base(DV * DK), S_orig(DV * DK);
    for (int i = 0; i < DV * DK; ++i) {
        S_base[size_t(i)] = det_val(uint32_t(100 + i)) * 0.1f;
    }
    S_orig = S_base;

    // Linearly independent orthonormal-ish keys K_in [R, DK] + target values V_in [R, DV]
    std::vector<float> K(R * DK, 0.0f), V(R * DV, 0.0f);
    for (int r = 0; r < R; ++r) {
        for (int j = 0; j < DK; ++j) {
            K[size_t(r * DK + j)] = det_val(uint32_t(5000 + r * DK + j)) * 0.5f;
        }
        K[size_t(r * DK + r)] += 2.0f; // guarantee well-conditioned Gram
        for (int i = 0; i < DV; ++i) {
            V[size_t(r * DV + i)] = det_val(uint32_t(9000 + r * DV + i));
        }
    }

    Overlay ov;
    assert(ov.rank == 0);
    // Exact zero-ridge solve -> S_eff * k_r == v_r
    const bool ok = ov.fit_woodbury(S_base.data(), K.data(), V.data(), R, 0.0f);
    assert(ok && ov.rank == R);

    // S_base must be strictly untouched!
    assert(S_base == S_orig);

    float max_err = 0.0f;
    float out[DV];
    for (int r = 0; r < R; ++r) {
        ov.readout(S_base.data(), &K[size_t(r * DK)], out);
        for (int i = 0; i < DV; ++i) {
            max_err = std::max(max_err, std::fabs(out[i] - V[size_t(r * DV + i)]));
        }
    }
    assert(max_err < 1e-4f);

    // Duplicate/rank-deficient keys with ridge=0 must fail closed without altering rank
    std::vector<float> K_bad = K;
    std::copy_n(&K[0], DK, &K_bad[DK]);
    assert(!ov.fit_woodbury(S_base.data(), K_bad.data(), V.data(), R, 0.0f));
    assert(ov.rank == R);

    // O(1) rollback restores exact S_base readout
    ov.rollback();
    assert(ov.rank == 0);
    float q_test[DK];
    for (int j = 0; j < DK; ++j) q_test[j] = det_val(uint32_t(12345 + j));
    ov.readout(S_base.data(), q_test, out);
    float rb_err = 0.0f;
    for (int i = 0; i < DV; ++i) {
        float ref = 0.0f;
        for (int j = 0; j < DK; ++j) ref += S_base[size_t(i * DK + j)] * q_test[j];
        rb_err = std::max(rb_err, std::fabs(out[i] - ref));
    }
    assert(rb_err == 0.0f);
    std::cout << "[PASS] WP#12 GdpDualStateWoodburyOverlay (R=8 max_err=" << max_err
              << ", 4.50 MiB exact, rollback exact)\n";
}

}  // namespace

int main() {
    test_wp11_litetree_budget();
    test_wp11_dynamic_moe_k();
    test_wp12_r3s_bandit_and_dola();
    test_wp12_woodbury_overlay();
    std::cout << "ALL W32C-2 CPU UNIT TESTS PASS\n";
    return 0;
}
