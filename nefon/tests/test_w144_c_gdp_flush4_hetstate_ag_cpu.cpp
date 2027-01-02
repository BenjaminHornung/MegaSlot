// ============================================================================
// Wave-144-C CPU-Only Verification Suite (0% GPU, ASan/UBSan clean, no <regex>)
//   1. Settings Registry Audit (0 duplicates; 3 new flags default "0" Bool).
//   2. Pillar 1 — N91-Inv21C GDP-H3 flush4 (gamma=4) zero-VRAM reset pulse.
//   3. Pillar 2 — N93-H17A Zero-SVD Het-Precision ak5_gdp3_ring (FP32_slow + INT8_SYM_fast).
//   4. Pillar 3 — N91-Inv25A fail-closed (alpha, max_r, delta_kld) AG guard.
// ============================================================================

#include "nemochonk_ag_hybrid_transport.hpp"
#include "nemochonk_w144_c_gdp_flush4_and_hetstate.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

namespace w144c = hf::nemochonk::w144c;
namespace ag    = hf::nemochonk::ag_hybrid;

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line, const char* msg = nullptr) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s%s%s\n",
                     line, expr, msg ? " -- " : "", msg ? msg : "");
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

double frobenius_rel_err(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    if (den == 0.0) return (num == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(num / den);
}

// IEEE-like FP8 E4M3 (1 sign, 4 exp, 3 mantissa, bias=7, max finite=448.0) per-row scaled proxy
// used solely to verify INT8_SYM achieves >3.5x tighter Gaussian error at identical 1 B/elem.
float fp8_e4m3_round_trip_scalar(float x) {
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = std::fabs(x);
    if (ax == 0.0f) return 0.0f;
    constexpr float kMaxVal = 448.0f;
    const float c = std::min(ax, kMaxVal);
    // Minimum normal = 2^(1-7) = 2^-6; subnormal step = 2^-9.
    const float min_normal = std::ldexp(1.0f, -6);
    if (c < min_normal) {
        const float step = std::ldexp(1.0f, -9);
        return sign * std::rint(c / step) * step;
    }
    int exp2 = 0;
    const float mant = std::frexp(c, &exp2); // c = mant * 2^exp2, mant in [0.5, 1)
    // Scale mant to [8, 16) for 3 explicit fraction bits.
    const float q = std::rint(mant * 16.0f);
    return sign * std::ldexp(q / 16.0f, exp2);
}

void fp8_e4m3_row_round_trip(const float* src, int len, float* dst) {
    float max_abs = 0.0f;
    for (int i = 0; i < len; ++i) max_abs = std::max(max_abs, std::fabs(src[i]));
    if (max_abs == 0.0f) {
        for (int i = 0; i < len; ++i) dst[i] = 0.0f;
        return;
    }
    const float scale = max_abs / 448.0f;
    for (int i = 0; i < len; ++i) {
        dst[i] = fp8_e4m3_round_trip_scalar(src[i] / scale) * scale;
    }
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    bool found_flush4 = false;
    bool found_hetstate = false;
    bool found_ag_guard = false;

    for (const auto& spec : reg) {
        const std::string name(spec.name);
        CHECK_MSG(seen.insert(name).second, name.c_str());
        if (name == "NEFON_GDP_H3_FLUSH4_RESET") {
            found_flush4 = true;
            CHECK(spec.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(spec.default_value, "0") == 0);
        } else if (name == "NEFON_W144_GDP3_HETSTATE_INT8") {
            found_hetstate = true;
            CHECK(spec.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(spec.default_value, "0") == 0);
        } else if (name == "NEFON_AG_HYBRID_ALPHA_DKLD_GUARD") {
            found_ag_guard = true;
            CHECK(spec.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(spec.default_value, "0") == 0);
        }
    }
    CHECK(found_flush4);
    CHECK(found_hetstate);
    CHECK(found_ag_guard);
    std::printf("[PASS] settings_registry: %zu unique flags, 3/3 new flags default \"0\" Bool\n",
                reg.size());
}

void test_pillar1_flush4() {
    std::mt19937 rng(14401u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int n_heads = w144c::kGdpTotalHeads; // 768
    const int dk = 8;
    const int dv = 8;
    const size_t eph = static_cast<size_t>(dk) * static_cast<size_t>(dv);

    std::vector<float> state_orig(static_cast<size_t>(n_heads) * eph);
    for (float& v : state_orig) v = dist(rng);

    std::vector<float> conv_orig(static_cast<size_t>(n_heads) * 12u);
    for (float& v : conv_orig) v = dist(rng);
    std::vector<float> conv_copy = conv_orig;

    std::vector<float> head_g(static_cast<size_t>(n_heads));
    std::vector<uint8_t> fast_mask(static_cast<size_t>(n_heads), 1u);
    for (int h = 0; h < n_heads; ++h) {
        if (h < w144c::kGdpSlowHeads) {
            fast_mask[static_cast<size_t>(h)] = 0u;
            head_g[static_cast<size_t>(h)] = -0.005f; // alpha ~ 0.995 (slow)
        } else {
            fast_mask[static_cast<size_t>(h)] = 1u;
            head_g[static_cast<size_t>(h)] = -0.05f - 0.001f * static_cast<float>(h % 100);
        }
    }

    // Enabled pulse with explicit mask.
    std::vector<float> state_mask = state_orig;
    w144c::Flush4Policy policy{};
    policy.enabled = true;
    policy.gamma   = 4.0f;
    const auto r_mask = w144c::flush4_pulse_cpu(
        state_mask.data(), n_heads, dk, dv, head_g.data(), fast_mask.data(), policy);
    CHECK(r_mask.status == w144c::Flush4Status::Ok);
    CHECK(r_mask.fast_heads_pulsed == w144c::kGdpFastHeads);
    CHECK(r_mask.slow_heads_preserved == w144c::kGdpSlowHeads);
    CHECK(r_mask.persistent_vram_bytes == 0u);
    CHECK(r_mask.graph_key_delta == 0u);
    CHECK(!r_mask.conv_state_mutated);
    CHECK(!r_mask.decay_shift_mutated);
    CHECK(std::memcmp(conv_copy.data(), conv_orig.data(), conv_orig.size() * sizeof(float)) == 0);

    // Slow heads must be bit-identical (0.0 ULP diff); fast heads <= 1e-6 rel parity vs alpha^4.
    double max_fast_rel = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const size_t off = static_cast<size_t>(h) * eph;
        if (h < w144c::kGdpSlowHeads) {
            CHECK(std::memcmp(state_mask.data() + off, state_orig.data() + off, eph * sizeof(float)) == 0);
        } else {
            const float alpha4 = std::pow(std::exp(head_g[static_cast<size_t>(h)]), 4.0f);
            for (size_t i = 0; i < eph; ++i) {
                const float ref = state_orig[off + i] * alpha4;
                const float got = state_mask[off + i];
                const double den = std::max<double>(std::fabs(ref), 1e-12);
                max_fast_rel = std::max(max_fast_rel, std::fabs(static_cast<double>(got) - ref) / den);
            }
        }
    }
    CHECK(max_fast_rel <= 1e-6);

    // Threshold-only routing (nullptr mask) must match explicit mask bit-for-bit.
    std::vector<float> state_thresh = state_orig;
    const auto r_thresh = w144c::flush4_pulse_cpu(
        state_thresh.data(), n_heads, dk, dv, head_g.data(), nullptr, policy);
    CHECK(r_thresh.status == w144c::Flush4Status::Ok);
    CHECK(r_thresh.fast_heads_pulsed == w144c::kGdpFastHeads);
    CHECK(r_thresh.slow_heads_preserved == w144c::kGdpSlowHeads);
    CHECK(std::memcmp(state_thresh.data(), state_mask.data(), state_mask.size() * sizeof(float)) == 0);

    // One-shot arm/consume contract.
    w144c::Flush4PulseArm arm{};
    std::vector<float> state_arm = state_orig;
    CHECK(w144c::flush4_pulse_if_armed_cpu(
              arm, state_arm.data(), n_heads, dk, dv, head_g.data(), fast_mask.data(), policy).status ==
          w144c::Flush4Status::Disabled);
    CHECK(std::memcmp(state_arm.data(), state_orig.data(), state_orig.size() * sizeof(float)) == 0);
    arm.arm();
    CHECK(w144c::flush4_pulse_if_armed_cpu(
              arm, state_arm.data(), n_heads, dk, dv, head_g.data(), fast_mask.data(), policy).status ==
          w144c::Flush4Status::Ok);
    CHECK(arm.epoch == 1u);
    CHECK(std::memcmp(state_arm.data(), state_mask.data(), state_mask.size() * sizeof(float)) == 0);
    // Second call without re-arming is a strict no-op.
    CHECK(w144c::flush4_pulse_if_armed_cpu(
              arm, state_arm.data(), n_heads, dk, dv, head_g.data(), fast_mask.data(), policy).status ==
          w144c::Flush4Status::Disabled);
    CHECK(std::memcmp(state_arm.data(), state_mask.data(), state_mask.size() * sizeof(float)) == 0);

    // Fail-closed rejections: state MUST remain bit-identical on every single reject.
    auto check_reject = [&](w144c::Flush4Policy p, const std::vector<float>& g, w144c::Flush4Status expect) {
        std::vector<float> tmp = state_orig;
        const auto res = w144c::flush4_pulse_cpu(
            tmp.data(), n_heads, dk, dv, g.data(), fast_mask.data(), p);
        CHECK(res.status == expect);
        CHECK(res.fast_heads_pulsed == 0);
        CHECK(std::memcmp(tmp.data(), state_orig.data(), state_orig.size() * sizeof(float)) == 0);
    };

    w144c::Flush4Policy p_off = policy;
    p_off.enabled = false;
    check_reject(p_off, head_g, w144c::Flush4Status::Disabled);

    for (float bad_gamma : {0.99f, 0.5f, 0.0f, -1.0f,
                            std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
        w144c::Flush4Policy p_bad = policy;
        p_bad.gamma = bad_gamma;
        check_reject(p_bad, head_g, w144c::Flush4Status::ProtectGammaRejected);
    }

    // Corrupt ONLY the last head (h = 767) to prove pre-scan prevents partial mutation.
    for (float bad_g : {0.001f,
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        std::vector<float> g_bad = head_g;
        g_bad.back() = bad_g;
        check_reject(policy, g_bad, w144c::Flush4Status::InvalidDecay);
    }

    CHECK(w144c::flush4_pulse_cpu(nullptr, n_heads, dk, dv, head_g.data(), fast_mask.data(), policy).status ==
          w144c::Flush4Status::NullPointer);
    CHECK(w144c::flush4_pulse_cpu(state_arm.data(), 0, dk, dv, head_g.data(), fast_mask.data(), policy).status ==
          w144c::Flush4Status::InvalidShape);

    std::printf("[PASS] pillar1_flush4: 79 slow bit-exact, 689 fast max_rel=%.3e, 0 B VRAM, 0 graph keys\n",
                max_fast_rel);
}

void test_pillar2_hetstate() {
    // 1. Exact layout budget assertions.
    const auto layout = w144c::kCanonicalHetStateLayout;
    CHECK(layout.baseline_total_bytes == 31653952u);
    CHECK(layout.compressed_total_bytes == 10534724u);
    CHECK(layout.compressed_mib() <= 10.10);
    CHECK(layout.baseline_r_max_in_budget(w144c::kXtxRingBudgetBytes) == 4u);
    CHECK(layout.fp32_conv_r_max_in_budget(w144c::kXtxRingBudgetBytes) == 9u);
    CHECK(layout.r_max_in_budget(w144c::kXtxRingBudgetBytes) == 12u);
    CHECK(layout.svd_flops == 0u);
    CHECK(layout.compression_ratio() > 3.00);

    // 2. Gaussian 64x128 accuracy & >3.5x advantage over FP8_E4M3 proxy at identical 1 B/elem.
    std::mt19937 rng(14402u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    const int dv = w144c::kGdpDv; // 64
    const int dk = w144c::kGdpDk; // 128
    const size_t mat_elems = static_cast<size_t>(dv) * static_cast<size_t>(dk);

    std::vector<float> mat_g(mat_elems);
    for (float& v : mat_g) v = gauss(rng);

    std::vector<int8_t> q_g(mat_elems);
    std::vector<float> sc_g(static_cast<size_t>(dv));
    std::vector<float> dec_int8_g(mat_elems);
    std::vector<float> dec_fp8_g(mat_elems);
    for (int r = 0; r < dv; ++r) {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(dk);
        CHECK(w144c::pack_sym_i8_row_cpu(mat_g.data() + off, dk, q_g.data() + off, sc_g.data() + r) ==
              w144c::HetStateStatus::Ok);
        CHECK(w144c::unpack_sym_i8_row_cpu(q_g.data() + off, dk, sc_g[static_cast<size_t>(r)],
                                           dec_int8_g.data() + off) == w144c::HetStateStatus::Ok);
        fp8_e4m3_row_round_trip(mat_g.data() + off, dk, dec_fp8_g.data() + off);
    }
    const double err_int8_gauss = frobenius_rel_err(mat_g, dec_int8_g);
    const double err_fp8_gauss  = frobenius_rel_err(mat_g, dec_fp8_g);
    CHECK(err_int8_gauss < 0.008);
    CHECK(err_fp8_gauss / err_int8_gauss > 3.5);

    // 3. Heavy-tail 12x outliers on 64x128.
    std::vector<float> mat_ht = mat_g;
    for (int r = 0; r < dv; ++r) {
        mat_ht[static_cast<size_t>(r) * static_cast<size_t>(dk) + static_cast<size_t>((r * 7) % dk)] =
            (r % 2 == 0) ? 12.0f : -10.0f;
    }
    std::vector<float> dec_int8_ht(mat_elems);
    for (int r = 0; r < dv; ++r) {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(dk);
        CHECK(w144c::pack_sym_i8_row_cpu(mat_ht.data() + off, dk, q_g.data() + off, sc_g.data() + r) ==
              w144c::HetStateStatus::Ok);
        CHECK(w144c::unpack_sym_i8_row_cpu(q_g.data() + off, dk, sc_g[static_cast<size_t>(r)],
                                           dec_int8_ht.data() + off) == w144c::HetStateStatus::Ok);
    }
    const double err_int8_ht = frobenius_rel_err(mat_ht, dec_int8_ht);
    CHECK(err_int8_ht < 0.02);

    // 4. Full-scale 768-head geometry (small dv=4 test? No — real 32L x 24H = 768 heads,
    //    exact 79 slow / 689 fast, real 64x128 SSM is only 24 MiB, very fast even under ASan!).
    // Use compact 16x128 per head for fast ASan speed while keeping exact 79/689 = 768 head count.
    const int n_heads = w144c::kGdpTotalHeads; // 768
    const int test_dv = 16;
    const size_t head_elems = static_cast<size_t>(test_dv) * static_cast<size_t>(dk);

    std::vector<uint8_t> mask(static_cast<size_t>(n_heads), 1u);
    for (int h = 0; h < w144c::kGdpSlowHeads; ++h) mask[static_cast<size_t>(h * 9)] = 0u;
    w144c::HetStateHeadMap hmap{};
    CHECK(w144c::build_hetstate_head_map(mask.data(), n_heads, hmap) == w144c::HetStateStatus::Ok);
    CHECK(hmap.slow_count == w144c::kGdpSlowHeads);
    CHECK(hmap.fast_count == w144c::kGdpFastHeads);

    std::vector<float> ssm_orig(static_cast<size_t>(n_heads) * head_elems);
    for (float& v : ssm_orig) v = gauss(rng);
    // Inject an exact zero row in a fast head to test 0.0 NaN propagation.
    const int zero_head = 1; // mask[1] == 1 (fast)
    CHECK(mask[static_cast<size_t>(zero_head)] == 1u);
    std::fill_n(ssm_orig.data() + static_cast<size_t>(zero_head) * head_elems, dk, 0.0f);

    std::vector<float>  slow_ssm(static_cast<size_t>(hmap.slow_count) * head_elems);
    std::vector<int8_t> fast_q(static_cast<size_t>(hmap.fast_count) * head_elems);
    std::vector<float>  fast_sc(static_cast<size_t>(hmap.fast_count) * static_cast<size_t>(test_dv));
    std::vector<float>  ssm_rt = ssm_orig;

    // 8-cycle pack/unpack stability.
    for (int cyc = 0; cyc < 8; ++cyc) {
        CHECK(w144c::pack_hetstate_ssm_cpu(
                  ssm_rt.data(), n_heads, test_dv, dk,
                  hmap.fast_head_mask.data(), hmap.head_slot.data(),
                  hmap.slow_count, hmap.fast_count,
                  slow_ssm.data(), fast_q.data(), fast_sc.data()) == w144c::HetStateStatus::Ok);
        CHECK(w144c::unpack_hetstate_ssm_cpu(
                  slow_ssm.data(), fast_q.data(), fast_sc.data(),
                  n_heads, test_dv, dk,
                  hmap.fast_head_mask.data(), hmap.head_slot.data(),
                  hmap.slow_count, hmap.fast_count,
                  ssm_rt.data()) == w144c::HetStateStatus::Ok);
    }

    // Verify 0.0 NaN propagation, zero-row exactness, and 0.0 ULP slow-head preservation after 8 cycles.
    for (float v : ssm_rt) CHECK(std::isfinite(v));
    const size_t z_off = static_cast<size_t>(zero_head) * head_elems;
    CHECK(fast_sc[static_cast<size_t>(hmap.head_slot[static_cast<size_t>(zero_head)]) * static_cast<size_t>(test_dv)] == 0.0f);
    for (int i = 0; i < dk; ++i) CHECK(ssm_rt[z_off + static_cast<size_t>(i)] == 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        if (hmap.fast_head_mask[static_cast<size_t>(h)] == 0u) {
            const size_t off = static_cast<size_t>(h) * head_elems;
            CHECK(std::memcmp(ssm_rt.data() + off, ssm_orig.data() + off, head_elems * sizeof(float)) == 0);
        }
    }
    const double err_8cyc = frobenius_rel_err(ssm_orig, ssm_rt);
    CHECK(err_8cyc < 0.012);

    // 5. Het-conv pack/unpack check.
    const int conv_eph = 64;
    std::vector<float> conv_orig(static_cast<size_t>(n_heads) * static_cast<size_t>(conv_eph));
    for (float& v : conv_orig) v = gauss(rng);
    std::vector<float>  slow_conv(static_cast<size_t>(hmap.slow_count) * static_cast<size_t>(conv_eph));
    std::vector<int8_t> fast_conv_q(static_cast<size_t>(hmap.fast_count) * static_cast<size_t>(conv_eph));
    std::vector<float>  fast_conv_sc(static_cast<size_t>(hmap.fast_count));
    std::vector<float>  conv_rt(conv_orig.size(), 0.0f);
    CHECK(w144c::pack_hetconv_cpu(
              conv_orig.data(), n_heads, conv_eph,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              slow_conv.data(), fast_conv_q.data(), fast_conv_sc.data()) == w144c::HetStateStatus::Ok);
    CHECK(w144c::unpack_hetconv_cpu(
              slow_conv.data(), fast_conv_q.data(), fast_conv_sc.data(),
              n_heads, conv_eph,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              conv_rt.data()) == w144c::HetStateStatus::Ok);
    for (int h = 0; h < n_heads; ++h) {
        if (hmap.fast_head_mask[static_cast<size_t>(h)] == 0u) {
            const size_t off = static_cast<size_t>(h) * static_cast<size_t>(conv_eph);
            CHECK(std::memcmp(conv_rt.data() + off, conv_orig.data() + off,
                              static_cast<size_t>(conv_eph) * sizeof(float)) == 0);
        }
    }
    CHECK(frobenius_rel_err(conv_orig, conv_rt) < 0.01);

    // 6. Fail-closed NaN/Inf/scale rejection.
    std::vector<float> bad_ssm = ssm_orig;
    bad_ssm.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(w144c::pack_hetstate_ssm_cpu(
              bad_ssm.data(), n_heads, test_dv, dk,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              slow_ssm.data(), fast_q.data(), fast_sc.data()) == w144c::HetStateStatus::NonFiniteInput);

    bad_ssm.back() = std::numeric_limits<float>::infinity();
    CHECK(w144c::pack_hetstate_ssm_cpu(
              bad_ssm.data(), n_heads, test_dv, dk,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              slow_ssm.data(), fast_q.data(), fast_sc.data()) == w144c::HetStateStatus::NonFiniteInput);

    std::vector<float> bad_sc = fast_sc;
    bad_sc[0] = -1.0f;
    CHECK(w144c::unpack_hetstate_ssm_cpu(
              slow_ssm.data(), fast_q.data(), bad_sc.data(),
              n_heads, test_dv, dk,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              ssm_rt.data()) == w144c::HetStateStatus::InvalidScale);

    bad_sc[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(w144c::unpack_hetstate_ssm_cpu(
              slow_ssm.data(), fast_q.data(), bad_sc.data(),
              n_heads, test_dv, dk,
              hmap.fast_head_mask.data(), hmap.head_slot.data(),
              hmap.slow_count, hmap.fast_count,
              ssm_rt.data()) == w144c::HetStateStatus::InvalidScale);

    std::printf("[PASS] pillar2_hetstate: %.4f MiB (%.3fx, R_max=%zu), gauss INT8=%.6f vs FP8=%.6f (%.2fx), ht=%.6f, 8-cyc=%.6f\n",
                layout.compressed_mib(), layout.compression_ratio(),
                layout.r_max_in_budget(w144c::kXtxRingBudgetBytes),
                err_int8_gauss, err_fp8_gauss, err_fp8_gauss / err_int8_gauss,
                err_int8_ht, err_8cyc);
}

void test_pillar3_ag_guard() {
    ag::AlphaDkldGuardConfig gcfg{};
    gcfg.enabled = true;

    auto mk_in = [](double alpha, double max_r, double dkld, double edit_r, int w) {
        ag::AlphaDkldGuardInput in{};
        in.has_alpha      = true;
        in.alpha          = alpha;
        in.has_max_r      = true;
        in.max_r          = max_r;
        in.has_delta_kld  = true;
        in.delta_kld      = dkld;
        in.has_edit_ratio = true;
        in.edit_ratio     = edit_r;
        in.w_actual       = w;
        return in;
    };

    // Valid regimes.
    CHECK(ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, 0.005, 0.10, 256)).allowed);
    CHECK(ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, 0.0, 0.05, 512)).allowed);
    CHECK(ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.985, 0.10, 0.002, 0.02, 512)).allowed);
    CHECK(ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.995, 0.10, 0.001, 0.01, 1025)).allowed);

    // Exact regime rejections.
    auto r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.995, 0.10, 0.001, 0.01, 1024));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_995_unsafe_window") == 0);
    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.999, 0.10, 0.001, 0.01, 512));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_995_unsafe_window") == 0);

    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.985, 0.10, 0.001, 0.021, 512));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_985_exceeds_safe_r_or_w") == 0);
    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.985, 0.10, 0.001, 0.10, 512));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_985_exceeds_safe_r_or_w") == 0);
    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.985, 0.10, 0.001, 0.02, 511));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_985_exceeds_safe_r_or_w") == 0);

    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, 0.001, 0.10, 255));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_95_window_or_ratio") == 0);
    r = ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.20, 0.001, 0.101, 512));
    CHECK(!r.allowed && std::strcmp(r.reason, "alpha_95_window_or_ratio") == 0);

    // Missing / non-finite / out-of-range fail-closed checks.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    {
        auto missing = mk_in(0.95, 0.10, 0.001, 0.02, 512);
        missing.has_alpha = false;
        CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, missing).allowed);

        missing = mk_in(0.95, 0.10, 0.001, 0.02, 512);
        missing.has_max_r = false;
        CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, missing).allowed);

        missing = mk_in(0.95, 0.10, 0.001, 0.02, 512);
        missing.has_delta_kld = false;
        CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, missing).allowed);
    }
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(nan, 0.10, 0.001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.0, 0.10, 0.001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(1.01, 0.10, 0.001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, nan, 0.001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, nan, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, inf, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, -0.0001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, 0.005001, 0.02, 512)).allowed);
    CHECK(!ag::evaluate_alpha_dkld_guard(gcfg, mk_in(0.95, 0.10, 0.001, 0.02, 0)).allowed);

    // Planner integration: 10,000 tokens, middle edit of 400 tokens (r = 0.04) or 100 tokens (r = 0.01).
    auto make_prompts = [](size_t n, size_t p, size_t edit_len, std::vector<int64_t>& a, std::vector<int64_t>& b) {
        a.resize(n);
        b.resize(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = static_cast<int64_t>(i + 1);
            b[i] = (i >= p && i < p + edit_len) ? static_cast<int64_t>(100000 + i) : a[i];
        }
    };
    std::vector<int64_t> old_4pct, new_4pct, old_1pct, new_1pct;
    make_prompts(10000, 1000, 400, old_4pct, new_4pct);
    make_prompts(10000, 1000, 100, old_1pct, new_1pct);

    // Guard OFF: 100% legacy behavior even with missing alpha/delta_kld.
    ag::AgHybridConfig cfg_legacy{};
    cfg_legacy.enabled = true;
    cfg_legacy.heal_window_tokens = 512;
    cfg_legacy.max_edit_ratio = 0.10;
    cfg_legacy.alpha_dkld_guard_enabled = false;
    const auto p_legacy = ag::plan_ag_hybrid_transport(old_4pct, new_4pct, cfg_legacy);
    CHECK(p_legacy.eligible && std::strcmp(p_legacy.reason, "ok") == 0);

    // Guard ON: missing measurements fail closed.
    ag::AgHybridConfig cfg_on = cfg_legacy;
    cfg_on.alpha_dkld_guard_enabled = true;
    const auto p_missing = ag::plan_ag_hybrid_transport(old_4pct, new_4pct, cfg_on);
    CHECK(!p_missing.eligible && std::strcmp(p_missing.reason, "alpha_invalid") == 0);

    // Guard ON: alpha=0.95 allows 4% edit at W=512.
    cfg_on.has_measured_alpha = true;
    cfg_on.measured_alpha = 0.95;
    cfg_on.has_measured_delta_kld = true;
    cfg_on.measured_delta_kld = 0.002;
    CHECK(ag::plan_ag_hybrid_transport(old_4pct, new_4pct, cfg_on).eligible);

    // Guard ON: alpha=0.985 rejects 4% edit, allows 1% edit at W=512.
    cfg_on.measured_alpha = 0.985;
    const auto p_985_rej = ag::plan_ag_hybrid_transport(old_4pct, new_4pct, cfg_on);
    CHECK(!p_985_rej.eligible && std::strcmp(p_985_rej.reason, "alpha_985_exceeds_safe_r_or_w") == 0);
    CHECK(ag::plan_ag_hybrid_transport(old_1pct, new_1pct, cfg_on).eligible);

    // Guard ON: alpha=0.995 rejects 1% edit at W=512.
    cfg_on.measured_alpha = 0.995;
    const auto p_995_rej = ag::plan_ag_hybrid_transport(old_1pct, new_1pct, cfg_on);
    CHECK(!p_995_rej.eligible && std::strcmp(p_995_rej.reason, "alpha_995_unsafe_window") == 0);

    // Guard ON: delta_kld > 0.005 rejects even in safe alpha=0.95 regime.
    cfg_on.measured_alpha = 0.95;
    cfg_on.measured_delta_kld = 0.006;
    const auto p_dkld_rej = ag::plan_ag_hybrid_transport(old_1pct, new_1pct, cfg_on);
    CHECK(!p_dkld_rej.eligible && std::strcmp(p_dkld_rej.reason, "delta_kld_exceeded") == 0);

    std::printf("[PASS] pillar3_ag_guard: all alpha/max_r/W/delta_kld fail-closed gates + legacy compat verified\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_pillar1_flush4();
    test_pillar2_hetstate();
    test_pillar3_ag_guard();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL_PASS: %d/%d checks passed (0 failures)\n", g_checks, g_checks);
    return 0;
}
