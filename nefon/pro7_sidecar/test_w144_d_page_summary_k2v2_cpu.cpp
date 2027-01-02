// ============================================================================
// WAVE-144-D Standalone C++20 CPU Verification Suite (0% GPU)
//
// Verifies:
//   1. Pillar 1 (N92-H6A): Mean+Top1-Outlier 64-tok page summary builder,
//      partial tail pages (1..64), zero/NaN/Inf/null fail-closed behavior,
//      coherent & high-norm 100% needle recall, isotropic blindspot honesty,
//      and exact top-K + delta_page margin math.
//   2. Pillar 2 (N93-H15A): Joint (H_q && delta_page >= tau_page) gate
//      default OFF, noise/iso 100% kill, coherent/high-norm firing,
//      non-finite/invalid n_ret fail-closed, and documented coherent-decoy
//      blindspot behavior.
//   3. Pillar 3 (N91-Inv24C): K2V2 group=64 152 B payload / 160 B row stride,
//      group=32 / odd-D stride helper, pack/unpack exactness, constant/zero
//      vectors, NaN/Inf/negative-scale fail-closed, Gaussian cosine >= 0.89,
//      and exact capacity ratio (160+72)/(256+72) = 0.707317...
//   4. settings_registry.hpp: all 3 new NEFON_PRO7_* flags registered as
//      default-"0" Bool with ZERO duplicate names across the full registry.
// ============================================================================

#define PRO7_CPU_TEST
#include "pro7_dsa_kernels_gfx906.hpp"
#include "pro7_page_summary_outlier.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::w144d;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

void normalize(std::vector<float>& v, size_t off, size_t len, float target_norm = 1.0f) {
    double s2 = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const double x = v[off + i];
        s2 += x * x;
    }
    const double n = std::sqrt(s2);
    if (n > 0.0) {
        const float scale = static_cast<float>(target_norm / n);
        for (size_t i = 0; i < len; ++i) {
            v[off + i] *= scale;
        }
    }
}

float dot_vec(const float* a, const float* b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

float cosine_sim(const float* a, const float* b, uint32_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        aa += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        bb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(aa) * std::sqrt(bb);
    if (denom <= 0.0) return 0.0f;
    return static_cast<float>(ab / denom);
}

void test_pillar1_summary_basic_and_fail_closed() {
    // Fail-closed: null / 0 / >64 / NaN / Inf.
    CHECK(!is_valid_page_summary(build_page_summary(nullptr, 64u)));
    std::vector<float> buf(kPageTokens * kIdxDim, 0.0f);
    CHECK(!is_valid_page_summary(build_page_summary(buf.data(), 0u)));
    CHECK(!is_valid_page_summary(build_page_summary(buf.data(), 65u)));

    // All-zero valid page.
    PageSummaryMeanOutlier zsum = build_page_summary(buf.data(), 64u);
    CHECK(is_valid_page_summary(zsum));
    CHECK(zsum.valid_tokens == 64u);
    CHECK(zsum.mean_scale == 0.0f);
    CHECK(zsum.k_out_scale == 0.0f);
    CHECK(zsum.mean_norm == 0.0f);
    CHECK(zsum.outlier_offset_in_page == 0u);
    std::vector<float> q(kIdxDim, 1.0f);
    CHECK(score_page_summary(q.data(), zsum) == 0.0f);

    // Partial tail pages: 1, 7, 63.
    for (uint32_t n : {1u, 7u, 63u}) {
        std::mt19937 rng(100u + n);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> p(n * kIdxDim, 0.0f);
        for (float& x : p) x = nd(rng);
        const uint32_t spike = n - 1u;
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            p[spike * kIdxDim + d] *= 4.0f;
        }
        PageSummaryMeanOutlier s = build_page_summary(p.data(), n);
        CHECK(is_valid_page_summary(s));
        CHECK(s.valid_tokens == n);
        CHECK(s.outlier_offset_in_page == spike);
        CHECK(s.mean_scale > 0.0f && s.k_out_scale > 0.0f && s.mean_norm > 0.0f);
    }

    // NaN / +Inf / -Inf injection anywhere fails closed.
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (float bad : {nan_v, inf_v, -inf_v}) {
        std::vector<float> p(kPageTokens * kIdxDim, 0.25f);
        p[19u * kIdxDim + 73u] = bad;
        PageSummaryMeanOutlier s = build_page_summary(p.data(), kPageTokens);
        CHECK(!is_valid_page_summary(s));
        CHECK((s.flags & kPageSummaryFlagBad) != 0u);
        CHECK(s.valid_tokens == 0u);
        CHECK(std::isnan(score_page_summary(q.data(), s)));
    }

    // Non-finite query fails closed.
    std::vector<float> good_p(kPageTokens * kIdxDim, 0.5f);
    PageSummaryMeanOutlier gsum = build_page_summary(good_p.data(), kPageTokens);
    CHECK(is_valid_page_summary(gsum));
    std::vector<float> bad_q(kIdxDim, 1.0f);
    bad_q[42] = nan_v;
    CHECK(std::isnan(score_page_summary(bad_q.data(), gsum)));
    CHECK(std::isnan(score_page_summary(nullptr, gsum)));

    // Tie-breaking determinism: identical rows -> lowest index (0) wins.
    CHECK(gsum.outlier_offset_in_page == 0u);

    // Exact score_page_summary parity vs dequantized max(dot(q, mean), dot(q, k_out)).
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> p(kPageTokens * kIdxDim, 0.0f);
    for (float& x : p) x = nd(rng);
    for (uint32_t d = 0; d < kIdxDim; ++d) q[d] = nd(rng);
    PageSummaryMeanOutlier ps = build_page_summary(p.data(), kPageTokens);
    std::vector<float> dm(kIdxDim), do_(kIdxDim);
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        dm[d] = static_cast<float>(ps.mean_q[d]) * ps.mean_scale;
        do_[d] = static_cast<float>(ps.k_out_q[d]) * ps.k_out_scale;
    }
    const float ref_score = std::max(dot_vec(q.data(), dm.data(), kIdxDim),
                                     dot_vec(q.data(), do_.data(), kIdxDim));
    CHECK(std::fabs(score_page_summary(q.data(), ps) - ref_score) < 1e-4f);

    // top_k == 0 / n_pages == 0 / all-invalid fail-closed.
    CHECK(!select_top_k_pages(q.data(), &ps, 0u, 4u).ok);
    CHECK(!select_top_k_pages(q.data(), &ps, 1u, 0u).ok);
    PageSummaryMeanOutlier bad_s{};
    zero_page_summary(bad_s, kPageSummaryFlagBad);
    CHECK(!select_top_k_pages(q.data(), &bad_s, 1u, 4u).ok);
}

void test_pillar1_and_2_recall_and_joint_gate() {
    // 256 pages, d=128, top_k=4, matching N92-H6A / N93-H15A benchmark setup.
    constexpr uint32_t kNumPages = 256u;
    constexpr uint32_t kTopK = 4u;
    constexpr uint32_t kNeedlePage = 137u;
    constexpr uint32_t kNeedleOff  = 29u;

    std::mt19937 rng(20270102u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto make_unit_vec = [&]() {
        std::vector<float> v(kIdxDim);
        for (float& x : v) x = nd(rng);
        normalize(v, 0u, kIdxDim, 1.0f);
        return v;
    };

    auto make_coherent_pool = [&](float sigma_w) {
        std::vector<PageSummaryMeanOutlier> sums(kNumPages);
        std::vector<float> raw(kPageTokens * kIdxDim);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            std::vector<float> center = make_unit_vec();
            for (uint32_t t = 0; t < kPageTokens; ++t) {
                for (uint32_t d = 0; d < kIdxDim; ++d) {
                    raw[t * kIdxDim + d] = center[d] + sigma_w * nd(rng);
                }
                normalize(raw, t * kIdxDim, kIdxDim, 1.0f);
            }
            sums[p] = build_page_summary(raw.data(), kPageTokens);
        }
        return sums;
    };

    auto inject_needle = [&](uint32_t off, const std::vector<float>& needle,
                             float needle_norm, float sigma_w, bool coherent_bg) {
        std::vector<float> raw(kPageTokens * kIdxDim);
        std::vector<float> center = make_unit_vec();
        for (uint32_t t = 0; t < kPageTokens; ++t) {
            if (t == off) {
                for (uint32_t d = 0; d < kIdxDim; ++d) raw[t * kIdxDim + d] = needle[d];
                normalize(raw, t * kIdxDim, kIdxDim, needle_norm);
            } else {
                for (uint32_t d = 0; d < kIdxDim; ++d) {
                    raw[t * kIdxDim + d] = coherent_bg ? (center[d] + sigma_w * nd(rng)) : nd(rng);
                }
                normalize(raw, t * kIdxDim, kIdxDim, 1.0f);
            }
        }
        return build_page_summary(raw.data(), kPageTokens);
    };

    const std::vector<float> q = make_unit_vec();
    // Needle aligned with query (cos = 0.92).
    std::vector<float> orth = make_unit_vec();
    const float q_dot_o = dot_vec(q.data(), orth.data(), kIdxDim);
    for (uint32_t d = 0; d < kIdxDim; ++d) orth[d] -= q_dot_o * q[d];
    normalize(orth, 0u, kIdxDim, 1.0f);
    std::vector<float> needle(kIdxDim);
    const float c = 0.92f;
    const float s = std::sqrt(1.0f - c * c);
    for (uint32_t d = 0; d < kIdxDim; ++d) needle[d] = c * q[d] + s * orth[d];

    JointGateConfig cfg_off{};
    CHECK(!cfg_off.enabled);
    CHECK(!evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, cfg_off).fired);
    CHECK(evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, cfg_off).c == 0.0f);

    JointGateConfig cfg{};
    cfg.enabled = true;
    cfg.tau_page = 0.20f;
    cfg.c_hi = 0.25f;
    cfg.c_lo = 0.0f;
    cfg.n_ret = 3u;

    // 1) Coherent 1-Needle: 100% recall, delta_page >= 0.20, joint gate fires c_hi=0.25.
    {
        auto pool = make_coherent_pool(0.05f);
        pool[kNeedlePage] = inject_needle(kNeedleOff, needle, 1.0f, 0.05f, true);
        CHECK(pool[kNeedlePage].outlier_offset_in_page == kNeedleOff);
        auto res = select_top_k_pages(q.data(), pool.data(), kNumPages, kTopK);
        CHECK(res.ok);
        CHECK(res.valid_count == kNumPages);
        CHECK(res.indices[0] == kNeedlePage);
        CHECK(res.delta_page >= cfg.tau_page);
        auto gd = evaluate_joint_retrieval_gate(true, 1.0f, res.delta_page, cfg);
        CHECK(gd.fired && gd.c == 0.25f && gd.reason == JointGateReason::FiredHigh);
        auto gd_silent = evaluate_joint_retrieval_gate(false, 0.0f, res.delta_page, cfg);
        CHECK(!gd_silent.fired && gd_silent.c == 0.0f && gd_silent.reason == JointGateReason::HqSilent);
        std::printf("[INFO] coherent_1n: top1=%.4f kth=%.4f delta_page=%.4f delta_med=%.4f\n",
                    res.top1_score, res.kth_score, res.delta_page, res.delta_page_median);
    }

    // 2) High-Norm 1.5x Needle in coherent pages: 100% recall, fires cleanly.
    {
        auto pool = make_coherent_pool(0.05f);
        pool[kNeedlePage] = inject_needle(kNeedleOff, needle, 1.5f, 0.05f, true);
        CHECK(pool[kNeedlePage].outlier_offset_in_page == kNeedleOff);
        auto res = select_top_k_pages(q.data(), pool.data(), kNumPages, kTopK);
        CHECK(res.ok && res.indices[0] == kNeedlePage);
        CHECK(res.delta_page >= cfg.tau_page);
        auto gd = evaluate_joint_retrieval_gate(true, 1.0f, res.delta_page, cfg);
        CHECK(gd.fired && gd.c == 0.25f);
        std::printf("[INFO] highnorm_1.5x: top1=%.4f kth=%.4f delta_page=%.4f delta_med=%.4f\n",
                    res.top1_score, res.kth_score, res.delta_page, res.delta_page_median);
    }

    // 3) Pure noise / isotropic pages (no needle): joint gate kills 100% of false fires.
    {
        uint32_t false_fires = 0u;
        float max_delta = 0.0f;
        std::vector<float> raw(kPageTokens * kIdxDim);
        for (uint32_t trial = 0; trial < 16u; ++trial) {
            std::vector<PageSummaryMeanOutlier> pool(kNumPages);
            for (uint32_t p = 0; p < kNumPages; ++p) {
                for (uint32_t t = 0; t < kPageTokens; ++t) {
                    for (uint32_t d = 0; d < kIdxDim; ++d) raw[t * kIdxDim + d] = nd(rng);
                    normalize(raw, t * kIdxDim, kIdxDim, 1.0f);
                }
                pool[p] = build_page_summary(raw.data(), kPageTokens);
            }
            const auto qt = make_unit_vec();
            auto res = select_top_k_pages(qt.data(), pool.data(), kNumPages, kTopK);
            CHECK(res.ok);
            if (res.delta_page > max_delta) max_delta = res.delta_page;
            auto gd = evaluate_joint_retrieval_gate(true, 1.0f, res.delta_page, cfg);
            if (gd.fired) ++false_fires;
        }
        CHECK(false_fires == 0u);
        std::printf("[INFO] noise_16trials: false_fires=%u/16 max_delta_page=%.4f\n",
                    false_fires, max_delta);
    }

    // 4) Documented coherent-decoy blindspot (N93-H15A): 1.25x coherent decoy beats
    //    tau_page=0.20 even with H_q fired, so joint gate DOES fire c_hi=0.25.
    {
        auto pool = make_coherent_pool(0.05f);
        std::vector<float> decoy_dir(kIdxDim);
        const float dc = 0.62f;
        const float ds = std::sqrt(1.0f - dc * dc);
        for (uint32_t d = 0; d < kIdxDim; ++d) decoy_dir[d] = dc * q[d] + ds * orth[d];
        pool[77u] = inject_needle(11u, decoy_dir, 1.25f, 0.05f, true);
        auto res = select_top_k_pages(q.data(), pool.data(), kNumPages, kTopK);
        CHECK(res.ok && res.indices[0] == 77u);
        auto gd = evaluate_joint_retrieval_gate(true, 1.0f, res.delta_page, cfg);
        CHECK(gd.fired && gd.c == 0.25f); // Known blindspot verified explicitly.
        std::printf("[INFO] coherent_decoy_blindspot: top1=%.4f kth=%.4f delta_page=%.4f fired=%d\n",
                    res.top1_score, res.kth_score, res.delta_page, gd.fired ? 1 : 0);
    }

    // 5) Joint gate fail-closed on non-finite inputs & invalid config.
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (float bad : {nan_v, inf_v, -inf_v}) {
        auto d1 = evaluate_joint_retrieval_gate(true, bad, 0.8f, cfg);
        CHECK(!d1.fired && d1.c == 0.0f && d1.reason == JointGateReason::NonFiniteInput);
        auto d2 = evaluate_joint_retrieval_gate(true, 0.8f, bad, cfg);
        CHECK(!d2.fired && d2.c == 0.0f && d2.reason == JointGateReason::NonFiniteInput);
    }
    JointGateConfig bad_cfg = cfg;
    bad_cfg.n_ret = 0u;
    CHECK(evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, bad_cfg).reason == JointGateReason::InvalidConfig);
    bad_cfg = cfg;
    bad_cfg.n_ret = 9u;
    CHECK(evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, bad_cfg).reason == JointGateReason::InvalidConfig);
    bad_cfg = cfg;
    bad_cfg.tau_page = nan_v;
    CHECK(evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, bad_cfg).reason == JointGateReason::InvalidConfig);
    bad_cfg = cfg;
    bad_cfg.c_hi = 0.1f;
    bad_cfg.c_lo = 0.2f;
    CHECK(evaluate_joint_retrieval_gate(true, 1.0f, 1.0f, bad_cfg).reason == JointGateReason::InvalidConfig);

    // Score overload check.
    cfg.tau_hq = 0.5f;
    CHECK(!evaluate_joint_retrieval_gate_score(0.49f, 0.80f, cfg).fired);
    CHECK(evaluate_joint_retrieval_gate_score(0.50f, 0.20f, cfg).fired);
    CHECK(!evaluate_joint_retrieval_gate_score(0.50f, 0.1999f, cfg).fired);
}

void test_pillar3_k2v2_layout_and_quant() {
    // Exact byte layout & capacity ratios.
    CHECK(sizeof(K2V2Row) == 160u);
    CHECK(kK2V2PayloadBytes == 152u);
    CHECK(kK2V2RowBytes == 160u);
    CHECK(k2v2_payload_bytes(256u, 64u) == 152u);
    CHECK(k2v2_row_stride_bytes(256u, 64u) == 160u);
    CHECK(k2v2_payload_bytes(256u, 32u) == 176u);
    CHECK(k2v2_row_stride_bytes(256u, 32u) == 176u);
    CHECK(k2v2_row_stride_bytes(255u, 64u) == 0u);
    CHECK(k2v2_row_stride_bytes(256u, 48u) == 0u);
    CHECK(k2v2_row_stride_bytes(0u, 64u) == 0u);
    CHECK(std::fabs(k2v2_with_idx_ratio_vs_k4v2() - (232.0 / 328.0)) < 1e-12);
    CHECK(std::fabs(k2v2_row_saving_fraction_vs_k4v2() - 0.375) < 1e-12);

    // Zero & constant vectors.
    std::vector<float> k(kK2V2HeadDim, 0.0f), v(kK2V2HeadDim, 3.25f);
    std::vector<float> ku(kK2V2HeadDim, -1.0f), vu(kK2V2HeadDim, -1.0f);
    K2V2Row row{};
    CHECK(pack_k2v2_row(k.data(), v.data(), row));
    CHECK(unpack_k2v2_row(row, ku.data(), vu.data()));
    for (uint32_t i = 0; i < kK2V2HeadDim; ++i) {
        CHECK(ku[i] == 0.0f);
        CHECK(std::fabs(vu[i] - 3.25f) < 1e-3f);
    }

    // Fail-closed: null, NaN, Inf on pack; NaN, Inf, negative scale on unpack.
    CHECK(!pack_k2v2_row(nullptr, v.data(), row));
    CHECK(!pack_k2v2_row(k.data(), nullptr, row));
    CHECK(!unpack_k2v2_row(row, nullptr, vu.data()));
    CHECK(!unpack_k2v2_row(row, ku.data(), nullptr));

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (float bad : {nan_v, inf_v, -inf_v}) {
        k[100] = bad;
        CHECK(!pack_k2v2_row(k.data(), v.data(), row));
        k[100] = 0.0f;
        v[200] = bad;
        CHECK(!pack_k2v2_row(k.data(), v.data(), row));
        v[200] = 3.25f;
    }

    CHECK(pack_k2v2_row(k.data(), v.data(), row));
    K2V2Row bad_row = row;
    bad_row.k_scale_fp16[1] = 0x7E00u; // FP16 NaN
    CHECK(!unpack_k2v2_row(bad_row, ku.data(), vu.data()));
    bad_row = row;
    bad_row.v_scale_fp16[2] = 0x7C00u; // FP16 +Inf
    CHECK(!unpack_k2v2_row(bad_row, ku.data(), vu.data()));
    bad_row = row;
    bad_row.k_scale_fp16[0] = hf::pro7_sidecar::pro7_f32_to_fp16(-0.5f); // negative scale
    CHECK(!unpack_k2v2_row(bad_row, ku.data(), vu.data()));
    bad_row = row;
    bad_row.v_zp_fp16[3] = 0xFC00u; // FP16 -Inf
    CHECK(!unpack_k2v2_row(bad_row, ku.data(), vu.data()));

    // Unit-norm Gaussian vectors: mean cosine >= 0.89 (RMS-opt 2-bit ~ 0.938).
    std::mt19937 rng(9124u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sum_cos_k = 0.0;
    double sum_cos_v = 0.0;
    float min_cos_k = 1.0f;
    float min_cos_v = 1.0f;
    constexpr int kTrials = 256;
    for (int t = 0; t < kTrials; ++t) {
        for (uint32_t i = 0; i < kK2V2HeadDim; ++i) {
            k[i] = nd(rng);
            v[i] = nd(rng);
        }
        normalize(k, 0u, kK2V2HeadDim, 1.0f);
        normalize(v, 0u, kK2V2HeadDim, 1.0f);
        CHECK(pack_k2v2_row(k.data(), v.data(), row));
        CHECK(unpack_k2v2_row(row, ku.data(), vu.data()));
        const float ck = cosine_sim(k.data(), ku.data(), kK2V2HeadDim);
        const float cv = cosine_sim(v.data(), vu.data(), kK2V2HeadDim);
        sum_cos_k += ck;
        sum_cos_v += cv;
        if (ck < min_cos_k) min_cos_k = ck;
        if (cv < min_cos_v) min_cos_v = cv;
    }
    const double avg_cos_k = sum_cos_k / kTrials;
    const double avg_cos_v = sum_cos_v / kTrials;
    CHECK(avg_cos_k >= 0.89);
    CHECK(avg_cos_v >= 0.89);
    std::printf("[INFO] k2v2_gauss_%d: avg_cos_k=%.5f (min=%.5f) avg_cos_v=%.5f (min=%.5f)\n",
                kTrials, avg_cos_k, min_cos_k, avg_cos_v, min_cos_v);
}

void test_settings_registry_flags() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    uint32_t dups = 0u;
    bool found_page = false;
    bool found_gate = false;
    bool found_k2v2 = false;

    for (const auto& s : reg) {
        const std::string name(s.name);
        if (!seen.insert(name).second) {
            std::fprintf(stderr, "DUPLICATE setting: %s\n", s.name);
            ++dups;
        }
        if (name == "NEFON_PRO7_PAGE_SUMMARY_OUTLIER") {
            found_page = (s.type == hf::settings::Type::Bool &&
                          std::string(s.default_value) == "0");
        } else if (name == "NEFON_PRO7_JOINT_RETRIEVAL_GATE") {
            found_gate = (s.type == hf::settings::Type::Bool &&
                          std::string(s.default_value) == "0");
        } else if (name == "NEFON_PRO7_K2V2_COLD_LAYOUT") {
            found_k2v2 = (s.type == hf::settings::Type::Bool &&
                          std::string(s.default_value) == "0");
        }
    }
    CHECK(dups == 0u);
    CHECK(found_page);
    CHECK(found_gate);
    CHECK(found_k2v2);
    std::printf("[INFO] settings_registry: total=%zu dups=%u w144d_flags=3/3\n",
                reg.size(), dups);
}

} // namespace

int main() {
    test_pillar1_summary_basic_and_fail_closed();
    test_pillar1_and_2_recall_and_joint_gate();
    test_pillar3_k2v2_layout_and_quant();
    test_settings_registry_flags();
    std::printf("WAVE-144-D CPU tests: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
