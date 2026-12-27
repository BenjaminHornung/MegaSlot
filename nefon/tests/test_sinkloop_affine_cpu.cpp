// CPU-only tests for nemochonk_sinkloop_affine.hpp (no GPU, no network, no engine linkage).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include nefon/tests/test_sinkloop_affine_cpu.cpp
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include nefon/tests/test_sinkloop_affine_cpu.cpp

#include "nemochonk_sinkloop_affine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace hf::nemochonk::sinkloop;

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// 1. Span planner
// ---------------------------------------------------------------------------

static std::vector<float> make_attn(uint32_t n, uint32_t seed, std::vector<uint32_t>* needles) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> a(n);
    for (uint32_t i = 0; i < n; ++i) a[i] = std::floor(u(rng) * 200.f) / 200.f;  // plenty of exact ties
    if (needles) {
        needles->clear();
        for (uint32_t i = 0; i < n; ++i) {
            if (rng() % 50 == 0) {  // ~2 % high-attention needles
                a[i] = 10.f + u(rng);
                needles->push_back(i);
            }
        }
    }
    return a;
}

static void check_plan(uint32_t N, uint32_t tail, float rho, uint32_t seed) {
    std::vector<uint32_t> needles;
    const auto attn = make_attn(N, seed, &needles);
    PlanConfig cfg;
    cfg.bos_pin  = 4;
    cfg.tail_len = tail;
    cfg.rho      = rho;
    const auto plan = SinkLoopPrefillPlan::build(N, cfg, attn.data(), attn.size());
    CHECK(plan.status() == SinkLoopPrefillPlan::Status::Ok);
    CHECK(plan.valid());

    // Independent bitmap oracle: every position covered exactly once, 0 out-of-bounds.
    std::vector<uint8_t> cover(N, 0);
    bool oob = false;
    uint32_t bos = 0, tail_sz = 0, lazy = 0, shallow = 0;
    for (const Span& s : plan.spans()) {
        if (s.end > N || s.begin >= s.end) oob = true;
        for (uint32_t i = s.begin; i < std::min(s.end, N); ++i) ++cover[i];
        switch (s.kind) {
            case SpanKind::BosPin:     bos += s.size(); break;
            case SpanKind::Tail:       tail_sz += s.size(); break;
            case SpanKind::LazyDeepen: lazy += s.size(); break;
            case SpanKind::Shallow:    shallow += s.size(); break;
        }
    }
    CHECK(!oob);
    CHECK(std::all_of(cover.begin(), cover.end(), [](uint8_t c) { return c == 1; }));
    CHECK(plan.deep_tokens() + plan.shallow_tokens() == N);

    const uint32_t exp_bos  = std::min<uint32_t>(4, N);
    const uint32_t exp_tail = N > exp_bos ? std::min<uint32_t>(tail, N - exp_bos) : 0;
    const uint32_t cand     = N - exp_bos - exp_tail;
    const uint32_t exp_lazy = (rho > 0.f && cand > 0) ? SinkLoopPrefillPlan::select_count(cand, rho) : 0;
    CHECK(bos == exp_bos);
    CHECK(tail_sz == exp_tail);
    CHECK(lazy == exp_lazy);
    CHECK(plan.lazy_count() == exp_lazy);
    CHECK(shallow == cand - exp_lazy);
    if (exp_bos > 0) CHECK(plan.spans().front().kind == SpanKind::BosPin && plan.spans().front().begin == 0);
    if (exp_tail > 0) CHECK(plan.spans().back().kind == SpanKind::Tail && plan.spans().back().end == N);

    if (exp_lazy > 0) {
        // Selected positions are exactly the top-mass ones (ties -> lower position).
        float min_sel = 1e9f, max_unsel = -1e9f;
        std::set<uint32_t> selected;
        for (const Span& s : plan.spans()) {
            for (uint32_t i = s.begin; i < s.end; ++i) {
                if (s.kind == SpanKind::LazyDeepen) {
                    min_sel = std::min(min_sel, attn[i]);
                    selected.insert(i);
                } else if (s.kind == SpanKind::Shallow) {
                    max_unsel = std::max(max_unsel, attn[i]);
                }
            }
        }
        CHECK(shallow == 0 || min_sel >= max_unsel);
        std::vector<uint32_t> in_region;
        for (uint32_t p : needles) {
            if (p >= exp_bos && p < N - exp_tail) in_region.push_back(p);
        }
        if (in_region.size() <= exp_lazy) {  // every high-attention needle must be deepened
            for (uint32_t p : in_region) CHECK(selected.count(p) == 1);
        }
    } else {
        CHECK(lazy == 0);
    }
}

static void test_plans() {
    std::printf("[1] split-span planner\n");
    const uint32_t Ns[] = {0, 1, 4, 16, 512, 1024, 13743, 120000};
    uint32_t seed = 1;
    for (uint32_t N : Ns) {
        for (uint32_t tail : {512u, 1024u}) {
            for (float rho : {0.0f, 0.05f, 0.10f}) check_plan(N, tail, rho, seed++);
        }
    }
    // Extra edge shapes: adjacency of BOS/tail, tiny tails, large rho.
    for (uint32_t N : {2u, 3u, 5u, 6u, 8u, 40u, 513u, 516u, 517u, 1028u, 1029u}) {
        check_plan(N, 512, 0.10f, seed++);
        check_plan(N, 1024, 0.05f, seed++);
    }
    {
        const std::vector<float> a = make_attn(40, 9, nullptr);
        PlanConfig cfg{4, 8, 0.5f};
        const auto p = SinkLoopPrefillPlan::build(40, cfg, a.data(), a.size());
        CHECK(p.valid() && p.lazy_count() == 14);  // cand = 28, ceil(0.5 * 28)
    }
    {
        // Known layout: BOS [0,4), lazy {10,11,12} {20}, tail [92,100).
        std::vector<float> a(100, 0.f);
        for (uint32_t i : {10u, 11u, 12u, 20u}) a[i] = 5.f;
        PlanConfig cfg{4, 8, 0.0435f};  // cand = 88 -> ceil(3.83) = 4 picks
        const auto p = SinkLoopPrefillPlan::build(100, cfg, a.data(), a.size());
        const std::vector<Span> expect = {
            {0, 4, SpanKind::BosPin},      {4, 10, SpanKind::Shallow},    {10, 13, SpanKind::LazyDeepen},
            {13, 20, SpanKind::Shallow},   {20, 21, SpanKind::LazyDeepen}, {21, 92, SpanKind::Shallow},
            {92, 100, SpanKind::Tail}};
        bool same = p.spans().size() == expect.size();
        for (size_t i = 0; same && i < expect.size(); ++i) {
            const Span& x = p.spans()[i];
            same = x.begin == expect[i].begin && x.end == expect[i].end && x.kind == expect[i].kind;
        }
        CHECK(same);
        CHECK(p.valid());
    }
    // Fail-closed paths.
    {
        const std::vector<float> a = make_attn(1000, 5, nullptr);
        auto bad = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 512, 0.9f}, a.data(), a.size());
        CHECK(bad.status() == SinkLoopPrefillPlan::Status::BadConfig && bad.valid() &&
              bad.spans().size() == 1 && bad.spans()[0].kind == SpanKind::Shallow && bad.deep_tokens() == 0);
        bad = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 0, 0.05f}, a.data(), a.size());
        CHECK(bad.status() == SinkLoopPrefillPlan::Status::BadConfig && bad.valid());
        bad = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 512, std::nanf("")}, a.data(), a.size());
        CHECK(bad.status() == SinkLoopPrefillPlan::Status::BadConfig && bad.valid());
        bad = SinkLoopPrefillPlan::build(1000, PlanConfig{200, 512, 0.05f}, a.data(), a.size());
        CHECK(bad.status() == SinkLoopPrefillPlan::Status::BadConfig && bad.valid());
        auto noattn = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 512, 0.05f}, nullptr, 0);
        CHECK(noattn.status() == SinkLoopPrefillPlan::Status::BadAttention && noattn.valid() &&
              noattn.lazy_count() == 0 && noattn.deep_tokens() == 4 + 512);
        auto shortattn = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 512, 0.05f}, a.data(), 100);
        CHECK(shortattn.status() == SinkLoopPrefillPlan::Status::BadAttention && shortattn.valid());
        // NaN / Inf attention entries are never selected.
        std::vector<float> nanattn(1000, std::nanf(""));
        nanattn[100] = 1.f;
        nanattn[200] = 2.f;
        nanattn[300] = std::numeric_limits<float>::infinity();
        const auto np = SinkLoopPrefillPlan::build(1000, PlanConfig{4, 512, 0.05f}, nanattn.data(), nanattn.size());
        CHECK(np.valid() && np.lazy_count() == 2);
        bool only_finite = true;
        for (const Span& s : np.spans()) {
            if (s.kind == SpanKind::LazyDeepen && !(s.begin == 100 || s.begin == 200)) only_finite = false;
        }
        CHECK(only_finite);
    }
    // n = 0
    {
        const auto p = SinkLoopPrefillPlan::build(0, PlanConfig{}, nullptr, 0);
        CHECK(p.valid() && p.spans().empty() && p.deep_tokens() == 0);
    }
}

static void test_plan_mutations() {
    std::printf("[1b] negative mutation tests (planner)\n");
    const uint32_t N = 13743;
    const auto attn  = make_attn(N, 77, nullptr);
    const auto good  = SinkLoopPrefillPlan::build(N, PlanConfig{4, 512, 0.05f}, attn.data(), attn.size());
    CHECK(good.valid() && good.spans().size() >= 5);

    auto broken = [&](auto&& fn) {
        std::vector<Span> s = good.spans();
        fn(s);
        return validate_spans(s, N);
    };
    CHECK(!broken([](std::vector<Span>& s) { s[0].end += 1; }));                    // overlap
    CHECK(!broken([](std::vector<Span>& s) { s[2].begin -= 1; }));                  // overlap (other side)
    CHECK(!broken([](std::vector<Span>& s) { s.back().end = 13744; }));             // out of bounds
    CHECK(!broken([](std::vector<Span>& s) { s.erase(s.begin() + 2); }));           // gap
    CHECK(!broken([](std::vector<Span>& s) { s.back().end -= 1; }));                // uncovered tail token
    CHECK(!broken([](std::vector<Span>& s) { std::swap(s[1], s[2]); }));            // out of order
    CHECK(!broken([](std::vector<Span>& s) { s[1].end = s[1].begin; }));            // empty span
    CHECK(!broken([](std::vector<Span>& s) { s.push_back(s.back()); }));            // duplicated span
    CHECK(broken([](std::vector<Span>&) {}));                                       // control

    // A naive planner that forgets to clip BOS against the tail overlaps for N < tail_len.
    {
        const uint32_t n = 16, tail = 512;
        std::vector<Span> naive = {{0, 4, SpanKind::BosPin}, {n > tail ? n - tail : 0, n, SpanKind::Tail}};
        CHECK(!validate_spans(naive, n));
        const auto real = SinkLoopPrefillPlan::build(n, PlanConfig{4, tail, 0.1f}, nullptr, 0);
        CHECK(real.valid());
    }
    // Planner-internal fault injection through the test hook.
    {
        auto p = SinkLoopPrefillPlan::build(N, PlanConfig{4, 512, 0.05f}, attn.data(), attn.size());
        p.mutable_spans_for_test()[1].begin -= 1;
        CHECK(!p.valid());
    }
}

// ---------------------------------------------------------------------------
// 2. Affine calibration
// ---------------------------------------------------------------------------

static double rel_err(const std::vector<float>& est, const std::vector<double>& truth) {
    double num = 0, den = 0;
    for (size_t i = 0; i < truth.size(); ++i) {
        const double e = static_cast<double>(est[i]) - truth[i];
        num += e * e;
        den += truth[i] * truth[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

struct Synth {
    uint32_t D = 0, T = 0;
    std::vector<float> k1, k2, v1, v2;
    double alpha = 0, beta = 0;
    std::vector<double> b, d;
};

static Synth make_synth(uint32_t D, uint32_t T, double alpha, double beta, double noise, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Synth s;
    s.D = D; s.T = T; s.alpha = alpha; s.beta = beta;
    s.b.resize(D); s.d.resize(D);
    std::vector<double> mk(D), sk(D), mv(D), sv(D);
    for (uint32_t c = 0; c < D; ++c) {
        mk[c] = -5.0 + 10.0 * u(rng);
        sk[c] = 0.2 + 1.8 * u(rng);
        mv[c] = -3.0 + 6.0 * u(rng);
        sv[c] = 0.2 + 1.8 * u(rng);
        s.b[c] = -2.0 + 4.0 * u(rng);
        s.d[c] = -2.0 + 4.0 * u(rng);
    }
    s.k1.resize(size_t{D} * T); s.k2.resize(size_t{D} * T);
    s.v1.resize(size_t{D} * T); s.v2.resize(size_t{D} * T);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < D; ++c) {
            const size_t i = size_t{t} * D + c;
            const float k1 = static_cast<float>(mk[c] + sk[c] * g(rng));
            const float v1 = static_cast<float>(mv[c] + sv[c] * g(rng));
            s.k1[i] = k1;
            s.v1[i] = v1;
            s.k2[i] = static_cast<float>(alpha * static_cast<double>(k1) + s.b[c] + noise * g(rng));
            s.v2[i] = static_cast<float>(beta * static_cast<double>(v1) + s.d[c] + noise * g(rng));
        }
    }
    return s;
}

static CalibResult calibrate(const Synth& s) {
    AffineMomentCalibrator cal(s.D);
    // Stream in uneven chunks to exercise incremental accumulation.
    size_t row = 0;
    size_t chunk = 1;
    while (row < s.T) {
        const size_t n = std::min<size_t>(chunk, s.T - row);
        cal.add_rows(s.k1.data() + row * s.D, s.k2.data() + row * s.D, s.v1.data() + row * s.D,
                     s.v2.data() + row * s.D, n);
        row += n;
        chunk = chunk * 2 + 1;
    }
    return cal.finish();
}

static bool recovery_ok(const CalibResult& r, const Synth& s, double tol, double* worst = nullptr) {
    if (!r.ok()) return false;
    const double ea = std::fabs(static_cast<double>(r.params.alpha) - s.alpha) / s.alpha;
    const double eb = std::fabs(static_cast<double>(r.params.beta) - s.beta) / s.beta;
    const double ev = rel_err(r.params.b, s.b);
    const double ed = rel_err(r.params.d, s.d);
    if (worst) *worst = std::max({ea, eb, ev, ed});
    return ea < tol && eb < tol && ev < tol && ed < tol;
}

static void test_affine_recovery() {
    std::printf("[2] exact moment-matching recovery\n");
    for (uint32_t seed = 1; seed <= 6; ++seed) {
        const double alpha = 0.5 + 0.35 * seed;   // 0.85 .. 2.6
        const double beta  = 3.0 - 0.4 * seed;    // 2.6 .. 0.6
        const Synth s      = make_synth(128, 4096, alpha, beta, 0.0, 100 + seed);
        const CalibResult r = calibrate(s);
        double worst = 0;
        const bool ok = recovery_ok(r, s, 1e-5, &worst);
        std::printf("    seed %u alpha=%.3f beta=%.3f: worst rel_err = %.3e\n", seed, alpha, beta, worst);
        CHECK(ok);
        CHECK(r.params.valid());
    }
    // With uncorrelated noise the map is no longer recoverable, but the moments still match
    // exactly: per-channel mean and total variance of the mapped K=1 equal those of K=2.
    {
        const Synth s = make_synth(64, 8192, 1.37, 0.83, 0.3, 555);
        const CalibResult r = calibrate(s);
        CHECK(r.ok());
        std::vector<float> kh(s.k1.size()), vh(s.v1.size());
        r.params.apply_k_nope(s.k1.data(), kh.data(), s.T);
        r.params.apply_v(s.v1.data(), vh.data(), s.T);
        auto moments = [&](const std::vector<float>& x, std::vector<double>& mean) {
            mean.assign(s.D, 0.0);
            for (uint32_t t = 0; t < s.T; ++t)
                for (uint32_t c = 0; c < s.D; ++c) mean[c] += x[size_t{t} * s.D + c];
            for (auto& m : mean) m /= s.T;
            double var = 0;
            for (uint32_t t = 0; t < s.T; ++t)
                for (uint32_t c = 0; c < s.D; ++c) {
                    const double e = x[size_t{t} * s.D + c] - mean[c];
                    var += e * e;
                }
            return var;
        };
        std::vector<double> mkh, mk2, mvh, mv2;
        const double vkh = moments(kh, mkh), vk2 = moments(s.k2, mk2);
        const double vvh = moments(vh, mvh), vv2 = moments(s.v2, mv2);
        CHECK(std::fabs(vkh - vk2) / vk2 < 1e-5);
        CHECK(std::fabs(vvh - vv2) / vv2 < 1e-5);
        double worst_mean = 0;
        for (uint32_t c = 0; c < s.D; ++c) {
            worst_mean = std::max({worst_mean, std::fabs(mkh[c] - mk2[c]) / (1.0 + std::fabs(mk2[c])),
                                   std::fabs(mvh[c] - mv2[c]) / (1.0 + std::fabs(mv2[c]))});
        }
        std::printf("    noisy: var rel err k=%.2e v=%.2e, worst mean err %.2e\n",
                    std::fabs(vkh - vk2) / vk2, std::fabs(vvh - vv2) / vv2, worst_mean);
        CHECK(worst_mean < 1e-5);
    }
    // Fail-closed calibration outcomes all return the identity.
    {
        const Synth s = make_synth(16, 256, 6.0, 1.0, 0.0, 9);  // alpha out of [0.1, 4]
        const CalibResult r = calibrate(s);
        CHECK(r.status == CalibStatus::OutOfRange && r.params.is_identity() && r.params.valid(true));
        const Synth s2 = make_synth(16, 256, 0.05, 1.0, 0.0, 10);
        CHECK(calibrate(s2).status == CalibStatus::OutOfRange);
        const Synth s3 = make_synth(16, 256, 1.0, 5.0, 0.0, 11);  // beta out of range
        CHECK(calibrate(s3).status == CalibStatus::OutOfRange);

        AffineMomentCalibrator empty(8);
        CHECK(empty.finish().status == CalibStatus::TooFewSamples && empty.finish().params.is_identity());
        std::vector<float> z(8 * 10, 3.0f);
        AffineMomentCalibrator cst(8);
        cst.add_rows(z.data(), z.data(), z.data(), z.data(), 10);
        CHECK(cst.finish().status == CalibStatus::Degenerate && cst.finish().params.is_identity());
        Synth bad = make_synth(8, 64, 1.2, 0.9, 0.0, 12);
        bad.k2[17] = std::numeric_limits<float>::infinity();
        const CalibResult rb = calibrate(bad);
        CHECK(rb.status == CalibStatus::NonFinite && rb.params.is_identity());
        bad = make_synth(8, 64, 1.2, 0.9, 0.0, 13);
        bad.v1[3] = std::nanf("");
        CHECK(calibrate(bad).status == CalibStatus::NonFinite);
        AffineMomentCalibrator nul(8);
        nul.add_rows(nullptr, z.data(), z.data(), z.data(), 1);
        CHECK(nul.finish().status == CalibStatus::NonFinite);
    }
}

static void test_affine_identity_and_validation() {
    std::printf("[2b] step-0 identity + fail-closed validation\n");
    const uint32_t D = 96, T = 300;
    const Synth s = make_synth(D, T, 1.0, 1.0, 0.1, 21);
    const auto id = SinkLoopAffineParams::identity(D);
    CHECK(id.is_identity() && id.valid() && id.valid(true));
    std::vector<float> ko(s.k1.size()), vo(s.v1.size());
    id.apply_k_nope(s.k1.data(), ko.data(), T);
    id.apply_v(s.v1.data(), vo.data(), T);
    double maxd = 0;
    for (size_t i = 0; i < ko.size(); ++i) {
        maxd = std::max({maxd, std::fabs(static_cast<double>(ko[i]) - s.k1[i]),
                         std::fabs(static_cast<double>(vo[i]) - s.v1[i])});
    }
    std::printf("    step-0 max |out - in| = %.6f\n", maxd);
    CHECK(maxd == 0.0);
    // In-place application is also exact.
    std::vector<float> inplace = s.k1;
    id.apply_k_nope(inplace.data(), inplace.data(), T);
    CHECK(inplace == s.k1);

    auto with = [&](auto&& fn) {
        SinkLoopAffineParams p = SinkLoopAffineParams::identity(D);
        fn(p);
        return p;
    };
    CHECK(!with([](SinkLoopAffineParams& p) { p.alpha = 0.05f; }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.alpha = 4.01f; }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.beta = 0.09f; }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.beta = 5.f; }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.alpha = std::nanf(""); }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.beta = std::numeric_limits<float>::infinity(); }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.b[5] = std::nanf(""); }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.d[7] = -std::numeric_limits<float>::infinity(); }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.b.pop_back(); }).valid());
    CHECK(!with([](SinkLoopAffineParams& p) { p.d.push_back(0.f); }).valid());
    CHECK(!SinkLoopAffineParams{}.valid());  // dim 0
    CHECK(with([](SinkLoopAffineParams& p) { p.alpha = 0.1f; p.beta = 4.0f; }).valid());  // inclusive bounds
    // Non-identity params are valid but rejected by the step-0 identity gate.
    const auto nonid = with([](SinkLoopAffineParams& p) { p.alpha = 1.0001f; });
    CHECK(nonid.valid() && !nonid.valid(true) && !nonid.is_identity());
    CHECK(!with([](SinkLoopAffineParams& p) { p.b[0] = 1e-9f; }).valid(true));

    auto bank = SinkLoopAffineBank::identity(8, D);
    CHECK(bank.valid() && bank.valid(true));
    bank.layers[5].alpha = 2.0f;
    CHECK(bank.valid() && !bank.valid(true));
    bank.layers[3].beta = 9.f;
    CHECK(!bank.valid());
    CHECK(!SinkLoopAffineBank{}.valid());
}

static void test_rope_hook() {
    std::printf("[2c] RoPE rotation hook (portability)\n");
    const uint32_t D = 16, T = 20;
    Synth s = make_synth(D, T, 1.4, 0.9, 0.0, 31);
    const CalibResult r = calibrate(s);
    CHECK(r.ok());
    std::vector<uint32_t> pos(T);
    for (uint32_t t = 0; t < T; ++t) pos[t] = 100 + 7 * t;

    auto identity_rot = [&](uint32_t, const float* b, float* out) {
        for (uint32_t c = 0; c < D; ++c) out[c] = b[c];
    };
    std::vector<float> a(s.k1.size()), n(s.k1.size());
    r.params.apply_k_rope(s.k1.data(), a.data(), T, pos.data(), identity_rot);
    r.params.apply_k_nope(s.k1.data(), n.data(), T);
    CHECK(a == n);  // R_t = I  <=>  NoPE

    auto rot = [&](uint32_t p, const float* b, float* out) {
        for (uint32_t i = 0; i < D / 2; ++i) {
            const double th = static_cast<double>(p) * std::pow(10000.0, -2.0 * i / D);
            const double cs = std::cos(th), sn = std::sin(th);
            out[2 * i]     = static_cast<float>(cs * b[2 * i] - sn * b[2 * i + 1]);
            out[2 * i + 1] = static_cast<float>(sn * b[2 * i] + cs * b[2 * i + 1]);
        }
    };
    r.params.apply_k_rope(s.k1.data(), a.data(), T, pos.data(), rot);
    double worst = 0;
    std::vector<float> rb(D);
    for (uint32_t t = 0; t < T; ++t) {
        rot(pos[t], r.params.b.data(), rb.data());
        for (uint32_t c = 0; c < D; ++c) {
            const double want = static_cast<double>(r.params.alpha) * s.k1[size_t{t} * D + c] + rb[c];
            worst = std::max(worst, std::fabs(want - a[size_t{t} * D + c]));
        }
    }
    CHECK(worst < 1e-5);
    CHECK(a != n);  // the rotation actually changed the offset term
    // Rotation preserves |b|: sanity for the hook contract.
    double nb = 0, nr = 0;
    rot(12345, r.params.b.data(), rb.data());
    for (uint32_t c = 0; c < D; ++c) { nb += r.params.b[c] * r.params.b[c]; nr += rb[c] * rb[c]; }
    CHECK(std::fabs(nb - nr) / nb < 1e-5);
}

static void test_affine_mutations() {
    std::printf("[2d] negative mutation tests (calibration)\n");
    const Synth s = make_synth(128, 4096, 1.37, 0.83, 0.0, 71);
    const CalibResult good = calibrate(s);
    CHECK(recovery_ok(good, s, 1e-5));
    auto mutated = [&](auto&& fn) {
        CalibResult m = good;
        fn(m.params);
        return recovery_ok(m, s, 1e-5);
    };
    CHECK(!mutated([](SinkLoopAffineParams& p) { p.alpha *= 1.001f; }));
    CHECK(!mutated([](SinkLoopAffineParams& p) { p.beta *= 0.999f; }));
    CHECK(!mutated([](SinkLoopAffineParams& p) { p.b[3] += 0.01f; }));
    CHECK(!mutated([](SinkLoopAffineParams& p) { p.d[100] -= 0.01f; }));
    CHECK(!mutated([](SinkLoopAffineParams& p) { p = SinkLoopAffineParams::identity(p.dim); }));
    CHECK(!mutated([](SinkLoopAffineParams& p) { std::swap(p.b, p.d); }));
    CHECK(mutated([](SinkLoopAffineParams&) {}));
    // A calibrator that drops the variance term (mean-only shift) is rejected by the same oracle.
    {
        CalibResult mean_only = good;
        mean_only.params.alpha = 1.0f;
        CHECK(!recovery_ok(mean_only, s, 1e-5));
    }
}

// ---------------------------------------------------------------------------
// 3. Class-keyed prefix mix-in
// ---------------------------------------------------------------------------

using Mixer = Hash128 (*)(Hash128, const LoopClassKey&);

static Hash128 broken_ignore_class(Hash128 h, const LoopClassKey&) { return Hash128{detail::fmix64(h.lo), detail::fmix64(h.hi)}; }
static Hash128 broken_ignore_tail(Hash128 h, const LoopClassKey& k) {
    LoopClassKey c = k;
    c.tail_len = 0;
    return mix_loop_writer_class(h, c);
}
static Hash128 broken_ignore_rho(Hash128 h, const LoopClassKey& k) {
    LoopClassKey c = k;
    c.rho_permille = 0;
    return mix_loop_writer_class(h, c);
}
static Hash128 broken_k1_unmixed(Hash128 h, const LoopClassKey& k) {
    if (k.cls == LoopWriterClass::K1) return h;  // K=1 aliases the raw prefix hash
    return mix_loop_writer_class(h, k);
}
static Hash128 broken_xor_only(Hash128 h, const LoopClassKey& k) {
    return Hash128{h.lo ^ static_cast<uint64_t>(k.cls), h.hi};  // collides across prefixes
}

static std::vector<LoopClassKey> all_class_keys() {
    std::vector<LoopClassKey> v;
    LoopClassKey k;
    k.cls = LoopWriterClass::K1; v.push_back(k);
    k.cls = LoopWriterClass::TailK2; k.tail_len = 512; v.push_back(k);
    k.tail_len = 1024; v.push_back(k);
    v.push_back(LoopClassKey::sinkloop(4, 512, 0.05f));
    v.push_back(LoopClassKey::sinkloop(4, 512, 0.10f));
    v.push_back(LoopClassKey::sinkloop(4, 1024, 0.05f));
    v.push_back(LoopClassKey::sinkloop(0, 512, 0.05f));
    k = LoopClassKey{}; k.cls = LoopWriterClass::FullK2; v.push_back(k);
    return v;
}

// True iff no two DISTINCT class keys alias on any prefix, and no class output equals the raw
// prefix hash. Also requires distinct prefixes to stay distinct within a class.
static bool no_class_alias(Mixer mix, size_t prefixes) {
    std::mt19937_64 rng(0xC0FFEE);
    const auto keys = all_class_keys();
    std::vector<Hash128> outs;
    outs.reserve(prefixes * keys.size());
    for (size_t i = 0; i < prefixes; ++i) {
        const Hash128 h{rng(), rng()};
        for (const auto& k : keys) {
            const Hash128 o = mix(h, k);
            if (o == h) return false;
            outs.push_back(o);
        }
    }
    std::sort(outs.begin(), outs.end());
    return std::adjacent_find(outs.begin(), outs.end()) == outs.end();
}

static int popcount128(Hash128 a, Hash128 b) {
    return __builtin_popcountll(a.lo ^ b.lo) + __builtin_popcountll(a.hi ^ b.hi);
}

static void test_class_keys() {
    std::printf("[3] class-keyed prefix cache mix-in\n");
    CHECK(no_class_alias(&mix_loop_writer_class, 20000));  // 160 000 outputs, 0 collisions

    // Canonicalisation: parameters that cannot change a class do not split its cache entries.
    {
        const Hash128 h{0x1234567890abcdefull, 0xfedcba0987654321ull};
        LoopClassKey a, b;
        a.cls = b.cls = LoopWriterClass::K1;
        b.tail_len = 1024; b.bos_pin = 4; b.rho_permille = 50;
        CHECK(a == b && mix_loop_writer_class(h, a) == mix_loop_writer_class(h, b));
        a.cls = b.cls = LoopWriterClass::FullK2;
        CHECK(mix_loop_writer_class(h, a) == mix_loop_writer_class(h, b));
        a.cls = b.cls = LoopWriterClass::TailK2;
        a.tail_len = b.tail_len = 512; b.bos_pin = 9; b.rho_permille = 77;
        CHECK(mix_loop_writer_class(h, a) == mix_loop_writer_class(h, b));
        b.tail_len = 1024;
        CHECK(a != b && mix_loop_writer_class(h, a) != mix_loop_writer_class(h, b));
        CHECK(mix_loop_writer_class(h, LoopWriterClass::K1) != mix_loop_writer_class(h, LoopWriterClass::FullK2));
        CHECK(mix_loop_writer_class(h, LoopWriterClass::TailK2) != mix_loop_writer_class(h, LoopWriterClass::SinkLoopK2));
        CHECK(mix_loop_writer_class(h, LoopWriterClass::K1) == mix_loop_writer_class(h, LoopWriterClass::K1));  // deterministic
        // Zero prefix hash is not a fixed point.
        CHECK(mix_loop_writer_class(Hash128{}, LoopWriterClass::K1) != Hash128{});
    }
    // Avalanche: class change and 1-bit prefix change both flip ~64 of 128 bits.
    {
        std::mt19937_64 rng(77);
        const size_t n = 20000;
        double sum_cls = 0, sum_bit = 0;
        const auto keys = all_class_keys();
        for (size_t i = 0; i < n; ++i) {
            const Hash128 h{rng(), rng()};
            const Hash128 a = mix_loop_writer_class(h, keys[0]);
            const Hash128 c = mix_loop_writer_class(h, keys[3]);
            sum_cls += popcount128(a, c);
            Hash128 h2 = h;
            h2.lo ^= 1ull << (i % 64);
            sum_bit += popcount128(mix_loop_writer_class(h, keys[3]), mix_loop_writer_class(h2, keys[3]));
        }
        const double mc = sum_cls / n, mb = sum_bit / n;
        std::printf("    avalanche: class flip %.2f / 128 bits, prefix 1-bit flip %.2f / 128 bits\n", mc, mb);
        CHECK(mc > 60.0 && mc < 68.0);
        CHECK(mb > 60.0 && mb < 68.0);
    }
    // Sequential prefix ids (the realistic low-entropy case) must not collide either.
    {
        std::set<Hash128> seen;
        const auto keys = all_class_keys();
        for (uint64_t i = 0; i < 20000; ++i) {
            for (const auto& k : keys) seen.insert(mix_loop_writer_class(Hash128{i, 0}, k));
        }
        CHECK(seen.size() == 20000 * keys.size());
    }
    // Mutation tests: every broken mixer MUST be caught by the same alias oracle.
    CHECK(!no_class_alias(&broken_ignore_class, 2000));
    CHECK(!no_class_alias(&broken_ignore_tail, 2000));
    CHECK(!no_class_alias(&broken_ignore_rho, 2000));
    CHECK(!no_class_alias(&broken_k1_unmixed, 2000));
    CHECK(!no_class_alias(&broken_xor_only, 2000));
}

// ---------------------------------------------------------------------------

int main() {
    test_plans();
    test_plan_mutations();
    test_affine_recovery();
    test_affine_identity_and_validation();
    test_rope_hook();
    test_affine_mutations();
    test_class_keys();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILED\n");
    return 1;
}
