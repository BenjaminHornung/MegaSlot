// Wave-77 Track 3 CPU unit tests (0% GPU, ASan/UBSan clean):
//   1. Opus #19 Invention 5B Multiplicity KV:
//      - merge_exact: identical (K, V) merged with +ln(2) / +ln(m) -> < 1e-6 error vs unmerged exact softmax
//      - mean_merge_second_order: perturbed entries with dist < 0.5 -> relative attention error < 0.03
//      - uint8_t multiplicity saturation at 255 (never overflows, zero mutation when saturated)
//      - MultiplicityKvShadowTracker telemetry accuracy (shadow_only immutability, mergeable fraction,
//        KV compression ratio, mean/p95 dist, simulated attention error, active mode)
//      - kv_l2_dist fail-closed checks (null, dim=0, NaN/Inf)
//   2. lora_rows.cuh INT8 bit-exactness (grouped pow2/non-pow2 & ungrouped, add & Relu2Wht, M=1..8)
//      verified bit-for-bit against old_lora_kernels.hpp.

#include "cpu_lanes.hpp"

struct __nv_bfloat16 { uint16_t bits; };
struct __nv_bfloat162 { uint16_t x, y; };
static inline float __bfloat162float(__nv_bfloat16 v) { return __uint_as_float(uint32_t(v.bits) << 16); }
static inline float2 __bfloat1622float2(__nv_bfloat162 v) {
    return {__uint_as_float(uint32_t(v.x) << 16), __uint_as_float(uint32_t(v.y) << 16)};
}
static inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
template <typename T> static inline T __ldg(const T* p) { return *p; }

#include "lora_rows.cuh"
#include "nemochonk_multiplicity_kv.hpp"
#include "old_lora_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace mkv = hf::nemochonk::mult_kv;

namespace {

int g_checks = 0;
int g_fail   = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void test_merge_exact_theorem() {
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr size_t kDim = 32u;
    constexpr size_t kBaseCtx = 12u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    mkv::MultiplicityKvSlotMeta m1;
    CHECK(m1.mult == 1u);
    CHECK(m1.log_mult() == 0.0f);

    mkv::MultiplicityKvSlotMeta m2{2u};
    CHECK(std::fabs(m2.log_mult() - std::log(2.0f)) <= 1e-6f);

    float max_err = 0.0f;
    float min_no_bias_err = std::numeric_limits<float>::infinity();

    for (int trial = 0; trial < 32; ++trial) {
        std::vector<float> k_ctx(kBaseCtx * kDim), v_ctx(kBaseCtx * kDim), q(kDim);
        for (float& x : k_ctx) x = nd(rng);
        for (float& x : v_ctx) x = nd(rng);
        for (float& x : q) x = nd(rng);

        // Duplicate slot s = trial % kBaseCtx identically in the unmerged context.
        const size_t s = static_cast<size_t>(trial) % kBaseCtx;
        std::vector<float> k_unmerged = k_ctx;
        std::vector<float> v_unmerged = v_ctx;
        k_unmerged.insert(k_unmerged.end(), k_ctx.begin() + static_cast<std::ptrdiff_t>(s * kDim),
                          k_ctx.begin() + static_cast<std::ptrdiff_t>((s + 1u) * kDim));
        v_unmerged.insert(v_unmerged.end(), v_ctx.begin() + static_cast<std::ptrdiff_t>(s * kDim),
                          v_ctx.begin() + static_cast<std::ptrdiff_t>((s + 1u) * kDim));

        // Merge via exact running mean -> stays identical with mult = 2 (+ln(2)).
        std::vector<float> k_merged = k_ctx;
        std::vector<float> v_merged = v_ctx;
        std::vector<uint8_t> mults(kBaseCtx, uint8_t{1});
        mkv::MultiplicityKvSlotMeta meta{1u};
        CHECK(mkv::merge_kv_running_mean(
            k_merged.data() + s * kDim, v_merged.data() + s * kDim,
            k_ctx.data() + s * kDim, v_ctx.data() + s * kDim,
            kDim, kDim, meta));
        CHECK(meta.mult == 2u);
        mults[s] = meta.mult;

        std::vector<float> out_ref(kDim), out_merged(kDim), out_nobias(kDim);
        CHECK(mkv::attention_with_multiplicity(q.data(), k_unmerged.data(), v_unmerged.data(),
                                               nullptr, kBaseCtx + 1u, kDim, scale, out_ref.data(), true));
        CHECK(mkv::attention_with_multiplicity(q.data(), k_merged.data(), v_merged.data(),
                                               mults.data(), kBaseCtx, kDim, scale, out_merged.data(), true));
        CHECK(mkv::attention_with_multiplicity(q.data(), k_merged.data(), v_merged.data(),
                                               mults.data(), kBaseCtx, kDim, scale, out_nobias.data(), false));

        const float err = max_abs_diff(out_ref, out_merged);
        const float nb_err = max_abs_diff(out_ref, out_nobias);
        max_err = std::max(max_err, err);
        min_no_bias_err = std::min(min_no_bias_err, nb_err);
        CHECK(err < 1e-6f);
    }

    CHECK(min_no_bias_err > 1e-4f);
    std::printf("[merge_exact] 32 trials max_abs_err=%.3e min_nobias_err=%.3e\n", max_err, min_no_bias_err);
}

void test_mean_merge_second_order_bound() {
    std::mt19937 rng(770055u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr size_t kDim = 32u;
    constexpr size_t kCtx = 24u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    double max_rel_err = 0.0;
    double sum_rel_err = 0.0;
    constexpr int kTrials = 40;

    for (int trial = 0; trial < kTrials; ++trial) {
        std::vector<float> k_ctx(kCtx * kDim), v_ctx(kCtx * kDim), q(kDim);
        for (float& x : k_ctx) x = nd(rng);
        for (float& x : v_ctx) x = nd(rng);
        for (float& x : q) x = nd(rng);

        const size_t s = static_cast<size_t>(trial) % kCtx;
        std::vector<float> dk(kDim), dv(kDim);
        double norm_sq = 0.0;
        for (size_t d = 0; d < kDim; ++d) {
            dk[d] = nd(rng);
            dv[d] = nd(rng);
            norm_sq += static_cast<double>(dk[d]) * dk[d] + static_cast<double>(dv[d]) * dv[d];
        }
        // Perturb so L2 distance is in (0.30, 0.48) < 0.5 threshold.
        const double target_dist = 0.45;
        const float factor = static_cast<float>(target_dist / std::sqrt(norm_sq));
        std::vector<float> k_t(kDim), v_t(kDim);
        for (size_t d = 0; d < kDim; ++d) {
            k_t[d] = k_ctx[s * kDim + d] + dk[d] * factor;
            v_t[d] = v_ctx[s * kDim + d] + dv[d] * factor;
        }
        const float dist = mkv::kv_l2_dist(k_t.data(), v_t.data(),
                                           k_ctx.data() + s * kDim, v_ctx.data() + s * kDim, kDim, kDim);
        CHECK(dist > 0.4f && dist < 0.5f);

        std::vector<float> k_unmerged = k_ctx;
        std::vector<float> v_unmerged = v_ctx;
        k_unmerged.insert(k_unmerged.end(), k_t.begin(), k_t.end());
        v_unmerged.insert(v_unmerged.end(), v_t.begin(), v_t.end());

        std::vector<float> k_merged = k_ctx;
        std::vector<float> v_merged = v_ctx;
        std::vector<uint8_t> mults(kCtx, uint8_t{1});
        mkv::MultiplicityKvSlotMeta meta{1u};
        CHECK(mkv::merge_kv_running_mean(
            k_merged.data() + s * kDim, v_merged.data() + s * kDim,
            k_t.data(), v_t.data(), kDim, kDim, meta));
        mults[s] = meta.mult;

        std::vector<float> out_ref(kDim), out_mrg(kDim);
        CHECK(mkv::attention_with_multiplicity(q.data(), k_unmerged.data(), v_unmerged.data(),
                                               nullptr, kCtx + 1u, kDim, scale, out_ref.data(), true));
        CHECK(mkv::attention_with_multiplicity(q.data(), k_merged.data(), v_merged.data(),
                                               mults.data(), kCtx, kDim, scale, out_mrg.data(), true));

        const double rel_err = mkv::relative_l2_error(out_ref.data(), out_mrg.data(), kDim);
        max_rel_err = std::max(max_rel_err, rel_err);
        sum_rel_err += rel_err;
        CHECK(rel_err < 0.03);
    }
    std::printf("[mean_merge_second_order] %d trials mean_rel_err=%.5f max_rel_err=%.5f (< 0.03)\n",
                kTrials, sum_rel_err / kTrials, max_rel_err);
}

void test_saturation_and_shadow_tracker() {
    constexpr size_t kDk = 16u, kDv = 12u;
    std::vector<float> k_s(kDk, 1.0f), v_s(kDv, -2.0f);
    std::vector<float> k_t(kDk, 1.01f), v_t(kDv, -1.99f);
    std::vector<float> k_far(kDk, 3.0f), v_far(kDv, 4.0f);

    // 1. uint8_t saturation at 255.
    mkv::MultiplicityKvSlotMeta meta{1u};
    for (uint32_t step = 2u; step <= 255u; ++step) {
        CHECK(mkv::merge_kv_running_mean(k_s.data(), v_s.data(), k_t.data(), v_t.data(), kDk, kDv, meta));
        CHECK(meta.mult == static_cast<uint8_t>(step));
    }
    const std::vector<float> k_snap = k_s, v_snap = v_s;
    CHECK(!meta.can_merge(255u));
    CHECK(!meta.increment_saturating(255u));
    CHECK(!mkv::merge_kv_running_mean(k_s.data(), v_s.data(), k_far.data(), v_far.data(), kDk, kDv, meta));
    CHECK(meta.mult == 255u);
    CHECK(k_s == k_snap && v_s == v_snap);

    // 2. Fail-closed kv_l2_dist checks.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> k_nan = k_t;
    k_nan[3] = qnan;
    CHECK(std::isinf(mkv::kv_l2_dist(nullptr, v_t.data(), k_s.data(), v_s.data(), kDk, kDv)));
    CHECK(std::isinf(mkv::kv_l2_dist(k_t.data(), v_t.data(), k_s.data(), v_s.data(), 0u, kDv)));
    CHECK(std::isinf(mkv::kv_l2_dist(k_nan.data(), v_t.data(), k_s.data(), v_s.data(), kDk, kDv)));

    // 3. Shadow tracker: shadow_only=true must not mutate KV; telemetry matches exact counts.
    mkv::MultiplicityShadowConfig scfg;
    scfg.match_len_min = 16u;
    scfg.dist_thresh   = 0.5f;
    scfg.max_mult      = 255u;
    scfg.shadow_only   = true;
    mkv::MultiplicityKvShadowTracker tracker(scfg);
    CHECK(tracker.config().shadow_only);

    constexpr size_t kDim = 16u;
    constexpr size_t kCtx = 8u;
    std::mt19937 rng(99u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> ctx_k(kCtx * kDim), ctx_v(kCtx * kDim), q(kDim);
    for (float& x : ctx_k) x = nd(rng);
    for (float& x : ctx_v) x = nd(rng);
    for (float& x : q) x = nd(rng);
    const std::vector<float> ctx_k_orig = ctx_k, ctx_v_orig = ctx_v;

    // 100 observations:
    //   0..39: match_len < 16 (not SAM hits)
    //   40..89: match_len >= 16, dist = 0.05..0.40 (50 mergeable hits, with attn error sim)
    //   90..99: match_len >= 16, dist > 1.0 (10 rejected SAM hits)
    std::vector<float> dist_expected;
    for (int i = 0; i < 100; ++i) {
        if (i < 40) {
            CHECK(!tracker.observe(8, 0u, ctx_k.data(), ctx_v.data(), ctx_k.data(), ctx_v.data(), kDim, kDim));
        } else if (i < 90) {
            const float d_target = 0.05f + 0.007f * static_cast<float>(i - 40);
            std::vector<float> kt(ctx_k.begin(), ctx_k.begin() + static_cast<std::ptrdiff_t>(kDim));
            kt[0] += d_target;
            dist_expected.push_back(d_target);
            CHECK(tracker.observe(20, 0u, kt.data(), ctx_v.data(), ctx_k.data(), ctx_v.data(), kDim, kDim,
                                  q.data(), ctx_k.data(), ctx_v.data(), kCtx, 0.25f));
        } else {
            std::vector<float> kt(ctx_k.begin(), ctx_k.begin() + static_cast<std::ptrdiff_t>(kDim));
            kt[0] += 1.5f;
            dist_expected.push_back(1.5f);
            CHECK(!tracker.observe(20, 0u, kt.data(), ctx_v.data(), ctx_k.data(), ctx_v.data(), kDim, kDim));
        }
    }
    CHECK(ctx_k == ctx_k_orig && ctx_v == ctx_v_orig);
    CHECK(tracker.slot_meta(0u).mult == 1u);

    const auto snap = tracker.snapshot();
    CHECK(snap.total_tokens == 100u);
    CHECK(snap.sam_hits == 60u);
    CHECK(snap.mergeable_hits == 50u);
    CHECK(snap.saturated_hits == 0u);
    CHECK(snap.invalid_hits == 0u);
    CHECK(snap.attn_err_samples == 50u);
    CHECK(std::fabs(snap.mergeable_fraction - 0.5) < 1e-12);
    CHECK(std::fabs(snap.kv_compression_ratio - 2.0) < 1e-12);
    CHECK(snap.max_attn_rel_err < 0.03);

    double sum_d = 0.0;
    for (float x : dist_expected) sum_d += x;
    std::sort(dist_expected.begin(), dist_expected.end());
    const double pos = 0.95 * static_cast<double>(dist_expected.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1u, dist_expected.size() - 1u);
    const double exp_p95 = dist_expected[lo] * (1.0 - (pos - lo)) + dist_expected[hi] * (pos - lo);
    CHECK(std::fabs(snap.mean_dist - sum_d / dist_expected.size()) < 1e-4);
    CHECK(std::fabs(snap.p95_dist - exp_p95) < 1e-4);

    // 4. Active mode respects max_mult saturation and updates running mean.
    scfg.shadow_only = false;
    scfg.max_mult    = 3u;
    mkv::MultiplicityKvShadowTracker active(scfg);
    std::vector<float> mk(kDim, 1.0f), mv(kDim, 2.0f), tk(kDim, 1.05f), tv(kDim, 2.05f);
    CHECK(active.observe_or_merge(16, 2u, tk.data(), tv.data(), mk.data(), mv.data(), kDim, kDim));
    CHECK(active.slot_meta(2u).mult == 2u);
    CHECK(std::fabs(mk[0] - 1.025f) < 1e-6f);
    CHECK(active.observe_or_merge(16, 2u, tk.data(), tv.data(), mk.data(), mv.data(), kDim, kDim));
    CHECK(active.slot_meta(2u).mult == 3u);
    const std::vector<float> mk_sat = mk, mv_sat = mv;
    CHECK(!active.observe_or_merge(16, 2u, tk.data(), tv.data(), mk.data(), mv.data(), kDim, kDim));
    CHECK(active.snapshot().saturated_hits == 1u);
    CHECK(mk == mk_sat && mv == mv_sat);

    std::printf("[shadow_tracker] mergeable=%.2f comp=%.2fx mean_d=%.4f p95_d=%.4f max_attn_err=%.5f\n",
                snap.mergeable_fraction, snap.kv_compression_ratio,
                snap.mean_dist, snap.p95_dist, snap.max_attn_rel_err);
}

void test_lora_rows_int8_bit_exact() {
    std::mt19937 rng(20260428u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int Ms[] = {1, 2, 3, 4, 6, 8};
    const int ranks[] = {1, 13, 32, 64};
    const int a_groups[] = {0, 128, 64, 96, 4};
    const int b_groups[] = {0, 128, 32, 100, 6};

    int cases = 0;
    for (int kind : {int(hf::LoraTail::Int8), int(hf::LoraTail::Int8 | hf::LoraTail::Relu2Wht | hf::LoraTail::KeepAct)}) {
        for (int grp_idx = 0; grp_idx < 5; ++grp_idx) {
            const int ag = a_groups[grp_idx];
            const int bg = b_groups[grp_idx];
            for (int M : Ms) {
                for (int rank : ranks) {
                    const int in_dim = (grp_idx == 3) ? 1000 : ((grp_idx == 0 && M == 4) ? 3072 : 768);
                    const int out_dim = 256;
                    const int stride = 64;
                    const float clamp = (rank & 1) ? 3.7f : 0.0f;

                    std::vector<float> x(size_t(M) * in_dim), y0(size_t(M) * out_dim);
                    std::vector<int8_t> a8(size_t(rank) * in_dim), b8(size_t(rank) * out_dim);
                    std::vector<float> a_sc(rank), b_sc(rank), a_gsc, b_gsc;
                    std::vector<uint16_t> suh(out_dim);
                    std::vector<uint8_t> phase(M);

                    for (float& v : x) v = nd(rng);
                    for (float& v : y0) v = nd(rng);
                    for (int8_t& v : a8) v = int8_t(int(rng() % 255u) - 127);
                    for (int8_t& v : b8) v = int8_t(int(rng() % 255u) - 127);
                    for (int r = 0; r < rank; ++r) {
                        a_sc[r] = 0.01f * std::fabs(nd(rng));
                        b_sc[r] = 0.01f * nd(rng);
                    }
                    if (ag > 0) {
                        a_gsc.resize(size_t(rank) * size_t((in_dim + ag - 1) / ag));
                        for (float& v : a_gsc) v = 0.01f * std::fabs(nd(rng));
                    }
                    if (bg > 0) {
                        b_gsc.resize(size_t(rank) * size_t((out_dim + bg - 1) / bg));
                        for (float& v : b_gsc) v = 0.02f * std::fabs(nd(rng));
                    }
                    for (uint16_t& v : suh) v = float_to_half((rng() & 1u) ? 1.0f : -1.0f);
                    for (uint8_t& v : phase) v = uint8_t(rng() % 3u);

                    old_lora::RuntimeLoRAInt8SlotDesc d_old{};
                    d_old.a_i8 = a8.data(); d_old.b_i8 = b8.data();
                    d_old.a_sc = a_sc.data(); d_old.b_sc_eff = b_sc.data();
                    d_old.rank = rank; d_old.in_dim = in_dim; d_old.out_dim = out_dim;
                    d_old.phase_gate = (rank == 13) ? 1u : 0u;
                    d_old.a_gsc = ag > 0 ? a_gsc.data() : nullptr;
                    d_old.b_gsc = bg > 0 ? b_gsc.data() : nullptr;
                    d_old.a_group = ag; d_old.b_group = bg;

                    const uint8_t* ph_ptr = (d_old.phase_gate != 0u) ? phase.data() : nullptr;

                    // Reference (old_lora_kernels.hpp).
                    std::vector<float> h_ref(size_t(M) * stride, 1e30f);
                    std::vector<float> y_ref = y0;
                    std::vector<uint16_t> rot_ref(size_t(M) * out_dim, 0x5555u);
                    for (int m = 0; m < M; ++m)
                        for (int r = 0; r < stride; ++r)
                            lanes::run(256, {m, r, 0}, [&] {
                                old_lora::runtime_lora_i8_stage1_kernel(&d_old, 0, x.data(), h_ref.data(), M, in_dim, stride, ph_ptr);
                            });
                    if (kind & hf::LoraTail::Relu2Wht) {
                        for (int bx = 0; bx < out_dim / 128; ++bx)
                            lanes::run(256, {bx, 0, 0}, [&] {
                                old_lora::runtime_lora_i8_stage2_relu2_wht128_kernel(
                                    &d_old, 0, h_ref.data(), y_ref.data(), suh.data(), rot_ref.data(), M, out_dim, stride, clamp, ph_ptr);
                            });
                    } else {
                        for (int m = 0; m < M; ++m)
                            for (int bx = 0; bx < (out_dim + 255) / 256; ++bx)
                                lanes::run(256, {bx, m, 0}, [&] {
                                    old_lora::runtime_lora_i8_stage2_kernel<64>(
                                        &d_old, 0, h_ref.data(), y_ref.data(), M, out_dim, stride, 0, ph_ptr);
                                });
                    }

                    // Candidate (lora_rows.cuh).
                    std::vector<float> h_new(size_t(M) * stride, 1e30f);
                    std::vector<float> y_new = y0;
                    std::vector<uint16_t> rot_new(size_t(M) * out_dim, 0x5555u);
                    hf::LoraTail t{};
                    t.table[0] = &d_old;
                    t.x = x.data(); t.h = h_new.data(); t.y = y_new.data();
                    t.w2_suh = suh.data(); t.rotated = rot_new.data(); t.phase = ph_ptr;
                    t.clamp = clamp; t.slot = 0; t.M = M; t.in_dim = in_dim; t.out_dim = out_dim;
                    t.stride = stride; t.kind = kind;
                    t.groups = hf::lora_stage1_groups(kind, stride);

                    for (int g = 0; g < t.groups; ++g)
                        lanes::run(256, {g, 0, 0}, [&] {
                            if (M == 1) hf::lora_rows::stage1_int8<1, 3>(t, g);
                            else if (M <= 4) hf::lora_rows::stage1_int8<4, 3>(t, g);
                            else hf::lora_rows::stage1_int8<8, 1>(t, g);
                        });
                    for (int b = 0; b < out_dim / 128; ++b)
                        lanes::run(256, {b, 0, 0}, [&] {
                            const int m = threadIdx.x >> 5;
                            if (m < M) hf::lora_rows::run_row(t, b, m);
                        });

                    CHECK(std::memcmp(y_ref.data(), y_new.data(), y_ref.size() * sizeof(float)) == 0);
                    CHECK(std::memcmp(rot_ref.data(), rot_new.data(), rot_ref.size() * sizeof(uint16_t)) == 0);
                    ++cases;
                }
            }
        }
    }
    std::printf("[lora_rows_int8] %d grouped+ungrouped cases bit-exact\n", cases);
}

}  // namespace

int main() {
    test_merge_exact_theorem();
    test_mean_merge_second_order_bound();
    test_saturation_and_shadow_tracker();
    test_lora_rows_int8_bit_exact();

    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
