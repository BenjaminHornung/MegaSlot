// ============================================================================
// W29-7 Unit Tests: GDP-Gate-Strider + IndexCache Cross-Layer Overlap Monitor
// ============================================================================
// Pure CPU / 0% GPU test suite verifying:
//   1. < 16 KiB combined state footprint & Core v7 working-set constants
//   2. Exact eta_l(t) formula, clamping, and NaN/Inf/OOB fail-closed behavior
//   3. Stationary stride extension up to s_max = 4 (0 PCIe) + monotonic cap
//   4. Intermediate regime conservative stride (s_mid = 2)
//   5. Sudden topic-switch transition detection (0 missed transitions,
//      early async PCIe prefetch fired 4 layers ahead)
//   6. Sink + recent-window always-resident invariant (up to 8M tokens)
//   7. Exact O(K) Jaccard (sorted, bitset, hash) vs naive O(K^2) reference
//   8. IndexCacheOverlapGuard<8> fail-closed behavior (36% rejected vs 85%
//      enabled, immediate cliff-drop disable, layer-0/stale-step safety)
// ============================================================================

#include "nemochonk_gdp_gate_strider.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace gs = hf::nemochonk::gdp_strider;

static int g_checks_passed = 0;
static int g_checks_failed = 0;

#define EXPECT_TRUE(cond)                                                     \
    do {                                                                      \
        if (cond) {                                                           \
            ++g_checks_passed;                                                \
        } else {                                                              \
            ++g_checks_failed;                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                         #cond);                                              \
        }                                                                     \
    } while (0)

#define EXPECT_EQ(a, b)                                                       \
    do {                                                                      \
        const auto va_ = (a);                                                 \
        const auto vb_ = (b);                                                 \
        if (va_ == vb_) {                                                     \
            ++g_checks_passed;                                                \
        } else {                                                              \
            ++g_checks_failed;                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s == %s\n", __FILE__,        \
                         __LINE__, #a, #b);                                   \
        }                                                                     \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                \
    do {                                                                      \
        const double da_ = static_cast<double>(a);                            \
        const double db_ = static_cast<double>(b);                            \
        const double tol_ = static_cast<double>(tol);                         \
        if (std::isfinite(da_) && std::isfinite(db_) &&                       \
            std::fabs(da_ - db_) <= tol_) {                                   \
            ++g_checks_passed;                                                \
        } else {                                                              \
            ++g_checks_failed;                                                \
            std::fprintf(stderr,                                              \
                         "FAIL [%s:%d]: |%s (%.8f) - %s (%.8f)| > %.8f\n",    \
                         __FILE__, __LINE__, #a, da_, #b, db_, tol_);         \
        }                                                                     \
    } while (0)

// Naive O(|A| * |B|) set Jaccard reference (exact ground truth).
static float naive_jaccard_o_k2(const std::vector<uint32_t>& a,
                                const std::vector<uint32_t>& b,
                                gs::JaccardDetail* out = nullptr) {
    std::vector<uint32_t> ua;
    ua.reserve(a.size());
    for (uint32_t x : a) {
        bool dup = false;
        for (uint32_t y : ua) {
            if (y == x) {
                dup = true;
                break;
            }
        }
        if (!dup) ua.push_back(x);
    }

    std::vector<uint32_t> ub;
    ub.reserve(b.size());
    for (uint32_t x : b) {
        bool dup = false;
        for (uint32_t y : ub) {
            if (y == x) {
                dup = true;
                break;
            }
        }
        if (!dup) ub.push_back(x);
    }

    std::size_t inter = 0u;
    for (uint32_t x : ua) {
        for (uint32_t y : ub) {
            if (x == y) {
                ++inter;
                break;
            }
        }
    }
    const std::size_t uni = ua.size() + ub.size() - inter;
    if (out != nullptr) {
        out->intersection = inter;
        out->union_size = uni;
        out->unique_a = ua.size();
        out->unique_b = ub.size();
        out->valid = true;
    }
    if (uni == 0u) return 0.0f;
    return static_cast<float>(static_cast<double>(inter) /
                              static_cast<double>(uni));
}

// Helper: generate two sets of size K with exact target Jaccard intersection
// fraction = inter / (2*K - inter) by picking inter directly.
static void make_exact_overlap_pair(std::size_t k, std::size_t shared,
                                    uint32_t max_id, std::mt19937& rng,
                                    std::vector<uint32_t>& a_out,
                                    std::vector<uint32_t>& b_out,
                                    bool sort_outputs) {
    const std::size_t uniq_needed = 2u * k - shared;
    EXPECT_TRUE(uniq_needed <= static_cast<std::size_t>(max_id) + 1u);

    std::vector<uint32_t> pool;
    pool.reserve(uniq_needed);
    std::uniform_int_distribution<uint32_t> dist(0u, max_id);

    // Build unique random IDs using sorted check (fast for K=2048).
    std::vector<uint32_t> seen;
    seen.reserve(uniq_needed);
    while (pool.size() < uniq_needed) {
        const uint32_t v = dist(rng);
        auto it = std::lower_bound(seen.begin(), seen.end(), v);
        if (it == seen.end() || *it != v) {
            seen.insert(it, v);
            pool.push_back(v);
        }
    }

    a_out.assign(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(k));
    b_out.clear();
    b_out.reserve(k);
    b_out.insert(b_out.end(), pool.begin(),
                 pool.begin() + static_cast<std::ptrdiff_t>(shared));
    b_out.insert(b_out.end(), pool.begin() + static_cast<std::ptrdiff_t>(k),
                 pool.end());

    if (sort_outputs) {
        std::sort(a_out.begin(), a_out.end());
        std::sort(b_out.begin(), b_out.end());
    } else {
        std::shuffle(a_out.begin(), a_out.end(), rng);
        std::shuffle(b_out.begin(), b_out.end(), rng);
    }
}

static void feed_uniform_gdp(gs::GdpGateStrider<8>& strider, std::size_t l,
                             float alpha, float ds, float ps,
                             std::array<gs::GdpObserveResult, 4>* out = nullptr) {
    for (std::size_t j = 0u; j < 4u; ++j) {
        const auto r = strider.observe_gdp_block(l, alpha, ds, ps);
        if (out != nullptr) (*out)[j] = r;
    }
}

static void test_footprint_and_constants() {
    using Strider = gs::GdpGateStrider<8>;
    using Guard = gs::IndexCacheOverlapGuard<8, 2048>;

    const std::size_t strider_sz = sizeof(Strider);
    const std::size_t guard_sz = sizeof(Guard);
    const std::size_t total_sz = strider_sz + guard_sz;

    std::printf("[INFO] sizeof(GdpGateStrider<8>)           = %zu B\n",
                strider_sz);
    std::printf("[INFO] sizeof(IndexCacheOverlapGuard<8>)   = %zu B\n",
                guard_sz);
    std::printf("[INFO] Combined persistent state           = %zu B (budget %zu B)\n",
                total_sz, gs::kTotalStateBudgetBytes);

    EXPECT_TRUE(strider_sz < 2048u);
    EXPECT_TRUE(guard_sz < gs::kTotalStateBudgetBytes);
    EXPECT_TRUE(total_sz < gs::kTotalStateBudgetBytes);
    EXPECT_EQ(gs::kActiveWorkingSetBytesPerLayer, 480u * 1024u);
    EXPECT_EQ(gs::kTotalActiveWorkingSetBytes, 8u * 480u * 1024u);

    // Prefetch hiding check against 4 GDP-H3 layers (~1.0-1.6 ms window).
    EXPECT_TRUE(gs::is_prefetch_hidden(0.02f, 1.0f));
    EXPECT_TRUE(gs::is_prefetch_hidden(0.50f, 1.0f));
    EXPECT_TRUE(gs::is_prefetch_hidden(1.00f, 1.6f));
    EXPECT_TRUE(!gs::is_prefetch_hidden(1.20f, 1.0f));
    EXPECT_TRUE(!gs::is_prefetch_hidden(std::numeric_limits<float>::quiet_NaN(), 1.0f));
    EXPECT_TRUE(!gs::is_prefetch_hidden(0.20f, 0.0f));
}

static void test_exact_formula_and_failsafes() {
    gs::GdpGateStriderConfig cfg{};
    cfg.beta = 0.5f;
    cfg.eps = 1e-6f;
    cfg.theta_low = 0.12f;
    cfg.theta_high = 0.35f;
    cfg.trigger_on_single_block = false;

    gs::GdpGateStrider<8> strider(cfg);

    // Distinct 4-block observations:
    //   j=0: alpha=0.90, ds=0.10, ps=1.00 -> 0.10 + 0.5*0.10 = 0.15
    //   j=1: alpha=0.80, ds=0.20, ps=2.00 -> 0.20 + 0.5*0.10 = 0.25
    //   j=2: alpha=0.95, ds=0.05, ps=1.00 -> 0.05 + 0.5*0.05 = 0.075
    //   j=3: alpha=0.99, ds=0.00, ps=5.00 -> 0.01 + 0.00     = 0.01
    //   exact mean = (0.15 + 0.25 + 0.075 + 0.01) / 4 = 0.12125
    strider.observe_gdp_block(0u, 0.90f, 0.10f, 1.00f);
    strider.observe_gdp_block(0u, 0.80f, 0.20f, 2.00f);
    strider.observe_gdp_block(0u, 0.95f, 0.05f, 1.00f);
    strider.observe_gdp_block(0u, 0.99f, 0.00f, 5.00f);
    const auto d0 = strider.decide_prefetch_and_stride(0u, 100u);
    EXPECT_NEAR(d0.eta, 0.12125f, 1e-5f);
    EXPECT_EQ(d0.action, gs::StrideAction::SyncRefresh);  // cold start
    EXPECT_EQ(d0.effective_stride, 1u);
    EXPECT_TRUE(!d0.invalid_input);

    // Exact [0.0, 0.0, 0.0, 0.5] mean = 0.125 (no false early trigger when
    // trigger_on_single_block == false).
    auto o0 = strider.observe_gdp_block(1u, 1.0f, 0.0f, 1.0f);
    auto o1 = strider.observe_gdp_block(1u, 1.0f, 0.0f, 1.0f);
    auto o2 = strider.observe_gdp_block(1u, 1.0f, 0.0f, 1.0f);
    auto o3 = strider.observe_gdp_block(1u, 0.5f, 0.0f, 1.0f);
    EXPECT_TRUE(!o0.fire_async_prefetch_now && !o1.fire_async_prefetch_now &&
                !o2.fire_async_prefetch_now && !o3.fire_async_prefetch_now);
    const auto d1 = strider.decide_prefetch_and_stride(1u, 100u);
    EXPECT_NEAR(d1.eta, 0.125f, 1e-6f);

    // Zero prev_s_norm must remain finite (stabilized by eps).
    float zero_norm_term = 0.0f;
    EXPECT_TRUE(gs::compute_gdp_block_surprise(1.0f, 0.0f, 0.0f, 0.5f, 1e-6f,
                                               &zero_norm_term));
    EXPECT_NEAR(zero_norm_term, 0.0f, 1e-6f);

    // Out-of-range mean_alpha gets clamped to [0, 1], negative norms to 0.
    float clamped_term = 0.0f;
    EXPECT_TRUE(gs::compute_gdp_block_surprise(1.5f, -3.0f, -2.0f, 0.5f, 1e-6f,
                                               &clamped_term));
    EXPECT_NEAR(clamped_term, 0.0f, 1e-6f);
    EXPECT_TRUE(gs::compute_gdp_block_surprise(-0.5f, 0.0f, 1.0f, 0.5f, 1e-6f,
                                               &clamped_term));
    EXPECT_NEAR(clamped_term, 1.0f, 1e-6f);

    // Non-finite input must fail closed immediately.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const auto bad = strider.observe_gdp_block(0u, qnan, 0.0f, 1.0f);
    EXPECT_TRUE(bad.fire_async_prefetch_now);
    EXPECT_TRUE(bad.transition_detected);
    EXPECT_EQ(bad.reason, gs::EarlyPrefetchReason::InvalidInput);
    const auto d_bad = strider.decide_prefetch_and_stride(0u, 101u);
    EXPECT_TRUE(d_bad.invalid_input);
    EXPECT_EQ(d_bad.effective_stride, 1u);
    EXPECT_EQ(d_bad.action, gs::StrideAction::AsyncPrefetchNow);
    EXPECT_TRUE(d_bad.prefetch_already_fired);

    // Missing observations before decide must fail closed to SyncRefresh.
    const auto d_miss = strider.decide_prefetch_and_stride(0u, 102u);
    EXPECT_TRUE(d_miss.invalid_input);
    EXPECT_EQ(d_miss.action, gs::StrideAction::SyncRefresh);
    EXPECT_EQ(d_miss.effective_stride, 1u);

    // +Inf delta norm must fail closed.
    const auto bad_inf = strider.observe_gdp_block(0u, 0.99f, pinf, 1.0f);
    EXPECT_TRUE(bad_inf.fire_async_prefetch_now);
    const auto d_inf = strider.decide_prefetch_and_stride(0u, 103u);
    EXPECT_TRUE(d_inf.invalid_input);
    EXPECT_EQ(d_inf.effective_stride, 1u);

    // Out-of-bounds DSA layer index must fail closed.
    const auto oob_obs = strider.observe_gdp_block(8u, 0.99f, 0.0f, 1.0f);
    EXPECT_TRUE(oob_obs.fire_async_prefetch_now);
    const auto oob_dec = strider.decide_prefetch_and_stride(8u, 103u);
    EXPECT_TRUE(oob_dec.invalid_input);
    EXPECT_EQ(oob_dec.action, gs::StrideAction::SyncRefresh);
    EXPECT_EQ(oob_dec.effective_stride, 1u);
}

static void test_stationary_stride_and_smax_cap() {
    gs::GdpGateStriderConfig cfg{};
    cfg.s_max = 99u;  // Must be hard-clamped to kHardMaxStride == 4.
    cfg.s_mid = 2u;
    gs::GdpGateStrider<8> strider(cfg);
    EXPECT_EQ(strider.config().s_max, 4u);

    // Stationary input: alpha=0.96, ds/ps=0.05 -> eta = 0.04 + 0.025 = 0.065 < 0.12.
    uint64_t last_refresh_pos = 0u;
    uint32_t max_gap = 0u;
    uint32_t reuse_count = 0u;
    uint32_t cap_count = 0u;

    for (uint64_t step = 0u; step <= 40u; ++step) {
        std::array<gs::GdpObserveResult, 4> obs{};
        feed_uniform_gdp(strider, 3u, 0.96f, 0.05f, 1.0f, &obs);
        for (const auto& o : obs) {
            EXPECT_TRUE(!o.fire_async_prefetch_now);
            EXPECT_TRUE(!o.transition_detected);
        }

        const auto dec = strider.decide_prefetch_and_stride(3u, 1000u + step);
        EXPECT_NEAR(dec.eta, 0.065f, 1e-5f);
        EXPECT_TRUE(dec.effective_stride >= 1u && dec.effective_stride <= 4u);

        if (step == 0u) {
            EXPECT_EQ(dec.action, gs::StrideAction::SyncRefresh);
            last_refresh_pos = 1000u + step;
        } else {
            const uint32_t gap = static_cast<uint32_t>((1000u + step) - last_refresh_pos);
            if (gap > max_gap) max_gap = gap;
            EXPECT_TRUE(gap <= 4u);
            if (dec.action == gs::StrideAction::Reuse) {
                ++reuse_count;
            } else {
                EXPECT_EQ(dec.action, gs::StrideAction::SyncRefresh);
                EXPECT_TRUE(dec.cap_enforced);
                EXPECT_EQ(gap, 4u);
                ++cap_count;
                last_refresh_pos = 1000u + step;
            }
        }
    }

    // Over steps 1..40: 10 refreshes (at 4,8,...,40) and 30 zero-PCIe reuses!
    EXPECT_EQ(cap_count, 10u);
    EXPECT_EQ(reuse_count, 30u);
    EXPECT_EQ(max_gap, 4u);

    // MTP burst jump >= s_max must force a refresh even on a stationary step.
    feed_uniform_gdp(strider, 3u, 0.98f, 0.01f, 1.0f);
    const auto jump_dec = strider.decide_prefetch_and_stride(3u, 1045u);
    EXPECT_EQ(jump_dec.action, gs::StrideAction::SyncRefresh);
    EXPECT_TRUE(jump_dec.cap_enforced);

    // Context rewind (cur_pos decreases) must force SyncRefresh & reset stride.
    feed_uniform_gdp(strider, 3u, 0.98f, 0.01f, 1.0f);
    const auto rewind_dec = strider.decide_prefetch_and_stride(3u, 500u);
    EXPECT_EQ(rewind_dec.action, gs::StrideAction::SyncRefresh);
    EXPECT_EQ(rewind_dec.effective_stride, 1u);

    // Intermediate regime (alpha=0.86, ds/ps=0.12 -> eta = 0.20) uses s_mid = 2.
    feed_uniform_gdp(strider, 3u, 0.86f, 0.12f, 1.0f);
    const auto mid1 = strider.decide_prefetch_and_stride(3u, 501u);
    EXPECT_NEAR(mid1.eta, 0.20f, 1e-5f);
    EXPECT_EQ(mid1.effective_stride, 2u);
    EXPECT_EQ(mid1.action, gs::StrideAction::Reuse);
    feed_uniform_gdp(strider, 3u, 0.86f, 0.12f, 1.0f);
    const auto mid2 = strider.decide_prefetch_and_stride(3u, 502u);
    EXPECT_EQ(mid2.effective_stride, 2u);
    EXPECT_EQ(mid2.action, gs::StrideAction::SyncRefresh);

    // Custom s_max = 2 must cap strictly at 2.
    gs::GdpGateStriderConfig cfg2{};
    cfg2.s_max = 2u;
    gs::GdpGateStrider<8> s2(cfg2);
    feed_uniform_gdp(s2, 0u, 0.99f, 0.0f, 1.0f);
    (void)s2.decide_prefetch_and_stride(0u, 10u);
    feed_uniform_gdp(s2, 0u, 0.99f, 0.0f, 1.0f);
    EXPECT_EQ(s2.decide_prefetch_and_stride(0u, 11u).action, gs::StrideAction::Reuse);
    feed_uniform_gdp(s2, 0u, 0.99f, 0.0f, 1.0f);
    const auto cap2 = s2.decide_prefetch_and_stride(0u, 12u);
    EXPECT_EQ(cap2.action, gs::StrideAction::SyncRefresh);
    EXPECT_TRUE(cap2.cap_enforced);
    EXPECT_EQ(cap2.effective_stride, 2u);
}

static void test_topic_switch_early_prefetch_zero_missed() {
    gs::GdpGateStriderConfig cfg{};
    cfg.trigger_on_single_block = true;
    gs::GdpGateStrider<8> strider(cfg);

    // Warm up all 8 DSA layers at pos 2000.
    for (std::size_t l = 0u; l < 8u; ++l) {
        feed_uniform_gdp(strider, l, 0.97f, 0.02f, 1.0f);
        (void)strider.decide_prefetch_and_stride(l, 2000u);
    }

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> calm_alpha(0.93f, 0.99f);
    std::uniform_real_distribution<float> calm_ds(0.0f, 0.04f);
    std::uniform_real_distribution<float> switch_alpha(0.15f, 0.65f);
    std::uniform_real_distribution<float> switch_ds(0.40f, 1.20f);

    uint32_t injected_switches = 0u;
    uint32_t detected_switches = 0u;
    uint32_t missed_switches = 0u;
    uint32_t early_4_layer_fires = 0u;

    for (uint64_t step = 1u; step <= 200u; ++step) {
        const uint64_t pos = 2000u + step;
        for (std::size_t l = 0u; l < 8u; ++l) {
            const bool is_switch = ((step + l) % 13u == 0u);
            const uint8_t prev_buf = strider.layer_stats(l).active_buffer;

            uint32_t fires_this_step = 0u;
            uint8_t fire_ahead = 0u;

            if (is_switch) {
                ++injected_switches;
                for (std::size_t j = 0u; j < 4u; ++j) {
                    const auto r = strider.observe_gdp_block(
                        l, switch_alpha(rng), switch_ds(rng), 1.0f);
                    if (r.fire_async_prefetch_now) {
                        ++fires_this_step;
                        fire_ahead = r.layers_ahead;
                    }
                }
            } else {
                for (std::size_t j = 0u; j < 4u; ++j) {
                    const auto r = strider.observe_gdp_block(
                        l, calm_alpha(rng), calm_ds(rng), 1.0f);
                    if (r.fire_async_prefetch_now) ++fires_this_step;
                }
            }

            const auto dec = strider.decide_prefetch_and_stride(l, pos);
            if (is_switch) {
                EXPECT_EQ(fires_this_step, 1u);
                EXPECT_EQ(fire_ahead, static_cast<uint8_t>(4u));
                if (fire_ahead == 4u) ++early_4_layer_fires;
                if (dec.action == gs::StrideAction::AsyncPrefetchNow &&
                    dec.prefetch_already_fired &&
                    dec.prefetch_layers_ahead == 4u &&
                    dec.effective_stride == 1u) {
                    ++detected_switches;
                } else {
                    ++missed_switches;
                }
                // Double-buffer must toggle on refresh.
                EXPECT_EQ(dec.active_buffer, static_cast<uint8_t>(prev_buf ^ 1u));
            } else {
                EXPECT_EQ(fires_this_step, 0u);
                EXPECT_TRUE(dec.eta < cfg.theta_low);
            }
        }
    }

    std::printf("[INFO] Topic switches: injected=%u detected=%u early4=%u missed=%u\n",
                injected_switches, detected_switches, early_4_layer_fires,
                missed_switches);
    EXPECT_TRUE(injected_switches > 100u);
    EXPECT_EQ(missed_switches, 0u);
    EXPECT_EQ(detected_switches, injected_switches);
    EXPECT_EQ(early_4_layer_fires, injected_switches);

    // Verify a late single-block spike at j=3 is still caught when
    // trigger_on_single_block == true.
    (void)strider.observe_gdp_block(0u, 0.99f, 0.0f, 1.0f);
    (void)strider.observe_gdp_block(0u, 0.99f, 0.0f, 1.0f);
    (void)strider.observe_gdp_block(0u, 0.99f, 0.0f, 1.0f);
    const auto late = strider.observe_gdp_block(0u, 0.40f, 0.80f, 1.0f);
    EXPECT_TRUE(late.fire_async_prefetch_now);
    EXPECT_EQ(late.layers_ahead, static_cast<uint8_t>(1u));
    const auto late_dec = strider.decide_prefetch_and_stride(0u, 2201u);
    EXPECT_EQ(late_dec.action, gs::StrideAction::AsyncPrefetchNow);
    EXPECT_EQ(late_dec.effective_stride, 1u);
}

static void test_sink_and_recent_window_invariant() {
    gs::GdpGateStriderConfig cfg{};
    cfg.sink_tokens = 4u;
    cfg.recent_window_tokens = 256u;
    gs::GdpGateStrider<8> strider(cfg);

    const std::array<uint64_t, 7> positions = {
        0u, 1u, 4u, 100u, 260u, 128000u, 8388608ULL};
    for (uint64_t pos : positions) {
        feed_uniform_gdp(strider, 2u, 0.98f, 0.01f, 1.0f);
        const auto dec = strider.decide_prefetch_and_stride(2u, pos);
        const auto& r = dec.resident;

        EXPECT_EQ(r.sink_begin, 0u);
        EXPECT_EQ(r.sink_end, std::min<uint64_t>(pos, 4u));
        EXPECT_EQ(r.recent_end, pos);
        EXPECT_EQ(r.recent_begin, (pos > 256u) ? (pos - 256u) : 0u);

        if (pos <= 260u) {
            EXPECT_TRUE(r.covers_all(pos));
        } else {
            EXPECT_TRUE(!r.covers_all(pos));
            EXPECT_TRUE(r.contains(0u));
            EXPECT_TRUE(r.contains(3u));
            EXPECT_TRUE(!r.contains(4u));
            EXPECT_TRUE(!r.contains(r.recent_begin - 1u));
            EXPECT_TRUE(r.contains(r.recent_begin));
            EXPECT_TRUE(r.contains(pos - 1u));
        }
    }
}

static void test_exact_jaccard_vs_naive() {
    // 1. Empty / identical / disjoint / duplicate edge cases.
    {
        const std::vector<uint32_t> empty;
        const std::vector<uint32_t> s1 = {1u, 2u, 2u, 5u, 9u, 9u, 9u};
        const std::vector<uint32_t> s2 = {2u, 2u, 4u, 9u, 12u};
        const std::vector<uint32_t> u1 = {9u, 2u, 1u, 9u, 5u, 2u, 9u};
        const std::vector<uint32_t> u2 = {12u, 4u, 9u, 2u, 2u};

        gs::JaccardDetail d_ref{}, d_sorted{}, d_bit{}, d_hash{};
        const float j_ref = naive_jaccard_o_k2(u1, u2, &d_ref);
        // unique(A)={1,2,5,9}, unique(B)={2,4,9,12} -> inter=2, union=6 -> 1/3
        EXPECT_EQ(d_ref.intersection, 2u);
        EXPECT_EQ(d_ref.union_size, 6u);

        EXPECT_NEAR(gs::exact_jaccard_sorted(empty.data(), 0u, empty.data(), 0u),
                    0.0f, 1e-7f);
        EXPECT_NEAR(gs::exact_jaccard_sorted(s1.data(), s1.size(), empty.data(), 0u),
                    0.0f, 1e-7f);

        const float j_sorted = gs::exact_jaccard_sorted(
            s1.data(), s1.size(), s2.data(), s2.size(), &d_sorted);
        EXPECT_NEAR(j_sorted, j_ref, 1e-7f);
        EXPECT_EQ(d_sorted.intersection, d_ref.intersection);
        EXPECT_EQ(d_sorted.union_size, d_ref.union_size);

        std::vector<uint64_t> ba(4u, 0ULL), bb(4u, 0ULL);
        const float j_bit = gs::exact_jaccard_bitset(
            u1.data(), u1.size(), u2.data(), u2.size(), ba.data(), bb.data(),
            ba.size(), &d_bit);
        EXPECT_NEAR(j_bit, j_ref, 1e-7f);
        EXPECT_EQ(d_bit.intersection, d_ref.intersection);
        EXPECT_EQ(d_bit.union_size, d_ref.union_size);
        for (std::size_t w = 0u; w < ba.size(); ++w) {
            EXPECT_EQ(ba[w], 0ULL);
            EXPECT_EQ(bb[w], 0ULL);
        }

        std::vector<uint32_t> hkeys(64u, 0u);
        std::vector<uint8_t> hstates(64u, 0u);
        const float j_hash = gs::exact_jaccard_hash(
            u1.data(), u1.size(), u2.data(), u2.size(), hkeys.data(),
            hstates.data(), hkeys.size(), &d_hash);
        EXPECT_NEAR(j_hash, j_ref, 1e-7f);
        EXPECT_EQ(d_hash.intersection, d_ref.intersection);
        EXPECT_EQ(d_hash.union_size, d_ref.union_size);

        // Fail-closed error paths.
        EXPECT_TRUE(gs::exact_jaccard_sorted(u1.data(), u1.size(), s2.data(),
                                             s2.size()) < 0.0f);
        const uint32_t huge_id = 10000u;
        EXPECT_TRUE(gs::exact_jaccard_bitset(&huge_id, 1u, s2.data(), s2.size(),
                                             ba.data(), bb.data(), ba.size()) <
                    0.0f);
        EXPECT_TRUE(gs::exact_jaccard_hash(u1.data(), u1.size(), u2.data(),
                                           u2.size(), hkeys.data(),
                                           hstates.data(), 48u) < 0.0f);
        EXPECT_TRUE(gs::exact_jaccard_hash(u1.data(), u1.size(), u2.data(),
                                           u2.size(), hkeys.data(),
                                           hstates.data(), 4u) < 0.0f);
        EXPECT_TRUE(gs::exact_jaccard_sorted(nullptr, 2u, s2.data(), s2.size()) <
                    0.0f);

        // UINT32_MAX edge case for hash estimator.
        const std::vector<uint32_t> hi_a = {0u, 42u, 0xFFFFFFFFu};
        const std::vector<uint32_t> hi_b = {0xFFFFFFFFu, 0u, 7u};
        const float j_hi = gs::exact_jaccard_hash(
            hi_a.data(), hi_a.size(), hi_b.data(), hi_b.size(), hkeys.data(),
            hstates.data(), hkeys.size());
        EXPECT_NEAR(j_hi, 0.5f, 1e-7f);
    }

    // 2. Full Top-2048 exact comparison across all three O(K) algorithms vs naive O(K^2).
    std::mt19937 rng(0x51A7C0DEu);
    const std::array<std::size_t, 6> shared_counts = {
        0u, 1084u /*~36.0%*/, 1833u /*~81.0%*/, 1882u /*~85.0%*/, 1950u, 2048u};
    std::vector<uint64_t> bit_a(1024u, 0ULL), bit_b(1024u, 0ULL);  // 65,536 IDs
    std::vector<uint32_t> hkeys(8192u, 0u);
    std::vector<uint8_t> hstates(8192u, 0u);

    for (std::size_t shared : shared_counts) {
        std::vector<uint32_t> a_u, b_u;
        make_exact_overlap_pair(2048u, shared, 65000u, rng, a_u, b_u, false);

        std::vector<uint32_t> a_s = a_u;
        std::vector<uint32_t> b_s = b_u;
        std::sort(a_s.begin(), a_s.end());
        std::sort(b_s.begin(), b_s.end());

        gs::JaccardDetail d_ref{}, d_s{}, d_b{}, d_h{};
        const float j_ref = naive_jaccard_o_k2(a_u, b_u, &d_ref);
        const float j_s = gs::exact_jaccard_sorted(a_s.data(), a_s.size(),
                                                   b_s.data(), b_s.size(), &d_s);
        const float j_b = gs::exact_jaccard_bitset(
            a_u.data(), a_u.size(), b_u.data(), b_u.size(), bit_a.data(),
            bit_b.data(), bit_a.size(), &d_b);
        const float j_h = gs::exact_jaccard_hash(
            a_u.data(), a_u.size(), b_u.data(), b_u.size(), hkeys.data(),
            hstates.data(), hkeys.size(), &d_h);

        EXPECT_EQ(d_s.intersection, d_ref.intersection);
        EXPECT_EQ(d_b.intersection, d_ref.intersection);
        EXPECT_EQ(d_h.intersection, d_ref.intersection);
        EXPECT_EQ(d_s.union_size, d_ref.union_size);
        EXPECT_EQ(d_b.union_size, d_ref.union_size);
        EXPECT_EQ(d_h.union_size, d_ref.union_size);
        EXPECT_NEAR(j_s, j_ref, 1e-7f);
        EXPECT_NEAR(j_b, j_ref, 1e-7f);
        EXPECT_NEAR(j_h, j_ref, 1e-7f);

        // Verify bitsets are cleanly restored to zero.
        bool clean = true;
        for (std::size_t w = 0u; w < bit_a.size(); ++w) {
            if (bit_a[w] != 0ULL || bit_b[w] != 0ULL) {
                clean = false;
                break;
            }
        }
        EXPECT_TRUE(clean);
    }

    // 3. 8M-context arbitrary ID hash test (far beyond bitset size).
    {
        std::vector<uint32_t> a8, b8;
        make_exact_overlap_pair(2048u, 1882u, 8388607u, rng, a8, b8, false);
        std::vector<uint32_t> a8s = a8, b8s = b8;
        std::sort(a8s.begin(), a8s.end());
        std::sort(b8s.begin(), b8s.end());
        const float j_s = gs::exact_jaccard_sorted(a8s.data(), a8s.size(),
                                                   b8s.data(), b8s.size());
        const float j_h = gs::exact_jaccard_hash(
            a8.data(), a8.size(), b8.data(), b8.size(), hkeys.data(),
            hstates.data(), hkeys.size());
        EXPECT_NEAR(j_h, j_s, 1e-7f);
        EXPECT_NEAR(j_h, 1882.0f / (4096.0f - 1882.0f), 1e-6f);
    }
}

static void test_index_cache_overlap_guard() {
    gs::IndexCacheOverlapConfig cfg{};
    cfg.tau_jaccard = 0.80f;
    cfg.tau_drop = 0.70f;
    cfg.ema_alpha = 0.25f;
    cfg.min_observations = 4u;
    cfg.enable_hysteresis = 2u;

    gs::IndexCacheOverlapGuard<8, 2048> guard(cfg);

    // Cold start: every layer must fail closed.
    EXPECT_EQ(guard.shareable_mask(), 0u);
    for (std::size_t l = 0u; l < 8u; ++l) {
        EXPECT_TRUE(!guard.can_reuse_prev_layer(l));
    }
    EXPECT_TRUE(!guard.can_reuse_prev_layer(8u));

    // Layer 0 always returns false even if fed 1.0 overlap.
    EXPECT_TRUE(!guard.observe_overlap_ratio(0u, 1.0f));
    EXPECT_TRUE(!guard.can_reuse_prev_layer(0u));

    // 36% overlap (Intel 2603.13430 regime) must stay strictly disabled.
    for (int t = 0; t < 50; ++t) {
        for (std::size_t l = 1u; l < 8u; ++l) {
            EXPECT_TRUE(!guard.observe_overlap_ratio(l, 0.36f));
        }
    }
    EXPECT_EQ(guard.shareable_mask(), 0u);

    // 85% overlap (native DSA regime) enables after warmup + EMA crossing >= 0.80.
    guard.reset();
    for (int t = 0; t < 3; ++t) {
        EXPECT_TRUE(!guard.observe_overlap_ratio(2u, 0.85f));
    }
    EXPECT_TRUE(guard.observe_overlap_ratio(2u, 0.85f));  // 4th obs >= min_obs & hyst
    EXPECT_TRUE(guard.can_reuse_prev_layer(2u));
    EXPECT_EQ(guard.shareable_mask(), (1u << 2u));

    // Sudden cliff drop from 85% -> 36% MUST fail closed on the VERY FIRST step,
    // even with a very slow EMA (ema_alpha = 0.05).
    gs::IndexCacheOverlapConfig slow_cfg = cfg;
    slow_cfg.ema_alpha = 0.05f;
    gs::IndexCacheOverlapGuard<8, 2048> slow_guard(slow_cfg);
    for (int t = 0; t < 10; ++t) {
        (void)slow_guard.observe_overlap_ratio(1u, 0.85f);
    }
    EXPECT_TRUE(slow_guard.can_reuse_prev_layer(1u));
    EXPECT_TRUE(!slow_guard.observe_overlap_ratio(1u, 0.36f));
    EXPECT_TRUE(!slow_guard.can_reuse_prev_layer(1u));
    EXPECT_EQ(slow_guard.layer_stats(1u).share_disable_count, 1u);

    // NaN injection must fail closed immediately.
    EXPECT_TRUE(guard.can_reuse_prev_layer(2u));
    EXPECT_TRUE(!guard.observe_overlap_ratio(
        2u, std::numeric_limits<float>::quiet_NaN()));
    EXPECT_TRUE(!guard.can_reuse_prev_layer(2u));
    EXPECT_EQ(guard.layer_stats(2u).invalid_obs, 1u);

    // Raising tau_jaccard above current EMA immediately disables sharing.
    for (int t = 0; t < 10; ++t) {
        (void)guard.observe_overlap_ratio(3u, 0.85f);
    }
    EXPECT_TRUE(guard.can_reuse_prev_layer(3u));
    gs::IndexCacheOverlapConfig strict_cfg = cfg;
    strict_cfg.tau_jaccard = 0.90f;
    guard.set_config(strict_cfg);
    EXPECT_TRUE(!guard.can_reuse_prev_layer(3u));

    // Full 8-layer sequential Top-2048 pipeline test:
    //   Pairs (0,1) and (4,5) = ~85% overlap (1882/2214 = 0.850045)
    //   All other pairs       = ~36% overlap (1084/3012 = 0.359894)
    guard.reset();
    guard.set_config(cfg);
    std::mt19937 rng(0xD5A2048u);
    std::array<std::vector<uint32_t>, 8> layers;
    for (uint64_t step = 0u; step < 8u; ++step) {
        // Generate layer 0 sorted Top-2048.
        std::vector<uint32_t> dummy;
        make_exact_overlap_pair(2048u, 2048u, 65000u, rng, layers[0], dummy, true);
        (void)guard.observe_layer_sorted(0u, layers[0].data(), layers[0].size(),
                                         step);
        for (std::size_t l = 1u; l < 8u; ++l) {
            const bool high = (l == 1u || l == 5u);
            const std::size_t shared = high ? 1882u : 1084u;
            // Construct layer l with exact shared tokens from layer l-1.
            std::vector<uint32_t> prev_shuffled = layers[l - 1u];
            std::shuffle(prev_shuffled.begin(), prev_shuffled.end(), rng);
            layers[l].assign(prev_shuffled.begin(),
                             prev_shuffled.begin() +
                                 static_cast<std::ptrdiff_t>(shared));
            // Fill remaining distinct tokens outside prev layer.
            std::vector<uint32_t> prev_sorted = layers[l - 1u];
            std::uniform_int_distribution<uint32_t> dist(0u, 65000u);
            std::vector<uint32_t> added;
            while (layers[l].size() < 2048u) {
                const uint32_t cand = dist(rng);
                if (!std::binary_search(prev_sorted.begin(), prev_sorted.end(),
                                        cand) &&
                    std::find(added.begin(), added.end(), cand) == added.end()) {
                    added.push_back(cand);
                    layers[l].push_back(cand);
                }
            }
            std::sort(layers[l].begin(), layers[l].end());
            (void)guard.observe_layer_sorted(l, layers[l].data(),
                                             layers[l].size(), step);
        }
    }

    const uint32_t expected_mask = (1u << 1u) | (1u << 5u);
    EXPECT_EQ(guard.shareable_mask(), expected_mask);
    EXPECT_NEAR(guard.layer_stats(1u).ema_jaccard, 0.850f, 1e-3f);
    EXPECT_NEAR(guard.layer_stats(5u).ema_jaccard, 0.850f, 1e-3f);
    EXPECT_NEAR(guard.layer_stats(2u).ema_jaccard, 0.360f, 1e-3f);

    // Stale step_id must NOT corrupt EMA on layer 1.
    const float ema_before = guard.layer_stats(1u).ema_jaccard;
    const uint32_t obs_before = guard.layer_stats(1u).obs_count;
    (void)guard.observe_layer_sorted(1u, layers[1].data(), layers[1].size(),
                                     999u /*stale/mismatch*/);
    EXPECT_EQ(guard.layer_stats(1u).obs_count, obs_before);
    EXPECT_NEAR(guard.layer_stats(1u).ema_jaccard, ema_before, 1e-7f);

    // observe_pair_bitset & observe_pair_hash parity.
    std::vector<uint64_t> ba(1024u, 0ULL), bb(1024u, 0ULL);
    std::vector<uint32_t> hkeys(8192u, 0u);
    std::vector<uint8_t> hstates(8192u, 0u);
    gs::IndexCacheOverlapGuard<8, 2048> g_bit(cfg), g_hash(cfg);
    for (int t = 0; t < 4; ++t) {
        const float jb = g_bit.observe_pair_bitset(
            1u, layers[0].data(), layers[0].size(), layers[1].data(),
            layers[1].size(), ba.data(), bb.data(), ba.size());
        const float jh = g_hash.observe_pair_hash(
            1u, layers[0].data(), layers[0].size(), layers[1].data(),
            layers[1].size(), hkeys.data(), hstates.data(), hkeys.size());
        EXPECT_NEAR(jb, jh, 1e-7f);
    }
    EXPECT_TRUE(g_bit.can_reuse_prev_layer(1u));
    EXPECT_TRUE(g_hash.can_reuse_prev_layer(1u));
}

int main() {
    test_footprint_and_constants();
    test_exact_formula_and_failsafes();
    test_stationary_stride_and_smax_cap();
    test_topic_switch_early_prefetch_zero_missed();
    test_sink_and_recent_window_invariant();
    test_exact_jaccard_vs_naive();
    test_index_cache_overlap_guard();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_checks_passed,
                g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
