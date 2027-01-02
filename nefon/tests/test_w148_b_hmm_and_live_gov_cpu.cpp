// Wave-148-B CPU Verification Suite:
//   1. H177B Log-Space 5-State HMM Joint (M, K, R, alpha_wsp) Controller
//      - 200,000-token (20 x 10,000) exact log-space stability & throughput/chatter/false-cut A/B
//      - Direct asymmetric DEEP_PROOF guard & NaN/Inf fail-closed verification
//      - Sub-microsecond C++20 latency benchmark (< 1.0 us/tok)
//   2. Live W147-C Hawkes + Blackwell 4D server hook helper (LiveGovObserver)
//      - Default-OFF gating, ch0/ch1 arrival tracking, physical SLA scaling (cache_hit_frac -> %)
//      - 4-thread concurrent stress test (20,000 arrivals + completions + live snapshot reader)
//      - Arrival hook latency benchmark
//   3. Settings registry & lock-free telemetry roundtrip (NEFON_B4_HMM_JOINT_CONTROLLER default "0")
//
// Compile with -UNDEBUG -Wall -Wextra -Werror -Wpedantic (g++ ASan/UBSan & clang++ -O3).

#include "nemochonk_w148_b_hmm_controller.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace w147c = hf::nemochonk::w147c;
namespace w148b = hf::nemochonk::w148b;

static double next_normal(w147c::SplitMix64& rng) noexcept {
    const double u1 = std::max(1e-15, rng.next_uniform());
    const double u2 = rng.next_uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

struct PolicyMetrics {
    const char* name = "";
    double raw_tps = 0.0;
    double eff_tps = 0.0;
    double eff_gain_pct = 0.0;
    double hard_ret_pct = 0.0;
    double dp_fcut_pct = 0.0;
    double loop_cut_pct = 0.0;
    double sw_per_1k = 0.0;
    double dp_occ_pct = 0.0;
    double dp_acc_pct = 0.0;
    double ns_per_tok = 0.0;
    double max_post_sum_err = 0.0;
};

// H168C / H177B 820 GB/s hardware step cost model anchored to static M=8, K=10, R=1 = 1,122.77 tok/s.
static double step_time_ms_for_action(const w148b::MkraAction& a, bool use_mall_k4_r3) noexcept {
    // Baseline M=8, K=10, R=1 yields 8 tok / 7.12523 ms = 1,122.77 tok/s.
    // On EXL3 @ 820 GB/s, dense/attention/draft floor is ~4.325 ms and MoE adds ~0.280 ms/K (~39% MoE share).
    constexpr double kBaseFloorMs = 4.32523;
    constexpr double kMoeMsPerK = 0.28000;  // 10 * 0.280 = 2.800 -> total 7.12523 ms @ K=10
    double ms = kBaseFloorMs + static_cast<double>(a.k) * kMoeMsPerK;
    // Refinement passes R > 1 on S2_DEEP_PROOF:
    //   MALL_K4_R3: 80.5 MiB / 820 GB/s (~0.0982 ms) + 72 us = 0.1702 ms per extra pass.
    if (a.r > 1) {
        const double extra_r = static_cast<double>(a.r - 1);
        const double per_pass_ms = use_mall_k4_r3 ? (0.0982 + 0.072) : 0.450;
        ms += extra_r * per_pass_ms;
    }
    return ms;
}

static void accumulate_step(uint8_t true_s,
                            const w148b::MkraAction& a,
                            uint8_t act_s,
                            bool use_mall_k4_r3,
                            double& tot_ms,
                            double& tot_raw_tok,
                            double& loop_saved_tok,
                            double& hard_kept,
                            double& hard_total,
                            uint64_t& dp_true_cnt,
                            uint64_t& dp_fcut_cnt,
                            uint64_t& dp_mode_cnt,
                            uint64_t& dp_match_cnt,
                            uint64_t& loop_true_cnt,
                            uint64_t& loop_cut_cnt) noexcept {
    constexpr uint8_t kS2 = static_cast<uint8_t>(w148b::HmmState::S2_DeepProof);
    constexpr uint8_t kS3 = static_cast<uint8_t>(w148b::HmmState::S3_LoopTrap);

    const double dt_ms = step_time_ms_for_action(a, use_mall_k4_r3);
    const double raw_tok = static_cast<double>(a.m);
    tot_ms += dt_ms;
    tot_raw_tok += raw_tok;

    // Exact H168A LOOP_TRAP compression: alpha_wsp=1.0 cuts 40.4% of wasted circular tokens
    // (alpha_wsp=0.85 cuts ~34.3%). Exact H177B eff_tps = raw_tps * tot_raw / (tot_raw - loop_saved).
    if (true_s == kS3) {
        ++loop_true_cnt;
        if (a.alpha_wsp > 0.0) {
            const double cut_frac = 0.404 * std::min(1.0, a.alpha_wsp);
            loop_saved_tok += raw_tok * cut_frac;
            if (a.alpha_wsp >= 0.85) ++loop_cut_cnt;
        }
    }

    // Track DEEP_PROOF false cuts (H177B definition: cutting a true DEEP_PROOF token
    // with K <= 6 or alpha_wsp >= 0.85) and occupancy/accuracy.
    if (act_s == kS2) ++dp_mode_cnt;
    if (true_s == kS2) {
        ++dp_true_cnt;
        if (act_s == kS2) {
            ++dp_match_cnt;
        }
        if (a.k <= 6 || a.alpha_wsp >= 0.85) {
            ++dp_fcut_cnt;
        }
        // Hard reasoning retention penalty calibrated to H161A (K=6: -24.15%) & H168A (WSP: -18.33 pp).
        hard_total += 1.0;
        double drop = 0.0;
        if (a.k <= 6) drop += 0.2415;
        if (a.alpha_wsp > 0.0) drop += 0.1833 * a.alpha_wsp;
        hard_kept += std::max(0.0, 1.0 - drop);
    }
}

static void test_hmm_guard_and_fail_closed() {
    w148b::HmmConfig cfg{};
    cfg.dp_enter_thresh = 0.35;
    cfg.dp_exit_thresh = 0.12;
    cfg.dp_min_dwell = 6;
    cfg.r_deep = 3;
    w148b::HmmJointController ctl(cfg);

    // 1. Fail-closed on NaN/Inf observation features.
    const auto d_nan = ctl.step(w148b::HmmObs{std::numeric_limits<double>::quiet_NaN(), 0.2, 0.8});
    assert(d_nan.fail_closed);
    assert(d_nan.active_state == static_cast<uint8_t>(w148b::HmmState::S2_DeepProof));
    assert(d_nan.action.m == 8 && d_nan.action.k == 10 && d_nan.action.r == 3 && d_nan.action.alpha_wsp == 0.0);

    const auto d_inf = ctl.step(w148b::HmmObs{1.5, std::numeric_limits<double>::infinity(), 0.8});
    assert(d_inf.fail_closed);
    assert(d_inf.active_state == static_cast<uint8_t>(w148b::HmmState::S2_DeepProof));
    assert(ctl.fail_closed_steps() == 2);

    // 2. Asymmetric guard: strong S3_LOOP_TRAP observations cannot exit S2 before dwell >= 6.
    ctl.reset();
    // First step starts in S2 (dwell=0->1); run 5 strong loop observations (dwell reaches 5).
    for (int i = 0; i < 5; ++i) {
        const auto d = ctl.step(w148b::HmmObs{0.8, 0.75, 0.05});
        assert(d.active_state == static_cast<uint8_t>(w148b::HmmState::S2_DeepProof));
        assert(d.dp_dwell == static_cast<uint32_t>(i + 1));
    }
    // Feed enough strong loop observations so dwell >= 6 AND post[2] < 0.12 -> must exit S2 to S3.
    bool exited_to_s3 = false;
    for (int i = 0; i < 15; ++i) {
        const auto d = ctl.step(w148b::HmmObs{0.8, 0.75, 0.05});
        if (d.active_state == static_cast<uint8_t>(w148b::HmmState::S3_LoopTrap)) {
            assert(d.posterior[2] < 0.12);
            exited_to_s3 = true;
            break;
        }
    }
    assert(exited_to_s3);

    // 3. Re-enter S2 immediately when post[2] >= 0.35 (no dwell delay on entry!).
    bool reentered_s2 = false;
    for (int i = 0; i < 15; ++i) {
        const auto d = ctl.step(w148b::HmmObs{1.48, 0.36, 0.92});
        if (d.posterior[2] >= 0.35) {
            assert(d.active_state == static_cast<uint8_t>(w148b::HmmState::S2_DeepProof));
            assert(d.dp_dwell == 1);
            reentered_s2 = true;
            break;
        }
    }
    assert(reentered_s2);
    std::printf("HMM_GUARD_AND_FAIL_CLOSED PASS\n");
}

static void test_hmm_200k_trace_ab() {
    constexpr std::size_t kNumTraj = 20;
    constexpr std::size_t kTrajLen = 10000;
    constexpr std::size_t kTotalTok = kNumTraj * kTrajLen;  // 200,000 tokens

    const w148b::HmmModelParams model{};
    w147c::SplitMix64 rng(0x148B0001ULL);

    // Generate exact 20 x 10,000 = 200,000-token 5-regime trace using H177B segment menu
    // (real reasoning segments last ~130-230 tokens, matching Lean/math/agentic code traces).
    struct SegSpec { uint8_t state; double mean_len; double weight; };
    constexpr std::array<SegSpec, 5> kSegMenu{{
        {0, 150.0, 0.31},  // S0_BOILERPLATE
        {1, 150.0, 0.19},  // S1_STRUCTURED_CODE (explore)
        {2, 230.0, 0.21},  // S2_DEEP_PROOF
        {3, 150.0, 0.17},  // S3_LOOP_TRAP
        {4, 130.0, 0.12},  // S4_TRANSITION (closure)
    }};
    constexpr std::array<double, 5> kSegWeights{{0.31, 0.19, 0.21, 0.17, 0.12}};

    std::vector<uint8_t> true_states;
    std::vector<w148b::HmmObs> obs;
    true_states.reserve(kTotalTok);
    obs.reserve(kTotalTok);

    std::array<uint64_t, w148b::kHmmNumStates> state_counts{};
    for (std::size_t tr = 0; tr < kNumTraj; ++tr) {
        std::size_t emitted = 0;
        uint8_t cur_s = 0;
        while (emitted < kTrajLen) {
            const std::size_t pick = rng.next_choice(kSegWeights);
            uint8_t s = kSegMenu[pick].state;
            if (s == cur_s) s = static_cast<uint8_t>((s + 1) % 5);
            cur_s = s;
            std::size_t dur = static_cast<std::size_t>(
                std::max(25.0, kSegMenu[pick].mean_len * (0.60 + 0.85 * rng.next_uniform())));
            dur = std::min(dur, kTrajLen - emitted);
            for (std::size_t k = 0; k < dur; ++k) {
                ++state_counts[cur_s];
                true_states.push_back(cur_s);
                obs.push_back(w148b::HmmObs{
                    model.mean[cur_s][0] + model.stddev[cur_s][0] * next_normal(rng),
                    model.mean[cur_s][1] + model.stddev[cur_s][1] * next_normal(rng),
                    model.mean[cur_s][2] + model.stddev[cur_s][2] * next_normal(rng),
                });
            }
            emitted += dur;
        }
    }

    std::printf("TRACE_MIX total=%zu S0=%.2f%% S1=%.2f%% S2_DP=%.2f%% S3_LT=%.2f%% S4=%.2f%%\n",
                kTotalTok,
                100.0 * static_cast<double>(state_counts[0]) / static_cast<double>(kTotalTok),
                100.0 * static_cast<double>(state_counts[1]) / static_cast<double>(kTotalTok),
                100.0 * static_cast<double>(state_counts[2]) / static_cast<double>(kTotalTok),
                100.0 * static_cast<double>(state_counts[3]) / static_cast<double>(kTotalTok),
                100.0 * static_cast<double>(state_counts[4]) / static_cast<double>(kTotalTok));

    auto run_static_base = [&]() -> PolicyMetrics {
        double tot_ms = 0.0, tot_raw = 0.0, loop_saved = 0.0, hk = 0.0, ht = 0.0;
        uint64_t dpt = 0, dpf = 0, dpm = 0, dpmatch = 0, lt = 0, lc = 0;
        const w148b::MkraAction base_a{8, 10, 1, 0.0};
        constexpr uint8_t kS2 = static_cast<uint8_t>(w148b::HmmState::S2_DeepProof);
        for (std::size_t i = 0; i < kTotalTok; ++i) {
            accumulate_step(true_states[i], base_a, kS2, false,
                            tot_ms, tot_raw, loop_saved, hk, ht, dpt, dpf, dpm, dpmatch, lt, lc);
        }
        PolicyMetrics m{};
        m.name = "STATIC_M8_K10_R1_BASELINE";
        m.raw_tps = tot_raw / (tot_ms * 1e-3);
        m.eff_tps = m.raw_tps * (tot_raw / std::max(1.0, tot_raw - loop_saved));
        m.hard_ret_pct = 100.0 * hk / std::max(1e-12, ht);
        m.dp_fcut_pct = 100.0 * static_cast<double>(dpf) / std::max<uint64_t>(1, dpt);
        m.loop_cut_pct = 100.0 * static_cast<double>(lc) / std::max<uint64_t>(1, lt);
        m.dp_occ_pct = 100.0 * static_cast<double>(dpm) / static_cast<double>(kTotalTok);
        m.dp_acc_pct = 100.0 * static_cast<double>(dpmatch) / std::max<uint64_t>(1, dpt);
        return m;
    };

    auto run_entropy_gate = [&]() -> PolicyMetrics {
        w148b::SingleTokenEntropyGate gate(1);
        double tot_ms = 0.0, tot_raw = 0.0, loop_saved = 0.0, hk = 0.0, ht = 0.0;
        uint64_t dpt = 0, dpf = 0, dpm = 0, dpmatch = 0, lt = 0, lc = 0;
        uint64_t total_sw = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t tr = 0; tr < kNumTraj; ++tr) {
            gate.reset();
            const std::size_t base = tr * kTrajLen;
            for (std::size_t t = 0; t < kTrajLen; ++t) {
                const uint8_t s = gate.step(obs[base + t].entropy);
                const auto a = gate.action(s);
                accumulate_step(true_states[base + t], a, s, false,
                                tot_ms, tot_raw, loop_saved, hk, ht, dpt, dpf, dpm, dpmatch, lt, lc);
            }
            total_sw += gate.mode_switches();
        }
        const auto t1 = std::chrono::steady_clock::now();
        PolicyMetrics m{};
        m.name = "SINGLE_TOKEN_ENTROPY_GATE";
        m.raw_tps = tot_raw / (tot_ms * 1e-3);
        m.eff_tps = m.raw_tps * (tot_raw / std::max(1.0, tot_raw - loop_saved));
        m.hard_ret_pct = 100.0 * hk / std::max(1e-12, ht);
        m.dp_fcut_pct = 100.0 * static_cast<double>(dpf) / std::max<uint64_t>(1, dpt);
        m.loop_cut_pct = 100.0 * static_cast<double>(lc) / std::max<uint64_t>(1, lt);
        m.sw_per_1k = 1000.0 * static_cast<double>(total_sw) / static_cast<double>(kTotalTok);
        m.dp_occ_pct = 100.0 * static_cast<double>(dpm) / static_cast<double>(kTotalTok);
        m.dp_acc_pct = 100.0 * static_cast<double>(dpmatch) / std::max<uint64_t>(1, dpt);
        m.ns_per_tok = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kTotalTok);
        return m;
    };

    auto run_hmm = [&](const char* name, uint8_t r_deep, bool mall_k4_r3) -> PolicyMetrics {
        w148b::HmmConfig cfg{};
        cfg.dp_enter_thresh = 0.35;
        cfg.dp_exit_thresh = 0.12;
        cfg.dp_min_dwell = 6;
        cfg.r_deep = r_deep;
        w148b::HmmJointController ctl(cfg, model);

        double tot_ms = 0.0, tot_raw = 0.0, loop_saved = 0.0, hk = 0.0, ht = 0.0;
        uint64_t dpt = 0, dpf = 0, dpm = 0, dpmatch = 0, lt = 0, lc = 0;
        uint64_t total_sw = 0;
        double max_sum_err = 0.0;

        for (std::size_t tr = 0; tr < kNumTraj; ++tr) {
            ctl.reset();
            const std::size_t base = tr * kTrajLen;
            for (std::size_t t = 0; t < kTrajLen; ++t) {
                const auto d = ctl.step(obs[base + t]);
                assert(!d.fail_closed);
                double psum = 0.0;
                for (std::size_t j = 0; j < w148b::kHmmNumStates; ++j) {
                    assert(std::isfinite(d.log_alpha[j]));
                    assert(std::isfinite(d.posterior[j]) && d.posterior[j] >= 0.0);
                    psum += d.posterior[j];
                }
                const double err = std::abs(psum - 1.0);
                if (err > max_sum_err) max_sum_err = err;
                accumulate_step(true_states[base + t], d.action, d.active_state, mall_k4_r3,
                                tot_ms, tot_raw, loop_saved, hk, ht, dpt, dpf, dpm, dpmatch, lt, lc);
            }
            total_sw += ctl.mode_switches();
        }
        assert(max_sum_err < 1e-12);

        // Isolated pure C++ HMM forward-filter benchmark over all 200,000 tokens.
        ctl.reset();
        double sink = 0.0;
        const auto bt0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kTotalTok; ++i) {
            const auto d = ctl.step(obs[i]);
            sink += d.posterior[2];
        }
        const auto bt1 = std::chrono::steady_clock::now();
        volatile double prevent_opt = sink;
        (void)prevent_opt;

        PolicyMetrics m{};
        m.name = name;
        m.raw_tps = tot_raw / (tot_ms * 1e-3);
        m.eff_tps = m.raw_tps * (tot_raw / std::max(1.0, tot_raw - loop_saved));
        m.hard_ret_pct = 100.0 * hk / std::max(1e-12, ht);
        m.dp_fcut_pct = 100.0 * static_cast<double>(dpf) / std::max<uint64_t>(1, dpt);
        m.loop_cut_pct = 100.0 * static_cast<double>(lc) / std::max<uint64_t>(1, lt);
        m.sw_per_1k = 1000.0 * static_cast<double>(total_sw) / static_cast<double>(kTotalTok);
        m.dp_occ_pct = 100.0 * static_cast<double>(dpm) / static_cast<double>(kTotalTok);
        m.dp_acc_pct = 100.0 * static_cast<double>(dpmatch) / std::max<uint64_t>(1, dpt);
        m.ns_per_tok = std::chrono::duration<double, std::nano>(bt1 - bt0).count() / static_cast<double>(kTotalTok);
        m.max_post_sum_err = max_sum_err;
        return m;
    };

    auto m_base = run_static_base();
    auto m_ent = run_entropy_gate();
    auto m_r1 = run_hmm("HMM_JOINT_MKRA_R1_MATCHED", 1, false);
    auto m_r3 = run_hmm("HMM_JOINT_MKRA_MALL_K4_R3", 3, true);

    for (auto* m : {&m_ent, &m_r1, &m_r3}) {
        m->eff_gain_pct = 100.0 * (m->eff_tps - m_base.eff_tps) / m_base.eff_tps;
    }

    for (const auto* m : {&m_base, &m_ent, &m_r1, &m_r3}) {
        std::printf(
            "HMM_AB name=%s raw_tps=%.2f eff_tps=%.2f gain=%+.2f%% hard_ret=%.2f%% "
            "dp_fcut=%.3f%% loop_cut=%.1f%% sw_1k=%.2f dp_occ=%.1f%% dp_acc=%.1f%% "
            "ns_tok=%.2f max_sum_err=%.2e\n",
            m->name, m->raw_tps, m->eff_tps, m->eff_gain_pct, m->hard_ret_pct,
            m->dp_fcut_pct, m->loop_cut_pct, m->sw_per_1k, m->dp_occ_pct, m->dp_acc_pct,
            m->ns_per_tok, m->max_post_sum_err);
    }

    const double fcut_ratio = m_ent.dp_fcut_pct / std::max(1e-6, m_r1.dp_fcut_pct);
    const double sw_ratio = m_ent.sw_per_1k / std::max(1e-6, m_r1.sw_per_1k);
    std::printf("HMM_IMPROVEMENT fcut_reduction=%.2fx chatter_reduction=%.2fx\n",
                fcut_ratio, sw_ratio);

    // Verify all prompt gates strictly!
    assert(m_ent.dp_fcut_pct > 15.0);
    assert(m_ent.sw_per_1k > 400.0);

    assert(m_r1.dp_fcut_pct < 1.0);
    assert(m_r1.sw_per_1k < 40.0);
    assert(m_r1.hard_ret_pct >= 99.0);
    assert(m_r1.eff_gain_pct >= 10.0 && m_r1.eff_gain_pct <= 15.0);
    assert(fcut_ratio > 50.0);
    assert(sw_ratio > 15.0);
    assert(m_r1.max_post_sum_err < 1e-12);

    assert(m_r3.dp_fcut_pct < 1.0);
    assert(m_r3.sw_per_1k < 40.0);
    assert(m_r3.hard_ret_pct >= 99.0);
    assert(m_r3.eff_tps > m_base.eff_tps);
    assert(m_r3.max_post_sum_err < 1e-12);

#if !defined(__SANITIZE_ADDRESS__)
    assert(m_r1.ns_per_tok < 1000.0);
#endif
}

static void test_live_gov_observer_and_4thread_stress() {
    w147c::LiveGovState state{};
    w148b::LiveGovObserver obs(&state);

    // 1. Strictly zero-effect when disabled (default).
    assert(!obs.enabled());
    const auto off_a = obs.observe_arrival(1.0, 0);
    const auto off_p = obs.observe_physical(110.0, 170.0, 74.0, 0.70);
    assert(!off_a.observed);
    assert(!off_p.observed);
    const auto snap0 = state.snapshot();
    assert(!snap0.enabled);
    assert(snap0.events_seen == 0);
    assert(snap0.lambda_t == 0.0);

    // 2. Enabled single-threaded verification (both ch0 prefill & ch1 tool-retry).
    obs.set_enabled(true);
    const auto a0 = obs.observe_arrival(10.0, 0);
    const auto a1 = obs.observe_arrival(10.05, 1);
    const auto a2 = obs.observe_arrival(10.12, 0);
    assert(a0.observed && a1.observed && a2.observed);
    assert(a2.events_seen == 3);
    assert(a2.ch0_events == 2 && a2.ch1_events == 1);
    assert(a2.lambda_t > 0.0 && std::isfinite(a2.lambda_t));
    assert(a2.lambda_2d_total > 0.0 && std::isfinite(a2.lambda_2d_total));

    // Cache hit fraction 0.72 -> 72.0% >= 60.0% SLA target -> all 4 SLAs satisfied (dist_to_sla == 0).
    const auto p_ok = obs.observe_physical(105.0, 175.0, 74.0, 0.72);
    assert(p_ok.observed && p_ok.samples_seen == 1);
    assert(p_ok.dist_to_sla == 0.0);
    assert(p_ok.worst_sla_margin > 0.0);
    assert(p_ok.recommended_profile >= 0 &&
           p_ok.recommended_profile < static_cast<int>(w147c::kBwNumActions));

    // Breached sample (high TTFT, low TPS, high T_junc, low hit frac) must yield dist_to_sla > 0.
    const auto p_bad = obs.observe_physical(240.0, 90.0, 95.0, 0.10);
    assert(p_bad.observed && p_bad.dist_to_sla > 0.0);

    // Non-finite input sanitization.
    const auto p_nan = obs.observe_physical(
        std::numeric_limits<double>::quiet_NaN(), -1.0,
        std::numeric_limits<double>::infinity(), 2.5);
    assert(p_nan.observed && std::isfinite(p_nan.dist_to_sla) && std::isfinite(p_nan.worst_sla_margin));

    const auto snap1 = state.snapshot();
    assert(snap1.enabled);
    assert(snap1.events_seen == 3);
    assert(snap1.lambda_t > 0.0);
    assert(snap1.dist_to_sla > 0.0);

    // 3. 4-thread race stress (4 workers x 5,000 arrivals + completions + 1 concurrent reader).
    obs.reset();
    obs.set_enabled(true);
    constexpr int kWorkers = 4;
    constexpr int kPerWorker = 5000;
    std::atomic<bool> done{false};
    std::atomic<uint64_t> reader_checks{0};

    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            const auto s = state.snapshot();
            assert(std::isfinite(s.lambda_t));
            assert(std::isfinite(s.branching_ratio_hat));
            assert(std::isfinite(s.dist_to_sla));
            assert(std::isfinite(s.worst_sla_margin));
            reader_checks.fetch_add(1, std::memory_order_relaxed);
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w]() {
            const uint8_t ch = static_cast<uint8_t>(w & 1);
            for (int i = 0; i < kPerWorker; ++i) {
                const double t = 100.0 + static_cast<double>(i) * 0.002 + static_cast<double>(w) * 0.0003;
                const auto ar = obs.observe_arrival(t, ch);
                assert(ar.observed && ar.lambda_t > 0.0);
                const auto pr = obs.observe_physical(110.0 + (i % 15), 165.0 + (i % 10), w148b::kNominalTJuncC, 0.65);
                assert(pr.observed && std::isfinite(pr.dist_to_sla));
            }
        });
    }
    for (auto& th : workers) th.join();
    done.store(true, std::memory_order_release);
    reader.join();

    const auto snap_fin = state.snapshot();
    const uint64_t fin_ch0 = obs.ch0_events();
    const uint64_t fin_ch1 = obs.ch1_events();
    const uint64_t fin_phys = obs.physical_samples();
    assert(snap_fin.events_seen == static_cast<uint64_t>(kWorkers * kPerWorker));
    assert(fin_ch0 == static_cast<uint64_t>(2 * kPerWorker));
    assert(fin_ch1 == static_cast<uint64_t>(2 * kPerWorker));
    assert(fin_phys == static_cast<uint64_t>(kWorkers * kPerWorker));
    assert(snap_fin.lambda_t > 0.0);
    assert(std::isfinite(snap_fin.dist_to_sla));
    assert(reader_checks.load() > 0);

    // 4. Single-thread arrival hook latency benchmark (100,000 arrivals).
    obs.reset();
    obs.set_enabled(true);
    constexpr int kBench = 100000;
    const auto bt0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (int i = 0; i < kBench; ++i) {
        const auto ar = obs.observe_arrival(static_cast<double>(i) * 0.01, static_cast<uint8_t>(i & 1));
        sink += ar.lambda_t;
    }
    const auto bt1 = std::chrono::steady_clock::now();
    const double ns_per_arr = std::chrono::duration<double, std::nano>(bt1 - bt0).count() / static_cast<double>(kBench);
    volatile double prevent_opt = sink;
    (void)prevent_opt;

    std::printf(
        "LIVE_GOV_HOOK_TEST events=%llu ch0=%llu ch1=%llu phys=%llu lambda_t=%.3f dist_to_sla=%.4f "
        "worst_margin=%+.4f reader_checks=%llu ns_per_arrival=%.2f\n",
        static_cast<unsigned long long>(snap_fin.events_seen),
        static_cast<unsigned long long>(fin_ch0),
        static_cast<unsigned long long>(fin_ch1),
        static_cast<unsigned long long>(fin_phys),
        snap_fin.lambda_t, snap_fin.dist_to_sla, snap_fin.worst_sla_margin,
        static_cast<unsigned long long>(reader_checks.load()),
        ns_per_arr);

#if !defined(__SANITIZE_ADDRESS__)
    assert(ns_per_arr < 200.0);
#endif
}

static void test_registry_and_hmm_telemetry() {
    const auto* gov_spec = hf::settings::find_spec("NEFON_B4_HAWKES_BLACKWELL_GOV");
    assert(gov_spec != nullptr);
    assert(gov_spec->type == hf::settings::Type::Bool);
    assert(std::string(gov_spec->default_value) == "0");
    assert(!gov_spec->reserved);

    const auto* hmm_spec = hf::settings::find_spec("NEFON_B4_HMM_JOINT_CONTROLLER");
    assert(hmm_spec != nullptr);
    assert(hmm_spec->type == hf::settings::Type::Bool);
    assert(std::string(hmm_spec->default_value) == "0");
    assert(!hmm_spec->reserved);

    auto& hs = w148b::live_hmm_state();
    hs.set_enabled(false);
    assert(!hs.snapshot().enabled);

    hs.set_enabled(true);
    w148b::HmmJointController ctl{};
    const auto dec = ctl.step(w148b::HmmObs{1.85, 0.22, 0.88});
    hs.publish(dec, ctl.steps(), ctl.mode_switches());
    const auto snap = hs.snapshot();
    assert(snap.enabled);
    assert(snap.steps == 1);
    assert(snap.active_state == static_cast<uint8_t>(w148b::HmmState::S2_DeepProof));
    assert(snap.m == 8 && snap.k == 10);
    double psum = 0.0;
    for (double p : snap.posterior) psum += p;
    assert(std::abs(psum - 1.0) < 1e-12);
    hs.set_enabled(false);
    std::printf("W148B_REGISTRY_AND_TELEMETRY PASS\n");
}

int main() {
    test_hmm_guard_and_fail_closed();
    test_hmm_200k_trace_ab();
    test_live_gov_observer_and_4thread_stress();
    test_registry_and_hmm_telemetry();
    std::printf("W148_B_ALL_TESTS_PASS=1\n");
    return 0;
}
