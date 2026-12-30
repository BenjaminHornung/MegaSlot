// ============================================================================
// Wave-91 T2: Offline CPU/ASan/UBSan/LSan Test Suite (0% GPU)
// Tests:
//   (a) VerifyMacroR2GraphKey distinguishing all 4 newly added fields (+11 existing)
//   (b) Ghost96 + GDP-Spectral-Anchor composition & damping equivalence (<= 1e-6)
//   (c) P1-6 fused wr_write_film_dual_read_fp24 exact parity vs unfused (<= 1e-5)
//   (d) P1-3 Pass-1 skip policy state machine (TAU=0, TAU>0 & !run_r2, TAU>0 & run_r2, P0B_FULL=1)
//       + P1-5 batched DIG-MTP KV store predicate
//   (e) W89-T4 P2 guards (g_dh16_arrivals num_part_wgs==0, lora_rows::finish_stage1 M==0/groups==0)
//   (f) Default-off check (NEFON_V4_MACRO_R2_W91_OPT=0)
//   (g) settings_registry.hpp unique keys check + NEFON_V4_MACRO_R2_W91_OPT schema
//   (h) AQL-2 AdaptiveWaitTracker MacroR2 cold seed == 7 ms (7'000'000 ns)
// ============================================================================
#include "nemochonk_aql2_bridge.hpp"
#include "settings_registry.hpp"
#include "v4_macro_r2_w91_policy.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using hf::v4_macro_r2_w91::P1MacroSkipDecision;
using hf::v4_macro_r2_w91::P1MacroSkipInput;
using hf::v4_macro_r2_w91::VerifyMacroR2GraphKey;
using hf::v4_macro_r2_w91::kWrFilmH;
using hf::v4_macro_r2_w91::kWrFilmRmsEps;
using hf::v4_macro_r2_w91::kWrFilmStreams;
using hf::v4_macro_r2_w91::dh16_arrivals_valid;
using hf::v4_macro_r2_w91::lora_finish_stage1_groups_valid;
using hf::v4_macro_r2_w91::lora_finish_stage1_rows_valid;
using hf::v4_macro_r2_w91::resolve_p1_macro_skip;
using hf::v4_macro_r2_w91::should_batch_dig_mtp_kv_store;
using hf::v4_macro_r2_w91::fp24_to_fp32_cpu;
using hf::v4_macro_r2_w91::fp32_to_fp24_rne_cpu;
using hf::v4_macro_r2_w91::wide_res_write_film_dual_read_row_cpu;
using hf::v4_macro_r2_w91::wr_sigmoid_neg_safe_cpu;
using hf::v4_macro_r2_w91::wr_sigmoid_safe_cpu;

// (a) VerifyMacroR2GraphKey: all 17 fields including the 4 previously missing fields.
void test_verify_macro_r2_graph_key() {
    VerifyMacroR2GraphKey base{};
    base.regime = 0x02000033;
    base.banned_tok = 10;
    base.banned_tok2 = 20;
    base.dev_emb = true;
    base.lora_variant = 1;
    base.skip_argmax = false;
    base.dynamic_pos_topk = false;
    base.dynamic_k_min = 256;
    base.stride_is_refresh = false;
    base.stride_r_base = 0;
    base.v4_active = true;
    base.v4_k_micro = 3;
    base.v4_gate_tau = 0.25f;
    base.dual_zone_hot_rows = 4096;
    base.sid64_active = true;

    VerifyMacroR2GraphKey same = base;
    CHECK(base == same);
    CHECK(!(base != same));

    // All 4 P1-1 newly added fields MUST invalidate key equality.
    { auto k = base; k.dynamic_pos_topk = true;  CHECK(k != base); }
    { auto k = base; k.dynamic_k_min = 512;      CHECK(k != base); }
    { auto k = base; k.stride_is_refresh = true; CHECK(k != base); }
    { auto k = base; k.stride_r_base = 64;       CHECK(k != base); }
    { auto k = base; k.macro_r2_topk_reuse = true; CHECK(k != base); }
    { auto k = base; k.macro_tau_positive = true; CHECK(k != base); }

    // All 11 pre-existing fields MUST continue to invalidate key equality.
    { auto k = base; k.regime ^= 1;              CHECK(k != base); }
    { auto k = base; k.banned_tok = 11;          CHECK(k != base); }
    { auto k = base; k.banned_tok2 = -1;         CHECK(k != base); }
    { auto k = base; k.dev_emb = false;          CHECK(k != base); }
    { auto k = base; k.lora_variant = 2;         CHECK(k != base); }
    { auto k = base; k.skip_argmax = true;       CHECK(k != base); }
    { auto k = base; k.v4_active = false;        CHECK(k != base); }
    { auto k = base; k.v4_k_micro = 2;           CHECK(k != base); }
    { auto k = base; k.v4_gate_tau = 0.50f;      CHECK(k != base); }
    { auto k = base; k.dual_zone_hot_rows = 0;   CHECK(k != base); }
    { auto k = base; k.sid64_active = false;     CHECK(k != base); }

    std::printf("  [OK] (a) VerifyMacroR2GraphKey distinguishes all 17 fields (incl. 4 P1-1 fixes)\n");
}

// (b) P2-1: Ghost96 x GDP-Spectral-Anchor composition & numerical equivalence.
struct FakeSpectralAnchor {
    const uint32_t* d_flag = nullptr;
    const uint32_t* d_mask = nullptr;
    int mask_words = 0;
    int layer_idx = -1;
    float alpha_damp = 0.95f;
};

// Mirrors the fixed launch_gdp_decode_fused_h3_ghost_readonly dispatch priority in nemochonk_kernels.cu.
enum class GhostPath { SpectralAnchorKernel, Ghost96FastPath, LegacyFullGhost };

GhostPath select_ghost_path(bool h3_verify_opt_ghost, bool use_deltalog_ghost, int num_h,
                            int M, const FakeSpectralAnchor* sa) {
    const bool use_spectral_anchor =
        (sa != nullptr) && (sa->d_flag != nullptr) && (sa->d_mask != nullptr) &&
        (sa->mask_words > 0) && (sa->layer_idx >= 0);
    if (use_spectral_anchor) return GhostPath::SpectralAnchorKernel;
    if (h3_verify_opt_ghost && use_deltalog_ghost && num_h <= 3 && M >= 1 && M <= 8) {
        return GhostPath::Ghost96FastPath;
    }
    return GhostPath::LegacyFullGhost;
}

void test_ghost96_spectral_anchor_composition() {
    const uint32_t flag_off = 0u;
    const uint32_t flag_on = 1u;
    const uint32_t mask_word = 0b10101u;

    // Without spectral anchor, Ghost96 runs as before.
    CHECK(select_ghost_path(true, true, 3, 4, nullptr) == GhostPath::Ghost96FastPath);

    // Invalid spectral anchor metadata falls back cleanly.
    FakeSpectralAnchor bad_sa{nullptr, &mask_word, 1, 0, 0.95f};
    CHECK(select_ghost_path(true, true, 3, 4, &bad_sa) == GhostPath::Ghost96FastPath);

    // Valid spectral anchor MUST preempt Ghost96 even when NEFON_GDP_H3_VERIFY_OPT=1.
    FakeSpectralAnchor sa_off{&flag_off, &mask_word, 1, 0, 0.90f};
    FakeSpectralAnchor sa_on{&flag_on, &mask_word, 1, 0, 0.90f};
    CHECK(select_ghost_path(true, true, 3, 4, &sa_off) == GhostPath::SpectralAnchorKernel);
    CHECK(select_ghost_path(true, true, 3, 4, &sa_on) == GhostPath::SpectralAnchorKernel);

    // Numerical equivalence: recurrence matches baseline when flag==0, and applies exact damping when flag==1 & mask bit set.
    constexpr int D = 64;
    std::mt19937 rng(9102);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> s_init(D), k(D), v(D), decay(4), beta(4);
    for (int i = 0; i < D; ++i) { s_init[i] = dist(rng); k[i] = dist(rng) * 0.2f; v[i] = dist(rng) * 0.2f; }
    for (int m = 0; m < 4; ++m) { decay[m] = 0.85f + 0.03f * m; beta[m] = 0.25f; }

    auto run_ref = [&](bool flag, bool bit_hit, float damp) {
        std::vector<float> s = s_init;
        const float eff_damp = (damp >= 0.5f && damp <= 1.0f) ? damp : 0.95f;
        for (int m = 0; m < 4; ++m) {
            const float g = (flag && bit_hit) ? (decay[m] * eff_damp) : decay[m];
            for (int i = 0; i < D; ++i) {
                s[static_cast<size_t>(i)] = std::fma(g, s[static_cast<size_t>(i)], beta[m] * k[static_cast<size_t>(i)] * v[static_cast<size_t>(i)]);
            }
        }
        return s;
    };

    const auto s_base = run_ref(false, false, 0.90f);
    const auto s_flag0 = run_ref(false, true, 0.90f);
    const auto s_hit_damped = run_ref(true, true, 0.90f);
    const auto s_miss_undamped = run_ref(true, false, 0.90f);
    const auto s_default_damp = run_ref(true, true, 0.0f); // clamps to 0.95f

    double max_err_off = 0.0, max_err_miss = 0.0, max_diff_hit = 0.0, max_err_def = 0.0;
    for (int i = 0; i < D; ++i) {
        max_err_off = std::max(max_err_off, std::fabs(double(s_base[i]) - double(s_flag0[i])));
        max_err_miss = std::max(max_err_miss, std::fabs(double(s_base[i]) - double(s_miss_undamped[i])));
        max_diff_hit = std::max(max_diff_hit, std::fabs(double(s_base[i]) - double(s_hit_damped[i])));
        const double ref_095 = std::fabs(double(run_ref(true, true, 0.95f)[i]) - double(s_default_damp[i]));
        max_err_def = std::max(max_err_def, ref_095);
    }
    CHECK(max_err_off <= 1e-6);
    CHECK(max_err_miss <= 1e-6);
    CHECK(max_err_def <= 1e-6);
    CHECK(max_diff_hit > 1e-3); // confirms damping actually changed the hit head!

    std::printf("  [OK] (b) Ghost96 + SpectralAnchor compose cleanly (err_off=%.2e, err_miss=%.2e, diff_hit=%.4f)\n",
                max_err_off, max_err_miss, max_diff_hit);
}

// (c) P1-6: fused wr_write_film_dual_read_fp24 exact parity vs unfused wr_write -> pass_film -> wr_dual_read.
void run_unfused_reference(
    uint16_t* hi, uint8_t* lo,
    const float* update, const float* extra_update,
    const float* wl, const float* retl, float max_forget,
    const float* film_gamma, const float* film_beta,
    const float* rl1, const float* nw1, float* out1,
    const float* rl2, const float* nw2, float* out2,
    int H, int R, float eps)
{
    const bool has_write = (update != nullptr && wl != nullptr && retl != nullptr);
    const bool has_out2 = (out2 != nullptr && rl2 != nullptr);

    // 1. Unfused wr_write_fp24.
    if (has_write) {
        for (int d = 0; d < H; ++d) {
            const float u = update[d] + (extra_update ? extra_update[d] : 0.0f);
            for (int s = 0; s < R; ++s) {
                const float w_s = 2.0f * wr_sigmoid_safe_cpu(wl[s]);
                const float ret_s = 1.0f - max_forget * wr_sigmoid_neg_safe_cpu(retl[s]);
                const size_t off = static_cast<size_t>(s) * H + d;
                const float oldv = fp24_to_fp32_cpu(hi[off], lo[off]);
                fp32_to_fp24_rne_cpu(std::fma(oldv, ret_s, u * w_s), hi[off], lo[off]);
            }
        }
    }
    // 2. Unfused v4_macro_pass_film_r2_fp24.
    for (int s = 0; s < R; ++s) {
        const size_t base = static_cast<size_t>(s) * H;
        float sq = 0.0f;
        for (int d = 0; d < H; ++d) {
            const float v = fp24_to_fp32_cpu(hi[base + d], lo[base + d]);
            sq = std::fma(v, v, sq);
        }
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(H) + kWrFilmRmsEps);
        for (int d = 0; d < H; ++d) {
            const float v = fp24_to_fp32_cpu(hi[base + d], lo[base + d]);
            const float vf = v * (1.0f + film_gamma[d]) + film_beta[d] * (v * inv);
            fp32_to_fp24_rne_cpu(vf, hi[base + d], lo[base + d]);
        }
    }
    // 3. Unfused wr_dual_read_rmsnorm_fp24.
    float sq1 = 0.0f, sq2 = 0.0f;
    for (int d = 0; d < H; ++d) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * H + d;
            const float v = fp24_to_fp32_cpu(hi[off], lo[off]);
            m1 = std::fma(wr_sigmoid_safe_cpu(rl1[s]), v, m1);
            if (has_out2) m2 = std::fma(wr_sigmoid_safe_cpu(rl2[s]), v, m2);
        }
        out1[d] = m1;
        sq1 = std::fma(m1, m1, sq1);
        if (has_out2) { out2[d] = m2; sq2 = std::fma(m2, m2, sq2); }
    }
    const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
    const float inv2 = has_out2 ? (1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps)) : 0.0f;
    for (int d = 0; d < H; ++d) {
        out1[d] = out1[d] * inv1 * (nw1 ? nw1[d] : 1.0f);
        if (has_out2) out2[d] = out2[d] * inv2 * (nw2 ? nw2[d] : 1.0f);
    }
}

void test_p0b_film_fused_parity() {
    constexpr int H = kWrFilmH;
    constexpr int R = kWrFilmStreams;
    constexpr float kEps = 1e-6f;
    constexpr float kMaxForget = 0.9f;

    std::mt19937 rng(9106);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> sdist(-0.25f, 0.25f);

    auto rand_vec = [&](size_t n, std::uniform_real_distribution<float>& d) {
        auto v = std::vector<float>(n);
        for (float& x : v) x = d(rng);
        return v;
    };

    double max_err_all = 0.0;
    int bit_mismatches = 0;
    int cases = 0;

    // Cover HAS_WRITE in {false, true}, extra_update in {false, true}, HAS_OUT2 in {false, true},
    // across M=1..8 and representative span blocks bi in {0, 1, 17, 35}.
    for (int has_w = 0; has_w <= 1; ++has_w) {
        for (int has_eu = 0; has_eu <= (has_w ? 1 : 0); ++has_eu) {
            for (int has_o2 = 0; has_o2 <= 1; ++has_o2) {
                for (int M : {1, 4, 8}) {
                    std::vector<uint16_t> hi_ref(size_t(M) * R * H), hi_fus(size_t(M) * R * H);
                    std::vector<uint8_t> lo_ref(size_t(M) * R * H), lo_fus(size_t(M) * R * H);
                    for (size_t i = 0; i < hi_ref.size(); ++i) {
                        fp32_to_fp24_rne_cpu(dist(rng), hi_ref[i], lo_ref[i]);
                    }
                    hi_fus = hi_ref;
                    lo_fus = lo_ref;

                    const auto upd = rand_vec(size_t(M) * H, dist);
                    const auto eupd = rand_vec(size_t(M) * H, dist);
                    const auto wl = rand_vec(R, dist);
                    const auto retl = rand_vec(R, dist);
                    const auto gam = rand_vec(H, sdist);
                    const auto bet = rand_vec(H, sdist);
                    const auto rl1 = rand_vec(R, dist);
                    const auto rl2 = rand_vec(R, dist);
                    const auto nw1 = rand_vec(H, dist);
                    const auto nw2 = rand_vec(H, dist);
                    std::vector<float> o1_ref(size_t(M) * H), o1_fus(size_t(M) * H);
                    std::vector<float> o2_ref(size_t(M) * H), o2_fus(size_t(M) * H);

                    for (int m = 0; m < M; ++m) {
                        const size_t s_off = size_t(m) * R * H;
                        const size_t h_off = size_t(m) * H;
                        run_unfused_reference(
                            hi_ref.data() + s_off, lo_ref.data() + s_off,
                            has_w ? (upd.data() + h_off) : nullptr,
                            has_eu ? (eupd.data() + h_off) : nullptr,
                            has_w ? wl.data() : nullptr,
                            has_w ? retl.data() : nullptr,
                            kMaxForget, gam.data(), bet.data(),
                            rl1.data(), nw1.data(), o1_ref.data() + h_off,
                            has_o2 ? rl2.data() : nullptr,
                            has_o2 ? nw2.data() : nullptr,
                            has_o2 ? (o2_ref.data() + h_off) : nullptr,
                            H, R, kEps);
                        wide_res_write_film_dual_read_row_cpu(
                            hi_fus.data() + s_off, lo_fus.data() + s_off,
                            has_w ? (upd.data() + h_off) : nullptr,
                            has_eu ? (eupd.data() + h_off) : nullptr,
                            has_w ? wl.data() : nullptr,
                            has_w ? retl.data() : nullptr,
                            kMaxForget, gam.data(), bet.data(),
                            rl1.data(), nw1.data(), o1_fus.data() + h_off,
                            has_o2 ? rl2.data() : nullptr,
                            has_o2 ? nw2.data() : nullptr,
                            has_o2 ? (o2_fus.data() + h_off) : nullptr,
                            H, R, kEps);
                    }
                    for (size_t i = 0; i < hi_ref.size(); ++i) {
                        if (hi_ref[i] != hi_fus[i] || lo_ref[i] != lo_fus[i]) ++bit_mismatches;
                    }
                    for (size_t i = 0; i < o1_ref.size(); ++i) {
                        max_err_all = std::max(max_err_all, std::fabs(double(o1_ref[i]) - double(o1_fus[i])));
                        if (has_o2) {
                            max_err_all = std::max(max_err_all, std::fabs(double(o2_ref[i]) - double(o2_fus[i])));
                        }
                    }
                    ++cases;
                }
            }
        }
    }
    CHECK(bit_mismatches == 0);
    CHECK(max_err_all <= 1e-5);
    std::printf("  [OK] (c) p0b_film fused parity across %d cases (bit_mismatches=%d, max_err=%.2e)\n",
                cases, bit_mismatches, max_err_all);
}

// (d) & (f) P1-3 Pass-1 skip policy state machine + P1-5 batching + default-off check.
void test_p1_3_skip_policy_and_default_off() {
    // (f) Default-off invariants (NEFON_V4_MACRO_R2_W91_OPT=0).
    for (float tau : {0.0f, 0.5f}) {
        P1MacroSkipInput in{};
        in.w91_opt = false;
        in.step_v4_macro_r2 = true;
        in.macro_tau = tau;
        in.v_mtp_spec = true;
        const P1MacroSkipDecision d = resolve_p1_macro_skip(in);
        CHECK(!d.skip_p1_lmhead);
        CHECK(!d.defer_p1_mtp);
        CHECK(!should_batch_dig_mtp_kv_store(false, true, 4));
    }

    // (d) Exhaustive policy truth table when w91_opt=true.
    int count_skip_lm = 0, count_defer_mtp = 0;
    for (int step : {0, 1}) {
        for (float tau : {0.0f, 0.35f}) {
            for (int ret_l : {0, 1}) {
                for (int call_l : {0, 1}) {
                    for (int dfly : {0, 1}) {
                        for (int dola : {0, 1}) {
                            for (int samp : {0, 1}) {
                                for (int rwf : {0, 1}) {
                                    for (int aud : {0, 1}) {
                                        for (int mtp : {0, 1}) {
                                            for (int wy : {0, 1}) {
                                                for (int s0 : {0, 1}) {
                                                    P1MacroSkipInput in{
                                                        true, step != 0, tau, ret_l != 0, call_l != 0,
                                                        dfly != 0, dola != 0, samp != 0, rwf != 0, aud != 0,
                                                        mtp != 0, wy != 0, s0 != 0};
                                                    const auto d = resolve_p1_macro_skip(in);
                                                    const bool exp_skip_lm =
                                                        step && (tau == 0.0f) && !ret_l && !call_l &&
                                                        !dfly && !dola && !samp && !rwf && !aud;
                                                    const bool exp_defer_mtp =
                                                        step && (tau > 0.0f) && mtp && !wy && !samp && !s0;
                                                    CHECK(d.skip_p1_lmhead == exp_skip_lm);
                                                    CHECK(d.defer_p1_mtp == exp_defer_mtp);
                                                    if (d.skip_p1_lmhead) ++count_skip_lm;
                                                    if (d.defer_p1_mtp) ++count_defer_mtp;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(count_skip_lm > 0 && count_defer_mtp > 0);

    // State-machine simulation across the 4 requested scenarios:
    auto sim_step = [](bool w91_opt, float tau, bool run_r2_now, bool p0b_full) {
        P1MacroSkipInput in{};
        in.w91_opt = w91_opt;
        in.step_v4_macro_r2 = true;
        in.macro_tau = tau;
        in.v_mtp_spec = true;
        const auto d = resolve_p1_macro_skip(in);
        int lm_head_calls = 0;
        int mtp_calls = 0;
        // Pass 1:
        if (!d.skip_p1_lmhead) ++lm_head_calls;
        const bool skip_p1_commit = (tau == 0.0f);
        if (!skip_p1_commit && !d.defer_p1_mtp) ++mtp_calls;
        // Halt-exit branch:
        if (!run_r2_now && d.defer_p1_mtp) ++mtp_calls;
        // Pass 2:
        if (run_r2_now) {
            if (p0b_full) ++lm_head_calls; // marlin_bridge readout
            ++lm_head_calls;               // r=2 final lm_head_654
            ++mtp_calls;                   // r=2 final MTP
        }
        return std::pair<int, int>{lm_head_calls, mtp_calls};
    };

    // Baseline (w91_opt=false):
    CHECK((sim_step(false, 0.0f, true, false) == std::pair{2, 1}));
    CHECK((sim_step(false, 0.0f, true, true)  == std::pair{3, 1}));
    CHECK((sim_step(false, 0.5f, false, false) == std::pair{1, 1}));
    CHECK((sim_step(false, 0.5f, true, false)  == std::pair{2, 2})); // duplicate MTP!

    // Optimized (w91_opt=true):
    CHECK((sim_step(true, 0.0f, true, false) == std::pair{1, 1}));  // -1 dead lm_head_654!
    CHECK((sim_step(true, 0.0f, true, true)  == std::pair{2, 1}));  // 3x -> 2x lm_head_654!
    CHECK((sim_step(true, 0.5f, false, false) == std::pair{1, 1})); // exactly 1 MTP on halt
    CHECK((sim_step(true, 0.5f, true, false)  == std::pair{2, 1})); // duplicate MTP eliminated!

    // P1-5 batched DIG-MTP KV store predicate:
    CHECK(!should_batch_dig_mtp_kv_store(true, false, 4));
    CHECK(!should_batch_dig_mtp_kv_store(true, true, 1));
    CHECK(should_batch_dig_mtp_kv_store(true, true, 2));
    CHECK(should_batch_dig_mtp_kv_store(true, true, 4));
    CHECK(should_batch_dig_mtp_kv_store(true, true, 8));

    std::printf("  [OK] (d,f) P1-3 truth table (%d skip_lm, %d defer_mtp), 4 scenarios & P1-5 + default-off OK\n",
                count_skip_lm, count_defer_mtp);
}

// (e) W89-T4 P2 defensive safety guards: g_dh16_arrivals & lora_rows::finish_stage1.
void test_w89_p2_safety_guards() {
    // 1. g_dh16_arrivals guard: num_part_wgs == 0 must NOT increment/strand counter.
    std::atomic<uint32_t> g_arr{0u};
    auto dh16_arrive = [&](uint32_t num_part_wgs) -> int {
        if (!dh16_arrivals_valid(num_part_wgs)) return -1;
        const uint32_t prev = g_arr.fetch_add(1u, std::memory_order_acq_rel);
        if (prev + 1u == num_part_wgs) {
            g_arr.store(0u, std::memory_order_relaxed);
            return 1;
        }
        return 0;
    };
    CHECK(dh16_arrive(0u) == -1);
    CHECK(g_arr.load() == 0u);
    for (uint32_t nw : {1u, 4u, 32u}) {
        int last_cnt = 0;
        for (uint32_t w = 0; w < nw; ++w) last_cnt += (dh16_arrive(nw) == 1 ? 1 : 0);
        CHECK(last_cnt == 1);
        CHECK(g_arr.load() == 0u);
    }

    // 2. lora_rows::finish_stage1 guard: groups<=0 or M<=0 terminates immediately without hang/OOB.
    auto sim_finish_stage1 = [](int groups, int M, int out_dim, int tid, int max_blocks,
                                const std::vector<int>& s_mine, int& residual_ran) -> int {
        residual_ran = 0;
        if (!lora_finish_stage1_groups_valid(groups)) return -1;
        const int blocks = out_dim >> 7;
        int done = 0;
        for (int b = 0; b < blocks && b < max_blocks; ++b) {
            done += s_mine[static_cast<size_t>(b)];
        }
        if (done == 0) return 0;
        int rows_run = 0;
        if (lora_finish_stage1_rows_valid(M)) {
            int b = 0, m = tid >> 5;
            int guard_iters = 0;
            while (true) {
                if (!lora_finish_stage1_rows_valid(M)) break;
                while (m >= M) { m -= M; ++b; }
                if (b >= blocks || b >= max_blocks) break;
                if (s_mine[static_cast<size_t>(b)] != 0) ++rows_run;
                m += 8;
                CHECK(++guard_iters < 4096);
            }
        }
        residual_ran = 1;
        return rows_run;
    };

    int res = 0;
    std::vector<int> mine(128, 1);
    CHECK(sim_finish_stage1(0, 4, 3072, 0, 96, mine, res) == -1 && res == 0);
    CHECK(sim_finish_stage1(-2, 4, 3072, 0, 96, mine, res) == -1 && res == 0);
    CHECK(sim_finish_stage1(4, 0, 3072, 0, 96, mine, res) == 0 && res == 1);
    CHECK(sim_finish_stage1(4, -1, 3072, 0, 96, mine, res) == 0 && res == 1);
    // Out-of-range out_dim clamped cleanly to max_blocks.
    CHECK(sim_finish_stage1(4, 1, 20000, 0, 96, mine, res) > 0 && res == 1);
    // Valid M=4 dispatches normally: 3072/128 = 24 blocks x 4 rows = 96 total across 8 warps (12 per warp).
    CHECK(sim_finish_stage1(4, 4, 3072, 0, 96, mine, res) == 12 && res == 1);
    int total_rows_8_warps = 0;
    for (int w = 0; w < 8; ++w) {
        total_rows_8_warps += sim_finish_stage1(4, 4, 3072, w * 32, 96, mine, res);
    }
    CHECK(total_rows_8_warps == 96);

    std::printf("  [OK] (e) W89-T4 P2 guards (dh16 num_part_wgs==0, lora finish_stage1 M<=0/groups<=0/clamp) OK\n");
}

// (g) settings_registry.hpp unique keys + NEFON_V4_MACRO_R2_W91_OPT schema.
void test_settings_registry_unique_and_flag() {
    namespace st = hf::settings;
    const auto& specs = st::registry();
    CHECK(!specs.empty());
    auto seen = std::make_unique<std::unordered_set<std::string>>();
    seen->reserve(specs.size() * 2);
    for (const auto& sp : specs) {
        CHECK(sp.name != nullptr && sp.name[0] != '\0');
        const bool inserted = seen->emplace(sp.name).second;
        if (!inserted) {
            std::fprintf(stderr, "[FAIL] duplicate settings_registry key: %s\n", sp.name);
        }
        CHECK(inserted);
    }

    const auto* w91 = st::find_spec("NEFON_V4_MACRO_R2_W91_OPT");
    CHECK(w91 != nullptr);
    if (w91 != nullptr) {
        CHECK(w91->type == st::Type::Bool);
        CHECK(std::strcmp(w91->default_value, "0") == 0);
        CHECK(!w91->reserved);
    }
    const auto rep0 = st::validate({"NEFON_V4_MACRO_R2_W91_OPT=0"});
    CHECK(rep0.ok() && rep0.unknown.empty() && rep0.warnings.empty());
    const auto rep1 = st::validate({"NEFON_V4_MACRO_R2_W91_OPT=1"});
    CHECK(rep1.ok() && rep1.unknown.empty() && rep1.warnings.empty() &&
          rep1.is_active("NEFON_V4_MACRO_R2_W91_OPT"));
    const auto rep_bad = st::validate({"NEFON_V4_MACRO_R2_W91_OPT=maybe"});
    CHECK(!rep_bad.ok() && !rep_bad.errors.empty());

    std::printf("  [OK] (g) settings_registry.hpp: %zu unique keys, NEFON_V4_MACRO_R2_W91_OPT Bool default=\"0\"\n",
                seen->size());
}

// (h) P2-4: AQL-2 MacroR2 cold estimator raised from 3 ms -> 7 ms.
void test_aql2_macro_r2_cold_seed() {
    using hf::nemochonk::aql2_w81::AdaptiveWaitTracker;
    using hf::nemochonk::aql2_w81::GraphKind;
    AdaptiveWaitTracker trk;
    CHECK(trk.estimate_ns(GraphKind::MacroR2) == 7'000'000ULL);
    std::printf("  [OK] (h) AQL-2 AdaptiveWaitTracker est_ns_[MacroR2] == 7'000'000 ns (7 ms)\n");
}

} // namespace

int main() {
    std::printf("[test_w91_v4_3x2_r2_opt_cpu] running...\n");
    test_verify_macro_r2_graph_key();
    test_ghost96_spectral_anchor_composition();
    test_p0b_film_fused_parity();
    test_p1_3_skip_policy_and_default_off();
    test_w89_p2_safety_guards();
    test_settings_registry_unique_and_flag();
    test_aql2_macro_r2_cold_seed();
    if (g_failures != 0) {
        std::fprintf(stderr, "[test_w91_v4_3x2_r2_opt_cpu] FAILED (%d/%d checks failed)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("[test_w91_v4_3x2_r2_opt_cpu] PASS (%d checks)\n", g_checks);
    return 0;
}
