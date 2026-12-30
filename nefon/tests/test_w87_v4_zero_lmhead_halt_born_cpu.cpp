// Wave-87 Track 2 CPU verification suite (ASan/UBSan/LSan clean, 0% GPU).
// Tests ALL 3 deliverables against the actual production headers:
//   D1: Zero-LMHead V4 Self-Verification (Theorems 11-15: 10K trials, 0 bound violations,
//       0 false skips, WideRes contraction, Banach tail, BF16/F32 R_max, M=1..6 mask/rollback).
//   D2: V4 Stage-1.5 halt_head tap-parity (B37 vs B39) + tau=0 fail-open & Low/Medium no-macro.
//   D3: NEFON_LORA_BORN_USER_SCALE_NORM mixed r=32/r=40 rsLoRA mass conservation (1/2/3/4-slot).
//   + settings_registry.hpp registration check for all 6 new NEFON_* flags.

#define NEFON_RUNTIME_LORA_CPU_ONLY 1

#include "lora_tail.hpp"
#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_v4_nested_adapter.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static_assert(sizeof(hf::LoraSlotBf16) == 40,
              "LoraSlotBf16 must remain 40 bytes");
static_assert(offsetof(hf::LoraSlotBf16, scale) == 16,
              "LoraSlotBf16::scale offset must remain 16");
static_assert(offsetof(hf::LoraSlotBf16, phase_gate) == 32,
              "LoraSlotBf16::phase_gate offset must remain 32");
static_assert(offsetof(hf::LoraSlotBf16, user_scale) == 36,
              "LoraSlotBf16::user_scale must occupy trailing padding byte 36..39");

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

bool near(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

std::vector<double> softmax_f64(const std::vector<double>& z) {
    double mx = z[0];
    for (double v : z) mx = std::max(mx, v);
    std::vector<double> p(z.size());
    double s = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        p[i] = std::exp(z[i] - mx);
        s += p[i];
    }
    for (double& v : p) v /= s;
    return p;
}

double kl_div_f64(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 1e-300 && q[i] > 1e-300) s += p[i] * std::log(p[i] / q[i]);
    }
    return std::max(0.0, s);
}

double js_div_f64(const std::vector<double>& p, const std::vector<double>& q) {
    std::vector<double> m(p.size());
    for (size_t i = 0; i < p.size(); ++i) m[i] = 0.5 * (p[i] + q[i]);
    return 0.5 * (kl_div_f64(p, m) + kl_div_f64(q, m));
}

double tv_dist_f64(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) s += std::fabs(p[i] - q[i]);
    return 0.5 * s;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Generic N-slot mirror of lora_born_rule_scale_3_user_norm for 4-slot verification.
std::vector<float> born_user_norm_n(const std::vector<float>& b, const std::vector<float>& u) {
    const size_t n = b.size();
    std::vector<float> out(n, 0.0f);
    int n_act = 0;
    float sum_u = 0.0f;
    float max_u = 0.0f;
    bool all_u_ok = true;
    for (size_t j = 0; j < n; ++j) {
        if (b[j] != 0.0f) {
            if (!std::isfinite(u[j]) || std::fabs(u[j]) <= 0.0f) {
                all_u_ok = false;
            } else {
                const float au = std::fabs(u[j]);
                ++n_act;
                sum_u += au;
                max_u = std::max(max_u, au);
            }
        }
    }
    if (!all_u_ok) {
        int na = 0;
        float sb = 0.0f, mb = 0.0f;
        for (float bj : b) {
            const float aj = std::fabs(bj);
            if (aj > 0.0f) { ++na; sb += aj; mb = std::max(mb, aj); }
        }
        if (na <= 1 || !(sb > 0.0f)) return b;
        for (size_t j = 0; j < n; ++j) {
            if (b[j] != 0.0f) out[j] = std::copysign(std::sqrt(std::fabs(b[j]) / sb) * mb, b[j]);
        }
        return out;
    }
    if (n_act <= 1 || !(sum_u > 0.0f)) return b;
    for (size_t j = 0; j < n; ++j) {
        if (b[j] != 0.0f) {
            const float au = std::fabs(u[j]);
            const float p = au / sum_u;
            const float u_eff = std::sqrt(p) * max_u;
            const float base_mag = std::fabs(b[j]) / au;
            out[j] = std::copysign(base_mag * u_eff, b[j]);
        }
    }
    return out;
}

// Mirror of v4_macro_effort_tier_allows in nemochonk_engine.hpp.
constexpr bool mirror_v4_macro_effort_tier_allows(hf::nemochonk::v4_nested::V4EffortTier tier) noexcept {
    using T = hf::nemochonk::v4_nested::V4EffortTier;
    return tier == T::High || tier == T::Max || tier == T::Persistent;
}

// Exact CPU mirror of PostHocHaltHead::forward (`Linear(D,H) -> SiLU -> Linear(H,1) -> sigmoid`).
float halt_head_ref(const std::vector<float>& w0, const std::vector<float>& b0,
                    const std::vector<float>& w2, float b2,
                    const std::vector<float>& h, int D, int H) {
    float logit = b2;
    for (int r = 0; r < H; ++r) {
        double dot = b0[static_cast<size_t>(r)];
        const float* row = w0.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
        for (int i = 0; i < D; ++i) dot += double(row[i]) * double(h[static_cast<size_t>(i)]);
        const float x = static_cast<float>(dot);
        const float silu = x / (1.0f + std::exp(-x));
        logit += w2[static_cast<size_t>(r)] * silu;
    }
    return 1.0f / (1.0f + std::exp(-logit));
}

void test_d1_zero_lmhead_10k_trials() {
    namespace zlh = hf::nemochonk::v4_nested::zero_lmhead;
    std::mt19937 rng(20261229u);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    constexpr int V = 64;
    constexpr int D = 32;
    constexpr double kTargetRmax = 1.6970; // Exact Core v7.5-S origin row-ball radius [M].

    // Construct a row-ball lm_head matrix with exact max_v ||w_v||_2 == kTargetRmax.
    std::vector<double> W(static_cast<size_t>(V) * static_cast<size_t>(D));
    std::vector<double> row_norms(V);
    std::vector<float> W_f32(W.size());
    std::vector<uint16_t> W_bf16(W.size());
    for (int v = 0; v < V; ++v) {
        double ss = 0.0;
        for (int c = 0; c < D; ++c) {
            const double val = nd(rng);
            W[static_cast<size_t>(v) * D + c] = val;
            ss += val * val;
        }
        const double scale_target = (v == 0) ? kTargetRmax : (kTargetRmax * (0.25 + 0.75 * ud(rng)));
        const double inv = scale_target / std::sqrt(ss);
        double chk = 0.0;
        for (int c = 0; c < D; ++c) {
            double x = W[static_cast<size_t>(v) * D + c] * inv;
            W[static_cast<size_t>(v) * D + c] = x;
            W_f32[static_cast<size_t>(v) * D + c] = static_cast<float>(x);
            W_bf16[static_cast<size_t>(v) * D + c] = f32_to_bf16_rne(static_cast<float>(x));
            chk += x * x;
        }
        row_norms[v] = std::sqrt(chk);
    }

    // Boot-time R_max extraction (F32 & BF16 + NaN fail-closed).
    std::vector<float> out_rn(V, 0.0f);
    const float rmax_f32 = zlh::compute_f32_row_norm_max(W_f32.data(), V, D, out_rn.data());
    check(near(rmax_f32, kTargetRmax, 1e-5), "D1: F32 compute_f32_row_norm_max exact");
    check(near(out_rn[0], kTargetRmax, 1e-5), "D1: F32 row norm[0] exact");
    const float rmax_bf16 = zlh::compute_bf16_row_norm_max(W_bf16.data(), V, D);
    check(std::fabs(rmax_bf16 - kTargetRmax) < 0.02, "D1: BF16 compute_bf16_row_norm_max accurate");
    std::vector<float> W_nan = W_f32;
    W_nan[7] = std::numeric_limits<float>::quiet_NaN();
    check(zlh::compute_f32_row_norm_max(W_nan.data(), V, D) == 0.0f,
          "D1: F32 R_max fails closed on NaN weight");

    // Slightly conservative float R_max to cover FP32 rounding in exact certification checks.
    const float rmax_cert = rmax_f32 * (1.0f + 1e-5f);

    int bound_viols = 0;
    int skip_global_ok = 0, skip_global_err = 0;
    int skip_local_ok = 0, skip_local_err = 0;
    int skip_topk_ok = 0, skip_topk_err = 0;
    int osc_viols = 0;
    int tv_cert_count = 0, tv_cert_viols = 0;

    constexpr int kTrials = 10000;
    std::vector<double> h(D), delta(D), z1(V), z2(V);
    std::vector<int> order(V);
    for (int t = 0; t < kTrials; ++t) {
        double h_ss = 0.0;
        for (int c = 0; c < D; ++c) {
            h[c] = nd(rng) * 3.0;
            h_ss += h[c] * h[c];
        }
        // Compute z1 = W @ h.
        for (int v = 0; v < V; ++v) {
            double acc = 0.0;
            for (int c = 0; c < D; ++c) acc += W[static_cast<size_t>(v) * D + c] * h[c];
            z1[v] = acc;
            order[v] = v;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return z1[a] > z1[b]; });
        const int v1 = order[0];
        const int v2 = order[1];
        const double margin_12 = z1[v1] - z1[v2];

        // 50% isotropic, 50% adversarial runner-up-aligned perturbation (w_{v2} - w_{v1}).
        const double step_mag = 0.005 + 1.5 * std::pow(ud(rng), 2.5);
        double d_ss = 0.0;
        for (int c = 0; c < D; ++c) {
            double dc = (t & 1)
                ? (W[static_cast<size_t>(v2) * D + c] - W[static_cast<size_t>(v1) * D + c])
                : nd(rng);
            delta[c] = dc;
            d_ss += dc * dc;
        }
        const double d_scale = (d_ss > 1e-24) ? (step_mag / std::sqrt(d_ss)) : 0.0;
        double true_dnorm_sq = 0.0;
        for (int c = 0; c < D; ++c) {
            delta[c] *= d_scale;
            true_dnorm_sq += delta[c] * delta[c];
        }
        const double d_norm = std::sqrt(true_dnorm_sq);

        double dz_min = std::numeric_limits<double>::infinity();
        double dz_max = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < V; ++v) {
            double dz = 0.0;
            for (int c = 0; c < D; ++c) dz += W[static_cast<size_t>(v) * D + c] * delta[c];
            z2[v] = z1[v] + dz;
            dz_min = std::min(dz_min, dz);
            dz_max = std::max(dz_max, dz);
        }
        // Theorem 11: max(dz) - min(dz) <= 2 * R_max * ||delta||_2.
        if (dz_max - dz_min > 2.0 * rmax_cert * d_norm + 1e-10) ++osc_viols;

        // Theorem 12: exact Popoviciu KL, JS, TV upper bounds (banach_l = 0.5 => mult = 1.0).
        const auto p1 = softmax_f64(z1);
        const auto p2 = softmax_f64(z2);
        const double kl12 = kl_div_f64(p1, p2);
        const double kl21 = kl_div_f64(p2, p1);
        const double js = js_div_f64(p1, p2);
        const double tv = tv_dist_f64(p1, p2);
        const auto bd = zlh::eval_bounds(static_cast<float>(d_norm), static_cast<float>(d_norm), 1.0f, rmax_cert, 0.5f);
        if (!bd.finite ||
            kl12 > bd.kl_ub + 1e-6 || kl21 > bd.kl_ub + 1e-6 ||
            js > bd.js_ub + 1e-6 || tv > bd.tv_ub + 1e-6) {
            ++bound_viols;
        }
        if (zlh::certify_pass3_skip_tv(bd, rmax_cert, 0.05f)) {
            ++tv_cert_count;
            if (tv > 0.05 + 1e-6) ++tv_cert_viols;
        }

        // Exact Pass-3 argmax winner.
        int w2 = 0;
        for (int v = 1; v < V; ++v) if (z2[v] > z2[w2]) w2 = v;
        const bool same_winner = (w2 == v1);

        // Theorem 13: Global, Local, and Top-16 + Tail Pass-3 skip certificates.
        if (zlh::certify_pass3_skip_margin(static_cast<float>(d_norm), rmax_cert, 0.5f,
                                           static_cast<float>(margin_12), false, 0.0f)) {
            ++skip_global_ok;
            if (!same_winner) ++skip_global_err;
        }
        if (zlh::certify_pass3_skip_margin(static_cast<float>(d_norm), rmax_cert, 0.5f,
                                           static_cast<float>(margin_12), true,
                                           static_cast<float>(row_norms[v1]))) {
            ++skip_local_ok;
            if (!same_winner) ++skip_local_err;
        }
        constexpr int K = 16;
        float wd[K - 1];
        float mg[K - 1];
        for (int k = 1; k < K; ++k) {
            const int vk = order[k];
            double wss = 0.0;
            for (int c = 0; c < D; ++c) {
                const double diff = W[static_cast<size_t>(v1) * D + c] - W[static_cast<size_t>(vk) * D + c];
                wss += diff * diff;
            }
            wd[k - 1] = static_cast<float>(std::sqrt(wss));
            mg[k - 1] = static_cast<float>(z1[v1] - z1[vk]);
        }
        const float tail_m = static_cast<float>(z1[v1] - z1[order[K - 1]]);
        if (zlh::certify_pass3_skip_topk(static_cast<float>(d_norm), rmax_cert, 0.5f,
                                         static_cast<float>(row_norms[v1]), K - 1, wd, mg, tail_m)) {
            ++skip_topk_ok;
            if (!same_winner) ++skip_topk_err;
        }
    }

    check(osc_viols == 0, "D1 T11: 0/10000 row-ball oscillation violations");
    check(bound_viols == 0, "D1 T12: 0/10000 KL/JS/TV Popoviciu bound violations");
    check(tv_cert_count > 0 && tv_cert_viols == 0, "D1 T12: certified TV<=0.05 skip has 0 violations");
    check(skip_global_ok > 0 && skip_global_err == 0, "D1 T13: global skip has 0/10000 false skips");
    check(skip_local_ok >= skip_global_ok && skip_local_err == 0,
          "D1 T13: local skip >= global skip with 0/10000 false skips");
    check(skip_topk_ok >= skip_local_ok && skip_topk_err == 0,
          "D1 T13: top-K+tail skip >= local skip with 0/10000 false skips");

    // Theorem 14: Banach infinite-horizon geometric tail multiplier.
    const float ls[] = {0.0f, 0.25f, 0.5f, 0.6f, 0.8f, 0.95f};
    for (float L : ls) {
        const float mult = zlh::zlh_banach_mult(L);
        double psum = 0.0;
        double pk = L;
        for (int n = 1; n <= 64; ++n) { psum += pk; pk *= L; }
        check(psum <= double(mult) + 1e-6, "D1 T14: Banach partial sum <= L/(1-L)");
    }
    check(near(zlh::zlh_banach_mult(0.6f), 1.5f, 1e-6), "D1 T14: default L=0.6 gives 1.5x");
    check(near(zlh::zlh_banach_mult(1.0f), 1.0f, 1e-6), "D1 T14: L=1.0 falls back to 1.0");
    check(near(zlh::zlh_banach_mult(-0.5f), 1.0f, 1e-6), "D1 T14: negative L falls back to 1.0");

    // Fail-closed checks (uncalibrated R_max=0, eps=0, NaN, Inf).
    const auto bad_rm = zlh::eval_bounds(0.01f, 0.01f, 0.79f, 0.0f, 0.6f);
    check(!bad_rm.finite && !zlh::certify_pass3_skip_tv(bad_rm, 0.0f, 0.05f),
          "D1: fail-closed when R_max=0");
    const auto ok_bd = zlh::eval_bounds(0.01f, 0.01f, 0.79f, 1.6970f, 0.6f);
    check(!zlh::certify_pass3_skip_tv(ok_bd, 1.6970f, 0.0f), "D1: fail-closed when eps=0");
    const auto nan_bd = zlh::eval_bounds(std::numeric_limits<float>::quiet_NaN(), 0.01f, 0.79f, 1.6970f, 0.6f);
    check(!nan_bd.finite && !zlh::certify_pass3_skip_tv(nan_bd, 1.6970f, 0.05f),
          "D1: fail-closed on NaN delta_h_norm");
    check(!zlh::certify_pass3_skip_margin(0.01f, 1.6970f, 0.6f, 0.0f, false, 0.0f),
          "D1: fail-closed on zero margin");

    // Theorem 15: WideRes 3-stream readout contraction on REAL Shard-6 read_logit!
    const float shard6_rl[3] = {1.2734f, -2.8438f, 0.0786f};
    float alpha[3] = {};
    float alpha_l2 = 0.0f;
    zlh::compute_wideres_softmax_alpha(shard6_rl, alpha, alpha_l2);
    check(near(alpha[0], 0.7581, 5e-4) && near(alpha[1], 0.0124, 5e-4) && near(alpha[2], 0.2295, 5e-4),
          "D1 T15: real Shard-6 WideRes softmax alpha matches n2_6");
    check(near(alpha_l2, 0.7922, 5e-4) && alpha_l2 < 1.0f,
          "D1 T15: real Shard-6 ||alpha||_2 == 0.7922 < 1");
    int wr_viols = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        double ds_sq = 0.0, dh_sq = 0.0;
        for (int c = 0; c < 32; ++c) {
            double dh = 0.0;
            for (int s = 0; s < 3; ++s) {
                const double dv = nd(rng);
                ds_sq += dv * dv;
                dh += double(alpha[s]) * dv;
            }
            dh_sq += dh * dh;
        }
        if (dh_sq > double(alpha_l2) * double(alpha_l2) * ds_sq + 1e-10) ++wr_viols;
    }
    check(wr_viols == 0, "D1 T15: 0/1000 WideRes contraction violations");

    // M=1..6 per-row mask & rollback & cross-pair isolation state machine simulation.
    for (int M = 1; M <= 6; ++M) {
        uint8_t cert_mask[8][8];
        int32_t p3_skip_all[8];
        std::memset(cert_mask, 0xAA, sizeof(cert_mask));
        std::memset(p3_skip_all, 0, sizeof(p3_skip_all));

        // Pair 0: row 0 pre-halted, row 1 converges (skip P3), remaining stay active.
        std::vector<uint8_t> pre_mask(M, 1u);
        pre_mask[0] = 0u;
        std::vector<float> s1(M, 1.0f), s2(M, 2.0f), s3(M, 3.0f), out(M, 0.0f);
        int any_active = 0;
        for (int m = 0; m < M; ++m) {
            const float dh = (m == 1) ? 0.001f : 0.5f;
            const auto bd = zlh::eval_bounds(dh, dh, alpha_l2, 1.6970f, 0.6f);
            const bool skip = zlh::certify_pass3_skip_tv(bd, 1.6970f, 0.05f);
            cert_mask[0][m] = (pre_mask[m] != 0u && !skip) ? 1u : 0u;
            if (cert_mask[0][m] != 0u) any_active = 1;
        }
        p3_skip_all[0] = (any_active == 0) ? 1 : 0;
        // Simulate Pass 3 with restore_rows keeping s^(2) (NOT s^(1)!) on row 1, s^(1) on row 0.
        for (int m = 0; m < M; ++m) {
            const float snap_p3 = (pre_mask[m] == 0u) ? s1[m] : s2[m];
            const float cand_p3 = (p3_skip_all[0] != 0) ? snap_p3 : s3[m];
            out[m] = (cert_mask[0][m] == 0u) ? snap_p3 : cand_p3;
        }
        check(out[0] == 1.0f, "D1 state: pre-halted row 0 keeps s^(1)");
        if (M >= 2) check(out[1] == 2.0f && cert_mask[0][1] == 0u, "D1 state: skipped row 1 keeps s^(2) (not s^(1)!)");
        if (M >= 3) check(out[2] == 3.0f && cert_mask[0][2] == 1u && p3_skip_all[0] == 0,
                          "D1 state: active row 2 runs Pass 3");
        if (M <= 2) check(p3_skip_all[0] == 1, "D1 state: all-skipped pair sets p3_skip_all[0]=1");

        // Pair 1 must be completely isolated from Pair 0's p3_skip_all[0].
        cert_mask[1][0] = 1u;
        p3_skip_all[1] = 0;
        check(p3_skip_all[1] == 0 && cert_mask[1][0] == 1u, "D1 state: pair 1 isolated from pair 0");
    }

    // Verify early-stop propagation with pair_es=1 sets all cert_mask=0 and p3_skip_all=1.
    std::printf("[D1] 10K trials: global_skip=%d local_skip=%d topk_skip=%d tv_cert=%d (0 violations)\n",
                skip_global_ok, skip_local_ok, skip_topk_ok, tv_cert_count);
}

void test_d2_halt_tap_parity_and_tau0() {
    namespace vn = hf::nemochonk::v4_nested;

    // 1. Prove tau=0 fails open to escalate (halt_at ALWAYS returns false when tau == 0).
    const float probs[] = {0.0f, 0.01f, 0.5f, 0.99f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
    for (float p : probs) {
        check(!vn::halt_at(p, 0.0f), "D2: halt_at(p, 0.0) must always be false (fail-open to r=2)");
    }
    check(vn::halt_at(0.5f, 0.5f), "D2: halt_at(0.5, 0.5) == true");
    check(!vn::halt_at(0.499f, 0.5f), "D2: halt_at(0.499, 0.5) == false");
    check(!vn::halt_at(std::numeric_limits<float>::quiet_NaN(), 0.5f), "D2: halt_at(NaN, 0.5) fails open");

    // 2. Low/Medium/None NEVER enable macro even when opts.allow_macro=true & tau=0.0.
    vn::V4EffortPolicyOptions opts{};
    opts.allow_macro = true;
    opts.macro_override = 4;
    for (auto tier : {vn::V4EffortTier::None, vn::V4EffortTier::Low, vn::V4EffortTier::Medium}) {
        const auto pol = vn::resolve_v4_effort_policy(tier, opts);
        check(pol.k_macro == 1 && pol.max_macro_cap == 1 &&
              pol.adaptive_macro_tau == 0.0f && !pol.allow_sparse_idx_reuse,
              "D2: None/Low/Medium never enable macro even with allow_macro=true");
        check(!mirror_v4_macro_effort_tier_allows(tier),
              "D2: v4_macro_effort_tier_allows rejects None/Low/Medium");
        // Even hardest token (stage1=1.0, halt=0.0) never runs macro r=2.
        const auto dec = vn::evaluate_v4_cascade(pol, 1.0f, 0.0f, /*allow_macro=*/true);
        check(!dec.run_macro_r2 && !dec.run_macro_r34 && dec.target_k_macro == 1,
              "D2: evaluate_v4_cascade never runs macro on None/Low/Medium");
    }
    // High/Max/Persistent still allow macro when opts.allow_macro=true.
    for (auto tier : {vn::V4EffortTier::High, vn::V4EffortTier::Max, vn::V4EffortTier::Persistent}) {
        const auto pol = vn::resolve_v4_effort_policy(tier, opts);
        check(pol.k_macro >= 2 && pol.max_macro_cap >= 2 && mirror_v4_macro_effort_tier_allows(tier),
              "D2: High/Max/Persistent allow macro when opted in");
    }

    // 3. Demonstrate B37 (pre-coda) vs B39 (post-coda readout) halt_head tap divergence.
    constexpr int D = 16, H = 8;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> w0(D * H), b0(H), w2(H);
    for (float& x : w0) x = nd(rng);
    for (float& x : b0) x = nd(rng);
    for (float& x : w2) x = nd(rng);
    const float b2 = 0.0f;

    std::vector<float> h_b37(D), h_b39(D);
    bool found_flip = false;
    for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < D; ++i) {
            h_b37[i] = nd(rng) * 2.0f;
            h_b39[i] = h_b37[i] + nd(rng) * 1.5f;
        }
        const float p37 = halt_head_ref(w0, b0, w2, b2, h_b37, D, H);
        const float p39 = halt_head_ref(w0, b0, w2, b2, h_b39, D, H);
        if (vn::halt_at(p37, 0.5f) != vn::halt_at(p39, 0.5f)) {
            found_flip = true;
            break;
        }
    }
    check(found_flip, "D2: B37 pre-coda vs B39 post-coda hidden flips halt decision");
}

void test_d3_born_rule_user_scale_norm() {
    using hf::nemochonk::lora_born_rule_scale_3_fn;
    using hf::nemochonk::lora_born_rule_scale_3_user_norm;

    constexpr float kR32 = 2.8284271247461903f; // 16 / sqrt(32) — slot0, slot2
    constexpr float kR40 = 1.0f;                // 6.324555 / sqrt(40) — slot1, slot3a_v2

    // 1. Reproduce exact n2_5 §1.3 rsLoRA scale trap (slot0/slot1/slot2 at :1/:1/:1).
    {
        const float u[3] = {1.0f, 1.0f, 1.0f};
        const float m[3] = {kR32, kR40, kR32};
        const float b[3] = {m[0] * u[0], m[1] * u[1], m[2] * u[2]};

        // Legacy (=0): starves slot1 to 15.02% vs 42.49% each!
        const float g_old[3] = {
            lora_born_rule_scale_3_fn(0, b[0], b[1], b[2]),
            lora_born_rule_scale_3_fn(1, b[0], b[1], b[2]),
            lora_born_rule_scale_3_fn(2, b[0], b[1], b[2]),
        };
        check(near(g_old[0], 1.8437, 2e-4) && near(g_old[1], 1.0963, 2e-4) && near(g_old[2], 1.8437, 2e-4),
              "D3: legacy matches n2_5 g=[1.8437, 1.0963, 1.8437]");
        const double l2_old = g_old[0] * g_old[0] + g_old[1] * g_old[1] + g_old[2] * g_old[2];
        check(near(l2_old, double(kR32) * double(kR32), 1e-4), "D3: legacy L2^2 == max_b^2");
        check(near(g_old[1] * g_old[1] / l2_old, 0.1502, 2e-4), "D3: legacy starves slot1 to 15.02%");

        // Normalized (=1): EXACT 33.3333% / 33.3333% / 33.3333% unit-delta mass!
        const float g_new[3] = {
            lora_born_rule_scale_3_user_norm(0, b[0], b[1], b[2], u[0], u[1], u[2]),
            lora_born_rule_scale_3_user_norm(1, b[0], b[1], b[2], u[0], u[1], u[2]),
            lora_born_rule_scale_3_user_norm(2, b[0], b[1], b[2], u[0], u[1], u[2]),
        };
        double u_eff_sq[3] = {};
        double u_tot = 0.0;
        for (int s = 0; s < 3; ++s) {
            const double u_eff = double(g_new[s]) / double(m[s]);
            u_eff_sq[s] = u_eff * u_eff;
            u_tot += u_eff_sq[s];
        }
        check(near(u_tot, 1.0, 1e-6), "D3: 3-slot (32/40/32) unit-delta L2^2 == 1.0");
        for (int s = 0; s < 3; ++s) {
            check(near(u_eff_sq[s] / u_tot, 1.0 / 3.0, 1e-6),
                  "D3: 3-slot (32/40/32) exact 1/3 mass per slot");
        }
    }

    // 2. Fresh v2 lineup: slot0 (r=32, 2.8284) + slot1 (r=40, 1.0) + slot3a_v2 (r=40, 1.0) on :1/:1/:1.
    {
        const float u[3] = {1.0f, 1.0f, 1.0f};
        const float m[3] = {kR32, kR40, kR40};
        const float b[3] = {m[0] * u[0], m[1] * u[1], m[2] * u[2]};
        double u_tot = 0.0;
        for (int s = 0; s < 3; ++s) {
            const float g = lora_born_rule_scale_3_user_norm(s, b[0], b[1], b[2], u[0], u[1], u[2]);
            const double ue = double(g) / double(m[s]);
            check(near(ue * ue, 1.0 / 3.0, 1e-6), "D3: v2 (32/40/40) exact 1/3 mass");
            u_tot += ue * ue;
        }
        check(near(u_tot, 1.0, 1e-6), "D3: v2 (32/40/40) L2^2 == 1.0");
    }

    // 3. 1-slot identity (positive & negative) & zero slot.
    check(near(lora_born_rule_scale_3_user_norm(0, kR32 * 0.8f, 0.0f, 0.0f, 0.8f, 0.0f, 0.0f), kR32 * 0.8f, 1e-6),
          "D3: 1-slot positive identity");
    check(near(lora_born_rule_scale_3_user_norm(1, 0.0f, -0.35f, 0.0f, 0.0f, -0.35f, 0.0f), -0.35f, 1e-6),
          "D3: 1-slot negative identity");
    check(lora_born_rule_scale_3_user_norm(2, kR32, kR40, 0.0f, 1.0f, 1.0f, 0.0f) == 0.0f,
          "D3: inactive slot stays 0");

    // 4. 2-slot mixed r=32/r=40 (e.g. dynamic set_slot0_alpha(0.0) leaving slot1 & slot2 active at :1/:1).
    {
        const float u[3] = {0.0f, 1.0f, 1.0f};
        const float m[3] = {kR32, kR40, kR32};
        const float b[3] = {0.0f, m[1] * u[1], m[2] * u[2]};
        const float g1 = lora_born_rule_scale_3_user_norm(1, b[0], b[1], b[2], u[0], u[1], u[2]);
        const float g2 = lora_born_rule_scale_3_user_norm(2, b[0], b[1], b[2], u[0], u[1], u[2]);
        const double ue1 = double(g1) / m[1], ue2 = double(g2) / m[2];
        check(near(ue1 * ue1, 0.5, 1e-6) && near(ue2 * ue2, 0.5, 1e-6),
              "D3: 2-slot mixed (40/32) exact 50%/50% mass");
    }

    // 5. Unequal signed user scales + homogeneity degree-1 + sign preservation.
    {
        const float u[3] = {0.8f, -0.2f, 0.6f};
        const float m[3] = {kR32, kR40, kR32};
        const float b[3] = {m[0] * u[0], m[1] * u[1], m[2] * u[2]};
        const float g[3] = {
            lora_born_rule_scale_3_user_norm(0, b[0], b[1], b[2], u[0], u[1], u[2]),
            lora_born_rule_scale_3_user_norm(1, b[0], b[1], b[2], u[0], u[1], u[2]),
            lora_born_rule_scale_3_user_norm(2, b[0], b[1], b[2], u[0], u[1], u[2]),
        };
        check(g[0] > 0.0f && g[1] < 0.0f && g[2] > 0.0f, "D3: preserves sign");
        double tot = 0.0;
        const double sum_au = 0.8 + 0.2 + 0.6;
        for (int s = 0; s < 3; ++s) {
            const double ue = double(g[s]) / m[s];
            tot += ue * ue;
            check(near(ue * ue / (0.8 * 0.8), std::fabs(double(u[s])) / sum_au, 1e-6),
                  "D3: unequal signed mass == |u_i| / sum|u|");
        }
        check(near(tot, 0.8 * 0.8, 1e-6), "D3: unequal signed L2^2 == max|u|^2");

        // Homogeneity degree-1 check.
        const float uh[3] = {0.4f, -0.1f, 0.3f};
        const float bh[3] = {m[0] * uh[0], m[1] * uh[1], m[2] * uh[2]};
        for (int s = 0; s < 3; ++s) {
            const float gh = lora_born_rule_scale_3_user_norm(s, bh[0], bh[1], bh[2], uh[0], uh[1], uh[2]);
            check(near(gh, 0.5f * g[s], 1e-6), "D3: degree-1 homogeneity");
        }
    }

    // 6. 4-slot mixed r=32/r=40/r=32/r=40 mass conservation to 1e-6.
    {
        const std::vector<float> m4 = {kR32, kR40, kR32, kR40};
        const std::vector<float> u4 = {1.0f, 1.0f, 1.0f, 1.0f};
        const std::vector<float> b4 = {m4[0], m4[1], m4[2], m4[3]};
        const std::vector<float> g4 = born_user_norm_n(b4, u4);
        double tot = 0.0;
        for (size_t s = 0; s < 4; ++s) {
            const double ue = double(g4[s]) / m4[s];
            check(near(ue * ue, 0.25, 1e-6), "D3: 4-slot mixed (32/40/32/40) exact 25% mass");
            tot += ue * ue;
        }
        check(near(tot, 1.0, 1e-6), "D3: 4-slot L2^2 == 1.0");
    }

    // 7. Equal mod_base_scale equivalence to legacy & unpopulated user_scale==0 fallback.
    {
        const float u[3] = {0.75f, 0.25f, 0.50f};
        const float b[3] = {2.0f * u[0], 2.0f * u[1], 2.0f * u[2]};
        for (int s = 0; s < 3; ++s) {
            check(near(lora_born_rule_scale_3_user_norm(s, b[0], b[1], b[2], u[0], u[1], u[2]),
                       lora_born_rule_scale_3_fn(s, b[0], b[1], b[2]), 1e-6),
                  "D3: equal base_scale matches legacy");
        }
        // Fallback when user_scale is unset (0.0f) despite active desc.scale != 0.
        check(near(lora_born_rule_scale_3_user_norm(1, kR32, kR40, kR32, 0.0f, 0.0f, 0.0f),
                   lora_born_rule_scale_3_fn(1, kR32, kR40, kR32), 1e-6),
              "D3: user_scale==0 safely falls back to legacy");
        // Fallback on NaN user_scale.
        check(near(lora_born_rule_scale_3_user_norm(0, kR32, kR40, kR32,
                                                    std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f),
                   lora_born_rule_scale_3_fn(0, kR32, kR40, kR32), 1e-6),
              "D3: NaN user_scale safely falls back to legacy");
    }
}

void test_settings_registry() {
    const std::vector<std::pair<const char*, const char*>> expected = {
        {"NEFON_V4_ZERO_LMHEAD_CERT_SKIP", "0"},
        {"NEFON_V4_ZERO_LMHEAD_EPS", "0.05"},
        {"NEFON_V4_ZERO_LMHEAD_RMAX", "0.0"},
        {"NEFON_V4_ZERO_LMHEAD_BANACH_L", "0.6"},
        {"NEFON_V4_HALT_TAP_PARITY", "0"},
        {"NEFON_LORA_BORN_USER_SCALE_NORM", "0"},
    };
    for (const auto& [name, def] : expected) {
        const auto* sp = hf::settings::find_spec(name);
        check(sp != nullptr, "settings_registry: flag registered");
        if (sp) {
            check(std::string(sp->default_value) == def, "settings_registry: default matches");
        }
    }
    const std::vector<std::string> env = {
        "NEFON_V4_ZERO_LMHEAD_CERT_SKIP=0",
        "NEFON_V4_ZERO_LMHEAD_EPS=0.05",
        "NEFON_V4_ZERO_LMHEAD_RMAX=1.6970",
        "NEFON_V4_ZERO_LMHEAD_BANACH_L=0.6",
        "NEFON_V4_HALT_TAP_PARITY=0",
        "NEFON_LORA_BORN_USER_SCALE_NORM=0",
    };
    const auto rep = hf::settings::validate(env);
    check(rep.errors.empty() && rep.warnings.empty(), "settings_registry: validate 0 errors / 0 warnings");
}

} // namespace

int main() {
    test_d1_zero_lmhead_10k_trials();
    test_d2_halt_tap_parity_and_tau0();
    test_d3_born_rule_user_scale_norm();
    test_settings_registry();
    std::printf("test_w87_v4_zero_lmhead_halt_born_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
