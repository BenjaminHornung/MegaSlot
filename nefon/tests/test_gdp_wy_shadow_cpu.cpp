#include "nemochonk_gdp_wy_shadow.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_checks_passed = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_checks_passed;
}

double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
    assert(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

double rel_err_f64_vs_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    assert(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// Exact FP64 oracle for Core v6 sequential GDP-H3 (takes identical FP32 inputs,
// performs L2-norm/conv/recurrence in FP64 to isolate WY rounding vs SeqFP32 rounding).
void run_seq_oracle(
    const float* qkv_in,
    const float* conv_w,
    const float* conv_init,
    const float* g_or_decay_raw,
    const float* beta_or_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    const float* S0_init,
    int M, int H_QK, int H_V, int DK, int DV, int R, int conv_k,
    bool fp64_mode,
    std::vector<std::vector<double>>& S_hist,   // size M+1, each [H_V*DV*DK]
    std::vector<std::vector<double>>& O_hist,   // size M,   each [H_V*DV]
    std::vector<std::vector<float>>& conv_hist) // size M+1, each [C*(conv_k-1)]
{
    const size_t q_dim = size_t(H_QK) * size_t(DK);
    const size_t k_dim = size_t(H_QK) * size_t(R) * size_t(DK);
    const size_t v_dim = size_t(H_V) * size_t(R) * size_t(DV);
    const size_t C = q_dim + k_dim + v_dim;
    const int st_len = (conv_k > 1) ? (conv_k - 1) : 0;
    const float inv_sqrt_dk_f = 1.0f / std::sqrt(float(DK));
    const double inv_sqrt_dk_d = double(inv_sqrt_dk_f);

    std::vector<float> qkv_conv(size_t(M) * C);
    conv_hist.resize(size_t(M + 1));
    if (conv_w != nullptr && conv_init != nullptr && st_len > 0) {
        conv_hist[0].assign(conv_init, conv_init + C * size_t(st_len));
        for (int m = 1; m <= M; ++m) conv_hist[size_t(m)].assign(C * size_t(st_len), 0.0f);
        std::vector<float> hbuf(static_cast<size_t>(st_len), 0.0f);
        for (size_t c = 0; c < C; ++c) {
            const float* wc = conv_w + c * size_t(conv_k);
            for (int k = 0; k < st_len; ++k) hbuf[size_t(k)] = conv_init[c * size_t(st_len) + size_t(k)];
            for (int m = 0; m < M; ++m) {
                const float x = qkv_in[size_t(m) * C + c];
                float dot = wc[conv_k - 1] * x;
                for (int k = 0; k < st_len; ++k) dot = std::fma(wc[k], hbuf[size_t(k)], dot);
                qkv_conv[size_t(m) * C + c] = gdp_wy_shadow_silu_safe(dot);
                for (int k = 0; k + 1 < st_len; ++k) hbuf[size_t(k)] = hbuf[size_t(k + 1)];
                hbuf[size_t(st_len - 1)] = x;
                for (int k = 0; k < st_len; ++k) conv_hist[size_t(m + 1)][c * size_t(st_len) + size_t(k)] = hbuf[size_t(k)];
            }
        }
    } else {
        qkv_conv.assign(qkv_in, qkv_in + size_t(M) * C);
        for (int m = 0; m <= M; ++m) conv_hist[size_t(m)].clear();
    }

    const size_t s_elems = size_t(H_V) * size_t(DV) * size_t(DK);
    S_hist.assign(size_t(M + 1), std::vector<double>(s_elems, 0.0));
    O_hist.assign(size_t(M), std::vector<double>(size_t(H_V) * size_t(DV), 0.0));
    for (size_t i = 0; i < s_elems; ++i) S_hist[0][i] = double(S0_init[i]);

    std::vector<float> qn_f(static_cast<size_t>(DK), 0.0f), kn_f(static_cast<size_t>(DK), 0.0f);
    std::vector<double> qn_d(static_cast<size_t>(DK), 0.0), kn_d(static_cast<size_t>(DK), 0.0);
    std::vector<float> S_f(size_t(DV) * size_t(DK));
    std::vector<double> S_d(size_t(DV) * size_t(DK));

    for (int h = 0; h < H_V; ++h) {
        const int h_qk = (h * H_QK) / H_V;
        const size_t h_off = size_t(h) * size_t(DV) * size_t(DK);
        for (size_t i = 0; i < size_t(DV) * size_t(DK); ++i) {
            S_f[i] = S0_init[h_off + i];
            S_d[i] = double(S0_init[h_off + i]);
        }
        for (int m = 0; m < M; ++m) {
            float g_m = g_or_decay_raw[size_t(m) * size_t(H_V) + size_t(h)];
            if (a_log != nullptr) {
                const float raw = g_m + (dt_bias ? dt_bias[h] : 0.0f);
                g_m = -std::exp(a_log[h]) * gdp_wy_shadow_softplus_safe(raw);
                if (has_lower_bound) g_m = std::max(g_m, lower_bound);
                if (decay_shift != 0.0f) g_m = std::min(g_m + decay_shift, 0.0f);
            }
            const float* row = qkv_conv.data() + size_t(m) * C;

            // Normalize Q_m (match Core v6 FP32 L2-norm inputs for apples-to-apples recurrence error).
            const float* q_src = row + size_t(h_qk) * size_t(DK);
            float q_sq = 0.0f;
            for (int d = 0; d < DK; ++d) q_sq = std::fma(q_src[d], q_src[d], q_sq);
            const float q_inv = (1.0f / std::sqrt(q_sq + kGdpWyShadowNormEps)) * inv_sqrt_dk_f;
            for (int d = 0; d < DK; ++d) {
                qn_f[size_t(d)] = q_src[d] * q_inv;
                qn_d[size_t(d)] = double(qn_f[size_t(d)]);
            }
            (void)inv_sqrt_dk_d;

            if (fp64_mode) {
                const double ge = std::exp(double(g_m));
                for (double& sv : S_d) sv *= ge;
                for (int u = 0; u < R; ++u) {
                    const float* k_src = row + q_dim + (size_t(h_qk) * size_t(R) + size_t(u)) * size_t(DK);
                    float k_sq = 0.0f;
                    for (int d = 0; d < DK; ++d) k_sq = std::fma(k_src[d], k_src[d], k_sq);
                    const float k_inv = 1.0f / std::sqrt(k_sq + kGdpWyShadowNormEps);
                    for (int d = 0; d < DK; ++d) kn_d[size_t(d)] = double(k_src[d] * k_inv);

                    float b_val = beta_or_raw[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)];
                    if (a_log != nullptr) b_val = gdp_wy_shadow_sigmoid_safe(b_val);
                    const double bu = double(b_val);
                    const float* v_src = row + q_dim + k_dim + (size_t(h) * size_t(R) + size_t(u)) * size_t(DV);
                    for (int r = 0; r < DV; ++r) {
                        double* sr = S_d.data() + size_t(r) * size_t(DK);
                        double pred = 0.0;
                        for (int d = 0; d < DK; ++d) pred += sr[d] * kn_d[size_t(d)];
                        const double dv = bu * (double(v_src[r]) - pred);
                        for (int d = 0; d < DK; ++d) sr[d] += dv * kn_d[size_t(d)];
                    }
                }
                for (int r = 0; r < DV; ++r) {
                    const double* sr = S_d.data() + size_t(r) * size_t(DK);
                    double op = 0.0;
                    for (int d = 0; d < DK; ++d) op += sr[d] * qn_d[size_t(d)];
                    O_hist[size_t(m)][size_t(h) * size_t(DV) + size_t(r)] = op;
                }
                std::copy(S_d.begin(), S_d.end(), S_hist[size_t(m + 1)].begin() + std::ptrdiff_t(h_off));
            } else {
                const float ge = std::exp(g_m);
                for (float& sv : S_f) sv *= ge;
                for (int u = 0; u < R; ++u) {
                    const float* k_src = row + q_dim + (size_t(h_qk) * size_t(R) + size_t(u)) * size_t(DK);
                    float k_sq = 0.0f;
                    for (int d = 0; d < DK; ++d) k_sq = std::fma(k_src[d], k_src[d], k_sq);
                    const float k_inv = 1.0f / std::sqrt(k_sq + kGdpWyShadowNormEps);
                    for (int d = 0; d < DK; ++d) kn_f[size_t(d)] = k_src[d] * k_inv;

                    float b_val = beta_or_raw[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)];
                    if (a_log != nullptr) b_val = gdp_wy_shadow_sigmoid_safe(b_val);
                    const float* v_src = row + q_dim + k_dim + (size_t(h) * size_t(R) + size_t(u)) * size_t(DV);
                    for (int r = 0; r < DV; ++r) {
                        float* sr = S_f.data() + size_t(r) * size_t(DK);
                        float pred = 0.0f;
                        for (int d = 0; d < DK; ++d) pred = std::fma(sr[d], kn_f[size_t(d)], pred);
                        const float dv = b_val * (v_src[r] - pred);
                        for (int d = 0; d < DK; ++d) sr[d] = std::fma(dv, kn_f[size_t(d)], sr[d]);
                    }
                }
                for (int r = 0; r < DV; ++r) {
                    const float* sr = S_f.data() + size_t(r) * size_t(DK);
                    float op = 0.0f;
                    for (int d = 0; d < DK; ++d) op = std::fma(sr[d], qn_f[size_t(d)], op);
                    O_hist[size_t(m)][size_t(h) * size_t(DV) + size_t(r)] = double(op);
                }
                for (size_t i = 0; i < size_t(DV) * size_t(DK); ++i) S_hist[size_t(m + 1)][h_off + i] = double(S_f[i]);
            }
        }
    }
}

void test_env_gate_and_vram_budget() {
    hf::env::unset("NEFON_GDP_WY_SHADOW");
    check_true(!gdp_wy_shadow_enabled(), "default env gate must be false (opt-in)");
    check_true(!parse_gdp_wy_shadow_env(nullptr), "null env -> false");
    check_true(!parse_gdp_wy_shadow_env(""), "empty env -> false");
    check_true(!parse_gdp_wy_shadow_env("0"), "0 -> false");
    check_true(parse_gdp_wy_shadow_env("1"), "1 -> true");
    check_true(parse_gdp_wy_shadow_env("true"), "true -> true");
    check_true(parse_gdp_wy_shadow_env("Y"), "Y -> true");

#if defined(_WIN32)
    _putenv_s("NEFON_GDP_WY_SHADOW", "1");
    _putenv_s("MEGASLOT_GDP_WY_SHADOW", "0");
#else
    setenv("NEFON_GDP_WY_SHADOW", "1", 1);
    setenv("MEGASLOT_GDP_WY_SHADOW", "0", 1);
#endif
    check_true(!gdp_wy_shadow_enabled(), "MEGASLOT_GDP_WY_SHADOW must override NEFON_GDP_WY_SHADOW");
    hf::env::unset("NEFON_GDP_WY_SHADOW");

    const auto b6 = compute_gdp_wy_shadow_vram_savings(6);
    const auto b10 = compute_gdp_wy_shadow_vram_savings(10);
    std::printf("[VRAM] K=6 : ring=%.2f MiB, 2-slot=%.2f MiB, state_delta=%.2f MiB, wy1L=%.3f MiB, full_delta=%.2f MiB\n",
                b6.ring_mib, b6.shadow_2slot_mib, b6.state_only_delta_mib, b6.wy_per_layer_scratch_mib, b6.net_full_cached_delta_mib);
    std::printf("[VRAM] K=10: ring=%.2f MiB, 2-slot=%.2f MiB, state_delta=%.2f MiB, wy1L=%.3f MiB, full_delta=%.2f MiB\n",
                b10.ring_mib, b10.shadow_2slot_mib, b10.state_only_delta_mib, b10.wy_per_layer_scratch_mib, b10.net_full_cached_delta_mib);
    check_true(std::fabs(b6.shadow_2slot_mib - 60.375) < 1e-9, "2-slot shadow must be 60.375 MiB");
    check_true(std::fabs(b6.state_only_delta_mib - (-150.9375)) < 1e-9, "K=6 delta must be -150.9375 MiB");
    check_true(std::fabs(b10.state_only_delta_mib - (-271.6875)) < 1e-9, "K=10 delta must be -271.6875 MiB");
    check_true(b6.scratch_within_cap && b10.scratch_within_cap, "WY per-layer scratch must be <= 1.5 MiB");
    check_true(b6.net_full_cached_delta_mib < -123.0, "K=6 full cached delta < -123 MiB");
    check_true(b10.net_full_cached_delta_mib < -228.0, "K=10 full cached delta < -228 MiB");
}

void run_chain_suite(
    const char* name,
    int num_chains,
    int turns_per_chain,
    const std::vector<int>& m_values,
    int H_QK, int H_V, int DK, int DV, int R,
    bool use_conv_and_gates,
    int regime,
    uint64_t seed,
    double& out_max_wy_s_err,
    double& out_max_wy_o_err,
    double& out_max_seq32_s_err,
    double& out_max_seq32_o_err,
    int& out_waves)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u_log_a(std::log(0.01f), std::log(0.9999f));
    std::uniform_real_distribution<float> u_beta(0.01f, 0.99f);
    std::uniform_real_distribution<float> u_beta_logit(-4.5f, 4.5f);

    const size_t q_dim = size_t(H_QK) * size_t(DK);
    const size_t k_dim = size_t(H_QK) * size_t(R) * size_t(DK);
    const size_t v_dim = size_t(H_V) * size_t(R) * size_t(DV);
    const size_t C = q_dim + k_dim + v_dim;
    const int conv_k = 4;
    const int st_len = conv_k - 1;
    const size_t s_elems = size_t(H_V) * size_t(DV) * size_t(DK);
    const size_t c_elems = C * size_t(st_len);

    double max_wy_s = 0.0, max_wy_o = 0.0;
    double max_sq_s = 0.0, max_sq_o = 0.0;
    double sum_wy_s = 0.0, sum_sq_s = 0.0;
    int waves = 0;

    for (int ci = 0; ci < num_chains; ++ci) {
        const int M = m_values[size_t(ci) % m_values.size()];
        std::vector<float> ssm_buf0(s_elems), ssm_buf1(s_elems, -777.0f);
        std::vector<float> conv_buf0(c_elems, 0.0f), conv_buf1(c_elems, -777.0f);
        float* ssm_slots[2] = {ssm_buf0.data(), ssm_buf1.data()};
        float* conv_slots[2] = {conv_buf0.data(), conv_buf1.data()};
        int committed_idx = 0;

        const float s0_scale = (regime == 3) ? 50.0f : ((regime == 2) ? 10.0f : 1.0f);
        for (size_t i = 0; i < s_elems; ++i) ssm_buf0[i] = nd(rng) * (s0_scale / std::sqrt(float(DK)));
        for (size_t i = 0; i < c_elems; ++i) conv_buf0[i] = nd(rng) * 0.25f;

        std::vector<float> conv_w(C * size_t(conv_k));
        std::vector<float> a_log(static_cast<size_t>(H_V), 0.0f);
        std::vector<float> dt_bias(static_cast<size_t>(H_V), 0.0f);
        for (float& x : conv_w) x = nd(rng) * 0.3f;
        for (int h = 0; h < H_V; ++h) {
            a_log[size_t(h)] = (regime == 2) ? std::log(4.0f) : std::uniform_real_distribution<float>(-4.0f, 0.5f)(rng);
            dt_bias[size_t(h)] = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        }

        std::uniform_int_distribution<int> u_acc(0, M);
        for (int turn = 0; turn < turns_per_chain; ++turn) {
            // Deterministic edge-case coverage across turns, random in the middle.
            int a = u_acc(rng);
            if (turn == 0 && (ci % 4 == 0)) a = 0;
            else if (turn == 0 && (ci % 4 == 1)) a = M;
            else if (turn == 0 && (ci % 4 == 2) && M > 1) a = 1;
            else if (turn == 0 && (ci % 4 == 3) && M > 1) a = M - 1;

            std::vector<float> qkv(size_t(M) * C);
            std::vector<float> g_or_decay(size_t(M) * size_t(H_V));
            std::vector<float> beta_or_raw(size_t(M) * size_t(H_V) * size_t(R));
            std::vector<float> base_dir(static_cast<size_t>(DK), 0.0f);
            for (float& x : base_dir) x = nd(rng);
            for (int m = 0; m < M; ++m) {
                float* row = qkv.data() + size_t(m) * C;
                for (size_t i = 0; i < C; ++i) row[i] = nd(rng);
                if (regime == 3 && !use_conv_and_gates) {
                    // Adversarial nearly collinear keys (cos ~ 0.999)
                    for (int hq = 0; hq < H_QK; ++hq) {
                        for (int u = 0; u < R; ++u) {
                            float* k = row + q_dim + (size_t(hq) * size_t(R) + size_t(u)) * size_t(DK);
                            for (int d = 0; d < DK; ++d) k[d] = base_dir[size_t(d)] + 0.044f * nd(rng);
                        }
                    }
                }
                for (int h = 0; h < H_V; ++h) {
                    if (use_conv_and_gates) {
                        g_or_decay[size_t(m) * size_t(H_V) + size_t(h)] =
                            (regime == 1) ? (((m + h) % 2 == 0) ? 10.0f : -8.0f)
                                          : std::uniform_real_distribution<float>(-4.0f, 2.0f)(rng);
                        for (int u = 0; u < R; ++u) {
                            beta_or_raw[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)] =
                                (regime == 3) ? 4.6f : u_beta_logit(rng);
                        }
                    } else {
                        float alpha = 0.5f;
                        if (regime == 0) alpha = std::exp(u_log_a(rng));
                        else if (regime == 1) alpha = ((m & 1) == 0) ? 0.01f : 0.9999f;
                        else if (regime == 2) alpha = 0.01f;
                        else alpha = 0.9999f;
                        g_or_decay[size_t(m) * size_t(H_V) + size_t(h)] = std::log(alpha);
                        for (int u = 0; u < R; ++u) {
                            beta_or_raw[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)] =
                                (regime == 3) ? 0.99f : u_beta(rng);
                        }
                    }
                }
            }

            // Snapshot committed state BEFORE verify to prove 100% read-only non-mutation.
            const std::vector<float> ssm_before(ssm_slots[committed_idx], ssm_slots[committed_idx] + s_elems);
            const std::vector<float> conv_before(conv_slots[committed_idx], conv_slots[committed_idx] + c_elems);

            // Oracles (FP64 truth + FP32 sequential baseline).
            std::vector<std::vector<double>> S_oracle, O_oracle, S_seq32, O_seq32;
            std::vector<std::vector<float>> conv_oracle, conv_seq32;
            run_seq_oracle(
                qkv.data(),
                use_conv_and_gates ? conv_w.data() : nullptr,
                use_conv_and_gates ? conv_before.data() : nullptr,
                g_or_decay.data(), beta_or_raw.data(),
                use_conv_and_gates ? a_log.data() : nullptr,
                use_conv_and_gates ? dt_bias.data() : nullptr,
                /*has_lower_bound=*/use_conv_and_gates, -4.60517f, 0.0f,
                ssm_before.data(), M, H_QK, H_V, DK, DV, R, conv_k,
                /*fp64_mode=*/true, S_oracle, O_oracle, conv_oracle);
            run_seq_oracle(
                qkv.data(),
                use_conv_and_gates ? conv_w.data() : nullptr,
                use_conv_and_gates ? conv_before.data() : nullptr,
                g_or_decay.data(), beta_or_raw.data(),
                use_conv_and_gates ? a_log.data() : nullptr,
                use_conv_and_gates ? dt_bias.data() : nullptr,
                /*has_lower_bound=*/use_conv_and_gates, -4.60517f, 0.0f,
                ssm_before.data(), M, H_QK, H_V, DK, DV, R, conv_k,
                /*fp64_mode=*/false, S_seq32, O_seq32, conv_seq32);

            // Execute Block-WY 2-slot shadow Verify (MUST NOT mutate committed slot!).
            GdpWyShadowHostLayerCache cache;
            std::vector<float> out_wy(size_t(M) * size_t(H_V) * size_t(DV), 0.0f);
            gdp_wy_shadow_host_verify_layer(
                qkv.data(),
                use_conv_and_gates ? conv_w.data() : nullptr,
                use_conv_and_gates ? conv_slots : nullptr,
                g_or_decay.data(), beta_or_raw.data(),
                use_conv_and_gates ? a_log.data() : nullptr,
                use_conv_and_gates ? dt_bias.data() : nullptr,
                /*has_lower_bound=*/use_conv_and_gates, -4.60517f, 0.0f,
                ssm_slots, committed_idx, out_wy.data(),
                M, H_QK, H_V, DK, DV, R, conv_k, cache);

            // Invariant 1: Verify never mutates committed slot (SSM or conv)!
            check_true(std::memcmp(ssm_slots[committed_idx], ssm_before.data(), s_elems * sizeof(float)) == 0,
                       "verify must not mutate S_committed");
            if (use_conv_and_gates) {
                check_true(std::memcmp(conv_slots[committed_idx], conv_before.data(), c_elems * sizeof(float)) == 0,
                           "verify must not mutate conv_committed");
            }

            // Invariant 2: All per-token outputs O_0..O_{M-1} match FP64 oracle < 1e-6!
            for (int m = 0; m < M; ++m) {
                const std::vector<float> om(
                    out_wy.begin() + std::ptrdiff_t(size_t(m) * size_t(H_V) * size_t(DV)),
                    out_wy.begin() + std::ptrdiff_t(size_t(m + 1) * size_t(H_V) * size_t(DV)));
                const double eo = rel_err(om, O_oracle[size_t(m)]);
                std::vector<float> om_sq(om.size());
                for (size_t i = 0; i < om.size(); ++i) om_sq[i] = float(O_seq32[size_t(m)][i]);
                const double esq = rel_err(om_sq, O_oracle[size_t(m)]);
                max_wy_o = std::max(max_wy_o, eo);
                max_sq_o = std::max(max_sq_o, esq);
                check_true(eo < 1e-6, "output O_m relative error vs FP64 oracle must be < 1e-6");
            }

            // Invariant 3: Commit(a) for a in {0..M}, including rollback-recommit check!
            const int old_idx = committed_idx;
            const size_t written = gdp_wy_shadow_host_commit_layer(
                ssm_slots, use_conv_and_gates ? conv_slots : nullptr,
                committed_idx, a, cache);

            if (a == 0) {
                check_true(written == 0, "a==0 must perform 0 writes");
                check_true(committed_idx == old_idx, "a==0 must keep committed_idx unchanged");
                check_true(std::memcmp(ssm_slots[committed_idx], ssm_before.data(), s_elems * sizeof(float)) == 0,
                           "a==0 must leave S_committed bit-identical");
                if (use_conv_and_gates) {
                    check_true(std::memcmp(conv_slots[committed_idx], conv_before.data(), c_elems * sizeof(float)) == 0,
                               "a==0 must leave conv_committed bit-identical");
                }
            } else if (a == M) {
                check_true(written == 0, "a==M must be O(1) zero-copy pointer swap (0 writes)");
                check_true(committed_idx == (old_idx ^ 1), "a==M must flip committed_idx");
            } else {
                check_true(written == s_elems, "1<=a<M must write exactly 1 slot via prefix-3a");
                check_true(committed_idx == (old_idx ^ 1), "1<=a<M must flip committed_idx");
            }

            const std::vector<float> s_got(ssm_slots[committed_idx], ssm_slots[committed_idx] + s_elems);
            const double es_wy = rel_err(s_got, S_oracle[size_t(a)]);
            std::vector<float> s_sq(s_elems);
            for (size_t i = 0; i < s_elems; ++i) s_sq[i] = float(S_seq32[size_t(a)][i]);
            const double es_sq = rel_err(s_sq, S_oracle[size_t(a)]);
            max_wy_s = std::max(max_wy_s, es_wy);
            max_sq_s = std::max(max_sq_s, es_sq);
            sum_wy_s += es_wy;
            sum_sq_s += es_sq;
            check_true(es_wy < 1e-6, "committed state S_a relative error vs FP64 oracle must be < 1e-6");

            if (use_conv_and_gates) {
                const std::vector<float> c_got(conv_slots[committed_idx], conv_slots[committed_idx] + c_elems);
                const double ec = rel_err_f64_vs_f32(c_got, conv_oracle[size_t(a)]);
                check_true(ec == 0.0, "conv_committed must match sequential oracle bit-exactly");
            }

            // Extra check on rollback_last_verify: if a >= 2, recommit to a2 = a/2 from saved cache.base_slot
            // without re-running verify! (Then restore committed state for next turn.)
            if (turn == 1 && a >= 2) {
                const int a2 = a / 2;
                int rb_idx = committed_idx;
                gdp_wy_shadow_host_commit_layer(
                    ssm_slots, use_conv_and_gates ? conv_slots : nullptr,
                    rb_idx, a2, cache);
                const std::vector<float> s_rb(ssm_slots[rb_idx], ssm_slots[rb_idx] + s_elems);
                const double e_rb = rel_err(s_rb, S_oracle[size_t(a2)]);
                check_true(e_rb < 1e-6, "rollback recommit to a2 < a must match S_{a2} < 1e-6");
                if (use_conv_and_gates) {
                    const std::vector<float> c_rb(conv_slots[rb_idx], conv_slots[rb_idx] + c_elems);
                    check_true(rel_err_f64_vs_f32(c_rb, conv_oracle[size_t(a2)]) == 0.0,
                               "rollback recommit conv must be bit-exact");
                }
                committed_idx = rb_idx;
            }
            ++waves;
        }
    }

    const double mean_wy_s = sum_wy_s / double(std::max(1, waves));
    const double mean_sq_s = sum_sq_s / double(std::max(1, waves));
    std::printf("[%s] waves=%d | S_rel max: WY=%.3e vs SeqFP32=%.3e (mean: %.3e vs %.3e) | O_rel max: WY=%.3e vs SeqFP32=%.3e\n",
                name, waves, max_wy_s, max_sq_s, mean_wy_s, mean_sq_s, max_wy_o, max_sq_o);
    out_max_wy_s_err = std::max(out_max_wy_s_err, max_wy_s);
    out_max_wy_o_err = std::max(out_max_wy_o_err, max_wy_o);
    out_max_seq32_s_err = std::max(out_max_seq32_s_err, max_sq_s);
    out_max_seq32_o_err = std::max(out_max_seq32_o_err, max_sq_o);
    out_waves += waves;
}

} // namespace

int main() {
    test_env_gate_and_vram_budget();

    const std::vector<int> m_vals = {1, 4, 7, 8, 11};
    double max_wy_s = 0.0, max_wy_o = 0.0, max_sq_s = 0.0, max_sq_o = 0.0;
    int total_waves = 0;

    // 4 regimes x 15 chains x 4 turns = 240 waves (pre-convolved/pre-gated)
    run_chain_suite("Reg0_logU_alpha", 15, 4, m_vals, 2, 2, 128, 64, 3, false, 0, 1001, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);
    run_chain_suite("Reg1_alt_alpha ", 15, 4, m_vals, 2, 2, 128, 64, 3, false, 1, 2002, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);
    run_chain_suite("Reg2_tiny_a_10x", 15, 4, m_vals, 2, 2, 128, 64, 3, false, 2, 3003, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);
    run_chain_suite("Reg3_collin_50x", 15, 4, m_vals, 2, 2, 128, 64, 3, false, 3, 4004, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);

    // 40 waves with fused conv1d+SiLU+gates + bit-exact conv shift & rollback
    run_chain_suite("FusedConvGates ", 10, 4, m_vals, 2, 2, 128, 64, 3, true,  0, 5005, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);

    // Full Core v6 head count H_QK=H_V=24 smoke check (M=11, 2 waves)
    run_chain_suite("Full24H_M11    ",  1, 2, {11},    24, 24, 128, 64, 3, true, 0, 6006, max_wy_s, max_wy_o, max_sq_s, max_sq_o, total_waves);

    check_true(total_waves >= 200, "must run >= 200 multi-turn waves");
    check_true(max_wy_s < max_sq_s, "WY-FP64 max S_rel must be strictly tighter than SeqFP32");
    check_true(max_wy_o < max_sq_o, "WY-FP64 max O_rel must be strictly tighter than SeqFP32");

    std::printf("[PASS] W3B-BlockWY-GDP CPU/ASan suite: %d waves, %d assertions passed | "
                "WY-FP64 max S_rel=%.3e (SeqFP32=%.3e, %.2fx tighter), max O_rel=%.3e (SeqFP32=%.3e, %.2fx tighter)\n",
                total_waves, g_checks_passed,
                max_wy_s, max_sq_s, max_sq_s / std::max(max_wy_s, 1e-30),
                max_wy_o, max_sq_o, max_sq_o / std::max(max_wy_o, 1e-30));
    return 0;
}
