// ============================================================================
// CPU-only forensic regression & parity suite for WAVE-150-A:
//   1. F2 (`batch_delta_active`): 64-step B=4 M=12 & M=16 (accept_len in {0,1,2,3})
//      speculative delta-log emit + commit-row-only state flush + exact rollback
//      replay parity vs legacy FP64 recurrence (0/256 greedy token error!).
//   2. F3 (`wide_res_fp24`): exact Core v7.5-S H=3072, num_res=3, B=4 M=12
//      WideRes-FP24 write + dual-read + sum_sq + inv_rms parity (<= 1e-5, OOB guards).
//   3. Live H177B HMM decode-step observer: default-OFF gate, 4-thread stress,
//      simplex invariance, live mode/m/k/r/alpha_wsp evolution.
//   4. graph_any_order.hpp classification for all 3 new W150-A kernels
//      (Main, non-opaque, uses_globals=false, 0 unknown buffers).
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_w145_c_wy_gdp_lds_and_f3.hpp"
#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "nemochonk_w148_b_hmm_controller.hpp"
#include "nemochonk_w150_a_f2_delta_f3_wideres_and_hmm_live.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace hf::nemochonk::w150a;
namespace w145c = hf::nemochonk::w145c;
namespace w146a = hf::nemochonk::w146a;
namespace w148b = hf::nemochonk::w148b;
namespace ao    = hf::any_order;

void fill_rand(std::mt19937& rng, std::vector<float>& v, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

float softplus_safe_ref(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void compute_gates_ref(
    const float* decay_raw, const float* beta_raw,
    const float* a_log, const float* dt_bias,
    float* g_out, float* beta_out,
    int M, int n_heads, int R)
{
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t gi = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
            const float raw = decay_raw[gi] + (dt_bias ? dt_bias[h] : 0.0f);
            const float g = -std::exp(a_log[h]) * softplus_safe_ref(raw);
            g_out[gi] = std::min(g, 0.0f);
            for (int u = 0; u < R; ++u) {
                const size_t bi = gi * static_cast<size_t>(R) + static_cast<size_t>(u);
                beta_out[bi] = sigmoid_safe_ref(beta_raw[bi]);
            }
        }
    }
}

void gate_and_norm_dv64_ref(
    float* out, const float* z_gate, const float* o_norm_w,
    int M, int n_heads, float eps)
{
    constexpr int DV = kGdpDv;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t base = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * DV;
            float sq = 0.0f;
            float tmp[DV];
            for (int d = 0; d < DV; ++d) {
                const float v = out[base + d] * w146a::silu_safe_ref(z_gate[base + d]);
                tmp[d] = v;
                sq = std::fma(v, v, sq);
            }
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(DV) + eps);
            for (int d = 0; d < DV; ++d) {
                const float w = o_norm_w ? o_norm_w[static_cast<size_t>(h) * DV + d] : 1.0f;
                out[base + d] = tmp[d] * inv * w;
            }
        }
    }
}

// Exact mirror of gdp_batch_delta_commit_kernel (FP32) on host.
void apply_delta_commit_ref(
    float* ssm_slots, float* conv_slots,
    const float* delta_qkv_raw, const float* delta_kn,
    const float* delta_dv, const float* delta_g_exp,
    const int32_t* slot_ids, const int32_t* draft_base,
    const int32_t* accept_counts,
    int B, int n_heads, int qkv_stride,
    size_t ssm_slot_stride, size_t conv_slot_stride, int max_draft_rows)
{
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R  = kGdpRank;
    for (int b = 0; b < B; ++b) {
        const int acc = accept_counts[b];
        const int slot = slot_ids[b];
        const int dbase = draft_base[b];
        if (acc <= 0 || slot < 0 || dbase < 0) continue;

        float* s_slot = ssm_slots + static_cast<size_t>(slot) * ssm_slot_stride;
        float* c_slot = conv_slots + static_cast<size_t>(slot) * conv_slot_stride;
        for (int j = 0; j < acc; ++j) {
            const int d_idx = dbase + j;
            if (d_idx >= max_draft_rows) break;
            for (int ch = 0; ch < qkv_stride; ++ch) {
                float* st = c_slot + static_cast<size_t>(ch) * 3u;
                const float x = delta_qkv_raw[static_cast<size_t>(d_idx) * static_cast<size_t>(qkv_stride) + static_cast<size_t>(ch)];
                st[0] = st[1]; st[1] = st[2]; st[2] = x;
            }
            for (int h = 0; h < n_heads; ++h) {
                const float ge = delta_g_exp[static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)];
                float* s_h = s_slot + static_cast<size_t>(h) * static_cast<size_t>(DV * DK);
                for (int r = 0; r < DV; ++r) {
                    float* s_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                    for (int c = 0; c < DK; ++c) s_row[c] *= ge;
                    for (int u = 0; u < R; ++u) {
                        const size_t dv_off = ((static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                               static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV) + static_cast<size_t>(r);
                        const size_t kn_off = ((static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                               static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
                        const float dvu = delta_dv[dv_off];
                        for (int c = 0; c < DK; ++c) {
                            s_row[c] = std::fma(dvu, delta_kn[kn_off + static_cast<size_t>(c)], s_row[c]);
                        }
                    }
                }
            }
        }
    }
}

// Legacy FP64 ground-truth speculative step: runs full chunk, computes exact
// readout for all C rows, and advances legacy state by exactly (1 + accept_counts[b]) rows!
void legacy_spec_step_fp64(
    const float* qkv_raw, const float* conv_w, float* conv_slots,
    const float* decay_raw, const float* beta_raw,
    const float* a_log, const float* dt_bias,
    const float* z_gate, const float* o_norm_w, float norm_eps,
    const int32_t* slot_ids, const int32_t* accept_counts,
    size_t conv_slot_stride, size_t ssm_slot_stride,
    float* ssm_slots, float* out_eng,
    int B, int C, int n_heads)
{
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R  = kGdpRank;
    const int M = B * C;
    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;
    const size_t qkv_stride = q_dim + k_dim + v_dim;

    std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
    std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
    compute_gates_ref(decay_raw, beta_raw, a_log, dt_bias, g_log.data(), beta.data(), M, n_heads, R);

    // Save pre-step conv_slots, run conv over full C for outputs, then restore & commit 1+accept_counts[b].
    std::vector<float> conv_pre(conv_slots, conv_slots + static_cast<size_t>(B) * conv_slot_stride);
    std::vector<float> q_p(static_cast<size_t>(M) * q_dim);
    std::vector<float> k_p(static_cast<size_t>(M) * k_dim);
    std::vector<float> v_p(static_cast<size_t>(M) * v_dim);
    std::vector<float> g_p(static_cast<size_t>(M) * n_heads);
    std::vector<float> b_p(static_cast<size_t>(M) * n_heads * R);
    assert(w146a::f2_conv1d_silu_l2_pack_slots_ref(
               qkv_raw, conv_w, conv_slots, g_log.data(), beta.data(),
               slot_ids, conv_slot_stride,
               q_p.data(), k_p.data(), v_p.data(), g_p.data(), b_p.data(),
               B, C, n_heads, DK, DV, R) == Status::Ok);

    // Restore pre-conv and advance each slot by exactly (1 + accept_counts[b]) raw rows.
    std::memcpy(conv_slots, conv_pre.data(), conv_pre.size() * sizeof(float));
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        const int keep = 1 + accept_counts[b];
        float* c_slot = conv_slots + static_cast<size_t>(slot) * conv_slot_stride;
        for (int t = 0; t < keep; ++t) {
            const size_t m = static_cast<size_t>(b * C + t);
            for (size_t ch = 0; ch < qkv_stride; ++ch) {
                float* st = c_slot + ch * 3u;
                st[0] = st[1]; st[1] = st[2];
                st[2] = qkv_raw[m * qkv_stride + ch];
            }
        }
    }

    std::vector<double> q_d(C * DK), k_d(C * R * DK), v_d(C * R * DV), g_d(C), b_d(C * R);
    std::vector<double> s_d(DV * DK), o_d(C * DV);
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        const int keep = 1 + accept_counts[b];
        float* s_slot = ssm_slots + static_cast<size_t>(slot) * ssm_slot_stride;
        for (int h = 0; h < n_heads; ++h) {
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                for (int d = 0; d < DK; ++d) q_d[static_cast<size_t>(t) * DK + d] = q_p[m * q_dim + h * DK + d];
                for (int u = 0; u < R; ++u) {
                    for (int d = 0; d < DK; ++d) k_d[(static_cast<size_t>(t) * R + u) * DK + d] = k_p[m * k_dim + (h * R + u) * DK + d];
                    for (int d = 0; d < DV; ++d) v_d[(static_cast<size_t>(t) * R + u) * DV + d] = v_p[m * v_dim + (h * R + u) * DV + d];
                    b_d[static_cast<size_t>(t) * R + u] = b_p[m * n_heads * R + h * R + u];
                }
                g_d[t] = g_p[m * n_heads + h];
            }
            float* s_h = s_slot + static_cast<size_t>(h) * DV * DK;
            // First compute committed state after `keep` rows.
            for (int i = 0; i < DV * DK; ++i) s_d[i] = s_h[i];
            std::vector<double> o_keep(static_cast<size_t>(keep) * DV);
            assert(w145c::gdp_h3_serial_fp64_ref(
                       q_d.data(), k_d.data(), v_d.data(), g_d.data(), b_d.data(),
                       s_d.data(), o_keep.data(), keep, DK, DV, R) == w145c::Status::Ok);
            std::vector<float> s_keep_f32(DV * DK);
            for (int i = 0; i < DV * DK; ++i) s_keep_f32[i] = static_cast<float>(s_d[i]);
            // Then compute full C-row output from original s_h.
            for (int i = 0; i < DV * DK; ++i) s_d[i] = s_h[i];
            assert(w145c::gdp_h3_serial_fp64_ref(
                       q_d.data(), k_d.data(), v_d.data(), g_d.data(), b_d.data(),
                       s_d.data(), o_d.data(), C, DK, DV, R) == w145c::Status::Ok);
            std::memcpy(s_h, s_keep_f32.data(), s_keep_f32.size() * sizeof(float));
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                for (int d = 0; d < DV; ++d) {
                    out_eng[(m * n_heads + h) * DV + d] = static_cast<float>(o_d[static_cast<size_t>(t) * DV + d]);
                }
            }
        }
    }
    gate_and_norm_dv64_ref(out_eng, z_gate, o_norm_w, M, n_heads, norm_eps);
}

void run_f2_delta_64step_suite(int C, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr int B = 4;
    const int M = B * C;
    constexpr int n_heads = 2;
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R  = kGdpRank;
    constexpr int vocab = 64;
    const int draft_k = C - 1;
    const int max_draft_rows = B * draft_k;

    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t vo_dim = static_cast<size_t>(n_heads) * DV;

    // Deliberately non-contiguous slot strides!
    const size_t conv_slot_stride = qkv_stride * 3u + 16u;
    const size_t ssm_slot_stride = static_cast<size_t>(n_heads) * DV * DK + 32u;

    std::vector<float> conv_w(qkv_stride * 4u);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> o_norm_w(vo_dim);
    std::vector<float> proj_head(static_cast<size_t>(vocab) * vo_dim);
    fill_rand(rng, conv_w, 0.30f);
    fill_rand(rng, a_log, 0.5f);
    fill_rand(rng, dt_bias, 0.25f);
    fill_rand(rng, o_norm_w, 1.0f);
    fill_rand(rng, proj_head, 0.5f);

    std::vector<float> leg_conv(static_cast<size_t>(B) * conv_slot_stride, 0.0f);
    std::vector<float> leg_ssm(static_cast<size_t>(B) * ssm_slot_stride, 0.0f);
    fill_rand(rng, leg_conv, 0.35f);
    fill_rand(rng, leg_ssm, 0.30f);
    std::vector<float> w150_conv = leg_conv;
    std::vector<float> w150_ssm = leg_ssm;

    const int32_t perms[4][4] = {
        {0, 1, 2, 3},
        {2, 0, 3, 1},
        {3, 2, 1, 0},
        {1, 3, 0, 2},
    };

    float max_out_err = 0.0f;
    float max_conv_err = 0.0f;
    float max_ssm_err = 0.0f;
    int tok_mismatches = 0;
    int total_tok_checks = 0;
    constexpr float norm_eps = 1e-6f;

    for (int step = 0; step < 64; ++step) {
        const int32_t* slot_ids = perms[(step / 4) % 4];
        int32_t accept_counts[B];
        int32_t draft_base[B];
        std::vector<int32_t> row_draft_idx(static_cast<size_t>(M), -1);
        int cursor = 0;
        for (int b = 0; b < B; ++b) {
            // Exercise every accept_len in {0, 1, ..., draft_k} (full rollback, partial, full accept!).
            accept_counts[b] = (step + b) % (draft_k + 1);
            draft_base[b] = cursor;
            row_draft_idx[static_cast<size_t>(b * C)] = -1; // committed root row
            for (int t = 1; t < C; ++t) {
                row_draft_idx[static_cast<size_t>(b * C + t)] = cursor++;
            }
        }
        assert(cursor == max_draft_rows);

        std::vector<float> qkv_raw(static_cast<size_t>(M) * qkv_stride);
        std::vector<float> decay_raw(static_cast<size_t>(M) * n_heads);
        std::vector<float> beta_raw(static_cast<size_t>(M) * n_heads * R);
        std::vector<float> z_gate(static_cast<size_t>(M) * vo_dim);
        fill_rand(rng, qkv_raw, 0.45f);
        fill_rand(rng, decay_raw, 0.45f);
        fill_rand(rng, beta_raw, 0.45f);
        fill_rand(rng, z_gate, 1.0f);

        std::vector<float> out_leg(static_cast<size_t>(M) * vo_dim, 0.0f);
        legacy_spec_step_fp64(
            qkv_raw.data(), conv_w.data(), leg_conv.data(),
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            z_gate.data(), o_norm_w.data(), norm_eps,
            slot_ids, accept_counts, conv_slot_stride, ssm_slot_stride,
            leg_ssm.data(), out_leg.data(), B, C, n_heads);

        std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
        std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
        compute_gates_ref(decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
                          g_log.data(), beta.data(), M, n_heads, R);

        std::vector<float> q_f2(static_cast<size_t>(M) * q_dim);
        std::vector<float> k_f2(static_cast<size_t>(M) * k_dim);
        std::vector<float> v_f2(static_cast<size_t>(M) * v_dim);
        std::vector<float> g_f2(static_cast<size_t>(M) * n_heads);
        std::vector<float> b_f2(static_cast<size_t>(M) * n_heads * R);
        std::vector<float> out_w150(static_cast<size_t>(M) * vo_dim, 0.0f);

        std::vector<float> dl_qkv(static_cast<size_t>(max_draft_rows) * qkv_stride, 0.0f);
        std::vector<float> dl_kn(static_cast<size_t>(max_draft_rows) * n_heads * R * DK, 0.0f);
        std::vector<float> dl_dv(static_cast<size_t>(max_draft_rows) * n_heads * R * DV, 0.0f);
        std::vector<float> dl_g(static_cast<size_t>(max_draft_rows) * n_heads, 0.0f);

        assert(f2_conv1d_silu_l2_pack_delta_slots_ref(
                   qkv_raw.data(), conv_w.data(), w150_conv.data(),
                   g_log.data(), beta.data(), slot_ids, conv_slot_stride,
                   q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), b_f2.data(),
                   row_draft_idx.data(), max_draft_rows,
                   dl_qkv.data(), dl_kn.data(), dl_g.data(),
                   B, C, n_heads, DK, DV, R) == Status::Ok);

        assert(f2_wy_bs_int16_delta_slots_ref(
                   q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), b_f2.data(),
                   w150_ssm.data(), slot_ids, ssm_slot_stride,
                   row_draft_idx.data(), max_draft_rows,
                   dl_dv.data(), out_w150.data(),
                   B, C, n_heads, DK, DV, R) == Status::Ok);

        gate_and_norm_dv64_ref(out_w150.data(), z_gate.data(), o_norm_w.data(), M, n_heads, norm_eps);

        // Apply exact gdp_batch_delta_commit replay (accept_len in {0..draft_k}).
        apply_delta_commit_ref(
            w150_ssm.data(), w150_conv.data(),
            dl_qkv.data(), dl_kn.data(), dl_dv.data(), dl_g.data(),
            slot_ids, draft_base, accept_counts,
            B, n_heads, static_cast<int>(qkv_stride),
            ssm_slot_stride, conv_slot_stride, max_draft_rows);

        for (size_t i = 0; i < out_leg.size(); ++i) {
            max_out_err = std::max(max_out_err, std::fabs(out_w150[i] - out_leg[i]));
        }
        // Check exact greedy argmax token match on every committed slot root row!
        for (int b = 0; b < B; ++b) {
            const size_t m = static_cast<size_t>(b * C);
            int arg_leg = 0, arg_w150 = 0;
            float best_leg = -1e30f, best_w150 = -1e30f;
            for (int v = 0; v < vocab; ++v) {
                float sl = 0.0f, sw = 0.0f;
                const float* pv = proj_head.data() + static_cast<size_t>(v) * vo_dim;
                for (size_t d = 0; d < vo_dim; ++d) {
                    sl = std::fma(pv[d], out_leg[m * vo_dim + d], sl);
                    sw = std::fma(pv[d], out_w150[m * vo_dim + d], sw);
                }
                if (sl > best_leg) { best_leg = sl; arg_leg = v; }
                if (sw > best_w150) { best_w150 = sw; arg_w150 = v; }
            }
            if (arg_leg != arg_w150) ++tok_mismatches;
            ++total_tok_checks;
        }
        for (size_t i = 0; i < leg_conv.size(); ++i) {
            max_conv_err = std::max(max_conv_err, std::fabs(w150_conv[i] - leg_conv[i]));
        }
        for (size_t i = 0; i < leg_ssm.size(); ++i) {
            max_ssm_err = std::max(max_ssm_err, std::fabs(w150_ssm[i] - leg_ssm[i]));
        }
    }

    std::printf("F2_DELTA_64STEP B=%d C=%d M=%d checks=%d tok_err=%d/%d max_out_err=%.3e max_conv_err=%.3e max_ssm_err=%.3e\n",
                B, C, M, total_tok_checks, tok_mismatches, total_tok_checks, max_out_err, max_conv_err, max_ssm_err);
    assert(total_tok_checks == 256);
    assert(tok_mismatches == 0);
    // C=3 (M=12) strictly < 1e-4; C=4 (M=16) allows BS_INT16_POW2 4-step RMSNorm bound (< 2e-4).
    const float out_tol = (C <= 3) ? 1e-4f : 2e-4f;
    assert(max_out_err < out_tol);
    assert(max_conv_err < 1e-6f);
    assert(max_ssm_err < 1e-5f);
}

void test_f2_delta_guards() {
    const int32_t row_off[4] = {0, 3, 6, 9};
    const int32_t slot_dk[4] = {2, 2, 2, 2};
    const int32_t slot_ids[4] = {0, 1, 2, 3};
    F2DeltaStrictInput din{};
    din.base.flag_on = true;
    din.base.ptrs_ready = true;
    din.base.gdp_ordinal = 0;
    din.base.num_gdp_layers = 32;
    din.base.B = 4;
    din.base.M = 12;
    din.base.row_off = row_off;
    din.base.slot_dk = slot_dk;
    din.base.slot_ids = slot_ids;
    din.base.batch_delta_active = true;
    din.delta_ptrs_ready = true;
    din.delta_max_drafts = 8;

    const auto ok = plan_f2_batch_delta_strict(din);
    assert(ok.eligible && ok.B == 4 && ok.C == 3 && ok.reject_reason == F2RejectReason::None);

    // Undersized delta buffer must fail closed.
    auto bad_cap = din; bad_cap.delta_max_drafts = 7;
    assert(!plan_f2_batch_delta_strict(bad_cap).eligible);
    assert(plan_f2_batch_delta_strict(bad_cap).reject_reason == F2RejectReason::BatchDeltaActive);

    // Null delta ptrs must fail closed.
    auto bad_ptr = din; bad_ptr.delta_ptrs_ready = false;
    assert(!plan_f2_batch_delta_strict(bad_ptr).eligible);

    // All legacy safety guards stay fail-closed.
    auto ro = din; ro.base.v4_ro_ghost = true;
    assert(plan_f2_batch_delta_strict(ro).reject_reason == F2RejectReason::V4RoGhost);
    auto es = din; es.base.early_stop_active = true;
    assert(plan_f2_batch_delta_strict(es).reject_reason == F2RejectReason::EarlyStopActive);
    auto sa = din; sa.base.spectral_anchor_armed = true;
    assert(plan_f2_batch_delta_strict(sa).reject_reason == F2RejectReason::SpectralAnchorArmed);
    auto sh = din; sh.base.slow_head_mask_active = true;
    assert(plan_f2_batch_delta_strict(sh).reject_reason == F2RejectReason::SlowHeadMaskActive);
    std::printf("F2_DELTA_GUARDS PASS\n");
}

void test_f3_wideres_fp24_parity_and_guards() {
    std::mt19937 rng(15003u);
    constexpr int M = 12;
    constexpr int H = 3072; // Exact Core v7.5-S hidden dim!
    constexpr int R = 3;    // Exact Core v7.5-S residual streams!
    constexpr float eps = 1e-6f;
    constexpr float max_forget = 0.5f;
    constexpr size_t guard = 64u;

    const size_t n_strm = static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(H);
    const size_t n_tok  = static_cast<size_t>(M) * static_cast<size_t>(H);

    std::vector<uint16_t> hi_ref(n_strm), hi_test(n_strm + 2u * guard, 0xBEEFu);
    std::vector<uint8_t>  lo_ref(n_strm), lo_test(n_strm + 2u * guard, 0xA5u);
    std::vector<float> init_s(n_strm), upd(n_tok), extra(n_tok);
    std::vector<float> wl(R), retl(R), rl1(R), rl2(R), nw1(H), nw2(H);
    fill_rand(rng, init_s, 1.2f);
    fill_rand(rng, upd, 0.4f);
    fill_rand(rng, extra, 0.2f);
    fill_rand(rng, wl, 0.8f);
    fill_rand(rng, retl, 0.8f);
    fill_rand(rng, rl1, 0.8f);
    fill_rand(rng, rl2, 0.8f);
    fill_rand(rng, nw1, 1.0f);
    fill_rand(rng, nw2, 1.0f);

    for (size_t i = 0; i < n_strm; ++i) {
        fp32_to_fp24_rne_ref(init_s[i], hi_ref[i], lo_ref[i]);
        hi_test[guard + i] = hi_ref[i];
        lo_test[guard + i] = lo_ref[i];
    }

    // Independent baseline mirroring wide_res_write_and_dual_read_rmsnorm_fp24_kernel.
    std::vector<float> out1_ref(n_tok, 0.0f), out2_ref(n_tok, 0.0f);
    std::vector<float> out1_test(n_tok + 2u * guard, -999.0f), out2_test(n_tok + 2u * guard, -999.0f);
    std::vector<float> sumsq(M + 2 * static_cast<int>(guard), -999.0f);
    std::vector<float> invrms(M + 2 * static_cast<int>(guard), -999.0f);
    std::vector<float> expected_sumsq(M, 0.0f);

    for (int m = 0; m < M; ++m) {
        float sq1 = 0.0f, sq2 = 0.0f;
        std::vector<float> m1(H), m2(H);
        for (int d = 0; d < H; ++d) {
            const float u = upd[static_cast<size_t>(m) * H + d] + extra[static_cast<size_t>(m) * H + d];
            float a1 = 0.0f, a2 = 0.0f;
            for (int s = 0; s < R; ++s) {
                const float ws = 2.0f * sigmoid_safe_ref(wl[s]);
                const float rs = 1.0f - max_forget * sigmoid_neg_safe_ref(retl[s]);
                const float r1 = sigmoid_safe_ref(rl1[s]);
                const float r2 = sigmoid_safe_ref(rl2[s]);
                const size_t off = (static_cast<size_t>(m) * R + s) * H + d;
                const float prev = fp24_to_fp32_ref(hi_ref[off], lo_ref[off]);
                const float nu = std::fma(prev, rs, u * ws);
                fp32_to_fp24_rne_ref(nu, hi_ref[off], lo_ref[off]);
                a1 = std::fma(r1, nu, a1);
                a2 = std::fma(r2, nu, a2);
            }
            m1[d] = a1; m2[d] = a2;
            sq1 = std::fma(a1, a1, sq1);
            sq2 = std::fma(a2, a2, sq2);
        }
        expected_sumsq[m] = sq1;
        const float i1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
        const float i2 = 1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps);
        for (int d = 0; d < H; ++d) {
            out1_ref[static_cast<size_t>(m) * H + d] = m1[d] * i1 * nw1[d];
            out2_ref[static_cast<size_t>(m) * H + d] = m2[d] * i2 * nw2[d];
        }
    }

    assert(f3_wideres_fp24_ref(
               hi_test.data() + guard, lo_test.data() + guard,
               upd.data(), extra.data(), wl.data(), retl.data(), max_forget,
               rl1.data(), nw1.data(), out1_test.data() + guard,
               rl2.data(), nw2.data(), out2_test.data() + guard,
               sumsq.data() + guard, invrms.data() + guard,
               M, H, R, eps) == Status::Ok);

    // Check zero OOB sentinel corruption!
    for (size_t i = 0; i < guard; ++i) {
        assert(hi_test[i] == 0xBEEFu && hi_test[guard + n_strm + i] == 0xBEEFu);
        assert(lo_test[i] == 0xA5u && lo_test[guard + n_strm + i] == 0xA5u);
        assert(out1_test[i] == -999.0f && out1_test[guard + n_tok + i] == -999.0f);
        assert(out2_test[i] == -999.0f && out2_test[guard + n_tok + i] == -999.0f);
        assert(sumsq[i] == -999.0f && sumsq[guard + M + i] == -999.0f);
        assert(invrms[i] == -999.0f && invrms[guard + M + i] == -999.0f);
    }

    float max_e1 = 0.0f, max_e2 = 0.0f, max_sq_e = 0.0f;
    for (size_t i = 0; i < n_strm; ++i) {
        assert(hi_test[guard + i] == hi_ref[i]);
        assert(lo_test[guard + i] == lo_ref[i]);
    }
    for (size_t i = 0; i < n_tok; ++i) {
        max_e1 = std::max(max_e1, std::fabs(out1_test[guard + i] - out1_ref[i]));
        max_e2 = std::max(max_e2, std::fabs(out2_test[guard + i] - out2_ref[i]));
    }
    for (int m = 0; m < M; ++m) {
        max_sq_e = std::max(max_sq_e, std::fabs(sumsq[guard + m] - expected_sumsq[m]));
        const float exp_inv = 1.0f / std::sqrt(expected_sumsq[m] / static_cast<float>(H) + eps);
        assert(std::fabs(invrms[guard + m] - exp_inv) <= 1e-6f);
    }
    assert(max_e1 <= 1e-5f && max_e2 <= 1e-5f && max_sq_e <= 1e-4f);

    // Guards check
    assert(evaluate_f3_wideres_fp24_eligibility(true, true, false, 12, 3072, 3, -1, false, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(false, true, false, 12, 3072, 3, -1, false, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(true, false, false, 12, 3072, 3, -1, false, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(true, true, true, 12, 3072, 3, -1, false, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(true, true, false, 12, 3072, 3, 6, false, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(true, true, false, 12, 3072, 3, -1, true, true).eligible);
    assert(!evaluate_f3_wideres_fp24_eligibility(true, true, false, 12, 3072, 3, -1, false, false).eligible);

    std::printf("F3_WIDERES_FP24_PARITY B=4 M=12 H=3072 R=3 max_e1=%.3e max_e2=%.3e max_sq_e=%.3e PASS\n",
                max_e1, max_e2, max_sq_e);
}

void test_live_hmm_decode_observer_simplex_and_threads() {
    w148b::LiveHmmState state{};
    LiveHmmDecodeObserver obs(&state);
    obs.reset();
    obs.set_enabled(false);
    obs.observe_token(0, 42, 2, 2);
    assert(obs.steps() == 0);
    assert(state.snapshot().steps == 0);

    obs.set_enabled(true);
    std::atomic<bool> done{false};
    std::thread reader([&]() {
        while (!done.load(std::memory_order_relaxed)) {
            const auto snap = state.snapshot();
            assert(snap.active_state < w148b::kHmmNumStates);
            assert(std::strcmp(w148b::state_name(snap.active_state), "UNKNOWN") != 0);
            if (snap.steps > 0) {
                for (double p : snap.posterior) {
                    assert(std::isfinite(p) && p >= 0.0 && p <= 1.000001);
                }
            }
        }
    });

    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int i = 0; i < 2500; ++i) {
                // Alternate novel tokens (explore/deep proof) and repeating bigrams (loop trap!).
                const int64_t tok = ((i / 100) % 2 == 0) ? (1000 * tid + i) : (7 + (i % 2));
                const int acc = ((i / 100) % 2 == 0) ? (i % 3) : 2;
                obs.observe_token(tid, tok, acc, 2);
            }
        });
    }
    for (auto& w : workers) w.join();
    done.store(true, std::memory_order_relaxed);
    reader.join();

    const auto final_snap = state.snapshot();
    double sum_p = 0.0;
    for (double p : final_snap.posterior) {
        assert(std::isfinite(p) && p >= 0.0);
        sum_p += p;
    }
    assert(final_snap.enabled);
    assert(final_snap.steps == 10000);
    assert(std::fabs(sum_p - 1.0) < 1e-9);
    assert(final_snap.m > 0 && final_snap.k > 0 && final_snap.r > 0);
    assert(final_snap.mode_switches > 0);
    std::printf("HMM_LIVE_OBSERVER steps=%llu state=%s m=%u k=%u r=%u alpha=%.2f switches=%llu sum_p=%.12f PASS\n",
                static_cast<unsigned long long>(final_snap.steps),
                w148b::state_name(final_snap.active_state),
                final_snap.m, final_snap.k, final_snap.r,
                final_snap.alpha_wsp,
                static_cast<unsigned long long>(final_snap.mode_switches),
                sum_p);
}

void test_graph_any_order_and_settings_default_off() {
    const std::string k1 =
        "void hf::nemochonk::w150a::w150a_gdp_f2_conv_silu_l2_pack_delta_slots_kernel("
        "const float*, const float*, float*, const float*, const float*, const int*, "
        "unsigned long, float*, float*, float*, float*, float*, const int*, int, "
        "float*, float*, float*, int, int, int)";
    const std::string k2 =
        "void hf::nemochonk::w150a::w150a_gdp_wy_bs_int16_delta_slot_kernel("
        "const float*, const float*, const float*, const float*, const float*, float*, "
        "const int*, unsigned long, const int*, int, float*, float*, int, int, int)";
    const std::string k3 =
        "void hf::nemochonk::w150a::w150a_gdp_f3_wideres_fp24_kernel("
        "unsigned short*, unsigned char*, const float*, const float*, const float*, "
        "const float*, float, const float*, const float*, float*, const float*, "
        "const float*, float*, float*, float*, int, int, int, float, const int*)";

    const std::vector<ao::Region> moe_regs;
    const std::vector<ao::Access> no_acc;
    for (const auto& name : {k1, k2, k3}) {
        const auto sig = ao::parse_signature(name);
        assert(!sig.opaque);
        assert(!sig.uses_globals);
        assert(sig.bank_arg == -1);
        assert(ao::classify_queue_affinity(name, no_acc, moe_regs) == ao::QueueAffinity::Main);
    }

    // Confirm W146/W148 flags remain default "0".
    const auto& reg = hf::settings::registry();
    int found = 0;
    for (const auto& e : reg) {
        if (std::strcmp(e.name, "NEFON_B4_GDP_WY_BS_INT16_LDS") == 0 ||
            std::strcmp(e.name, "NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ") == 0 ||
            std::strcmp(e.name, "NEFON_B4_GDP_F1_COLTILED_QKV_GATE") == 0 ||
            std::strcmp(e.name, "NEFON_B4_HMM_JOINT_CONTROLLER") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            ++found;
        }
    }
    assert(found == 4);
    std::printf("GRAPH_ANY_ORDER_AND_SETTINGS PASS\n");
}

} // namespace

int main() {
    test_f2_delta_guards();
    run_f2_delta_64step_suite(/*C=*/3, 15001u); // B=4 M=12, accept_len in {0,1,2}
    run_f2_delta_64step_suite(/*C=*/4, 15002u); // B=4 M=16, accept_len in {0,1,2,3}
    test_f3_wideres_fp24_parity_and_guards();
    test_live_hmm_decode_observer_simplex_and_threads();
    test_graph_any_order_and_settings_default_off();
    std::printf("ALL W150-A CPU TESTS PASS\n");
    return 0;
}
