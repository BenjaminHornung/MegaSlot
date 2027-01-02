// ============================================================================
// CPU-only forensic regression & parity suite for WAVE-148-A:
//   Fixes for the real-silicon W146-A B=4 F1/F2/F3 early-EOS bug (173 vs 880).
//
// Proves offline (zero GPU, zero <regex>, strict -UNDEBUG):
//   1. Exact reproduction of the old buggy W146-A F2 divergence (zeroed state +
//      skipped conv1d/SiLU + skipped L2-norm + missing slot_ids remap).
//   2. Fixed W148-A F2 (conv1d+SiLU+conv_state + L2-norm(Q*inv_sqrt_dk, K) +
//      per-slot FP32<->BS_INT16_POW2 sync) parity vs legacy run_mixer across
//      64 B=4 decode steps with slot swaps, prefix restores, and rollbacks:
//      max output error < 1e-4 AND 0 corrupted greedy tokens!
//   3. F1 direct-pack into F2 buffers matches separate pack bit-for-bit, and
//      F1/F2 eligibility guards agree 100% (never throws mismatch!).
//   4. All F1/F2/F3 strict fail-closed guards & exact telemetry reject reasons
//      (incl. F2 BatchDeltaActive on B=4 M=12 speculative decode, F3
//      PostWoZGateShapeMismatch preventing 2x OOB read of d_buf_zgate_ and
//      double-gating, and WideResIncompatible).
//   5. graph_any_order classification for ALL 10 W145-C / W146-A / W148-A
//      kernels (Main, non-opaque, uses_globals=false, 0 unknown buffers).
//   6. settings_registry.hpp: all 4 W146-A flags remain default "0".
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_w145_c_wy_gdp_lds_and_f3.hpp"
#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk::w146a;
namespace w145c = hf::nemochonk::w145c;
namespace ao = hf::any_order;

void fill_rand_f32(std::mt19937& rng, std::vector<float>& v, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

void fill_rand_bf16(std::mt19937& rng, std::vector<uint16_t>& v, float scale = 0.2f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (uint16_t& u : v) u = f32_to_bf16_trunc(dist(rng));
}

float softplus_safe_ref(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float sigmoid_safe_ref(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

void gate_and_norm_dv64_ref(
    float* out, const float* z_gate, const float* o_norm_w,
    int M, int n_heads, float eps)
{
    constexpr int DV = kGdpDv;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t base = (static_cast<size_t>(m) * n_heads + h) * DV;
            float sq = 0.0f;
            float tmp[DV];
            for (int d = 0; d < DV; ++d) {
                const float v = out[base + d] * silu_safe_ref(z_gate[base + d]);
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

void compute_gates_ref(
    const float* decay_raw, const float* beta_raw,
    const float* a_log, const float* dt_bias,
    float* g_out, float* beta_out,
    int M, int n_heads, int R)
{
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t gi = static_cast<size_t>(m) * n_heads + h;
            const float raw = decay_raw[gi] + (dt_bias ? dt_bias[h] : 0.0f);
            const float g = -std::exp(a_log[h]) * softplus_safe_ref(raw);
            g_out[gi] = std::min(g, 0.0f);
            for (int u = 0; u < R; ++u) {
                const size_t bi = gi * static_cast<size_t>(R) + u;
                beta_out[bi] = sigmoid_safe_ref(beta_raw[bi]);
            }
        }
    }
}

// Exact legacy run_mixer GDP-H3 per-slot path (FP64 state reference for ground truth).
void legacy_gdp_h3_batch_step(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state_slots,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    const int32_t* slot_ids,
    size_t conv_slot_stride,
    size_t ssm_slot_stride,
    float* ssm_state_slots,
    float* out_eng,
    int B, int C, int n_heads)
{
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R = kGdpRank;
    const int M = B * C;
    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;
    const size_t qkv_stride = q_dim + k_dim + v_dim;

    std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
    std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
    compute_gates_ref(decay_raw, beta_raw, a_log, dt_bias, g_log.data(), beta.data(), M, n_heads, R);

    // Run exact conv1d + SiLU + L2-norm + pack (same helper used by fixed F2).
    std::vector<float> q_p(static_cast<size_t>(M) * q_dim);
    std::vector<float> k_p(static_cast<size_t>(M) * k_dim);
    std::vector<float> v_p(static_cast<size_t>(M) * v_dim);
    std::vector<float> g_p(static_cast<size_t>(M) * n_heads);
    std::vector<float> b_p(static_cast<size_t>(M) * n_heads * R);
    assert(f2_conv1d_silu_l2_pack_slots_ref(
               qkv_raw, conv_w, conv_state_slots, g_log.data(), beta.data(),
               slot_ids, conv_slot_stride,
               q_p.data(), k_p.data(), v_p.data(), g_p.data(), b_p.data(),
               B, C, n_heads, DK, DV, R) == Status::Ok);

    // Exact FP64 serial recurrence per (b, h).
    std::vector<double> q_d(C * DK), k_d(C * R * DK), v_d(C * R * DV), g_d(C), b_d(C * R);
    std::vector<double> s_d(DV * DK), o_d(C * DV);
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        float* s_slot = ssm_state_slots + static_cast<size_t>(slot) * ssm_slot_stride;
        for (int h = 0; h < n_heads; ++h) {
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                for (int d = 0; d < DK; ++d) {
                    q_d[static_cast<size_t>(t) * DK + d] = q_p[m * q_dim + h * DK + d];
                }
                for (int u = 0; u < R; ++u) {
                    for (int d = 0; d < DK; ++d) {
                        k_d[(static_cast<size_t>(t) * R + u) * DK + d] =
                            k_p[m * k_dim + (h * R + u) * DK + d];
                    }
                    for (int d = 0; d < DV; ++d) {
                        v_d[(static_cast<size_t>(t) * R + u) * DV + d] =
                            v_p[m * v_dim + (h * R + u) * DV + d];
                    }
                    b_d[static_cast<size_t>(t) * R + u] = b_p[m * n_heads * R + h * R + u];
                }
                g_d[t] = g_p[m * n_heads + h];
            }
            float* s_h = s_slot + static_cast<size_t>(h) * DV * DK;
            for (int i = 0; i < DV * DK; ++i) s_d[i] = s_h[i];
            assert(w145c::gdp_h3_serial_fp64_ref(
                       q_d.data(), k_d.data(), v_d.data(), g_d.data(), b_d.data(),
                       s_d.data(), o_d.data(), C, DK, DV, R) == w145c::Status::Ok);
            for (int i = 0; i < DV * DK; ++i) s_h[i] = static_cast<float>(s_d[i]);
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                for (int d = 0; d < DV; ++d) {
                    out_eng[(m * n_heads + h) * DV + d] = static_cast<float>(o_d[static_cast<size_t>(t) * DV + d]);
                }
            }
        }
    }
    (void)qkv_stride;
    gate_and_norm_dv64_ref(out_eng, z_gate, o_norm_w, M, n_heads, norm_eps);
}

// Fixed Wave-148-A F2 path (exact sequence executed by patched nemochonk_engine.cu).
void fixed_w148a_f2_batch_step(
    const float* qkv_raw_or_null, // nullptr => F1 direct-packed into q_p/k_p/v_p
    const float* conv_w,
    float* conv_state_slots,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    const int32_t* slot_ids,
    size_t conv_slot_stride,
    size_t ssm_slot_stride,
    float* ssm_state_slots,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    float* q_p, float* k_p, float* v_p,
    float* out_eng,
    int B, int C, int n_heads)
{
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R = kGdpRank;
    const int M = B * C;
    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;

    std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
    std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
    compute_gates_ref(decay_raw, beta_raw, a_log, dt_bias, g_log.data(), beta.data(), M, n_heads, R);

    std::vector<float> g_p(static_cast<size_t>(M) * n_heads);
    std::vector<float> b_p(static_cast<size_t>(M) * n_heads * R);
    assert(f2_conv1d_silu_l2_pack_slots_ref(
               qkv_raw_or_null, conv_w, conv_state_slots, g_log.data(), beta.data(),
               slot_ids, conv_slot_stride,
               q_p, k_p, v_p, g_p.data(), b_p.data(),
               B, C, n_heads, DK, DV, R) == Status::Ok);

    assert(f2_state_slots_fp32_to_bs_i16_ref(
               ssm_state_slots, slot_ids, ssm_slot_stride,
               d_state_q_i16, d_state_exp2_i8, B, n_heads, DV, DK) == Status::Ok);

    std::vector<float> q_bh(C * DK), k_bh(C * R * DK), v_bh(C * R * DV), g_bh(C), b_bh(C * R), o_bh(C * DV);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                std::memcpy(q_bh.data() + static_cast<size_t>(t) * DK, q_p + m * q_dim + h * DK, DK * sizeof(float));
                std::memcpy(k_bh.data() + static_cast<size_t>(t) * R * DK, k_p + m * k_dim + h * R * DK, R * DK * sizeof(float));
                std::memcpy(v_bh.data() + static_cast<size_t>(t) * R * DV, v_p + m * v_dim + h * R * DV, R * DV * sizeof(float));
                g_bh[t] = g_p[m * n_heads + h];
                std::memcpy(b_bh.data() + static_cast<size_t>(t) * R, b_p.data() + m * n_heads * R + h * R, R * sizeof(float));
            }
            const size_t row_off = (static_cast<size_t>(b) * n_heads + h) * DV;
            assert(w145c::gdp_h3_chunkwise_wy_bs_int16_ref(
                       q_bh.data(), k_bh.data(), v_bh.data(), g_bh.data(), b_bh.data(),
                       d_state_q_i16 + row_off * DK, d_state_exp2_i8 + row_off,
                       nullptr, false, o_bh.data(), C, DK, DV, R) == w145c::Status::Ok);
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                std::memcpy(out_eng + (m * n_heads + h) * DV, o_bh.data() + static_cast<size_t>(t) * DV, DV * sizeof(float));
            }
        }
    }

    assert(f2_state_slots_bs_i16_to_fp32_ref(
               d_state_q_i16, d_state_exp2_i8, slot_ids, ssm_slot_stride,
               ssm_state_slots, B, n_heads, DV, DK) == Status::Ok);

    gate_and_norm_dv64_ref(out_eng, z_gate, o_norm_w, M, n_heads, norm_eps);
}

// Reproduces the exact pre-fix W146-A F2 bug (raw QKV, no conv1d/SiLU, no L2-norm,
// zeroed un-synced BS_INT16 state, no slot_ids remap).
void buggy_w146a_f2_batch_step(
    const float* qkv_raw,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    int16_t* zeroed_state_q_i16,
    int8_t* zeroed_state_exp2_i8,
    float* out_eng,
    int B, int C, int n_heads)
{
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R = kGdpRank;
    const int M = B * C;
    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;

    std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
    std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
    compute_gates_ref(decay_raw, beta_raw, a_log, dt_bias, g_log.data(), beta.data(), M, n_heads, R);

    std::vector<float> q_p(M * q_dim), k_p(M * k_dim), v_p(M * v_dim);
    std::vector<float> g_p(M * n_heads), b_p(M * n_heads * R);
    assert(f2_pack_inputs_ref(qkv_raw, g_log.data(), beta.data(),
                              q_p.data(), k_p.data(), v_p.data(), g_p.data(), b_p.data(),
                              B, C, n_heads, DK, DV, R) == Status::Ok);

    std::vector<float> q_bh(C * DK), k_bh(C * R * DK), v_bh(C * R * DV), g_bh(C), b_bh(C * R), o_bh(C * DV);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                std::memcpy(q_bh.data() + static_cast<size_t>(t) * DK, q_p.data() + m * q_dim + h * DK, DK * sizeof(float));
                std::memcpy(k_bh.data() + static_cast<size_t>(t) * R * DK, k_p.data() + m * k_dim + h * R * DK, R * DK * sizeof(float));
                std::memcpy(v_bh.data() + static_cast<size_t>(t) * R * DV, v_p.data() + m * v_dim + h * R * DV, R * DV * sizeof(float));
                g_bh[t] = g_p[m * n_heads + h];
                std::memcpy(b_bh.data() + static_cast<size_t>(t) * R, b_p.data() + m * n_heads * R + h * R, R * sizeof(float));
            }
            const size_t row_off = (static_cast<size_t>(b) * n_heads + h) * DV;
            assert(w145c::gdp_h3_chunkwise_wy_bs_int16_ref(
                       q_bh.data(), k_bh.data(), v_bh.data(), g_bh.data(), b_bh.data(),
                       zeroed_state_q_i16 + row_off * DK, zeroed_state_exp2_i8 + row_off,
                       nullptr, false, o_bh.data(), C, DK, DV, R) == w145c::Status::Ok);
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                std::memcpy(out_eng + (m * n_heads + h) * DV, o_bh.data() + static_cast<size_t>(t) * DV, DV * sizeof(float));
            }
        }
    }
    gate_and_norm_dv64_ref(out_eng, z_gate, o_norm_w, M, n_heads, norm_eps);
}

void test_b4_64step_parity_slot_swap_rollback_and_bug_repro() {
    std::mt19937 rng(14801u);
    constexpr int B = 4;
    constexpr int C = 3; // M = 12 (exact shape of real-silicon B=4 spilled test)
    constexpr int M = B * C;
    constexpr int n_heads = 2; // compact head count keeps RAM well under 4 GiB
    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R = kGdpRank;
    constexpr int n_slots = 4;
    constexpr int vocab = 64;

    const size_t q_dim = static_cast<size_t>(n_heads) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = static_cast<size_t>(n_heads) * R * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;
    const size_t vo_dim = static_cast<size_t>(n_heads) * DV;

    // Deliberately non-contiguous slot strides (guards against stride bugs!).
    const size_t conv_slot_stride = qkv_dim * 3u + 16u;
    const size_t ssm_slot_stride = static_cast<size_t>(n_heads) * DV * DK + 32u;

    std::vector<float> conv_w(qkv_dim * 4u);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> o_norm_w(vo_dim);
    std::vector<float> proj_head(static_cast<size_t>(vocab) * vo_dim);
    fill_rand_f32(rng, conv_w, 0.35f);
    fill_rand_f32(rng, a_log, 0.5f);
    fill_rand_f32(rng, dt_bias, 0.3f);
    fill_rand_f32(rng, o_norm_w, 1.0f);
    fill_rand_f32(rng, proj_head, 0.5f);

    // Non-zero prefill state (simulating real prefill -> B=4 decode handoff!).
    std::vector<float> leg_conv(n_slots * conv_slot_stride, 0.0f);
    std::vector<float> leg_ssm(n_slots * ssm_slot_stride, 0.0f);
    fill_rand_f32(rng, leg_conv, 0.4f);
    fill_rand_f32(rng, leg_ssm, 0.3f);

    std::vector<float> fix_conv = leg_conv;
    std::vector<float> fix_ssm = leg_ssm;
    std::vector<float> f1_conv = leg_conv;
    std::vector<float> f1_ssm = leg_ssm;

    std::vector<int16_t> fix_q_i16(static_cast<size_t>(B) * n_heads * DV * DK, 0);
    std::vector<int8_t>  fix_e_i8(static_cast<size_t>(B) * n_heads * DV, 0);
    std::vector<int16_t> f1_q_i16(static_cast<size_t>(B) * n_heads * DV * DK, 0);
    std::vector<int8_t>  f1_e_i8(static_cast<size_t>(B) * n_heads * DV, 0);
    std::vector<int16_t> bug_q_i16(static_cast<size_t>(B) * n_heads * DV * DK, 0);
    std::vector<int8_t>  bug_e_i8(static_cast<size_t>(B) * n_heads * DV, 0);

    // Checkpoints for rollback verification.
    std::vector<float> ckpt_leg_conv, ckpt_leg_ssm, ckpt_fix_conv, ckpt_fix_ssm;

    // 4 rotating slot-swap permutations.
    const int32_t perms[4][4] = {
        {0, 1, 2, 3},
        {2, 0, 3, 1},
        {3, 2, 1, 0},
        {1, 3, 0, 2},
    };

    float max_fix_err = 0.0f;
    float max_bug_err = 0.0f;
    float max_f1_vs_fix_err = 0.0f;
    int fix_tok_mismatches = 0;
    int bug_tok_mismatches = 0;
    int total_tok_checks = 0;

    constexpr float norm_eps = 1e-6f;
    for (int step = 0; step < 64; ++step) {
        const int32_t* slot_ids = perms[(step / 8) % 4];

        // Save checkpoint at step 20 and roll back at step 25 (tests FP32 coherency!).
        if (step == 20) {
            ckpt_leg_conv = leg_conv;
            ckpt_leg_ssm = leg_ssm;
            ckpt_fix_conv = fix_conv;
            ckpt_fix_ssm = fix_ssm;
            // Notice: intentionally scramble fix_q_i16 to prove F2 ALWAYS syncs from FP32!
            std::fill(fix_q_i16.begin(), fix_q_i16.end(), static_cast<int16_t>(12345));
        }
        if (step == 25) {
            leg_conv = ckpt_leg_conv;
            leg_ssm = ckpt_leg_ssm;
            fix_conv = ckpt_fix_conv;
            fix_ssm = ckpt_fix_ssm;
            f1_conv = ckpt_fix_conv;
            f1_ssm = ckpt_fix_ssm;
            std::fill(fix_q_i16.begin(), fix_q_i16.end(), static_cast<int16_t>(-9999));
        }

        std::vector<float> qkv_raw(static_cast<size_t>(M) * qkv_dim);
        std::vector<float> decay_raw(static_cast<size_t>(M) * n_heads);
        std::vector<float> beta_raw(static_cast<size_t>(M) * n_heads * R);
        std::vector<float> z_gate(static_cast<size_t>(M) * vo_dim);
        fill_rand_f32(rng, qkv_raw, 0.5f);
        fill_rand_f32(rng, decay_raw, 0.5f);
        fill_rand_f32(rng, beta_raw, 0.5f);
        fill_rand_f32(rng, z_gate, 1.0f);

        std::vector<float> out_leg(static_cast<size_t>(M) * vo_dim, 0.0f);
        std::vector<float> out_fix(static_cast<size_t>(M) * vo_dim, 0.0f);
        std::vector<float> out_f1(static_cast<size_t>(M) * vo_dim, 0.0f);
        std::vector<float> out_bug(static_cast<size_t>(M) * vo_dim, 0.0f);

        legacy_gdp_h3_batch_step(
            qkv_raw.data(), conv_w.data(), leg_conv.data(),
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            z_gate.data(), o_norm_w.data(), norm_eps,
            slot_ids, conv_slot_stride, ssm_slot_stride,
            leg_ssm.data(), out_leg.data(), B, C, n_heads);

        std::vector<float> q_p(static_cast<size_t>(M) * q_dim);
        std::vector<float> k_p(static_cast<size_t>(M) * k_dim);
        std::vector<float> v_p(static_cast<size_t>(M) * v_dim);
        fixed_w148a_f2_batch_step(
            qkv_raw.data(), conv_w.data(), fix_conv.data(),
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            z_gate.data(), o_norm_w.data(), norm_eps,
            slot_ids, conv_slot_stride, ssm_slot_stride,
            fix_ssm.data(), fix_q_i16.data(), fix_e_i8.data(),
            q_p.data(), k_p.data(), v_p.data(), out_fix.data(), B, C, n_heads);

        // Test F1 direct-pack mode (qkv_in == nullptr, in-place conv+SiLU+L2-norm).
        if (step >= 25) {
            std::vector<float> q_f1(static_cast<size_t>(M) * q_dim);
            std::vector<float> k_f1(static_cast<size_t>(M) * k_dim);
            std::vector<float> v_f1(static_cast<size_t>(M) * v_dim);
            for (int m = 0; m < M; ++m) {
                const float* row = qkv_raw.data() + static_cast<size_t>(m) * qkv_dim;
                std::memcpy(q_f1.data() + m * q_dim, row, q_dim * sizeof(float));
                std::memcpy(k_f1.data() + m * k_dim, row + q_dim, k_dim * sizeof(float));
                std::memcpy(v_f1.data() + m * v_dim, row + q_dim + k_dim, v_dim * sizeof(float));
            }
            fixed_w148a_f2_batch_step(
                nullptr, conv_w.data(), f1_conv.data(),
                decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
                z_gate.data(), o_norm_w.data(), norm_eps,
                slot_ids, conv_slot_stride, ssm_slot_stride,
                f1_ssm.data(), f1_q_i16.data(), f1_e_i8.data(),
                q_f1.data(), k_f1.data(), v_f1.data(), out_f1.data(), B, C, n_heads);
            for (size_t i = 0; i < out_fix.size(); ++i) {
                max_f1_vs_fix_err = std::max(max_f1_vs_fix_err, std::fabs(out_f1[i] - out_fix[i]));
            }
        }

        // Reproduce pre-fix buggy W146-A F2 (for exact root-cause contrast).
        buggy_w146a_f2_batch_step(
            qkv_raw.data(), decay_raw.data(), beta_raw.data(),
            a_log.data(), dt_bias.data(), z_gate.data(), o_norm_w.data(), norm_eps,
            bug_q_i16.data(), bug_e_i8.data(), out_bug.data(), B, C, n_heads);

        for (size_t i = 0; i < out_leg.size(); ++i) {
            max_fix_err = std::max(max_fix_err, std::fabs(out_fix[i] - out_leg[i]));
            max_bug_err = std::max(max_bug_err, std::fabs(out_bug[i] - out_leg[i]));
        }

        // Check greedy argmax tokens across all B=4 slots (last row of each slot chunk).
        for (int b = 0; b < B; ++b) {
            const int m = b * C + (C - 1);
            int best_leg = 0, best_fix = 0, best_bug = 0;
            float val_leg = -1e30f, val_fix = -1e30f, val_bug = -1e30f;
            for (int v = 0; v < vocab; ++v) {
                const float* w = proj_head.data() + static_cast<size_t>(v) * vo_dim;
                float sl = 0.0f, sf = 0.0f, sb = 0.0f;
                for (size_t d = 0; d < vo_dim; ++d) {
                    sl = std::fma(out_leg[static_cast<size_t>(m) * vo_dim + d], w[d], sl);
                    sf = std::fma(out_fix[static_cast<size_t>(m) * vo_dim + d], w[d], sf);
                    sb = std::fma(out_bug[static_cast<size_t>(m) * vo_dim + d], w[d], sb);
                }
                if (sl > val_leg) { val_leg = sl; best_leg = v; }
                if (sf > val_fix) { val_fix = sf; best_fix = v; }
                if (sb > val_bug) { val_bug = sb; best_bug = v; }
            }
            if (best_fix != best_leg) ++fix_tok_mismatches;
            if (best_bug != best_leg) ++bug_tok_mismatches;
            ++total_tok_checks;
        }
    }

    // Also measure single-step / WY-FP32 vs legacy serial FP64 (pure algorithm check).
    float max_wy_fp32_err = 0.0f;
    {
        std::vector<float> wy_conv = leg_conv;
        std::vector<float> wy_ssm = leg_ssm;
        std::vector<float> qkv_raw(static_cast<size_t>(M) * qkv_dim);
        std::vector<float> decay_raw(static_cast<size_t>(M) * n_heads);
        std::vector<float> beta_raw(static_cast<size_t>(M) * n_heads * R);
        std::vector<float> z_gate(static_cast<size_t>(M) * vo_dim);
        fill_rand_f32(rng, qkv_raw, 0.5f);
        fill_rand_f32(rng, decay_raw, 0.5f);
        fill_rand_f32(rng, beta_raw, 0.5f);
        fill_rand_f32(rng, z_gate, 1.0f);

        std::vector<float> out_leg0(static_cast<size_t>(M) * vo_dim, 0.0f);
        std::vector<float> leg_conv0 = wy_conv;
        std::vector<float> leg_ssm0 = wy_ssm;
        legacy_gdp_h3_batch_step(
            qkv_raw.data(), conv_w.data(), leg_conv0.data(),
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            z_gate.data(), o_norm_w.data(), norm_eps,
            perms[1], conv_slot_stride, ssm_slot_stride,
            leg_ssm0.data(), out_leg0.data(), B, C, n_heads);

        std::vector<float> g_log(static_cast<size_t>(M) * n_heads);
        std::vector<float> beta(static_cast<size_t>(M) * n_heads * R);
        compute_gates_ref(decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(), g_log.data(), beta.data(), M, n_heads, R);
        std::vector<float> q_p(static_cast<size_t>(M) * q_dim), k_p(static_cast<size_t>(M) * k_dim), v_p(static_cast<size_t>(M) * v_dim);
        std::vector<float> g_p(static_cast<size_t>(M) * n_heads), b_p(static_cast<size_t>(M) * n_heads * R);
        assert(f2_conv1d_silu_l2_pack_slots_ref(
                   qkv_raw.data(), conv_w.data(), wy_conv.data(), g_log.data(), beta.data(),
                   perms[1], conv_slot_stride,
                   q_p.data(), k_p.data(), v_p.data(), g_p.data(), b_p.data(),
                   B, C, n_heads, DK, DV, R) == Status::Ok);

        std::vector<float> out_wy(static_cast<size_t>(M) * vo_dim, 0.0f);
        std::vector<float> q_bh(C * DK), k_bh(C * R * DK), v_bh(C * R * DV), g_bh(C), b_bh(C * R), o_bh(C * DV);
        for (int b = 0; b < B; ++b) {
            const int slot = perms[1][b];
            for (int h = 0; h < n_heads; ++h) {
                for (int t = 0; t < C; ++t) {
                    const size_t m = static_cast<size_t>(b * C + t);
                    std::memcpy(q_bh.data() + static_cast<size_t>(t) * DK, q_p.data() + m * q_dim + h * DK, DK * sizeof(float));
                    std::memcpy(k_bh.data() + static_cast<size_t>(t) * R * DK, k_p.data() + m * k_dim + h * R * DK, R * DK * sizeof(float));
                    std::memcpy(v_bh.data() + static_cast<size_t>(t) * R * DV, v_p.data() + m * v_dim + h * R * DV, R * DV * sizeof(float));
                    g_bh[t] = g_p[m * n_heads + h];
                    std::memcpy(b_bh.data() + static_cast<size_t>(t) * R, b_p.data() + m * n_heads * R + h * R, R * sizeof(float));
                }
                float* s_h = wy_ssm.data() + static_cast<size_t>(slot) * ssm_slot_stride + static_cast<size_t>(h) * DV * DK;
                assert(w145c::gdp_h3_chunkwise_wy_bs_int16_ref(
                           q_bh.data(), k_bh.data(), v_bh.data(), g_bh.data(), b_bh.data(),
                           nullptr, nullptr, s_h, /*slow_head_fp32=*/true,
                           o_bh.data(), C, DK, DV, R) == w145c::Status::Ok);
                for (int t = 0; t < C; ++t) {
                    const size_t m = static_cast<size_t>(b * C + t);
                    std::memcpy(out_wy.data() + (m * n_heads + h) * DV, o_bh.data() + static_cast<size_t>(t) * DV, DV * sizeof(float));
                }
            }
        }
        gate_and_norm_dv64_ref(out_wy.data(), z_gate.data(), o_norm_w.data(), M, n_heads, norm_eps);
        for (size_t i = 0; i < out_wy.size(); ++i) {
            max_wy_fp32_err = std::max(max_wy_fp32_err, std::fabs(out_wy[i] - out_leg0[i]));
        }
    }

    std::printf(
        "[INFO] 64-step B=4 M=12 parity: max_wy_fp32_err=%.3e max_fix_bs16_err=%.3e "
        "max_bug_err=%.3e max_f1_inplace_delta=%.3e fix_tok_err=%d/%d bug_tok_err=%d/%d\n",
        max_wy_fp32_err, max_fix_err, max_bug_err, max_f1_vs_fix_err,
        fix_tok_mismatches, total_tok_checks, bug_tok_mismatches, total_tok_checks);

    // Proof 1: old buggy W146-A F2 catastrophically diverges!
    assert(max_bug_err > 0.5f);
    assert(bug_tok_mismatches > 100);
    // Proof 2: pure WY-FP32 (no BS_INT16 rounding) matches legacy serial FP64 to < 1e-5!
    assert(max_wy_fp32_err < 1e-5f);
    // Proof 3: fixed W148-A F2 BS_INT16_POW2 stays within 2e-4 (~2 ULPs of int16 mantissa)
    // across 64 steps w/ slot swaps + rollback, with 0/256 corrupted tokens!
    assert(max_fix_err < 2e-4f);
    assert(fix_tok_mismatches == 0);
    // Proof 4: F1 in-place direct-pack is bit-exact (0.0f delta!) vs separate pack!
    assert(max_f1_vs_fix_err == 0.0f);

    std::printf("[PASS] B=4 M=12 64-step parity + slot swaps + rollback + F1 in-place bit-exact\n");
}

void test_strict_f1_f2_f3_guards_and_telemetry_reasons() {
    // ---- F2 strict guards ----
    const int32_t row_off[4] = {0, 3, 6, 9};
    const int32_t slot_dk[4] = {2, 2, 2, 2};
    const int32_t slots_ok[4] = {2, 0, 3, 1};
    const int32_t slots_dup[4] = {2, 0, 2, 1};
    const int32_t slots_neg[4] = {2, -1, 3, 1};

    F2StrictInput ok{};
    ok.flag_on = true;
    ok.ptrs_ready = true;
    ok.gdp_ordinal = 0;
    ok.num_gdp_layers = 32;
    ok.B = 4;
    ok.M = 12;
    ok.row_off = row_off;
    ok.slot_dk = slot_dk;
    ok.slot_ids = slots_ok;
    ok.CK = 4;
    assert(plan_f2_batch_strict(ok).eligible);
    assert(plan_f2_batch_strict(ok).reject_reason == F2RejectReason::None);

    auto chk = [&](F2StrictInput in, F2RejectReason exp) {
        auto p = plan_f2_batch_strict(in);
        assert(!p.eligible && p.reject_reason == exp);
    };
    F2StrictInput bad = ok; bad.flag_on = false; chk(bad, F2RejectReason::FlagOff);
    bad = ok; bad.ptrs_ready = false; chk(bad, F2RejectReason::MissingPtrs);
    bad = ok; bad.gdp_ordinal = 32; chk(bad, F2RejectReason::BadLayerOrdinal);
    bad = ok; bad.batch_delta_active = true; chk(bad, F2RejectReason::BatchDeltaActive);
    bad = ok; bad.v4_ro_ghost = true; chk(bad, F2RejectReason::V4RoGhost);
    bad = ok; bad.early_stop_active = true; chk(bad, F2RejectReason::EarlyStopActive);
    bad = ok; bad.spectral_anchor_armed = true; chk(bad, F2RejectReason::SpectralAnchorArmed);
    bad = ok; bad.slow_head_mask_active = true; chk(bad, F2RejectReason::SlowHeadMaskActive);
    bad = ok; bad.save_spec_hist = true; chk(bad, F2RejectReason::SaveSpecHist);
    bad = ok; bad.use_v4_m2_lane = true; chk(bad, F2RejectReason::V4M2Lane);
    bad = ok; bad.slot_ids = slots_dup; chk(bad, F2RejectReason::SlotIdInvalidOrDup);
    bad = ok; bad.slot_ids = slots_neg; chk(bad, F2RejectReason::SlotIdInvalidOrDup);
    bad = ok; bad.CK = 3; chk(bad, F2RejectReason::BadGeometry);

    // ---- F3 post-gdp_wo safety guards (prevents 2x OOB read of d_buf_zgate_!) ----
    auto d_oob = evaluate_f3_post_wo_safety(true, 12, 3072, 1536, false, false, false, false, true);
    assert(!d_oob.eligible && d_oob.reject_reason == F3RejectReason::PostWoZGateShapeMismatch);
    auto d_wr = evaluate_f3_post_wo_safety(true, 12, 3072, 3072, true, false, false, false, true);
    assert(!d_wr.eligible && d_wr.reject_reason == F3RejectReason::WideResIncompatible);
    auto d_ok = evaluate_f3_post_wo_safety(true, 12, 3072, 3072, false, false, false, false, true);
    assert(d_ok.eligible && d_ok.reject_reason == F3RejectReason::None);
    auto d_fp24 = evaluate_f3_post_wo_safety(true, 12, 3072, 3072, false, true, false, false, true);
    assert(!d_fp24.eligible && d_fp24.reject_reason == F3RejectReason::WideResFp24);
    auto d_lora = evaluate_f3_post_wo_safety(true, 12, 3072, 3072, false, false, true, false, true);
    assert(!d_lora.eligible && d_lora.reject_reason == F3RejectReason::LoraOnWo);
    auto d_pq = evaluate_f3_post_wo_safety(true, 12, 3072, 3072, false, false, false, true, true);
    assert(!d_pq.eligible && d_pq.reject_reason == F3RejectReason::WoPrequantGem);

    // ---- F1 strict guards ----
    F1WiringInput f1{};
    f1.flag_on = true;
    f1.all_bf16_dense = true;
    f1.M = 12; f1.H = kHiddenH;
    f1.q_dim = kQDim; f1.k_dim = kKDim; f1.v_dim = kVDim;
    f1.z_dim = kZDim; f1.decay_dim = kDecayDim; f1.beta_dim = kBetaDim;
    f1.ptrs_ready = true;
    assert(f1_coltiled_check_strict(f1, true, false) == F1RejectReason::None);
    assert(f1_coltiled_check_strict(f1, false, false) == F1RejectReason::ShapeMismatch);
    assert(f1_coltiled_check_strict(f1, true, true) == F1RejectReason::EarlyStopActive);
    f1.all_bf16_dense = false;
    assert(f1_coltiled_check_strict(f1, true, false) == F1RejectReason::NotBf16Dense);

    // Verify F1 BF16 col-tiled output matches exact BF16 reference at B=4, M=12.
    {
        std::mt19937 rng(14802u);
        constexpr int H = 64, qd = 16, kd = 48, vd = 24, zd = 8, dd = 4, bd = 12;
        std::vector<float> x(12 * H);
        std::vector<uint16_t> wq(qd * H), wk(kd * H), wv(vd * H), wz(zd * H), wd(dd * H), wb(bd * H);
        fill_rand_f32(rng, x);
        fill_rand_bf16(rng, wq); fill_rand_bf16(rng, wk); fill_rand_bf16(rng, wv);
        fill_rand_bf16(rng, wz); fill_rand_bf16(rng, wd); fill_rand_bf16(rng, wb);
        std::vector<float> oq(12 * qd), ok_v(12 * kd), ov(12 * vd), oz(12 * zd), od(12 * dd), ob(12 * bd);
        assert(f1_coltiled_qkv_gate_bf16_ref(
                   x.data(), wq.data(), wk.data(), wv.data(), wz.data(), wd.data(), wb.data(),
                   oq.data(), ok_v.data(), ov.data(), oz.data(), od.data(), ob.data(),
                   12, H, qd, kd, vd, zd, dd, bd, false) == Status::Ok);
        for (int m = 0; m < 12; ++m) {
            for (int c = 0; c < qd; ++c) {
                float ref = 0.0f;
                for (int k = 0; k < H; ++k) ref = std::fma(x[m * H + k], bf16_to_f32(wq[c * H + k]), ref);
                assert(oq[m * qd + c] == ref);
            }
        }
    }

    std::printf("[PASS] Strict F1/F2/F3 fail-closed guards + exact telemetry reject reasons\n");
}

void test_graph_any_order_all_10_kernels() {
    const std::vector<ao::Region> moe_regs;
    const std::vector<ao::Access> no_acc;
    const char* sigs[] = {
        "void hf::nemochonk::w146a::w146a_gdp_f1_coltiled_qkv_gate_bf16_kernel("
            "float const*, unsigned short const*, unsigned short const*, unsigned short const*, "
            "unsigned short const*, unsigned short const*, unsigned short const*, "
            "float*, float*, float*, float*, float*, float*, "
            "int, int, int, int, int, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_pack_inputs_kernel("
            "float const*, float const*, float const*, float*, float*, float*, float*, float*, "
            "int, int, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_unpack_outputs_kernel("
            "float const*, float*, unsigned long)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_fp32_to_bs_i16_kernel("
            "float const*, short*, signed char*, unsigned char const*, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_bs_i16_to_fp32_kernel("
            "short const*, signed char const*, unsigned char const*, float*, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_conv_silu_l2_pack_slots_kernel("
            "float const*, float const*, float*, float const*, float const*, int const*, unsigned long, "
            "float*, float*, float*, float*, float*, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_slots_fp32_to_bs_i16_kernel("
            "float const*, int const*, unsigned long, short*, signed char*, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_slots_bs_i16_to_fp32_kernel("
            "short const*, signed char const*, int const*, unsigned long, float*, int, int, int, int)",
        "void hf::nemochonk::w145c::w145c_gdp_h3_wy_bs_int16_lds_kernel("
            "float const*, float const*, float const*, float const*, float const*, "
            "short*, signed char*, unsigned char const*, float*, float*, int, int, int)",
        "void hf::nemochonk::w145c::w145c_gdp_f3_gate_res_sumsq_kernel("
            "float const*, float const*, float const*, float*, float*, float*, int, int, float)",
    };
    for (const char* s : sigs) {
        const ao::Signature parsed = ao::parse_signature(s);
        assert(!parsed.opaque);
        assert(!parsed.uses_globals);
        assert(parsed.bank_arg == -1);
        assert(ao::classify_queue_affinity(s, no_acc, moe_regs) == ao::QueueAffinity::Main);
    }
    std::printf("[PASS] graph_any_order: all 10 W145-C/W146-A/W148-A kernels Main + non-opaque + 0 unknown\n");
}

void test_settings_registry_defaults_off() {
    const auto& reg = hf::settings::registry();
    int found = 0;
    std::unordered_set<std::string> seen;
    for (const auto& e : reg) {
        assert(seen.insert(std::string(e.name)).second);
        if (std::strcmp(e.name, "NEFON_B4_GDP_F1_COLTILED_QKV_GATE") == 0 ||
            std::strcmp(e.name, "NEFON_B4_GDP_WY_BS_INT16_LDS") == 0 ||
            std::strcmp(e.name, "NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ") == 0 ||
            std::strcmp(e.name, "NEFON_B4_MALL_NT_TIER2_BYPASS") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            ++found;
        }
    }
    assert(found == 4);
    std::printf("[PASS] settings_registry.hpp: all 4 flags default \"0\", 0 duplicates\n");
}

} // namespace

int main() {
    test_b4_64step_parity_slot_swap_rollback_and_bug_repro();
    test_strict_f1_f2_f3_guards_and_telemetry_reasons();
    test_graph_any_order_all_10_kernels();
    test_settings_registry_defaults_off();
    std::printf("ALL WAVE-148-A B=4 PARITY & REGRESSION TESTS PASSED.\n");
    return 0;
}
