// Wave-82 P0: --macro-rescue-fixes train/serve parity for the V4 3x2 rtr_ro macro pass (bank_p2).
//
// CPU-only (0% GPU, no HIP/CUDA SDK). Reference: nemochonk-lab/nemochonk_torch/trueloop_v4_nested.py
// ReentryBankAdapter::{effective_eta, prepare_reentry, combine_step} (is_micro=false) and
// scripts/train_trueloop_v4_nested_g4.py::_resolve_macro_rescue_overrides (--macro-rescue-fixes sets
// macro_no_combine_anchor / macro_decouple_reentry_gate / macro_fix_eta_clamp = True, beta_p2=0.35).
//
// Proves:
//   (1) Strict config_json metadata parsing of the 3 rescue keys (both loaders; BF16 + F32 banks;
//       absent / malformed / partial keys fail closed to legacy=false). Step-232 == 0 behavior change.
//   (2) prefold eta: rescue == clamp(base*(0.25+1.50*sig),0,1.5); legacy == clamp(base*(2*sig),0,1) bit-exact.
//   (3) prepare_reentry / combine_step CPU refs == literal PyTorch equation transcription, bit-for-bit,
//       for rescue in {false,true} x beta_anchor in {0.0,0.35} x M in {1,2,4,8} x row_mask in {none,mixed}.
//   (4) rescue=false refs are bit-identical to the pre-patch (Wave-77) formulas; rescue=true differs (non-vacuous).
//   (5) Host-derived kernel scalars (combine_anchor / erase_gate / wr_gate) for all 8 flag combinations.
//   (6) Kernel-equation simulation of the HIP reentry s2/s3 + combine s1/s2/s3 stages (grid.x = M, M-agnostic)
//       with those scalars matches the CPU refs within FP24 tolerance for both modes.

#include "nemochonk_v4_nested_adapter.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace vn = hf::nemochonk::v4_nested;
using vn::kCondDim;
using vn::kDim;
using vn::kFlatDim;
using vn::kMacroHid;
using vn::kMacroRank;
using vn::kMicroHid;
using vn::kNumStreams;

int g_checks = 0;
#define CHECK(expr)                                                                  \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(expr)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (false)

static float sigmoid_f32(float x) noexcept { return vn::detail::sigmoid_f32(x); }
static float silu_f32(float x) noexcept { return vn::detail::silu_f32(x); }

static void fill_rand(std::mt19937& rng, std::vector<float>& v, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

// Deterministic, BF16-exact values: low 16 mantissa bits are zero, so an F32 and a BF16 export of
// the same bank load to bit-identical host f32 tensors (mirrors export_safetensors(dtype=...)).
static float bf16_exact(std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    const float x = dist(rng);
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>(bits & 0xFFFF0000u);
}

static void fill_bf16_exact(std::mt19937& rng, std::vector<float>& v, float scale) {
    for (float& x : v) x = bf16_exact(rng, scale);
}

// ---------------------------------------------------------------------------
// Synthetic bank (same construction as test_w77_v4_3x2_rtr_ro_rwf_cpu.cpp, BF16-exact values).
// ---------------------------------------------------------------------------
static vn::V4MacroBankHost make_synthetic_macro_bank(uint32_t seed, float beta_anchor, const char* prefix) {
    std::mt19937 rng(seed);
    vn::V4MacroBankHost b;
    b.prefix = prefix;
    b.beta_anchor = beta_anchor;
    b.alpha_step = 1.0f;
    b.loop_gate = 0.42f;
    b.g_tanh = std::tanh(b.loop_gate);
    b.abs_g_tanh = std::fabs(b.g_tanh);
    for (float& x : b.cross_stream) x = bf16_exact(rng, 0.08f);

    b.c_mlp0_w.resize(vn::kCondMidDim * vn::kCondRawDim); fill_bf16_exact(rng, b.c_mlp0_w, 0.2f);
    b.c_mlp0_b.resize(vn::kCondMidDim);                     fill_bf16_exact(rng, b.c_mlp0_b, 0.1f);
    b.c_mlp2_w.resize(kCondDim * vn::kCondMidDim);          fill_bf16_exact(rng, b.c_mlp2_w, 0.2f);
    b.c_mlp2_b.resize(kCondDim);                            fill_bf16_exact(rng, b.c_mlp2_b, 0.1f);
    b.film_w.resize(2 * kDim * kCondDim);                   fill_bf16_exact(rng, b.film_w, 0.05f);
    b.film_b.resize(2 * kDim);                              fill_bf16_exact(rng, b.film_b, 0.02f);
    b.eta_w.resize(kCondDim);                               fill_bf16_exact(rng, b.eta_w, 0.15f);
    b.eta_b.resize(1);                                      b.eta_b[0] = 0.25f;

    b.erase0_w_full.resize(size_t(kMacroHid) * (kFlatDim + kCondDim)); fill_bf16_exact(rng, b.erase0_w_full, 0.015f);
    b.erase0_b_raw.resize(kMacroHid);                                  fill_bf16_exact(rng, b.erase0_b_raw, 0.05f);
    b.erase2_w.resize(size_t(kFlatDim) * kMacroHid);                   fill_bf16_exact(rng, b.erase2_w, 0.02f);
    b.erase2_b.resize(kFlatDim);                                       fill_bf16_exact(rng, b.erase2_b, 0.05f);
    b.reentry_down_w_full.resize(size_t(kMacroRank) * (kFlatDim + kCondDim)); fill_bf16_exact(rng, b.reentry_down_w_full, 0.015f);
    b.reentry_up_w.resize(size_t(kFlatDim) * kMacroRank);              fill_bf16_exact(rng, b.reentry_up_w, 0.02f);
    b.delta_down_w.resize(size_t(kMacroRank) * kFlatDim);              fill_bf16_exact(rng, b.delta_down_w, 0.015f);
    b.delta_up_w.resize(size_t(kFlatDim) * kMacroRank);                fill_bf16_exact(rng, b.delta_up_w, 0.02f);
    b.tok0_w_full.resize(size_t(kMicroHid) * (2 * kFlatDim + kCondDim)); fill_bf16_exact(rng, b.tok0_w_full, 0.01f);
    b.tok0_b_raw.resize(kMicroHid);                                    fill_bf16_exact(rng, b.tok0_b_raw, 0.05f);
    b.tok2_w.resize(size_t(kFlatDim) * kMicroHid);                     fill_bf16_exact(rng, b.tok2_w, 0.02f);
    b.tok2_b.resize(kFlatDim);                                         fill_bf16_exact(rng, b.tok2_b, 0.05f);

    b.erase0_w.resize(size_t(kMacroHid) * kFlatDim);
    for (int i = 0; i < kMacroHid; ++i)
        std::memcpy(b.erase0_w.data() + size_t(i) * kFlatDim,
                    b.erase0_w_full.data() + size_t(i) * (kFlatDim + kCondDim), size_t(kFlatDim) * sizeof(float));
    b.reentry_down_w.resize(size_t(kMacroRank) * kFlatDim);
    for (int i = 0; i < kMacroRank; ++i)
        std::memcpy(b.reentry_down_w.data() + size_t(i) * kFlatDim,
                    b.reentry_down_w_full.data() + size_t(i) * (kFlatDim + kCondDim), size_t(kFlatDim) * sizeof(float));
    b.tok0_w.resize(size_t(kMicroHid) * (2 * kFlatDim));
    for (int i = 0; i < kMicroHid; ++i)
        std::memcpy(b.tok0_w.data() + size_t(i) * (2 * kFlatDim),
                    b.tok0_w_full.data() + size_t(i) * (2 * kFlatDim + kCondDim), size_t(2 * kFlatDim) * sizeof(float));
    b.loaded = true;
    return b;
}

static void set_rescue(vn::V4MacroBankHost& b, bool no_anchor, bool decouple, bool fix_eta) {
    b.no_combine_anchor = no_anchor;
    b.decouple_reentry_gate = decouple;
    b.fix_eta_clamp = fix_eta;
}

// ---------------------------------------------------------------------------
// (3) Literal PyTorch equation transcription (trueloop_v4_nested.py L1783-L1910).
// Uses the header's primitive helpers (rms_norm / clip_rld / silu / sigmoid) so that only the
// EQUATION STRUCTURE differs from the C++ path: branch selection, gate constants, anchor add, eta.
// ---------------------------------------------------------------------------
struct PyFlags {
    bool fix_eta_clamp = false;
    bool decouple_reentry_gate = false;
    bool no_combine_anchor = false;
};

// effective_eta(pass_r, cond, oscillation_ratio=None): r=2 has prev_delta_norm=None -> osc=None.
static float py_effective_eta(const vn::V4MacroBankHost& b, const std::array<float, kCondDim>& cond,
                              int pass_r, const PyFlags& f) {
    const float base_eta = (pass_r <= 2) ? 1.0f : std::min(1.0f, 2.0f / float(pass_r + 1));
    float ea = b.eta_b[0];
    for (int k = 0; k < kCondDim; ++k) ea += b.eta_w[size_t(k)] * cond[size_t(k)];
    const float s = sigmoid_f32(ea);
    float eta;
    if (f.fix_eta_clamp) {
        const float mod = 0.25f + 1.50f * s;
        eta = std::clamp(base_eta * mod, 0.0f, 1.5f);
    } else {
        const float mod = 2.0f * s;
        eta = std::clamp(base_eta * mod, 0.0f, 1.0f);
    }
    return eta;
}

// prepare_reentry(s_cur, x_entry, pass_r, prev_delta=None). bank_p2 has deltaloop_erasure=0.0 and
// r=2 has prev_delta=None, so deltaloop_erase_overlap is a no-op in both branches.
static void py_prepare_reentry(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, int M,
                               const float* s_cur, const float* x_entry, float* s_in_out,
                               const uint8_t* row_mask, const PyFlags& f) {
    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim), wr_raw(kFlatDim);
    float er_h[kMacroHid], rd_h[kMacroRank];
    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + size_t(m) * kFlatDim;
        const float* xe = x_entry + size_t(m) * kFlatDim;
        float* out = s_in_out + size_t(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) {  // serving-only Stage-1.5 halt: identity
            std::memcpy(out, sc, size_t(kFlatDim) * sizeof(float));
            continue;
        }
        // Contraction anchor
        for (int i = 0; i < kFlatDim; ++i)
            s_base[size_t(i)] = (b.beta_anchor > 0.0f)
                ? ((1.0f - b.beta_anchor) * sc[i] + b.beta_anchor * xe[i]) : sc[i];
        vn::detail::rms_norm_streams_cpu(sc, cur_n.data());
        // erase_net(cur_norm || cond) and reentry_down(cur_norm || cond), cond folded into biases
        for (int r = 0; r < kMacroHid; ++r) {
            double acc = double(c.erase0_b_folded[size_t(r)]);
            const float* row = b.erase0_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(cur_n[size_t(col)]);
            er_h[r] = silu_f32(float(acc));
        }
        for (int r = 0; r < kMacroRank; ++r) {
            double acc = double(c.reentry_down_b_folded[size_t(r)]);
            const float* row = b.reentry_down_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(cur_n[size_t(col)]);
            rd_h[r] = silu_f32(float(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = b.reentry_up_w.data() + size_t(i) * kMacroRank;
            for (int r = 0; r < kMacroRank; ++r) acc += up_row[r] * rd_h[r];
            wr_raw[size_t(i)] = acc;
        }
        float beta_e_gate;
        if (f.decouple_reentry_gate) {
            beta_e_gate = 0.25f;                       // beta_e = sigmoid(erase) * 0.25
            std::memcpy(wr.data(), wr_raw.data(), size_t(kFlatDim) * sizeof(float));
            vn::detail::clip_rld_streams_cpu(wr.data(), s_base.data());  // wr = clip_rld(wr_raw, s_base)
        } else {
            const float g_gate = std::tanh(b.loop_gate);
            beta_e_gate = std::fabs(g_gate);           // beta_e = sigmoid(erase) * |g|
            std::memcpy(wr.data(), wr_raw.data(), size_t(kFlatDim) * sizeof(float));
            vn::detail::clip_rld_streams_cpu(wr.data(), s_base.data());
            for (int i = 0; i < kFlatDim; ++i) wr[size_t(i)] = wr[size_t(i)] * g_gate;  // * g_gate
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = b.erase2_b[size_t(i)];
            const float* e_row = b.erase2_w.data() + size_t(i) * kMacroHid;
            for (int r = 0; r < kMacroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = sigmoid_f32(acc) * beta_e_gate;
            out[i] = (1.0f - beta_e) * s_base[size_t(i)] + wr[size_t(i)];  // out = (1-beta_e)*s_base + wr
        }
    }
}

// combine_step(s_prev, s_cand, x_entry, pass_r, prev_delta=None, oscillation_ratio=None)
static void py_combine_step(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, int M,
                            const float* s_prev, const float* s_cand, const float* x_entry,
                            float* s_next_out, const uint8_t* row_mask, const PyFlags& f) {
    const float eta = py_effective_eta(b, c.cond, c.pass_r, f);
    const float g_outer = std::tanh(b.loop_gate);
    const float step_scale = b.alpha_step * eta * g_outer;
    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMacroRank], t_h[kMicroHid];
    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + size_t(m) * kFlatDim;
        const float* sc = s_cand + size_t(m) * kFlatDim;
        const float* xe = x_entry + size_t(m) * kFlatDim;
        float* out = s_next_out + size_t(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) {
            std::memcpy(out, sp, size_t(kFlatDim) * sizeof(float));
            continue;
        }
        for (int i = 0; i < kFlatDim; ++i) d_raw[size_t(i)] = sc[i] - sp[i];  // delta_raw = sc - sp
        vn::detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        vn::detail::rms_norm_streams_cpu(sp, sp_norm.data());
        vn::detail::rms_norm_streams_cpu(xe, xa_norm.data());
        for (int r = 0; r < kMacroRank; ++r) {
            double acc = 0.0;
            const float* row = b.delta_down_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(d_norm[size_t(col)]);
            d_h[r] = silu_f32(float(acc));
        }
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(c.tok0_b_folded[size_t(r)]);
            const float* row = b.tok0_w.data() + size_t(r) * (2 * kFlatDim);
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(sp_norm[size_t(col)]);
                acc += double(row[kFlatDim + col]) * double(xa_norm[size_t(col)]);
            }
            t_h[r] = silu_f32(float(acc));
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = size_t(s) * kDim + size_t(d);
                float h = d_raw[idx];  // delta_coupled = delta + einsum(m, delta)
                for (int k = 0; k < kNumStreams; ++k)
                    h += b.cross_stream[size_t(s * kNumStreams + k)] * d_raw[size_t(k) * kDim + size_t(d)];
                float du = 0.0f;
                const float* du_row = b.delta_up_w.data() + idx * kMacroRank;
                for (int r = 0; r < kMacroRank; ++r) du += du_row[r] * d_h[r];
                float delta_mod = h * (1.0f + c.film_gamma[size_t(d)]) + c.film_beta[size_t(d)] * sp_norm[idx];
                delta_mod = delta_mod + du;
                if (b.beta_anchor > 0.0f && !f.no_combine_anchor) {   // <-- macro_no_combine_anchor
                    const float anchor = b.beta_anchor * (xe[idx] - sp[idx]);  // separate tensor op in Python too
                    delta_mod = delta_mod + anchor;
                }
                z[idx] = delta_mod;
            }
        }
        vn::detail::clip_rld_streams_cpu(z.data(), sp);  // delta_clipped
        for (int i = 0; i < kFlatDim; ++i) {
            float ta = b.tok2_b[size_t(i)];
            const float* t2_row = b.tok2_w.data() + size_t(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * t_h[r];
            const float g_tok = sigmoid_f32(ta);
            out[i] = sp[i] + step_scale * g_tok * z[size_t(i)];
        }
    }
}

// ---------------------------------------------------------------------------
// (4) Pre-patch (Wave-77) formulas, copied verbatim from e5d69c6 for the backward-compat anchor.
// ---------------------------------------------------------------------------
static void legacy_prepare(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, int M,
                           const float* s_cur, const float* x_entry, float* s_in_out, const uint8_t* row_mask) {
    // Identical to py_prepare_reentry(legacy) except the gate constants are read straight from the bank.
    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim);
    float er_h[kMacroHid], rd_h[kMacroRank];
    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + size_t(m) * kFlatDim;
        const float* xe = x_entry + size_t(m) * kFlatDim;
        float* out = s_in_out + size_t(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) { std::memcpy(out, sc, size_t(kFlatDim) * sizeof(float)); continue; }
        for (int i = 0; i < kFlatDim; ++i)
            s_base[size_t(i)] = (b.beta_anchor > 0.0f) ? ((1.0f - b.beta_anchor) * sc[i] + b.beta_anchor * xe[i]) : sc[i];
        vn::detail::rms_norm_streams_cpu(sc, cur_n.data());
        for (int r = 0; r < kMacroHid; ++r) {
            double acc = double(c.erase0_b_folded[size_t(r)]);
            const float* row = b.erase0_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(cur_n[size_t(col)]);
            er_h[r] = silu_f32(float(acc));
        }
        for (int r = 0; r < kMacroRank; ++r) {
            double acc = double(c.reentry_down_b_folded[size_t(r)]);
            const float* row = b.reentry_down_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(cur_n[size_t(col)]);
            rd_h[r] = silu_f32(float(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = b.reentry_up_w.data() + size_t(i) * kMacroRank;
            for (int r = 0; r < kMacroRank; ++r) acc += up_row[r] * rd_h[r];
            wr[size_t(i)] = acc;
        }
        vn::detail::clip_rld_streams_cpu(wr.data(), s_base.data());
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = b.erase2_b[size_t(i)];
            const float* e_row = b.erase2_w.data() + size_t(i) * kMacroHid;
            for (int r = 0; r < kMacroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = sigmoid_f32(acc) * b.abs_g_tanh;   // e5d69c6 L1604
            out[i] = (1.0f - beta_e) * s_base[size_t(i)] + b.g_tanh * wr[size_t(i)];  // e5d69c6 L1605
        }
    }
}

static void legacy_combine(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, int M,
                           const float* s_prev, const float* s_cand, const float* x_entry, float* s_next_out,
                           const uint8_t* row_mask) {
    const float step_scale = b.alpha_step * c.eta * b.g_tanh;  // e5d69c6 L1623 (eta from legacy prefold)
    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMacroRank], t_h[kMicroHid];
    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + size_t(m) * kFlatDim;
        const float* sc = s_cand + size_t(m) * kFlatDim;
        const float* xe = x_entry + size_t(m) * kFlatDim;
        float* out = s_next_out + size_t(m) * kFlatDim;
        if (row_mask != nullptr && row_mask[m] == 0u) { std::memcpy(out, sp, size_t(kFlatDim) * sizeof(float)); continue; }
        for (int i = 0; i < kFlatDim; ++i) d_raw[size_t(i)] = sc[i] - sp[i];
        vn::detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        vn::detail::rms_norm_streams_cpu(sp, sp_norm.data());
        vn::detail::rms_norm_streams_cpu(xe, xa_norm.data());
        for (int r = 0; r < kMacroRank; ++r) {
            double acc = 0.0;
            const float* row = b.delta_down_w.data() + size_t(r) * kFlatDim;
            for (int col = 0; col < kFlatDim; ++col) acc += double(row[col]) * double(d_norm[size_t(col)]);
            d_h[r] = silu_f32(float(acc));
        }
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(c.tok0_b_folded[size_t(r)]);
            const float* row = b.tok0_w.data() + size_t(r) * (2 * kFlatDim);
            for (int col = 0; col < kFlatDim; ++col) {
                acc += double(row[col]) * double(sp_norm[size_t(col)]);
                acc += double(row[kFlatDim + col]) * double(xa_norm[size_t(col)]);
            }
            t_h[r] = silu_f32(float(acc));
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = size_t(s) * kDim + size_t(d);
                float h = d_raw[idx];
                for (int k = 0; k < kNumStreams; ++k)
                    h += b.cross_stream[size_t(s * kNumStreams + k)] * d_raw[size_t(k) * kDim + size_t(d)];
                float du = 0.0f;
                const float* du_row = b.delta_up_w.data() + idx * kMacroRank;
                for (int r = 0; r < kMacroRank; ++r) du += du_row[r] * d_h[r];
                const float anc = (b.beta_anchor > 0.0f) ? (b.beta_anchor * (xe[idx] - sp[idx])) : 0.0f;  // e5d69c6 L1679
                z[idx] = h * (1.0f + c.film_gamma[size_t(d)]) + c.film_beta[size_t(d)] * sp_norm[idx] + du + anc;
            }
        }
        vn::detail::clip_rld_streams_cpu(z.data(), sp);
        for (int i = 0; i < kFlatDim; ++i) {
            float ta = b.tok2_b[size_t(i)];
            const float* t2_row = b.tok2_w.data() + size_t(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * t_h[r];
            const float g_tok = sigmoid_f32(ta);
            out[i] = sp[i] + step_scale * g_tok * z[size_t(i)];
        }
    }
}

// ---------------------------------------------------------------------------
// (6) Kernel-equation simulation (v4_macro_reentry_s2/s3 + v4_macro_combine_s1/s2/s3) with the
// device-struct scalars exactly as upload_v4_macro_bank derives them. Sequential CPU reductions.
// ---------------------------------------------------------------------------
struct DevScalars {
    float beta_anchor, combine_anchor, erase_gate, wr_gate, eta, alpha_step, g_tanh;
};
static DevScalars dev_scalars(const vn::V4MacroBankHost& h, const vn::V4MacroPassConsts& pc) {
    const vn::detail::MacroRescueScalars rs = vn::detail::macro_rescue_scalars(h);
    DevScalars d;
    d.beta_anchor = h.beta_anchor;
    d.combine_anchor = rs.combine_anchor;
    d.erase_gate = rs.erase_gate;
    d.wr_gate = rs.wr_gate;
    d.eta = pc.eta;
    d.alpha_step = h.alpha_step;
    d.g_tanh = h.g_tanh;
    return d;
}
static float seq_sum(const std::vector<float>& v) {  // stand-in for macro_cta_sum_256 (order differs on GPU)
    float acc = 0.0f;
    for (float x : v) acc += x;
    return acc;
}

static void sim_reentry_s2_s3(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, const DevScalars& d,
                              int M, const float* s_cur, const float* x_entry, uint16_t* hi_out, uint8_t* lo_out) {
    std::vector<float> inv(kNumStreams), sb(kFlatDim), tmp_wr(kFlatDim), tmp_beta(kFlatDim), red(kDim);
    float s_er[kMacroHid], s_rd[kMacroRank];
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        // S1 + S2 reductions: ss (rms), erase0_w*v, reentry_down_w*v
        for (int s = 0; s < kNumStreams; ++s) {
            for (int i = 0; i < kDim; ++i) { const float v = s_cur[row + size_t(s) * kDim + size_t(i)]; red[size_t(i)] = v * v; }
            inv[size_t(s)] = 1.0f / std::sqrt(seq_sum(red) / float(kDim) + vn::kRmsEps);
        }
        for (int r = 0; r < kMacroHid; ++r) {
            float acc = c.erase0_b_folded[size_t(r)];
            for (int s = 0; s < kNumStreams; ++s) {
                for (int i = 0; i < kDim; ++i) red[size_t(i)] = b.erase0_w[size_t(r) * kFlatDim + size_t(s) * kDim + size_t(i)] * s_cur[row + size_t(s) * kDim + size_t(i)];
                acc += seq_sum(red) * inv[size_t(s)];
            }
            s_er[r] = silu_f32(acc);
        }
        for (int r = 0; r < kMacroRank; ++r) {
            float acc = c.reentry_down_b_folded[size_t(r)];
            for (int s = 0; s < kNumStreams; ++s) {
                for (int i = 0; i < kDim; ++i) red[size_t(i)] = b.reentry_down_w[size_t(r) * kFlatDim + size_t(s) * kDim + size_t(i)] * s_cur[row + size_t(s) * kDim + size_t(i)];
                acc += seq_sum(red) * inv[size_t(s)];
            }
            s_rd[r] = silu_f32(acc);
        }
        // S2 per element: sb, wr, beta (kernel arg `abs_g_tanh` == d.erase_gate)
        float n_wr[kNumStreams], n_sb[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            for (int i = 0; i < kDim; ++i) {
                const size_t fidx = row + size_t(s) * kDim + size_t(i);
                const float sc = s_cur[fidx];
                const float xe = x_entry[fidx];
                sb[fidx - row] = (d.beta_anchor > 0.0f) ? ((1.0f - d.beta_anchor) * sc + d.beta_anchor * xe) : sc;
                float wr = 0.0f;
                for (int r = 0; r < kMacroRank; ++r) {
                    // reentry_up_w_t[r*kFlatDim + col] == reentry_up_w[col*kMacroRank + r]  (transposed upload)
                    wr += b.reentry_up_w[(fidx - row) * kMacroRank + size_t(r)] * s_rd[r];
                }
                float ea = b.erase2_b[fidx - row];
                for (int r = 0; r < kMacroHid; ++r) ea += b.erase2_w[(fidx - row) * kMacroHid + size_t(r)] * s_er[r];
                tmp_wr[fidx - row] = wr;
                tmp_beta[fidx - row] = sigmoid_f32(ea) * d.erase_gate;  // legacy: d_sigmoid(ea)*|g|; rescue: d_sigmoid(ea)*0.25
                red[size_t(i)] = wr * wr;
            }
            n_wr[s] = seq_sum(red);
            for (int i = 0; i < kDim; ++i) red[size_t(i)] = sb[size_t(s) * kDim + size_t(i)] * sb[size_t(s) * kDim + size_t(i)];
            n_sb[s] = seq_sum(red);
        }
        // S3: exact RLD clip + FP24 write (kernel arg `g_tanh` == d.wr_gate)
        float rld[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            const float dn = std::max(std::sqrt(n_wr[s]), vn::kRmsEps);
            const float rn = std::max(std::sqrt(n_sb[s]), vn::kRmsEps);
            rld[s] = std::min(1.0f, (vn::kRldMax * rn) / dn);
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int i = 0; i < kDim; ++i) {
                const size_t col = size_t(s) * kDim + size_t(i);
                const float wr_c = tmp_wr[col] * rld[s];
                const float out = (1.0f - tmp_beta[col]) * sb[col] + d.wr_gate * wr_c;
                vn::pack24(out, hi_out[row + col], lo_out[row + col]);
            }
        }
    }
}

static void sim_combine_s1_s2_s3(const vn::V4MacroBankHost& b, const vn::V4MacroPassConsts& c, const DevScalars& d,
                                 int M, const float* s_prev, const uint16_t* hi_cand, const uint8_t* lo_cand,
                                 const float* x_entry, const uint8_t* row_mask, uint16_t* hi_out, uint8_t* lo_out) {
    std::vector<float> sc_f(size_t(M) * kFlatDim), dr(size_t(M) * kFlatDim), tmp_z(size_t(M) * kFlatDim), tmp_gtok(size_t(M) * kFlatDim);
    std::vector<float> red(kDim);
    float s_dh[kMacroRank], s_th[kMicroHid];
    const float step_scale = d.alpha_step * d.eta * d.g_tanh;  // combine_s3: tanh(loop_gate) always
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        const bool keep_prev = (row_mask != nullptr && row_mask[m] == 0u);
        for (int i = 0; i < kFlatDim; ++i) {
            sc_f[row + size_t(i)] = vn::unpack24(hi_cand[row + size_t(i)], lo_cand[row + size_t(i)]);
            dr[row + size_t(i)] = sc_f[row + size_t(i)] - s_prev[row + size_t(i)];
        }
        float inv_dr[kNumStreams], inv_sp[kNumStreams], inv_xa[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            float sd = 0.0f, ss = 0.0f, sx = 0.0f;
            for (int i = 0; i < kDim; ++i) {
                const size_t fidx = size_t(s) * kDim + size_t(i);
                sd += dr[row + fidx] * dr[row + fidx];
                ss += s_prev[row + fidx] * s_prev[row + fidx];
                sx += x_entry[row + fidx] * x_entry[row + fidx];
            }
            inv_dr[s] = 1.0f / std::sqrt(sd / float(kDim) + vn::kRmsEps);
            inv_sp[s] = 1.0f / std::sqrt(ss / float(kDim) + vn::kRmsEps);
            inv_xa[s] = 1.0f / std::sqrt(sx / float(kDim) + vn::kRmsEps);
        }
        for (int r = 0; r < kMacroRank; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < kNumStreams; ++s) {
                float ps = 0.0f;
                for (int i = 0; i < kDim; ++i) { const size_t fidx = size_t(s) * kDim + size_t(i); ps += b.delta_down_w[size_t(r) * kFlatDim + fidx] * dr[row + fidx]; }
                acc += ps * inv_dr[s];
            }
            s_dh[r] = silu_f32(acc);
        }
        for (int r = 0; r < kMicroHid; ++r) {
            float acc = c.tok0_b_folded[size_t(r)];
            for (int s = 0; s < kNumStreams; ++s) {
                float p_sp = 0.0f, p_xa = 0.0f;
                for (int i = 0; i < kDim; ++i) {
                    const size_t fidx = size_t(s) * kDim + size_t(i);
                    p_sp += b.tok0_w[size_t(r) * (2 * kFlatDim) + fidx] * s_prev[row + fidx];
                    p_xa += b.tok0_w[size_t(r) * (2 * kFlatDim) + kFlatDim + fidx] * x_entry[row + fidx];
                }
                acc += p_sp * inv_sp[s] + p_xa * inv_xa[s];
            }
            s_th[r] = silu_f32(acc);
        }
        // S2 per element (kernel arg `beta_anchor` == d.combine_anchor)
        float n_z[kNumStreams], n_sp[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            for (int i = 0; i < kDim; ++i) {
                const size_t fidx = size_t(s) * kDim + size_t(i);
                const float sp = s_prev[row + fidx];
                const float xe = x_entry[row + fidx];
                float h = dr[row + fidx];
                for (int k = 0; k < kNumStreams; ++k) h += b.cross_stream[size_t(s * kNumStreams + k)] * dr[row + size_t(k) * kDim + size_t(i)];
                float du = 0.0f;
                for (int r = 0; r < kMacroRank; ++r) du += b.delta_up_w[fidx * kMacroRank + size_t(r)] * s_dh[r];
                const float anc = (d.combine_anchor > 0.0f) ? (d.combine_anchor * (xe - sp)) : 0.0f;  // macro_no_combine_anchor -> 0
                const float zv = h * (1.0f + c.film_gamma[size_t(i)]) + c.film_beta[size_t(i)] * (sp * inv_sp[s]) + du + anc;
                float ta = b.tok2_b[fidx];
                for (int r = 0; r < kMicroHid; ++r) ta += b.tok2_w[fidx * kMicroHid + size_t(r)] * s_th[r];
                tmp_z[row + fidx] = zv;
                tmp_gtok[row + fidx] = sigmoid_f32(ta);
            }
            for (int i = 0; i < kDim; ++i) { const size_t fidx = size_t(s) * kDim + size_t(i); red[size_t(i)] = tmp_z[row + fidx] * tmp_z[row + fidx]; }
            n_z[s] = seq_sum(red);
            for (int i = 0; i < kDim; ++i) { const size_t fidx = size_t(s) * kDim + size_t(i); red[size_t(i)] = s_prev[row + fidx] * s_prev[row + fidx]; }
            n_sp[s] = seq_sum(red);
        }
        // S3
        float rld[kNumStreams] = {0.0f, 0.0f, 0.0f};
        if (!keep_prev) {
            for (int s = 0; s < kNumStreams; ++s) {
                const float dn = std::max(std::sqrt(n_z[s]), vn::kRmsEps);
                const float rn = std::max(std::sqrt(n_sp[s]), vn::kRmsEps);
                rld[s] = std::min(1.0f, (vn::kRldMax * rn) / dn);
            }
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int i = 0; i < kDim; ++i) {
                const size_t idx = row + size_t(s) * kDim + size_t(i);
                const float sp = s_prev[idx];
                const float out = keep_prev ? sp : (sp + step_scale * tmp_gtok[idx] * (tmp_z[idx] * rld[s]));
                vn::pack24(out, hi_out[idx], lo_out[idx]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (1) Synthetic safetensors writer (F32 / BF16) for both loaders.
// ---------------------------------------------------------------------------
struct TSpec { std::string name; std::vector<uint64_t> shape; };

static const std::vector<TSpec>& macro_specs(const std::string& p) {
    static std::unordered_map<std::string, std::vector<TSpec>> cache;
    auto it = cache.find(p);
    if (it != cache.end()) return it->second;
    std::vector<TSpec> s = {
        {"loop_gate", {1}}, {"cross_stream_matrix", {3, 3}},
        {"c_mlp.0.weight", {32, 5}}, {"c_mlp.0.bias", {32}}, {"c_mlp.2.weight", {16, 32}}, {"c_mlp.2.bias", {16}},
        {"film_proj.weight", {6144, 16}}, {"film_proj.bias", {6144}},
        {"eta_head.weight", {1, 16}}, {"eta_head.bias", {1}},
        {"erase_net.0.weight", {uint64_t(kMacroHid), uint64_t(kFlatDim + kCondDim)}}, {"erase_net.0.bias", {uint64_t(kMacroHid)}},
        {"erase_net.2.weight", {uint64_t(kFlatDim), uint64_t(kMacroHid)}}, {"erase_net.2.bias", {uint64_t(kFlatDim)}},
        {"reentry_down.weight", {uint64_t(kMacroRank), uint64_t(kFlatDim + kCondDim)}}, {"reentry_up.weight", {uint64_t(kFlatDim), uint64_t(kMacroRank)}},
        {"delta_cond_down.weight", {uint64_t(kMacroRank), uint64_t(kFlatDim)}}, {"delta_cond_up.weight", {uint64_t(kFlatDim), uint64_t(kMacroRank)}},
        {"tok_gate_net.0.weight", {uint64_t(kMicroHid), uint64_t(2 * kFlatDim + kCondDim)}}, {"tok_gate_net.0.bias", {uint64_t(kMicroHid)}},
        {"tok_gate_net.2.weight", {uint64_t(kFlatDim), uint64_t(kMicroHid)}}, {"tok_gate_net.2.bias", {uint64_t(kFlatDim)}},
    };
    for (TSpec& t : s) t.name = p + t.name;
    return cache.emplace(p, std::move(s)).first->second;
}

static const std::vector<TSpec>& micro_specs() {
    static const std::vector<TSpec> s = [] {
        std::vector<TSpec> v = {
            {"loop_gate", {1}}, {"cross_stream_matrix", {3, 3}},
            {"c_mlp.0.weight", {32, 5}}, {"c_mlp.0.bias", {32}}, {"c_mlp.2.weight", {16, 32}}, {"c_mlp.2.bias", {16}},
            {"pair_emb.weight", {8, 16}},
            {"film_proj.weight", {6144, 16}}, {"film_proj.bias", {6144}},
            {"eta_head.weight", {1, 16}}, {"eta_head.bias", {1}},
            {"erase_net.0.weight", {16, 9232}}, {"erase_net.0.bias", {16}},
            {"erase_net.2.weight", {9216, 16}}, {"erase_net.2.bias", {9216}},
            {"reentry_down.weight", {8, 9232}}, {"reentry_up.weight", {9216, 8}},
            {"delta_cond_down.weight", {8, 9216}}, {"delta_cond_up.weight", {9216, 8}},
            {"tok_gate_net.0.weight", {16, 18448}}, {"tok_gate_net.0.bias", {16}},
            {"tok_gate_net.2.weight", {9216, 16}}, {"tok_gate_net.2.bias", {9216}},
        };
        for (TSpec& t : v) t.name = "adapter.bank_micro." + t.name;
        return v;
    }();
    return s;
}

static const float kLoopGate = std::bit_cast<float>(std::bit_cast<uint32_t>(0.42f) & 0xFFFF0000u);  // 0.419921875
static uint16_t f32_to_bf16_trunc(float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); }

static std::string write_adapter(const char* tag, bool bf16, const std::string& config_json_kv_or_empty,
                                 bool with_micro, bool with_p2, bool with_ref) {
    std::string path = (std::string("/tmp/w82_v4_macro_rescue_adapter_") + tag + (bf16 ? ".bf16" : ".f32") + ".safetensors");
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    std::vector<const std::vector<TSpec>*> groups;
    if (with_micro) groups.push_back(&micro_specs());
    if (with_p2) groups.push_back(&macro_specs("adapter.bank_p2."));
    if (with_ref) groups.push_back(&macro_specs("adapter.bank_ref."));
    std::string header = "{\"__metadata__\":{\"schema_version\":\"trueloop_v4_nested_v1\",\"dtype\":\"";
    header += bf16 ? "bfloat16" : "float32";
    header += "\",\"dim\":\"3072\"";
    if (!config_json_kv_or_empty.empty()) { header += ",\"config_json\":\""; header += config_json_kv_or_empty; header += "\""; }
    header += "}";
    uint64_t off = 0;
    std::vector<uint8_t> payload;
    for (size_t g = 0; g < groups.size(); ++g) {
        std::mt19937 rng(1000u + uint32_t(g));
        for (const TSpec& t : *groups[g]) {
            size_t n = 1; for (auto d : t.shape) n *= size_t(d);
            std::vector<float> v(n);
            if (t.name.find("loop_gate") != std::string::npos) { v[0] = std::bit_cast<float>(std::bit_cast<uint32_t>(0.42f) & 0xFFFF0000u); }
            else fill_bf16_exact(rng, v, t.name.find("weight") != std::string::npos ? 0.02f : 0.05f);
            const uint64_t end = off + uint64_t(n) * (bf16 ? 2u : 4u);
            header += ",\"" + t.name + "\":{\"dtype\":\"" + (bf16 ? "BF16" : "F32") + "\",\"shape\":[";
            for (size_t di = 0; di < t.shape.size(); ++di) { if (di) header += ","; header += std::to_string(t.shape[di]); }
            header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            if (bf16) for (float x : v) { const uint16_t b = f32_to_bf16_trunc(x); payload.push_back(uint8_t(b & 0xFF)); payload.push_back(uint8_t(b >> 8)); }
            else { const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data()); payload.insert(payload.end(), p, p + n * 4u); }
            off = end;
        }
    }
    header += "}";
    while (header.size() % 8u) header += ' ';
    uint64_t hl = header.size();
    uint8_t len_le[8];
    for (int i = 0; i < 8; ++i) len_le[i] = uint8_t((hl >> (8u * i)) & 0xFFu);
    CHECK(std::fwrite(len_le, 1, 8, fp) == 8);
    CHECK(std::fwrite(header.data(), 1, header.size(), fp) == header.size());
    CHECK(std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size());
    std::fclose(fp);
    return path;
}

static std::string escape_json(const std::string& inner) {
    // config_json is stored as a JSON string value: escape quotes.
    std::string out;
    for (char c : inner) { if (c == '"') out += "\\\""; else out += c; }
    return out;
}

static const char* kStep232Cfg =   // Step 232 EMA + Stage-1.5 Halt: no rescue keys at all (legacy Tier-0 only)
    "{\"span\":\"full36\",\"mode\":\"nested_exact\",\"kv_policy\":\"per_loop\",\"max_k_macro\":2,\"max_k_micro\":3,"
    "\"beta_macro_p2\":0.0,\"beta_macro_ref\":0.25,\"beta_p2\":0.0}";
static const char* kSession2Cfg =  // --macro-rescue-fixes preset (train_trueloop_v4_nested_g4.py L857-890)
    "{\"span\":\"full36\",\"mode\":\"nested_exact\",\"kv_policy\":\"rtr_ro\",\"max_k_macro\":2,\"max_k_micro\":3,"
    "\"beta_p2\":0.35,\"beta_macro_ref\":0.35,\"macro_k_micro\":1,\"macro_deltaloop_erasure\":0.0,"
    "\"macro_no_combine_anchor\":true,\"macro_decouple_reentry_gate\":true,\"macro_fix_eta_clamp\":true,"
    "\"macro_soft_osc_clamp\":true,\"marlin_all_macro_passes\":true,\"pass_attnres_anchor_floor\":0.0}";
static const char* kMalformedCfg =
    "{\"beta_p2\":0.35,\"macro_no_combine_anchor\":\"yes\",\"macro_decouple_reentry_gate\":1.0,"
    "\"macro_fix_eta_clamp\":null}";
static const char* kPartialCfg =
    "{\"beta_p2\":0.35,\"macro_no_combine_anchor\":false,\"macro_decouple_reentry_gate\":0,\"macro_fix_eta_clamp\":true}";

// =================================================================================================
// Tests
// =================================================================================================

static void test_json_flag_strictness() {
    std::unordered_map<std::string, std::string> kv;
    const char* true_tokens[] = {"true", "1"};
    const char* false_tokens[] = {"false", "0", "null", "", "True", "TRUE", "yes", "on", "1.0", " true", "true ", "2", "-1", "[]", "{}"};
    for (const char* t : true_tokens) {
        kv.clear(); kv["macro_no_combine_anchor"] = t;
        CHECK(vn::detail::json_flag_true(kv, "macro_no_combine_anchor"));
    }
    for (const char* t : false_tokens) {
        kv.clear(); kv["macro_no_combine_anchor"] = t; kv["macro_decouple_reentry_gate"] = t; kv["macro_fix_eta_clamp"] = t;
        const auto f = vn::detail::parse_macro_rescue_flags(kv);
        CHECK(!f.no_combine_anchor && !f.decouple_reentry_gate && !f.fix_eta_clamp);
    }
    kv.clear();  // key missing entirely
    const auto f0 = vn::detail::parse_macro_rescue_flags(kv);
    CHECK(!f0.no_combine_anchor && !f0.decouple_reentry_gate && !f0.fix_eta_clamp);
    // Exact Python json.dumps rendering of the three bools (sorted key order irrelevant to the parser).
    std::unordered_map<std::string, std::string> ckv;
    CHECK(vn::detail::parse_flat_json_object(
        "{\"macro_fix_eta_clamp\": true, \"macro_no_combine_anchor\": true, \"macro_decouple_reentry_gate\": true, \"x\": 1}",
        ckv, nullptr));
    const auto f1 = vn::detail::parse_macro_rescue_flags(ckv);
    CHECK(f1.no_combine_anchor && f1.decouple_reentry_gate && f1.fix_eta_clamp);
    CHECK(vn::detail::parse_flat_json_object("{\"macro_fix_eta_clamp\": false}", ckv, nullptr));
    CHECK(!vn::detail::parse_macro_rescue_flags(ckv).fix_eta_clamp);
    // Malformed config_json: unparseable -> loader error; lenient junk token -> fail-closed false. Never enables.
    CHECK(!vn::detail::parse_flat_json_object("{\"macro_fix_eta_clamp\":}", ckv, nullptr));
    CHECK(!vn::detail::parse_flat_json_object("{broken", ckv, nullptr));
    CHECK(vn::detail::parse_flat_json_object("{\"macro_fix_eta_clamp\": tru}", ckv, nullptr));  // lenient scalar
    CHECK(ckv.at("macro_fix_eta_clamp") == "tru");
    CHECK(!vn::detail::parse_macro_rescue_flags(ckv).fix_eta_clamp);
}

static void test_rescue_scalars_table() {
    for (int bits = 0; bits < 8; ++bits) {
        for (float beta : {0.0f, 0.35f}) {
            vn::V4MacroBankHost b;
            b.beta_anchor = beta; b.g_tanh = 0.3969f; b.abs_g_tanh = std::fabs(b.g_tanh);
            const bool na = bits & 1, dc = (bits >> 1) & 1, fe = (bits >> 2) & 1;
            set_rescue(b, na, dc, fe);
            const auto s = vn::detail::macro_rescue_scalars(b);
            CHECK(s.combine_anchor == (na ? 0.0f : beta));
            CHECK(s.erase_gate == (dc ? 0.25f : std::fabs(b.g_tanh)));
            CHECK(s.wr_gate == (dc ? 1.0f : b.g_tanh));
            CHECK(std::signbit(s.combine_anchor) == false);
        }
    }
    // Session-2 constants (Python: `* 0.25`, un-gated wr, anchor skipped) and the audit's ~15x claim.
    vn::V4MacroBankHost b; b.loop_gate = 0.05f; b.g_tanh = std::tanh(b.loop_gate); b.abs_g_tanh = std::fabs(b.g_tanh);
    b.beta_anchor = 0.35f; set_rescue(b, true, true, true);
    const auto s = vn::detail::macro_rescue_scalars(b);
    CHECK(s.combine_anchor == 0.0f && s.erase_gate == 0.25f && s.wr_gate == 1.0f);
    set_rescue(b, false, false, false);
    const auto l = vn::detail::macro_rescue_scalars(b);
    CHECK(l.combine_anchor == 0.35f && l.erase_gate == b.abs_g_tanh && l.wr_gate == b.g_tanh);
    const float legacy_wr_atten = l.wr_gate / s.wr_gate;      // tanh(0.05) = 0.049958
    CHECK(legacy_wr_atten > 0.049f && legacy_wr_atten < 0.051f);
    CHECK(1.0f / legacy_wr_atten > 19.9f && 1.0f / legacy_wr_atten < 20.1f);  // == the "15x" class gate attenuation removed
}

static void test_prefold_eta_parity() {
    for (uint32_t seed : {101u, 202u, 777u}) {
        vn::V4MacroBankHost b = make_synthetic_macro_bank(seed, 0.35f, "adapter.bank_p2.");
        for (int r = 2; r <= 4; ++r) {
            for (int rescue = 0; rescue < 2; ++rescue) {
                set_rescue(b, rescue, rescue, rescue);
                vn::V4MacroPassConsts c;
                CHECK(vn::prefold_macro_pass(b, r, c));
                PyFlags f; f.fix_eta_clamp = rescue != 0;
                const float eta_py = py_effective_eta(b, c.cond, r, f);
                CHECK(c.eta == eta_py);  // bit-exact
                const float hi = rescue ? 1.5f : 1.0f;
                CHECK(c.eta >= 0.0f && c.eta <= hi);
                if (rescue) CHECK(c.eta >= 0.25f * ((r <= 2) ? 1.0f : std::min(1.0f, 2.0f / float(r + 1))));
            }
        }
    }
    // Closed-form anchors: ea -> sigmoid(ea) known exactly; rescue floor 0.25 / ceiling 1.5, legacy saturates at 1.0.
    vn::V4MacroBankHost b = make_synthetic_macro_bank(5u, 0.35f, "adapter.bank_p2.");
    std::fill(b.eta_w.begin(), b.eta_w.end(), 0.0f);
    struct Case { float ea; float sig; };
    const Case cases[] = {{0.0f, 0.5f}, {2.0f, 0.88079708f}, {-10.0f, 4.5397862e-05f}};
    for (const Case& cs : cases) {
        b.eta_b[0] = cs.ea;
        set_rescue(b, false, false, true);
        vn::V4MacroPassConsts c; CHECK(vn::prefold_macro_pass(b, 2, c));
        const float want = std::clamp(1.0f * (0.25f + 1.50f * sigmoid_f32(cs.ea)), 0.0f, 1.5f);
        CHECK(c.eta == want);
        set_rescue(b, false, false, false);
        vn::V4MacroPassConsts l; CHECK(vn::prefold_macro_pass(b, 2, l));
        const float want_l = std::clamp(1.0f * (2.0f * sigmoid_f32(cs.ea)), 0.0f, 1.0f);
        CHECK(l.eta == want_l);
    }
    // ea = 2.0 : legacy dead-clamped at 1.0 (bank_p2.eta_head gradient starved) vs rescue 1.5 (live head).
    b.eta_b[0] = 2.0f;
    set_rescue(b, false, false, false); vn::V4MacroPassConsts l; CHECK(vn::prefold_macro_pass(b, 2, l));
    set_rescue(b, false, false, true);  vn::V4MacroPassConsts r2; CHECK(vn::prefold_macro_pass(b, 2, r2));
    CHECK(l.eta == 1.0f);
    CHECK(r2.eta == 1.5f);
    // ea = -10 : rescue floor 0.25 vs legacy ~9e-5 (the "15x gate attenuation" on the erase gate analog).
    b.eta_b[0] = -10.0f;
    set_rescue(b, false, false, false); CHECK(vn::prefold_macro_pass(b, 2, l));
    set_rescue(b, false, false, true);  CHECK(vn::prefold_macro_pass(b, 2, r2));
    CHECK(l.eta < 1e-4f && r2.eta > 0.2499f && r2.eta < 0.2501f);
    // r=3 (bank_ref, 0 C++ callers today) honours the same clamp with base_eta=0.5.
    b.eta_b[0] = 2.0f;
    set_rescue(b, true, true, true); CHECK(vn::prefold_macro_pass(b, 3, r2));
    CHECK(r2.eta == std::clamp(0.5f * (0.25f + 1.50f * sigmoid_f32(2.0f)), 0.0f, 1.5f));
}

static void test_equation_parity_bit_exact() {
    for (uint32_t seed : {101u, 202u}) {
        for (float beta : {0.0f, 0.35f}) {
            vn::V4MacroBankHost b = make_synthetic_macro_bank(seed, beta, "adapter.bank_p2.");
            for (int rescue = 0; rescue < 2; ++rescue) {
                set_rescue(b, rescue, rescue, rescue);
                PyFlags f; f.fix_eta_clamp = rescue != 0; f.decouple_reentry_gate = rescue != 0; f.no_combine_anchor = rescue != 0;
                vn::V4MacroPassConsts c;
                CHECK(vn::prefold_macro_pass(b, 2, c));
                CHECK(c.eta == py_effective_eta(b, c.cond, 2, f));
                for (int M : {1, 2, 4, 8}) {
                    std::mt19937 rng(seed * 31u + uint32_t(M));
                    std::vector<float> s_cur(size_t(M) * kFlatDim), x_entry(size_t(M) * kFlatDim), s_cand(size_t(M) * kFlatDim);
                    fill_rand(rng, s_cur, 1.5f); fill_rand(rng, x_entry, 1.2f); fill_rand(rng, s_cand, 1.8f);
                    std::vector<float> a_in(size_t(M) * kFlatDim), b_in(size_t(M) * kFlatDim);
                    std::vector<float> a_next(size_t(M) * kFlatDim), b_next(size_t(M) * kFlatDim);
                    std::vector<uint8_t> mask(size_t(M), 1u);
                    for (int m = 0; m < M; ++m) mask[size_t(m)] = (m % 3 == 1) ? 0u : 1u;
                    for (int use_mask = 0; use_mask < 2; ++use_mask) {
                        const uint8_t* rm = use_mask ? mask.data() : nullptr;
                        vn::ref_prepare_macro_pass_f32(b, c, M, s_cur.data(), x_entry.data(), a_in.data(), rm);
                        py_prepare_reentry(b, c, M, s_cur.data(), x_entry.data(), b_in.data(), rm, f);
                        CHECK(std::memcmp(a_in.data(), b_in.data(), a_in.size() * sizeof(float)) == 0);  // BIT-EXACT
                        vn::ref_combine_macro_pass_f32(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), a_next.data(), rm);
                        py_combine_step(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), b_next.data(), rm, f);
                        CHECK(std::memcmp(a_next.data(), b_next.data(), a_next.size() * sizeof(float)) == 0);  // BIT-EXACT
                        if (rm) for (int m = 0; m < M; ++m) if (!rm[m]) {
                            CHECK(std::memcmp(a_next.data() + size_t(m) * kFlatDim, s_cur.data() + size_t(m) * kFlatDim, size_t(kFlatDim) * sizeof(float)) == 0);
                            CHECK(std::memcmp(a_in.data() + size_t(m) * kFlatDim, s_cur.data() + size_t(m) * kFlatDim, size_t(kFlatDim) * sizeof(float)) == 0);
                        }
                    }
                    // (4) backward compat: flags=false == pre-patch Wave-77 formulas, bit-for-bit.
                    if (!rescue) {
                        std::vector<float> l_in(size_t(M) * kFlatDim), l_next(size_t(M) * kFlatDim);
                        legacy_prepare(b, c, M, s_cur.data(), x_entry.data(), l_in.data(), mask.data());
                        legacy_combine(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), l_next.data(), mask.data());
                        vn::ref_prepare_macro_pass_f32(b, c, M, s_cur.data(), x_entry.data(), a_in.data(), mask.data());
                        vn::ref_combine_macro_pass_f32(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), a_next.data(), mask.data());
                        CHECK(std::memcmp(l_in.data(), a_in.data(), l_in.size() * sizeof(float)) == 0);
                        CHECK(std::memcmp(l_next.data(), a_next.data(), l_next.size() * sizeof(float)) == 0);
                    } else {
                        // Non-vacuous: the true pre-patch path (legacy flags + legacy eta) must differ from rescue
                        // wherever the anchor / gates / eta are live. With beta_p2=0 the anchor term is absent in
                        // both, so combine differs only through eta (the two eta formulas cross at sigmoid(ea)=0.5).
                        vn::V4MacroBankHost bl = b;
                        set_rescue(bl, false, false, false);
                        vn::V4MacroPassConsts cl;
                        CHECK(vn::prefold_macro_pass(bl, 2, cl));
                        CHECK(cl.eta == py_effective_eta(bl, c.cond, 2, PyFlags{}));
                        std::vector<float> l_in(size_t(M) * kFlatDim), l_next(size_t(M) * kFlatDim);
                        legacy_prepare(bl, cl, M, s_cur.data(), x_entry.data(), l_in.data(), nullptr);
                        legacy_combine(bl, cl, M, s_cur.data(), s_cand.data(), x_entry.data(), l_next.data(), nullptr);
                        vn::ref_prepare_macro_pass_f32(b, c, M, s_cur.data(), x_entry.data(), a_in.data(), nullptr);
                        vn::ref_combine_macro_pass_f32(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), a_next.data(), nullptr);
                        size_t n_in = 0, n_next = 0;
                        for (size_t i = 0; i < l_in.size(); ++i) n_in += (l_in[i] != a_in[i]) ? 1u : 0u;
                        for (size_t i = 0; i < l_next.size(); ++i) n_next += (l_next[i] != a_next[i]) ? 1u : 0u;
                        CHECK(n_in > l_in.size() / 2u);                       // erase gate 0.25 vs |tanh(g)|, wr 1.0 vs tanh(g)
                        if (beta > 0.0f) CHECK(n_next > l_next.size() / 2u);      // +0.35*(xe-sp) re-injection removed: dominant
                        else if (cl.eta != c.eta) CHECK(n_next > 0u);             // eta-only difference propagates
                        else CHECK(n_next == 0u);                                 // beta_p2=0 and identical eta: identical by math
                    }
                }
            }
        }
    }
}

static void test_kernel_equation_simulation() {
    for (int rescue = 0; rescue < 2; ++rescue) {
        for (int M : {1, 4}) {
            vn::V4MacroBankHost b = make_synthetic_macro_bank(909u, rescue ? 0.35f : 0.0f, "adapter.bank_p2.");
            set_rescue(b, rescue, rescue, rescue);
            vn::V4MacroPassConsts c;
            CHECK(vn::prefold_macro_pass(b, 2, c));
            const DevScalars d = dev_scalars(b, c);
            CHECK(d.combine_anchor == (rescue ? 0.0f : b.beta_anchor));
            CHECK(d.erase_gate == (rescue ? 0.25f : b.abs_g_tanh));
            CHECK(d.wr_gate == (rescue ? 1.0f : b.g_tanh));
            std::mt19937 rng(404u + uint32_t(M));
            std::vector<float> s_cur(size_t(M) * kFlatDim), x_entry(size_t(M) * kFlatDim), s_cand(size_t(M) * kFlatDim);
            fill_rand(rng, s_cur, 1.5f); fill_rand(rng, x_entry, 1.2f); fill_rand(rng, s_cand, 1.8f);
            std::vector<uint16_t> hi(size_t(M) * kFlatDim, 0); std::vector<uint8_t> lo(size_t(M) * kFlatDim, 0);
            std::vector<float> ref_in(size_t(M) * kFlatDim), ref_next(size_t(M) * kFlatDim);
            // reentry s2/s3 kernel equations vs CPU ref (FP24 write tolerance)
            sim_reentry_s2_s3(b, c, d, M, s_cur.data(), x_entry.data(), hi.data(), lo.data());
            vn::ref_prepare_macro_pass_f32(b, c, M, s_cur.data(), x_entry.data(), ref_in.data(), nullptr);
            float max_err = 0.0f;
            for (size_t i = 0; i < ref_in.size(); ++i) max_err = std::max(max_err, std::fabs(vn::unpack24(hi[i], lo[i]) - ref_in[i]));
            CHECK(max_err < 2.0e-3f);
            // combine s1/s2/s3 kernel equations vs CPU ref with FP24 candidate + row mask
            std::vector<uint8_t> mask(size_t(M), 1u);
            for (int m = 0; m < M; ++m) mask[size_t(m)] = (m % 2) ? 0u : 1u;
            std::vector<uint16_t> hi_c(size_t(M) * kFlatDim, 0); std::vector<uint8_t> lo_c(size_t(M) * kFlatDim, 0);
            for (size_t i = 0; i < s_cand.size(); ++i) vn::pack24(s_cand[i], hi_c[i], lo_c[i]);
            std::vector<uint16_t> hi_o(size_t(M) * kFlatDim, 0); std::vector<uint8_t> lo_o(size_t(M) * kFlatDim, 0);
            sim_combine_s1_s2_s3(b, c, d, M, s_cur.data(), hi_c.data(), lo_c.data(), x_entry.data(), mask.data(), hi_o.data(), lo_o.data());
            vn::ref_combine_macro_pass_f32(b, c, M, s_cur.data(), s_cand.data(), x_entry.data(), ref_next.data(), mask.data());
            max_err = 0.0f;
            for (size_t i = 0; i < ref_next.size(); ++i) {
                const float got = vn::unpack24(hi_o[i], lo_o[i]);
                if (mask[i / kFlatDim] == 0u) {
                    CHECK(std::fabs(got - s_cur[i]) < 1.0e-4f);  // keep_prev: kernel writes pack24(sp) (FP24 rel eps ~7.6e-6)
                } else {
                    max_err = std::max(max_err, std::fabs(got - ref_next[i]));
                }
            }
            CHECK(max_err < 4.0e-3f);
        }
    }
}

static void test_metadata_loaders() {
    std::string err;
    // A. Step-232 (keys absent): both loaders, BF16 + F32 -> all flags false, beta_p2=0.0 (0 behavior change).
    for (bool bf16 : {true, false}) {
        const std::string p = write_adapter("step232", bf16, escape_json(kStep232Cfg), true, true, true);
        vn::V4MacroBankHost p2, ref;
        CHECK(vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(p2.loaded && ref.loaded);
        CHECK(p2.beta_anchor == 0.0f && ref.beta_anchor == 0.25f);
        CHECK(!p2.no_combine_anchor && !p2.decouple_reentry_gate && !p2.fix_eta_clamp);
        CHECK(!ref.no_combine_anchor && !ref.decouple_reentry_gate && !ref.fix_eta_clamp);
        vn::V4MicroBankHost w;
        CHECK(vn::load_v4_bank_micro_safetensors(p, w, &err));
        CHECK(w.loaded && w.bank_p2.loaded && w.bank_ref.loaded && w.meta.max_k_macro == 2);
        CHECK(!w.bank_p2.no_combine_anchor && !w.bank_p2.decouple_reentry_gate && !w.bank_p2.fix_eta_clamp);
        CHECK(!w.bank_ref.no_combine_anchor && !w.bank_ref.decouple_reentry_gate && !w.bank_ref.fix_eta_clamp);
        CHECK(w.bank_p2.loop_gate == kLoopGate && w.bank_p2.g_tanh == p2.g_tanh && w.bank_p2.g_tanh == std::tanh(kLoopGate));
        (void)std::remove(p.c_str());
    }
    // B. Session-2 rescue preset -> all three true on BOTH banks via BOTH loaders, beta_p2=0.35 / beta_ref=0.35.
    vn::V4MacroBankHost bf16_p2, f32_p2, bf16_ref, f32_ref;
    for (bool bf16 : {true, false}) {
        const std::string p = write_adapter("session2", bf16, escape_json(kSession2Cfg), true, true, true);
        vn::V4MacroBankHost p2, ref;
        CHECK(vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(p2.no_combine_anchor && p2.decouple_reentry_gate && p2.fix_eta_clamp);
        CHECK(ref.no_combine_anchor && ref.decouple_reentry_gate && ref.fix_eta_clamp);
        CHECK(p2.beta_anchor == 0.35f && ref.beta_anchor == 0.35f);
        vn::V4MicroBankHost w;
        CHECK(vn::load_v4_bank_micro_safetensors(p, w, &err));
        CHECK(w.bank_p2.no_combine_anchor && w.bank_p2.decouple_reentry_gate && w.bank_p2.fix_eta_clamp);
        CHECK(w.bank_ref.no_combine_anchor && w.bank_ref.decouple_reentry_gate && w.bank_ref.fix_eta_clamp);
        CHECK(w.bank_p2.beta_anchor == 0.35f && w.meta.kv_policy == "rtr_ro");
        // Host tensors and folded constants identical across the F32 / BF16 bank paths.
        vn::V4MacroPassConsts c_a, c_b;
        CHECK(vn::prefold_macro_pass(p2, 2, c_a) && vn::prefold_macro_pass(w.bank_p2, 2, c_b));
        CHECK(c_a.eta == c_b.eta && c_a.film_gamma == c_b.film_gamma && c_a.film_beta == c_b.film_beta);
        CHECK(p2.erase0_w == w.bank_p2.erase0_w && p2.reentry_up_w == w.bank_p2.reentry_up_w && p2.tok2_w == w.bank_p2.tok2_w);
        (bf16 ? bf16_p2 : f32_p2) = p2;
        (bf16 ? bf16_ref : f32_ref) = ref;
        (void)std::remove(p.c_str());
    }
    CHECK(bf16_p2.erase0_w == f32_p2.erase0_w && bf16_p2.eta_w == f32_p2.eta_w && bf16_p2.reentry_down_w == f32_p2.reentry_down_w);
    CHECK(bf16_p2.no_combine_anchor == f32_p2.no_combine_anchor && bf16_p2.decouple_reentry_gate == f32_p2.decouple_reentry_gate &&
          bf16_p2.fix_eta_clamp == f32_p2.fix_eta_clamp);
    CHECK(bf16_ref.erase2_w == f32_ref.erase2_w && bf16_ref.tok0_w == f32_ref.tok0_w);
    {
        vn::V4MacroPassConsts ca, cb;
        CHECK(vn::prefold_macro_pass(bf16_p2, 2, ca) && vn::prefold_macro_pass(f32_p2, 2, cb));
        CHECK(ca.eta == cb.eta && ca.cond == cb.cond && ca.erase0_b_folded == cb.erase0_b_folded && ca.tok0_b_folded == cb.tok0_b_folded);
    }
    // C. Malformed tokens -> fail closed to legacy (never enables), beta_p2 still parsed.
    {
        const std::string p = write_adapter("malformed", true, escape_json(kMalformedCfg), false, true, false);
        vn::V4MacroBankHost p2, ref;
        CHECK(vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(p2.loaded && !ref.loaded);
        CHECK(p2.beta_anchor == 0.35f);
        CHECK(!p2.no_combine_anchor && !p2.decouple_reentry_gate && !p2.fix_eta_clamp);
        CHECK(!ref.no_combine_anchor && !ref.decouple_reentry_gate && !ref.fix_eta_clamp);  // absent bank: defaults
        (void)std::remove(p.c_str());
    }
    // D. Partial -> only the explicitly true flag.
    {
        const std::string p = write_adapter("partial", true, escape_json(kPartialCfg), true, true, true);
        vn::V4MacroBankHost p2, ref;
        CHECK(vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(!p2.no_combine_anchor && !p2.decouple_reentry_gate && p2.fix_eta_clamp);
        CHECK(!ref.no_combine_anchor && !ref.decouple_reentry_gate && ref.fix_eta_clamp);
        vn::V4MicroBankHost w;
        CHECK(vn::load_v4_bank_micro_safetensors(p, w, &err));
        CHECK(!w.bank_p2.no_combine_anchor && !w.bank_p2.decouple_reentry_gate && w.bank_p2.fix_eta_clamp);
        const auto s = vn::detail::macro_rescue_scalars(w.bank_p2);
        CHECK(s.combine_anchor == 0.35f && s.erase_gate == w.bank_p2.abs_g_tanh && s.wr_gate == w.bank_p2.g_tanh);
        (void)std::remove(p.c_str());
    }
    // F. No config_json at all (earliest Step-200 adapters) -> loads, all false, beta defaults 0.0 / 0.25.
    {
        const std::string p = write_adapter("nocfg", false, "", true, true, true);
        vn::V4MacroBankHost p2, ref;
        CHECK(vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(p2.beta_anchor == 0.0f && ref.beta_anchor == 0.25f);
        CHECK(!p2.no_combine_anchor && !p2.decouple_reentry_gate && !p2.fix_eta_clamp);
        (void)std::remove(p.c_str());
    }
    // G. Malformed config_json (unparseable) -> loader returns false with an error (never silently legacy/enabled).
    {
        const std::string p = write_adapter("badjson", true, "{broken", false, true, false);
        vn::V4MacroBankHost p2, ref;
        err.clear();
        CHECK(!vn::load_v4_macro_banks_safetensors(p, p2, ref, &err));
        CHECK(!err.empty());
        (void)std::remove(p.c_str());
    }
}

int run_all() {
    test_json_flag_strictness();
    test_rescue_scalars_table();
    test_prefold_eta_parity();
    test_equation_parity_bit_exact();
    test_kernel_equation_simulation();
    test_metadata_loaders();
    return g_checks;
}

} // namespace

int main() {
    const int n = run_all();
    std::printf("test_w82_v4_macro_rescue_cpu: PASS (%d checks) -- rescue=false (Step-232 legacy, bit-identical) + "
                "rescue=true (Session-2 V4 3x2 rtr_ro) parity, metadata BF16/F32, malformed fail-closed\n", n);
    return 0;
}
