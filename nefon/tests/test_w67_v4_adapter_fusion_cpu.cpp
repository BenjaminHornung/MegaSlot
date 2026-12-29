#include "nemochonk_v4_nested_adapter.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace v = hf::nemochonk::v4_nested;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
        }                                                                             \
    } while (0)

struct XorShift64 {
    uint64_t s = 0x5736374141444150ULL;
    float uniform_signed(float scale = 1.0f) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const float u = static_cast<float>(s & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return (u * 2.0f - 1.0f) * scale;
    }
};

float bf16_round(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rb = u + 0x7FFFu + lsb;
    return std::bit_cast<float>(rb & 0xFFFF0000u);
}

bool vec_bit_eq_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    }
    return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx || std::isnan(d)) mx = d;
    }
    return mx;
}

v::V4MicroBankHost make_synthetic_bank_m2_m3() {
    XorShift64 rng;
    v::V4MicroBankHost w{};
    w.loaded = true;
    w.loop_gate = 0.35f;
    w.g_tanh = std::tanh(w.loop_gate);
    w.abs_g_tanh = std::fabs(w.g_tanh);
    for (int i = 0; i < 9; ++i) w.cross_stream[size_t(i)] = rng.uniform_signed(0.06f);

    w.c_mlp0_w.resize(size_t(v::kCondMidDim) * v::kCondRawDim);
    w.c_mlp0_b.resize(v::kCondMidDim);
    w.c_mlp2_w.resize(size_t(v::kCondDim) * v::kCondMidDim);
    w.c_mlp2_b.resize(v::kCondDim);
    w.pair_emb.resize(size_t(v::kNumL3Pairs) * v::kCondDim);
    w.film_w.resize(size_t(2 * v::kDim) * v::kCondDim);
    w.film_b.resize(size_t(2 * v::kDim));
    w.eta_w.resize(v::kCondDim);
    w.eta_b.resize(1);

    auto fill_vec = [&](std::vector<float>& vec, float scale) {
        for (float& x : vec) x = rng.uniform_signed(scale);
    };
    fill_vec(w.c_mlp0_w, 0.25f);
    fill_vec(w.c_mlp0_b, 0.10f);
    fill_vec(w.c_mlp2_w, 0.20f);
    fill_vec(w.c_mlp2_b, 0.10f);
    fill_vec(w.pair_emb, 0.20f);
    fill_vec(w.film_w, 0.05f);
    fill_vec(w.film_b, 0.03f);
    fill_vec(w.eta_w, 0.15f);
    fill_vec(w.eta_b, 0.20f);

    w.erase0_w_full.resize(size_t(v::kMicroHid) * (v::kFlatDim + v::kCondDim));
    w.erase0_b_raw.resize(v::kMicroHid);
    w.erase2_w.resize(size_t(v::kFlatDim) * v::kMicroHid);
    w.erase2_b.resize(v::kFlatDim);
    w.reentry_down_w_full.resize(size_t(v::kMicroRank) * (v::kFlatDim + v::kCondDim));
    w.reentry_up_w.resize(size_t(v::kFlatDim) * v::kMicroRank);
    w.delta_down_w.resize(size_t(v::kMicroRank) * v::kFlatDim);
    w.delta_up_w.resize(size_t(v::kFlatDim) * v::kMicroRank);
    w.tok0_w_full.resize(size_t(v::kMicroHid) * (2 * v::kFlatDim + v::kCondDim));
    w.tok0_b_raw.resize(v::kMicroHid);
    w.tok2_w.resize(size_t(v::kFlatDim) * v::kMicroHid);
    w.tok2_b.resize(v::kFlatDim);

    fill_vec(w.erase0_w_full, 0.015f);
    fill_vec(w.erase0_b_raw, 0.05f);
    fill_vec(w.erase2_w, 0.05f);
    fill_vec(w.erase2_b, 0.10f);
    fill_vec(w.reentry_down_w_full, 0.015f);
    fill_vec(w.reentry_up_w, 0.05f);
    fill_vec(w.delta_down_w, 0.015f);
    fill_vec(w.delta_up_w, 0.05f);
    fill_vec(w.tok0_w_full, 0.010f);
    fill_vec(w.tok0_b_raw, 0.05f);
    fill_vec(w.tok2_w, 0.05f);
    fill_vec(w.tok2_b, 0.08f);

    v::detail::prefold_pass_m2(w);
    return w;
}

// CPU mirror of Wave-67A fused v4_micro_reentry_s1_kernel (snapshot written inside the RMS loop).
void sim_reentry_s1_fused_snap(
    const v::V4MicroBankHost& w,
    int pair_slot,
    int pass_idx,
    int M,
    const uint16_t* hi_in,
    const uint8_t* lo_in,
    const float* f32_in,
    bool is_fp24,
    float* P_out,
    float* er_h_out,
    float* rd_h_out)
{
    const float* er0_b = (pass_idx == 3)
        ? (w.pass_m3.erase0_b_folded.data() + size_t(pair_slot) * v::kMicroHid)
        : (w.erase0_b_folded_m2.data() + size_t(pair_slot) * v::kMicroHid);
    const float* rd_b = (pass_idx == 3)
        ? (w.pass_m3.reentry_down_b_folded.data() + size_t(pair_slot) * v::kMicroRank)
        : (w.reentry_down_b_folded_m2.data() + size_t(pair_slot) * v::kMicroRank);

    std::vector<float> z24(v::kFlatDim);
    for (int m = 0; m < M; ++m) {
        const size_t row_off = size_t(m) * v::kFlatDim;
        float inv[v::kNumStreams]{};
        for (int s = 0; s < v::kNumStreams; ++s) {
            const int base = s * v::kDim;
            float sq_partials[256]{};
            for (int d = 0; d < v::kDim; ++d) {
                const int idx = base + d;
                const float val = is_fp24 ? v::unpack24(hi_in[row_off + idx], lo_in[row_off + idx])
                                          : f32_in[row_off + idx];
                z24[size_t(idx)] = val;
                if (P_out != nullptr) P_out[row_off + idx] = val;
                sq_partials[d % 256] += val * val;
            }
            const float tot = v::detail::block_sum_cpu(sq_partials, /*seq8=*/false);
            inv[s] = 1.0f / std::sqrt(tot / float(v::kDim) + v::kRmsEps);
        }
        for (int r = 0; r < v::kMicroHid; ++r) {
            float acc = 0.0f;
            const float* row = w.erase0_w.data() + size_t(r) * v::kFlatDim;
            for (int s = 0; s < v::kNumStreams; ++s) {
                for (int d = 0; d < v::kDim; ++d) {
                    const int idx = s * v::kDim + d;
                    acc += row[idx] * (z24[size_t(idx)] * inv[s]);
                }
            }
            er_h_out[size_t(m) * v::kMicroHid + r] = v::detail::silu_f32(acc + er0_b[r]);
        }
        for (int r = 0; r < v::kMicroRank; ++r) {
            float acc = 0.0f;
            const float* row = w.reentry_down_w.data() + size_t(r) * v::kFlatDim;
            for (int s = 0; s < v::kNumStreams; ++s) {
                for (int d = 0; d < v::kDim; ++d) {
                    const int idx = s * v::kDim + d;
                    acc += row[idx] * (z24[size_t(idx)] * inv[s]);
                }
            }
            rd_h_out[size_t(m) * v::kMicroRank + r] = v::detail::silu_f32(acc + rd_b[r]);
        }
    }
}

// CPU mirror of Wave-67A v4_micro_reentry_s2_kernel (same-anchor sb = p, single pack24, fused wr_read).
void sim_reentry_s2_fused_read(
    const v::V4MicroBankHost& w,
    int M,
    const float* P_in,
    const float* er_h,
    const float* rd_h,
    bool is_fp24,
    bool same_anchor,
    uint16_t* hi_out,
    uint8_t* lo_out,
    float* f32_out,
    const float* read_logit,
    const float* norm_w,
    float* d_mixed_out,
    float norm_eps)
{
    const bool fused_read = (d_mixed_out != nullptr && read_logit != nullptr);
    float r1[v::kNumStreams]{};
    if (fused_read) {
        for (int s = 0; s < v::kNumStreams; ++s) r1[s] = v::detail::sigmoid_f32(read_logit[s]);
    }
    std::vector<float> z24(v::kFlatDim);
    for (int m = 0; m < M; ++m) {
        const size_t row_off = size_t(m) * v::kFlatDim;
        const float* sc = P_in + row_off;
        const float* eh = er_h + size_t(m) * v::kMicroHid;
        const float* rh = rd_h + size_t(m) * v::kMicroRank;
        float cscale[v::kNumStreams]{};
        for (int s = 0; s < v::kNumStreams; ++s) {
            const int base = s * v::kDim;
            float b_sq = 0.0f;
            float w_sq = 0.0f;
            for (int d = 0; d < v::kDim; ++d) {
                const int idx = base + d;
                const float sb = same_anchor
                    ? sc[idx]
                    : ((1.0f - v::kBetaAnchor) * sc[idx] + v::kBetaAnchor * sc[idx]);
                float wr = 0.0f;
                const float* ru_row = w.reentry_up_w.data() + size_t(idx) * v::kMicroRank;
                for (int r = 0; r < v::kMicroRank; ++r) wr += ru_row[r] * rh[r];
                b_sq += sb * sb;
                w_sq += wr * wr;
            }
            const float b_norm = std::fmax(std::sqrt(b_sq), v::kRmsEps);
            const float w_norm = std::fmax(std::sqrt(w_sq), v::kRmsEps);
            cscale[s] = std::fmin(1.0f, (v::kRldMax * b_norm) / w_norm) * w.g_tanh;
        }
        float sq_partials[256]{};
        for (int d = 0; d < v::kDim; ++d) {
            float v3[v::kNumStreams]{};
            for (int s = 0; s < v::kNumStreams; ++s) {
                const int idx = s * v::kDim + d;
                const float sb = same_anchor
                    ? sc[idx]
                    : ((1.0f - v::kBetaAnchor) * sc[idx] + v::kBetaAnchor * sc[idx]);
                float wr = 0.0f;
                const float* ru_row = w.reentry_up_w.data() + size_t(idx) * v::kMicroRank;
                for (int r = 0; r < v::kMicroRank; ++r) wr += ru_row[r] * rh[r];
                float ea = w.erase2_b[size_t(idx)];
                const float* e2_row = w.erase2_w.data() + size_t(idx) * v::kMicroHid;
                for (int r = 0; r < v::kMicroHid; ++r) ea += e2_row[r] * eh[r];
                const float beta_e = v::detail::sigmoid_f32(ea) * w.abs_g_tanh;
                const float value = (1.0f - beta_e) * sb + wr * cscale[s];
                if (is_fp24) {
                    uint16_t h = 0;
                    uint8_t l = 0;
                    v::pack24(value, h, l);
                    hi_out[row_off + idx] = h;
                    lo_out[row_off + idx] = l;
                    const float rv = v::unpack24(h, l);
                    z24[size_t(idx)] = rv;
                    v3[s] = rv;
                } else {
                    f32_out[row_off + idx] = value;
                    z24[size_t(idx)] = value;
                    v3[s] = value;
                }
            }
            if (fused_read) {
                float mix = 0.0f;
                for (int s = 0; s < v::kNumStreams; ++s) mix = std::fma(r1[s], v3[s], mix);
                sq_partials[d % 256] = std::fma(mix, mix, sq_partials[d % 256]);
            }
        }
        if (fused_read) {
            const float tot = v::detail::block_sum_cpu(sq_partials, /*seq8=*/true);
            const float inv = 1.0f / std::sqrt(tot / float(v::kDim) + norm_eps);
            for (int d = 0; d < v::kDim; ++d) {
                float mix = 0.0f;
                for (int s = 0; s < v::kNumStreams; ++s) {
                    mix = std::fma(r1[s], z24[size_t(s * v::kDim + d)], mix);
                }
                d_mixed_out[size_t(m) * v::kDim + d] = mix * inv * (norm_w != nullptr ? norm_w[d] : 1.0f);
            }
        }
    }
}

void test_fusion1_snapshot_in_reentry_s1(const v::V4MicroBankHost& w) {
    XorShift64 rng;
    float worst_act = 0.0f;
    for (int is_bf16 : {0, 1}) {
        for (int pass_idx : {2, 3}) {
            for (int M : {1, 4, 8}) {
                const int ps = (M + pass_idx) % v::kNumL3Pairs;
                const size_t n = size_t(M) * v::kFlatDim;
                std::vector<uint16_t> hi(n);
                std::vector<uint8_t> lo(n);
                std::vector<float> f32_in(n);
                for (size_t i = 0; i < n; ++i) {
                    float val = rng.uniform_signed(1.5f);
                    if (is_bf16) val = bf16_round(val);
                    f32_in[i] = val;
                    v::pack24(val, hi[i], lo[i]);
                }

                // FP24 path: unfused snapshot + prepare vs fused s1 snapshot.
                std::vector<float> p_ref(n, -1.0f), p_got(n, -2.0f);
                v::ref_snapshot_fp24(hi.data(), lo.data(), p_ref.data(), M);
                std::vector<float> er_got(size_t(M) * v::kMicroHid), rd_got(size_t(M) * v::kMicroRank);
                sim_reentry_s1_fused_snap(w, ps, pass_idx, M, hi.data(), lo.data(), nullptr, true,
                                          p_got.data(), er_got.data(), rd_got.data());
                CHECK(vec_bit_eq_f32(p_got, p_ref), "fusion1 FP24 snapshot P_out is bit-exact");

                // Unfused hidden activations reference (float64 accumulation inside ref).
                const float* er0_b = (pass_idx == 3)
                    ? (w.pass_m3.erase0_b_folded.data() + size_t(ps) * v::kMicroHid)
                    : (w.erase0_b_folded_m2.data() + size_t(ps) * v::kMicroHid);
                const float* rd_b = (pass_idx == 3)
                    ? (w.pass_m3.reentry_down_b_folded.data() + size_t(ps) * v::kMicroRank)
                    : (w.reentry_down_b_folded_m2.data() + size_t(ps) * v::kMicroRank);
                std::vector<float> er_ref(size_t(M) * v::kMicroHid), rd_ref(size_t(M) * v::kMicroRank);
                std::vector<float> norm(v::kFlatDim);
                for (int m = 0; m < M; ++m) {
                    v::detail::rms_norm_streams_cpu(p_ref.data() + size_t(m) * v::kFlatDim, norm.data());
                    for (int r = 0; r < v::kMicroHid; ++r) {
                        double acc = double(er0_b[r]);
                        const float* row = w.erase0_w.data() + size_t(r) * v::kFlatDim;
                        for (int c = 0; c < v::kFlatDim; ++c) acc += double(row[c]) * double(norm[size_t(c)]);
                        er_ref[size_t(m) * v::kMicroHid + r] = v::detail::silu_f32(static_cast<float>(acc));
                    }
                    for (int r = 0; r < v::kMicroRank; ++r) {
                        double acc = double(rd_b[r]);
                        const float* row = w.reentry_down_w.data() + size_t(r) * v::kFlatDim;
                        for (int c = 0; c < v::kFlatDim; ++c) acc += double(row[c]) * double(norm[size_t(c)]);
                        rd_ref[size_t(m) * v::kMicroRank + r] = v::detail::silu_f32(static_cast<float>(acc));
                    }
                }
                const float e_err = max_abs_diff(er_got, er_ref);
                const float r_err = max_abs_diff(rd_got, rd_ref);
                worst_act = std::max(worst_act, std::max(e_err, r_err));
                CHECK(e_err <= 1e-5f && r_err <= 1e-5f, "fusion1 FP24 hidden activations <= 1e-5");

                // FP32 path (BF16-rounded and general FP32).
                std::vector<float> p32_got(n, -3.0f), er32(size_t(M) * v::kMicroHid), rd32(size_t(M) * v::kMicroRank);
                sim_reentry_s1_fused_snap(w, ps, pass_idx, M, nullptr, nullptr, f32_in.data(), false,
                                          p32_got.data(), er32.data(), rd32.data());
                CHECK(vec_bit_eq_f32(p32_got, f32_in), "fusion1 FP32 snapshot P_out is bit-exact");
            }
        }
    }
    std::printf("[INFO] fusion1 snapshot-in-reentry-s1 worst_act_err=%.3e\n", worst_act);
}

void test_fusion2_reentry_s2_clean_and_fused_read(const v::V4MicroBankHost& w) {
    XorShift64 rng;
    std::vector<float> nw(v::kDim);
    for (float& x : nw) x = 0.7f + rng.uniform_signed(0.3f);
    const float rl[v::kNumStreams] = {0.25f, -0.4f, 0.7f};
    const float eps = v::kRmsEps;

    float worst_out = 0.0f;
    float worst_mix = 0.0f;
    for (int is_bf16 : {0, 1}) {
        for (int pass_idx : {2, 3}) {
            for (int M : {1, 4, 8}) {
                const int ps = (M * 2 + pass_idx) % v::kNumL3Pairs;
                const size_t n = size_t(M) * v::kFlatDim;
                const size_t nh = size_t(M) * v::kDim;

                std::vector<uint16_t> in_hi(n), out_hi_ref(n), out_hi_got(n);
                std::vector<uint8_t> in_lo(n), out_lo_ref(n), out_lo_got(n);
                std::vector<float> p_in(n), p_out(n), out_f32(n), out_f32_ref(n);
                for (size_t i = 0; i < n; ++i) {
                    float val = rng.uniform_signed(1.2f);
                    if (is_bf16) val = bf16_round(val);
                    v::pack24(val, in_hi[i], in_lo[i]);
                    p_in[i] = v::unpack24(in_hi[i], in_lo[i]);
                }

                // Run Fusion 1 + Fusion 2 (same-anchor sb=p + single pack24 + z24 LDS fused wr_read).
                std::vector<float> er_h(size_t(M) * v::kMicroHid), rd_h(size_t(M) * v::kMicroRank);
                std::vector<float> mix_got(nh), mix_ref(nh), mix_s2_dup(nh);
                sim_reentry_s1_fused_snap(w, ps, pass_idx, M, in_hi.data(), in_lo.data(), nullptr, true,
                                          p_out.data(), er_h.data(), rd_h.data());
                sim_reentry_s2_fused_read(w, M, p_out.data(), er_h.data(), rd_h.data(), true, true,
                                          out_hi_got.data(), out_lo_got.data(), nullptr,
                                          rl, nw.data(), mix_got.data(), eps);
                // Compare against duplicate (P_in, P_in) (1-0.25)*p+0.25*p path.
                sim_reentry_s2_fused_read(w, M, p_out.data(), er_h.data(), rd_h.data(), true, false,
                                          out_hi_ref.data(), out_lo_ref.data(), nullptr,
                                          rl, nw.data(), mix_s2_dup.data(), eps);

                // Compare against official unfused CPU reference + ref_wr_read_fp24.
                std::vector<float> unfused_y(n);
                std::vector<uint16_t> unf_hi(n);
                std::vector<uint8_t> unf_lo(n);
                v::ref_prepare_micro_pass_f32(w, pass_idx, ps, M, p_in.data(), p_in.data(), unfused_y.data());
                for (size_t i = 0; i < n; ++i) v::pack24(unfused_y[i], unf_hi[i], unf_lo[i]);
                for (int m = 0; m < M; ++m) {
                    v::ref_wr_read_fp24(unf_hi.data() + size_t(m) * v::kFlatDim,
                                        unf_lo.data() + size_t(m) * v::kFlatDim,
                                        rl, nw.data(), mix_ref.data() + size_t(m) * v::kDim, eps, true);
                }

                std::vector<float> got_unpacked(n), ref_unpacked(n), dup_unpacked(n);
                for (size_t i = 0; i < n; ++i) {
                    got_unpacked[i] = v::unpack24(out_hi_got[i], out_lo_got[i]);
                    ref_unpacked[i] = v::unpack24(unf_hi[i], unf_lo[i]);
                    dup_unpacked[i] = v::unpack24(out_hi_ref[i], out_lo_ref[i]);
                }

                const float d_out = max_abs_diff(got_unpacked, ref_unpacked);
                const float d_dup = max_abs_diff(got_unpacked, dup_unpacked);
                const float d_mix = max_abs_diff(mix_got, mix_ref);
                const float d_mix_dup = max_abs_diff(mix_got, mix_s2_dup);
                worst_out = std::max(worst_out, std::max(d_out, d_dup));
                worst_mix = std::max(worst_mix, std::max(d_mix, d_mix_dup));
                // Same-anchor (sb = p) vs duplicate (P_in, P_in) (0.75*p + 0.25*p) uses identical FP32 s1 activations:
                CHECK(d_dup <= 1e-5f, "fusion2 FP24 same-anchor vs duplicate (P_in,P_in) <= 1e-5");
                CHECK(d_mix_dup <= 1e-5f, "fusion2 FP24 fused wr_read same-anchor vs duplicate <= 1e-5");
                // FP32 s1/s2 vs FP64 ref quantized to FP24 (1 FP24 LSB around |x| in [1,2) is 2^-15 = 3.052e-5).
                CHECK(d_out <= 3.1e-5f, "fusion2 FP24 vs FP64-ref quantized <= 1 FP24 ULP");
                CHECK(d_mix <= 3.1e-5f, "fusion2 FP24 fused wr_read vs FP64-ref quantized <= 1 FP24 ULP");
                if (d_dup > 0.0f || d_mix_dup > 0.0f || d_out > 1e-5f) {
                    std::printf("[DIAG] bf16=%d pass=%d M=%d d_dup=%.3e d_mix_dup=%.3e d_out=%.3e d_mix=%.3e\n",
                                is_bf16, pass_idx, M, d_dup, d_mix_dup, d_out, d_mix);
                }

                // Also verify ref_reentry_single_fp24_fused(..., pass_idx) bit-exact vs ref_wr_read_fp24.
                std::vector<uint16_t> s_hi(n);
                std::vector<uint8_t> s_lo(n);
                std::vector<float> s_p(n), s_mix(nh);
                v::ref_reentry_single_fp24_fused(
                    w, ps, M, in_hi.data(), in_lo.data(), s_p.data(), s_hi.data(), s_lo.data(),
                    rl, nw.data(), s_mix.data(), eps, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, pass_idx);
                CHECK(vec_bit_eq_f32(s_p, p_in), "fusion2 single-CTA snapshot bit-exact");
                CHECK(s_hi == unf_hi && s_lo == unf_lo && vec_bit_eq_f32(s_mix, mix_ref),
                      "fusion2 single-CTA reentry+wr_read bit-exact for k_micro=2,3");

                // Verify FP32 same-anchor + fused wr_read.
                std::vector<float> mix32_got(nh), mix32_ref(nh);
                sim_reentry_s2_fused_read(w, M, p_in.data(), er_h.data(), rd_h.data(), false, true,
                                          nullptr, nullptr, out_f32.data(), rl, nw.data(), mix32_got.data(), eps);
                for (int m = 0; m < M; ++m) {
                    v::ref_wr_read_f32(unfused_y.data() + size_t(m) * v::kFlatDim,
                                       rl, nw.data(), mix32_ref.data() + size_t(m) * v::kDim, eps, true);
                }
                CHECK(max_abs_diff(out_f32, unfused_y) <= 1e-5f && max_abs_diff(mix32_got, mix32_ref) <= 1e-5f,
                      "fusion2 FP32 same-anchor + fused wr_read <= 1e-5");
            }
        }
    }
    std::printf("[INFO] fusion2 reentry-s2 clean+read worst_out=%.3e worst_mix=%.3e\n", worst_out, worst_mix);
}

void test_fusion3_combine_s2_dual_read(const v::V4MicroBankHost& w) {
    XorShift64 rng;
    std::vector<float> nw1(v::kDim), nw2(v::kDim);
    for (float& x : nw1) x = 0.8f + rng.uniform_signed(0.25f);
    for (float& x : nw2) x = 0.6f + rng.uniform_signed(0.25f);
    const float rl1[v::kNumStreams] = {-0.3f, 0.5f, 0.1f};
    const float rl2[v::kNumStreams] = {0.6f, -0.2f, -0.4f};
    const float eps = v::kRmsEps;

    float worst_out = 0.0f;
    float worst_o1 = 0.0f;
    float worst_o2 = 0.0f;
    int skip_hits = 0;

    for (int is_bf16 : {0, 1}) {
        for (int pass_idx : {2, 3}) {
            for (int M : {1, 4, 8}) {
                const int ps = (M * 5 + pass_idx) % v::kNumL3Pairs;
                const size_t n = size_t(M) * v::kFlatDim;
                const size_t nh = size_t(M) * v::kDim;

                std::vector<float> p_in(n), q_unpacked(n);
                std::vector<uint16_t> q_hi(n);
                std::vector<uint8_t> q_lo(n);
                for (size_t i = 0; i < n; ++i) {
                    float pv = rng.uniform_signed(1.0f);
                    float qv = rng.uniform_signed(1.0f);
                    if (is_bf16) {
                        pv = bf16_round(pv);
                        qv = bf16_round(qv);
                    }
                    p_in[i] = pv;
                    v::pack24(qv, q_hi[i], q_lo[i]);
                    q_unpacked[i] = v::unpack24(q_hi[i], q_lo[i]);
                }

                for (bool seq_red : {true, false}) {
                    for (int dual : {0, 1}) {
                        // Unfused sequence: ref_combine_micro_pass_f32 -> pack24 -> ref_wr_read_fp24 (1 or 2).
                        std::vector<float> ref_y(n);
                        v::ref_combine_micro_pass_f32(w, pass_idx, ps, M, p_in.data(), q_unpacked.data(),
                                                      p_in.data(), ref_y.data());
                        std::vector<uint16_t> ref_hi(n);
                        std::vector<uint8_t> ref_lo(n);
                        for (size_t i = 0; i < n; ++i) v::pack24(ref_y[i], ref_hi[i], ref_lo[i]);

                        std::vector<float> ref_o1(nh), ref_o2(nh, 0.0f);
                        for (int m = 0; m < M; ++m) {
                            v::ref_wr_read_fp24(ref_hi.data() + size_t(m) * v::kFlatDim,
                                                ref_lo.data() + size_t(m) * v::kFlatDim,
                                                rl1, nw1.data(), ref_o1.data() + size_t(m) * v::kDim, eps, seq_red);
                            if (dual) {
                                v::ref_wr_read_fp24(ref_hi.data() + size_t(m) * v::kFlatDim,
                                                    ref_lo.data() + size_t(m) * v::kFlatDim,
                                                    rl2, nw2.data(), ref_o2.data() + size_t(m) * v::kDim, eps, seq_red);
                            }
                        }

                        // Fused sequence (pass_idx = 2 or 3).
                        std::vector<uint16_t> got_hi = q_hi;
                        std::vector<uint8_t> got_lo = q_lo;
                        std::vector<float> got_o1(nh, -1.0f), got_o2(nh, -2.0f);
                        v::ref_combine_single_fp24_fused_dual_read(
                            w, ps, M, p_in.data(), got_hi.data(), got_lo.data(),
                            0.0f, nullptr,
                            rl1, nw1.data(), got_o1.data(),
                            dual ? rl2 : nullptr, dual ? nw2.data() : nullptr, dual ? got_o2.data() : nullptr,
                            eps, seq_red, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, pass_idx);

                        std::vector<float> got_u(n), ref_u(n);
                        for (size_t i = 0; i < n; ++i) {
                            got_u[i] = v::unpack24(got_hi[i], got_lo[i]);
                            ref_u[i] = v::unpack24(ref_hi[i], ref_lo[i]);
                        }
                        worst_out = std::max(worst_out, max_abs_diff(got_u, ref_u));
                        worst_o1 = std::max(worst_o1, max_abs_diff(got_o1, ref_o1));
                        if (dual) worst_o2 = std::max(worst_o2, max_abs_diff(got_o2, ref_o2));

                        CHECK(got_hi == ref_hi && got_lo == ref_lo, "fusion3 FP24 combine output bit-exact");
                        CHECK(vec_bit_eq_f32(got_o1, ref_o1), "fusion3 FP24 fused read1 bit-exact");
                        if (dual) {
                            CHECK(vec_bit_eq_f32(got_o2, ref_o2), "fusion3 FP24 fused read2 bit-exact");
                        } else {
                            CHECK(got_o2[0] == -2.0f, "fusion3 single-read leaves out2 untouched");
                        }
                    }
                }

                // Also verify micro_skip_tau=0.995 skip path preserves P_in and emits valid dual reads.
                if (pass_idx == 2) {
                    std::vector<uint16_t> sk_hi = q_hi;
                    std::vector<uint8_t> sk_lo = q_lo;
                    std::vector<uint8_t> flags(size_t(M), 0u);
                    std::vector<float> sk_o1(nh), sk_o2(nh), ref_o1(nh), ref_o2(nh);
                    v::ref_combine_single_fp24_fused_dual_read(
                        w, ps, M, p_in.data(), sk_hi.data(), sk_lo.data(),
                        0.995f, flags.data(), rl1, nw1.data(), sk_o1.data(), rl2, nw2.data(), sk_o2.data(),
                        eps, true, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, 2);
                    for (int m = 0; m < M; ++m) {
                        if (flags[size_t(m)]) ++skip_hits;
                        v::ref_wr_read_fp24(sk_hi.data() + size_t(m) * v::kFlatDim,
                                            sk_lo.data() + size_t(m) * v::kFlatDim,
                                            rl1, nw1.data(), ref_o1.data() + size_t(m) * v::kDim, eps, true);
                        v::ref_wr_read_fp24(sk_hi.data() + size_t(m) * v::kFlatDim,
                                            sk_lo.data() + size_t(m) * v::kFlatDim,
                                            rl2, nw2.data(), ref_o2.data() + size_t(m) * v::kDim, eps, true);
                    }
                    CHECK(vec_bit_eq_f32(sk_o1, ref_o1) && vec_bit_eq_f32(sk_o2, ref_o2),
                          "fusion3 micro-skip path emits bit-exact dual reads");
                }
            }
        }
    }
    CHECK(skip_hits > 0, "fusion3 micro-skip exercised at least once");
    std::printf("[INFO] fusion3 combine-s2 dual-read worst_out=%.3e worst_o1=%.3e worst_o2=%.3e skip_hits=%d\n",
                worst_out, worst_o1, worst_o2, skip_hits);
}

void test_full_kmicro_2_and_3_chain(const v::V4MicroBankHost& w) {
    XorShift64 rng;
    std::vector<float> nw1(v::kDim), nw2(v::kDim);
    for (float& x : nw1) x = 0.9f + rng.uniform_signed(0.2f);
    for (float& x : nw2) x = 0.7f + rng.uniform_signed(0.2f);
    const float rl1[v::kNumStreams] = {0.1f, -0.3f, 0.4f};
    const float rl2[v::kNumStreams] = {-0.2f, 0.5f, 0.2f};

    for (int k_micro : {2, 3}) {
        for (int M : {1, 4, 8}) {
            const size_t n = size_t(M) * v::kFlatDim;
            const size_t nh = size_t(M) * v::kDim;
            std::vector<uint16_t> hi_ref(n), hi_got(n);
            std::vector<uint8_t> lo_ref(n), lo_got(n);
            for (size_t i = 0; i < n; ++i) {
                const float x = bf16_round(rng.uniform_signed(0.9f));
                v::pack24(x, hi_ref[i], lo_ref[i]);
            }
            hi_got = hi_ref;
            lo_got = lo_ref;

            std::vector<float> o1_ref(nh), o2_ref(nh), o1_got(nh), o2_got(nh);
            const int ps = (k_micro + M) % v::kNumL3Pairs;

            for (int pass = 2; pass <= k_micro; ++pass) {
                const bool last = (pass == k_micro);
                // Unfused chain
                std::vector<float> p_ref(n), y_ref(n);
                v::ref_snapshot_fp24(hi_ref.data(), lo_ref.data(), p_ref.data(), M);
                v::ref_prepare_micro_pass_f32(w, pass, ps, M, p_ref.data(), p_ref.data(), y_ref.data());
                for (size_t i = 0; i < n; ++i) v::pack24(y_ref[i], hi_ref[i], lo_ref[i]);
                for (size_t i = 0; i < n; ++i) y_ref[i] = v::unpack24(hi_ref[i], lo_ref[i]);
                // Simulated pair forward shift
                for (size_t i = 0; i < n; ++i) {
                    const float c = y_ref[i] * 0.98f + 0.01f;
                    v::pack24(c, hi_ref[i], lo_ref[i]);
                    y_ref[i] = v::unpack24(hi_ref[i], lo_ref[i]);
                }
                v::ref_combine_micro_pass_f32(w, pass, ps, M, p_ref.data(), y_ref.data(), p_ref.data(), y_ref.data());
                for (size_t i = 0; i < n; ++i) v::pack24(y_ref[i], hi_ref[i], lo_ref[i]);
                if (last) {
                    for (int m = 0; m < M; ++m) {
                        v::ref_wr_read_fp24(hi_ref.data() + size_t(m) * v::kFlatDim,
                                            lo_ref.data() + size_t(m) * v::kFlatDim,
                                            rl1, nw1.data(), o1_ref.data() + size_t(m) * v::kDim, v::kRmsEps, true);
                        v::ref_wr_read_fp24(hi_ref.data() + size_t(m) * v::kFlatDim,
                                            lo_ref.data() + size_t(m) * v::kFlatDim,
                                            rl2, nw2.data(), o2_ref.data() + size_t(m) * v::kDim, v::kRmsEps, true);
                    }
                }

                // Fused chain
                std::vector<float> p_got(n), mx_got(nh);
                v::ref_reentry_single_fp24_fused(
                    w, ps, M, hi_got.data(), lo_got.data(), p_got.data(), hi_got.data(), lo_got.data(),
                    rl1, nw1.data(), mx_got.data(), v::kRmsEps, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, pass);
                CHECK(vec_bit_eq_f32(p_got, p_ref), "chain snapshot P_out bit-exact");
                for (size_t i = 0; i < n; ++i) {
                    const float c = v::unpack24(hi_got[i], lo_got[i]) * 0.98f + 0.01f;
                    v::pack24(c, hi_got[i], lo_got[i]);
                }
                v::ref_combine_single_fp24_fused_dual_read(
                    w, ps, M, p_got.data(), hi_got.data(), lo_got.data(),
                    0.0f, nullptr,
                    last ? rl1 : nullptr, last ? nw1.data() : nullptr, last ? o1_got.data() : nullptr,
                    last ? rl2 : nullptr, last ? nw2.data() : nullptr, last ? o2_got.data() : nullptr,
                    v::kRmsEps, true, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, pass);
            }

            CHECK(hi_got == hi_ref && lo_got == lo_ref, "full k_micro=2,3 chain planes bit-exact");
            CHECK(max_abs_diff(o1_got, o1_ref) <= 1e-5f && max_abs_diff(o2_got, o2_ref) <= 1e-5f,
                  "full k_micro=2,3 chain dual read <= 1e-5");
        }
    }
}

void test_astra_audit_regressions(const v::V4MicroBankHost& base) {
    // 1. P1: Pass-3 CPU reference (gate_hidden / micro_gate_max / ref_combine_single_fp24_fused_dual_read)
    //    MUST select pass_m3.tok0_b_folded when pass_idx == 3 (distinct from tok0_b_folded_m2).
    {
        v::V4MicroBankHost w = base;
        // Construct weights where tok0_b alone flips the sigmoid gate max between skip (low) and run (high).
        std::fill(w.tok0_w.begin(), w.tok0_w.end(), 0.0f);
        std::fill(w.tok2_w.begin(), w.tok2_w.end(), 1.0f);
        std::fill(w.tok2_b.begin(), w.tok2_b.end(), -6.0f);
        std::fill(w.tok0_b_folded_m2.begin(), w.tok0_b_folded_m2.end(), -10.0f);      // silu(-10) ~ 0 -> logit=-6 -> sigmoid ~ 0.0025 (skip)
        std::fill(w.pass_m3.tok0_b_folded.begin(), w.pass_m3.tok0_b_folded.end(), 4.0f); // silu(4) ~ 3.93 -> logit > 0 -> sigmoid ~ 1.0 (run)

        const int ps = 2;
        const int M = 2;
        const size_t n = size_t(M) * v::kFlatDim;
        const size_t nh = size_t(M) * v::kDim;
        std::vector<float> p_in(n, 0.25f);
        std::vector<uint16_t> hi2(n), hi3(n);
        std::vector<uint8_t> lo2(n), lo3(n);
        for (size_t i = 0; i < n; ++i) {
            v::pack24(0.75f, hi2[i], lo2[i]);
            v::pack24(0.75f, hi3[i], lo3[i]);
        }
        const float g2 = v::micro_gate_max(w, ps, p_in.data(), 2);
        const float g3 = v::micro_gate_max(w, ps, p_in.data(), 3);
        CHECK(g2 < 0.05f, "astra P1: pass_idx=2 micro_gate_max uses M2 bias (skips)");
        CHECK(g3 > 0.95f, "astra P1: pass_idx=3 micro_gate_max uses M3 bias (does not skip)");

        std::vector<uint8_t> fl2(size_t(M), 0xAAu), fl3(size_t(M), 0xAAu);
        std::vector<float> o1_2(nh), o1_3(nh);
        const float rl[v::kNumStreams] = {0.1f, 0.2f, 0.3f};
        v::ref_combine_single_fp24_fused_dual_read(
            w, ps, M, p_in.data(), hi2.data(), lo2.data(), 0.5f, fl2.data(),
            rl, nullptr, o1_2.data(), nullptr, nullptr, nullptr, v::kRmsEps, true,
            nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, 2);
        v::ref_combine_single_fp24_fused_dual_read(
            w, ps, M, p_in.data(), hi3.data(), lo3.data(), 0.5f, fl3.data(),
            rl, nullptr, o1_3.data(), nullptr, nullptr, nullptr, v::kRmsEps, true,
            nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, 3);
        CHECK(fl2[0] == 1u && fl2[1] == 1u, "astra P1: pass_idx=2 skips via M2 gate bias");
        CHECK(fl3[0] == 0u && fl3[1] == 0u, "astra P1: pass_idx=3 runs via M3 gate bias");
    }

    // 2. P1: All-zero gate early-stop with NaN/poisoned P_in must NOT touch X_1, must NOT read stale P,
    //    and must still emit bit-exact trailing read(s).
    {
        const int ps = 1;
        const int M = 4;
        const size_t n = size_t(M) * v::kFlatDim;
        const size_t nh = size_t(M) * v::kDim;
        std::vector<float> stale_p(n, std::numeric_limits<float>::quiet_NaN());
        std::vector<uint16_t> x1_hi(n), got_hi(n);
        std::vector<uint8_t> x1_lo(n), got_lo(n);
        XorShift64 rng;
        for (size_t i = 0; i < n; ++i) v::pack24(rng.uniform_signed(1.0f), x1_hi[i], x1_lo[i]);
        got_hi = x1_hi;
        got_lo = x1_lo;
        std::vector<uint8_t> skip_fl(size_t(M), 0x5Au);
        const float rl1[v::kNumStreams] = {0.3f, -0.4f, 0.2f};
        const float rl2[v::kNumStreams] = {-0.2f, 0.1f, 0.5f};
        std::vector<float> nw1(v::kDim, 1.25f), nw2(v::kDim, 0.75f);
        std::vector<float> exp_o1(nh), exp_o2(nh), got_o1(nh, -7.0f), got_o2(nh, -9.0f);
        for (int m = 0; m < M; ++m) {
            v::ref_wr_read_fp24(x1_hi.data() + size_t(m) * v::kFlatDim,
                                x1_lo.data() + size_t(m) * v::kFlatDim,
                                rl1, nw1.data(), exp_o1.data() + size_t(m) * v::kDim, v::kRmsEps, true);
            v::ref_wr_read_fp24(x1_hi.data() + size_t(m) * v::kFlatDim,
                                x1_lo.data() + size_t(m) * v::kFlatDim,
                                rl2, nw2.data(), exp_o2.data() + size_t(m) * v::kDim, v::kRmsEps, true);
        }
        const int32_t es_on = 1;
        v::ref_combine_single_fp24_fused_dual_read(
            base, ps, M, stale_p.data(), got_hi.data(), got_lo.data(),
            0.99f, skip_fl.data(),
            rl1, nw1.data(), got_o1.data(),
            rl2, nw2.data(), got_o2.data(),
            v::kRmsEps, true, nullptr, nullptr, nullptr, nullptr, 0.0f, &es_on, 3);
        CHECK(got_hi == x1_hi && got_lo == x1_lo, "astra P1 es=1: X_1 untouched despite NaN stale P");
        CHECK(skip_fl == std::vector<uint8_t>(size_t(M), 0x5Au), "astra P1 es=1: skip flags untouched");
        CHECK(vec_bit_eq_f32(got_o1, exp_o1) && vec_bit_eq_f32(got_o2, exp_o2),
              "astra P1 es=1: trailing dual reads bit-exact with no NaN leakage from stale P");
    }

    // 3. P2: Optional norm_w == nullptr emits requested mixed output using identity norm (1.0f).
    {
        const int ps = 0;
        const int M = 2;
        const size_t n = size_t(M) * v::kFlatDim;
        const size_t nh = size_t(M) * v::kDim;
        XorShift64 rng;
        std::vector<uint16_t> in_hi(n), out_hi_got(n), out_hi_ref(n);
        std::vector<uint8_t> in_lo(n), out_lo_got(n), out_lo_ref(n);
        for (size_t i = 0; i < n; ++i) v::pack24(rng.uniform_signed(0.8f), in_hi[i], in_lo[i]);
        const float rl[v::kNumStreams] = {0.2f, -0.5f, 0.4f};
        std::vector<float> p_out(n), er_h(size_t(M) * v::kMicroHid), rd_h(size_t(M) * v::kMicroRank);
        std::vector<float> mix_got(nh, -123.0f), mix_ref(nh, -456.0f), p_ref(n);
        sim_reentry_s1_fused_snap(base, ps, 2, M, in_hi.data(), in_lo.data(), nullptr, true,
                                  p_out.data(), er_h.data(), rd_h.data());
        sim_reentry_s2_fused_read(base, M, p_out.data(), er_h.data(), rd_h.data(), true, true,
                                  out_hi_got.data(), out_lo_got.data(), nullptr,
                                  rl, nullptr, mix_got.data(), v::kRmsEps);
        std::vector<float> unit_nw(v::kDim, 1.0f);
        std::vector<float> mix_unit(nh);
        sim_reentry_s2_fused_read(base, M, p_out.data(), er_h.data(), rd_h.data(), true, true,
                                  out_hi_ref.data(), out_lo_ref.data(), nullptr,
                                  rl, unit_nw.data(), mix_unit.data(), v::kRmsEps);
        CHECK(mix_got[0] != -123.0f && vec_bit_eq_f32(mix_got, mix_unit),
              "astra P2: norm_w==nullptr emits bit-exact identity-normalized mixed output");

        v::ref_reentry_single_fp24_fused(
            base, ps, M, in_hi.data(), in_lo.data(), p_ref.data(), out_hi_ref.data(), out_lo_ref.data(),
            rl, nullptr, mix_ref.data(), v::kRmsEps, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, 2);
        std::vector<float> exp_wr(nh);
        for (int m = 0; m < M; ++m) {
            v::ref_wr_read_fp24(out_hi_ref.data() + size_t(m) * v::kFlatDim,
                                out_lo_ref.data() + size_t(m) * v::kFlatDim,
                                rl, nullptr, exp_wr.data() + size_t(m) * v::kDim, v::kRmsEps, true);
        }
        CHECK(vec_bit_eq_f32(mix_ref, exp_wr),
              "astra P2: ref_reentry_single_fp24_fused norm_w==nullptr matches ref_wr_read_fp24 bit-exact");
    }
}

void test_wave70b_batched_block_reductions() {
    auto seq_block_sum_tree = [](const float partials[8][32], int nwarps) -> float {
        float wsum[8]{};
        for (int w = 0; w < nwarps; ++w) {
            float lane[32];
            for (int l = 0; l < 32; ++l) lane[l] = partials[w][l];
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l + off < 32; ++l) lane[l] += lane[l + off];
            }
            wsum[w] = lane[0];
        }
        float w0[32]{};
        for (int l = 0; l < 32; ++l) w0[l] = (l < nwarps) ? wsum[l] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            for (int l = 0; l + off < 32; ++l) w0[l] += w0[l + off];
        }
        return w0[0];
    };

    auto batched_block_sum_24 = [](const float partials[24][8][32], int nwarps, float out[24]) {
        float s_part[24][8]{};
        for (int ch = 0; ch < 24; ++ch) {
            for (int w = 0; w < nwarps; ++w) {
                float lane[32];
                for (int l = 0; l < 32; ++l) lane[l] = partials[ch][w][l];
                for (int off = 16; off > 0; off >>= 1) {
                    for (int l = 0; l + off < 32; ++l) lane[l] += lane[l + off];
                }
                s_part[ch][w] = lane[0];
            }
        }
        for (int tid = 0; tid < 24; ++tid) {
            const float p0 = (0 < nwarps) ? (s_part[tid][0] + 0.0f) : 0.0f;
            const float p1 = (1 < nwarps) ? (s_part[tid][1] + 0.0f) : 0.0f;
            const float p2 = (2 < nwarps) ? (s_part[tid][2] + 0.0f) : 0.0f;
            const float p3 = (3 < nwarps) ? (s_part[tid][3] + 0.0f) : 0.0f;
            const float p4 = (4 < nwarps) ? (s_part[tid][4] + 0.0f) : 0.0f;
            const float p5 = (5 < nwarps) ? (s_part[tid][5] + 0.0f) : 0.0f;
            const float p6 = (6 < nwarps) ? (s_part[tid][6] + 0.0f) : 0.0f;
            const float p7 = (7 < nwarps) ? (s_part[tid][7] + 0.0f) : 0.0f;
            out[tid] = ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7));
        }
    };

    XorShift64 rng;
    float eb[v::kMicroHid]{}, rb[v::kMicroRank]{}, tb[v::kMicroHid]{};
    for (int i = 0; i < v::kMicroHid; ++i) {
        eb[i] = rng.uniform_signed(0.5f);
        tb[i] = rng.uniform_signed(0.5f);
    }
    for (int i = 0; i < v::kMicroRank; ++i) rb[i] = rng.uniform_signed(0.5f);

    for (int mode = 0; mode < 5; ++mode) {
        for (int nwarps : {1, 4, 8}) {
            float partials[24][8][32]{};
            for (int ch = 0; ch < 24; ++ch) {
                for (int w = 0; w < nwarps; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        if (mode == 0) {
                            partials[ch][w][l] = rng.uniform_signed(3.0f);
                        } else if (mode == 1) {
                            partials[ch][w][l] = ((ch + w + l) & 1) ? 1e18f : -1e18f + 1.0f;
                        } else if (mode == 2) {
                            partials[ch][w][l] = ((w + l) & 1) ? std::numeric_limits<float>::denorm_min() * float(l + 1)
                                                               : -std::numeric_limits<float>::denorm_min() * float(w + 1);
                        } else if (mode == 3) {
                            partials[ch][w][l] = -0.0f;
                        } else {
                            partials[ch][w][l] = ((ch + w + l) & 1) ? 0.0f : -0.0f;
                        }
                    }
                }
            }

            float seq_sum[24]{}, bat_sum[24]{};
            for (int ch = 0; ch < 24; ++ch) seq_sum[ch] = seq_block_sum_tree(partials[ch], nwarps);
            batched_block_sum_24(partials, nwarps, bat_sum);

            bool all_bit_eq = true;
            for (int ch = 0; ch < 24; ++ch) {
                if (std::bit_cast<uint32_t>(seq_sum[ch]) != std::bit_cast<uint32_t>(bat_sum[ch])) {
                    all_bit_eq = false;
                }
            }
            CHECK(all_bit_eq, "wave70b #4A: batched 24-ch reduction bit-exact vs 24x d_block_sum_f32");

            // Check reentry mapping (16 er + 8 rd) and combine mapping (8 dh + 16 th).
            bool maps_eq = true;
            for (int r = 0; r < v::kMicroHid; ++r) {
                const uint32_t er_s = std::bit_cast<uint32_t>(v::detail::silu_f32(seq_sum[r] + eb[r]));
                const uint32_t er_b = std::bit_cast<uint32_t>(v::detail::silu_f32(bat_sum[r] + eb[r]));
                const uint32_t th_s = std::bit_cast<uint32_t>(v::detail::silu_f32(seq_sum[v::kMicroRank + r] + tb[r]));
                const uint32_t th_b = std::bit_cast<uint32_t>(v::detail::silu_f32(bat_sum[v::kMicroRank + r] + tb[r]));
                if (er_s != er_b || th_s != th_b) maps_eq = false;
            }
            for (int r = 0; r < v::kMicroRank; ++r) {
                const uint32_t rd_s = std::bit_cast<uint32_t>(v::detail::silu_f32(seq_sum[v::kMicroHid + r] + rb[r]));
                const uint32_t rd_b = std::bit_cast<uint32_t>(v::detail::silu_f32(bat_sum[v::kMicroHid + r] + rb[r]));
                const uint32_t dh_s = std::bit_cast<uint32_t>(v::detail::silu_f32(seq_sum[r]));
                const uint32_t dh_b = std::bit_cast<uint32_t>(v::detail::silu_f32(bat_sum[r]));
                if (rd_s != rd_b || dh_s != dh_b) maps_eq = false;
            }
            CHECK(maps_eq, "wave70b #4A: reentry & combine silu outputs bit-exact");
        }
    }
}

} // namespace

int main() {
    const v::V4MicroBankHost w = make_synthetic_bank_m2_m3();
    CHECK(!w.pass_m3.film_gamma.empty() && !w.pass_m3.erase0_b_folded.empty(),
          "synthetic bank has pre-folded pass_m3 constants");
    test_fusion1_snapshot_in_reentry_s1(w);
    test_fusion2_reentry_s2_clean_and_fused_read(w);
    test_fusion3_combine_s2_dual_read(w);
    test_full_kmicro_2_and_3_chain(w);
    test_astra_audit_regressions(w);
    test_wave70b_batched_block_reductions();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
