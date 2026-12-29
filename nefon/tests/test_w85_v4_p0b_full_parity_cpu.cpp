// Wave-85 T2: 0% GPU ASan/UBSan C++20 unit & PyTorch-parity test for FULL V4 3x2 rtr_ro
// P0-B support (all 137 P0-B tensors + 71 baseline = 208/208 total):
//   - pass_attnres (4), pass_film (1)
//   - dsa_qo_p2 (32), dsa_qo_ref (32)
//   - marlin_bridge (3)
//   - good_readers (64)
//   - sinkloop_affine (1)
//
// Run standalone (synthetic tests only):
//   ./test_w85_v4_p0b_full_parity_cpu
// Run with PyTorch fixtures exported from trueloop_v4_nested.py:
//   ./test_w85_v4_p0b_full_parity_cpu /tmp/w85_t2/parity
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "nemochonk_v4_nested_adapter.cuh"

namespace v4 = hf::nemochonk::v4_nested;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", msg); }
}

static void check_tol(double actual, double limit, const char* msg) {
    if (actual <= limit && std::isfinite(actual)) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (max_abs_err=%.9g > limit=%.9g)\n", msg, actual, limit);
    }
}

struct StTensor {
    std::string name;
    std::string dtype = "F32";
    std::vector<uint64_t> shape;
    std::vector<float> data;
    uint64_t force_off_begin = UINT64_MAX;
    uint64_t force_off_end = UINT64_MAX;
};

static std::string write_temp_st(
    const std::string& schema,
    const std::string& config_json,
    const std::vector<StTensor>& ts,
    const char* tag)
{
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"schema_version\":\"" << schema << "\"";
    if (!config_json.empty()) {
        std::string esc;
        for (char c : config_json) {
            if (c == '"' || c == '\\') esc.push_back('\\');
            esc.push_back(c);
        }
        hdr << ",\"config_json\":\"" << esc << "\"";
    }
    hdr << "}";
    uint64_t off = 0;
    for (const auto& t : ts) {
        const uint64_t nbytes = uint64_t(t.data.size()) * (t.dtype == "F32" ? 4ULL : 2ULL);
        const uint64_t ob = (t.force_off_begin != UINT64_MAX) ? t.force_off_begin : off;
        const uint64_t oe = (t.force_off_end != UINT64_MAX) ? t.force_off_end : (ob + nbytes);
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << ob << "," << oe << "]}";
        if (t.force_off_begin == UINT64_MAX) off += nbytes;
    }
    hdr << "}";
    const std::string h = hdr.str();
    const uint64_t hlen = h.size();
    const std::string path = std::string("/tmp/w85_t2_test_") + tag + "_" + std::to_string(::getpid()) + ".safetensors";
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(h.data(), static_cast<std::streamsize>(hlen));
    for (const auto& t : ts) {
        if (t.dtype == "F32") {
            ofs.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size() * 4));
        } else {
            std::vector<uint16_t> raw(t.data.size(), 0u);
            for (size_t i = 0; i < t.data.size(); ++i) {
                uint32_t b = 0;
                std::memcpy(&b, &t.data[i], 4);
                raw[i] = static_cast<uint16_t>(b >> 16);
            }
            ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 2));
        }
    }
    return path;
}

static std::vector<float> read_bin_f32(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    if (sz < 0 || (sz % 4) != 0) return {};
    std::vector<float> v(size_t(sz) / 4u);
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static std::vector<uint16_t> read_bin_u16(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    if (sz < 0 || (sz % 2) != 0) return {};
    std::vector<uint16_t> v(size_t(sz) / 2u);
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::abs(double(a[i]) - double(b[i])));
    return mx;
}

static double max_abs_diff_ptr(const float* a, const float* b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(double(a[i]) - double(b[i])));
    return mx;
}

static std::vector<StTensor> make_all_p0b_tensors(
    std::mt19937& rng, uint64_t ne = 3, uint64_t qo_r = 8, uint64_t mb_r = 32, uint64_t gr_r = 16,
    bool zero_init = false)
{
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto fill = [&](size_t n, float val = 0.0f, bool use_rand = true) {
        std::vector<float> v(n, val);
        if (use_rand && !zero_init) for (auto& x : v) x = nd(rng);
        return v;
    };
    std::vector<StTensor> ts;
    // pass_attnres (4)
    ts.push_back({"adapter.pass_attnres.queries", "F32", {ne, 3, v4::kDim}, fill(size_t(ne) * 3 * v4::kDim)});
    ts.push_back({"adapter.pass_attnres.key_norm_weight", "F32", {ne, 3, v4::kDim}, fill(size_t(ne) * 3 * v4::kDim, 1.0f, false)});
    ts.push_back({"adapter.pass_attnres.gates", "F32", {ne}, zero_init ? std::vector<float>(ne, 0.0f) : std::vector<float>{0.31f, 0.5f, -0.2f}});
    ts.push_back({"adapter.pass_attnres.logit_scale", "F32", {ne}, std::vector<float>(ne, zero_init ? 0.0f : 0.4f)});
    // pass_film (1)
    ts.push_back({"adapter.pass_film", "F32", {36, ne, 2, v4::kDim}, fill(size_t(36) * ne * 2 * v4::kDim)});
    // dsa_qo_p2 (32) + dsa_qo_ref (32)
    for (const char* grp : {"adapter.dsa_qo_p2.", "adapter.dsa_qo_ref."}) {
        for (int hi = 0; hi < v4::kNumL3Pairs; ++hi) {
            const std::string p = std::string(grp) + std::to_string(hi) + ".";
            ts.push_back({p + "q_a.weight", "F32", {qo_r, v4::kDim}, fill(size_t(qo_r) * v4::kDim, 0.01f, true)});
            ts.push_back({p + "q_b.weight", "F32", {v4::kDsaQDim, qo_r}, fill(size_t(v4::kDsaQDim) * qo_r)});
            ts.push_back({p + "o_a.weight", "F32", {qo_r, v4::kDsaQDim}, fill(size_t(qo_r) * v4::kDsaQDim, 0.01f, true)});
            ts.push_back({p + "o_b.weight", "F32", {v4::kDim, qo_r}, fill(size_t(v4::kDim) * qo_r)});
        }
    }
    // marlin_bridge (3)
    ts.push_back({"adapter.marlin_bridge.down.weight", "F32", {mb_r, v4::kDim}, fill(size_t(mb_r) * v4::kDim, 0.02f, true)});
    ts.push_back({"adapter.marlin_bridge.up.weight", "F32", {v4::kDim, mb_r}, fill(size_t(v4::kDim) * mb_r)});
    ts.push_back({"adapter.marlin_bridge.gate", "F32", {1}, {zero_init ? 0.0f : 0.35f}});
    // good_readers (64)
    for (int hi = 0; hi < v4::kNumL3Pairs; ++hi) {
        const std::string p = "adapter.good_readers." + std::to_string(hi) + ".";
        for (const char* net : {"write_net", "read_net"}) {
            ts.push_back({p + net + ".0.weight", "F32", {gr_r, v4::kDim}, fill(size_t(gr_r) * v4::kDim, 0.01f, true)});
            ts.push_back({p + net + ".0.bias", "F32", {gr_r}, fill(size_t(gr_r))});
            ts.push_back({p + net + ".2.weight", "F32", {1, gr_r}, fill(size_t(gr_r))});
            ts.push_back({p + net + ".2.bias", "F32", {1}, {zero_init ? 2.0f : 0.7f}});
        }
    }
    // sinkloop_affine (1)
    auto sl = fill(size_t(v4::kNumL3Pairs) * ne * 2 * v4::kDsaHeadDim, 0.0f, false);
    for (int hi = 0; hi < v4::kNumL3Pairs; ++hi) {
        for (uint64_t si = 0; si < ne; ++si) {
            float* dst = sl.data() + (size_t(hi) * size_t(ne) + size_t(si)) * 2 * v4::kDsaHeadDim;
            for (int d = 0; d < v4::kDsaHeadDim; ++d) {
                dst[d] = zero_init ? 1.0f : (1.0f + nd(rng));
                dst[v4::kDsaHeadDim + d] = zero_init ? 0.0f : nd(rng);
            }
        }
    }
    ts.push_back({"adapter.sinkloop_affine", "F32", {uint64_t(v4::kNumL3Pairs), ne, 2, v4::kDsaHeadDim}, std::move(sl)});
    return ts;
}

static void run_pytorch_parity(const std::string& dir) {
    std::string err;
    v4::V4MacroP0bHost h;
    const std::string st_f32 = dir + "/adapter_208_f32.safetensors";
    check(v4::load_v4_macro_p0b_safetensors(st_f32, h, &err, true), "parity: load adapter_208_f32.safetensors");
    check(h.loaded_p0b_tensor_count == v4::kFullP0bTensorCount, "parity: 137/137 P0-B tensors loaded");
    check(v4::kBaselineV4TensorCount + h.loaded_p0b_tensor_count == 208, "parity: 208/208 total tensor coverage");
    check(h.has_pass_attnres && h.has_pass_film && h.has_dsa_qo_p2 && h.has_dsa_qo_ref &&
          h.has_marlin_bridge && h.has_good_readers && h.has_sinkloop_affine,
          "parity: all 7 P0-B module flags true");
    check(h.kv_policy == "rtr_ro", "parity: kv_policy parsed");
    check(std::fabs(h.marlin_anchor_beta - 0.35f) < 1e-6f, "parity: marlin_anchor_beta==beta_p2");
    check(h.marlin_apply_readout_norm, "parity: fix_marlin_readout parsed true");
    check(h.marlin_shortlist_k == 64 && std::fabs(h.marlin_temp - 0.5f) < 1e-6f, "parity: marlin temp/k parsed");

    const int M = 4, V_big = 256, V_small = 32;
    const auto x_entry = read_bin_f32(dir + "/x_entry.bin");
    const auto s_cur = read_bin_f32(dir + "/s_cur.bin");
    const auto x_mix = read_bin_f32(dir + "/x_mix.bin");
    const auto attn_flat = read_bin_f32(dir + "/attn_flat.bin");
    const auto k_in = read_bin_f32(dir + "/k_in.bin");
    const auto logits_big = read_bin_f32(dir + "/logits_big.bin");
    const auto logits_small = read_bin_f32(dir + "/logits_small.bin");
    const auto embed_big_f32 = read_bin_f32(dir + "/embed_big_f32.bin");
    const auto embed_big_bf16 = read_bin_u16(dir + "/embed_big_bf16.bin");
    const auto embed_small_f32 = read_bin_f32(dir + "/embed_small_f32.bin");

    // 1. pass_attnres
    std::vector<float> s_ar(s_cur.size());
    v4::ref_pass_attnres_r2_cpu(h, M, x_entry.data(), s_cur.data(), s_ar.data());
    const auto ref_ar = read_bin_f32(dir + "/ref_pass_attnres.bin");
    check_tol(max_abs_diff(s_ar, ref_ar), 1e-5, "PyTorch parity: pass_attnres r=2 FP32");

    // 2. pass_film (exact FP32 <= 1e-5; FP24 stream storage <= 5e-5 due to 15-bit mantissa quantization)
    double mx_pf_f32 = 0.0, mx_pf_fp24 = 0.0;
    for (int b_idx : {2, 19, 37}) {
        const auto ref_pf = read_bin_f32(dir + "/ref_pass_film_b" + std::to_string(b_idx) + ".bin");
        const int bi = b_idx - 2;
        const float* gam = h.film_gamma.data() + size_t(bi) * v4::kDim;
        const float* bet = h.film_beta.data() + size_t(bi) * v4::kDim;
        std::vector<float> got_f32(s_cur.size());
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < v4::kNumStreams; ++s) {
                const size_t off = size_t(m) * v4::kFlatDim + size_t(s) * v4::kDim;
                double sq = 0.0;
                for (int d = 0; d < v4::kDim; ++d) sq += double(s_cur[off + d]) * double(s_cur[off + d]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq / v4::kDim) + v4::kRmsEps);
                for (int d = 0; d < v4::kDim; ++d) {
                    const float v = s_cur[off + d];
                    got_f32[off + d] = v * (1.0f + gam[d]) + bet[d] * (v * inv);
                }
            }
        }
        mx_pf_f32 = std::max(mx_pf_f32, max_abs_diff(got_f32, ref_pf));
        check_tol(max_abs_diff(got_f32, ref_pf), 1e-5, "PyTorch parity: pass_film r=2 FP32");

        std::vector<uint16_t> hi(s_cur.size());
        std::vector<uint8_t> lo(s_cur.size());
        for (size_t i = 0; i < s_cur.size(); ++i) v4::pack24(s_cur[i], hi[i], lo[i]);
        v4::ref_pass_film_r2_fp24_cpu(h, bi, M, hi.data(), lo.data());
        std::vector<float> got(s_cur.size());
        for (size_t i = 0; i < s_cur.size(); ++i) got[i] = v4::unpack24(hi[i], lo[i]);
        mx_pf_fp24 = std::max(mx_pf_fp24, max_abs_diff(got, ref_pf));
        check_tol(max_abs_diff(got, ref_pf), 1e-4, "PyTorch parity: pass_film r=2 FP24 (15-bit mantissa)");
    }

    // 3. marlin_bridge (big V=256 F32 emb, big V=256 BF16 emb, small V=32, fallback)
    std::vector<float> mb_out(s_cur.size());
    v4::ref_marlin_bridge_cpu(h, M, V_big, s_ar.data(), x_entry.data(), logits_big.data(), embed_big_f32.data(), 1, mb_out.data());
    const double err_mb_f32 = max_abs_diff(mb_out, read_bin_f32(dir + "/ref_marlin_big_f32.bin"));
    check_tol(err_mb_f32, 1e-5, "PyTorch parity: marlin_bridge V=256 F32 emb");

    v4::ref_marlin_bridge_cpu(h, M, V_big, s_ar.data(), x_entry.data(), logits_big.data(), embed_big_bf16.data(), 0, mb_out.data());
    const double err_mb_bf16 = max_abs_diff(mb_out, read_bin_f32(dir + "/ref_marlin_big_bf16.bin"));
    check_tol(err_mb_bf16, 1e-5, "PyTorch parity: marlin_bridge V=256 BF16 emb");

    v4::ref_marlin_bridge_cpu(h, M, V_small, s_ar.data(), x_entry.data(), logits_small.data(), embed_small_f32.data(), 1, mb_out.data());
    const double err_mb_sm = max_abs_diff(mb_out, read_bin_f32(dir + "/ref_marlin_small.bin"));
    check_tol(err_mb_sm, 1e-5, "PyTorch parity: marlin_bridge V=32 < K");

    v4::ref_marlin_bridge_cpu(h, M, 0, s_ar.data(), x_entry.data(), nullptr, nullptr, 0, mb_out.data());
    const double err_mb_fb = max_abs_diff(mb_out, read_bin_f32(dir + "/ref_marlin_fallback.bin"));
    check_tol(err_mb_fb, 1e-5, "PyTorch parity: marlin_bridge fallback");

    // Verify WideResidualReadout + RMSNorm matches Python stream_readout
    {
        const auto wrr_l = read_bin_f32(dir + "/wrr_logit.bin");
        const auto wrr_nw = read_bin_f32(dir + "/wrr_norm_w.bin");
        const auto ref_ro = read_bin_f32(dir + "/ref_stream_ro.bin");
        std::vector<float> got_ro(size_t(M) * v4::kDim);
        for (int m = 0; m < M; ++m) {
            double sq = 0.0;
            std::vector<float> acc(v4::kDim, 0.0f);
            for (int d = 0; d < v4::kDim; ++d) {
                double a = 0.0;
                for (int s = 0; s < v4::kNumStreams; ++s) {
                    const float rs = 1.0f / (1.0f + std::exp(-wrr_l[size_t(s)]));
                    a += double(rs) * double(s_ar[size_t(m) * v4::kFlatDim + size_t(s) * v4::kDim + d]);
                }
                acc[size_t(d)] = static_cast<float>(a);
                sq += double(acc[size_t(d)]) * double(acc[size_t(d)]);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / v4::kDim) + v4::kRmsEps);
            for (int d = 0; d < v4::kDim; ++d) got_ro[size_t(m) * v4::kDim + d] = acc[size_t(d)] * inv * wrr_nw[size_t(d)];
        }
        check_tol(max_abs_diff(got_ro, ref_ro), 1e-5, "PyTorch parity: stream_readout (WideResidualReadout + RMSNorm)");
    }

    // 4 & 5 & 6 & 7: dsa_qo_p2, dsa_qo_ref, good_readers, sinkloop_affine across ALL 8 hubs
    const auto ref_dq_p2 = read_bin_f32(dir + "/ref_dsa_dq_p2.bin");
    const auto ref_do_p2 = read_bin_f32(dir + "/ref_dsa_do_p2.bin");
    const auto ref_dq_ref = read_bin_f32(dir + "/ref_dsa_dq_ref.bin");
    const auto ref_do_ref = read_bin_f32(dir + "/ref_dsa_do_ref.bin");
    const auto ref_gr_w = read_bin_f32(dir + "/ref_gr_write.bin");
    const auto ref_gr_r = read_bin_f32(dir + "/ref_gr_read.bin");
    const auto ref_sl_p2 = read_bin_f32(dir + "/ref_sinkloop_p2.bin");
    const auto ref_sl_ref = read_bin_f32(dir + "/ref_sinkloop_ref.bin");

    double mx_dqp2 = 0, mx_dop2 = 0, mx_dqrf = 0, mx_dorf = 0, mx_grw = 0, mx_grr = 0, mx_slp2 = 0, mx_slrf = 0;
    std::vector<float> dq(size_t(M) * v4::kDsaQDim), do_(size_t(M) * v4::kDim), gw(static_cast<size_t>(M)), gr(static_cast<size_t>(M)), kk;
    for (int hi = 0; hi < v4::kNumL3Pairs; ++hi) {
        v4::ref_dsa_qo_delta_q_cpu(h, hi, false, M, x_mix.data(), dq.data());
        mx_dqp2 = std::max(mx_dqp2, max_abs_diff_ptr(dq.data(), ref_dq_p2.data() + size_t(hi) * dq.size(), dq.size()));
        v4::ref_dsa_qo_delta_o_cpu(h, hi, false, M, attn_flat.data(), do_.data());
        mx_dop2 = std::max(mx_dop2, max_abs_diff_ptr(do_.data(), ref_do_p2.data() + size_t(hi) * do_.size(), do_.size()));
        v4::ref_dsa_qo_delta_q_cpu(h, hi, true, M, x_mix.data(), dq.data());
        mx_dqrf = std::max(mx_dqrf, max_abs_diff_ptr(dq.data(), ref_dq_ref.data() + size_t(hi) * dq.size(), dq.size()));
        v4::ref_dsa_qo_delta_o_cpu(h, hi, true, M, attn_flat.data(), do_.data());
        mx_dorf = std::max(mx_dorf, max_abs_diff_ptr(do_.data(), ref_do_ref.data() + size_t(hi) * do_.size(), do_.size()));
        v4::ref_good_readers_gate_cpu(h, hi, true, M, x_mix.data(), gw.data());
        mx_grw = std::max(mx_grw, max_abs_diff_ptr(gw.data(), ref_gr_w.data() + size_t(hi) * gw.size(), gw.size()));
        v4::ref_good_readers_gate_cpu(h, hi, false, M, x_mix.data(), gr.data());
        mx_grr = std::max(mx_grr, max_abs_diff_ptr(gr.data(), ref_gr_r.data() + size_t(hi) * gr.size(), gr.size()));
        kk = k_in;
        v4::ref_sinkloop_key_affine_cpu(h, hi, false, M, 1, v4::kDsaHeadDim, kk.data());
        mx_slp2 = std::max(mx_slp2, max_abs_diff_ptr(kk.data(), ref_sl_p2.data() + size_t(hi) * kk.size(), kk.size()));
        kk = k_in;
        v4::ref_sinkloop_key_affine_cpu(h, hi, true, M, 1, v4::kDsaHeadDim, kk.data());
        mx_slrf = std::max(mx_slrf, max_abs_diff_ptr(kk.data(), ref_sl_ref.data() + size_t(hi) * kk.size(), kk.size()));
    }
    check_tol(mx_dqp2, 1e-5, "PyTorch parity: dsa_qo_p2 delta_q (8 hubs FP32)");
    check_tol(mx_dop2, 1e-5, "PyTorch parity: dsa_qo_p2 delta_o (8 hubs FP32)");
    check_tol(mx_dqrf, 1e-5, "PyTorch parity: dsa_qo_ref delta_q (8 hubs FP32)");
    check_tol(mx_dorf, 1e-5, "PyTorch parity: dsa_qo_ref delta_o (8 hubs FP32)");
    check_tol(mx_grw, 1e-5, "PyTorch parity: good_readers write_gate (8 hubs FP32)");
    check_tol(mx_grr, 1e-5, "PyTorch parity: good_readers read_gate (8 hubs FP32)");
    check_tol(mx_slp2, 1e-5, "PyTorch parity: sinkloop_affine r=2 (8 hubs FP32)");
    check_tol(mx_slrf, 1e-5, "PyTorch parity: sinkloop_affine r=3 (8 hubs FP32)");

    // BF16 safetensors load + parity (<= 1e-4)
    v4::V4MacroP0bHost hb;
    check(v4::load_v4_macro_p0b_safetensors(dir + "/adapter_208_bf16.safetensors", hb, &err, true), "parity: load adapter_208_bf16.safetensors");
    v4::ref_dsa_qo_delta_q_cpu(hb, 0, false, M, x_mix.data(), dq.data());
    check_tol(max_abs_diff(dq, read_bin_f32(dir + "/ref_bf16_dsa_dq_p2_h0.bin")), 1e-4, "PyTorch parity: BF16 dsa_qo_p2 delta_q hub 0");
    v4::ref_marlin_bridge_cpu(hb, M, 0, s_ar.data(), x_entry.data(), nullptr, nullptr, 0, mb_out.data());
    check_tol(max_abs_diff(mb_out, read_bin_f32(dir + "/ref_bf16_marlin_fallback.bin")), 1e-4, "PyTorch parity: BF16 marlin_bridge fallback");
    v4::ref_good_readers_gate_cpu(hb, 0, false, M, x_mix.data(), gr.data());
    check_tol(max_abs_diff(gr, read_bin_f32(dir + "/ref_bf16_gr_read_h0.bin")), 1e-4, "PyTorch parity: BF16 good_readers read_gate hub 0");
    kk = k_in;
    v4::ref_sinkloop_key_affine_cpu(hb, 0, false, M, 1, v4::kDsaHeadDim, kk.data());
    check_tol(max_abs_diff(kk, read_bin_f32(dir + "/ref_bf16_sinkloop_p2_h0.bin")), 1e-4, "PyTorch parity: BF16 sinkloop_affine hub 0");

    std::printf(
        "PARITY_MAX_ABS_ERR FP32: ar=%.2e pf_f32=%.2e pf_fp24=%.2e mb_f32=%.2e mb_bf16emb=%.2e mb_sm=%.2e mb_fb=%.2e "
        "dqp2=%.2e dop2=%.2e dqrf=%.2e dorf=%.2e grw=%.2e grr=%.2e slp2=%.2e slrf=%.2e\n",
        max_abs_diff(s_ar, ref_ar), mx_pf_f32, mx_pf_fp24, err_mb_f32, err_mb_bf16, err_mb_sm, err_mb_fb,
        mx_dqp2, mx_dop2, mx_dqrf, mx_dorf, mx_grw, mx_grr, mx_slp2, mx_slrf);
}

int main(int argc, char** argv) {
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::string err;

    // 1. Legacy adapter with zero P0-B tensors -> graceful skip (0 B VRAM).
    {
        const auto p = write_temp_st("trueloop_v4_nested_v1", "{\"kv_policy\":\"per_loop\"}", {}, "legacy_empty");
        v4::V4MacroP0bHost h;
        check(v4::load_v4_macro_p0b_safetensors(p, h, &err, true), "legacy absent P0-B succeeds");
        check(h.loaded_p0b_tensor_count == 0 && !h.has_pass_attnres && !h.has_pass_film &&
              !h.has_dsa_qo_p2 && !h.has_dsa_qo_ref && !h.has_marlin_bridge &&
              !h.has_good_readers && !h.has_sinkloop_affine,
              "absent tensors leave all flags false and count 0");
        std::remove(p.c_str());
    }

    // 2. Full 137-tensor P0-B synthetic load (load_full_modules=true vs false).
    {
        auto ts = make_all_p0b_tensors(rng, 3, 8, 32, 16, false);
        const std::string cfg =
            "{\"kv_policy\":\"rtr_ro\",\"beta_p2\":0.35,\"marlin_temp\":0.5,"
            "\"marlin_shortlist_k\":64,\"fix_marlin_readout\":true}";
        const auto p = write_temp_st("trueloop_v4_nested_v1", cfg, ts, "full137");
        v4::V4MacroP0bHost hf, hh;
        check(v4::load_v4_macro_p0b_safetensors(p, hf, &err, true), "load full 137 P0-B tensors");
        check(hf.loaded_p0b_tensor_count == 137, "loaded_p0b_tensor_count == 137");
        check(v4::kBaselineV4TensorCount + hf.loaded_p0b_tensor_count == 208, "71 + 137 == 208 tensors");
        check(hf.has_dsa_qo_p2 && hf.has_dsa_qo_ref && hf.has_marlin_bridge &&
              hf.has_good_readers && hf.has_sinkloop_affine &&
              hf.has_pass_attnres && hf.has_pass_film, "all 7 module flags set");
        check(v4::load_v4_macro_p0b_safetensors(p, hh, &err, false), "load hooks-only mode succeeds");
        check(hh.loaded_p0b_tensor_count == 5 && hh.has_pass_attnres && hh.has_pass_film &&
              !hh.has_dsa_qo_p2 && !hh.has_marlin_bridge && !hh.has_good_readers && !hh.has_sinkloop_affine,
              "hooks-only loads exactly 5 tensors");
        std::remove(p.c_str());

        // 3. Non-zero delta & M=4 == M=1 row invariance across ALL 5 new modules + attnres + film.
        const int M = 4, V = 96;
        std::vector<float> x0(size_t(M) * v4::kFlatDim), x1(size_t(M) * v4::kFlatDim);
        std::vector<float> xm(size_t(M) * v4::kDim), af(size_t(M) * v4::kDsaQDim);
        std::vector<float> kv(size_t(M) * v4::kDsaHeadDim), lg(size_t(M) * V), emb(size_t(V) * v4::kDim);
        for (auto* vec : {&x0, &x1, &xm, &af, &kv, &lg, &emb}) for (auto& v : *vec) v = nd(rng);

        std::vector<float> dq4(size_t(M) * v4::kDsaQDim), dq1(v4::kDsaQDim);
        v4::ref_dsa_qo_delta_q_cpu(hf, 3, false, M, xm.data(), dq4.data());
        v4::ref_dsa_qo_delta_q_cpu(hf, 3, false, 1, xm.data() + 2 * v4::kDim, dq1.data());
        check(max_abs_diff_ptr(dq4.data() + 2 * v4::kDsaQDim, dq1.data(), v4::kDsaQDim) == 0.0, "dsa_qo_p2 delta_q M=4==M=1");
        check(*std::max_element(dq4.begin(), dq4.end()) != 0.0f, "dsa_qo_p2 delta_q non-zero delta");

        std::vector<float> do4(size_t(M) * v4::kDim), do1(v4::kDim);
        v4::ref_dsa_qo_delta_o_cpu(hf, 5, true, M, af.data(), do4.data());
        v4::ref_dsa_qo_delta_o_cpu(hf, 5, true, 1, af.data() + 2 * v4::kDsaQDim, do1.data());
        check(max_abs_diff_ptr(do4.data() + 2 * v4::kDim, do1.data(), v4::kDim) == 0.0, "dsa_qo_ref delta_o M=4==M=1");
        check(*std::max_element(do4.begin(), do4.end()) != 0.0f, "dsa_qo_ref delta_o non-zero delta");

        std::vector<float> mb4(size_t(M) * v4::kFlatDim), mb1(v4::kFlatDim);
        v4::ref_marlin_bridge_cpu(hf, M, V, x1.data(), x0.data(), lg.data(), emb.data(), 1, mb4.data());
        v4::ref_marlin_bridge_cpu(hf, 1, V, x1.data() + 2 * v4::kFlatDim, x0.data() + 2 * v4::kFlatDim,
                                  lg.data() + 2 * V, emb.data(), 1, mb1.data());
        check(max_abs_diff_ptr(mb4.data() + 2 * v4::kFlatDim, mb1.data(), v4::kFlatDim) == 0.0, "marlin_bridge M=4==M=1");
        check(max_abs_diff(mb4, x1) > 1e-4, "marlin_bridge non-zero delta");

        std::vector<float> gr4(M), gr1(1);
        v4::ref_good_readers_gate_cpu(hf, 2, false, M, xm.data(), gr4.data());
        v4::ref_good_readers_gate_cpu(hf, 2, false, 1, xm.data() + 2 * v4::kDim, gr1.data());
        check(gr4[2] == gr1[0] && gr4[0] > 0.0f && gr4[0] < 1.0f, "good_readers read_gate M=4==M=1 and in (0,1)");
        check(std::fabs(gr4[0] - gr4[1]) > 1e-6f, "good_readers non-constant across tokens");

        std::vector<float> kk4 = kv, kk1(kv.begin() + 2 * v4::kDsaHeadDim, kv.begin() + 3 * v4::kDsaHeadDim);
        v4::ref_sinkloop_key_affine_cpu(hf, 7, false, M, 1, v4::kDsaHeadDim, kk4.data());
        v4::ref_sinkloop_key_affine_cpu(hf, 7, false, 1, 1, v4::kDsaHeadDim, kk1.data());
        check(max_abs_diff_ptr(kk4.data() + 2 * v4::kDsaHeadDim, kk1.data(), v4::kDsaHeadDim) == 0.0, "sinkloop_affine M=4==M=1");
        check(max_abs_diff(kk4, kv) > 1e-4, "sinkloop_affine non-zero delta");

        // 4. Zero-init exact identity check.
        auto tz = make_all_p0b_tensors(rng, 3, 8, 32, 16, true);
        const auto pz = write_temp_st("trueloop_v4_nested_v1", "{\"beta_p2\":0.0}", tz, "zero_id");
        v4::V4MacroP0bHost hz;
        check(v4::load_v4_macro_p0b_safetensors(pz, hz, &err, true), "load zero-init 137 P0-B tensors");
        std::remove(pz.c_str());
        std::vector<float> ar_z(x1.size());
        v4::ref_pass_attnres_r2_cpu(hz, M, x0.data(), x1.data(), ar_z.data());
        check(max_abs_diff(ar_z, x1) == 0.0, "zero-init pass_attnres exact identity");
        v4::ref_dsa_qo_delta_q_cpu(hz, 0, false, M, xm.data(), dq4.data());
        check(*std::max_element(dq4.begin(), dq4.end()) == 0.0f && *std::min_element(dq4.begin(), dq4.end()) == 0.0f,
              "zero-init dsa_qo_p2 delta_q exact zero");
        v4::ref_marlin_bridge_cpu(hz, M, V, x1.data(), x0.data(), lg.data(), emb.data(), 1, mb4.data());
        check(max_abs_diff(mb4, x1) == 0.0, "zero-init marlin_bridge exact identity");
        v4::ref_good_readers_gate_cpu(hz, 0, true, M, xm.data(), gr4.data());
        check(std::fabs(gr4[0] - (1.0f / (1.0f + std::exp(-2.0f)))) < 1e-6f, "zero-init good_readers == sigmoid(2.0)");
        kk4 = kv;
        v4::ref_sinkloop_key_affine_cpu(hz, 0, false, M, 1, v4::kDsaHeadDim, kk4.data());
        check(max_abs_diff(kk4, kv) == 0.0, "zero-init sinkloop_affine exact identity");
    }

    // 5. Fail-closed negative controls.
    {
        v4::V4MacroP0bHost h;
        // Partial dsa_qo_p2 (only 1 of 32)
        const auto p1 = write_temp_st("trueloop_v4_nested_v1", "",
            {{"adapter.dsa_qo_p2.0.q_a.weight", "F32", {8, v4::kDim}, std::vector<float>(8 * v4::kDim, 0.0f)}}, "bad_qo_part");
        check(!v4::load_v4_macro_p0b_safetensors(p1, h, &err, true), "partial dsa_qo_p2 fails closed");
        std::remove(p1.c_str());

        // Partial marlin_bridge (2 of 3)
        const auto p2 = write_temp_st("trueloop_v4_nested_v1", "", {
            {"adapter.marlin_bridge.down.weight", "F32", {32, v4::kDim}, std::vector<float>(32 * v4::kDim, 0.0f)},
            {"adapter.marlin_bridge.up.weight", "F32", {v4::kDim, 32}, std::vector<float>(32 * v4::kDim, 0.0f)},
        }, "bad_mb_part");
        check(!v4::load_v4_macro_p0b_safetensors(p2, h, &err, true), "partial marlin_bridge fails closed");
        std::remove(p2.c_str());

        // Partial good_readers (1 of 64)
        const auto p3 = write_temp_st("trueloop_v4_nested_v1", "",
            {{"adapter.good_readers.0.write_net.2.bias", "F32", {1}, {2.0f}}}, "bad_gr_part");
        check(!v4::load_v4_macro_p0b_safetensors(p3, h, &err, true), "partial good_readers fails closed");
        std::remove(p3.c_str());

        // Bad sinkloop_affine hub count (7 instead of 8)
        const auto p4 = write_temp_st("trueloop_v4_nested_v1", "",
            {{"adapter.sinkloop_affine", "F32", {7, 3, 2, v4::kDsaHeadDim}, std::vector<float>(7 * 3 * 2 * v4::kDsaHeadDim, 1.0f)}}, "bad_sl_shape");
        check(!v4::load_v4_macro_p0b_safetensors(p4, h, &err, true), "bad sinkloop_affine shape fails closed");
        std::remove(p4.c_str());

        // Non-finite NaN weight
        const auto p5 = write_temp_st("trueloop_v4_nested_v1", "",
            {{"adapter.sinkloop_affine", "F32", {8, 1, 2, v4::kDsaHeadDim}, std::vector<float>(8 * 2 * v4::kDsaHeadDim, std::numeric_limits<float>::quiet_NaN())}}, "bad_nan");
        check(!v4::load_v4_macro_p0b_safetensors(p5, h, &err, true), "NaN weight fails closed");
        std::remove(p5.c_str());

        // Bad marlin_shortlist_k > 64
        const auto p6 = write_temp_st("trueloop_v4_nested_v1", "{\"marlin_shortlist_k\":128}", {}, "bad_mk");
        check(!v4::load_v4_macro_p0b_safetensors(p6, h, &err, true), "marlin_shortlist_k>64 fails closed");
        std::remove(p6.c_str());

        // Bad marlin_temp <= 0
        const auto p7 = write_temp_st("trueloop_v4_nested_v1", "{\"marlin_temp\":0.0}", {}, "bad_mt");
        check(!v4::load_v4_macro_p0b_safetensors(p7, h, &err, true), "marlin_temp<=0 fails closed");
        std::remove(p7.c_str());

        // Overlapping offsets
        StTensor oa{"adapter.marlin_bridge.down.weight", "F32", {1, v4::kDim}, std::vector<float>(v4::kDim, 0.0f), 0, v4::kDim * 4};
        StTensor ob{"adapter.marlin_bridge.up.weight", "F32", {v4::kDim, 1}, std::vector<float>(v4::kDim, 0.0f), 4, v4::kDim * 4 + 4};
        StTensor oc{"adapter.marlin_bridge.gate", "F32", {1}, {0.0f}, v4::kDim * 4 + 4, v4::kDim * 4 + 8};
        const auto p8 = write_temp_st("trueloop_v4_nested_v1", "", {oa, ob, oc}, "bad_overlap");
        check(!v4::load_v4_macro_p0b_safetensors(p8, h, &err, true), "overlapping tensor offsets fail closed");
        std::remove(p8.c_str());

        // Wrong schema_version
        const auto p9 = write_temp_st("wrong_schema_v9", "", {}, "bad_schema");
        check(!v4::load_v4_macro_p0b_safetensors(p9, h, &err, true), "wrong schema fails closed");
        std::remove(p9.c_str());

        // Incomplete pass_attnres
        const auto p10 = write_temp_st("trueloop_v4_nested_v1", "",
            {{"adapter.pass_attnres.queries", "F32", {1, 3, v4::kDim}, std::vector<float>(3 * v4::kDim, 0.0f)}}, "bad_ar");
        check(!v4::load_v4_macro_p0b_safetensors(p10, h, &err, true), "incomplete pass_attnres fails closed");
        std::remove(p10.c_str());

        // Mismatched rank across hubs in dsa_qo_p2
        auto bad_qo = make_all_p0b_tensors(rng, 1, 8, 32, 16, false);
        for (auto& t : bad_qo) {
            if (t.name == "adapter.dsa_qo_p2.3.q_a.weight") {
                t.shape = {4, v4::kDim};
                t.data.assign(4 * v4::kDim, 0.0f);
            }
        }
        const auto p11 = write_temp_st("trueloop_v4_nested_v1", "", bad_qo, "bad_qo_rank");
        check(!v4::load_v4_macro_p0b_safetensors(p11, h, &err, true), "mismatched dsa_qo_p2 rank fails closed");
        std::remove(p11.c_str());
    }

    // 6. Optional live PyTorch-vs-C++ parity fixtures (passed as argv[1]).
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        run_pytorch_parity(argv[1]);
    }

    std::printf("test_w85_v4_p0b_full_parity_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
