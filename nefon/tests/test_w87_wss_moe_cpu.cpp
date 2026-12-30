// W87-T1: Pure C++20 ASan/UBSan/LSan CPU Test Suite for WSS-MoE
// (Wiener-Sphere Shrinkage + Batch-Aware Singleton-Only L1 Tangent-Sphere Pruner)
//
// Strictly 0% GPU. Verifies:
//   1. Settings registry contracts for NEFON_WSS_MOE_* (all default-off).
//   2. IEEE-754 FP16/BF16 <-> FP32 conversion accuracy.
//   3. Part 1 safetensors loader (F16/BF16/F32, optional nu_fp16, fail-closed on
//      corrupt headers, wrong shape/dtype, NaN/Inf, negative, >1.0, all-zero row).
//   4. Exact Python-vs-C++ parity against real export_wss_moe_wiener_table.py output
//      (optional argv[1]=wss_moe_phi.safetensors, argv[2]=py_parity_ref.bin).
//   5. Part 2 Singleton-Only pruning across 12,000+ M=2..6 routing waves:
//      0 shared experts ever dropped, 0 top-1 experts dropped, 0 tangent-sphere
//      violations (cos >= sqrt(1 - eps^2)), M=1 untouched, eps<=0 untouched,
//      eps clamped [0, 0.35], CG-ASS dead rows preserved, k_min=4 floor enforced.
//   6. graph_any_order::parse_signature() == 0 Arg::Opaque & RoutedMoE affinity
//      for all 4 new WSS-MoE kernels.

#include "graph_any_order.hpp"
#include "nemochonk_wss_moe.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace hf::nemochonk::wss_moe;

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fails;
    }
}

std::vector<uint8_t> build_safetensors_bytes(const nlohmann::json& hdr,
                                             const std::vector<uint8_t>& payload) {
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::vector<uint8_t> out(8u + hdr_str.size() + payload.size());
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i)] = static_cast<uint8_t>((hdr_len >> (i * 8)) & 0xFFu);
    }
    std::memcpy(out.data() + 8u, hdr_str.data(), hdr_str.size());
    if (!payload.empty()) {
        std::memcpy(out.data() + 8u + hdr_str.size(), payload.data(), payload.size());
    }
    return out;
}

template <typename T>
void append_bytes(std::vector<uint8_t>& dst, const std::vector<T>& vals) {
    const size_t n = vals.size() * sizeof(T);
    const size_t off = dst.size();
    dst.resize(off + n);
    std::memcpy(dst.data() + off, vals.data(), n);
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

double vec_cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return (na <= 1e-30 && nb <= 1e-30) ? 1.0 : 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_settings_registry() {
    const auto* s_path = hf::settings::find_spec("NEFON_WSS_MOE_WIENER_PATH");
    const auto* s_prn  = hf::settings::find_spec("NEFON_WSS_MOE_SINGLETON_PRUNE");
    const auto* s_eps  = hf::settings::find_spec("NEFON_WSS_MOE_SINGLETON_EPS");
    check(s_path != nullptr && std::string(s_path->default_value) == "",
          "NEFON_WSS_MOE_WIENER_PATH registered with default ''");
    check(s_prn != nullptr && std::string(s_prn->default_value) == "0",
          "NEFON_WSS_MOE_SINGLETON_PRUNE registered with default '0'");
    check(s_eps != nullptr && std::string(s_eps->default_value) == "0.05" &&
              s_eps->has_range && s_eps->min_value == 0.0 && s_eps->max_value == 0.35,
          "NEFON_WSS_MOE_SINGLETON_EPS registered default 0.05 clamped [0.0, 0.35]");
}

void test_fp16_bf16_conversions() {
    const float vals[] = {0.0f, -0.0f, 1.0f, 0.5f, 0.8173828125f, 0.8720703125f,
                          1e-5f, 17.09f, 144.31f, 65504.0f};
    for (float v : vals) {
        const uint16_t h = f32_to_fp16_rn(v);
        const float back = fp16_bits_to_f32(h);
        if (v == 0.0f) {
            check(back == 0.0f, "fp16 roundtrip zero");
        } else {
            const float rel = std::fabs(back - v) / std::max(std::fabs(v), 1e-6f);
            check(rel < 1e-3f || std::fabs(back - v) < 1e-6f, "fp16 roundtrip tolerance");
        }
    }
    check(std::isnan(fp16_bits_to_f32(f32_to_fp16_rn(std::numeric_limits<float>::quiet_NaN()))),
          "fp16 NaN preserved");
    check(fp16_bits_to_f32(f32_to_fp16_rn(1e9f)) == 65504.0f, "fp16 overflow clamps to 65504");
    check(bf16_bits_to_f32(f32_to_bf16_rn(0.75f)) == 0.75f, "bf16 exact 0.75");
}

void test_loader_formats_and_fail_closed() {
    constexpr int L = 28;
    constexpr int E = 512;
    constexpr size_t N = static_cast<size_t>(L) * static_cast<size_t>(E);

    // 1. Valid F16 + optional nu_fp16 (exact 56 KiB combined metadata, Theorem T20).
    {
        std::vector<uint16_t> phi16(N), nu16(N);
        std::vector<int32_t> nsub(L);
        for (int l = 0; l < L; ++l) {
            nsub[static_cast<size_t>(l)] = 5 + l * 2;
            for (int e = 0; e < E; ++e) {
                const size_t i = static_cast<size_t>(l) * E + e;
                phi16[i] = f32_to_fp16_rn(0.60f + 0.35f * static_cast<float>(e) / 511.0f);
                nu16[i]  = f32_to_fp16_rn(20.0f + 100.0f * static_cast<float>(e) / 511.0f);
            }
        }
        std::vector<uint8_t> pay;
        const size_t o0 = pay.size(); append_bytes(pay, phi16); const size_t o1 = pay.size();
        const size_t o2 = pay.size(); append_bytes(pay, nu16);  const size_t o3 = pay.size();
        const size_t o4 = pay.size(); append_bytes(pay, nsub);  const size_t o5 = pay.size();
        nlohmann::json hdr = {
            {kWssMoeKeyPhiFp16, {{"dtype", "F16"}, {"shape", {L, E}}, {"data_offsets", {o0, o1}}}},
            {kWssMoeKeyNuFp16,  {{"dtype", "F16"}, {"shape", {L, E}}, {"data_offsets", {o2, o3}}}},
            {kWssMoeKeyNefonSublayer, {{"dtype", "I32"}, {"shape", {L}}, {"data_offsets", {o4, o5}}}},
        };
        const auto buf = build_safetensors_bytes(hdr, pay);
        WssMoeHostTable tbl;
        std::string err;
        check(load_wss_moe_table_safetensors_bytes(buf.data(), buf.size(), tbl, err),
              "valid F16+nu_fp16 safetensors loads: " + err);
        check(tbl.phi_fp16.size() * 2u == kWssMoePhiFp16Bytes, "phi_fp16 exact 28 KiB");
        check(tbl.has_nu && tbl.nu_fp16.size() * 2u == kWssMoePhiFp16Bytes, "nu_fp16 exact 28 KiB");
        check((tbl.phi_fp16.size() + tbl.nu_fp16.size()) * 2u == kWssMoeCombinedMetaBytes,
              "combined metadata exact 56 KiB (Theorem T20)");
        check(tbl.nefon_sublayers.size() == L && tbl.nefon_sublayers[0] == 5,
              "nefon_sublayer_indices parsed");
    }

    // 2. Valid BF16 single-tensor fallback.
    {
        std::vector<uint16_t> phi_bf16(N, f32_to_bf16_rn(0.875f));
        std::vector<uint8_t> pay;
        append_bytes(pay, phi_bf16);
        nlohmann::json hdr = {
            {"phi", {{"dtype", "BF16"}, {"shape", {L, E}}, {"data_offsets", {0, pay.size()}}}}
        };
        const auto buf = build_safetensors_bytes(hdr, pay);
        WssMoeHostTable tbl;
        std::string err;
        check(load_wss_moe_table_safetensors_bytes(buf.data(), buf.size(), tbl, err),
              "valid BF16 single-tensor safetensors loads: " + err);
        check(tbl.phi_source_dtype == "BF16" && std::fabs(tbl.phi_fp32[0] - 0.875f) < 1e-6f,
              "BF16 decoded accurately to canonical FP16/FP32");
    }

    // 3. Valid F32 `wss_moe.phi_fp32` fallback.
    {
        std::vector<float> phi_f32(N, 0.82f);
        std::vector<uint8_t> pay;
        append_bytes(pay, phi_f32);
        nlohmann::json hdr = {
            {kWssMoeKeyPhiFp32, {{"dtype", "F32"}, {"shape", {L, E}}, {"data_offsets", {0, pay.size()}}}}
        };
        const auto buf = build_safetensors_bytes(hdr, pay);
        WssMoeHostTable tbl;
        std::string err;
        check(load_wss_moe_table_safetensors_bytes(buf.data(), buf.size(), tbl, err),
              "valid F32 wss_moe.phi_fp32 loads: " + err);
        check(std::fabs(tbl.phi_fp32[0] - 0.82f) < 1e-3f, "F32 quantized cleanly to FP16");
    }

    // 4. Fail-closed checks.
    auto expect_reject = [&](const std::vector<uint8_t>& buf, const std::string& label) {
        WssMoeHostTable tbl;
        std::string err;
        const bool ok = load_wss_moe_table_safetensors_bytes(buf.data(), buf.size(), tbl, err);
        check(!ok && !err.empty(), "fail-closed rejects " + label);
    };

    expect_reject({}, "empty buffer");
    expect_reject({1, 2, 3}, "truncated buffer (<8 B)");
    expect_reject({0, 0, 0, 0, 0, 0, 0, 0}, "zero header len");
    expect_reject({0xFF, 0xFF, 0, 0, 0, 0, 0, 0}, "huge header len");
    {
        const std::string bad_json = "{not json";
        const uint64_t hl = bad_json.size();
        std::vector<uint8_t> buf(8u + hl);
        std::memcpy(buf.data(), &hl, 8);
        std::memcpy(buf.data() + 8, bad_json.data(), hl);
        expect_reject(buf, "corrupt JSON header");
    }
    // Wrong shape [27, 512]
    {
        std::vector<uint16_t> phi16(27 * E, f32_to_fp16_rn(0.8f));
        std::vector<uint8_t> pay; append_bytes(pay, phi16);
        nlohmann::json hdr = {{kWssMoeKeyPhiFp16, {{"dtype", "F16"}, {"shape", {27, E}}, {"data_offsets", {0, pay.size()}}}}};
        expect_reject(build_safetensors_bytes(hdr, pay), "wrong shape [27, 512]");
    }
    // Unsupported dtype U8
    {
        std::vector<uint8_t> pay(N, 1);
        nlohmann::json hdr = {{kWssMoeKeyPhiFp16, {{"dtype", "U8"}, {"shape", {L, E}}, {"data_offsets", {0, pay.size()}}}}};
        expect_reject(build_safetensors_bytes(hdr, pay), "unsupported dtype U8");
    }
    // NaN / +Inf / -Inf / negative / >1.0 / all-zero row in phi
    auto make_f32_buf = [&](float bad_val, bool all_zero_row0 = false) {
        std::vector<float> phi(N, 0.8f);
        if (all_zero_row0) {
            std::fill_n(phi.begin(), E, 0.0f);
        } else {
            phi[13] = bad_val;
        }
        std::vector<uint8_t> pay; append_bytes(pay, phi);
        nlohmann::json hdr = {{kWssMoeKeyPhiFp32, {{"dtype", "F32"}, {"shape", {L, E}}, {"data_offsets", {0, pay.size()}}}}};
        return build_safetensors_bytes(hdr, pay);
    };
    expect_reject(make_f32_buf(std::numeric_limits<float>::quiet_NaN()), "NaN in phi");
    expect_reject(make_f32_buf(std::numeric_limits<float>::infinity()), "+Inf in phi");
    expect_reject(make_f32_buf(-std::numeric_limits<float>::infinity()), "-Inf in phi");
    expect_reject(make_f32_buf(-0.001f), "negative phi");
    expect_reject(make_f32_buf(1.01f), "phi > 1.0");
    expect_reject(make_f32_buf(0.0f, true), "all-zero phi row");

    // Out-of-bounds data_offsets
    {
        std::vector<uint16_t> phi16(N, f32_to_fp16_rn(0.8f));
        std::vector<uint8_t> pay; append_bytes(pay, phi16);
        nlohmann::json hdr = {{kWssMoeKeyPhiFp16, {{"dtype", "F16"}, {"shape", {L, E}}, {"data_offsets", {0, pay.size() + 2}}}}};
        expect_reject(build_safetensors_bytes(hdr, pay), "out-of-bounds data_offsets");
    }
    // Bad nu (0.0f and negative)
    for (float bad_nu : {0.0f, -5.0f, std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<uint16_t> phi16(N, f32_to_fp16_rn(0.8f));
        std::vector<float> nu32(N, 42.0f);
        nu32[7] = bad_nu;
        std::vector<uint8_t> pay;
        const size_t o0 = pay.size(); append_bytes(pay, phi16); const size_t o1 = pay.size();
        const size_t o2 = pay.size(); append_bytes(pay, nu32);  const size_t o3 = pay.size();
        nlohmann::json hdr = {
            {kWssMoeKeyPhiFp16, {{"dtype", "F16"}, {"shape", {L, E}}, {"data_offsets", {o0, o1}}}},
            {kWssMoeKeyNuFp32,  {{"dtype", "F32"}, {"shape", {L, E}}, {"data_offsets", {o2, o3}}}},
        };
        expect_reject(build_safetensors_bytes(hdr, pay), "invalid nu entry");
    }
}

void test_real_python_parity(const char* st_path, const char* ref_bin_path) {
    WssMoeHostTable tbl;
    std::string err;
    check(load_wss_moe_table_safetensors(st_path, tbl, err),
          std::string("load real exported wss_moe_phi.safetensors: ") + err);
    check(tbl.num_layers == 28 && tbl.num_experts == 512, "real table shape [28, 512]");
    check(tbl.phi_tensor_key == kWssMoeKeyPhiFp16 && tbl.phi_source_dtype == "F16",
          "real table uses wss_moe.phi_fp16 F16");

    std::ifstream ifs(ref_bin_path, std::ios::binary);
    check(static_cast<bool>(ifs), "open Python reference FP32 dump");
    std::vector<float> py_phi(kWssMoeTableElems);
    ifs.read(reinterpret_cast<char*>(py_phi.data()),
             static_cast<std::streamsize>(py_phi.size() * sizeof(float)));
    check(ifs.good(), "read exact 28*512 float32 parity values from Python");

    float max_diff = 0.0f;
    for (size_t i = 0; i < kWssMoeTableElems; ++i) {
        max_diff = std::max(max_diff, std::fabs(tbl.phi_fp32[i] - py_phi[i]));
    }
    check(max_diff == 0.0f, "bit-exact 0.0 diff between C++ FP16 loader and Python safe_open");

    // Verify exact shrinkage formula w' = w * phi[layer, eid] matches Python reference.
    const int32_t ids[10] = {0, 17, 63, 128, 255, 300, 411, 495, 500, 511};
    float w_cpp[10], w_py[10];
    for (int k = 0; k < 10; ++k) {
        const float w0 = 0.25f + 0.015f * static_cast<float>(k);
        w_cpp[k] = w0;
        w_py[k]  = w0 * py_phi[12u * 512u + static_cast<size_t>(ids[k])];
    }
    apply_wiener_shrinkage_cpu(tbl.phi_fp32.data() + 12u * 512u, ids, w_cpp, 1, 512, 10);
    float max_w_diff = 0.0f;
    for (int k = 0; k < 10; ++k) {
        max_w_diff = std::max(max_w_diff, std::fabs(w_cpp[k] - w_py[k]));
    }
    check(max_w_diff == 0.0f, "bit-exact Wiener shrinkage parity vs Python on layer 12");
    std::printf("[parity] real safetensors max_phi_diff=%.9g max_w_diff=%.9g phi_min=%.6f phi_max=%.6f\n",
                static_cast<double>(max_diff), static_cast<double>(max_w_diff),
                static_cast<double>(*std::min_element(tbl.phi_fp32.begin(), tbl.phi_fp32.end())),
                static_cast<double>(*std::max_element(tbl.phi_fp32.begin(), tbl.phi_fp32.end())));
}

void test_part2_adversarial_invariants() {
    // 1. Tiny shared expert (nu=1e-4) vs tiny singleton (nu=1e-4):
    //    shared expert MUST NEVER be dropped; singleton MUST be pruned.
    {
        constexpr int M = 2, E = 32, K = 10;
        int32_t ids[M * K] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            0, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        };
        float w[M * K] = {
            1.0f, 1.0f, 5.0f, 4.0f, 3.0f, 3.0f, 2.5f, 2.5f, 2.0f, 2.0f,
            1.0f, 5.0f, 4.0f, 3.0f, 3.0f, 2.5f, 2.5f, 2.0f, 2.0f, 1.5f,
        };
        std::vector<float> nu(E, 10.0f);
        nu[0] = 1e-4f;
        nu[1] = 1e-4f;
        const auto st = singleton_prune_batch_cpu(ids, w, nu.data(), M, E, K, 0.20f, 4, 768, 3.5f);
        check(st.shared_dropped == 0 && ids[0] == 0 && ids[10] == 0,
              "shared expert 0 strictly preserved even with tiny norm");
        check(ids[1] == -1 && w[1] == 0.0f && st.pruned_slots >= 1,
              "singleton expert 1 pruned and zeroed");
        check(w[2] == 5.0f && w[9] == 2.0f,
              "surviving row weights left untouched (scale-exact under RMSNorm(768))");
    }

    // 2. M=1 untouched.
    {
        int32_t ids[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        float w[10] = {10.0f, 0.001f, 0.001f, 0.001f, 0.001f, 0.001f, 0.001f, 0.001f, 0.001f, 0.001f};
        const auto st = singleton_prune_batch_cpu(ids, w, nullptr, 1, 512, 10, 0.25f);
        check(st.pruned_slots == 0 && ids[1] == 1 && w[1] == 0.001f, "M=1 strictly untouched");
    }

    // 3. eps <= 0 / NaN / clamp > 0.35 checks.
    {
        check(clamp_singleton_eps(0.0f) == 0.0f, "clamp eps 0");
        check(clamp_singleton_eps(-0.1f) == 0.0f, "clamp eps negative -> 0");
        check(clamp_singleton_eps(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "clamp eps NaN -> 0");
        check(clamp_singleton_eps(0.30f) == 0.30f, "clamp eps 0.30 -> 0.30");
        check(clamp_singleton_eps(0.35f) == 0.35f, "clamp eps 0.35 -> 0.35");
        check(clamp_singleton_eps(0.50f) == 0.35f, "clamp eps 0.50 -> 0.35");
        check(kWssMoeMaxSingletonEps == 0.35f, "kWssMoeMaxSingletonEps == 0.35f (P1-1)");

        // P1-1 regression check: eps=0.35f must NOT be silently clamped down to 0.25f.
        // Construct a singleton expert whose tangent-sphere L1/L2 ratio sits strictly in (0.25, 0.35):
        //   row 0 has top1=10.0, 4 shared/large=5.0, and 1 singleton with w=3.2 (all nu=1.0).
        //   s2_all = sqrt(100 + 4*25 + 10.24) = sqrt(210.24) ~= 14.4997,
        //   with d_lat=0 (no z_sigma term) ratio = 3.2 / 14.4997 ~= 0.2207? Let's use w=4.3:
        //   s2_all = sqrt(100 + 4*25 + 18.49) = sqrt(218.49) ~= 14.7814 -> ratio = 4.3 / 14.7814 ~= 0.2909 in (0.25, 0.35)!
        {
            int32_t ids25[12] = {0, 1, 2, 3, 4, 5,   0, 1, 2, 3, 4, 6};
            float   w25[12]   = {10.0f, 5.0f, 5.0f, 5.0f, 5.0f, 4.3f,
                                 10.0f, 5.0f, 5.0f, 5.0f, 5.0f, 4.3f};
            int32_t ids35[12];
            float   w35[12];
            std::memcpy(ids35, ids25, sizeof(ids25));
            std::memcpy(w35, w25, sizeof(w25));
            const auto st25 = singleton_prune_batch_cpu(ids25, w25, nullptr, 2, 32, 6, 0.25f, 4, 0, 0.0f);
            const auto st35 = singleton_prune_batch_cpu(ids35, w35, nullptr, 2, 32, 6, 0.35f, 4, 0, 0.0f);
            check(st25.pruned_slots == 0 && ids25[5] == 5 && ids25[11] == 6,
                  "P1-1: eps=0.25f keeps ratio~0.291 singletons");
            check(st35.pruned_slots == 2 && ids35[5] == -1 && ids35[11] == -1,
                  "P1-1: eps=0.35f prunes ratio~0.291 singletons (NOT clamped to 0.25f)");
        }

        int32_t ids[20] = {0,1,2,3,4,5,6,7,8,9, 10,11,12,13,14,15,16,17,18,19};
        float w[20];
        for (int i = 0; i < 20; ++i) w[i] = (i % 10 == 0) ? 10.0f : 0.01f;
        const auto st0 = singleton_prune_batch_cpu(ids, w, nullptr, 2, 512, 10, 0.0f);
        check(st0.pruned_slots == 0 && st0.base_unique == 20 && st0.kept_unique == 20,
              "eps=0 strictly untouched");
    }

    // 4. Top-1 protection and k_min=4 floor.
    {
        int32_t ids[20] = {0,1,2,3,4,5,6,7,8,9, 10,11,12,13,14,15,16,17,18,19};
        float w[20];
        for (int m = 0; m < 2; ++m) {
            w[m * 10 + 0] = 100.0f;
            for (int k = 1; k < 10; ++k) w[m * 10 + k] = 1e-4f;
        }
        const auto st = singleton_prune_batch_cpu(ids, w, nullptr, 2, 512, 10, 0.25f, 4, 768, 3.5f);
        int kept0 = 0, kept1 = 0;
        for (int k = 0; k < 10; ++k) {
            if (ids[k] >= 0) ++kept0;
            if (ids[10 + k] >= 0) ++kept1;
        }
        check(kept0 == 4 && kept1 == 4, "k_min=4 floor strictly enforced");
        check(ids[0] == 0 && ids[10] == 10 && st.top1_dropped == 0, "top-1 expert never pruned");
    }

    // 5. CG-ASS dead row (-1) and all-zero row safety.
    {
        int32_t ids[30];
        float w[30] = {};
        for (int k = 0; k < 10; ++k) {
            ids[k] = k;       w[k] = (k == 0) ? 10.0f : 0.01f;
            ids[10 + k] = -1; w[10 + k] = 0.0f;
            ids[20 + k] = 20 + k; w[20 + k] = 0.0f;
        }
        const auto st = singleton_prune_batch_cpu(ids, w, nullptr, 3, 512, 10, 0.25f, 4, 768, 3.5f);
        check(st.shared_dropped == 0 && st.top1_dropped == 0, "CG-ASS dead & zero rows safe");
        check(ids[10] == -1 && ids[20] == 20 && ids[29] == 29, "dead row stays -1, zero row untouched");
    }
}

void test_part2_12000_waves_zero_violations() {
    constexpr int E = 512;
    constexpr int K = 10;
    constexpr int D = 768;
    std::mt19937_64 rng(20261229ULL);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::normal_distribution<double> logit_dist(0.0, 1.4);
    std::lognormal_distribution<double> nu_dist(std::log(42.0), 0.52);

    // Build Zipf-skewed routing probabilities matching real Core v7.5-S Layer skew.
    std::vector<double> base_p(E);
    double p_sum = 0.0;
    for (int e = 0; e < E; ++e) {
        base_p[static_cast<size_t>(e)] = std::pow(static_cast<double>(e + 1), -0.9);
        p_sum += base_p[static_cast<size_t>(e)];
    }
    for (double& v : base_p) v /= p_sum;

    std::vector<double> nu_d(E);
    std::vector<float>  nu_f(E);
    std::vector<double> vecs(static_cast<size_t>(E) * D);
    for (int e = 0; e < E; ++e) {
        const double nu = std::clamp(nu_dist(rng), 17.0, 145.0);
        nu_d[static_cast<size_t>(e)] = nu;
        nu_f[static_cast<size_t>(e)] = static_cast<float>(nu);
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) {
            const double x = ndist(rng);
            vecs[static_cast<size_t>(e) * D + d] = x;
            n2 += x * x;
        }
        const double inv = nu / std::sqrt(std::max(n2, 1e-30));
        for (int d = 0; d < D; ++d) vecs[static_cast<size_t>(e) * D + d] *= inv;
    }

    auto run_sweep = [&](bool exact_th18, int M, float eps, int n_waves) {
        const double cos_bound = std::sqrt(1.0 - static_cast<double>(eps) * static_cast<double>(eps));
        int64_t total_base_u = 0, total_kept_u = 0;
        int64_t viol = 0, shared_drop = 0, top1_drop = 0, tokens = 0;
        double min_cos = 1.0, sum_cos = 0.0;

        std::vector<double> p_loc(E);
        std::vector<int32_t> pool(E);
        std::iota(pool.begin(), pool.end(), 0);

        for (int wi = 0; wi < n_waves; ++wi) {
            // Contextual locality boost mirroring speculative verify draft tokens.
            p_loc = base_p;
            std::discrete_distribution<int> hot_dist(base_p.begin(), base_p.end());
            for (int h = 0; h < 24; ++h) p_loc[static_cast<size_t>(hot_dist(rng))] *= 4.0;
            double ls = 0.0;
            for (double v : p_loc) ls += v;
            for (double& v : p_loc) v /= ls;

            std::vector<int32_t> ids(static_cast<size_t>(M) * K);
            std::vector<float>   w(static_cast<size_t>(M) * K);
            std::vector<int32_t> ids_orig;
            std::vector<float>   w_orig;

            for (int m = 0; m < M; ++m) {
                std::vector<double> pm = p_loc;
                for (int k = 0; k < K; ++k) {
                    std::discrete_distribution<int> dd(pm.begin(), pm.end());
                    const int pick = dd(rng);
                    ids[static_cast<size_t>(m) * K + k] = pick;
                    pm[static_cast<size_t>(pick)] = 0.0;
                }
                std::vector<double> top_s(K);
                std::vector<double> scores(E);
                for (int e = 0; e < E; ++e) {
                    const double z = logit_dist(rng);
                    scores[static_cast<size_t>(e)] = 1.0 / (1.0 + std::exp(-z));
                }
                std::partial_sort(scores.begin(), scores.begin() + K, scores.end(), std::greater<double>());
                double ws = 0.0;
                for (int k = 0; k < K; ++k) { top_s[static_cast<size_t>(k)] = scores[static_cast<size_t>(k)]; ws += top_s[static_cast<size_t>(k)]; }
                for (int k = 0; k < K; ++k) {
                    w[static_cast<size_t>(m) * K + k] = static_cast<float>((top_s[static_cast<size_t>(k)] / ws) * 3.16);
                }
            }
            ids_orig = ids;
            w_orig = w;

            SingletonPruneStats st;
            if (exact_th18) {
                st = singleton_prune_batch_exact_th18_cpu(
                    ids.data(), w.data(), vecs.data(), nu_d.data(), M, E, K, D, eps, 4);
            } else {
                st = singleton_prune_batch_cpu(
                    ids.data(), w.data(), nu_f.data(), M, E, K, eps, 4, D, 3.5f);
            }
            total_base_u += st.base_unique;
            total_kept_u += st.kept_unique;
            shared_drop  += st.shared_dropped;
            top1_drop    += st.top1_dropped;

            // Independently re-verify zero shared multi-row experts dropped and cosine bound.
            for (int m = 0; m < M; ++m) {
                std::vector<double> h_full(D, 0.0), h_s(D, 0.0);
                for (int k = 0; k < K; ++k) {
                    const size_t p = static_cast<size_t>(m) * K + k;
                    const int32_t e0 = ids_orig[p];
                    const double w0 = static_cast<double>(w_orig[p]);
                    const double* v = vecs.data() + static_cast<size_t>(e0) * D;
                    for (int d = 0; d < D; ++d) h_full[static_cast<size_t>(d)] += w0 * v[d];
                    if (ids[p] >= 0) {
                        const double ws_v = static_cast<double>(w[p]);
                        for (int d = 0; d < D; ++d) h_s[static_cast<size_t>(d)] += ws_v * v[d];
                    } else {
                        // Confirm pruned expert occurred in exactly 1 row!
                        std::set<int> rows;
                        for (int qm = 0; qm < M; ++qm)
                            for (int qk = 0; qk < K; ++qk)
                                if (ids_orig[static_cast<size_t>(qm) * K + qk] == e0) rows.insert(qm);
                        if (rows.size() >= 2) ++shared_drop;
                    }
                }
                const double cv = vec_cosine(h_s, h_full);
                min_cos = std::min(min_cos, cv);
                sum_cos += cv;
                if (cv < cos_bound - 1e-12) ++viol;
                ++tokens;
            }
        }
        const double bu = static_cast<double>(total_base_u) / n_waves;
        const double ku = static_cast<double>(total_kept_u) / n_waves;
        const double red = (bu > 0.0) ? (100.0 * (bu - ku) / bu) : 0.0;
        std::printf("[stress] %-5s M=%d eps=%.2f waves=%d uniq=%.2f->%.2f (%.2f%%) min_cos=%.5f bound=%.5f viol=%lld shared_drop=%lld top1_drop=%lld\n",
                    exact_th18 ? "EXACT" : "S2S4", M, static_cast<double>(eps), n_waves,
                    bu, ku, red, min_cos, cos_bound,
                    static_cast<long long>(viol),
                    static_cast<long long>(shared_drop),
                    static_cast<long long>(top1_drop));
        check(shared_drop == 0, "0 shared multi-row experts dropped");
        check(top1_drop == 0, "0 top-1 experts dropped");
        check(viol == 0, "0 tangent-sphere certificate violations");
    };

    // > 12,000 total waves (48,000+ tokens) across M=2..6 and eps=0.05..0.25.
    for (int M : {2, 3, 4, 5, 6}) {
        run_sweep(false, M, 0.25f, 1000);
        run_sweep(true,  M, 0.25f, 1000);
    }
    run_sweep(false, 4, 0.15f, 1000);
    run_sweep(false, 4, 0.20f, 1000);
    run_sweep(false, 4, 0.05f, 500);
    run_sweep(true,  4, 0.20f, 500);
}

void test_graph_any_order_signatures() {
    const std::pair<const char*, bool> kSigs[] = {
        {"void hf::nemochonk::w81_gdp_router::nemochonk_router_topk_w32_e512_wss_kernel<false, true>(float const*, float const*, bool, float, __half const*, int*, float*, int, int, int, int const*, float, int, float, int, bool)", true},
        {"void hf::nemochonk::w81_gdp_router::nemochonk_router_topk_w32_e512_wss_kernel<true, true>(float const*, float const*, bool, float, __half const*, int*, float*, int, int, int, int const*, float, int, float, int, bool)", true},
        {"void hf::nemochonk::w81_gdp_router::nemochonk_wss_moe_singleton_prune_kernel(int*, float*, __half const*, int, int, int, int, int, float, float, int const*)", true},
        {"void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_wss_kernel<false, true, true>(float const*, float const*, bool, float, int*, float*, hf::nemochonk::Exl3GroupPlanDev*, int, int, int, int, int const*, float, int, float, int, bool, float const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int, __half const*, __half const*, float, int, int, float)", true},
    };
    for (const auto& [sig, want_moe] : kSigs) {
        const auto parsed = hf::any_order::parse_signature(sig);
        check(!parsed.opaque && !parsed.args.empty(), std::string("parse_signature non-opaque & non-empty: ") + sig);
        bool has_opaque = parsed.opaque;
        for (const auto& a : parsed.args) {
            if (a == hf::any_order::Arg::Opaque) has_opaque = true;
        }
        check(!has_opaque, std::string("0 Arg::Opaque: ") + sig);
        const auto qa = hf::any_order::classify_queue_affinity(sig, {}, {});
        if (want_moe) {
            check(qa == hf::any_order::QueueAffinity::RoutedMoE,
                  std::string("RoutedMoE affinity: ") + sig);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    test_settings_registry();
    test_fp16_bf16_conversions();
    test_loader_formats_and_fail_closed();
    if (argc >= 3) {
        test_real_python_parity(argv[1], argv[2]);
    }
    test_part2_adversarial_invariants();
    test_part2_12000_waves_zero_violations();
    test_graph_any_order_signatures();

    std::printf("W87-T1 WSS-MoE CPU tests: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
