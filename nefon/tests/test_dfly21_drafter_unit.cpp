// ============================================================================
// Wave-31B Lane 2: Standalone CPU Unit & Parity Test for DFly2.1-Lite Drafter
//   Strictly 0% GPU (pure C++20, zero CUDA/HIP runtime calls).
//   Compile:
//     g++ -O2 -std=c++20 -Wall -Wextra -Werror -I nefon/include
//       nefon/tests/test_dfly21_drafter_unit.cpp -o /tmp/test_dfly21_drafter_unit
//   Run:
//     /tmp/test_dfly21_drafter_unit [path_to_safetensors] [--dump-ref /tmp/ref.bin]
// ============================================================================

#include "nemochonk_dfly21_drafter.cuh"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace hf::nemochonk::dfly21_rt;

namespace {

constexpr const char* kDefaultWeightsPath =
    "/mnt/c/AI/models/core_v7_sprint2_artifacts/dfly21_v31_g4_out/dfly21_lite_int8.safetensors";

float det_val(uint32_t seed) noexcept {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

void write_f32_vec(std::ofstream& ofs, const std::vector<float>& v) {
    const uint32_t n = static_cast<uint32_t>(v.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void write_i32_vec(std::ofstream& ofs, const std::vector<int32_t>& v) {
    const uint32_t n = static_cast<uint32_t>(v.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(int32_t)));
}

bool all_finite(const std::vector<float>& v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

std::string resolve_expected_sha256(const std::string& weights_path) {
    const size_t slash = weights_path.find_last_of("/\\");
    const std::string dir = (slash == std::string::npos) ? "." : weights_path.substr(0, slash);
    const std::string manifest_path = dir + "/dfly21_lite_manifest.json";
    std::ifstream ifs(manifest_path);
    if (!ifs) return kDefaultWeightsSha256;
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const std::string key = "\"weights_sha256\"";
    size_t pos = txt.find(key);
    if (pos == std::string::npos) return kDefaultWeightsSha256;
    pos = txt.find(':', pos + key.size());
    if (pos == std::string::npos) return kDefaultWeightsSha256;
    const size_t q0 = txt.find('"', pos + 1);
    if (q0 == std::string::npos) return kDefaultWeightsSha256;
    const size_t q1 = txt.find('"', q0 + 1);
    if (q1 == std::string::npos || (q1 - q0 - 1) != 64u) return kDefaultWeightsSha256;
    return txt.substr(q0 + 1, 64u);
}

// Host mirror of the GPU 2-slice residual INT8 + v_dot4_i32_iu8 (sudot4) math.
void i8_linear_2slice_cpu(
    const float* x,
    const DFly21QuantTensorCPU& w,
    float* y,
    int M,
    const float* bias = nullptr) noexcept
{
    const int N = static_cast<int>(w.rows);
    const int K = static_cast<int>(w.cols);
    std::vector<int8_t> qhi(static_cast<size_t>(K)), qlo(static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * size_t(K);
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(xm[k]));
        const float s_hi = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_hi = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < K; ++k) {
            const float qf = xm[k] * inv_hi;
            const int32_t h = std::clamp(static_cast<int32_t>(std::lrint(qf)), -127, 127);
            const int32_t l = std::clamp(static_cast<int32_t>(std::lrint((qf - static_cast<float>(h)) * 128.0f)), -127, 127);
            qhi[size_t(k)] = static_cast<int8_t>(h);
            qlo[size_t(k)] = static_cast<int8_t>(l);
        }
        float* ym = y + size_t(m) * size_t(N);
        for (int n = 0; n < N; ++n) {
            const int8_t* wn = w.data.data() + size_t(n) * size_t(K);
            int32_t acc_hi = 0, acc_lo = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t wv = static_cast<int32_t>(wn[k]);
                acc_hi += wv * static_cast<int32_t>(qhi[size_t(k)]);
                acc_lo += wv * static_cast<int32_t>(qlo[size_t(k)]);
            }
            const float dot = (static_cast<float>(acc_hi) + static_cast<float>(acc_lo) * (1.0f / 128.0f)) * s_hi;
            float v = dot * w.scale[size_t(n)];
            if (bias) v += bias[n];
            ym[n] = v;
        }
    }
}

float max_rel_err(const std::vector<float>& ref, const std::vector<float>& got) noexcept {
    float max_abs = 0.0f, max_mag = 1e-12f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_mag = std::max(max_mag, std::fabs(ref[i]));
    }
    return max_abs / max_mag;
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights_path = kDefaultWeightsPath;
    std::string dump_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump-ref" && i + 1 < argc) {
            dump_path = argv[++i];
        } else {
            weights_path = arg;
        }
    }

    // 1. Load & validate REAL dfly21_lite_int8.safetensors (91 tensors + manifest/default SHA-256)
    const std::string expected_sha256 = resolve_expected_sha256(weights_path);
    DFly21CpuWeights w;
    std::string err;
    if (!load_dfly21_safetensors_cpu(weights_path, w, &err, /*verify_sha256=*/false)) {
        std::cerr << "[FAIL] load_dfly21_safetensors_cpu: " << err << "\n";
        return 1;
    }
    if (w.file_bytes != kDefaultWeightsFileBytes) {
        std::cerr << "[FAIL] file_bytes=" << w.file_bytes << " expected " << kDefaultWeightsFileBytes << "\n";
        return 1;
    }
    if (w.num_tensors != kExpectedNumTensors) {
        std::cerr << "[FAIL] num_tensors=" << w.num_tensors << " expected " << kExpectedNumTensors << "\n";
        return 1;
    }
    const std::string actual_sha256 = sha256_file_hex(weights_path);
    if (actual_sha256 != expected_sha256) {
        std::cerr << "[FAIL] sha256 mismatch: got " << actual_sha256
                  << " expected " << expected_sha256 << "\n";
        return 1;
    }
    // Also verify header default matches the promoted v3.1 artifact.
    if (actual_sha256 != kDefaultWeightsSha256) {
        std::cerr << "[FAIL] kDefaultWeightsSha256=" << kDefaultWeightsSha256
                  << " != actual " << actual_sha256 << "\n";
        return 1;
    }
    std::cout << "[PASS] Loaded real safetensors: " << w.num_tensors << " tensors, "
              << w.file_bytes << " bytes, sha256=" << actual_sha256 << "\n";

    // Spot-check exact shapes & payload sum
    assert(w.fuse_proj.rows == 3072 && w.fuse_proj.cols == 9216);
    assert(w.layers[0].q_proj.rows == 3072 && w.layers[0].q_proj.cols == 3072);
    assert(w.layers[0].k_proj.rows == 256 && w.layers[0].k_proj.cols == 3072);
    assert(w.layers[0].gate_proj.rows == 4096 && w.layers[0].down_proj.cols == 4096);
    assert(w.lc_v_proj[7].rows == 128 && w.lc_u_proj[7].rows == 3072);
    assert(w.conf_in_proj.rows == 128 && w.conf_out_proj.rows == 1);
    assert(w.lt_in_proj.rows == 512 && w.lt_in_proj.cols == 6145);

    // 2. Deterministic synthetic inputs (M = 8, FP32 target KV + sparse top-k with -1 padding)
    constexpr int M = 8;
    constexpr int D = static_cast<int>(kHiddenSize);
    constexpr int HD = static_cast<int>(kHeadDim);
    constexpr int S_CTX = 12;
    constexpr int TOPK = 6;

    std::vector<float> anchor(D), h0(D), h1(D), h2(D), carry(3 * D);
    for (int i = 0; i < D; ++i) {
        anchor[size_t(i)] = det_val(uint32_t(1000 + i));
        h0[size_t(i)] = det_val(uint32_t(5000 + i));
        h1[size_t(i)] = det_val(uint32_t(9000 + i));
        h2[size_t(i)] = det_val(uint32_t(13000 + i));
    }
    for (int i = 0; i < 3 * D; ++i) {
        carry[size_t(i)] = det_val(uint32_t(20000 + i));
    }

    std::vector<float> k57(S_CTX * HD), v57(S_CTX * HD), k64(S_CTX * HD), v64(S_CTX * HD);
    for (int i = 0; i < S_CTX * HD; ++i) {
        k57[size_t(i)] = det_val(uint32_t(30000 + i));
        v57[size_t(i)] = det_val(uint32_t(40000 + i));
        k64[size_t(i)] = det_val(uint32_t(50000 + i));
        v64[size_t(i)] = det_val(uint32_t(60000 + i));
    }
    std::vector<int32_t> idx57 = {1, 4, 7, 10, -1, 11};
    std::vector<int32_t> idx64 = {0, 3, 5, 8, 9, -1};
    int32_t cnt57 = TOPK, cnt64 = TOPK;

    DFly21TargetKvView kv_f32;
    kv_f32.format = TargetKvFormat::kFloat32;
    kv_f32.k_f32[0] = k57.data(); kv_f32.v_f32[0] = v57.data();
    kv_f32.k_f32[1] = k64.data(); kv_f32.v_f32[1] = v64.data();
    kv_f32.topk_idx[0] = idx57.data(); kv_f32.topk_idx[1] = idx64.data();
    kv_f32.topk_count[0] = &cnt57; kv_f32.topk_count[1] = &cnt64;
    kv_f32.past_len = S_CTX;
    kv_f32.topk_cap = TOPK;

    std::vector<float> slot_h(M * D), corr_h(M * D), conf(M);
    dfly21_cpu_forward(
        w, anchor.data(), h0.data(), h1.data(), h2.data(), &kv_f32, M,
        corr_h.data(), conf.data(), /*carry_embeds=*/nullptr, 0, slot_h.data());
    assert(all_finite(slot_h) && all_finite(corr_h) && all_finite(conf));
    for (int s = 0; s < M; ++s) {
        assert(conf[size_t(s)] > 0.0f && conf[size_t(s)] < 1.0f);
    }

    // 3. Test prediction_carry mode differs from mask mode & stays finite
    std::vector<float> corr_carry(M * D), conf_carry(M);
    dfly21_cpu_forward(
        w, anchor.data(), h0.data(), h1.data(), h2.data(), &kv_f32, M,
        corr_carry.data(), conf_carry.data(), carry.data(), 3);
    assert(all_finite(corr_carry) && all_finite(conf_carry));
    float carry_delta = 0.0f;
    for (size_t i = 0; i < corr_h.size(); ++i) {
        carry_delta = std::max(carry_delta, std::fabs(corr_carry[i] - corr_h[i]));
    }
    assert(carry_delta > 1e-4f);

    // 4. Test EDEN K4V2 240 B/tok decoder path produces finite outputs (non-zero KV rows)
    std::vector<uint8_t> eden57(size_t(4) * kK4V2RowBytes, 0x55u);
    std::vector<uint8_t> eden64(size_t(4) * kK4V2RowBytes, 0xAAu);
    const uint16_t h1_bits = 0x3800u; // 0.5 in FP16
    for (size_t r = 0; r < 4; ++r) {
        for (size_t g = 0; g < 8; ++g) {
            std::memcpy(eden57.data() + r * kK4V2RowBytes + 192 + g * 2, &h1_bits, 2);
            std::memcpy(eden57.data() + r * kK4V2RowBytes + 208 + g * 2, &h1_bits, 2);
            std::memcpy(eden64.data() + r * kK4V2RowBytes + 192 + g * 2, &h1_bits, 2);
            std::memcpy(eden64.data() + r * kK4V2RowBytes + 208 + g * 2, &h1_bits, 2);
        }
    }
    DFly21TargetKvView kv_eden;
    kv_eden.format = TargetKvFormat::kEdenK4V2;
    kv_eden.kv_bytes[0] = eden57.data();
    kv_eden.kv_bytes[1] = eden64.data();
    kv_eden.past_len = 4;
    kv_eden.topk_cap = 4;
    std::vector<float> corr_eden(M * D), conf_eden(M);
    dfly21_cpu_forward(
        w, anchor.data(), h0.data(), h1.data(), h2.data(), &kv_eden, M,
        corr_eden.data(), conf_eden.data());
    assert(all_finite(corr_eden) && all_finite(conf_eden));

    // 5. Test LiteTree scorer (odd K=6145!)
    constexpr int LM = 2, LC = 3;
    std::vector<float> lp = {-0.2f, -1.1f, -2.5f, -0.5f, -0.8f, -1.9f};
    std::vector<float> lt_h(corr_h.begin(), corr_h.begin() + LM * D);
    std::vector<float> cand_e(LM * LC * D);
    for (int i = 0; i < LM * LC * D; ++i) cand_e[size_t(i)] = det_val(uint32_t(70000 + i));
    std::vector<float> lt_scores(LM * LC);
    dfly21_cpu_litetree_score(w, lp.data(), lt_h.data(), cand_e.data(), LM, LC, lt_scores.data());
    assert(all_finite(lt_scores));

    // 6. Test select_optimal_k_host
    const float p_hi[8] = {0.95f, 0.92f, 0.90f, 0.85f, 0.80f, 0.70f, 0.20f, 0.10f};
    const float p_lo[8] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int k_hi = select_optimal_k_host(p_hi, 8, 0.7325f);
    const int k_lo = select_optimal_k_host(p_lo, 8, 0.7325f);
    assert(k_hi >= 2 && k_hi <= 8);
    assert(k_lo == 1);

    // 7. Verify 2-slice residual INT8 (v_dot4_i32_iu8) parity < 1e-3 vs FP32 reference!
    {
        std::vector<float> q_ref(D), q_2s(D);
        detail::i8_linear_cpu(anchor.data(), w.layers[0].q_proj, q_ref.data(), 1);
        i8_linear_2slice_cpu(anchor.data(), w.layers[0].q_proj, q_2s.data(), 1);
        const float rel_q = max_rel_err(q_ref, q_2s);

        std::vector<float> g_ref(kIntermediateSize), g_2s(kIntermediateSize);
        detail::i8_linear_cpu(h0.data(), w.layers[0].gate_proj, g_ref.data(), 1);
        i8_linear_2slice_cpu(h0.data(), w.layers[0].gate_proj, g_2s.data(), 1);
        const float rel_g = max_rel_err(g_ref, g_2s);

        std::vector<float> d_in(kIntermediateSize);
        for (size_t i = 0; i < d_in.size(); ++i) d_in[i] = det_val(uint32_t(80000 + i));
        d_in[17] = 8.0f; // inject strong outlier (~32x RMS) to stress 2-slice dynamic range!
        std::vector<float> d_ref(D), d_2s(D);
        detail::i8_linear_cpu(d_in.data(), w.layers[0].down_proj, d_ref.data(), 1);
        i8_linear_2slice_cpu(d_in.data(), w.layers[0].down_proj, d_2s.data(), 1);
        const float rel_d = max_rel_err(d_ref, d_2s);

        if (!(rel_q < 1e-3f && rel_g < 1e-3f && rel_d < 1e-3f)) {
            std::cerr << "[FAIL] 2-slice sdot4 parity exceeded 1e-3: q=" << rel_q
                      << " gate=" << rel_g << " down_outlier=" << rel_d << "\n";
            return 1;
        }
        std::cout << "[PASS] 2-slice INT8 (sdot4) vs FP32 parity: q_rel=" << rel_q
                  << " gate_rel=" << rel_g << " down_32x_outlier_rel=" << rel_d << "\n";
    }

    // 8. Non-GPU stub check
    DFly21LiteDrafter drafter;
    assert(!drafter.is_loaded());

    std::cout << "[PASS] CPU forward finite (M=8, carry_delta=" << carry_delta
              << ", conf[0]=" << conf[0] << ", conf[7]=" << conf[7]
              << ", k_hi=" << k_hi << ", k_lo=" << k_lo
              << ", lt[0]=" << lt_scores[0] << ")\n";

    if (!dump_path.empty()) {
        std::ofstream ofs(dump_path, std::ios::binary);
        assert(ofs.good());
        write_f32_vec(ofs, anchor);
        write_f32_vec(ofs, h0);
        write_f32_vec(ofs, h1);
        write_f32_vec(ofs, h2);
        write_f32_vec(ofs, carry);
        write_f32_vec(ofs, k57);
        write_f32_vec(ofs, v57);
        write_f32_vec(ofs, k64);
        write_f32_vec(ofs, v64);
        write_i32_vec(ofs, idx57);
        write_i32_vec(ofs, idx64);
        write_f32_vec(ofs, slot_h);
        write_f32_vec(ofs, corr_h);
        write_f32_vec(ofs, conf);
        write_f32_vec(ofs, corr_carry);
        write_f32_vec(ofs, conf_carry);
        write_f32_vec(ofs, lp);
        write_f32_vec(ofs, lt_h);
        write_f32_vec(ofs, cand_e);
        write_f32_vec(ofs, lt_scores);
        std::cout << "[PASS] Dumped CPU reference bundle to " << dump_path << "\n";
    }
    return 0;
}
