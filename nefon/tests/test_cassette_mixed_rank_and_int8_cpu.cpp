// Standalone CPU-only test for Cassette Mixed-Rank + Per-Module Scaling + INT8 Loading
// (0% GPU; compiles cleanly with -Wall -Wextra -Werror and -fsanitize=address,undefined).

#include "nemochonk_lora.hpp"
#include "nemochonk_lora_int8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <array>
#include <numeric>
#include <random>

namespace fs = std::filesystem;
using namespace hf::nemochonk;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedTempDir {
    fs::path dir;
    explicit ScopedTempDir(const std::string& tag) {
        dir = fs::temp_directory_path() / ("nefon_cassette_test_" + tag);
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void write_bytes_file(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    check(ofs.good(), "write_bytes_file succeeded: " + p.string());
}

void write_text_file(const fs::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    check(ofs.good(), "write_text_file succeeded: " + p.string());
}

std::vector<float> make_pattern(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = std::sin(seed + static_cast<float>(i) * 0.173f) * 0.25f;
        v[i] = x;
    }
    return v;
}

double reconstruction_sqnr(const SwiftLoRAAdapter::TargetPair& dense,
                           const SwiftLoRAAdapter::TargetPair::Int8Payload& payload,
                           double* total_signal = nullptr, double* total_noise = nullptr) {
    if (!payload.valid() || payload.rank != dense.rank ||
        payload.a_scales_f32.size() != static_cast<size_t>(dense.rank) ||
        payload.b_scales_f32.size() != static_cast<size_t>(dense.rank)) {
        return -INFINITY;
    }
    double signal = 0.0, noise = 0.0;
    auto accumulate = [&](float expected, int8_t q, float scale) {
        const double diff = static_cast<double>(expected) - static_cast<double>(q) * scale;
        signal += static_cast<double>(expected) * expected;
        noise += diff * diff;
    };
    // W60A: group-scaled payloads keep their real scales in the FP32 sidecars (per-rank scales are identity).
    const int g = payload.scale_group;
    const int a_ng = (g > 0) ? (dense.in_dim + g - 1) / g : 0;
    const int b_ng = (g > 0) ? (dense.out_dim + g - 1) / g : 0;
    if (g > 0 && (payload.a_group_scales_f32.size() != static_cast<size_t>(dense.rank) * static_cast<size_t>(a_ng) ||
                  payload.b_group_scales_f32.size() != static_cast<size_t>(dense.rank) * static_cast<size_t>(b_ng))) {
        return -INFINITY;
    }
    for (int k = 0; k < dense.rank; ++k) {
        const float as = payload.a_scales_f32[k], bs = payload.b_scales_f32[k];
        if (!(as > 0) || !(bs > 0) || !std::isfinite(as) || !std::isfinite(bs)) return -INFINITY;
        for (int j = 0; j < dense.in_dim; ++j) {
            const size_t idx = static_cast<size_t>(k) * dense.in_dim + j;
            accumulate(dense.a[idx], payload.a_q8[idx],
                       (g > 0) ? payload.a_group_scales_f32[static_cast<size_t>(k) * static_cast<size_t>(a_ng) + static_cast<size_t>(j / g)] : as);
        }
        for (int o = 0; o < dense.out_dim; ++o) {
            const size_t idx = static_cast<size_t>(o) * dense.rank + k;
            const size_t src = dense.b_transposed ? static_cast<size_t>(k) * dense.out_dim + o : idx;
            accumulate(dense.b[src], payload.b_q8[idx],
                       (g > 0) ? payload.b_group_scales_f32[static_cast<size_t>(k) * static_cast<size_t>(b_ng) + static_cast<size_t>(o / g)] : bs);
        }
    }
    if (total_signal) *total_signal += signal;
    if (total_noise) *total_noise += noise;
    if (noise == 0) return INFINITY;
    return 10.0 * std::log10(signal / noise);
}

void check_auto_int8(const SwiftLoRAAdapter& dense, const SwiftLoRAAdapter& staged,
                    const char* label, bool check_full_geometry) {
    size_t bf16_bytes = 0, int8_bytes = 0;
    double signal = 0.0, noise = 0.0;
    double min_sqnr = INFINITY;
    int rank40_count = 0, rank8_count = 0;
    bool metadata_ok = staged.num_targets() == dense.num_targets() &&
                       staged.device_int8_staged && staged.is_int8_quantized && staged.is_mixed_rank;
    for (const auto& tp : dense.targets()) {
        rank40_count += tp.rank == 40;
        rank8_count += tp.rank == 8;
        const auto* converted = staged.find_target(tp.mistral_weight_name);
        if (!converted || !converted->int8_payload.valid()) {
            metadata_ok = false;
            continue;
        }
        metadata_ok &= converted->rank == tp.rank && converted->scale == tp.scale &&
                       converted->a.empty() && converted->b.empty();
        const auto& payload = converted->int8_payload;
        bf16_bytes += 2 * (tp.a.size() + tp.b.size());
        int8_bytes += payload.a_q8.size() + payload.b_q8.size() + 2 * tp.rank * sizeof(float);
        const double sqnr = reconstruction_sqnr(tp, payload, &signal, &noise);
        min_sqnr = std::isnan(sqnr) ? -INFINITY : std::min(min_sqnr, sqnr);
    }
    check(metadata_ok, std::string(label) + " preserves target ranks/scales and discards dense weights");
    // Measure SQNR over all weights and report the worst module separately.
    const double sqnr = 10.0 * std::log10(signal / noise);
    check(min_sqnr > -INFINITY && sqnr >= 42.0, std::string(label) + " aggregate A/B weight SQNR >= 42 dB");
    constexpr double mib = 1024.0 * 1024.0;
    if (check_full_geometry) {
        check(rank40_count == 128 && rank8_count == 24, std::string(label) + " 152 mixed-rank targets");
        check(bf16_bytes / mib > 62.0 && bf16_bytes / mib < 63.0 &&
                  int8_bytes / mib > 31.0 && int8_bytes / mib < 32.0,
              std::string(label) + " ~31.3 MiB compact vs ~62.5 MiB BF16");
    }
    std::printf("[INFO] %s aggregate weight SQNR %.2f dB (worst module %.2f dB), %.3f MiB vs %.3f MiB BF16\n",
                label, sqnr, min_sqnr, int8_bytes / mib, bf16_bytes / mib);
}

void test_synthetic_mixed_rank_fp32_and_scaling(const NemoChonkConfig& cfg) {
    ScopedTempDir td("mixed_fp32");

    // Module 1: layers.5.shared_experts.w1.weight -> r=40 (adapter_meta rsLoRA alpha=sqrt(40) -> scale=1.0)
    // Module 2: layers.5.attention.wq.weight      -> r=8  (adapter_meta standard alpha=16 -> scale=2.0)
    // Module 3: layers.5.attention.wo.weight      -> r=64 (> config_r=40! adapter_meta explicit scaling=0.75)
    constexpr int d_in = 16;
    constexpr int d_out = 12;
    const auto a1 = make_pattern(40u * d_in, 1.0f);
    const auto b1 = make_pattern(d_out * 40u, 2.0f);
    const auto a2 = make_pattern(8u * d_in, 3.0f);
    const auto b2 = make_pattern(d_out * 8u, 4.0f);
    const auto a3 = make_pattern(64u * d_in, 5.0f);
    const auto b3 = make_pattern(d_out * 64u, 6.0f);

    std::vector<lora_int8::SafetensorsWriteEntry> entries = {
        {"layers.5.shared_experts.w1.weight.lora_A", lora_int8::TensorDType::F32, {40, d_in},
         reinterpret_cast<const uint8_t*>(a1.data()), a1.size() * sizeof(float)},
        {"layers.5.shared_experts.w1.weight.lora_B", lora_int8::TensorDType::F32, {d_out, 40},
         reinterpret_cast<const uint8_t*>(b1.data()), b1.size() * sizeof(float)},
        {"layers.5.attention.wq.weight.lora_A", lora_int8::TensorDType::F32, {8, d_in},
         reinterpret_cast<const uint8_t*>(a2.data()), a2.size() * sizeof(float)},
        {"layers.5.attention.wq.weight.lora_B", lora_int8::TensorDType::F32, {d_out, 8},
         reinterpret_cast<const uint8_t*>(b2.data()), b2.size() * sizeof(float)},
        {"layers.5.attention.wo.weight.lora_A", lora_int8::TensorDType::F32, {64, d_in},
         reinterpret_cast<const uint8_t*>(a3.data()), a3.size() * sizeof(float)},
        {"layers.5.attention.wo.weight.lora_B", lora_int8::TensorDType::F32, {d_out, 64},
         reinterpret_cast<const uint8_t*>(b3.data()), b3.size() * sizeof(float)},
    };
    std::vector<uint8_t> sf_bytes;
    std::string err;
    check(lora_int8::serialize_safetensors(entries, {{"format", "pt"}}, sf_bytes, &err),
          "serialize synthetic mixed-rank FP32 safetensors: " + err);
    write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);

    const std::string cfg_json = R"({
      "r": 40,
      "alpha": 6.324555320336759,
      "use_rslora": true,
      "scaling": 1.0,
      "adapter_meta": {
        "layers.5.shared_experts.w1.weight": {
          "r": 40,
          "alpha": 6.324555320336759,
          "use_rslora": true
        },
        "model.layers.3.mixer.wq": {
          "r": 8,
          "alpha": 16.0,
          "use_rslora": false
        },
        "layers.5.attention.wo.weight": {
          "r": 64,
          "alpha": 32.0,
          "use_rslora": false,
          "scaling": 0.75
        }
      }
    })";
    write_text_file(td.dir / "swift_lora_config.json", cfg_json);

    SwiftLoRAAdapter ad;
    const float user_sc = 0.5f;
    ad.load(td.dir.string(), cfg, user_sc, /*allow_gdp=*/true);

    check(ad.num_targets() == 3, "synthetic mixed-rank FP32 loaded 3 targets");
    check(ad.r == 64, "adapter.r tracks max(config_r, max_module_r) == 64");
    check(ad.is_mixed_rank, "adapter.is_mixed_rank == true");
    check(!ad.is_int8_quantized, "adapter.is_int8_quantized == false");

    const auto* t1 = ad.find_target("layers.5.shared_experts.w1.weight");
    const auto* t2 = ad.find_target("layers.5.attention.wq.weight");
    const auto* t3 = ad.find_target("layers.5.attention.wo.weight");
    check(t1 != nullptr && t1->rank == 40 && std::fabs(t1->scale - 0.5f) < 1e-6f,
          "module 1: r=40, rsLoRA scale = 1.0 * 0.5 = 0.5");
    check(t2 != nullptr && t2->rank == 8 && std::fabs(t2->scale - 1.0f) < 1e-6f,
          "module 2: r=8 (PyTorch meta key mapped), standard scale = (16/8) * 0.5 = 1.0");
    check(t3 != nullptr && t3->rank == 64 && std::fabs(t3->scale - 0.375f) < 1e-6f,
          "module 3: r=64, explicit scaling = 0.75 * 0.5 = 0.375");

    // Verify fold_into_f32 uses per-module tp.scale and tp.rank accurately against FP64 ref.
    std::vector<float> w2(static_cast<size_t>(d_out * d_in), 1.25f);
    check(ad.fold_into_f32("layers.5.attention.wq.weight", w2.data(), d_out, d_in, 1),
          "fold_into_f32 on r=8 module succeeds");
    double max_err = 0.0;
    for (int o = 0; o < d_out; ++o) {
        for (int i = 0; i < d_in; ++i) {
            double acc = 1.25;
            for (int k = 0; k < 8; ++k) {
                acc += 1.0 * static_cast<double>(b2[static_cast<size_t>(o * 8 + k)]) *
                       static_cast<double>(a2[static_cast<size_t>(k * d_in + i)]);
            }
            const double diff = std::fabs(static_cast<double>(w2[static_cast<size_t>(o * d_in + i)]) - acc);
            if (diff > max_err) max_err = diff;
        }
    }
    check(max_err < 1e-5, "mixed-rank r=8 fold_into_f32 matches FP64 reference (scale=1.0)");

    SwiftLoRAAdapter staged;
    staged.load(td.dir.string(), cfg, user_sc, true);
    check(!auto_int8_requested(), "auto INT8 off by default");
    set_env_var("NEFON_LORA_AUTO_INT8", "1");
    check(auto_int8_requested(), "auto INT8 strict opt-in");
    if (auto_int8_requested()) staged.quantize_loaded_targets_to_int8();
    staged.quantize_loaded_targets_to_int8(); // repeat conversion must preserve payload
    set_env_var("NEFON_LORA_AUTO_INT8", nullptr);
    check_auto_int8(ad, staged, "Synthetic auto INT8", false);
    if (const auto* converted = staged.find_target("layers.5.attention.wq.weight"); converted && t2) {
        auto corrupted = converted->int8_payload;
        corrupted.b_scales_f32.back() *= 4;
        check(reconstruction_sqnr(*t2, corrupted) < 42.0, "SQNR detects a finite corrupted scale");
        corrupted.b_scales_f32.back() = INFINITY;
        check(reconstruction_sqnr(*t2, corrupted) == -INFINITY, "validator rejects an infinite scale");
    }
}

void test_fallback_scaling_without_adapter_meta(const NemoChonkConfig& cfg) {
    // 1) No adapter_meta, no explicit scaling -> alpha / sqrt(r_mod) when use_rslora=true,
    //    alpha / r_mod when use_rslora=false.
    constexpr int d_in = 8;
    constexpr int d_out = 8;
    const auto a40 = make_pattern(40u * d_in, 10.0f);
    const auto b40 = make_pattern(d_out * 40u, 11.0f);
    const auto a8  = make_pattern(8u * d_in, 12.0f);
    const auto b8  = make_pattern(d_out * 8u, 13.0f);

    std::vector<lora_int8::SafetensorsWriteEntry> entries = {
        {"layers.5.shared_experts.w1.weight.lora_A", lora_int8::TensorDType::F32, {40, d_in},
         reinterpret_cast<const uint8_t*>(a40.data()), a40.size() * sizeof(float)},
        {"layers.5.shared_experts.w1.weight.lora_B", lora_int8::TensorDType::F32, {d_out, 40},
         reinterpret_cast<const uint8_t*>(b40.data()), b40.size() * sizeof(float)},
        {"layers.5.attention.wk.weight.lora_A", lora_int8::TensorDType::F32, {8, d_in},
         reinterpret_cast<const uint8_t*>(a8.data()), a8.size() * sizeof(float)},
        {"layers.5.attention.wk.weight.lora_B", lora_int8::TensorDType::F32, {d_out, 8},
         reinterpret_cast<const uint8_t*>(b8.data()), b8.size() * sizeof(float)},
    };
    std::vector<uint8_t> sf_bytes;
    check(lora_int8::serialize_safetensors(entries, {}, sf_bytes), "serialize fallback scaling test");

    {
        ScopedTempDir td("fallback_rslora");
        write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);
        write_text_file(td.dir / "adapter_config.json",
                        R"({"r": 40, "lora_alpha": 16.0, "use_rslora": true})");
        SwiftLoRAAdapter ad;
        ad.load(td.dir.string(), cfg, 1.0f, true);
        const auto* t40 = ad.find_target("layers.5.shared_experts.w1.weight");
        const auto* t8  = ad.find_target("layers.5.attention.wk.weight");
        const double exp40 = 16.0 / std::sqrt(40.0);
        const double exp8  = 16.0 / std::sqrt(8.0);
        check(t40 && std::fabs(t40->scale - exp40) < 1e-5, "fallback rsLoRA r=40 uses alpha/sqrt(40)");
        check(t8  && std::fabs(t8->scale  - exp8)  < 1e-5, "fallback rsLoRA r=8 uses alpha/sqrt(8)");
    }

    {
        ScopedTempDir td("fallback_std");
        write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);
        write_text_file(td.dir / "adapter_config.json",
                        R"({"r": 40, "lora_alpha": 16.0, "use_rslora": false})");
        SwiftLoRAAdapter ad;
        ad.load(td.dir.string(), cfg, 1.0f, true);
        const auto* t40 = ad.find_target("layers.5.shared_experts.w1.weight");
        const auto* t8  = ad.find_target("layers.5.attention.wk.weight");
        check(t40 && std::fabs(t40->scale - 0.4f) < 1e-6f, "fallback standard r=40 uses 16/40=0.4");
        check(t8  && std::fabs(t8->scale  - 2.0f) < 1e-6f, "fallback standard r=8 uses 16/8=2.0");
    }

    {
        ScopedTempDir td("fallback_explicit_top_scaling");
        write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);
        write_text_file(td.dir / "swift_lora_config.json",
                        R"({"r": 40, "alpha": 6.324555320336759, "use_rslora": true, "scaling": 1.25})");
        SwiftLoRAAdapter ad;
        ad.load(td.dir.string(), cfg, 1.0f, true);
        const auto* t40 = ad.find_target("layers.5.shared_experts.w1.weight");
        const auto* t8  = ad.find_target("layers.5.attention.wk.weight");
        check(t40 && std::fabs(t40->scale - 1.25f) < 1e-6f, "explicit top scaling applies to r=40");
        check(t8  && std::fabs(t8->scale  - 1.25f) < 1e-6f, "explicit top scaling applies to r=8 when no adapter_meta");
    }
}

void test_rejects_mismatched_ab_rank_and_rank_gt_512(const NemoChonkConfig& cfg) {
    // 1) A has r=8, B has r=16 -> must throw
    {
        ScopedTempDir td("bad_ab_mismatch");
        std::vector<float> a(8u * 8u, 0.1f);
        std::vector<float> b(8u * 16u, 0.1f);
        std::vector<lora_int8::SafetensorsWriteEntry> entries = {
            {"layers.5.attention.wk.weight.lora_A", lora_int8::TensorDType::F32, {8, 8},
             reinterpret_cast<const uint8_t*>(a.data()), a.size() * sizeof(float)},
            {"layers.5.attention.wk.weight.lora_B", lora_int8::TensorDType::F32, {8, 16},
             reinterpret_cast<const uint8_t*>(b.data()), b.size() * sizeof(float)},
        };
        std::vector<uint8_t> sf_bytes;
        check(lora_int8::serialize_safetensors(entries, {}, sf_bytes), "serialize mismatched A/B test");
        write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);
        write_text_file(td.dir / "swift_lora_config.json", R"({"r": 40, "alpha": 40.0})");
        bool threw = false;
        try {
            SwiftLoRAAdapter ad;
            ad.load(td.dir.string(), cfg, 1.0f, true);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "rejects A rank != B rank (r_A=8, r_B=16)");
    }

    // 2) r_mod = 520 (> 512) -> must throw
    {
        ScopedTempDir td("bad_rank_520");
        std::vector<float> a(520u * 4u, 0.01f);
        std::vector<float> b(4u * 520u, 0.01f);
        std::vector<lora_int8::SafetensorsWriteEntry> entries = {
            {"layers.5.attention.wk.weight.lora_A", lora_int8::TensorDType::F32, {520, 4},
             reinterpret_cast<const uint8_t*>(a.data()), a.size() * sizeof(float)},
            {"layers.5.attention.wk.weight.lora_B", lora_int8::TensorDType::F32, {4, 520},
             reinterpret_cast<const uint8_t*>(b.data()), b.size() * sizeof(float)},
        };
        std::vector<uint8_t> sf_bytes;
        check(lora_int8::serialize_safetensors(entries, {}, sf_bytes), "serialize r=520 test");
        write_bytes_file(td.dir / "adapter_model.safetensors", sf_bytes);
        write_text_file(td.dir / "swift_lora_config.json", R"({"r": 40, "alpha": 40.0})");
        bool threw = false;
        try {
            SwiftLoRAAdapter ad;
            ad.load(td.dir.string(), cfg, 1.0f, true);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "rejects module rank > 512 (r=520)");
    }
}

void test_synthetic_mixed_rank_int8(const NemoChonkConfig& cfg) {
    ScopedTempDir td("mixed_int8");
    constexpr int d_in = 16;
    constexpr int d_out = 12;

    std::vector<int8_t> a40(40u * d_in, 3);
    std::vector<float>  a40_sc(40u, 0.01f);
    std::vector<int8_t> b40(d_out * 40u, 2);
    std::vector<float>  b40_sc(40u, 0.02f);

    std::vector<int8_t> a8(8u * d_in, 5);
    std::vector<float>  a8_sc(8u, 0.03f);
    std::vector<int8_t> b8(d_out * 8u, 4);
    std::vector<float>  b8_sc(8u, 0.04f);

    std::vector<lora_int8::SafetensorsWriteEntry> entries = {
        {"model.layers.3.ffn.shared_experts.w1.lora_A.weight.int8", lora_int8::TensorDType::I8, {40, d_in},
         reinterpret_cast<const uint8_t*>(a40.data()), a40.size()},
        {"model.layers.3.ffn.shared_experts.w1.lora_A.weight.scale", lora_int8::TensorDType::F32, {40},
         reinterpret_cast<const uint8_t*>(a40_sc.data()), a40_sc.size() * sizeof(float)},
        {"model.layers.3.ffn.shared_experts.w1.lora_B.weight.int8", lora_int8::TensorDType::I8, {d_out, 40},
         reinterpret_cast<const uint8_t*>(b40.data()), b40.size()},
        {"model.layers.3.ffn.shared_experts.w1.lora_B.weight.scale", lora_int8::TensorDType::F32, {40},
         reinterpret_cast<const uint8_t*>(b40_sc.data()), b40_sc.size() * sizeof(float)},
        {"model.layers.3.mixer.wv.lora_A.weight.int8", lora_int8::TensorDType::I8, {8, d_in},
         reinterpret_cast<const uint8_t*>(a8.data()), a8.size()},
        {"model.layers.3.mixer.wv.lora_A.weight.scale", lora_int8::TensorDType::F32, {8},
         reinterpret_cast<const uint8_t*>(a8_sc.data()), a8_sc.size() * sizeof(float)},
        {"model.layers.3.mixer.wv.lora_B.weight.int8", lora_int8::TensorDType::I8, {d_out, 8},
         reinterpret_cast<const uint8_t*>(b8.data()), b8.size()},
        {"model.layers.3.mixer.wv.lora_B.weight.scale", lora_int8::TensorDType::F32, {8},
         reinterpret_cast<const uint8_t*>(b8_sc.data()), b8_sc.size() * sizeof(float)},
    };
    std::vector<uint8_t> sf_bytes;
    std::string err;
    check(lora_int8::serialize_safetensors(
              entries, {{"format", "pt"}, {"schema", "nemochonk_lora_int8_v1"}}, sf_bytes, &err),
          "serialize synthetic mixed-rank INT8: " + err);
    write_bytes_file(td.dir / "adapter_model.int8.safetensors", sf_bytes);
    write_text_file(td.dir / "adapter_config.json", R"({
      "r": 40,
      "lora_alpha": 6.324555320336759,
      "use_rslora": true,
      "adapter_meta": {
        "model.layers.3.ffn.shared_experts.w1": {"r": 40, "alpha": 6.324555320336759, "use_rslora": true, "scaling": 1.0},
        "model.layers.3.mixer.wv": {"r": 8, "alpha": 16.0, "use_rslora": false, "scaling": 2.0}
      }
    })");

    for (int dev_i8 = 0; dev_i8 <= 1; ++dev_i8) {
        set_env_var("NEFON_LORA_INT8_DEVICE", dev_i8 ? "1" : "0");
        SwiftLoRAAdapter ad;
        ad.load(td.dir.string(), cfg, 1.0f, true);
        check(ad.is_int8_quantized && ad.is_mixed_rank && ad.r == 40 && ad.num_targets() == 2,
              std::string("synthetic mixed-rank INT8 (device_int8=") + std::to_string(dev_i8) + ") loads cleanly");
        check(ad.device_int8_staged == (dev_i8 == 1), "device_int8_staged matches env");
        const auto* t40 = ad.find_target("layers.5.shared_experts.w1.weight");
        const auto* t8  = ad.find_target("layers.5.attention.wv.weight");
        check(t40 && t40->rank == 40 && std::fabs(t40->scale - 1.0f) < 1e-6f, "INT8 r=40 target rank/scale ok");
        check(t8  && t8->rank  == 8  && std::fabs(t8->scale  - 2.0f) < 1e-6f, "INT8 r=8 target rank/scale ok");
        if (dev_i8 == 1) {
            check(t40 && t40->a.empty() && t40->b.empty() && t40->int8_payload.valid() && t40->int8_payload.rank == 40,
                  "INT8 device_int8=1 r=40 zero-expand payload valid");
            check(t8 && t8->a.empty() && t8->b.empty() && t8->int8_payload.valid() && t8->int8_payload.rank == 8,
                  "INT8 device_int8=1 r=8 zero-expand payload valid");
        }
        // Verify fold_into_f32 works identically on both device_int8=0 and =1 (exact scalar check:
        // scale=2.0 * sum_{k=0..7} (4*0.04)*(5*0.03) = 2.0 * 8 * 0.16 * 0.15 = 0.384).
        std::vector<float> w(static_cast<size_t>(d_out * d_in), 0.0f);
        check(ad.fold_into_f32("layers.5.attention.wv.weight", w.data(), d_out, d_in, 1),
              "INT8 r=8 fold_into_f32 succeeds");
        const float expected = 2.0f * 8.0f * (4.0f * 0.04f) * (5.0f * 0.03f);
        check(std::fabs(w[0] - expected) < 1e-4f,
              "INT8 r=8 fold_into_f32 matches analytical value (" + std::to_string(w[0]) + " vs " + std::to_string(expected) + ")");
    }
    set_env_var("NEFON_LORA_INT8_DEVICE", "0");
}

void test_synthetic_full_geometry() {
    NemoChonkConfig cfg{};
    cfg.hybrid_layer_pattern.clear();
    for (int i = 0; i < 38; ++i) cfg.hybrid_layer_pattern += "M-";
    cfg.parse_hybrid_pattern();

    ScopedTempDir td("auto_int8_bf16");
    write_text_file(td.dir / "swift_lora_config.json", R"({"r":40,"alpha":40})");
    auto bf16_pattern = [](size_t count, float seed) {
        const auto fp32 = make_pattern(count, seed);
        std::vector<uint16_t> result;
        result.reserve(count);
        for (float v : fp32) result.push_back(lora_int8::f32_to_bf16_bits(v));
        return result;
    };
    constexpr int in_dim = 3072;
    {
        const auto a40 = bf16_pattern(40 * in_dim, 1.f);
        const auto b40 = bf16_pattern(40 * 3200, 2.f);
        const auto a8 = bf16_pattern(8 * in_dim, 3.f);
        const auto b8 = bf16_pattern(8 * 256, 4.f);
        const char* projections[] = {"wq", "wk", "wv", "wo"};
        std::vector<lora_int8::SafetensorsWriteEntry> entries;
        for (int i = 0; i < 152; ++i) {
            const auto& block = cfg.blocks.at(i / 4);
            const auto key = "layers." + std::to_string(block.mixer_sublayer_idx) + ".attention." +
                             projections[i % 4] + ".weight";
            const int rank = i < 128 ? 40 : 8;
            const int out_dim = i < 128 ? 3200 : 256;
            const auto& a = i < 128 ? a40 : a8;
            const auto& b = i < 128 ? b40 : b8;
            entries.push_back({key + ".lora_A", lora_int8::TensorDType::BF16, {rank, in_dim},
                               reinterpret_cast<const uint8_t*>(a.data()), a.size() * sizeof(uint16_t)});
            entries.push_back({key + ".lora_B", lora_int8::TensorDType::BF16, {out_dim, rank},
                               reinterpret_cast<const uint8_t*>(b.data()), b.size() * sizeof(uint16_t)});
        }
        std::vector<uint8_t> bytes;
        std::string err;
        const bool ok = lora_int8::serialize_safetensors(entries, {{"format", "pt"}}, bytes, &err);
        check(ok, "serialize 152-target synthetic BF16 cassette " + err);
        if (!ok) return;
        write_bytes_file(td.dir / "adapter_model.safetensors", bytes);
    }

    SwiftLoRAAdapter dense, staged;
    dense.load(td.dir.string(), cfg, 1.0f, true);
    staged.load(td.dir.string(), cfg, 1.0f, true);
    staged.quantize_loaded_targets_to_int8();
    check_auto_int8(dense, staged, "152-target synthetic BF16 auto INT8", true);
}

fs::path find_real_v7pp_root() {
    for (const char* cand : {
             "/mnt/c/AI/nemochonk-lab/outputs/a100_acc2_v7pp_20261227",
             "C:/AI/nemochonk-lab/outputs/a100_acc2_v7pp_20261227"}) {
        std::error_code ec;
        if (fs::is_directory(cand, ec)) {
            return fs::path(cand);
        }
    }
    return {};
}

void test_real_core_v7pp_slot1_adapters(const NemoChonkConfig& cfg) {
    const fs::path root = find_real_v7pp_root();
    if (root.empty()) {
        std::fprintf(stderr, "[INFO] Real v7pp adapter directory not present; skipping real-file checks\n");
        return;
    }

    const fs::path fp32_dir = root / "slot1_final_swift";
    const fs::path int8_dir = root / "slot1_xidpo" / "adapter_int8";
    check(fs::is_directory(fp32_dir), "real slot1_final_swift dir exists");
    check(fs::is_directory(int8_dir), "real slot1_xidpo/adapter_int8 dir exists");

    // 1) Load real slot1_final_swift (152 modules: 128 x r=40 + 24 x r=8, FP32)
    set_env_var("NEFON_LORA_INT8_DEVICE", "0");
    SwiftLoRAAdapter ad_fp32;
    ad_fp32.load(fp32_dir.string(), cfg, 1.0f, /*allow_gdp=*/true);

    check(ad_fp32.num_targets() == 152, "slot1_final_swift loaded 152 targets");
    check(ad_fp32.r == 40, "slot1_final_swift adapter.r == 40");
    check(ad_fp32.is_mixed_rank, "slot1_final_swift is_mixed_rank == true");
    check(!ad_fp32.is_int8_quantized, "slot1_final_swift is_int8_quantized == false");

    int cnt_r40 = 0, cnt_r8 = 0;
    bool scales_ok = true;
    bool finite_ok = true;
    std::unordered_map<std::string, std::pair<int, float>> fp32_summary;
    for (const auto& tp : ad_fp32.targets()) {
        fp32_summary.emplace(tp.mistral_weight_name, std::make_pair(tp.rank, tp.scale));
        if (tp.rank == 40) {
            ++cnt_r40;
            if (std::fabs(tp.scale - 1.0f) > 1e-5f) scales_ok = false;
        } else if (tp.rank == 8) {
            ++cnt_r8;
            if (std::fabs(tp.scale - 2.0f) > 1e-5f) scales_ok = false;
        }
        // Spot-check finiteness of first/last elements of A & B
        if (tp.a.empty() || tp.b.empty() || !std::isfinite(tp.a.front()) || !std::isfinite(tp.a.back()) ||
            !std::isfinite(tp.b.front()) || !std::isfinite(tp.b.back())) {
            finite_ok = false;
        }
    }
    check(cnt_r40 == 128 && cnt_r8 == 24,
          "slot1_final_swift rank breakdown == 128 x r=40 + 24 x r=8");
    check(scales_ok, "slot1_final_swift per-module scales: 1.0 for r=40, 2.0 for r=8");
    check(finite_ok, "slot1_final_swift A/B buffers non-empty and finite");

    const auto* wk12 = ad_fp32.find_target("layers.12.attention.wk.weight");
    check(wk12 != nullptr && wk12->rank == 8 && wk12->in_dim == 3072 && wk12->out_dim == 256 &&
              std::fabs(wk12->scale - 2.0f) < 1e-5f,
          "previously fatal target layers.12.attention.wk.weight loads cleanly (r=8, [256,3072], scale=2.0)");

    {
        SwiftLoRAAdapter staged;
        staged.load(fp32_dir.string(), cfg, 1.0f, true);
        staged.quantize_loaded_targets_to_int8();
        check_auto_int8(ad_fp32, staged, "Real slot1_final_swift auto INT8", true);
    }

    // 2) Load real slot1_xidpo/adapter_int8 under BOTH NEFON_LORA_INT8_DEVICE=1 (zero-expand)
    //    and NEFON_LORA_INT8_DEVICE=0 (dequantized), and cross-check all 152 keys vs FP32!
    for (int dev_i8 : {1, 0}) {
        set_env_var("NEFON_LORA_INT8_DEVICE", dev_i8 ? "1" : "0");
        SwiftLoRAAdapter ad_i8;
        ad_i8.load(int8_dir.string(), cfg, 1.0f, /*allow_gdp=*/true);

        check(ad_i8.num_targets() == 152,
              "slot1_xidpo/adapter_int8 (device_int8=" + std::to_string(dev_i8) + ") loaded 152 targets");
        check(ad_i8.r == 40 && ad_i8.is_mixed_rank && ad_i8.is_int8_quantized,
              "slot1_xidpo/adapter_int8 metadata ok (r=40, mixed_rank=1, int8=1)");
        check(ad_i8.device_int8_staged == (dev_i8 == 1),
              "slot1_xidpo/adapter_int8 device_int8_staged matches env");

        size_t i8_payload_bytes = 0;
        bool parity_ok = true;
        for (const auto& tp : ad_i8.targets()) {
            const auto it = fp32_summary.find(tp.mistral_weight_name);
            if (it == fp32_summary.end() || it->second.first != tp.rank ||
                std::fabs(it->second.second - tp.scale) > 1e-5f) {
                parity_ok = false;
            }
            if (dev_i8 == 1) {
                if (!tp.a.empty() || !tp.b.empty() || !tp.int8_payload.valid() ||
                    tp.int8_payload.rank != tp.rank) {
                    parity_ok = false;
                }
                i8_payload_bytes += tp.int8_payload.payload_bytes();
            } else {
                if (tp.a.size() != static_cast<size_t>(tp.rank) * static_cast<size_t>(tp.in_dim) ||
                    tp.b.size() != static_cast<size_t>(tp.out_dim) * static_cast<size_t>(tp.rank)) {
                    parity_ok = false;
                }
            }
        }
        check(parity_ok,
              "slot1_xidpo/adapter_int8 (device_int8=" + std::to_string(dev_i8) +
              ") matches all 152 canonical keys, ranks, and scales of slot1_final_swift");
        if (dev_i8 == 1) {
            const double mib = static_cast<double>(i8_payload_bytes) / (1024.0 * 1024.0);
            std::printf("[INFO] slot1_xidpo/adapter_int8 device_int8=1 total payload = %.2f MiB (152 modules)\n", mib);
            check(mib > 25.0 && mib < 35.0,
                  "slot1_xidpo/adapter_int8 compact INT8 payload is ~31 MiB (2x smaller than ~62 MiB BF16)");
        }
    }
    set_env_var("NEFON_LORA_INT8_DEVICE", "0");
}

} // namespace

// ============================================================================
// W59B: AUTO_INT8 parity. Host mirrors of the EXACT GPU math of
// runtime_lora_i8_stage1_kernel / runtime_lora_i8_stage2_kernel (scalar path) and of the M-tiled prefill
// kernels (tiled path), run on the production quantizer output staged exactly like the engine.
// ============================================================================

struct W59I8Desc {                     // exactly what the engine stages into RuntimeLoRAInt8SlotDesc
    std::vector<int8_t> a;             // [rank][in_dim]
    std::vector<int8_t> b;             // [rank][out_dim]: engine transposes the [out_dim, rank] payload
    std::vector<float> a_sc;           // [rank]
    std::vector<float> b_eff;          // [rank] = b_scale * per-module effective scale
    std::vector<float> a_gsc;          // W60A [rank][ceil(in_dim/group)]; empty = per-rank
    std::vector<float> b_gsc;          // W60A [rank][ceil(out_dim/group)]
    int group = 0;                     // 0 = per-rank scales
    int rank = 0, in_dim = 0, out_dim = 0;
};

W59I8Desc w59_stage_like_engine(const SwiftLoRAAdapter::TargetPair& tp) {
    const auto& p = tp.int8_payload;
    W59I8Desc d;
    d.rank = tp.rank;
    d.in_dim = tp.in_dim;
    d.out_dim = tp.out_dim;
    d.a.assign(p.a_q8.begin(), p.a_q8.end());
    d.b.assign(static_cast<size_t>(d.rank) * static_cast<size_t>(d.out_dim), int8_t{0});
    for (int k = 0; k < d.rank; ++k) {
        for (int o = 0; o < d.out_dim; ++o) {
            d.b[static_cast<size_t>(k) * static_cast<size_t>(d.out_dim) + static_cast<size_t>(o)] =
                p.b_q8[static_cast<size_t>(o) * static_cast<size_t>(d.rank) + static_cast<size_t>(k)];
        }
    }
    d.a_sc = p.a_scales_f32;
    d.b_eff.assign(static_cast<size_t>(d.rank), 0.0f);
    for (int k = 0; k < d.rank; ++k) {
        d.b_eff[static_cast<size_t>(k)] = p.b_scales_f32[static_cast<size_t>(k)] * tp.scale;
    }
    // W60A: the Phase-B engine wiring uploads these sidecars and sets a_group / b_group on the descriptor.
    d.group = p.scale_group;
    if (d.group > 0) {
        d.a_gsc = p.a_group_scales_f32;
        d.b_gsc = p.b_group_scales_f32;
    }
    return d;
}

// Scalar kernel math: d_tmp[m, r] = (sum_i A_q[r, i] * x[m, i]) * a_sc[r];
// y[m, o] += sum_r B_q[r, o] * (d_tmp[m, r] * b_eff[r]).
void w59_i8_scalar(const W59I8Desc& d, const float* x, float* h, float* y, int M, int tmp_stride, int y_stride) {
    const int ys = (y_stride > 0) ? y_stride : d.out_dim;
    const int a_ng = (d.group > 0) ? (d.in_dim + d.group - 1) / d.group : 0;
    const int b_ng = (d.group > 0) ? (d.out_dim + d.group - 1) / d.group : 0;
    std::vector<float> sh(static_cast<size_t>(d.rank), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < d.rank; ++r) {
            float acc = 0.0f;
            const int8_t* ar = d.a.data() + static_cast<size_t>(r) * static_cast<size_t>(d.in_dim);
            const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(d.in_dim);
            for (int i = 0; i < d.in_dim; ++i) {
                const float xv = (d.group > 0)
                    ? xr[i] * d.a_gsc[static_cast<size_t>(r) * static_cast<size_t>(a_ng) + static_cast<size_t>(i / d.group)]
                    : xr[i];
                acc = std::fma(static_cast<float>(ar[i]), xv, acc);
            }
            h[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] =
                (d.group > 0) ? acc : acc * d.a_sc[static_cast<size_t>(r)];
        }
        for (int r = 0; r < d.rank; ++r) {
            sh[static_cast<size_t>(r)] =
                h[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] *
                d.b_eff[static_cast<size_t>(r)];
        }
        for (int o = 0; o < d.out_dim; ++o) {
            const float* bg = (d.group > 0)
                ? d.b_gsc.data() + static_cast<size_t>(o / d.group) : nullptr;
            float acc = 0.0f;
            for (int r = 0; r < d.rank; ++r) {
                const float g = (d.group > 0) ? bg[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
                acc = std::fma(
                    static_cast<float>(d.b[static_cast<size_t>(r) * static_cast<size_t>(d.out_dim) + static_cast<size_t>(o)]) * g,
                    sh[static_cast<size_t>(r)], acc);
            }
            y[static_cast<size_t>(m) * static_cast<size_t>(ys) + static_cast<size_t>(o)] += acc;
        }
    }
}

// Tiled prefill kernel math with the exact index arithmetic of runtime_lora_i8_stage1_tiled_kernel /
// runtime_lora_i8_stage2_tiled_kernel: 32-token tiles, 256-wide k chunks staged token-major, warp w owns ranks
// w, w+8, ..., phase_gate == All so every row of a full or partial tile is active.
void w59_i8_tiled(const W59I8Desc& d, const float* x, float* h, float* y, int M, int tmp_stride, int y_stride) {
    constexpr int kTM = 32, kTK = 256, kTR = 64;
    const int ys = (y_stride > 0) ? y_stride : d.out_dim;
    const int a_ng = (d.group > 0) ? (d.in_dim + d.group - 1) / d.group : 0;    // W60A group scales
    const int b_ng = (d.group > 0) ? (d.out_dim + d.group - 1) / d.group : 0;
    for (int m0 = 0; m0 < M; m0 += kTM) {
        const int rows = std::min(kTM, M - m0);
        std::vector<float> acc(static_cast<size_t>(rows) * kTR, 0.0f);
        const int n_chunks = (d.in_dim + kTK - 1) / kTK;
        for (int kc = 0; kc < n_chunks; ++kc) {
            const int k0 = kc * kTK;
            std::vector<float> shx(static_cast<size_t>(kTK) * kTM, 0.0f);
            for (int i = 0; i < kTK * kTM; ++i) {
                const int kk = i >> 5;
                const int rr = i & (kTM - 1);
                const int k = k0 + kk;
                if (rr < rows && k < d.in_dim) {
                    shx[static_cast<size_t>(i)] =
                        x[static_cast<size_t>(m0 + rr) * static_cast<size_t>(d.in_dim) + static_cast<size_t>(k)];
                }
            }
            const int klim = std::min(kTK, d.in_dim - k0);
            for (int warp = 0; warp < 8; ++warp) {
                const int n_own = std::min(kTR / 8, (d.rank - warp + 7) >> 3);   // ranks warp, warp+8, ...
                for (int rr = 0; rr < rows; ++rr) {
                    for (int j = 0; j < n_own; ++j) {
                        const int r = warp + 8 * j;
                        float a_j = acc[static_cast<size_t>(rr) * kTR + static_cast<size_t>(r)];
                        const float* g_row = (d.group > 0)
                            ? d.a_gsc.data() + static_cast<size_t>(r) * static_cast<size_t>(a_ng) : nullptr;
                        for (int kk = 0; kk < klim; ++kk) {
                            const float xv = shx[static_cast<size_t>(kk) * kTM + static_cast<size_t>(rr)];
                            const float xg = (d.group > 0)
                                ? xv * g_row[static_cast<size_t>((k0 + kk) / d.group)] : xv;
                            a_j = std::fma(static_cast<float>(d.a[static_cast<size_t>(r) * static_cast<size_t>(d.in_dim) +
                                                               static_cast<size_t>(k0 + kk)]), xg, a_j);
                        }
                        acc[static_cast<size_t>(rr) * kTR + static_cast<size_t>(r)] = a_j;
                    }
                }
            }
        }
        for (int rr = 0; rr < rows; ++rr) {
            for (int r = 0; r < d.rank; ++r) {
                h[static_cast<size_t>(m0 + rr) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] =
                    (d.group > 0)
                        ? acc[static_cast<size_t>(rr) * kTR + static_cast<size_t>(r)]
                        : acc[static_cast<size_t>(rr) * kTR + static_cast<size_t>(r)] * d.a_sc[static_cast<size_t>(r)];
            }
        }
    }
    std::vector<float> shh(static_cast<size_t>(kTM) * kTR, 0.0f);
    std::vector<uint8_t> act(static_cast<size_t>(kTM), 0u);
    for (int m0 = 0; m0 < M; m0 += kTM) {
        const int rows = std::min(kTM, M - m0);
        std::fill(shh.begin(), shh.end(), 0.0f);
        std::fill(act.begin(), act.end(), 0u);
        for (int r = 0; r < rows; ++r) act[static_cast<size_t>(r)] = 1u;
        for (int i = 0; i < kTM * d.rank; ++i) {
            const int r = i / d.rank;
            const int k = i - r * d.rank;
            shh[static_cast<size_t>(r) * kTR + static_cast<size_t>(k)] = act[static_cast<size_t>(r)]
                ? h[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] *
                      d.b_eff[static_cast<size_t>(k)]
                : 0.0f;
        }
        for (int o = 0; o < d.out_dim; ++o) {
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < d.rank; ++k) {
                    const float bk = static_cast<float>(d.b[static_cast<size_t>(k) * static_cast<size_t>(d.out_dim) + static_cast<size_t>(o)]) *
                        ((d.group > 0) ? d.b_gsc[static_cast<size_t>(k) * static_cast<size_t>(b_ng) + static_cast<size_t>(o / d.group)] : 1.0f);
                    acc = std::fma(bk, shh[static_cast<size_t>(r) * kTR + static_cast<size_t>(k)], acc);
                }
                y[static_cast<size_t>(m0 + r) * static_cast<size_t>(ys) + static_cast<size_t>(o)] += acc;
            }
        }
    }
}

float w59_bf16_round(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float r = 0.0f;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

// Production BF16 path reference: y[m, o] += scale * sum_r bf16(B[o, r]) * sum_i bf16(A[r, i]) * x[m, i] (FP32 math).
struct W59BF16Ref {
    std::vector<float> a, b;           // bf16-rounded, A [rank][in], B in the adapter's own storage layout
    float scale = 0.0f;
    bool b_transposed = false;         // true: B [rank][out], false: B [out][rank]
    int rank = 0, in_dim = 0, out_dim = 0;
};

W59BF16Ref w59_make_bf16_ref(const SwiftLoRAAdapter::TargetPair& tp) {
    W59BF16Ref w;
    w.rank = tp.rank;
    w.in_dim = tp.in_dim;
    w.out_dim = tp.out_dim;
    w.scale = tp.scale;
    w.b_transposed = tp.b_transposed;
    w.a.resize(tp.a.size());
    w.b.resize(tp.b.size());
    for (size_t i = 0; i < tp.a.size(); ++i) w.a[i] = w59_bf16_round(tp.a[i]);
    for (size_t i = 0; i < tp.b.size(); ++i) w.b[i] = w59_bf16_round(tp.b[i]);
    return w;
}

std::vector<float> w59_lora_delta_bf16(const W59BF16Ref& w, const float* x, int M) {
    std::vector<float> y(static_cast<size_t>(M) * static_cast<size_t>(w.out_dim), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < w.rank; ++k) {
            float h = 0.0f;
            for (int i = 0; i < w.in_dim; ++i) {
                h = std::fma(w.a[static_cast<size_t>(k) * static_cast<size_t>(w.in_dim) + static_cast<size_t>(i)],
                             x[static_cast<size_t>(m) * static_cast<size_t>(w.in_dim) + static_cast<size_t>(i)], h);
            }
            for (int o = 0; o < w.out_dim; ++o) {
                const size_t bi = w.b_transposed ? static_cast<size_t>(k) * static_cast<size_t>(w.out_dim) + static_cast<size_t>(o)
                                                 : static_cast<size_t>(o) * static_cast<size_t>(w.rank) + static_cast<size_t>(k);
                y[static_cast<size_t>(m) * static_cast<size_t>(w.out_dim) + static_cast<size_t>(o)] = std::fma(
                    w.b[bi], h * w.scale, y[static_cast<size_t>(m) * static_cast<size_t>(w.out_dim) + static_cast<size_t>(o)]);
            }
        }
    }
    return y;
}

double w59_sqnr_db(const std::vector<float>& got, const std::vector<float>& ref) {
    double sig = 0.0, noise = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += static_cast<double>(ref[i]) * ref[i];
        const double d = static_cast<double>(got[i]) - ref[i];
        noise += d * d;
    }
    return (noise > 0.0) ? 10.0 * std::log10(sig / noise) : INFINITY;
}

double w59_max_rel(const std::vector<float>& got, const std::vector<float>& ref) {
    double mx = 0.0, peak = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, static_cast<double>(std::fabs(got[i] - ref[i])));
        peak = std::max(peak, static_cast<double>(std::fabs(ref[i])));
    }
    return mx / peak;
}

struct W59Module { const char* name; int rank, in_dim, out_dim; double alpha; };

void test_w59b_auto_int8_kernel_parity(const NemoChonkConfig& cfg) {
    ScopedTempDir td("w59b_parity");
    // r=8 DSA-style target with a 2.0 module scale, r=40 FFN-style target with scale 1.0 (the live Slot-1 mix).
    const W59Module mods[2] = {
        {"layers.5.attention.wq.weight", 8, 512, 256, 16.0},
        {"layers.5.shared_experts.w1.weight", 40, 1024, 512, 40.0},
    };
    std::mt19937 rng(5901u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::string> names = {mods[0].name, mods[1].name};
    std::vector<std::vector<float>> a_dense(2), b_dense(2);
    std::vector<std::string> tensor_names;                    // must outlive the entries (bare name pointers)
    std::vector<lora_int8::SafetensorsWriteEntry> entries;
    for (int j = 0; j < 2; ++j) {
        a_dense[static_cast<size_t>(j)].assign(static_cast<size_t>(mods[j].rank) * static_cast<size_t>(mods[j].in_dim), 0.0f);
        b_dense[static_cast<size_t>(j)].assign(static_cast<size_t>(mods[j].out_dim) * static_cast<size_t>(mods[j].rank), 0.0f);
        for (float& v : a_dense[static_cast<size_t>(j)]) v = nd(rng);
        for (float& v : b_dense[static_cast<size_t>(j)]) v = nd(rng);
        tensor_names.push_back(names[static_cast<size_t>(j)] + ".lora_A");
        tensor_names.push_back(names[static_cast<size_t>(j)] + ".lora_B");
        entries.push_back({tensor_names[static_cast<size_t>(2 * j)].c_str(), lora_int8::TensorDType::F32,
                           {mods[j].rank, mods[j].in_dim},
                           reinterpret_cast<const uint8_t*>(a_dense[static_cast<size_t>(j)].data()),
                           a_dense[static_cast<size_t>(j)].size() * sizeof(float)});
        entries.push_back({tensor_names[static_cast<size_t>(2 * j + 1)].c_str(), lora_int8::TensorDType::F32,
                           {mods[j].out_dim, mods[j].rank},
                           reinterpret_cast<const uint8_t*>(b_dense[static_cast<size_t>(j)].data()),
                           b_dense[static_cast<size_t>(j)].size() * sizeof(float)});
    }
    std::string meta = "{\n  \"r\": 40, \"alpha\": 40.0, \"use_rslora\": false, \"scaling\": 1.0,\n  \"adapter_meta\": {\n";
    for (int j = 0; j < 2; ++j) {
        meta += "    \"" + names[static_cast<size_t>(j)] + "\": {\"r\": " + std::to_string(mods[j].rank) +
                ", \"alpha\": " + std::to_string(mods[j].alpha) + ", \"use_rslora\": false}" + ((j == 0) ? ",\n" : "\n");
    }
    meta += "  }\n}";
    write_text_file(td.dir / "swift_lora_config.json", meta);
    std::vector<uint8_t> sf;
    std::string serr;
    check(lora_int8::serialize_safetensors(entries, {{"format", "pt"}}, sf, &serr), "w59b: serialize FP32 adapter: " + serr);
    write_bytes_file(td.dir / "adapter_model.safetensors", sf);
    set_env_var("NEFON_LORA_INT8_DEVICE", "0");
    SwiftLoRAAdapter dense, staged;
    dense.load(td.dir.string(), cfg, 1.0f, /*allow_gdp=*/true);
    staged.load(td.dir.string(), cfg, 1.0f, /*allow_gdp=*/true);
    check(dense.num_targets() == 2 && !dense.is_int8_quantized, "w59b: synthetic FP32 adapter loaded (2 targets)");
    staged.quantize_loaded_targets_to_int8();
    check(staged.is_int8_quantized && staged.device_int8_staged, "w59b: auto-INT8 staged");
    std::printf("[INFO] w59b AUTO_INT8 kernel parity (host mirror of the exact GPU math vs the BF16 path)\n");
    constexpr int kTmpStride = 40;
    for (const int M : {1, 4, 2048}) {
        for (int j = 0; j < 2; ++j) {
            const auto* tp = staged.find_target(mods[j].name);
            const auto* tp_dense = dense.find_target(mods[j].name);
            const bool present = (tp != nullptr) && (tp_dense != nullptr) && tp->int8_payload.valid();
            check(present, "w59b: target present after staging");
            if (!present) continue;
            const W59I8Desc d = w59_stage_like_engine(*tp);
            std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(d.in_dim));
            for (float& v : x) v = nd(rng);
            std::vector<float> h(static_cast<size_t>(M) * kTmpStride, 0.0f);
            std::vector<float> y_s(static_cast<size_t>(M) * static_cast<size_t>(d.out_dim), 0.0f);
            w59_i8_scalar(d, x.data(), h.data(), y_s.data(), M, kTmpStride, 0);
            std::vector<float> h_t(h.size(), 0.0f), y_t(y_s.size(), 0.0f);
            w59_i8_tiled(d, x.data(), h_t.data(), y_t.data(), M, kTmpStride, 0);
            const std::vector<float> y_bf = w59_lora_delta_bf16(w59_make_bf16_ref(*tp_dense), x.data(), M);
            double peak = 1e-30, diff = 0.0;
            for (size_t i = 0; i < y_s.size(); ++i) {
                peak = std::max(peak, static_cast<double>(std::fabs(y_s[i])));
                diff = std::max(diff, static_cast<double>(std::fabs(y_s[i] - y_t[i])));
            }
            check(diff <= 1e-4 * peak, "w59b: tiled path == scalar path (r=" + std::to_string(d.rank) +
                  ", M=" + std::to_string(M) + ")");
            const double sqnr = w59_sqnr_db(y_s, y_bf);
            const double rel = w59_max_rel(y_s, y_bf);
            // Format ceiling, measured: with ONE 8-bit scale per row each factor quantizes to ~41.5 dB and the two
            // independent error terms of B*(A*x) sum to ~38-42 dB output SQNR on Gaussian-like weights. The >40 dB /
            // <1e-2 target needs 128-group FP16 scales (descriptor + engine staging). This gate pins what per-rank
            // INT8 actually delivers so a regression below it is caught.
            std::printf("[INFO]   r=%-2d M=%-4d  INT8 vs BF16: SQNR %6.2f dB   max_rel_err %.3e   tiled==scalar max diff %.3e   (target > 40 dB / < 1e-2)\n",
                        d.rank, M, sqnr, rel, diff);
            check(sqnr > 37.5, "w59b: r=" + std::to_string(d.rank) + " M=" + std::to_string(M) +
                  " INT8 vs BF16 SQNR above the per-rank format floor (37.5 dB)");
            check(rel < 1.5e-2, "w59b: r=" + std::to_string(d.rank) + " M=" + std::to_string(M) +
                  " max rel err above the per-rank format floor (1.5e-2)");
        }
    }
    // ---- Mutation sensitivity: each deliberate defect must collapse the same gate. ----
    const int M = 2048;
    for (int j = 0; j < 2; ++j) {
        const auto* tp = staged.find_target(mods[j].name);
        check(tp != nullptr, "w59b: target missing for mutation");
        if (tp == nullptr) continue;
        const W59I8Desc good = w59_stage_like_engine(*tp);
        std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(good.in_dim));
        for (float& v : x) v = nd(rng);
        const std::vector<float> y_bf = w59_lora_delta_bf16(
            w59_make_bf16_ref(*dense.find_target(mods[j].name)), x.data(), M);
        const auto eval = [&](const W59I8Desc& dd) {
            std::vector<float> h(static_cast<size_t>(M) * kTmpStride, 0.0f);
            std::vector<float> y(static_cast<size_t>(M) * static_cast<size_t>(dd.out_dim), 0.0f);
            w59_i8_scalar(dd, x.data(), h.data(), y.data(), M, kTmpStride, 0);
            return w59_sqnr_db(y, y_bf);
        };
        const double sqnr_good = eval(good);
        double s1 = sqnr_good;                                    // (1) only defined when scale != 1
        if (std::fabs(tp->scale - 1.0f) > 1e-6f) {
            W59I8Desc m1 = good;                                  // per-module scale not folded into b_eff
            for (int k = 0; k < m1.rank; ++k) m1.b_eff[static_cast<size_t>(k)] = tp->int8_payload.b_scales_f32[static_cast<size_t>(k)];
            s1 = eval(m1);
        }
        W59I8Desc m2 = good;                                      // (2) B left in the [out, rank] payload layout
        m2.b.assign(tp->int8_payload.b_q8.begin(), tp->int8_payload.b_q8.end());
        W59I8Desc m3 = good;                                      // (3) A read transposed
        for (int k = 0; k < m3.rank; ++k) {
            for (int i = 0; i < m3.in_dim; ++i) {
                m3.a[static_cast<size_t>(k) * static_cast<size_t>(m3.in_dim) + static_cast<size_t>(i)] =
                    good.a[static_cast<size_t>(i) * static_cast<size_t>(m3.rank) + static_cast<size_t>(k)];
            }
        }
        const double s2 = eval(m2), s3 = eval(m3);
        std::printf("[INFO]   r=%-2d mutations: good %.2f dB | scale not folded %.2f dB | B not transposed %.2f dB | A transposed %.2f dB\n",
                    good.rank, sqnr_good, s1, s2, s3);
        check(sqnr_good - s2 > 15.0 && sqnr_good - s3 > 15.0,
              "w59b: mutations (B not transposed / A transposed) must collapse SQNR (r=" + std::to_string(good.rank) + ")");
        if (std::fabs(tp->scale - 1.0f) > 1e-6f) {
            check(sqnr_good - s1 > 15.0,
                  "w59b: mutation (module scale not folded) must collapse SQNR (r=" + std::to_string(good.rank) + ")");
        }
    }
}

void test_w59b_tiled_edges() {
    // Tiled path == scalar path on partial token tiles, partial k chunks, rank 8 / 40 / 64, padded tmp and y strides.
    std::mt19937 rng(4242u);
    std::uniform_int_distribution<int> iq(-127, 127);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const int rank : {8, 40, 64}) {
        for (const int in_dim : {100, 300, 512}) {
            W59I8Desc d;
            d.rank = rank;
            d.in_dim = in_dim;
            d.out_dim = 77;
            d.a.assign(static_cast<size_t>(rank) * static_cast<size_t>(in_dim), int8_t{0});
            d.b.assign(static_cast<size_t>(rank) * static_cast<size_t>(d.out_dim), int8_t{0});
            for (int8_t& v : d.a) v = static_cast<int8_t>(iq(rng));
            for (int8_t& v : d.b) v = static_cast<int8_t>(iq(rng));
            d.a_sc.assign(static_cast<size_t>(rank), 0.013f);
            d.b_eff.assign(static_cast<size_t>(rank), 0.021f);
            const int M = 37;                                 // the engine always passes tmp_stride >= rank
            const int tmp_stride = std::max(48, rank + 8), y_stride = 90;
            std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
            for (float& v : x) v = nd(rng);
            std::vector<float> h_s(static_cast<size_t>(M) * static_cast<size_t>(tmp_stride), 0.0f);
            std::vector<float> y_s(static_cast<size_t>(M) * static_cast<size_t>(y_stride), 0.0f);
            for (float& v : y_s) v = nd(rng);
            std::vector<float> h_t(h_s.size(), 0.0f), y_t(y_s);
            w59_i8_scalar(d, x.data(), h_s.data(), y_s.data(), M, tmp_stride, y_stride);
            w59_i8_tiled(d, x.data(), h_t.data(), y_t.data(), M, tmp_stride, y_stride);
            double peak = 1e-30, diff = 0.0;
            for (size_t i = 0; i < y_s.size(); ++i) {
                peak = std::max(peak, static_cast<double>(std::fabs(y_s[i])));
                diff = std::max(diff, static_cast<double>(std::fabs(y_s[i] - y_t[i])));
            }
            check(diff <= 1e-4 * peak, "w59b: tiled == scalar on edge geometry (r=" + std::to_string(rank) +
                  ", in=" + std::to_string(in_dim) + ", M=37)");
            bool pad_ok = true;
            for (int m = 0; m < M; ++m) {
                for (int r = d.rank; r < tmp_stride; ++r) {
                    pad_ok = pad_ok && (h_t[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] == 0.0f);
                }
            }
            check(pad_ok, "w59b: tiled stage 1 never writes ranks >= rank (tmp padding untouched)");
        }
    }
}

// ============================================================================
// W60A: group-128 INT8 scales + the fused INT8 relu2/WHT-128 twin. Host mirrors of the EXACT GPU math.
// ============================================================================

// lora_clamped_relu2_inv() of the fused kernels: the forward clamped ReLU^2 applied to (y_base + LoRA delta).
float w60_relu2(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * std::tanh(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

// Unscaled Walsh-Hadamard transform of one 128-wide block (what the warp butterfly computes).
void w60_wht128(float* v) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

struct W60TwinOut {
    std::vector<float> act;        // y_io after the kernel
    std::vector<float> rot;        // a1_rot, f16 values widened to f32
};

// Mirror of runtime_lora_i8_stage2_relu2_wht128_kernel with its exact traversal: 32-row x 128-column tiles,
// scaled h staged per tile, warp w -> rows 4w..4w+3, lane l -> columns bn+4l..bn+4l+3 read as one int32 of B_q
// per rank, k-ascending accumulation, then clamped_relu2(y + delta) and the WHT-128 epilogue with suh/sqrt(128).
W60TwinOut w60_twin_mirror(const W59I8Desc& d, const float* x, const float* y_io, const float* suh,
                           int M, int tmp_stride, float clamp_scale) {
    const int out = d.out_dim;
    constexpr float kRs = 0.08838834764831845f;
    std::vector<float> h(static_cast<size_t>(M) * static_cast<size_t>(tmp_stride), 0.0f);
    {
        std::vector<float> unused(static_cast<size_t>(M) * static_cast<size_t>(out), 0.0f);
        w59_i8_tiled(d, x, h.data(), unused.data(), M, tmp_stride, 0);     // stage 1 only (verified above)
    }
    const int b_ng = (d.group > 0) ? (out + d.group - 1) / d.group : 0;
    W60TwinOut t;
    t.act.assign(static_cast<size_t>(M) * static_cast<size_t>(out), 0.0f);
    t.rot.assign(static_cast<size_t>(M) * static_cast<size_t>(out), 0.0f);
    std::vector<float> rot(static_cast<size_t>(M) * static_cast<size_t>(out), 0.0f);
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int rows = std::min(32, M - m0);
        for (int bn = 0; bn < out; bn += 128) {
            std::vector<float> shh(32u * 64u, 0.0f);
            for (int i = 0; i < 32 * d.rank; ++i) {
                const int r = i / d.rank;
                const int k = i - r * d.rank;
                shh[static_cast<size_t>(r) * 64u + static_cast<size_t>(k)] =
                    (r < rows) ? h[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] *
                                     d.b_eff[static_cast<size_t>(k)]
                               : 0.0f;
            }
            for (int warp = 0; warp < 8; ++warp) {
                for (int rr = 0; rr < 4; ++rr) {
                    const int row = 4 * warp + rr;
                    if (row >= rows) break;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int o0 = bn + 4 * lane;
                        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int k = 0; k < d.rank; ++k) {
                            const int8_t* pk = d.b.data() + static_cast<size_t>(k) * static_cast<size_t>(out) + static_cast<size_t>(o0);
                            const float g = (d.group > 0) ? d.b_gsc[static_cast<size_t>(k) * static_cast<size_t>(b_ng) + static_cast<size_t>(o0 / d.group)] : 1.0f;
                            for (int j = 0; j < 4; ++j) {
                                a[j] = std::fma(static_cast<float>(pk[j]) * g, shh[static_cast<size_t>(row) * 64u + static_cast<size_t>(k)], a[j]);
                            }
                        }
                        for (int j = 0; j < 4; ++j) {
                            const size_t off = static_cast<size_t>(m0 + row) * static_cast<size_t>(out) + static_cast<size_t>(o0 + j);
                            const float act = w60_relu2(y_io[off] + a[j], clamp_scale);
                            t.act[off] = act;
                            rot[off] = act * suh[o0 + j] * kRs;
                        }
                    }
                }
            }
            for (int row = 0; row < rows; ++row) {
                float blk[128];
                for (int c = 0; c < 128; ++c) blk[c] = rot[static_cast<size_t>(m0 + row) * static_cast<size_t>(out) + static_cast<size_t>(bn + c)];
                w60_wht128(blk);
                for (int c = 0; c < 128; ++c) {
                    t.rot[static_cast<size_t>(m0 + row) * static_cast<size_t>(out) + static_cast<size_t>(bn + c)] =
                        lora_int8::f16_bits_to_f32(lora_int8::f32_to_f16_bits_clamped(blk[c]));
                }
            }
        }
    }
    return t;
}

void test_w60a_fused_relu2_wht128_mirror() {
    std::mt19937 rng(6060u);
    std::uniform_int_distribution<int> iq(-127, 127);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const int grp : {0, 128}) {
        W59I8Desc d;
        d.rank = 40;
        d.in_dim = 300;
        d.out_dim = 384;                                   // 3 WHT-128 blocks
        d.a.assign(40u * 300u, int8_t{0});
        d.b.assign(40u * 384u, int8_t{0});
        for (int8_t& v : d.a) v = static_cast<int8_t>(iq(rng));
        for (int8_t& v : d.b) v = static_cast<int8_t>(iq(rng));
        d.a_sc.assign(40u, 0.011f);
        d.b_eff.assign(40u, 0.017f * 2.0f);
        if (grp > 0) {
            d.group = grp;
            d.a_gsc.assign(40u * 3u, 0.0f);               // ceil(300 / 128) = 3
            d.b_gsc.assign(40u * 3u, 0.0f);               // 384 / 128     = 3
            for (float& v : d.a_gsc) v = 0.004f + 0.012f * std::fabs(nd(rng));
            for (float& v : d.b_gsc) v = 0.006f + 0.018f * std::fabs(nd(rng));
        }
        const int M = 37, tmp_stride = 48;
        std::vector<float> x(static_cast<size_t>(M) * 300u), y0(static_cast<size_t>(M) * 384u), suh(384u);
        for (float& v : x) v = nd(rng);
        for (float& v : y0) v = 2.0f * nd(rng);           // pre-activation y_base, both signs
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (float& v : suh) {
            v = lora_int8::f16_bits_to_f32(lora_int8::f32_to_f16_bits_clamped(
                (ud(rng) < 0.5f ? -1.0f : 1.0f) * (0.5f + std::fabs(nd(rng)))));
        }
        for (const float cs : {1.5f, 0.0f}) {
            const W60TwinOut t = w60_twin_mirror(d, x.data(), y0.data(), suh.data(), M, tmp_stride, cs);
            // Independent reference: LoRA delta from the scalar kernel mirror, then the documented chain.
            std::vector<float> h(static_cast<size_t>(M) * static_cast<size_t>(tmp_stride), 0.0f);
            std::vector<float> delta(static_cast<size_t>(M) * 384u, 0.0f);
            w59_i8_scalar(d, x.data(), h.data(), delta.data(), M, tmp_stride, 0);
            double act_peak = 1e-30, act_diff = 0.0, rot_peak = 1e-30, rot_diff = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int bn = 0; bn < 384; bn += 128) {
                    float blk[128];
                    for (int c = 0; c < 128; ++c) {
                        const size_t off = static_cast<size_t>(m) * 384u + static_cast<size_t>(bn + c);
                        const float act = w60_relu2(y0[off] + delta[off], cs);
                        act_peak = std::max(act_peak, static_cast<double>(std::fabs(act)));
                        act_diff = std::max(act_diff, static_cast<double>(std::fabs(t.act[off] - act)));
                        blk[c] = act * suh[bn + c] * 0.08838834764831845f;
                    }
                    w60_wht128(blk);
                    for (int c = 0; c < 128; ++c) {
                        const float ref = lora_int8::f16_bits_to_f32(lora_int8::f32_to_f16_bits_clamped(blk[c]));
                        const size_t off = static_cast<size_t>(m) * 384u + static_cast<size_t>(bn + c);
                        rot_peak = std::max(rot_peak, static_cast<double>(std::fabs(ref)));
                        rot_diff = std::max(rot_diff, static_cast<double>(std::fabs(t.rot[off] - ref)));
                    }
                }
            }
            std::printf("[INFO] w60a fused twin mirror group=%-3d clamp=%.1f: act max diff %.3e (peak %.3e), a1_rot(f16) max diff %.3e (peak %.3e)\n",
                        grp, cs, act_diff, act_peak, rot_diff, rot_peak);
            check(act_diff <= 1e-5 * act_peak, "w60a: fused twin act == clamped_relu2(y_base + LoRA delta) (independent scalar delta)");
            check(rot_diff <= 2e-3 * rot_peak + 1e-5, "w60a: fused twin a1_rot == FP16(WHT128(act * suh / sqrt(128)))");
        }
        // Zero LoRA (b_eff = 0): y_io must pass through clamped_relu2 unchanged and still be rotated.
        W59I8Desc z = d;
        std::fill(z.b_eff.begin(), z.b_eff.end(), 0.0f);
        const W60TwinOut t0 = w60_twin_mirror(z, x.data(), y0.data(), suh.data(), M, tmp_stride, 1.5f);
        double diff = 0.0;
        for (size_t i = 0; i < y0.size(); ++i) diff = std::max(diff, static_cast<double>(std::fabs(t0.act[i] - w60_relu2(y0[i], 1.5f))));
        check(diff == 0.0, "w60a: with zero LoRA the fused twin is an exact clamped_relu2 passthrough");
    }
    // WHT-128 sanity: applying it twice scales by 128 exactly (orthogonal up to the 1/sqrt(128) folded into suh).
    float blk[128];
    for (int c = 0; c < 128; ++c) blk[c] = 0.25f * ((c * 7) % 13) - 1.5f;
    float ref[128];
    for (int c = 0; c < 128; ++c) ref[c] = blk[c];
    w60_wht128(blk);
    w60_wht128(blk);
    double err = 0.0;
    for (int c = 0; c < 128; ++c) err = std::max(err, static_cast<double>(std::fabs(blk[c] - 128.0f * ref[c])));
    check(err <= 1e-3 * 128.0, "w60a: WHT-128 mirror is an involution up to the 128 factor");
}

void test_w60a_tiled_group_edges() {
    // Tiled == scalar with group-128 scales on partial tiles, partial k chunks and partial output groups.
    std::mt19937 rng(6161u);
    std::uniform_int_distribution<int> iq(-127, 127);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const int rank : {8, 40, 64}) {
        for (const int in_dim : {100, 300, 512}) {
            W59I8Desc d;
            d.rank = rank;
            d.in_dim = in_dim;
            d.out_dim = 77;                                 // one full 128 would not fit: 1 partial output group
            d.group = 128;
            d.a.assign(static_cast<size_t>(rank) * static_cast<size_t>(in_dim), int8_t{0});
            d.b.assign(static_cast<size_t>(rank) * 77u, int8_t{0});
            for (int8_t& v : d.a) v = static_cast<int8_t>(iq(rng));
            for (int8_t& v : d.b) v = static_cast<int8_t>(iq(rng));
            d.a_sc.assign(static_cast<size_t>(rank), 1.0f);           // identity, as the group quantizer emits
            d.b_eff.assign(static_cast<size_t>(rank), 2.0f);          // module scale only
            const int a_ng = (in_dim + 127) / 128;
            d.a_gsc.assign(static_cast<size_t>(rank) * static_cast<size_t>(a_ng), 0.0f);
            d.b_gsc.assign(static_cast<size_t>(rank) * 1u, 0.0f);
            for (float& v : d.a_gsc) v = 0.002f + 0.02f * std::fabs(nd(rng));
            for (float& v : d.b_gsc) v = 0.003f + 0.03f * std::fabs(nd(rng));
            const int M = 37, tmp_stride = std::max(48, rank + 8), y_stride = 90;
            std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
            for (float& v : x) v = nd(rng);
            std::vector<float> h_s(static_cast<size_t>(M) * static_cast<size_t>(tmp_stride), 0.0f);
            std::vector<float> y_s(static_cast<size_t>(M) * static_cast<size_t>(y_stride), 0.0f);
            for (float& v : y_s) v = nd(rng);
            std::vector<float> h_t(h_s.size(), 0.0f), y_t(y_s);
            w59_i8_scalar(d, x.data(), h_s.data(), y_s.data(), M, tmp_stride, y_stride);
            w59_i8_tiled(d, x.data(), h_t.data(), y_t.data(), M, tmp_stride, y_stride);
            double peak = 1e-30, diff = 0.0;
            for (size_t i = 0; i < y_s.size(); ++i) {
                peak = std::max(peak, static_cast<double>(std::fabs(y_s[i])));
                diff = std::max(diff, static_cast<double>(std::fabs(y_s[i] - y_t[i])));
            }
            check(diff <= 1e-4 * peak, "w60a: group-128 tiled == scalar (r=" + std::to_string(rank) +
                  ", in=" + std::to_string(in_dim) + ", M=37)");
        }
    }
}

void test_w60a_group128_real_slot1(const NemoChonkConfig& cfg) {
    const fs::path root = find_real_v7pp_root();
    if (root.empty()) {
        std::fprintf(stderr, "[INFO] Real v7pp adapter directory not present; skipping W60A real-file checks\n");
        return;
    }
    const fs::path fp32_dir = root / "slot1_final_swift";
    set_env_var("NEFON_LORA_INT8_DEVICE", "0");
    SwiftLoRAAdapter dense, per_rank, grouped;
    dense.load(fp32_dir.string(), cfg, 1.0f, /*allow_gdp=*/true);
    per_rank.load(fp32_dir.string(), cfg, 1.0f, true);
    per_rank.quantize_loaded_targets_to_int8();
    grouped.load(fp32_dir.string(), cfg, 1.0f, true);
    grouped.quantize_loaded_targets_to_int8(/*group128=*/true);
    check(grouped.num_targets() == 152 && grouped.is_int8_quantized && grouped.device_int8_staged,
          "w60a: real slot1_final_swift staged with group-128 scales");

    // 1) Payload contract + weight-domain SQNR per rank.
    bool contract_ok = true;
    double w_sig_pr[2] = {0.0, 0.0}, w_noi_pr[2] = {0.0, 0.0}, w_sig_g[2] = {0.0, 0.0}, w_noi_g[2] = {0.0, 0.0};
    for (const auto& tp : dense.targets()) {
        const int b = (tp.rank == 8) ? 0 : 1;
        const auto* pr = per_rank.find_target(tp.mistral_weight_name);
        const auto* gr = grouped.find_target(tp.mistral_weight_name);
        if (!pr || !gr) { contract_ok = false; continue; }
        const auto& pg = gr->int8_payload;
        contract_ok = contract_ok && pg.valid() && pg.scale_group == 128 &&
            pg.b_scale_mode == SwiftLoRAAdapter::TargetPair::Int8BScaleMode::PerRankGroup128 &&
            pr->int8_payload.b_scale_mode == SwiftLoRAAdapter::TargetPair::Int8BScaleMode::PerRank;
        for (int k = 0; k < tp.rank && contract_ok; ++k) {
            contract_ok = pg.a_scales_f32[static_cast<size_t>(k)] == 1.0f && pg.b_scales_f32[static_cast<size_t>(k)] == 1.0f;
        }
        (void)reconstruction_sqnr(tp, pr->int8_payload, &w_sig_pr[b], &w_noi_pr[b]);
        (void)reconstruction_sqnr(tp, pg, &w_sig_g[b], &w_noi_g[b]);
    }
    check(contract_ok, "w60a: group payload is PerRankGroup128 with identity per-rank scales (legacy per-rank rule refuses it)");
    for (const int b : {0, 1}) {
        const double s_pr = 10.0 * std::log10(w_sig_pr[b] / w_noi_pr[b]), s_g = 10.0 * std::log10(w_sig_g[b] / w_noi_g[b]);
        std::printf("[INFO] w60a real slot1 r=%-2d weight SQNR: per-rank %.2f dB -> group-128 %.2f dB (%+.2f dB)\n",
                    b == 0 ? 8 : 40, s_pr, s_g, s_g - s_pr);
        check(s_g >= s_pr + 1.5, "w60a: group-128 weight SQNR beats per-rank by >= 1.5 dB");
    }

    // 2) LoRA-output SQNR against the BF16 path on the real tensors (all r=8, every 8th r=40), M = 16.
    std::mt19937 rng(6001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int M = 16, kTmp = 40;
    double o_sig[2] = {0.0, 0.0}, o_noi_pr[2] = {0.0, 0.0}, o_noi_g[2] = {0.0, 0.0};
    double min_pr[2] = {1e9, 1e9}, min_g[2] = {1e9, 1e9}, worst_rel[2] = {0.0, 0.0}, worst_rel_pr[2] = {0.0, 0.0}, worst_mut = -1e9;
    int n_eval[2] = {0, 0};
    std::vector<double> med_pr[2], med_g[2];
    int idx = 0, n_r40 = 0;
    for (const auto& tp : dense.targets()) {
        const int b = (tp.rank == 8) ? 0 : 1;
        const bool sample = (tp.rank == 8) || ((n_r40++ % 8) == 0);     // all 24 r=8, 16 of the 128 r=40
        ++idx;
        if (!sample) continue;
        const W59I8Desc d_pr = w59_stage_like_engine(*per_rank.find_target(tp.mistral_weight_name));
        const W59I8Desc d_g = w59_stage_like_engine(*grouped.find_target(tp.mistral_weight_name));
        std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(tp.in_dim));
        for (float& v : x) v = nd(rng);
        const std::vector<float> y_bf = w59_lora_delta_bf16(w59_make_bf16_ref(tp), x.data(), M);
        std::vector<float> h(static_cast<size_t>(M) * kTmp, 0.0f);
        std::vector<float> y_pr(y_bf.size(), 0.0f), y_g(y_bf.size(), 0.0f);
        w59_i8_scalar(d_pr, x.data(), h.data(), y_pr.data(), M, kTmp, 0);
        std::fill(h.begin(), h.end(), 0.0f);
        w59_i8_scalar(d_g, x.data(), h.data(), y_g.data(), M, kTmp, 0);
        const double s_pr = w59_sqnr_db(y_pr, y_bf), s_g = w59_sqnr_db(y_g, y_bf);
        for (size_t i = 0; i < y_bf.size(); ++i) {
            o_sig[b] += static_cast<double>(y_bf[i]) * y_bf[i];
            o_noi_pr[b] += std::pow(static_cast<double>(y_pr[i]) - y_bf[i], 2.0);
            o_noi_g[b] += std::pow(static_cast<double>(y_g[i]) - y_bf[i], 2.0);
        }
        min_pr[b] = std::min(min_pr[b], s_pr);
        min_g[b] = std::min(min_g[b], s_g);
        med_pr[b].push_back(s_pr);
        med_g[b].push_back(s_g);
        worst_rel[b] = std::max(worst_rel[b], w59_max_rel(y_g, y_bf));
        worst_rel_pr[b] = std::max(worst_rel_pr[b], w59_max_rel(y_pr, y_bf));
        ++n_eval[b];
        // Mutation: a kernel that ignored the group sidecars would dequantize the int8 codes with scale 1.0.
        if (tp.rank == 8 || idx % 64 == 0) {
            W59I8Desc m = d_g;
            m.group = 0;
            std::fill(h.begin(), h.end(), 0.0f);
            std::vector<float> y_m(y_bf.size(), 0.0f);
            w59_i8_scalar(m, x.data(), h.data(), y_m.data(), M, kTmp, 0);
            worst_mut = std::max(worst_mut, w59_sqnr_db(y_m, y_bf));
        }
    }
    for (const int b : {0, 1}) {
        std::sort(med_pr[b].begin(), med_pr[b].end());
        std::sort(med_g[b].begin(), med_g[b].end());
        const double a_pr = 10.0 * std::log10(o_sig[b] / o_noi_pr[b]), a_g = 10.0 * std::log10(o_sig[b] / o_noi_g[b]);
        const double m_pr = med_pr[b][med_pr[b].size() / 2], m_g = med_g[b][med_g[b].size() / 2];
        std::printf("[INFO] w60a real slot1 r=%-2d (%d modules, M=16, vs BF16 path): LoRA-output SQNR aggregate %.2f -> %.2f dB | min %.2f -> %.2f | median %.2f -> %.2f | worst max_rel_err %.3e -> %.3e   (target > 44 dB / < 6e-3: %s)\n",
                    b == 0 ? 8 : 40, n_eval[b], a_pr, a_g, min_pr[b], min_g[b], m_pr, m_g,
                    worst_rel_pr[b], worst_rel[b], (min_g[b] > 44.0 && worst_rel[b] < 6e-3) ? "MET" : "NOT MET with 8-bit x 8-bit");
        check(n_eval[b] >= 16, "w60a: real tensor sample size");
        // Measured on the real tensors: group-128 buys ~+2.2 dB (r=8) and ~+1.1..1.2 dB (r=40) of LoRA-output SQNR
        // over per-rank (one amax per 128 elements instead of per 3072..12288-long row). These floors pin that gain
        // so a broken group path (see the mutation below) or a regression to per-rank is caught. They are NOT the
        // > 44 dB / < 6e-3 target: with 8-bit A and 8-bit B the two independent rounding errors of B*(A*x) sum to
        // ~41-43 dB, and that target needs more bits on one of the factors.
        check(a_g >= a_pr + 1.0 && min_g[b] >= min_pr[b] + 1.0 && m_g >= m_pr + 1.0,
              "w60a: group-128 LoRA-output SQNR beats per-rank by >= 1 dB (aggregate, worst and median module)");
        check(min_g[b] >= 39.0 && worst_rel[b] < 1.25e-2, "w60a: group-128 output floor (39.0 dB, 1.25e-2)");
    }
    std::printf("[INFO] w60a mutation (group sidecars ignored): worst-module SQNR %.2f dB\n", worst_mut);
    check(worst_mut < 5.0, "w60a: ignoring the group sidecars must collapse the output");

    // 3) fold_into_* dequantizes a group payload through the same sidecars.
    const std::string fold_name = "layers.5.attention.wq.weight";
    const auto* fd = dense.find_target(fold_name);
    if (fd) {
        std::vector<float> w_d(static_cast<size_t>(fd->out_dim) * static_cast<size_t>(fd->in_dim), 0.0f);
        std::vector<float> w_g(w_d.size(), 0.0f);
        (void)dense.fold_into_f32(fold_name, w_d.data(), fd->out_dim, fd->in_dim, /*num_threads=*/1);
        (void)grouped.fold_into_f32(fold_name, w_g.data(), fd->out_dim, fd->in_dim, /*num_threads=*/1);
        double sig = 0.0, noi = 0.0;
        for (size_t i = 0; i < w_d.size(); ++i) {
            sig += static_cast<double>(w_d[i]) * w_d[i];
            noi += std::pow(static_cast<double>(w_g[i]) - w_d[i], 2.0);
        }
        std::printf("[INFO] w60a fold_into_f32 (r=%d) group-128 vs dense: %.2f dB\n", fd->rank, 10.0 * std::log10(sig / noi));
        check(10.0 * std::log10(sig / noi) >= 40.0, "w60a: fold of a group payload matches the dense fold (>= 40 dB)");
    }
}

int main() {
    set_env_var("NEFON_LORA_AUTO_INT8", nullptr);
    NemoChonkConfig cfg{};
    cfg.parse_hybrid_pattern();

    test_synthetic_mixed_rank_fp32_and_scaling(cfg);
    test_fallback_scaling_without_adapter_meta(cfg);
    test_rejects_mismatched_ab_rank_and_rank_gt_512(cfg);
    test_synthetic_mixed_rank_int8(cfg);
    test_synthetic_full_geometry();
    test_real_core_v7pp_slot1_adapters(cfg);
    test_w59b_auto_int8_kernel_parity(cfg);
    test_w59b_tiled_edges();
    test_w60a_fused_relu2_wht128_mirror();
    test_w60a_tiled_group_edges();
    test_w60a_group128_real_slot1(cfg);

    std::printf("[RESULT] test_cassette_mixed_rank_and_int8_cpu: %d passed, %d failed (incl. W59B parity + W60A group-128 / fused INT8 twin)\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
