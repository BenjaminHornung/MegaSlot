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

int main() {
    NemoChonkConfig cfg{};
    cfg.parse_hybrid_pattern();

    test_synthetic_mixed_rank_fp32_and_scaling(cfg);
    test_fallback_scaling_without_adapter_meta(cfg);
    test_rejects_mismatched_ab_rank_and_rank_gt_512(cfg);
    test_synthetic_mixed_rank_int8(cfg);
    test_real_core_v7pp_slot1_adapters(cfg);

    std::printf("[RESULT] test_cassette_mixed_rank_and_int8_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
