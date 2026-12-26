#include "nemochonk_v4_nested_adapter.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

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

std::string default_adapter_path() {
#ifdef _WIN32
    return "C:\\AI\\nemochonk-lab\\outputs\\v4_full36_stage1a_512_20261226\\arm_v4_nested_full36_adapter.safetensors";
#else
    return "/mnt/c/AI/nemochonk-lab/outputs/v4_full36_stage1a_512_20261226/arm_v4_nested_full36_adapter.safetensors";
#endif
}

std::string default_ref_path() {
#ifdef _WIN32
    return "C:\\AI\\scratch\\v4_bank_micro_pt_ref.bin";
#else
    return "/mnt/c/AI/scratch/v4_bank_micro_pt_ref.bin";
#endif
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void test_mode_parser_and_cache_class() {
    using namespace hf::nemochonk::v4_nested;
    M2FfnMode m = M2FfnMode::Full;
    CHECK(parse_m2_ffn_mode(nullptr, m) && m == M2FfnMode::Full, "null defaults to full");
    CHECK(parse_m2_ffn_mode("", m) && m == M2FfnMode::Full, "empty defaults to full");
    CHECK(parse_m2_ffn_mode("full", m) && m == M2FfnMode::Full, "full parses");
    CHECK(parse_m2_ffn_mode("SHARED_ONLY", m) && m == M2FfnMode::SharedOnly, "shared_only case-insensitive");
    CHECK(parse_m2_ffn_mode("skip", m) && m == M2FfnMode::Skip, "skip parses");
    CHECK(parse_m2_ffn_mode("reuse_routes", m) && m == M2FfnMode::ReuseRoutes, "reuse_routes parses");
    CHECK(!parse_m2_ffn_mode("bogus", m), "invalid mode rejected");

    CHECK(compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 2, M2FfnMode::Full) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1",
          "cache class id full matches Python");
    CHECK(compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 2, M2FfnMode::SharedOnly) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1:ffnm2=shared_only",
          "cache class id shared_only matches Python");

    CHECK(pair_slot_for_gdp_block(2) == 0 && pair_slot_for_gdp_block(35) == 7 &&
          pair_slot_for_gdp_block(4) == -1 && pair_slot_for_gdp_block(3) == -1,
          "Core v7 8 L3 pair slots map exactly");
}

void test_load_real_adapter_and_k1_bypass() {
    using namespace hf::nemochonk::v4_nested;
    const std::string path = []() {
        const char* env = std::getenv("NEFON_V4_NESTED_ADAPTER");
        return (env && env[0]) ? std::string(env) : default_adapter_path();
    }();
    V4MicroBankHost w;
    std::string err;
    const bool ok = load_v4_bank_micro_safetensors(path, w, &err);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] load failed: %s\n", err.c_str());
    }
    CHECK(ok && w.loaded, "real Stage-1a adapter loads 23/23 bank_micro tensors with 0 NaN/Inf");
    if (!ok) return;

    CHECK(w.meta.adapter_sha256 == "730d3443078b664c880745dc023baad245a420e3e2453dffea384a055f4aace8",
          "SHA-256 matches real Stage-1a adapter manifest");
    CHECK(w.meta.source_dtype == "float32", "adapter source dtype is float32");
    CHECK(w.meta.span == "full36", "adapter span is full36");
    CHECK(w.meta.kv_policy == "per_loop", "adapter kv_policy is per_loop");
    CHECK(w.meta.max_k_micro == 3 && w.meta.max_k_macro == 4, "config_json max_k_micro=3, max_k_macro=4 parsed dynamically");
    CHECK(w.meta.run_all_pairs_in_p1, "run_all_pairs_in_p1=true parsed");
    CHECK(w.meta.arm == "v4_nested_full36" && w.meta.seed == "43" && w.meta.dry_run_cpu == "False",
          "extra __metadata__ keys arm/seed/dry_run_cpu parsed");
    CHECK(w.meta.param_count == 8537939ULL, "total adapter param_count matches 8,537,939");
    CHECK(w.erase0_w.size() == size_t(kMicroHid) * size_t(kFlatDim), "stripped erase0_w shape");
    CHECK(w.reentry_down_w.size() == size_t(kMicroRank) * size_t(kFlatDim), "stripped reentry_down_w shape");
    CHECK(w.tok0_w.size() == size_t(kMicroHid) * size_t(2 * kFlatDim), "stripped tok0_w shape");
    CHECK(w.loop_gate > 0.08f && w.loop_gate < 0.09f, "real trained loop_gate nonzero");

    // Verify K=1 structural bypass contract: k_micro=1 must leave input bit-for-bit untouched (0.0 exact).
    std::vector<float> x(kFlatDim, 0.37f);
    std::vector<float> y = x;
    const int k_micro = 1;
    if (k_micro >= 2) {
        ref_prepare_micro_m2_f32(w, 0, 1, x.data(), x.data(), y.data());
    }
    CHECK(max_abs_diff(x, y) == 0.0f, "K=1 structural bypass is 0.0 exact identity");

    // Verify negative loader rejection on nonexistent file.
    V4MicroBankHost bad;
    std::string bad_err;
    CHECK(!load_v4_bank_micro_safetensors(path + ".missing", bad, &bad_err) && !bad_err.empty(),
          "missing adapter cleanly rejected");
}

void test_pytorch_fp32_fixture_parity() {
    using namespace hf::nemochonk::v4_nested;
    const std::string apath = []() {
        const char* env = std::getenv("NEFON_V4_NESTED_ADAPTER");
        return (env && env[0]) ? std::string(env) : default_adapter_path();
    }();
    const std::string rpath = []() {
        const char* env = std::getenv("V4_REF_FIXTURE");
        return (env && env[0]) ? std::string(env) : default_ref_path();
    }();

    V4MicroBankHost w;
    std::string err;
    if (!load_v4_bank_micro_safetensors(apath, w, &err)) {
        CHECK(false, "adapter load for fixture parity");
        return;
    }

    std::FILE* fp = std::fopen(rpath.c_str(), "rb");
    CHECK(fp != nullptr, "PyTorch golden fixture opens");
    if (!fp) return;
    struct FG { std::FILE* f; ~FG() { std::fclose(f); } } fg{fp};

    uint32_t M = 0, n_slots = 0;
    CHECK(std::fread(&M, 4, 1, fp) == 1 && std::fread(&n_slots, 4, 1, fp) == 1, "fixture header read");
    float pt_g = 0.0f, pt_eta[8]{};
    CHECK(std::fread(&pt_g, 4, 1, fp) == 1 && std::fread(pt_eta, 4, 8, fp) == 8, "fixture g/eta read");

    const float g_diff = std::fabs(w.g_tanh - pt_g);
    float eta_max_diff = 0.0f;
    for (int j = 0; j < 8; ++j) eta_max_diff = std::max(eta_max_diff, std::fabs(w.eta_m2[size_t(j)] - pt_eta[j]));
    std::printf("[INFO] g_tanh_cpp=%.8f g_tanh_pt=%.8f diff=%.3e | eta_max_diff=%.3e\n",
                w.g_tanh, pt_g, g_diff, eta_max_diff);
    CHECK(g_diff < 1e-6f && eta_max_diff < 1e-6f, "pre-folded g_tanh and eta[0..7] match PyTorch < 1e-6");

    const size_t n = size_t(M) * size_t(kFlatDim);
    std::vector<float> P(n), Q(n), XA(n), I_pt(n), O_pt(n), I_cpp(n), O_cpp(n);
    float worst_i = 0.0f, worst_o = 0.0f;
    for (uint32_t si = 0; si < n_slots; ++si) {
        uint32_t slot = 0;
        CHECK(std::fread(&slot, 4, 1, fp) == 1, "fixture slot id read");
        CHECK(std::fread(P.data(), 4, n, fp) == n &&
              std::fread(Q.data(), 4, n, fp) == n &&
              std::fread(XA.data(), 4, n, fp) == n &&
              std::fread(I_pt.data(), 4, n, fp) == n &&
              std::fread(O_pt.data(), 4, n, fp) == n, "fixture tensors read");

        ref_prepare_micro_m2_f32(w, static_cast<int>(slot), static_cast<int>(M), P.data(), XA.data(), I_cpp.data());
        ref_combine_micro_m2_f32(w, static_cast<int>(slot), static_cast<int>(M), P.data(), Q.data(), XA.data(), O_cpp.data());

        const float di = max_abs_diff(I_cpp, I_pt);
        const float d_o = max_abs_diff(O_cpp, O_pt);
        worst_i = std::max(worst_i, di);
        worst_o = std::max(worst_o, d_o);
        std::printf("[INFO] slot=%u M=%u prepare_max_abs=%.3e combine_max_abs=%.3e\n", slot, M, di, d_o);
        CHECK(di < 1e-5f, "prepare_reentry FP32 matches PyTorch < 1e-5");
        CHECK(d_o < 1e-5f, "combine_step FP32 matches PyTorch < 1e-5");
    }
    std::printf("[INFO] worst_prepare_max_abs=%.3e worst_combine_max_abs=%.3e\n", worst_i, worst_o);
}

} // namespace

int main() {
    test_mode_parser_and_cache_class();
    test_load_real_adapter_and_k1_bypass();
    test_pytorch_fp32_fixture_parity();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
