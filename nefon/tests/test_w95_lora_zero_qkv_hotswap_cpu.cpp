// Pure-CPU ASan/UBSan test for Wave-95 Track 2 (Invention AH):
// Zero-QKV Cartridge Hot-Swap KV Preservation.
//
// Strictly 0% GPU: zero CUDA/HIP headers or calls. Reads real cassettes on disk
// strictly read-only via a minimal pure-C++20 safetensors reader (gracefully skips
// any cassette path that is absent).

#include "env_compat.hpp"
#include "json.hpp"
#include "nemochonk_lora_zero_qkv_hotswap.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace hf::nemochonk::zero_qkv;

int g_fail = 0;
long g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (++g_fail <= 40) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

struct ScopedEnv {
    std::string legacy_name;
    std::string primary_name;
    bool had_legacy = false;
    bool had_primary = false;
    std::string old_legacy;
    std::string old_primary;

    explicit ScopedEnv(const char* name, const char* val)
        : legacy_name(name), primary_name(hf::env::primary_name(name))
    {
        if (const char* p = std::getenv(legacy_name.c_str())) {
            had_legacy = true;
            old_legacy = p;
        }
        if (primary_name != legacy_name) {
            if (const char* p = std::getenv(primary_name.c_str())) {
                had_primary = true;
                old_primary = p;
            }
            unsetenv(primary_name.c_str());
        }
        if (val != nullptr) {
            setenv(legacy_name.c_str(), val, 1);
        } else {
            unsetenv(legacy_name.c_str());
        }
    }

    ~ScopedEnv() {
        if (had_legacy) setenv(legacy_name.c_str(), old_legacy.c_str(), 1);
        else unsetenv(legacy_name.c_str());
        if (primary_name != legacy_name) {
            if (had_primary) setenv(primary_name.c_str(), old_primary.c_str(), 1);
            else unsetenv(primary_name.c_str());
        }
    }
};

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Reference spectral norm via deterministic power iteration on dense d_out x d_in matrix.
double dense_spectral_norm_ref(
    const std::vector<double>& w, int rows, int cols, int iters = 200)
{
    std::vector<double> v(static_cast<size_t>(cols), 0.0);
    for (int j = 0; j < cols; ++j) v[static_cast<size_t>(j)] = std::sin(0.73 * (j + 1)) + 0.1;
    double nrm = 0.0;
    for (double x : v) nrm += x * x;
    nrm = std::sqrt(nrm);
    for (double& x : v) x /= nrm;

    std::vector<double> u(static_cast<size_t>(rows), 0.0);
    double sigma = 0.0;
    for (int it = 0; it < iters; ++it) {
        std::fill(u.begin(), u.end(), 0.0);
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += w[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] *
                       v[static_cast<size_t>(c)];
            }
            u[static_cast<size_t>(r)] = acc;
        }
        double un = 0.0;
        for (double x : u) un += x * x;
        un = std::sqrt(un);
        if (un == 0.0) return 0.0;
        for (double& x : u) x /= un;

        std::fill(v.begin(), v.end(), 0.0);
        for (int r = 0; r < rows; ++r) {
            const double ur = u[static_cast<size_t>(r)];
            for (int c = 0; c < cols; ++c) {
                v[static_cast<size_t>(c)] +=
                    w[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] * ur;
            }
        }
        double vn = 0.0;
        for (double x : v) vn += x * x;
        vn = std::sqrt(vn);
        if (vn == 0.0) return 0.0;
        for (double& x : v) x /= vn;
        sigma = vn;
    }
    return sigma;
}

double dense_frob_norm_ref(const std::vector<double>& w) {
    double acc = 0.0;
    for (double x : w) acc += x * x;
    return std::sqrt(acc);
}

// ============================================================================
// Suite 1: settings_registry.hpp registration, uniqueness, defaults & bounds
// ============================================================================
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    const hf::settings::Spec* s_en = nullptr;
    const hf::settings::Spec* s_w = nullptr;
    const hf::settings::Spec* s_n = nullptr;
    for (const auto& sp : reg) {
        CHECK(seen.insert(sp.name).second, "duplicate settings_registry key: %s", sp.name);
        if (std::strcmp(sp.name, "NEFON_LORA_ZERO_QKV_KV_PRESERVE") == 0) s_en = &sp;
        if (std::strcmp(sp.name, "NEFON_LORA_HOTSWAP_TAIL_TOKENS") == 0) s_w = &sp;
        if (std::strcmp(sp.name, "NEFON_LORA_HOTSWAP_MAX_NORM") == 0) s_n = &sp;
    }
    CHECK(s_en != nullptr, "NEFON_LORA_ZERO_QKV_KV_PRESERVE missing");
    CHECK(s_w != nullptr, "NEFON_LORA_HOTSWAP_TAIL_TOKENS missing");
    CHECK(s_n != nullptr, "NEFON_LORA_HOTSWAP_MAX_NORM missing");
    if (s_en) {
        CHECK(s_en->type == hf::settings::Type::Bool, "preserve flag must be Bool");
        CHECK(std::strcmp(s_en->default_value, "0") == 0, "preserve flag default must be \"0\"");
    }
    if (s_w) {
        CHECK(s_w->type == hf::settings::Type::Int, "tail tokens must be Int");
        CHECK(std::strcmp(s_w->default_value, "512") == 0, "tail tokens default must be \"512\"");
        CHECK(s_w->has_range && s_w->min_value == 64.0 && s_w->max_value == 4096.0,
              "tail tokens range must be [64, 4096]");
    }
    if (s_n) {
        CHECK(s_n->type == hf::settings::Type::Float, "max norm must be Float");
        CHECK(std::strcmp(s_n->default_value, "0.18") == 0, "max norm default must be \"0.18\"");
        CHECK(s_n->has_range && std::fabs(s_n->min_value - 0.01) < 1e-12 &&
                  std::fabs(s_n->max_value - 1.0) < 1e-12,
              "max norm range must be [0.01, 1.0]");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", nullptr);
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", nullptr);
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", nullptr);
        const auto rep = hf::settings::validate_env();
        CHECK(rep.errors.empty(), "default validate_env errors: %zu", rep.errors.size());
    }
    {
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "32");
        const auto rep = hf::settings::validate_env();
        CHECK(!rep.warnings.empty(), "tail=32 must warn out of range");
    }
    {
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", "1.5");
        const auto rep = hf::settings::validate_env();
        CHECK(!rep.warnings.empty(), "max_norm=1.5 must warn out of range");
    }
    std::printf("[PASS] Suite 1: settings_registry (%zu unique keys)\n", reg.size());
}

// ============================================================================
// Suite 2: Environment policy parser & clamping
// ============================================================================
void test_env_policy_parser() {
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", nullptr);
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", nullptr);
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", nullptr);
        const auto p = parse_zero_qkv_policy_from_env();
        CHECK(!p.enabled, "unset default must be disabled");
        CHECK(p.tail_tokens == 512, "unset tail_tokens must be 512");
        CHECK(std::fabs(p.max_norm_threshold - 0.18) < 1e-12, "unset max_norm must be 0.18");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "0");
        const auto p = parse_zero_qkv_policy_from_env();
        CHECK(!p.enabled, "explicit 0 must stay disabled");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "1");
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "1024");
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", "0.15");
        const auto p = parse_zero_qkv_policy_from_env();
        CHECK(p.enabled, "1 enables preserve");
        CHECK(p.tail_tokens == 1024, "tail_tokens=1024");
        CHECK(std::fabs(p.max_norm_threshold - 0.15) < 1e-12, "max_norm=0.15");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "true");
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "12");
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", "0.001");
        const auto p = parse_zero_qkv_policy_from_env();
        CHECK(p.enabled, "true enables preserve");
        CHECK(p.tail_tokens == 64, "tail_tokens clamps low to 64");
        CHECK(std::fabs(p.max_norm_threshold - 0.01) < 1e-12, "max_norm clamps low to 0.01");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "on");
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "99999");
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", "9.5");
        const auto p = parse_zero_qkv_policy_from_env();
        CHECK(p.enabled, "on enables preserve");
        CHECK(p.tail_tokens == 4096, "tail_tokens clamps high to 4096");
        CHECK(std::fabs(p.max_norm_threshold - 1.0) < 1e-12, "max_norm clamps high to 1.0");
    }
    {
        ScopedEnv e1("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "0");
        ScopedEnv e2("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "bad");
        ScopedEnv e3("NEFON_LORA_HOTSWAP_MAX_NORM", "nan");
        setenv("MEGASLOT_LORA_ZERO_QKV_KV_PRESERVE", "yes", 1);
        const auto p = parse_zero_qkv_policy_from_env();
        unsetenv("MEGASLOT_LORA_ZERO_QKV_KV_PRESERVE");
        CHECK(p.enabled, "MEGASLOT_* overrides NEFON_*");
        CHECK(p.tail_tokens == 512, "invalid tail falls back to 512");
        CHECK(std::fabs(p.max_norm_threshold - 0.18) < 1e-12, "nan max_norm falls back to 0.18");
    }
    std::printf("[PASS] Suite 2: env policy parser & clamping\n");
}

// ============================================================================
// Suite 3: Exact FP64 spectral/Frobenius norm & numerical edge cases
// ============================================================================
void test_exact_norms() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 3a: Rank-1 outer product exact closed form
    {
        const int out_dim = 32, in_dim = 24;
        std::vector<float> a(in_dim), b(out_dim);
        double na = 0.0, nb = 0.0;
        for (int i = 0; i < in_dim; ++i) { a[i] = dist(rng); na += double(a[i]) * a[i]; }
        for (int o = 0; o < out_dim; ++o) { b[o] = dist(rng); nb += double(b[o]) * b[o]; }
        const double exact = 0.37 * std::sqrt(na) * std::sqrt(nb);
        LoRATargetFactorView f;
        f.name = "layers.5.attention.wo.weight";
        f.out_dim = out_dim; f.in_dim = in_dim; f.rank = 1; f.scale = 0.37;
        f.a = a.data(); f.b = b.data(); f.b_transposed = false;
        double spec = 0.0, frob = 0.0;
        CHECK(compute_exact_delta_norms({SignedFactorTerm{&f, 1.0}}, spec, frob), "rank-1 ok");
        CHECK(std::fabs(spec - exact) < 1e-11, "rank-1 spec %.12g vs %.12g", spec, exact);
        CHECK(std::fabs(frob - exact) < 1e-11, "rank-1 frob %.12g vs %.12g", frob, exact);
    }

    // 3b: Dense mixed-rank difference vs dense reference (both B layouts)
    {
        const int out_dim = 48, in_dim = 36, ra = 6, rb = 10;
        const double sa = 0.15, sb = 0.11;
        std::vector<float> aa(ra * in_dim), ba(out_dim * ra), ba_t(ra * out_dim);
        std::vector<float> ab(rb * in_dim), bb(out_dim * rb), bb_t(rb * out_dim);
        for (float& x : aa) x = dist(rng);
        for (float& x : ba) x = dist(rng);
        for (float& x : ab) x = dist(rng);
        for (float& x : bb) x = dist(rng);
        for (int o = 0; o < out_dim; ++o) {
            for (int r = 0; r < ra; ++r) ba_t[r * out_dim + o] = ba[o * ra + r];
            for (int r = 0; r < rb; ++r) bb_t[r * out_dim + o] = bb[o * rb + r];
        }
        std::vector<double> dense_diff(out_dim * in_dim, 0.0);
        for (int o = 0; o < out_dim; ++o) {
            for (int i = 0; i < in_dim; ++i) {
                double va = 0.0, vb = 0.0;
                for (int r = 0; r < ra; ++r) va += double(ba[o * ra + r]) * aa[r * in_dim + i];
                for (int r = 0; r < rb; ++r) vb += double(bb[o * rb + r]) * ab[r * in_dim + i];
                dense_diff[o * in_dim + i] = sa * va - sb * vb;
            }
        }
        const double ref_spec = dense_spectral_norm_ref(dense_diff, out_dim, in_dim);
        const double ref_frob = dense_frob_norm_ref(dense_diff);

        LoRATargetFactorView fa{"layers.5.attention.wo.weight", out_dim, in_dim, ra, sa, aa.data(), ba.data(), false};
        LoRATargetFactorView fb{"layers.5.attention.wo.weight", out_dim, in_dim, rb, sb, ab.data(), bb_t.data(), true};
        double spec = 0.0, frob = 0.0;
        CHECK(compute_exact_delta_norms({{&fa, 1.0}, {&fb, -1.0}}, spec, frob), "mixed diff ok");
        CHECK(std::fabs(spec - ref_spec) <= 1e-6 * std::max(1.0, ref_spec),
              "mixed diff spec %.12g vs ref %.12g", spec, ref_spec);
        CHECK(std::fabs(frob - ref_frob) <= 1e-10 * std::max(1.0, ref_frob),
              "mixed diff frob %.12g vs ref %.12g", frob, ref_frob);

        // Identical cancellation -> 0.0
        double zspec = 1.0, zfrob = 1.0;
        CHECK(compute_exact_delta_norms({{&fa, 1.0}, {&fa, -1.0}}, zspec, zfrob), "self diff ok");
        CHECK(zspec < 1e-12 && zfrob < 1e-12, "self diff must vanish: spec=%g frob=%g", zspec, zfrob);
    }

    // 3c: Extreme scaling stability (1e12 / 1e-12) and rank-deficiency
    {
        std::vector<float> a = {1e6f, 0.0f, 1e6f, 0.0f};
        std::vector<float> b = {1e6f, 1e6f, 0.0f, 0.0f};
        LoRATargetFactorView f{"layers.1.ffn.ffn.w1.weight", 2, 2, 2, 1.0, a.data(), b.data(), false};
        double spec = 0.0, frob = 0.0;
        CHECK(compute_exact_delta_norms({{&f, 1.0}}, spec, frob), "large scale ok");
        CHECK(std::fabs(spec - 2e12) < 1e1, "large scale spec %.12g expected 2e12", spec);
    }
    {
        std::vector<float> a = {std::numeric_limits<float>::quiet_NaN(), 1.0f};
        std::vector<float> b = {1.0f, 1.0f};
        LoRATargetFactorView f{"layers.1.ffn.ffn.w1.weight", 2, 1, 1, 1.0, a.data(), b.data(), false};
        double spec = 0.0, frob = 0.0;
        CHECK(!compute_exact_delta_norms({{&f, 1.0}}, spec, frob), "NaN factor must fail");
    }

    // 3d: INT8 PerRank and Group128 views
    {
        std::vector<int8_t> aq = {100, -50, 0, 25};
        std::vector<int8_t> bq = {80, 40, -40, 20};
        std::vector<float> asc = {0.01f, 0.02f};
        std::vector<float> bsc = {0.005f, 0.01f};
        LoRATargetFactorView fi;
        fi.name = "layers.5.attention.wo.weight";
        fi.out_dim = 2; fi.in_dim = 2; fi.rank = 2; fi.scale = 1.0;
        fi.a_q8 = aq.data(); fi.b_q8 = bq.data();
        fi.a_scales_f32 = asc.data(); fi.b_scales_f32 = bsc.data();
        fi.has_int8_payload = true; fi.int8_supported = true;

        std::vector<float> af = {1.0f, -0.5f, 0.0f, 0.5f};
        std::vector<float> bf = {0.4f, 0.4f, -0.2f, 0.2f};
        LoRATargetFactorView ff{"layers.5.attention.wo.weight", 2, 2, 2, 1.0, af.data(), bf.data(), false};
        double si = 0, fi_n = 0, sf = 0, ff_n = 0;
        CHECK(compute_exact_delta_norms({{&fi, 1.0}}, si, fi_n), "int8 norm ok");
        CHECK(compute_exact_delta_norms({{&ff, 1.0}}, sf, ff_n), "f32 norm ok");
        CHECK(std::fabs(si - sf) < 1e-6 && std::fabs(fi_n - ff_n) < 1e-6,
              "int8 vs f32 mismatch: %g vs %g", si, sf);
    }
    std::printf("[PASS] Suite 3: exact FP64 spectral/Frobenius norms\n");
}

// ============================================================================
// Suite 4: QKV_LEAK detector & adversarial fail-closed negative tests
// ============================================================================
void test_adversarial_gates() {
    // Valid non-QKV names
    const char* safe_names[] = {
        "layers.5.attention.wo.weight",
        "layers.0.attention.wo_gate.weight",
        "layers.5.shared_experts.w1.weight",
        "layers.5.shared_experts.w2.weight",
        "layers.5.routed_expert_down_proj.weight",
        "layers.5.routed_expert_up_proj.weight",
        "layers.1.ffn.ffn.w1.weight",
        "layers.1.ffn.ffn.w2.weight",
    };
    for (const char* nm : safe_names) {
        CHECK(!is_qkv_leak_module_name(nm), "false positive QKV_LEAK on %s", nm);
    }

    // Forbidden QKV / DSA-indexer names
    const char* leak_names[] = {
        "layers.5.attention.wq.weight",
        "layers.5.attention.wk.weight",
        "layers.5.attention.wv.weight",
        "layers.5.attention.indexer.wq_b.weight",
        "layers.5.attention.indexer.wk.weight",
        "layers.5.attention.indexer.weights_proj.weight",
        "layers.5.idx_wq.weight",
        "layers.5.idx_wk.weight",
        "layers.5.idx_weights_proj.weight",
        "base_model.model.layers.5.attention.q_proj.lora_A",
        "base_model.model.layers.5.attention.k_proj.lora_B",
        "base_model.model.layers.5.attention.v_proj.weight",
        "layers.5.mixer.wqkv.weight",
    };
    for (const char* nm : leak_names) {
        CHECK(is_qkv_leak_module_name(nm), "missed QKV_LEAK on %s", nm);
    }

    ZeroQkvHotswapPolicy on;
    on.enabled = true;
    on.tail_tokens = 512;
    on.max_norm_threshold = 0.18;
    on.born_scale_w_s = 1.0;

    std::vector<float> a_small = {0.1f, 0.0f};
    std::vector<float> b_small = {0.5f, 0.0f}; // ||BA||_2 = 0.05
    std::vector<float> b_neg = {-0.5f, 0.0f};
    std::vector<float> b_big = {2.5f, 0.0f};   // ||BA||_2 = 0.25 > 0.18
    std::vector<float> a_zero = {0.0f, 0.0f};
    std::vector<float> b_zero = {0.0f, 0.0f};

    // Synthetic QKV leak MUST fail closed
    {
        LoRATargetFactorView safe{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_small.data(), false};
        LoRATargetFactorView leak{"layers.5.attention.wk.weight", 2, 2, 1, 1.0, a_small.data(), b_small.data(), false};
        const auto c = certify_factors({safe, leak}, 1, 1.0, 0.18);
        CHECK(!c.certified && c.qkv_leak_count == 1 && c.reject_reason == "qkv_leak",
              "synthetic QKV leak must fail closed (got certified=%d count=%d reason=%s)",
              int(c.certified), c.qkv_leak_count, c.reject_reason.c_str());
        const auto plan = plan_zero_qkv_hotswap(make_base_zero_qkv_cert(1), c, 1, 1, 100000, on);
        CHECK(!plan.preserve_kv && plan.aligned_preserve_len == 0, "leaking swap must not preserve KV");
    }

    // Synthetic zero-valued QKV target matches AH1 exact zero-leak semantics
    {
        LoRATargetFactorView zleak{"layers.5.attention.wq.weight", 2, 2, 1, 1.0, a_zero.data(), b_zero.data(), false};
        const auto c = certify_factors({zleak}, 1, 1.0, 0.18);
        CHECK(c.certified && c.qkv_leak_count == 0, "all-zero QKV target has zero DeltaW");
    }

    // Synthetic spectral norm 0.25 > 0.18 MUST fail closed
    {
        LoRATargetFactorView big{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_big.data(), false};
        const auto c = certify_factors({big}, 1, 1.0, 0.18);
        CHECK(!c.certified && c.qkv_leak_count == 0 && c.reject_reason == "spectral_norm_exceeded",
              "norm 0.25 > 0.18 must fail closed (norm=%g)", c.max_norm);
        CHECK(std::fabs(c.max_norm - 0.25) < 1e-6, "exact norm should be 0.25, got %g", c.max_norm);
    }

    // Pairwise diff > 0.18 even when each cartridge <= 0.18 individually
    {
        std::vector<float> b_pos12 = {1.2f, 0.0f};  // 0.12
        std::vector<float> b_neg12 = {-1.2f, 0.0f}; // 0.12; diff = 0.24 > 0.18
        LoRATargetFactorView fa{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_pos12.data(), false};
        LoRATargetFactorView fb{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_neg12.data(), false};
        const auto ca = certify_factors({fa}, 1, 1.0, 0.18);
        const auto cb = certify_factors({fb}, 1, 1.0, 0.18);
        CHECK(ca.certified && cb.certified, "each individual cartridge is <= 0.18");
        double pair_diff = 0.0;
        CHECK(compute_pair_diff_max_norm({fa}, {fb}, pair_diff), "pair diff ok");
        CHECK(std::fabs(pair_diff - 0.24) < 1e-6, "pair diff should be 0.24, got %g", pair_diff);
        const auto dec = evaluate_hotswap_pair(ca, cb, 1, 1, on, pair_diff);
        CHECK(!dec.eligible && std::strcmp(dec.reason, "pair_diff_norm_exceeded") == 0,
              "anti-correlated pair must fail closed");
    }

    // V4 depth change MUST fail closed
    {
        const auto c1 = certify_factors(
            {LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_small.data(), false}},
            1, 1.0, 0.18);
        const auto c2 = certify_factors(
            {LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a_small.data(), b_neg.data(), false}},
            2, 1.0, 0.18);
        const auto d1 = evaluate_hotswap_pair(c1, c2, 1, 2, on);
        CHECK(!d1.eligible && std::strcmp(d1.reason, "v4_depth_changed") == 0,
              "V4 depth mismatch 1->2 must fail closed");
        const auto d2 = evaluate_hotswap_pair(c1, c1, 1, 2, on);
        CHECK(!d2.eligible && std::strcmp(d2.reason, "v4_depth_changed") == 0,
              "live V4 depth change must fail closed");
    }

    // Fixed slot QKV leak, zero tail refresh, missing scan, disabled policy
    {
        const auto base = make_base_zero_qkv_cert(1);
        const auto dec_fs = evaluate_hotswap_pair(base, base, 1, 1, on, 0.0, false);
        CHECK(!dec_fs.eligible && std::strcmp(dec_fs.reason, "fixed_slot_qkv_leak") == 0,
              "fixed slot QKV leak must fail closed");

        ZeroQkvHotswapPolicy ztail = on;
        ztail.tail_tokens = 0;
        const auto dec_zt = evaluate_hotswap_pair(base, base, 1, 1, ztail, 0.0);
        CHECK(!dec_zt.eligible && std::strcmp(dec_zt.reason, "zero_tail_refresh_rejected") == 0,
              "W=0 blind swap must fail closed");

        ZeroQkvHotswapCert unscanned = base;
        unscanned.qkv_scan_complete = false;
        const auto dec_us = evaluate_hotswap_pair(unscanned, base, 1, 1, on, 0.0);
        CHECK(!dec_us.eligible && std::strcmp(dec_us.reason, "missing_qkv_scan") == 0,
              "unscanned cert (e.g. legacy .mslot) must fail closed");

        ZeroQkvHotswapPolicy off = on;
        off.enabled = false;
        const auto plan_off = plan_zero_qkv_hotswap(base, base, 1, 1, 100000, off, 256, 0.0);
        CHECK(!plan_off.preserve_kv && plan_off.raw_preserve_len == 0 &&
                  plan_off.aligned_preserve_len == 0 &&
                  std::strcmp(plan_off.reason, "disabled") == 0,
              "disabled policy must strictly preserve legacy behavior");
    }

    // Unsupported INT8 payload fails closed
    {
        LoRATargetFactorView bad_i8;
        bad_i8.name = "layers.5.attention.wo.weight";
        bad_i8.out_dim = 4; bad_i8.in_dim = 4; bad_i8.rank = 2; bad_i8.scale = 1.0;
        bad_i8.has_int8_payload = true; bad_i8.int8_supported = false;
        const auto c = certify_factors({bad_i8}, 1, 1.0, 0.18);
        CHECK(!c.certified && !c.qkv_scan_complete, "unsupported INT8 payload must fail closed");
    }

    std::printf("[PASS] Suite 4: QKV_LEAK & adversarial fail-closed gates\n");
}

// ============================================================================
// Suite 5: Preserve-length & tail-refresh planner math
// ============================================================================
void test_preserve_planner() {
    ZeroQkvHotswapPolicy pol;
    pol.enabled = true;
    pol.tail_tokens = 512;
    pol.max_norm_threshold = 0.18;
    pol.born_scale_w_s = 1.0;

    std::vector<float> a = {0.1f, 0.0f};
    std::vector<float> b = {0.5f, 0.0f}; // 0.05
    const auto base = make_base_zero_qkv_cert(1);
    const auto slot_a = certify_factors(
        {LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 1.0, a.data(), b.data(), false}},
        1, 1.0, 0.18);

    // none -> eligible
    const auto p_unaligned = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 100000, pol, 0, slot_a.max_norm);
    CHECK(p_unaligned.preserve_kv && p_unaligned.raw_preserve_len == 99488 &&
              p_unaligned.aligned_preserve_len == 99488,
          "100K W=512 unaligned preserve_len mismatch: %zu", p_unaligned.aligned_preserve_len);
    CHECK(std::fabs(p_unaligned.speedup_estimate_x - (100000.0 / 512.0)) < 1e-6,
          "100K W=512 speedup %.4f", p_unaligned.speedup_estimate_x);

    // eligible -> none with block_tokens=256
    const auto p_blk = plan_zero_qkv_hotswap(slot_a, base, 1, 1, 100000, pol, 256, slot_a.max_norm);
    CHECK(p_blk.preserve_kv && p_blk.raw_preserve_len == 99488 &&
              p_blk.aligned_preserve_len == 99328,
          "100K W=512 block=256 preserve_len=%zu", p_blk.aligned_preserve_len);

    // W=1024 exact 97.66x unaligned, 98816 aligned
    pol.tail_tokens = 1024;
    const auto p_1024 = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 100000, pol, 0, slot_a.max_norm);
    CHECK(p_1024.preserve_kv && p_1024.raw_preserve_len == 98976 &&
              std::fabs(p_1024.speedup_estimate_x - (100000.0 / 1024.0)) < 1e-6,
          "100K W=1024 speedup %.4f", p_1024.speedup_estimate_x);
    const auto p_1024_blk = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 100000, pol, 256, slot_a.max_norm);
    CHECK(p_1024_blk.preserve_kv && p_1024_blk.aligned_preserve_len == 98816,
          "100K W=1024 block=256 preserve_len=%zu", p_1024_blk.aligned_preserve_len);

    // common_len <= W -> preserve_len = 0
    pol.tail_tokens = 512;
    const auto p_eq = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 512, pol, 256);
    CHECK(!p_eq.preserve_kv && p_eq.raw_preserve_len == 0 && p_eq.aligned_preserve_len == 0,
          "common==W must yield preserve_len=0");
    const auto p_lt = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 300, pol, 256);
    CHECK(!p_lt.preserve_kv && p_lt.raw_preserve_len == 0 && p_lt.aligned_preserve_len == 0,
          "common<W must yield preserve_len=0");
    const auto p_subblk = plan_zero_qkv_hotswap(base, slot_a, 1, 1, 600, pol, 256);
    CHECK(!p_subblk.preserve_kv && p_subblk.raw_preserve_len == 88 && p_subblk.aligned_preserve_len == 0,
          "raw<block must align down to 0");

    // Exact block-aligned common_len = 99840 -> 99328
    const auto p_exact = plan_zero_qkv_hotswap(slot_a, slot_a, 1, 1, 99840, pol, 256, 0.0);
    CHECK(p_exact.preserve_kv && p_exact.aligned_preserve_len == 99328,
          "99840 - 512 = 99328 exact");

    std::printf("[PASS] Suite 5: preserve-length & tail-refresh planner\n");
}

// ============================================================================
// Suite 6: Real cassettes on disk (strictly read-only, graceful skip if absent)
// ============================================================================
struct LoadedDiskCassette {
    std::string label;
    std::string path;
    std::vector<std::string> names;
    std::vector<int> out_dims;
    std::vector<int> in_dims;
    std::vector<int> ranks;
    std::vector<double> scales;
    std::vector<std::vector<float>> a_bufs;
    std::vector<std::vector<float>> b_bufs;
    std::vector<LoRATargetFactorView> views;
    ZeroQkvHotswapCert cert;
    double scan_ms = 0.0;
};

double resolve_cassette_scale(
    const std::string& stem,
    int r_mod,
    const nlohmann::json& cfg,
    double top_alpha,
    bool top_use_rslora,
    bool top_has_scaling,
    double top_scaling)
{
    if (r_mod <= 0) return 1.0;
    if (cfg.contains("adapter_meta") && cfg["adapter_meta"].is_object()) {
        const auto& am = cfg["adapter_meta"];
        const nlohmann::json* mv = nullptr;
        if (am.contains(stem) && am[stem].is_object()) {
            mv = &am[stem];
        } else {
            const std::string prefix = "base_model.model.";
            if (stem.rfind(prefix, 0) == 0) {
                const std::string bare = stem.substr(prefix.size());
                if (am.contains(bare) && am[bare].is_object()) mv = &am[bare];
            }
        }
        if (mv != nullptr) {
            if (mv->contains("scaling") && (*mv)["scaling"].is_number()) {
                const double s = (*mv)["scaling"].get<double>();
                if (std::isfinite(s) && s >= 0.0) return s;
            }
            double ma = top_alpha;
            if (mv->contains("alpha") && (*mv)["alpha"].is_number()) {
                ma = (*mv)["alpha"].get<double>();
            } else if (mv->contains("lora_alpha") && (*mv)["lora_alpha"].is_number()) {
                ma = (*mv)["lora_alpha"].get<double>();
            }
            bool mr = top_use_rslora;
            if (mv->contains("use_rslora") && (*mv)["use_rslora"].is_boolean()) {
                mr = (*mv)["use_rslora"].get<bool>();
            }
            return mr ? (ma / std::sqrt(double(r_mod))) : (ma / double(r_mod));
        }
    }
    if (top_has_scaling) return top_scaling;
    return top_use_rslora ? (top_alpha / std::sqrt(double(r_mod))) : (top_alpha / double(r_mod));
}

bool load_disk_cassette_ro(const fs::path& dir, LoadedDiskCassette& out) {
    const fs::path st_path = dir / "adapter_model.safetensors";
    if (!fs::exists(st_path)) return false;

    nlohmann::json cfg = nlohmann::json::object();
    for (const char* cname : {"swift_lora_config.json", "adapter_config.json"}) {
        const fs::path cp = dir / cname;
        if (fs::exists(cp)) {
            cfg = nlohmann::json::parse(read_text_file(cp));
            break;
        }
    }

    std::ifstream ifs(st_path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
    if (!ifs || hdr_len == 0 || hdr_len > (64ULL << 20)) return false;
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    const uint64_t data_base = 8ULL + hdr_len;
    const nlohmann::json hdr = nlohmann::json::parse(hdr_str);

    // Collect stems with .lora_A
    std::map<std::string, std::pair<std::string, std::string>> pairs;
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        const std::string& k = it.key();
        if (k == "__metadata__") continue;
        const size_t pos = k.find(".lora_A");
        if (pos == std::string::npos) continue;
        const std::string stem = k.substr(0, pos);
        const std::string suffix = k.substr(pos + 7);
        const std::string bk = stem + ".lora_B" + suffix;
        if (!hdr.contains(bk)) continue;
        pairs[stem] = {k, bk};
    }

    int nom_r = (cfg.contains("r") && cfg["r"].is_number_integer()) ? cfg["r"].get<int>() : 0;
    double top_alpha = double(nom_r);
    if (cfg.contains("alpha") && cfg["alpha"].is_number()) top_alpha = cfg["alpha"].get<double>();
    else if (cfg.contains("lora_alpha") && cfg["lora_alpha"].is_number()) top_alpha = cfg["lora_alpha"].get<double>();
    const bool top_rslora = cfg.contains("use_rslora") && cfg["use_rslora"].is_boolean() &&
                            cfg["use_rslora"].get<bool>();
    const bool top_has_scaling = cfg.contains("scaling") && cfg["scaling"].is_number() &&
                                 cfg["scaling"].get<double>() >= 0.0;
    const double top_scaling = top_has_scaling ? cfg["scaling"].get<double>() : 0.0;

    auto read_f32_tensor = [&](const std::string& key, std::vector<float>& buf, int& d0, int& d1) -> bool {
        const auto& info = hdr.at(key);
        if (info.at("dtype").get<std::string>() != "F32") return false;
        const auto& sh = info.at("shape");
        if (!sh.is_array() || sh.size() != 2) return false;
        d0 = sh[0].get<int>();
        d1 = sh[1].get<int>();
        const auto& off = info.at("data_offsets");
        const uint64_t o0 = off[0].get<uint64_t>();
        const uint64_t o1 = off[1].get<uint64_t>();
        const uint64_t need = uint64_t(d0) * uint64_t(d1) * sizeof(float);
        if (o1 - o0 != need) return false;
        buf.resize(static_cast<size_t>(d0) * static_cast<size_t>(d1));
        ifs.seekg(static_cast<std::streamoff>(data_base + o0));
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(need));
        return bool(ifs);
    };

    out.label = dir.filename().string();
    out.path = dir.string();
    out.a_bufs.reserve(pairs.size());
    out.b_bufs.reserve(pairs.size());
    for (const auto& [stem, abk] : pairs) {
        std::vector<float> av, bv;
        int ra = 0, in_d = 0, out_d = 0, rb = 0;
        if (!read_f32_tensor(abk.first, av, ra, in_d) ||
            !read_f32_tensor(abk.second, bv, out_d, rb) ||
            ra != rb) {
            return false;
        }
        out.names.push_back(stem);
        out.out_dims.push_back(out_d);
        out.in_dims.push_back(in_d);
        out.ranks.push_back(ra);
        out.scales.push_back(resolve_cassette_scale(
            stem, ra, cfg, top_alpha, top_rslora, top_has_scaling, top_scaling));
        out.a_bufs.push_back(std::move(av));
        out.b_bufs.push_back(std::move(bv));
    }
    out.views.reserve(out.names.size());
    for (size_t i = 0; i < out.names.size(); ++i) {
        LoRATargetFactorView v;
        v.name = out.names[i];
        v.out_dim = out.out_dims[i];
        v.in_dim = out.in_dims[i];
        v.rank = out.ranks[i];
        v.scale = out.scales[i];
        v.a = out.a_bufs[i].data();
        v.b = out.b_bufs[i].data();
        v.b_transposed = false;
        out.views.push_back(std::move(v));
    }

    const auto t0 = std::chrono::steady_clock::now();
    out.cert = certify_factors(out.views, /*v4_depth=*/1, /*w_s=*/1.0, kDefaultMaxNorm);
    out.scan_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return true;
}

void test_real_cassettes() {
    const std::vector<std::string> dirs = {
        "/mnt/models/adapters/cassettes/slot2_v2_realworld_r32",
        "/mnt/models/adapters/cassettes/slot3a_v2_hip_mlsys_r40",
        "/mnt/models/adapters/cassettes/slot3b_v2_math_lean437_r40",
        "/mnt/models/adapters/cassettes/slot1_final_swift_r40_128m",
    };
    std::vector<LoadedDiskCassette> loaded;
    for (const auto& d : dirs) {
        if (!fs::exists(fs::path(d) / "adapter_model.safetensors")) {
            std::printf("[SKIP] cassette absent: %s\n", d.c_str());
            continue;
        }
        LoadedDiskCassette cas;
        const bool ok = load_disk_cassette_ro(d, cas);
        CHECK(ok, "failed to read real cassette %s", d.c_str());
        if (!ok) continue;
        std::printf(
            "[REAL] %s: modules=%zu qkv_leak=%d max_norm=%.6f max_frob=%.6f worst=%s certified=%d reason=%s scan_ms=%.2f\n",
            cas.label.c_str(), cas.cert.modules_scanned, cas.cert.qkv_leak_count,
            cas.cert.max_norm, cas.cert.max_frob, cas.cert.max_norm_module.c_str(),
            cas.cert.certified ? 1 : 0,
            cas.cert.reject_reason.empty() ? "ok" : cas.cert.reject_reason.c_str(),
            cas.scan_ms);
        CHECK(cas.cert.qkv_scan_complete, "real cassette scan complete: %s", cas.label.c_str());
        CHECK(cas.cert.qkv_leak_count == 0, "real cassette must have QKV_LEAK==0: %s", cas.label.c_str());
        CHECK(std::isfinite(cas.cert.max_norm) && cas.cert.max_norm >= 0.0,
              "real cassette norm finite: %s", cas.label.c_str());
        CHECK(cas.cert.certified == (cas.cert.max_norm <= kDefaultMaxNorm),
              "real cassette cert must match max_norm <= 0.18: %s", cas.label.c_str());

        // Injecting a synthetic QKV leak into a real cassette MUST fail closed!
        std::vector<LoRATargetFactorView> poisoned = cas.views;
        std::vector<float> pa(static_cast<size_t>(poisoned[0].rank) * poisoned[0].in_dim, 1e-4f);
        std::vector<float> pb(static_cast<size_t>(poisoned[0].out_dim) * poisoned[0].rank, 1e-4f);
        poisoned.push_back(LoRATargetFactorView{
            "layers.5.attention.wq.weight",
            poisoned[0].out_dim, poisoned[0].in_dim, poisoned[0].rank, 1.0,
            pa.data(), pb.data(), false});
        const auto pcert = certify_factors(poisoned, 1, 1.0, kDefaultMaxNorm);
        CHECK(!pcert.certified && pcert.qkv_leak_count == 1 && pcert.reject_reason == "qkv_leak",
              "poisoned real cassette must fail closed: %s", cas.label.c_str());

        loaded.push_back(std::move(cas));
    }

    ZeroQkvHotswapPolicy pol;
    pol.enabled = true;
    pol.tail_tokens = 512;
    pol.max_norm_threshold = kDefaultMaxNorm;
    pol.born_scale_w_s = 1.0;

    for (size_t i = 0; i < loaded.size(); ++i) {
        for (size_t j = i + 1; j < loaded.size(); ++j) {
            double diff_norm = 0.0;
            std::string worst;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = compute_pair_diff_max_norm(
                loaded[i].views, loaded[j].views, diff_norm, &worst);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(ok, "pair diff ok %s <-> %s", loaded[i].label.c_str(), loaded[j].label.c_str());
            const auto plan = plan_zero_qkv_hotswap(
                loaded[i].cert, loaded[j].cert, 1, 1, 100000, pol, 256, diff_norm);
            std::printf(
                "[PAIR] %s <-> %s: diff_norm=%.6f worst=%s preserve=%d preserve_len=%zu reason=%s ms=%.2f\n",
                loaded[i].label.c_str(), loaded[j].label.c_str(),
                diff_norm, worst.c_str(), plan.preserve_kv ? 1 : 0,
                plan.aligned_preserve_len, plan.reason, ms);
            if (plan.preserve_kv) {
                CHECK(plan.aligned_preserve_len == 99328, "100K W=512 block=256 preserves 99328");
            }
        }
    }
    std::printf("[PASS] Suite 6: real cassettes (%zu loaded)\n", loaded.size());
}

// ============================================================================
// Suite 7: Source wiring contract check
// ============================================================================
void test_source_contracts(const fs::path& nefon_dir) {
    const std::string hpp = read_text_file(nefon_dir / "include/nemochonk_engine.hpp");
    const std::string cu = read_text_file(nefon_dir / "csrc/nemochonk/nemochonk_engine.cu");
    const std::string reg = read_text_file(nefon_dir / "include/settings_registry.hpp");
    CHECK(!hpp.empty() && !cu.empty() && !reg.empty(), "readable engine/settings files");
    CHECK(hpp.find("nemochonk_lora_zero_qkv_hotswap.hpp") != std::string::npos,
          "engine header includes nemochonk_lora_zero_qkv_hotswap.hpp");
    CHECK(cu.find("NEFON_LORA_ZERO_QKV_KV_PRESERVE") == std::string::npos ||
              cu.find("parse_zero_qkv_policy_from_env") != std::string::npos,
          "engine uses parse_zero_qkv_policy_from_env");
    CHECK(cu.find("certify_swift_lora_adapter") != std::string::npos,
          "engine certifies loaded runtime LoRA cartridges");
    CHECK(cu.find("restore_longest_prefix_impl") != std::string::npos,
          "engine supports seed-override restore_longest_prefix_impl");
    CHECK(cu.find("zero_qkv_hotswap_pending_") != std::string::npos,
          "engine tracks pending Zero-QKV hot-swap");
    CHECK(reg.find("NEFON_LORA_ZERO_QKV_KV_PRESERVE") != std::string::npos &&
              reg.find("NEFON_LORA_HOTSWAP_TAIL_TOKENS") != std::string::npos &&
              reg.find("NEFON_LORA_HOTSWAP_MAX_NORM") != std::string::npos,
          "all 3 settings registered in settings_registry.hpp");
    std::printf("[PASS] Suite 7: source contracts\n");
}

} // namespace

int main(int argc, char** argv) {
    test_settings_registry();
    test_env_policy_parser();
    test_exact_norms();
    test_adversarial_gates();
    test_preserve_planner();
    test_real_cassettes();
    if (argc > 1) {
        test_source_contracts(fs::path(argv[1]));
    }
    if (g_fail > 0) {
        std::printf("FAILED: %d/%ld checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("ALL PASSED: %ld checks, 0 failures\n", g_checks);
    return 0;
}
