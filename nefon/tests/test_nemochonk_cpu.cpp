#include "exl3_format.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_lora.hpp"
#include "nemochonk_moe_pool.cuh"
#include "nemochonk_mxfp4_cpu.hpp"
#include "nemochonk_quant.cuh"
#include "serve_cli.hpp"
#include "settings_registry.hpp"
#include "tekken_tokenizer.hpp"
#include "think_budget.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

void skip(const char* msg) {
    std::printf("[SKIP] %s\n", msg);
}

constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

float sigmoid_ref(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

float silu_ref(float x) {
    return x * sigmoid_ref(x);
}

float softplus_ref(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

float clamped_relu2_ref(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        float t = clamp_scale * std::tanh(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

uint8_t pack_e2m1_pair(uint8_t lo, uint8_t hi) {
    return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

float mxfp4_dot_naive_ref(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K)
{
    double sum = 0.0;
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        const float sc = hf::nemochonk::nemochonk_ue8m0_to_f32(w_s_row[g]);
        double gsum = 0.0;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = w_q_row[g * 16 + i];
            const float w0 = kE2M1Lut[b & 0x0Fu];
            const float w1 = kE2M1Lut[(b >> 4) & 0x0Fu];
            gsum += static_cast<double>(w0) * static_cast<double>(x[g * 32 + 2 * i + 0]);
            gsum += static_cast<double>(w1) * static_cast<double>(x[g * 32 + 2 * i + 1]);
        }
        sum += gsum * static_cast<double>(sc);
    }
    return static_cast<float>(sum);
}

std::string make_synthetic_tekken_json() {
    nlohmann::json root;
    root["config"] = {
        {"pattern",
         "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
         "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
         "|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        {"default_num_special_tokens", 1000},
        {"default_vocab_size", 1300},
        {"version", "v15"}
    };
    root["special_tokens"] = nlohmann::json::array({
        {{"rank", 0},  {"token_str", "<unk>"}},
        {{"rank", 1},  {"token_str", "<s>"}},
        {{"rank", 2},  {"token_str", "</s>"}},
        {{"rank", 3},  {"token_str", "[INST]"}},
        {{"rank", 4},  {"token_str", "[/INST]"}},
        {{"rank", 5},  {"token_str", "[AVAILABLE_TOOLS]"}},
        {{"rank", 6},  {"token_str", "[/AVAILABLE_TOOLS]"}},
        {{"rank", 7},  {"token_str", "[TOOL_RESULTS]"}},
        {{"rank", 8},  {"token_str", "[/TOOL_RESULTS]"}},
        {{"rank", 9},  {"token_str", "[TOOL_CALLS]"}},
        {{"rank", 17}, {"token_str", "[SYSTEM_PROMPT]"}},
        {{"rank", 18}, {"token_str", "[/SYSTEM_PROMPT]"}},
        {{"rank", 32}, {"token_str", "[ARGS]"}},
        {{"rank", 34}, {"token_str", "[THINK]"}},
        {{"rank", 35}, {"token_str", "[/THINK]"}},
        {{"rank", 36}, {"token_str", "[MODEL_SETTINGS]"}},
        {{"rank", 37}, {"token_str", "[/MODEL_SETTINGS]"}}
    });
    root["model_settings_builder"] = {
        {"reasoning_effort", {
            {"type", "enum"},
            {"accepts_none", true},
            {"default", "high"},
            {"values", nlohmann::json::array({"none", "low", "high", "max"})}
        }}
    };

    // Single-byte tokens at ranks 0..255 (base64 encoded single bytes or token_str for ASCII),
    // followed by a few multi-byte BPE merges at higher ranks.
    nlohmann::json vocab = nlohmann::json::array();
    auto b64_byte = [](uint8_t byte_val) -> std::string {
        static constexpr char kB64[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out(4, '=');
        out[0] = kB64[(byte_val >> 2) & 0x3F];
        out[1] = kB64[(byte_val & 0x03) << 4];
        return out;
    };
    for (int b = 0; b < 256; ++b) {
        vocab.push_back({{"rank", b}, {"token_bytes", b64_byte(static_cast<uint8_t>(b))}});
    }
    const char* merges[] = {"he", "ll", "lo", "hel", "hell", "hello", " w", "wo", "wor", "worl", "world", " \""};
    int r = 256;
    for (const char* m : merges) {
        vocab.push_back({{"rank", r++}, {"token_str", m}});
    }
    root["vocab"] = std::move(vocab);
    return root.dump();
}

std::string find_real_model_dir(int argc, char** argv) {
    if (argc > 1 && argv[1] && argv[1][0] != '\0') {
        std::error_code ec;
        if (std::filesystem::exists(argv[1], ec)) {
            return argv[1];
        }
    }
    if (const char* env_dir = std::getenv("NEFON_NEMOCHONK_MODEL_DIR")) {
        std::error_code ec;
        if (env_dir[0] != '\0' && std::filesystem::exists(env_dir, ec)) {
            return env_dir;
        }
    }
    const char* default_dir = "/home/hornung/AI/nemochonk/models/NemoChonk-Nano-95B-A7B-Preview";
    std::error_code ec;
    if (std::filesystem::exists(default_dir, ec)) {
        return default_dir;
    }
    return "";
}

// ============================================================================
// 1. NemoChonkConfig Tests
// ============================================================================
void test_nemochonk_config(const std::string& model_dir) {
    using namespace hf::nemochonk;

    // 1a. Synthetic config with nulls, custom dsa.sharing, non-default expert_latent_dim,
    //     gdp.decay.lower_bound, router_bias_space="logit", mtp=null
    {
        const std::string json_str = R"({
            "text_config": {
                "dim": 2048,
                "n_layers": 6,
                "head_dim": 128,
                "hidden_dim": 6144,
                "n_heads": 16,
                "n_kv_heads": 1,
                "vocab_size": 131072,
                "max_seq_len": 65536,
                "ragged_attention": null,
                "hybrid_layer_pattern": "M-M*E*",
                "squared_relu_tanh_clamp_scale": 12.0,
                "gdp": {
                    "n_qk_heads": 8,
                    "n_v_heads": 16,
                    "qk_head_dim": 64,
                    "v_head_dim": 32,
                    "conv_kernel_size": 4,
                    "num_householder": 3,
                    "output_gate": "mamba2",
                    "decay": {
                        "activation": "softplus",
                        "lower_bound": -7.5
                    }
                },
                "dsa": {
                    "topk": 512,
                    "n_heads": 4,
                    "head_dim": 128,
                    "norm_eps": 1e-6,
                    "sharing": "off,off,off,full,off,shared",
                    "fp8_indexer": true,
                    "fp8_kv_cache": true
                },
                "moe": {
                    "num_experts": 64,
                    "num_experts_per_tok": 6,
                    "routed_scale": 2.5,
                    "expert_hidden_dim": 1024,
                    "num_shared_experts": 2,
                    "expert_latent_dim": 512,
                    "expert_latent_rms_norm": false,
                    "shortcut_moe_pos1": true,
                    "renorm_strategy": "WEIGHTS",
                    "router_bias_space": "logit"
                },
                "residual": {
                    "wide_residual": {
                        "num_residuals": 4,
                        "wide_embedding": true,
                        "write_init_scale": 0.02,
                        "retention": { "init": 0.995, "max_forget": 0.2 }
                    }
                },
                "mtp": null
            }
        })";

        NemoChonkConfig c = NemoChonkConfig::parse_params_json_string(json_str);
        check(c.dim == 2048 && c.n_sublayers == 6 && c.max_position_embeddings == 65536,
              "Config synthetic: text_config, n_layers, max_seq_len parsed");
        check(c.num_blocks == 4 && c.num_gdp_layers == 2 && c.num_dsa_layers == 2 &&
                  c.num_dense_layers == 1 && c.num_moe_layers == 1 && c.num_no_ffn_layers == 2,
              "Config synthetic: hybrid_layer_pattern M-M*E* block/layer counts exact");
        check(c.gdp_has_decay_lower_bound && std::fabs(c.gdp_decay_lower_bound + 7.5f) < 1e-6f,
              "Config synthetic: gdp.decay.lower_bound=-7.5 parsed");
        check(c.moe_latent_dim == 512 && !c.moe_latent_rms_norm && c.moe_norm_topk &&
                  c.moe_bias_on_logits && std::fabs(c.moe_routed_scale - 2.5f) < 1e-6f,
              "Config synthetic: non-default expert_latent_dim=512, WEIGHTS, logit bias parsed");
        check(c.num_residuals == 4 && c.wide_embedding &&
                  std::fabs(c.wide_retention_init - 0.995f) < 1e-6f &&
                  std::fabs(c.wide_max_forget - 0.2f) < 1e-6f,
              "Config synthetic: wide_residual retention parsed");
        check(!c.has_mtp && c.mtp_n_layers == 0,
              "Config synthetic: mtp=null disables MTP cleanly");
        check(c.blocks[0].is_gdp && !c.blocks[0].use_sparse &&
                  !c.blocks[2].is_gdp && c.blocks[2].use_sparse && c.blocks[2].has_indexer &&
                  !c.blocks[2].shares_indexer &&
                  !c.blocks[3].is_gdp && c.blocks[3].use_sparse && !c.blocks[3].has_indexer &&
                  c.blocks[3].shares_indexer,
              "Config synthetic: dsa.sharing per-sublayer full vs shared assigned per block");
    }

    // 1b. Null lower_bound, null dsa.sharing, per-block dsa.sharing fallback, error handling
    {
        const std::string json_nulls = R"({
            "n_layers": 4,
            "hybrid_layer_pattern": "M**E",
            "gdp": { "decay": { "activation": "softplus", "lower_bound": null } },
            "dsa": { "topk": 128, "n_heads": 2, "sharing": "off,full,shared" }
        })";
        NemoChonkConfig c = NemoChonkConfig::parse_params_json_string(json_nulls);
        check(!c.gdp_has_decay_lower_bound,
              "Config synthetic: gdp.decay.lower_bound=null disables lower bound");
        check(c.num_blocks == 3 && !c.blocks[1].shares_indexer && c.blocks[1].has_indexer &&
                  c.blocks[2].shares_indexer && !c.blocks[2].has_indexer,
              "Config synthetic: dsa.sharing per-block fallback works when len==blocks.size()");

        bool threw_mismatch = false;
        try {
            NemoChonkConfig::parse_params_json_string(R"({"n_layers": 5, "hybrid_layer_pattern": "M-M-"})");
        } catch (const std::runtime_error&) {
            threw_mismatch = true;
        }
        check(threw_mismatch, "Config synthetic: mismatched n_layers vs hybrid_layer_pattern throws");

        bool threw_bad_sharing = false;
        try {
            NemoChonkConfig::parse_params_json_string(
                R"({"n_layers": 2, "hybrid_layer_pattern": "**", "dsa": {"sharing": "bogus,off"}})");
        } catch (const std::runtime_error&) {
            threw_bad_sharing = true;
        }
        check(threw_bad_sharing, "Config synthetic: invalid dsa.sharing mode throws");
    }

    // 1c. Real params.json check if present
    if (!model_dir.empty()) {
        const std::string ppath = model_dir + "/params.json";
        std::error_code ec;
        if (std::filesystem::exists(ppath, ec)) {
            NemoChonkConfig c = NemoChonkConfig::parse_params_json(model_dir);
            check(c.num_blocks == 40 && c.n_sublayers == 72,
                  "Real params.json: 40 blocks, 72 sublayers");
            check(c.num_gdp_layers == 32 && c.num_dsa_layers == 8,
                  "Real params.json: 32 GDP layers, 8 DSA layers");
            check(c.num_moe_layers == 28 && c.num_dense_layers == 4 && c.num_no_ffn_layers == 8,
                  "Real params.json: 28 MoE, 4 Dense, 8 FfnType::None");
            check(c.dim == 3072 && c.moe_top_k == 10 && c.moe_latent_dim == 768 &&
                      c.num_residuals == 3 && c.gdp_num_householder == 3,
                  "Real params.json: dim=3072, moe_top_k=10, moe_latent_dim=768, num_residuals=3, gdp_num_householder=3");
            bool all_dsa_full = (c.num_dsa_layers == 8);
            int dsa_seen = 0;
            for (const auto& blk : c.blocks) {
                if (!blk.is_gdp) {
                    ++dsa_seen;
                    if (!blk.use_sparse || !blk.has_indexer || blk.shares_indexer) {
                        all_dsa_full = false;
                    }
                }
            }
            check(all_dsa_full && dsa_seen == 8,
                  "Real params.json: all 8 DSA blocks have full indexer (use_sparse=true, has_indexer=true)");
        } else {
            skip("Real params.json not found inside model_dir");
        }
    } else {
        skip("Real NemoChonk model directory not present on disk");
    }
}

// ============================================================================
// 2. MXFP4 CPU Tests
// ============================================================================
void test_mxfp4_cpu() {
    using namespace hf::nemochonk;

    // 2a. E2M1 + UE8M0 bit-exact roundtrip & single-row dot product exactness
    {
        bool e2m1_ok = true;
        for (uint32_t nib = 0; nib < 16; ++nib) {
            if (nemochonk_fp4_e2m1_to_f32(nib) != kE2M1Lut[nib]) {
                e2m1_ok = false;
            }
        }
        check(e2m1_ok, "MXFP4 E2M1 nibble LUT 0..15 exact");

        check(std::fabs(nemochonk_ue8m0_to_f32(127) - 1.0f) == 0.0f &&
                  std::fabs(nemochonk_ue8m0_to_f32(128) - 2.0f) == 0.0f &&
                  std::fabs(nemochonk_ue8m0_to_f32(125) - 0.25f) == 0.0f &&
                  nemochonk_ue8m0_to_f32(0) > 0.0f &&
                  std::isnan(nemochonk_ue8m0_to_f32(255)),
              "MXFP4 UE8M0 scale decode (127->1, 128->2, 125->0.25, 0->2^-127, 255->NaN)");

        const int K = 128; // 4 groups of 32
        std::vector<uint8_t> w_q(K / 2);
        std::vector<uint8_t> w_s(K / 32);
        std::vector<float> x(K);
        for (int g = 0; g < K / 32; ++g) {
            w_s[g] = static_cast<uint8_t>(124 + g * 2); // 0.125, 0.5, 2.0, 8.0
            for (int i = 0; i < 16; ++i) {
                uint8_t lo = static_cast<uint8_t>((g * 5 + i) & 15);
                uint8_t hi = static_cast<uint8_t>((g * 7 + i * 3 + 1) & 15);
                w_q[g * 16 + i] = pack_e2m1_pair(lo, hi);
            }
        }
        for (int k = 0; k < K; ++k) {
            x[k] = std::sin(0.19f * k) * 1.75f - 0.3f * std::cos(0.07f * k);
        }

        const float dot_scalar = mxfp4_vec_dot_scalar(w_q.data(), w_s.data(), x.data(), K);
        const float dot_avx = mxfp4_vec_dot_avx512(w_q.data(), w_s.data(), x.data(), K);
        const float dot_ref = mxfp4_dot_naive_ref(w_q.data(), w_s.data(), x.data(), K);
        const float tol = 1e-5f * std::max(1.0f, std::fabs(dot_ref));
        check(std::fabs(dot_scalar - dot_ref) <= tol,
              "MXFP4 vec_dot_scalar matches naive E2M1*UE8M0 dot reference (<1e-5 rel)");
        check(std::fabs(dot_avx - dot_scalar) <= tol,
              "MXFP4 vec_dot_avx512 matches vec_dot_scalar (<1e-5 rel)");
    }

    // 2b. mxfp4_gemv_avx512 vs mxfp4_gemv_scalar + mxfp4_gemv_cpu
    {
        const int N = 19, K = 160; // non-divisible N, 5 groups of 32
        std::vector<uint8_t> W_q(N * (K / 2));
        std::vector<uint8_t> W_s(N * (K / 32));
        std::vector<float> x(K), y_sc(N), y_avx(N), y_cpu(N);

        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < K / 32; ++g) {
                W_s[n * (K / 32) + g] = static_cast<uint8_t>(125 + ((n + g) % 5));
            }
            for (int i = 0; i < K / 2; ++i) {
                W_q[n * (K / 2) + i] = pack_e2m1_pair(
                    static_cast<uint8_t>((n * 3 + i) & 15),
                    static_cast<uint8_t>((n * 7 + i * 5) & 15));
            }
        }
        for (int k = 0; k < K; ++k) {
            x[k] = std::cos(0.23f * k) * 2.1f;
        }

        mxfp4_gemv_scalar(W_q.data(), W_s.data(), x.data(), y_sc.data(), N, K);
        mxfp4_gemv_avx512(W_q.data(), W_s.data(), x.data(), y_avx.data(), N, K);
        mxfp4_gemv_cpu(W_q.data(), W_s.data(), x.data(), y_cpu.data(), N, K);

        float max_diff = 0.0f;
        for (int n = 0; n < N; ++n) {
            max_diff = std::max(max_diff, std::fabs(y_avx[n] - y_sc[n]));
            max_diff = std::max(max_diff, std::fabs(y_cpu[n] - y_sc[n]));
        }
        check(max_diff < 1e-4f,
              "MXFP4 GEMV AVX512 vs scalar vs dispatch parity (<1e-4)");
    }

    // 2c. MoE W1 + ClampedReLU2 + W2 accumulation (including >50% zeros after ClampedReLU2 & M=4 batch)
    {
        const int M = 4, L = 64, FF = 96, E = 4, K_ACT = 2;
        const float clamp_scale = 16.0f;

        std::vector<std::vector<uint8_t>> w1_q(E, std::vector<uint8_t>(FF * (L / 2)));
        std::vector<std::vector<uint8_t>> w1_s(E, std::vector<uint8_t>(FF * (L / 32)));
        std::vector<std::vector<uint8_t>> w2_q(E, std::vector<uint8_t>(L * (FF / 2)));
        std::vector<std::vector<uint8_t>> w2_s(E, std::vector<uint8_t>(L * (FF / 32)));

        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < FF; ++j) {
                for (int g = 0; g < L / 32; ++g) {
                    w1_s[e][j * (L / 32) + g] = static_cast<uint8_t>(126 + ((e + j + g) % 3));
                }
                // Force >50% of W1 rows (j < 60 out of 96) to have strictly negative E2M1 nibbles (9..15)
                // when paired with positive x, guaranteeing >50% zeros after ClampedReLU2!
                const bool force_neg = (j < 60);
                for (int i = 0; i < L / 2; ++i) {
                    uint8_t lo = force_neg ? static_cast<uint8_t>(9 + ((e + j + i) % 7))
                                           : static_cast<uint8_t>(1 + ((e + j + i) % 7));
                    uint8_t hi = force_neg ? static_cast<uint8_t>(9 + ((e + j + i * 3) % 7))
                                           : static_cast<uint8_t>(1 + ((e + j + i * 3) % 7));
                    w1_q[e][j * (L / 2) + i] = pack_e2m1_pair(lo, hi);
                }
            }
            for (int d = 0; d < L; ++d) {
                for (int g = 0; g < FF / 32; ++g) {
                    w2_s[e][d * (FF / 32) + g] = static_cast<uint8_t>(125 + ((e + d + g) % 4));
                }
                for (int i = 0; i < FF / 2; ++i) {
                    // Leave block 0 mostly non-zero and block 1 partly zeroed to exercise sparse blocks
                    uint8_t lo = (i >= 16 && (d % 2 == 0)) ? 0 : static_cast<uint8_t>((e * 3 + d + i) & 15);
                    uint8_t hi = (i >= 16 && (d % 2 == 0)) ? 0 : static_cast<uint8_t>((e * 5 + d + i * 2) & 15);
                    w2_q[e][d * (FF / 2) + i] = pack_e2m1_pair(lo, hi);
                }
            }
        }

        // Positive activations so force_neg rows produce strictly negative pre-activations -> 0.0f
        std::vector<float> x(M * L);
        for (int m = 0; m < M; ++m) {
            for (int l = 0; l < L; ++l) {
                x[m * L + l] = 0.25f + 0.1f * ((m * 7 + l) % 11);
            }
        }

        const int tok_experts[M][K_ACT] = {{0, 2}, {1, 3}, {0, 3}, {2, 1}};
        const float tok_weights[M][K_ACT] = {{1.8f, 1.36f}, {2.1f, 1.06f}, {0.9f, 2.26f}, {1.58f, 1.58f}};

        float max_err = 0.0f;
        float max_rel = 0.0f;
        int total_inter = 0;
        int zero_inter = 0;

        for (int m = 0; m < M; ++m) {
            std::vector<float> inter_all(K_ACT * FF, 0.0f);
            std::vector<const uint8_t*> w2q_ptrs(K_ACT), w2s_ptrs(K_ACT);
            for (int k = 0; k < K_ACT; ++k) {
                const int eid = tok_experts[m][k];
                w2q_ptrs[k] = w2_q[eid].data();
                w2s_ptrs[k] = w2_s[eid].data();
                // Split into two row ranges to test j0..j1 slicing too
                mxfp4_moe_w1_clamped_relu2_rows_cpu(
                    w1_q[eid].data(), w1_s[eid].data(),
                    x.data() + m * L, inter_all.data() + k * FF,
                    0, 40, L, clamp_scale);
                mxfp4_moe_w1_clamped_relu2_rows_cpu(
                    w1_q[eid].data(), w1_s[eid].data(),
                    x.data() + m * L, inter_all.data() + k * FF,
                    40, FF, L, clamp_scale);

                for (int j = 0; j < FF; ++j) {
                    ++total_inter;
                    if (inter_all[k * FF + j] == 0.0f) ++zero_inter;
                }
            }

            std::vector<float> y_cpu(L, 0.0f);
            mxfp4_moe_w2_accum_rows_cpu(
                w2q_ptrs.data(), w2s_ptrs.data(),
                tok_weights[m], inter_all.data(), K_ACT,
                y_cpu.data(), 0, 32, L, FF);
            mxfp4_moe_w2_accum_rows_cpu(
                w2q_ptrs.data(), w2s_ptrs.data(),
                tok_weights[m], inter_all.data(), K_ACT,
                y_cpu.data(), 32, L, L, FF);

            // Independent naive scalar reference
            for (int d = 0; d < L; ++d) {
                double ref = 0.0;
                for (int k = 0; k < K_ACT; ++k) {
                    const int eid = tok_experts[m][k];
                    double acc_k = 0.0;
                    for (int j = 0; j < FF; ++j) {
                        const float pre = mxfp4_dot_naive_ref(
                            w1_q[eid].data() + j * (L / 2),
                            w1_s[eid].data() + j * (L / 32),
                            x.data() + m * L, L);
                        const float act = clamped_relu2_ref(pre, clamp_scale);
                        const int g = j / 32;
                        const int byte_idx = (j % 32) / 2;
                        const uint8_t b = w2_q[eid][d * (FF / 2) + g * 16 + byte_idx];
                        const uint8_t nib = ((j & 1) == 0) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu);
                        const float w2v = kE2M1Lut[nib] * nemochonk_ue8m0_to_f32(w2_s[eid][d * (FF / 32) + g]);
                        acc_k += static_cast<double>(act) * static_cast<double>(w2v);
                    }
                    ref += static_cast<double>(tok_weights[m][k]) * acc_k;
                }
                const float err = std::fabs(y_cpu[d] - static_cast<float>(ref));
                max_err = std::max(max_err, err);
                max_rel = std::max(max_rel, err / std::max(1.0f, static_cast<float>(std::fabs(ref))));
            }
        }

        check(zero_inter * 2 > total_inter,
              "MXFP4 MoE W1 test exercised >50% post-ClampedReLU2 sparsity");
        check(max_rel < 1e-4f,
              "MXFP4 MoE W1+ClampedReLU2+W2 M=4 rows_cpu matches naive scalar reference (<1e-4 rel)");

        // 2d. Fused tile APIs: mxfp4_moe_w1_clamped_relu2_tile_cpu + mxfp4_moe_w2_accum_tile_cpu
        //     with >50% post-ClampedReLU2 zeros (zero-block skipping) & multi-tile splits
        {
            const int eid = 0;
            const float w = 1.75f;
            std::vector<float> h_tile(FF, 0.0f), y_tile(L, 0.0f), y_ref(L, 0.0f);
            mxfp4_moe_w1_clamped_relu2_tile_cpu(
                w1_q[eid].data(), w1_s[eid].data(), x.data(), L, 0, 48, clamp_scale, h_tile.data());
            mxfp4_moe_w1_clamped_relu2_tile_cpu(
                w1_q[eid].data(), w1_s[eid].data(), x.data(), L, 48, FF, clamp_scale, h_tile.data());

            // First 32-element block (j in [0, 32)) and part of second block (j in [32, 60)) are all 0.0f!
            int zero_cnt = 0;
            for (int j = 0; j < FF; ++j) {
                if (h_tile[j] == 0.0f) ++zero_cnt;
            }
            mxfp4_moe_w2_accum_tile_cpu(
                w2_q[eid].data(), w2_s[eid].data(), h_tile.data(), FF, 0, 32, w, y_tile.data());
            mxfp4_moe_w2_accum_tile_cpu(
                w2_q[eid].data(), w2_s[eid].data(), h_tile.data(), FF, 32, L, w, y_tile.data());

            for (int d = 0; d < L; ++d) {
                double acc = 0.0;
                for (int j = 0; j < FF; ++j) {
                    const float pre = mxfp4_dot_naive_ref(
                        w1_q[eid].data() + j * (L / 2), w1_s[eid].data() + j * (L / 32), x.data(), L);
                    const float act = clamped_relu2_ref(pre, clamp_scale);
                    const int g = j / 32, bi = (j % 32) / 2;
                    const uint8_t b = w2_q[eid][d * (FF / 2) + g * 16 + bi];
                    const uint8_t nib = ((j & 1) == 0) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu);
                    const float w2v = kE2M1Lut[nib] * nemochonk_ue8m0_to_f32(w2_s[eid][d * (FF / 32) + g]);
                    acc += static_cast<double>(act) * static_cast<double>(w2v);
                }
                y_ref[d] = static_cast<float>(w * acc);
            }
            float tile_rel = 0.0f;
            for (int d = 0; d < L; ++d) {
                tile_rel = std::max(tile_rel, std::fabs(y_tile[d] - y_ref[d]) / std::max(1.0f, std::fabs(y_ref[d])));
            }
            check(zero_cnt * 2 > FF && tile_rel < 1e-4f,
                  "MXFP4 MoE tile_cpu (w1_clamped_relu2_tile + w2_accum_tile, >50% zeros) matches scalar ref");

            // Also verify mxfp4_moe_expert_tile_cpu split across unaligned row ranges
            std::vector<float> h_exp_buf(FF, 0.0f), y_exp_tile(L, 0.0f);
            mxfp4_moe_expert_tile_cpu(
                w1_q[eid].data(), w1_s[eid].data(), w2_q[eid].data(), w2_s[eid].data(),
                x.data(), L, FF, clamp_scale, w, 0, 10, h_exp_buf.data(), y_exp_tile.data());
            mxfp4_moe_expert_tile_cpu(
                w1_q[eid].data(), w1_s[eid].data(), w2_q[eid].data(), w2_s[eid].data(),
                x.data(), L, FF, clamp_scale, w, 10, 80, h_exp_buf.data(), y_exp_tile.data());
            mxfp4_moe_expert_tile_cpu(
                w1_q[eid].data(), w1_s[eid].data(), w2_q[eid].data(), w2_s[eid].data(),
                x.data(), L, FF, clamp_scale, w, 80, FF, h_exp_buf.data(), y_exp_tile.data());
            float exp_tile_rel = 0.0f;
            for (int d = 0; d < L; ++d) {
                exp_tile_rel = std::max(exp_tile_rel,
                    std::fabs(y_exp_tile[d] - y_ref[d]) / std::max(1.0f, std::fabs(y_ref[d])));
            }
            check(exp_tile_rel < 1e-4f,
                  "MXFP4 MoE expert_tile_cpu across unaligned row splits matches scalar ref");
        }

        // 2e. Batched M=4 mxfp4_moe_expert_batch_cpu vs per-token rows_cpu
        {
            const int eid = 1;
            const float batch_weights[M] = {1.1f, 0.0f, 2.3f, 0.85f};
            std::vector<float> y_batch(M * L, 0.0f), y_rows(M * L, 0.0f);
            mxfp4_moe_expert_batch_cpu(
                w1_q[eid].data(), w1_s[eid].data(), w2_q[eid].data(), w2_s[eid].data(),
                x.data(), batch_weights, M, L, FF, clamp_scale, y_batch.data());

            for (int m = 0; m < M; ++m) {
                std::vector<float> inter(FF, 0.0f);
                mxfp4_moe_w1_clamped_relu2_rows_cpu(
                    w1_q[eid].data(), w1_s[eid].data(), x.data() + m * L,
                    inter.data(), 0, FF, L, clamp_scale);
                const uint8_t* w2q_p = w2_q[eid].data();
                const uint8_t* w2s_p = w2_s[eid].data();
                mxfp4_moe_w2_accum_rows_cpu(
                    &w2q_p, &w2s_p, &batch_weights[m], inter.data(), 1,
                    y_rows.data() + m * L, 0, L, L, FF);
            }
            float batch_diff = 0.0f;
            float batch_rel = 0.0f;
            for (int i = 0; i < M * L; ++i) {
                const float d = std::fabs(y_batch[i] - y_rows[i]);
                batch_diff = std::max(batch_diff, d);
                batch_rel = std::max(batch_rel, d / std::max(1.0f, std::fabs(y_rows[i])));
            }
            check(batch_rel < 1e-4f,
                  "MXFP4 MoE M=4 mxfp4_moe_expert_batch_cpu matches per-token rows_cpu (<1e-4 rel)");
            (void)batch_diff;
        }
    }

    // 2f. mxfp4_moe_w2_* with 85% zero intermediate rows (sub-block zero-skip vs scalar ref)
    {
        const int L_sp = 128, FF_sp = 512, E_sp = 2;
        std::vector<std::vector<uint8_t>> w2q(E_sp, std::vector<uint8_t>(L_sp * (FF_sp / 2)));
        std::vector<std::vector<uint8_t>> w2s(E_sp, std::vector<uint8_t>(L_sp * (FF_sp / 32)));
        for (int e = 0; e < E_sp; ++e) {
            for (int d = 0; d < L_sp; ++d) {
                for (int g = 0; g < FF_sp / 32; ++g) {
                    w2s[e][d * (FF_sp / 32) + g] = static_cast<uint8_t>(125 + ((e + d + g) % 4));
                }
                for (int i = 0; i < FF_sp / 2; ++i) {
                    w2q[e][d * (FF_sp / 2) + i] = pack_e2m1_pair(
                        static_cast<uint8_t>((e * 5 + d + i) & 15),
                        static_cast<uint8_t>((e * 7 + d + i * 3) & 15));
                }
            }
        }

        // Set 436/512 (~85.2%) intermediate entries to exact 0.0f across whole 32-blocks & partial blocks
        std::vector<float> inter(E_sp * FF_sp, 0.0f);
        int zero_cnt = 0;
        for (int e = 0; e < E_sp; ++e) {
            for (int j = 0; j < FF_sp; ++j) {
                if (j < 64 || (j >= 256 && j < 268)) {
                    inter[e * FF_sp + j] = 0.4f + 0.9f * std::fabs(std::sin(0.13f * (e * FF_sp + j)));
                } else {
                    ++zero_cnt;
                }
            }
        }

        const uint8_t* w2q_ptrs[E_sp] = {w2q[0].data(), w2q[1].data()};
        const uint8_t* w2s_ptrs[E_sp] = {w2s[0].data(), w2s[1].data()};
        const float w_sp[E_sp] = {1.4f, 0.85f};
        std::vector<float> y_rows(L_sp, 0.0f), y_tile(L_sp, 0.0f), y_ref(L_sp, 0.0f);

        mxfp4_moe_w2_accum_rows_cpu(
            w2q_ptrs, w2s_ptrs, w_sp, inter.data(), E_sp, y_rows.data(), 0, L_sp, L_sp, FF_sp);
        for (int e = 0; e < E_sp; ++e) {
            mxfp4_moe_w2_accum_tile_cpu(
                w2q[e].data(), w2s[e].data(), inter.data() + e * FF_sp,
                FF_sp, 0, L_sp, w_sp[e], y_tile.data());
        }

        float rows_rel = 0.0f, tile_rel = 0.0f;
        for (int d = 0; d < L_sp; ++d) {
            double ref = 0.0;
            for (int e = 0; e < E_sp; ++e) {
                const float dot = mxfp4_dot_naive_ref(
                    w2q[e].data() + d * (FF_sp / 2),
                    w2s[e].data() + d * (FF_sp / 32),
                    inter.data() + e * FF_sp,
                    FF_sp);
                ref += static_cast<double>(w_sp[e]) * static_cast<double>(dot);
            }
            y_ref[d] = static_cast<float>(ref);
            const float denom = std::max(1.0f, std::fabs(y_ref[d]));
            rows_rel = std::max(rows_rel, std::fabs(y_rows[d] - y_ref[d]) / denom);
            tile_rel = std::max(tile_rel, std::fabs(y_tile[d] - y_ref[d]) / denom);
        }
        check(zero_cnt * 100 >= E_sp * FF_sp * 85 && rows_rel < 1e-4f && tile_rel < 1e-4f,
              "MXFP4 MoE w2_accum_rows_cpu & w2_accum_tile_cpu (85% zero-skip) match scalar ref (<1e-4 rel)");
    }
}

// ============================================================================
// 3. MXFP8 Quantization CPU Tests
// ============================================================================
void test_mxfp8_quant_cpu() {
    using namespace hf::nemochonk;

    // 3a. FP8 E4M3FN & BF16 scalar helper checks
    {
        check(nemochonk_f32_to_fp8_e4m3fn_rtne(0.0f) == 0x00 &&
                  nemochonk_f32_to_fp8_e4m3fn_rtne(448.0f) == 0x7E &&
                  nemochonk_f32_to_fp8_e4m3fn_rtne(1000.0f) == 0x7E &&
                  nemochonk_f32_to_fp8_e4m3fn_rtne(-1000.0f) == 0xFE &&
                  (nemochonk_f32_to_fp8_e4m3fn_rtne(std::nanf("")) & 0x7F) == 0x7F,
              "FP8 E4M3FN RTNE encodes 0, 448 saturation, and NaN accurately");
        check(std::fabs(nemochonk_fp8_e4m3fn_to_f32(0x38) - 1.0f) == 0.0f &&
                  std::fabs(nemochonk_fp8_e4m3fn_to_f32(0x01) - (1.0f / 512.0f)) == 0.0f &&
                  std::isnan(nemochonk_fp8_e4m3fn_to_f32(0x7F)),
              "FP8 E4M3FN decode handles 1.0, smallest subnormal 2^-9, and NaN");

        const float bf_vals[] = {0.0f, -1.5f, 3.25f, 128.0f, -0.0078125f};
        bool bf_ok = true;
        for (float v : bf_vals) {
            if (std::fabs(nemochonk_bf16_bits_to_f32(nemochonk_f32_to_bf16_bits(v)) - v) > 1e-6f) {
                bf_ok = false;
            }
        }
        check(bf_ok, "BF16 bits roundtrip exact for binary-representable floats");
    }

    // 3b. quantize_bf16_with_qscale_to_mxfp8_cpu
    {
        const int N = 4, K = 64, ng = K / 32;
        std::vector<uint16_t> w_bf16(N * K);
        std::vector<float> qscale(N * ng);
        std::vector<uint8_t> out_fp8(N * K), out_e8(N * ng);

        for (int n = 0; n < N; ++n) {
            qscale[n * ng + 0] = 0.0625f; // 2^-4 -> exp 123
            qscale[n * ng + 1] = 0.3f;    // non-pow2 -> rounds UP to 0.5f (exp 126)
            for (int k = 0; k < K; ++k) {
                const float sc = (k < 32) ? 0.0625f : 0.5f;
                const float val = sc * (static_cast<float>((k % 15) - 7) * 2.0f + 0.5f * ((n & 1) ? -1.0f : 1.0f));
                w_bf16[n * K + k] = nemochonk_f32_to_bf16_bits(val);
            }
        }

        quantize_bf16_with_qscale_to_mxfp8_cpu(
            w_bf16.data(), qscale.data(), out_fp8.data(), out_e8.data(), N, K);

        bool scales_ok = true;
        float max_rel_err = 0.0f;
        for (int n = 0; n < N; ++n) {
            if (out_e8[n * ng + 0] != 123 || out_e8[n * ng + 1] != 126) {
                scales_ok = false;
            }
            for (int k = 0; k < K; ++k) {
                const float orig = nemochonk_bf16_bits_to_f32(w_bf16[n * K + k]);
                const float deq = nemochonk_fp8_e4m3fn_to_f32(out_fp8[n * K + k]) *
                                  nemochonk_ue8m0_to_f32(out_e8[n * ng + k / 32]);
                const float denom = std::max(std::fabs(orig), 1e-6f);
                max_rel_err = std::max(max_rel_err, std::fabs(deq - orig) / denom);
            }
        }
        check(scales_ok && max_rel_err < 0.08f,
              "quantize_bf16_with_qscale_to_mxfp8_cpu UE8M0 & dequant accuracy (<8% rel err)");
    }

    // 3c. quantize_bf16_online_to_mxfp8_cpu (including zero block & large dynamic range)
    {
        const int N = 4, K = 96, ng = K / 32;
        std::vector<uint16_t> w_bf16(N * K, 0);
        std::vector<uint8_t> out_fp8(N * K), out_e8(N * ng);

        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < 32; ++k) {
                const float v = std::sin(0.21f * (n * 32 + k)) * 120.0f;
                w_bf16[n * K + k] = nemochonk_f32_to_bf16_bits(v);
            }
            // Block 1: all zeros -> out_e8 == 1, out_fp8 == 0
            // Block 2: small values around 0.25
            for (int k = 64; k < 96; ++k) {
                const float v = std::cos(0.17f * (n * 32 + k)) * 0.25f;
                w_bf16[n * K + k] = nemochonk_f32_to_bf16_bits(v);
            }
        }

        quantize_bf16_online_to_mxfp8_cpu(w_bf16.data(), out_fp8.data(), out_e8.data(), N, K);

        bool zero_blk_ok = true;
        float max_rel_err = 0.0f;
        for (int n = 0; n < N; ++n) {
            if (out_e8[n * ng + 1] != 1) zero_blk_ok = false;
            for (int k = 32; k < 64; ++k) {
                if (nemochonk_fp8_e4m3fn_to_f32(out_fp8[n * K + k]) != 0.0f) zero_blk_ok = false;
            }
            for (int k = 0; k < K; ++k) {
                const float orig = nemochonk_bf16_bits_to_f32(w_bf16[n * K + k]);
                const float deq = nemochonk_fp8_e4m3fn_to_f32(out_fp8[n * K + k]) *
                                  nemochonk_ue8m0_to_f32(out_e8[n * ng + k / 32]);
                if (std::fabs(orig) > 0.05f) {
                    max_rel_err = std::max(max_rel_err, std::fabs(deq - orig) / std::fabs(orig));
                }
            }
        }
        check(zero_blk_ok && max_rel_err < 0.08f,
              "quantize_bf16_online_to_mxfp8_cpu zero-block & multi-range accuracy (<8% rel err)");
    }
}

// ============================================================================
// 4. cpu_ref Primitives Tests
// ============================================================================
void test_cpu_ref_primitives() {
    using namespace hf::nemochonk;

    // 4a. Wide Residual 3-stream init / read / write / retention (init=0.999, max_forget=0.1)
    //     + fused wide_res_read_rmsnorm_cpu vs separate read + rmsnorm_f32_cpu
    {
        const int M = 3, H = 64, num_res = 3;
        const float max_forget = 0.1f, eps = 1e-5f;
        std::vector<float> emb(M * H), streams(M * num_res * H);
        std::vector<float> upd1(M * H), upd2(M * H);
        std::vector<float> write_logit = {-0.5f, 0.2f, 1.1f};
        // retention_logit = log(99) gives 1 - 0.1 * sigmoid(-log(99)) = 1 - 0.1/100 = 0.999
        std::vector<float> ret_logit = {std::log(99.0f), 0.0f, -2.0f};
        std::vector<float> read_logit1 = {0.7f, -0.3f, 1.2f};
        std::vector<float> read_logit2 = {-1.0f, 0.5f, 0.1f};
        std::vector<float> norm_w1(H), norm_w2(H);

        for (int i = 0; i < M * H; ++i) {
            emb[i] = std::sin(0.13f * i) * 1.4f;
            upd1[i] = std::cos(0.19f * i) * 0.6f;
            upd2[i] = std::sin(0.31f * i) * 0.4f;
        }
        for (int d = 0; d < H; ++d) {
            norm_w1[d] = 0.8f + 0.01f * d;
            norm_w2[d] = 1.2f - 0.005f * d;
        }

        cpu_ref::wide_res_init_cpu(emb.data(), streams.data(), M, H, num_res);
        bool init_ok = true;
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < num_res; ++s) {
                for (int d = 0; d < H; ++d) {
                    if (streams[(m * num_res + s) * H + d] != emb[m * H + d]) init_ok = false;
                }
            }
        }
        check(init_ok, "WideRes init broadcasts emb across all 3 streams");

        std::vector<float> streams_ref = streams;
        cpu_ref::wide_res_write_cpu(
            streams.data(), upd1.data(), upd2.data(),
            write_logit.data(), ret_logit.data(), max_forget, M, H, num_res);

        // Verify exact retention formula (including s=0 retention == 0.999)
        const float ret0 = 1.0f - max_forget * sigmoid_ref(-ret_logit[0]);
        check(std::fabs(ret0 - 0.999f) < 1e-6f,
              "WideRes retention_logit=ln(99) yields exact 0.999 retention with max_forget=0.1");

        float write_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < num_res; ++s) {
                const float w_s = 2.0f * sigmoid_ref(write_logit[s]);
                const float ret_s = 1.0f - max_forget * sigmoid_ref(-ret_logit[s]);
                for (int d = 0; d < H; ++d) {
                    const float u = upd1[m * H + d] + upd2[m * H + d];
                    const float expected = emb[m * H + d] * ret_s + u * w_s;
                    write_err = std::max(write_err, std::fabs(streams[(m * num_res + s) * H + d] - expected));
                }
            }
        }
        check(write_err < 1e-6f, "WideRes write_cpu matches retention + update formula (<1e-6)");

        // Separate wide_res_read + rmsnorm_f32_cpu vs fused wide_res_read_rmsnorm_cpu
        std::vector<float> read_buf(M * H, 0.0f), sep_out(M * H), fused_out(M * H);
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (int s = 0; s < num_res; ++s) {
                    acc += sigmoid_ref(read_logit1[s]) * streams[(m * num_res + s) * H + d];
                }
                read_buf[m * H + d] = acc;
            }
        }
        cpu_ref::rmsnorm_f32_cpu(read_buf.data(), norm_w1.data(), sep_out.data(), M, H, eps);
        cpu_ref::wide_res_read_rmsnorm_cpu(
            streams.data(), read_logit1.data(), norm_w1.data(), fused_out.data(), M, H, num_res, eps);
        std::vector<float> alias_out(M * H);
        cpu_ref::wide_res_read_rmsnorm(
            streams.data(), read_logit1.data(), norm_w1.data(), alias_out.data(), M, num_res, H, eps);

        float read_err = 0.0f;
        float alias_err = 0.0f;
        for (int i = 0; i < M * H; ++i) {
            read_err = std::max(read_err, std::fabs(fused_out[i] - sep_out[i]));
            alias_err = std::max(alias_err, std::fabs(alias_out[i] - fused_out[i]));
        }
        check(read_err < 1e-6f && alias_err == 0.0f,
              "WideRes fused wide_res_read_rmsnorm(_cpu) matches separate read + rmsnorm (<1e-6)");

        // Also test write_and_dual_read_rmsnorm_cpu vs sequential write + 2 reads
        std::vector<float> streams_dual = streams_ref;
        std::vector<float> dual1(M * H), dual2(M * H), seq1(M * H), seq2(M * H);
        cpu_ref::wide_res_write_and_dual_read_rmsnorm_cpu(
            streams_dual.data(), upd1.data(), upd2.data(),
            write_logit.data(), ret_logit.data(), max_forget,
            read_logit1.data(), norm_w1.data(), dual1.data(),
            read_logit2.data(), norm_w2.data(), dual2.data(),
            M, H, num_res, eps);
        cpu_ref::wide_res_read_rmsnorm_cpu(
            streams.data(), read_logit1.data(), norm_w1.data(), seq1.data(), M, H, num_res, eps);
        cpu_ref::wide_res_read_rmsnorm_cpu(
            streams.data(), read_logit2.data(), norm_w2.data(), seq2.data(), M, H, num_res, eps);
        float dual_err = 0.0f;
        for (int i = 0; i < M * H; ++i) {
            dual_err = std::max(dual_err, std::fabs(dual1[i] - seq1[i]));
            dual_err = std::max(dual_err, std::fabs(dual2[i] - seq2[i]));
        }
        check(dual_err < 1e-6f,
              "WideRes wide_res_write_and_dual_read_rmsnorm_cpu matches sequential write + 2 reads");
    }

    // 4b. Clamped ReLU²: (clamp_scale * tanh(max(0, v) / clamp_scale))^2
    {
        std::vector<float> vals = {-5.0f, -0.01f, 0.0f, 0.5f, 4.0f, 16.0f, 64.0f, 200.0f};
        std::vector<float> got = vals;
        cpu_ref::clamped_relu2_cpu(got.data(), got.size(), 16.0f);
        float max_err = 0.0f;
        for (size_t i = 0; i < vals.size(); ++i) {
            const float ref = clamped_relu2_ref(vals[i], 16.0f);
            max_err = std::max(max_err, std::fabs(got[i] - ref));
            max_err = std::max(max_err, std::fabs(nemochonk_clamped_relu2(vals[i], 16.0f) - ref));
        }
        check(got[0] == 0.0f && got[1] == 0.0f && got[2] == 0.0f &&
                  got.back() < 256.01f && got.back() > 255.9f && max_err < 1e-5f,
              "Clamped ReLU2 matches (16*tanh(max(0,x)/16))^2 and saturates at 256");

        std::vector<float> unclamped = {-2.0f, 3.0f};
        cpu_ref::clamped_relu2_cpu(unclamped.data(), unclamped.size(), 0.0f);
        check(unclamped[0] == 0.0f && std::fabs(unclamped[1] - 9.0f) < 1e-6f,
              "Clamped ReLU2 with clamp_scale<=0 falls back to standard ReLU2");
    }

    // 4c. GDP Conv1d+SiLU + Gates + Householder-3 vs 3-step expanded naive matrix update + Mamba2 gate-first norm
    {
        const int M = 3, H_QK = 2, H_V = 4, DK = 16, DV = 8, R = 3, conv_k = 4;
        const int q_dim = H_QK * DK;
        const int k_dim = H_QK * R * DK;
        const int v_dim = H_V * R * DV;
        const int C = q_dim + k_dim + v_dim;

        std::vector<float> qkv(M * C), conv_w(C * conv_k), conv_state(C * (conv_k - 1), 0.0f);
        for (int i = 0; i < M * C; ++i) qkv[i] = std::sin(0.11f * i) * 0.9f;
        for (int i = 0; i < C * conv_k; ++i) conv_w[i] = std::cos(0.17f * i) * 0.35f;

        std::vector<float> qkv_prefill = qkv;
        std::vector<float> state_prefill = conv_state;
        std::vector<float> conv_hist((M - 1) * C * (conv_k - 1), 0.0f);
        cpu_ref::gdp_conv1d_silu_cpu(
            qkv_prefill.data(), conv_w.data(), state_prefill.data(),
            M, C, conv_k, conv_hist.data(), static_cast<size_t>(C * (conv_k - 1)));

        // Step-by-step M=1 calls must match prefill M=3 bit-for-bit
        std::vector<float> qkv_step = qkv;
        std::vector<float> state_step = conv_state;
        for (int m = 0; m < M; ++m) {
            cpu_ref::gdp_conv1d_silu_cpu(
                qkv_step.data() + m * C, conv_w.data(), state_step.data(), 1, C, conv_k);
        }
        float conv_err = 0.0f;
        for (int i = 0; i < M * C; ++i) conv_err = std::max(conv_err, std::fabs(qkv_prefill[i] - qkv_step[i]));
        for (size_t i = 0; i < state_step.size(); ++i) {
            conv_err = std::max(conv_err, std::fabs(state_prefill[i] - state_step[i]));
        }
        check(conv_err < 1e-6f, "GDP conv1d+SiLU prefill M=3 matches step-by-step decode M=1");

        // Gates
        std::vector<float> decay_raw(M * H_V), beta_raw(M * H_V * R), a_log(H_V), dt_bias(H_V);
        std::vector<float> g_out(M * H_V), beta_out(M * H_V * R), g_lb(M * H_V);
        for (int i = 0; i < M * H_V; ++i) decay_raw[i] = -3.0f + 1.5f * i;
        for (int i = 0; i < M * H_V * R; ++i) beta_raw[i] = std::sin(0.29f * i);
        for (int h = 0; h < H_V; ++h) {
            a_log[h] = -0.5f + 0.2f * h;
            dt_bias[h] = 0.3f * h;
        }
        cpu_ref::gdp_compute_gates_cpu(
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            false, -10.0f, g_out.data(), beta_out.data(), M, H_V, R);
        cpu_ref::gdp_compute_gates_cpu(
            decay_raw.data(), beta_raw.data(), a_log.data(), dt_bias.data(),
            true, -1.5f, g_lb.data(), beta_out.data(), M, H_V, R);
        bool gates_ok = true;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H_V; ++h) {
                const float raw = decay_raw[m * H_V + h] + dt_bias[h];
                const float ref = -std::exp(a_log[h]) * softplus_ref(raw);
                if (std::fabs(g_out[m * H_V + h] - ref) > 1e-6f) gates_ok = false;
                if (std::fabs(g_lb[m * H_V + h] - std::max(ref, -1.5f)) > 1e-6f) gates_ok = false;
            }
        }
        check(gates_ok, "GDP compute_gates matches -exp(a_log)*softplus(raw+dt_bias) and lower_bound");

        // Householder-3 recurrence vs 3-step expanded naive matrix update:
        //   S <- exp(g) * S
        //   for u=0..2: S <- S * (I - beta_u * k_u * k_u^T) + beta_u * v_u * k_u^T
        //   out = S * (q_hat / sqrt(DK))
        std::vector<float> state_gdp(H_V * DV * DK, 0.0f);
        std::vector<float> state_naive(H_V * DV * DK, 0.0f);
        std::vector<float> out_gdp(M * H_V * DV, 0.0f);
        std::vector<float> state_hist((M - 1) * H_V * DV * DK, 0.0f);

        cpu_ref::gdp_recurrence_h3_cpu(
            qkv_prefill.data(), g_out.data(), beta_out.data(),
            state_gdp.data(), out_gdp.data(), M, H_QK, H_V, DK, DV, R,
            state_hist.data(), static_cast<size_t>(H_V * DV * DK));

        float hh_err = 0.0f;
        float hist_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* row = qkv_prefill.data() + m * C;
            for (int h = 0; h < H_V; ++h) {
                const int h_qk = (h * H_QK) / H_V;
                float* S = state_naive.data() + h * DV * DK;
                const float g_exp = std::exp(g_out[m * H_V + h]);
                for (int idx = 0; idx < DV * DK; ++idx) S[idx] *= g_exp;

                for (int u = 0; u < R; ++u) {
                    const float* kp = row + q_dim + (h_qk * R + u) * DK;
                    const float* vp = row + q_dim + k_dim + (h * R + u) * DV;
                    const float beta_u = beta_out[(m * H_V + h) * R + u];
                    double ksq = 0.0;
                    for (int j = 0; j < DK; ++j) ksq += kp[j] * kp[j];
                    const float kinv = 1.0f / std::sqrt(static_cast<float>(ksq) + 1e-6f);
                    std::vector<float> kh(DK);
                    for (int j = 0; j < DK; ++j) kh[j] = kp[j] * kinv;

                    // Explicit matrix update: S_new[i,j] = sum_l S[i,l]*(delta_lj - beta_u*kh[l]*kh[j]) + beta_u*vp[i]*kh[j]
                    std::vector<float> S_new(DV * DK, 0.0f);
                    for (int i = 0; i < DV; ++i) {
                        for (int j = 0; j < DK; ++j) {
                            double acc = 0.0;
                            for (int l = 0; l < DK; ++l) {
                                const float mat = ((l == j) ? 1.0f : 0.0f) - beta_u * kh[l] * kh[j];
                                acc += static_cast<double>(S[i * DK + l]) * static_cast<double>(mat);
                            }
                            S_new[i * DK + j] = static_cast<float>(acc) + beta_u * vp[i] * kh[j];
                        }
                    }
                    std::copy(S_new.begin(), S_new.end(), S);
                }

                const float* qp = row + h_qk * DK;
                double qsq = 0.0;
                for (int j = 0; j < DK; ++j) qsq += qp[j] * qp[j];
                const float qinv = (1.0f / std::sqrt(static_cast<float>(qsq) + 1e-6f)) / std::sqrt(static_cast<float>(DK));
                for (int i = 0; i < DV; ++i) {
                    float op = 0.0f;
                    for (int j = 0; j < DK; ++j) op += S[i * DK + j] * (qp[j] * qinv);
                    hh_err = std::max(hh_err, std::fabs(out_gdp[(m * H_V + h) * DV + i] - op));
                }

                if (m < M - 1) {
                    const float* sh = state_hist.data() + m * H_V * DV * DK + h * DV * DK;
                    for (int idx = 0; idx < DV * DK; ++idx) {
                        hist_err = std::max(hist_err, std::fabs(sh[idx] - S[idx]));
                    }
                }
            }
        }
        check(hh_err < 1e-5f && hist_err < 1e-5f,
              "GDP Householder-3 recurrence & state_hist match 3-step expanded matrix update (<1e-5)");

        // Mamba2 gate-first norm ordering: norm(out * silu(gate)) != silu(gate) * norm(out)
        std::vector<float> z_gate(M * H_V * DV), o_norm_w(H_V * DV);
        for (size_t i = 0; i < z_gate.size(); ++i) z_gate[i] = -1.5f + 0.1f * static_cast<float>(i % 29);
        for (size_t i = 0; i < o_norm_w.size(); ++i) o_norm_w[i] = 0.7f + 0.03f * static_cast<float>(i % 13);

        std::vector<float> out_gated = out_gdp;
        std::vector<float> out_wrong_order = out_gdp;
        cpu_ref::gdp_mamba2_gate_and_norm_cpu(
            out_gated.data(), z_gate.data(), o_norm_w.data(), M, H_V, DV, 1e-5f);

        float gate_err = 0.0f;
        float order_diff = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H_V; ++h) {
                const int base = (m * H_V + h) * DV;
                std::vector<float> g_first(DV);
                double sq1 = 0.0, sq2 = 0.0;
                for (int d = 0; d < DV; ++d) {
                    g_first[d] = out_wrong_order[base + d] * silu_ref(z_gate[base + d]);
                    sq1 += g_first[d] * g_first[d];
                    sq2 += out_wrong_order[base + d] * out_wrong_order[base + d];
                }
                const float inv1 = 1.0f / std::sqrt(static_cast<float>(sq1 / DV) + 1e-5f);
                const float inv2 = 1.0f / std::sqrt(static_cast<float>(sq2 / DV) + 1e-5f);
                for (int d = 0; d < DV; ++d) {
                    const float ref = g_first[d] * inv1 * o_norm_w[h * DV + d];
                    const float wrong = (out_wrong_order[base + d] * inv2 * o_norm_w[h * DV + d]) *
                                        silu_ref(z_gate[base + d]);
                    gate_err = std::max(gate_err, std::fabs(out_gated[base + d] - ref));
                    order_diff = std::max(order_diff, std::fabs(ref - wrong));
                }
            }
        }
        check(gate_err < 1e-6f && order_diff > 1e-2f,
              "GDP Mamba2 gate-first norm ordering norm(out*silu(z)) verified vs wrong ordering");
    }

    // 4d. DSA Indexer + Sparse MQA (dense topk=2048 & sparse topk < seq_len)
    {
        check(dsa_kv_row_bytes(256) == 528 && dsa_idx_k_row_bytes(128) == 132,
              "DSA cache row byte strides: KV(D=256)==528, IdxK(d=128)==132");

        const int n_heads = 4, D = 256, idx_h = 4, idx_d = 128;
        const int max_seq = 24;
        std::vector<uint8_t> kv_cache(max_seq * dsa_kv_row_bytes(D), 0);
        std::vector<uint8_t> idx_k_cache(max_seq * dsa_idx_k_row_bytes(idx_d), 0);
        std::vector<float> k_norm_w(idx_d), k_norm_b(idx_d);
        for (int d = 0; d < idx_d; ++d) {
            k_norm_w[d] = 0.9f + 0.002f * d;
            k_norm_b[d] = -0.05f + 0.001f * d;
        }

        // Populate 14 tokens into caches
        const int prefill_len = 14;
        std::vector<float> k_in(prefill_len * D), v_in(prefill_len * D), ik_in(prefill_len * idx_d);
        for (int t = 0; t < prefill_len; ++t) {
            for (int d = 0; d < D; ++d) {
                k_in[t * D + d] = std::sin(0.13f * t + 0.07f * d);
                v_in[t * D + d] = std::cos(0.17f * t - 0.05f * d);
            }
            for (int d = 0; d < idx_d; ++d) {
                ik_in[t * idx_d + d] = std::sin(0.23f * t + 0.11f * d) + (t == 2 || t == 9 ? 2.5f : 0.0f);
            }
        }
        cpu_ref::dsa_kv_quant_store_fp8_cpu(k_in.data(), v_in.data(), kv_cache.data(), 0, prefill_len, max_seq, D);
        cpu_ref::dsa_idx_k_quant_store_fp8_cpu(
            ik_in.data(), k_norm_w.data(), k_norm_b.data(), 1e-6f, idx_k_cache.data(), 0, prefill_len, max_seq, idx_d);

        // Case 1: topk = 2048 > seq_len (dense fast path)
        {
            const int M = 2, past_len = 12, topk = 2048;
            std::vector<float> q_in(M * n_heads * D), iq(M * idx_h * idx_d), iw(M * idx_h);
            std::vector<float> iq_prep(M * idx_h * idx_d), iw_scaled(M * idx_h);
            for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::cos(0.09f * i);
            for (size_t i = 0; i < iq.size(); ++i) iq[i] = std::sin(0.15f * i);
            for (size_t i = 0; i < iw.size(); ++i) iw[i] = 1.0f;

            cpu_ref::dsa_idx_q_prepare_cpu(iq.data(), iw.data(), iq_prep.data(), iw_scaled.data(), M, idx_h, idx_d);
            check(std::fabs(iw_scaled[0] - 1.0f / std::sqrt(static_cast<float>(idx_h * idx_d))) < 1e-6f,
                  "DSA idx_q_prepare scales iw by 1/sqrt(idx_h*idx_d)");

            std::vector<int32_t> topk_idx(M * topk, -1), topk_counts(M, 0);
            cpu_ref::dsa_idx_score_topk_cpu(
                iq_prep.data(), iw_scaled.data(), idx_k_cache.data(),
                nullptr, topk_idx.data(), topk_counts.data(), past_len, M, idx_h, idx_d, topk);
            check(topk_counts[0] == 13 && topk_counts[1] == 14,
                  "DSA indexer dense path (topk=2048 > seq_len) sets causal topk_counts");

            std::vector<float> out_dense(M * n_heads * D, 0.0f);
            cpu_ref::dsa_sparse_mqa_cpu(
                q_in.data(), kv_cache.data(), topk_idx.data(), topk_counts.data(),
                out_dense.data(), past_len, M, n_heads, D, topk, 1.0f / std::sqrt(static_cast<float>(D)));
            bool finite_ok = std::all_of(out_dense.begin(), out_dense.end(), [](float v) { return std::isfinite(v); });
            check(finite_ok, "DSA dense MQA output finite");
        }

        // Case 2: topk = 4 < seq_len (sparse selection)
        {
            const int M = 2, past_len = 12, topk = 4;
            std::vector<float> q_in(M * n_heads * D), iq(M * idx_h * idx_d, 0.5f), iw(M * idx_h, 1.0f);
            std::vector<float> iw_scaled(M * idx_h);
            for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::sin(0.07f * i);

            cpu_ref::dsa_idx_q_prepare_cpu(iq.data(), iw.data(), nullptr, iw_scaled.data(), M, idx_h, idx_d);
            std::vector<float> scores(M * (past_len + M), 0.0f);
            std::vector<int32_t> topk_idx(M * topk, -1), topk_counts(M, 0);
            cpu_ref::dsa_idx_score_topk_cpu(
                iq.data(), iw_scaled.data(), idx_k_cache.data(),
                scores.data(), topk_idx.data(), topk_counts.data(), past_len, M, idx_h, idx_d, topk);

            bool sel_ok = (topk_counts[0] == 4 && topk_counts[1] == 4);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < topk; ++k) {
                    const int idx = topk_idx[m * topk + k];
                    if (idx < 0 || idx >= past_len + m + 1) sel_ok = false;
                    // Verify selected scores >= all unselected causal scores
                    for (int j = 0; j < past_len + m + 1; ++j) {
                        bool is_sel = false;
                        for (int kk = 0; kk < topk; ++kk) {
                            if (topk_idx[m * topk + kk] == j) is_sel = true;
                        }
                        if (!is_sel && scores[m * (past_len + M) + j] > scores[m * (past_len + M) + idx] + 1e-6f) {
                            sel_ok = false;
                        }
                    }
                }
            }
            check(sel_ok, "DSA indexer sparse path (topk=4 < seq_len) selects exact causal Top-4");

            std::vector<float> out_sparse(M * n_heads * D, 0.0f);
            cpu_ref::dsa_sparse_mqa_cpu(
                q_in.data(), kv_cache.data(), topk_idx.data(), topk_counts.data(),
                out_sparse.data(), past_len, M, n_heads, D, topk, 1.0f / std::sqrt(static_cast<float>(D)));
            bool finite_ok = std::all_of(out_sparse.begin(), out_sparse.end(), [](float v) { return std::isfinite(v); });
            check(finite_ok, "DSA sparse MQA output over selected Top-4 indices finite");
        }
    }

    // 4e. Latent-MoE shortcut_moe_pos1 + NORMALIZED_SIGMOID router with router_biases + routed_scale
    {
        // Router check (both score-space and logit-space biases)
        const int M = 2, E = 32, K = 10;
        const float routed_scale = 3.16f;
        std::vector<float> logits(M * E), biases(E);
        for (int i = 0; i < M * E; ++i) logits[i] = std::sin(0.31f * i) * 2.5f;
        for (int e = 0; e < E; ++e) biases[e] = 0.4f * std::cos(0.47f * e);

        std::vector<int32_t> ids_score(M * K), ids_logit(M * K);
        std::vector<float> w_score(M * K), w_logit(M * K);
        cpu_ref::router_topk_cpu(logits.data(), biases.data(), false, routed_scale,
                                 ids_score.data(), w_score.data(), M, E, K);
        cpu_ref::router_topk_cpu(logits.data(), biases.data(), true, routed_scale,
                                 ids_logit.data(), w_logit.data(), M, E, K);

        bool router_ok = true;
        for (int m = 0; m < M; ++m) {
            float sum_s = 0.0f, sum_l = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum_s += w_score[m * K + k];
                sum_l += w_logit[m * K + k];
            }
            if (std::fabs(sum_s - routed_scale) > 1e-4f || std::fabs(sum_l - routed_scale) > 1e-4f) {
                router_ok = false;
            }
            // In score-space, weight uses unbiased sigmoid(logits[e]) normalized to routed_scale
            float raw_sum = 0.0f;
            for (int k = 0; k < K; ++k) raw_sum += sigmoid_ref(logits[m * E + ids_score[m * K + k]]);
            for (int k = 0; k < K; ++k) {
                const float exp_w = sigmoid_ref(logits[m * E + ids_score[m * K + k]]) / raw_sum * routed_scale;
                if (std::fabs(w_score[m * K + k] - exp_w) > 1e-5f) router_ok = false;
            }
        }
        check(router_ok,
              "NORMALIZED_SIGMOID router with router_biases (score & logit space) sums to routed_scale=3.16");

        // shortcut_moe_pos1 architecture contract:
        //   - x_sc feeds routed_expert_down_proj -> latent [L] -> MXFP4 experts (w1 -> clamped_relu2 -> w2)
        //   - routed_expert_norm applies AFTER MXFP4 w2
        //   - x_ffn feeds shared_experts + router
        const int H = 64, L = 32, FF = 32, num_res = 3;
        std::vector<float> streams(num_res * H);
        for (int i = 0; i < num_res * H; ++i) streams[i] = std::sin(0.17f * i) * 1.3f;
        std::vector<float> read_sc = {0.8f, -0.4f, 0.2f};
        std::vector<float> read_ffn = {-0.3f, 0.9f, 0.5f};
        std::vector<float> x_sc(H), x_ffn(H), norm_w(H, 1.0f);
        cpu_ref::wide_res_read_rmsnorm_cpu(streams.data(), read_sc.data(), norm_w.data(), x_sc.data(), 1, H, num_res, 1e-5f);
        cpu_ref::wide_res_read_rmsnorm_cpu(streams.data(), read_ffn.data(), norm_w.data(), x_ffn.data(), 1, H, num_res, 1e-5f);

        // Compress x_sc -> latent_in[L] (simple deterministic projection)
        std::vector<float> latent_in(L, 0.0f);
        for (int l = 0; l < L; ++l) {
            latent_in[l] = 0.5f * x_sc[l] - 0.3f * x_sc[L + l];
        }

        // Single MXFP4 routed expert w1/w2
        std::vector<uint8_t> ew1_q(FF * (L / 2)), ew1_s(FF * (L / 32), 127);
        std::vector<uint8_t> ew2_q(L * (FF / 2)), ew2_s(L * (FF / 32), 127);
        for (size_t i = 0; i < ew1_q.size(); ++i) ew1_q[i] = pack_e2m1_pair(2, 3);
        for (size_t i = 0; i < ew2_q.size(); ++i) ew2_q[i] = pack_e2m1_pair(1, 2);

        std::vector<float> inter(FF, 0.0f), w2_out(L, 0.0f), routed_normed(L, 0.0f);
        mxfp4_moe_w1_clamped_relu2_rows_cpu(
            ew1_q.data(), ew1_s.data(), latent_in.data(), inter.data(), 0, FF, L, 16.0f);
        const uint8_t* w2q_p = ew2_q.data();
        const uint8_t* w2s_p = ew2_s.data();
        const float w_scale_one = 3.16f;
        mxfp4_moe_w2_accum_rows_cpu(&w2q_p, &w2s_p, &w_scale_one, inter.data(), 1, w2_out.data(), 0, L, L, FF);

        std::vector<float> post_w(L);
        for (int l = 0; l < L; ++l) post_w[l] = 0.9f + 0.02f * l;
        cpu_ref::rmsnorm_f32_cpu(w2_out.data(), post_w.data(), routed_normed.data(), 1, L, 1e-5f);

        // Verify routed_expert_norm is applied AFTER MXFP4 w2 (so RMS(routed_normed / post_w) == 1)
        double rms = 0.0;
        for (int l = 0; l < L; ++l) {
            const float u = routed_normed[l] / post_w[l];
            rms += u * u;
        }
        rms = std::sqrt(rms / L);
        check(std::fabs(rms - 1.0) < 1e-4,
              "Shortcut-MoE pos1: x_sc -> MXFP4 w2 -> routed_expert_norm (unit RMS after w2)");
        // Verify x_sc and x_ffn remain distinct inputs
        float sc_ffn_diff = 0.0f;
        for (int d = 0; d < H; ++d) sc_ffn_diff += std::fabs(x_sc[d] - x_ffn[d]);
        check(sc_ffn_diff > 1.0f,
              "Shortcut-MoE pos1: x_sc and x_ffn read distinct wide-residual mixtures");
    }

    // 4f. STATETIER Value-Axis INT8 GDP State Quant/Dequant CPU Reference
    {
        const int num_heads = 48, DK = 128, DV = 64;
        const size_t n_elems = static_cast<size_t>(num_heads) * DV * DK;
        const size_t n_scales = static_cast<size_t>(num_heads) * DK;
        std::vector<float> state(n_elems), deq(n_elems);
        std::vector<int8_t> q(n_elems);
        std::vector<float> scales(n_scales);

        for (int h = 0; h < num_heads; ++h) {
            for (int v = 0; v < DV; ++v) {
                const float amp = (v & 1) ? 5.0f : 0.75f;
                for (int k = 0; k < DK; ++k) {
                    const size_t idx = (static_cast<size_t>(h) * DV + v) * DK + k;
                    if (h == 0 && k == 0) {
                        state[idx] = 0.0f;
                    } else if (h == 0 && k == 1) {
                        // Small amplitude <= 3.79e-6 that underflowed to 0 under FP16 scale
                        state[idx] = 1.0e-6f * std::sin(0.31f * v + 0.5f);
                    } else {
                        state[idx] = amp * std::sin(0.09f * h + 0.17f * v + 0.23f * k);
                    }
                }
            }
        }

        cpu_ref::gdp_state_quant_vaxis_i8_cpu(state.data(), q.data(), scales.data(), num_heads, DK, DV);
        cpu_ref::gdp_state_dequant_vaxis_i8_cpu(q.data(), scales.data(), deq.data(), num_heads, DK, DV);

        double l2_diff = 0.0, l2_norm = 0.0;
        float max_err = 0.0f, max_val = 0.0f;
        bool zero_col_ok = true;
        bool tiny_col_ok = (scales[1] > 0.0f);
        for (int v = 0; v < DV; ++v) {
            if (deq[static_cast<size_t>(v) * DK] != 0.0f) zero_col_ok = false;
            const size_t tidx = static_cast<size_t>(v) * DK + 1;
            if (std::fabs(deq[tidx] - state[tidx]) > 2e-8f) tiny_col_ok = false;
        }
        for (size_t i = 0; i < n_elems; ++i) {
            const double d = static_cast<double>(deq[i]) - static_cast<double>(state[i]);
            l2_diff += d * d;
            l2_norm += static_cast<double>(state[i]) * static_cast<double>(state[i]);
            max_err = std::max(max_err, std::fabs(deq[i] - state[i]));
            max_val = std::max(max_val, std::fabs(state[i]));
        }
        const float l2_rel = static_cast<float>(std::sqrt(l2_diff / std::max(l2_norm, 1e-12)));
        const float peak_rel = max_err / std::max(max_val, 1e-6f);
        check(zero_col_ok && tiny_col_ok && l2_rel < 2e-2f && peak_rel < 2e-2f,
              "STATETIER cpu_ref::gdp_state_quant/dequant_vaxis_i8_cpu reconstruction error < 2e-2f");
    }

    // 4g. GDP compute_gates_cpu with decay_shift = -0.5f vs 0.0f
    {
        const int M = 3, H_V = 12, R = 3;
        const size_t n_g = static_cast<size_t>(M) * H_V;
        const size_t n_beta = n_g * R;
        std::vector<float> dec(n_g), braw(n_beta), alog(H_V), dt(H_V);
        for (size_t i = 0; i < n_g; ++i) dec[i] = -1.5f + 0.4f * static_cast<float>(i % 8);
        for (size_t i = 0; i < n_beta; ++i) braw[i] = std::cos(0.19f * i);
        for (int h = 0; h < H_V; ++h) {
            alog[h] = -0.4f + 0.1f * h;
            dt[h] = 0.2f * (h % 5);
        }

        std::vector<float> g_def(n_g), g_zero(n_g), g_shift(n_g);
        std::vector<float> b_def(n_beta), b_zero(n_beta), b_shift(n_beta);
        cpu_ref::gdp_compute_gates_cpu(
            dec.data(), braw.data(), alog.data(), dt.data(), true, -4.0f,
            g_def.data(), b_def.data(), M, H_V, R);
        cpu_ref::gdp_compute_gates_cpu(
            dec.data(), braw.data(), alog.data(), dt.data(), true, -4.0f,
            g_zero.data(), b_zero.data(), M, H_V, R, 0.0f);
        cpu_ref::gdp_compute_gates_cpu(
            dec.data(), braw.data(), alog.data(), dt.data(), true, -4.0f,
            g_shift.data(), b_shift.data(), M, H_V, R, -0.5f);

        float max_g_diff = 0.0f;
        bool lb_ok = true;
        for (size_t i = 0; i < n_g; ++i) {
            max_g_diff = std::max(max_g_diff, std::fabs(g_shift[i] - g_zero[i]));
            if (!std::isfinite(g_shift[i]) || g_shift[i] < -4.0001f) lb_ok = false;
        }
        check(g_def == g_zero && b_def == b_zero && b_shift == b_zero && lb_ok && max_g_diff > 1e-2f,
              "GDP cpu_ref::gdp_compute_gates_cpu decay_shift=0.0f exact & decay_shift=-0.5f shifts gates");
    }
}

// ============================================================================
// 4b. DSA K4V2 CPU Tests (Row Stride, Quantize/Store, Dense & Sparse MQA)
// ============================================================================
void test_dsa_k4v2_cpu() {
    using namespace hf::nemochonk;

    check(dsa_kv_row_bytes_k4v2(256) == 240 && dsa_kv_row_bytes(256) == 528,
          "DSA K4V2 row stride: dsa_kv_row_bytes_k4v2(256)==240 vs FP8==528");
    check(dsa_kv_row_bytes_k4v2(64) == 64,
          "DSA K4V2 row stride: dsa_kv_row_bytes_k4v2(64)==64");

    auto run_case = [](int past_len, int M, int n_heads, int D, int topk, bool sparse, const char* label) {
        const int max_seq = past_len + M;
        const size_t kv_bytes = static_cast<size_t>(max_seq) * dsa_kv_row_stride_k4v2(D); // rows are stored 256 B apart (W39-2)
        std::vector<uint8_t> kv_cache(kv_bytes, 0);

        std::vector<float> k_in(static_cast<size_t>(max_seq) * D);
        std::vector<float> v_in(static_cast<size_t>(max_seq) * D);
        std::vector<float> q_in(static_cast<size_t>(M) * n_heads * D);

        for (int t = 0; t < max_seq; ++t) {
            for (int d = 0; d < D; ++d) {
                k_in[static_cast<size_t>(t) * D + d] =
                    0.5f * std::sin(0.13f * t + 0.07f * d) + 0.2f * std::cos(0.05f * t - 0.11f * d);
                // Smooth shared component + token variation so 2-bit V quantization preserves high cosine sim
                v_in[static_cast<size_t>(t) * D + d] =
                    0.8f * std::cos(0.07f * d) + 0.35f * std::sin(0.17f * t - 0.05f * d);
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int qh = 0; qh < n_heads; ++qh) {
                for (int d = 0; d < D; ++d) {
                    q_in[(static_cast<size_t>(m) * n_heads + qh) * D + d] =
                        0.45f * std::cos(0.11f * (m * n_heads + qh) + 0.07f * d);
                }
            }
        }

        // Split store across prefill (past_len) and decode/chunk (M) to verify past_len offset
        cpu_ref::dsa_kv_quant_store_k4v2_cpu(k_in.data(), v_in.data(), kv_cache.data(), 0, past_len, max_seq, D);
        cpu_ref::dsa_kv_quant_store_k4v2_cpu(
            k_in.data() + static_cast<size_t>(past_len) * D,
            v_in.data() + static_cast<size_t>(past_len) * D,
            kv_cache.data(), past_len, M, max_seq, D);

        std::vector<int32_t> topk_idx(static_cast<size_t>(M) * topk, -1);
        std::vector<int32_t> topk_cnt(M, 0);
        for (int m = 0; m < M; ++m) {
            const int seq_len = past_len + m + 1;
            if (!sparse) {
                topk_cnt[m] = seq_len;
            } else {
                const int n_sel = std::min(topk, seq_len);
                topk_cnt[m] = n_sel;
                for (int k = 0; k < n_sel; ++k) {
                    // Deterministic causal subset across [0, seq_len)
                    topk_idx[static_cast<size_t>(m) * topk + k] = (k * seq_len) / n_sel;
                }
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> out_k4v2(static_cast<size_t>(M) * n_heads * D, 0.0f);
        cpu_ref::dsa_sparse_mqa_k4v2_cpu(
            q_in.data(), kv_cache.data(),
            sparse ? topk_idx.data() : nullptr,
            sparse ? topk_cnt.data() : nullptr,
            out_k4v2.data(), past_len, M, n_heads, D, topk, scale);

        // Exact FP32 attention reference
        std::vector<float> out_fp32(static_cast<size_t>(M) * n_heads * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            const int seq_len = past_len + m + 1;
            std::vector<int> pos_list;
            if (!sparse || seq_len <= topk) {
                pos_list.resize(seq_len);
                std::iota(pos_list.begin(), pos_list.end(), 0);
            } else {
                for (int k = 0; k < topk_cnt[m]; ++k) {
                    const int p = topk_idx[static_cast<size_t>(m) * topk + k];
                    if (p >= 0 && p < seq_len) pos_list.push_back(p);
                }
            }
            for (int qh = 0; qh < n_heads; ++qh) {
                const float* qp = q_in.data() + (static_cast<size_t>(m) * n_heads + qh) * D;
                float* op = out_fp32.data() + (static_cast<size_t>(m) * n_heads + qh) * D;
                std::vector<double> logits(pos_list.size(), 0.0);
                double max_l = -1e300;
                for (size_t i = 0; i < pos_list.size(); ++i) {
                    const float* kp = k_in.data() + static_cast<size_t>(pos_list[i]) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(qp[d] * scale) * static_cast<double>(kp[d]);
                    }
                    logits[i] = dot;
                    max_l = std::max(max_l, dot);
                }
                double sum_e = 0.0;
                for (size_t i = 0; i < logits.size(); ++i) {
                    logits[i] = std::exp(logits[i] - max_l);
                    sum_e += logits[i];
                }
                const double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                for (size_t i = 0; i < pos_list.size(); ++i) {
                    const double pw = logits[i] * inv_s;
                    const float* vp = v_in.data() + static_cast<size_t>(pos_list[i]) * D;
                    for (int d = 0; d < D; ++d) {
                        op[d] += static_cast<float>(pw * static_cast<double>(vp[d]));
                    }
                }
            }
        }

        bool finite_ok = true;
        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < out_k4v2.size(); ++i) {
            if (!std::isfinite(out_k4v2[i])) finite_ok = false;
            const double a = static_cast<double>(out_k4v2[i]);
            const double b = static_cast<double>(out_fp32[i]);
            dot_ab += a * b;
            norm_a += a * a;
            norm_b += b * b;
            max_abs = std::max(max_abs, std::fabs(out_k4v2[i] - out_fp32[i]));
        }
        const double cos_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12);
        const double rel_l2 = std::sqrt([&]() {
            double e = 0.0;
            for (size_t i = 0; i < out_k4v2.size(); ++i) {
                const double d = static_cast<double>(out_k4v2[i]) - static_cast<double>(out_fp32[i]);
                e += d * d;
            }
            return e;
        }() / std::max(norm_b, 1e-12));

        if (!finite_ok || cos_sim <= 0.99 || max_abs >= 0.25f || rel_l2 >= 0.15) {
            std::fprintf(stderr,
                         "  [DETAIL] %s: cos_sim=%.6f max_abs=%.6f rel_l2=%.6f finite=%d\n",
                         label, cos_sim, max_abs, rel_l2, finite_ok ? 1 : 0);
        }
        check(finite_ok && cos_sim > 0.99 && max_abs < 0.25f && rel_l2 < 0.15, label);
    };

    run_case(10, 2, 4, 256, 32, false, "DSA K4V2 CPU D=256 dense matches FP32 attention (cos>0.99)");
    run_case(20, 2, 4, 256, 12, true,  "DSA K4V2 CPU D=256 sparse topk=12 matches FP32 attention (cos>0.99)");
    run_case(10, 2, 4, 64,  32, false, "DSA K4V2 CPU D=64 dense matches FP32 attention (cos>0.99)");
    run_case(20, 2, 4, 64,  12, true,  "DSA K4V2 CPU D=64 sparse topk=12 matches FP32 attention (cos>0.99)");
}

// ============================================================================
// 5. TekkenTokenizer, Mistral5ChatEncoder, Mistral5StreamParser Tests
// ============================================================================
void test_tekken_and_chat(const std::string& model_dir) {
    using namespace hf::nemochonk;

    // 5a. Synthetic TekkenTokenizer encode/decode roundtrip
    TekkenTokenizer syn_tok;
    syn_tok.load_from_json_string(make_synthetic_tekken_json());
    check(syn_tok.vocab_size() == 1300 && syn_tok.bos_token_id() == 1 && syn_tok.eos_token_id() == 2 &&
              syn_tok.think_open_id() == 34 && syn_tok.think_close_id() == 35,
          "Synthetic TekkenTokenizer loads vocab_size and special token IDs");
    check(syn_tok.is_stop_token(syn_tok.eos_token_id()) && !syn_tok.is_stop_token(syn_tok.bos_token_id()),
          "TekkenTokenizer: only </s> is stop token, never <s>");

    {
        const std::string plain = "hello world! 123";
        auto ids = syn_tok.encode(plain, false, false, false);
        check(!ids.empty() && syn_tok.decode(ids, false) == plain,
              "Synthetic TekkenTokenizer BPE encode/decode roundtrip exact");

        const std::string with_sp = "[THINK]hello[/THINK]world";
        auto sp_ids = syn_tok.encode(with_sp, false, false, true);
        check(sp_ids.front() == 34 &&
                  std::find(sp_ids.begin(), sp_ids.end(), 35) != sp_ids.end() &&
                  syn_tok.decode(sp_ids, false) == with_sp &&
                  syn_tok.decode(sp_ids, true) == "helloworld",
              "Synthetic TekkenTokenizer special token handling & skip_special_tokens");

        // When allow_special=false, literal "[THINK]" is tokenized as ordinary bytes, not token 34
        auto ord_ids = syn_tok.encode("[THINK]", false, false, false);
        check(std::find(ord_ids.begin(), ord_ids.end(), 34) == ord_ids.end() &&
                  syn_tok.decode(ord_ids, false) == "[THINK]",
              "Synthetic TekkenTokenizer allow_special=false protects literal control tags");
    }

    // 5b. Real tekken.json smoke encode/decode if present on disk
    if (!model_dir.empty()) {
        const std::string tpath = model_dir + "/tekken.json";
        std::error_code ec;
        if (std::filesystem::exists(tpath, ec)) {
            TekkenTokenizer real_tok;
            real_tok.load(model_dir);
            check(real_tok.vocab_size() == 262144,
                  "Real tekken.json: vocab_size == 262144");
            const std::string sample = "NemoChonk-Nano 95B: 123,456 UTF-8 \xE2\x9C\x93!";
            auto ids = real_tok.encode(sample, true, true, false);
            check(ids.front() == real_tok.bos_token_id() &&
                      ids.back() == real_tok.eos_token_id() &&
                      real_tok.decode(ids, true) == sample,
                  "Real tekken.json: smoke encode/decode roundtrip with BOS/EOS");
        } else {
            skip("Real tekken.json not found inside model_dir");
        }
    }

    // 5c. Mistral5ChatEncoder formatting
    {
        Mistral5ChatEncoder enc(syn_tok);
        check(Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "off") == "none" &&
                  Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "minimal") == "low" &&
                  Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "medium") == "high" &&
                  Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "xhigh") == "max" &&
                  Mistral5ChatEncoder::normalize_reasoning_effort(false, "max") == "none",
              "Mistral5ChatEncoder::normalize_reasoning_effort maps OpenAI values");

        nlohmann::json tools = nlohmann::json::array({{
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Fetch weather"},
                {"parameters", {{"type", "object"}}}
            }}
        }});
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "system"}, {"content", "Be helpful."}},
            {{"role", "user"}, {"content", "hello"}},
            {{"role", "assistant"},
             {"reasoning_content", "plan"},
             {"content", ""},
             {"tool_calls", nlohmann::json::array({
                 {{"id", "c1"}, {"type", "function"},
                  {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"NYC\"}"}}}},
                 {{"id", "c2"}, {"type", "function"},
                  {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"LA\"}"}}}}
             })}},
            // Deliberately reversed tool result order -> encoder reorders c1 before c2
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "72F"}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "60F"}},
            {{"role", "user"}, {"content", "summarize"}}
        });

        ChatEncodeOptions opts;
        opts.reasoning_effort = "high";
        opts.preserve_thinking = false;

        auto segs = enc.encode_segments(msgs, tools, opts);
        std::string flat;
        for (const auto& s : segs) flat += s.text;

        const size_t pos_sys = flat.find("[SYSTEM_PROMPT]Be helpful.[/SYSTEM_PROMPT]");
        const size_t pos_tools = flat.find("[AVAILABLE_TOOLS]");
        const size_t pos_ms = flat.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]");
        const size_t pos_inst1 = flat.find("[INST]hello[/INST]");
        const size_t pos_tc = flat.find("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\"}");
        const size_t pos_tr1 = flat.find("[TOOL_RESULTS]60F[/TOOL_RESULTS]");
        const size_t pos_tr2 = flat.find("[TOOL_RESULTS]72F[/TOOL_RESULTS]");
        const size_t pos_inst2 = flat.find("[INST]summarize[/INST]");

        check(flat.rfind("<s>", 0) == 0 &&
                  pos_sys != std::string::npos &&
                  pos_tools != std::string::npos && pos_sys < pos_tools &&
                  pos_ms != std::string::npos && pos_tools < pos_ms &&
                  pos_inst1 != std::string::npos && pos_ms < pos_inst1 &&
                  pos_tc != std::string::npos &&
                  pos_tr1 != std::string::npos && pos_tr2 != std::string::npos && pos_tr1 < pos_tr2 &&
                  pos_inst2 != std::string::npos &&
                  flat.find("[THINK]plan[/THINK]") == std::string::npos,
              "Mistral5ChatEncoder v15 renders SYSTEM_PROMPT, AVAILABLE_TOOLS, MODEL_SETTINGS, INST, TOOL_CALLS, reordered TOOL_RESULTS, preserve_thinking=false");

        auto tokens = enc.render_tokens(msgs, tools, opts);
        size_t pfx = enc.system_prefix_len(tokens);
        check(pfx > 0 && pfx < tokens.size() && tokens[pfx] == syn_tok.inst_open_id(),
              "Mistral5ChatEncoder::system_prefix_len stops cleanly at first [INST]");
    }

    // 5d. Mistral5StreamParser (streaming + non-streaming tool_calls + </s> stop)
    {
        Mistral5StreamParser parser(false);
        const char* chunks[] = {
            "[THI", "NK]step 1", " step 2[/TH", "INK]hello ",
            "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\"}</s>"
        };
        std::string r_acc, c_acc;
        for (const char* ch : chunks) {
            auto [r, c] = parser.feed(ch);
            r_acc += r;
            c_acc += c;
        }
        auto [rf, cf] = parser.finish();
        r_acc += rf;
        c_acc += cf;

        check(r_acc == "step 1 step 2",
              "Mistral5StreamParser incremental feed extracts [THINK]...[/THINK] across split tags");
        check(c_acc.find("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\"}") != std::string::npos,
              "Mistral5StreamParser incremental feed emits post-think content/tool payload");

        // feed_token with TekkenTokenizer (eos token returns empty, think tokens transition state)
        parser.reset(false);
        auto [r1, c1] = parser.feed_token(syn_tok.think_open_id(), syn_tok);
        auto [r2, c2] = parser.feed_token(syn_tok.think_close_id(), syn_tok);
        auto [r3, c3] = parser.feed_token(syn_tok.eos_token_id(), syn_tok);
        check(r1.empty() && c1.empty() && r2.empty() && c2.empty() && r3.empty() && c3.empty(),
              "Mistral5StreamParser::feed_token handles [THINK], [/THINK], and </s>");

        // Unclosed [THINK] flushes into reasoning on finish()
        parser.reset(false);
        auto [ra, ca] = parser.feed("[THINK]partial");
        auto [rb, cb] = parser.finish();
        check((ra + rb) == "partial" && (ca + cb).empty(),
              "Mistral5StreamParser::finish flushes unclosed [THINK] as reasoning");

        // parse_response & parse_tool_calls
        const std::string raw_resp =
            "[THINK]  check weather  [/THINK]\n"
            "Let me look that up.\n"
            "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Helsinki\",\"meta\":{\"unit\":\"C\"}}\n"
            "[TOOL_CALLS]ping[ARGS]</s>";
        std::string reasoning, clean_content;
        nlohmann::json tool_calls;
        Mistral5StreamParser::parse_response(raw_resp, reasoning, clean_content, tool_calls, "call_");
        check(reasoning == "check weather" &&
                  clean_content == "Let me look that up." &&
                  tool_calls.is_array() && tool_calls.size() == 2 &&
                  tool_calls[0]["id"] == "call_1" &&
                  tool_calls[0]["function"]["name"] == "get_weather" &&
                  tool_calls[0]["function"]["arguments"] == "{\"city\":\"Helsinki\",\"meta\":{\"unit\":\"C\"}}" &&
                  tool_calls[1]["id"] == "call_2" &&
                  tool_calls[1]["function"]["name"] == "ping" &&
                  tool_calls[1]["function"]["arguments"] == "{}",
              "Mistral5StreamParser::parse_response extracts reasoning, clean content, multi tool_calls, strips </s>");
    }
}

// ============================================================================
// 6. NemoChonk Prometheus /metrics Formatter (CPU-only)
// ============================================================================
void test_nemochonk_prometheus_metrics() {
    using namespace hf::nemochonk;

    NemoChonkMetricsSnapshot snap;
    snap.requests_total = 12;
    snap.requests_completed_total = 11;
    snap.output_tokens_total = 400;
    snap.reasoning_tokens_total = 100;
    snap.effective_max_context_tokens = 32768;
    snap.seq_len = 2048;
    snap.device_memory_used_bytes = 22ULL << 30;
    snap.device_memory_total_bytes = 24ULL << 30;
    snap.kv_mode = NemoChonkKvMode::K4V2;
    snap.statetier_int8 = true;
    snap.moe.hits_vram = 900;
    snap.moe.hits_ram = 80;
    snap.moe.hits_nvme = 20;
    snap.moe.s2_redirects = 17;
    snap.moe.tail_skips = 42;
    snap.moe.total_psr_reranks = 19;
    snap.moe.dma_bytes = 123456789ULL;
    snap.moe.m1_graphs = 300;
    snap.moe.shortcut_overlaps = 150;
    snap.moe.vram_slots = 1024;
    snap.moe.total_experts = 6144;
    snap.moe.ram_experts = 5120;
    snap.moe.vram_bytes = 16ULL << 30;
    snap.moe.ram_bytes = 20ULL << 30;
    snap.moe.nvme_bytes = 50ULL << 30;
    snap.prefix_cache.hits = 5;
    snap.prefix_cache.misses = 2;
    snap.prefix_cache.cached_tokens = 4096;
    snap.prefix_cache.saved_tokens = 8192;
    snap.prefix_cache.evictions = 1;
    snap.prefix_cache.disk_hits = 3;

    const std::string text = format_nemochonk_prometheus_metrics(snap);
    check(text.find("nefon_moe_vram_hit_rate 0.9") != std::string::npos &&
              text.find("nefon_moe_vram_hits_total 900") != std::string::npos &&
              text.find("nefon_moe_ram_hits_total 80") != std::string::npos &&
              text.find("nefon_moe_nvme_hits_total 20") != std::string::npos &&
              text.find("nefon_moe_s2_redirects_total 17") != std::string::npos &&
              text.find("nefon_moe_tail_skips_total 42") != std::string::npos &&
              text.find("nefon_moe_psr_reranks_total 19") != std::string::npos &&
              text.find("nefon_moe_vram_slots 1024") != std::string::npos &&
              text.find("nefon_moe_total_experts 6144") != std::string::npos &&
              text.find("nefon_moe_dma_bytes_total 123456789") != std::string::npos &&
              text.find("nefon_moe_m1_graphs_total 300") != std::string::npos &&
              text.find("nefon_moe_shortcut_overlaps_total 150") != std::string::npos &&
              text.find("nefon_kv_mode_k4v2 1") != std::string::npos &&
              text.find("nefon_statetier_int8 1") != std::string::npos &&
              text.find("nefon_prefix_cache_hits_total 5") != std::string::npos &&
              text.find("nefon_prefix_cache_saved_tokens_total 8192") != std::string::npos &&
              text.find("nefon_content_tokens_total 300") != std::string::npos,
          "Prometheus /metrics formatter exports all MoE, KV, and prefix-cache metrics cleanly");
}

// ============================================================================
// 7. Swift-LoRA Load-Time Folding Tests (CPU-only)
// ============================================================================
struct SynthTensorSpec {
    std::string name;
    std::string dtype; // "F32" or "BF16"
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw_bytes;
};

void write_synthetic_safetensors(const std::filesystem::path& path,
                                 const std::vector<SynthTensorSpec>& specs) {
    nlohmann::json hdr = nlohmann::json::object();
    size_t offset = 0;
    for (const auto& s : specs) {
        const size_t next = offset + s.raw_bytes.size();
        hdr[s.name] = {
            {"dtype", s.dtype},
            {"shape", s.shape},
            {"data_offsets", nlohmann::json::array({offset, next})}
        };
        offset = next;
    }
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open synthetic safetensors for write: " + path.string());
    }
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& s : specs) {
        if (!s.raw_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(s.raw_bytes.data()),
                      static_cast<std::streamsize>(s.raw_bytes.size()));
        }
    }
}

SynthTensorSpec make_f32_tensor(const std::string& name, int rows, int cols,
                                const std::vector<float>& vals) {
    SynthTensorSpec s;
    s.name = name;
    s.dtype = "F32";
    s.shape = {rows, cols};
    s.raw_bytes.resize(vals.size() * sizeof(float));
    std::memcpy(s.raw_bytes.data(), vals.data(), s.raw_bytes.size());
    return s;
}

SynthTensorSpec make_bf16_tensor(const std::string& name, int rows, int cols,
                                 const std::vector<uint16_t>& vals) {
    SynthTensorSpec s;
    s.name = name;
    s.dtype = "BF16";
    s.shape = {rows, cols};
    s.raw_bytes.resize(vals.size() * sizeof(uint16_t));
    std::memcpy(s.raw_bytes.data(), vals.data(), s.raw_bytes.size());
    return s;
}

void test_swift_lora_cpu() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    // Real 72-layer hybrid_layer_pattern from default NemoChonkConfig:
    // "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    NemoChonkConfig cfg{};
    cfg.parse_hybrid_pattern();

    // 7a. Exact key mapping across all 4 Swift-LoRA target families on 72-layer pattern
    {
        // Block 0 = M- (mixer_sub=0 GDP, ffn_sub=1 Dense)
        // Block 3 = *E (mixer_sub=5 DSA, ffn_sub=6 MoE)
        // Block 4 = ME (mixer_sub=7 GDP, ffn_sub=8 MoE)
        // Block 38 = M- (mixer_sub=68 GDP, ffn_sub=69 Dense)
        // Block 39 = M- (mixer_sub=70 GDP, ffn_sub=71 Dense)
        bool map_ok = true;
        auto check_map = [&](const std::string& in_key, const std::string& expected) {
            try {
                const std::string got = SwiftLoRAAdapter::canonicalize_target_key(in_key, cfg);
                if (got != expected) {
                    std::fprintf(stderr, "  [KEY_MAP] '%s' -> '%s' (expected '%s')\n",
                                 in_key.c_str(), got.c_str(), expected.c_str());
                    map_ok = false;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  [KEY_MAP_ERR] '%s' threw: %s\n", in_key.c_str(), e.what());
                map_ok = false;
            }
        };

        // 1) DSA attention (wq/wk/wv/wo + o_proj alias, both PyTorch block 3 and Mistral sublayer 5)
        check_map("model.layers.3.mixer.wq",                  "layers.5.attention.wq.weight");
        check_map("model.layers.3.self_attn.wk",              "layers.5.attention.wk.weight");
        check_map("model.layers.3.mixer.wv",                  "layers.5.attention.wv.weight");
        check_map("model.layers.3.self_attn.o_proj",          "layers.5.attention.wo.weight");
        check_map("layers.5.attention.wo.weight",             "layers.5.attention.wo.weight");

        // 2) MoE shared_experts (PyTorch block 3 & 4, and Mistral sublayer + feed_forward alias)
        check_map("model.layers.3.mlp.shared_experts.w1",     "layers.5.shared_experts.w1.weight");
        check_map("model.layers.4.mlp.shared_experts.w2",     "layers.7.shared_experts.w2.weight");
        check_map("layers.7.feed_forward.shared_experts.w1.weight", "layers.7.shared_experts.w1.weight");

        // 3) MoE latent bridges (routed_expert_down_proj / up_proj)
        check_map("model.layers.3.mlp.routed_expert_down_proj", "layers.5.routed_expert_down_proj.weight");
        check_map("model.layers.4.mlp.routed_expert_up_proj",   "layers.7.routed_expert_up_proj.weight");
        check_map("layers.5.feed_forward.routed_expert_down_proj.weight", "layers.5.routed_expert_down_proj.weight");

        // 4) Dense FFN (w1/w2 across PyTorch blocks 0, 38, 39 -> sublayers 1, 69, 71)
        check_map("model.layers.0.mlp.w1",                    "layers.1.ffn.ffn.w1.weight");
        check_map("model.layers.38.mlp.w2",                   "layers.69.ffn.ffn.w2.weight");
        check_map("model.layers.39.ffn.w1",                   "layers.71.ffn.ffn.w1.weight");
        check_map("layers.1.feed_forward.w1.weight",          "layers.1.ffn.ffn.w1.weight");
        check_map("layers.71.ffn.ffn.w2.weight",              "layers.71.ffn.ffn.w2.weight");

        check(map_ok,
              "SwiftLoRAAdapter maps all 4 target families on real 72-layer hybrid_layer_pattern");

        // Safety guard: reject GDP, MXFP4 .experts., vision, and MTP keys
        const char* forbidden_keys[] = {
            "model.layers.0.mixer.wq",
            "layers.0.attention.wq.weight",
            "layers.0.attention.wo_gate.weight",
            "layers.5.experts.0.w1.weight",
            "model.layers.3.mlp.experts.12.w2",
            "vision_encoder.blocks.0.attn.wq.weight",
            "mtp_layers.0.attention.wq.weight",
            "layers.5.gate.weight",
        };
        bool all_rejected = true;
        for (const char* fk : forbidden_keys) {
            bool threw = false;
            try {
                (void)SwiftLoRAAdapter::canonicalize_target_key(fk, cfg);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "  [GUARD_MISS] forbidden key was NOT rejected: %s\n", fk);
                all_rejected = false;
            }
        }
        check(all_rejected,
              "SwiftLoRAAdapter safety guard rejects GDP (M), MXFP4 (.experts.), vision, MTP, and gate keys");
    }

    struct TempDirGuard {
        fs::path dir;
        ~TempDirGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    };

    // 7b. Synthetic swift_lora_config.json + adapter_model.safetensors:
    //     both use_rslora=true (BF16/F32 A & B) and use_rslora=false, plus FP64 numerical verification <= 1 ULP
    auto run_fold_case = [&](bool use_rslora, float user_scale, const char* tag) {
        const fs::path tmp_dir =
            fs::temp_directory_path() / (std::string("nefon_swift_lora_test_") + tag);
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir);
        TempDirGuard cleanup{tmp_dir};

        const int r = 4;
        const float alpha = 6.0f;
        const double expected_scale =
            (use_rslora ? (static_cast<double>(alpha) / std::sqrt(static_cast<double>(r)))
                        : (static_cast<double>(alpha) / static_cast<double>(r))) *
            static_cast<double>(user_scale);

        {
            nlohmann::json jcfg = {
                {"r", r},
                {"alpha", alpha},
                {"use_rslora", use_rslora},
                {"target_dsa_attn", true},
                {"target_shared_experts", true},
                {"target_latent_bridges", true},
                {"target_dense_ffn", true}
            };
            std::ofstream ofs(tmp_dir / "swift_lora_config.json");
            ofs << jcfg.dump(2);
        }

        // Dimensions for 4 synthetic targets (1 per family)
        struct TargetSpec {
            std::string adapter_base;
            std::string mistral_name;
            int out_dim;
            int in_dim;
            bool bf16_ab;
            std::vector<double> a_f64;
            std::vector<double> b_f64;
        };

        std::vector<TargetSpec> tspecs = {
            {"layers.5.attention.wq.weight",             "layers.5.attention.wq.weight",             24, 32, false, {}, {}},
            {"model.layers.3.mlp.shared_experts.w1",     "layers.5.shared_experts.w1.weight",        16, 32, true,  {}, {}},
            {"layers.5.routed_expert_down_proj.weight",  "layers.5.routed_expert_down_proj.weight", 12, 32, false, {}, {}},
            {"model.layers.0.mlp.w1",                    "layers.1.ffn.ffn.w1.weight",               20, 32, true,  {}, {}},
        };

        std::vector<SynthTensorSpec> st_specs;
        for (size_t ti = 0; ti < tspecs.size(); ++ti) {
            auto& ts = tspecs[ti];
            ts.a_f64.resize(static_cast<size_t>(r) * static_cast<size_t>(ts.in_dim));
            ts.b_f64.resize(static_cast<size_t>(ts.out_dim) * static_cast<size_t>(r));

            if (ts.bf16_ab) {
                std::vector<uint16_t> a_bf(ts.a_f64.size()), b_bf(ts.b_f64.size());
                for (size_t i = 0; i < a_bf.size(); ++i) {
                    const float v = 0.25f * std::sin(0.19f * static_cast<float>(i + ti * 13));
                    a_bf[i] = nemochonk_f32_to_bf16_bits(v);
                    ts.a_f64[i] = static_cast<double>(nemochonk_bf16_bits_to_f32(a_bf[i]));
                }
                for (size_t i = 0; i < b_bf.size(); ++i) {
                    const float v = 0.35f * std::cos(0.23f * static_cast<float>(i + ti * 7));
                    b_bf[i] = nemochonk_f32_to_bf16_bits(v);
                    ts.b_f64[i] = static_cast<double>(nemochonk_bf16_bits_to_f32(b_bf[i]));
                }
                st_specs.push_back(make_bf16_tensor(ts.adapter_base + ".lora_A", r, ts.in_dim, a_bf));
                st_specs.push_back(make_bf16_tensor(ts.adapter_base + ".lora_B", ts.out_dim, r, b_bf));
            } else {
                std::vector<float> a_f32(ts.a_f64.size()), b_f32(ts.b_f64.size());
                for (size_t i = 0; i < a_f32.size(); ++i) {
                    a_f32[i] = 0.3f * std::cos(0.17f * static_cast<float>(i + ti * 11));
                    ts.a_f64[i] = static_cast<double>(a_f32[i]);
                }
                for (size_t i = 0; i < b_f32.size(); ++i) {
                    b_f32[i] = 0.4f * std::sin(0.29f * static_cast<float>(i + ti * 5));
                    ts.b_f64[i] = static_cast<double>(b_f32[i]);
                }
                st_specs.push_back(make_f32_tensor(ts.adapter_base + ".lora_A", r, ts.in_dim, a_f32));
                st_specs.push_back(make_f32_tensor(ts.adapter_base + ".lora_B", ts.out_dim, r, b_f32));
            }
        }
        write_synthetic_safetensors(tmp_dir / "adapter_model.safetensors", st_specs);

        SwiftLoRAAdapter adapter;
        adapter.load(tmp_dir.string(), cfg, user_scale);

        check(adapter.num_targets() == tspecs.size() &&
                  std::fabs(static_cast<double>(adapter.effective_scale) - expected_scale) < 1e-6,
              use_rslora
                  ? "SwiftLoRAAdapter loads rsLoRA (alpha/sqrt(r)*user_scale) and 4 target pairs"
                  : "SwiftLoRAAdapter loads standard LoRA (alpha/r*user_scale) and 4 target pairs");

        // Non-matching weight returns false without touching buffer
        std::vector<uint16_t> untouched(64, nemochonk_f32_to_bf16_bits(1.25f));
        const std::vector<uint16_t> untouched_ref = untouched;
        const bool non_match = adapter.fold_into_bf16("layers.5.attention.wk.weight", untouched.data(), 8, 8);
        check(!non_match && untouched == untouched_ref,
              "SwiftLoRAAdapter::fold_into_bf16 returns false for non-targeted weight");

        // Before folding all targets, verify_all_applied must throw
        bool threw_unconsumed = false;
        try {
            adapter.verify_all_applied();
        } catch (const std::runtime_error&) {
            threw_unconsumed = true;
        }
        check(threw_unconsumed && adapter.unconsumed_targets().size() == tspecs.size(),
              "SwiftLoRAAdapter::verify_all_applied rejects unconsumed adapter keys");

        // Fold each target and compare against independent FP64 reference within <= 1 BF16 ULP
        bool within_1_ulp = true;
        for (size_t ti = 0; ti < tspecs.size(); ++ti) {
            const auto& ts = tspecs[ti];
            const size_t ne = static_cast<size_t>(ts.out_dim) * static_cast<size_t>(ts.in_dim);
            std::vector<uint16_t> w_bf16(ne);
            std::vector<double> w_base_f64(ne);
            for (size_t idx = 0; idx < ne; ++idx) {
                const float v = 0.75f * std::sin(0.07f * static_cast<float>(idx + ti * 31)) +
                                0.25f * static_cast<float>((idx % 7) - 3);
                w_bf16[idx] = nemochonk_f32_to_bf16_bits(v);
                w_base_f64[idx] = static_cast<double>(nemochonk_bf16_bits_to_f32(w_bf16[idx]));
            }

            const bool folded = adapter.fold_into_bf16(
                ts.mistral_name, w_bf16.data(), ts.out_dim, ts.in_dim);
            if (!folded) within_1_ulp = false;

            for (int o = 0; o < ts.out_dim; ++o) {
                for (int i = 0; i < ts.in_dim; ++i) {
                    double dot = 0.0;
                    for (int k = 0; k < r; ++k) {
                        dot += ts.b_f64[static_cast<size_t>(o) * r + k] *
                               ts.a_f64[static_cast<size_t>(k) * ts.in_dim + i];
                    }
                    const double ref_f64 = w_base_f64[static_cast<size_t>(o) * ts.in_dim + i] +
                                           expected_scale * dot;
                    const uint16_t ref_bf16 = nemochonk_f32_to_bf16_bits(static_cast<float>(ref_f64));
                    const uint16_t got_bf16 = w_bf16[static_cast<size_t>(o) * ts.in_dim + i];
                    // Compare ULP distance in BF16 sign-magnitude representation
                    auto to_ordered = [](uint16_t b) -> int32_t {
                        return (b & 0x8000u) ? (0x8000 - static_cast<int32_t>(b)) : static_cast<int32_t>(b);
                    };
                    const int32_t ulp_diff = std::abs(to_ordered(got_bf16) - to_ordered(ref_bf16));
                    if (ulp_diff > 1) {
                        within_1_ulp = false;
                    }
                }
            }
        }
        check(within_1_ulp,
              use_rslora
                  ? "SwiftLoRAAdapter rsLoRA fold_into_bf16 matches FP64 reference (<= 1 BF16 ULP)"
                  : "SwiftLoRAAdapter standard LoRA fold_into_bf16 matches FP64 reference (<= 1 BF16 ULP)");

        bool verified_ok = false;
        try {
            adapter.verify_all_applied();
            verified_ok = (adapter.applied_count() == tspecs.size() && adapter.unconsumed_targets().empty());
        } catch (...) {
            verified_ok = false;
        }
        check(verified_ok, "SwiftLoRAAdapter::verify_all_applied succeeds after folding 100% of targets");
    };

    run_fold_case(true,  1.25f, "rslora_true");
    run_fold_case(false, 0.75f, "rslora_false");

    // 7c. Reject loading adapter_model.safetensors containing GDP or .experts. key
    {
        const fs::path bad_dir = fs::temp_directory_path() / "nefon_swift_lora_test_forbidden";
        std::error_code ec;
        fs::remove_all(bad_dir, ec);
        fs::create_directories(bad_dir);
        TempDirGuard cleanup{bad_dir};

        {
            nlohmann::json jcfg = {{"r", 2}, {"alpha", 4.0}, {"use_rslora", true}};
            std::ofstream ofs(bad_dir / "swift_lora_config.json");
            ofs << jcfg.dump();
        }
        std::vector<float> a_v(2 * 8, 0.1f), b_v(8 * 2, 0.2f);
        write_synthetic_safetensors(
            bad_dir / "adapter_model.safetensors",
            {
                make_f32_tensor("layers.5.experts.0.w1.weight.lora_A", 2, 8, a_v),
                make_f32_tensor("layers.5.experts.0.w1.weight.lora_B", 8, 2, b_v),
            });

        SwiftLoRAAdapter bad_adapter;
        bool threw = false;
        try {
            bad_adapter.load(bad_dir.string(), cfg, 1.0f);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "SwiftLoRAAdapter::load rejects adapter_model.safetensors with MXFP4 .experts. key");
    }

    // 7d. parse_lora_specs: single path, comma-separated, default scale, Windows drive letter, invalid scales
    {
        {
            const auto specs = parse_lora_specs("/path/to/ckpt-160", 0.9f);
            check(specs.size() == 1 && specs[0].dir == "/path/to/ckpt-160" &&
                      std::fabs(specs[0].scale - 0.9f) < 1e-6f,
                  "parse_lora_specs: single path uses default_scale");
        }
        {
            const auto specs = parse_lora_specs("/path/swift:1.0,/path/pi:0.8", 1.0f);
            check(specs.size() == 2 &&
                      specs[0].dir == "/path/swift" && std::fabs(specs[0].scale - 1.0f) < 1e-6f &&
                      specs[1].dir == "/path/pi" && std::fabs(specs[1].scale - 0.8f) < 1e-6f,
                  "parse_lora_specs: comma-separated paths with explicit scales");
        }
        {
            const auto specs = parse_lora_specs(" /path/swift , /path/pi:0.75 ", 0.6f);
            check(specs.size() == 2 &&
                      specs[0].dir == "/path/swift" && std::fabs(specs[0].scale - 0.6f) < 1e-6f &&
                      specs[1].dir == "/path/pi" && std::fabs(specs[1].scale - 0.75f) < 1e-6f,
                  "parse_lora_specs: mixed default scale + explicit scale + whitespace trimming");
        }
        {
            const auto specs_win_scaled = parse_lora_specs("C:\\foo:0.5,D:\\bar\\ckpt", 1.2f);
            check(specs_win_scaled.size() == 2 &&
                      specs_win_scaled[0].dir == "C:\\foo" &&
                      std::fabs(specs_win_scaled[0].scale - 0.5f) < 1e-6f &&
                      specs_win_scaled[1].dir == "D:\\bar\\ckpt" &&
                      std::fabs(specs_win_scaled[1].scale - 1.2f) < 1e-6f,
                  "parse_lora_specs: Windows drive letters C:\\foo:0.5 and D:\\bar\\ckpt parsed cleanly");

            const auto specs_colon_dir = parse_lora_specs("/tmp/10:30/ckpt", 1.0f);
            check(specs_colon_dir.size() == 1 &&
                      specs_colon_dir[0].dir == "/tmp/10:30/ckpt" &&
                      std::fabs(specs_colon_dir[0].scale - 1.0f) < 1e-6f,
                  "parse_lora_specs: colon inside parent directory preserved");

            const auto specs_empty = parse_lora_specs("   ", 1.0f);
            check(specs_empty.empty(), "parse_lora_specs: empty spec returns empty vector");
        }
        {
            const char* bad_specs[] = {
                "/path/swift:-0.5",
                "/path/swift:nan",
                "/path/swift:inf",
                "/path/swift:abc",
                "/path/swift:",
                ":0.5",
                "/path/swift,,/path/pi",
                "/path/swift,",
            };
            bool all_bad_rejected = true;
            for (const char* bs : bad_specs) {
                bool threw = false;
                try {
                    (void)parse_lora_specs(bs, 1.0f);
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                if (!threw) {
                    std::fprintf(stderr, "  [PARSE_GUARD_MISS] bad spec NOT rejected: '%s'\n", bs);
                    all_bad_rejected = false;
                }
            }
            bool bad_default_rejected = false;
            try {
                (void)parse_lora_specs("/path/swift", -0.25f);
            } catch (const std::runtime_error&) {
                bad_default_rejected = true;
            }
            check(all_bad_rejected && bad_default_rejected,
                  "parse_lora_specs: invalid scales, empty entries, and negative default_scale rejected");
        }
    }

    // 7e. SwiftLoRAStack: multi-LoRA single-pass FP32 folding (overlapping + non-overlapping targets)
    {
        const fs::path dir1 = fs::temp_directory_path() / "nefon_swift_lora_stack_1";
        const fs::path dir2 = fs::temp_directory_path() / "nefon_swift_lora_stack_2";
        std::error_code ec;
        fs::remove_all(dir1, ec);
        fs::remove_all(dir2, ec);
        fs::create_directories(dir1);
        fs::create_directories(dir2);
        TempDirGuard cleanup1{dir1};
        TempDirGuard cleanup2{dir2};

        const int r1 = 4;
        const float alpha1 = 8.0f;
        const float user_s1 = 1.1f;
        const bool rslora1 = true;
        const double eff_s1 = (static_cast<double>(alpha1) / std::sqrt(static_cast<double>(r1))) *
                              static_cast<double>(user_s1);

        const int r2 = 6;
        const float alpha2 = 9.0f;
        const float user_s2 = 0.8f;
        const bool rslora2 = false;
        const double eff_s2 = (static_cast<double>(alpha2) / static_cast<double>(r2)) *
                              static_cast<double>(user_s2);

        {
            nlohmann::json j1 = {{"r", r1}, {"alpha", alpha1}, {"use_rslora", rslora1}};
            std::ofstream o1(dir1 / "swift_lora_config.json");
            o1 << j1.dump(2);
            nlohmann::json j2 = {{"r", r2}, {"alpha", alpha2}, {"use_rslora", rslora2}};
            std::ofstream o2(dir2 / "swift_lora_config.json");
            o2 << j2.dump(2);
        }

        // Overlapping target: layers.5.attention.wq.weight [24, 32]
        // Adapter1-only target: layers.5.shared_experts.w1.weight [16, 32]
        // Adapter2-only target: layers.1.ffn.ffn.w1.weight [20, 32]
        const int wq_out = 24, wq_in = 32;
        const int sh_out = 16, sh_in = 32;
        const int fn_out = 20, fn_in = 32;

        std::vector<double> a1_wq(r1 * wq_in), b1_wq(wq_out * r1);
        std::vector<double> a2_wq(r2 * wq_in), b2_wq(wq_out * r2);
        std::vector<double> a1_sh(r1 * sh_in), b1_sh(sh_out * r1);
        std::vector<double> a2_fn(r2 * fn_in), b2_fn(fn_out * r2);

        auto fill_bf16_pair = [&](int rank, int out_d, int in_d, int seed,
                                  std::vector<double>& a64, std::vector<double>& b64,
                                  std::vector<uint16_t>& a16, std::vector<uint16_t>& b16) {
            a16.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_d));
            b16.resize(static_cast<size_t>(out_d) * static_cast<size_t>(rank));
            for (size_t i = 0; i < a16.size(); ++i) {
                const float v = 0.25f * std::sin(0.13f * static_cast<float>(i + seed * 17));
                a16[i] = nemochonk_f32_to_bf16_bits(v);
                a64[i] = static_cast<double>(nemochonk_bf16_bits_to_f32(a16[i]));
            }
            for (size_t i = 0; i < b16.size(); ++i) {
                const float v = 0.30f * std::cos(0.21f * static_cast<float>(i + seed * 11));
                b16[i] = nemochonk_f32_to_bf16_bits(v);
                b64[i] = static_cast<double>(nemochonk_bf16_bits_to_f32(b16[i]));
            }
        };

        auto fill_f32_pair = [&](int rank, int out_d, int in_d, int seed,
                                 std::vector<double>& a64, std::vector<double>& b64,
                                 std::vector<float>& a32, std::vector<float>& b32) {
            a32.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_d));
            b32.resize(static_cast<size_t>(out_d) * static_cast<size_t>(rank));
            for (size_t i = 0; i < a32.size(); ++i) {
                a32[i] = 0.22f * std::cos(0.15f * static_cast<float>(i + seed * 19));
                a64[i] = static_cast<double>(a32[i]);
            }
            for (size_t i = 0; i < b32.size(); ++i) {
                b32[i] = 0.33f * std::sin(0.18f * static_cast<float>(i + seed * 23));
                b64[i] = static_cast<double>(b32[i]);
            }
        };

        std::vector<uint16_t> a1_wq_bf, b1_wq_bf, a1_sh_bf, b1_sh_bf;
        std::vector<float> a2_wq_f32, b2_wq_f32, a2_fn_f32, b2_fn_f32;
        fill_bf16_pair(r1, wq_out, wq_in, 1, a1_wq, b1_wq, a1_wq_bf, b1_wq_bf);
        fill_bf16_pair(r1, sh_out, sh_in, 2, a1_sh, b1_sh, a1_sh_bf, b1_sh_bf);
        fill_f32_pair(r2, wq_out, wq_in, 3, a2_wq, b2_wq, a2_wq_f32, b2_wq_f32);
        fill_f32_pair(r2, fn_out, fn_in, 4, a2_fn, b2_fn, a2_fn_f32, b2_fn_f32);

        write_synthetic_safetensors(
            dir1 / "adapter_model.safetensors",
            {
                make_bf16_tensor("layers.5.attention.wq.weight.lora_A", r1, wq_in, a1_wq_bf),
                make_bf16_tensor("layers.5.attention.wq.weight.lora_B", wq_out, r1, b1_wq_bf),
                make_bf16_tensor("model.layers.3.mlp.shared_experts.w1.lora_A", r1, sh_in, a1_sh_bf),
                make_bf16_tensor("model.layers.3.mlp.shared_experts.w1.lora_B", sh_out, r1, b1_sh_bf),
            });
        write_synthetic_safetensors(
            dir2 / "adapter_model.safetensors",
            {
                make_f32_tensor("model.layers.3.mixer.wq.lora_A", r2, wq_in, a2_wq_f32),
                make_f32_tensor("model.layers.3.mixer.wq.lora_B", wq_out, r2, b2_wq_f32),
                make_f32_tensor("model.layers.0.mlp.w1.lora_A", r2, fn_in, a2_fn_f32),
                make_f32_tensor("model.layers.0.mlp.w1.lora_B", fn_out, r2, b2_fn_f32),
            });

        const std::vector<SwiftLoRASpec> specs = parse_lora_specs(
            dir1.string() + ":" + std::to_string(user_s1) + "," +
            dir2.string() + ":" + std::to_string(user_s2),
            1.0f);
        SwiftLoRAStack stack;
        std::string err;
        const bool loaded = stack.load_all(specs, cfg, &err);
        check(loaded && stack.size() == 2 && stack.num_targets() == 4 && err.empty(),
              "SwiftLoRAStack::load_all loads 2 adapters (rslora=true + rslora=false, 4 total targets)");

        check(stack.has_target("layers.5.attention.wq.weight") &&
                  stack.has_target("layers.5.shared_experts.w1.weight") &&
                  stack.has_target("layers.1.ffn.ffn.w1.weight") &&
                  !stack.has_target("layers.5.attention.wk.weight"),
              "SwiftLoRAStack::has_target matches overlapping and non-overlapping targets accurately");

        auto make_base_bf16 = [](int out_d, int in_d, int seed,
                                 std::vector<uint16_t>& w16, std::vector<double>& w64) {
            const size_t ne = static_cast<size_t>(out_d) * static_cast<size_t>(in_d);
            w16.resize(ne);
            w64.resize(ne);
            for (size_t idx = 0; idx < ne; ++idx) {
                const float v = 0.7f * std::sin(0.09f * static_cast<float>(idx + seed * 41)) -
                                0.15f * static_cast<float>(idx % 5);
                w16[idx] = nemochonk_f32_to_bf16_bits(v);
                w64[idx] = static_cast<double>(nemochonk_bf16_bits_to_f32(w16[idx]));
            }
        };

        auto check_bf16_1ulp = [](const std::vector<uint16_t>& got,
                                  const std::vector<double>& ref_f64) -> bool {
            auto to_ordered = [](uint16_t b) -> int32_t {
                return (b & 0x8000u) ? (0x8000 - static_cast<int32_t>(b)) : static_cast<int32_t>(b);
            };
            for (size_t idx = 0; idx < got.size(); ++idx) {
                const uint16_t ref_bf16 = nemochonk_f32_to_bf16_bits(static_cast<float>(ref_f64[idx]));
                if (std::abs(to_ordered(got[idx]) - to_ordered(ref_bf16)) > 1) {
                    return false;
                }
            }
            return true;
        };

        // Fold overlapping target W_wq = W_0 + s1*(B1@A1) + s2*(B2@A2) in a single FP32 pass
        std::vector<uint16_t> w_wq_bf16;
        std::vector<double> w_wq_base64;
        make_base_bf16(wq_out, wq_in, 7, w_wq_bf16, w_wq_base64);
        const bool folded_wq = stack.fold_into_bf16("layers.5.attention.wq.weight", w_wq_bf16.data(), wq_out, wq_in);
        std::vector<double> w_wq_ref64(w_wq_base64.size());
        for (int o = 0; o < wq_out; ++o) {
            for (int i = 0; i < wq_in; ++i) {
                double d1 = 0.0;
                for (int k = 0; k < r1; ++k) {
                    d1 += b1_wq[static_cast<size_t>(o) * r1 + k] * a1_wq[static_cast<size_t>(k) * wq_in + i];
                }
                double d2 = 0.0;
                for (int k = 0; k < r2; ++k) {
                    d2 += b2_wq[static_cast<size_t>(o) * r2 + k] * a2_wq[static_cast<size_t>(k) * wq_in + i];
                }
                w_wq_ref64[static_cast<size_t>(o) * wq_in + i] =
                    w_wq_base64[static_cast<size_t>(o) * wq_in + i] + eff_s1 * d1 + eff_s2 * d2;
            }
        }
        check(folded_wq && check_bf16_1ulp(w_wq_bf16, w_wq_ref64),
              "SwiftLoRAStack single-pass FP32 fold of 2 overlapping LoRAs matches FP64 W + s1*B1@A1 + s2*B2@A2 (<= 1 BF16 ULP)");

        // Fold adapter1-only target -> adapter1 is 100% applied, adapter2 still has 1 unconsumed target!
        std::vector<uint16_t> w_sh_bf16;
        std::vector<double> w_sh_base64;
        make_base_bf16(sh_out, sh_in, 8, w_sh_bf16, w_sh_base64);
        const bool folded_sh = stack.fold_into_bf16("layers.5.shared_experts.w1.weight", w_sh_bf16.data(), sh_out, sh_in);
        std::vector<double> w_sh_ref64(w_sh_base64.size());
        for (int o = 0; o < sh_out; ++o) {
            for (int i = 0; i < sh_in; ++i) {
                double d1 = 0.0;
                for (int k = 0; k < r1; ++k) {
                    d1 += b1_sh[static_cast<size_t>(o) * r1 + k] * a1_sh[static_cast<size_t>(k) * sh_in + i];
                }
                w_sh_ref64[static_cast<size_t>(o) * sh_in + i] =
                    w_sh_base64[static_cast<size_t>(o) * sh_in + i] + eff_s1 * d1;
            }
        }
        check(folded_sh && check_bf16_1ulp(w_sh_bf16, w_sh_ref64),
              "SwiftLoRAStack folds adapter1-only target accurately (<= 1 BF16 ULP)");

        std::string partial_err;
        const bool partial_ok = stack.verify_all_applied(&partial_err);
        check(!partial_ok && partial_err.find("adapter[1]") != std::string::npos &&
                  stack.applied_count() == 3,
              "SwiftLoRAStack::verify_all_applied fails while adapter[1] still has unconsumed targets");

        // Fold adapter2-only target -> all 4 targets across both adapters are now applied!
        std::vector<uint16_t> w_fn_bf16;
        std::vector<double> w_fn_base64;
        make_base_bf16(fn_out, fn_in, 9, w_fn_bf16, w_fn_base64);
        const bool folded_fn = stack.fold_into_bf16("layers.1.ffn.ffn.w1.weight", w_fn_bf16.data(), fn_out, fn_in);
        std::vector<double> w_fn_ref64(w_fn_base64.size());
        for (int o = 0; o < fn_out; ++o) {
            for (int i = 0; i < fn_in; ++i) {
                double d2 = 0.0;
                for (int k = 0; k < r2; ++k) {
                    d2 += b2_fn[static_cast<size_t>(o) * r2 + k] * a2_fn[static_cast<size_t>(k) * fn_in + i];
                }
                w_fn_ref64[static_cast<size_t>(o) * fn_in + i] =
                    w_fn_base64[static_cast<size_t>(o) * fn_in + i] + eff_s2 * d2;
            }
        }
        check(folded_fn && check_bf16_1ulp(w_fn_bf16, w_fn_ref64),
              "SwiftLoRAStack folds adapter2-only target accurately (<= 1 BF16 ULP)");

        std::string full_err;
        const bool full_ok = stack.verify_all_applied(&full_err);
        check(full_ok && full_err.empty() && stack.applied_count() == 4,
              "SwiftLoRAStack::verify_all_applied passes once 100% of targets across all adapters are folded");
    }
}

// ============================================================================
// 8. HTTP Server safe_json_dump UTF-8 Replacement Tests (CPU-only)
// ============================================================================
void test_safe_json_dump_cpu() {
    using namespace hf::nemochonk;

    // Truncated 2-byte UTF-8 umlaut ("Gr\xC3" from "Grüße") and truncated 4-byte emoji ("\xF0\x9F\x98")
    const nlohmann::json bad = {
        {"content", std::string("Gr\xC3")},
        {"reasoning_content", std::string("\xF0\x9F\x98")},
        {"valid_utf8", std::string("Gr\xC3\xBC\xC3\x9F" "e \xF0\x9F\x9A\x80")}
    };

    bool bare_threw = false;
    try {
        (void)bad.dump();
    } catch (const nlohmann::json::type_error&) {
        bare_threw = true;
    }
    check(bare_threw, "bare nlohmann::json::dump() throws type_error on truncated UTF-8");

    bool safe_threw = false;
    std::string dumped;
    try {
        dumped = safe_json_dump(bad);
    } catch (...) {
        safe_threw = true;
    }
    check(!safe_threw && !dumped.empty(),
          "safe_json_dump() serializes truncated UTF-8 without throwing");

    nlohmann::json reparsed;
    bool parse_ok = false;
    try {
        reparsed = nlohmann::json::parse(dumped);
        parse_ok = true;
    } catch (...) {
        parse_ok = false;
    }
    const std::string fffd = "\xEF\xBF\xBD";
    check(parse_ok &&
              reparsed.value("content", "") == ("Gr" + fffd) &&
              reparsed.value("reasoning_content", "").find(fffd) != std::string::npos &&
              reparsed.value("valid_utf8", "") == std::string("Gr\xC3\xBC\xC3\x9F" "e \xF0\x9F\x9A\x80"),
          "safe_json_dump() produces valid JSON with U+FFFD replacement while preserving valid UTF-8");
}

// ============================================================================
// 9. NemoChonkMoePool Safe In-Flight Eviction Filtering Tests (CPU-only)
// ============================================================================
void test_moe_safe_eviction_cpu() {
    using namespace hf::nemochonk;

    uint32_t super_mask[16] = {};
    super_mask[0] = (1u << 2);        // expert 2
    super_mask[15] = (1u << 31);      // expert 511
    check(!NemoChonkMoePool::is_super_expert(nullptr, 2) &&
              !NemoChonkMoePool::is_super_expert(super_mask, -1) &&
              !NemoChonkMoePool::is_super_expert(super_mask, 512) &&
              NemoChonkMoePool::is_super_expert(super_mask, 2) &&
              !NemoChonkMoePool::is_super_expert(super_mask, 3) &&
              NemoChonkMoePool::is_super_expert(super_mask, 511),
          "NemoChonkMoePool::is_super_expert handles bounds and 512-bit mask accurately");

    constexpr int num_slots = 6;
    constexpr int E = 32;
    constexpr uint64_t in_flight_clk = 100;
    constexpr uint32_t prot_thr = 4;

    int32_t slot_to_expert[num_slots] = {1, 2, 3, 4, 5, 6};
    uint64_t slot_last_use[num_slots] = {50, 10, 100, 120, 40, 60};
    uint32_t slot_freq[num_slots]     = {0,  0,  0,   0,   20, 1};
    uint8_t active_mask[E]            = {};
    active_mask[1] = 1; // slot 0 is active

    // Safe slots: only slot 4 (last_use=40 < 100, freq=20) and slot 5 (last_use=60 < 100, freq=1)
    const int safe_cnt_1 = NemoChonkMoePool::count_safe_evictable_slots(
        num_slots, slot_to_expert, slot_last_use, super_mask, active_mask, in_flight_clk);
    const int vic_strict_1 = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/true);
    check(safe_cnt_1 == 2 && vic_strict_1 == 5,
          "Safe eviction picks unprotected safe slot 5 and excludes active/super/in-flight slots");

    // Make slot 5 in-flight (>= in_flight_clk); only LFU-protected safe slot 4 remains safe
    slot_last_use[5] = 105;
    const int safe_cnt_2 = NemoChonkMoePool::count_safe_evictable_slots(
        num_slots, slot_to_expert, slot_last_use, super_mask, active_mask, in_flight_clk);
    const int vic_strict_2 = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/true);
    const int vic_nonstrict_2 = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/false);
    check(safe_cnt_2 == 1 && vic_strict_2 == 4 && vic_nonstrict_2 == 2,
          "Strict safe eviction skips in-flight tier-0 slots and picks safe tier-1 slot 4");

    // Make slot 4 in-flight too -> zero strictly safe slots exist -> clean -1 fallback
    slot_last_use[4] = 100;
    const int safe_cnt_0 = NemoChonkMoePool::count_safe_evictable_slots(
        num_slots, slot_to_expert, slot_last_use, super_mask, active_mask, in_flight_clk);
    const int vic_strict_0 = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/true);
    const int vic_nonstrict_0 = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/false);
    check(safe_cnt_0 == 0 && vic_strict_0 == -1 && vic_nonstrict_0 == 2,
          "Safe eviction returns -1 cleanly when no safe slot exists; non-strict fallback still protects active & super");

    // Empty slot (-1) is always safe regardless of slot_last_use and wins priority (tier -1)
    slot_to_expert[3] = -1;
    slot_last_use[3] = 999;
    const int safe_cnt_empty = NemoChonkMoePool::count_safe_evictable_slots(
        num_slots, slot_to_expert, slot_last_use, super_mask, active_mask, in_flight_clk);
    const int vic_strict_empty = NemoChonkMoePool::select_lfu_lru_victim(
        num_slots, slot_to_expert, slot_last_use, slot_freq, super_mask, active_mask,
        prot_thr, in_flight_clk, /*strict_in_flight_safe=*/true);
    check(safe_cnt_empty == 1 && vic_strict_empty == 3,
          "Empty VRAM slot (-1) is always strictly safe and selected with highest priority");
}

// ============================================================================
// 10. Weg-1 Part A: MTP Draft-K, PSR Rerank, Belady Eviction, MoE Telemetry
// ============================================================================
void test_weg1_part_a_cpu() {
    using namespace hf::nemochonk;

    // 10a. Configurable NemoChonk MTP Draft Depth (--draft-k 1..6 & NEFON_NEMOCHONK_DRAFT_K)
    {
        check(NemoChonkEngine::resolve_mtp_draft_k(0, 3, nullptr) == 3 &&
                  NemoChonkEngine::resolve_mtp_draft_k(1, 3, nullptr) == 1 &&
                  NemoChonkEngine::resolve_mtp_draft_k(2, 3, nullptr) == 2 &&
                  NemoChonkEngine::resolve_mtp_draft_k(3, 3, nullptr) == 3 &&
                  NemoChonkEngine::resolve_mtp_draft_k(5, 3, nullptr) == 5 &&
                  NemoChonkEngine::resolve_mtp_draft_k(0, 3, "1") == 1 &&
                  NemoChonkEngine::resolve_mtp_draft_k(0, 3, "6") == 6 &&
                  NemoChonkEngine::resolve_mtp_draft_k(1, 3, "3") == 1 &&
                  NemoChonkEngine::resolve_mtp_draft_k(9, 2, nullptr) == NemoChonkEngine::DEFAULT_MAX_SPEC_K &&
                  NemoChonkEngine::resolve_mtp_draft_k(0, 2, nullptr) == 2,
              "MTP draft_k resolution: default=mtp_depth, CLI/env support up to MAX_SPEC_K=6");
    }

    // 10b. PSR Training-Free Cache-Prior Reranking (arXiv:2610.34721)
    {
        constexpr int M = 2;
        constexpr int E = 32;
        constexpr int K = 10;
        constexpr float routed_scale = 3.16f;

        // Deterministic logits: experts 0..9 are highest for token 0; experts 10..19 for token 1.
        std::vector<float> logits(M * E, -4.0f);
        std::vector<float> biases(E, 0.0f);
        for (int e = 0; e < E; ++e) {
            // Token 0: descending logits from e=0 (5.0) down to e=31 (-1.2)
            logits[0 * E + e] = 5.0f - 0.2f * static_cast<float>(e);
            // Token 1: shifted pattern where e=10..19 are top-10, and e=20..31 are resident candidates
            logits[1 * E + e] = -2.0f;
        }
        for (int i = 0; i < 10; ++i) {
            logits[1 * E + (10 + i)] = 4.0f - 0.15f * static_cast<float>(i);
        }
        // Make resident candidates for token 1: e=25 (highest), e=22 (2nd), e=28 (3rd)
        logits[1 * E + 25] = 1.5f;
        logits[1 * E + 22] = 1.2f;
        logits[1 * E + 28] = 0.9f;

        // Tier-0 VRAM residency table:
        // Token 0 top-10 are 0..9:
        //   rank 0 (e=0): COLD  (MUST BE PROTECTED by psr_protect=2!)
        //   rank 1 (e=1): COLD  (MUST BE PROTECTED by psr_protect=2!)
        //   rank 2 (e=2): COLD  (highest-scoring cold in rank 2..9 -> kept if psr_cap>=1)
        //   rank 3 (e=3): RESIDENT (slot 0)
        //   rank 4 (e=4): COLD  (2nd highest cold in rank 2..9 -> kept if psr_cap>=2, replaced if psr_cap==1)
        //   rank 5 (e=5): RESIDENT (slot 1)
        //   rank 6 (e=6): COLD  (excess cold -> replaced!)
        //   rank 7 (e=7): COLD  (excess cold -> replaced!)
        //   rank 8 (e=8): COLD  (excess cold -> replaced!)
        //   rank 9 (e=9): COLD  (lowest-scoring excess cold -> replaced!)
        // Resident outside top-10 for token 0: e=12 (highest), e=15, e=18, e=22, e=25, e=28
        std::vector<int32_t> expert_to_slot(E, -1);
        expert_to_slot[3]  = 0;
        expert_to_slot[5]  = 1;
        expert_to_slot[12] = 2;
        expert_to_slot[15] = 3;
        expert_to_slot[18] = 4;
        expert_to_slot[22] = 5;
        expert_to_slot[25] = 6;
        expert_to_slot[28] = 7;

        std::vector<int32_t> base_ids(M * K);
        std::vector<float> base_w(M * K);
        cpu_ref::router_topk_cpu(
            logits.data(), biases.data(), /*bias_on_logits=*/false, routed_scale,
            base_ids.data(), base_w.data(), M, E, K);

        // Case 1: psr_cap == 0 -> strict bit-exact no-op
        {
            auto ids = base_ids;
            auto w = base_w;
            const uint64_t r = nemochonk_psr_rerank_cpu(
                logits.data(), biases.data(), false, expert_to_slot.data(), routed_scale,
                ids.data(), w.data(), M, E, K, /*psr_cap=*/0, /*psr_protect=*/2);
            check(r == 0 && ids == base_ids && w == base_w,
                  "PSR rerank: psr_cap=0 is a bit-exact no-op");
        }

        // Case 2: psr_cap == 2, psr_protect == 2 on Token 0 (6 cold in rank 2..9 -> 4 replaced)
        //         and Token 1 (top-10 are 10..19; 10,11 protected; 12,15,18 resident; 13,14,16,17,19 cold=5 -> 3 replaced by 25,22,28)
        {
            auto ids = base_ids;
            auto w = base_w;
            const uint64_t r = nemochonk_psr_rerank_cpu(
                logits.data(), biases.data(), false, expert_to_slot.data(), routed_scale,
                ids.data(), w.data(), M, E, K, /*psr_cap=*/2, /*psr_protect=*/2);

            // Token 0 checks:
            //   ranks 0,1 = 0,1 (protected cold, untouched!)
            //   rank 2 = 2 (1st kept cold), rank 3 = 3 (resident), rank 4 = 4 (2nd kept cold), rank 5 = 5 (resident)
            //   ranks 6,7,8,9 (cold 6,7,8,9) replaced by highest-scoring resident not in top-10: 12, 15, 18, 22!
            const bool t0_prot_ok = (ids[0] == 0 && ids[1] == 1);
            const bool t0_kept_ok = (ids[2] == 2 && ids[3] == 3 && ids[4] == 4 && ids[5] == 5);
            const bool t0_repl_ok = (ids[6] == 12 && ids[7] == 15 && ids[8] == 18 && ids[9] == 22);

            // Token 1 checks:
            //   ranks 0,1 = 10,11 (protected cold!)
            //   cold in ranks 2..9: 13 (kept), 14 (kept), 16, 17, 19 (3 excess -> replaced by 25, 22, 28!)
            const bool t1_prot_ok = (ids[K + 0] == 10 && ids[K + 1] == 11);
            int t1_cold_unprot = 0;
            bool t1_has_25 = false, t1_has_22 = false, t1_has_28 = false;
            bool no_dups = true;
            for (int m = 0; m < M; ++m) {
                for (int a = 0; a < K; ++a) {
                    for (int b = a + 1; b < K; ++b) {
                        if (ids[m * K + a] == ids[m * K + b]) no_dups = false;
                    }
                }
            }
            for (int k = 2; k < K; ++k) {
                const int e = ids[K + k];
                if (expert_to_slot[e] < 0) ++t1_cold_unprot;
                if (e == 25) t1_has_25 = true;
                if (e == 22) t1_has_22 = true;
                if (e == 28) t1_has_28 = true;
            }

            // Weight renormalization check (NORMALIZED_SIGMOID -> sum == routed_scale)
            bool renorm_ok = true;
            for (int m = 0; m < M; ++m) {
                float wsum = 0.0f, raw_sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    wsum += w[m * K + k];
                    raw_sum += sigmoid_ref(logits[m * E + ids[m * K + k]]);
                }
                if (std::fabs(wsum - routed_scale) > 1e-4f) renorm_ok = false;
                for (int k = 0; k < K; ++k) {
                    const float expected = sigmoid_ref(logits[m * E + ids[m * K + k]]) / raw_sum * routed_scale;
                    if (std::fabs(w[m * K + k] - expected) > 1e-5f) renorm_ok = false;
                }
            }

            check(r == 7 && t0_prot_ok && t0_kept_ok && t0_repl_ok &&
                      t1_prot_ok && t1_cold_unprot == 2 && t1_has_25 && t1_has_22 && t1_has_28 &&
                      no_dups && renorm_ok,
                  "PSR rerank: protects top-2, keeps top psr_cap cold, replaces excess with best VRAM hits, renormalizes to routed_scale");
        }

        // Case 3: Limited resident candidates (only 1 spare resident expert available for 4 excess cold)
        // Must replace ONLY the absolute lowest-scoring cold expert (rank 9 -> e=9) and keep ranks 6,7,8!
        {
            std::vector<int32_t> scarce_slot(E, -1);
            scarce_slot[3]  = 0;
            scarce_slot[5]  = 1;
            scarce_slot[20] = 2; // only 1 spare VRAM-resident expert outside top-10!
            std::vector<int32_t> ids(base_ids.begin(), base_ids.begin() + K);
            std::vector<float> w(base_w.begin(), base_w.begin() + K);
            const uint64_t r = nemochonk_psr_rerank_cpu(
                logits.data(), biases.data(), false, scarce_slot.data(), routed_scale,
                ids.data(), w.data(), 1, E, K, /*psr_cap=*/2, /*psr_protect=*/2);
            check(r == 1 && ids[6] == 6 && ids[7] == 7 && ids[8] == 8 && ids[9] == 20,
                  "PSR rerank: scarce VRAM resident pool replaces lowest-scoring excess cold expert first");
        }

        // Case 4: Strict zero cold cap with scarce VRAM pool (8 resident < K=10, allow_zero_cap=true, psr_protect=2)
        // With eff_protect=0 forced on strict0, all 8 cold entries are excess, and the 6 spare resident
        // candidates replace the 6 lowest-scoring cold entries (ranks 2,4,6,7,8,9), leaving ranks 0..1 intact.
        {
            std::vector<int32_t> ids(base_ids.begin(), base_ids.begin() + K);
            std::vector<float> w(base_w.begin(), base_w.begin() + K);
            const uint64_t r = nemochonk_psr_rerank_cpu(
                logits.data(), biases.data(), false, expert_to_slot.data(), routed_scale,
                ids.data(), w.data(), 1, E, K, /*psr_cap=*/0, /*psr_protect=*/2, /*allow_zero_cap=*/true);
            int unprot_cold = 0;
            for (int k = 2; k < K; ++k) {
                if (expert_to_slot[ids[k]] < 0) ++unprot_cold;
            }
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) wsum += w[k];
            check(r == 6 && ids[0] == 0 && ids[1] == 1 && unprot_cold == 0 &&
                      std::fabs(wsum - routed_scale) < 1e-4f,
                  "PSR rerank: strict0 with scarce pool replaces 6 lowest cold experts and renormalizes");
        }

        // Case 5: Strict zero cold cap with sufficient VRAM pool (>= K resident experts) across M=1, 4, 32
        // Must force eff_protect=0 so NOT EVEN top k=0,1 remain cold!
        {
            std::vector<int32_t> full_enough_slot(E, -1);
            int slot_idx = 0;
            for (int e = 12; e < 28; ++e) full_enough_slot[size_t(e)] = slot_idx++; // 16 resident >= K=10, while 0..11 are ALL cold!
            bool all_zero_cold = true;
            for (int test_m : {1, 4, 32}) {
                std::vector<float> ml(size_t(test_m) * E, -5.0f);
                for (int m = 0; m < test_m; ++m) {
                    for (int e = 0; e < E; ++e) {
                        // Force top-K to start with cold experts 0..9 (including k=0,1!)
                        ml[size_t(m) * E + e] = 6.0f - 0.15f * float((e + m) % E);
                    }
                    // Ensure k=0,1 are definitely cold (<12)
                    ml[size_t(m) * E + (m % 6)] = 10.0f;
                    ml[size_t(m) * E + ((m + 1) % 6)] = 9.5f;
                }
                std::vector<int32_t> mids(size_t(test_m) * K);
                std::vector<float> mw(size_t(test_m) * K);
                cpu_ref::router_topk_cpu(
                    ml.data(), biases.data(), false, routed_scale,
                    mids.data(), mw.data(), test_m, E, K);
                const uint64_t rr = nemochonk_psr_rerank_cpu(
                    ml.data(), biases.data(), false, full_enough_slot.data(), routed_scale,
                    mids.data(), mw.data(), test_m, E, K, /*psr_cap=*/0, /*psr_protect=*/2, /*allow_zero_cap=*/true);
                if (rr == 0) all_zero_cold = false;
                for (int m = 0; m < test_m; ++m) {
                    float ws = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const int32_t e = mids[size_t(m) * K + k];
                        if (e < 0 || e >= E || full_enough_slot[size_t(e)] < 0) all_zero_cold = false;
                        for (int k2 = k + 1; k2 < K; ++k2) {
                            if (mids[size_t(m) * K + k2] == e) all_zero_cold = false;
                        }
                        ws += mw[size_t(m) * K + k];
                    }
                    if (std::fabs(ws - routed_scale) > 1e-4f) all_zero_cold = false;
                }
            }
            check(all_zero_cold,
                  "PSR rerank: strict0 (allow_zero_cap=true, psr_cap=0, psr_protect=2) guarantees 0 cold experts including k=0,1 across M=1,4,32");
        }
    }

    // 10c. Belady / Farthest-Future Eviction (arXiv:2611.15842) strictly beats LRU on lookahead trace
    {
        // Unit check: exact priority (empty > largest next_use_dist > LFU/LRU tie-break > super; dist==0 never evicted)
        constexpr int S = 5;
        constexpr int E = 16;
        int32_t s2e[S]      = {1, 2, 3, 4, 5};
        uint64_t last_use[S] = {10, 20, 30, 40, 50};
        uint32_t freq[S]     = {1,  1,  20, 1,  1};
        uint32_t sup[16]     = {};
        sup[0] = (1u << 5); // expert 5 (slot 4) is super-expert
        uint8_t active[E]    = {};
        uint32_t dist[S]     = {0u, 2u, UINT32_MAX, 4u, UINT32_MAX};

        // Slot 0 has dist==0 (current wave, never evict)
        // Slot 2 has dist==UINT32_MAX (not needed in lookahead, even though LFU freq=20!)
        // Slot 4 has dist==UINT32_MAX but is super-expert
        // -> Belady MUST evict slot 2!
        const int v_belady = NemoChonkMoePool::select_belady_victim(
            S, s2e, last_use, freq, sup, active, dist, /*prot_thr=*/4u);
        check(v_belady == 2,
              "Belady victim: evicts largest next_use_dist (UINT32_MAX) over nearer future slots and protects dist==0 & super");

        // Tie-break check: slots 1 and 3 both have UINT32_MAX, unprotected; slot 1 is older (age 20 < 40) -> slot 1 wins
        dist[1] = UINT32_MAX;
        dist[2] = 1u;
        dist[3] = UINT32_MAX;
        const int v_tie = NemoChonkMoePool::select_belady_victim(
            S, s2e, last_use, freq, sup, active, dist, /*prot_thr=*/4u);
        check(v_tie == 1,
              "Belady victim: breaks equal next_use_dist ties with LFU/LRU clock");

        // Multi-step trace simulation: cache size 4, cyclic working set of 5 experts (0,1,2,3,4) repeated 4x.
        // Classic Belady vs LRU benchmark:
        //   - Pure LRU suffers 100% miss rate after initial fill on a (C+1)-cycle (20 misses on 20 accesses)!
        //   - Belady (OPT) evicts the farthest-future expert and hits ~55%+ (strictly fewer misses)!
        constexpr int C = 4;
        constexpr int NE = 8;
        const std::vector<int32_t> trace = {
            0, 1, 2, 3, 4,
            0, 1, 2, 3, 4,
            0, 1, 2, 3, 4,
            0, 1, 2, 3, 4
        };
        const int T = static_cast<int>(trace.size());

        auto run_sim = [&](bool use_belady) -> int {
            std::vector<int32_t> slot_e(C, -1);
            std::vector<int32_t> e_slot(NE, -1);
            std::vector<uint64_t> luse(C, 0);
            std::vector<uint32_t> lfreq(C, 0);
            uint32_t empty_sup[16] = {};
            uint64_t clk = 0;
            int misses = 0;
            std::vector<uint32_t> ndist(C, UINT32_MAX);
            for (int t = 0; t < T; ++t) {
                const int e = trace[static_cast<size_t>(t)];
                if (e_slot[static_cast<size_t>(e)] >= 0) {
                    const int s = e_slot[static_cast<size_t>(e)];
                    luse[static_cast<size_t>(s)] = ++clk;
                    continue;
                }
                ++misses;
                std::vector<uint8_t> act(NE, 0);
                act[static_cast<size_t>(e)] = 1;
                int vic = -1;
                if (use_belady) {
                    NemoChonkMoePool::compute_belady_next_use_dist(
                        C, slot_e.data(), e_slot.data(), act.data(),
                        (t + 1 < T) ? (trace.data() + t + 1) : nullptr,
                        T - (t + 1), /*ids_per_step=*/1, NE, ndist.data());
                    vic = NemoChonkMoePool::select_belady_victim(
                        C, slot_e.data(), luse.data(), lfreq.data(),
                        empty_sup, act.data(), ndist.data(), /*prot_thr=*/100u);
                } else {
                    vic = NemoChonkMoePool::select_lfu_lru_victim(
                        C, slot_e.data(), luse.data(), lfreq.data(),
                        empty_sup, act.data(), /*prot_thr=*/100u, 0, false, nullptr);
                }
                const int old_e = slot_e[static_cast<size_t>(vic)];
                if (old_e >= 0) e_slot[static_cast<size_t>(old_e)] = -1;
                slot_e[static_cast<size_t>(vic)] = e;
                e_slot[static_cast<size_t>(e)] = vic;
                luse[static_cast<size_t>(vic)] = ++clk;
            }
            return misses;
        };

        const int lru_misses = run_sim(false);
        const int belady_misses = run_sim(true);
        // On a 5-cycle of length 20 with cache size 4: LRU gets 20 misses, Belady gets 9 misses!
        check(lru_misses == 20 && belady_misses < lru_misses && belady_misses <= 10,
              "Belady eviction strictly beats LRU on multi-step lookahead trace (9 vs 20 misses)");
    }

    // 10d. Per-Token MoE Cache Telemetry formatting
    {
        MoeCacheStats st{};
        st.total_tokens = 256;
        st.total_token_layers = 256 * 28;
        st.total_routed_slots = 256 * 28 * 10;
        st.total_vram_hits = 57344;  // 80.00%
        st.total_ram_misses = 14336; // 2.00 misses/layer, 56.00 misses/tok
        st.total_psr_reranks = 512;
        st.dma_bytes = 512ULL * 1024ULL * 1024ULL; // 512.00 MiB, 2.00 MiB/tok
        const std::string line = NemoChonkMoePool::format_stats_summary(st, "periodic");
        check(line.find("[NemoChonkMoE][stats:periodic]") != std::string::npos &&
                  line.find("slot_hit_rate=80.00%") != std::string::npos &&
                  line.find("misses/layer=2.00") != std::string::npos &&
                  line.find("misses/tok=56.00") != std::string::npos &&
                  line.find("psr_reranks=512") != std::string::npos &&
                  line.find("dma_bytes=536870912") != std::string::npos &&
                  line.find("dma_mib=512.00") != std::string::npos &&
                  line.find("dma_mib/tok=2.00") != std::string::npos,
              "MoE telemetry summary formats slot_hit_rate%, misses, psr_reranks, and dma_bytes/dma_mib accurately");
    }
}

void test_batch1_correctness_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== Batch 1 Correctness Tests (Prefix Plan, rsLoRA Default, Stream [THINK]) ===\n");

    // 11a. Prefix-cache plan: prefix_hit > current_seq_len() must reset cleanly with eval_start=0
    {
        const auto p1 = plan_nemochonk_prefill(/*prompt_len=*/300, /*raw_prefix_hit=*/256, /*current_seq_len=*/0);
        check(p1.prefix_hit == 256 && p1.eval_start == 0 && p1.reset_before_prefill,
              "plan_nemochonk_prefill: prefix_hit=256 > cur_len=0 resets and evaluates from start_pos=0");

        const auto p2 = plan_nemochonk_prefill(/*prompt_len=*/256, /*raw_prefix_hit=*/256, /*current_seq_len=*/100);
        check(p2.prefix_hit == 255 && p2.eval_start == 0 && p2.reset_before_prefill,
              "plan_nemochonk_prefill: raw_prefix_hit >= prompt_len clamps to prompt_len-1 and resets when > cur_len");

        const auto p3 = plan_nemochonk_prefill(/*prompt_len=*/400, /*raw_prefix_hit=*/256, /*current_seq_len=*/300);
        check(p3.prefix_hit == 256 && p3.eval_start == 0 && !p3.reset_before_prefill,
              "plan_nemochonk_prefill: prefix_hit <= cur_len keeps live state for eval_prefill(start_pos=0) verification");

        const auto p4 = plan_nemochonk_prefill(/*prompt_len=*/0, /*raw_prefix_hit=*/0, /*current_seq_len=*/50);
        check(p4.prefix_hit == 0 && p4.eval_start == 0 && !p4.reset_before_prefill,
              "plan_nemochonk_prefill: empty prompt handled safely");
    }

    // 11b. SwiftLoRA use_rslora default must be false (matching PEFT default: alpha / r)
    {
        namespace fs = std::filesystem;
        const fs::path ad_dir = fs::temp_directory_path() / "nefon_test_rslora_default_false";
        std::error_code ec;
        fs::remove_all(ad_dir, ec);
        fs::create_directories(ad_dir, ec);

        // Omit "use_rslora" completely from adapter_config.json
        nlohmann::json jcfg = {{"r", 16}, {"lora_alpha", 32.0}};
        {
            std::ofstream os(ad_dir / "adapter_config.json");
            os << jcfg.dump(2);
        }
        // Minimal valid adapter_model.safetensors with 1 F32 A/B pair
        {
            const int r = 16, in_d = 4, out_d = 4;
            std::vector<float> a(size_t(r * in_d), 0.25f);
            std::vector<float> b(size_t(out_d * r), 0.5f);
            const size_t a_bytes = a.size() * sizeof(float);
            const size_t b_bytes = b.size() * sizeof(float);
            nlohmann::json hdr = {
                {"base_model.model.layers.0.attention.wq.lora_A.weight", {
                    {"dtype", "F32"}, {"shape", {r, in_d}}, {"data_offsets", {0, a_bytes}}}},
                {"base_model.model.layers.0.attention.wq.lora_B.weight", {
                    {"dtype", "F32"}, {"shape", {out_d, r}}, {"data_offsets", {a_bytes, a_bytes + b_bytes}}}}
            };
            const std::string hs = hdr.dump();
            const uint64_t hlen = hs.size();
            std::ofstream os(ad_dir / "adapter_model.safetensors", std::ios::binary);
            os.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
            os.write(hs.data(), std::streamsize(hs.size()));
            os.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a_bytes));
            os.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b_bytes));
        }

        NemoChonkConfig cfg;
        cfg.n_sublayers = 1;
        cfg.hybrid_layer_pattern = "*";
        cfg.parse_hybrid_pattern();
        SwiftLoRAAdapter ad;
        ad.load(ad_dir.string(), cfg, /*user_lora_scale=*/1.0f);
        // PEFT default: alpha/r = 32/16 = 2.0 (NOT alpha/sqrt(r) = 8.0)
        check(!ad.use_rslora && std::fabs(ad.effective_scale - 2.0f) < 1e-6f,
              "SwiftLoRAAdapter omits use_rslora -> defaults to false (effective_scale = alpha/r = 2.0)");
        fs::remove_all(ad_dir, ec);
    }

    // 11c. Mistral5StreamParser handles leading whitespace before [THINK] and preserves whitespace otherwise
    {
        Mistral5StreamParser sp(false);
        std::string r_all, c_all;
        const char* chunks[] = {"  ", "\n", "[TH", "INK]step", " 1[/THI", "NK]done"};
        for (const char* ch : chunks) {
            auto [r, c] = sp.feed(ch);
            r_all += r;
            c_all += c;
        }
        auto [rf, cf] = sp.finish();
        r_all += rf;
        c_all += cf;
        check(r_all == "step 1" && c_all == "done",
              "Mistral5StreamParser detects [THINK] after leading whitespace across split chunks");

        Mistral5StreamParser sp2(false);
        auto [r1, c1] = sp2.feed("  \n");
        auto [r2, c2] = sp2.feed("hello");
        auto [r3, c3] = sp2.finish();
        check((r1 + r2 + r3).empty() && (c1 + c2 + c3) == "  \nhello",
              "Mistral5StreamParser preserves leading whitespace when stream does not start with [THINK]");
    }

    // 11d. Heterogeneous layer-adaptive REAM params.json parsing (num_experts_per_layer, by_block, tie_embeddings)
    {
        const std::string j1 = R"({
            "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
            "tie_embeddings": true,
            "moe": {
                "num_experts": 14,
                "num_experts_per_layer": [16, 12],
                "top_k": 2,
                "expert_hidden_dim": 128,
                "expert_latent_dim": 128
            },
            "exl3_quant": {
                "format": "nemochonk_exl3_v5",
                "recipe": "nemochonk_ream448_2p15_24gb",
                "key_format": "nefon"
            }
        })";
        const auto c1 = NemoChonkConfig::parse_params_json_string(j1);
        check(c1.tied_embeddings &&
              c1.num_moe_layers == 2 &&
              c1.moe_num_experts == 14 &&
              c1.moe_experts_for_layer(0) == 16 &&
              c1.moe_experts_for_layer(1) == 12 &&
              c1.max_moe_num_experts() == 16,
              "NemoChonkConfig parses moe.num_experts_per_layer [16, 12] + tie_embeddings + exl3_quant");

        const std::string j2 = R"({
            "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
            "moe": {
                "num_experts": 14,
                "num_experts_by_block": {"0": 18, "1": 10},
                "top_k": 2
            }
        })";
        const auto c2 = NemoChonkConfig::parse_params_json_string(j2);
        check(c2.moe_experts_for_layer(0) == 18 &&
              c2.moe_experts_for_layer(1) == 10 &&
              c2.max_moe_num_experts() == 18,
              "NemoChonkConfig resolves moe.num_experts_by_block when num_experts_per_layer omitted");
    }

    // 11e. Half-Life-48 eviction ranking, --hot-file CLI flag, and new NEFON_NEMOCHONK_* settings registry
    {
        const int32_t s2e[4] = {10, 11, 12, 13};
        const uint64_t lru[4] = {100, 101, 102, 103};
        const uint32_t freq[4] = {16, 16, 16, 16};
        const uint32_t sup[16] = {};
        float hot_fast[16] = {};
        hot_fast[10] = 5.0f;
        hot_fast[11] = 1.2f; // lowest fast-decayed score -> should be evicted first
        hot_fast[12] = 9.0f;
        hot_fast[13] = 3.5f;
        const int v1 = NemoChonkMoePool::select_lfu_lru_victim(
            4, s2e, lru, freq, sup, nullptr, 4u, 0, false, nullptr, hot_fast);
        check(v1 == 1, "Half-Life-48 select_lfu_lru_victim evicts lowest hot_fast slot first");

        // Belady + Half-Life-48 tie-break: slots 0, 1, 2 have equal farthest dist=UINT32_MAX, slot 3 has dist=1
        const uint32_t dist[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, 1u};
        hot_fast[11] = 8.0f;
        hot_fast[10] = 0.5f; // now slot 0 has lowest hot_fast among UINT32_MAX dist slots
        const int v2 = NemoChonkMoePool::select_lfu_lru_victim(
            4, s2e, lru, freq, sup, nullptr, 4u, 0, false, dist, hot_fast);
        check(v2 == 0, "Belady + Half-Life-48 evicts lowest hot_fast among equal farthest-future slots");

        // --hot-file CLI parsing
        const char* argv_cli[] = {"nefon-serve", "--model", "/tmp/m", "--hot-file", "/tmp/nc.hot"};
        const auto cli = hf::parse_serve_cli(5, argv_cli);
        check(cli.hot_file == "/tmp/nc.hot", "parse_serve_cli parses --hot-file cleanly");

        // Settings registry recognizes all new NemoChonk speedup + Phase-4A env flags
        const char* new_flags[] = {
            "NEFON_NEMOCHONK_SPEC_MIN",
            "NEFON_NEMOCHONK_SPEC_CHAIN1",
            "NEFON_NEMOCHONK_SPEC_CHAIN2",
            "NEFON_NEMOCHONK_DRAFT_SHORTLIST",
            "NEFON_NEMOCHONK_DRAFT_SHORTLIST_DECAY",
            "NEFON_NEMOCHONK_W2_SPARSE",
            "NEFON_NEMOCHONK_W2_SPARSITY_PROBE",
            "NEFON_NEMOCHONK_HOT_FILE",
            "NEFON_NEMOCHONK_XC_HALF",
            "NEFON_NEMOCHONK_KV_HOST",
            "NEFON_NEMOCHONK_IDX_INT4",
        };
        bool all_reg = true;
        for (const char* fn : new_flags) {
            if (hf::settings::find_spec(fn) == nullptr) all_reg = false;
        }
        check(all_reg, "settings_registry registers all new NEFON_NEMOCHONK_* speedup + Phase-4A flags");

        // Phase-4A CLI flags: --dsa-kv-host, --no-dsa-kv-host, --prefix-ring-gib
        const char* argv_p4a[] = {"nefon-serve", "--model", "/tmp/m", "--dsa-kv-host", "--prefix-ring-gib", "8"};
        const auto cli_p4a = hf::parse_serve_cli(6, argv_p4a);
        check(cli_p4a.dsa_kv_host == 1 && cli_p4a.prefix_ring_gib_explicit && cli_p4a.ecfg.prefix_ring_gib == 8,
              "Phase-4A parse_serve_cli parses --dsa-kv-host & --prefix-ring-gib cleanly");

        const char* argv_p4a_no[] = {"nefon-serve", "--model", "/tmp/m", "--no-dsa-kv-host", "--no-prefix-ring"};
        const auto cli_p4a_no = hf::parse_serve_cli(5, argv_p4a_no);
        check(cli_p4a_no.dsa_kv_host == 0 && !cli_p4a_no.ecfg.alloc_prefix_ring,
              "Phase-4A parse_serve_cli parses --no-dsa-kv-host & --no-prefix-ring cleanly");

        // Phase-4A WHT-128 INT4 row stride & 3-bucket MQA split regime check
        check(dsa_idx_k_row_bytes_i4(128) == 72, "Phase-4A dsa_idx_k_row_bytes_i4(128) == 72 bytes (8B aligned, group-32 FP16 scales)");
        std::vector<int> m1_splits, m4_splits;
        for (int sel = 1; sel <= 2048; ++sel) {
            const int s1 = compute_dsa_mqa_splits_bucketed(sel, 1, 256, 16);
            const int s4 = compute_dsa_mqa_splits_bucketed(sel, 4, 256, 16);
            if (m1_splits.empty() || m1_splits.back() != s1) m1_splits.push_back(s1);
            if (m4_splits.empty() || m4_splits.back() != s4) m4_splits.push_back(s4);
        }
        check(m1_splits.size() == 3 && m1_splits[0] == 1 && m1_splits[1] == 16 && m1_splits[2] == 64 &&
              m4_splits.size() == 3 && m4_splits[0] == 1 && m4_splits[1] == 4 && m4_splits[2] == 16,
              "Phase-4A 3-bucket DSA MQA splits produce exactly 3 regimes {1,16,64} (M=1) and {1,4,16} (M=4)");
    }
}

// ============================================================================
// 12. Serving Quick-Wins (cache_control + Pi Usage, PriorityQueue + /api/warm,
//     Reasoning-Aware Constrained Decoding ab [/THINK], Opt-In NoWait Bias)
// ============================================================================
void test_serving_quick_wins_cpu() {
    using namespace hf::nemochonk;
    using nlohmann::json;

    // 12a. Anthropic cache_control: ephemeral (system, messages, tools) + Usage (Anthropic & OpenAI/Pi)
    {
        TekkenTokenizer tok;
        tok.load_from_json_string(make_synthetic_tekken_json());
        Mistral5ChatEncoder enc(tok);

        json anth_body = {
            {"model", "nemochonk-nano-95b-a7b-preview"},
            {"system", json::array({
                {{"type", "text"}, {"text", "You are a helpful coding agent."}, {"cache_control", {{"type", "ephemeral"}}}}
            })},
            {"tools", json::array({
                {{"name", "read_file"}, {"description", "Read file"},
                 {"input_schema", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}},
                 {"cache_control", {{"type", "ephemeral"}}}}
            })},
            {"messages", json::array({
                {{"role", "user"}, {"content", json::array({
                    {{"type", "text"}, {"text", "hello world"}, {"cache_control", {{"type", "ephemeral"}}}}
                })}},
                {{"role", "assistant"}, {"content", json::array({
                    {{"type", "text"}, {"text", "hello"}}
                })}},
                {{"role", "user"}, {"content", "next turn"}}
            })}
        };

        json o_msgs, o_tools;
        std::vector<int> msg_breaks;
        hf::convert_anthropic_to_openai(anth_body, o_msgs, o_tools, &msg_breaks);
        const auto cc = extract_anthropic_cache_control(anth_body, msg_breaks);
        check(cc.has_any && cc.system_marked && cc.tools_marked &&
              cc.message_indices.size() == 2 && cc.message_indices[0] == 0 && cc.message_indices[1] == 1,
              "QuickWin-1: extract_anthropic_cache_control detects system, tools, and message breakpoints");

        ChatEncodeOptions copts;
        copts.add_generation_prompt = true;
        copts.enable_thinking = false;
        std::vector<int> msg_ends;
        int tools_end = 0;
        const auto ids_bound = enc.render_tokens_with_boundaries(o_msgs, o_tools, copts, &msg_ends, &tools_end);
        const auto ids_plain = enc.render_tokens(o_msgs, o_tools, copts);
        check(ids_bound == ids_plain && msg_ends.size() == o_msgs.size() && tools_end > 0,
              "QuickWin-1: render_tokens_with_boundaries matches render_tokens bit-for-bit with msg & tools boundaries");

        const auto offs = resolve_cache_control_offsets(cc, msg_ends, tools_end, static_cast<int>(ids_bound.size()));
        check(offs.size() == 3 && offs[0] < offs[1] && offs[1] < offs[2] && offs.back() < static_cast<int>(ids_bound.size()),
              "QuickWin-1: resolve_cache_control_offsets produces sorted unique system/tools/msg token offsets");

        // OpenAI-style Pi/Cline message + tool cache_control accepted cleanly
        json pi_body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", json::array({
                    {{"type", "text"}, {"text", "sys"}, {"cache_control", {{"type", "ephemeral"}}}}
                })}},
                {{"role", "user"}, {"content", "hi"}}
            })},
            {"tools", json::array({
                {{"type", "function"}, {"function", {{"name", "run"}, {"parameters", {{"type", "object"}}}}},
                 {"cache_control", {{"type", "ephemeral"}}}}
            })}
        };
        const auto pi_cc = extract_anthropic_cache_control(pi_body);
        check(pi_cc.has_any && pi_cc.system_marked && pi_cc.tools_marked && pi_cc.message_indices.size() == 1,
              "QuickWin-1: OpenAI/Pi cache_control annotations on messages & tools parsed cleanly");

        // Anthropic usage invariants across all scenarios
        const auto u_cold_cc = compute_anthropic_usage(1000, 0, 50, true, 800, true);
        check(u_cold_cc.cache_read_input_tokens == 0 &&
              u_cold_cc.cache_creation_input_tokens == 800 &&
              u_cold_cc.input_tokens == 200 &&
              u_cold_cc.output_tokens == 50,
              "QuickWin-1: Anthropic usage cold miss with cache_control@800 -> create=800, read=0, input=200");

        const auto u_warm_cc = compute_anthropic_usage(1000, 768, 40, true, 800, true);
        check(u_warm_cc.cache_read_input_tokens == 768 &&
              u_warm_cc.cache_creation_input_tokens == 32 &&
              u_warm_cc.input_tokens == 200 &&
              (u_warm_cc.input_tokens + u_warm_cc.cache_creation_input_tokens + u_warm_cc.cache_read_input_tokens == 1000),
              "QuickWin-1: Anthropic usage warm hit@768 with cache_control@800 -> read=768, create=32, input=200");

        const auto u_past_bp = compute_anthropic_usage(1000, 900, 10, true, 800, true);
        check(u_past_bp.cache_read_input_tokens == 900 &&
              u_past_bp.cache_creation_input_tokens == 0 &&
              u_past_bp.input_tokens == 100,
              "QuickWin-1: Anthropic usage hit past breakpoint -> read=900, create=0, input=100");

        const auto u_no_cc = compute_anthropic_usage(1000, 512, 20, false, 0, true);
        check(u_no_cc.cache_read_input_tokens == 512 &&
              u_no_cc.cache_creation_input_tokens == 0 &&
              u_no_cc.input_tokens == 488,
              "QuickWin-1: Anthropic usage without cache_control -> read=512, create=0, input=488");

        const auto u_oai = hf::make_openai_usage(1000, 42, 768);
        check(u_oai["prompt_tokens"] == 1000 &&
              u_oai["completion_tokens"] == 42 &&
              u_oai["total_tokens"] == 1042 &&
              u_oai["prompt_tokens_details"]["cached_tokens"] == 768,
              "QuickWin-1: OpenAI/Pi usage reports prompt_tokens_details.cached_tokens consistently");
    }

    // 12b. Priority Queue (High > Normal > Background, FIFO within level, Anti-Starvation, Cancel-Safety) + /api/warm
    {
        check(parse_request_priority("high", json::object()) == RequestPriority::High &&
              parse_request_priority("interactive", json::object()) == RequestPriority::High &&
              parse_request_priority("", json{{"priority", "background"}}) == RequestPriority::Background &&
              parse_request_priority("", json{{"priority", "batch"}}) == RequestPriority::Background &&
              parse_request_priority("high", json{{"priority", "background"}}) == RequestPriority::High &&
              parse_request_priority("", json::object(), RequestPriority::Background) == RequestPriority::Background,
              "QuickWin-2: parse_request_priority handles header precedence, JSON fallback, and synonyms");

        // Ordering: High overtakes Background & Normal; FIFO preserved within same priority
        {
            PriorityTurnGate gate(/*anti_starvation_limit=*/8);
            auto holder = gate.acquire(RequestPriority::Normal);
            check(holder.acquired(), "QuickWin-2: initial holder acquires PriorityTurnGate immediately");

            std::mutex ord_mtx;
            std::vector<std::string> order;
            std::atomic<int> queued{0};

            auto spawn = [&](std::string label, RequestPriority prio) {
                return std::thread([&, label = std::move(label), prio]() {
                    queued.fetch_add(1);
                    auto l = gate.acquire(prio);
                    {
                        std::lock_guard<std::mutex> lk(ord_mtx);
                        order.push_back(label);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                });
            };

            std::vector<std::thread> threads;
            threads.push_back(spawn("bg1", RequestPriority::Background));
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            threads.push_back(spawn("bg2", RequestPriority::Background));
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            threads.push_back(spawn("norm1", RequestPriority::Normal));
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            threads.push_back(spawn("high1", RequestPriority::High));
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            threads.push_back(spawn("high2", RequestPriority::High));

            while (gate.queue_counts().total() < 5) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            const auto qc = gate.queue_counts();
            const bool counts_ok = (qc.high == 2 && qc.normal == 1 && qc.background == 2);
            holder.release();
            for (auto& t : threads) t.join();

            const std::vector<std::string> expected = {"high1", "high2", "norm1", "bg1", "bg2"};
            check(counts_ok && order == expected,
                  "QuickWin-2: PriorityTurnGate dispatches High > Normal > Background with strict FIFO per level");
        }

        // Anti-starvation: after 2 High grants, waiting Background is promoted once
        {
            PriorityTurnGate gate(/*anti_starvation_limit=*/2);
            auto holder = gate.acquire(RequestPriority::Normal);
            std::mutex ord_mtx;
            std::vector<std::string> order;
            auto spawn = [&](std::string label, RequestPriority prio) {
                return std::thread([&, label = std::move(label), prio]() {
                    auto l = gate.acquire(prio);
                    std::lock_guard<std::mutex> lk(ord_mtx);
                    order.push_back(label);
                });
            };
            std::vector<std::thread> ts;
            ts.push_back(spawn("bg", RequestPriority::Background));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ts.push_back(spawn("h1", RequestPriority::High));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ts.push_back(spawn("h2", RequestPriority::High));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ts.push_back(spawn("h3", RequestPriority::High));
            while (gate.queue_counts().total() < 4) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            holder.release();
            for (auto& t : ts) t.join();
            const std::vector<std::string> expected = {"h1", "h2", "bg", "h3"};
            check(order == expected,
                  "QuickWin-2: PriorityTurnGate anti-starvation promotes lower priority after streak limit");
        }

        // Cancel-safety while queued
        {
            PriorityTurnGate gate;
            auto holder = gate.acquire(RequestPriority::High);
            std::atomic<bool> cancel_flag{false};
            bool cancelled_cleanly = false;
            std::thread waiter([&]() {
                auto l = gate.acquire(RequestPriority::Background, [&]() { return cancel_flag.load(); }, 5);
                cancelled_cleanly = !l.acquired();
            });
            while (gate.queue_counts().background < 1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            cancel_flag.store(true);
            waiter.join();
            const bool empty_after = (gate.queue_counts().total() == 0);
            holder.release();
            auto next = gate.acquire(RequestPriority::Normal);
            check(cancelled_cleanly && empty_after && next.acquired(),
                  "QuickWin-2: PriorityTurnGate cancels disconnected waiter cleanly without leaking slot");
        }

        // /api/warm request format detection
        check(detect_warm_request_format(json{{"prompt", "hello"}}) == WarmRequestFormat::RawPrompt &&
              detect_warm_request_format(json{{"system", "sys"}, {"messages", json::array()}}) == WarmRequestFormat::Anthropic &&
              detect_warm_request_format(json{{"messages", json::array()}, {"tools", json::array({{{"name", "f"}, {"input_schema", json::object()}}})}}) == WarmRequestFormat::Anthropic &&
              detect_warm_request_format(json{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}}) == WarmRequestFormat::OpenAI,
              "QuickWin-2: detect_warm_request_format classifies RawPrompt, Anthropic, and OpenAI payloads");
        bool bad_warm_threw = false;
        try {
            (void)detect_warm_request_format(json::object());
        } catch (const std::runtime_error&) {
            bad_warm_threw = true;
        }
        check(bad_warm_threw, "QuickWin-2: detect_warm_request_format rejects empty object");
    }

    // 12c. Reasoning-Aware Constrained Decoding (free in [THINK], active ab [/THINK], json_schema + regex)
    {
        TekkenTokenizer tok;
        tok.load_from_json_string(make_synthetic_tekken_json());
        auto vocab = build_tekken_grammar_vocab(tok);

        const int64_t think_open = tok.think_open_id();
        const int64_t think_close = tok.think_close_id();
        auto tok_of = [&](const std::string& s) -> int64_t {
            auto ids = tok.tokenize_segment(s, /*allow_special=*/false);
            return ids.empty() ? -1 : ids[0];
        };
        auto bit_on = [](const uint32_t* m, int64_t id) -> bool {
            return m && id >= 0 && (((m[id >> 5] >> (id & 31)) & 1u) != 0u);
        };

        // Disabled when no response_format -> zero overhead
        {
            const auto rf_none = hf::ResponseFormatSpec::parse(json::object());
            ReasoningAwareGrammar rag;
            rag.configure(rf_none, vocab, true, think_open, think_close);
            check(!rag.has_grammar() && !rag.should_mask() && rag.phase() == ReasoningAwareGrammar::Phase::Disabled,
                  "QuickWin-3: ReasoningAwareGrammar stays Disabled with zero overhead when response_format omitted");
        }

        // json_schema + thinking enabled: free during [THINK], strictly constrained after [/THINK]
        {
            const json req_body = {
                {"response_format", {
                    {"type", "json_schema"},
                    {"json_schema", {
                        {"name", "answer_schema"},
                        {"schema", {
                            {"type", "object"},
                            {"properties", {{"answer", {{"type", "integer"}}}}},
                            {"required", json::array({"answer"})},
                            {"additionalProperties", false}
                        }}
                    }}
                }}
            };
            const auto rf = hf::ResponseFormatSpec::parse(req_body);
            ReasoningAwareGrammar rag;
            rag.configure(rf, vocab, /*thinking_enabled=*/true, think_open, think_close);

            const int64_t tok_lbrace = tok_of("{");
            const int64_t tok_hello = tok_of("hello");
            const uint32_t* m0 = rag.current_mask();
            check(rag.phase() == ReasoningAwareGrammar::Phase::AwaitThinkOrBody &&
                  bit_on(m0, think_open) && bit_on(m0, tok_lbrace) && !bit_on(m0, tok_hello),
                  "QuickWin-3: AwaitThinkOrBody allows [THINK] or valid JSON start '{', blocks invalid prose");

            // Emit [THINK] -> grammar deactivates completely for free reasoning!
            rag.observe(think_open);
            check(rag.phase() == ReasoningAwareGrammar::Phase::InThink && !rag.should_mask() &&
                  rag.current_mask() == nullptr,
                  "QuickWin-3: inside [THINK] grammar is 100% inactive (free thinking)");
            // Arbitrary reasoning tokens do NOT fail or touch the grammar
            for (int64_t tid : tok.tokenize_segment("Wait, let me think: 6 * 7 = 42!", false)) {
                rag.observe(tid);
            }
            check(rag.phase() == ReasoningAwareGrammar::Phase::InThink && !rag.should_mask(),
                  "QuickWin-3: arbitrary reasoning prose inside [THINK] keeps grammar pristine");

            // Emit [/THINK] -> grammar activates immediately on the very next token!
            rag.observe(think_close);
            const uint32_t* m_after = rag.current_mask();
            check(rag.phase() == ReasoningAwareGrammar::Phase::Constrained && rag.should_mask() &&
                  bit_on(m_after, tok_lbrace) && !bit_on(m_after, tok_hello) && !bit_on(m_after, think_open),
                  "QuickWin-3: emitting [/THINK] immediately activates json_schema mask");

            // Feed valid JSON conforming to schema -> accepted and finishes cleanly
            const std::string valid_json = R"({"answer":42})";
            bool all_ok = true;
            for (int64_t tid : tok.tokenize_segment(valid_json, false)) {
                const uint32_t* m = rag.current_mask();
                if (!bit_on(m, tid)) all_ok = false;
                rag.observe(tid);
            }
            const uint32_t* m_end = rag.current_mask();
            check(all_ok && rag.grammar()->can_finish() && bit_on(m_end, tok.eos_token_id()),
                  "QuickWin-3: post-[/THINK] valid json_schema output passes mask at every token and allows EOS");
        }

        // Regex response_format
        {
            const json rf_regex_body = {
                {"response_format", {{"type", "regex"}, {"regex", "^(yes|no)-[0-9]{2}$"}}}
            };
            const auto rf_re = hf::ResponseFormatSpec::parse(rf_regex_body);
            check(rf_re.kind == hf::ResponseFormatSpec::Kind::Regex && rf_re.pattern == "^(yes|no)-[0-9]{2}$",
                  "QuickWin-3: ResponseFormatSpec parses response_format type=regex");

            ReasoningAwareGrammar rag;
            rag.configure(rf_re, vocab, /*thinking_enabled=*/false, think_open, think_close);
            const uint32_t* m_re = rag.current_mask();
            check(rag.should_mask() && bit_on(m_re, tok_of("y")) && bit_on(m_re, tok_of("n")) && !bit_on(m_re, tok_of("m")),
                  "QuickWin-3: regex grammar mask allows 'y'/'n' and blocks 'm'");
            bool ok_yes = true;
            for (int64_t tid : tok.tokenize_segment("yes-42", false)) {
                if (!bit_on(rag.current_mask(), tid)) ok_yes = false;
                rag.observe(tid);
            }
            check(ok_yes && rag.grammar()->can_finish() && bit_on(rag.current_mask(), tok.eos_token_id()),
                  "QuickWin-3: regex grammar accepts 'yes-42' and permits EOS");
            // Extra digit must be disallowed
            check(!bit_on(rag.current_mask(), tok_of("3")),
                  "QuickWin-3: regex grammar blocks extra digit after 'yes-42'");
        }
    }

    // 12d. Opt-In NoWait Hesitation-Suppression + [/THINK] Prior-Ramp (Default OFF)
    {
        // CLI default OFF + explicit opt-in
        const char* argv_def[] = {"nefon-serve", "--model", "/tmp/m"};
        const auto cli_def = hf::parse_serve_cli(3, argv_def);
        check(cli_def.scfg.nowait_bias == 0.0f && cli_def.scfg.think_close_ramp == 0.0f,
              "QuickWin-4: --nowait-bias and --think-close-ramp default to 0.0 (OFF)");

        const char* argv_on[] = {"nefon-serve", "--model", "/tmp/m", "--nowait-bias", "3.0", "--think-close-ramp", "2.5"};
        const auto cli_on = hf::parse_serve_cli(7, argv_on);
        check(std::fabs(cli_on.scfg.nowait_bias - 3.0f) < 1e-6f &&
              std::fabs(cli_on.scfg.think_close_ramp - 2.5f) < 1e-6f,
              "QuickWin-4: parse_serve_cli parses --nowait-bias & --think-close-ramp cleanly");

        // Build synthetic Tekken vocab containing hesitation words + non-matching neighbors
        json root = json::parse(make_synthetic_tekken_json());
        int next_r = static_cast<int>(root["vocab"].size());
        const char* extras[] = {"Wait", " Wait", "Actually", "Hmm", "Alternatively", "waiting", "await"};
        for (const char* w : extras) {
            root["vocab"].push_back({{"rank", next_r++}, {"token_str", w}});
        }
        root["config"]["default_vocab_size"] = 1000 + next_r;

        TekkenTokenizer tok;
        tok.load_from_json_string(root.dump());
        const auto nw_ids = resolve_nowait_token_ids(tok);

        const int32_t id_wait = static_cast<int32_t>(tok.tokenize_segment("Wait", false)[0]);
        const int32_t id_swait = static_cast<int32_t>(tok.tokenize_segment(" Wait", false)[0]);
        const int32_t id_waiting = static_cast<int32_t>(tok.tokenize_segment("waiting", false)[0]);
        const bool has_wait = std::find(nw_ids.begin(), nw_ids.end(), id_wait) != nw_ids.end();
        const bool has_swait = std::find(nw_ids.begin(), nw_ids.end(), id_swait) != nw_ids.end();
        const bool has_waiting = std::find(nw_ids.begin(), nw_ids.end(), id_waiting) != nw_ids.end();
        check(nw_ids.size() == 5 && has_wait && has_swait && !has_waiting,
              "QuickWin-4: resolve_nowait_token_ids dynamically matches exact hesitation tokens and skips 'waiting'");

        NoWaitBiasController ctrl;
        ctrl.nowait_bias = 3.0f;
        ctrl.think_close_ramp = 4.0f;
        ctrl.think_close_id = static_cast<int32_t>(tok.think_close_id());
        ctrl.hesitation_ids = &nw_ids;

        // During in_think == true: hesitation suppressed, [/THINK] ramps linearly from 50%..100%
        check(ctrl.active_now(true, 10, 100) &&
              std::fabs(ctrl.compute_close_boost(true, 50, 100) - 0.0f) < 1e-6f &&
              std::fabs(ctrl.compute_close_boost(true, 75, 100) - 2.0f) < 1e-6f &&
              std::fabs(ctrl.compute_close_boost(true, 100, 100) - 4.0f) < 1e-6f,
              "QuickWin-4: [/THINK] prior ramp is 0 <= 50% budget and ramps linearly to full boost at 100%");

        std::vector<float> logits(static_cast<size_t>(tok.vocab_size()), 1.0f);
        ctrl.apply_to_host_logits(logits.data(), tok.vocab_size(), /*in_think=*/true, 75, 100);
        check(std::fabs(logits[static_cast<size_t>(id_wait)] - (-2.0f)) < 1e-6f &&
              std::fabs(logits[static_cast<size_t>(id_waiting)] - 1.0f) < 1e-6f &&
              std::fabs(logits[static_cast<size_t>(ctrl.think_close_id)] - 3.0f) < 1e-6f,
              "QuickWin-4: NoWait applies -3.0 bias to hesitation tokens & +2.0 boost to [/THINK] during in_think");

        // Immediately after [/THINK] (in_think == false): ZERO bias, bit-identical logits!
        std::vector<float> logits_after(static_cast<size_t>(tok.vocab_size()), 1.0f);
        ctrl.apply_to_host_logits(logits_after.data(), tok.vocab_size(), /*in_think=*/false, 75, 100);
        std::vector<int32_t> b_ids;
        std::vector<float> b_vals;
        ctrl.append_active_biases(false, 75, 100, tok.vocab_size(), -1, b_ids, b_vals);
        check(!ctrl.active_now(false, 75, 100) && b_ids.empty() && b_vals.empty() &&
              logits_after[static_cast<size_t>(id_wait)] == 1.0f &&
              logits_after[static_cast<size_t>(ctrl.think_close_id)] == 1.0f,
              "QuickWin-4: NoWait & [/THINK] ramp immediately OFF after [/THINK] (in_think == false)");
    }

    // 12e. Opt-In SwiReasoning + SpecReason [/THINK] Early-Exit (Default OFF)
    {
        const char* argv_def[] = {"nefon-serve", "--model", "/tmp/m"};
        const auto cli_def = hf::parse_serve_cli(3, argv_def);
        check(cli_def.scfg.mtp_think_exit_prob == 0.0f &&
              cli_def.scfg.entropy_think_exit == 0.0f &&
              cli_def.scfg.think_exit_min_tokens == 32 &&
              cli_def.scfg.entropy_think_exit_steps == 8,
              "Phase5A-1: --mtp-think-exit-prob and --entropy-think-exit default to 0.0 (OFF)");

        const char* argv_on[] = {
            "nefon-serve", "--model", "/tmp/m",
            "--mtp-think-exit-prob", "0.45",
            "--entropy-think-exit", "0.15",
            "--think-exit-min-tokens", "48",
            "--entropy-think-exit-steps", "6"
        };
        const auto cli_on = hf::parse_serve_cli(11, argv_on);
        check(std::fabs(cli_on.scfg.mtp_think_exit_prob - 0.45f) < 1e-6f &&
              std::fabs(cli_on.scfg.entropy_think_exit - 0.15f) < 1e-6f &&
              cli_on.scfg.think_exit_min_tokens == 48 &&
              cli_on.scfg.entropy_think_exit_steps == 6,
              "Phase5A-1: parse_serve_cli parses early-exit flags cleanly");

        // Default OFF never triggers even after min_think with p=1.0 [/THINK] or 100 low-entropy steps
        ThinkEarlyExitController off_ctrl;
        bool any_off = false;
        for (int i = 0; i < 100; ++i) {
            any_off |= off_ctrl.check_mtp_draft(true, 64 + i, 35, 1.0f);
            any_off |= off_ctrl.observe_top1_prob(true, 64 + i, 1.0f);
        }
        check(!off_ctrl.enabled() && !any_off && !off_ctrl.triggered_mtp && !off_ctrl.triggered_entropy,
              "Phase5A-1: Default OFF ThinkEarlyExitController causes zero triggers");

        // MTP [/THINK] probe: honors min_think_tokens, token_id==35, threshold, and in_think
        ThinkEarlyExitController mtp_ctrl;
        mtp_ctrl.mtp_think_exit_prob = 0.40f;
        mtp_ctrl.min_think_tokens = 32;
        mtp_ctrl.think_close_id = 35;
        check(!mtp_ctrl.check_mtp_draft(true, 31, 35, 0.99f),
              "Phase5A-1: MTP early-exit waits until think_used >= min_think_tokens");
        check(!mtp_ctrl.check_mtp_draft(false, 64, 35, 0.99f),
              "Phase5A-1: MTP early-exit ignores tokens outside [THINK]");
        check(!mtp_ctrl.check_mtp_draft(true, 64, 42, 0.99f),
              "Phase5A-1: MTP early-exit ignores non-[/THINK] tokens");
        check(!mtp_ctrl.check_mtp_draft(true, 64, 35, 0.39f),
              "Phase5A-1: MTP early-exit does not fire below probability threshold");
        check(mtp_ctrl.check_mtp_draft(true, 32, 35, 0.40f) && mtp_ctrl.triggered_mtp,
              "Phase5A-1: MTP early-exit fires cleanly at think_used==min_think & p==threshold");

        // Low-entropy collapse: honors min_think_tokens, resets streak on spike/non-think/NaN, fires at N=8
        ThinkEarlyExitController ent_ctrl;
        ent_ctrl.entropy_think_exit = 0.15f;
        ent_ctrl.min_think_tokens = 32;
        ent_ctrl.entropy_steps = 8;
        for (int i = 0; i < 16; ++i) {
            check(!ent_ctrl.observe_top1_prob(true, i, 0.99f),
                  "Phase5A-1: Entropy early-exit waits before min_think_tokens");
        }
        check(ent_ctrl.low_entropy_streak == 0,
              "Phase5A-1: Streak remains 0 before min_think_tokens");

        for (int i = 0; i < 7; ++i) {
            check(!ent_ctrl.observe_top1_prob(true, 32 + i, 0.90f),
                  "Phase5A-1: Entropy early-exit does not fire before N=8 consecutive steps");
        }
        // High-entropy spike resets streak
        check(!ent_ctrl.observe_top1_prob(true, 39, 0.50f) && ent_ctrl.low_entropy_streak == 0,
              "Phase5A-1: High-entropy step resets low-entropy streak to 0");
        // NaN also resets safely
        check(!ent_ctrl.observe_top1_prob(true, 40, 0.99f) && ent_ctrl.low_entropy_streak == 1,
              "Phase5A-1: Streak restarts after reset");
        check(!ent_ctrl.observe_top1_prob(true, 41, std::numeric_limits<float>::quiet_NaN()) &&
              ent_ctrl.low_entropy_streak == 0,
              "Phase5A-1: NaN top1_prob resets streak safely");
        // 8 consecutive low-uncertainty steps (1 - 0.85 == 0.15 <= 0.15) fire on step 8
        bool fired_8 = false;
        for (int i = 0; i < 8; ++i) {
            fired_8 = ent_ctrl.observe_top1_prob(true, 42 + i, 0.86f);
            if (i < 7) check(!fired_8, "Phase5A-1: Entropy streak step < 8 does not fire");
        }
        check(fired_8 && ent_ctrl.triggered_entropy,
              "Phase5A-1: Entropy early-exit fires cleanly on 8th consecutive low-entropy step");
        // Invalid CLI ranges rejected
        bool bad_mtp = false;
        try {
            const char* bad[] = {"nefon-serve", "--model", "/tmp/m", "--mtp-think-exit-prob", "1.5"};
            (void)hf::parse_serve_cli(5, bad);
        } catch (const std::invalid_argument&) {
            bad_mtp = true;
        }
        bool bad_ent = false;
        try {
            const char* bad[] = {"nefon-serve", "--model", "/tmp/m", "--entropy-think-exit", "-0.1"};
            (void)hf::parse_serve_cli(5, bad);
        } catch (const std::invalid_argument&) {
            bad_ent = true;
        }
        check(bad_mtp && bad_ent,
              "Phase5A-1: parse_serve_cli rejects out-of-range early-exit thresholds");

        // Persistent Thinking mode: effort normalization, request detection & verify-pass interception
        check(Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "persistent", "high") == "max" &&
              Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "infinity", "high") == "max" &&
              Mistral5ChatEncoder::normalize_reasoning_effort(std::nullopt, "unlimited", "high") == "max" &&
              Mistral5ChatEncoder::normalize_reasoning_effort(false, "persistent", "high") == "none",
              "Persistent: normalize_reasoning_effort maps persistent/infinity/unlimited -> max (and respects enable_thinking=false)");

        check(is_persistent_reasoning_request(nlohmann::json::object(), "persistent") &&
              is_persistent_reasoning_request(nlohmann::json{{"persistent", true}}, "high") &&
              is_persistent_reasoning_request(nlohmann::json{{"reasoning", {{"persistent", true}}}}, "") &&
              !is_persistent_reasoning_request(nlohmann::json::object(), "max"),
              "Persistent: is_persistent_reasoning_request detects effort/flags cleanly without affecting max");
        check(hf::think_limit(-1, 0, 4096) == 0 && hf::think_limit(-1, 0, 32768) == 0 &&
              hf::think_limit(0, 0, 4096) == 2048,
              "Persistent: think_budget=-1 truly disables cap (0 would cap at max_tokens/2)");

        PersistentVerifyController pctrl;
        pctrl.passes_remaining = 2;
        pctrl.min_headroom = 256;
        pctrl.think_close_id = 35;
        pctrl.cue_ids = {101, 102, 103};
        check(!pctrl.should_intercept(/*in_think=*/false, 35, 1024),
              "Persistent: does not intercept [/THINK] outside in_think");
        check(!pctrl.should_intercept(/*in_think=*/true, 42, 1024),
              "Persistent: does not intercept non-[/THINK] token");
        check(!pctrl.should_intercept(/*in_think=*/true, 35, 200),
              "Persistent: respects min_headroom before intercepting");
        check(pctrl.should_intercept(/*in_think=*/true, 35, 512),
              "Persistent: intercepts [/THINK] inside in_think with sufficient headroom");

        struct FakeEngine {
            int pos = 10;
            int current_seq_len() const { return pos; }
        } fake_eng;
        std::vector<int64_t> emitted_cue;
        int64_t next_t = 35;
        const bool inj_ok = pctrl.inject_cue(
            fake_eng, next_t, 1024,
            [&](int64_t tok, int pos, bool is_last) -> int64_t {
                (void)tok; (void)pos;
                fake_eng.pos += 1;
                return is_last ? 777 : 0;
            },
            [&](int64_t tok) -> bool {
                emitted_cue.push_back(tok);
                return true;
            });
        check(inj_ok && pctrl.passes_used == 1 && pctrl.passes_remaining == 1 &&
              emitted_cue == std::vector<int64_t>({101, 102, 103}) &&
              fake_eng.pos == 13 && next_t == 777,
              "Persistent: inject_cue emits and evaluates all cue tokens and updates pass counters");

        // True Continuous Single-Generation Astra-Style Persistent Mode unit tests
        check(parse_duration_seconds("24h") == 86400.0 &&
              parse_duration_seconds("5m") == 300.0 &&
              parse_duration_seconds("45s") == 45.0 &&
              parse_duration_seconds("2h") == 7200.0 &&
              parse_duration_seconds("1.5m") == 90.0 &&
              parse_duration_seconds("90") == 90.0 &&
              parse_duration_seconds("0s") == 0.0 &&
              parse_duration_seconds("-5s") == 0.0 &&
              parse_duration_seconds("abc") == 0.0 &&
              parse_duration_seconds("10x") == 0.0 &&
              parse_duration_seconds("") == 0.0,
              "Persistent: parse_duration_seconds parses valid durations and rejects invalid strings");

        const nlohmann::json astra_req = {
            {"reasoning", {{"experimental", {{"persistent", {{"deadline", "5m"}}}}}}}
        };
        check(is_persistent_reasoning_request(astra_req, "") &&
              extract_persistent_deadline_seconds(astra_req) == 300.0 &&
              extract_persistent_deadline_seconds(nlohmann::json{{"persistent_timeout_s", 120}}) == 120.0 &&
              extract_persistent_deadline_seconds(nlohmann::json{{"max_think_seconds", "2h"}}) == 7200.0 &&
              extract_persistent_deadline_seconds(nlohmann::json{{"persistent_timeout_s", 0}}) == 0.0,
              "Persistent: detects reasoning.experimental.persistent.deadline and numeric timeouts");

        // Autonomous continuous mode: goal-met marker at the FIRST think-close now exits
        // immediately (Engine-owned semantics: a pre-cue [VERIFIED]/[GOAL_MET] in think_tail
        // counts even at passes_used==0); [VERIFIED] AFTER cue also exits immediately.
        // (a) pre-cue [VERIFIED] in tail -> first think-close NOT intercepted, stop_reason=goal_met
        PersistentVerifyController cctrl;
        cctrl.continuous = true;
        cctrl.max_checks = 4;
        cctrl.min_headroom = 128;
        cctrl.think_close_id = 35;
        cctrl.cue_ids = {201, 202};
        const auto t0 = std::chrono::steady_clock::now();
        cctrl.start_clock(t0);
        cctrl.observe_think_token(10, "looks fine [VERIFIED] ", 34);
        check(!cctrl.should_intercept(/*in_think=*/true, 35, 1024, t0 + std::chrono::seconds(1)) &&
                  cctrl.stop_reason == "goal_met" && !cctrl.disabled_for_turn,
              "PersistentContinuous: pre-cue [VERIFIED] at first think-close -> no intercept, stop_reason=goal_met");

        // (b) regression: NO pre-cue marker -> first think-close still intercepted; original flow continues
        PersistentVerifyController cctrl2;
        cctrl2.continuous = true;
        cctrl2.max_checks = 4;
        cctrl2.min_headroom = 128;
        cctrl2.think_close_id = 35;
        cctrl2.cue_ids = {201, 202};
        cctrl2.start_clock(t0);
        cctrl2.observe_think_token(10, "looks fine so far ", 34);
        check(cctrl2.should_intercept(/*in_think=*/true, 35, 1024, t0 + std::chrono::seconds(1)),
              "PersistentContinuous: no pre-cue marker -> first think-close still intercepted");
        int64_t cnext = 35;
        struct FakeEngine2 {
            int pos = 20;
            int current_seq_len() const { return pos; }
        } fake_eng2;
        const bool cinj1 = cctrl2.inject_cue(
            fake_eng2, cnext, 1024,
            [&](int64_t, int, bool is_last) -> int64_t {
                fake_eng2.pos += 1;
                return is_last ? 55 : 0;
            },
            [&](int64_t tok) -> bool {
                // Simulate run_generation calling observe_think_token on cue tokens
                cctrl2.observe_think_token(tok, " [VERIFIED] ", 34);
                return true;
            });
        check(cinj1 && cctrl2.passes_used == 1 && cctrl2.think_tail.empty(),
              "PersistentContinuous: inject_cue clears tail and ignores cue tokens containing [VERIFIED]");
        // Still no model-emitted [VERIFIED] after cue -> intercepts again
        cctrl2.observe_think_token(11, "Wait let me check edge case X.\n", 34);
        check(cctrl2.should_intercept(/*in_think=*/true, 35, 1024, t0 + std::chrono::seconds(2)),
              "PersistentContinuous: continues intercepting until model emits goal-met marker after cue");
        // Now model emits [VERIFIED] after cue -> exits immediately with goal_met
        cctrl2.observe_think_token(12, "All cases checked [verified]!\n", 34);
        check(!cctrl2.should_intercept(/*in_think=*/true, 35, 1024, t0 + std::chrono::seconds(3)) &&
              cctrl2.stop_reason == "goal_met",
              "PersistentContinuous: stops intercepting immediately once [VERIFIED] appears after cue");

        // (c) fixed-pass (non-continuous) mode unchanged: pre-cue [VERIFIED] does NOT stop interception
        PersistentVerifyController fctrl;
        fctrl.continuous = false;
        fctrl.passes_remaining = 2;
        fctrl.min_headroom = 64;
        fctrl.think_close_id = 35;
        fctrl.cue_ids = {201};
        fctrl.start_clock(t0);
        fctrl.observe_think_token(10, "looks fine [VERIFIED] ", 34);
        check(fctrl.should_intercept(/*in_think=*/true, 35, 1024, t0),
              "PersistentFixed: pre-cue [VERIFIED] does not stop fixed-pass interception (unchanged)");

        // Respects max_checks
        PersistentVerifyController mctrl;
        mctrl.continuous = true;
        mctrl.max_checks = 2;
        mctrl.min_headroom = 64;
        mctrl.think_close_id = 35;
        mctrl.cue_ids = {201};
        mctrl.start_clock(t0);
        check(mctrl.should_intercept(true, 35, 512, t0), "PersistentContinuous: check 1 allowed");
        mctrl.passes_used = 1;
        check(mctrl.should_intercept(true, 35, 512, t0), "PersistentContinuous: check 2 allowed");
        mctrl.passes_used = 2;
        check(!mctrl.should_intercept(true, 35, 512, t0) && mctrl.stop_reason == "max_checks",
              "PersistentContinuous: stops at max_checks with stop_reason=max_checks");

        // Respects wall-clock deadline both on [/THINK] and mid-[THINK]
        PersistentVerifyController dctrl;
        dctrl.continuous = true;
        dctrl.max_checks = 8;
        dctrl.min_headroom = 64;
        dctrl.think_close_id = 35;
        dctrl.cue_ids = {201};
        dctrl.timeout_s = 10.0;
        dctrl.clock_interval_s = 5.0;
        dctrl.start_clock(t0);
        check(!dctrl.should_force_close_mid_think(true, t0 + std::chrono::seconds(4)),
              "PersistentDeadline: does not close before deadline");
        check(dctrl.clock_reminder_due(true, "step done\n", t0 + std::chrono::seconds(6)),
              "PersistentDeadline: triggers clock reminder on newline boundary");
        const std::string rem_msg = dctrl.consume_clock_reminder_text();
        check(rem_msg == "[Time remaining: 4s]\n",
              "PersistentDeadline: clock reminder reports accurate remaining seconds");
        check(!dctrl.clock_reminder_due(true, "step done\n", t0 + std::chrono::seconds(7)),
              "PersistentDeadline: advances next_clock_reminder_s after emitting reminder");
        check(!dctrl.should_intercept(true, 35, 1024, t0 + std::chrono::seconds(11)) &&
              dctrl.stop_reason == "deadline_exceeded",
              "PersistentDeadline: stops intercepting [/THINK] when deadline exceeded");
        dctrl.stop_reason.clear();
        check(dctrl.should_force_close_mid_think(true, t0 + std::chrono::seconds(11)) &&
              dctrl.stop_reason == "deadline_exceeded",
              "PersistentDeadline: force-closes mid-[THINK] when deadline exceeded");

        // Anti-loop detection: catches 3x repeated 24-token loop; never false-fires on normal text
        std::vector<int64_t> loop_seq;
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 24; ++k) loop_seq.push_back(1000 + k);
        }
        check(detect_think_loop(loop_seq.data(), static_cast<int>(loop_seq.size()), 24, 3),
              "AntiLoop: detects 3x repeated 24-token loop");
        std::vector<int64_t> twice_seq;
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < 24; ++k) twice_seq.push_back(1000 + k);
        }
        check(!detect_think_loop(twice_seq.data(), static_cast<int>(twice_seq.size()), 24, 3),
              "AntiLoop: does not false-fire on 2x repetition");
        std::vector<int64_t> norm_seq;
        for (int k = 0; k < 256; ++k) norm_seq.push_back(2000 + k);
        check(!detect_think_loop(norm_seq.data(), static_cast<int>(norm_seq.size()), 24, 3),
              "AntiLoop: never false-fires on non-repeating 256-token sequence");
        ThinkLoopDetector ldet;
        for (int64_t t : loop_seq) ldet.push(t);
        check(ldet.is_looping(), "AntiLoop: ThinkLoopDetector ring buffer catches 3x 24-token loop");
        ldet.reset();
        for (int64_t t : norm_seq) ldet.push(t);
        check(!ldet.is_looping(), "AntiLoop: ThinkLoopDetector stays silent on non-repeating sequence");

        // F9: Huge duration strings clamp safely to 86400s instead of overflowing to inf/0
        check(parse_duration_seconds(std::string(400, '9') + "s") == 86400.0 &&
              parse_duration_seconds(std::string(400, '9') + "ms") == 86400.0,
              "Persistent: parse_duration_seconds clamps huge digit strings without overflow");

        // F1+F2: Marker must be bracketed and within last 64 right-trimmed chars
        check(!has_persistent_goal_met_marker("GOAL_MET") &&
              !has_persistent_goal_met_marker("VERIFICATION_PASSED") &&
              has_persistent_goal_met_marker("All done [VERIFIED]   \n") &&
              has_persistent_goal_met_marker("All done [goal_met]\n"),
              "Persistent: only bracketed [VERIFIED]/[GOAL_MET] markers are accepted");
        const std::string restated_cue =
            "I will write [VERIFIED] later once every edge case and calculation in the entire specification has been double-checked thoroughly.";
        check(!has_persistent_goal_met_marker(restated_cue),
              "Persistent: restated [VERIFIED] more than 64 chars before [/THINK] does NOT false-trigger goal_met");
        check(has_persistent_goal_met_marker(restated_cue + " Now truly complete [VERIFIED]\n"),
              "Persistent: [VERIFIED] within last 64 right-trimmed chars DOES trigger goal_met");

        // F5: Degenerate identical-token run & 2-token padding do NOT false-trigger anti_loop
        ThinkLoopDetector rep_det;
        for (int i = 0; i < 100; ++i) rep_det.push(42);
        check(!rep_det.is_looping(),
              "AntiLoop: 100x identical token run does NOT false-trigger ThinkLoopDetector");
        rep_det.reset();
        for (int i = 0; i < 120; ++i) rep_det.push((i % 2 == 0) ? 7 : 8);
        check(!rep_det.is_looping(),
              "AntiLoop: 2-token alternating padding run does NOT false-trigger ThinkLoopDetector");

        // F6: Long-period (160-token period x 3 repeats) loop IS caught by kWindowCap=1024
        static_assert(ThinkLoopDetector::kWindowCap == 1024, "ThinkLoopDetector window should be 1024 tokens");
        ThinkLoopDetector long_det;
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 160; ++k) long_det.push(5000 + k);
        }
        check(long_det.is_looping(),
              "AntiLoop: long-period 160-token x 3 loop caught by 1024-token window");

        // F8: inject_inline_after_emitted exact (tok, pos) eval order & final pending token
        struct InlineFakeEngine {
            int pos = 100;
            int current_seq_len() const { return pos; }
        } inline_eng;
        std::vector<std::pair<int64_t, int>> inline_evals;
        std::vector<int64_t> inline_emits;
        std::vector<bool> inline_last_flags;
        int64_t inline_pending = 900; // already emitted, not yet evaluated
        PersistentVerifyController ictrl;
        ictrl.think_close_id = 35;
        const bool inl_ok = ictrl.inject_inline_after_emitted(
            inline_eng, inline_pending, 200, {301, 302, 303},
            [&](int64_t tok, int pos, bool is_last) -> int64_t {
                inline_evals.emplace_back(tok, pos);
                inline_last_flags.push_back(is_last);
                inline_eng.pos += 1;
                return is_last ? 999 : (800 + pos);
            },
            [&](int64_t tok) -> bool {
                // Verify cue flag shields observe_think_token during inline injection
                ictrl.observe_think_token(tok, " [VERIFIED] ", 34);
                inline_emits.push_back(tok);
                return true;
            });
        const std::vector<std::pair<int64_t, int>> exp_evals = {
            {900, 100}, {301, 101}, {302, 102}, {303, 103}
        };
        check(inl_ok &&
              inline_evals == exp_evals &&
              inline_emits == std::vector<int64_t>({301, 302, 303}) &&
              inline_last_flags == std::vector<bool>({false, false, false, true}) &&
              inline_eng.pos == 104 &&
              inline_pending == 999 &&
              !ictrl.in_cue_injection &&
              ictrl.think_tail.empty(),
              "Persistent: inject_inline_after_emitted preserves exact (tok, pos) eval order, pending token, and cue guard");

        // Speculative phase-barrier draft truncation tests ([THINK]=34, [/THINK]=35, [EOS]=2)
        const int32_t d_none[5] = {10, 11, 12, 13, 14};
        check(apply_speculative_phase_barrier(d_none, 5, 34, 35, 2) == 5,
              "PhaseBarrier: keeps full draft chain when no barrier token present");
        const int32_t d_head_close[4] = {35, 10, 11, 12};
        check(apply_speculative_phase_barrier(d_head_close, 4, 34, 35, 2) == 0,
              "PhaseBarrier: trims to 0 when [/THINK] is at draft index 0");
        const int32_t d_mid_close[5] = {10, 11, 35, 12, 13};
        check(apply_speculative_phase_barrier(d_mid_close, 5, 34, 35, 2) == 2,
              "PhaseBarrier: trims immediately before [/THINK] at index 2");
        const int32_t d_open_then_close[5] = {10, 34, 11, 35, 12};
        check(apply_speculative_phase_barrier(d_open_then_close, 5, 34, 35, 2) == 1,
              "PhaseBarrier: trims at first [THINK] barrier before later [/THINK]");
        const int32_t d_eos[4] = {10, 11, 12, 2};
        check(apply_speculative_phase_barrier(d_eos, 4, 34, 35, 2) == 3,
              "PhaseBarrier: trims immediately before [EOS]");
        const int32_t d_custom_stop[4] = {10, 99, 11, 12};
        check(apply_speculative_phase_barrier(d_custom_stop, 4, 34, 35, 2,
                                              [](int64_t t) noexcept { return t == 99; }) == 1,
              "PhaseBarrier: trims immediately before extra stop token");
        check(apply_speculative_phase_barrier(nullptr, 4, 34, 35, 2) == 0 &&
              apply_speculative_phase_barrier(d_none, 0, 34, 35, 2) == 0 &&
              apply_speculative_phase_barrier(d_head_close, 4, -1, -1, -1) == 4,
              "PhaseBarrier: handles null, zero-length, and disabled marker IDs safely");

        // verify_k_max resolution and --verify-k-max CLI parsing
        check(NemoChonkEngine::resolve_verify_k_max(0, 3, nullptr) == 3 &&
              NemoChonkEngine::resolve_verify_k_max(0, 3, "6") == 6 &&
              NemoChonkEngine::resolve_verify_k_max(5, 3, "6") == 5 &&
              NemoChonkEngine::resolve_verify_k_max(9, 3, nullptr) == NemoChonkEngine::DEFAULT_MAX_SPEC_K &&
              NemoChonkEngine::resolve_verify_k_max(0, 2, "0") == 2,
              "resolve_verify_k_max separates verify capacity from mtp_draft_k with safe auto default");
        const char* argv_vk[] = {"nefon-serve", "--model", "/tmp/m", "--verify-k-max", "6"};
        const auto cli_vk = hf::parse_serve_cli(5, argv_vk);
        check(cli_vk.verify_k_max == 6, "parse_serve_cli parses --verify-k-max 6 cleanly");
        bool bad_vk = false;
        try {
            const char* argv_vk_bad[] = {"nefon-serve", "--model", "/tmp/m", "--verify-k-max", "7"};
            (void)hf::parse_serve_cli(5, argv_vk_bad);
        } catch (const std::invalid_argument&) {
            bad_vk = true;
        }
        check(bad_vk, "parse_serve_cli rejects out-of-range --verify-k-max > 6");
    }
}

void test_clm_server_wiring_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== 2-Tier .clm Sidecar Server Wiring (CPU) ===\n");

    // 1) Defaults: disabled when no --clm-path / --clm-cold-path given
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        const auto cli = hf::parse_serve_cli(3, argv);
        check(cli.scfg.clm_path.empty() &&
              cli.scfg.clm_cold_path.empty() &&
              !cli.scfg.clm_spec_enabled &&
              !cli.scfg.clm_residual_enabled &&
              cli.scfg.clm_autosave_every == 32,
              "CLM CLI: disabled by default with autosave_every=32");
    }

    // 2) Setting --clm-path auto-enables clm_spec_enabled while keeping clm_residual_enabled opt-in (false)
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--clm-path", "/tmp/t1.clm"};
        const auto cli = hf::parse_serve_cli(5, argv);
        check(cli.scfg.clm_path == "/tmp/t1.clm" &&
              cli.scfg.clm_cold_path.empty() &&
              cli.scfg.clm_spec_enabled &&
              !cli.scfg.clm_residual_enabled,
              "CLM CLI: --clm-path auto-enables clm_spec_enabled and leaves clm_residual_enabled false");
    }

    // 3) --clm-cold-path alone also auto-enables clm_spec_enabled
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--clm-cold-path", "/tmp/cold.clm"};
        const auto cli = hf::parse_serve_cli(5, argv);
        check(cli.scfg.clm_cold_path == "/tmp/cold.clm" &&
              cli.scfg.clm_spec_enabled &&
              !cli.scfg.clm_residual_enabled,
              "CLM CLI: --clm-cold-path auto-enables clm_spec_enabled");
    }

    // 4) --no-clm-spec overrides auto-enable regardless of flag order; --clm-residual enables Phase B
    {
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m",
            "--no-clm-spec", "--clm-path", "/tmp/t1.clm",
            "--clm-cold-path", "/tmp/cold.clm", "--clm-residual"
        };
        const auto cli = hf::parse_serve_cli(9, argv);
        check(cli.scfg.clm_path == "/tmp/t1.clm" &&
              cli.scfg.clm_cold_path == "/tmp/cold.clm" &&
              !cli.scfg.clm_spec_enabled &&
              cli.scfg.clm_residual_enabled,
              "CLM CLI: --no-clm-spec overrides auto-enable and --clm-residual enables Phase B");
    }

    // 5) Explicit --clm-spec works cleanly
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--clm-path", "/tmp/t1.clm", "--clm-spec"};
        const auto cli = hf::parse_serve_cli(6, argv);
        check(cli.scfg.clm_spec_enabled && !cli.scfg.clm_residual_enabled,
              "CLM CLI: explicit --clm-spec sets clm_spec_enabled=true");
    }

    // 6) Existing flags unaffected alongside CLM flags
    {
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m", "--port", "9001",
            "--verify-k-max", "6", "--clm-path", "/tmp/t1.clm", "--clm-residual"
        };
        const auto cli = hf::parse_serve_cli(10, argv);
        check(cli.scfg.port == 9001 &&
              cli.verify_k_max == 6 &&
              cli.scfg.clm_path == "/tmp/t1.clm" &&
              cli.scfg.clm_spec_enabled &&
              cli.scfg.clm_residual_enabled,
              "CLM CLI: coexists cleanly with existing serve flags");
    }

    // 7) parse_clm_scope_id clamps cleanly to [0, 255]
    check(parse_clm_scope_id(nlohmann::json::object()) == 0 &&
          parse_clm_scope_id(nlohmann::json{{"clm_scope_id", 7}}) == 7 &&
          parse_clm_scope_id(nlohmann::json{{"clm_scope_id", -3}}) == 0 &&
          parse_clm_scope_id(nlohmann::json{{"clm_scope_id", 999}}) == 255 &&
          parse_clm_scope_id(nlohmann::json{{"clm_scope_id", "bad"}}) == 0,
          "CLM scope parser clamps integers to [0, 255] and ignores invalid types");

    // 8) build_clm_control_denylist rejects [THINK], [/THINK], [EOS], [BOS], and tool-call tokens
    {
        TekkenTokenizer tok;
        tok.load_from_json_string(make_synthetic_tekken_json());
        const ClmControlDenylist dl = build_clm_control_denylist(tok);
        check(dl.contains(static_cast<int32_t>(tok.bos_token_id())) &&
              dl.contains(static_cast<int32_t>(tok.eos_token_id())) &&
              dl.contains(static_cast<int32_t>(tok.think_open_id())) &&
              dl.contains(static_cast<int32_t>(tok.think_close_id())) &&
              dl.contains(static_cast<int32_t>(tok.tool_calls_id())) &&
              dl.contains(static_cast<int32_t>(tok.args_id())) &&
              dl.contains(static_cast<int32_t>(tok.inst_open_id())) &&
              dl.contains(static_cast<int32_t>(tok.inst_close_id())) &&
              !dl.contains(1000) && !dl.contains(1001),
              "build_clm_control_denylist blocks [BOS], [EOS], [THINK], [/THINK], tool-call/chat tokens and allows normal tokens");
    }
}

void test_per_layer_ff_dim_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== Per-Layer Dead-Neuron Narrowing Config (CPU) ===\n");

    // 1) Explicit moe.expert_hidden_dims array
    const std::string j_arr = R"({
        "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
        "moe": {
            "num_experts": 16,
            "top_k": 4,
            "expert_hidden_dim": 4096,
            "expert_hidden_dims": [3328, 4096],
            "expert_latent_dim": 768
        }
    })";
    const auto c_arr = NemoChonkConfig::parse_params_json_string(j_arr);
    check(c_arr.num_moe_layers == 2 &&
          c_arr.moe_expert_hidden_dim == 4096 &&
          c_arr.moe_expert_hidden_dims.size() == 2 &&
          c_arr.moe_expert_hidden_dim_for_layer(0) == 3328 &&
          c_arr.moe_expert_hidden_dim_for_layer(1) == 4096 &&
          c_arr.max_moe_expert_hidden_dim() == 4096,
          "NemoChonkConfig parses moe.expert_hidden_dims [3328, 4096]");

    // 2) Backward compatibility when expert_hidden_dims is omitted
    const std::string j_legacy = R"({
        "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
        "moe": {
            "num_experts": 16,
            "top_k": 4,
            "expert_hidden_dim": 4096,
            "expert_latent_dim": 768
        }
    })";
    const auto c_legacy = NemoChonkConfig::parse_params_json_string(j_legacy);
    check(c_legacy.moe_expert_hidden_dims.empty() &&
          c_legacy.moe_expert_hidden_dim_for_layer(0) == 4096 &&
          c_legacy.moe_expert_hidden_dim_for_layer(1) == 4096 &&
          c_legacy.max_moe_expert_hidden_dim() == 4096,
          "NemoChonkConfig preserves 100% backward compatibility when moe.expert_hidden_dims omitted");

    // 3) Object map moe.expert_hidden_dims_by_block fallback
    const std::string j_blk = R"({
        "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
        "moe": {
            "num_experts": 16,
            "top_k": 4,
            "expert_hidden_dim": 4096,
            "expert_hidden_dims_by_block": {"0": 3328, "1": 3840},
            "expert_latent_dim": 768
        }
    })";
    const auto c_blk = NemoChonkConfig::parse_params_json_string(j_blk);
    check(c_blk.moe_expert_hidden_dim_for_layer(0) == 3328 &&
          c_blk.moe_expert_hidden_dim_for_layer(1) == 3840 &&
          c_blk.max_moe_expert_hidden_dim() == 4096,
          "NemoChonkConfig resolves moe.expert_hidden_dims_by_block");

    // 4) Length mismatch throws cleanly
    bool threw = false;
    try {
        const std::string j_bad = R"({
            "dim": 256, "n_layers": 4, "hybrid_layer_pattern": "ME*E",
            "moe": {
                "num_experts": 16,
                "expert_hidden_dim": 4096,
                "expert_hidden_dims": [3328, 3840, 4096]
            }
        })";
        (void)NemoChonkConfig::parse_params_json_string(j_bad);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "NemoChonkConfig rejects mismatched moe.expert_hidden_dims length");
}

void test_exl3_half_bit_format_cpu() {
    check(hf::exl3_is_half_bit_code(15) && hf::exl3_is_half_bit_code(25) && hf::exl3_is_half_bit_code(35),
          "exl3_is_half_bit_code accepts 15/25/35");
    check(!hf::exl3_is_half_bit_code(2) && !hf::exl3_is_half_bit_code(3) && !hf::exl3_is_half_bit_code(4),
          "exl3_is_half_bit_code rejects integer bitwidths");
    check(hf::exl3_tile_u16(15) == 24 && hf::exl3_tile_u16(25) == 40 && hf::exl3_tile_u16(35) == 56,
          "exl3_tile_u16(15/25/35) == 24/40/56");
    check(hf::exl3_tile_bytes(15) == 48 && hf::exl3_tile_bytes(25) == 80 && hf::exl3_tile_bytes(35) == 112,
          "exl3_tile_bytes(15/25/35) == 48/80/112");
    check(hf::exl3_code_from_tile_u16(24) == 15 && hf::exl3_code_from_tile_u16(40) == 25 &&
          hf::exl3_code_from_tile_u16(56) == 35 && hf::exl3_code_from_tile_u16(32) == 2 &&
          hf::exl3_code_from_tile_u16(48) == 3 && hf::exl3_code_from_tile_u16(72) == 0,
          "exl3_code_from_tile_u16 maps 24/40/56 and rejects invalid");
    check(std::fabs(hf::exl3_bpw_from_code(15) - 1.5f) < 1e-6f &&
          std::fabs(hf::exl3_bpw_from_code(25) - 2.5f) < 1e-6f &&
          std::fabs(hf::exl3_bpw_from_code(35) - 3.5f) < 1e-6f &&
          hf::exl3_k2_from_code(25) == 5 && hf::exl3_k2_from_code(3) == 6 &&
          hf::exl3_bits_mask_bit(35) == (uint64_t{1} << 35),
          "exl3_bpw_from_code / k2 ordering (2.5 < 3.0) / 64-bit mask");
}

void test_turbochip_v3_gate_and_registry_cpu() {
    hf::nemochonk::BatchMtpDraftCtrl ctrl{};
    ctrl.dig_cap = 2048;
    ctrl.dig_sink = 256;
    ctrl.slot_phys_base[0] = 3 * 2048;
    ctrl.set_dig_row(0, 2047, false);
    ctrl.set_dig_row(1, 17, true);
    check(ctrl.write_pos[0] == 8191 && ctrl.write_pos[1] == -1, "DIG suppresses idle writes");
    ctrl.set_dig_row(0, ctrl.dig_pos[0] + 1, false);
    check(ctrl.write_pos[0] == 6400 && ctrl.row_lens[0] == 2048 &&
          ctrl.row_last_pos[0] == 2047 && ctrl.suffix_lens[0] == 2049 &&
          ctrl.dig_pos[0] == 2048, "DIG wraps after sink while absolute guard cursor advances");
    ctrl.set_dig_row(0, 2048 + 65 * 1792 + 7, false);
    check(ctrl.write_pos[0] == 6407 && ctrl.dig_pos[1] == 17, "DIG multi-wrap preserves sibling");
    ctrl.dig_sink = 0;
    ctrl.set_dig_row(0, 4096, false);
    check(ctrl.write_pos[0] == 6144, "DIG zero sink wraps to slot base");
    using hf::nemochonk::TurboV3DraftCtrl;
    using hf::nemochonk::turbo_v3_gate_step_decision;
    static_assert(sizeof(TurboV3DraftCtrl) == 128);
    static_assert(alignof(TurboV3DraftCtrl) >= 64);
    check(sizeof(TurboV3DraftCtrl) == 128 && alignof(TurboV3DraftCtrl) == 64,
          "TurboV3DraftCtrl is 64B-aligned and 128B total");

    auto legacy_process_step = [](int d, int k_steps, float prob, float& cum_prob,
                                  int32_t& n_emit, float spec_min, float spec_chain1,
                                  float spec_chain2) -> int {
        cum_prob *= prob;
        if (spec_min > 0.0f) {
            if (d == 0) {
                if (prob < spec_min) return -1;
                n_emit = d + 1;
                if (d + 1 >= k_steps || prob < spec_chain1) return 0;
            } else if (d < 3) {
                if (prob < spec_chain2) return 0;
                n_emit = d + 1;
                if (d + 1 >= k_steps) return 0;
                if (d == 1) {
                    if (prob < spec_chain1) return 0;
                } else {
                    if (prob < 0.78f || cum_prob < 0.48f) return 0;
                }
            } else {
                if (prob < 0.65f) return 0;
                n_emit = d + 1;
                if (d + 1 >= k_steps) return 0;
                const float next_p_min = (d == 3) ? 0.82f : 0.85f;
                const float next_c_min = (d == 3) ? 0.42f : 0.36f;
                if (prob < next_p_min || cum_prob < next_c_min) return 0;
            }
        } else {
            n_emit = d + 1;
            if (d + 1 >= k_steps) return 0;
        }
        return 1;
    };

    // 1. Exact bit-for-bit parity across 1,000 random probability chains (spec_min=0.25 and 0.0)
    uint32_t rng = 0x12345678u;
    auto next_u01 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
    };
    bool all_match = true;
    for (int trial = 0; trial < 1000; ++trial) {
        const int k_steps = 1 + (trial % 6);
        const bool disabled = (trial % 5 == 0);
        const float spec_min    = disabled ? 0.0f : 0.25f;
        const float spec_chain1 = 0.55f;
        const float spec_chain2 = 0.45f;
        float leg_cum = 1.0f, v3_cum = 1.0f;
        int32_t leg_emit = 0, v3_emit = 0;
        for (int d = 0; d < k_steps; ++d) {
            const float p = next_u01();
            const int rc_leg = legacy_process_step(d, k_steps, p, leg_cum, leg_emit,
                                                   spec_min, spec_chain1, spec_chain2);
            const int rc_v3 = turbo_v3_gate_step_decision(
                d, k_steps, p, v3_cum, v3_emit,
                /*bellman_mode=*/false, spec_min, spec_chain1, spec_chain2, 0.23f, 0.46f);
            if (rc_leg != rc_v3 || leg_emit != v3_emit || leg_cum != v3_cum) {
                all_match = false;
                break;
            }
            if (rc_leg <= 0) break;
        }
        if (!all_match) break;
    }
    check(all_match, "TurboV3 gate (bellman=false) matches legacy process_draft_pair across 1000 random chains");

    // 2. Bellman Gate A (S_d < 0.23 pruned) & Gate B (tau_b = 0.46 + 0.03*d stops chaining)
    {
        float cum = 1.0f; int32_t n_emit = 0;
        check(turbo_v3_gate_step_decision(0, 4, 0.22f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f) == 0 &&
              n_emit == 0,
              "TurboV3 Bellman Gate A prunes d=0 when S_0=0.22 < 0.23");
    }
    {
        float cum = 1.0f; int32_t n_emit = 0;
        check(turbo_v3_gate_step_decision(0, 4, 0.23f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f) == 0 &&
              n_emit == 1,
              "TurboV3 Bellman emits d=0 at S_0=0.23 and stops chain (< 0.46)");
    }
    {
        float cum = 1.0f; int32_t n_emit = 0;
        const int rc0 = turbo_v3_gate_step_decision(0, 4, 0.80f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f);
        const int rc1 = turbo_v3_gate_step_decision(1, 4, 0.60f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f); // S_1 = 0.48 < 0.49
        check(rc0 == 1 && rc1 == 0 && n_emit == 2,
              "TurboV3 Bellman Gate B stops at d=1 when S_1=0.48 < 0.49");
    }
    {
        float cum = 1.0f; int32_t n_emit = 0;
        const int rc0 = turbo_v3_gate_step_decision(0, 4, 0.90f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f);
        const int rc1 = turbo_v3_gate_step_decision(1, 4, 0.90f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f); // 0.81 >= 0.49
        const int rc2 = turbo_v3_gate_step_decision(2, 4, 0.64f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f); // 0.5184 < 0.52
        check(rc0 == 1 && rc1 == 1 && rc2 == 0 && n_emit == 3,
              "TurboV3 Bellman Gate B stops at d=2 when S_2=0.5184 < 0.52");
    }
    {
        float cum = 0.50f; int32_t n_emit = 1;
        const int rc1 = turbo_v3_gate_step_decision(1, 4, 0.40f, cum, n_emit, true, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f); // S_1 = 0.20 < 0.23
        check(rc1 == 0 && n_emit == 1,
              "TurboV3 Bellman Gate A does not emit d=1 when S_1=0.20 < 0.23");
    }

    // 3. Registry validation for all TurboChip v3 / SPEC_ALWAYS_D0 / MTP_PROFILE flags (NEFON_* and MEGASLOT_*)
    {
        const auto* v3_spec = hf::settings::find_spec("NEFON_TURBOCHIP_V3");
        check(v3_spec != nullptr && std::strcmp(v3_spec->default_value, "0") == 0,
              "NEFON_TURBOCHIP_V3 registry default flipped to 0 (opt-in)");

        float cum_d0 = 1.0f; int32_t emit_d0 = 0;
        const int rc_d0_stop = turbo_v3_gate_step_decision(
            0, 3, 0.10f, cum_d0, emit_d0, false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f, true);
        cum_d0 = 1.0f; emit_d0 = 0;
        const int rc_d0_cont = turbo_v3_gate_step_decision(
            0, 3, 0.60f, cum_d0, emit_d0, false, 0.70f, 0.55f, 0.45f, 0.23f, 0.46f, true);
        check(rc_d0_stop == 0 && rc_d0_cont == 1 && emit_d0 == 1,
              "spec_always_d0=true emits 1 below spec_min and obeys spec_chain1");

        const auto rep_nefon = hf::settings::validate({
            "NEFON_TURBOCHIP_V3=0",
            "NEFON_TURBOCHIP_V3_BELLMAN=0",
            "NEFON_TURBOCHIP_V3_GATE_A=0.23",
            "NEFON_TURBOCHIP_V3_GATE_B0=0.46",
            "NEFON_NEMOCHONK_SPEC_ALWAYS_D0=1",
            "NEFON_MTP_PROFILE=1",
        });
        check(rep_nefon.ok() && rep_nefon.warnings.empty() && rep_nefon.unknown.empty(),
              "All 6 NEFON_* TurboChip v3 / SPEC_ALWAYS_D0 / MTP_PROFILE flags registered with 0 warnings/errors/unknown");

        const auto rep_ms = hf::settings::validate({
            "MEGASLOT_TURBOCHIP_V3=1",
            "MEGASLOT_TURBOCHIP_V3_BELLMAN=1",
            "MEGASLOT_TURBOCHIP_V3_GATE_A=0.25",
            "MEGASLOT_TURBOCHIP_V3_GATE_B0=0.50",
            "MEGASLOT_NEMOCHONK_SPEC_ALWAYS_D0=1",
            "MEGASLOT_MTP_PROFILE=1",
        });
        check(rep_ms.ok() && rep_ms.warnings.empty() && rep_ms.unknown.empty(),
              "All 6 MEGASLOT_* TurboChip v3 / SPEC_ALWAYS_D0 / MTP_PROFILE flags validate with 0 warnings/errors/unknown");
    }
}

// ============================================================================
// W5-LoopFix: PR 1 (tool_choice="none" KV-cache parity + [ARGS] stop),
//             PR 2 (ToolCallFloodGuard + truncation bug fixes),
//             PR 3 (Universal content loop guard: exact <=512, heading-ordinal,
//                   prompt echo warn/strict hard-stop, monitor & CLM safety)
// ============================================================================
void test_w5_loop_and_cache_guards_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== W5-LoopFix (PR1 KV-Cache, PR2 ToolFlood/Trunc, PR3 Universal LoopGuard) ===\n");

    // -------------------------------------------------------------------------
    // PR 1: tool_choice == "none" preserves [AVAILABLE_TOOLS] & EffortLog keys
    // -------------------------------------------------------------------------
    {
        TekkenTokenizer tok;
        tok.load_from_json_string(make_synthetic_tekken_json());
        Mistral5ChatEncoder chat(tok);

        const nlohmann::json tools = nlohmann::json::array({
            {
                {"type", "function"},
                {"function", {
                    {"name", "web_search"},
                    {"description", "Search the web"},
                    {"parameters", {{"type", "object"}, {"properties", {{"query", {{"type", "string"}}}}}}}
                }}
            }
        });
        const nlohmann::json msgs = nlohmann::json::array({
            {{"role", "system"}, {"content", "You are a concise analyst."}},
            {{"role", "user"}, {"content", "hello world"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", nlohmann::json::array({
                {{"id", "call_1"}, {"type", "function"},
                 {"function", {{"name", "web_search"}, {"arguments", "{\"query\":\"hello\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "result hello"}}
        });

        const hf::ToolChoiceSpec tc_auto = hf::parse_tool_choice(nlohmann::json{{"tool_choice", "auto"}}, tools, false);
        const hf::ToolChoiceSpec tc_none = hf::parse_tool_choice(nlohmann::json{{"tool_choice", "none"}}, tools, false);
        check(tc_auto.mode == hf::ToolChoiceMode::Auto && tc_none.mode == hf::ToolChoiceMode::None,
              "PR1: OpenAI tool_choice auto vs none parsed cleanly");

        const nlohmann::json& pt_auto = prompt_tools_for_cache(tools);
        const nlohmann::json& pt_none = prompt_tools_for_cache(tools);
        const nlohmann::json eff_auto = active_tools_for_generation(tools, tc_auto);
        const nlohmann::json eff_none = active_tools_for_generation(tools, tc_none);
        check(!eff_auto.empty() && eff_none.empty(),
              "PR1: active_tools_for_generation keeps tools for auto and empties for none");

        ChatEncodeOptions copts;
        copts.reasoning_effort = "max";
        const auto ids_auto = chat.render_tokens(msgs, pt_auto, copts);
        const auto ids_none = chat.render_tokens(msgs, pt_none, copts);
        std::vector<int> me_a, me_n;
        int te_a = 0, te_n = 0;
        const auto ids_auto_b = chat.render_tokens_with_boundaries(msgs, pt_auto, copts, &me_a, &te_a);
        const auto ids_none_b = chat.render_tokens_with_boundaries(msgs, pt_none, copts, &me_n, &te_n);
        check(ids_auto == ids_none && ids_auto_b == ids_none_b && te_a == te_n && te_a > 0,
              "PR1: OpenAI seq=34->35 tool_choice=none keeps 100% bit-identical prompt_ids & [AVAILABLE_TOOLS]");

        // EffortLog user-key parity (tools hashed inside compute_effort_user_keys!)
        const auto keys_auto = hf::nemochonk::compute_effort_user_keys(msgs, pt_auto);
        const auto keys_none = hf::nemochonk::compute_effort_user_keys(msgs, pt_none);
        check(keys_auto == keys_none && !keys_auto.empty(),
              "PR1: compute_effort_user_keys bit-identical between tool_choice=auto and tool_choice=none");

        // Anthropic /v1/messages & /v1/messages/count_tokens parity
        const nlohmann::json anth_body_auto = {
            {"system", "You are a concise analyst."},
            {"tools", nlohmann::json::array({
                {{"name", "web_search"}, {"description", "Search"}, {"input_schema", {{"type", "object"}}}}
            })},
            {"tool_choice", {{"type", "auto"}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hello world"}}})}
        };
        nlohmann::json anth_body_none = anth_body_auto;
        anth_body_none["tool_choice"] = {{"type", "none"}};
        nlohmann::json om_a, ot_a, om_n, ot_n;
        hf::convert_anthropic_to_openai(anth_body_auto, om_a, ot_a);
        hf::convert_anthropic_to_openai(anth_body_none, om_n, ot_n);
        const hf::ToolChoiceSpec atc_none = hf::parse_tool_choice(anth_body_none, ot_n, true);
        check(atc_none.mode == hf::ToolChoiceMode::None &&
                  active_tools_for_generation(ot_n, atc_none).empty() &&
                  chat.render_tokens(om_a, prompt_tools_for_cache(ot_a), copts) ==
                      chat.render_tokens(om_n, prompt_tools_for_cache(ot_n), copts),
              "PR1: Anthropic tool_choice={type:none} keeps 100% bit-identical prompt_ids while eff_tools is empty");

        // Opus P1: [ARGS] post-think stop on no-tool turns (NEVER inside [THINK] or on tool turns)
        const int64_t args_id = tok.args_id();
        check(args_id == 32, "PR1: synthetic Tekken args_id == 32");
        check(should_stop_on_args_token(/*has_tools=*/false, /*in_think=*/false, args_id, args_id),
              "PR1: [ARGS] stops cleanly in post-think content phase when !has_tools");
        check(!should_stop_on_args_token(/*has_tools=*/false, /*in_think=*/true, args_id, args_id),
              "PR1: [ARGS] NEVER stops inside [THINK] even when !has_tools");
        check(!should_stop_on_args_token(/*has_tools=*/true, /*in_think=*/false, args_id, args_id),
              "PR1: [ARGS] NEVER stops when has_tools == true");
        check(!should_stop_on_args_token(/*has_tools=*/false, /*in_think=*/false, 50, args_id),
              "PR1: ordinary tokens do not trigger [ARGS] stop");

        // [TOOL_CALLS] hard ban in host sampler + grammar fallback + GPU bias list
        constexpr int V = 1300;
        const int32_t kTcId = static_cast<int32_t>(tok.tool_calls_id());
        const int32_t kBest = 260;
        const int32_t kEos = static_cast<int32_t>(tok.eos_token_id());
        std::vector<float> logits(V, 0.0f);
        logits[kTcId] = 120.0f;
        logits[kBest] = 40.0f;
        NemoChonkGenParams gp;
        gp.temperature = 0.0f;
        gp.logit_bias[kTcId] = 1e6f;
        gp.repetition_penalty = 1.5f;
        uint64_t rng = 42;
        std::vector<int64_t> hist = {kTcId};
        const int32_t picked = sample_logits_host(logits.data(), V, gp, hist, rng, kTcId, -1, nullptr, true, kEos);
        check(picked == kBest, "PR1: banned [TOOL_CALLS] skipped in sample_logits_host even with +1e6 client bias");
        std::vector<uint32_t> only_tc((V + 31) / 32, 0u);
        only_tc[static_cast<size_t>(kTcId >> 5)] = 1u << (kTcId & 31);
        check(sample_logits_host(logits.data(), V, gp, hist, rng, kTcId, -1, only_tc.data(), true, kEos) == kEos,
              "PR1: grammar allowing only banned [TOOL_CALLS] falls back to EOS");
        std::vector<int32_t> bids;
        std::vector<float> bvals;
        build_base_logit_bias(gp.logit_bias, V, kTcId, -1, bids, bvals);
        check(bids.size() == 1 && bids[0] == kTcId && bvals[0] == -1e30f,
              "PR1: build_base_logit_bias strips client bias on banned [TOOL_CALLS] and sets -1e30f hard ban");
    }

    // -------------------------------------------------------------------------
    // PR 2: ToolCallFloodGuard + Truncation Bug Fixes (non-stream, SSE, Anthropic)
    // -------------------------------------------------------------------------
    {
        // (a) seq=23: 180x identical web_search (with JSON key-order & whitespace variance) stops at 3rd
        ToolCallFloodGuard g;
        g.configure(16, 3, true);
        ToolCallFloodGuard::StopReason sr = ToolCallFloodGuard::StopReason::None;
        int fed = 0;
        const std::string calls[3] = {
            "[TOOL_CALLS]web_search[ARGS]{\"a\":1,\"query\":\"nemochonk\"}",
            "[TOOL_CALLS]web_search[ARGS]{\"query\": \"nemochonk\", \"a\": 1}",
            "[TOOL_CALLS]web_search[ARGS]{\"a\":1,\"query\":\"nemochonk\"}",
        };
        for (int i = 0; i < 180 && sr == ToolCallFloodGuard::StopReason::None; ++i) {
            const std::string& blk = calls[i % 3];
            // Feed char-by-char to exercise streaming boundary handling
            for (char ch : blk) {
                sr = g.observe(std::string_view(&ch, 1));
                if (sr != ToolCallFloodGuard::StopReason::None) break;
            }
            ++fed;
        }
        check(sr == ToolCallFloodGuard::StopReason::Identical &&
                  g.total_calls == 3 && fed == 3 &&
                  std::strcmp(ToolCallFloodGuard::reason_name(sr), "tool_flood:identical") == 0,
              "PR2: seq=23 180x identical web_search (sorted-key canonical) stops at balanced close of 3rd call");

        // (b) 20 distinct calls capped cleanly at 16
        ToolCallFloodGuard gcap;
        gcap.configure(16, 3, true);
        ToolCallFloodGuard::StopReason sr_cap = ToolCallFloodGuard::StopReason::None;
        for (int i = 0; i < 20 && sr_cap == ToolCallFloodGuard::StopReason::None; ++i) {
            sr_cap = gcap.observe("[TOOL_CALLS]read_file[ARGS]{\"idx\":" + std::to_string(i) + "}");
        }
        check(sr_cap == ToolCallFloodGuard::StopReason::Cap &&
                  gcap.total_calls == 16 &&
                  std::strcmp(ToolCallFloodGuard::reason_name(sr_cap), "tool_flood:cap") == 0,
              "PR2: distinct tool calls stop cleanly at balanced close of 16th call");

        // (c) parallel_tool_calls == false stops at balanced close of 1st call
        ToolCallFloodGuard gnp;
        gnp.configure(16, 3, false);
        const auto sr_np = gnp.observe("[TOOL_CALLS]web_search[ARGS]{\"q\":\"one\"}");
        check(sr_np == ToolCallFloodGuard::StopReason::NonParallel &&
                  gnp.total_calls == 1 &&
                  std::strcmp(ToolCallFloodGuard::reason_name(sr_np), "tool_flood:nonparallel") == 0,
              "PR2: parallel_tool_calls=false stops cleanly at balanced close of 1st call");

        // (d) Empty-arg call ("[TOOL_CALLS]ping" without [ARGS]) counted when next [TOOL_CALLS] arrives
        ToolCallFloodGuard gempty;
        gempty.configure(16, 3, true);
        check(gempty.observe("[TOOL_CALLS]ping") == ToolCallFloodGuard::StopReason::None && gempty.total_calls == 0,
              "PR2: bare [TOOL_CALLS]ping waits until next [TOOL_CALLS]");
        check(gempty.observe("[TOOL_CALLS]ping") == ToolCallFloodGuard::StopReason::None && gempty.total_calls == 1,
              "PR2: 2nd [TOOL_CALLS] counts 1st bare ping");
        check(gempty.observe("[TOOL_CALLS]ping") == ToolCallFloodGuard::StopReason::None && gempty.total_calls == 2,
              "PR2: 3rd [TOOL_CALLS] counts 2nd bare ping");
        check(gempty.observe("[TOOL_CALLS]ping") == ToolCallFloodGuard::StopReason::Identical && gempty.total_calls == 3,
              "PR2: 4th [TOOL_CALLS] counts 3rd identical bare ping and stops");

        // (e) Forced prefix seeding at effort=none counts call #1
        ToolCallFloodGuard gseed;
        gseed.configure(16, 2, true);
        gseed.seed_prefix("[TOOL_CALLS]web_search[ARGS]");
        check(gseed.observe("{\"q\":\"x\"}") == ToolCallFloodGuard::StopReason::None && gseed.total_calls == 1,
              "PR2: seeded forced prefix counts call #1 upon balanced '}'");
        check(gseed.observe("[TOOL_CALLS]web_search[ARGS]{\"q\":\"x\"}") == ToolCallFloodGuard::StopReason::Identical,
              "PR2: identical call #2 after seeded forced prefix triggers Identical stop");

        // (f) Truncation fixes — Non-stream parse_response
        {
            std::string r, c;
            nlohmann::json calls_j;
            // Cut right after [ARGS] (no </s>) -> drop tail cleanly, keep valid first call, NO bogus {}
            Mistral5StreamParser::parse_response(
                "Intro\n[TOOL_CALLS]web_search[ARGS]{\"q\":\"ok\"}[TOOL_CALLS]bad[ARGS]",
                r, c, calls_j, "call_");
            check(calls_j.size() == 1 && calls_j[0]["function"]["name"] == "web_search" &&
                      c == "Intro" && c.find("[TOOL_CALLS]") == std::string::npos,
                  "PR2: non-stream drops truncated tail right after [ARGS] (no bogus {}, no raw leak)");

            // Cut mid-JSON -> drop tail cleanly, NO raw [TOOL_CALLS]...[ARGS] leaked into content
            Mistral5StreamParser::parse_response(
                "Preface\n[TOOL_CALLS]web_search[ARGS]{\"q\":\"unterminated",
                r, c, calls_j, "call_");
            check(calls_j.empty() && c == "Preface" && c.find("[TOOL_CALLS]") == std::string::npos,
                  "PR2: non-stream drops mid-JSON truncated tool call with zero raw leak");

            // Cut before [ARGS] -> drop tail cleanly
            Mistral5StreamParser::parse_response(
                "Preface\n[TOOL_CALLS]web_sea",
                r, c, calls_j, "call_");
            check(calls_j.empty() && c == "Preface" && c.find("[TOOL_CALLS]") == std::string::npos,
                  "PR2: non-stream drops truncated [TOOL_CALLS] before [ARGS] with zero raw leak");

            // Explicit EOS zero-arg call still valid
            Mistral5StreamParser::parse_response("[TOOL_CALLS]ping[ARGS]</s>", r, c, calls_j, "call_");
            check(calls_j.size() == 1 && calls_j[0]["function"]["name"] == "ping" &&
                      calls_j[0]["function"]["arguments"] == "{}",
                  "PR2: explicit EOS [TOOL_CALLS]ping[ARGS]</s> still parses as valid zero-arg call");

            // Bare empty-arg call followed by another [TOOL_CALLS] parses both
            Mistral5StreamParser::parse_response(
                "[TOOL_CALLS]ping[TOOL_CALLS]web_search[ARGS]{\"q\":\"x\"}",
                r, c, calls_j, "call_");
            check(calls_j.size() == 2 && calls_j[0]["function"]["name"] == "ping" &&
                      calls_j[1]["function"]["name"] == "web_search",
                  "PR2: bare [TOOL_CALLS]ping followed by next [TOOL_CALLS] parses both cleanly");
        }

        // (g) Truncation fixes — Streaming Mistral5ToolCallStreamParser
        {
            const auto dummy_tools = nlohmann::json::parse(R"([
                {"type":"function","function":{"name":"web_search"}},
                {"type":"function","function":{"name":"ping"}},
                {"type":"function","function":{"name":"cut"}}
            ])");
            const std::string prose = "quoted \"marker\"\n" + std::string(350, 'x') + "[/THINK]";
            const std::string raw = "[THINK]quote [TOOL_CALLS]ping[ARGS]{}[/THINK]"
                                    "[TOOL_CALLS]" + prose + "[TOOL_CALLS]unknown[TOOL_CALLS]ping";
            std::string reasoning, content;
            nlohmann::json calls;
            parse_mistral5_response(raw + "</s>", reasoning, content, calls, "call_", &dummy_tools);
            check(reasoning == "quote [TOOL_CALLS]ping[ARGS]{}" && content == prose + "unknown" &&
                  calls.size() == 1 && calls[0]["function"]["name"] == "ping",
                  "W104: reasoning and malformed names cannot consume the real call");
            Mistral5StreamParser split;
            Mistral5ToolCallStreamParser stream(dummy_tools, "call_", true, 1);
            std::string sr, sc;
            nlohmann::json streamed = nlohmann::json::array();
            auto text = [&](const std::string& s) { sc += s; };
            auto tool = [&](const nlohmann::json& j) { streamed.push_back(j); };
            for (char ch : raw) {
                auto [r, c] = split.feed(std::string(1, ch));
                sr += r;
                stream.feed(c, text, tool);
            }
            auto [rf, cf] = split.finish();
            stream.feed(cf, text, tool);
            stream.finish(text, tool, true);
            check(sr + rf == reasoning && sc == content && streamed.size() == 1 &&
                  streamed[0]["function"]["name"] == "ping",
                  "W104: byte-split SSE ignores quoted and undeclared calls before cap");
            // Cut right after [ARGS] with clean_eos=false
            Mistral5ToolCallStreamParser sp1(dummy_tools, "call_", true, 0);
            std::string streamed_c1;
            std::vector<nlohmann::json> streamed_t1;
            auto on_c1 = [&](const std::string& s) { streamed_c1 += s; };
            auto on_t1 = [&](const nlohmann::json& j) { streamed_t1.push_back(j); };
            sp1.feed("Hi [TOOL_CALLS]web_search[ARGS]{\"q\":\"a\"}[TOOL_CALLS]cut[ARGS]", on_c1, on_t1);
            sp1.finish(on_c1, on_t1, /*clean_eos=*/false);
            check(streamed_t1.size() == 1 && streamed_t1[0]["function"]["name"] == "web_search" &&
                      streamed_c1 == "Hi " && streamed_c1.find("[TOOL_CALLS]") == std::string::npos,
                  "PR2: streaming parser drops tail cut right after [ARGS] on non-EOS finish");

            // Cut mid-JSON with clean_eos=false
            Mistral5ToolCallStreamParser sp2(dummy_tools, "call_", true, 0);
            std::string streamed_c2;
            std::vector<nlohmann::json> streamed_t2;
            auto on_c2 = [&](const std::string& s) { streamed_c2 += s; };
            auto on_t2 = [&](const nlohmann::json& j) { streamed_t2.push_back(j); };
            sp2.feed("Hi [TOOL_CALLS]web_search[ARGS]{\"q\":\"cut", on_c2, on_t2);
            sp2.finish(on_c2, on_t2, /*clean_eos=*/false);
            check(streamed_t2.empty() && streamed_c2 == "Hi " &&
                      streamed_c2.find("[TOOL_CALLS]") == std::string::npos,
                  "PR2: streaming parser drops mid-JSON truncated tail without leaking raw text");

            // Clean EOS zero-arg call still works
            Mistral5ToolCallStreamParser sp3(dummy_tools, "call_", true, 0);
            std::string streamed_c3;
            std::vector<nlohmann::json> streamed_t3;
            auto on_c3 = [&](const std::string& s) { streamed_c3 += s; };
            auto on_t3 = [&](const nlohmann::json& j) { streamed_t3.push_back(j); };
            sp3.feed("[TOOL_CALLS]ping[ARGS]", on_c3, on_t3);
            sp3.finish(on_c3, on_t3, /*clean_eos=*/true);
            check(streamed_t3.size() == 1 && streamed_t3[0]["function"]["name"] == "ping" &&
                      streamed_t3[0]["function"]["arguments"] == "{}",
                  "PR2: streaming parser still flushes zero-arg call on clean_eos=true");
        }

        // (h) Truncation fix — Anthropic non-stream never fabricates {} for unparseable args
        {
            const nlohmann::json mixed_calls = nlohmann::json::array({
                {{"id", "toolu_1"}, {"function", {{"name", "ok_fn"}, {"arguments", "{\"k\":1}"}}}},
                {{"id", "toolu_2"}, {"function", {{"name", "bad_json"}, {"arguments", "{\"k\":"}}}},
                {{"id", "toolu_3"}, {"function", {{"name", "non_obj"}, {"arguments", "[1,2,3]"}}}},
            });
            nlohmann::json blocks = nlohmann::json::array();
            const size_t n_ok = append_anthropic_tool_use_blocks(mixed_calls, blocks);
            check(n_ok == 1 && blocks.size() == 1 && blocks[0]["name"] == "ok_fn" &&
                      blocks[0]["input"]["k"] == 1,
                  "PR2: Anthropic non-stream drops unparseable/non-object tool args instead of fabricating {}");
        }
    }

    // -------------------------------------------------------------------------
    // PR 3: Universal Content Loop Guard (Prongs 1, 2, 3 + Safety Gates + Monitor + CLM)
    // -------------------------------------------------------------------------
    {
        // (a) Settings registry + env flag resolution (NEFON_* and MEGASLOT_*)
        const auto rep_n = hf::settings::validate({
            "NEFON_CONTENT_LOOP_GUARD=1",
            "NEFON_PERSISTENT_CONTENT_ANTI_LOOP=1",
            "NEFON_MAX_TOOL_CALLS_PER_TURN=16",
            "NEFON_MAX_IDENTICAL_TOOL_CALLS=3",
        });
        check(rep_n.ok() && rep_n.warnings.empty() && rep_n.unknown.empty(),
              "PR3: all W5-LoopFix NEFON_* env flags registered with 0 errors/warnings/unknown");
        const auto rep_m = hf::settings::validate({
            "MEGASLOT_CONTENT_LOOP_GUARD=1",
            "MEGASLOT_MAX_TOOL_CALLS_PER_TURN=24",
            "MEGASLOT_MAX_IDENTICAL_TOOL_CALLS=4",
        });
        check(rep_m.ok() && rep_m.warnings.empty() && rep_m.unknown.empty(),
              "PR3: all W5-LoopFix MEGASLOT_* env flags validate with 0 errors/warnings/unknown");

        hf::env::unset("NEFON_CONTENT_LOOP_GUARD");
        hf::env::unset("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");
        check(resolve_content_loop_guard_from_env(), "PR3: NEFON_CONTENT_LOOP_GUARD defaults to ON");
        hf::env::set("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "0");
        check(!resolve_content_loop_guard_from_env(), "PR3: legacy NEFON_PERSISTENT_CONTENT_ANTI_LOOP=0 disables when new flag unset");
        hf::env::set("NEFON_CONTENT_LOOP_GUARD", "1");
        check(resolve_content_loop_guard_from_env(), "PR3: explicit NEFON_CONTENT_LOOP_GUARD=1 overrides legacy 0");
        hf::env::set("NEFON_CONTENT_LOOP_GUARD", "0");
        check(!resolve_content_loop_guard_from_env(), "PR3: NEFON_CONTENT_LOOP_GUARD=0 disables universally");
        hf::env::unset("NEFON_CONTENT_LOOP_GUARD");
        hf::env::unset("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");

        hf::env::set("NEFON_MAX_TOOL_CALLS_PER_TURN", "999");
        check(resolve_max_tool_calls_per_turn_from_env() == 64, "PR2: NEFON_MAX_TOOL_CALLS_PER_TURN clamps high to 64");
        hf::env::set("NEFON_MAX_TOOL_CALLS_PER_TURN", "0");
        check(resolve_max_tool_calls_per_turn_from_env() == 1, "PR2: NEFON_MAX_TOOL_CALLS_PER_TURN clamps low to 1");
        hf::env::unset("NEFON_MAX_TOOL_CALLS_PER_TURN");
        check(resolve_max_tool_calls_per_turn_from_env() == 16, "PR2: NEFON_MAX_TOOL_CALLS_PER_TURN defaults to 16");

        hf::env::set("NEFON_MAX_IDENTICAL_TOOL_CALLS", "1");
        check(resolve_max_identical_tool_calls_from_env() == 2, "PR2: NEFON_MAX_IDENTICAL_TOOL_CALLS clamps low to 2");
        hf::env::set("NEFON_MAX_IDENTICAL_TOOL_CALLS", "99");
        check(resolve_max_identical_tool_calls_from_env() == 16, "PR2: NEFON_MAX_IDENTICAL_TOOL_CALLS clamps high to 16");
        hf::env::unset("NEFON_MAX_IDENTICAL_TOOL_CALLS");
        check(resolve_max_identical_tool_calls_from_env() == 3, "PR2: NEFON_MAX_IDENTICAL_TOOL_CALLS defaults to 3");

        // (b) Safety gates: no-tool turn MUST NOT latch on literal [ARGS]/<invoke; due_for_check deduplicates
        {
            PersistentContentLoopGuard g;
            g.allow_tool_call_latch = false;
            g.observe(100, "Explain [ARGS] and <invoke name=\"x\"> in prose.");
            check(!g.tool_call_active, "PR3: no-tool turn ignores literal [ARGS]/<invoke (no latch)");
            for (int i = 0; i < 63; ++i) g.observe(200 + i, "word ");
            check(g.tokens_seen == 64 && g.due_for_check(), "PR3: due_for_check true at 64");
            g.mark_checked();
            check(!g.due_for_check(), "PR3: due_for_check stays false while tokens_seen stands still");
        }

        // (c) Prong 1: Exact repeats up to period 512 (window 2048) MUST stop
        for (int period : {320, 512}) {
            PersistentContentLoopGuard g;
            g.allow_tool_call_latch = false;
            bool stopped = false;
            for (int i = 0; i < 4600 && !stopped; ++i) {
                const int k = i % period;
                g.observe(12000 + k, std::string("term") + static_cast<char>('a' + (k % 26)) + " ");
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) stopped = true;
                }
            }
            check(stopped && g.last_trigger == ContentLoopTrigger::Exact,
                  period == 320
                      ? "PR3 Prong 1: exact period-320 NL loop stops via window-2048 union coverage"
                      : "PR3 Prong 1: exact period-512 NL loop stops via window-2048 union coverage");
        }

        // (d) Prong 2: seq=35 #### 14..133 ZUSATZ-EMPFEHLUNG (~320-tok period, non-persistent) MUST stop
        //     Including across digit-width boundaries 9->10 and 99->100 and with constant body numbers!
        auto run_heading_loop = [](int start_ord, int body_tokens, bool split_digits,
                                   bool in_fence, bool as_table, bool extra_varying_num,
                                   bool atx_heading, bool unique_bodies) -> bool {
            PersistentContentLoopGuard g;
            g.allow_tool_call_latch = false;
            int64_t uid = 900000;
            if (in_fence) {
                g.observe(500, "```markdown\n");
            }
            for (int cyc = 0; cyc < 8; ++cyc) {
                const int ord = start_ord + cyc;
                if (as_table) {
                    g.observe(600, "| ");
                } else if (atx_heading) {
                    g.observe(601, "#### ");
                } else {
                    g.observe(602, "Item ");
                }
                const std::string ord_s = std::to_string(ord);
                if (split_digits) {
                    for (char d : ord_s) {
                        g.observe(700 + (d - '0'), std::string(1, d));
                    }
                } else {
                    g.observe(7000 + ord, ord_s);
                }
                g.observe(603, " ZUSATZ-EMPFEHLUNG\n");
                // Constant body number inside every cycle (must still trigger!)
                g.observe(604, "Prioritaet ");
                g.observe(605, "3");
                g.observe(606, " Prozent ");
                if (extra_varying_num) {
                    g.observe(8000 + cyc, std::to_string(100 + cyc * 7));
                    g.observe(607, " ");
                }
                for (int t = 0; t < body_tokens; ++t) {
                    const int64_t tid = unique_bodies ? (uid++) : (20000 + t);
                    g.observe(tid, std::string("analyse") + static_cast<char>('a' + (t % 26)) + " ");
                    if (g.due_for_check()) {
                        g.mark_checked();
                        if (g.check("")) return true;
                    }
                }
                g.observe(608, "\n");
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) return true;
                }
            }
            return g.check("");
        };

        check(run_heading_loop(/*start_ord=*/14, /*body_tokens=*/310, /*split_digits=*/false,
                               false, false, false, true, false),
              "PR3 Prong 2: seq=35 #### 14..21 ZUSATZ-EMPFEHLUNG (~320-tok period) MUST stop");
        check(run_heading_loop(/*start_ord=*/8, /*body_tokens=*/80, /*split_digits=*/true,
                               false, false, false, true, false),
              "PR3 Prong 2: survives 9->10 digit-width & multi-token digit transition");
        check(run_heading_loop(/*start_ord=*/98, /*body_tokens=*/80, /*split_digits=*/true,
                               false, false, false, true, false),
              "PR3 Prong 2: survives 99->100 digit-width & multi-token digit transition");

        // Must-pass negative controls for Prong 2
        check(!run_heading_loop(14, 80, false, /*in_fence=*/true, false, false, true, false),
              "PR3 Prong 2 NEG: heading loop inside fenced code block MUST NOT stop");
        check(!run_heading_loop(14, 80, false, false, /*as_table=*/true, false, false, false),
              "PR3 Prong 2 NEG: numbered Markdown table rows MUST NOT stop");
        check(!run_heading_loop(14, 80, false, false, false, /*extra_varying_num=*/true, true, false),
              "PR3 Prong 2 NEG: headings with >1 varying numeric run per cycle MUST NOT stop");
        check(!run_heading_loop(14, 80, false, false, false, false, /*atx_heading=*/false, false),
              "PR3 Prong 2 NEG: non-heading numbered lines (logs/lists) MUST NOT stop");
        check(!run_heading_loop(14, 80, false, false, false, false, true, /*unique_bodies=*/true),
              "PR3 Prong 2 NEG: normal multi-section Markdown essay with distinct bodies MUST NOT stop");
        check(!run_heading_loop(14, /*body_tokens=*/20, false, false, false, false, true, false),
              "PR3 Prong 2 NEG: short heading cycle (<48 non-digit tokens) MUST NOT stop");

        // Numbered SQL / JSON negative controls against full guard (Prongs 1+2+3)
        {
            PersistentContentLoopGuard g_sql;
            g_sql.allow_tool_call_latch = false;
            bool stopped_sql = false;
            for (int r = 1; r <= 80 && !stopped_sql; ++r) {
                g_sql.observe(30001, "INSERT INTO items VALUES (");
                g_sql.observe(40000 + r, std::to_string(r));
                g_sql.observe(30002, ", 'alpha beta gamma delta epsilon zeta eta theta');\n");
                if (g_sql.due_for_check()) {
                    g_sql.mark_checked();
                    if (g_sql.check("")) stopped_sql = true;
                }
            }
            check(!stopped_sql, "PR3 NEG: numbered SQL INSERT sequence MUST NOT stop");

            PersistentContentLoopGuard g_json;
            g_json.allow_tool_call_latch = false;
            bool stopped_json = false;
            for (int r = 1; r <= 80 && !stopped_json; ++r) {
                g_json.observe(31001, "{\"id\": ");
                g_json.observe(50000 + r, std::to_string(r));
                g_json.observe(31002, ", \"status\": \"ok\", \"label\": \"record\"}\n");
                if (g_json.due_for_check()) {
                    g_json.mark_checked();
                    if (g_json.check("")) stopped_json = true;
                }
            }
            check(!stopped_json, "PR3 NEG: numbered JSON array sequence MUST NOT stop");
        }

        // (e) Prong 3: Prompt Echo — telemetry-only warn at 256, strict hard-stop on (a)/(b)/(c)
        {
            // Build a synthetic prompt: [0..299] system, boundary at 300, [301..1799] last user (1499 toks)
            std::vector<int64_t> prompt(1800);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 100000 + static_cast<int64_t>(i);
            const std::vector<size_t> bounds = {0, 299, 300, 1799};

            // (e1) 300-token verbatim quote inside last user message -> WARN ONLY, NO hard stop!
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Summarize the findings below.");
                for (int i = 0; i < 40; ++i) g.observe(200000 + i, "intro ");
                for (int i = 0; i < 300; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop() && !g.check(""),
                      "PR3 Prong 3: 300-tok single quote sets telemetry prompt_echo_warn ONLY (no hard stop)");
            }

            // (e2) 2K-token file rewrite with copy intent -> MUST PASS without hard stop!
            {
                std::vector<int64_t> big_prompt(2400);
                for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = 150000 + static_cast<int64_t>(i);
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(big_prompt.data(), big_prompt.size(), {0, 199, 200, 2399},
                                   201, 2399, "Please rewrite this C++ file cleanly:");
                for (size_t i = 201; i < 2399; ++i) g.observe(big_prompt[i], "code ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop() && !g.check(""),
                      "PR3 Prong 3 NEG: 2K-token file rewrite with copy intent MUST PASS");
            }

            // (e3) 2K-token file output inside fenced code block (even without copy-intent words) -> MUST PASS!
            {
                std::vector<int64_t> big_prompt(2400);
                for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = 160000 + static_cast<int64_t>(i);
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(big_prompt.data(), big_prompt.size(), {0, 199, 200, 2399},
                                   201, 2399, "Inspect the module below and apply the patch.");
                g.observe(300000, "```cpp\n");
                for (size_t i = 201; i < 2399; ++i) g.observe(big_prompt[i], "code ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop() && !g.check(""),
                      "PR3 Prong 3 NEG: 2K-token verbatim output inside fenced code block MUST PASS");
            }

            // (e4) Condition (a): 256-token copy crossing role/message boundary -> MUST hard stop!
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Answer the question.");
                for (int i = 0; i < 270; ++i) g.observe(prompt[200 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_hard_stop() && g.check("") &&
                          g.last_trigger == ContentLoopTrigger::PromptEcho,
                      "PR3 Prong 3(a): 256-tok copy crossing role/message boundary hard-stops");
            }

            // (e5) Condition (b) (W74 Opus #21 fix): 2nd copy (Search/Replace old->new) MUST PASS,
            // 3rd disjoint copy of the same >=256-token span -> MUST hard stop!
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Answer the question.");
                for (int i = 0; i < 280; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop(),
                      "PR3 Prong 3(b): 1st copy of 280-tok span only warns");
                for (int i = 0; i < 12; ++i) g.observe(250000 + i, "gap ");
                for (int i = 0; i < 280; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(!g.prompt_echo_hard_stop(),
                      "PR3 Prong 3(b) W74: 2nd copy (Search/Replace old->new) does NOT hard-stop");
                for (int i = 0; i < 12; ++i) g.observe(260000 + i, "gap2 ");
                for (int i = 0; i < 270; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_hard_stop() && g.check("") &&
                          g.last_trigger == ContentLoopTrigger::PromptEcho,
                      "PR3 Prong 3(b) W74: 3rd copy of same >=256-tok span hard-stops");
            }

            // (e5b) Condition (b) code-fence exemption: two before/after fenced >=256-tok copies pass!
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Show before and after.");
                for (int rep = 0; rep < 3; ++rep) {
                    g.observe(270000 + rep * 20, "```cpp\n");
                    for (int i = 0; i < 270; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "code ");
                    g.observe(270001 + rep * 20, "\n```\n");
                    for (int i = 0; i < 10; ++i) g.observe(270002 + rep * 20 + i, "txt ");
                }
                check(!g.prompt_echo_hard_stop(),
                      "PR3 Prong 3(b) W74: fenced code blocks exempt from condition (b)");
            }

            // (e5c) Forced tool-call prefix latch: note_tool_call_started() disarms prompt_echo
            // only when allow_tool_call_latch is true (has_tools).
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = true;
                g.note_tool_call_started();
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Edit the file.");
                for (int rep = 0; rep < 3; ++rep) {
                    for (int i = 0; i < 270; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "arg ");
                    for (int i = 0; i < 12; ++i) g.observe(280000 + rep * 20 + i, "sep ");
                }
                check(g.tool_call_active && !g.prompt_echo_warn(),
                      "PR3 Prong 3(b) W74: forced tool-call latch sets tool_call_active & suppresses warn");
            }

            // (e5d) Multi-occurrence prompt span (k=2 identical blocks in prompt): 2 copies pass,
            // 3rd disjoint copy still hard-stops cleanly (max(live_ge256, 2) == 2).
            {
                std::vector<int64_t> dup_prompt = prompt;
                for (size_t i = 0; i < 300; ++i) dup_prompt[1100 + i] = dup_prompt[500 + i];
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(dup_prompt.data(), dup_prompt.size(), bounds, 301, 1799,
                                   "Answer the question.");
                for (int i = 0; i < 280; ++i) g.observe(dup_prompt[500 + static_cast<size_t>(i)], "tok ");
                for (int i = 0; i < 12; ++i) g.observe(290000 + i, "g1 ");
                for (int i = 0; i < 280; ++i) g.observe(dup_prompt[500 + static_cast<size_t>(i)], "tok ");
                check(!g.prompt_echo_hard_stop(),
                      "PR3 Prong 3(b) W74: k=2 prompt dup allows 2 disjoint copies");
                for (int i = 0; i < 12; ++i) g.observe(291000 + i, "g2 ");
                for (int i = 0; i < 270; ++i) g.observe(dup_prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_hard_stop() && g.check("") &&
                          g.last_trigger == ContentLoopTrigger::PromptEcho,
                      "PR3 Prong 3(b) W74: k=2 prompt dup still hard-stops on 3rd copy");
            }

            // (e6) Condition (c) (seq=22): full verbatim echo of 1200-tok last user message from start -> hard stop!
            {
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1501,
                                   "Analyze the market report and summarize risks.");
                // 90% of 1200 = 1080 tokens (>= 1024)
                for (int i = 0; i < 1070; ++i) g.observe(prompt[301 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop(),
                      "PR3 Prong 3(c): below 90% threshold (1070/1200) does not hard-stop yet");
                for (int i = 1070; i < 1090; ++i) g.observe(prompt[301 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_hard_stop() && g.check("") &&
                          g.last_trigger == ContentLoopTrigger::PromptEcho,
                      "PR3 Prong 3(c): seq=22 full verbatim echo of last user message hard-stops at >=max(1024,90%)");
            }

            // Copy-intent cues (EN + DE, word-boundary safety on "prefix")
            check(user_prompt_has_copy_intent("Bitte gib den Text exakt wieder.") &&
                      user_prompt_has_copy_intent("Übersetze diesen Abschnitt") &&
                      user_prompt_has_copy_intent("Bitte korrigiere diese Datei") &&
                      user_prompt_has_copy_intent("Please fix this function") &&
                      !user_prompt_has_copy_intent("Analyze the prefix cache hit ratio and suffix draft."),
                  "PR3 Prong 3: EN/DE copy-intent detector matches intent cues without false-matching 'prefix'");
        }

        // (f) LiveSessionMonitor loop_warn wiring & preservation across finish_turn
        {
            hf::LiveSessionMonitor mon;
            hf::LiveSessionMonitor::BeginTurnInfo bi;
            bi.req_id = 1;
            bi.client = "studio";
            bi.endpoint = "/v1/chat/completions";
            bi.model = "nemochonk";
            bi.effort = "max";
            bi.prompt_tokens = 18000;
            const uint64_t seq = mon.begin_turn(bi);
            mon.record_loop_guard(seq, "prompt_echo_warn", ">=256 contiguous prompt tokens", /*alert=*/false);
            check(mon.to_json(0, 18500)["circuit_breakers"]["loop_warn"]["status"] == "warn",
                  "PR3 Monitor: telemetry prompt_echo_warn sets loop_warn status=warn");
            mon.record_loop_guard(seq, "content_loop:heading_ordinal", {}, /*alert=*/true);
            mon.finish_turn(seq, "length", 100.0, 2000.0, 1920, 400, 0, 0);
            const auto j = mon.to_json(0, 19920);
            check(j["circuit_breakers"]["loop_warn"]["status"] == "alert" &&
                      j["current"]["loop_guard_reason"] == "content_loop:heading_ordinal",
                  "PR3 Monitor: loop guard alert preserved across finish_turn and exposed on turn snapshot");
        }

        // (g) CLM learning gate: skip on loop/flood stops, NEVER on normal finish_reason == "length"
        {
            NemoChonkGenResult normal_len;
            normal_len.finish_reason = "length";
            check(!should_skip_clm_learning_for_result(normal_len),
                  "PR3 CLM: normal finish_reason=length MUST still learn");

            NemoChonkGenResult loop_res;
            loop_res.finish_reason = "length";
            loop_res.loop_stop_reason = "content_loop:heading_ordinal";
            check(should_skip_clm_learning_for_result(loop_res),
                  "PR3 CLM: content loop stop MUST skip CLM learning");

            NemoChonkGenResult flood_res;
            flood_res.finish_reason = "stop";
            flood_res.tool_flood_stopped = true;
            flood_res.loop_stop_reason = "tool_flood:identical";
            check(should_skip_clm_learning_for_result(flood_res),
                  "PR3 CLM: tool flood stop MUST skip CLM learning");

            // P2-3: NonParallel stop is a NORMAL stop — CLM learning stays enabled.
            NemoChonkGenResult np_res;
            np_res.finish_reason = "stop";
            np_res.tool_flood_stopped = false;  // P2-3: NOT set for NonParallel
            np_res.loop_stop_reason.clear();     // P2-3: NOT set for NonParallel
            check(!should_skip_clm_learning_for_result(np_res),
                  "P2-3: NonParallel stop keeps CLM learning enabled (no flood flag, no loop reason)");
        }

        // ---------------------------------------------------------------------
        // Opus P1 negative tests: legitimate copy/rewrite MUST PASS (no hard stop)
        // ---------------------------------------------------------------------
        {
            // (a) 2K file rewrite where the SOURCE FILE contains the same 300-tok block
            // at two different positions -> model rewrites once -> MUST PASS (disjoint
            // output spans, not a true double-copy of one prompt span).
            {
                std::vector<int64_t> big_prompt(2400);
                for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = 170000 + static_cast<int64_t>(i);
                // Make positions [500..799] and [1100..1399] identical (repeated block in source).
                for (size_t i = 0; i < 300; ++i) big_prompt[1100 + i] = big_prompt[500 + i];
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(big_prompt.data(), big_prompt.size(), {0, 199, 200, 2399},
                                   201, 2399, "Please rewrite this file cleanly:");
                // Single rewrite: emit each source position exactly once.
                for (size_t i = 201; i < 2399; ++i) g.observe(big_prompt[i], "code ");
                check(!g.prompt_echo_hard_stop() && !g.check(""),
                      "P1 NEG(a): 2K file rewrite with same 300-tok block twice in source MUST PASS");
            }

            // (b) 320-tok repeating array single rewrite -> MUST PASS
            {
                std::vector<int64_t> big_prompt(2400);
                for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = 180000 + static_cast<int64_t>(i);
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(big_prompt.data(), big_prompt.size(), {0, 199, 200, 2399},
                                   201, 2399, "Please rewrite this array cleanly:");
                // Single rewrite of a 320-token repeating array (e.g. a lookup table).
                for (size_t i = 0; i < 320; ++i) g.observe(big_prompt[300 + (i % 80)], "arr ");
                check(!g.prompt_echo_hard_stop() && !g.check(""),
                      "P1 NEG(b): 320-tok repeating array single rewrite MUST PASS");
            }

            // (c) 16 identical 20-tok rows single rewrite -> MUST PASS
            {
                std::vector<int64_t> big_prompt(2400);
                for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = 190000 + static_cast<int64_t>(i);
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(big_prompt.data(), big_prompt.size(), {0, 199, 200, 2399},
                                   201, 2399, "Please rewrite these rows cleanly:");
                // 16 identical 20-token rows (e.g. a SQL INSERT with repeated values).
                for (int row = 0; row < 16; ++row) {
                    for (int t = 0; t < 20; ++t) g.observe(big_prompt[400 + static_cast<size_t>(t)], "row ");
                }
                check(!g.prompt_echo_hard_stop() && !g.check(""),
                      "P1 NEG(c): 16 identical 20-tok rows single rewrite MUST PASS");
            }

            // (d) TRUE triple-copy of the same >=256-token span -> MUST still hard-stop!
            // (W74 Opus #21 fix: 2nd copy allowed for Search/Replace old->new, 3rd copy cuts.)
            {
                std::vector<int64_t> prompt(1800);
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 100000 + static_cast<int64_t>(i);
                const std::vector<size_t> bounds = {0, 299, 300, 1799};
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = false;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Answer the question.");
                // First copy of a 280-token span.
                for (int i = 0; i < 280; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_warn() && !g.prompt_echo_hard_stop(),
                      "P1 POS: 1st copy of 280-tok span only warns");
                // Gap, then second copy of the SAME span -> still allowed (Search/Replace).
                for (int i = 0; i < 12; ++i) g.observe(250000 + i, "gap ");
                for (int i = 0; i < 280; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(!g.prompt_echo_hard_stop(),
                      "P1 POS W74: 2nd copy of same >=256-tok span allowed for Search/Replace");
                // Gap, then third copy of the SAME span -> hard stop.
                for (int i = 0; i < 12; ++i) g.observe(260000 + i, "gap2 ");
                for (int i = 0; i < 270; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(g.prompt_echo_hard_stop() && g.check("") &&
                          g.last_trigger == ContentLoopTrigger::PromptEcho,
                      "P1 POS W74: true triple-copy of same >=256-tok span STILL hard-stops");
            }
        }

        // ---------------------------------------------------------------------
        // Opus P2 tests
        // ---------------------------------------------------------------------
        {
            // P2-1: malformed 1st tool call followed by 3 identical calls STILL stops.
            {
                ToolCallFloodGuard g;
                g.configure(16, 3, true);
                // Malformed first call: unterminated args (no closing brace), then resync.
                auto sr = g.observe("[TOOL_CALLS]broken[ARGS]{\"x\":");
                check(sr == ToolCallFloodGuard::StopReason::None,
                      "P2-1: malformed unterminated args does not stop immediately");
                // Resync at next [TOOL_CALLS] — the broken call is counted with raw args.
                sr = g.observe("[TOOL_CALLS]web_search[ARGS]{\"q\":\"a\"}");
                check(sr == ToolCallFloodGuard::StopReason::None && g.total_calls == 2,
                      "P2-1: resync at next [TOOL_CALLS] counts broken call + new call");
                // 2 more identical web_search calls -> should hit Identical at 3rd identical.
                sr = g.observe("[TOOL_CALLS]web_search[ARGS]{\"q\":\"a\"}");
                check(sr == ToolCallFloodGuard::StopReason::None && g.total_calls == 3,
                      "P2-1: 2nd identical web_search counted");
                sr = g.observe("[TOOL_CALLS]web_search[ARGS]{\"q\":\"a\"}");
                check(sr == ToolCallFloodGuard::StopReason::Identical,
                      "P2-1: malformed 1st call + 3 identical calls STILL stops at Identical");
            }

            // P2-2: host sampler applies penalties BEFORE -1e30f hard ban.
            {
                constexpr int V = 1300;
                const int32_t kBanTok = 100;
                const int32_t kBestTok = 260;
                const int32_t kEos = 2;
                std::vector<float> logits(V, 0.0f);
                logits[kBanTok] = 50.0f;   // high logit, would win without ban
                logits[kBestTok] = 40.0f;
                NemoChonkGenParams gp;
                gp.temperature = 0.0f;
                gp.repetition_penalty = 2.0f;  // would halve kBanTok's logit to 25
                gp.logit_bias[kBanTok] = -1e30f;  // hard ban
                uint64_t rng = 42;
                std::vector<int64_t> hist = {kBanTok};  // kBanTok seen once -> rep penalty applies
                const int32_t picked = sample_logits_host(
                    logits.data(), V, gp, hist, rng, -1, -1, nullptr, false, kEos);
                // With penalties FIRST: kBanTok 50/2=25, then hard-ban sets it to -1e30.
                // kBestTok (40) wins. If bias were applied FIRST then penalties, the
                // rep penalty could divide -1e30 and potentially lift the ban.
                check(picked == kBestTok,
                      "P2-2: host sampler applies penalties BEFORE -1e30f hard ban (ban holds)");
            }

            // P2-4: bare [TOOL_CALLS]ping</s> on clean EOS parses as valid zero-arg call.
            {
                std::string r, c;
                nlohmann::json calls_j;
                Mistral5StreamParser::parse_response(
                    "[TOOL_CALLS]ping</s>", r, c, calls_j, "call_");
                check(calls_j.is_array() && calls_j.size() == 1 &&
                          calls_j[0]["function"]["name"] == "ping" &&
                          calls_j[0]["function"]["arguments"] == "{}",
                      "P2-4: bare [TOOL_CALLS]ping</s> on clean EOS parses as valid zero-arg call");
            }

            // P2-4 negative: bare [TOOL_CALLS]ping WITHOUT </s> at EOF is still dropped.
            {
                std::string r, c;
                nlohmann::json calls_j;
                Mistral5StreamParser::parse_response(
                    "[TOOL_CALLS]ping", r, c, calls_j, "call_");
                check(calls_j.is_array() && calls_j.size() == 0,
                      "P2-4 NEG: bare [TOOL_CALLS]ping without </s> at EOF is dropped (truncated tail)");
            }

            // P2-5: no prompt_echo_warn inside an active tool call.
            {
                std::vector<int64_t> prompt(1800);
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 100000 + static_cast<int64_t>(i);
                const std::vector<size_t> bounds = {0, 299, 300, 1799};
                PersistentContentLoopGuard g;
                g.allow_tool_call_latch = true;
                g.seed_prompt_echo(prompt.data(), prompt.size(), bounds, 301, 1799,
                                   "Answer the question.");
                // Enter a tool call, then emit prompt tokens inside it — must NOT warn.
                g.observe(34, "[TOOL_CALLS]");  // tool_calls_id opens tool-call latch
                for (int i = 0; i < 300; ++i) g.observe(prompt[500 + static_cast<size_t>(i)], "tok ");
                check(!g.prompt_echo_warn(),
                      "P2-5: no prompt_echo_warn inside an active tool call");
            }
        }
    }
}

// ============================================================================
// W5-PersistV3: cue-free persistent mode + think-exit tracker (CPU-only)
// ============================================================================
void test_w5_persist_v3_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== W5-PersistV3 (cue-free persist + think-exit tracker) ===\n");

    // (a) Settings registry validation: NEFON_PERSIST_V3 & NEFON_PERSIST_EXIT_LAMBDA
    {
        const auto rep_n = hf::settings::validate({
            "NEFON_PERSIST_V3=1",
            "NEFON_PERSIST_EXIT_LAMBDA=0.5",
        });
        check(rep_n.ok() && rep_n.warnings.empty() && rep_n.unknown.empty(),
              "W5-V3: NEFON_PERSIST_V3 & NEFON_PERSIST_EXIT_LAMBDA registered (NEFON_*)");

        const auto rep_m = hf::settings::validate({
            "MEGASLOT_PERSIST_V3=1",
            "MEGASLOT_PERSIST_EXIT_LAMBDA=0.5",
        });
        check(rep_m.ok() && rep_m.warnings.empty() && rep_m.unknown.empty(),
              "W5-V3: MEGASLOT_PERSIST_V3 & MEGASLOT_PERSIST_EXIT_LAMBDA registered (MEGASLOT_*)");

        // Out-of-range lambda must produce a warning/error.
        const auto rep_bad = hf::settings::validate({
            "NEFON_PERSIST_EXIT_LAMBDA=2.0",
        });
        check(!rep_bad.ok() || !rep_bad.warnings.empty(),
              "W5-V3: NEFON_PERSIST_EXIT_LAMBDA=2.0 (out of [0,1]) rejected");
    }

    // (b) cues_suppressed: zero cue injections across 50 rounds; deadline & loop guard stay active.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.cues_suppressed = true;  // W5-PersistV3: set when persist_v3 on / max_nudges==0 / override==0
        ctrl.max_continuous_nudges = 6;
        ctrl.max_checks = 8;
        ctrl.max_tool_nudges = 3;
        ctrl.has_active_tools = false;
        ctrl.think_close_id = 35;
        ctrl.timeout_s = 60.0;
        ctrl.anti_loop_enabled = true;
        ctrl.content_anti_loop_enabled = true;
        ctrl.cue_ids = {100, 101, 102};  // would normally inject

        check(ctrl.effective_max_checks() == 0,
              "W5-V3: cues_suppressed -> effective_max_checks()==0 (zero cues)");

        // should_intercept must NEVER fire when cues_suppressed.
        int intercept_count = 0;
        for (int round = 0; round < 50; ++round) {
            if (ctrl.should_intercept(/*in_think=*/true, /*candidate_tok=*/35,
                                      /*remaining_output_budget=*/4096)) {
                ++intercept_count;
            }
        }
        check(intercept_count == 0,
              "W5-V3: 0 cue injections across 50 rounds with cues_suppressed");

        // Deadline still active: should_force_close_mid_think fires on deadline.
        ctrl.start_clock(std::chrono::steady_clock::now() - std::chrono::seconds(120));
        check(ctrl.should_force_close_mid_think(/*in_think=*/true),
              "W5-V3: deadline still active with cues_suppressed (should_force_close_mid_think fires)");

        // effective_max_checks with cues_suppressed=false but max_tool_nudges==0 (non-tool turn)
        // must still use max_continuous_nudges (line 3812 fix).
        PersistentVerifyController ctrl2;
        ctrl2.continuous = true;
        ctrl2.cues_suppressed = false;
        ctrl2.max_continuous_nudges = 6;
        ctrl2.max_checks = 8;
        ctrl2.max_tool_nudges = 0;  // zero tool nudges, but NOT cues_suppressed
        ctrl2.has_active_tools = false;  // non-tool turn
        check(ctrl2.effective_max_checks() == 6,
              "W5-V3: max_tool_nudges==0 on non-tool turn still uses max_continuous_nudges (line 3812 fix)");

        // Same but has_active_tools=true -> capped to 0 by effective_tool_nudge_cap.
        PersistentVerifyController ctrl3;
        ctrl3.continuous = true;
        ctrl3.cues_suppressed = false;
        ctrl3.max_continuous_nudges = 6;
        ctrl3.max_checks = 8;
        ctrl3.max_tool_nudges = 0;
        ctrl3.has_active_tools = true;
        check(ctrl3.effective_max_checks() == 0,
              "W5-V3: max_tool_nudges==0 on tool turn caps effective_max_checks to 0");
    }

    // (c) PersistV3ThinkExitTracker: shadow (lambda=0) never triggers; active triggers once.
    {
        // Shadow mode: lambda=0.0 -> NEVER triggers, even with ideal conditions.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/true, /*lambda=*/0.0f, /*round=*/0, /*locked=*/false);
            tr.set_in_think(true);
            for (int i = 0; i < 64; ++i) {
                tr.observe_think_token();
                tr.observe_entropy(3.0f);  // high entropy
                tr.observe_think_piece("word ");
            }
            tr.observe_think_piece("\n\n");  // paragraph boundary
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(!tr.should_force_think_close(),
                  "W5-V3: shadow mode (lambda=0.0) NEVER triggers should_force_think_close");
            check(tr.think_tokens == 64 && tr.at_paragraph_boundary,
                  "W5-V3: shadow mode still collects telemetry (think_tokens, paragraph boundary)");
        }

        // Active mode: lambda=0.5, all conditions met -> triggers exactly once.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/true, /*lambda=*/0.5f, /*round=*/0, /*locked=*/false);
            tr.set_in_think(true);
            for (int i = 0; i < 64; ++i) {
                tr.observe_think_token();
                tr.observe_entropy(3.0f);
                tr.observe_draft_accept(false);  // low accept rate -> high exit score
                tr.observe_think_piece("word ");
            }
            tr.observe_think_piece("\n\n");
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(tr.should_force_think_close(),
                  "W5-V3: active mode (lambda=0.5) triggers at paragraph boundary with high score");
            tr.mark_triggered();
            check(!tr.should_force_think_close(),
                  "W5-V3: active mode triggers only ONCE (triggered_once latch)");
        }

        // Blocked on round>0.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/true, /*lambda=*/0.5f, /*round=*/1, /*locked=*/false);
            tr.set_in_think(true);
            for (int i = 0; i < 64; ++i) { tr.observe_think_token(); tr.observe_entropy(3.0f); }
            tr.observe_think_piece("\n\n");
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(!tr.should_force_think_close(),
                  "W5-V3: blocked on persist_round>0");
        }

        // Blocked on difficulty_locked.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/true, /*lambda=*/0.5f, /*round=*/0, /*locked=*/true);
            tr.set_in_think(true);
            for (int i = 0; i < 64; ++i) { tr.observe_think_token(); tr.observe_entropy(3.0f); }
            tr.observe_think_piece("\n\n");
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(!tr.should_force_think_close(),
                  "W5-V3: blocked on persist_difficulty_locked");
        }

        // Blocked on <32 think tokens.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/true, /*lambda=*/0.5f, /*round=*/0, /*locked=*/false);
            tr.set_in_think(true);
            for (int i = 0; i < 16; ++i) { tr.observe_think_token(); tr.observe_entropy(3.0f); }
            tr.observe_think_piece("\n\n");
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(!tr.should_force_think_close(),
                  "W5-V3: blocked on think_tokens < 32");
        }

        // Blocked when persist_v3 not enabled.
        {
            PersistV3ThinkExitTracker tr;
            tr.configure(/*enabled=*/false, /*lambda=*/0.5f, /*round=*/0, /*locked=*/false);
            tr.set_in_think(true);
            for (int i = 0; i < 64; ++i) { tr.observe_think_token(); tr.observe_entropy(3.0f); }
            tr.observe_think_piece("\n\n");
            tr.set_p_think_close(0.99f);
            tr.update_exit_score();
            check(!tr.should_force_think_close(),
                  "W5-V3: blocked when persist_v3_enabled=false");
        }
    }

    // (d) NemoChonkGenParams / NemoChonkGenResult W5 fields have correct defaults.
    {
        NemoChonkGenParams p;
        check(p.persist_v3 == false && p.persist_exit_lambda == 0.0f &&
              p.persist_round == 0 && p.persist_difficulty_locked == false &&
              p.persist_tool_nudges_override == -1,
              "W5-V3: NemoChonkGenParams W5 fields have correct defaults");

        NemoChonkGenResult r;
        check(r.think_exit_score == 0.0f && r.think_exit_triggered == false &&
              r.think_entropy_32 == 0.0f && r.draft_accept_rate == 0.0f &&
              r.think_tokens == 0 &&
              r.think_brake_margin == -1.0f && r.think_brake_ema_margin == -1.0f &&
              r.think_brake_ready == false && r.mtp_anomaly_state == 0,
              "W5-V3: NemoChonkGenResult W5+W7B fields have correct defaults");
    }

    // (e) W7B: Paket #6 Lean-4 safety invariants + ThinkBrakeMonitor shadow telemetry.
    {
        // (1) Hard Loop-Guard Veto blocks early exit even when score > lambda and p_close is high.
        PersistV3ThinkExitTracker tr_veto;
        tr_veto.configure(/*enabled=*/true, /*lambda=*/0.5f, /*round=*/0, /*locked=*/false);
        tr_veto.set_in_think(true);
        for (int i = 0; i < 64; ++i) {
            tr_veto.observe_think_token();
            tr_veto.observe_entropy(3.0f);
            tr_veto.observe_draft_accept(false);
        }
        tr_veto.observe_think_piece("\n\n");
        tr_veto.set_p_think_close(0.99f);
        tr_veto.update_exit_score();
        check(tr_veto.think_exit_score > 0.5f,
              "W7B: setup score > lambda before loop veto");
        tr_veto.set_loop_veto(true);
        check(!tr_veto.should_force_think_close(),
              "W7B: hard Loop-Guard Veto blocks early exit even when score > lambda");
        tr_veto.set_loop_veto(false);
        check(tr_veto.should_force_think_close(),
              "W7B: clearing Loop-Guard Veto restores eligibility when other invariants hold");

        // (2) Hard p_close >= 0.04f floor blocks p_close=0.001 and allows p_close=0.05.
        PersistV3ThinkExitTracker tr_floor;
        tr_floor.configure(/*enabled=*/true, /*lambda=*/0.2f, /*round=*/0, /*locked=*/false);
        tr_floor.set_in_think(true);
        for (int i = 0; i < 64; ++i) {
            tr_floor.observe_think_token();
            tr_floor.observe_entropy(3.0f);
            tr_floor.observe_draft_accept(false);
        }
        tr_floor.observe_think_piece("\n\n");
        tr_floor.set_p_think_close(0.001f);
        tr_floor.update_exit_score();
        check(tr_floor.think_exit_score >= 0.2f && !tr_floor.should_force_think_close(),
              "W7B: p_close=0.001 (< 0.04 floor) blocks early exit");
        tr_floor.set_p_think_close(0.05f);
        tr_floor.update_exit_score();
        check(tr_floor.should_force_think_close(),
              "W7B: p_close=0.05 (>= 0.04 floor) allows early exit");

        // (3) ThinkBrakeMonitor shadow telemetry produces finite margin and ema_margin.
        nefon::nemochonk::persist::ThinkBrakeMonitor tb;
        const auto d1 = tb.observe(5.0, 4.7);
        const auto d2 = tb.observe(4.2, 4.0);
        const auto snap = tb.snapshot();
        check(snap.has_observation &&
              std::isfinite(d1.margin) && std::isfinite(d1.ema_margin) &&
              std::isfinite(d2.margin) && std::isfinite(d2.ema_margin) &&
              std::isfinite(snap.last_margin) && std::isfinite(snap.ema_margin) &&
              !d2.should_exit && d2.shadow_only,
              "W7B: ThinkBrakeMonitor shadow telemetry populates finite margin & ema_margin without exiting");
    }
}

// ============================================================================
// W5B: Live :4481 bug fixes — InlineOrdinal loop guard + unclosed [THINK] + [TOOL_CALLS]
// ============================================================================
void test_w5b_live_bugfixes_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== W5B Live :4481 Bug Fixes (InlineOrdinal + Unclosed [THINK]+[TOOL_CALLS]) ===\n");

    auto fake_id = [](const std::string& s) -> int64_t {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return static_cast<int64_t>((h % 100000ULL) + 1000ULL);
    };

    // (1) InlineOrdinal positive: 189 Ar (argon), 190 Cu (copper), ..., 199 Cu (copper)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        auto feed_tok = [&](const std::string& piece) {
            g.observe(fake_id(piece), piece);
        };
        feed_tok("189");
        feed_tok(" Ar");
        feed_tok(" (");
        feed_tok("argon");
        feed_tok("), ");
        for (int n = 190; n <= 199; ++n) {
            feed_tok(std::to_string(n));
            feed_tok(" Cu");
            feed_tok(" (");
            feed_tok("copper");
            feed_tok("), ");
        }
        const bool hit = g.check("");
        check(hit && g.last_trigger == ContentLoopTrigger::InlineOrdinal &&
                  std::strcmp(content_loop_trigger_reason(g.last_trigger), "content_loop:inline_ordinal") == 0,
              "W5B: InlineOrdinal catches '189 Ar (argon), 190 Cu (copper), ... 199 Cu (copper)'");
    }

    // (1a) InlineOrdinal dual-varying positive: '107 Element 107\n108 Element 108\n...116 Element 116'
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        auto feed_tok = [&](const std::string& piece) {
            g.observe(fake_id(piece), piece);
        };
        for (int n = 107; n <= 116; ++n) {
            const std::string num = std::to_string(n);
            feed_tok(num);
            feed_tok(" Element ");
            feed_tok(num);
            feed_tok("\n");
        }
        const bool hit = g.check("");
        check(hit && g.last_trigger == ContentLoopTrigger::InlineOrdinal &&
                  std::strcmp(content_loop_trigger_reason(g.last_trigger), "content_loop:inline_ordinal") == 0,
              "W5B: InlineOrdinal catches dual-varying '107 Element 107\\n...116 Element 116'");
    }

    // (1b) InlineOrdinal default-off in content phase (preserves PR3 & Audit2b P1 negative controls)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        for (int n = 190; n <= 199; ++n) {
            const std::string num = std::to_string(n);
            g.observe(fake_id(num), num);
            g.observe(fake_id(" Cu"), " Cu");
            g.observe(fake_id(" ("), " (");
            g.observe(fake_id("copper"), "copper");
            g.observe(fake_id("), "), "), ");
        }
        check(!g.check(""),
              "W5B NEG: default content guard (inline_ordinal_enabled=false) does not trigger InlineOrdinal");
    }

    // (2a) InlineOrdinal negative: distinct chemical elements 1 H (hydrogen) .. 20 Ca (calcium)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        auto feed_tok = [&](const std::string& piece) {
            g.observe(fake_id(piece), piece);
        };
        const char* elems[][2] = {
            {"H", "hydrogen"}, {"He", "helium"}, {"Li", "lithium"}, {"Be", "beryllium"},
            {"B", "boron"}, {"C", "carbon"}, {"N", "nitrogen"}, {"O", "oxygen"},
            {"F", "fluorine"}, {"Ne", "neon"}, {"Na", "sodium"}, {"Mg", "magnesium"},
            {"Al", "aluminum"}, {"Si", "silicon"}, {"P", "phosphorus"}, {"S", "sulfur"},
            {"Cl", "chlorine"}, {"Ar", "argon"}, {"K", "potassium"}, {"Ca", "calcium"},
        };
        for (int i = 0; i < 20; ++i) {
            feed_tok(std::to_string(i + 1));
            feed_tok(std::string(" ") + elems[i][0]);
            feed_tok(" (");
            feed_tok(elems[i][1]);
            feed_tok("), ");
        }
        check(!g.check(""),
              "W5B NEG: distinct chemical elements 1..20 do not trigger InlineOrdinal");
    }

    // (2b) InlineOrdinal negative: pure numeric list 1, 2, 3, ..., 12
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        for (int i = 1; i <= 12; ++i) {
            const std::string num = std::to_string(i);
            g.observe(fake_id(num), num);
            g.observe(fake_id(", "), ", ");
        }
        check(!g.check(""),
              "W5B NEG: pure numeric list 1..12 does not trigger InlineOrdinal");
    }

    // (2c) InlineOrdinal negative: incrementing lines inside a Markdown code fence
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.observe(fake_id("```\n"), "```\n");
        for (int i = 1; i <= 12; ++i) {
            const std::string num = std::to_string(i);
            g.observe(fake_id(num), num);
            g.observe(fake_id(" item"), " item");
            g.observe(fake_id("\n"), "\n");
        }
        g.observe(fake_id("```\n"), "```\n");
        check(!g.check(""),
              "W5B NEG: incrementing lines inside Markdown code fence do not trigger InlineOrdinal");
    }

    // (2d) InlineOrdinal negative: Markdown table rows
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        for (int i = 1; i <= 12; ++i) {
            const std::string num = std::to_string(i);
            g.observe(fake_id("| "), "| ");
            g.observe(fake_id(num), num);
            g.observe(fake_id(" | "), " | ");
            g.observe(fake_id("Cu"), "Cu");
            g.observe(fake_id(" ("), " (");
            g.observe(fake_id("copper"), "copper");
            g.observe(fake_id(") |\n"), ") |\n");
        }
        check(!g.check(""),
              "W5B NEG: Markdown table rows do not trigger InlineOrdinal");
    }

    // (3a) Non-stream unclosed [THINK] + [TOOL_CALLS]
    {
        std::string r, c;
        nlohmann::json calls_j;
        Mistral5StreamParser::parse_response(
            "[THINK]#### Kurze Erklärung\n[TOOL_CALLS]python_exec[ARGS]{\"code\":\"os.umask(0o027)\"}</s>",
            r, c, calls_j, "call_");
        check(calls_j.is_array() && calls_j.size() == 1 &&
                  calls_j[0]["function"]["name"] == "python_exec" &&
                  r == "#### Kurze Erklärung" &&
                  c.empty(),
              "W5B: non-stream parse_response splits unclosed [THINK] at [TOOL_CALLS]");
    }

    // (3b) Streaming unclosed [THINK] + [TOOL_CALLS] across 1..3 char chunk boundaries
    {
        const std::string raw =
            "[THINK]#### Kurze Erklärung\n[TOOL_CALLS]python_exec[ARGS]{\"code\":\"os.umask(0o027)\"}";
        bool all_ok = true;
        for (size_t step = 1; step <= 3; ++step) {
            Mistral5StreamParser sp(false);
            std::string r_acc, c_acc;
            for (size_t i = 0; i < raw.size(); i += step) {
                auto [r, c] = sp.feed(std::string_view(raw).substr(i, std::min(step, raw.size() - i)));
                r_acc += r;
                c_acc += c;
            }
            auto [rf, cf] = sp.finish();
            r_acc += rf;
            c_acc += cf;
            const std::string expected_prefix = "[TOOL_CALLS]python_exec[ARGS]";
            if (r_acc.find("#### Kurze Erklärung") == std::string::npos ||
                r_acc.find("[TOOL_CALLS]") != std::string::npos ||
                c_acc.compare(0, expected_prefix.size(), expected_prefix) != 0) {
                all_ok = false;
            }
        }
        check(all_ok,
              "W5B: streaming Mistral5StreamParser splits unclosed [THINK] cleanly at [TOOL_CALLS] for 1..3 char chunks");
    }

    // (3c) Normal unclosed [THINK] WITHOUT [TOOL_CALLS] stays 100% in reasoning
    {
        std::string r, c;
        nlohmann::json calls_j;
        Mistral5StreamParser::parse_response(
            "[THINK]truncated thinking without any tool calls",
            r, c, calls_j, "call_");
        check(r == "truncated thinking without any tool calls" &&
                  c.empty() &&
                  calls_j.is_array() && calls_j.empty(),
              "W5B NEG: normal unclosed [THINK] without [TOOL_CALLS] stays 100% in reasoning");
    }
}

// ============================================================================
// W5C: Fast exact short-period [THINK] loop detector (live :4481 latency fix)
// ============================================================================
void test_w5c_fast_short_period_think_loop_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== W5C Fast Short-Period [THINK] Loop Detector ===\n");

    auto fake_id = [](const std::string& s) -> int64_t {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return static_cast<int64_t>((h % 100000ULL) + 1000ULL);
    };

    const std::vector<std::string> loop_cycle = {
        "\"", "Stimm", "ungs", "analyse", "\", ", "\"", "Emotions", "analyse", "\", "
    }; // P = 9 (also test P = 8 below via combined quote)

    const char* german_words[] = {
        "Zuerst", " analysiere", " ich", " die", " Aufgabe", " des", " Nutzers",
        " sorgfältig", " und", " prüfe", " alle", " genannten", " Anforderungen",
        " im", " Kontext", " der", " vorgegebenen", " Struktur", ".", " Dabei",
        " fällt", " auf", ",", " dass", " mehrere", " Aspekte", " wichtig", " sind",
        ":", " Klarheit", ",", " Präzision", ",", " Tonfall", ",", " Lesbarkeit",
        " sowie", " eine", " nachvollziehbare", " Gliederung", " ohne", " unnötige",
        " Wiederholungen", ".", " Anschließend", " formuliere", " ich", " den",
        " Entwurf", " so", " um", ",", " dass", " jede", " Zielgruppe", " sofort",
        " versteht", ",", " welches", " Ergebnis", " erwartet", " wird", ".", " Zum",
        " Schluss", " kontrolliere", " ich", " Grammatik", ",", " Stil", " und",
        " Vollständigkeit", " anhand", " eines", " konkreten", " Beispiels", " aus",
        " dem", " Alltag", ".", " Wenn", " einzelne", " Begriffe", " mehrdeutig",
        " erscheinen", ",", " ergänze", " ich", " kurze", " Erläuterungen", " oder",
        " trenne", " die", " Gedanken", " sauber", " in", " eigene", " Absätze",
        "."
    };
    const size_t n_words = sizeof(german_words) / sizeof(german_words[0]);
    auto german_tok_at = [&](int i) -> std::string {
        // Vary sentence endings and word ordering across cycles so text is genuinely non-repeating.
        const int cycle = i / static_cast<int>(n_words);
        const int idx = (i + cycle * 7) % static_cast<int>(n_words);
        return (cycle % 2 == 0) ? std::string(german_words[idx])
                                : (std::string(german_words[idx]) + (idx % 5 == 0 ? "," : ""));
    };

    // (1a) Positive: 200 clean German reasoning tokens followed by
    //      "Stimmungsanalyse", "Emotionsanalyse", ... (P=8, expected trigger <= 80 loop tokens)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;

        std::string tail;
        for (int i = 0; i < 200; ++i) {
            const std::string p = german_tok_at(i);
            g.observe(fake_id(p), p);
            tail += p;
            if (tail.size() > 2048) tail.erase(0, tail.size() - 2048);
            if (g.due_for_check()) {
                g.mark_checked();
                check(!g.check(tail), "W5C: clean German reasoning prefix does not trigger");
            }
        }

        const std::vector<std::string> cycle_p8 = {
            "\"St", "imm", "ungs", "analyse", "\", \"", "Emotions", "analyse", "\", "
        };
        int triggered_at_loop_tok = -1;
        for (int t = 0; t < 200; ++t) {
            const std::string& p = cycle_p8[static_cast<size_t>(t) % cycle_p8.size()];
            g.observe(fake_id(p), p);
            tail += p;
            if (tail.size() > 2048) tail.erase(0, tail.size() - 2048);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check(tail)) {
                    triggered_at_loop_tok = t + 1;
                    break;
                }
            }
        }
        std::printf("  [W5C info] P=8 \"Stimmungsanalyse\", \"Emotionsanalyse\", triggered at %d loop tokens (total=%lld)\n",
                    triggered_at_loop_tok, static_cast<long long>(g.tokens_seen));
        check(triggered_at_loop_tok > 0 && triggered_at_loop_tok <= 80 &&
                  g.last_trigger == ContentLoopTrigger::Exact,
              "W5C: fast_short_loop catches 'Stimmungsanalyse', 'Emotionsanalyse' (P=8) in <= 80 loop tokens");
    }

    // (1b) Positive: 200 clean tokens + P=9 variant also triggers in <= 80 loop tokens
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        for (int i = 0; i < 200; ++i) {
            const std::string p = german_tok_at(i);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) g.mark_checked();
        }
        int triggered_at = -1;
        for (int t = 0; t < 200; ++t) {
            const std::string& p = loop_cycle[static_cast<size_t>(t) % loop_cycle.size()];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) {
                    triggered_at = t + 1;
                    break;
                }
            }
        }
        std::printf("  [W5C info] P=9 variant triggered at %d loop tokens\n", triggered_at);
        check(triggered_at > 0 && triggered_at <= 80 &&
                  g.last_trigger == ContentLoopTrigger::Exact,
              "W5C: fast_short_loop catches 'Stimmungsanalyse', 'Emotionsanalyse' (P=9) in <= 80 loop tokens");
    }

    // (2a) Negative: default content guard (fast_short_loop_enabled=false) does NOT trigger at 48 loop tokens
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        const std::vector<std::string> cycle_p8 = {
            "\"St", "imm", "ungs", "analyse", "\", \"", "Emotions", "analyse", "\", "
        };
        for (int i = 0; i < 200; ++i) {
            const std::string p = german_tok_at(i);
            g.observe(fake_id(p), p);
        }
        bool hit_48 = false;
        for (int t = 0; t < 48; ++t) {
            const std::string& p = cycle_p8[static_cast<size_t>(t) % cycle_p8.size()];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit_48 = true;
            }
        }
        check(!hit_48 && !g.check(""),
              "W5C NEG: default content guard (fast_short_loop_enabled=false) does not trigger at 48 loop tokens");
    }

    // (2b) Negative: repeated punctuation/newlines/formatting (lexical density < 300‰)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        const std::vector<std::string> dash_cycle = {"---", "\n"};
        for (int t = 0; t < 120; ++t) {
            const std::string& p = dash_cycle[static_cast<size_t>(t) % dash_cycle.size()];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        const std::vector<std::string> ws_cycle = {"    ", "\n"};
        g.reset();
        for (int t = 0; t < 120; ++t) {
            const std::string& p = ws_cycle[static_cast<size_t>(t) % ws_cycle.size()];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5C NEG: repeated punctuation/dashes/whitespace/newlines do not trigger fast_short_loop");
    }

    // (2c) Negative: repeated tokens inside a Markdown code fence do NOT trigger
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        g.observe(fake_id("```\n"), "```\n");
        const std::vector<std::string> cycle_p8 = {
            "\"St", "imm", "ungs", "analyse", "\", \"", "Emotions", "analyse", "\", "
        };
        bool hit = false;
        for (int t = 0; t < 120; ++t) {
            const std::string& p = cycle_p8[static_cast<size_t>(t) % cycle_p8.size()];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5C NEG: repeated tokens inside Markdown code fence do not trigger fast_short_loop");
    }

    // (2d) Negative: normal non-repeating reasoning text (500 tokens) does NOT trigger
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        for (int i = 0; i < 500; ++i) {
            const std::string p = german_tok_at(i);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5C NEG: normal non-repeating reasoning text (500 tokens) does not trigger fast_short_loop");
    }
}

// ============================================================================
// W5D: [THINK] loop shield (digit-cycle, P=49..128 exact, 16-gram paraphrased)
// ============================================================================
void test_w5d_think_loop_shield_cpu() {
    using namespace hf::nemochonk;
    std::printf("\n=== W5D [THINK] Loop Shield (Digit / Medium-Period / 16-Gram) ===\n");

    auto fake_id = [](const std::string& s) -> int64_t {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return static_cast<int64_t>((h % 1000000ULL) + 2000ULL);
    };

    auto unique_tok = [](int idx) -> std::string {
        return "wort" + std::string(1, static_cast<char>('a' + (idx % 26))) +
               std::string(1, static_cast<char>('a' + ((idx / 26) % 26))) +
               std::string(1, static_cast<char>('a' + ((idx / 676) % 26)));
    };

    // Positive 1a: Digit-cycle ("81" single-token) after 50 clean tokens -> triggers cleanly within 136 loop tokens
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;

        for (int i = 0; i < 50; ++i) {
            const std::string p = " " + unique_tok(i);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                check(!g.check(""), "W5D POS1a: clean prefix does not trigger");
            }
        }
        int triggered_at = -1;
        for (int t = 0; t < 136; ++t) {
            g.observe(fake_id("81"), "81");
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) {
                    triggered_at = t + 1;
                    break;
                }
            }
        }
        std::printf("  [W5D info] Digit-cycle \"81\" (P=1) triggered at %d loop tokens (total=%lld)\n",
                    triggered_at, static_cast<long long>(g.tokens_seen));
        check(triggered_at >= 128 && triggered_at <= 136 &&
                  g.last_trigger == ContentLoopTrigger::Exact,
              "W5D POS1a: digit-cycle '81' (P=1) triggers in [128, 136] loop tokens");
    }

    // Positive 1b: Digit-cycle ("8","1" two-token) after 50 clean tokens -> triggers cleanly within 136 loop tokens
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;

        for (int i = 0; i < 50; ++i) {
            const std::string p = " " + unique_tok(i);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) g.mark_checked();
        }
        int triggered_at = -1;
        const char* digits[2] = {"8", "1"};
        for (int t = 0; t < 136; ++t) {
            const std::string p = digits[t % 2];
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) {
                    triggered_at = t + 1;
                    break;
                }
            }
        }
        std::printf("  [W5D info] Digit-cycle \"8\",\"1\" (P=2) triggered at %d loop tokens (total=%lld)\n",
                    triggered_at, static_cast<long long>(g.tokens_seen));
        check(triggered_at >= 128 && triggered_at <= 136 &&
                  g.last_trigger == ContentLoopTrigger::Exact,
              "W5D POS1b: digit-cycle '8','1' (P=2) triggers in [128, 136] loop tokens");
    }

    // Positive 2: P=90 distinct lexical tokens repeated 4 times -> triggers on cycle 4
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;

        std::vector<std::string> cyc90;
        cyc90.reserve(90);
        for (int i = 0; i < 90; ++i) {
            cyc90.push_back(" " + unique_tok(i + 100));
        }

        int triggered_at = -1;
        for (int rep = 0; rep < 4 && triggered_at < 0; ++rep) {
            for (int i = 0; i < 90; ++i) {
                const std::string& p = cyc90[static_cast<size_t>(i)];
                g.observe(fake_id(p), p);
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) {
                        triggered_at = rep * 90 + i + 1;
                        break;
                    }
                }
            }
        }
        std::printf("  [W5D info] P=90 exact loop triggered at %d tokens (cycle %d)\n",
                    triggered_at, triggered_at > 0 ? ((triggered_at - 1) / 90 + 1) : -1);
        check(triggered_at > 270 && triggered_at <= 360 &&
                  g.last_trigger == ContentLoopTrigger::Exact,
              "W5D POS2: P=90 exact lexical loop triggers on cycle 4");
    }

    // Positive 3: Paraphrased seq=208 16-gram loop (5 paragraphs sharing 18-token clause,
    // unique trailing words per paragraph -> exact-period fails, 16-gram triggers at paragraph 5)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;

        const std::vector<std::string> shared_clause = {
            "####", " socket", "\n", "AF", "_", "INET", " mit", " INADDR", "_",
            "ANY", " binden", " und", " dann", " listen", " auf", " Port",
            " aufrufen", "."
        };
        const std::vector<std::vector<std::string>> suffixes = {
            {" Danach", " folgt", " bind", " ohne", " Fehler", " hier", " sofort", "\n"},
            {" Anschliessend", " testen", " wir", " erneut", " das", " Signal", " Verhalten", " lokal", "\n"},
            {" Sonst", " entsteht", " vielleicht", " ein", " Timeout", " beim", " Client", " Zugriff", " heute", "\n"},
            {" Pruefe", " bitte", " parallel", " Firewall", " Regeln", " im", " Netzwerk", "\n"},
            {" Abschliessend", " dokumentieren", " wir", " die", " Antwort", " fuer", " den", " Benutzer", " klar", "\n"},
        };

        int triggered_para = -1;
        int triggered_tok = -1;
        bool exact_ever_hit = false;
        for (int para = 0; para < 5 && triggered_para < 0; ++para) {
            std::vector<std::string> toks = shared_clause;
            toks.insert(toks.end(), suffixes[static_cast<size_t>(para)].begin(),
                        suffixes[static_cast<size_t>(para)].end());
            for (const auto& p : toks) {
                g.observe(fake_id(p), p);
                if (g.check_fast_short_period_loop()) exact_ever_hit = true;
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) {
                        triggered_para = para + 1;
                        triggered_tok = static_cast<int>(g.tokens_seen);
                        break;
                    }
                }
            }
        }
        std::printf("  [W5D info] Paraphrased 16-gram triggered at paragraph %d (tok=%d, exact_hit=%d)\n",
                    triggered_para, triggered_tok, exact_ever_hit ? 1 : 0);
        check(!exact_ever_hit,
              "W5D POS3: exact-period detector does NOT trigger on paraphrased seq=208 paragraphs");
        check(triggered_para == 5 && g.last_trigger == ContentLoopTrigger::Exact,
              "W5D POS3: 16-gram guard triggers at paragraph 5");
    }

    // Negative 1: Normal 10-digit number and 20 digits of pi -> false
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        const std::vector<std::string> pi_toks = {
            "3", ".", "141592653589793", " ", "oder", " ", "3", ".",
            "1", "4", "1", "5", "9", "2", "6", "5", "3", "5", "8", "9",
            "7", "9", "3", "2", "3", "8", "4", "6"
        };
        for (const auto& p : pi_toks) {
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG1: normal 10-digit number / 20 digits of pi do not trigger");
    }

    // Negative 2: fast_short_loop_enabled = false (content phase) unaffected
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        bool hit = false;
        for (int t = 0; t < 64; ++t) {
            g.observe(fake_id("81"), "81");
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        const std::vector<std::string> shared_clause = {
            "####", " socket", "\n", "AF", "_", "INET", " mit", " INADDR", "_",
            "ANY", " binden", " und", " dann", " listen", " auf", " Port",
            " aufrufen", "."
        };
        g.reset();
        for (int para = 0; para < 5; ++para) {
            for (const auto& p : shared_clause) {
                g.observe(fake_id(p), p);
            }
            const std::string uniq = " " + unique_tok(para + 500);
            g.observe(fake_id(uniq), uniq);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG2: content phase (fast_short_loop_enabled=false) unaffected by W5D guards");
    }

    // Negative 3: Code fence containing repeated digits or repeated 16-grams -> false
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        g.observe(fake_id("```\n"), "```\n");
        for (int t = 0; t < 64; ++t) {
            g.observe(fake_id("81"), "81");
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        const std::vector<std::string> shared_clause = {
            "####", " socket", "\n", "AF", "_", "INET", " mit", " INADDR", "_",
            "ANY", " binden", " und", " dann", " listen", " auf", " Port",
            " aufrufen", "."
        };
        for (int para = 0; para < 6; ++para) {
            for (const auto& p : shared_clause) {
                g.observe(fake_id(p), p);
            }
            const std::string uniq = " " + unique_tok(para + 900);
            g.observe(fake_id(uniq), uniq);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG3: repeated digits and 16-grams inside code fence do not trigger");
    }

    // Negative 4: 1,000 tokens of varied reasoning mentioning a 4-token phrase 20 times -> false
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        const char* phrase4[4] = {" the", " TCP", " port", " check"};
        int emitted = 0;
        int mentions = 0;
        for (int seg = 0; emitted < 1000; ++seg) {
            for (int w = 0; w < 46 && emitted < 1000; ++w) {
                const std::string p = " " + unique_tok(seg * 60 + w);
                g.observe(fake_id(p), p);
                ++emitted;
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) hit = true;
                }
            }
            if (mentions < 20 && emitted + 4 <= 1000) {
                for (int k = 0; k < 4; ++k) {
                    const std::string p = phrase4[k];
                    g.observe(fake_id(p), p);
                    ++emitted;
                    if (g.due_for_check()) {
                        g.mark_checked();
                        if (g.check("")) hit = true;
                    }
                }
                ++mentions;
            }
        }
        check(mentions == 20 && emitted == 1000 && !hit && !g.check(""),
              "W5D NEG4: 1000 varied reasoning tokens with 4-token phrase x20 do not trigger");
    }

    // Negative 1b: 24 repeated '0' tokens (memory address / binary / decimal) -> false
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        bool hit = false;
        for (int i = 0; i < 50; ++i) {
            const std::string p = " " + unique_tok(i + 200);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        for (int t = 0; t < 24; ++t) {
            g.observe(fake_id("0"), "0");
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG1b: 24 repeated '0' tokens do not trigger digit-cycle guard");
    }

    // Negative 5: Short 5-row numbered list "Check row N: ..." with 16+ shared words -> false
    // (while 8 repeated rows DO trigger at the elevated digit-varied threshold)
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        const std::vector<std::string> row_tail = {
            ":", " verify", " that", " the", " database", " column", " value",
            " matches", " the", " expected", " schema", " type", " and",
            " constraints", " cleanly", ".", "\n"
        };
        bool hit_5 = false;
        bool hit_8 = false;
        for (int row = 1; row <= 8; ++row) {
            g.observe(fake_id("Check"), "Check");
            g.observe(fake_id(" row"), " row");
            g.observe(fake_id(" "), " ");
            const std::string num = std::to_string(row);
            g.observe(fake_id(num), num);
            for (const auto& p : row_tail) {
                g.observe(fake_id(p), p);
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) {
                        if (row <= 5) hit_5 = true;
                        else hit_8 = true;
                    }
                }
            }
        }
        if (g.check("")) hit_8 = true;
        check(!hit_5,
              "W5D NEG5a: 5-row 'Check row N: ...' numbered list does not false-trigger");
        check(hit_8,
              "W5D NEG5b: 8-row 'Check row N: ...' numbered list triggers at elevated threshold");
    }

    // Negative 6: 5 repeated JSON code-fence blocks -> closing the fence MUST NOT trigger
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        const std::vector<std::string> json_block = {
            "```json\n", "{", "\n", "  ", "\"status\"", ":", " \"ok\"", ",",
            "\n", "  ", "\"service\"", ":", " \"auth\"", ",", "\n", "  ",
            "\"region\"", ":", " \"eu\"", ",", "\n", "  ", "\"healthy\"", ":",
            " true", "\n", "}", "\n", "```\n"
        };
        bool hit = false;
        for (int rep = 0; rep < 5; ++rep) {
            for (const auto& p : json_block) {
                g.observe(fake_id(p), p);
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) hit = true;
                }
            }
        }
        // Emit prose outside the closed fence so check_fast_ngram_loop actually runs.
        for (int i = 0; i < 16; ++i) {
            const std::string p = " " + unique_tok(i + 1200);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG6: 5 repeated JSON code-fence blocks do not trigger after fence closes");
    }

    // Negative 7: 5 repeated Markdown table rows -> prose after table MUST NOT trigger
    {
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = false;
        g.inline_ordinal_enabled = true;
        g.fast_short_loop_enabled = true;
        const std::vector<std::string> table_row = {
            "|", " status", " |", " ok", " |", " service", " |", " auth",
            " |", " region", " |", " eu", " |", " healthy", " |", " true",
            " |", " retry", " |", " none", " |\n"
        };
        bool hit = false;
        for (int rep = 0; rep < 5; ++rep) {
            for (const auto& p : table_row) {
                g.observe(fake_id(p), p);
                if (g.due_for_check()) {
                    g.mark_checked();
                    if (g.check("")) hit = true;
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            const std::string p = " " + unique_tok(i + 1300);
            g.observe(fake_id(p), p);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check("")) hit = true;
            }
        }
        check(!hit && !g.check(""),
              "W5D NEG7: 5 repeated Markdown table rows do not trigger after table ends");
    }
}

// ============================================================================
// W7-6: Upstream Ops Endpoints (/v1/tokenize, /api/logs, /api/queue)
// ============================================================================
void test_w7_6_ops_endpoints_cpu() {
    using namespace hf::nemochonk;

    // 1. ServerLogRingBuffer: wrap-around, limit clamping, push_line, and capacity=1 guard
    {
        ServerLogRingBuffer ring(3);
        check(ring.capacity() == 3 && ring.size() == 0 && ring.total_pushed() == 0,
              "W7-6 LogRingBuffer: initial empty state");
        ring.push("req", {{"id", 1}});
        ring.push("req", {{"id", 2}});
        ring.push("req", {{"id", 3}});
        ring.push_line("hello world");
        check(ring.size() == 3 && ring.total_pushed() == 4,
              "W7-6 LogRingBuffer: caps size at capacity and tracks total_pushed");
        const auto all = ring.snapshot();
        check(all.size() == 3 &&
              all[0]["event"] == "req" && all[0]["id"] == 2 && all[0]["seq"] == 2 &&
              all[1]["event"] == "req" && all[1]["id"] == 3 && all[1]["seq"] == 3 &&
              all[2]["event"] == "log" && all[2]["message"] == "hello world" && all[2]["seq"] == 4,
              "W7-6 LogRingBuffer: wrap-around preserves newest entries in order");
        const auto limited = ring.snapshot(2);
        check(limited.size() == 2 && limited[0]["seq"] == 3 && limited[1]["seq"] == 4,
              "W7-6 LogRingBuffer: snapshot(limit) returns newest N entries");
        const auto over = ring.snapshot(999);
        check(over.size() == 3,
              "W7-6 LogRingBuffer: snapshot(limit > cap) clamps to buffer size");

        check(parse_logs_limit_param("50", 256) == 50,
              "W7-6 parse_logs_limit_param: valid value");
        check(parse_logs_limit_param("9999", 256) == 256,
              "W7-6 parse_logs_limit_param: clamps to capacity");
        check(parse_logs_limit_param("0", 256) == 0 &&
              parse_logs_limit_param("-5", 256) == 0 &&
              parse_logs_limit_param("abc", 256) == 0 &&
              parse_logs_limit_param("12x", 256) == 0,
              "W7-6 parse_logs_limit_param: invalid/non-positive returns 0");

        // Thread safety: 4 producers x 100 entries + concurrent snapshot reader
        ServerLogRingBuffer mt_ring(32);
        std::atomic<bool> readers_done{false};
        std::atomic<bool> reader_ok{true};
        std::thread reader([&]() {
            while (!readers_done.load(std::memory_order_acquire)) {
                const auto s = mt_ring.snapshot(16);
                if (!s.is_array() || s.size() > 16) reader_ok.store(false);
            }
        });
        std::vector<std::thread> writers;
        for (int w = 0; w < 4; ++w) {
            writers.emplace_back([&mt_ring, w]() {
                for (int i = 0; i < 100; ++i) {
                    mt_ring.push("req", {{"w", w}, {"i", i}});
                }
            });
        }
        for (auto& th : writers) th.join();
        readers_done.store(true, std::memory_order_release);
        reader.join();
        check(reader_ok.load() && mt_ring.size() == 32 && mt_ring.total_pushed() == 400,
              "W7-6 LogRingBuffer: concurrent multi-writer/reader is thread-safe");
    }

    // 2. /v1/tokenize request parsing & response formatting
    {
        TokenizeRequest out;
        std::string err;

        check(parse_tokenize_request({{"text", "hello"}}, out, err) &&
              !out.is_messages && out.text == "hello" && !out.add_special_tokens,
              "W7-6 /v1/tokenize: parses {\"text\": ...}");
        check(parse_tokenize_request({{"content", "world"}, {"add_special_tokens", true}}, out, err) &&
              !out.is_messages && out.text == "world" && out.add_special_tokens,
              "W7-6 /v1/tokenize: parses {\"content\": ..., \"add_special_tokens\": true}");
        check(parse_tokenize_request({{"prompt", "upstream compat"}}, out, err) &&
              !out.is_messages && out.text == "upstream compat",
              "W7-6 /v1/tokenize: parses {\"prompt\": ...}");
        check(parse_tokenize_request({{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})}}, out, err) &&
              out.is_messages && out.messages.size() == 1,
              "W7-6 /v1/tokenize: parses {\"messages\": [...]}");

        // Invalid inputs -> must fail cleanly (HTTP 400)
        check(!parse_tokenize_request(nlohmann::json::array(), out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects non-object JSON");
        check(!parse_tokenize_request(nlohmann::json::object(), out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects missing text/content/prompt/messages");
        check(!parse_tokenize_request({{"text", 123}}, out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects non-string text");
        check(!parse_tokenize_request({{"content", nullptr}}, out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects non-string content");
        check(!parse_tokenize_request({{"messages", "not-array"}}, out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects non-array messages");
        check(!parse_tokenize_request({{"text", "ok"}, {"add_special_tokens", "yes"}}, out, err) && !err.empty(),
              "W7-6 /v1/tokenize: rejects non-boolean add_special_tokens");

        const auto resp = build_tokenize_response({1, 42, 7}, "nemochonk-nano");
        check(resp["tokens"].is_array() && resp["tokens"].size() == 3 &&
              resp["tokens"][1] == 42 && resp["count"] == 3 &&
              resp["model"] == "nemochonk-nano",
              "W7-6 /v1/tokenize: response JSON schema exact");
    }

    // 3. /api/queue snapshot JSON formatting
    {
        ServerQueueSnapshot snap;
        snap.busy = true;
        snap.queue_depth = 3;
        snap.queue_high = 1;
        snap.queue_normal = 1;
        snap.queue_background = 1;
        snap.active_req_id = 17;
        snap.active_phase = server_phase_name(2);
        snap.waiting_real_requests = 2;
        const auto j = build_queue_snapshot_json(snap);
        check(j["busy"] == true &&
              j["queue_depth"] == 3 &&
              j["queue_high"] == 1 &&
              j["queue_normal"] == 1 &&
              j["queue_background"] == 1 &&
              j["active_req_id"] == 17 &&
              j["active_phase"] == "decode" &&
              j["waiting_real_requests"] == 2,
              "W7-6 /api/queue: snapshot JSON schema exact");
        check(std::string(server_phase_name(0)) == "idle" &&
              std::string(server_phase_name(1)) == "prefill" &&
              std::string(server_phase_name(2)) == "decode",
              "W7-6 server_phase_name maps 0/1/2 cleanly");
    }
}

void test_w8_11_openai_logprobs_cpu() {
    using namespace hf::nemochonk;
    std::printf("[test_w8_11_openai_logprobs_cpu]\n");

    // 1. Request parsing: logprobs default false + top_logprobs clamping [0, 5]
    {
        auto o0 = parse_openai_logprobs_options(nlohmann::json::object());
        check(!o0.enabled && o0.top_logprobs == 0,
              "W8-11 logprobs default: enabled=false, top_logprobs=0");

        auto o1 = parse_openai_logprobs_options({{"logprobs", true}, {"top_logprobs", 3}});
        check(o1.enabled && o1.top_logprobs == 3,
              "W8-11 logprobs explicit true + top_logprobs=3");

        auto o2 = parse_openai_logprobs_options({{"logprobs", false}, {"top_logprobs", 2}});
        check(!o2.enabled && o2.top_logprobs == 2,
              "W8-11 logprobs explicit false");

        auto o_low = parse_openai_logprobs_options({{"logprobs", true}, {"top_logprobs", -7}});
        check(o_low.enabled && o_low.top_logprobs == 0,
              "W8-11 top_logprobs clamps negative -> 0");

        auto o_hi = parse_openai_logprobs_options({{"logprobs", true}, {"top_logprobs", 99}});
        check(o_hi.enabled && o_hi.top_logprobs == 20,
              "W21-5 top_logprobs clamps >20 -> 20");

        auto o_bad = parse_openai_logprobs_options({{"logprobs", "yes"}, {"top_logprobs", 2.5}});
        check(!o_bad.enabled && o_bad.top_logprobs == 0,
              "W8-11 ignores non-boolean logprobs and non-integer top_logprobs");
    }

    // 2. Exact log_softmax numerical correctness + ordering + UTF-8 bytes
    {
        const std::vector<std::string> vocab = {"a", "b", "c", "d", "e", "f", "\xC3\xA9"}; // "é"
        auto dec = [&](int64_t id) -> std::string {
            return (id >= 0 && id < static_cast<int64_t>(vocab.size())) ? vocab[static_cast<size_t>(id)] : "";
        };
        const float logits[7] = {1.0f, 3.0f, 2.0f, 0.5f, 4.0f, -1.0f, 2.5f};

        double prob_sum = 0.0;
        bool all_non_pos = true;
        bool all_finite = true;
        for (int i = 0; i < 7; ++i) {
            auto e = compute_token_logprob_host(logits, 7, i, 0, dec);
            if (!std::isfinite(e.logprob)) all_finite = false;
            if (e.logprob > 0.0) all_non_pos = false;
            prob_sum += std::exp(e.logprob);
        }
        check(all_finite && all_non_pos,
              "W8-11 log_softmax entries are all finite and <= 0.0");
        check(std::fabs(prob_sum - 1.0) < 1e-6,
              "W8-11 exp(logprob) sums to 1.0 across full vocab");

        // top_logprobs = 5 -> strictly sorted descending, exact match with logits order {4, 1, 6, 2, 0}
        auto e_top = compute_token_logprob_host(logits, 7, 6, 5, dec);
        check(e_top.token == "\xC3\xA9" && e_top.bytes.size() == 2 &&
              e_top.bytes[0] == 0xC3 && e_top.bytes[1] == 0xA9,
              "W8-11 multi-byte UTF-8 token bytes encoded accurately");
        check(e_top.top_logprobs.size() == 5,
              "W8-11 top_logprobs returns exact requested count (5)");
        bool descending = true;
        for (size_t i = 1; i < e_top.top_logprobs.size(); ++i) {
            if (e_top.top_logprobs[i].logprob > e_top.top_logprobs[i - 1].logprob) {
                descending = false;
            }
        }
        check(descending &&
              e_top.top_logprobs[0].token == "e" &&
              e_top.top_logprobs[1].token == "b" &&
              e_top.top_logprobs[2].token == "\xC3\xA9" &&
              e_top.top_logprobs[3].token == "c" &&
              e_top.top_logprobs[4].token == "a",
              "W8-11 top_logprobs ordered strictly descending by logprob");

        // Numerical stability: shifted by +1000.0f yields identical logprobs
        float shifted[7];
        for (int i = 0; i < 7; ++i) shifted[i] = logits[i] + 1000.0f;
        auto e_shift = compute_token_logprob_host(shifted, 7, 6, 0, dec);
        check(std::isfinite(e_shift.logprob) &&
              std::fabs(e_shift.logprob - e_top.logprob) < 1e-6,
              "W8-11 log_softmax shift-invariant & overflow-safe (+1000)");
    }

    // 3. OpenAI JSON serialization schema (null when off, exact content[] when on)
    {
        auto dec = [](int64_t id) -> std::string { return (id == 0) ? "Hello" : "!"; };
        const float logits[2] = {2.0f, 1.0f};
        auto e0 = compute_token_logprob_host(logits, 2, 0, 2, dec);
        std::vector<TokenLogprobEntry> entries = {e0};

        const nlohmann::json j_off = build_openai_logprobs_json(false, entries);
        check(j_off.is_null(),
              "W8-11 OpenAI JSON logprobs is null when logprobs=false");

        const nlohmann::json j_on = build_openai_logprobs_json(true, entries);
        check(j_on.is_object() &&
              j_on.contains("content") &&
              j_on["content"].is_array() &&
              j_on["content"].size() == 1,
              "W8-11 OpenAI JSON logprobs has content[] array when logprobs=true");
        const auto& c0 = j_on["content"][0];
        check(c0["token"] == "Hello" &&
              c0["logprob"].is_number() &&
              c0["logprob"].get<double>() <= 0.0 &&
              c0["bytes"].is_array() &&
              c0["bytes"].size() == 5 &&
              c0["bytes"][0] == static_cast<int>('H') &&
              c0["top_logprobs"].is_array() &&
              c0["top_logprobs"].size() == 2 &&
              c0["top_logprobs"][0]["token"] == "Hello" &&
              c0["top_logprobs"][0]["bytes"].is_array() &&
              c0["top_logprobs"][1]["token"] == "!",
              "W8-11 OpenAI JSON content[0] matches {token, logprob, bytes, top_logprobs}");

        // W44-5: "token_id" (OpenAI-compatible extension) must be present as an exact integer id in
        // BOTH logprobs.content[] and every top_logprobs[] entry (hosts decode ids without a tokenizer).
        check(c0.contains("token_id") && c0["token_id"].is_number_integer() &&
              c0["token_id"].get<int64_t>() == 0 && e0.token_id == 0,
              "W44-5 OpenAI JSON content[0].token_id present, integer, == sampled id 0");
        check(c0["top_logprobs"][0].contains("token_id") && c0["top_logprobs"][0]["token_id"].is_number_integer() &&
              c0["top_logprobs"][1].contains("token_id") && c0["top_logprobs"][1]["token_id"].is_number_integer() &&
              c0["top_logprobs"][0]["token_id"].get<int64_t>() == 0 && c0["top_logprobs"][1]["token_id"].get<int64_t>() == 1 &&
              e0.top_logprobs.size() == 2 && e0.top_logprobs[0].token_id == 0 && e0.top_logprobs[1].token_id == 1,
              "W44-5 OpenAI JSON top_logprobs[].token_id present, integer, == candidate ids {0, 1}");
        const nlohmann::json j_item = token_logprob_entry_to_json(e0);
        check(j_item.contains("token_id") && j_item["token_id"].is_number_integer() && j_item["token_id"].get<int64_t>() == 0 &&
              j_item["top_logprobs"][0].contains("token_id") && j_item["top_logprobs"][1].contains("token_id") &&
              j_item["top_logprobs"][0]["token_id"].get<int64_t>() == 0 && j_item["top_logprobs"][1]["token_id"].get<int64_t>() == 1,
              "W44-5 token_logprob_entry_to_json emits token_id for the content item and every top_logprobs item");
        // GPU-row producer (NEFON_GPU_TOPK_LOGPROBS=1 live path): sampled id 1, top-2 ids {1, 0}
        TopKLogprobRowOut row{};
        row.target_id = 1;     row.target_logprob = -0.5f;
        row.top_ids[0] = 1;    row.top_logprobs[0] = -0.5f;
        row.top_ids[1] = 0;    row.top_logprobs[1] = -1.5f;
        const auto e_row = topk_logprob_row_to_entry(row, 2, 1, 2, dec);
        const nlohmann::json j_row = build_openai_logprobs_json(true, {e_row});
        const auto& r0 = j_row["content"][0];
        check(e_row.token_id == 1 && e_row.top_logprobs.size() == 2 &&
              e_row.top_logprobs[0].token_id == 1 && e_row.top_logprobs[1].token_id == 0 &&
              r0.contains("token_id") && r0["token_id"].get<int64_t>() == 1 &&
              r0["top_logprobs"][0].contains("token_id") && r0["top_logprobs"][0]["token_id"].get<int64_t>() == 1 &&
              r0["top_logprobs"][1].contains("token_id") && r0["top_logprobs"][1]["token_id"].get<int64_t>() == 0,
              "W44-5 GPU-row producer topk_logprob_row_to_entry carries token_id {1} + top_logprobs {1, 0} into the JSON");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_dir = find_real_model_dir(argc, argv);
    test_nemochonk_config(model_dir);
    test_mxfp4_cpu();
    test_mxfp8_quant_cpu();
    test_cpu_ref_primitives();
    test_dsa_k4v2_cpu();
    test_tekken_and_chat(model_dir);
    test_nemochonk_prometheus_metrics();
    test_swift_lora_cpu();
    test_safe_json_dump_cpu();
    test_moe_safe_eviction_cpu();
    test_weg1_part_a_cpu();
    test_batch1_correctness_cpu();
    test_serving_quick_wins_cpu();
    test_clm_server_wiring_cpu();
    test_per_layer_ff_dim_cpu();
    test_exl3_half_bit_format_cpu();
    test_turbochip_v3_gate_and_registry_cpu();
    test_w5_loop_and_cache_guards_cpu();
    test_w5_persist_v3_cpu();
    test_w5b_live_bugfixes_cpu();
    test_w5c_fast_short_period_think_loop_cpu();
    test_w5d_think_loop_shield_cpu();
    test_w7_6_ops_endpoints_cpu();
    test_w8_11_openai_logprobs_cpu();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
