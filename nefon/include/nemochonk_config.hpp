#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "json.hpp"

namespace hf {
namespace nemochonk {

enum class FfnType : uint8_t {
    None  = 0,
    Dense = 1,
    Moe   = 2,
};

struct NemoChonkBlockSpec {
    int block_idx          = 0;
    int mixer_sublayer_idx = -1;
    int ffn_sublayer_idx   = -1;
    bool is_gdp            = false;
    FfnType ffn_type       = FfnType::None;
    bool has_indexer       = false;
    bool use_sparse        = false;
    bool shares_indexer    = false;
    int gdp_ordinal        = -1;
    int dsa_ordinal        = -1;
    int moe_ordinal        = -1;
    int dense_ordinal      = -1;
};

// Architectural configuration for Mistral-5 / NemoChonk hybrid GDP + DSA + Shortcut-MoE models,
// parsed from <model_dir>/params.json.
struct NemoChonkConfig {
    // Trunk dimensions
    int dim                           = 3072;
    int n_sublayers                   = 72;
    int head_dim                      = 256;
    int hidden_dim                    = 12288;
    int n_heads                       = 16;
    int n_kv_heads                    = 1;
    int vocab_size                    = 262144;
    int max_position_embeddings       = 1048576;
    float rope_theta                  = 10000.0f;
    float norm_eps                    = 1e-5f;
    bool tied_embeddings              = false;
    std::string nope                  = "nope";
    std::string ffn_type              = "squared_relu";
    std::string layer_naming_convention = "megatron";
    float squared_relu_tanh_clamp_scale = 16.0f;
    bool unemb_logits_in_fp32         = true;
    std::string hybrid_layer_pattern  =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    // Gated Delta Product (GDP)
    int gdp_n_qk_heads                = 24;
    int gdp_n_v_heads                 = 24;
    int gdp_qk_head_dim               = 128;
    int gdp_v_head_dim                = 64;
    int gdp_conv_kernel_size          = 4;
    int gdp_num_householder           = 3;
    std::string gdp_output_gate       = "mamba2";
    std::string gdp_decay_activation  = "softplus";
    bool gdp_has_decay_lower_bound    = false;
    float gdp_decay_lower_bound       = -10.0f;

    // DeepSeek Sparse Attention (DSA)
    int dsa_topk                      = 2048;
    int dsa_n_heads                   = 4;
    int dsa_head_dim                  = 128;
    int dsa_rope_head_dim             = 0;
    float dsa_norm_eps                = 1e-6f;
    bool dsa_match_nope               = true;
    bool dsa_ssmax_scaling            = false;
    bool dsa_fp8_indexer              = true;
    bool dsa_fp8_kv_cache             = true;
    std::string dsa_sharing;

    // Mixture of Experts (MoE)
    int moe_num_experts               = 512;
    std::vector<int> moe_num_experts_per_layer; // optional [num_moe_layers] for layer-adaptive REAM
    int moe_top_k                     = 10;
    float moe_routed_scale            = 3.16f;
    int moe_expert_hidden_dim         = 4096;
    std::vector<int> moe_expert_hidden_dims; // optional [num_moe_layers] for per-layer dead-neuron narrowing (128-aligned)
    int moe_num_shared_experts        = 1;
    int moe_latent_dim                = 768;
    bool moe_latent_rms_norm          = true;
    bool moe_shortcut_pos1            = true;
    bool moe_norm_topk                = true;
    bool moe_use_load_balancing_bias  = true;
    bool moe_bias_on_logits           = false; // router_bias_space=="logit" -> true, "score" -> false
    std::string moe_renorm_strategy   = "NORMALIZED_SIGMOID";
    std::string moe_router_bias_space = "score";
    std::string moe_experts_fake_quant = "mxfp4";
    int moe_route_every_n             = 1;
    int moe_first_k_dense_replace     = 0;
    int moe_num_expert_groups         = 1;
    int moe_num_expert_groups_per_tok = 1;

    // Wide residual stream
    int num_residuals                 = 3;
    bool wide_embedding               = false;
    float wide_write_init_scale       = 0.01f;
    float wide_retention_init         = 0.999f;
    float wide_max_forget             = 0.1f;

    // Multi-Token Prediction (MTP)
    bool has_mtp                      = true;
    int mtp_n_layers                  = 1;
    int mtp_depth                     = 3;
    bool mtp_is_moe                   = true;
    bool mtp_shortcut_moe             = true;
    std::string mtp_norm_strategy     = "megatron";
    std::string mtp_target_activation_layers = "-1";
    int mtp_dsa_topk                  = 2048;
    int mtp_dsa_n_heads               = 4;
    int mtp_dsa_head_dim              = 128;
    float mtp_dsa_norm_eps            = 1e-6f;
    bool mtp_dsa_fp8_indexer          = true;
    bool mtp_dsa_fp8_kv_cache         = false;

    // Derived schedule & counts populated by parse_hybrid_pattern()
    int num_blocks                    = 0;
    int num_gdp_layers                = 0;
    int num_dsa_layers                = 0;
    int num_moe_layers                = 0;
    int num_dense_layers              = 0;
    int num_no_ffn_layers             = 0;
    std::vector<NemoChonkBlockSpec> blocks;
    std::vector<int> sublayer_to_block;

    // Dimension helpers
    int q_dim() const { return n_heads * head_dim; }
    int kv_dim() const { return n_kv_heads * head_dim; }
    int gdp_qk_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_state_len() const { return gdp_conv_kernel_size > 0 ? gdp_conv_kernel_size - 1 : 0; }
    int residual_dim() const { return num_residuals * dim; }

    int moe_experts_for_layer(int moe_ordinal) const noexcept {
        if (moe_ordinal >= 0 &&
            moe_ordinal < static_cast<int>(moe_num_experts_per_layer.size()) &&
            moe_num_experts_per_layer[static_cast<size_t>(moe_ordinal)] > 0) {
            return moe_num_experts_per_layer[static_cast<size_t>(moe_ordinal)];
        }
        return moe_num_experts;
    }

    int max_moe_num_experts() const noexcept {
        int mx = moe_num_experts;
        for (int e : moe_num_experts_per_layer) {
            if (e > mx) mx = e;
        }
        return mx;
    }

    int moe_expert_hidden_dim_for_layer(int moe_ordinal) const noexcept {
        if (moe_ordinal >= 0 &&
            moe_ordinal < static_cast<int>(moe_expert_hidden_dims.size()) &&
            moe_expert_hidden_dims[static_cast<size_t>(moe_ordinal)] > 0) {
            return moe_expert_hidden_dims[static_cast<size_t>(moe_ordinal)];
        }
        return moe_expert_hidden_dim;
    }

    int max_moe_expert_hidden_dim() const noexcept {
        int mx = moe_expert_hidden_dim;
        for (int ff : moe_expert_hidden_dims) {
            if (ff > mx) mx = ff;
        }
        return mx;
    }

    int block_for_sublayer(int sublayer_idx) const {
        if (sublayer_idx < 0 || sublayer_idx >= static_cast<int>(sublayer_to_block.size())) {
            return -1;
        }
        return sublayer_to_block[static_cast<size_t>(sublayer_idx)];
    }

    static std::string trim_lower(std::string s) {
        auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
        s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
        for (char& ch : s) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return s;
    }

    static std::vector<std::string> split_csv(const std::string& csv) {
        std::vector<std::string> out;
        std::stringstream ss(csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            out.push_back(trim_lower(item));
        }
        return out;
    }

    template <typename T>
    static T json_get_or(const nlohmann::json& obj, const char* key, const T& fallback) {
        if (!obj.is_object() || !obj.contains(key)) {
            return fallback;
        }
        const auto& v = obj[key];
        if (v.is_null()) {
            return fallback;
        }
        if constexpr (std::is_same_v<T, bool>) {
            if (v.is_boolean()) return v.get<bool>();
            return fallback;
        } else if constexpr (std::is_arithmetic_v<T>) {
            if (v.is_number()) return v.get<T>();
            return fallback;
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (v.is_string()) return v.get<std::string>();
            return fallback;
        } else {
            return v.get<T>();
        }
    }

    template <typename T>
    static T json_get_any_or(const nlohmann::json& obj,
                             std::initializer_list<const char*> keys,
                             const T& fallback) {
        if (!obj.is_object()) {
            return fallback;
        }
        for (const char* key : keys) {
            if (obj.contains(key) && !obj[key].is_null()) {
                return json_get_or<T>(obj, key, fallback);
            }
        }
        return fallback;
    }

    static bool json_has_non_null(const nlohmann::json& obj, const char* key) {
        return obj.is_object() && obj.contains(key) && !obj[key].is_null();
    }

    // Parse hybrid_layer_pattern matching grammar ([M*][-E]?)+ into blocks and sublayer_to_block.
    // Note: in Mistral-5 checkpoints, dense FFNs live on ffn_sublayer_idx (e.g. 1,3,69,71)
    // and shortcut MoE tensors may be keyed by mixer_sublayer_idx or ffn_sublayer_idx;
    // both sublayers of a block map to the same block_idx via sublayer_to_block[sublayer_idx].
    void parse_hybrid_pattern() {
        blocks.clear();
        sublayer_to_block.clear();
        num_blocks = 0;
        num_gdp_layers = 0;
        num_dsa_layers = 0;
        num_moe_layers = 0;
        num_dense_layers = 0;
        num_no_ffn_layers = 0;

        if (hybrid_layer_pattern.empty()) {
            n_sublayers = 0;
            return;
        }

        int sublayer_idx = 0;
        size_t pos = 0;
        const size_t len = hybrid_layer_pattern.size();
        while (pos < len) {
            const char mc = hybrid_layer_pattern[pos++];
            if (mc != 'M' && mc != '*') {
                throw std::runtime_error(
                    std::string("NemoChonkConfig: invalid mixer token '") + mc +
                    "' in hybrid_layer_pattern at index " + std::to_string(pos - 1));
            }

            NemoChonkBlockSpec blk{};
            blk.block_idx = num_blocks++;
            blk.mixer_sublayer_idx = sublayer_idx++;
            sublayer_to_block.push_back(blk.block_idx);

            if (mc == 'M') {
                blk.is_gdp = true;
                blk.has_indexer = false;
                blk.use_sparse = false;
                blk.shares_indexer = false;
                blk.gdp_ordinal = num_gdp_layers++;
            } else {
                blk.is_gdp = false;
                blk.use_sparse = (dsa_topk > 0);
                blk.has_indexer = (dsa_topk > 0 && dsa_n_heads > 0);
                blk.shares_indexer = false;
                blk.dsa_ordinal = num_dsa_layers++;
            }

            if (pos < len && (hybrid_layer_pattern[pos] == '-' || hybrid_layer_pattern[pos] == 'E')) {
                const char fc = hybrid_layer_pattern[pos++];
                blk.ffn_sublayer_idx = sublayer_idx++;
                sublayer_to_block.push_back(blk.block_idx);
                if (fc == '-') {
                    blk.ffn_type = FfnType::Dense;
                    blk.dense_ordinal = num_dense_layers++;
                } else {
                    blk.ffn_type = FfnType::Moe;
                    blk.moe_ordinal = num_moe_layers++;
                }
            } else {
                blk.ffn_type = FfnType::None;
                blk.ffn_sublayer_idx = -1;
                ++num_no_ffn_layers;
            }

            blocks.push_back(blk);
        }

        n_sublayers = sublayer_idx;

        if (!dsa_sharing.empty()) {
            const std::vector<std::string> tokens = split_csv(dsa_sharing);
            if (tokens.empty()) {
                return;
            }
            const bool per_sublayer_exact = (tokens.size() == len);
            const bool broadcast_one = (tokens.size() == 1);
            const bool per_sublayer_repeat = (!per_sublayer_exact && !broadcast_one && (len % tokens.size() == 0));
            const bool per_block_fallback = (!per_sublayer_exact && !broadcast_one && !per_sublayer_repeat &&
                                             tokens.size() == blocks.size());
            if (!per_sublayer_exact && !broadcast_one && !per_sublayer_repeat && !per_block_fallback) {
                throw std::runtime_error(
                    "NemoChonkConfig: dsa_sharing entry count (" + std::to_string(tokens.size()) +
                    ") does not match hybrid_layer_pattern sublayers (" + std::to_string(len) +
                    ") or blocks (" + std::to_string(blocks.size()) + ")");
            }

            for (auto& blk : blocks) {
                if (blk.is_gdp || dsa_topk <= 0) {
                    blk.use_sparse = false;
                    blk.has_indexer = false;
                    blk.shares_indexer = false;
                    continue;
                }

                const size_t idx = broadcast_one
                    ? 0
                    : (per_block_fallback
                        ? static_cast<size_t>(blk.block_idx)
                        : (static_cast<size_t>(blk.mixer_sublayer_idx) % tokens.size()));
                const std::string& mode = tokens[idx];
                if (mode == "full" || mode == "f" || mode == "true" || mode == "1") {
                    blk.use_sparse = true;
                    blk.has_indexer = (dsa_n_heads > 0);
                    blk.shares_indexer = false;
                } else if (mode == "shared" || mode == "s") {
                    blk.use_sparse = true;
                    blk.has_indexer = false;
                    blk.shares_indexer = true;
                } else if (mode == "off" || mode == "d" || mode == "false" || mode == "0") {
                    blk.use_sparse = false;
                    blk.has_indexer = false;
                    blk.shares_indexer = false;
                } else {
                    throw std::runtime_error(
                        "NemoChonkConfig: invalid dsa_sharing mode '" + mode +
                        "' at block " + std::to_string(blk.block_idx));
                }
            }
        }
    }

    static NemoChonkConfig parse_params_json_string(const std::string& json_str) {
        nlohmann::json root = nlohmann::json::parse(json_str);
        const auto& j = (root.contains("text_config") && root["text_config"].is_object())
            ? root["text_config"] : root;

        NemoChonkConfig c{};
        c.dim                           = json_get_or(j, "dim", c.dim);
        const bool has_explicit_n_sublayers =
            json_has_non_null(j, "n_sublayers") || json_has_non_null(j, "n_layers");
        c.n_sublayers                   = json_get_any_or(j, {"n_sublayers", "n_layers"}, c.n_sublayers);
        const int json_n_sublayers      = c.n_sublayers;

        c.head_dim                      = json_get_or(j, "head_dim", c.head_dim);
        c.hidden_dim                    = json_get_or(j, "hidden_dim", c.hidden_dim);
        c.n_heads                       = json_get_or(j, "n_heads", c.n_heads);
        c.n_kv_heads                    = json_get_or(j, "n_kv_heads", c.n_kv_heads);
        c.vocab_size                    = json_get_or(j, "vocab_size", c.vocab_size);
        c.max_position_embeddings       = json_get_any_or(
            j, {"max_position_embeddings", "max_seq_len"}, c.max_position_embeddings);
        c.rope_theta                    = json_get_or(j, "rope_theta", c.rope_theta);
        c.norm_eps                      = json_get_or(j, "norm_eps", c.norm_eps);
        c.tied_embeddings               = json_get_any_or(j, {"tied_embeddings", "tie_embeddings"}, c.tied_embeddings);
        c.nope                          = json_get_or(j, "nope", c.nope);
        c.ffn_type                      = json_get_or(j, "ffn_type", c.ffn_type);
        c.layer_naming_convention       = json_get_or(j, "layer_naming_convention", c.layer_naming_convention);
        c.squared_relu_tanh_clamp_scale = json_get_or(
            j, "squared_relu_tanh_clamp_scale", c.squared_relu_tanh_clamp_scale);
        c.unemb_logits_in_fp32          = json_get_or(j, "unemb_logits_in_fp32", c.unemb_logits_in_fp32);
        const bool has_explicit_pattern = json_has_non_null(j, "hybrid_layer_pattern");
        c.hybrid_layer_pattern          = json_get_or(j, "hybrid_layer_pattern", c.hybrid_layer_pattern);

        // GDP section
        if (j.contains("gdp") && j["gdp"].is_object()) {
            const auto& g = j["gdp"];
            c.gdp_n_qk_heads       = json_get_or(g, "n_qk_heads", c.gdp_n_qk_heads);
            c.gdp_n_v_heads        = json_get_or(g, "n_v_heads", c.gdp_n_v_heads);
            c.gdp_qk_head_dim      = json_get_or(g, "qk_head_dim", c.gdp_qk_head_dim);
            c.gdp_v_head_dim       = json_get_or(g, "v_head_dim", c.gdp_v_head_dim);
            c.gdp_conv_kernel_size = json_get_or(g, "conv_kernel_size", c.gdp_conv_kernel_size);
            c.gdp_num_householder  = json_get_or(g, "num_householder", c.gdp_num_householder);
            c.gdp_output_gate      = json_get_or(g, "output_gate", c.gdp_output_gate);

            if (g.contains("decay") && g["decay"].is_object()) {
                const auto& dec = g["decay"];
                c.gdp_decay_activation = json_get_or(dec, "activation", c.gdp_decay_activation);
                if (dec.contains("lower_bound")) {
                    if (dec["lower_bound"].is_null()) {
                        c.gdp_has_decay_lower_bound = false;
                    } else if (dec["lower_bound"].is_number()) {
                        c.gdp_has_decay_lower_bound = true;
                        c.gdp_decay_lower_bound = dec["lower_bound"].get<float>();
                    }
                }
            } else {
                c.gdp_decay_activation = json_get_or(g, "decay_activation", c.gdp_decay_activation);
                if (g.contains("decay_lower_bound")) {
                    if (g["decay_lower_bound"].is_null()) {
                        c.gdp_has_decay_lower_bound = false;
                    } else if (g["decay_lower_bound"].is_number()) {
                        c.gdp_has_decay_lower_bound = true;
                        c.gdp_decay_lower_bound = g["decay_lower_bound"].get<float>();
                    }
                }
                if (json_has_non_null(g, "has_decay_lower_bound")) {
                    c.gdp_has_decay_lower_bound = json_get_or(
                        g, "has_decay_lower_bound", c.gdp_has_decay_lower_bound);
                }
            }
        } else {
            c.gdp_n_qk_heads            = json_get_or(j, "gdp_n_qk_heads", c.gdp_n_qk_heads);
            c.gdp_n_v_heads             = json_get_or(j, "gdp_n_v_heads", c.gdp_n_v_heads);
            c.gdp_qk_head_dim           = json_get_or(j, "gdp_qk_head_dim", c.gdp_qk_head_dim);
            c.gdp_v_head_dim            = json_get_or(j, "gdp_v_head_dim", c.gdp_v_head_dim);
            c.gdp_conv_kernel_size      = json_get_or(j, "gdp_conv_kernel_size", c.gdp_conv_kernel_size);
            c.gdp_num_householder       = json_get_or(j, "gdp_num_householder", c.gdp_num_householder);
            c.gdp_output_gate           = json_get_or(j, "gdp_output_gate", c.gdp_output_gate);
            c.gdp_decay_activation      = json_get_or(j, "gdp_decay_activation", c.gdp_decay_activation);
            if (j.contains("gdp_decay_lower_bound") && j["gdp_decay_lower_bound"].is_number()) {
                c.gdp_has_decay_lower_bound = true;
                c.gdp_decay_lower_bound = j["gdp_decay_lower_bound"].get<float>();
            }
            c.gdp_has_decay_lower_bound = json_get_or(
                j, "gdp_has_decay_lower_bound", c.gdp_has_decay_lower_bound);
        }

        // DSA section
        if (j.contains("dsa") && j["dsa"].is_object()) {
            const auto& d = j["dsa"];
            c.dsa_topk          = json_get_any_or(d, {"topk", "index_topk"}, c.dsa_topk);
            c.dsa_n_heads       = json_get_any_or(d, {"n_heads", "index_n_heads"}, c.dsa_n_heads);
            c.dsa_head_dim      = json_get_any_or(d, {"head_dim", "index_head_dim"}, c.dsa_head_dim);
            c.dsa_rope_head_dim = json_get_any_or(d, {"rope_head_dim", "index_rope_head_dim"}, c.dsa_rope_head_dim);
            c.dsa_norm_eps      = json_get_any_or(d, {"norm_eps", "indexer_norm_eps"}, c.dsa_norm_eps);
            c.dsa_match_nope    = json_get_any_or(d, {"match_nope", "indexer_match_nope"}, c.dsa_match_nope);
            c.dsa_ssmax_scaling = json_get_any_or(d, {"ssmax_scaling", "indexer_ssmax_scaling"}, c.dsa_ssmax_scaling);
            c.dsa_fp8_indexer   = json_get_or(d, "fp8_indexer", c.dsa_fp8_indexer);
            c.dsa_fp8_kv_cache  = json_get_or(d, "fp8_kv_cache", c.dsa_fp8_kv_cache);

            const char* sharing_key = json_has_non_null(d, "sharing")
                ? "sharing"
                : (json_has_non_null(d, "index_sharing") ? "index_sharing" : nullptr);
            if (sharing_key != nullptr) {
                const auto& sh = d[sharing_key];
                if (sh.is_string()) c.dsa_sharing = sh.get<std::string>();
                else if (sh.is_boolean()) c.dsa_sharing = sh.get<bool>() ? "full" : "off";
                else c.dsa_sharing = sh.dump();
            } else if (d.contains("sharing") && d["sharing"].is_null()) {
                c.dsa_sharing.clear();
            }
        } else {
            c.dsa_topk          = json_get_any_or(j, {"dsa_topk", "index_topk"}, c.dsa_topk);
            c.dsa_n_heads       = json_get_any_or(j, {"dsa_n_heads", "index_n_heads"}, c.dsa_n_heads);
            c.dsa_head_dim      = json_get_any_or(j, {"dsa_head_dim", "index_head_dim"}, c.dsa_head_dim);
            c.dsa_rope_head_dim = json_get_any_or(j, {"dsa_rope_head_dim", "index_rope_head_dim"}, c.dsa_rope_head_dim);
            c.dsa_norm_eps      = json_get_any_or(j, {"dsa_norm_eps", "indexer_norm_eps"}, c.dsa_norm_eps);
            c.dsa_match_nope    = json_get_any_or(j, {"dsa_match_nope", "indexer_match_nope"}, c.dsa_match_nope);
            c.dsa_ssmax_scaling = json_get_any_or(j, {"dsa_ssmax_scaling", "indexer_ssmax_scaling"}, c.dsa_ssmax_scaling);
            c.dsa_fp8_indexer   = json_get_or(j, "dsa_fp8_indexer", c.dsa_fp8_indexer);
            c.dsa_fp8_kv_cache  = json_get_or(j, "dsa_fp8_kv_cache", c.dsa_fp8_kv_cache);
            c.dsa_sharing       = json_get_any_or(j, {"dsa_sharing", "index_sharing"}, c.dsa_sharing);
        }

        // MoE section
        const nlohmann::json* moe_by_block_obj = nullptr;
        const nlohmann::json* moe_by_sublayer_obj = nullptr;
        const nlohmann::json* moe_ff_by_block_obj = nullptr;
        const nlohmann::json* moe_ff_by_sublayer_obj = nullptr;
        if (j.contains("moe") && j["moe"].is_object()) {
            const auto& m = j["moe"];
            c.moe_num_experts               = json_get_any_or(m, {"num_experts", "n_routed_experts"}, c.moe_num_experts);
            if (m.contains("num_experts_per_layer") && m["num_experts_per_layer"].is_array()) {
                c.moe_num_experts_per_layer.clear();
                for (const auto& item : m["num_experts_per_layer"]) {
                    if (!item.is_number_integer() || item.get<int>() <= 0) {
                        throw std::runtime_error(
                            "NemoChonkConfig: moe.num_experts_per_layer entries must be positive integers");
                    }
                    c.moe_num_experts_per_layer.push_back(item.get<int>());
                }
            }
            if (m.contains("num_experts_by_block") && m["num_experts_by_block"].is_object()) {
                moe_by_block_obj = &m["num_experts_by_block"];
            }
            if (m.contains("num_experts_by_sublayer") && m["num_experts_by_sublayer"].is_object()) {
                moe_by_sublayer_obj = &m["num_experts_by_sublayer"];
            }
            c.moe_top_k                     = json_get_any_or(m, {"top_k", "num_experts_per_tok"}, c.moe_top_k);
            c.moe_routed_scale              = json_get_or(m, "routed_scale", c.moe_routed_scale);
            c.moe_expert_hidden_dim         = json_get_or(m, "expert_hidden_dim", c.moe_expert_hidden_dim);
            const char* ff_arr_key = (m.contains("expert_hidden_dims") && m["expert_hidden_dims"].is_array())
                ? "expert_hidden_dims"
                : ((m.contains("expert_hidden_dim_per_layer") && m["expert_hidden_dim_per_layer"].is_array())
                    ? "expert_hidden_dim_per_layer"
                    : nullptr);
            if (ff_arr_key != nullptr) {
                c.moe_expert_hidden_dims.clear();
                for (const auto& item : m[ff_arr_key]) {
                    if (!item.is_number_integer() || item.get<int>() <= 0) {
                        throw std::runtime_error(
                            "NemoChonkConfig: moe.expert_hidden_dims entries must be positive integers");
                    }
                    c.moe_expert_hidden_dims.push_back(item.get<int>());
                }
            }
            if (m.contains("expert_hidden_dims_by_block") && m["expert_hidden_dims_by_block"].is_object()) {
                moe_ff_by_block_obj = &m["expert_hidden_dims_by_block"];
            }
            if (m.contains("expert_hidden_dims_by_sublayer") && m["expert_hidden_dims_by_sublayer"].is_object()) {
                moe_ff_by_sublayer_obj = &m["expert_hidden_dims_by_sublayer"];
            }
            c.moe_num_shared_experts        = json_get_or(m, "num_shared_experts", c.moe_num_shared_experts);
            c.moe_latent_dim                = json_get_any_or(m, {"expert_latent_dim", "latent_dim"}, c.moe_latent_dim);
            c.moe_latent_rms_norm           = json_get_any_or(
                m, {"expert_latent_rms_norm", "latent_rms_norm"}, c.moe_latent_rms_norm);
            c.moe_shortcut_pos1             = json_get_any_or(
                m, {"shortcut_moe_pos1", "shortcut_pos1"}, c.moe_shortcut_pos1);
            c.moe_use_load_balancing_bias   = json_get_or(
                m, "use_load_balancing_bias", c.moe_use_load_balancing_bias);
            c.moe_experts_fake_quant        = json_get_or(m, "experts_fake_quant", c.moe_experts_fake_quant);
            c.moe_route_every_n             = json_get_or(m, "route_every_n", c.moe_route_every_n);
            c.moe_first_k_dense_replace     = json_get_or(m, "first_k_dense_replace", c.moe_first_k_dense_replace);
            c.moe_num_expert_groups         = json_get_or(m, "num_expert_groups", c.moe_num_expert_groups);
            c.moe_num_expert_groups_per_tok = json_get_or(
                m, "num_expert_groups_per_tok", c.moe_num_expert_groups_per_tok);

            if (json_has_non_null(m, "renorm_strategy")) {
                c.moe_renorm_strategy = json_get_or(m, "renorm_strategy", c.moe_renorm_strategy);
                c.moe_norm_topk = (c.moe_renorm_strategy == "NORMALIZED_SIGMOID" ||
                                   c.moe_renorm_strategy == "WEIGHTS");
            }
            if (json_has_non_null(m, "norm_topk")) {
                c.moe_norm_topk = json_get_or(m, "norm_topk", c.moe_norm_topk);
            }

            if (json_has_non_null(m, "router_bias_space") && m["router_bias_space"].is_string()) {
                c.moe_router_bias_space = m["router_bias_space"].get<std::string>();
                c.moe_bias_on_logits = (c.moe_router_bias_space == "logit");
            } else if (json_has_non_null(m, "bias_on_logits")) {
                c.moe_bias_on_logits = json_get_or(m, "bias_on_logits", c.moe_bias_on_logits);
            }
        } else {
            c.moe_num_experts               = json_get_or(j, "moe_num_experts", c.moe_num_experts);
            c.moe_top_k                     = json_get_any_or(
                j, {"moe_top_k", "moe_num_experts_per_tok"}, c.moe_top_k);
            c.moe_routed_scale              = json_get_or(j, "moe_routed_scale", c.moe_routed_scale);
            c.moe_expert_hidden_dim         = json_get_or(j, "moe_expert_hidden_dim", c.moe_expert_hidden_dim);
            if (j.contains("moe_expert_hidden_dims") && j["moe_expert_hidden_dims"].is_array()) {
                c.moe_expert_hidden_dims.clear();
                for (const auto& item : j["moe_expert_hidden_dims"]) {
                    if (!item.is_number_integer() || item.get<int>() <= 0) {
                        throw std::runtime_error(
                            "NemoChonkConfig: moe_expert_hidden_dims entries must be positive integers");
                    }
                    c.moe_expert_hidden_dims.push_back(item.get<int>());
                }
            }
            c.moe_num_shared_experts        = json_get_or(j, "moe_num_shared_experts", c.moe_num_shared_experts);
            c.moe_latent_dim                = json_get_any_or(
                j, {"moe_expert_latent_dim", "moe_latent_dim"}, c.moe_latent_dim);
            c.moe_latent_rms_norm           = json_get_any_or(
                j, {"moe_expert_latent_rms_norm", "moe_latent_rms_norm"}, c.moe_latent_rms_norm);
            c.moe_shortcut_pos1             = json_get_any_or(
                j, {"moe_shortcut_moe_pos1", "moe_shortcut_pos1"}, c.moe_shortcut_pos1);
            c.moe_renorm_strategy           = json_get_or(j, "moe_renorm_strategy", c.moe_renorm_strategy);
            c.moe_norm_topk                 = json_get_or(j, "moe_norm_topk", c.moe_norm_topk);
            c.moe_use_load_balancing_bias   = json_get_or(
                j, "moe_use_load_balancing_bias", c.moe_use_load_balancing_bias);
            c.moe_bias_on_logits            = json_get_or(j, "moe_bias_on_logits", c.moe_bias_on_logits);
        }

        // Wide residual section: supports residual.wide_residual (real params.json),
        // flat wide_residual object, and top-level fields.
        const nlohmann::json* wide_obj = nullptr;
        if (j.contains("residual") && j["residual"].is_object() &&
            j["residual"].contains("wide_residual") && j["residual"]["wide_residual"].is_object()) {
            wide_obj = &j["residual"]["wide_residual"];
        } else if (j.contains("wide_residual") && j["wide_residual"].is_object()) {
            wide_obj = &j["wide_residual"];
        }
        if (wide_obj != nullptr) {
            const auto& w = *wide_obj;
            c.num_residuals         = json_get_or(w, "num_residuals", c.num_residuals);
            c.wide_embedding        = json_get_or(w, "wide_embedding", c.wide_embedding);
            c.wide_write_init_scale = json_get_or(w, "write_init_scale", c.wide_write_init_scale);
            if (w.contains("retention") && w["retention"].is_object()) {
                const auto& ret = w["retention"];
                c.wide_retention_init = json_get_or(ret, "init", c.wide_retention_init);
                c.wide_max_forget     = json_get_or(ret, "max_forget", c.wide_max_forget);
            } else {
                c.wide_retention_init = json_get_or(w, "retention_init", c.wide_retention_init);
                c.wide_max_forget     = json_get_or(w, "max_forget", c.wide_max_forget);
            }
        } else {
            c.num_residuals         = json_get_or(j, "num_residuals", c.num_residuals);
            c.wide_embedding        = json_get_or(j, "wide_embedding", c.wide_embedding);
            c.wide_write_init_scale = json_get_or(j, "wide_write_init_scale", c.wide_write_init_scale);
            c.wide_retention_init   = json_get_or(j, "wide_retention_init", c.wide_retention_init);
            c.wide_max_forget       = json_get_or(j, "wide_max_forget", c.wide_max_forget);
        }

        // MTP section
        if (j.contains("mtp")) {
            if (j["mtp"].is_null() || (j["mtp"].is_boolean() && !j["mtp"].get<bool>())) {
                c.has_mtp = false;
                c.mtp_n_layers = 0;
            } else if (j["mtp"].is_object()) {
                const auto& mtp = j["mtp"];
                c.mtp_n_layers                 = json_get_or(mtp, "n_layers", c.mtp_n_layers);
                c.mtp_depth                    = json_get_or(mtp, "depth", c.mtp_depth);
                c.mtp_is_moe                   = json_get_or(mtp, "is_moe", c.mtp_is_moe);
                c.mtp_shortcut_moe             = json_get_or(mtp, "shortcut_moe", c.mtp_shortcut_moe);
                c.mtp_norm_strategy            = json_get_or(mtp, "norm_strategy", c.mtp_norm_strategy);
                c.mtp_target_activation_layers = json_get_or(
                    mtp, "target_activation_layers", c.mtp_target_activation_layers);
                c.has_mtp                      = json_get_or(mtp, "enabled", c.mtp_n_layers > 0);
                if (mtp.contains("dsa") && mtp["dsa"].is_object()) {
                    const auto& md = mtp["dsa"];
                    c.mtp_dsa_topk         = json_get_any_or(md, {"topk", "index_topk"}, c.mtp_dsa_topk);
                    c.mtp_dsa_n_heads      = json_get_any_or(md, {"n_heads", "index_n_heads"}, c.mtp_dsa_n_heads);
                    c.mtp_dsa_head_dim     = json_get_any_or(md, {"head_dim", "index_head_dim"}, c.mtp_dsa_head_dim);
                    c.mtp_dsa_norm_eps     = json_get_any_or(md, {"norm_eps", "indexer_norm_eps"}, c.mtp_dsa_norm_eps);
                    c.mtp_dsa_fp8_indexer  = json_get_or(md, "fp8_indexer", c.mtp_dsa_fp8_indexer);
                    c.mtp_dsa_fp8_kv_cache = json_get_or(md, "fp8_kv_cache", c.mtp_dsa_fp8_kv_cache);
                }
            }
        } else {
            c.has_mtp = json_get_or(j, "has_mtp", c.has_mtp);
        }

        if (has_explicit_n_sublayers && has_explicit_pattern &&
            json_n_sublayers != static_cast<int>(c.hybrid_layer_pattern.size())) {
            throw std::runtime_error(
                "NemoChonkConfig: hybrid_layer_pattern length (" +
                std::to_string(c.hybrid_layer_pattern.size()) +
                ") does not match n_layers/n_sublayers (" +
                std::to_string(json_n_sublayers) + ")");
        }

        c.parse_hybrid_pattern();

        if (c.moe_num_experts_per_layer.empty() && c.num_moe_layers > 0 &&
            (moe_by_block_obj != nullptr || moe_by_sublayer_obj != nullptr)) {
            std::vector<int> resolved(static_cast<size_t>(c.num_moe_layers), c.moe_num_experts);
            bool any_found = false;
            for (const auto& blk : c.blocks) {
                if (blk.ffn_type != FfnType::Moe || blk.moe_ordinal < 0) continue;
                int val = -1;
                if (moe_by_block_obj != nullptr) {
                    const std::string bk = std::to_string(blk.block_idx);
                    if (moe_by_block_obj->contains(bk) && (*moe_by_block_obj)[bk].is_number_integer()) {
                        val = (*moe_by_block_obj)[bk].get<int>();
                    }
                }
                if (val <= 0 && moe_by_sublayer_obj != nullptr) {
                    const int cands[2] = {blk.mixer_sublayer_idx, blk.ffn_sublayer_idx};
                    for (int sidx : cands) {
                        if (sidx < 0) continue;
                        const std::string sk = std::to_string(sidx);
                        if (moe_by_sublayer_obj->contains(sk) && (*moe_by_sublayer_obj)[sk].is_number_integer()) {
                            val = (*moe_by_sublayer_obj)[sk].get<int>();
                            break;
                        }
                    }
                }
                if (val > 0) {
                    resolved[static_cast<size_t>(blk.moe_ordinal)] = val;
                    any_found = true;
                }
            }
            if (any_found) {
                c.moe_num_experts_per_layer = std::move(resolved);
            }
        }
        if (!c.moe_num_experts_per_layer.empty() && c.num_moe_layers > 0 &&
            static_cast<int>(c.moe_num_experts_per_layer.size()) != c.num_moe_layers) {
            throw std::runtime_error(
                "NemoChonkConfig: moe.num_experts_per_layer length (" +
                std::to_string(c.moe_num_experts_per_layer.size()) +
                ") does not match num_moe_layers (" + std::to_string(c.num_moe_layers) + ")");
        }
        if (c.moe_expert_hidden_dims.empty() && c.num_moe_layers > 0 &&
            (moe_ff_by_block_obj != nullptr || moe_ff_by_sublayer_obj != nullptr)) {
            std::vector<int> resolved_ff(static_cast<size_t>(c.num_moe_layers), c.moe_expert_hidden_dim);
            bool any_found = false;
            for (const auto& blk : c.blocks) {
                if (blk.ffn_type != FfnType::Moe || blk.moe_ordinal < 0) continue;
                int val = -1;
                if (moe_ff_by_block_obj != nullptr) {
                    const std::string bk = std::to_string(blk.block_idx);
                    if (moe_ff_by_block_obj->contains(bk) && (*moe_ff_by_block_obj)[bk].is_number_integer()) {
                        val = (*moe_ff_by_block_obj)[bk].get<int>();
                    }
                }
                if (val <= 0 && moe_ff_by_sublayer_obj != nullptr) {
                    const int cands[2] = {blk.mixer_sublayer_idx, blk.ffn_sublayer_idx};
                    for (int sidx : cands) {
                        if (sidx < 0) continue;
                        const std::string sk = std::to_string(sidx);
                        if (moe_ff_by_sublayer_obj->contains(sk) && (*moe_ff_by_sublayer_obj)[sk].is_number_integer()) {
                            val = (*moe_ff_by_sublayer_obj)[sk].get<int>();
                            break;
                        }
                    }
                }
                if (val > 0) {
                    resolved_ff[static_cast<size_t>(blk.moe_ordinal)] = val;
                    any_found = true;
                }
            }
            if (any_found) {
                c.moe_expert_hidden_dims = std::move(resolved_ff);
            }
        }
        if (!c.moe_expert_hidden_dims.empty() && c.num_moe_layers > 0 &&
            static_cast<int>(c.moe_expert_hidden_dims.size()) != c.num_moe_layers) {
            throw std::runtime_error(
                "NemoChonkConfig: moe.expert_hidden_dims length (" +
                std::to_string(c.moe_expert_hidden_dims.size()) +
                ") does not match num_moe_layers (" + std::to_string(c.num_moe_layers) + ")");
        }
        return c;
    }

    static NemoChonkConfig parse_params_json_file(const std::string& path_or_dir) {
        return parse_params_json(path_or_dir);
    }

    static NemoChonkConfig parse_params_json(const std::string& model_dir) {
        std::string path = model_dir;
        std::error_code ec;
        if (std::filesystem::is_directory(model_dir, ec)) {
            path = model_dir + "/params.json";
        }
        std::ifstream f(path);
        if (!f.is_open()) {
            throw std::runtime_error("NemoChonkConfig: failed to open " + path);
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        return parse_params_json_string(ss.str());
    }

    static NemoChonkConfig tiny_test_config() {
        NemoChonkConfig c{};
        c.dim                         = 256;
        c.head_dim                    = 64;
        c.hidden_dim                  = 512;
        c.n_heads                     = 4;
        c.n_kv_heads                  = 1;
        c.vocab_size                  = 1024;
        c.max_position_embeddings     = 4096;
        c.hybrid_layer_pattern        = "M-ME*E";

        c.gdp_n_qk_heads              = 4;
        c.gdp_n_v_heads               = 4;
        c.gdp_qk_head_dim             = 32;
        c.gdp_v_head_dim              = 32;
        c.gdp_conv_kernel_size        = 4;
        c.gdp_num_householder         = 2;

        c.dsa_topk                    = 16;
        c.dsa_n_heads                 = 2;
        c.dsa_head_dim                = 32;

        c.moe_num_experts             = 8;
        c.moe_top_k                   = 2;
        c.moe_expert_hidden_dim       = 128;
        c.moe_num_shared_experts      = 1;
        c.moe_latent_dim              = 64;

        c.num_residuals               = 3;

        c.has_mtp                     = true;
        c.mtp_n_layers                = 1;
        c.mtp_depth                   = 2;
        c.mtp_dsa_topk                = 16;
        c.mtp_dsa_n_heads             = 2;
        c.mtp_dsa_head_dim            = 32;

        c.parse_hybrid_pattern();
        return c;
    }
};

} // namespace nemochonk
} // namespace hf
