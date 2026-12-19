#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf {
namespace muse_glimmer {

// Runtime architectural configuration parsed from GGUF metadata
// (general.architecture = "muse-glimmer", e.g. Muse-Glimmer-1.5-30B-INT4-Q4_K).
struct MuseGlimmerConfig {
    std::string name              = "Muse-Glimmer-1.5-30B";
    int num_layers                = 52;
    int hidden_size               = 6656;
    int intermediate_size         = 19968;
    int num_heads                 = 32;
    int num_kv_heads              = 2;
    int head_dim                  = 128;
    int vocab_size                = 202048;
    int context_length            = 1048576;

    int rope_dim                  = 128;
    float rope_theta              = 500000.0f;
    float rope_theta_swa          = 500000.0f;
    float rms_norm_eps            = 1e-5f;

    int sliding_window            = 2048;
    float logit_scale             = 0.1961161345243454f; // 1 / sqrt(26)
    float final_logit_softcapping = 20.0f;

    int64_t bos_token_id          = 200000;
    int64_t eos_token_id          = 200001;
    int64_t eot_token_id          = 200008;

    // Per-layer flag: true = local SWA (with RoPE), false = global causal (NoPE).
    std::vector<uint8_t> is_swa_layer;
    int num_swa_layers            = 39;
    int num_global_layers         = 13;

    int q_dim() const { return num_heads * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }
    int q_per_kv() const { return num_heads / num_kv_heads; }

    bool is_swa(int l) const {
        if (l >= 0 && l < static_cast<int>(is_swa_layer.size())) {
            return is_swa_layer[static_cast<size_t>(l)] != 0;
        }
        return (l % 4) != 3;
    }

    static MuseGlimmerConfig from_gguf(const GgufLoader& gguf) {
        MuseGlimmerConfig c;
        const std::string arch = gguf.get_string("general.architecture", "");
        if (arch != "muse-glimmer") {
            throw std::runtime_error("MuseGlimmerConfig: expected general.architecture='muse-glimmer', got '" + arch + "'");
        }
        c.name                    = gguf.get_string("general.name", c.name);
        c.num_layers              = static_cast<int>(gguf.get_int("muse-glimmer.block_count", 52));
        c.hidden_size             = static_cast<int>(gguf.get_int("muse-glimmer.embedding_length", 6656));
        c.intermediate_size       = static_cast<int>(gguf.get_int("muse-glimmer.feed_forward_length", 19968));
        c.num_heads               = static_cast<int>(gguf.get_int("muse-glimmer.attention.head_count", 32));
        c.num_kv_heads            = static_cast<int>(gguf.get_int("muse-glimmer.attention.head_count_kv", 2));
        c.head_dim                = static_cast<int>(gguf.get_int("muse-glimmer.attention.key_length", 128));
        c.vocab_size              = static_cast<int>(gguf.get_int("muse-glimmer.vocab_size", 202048));
        c.context_length          = static_cast<int>(gguf.get_int("muse-glimmer.context_length", 1048576));

        c.rope_dim                = static_cast<int>(gguf.get_int("muse-glimmer.rope.dimension_count", c.head_dim));
        c.rope_theta              = static_cast<float>(gguf.get_float("muse-glimmer.rope.freq_base", 500000.0));
        c.rope_theta_swa          = static_cast<float>(gguf.get_float("muse-glimmer.rope.freq_base_swa", c.rope_theta));
        c.rms_norm_eps            = static_cast<float>(gguf.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));

        c.sliding_window          = static_cast<int>(gguf.get_int("muse-glimmer.attention.sliding_window", 2048));
        c.logit_scale             = static_cast<float>(gguf.get_float("muse-glimmer.logit_scale", 0.1961161345243454));
        c.final_logit_softcapping = static_cast<float>(gguf.get_float("muse-glimmer.final_logit_softcapping", 20.0));

        c.bos_token_id            = gguf.get_int("tokenizer.ggml.bos_token_id", 200000);
        c.eos_token_id            = gguf.get_int("tokenizer.ggml.eos_token_id", 200001);
        c.eot_token_id            = gguf.get_int("tokenizer.ggml.eot_token_id", 200008);

        if (gguf.has_tensor("token_embd.weight")) {
            const auto& ti = gguf.get_tensor("token_embd.weight");
            if (ti.dims.size() >= 2) {
                c.vocab_size = static_cast<int>(ti.dims[1]);
            }
        }

        const auto swa_pat = gguf.get_int_array("muse-glimmer.attention.sliding_window_pattern");
        c.is_swa_layer.resize(static_cast<size_t>(c.num_layers), 0);
        c.num_swa_layers = 0;
        c.num_global_layers = 0;
        for (int l = 0; l < c.num_layers; ++l) {
            const bool swa = (l < static_cast<int>(swa_pat.size()))
                                 ? (swa_pat[static_cast<size_t>(l)] != 0)
                                 : ((l % 4) != 3);
            c.is_swa_layer[static_cast<size_t>(l)] = swa ? 1 : 0;
            if (swa) ++c.num_swa_layers;
            else ++c.num_global_layers;
        }
        return c;
    }
};

} // namespace muse_glimmer
} // namespace hf
