#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf {
namespace qwen4exp {

// Runtime architectural configuration parsed from GGUF metadata (general.architecture = "qwen4exp",
// e.g. Qwen3.8-Flash-Next 125B-A6B + 51B PLE N-gram table).
struct Qwen4ExpConfig {
    int num_layers          = 48;
    int hidden_size         = 2560;
    int vocab_size          = 248320;
    int context_length      = 262144;
    float rms_norm_eps      = 1e-6f;

    // Gated Residual (Hyper-Connections, 4 parallel streams)
    int hc_mult             = 4;
    int hc_rank             = 320;
    int hc_flat_dim() const { return hc_mult * hidden_size; } // 10240

    // MoE (512 routed experts, top-10 + 1 always-active shared expert)
    int num_experts         = 512;
    int top_k               = 10;
    int moe_intermediate    = 640;
    int shared_intermediate = 640;

    // Gated DeltaNet (36 layers: l % full_attention_interval != full_attention_interval - 1)
    int full_attention_interval = 4;
    int gdn_num_k_heads     = 16;
    int gdn_num_v_heads     = 48;
    int gdn_head_dim        = 128;
    int gdn_conv_k          = 4;
    int gdn_k_dim() const { return gdn_num_k_heads * gdn_head_dim; }         // 2048
    int gdn_v_dim() const { return gdn_num_v_heads * gdn_head_dim; }         // 6144
    int gdn_qkv_dim() const { return 2 * gdn_k_dim() + gdn_v_dim(); }        // 10240
    int gdn_v_per_k() const { return gdn_num_v_heads / gdn_num_k_heads; }    // 3
    int gdn_conv_state_len() const { return gdn_conv_k - 1; }                // 3

    // Qwen Sparse Attention (12 layers: compress_ratios[l] > 0)
    int qsa_num_q_heads     = 24;
    int qsa_num_kv_heads    = 2;
    int qsa_head_dim        = 256;
    int qsa_rope_dim        = 64;
    float qsa_rope_theta    = 10000000.0f;
    int qsa_q_per_kv() const { return qsa_num_q_heads / qsa_num_kv_heads; }  // 12
    int qsa_q_out_dim() const { return qsa_num_q_heads * qsa_head_dim * 2; } // 12288 (Q + gate)
    int qsa_kv_out_dim() const { return qsa_num_kv_heads * qsa_head_dim; }   // 512
    int qsa_o_in_dim() const { return qsa_num_q_heads * qsa_head_dim; }      // 6144

    // QSA Block Indexer
    int idx_q_heads         = 4;
    int idx_k_heads         = 1;
    int idx_head_dim        = 128;
    int idx_compress        = 4;
    int idx_budget          = 2048;
    int idx_topk_blocks() const { return idx_budget / idx_compress; }        // 512
    int qsa_sparse_threshold() const { return idx_compress * idx_topk_blocks() + (idx_compress - 1); } // 2051

    // Per-Layer / N-gram Embedding (PLE)
    int ple_layer_idx       = 1;
    int ple_ngram_size      = 3;
    int ple_heads_per_ngram = 8;
    int ple_head_dim        = 160;
    int ple_conv_k          = 4;
    int64_t ple_eos_id      = 248044;
    int64_t ple_image_id    = 248056;
    std::vector<int64_t> ple_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;
    int ple_num_heads() const { return (ple_ngram_size - 1) * ple_heads_per_ngram; } // 16
    int ple_embed_dim() const { return ple_num_heads() * ple_head_dim; }             // 2560
    int ple_conv_dilation() const { return ple_ngram_size; }                         // 3
    int ple_conv_state_len() const { return (ple_conv_k - 1) * ple_conv_dilation(); } // 9

    // Per-layer classification
    std::vector<int> compress_ratios; // 0 = GDN, >0 = QSA (typically 4)
    int num_qsa_layers = 12;
    int num_gdn_layers = 36;
    std::vector<int> layer_ordinal;   // index into QSA or GDN state arrays

    bool is_qsa_layer(int l) const {
        return (l >= 0 && l < static_cast<int>(compress_ratios.size()))
                   ? (compress_ratios[l] > 0)
                   : ((l % full_attention_interval) == (full_attention_interval - 1));
    }

    static Qwen4ExpConfig from_gguf(const GgufLoader& gguf) {
        Qwen4ExpConfig c;
        const std::string arch = gguf.get_string("general.architecture", "");
        if (arch != "qwen4exp") {
            throw std::runtime_error("Qwen4ExpConfig: expected general.architecture='qwen4exp', got '" + arch + "'");
        }
        c.num_layers              = static_cast<int>(gguf.get_int("qwen4exp.block_count", 48));
        c.hidden_size             = static_cast<int>(gguf.get_int("qwen4exp.embedding_length", 2560));
        c.context_length          = static_cast<int>(gguf.get_int("qwen4exp.context_length", 262144));
        c.rms_norm_eps            = static_cast<float>(gguf.get_float("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));

        c.hc_mult                 = static_cast<int>(gguf.get_int("qwen4exp.hyper_connection.count", 4));
        c.hc_rank                 = static_cast<int>(gguf.get_int("qwen4exp.hyper_connection.low_rank", 320));

        c.num_experts             = static_cast<int>(gguf.get_int("qwen4exp.expert_count", 512));
        c.top_k                   = static_cast<int>(gguf.get_int("qwen4exp.expert_used_count", 10));
        c.moe_intermediate        = static_cast<int>(gguf.get_int("qwen4exp.expert_feed_forward_length", 640));
        c.shared_intermediate     = static_cast<int>(gguf.get_int("qwen4exp.expert_shared_feed_forward_length", 640));

        c.full_attention_interval = static_cast<int>(gguf.get_int("qwen4exp.full_attention_interval", 4));
        c.gdn_num_k_heads         = static_cast<int>(gguf.get_int("qwen4exp.ssm.group_count", 16));
        c.gdn_num_v_heads         = static_cast<int>(gguf.get_int("qwen4exp.ssm.time_step_rank", 48));
        c.gdn_head_dim            = static_cast<int>(gguf.get_int("qwen4exp.ssm.state_size", 128));
        c.gdn_conv_k              = static_cast<int>(gguf.get_int("qwen4exp.ssm.conv_kernel", 4));

        c.qsa_num_q_heads         = static_cast<int>(gguf.get_int("qwen4exp.attention.head_count", 24));
        c.qsa_num_kv_heads        = static_cast<int>(gguf.get_int("qwen4exp.attention.head_count_kv", 2));
        c.qsa_head_dim            = static_cast<int>(gguf.get_int("qwen4exp.attention.key_length", 256));
        c.qsa_rope_dim            = static_cast<int>(gguf.get_int("qwen4exp.rope.dimension_count", 64));
        c.qsa_rope_theta          = static_cast<float>(gguf.get_float("qwen4exp.rope.freq_base", 10000000.0));

        c.idx_q_heads             = static_cast<int>(gguf.get_int("qwen4exp.attention.indexer.head_count", 4));
        c.idx_head_dim            = static_cast<int>(gguf.get_int("qwen4exp.attention.indexer.key_length", 128));
        c.idx_budget              = static_cast<int>(gguf.get_int("qwen4exp.attention.indexer.top_k", 2048));

        auto ple_layers           = gguf.get_int_array("qwen4exp.ple.layers");
        c.ple_layer_idx           = ple_layers.empty() ? 1 : static_cast<int>(ple_layers[0]);
        c.ple_ngram_size          = static_cast<int>(gguf.get_int("qwen4exp.ple.ngram_size", 3));
        c.ple_heads_per_ngram     = static_cast<int>(gguf.get_int("qwen4exp.ple.heads_per_ngram", 8));
        c.ple_head_dim            = static_cast<int>(gguf.get_int("qwen4exp.embedding_length_per_layer_input", 160));
        c.ple_conv_k              = static_cast<int>(gguf.get_int("qwen4exp.ple.conv_kernel", 4));
        c.ple_eos_id              = gguf.get_int("qwen4exp.ple.eos_token_id", 248044);
        c.ple_image_id            = gguf.get_int("qwen4exp.ple.image_token_id", 248056);
        c.ple_multipliers         = gguf.get_int_array("qwen4exp.ple.layer_multipliers");
        c.ple_head_offsets        = gguf.get_int_array("qwen4exp.ple.head_offsets");
        c.ple_head_vocab_sizes    = gguf.get_int_array("qwen4exp.ple.head_vocab_sizes");

        if (gguf.has_tensor("token_embd.weight")) {
            const auto& ti = gguf.get_tensor("token_embd.weight");
            if (ti.dims.size() >= 2) c.vocab_size = static_cast<int>(ti.dims[1]);
        }

        auto cr = gguf.get_int_array("qwen4exp.attention.compress_ratios");
        c.compress_ratios.resize(static_cast<size_t>(c.num_layers), 0);
        c.layer_ordinal.resize(static_cast<size_t>(c.num_layers), 0);
        int qsa_ord = 0, gdn_ord = 0;
        for (int l = 0; l < c.num_layers; ++l) {
            int r = (l < static_cast<int>(cr.size())) ? static_cast<int>(cr[l])
                                                     : (((l % c.full_attention_interval) == (c.full_attention_interval - 1)) ? 4 : 0);
            c.compress_ratios[l] = r;
            if (r > 0) {
                c.idx_compress = r;
                c.layer_ordinal[l] = qsa_ord++;
            } else {
                c.layer_ordinal[l] = gdn_ord++;
            }
        }
        c.num_qsa_layers = qsa_ord;
        c.num_gdn_layers = gdn_ord;
        return c;
    }
};

} // namespace qwen4exp
} // namespace hf
