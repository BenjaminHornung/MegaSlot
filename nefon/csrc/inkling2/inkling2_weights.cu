#include "inkling2_weights.cuh"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf {
namespace inkling2 {

namespace {

float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

// Load a tensor as BF16 on GPU (supports BF16 direct copy or F32->BF16 downcast).
__nv_bfloat16* load_bf16(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    auto* d_ptr = arena.alloc_typed<__nv_bfloat16>(nelems, name.c_str());

    if (info.dtype == "BF16") {
        st.copy_to_gpu(name, d_ptr, nelems * 2, stream);
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 4);
        std::vector<uint16_t> bf(nelems);
        for (size_t i = 0; i < nelems; ++i) bf[i] = f32_to_bf16_bits(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, bf.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for BF16 tensor " + name);
    }
    return d_ptr;
}

// Load a tensor as FP32 on GPU (supports F32 direct copy or BF16->F32 upcast).
float* load_f32(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    auto* d_ptr = arena.alloc_typed<float>(nelems, name.c_str());

    if (info.dtype == "F32") {
        st.copy_to_gpu(name, d_ptr, nelems * 4, stream);
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        std::vector<float> f32(nelems);
        for (size_t i = 0; i < nelems; ++i) f32[i] = bf16_bits_to_f32(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, f32.data(), nelems * 4, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for F32 tensor " + name);
    }
    return d_ptr;
}

uint8_t* load_u8(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    auto* d_ptr = arena.alloc_typed<uint8_t>(info.nbytes, name.c_str());
    st.copy_to_gpu(name, d_ptr, info.nbytes, stream);
    return d_ptr;
}

float load_scalar_f32(const SafetensorsLoader& st, const std::string& name) {
    const auto& info = st.get_info(name);
    if (info.dtype == "F32") {
        float v = 1.0f;
        st.copy_to_host(name, &v, 4);
        return v;
    } else if (info.dtype == "BF16") {
        uint16_t b = 0;
        st.copy_to_host(name, &b, 2);
        return bf16_bits_to_f32(b);
    }
    throw std::runtime_error("Inkling2Weights: unsupported scalar dtype " + info.dtype + " for " + name);
}

void load_f32_host(const SafetensorsLoader& st, const std::string& name, std::vector<float>& out) {
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    out.resize(nelems);
    if (info.dtype == "F32") {
        st.copy_to_host(name, out.data(), nelems * 4);
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        for (size_t i = 0; i < nelems; ++i) out[i] = bf16_bits_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported host F32 dtype " + info.dtype + " for " + name);
    }
}

void load_message_gate(
    const SafetensorsLoader& st,
    const std::string& prefix,
    MessageGateWeights& dst,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    dst.down_weight   = load_bf16(st, prefix + ".down_weight", arena, stream);
    dst.forget_weight = load_f32(st, prefix + ".forget_weight", arena, stream);
    dst.gain_weight   = load_f32(st, prefix + ".gain_weight", arena, stream);
}

} // namespace

void Inkling2Weights::load(const std::string& model_dir, StaticGpuArena& arena, cudaStream_t stream) {
    cfg = Inkling2Config::from_json_file(model_dir + "/config.json");

    SafetensorsLoader st;
    st.open_directory(model_dir);

    std::printf("[Inkling2Weights] Loading %d physical layers (%d logical) from %s...\n",
                cfg.num_physical_layers, cfg.num_logical_layers(), model_dir.c_str());

    // Embeddings & output head
    embed_weight    = load_bf16(st, "model.llm.embed.weight", arena, stream);
    embed_norm      = load_bf16(st, "model.llm.embed_norm.weight", arena, stream);
    final_res_query = load_f32(st, "model.llm.attn_res.output_query", arena, stream);
    final_norm      = load_bf16(st, "model.llm.norm.weight", arena, stream);
    unembed         = load_bf16(st, "model.llm.unembed.weight", arena, stream);

    // Interleave cross-pass message queries into [loop_num_layers, 4, H] ordered (q, k, v, mlp)
    const int n_loop = cfg.core_end - cfg.core_start;
    const int H = cfg.hidden_size;
    {
        std::vector<float> q_am, q_kv;
        load_f32_host(st, "model.llm.middle_cycle_cross_pass_queries", q_am);
        load_f32_host(st, "model.llm.middle_cycle_cross_pass_kv_queries", q_kv);
        std::vector<float> packed((size_t)n_loop * 4 * H, 0.0f);
        for (int i = 0; i < n_loop; ++i) {
            const float* src_q   = q_am.data() + ((size_t)i * 2 + 0) * H;
            const float* src_mlp = q_am.data() + ((size_t)i * 2 + 1) * H;
            const float* src_k   = q_kv.data() + ((size_t)i * 2 + 0) * H;
            const float* src_v   = q_kv.data() + ((size_t)i * 2 + 1) * H;
            float* dst = packed.data() + (size_t)i * 4 * H;
            std::memcpy(dst + 0 * H, src_q,   (size_t)H * sizeof(float));
            std::memcpy(dst + 1 * H, src_k,   (size_t)H * sizeof(float));
            std::memcpy(dst + 2 * H, src_v,   (size_t)H * sizeof(float));
            std::memcpy(dst + 3 * H, src_mlp, (size_t)H * sizeof(float));
        }
        cross_pass_queries = arena.alloc_typed<float>(packed.size(), "cross_pass_queries");
        HF_CUDA_CHECK(cudaMemcpyAsync(
            cross_pass_queries, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Physical layers 0..num_physical_layers-1
    layers.resize(cfg.num_physical_layers);
    for (int l = 0; l < cfg.num_physical_layers; ++l) {
        auto& lw = layers[l];
        lw.layer_idx    = l;
        lw.is_global    = !cfg.is_local_layer[l];
        lw.is_loop_core = (l >= cfg.core_start && l < cfg.core_end);

        const std::string lp = "model.llm.layers." + std::to_string(l);

        // Block attention residual queries
        if (l > 0) {
            lw.attn_res_query = load_f32(st, "model.llm.attn_res.attn_queries." + std::to_string(l), arena, stream);
        }
        lw.mlp_res_query = load_f32(st, "model.llm.attn_res.mlp_queries." + std::to_string(l), arena, stream);

        // Norms
        if (lw.is_global) {
            lw.q_input_norm = load_bf16(st, lp + ".q_input_norm.weight", arena, stream);
            lw.k_input_norm = load_bf16(st, lp + ".k_input_norm.weight", arena, stream);
            lw.v_input_norm = load_bf16(st, lp + ".v_input_norm.weight", arena, stream);
        } else {
            lw.attn_norm = load_bf16(st, lp + ".attn_norm.weight", arena, stream);
        }
        lw.mlp_norm = load_bf16(st, lp + ".mlp_norm.weight", arena, stream);

        // Attention projections
        lw.wq           = load_bf16(st, lp + ".attn.wq_du.weight", arena, stream);
        lw.wk           = load_bf16(st, lp + ".attn.wk_dv.weight", arena, stream);
        lw.wv           = load_bf16(st, lp + ".attn.wv_dv.weight", arena, stream);
        lw.wo           = load_bf16(st, lp + ".attn.wo_ud.weight", arena, stream);
        lw.gate_attn    = load_bf16(st, lp + ".attn.gate_attn.weight", arena, stream);
        lw.sink_proj    = load_bf16(st, lp + ".attn.attn_sink_proj.weight", arena, stream);
        lw.wr_du        = load_bf16(st, lp + ".attn.wr_du.weight", arena, stream);
        lw.rel_proj     = load_bf16(st, lp + ".attn.rel_logits_proj.proj", arena, stream);
        lw.q_l2_scale   = load_bf16(st, lp + ".attn.q_l2_clip.scale", arena, stream);
        lw.rel_l2_scale = load_bf16(st, lp + ".attn.rel_l2_clip.scale", arena, stream);

        // Short convolutions
        if (lw.is_global) {
            lw.k_sconv_static = load_f32(st, lp + ".attn.k_sconv.static_w", arena, stream);
            lw.k_sconv_proj   = load_bf16(st, lp + ".attn.k_sconv.weight_proj", arena, stream);
            lw.v_sconv_static = load_f32(st, lp + ".attn.v_sconv.static_w", arena, stream);
            lw.v_sconv_proj   = load_bf16(st, lp + ".attn.v_sconv.weight_proj", arena, stream);
        } else {
            lw.k_sconv_static = load_f32(st, lp + ".attn.k_sconv.weight", arena, stream);
            lw.v_sconv_static = load_f32(st, lp + ".attn.v_sconv.weight", arena, stream);
        }
        lw.attn_sconv_weight = load_f32(st, lp + ".attn_sconv.weight", arena, stream);
        lw.mlp_sconv_weight  = load_f32(st, lp + ".mlp_sconv.weight", arena, stream);

        // Cross-loop controllers
        if (lw.is_loop_core) {
            load_message_gate(st, lp + ".controllers.attn", lw.ctrl_q,   arena, stream);
            load_message_gate(st, lp + ".controllers.k",    lw.ctrl_k,   arena, stream);
            load_message_gate(st, lp + ".controllers.v",    lw.ctrl_v,   arena, stream);
            load_message_gate(st, lp + ".controllers.mlp",  lw.ctrl_mlp, arena, stream);
        }

        // MoE Router
        lw.router_weight = load_f32(st, lp + ".mlp.gate.weight", arena, stream);
        lw.router_bias   = load_f32(st, lp + ".mlp.gate.bias", arena, stream);

        // MoE Experts: detect NVFP4 (has w13_weight_amax) vs MXFP8
        const std::string ep = lp + ".mlp.experts";
        lw.is_mxfp8 = !st.has_tensor(ep + ".w13_weight_amax");
        if (!lw.is_mxfp8) {
            auto& ex = lw.nvfp4_experts;
            ex.w13_weight      = load_u8(st, ep + ".w13_weight", arena, stream);
            ex.w13_scale       = load_u8(st, ep + ".w13_weight_scale", arena, stream);
            ex.w13_amax        = load_f32(st, ep + ".w13_weight_amax", arena, stream);
            ex.w13_outer_denom = load_scalar_f32(st, ep + ".w13_weight_outer_scale_denominator");
            {
                const auto& ai = st.get_info(ep + ".w13_weight_amax");
                size_t ne = 1;
                for (int64_t d : ai.shape) ne *= size_t(d);
                ex.w13_amax_per_expert = (ne > 1);
            }

            ex.w2_weight      = load_u8(st, ep + ".w2_weight", arena, stream);
            ex.w2_scale       = load_u8(st, ep + ".w2_weight_scale", arena, stream);
            ex.w2_amax        = load_f32(st, ep + ".w2_weight_amax", arena, stream);
            ex.w2_outer_denom = load_scalar_f32(st, ep + ".w2_weight_outer_scale_denominator");
            {
                const auto& ai = st.get_info(ep + ".w2_weight_amax");
                size_t ne = 1;
                for (int64_t d : ai.shape) ne *= size_t(d);
                ex.w2_amax_per_expert = (ne > 1);
            }
        } else {
            auto& ex = lw.mxfp8_experts;
            ex.w13_weight = load_u8(st, ep + ".w13_weight", arena, stream);
            ex.w13_scale  = load_u8(st, ep + ".w13_weight_scale", arena, stream);
            ex.w2_weight  = load_u8(st, ep + ".w2_weight", arena, stream);
            ex.w2_scale   = load_u8(st, ep + ".w2_weight_scale", arena, stream);
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("[Inkling2Weights] Loaded successfully. Arena used: %.2f GiB\n",
                double(arena.used()) / (1024.0 * 1024.0 * 1024.0));
}

} // namespace inkling2
} // namespace hf
