#pragma once

#include "nemochonk_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

// Load-time Swift-LoRA / rsLoRA adapter for NemoChonk (Mistral-5 hybrid GDP + DSA + Latent-MoE).
//
// Reads <adapter_dir>/swift_lora_config.json (or adapter_config.json) and
// <adapter_dir>/adapter_model.safetensors strictly on CPU (no CUDA/HIP context required),
// validates 0x GDP and 0x MXFP4 routed-expert targets, maps PyTorch or Mistral-5 keys via
// NemoChonkConfig::hybrid_layer_pattern, and folds W += scale * (B @ A) into BF16/F16/F32
// host weight buffers before MXFP8 quantization and GPU upload.
struct SwiftLoRAAdapter {
    struct TargetPair {
        std::string mistral_weight_name;
        int out_dim = 0;
        int in_dim = 0;
        int rank = 0;
        std::vector<float> a; // [rank, in_dim] row-major FP32
        std::vector<float> b; // [out_dim, rank] row-major FP32
    };

    int r = 0;
    float alpha = 0.0f;
    bool use_rslora = true;
    float user_scale = 1.0f;
    float effective_scale = 0.0f;

    void load(
        const std::string& adapter_dir,
        const NemoChonkConfig& cfg,
        float user_lora_scale = 1.0f);

    void clear();

    bool empty() const { return targets_.empty(); }
    size_t num_targets() const { return targets_.size(); }
    size_t applied_count() const;

    bool has_target(const std::string& mistral_weight_name) const;
    const TargetPair* find_target(const std::string& mistral_weight_name) const;

    // Folds W[o, i] = bf16(f32(W[o, i]) + effective_scale * sum_k B[o, k] * A[k, i]) in FP32.
    // Returns false immediately (0 cost) if mistral_weight_name has no LoRA target.
    bool fold_into_bf16(
        const std::string& mistral_weight_name,
        uint16_t* w_bf16,
        int out_dim,
        int in_dim,
        int num_threads = 0) const;

    bool fold_into_f16(
        const std::string& mistral_weight_name,
        uint16_t* w_f16,
        int out_dim,
        int in_dim,
        int num_threads = 0) const;

    bool fold_into_f32(
        const std::string& mistral_weight_name,
        float* w_f32,
        int out_dim,
        int in_dim,
        int num_threads = 0) const;

    std::vector<std::string> unconsumed_targets() const;
    void verify_all_applied() const;

    static std::string canonicalize_target_key(
        const std::string& raw_base_key,
        const NemoChonkConfig& cfg,
        const std::unordered_map<std::string, std::string>* module_to_ckpt = nullptr);

private:
    void mark_applied(size_t idx) const;

    std::vector<TargetPair> targets_;
    std::unordered_map<std::string, size_t> index_by_name_;
    mutable std::vector<uint8_t> applied_flags_;
    mutable std::mutex applied_mtx_;
};

} // namespace nemochonk
} // namespace hf
