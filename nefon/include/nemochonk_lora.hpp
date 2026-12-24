#pragma once

#include "env_compat.hpp"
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

// Parsed adapter specification from `--lora dir1:scale1,dir2:scale2`.
struct SwiftLoRASpec {
    std::string dir;
    float scale = 1.0f;
};

std::vector<SwiftLoRASpec> parse_lora_specs(
    const std::string& raw_spec,
    float default_scale = 1.0f);

// Parsed named runtime adapter specification from
// `--lora-runtime name=dir[:scale][:phase=all|think|answer],...`
// (also accepts shorthand `:all`, `:think`, `:answer` after dir or scale).
// `phase_gate` uses the same encoding as LoRAPhaseGate: 0=All, 1=ThinkOnly, 2=AnswerOnly.
struct NamedLoRASpec {
    std::string name;
    std::string dir;
    float scale = 1.0f;
    uint8_t phase_gate = 0u;
};

// Parses phase gate string ("all", "think", "think_only", "zone1", "answer", "answer_only", "zone2",
// with optional leading "phase="). Case-insensitive. Returns false if unrecognized.
bool try_parse_lora_phase_gate(const std::string& raw, uint8_t& out_gate);

const char* lora_phase_gate_cstr(uint8_t gate) noexcept;

// Pure (uncached) environment parser for Block-1 coalesced M-tiled transposed-B LoRA.
// Production callers MUST use lora_coalesced_mtiled_enabled() below so loader and
// runtime dispatcher share a single immutable process-wide decision.
inline bool parse_lora_coalesced_mtiled_env() noexcept {
    const char* v = hf::env::get("NEFON_LORA_COALESCED_MTILED");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    if (v[0] == '0' && v[1] == '\0') {
        return false;
    }
    auto ieq_char = [](char a, char b) noexcept {
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        return a == b;
    };
    if (ieq_char(v[0], 'f') && ieq_char(v[1], 'a') && ieq_char(v[2], 'l') &&
        ieq_char(v[3], 's') && ieq_char(v[4], 'e') && v[5] == '\0') {
        return false;
    }
    if (ieq_char(v[0], 'o') && ieq_char(v[1], 'f') && ieq_char(v[2], 'f') && v[3] == '\0') {
        return false;
    }
    if (ieq_char(v[0], 'n') && ieq_char(v[1], 'o') && v[2] == '\0') {
        return false;
    }
    return true;
}

// Feature gate for Block-1 coalesced M-tiled transposed-B runtime LoRA kernels.
// Cached once per process (inline static) so loader (nemochonk_lora.cpp) and
// runtime dispatcher (nemochonk_runtime_lora.cu) share the exact same decision
// and can never mismatch mid-process.
// Defaults to true (1). Set NEFON_LORA_COALESCED_MTILED=0 (or MEGASLOT_*) to revert
// byte-identically to the legacy [out_dim, rank] B layout and kernels.
inline bool lora_coalesced_mtiled_enabled() noexcept {
    static const bool cached = parse_lora_coalesced_mtiled_env();
    return cached;
}

std::vector<NamedLoRASpec> parse_named_lora_specs(
    const std::string& raw_spec,
    float default_scale = 1.0f);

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
        std::vector<float> b; // [rank, out_dim] when b_transposed; [out_dim, rank] legacy
        bool b_transposed = false;
    };

    SwiftLoRAAdapter() = default;
    SwiftLoRAAdapter(const SwiftLoRAAdapter&) = delete;
    SwiftLoRAAdapter& operator=(const SwiftLoRAAdapter&) = delete;
    SwiftLoRAAdapter(SwiftLoRAAdapter&& other) noexcept;
    SwiftLoRAAdapter& operator=(SwiftLoRAAdapter&& other) noexcept;

    int r = 0;
    float alpha = 0.0f;
    bool use_rslora = false;
    float user_scale = 1.0f;
    float effective_scale = 0.0f;
    bool is_int8_quantized = false;

    void load(
        const std::string& adapter_dir,
        const NemoChonkConfig& cfg,
        float user_lora_scale = 1.0f,
        bool allow_gdp = false);

    void clear();

    bool empty() const { return targets_.empty(); }
    size_t num_targets() const { return targets_.size(); }
    const std::vector<TargetPair>& targets() const noexcept { return targets_; }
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
        const std::unordered_map<std::string, std::string>* module_to_ckpt = nullptr,
        bool allow_gdp = false);

private:
    friend struct SwiftLoRAStack;

    void mark_applied(size_t idx) const;

    std::vector<TargetPair> targets_;
    std::unordered_map<std::string, size_t> index_by_name_;
    mutable std::vector<uint8_t> applied_flags_;
    mutable std::mutex applied_mtx_;
};

// Multi-LoRA stack that folds all matching adapters in order in a single FP32
// accumulation pass (W_f32 += sum_a scale_a * (B_a @ A_a)) before rounding once.
struct SwiftLoRAStack {
    std::vector<SwiftLoRAAdapter> adapters;

    void clear();
    bool empty() const { return adapters.empty(); }
    size_t size() const { return adapters.size(); }
    size_t num_targets() const;
    size_t applied_count() const;
    bool has_target(const std::string& mistral_weight_name) const;

    bool load_all(
        const std::vector<SwiftLoRASpec>& specs,
        const NemoChonkConfig& cfg,
        std::string* err_out = nullptr);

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

    bool verify_all_applied(std::string* err_out = nullptr) const;

private:
    bool fold_impl(
        const std::string& mistral_weight_name,
        int dtype_kind,
        void* dst_buf,
        int out_dim,
        int in_dim,
        int num_threads) const;
};

} // namespace nemochonk
} // namespace hf
