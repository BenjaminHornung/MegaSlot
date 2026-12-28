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

// Pure (uncached) opt-in environment parser for W7-16 native INT8 device-ready staging.
// Honors MEGASLOT_LORA_INT8_DEVICE first, then NEFON_LORA_INT8_DEVICE via hf::env::get().
// Default is false (0): 100% byte-identical to existing W7-5 FP32 dequantized loading.
// Strict opt-in: returns true only for "1", "true", "on", "yes" (case-insensitive).
inline bool parse_lora_int8_opt_in(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    auto ieq_char = [](char a, char b) noexcept {
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        return a == b;
    };
    if (v[0] == '1' && v[1] == '\0') return true;
    if (ieq_char(v[0], 't') && ieq_char(v[1], 'r') && ieq_char(v[2], 'u') &&
        ieq_char(v[3], 'e') && v[4] == '\0') return true;
    if (ieq_char(v[0], 'o') && ieq_char(v[1], 'n') && v[2] == '\0') return true;
    if (ieq_char(v[0], 'y') && ieq_char(v[1], 'e') && ieq_char(v[2], 's') && v[3] == '\0') return true;
    return false;
}

inline bool parse_lora_int8_device_env() noexcept {
    return parse_lora_int8_opt_in(hf::env::get("NEFON_LORA_INT8_DEVICE"));
}

inline bool auto_int8_requested() noexcept {
    return parse_lora_int8_opt_in(hf::env::get("NEFON_LORA_AUTO_INT8"));
}

inline bool lora_int8_device_enabled() noexcept {
    static const bool cached = parse_lora_int8_device_env();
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
        // Pure POD/STL INT8 device-staging payload (NO JsonValue; safe for hipcc/.cuh TUs).
        // Stages packed adapters or opt-in boot-time conversion for device upload.
        enum class Int8BScaleMode : uint8_t {
            PerRank  = 0, // [int8_ranks]
            PerRow   = 1, // [out_dim]
            PerGroup = 2, // [out_dim, int8_ranks / rank_group_size]
            // W60A: per-rank scales are identity (1.0) and the real scales are the FP32 per-`scale_group`
            // sidecars below (A along in_dim, B along out_dim). Only group-aware consumers may read it; an
            // older caller rejects it because the mode is not PerRank and falls back to BF16.
            PerRankGroup128 = 3,
        };

        struct Int8Payload {
            int rank = 0;
            int out_dim = 0;
            int in_dim = 0;
            int bf16_ranks = 0;
            int int8_ranks = 0;
            Int8BScaleMode b_scale_mode = Int8BScaleMode::PerRank;
            int rank_group_size = 0; // 0 for PerRank/PerRow, e.g. 32 for PerGroup
            bool wht_rotated = false;
            bool populated = false;

            // Compact INT8 cold payload (original shapes: A [int8_ranks, in_dim],
            // B [out_dim, int8_ranks] row-major).
            std::vector<int8_t>   a_q8;
            std::vector<uint16_t> a_scales_f16;
            std::vector<int8_t>   b_q8;
            std::vector<uint16_t> b_scales_f16;

            // Optional exact FP32 scale sidecars when safetensors provides F32 scales
            // (~0.07% overhead) for lossless CPU fallback fold_into_* dequantization.
            std::vector<float>    a_scales_f32;
            std::vector<float>    b_scales_f32;

            // W60A (NEFON_LORA_AUTO_INT8 group scales): one FP32 scale per `scale_group`-wide slice of every
            // A row (along in_dim) and every B rank column (along out_dim). Empty while scale_group == 0; when
            // set, a/b_scales above are identity (1.0) and b_scale_mode == PerRankGroup128.
            std::vector<float>    a_group_scales_f32;   // [int8_ranks * ceil(in_dim / scale_group)]
            std::vector<float>    b_group_scales_f32;   // [int8_ranks * ceil(out_dim / scale_group)]
            int scale_group = 0;                        // 0 = per-rank scales only; else the group width (128)

            // Optional Dual-INT8 top-32 residual (group 0):
            // b_hi_q8 [out_dim, 32], b_hi_scales_f16 [out_dim]
            // (maps to v7_rdna3::K1sSudot4Params::B_lo_q8 / B_lo_sc_f16).
            std::vector<int8_t>   b_hi_q8;
            std::vector<uint16_t> b_hi_scales_f16;

            // Optional sensitivity-sliced BF16 hot ranks (empty for pure int8_per_rank).
            std::vector<int32_t>  rank_order;
            std::vector<uint16_t> a_hot_bf16;
            std::vector<uint16_t> b_hot_bf16;

            bool valid() const noexcept {
                if (!populated || rank <= 0 || out_dim <= 0 || in_dim <= 0) return false;
                if (bf16_ranks < 0 || int8_ranks < 0 || bf16_ranks + int8_ranks != rank) return false;
                if (bf16_ranks > 0) {
                    if (rank_order.size() != static_cast<size_t>(rank)) return false;
                    if (a_hot_bf16.size() != static_cast<size_t>(bf16_ranks) * static_cast<size_t>(in_dim)) return false;
                    if (b_hot_bf16.size() != static_cast<size_t>(out_dim) * static_cast<size_t>(bf16_ranks)) return false;
                }
                if (int8_ranks > 0) {
                    const size_t a_need = static_cast<size_t>(int8_ranks) * static_cast<size_t>(in_dim);
                    const size_t b_need = static_cast<size_t>(out_dim) * static_cast<size_t>(int8_ranks);
                    if (a_q8.size() != a_need || b_q8.size() != b_need) return false;
                    if (a_scales_f16.size() != static_cast<size_t>(int8_ranks)) return false;
                    size_t b_sc_need = 0u;
                    if (b_scale_mode == Int8BScaleMode::PerRank) {
                        b_sc_need = static_cast<size_t>(int8_ranks);
                    } else if (b_scale_mode == Int8BScaleMode::PerRow) {
                        b_sc_need = static_cast<size_t>(out_dim);
                    } else if (b_scale_mode == Int8BScaleMode::PerGroup) {
                        if (rank_group_size <= 0 || (int8_ranks % rank_group_size) != 0) return false;
                        b_sc_need = static_cast<size_t>(out_dim) * static_cast<size_t>(int8_ranks / rank_group_size);
                    } else if (b_scale_mode == Int8BScaleMode::PerRankGroup128) {
                        b_sc_need = static_cast<size_t>(int8_ranks);
                        if (scale_group <= 0) return false;
                        const size_t a_groups = (static_cast<size_t>(in_dim) + static_cast<size_t>(scale_group) - 1u) /
                                                static_cast<size_t>(scale_group);
                        const size_t b_groups = (static_cast<size_t>(out_dim) + static_cast<size_t>(scale_group) - 1u) /
                                                static_cast<size_t>(scale_group);
                        if (a_group_scales_f32.size() != static_cast<size_t>(int8_ranks) * a_groups) return false;
                        if (b_group_scales_f32.size() != static_cast<size_t>(int8_ranks) * b_groups) return false;
                    } else {
                        return false;
                    }
                    if (b_scales_f16.size() != b_sc_need) return false;
                    if (!a_scales_f32.empty() && a_scales_f32.size() != a_scales_f16.size()) return false;
                    if (!b_scales_f32.empty() && b_scales_f32.size() != b_scales_f16.size()) return false;
                }
                if (!b_hi_q8.empty() || !b_hi_scales_f16.empty()) {
                    if (b_hi_scales_f16.size() != static_cast<size_t>(out_dim)) return false;
                    const size_t hi_grp = (rank_group_size > 0) ? static_cast<size_t>(rank_group_size) : 32u;
                    if (b_hi_q8.size() != static_cast<size_t>(out_dim) * hi_grp) return false;
                }
                return true;
            }

            size_t payload_bytes() const noexcept {
                return a_q8.size()
                     + a_scales_f16.size() * sizeof(uint16_t)
                     + b_q8.size()
                     + b_scales_f16.size() * sizeof(uint16_t)
                     + b_hi_q8.size()
                     + b_hi_scales_f16.size() * sizeof(uint16_t)
                     + rank_order.size() * sizeof(int32_t)
                     + a_hot_bf16.size() * sizeof(uint16_t)
                     + b_hot_bf16.size() * sizeof(uint16_t)
                     + a_group_scales_f32.size() * sizeof(float)
                     + b_group_scales_f32.size() * sizeof(float);
            }

            void clear() noexcept {
                *this = Int8Payload{};
            }
        };

        std::string mistral_weight_name;
        int out_dim = 0;
        int in_dim = 0;
        int rank = 0;
        float scale = 0.0f; // Per-module effective scale (includes user_scale)
        std::vector<float> a; // [rank, in_dim] row-major FP32 (empty when device_int8_staged)
        std::vector<float> b; // [rank, out_dim] when b_transposed; [out_dim, rank] legacy (empty when device_int8_staged)
        bool b_transposed = false;
        Int8Payload int8_payload;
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
    bool device_int8_staged = false;
    bool is_mixed_rank = false;

    void load(
        const std::string& adapter_dir,
        const NemoChonkConfig& cfg,
        float user_lora_scale = 1.0f,
        bool allow_gdp = false);

    // Call before publishing the runtime cassette, after checking auto_int8_requested().
    // Validates all targets before replacing dense weights. Existing compact targets are kept.
    // W60A: group128=true additionally stores FP32 per-128-group scales (A along in_dim, B along out_dim) and
    // tags the payload PerRankGroup128, which the per-rank runtime path refuses until it uploads the groups.
    void quantize_loaded_targets_to_int8(bool group128 = false);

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
