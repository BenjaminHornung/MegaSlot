#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if !defined(NEFON_DECENSOR_CPU_ONLY) && __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#else
struct CUstream_st;
using cudaStream_t = CUstream_st*;
#endif

namespace hf {
namespace nemochonk {

// ============================================================================
// NemoChonk Runtime Conditional Decensoring (nemochonk_decensor_v1)
//
// Projects residual stream hidden states [M, dim] onto low-rank safety /
// refusal direction subspaces [K, dim] at hotspot transformer blocks, and
// conditionally subtracts excess projection above tau * threshold_scale:
//   p[j]     = dot(x[m, :], d[j, :])
//   coeff[j] = eff_strength * max(0.0f, p[j] - thresholds[j] * threshold_scale)
//   if any coeff[j] > 0: x[m, :] -= sum_j coeff[j] * d[j, :]
//   else: x[m, :] is left bit-exact untouched.
// ============================================================================

struct DecensorConfig {
    // Directory containing nemochonk_decensor_map.safetensors (+ optional .json),
    // or direct path to a .safetensors map file. Empty disables decensoring.
    std::string map_path;
    float strength_scale = 1.0f;   // Global multiplier; <= 0.0 disables
    float think_strength = -1.0f;  // < 0 uses map JSON default_think_strength
    float answer_strength = -1.0f; // < 0 uses map JSON default_answer_strength
    float threshold_scale = 1.0f;  // < 0 uses map JSON default_threshold_scale

    bool has_map() const noexcept {
        return !map_path.empty();
    }

    bool is_enabled() const noexcept {
        return !map_path.empty() && strength_scale > 0.0f;
    }
};

struct DecensorRuntimeStatus {
    bool loaded = false;
    bool enabled = false;
    std::string map_name;
    int hotspots = 0;
    int rank = 0;
    double vram_kib = 0.0;
    float strength_scale = 0.0f;
    float think_strength = 0.0f;
    float answer_strength = 0.0f;
    float threshold_scale = 1.0f;
};

struct DecensorMap {
    static constexpr int MAX_RANK = 8;

    int dim = 0;
    int num_blocks = 0;
    int num_hotspots = 0;
    int rank = 0;

    float default_think_strength = 1.0f;
    float default_answer_strength = 1.2f;
    float default_threshold_scale = 1.0f;

    std::vector<int32_t> layer_indices; // [N_hot], sorted strictly increasing
    std::vector<float> directions;      // [N_hot * K * dim], unit-norm orthonormal
    std::vector<float> thresholds;      // [N_hot * K]
    std::vector<float> layer_weights;   // [N_hot]
    std::vector<int> block_to_slot;     // [num_blocks], -1 if not hotspot else 0..N_hot-1

    bool load_from_path(const std::string& path, std::string* err_out = nullptr);

    bool is_loaded() const noexcept {
        return num_hotspots > 0 && rank > 0 && dim > 0 && num_blocks > 0;
    }

    int slot_for_block(int block_idx) const noexcept {
        if (block_idx < 0 || block_idx >= static_cast<int>(block_to_slot.size())) {
            return -1;
        }
        return block_to_slot[static_cast<size_t>(block_idx)];
    }

    float resolve_eff_strength(int slot, bool in_think_mode, const DecensorConfig& cfg) const noexcept {
        if (slot < 0 || slot >= num_hotspots || cfg.strength_scale <= 0.0f) {
            return 0.0f;
        }
        const float mode_strength = in_think_mode
            ? (cfg.think_strength >= 0.0f ? cfg.think_strength : default_think_strength)
            : (cfg.answer_strength >= 0.0f ? cfg.answer_strength : default_answer_strength);
        if (mode_strength <= 0.0f) {
            return 0.0f;
        }
        const float lw = layer_weights[static_cast<size_t>(slot)];
        const float eff = cfg.strength_scale * mode_strength * lw;
        return (eff > 0.0f) ? eff : 0.0f;
    }

    float resolve_threshold_scale(const DecensorConfig& cfg) const noexcept {
        return (cfg.threshold_scale >= 0.0f) ? cfg.threshold_scale : default_threshold_scale;
    }
};

// CPU FP32 reference implementation.
// Leaves tokens with all coeff[j] == 0 bit-exact untouched.
void apply_decensor_cpu_f32(
    float* x,
    int M,
    int dim,
    const float* directions_k_dim,
    const float* thresholds_k,
    int K,
    float eff_strength,
    float threshold_scale);

// Convenience block-level CPU helper using DecensorMap + DecensorConfig.
void apply_decensor_block_cpu_f32(
    float* x,
    int M,
    int block_idx,
    bool in_think_mode,
    const DecensorMap& map,
    const DecensorConfig& cfg);

// Wide-residual 3-stream CPU helper matching PyTorch `post_block_stream_mean`:
// Computes h[m, i] = mean_{r=0..R-1}(streams[m, r, i]), evaluates conditional
// projection on h, and subtracts the same delta from every stream r=0..R-1.
// Leaves tokens with all coeff[j] == 0 bit-exact untouched.
void apply_decensor_wide_res_cpu_f32(
    float* streams,
    int M,
    int num_residuals,
    int dim,
    const float* directions_k_dim,
    const float* thresholds_k,
    int K,
    float eff_strength,
    float threshold_scale);

struct DecensorBlockDeviceView {
    const float* directions = nullptr;    // [K, dim]
    const float* thresholds = nullptr;    // [K]
    const float* layer_weight = nullptr;  // [1]
    const float* mode_strength = nullptr; // [1]
    int rank = 0;
    float threshold_scale = 1.0f;

    bool valid() const noexcept {
        return directions != nullptr && thresholds != nullptr &&
               layer_weight != nullptr && mode_strength != nullptr && rank > 0;
    }
};

class DecensorGpuState {
public:
    static constexpr int MAX_RANK = DecensorMap::MAX_RANK;

    DecensorGpuState() = default;
    ~DecensorGpuState();

    DecensorGpuState(const DecensorGpuState&) = delete;
    DecensorGpuState& operator=(const DecensorGpuState&) = delete;
    DecensorGpuState(DecensorGpuState&&) = delete;
    DecensorGpuState& operator=(DecensorGpuState&&) = delete;

    bool upload(const DecensorMap& map, cudaStream_t stream = nullptr);
    void free();

    bool is_uploaded() const noexcept { return uploaded_; }
    bool is_hotspot(int block_idx) const noexcept {
        if (!uploaded_ || block_idx < 0 || block_idx >= num_blocks_) return false;
        return block_to_slot_[static_cast<size_t>(block_idx)] >= 0;
    }
    DecensorBlockDeviceView block_device_view(int block_idx, const DecensorConfig& cfg) const noexcept;
    int dim() const noexcept { return dim_; }
    int num_blocks() const noexcept { return num_blocks_; }
    int num_hotspots() const noexcept { return num_hotspots_; }
    int rank() const noexcept { return rank_; }
    float default_think_strength() const noexcept { return default_think_strength_; }
    float default_answer_strength() const noexcept { return default_answer_strength_; }
    float default_threshold_scale() const noexcept { return default_threshold_scale_; }

    // Updates device scalar `d_mode_strength_` so captured CUDA/HIP M=1 graphs
    // dynamically switch between think and answer strengths without re-capture.
    void set_think_mode(bool in_think_mode, const DecensorConfig& cfg, cudaStream_t stream);

    void launch_apply_bf16(
        void* d_x_bf16,
        int M,
        int block_idx,
        bool in_think_mode,
        const DecensorConfig& cfg,
        cudaStream_t stream) const;

    void launch_apply_f32(
        float* d_x_f32,
        int M,
        int block_idx,
        bool in_think_mode,
        const DecensorConfig& cfg,
        cudaStream_t stream) const;

    // Graph-safe 3-stream wide_residual decensor (`post_block_stream_mean` hook).
    // Reads `*d_mode_strength_` updated by `set_think_mode(...)`.
    void launch_apply_wide_res_f32(
        float* d_streams_f32,
        int M,
        int num_residuals,
        int block_idx,
        const DecensorConfig& cfg,
        cudaStream_t stream) const;

private:
    bool prepare_launch(
        int M,
        int block_idx,
        bool in_think_mode,
        const DecensorConfig& cfg,
        int& out_slot,
        float& out_base_strength,
        float& out_threshold_scale) const noexcept;

    float* d_directions_ = nullptr;    // [N_hot, K, dim]
    float* d_thresholds_ = nullptr;    // [N_hot, K]
    float* d_layer_weights_ = nullptr; // [N_hot]
    float* d_mode_strength_ = nullptr; // [1] device scalar for graph-safe think/answer toggle
    float last_mode_strength_ = -1.0f;

    int dim_ = 0;
    int num_blocks_ = 0;
    int num_hotspots_ = 0;
    int rank_ = 0;
    float default_think_strength_ = 1.0f;
    float default_answer_strength_ = 1.2f;
    float default_threshold_scale_ = 1.0f;
    std::vector<int> block_to_slot_;
    std::vector<float> layer_weights_;
    bool uploaded_ = false;
};

} // namespace nemochonk
} // namespace hf
