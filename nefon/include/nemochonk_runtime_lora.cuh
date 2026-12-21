#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hf {
namespace nemochonk {

// Phase-gating mode for Runtime Multi-LoRA adapters.
// Allows zero-cost conditional LoRA execution across [THINK] (Zone 1) vs Answer (Zone 2)
// without breaking CUDA/HIP graph capture or incurring LoRA FLOPs in gated-off phases.
enum class LoRAPhaseGate : uint8_t {
    All        = 0, // Active on all tokens (default)
    ThinkOnly  = 1, // Active only inside [THINK] ... (Zone 1)
    AnswerOnly = 2, // Active only outside [THINK] / after [/THINK] (Zone 2)
};

inline const char* lora_phase_gate_name(LoRAPhaseGate gate) noexcept {
    switch (gate) {
        case LoRAPhaseGate::ThinkOnly:  return "think";
        case LoRAPhaseGate::AnswerOnly: return "answer";
        case LoRAPhaseGate::All:
        default:                        return "all";
    }
}

// Device-side descriptor for a single target matrix slot in Runtime Multi-LoRA.
// Stored in a pre-allocated table `d_active_slots_[num_target_slots]`.
// Switching adapters copies a pre-built host descriptor table (a few KiB) into
// `d_active_slots_` via one cudaMemcpyAsync H2D — zero graph re-capture required.
// Base mode ("") sets `rank = 0` (and `scale = 0.0f`) on every slot so both stages
// early-exit immediately and leave `y` bit-exact untouched.
struct RuntimeLoRASlotDesc {
    const __nv_bfloat16* a = nullptr; // [rank, in_dim] row-major BF16
    const __nv_bfloat16* b = nullptr; // [out_dim, rank] row-major BF16
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;         // LoRAPhaseGate: 0=All, 1=ThinkOnly, 2=AnswerOnly
};

// Graph-safe 2-stage BF16 Runtime LoRA epilogue (CUDA + ROCm/HIP portable):
//   Stage 1: h[m, r] = desc.scale * sum_i A[r, i] * x[m, i]          (in FP32)
//   Stage 2: y[m, o] += sum_r B[o, r] * h[m, r]                      (in FP32)
//
// `tmp`: pre-allocated device scratch of at least `M * tmp_stride` floats
//        where `tmp_stride >= max_rank` across all loaded runtime adapters.
// `y_stride`: row stride of `y` in floats (0 means packed = `out_dim`).
//             Useful for strided GDP Q/K/V fused writes into packed `d_buf_qkv_`.
// `d_row_think_flags`: optional device array of `M` bytes where `flags[m] != 0`
//             means row `m` is inside [THINK] (Zone 1) and `0` means Zone 2 / Answer.
//             When `desc.phase_gate != 0`, gated-off rows early-exit before loading
//             A or B weights and leave `y` bit-exact untouched.
void launch_nemochonk_runtime_lora_add(
    const RuntimeLoRASlotDesc* d_slots,
    int slot,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_think_flags = nullptr);

} // namespace nemochonk
} // namespace hf
