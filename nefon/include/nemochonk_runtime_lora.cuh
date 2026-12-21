#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hf {
namespace nemochonk {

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
};

// Graph-safe 2-stage BF16 Runtime LoRA epilogue (CUDA + ROCm/HIP portable):
//   Stage 1: h[m, r] = desc.scale * sum_i A[r, i] * x[m, i]          (in FP32)
//   Stage 2: y[m, o] += sum_r B[o, r] * h[m, r]                      (in FP32)
//
// `tmp`: pre-allocated device scratch of at least `M * tmp_stride` floats
//        where `tmp_stride >= max_rank` across all loaded runtime adapters.
// `y_stride`: row stride of `y` in floats (0 means packed = `out_dim`).
//             Useful for strided GDP Q/K/V fused writes into packed `d_buf_qkv_`.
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
    int y_stride = 0);

} // namespace nemochonk
} // namespace hf
