#pragma once

#include "env_compat.hpp"

#if !defined(NEFON_RUNTIME_LORA_CPU_ONLY) && \
    (defined(__CUDACC__) || defined(__HIPCC__) || defined(NEFON_USE_HIP) || \
     (__has_include(<cuda_runtime.h>) && __has_include(<cuda_bf16.h>)))
#define NEFON_RUNTIME_LORA_HAS_GPU_HEADERS 1
#else
#define NEFON_RUNTIME_LORA_HAS_GPU_HEADERS 0
#endif

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
#include "prefix_hash.hpp"
#include "prefix_ring_cache.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {

// Pure (uncached) environment parser for P2-B fused vertical 3-slot Runtime LoRA.
// Honors MEGASLOT_LORA_FUSED_MULTISLOT over NEFON_LORA_FUSED_MULTISLOT via hf::env::get().
// Defaults to true (1). Production callers MUST use lora_fused_multislot_enabled().
inline bool parse_lora_fused_multislot_env() noexcept {
    const char* v = hf::env::get("NEFON_LORA_FUSED_MULTISLOT");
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

// Process-wide cached feature gate for fused vertical 3-slot Runtime LoRA
// (Slot 0 + Slot 1 + Slot 2 in one Stage-1 + one Stage-2 kernel pair per target).
// Defaults to true (1). Set NEFON_LORA_FUSED_MULTISLOT=0 (or MEGASLOT_*) to revert
// byte-identically to 3 sequential single-slot launches.
inline bool lora_fused_multislot_enabled() noexcept {
    static const bool cached = parse_lora_fused_multislot_env();
    return cached;
}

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

// Live reversible Slot 0 (OPSDC) scalar bounds.
constexpr float kSlot0AlphaMin = 0.0f;
constexpr float kSlot0AlphaMax = 1.15f;
constexpr size_t kDefaultLoraHotPoolMiB = 128;
constexpr size_t kMaxLoraHotPoolMiB = 1024;

inline float clamp_slot0_alpha(float alpha) noexcept {
    if (!std::isfinite(alpha) || alpha <= 0.0f) return 0.0f;
    return (alpha > kSlot0AlphaMax) ? kSlot0AlphaMax : alpha;
}

inline bool is_valid_slot0_alpha(float alpha) noexcept {
    return std::isfinite(alpha) && alpha >= kSlot0AlphaMin && alpha <= kSlot0AlphaMax;
}

// Quantize alpha0 in [0.0, 1.15] to milli-alpha [0..1150] for cache/prefix fingerprinting.
inline uint32_t quantize_slot0_alpha_u32(float alpha) noexcept {
    const float c = clamp_slot0_alpha(alpha);
    if (c == 0.0f) return 0u;
    const long q = std::lround(static_cast<double>(c) * 1000.0);
    return static_cast<uint32_t>(std::clamp<long>(q, 0L, 1150L));
}

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
// Combined adapter prefix-cache fingerprint over the full tuple:
//   (slot0_id, quantized_alpha0, slot1_id, slot2_id[, decensor_hash])
// When quantized_alpha0 == 0, Slot 0 contributes exact 0.0 (bit-exact Base parity),
// so slot0_eff hashes identically to unloaded Base. Order-sensitive BLAKE3 chain prevents
// aliasing across slots or alpha toggles (e.g. 0.0 vs 1.0 vs 0.85).
inline Hash128 combine_3slot_adapter_hash(
    const Hash128& slot0_content_hash,
    float slot0_alpha,
    const Hash128& slot1_hash,
    const Hash128& slot2_hash) noexcept
{
    const uint32_t q_alpha0 = quantize_slot0_alpha_u32(slot0_alpha);
    const Hash128 eff_s0 = (q_alpha0 == 0u) ? Hash128{} : slot0_content_hash;
    if (q_alpha0 == 0u &&
        slot1_hash.hi == 0u && slot1_hash.lo == 0u &&
        slot2_hash.hi == 0u && slot2_hash.lo == 0u) {
        return Hash128{};
    }
    const int64_t words[8] = {
        static_cast<int64_t>(eff_s0.hi),
        static_cast<int64_t>(eff_s0.lo),
        static_cast<int64_t>(q_alpha0),
        static_cast<int64_t>(0x33534C4F54ULL), // "3SLOT" domain tag
        static_cast<int64_t>(slot1_hash.hi),
        static_cast<int64_t>(slot1_hash.lo),
        static_cast<int64_t>(slot2_hash.hi),
        static_cast<int64_t>(slot2_hash.lo),
    };
    return hf::blake3_128_chain(Hash128{}, words, 8);
}
#endif

struct Slot0Status {
    bool loaded = false;
    std::string name;
    float alpha = 0.0f;
    double vram_mib = 0.0;
};

struct Slot1Status {
    bool loaded = false;
    std::string name;
    float scale = 0.0f;
    double vram_mib = 0.0;
};

struct Slot2Status {
    std::string active;
    std::string pinned;
    double hotpool_mib = 0.0;
    size_t hotpool_cap_mib = kDefaultLoraHotPoolMiB;
    std::vector<std::string> adapters;
};

struct HotPoolPlan {
    size_t cap_bytes = 0;
    size_t used_bytes = 0;
    int resident_count = 0;
    std::vector<bool> resident;
};

// Pure budget accounting for the Slot-2 VRAM hot-pool (cap clamped to [0, 1024] MiB).
inline HotPoolPlan plan_slot2_hotpool(
    const std::vector<size_t>& adapter_weight_bytes,
    size_t cap_mib = kDefaultLoraHotPoolMiB) noexcept
{
    HotPoolPlan p;
    const size_t clamped_mib = std::min(cap_mib, kMaxLoraHotPoolMiB);
    p.cap_bytes = clamped_mib * (1024ULL * 1024ULL);
    p.resident.assign(adapter_weight_bytes.size(), false);
    for (size_t i = 0; i < adapter_weight_bytes.size(); ++i) {
        const size_t b = adapter_weight_bytes[i];
        if (b <= p.cap_bytes && p.used_bytes <= p.cap_bytes - b) {
            p.resident[i] = true;
            p.used_bytes += b;
            ++p.resident_count;
        }
    }
    return p;
}

// Pure FP32 CPU reference for 3-slot additive Runtime LoRA:
//   y[m, o] = base[m, o]
//           + (alpha0 > 0 ? slot0(x)[m, o] : 0)
//           + (slot1 ? slot1(x)[m, o] : 0)
//           + (slot2 ? slot2(x)[m, o] : 0)
struct LoRACpuRefMatrix {
    const float* a = nullptr; // [rank, in_dim]
    const float* b = nullptr; // [out_dim, rank]
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
};

inline void apply_lora_matrix_cpu_ref(
    const LoRACpuRefMatrix& mat,
    float alpha_mult,
    const float* x,
    float* y,
    int M,
    int y_stride = 0)
{
    if (!mat.a || !mat.b || mat.rank <= 0 || mat.scale == 0.0f || alpha_mult == 0.0f) {
        return; // Bit-exact untouched
    }
    const float eff = mat.scale * alpha_mult;
    if (eff == 0.0f) return;
    const int eff_stride = (y_stride > 0) ? y_stride : mat.out_dim;
    std::vector<float> h(static_cast<size_t>(mat.rank), 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(mat.in_dim);
        for (int r = 0; r < mat.rank; ++r) {
            const float* ar = mat.a + static_cast<size_t>(r) * static_cast<size_t>(mat.in_dim);
            float acc = 0.0f;
            for (int i = 0; i < mat.in_dim; ++i) {
                acc += ar[i] * xr[i];
            }
            h[static_cast<size_t>(r)] = eff * acc;
        }
        float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(eff_stride);
        for (int o = 0; o < mat.out_dim; ++o) {
            const float* br = mat.b + static_cast<size_t>(o) * static_cast<size_t>(mat.rank);
            float acc = 0.0f;
            for (int r = 0; r < mat.rank; ++r) {
                acc += br[r] * h[static_cast<size_t>(r)];
            }
            yr[o] += acc;
        }
    }
}

inline void apply_3slot_lora_cpu_ref(
    const LoRACpuRefMatrix* slot0,
    float alpha0,
    const LoRACpuRefMatrix* slot1,
    const LoRACpuRefMatrix* slot2,
    const float* x,
    float* y,
    int M,
    int y_stride = 0)
{
    const float a0 = clamp_slot0_alpha(alpha0);
    if (slot0 && a0 > 0.0f) {
        apply_lora_matrix_cpu_ref(*slot0, a0, x, y, M, y_stride);
    }
    if (slot1) {
        apply_lora_matrix_cpu_ref(*slot1, 1.0f, x, y, M, y_stride);
    }
    if (slot2) {
        apply_lora_matrix_cpu_ref(*slot2, 1.0f, x, y, M, y_stride);
    }
}

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
// Device-side descriptor for a single target matrix slot in Runtime Multi-LoRA.
// Stored in a pre-allocated table `d_active_slots_[num_target_slots]`.
// Switching adapters copies a pre-built host descriptor table (a few KiB) into
// `d_active_slots_` via one cudaMemcpyAsync H2D — zero graph re-capture required.
// For resident Slot-2 hot-pool adapters, `launch_nemochonk_runtime_lora_add_indirect`
// dereferences a fixed pointer-to-descriptor-table (`const RuntimeLoRASlotDesc* const*`)
// so switching active Slot-2 adapter is a single 8-byte pointer write (0 us, zero H2D).
// Base mode ("") sets `rank = 0` (and `scale = 0.0f`) on every slot so both stages
// early-exit immediately and leave `y` bit-exact untouched.
struct RuntimeLoRASlotDesc {
    const __nv_bfloat16* a = nullptr; // [rank, in_dim] row-major BF16
    const __nv_bfloat16* b = nullptr; // [rank, out_dim] BF16 when NEFON_LORA_COALESCED_MTILED!=0 (default); [out_dim, rank] when =0
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;         // LoRAPhaseGate: 0=All, 1=ThinkOnly, 2=AnswerOnly
};

// Graph-safe 2-stage BF16 Runtime LoRA epilogue (CUDA + ROCm/HIP portable):
//   Stage 1: h[m, r] = desc.scale * sum_i A[r, i] * x[m, i]          (in FP32)
//   Stage 2: y[m, o] += sum_r B_T[r, o] * h[m, r]  (default, NEFON_LORA_COALESCED_MTILED!=0)
//            y[m, o] += sum_r B[o, r] * h[m, r]    (legacy,  NEFON_LORA_COALESCED_MTILED=0)
//
// `tmp`: pre-allocated device scratch of at least `M * tmp_stride` floats
//        where `tmp_stride >= max_rank` across all loaded runtime adapters.
// `y_stride`: row stride of `y` in floats (0 means packed = `out_dim`).
//             Useful for strided GDP Q/K/V fused writes into packed `d_buf_qkv_`.
// `d_row_think_flags`: optional device array of `M` bytes encoding the row phase:
//             0=Prompt, 1=Think (Zone 1), 2=Answer (Zone 2).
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

// Zero-copy pointer-swap variant for resident Slot-2 hot-pool adapters.
// Reads `const RuntimeLoRASlotDesc* d_slots = *d_table_ptr;` on device inside the kernel
// so switching adapters inside HIP graphs requires only updating `*d_table_ptr` (8 bytes,
// zero H2D re-upload, zero graph rebuild). When `*d_table_ptr == nullptr`, leaves `y` untouched.
void launch_nemochonk_runtime_lora_add_indirect(
    const RuntimeLoRASlotDesc* const* d_table_ptr,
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

// Fused vertical 3-slot Runtime LoRA epilogue (P2-B, HIP-graph-capture-safe):
// Collapses Slot 0 (direct) + Slot 1 (direct) + Slot 2 (indirect 0-us hot-pool pointer)
// into ONE Stage-1 + ONE Stage-2 kernel pair per target (912 -> 304 graph nodes across
// 152 targets, 1x `x` load per (m0, r0) block, 1x `y` RMW across all 3 active slots,
// 0.0 MiB extra model VRAM).
//
// `d_tmp`: pre-allocated device scratch of at least `3 * M * tmp_stride_per_slot` floats,
//          partitioned internally into 3 slot planes `[3, M, tmp_stride_per_slot]` where
//          `tmp_stride_per_slot >= max(rank_0, rank_1, rank_2)`.
// `d_early_stop`: optional device int32 early-exit flag honored via
//          `MEGA_EARLY_EXIT_IF_STOPPED` on both Stage 1 and Stage 2.
// When `NEFON_LORA_FUSED_MULTISLOT=0` or `NEFON_LORA_COALESCED_MTILED=0`, cleanly falls back
// to the 3 individual single-slot launches using planes `d_tmp + s * M * tmp_stride_per_slot`.
void launch_nemochonk_runtime_lora_add_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* d_slot1_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* const* d_slot2_ptr, // nullable (indirect hot-pool pointer)
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_phase_flags = nullptr,
    const int32_t* d_early_stop = nullptr);
#endif // NEFON_RUNTIME_LORA_HAS_GPU_HEADERS

} // namespace nemochonk
} // namespace hf
