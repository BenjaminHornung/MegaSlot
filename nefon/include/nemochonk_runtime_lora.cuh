#pragma once

#include "env_compat.hpp"
#include "nemochonk_lora_k1s_pack.hpp"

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

// Internal helper for boolean feature-gate parsing.
// Honors MEGASLOT_* over NEFON_* via hf::env::get().
inline bool parse_lora_env_flag(const char* legacy_name, bool default_val) noexcept {
    const char* v = hf::env::get(legacy_name);
    if (v == nullptr || v[0] == '\0') {
        return default_val;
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

// Pure (uncached) environment parser for P2-B fused vertical 3-slot Runtime LoRA.
// Honors MEGASLOT_LORA_FUSED_MULTISLOT over NEFON_LORA_FUSED_MULTISLOT via hf::env::get().
// Defaults to true (1). Production callers MUST use lora_fused_multislot_enabled().
inline bool parse_lora_fused_multislot_env() noexcept {
    return parse_lora_env_flag("NEFON_LORA_FUSED_MULTISLOT", true);
}

// Process-wide cached feature gate for fused vertical 3-slot Runtime LoRA
// (Slot 0 + Slot 1 + Slot 2 in one Stage-1 + one Stage-2 kernel pair per target).
// Defaults to true (1). Set NEFON_LORA_FUSED_MULTISLOT=0 (or MEGASLOT_*) to revert
// byte-identically to 3 sequential single-slot launches.
inline bool lora_fused_multislot_enabled() noexcept {
    static const bool cached = parse_lora_fused_multislot_env();
    return cached;
}

// Pure (uncached) environment parser for fused 3-slot LoRA + ClampedReLU2 epilogue.
// Honors MEGASLOT_LORA_FUSED_CLAMPED_RELU2 over NEFON_LORA_FUSED_CLAMPED_RELU2.
// Defaults to true (1). Production callers MUST use lora_fused_clamped_relu2_enabled().
inline bool parse_lora_fused_clamped_relu2_env() noexcept {
    return parse_lora_env_flag("NEFON_LORA_FUSED_CLAMPED_RELU2", true);
}

// Process-wide cached feature gate for fusing ClampedReLU2 into the Stage-2 3-slot LoRA
// epilogue (eliminating 32 separate launch_clamped_relu2_inplace kernels + HBM RMWs).
inline bool lora_fused_clamped_relu2_enabled() noexcept {
    static const bool cached = parse_lora_fused_clamped_relu2_env();
    return cached;
}

// Pure (uncached) environment parser for vectorized float4 (x) + uint2 (4x BF16 A) Stage-1 loads.
// Honors MEGASLOT_LORA_VEC4 over NEFON_LORA_VEC4.
// Defaults to true (1). Production callers MUST use lora_vec4_enabled().
inline bool parse_lora_vec4_env() noexcept {
    return parse_lora_env_flag("NEFON_LORA_VEC4", true);
}

// Process-wide cached feature gate for vectorized Stage-1 Runtime LoRA loads.
inline bool lora_vec4_enabled() noexcept {
    static const bool cached = parse_lora_vec4_env();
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

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEFON_LORA_HD __host__ __device__
#else
#define NEFON_LORA_HD
#endif

// Same formula as nemochonk_clamped_relu2 in nemochonk_quant.cuh (same W40-C1 HIP fast path, kept
// token-identical so both compile to the same instructions):
//   (clamp_scale * tanh(max(0, v) / clamp_scale))^2
// Falls back to standard ReLU^2 (v * v for v > 0, else 0) when clamp_scale <= 0.
NEFON_LORA_HD inline float lora_clamped_relu2_scalar(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
        // u = v * rcp(clamp_scale): no IEEE division. u > 40 saturates (2^-114.4 rounds away, so tanh is
        // exactly 1.0f); selected rather than fminf so NaN still propagates like tanhf. |u| < 1/16 takes a
        // 3-term series: the cancellation in 1 - 2*rcp(.) would amplify exp2's 1-ULP error to 8.2e-6.
        // Keep token-identical to nemochonk_clamped_relu2 in nemochonk_quant.cuh.
        const float u  = v * __builtin_amdgcn_rcpf(clamp_scale);
        const float uc = (u > 40.0f) ? 40.0f : u;
        float th;
        if (uc < 0.0625f) {
            const float z = uc * uc;
            th = uc * (1.0f + z * (-0.333333333f + z * 0.133333333f));
        } else {
            th = 1.0f - 2.0f * __builtin_amdgcn_rcpf(__builtin_amdgcn_exp2f(uc * 2.8853900818f) + 1.0f);
        }
        const float t = clamp_scale * th;
#elif defined(__CUDA_ARCH__)
        const float t = clamp_scale * tanhf(v / clamp_scale);
#else
        const float t = clamp_scale * std::tanh(v / clamp_scale);
#endif
        return t * t;
    }
    return v * v;
}

// Shared vec4 eligibility check (float4 x requires 16 B alignment; uint2 4x BF16 A requires 8 B).
// Because (in_dim & 3) == 0 guarantees every row stride in x (16 B * k) and A (8 B * k) preserves
// alignment, checking row-0 pointers suffices for every row in the M-tile.
NEFON_LORA_HD inline bool lora_vec4_eligible(
    int in_dim,
    const float* x,
    const void* a0,
    const void* a1 = nullptr,
    const void* a2 = nullptr) noexcept
{
    if (in_dim <= 0 || (in_dim & 3) != 0) {
        return false;
    }
    if (x == nullptr || (reinterpret_cast<uintptr_t>(x) & 15u) != 0u) {
        return false;
    }
    if (a0 != nullptr && (reinterpret_cast<uintptr_t>(a0) & 7u) != 0u) {
        return false;
    }
    if (a1 != nullptr && (reinterpret_cast<uintptr_t>(a1) & 7u) != 0u) {
        return false;
    }
    if (a2 != nullptr && (reinterpret_cast<uintptr_t>(a2) & 7u) != 0u) {
        return false;
    }
    return true;
}

#undef NEFON_LORA_HD

inline bool lora_cpu_phase_row_active(
    uint32_t phase_gate,
    const uint8_t* row_phase_flags,
    int m) noexcept
{
    if (phase_gate == 0u || row_phase_flags == nullptr) {
        return true;
    }
    const uint8_t ph = row_phase_flags[m];
    return (phase_gate == 1u) ? (ph == 1u) : (ph == 2u);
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

// Pure FP32 CPU reference for fused 3-slot additive Runtime LoRA + ClampedReLU2:
//   y[m, o] = lora_clamped_relu2_scalar(
//                 y_orig[m, o] + sum_{active s in 0..2} LoRA_s(x)[m, o],
//                 clamp_scale)
// Applies ClampedReLU2 to EVERY row m < M and column o < out_dim even when all slots are
// null, alpha0 == 0, rank == 0, or phase-gated off. Leaves y_stride padding untouched.
inline void apply_3slot_lora_clamped_relu2_cpu_ref(
    const LoRACpuRefMatrix* slot0,
    float alpha0,
    const LoRACpuRefMatrix* slot1,
    const LoRACpuRefMatrix* slot2,
    const float* x,
    float* y,
    int M,
    int out_dim,
    float clamp_scale,
    int y_stride = 0,
    const uint8_t* row_phase_flags = nullptr,
    uint32_t phase_gate0 = 0u,
    uint32_t phase_gate1 = 0u,
    uint32_t phase_gate2 = 0u)
{
    if (!y || M <= 0 || out_dim <= 0) {
        return;
    }
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const LoRACpuRefMatrix* slots[3] = {slot0, slot1, slot2};
    const float alphas[3] = {clamp_slot0_alpha(alpha0), 1.0f, 1.0f};
    const uint32_t gates[3] = {phase_gate0, phase_gate1, phase_gate2};

    std::vector<float> delta(static_cast<size_t>(out_dim), 0.0f);
    std::vector<float> h;

    for (int m = 0; m < M; ++m) {
        std::fill(delta.begin(), delta.end(), 0.0f);
        if (x != nullptr) {
            for (int s = 0; s < 3; ++s) {
                const LoRACpuRefMatrix* mat = slots[s];
                if (!mat || !mat->a || !mat->b || mat->rank <= 0 ||
                    mat->in_dim <= 0 || (mat->out_dim > 0 && mat->out_dim != out_dim) ||
                    mat->scale == 0.0f || alphas[s] == 0.0f) {
                    continue;
                }
                if (!lora_cpu_phase_row_active(gates[s], row_phase_flags, m)) {
                    continue;
                }
                const float eff = mat->scale * alphas[s];
                if (eff == 0.0f) {
                    continue;
                }
                if (static_cast<int>(h.size()) < mat->rank) {
                    h.resize(static_cast<size_t>(mat->rank));
                }
                const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(mat->in_dim);
                for (int r = 0; r < mat->rank; ++r) {
                    const float* ar = mat->a + static_cast<size_t>(r) * static_cast<size_t>(mat->in_dim);
                    float acc = 0.0f;
                    for (int i = 0; i < mat->in_dim; ++i) {
                        acc += ar[i] * xr[i];
                    }
                    h[static_cast<size_t>(r)] = eff * acc;
                }
                for (int o = 0; o < out_dim; ++o) {
                    const float* br = mat->b + static_cast<size_t>(o) * static_cast<size_t>(mat->rank);
                    float acc = 0.0f;
                    for (int r = 0; r < mat->rank; ++r) {
                        acc += br[r] * h[static_cast<size_t>(r)];
                    }
                    delta[static_cast<size_t>(o)] += acc;
                }
            }
        }
        float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(eff_stride);
        for (int o = 0; o < out_dim; ++o) {
            yr[o] = lora_clamped_relu2_scalar(yr[o] + delta[static_cast<size_t>(o)], clamp_scale);
        }
    }
}

// Wave-87 T2 (D3): Shared pure host/device Born-Rule scale helpers (CPU-only safe).
// Legacy (`user_scale_norm = false`): operates on `b_i = mod_base_scale_i * user_scale_i`,
//   p_i = |b_i| / sum|b_j|, g_i = copysign(sqrt(p_i) * max|b_j|, b_i).
// Normalized (`NEFON_LORA_BORN_USER_SCALE_NORM=1`): computes Born-Rule mass over `user_scale_i`
//   so mixed rsLoRA ranks (e.g. r=32 base=2.8284 vs r=40 base=1.0) receive exact requested
//   unit-delta mass (33.3%/33.3%/33.3% on :1/:1/:1 instead of 42.5%/15.0%/42.5%):
//     p_i = |u_i| / sum|u_j|, u_eff_i = sqrt(p_i) * max|u_j|,
//     g_i = copysign((|b_i| / |u_i|) * u_eff_i, b_i).
//   Falls back cleanly to legacy if any active slot lacks a finite nonzero `user_scale`.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEFON_LORA_BORN_HD __host__ __device__
#else
#define NEFON_LORA_BORN_HD
#endif

NEFON_LORA_BORN_HD inline float lora_born_rule_scale_3_fn(
    int target_s,
    float s0,
    float s1,
    float s2) noexcept
{
    const float sc[3] = {s0, s1, s2};
    const float si = sc[target_s];
    if (si == 0.0f) return 0.0f;
    int n_act = 0;
    float sum_abs = 0.0f;
    float max_abs = 0.0f;
    for (int j = 0; j < 3; ++j) {
        const float aj = (sc[j] < 0.0f) ? -sc[j] : sc[j];
        if (aj > 0.0f) {
            ++n_act;
            sum_abs += aj;
            if (aj > max_abs) max_abs = aj;
        }
    }
    if (n_act <= 1 || !(sum_abs > 0.0f)) {
        return si;
    }
    const float ai = (si < 0.0f) ? -si : si;
    const float p = ai / sum_abs;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return copysignf(sqrtf(p) * max_abs, si);
#else
    return std::copysign(std::sqrt(p) * max_abs, si);
#endif
}

NEFON_LORA_BORN_HD inline float lora_born_rule_scale_3_user_norm(
    int target_s,
    float b0, float b1, float b2,
    float u0, float u1, float u2) noexcept
{
    const float bc[3] = {b0, b1, b2};
    const float uc[3] = {u0, u1, u2};
    const float bi = bc[target_s];
    if (bi == 0.0f) return 0.0f;
    int n_act = 0;
    float sum_u = 0.0f;
    float max_u = 0.0f;
    bool all_u_ok = true;
    for (int j = 0; j < 3; ++j) {
        const float ab = (bc[j] < 0.0f) ? -bc[j] : bc[j];
        if (ab > 0.0f) {
            const float uj = uc[j];
            const bool fin_u =
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
                isfinite(uj);
#else
                std::isfinite(uj);
#endif
            const float au = (uj < 0.0f) ? -uj : uj;
            if (!fin_u || !(au > 0.0f)) {
                all_u_ok = false;
            } else {
                ++n_act;
                sum_u += au;
                if (au > max_u) max_u = au;
            }
        }
    }
    if (!all_u_ok) {
        return lora_born_rule_scale_3_fn(target_s, b0, b1, b2);
    }
    if (n_act <= 1 || !(sum_u > 0.0f)) {
        return bi;
    }
    const float ui = (uc[target_s] < 0.0f) ? -uc[target_s] : uc[target_s];
    const float abi = (bi < 0.0f) ? -bi : bi;
    const float p = ui / sum_u;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float u_eff = sqrtf(p) * max_u;
    const float base_mag = abi / ui;
    return copysignf(base_mag * u_eff, bi);
#else
    const float u_eff = std::sqrt(p) * max_u;
    const float base_mag = abi / ui;
    return std::copysign(base_mag * u_eff, bi);
#endif
}

#undef NEFON_LORA_BORN_HD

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
    float user_scale = 0.0f;          // Wave-87 T2: occupies existing 4B trailing padding (sizeof stays 40B; 0=unset fallback)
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
void launch_nemochonk_row_lora(
    const RuntimeLoRASlotDesc* fixed0, const RuntimeLoRASlotDesc* fixed1,
    const RuntimeLoRASlotDesc* const* rows, int slot, const float* x, float* y,
    int M, int in_dim, int out_dim, float* tmp, int stride, cudaStream_t stream,
    int y_stride, const uint8_t* phases);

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

// Fused vertical 3-slot Runtime LoRA + ClampedReLU2 epilogue (Block-1D, HIP-graph-capture-safe):
// For EVERY row m < M and EVERY column o < out_dim, writes:
//   y[m, o] = lora_clamped_relu2_scalar(y_orig[m, o] + sum_active_slots LoRA_s(x)[m, o], clamp_scale)
// CRITICAL: ClampedReLU2 is ALWAYS applied even when all slots are null, alpha0 == 0,
// rank == 0, or phase-gated off (only d_early_stop and m0 >= M may early-return).
// Leaves any y_stride padding (o >= out_dim) bit-exact untouched.
// When NEFON_LORA_FUSED_CLAMPED_RELU2=0, NEFON_LORA_FUSED_MULTISLOT=0, or
// NEFON_LORA_COALESCED_MTILED=0, cleanly falls back to 3-slot LoRA add + strided ClampedReLU2.
void launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
    const RuntimeLoRASlotDesc* d_slot0_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* d_slot1_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* const* d_slot2_ptr, // nullable (indirect hot-pool pointer)
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_phase_flags = nullptr,
    const int32_t* d_early_stop = nullptr);

// Wave-58 Patch 5: 3-slot LoRA for w1 fused with ClampedReLU2 + WHT-128 -> FP16.
// Handles BOTH prefill (M >= 16, WMMA) AND decode (1 <= M < 16, 1 Wave32 per WHT-128 block, 0 barriers).
bool launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    const half* w2_suh,
    half* a1_rot,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    bool keep_act,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags = nullptr);

// Additive INT8 per-rank cassette descriptor (NEFON_LORA_AUTO_INT8=1 helper; leaves
// RuntimeLoRASlotDesc layout/ABI 100% unchanged). b_sc_eff already folds module scale.
struct RuntimeLoRAInt8SlotDesc {
    const int8_t* a_i8 = nullptr;     // [rank, in_dim] symmetric per-rank INT8
    const int8_t* b_i8 = nullptr;     // [rank, out_dim] row-major (transposed B) symmetric per-rank INT8
    const float*  a_sc = nullptr;     // [rank] FP32 scale for A
    const float*  b_sc_eff = nullptr; // [rank] FP32 scale for B * effective_module_scale
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;
    // W60A group scales (trailing, nullable: both null/0 == the per-rank behaviour above, byte-identical).
    // a_gsc: [rank * ceil(in_dim / a_group)], b_gsc: [rank * ceil(out_dim / b_group)]. While a_gsc is set the
    // kernels ignore a_sc; while b_gsc is set they use b_gsc as the B quantization scale and b_sc_eff carries
    // only the effective module scale.
    const float*  a_gsc = nullptr;
    const float*  b_gsc = nullptr;
    int a_group = 0;
    int b_group = 0;
};

// Pure CPU helper: quantize BF16/FP32 LoRA target A[rank, in_dim] and B_T[rank, out_dim]
// to symmetric per-rank INT8 with effective_scale folded into b_sc_eff[r].
inline void quantize_lora_pair_f32_to_i8_per_rank(
    const float* a_f32,
    const float* b_t_f32,
    int rank,
    int in_dim,
    int out_dim,
    float effective_scale,
    std::vector<int8_t>& out_a_i8,
    std::vector<float>& out_a_sc,
    std::vector<int8_t>& out_b_i8,
    std::vector<float>& out_b_sc_eff)
{
    out_a_i8.assign(static_cast<size_t>(rank) * static_cast<size_t>(in_dim), int8_t{0});
    out_a_sc.assign(static_cast<size_t>(rank), 0.0f);
    out_b_i8.assign(static_cast<size_t>(rank) * static_cast<size_t>(out_dim), int8_t{0});
    out_b_sc_eff.assign(static_cast<size_t>(rank), 0.0f);
    if (!a_f32 || !b_t_f32 || rank <= 0 || in_dim <= 0 || out_dim <= 0) return;
    for (int r = 0; r < rank; ++r) {
        const float* ar = a_f32 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float amax = 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            const float av = std::fabs(ar[i]);
            if (av > amax) amax = av;
        }
        const float a_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_a_sc[static_cast<size_t>(r)] = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        int8_t* aq = out_a_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        for (int i = 0; i < in_dim; ++i) {
            const long q = std::lround(static_cast<double>(ar[i] * a_inv));
            aq[i] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }

        const float* br = b_t_f32 + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
        float bmax = 0.0f;
        for (int o = 0; o < out_dim; ++o) {
            const float bv = std::fabs(br[o]);
            if (bv > bmax) bmax = bv;
        }
        const float b_inv = (bmax > 0.0f) ? (127.0f / bmax) : 0.0f;
        out_b_sc_eff[static_cast<size_t>(r)] = (bmax > 0.0f) ? ((bmax / 127.0f) * effective_scale) : 0.0f;
        int8_t* bq = out_b_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const long q = std::lround(static_cast<double>(br[o] * b_inv));
            bq[o] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }
    }
}

// Additive single-slot INT8 LoRA launcher (NEFON_LORA_AUTO_INT8=1 helper):
// Stage 1 reads char4 A_i8 (2x lower HBM vs BF16), Stage 2 folds b_sc_eff[r] once into sh_h.
bool launch_nemochonk_runtime_lora_i8_add(
    const RuntimeLoRAInt8SlotDesc* d_slots,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_phase_flags = nullptr);

// W60A fused INT8 twin of launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16 for ONE INT8 slot:
//   stage 1: d_tmp[m, r] = (sum_i A_q[r, i] * x[m, i]) (per-rank or per-group scales)
//   stage 2: act = clamped_relu2(y_io[m, o] + sum_r B_q[r, o] * d_tmp[m, r] * b_sc_eff[r])   -> y_io (in place)
//            a1_rot[m, o] = FP16(WHT128(act * w2_suh))                                      -> shexp_w2 input
// y_io rows are out_dim-wide (the shexp_w1 GEMM layout). Needs out_dim % 128 == 0, rank <= 64, 16 B aligned y_io
// and a1_rot, 8 B aligned w2_suh. Returns false (nothing launched for stage 2) when those do not hold.
bool launch_nemochonk_runtime_lora_i8_relu2_wht128(
    const RuntimeLoRAInt8SlotDesc* d_slots,
    int slot_idx,
    const float* x,
    float* y_io,
    const half* w2_suh,
    half* a1_rot,
    float* d_tmp,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    int tmp_stride,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags = nullptr);

// Wave-146-C (N96-H37B): opt-in B=4 per-row mixed-adapter INT8_PER_RANK LoRA with
// gfx1100 disassembly-verified slc=1, glc=0, dlc=0 (L2-only MALL-bypass) weight loads.
// Default OFF ("0"): zero change to existing single-slot or BF16 paths.
inline bool parse_b4_lora_int8_l2_mall_bypass_env() noexcept {
    return parse_lora_env_flag("NEFON_B4_LORA_INT8_L2_MALL_BYPASS", false);
}

inline bool b4_lora_int8_l2_mall_bypass_enabled() noexcept {
    static const bool cached = parse_b4_lora_int8_l2_mall_bypass_env();
    return cached;
}

// Exact 64-byte single-cache-line device pointer table for B=4 mixed tasks
// (4 live adapter descriptor table pointers + 4 null/parked entries; MAX_BATCH_SLOTS=8).
// Stable device table address + pre-capture H2D copy => 0 extra HIP graph keys.
struct alignas(64) B4PerRowLoRAInt8Table {
    const RuntimeLoRAInt8SlotDesc* row_table[8] = {
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
    };
};
static_assert(sizeof(B4PerRowLoRAInt8Table) == 64,
              "B4PerRowLoRAInt8Table must be exact 64 bytes (8 x 8 B)");
static_assert(alignof(B4PerRowLoRAInt8Table) == 64,
              "B4PerRowLoRAInt8Table must be 64-byte aligned");

// Per-row mixed-adapter INT8 LoRA launcher gated by NEFON_B4_LORA_INT8_L2_MALL_BYPASS.
// Each row r reads d_row_table->row_table[r]; nullptr entries are parked (base-only, untouched).
// Uses ld_weight_l2_only (gfx1100 global_load_* ... off slc, i.e. slc=1, glc=0, dlc=0).
bool launch_nemochonk_runtime_lora_i8_per_row_l2_add(
    const B4PerRowLoRAInt8Table* d_row_table,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_phase_flags = nullptr);
#endif // NEFON_RUNTIME_LORA_HAS_GPU_HEADERS

// ============================================================================
// W7-17: Opt-In K1s_int8 Device Staging (NEFON_LORA_INT8_DEVICE=1 only)
// When NEFON_LORA_INT8_DEVICE=0 (default), zero buffers are allocated and
// existing BF16 Runtime LoRA paths remain 100% byte-identical and untouched.
// ============================================================================
struct DeviceK1sInt8Target {
    int8_t*   d_b_q8 = nullptr;           // [n_out * 160] row-major (40 int32_t / row)
    uint16_t* d_scale_b_f16 = nullptr;    // [n_out * 5]   IEEE-754 binary16 bits
    int8_t*   d_b_lo_q8 = nullptr;        // Optional [n_out * 32] Dual-INT8 residual (g=0)
    uint16_t* d_scale_b_lo_f16 = nullptr; // Optional [n_out] IEEE-754 binary16 bits
    int64_t   n_out = 0;
    bool      has_dual_hi = false;
    size_t    b_int8_bytes = 0;           // Allocated device bytes for B (+ optional B_lo) + scales
    size_t    vram_total_bytes = 0;       // b_int8_bytes + companion A-side accounting
    size_t    bf16_baseline_bytes = 0;    // Equivalent BF16 3-slot baseline bytes

    bool valid() const noexcept {
        if (n_out <= 0 || !d_b_q8 || !d_scale_b_f16 || b_int8_bytes == 0u) {
            return false;
        }
        if (has_dual_hi && (!d_b_lo_q8 || !d_scale_b_lo_f16)) {
            return false;
        }
        return true;
    }

    const int32_t* b_q8_as_i32() const noexcept {
        return d_b_q8 ? reinterpret_cast<const int32_t*>(d_b_q8) : nullptr;
    }

    const int32_t* b_lo_q8_as_i32() const noexcept {
        return d_b_lo_q8 ? reinterpret_cast<const int32_t*>(d_b_lo_q8) : nullptr;
    }
};

// Move-only lifecycle holder for opt-in K1s_int8 device-staged 3-slot targets.
// On GPU builds, frees owned device buffers via hipFree/cudaFree in clear()/dtor.
// Calling prepare_k1s_int8_3slot_target*() when NEFON_LORA_INT8_DEVICE=0 is a
// strict no-op returning false (0 allocations, 0 GPU calls).
struct RuntimeLoRAManager {
    RuntimeLoRAManager() = default;
    RuntimeLoRAManager(const RuntimeLoRAManager&) = delete;
    RuntimeLoRAManager& operator=(const RuntimeLoRAManager&) = delete;
    RuntimeLoRAManager(RuntimeLoRAManager&& other) noexcept;
    RuntimeLoRAManager& operator=(RuntimeLoRAManager&& other) noexcept;
    ~RuntimeLoRAManager();

    void clear() noexcept;

    bool prepare_k1s_int8_3slot_target(
        int slot_idx,
        const k1s_pack::K1sInt8Packed3SlotTarget& packed,
        int64_t override_bf16_baseline_rank = 0,
        std::string* err = nullptr);

    bool prepare_k1s_int8_3slot_target_from_inputs(
        int slot_idx,
        int64_t n_out,
        const std::array<k1s_pack::K1sPackSlotInput, 3>& slots,
        int64_t override_bf16_baseline_rank = 0,
        std::string* err = nullptr);

    // Duck-typed convenience wrapper accepting nullable SwiftLoRAAdapter::TargetPair*.
    template <typename TargetPairT>
    bool prepare_k1s_int8_3slot_pairs(
        int slot_idx,
        int64_t n_out,
        const TargetPairT* slot0,
        float scale0,
        const TargetPairT* slot1,
        float scale1,
        const TargetPairT* slot2,
        float scale2,
        bool enable_dual_hi = false,
        int64_t override_bf16_baseline_rank = 0,
        std::string* err = nullptr)
    {
        k1s_pack::K1sInt8Packed3SlotTarget packed;
        if (!k1s_pack::pack_k1s_int8_3slot_pairs(
                n_out, slot0, scale0, slot1, scale1, slot2, scale2,
                packed, enable_dual_hi, err)) {
            return false;
        }
        return prepare_k1s_int8_3slot_target(slot_idx, packed, override_bf16_baseline_rank, err);
    }

    void log_k1s_int8_staging_summary() const;

    const DeviceK1sInt8Target* find_k1s_target(int slot_idx) const noexcept {
        if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= k1s_targets_.size()) {
            return nullptr;
        }
        const DeviceK1sInt8Target& t = k1s_targets_[static_cast<size_t>(slot_idx)];
        return t.valid() ? &t : nullptr;
    }

    size_t num_k1s_targets() const noexcept { return k1s_targets_.size(); }
    size_t total_k1s_int8_bytes() const noexcept { return total_k1s_int8_bytes_; }
    size_t total_k1s_vram_bytes() const noexcept { return total_k1s_vram_bytes_; }
    size_t total_k1s_bf16_baseline_bytes() const noexcept { return total_k1s_bf16_baseline_bytes_; }

private:
    std::vector<DeviceK1sInt8Target> k1s_targets_;
    size_t total_k1s_int8_bytes_ = 0;
    size_t total_k1s_vram_bytes_ = 0;
    size_t total_k1s_bf16_baseline_bytes_ = 0;
};

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
// Opt-in K1s_int8 Stage-2 dispatch helper (W7-17):
//   - M in [1, 4]  -> v7_rdna3::launch_k1s_int8_sudot4 (requires d_svh_f16 != nullptr, N_out % 128 == 0)
//   - M in [8, 16] -> v7_rdna3::launch_k1s_int8_wmma_iu8 (N_out % 16 == 0)
//   - M > 16       -> chunked 16-row v7_rdna3::launch_k1s_int8_wmma_iu8 when M % 16 == 0
// Guarded by NEFON_HAS_V7_RDNA3_KERNELS on HIP builds so megaslot-serve links cleanly
// with zero undefined symbols when nemochonk_v7_rdna3_kernels.cu is not linked into nefon_core.
bool dispatch_k1s_int8_stage2(
    const DeviceK1sInt8Target& target,
    const float* d_acc_base_in,
    const uint16_t* d_svh_f16,
    const int32_t* d_s_q8,
    const float* d_s_scales,
    float* d_y_out,
    uint32_t M,
    float alpha_0,
    cudaStream_t stream = nullptr);
#else
inline RuntimeLoRAManager::RuntimeLoRAManager(RuntimeLoRAManager&& other) noexcept
    : k1s_targets_(std::move(other.k1s_targets_)),
      total_k1s_int8_bytes_(other.total_k1s_int8_bytes_),
      total_k1s_vram_bytes_(other.total_k1s_vram_bytes_),
      total_k1s_bf16_baseline_bytes_(other.total_k1s_bf16_baseline_bytes_)
{
    other.total_k1s_int8_bytes_ = 0;
    other.total_k1s_vram_bytes_ = 0;
    other.total_k1s_bf16_baseline_bytes_ = 0;
}

inline RuntimeLoRAManager& RuntimeLoRAManager::operator=(RuntimeLoRAManager&& other) noexcept {
    if (this != &other) {
        clear();
        k1s_targets_ = std::move(other.k1s_targets_);
        total_k1s_int8_bytes_ = other.total_k1s_int8_bytes_;
        total_k1s_vram_bytes_ = other.total_k1s_vram_bytes_;
        total_k1s_bf16_baseline_bytes_ = other.total_k1s_bf16_baseline_bytes_;
        other.total_k1s_int8_bytes_ = 0;
        other.total_k1s_vram_bytes_ = 0;
        other.total_k1s_bf16_baseline_bytes_ = 0;
    }
    return *this;
}

inline RuntimeLoRAManager::~RuntimeLoRAManager() {
    clear();
}

inline void RuntimeLoRAManager::clear() noexcept {
    k1s_targets_.clear();
    total_k1s_int8_bytes_ = 0;
    total_k1s_vram_bytes_ = 0;
    total_k1s_bf16_baseline_bytes_ = 0;
}

inline bool RuntimeLoRAManager::prepare_k1s_int8_3slot_target(
    int, const k1s_pack::K1sInt8Packed3SlotTarget&, int64_t, std::string* err)
{
    if (err) *err = "K1s_int8 device staging unavailable in CPU-only build";
    return false;
}

inline bool RuntimeLoRAManager::prepare_k1s_int8_3slot_target_from_inputs(
    int, int64_t, const std::array<k1s_pack::K1sPackSlotInput, 3>&, int64_t, std::string* err)
{
    if (err) *err = "K1s_int8 device staging unavailable in CPU-only build";
    return false;
}

inline void RuntimeLoRAManager::log_k1s_int8_staging_summary() const {}

inline bool dispatch_k1s_int8_stage2(
    const DeviceK1sInt8Target&,
    const float*,
    const uint16_t*,
    const int32_t*,
    const float*,
    float*,
    uint32_t,
    float,
    void* = nullptr) noexcept
{
    return false;
}
#endif // NEFON_RUNTIME_LORA_HAS_GPU_HEADERS

} // namespace nemochonk
} // namespace hf
