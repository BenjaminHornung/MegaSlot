#pragma once
// ============================================================================
// Wave-92 Track 1: Pure-C++ dispatch policy for W85_PIPE extension
// (NEFON_EXL3_SPLITK_PIPE_W92=1, opt-in default 0).
//
// Single source of truth shared by:
//   - nefon/csrc/exl3_sm86/moe_trellis_verify_internal.cuh
//   - nefon/csrc/exl3_sm86/moe_trellis_verify.cu
//   - nefon/csrc/exl3_sm86/moe_trellis_verify_multi.cu
//   - nefon/tests/test_w92_splitk_pipe_v4_tail_cpu.cpp
//
// Preserves 100% bit-exact legacy W85-T4 behavior when pipe_w92 == false.
// When pipe_w92 == true:
//   Part A: Unlocks W85_PIPE (raw_buffer_load ring + pipelined b128 epilogue)
//           for NT=false (W90-T2 V4 pair 96 MiB MALL cache reuse) AND for
//           HAS_TAIL=true / HAS_LORA=true (Patch J / Patch L projections such
//           as 32x shexp_w2/dense_w2 and 28x routed_up).
//   Part B: Enables inline RMSNorm + suh * WHT-128 prologue inside W85_PIPE
//           exl3_splitk_f32_lds_kernel (RMSNORM_IN=true) for routed_up so the
//           28x standalone exl3_rmsnorm_prerot_f32_kernel launches are removed
//           while keeping Patch J (HAS_TAIL=true) and Patch L (HAS_LORA=true).
// ============================================================================

#include <cstdint>

namespace hf::exl3_pipe_w92 {

enum class SplitkPipeMode : uint8_t {
    Legacy = 0,
    Opt1 = 1,
    PipeW85 = 2,
    PipeW92 = 3,
};

struct SplitkPipeQuery {
    bool opt1 = false;
    bool pipe_w85 = false;
    bool pipe_w92 = false;
    bool nt = false;
    bool need_tail = false;
    bool need_lora = false;
    bool exact_n128 = false;
    int bits = 0;
    int m_cap = 0;
    bool m_eq_1 = false;
};

constexpr bool is_supported_bits(int bits) noexcept {
    return bits == 4 || bits == 5 || bits == 8;
}

constexpr bool is_supported_mcap(int m_cap) noexcept {
    return m_cap >= 2 && m_cap <= 6;
}

constexpr SplitkPipeMode select_splitk_pipe_mode(const SplitkPipeQuery& q) noexcept {
    if (q.m_eq_1 || !q.exact_n128 || !is_supported_bits(q.bits) || !is_supported_mcap(q.m_cap)) {
        return SplitkPipeMode::Legacy;
    }
    if (q.opt1) {
        return SplitkPipeMode::Opt1;
    }
    if (q.pipe_w92) {
        return SplitkPipeMode::PipeW92;
    }
    if (q.pipe_w85 && q.nt && !q.need_tail && !q.need_lora) {
        return SplitkPipeMode::PipeW85;
    }
    return SplitkPipeMode::Legacy;
}

constexpr bool use_w85_pipe_kernel(const SplitkPipeQuery& q) noexcept {
    const SplitkPipeMode m = select_splitk_pipe_mode(q);
    return m == SplitkPipeMode::PipeW85 || m == SplitkPipeMode::PipeW92;
}

constexpr bool use_inline_rmsnorm_pipe(
    bool pipe_w92,
    bool opt1,
    int M,
    bool use_hip_dot2,
    bool exact_mcap567,
    int bits,
    bool suh_aligned,
    bool scratch_fits
) noexcept {
    if (!pipe_w92 || opt1 || !use_hip_dot2 || !suh_aligned || !scratch_fits) {
        return false;
    }
    if (M < 2 || M > 6 || !is_supported_bits(bits)) {
        return false;
    }
    if (M > 4 && !exact_mcap567) {
        return false;
    }
    return true;
}

} // namespace hf::exl3_pipe_w92
