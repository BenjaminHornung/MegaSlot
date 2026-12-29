#pragma once

// Wave-82 P1 #3: Opt-in fast path eliminating all 5 verified M <= 4 cliffs for M = 5..6 verify.
//
// Default OFF (NEFON_M56_FAST_PATH=0): every routing helper returns the exact legacy c48a721
// decision so M=1..4 baseline behavior and ISA stay 100% bit-identical.
//
// Cliffs covered:
//   1. MoE grouped verify: dispatch_mm({2,3,4,5,6,8}), DEEP15 on cnt==1 W2 for MAX_M in {5,6},
//      and TUNED / W81 unified-215 W2 2n eligibility for MM in {5,6} (keeps exotic bit-modes
//      on EXL3_GRP_MAX_M=8 to avoid template bloat).
//   2. Tiered 6/5/4 LM head & DSA indexer: dot2 8-wave argmax for M=5..6 (when DOT2=1) and
//      exact TM=5/6 tiled DSA indexer kernels (0% dead waves vs TILE_M=8's 37.5%/25% waste,
//      zero warp-swizzle storm).
//   3. NEFON_EXL3_5B_FULLWAVE Rule 2 extended to M <= 6 (eliminates n_kt=16 over-splitting
//      across 5-bit shared_experts & DSA Q/O projections).
//   4. NEFON_EXL3_SPLITK_OPT1 & MULTI_KG2 / MULTI_BF4B extended to M in {5,6} (4-row cooperative
//      8-warp OPT1 epilogue wave loop + aligned SWIZ_M=6 for M=5 BIASFREE_4B).
//   5. V4_W80_FUSED M-shared gate extended to M in {5,6} (single 8-CTA 3-row chunked kernel,
//      36.9 KiB LDS, 0-ULP FP32 exact) + startup warning when verify_k_max > 3 on V4 without
//      NEFON_GDP_DELTALOG=1 NEFON_V4_READONLY_GHOST=1.
//
// Pure host-side C++20 with zero GPU includes so CPU unit tests exercise production routing.

#include "env_compat.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace hf::m56 {

inline bool parse_bool_flag(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0) return false;
    return true;
}

inline bool m56_fast_path_enabled() noexcept {
    static const bool en = parse_bool_flag(hf::env::get("NEFON_M56_FAST_PATH"));
    return en;
}

// Cliff 1a: Resolve MoE verify grouping cap. Preserves explicit CAP_M4=1 rollback and FORCE_M8=1 override.
// Note: when CAP_M4=0 (default), FORCE_M8=1 is intentionally a no-op matching c48a721 semantics.
inline int resolve_verify_grp_max_m_policy(int M, bool env_cap_m4, bool env_force_m8, bool m56_fast) noexcept {
    if (M <= 4) return M;
    if (env_cap_m4 && !env_force_m8 && M <= 7) return 4;
    if (m56_fast && M <= 6) return M;
    return std::min(M, 8);
}

// Cliff 1b: Resolve compile-time dispatch_mm template tier in {2, 3, 4, 5, 6, 8}.
// When m56_fast is false, grp_max_m in {5, 6} maps to 8 (exact legacy behavior).
inline int resolve_moe_dispatch_mm(int grp_max_m, bool m56_fast) noexcept {
    if (grp_max_m == 2) return 2;
    if (grp_max_m == 3) return 3;
    if (grp_max_m == 4) return 4;
    if (m56_fast && grp_max_m == 5) return 5;
    if (m56_fast && grp_max_m == 6) return 6;
    return 8;
}

// Cliff 2a: Tiered 6/5/4 LM head fast-argmax routing.
enum class LmHead654FastRoute : uint8_t {
    Fast1To4,
    Dot2_1To4,
    Dot2_5To6,
    Wide5To8,
};

inline LmHead654FastRoute resolve_lm_head_654_fast_route(int M, bool use_dot2, bool m56_fast) noexcept {
    if (M <= 4) return use_dot2 ? LmHead654FastRoute::Dot2_1To4 : LmHead654FastRoute::Fast1To4;
    if (m56_fast && use_dot2 && (M == 5 || M == 6)) return LmHead654FastRoute::Dot2_5To6;
    return LmHead654FastRoute::Wide5To8;
}

// Cliff 2b: DSA indexer score routing for idx_d == 128 && idx_h == 4, M <= 8.
enum class DsaIdxScoreRoute : uint8_t {
    Mt1To4,
    Tiled5,
    Tiled6,
    Tiled8_5To8,
    Mt5To8,
};

inline DsaIdxScoreRoute resolve_dsa_idx_score_route(int M, bool use_tiled8, bool m56_fast) noexcept {
    if (M <= 4) return DsaIdxScoreRoute::Mt1To4;
    if (m56_fast && M == 5) return DsaIdxScoreRoute::Tiled5;
    if (m56_fast && M == 6) return DsaIdxScoreRoute::Tiled6;
    if (use_tiled8 && M >= 5 && M <= 8) return DsaIdxScoreRoute::Tiled8_5To8;
    return DsaIdxScoreRoute::Mt5To8;
}

// Cliff 3: NEFON_EXL3_5B_FULLWAVE Rule 2 eligibility.
inline bool exl3_5b_fullwave_rule2_eligible(int M, bool m56_fast) noexcept {
    return (M > 0) && ((M <= 4) || (m56_fast && M <= 6));
}

// Cliff 4a: NEFON_EXL3_SPLITK_OPT1 eligibility (single and multi-output).
inline bool exl3_opt1_m_eligible(int M, bool m56_fast) noexcept {
    return (M >= 2 && M <= 4) || (m56_fast && (M == 5 || M == 6));
}

// Cliff 4b: NEFON_EXL3_MULTI_KG2>=2 & NEFON_EXL3_MULTI_BF4B eligibility.
inline bool exl3_multi_kg2_ge2_m_eligible(int M, bool m56_fast) noexcept {
    return (M > 0) && ((M <= 4) || (m56_fast && M <= 6));
}

inline bool exl3_multi_bf4b_m_eligible(int M, bool m56_fast) noexcept {
    return (M >= 2 && M <= 4) || (m56_fast && (M == 5 || M == 6));
}

inline int exl3_multi_bf4b_swiz_m(int M) noexcept {
    if (M == 3) return 4;
    if (M == 5) return 6;
    return M;
}

// Cliff 5a: V4_W80_FUSED M-shared PreBlock2Gate routing.
enum class V4GateRoute : uint8_t {
    LegacyGate,
    MShared4,
    MShared56,
};

inline V4GateRoute resolve_v4_gate_route(int M, bool v4_w80_fused, bool has_scratch, bool m56_fast) noexcept {
    if (!v4_w80_fused || !has_scratch) return V4GateRoute::LegacyGate;
    if (M >= 1 && M <= 4) return V4GateRoute::MShared4;
    if (m56_fast && (M == 5 || M == 6)) return V4GateRoute::MShared56;
    return V4GateRoute::LegacyGate;
}

// Cliff 5b: VRAM safety check for raising verify_k_max > 3 on V4 runs.
// Without DeltaLog-GDP3 + V4 readonly ghost, each extra K slot allocates +30.19 MiB of FP32 GDP ring.
inline bool v4_k_max_m56_vram_safe(int verify_k_max, bool gdp_deltalog_active,
                                   bool v4_readonly_ghost, bool v4_enabled) noexcept {
    return (verify_k_max <= 3) || !v4_enabled || (gdp_deltalog_active && v4_readonly_ghost);
}

} // namespace hf::m56
