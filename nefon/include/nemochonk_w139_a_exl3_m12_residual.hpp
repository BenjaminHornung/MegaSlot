#pragma once
#include "env_compat.hpp"
#include <cstdint>

namespace hf::nemochonk::w139a {

// Wave-139-A: allow the W137-C M=9..12 single-out 1-launch fused split-K path to
// serve d_early_stop and/or add_to_y (residual-add via tmp + post-add, same
// pattern as the M<=8 wrapper) cases.  Default OFF: bit-identical to 80fcebe.
inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_EXL3_SINGLE_M12_RESIDUAL_FUSED");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

enum class Dispatch : std::uint8_t {
    kNotBand = 0,          // outside W137-C band or W137-C disabled (not our path)
    kFallbackLimited,      // scratch limit active (prefill) - keep legacy
    kFallbackAddToY,       // residual-add requested, W139-A gate off
    kFallbackEarlyStop,    // d_early_stop requested, W139-A gate off
    kTryPath,              // eligible to attempt try_single_m12 (may still no_plan/not_ready)
};

// Pure decision mirror of the nemochonk_quant.cu W137-C block (Wave-139-A).
constexpr Dispatch classify(bool band, bool w137c_on, bool limited, bool add_to_y,
                            bool has_early_stop, bool residual_fused) {
    if (!band || !w137c_on) return Dispatch::kNotBand;
    if (limited) return Dispatch::kFallbackLimited;
    if (add_to_y && !residual_fused) return Dispatch::kFallbackAddToY;
    if (has_early_stop && !residual_fused) return Dispatch::kFallbackEarlyStop;
    return Dispatch::kTryPath;
}

} // namespace hf::nemochonk::w139a
