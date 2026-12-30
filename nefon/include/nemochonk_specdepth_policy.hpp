#pragma once
// ============================================================================
// Wave-92 Part A: Entropy-Coupled-SpecDepth Policy Loader & Routing State Machine
//
// Core v7.5-S Companion Family #7 (`specdepth_policy_v1.json`):
//   - Strictly default-OFF (`NEFON_SPECDEPTH_POLICY_PATH=""`, 0 B VRAM, 0 overhead)
//   - Enforces `effective_mode == "w83_graphs_only"`, `easy_depth == "1x1"`,
//     `allowed_M == {1, 4}`, `extra_vram_bytes == 0`, `new_hip_graphs_required == 0`,
//     `fallback_triggered == false`, `feasible_at_target_iso_tps == true`,
//     sigmoid consistency, and 64-lowercase-hex `config_sha256`.
//   - Rung A0 zero-sync decision logic uses `H_min(p1)` (conservative lower bound)
//     plus optional `h_prev_exact` when already materialized, with explicit
//     `SignalMode::ExactOnly` and `SignalMode::P1Surrogate` modes.
//   - Never mutates `v4_skip_request_` or `v4_request_effort_tier_`; engine
//     applies depth via transient RAII `ScopedSpecDepthOverride`.
//
// Pure C++20 standalone header: zero CUDA/HIP headers, zero new dependencies.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "json.hpp"
#endif

namespace hf {
namespace nemochonk {
namespace specdepth {

inline constexpr uint64_t kSpecDepthPrefixSaltTag = 0x5350454344455054ULL; // "SPECDEPT"
inline constexpr int      kMaxDraftTracked        = 8;

enum class SpecDepthRoute : uint8_t {
    Easy_1x1_M4 = 0, // k_micro=1, r_macro=1, verify M=4 (draft_k=3)
    Med_3x1_M4  = 1, // k_micro=3, r_macro=1, verify M=4 (draft_k=3)
    Hard_3x2_M4 = 2, // k_micro=3, r_macro=2 (clamped to 1 if !macro_r2_available), verify M=4
    Hard_3x2_M1 = 3, // k_micro=3, r_macro=2 (clamped to 1 if !macro_r2_available), verify M=1 (dk=0)
};

enum class SignalMode : uint8_t {
    HMinFromP1  = 0, // 0 B VRAM, 0.00 ms extra sync (conservative lower bound!)
    ExactOnly   = 1, // escalate only when exact H (logits / top-20 / Rung A1) is present
    P1Surrogate = 2, // explicit opt-in calibrated threshold on p1
};

inline const char* route_name(SpecDepthRoute r) noexcept {
    switch (r) {
        case SpecDepthRoute::Easy_1x1_M4: return "easy_1x1_m4";
        case SpecDepthRoute::Med_3x1_M4:  return "med_3x1_m4";
        case SpecDepthRoute::Hard_3x2_M4: return "hard_3x2_m4";
        case SpecDepthRoute::Hard_3x2_M1: return "hard_3x2_m1";
    }
    return "unknown";
}

struct SpecDepthPolicy {
    bool             loaded = false;
    bool             enabled = false;
    std::string      config_sha256;
    uint64_t         config_sha256_lo64 = 0;
    std::string      effective_mode;            // strictly "w83_graphs_only"
    std::string      easy_depth;                // strictly "1x1"
    std::vector<int> allowed_m;                 // strictly {1, 4} (sorted, unique)
    int              extra_vram_bytes = 0;      // strictly 0
    int              new_hip_graphs_required = 0; // strictly 0
    bool             fallback_triggered = false;
    bool             feasible_at_target_iso_tps = true;

    // Thresholds
    int   easy_k_micro     = 1;           // must == 1
    int   easy_m_flat      = 4;           // must be in {1, 4}
    int   easy_m_turbo     = 4;           // must be in {1, 4}
    int   med_k_micro      = 3;           // 1..3
    int   hard_k_micro     = 3;           // 1..3
    int   hard_r_macro     = 2;           // 1..2 (clamped to 1 if !macro_r2_available)
    float h_easy_nats      = 1.596853f;
    float h_hard_nats      = 1.949146f;
    float h_turbo_nats     = 1.596853f;
    float logreg_a         = 5.221778f;
    float logreg_b         = -11.226394f;
    float p_hard_threshold = 0.259535f;
    float tau_m1           = 0.20688f;
    float tau_multi        = -1.326549f;
    float target_iso_tps   = 200.0f;

    // Options
    SignalMode signal_mode               = SignalMode::HMinFromP1;
    bool       allow_persistent          = false;
    // Wave-100 T2 (Tri-Stage BP-CTC Stage A): default OFF; when enabled lifts persistent
    // restriction cleanly and routes Verbatim/Deterministic spans (SpecSplice-K12 / Grammar / H<=0.15)
    // directly to Base 1x1 without wasting V4 macro passes.
    bool       persistent_bp_ctc_enabled = false;
    float      verbatim_h_bypass_nats    = 0.15f;

    // Runtime caps set at boot from engine capability (fail-closed)
    bool macro_r2_available    = false;
    int  max_k_micro_available = 3;

    bool effective_allow_persistent() const noexcept {
        return allow_persistent || persistent_bp_ctc_enabled;
    }

    int effective_hard_r_macro() const noexcept {
        return (macro_r2_available && hard_r_macro >= 2) ? 2 : 1;
    }
    int effective_med_k_micro() const noexcept {
        return std::clamp(std::min(med_k_micro, max_k_micro_available), 1, 3);
    }
    int effective_hard_k_micro() const noexcept {
        return std::clamp(std::min(hard_k_micro, max_k_micro_available), 1, 3);
    }
    uint64_t prefix_isolation_salt() const noexcept {
        return enabled ? (kSpecDepthPrefixSaltTag ^ config_sha256_lo64) : 0ULL;
    }
};

struct SpecDepthInput {
    int          dk = 0;                 // proposed draft count (0..max_dk)
    const float* p1 = nullptr;           // [p1_count] top-1 draft probs (may be null)
    int          p1_count = 0;
    const float* exact_h = nullptr;      // optional [exact_h_count] exact entropies (Rung A1 hook)
    int          exact_h_count = 0;
    float        h_prev_exact = 0.0f;    // optional exact H from previous full-logits/top-20 step
    bool         h_prev_exact_fresh = false;
    bool         effort_is_none = false; // reasoning_effort == "none" / V4EffortTier::None
    bool         persistent_mode = false;// persistent_mode / V4EffortTier::Persistent
    bool         bypass_active = false;  // batch/guest/grammar/deepconf/tree2/rwf
    bool         mtp_draft_source = false; // true iff dk came from MTP so p1[] aligns with drafts
    bool         verbatim_deterministic_span = false; // Wave-100 T2: SpecSplice-K12 / Grammar deterministic span
    float        p1_surrogate_hard = 0.50f;
    float        p1_surrogate_easy = 0.80f;
};

struct SpecDepthDecision {
    bool           applied = false;      // false => bypass; legacy verify untouched
    SpecDepthRoute route = SpecDepthRoute::Easy_1x1_M4;
    int            eff_dk = 0;           // possibly clamped to 0 for Hard_3x2_M1
    int            k_micro_override = 0; // 0 = legacy, else {1, 2, 3}
    int            r_macro_override = 0; // 0 = legacy, else {1, 2}
    float          h0 = 0.0f;
    float          h_round = 0.0f;
    float          p_hard_0 = 0.0f;
    float          p_hard_round = 0.0f;
    int            evict_v4_tier_override = -1; // -1=legacy, 0=Base 1x1, 1=V4 3x1, 2=V4 3x2
};

inline bool is_lower_hex_64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

inline uint64_t parse_hex_lo64(std::string_view hex64) noexcept {
    if (hex64.size() < 16u) return 0ULL;
    uint64_t v = 0ULL;
    for (size_t i = 0u; i < 16u; ++i) {
        const char c = hex64[hex64.size() - 16u + i];
        uint64_t d = 0ULL;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + (c - 'a'));
        else return 0ULL;
        v = (v << 4) | d;
    }
    return v;
}

inline double sigmoid_f64(double x) noexcept {
    if (!std::isfinite(x)) return (x > 0.0) ? 1.0 : 0.0;
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline float sigmoid_f32(float x) noexcept {
    return static_cast<float>(sigmoid_f64(static_cast<double>(x)));
}

// Exact minimum Shannon entropy (nats) consistent with top-1 probability p1:
//   H_min(p1) = -(m * p1 * ln(p1) + rem * ln(rem)), m = floor(1/p1), rem = 1 - m*p1.
// Matches nemochonk_engine.cu:17943-17951 while using double internally to avoid
// float floor(1/0.2) == 4 truncation noise.
inline float h_min_from_p1(float p1) noexcept {
    if (!(std::isfinite(p1) && p1 > 1e-7f && p1 <= 1.0f)) return 0.0f;
    if (p1 >= 1.0f - 1e-7f) return 0.0f;
    const double p = static_cast<double>(p1);
    const double m = std::floor(1.0 / p + 1e-12);
    const double rem = std::max(0.0, 1.0 - m * p);
    double h = -m * p * std::log(p);
    if (rem > 1e-12) h -= rem * std::log(rem);
    if (!std::isfinite(h) || h < 0.0) return 0.0f;
    return static_cast<float>(std::min(h, 12.0));
}

// Wave-96: Exact single-pass online Shannon entropy accumulator (0 B extra permanent VRAM):
//   H = ln(Z) - (1 / Z) * sum_i exp(z_i - m) * (z_i - m)
// Matches the exact GPU reduction inside draft_head_16k/20k (NEFON_SPECDEPTH_EXACT_ENTROPY=1).
struct OnlineSoftmaxEntropyState {
    float m_run = -INFINITY;
    float s_run = 0.0f;
    float sz_run = 0.0f;

    void update(float val) noexcept {
        if (std::isfinite(val)) {
            if (val > m_run) {
                if (m_run > -INFINITY && s_run > 0.0f) {
                    const float delta = m_run - val;
                    const float alpha = std::exp(delta);
                    sz_run = (alpha > 0.0f) ? (alpha * (sz_run + delta * s_run)) : 0.0f;
                    s_run = s_run * alpha + 1.0f;
                } else {
                    s_run = 1.0f;
                    sz_run = 0.0f;
                }
                m_run = val;
            } else if (std::isfinite(m_run)) {
                const float d = val - m_run;
                const float e = std::exp(d);
                s_run += e;
                if (e > 0.0f) sz_run += d * e;
            }
        } else if (val == INFINITY) {
            m_run = INFINITY;
            s_run = INFINITY;
            sz_run = 0.0f;
        }
    }

    void merge(float om, float os, float osz) noexcept {
        const float nm = std::fmax(m_run, om);
        if (nm > -INFINITY) {
            if (std::isfinite(nm)) {
                float ns = 0.0f;
                float nsz = 0.0f;
                if (m_run > -INFINITY && s_run > 0.0f) {
                    const float da = m_run - nm;
                    const float a = std::exp(da);
                    if (a > 0.0f) {
                        ns += s_run * a;
                        nsz += a * (sz_run + da * s_run);
                    }
                }
                if (om > -INFINITY && os > 0.0f) {
                    const float db = om - nm;
                    const float b = std::exp(db);
                    if (b > 0.0f) {
                        ns += os * b;
                        nsz += b * (osz + db * os);
                    }
                }
                s_run = ns;
                sz_run = nsz;
            } else {
                s_run = ((m_run == nm) ? s_run : 0.0f) + ((om == nm) ? os : 0.0f);
                sz_run = 0.0f;
            }
            m_run = nm;
        }
    }

    float finalize_entropy_nats() const noexcept {
        if (!(std::isfinite(m_run) && std::isfinite(s_run) && s_run > 0.0f && std::isfinite(sz_run))) {
            return 0.0f;
        }
        const float h = std::log(s_run) - (sz_run / s_run);
        if (!std::isfinite(h) || h < 0.0f) return 0.0f;
        return std::min(h, 12.0f);
    }
};

// Helper retaining validated Lagrangian shadow thresholds (tau_m1, tau_multi)
// for future specdepth_policy_v2.json Lagrangian feature exports.
inline float lagrangian_route_score(const SpecDepthPolicy& p, float p_hard, bool isolate_m1) noexcept {
    return p_hard - (isolate_m1 ? p.tau_m1 : p.tau_multi);
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

namespace detail {

inline bool read_strict_int(const nlohmann::json& obj, const char* key, int& out, std::string& err) {
    if (!obj.contains(key)) {
        err = std::string("missing required integer field '") + key + "'";
        return false;
    }
    const auto& v = obj[key];
    if (!v.is_number_integer() || v.is_boolean()) {
        err = std::string("field '") + key + "' must be an integer";
        return false;
    }
    const int64_t iv = v.get<int64_t>();
    if (iv < static_cast<int64_t>(INT32_MIN) || iv > static_cast<int64_t>(INT32_MAX)) {
        err = std::string("field '") + key + "' out of int32 range";
        return false;
    }
    out = static_cast<int>(iv);
    return true;
}

inline bool read_strict_bool(const nlohmann::json& obj, const char* key, bool& out, std::string& err) {
    if (!obj.contains(key) || !obj[key].is_boolean()) {
        err = std::string("field '") + key + "' must be a boolean";
        return false;
    }
    out = obj[key].get<bool>();
    return true;
}

inline bool read_strict_string(const nlohmann::json& obj, const char* key, std::string& out, std::string& err) {
    if (!obj.contains(key) || !obj[key].is_string()) {
        err = std::string("field '") + key + "' must be a string";
        return false;
    }
    out = obj[key].get<std::string>();
    return true;
}

inline bool read_strict_float(const nlohmann::json& obj, const char* key, float& out, std::string& err) {
    if (!obj.contains(key)) {
        err = std::string("missing required numeric field '") + key + "'";
        return false;
    }
    const auto& v = obj[key];
    if (!v.is_number() || v.is_boolean()) {
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        err = std::string("field '") + key + "' must be finite";
        return false;
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        err = std::string("field '") + key + "' overflows float32";
        return false;
    }
    out = f;
    return true;
}

} // namespace detail

inline bool parse_specdepth_policy_json(
    const std::string& json_text,
    SpecDepthPolicy& out,
    std::string& err)
{
    out = SpecDepthPolicy{};
    err.clear();

    const nlohmann::json j = nlohmann::json::parse(json_text, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) {
        err = "invalid JSON or root is not an object";
        return false;
    }

    SpecDepthPolicy p{};
    std::string schema;
    if (!detail::read_strict_string(j, "schema_version", schema, err) ||
        schema != "nemochonk_specdepth_policy_v1") {
        if (err.empty()) err = "unsupported schema_version (expected 'nemochonk_specdepth_policy_v1')";
        return false;
    }

    if (!detail::read_strict_string(j, "effective_mode", p.effective_mode, err) ||
        p.effective_mode != "w83_graphs_only") {
        if (err.empty()) err = "effective_mode must be 'w83_graphs_only'";
        return false;
    }
    if (j.contains("requested_mode")) {
        std::string req_mode;
        if (!detail::read_strict_string(j, "requested_mode", req_mode, err) ||
            req_mode != "w83_graphs_only") {
            if (err.empty()) err = "requested_mode must be 'w83_graphs_only'";
            return false;
        }
    }

    if (!detail::read_strict_string(j, "easy_depth", p.easy_depth, err) ||
        p.easy_depth != "1x1") {
        if (err.empty()) err = "easy_depth must be '1x1'";
        return false;
    }

    if (!j.contains("allowed_M") || !j["allowed_M"].is_array()) {
        err = "allowed_M must be an integer array equal to [1, 4]";
        return false;
    }
    for (const auto& el : j["allowed_M"]) {
        if (!el.is_number_integer() || el.is_boolean()) {
            err = "allowed_M elements must be integers";
            return false;
        }
        const int64_t mv = el.get<int64_t>();
        if (mv < 1 || mv > 64) {
            err = "allowed_M element out of range";
            return false;
        }
        p.allowed_m.push_back(static_cast<int>(mv));
    }
    std::sort(p.allowed_m.begin(), p.allowed_m.end());
    p.allowed_m.erase(std::unique(p.allowed_m.begin(), p.allowed_m.end()), p.allowed_m.end());
    if (p.allowed_m.size() != 2u || p.allowed_m[0] != 1 || p.allowed_m[1] != 4 ||
        j["allowed_M"].size() != 2u) {
        err = "allowed_M must equal exact set [1, 4] (rejects M=2/3/5/6 graph expansions)";
        return false;
    }

    if (!detail::read_strict_int(j, "extra_vram_bytes", p.extra_vram_bytes, err) ||
        p.extra_vram_bytes != 0) {
        if (err.empty()) err = "extra_vram_bytes must be 0";
        return false;
    }
    if (!detail::read_strict_int(j, "new_hip_graphs_required", p.new_hip_graphs_required, err) ||
        p.new_hip_graphs_required != 0) {
        if (err.empty()) err = "new_hip_graphs_required must be 0";
        return false;
    }
    if (!detail::read_strict_bool(j, "fallback_triggered", p.fallback_triggered, err) ||
        p.fallback_triggered) {
        if (err.empty()) err = "fallback_triggered must be false";
        return false;
    }
    if (!detail::read_strict_bool(j, "feasible_at_target_iso_tps", p.feasible_at_target_iso_tps, err) ||
        !p.feasible_at_target_iso_tps) {
        if (err.empty()) err = "feasible_at_target_iso_tps must be true";
        return false;
    }
    if (!detail::read_strict_float(j, "target_iso_tps", p.target_iso_tps, err) ||
        !(p.target_iso_tps > 0.0f)) {
        if (err.empty()) err = "target_iso_tps must be > 0";
        return false;
    }
    if (!detail::read_strict_string(j, "config_sha256", p.config_sha256, err) ||
        !is_lower_hex_64(p.config_sha256)) {
        if (err.empty()) err = "config_sha256 must be 64 lowercase hex characters";
        return false;
    }
    p.config_sha256_lo64 = parse_hex_lo64(p.config_sha256);

    if (!j.contains("thresholds") || !j["thresholds"].is_object()) {
        err = "missing required 'thresholds' object";
        return false;
    }
    const auto& th = j["thresholds"];
    if (!detail::read_strict_int(th, "easy_k_micro", p.easy_k_micro, err) ||
        !detail::read_strict_int(th, "easy_m_flat", p.easy_m_flat, err) ||
        !detail::read_strict_int(th, "easy_m_turbo", p.easy_m_turbo, err) ||
        !detail::read_strict_int(th, "med_k_micro", p.med_k_micro, err) ||
        !detail::read_strict_int(th, "hard_k_micro", p.hard_k_micro, err) ||
        !detail::read_strict_int(th, "hard_r_macro", p.hard_r_macro, err) ||
        !detail::read_strict_float(th, "h_easy_nats", p.h_easy_nats, err) ||
        !detail::read_strict_float(th, "h_hard_nats", p.h_hard_nats, err) ||
        !detail::read_strict_float(th, "h_turbo_nats", p.h_turbo_nats, err) ||
        !detail::read_strict_float(th, "logreg_a", p.logreg_a, err) ||
        !detail::read_strict_float(th, "logreg_b", p.logreg_b, err) ||
        !detail::read_strict_float(th, "p_hard_threshold", p.p_hard_threshold, err) ||
        !detail::read_strict_float(th, "tau_m1", p.tau_m1, err) ||
        !detail::read_strict_float(th, "tau_multi", p.tau_multi, err)) {
        return false;
    }

    if (p.easy_k_micro != 1) {
        err = "thresholds.easy_k_micro must be 1";
        return false;
    }
    if (p.easy_m_flat != 1 && p.easy_m_flat != 4) {
        err = "thresholds.easy_m_flat must be in {1, 4}";
        return false;
    }
    if (p.easy_m_turbo != 1 && p.easy_m_turbo != 4) {
        err = "thresholds.easy_m_turbo must be in {1, 4}";
        return false;
    }
    if (p.med_k_micro < 1 || p.med_k_micro > 3) {
        err = "thresholds.med_k_micro must be in {1, 2, 3}";
        return false;
    }
    if (p.hard_k_micro < 1 || p.hard_k_micro > 3) {
        err = "thresholds.hard_k_micro must be in {1, 2, 3}";
        return false;
    }
    if (p.hard_r_macro < 1 || p.hard_r_macro > 2) {
        err = "thresholds.hard_r_macro must be in {1, 2}";
        return false;
    }
    if (p.h_easy_nats < 0.0f) {
        err = "thresholds.h_easy_nats must be >= 0";
        return false;
    }
    if (p.h_hard_nats < p.h_easy_nats) {
        err = "thresholds.h_hard_nats must be >= thresholds.h_easy_nats";
        return false;
    }
    if (p.h_turbo_nats < 0.0f) {
        err = "thresholds.h_turbo_nats must be >= 0";
        return false;
    }
    if (p.logreg_a <= 0.0f) {
        err = "thresholds.logreg_a must be > 0";
        return false;
    }
    if (!(p.p_hard_threshold > 0.0f && p.p_hard_threshold < 1.0f)) {
        err = "thresholds.p_hard_threshold must be strictly in (0, 1)";
        return false;
    }

    const double sig_at_hard = sigmoid_f64(
        static_cast<double>(p.logreg_a) * static_cast<double>(p.h_hard_nats) +
        static_cast<double>(p.logreg_b));
    if (std::fabs(sig_at_hard - static_cast<double>(p.p_hard_threshold)) > 1e-3) {
        err = "sigmoid(logreg_a * h_hard_nats + logreg_b) disagrees with p_hard_threshold (>1e-3)";
        return false;
    }

    p.loaded = true;
    p.enabled = true;
    out = std::move(p);
    return true;
}

inline bool load_specdepth_policy_json(
    const std::string& path,
    SpecDepthPolicy& out,
    std::string& err)
{
    out = SpecDepthPolicy{};
    err.clear();
    if (path.empty()) {
        err = "empty policy path";
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open policy file '" + path + "'";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        err = "failed reading policy file '" + path + "'";
        return false;
    }
    return parse_specdepth_policy_json(oss.str(), out, err);
}

#endif // CPU-only JSON loader

// Zero-sync per-round SpecDepth routing decision (Rung A0).
// Hard-bypasses when disabled, effort="none", persistent (unless opted in), or
// any incompatible decode path (batch/guest/grammar/deepconf/tree2/rwf).
inline SpecDepthDecision decide_specdepth_round(
    const SpecDepthPolicy& policy,
    const SpecDepthInput& in) noexcept
{
    SpecDepthDecision dec{};
    dec.eff_dk = in.dk;

    if (!policy.loaded || !policy.enabled ||
        in.effort_is_none ||
        (in.persistent_mode && !policy.effective_allow_persistent()) ||
        in.bypass_active) {
        return dec;
    }

    // Wave-100 T2 Stage A: Verbatim / Deterministic Span Bypass (SpecSplice-K12 / Grammar -> Base 1x1).
    if (policy.persistent_bp_ctc_enabled && in.verbatim_deterministic_span && in.dk > 0) {
        dec.applied = true;
        dec.route = SpecDepthRoute::Easy_1x1_M4;
        dec.eff_dk = in.dk;
        dec.k_micro_override = 1;
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 0;
        return dec;
    }

    const int n_draft = std::clamp(in.dk, 0, kMaxDraftTracked);
    std::array<float, kMaxDraftTracked> h_vec{};
    bool has_entropy_signal = in.h_prev_exact_fresh && std::isfinite(in.h_prev_exact) && in.h_prev_exact >= 0.0f;
    for (int j = 0; j < n_draft; ++j) {
        float hj = 0.0f;
        if (in.exact_h != nullptr && j < in.exact_h_count &&
            std::isfinite(in.exact_h[j]) && in.exact_h[j] >= 0.0f) {
            hj = in.exact_h[j];
            has_entropy_signal = true;
        } else if (policy.signal_mode == SignalMode::ExactOnly) {
            if (j == 0 && in.h_prev_exact_fresh &&
                std::isfinite(in.h_prev_exact) && in.h_prev_exact >= 0.0f) {
                hj = in.h_prev_exact;
                has_entropy_signal = true;
            }
        } else if (policy.signal_mode == SignalMode::P1Surrogate) {
            if (in.mtp_draft_source && in.p1 != nullptr && j < in.p1_count &&
                std::isfinite(in.p1[j]) && in.p1[j] >= 0.0f && in.p1[j] <= 1.0f) {
                if (in.p1[j] <= in.p1_surrogate_hard) hj = policy.h_hard_nats;
                else if (in.p1[j] <= in.p1_surrogate_easy) hj = policy.h_easy_nats;
                else hj = 0.0f;
                has_entropy_signal = true;
            }
        } else {
            // SignalMode::HMinFromP1 (default Rung A0: conservative lower bound, 0 extra sync).
            if (in.mtp_draft_source && in.p1 != nullptr && j < in.p1_count &&
                std::isfinite(in.p1[j]) && in.p1[j] > 1e-7f && in.p1[j] <= 1.0f) {
                hj = h_min_from_p1(in.p1[j]);
                has_entropy_signal = true;
            }
            if (j == 0 && in.h_prev_exact_fresh &&
                std::isfinite(in.h_prev_exact) && in.h_prev_exact > hj) {
                hj = in.h_prev_exact;
                has_entropy_signal = true;
            }
        }
        h_vec[static_cast<size_t>(j)] = hj;
    }

    const float h_prev = (in.h_prev_exact_fresh && std::isfinite(in.h_prev_exact) && in.h_prev_exact > 0.0f)
        ? in.h_prev_exact : 0.0f;
    const float h0 = (n_draft > 0) ? h_vec[0] : h_prev;
    float h_tail_max = 0.0f;
    for (int j = 1; j < n_draft; ++j) {
        if (h_vec[static_cast<size_t>(j)] > h_tail_max) h_tail_max = h_vec[static_cast<size_t>(j)];
    }
    const float h_round = std::max(h0, h_tail_max);
    const float p_hard_0 = static_cast<float>(sigmoid_f64(
        static_cast<double>(policy.logreg_a) * static_cast<double>(h0) +
        static_cast<double>(policy.logreg_b)));
    const float p_hard_r = static_cast<float>(sigmoid_f64(
        static_cast<double>(policy.logreg_a) * static_cast<double>(h_round) +
        static_cast<double>(policy.logreg_b)));

    dec.applied = true;
    dec.h0 = h0;
    dec.h_round = h_round;
    dec.p_hard_0 = p_hard_0;
    dec.p_hard_round = p_hard_r;

    // Wave-100 T2 Stage A: Low-entropy deterministic span bypass (H <= 0.15 nats -> Base 1x1).
    if (policy.persistent_bp_ctc_enabled && in.dk > 0 && has_entropy_signal &&
        std::isfinite(policy.verbatim_h_bypass_nats) &&
        h_round <= policy.verbatim_h_bypass_nats) {
        dec.route = SpecDepthRoute::Easy_1x1_M4;
        dec.eff_dk = in.dk;
        dec.k_micro_override = 1;
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 0;
        return dec;
    }

    const int eff_hard_k = policy.effective_hard_k_micro();
    const int eff_hard_r = policy.effective_hard_r_macro();
    const int eff_med_k  = policy.effective_med_k_micro();

    const bool pos0_hard = (p_hard_0 >= policy.p_hard_threshold && h0 >= policy.h_hard_nats);
    if (in.dk <= 0) {
        if (!pos0_hard) {
            // Wave-93 P1-1: never blindly escalate trivial M=1 rounds (e.g. rem_toks==1 or !can_mtp)
            // when pos-0 is not hard; preserve the request's base M=1 V4 depth.
            dec.applied = false;
            return dec;
        }
        dec.route = SpecDepthRoute::Hard_3x2_M1;
        dec.eff_dk = 0;
        dec.k_micro_override = eff_hard_k;
        // Wave-93 P0-2: M=1 eval_step has no emit_v4_macro_r2_body (new_hip_graphs_required==0);
        // honestly cap r_macro=1 and EvictPlanner tier=1 instead of polluting tier-2 3x2 timings.
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 1;
    } else if (pos0_hard) {
        dec.route = SpecDepthRoute::Hard_3x2_M1;
        dec.eff_dk = 0; // isolate pos-0 hard token (Z1 0% rejected-tail waste)
        dec.k_micro_override = eff_hard_k;
        // Wave-93 P0-2: M=1 eval_step has no emit_v4_macro_r2_body (new_hip_graphs_required==0);
        // honestly cap r_macro=1 and EvictPlanner tier=1 instead of polluting tier-2 3x2 timings.
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 1;
    } else if (h_round >= policy.h_hard_nats || p_hard_r >= policy.p_hard_threshold) {
        dec.route = SpecDepthRoute::Hard_3x2_M4;
        dec.eff_dk = in.dk; // pass through non-MTP dk in {1,2} without new M=4 padding graph
        dec.k_micro_override = eff_hard_k;
        dec.r_macro_override = eff_hard_r;
        dec.evict_v4_tier_override = (eff_hard_r >= 2) ? 2 : 1;
    } else if (h_round >= policy.h_easy_nats) {
        dec.route = SpecDepthRoute::Med_3x1_M4;
        dec.eff_dk = in.dk;
        dec.k_micro_override = eff_med_k;
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 1;
    } else {
        dec.route = SpecDepthRoute::Easy_1x1_M4;
        dec.eff_dk = in.dk;
        dec.k_micro_override = 1;
        dec.r_macro_override = 1;
        dec.evict_v4_tier_override = 0;
    }
    return dec;
}

} // namespace specdepth
} // namespace nemochonk
} // namespace hf
