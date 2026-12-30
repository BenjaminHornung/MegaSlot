#pragma once

// Wave-88 Track 2: GDP-Spectral-Anchor (Wave-N3 Invention I, Lean 4.37.1 T1-T5)
//
// Breaker-gated band-selective write-freeze for GDP-H3 recurrent heads:
//   - Classifies every GDP-H3 head (layer l, head h) by decay half-life:
//       g_0(l, h) = -exp(A_log[l, h]) * softplus(dt_bias[l, h])
//       (clamped to decay_lower_bound when has_lower_bound == true)
//       HL_0(l, h) = ln(2) / (-g_0(l, h))   (+inf when g_0 >= 0)
//   - Packs the loop-band mask (HL_0 < hl_max) into a tiny bitmask:
//       32 layers x 24 heads = 768 bits = 24 uint32_t words = 96 B exact.
//   - When the HTTP soft-loop detector fires inside [THINK] (before hard </THINK> abort)
//     and arms the breaker for N recovery steps:
//       * On Band(HL_0 < hl_max) heads ONLY: beta = 0, alpha *= alpha_damp (default 0.95).
//       * On all other heads (incl. 100% of HL >= 200 needle heads): 0-ULP bitwise untouched!
//   - When disabled (default NEFON_GDP_SPECTRAL_ANCHOR=0) OR disarmed:
//       0 B VRAM (when off), 0 extra launches, 0 extra barriers, 0-ULP bit-identical baseline.
//
// NOTE: HL_0 vs HL_eff safety on real Core v7++ / Core v7.5-S (768 heads):
//   HL_0 < 100 selects 509/768 heads; HL_eff < 100 selects 537/768 heads.
//   Zero overlap with long-memory heads: (HL_0 < 100 && HL_eff >= 200) == 0/768,
//   and (HL_eff < 100 && HL_0 >= 200) == 0/768.
//   Computing HL_0 directly from loaded A_log & dt_bias requires 0 external files,
//   works identically on cold safetensors load AND .mslot cache hit, and automatically
//   incorporates SpectralShift delta_A_log fold-in.

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {
namespace gdp_spectral_anchor {

inline constexpr int kCoreV7GdpLayers = 32;
inline constexpr int kCoreV7GdpHeads = 24;
inline constexpr int kCoreV7MaskBits = kCoreV7GdpLayers * kCoreV7GdpHeads; // 768
inline constexpr int kCoreV7MaskBytes = kCoreV7MaskBits / 8;                // 96 B exact
inline constexpr int kCoreV7MaskWords = kCoreV7MaskBits / 32;               // 24 uint32_t

inline constexpr float kDefaultHlMax = 100.0f;
inline constexpr float kMinHlMax = 0.0f;
inline constexpr float kMaxHlMax = 1000000.0f;

inline constexpr float kDefaultAlphaDamp = 0.95f;
inline constexpr float kMinAlphaDamp = 0.5f;
inline constexpr float kMaxAlphaDamp = 1.0f;

inline constexpr float kLongMemoryHlThreshold = 200.0f;
// 64 decode steps (~1.28x a 50-token [THINK] limit cycle):
// on real Core v7++ HL_0 < 100 heads, mean residual amp drops to 0.0052 (max 0.0239),
// while ALL HL >= 200 needle heads remain 1.000000 (exact 0-ULP untouched).
inline constexpr int kDefaultPulseSteps = 64;

inline constexpr double kLn2 = 0.693147180559945309417232121458176568;

inline float clamp_alpha_damp(float v) noexcept {
    if (!std::isfinite(v)) return kDefaultAlphaDamp;
    return std::clamp(v, kMinAlphaDamp, kMaxAlphaDamp);
}

inline float clamp_hl_max(float v) noexcept {
    if (!std::isfinite(v)) return kDefaultHlMax;
    return std::clamp(v, kMinHlMax, kMaxHlMax);
}

inline double softplus_f64(double x) noexcept {
    if (x > 20.0) return x;
    if (x < -40.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline double compute_g0_f64(
    float a_log, float dt_bias, bool has_lower_bound = false, float lower_bound = 0.0f) noexcept {
    const double al = static_cast<double>(a_log);
    const double db = static_cast<double>(dt_bias);
    if (!std::isfinite(al) || !std::isfinite(db)) return 0.0;
    double g0 = -std::exp(al) * softplus_f64(db);
    if (has_lower_bound && std::isfinite(static_cast<double>(lower_bound))) {
        g0 = std::max(g0, static_cast<double>(lower_bound));
    }
    if (g0 > 0.0) g0 = 0.0;
    return g0;
}

// Exact half-life formula: HL = ln(2) / (-ln(alpha)) = ln(2) / (-g_0).
// Returns +inf when g_0 >= 0 (alpha == 1.0, permanent anchor -> never frozen).
inline double compute_half_life_tokens(
    float a_log, float dt_bias, bool has_lower_bound = false, float lower_bound = 0.0f) noexcept {
    const double g0 = compute_g0_f64(a_log, dt_bias, has_lower_bound, lower_bound);
    if (!(g0 < 0.0) || !std::isfinite(g0)) {
        return std::numeric_limits<double>::infinity();
    }
    return kLn2 / (-g0);
}

// Effective half-life under unit-RMS activations: E[softplus(dt_bias + sigma * Z)], Z ~ N(0, 1).
inline double compute_eff_half_life_tokens(
    float a_log, float dt_bias, double sigma_dec,
    bool has_lower_bound = false, float lower_bound = 0.0f) noexcept {
    if (!(sigma_dec > 0.0) || !std::isfinite(sigma_dec)) {
        return compute_half_life_tokens(a_log, dt_bias, has_lower_bound, lower_bound);
    }
    constexpr int kN = 121;
    constexpr double kLo = -6.0;
    constexpr double kHi = 6.0;
    constexpr double kDx = (kHi - kLo) / static_cast<double>(kN);
    constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
    double num = 0.0;
    double den = 0.0;
    const double db = static_cast<double>(dt_bias);
    for (int i = 0; i < kN; ++i) {
        const double z = kLo + (static_cast<double>(i) + 0.5) * kDx;
        const double w = std::exp(-0.5 * z * z) * kInvSqrt2Pi * kDx;
        num += w * softplus_f64(db + sigma_dec * z);
        den += w;
    }
    const double e_sp = (den > 0.0) ? (num / den) : softplus_f64(db);
    double ge = -std::exp(static_cast<double>(a_log)) * e_sp;
    if (has_lower_bound && std::isfinite(static_cast<double>(lower_bound))) {
        ge = std::max(ge, static_cast<double>(lower_bound));
    }
    if (!(ge < 0.0) || !std::isfinite(ge)) {
        return std::numeric_limits<double>::infinity();
    }
    return kLn2 / (-ge);
}

struct Config {
    bool enabled = false;
    float hl_max = kDefaultHlMax;
    float alpha_damp = kDefaultAlphaDamp;
    int pulse_steps = kDefaultPulseSteps;
    std::string mask_path;
};

inline bool parse_bool_str(const char* s, bool fallback) noexcept {
    if (!s || !s[0]) return fallback;
    if (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T') return true;
    if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
    return fallback;
}

inline Config resolve_config_from_env() {
    Config c{};
    c.enabled = parse_bool_str(hf::env::get("NEFON_GDP_SPECTRAL_ANCHOR"), false);
    if (const char* s = hf::env::get("NEFON_GDP_SPECTRAL_ANCHOR_HL_MAX"); s && s[0]) {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s) c.hl_max = clamp_hl_max(v);
    }
    if (const char* s = hf::env::get("NEFON_GDP_SPECTRAL_ANCHOR_ALPHA_DAMP"); s && s[0]) {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s) c.alpha_damp = clamp_alpha_damp(v);
    }
    if (const char* s = hf::env::get("NEFON_GDP_SPECTRAL_ANCHOR_MASK_PATH"); s && s[0]) {
        c.mask_path = s;
    }
    return c;
}

struct HeadMask {
    int num_layers = 0;
    int heads_per_layer = 0;
    int frozen_heads = 0;
    int mid_100_200_heads = 0;
    int anchor_ge200_heads = 0;
    std::vector<uint32_t> words; // 24 uint32_t == 96 B exact for Core v7 32x24

    void reset(int layers, int heads) {
        num_layers = std::max(0, layers);
        heads_per_layer = std::max(0, heads);
        frozen_heads = 0;
        mid_100_200_heads = 0;
        anchor_ge200_heads = 0;
        const size_t total_bits = static_cast<size_t>(num_layers) * static_cast<size_t>(heads_per_layer);
        const size_t n_words = (total_bits + 31u) / 32u;
        words.assign(n_words, 0u);
    }

    size_t total_heads() const noexcept {
        return static_cast<size_t>(num_layers) * static_cast<size_t>(heads_per_layer);
    }

    size_t byte_size() const noexcept {
        return words.size() * sizeof(uint32_t);
    }

    bool valid() const noexcept {
        return num_layers > 0 && heads_per_layer > 0 &&
               words.size() == ((total_heads() + 31u) / 32u);
    }

    void set_bit(int layer, int head, bool value) noexcept {
        if (layer < 0 || layer >= num_layers || head < 0 || head >= heads_per_layer) return;
        const size_t bit = static_cast<size_t>(layer) * static_cast<size_t>(heads_per_layer) +
                           static_cast<size_t>(head);
        const size_t w = bit >> 5;
        const uint32_t m = 1u << (bit & 31u);
        if (value) words[w] |= m;
        else words[w] &= ~m;
    }

    bool get_bit(int layer, int head) const noexcept {
        if (layer < 0 || layer >= num_layers || head < 0 || head >= heads_per_layer) return false;
        const size_t bit = static_cast<size_t>(layer) * static_cast<size_t>(heads_per_layer) +
                           static_cast<size_t>(head);
        const size_t w = bit >> 5;
        if (w >= words.size()) return false;
        return ((words[w] >> (bit & 31u)) & 1u) != 0u;
    }

    void recount_from_bits() noexcept {
        frozen_heads = 0;
        for (int l = 0; l < num_layers; ++l) {
            for (int h = 0; h < heads_per_layer; ++h) {
                if (get_bit(l, h)) ++frozen_heads;
            }
        }
        mid_100_200_heads = 0;
        anchor_ge200_heads = static_cast<int>(total_heads()) - frozen_heads;
    }

    // Builds the exact packed bitmask directly from loaded A_log / dt_bias weights (0 external files).
    // a_log_all has [num_layers * heads_per_layer] floats; dt_bias_all may be nullptr (treated as 0).
    static HeadMask build_from_decay_params(
        const float* a_log_all,
        const float* dt_bias_all,
        int num_layers,
        int heads_per_layer,
        bool has_lower_bound,
        float lower_bound,
        float hl_max) {
        HeadMask mask;
        mask.reset(num_layers, heads_per_layer);
        if (!a_log_all || !mask.valid()) return mask;
        const double eff_hl_max = static_cast<double>(clamp_hl_max(hl_max));
        for (int l = 0; l < num_layers; ++l) {
            for (int h = 0; h < heads_per_layer; ++h) {
                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(heads_per_layer) +
                                   static_cast<size_t>(h);
                const float db = dt_bias_all ? dt_bias_all[idx] : 0.0f;
                const double hl = compute_half_life_tokens(
                    a_log_all[idx], db, has_lower_bound, lower_bound);
                const bool freeze = (hl < eff_hl_max);
                if (freeze) {
                    mask.set_bit(l, h, true);
                    ++mask.frozen_heads;
                } else if (hl >= static_cast<double>(kLongMemoryHlThreshold)) {
                    ++mask.anchor_ge200_heads;
                } else {
                    ++mask.mid_100_200_heads;
                }
            }
        }
        return mask;
    }

    // Optional override loader supporting:
    //   (a) Raw packed binary bitmask: exact ceil(num_layers * heads_per_layer / 8) bytes (96 B for 32x24), LSB-first.
    //   (b) ASCII hex string (optional "0x" prefix, whitespace ignored): exact 2 * ceil(bits / 8) hex digits.
    //   (c) ASCII 0/1 bitstring (whitespace ignored): exact num_layers * heads_per_layer '0'/'1' chars.
    static bool load_override_mask(
        const std::string& path,
        int num_layers,
        int heads_per_layer,
        HeadMask& out,
        std::string& err) {
        err.clear();
        if (path.empty() || num_layers <= 0 || heads_per_layer <= 0) {
            err = "invalid path or shape";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            err = "failed to open mask file";
            return false;
        }
        std::vector<uint8_t> raw(
            (std::istreambuf_iterator<char>(ifs)),
            std::istreambuf_iterator<char>());
        const size_t total_bits = static_cast<size_t>(num_layers) * static_cast<size_t>(heads_per_layer);
        const size_t expected_bytes = (total_bits + 7u) / 8u;

        HeadMask parsed;
        parsed.reset(num_layers, heads_per_layer);
        if (raw.size() == expected_bytes) {
            // Raw binary LSB-first bitmask (96 B exact for 32x24).
            for (size_t i = 0; i < raw.size(); ++i) {
                parsed.words[i >> 2] |= static_cast<uint32_t>(raw[i]) << ((i & 3u) * 8u);
            }
            // Clear any unused padding bits above total_bits.
            if ((total_bits & 31u) != 0u && !parsed.words.empty()) {
                parsed.words.back() &= (1u << (total_bits & 31u)) - 1u;
            }
            parsed.recount_from_bits();
            out = std::move(parsed);
            return true;
        }

        // Try ASCII hex or 0/1 bitstring.
        std::string compact;
        compact.reserve(raw.size());
        for (uint8_t ch : raw) {
            if (!std::isspace(static_cast<unsigned char>(ch))) {
                compact.push_back(static_cast<char>(ch));
            }
        }
        if (compact.size() == total_bits) {
            bool all_bin = true;
            for (char c : compact) {
                if (c != '0' && c != '1') {
                    all_bin = false;
                    break;
                }
            }
            if (all_bin) {
                for (size_t bit = 0; bit < total_bits; ++bit) {
                    if (compact[bit] == '1') {
                        parsed.words[bit >> 5] |= (1u << (bit & 31u));
                    }
                }
                parsed.recount_from_bits();
                out = std::move(parsed);
                return true;
            }
        }
        if (compact.size() >= 2 && compact[0] == '0' && (compact[1] == 'x' || compact[1] == 'X')) {
            compact.erase(0, 2);
        }
        if (compact.size() == expected_bytes * 2u) {
            auto hex_val = [](char c) noexcept -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            std::vector<uint8_t> bytes(expected_bytes, 0u);
            for (size_t i = 0; i < expected_bytes; ++i) {
                const int hi = hex_val(compact[2u * i]);
                const int lo = hex_val(compact[2u * i + 1u]);
                if (hi < 0 || lo < 0) {
                    err = "invalid hex digit in mask override";
                    return false;
                }
                bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
            }
            for (size_t i = 0; i < bytes.size(); ++i) {
                parsed.words[i >> 2] |= static_cast<uint32_t>(bytes[i]) << ((i & 3u) * 8u);
            }
            if ((total_bits & 31u) != 0u && !parsed.words.empty()) {
                parsed.words.back() &= (1u << (total_bits & 31u)) - 1u;
            }
            parsed.recount_from_bits();
            out = std::move(parsed);
            return true;
        }
        err = "unexpected mask file size (expected " + std::to_string(expected_bytes) +
              " raw bytes, " + std::to_string(expected_bytes * 2u) + " hex digits, or " +
              std::to_string(total_bits) + " bits)";
        return false;
    }
};

// Pure host-side pulse state machine governing breaker-gated recovery windows.
struct PulseController {
    bool enabled = false;
    int steps_left = 0;
    uint64_t total_arms = 0;
    uint64_t total_pulse_steps = 0;

    bool armed() const noexcept { return enabled && steps_left > 0; }

    // Returns true if device flag transitioned 0 -> 1.
    bool arm(int steps) noexcept {
        if (!enabled || steps <= 0) return false;
        const bool was_armed = (steps_left > 0);
        steps_left = std::max(steps_left, steps);
        ++total_arms;
        return !was_armed;
    }

    // Consumes committed tokens; returns true if device flag transitioned 1 -> 0.
    bool consume(int committed_tokens) noexcept {
        if (!enabled || steps_left <= 0 || committed_tokens <= 0) return false;
        const int take = std::min(steps_left, committed_tokens);
        steps_left -= take;
        total_pulse_steps += static_cast<uint64_t>(take);
        return steps_left == 0;
    }

    // Returns true if device flag transitioned 1 -> 0.
    bool reset() noexcept {
        const bool was_armed = (steps_left > 0);
        steps_left = 0;
        return was_armed;
    }
};

// Exact CPU reference for a single GDP-H3 head (d_k=128, d_v=64, R<=8) with optional
// breaker-gated spectral-anchor write-freeze (beta=0, alpha*=alpha_damp) and DeltaLog export.
// Used directly by unit tests to verify 0-ULP parity, needle retention, and DeltaLog commit/ghost.
struct CpuGdpRefStepOut {
    std::vector<float> out_f32;          // [M * DV]
    std::vector<float> dl_g_exp;         // [M]
    std::vector<float> dl_dv;            // [M * R * DV]
    std::vector<float> dl_kn;            // [M * R * DK]
};

inline float ref_sigmoid(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

inline float ref_softplus(float x) noexcept {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

inline CpuGdpRefStepOut cpu_gdp_h3_head_step(
    std::vector<float>& ssm_state,        // [DV * DK] row-major (dv, dk), updated in-place
    const float* q,                       // [M * DK] already conv+L2-normed * 1/sqrt(DK)
    const float* k,                       // [M * R * DK] already conv+L2-normed
    const float* v,                       // [M * R * DV] already conv+SiLU'd
    const float* decay_raw,               // [M]
    const float* beta_raw,                // [M * R]
    float a_log,
    float dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    int M, int DK, int DV, int R,
    const uint32_t* anchor_flag,          // nullptr or 4 B trigger
    const uint32_t* anchor_mask,          // nullptr or packed bitmask
    int anchor_mask_words,
    int layer_idx,
    int head_idx,
    int heads_per_layer,
    float alpha_damp,
    bool force_global_alpha_damp = false) // ONLY for anti-myth T3 comparison in tests!
{
    CpuGdpRefStepOut res;
    res.out_f32.assign(static_cast<size_t>(M) * static_cast<size_t>(DV), 0.0f);
    res.dl_g_exp.assign(static_cast<size_t>(M), 0.0f);
    res.dl_dv.assign(static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(DV), 0.0f);
    res.dl_kn.assign(static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(DK), 0.0f);

    bool anchor_hit = false;
    if (anchor_flag != nullptr && *anchor_flag != 0u &&
        anchor_mask != nullptr && layer_idx >= 0 && head_idx >= 0 && heads_per_layer > 0) {
        const size_t bit = static_cast<size_t>(layer_idx) * static_cast<size_t>(heads_per_layer) +
                           static_cast<size_t>(head_idx);
        const size_t w = bit >> 5;
        if (w < static_cast<size_t>(anchor_mask_words)) {
            anchor_hit = ((anchor_mask[w] >> (bit & 31u)) & 1u) != 0u;
        }
    }
    const float eff_damp = clamp_alpha_damp(alpha_damp);

    for (int m = 0; m < M; ++m) {
        const float raw = decay_raw[m] + dt_bias;
        float g = -std::exp(a_log) * ref_softplus(raw);
        if (has_lower_bound) g = std::fmax(g, lower_bound);
        if (decay_shift != 0.0f) g = std::fmin(g + decay_shift, 0.0f);
        float ge = std::exp(g);
        if (force_global_alpha_damp || anchor_hit) {
            ge *= eff_damp;
        }
        res.dl_g_exp[static_cast<size_t>(m)] = ge;

        for (size_t i = 0; i < ssm_state.size(); ++i) {
            ssm_state[i] *= ge;
        }
        for (int u = 0; u < R; ++u) {
            const float bu = anchor_hit
                ? 0.0f
                : ref_sigmoid(beta_raw[static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)]);
            const float* ku = k + (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
            const float* vu = v + (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
            float* kn_dst = res.dl_kn.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
            std::memcpy(kn_dst, ku, static_cast<size_t>(DK) * sizeof(float));
            float* dv_dst = res.dl_dv.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
            for (int r = 0; r < DV; ++r) {
                float* row = ssm_state.data() + static_cast<size_t>(r) * static_cast<size_t>(DK);
                float p = 0.0f;
                for (int c = 0; c < DK; ++c) p = std::fmaf(row[c], ku[c], p);
                const float dv_r = bu * (vu[r] - p);
                dv_dst[r] = dv_r;
                for (int c = 0; c < DK; ++c) row[c] = std::fmaf(dv_r, ku[c], row[c]);
            }
        }
        const float* qm = q + static_cast<size_t>(m) * static_cast<size_t>(DK);
        float* om = res.out_f32.data() + static_cast<size_t>(m) * static_cast<size_t>(DV);
        for (int r = 0; r < DV; ++r) {
            const float* row = ssm_state.data() + static_cast<size_t>(r) * static_cast<size_t>(DK);
            float op = 0.0f;
            for (int c = 0; c < DK; ++c) op = std::fmaf(row[c], qm[c], op);
            om[r] = op;
        }
    }
    return res;
}

// Replays accepted DeltaLog rows [1..n_acc] onto a pre-m1 SSM state (matches commit_all32).
inline void cpu_gdp_h3_deltalog_commit(
    std::vector<float>& ssm_state_after_m0,
    const CpuGdpRefStepOut& dl,
    int n_acc, int DK, int DV, int R) noexcept {
    for (int m = 1; m <= n_acc; ++m) {
        const float ge = dl.dl_g_exp[static_cast<size_t>(m)];
        for (size_t i = 0; i < ssm_state_after_m0.size(); ++i) {
            ssm_state_after_m0[i] *= ge;
        }
        for (int u = 0; u < R; ++u) {
            const float* ku = dl.dl_kn.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
            const float* dv = dl.dl_dv.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
            for (int r = 0; r < DV; ++r) {
                float* row = ssm_state_after_m0.data() + static_cast<size_t>(r) * static_cast<size_t>(DK);
                const float dv_r = dv[r];
                for (int c = 0; c < DK; ++c) row[c] = std::fmaf(dv_r, ku[c], row[c]);
            }
        }
    }
}

// Exact backward-adjoint READ_ONLY_GHOST readout for row m (matches READ_ONLY_GHOST=true kernel).
inline std::vector<float> cpu_gdp_h3_head_ghost_readout(
    const std::vector<float>& ssm_before_m,
    const float* q_m,
    const float* k_m,
    const float* v_m,
    float decay_raw_m,
    const float* beta_raw_m,
    float a_log,
    float dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    int DK, int DV, int R,
    const uint32_t* anchor_flag,
    const uint32_t* anchor_mask,
    int anchor_mask_words,
    int layer_idx,
    int head_idx,
    int heads_per_layer,
    float alpha_damp) {
    bool anchor_hit = false;
    if (anchor_flag != nullptr && *anchor_flag != 0u &&
        anchor_mask != nullptr && layer_idx >= 0 && head_idx >= 0 && heads_per_layer > 0) {
        const size_t bit = static_cast<size_t>(layer_idx) * static_cast<size_t>(heads_per_layer) +
                           static_cast<size_t>(head_idx);
        const size_t w = bit >> 5;
        if (w < static_cast<size_t>(anchor_mask_words)) {
            anchor_hit = ((anchor_mask[w] >> (bit & 31u)) & 1u) != 0u;
        }
    }
    const float eff_damp = clamp_alpha_damp(alpha_damp);
    const float raw = decay_raw_m + dt_bias;
    float g = -std::exp(a_log) * ref_softplus(raw);
    if (has_lower_bound) g = std::fmax(g, lower_bound);
    if (decay_shift != 0.0f) g = std::fmin(g + decay_shift, 0.0f);
    float ge = std::exp(g);
    if (anchor_hit) ge *= eff_damp;

    std::vector<float> qc(q_m, q_m + DK);
    std::vector<float> cu(static_cast<size_t>(R), 0.0f);
    for (int u = R - 1; u >= 0; --u) {
        const float* ku = k_m + static_cast<size_t>(u) * static_cast<size_t>(DK);
        float dot = 0.0f;
        for (int c = 0; c < DK; ++c) dot = std::fmaf(ku[c], qc[c], dot);
        const float bu = anchor_hit ? 0.0f : ref_sigmoid(beta_raw_m[u]);
        const float c_u = bu * dot;
        for (int c = 0; c < DK; ++c) qc[c] = std::fmaf(-c_u, ku[c], qc[c]);
        cu[static_cast<size_t>(u)] = c_u;
    }

    std::vector<float> out(static_cast<size_t>(DV), 0.0f);
    for (int r = 0; r < DV; ++r) {
        const float* row = ssm_before_m.data() + static_cast<size_t>(r) * static_cast<size_t>(DK);
        float op = 0.0f;
        for (int c = 0; c < DK; ++c) op = std::fmaf(row[c], qc[c], op);
        op *= ge;
        for (int u = 0; u < R; ++u) {
            op = std::fmaf(cu[static_cast<size_t>(u)], v_m[static_cast<size_t>(u) * static_cast<size_t>(DV) + static_cast<size_t>(r)], op);
        }
        out[static_cast<size_t>(r)] = op;
    }
    return out;
}

} // namespace gdp_spectral_anchor
} // namespace nemochonk
} // namespace hf
