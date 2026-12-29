#pragma once

// Wave-67B Track 1: Opus #19 Invention 5B — Multiplicity KV (+ln(m_j)) Core + Shadow-Log Engine.
//
// Pure header-only standard C++20, CPU-only, zero CUDA/HIP dependencies, zero dependency on any
// other nemochonk header. Compiles cleanly on GCC 13/Clang and MSVC (/std:c++20 /W4 /WX).
// Namespace: hf::nemochonk::mult_kv.
//
// Background (Opus #19 §6.2):
//   Agent sessions repeatedly read the same files. NemoChonk's DSA keys carry no rotary positions,
//   so a repeated token's (K_t, V_t, Kidx_t) lands near its earlier copy at slot s identified by
//   the draft suffix automaton (`CompactTokenSAM::longest_suffix_match` -> `Match::len`,
//   `CompactTokenSAM::min_endpos(Match::state)`).
//
//   Per committed token t, per DSA layer:
//     if match_len >= 16 and dist(K_t, K_s) + dist(V_t, V_s) < 0.5:
//       K_s, V_s, Kidx_s = running mean over the first 4 copies;  m_s += 1  (up to 255)
//     else:
//       append (K_t, V_t, Kidx_t) with m = 1
//     attention logit of slot j:  (q . K_j) * scale + ln(m_j)
//
// Safety rules:
//   - Commit-only: unverified draft rows are rejected and never merged or counted.
//   - Copy-on-Write: a shared cached prefix page is NEVER mutated in-place; Active mode returns
//     MergeDecision::Append with needs_cow_copy=true and cow_page_id until the caller copies the
//     page and calls complete_page_cow_copy(page_id).
//   - Prefix-cache isolation: prefix_cache_key_bit() returns 0 for Off and a distinct non-zero
//     mode/config/threshold tag for Shadow and Active.
//   - Bounded running-mean drift: after max_mean_update_copies (default 4), K_s/V_s/Kidx_s are
//     frozen and only m_s increments up to 255; at m_s == 255 further copies saturate to Append.
//   - Fail-closed: non-finite inputs, zero/negative variance, null pointers, out-of-range or
//     uninitialized slots (in Active mode), and dim == 0 all yield +inf / Append.
//   - Shadow mode: logs exact Opus #19 falsifier statistics with ZERO mutation of KV or output.
//
// Runtime opt-in: NEFON_MULT_KV_MODE (or MEGASLOT_MULT_KV_MODE override): off|shadow|active.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace mult_kv {

// ---------------------------------------------------------------------------
// Constants & Mode
// ---------------------------------------------------------------------------

inline constexpr size_t   kDefaultDsaLayers    = 8u;
inline constexpr uint32_t kDefaultMinMatchLen  = 16u;
inline constexpr float    kDefaultDistThresh   = 0.5f;
inline constexpr uint8_t  kDefaultMaxMeanCopy  = 4u;
inline constexpr uint8_t  kMaxMultiplicityCap  = 255u;
inline constexpr uint32_t kDefaultPageTokens   = 256u;
// Opus #19 §6.2: 1 byte / slot / layer = 8 B / token = 0.4% of KV => 250 B / slot / layer.
inline constexpr size_t   kDefaultKvBytesSlot  = 250u;
inline constexpr float    kOpus19MinMatchRate  = 0.15f;
inline constexpr float    kOpus19MinLayerPass  = 0.60f;

// High-order prefix-cache isolation bits (0 is reserved for Mode::Off).
inline constexpr uint64_t kPrefixCacheFeatureBit = (uint64_t{1} << 62);
inline constexpr uint64_t kPrefixCacheActiveBit  = (uint64_t{1} << 61);

enum class MultiplicityKvMode : uint8_t {
    Off    = 0,
    Shadow = 1,
    Active = 2,
};

inline constexpr std::string_view mode_name(MultiplicityKvMode mode) noexcept {
    switch (mode) {
        case MultiplicityKvMode::Off:    return "off";
        case MultiplicityKvMode::Shadow: return "shadow";
        case MultiplicityKvMode::Active: return "active";
    }
    return "off";
}

namespace detail {

inline char ascii_lower(char c) noexcept {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

inline bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

inline std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

// Portable, warning-free env lookup matching hf::env::get semantics (MEGASLOT_* beats NEFON_*).
inline bool read_env_string(const char* name, std::string& out, bool& found) {
    out.clear();
    found = false;
    if (!name || name[0] == '\0') return false;
#if defined(_MSC_VER)
    char*  buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) {
        return false;
    }
    out.assign(buf);
    std::free(buf);
    found = true;
    return true;
#else
    if (const char* v = std::getenv(name)) {
        out.assign(v);
        found = true;
        return true;
    }
    return false;
#endif
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x  = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x  = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Canonical float bits so +0.0f and -0.0f produce the same hash.
inline uint32_t canonical_float_bits(float v) noexcept {
    if (v == 0.0f) return 0u;
    if (std::isnan(v)) return 0x7FC00000u;
    return std::bit_cast<uint32_t>(v);
}

// Portable C++20 constexpr natural log for integers m in [0, 255].
// Range-reduces m into [sqrt(0.5), sqrt(2)] and evaluates atanh series to < 1e-22 error.
constexpr float constexpr_log_u8(uint32_t m) noexcept {
    if (m == 0u) return -std::numeric_limits<float>::infinity();
    if (m == 1u) return 0.0f;
    constexpr double kLn2   = 0.693147180559945309417232121458176568;
    constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
    double x = static_cast<double>(m);
    int    k = 0;
    while (x >= kSqrt2) {
        x *= 0.5;
        ++k;
    }
    const double y  = (x - 1.0) / (x + 1.0);
    const double y2 = y * y;
    double term     = y;
    double sum      = y;
    for (int n = 1; n <= 12; ++n) {
        term *= y2;
        sum  += term / static_cast<double>(2 * n + 1);
    }
    return static_cast<float>(static_cast<double>(k) * kLn2 + 2.0 * sum);
}

inline bool all_finite(const float* p, size_t n) noexcept {
    if (n == 0) return true;
    if (!p) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

}  // namespace detail

// Parses a mode string ("0"/"off", "1"/"shadow", "2"/"active"). Unknown values fail closed to Off.
inline MultiplicityKvMode parse_mult_kv_mode(std::string_view raw) noexcept {
    const std::string_view s = detail::trim_ascii(raw);
    if (s.empty()) return MultiplicityKvMode::Off;
    if (s == "0" || detail::iequals(s, "off") || detail::iequals(s, "false") ||
        detail::iequals(s, "no") || detail::iequals(s, "disabled")) {
        return MultiplicityKvMode::Off;
    }
    if (s == "1" || detail::iequals(s, "shadow") || detail::iequals(s, "log") ||
        detail::iequals(s, "dryrun") || detail::iequals(s, "dry-run")) {
        return MultiplicityKvMode::Shadow;
    }
    if (s == "2" || detail::iequals(s, "active") || detail::iequals(s, "on") ||
        detail::iequals(s, "true") || detail::iequals(s, "yes") ||
        detail::iequals(s, "enabled")) {
        return MultiplicityKvMode::Active;
    }
    return MultiplicityKvMode::Off;
}

// Reads NEFON_MULT_KV_MODE (or MEGASLOT_MULT_KV_MODE when defined, taking precedence).
// Defaults to MultiplicityKvMode::Off when unset or unrecognized.
inline MultiplicityKvMode parse_mult_kv_mode_env(const char* env_name = "NEFON_MULT_KV_MODE") {
    if (!env_name || env_name[0] == '\0') return MultiplicityKvMode::Off;
    std::string val;
    bool        found = false;
    if (std::string_view(env_name).starts_with("NEFON_")) {
        const std::string primary = std::string("MEGASLOT_") + (env_name + 6);
        if (detail::read_env_string(primary.c_str(), val, found) && found) {
            return parse_mult_kv_mode(val);
        }
    }
    if (detail::read_env_string(env_name, val, found) && found) {
        return parse_mult_kv_mode(val);
    }
    return MultiplicityKvMode::Off;
}

// ---------------------------------------------------------------------------
// Configuration & Prefix-Cache Key Isolation
// ---------------------------------------------------------------------------

struct MultiplicityKvConfig {
    uint32_t           min_match_len           = kDefaultMinMatchLen;
    float              dist_threshold          = kDefaultDistThresh;
    uint8_t            max_mean_update_copies  = kDefaultMaxMeanCopy;
    uint8_t            max_multiplicity        = kMaxMultiplicityCap;
    uint32_t           num_dsa_layers          = static_cast<uint32_t>(kDefaultDsaLayers);
    uint32_t           page_size_tokens        = kDefaultPageTokens;
    size_t             bytes_per_slot_kv_est   = kDefaultKvBytesSlot;
    float              falsifier_min_match_rate = kOpus19MinMatchRate;
    float              falsifier_min_layer_pass = kOpus19MinLayerPass;
    bool               enforce_cow_on_shared   = true;
    MultiplicityKvMode mode                    = MultiplicityKvMode::Off;
};

// Returns 0 for Off (bit-identical to legacy keys) and a distinct non-zero tag for Shadow and
// Active that mixes mode, distance threshold, match length, mean-freeze limit, max multiplicity,
// DSA layer count, and page size.
inline uint64_t prefix_cache_key_bit(const MultiplicityKvConfig& cfg) noexcept {
    if (cfg.mode == MultiplicityKvMode::Off) return 0ULL;

    uint64_t h = 0x4D554C544B563542ULL;  // "MULTKV5B"
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.mode));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.min_match_len));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(detail::canonical_float_bits(cfg.dist_threshold)));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.max_mean_update_copies));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.max_multiplicity));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.num_dsa_layers));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.page_size_tokens));

    // Preserve top 2 flag bits for unambiguous mode separation; guarantee non-zero tag.
    uint64_t tag = (h & ~(kPrefixCacheFeatureBit | kPrefixCacheActiveBit | (uint64_t{1} << 63))) |
                   kPrefixCacheFeatureBit;
    if (cfg.mode == MultiplicityKvMode::Active) {
        tag |= kPrefixCacheActiveBit;
    }
    return tag;
}

inline uint64_t mix_prefix_cache_key(uint64_t base_key, const MultiplicityKvConfig& cfg) noexcept {
    const uint64_t bit = prefix_cache_key_bit(cfg);
    if (bit == 0ULL) return base_key;
    return detail::splitmix64(base_key ^ bit);
}

// ---------------------------------------------------------------------------
// Precomputed log(m) Lookup Table (m in [0, 255])
// ---------------------------------------------------------------------------

struct LogMultiplicityLut {
    std::array<float, 256> lut{};

    constexpr LogMultiplicityLut() noexcept {
        for (uint32_t m = 0u; m < 256u; ++m) {
            lut[m] = detail::constexpr_log_u8(m);
        }
    }

    constexpr float operator[](uint8_t m) const noexcept { return lut[m]; }
    constexpr float get(uint8_t m) const noexcept { return lut[m]; }
};

inline constexpr LogMultiplicityLut kLogMultLut{};
static_assert(kLogMultLut[1] == 0.0f, "ln(1) must be exact 0.0f");
static_assert(kLogMultLut[0] < -1e30f, "ln(0) must be -infinity");

inline constexpr float log_multiplicity(uint8_t m) noexcept {
    return kLogMultLut[m];
}

// ---------------------------------------------------------------------------
// Squared Distance Metric (Opus #19 §6.2)
// ---------------------------------------------------------------------------

// Computes total squared spread E[||X - mean_X||^2] over n_vecs rows of length dim.
// With this spread, two independent vectors satisfy E[||x_a - x_b||^2 / spread] = 2.0.
// Returns 0.0f on invalid/non-finite/degenerate input (which fails closed in distance checks).
inline float compute_vector_spread(const float* vecs, size_t n_vecs, size_t dim) noexcept {
    if (!vecs || n_vecs < 2u || dim == 0u) return 0.0f;
    std::vector<double> mean(dim, 0.0);
    const double inv_n = 1.0 / static_cast<double>(n_vecs);
    for (size_t i = 0; i < n_vecs; ++i) {
        const float* row = vecs + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double v = static_cast<double>(row[d]);
            if (!std::isfinite(v)) return 0.0f;
            mean[d] += v;
        }
    }
    for (size_t d = 0; d < dim; ++d) mean[d] *= inv_n;

    double sum_sq = 0.0;
    for (size_t i = 0; i < n_vecs; ++i) {
        const float* row = vecs + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double diff = static_cast<double>(row[d]) - mean[d];
            sum_sq += diff * diff;
        }
    }
    const double spread = sum_sq * inv_n;
    if (!std::isfinite(spread) || spread <= 0.0) return 0.0f;
    const float f = static_cast<float>(spread);
    return (std::isfinite(f) && f > 0.0f) ? f : 0.0f;
}

// Overload supporting distinct K and V dimensions.
// Returns ||k_t - k_s||^2 / k_var + ||v_t - v_s||^2 / v_var where k_var / v_var are total
// squared spreads E[||K - mean_K||^2] and E[||V - mean_V||^2] (2.0 = unrelated per term).
// Fails closed to +infinity on null pointers, zero dims, non-finite inputs, or variance <= 0.
inline float normalized_kv_dist_sq(
    const float* k_t,
    const float* k_s,
    size_t       k_dim,
    const float* v_t,
    const float* v_s,
    size_t       v_dim,
    float        k_var,
    float        v_var) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (!k_t || !k_s || !v_t || !v_s || k_dim == 0u || v_dim == 0u) return kInf;
    if (!std::isfinite(k_var) || !std::isfinite(v_var) || k_var <= 0.0f || v_var <= 0.0f) {
        return kInf;
    }

    double k_sq = 0.0;
    for (size_t d = 0; d < k_dim; ++d) {
        const double a = static_cast<double>(k_t[d]);
        const double b = static_cast<double>(k_s[d]);
        if (!std::isfinite(a) || !std::isfinite(b)) return kInf;
        const double diff = a - b;
        k_sq += diff * diff;
    }

    double v_sq = 0.0;
    for (size_t d = 0; d < v_dim; ++d) {
        const double a = static_cast<double>(v_t[d]);
        const double b = static_cast<double>(v_s[d]);
        if (!std::isfinite(a) || !std::isfinite(b)) return kInf;
        const double diff = a - b;
        v_sq += diff * diff;
    }

    const double dist = (k_sq / static_cast<double>(k_var)) + (v_sq / static_cast<double>(v_var));
    if (!std::isfinite(dist) || dist < 0.0) return kInf;
    const float out = static_cast<float>(dist);
    return std::isfinite(out) ? out : kInf;
}

// Primary Opus #19 distance check for equal K/V dimension: dist(K_t, K_s) + dist(V_t, V_s).
inline float normalized_kv_dist_sq(
    const float* k_t,
    const float* k_s,
    const float* v_t,
    const float* v_s,
    size_t       dim,
    float        k_var,
    float        v_var) noexcept
{
    return normalized_kv_dist_sq(k_t, k_s, dim, v_t, v_s, dim, k_var, v_var);
}

// ---------------------------------------------------------------------------
// Reference Attention Helper (proves exact equivalence of +ln(m_j))
// ---------------------------------------------------------------------------

// Computes single-head softmax attention over [0, n_slots) with optional +ln(m_j) bias.
// Slots with mult[j] == 0 are masked out (-inf). If mult == nullptr, every slot has m_j = 1.
// Accumulated in double precision for numerical accuracy. Returns false (and zeroes out) on
// invalid arguments, empty active support, or non-finite values.
inline bool attention_with_multiplicity(
    const float*   q,
    const float*   K,
    const float*   V,
    const uint8_t* mult,
    size_t         n_slots,
    size_t         dim,
    float          scale,
    float*         out,
    bool           apply_log_mult = true) noexcept
{
    if (out && dim > 0u) {
        std::fill_n(out, dim, 0.0f);
    }
    if (!q || !K || !V || !out || n_slots == 0u || dim == 0u || !std::isfinite(scale)) {
        return false;
    }
    for (size_t d = 0; d < dim; ++d) {
        if (!std::isfinite(q[d])) return false;
    }

    std::vector<double> logits(n_slots, -std::numeric_limits<double>::infinity());
    double max_logit = -std::numeric_limits<double>::infinity();
    bool   any_valid = false;
    const double dscale = static_cast<double>(scale);

    for (size_t j = 0; j < n_slots; ++j) {
        const uint8_t m = mult ? mult[j] : uint8_t{1};
        if (m == 0u) continue;
        const float* kj = K + j * dim;
        double dot = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double kv = static_cast<double>(kj[d]);
            if (!std::isfinite(kv)) return false;
            dot += static_cast<double>(q[d]) * kv;
        }
        double logit = dot * dscale;
        if (apply_log_mult) {
            logit += static_cast<double>(kLogMultLut[m]);
        }
        if (!std::isfinite(logit)) return false;
        logits[j] = logit;
        if (!any_valid || logit > max_logit) {
            max_logit = logit;
            any_valid = true;
        }
    }
    if (!any_valid) return false;

    std::vector<double> acc(dim, 0.0);
    double denom = 0.0;
    for (size_t j = 0; j < n_slots; ++j) {
        if (logits[j] == -std::numeric_limits<double>::infinity()) continue;
        const double w = std::exp(logits[j] - max_logit);
        denom += w;
        const float* vj = V + j * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double vv = static_cast<double>(vj[d]);
            if (!std::isfinite(vv)) return false;
            acc[d] += w * vv;
        }
    }
    if (!std::isfinite(denom) || denom <= 0.0) return false;

    const double inv_denom = 1.0 / denom;
    for (size_t d = 0; d < dim; ++d) {
        const float val = static_cast<float>(acc[d] * inv_denom);
        if (!std::isfinite(val)) {
            std::fill_n(out, dim, 0.0f);
            return false;
        }
        out[d] = val;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Decisions, Stats & Falsifier Summary
// ---------------------------------------------------------------------------

enum class MergeDecision : uint8_t {
    Append = 0,
    Merged = 1,
};

enum class RejectReason : uint8_t {
    None = 0,
    ModeOff,
    ModeShadow,
    UnverifiedDraft,
    InvalidLayer,
    MatchTooShort,
    SourceOutOfRange,
    MultiplicitySaturated,
    NonFiniteOrZeroVar,
    DistanceExceeded,
    CowCopyRequired,
};

struct CommitResult {
    MergeDecision decision       = MergeDecision::Append;
    RejectReason  reason         = RejectReason::None;
    bool          needs_cow_copy = false;
    bool          mean_updated   = false;
    bool          mean_frozen    = false;
    uint8_t       old_mult       = 0;
    uint8_t       new_mult       = 0;
    size_t        cow_page_id    = 0;
    float         dist_sq        = std::numeric_limits<float>::infinity();
    float         log_mult_bias  = 0.0f;
};

struct CommitEvalInput {
    uint32_t     layer         = 0;
    bool         is_committed  = true;   // Must be true; false rejects as UnverifiedDraft.
    bool         is_draft      = false;  // Must be false; true rejects as UnverifiedDraft.
    int32_t      match_len     = 0;      // SAM longest_suffix_match().len.
    size_t       src_slot      = 0;      // Source position s pointed to by SAM.
    size_t       committed_len = 0;      // Current committed KV length before token t.
    const float* k_t           = nullptr;
    float*       k_s           = nullptr;
    const float* v_t           = nullptr;
    float*       v_s           = nullptr;
    size_t       dim           = 0;
    size_t       v_dim         = 0;      // 0 => equals dim.
    float        k_var         = 0.0f;
    float        v_var         = 0.0f;
    // Optional indexer key Kidx updated alongside K_s/V_s while m < max_mean_update_copies.
    const float* kidx_t        = nullptr;
    float*       kidx_s        = nullptr;
    size_t       kidx_dim      = 0;
};

struct ShadowEvalInput {
    uint32_t     layer         = 0;
    bool         is_committed  = true;
    bool         is_draft      = false;
    int32_t      match_len     = 0;
    size_t       src_slot      = 0;
    size_t       committed_len = 0;
    const float* k_t           = nullptr;
    const float* k_s           = nullptr;
    const float* v_t           = nullptr;
    const float* v_s           = nullptr;
    size_t       dim           = 0;
    size_t       v_dim         = 0;
    float        k_var         = 0.0f;
    float        v_var         = 0.0f;
    const float* kidx_t        = nullptr;
    const float* kidx_s        = nullptr;
    size_t       kidx_dim      = 0;
};

struct ShadowStats {
    uint64_t total_committed = 0;
    uint64_t match_ge_16     = 0;
    std::array<uint64_t, kDefaultDsaLayers> total_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> match_ge_16_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> dist_pass_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> would_merge_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> merged_active_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> cow_required_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> saturated_per_layer{};
    std::array<uint64_t, kDefaultDsaLayers> nonfinite_per_layer{};
    uint64_t rejected_drafts = 0;
    uint64_t bytes_saved_est = 0;
};

struct FalsifierSummary {
    bool     pass_match_rate = false;
    bool     pass_layers     = false;
    bool     passes_all      = false;
    double   match_rate      = 0.0;
    uint32_t passing_layers  = 0;
    uint32_t num_layers      = 0;
};

// ---------------------------------------------------------------------------
// MultiplicityLayerTable
// ---------------------------------------------------------------------------

// Tracks per-layer, per-slot multiplicity counters (1 byte / slot / layer = 8 B / token across
// 8 DSA layers = 0.4% of KV), per-page Copy-on-Write prefix-sharing bitset, and exact Opus #19
// shadow-log falsifier counters.
class MultiplicityLayerTable {
public:
    explicit MultiplicityLayerTable(
        MultiplicityKvConfig cfg = MultiplicityKvConfig{},
        size_t               initial_slot_capacity = 0u)
        : cfg_(cfg)
    {
        if (cfg_.num_dsa_layers == 0u) {
            cfg_.num_dsa_layers = 1u;
        }
        if (cfg_.page_size_tokens == 0u) {
            cfg_.page_size_tokens = kDefaultPageTokens;
        }
        layer_ext_.resize(cfg_.num_dsa_layers);
        if (initial_slot_capacity > 0u) {
            reserve_slots(initial_slot_capacity);
        }
    }

    const MultiplicityKvConfig& config() const noexcept { return cfg_; }
    size_t slot_capacity() const noexcept { return slot_cap_; }
    size_t num_layers() const noexcept { return static_cast<size_t>(cfg_.num_dsa_layers); }
    size_t page_count() const noexcept { return page_count_; }
    const std::vector<uint8_t>& mult_storage() const noexcept { return mult_; }
    const ShadowStats& stats() const noexcept { return stats_; }

    size_t overhead_bytes_per_token() const noexcept {
        return static_cast<size_t>(cfg_.num_dsa_layers) * sizeof(uint8_t);
    }

    size_t metadata_bytes() const noexcept {
        return mult_.size() * sizeof(uint8_t) + cow_bits_.size() * sizeof(uint64_t);
    }

    uint64_t prefix_cache_key_bit() const noexcept {
        return ::hf::nemochonk::mult_kv::prefix_cache_key_bit(cfg_);
    }

    // Expands multiplicity storage and COW page bitset while preserving existing entries.
    void reserve_slots(size_t max_slots) {
        if (max_slots <= slot_cap_) return;
        const size_t layers = static_cast<size_t>(cfg_.num_dsa_layers);
        std::vector<uint8_t> grown(layers * max_slots, uint8_t{0});
        for (size_t l = 0; l < layers; ++l) {
            if (slot_cap_ > 0u) {
                std::copy_n(mult_.data() + l * slot_cap_, slot_cap_, grown.data() + l * max_slots);
            }
        }
        mult_.swap(grown);
        slot_cap_ = max_slots;
        const size_t pages = (max_slots + cfg_.page_size_tokens - 1u) / cfg_.page_size_tokens;
        ensure_page_capacity(pages);
    }

    void reset_stats() noexcept {
        stats_ = ShadowStats{};
        std::fill(layer_ext_.begin(), layer_ext_.end(), LayerExtStats{});
    }

    void reset() {
        std::fill(mult_.begin(), mult_.end(), uint8_t{0});
        std::fill(cow_bits_.begin(), cow_bits_.end(), uint64_t{0});
        reset_stats();
    }

    // Marks slots [0, count) as committed with initial multiplicity 1 across all DSA layers.
    void init_committed_slots(size_t count) {
        if (count == 0u) return;
        if (count > slot_cap_) reserve_slots(count);
        const size_t layers = static_cast<size_t>(cfg_.num_dsa_layers);
        for (size_t l = 0; l < layers; ++l) {
            std::fill_n(mult_.data() + l * slot_cap_, count, uint8_t{1});
        }
    }

    void record_append(uint32_t layer, size_t slot) {
        if (layer >= cfg_.num_dsa_layers) return;
        if (slot >= slot_cap_) reserve_slots(slot + 1u);
        mult_[slot_index(layer, slot)] = uint8_t{1};
    }

    void set_mult(uint32_t layer, size_t slot, uint8_t m) {
        if (layer >= cfg_.num_dsa_layers) return;
        if (slot >= slot_cap_) reserve_slots(slot + 1u);
        mult_[slot_index(layer, slot)] = m;
    }

    uint8_t get_mult(uint32_t layer, size_t slot) const noexcept {
        if (layer >= cfg_.num_dsa_layers || slot >= slot_cap_) return 0u;
        return mult_[slot_index(layer, slot)];
    }

    // Pointer to contiguous multiplicity bytes for one layer (length == slot_capacity()).
    const uint8_t* layer_mult_data(uint32_t layer) const noexcept {
        if (layer >= cfg_.num_dsa_layers || slot_cap_ == 0u) return nullptr;
        return mult_.data() + static_cast<size_t>(layer) * slot_cap_;
    }

    // --- Copy-on-Write prefix-page bitset ---------------------------------

    size_t page_of_slot(size_t slot) const noexcept {
        return slot / static_cast<size_t>(cfg_.page_size_tokens);
    }

    void mark_page_shared(size_t page_id, bool shared = true) {
        if (page_id >= page_count_) ensure_page_capacity(page_id + 1u);
        const size_t   word = page_id / 64u;
        const uint64_t mask = uint64_t{1} << (page_id % 64u);
        if (shared) {
            cow_bits_[word] |= mask;
        } else {
            cow_bits_[word] &= ~mask;
        }
    }

    // Marks every page overlapping [0, prefix_tokens) as shared with a cached prefix.
    void mark_prefix_pages_shared(size_t prefix_tokens) {
        if (prefix_tokens == 0u) return;
        const size_t pages =
            (prefix_tokens + static_cast<size_t>(cfg_.page_size_tokens) - 1u) /
            static_cast<size_t>(cfg_.page_size_tokens);
        ensure_page_capacity(pages);
        for (size_t p = 0; p < pages; ++p) {
            mark_page_shared(p, true);
        }
    }

    bool is_page_shared(size_t page_id) const noexcept {
        if (page_id >= page_count_) return false;
        const size_t   word = page_id / 64u;
        const uint64_t mask = uint64_t{1} << (page_id % 64u);
        return (cow_bits_[word] & mask) != 0ULL;
    }

    // Clears the shared bit after the caller has copied the page to private KV storage.
    void complete_page_cow_copy(size_t page_id) noexcept {
        if (page_id >= page_count_) return;
        const size_t   word = page_id / 64u;
        const uint64_t mask = uint64_t{1} << (page_id % 64u);
        cow_bits_[word] &= ~mask;
    }

    // --- Commit evaluation (Active or Shadow) -----------------------------

    CommitResult evaluate_commit_token(const CommitEvalInput& in) {
        return evaluate_impl(
            in.layer, in.is_committed, in.is_draft, in.match_len, in.src_slot, in.committed_len,
            in.k_t, in.k_s, in.k_s, in.v_t, in.v_s, in.v_s, in.dim, in.v_dim,
            in.k_var, in.v_var, in.kidx_t, in.kidx_s, in.kidx_s, in.kidx_dim, true);
    }

    // Const-safe shadow-only entry point (zero mutation even at the type level).
    CommitResult evaluate_shadow_token(const ShadowEvalInput& in) {
        CommitResult res;
        if (cfg_.mode != MultiplicityKvMode::Shadow) {
            res.reason = (cfg_.mode == MultiplicityKvMode::Off)
                             ? RejectReason::ModeOff
                             : RejectReason::InvalidLayer;
            return res;
        }
        return evaluate_impl(
            in.layer, in.is_committed, in.is_draft, in.match_len, in.src_slot, in.committed_len,
            in.k_t, in.k_s, nullptr, in.v_t, in.v_s, nullptr, in.dim, in.v_dim,
            in.k_var, in.v_var, in.kidx_t, in.kidx_s, nullptr, in.kidx_dim, false);
    }

    // --- Falsifiers & Shadow Report ---------------------------------------

    FalsifierSummary evaluate_opus19_falsifiers() const noexcept {
        FalsifierSummary out;
        const uint32_t layers = cfg_.num_dsa_layers;
        out.num_layers = layers;
        if (layers == 0u || stats_.total_committed == 0u) return out;

        out.match_rate = static_cast<double>(stats_.match_ge_16) /
                         static_cast<double>(stats_.total_committed);
        out.pass_match_rate =
            out.match_rate >= static_cast<double>(cfg_.falsifier_min_match_rate);

        uint32_t passing = 0u;
        for (uint32_t l = 0; l < layers; ++l) {
            const LayerExtStats& st = layer_ext_[l];
            if (st.match_ge_16 > 0u) {
                const double pass_rate =
                    static_cast<double>(st.dist_pass) / static_cast<double>(st.match_ge_16);
                if (pass_rate >= static_cast<double>(cfg_.falsifier_min_layer_pass)) {
                    ++passing;
                }
            }
        }
        out.passing_layers = passing;
        // Strict majority: > layers / 2 (e.g., >= 5 of 8 DSA layers).
        out.pass_layers = (passing * 2u) > layers;
        out.passes_all  = out.pass_match_rate && out.pass_layers;
        return out;
    }

    bool passes_opus19_falsifiers() const noexcept {
        return evaluate_opus19_falsifiers().passes_all;
    }

    std::string format_shadow_report() const {
        const FalsifierSummary f = evaluate_opus19_falsifiers();
        const int64_t net_saved =
            static_cast<int64_t>(stats_.bytes_saved_est) -
            static_cast<int64_t>(stats_.total_committed * overhead_bytes_per_token());

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "=== Multiplicity KV (Opus #19 5B) Shadow Report ===\n";
        os << "mode=" << mode_name(cfg_.mode)
           << " min_match_len=" << cfg_.min_match_len
           << " dist_threshold=" << cfg_.dist_threshold
           << " max_mean_copies=" << static_cast<uint32_t>(cfg_.max_mean_update_copies)
           << " max_mult=" << static_cast<uint32_t>(cfg_.max_multiplicity)
           << " page_tokens=" << cfg_.page_size_tokens
           << " dsa_layers=" << cfg_.num_dsa_layers
           << " key_bit=0x" << std::hex << std::setw(16) << std::setfill('0')
           << prefix_cache_key_bit() << std::dec << std::setfill(' ') << "\n";
        os << "total_committed=" << stats_.total_committed
           << " match_ge_16=" << stats_.match_ge_16
           << " match_rate=" << (f.match_rate * 100.0) << "%"
           << " (gate>=" << (static_cast<double>(cfg_.falsifier_min_match_rate) * 100.0) << "%: "
           << (f.pass_match_rate ? "PASS" : "FAIL") << ")\n";
        os << "rejected_drafts=" << stats_.rejected_drafts
           << " bytes_saved_est=" << stats_.bytes_saved_est
           << " overhead_B_per_tok=" << overhead_bytes_per_token()
           << " net_bytes_saved_est=" << net_saved << "\n";
        for (uint32_t l = 0; l < cfg_.num_dsa_layers; ++l) {
            const LayerExtStats& st = layer_ext_[l];
            const double pass_rate = (st.match_ge_16 > 0u)
                                         ? (static_cast<double>(st.dist_pass) /
                                            static_cast<double>(st.match_ge_16))
                                         : 0.0;
            os << "  layer[" << l << "]: total=" << st.total
               << " match=" << st.match_ge_16
               << " dist_pass=" << st.dist_pass
               << " (" << (pass_rate * 100.0) << "%)"
               << " would_merge=" << st.would_merge
               << " merged_active=" << st.merged_active
               << " cow_req=" << st.cow_required
               << " sat=" << st.saturated
               << " nonfinite=" << st.nonfinite << "\n";
        }
        os << "layers_passing=" << f.passing_layers << "/" << f.num_layers
           << " (majority gate>=" << (static_cast<double>(cfg_.falsifier_min_layer_pass) * 100.0)
           << "%: " << (f.pass_layers ? "PASS" : "FAIL") << ")"
           << " overall=" << (f.passes_all ? "PASS" : "FAIL") << "\n";
        return os.str();
    }

private:
    struct LayerExtStats {
        uint64_t total         = 0;
        uint64_t match_ge_16   = 0;
        uint64_t dist_pass     = 0;
        uint64_t would_merge   = 0;
        uint64_t merged_active = 0;
        uint64_t cow_required  = 0;
        uint64_t saturated     = 0;
        uint64_t nonfinite     = 0;
    };

    size_t slot_index(uint32_t layer, size_t slot) const noexcept {
        return static_cast<size_t>(layer) * slot_cap_ + slot;
    }

    void ensure_page_capacity(size_t needed_pages) {
        if (needed_pages <= page_count_) return;
        const size_t words = (needed_pages + 63u) / 64u;
        if (words > cow_bits_.size()) {
            cow_bits_.resize(words, uint64_t{0});
        }
        page_count_ = needed_pages;
    }

    static void update_running_mean(float* dst, const float* src, size_t n, uint8_t m) noexcept {
        const double dm = static_cast<double>(m);
        const double inv = 1.0 / static_cast<double>(static_cast<uint32_t>(m) + 1u);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>((dm * static_cast<double>(dst[i]) +
                                         static_cast<double>(src[i])) *
                                        inv);
        }
    }

    CommitResult evaluate_impl(
        uint32_t     layer,
        bool         is_committed,
        bool         is_draft,
        int32_t      match_len,
        size_t       src_slot,
        size_t       committed_len,
        const float* k_t,
        const float* k_s_ro,
        float*       k_s_rw,
        const float* v_t,
        const float* v_s_ro,
        float*       v_s_rw,
        size_t       dim,
        size_t       v_dim_opt,
        float        k_var,
        float        v_var,
        const float* kidx_t,
        const float* kidx_s_ro,
        float*       kidx_s_rw,
        size_t       kidx_dim,
        bool         allow_mutate)
    {
        CommitResult res;
        if (cfg_.mode == MultiplicityKvMode::Off) {
            res.reason = RejectReason::ModeOff;
            return res;
        }
        if (layer >= cfg_.num_dsa_layers) {
            res.reason = RejectReason::InvalidLayer;
            return res;
        }
        // Strictly commit-only: reject unverified draft rows before touching any KV or stats.
        if (!is_committed || is_draft) {
            ++stats_.rejected_drafts;
            res.reason = RejectReason::UnverifiedDraft;
            return res;
        }

        const bool in_shadow = (cfg_.mode == MultiplicityKvMode::Shadow);
        const bool track_arr = (layer < kDefaultDsaLayers);
        LayerExtStats& lex   = layer_ext_[layer];

        ++lex.total;
        if (track_arr) ++stats_.total_per_layer[layer];
        if (layer == 0u) ++stats_.total_committed;

        const bool has_match =
            match_len >= 0 && static_cast<uint32_t>(match_len) >= cfg_.min_match_len;
        if (!has_match) {
            res.reason = RejectReason::MatchTooShort;
            return res;
        }
        ++lex.match_ge_16;
        if (track_arr) ++stats_.match_ge_16_per_layer[layer];
        if (layer == 0u) ++stats_.match_ge_16;

        if (src_slot >= committed_len) {
            res.reason = RejectReason::SourceOutOfRange;
            return res;
        }

        uint8_t old_m = 0u;
        if (in_shadow) {
            const uint8_t stored = get_mult(layer, src_slot);
            old_m = (stored == 0u) ? uint8_t{1} : stored;
        } else {
            if (src_slot >= slot_cap_) {
                res.reason = RejectReason::SourceOutOfRange;
                return res;
            }
            old_m = mult_[slot_index(layer, src_slot)];
            if (old_m == 0u) {
                res.reason = RejectReason::SourceOutOfRange;
                return res;
            }
        }
        res.old_mult      = old_m;
        res.new_mult      = old_m;
        res.log_mult_bias = kLogMultLut[old_m];

        if (old_m >= cfg_.max_multiplicity) {
            ++lex.saturated;
            if (track_arr) ++stats_.saturated_per_layer[layer];
            res.reason = RejectReason::MultiplicitySaturated;
            return res;
        }

        if (!std::isfinite(cfg_.dist_threshold) || cfg_.dist_threshold <= 0.0f) {
            ++lex.nonfinite;
            if (track_arr) ++stats_.nonfinite_per_layer[layer];
            res.reason = RejectReason::NonFiniteOrZeroVar;
            return res;
        }

        const size_t v_dim = (v_dim_opt == 0u) ? dim : v_dim_opt;
        const float dist = normalized_kv_dist_sq(k_t, k_s_ro, dim, v_t, v_s_ro, v_dim, k_var, v_var);
        res.dist_sq = dist;
        if (!std::isfinite(dist)) {
            ++lex.nonfinite;
            if (track_arr) ++stats_.nonfinite_per_layer[layer];
            res.reason = RejectReason::NonFiniteOrZeroVar;
            return res;
        }

        // Validate optional Kidx before any KV mutation so failures remain atomic.
        const bool has_kidx = (kidx_dim > 0u) || (kidx_t != nullptr) || (kidx_s_ro != nullptr);
        if (has_kidx) {
            if (kidx_dim == 0u || !detail::all_finite(kidx_t, kidx_dim) ||
                !detail::all_finite(kidx_s_ro, kidx_dim)) {
                ++lex.nonfinite;
                if (track_arr) ++stats_.nonfinite_per_layer[layer];
                res.reason = RejectReason::NonFiniteOrZeroVar;
                return res;
            }
        }

        if (!(dist < cfg_.dist_threshold)) {
            res.reason = RejectReason::DistanceExceeded;
            return res;
        }

        ++lex.dist_pass;
        if (track_arr) ++stats_.dist_pass_per_layer[layer];

        const size_t page_id    = page_of_slot(src_slot);
        const bool   is_shared  = is_page_shared(page_id);
        res.cow_page_id         = page_id;

        if (in_shadow) {
            if (is_shared) {
                ++lex.cow_required;
                if (track_arr) ++stats_.cow_required_per_layer[layer];
                res.needs_cow_copy = true;
            }
            ++lex.would_merge;
            if (track_arr) ++stats_.would_merge_per_layer[layer];
            stats_.bytes_saved_est += cfg_.bytes_per_slot_kv_est;
            res.decision = MergeDecision::Append;
            res.reason   = RejectReason::ModeShadow;
            return res;
        }

        // Active mode: enforce Copy-on-Write before mutating a shared cached prefix page.
        if (cfg_.enforce_cow_on_shared && is_shared) {
            ++lex.cow_required;
            if (track_arr) ++stats_.cow_required_per_layer[layer];
            res.needs_cow_copy = true;
            res.decision       = MergeDecision::Append;
            res.reason         = RejectReason::CowCopyRequired;
            return res;
        }

        if (!allow_mutate || !k_s_rw || !v_s_rw || (has_kidx && !kidx_s_rw)) {
            ++lex.nonfinite;
            if (track_arr) ++stats_.nonfinite_per_layer[layer];
            res.reason = RejectReason::NonFiniteOrZeroVar;
            return res;
        }

        // Running mean updates ONLY while m < max_mean_update_copies (default 4 copies total).
        if (old_m < cfg_.max_mean_update_copies) {
            update_running_mean(k_s_rw, k_t, dim, old_m);
            update_running_mean(v_s_rw, v_t, v_dim, old_m);
            if (has_kidx) {
                update_running_mean(kidx_s_rw, kidx_t, kidx_dim, old_m);
            }
            res.mean_updated = true;
            res.mean_frozen  = false;
        } else {
            res.mean_updated = false;
            res.mean_frozen  = true;
        }

        const uint8_t new_m = static_cast<uint8_t>(old_m + 1u);
        mult_[slot_index(layer, src_slot)] = new_m;

        ++lex.would_merge;
        ++lex.merged_active;
        if (track_arr) {
            ++stats_.would_merge_per_layer[layer];
            ++stats_.merged_active_per_layer[layer];
        }
        stats_.bytes_saved_est += cfg_.bytes_per_slot_kv_est;

        res.decision      = MergeDecision::Merged;
        res.reason        = RejectReason::None;
        res.new_mult      = new_m;
        res.log_mult_bias = kLogMultLut[new_m];
        return res;
    }

    MultiplicityKvConfig        cfg_;
    size_t                      slot_cap_   = 0u;
    size_t                      page_count_ = 0u;
    std::vector<uint8_t>        mult_;
    std::vector<uint64_t>       cow_bits_;
    std::vector<LayerExtStats>  layer_ext_;
    ShadowStats                 stats_{};
};

// ---------------------------------------------------------------------------
// Wave-77 Step-1 Additions: Slot Meta, L2 Distance, Exact Merge & Shadow Tracker
// ---------------------------------------------------------------------------

struct MultiplicityShadowConfig {
    uint32_t match_len_min    = kDefaultMinMatchLen;
    float    dist_thresh      = kDefaultDistThresh;
    uint8_t  max_mult         = kMaxMultiplicityCap;
    bool     shadow_only      = true;
    size_t   max_dist_samples = 65536u;
};

struct MultiplicityKvSlotMeta {
    uint8_t mult = 1u;

    constexpr float log_mult() const noexcept {
        return log_multiplicity(mult);
    }

    constexpr bool can_merge(uint8_t max_mult = kMaxMultiplicityCap) const noexcept {
        return mult > 0u && mult < max_mult;
    }

    constexpr bool increment_saturating(uint8_t max_mult = kMaxMultiplicityCap) noexcept {
        if (!can_merge(max_mult)) return false;
        mult = static_cast<uint8_t>(mult + 1u);
        return true;
    }
};

// Euclidean L2 distance sqrt(||k_t - k_s||_2^2 + ||v_t - v_s||_2^2).
// Returns +inf on null pointers, zero dimensions, or non-finite values.
inline float kv_l2_dist(
    const float* k_t,
    const float* v_t,
    const float* k_s,
    const float* v_s,
    size_t       d_k,
    size_t       d_v) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (!k_t || !v_t || !k_s || !v_s || d_k == 0u || d_v == 0u) return kInf;

    double sum_sq = 0.0;
    for (size_t i = 0; i < d_k; ++i) {
        const double a = static_cast<double>(k_t[i]);
        const double b = static_cast<double>(k_s[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) return kInf;
        const double diff = a - b;
        sum_sq += diff * diff;
    }
    for (size_t i = 0; i < d_v; ++i) {
        const double a = static_cast<double>(v_t[i]);
        const double b = static_cast<double>(v_s[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) return kInf;
        const double diff = a - b;
        sum_sq += diff * diff;
    }
    if (!std::isfinite(sum_sq) || sum_sq < 0.0) return kInf;
    const float out = static_cast<float>(std::sqrt(sum_sq));
    return std::isfinite(out) ? out : kInf;
}

// Exact running-mean merge into slot (k_s, v_s, meta):
//   k_s <- (m * k_s + k_t) / (m + 1),  v_s <- (m * v_s + v_t) / (m + 1),  m <- m + 1.
// Stops cleanly (returns false, zero mutation) when meta.mult == 0, meta.mult >= max_mult,
// or any input pointer/dimension/value is invalid.
inline bool merge_kv_running_mean(
    float*                  k_s,
    float*                  v_s,
    const float*            k_t,
    const float*            v_t,
    size_t                  d_k,
    size_t                  d_v,
    MultiplicityKvSlotMeta& meta,
    uint8_t                 max_mult = kMaxMultiplicityCap) noexcept
{
    if (!k_s || !v_s || !k_t || !v_t || d_k == 0u || d_v == 0u) return false;
    if (!meta.can_merge(max_mult)) return false;
    if (!detail::all_finite(k_s, d_k) || !detail::all_finite(k_t, d_k) ||
        !detail::all_finite(v_s, d_v) || !detail::all_finite(v_t, d_v)) {
        return false;
    }
    const double dm  = static_cast<double>(meta.mult);
    const double inv = 1.0 / (dm + 1.0);
    for (size_t i = 0; i < d_k; ++i) {
        k_s[i] = static_cast<float>((dm * static_cast<double>(k_s[i]) + static_cast<double>(k_t[i])) * inv);
    }
    for (size_t i = 0; i < d_v; ++i) {
        v_s[i] = static_cast<float>((dm * static_cast<double>(v_s[i]) + static_cast<double>(v_t[i])) * inv);
    }
    meta.mult = static_cast<uint8_t>(meta.mult + 1u);
    return true;
}

// Relative L2 error ||cand - ref||_2 / max(||ref||_2, 1e-12).
inline double relative_l2_error(const float* ref, const float* cand, size_t n) noexcept {
    if (!ref || !cand || n == 0u) return std::numeric_limits<double>::infinity();
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double c = static_cast<double>(cand[i]);
        if (!std::isfinite(r) || !std::isfinite(c)) return std::numeric_limits<double>::infinity();
        const double d = c - r;
        diff_sq += d * d;
        ref_sq  += r * r;
    }
    const double denom = std::max(std::sqrt(ref_sq), 1e-12);
    return std::sqrt(diff_sq) / denom;
}

struct ShadowTrackerSnapshot {
    uint64_t total_tokens          = 0u;
    uint64_t sam_hits              = 0u;
    uint64_t mergeable_hits        = 0u;
    uint64_t saturated_hits        = 0u;
    uint64_t invalid_hits          = 0u;
    uint64_t attn_err_samples      = 0u;
    double   mergeable_fraction    = 0.0;
    double   kv_compression_ratio  = 1.0;
    double   mean_dist             = 0.0;
    double   p95_dist              = 0.0;
    double   mean_attn_rel_err     = 0.0;
    double   max_attn_rel_err      = 0.0;
};

// Lightweight host-side shadow tracker for Opus #19 Invention 5B.
// Consumes (match_len, candidate_slot, k_t, v_t, k_s, v_s) on SAM/suffix hits without mutating
// KV when config.shadow_only == true. Records exact mergeable fraction, estimated KV compression
// ratio, mean/p95 distance, and optional simulated attention error vs unmerged exact softmax.
class MultiplicityKvShadowTracker {
public:
    explicit MultiplicityKvShadowTracker(MultiplicityShadowConfig cfg = MultiplicityShadowConfig{})
        : cfg_(cfg)
    {
        if (cfg_.max_dist_samples == 0u) cfg_.max_dist_samples = 1u;
    }

    const MultiplicityShadowConfig& config() const noexcept { return cfg_; }

    void reset() {
        total_tokens_      = 0u;
        sam_hits_          = 0u;
        mergeable_hits_    = 0u;
        saturated_hits_    = 0u;
        invalid_hits_      = 0u;
        dist_sum_          = 0.0;
        dist_count_        = 0u;
        dist_seen_         = 0u;
        attn_err_sum_      = 0.0;
        attn_err_max_      = 0.0;
        attn_err_samples_  = 0u;
        dist_samples_.clear();
        slot_meta_.clear();
    }

    MultiplicityKvSlotMeta slot_meta(size_t slot) const noexcept {
        return (slot < slot_meta_.size()) ? slot_meta_[slot] : MultiplicityKvSlotMeta{};
    }

    // Const-safe shadow observation: never mutates k_s or v_s.
    // Returns true iff the token is eligible for merge (match_len >= match_len_min,
    // dist < dist_thresh, and tracked slot multiplicity < max_mult).
    bool observe(
        int32_t      match_len,
        size_t       candidate_slot,
        const float* k_t,
        const float* v_t,
        const float* k_s,
        const float* v_s,
        size_t       d_k,
        size_t       d_v,
        const float* q_opt          = nullptr,
        const float* ctx_k_opt      = nullptr,
        const float* ctx_v_opt      = nullptr,
        size_t       ctx_len        = 0u,
        float        attn_scale     = 0.0f)
    {
        ++total_tokens_;
        if (match_len < 0 || static_cast<uint32_t>(match_len) < cfg_.match_len_min) {
            return false;
        }
        ++sam_hits_;
        ensure_slot(candidate_slot);
        MultiplicityKvSlotMeta& meta = slot_meta_[candidate_slot];
        if (!meta.can_merge(cfg_.max_mult)) {
            ++saturated_hits_;
            return false;
        }
        const float dist = kv_l2_dist(k_t, v_t, k_s, v_s, d_k, d_v);
        if (!std::isfinite(dist) || !std::isfinite(cfg_.dist_thresh) || cfg_.dist_thresh <= 0.0f) {
            ++invalid_hits_;
            return false;
        }
        record_dist(dist);
        if (!(dist < cfg_.dist_thresh)) {
            return false;
        }

        if (q_opt && ctx_k_opt && ctx_v_opt && ctx_len > 0u && candidate_slot < ctx_len && d_k == d_v) {
            const double err = simulate_merge_attn_err(
                q_opt, ctx_k_opt, ctx_v_opt, ctx_len, d_k, candidate_slot, meta, k_t, v_t, k_s, v_s, attn_scale);
            if (std::isfinite(err)) {
                attn_err_sum_ += err;
                if (err > attn_err_max_) attn_err_max_ = err;
                ++attn_err_samples_;
            }
        }

        ++mergeable_hits_;
        if (!cfg_.shadow_only) {
            meta.increment_saturating(cfg_.max_mult);
        }
        return true;
    }

    // Active/shadow helper with mutable slot pointers: mutates k_s/v_s ONLY when !config().shadow_only.
    bool observe_or_merge(
        int32_t      match_len,
        size_t       candidate_slot,
        const float* k_t,
        const float* v_t,
        float*       k_s,
        float*       v_s,
        size_t       d_k,
        size_t       d_v,
        const float* q_opt      = nullptr,
        const float* ctx_k_opt  = nullptr,
        const float* ctx_v_opt  = nullptr,
        size_t       ctx_len    = 0u,
        float        attn_scale = 0.0f)
    {
        if (cfg_.shadow_only) {
            return observe(match_len, candidate_slot, k_t, v_t, k_s, v_s, d_k, d_v,
                           q_opt, ctx_k_opt, ctx_v_opt, ctx_len, attn_scale);
        }
        ++total_tokens_;
        if (match_len < 0 || static_cast<uint32_t>(match_len) < cfg_.match_len_min) {
            return false;
        }
        ++sam_hits_;
        ensure_slot(candidate_slot);
        MultiplicityKvSlotMeta& meta = slot_meta_[candidate_slot];
        if (!meta.can_merge(cfg_.max_mult)) {
            ++saturated_hits_;
            return false;
        }
        const float dist = kv_l2_dist(k_t, v_t, k_s, v_s, d_k, d_v);
        if (!std::isfinite(dist) || !std::isfinite(cfg_.dist_thresh) || cfg_.dist_thresh <= 0.0f) {
            ++invalid_hits_;
            return false;
        }
        record_dist(dist);
        if (!(dist < cfg_.dist_thresh)) {
            return false;
        }
        if (q_opt && ctx_k_opt && ctx_v_opt && ctx_len > 0u && candidate_slot < ctx_len && d_k == d_v) {
            const double err = simulate_merge_attn_err(
                q_opt, ctx_k_opt, ctx_v_opt, ctx_len, d_k, candidate_slot, meta, k_t, v_t, k_s, v_s, attn_scale);
            if (std::isfinite(err)) {
                attn_err_sum_ += err;
                if (err > attn_err_max_) attn_err_max_ = err;
                ++attn_err_samples_;
            }
        }
        if (!merge_kv_running_mean(k_s, v_s, k_t, v_t, d_k, d_v, meta, cfg_.max_mult)) {
            ++invalid_hits_;
            return false;
        }
        ++mergeable_hits_;
        return true;
    }

    ShadowTrackerSnapshot snapshot() const {
        ShadowTrackerSnapshot s;
        s.total_tokens     = total_tokens_;
        s.sam_hits         = sam_hits_;
        s.mergeable_hits   = mergeable_hits_;
        s.saturated_hits   = saturated_hits_;
        s.invalid_hits     = invalid_hits_;
        s.attn_err_samples = attn_err_samples_;
        if (total_tokens_ > 0u) {
            s.mergeable_fraction = static_cast<double>(mergeable_hits_) / static_cast<double>(total_tokens_);
            const uint64_t retained = (mergeable_hits_ < total_tokens_) ? (total_tokens_ - mergeable_hits_) : 1u;
            s.kv_compression_ratio  = static_cast<double>(total_tokens_) / static_cast<double>(retained);
        }
        if (dist_count_ > 0u) {
            s.mean_dist = dist_sum_ / static_cast<double>(dist_count_);
        }
        if (!dist_samples_.empty()) {
            std::vector<float> sorted = dist_samples_;
            std::sort(sorted.begin(), sorted.end());
            const double pos = 0.95 * static_cast<double>(sorted.size() - 1u);
            const size_t lo  = static_cast<size_t>(std::floor(pos));
            const size_t hi  = std::min(lo + 1u, sorted.size() - 1u);
            const double f   = pos - static_cast<double>(lo);
            s.p95_dist = static_cast<double>(sorted[lo]) * (1.0 - f) + static_cast<double>(sorted[hi]) * f;
        }
        if (attn_err_samples_ > 0u) {
            s.mean_attn_rel_err = attn_err_sum_ / static_cast<double>(attn_err_samples_);
            s.max_attn_rel_err  = attn_err_max_;
        }
        return s;
    }

private:
    void ensure_slot(size_t slot) {
        if (slot >= slot_meta_.size()) {
            slot_meta_.resize(slot + 1u, MultiplicityKvSlotMeta{});
        }
    }

    void record_dist(float dist) {
        dist_sum_ += static_cast<double>(dist);
        ++dist_count_;
        ++dist_seen_;
        if (dist_samples_.size() < cfg_.max_dist_samples) {
            dist_samples_.push_back(dist);
        } else {
            // Deterministic stride replacement (splitmix64) keeps memory strictly bounded.
            const uint64_t r = detail::splitmix64(dist_seen_) % dist_seen_;
            if (r < cfg_.max_dist_samples) {
                dist_samples_[static_cast<size_t>(r)] = dist;
            }
        }
    }

    double simulate_merge_attn_err(
        const float*                  q,
        const float*                  ctx_k,
        const float*                  ctx_v,
        size_t                        ctx_len,
        size_t                        dim,
        size_t                        cand_slot,
        const MultiplicityKvSlotMeta& meta,
        const float*                  k_t,
        const float*                  v_t,
        const float*                  k_s,
        const float*                  v_s,
        float                         attn_scale) const
    {
        const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(dim)));

        // Unmerged exact softmax: existing context (with slot multiplicities) + appended (k_t, v_t, m=1).
        std::vector<float> k_unmerged(ctx_k, ctx_k + ctx_len * dim);
        std::vector<float> v_unmerged(ctx_v, ctx_v + ctx_len * dim);
        k_unmerged.insert(k_unmerged.end(), k_t, k_t + dim);
        v_unmerged.insert(v_unmerged.end(), v_t, v_t + dim);
        std::vector<uint8_t> m_unmerged(ctx_len + 1u, uint8_t{1});
        for (size_t i = 0; i < std::min(ctx_len, slot_meta_.size()); ++i) {
            m_unmerged[i] = slot_meta_[i].mult;
        }
        m_unmerged[cand_slot] = meta.mult;
        m_unmerged[ctx_len]   = uint8_t{1};

        // Merged softmax: candidate slot replaced with running mean and m + 1.
        std::vector<float> k_merged(ctx_k, ctx_k + ctx_len * dim);
        std::vector<float> v_merged(ctx_v, ctx_v + ctx_len * dim);
        std::vector<uint8_t> m_merged(m_unmerged.begin(), m_unmerged.begin() + static_cast<std::ptrdiff_t>(ctx_len));
        const double dm  = static_cast<double>(meta.mult);
        const double inv = 1.0 / (dm + 1.0);
        for (size_t i = 0; i < dim; ++i) {
            k_merged[cand_slot * dim + i] = static_cast<float>(
                (dm * static_cast<double>(k_s[i]) + static_cast<double>(k_t[i])) * inv);
            v_merged[cand_slot * dim + i] = static_cast<float>(
                (dm * static_cast<double>(v_s[i]) + static_cast<double>(v_t[i])) * inv);
        }
        m_merged[cand_slot] = static_cast<uint8_t>(meta.mult + 1u);

        std::vector<float> out_ref(dim, 0.0f), out_mrg(dim, 0.0f);
        if (!attention_with_multiplicity(q, k_unmerged.data(), v_unmerged.data(), m_unmerged.data(),
                                         ctx_len + 1u, dim, scale, out_ref.data(), true) ||
            !attention_with_multiplicity(q, k_merged.data(), v_merged.data(), m_merged.data(),
                                         ctx_len, dim, scale, out_mrg.data(), true)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return relative_l2_error(out_ref.data(), out_mrg.data(), dim);
    }

    MultiplicityShadowConfig            cfg_;
    uint64_t                            total_tokens_     = 0u;
    uint64_t                            sam_hits_         = 0u;
    uint64_t                            mergeable_hits_   = 0u;
    uint64_t                            saturated_hits_   = 0u;
    uint64_t                            invalid_hits_     = 0u;
    double                              dist_sum_         = 0.0;
    uint64_t                            dist_count_       = 0u;
    uint64_t                            dist_seen_        = 0u;
    double                              attn_err_sum_     = 0.0;
    double                              attn_err_max_     = 0.0;
    uint64_t                            attn_err_samples_ = 0u;
    std::vector<float>                  dist_samples_;
    std::vector<MultiplicityKvSlotMeta> slot_meta_;
};

}  // namespace mult_kv
}  // namespace nemochonk
}  // namespace hf
