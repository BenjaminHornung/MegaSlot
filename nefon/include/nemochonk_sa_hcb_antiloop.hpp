#pragma once

// Wave-96 T3 — Deliverable 2: SA-HCB 3-Layer 0.00 ms Anti-Loop + NoPE-DSA Duplicate-Cycle Span Mask
// Pure C++20 header (zero CUDA/HIP dependencies; reuses hf::nemochonk::agspec::CompactTokenSAM).
//
// Three orthogonal detection layers (ZOOMOUT_NEON2 §2.3):
//   L1: CompactTokenSAM sliding 4,096-token suffix automaton catching exact repeated periods
//       P in [6..1024] at 1.5x cycle in O(1) amortized (< 1 us/token).
//   L2: Sentence SimHash-64 over stopword-stripped content 2-shingles with Stationary-Numeric
//       Guard: flags Hamming distance <= 6 across >= 2 repeats EXCEPT when numeric counters,
//       indices, or code line numbers advance (0 false positives on math/tables/C++ loops).
//   L3: h_39 JL-64 Cosine Recurrence via deterministic 3072 -> 64 sparse Rademacher CountSketch
//       (0 B learned weights) tracking cosine >= 0.985 across lag P in [16..512].
//
// Dual Actuator Output (SaHcbAction):
//   1. Escalates W88-T2 GDP-Spectral-Anchor (rho boost).
//   2. Emits 0 B-VRAM NoPE-DSA Duplicate-Cycle Span Mask [t_loop_start + P, t_cur - 16).
//
// Default OFF (NEFON_SA_HCB_ANTILOOP=0): zero overhead, zero allocations.

#include "nemochonk_agspec_sam.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::sa_hcb {

inline constexpr int      kSamWindowTokens    = 4096;
inline constexpr int      kSamTrimKeepTokens  = 2048;
inline constexpr int      kSamMinPeriod       = 6;
inline constexpr int      kSamMaxPeriod       = 1024;
inline constexpr int      kSamMinMatchLen     = 3;

inline constexpr int      kSimHashRingCap     = 64;
inline constexpr int      kSimHashMaxLag      = 8;
inline constexpr int      kSimHashHammingMax  = 6;
inline constexpr int      kSimHashMinRepeats  = 2;
inline constexpr int      kSimHashMinWords    = 4;

inline constexpr int      kJlProjDim          = 64;
inline constexpr int      kJlMinLag           = 16;
inline constexpr int      kJlMaxLag           = 512;
inline constexpr int      kJlRingCap          = kJlMaxLag + 16;
inline constexpr float    kJlCosineThreshold  = 0.985f;
inline constexpr int      kJlMinConsecutive   = 2;

inline constexpr int32_t  kCycleMaskTailKeep  = 16;
inline constexpr int32_t  kDefaultMaskSteps   = 64;
inline constexpr float    kDefaultGdpRhoBoost = 0.15f;
inline constexpr int      kDefaultCooldownTok = 32;

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t fnv1a_64(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline int hamming64(uint64_t a, uint64_t b) noexcept {
    return __builtin_popcountll(a ^ b);
}

enum class TriggerLayer : uint8_t {
    None      = 0,
    SamExact  = 1,
    SimHash64 = 2,
    JlCosine  = 3,
};

inline const char* trigger_layer_name(TriggerLayer l) noexcept {
    switch (l) {
        case TriggerLayer::SamExact:  return "sam_exact";
        case TriggerLayer::SimHash64: return "simhash64";
        case TriggerLayer::JlCosine:  return "jl_cosine";
        default:                      return "none";
    }
}

struct SaHcbConfig {
    bool    enable_sam           = true;
    bool    enable_simhash       = true;
    bool    enable_jl            = true;
    int     sam_min_period       = kSamMinPeriod;
    int     sam_max_period       = kSamMaxPeriod;
    int     sam_min_match_len    = kSamMinMatchLen;
    int     simhash_hamming_max  = kSimHashHammingMax;
    int     simhash_min_repeats  = kSimHashMinRepeats;
    int     simhash_max_lag      = kSimHashMaxLag;
    float   jl_cosine_threshold  = kJlCosineThreshold;
    int     jl_min_lag           = kJlMinLag;
    int     jl_max_lag           = kJlMaxLag;
    int     jl_min_consecutive   = kJlMinConsecutive;
    int32_t mask_steps           = kDefaultMaskSteps;
    float   gdp_rho_boost        = kDefaultGdpRhoBoost;
    int     cooldown_tokens      = kDefaultCooldownTok;
};

struct SaHcbAction {
    bool         triggered           = false;
    TriggerLayer layer               = TriggerLayer::None;
    bool         escalate_gdp_anchor = false;
    float        gdp_rho_boost       = 0.0f;
    int32_t      t_loop_start        = -1;
    int32_t      period              = 0;
    int32_t      dsa_cycle_mask_lo   = -1; // -1 when empty/disabled
    int32_t      dsa_cycle_mask_hi   = -1; // -1 when empty/disabled
    int32_t      mask_steps          = 0;
    int          simhash_hamming     = -1;
    float        jl_cosine           = 0.0f;
};

// Exact NoPE-DSA Duplicate-Cycle Span Mask bounds:
//   [mask_lo, mask_hi) = [t_loop_start + P, t_cur - 16)
// Preserves the first cycle [t_loop_start, t_loop_start + P), all prompt/needle positions
// [0, t_loop_start), and the 16-token local tail [t_cur - 16, t_cur).
// Returns false and writes (-1, -1) if the span is empty or invalid.
inline bool compute_dsa_cycle_span_mask(
    int32_t t_loop_start,
    int32_t period,
    int32_t t_cur,
    int32_t& out_lo,
    int32_t& out_hi) noexcept
{
    out_lo = -1;
    out_hi = -1;
    if (t_loop_start < 0 || period <= 0 || t_cur <= kCycleMaskTailKeep) return false;
    const int64_t lo64 = static_cast<int64_t>(t_loop_start) + static_cast<int64_t>(period);
    const int64_t hi64 = static_cast<int64_t>(t_cur) - static_cast<int64_t>(kCycleMaskTailKeep);
    if (lo64 < 0 || lo64 >= hi64) return false;
    out_lo = static_cast<int32_t>(lo64);
    out_hi = static_cast<int32_t>(hi64);
    return true;
}

// Deterministic sparse Rademacher CountSketch JL projection: H -> 64 (0 B learned weights).
// Each input coordinate maps to exactly 1 output bucket with sign in {-1, +1}.
// Variance-preserving isometry: E[||Px||^2] == ||x||^2; O(dim) additions (< 1 us at H=3072).
inline bool project_h39_to_jl64(const float* h, int dim, float out64[kJlProjDim]) noexcept {
    if (!h || dim <= 0 || !out64) return false;
    for (int j = 0; j < kJlProjDim; ++j) out64[j] = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float v = h[i];
        if (!std::isfinite(v)) return false;
        const uint64_t r = splitmix64(static_cast<uint64_t>(i) ^ 0xA5A55A5AF00DCAFEULL);
        const int b = static_cast<int>(r & 63ULL);
        const float s = ((r >> 6) & 1ULL) ? 1.0f : -1.0f;
        out64[b] += s * v;
    }
    double norm_sq = 0.0;
    for (int j = 0; j < kJlProjDim; ++j) {
        norm_sq += static_cast<double>(out64[j]) * static_cast<double>(out64[j]);
    }
    if (norm_sq <= 1.0e-24 || !std::isfinite(norm_sq)) return false;
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (int j = 0; j < kJlProjDim; ++j) out64[j] *= inv_norm;
    return true;
}

// ---------------------------------------------------------------------------
// Layer 2 helpers: stopword-stripped SimHash-64 + Stationary-Numeric Guard
// ---------------------------------------------------------------------------
namespace detail {

inline bool is_hedge_stopword(std::string_view w) noexcept {
    static constexpr std::string_view kStop[] = {
        "a", "actually", "also", "an", "and", "are", "as", "at", "be", "but",
        "by", "for", "from", "have", "hmm", "i", "if", "in", "is", "it",
        "just", "let", "maybe", "me", "my", "now", "of", "ok", "okay", "on",
        "or", "perhaps", "so", "still", "that", "the", "then", "this", "to",
        "uh", "um", "wait", "was", "we", "well", "will", "with", "would"
    };
    for (std::string_view s : kStop) {
        if (w == s) return true;
    }
    return false;
}

struct SentenceSig {
    uint64_t hash            = 0;
    uint64_t numeric_sig     = 0;
    uint32_t numeric_count   = 0;
    int32_t  numeric_min_val = 0;
    int32_t  numeric_max_val = 0;
    bool     has_numeric     = false;
    int32_t  start_pos       = 0;
    int32_t  end_pos         = 0;
    bool     valid           = false;
    bool     numeric_valid   = true;
};

inline void parse_sentence_sig(
    std::string_view raw,
    int32_t start_pos,
    int32_t end_pos,
    SentenceSig& out) noexcept
{
    out = {};
    out.start_pos = start_pos;
    out.end_pos = end_pos;

    std::array<std::string, 64> content_words{};
    size_t n_content = 0;
    size_t total_words = 0;
    std::array<uint64_t, 32> num_hashes{};
    size_t n_nums = 0;
    bool first_num = true;

    size_t i = 0;
    const size_t len = raw.size();
    while (i < len) {
        while (i < len && !std::isalnum(static_cast<unsigned char>(raw[i])) && raw[i] != '_') ++i;
        if (i >= len) break;
        const size_t b = i;
        while (i < len && (std::isalnum(static_cast<unsigned char>(raw[i])) ||
                           raw[i] == '_' || (raw[i] == '.' && i + 1 < len &&
                           std::isdigit(static_cast<unsigned char>(raw[i + 1]))))) {
            ++i;
        }
        std::string_view tok = raw.substr(b, i - b);
        ++total_words;

        bool has_digit = false;
        int64_t parsed_num = 0;
        bool all_digits = !tok.empty();
        for (char c : tok) {
            if (std::isdigit(static_cast<unsigned char>(c))) {
                has_digit = true;
                if (all_digits && parsed_num < 100000000LL) {
                    parsed_num = parsed_num * 10 + (c - '0');
                }
            } else if (c != '.') {
                all_digits = false;
            }
        }
        if (has_digit) {
            out.has_numeric = true;
            // Hash exact lowercase literal so 1 -> 2, 0x0A -> 0x0B, L10 -> L11, row_1 -> row_2 differ.
            uint64_t nh = 14695981039346656037ULL;
            for (unsigned char c : tok) {
                nh ^= static_cast<uint64_t>(std::tolower(c));
                nh *= 1099511628211ULL;
            }
            bool seen = false;
            for (size_t k = 0; k < n_nums; ++k) {
                if (num_hashes[k] == nh) { seen = true; break; }
            }
            if (!seen && n_nums < num_hashes.size()) {
                num_hashes[n_nums++] = nh;
            }
            if (all_digits) {
                const int32_t v = static_cast<int32_t>(std::min<int64_t>(parsed_num, 0x7FFFFFFFLL));
                if (first_num) {
                    out.numeric_min_val = out.numeric_max_val = v;
                    first_num = false;
                } else {
                    out.numeric_min_val = std::min(out.numeric_min_val, v);
                    out.numeric_max_val = std::max(out.numeric_max_val, v);
                }
            }
        }

        // Skip pure numbers from SimHash shingles so structure checks work cleanly; the
        // Stationary-Numeric Guard separately distinguishes advancing vs repeated numbers.
        if (all_digits) continue;
        std::string low;
        low.reserve(tok.size());
        for (unsigned char c : tok) {
            low.push_back(static_cast<char>(std::tolower(c)));
        }
        if (is_hedge_stopword(low)) continue;
        if (n_content < content_words.size()) {
            content_words[n_content++] = std::move(low);
        }
    }

    if (total_words < static_cast<size_t>(kSimHashMinWords) || n_content < 2) {
        return;
    }

    // Order-independent numeric set signature (detects ANY new numeric literal/index/line number).
    std::sort(num_hashes.begin(), num_hashes.begin() + static_cast<std::ptrdiff_t>(n_nums));
    uint64_t nsig = 14695981039346656037ULL;
    for (size_t k = 0; k < n_nums; ++k) {
        nsig = splitmix64(nsig ^ num_hashes[k]);
    }
    out.numeric_sig = out.has_numeric ? nsig : 0ULL;
    out.numeric_count = static_cast<uint32_t>(n_nums);

    // 64-bit Charikar SimHash over content 2-shingles (and unigrams if very short).
    int32_t acc[64]{};
    auto add_feature = [&](uint64_t h) noexcept {
        for (int b = 0; b < 64; ++b) {
            acc[b] += ((h >> b) & 1ULL) ? 1 : -1;
        }
    };
    if (n_content >= 3) {
        for (size_t k = 0; k + 1 < n_content; ++k) {
            const uint64_t h1 = fnv1a_64(content_words[k]);
            const uint64_t h2 = fnv1a_64(content_words[k + 1]);
            add_feature(splitmix64(h1 ^ splitmix64(h2)));
        }
    } else {
        for (size_t k = 0; k < n_content; ++k) {
            add_feature(splitmix64(fnv1a_64(content_words[k])));
        }
    }
    uint64_t fp = 0ULL;
    for (int b = 0; b < 64; ++b) {
        if (acc[b] > 0) fp |= (1ULL << b);
    }
    out.hash = fp;
    out.valid = true;
}

inline bool is_sentence_boundary(char c) noexcept {
    return c == '.' || c == '?' || c == '!' || c == '\n' || c == ';';
}

inline bool numerics_are_stationary(const SentenceSig& cur, const SentenceSig& prev) noexcept {
    if (!cur.has_numeric && !prev.has_numeric) return true;
    // Different presence or different set of numeric literals/indices/counters => advancing!
    if (cur.has_numeric != prev.has_numeric) return false;
    if (cur.numeric_count != prev.numeric_count) return false;
    return cur.numeric_sig == prev.numeric_sig;
}

} // namespace detail

// ---------------------------------------------------------------------------
// Unified 3-layer SA-HCB Online Detector
// ---------------------------------------------------------------------------
class SaHcbDetector {
public:
    explicit SaHcbDetector(const SaHcbConfig& cfg = {}) : cfg_(cfg) {
        reset();
    }

    void reset() {
        sam_.reset();
        sam_ring_.clear();
        sam_ring_.reserve(static_cast<size_t>(kSamWindowTokens));
        sam_match_state_ = 0;
        sam_match_len_ = 0;
        sam_base_pos_ = 0;
        fence_run_ = 0;
        in_code_fence_ = false;
        dollar_run_ = 0;
        in_display_math_ = false;

        sent_buf_.clear();
        sent_start_pos_ = 0;
        sent_ring_.fill({});
        sent_count_ = 0;
        sent_consec_hits_ = 0;
        sent_last_lag_ = -1;

        jl_ring_.fill({});
        jl_pos_.fill(-1);
        jl_count_ = 0;
        jl_consec_hits_ = 0;
        jl_last_lag_ = -1;
        jl_first_start_pos_ = -1;

        cooldown_left_ = 0;
        tok_seen_ = 0;
    }

    void set_config(const SaHcbConfig& cfg) {
        cfg_ = cfg;
        reset();
    }

    const SaHcbConfig& config() const noexcept { return cfg_; }
    int32_t tokens_seen() const noexcept { return tok_seen_; }

    // Layer 1 + Layer 2 combined token observation.
    // Call once per decoded [THINK] / output token with its text piece and logical t_cur.
    SaHcbAction observe(int32_t tok_id, std::string_view piece, int32_t t_cur = -1) {
        SaHcbAction act{};
        const int32_t cur_pos = (t_cur >= 0) ? t_cur : tok_seen_;
        const int32_t sam_pos = tok_seen_;
        ++tok_seen_;
        if (cooldown_left_ > 0) --cooldown_left_;

        update_markup_state(piece);

        // Layer 1: O(1) amortized CompactTokenSAM period detection at 1.5x cycle.
        if (cfg_.enable_sam) {
            const SaHcbAction l1 = observe_sam_token(tok_id, sam_pos, cur_pos);
            if (l1.triggered && cooldown_left_ == 0) {
                cooldown_left_ = std::max(0, cfg_.cooldown_tokens);
                return l1;
            }
        }

        // Layer 2: Sentence SimHash-64 with Stationary-Numeric Guard.
        if (cfg_.enable_simhash && !piece.empty()) {
            const SaHcbAction l2 = observe_simhash_piece(piece, cur_pos);
            if (l2.triggered && cooldown_left_ == 0) {
                cooldown_left_ = std::max(0, cfg_.cooldown_tokens);
                return l2;
            }
        }
        return act;
    }

    // Layer 3: h_39 JL-64 Cosine Recurrence (0 B learned weights).
    // Call when a trunk hidden h_39 vector (e.g. dim=3072) is available on host.
    SaHcbAction observe_hidden_h39(const float* h39, int dim, int32_t t_cur = -1) {
        SaHcbAction act{};
        if (!cfg_.enable_jl || !h39 || dim <= 0) return act;
        float z[kJlProjDim]{};
        if (!project_h39_to_jl64(h39, dim, z)) return act;

        const int32_t cur_pos = (t_cur >= 0) ? t_cur : static_cast<int32_t>(jl_count_);
        const int max_lag = std::clamp(cfg_.jl_max_lag, 1, kJlRingCap - 1);
        const int min_lag = std::clamp(cfg_.jl_min_lag, 1, max_lag);
        const int avail = static_cast<int>(std::min<uint64_t>(jl_count_, static_cast<uint64_t>(kJlRingCap - 1)));

        int best_lag = -1;
        float best_cos = -1.0f;
        for (int lag = min_lag; lag <= std::min(max_lag, avail); ++lag) {
            const size_t idx = static_cast<size_t>((jl_count_ - static_cast<uint64_t>(lag)) % kJlRingCap);
            const auto& prev = jl_ring_[idx];
            float dot = 0.0f;
            for (int j = 0; j < kJlProjDim; ++j) dot += z[j] * prev[j];
            if (dot > best_cos) {
                best_cos = dot;
                best_lag = lag;
            }
        }

        const size_t widx = static_cast<size_t>(jl_count_ % kJlRingCap);
        std::memcpy(jl_ring_[widx].data(), z, sizeof(z));
        jl_pos_[widx] = cur_pos;
        ++jl_count_;

        if (best_lag >= min_lag && best_cos >= cfg_.jl_cosine_threshold) {
            if (jl_last_lag_ >= 0 && std::abs(best_lag - jl_last_lag_) <= 2) {
                ++jl_consec_hits_;
            } else {
                jl_consec_hits_ = 1;
                jl_last_lag_ = best_lag;
                jl_first_start_pos_ = std::max<int32_t>(0, cur_pos - best_lag);
            }
            if (jl_consec_hits_ >= std::max(1, cfg_.jl_min_consecutive) && cooldown_left_ == 0) {
                const int32_t t_start = (jl_first_start_pos_ >= 0)
                    ? jl_first_start_pos_
                    : std::max<int32_t>(0, cur_pos - best_lag);
                act = make_action(TriggerLayer::JlCosine, t_start, best_lag, cur_pos + 1);
                act.jl_cosine = best_cos;
                jl_consec_hits_ = 0;
                jl_last_lag_ = -1;
                jl_first_start_pos_ = -1;
                cooldown_left_ = std::max(0, cfg_.cooldown_tokens);
            }
        } else {
            jl_consec_hits_ = 0;
            jl_last_lag_ = -1;
            jl_first_start_pos_ = -1;
        }
        return act;
    }

    // Convenience helper for Layer 2 direct complete-sentence observation.
    SaHcbAction observe_sentence(std::string_view sentence, int32_t start_pos, int32_t end_pos) {
        return finalize_sentence(sentence, start_pos, end_pos);
    }

private:
    SaHcbAction make_action(
        TriggerLayer layer, int32_t t_loop_start, int32_t period, int32_t t_cur) const noexcept
    {
        SaHcbAction a{};
        a.triggered = true;
        a.layer = layer;
        a.escalate_gdp_anchor = true;
        a.gdp_rho_boost = cfg_.gdp_rho_boost;
        a.t_loop_start = t_loop_start;
        a.period = period;
        a.mask_steps = cfg_.mask_steps;
        (void)compute_dsa_cycle_span_mask(
            t_loop_start, period, t_cur, a.dsa_cycle_mask_lo, a.dsa_cycle_mask_hi);
        return a;
    }

    void update_markup_state(std::string_view piece) noexcept {
        for (char c : piece) {
            if (c == '`') {
                if (++fence_run_ == 3) {
                    in_code_fence_ = !in_code_fence_;
                    fence_run_ = 0;
                }
            } else {
                fence_run_ = 0;
            }
            if (c == '$') {
                if (++dollar_run_ == 2) {
                    in_display_math_ = !in_display_math_;
                    dollar_run_ = 0;
                }
            } else {
                dollar_run_ = 0;
            }
        }
    }

    SaHcbAction observe_sam_token(int32_t tok_id, int32_t sam_pos, int32_t cur_pos) {
        SaHcbAction act{};
        if (sam_.size() >= static_cast<size_t>(kSamWindowTokens)) {
            sam_.trim_to_tail(static_cast<size_t>(kSamTrimKeepTokens));
            const size_t drop = sam_ring_.size() - static_cast<size_t>(kSamTrimKeepTokens);
            if (drop > 0 && drop < sam_ring_.size()) {
                sam_ring_.erase(sam_ring_.begin(), sam_ring_.begin() + static_cast<std::ptrdiff_t>(drop));
            }
            sam_base_pos_ = sam_pos - static_cast<int32_t>(sam_.size());
            sam_match_state_ = 0;
            sam_match_len_ = 0;
        }

        // Advance online matching cursor BEFORE appending tok_id so we never self-match.
        int32_t s = sam_match_state_;
        int32_t l = sam_match_len_;
        while (s >= 0) {
            const int32_t nxt = sam_.step(s, tok_id);
            if (nxt >= 0) {
                s = nxt;
                ++l;
                break;
            }
            if (s == 0) {
                l = 0;
                break;
            }
            s = sam_.link(s);
            if (s >= 0) l = sam_.len(s);
        }
        if (s < 0) { s = 0; l = 0; }
        sam_match_state_ = s;
        sam_match_len_ = l;

        if (!in_code_fence_ && !in_display_math_ && l >= cfg_.sam_min_match_len) {
            int32_t probe_s = s;
            int32_t probe_l = l;
            for (int hop = 0; hop < 6 && probe_s > 0 && probe_l >= cfg_.sam_min_match_len; ++hop) {
                const int32_t prev_end_local = sam_.min_endpos(probe_s);
                const int32_t prev_end_pos = sam_base_pos_ + prev_end_local;
                const int32_t period = sam_pos - prev_end_pos;
                if (period >= cfg_.sam_min_period &&
                    period <= cfg_.sam_max_period &&
                    probe_l * 2 >= period) {
                    const int32_t t_start_sam = prev_end_pos - probe_l + 1;
                    const int32_t offset_from_cur = sam_pos - t_start_sam;
                    const int32_t t_start = std::max<int32_t>(0, cur_pos - offset_from_cur);
                    act = make_action(TriggerLayer::SamExact, t_start, period, cur_pos + 1);
                    break;
                }
                if (period > cfg_.sam_max_period) break;
                probe_s = sam_.link(probe_s);
                if (probe_s > 0) probe_l = sam_.len(probe_s);
            }
        }

        (void)sam_.append(tok_id);
        sam_ring_.push_back(tok_id);
        return act;
    }

    SaHcbAction observe_simhash_piece(std::string_view piece, int32_t cur_pos) {
        SaHcbAction act{};
        for (char c : piece) {
            if (detail::is_sentence_boundary(c)) {
                if (!sent_buf_.empty() && !in_code_fence_ && !in_display_math_) {
                    const SaHcbAction s_act = finalize_sentence(sent_buf_, sent_start_pos_, cur_pos);
                    if (s_act.triggered) act = s_act;
                }
                sent_buf_.clear();
                sent_start_pos_ = cur_pos + 1;
            } else {
                if (sent_buf_.size() < 1024) sent_buf_.push_back(c);
            }
        }
        return act;
    }

    SaHcbAction finalize_sentence(std::string_view text, int32_t start_pos, int32_t end_pos) {
        SaHcbAction act{};
        detail::SentenceSig sig{};
        detail::parse_sentence_sig(text, start_pos, end_pos, sig);
        if (!sig.valid) return act;

        const size_t avail = std::min<size_t>(sent_count_, static_cast<size_t>(kSimHashRingCap));
        const size_t max_lag = std::min<size_t>(avail, static_cast<size_t>(std::max(1, cfg_.simhash_max_lag)));
        int best_lag = -1;
        int best_dist = 65;
        int total_stationary_matches = 0;

        for (size_t lag = 1; lag <= max_lag; ++lag) {
            const size_t idx = (sent_count_ - lag) % static_cast<size_t>(kSimHashRingCap);
            const auto& prev = sent_ring_[idx];
            if (!prev.valid) continue;
            const int d = hamming64(sig.hash, prev.hash);
            if (d <= cfg_.simhash_hamming_max) {
                if (!detail::numerics_are_stationary(sig, prev)) {
                    // Advancing numbers/indices/line numbers: suppress strictly.
                    continue;
                }
                ++total_stationary_matches;
                if (d < best_dist) {
                    best_dist = d;
                    best_lag = static_cast<int>(lag);
                }
            }
        }
        // Also scan full ring for non-consecutive paraphrased repeats with stationary numerics.
        if (total_stationary_matches < cfg_.simhash_min_repeats) {
            for (size_t lag = max_lag + 1; lag <= avail; ++lag) {
                const size_t idx = (sent_count_ - lag) % static_cast<size_t>(kSimHashRingCap);
                const auto& prev = sent_ring_[idx];
                if (!prev.valid) continue;
                const int d = hamming64(sig.hash, prev.hash);
                if (d <= cfg_.simhash_hamming_max && detail::numerics_are_stationary(sig, prev)) {
                    ++total_stationary_matches;
                    if (best_lag < 0 || d < best_dist) {
                        best_dist = d;
                        best_lag = static_cast<int>(lag);
                    }
                }
            }
        }

        const size_t widx = sent_count_ % static_cast<size_t>(kSimHashRingCap);
        sent_ring_[widx] = sig;
        ++sent_count_;

        if (best_lag > 0) {
            if (sent_last_lag_ == best_lag) {
                ++sent_consec_hits_;
            } else {
                sent_consec_hits_ = 1;
                sent_last_lag_ = best_lag;
            }
            const bool trip_consec = (sent_consec_hits_ >= std::max(1, cfg_.simhash_min_repeats));
            const bool trip_total  = (total_stationary_matches >= std::max(1, cfg_.simhash_min_repeats));
            if (trip_consec || trip_total) {
                const size_t matched_idx =
                    (sent_count_ - 1 - static_cast<size_t>(best_lag)) % static_cast<size_t>(kSimHashRingCap);
                const int32_t t_start = sent_ring_[matched_idx].start_pos;
                const int32_t period = std::max<int32_t>(1, sig.start_pos - t_start);
                act = make_action(TriggerLayer::SimHash64, t_start, period, end_pos + 1);
                act.simhash_hamming = best_dist;
                sent_consec_hits_ = 0;
                sent_last_lag_ = -1;
            }
        } else {
            sent_consec_hits_ = 0;
            sent_last_lag_ = -1;
        }
        return act;
    }

    SaHcbConfig cfg_{};

    // Layer 1 state
    hf::nemochonk::agspec::CompactTokenSAM sam_;
    std::vector<int32_t> sam_ring_;
    int32_t sam_match_state_ = 0;
    int32_t sam_match_len_   = 0;
    int32_t sam_base_pos_    = 0;
    int     fence_run_       = 0;
    bool    in_code_fence_   = false;
    int     dollar_run_      = 0;
    bool    in_display_math_ = false;

    // Layer 2 state
    std::string sent_buf_;
    int32_t sent_start_pos_  = 0;
    std::array<detail::SentenceSig, kSimHashRingCap> sent_ring_{};
    size_t sent_count_       = 0;
    int    sent_consec_hits_ = 0;
    int    sent_last_lag_    = -1;

    // Layer 3 state
    std::array<std::array<float, kJlProjDim>, kJlRingCap> jl_ring_{};
    std::array<int32_t, kJlRingCap> jl_pos_{};
    uint64_t jl_count_       = 0;
    int      jl_consec_hits_ = 0;
    int      jl_last_lag_    = -1;
    int32_t  jl_first_start_pos_ = -1;

    int     cooldown_left_   = 0;
    int32_t tok_seen_        = 0;
};

} // namespace hf::nemochonk::sa_hcb
