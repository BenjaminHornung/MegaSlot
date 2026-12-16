#pragma once

// Think-scoped overthinking-marker logit penalty (arXiv:2606.00206).
//
// While the model is inside a  thinking block, path-forking hesitation markers
// ("Wait", "Alternatively", "Warte", ...) are penalized so the reasoning
// continues instead of re-opening the same branch. Outside  thinking nothing is
// touched: normal answers and code blocks keep their exact logits.
//
// This header is host-only and CPU-testable; the GPU kernel lives in engine.cu.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace hf {

// Qwen4 special-token defaults (tokenizer_config.json may override them).
inline constexpr int64_t kQwen4ThinkOpenId  = 248068; //  thinking
inline constexpr int64_t kQwen4ThinkCloseId = 248069; // </think>

// Curated EN+DE path-forking hesitation markers. Exact decoded-token matches
// only: " Wait" matches, "await"/"waiting"/"wait_for" do NOT.
inline std::vector<std::string> default_overthink_markers() {
    return {
        "Wait", " Wait", "wait", " wait", "Wait,", " Wait,",
        "Alternatively", " Alternatively", "However", " However",
        "Actually", " Actually", "Hmm", " Hmm",
        "Moment", " Moment", "Warte", " Warte",
        "Allerdings", " Allerdings",
    };
}

// Split a comma-separated NEFON_OVERTHINK_MARKERS value. `\,` (and `\\`) escape
// a literal comma (and backslash), so "Wait\, Hmm" yields {"Wait,", " Hmm"}.
// Empty fields are skipped; leading spaces are significant and preserved.
inline std::vector<std::string> parse_overthink_markers(std::string_view csv) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < csv.size(); ++i) {
        const char c = csv[i];
        if (c == '\\' && i + 1 < csv.size() && (csv[i + 1] == ',' || csv[i + 1] == '\\')) {
            cur.push_back(csv[++i]);
        } else if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// `raw` is the NEFON_OVERTHINK_MARKERS value (nullptr when unset).
inline std::vector<std::string> overthink_markers_from_env(const char* raw) {
    if (raw != nullptr && raw[0] != '\0') {
        std::vector<std::string> custom = parse_overthink_markers(raw);
        if (!custom.empty()) return custom;
    }
    return default_overthink_markers();
}

// Positive values are accepted but mean "penalize": 1.5 -> -1.5.
inline float normalize_overthink_penalty(float v) {
    if (v == 0.0f || !std::isfinite(v)) return 0.0f;
    return -std::fabs(v);
}

inline bool overthink_penalty_enabled(float penalty) { return penalty != 0.0f; }

// `raw` is the NEFON_OVERTHINK_PENALTY value (nullptr when unset).
inline float overthink_penalty_from_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return 0.0f;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !std::isfinite(v)) return 0.0f;
    if (v > 0.0f) {
        std::fprintf(stderr,
                     "[Overthink] NEFON_OVERTHINK_PENALTY=%g is positive; using %g "
                     "(a penalty is subtracted from marker logits)\n",
                     static_cast<double>(v), static_cast<double>(-v));
    }
    return normalize_overthink_penalty(v);
}

// Exact decoded-token byte match against the marker list.
inline bool match_overthink_marker(const std::string& decoded_tok,
                                   const std::vector<std::string>& markers) {
    return std::find(markers.begin(), markers.end(), decoded_tok) != markers.end();
}

// Tracks  thinking / </think> across prompt and committed tokens.
//
// For a verify window [t_0 .. t_{n-1}] row m predicts the token AFTER t_m, so
// row_mask() returns bit m = 1 iff that prediction is inside  thinking. A row
// whose own token is </think> is always 0 (the answer starts right after it),
// which keeps normal answers and code blocks unpenalized.
struct ThinkStateTracker {
    bool in_think = false;
    int64_t think_start_id = kQwen4ThinkOpenId;
    int64_t think_end_id = kQwen4ThinkCloseId;

    void reset(bool start_in_think = false) { in_think = start_in_think; }

    uint32_t row_mask(const int64_t* toks, int n) const {
        if (toks == nullptr || n <= 0) return 0;
        const int rows = std::min(n, 32); // one uint32_t
        uint32_t mask = 0;
        bool cur = in_think;
        for (int m = 0; m < rows; ++m) {
            bool row_in = cur;
            if (toks[m] == think_end_id) row_in = false;       // row m predicts after </think>
            else if (toks[m] == think_start_id) row_in = true; // row m predicts after  thinking
            if (row_in) mask |= (1u << m);
            cur = row_in;
        }
        return mask;
    }

    void advance_committed(const int64_t* toks, int n) {
        if (toks == nullptr) return;
        for (int i = 0; i < n; ++i) {
            if (toks[i] == think_end_id) in_think = false;
            else if (toks[i] == think_start_id) in_think = true;
        }
    }

    void advance_one(int64_t tok) { advance_committed(&tok, 1); }
};

} // namespace hf
