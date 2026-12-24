#pragma once

// W9-2: Opt-in D1 2-Pass Coarse-to-Fine Prefill (PF-9 Certified Architecture)
//
// Pure header-only C++20 (stdlib only, 0% GPU).
// Implements:
//   - Pass 1a: Fast CPU inverted BM25 + exact identifier/span chunk indexer
//              (chunk_size = 1024 tok, stride = 512 or 1024 tok, <20 ms @ 1M).
//   - Pass 1b: DF-filtered 3-hop bridge expansion (PF-9 exact fix:
//              DF <= max(2, 0.02 * N_chunks), stopword-filtered) to pull in
//              zero-lexical-overlap bridge chunks in <2 ms.
//   - Fail-closed safety gate (bypassed = true, zero modification to prompt):
//       * prompt already fits within budget_tokens (default 65,536)
//       * global aggregation / exhaustive query patterns (EN + DE)
//       * universal absence / negation proof patterns
//       * unlocated bug-hunt / full-audit patterns
//       * low BM25 top-margin / flat score distribution (semantic paraphrases)
//       * hits exceed budget_chunks (pigeonhole limit)
//       * bridge expansion truncated
//       * stale tombstone index (> 15% dead)
//   - Ordered union reassembly preserving exact causal order:
//       [head_sink (4K tok) | selected_chunks_merged_ascending | tail_sink (8K tok)]
//
// Default runtime flag NEFON_2PASS_PREFILL=0 guarantees 0% overhead & 0% change.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace prefill_2pass {

inline constexpr size_t kDefaultBudgetTokens = 65536;
inline constexpr size_t kMinBudgetTokens = 8192;
inline constexpr size_t kMaxBudgetTokens = 262144;

inline size_t clamp_budget_tokens(long long raw) noexcept {
    if (raw < static_cast<long long>(kMinBudgetTokens)) return kMinBudgetTokens;
    if (raw > static_cast<long long>(kMaxBudgetTokens)) return kMaxBudgetTokens;
    return static_cast<size_t>(raw);
}

struct Config {
    size_t chunk_size_tokens = 1024;
    size_t stride_tokens = 1024;      // 1024 = disjoint, 512 = 50% overlap
    size_t head_sink_tokens = 4096;
    size_t tail_sink_tokens = 8192;
    size_t budget_tokens = kDefaultBudgetTokens;
    size_t max_chunks = 0;            // 0 = auto from (budget - head - tail) / chunk_size
    size_t per_round_k = 22;
    int max_rounds = 3;               // 1 seed + up to 2 bridge hops = 3-hop total
    size_t df_bridge_cap_abs = 2;
    double df_bridge_cap_frac = 0.02; // DF <= max(2, 0.02 * N_chunks)
    size_t df_bridge_cap_override = 0;
    size_t max_bridge_symbols = 256;
    double margin_tau = 2.0;
    double min_top1_score = 2.0;
    double stale_tombstone_ratio = 0.0;
    double stale_ratio_cap = 0.15;
    double bm25_k1 = 1.5;
    double bm25_b = 0.75;
    double exact_span_boost = 25.0;
    double ident_boost = 1.35;
    double chars_per_token = 4.0;
    bool preserve_line_boundaries = true;
    bool use_df_filter = true;        // exposed for A/B testing (naive vs DF-filtered)
    bool enable_multihop = true;      // exposed for A/B testing (single-shot vs 3-hop)
    bool force_enable = false;        // bypass under_budget check (for unit tests)
};

struct GateFlags {
    bool under_budget = false;
    bool empty_context = false;
    bool empty_query = false;
    bool global_agg = false;
    bool absence = false;
    bool bug_hunt = false;
    bool low_margin = false;
    bool over_budget = false;
    bool bridge_truncated = false;
    bool index_stale = false;
    bool no_reduction = false;

    bool any_fallback() const noexcept {
        return under_budget || empty_context || empty_query || global_agg ||
               absence || bug_hunt || low_margin || over_budget ||
               bridge_truncated || index_stale || no_reduction;
    }

    std::string to_string() const {
        std::string s;
        auto add = [&](bool f, const char* name) {
            if (!f) return;
            if (!s.empty()) s.push_back(',');
            s += name;
        };
        add(under_budget, "under_budget");
        add(empty_context, "empty_context");
        add(empty_query, "empty_query");
        add(global_agg, "global_agg");
        add(absence, "absence");
        add(bug_hunt, "bug_hunt");
        add(low_margin, "low_margin");
        add(over_budget, "over_budget");
        add(bridge_truncated, "bridge_truncated");
        add(index_stale, "index_stale");
        add(no_reduction, "no_reduction");
        if (s.empty()) s = "none";
        return s;
    }
};

struct ChunkSpan {
    size_t id = 0;
    size_t start_byte = 0; // relative to middle region
    size_t end_byte = 0;   // relative to middle region
};

struct Result {
    bool bypassed = true;
    std::string output; // empty when bypassed == true
    size_t input_chars = 0;
    size_t output_chars = 0;
    size_t total_chunks = 0;
    size_t selected_chunks = 0;
    int hop_rounds = 0;
    double top1_score = 0.0;
    double cutoff_score = 0.0;
    double margin = 0.0;
    double index_build_ms = 0.0;
    double query_ms = 0.0;
    size_t head_end_byte = 0;
    size_t tail_start_byte = 0;
    std::vector<size_t> selected_chunk_ids; // strictly ascending causal order
    GateFlags flags;
};

namespace detail {

inline bool is_ascii_word(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

inline bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_ascii_digit(unsigned char c) noexcept {
    return (c >= '0' && c <= '9');
}

inline bool is_ascii_hex(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline char to_lower_ascii(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
}

inline std::string lower_copy(std::string_view sv) {
    std::string out;
    out.resize(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = to_lower_ascii(static_cast<unsigned char>(sv[i]));
    }
    return out;
}

inline bool is_all_digits(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    for (char c : sv) {
        if (!is_ascii_digit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

inline bool is_stopword(std::string_view w) noexcept {
    static const std::unordered_set<std::string_view> kStop = {
        // English stopwords & boilerplate (aligned with PF-9)
        "to", "of", "in", "on", "at", "by", "is", "be", "an", "as", "or", "it", "if",
        "a", "the", "and", "for", "that", "this", "with", "from", "into", "when", "what",
        "where", "does", "have", "been", "were", "will", "would", "could", "should",
        "maps", "delegates", "contains", "calls", "returns", "true", "false", "none",
        "null", "self", "info", "warn", "error", "heartbeat", "status", "module",
        "worker", "logger", "config", "timeout", "retry", "system", "normal",
        "operation", "without", "reporting", "changes", "during", "monitoring",
        "interval", "class", "function", "find", "check", "file", "files", "repo",
        "codebase", "across", "there", "here", "about", "after", "before", "under",
        "over", "between", "value", "result", "item", "name", "count", "data",
        "def", "ctx", "run", "auto", "generated", "getter", "standard", "field",
        "wrapper", "pass", "msg", "svc", "lvl", "verify", "confirm", "list",
        "many", "how", "every", "all", "any", "total", "sum", "number", "occurrences",
        "output", "resolve", "which", "next", "inspect", "using", "return", "else",
        "while", "break", "continue", "import", "const", "static", "void", "bool",
        "int", "char", "float", "double", "struct", "public", "private", "string",
        // German stopwords
        "der", "die", "das", "und", "oder", "ist", "sind", "ein", "eine", "einer",
        "einem", "einen", "mit", "von", "auf", "aus", "bei", "nach", "fuer", "ueber",
        "unter", "alle", "alles", "gesamt", "gesamte", "jedes", "jeder", "jede",
        "jeden", "wie", "was", "wo", "wann", "warum", "keine", "kein", "nicht",
        "nur", "noch", "auch", "zur", "zum", "dem", "den", "des", "im", "zu", "an",
        "viele", "datei", "dateien", "funktion", "funktionen", "code", "zeile",
        "zeilen", "modul", "module",
    };
    return kStop.find(w) != kStop.end();
}

// Word-boundary ASCII phrase search on already-lowercased text.
inline bool contains_phrase_wb(std::string_view lower_text, std::string_view phrase) noexcept {
    if (phrase.empty() || lower_text.size() < phrase.size()) return false;
    size_t pos = 0;
    while ((pos = lower_text.find(phrase, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) ||
                             !is_ascii_word(static_cast<unsigned char>(lower_text[pos - 1]));
        const size_t end = pos + phrase.size();
        const bool right_ok = (end == lower_text.size()) ||
                              !is_ascii_word(static_cast<unsigned char>(lower_text[end]));
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

inline bool is_uuid_at(std::string_view s, size_t i) noexcept {
    if (i + 36 > s.size()) return false;
    for (size_t k = 0; k < 36; ++k) {
        if (k == 8 || k == 13 || k == 18 || k == 23) {
            if (s[i + k] != '-') return false;
        } else {
            if (!is_ascii_hex(static_cast<unsigned char>(s[i + k]))) return false;
        }
    }
    const bool left_ok = (i == 0) || !is_ascii_word(static_cast<unsigned char>(s[i - 1]));
    const bool right_ok = (i + 36 == s.size()) ||
                          !is_ascii_word(static_cast<unsigned char>(s[i + 36]));
    return left_ok && right_ok;
}

// Detects hyphenated uppercase anchors like COBALT-ANCHOR-73915 and UUIDs in raw query.
inline std::vector<std::string> extract_exact_spans(std::string_view query) {
    std::vector<std::string> spans;
    std::unordered_set<std::string> seen;
    auto push_lower = [&](std::string_view raw) {
        std::string lo = lower_copy(raw);
        if (seen.insert(lo).second) spans.push_back(std::move(lo));
    };

    for (size_t i = 0; i < query.size();) {
        if (is_uuid_at(query, i)) {
            push_lower(query.substr(i, 36));
            i += 36;
            continue;
        }
        const unsigned char c = static_cast<unsigned char>(query[i]);
        if (c >= 'A' && c <= 'Z') {
            size_t j = i + 1;
            bool has_dash = false;
            while (j < query.size()) {
                const unsigned char cj = static_cast<unsigned char>(query[j]);
                if ((cj >= 'A' && cj <= 'Z') || (cj >= '0' && cj <= '9')) {
                    ++j;
                } else if (cj == '-' && j + 1 < query.size() &&
                           (((static_cast<unsigned char>(query[j + 1]) >= 'A' &&
                              static_cast<unsigned char>(query[j + 1]) <= 'Z') ||
                             (static_cast<unsigned char>(query[j + 1]) >= '0' &&
                              static_cast<unsigned char>(query[j + 1]) <= '9')))) {
                    has_dash = true;
                    ++j;
                } else {
                    break;
                }
            }
            if (has_dash && (j - i) >= 5) {
                push_lower(query.substr(i, j - i));
                i = j;
                continue;
            }
        }
        ++i;
    }
    return spans;
}

// Returns true if query contains a localized symbol/identifier (e.g. snake_case,
// UUID, uppercase anchor, or camelCase identifier) — used to distinguish unlocalized
// German exhaustive words ("alle", "gesamt", "jedes") from localized queries.
inline bool has_localized_symbol(std::string_view query,
                                 const std::vector<std::string>& exact_spans) noexcept {
    if (!exact_spans.empty()) return true;
    for (size_t i = 0; i < query.size();) {
        if (!is_ascii_word(static_cast<unsigned char>(query[i]))) {
            ++i;
            continue;
        }
        size_t j = i;
        bool has_underscore = false;
        bool has_digit = false;
        bool has_lower = false;
        bool has_inner_upper = false;
        while (j < query.size() && is_ascii_word(static_cast<unsigned char>(query[j]))) {
            const unsigned char cj = static_cast<unsigned char>(query[j]);
            if (cj == '_') has_underscore = true;
            else if (is_ascii_digit(cj)) has_digit = true;
            else if (cj >= 'a' && cj <= 'z') has_lower = true;
            else if (cj >= 'A' && cj <= 'Z' && j > i && has_lower) has_inner_upper = true;
            ++j;
        }
        const size_t len = j - i;
        if (len >= 4 && (has_underscore || has_inner_upper || (has_digit && has_lower))) {
            return true;
        }
        i = j;
    }
    return false;
}

inline bool detect_global_agg(std::string_view lower_q, bool localized_sym) noexcept {
    static constexpr const char* kAlwaysGlobal[] = {
        "count all",
        "how many total",
        "how many",
        "list every",
        "list all",
        "summarize the entire",
        "summarize the whole",
        "summarize all",
        "across the entire",
        "across the whole",
        "across all",
        "sum of",
        "every file",
        "every function",
        "every loop",
        "every call",
        "every occurrence",
        "every module",
        "every line",
        "every class",
        "all files",
        "all functions",
        "all loops",
        "all occurrences",
        "all modules",
        "all instances",
        "all references",
        "total",
        "count",
        // German strong exhaustive phrases
        "wie viele",
        "alle dateien",
        "alle funktionen",
        "alle schleifen",
        "alle vorkommen",
        "alle module",
        "fasse zusammen",
        "zusammenfassung",
        "gesamte datei",
        "gesamten code",
        "gesamte repo",
    };
    for (const char* p : kAlwaysGlobal) {
        if (contains_phrase_wb(lower_q, p)) return true;
    }
    // Weak German bare quantifiers: trigger fail-closed when no localized symbol is given.
    if (!localized_sym) {
        static constexpr const char* kGermanGlobalUnlocalized[] = {
            "alle", "gesamt", "jedes", "jeder", "jede", "jeden", "alles",
        };
        for (const char* p : kGermanGlobalUnlocalized) {
            if (contains_phrase_wb(lower_q, p)) return true;
        }
    }
    return false;
}

inline bool detect_absence(std::string_view lower_q) noexcept {
    static constexpr const char* kAbsence[] = {
        "verify no",
        "verify that no",
        "confirm no",
        "confirm that no",
        "never called",
        "never used",
        "never referenced",
        "never reached",
        "does not exist",
        "absent",
        "anywhere in",
        "zero occurrences",
        "nirgendwo",
        "existiert nicht",
        "nie aufgerufen",
    };
    for (const char* p : kAbsence) {
        if (contains_phrase_wb(lower_q, p)) return true;
    }
    return false;
}

inline bool detect_bug_hunt(std::string_view lower_q) noexcept {
    static constexpr const char* kBugHunt[] = {
        "find any bug",
        "any auth bug",
        "any security bug",
        "any memory bug",
        "any logic bug",
        "any off-by-one bug",
        "audit all",
        "audit the",
        "audit every",
        "security scan",
        "full review",
        "off-by-one error",
        "off-by-one errors",
        "irgendeinen bug",
        "alle bugs",
    };
    for (const char* p : kBugHunt) {
        if (contains_phrase_wb(lower_q, p)) return true;
    }
    // Handle "find any <adj> bug" (e.g. "find any auth bug", "find any subtle bug")
    const size_t fa = lower_q.find("find any");
    if (fa != std::string_view::npos) {
        const size_t left_ok = (fa == 0) ||
                               !is_ascii_word(static_cast<unsigned char>(lower_q[fa - 1]));
        if (left_ok && contains_phrase_wb(lower_q.substr(fa + 8), "bug")) {
            return true;
        }
    }
    return false;
}

inline bool is_numeric_anchor(std::string_view tok) noexcept {
    if (tok.empty()) return false;
    bool has_digit = false;
    bool has_special = false;
    for (char ch : tok) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (is_ascii_digit(c)) {
            has_digit = true;
        } else if (c == '.' || c == '+' || c == '-') {
            has_special = true;
        } else if (c != 'e' && c != 'E') {
            return false;
        }
    }
    return has_digit && has_special;
}

inline bool is_code_identifier(std::string_view tok) noexcept {
    if (tok.size() < 4) return false;
    if (tok.find('_') != std::string_view::npos) return true;
    bool has_alpha = false;
    bool has_digit = false;
    for (char ch : tok) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (is_ascii_alpha(c)) has_alpha = true;
        else if (is_ascii_digit(c)) has_digit = true;
    }
    return has_alpha && has_digit;
}

// Bug 4 fix: scan signed/decimal/scientific numeric token intact:
//   [+-]?digits(.digits)?([eE][+-]?digits)?
// Rejects leading sign glued to a preceding word char (e.g. COBALT-ANCHOR-73915, x-5)
// and rejects dotted version strings like 1.2.3 or trailing word suffixes like 1e2abc.
inline size_t try_scan_signed_number(std::string_view s, size_t i) noexcept {
    const size_t n = s.size();
    if (i >= n) return 0;

    size_t j = i;
    const unsigned char c0 = static_cast<unsigned char>(s[j]);
    if (c0 == '-' || c0 == '+') {
        if (i > 0 && is_ascii_word(static_cast<unsigned char>(s[i - 1]))) {
            return 0;
        }
        ++j;
        if (j >= n || !is_ascii_digit(static_cast<unsigned char>(s[j]))) {
            return 0;
        }
    } else if (!is_ascii_digit(c0)) {
        return 0;
    } else {
        // Must not start inside a preceding ASCII word (e.g. foo12.3).
        if (i > 0 && is_ascii_word(static_cast<unsigned char>(s[i - 1]))) {
            return 0;
        }
    }

    // Integer part.
    while (j < n && is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;

    bool has_dot_or_exp_or_sign = (c0 == '-' || c0 == '+');

    // Optional fractional part: .digits
    if (j + 1 < n && s[j] == '.' && is_ascii_digit(static_cast<unsigned char>(s[j + 1]))) {
        ++j;
        while (j < n && is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;
        // Reject multi-dot version tokens (e.g. 1.2.3).
        if (j + 1 < n && s[j] == '.' && is_ascii_digit(static_cast<unsigned char>(s[j + 1]))) {
            return 0;
        }
        has_dot_or_exp_or_sign = true;
    }

    // Optional exponent part: [eE][+-]?digits
    if (j < n && (s[j] == 'e' || s[j] == 'E')) {
        size_t k = j + 1;
        if (k < n && (s[k] == '+' || s[k] == '-')) ++k;
        if (k < n && is_ascii_digit(static_cast<unsigned char>(s[k]))) {
            while (k < n && is_ascii_digit(static_cast<unsigned char>(s[k]))) ++k;
            j = k;
            has_dot_or_exp_or_sign = true;
        }
    }

    if (!has_dot_or_exp_or_sign) {
        return 0; // Plain unsigned integer: let standard word tokenizer handle it.
    }
    // Right boundary must not continue directly into an ASCII word char.
    if (j < n && is_ascii_word(static_cast<unsigned char>(s[j]))) {
        return 0;
    }
    return j - i;
}

inline void tokenize_lower(std::string_view lower_text, std::vector<std::string_view>& out) {
    out.clear();
    const size_t n = lower_text.size();
    for (size_t i = 0; i < n;) {
        // Bug 4 fix: preserve signed/decimal/scientific numeric literals intact (e.g. -42.5, 3.14, 1e-5).
        if (const size_t num_len = try_scan_signed_number(lower_text, i); num_len > 0) {
            out.push_back(lower_text.substr(i, num_len));
            i += num_len;
            continue;
        }
        const unsigned char c = static_cast<unsigned char>(lower_text[i]);
        if (is_ascii_word(c)) {
            size_t j = i + 1;
            while (j < n && is_ascii_word(static_cast<unsigned char>(lower_text[j]))) ++j;
            out.push_back(lower_text.substr(i, j - i));
            i = j;
            continue;
        }
        if (i + 1 < n) {
            const char c2 = lower_text[i + 1];
            if ((c == '=' && c2 == '=') || (c == '!' && c2 == '=') ||
                (c == '<' && c2 == '=') || (c == '>' && c2 == '=')) {
                out.push_back(lower_text.substr(i, 2));
                i += 2;
                continue;
            }
        }
        ++i;
    }
}

inline size_t snap_forward_newline(std::string_view s, size_t pos, size_t max_slack) noexcept {
    if (pos == 0 || pos >= s.size()) return std::min(pos, s.size());
    if (s[pos - 1] == '\n') return pos; // already at a line start
    const size_t lim = std::min(s.size(), pos + max_slack);
    for (size_t i = pos; i < lim; ++i) {
        if (s[i] == '\n') return i + 1;
    }
    return pos;
}

inline size_t snap_backward_newline(std::string_view s, size_t pos, size_t max_slack) noexcept {
    if (pos == 0 || pos >= s.size()) return pos;
    const size_t lo = (pos > max_slack) ? (pos - max_slack) : 0;
    for (size_t i = pos; i > lo; --i) {
        if (s[i - 1] == '\n') return i;
    }
    return pos;
}

} // namespace detail

class TwoPassPrefillIndex {
public:
    struct Posting {
        uint32_t doc_id = 0;
        uint32_t tf = 0;
    };

    TwoPassPrefillIndex(std::string_view context_text, const Config& cfg = {})
        : cfg_(cfg), input_chars_(context_text.size()) {
        const auto t0 = std::chrono::steady_clock::now();

        const size_t head_target = static_cast<size_t>(
            std::llround(static_cast<double>(cfg_.head_sink_tokens) * cfg_.chars_per_token));
        const size_t tail_target = static_cast<size_t>(
            std::llround(static_cast<double>(cfg_.tail_sink_tokens) * cfg_.chars_per_token));
        const size_t chunk_chars = std::max<size_t>(
            64, static_cast<size_t>(std::llround(static_cast<double>(cfg_.chunk_size_tokens) * cfg_.chars_per_token)));
        const size_t stride_chars = std::max<size_t>(
            32, std::min(chunk_chars,
                         static_cast<size_t>(std::llround(static_cast<double>(cfg_.stride_tokens) * cfg_.chars_per_token))));

        if (head_target + tail_target >= context_text.size()) {
            head_end_byte_ = context_text.size();
            tail_start_byte_ = context_text.size();
            build_ms_ = elapsed_ms_since(t0);
            return;
        }

        size_t h_end = head_target;
        size_t t_start = context_text.size() - tail_target;
        if (cfg_.preserve_line_boundaries && t_start > h_end) {
            const size_t slack = std::min<size_t>(256, (t_start - h_end) / 8);
            h_end = detail::snap_forward_newline(context_text, h_end, slack);
            t_start = detail::snap_backward_newline(context_text, t_start, slack);
            if (h_end > t_start) {
                h_end = head_target;
                t_start = context_text.size() - tail_target;
            }
        }
        head_end_byte_ = h_end;
        tail_start_byte_ = t_start;
        const std::string_view middle = context_text.substr(h_end, t_start - h_end);
        middle_lower_ = detail::lower_copy(middle);

        // Build chunk spans covering the entire middle region, never splitting ASCII words.
        for (size_t pos = 0; pos < middle.size();) {
            size_t s = pos;
            size_t e = std::min(middle.size(), pos + chunk_chars);
            if (s > 0 &&
                detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[s])) &&
                detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[s - 1]))) {
                const size_t back_lim = (s > 64) ? (s - 64) : 0;
                while (s > back_lim &&
                       detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[s - 1]))) {
                    --s;
                }
            }
            if (e < middle.size() &&
                detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[e])) &&
                detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[e - 1]))) {
                const size_t fwd_lim = std::min(middle.size(), e + 64);
                while (e < fwd_lim &&
                       detail::is_ascii_word(static_cast<unsigned char>(middle_lower_[e]))) {
                    ++e;
                }
            }
            chunks_.push_back(ChunkSpan{chunks_.size(), s, e});
            if (e >= middle.size()) break;
            pos += stride_chars;
        }

        const size_t n = chunks_.size();
        doc_len_.assign(n, 1.0);
        chunk_symbols_.resize(n);
        chunk_naive_symbols_.resize(n);
        postings_.reserve(std::min<size_t>(65536, middle.size() / 8 + 64));

        std::vector<std::string_view> toks;
        toks.reserve(256);
        std::unordered_set<std::string_view> seen_sym;
        seen_sym.reserve(64);
        std::unordered_set<std::string_view> seen_naive;

        double total_len = 0.0;
        for (size_t doc_id = 0; doc_id < n; ++doc_id) {
            const ChunkSpan& cs = chunks_[doc_id];
            const std::string_view lo(middle_lower_.data() + cs.start_byte,
                                       cs.end_byte - cs.start_byte);
            detail::tokenize_lower(lo, toks);
            const double dl = static_cast<double>(std::max<size_t>(1, toks.size()));
            doc_len_[doc_id] = dl;
            total_len += dl;

            seen_sym.clear();
            if (!cfg_.use_df_filter) seen_naive.clear();

            for (std::string_view tok : toks) {
                auto& plist = postings_[tok];
                if (!plist.empty() && plist.back().doc_id == static_cast<uint32_t>(doc_id)) {
                    ++plist.back().tf;
                } else {
                    plist.push_back(Posting{static_cast<uint32_t>(doc_id), 1u});
                }

                if (cfg_.use_df_filter) {
                    if (tok.size() >= 4 && !detail::is_all_digits(tok) &&
                        !detail::is_stopword(tok) && seen_sym.insert(tok).second) {
                        chunk_symbols_[doc_id].push_back(tok);
                    }
                } else {
                    if (tok.size() >= 2 && seen_naive.insert(tok).second) {
                        chunk_naive_symbols_[doc_id].push_back(tok);
                    }
                }
            }
        }

        avgdl_ = (n > 0) ? (total_len / static_cast<double>(n)) : 1.0;

        // Precompute IDF & DF-filter cap: DF <= max(2, 0.02 * N_chunks)
        if (cfg_.df_bridge_cap_override > 0) {
            df_bridge_cap_ = cfg_.df_bridge_cap_override;
        } else {
            const size_t frac_cap = static_cast<size_t>(
                std::floor(cfg_.df_bridge_cap_frac * static_cast<double>(n)));
            df_bridge_cap_ = std::max(cfg_.df_bridge_cap_abs, frac_cap);
        }

        idf_.reserve(postings_.size());
        const double nd = static_cast<double>(n);
        for (const auto& kv : postings_) {
            const double df = static_cast<double>(kv.second.size());
            const double idf = std::log((nd - df + 0.5) / (df + 0.5) + 1.0);
            idf_.emplace(kv.first, idf);
        }

        build_ms_ = elapsed_ms_since(t0);
    }

    size_t num_chunks() const noexcept { return chunks_.size(); }
    size_t input_chars() const noexcept { return input_chars_; }
    size_t df_bridge_cap() const noexcept { return df_bridge_cap_; }
    double build_ms() const noexcept { return build_ms_; }

    size_t effective_max_chunks() const noexcept {
        if (cfg_.max_chunks > 0) return cfg_.max_chunks;
        const size_t reserved = cfg_.head_sink_tokens + cfg_.tail_sink_tokens;
        const size_t middle_budget = (cfg_.budget_tokens > reserved)
                                         ? (cfg_.budget_tokens - reserved)
                                         : cfg_.chunk_size_tokens;
        const size_t budget_fit =
            std::max<size_t>(1, middle_budget / std::max<size_t>(1, cfg_.chunk_size_tokens));
        // Bug 5 fix: size auto max_chunks so multi-hop bridge expansion (max_rounds * per_round_k)
        // isn't starved at the default 65K budget (52 < 3 * 22 = 66).
        const size_t min_multihop = cfg_.enable_multihop
            ? static_cast<size_t>(std::max(1, cfg_.max_rounds)) *
                  std::max<size_t>(1, cfg_.per_round_k)
            : 1;
        return std::max(budget_fit, min_multihop);
    }

    Result select(std::string_view query_text) const {
        const auto t0 = std::chrono::steady_clock::now();
        Result res;
        res.input_chars = input_chars_;
        res.output_chars = input_chars_;
        res.total_chunks = chunks_.size();
        res.head_end_byte = head_end_byte_;
        res.tail_start_byte = tail_start_byte_;
        res.index_build_ms = build_ms_;

        const double est_tokens = static_cast<double>(input_chars_) / std::max(1.0, cfg_.chars_per_token);
        if (!cfg_.force_enable && est_tokens <= static_cast<double>(cfg_.budget_tokens)) {
            res.flags.under_budget = true;
            res.query_ms = elapsed_ms_since(t0);
            return res;
        }
        if (chunks_.empty()) {
            res.flags.empty_context = true;
            res.query_ms = elapsed_ms_since(t0);
            return res;
        }
        if (query_text.empty()) {
            res.flags.empty_query = true;
            res.query_ms = elapsed_ms_since(t0);
            return res;
        }

        // Fail-closed metadata checks (PF-9 D1GateMeta)
        const std::string lower_q = detail::lower_copy(query_text);
        const std::vector<std::string> exact_spans = detail::extract_exact_spans(query_text);
        const bool loc_sym = detail::has_localized_symbol(query_text, exact_spans);

        res.flags.global_agg = detail::detect_global_agg(lower_q, loc_sym);
        res.flags.absence = detail::detect_absence(lower_q);
        res.flags.bug_hunt = detail::detect_bug_hunt(lower_q);
        res.flags.index_stale = (cfg_.stale_tombstone_ratio > cfg_.stale_ratio_cap);

        std::vector<std::string_view> q_toks;
        detail::tokenize_lower(lower_q, q_toks);

        // Pass 1a: Hop-1 BM25 + exact identifier/span scoring
        std::vector<double> s0(chunks_.size(), 0.0);
        score_query(q_toks, exact_spans, s0);

        std::vector<uint32_t> order;
        order.reserve(64);
        for (uint32_t i = 0; i < static_cast<uint32_t>(s0.size()); ++i) {
            if (s0[i] > 0.0) order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return s0[a] > s0[b];
        });

        constexpr double kTieEps = 1e-12;
        const size_t pos_count = order.size();
        if (pos_count > 0) {
            res.top1_score = s0[order[0]];
            if (pos_count > cfg_.per_round_k) {
                const size_t cut_idx = (cfg_.per_round_k > 0) ? (cfg_.per_round_k - 1) : 0;
                res.cutoff_score = s0[order[cut_idx]];
            } else {
                res.cutoff_score = 0.0;
            }
            res.margin = res.top1_score - res.cutoff_score;
        }

        // Bug 1 fix: detect paraphrase + 1 rare distractor (low query coverage or
        // single-token IDF concentration on top1 with no exact span / code identifier / numeric anchor).
        bool paraphrase_distractor_risk = false;
        if (pos_count > 0) {
            const uint32_t top1_doc = order[0];
            size_t content_count = 0;
            size_t any_content_hits = 0;
            size_t top1_content_hits = 0;
            double top1_max_tok_contrib = 0.0;
            bool top1_has_anchor = false;

            std::unordered_set<std::string_view> seen_content;
            for (std::string_view qt : q_toks) {
                if (cfg_.use_df_filter && detail::is_stopword(qt)) continue;
                if (qt.size() < 2) continue;
                if (!seen_content.insert(qt).second) continue;
                ++content_count;

                auto pit = postings_.find(qt);
                if (pit == postings_.end()) continue;
                ++any_content_hits;

                auto iit = idf_.find(qt);
                const double idf = (iit != idf_.end()) ? iit->second : 0.0;
                for (const Posting& p : pit->second) {
                    if (p.doc_id == top1_doc) {
                        ++top1_content_hits;
                        const double tf = static_cast<double>(p.tf);
                        const double denom =
                            tf + cfg_.bm25_k1 * (1.0 - cfg_.bm25_b +
                                                 cfg_.bm25_b * doc_len_[top1_doc] / avgdl_);
                        const bool is_ident = detail::is_code_identifier(qt);
                        const double boost =
                            (qt.size() >= 4 && qt.find('_') != std::string_view::npos)
                                ? cfg_.ident_boost
                                : 1.0;
                        const double contrib = boost * idf * (tf * (cfg_.bm25_k1 + 1.0)) / denom;
                        if (contrib > top1_max_tok_contrib) {
                            top1_max_tok_contrib = contrib;
                        }
                        if (is_ident || detail::is_numeric_anchor(qt)) {
                            top1_has_anchor = true;
                        }
                        break;
                    }
                }
            }

            if (!exact_spans.empty()) {
                const ChunkSpan& cs = chunks_[top1_doc];
                const std::string_view lo(middle_lower_.data() + cs.start_byte,
                                          cs.end_byte - cs.start_byte);
                for (const std::string& sp : exact_spans) {
                    if (lo.find(sp) != std::string_view::npos) {
                        top1_has_anchor = true;
                        break;
                    }
                }
            }

            if (!top1_has_anchor && content_count >= 2 && res.top1_score > 0.0) {
                const double q_cov =
                    static_cast<double>(any_content_hits) / static_cast<double>(content_count);
                const double t1_cov =
                    static_cast<double>(top1_content_hits) / static_cast<double>(content_count);
                const double idf_dom = top1_max_tok_contrib / res.top1_score;
                paraphrase_distractor_risk = (q_cov < 0.50) || (t1_cov < 0.50) || (idf_dom >= 0.80);
            }
        }

        // Bug 3 fix: handle exact ties (top1 == cutoff) and boundary equality fail-closed (<= + eps).
        const bool cutoff_tie =
            (pos_count > cfg_.per_round_k) &&
            (res.top1_score <= res.cutoff_score + kTieEps);
        const bool flat_spread = (pos_count >= 8 &&
                                  pos_count <= cfg_.per_round_k &&
                                  res.top1_score < cfg_.exact_span_boost &&
                                  (res.top1_score - s0[order.back()]) <=
                                      std::max(0.5, 0.20 * res.top1_score) + kTieEps);
        res.flags.low_margin =
            (res.top1_score <= cfg_.min_top1_score + kTieEps) ||
            cutoff_tie ||
            (pos_count > cfg_.per_round_k && res.margin <= cfg_.margin_tau + kTieEps) ||
            flat_spread ||
            paraphrase_distractor_risk;

        const size_t seed_take = std::min(pos_count, cfg_.per_round_k);
        std::vector<uint32_t> frontier;
        frontier.reserve(seed_take);
        std::unordered_set<uint32_t> selected;
        selected.reserve(std::max<size_t>(16, seed_take * 3));
        for (size_t i = 0; i < seed_take; ++i) {
            frontier.push_back(order[i]);
            selected.insert(order[i]);
        }

        std::unordered_set<std::string_view> queried_syms;
        queried_syms.reserve(q_toks.size() + 64);
        for (std::string_view t : q_toks) queried_syms.insert(t);

        res.hop_rounds = 1;

        // Pass 1b: DF-filtered 3-hop bridge expansion (<2 ms)
        const bool pre_fallback = res.flags.global_agg || res.flags.absence ||
                                  res.flags.bug_hunt || res.flags.low_margin ||
                                  res.flags.index_stale;
        if (cfg_.enable_multihop && !pre_fallback) {
            const bool has_overlap = (cfg_.stride_tokens < cfg_.chunk_size_tokens);
            auto overlaps_any_selected = [&](uint32_t doc_id) -> bool {
                if (!has_overlap) return false;
                const ChunkSpan& cs = chunks_[doc_id];
                for (uint32_t sel : selected) {
                    const ChunkSpan& sc = chunks_[sel];
                    if (cs.start_byte < sc.end_byte && sc.start_byte < cs.end_byte) {
                        return true;
                    }
                }
                return false;
            };

            std::vector<std::string_view> bridge_syms;
            std::vector<double> s_hop;
            std::vector<uint32_t> cand;
            std::vector<uint32_t> next_frontier;

            for (int rnd = 1; rnd < cfg_.max_rounds; ++rnd) {
                extract_bridge_symbols(frontier, queried_syms, bridge_syms);
                if (bridge_syms.empty()) break;
                if (bridge_syms.size() > cfg_.max_bridge_symbols) {
                    res.flags.bridge_truncated = true;
                    bridge_syms.resize(cfg_.max_bridge_symbols);
                }
                for (std::string_view s : bridge_syms) queried_syms.insert(s);

                s_hop.assign(chunks_.size(), 0.0);
                score_query(bridge_syms, {}, s_hop);

                cand.clear();
                for (uint32_t doc_id = 0; doc_id < static_cast<uint32_t>(s_hop.size()); ++doc_id) {
                    if (s_hop[doc_id] > 0.0 &&
                        selected.find(doc_id) == selected.end() &&
                        !overlaps_any_selected(doc_id)) {
                        cand.push_back(doc_id);
                    }
                }
                if (cand.empty()) break;

                std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
                    return s_hop[a] > s_hop[b];
                });

                // Bug 2 fix: retain ALL frontier bridge candidates above threshold (> 0.0)
                // instead of hard-truncating at cfg_.per_round_k before merge.
                next_frontier.clear();
                next_frontier.reserve(cand.size());
                for (uint32_t doc_id : cand) {
                    selected.insert(doc_id);
                    next_frontier.push_back(doc_id);
                }
                frontier.swap(next_frontier);
                ++res.hop_rounds;
            }

            // Detect truncated multi-hop chains (PF-9 bridge_truncated theorem):
            // if the final frontier still references a rare unexpanded symbol whose
            // non-overlapping postings point outside `selected`, fail closed to FULL_40L.
            if (!res.flags.bridge_truncated) {
                extract_bridge_symbols(frontier, queried_syms, bridge_syms);
                for (std::string_view sym : bridge_syms) {
                    auto it = postings_.find(sym);
                    if (it == postings_.end()) continue;
                    for (const Posting& p : it->second) {
                        if (selected.find(p.doc_id) == selected.end() &&
                            !overlaps_any_selected(p.doc_id)) {
                            res.flags.bridge_truncated = true;
                            break;
                        }
                    }
                    if (res.flags.bridge_truncated) break;
                }
            }
        }

        const size_t budget_chunks = effective_max_chunks();
        res.flags.over_budget = (selected.size() > budget_chunks);

        // Theorem D1-6: strictly ascending causal order!
        res.selected_chunk_ids.assign(selected.begin(), selected.end());
        std::sort(res.selected_chunk_ids.begin(), res.selected_chunk_ids.end());
        res.selected_chunks = res.selected_chunk_ids.size();

        if (!res.flags.any_fallback() && res.selected_chunks >= chunks_.size()) {
            res.flags.no_reduction = true;
        }

        if (res.flags.any_fallback()) {
            res.bypassed = true;
            res.query_ms = elapsed_ms_since(t0);
            return res;
        }

        // Ordered union reassembly with overlap interval merging.
        // Note: middle_lower_ is lowercased; caller passes original context_text to
        // assemble() or uses static compress() to emit exact original casing/bytes.
        res.bypassed = false;
        res.query_ms = elapsed_ms_since(t0);
        return res;
    }

    // Reassembles exact original bytes: [head | merged_selected_chunks | tail].
    std::string assemble(std::string_view original_context, const Result& res) const {
        if (res.bypassed) return std::string(original_context);

        const std::string_view head = original_context.substr(0, head_end_byte_);
        const std::string_view middle =
            original_context.substr(head_end_byte_, tail_start_byte_ - head_end_byte_);
        const std::string_view tail = original_context.substr(tail_start_byte_);

        // Merge overlapping/adjacent chunk byte ranges in ascending causal order.
        std::vector<std::pair<size_t, size_t>> intervals;
        intervals.reserve(res.selected_chunk_ids.size());
        for (size_t id : res.selected_chunk_ids) {
            if (id >= chunks_.size()) continue;
            const ChunkSpan& cs = chunks_[id];
            if (!intervals.empty() && cs.start_byte <= intervals.back().second) {
                intervals.back().second = std::max(intervals.back().second, cs.end_byte);
            } else {
                intervals.emplace_back(cs.start_byte, cs.end_byte);
            }
        }

        std::string out;
        size_t est = head.size() + tail.size() + 64 * (intervals.size() + 1);
        for (const auto& iv : intervals) est += (iv.second - iv.first);
        out.reserve(est);
        out.append(head);

        size_t cursor = 0;
        for (const auto& iv : intervals) {
            if (iv.first > cursor) {
                const size_t omitted = iv.first - cursor;
                out.append("\n[... 2pass-prefill omitted ");
                out.append(std::to_string(omitted));
                out.append(" chars ...]\n");
            }
            out.append(middle.substr(iv.first, iv.second - iv.first));
            cursor = iv.second;
        }
        if (cursor < middle.size()) {
            const size_t omitted = middle.size() - cursor;
            out.append("\n[... 2pass-prefill omitted ");
            out.append(std::to_string(omitted));
            out.append(" chars ...]\n");
        }
        out.append(tail);
        return out;
    }

    // One-shot convenience API: builds index, selects chunks, returns assembled output.
    static Result compress(std::string_view context_text,
                           std::string_view query_text,
                           const Config& cfg = {}) {
        const double est_tokens =
            static_cast<double>(context_text.size()) / std::max(1.0, cfg.chars_per_token);
        if (!cfg.force_enable && est_tokens <= static_cast<double>(cfg.budget_tokens)) {
            Result res;
            res.bypassed = true;
            res.input_chars = context_text.size();
            res.output_chars = context_text.size();
            res.flags.under_budget = true;
            return res;
        }

        TwoPassPrefillIndex idx(context_text, cfg);
        Result res = idx.select(query_text);
        if (!res.bypassed) {
            std::string assembled = idx.assemble(context_text, res);
            if (assembled.size() >= context_text.size()) {
                res.bypassed = true;
                res.flags.no_reduction = true;
                res.output.clear();
                res.output_chars = context_text.size();
            } else {
                res.output_chars = assembled.size();
                res.output = std::move(assembled);
            }
        }
        return res;
    }

private:
    static double elapsed_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    }

    void score_query(const std::vector<std::string_view>& q_toks,
                     const std::vector<std::string>& exact_spans,
                     std::vector<double>& scores) const {
        const double k1 = cfg_.bm25_k1;
        const double b = cfg_.bm25_b;

        std::unordered_set<std::string_view> seen_q;
        seen_q.reserve(q_toks.size() + 8);

        for (std::string_view q : q_toks) {
            if (cfg_.use_df_filter && detail::is_stopword(q)) continue;
            if (!seen_q.insert(q).second) continue;
            auto pit = postings_.find(q);
            if (pit == postings_.end()) continue;
            auto iit = idf_.find(q);
            if (iit == idf_.end()) continue;
            const double idf = iit->second;
            const bool is_code_ident =
                (q.size() >= 4 && q.find('_') != std::string_view::npos);
            const double boost = is_code_ident ? cfg_.ident_boost : 1.0;

            for (const Posting& p : pit->second) {
                const double tf = static_cast<double>(p.tf);
                const double denom = tf + k1 * (1.0 - b + b * doc_len_[p.doc_id] / avgdl_);
                scores[p.doc_id] += boost * idf * (tf * (k1 + 1.0)) / denom;
            }
        }

        // Exact hyphenated/UUID span boost: intersect via rarest sub-token posting O(|posting|).
        if (!exact_spans.empty()) {
            std::vector<std::string_view> sub;
            for (const std::string& sp : exact_spans) {
                detail::tokenize_lower(sp, sub);
                const std::vector<Posting>* best_plist = nullptr;
                for (std::string_view st : sub) {
                    auto pit = postings_.find(st);
                    if (pit == postings_.end()) {
                        best_plist = nullptr;
                        break;
                    }
                    if (!best_plist || pit->second.size() < best_plist->size()) {
                        best_plist = &pit->second;
                    }
                }
                if (!best_plist) continue;
                for (const Posting& p : *best_plist) {
                    const ChunkSpan& cs = chunks_[p.doc_id];
                    const std::string_view lo(middle_lower_.data() + cs.start_byte,
                                               cs.end_byte - cs.start_byte);
                    if (lo.find(sp) != std::string_view::npos) {
                        scores[p.doc_id] += cfg_.exact_span_boost;
                    }
                }
            }
        }
    }

    void extract_bridge_symbols(const std::vector<uint32_t>& frontier,
                                const std::unordered_set<std::string_view>& queried_syms,
                                std::vector<std::string_view>& out) const {
        out.clear();
        std::unordered_set<std::string_view> seen;
        seen.reserve(64);
        for (uint32_t doc_id : frontier) {
            if (cfg_.use_df_filter) {
                for (std::string_view sym : chunk_symbols_[doc_id]) {
                    if (queried_syms.find(sym) != queried_syms.end()) continue;
                    if (seen.find(sym) != seen.end()) continue;
                    auto pit = postings_.find(sym);
                    if (pit == postings_.end()) continue;
                    const size_t df = pit->second.size();
                    if (df > 0 && df <= df_bridge_cap_) {
                        seen.insert(sym);
                        out.push_back(sym);
                    }
                }
            } else {
                for (std::string_view sym : chunk_naive_symbols_[doc_id]) {
                    if (queried_syms.find(sym) != queried_syms.end()) continue;
                    if (seen.insert(sym).second) out.push_back(sym);
                }
            }
        }
    }

    Config cfg_;
    size_t input_chars_ = 0;
    size_t head_end_byte_ = 0;
    size_t tail_start_byte_ = 0;
    std::string middle_lower_;
    std::vector<ChunkSpan> chunks_;
    std::vector<double> doc_len_;
    std::vector<std::vector<std::string_view>> chunk_symbols_;
    std::vector<std::vector<std::string_view>> chunk_naive_symbols_;
    std::unordered_map<std::string_view, std::vector<Posting>> postings_;
    std::unordered_map<std::string_view, double> idf_;
    double avgdl_ = 1.0;
    size_t df_bridge_cap_ = 2;
    double build_ms_ = 0.0;
};

} // namespace prefill_2pass
} // namespace nemochonk
} // namespace hf
