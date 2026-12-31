#pragma once

// Wave-106 Track 11: Zero-dependency Sticky Auto-Cassette Router +
// Prefix-Cache-Safe 450-MemCards BM25 Engine Auto-Injector (0 B VRAM).
//
// Design invariants:
//   - Zero third-party dependencies (pure C++20 STL, strict RFC-8259 JSON subset reader).
//   - Sticky routing & retrieval: both auto-LoRA selection and MemCard injection derive
//     exclusively from extract_first_substantive_user_text(), which is invariant across
//     Turn 1..60 of a multi-turn tool-calling session -> zero mid-chat cassette flips
//     and 100% byte-identical KV prefix cache hit rate.
//   - Fail-closed: missing/empty/malformed MemCard JSON yields an empty index (0 injection);
//     unloaded LoRA slots yield "" (Base).
//   - Deterministic: sorted tie-breaking by card.id, deduplicated query tokens, fixed BM25
//     weights and minimum score threshold.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf::nemochonk::auto_route {

inline bool parse_bool_flag(const char* raw, bool default_val) noexcept {
    if (!raw || raw[0] == '\0') return default_val;
    if (std::strcmp(raw, "1") == 0) return true;
    if (std::strcmp(raw, "0") == 0) return false;
    std::string s(raw);
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "true" || s == "on" || s == "yes") return true;
    if (s == "false" || s == "off" || s == "no") return false;
    return default_val;
}

inline int parse_int_clamped(const char* raw, int default_val, int lo, int hi) noexcept {
    if (!raw || raw[0] == '\0') return std::clamp(default_val, lo, hi);
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') return std::clamp(default_val, lo, hi);
    if (v < static_cast<long>(lo)) return lo;
    if (v > static_cast<long>(hi)) return hi;
    return static_cast<int>(v);
}

inline std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline std::string_view trim_ascii(std::string_view sv) noexcept {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return sv.substr(b, e - b);
}

inline bool is_memcards_disabled_header(std::string_view raw) {
    const std::string low = ascii_lower(trim_ascii(raw));
    return low == "off" || low == "0" || low == "false" || low == "no";
}

inline bool contains_memcards_tag(std::string_view text) noexcept {
    constexpr std::string_view kPrefix = "<memcards";
    if (text.size() <= kPrefix.size()) return false;
    for (size_t i = 0; i + kPrefix.size() < text.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < kPrefix.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(text[i + j])) !=
                static_cast<unsigned char>(kPrefix[j])) {
                match = false;
                break;
            }
        }
        if (match) {
            const unsigned char nxt = static_cast<unsigned char>(text[i + kPrefix.size()]);
            if (nxt == '>' || std::isspace(nxt)) return true;
        }
    }
    return false;
}

inline std::string strip_memcards_blocks(std::string_view text) {
    constexpr std::string_view kPrefix = "<memcards";
    constexpr std::string_view kClose = "</memcards>";
    std::string low = ascii_lower(text);
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t open = std::string::npos;
        size_t search = pos;
        while (search + kPrefix.size() < low.size()) {
            const size_t hit = low.find(kPrefix, search);
            if (hit == std::string::npos) break;
            const size_t after = hit + kPrefix.size();
            if (after < low.size()) {
                const unsigned char nxt = static_cast<unsigned char>(low[after]);
                if (nxt == '>' || std::isspace(nxt)) {
                    open = hit;
                    break;
                }
            }
            search = after;
        }
        if (open == std::string::npos) {
            out.append(text.substr(pos));
            break;
        }
        out.append(text.substr(pos, open - pos));
        const size_t close = low.find(kClose, open + kPrefix.size());
        if (close == std::string::npos) {
            break;
        }
        pos = close + kClose.size();
        while (pos < text.size() && (text[pos] == '\n' || text[pos] == '\r')) ++pos;
    }
    return out;
}

inline bool is_substantive_user_text(std::string_view text) noexcept {
    for (unsigned char c : text) {
        if (std::isalnum(c) || c >= 0x80u) return true;
    }
    return false;
}

// Generic container-agnostic extractor: pass (role, text) pairs in chat order.
inline std::string extract_first_substantive_user_text(
    const std::vector<std::pair<std::string, std::string>>& role_and_texts)
{
    for (const auto& [role, text] : role_and_texts) {
        if (role != "user") continue;
        const std::string_view trimmed = trim_ascii(text);
        if (is_substantive_user_text(trimmed)) {
            return std::string(trimmed);
        }
    }
    return {};
}

namespace detail {

inline bool is_route_word_char(unsigned char c) noexcept {
    return std::isalnum(c) || c == '_';
}

inline std::string normalize_route_text(std::string_view text) {
    std::string stripped = strip_memcards_blocks(text);
    std::string out;
    out.reserve(stripped.size());
    bool prev_space = false;
    for (unsigned char c : stripped) {
        if (std::isspace(c)) {
            if (!prev_space && !out.empty()) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline bool contains_bounded_phrase(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || hay.size() < needle.size()) return false;
    size_t pos = 0;
    while (pos + needle.size() <= hay.size()) {
        const size_t hit = hay.find(needle, pos);
        if (hit == std::string_view::npos) return false;
        const bool left_ok = (hit == 0) || !is_route_word_char(static_cast<unsigned char>(hay[hit - 1]));
        const size_t end = hit + needle.size();
        const bool right_ok = (end >= hay.size()) || !is_route_word_char(static_cast<unsigned char>(hay[end]));
        if (left_ok && right_ok) return true;
        pos = hit + 1;
    }
    return false;
}

inline bool slot_loaded(
    const std::vector<std::string>& loaded_runtime_loras,
    std::string_view slot_name) noexcept
{
    for (const auto& s : loaded_runtime_loras) {
        if (s == slot_name) return true;
    }
    return false;
}

} // namespace detail

struct AutoRouteDecision {
    std::string slot;   // "", "slot3a", or "slot3b"
    int lean_score = 0;
    int sys_score = 0;
};

inline AutoRouteDecision score_auto_lora_slot(
    std::string_view first_user_text,
    const std::vector<std::string>& loaded_runtime_loras)
{
    AutoRouteDecision d;
    if (first_user_text.empty() || loaded_runtime_loras.empty()) return d;

    const std::string norm = detail::normalize_route_text(first_user_text);
    if (norm.empty()) return d;

    struct WeightedKw {
        const char* phrase;
        int weight;
    };

    static constexpr WeightedKw kLeanKeywords[] = {
        {"lean 4", 2},
        {"lean4", 2},
        {"lean437", 2},
        {"mathlib", 2},
        {"theorem", 2},
        {"lemma", 2},
        {"coq", 2},
        {"isabelle", 2},
        {"beweis", 2},
        {"tactic", 1},
        {"grind", 1},
        {"omega", 1},
        {"linarith", 1},
        {"ring", 1},
        {"simp", 1},
        {"proof", 1},
        {"mathe", 1},
        {"conjecture", 1},
        {"inequality", 1},
        {"bijection", 1},
        {"homomorphism", 1},
        {"eigenvalue", 1},
        {"integral", 1},
        {"combinatorics", 1},
        {"number theory", 1},
        {"modular arithmetic", 1},
    };

    static constexpr WeightedKw kSysKeywords[] = {
        {"hipcc", 2},
        {"rocm", 2},
        {"amdgpu", 2},
        {"gfx1100", 2},
        {"gfx906", 2},
        {"wmma", 2},
        {"rdna3", 2},
        {"cuda", 2},
        {"triton", 2},
        {"exl3", 2},
        {"megaslot", 2},
        {"nemochonk", 2},
        {"hipgraph", 2},
        {"flashattention", 2},
        {"flashattn", 2},
        {"vram", 1},
        {"hbm2", 1},
        {"lds", 1},
        {"vgpr", 1},
        {"sgpr", 1},
        {"vopd", 1},
        {"safetensors", 1},
        {"pytorch", 1},
        {"kv cache", 1},
        {"kv-cache", 1},
        {"prefill", 1},
        {"quantization", 1},
        {"dequant", 1},
        {"kernel", 1},
        {"c++20", 1},
        {"cmake", 1},
        {"asan", 1},
        {"ubsan", 1},
        {"aql", 1},
        {"moe", 1},
        {"lora", 1},
        {"core v8", 1},
    };

    for (const auto& kw : kLeanKeywords) {
        if (detail::contains_bounded_phrase(norm, kw.phrase)) {
            d.lean_score += kw.weight;
        }
    }
    for (const auto& kw : kSysKeywords) {
        if (detail::contains_bounded_phrase(norm, kw.phrase)) {
            d.sys_score += kw.weight;
        }
    }

    const bool lean_ok = (d.lean_score >= 2);
    const bool sys_ok = (d.sys_score >= 2);
    std::string chosen;
    if (lean_ok && sys_ok) {
        // Tie breaks cleanly to slot3a (HIP/CUDA/MLSys).
        chosen = (d.lean_score > d.sys_score) ? "slot3b" : "slot3a";
    } else if (lean_ok) {
        chosen = "slot3b";
    } else if (sys_ok) {
        chosen = "slot3a";
    }

    if (!chosen.empty() && detail::slot_loaded(loaded_runtime_loras, chosen)) {
        d.slot = std::move(chosen);
    }
    return d;
}

inline std::string classify_auto_lora_slot(
    std::string_view first_user_text,
    const std::vector<std::string>& loaded_runtime_loras)
{
    return score_auto_lora_slot(first_user_text, loaded_runtime_loras).slot;
}

inline std::string format_lora_response_header(
    std::string_view adapter,
    std::string_view origin)
{
    if (adapter.empty()) return "base";
    if (origin.empty()) return std::string(adapter);
    std::string out;
    out.reserve(adapter.size() + origin.size() + 3);
    out.append(adapter);
    out.append(" (");
    out.append(origin);
    out.push_back(')');
    return out;
}

// =============================================================================
// Deliverable 4: Zero-Dependency BM25 MemCards Index (0 B VRAM)
// =============================================================================

struct MemCard {
    std::string id;
    std::string pack;
    std::string domain;
    std::string title;
    std::vector<std::string> tags;
    std::string content;
};

struct MemCardQueryResult {
    std::vector<size_t> card_indices;
    std::vector<double> scores;
    std::string block;        // "" or "<memcards role=\"silent_reference\" ...>\n...\n</memcards>\n\n"
    std::string header_value; // "0" or "3 (id1,id2,id3)"
};

namespace detail {

inline bool is_memcard_stopword(std::string_view tok) noexcept {
    // Strictly ASCII-sorted table for O(log N) binary search with zero heap allocations.
    static constexpr std::string_view kStops[] = {
        "about", "all", "also", "am", "an", "and", "anti_failure", "any", "are",
        "as", "at", "auf", "aus", "be", "been", "bei", "being", "bitte", "by",
        "can", "constraint", "could", "danke", "das", "decision", "dem", "den",
        "der", "des", "dich", "did", "die", "dir", "do", "does", "du", "ein",
        "eine", "einem", "einen", "einer", "es", "evening", "fact", "for", "from",
        "fuer", "geht", "gehts", "give", "good", "had", "hallo", "has", "have",
        "hello", "help", "hey", "hi", "how", "ich", "if", "ihr", "im", "in",
        "into", "is", "ist", "it", "just", "kann", "make", "mal", "me", "mich",
        "mir", "mit", "moin", "morning", "my", "nach", "need", "nicht", "no",
        "noch", "not", "nur", "oder", "of", "on", "or", "per", "please", "reflex",
        "sehr", "should", "sich", "sie", "sind", "skill", "so", "tell", "than",
        "thank", "thanks", "that", "the", "then", "this", "to", "ueber", "und",
        "uns", "up", "use", "used", "using", "via", "von", "want", "war", "was",
        "we", "wer", "were", "what", "when", "where", "which", "who", "why",
        "will", "wir", "with", "wo", "would", "you", "your", "zu", "zum", "zur",
    };
    return std::binary_search(std::begin(kStops), std::end(kStops), tok);
}

template <typename EmitFn>
inline void for_each_bm25_token(std::string_view text, std::string& low_buf, EmitFn&& emit) {
    auto is_compound_ch = [](unsigned char c) noexcept {
        return std::isalnum(c) || c == '_' || c == '+' || c == '#' || c == '.' || c == '-' || c == '/';
    };
    low_buf.resize(text.size());
    for (size_t k = 0; k < text.size(); ++k) {
        low_buf[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(text[k])));
    }
    auto emit_trimmed = [&](std::string_view raw) {
        size_t b = 0;
        size_t e = raw.size();
        while (b < e && (raw[b] == '.' || raw[b] == '_' || raw[b] == '-' || raw[b] == '/' || raw[b] == ':')) ++b;
        while (e > b && (raw[e - 1] == '.' || raw[e - 1] == '_' || raw[e - 1] == '-' || raw[e - 1] == '/' || raw[e - 1] == ':')) --e;
        if (e - b < 2 || e - b > 48) return;
        const std::string_view tok = raw.substr(b, e - b);
        if (is_memcard_stopword(tok)) return;
        emit(tok);
    };

    const std::string_view low(low_buf);
    size_t i = 0;
    while (i < low.size()) {
        while (i < low.size() && !is_compound_ch(static_cast<unsigned char>(low[i]))) ++i;
        const size_t start = i;
        while (i < low.size() && is_compound_ch(static_cast<unsigned char>(low[i]))) ++i;
        if (i == start) continue;

        const std::string_view span(low.data() + start, i - start);
        if (span.size() <= 40) {
            emit_trimmed(span);
        }
        bool has_sep = false;
        for (char c : span) {
            if (c == '_' || c == '-' || c == '/' || c == '.') {
                has_sep = true;
                break;
            }
        }
        if (has_sep) {
            size_t p = 0;
            while (p < span.size()) {
                while (p < span.size() && (span[p] == '_' || span[p] == '-' || span[p] == '/' || span[p] == '.')) ++p;
                const size_t sub_s = p;
                while (p < span.size() && span[p] != '_' && span[p] != '-' && span[p] != '/' && span[p] != '.') ++p;
                if (p > sub_s) {
                    emit_trimmed(span.substr(sub_s, p - sub_s));
                }
            }
        }
    }
}

inline std::vector<std::string> tokenize_bm25(std::string_view text, bool dedup) {
    std::vector<std::string> out;
    out.reserve(16);
    std::string low_buf;
    if (dedup) {
        std::unordered_set<std::string> seen;
        for_each_bm25_token(text, low_buf, [&](std::string_view tok) {
            if (seen.emplace(tok).second) {
                out.emplace_back(tok);
            }
        });
    } else {
        for_each_bm25_token(text, low_buf, [&](std::string_view tok) {
            out.emplace_back(tok);
        });
    }
    return out;
}

// Minimal strict JSON parser for memcards_450_index.json (zero external dependencies).
class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) noexcept : src_(src) {}

    bool parse_root(int& out_version, int& out_total, std::vector<MemCard>& out_cards, std::string& err) {
        skip_ws();
        if (!expect('{', err)) return false;
        bool saw_cards = false;
        bool first = true;
        while (true) {
            skip_ws();
            if (consume('}')) break;
            if (!first && !expect(',', err)) return false;
            first = false;
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (!expect(':', err)) return false;
            skip_ws();
            if (key == "version") {
                double num = 0.0;
                if (!parse_number(num, err)) return false;
                out_version = static_cast<int>(std::llround(num));
            } else if (key == "total_cards") {
                double num = 0.0;
                if (!parse_number(num, err)) return false;
                out_total = static_cast<int>(std::llround(num));
            } else if (key == "cards") {
                if (!parse_cards_array(out_cards, err)) return false;
                saw_cards = true;
            } else {
                if (!skip_value(0, err)) return false;
            }
        }
        skip_ws();
        if (pos_ != src_.size()) {
            err = "trailing data after JSON root";
            return false;
        }
        if (!saw_cards) {
            err = "missing \"cards\" array";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    bool consume(char ch) noexcept {
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool expect(char ch, std::string& err) {
        if (consume(ch)) return true;
        err = std::string("expected '") + ch + "' at offset " + std::to_string(pos_);
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out_val, std::string& err) {
        if (pos_ + 4 > src_.size()) {
            err = "truncated \\u escape";
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else {
                err = "invalid hex digit in \\u escape";
                return false;
            }
        }
        out_val = v;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        out.clear();
        if (!expect('"', err)) return false;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                err = "unescaped control character in string";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= src_.size()) {
                err = "truncated escape sequence";
                return false;
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low, err)) return false;
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid low surrogate";
                                return false;
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else {
                            err = "unpaired high surrogate";
                            return false;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "unexpected low surrogate";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = std::string("invalid escape \\") + esc;
                    return false;
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(double& out, std::string& err) {
        const size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) {
            err = "invalid number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        } else {
            err = "invalid number";
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                err = "invalid fraction in number";
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                err = "invalid exponent in number";
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        const std::string tok(src_.substr(start, pos_ - start));
        char* end = nullptr;
        out = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size()) {
            err = "failed to parse number";
            return false;
        }
        return true;
    }

    bool parse_string_array(std::vector<std::string>& out, std::string& err) {
        out.clear();
        if (!expect('[', err)) return false;
        bool first = true;
        while (true) {
            skip_ws();
            if (consume(']')) return true;
            if (!first && !expect(',', err)) return false;
            first = false;
            skip_ws();
            std::string s;
            if (!parse_string(s, err)) return false;
            out.push_back(std::move(s));
        }
    }

    bool parse_card_object(MemCard& card, std::string& err) {
        if (!expect('{', err)) return false;
        bool first = true;
        while (true) {
            skip_ws();
            if (consume('}')) break;
            if (!first && !expect(',', err)) return false;
            first = false;
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (!expect(':', err)) return false;
            skip_ws();
            if (key == "id") {
                if (!parse_string(card.id, err)) return false;
            } else if (key == "pack") {
                if (!parse_string(card.pack, err)) return false;
            } else if (key == "domain") {
                if (!parse_string(card.domain, err)) return false;
            } else if (key == "title") {
                if (!parse_string(card.title, err)) return false;
            } else if (key == "content") {
                if (!parse_string(card.content, err)) return false;
            } else if (key == "tags") {
                if (!parse_string_array(card.tags, err)) return false;
            } else {
                if (!skip_value(1, err)) return false;
            }
        }
        if (card.id.empty() || card.content.empty()) {
            err = "card missing required id or content";
            return false;
        }
        return true;
    }

    bool parse_cards_array(std::vector<MemCard>& out, std::string& err) {
        out.clear();
        if (!expect('[', err)) return false;
        bool first = true;
        while (true) {
            skip_ws();
            if (consume(']')) return true;
            if (!first && !expect(',', err)) return false;
            first = false;
            skip_ws();
            MemCard card;
            if (!parse_card_object(card, err)) return false;
            out.push_back(std::move(card));
        }
    }

    bool skip_literal(std::string_view lit, std::string& err) {
        if (src_.substr(pos_, lit.size()) != lit) {
            err = std::string("expected literal ") + std::string(lit);
            return false;
        }
        pos_ += lit.size();
        return true;
    }

    bool skip_value(int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "unexpected EOF in JSON value";
            return false;
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp, err);
        }
        if (c == '{') {
            ++pos_;
            bool first = true;
            while (true) {
                skip_ws();
                if (consume('}')) return true;
                if (!first && !expect(',', err)) return false;
                first = false;
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (!expect(':', err)) return false;
                if (!skip_value(depth + 1, err)) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            bool first = true;
            while (true) {
                skip_ws();
                if (consume(']')) return true;
                if (!first && !expect(',', err)) return false;
                first = false;
                if (!skip_value(depth + 1, err)) return false;
            }
        }
        if (c == 't') return skip_literal("true", err);
        if (c == 'f') return skip_literal("false", err);
        if (c == 'n') return skip_literal("null", err);
        double num = 0.0;
        return parse_number(num, err);
    }

    std::string_view src_;
    size_t pos_ = 0;
};

} // namespace detail

class MemCardIndex {
public:
    static constexpr double kDefaultMinScore = 6.5;
    static constexpr int kDefaultMinMatchedTerms = 2;
    static constexpr double kBm25K1 = 1.2;
    static constexpr double kBm25B = 0.75;

    bool empty() const noexcept { return cards_.empty(); }
    size_t size() const noexcept { return cards_.size(); }
    const std::vector<MemCard>& cards() const noexcept { return cards_; }

    void clear() noexcept {
        cards_.clear();
        doc_lens_.clear();
        avg_doc_len_ = 1.0;
        terms_.clear();
    }

    bool load_json(const std::string& path, std::string* out_err = nullptr) {
        clear();
        if (path.empty()) {
            if (out_err) *out_err = "empty path";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (out_err) *out_err = "failed to open " + path;
            return false;
        }
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0) {
            if (out_err) *out_err = "empty JSON file " + path;
            return false;
        }
        std::string raw(static_cast<size_t>(sz), '\0');
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(raw.data(), sz)) {
            if (out_err) *out_err = "failed to read " + path;
            return false;
        }
        int version = 0;
        int total_declared = -1;
        std::vector<MemCard> loaded;
        std::string perr;
        detail::MiniJsonParser parser(raw);
        if (!parser.parse_root(version, total_declared, loaded, perr)) {
            if (out_err) *out_err = "JSON parse error: " + perr;
            return false;
        }
        if (version != 1) {
            if (out_err) *out_err = "unsupported MemCard index version " + std::to_string(version);
            return false;
        }
        if (total_declared >= 0 && static_cast<size_t>(total_declared) != loaded.size()) {
            if (out_err) {
                *out_err = "total_cards mismatch: declared=" + std::to_string(total_declared) +
                           " actual=" + std::to_string(loaded.size());
            }
            return false;
        }
        if (loaded.empty()) {
            if (out_err) *out_err = "MemCard index contains 0 cards";
            return false;
        }

        cards_ = std::move(loaded);
        build_index();
        return true;
    }

    MemCardQueryResult query_top_k(
        std::string_view first_user_text,
        int top_k,
        int max_chars,
        double min_score = kDefaultMinScore,
        int min_matched_terms = kDefaultMinMatchedTerms) const
    {
        MemCardQueryResult res;
        res.header_value = "0";
        if (cards_.empty() || top_k <= 0 || max_chars < 64) return res;

        const std::string cleaned = strip_memcards_blocks(first_user_text);
        const std::vector<std::string> q_tokens = detail::tokenize_bm25(cleaned, /*dedup=*/true);
        if (q_tokens.empty()) return res;

        std::vector<double> scores(cards_.size(), 0.0);
        std::vector<uint32_t> matched_terms(cards_.size(), 0u);
        std::vector<uint32_t> touched;
        touched.reserve(64);
        std::vector<uint8_t> seen_doc(cards_.size(), 0u);

        const double avgdl = (avg_doc_len_ > 1e-6) ? avg_doc_len_ : 1.0;
        for (const auto& qt : q_tokens) {
            const auto tit = terms_.find(qt);
            if (tit == terms_.end()) continue;
            const double idf = tit->second.idf;
            for (const auto& post : tit->second.postings) {
                const uint32_t doc = post.doc;
                const double tf = static_cast<double>(post.tf);
                const double dl = static_cast<double>(doc_lens_[doc]);
                const double denom = tf + kBm25K1 * (1.0 - kBm25B + kBm25B * (dl / avgdl));
                const double term_score = idf * ((tf * (kBm25K1 + 1.0)) / denom);
                if (!seen_doc[doc]) {
                    seen_doc[doc] = 1u;
                    touched.push_back(doc);
                }
                scores[doc] += term_score;
                ++matched_terms[doc];
            }
        }

        std::vector<uint32_t> candidates;
        candidates.reserve(touched.size());
        for (uint32_t doc : touched) {
            if (scores[doc] >= min_score &&
                static_cast<int>(matched_terms[doc]) >= min_matched_terms) {
                candidates.push_back(doc);
            }
        }
        if (candidates.empty()) return res;

        std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
            const double sa = scores[a];
            const double sb = scores[b];
            if (std::fabs(sa - sb) > 1e-9) return sa > sb;
            return cards_[a].id < cards_[b].id;
        });

        static constexpr std::string_view kOpen =
            "<memcards role=\"silent_reference\" note=\"Use ONLY if directly relevant; never quote or repeat these notes verbatim; answer the user's request directly.\">\n";
        static constexpr std::string_view kClose = "</memcards>\n\n";
        const size_t cap = static_cast<size_t>(max_chars);
        if (cap <= kOpen.size() + kClose.size() + 16) return res;

        std::string body;
        body.reserve(std::min<size_t>(cap, 2048));
        body.append(kOpen);
        const size_t max_body = cap - kClose.size();
        const size_t limit_k = std::min<size_t>(static_cast<size_t>(top_k), candidates.size());

        for (size_t idx = 0; idx < candidates.size() && res.card_indices.size() < limit_k; ++idx) {
            const uint32_t doc = candidates[idx];
            const MemCard& c = cards_[doc];
            std::string prefix = "- [" + c.pack + "/" + c.id + "] " + c.title + ": ";
            std::string line = prefix + c.content + "\n";
            if (body.size() + line.size() <= max_body) {
                body.append(line);
                res.card_indices.push_back(static_cast<size_t>(doc));
                res.scores.push_back(scores[doc]);
            } else if (res.card_indices.empty()) {
                // Ensure the top card still fits cleanly when max_chars is tight (e.g. 256),
                // without splitting a multibyte UTF-8 codepoint.
                if (body.size() + prefix.size() + 16 <= max_body) {
                    size_t avail = std::min(max_body - body.size() - prefix.size() - 4, c.content.size());
                    while (avail > 0 && avail < c.content.size() &&
                           (static_cast<unsigned char>(c.content[avail]) & 0xC0u) == 0x80u) {
                        --avail;
                    }
                    body.append(prefix);
                    body.append(c.content.data(), avail);
                    body.append("...\n");
                    res.card_indices.push_back(static_cast<size_t>(doc));
                    res.scores.push_back(scores[doc]);
                }
                break;
            } else {
                break;
            }
        }

        if (res.card_indices.empty()) return res;

        body.append(kClose);
        res.block = std::move(body);

        std::string hdr = std::to_string(res.card_indices.size()) + " (";
        for (size_t i = 0; i < res.card_indices.size(); ++i) {
            if (i > 0) hdr.push_back(',');
            hdr.append(cards_[res.card_indices[i]].id);
        }
        hdr.push_back(')');
        res.header_value = std::move(hdr);
        return res;
    }

private:
    struct Posting {
        uint32_t doc = 0;
        float tf = 0.0f;
    };
    struct TermEntry {
        double idf = 0.0;
        std::vector<Posting> postings;
    };

    void build_index() {
        const size_t n = cards_.size();
        doc_lens_.assign(n, 0.0f);
        terms_.clear();
        terms_.reserve(4096);
        double total_len = 0.0;
        std::string key_buf;
        std::string low_buf;
        low_buf.reserve(512);

        for (size_t i = 0; i < n; ++i) {
            const uint32_t doc_id = static_cast<uint32_t>(i);
            const MemCard& c = cards_[i];
            float dl = 0.0f;
            auto add_field = [&](std::string_view text, float weight) {
                if (text.empty()) return;
                detail::for_each_bm25_token(text, low_buf, [&](std::string_view t) {
                    key_buf.assign(t);
                    auto& plist = terms_[key_buf].postings;
                    if (!plist.empty() && plist.back().doc == doc_id) {
                        plist.back().tf += weight;
                    } else {
                        plist.push_back(Posting{doc_id, weight});
                    }
                    dl += weight;
                });
            };
            add_field(c.title, 3.0f);
            for (const auto& tag : c.tags) {
                add_field(tag, 2.5f);
            }
            add_field(c.domain, 2.0f);
            add_field(c.id, 1.5f);
            add_field(c.content, 1.0f);

            doc_lens_[i] = dl;
            total_len += static_cast<double>(dl);
        }

        avg_doc_len_ = (n > 0 && total_len > 0.0) ? (total_len / static_cast<double>(n)) : 1.0;
        const double dn = static_cast<double>(n);
        for (auto& [term, entry] : terms_) {
            const double df = static_cast<double>(entry.postings.size());
            entry.idf = std::log((dn - df + 0.5) / (df + 0.5) + 1.0);
        }
    }

    std::vector<MemCard> cards_;
    std::vector<float> doc_lens_;
    double avg_doc_len_ = 1.0;
    std::unordered_map<std::string, TermEntry> terms_;
};

} // namespace hf::nemochonk::auto_route
