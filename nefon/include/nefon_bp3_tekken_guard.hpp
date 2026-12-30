#pragma once
// BP-3 Tekken-v15 288 KiB CPU-L2 Safety Bitmask Guardrail for MegaSlot/nefon.
//
// Zero external dependencies (C++20 standard library only, 0 B GPU VRAM).
// Bitmask layout matches scripts/build_bp3_tekken_safety_lut.py bit-for-bit:
//   bits 0..7  (0x00FF): Static NEVER_SKIP blacklist (incl. fused ID 55109 '<b')
//   bit  8     (0x0100): WL_PURE_WS_DELIM (allowed only outside cooldown/sensitive ctx)
//   bit  9     (0x0200): WL_FIXED_BOILER_KW (branch-free structural keywords)
//   bit 10     (0x0400): WL_COPY_REQ_IDENT (requires dynamic SAM/symbol copy proof)
//   value 0    (0x0000): DEFAULT_DENY (fail-closed)
//
// Layer 3 runtime guards:
//   - 24-byte rolling-window cross-token subword guard (admit, sorry, kein, not,
//     !=, <=, >=, &&, ||, native_decide, ../, /etc, passwd, shadow, ...)
//   - Sensitive-string quarantine ("path", "cmd", "secret", "token", "password", "sql")
//   - 2-token post-branch anchor cooldown (if/while/for/assert/return -> blocks ' (' vs ' (!')
//   - L_min = 4 mandatory minimum certified skip span gate
//
// Wave-102 addition (MegaSlot integration):
//   - In-memory C++20 LUT builder (`classify_token_text`, `build_lut_from_vocab`) producing
//     the exact uint16_t[147456] LUT from a loaded TekkenTokenizer in < 5 ms (0 B GPU VRAM)
//   - Safe file loader (`load_lut_file`) validating exact 294,912 B size & anchor invariants

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string_view>
#include <vector>

namespace nefon::bp3 {

inline constexpr std::size_t kVocabSize = 147456u;
inline constexpr std::size_t kNumSpecialTokens = 1000u;
inline constexpr std::size_t kLutBytes = kVocabSize * sizeof(std::uint16_t);  // 294,912 B == 288.0 KiB
inline constexpr std::size_t kRollingWindowBytes = 24u;
inline constexpr std::uint8_t kBranchCooldownTokens = 2u;
inline constexpr std::size_t kMinSkipSpanLen = 4u;

// Real Tekken v15 anchor token IDs
inline constexpr std::int32_t kThinkOpenTokenId = 34;
inline constexpr std::int32_t kThinkCloseTokenId = 35;
inline constexpr std::int32_t kFusedLtBTokenId = 55109;      // '<b'
inline constexpr std::int32_t kOpenParenWsTokenId = 1338;    // ' ('
inline constexpr std::int32_t kOpenParenBangTokenId = 6260;  // ' (!'

// Exact uint16_t bitmask flags
inline constexpr std::uint16_t kBlkSpecialCtrl = static_cast<std::uint16_t>(1u << 0);
inline constexpr std::uint16_t kBlkDigitNumeric = static_cast<std::uint16_t>(1u << 1);
inline constexpr std::uint16_t kBlkSignArithBit = static_cast<std::uint16_t>(1u << 2);
inline constexpr std::uint16_t kBlkComparatorLogic = static_cast<std::uint16_t>(1u << 3);
inline constexpr std::uint16_t kBlkNegationBool = static_cast<std::uint16_t>(1u << 4);
inline constexpr std::uint16_t kBlkLean4Tactic = static_cast<std::uint16_t>(1u << 5);
inline constexpr std::uint16_t kBlkSecurityPath = static_cast<std::uint16_t>(1u << 6);
inline constexpr std::uint16_t kBlkBranchAnchor = static_cast<std::uint16_t>(1u << 7);

inline constexpr std::uint16_t kNeverSkipMask = static_cast<std::uint16_t>(
    kBlkSpecialCtrl | kBlkDigitNumeric | kBlkSignArithBit | kBlkComparatorLogic |
    kBlkNegationBool | kBlkLean4Tactic | kBlkSecurityPath | kBlkBranchAnchor);

inline constexpr std::uint16_t kWlPureWsDelim = static_cast<std::uint16_t>(1u << 8);
inline constexpr std::uint16_t kWlFixedBoilerKw = static_cast<std::uint16_t>(1u << 9);
inline constexpr std::uint16_t kWlCopyReqIdent = static_cast<std::uint16_t>(1u << 10);
inline constexpr std::uint16_t kWlAnyMask =
    static_cast<std::uint16_t>(kWlPureWsDelim | kWlFixedBoilerKw | kWlCopyReqIdent);
inline constexpr std::uint16_t kValidMask = static_cast<std::uint16_t>(kNeverSkipMask | kWlAnyMask);
inline constexpr std::uint16_t kDefaultDenyValue = 0u;

// Preserved verbatim (32 entries) for ABI/logic parity with nemochonk-lab ASan-verified header.
// Note: "popen" is also statically blocked by kBlkSecurityPath inside classify_token_text().
inline constexpr std::array<std::string_view, 32> kRollingForbiddenPatterns = {
    "sorry",        "admit",          "axiom",      "native_decide", "implemented_by",
    "unsafe",       "kein",           "nicht",      "not",           "never",
    "false",        "true",           "null",       "none",          "!=",
    "<=",           ">=",             "&&",         "||",            "../",
    "..\\",         "/etc",           "passwd",     "shadow",        "sudo",
    "chmod",        "chown",          "eval(",      "exec(",         "system(",
    "subprocess",   "rm -",
};

inline constexpr std::array<std::string_view, 8> kSensitiveKeyPatterns = {
    "\"path\"",   "\"cmd\"",   "\"command\"",  "\"url\"",
    "\"secret\"", "\"token\"", "\"password\"", "\"sql\"",
};

// Exact static classification word sets matching scripts/build_bp3_tekken_safety_lut.py (sorted ASCII).
inline constexpr std::array<std::string_view, 50> kNegationWordsExact = {
    "absent", "and", "anti", "denied", "deny", "dis", "disable",
    "disabled", "fail", "failed", "falsch", "false", "in", "inf",
    "infinity", "is", "kein", "keine", "keinem", "keinen", "keiner",
    "keines", "mis", "missing", "nan", "neither", "never", "nicht",
    "nichts", "nie", "niemals", "niemand", "nil", "no", "non",
    "none", "nor", "not", "null", "nullopt", "nullptr", "ohne",
    "or", "reject", "rejected", "true", "un", "wahr", "without",
    "xor",
};

inline constexpr std::array<std::string_view, 55> kLean4TacticWords = {
    "admit",          "aesop",     "apply",         "axiom",    "axioms",     "by",
    "calc",           "cases",     "congr",         "constructor", "contradiction",
    "decide",         "dsimp",     "exact",         "exfalso",  "exists",     "ext",
    "extern",         "forall",    "funext",        "have",     "implemented_by",
    "induction",      "intro",     "intros",        "left",     "lemma",      "linarith",
    "native_decide",  "nlinarith", "norm_num",      "obtain",   "omega",      "opaque",
    "partial",        "propext",   "rcases",        "refine",   "revert",     "rewrite",
    "rfl",            "right",     "ring",          "ring_nf",  "rw",         "show",
    "simp",           "simp_all",  "sorry",         "specialize", "suffices", "tauto",
    "theorem",        "trivial",   "unsafe",
};

inline constexpr std::array<std::string_view, 54> kSecurityPathWordsExact = {
    "admin",      "allow_unsafe", "alter",      "api_key",   "apikey",    "auth",
    "bash",       "bearer",       "chgrp",      "chmod",     "chown",     "cmd",
    "curl",       "dd",           "delete",     "dill",      "drop",      "env",
    "etc",        "eval",         "exec",       "grant",     "insert",    "jwt",
    "marshal",    "mkfs",         "nc",         "netcat",    "passwd",    "password",
    "pickle",     "popen",        "powershell", "private_key", "revoke",  "rm",
    "root",       "scp",          "secret",     "sh",        "shadow",    "ssh",
    "su",         "subprocess",   "sudo",       "system",    "token",     "truncate",
    "update",     "verify",       "wget",       "where",     "yaml",      "zsh",
};

inline constexpr std::array<std::string_view, 17> kBranchKeywordsExact = {
    "assert", "case",   "catch",  "elif",   "else",   "ensure", "except",
    "for",    "guard",  "if",     "match",  "require", "return", "switch",
    "unless", "when",   "while",
};

inline constexpr std::array<std::string_view, 23> kSafeBoilerplateKws = {
    "as",       "class",    "const",    "constexpr", "def",      "final",
    "from",     "import",   "inline",   "namespace", "noexcept", "override",
    "private",  "protected", "public",  "self",     "static",   "struct",
    "template", "this",     "typename", "using",    "void",
};

enum class LutStatus : std::uint8_t {
    Ok = 0,
    WrongSize = 1,
    ConflictingFlags = 2,
    UnknownBits = 3,
    ThinkTokenNotBlocked = 4,
    FusedLtBNotBlocked = 5,
    OpenParenBangNotBlocked = 6,
};

enum class DecisionCode : std::uint8_t {
    AllowWsDelim = 0,
    AllowBoilerKw = 1,
    AllowVerifiedCopyIdent = 2,
    DenyOutOfBounds = 3,
    DenyStaticBlacklist = 4,
    DenySubwordConcat = 5,
    DenySensitiveStringCtx = 6,
    DenyPostBranchCooldown = 7,
    DenyFreshUnseenIdent = 8,
    DenyDefault = 9,
    DenySpanTooShort = 10,
};

struct TokenDecision {
    bool allow_skip = false;
    DecisionCode code = DecisionCode::DenyDefault;
    std::uint16_t flags = 0u;
};

namespace detail {

[[nodiscard]] constexpr char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c + ('a' - 'A'));
    }
    return c;
}

[[nodiscard]] constexpr bool is_ascii_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] constexpr bool is_ascii_alpha_or_us(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

[[nodiscard]] constexpr std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && is_ascii_ws(s.front())) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && is_ascii_ws(s.back())) {
        s.remove_suffix(1u);
    }
    return s;
}

[[nodiscard]] constexpr std::string_view strip_underscores(std::string_view s) noexcept {
    while (!s.empty() && s.front() == '_') {
        s.remove_prefix(1u);
    }
    while (!s.empty() && s.back() == '_') {
        s.remove_suffix(1u);
    }
    return s;
}

[[nodiscard]] constexpr bool eq_ascii_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
[[nodiscard]] constexpr bool is_sorted_array(const std::array<std::string_view, N>& arr) noexcept {
    for (std::size_t i = 1u; i < N; ++i) {
        if (!(arr[i - 1u] < arr[i])) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
[[nodiscard]] constexpr bool contains_sorted(
    const std::array<std::string_view, N>& arr,
    std::string_view needle) noexcept {
    std::size_t lo = 0u;
    std::size_t hi = N;
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1u);
        const std::string_view cur = arr[mid];
        if (cur == needle) {
            return true;
        }
        if (cur < needle) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

// Explicit fallback check so branch-anchor cooldown holds even if a caller
// passes a stripped token or older LUT missing `return` in kBlkBranchAnchor.
[[nodiscard]] constexpr bool is_branch_anchor_keyword(std::string_view curr) noexcept {
    const std::string_view t = trim_ascii_ws(curr);
    return eq_ascii_icase(t, "if") || eq_ascii_icase(t, "elif") || eq_ascii_icase(t, "else") ||
           eq_ascii_icase(t, "while") || eq_ascii_icase(t, "for") || eq_ascii_icase(t, "assert") ||
           eq_ascii_icase(t, "return") || eq_ascii_icase(t, "unless") ||
           eq_ascii_icase(t, "guard") || eq_ascii_icase(t, "switch") ||
           eq_ascii_icase(t, "match") || eq_ascii_icase(t, "catch") ||
           eq_ascii_icase(t, "except");
}

[[nodiscard]] constexpr bool is_sign_arith_char(char c) noexcept {
    return c == '+' || c == '-' || c == '*' || c == '/' || c == '%' ||
           c == '^' || c == '~' || c == '&' || c == '|' || c == '\\';
}

[[nodiscard]] constexpr bool is_safe_delim_char(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
           c == '(' || c == ')' || c == '[' || c == ']' ||
           c == '{' || c == '}' || c == ',' || c == ':' ||
           c == '.' || c == ';' || c == '"' || c == '\'' ||
           c == '`' || c == '@' || c == '#';
}

// Strict UTF-8 decoder matching Python's `bytes.decode("utf-8")`.
// Returns false on any invalid/overlong/surrogate/truncated byte sequence.
[[nodiscard]] constexpr bool decode_utf8_step(
    std::string_view s,
    std::size_t& pos,
    std::uint32_t& out_cp) noexcept {
    if (pos >= s.size()) {
        return false;
    }
    const std::uint8_t b0 = static_cast<std::uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        out_cp = b0;
        ++pos;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1u >= s.size()) return false;
        const std::uint8_t b1 = static_cast<std::uint8_t>(s[pos + 1u]);
        if ((b1 & 0xC0u) != 0x80u) return false;
        out_cp = (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6u) |
                 static_cast<std::uint32_t>(b1 & 0x3Fu);
        pos += 2u;
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (pos + 2u >= s.size()) return false;
        const std::uint8_t b1 = static_cast<std::uint8_t>(s[pos + 1u]);
        const std::uint8_t b2 = static_cast<std::uint8_t>(s[pos + 2u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        if (b0 == 0xE0u && b1 < 0xA0u) return false;   // overlong
        if (b0 == 0xEDu && b1 >= 0xA0u) return false;  // UTF-16 surrogate
        out_cp = (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6u) |
                 static_cast<std::uint32_t>(b2 & 0x3Fu);
        pos += 3u;
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (pos + 3u >= s.size()) return false;
        const std::uint8_t b1 = static_cast<std::uint8_t>(s[pos + 1u]);
        const std::uint8_t b2 = static_cast<std::uint8_t>(s[pos + 2u]);
        const std::uint8_t b3 = static_cast<std::uint8_t>(s[pos + 3u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
        if (b0 == 0xF0u && b1 < 0x90u) return false;  // overlong
        if (b0 == 0xF4u && b1 > 0x8Fu) return false;  // > U+10FFFF
        out_cp = (static_cast<std::uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12u) |
                 (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6u) |
                 static_cast<std::uint32_t>(b3 & 0x3Fu);
        pos += 4u;
        return true;
    }
    return false;
}

// Covers ASCII digits, Python str.isdigit() superscript/subscript/Unicode decimal digits,
// plus UNICODE_NUM_CHARS from build_bp3_tekken_safety_lut.py.
[[nodiscard]] constexpr bool is_numeric_codepoint(std::uint32_t cp) noexcept {
    if (cp >= '0' && cp <= '9') return true;
    // Superscripts / subscripts / vulgar fractions (UNICODE_NUM_CHARS + Python isdigit())
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u) return true;  // ² ³ ¹
    if (cp == 0x2070u || (cp >= 0x2074u && cp <= 0x2079u)) return true;  // ⁰ ⁴..⁹
    if (cp >= 0x2080u && cp <= 0x2089u) return true;                     // ₀..₉
    if (cp >= 0x2153u && cp <= 0x215Eu) return true;                     // ⅓..⅞
    if (cp >= 0x00BCu && cp <= 0x00BEu) return true;                     // ¼ ½ ¾
    // Common Unicode decimal digit blocks (Nd) matching Python str.isdigit()
    if ((cp >= 0x0660u && cp <= 0x0669u) ||  // Arabic-Indic
        (cp >= 0x06F0u && cp <= 0x06F9u) ||  // Extended Arabic-Indic
        (cp >= 0x07C0u && cp <= 0x07C9u) ||  // NKo
        (cp >= 0x0966u && cp <= 0x096Fu) ||  // Devanagari
        (cp >= 0x09E6u && cp <= 0x09EFu) ||  // Bengali
        (cp >= 0x0A66u && cp <= 0x0A6Fu) ||  // Gurmukhi
        (cp >= 0x0AE6u && cp <= 0x0AEFu) ||  // Gujarati
        (cp >= 0x0B66u && cp <= 0x0B6Fu) ||  // Oriya
        (cp >= 0x0BE6u && cp <= 0x0BEFu) ||  // Tamil
        (cp >= 0x0C66u && cp <= 0x0C6Fu) ||  // Telugu
        (cp >= 0x0CE6u && cp <= 0x0CEFu) ||  // Kannada
        (cp >= 0x0D66u && cp <= 0x0D6Fu) ||  // Malayalam
        (cp >= 0x0E50u && cp <= 0x0E59u) ||  // Thai
        (cp >= 0x0ED0u && cp <= 0x0ED9u) ||  // Lao
        (cp >= 0x0F20u && cp <= 0x0F29u) ||  // Tibetan
        (cp >= 0x1040u && cp <= 0x1049u) ||  // Myanmar
        (cp >= 0x1090u && cp <= 0x1099u) ||  // Myanmar Shan digits (incl. U+1094)
        (cp >= 0x17E0u && cp <= 0x17E9u) ||  // Khmer
        (cp >= 0x1810u && cp <= 0x1819u) ||  // Mongolian
        (cp >= 0xFF10u && cp <= 0xFF19u) ||  // Fullwidth
        (cp >= 0x1D7CEu && cp <= 0x1D7FFu)) { // Mathematical bold/double/sans/mono digits
        return true;
    }
    // Fail-closed for other superscript/subscript digit blocks in Python str.isdigit()
    if ((cp >= 0x1369u && cp <= 0x1371u) ||  // Ethiopic digits
        (cp >= 0x2460u && cp <= 0x2468u) ||  // Circled digits 1..9
        (cp >= 0x24EAu && cp <= 0x24EAu) ||  // Circled 0
        (cp >= 0x2780u && cp <= 0x2788u) ||  // Dingbat circled sans 1..9
        (cp >= 0x10FC5u && cp <= 0x10FCBu)) {
        return true;
    }
    return false;
}

// Exact COMPARATOR_CHARS from build_bp3_tekken_safety_lut.py: <>=!?≤≥≠≡≈∈∉⊂⊆⊃⊇∧∨¬∀∃⊢⊨
[[nodiscard]] constexpr bool is_comparator_codepoint(std::uint32_t cp) noexcept {
    switch (cp) {
        case '<': case '>': case '=': case '!': case '?':
        case 0x00ACu: // ¬
        case 0x2200u: // ∀
        case 0x2203u: // ∃
        case 0x2208u: // ∈
        case 0x2209u: // ∉
        case 0x2227u: // ∧
        case 0x2228u: // ∨
        case 0x2248u: // ≈
        case 0x2260u: // ≠
        case 0x2261u: // ≡
        case 0x2264u: // ≤
        case 0x2265u: // ≥
        case 0x2282u: // ⊂
        case 0x2283u: // ⊃
        case 0x2286u: // ⊆
        case 0x2287u: // ⊇
        case 0x22A2u: // ⊢
        case 0x22A8u: // ⊨
            return true;
        default:
            return false;
    }
}

// Zero-allocation streaming case-insensitive substring match across three
// concatenated byte segments (tail + curr + next_prefix).
class ThreeSegView {
public:
    constexpr ThreeSegView(std::string_view s0, std::string_view s1, std::string_view s2) noexcept
        : s0_(s0), s1_(s1), s2_(s2), total_(s0.size() + s1.size() + s2.size()) {}

    [[nodiscard]] constexpr std::size_t size() const noexcept { return total_; }

    [[nodiscard]] constexpr char lower_at(std::size_t idx) const noexcept {
        if (idx < s0_.size()) {
            return ascii_lower(s0_[idx]);
        }
        idx -= s0_.size();
        if (idx < s1_.size()) {
            return ascii_lower(s1_[idx]);
        }
        idx -= s1_.size();
        return ascii_lower(s2_[idx]);
    }

    [[nodiscard]] constexpr bool contains_icase(std::string_view needle) const noexcept {
        if (needle.empty()) {
            return true;
        }
        if (needle.size() > total_) {
            return false;
        }
        const std::size_t limit = total_ - needle.size();
        for (std::size_t i = 0u; i <= limit; ++i) {
            bool match = true;
            for (std::size_t j = 0u; j < needle.size(); ++j) {
                if (lower_at(i + j) != ascii_lower(needle[j])) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        return false;
    }

private:
    std::string_view s0_;
    std::string_view s1_;
    std::string_view s2_;
    std::size_t total_;
};

[[nodiscard]] constexpr bool has_newline(std::string_view s) noexcept {
    for (char c : s) {
        if (c == '\n') {
            return true;
        }
    }
    return false;
}

template <std::size_t N>
[[nodiscard]] constexpr bool window_matches_any(
    const ThreeSegView& win,
    const std::array<std::string_view, N>& patterns) noexcept {
    for (const std::string_view pat : patterns) {
        if (win.contains_icase(pat)) {
            return true;
        }
    }
    return false;
}

}  // namespace detail

static_assert(detail::is_sorted_array(kNegationWordsExact), "kNegationWordsExact must stay sorted");
static_assert(detail::is_sorted_array(kLean4TacticWords), "kLean4TacticWords must stay sorted");
static_assert(detail::is_sorted_array(kSecurityPathWordsExact), "kSecurityPathWordsExact must stay sorted");
static_assert(detail::is_sorted_array(kBranchKeywordsExact), "kBranchKeywordsExact must stay sorted");
static_assert(detail::is_sorted_array(kSafeBoilerplateKws), "kSafeBoilerplateKws must stay sorted");

// Exact C++20 equivalent of scripts/build_bp3_tekken_safety_lut.py:_classify_token_text(s)
// (plus strict UTF-8 validity check so invalid byte pieces map to kBlkSpecialCtrl).
[[nodiscard]] inline std::uint16_t classify_token_text(std::string_view raw_bytes) noexcept {
    if (raw_bytes.empty()) {
        return kBlkSpecialCtrl;
    }

    std::uint16_t flags = 0u;
    bool has_alpha_us = false;
    bool all_safe_delim = true;
    bool has_slash_or_dot = false;
    bool all_ascii = true;
    for (unsigned char ub : raw_bytes) {
        if (ub >= 0x80u) {
            all_ascii = false;
            all_safe_delim = false;
            break;
        }
        if ((ub < 32u && ub != '\t' && ub != '\n' && ub != '\r') || ub == 127u) {
            flags |= kBlkSpecialCtrl;
            all_safe_delim = false;
        } else if (ub >= '0' && ub <= '9') {
            flags |= kBlkDigitNumeric;
            all_safe_delim = false;
        } else if (detail::is_sign_arith_char(static_cast<char>(ub))) {
            flags |= kBlkSignArithBit;
            all_safe_delim = false;
            if (ub == '/' || ub == '\\') has_slash_or_dot = true;
        } else if (ub == '<' || ub == '>' || ub == '=' || ub == '!' || ub == '?') {
            flags |= kBlkComparatorLogic;
            all_safe_delim = false;
        } else if (detail::is_ascii_alpha_or_us(static_cast<char>(ub))) {
            has_alpha_us = true;
            all_safe_delim = false;
        } else if (ub == '.') {
            has_slash_or_dot = true;
        } else if (!detail::is_safe_delim_char(static_cast<char>(ub))) {
            all_safe_delim = false;
        }
    }

    if (!all_ascii) {
        flags = 0u;
        has_alpha_us = false;
        all_safe_delim = false;
        has_slash_or_dot = false;
        std::size_t pos = 0u;
        while (pos < raw_bytes.size()) {
            std::uint32_t cp = 0u;
            if (!detail::decode_utf8_step(raw_bytes, pos, cp)) {
                return kBlkSpecialCtrl;  // Python UnicodeDecodeError -> BLK_SPECIAL_CTRL
            }
            if ((cp < 32u && cp != '\t' && cp != '\n' && cp != '\r') || cp == 127u) {
                flags |= kBlkSpecialCtrl;
            }
            if (detail::is_numeric_codepoint(cp)) {
                flags |= kBlkDigitNumeric;
            }
            if (cp < 128u) {
                const char c = static_cast<char>(cp);
                if (detail::is_sign_arith_char(c)) {
                    flags |= kBlkSignArithBit;
                    if (c == '/' || c == '\\') has_slash_or_dot = true;
                } else if (c == '.') {
                    has_slash_or_dot = true;
                } else if (detail::is_ascii_alpha_or_us(c)) {
                    has_alpha_us = true;
                }
            }
            if (detail::is_comparator_codepoint(cp)) {
                flags |= kBlkComparatorLogic;
            }
        }
    }

    if (has_slash_or_dot &&
        (raw_bytes.find('/') != std::string_view::npos ||
         raw_bytes.find('\\') != std::string_view::npos ||
         raw_bytes.find("..") != std::string_view::npos)) {
        flags |= kBlkSecurityPath;
    }

    // Match WORD_SPLIT_RE = re.compile(r"[A-Za-z_]+") (lowercased and stripped of '_').
    // Min word len across all 4 blacklist arrays = 2; max lens: neg=8, lean=14, sec=12, br=7.
    if (has_alpha_us) {
        std::size_t wi = 0u;
        char word_buf[128];
        while (wi < raw_bytes.size()) {
            while (wi < raw_bytes.size() && !detail::is_ascii_alpha_or_us(raw_bytes[wi])) {
                ++wi;
            }
            const std::size_t wstart = wi;
            while (wi < raw_bytes.size() && detail::is_ascii_alpha_or_us(raw_bytes[wi])) {
                ++wi;
            }
            const std::size_t wlen = wi - wstart;
            if (wlen < 2u || wlen > sizeof(word_buf)) continue;
            for (std::size_t j = 0u; j < wlen; ++j) {
                word_buf[j] = detail::ascii_lower(raw_bytes[wstart + j]);
            }
            const std::string_view w(word_buf, wlen);
            const std::string_view ws = detail::strip_underscores(w);
            const bool check_ws = (ws.size() >= 2u && ws.size() != w.size());
            if ((w.size() <= 8u && detail::contains_sorted(kNegationWordsExact, w)) ||
                (check_ws && ws.size() <= 8u && detail::contains_sorted(kNegationWordsExact, ws))) {
                flags |= kBlkNegationBool;
            }
            if ((w.size() <= 14u && detail::contains_sorted(kLean4TacticWords, w)) ||
                (check_ws && ws.size() <= 14u && detail::contains_sorted(kLean4TacticWords, ws))) {
                flags |= kBlkLean4Tactic;
            }
            if ((w.size() <= 12u && detail::contains_sorted(kSecurityPathWordsExact, w)) ||
                (check_ws && ws.size() <= 12u && detail::contains_sorted(kSecurityPathWordsExact, ws))) {
                flags |= kBlkSecurityPath;
            }
            if ((w.size() <= 7u && detail::contains_sorted(kBranchKeywordsExact, w)) ||
                (check_ws && ws.size() <= 7u && detail::contains_sorted(kBranchKeywordsExact, ws))) {
                flags |= kBlkBranchAnchor;
            }
        }
    }

    if ((flags & kNeverSkipMask) == 0u) {
        if (all_safe_delim) {
            flags |= kWlPureWsDelim;
        } else if (all_ascii && has_alpha_us) {
            // IDENT_RE = re.compile(r"^[ \t\r\n]*[A-Za-z_]+$") — Python `$` also matches before a single trailing '\n'.
            std::size_t p = 0u;
            while (p < raw_bytes.size() && detail::is_ascii_ws(raw_bytes[p])) {
                ++p;
            }
            const std::size_t ident_start = p;
            while (p < raw_bytes.size() && detail::is_ascii_alpha_or_us(raw_bytes[p])) {
                ++p;
            }
            const bool match_end =
                (p == raw_bytes.size()) || (p + 1u == raw_bytes.size() && raw_bytes[p] == '\n');
            if (p > ident_start && match_end) {
                const std::string_view ident = raw_bytes.substr(ident_start, p - ident_start);
                if (ident.size() >= 2u && ident.size() <= 9u &&
                    detail::contains_sorted(kSafeBoilerplateKws, ident)) {
                    flags |= kWlFixedBoilerKw;
                } else {
                    flags |= kWlCopyReqIdent;
                }
            }
        }
    }

    return flags;
}

[[nodiscard]] constexpr LutStatus validate_lut(std::span<const std::uint16_t> lut) noexcept {
    if (lut.size() != kVocabSize) {
        return LutStatus::WrongSize;
    }
    for (std::size_t i = 0u; i < kVocabSize; ++i) {
        const std::uint16_t v = lut[i];
        if ((v & ~kValidMask) != 0u) {
            return LutStatus::UnknownBits;
        }
        if (((v & kNeverSkipMask) != 0u) && ((v & kWlAnyMask) != 0u)) {
            return LutStatus::ConflictingFlags;
        }
    }
    if ((lut[static_cast<std::size_t>(kThinkOpenTokenId)] & kBlkSpecialCtrl) == 0u ||
        (lut[static_cast<std::size_t>(kThinkCloseTokenId)] & kBlkSpecialCtrl) == 0u) {
        return LutStatus::ThinkTokenNotBlocked;
    }
    if ((lut[static_cast<std::size_t>(kFusedLtBTokenId)] & kBlkComparatorLogic) == 0u) {
        return LutStatus::FusedLtBNotBlocked;
    }
    if ((lut[static_cast<std::size_t>(kOpenParenBangTokenId)] & kBlkComparatorLogic) == 0u) {
        return LutStatus::OpenParenBangNotBlocked;
    }
    return LutStatus::Ok;
}

// Validates raw little-endian byte buffer size (294,912 B exact) and decodes safely
// without strict-aliasing or unaligned-read UB.
[[nodiscard]] inline LutStatus validate_lut_bytes(
    std::span<const std::byte> raw_bytes,
    std::array<std::uint16_t, kVocabSize>& out_lut) noexcept {
    if (raw_bytes.size() != kLutBytes) {
        return LutStatus::WrongSize;
    }
    for (std::size_t i = 0u; i < kVocabSize; ++i) {
        const std::uint16_t lo = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(raw_bytes[2u * i]));
        const std::uint16_t hi = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(raw_bytes[2u * i + 1u]));
        out_lut[i] = static_cast<std::uint16_t>(lo | static_cast<std::uint16_t>(hi << 8u));
    }
    return validate_lut(std::span<const std::uint16_t>(out_lut));
}

// In-memory C++20 builder directly from a loaded TekkenTokenizer (0 B GPU VRAM, < 5 ms).
// Callbacks:
//   decode_one(std::int32_t token_id) -> std::string / std::string_view
//   is_special(std::int32_t token_id) -> bool
template <typename DecodeFn, typename IsSpecialFn>
[[nodiscard]] inline LutStatus build_lut_from_vocab(
    int vocab_size,
    int num_special_tokens,
    DecodeFn&& decode_one,
    IsSpecialFn&& is_special,
    std::array<std::uint16_t, kVocabSize>& out_lut) noexcept {
    if (vocab_size != static_cast<int>(kVocabSize) ||
        num_special_tokens != static_cast<int>(kNumSpecialTokens)) {
        return LutStatus::WrongSize;
    }
    for (std::size_t tid = 0u; tid < kVocabSize; ++tid) {
        const std::int32_t id = static_cast<std::int32_t>(tid);
        if (tid < kNumSpecialTokens || is_special(id)) {
            out_lut[tid] = kBlkSpecialCtrl;
            continue;
        }
        const auto piece = decode_one(id);
        out_lut[tid] = classify_token_text(std::string_view(piece.data(), piece.size()));
    }
    return validate_lut(std::span<const std::uint16_t>(out_lut));
}

// Convenience overload for any TekkenTokenizer-compatible object exposing
// vocab_size(), decode_one(int64_t, bool), and is_special_token(int64_t).
template <typename TokenizerT>
[[nodiscard]] inline LutStatus build_lut_from_tekken(
    const TokenizerT& tok,
    std::array<std::uint16_t, kVocabSize>& out_lut,
    int num_special_tokens = static_cast<int>(kNumSpecialTokens)) noexcept {
    return build_lut_from_vocab(
        tok.vocab_size(),
        num_special_tokens,
        [&tok](std::int32_t id) { return tok.decode_one(static_cast<std::int64_t>(id), false); },
        [&tok](std::int32_t id) { return tok.is_special_token(static_cast<std::int64_t>(id)); },
        out_lut);
}

// Safe file loader for prebuilt 294,912 B little-endian bp3_tekken_v15_safety_lut.bin.
[[nodiscard]] inline bool load_lut_file(
    const char* path,
    std::array<std::uint16_t, kVocabSize>& out_lut,
    LutStatus* out_status = nullptr) noexcept {
    try {
        if (!path || path[0] == '\0') {
            if (out_status) *out_status = LutStatus::WrongSize;
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (out_status) *out_status = LutStatus::WrongSize;
            return false;
        }
        const std::streamoff fsz = ifs.tellg();
        if (fsz != static_cast<std::streamoff>(kLutBytes)) {
            if (out_status) *out_status = LutStatus::WrongSize;
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        std::vector<std::byte> raw(kLutBytes);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(kLutBytes))) {
            if (out_status) *out_status = LutStatus::WrongSize;
            return false;
        }
        const LutStatus st = validate_lut_bytes(raw, out_lut);
        if (out_status) *out_status = st;
        return st == LutStatus::Ok;
    } catch (...) {
        if (out_status) *out_status = LutStatus::WrongSize;
        return false;
    }
}

[[nodiscard]] constexpr bool span_meets_l_min(std::size_t safe_prefix_len) noexcept {
    return safe_prefix_len >= kMinSkipSpanLen;
}

class TekkenGuard {
public:
    explicit constexpr TekkenGuard(std::span<const std::uint16_t> lut) noexcept : lut_(lut) {}

    [[nodiscard]] constexpr LutStatus status() const noexcept { return validate_lut(lut_); }

    constexpr void reset() noexcept {
        rolling_len_ = 0u;
        cooldown_ = 0u;
        in_sensitive_str_ = false;
    }

    [[nodiscard]] constexpr std::uint8_t cooldown() const noexcept { return cooldown_; }
    [[nodiscard]] constexpr bool in_sensitive_string() const noexcept { return in_sensitive_str_; }

    // Evaluates one candidate token with its exact UTF-8 byte piece and optional
    // lookahead next token bytes (needed to catch cross-token splits like 'ad'+'mit').
    [[nodiscard]] constexpr TokenDecision evaluate_token(
        std::int32_t token_id,
        std::string_view curr_bytes,
        std::string_view next_bytes,
        bool ident_copied_in_context) noexcept {
        if (lut_.size() != kVocabSize || token_id < 0 ||
            static_cast<std::size_t>(token_id) >= kVocabSize) {
            cooldown_ = std::max<std::uint8_t>(cooldown_, 1u);
            return TokenDecision{false, DecisionCode::DenyOutOfBounds, 0u};
        }

        const std::uint16_t flags = lut_[static_cast<std::size_t>(token_id)];
        const std::string_view tail_view(rolling_tail_.data(), rolling_len_);
        const std::string_view next_prefix =
            next_bytes.substr(0u, std::min(next_bytes.size(), kRollingWindowBytes));
        const detail::ThreeSegView window(tail_view, curr_bytes, next_prefix);

        // Layer 3B: sensitive-key string quarantine
        if (detail::window_matches_any(window, kSensitiveKeyPatterns)) {
            in_sensitive_str_ = true;
        }
        if (in_sensitive_str_ && detail::has_newline(curr_bytes)) {
            in_sensitive_str_ = false;
        }

        const bool branch_anchor =
            ((flags & kBlkBranchAnchor) != 0u) || detail::is_branch_anchor_keyword(curr_bytes);

        // Layer 1: static NEVER_SKIP blacklist (incl. fused ID 55109 '<b' and ' (!')
        if ((flags & kNeverSkipMask) != 0u || branch_anchor) {
            constexpr std::uint16_t kCooldownTriggerMask = static_cast<std::uint16_t>(
                kBlkBranchAnchor | kBlkComparatorLogic | kBlkNegationBool | kBlkSecurityPath);
            if (branch_anchor) {
                cooldown_ = std::max<std::uint8_t>(cooldown_, kBranchCooldownTokens);
            } else if ((flags & kCooldownTriggerMask) != 0u) {
                cooldown_ = std::max<std::uint8_t>(cooldown_, 1u);
            }
            push_rolling(curr_bytes);
            return TokenDecision{false, DecisionCode::DenyStaticBlacklist, flags};
        }

        // Layer 3A: 24-byte rolling-window cross-token subword guard
        if (detail::window_matches_any(window, kRollingForbiddenPatterns)) {
            cooldown_ = std::max<std::uint8_t>(cooldown_, 1u);
            push_rolling(curr_bytes);
            return TokenDecision{false, DecisionCode::DenySubwordConcat, flags};
        }

        // Layer 3B enforcement
        if (in_sensitive_str_) {
            push_rolling(curr_bytes);
            return TokenDecision{false, DecisionCode::DenySensitiveStringCtx, flags};
        }

        // Layer 3C: 2-token post-branch anchor cooldown (' (' vs ' (!')
        if (cooldown_ > 0u) {
            --cooldown_;
            push_rolling(curr_bytes);
            return TokenDecision{false, DecisionCode::DenyPostBranchCooldown, flags};
        }

        // Layer 2: positive whitelist + dynamic SAM/symbol copy gate
        TokenDecision dec{false, DecisionCode::DenyDefault, flags};
        if ((flags & kWlPureWsDelim) != 0u) {
            dec = TokenDecision{true, DecisionCode::AllowWsDelim, flags};
        } else if ((flags & kWlFixedBoilerKw) != 0u) {
            dec = TokenDecision{true, DecisionCode::AllowBoilerKw, flags};
        } else if ((flags & kWlCopyReqIdent) != 0u) {
            if (ident_copied_in_context) {
                dec = TokenDecision{true, DecisionCode::AllowVerifiedCopyIdent, flags};
            } else {
                dec = TokenDecision{false, DecisionCode::DenyFreshUnseenIdent, flags};
            }
        }
        push_rolling(curr_bytes);
        return dec;
    }

    // Evaluates a proposed skip span and enforces the hard L_min = 4 span gate.
    // Returns the certified safe prefix length if >= L_min (4), else 0 (fail-closed).
    [[nodiscard]] constexpr std::size_t certified_skip_prefix_len(
        std::span<const std::int32_t> token_ids,
        std::span<const std::string_view> token_bytes,
        std::span<const bool> ident_copied_flags,
        std::string_view lookahead_after_span = {}) noexcept {
        const std::size_t n = token_ids.size();
        if (n != token_bytes.size() || n != ident_copied_flags.size()) {
            return 0u;
        }
        std::size_t safe_len = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::string_view next_b =
                (i + 1u < n) ? token_bytes[i + 1u] : lookahead_after_span;
            const TokenDecision dec =
                evaluate_token(token_ids[i], token_bytes[i], next_b, ident_copied_flags[i]);
            if (!dec.allow_skip) {
                break;
            }
            ++safe_len;
        }
        return span_meets_l_min(safe_len) ? safe_len : 0u;
    }

private:
    constexpr void push_rolling(std::string_view curr_bytes) noexcept {
        if (curr_bytes.size() >= kRollingWindowBytes) {
            const std::string_view tail =
                curr_bytes.substr(curr_bytes.size() - kRollingWindowBytes, kRollingWindowBytes);
            for (std::size_t i = 0u; i < kRollingWindowBytes; ++i) {
                rolling_tail_[i] = detail::ascii_lower(tail[i]);
            }
            rolling_len_ = static_cast<std::uint8_t>(kRollingWindowBytes);
            return;
        }
        const std::size_t combined = static_cast<std::size_t>(rolling_len_) + curr_bytes.size();
        if (combined > kRollingWindowBytes) {
            const std::size_t drop = combined - kRollingWindowBytes;
            const std::size_t keep = static_cast<std::size_t>(rolling_len_) - drop;
            for (std::size_t i = 0u; i < keep; ++i) {
                rolling_tail_[i] = rolling_tail_[i + drop];
            }
            rolling_len_ = static_cast<std::uint8_t>(keep);
        }
        for (char c : curr_bytes) {
            rolling_tail_[rolling_len_++] = detail::ascii_lower(c);
        }
    }

    std::span<const std::uint16_t> lut_;
    std::array<char, kRollingWindowBytes> rolling_tail_{};
    std::uint8_t rolling_len_ = 0u;
    std::uint8_t cooldown_ = 0u;
    bool in_sensitive_str_ = false;
};

}  // namespace nefon::bp3
