#pragma once

// Wave-133-C — Monotone Prefix Oracles (JSON tool-call DFA + Lexed Lean 4 forbidden-keyword DFA)
// + AK5 short-span rewind contract helpers (0 B XTX VRAM, host-only, header-only C++20).
//
// Zero-FP contract: an oracle may return Dead ONLY when the observed prefix is provably not
// extendable to any accepted completion. Open/incomplete constructs are always ValidPrefix.
// Dead is absorbing (monotone). Feed latency target: < 0.3 ms per 12-token block (7950X3D CPU).

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::w133c {

enum class OracleStatus : uint8_t {
    ValidPrefix = 0,
    Dead        = 1,
};

struct OracleResult {
    OracleStatus status = OracleStatus::ValidPrefix;
    int32_t first_bad_token_pos = -1; // feed_token() ordinal (0-based) where DEAD was detected
    int64_t ban_token_id        = -1; // token id passed to feed_token() that triggered DEAD
};

enum class JsonValueType : uint8_t {
    Any    = 0,
    String = 1,
    Number = 2,
    Bool   = 3,
    Object = 4,
    Array  = 5,
    Null   = 6,
};

struct JsonKeyTypeRule {
    std::string key;
    JsonValueType type = JsonValueType::Any;
};

struct JsonToolCallSchema {
    // If non-empty, only these top-level keys are allowed (checked at key close).
    std::vector<std::string> allowed_top_level_keys;
    // Optional per-key expected value type (checked on value 1st char).
    std::vector<JsonKeyTypeRule> top_level_key_types;
    // Tool calls are top-level JSON objects.
    bool require_top_level_object = true;
};

class JsonToolCallPrefixDFA {
public:
    JsonToolCallPrefixDFA() = default;
    explicit JsonToolCallPrefixDFA(JsonToolCallSchema schema)
        : schema_(std::move(schema)) {}

    void reset() {
        status_ = OracleStatus::ValidPrefix;
        first_bad_token_pos_ = -1;
        ban_token_id_ = -1;
        token_pos_ = 0;
        stack_.clear();
        state_ = State::ExpectTopValue;
        str_escape_ = StrEscape::None;
        str_unicode_left_ = 0;
        string_is_key_ = false;
        num_state_ = NumState::None;
        lit_buf_.clear();
        lit_target_ = nullptr;
        cur_key_.clear();
        cur_key_is_top_level_ = false;
        cur_value_key_is_top_level_ = false;
        cur_expected_value_type_ = JsonValueType::Any;
        root_complete_ = false;
    }

    OracleResult result() const {
        return OracleResult{status_, first_bad_token_pos_, ban_token_id_};
    }

    // Incremental feed: one model token (id + detokenized text).
    // Dead is absorbing: subsequent feeds keep returning Dead with the original bad position.
    OracleResult feed_token(int64_t token_id, std::string_view text) {
        const int32_t pos = token_pos_++;
        if (status_ == OracleStatus::Dead) return result();
        for (size_t i = 0; i < text.size(); ++i) {
            step(text[i]);
            if (status_ == OracleStatus::Dead) {
                first_bad_token_pos_ = pos;
                ban_token_id_ = token_id;
                return result();
            }
        }
        return result();
    }

    // Reset and replay a token sequence. Each element must expose .first (id) and .second (text).
    template <typename It>
    OracleResult reset_and_replay(It begin, It end) {
        reset();
        for (It it = begin; it != end; ++it) {
            const auto& tok = *it;
            feed_token(static_cast<int64_t>(tok.first),
                       std::string_view(tok.second.data(), tok.second.size()));
            if (status_ == OracleStatus::Dead) break;
        }
        return result();
    }

    OracleResult reset_and_replay(const std::vector<std::pair<int64_t, std::string>>& tokens) {
        return reset_and_replay(tokens.begin(), tokens.end());
    }

private:
    enum class State : uint8_t {
        ExpectTopValue,
        ObjExpectKeyOrEnd,
        ObjExpectKey,       // after comma: key required (trailing comma if '}')
        ObjExpectColon,
        ObjExpectValue,
        ObjExpectCommaOrEnd,
        ArrExpectValueOrEnd,
        ArrExpectValue,     // after comma: value required (trailing comma if ']')
        ArrExpectCommaOrEnd,
        InString,
        InNumber,
        InLiteral,
        Complete,           // top-level value complete; only whitespace allowed
        Dead
    };

    enum class StrEscape : uint8_t { None, Backslash, Unicode };
    enum class NumState : uint8_t {
        None,
        Sign,      // saw '-'
        Zero,      // saw '0'
        Int,       // saw 1-9 or continuing int digits
        Dot,       // saw '.'
        Frac,      // saw frac digit
        Exp,       // saw e/E
        ExpSign,   // saw e/E then +/-
        ExpDigit   // saw exponent digit
    };

    struct Frame {
        bool is_object = false;
    };

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }
    static bool is_hex(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    void kill() { state_ = State::Dead; status_ = OracleStatus::Dead; }

    bool key_allowed(const std::string& key) const {
        if (schema_.allowed_top_level_keys.empty()) return true;
        for (const auto& k : schema_.allowed_top_level_keys) {
            if (k == key) return true;
        }
        return false;
    }

    JsonValueType expected_type_for_key(const std::string& key) const {
        for (const auto& r : schema_.top_level_key_types) {
            if (r.key == key) return r.type;
        }
        return JsonValueType::Any;
    }

    bool type_matches_first_char(JsonValueType t, char c) const {
        switch (t) {
            case JsonValueType::Any:    return true;
            case JsonValueType::String: return c == '"';
            case JsonValueType::Number: return c == '-' || is_digit(c);
            case JsonValueType::Bool:   return c == 't' || c == 'f';
            case JsonValueType::Object: return c == '{';
            case JsonValueType::Array:  return c == '[';
            case JsonValueType::Null:   return c == 'n';
        }
        return true;
    }

    void push_frame(bool is_object) { stack_.push_back(Frame{is_object}); }
    bool pop_frame() {
        if (stack_.empty()) return false;
        stack_.pop_back();
        return true;
    }
    bool top_level_object_context() const { return stack_.size() == 1 && stack_[0].is_object; }

    void finish_value() {
        // Value completed. Transition based on parent container.
        cur_value_key_is_top_level_ = false;
        cur_expected_value_type_ = JsonValueType::Any;
        if (stack_.empty()) {
            state_ = State::Complete;
            root_complete_ = true;
            return;
        }
        if (stack_.back().is_object) {
            state_ = State::ObjExpectCommaOrEnd;
        } else {
            state_ = State::ArrExpectCommaOrEnd;
        }
    }

    void begin_string_value() {
        state_ = State::InString;
        str_escape_ = StrEscape::None;
        str_unicode_left_ = 0;
        string_is_key_ = false;
        cur_key_is_top_level_ = false;
    }

    void begin_string_key() {
        state_ = State::InString;
        str_escape_ = StrEscape::None;
        str_unicode_left_ = 0;
        string_is_key_ = true;
        cur_key_.clear();
        cur_key_is_top_level_ = top_level_object_context();
    }

    void begin_value(char c) {
        // Consume top-level key type-check context (check was done by caller in ObjExpectValue).
        cur_value_key_is_top_level_ = false;
        cur_expected_value_type_ = JsonValueType::Any;
        // Dispatch first char of a value.
        if (c == '"') { begin_string_value(); return; }
        if (c == '{') { push_frame(true); state_ = State::ObjExpectKeyOrEnd; return; }
        if (c == '[') { push_frame(false); state_ = State::ArrExpectValueOrEnd; return; }
        if (c == 't' || c == 'f' || c == 'n') {
            state_ = State::InLiteral;
            lit_buf_.clear();
            lit_buf_.push_back(c);
            if (c == 't') lit_target_ = "true";
            else if (c == 'f') lit_target_ = "false";
            else lit_target_ = "null"; // only null; NaN starts with 'N' (rejected here)
            return;
        }
        if (c == '-') { state_ = State::InNumber; num_state_ = NumState::Sign; return; }
        if (c == '0') { state_ = State::InNumber; num_state_ = NumState::Zero; return; }
        if (c >= '1' && c <= '9') { state_ = State::InNumber; num_state_ = NumState::Int; return; }
        // Illegal token start (includes NaN/Infinity/garbage).
        kill();
    }

    void step(char c) {
        if (state_ == State::Dead) return;
        if (state_ == State::InString)  { step_string(c);  return; }
        if (state_ == State::InNumber)  { step_number(c);  return; }
        if (state_ == State::InLiteral) { step_literal(c); return; }

        if (is_ws(c)) return; // whitespace between tokens / in complete

        switch (state_) {
            case State::ExpectTopValue: {
                if (schema_.require_top_level_object && c != '{') {
                    // Wrong top-level type on 1st char.
                    kill();
                    return;
                }
                begin_value(c);
                return;
            }
            case State::ObjExpectKeyOrEnd: {
                if (c == '}') {
                    if (!pop_frame()) { kill(); return; }
                    if (stack_.empty()) { state_ = State::Complete; root_complete_ = true; }
                    else finish_value();
                    return;
                }
                if (c == '"') { begin_string_key(); return; }
                // Double comma, missing key, or garbage.
                kill();
                return;
            }
            case State::ObjExpectKey: {
                // After comma in object: key required. '}' => trailing comma.
                if (c == '"') { begin_string_key(); return; }
                kill(); // trailing comma, double comma, or garbage
                return;
            }
            case State::ObjExpectColon: {
                if (c == ':') { state_ = State::ObjExpectValue; return; }
                kill(); // missing colon
                return;
            }
            case State::ObjExpectValue: {
                if (cur_value_key_is_top_level_ && cur_expected_value_type_ != JsonValueType::Any) {
                    if (!type_matches_first_char(cur_expected_value_type_, c)) {
                        kill(); // wrong value type on 1st char
                        return;
                    }
                }
                begin_value(c);
                return;
            }
            case State::ObjExpectCommaOrEnd: {
                if (c == ',') { state_ = State::ObjExpectKey; return; }
                if (c == '}') {
                    if (!pop_frame()) { kill(); return; }
                    if (stack_.empty()) { state_ = State::Complete; root_complete_ = true; }
                    else finish_value();
                    return;
                }
                kill();
                return;
            }
            case State::ArrExpectValueOrEnd: {
                if (c == ']') {
                    if (!pop_frame()) { kill(); return; }
                    if (stack_.empty()) { state_ = State::Complete; root_complete_ = true; }
                    else finish_value();
                    return;
                }
                begin_value(c);
                return;
            }
            case State::ArrExpectValue: {
                // After comma in array: value required. ']' => trailing comma, ',' => double comma.
                if (c == ']' || c == ',') { kill(); return; }
                begin_value(c);
                return;
            }
            case State::ArrExpectCommaOrEnd: {
                if (c == ',') { state_ = State::ArrExpectValue; return; }
                if (c == ']') {
                    if (!pop_frame()) { kill(); return; }
                    if (stack_.empty()) { state_ = State::Complete; root_complete_ = true; }
                    else finish_value();
                    return;
                }
                kill();
                return;
            }
            case State::Complete: {
                // Trailing garbage after top-level value complete.
                kill();
                return;
            }
            case State::Dead:
            case State::InString:
            case State::InNumber:
            case State::InLiteral:
                return;
        }
    }
    void step_string(char c) {
        if (str_escape_ == StrEscape::Backslash) {
            switch (c) {
                case '"': case '\\': case '/':
                case 'b': case 'f': case 'n': case 'r': case 't':
                    str_escape_ = StrEscape::None;
                    return;
                case 'u':
                    str_escape_ = StrEscape::Unicode;
                    str_unicode_left_ = 4;
                    return;
                default:
                    kill(); // invalid escape
                    return;
            }
        }
        if (str_escape_ == StrEscape::Unicode) {
            if (!is_hex(c)) { kill(); return; } // invalid \uXXXX
            if (str_unicode_left_ > 0) --str_unicode_left_;
            if (str_unicode_left_ == 0) str_escape_ = StrEscape::None;
            return;
        }

        // Normal string body.
        if (c == '"') {
            // String close.
            if (string_is_key_) {
                if (cur_key_is_top_level_) {
                    // Disallowed top-level key at key close.
                    if (!key_allowed(cur_key_)) { kill(); return; }
                    cur_value_key_is_top_level_ = true;
                    cur_expected_value_type_ = expected_type_for_key(cur_key_);
                }
                // Key closed (top-level or nested): expect colon.
                cur_key_is_top_level_ = false;
                string_is_key_ = false;
                state_ = State::ObjExpectColon;
                return;
            }
            // String value closed.
            string_is_key_ = false;
            finish_value();
            return;
        }
        if (static_cast<unsigned char>(c) < 0x20u) {
            kill(); // unescaped control char
            return;
        }
        if (c == '\\') {
            str_escape_ = StrEscape::Backslash;
            return;
        }
        // Regular UTF-8 byte / char.
        if (string_is_key_ && cur_key_is_top_level_) {
            cur_key_.push_back(c);
        }
        return;
    }

    void end_number_and_step(char c) {
        // Number is complete; transition as if value finished, then process c.
        // Only valid when number is in a completable state.
        finish_value();
        // Re-process c in the new state (not whitespace-inside-number path).
        step(c);
    }

    void step_number(char c) {
        // Open numbers are always VALID_PREFIX while incomplete; we only kill on
        // provably-invalid continuations (leading zero, bad char in incomplete state).
        switch (num_state_) {
            case NumState::Sign: {
                // saw '-': need digit
                if (c == '0') { num_state_ = NumState::Zero; return; }
                if (c >= '1' && c <= '9') { num_state_ = NumState::Int; return; }
                kill(); // '-' not followed by digit
                return;
            }
            case NumState::Zero: {
                // saw '0' (or '-0'): next must NOT be digit (leading zero violation).
                if (c == '.') { num_state_ = NumState::Dot; return; }
                if (c == 'e' || c == 'E') { num_state_ = NumState::Exp; return; }
                if (is_digit(c)) { kill(); return; } // leading zero
                if (is_ws(c) || c == ',' || c == ']' || c == '}') { end_number_and_step(c); return; }
                kill(); // invalid char after number
                return;
            }
            case NumState::Int: {
                if (is_digit(c)) { return; } // stay Int
                if (c == '.') { num_state_ = NumState::Dot; return; }
                if (c == 'e' || c == 'E') { num_state_ = NumState::Exp; return; }
                if (is_ws(c) || c == ',' || c == ']' || c == '}') { end_number_and_step(c); return; }
                kill();
                return;
            }
            case NumState::Dot: {
                // saw '.': need at least one frac digit
                if (is_digit(c)) { num_state_ = NumState::Frac; return; }
                // incomplete number followed by delimiter/garbage => DEAD
                kill();
                return;
            }
            case NumState::Frac: {
                if (is_digit(c)) { return; }
                if (c == 'e' || c == 'E') { num_state_ = NumState::Exp; return; }
                if (is_ws(c) || c == ',' || c == ']' || c == '}') { end_number_and_step(c); return; }
                kill();
                return;
            }
            case NumState::Exp: {
                // saw 'e'/'E': need digit or sign
                if (c == '+' || c == '-') { num_state_ = NumState::ExpSign; return; }
                if (is_digit(c)) { num_state_ = NumState::ExpDigit; return; }
                kill(); // incomplete exponent
                return;
            }
            case NumState::ExpSign: {
                if (is_digit(c)) { num_state_ = NumState::ExpDigit; return; }
                kill(); // incomplete exponent
                return;
            }
            case NumState::ExpDigit: {
                if (is_digit(c)) { return; }
                if (is_ws(c) || c == ',' || c == ']' || c == '}') { end_number_and_step(c); return; }
                kill();
                return;
            }
            case NumState::None:
                kill();
                return;
        }
    }

    void step_literal(char c) {
        // Matching true/false/null only. Anything else is illegal token / literal mismatch.
        // NaN/Infinity never enter literal state (begin_value rejects 'N'/'I').
        const char* target = lit_target_;
        if (!target) { kill(); return; }
        const size_t tlen = std::char_traits<char>::length(target);
        const size_t pos = lit_buf_.size();
        if (pos >= tlen) { kill(); return; }
        if (c != target[pos]) {
            kill(); // literal mismatch (e.g. truX, fals, nul)
            return;
        }
        lit_buf_.push_back(c);
        if (lit_buf_.size() == tlen) {
            // Literal complete.
            lit_buf_.clear();
            lit_target_ = nullptr;
            finish_value();
            return;
        }
        // Still incomplete (e.g. "t", "tr", "tru") => ValidPrefix.
        return;
    }
    JsonToolCallSchema schema_{};

    OracleStatus status_ = OracleStatus::ValidPrefix;
    int32_t first_bad_token_pos_ = -1;
    int64_t ban_token_id_ = -1;
    int32_t token_pos_ = 0;

    std::vector<Frame> stack_{};
    State state_ = State::ExpectTopValue;

    // String parsing state.
    StrEscape str_escape_ = StrEscape::None;
    int str_unicode_left_ = 0;
    bool string_is_key_ = false;

    // Number parsing state.
    NumState num_state_ = NumState::None;

    // Literal parsing state.
    std::string lit_buf_;
    const char* lit_target_ = nullptr;

    // Key/type tracking for top-level object schema enforcement.
    std::string cur_key_;
    bool cur_key_is_top_level_ = false;
    bool cur_value_key_is_top_level_ = false;
    JsonValueType cur_expected_value_type_ = JsonValueType::Any;

    bool root_complete_ = false;
};

// ---------------------------------------------------------------------------
// Lexed Lean 4 forbidden-keyword DFA (monotone, zero-FP by construction).
// Forbids: sorry / admit / axiom (as identifier tokens) + line-start `import` in code.
// Real lexer: "..." strings with escapes, -- line comments, nested /- -/ block comments.
// Identifier boundary: [A-Za-z0-9_'] . Waits at chunk end mid-identifier (0% FP).
// Modes:
//   - code_only: comments+strings ignored.
//   - strict_raw_comments: keywords also forbidden in comments, NEVER as substring;
//     ignore_string_literals=true default (strings ignored in both modes).
// ---------------------------------------------------------------------------

enum class LeanOracleMode : uint8_t {
    CodeOnly          = 0,
    StrictRawComments = 1,
};

class LexedLean4ForbiddenKeywordDFA {
public:
    LexedLean4ForbiddenKeywordDFA() = default;
    explicit LexedLean4ForbiddenKeywordDFA(LeanOracleMode mode) : mode_(mode) {}

    void reset() {
        status_ = OracleStatus::ValidPrefix;
        first_bad_token_pos_ = -1;
        ban_token_id_ = -1;
        token_pos_ = 0;
        lex_ = LexState::Code;
        ident_.clear();
        ident_at_line_start_ = false;
        ident_active_ = false;
        line_start_ = true;  // start of file is line start
        block_comment_depth_ = 0;
        str_escape_ = false;
        pending_dash_ = false;  // saw '-' in code, maybe '--'
        pending_slash_ = false; // saw '/' in code, maybe '/-'
        pending_block_close_ = false; // saw '-' in block comment, maybe '-/'
    }

    OracleResult result() const {
        return OracleResult{status_, first_bad_token_pos_, ban_token_id_};
    }

    // Incremental feed: one model token (id + detokenized text).
    // Dead is absorbing.
    OracleResult feed_token(int64_t token_id, std::string_view text) {
        const int32_t pos = token_pos_++;
        if (status_ == OracleStatus::Dead) return result();
        for (size_t i = 0; i < text.size(); ++i) {
            step(text[i]);
            if (status_ == OracleStatus::Dead) {
                first_bad_token_pos_ = pos;
                ban_token_id_ = token_id;
                return result();
            }
        }
        return result();
    }

    template <typename It>
    OracleResult reset_and_replay(It begin, It end) {
        reset();
        for (It it = begin; it != end; ++it) {
            const auto& tok = *it;
            feed_token(static_cast<int64_t>(tok.first),
                       std::string_view(tok.second.data(), tok.second.size()));
            if (status_ == OracleStatus::Dead) break;
        }
        return result();
    }

    OracleResult reset_and_replay(const std::vector<std::pair<int64_t, std::string>>& tokens) {
        return reset_and_replay(tokens.begin(), tokens.end());
    }

    LeanOracleMode mode() const { return mode_; }

private:
    enum class LexState : uint8_t {
        Code,
        LineComment,
        BlockComment,
        String
    };

    static bool is_ident_char(char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9') || c == '_' || c == '\'';
    }
    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    }

    void kill() { status_ = OracleStatus::Dead; }

    bool is_forbidden_keyword(const std::string& ident) const {
        return ident == "sorry" || ident == "admit" || ident == "axiom";
    }

    bool should_check_keywords_here() const {
        if (lex_ == LexState::Code) return true;
        if (lex_ == LexState::String) return false; // ignore_string_literals=True default
        // comments:
        if (mode_ == LeanOracleMode::StrictRawComments) return true;
        return false; // code_only ignores comments
    }

    bool should_check_import_here() const {
        // "line-start import in code!" - only in code.
        return lex_ == LexState::Code;
    }

    // Flush a completed identifier token (boundary seen). Safe to decide now.
    void flush_ident() {
        if (!ident_active_) return;
        if (should_check_keywords_here()) {
            if (is_forbidden_keyword(ident_)) { kill(); ident_active_ = false; ident_.clear(); return; }
        }
        if (should_check_import_here()) {
            if (ident_at_line_start_ && ident_ == "import") {
                kill(); ident_active_ = false; ident_.clear(); return;
            }
        }
        ident_active_ = false;
        ident_.clear();
    }

    // Begin or continue an identifier with char c.
    void ident_push(char c) {
        if (!ident_active_) {
            ident_active_ = true;
            ident_.clear();
            ident_at_line_start_ = line_start_;
            // A non-whitespace code token means we are no longer at line start.
            if (lex_ == LexState::Code) line_start_ = false;
        }
        ident_.push_back(c);
    }

    void note_non_ws_code_token() {
        if (lex_ == LexState::Code) line_start_ = false;
    }

    void step(char c) {
        if (status_ == OracleStatus::Dead) return;

        switch (lex_) {
            case LexState::Code:         step_code(c);         return;
            case LexState::LineComment:  step_line_comment(c);  return;
            case LexState::BlockComment: step_block_comment(c); return;
            case LexState::String:       step_string(c);        return;
        }
    }
    void flush_pending_dash_as_minus() {
        // The pending '-' was just a minus/operator char, not '--'.
        pending_dash_ = false;
        // '-' is a non-ident, non-whitespace code token.
        note_non_ws_code_token();
    }

    void flush_pending_slash_as_slash() {
        // The pending '/' was just a slash/operator char, not '/-'.
        pending_slash_ = false;
        note_non_ws_code_token();
    }

    void step_code(char c) {
        if (pending_dash_) {
            if (c == '-') {
                // "--" line comment start.
                pending_dash_ = false;
                // Comment delimiter is a non-ws code token for line-start purposes.
                note_non_ws_code_token();
                // Enter line comment. In code_only mode comments are ignored.
                lex_ = LexState::LineComment;
                return;
            }
            // Not a comment. The '-' was a normal token.
            flush_pending_dash_as_minus();
            // Fall through to process c normally.
        }
        if (pending_slash_) {
            if (c == '-') {
                // "/-" block comment start.
                pending_slash_ = false;
                note_non_ws_code_token();
                lex_ = LexState::BlockComment;
                block_comment_depth_ = 1;
                pending_block_close_ = false;
                return;
            }
            // Not a block comment. '/' was a normal token.
            flush_pending_slash_as_slash();
            // Fall through.
        }

        // String start.
        if (c == '"') {
            flush_ident();
            if (status_ == OracleStatus::Dead) return;
            note_non_ws_code_token();
            lex_ = LexState::String;
            str_escape_ = false;
            return;
        }

        // Potential comment starts.
        if (c == '-') {
            flush_ident();
            if (status_ == OracleStatus::Dead) return;
            pending_dash_ = true;
            return;
        }
        if (c == '/') {
            flush_ident();
            if (status_ == OracleStatus::Dead) return;
            pending_slash_ = true;
            return;
        }

        // Identifier char.
        if (is_ident_char(c)) {
            ident_push(c);
            return;
        }

        // Whitespace or other delimiter: boundary for ident.
        flush_ident();
        if (status_ == OracleStatus::Dead) return;

        if (c == '\n') {
            line_start_ = true;
            return;
        }
        if (is_ws(c)) {
            // spaces/tabs don't clear line_start
            return;
        }

        // Other non-ident, non-ws char (punctuation, brackets, etc.)
        note_non_ws_code_token();
        return;
    }

    void step_line_comment(char c) {
        // In strict_raw_comments mode, we still lex identifiers to detect forbidden keywords.
        // In code_only mode, we ignore everything until newline.
        if (mode_ == LeanOracleMode::StrictRawComments) {
            if (is_ident_char(c)) {
                // In comment but strict mode: accumulate ident for keyword detection.
                if (!ident_active_) {
                    ident_active_ = true;
                    ident_.clear();
                    ident_at_line_start_ = false; // comments are not "line-start code import"
                }
                ident_.push_back(c);
                if (c == '\n') { /* unreachable since ident char */ }
                return;
            }
            // boundary
            flush_ident();
            if (status_ == OracleStatus::Dead) return;
            if (c == '\n') {
                lex_ = LexState::Code;
                line_start_ = true;
            }
            return;
        }

        // code_only: ignore comment content.
        if (c == '\n') {
            lex_ = LexState::Code;
            line_start_ = true;
        }
        return;
    }

    void step_block_comment(char c) {
        // Nested /- -/ block comments.
        // In strict_raw_comments, detect forbidden keywords as tokens (never substring).
        if (mode_ == LeanOracleMode::StrictRawComments) {
            // Resolve pending delimiter candidates first.
            if (pending_block_close_) {
                pending_block_close_ = false;
                if (c == '/') {
                    // "-/" closes one nesting level.
                    flush_ident();
                    if (status_ == OracleStatus::Dead) return;
                    if (block_comment_depth_ > 0) --block_comment_depth_;
                    if (block_comment_depth_ == 0) {
                        lex_ = LexState::Code;
                        line_start_ = false; // block comment is a token
                    }
                    return;
                }
                // '-' was just a plain dash (boundary), not '-/'.
                // c may itself start a new delimiter candidate (e.g. "--/" => second '-' is new close).
                if (c == '-') {
                    // previous '-' was plain; this '-' is a new close candidate.
                    // (the previous '-' was a non-ident boundary but we already flushed ident on it)
                    pending_block_close_ = true;
                    return;
                }
                // c is not '/' and not '-': process as normal comment char.
                if (is_ident_char(c)) {
                    if (!ident_active_) { ident_active_ = true; ident_.clear(); ident_at_line_start_ = false; }
                    ident_.push_back(c);
                } else {
                    flush_ident();
                }
                return;
            }
            if (pending_block_open_) {
                pending_block_open_ = false;
                if (c == '-') {
                    // nested /-
                    ++block_comment_depth_;
                    return;
                }
                // '/' was just a plain slash (boundary), not '/-'.
                // c may itself start a new delimiter candidate (e.g. "//-" => second '/' is new open).
                if (c == '/') {
                    pending_block_open_ = true;
                    return;
                }
                // c is not '-' and not '/': process as normal comment char.
                if (is_ident_char(c)) {
                    if (!ident_active_) { ident_active_ = true; ident_.clear(); ident_at_line_start_ = false; }
                    ident_.push_back(c);
                } else {
                    flush_ident();
                }
                return;
            }

            if (c == '-') {
                flush_ident();
                if (status_ == OracleStatus::Dead) return;
                pending_block_close_ = true;
                return;
            }
            if (c == '/') {
                flush_ident();
                if (status_ == OracleStatus::Dead) return;
                pending_block_open_ = true;
                return;
            }
            if (is_ident_char(c)) {
                if (!ident_active_) {
                    ident_active_ = true;
                    ident_.clear();
                    ident_at_line_start_ = false; // inside comment, not code line-start
                }
                ident_.push_back(c);
                return;
            }
            // Non-ident, non-delimiter boundary (whitespace, punctuation, newline, etc.)
            flush_ident();
            return;
        }

        // code_only: ignore comment content, just track nesting.
        if (pending_block_close_) {
            pending_block_close_ = false;
            if (c == '/') {
                if (block_comment_depth_ > 0) --block_comment_depth_;
                if (block_comment_depth_ == 0) {
                    lex_ = LexState::Code;
                    line_start_ = false; // comment was a token
                }
                return;
            }
            // '-' was plain; c may start a new close candidate.
            if (c == '-') { pending_block_close_ = true; return; }
            if (c == '/') { pending_block_open_ = true; return; } // unreachable (c=='/' handled above) but harmless
            return;
        }
        if (pending_block_open_) {
            pending_block_open_ = false;
            if (c == '-') {
                ++block_comment_depth_;
                return;
            }
            // '/' was plain; c may start a new open candidate.
            if (c == '/') { pending_block_open_ = true; return; }
            if (c == '-') { pending_block_close_ = true; return; } // unreachable (c=='-' handled above) but harmless
            return;
        }
        if (c == '-') { pending_block_close_ = true; return; }
        if (c == '/') { pending_block_open_ = true; return; }
        return;
    }

    void step_string(char c) {
        // Strings are ignored in both modes (ignore_string_literals=True default).
        // But we must lex them correctly so we don't leak string content into code.
        if (str_escape_) {
            str_escape_ = false;
            return;
        }
        if (c == '\\') {
            str_escape_ = true;
            return;
        }
        if (c == '"') {
            lex_ = LexState::Code;
            // string was a value/token; not at line start
            line_start_ = false;
            return;
        }
        // Any other char stays in string (including newline - Lean strings can span lines in some forms,
        // but being permissive is zero-FP safe: we just keep ignoring).
        return;
    }

private:
    LeanOracleMode mode_ = LeanOracleMode::CodeOnly;

    OracleStatus status_ = OracleStatus::ValidPrefix;
    int32_t first_bad_token_pos_ = -1;
    int64_t ban_token_id_ = -1;
    int32_t token_pos_ = 0;

    LexState lex_ = LexState::Code;
    std::string ident_;
    bool ident_at_line_start_ = false;
    bool ident_active_ = false;
    bool line_start_ = true;

    int block_comment_depth_ = 0;
    bool str_escape_ = false;
    bool pending_dash_ = false;        // saw '-' in code, maybe '--'
    bool pending_slash_ = false;       // saw '/' in code, maybe '/-'
    bool pending_block_close_ = false; // saw '-' in block comment, maybe '-/'
    bool pending_block_open_ = false;  // saw '/' in block comment, maybe '/-' nested
};

} // namespace hf::nemochonk::w133c
