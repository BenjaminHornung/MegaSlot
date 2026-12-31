#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "env_compat.hpp"
#include "json.hpp"
#include "tekken_tokenizer.hpp"

namespace hf {
namespace nemochonk {

// Runtime switch for quoted [/THINK] mention guard and stray special [/THINK] suppression.
// Defaults to enabled ("1"); set to "0"/"false"/"off"/"no" to restore legacy behavior.
inline bool think_quoted_close_guard_enabled() noexcept {
    const char* v = hf::env::get("NEFON_THINK_QUOTED_CLOSE_GUARD");
    if (!v || v[0] == '\0') return true;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            unsigned char ca = static_cast<unsigned char>(*a++);
            unsigned char cb = static_cast<unsigned char>(*b++);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) {
        return false;
    }
    return true;
}

// Tracks the current reasoning line tail (O(1) bounded memory) to distinguish inline quoted
// [/THINK] mentions (e.g. [THINK]/[/THINK], `[/THINK]`, emit "[/THINK]") from real closes,
// capped per turn so a pathological model can never remain trapped in thinking mode.
class ThinkQuotedCloseGuard {
public:
    static constexpr int kMaxSuppressedPerTurn = 8;
    static constexpr size_t kTailCap = 64;

    explicit ThinkQuotedCloseGuard(bool enabled = think_quoted_close_guard_enabled()) noexcept
        : enabled_(enabled) {}

    bool enabled() const noexcept { return enabled_; }
    int suppressed_count() const noexcept { return suppressed_count_; }

    void reset(bool enabled = think_quoted_close_guard_enabled()) noexcept {
        enabled_ = enabled;
        suppressed_count_ = 0;
        reset_context();
    }

    // Clear per-line suffix state while preserving the per-turn suppression counter.
    void reset_context() noexcept {
        tail_.clear();
        line_backticks_ = 0;
        line_truncated_ = false;
    }

    void observe_text(std::string_view text) noexcept {
        if (text.empty()) return;
        observe_into(tail_, line_backticks_, line_truncated_, text);
    }

    bool should_suppress_stray_close() const noexcept {
        return enabled_;
    }

    bool should_suppress_close() const noexcept {
        if (!enabled_ || suppressed_count_ >= kMaxSuppressedPerTurn) return false;
        return is_quoted_suffix(tail_, line_backticks_, line_truncated_);
    }

    // Evaluate whether a [/THINK] immediately after `pending` (not yet observed) is quoted.
    bool should_suppress_close_with_pending(std::string_view pending) const noexcept {
        if (!enabled_ || suppressed_count_ >= kMaxSuppressedPerTurn) return false;
        if (pending.empty()) {
            return is_quoted_suffix(tail_, line_backticks_, line_truncated_);
        }
        std::string tmp_tail = tail_;
        size_t tmp_bt = line_backticks_;
        bool tmp_trunc = line_truncated_;
        observe_into(tmp_tail, tmp_bt, tmp_trunc, pending);
        return is_quoted_suffix(tmp_tail, tmp_bt, tmp_trunc);
    }

    void record_suppressed_close(std::string_view close_tag = "[/THINK]") noexcept {
        ++suppressed_count_;
        observe_text(close_tag);
    }

    static bool is_quoted_suffix(
        std::string_view line_tail,
        size_t line_backticks,
        bool line_truncated = false) noexcept
    {
        // Rule 1: tag-pair mention ending with '/' preceded by [THINK], THINK], or [THINK.
        std::string_view t = line_tail;
        while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) {
            t.remove_suffix(1);
        }
        if (!t.empty() && t.back() == '/') {
            std::string_view before = t;
            before.remove_suffix(1);
            while (!before.empty() && (before.back() == ' ' || before.back() == '\t')) {
                before.remove_suffix(1);
            }
            if (ends_with(before, "[THINK]") ||
                ends_with(before, "THINK]") ||
                ends_with(before, "[THINK")) {
                return true;
            }
        }

        // Rule 2: single opening backtick when current line has an odd number of backticks.
        // Skip multi-backtick sequences (e.g. closing ``` code fences).
        if (!line_tail.empty() && line_tail.back() == '`' &&
            (line_tail.size() < 2 || line_tail[line_tail.size() - 2] != '`') &&
            (line_backticks % 2 == 1)) {
            return true;
        }

        // Rule 3: opening quote ('"' or '\'') after whitespace, '(', ':', '=', or start-of-line.
        if (!line_tail.empty() && (line_tail.back() == '"' || line_tail.back() == '\'')) {
            if (line_tail.size() == 1 && !line_truncated) {
                return true;
            }
            if (line_tail.size() >= 2) {
                const char prev = line_tail[line_tail.size() - 2];
                if (prev == ' ' || prev == '\t' || prev == '(' || prev == ':' || prev == '=') {
                    return true;
                }
            }
        }

        return false;
    }

private:
    static bool ends_with(std::string_view s, std::string_view suffix) noexcept {
        return s.size() >= suffix.size() &&
               s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    static void observe_into(
        std::string& tail,
        size_t& backticks,
        bool& truncated,
        std::string_view text) noexcept
    {
        for (char c : text) {
            if (c == '\n' || c == '\r') {
                tail.clear();
                backticks = 0;
                truncated = false;
                continue;
            }
            if (c == '`') ++backticks;
            tail.push_back(c);
            if (tail.size() > kTailCap) {
                tail.erase(0, tail.size() - kTailCap);
                truncated = true;
            }
        }
    }

    bool enabled_ = true;
    int suppressed_count_ = 0;
    std::string tail_;
    size_t line_backticks_ = 0;
    bool line_truncated_ = false;
};

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
};

struct ChatEncodeOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking = std::nullopt;
    std::string reasoning_effort; // "", "none"/"off", "low"/"minimal", "high"/"medium", "max"/"xhigh"
    bool preserve_thinking = true;
    // Design C: optional per-user-message effort layout (0=none, 1=low, 2=high, 3=max).
    // Empty = legacy single [MODEL_SETTINGS] header.
    std::vector<uint8_t> effort_layout;
};

// Pure C++20 Mistral-5 v15 chat serializer (matching mistral-common InstructTokenizerV15).
class Mistral5ChatEncoder {
public:
    explicit Mistral5ChatEncoder(const TekkenTokenizer& tok) : tok_(tok) {}

    // Normalize OpenAI/Nefon reasoning controls into Mistral-5 v15 values:
    // {"none", "low", "high", "max"}.
    static std::string normalize_reasoning_effort(
        std::optional<bool> enable_thinking,
        const std::string& reasoning_effort,
        const std::string& default_effort = "high");

    std::vector<EncodeSegment> encode_segments(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {},
        size_t first_message = 0) const;

    std::vector<int64_t> render_tokens(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {},
        size_t first_message = 0) const;

    // Render tokens while recording exact token end-offsets for each message
    // (`out_msg_end_tokens[i]`) and for the `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`
    // + `[MODEL_SETTINGS]...[/MODEL_SETTINGS]` prefix (`out_tools_end_token`).
    std::vector<int64_t> render_tokens_with_boundaries(
        const nlohmann::json& messages,
        const nlohmann::json& tools,
        const ChatEncodeOptions& opts,
        std::vector<int>* out_msg_end_tokens,
        int* out_tools_end_token = nullptr) const;

    // Shared prefix length in tokens across <s> + [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
    // + [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] + [MODEL_SETTINGS]...[/MODEL_SETTINGS],
    // stopping before the first [INST] user turn.
    size_t system_prefix_len(const int64_t* ids, size_t n) const;
    size_t system_prefix_len(const std::vector<int64_t>& ids) const {
        return system_prefix_len(ids.data(), ids.size());
    }
    size_t system_prefix_len(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {}) const;

private:
    const TekkenTokenizer& tok_;
};

// Incremental [THINK]...[/THINK] reasoning stream parser (port of mistral.rs)
// plus completed [TOOL_CALLS]name[ARGS]{...} extraction for Mistral-5 v15.
class Mistral5StreamParser {
public:
    explicit Mistral5StreamParser(bool start_in_think = false);

    // Feed decoded delta (decoded with skip_special_tokens=false so [THINK]/[/THINK]
    // control tokens are preserved). Returns {reasoning_delta, content_delta}.
    std::pair<std::string, std::string> feed(std::string_view delta);

    // Feed a single generated token ID directly.
    std::pair<std::string, std::string> feed_token(int64_t token_id, const TekkenTokenizer& tok);

    // Flush any held tail at end of generation.
    std::pair<std::string, std::string> finish();

    void reset(bool start_in_think = false);

    // Override or inspect the quoted [/THINK] guard state (default follows NEFON_THINK_QUOTED_CLOSE_GUARD).
    void set_quoted_close_guard_enabled(bool enabled) noexcept;
    bool quoted_close_guard_enabled() const noexcept;
    int suppressed_quoted_close_count() const noexcept;

    // Decode generated token IDs for non-streaming response parsing while suppressing stray
    // special [/THINK] tokens outside [THINK] and tracking quoted [/THINK] mentions inside [THINK].
    static std::string decode_tokens_with_think_guard(
        const TekkenTokenizer& tok,
        const std::vector<int64_t>& gen_ids,
        std::string_view prefill_forced_prefix = {});

    // Extract [TOOL_CALLS]name[ARGS]{...} from completed output into OpenAI tool_calls JSON array
    // and return clean content without [THINK]...[/THINK] or [TOOL_CALLS]... envelopes.
    static void parse_tool_calls(
        const std::string& content_raw,
        std::string& out_clean_content,
        nlohmann::json& out_tool_calls,
        const nlohmann::json& tools = nlohmann::json::array(),
        const std::string& id_prefix = "call_");

    // Full non-streaming response parser: extracts reasoning, clean content, and tool_calls.
    static void parse_response(
        const std::string& raw_text,
        std::string& out_reasoning,
        std::string& out_clean_content,
        nlohmann::json& out_tool_calls,
        const std::string& id_prefix = "call_");

private:
    enum class State : uint8_t {
        Init      = 0,
        InThink   = 1,
        InContent = 2,
    };

    static size_t safe_close_prefix_len(std::string_view s);

    State state_ = State::Init;
    std::string buf_;
    ThinkQuotedCloseGuard quoted_close_guard_;
};

} // namespace nemochonk
} // namespace hf
