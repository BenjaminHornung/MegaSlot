#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json.hpp"
#include "tekken_tokenizer.hpp"

namespace hf {
namespace nemochonk {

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
};

} // namespace nemochonk
} // namespace hf
