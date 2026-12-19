#include "inkling2_config.hpp"
#include "muse_glimmer_chat.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace hf::muse_glimmer;

int main() {
    // 1. Basic prompt formatting + reasoning_effort mapping
    {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "system"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", "Hello <|world|>"}}
        });
        const std::string p = format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "medium", true);
        assert(p.find("<|begin_of_text|>") == 0);
        assert(p.find("Reasoning strength: 32.") != std::string::npos);
        assert(p.find("Be concise.") != std::string::npos);
        assert(p.find("<|start|>user<|message|>Hello < |world|><|eot|>") != std::string::npos);
        assert(p.ends_with("<|start|>assistant"));
    }

    // 2. Tool definitions + tool_calls + tool output formatting
    {
        nlohmann::json tools = nlohmann::json::array({{
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Get weather"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"city", {{"type", "string"}}}}}
                }}
            }}
        }});
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "user"}, {"content", "Weather in Paris?"}},
            {{"role", "assistant"}, {"tool_calls", nlohmann::json::array({{
                {"id", "c1"},
                {"type", "function"},
                {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"Paris\"}"}}}
            }})}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "Sunny, 22C"}}
        });
        const std::string p = format_muse_glimmer_chat_prompt(msgs, tools, "high", true);
        assert(p.find("Reasoning strength: 256.") != std::string::npos);
        assert(p.find("get_weather(\"Get weather\")") != std::string::npos);
        assert(p.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>") != std::string::npos);
        assert(p.find("<atem:parameter name=\"city\">Paris</atem:parameter>") != std::string::npos);
        assert(p.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nSunny, 22C\n</tool_output><|eot|>") != std::string::npos);
    }

    // 3. Response parser: reasoning + user content + tool_calls
    {
        const std::string raw =
            " to=self<|message|>Let me check.<|eom|>"
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.reasoning_content == "Let me check.");
        assert(parsed.content.empty());
        assert(parsed.tool_calls.size() == 1);
        assert(parsed.tool_calls[0]["function"]["name"] == "get_weather");
        const auto args = nlohmann::json::parse(parsed.tool_calls[0]["function"]["arguments"].get<std::string>());
        assert(args["city"] == "Paris");
        assert(args["days"] == "3");
    }

    {
        const std::string raw =
            " to=self<|message|>Thinking...<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.reasoning_content == "Thinking...");
        assert(parsed.content == "The answer is 42.");
        assert(parsed.tool_calls.empty());
    }

    // Streaming partial header & partial <atem:function_calls suppression
    {
        for (const std::string& partial : {" to", " to=", " to=self", "<|start|>assistant to=self"}) {
            const auto p = parse_muse_glimmer_response(partial);
            if (!p.content.empty()) {
                std::fprintf(stderr, "FAIL partial header leaked into content: '%s'\n", p.content.c_str());
                return 1;
            }
        }
        const auto p_xml = parse_muse_glimmer_response(" to=self<|message|>Checking<atem:function_calls");
        if (p_xml.reasoning_content != "Checking" || !p_xml.content.empty()) {
            std::fprintf(stderr, "FAIL partial <atem: leaked: reasoning='%s' content='%s'\n",
                         p_xml.reasoning_content.c_str(), p_xml.content.c_str());
            return 1;
        }
        const auto p_user = parse_muse_glimmer_response(" to=user<|message|>Hello<atem");
        if (p_user.content != "Hello") {
            std::fprintf(stderr, "FAIL partial <atem tail in user content: '%s'\n", p_user.content.c_str());
            return 1;
        }
    }

    // 4. Optional real model directory detection if present
    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-GGUF";
    if (std::filesystem::exists(model_dir)) {
        const auto arch = hf::detect_model_arch(model_dir);
        assert(arch == hf::ModelArch::MuseGlimmer);
    }

    // 6. Anthropic-style tool definition with input_schema (no OpenAI wrapper)
    {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "user"}, {"content", "check"}}
        });
        nlohmann::json tools = nlohmann::json::array({
            {
                {"name", "read"},
                {"description", "Read a file"},
                {"input_schema", {
                    {"type", "object"},
                    {"properties", {{"path", {{"type", "string"}}}}}
                }}
            }
        });
        const std::string prompt = format_muse_glimmer_chat_prompt(msgs, tools, "medium", true);
        assert(prompt.find("read(\"Read a file\"): ") != std::string::npos);
        assert(prompt.find("\"path\"") != std::string::npos);
    }

    std::printf("[test_muse_glimmer_chat] ALL PASSED\n");
    return 0;
}
