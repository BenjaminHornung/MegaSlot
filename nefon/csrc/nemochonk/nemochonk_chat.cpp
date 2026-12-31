#include "nemochonk_chat.hpp"
#include "effort_log.hpp"
#include "nemochonk_omni_shm.hpp"   // Wave-56 Phase-A: typed content parts + media policy

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

namespace {

constexpr std::string_view kTagBos             = "<s>";
constexpr std::string_view kTagEos             = "</s>";
constexpr std::string_view kTagSysOpen         = "[SYSTEM_PROMPT]";
constexpr std::string_view kTagSysClose        = "[/SYSTEM_PROMPT]";
constexpr std::string_view kTagToolsOpen       = "[AVAILABLE_TOOLS]";
constexpr std::string_view kTagToolsClose      = "[/AVAILABLE_TOOLS]";
constexpr std::string_view kTagSettingsOpen    = "[MODEL_SETTINGS]";
constexpr std::string_view kTagSettingsClose   = "[/MODEL_SETTINGS]";
constexpr std::string_view kTagInstOpen        = "[INST]";
constexpr std::string_view kTagInstClose       = "[/INST]";
constexpr std::string_view kTagThinkOpen       = "[THINK]";
constexpr std::string_view kTagThinkClose      = "[/THINK]";
constexpr std::string_view kTagToolCalls       = "[TOOL_CALLS]";
constexpr std::string_view kTagArgs            = "[ARGS]";
constexpr std::string_view kTagToolResOpen     = "[TOOL_RESULTS]";
constexpr std::string_view kTagToolResClose    = "[/TOOL_RESULTS]";

std::string strip_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r')) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r')) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

std::string json_to_text(const nlohmann::json& v) {
    if (v.is_null()) return "";
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string acc;
        for (const auto& part : v) {
            if (part.is_string()) {
                acc += part.get<std::string>();
            } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                acc += part["text"].get<std::string>();
            }
        }
        return acc;
    }
    return v.dump();
}

// Wave-56 Phase-A: typed content walk. Pure text (string content, string parts, {"text"} parts)
// takes the exact legacy path above; media parts (image_url / input_audio / video_url /
// input_video_reference / inputs_embeds) are classified into OmniMediaPart records instead of
// being flattened away. An empty media log is Allow and hashes nothing (zero overhead). With
// media present the policy fails closed (NEFON_OMNI_ENABLE unset -> reject; set -> reject until
// Phase-B2 integrates eval_prefill_omni) so no request ever runs on placeholder embeddings.
std::string content_to_text(const nlohmann::json& v, size_t msg_index, omni::OmniRenderScope& scope) {
    omni::OmniMediaLog log;
    std::string text = omni::omni_content_to_text(v, msg_index, &log);
    if (log.has_media()) {
        scope.note(log);
        const omni::OmniMediaDecision d = omni::omni_decide_media(log);
        if (d.verdict != omni::OmniMediaVerdict::Allow) throw std::runtime_error(d.message);
    }
    return text;
}
// Reorder each consecutive run of `tool` messages to match the preceding assistant's
// `tool_calls` order by `tool_call_id == tool_calls[].id` when all IDs resolve.
nlohmann::json reorder_tool_results(
    const nlohmann::json& messages, std::vector<size_t>* original_indices = nullptr,
    const nlohmann::json* prior_assistant = nullptr) {
    nlohmann::json out = nlohmann::json::array();
    if (!messages.is_array()) return out;

    if (original_indices) original_indices->reserve(messages.size());
    auto append = [&](const nlohmann::json& message, size_t index) {
        out.push_back(message);
        if (original_indices) original_indices->push_back(index);
    };

    std::unordered_map<std::string, size_t> id_index;
    auto extract_id = [](const nlohmann::json& obj, const char* primary, const char* fallback) -> std::string {
        const nlohmann::json* v = nullptr;
        if (obj.contains(primary) && !obj[primary].is_null()) v = &obj[primary];
        else if (fallback && obj.contains(fallback) && !obj[fallback].is_null()) v = &obj[fallback];
        if (!v) return "";
        if (v->is_string()) return v->get<std::string>();
        return v->dump();
    };

    auto index_calls = [&](const nlohmann::json& m) {
        id_index.clear();
        if (!m.contains("tool_calls") || !m["tool_calls"].is_array()) return;
        const auto& tcs = m["tool_calls"];
        for (size_t pos = 0; pos < tcs.size(); ++pos) {
            if (!tcs[pos].is_object()) continue;
            std::string cid = extract_id(tcs[pos], "id", "call_id");
            if (!cid.empty()) id_index.emplace(std::move(cid), pos);
        }
    };
    if (prior_assistant) index_calls(*prior_assistant);
    const size_t n = messages.size();
    size_t i = 0;
    while (i < n) {
        const auto& m = messages[i];
        const std::string role = m.value("role", "");
        if (role == "assistant") {
            index_calls(m);
            append(m, i);
            ++i;
            continue;
        }
        if (role != "tool") {
            append(m, i);
            ++i;
            continue;
        }

        struct RunItem {
            size_t pos;
            size_t orig;
            const nlohmann::json* msg;
        };
        std::vector<RunItem> run;
        bool unresolved = false;
        while (i < n && messages[i].value("role", "") == "tool") {
            const auto& tm = messages[i];
            std::string cid = extract_id(tm, "tool_call_id", "id");
            auto it = cid.empty() ? id_index.end() : id_index.find(cid);
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back({0, i, &tm});
            } else {
                run.push_back({it->second, i, &tm});
            }
            ++i;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.orig < b.orig;
            });
        }
        for (const auto& item : run) {
            append(*item.msg, item.orig);
        }
    }
    return out;
}

std::string format_available_tools_json(const nlohmann::json& tools) {
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const auto& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        nlohmann::ordered_json fobj = nlohmann::ordered_json::object();
        fobj["name"] = fn.value("name", "");
        fobj["description"] = (fn.contains("description") && fn["description"].is_string())
            ? fn["description"].get<std::string>()
            : std::string("");
        if (fn.contains("parameters")) {
            fobj["parameters"] = nlohmann::ordered_json::parse(fn["parameters"].dump());
        } else {
            fobj["parameters"] = nlohmann::ordered_json::object();
        }
        nlohmann::ordered_json entry = nlohmann::ordered_json::object();
        entry["type"] = t.value("type", "function");
        entry["function"] = std::move(fobj);
        arr.push_back(std::move(entry));
    }
    return arr.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

// Find the end offset (exclusive) of a balanced JSON object/array starting at `start`
// (ignoring leading whitespace). Returns std::string::npos if incomplete or not starting with '{'/'['.
size_t find_balanced_json_end(std::string_view s, size_t start, size_t& out_json_start) {
    size_t i = start;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
        ++i;
    }
    if (i >= s.size() || (s[i] != '{' && s[i] != '[')) {
        return std::string::npos;
    }
    out_json_start = i;
    const char open_ch = s[i];
    const char close_ch = (open_ch == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    bool escape = false;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) {
                return i + 1;
            }
        }
    }
    return std::string::npos;
}

} // namespace

bool is_valid_tool_call_name(std::string_view name, const nlohmann::json* tools) {
    if (name.empty() || name.size() > 64 ||
        name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.:-")
            != std::string_view::npos) return false;
    if (!tools || tools->empty()) return true;
    for (const auto& tool : *tools) {
        const auto& fn = tool.contains("function") ? tool["function"] : tool;
        if (fn.contains("name") && fn["name"].is_string() &&
            fn["name"].get_ref<const std::string&>() == name) return true;
    }
    return false;
}

namespace {
// Legacy unclosed-THINK recovery is only safe at finish, for a complete call.
size_t unclosed_think_call(std::string_view text) {
    const size_t tc = text.find(kTagToolCalls);
    if (tc == text.npos) return text.npos;
    const size_t start = tc + kTagToolCalls.size();
    const size_t args = text.find(kTagArgs, start);
    if (args == text.npos || !is_valid_tool_call_name(text.substr(start, args - start), nullptr))
        return text.npos;
    size_t json = 0;
    const size_t end = find_balanced_json_end(text, args + kTagArgs.size(), json);
    return end != text.npos && text[json] == '{' && strip_ws(text.substr(end)).empty()
        ? tc : text.npos;
}

void strip_think_and_eos(std::string_view raw, std::string* out_reasoning, std::string& out_without_think) {
    out_without_think.clear();
    if (out_reasoning) out_reasoning->clear();

    // Strip trailing </s> if present
    while (raw.size() >= kTagEos.size() &&
           raw.compare(raw.size() - kTagEos.size(), kTagEos.size(), kTagEos) == 0) {
        raw.remove_suffix(kTagEos.size());
    }

    ThinkQuotedCloseGuard guard(think_quoted_close_guard_enabled());
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t o = raw.find(kTagThinkOpen, pos);
        if (o == std::string_view::npos) {
            out_without_think.append(raw.substr(pos));
            break;
        }
        out_without_think.append(raw.substr(pos, o - pos));
        const size_t body_start = o + kTagThinkOpen.size();
        guard.reset_context();
        size_t scan = body_start;
        size_t c = std::string_view::npos;
        while (scan < raw.size()) {
            const size_t cand = raw.find(kTagThinkClose, scan);
            if (cand == std::string_view::npos) break;
            const std::string_view seg = raw.substr(scan, cand - scan);
            if (guard.should_suppress_close_with_pending(seg)) {
                guard.observe_text(seg);
                guard.record_suppressed_close(kTagThinkClose);
                scan = cand + kTagThinkClose.size();
                continue;
            }
            guard.observe_text(seg);
            c = cand;
            break;
        }
        if (c == std::string_view::npos) {
            // Unclosed [THINK]: if [TOOL_CALLS] appeared without [/THINK], keep prose before
            // [TOOL_CALLS] in reasoning and preserve [TOOL_CALLS]... in body for tool parsing.
            const size_t offset = unclosed_think_call(raw.substr(body_start));
            if (offset != std::string_view::npos) {
                const size_t tc = body_start + offset;
                if (out_reasoning) {
                    if (!out_reasoning->empty()) out_reasoning->push_back('\n');
                    out_reasoning->append(raw.substr(body_start, tc - body_start));
                }
                out_without_think.append(raw.substr(tc));
                break;
            }
            // Normal unclosed [THINK] (e.g. max_tokens cutoff)
            if (out_reasoning) {
                if (!out_reasoning->empty()) out_reasoning->push_back('\n');
                out_reasoning->append(raw.substr(body_start));
            }
            break;
        }
        if (out_reasoning) {
            if (!out_reasoning->empty()) out_reasoning->push_back('\n');
            out_reasoning->append(raw.substr(body_start, c - body_start));
        }
        pos = c + kTagThinkClose.size();
    }
}

} // namespace

// ============================================================================
// Mistral5ChatEncoder
// ============================================================================

std::string Mistral5ChatEncoder::normalize_reasoning_effort(
    std::optional<bool> enable_thinking,
    const std::string& reasoning_effort,
    const std::string& default_effort
) {
    std::string re = reasoning_effort;
    if (re == "off")               re = "none";
    else if (re == "minimal")      re = "low";
    else if (re == "medium")       re = "high";
    else if (re == "xhigh")        re = "max";
    else if (re == "persistent" || re == "infinity" || re == "unlimited") re = "max";

    if (!re.empty() && re != "none" && re != "low" && re != "high" && re != "max") {
        throw std::runtime_error("Unsupported reasoning_effort: " + re);
    }

    if (enable_thinking.has_value() && !*enable_thinking) {
        return "none";
    }
    if (!re.empty()) {
        return re;
    }
    return default_effort.empty() ? std::string("high") : default_effort;
}

std::vector<EncodeSegment> Mistral5ChatEncoder::encode_segments(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts,
    size_t first_message
) const {
    const std::string eff = normalize_reasoning_effort(
        opts.enable_thinking, opts.reasoning_effort, tok_.default_reasoning_effort());

    // The anchor has already emitted BOS and settings. Only an independent
    // suffix (no tool-result run across the cut) can be rendered this way.
    size_t user_idx = 0;
    const nlohmann::json* prior_assistant = nullptr;
    for (size_t i = 0; i < first_message; ++i) {
        const auto& m = messages.at(i);
        if (m.value("role", "") == "user") ++user_idx;
        else if (m.value("role", "") == "assistant") prior_assistant = &m;
    }
    nlohmann::json msgs = nlohmann::json::array();
    if (messages.is_array()) {
        for (size_t i = first_message; i < messages.size(); ++i) {
            const auto& m = messages[i];
            nlohmann::json mc = m;
            if (!mc.contains("reasoning_content") && mc.contains("reasoning")) {
                mc["reasoning_content"] = mc["reasoning"];
            }
            msgs.push_back(std::move(mc));
        }
    }
    msgs = reorder_tool_results(msgs, nullptr, prior_assistant);

    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[static_cast<size_t>(i)].value("role", "") == "user") {
                last_user = i;
                break;
            }
        }
        for (int i = 0; i < last_user; ++i) {
            auto& msg = msgs[static_cast<size_t>(i)];
            if (msg.value("role", "") == "assistant") {
                msg["reasoning_content"] = "";
            }
        }
    }

    omni::OmniRenderScope omni_scope;   // Wave-56 Phase-A: outermost render publishes the media summary
    std::vector<EncodeSegment> segs;
    auto sp = [&](std::string_view t) {
        segs.push_back({std::string(t), true});
    };
    auto dt = [&](std::string_view t) {
        if (!t.empty()) {
            segs.push_back({std::string(t), false});
        }
    };

    // Mistral-5 v15 begins with <s>.
    if (!first_message) sp(kTagBos);

    const bool has_tools = tools.is_array() && !tools.empty();
    const bool use_effort_layout = !opts.effort_layout.empty();
    bool tools_and_settings_emitted = first_message != 0;
    auto emit_settings_block = [&](const std::string& effort_str) {
        sp(kTagSettingsOpen);
        dt("{\"reasoning_effort\": \"" + effort_str + "\"}");
        sp(kTagSettingsClose);
    };
    auto emit_tools_and_settings = [&]() {
        if (tools_and_settings_emitted) return;
        tools_and_settings_emitted = true;
        if (has_tools) {
            sp(kTagToolsOpen);
            dt(format_available_tools_json(tools));
            sp(kTagToolsClose);
        }
        const std::string hdr_eff = use_effort_layout
            ? std::string(effort_id_to_string(opts.effort_layout[0]))
            : eff;
        emit_settings_block(hdr_eff);
    };

    for (size_t msg_i = 0; msg_i < msgs.size(); ++msg_i) {
        const auto& m = msgs[msg_i];
        const std::string role = m.value("role", "");
        const std::string content = m.contains("content") ? content_to_text(m["content"], first_message + msg_i, omni_scope) : "";

        if (role == "system" || role == "developer") {
            sp(kTagSysOpen);
            dt(content);
            sp(kTagSysClose);
        } else if (role == "user") {
            emit_tools_and_settings();
            if (use_effort_layout && user_idx > 0 &&
                user_idx < opts.effort_layout.size() &&
                EffortLog::block_before(opts.effort_layout, user_idx)) {
                emit_settings_block(effort_id_to_string(opts.effort_layout[user_idx]));
            }
            ++user_idx;
            sp(kTagInstOpen);
            dt(content);
            sp(kTagInstClose);
        } else if (role == "assistant") {
            emit_tools_and_settings();
            const std::string reasoning = m.contains("reasoning_content")
                ? json_to_text(m["reasoning_content"])
                : "";
            if (!reasoning.empty()) {
                sp(kTagThinkOpen);
                dt(reasoning);
                sp(kTagThinkClose);
            }
            if (!content.empty()) {
                dt(content);
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string fn_name;
                    nlohmann::json args_raw;
                    if (tc.contains("function") && tc["function"].is_object()) {
                        fn_name = tc["function"].value("name", "");
                        if (tc["function"].contains("arguments")) args_raw = tc["function"]["arguments"];
                    } else {
                        fn_name = tc.value("name", "");
                        if (tc.contains("arguments")) args_raw = tc["arguments"];
                    }
                    std::string args_str;
                    if (args_raw.is_string()) {
                        args_str = args_raw.get<std::string>();
                        if (args_str.empty()) args_str = "{}";
                    } else if (args_raw.is_null()) {
                        args_str = "{}";
                    } else {
                        try {
                            auto ord = nlohmann::ordered_json::parse(args_raw.dump());
                            args_str = ord.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                        } catch (...) {
                            args_str = args_raw.dump();
                        }
                    }
                    sp(kTagToolCalls);
                    dt(fn_name);
                    sp(kTagArgs);
                    dt(args_str);
                }
            }
            sp(kTagEos);
        } else if (role == "tool") {
            emit_tools_and_settings();
            sp(kTagToolResOpen);
            dt(content);
            sp(kTagToolResClose);
        }
    }

    if (!tools_and_settings_emitted && opts.add_generation_prompt) {
        emit_tools_and_settings();
    }

    return segs;
}

std::vector<int64_t> Mistral5ChatEncoder::render_tokens(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts,
    size_t first_message
) const {
    const auto segs = encode_segments(messages, tools, opts, first_message);
    std::vector<int64_t> ids;
    for (const auto& seg : segs) {
        auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

std::vector<int64_t> Mistral5ChatEncoder::render_tokens_with_boundaries(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts,
    std::vector<int>* out_msg_end_tokens,
    int* out_tools_end_token
) const {
    if (out_msg_end_tokens) out_msg_end_tokens->clear();
    if (out_tools_end_token) *out_tools_end_token = 0;
    omni::OmniRenderScope omni_scope;   // Wave-56 Phase-A: outermost render publishes the media summary

    const std::string eff = normalize_reasoning_effort(
        opts.enable_thinking, opts.reasoning_effort, tok_.default_reasoning_effort());

    nlohmann::json msgs = nlohmann::json::array();
    if (messages.is_array()) {
        for (const auto& m : messages) {
            nlohmann::json mc = m;
            if (!mc.contains("reasoning_content") && mc.contains("reasoning")) {
                mc["reasoning_content"] = mc["reasoning"];
            }
            msgs.push_back(std::move(mc));
        }
    }
    std::vector<size_t> original_indices;
    msgs = reorder_tool_results(msgs, out_msg_end_tokens ? &original_indices : nullptr);

    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[static_cast<size_t>(i)].value("role", "") == "user") {
                last_user = i;
                break;
            }
        }
        for (int i = 0; i < last_user; ++i) {
            auto& msg = msgs[static_cast<size_t>(i)];
            if (msg.value("role", "") == "assistant") {
                msg["reasoning_content"] = "";
            }
        }
    }

    std::vector<int64_t> ids;
    auto push_seg = [&](std::string_view text, bool allow_special) {
        if (text.empty()) return;
        auto piece = tok_.tokenize_segment(text, allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    };

    push_seg(kTagBos, true);

    const bool has_tools = tools.is_array() && !tools.empty();
    const bool use_effort_layout = !opts.effort_layout.empty();
    bool tools_and_settings_emitted = false;
    auto push_settings_block = [&](const std::string& effort_str) {
        push_seg(kTagSettingsOpen, true);
        push_seg("{\"reasoning_effort\": \"" + effort_str + "\"}", false);
        push_seg(kTagSettingsClose, true);
    };
    auto emit_tools_and_settings = [&]() {
        if (tools_and_settings_emitted) return;
        tools_and_settings_emitted = true;
        if (has_tools) {
            push_seg(kTagToolsOpen, true);
            push_seg(format_available_tools_json(tools), false);
            push_seg(kTagToolsClose, true);
            if (out_tools_end_token) *out_tools_end_token = static_cast<int>(ids.size());
        }
        const std::string hdr_eff = use_effort_layout
            ? std::string(effort_id_to_string(opts.effort_layout[0]))
            : eff;
        push_settings_block(hdr_eff);
    };

    size_t user_idx = 0;
    if (out_msg_end_tokens) out_msg_end_tokens->resize(msgs.size());
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = m.value("role", "");
        const std::string content = m.contains("content") ? content_to_text(m["content"], i, omni_scope) : "";

        if (role == "system" || role == "developer") {
            push_seg(kTagSysOpen, true);
            push_seg(content, false);
            push_seg(kTagSysClose, true);
        } else if (role == "user") {
            emit_tools_and_settings();
            if (use_effort_layout && user_idx > 0 &&
                user_idx < opts.effort_layout.size() &&
                EffortLog::block_before(opts.effort_layout, user_idx)) {
                push_settings_block(effort_id_to_string(opts.effort_layout[user_idx]));
            }
            ++user_idx;
            push_seg(kTagInstOpen, true);
            push_seg(content, false);
            push_seg(kTagInstClose, true);
        } else if (role == "assistant") {
            emit_tools_and_settings();
            const std::string reasoning = m.contains("reasoning_content")
                ? json_to_text(m["reasoning_content"])
                : "";
            if (!reasoning.empty()) {
                push_seg(kTagThinkOpen, true);
                push_seg(reasoning, false);
                push_seg(kTagThinkClose, true);
            }
            if (!content.empty()) {
                push_seg(content, false);
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string fn_name;
                    nlohmann::json args_raw;
                    if (tc.contains("function") && tc["function"].is_object()) {
                        fn_name = tc["function"].value("name", "");
                        if (tc["function"].contains("arguments")) args_raw = tc["function"]["arguments"];
                    } else {
                        fn_name = tc.value("name", "");
                        if (tc.contains("arguments")) args_raw = tc["arguments"];
                    }
                    std::string args_str;
                    if (args_raw.is_string()) {
                        args_str = args_raw.get<std::string>();
                        if (args_str.empty()) args_str = "{}";
                    } else if (args_raw.is_null()) {
                        args_str = "{}";
                    } else {
                        try {
                            auto ord = nlohmann::ordered_json::parse(args_raw.dump());
                            args_str = ord.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                        } catch (...) {
                            args_str = args_raw.dump();
                        }
                    }
                    push_seg(kTagToolCalls, true);
                    push_seg(fn_name, false);
                    push_seg(kTagArgs, true);
                    push_seg(args_str, false);
                }
            }
            push_seg(kTagEos, true);
        } else if (role == "tool") {
            emit_tools_and_settings();
            push_seg(kTagToolResOpen, true);
            push_seg(content, false);
            push_seg(kTagToolResClose, true);
        }
        if (out_msg_end_tokens) {
            // Cache control indices refer to the messages before tool-result reordering.
            (*out_msg_end_tokens)[original_indices[i]] = static_cast<int>(ids.size());
        }
    }

    if (!tools_and_settings_emitted && opts.add_generation_prompt) {
        emit_tools_and_settings();
    }
    return ids;
}

size_t Mistral5ChatEncoder::system_prefix_len(const int64_t* ids, size_t n) const {
    if (!ids || n == 0) return 0;
    size_t pos = 0;
    if (ids[pos] == tok_.bos_token_id()) {
        ++pos;
    }

    const int64_t sys_o  = tok_.system_prompt_open_id();
    const int64_t sys_c  = tok_.system_prompt_close_id();
    const int64_t tool_o = tok_.available_tools_open_id();
    const int64_t tool_c = tok_.available_tools_close_id();
    const int64_t ms_o   = tok_.model_settings_open_id();
    const int64_t ms_c   = tok_.model_settings_close_id();

    while (pos < n) {
        int64_t close_id = -1;
        if (ids[pos] == sys_o) close_id = sys_c;
        else if (ids[pos] == tool_o) close_id = tool_c;
        else if (ids[pos] == ms_o) close_id = ms_c;
        else break;

        const int64_t* e = std::find(ids + pos + 1, ids + n, close_id);
        if (e == ids + n) break;
        pos = static_cast<size_t>(e - ids) + 1;
    }
    return pos;
}

size_t Mistral5ChatEncoder::system_prefix_len(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts
) const {
    const auto ids = render_tokens(messages, tools, opts);
    return system_prefix_len(ids.data(), ids.size());
}

// ============================================================================
// Mistral5StreamParser
// ============================================================================

Mistral5StreamParser::Mistral5StreamParser(bool start_in_think)
    : state_(start_in_think ? State::InThink : State::Init),
      quoted_close_guard_(think_quoted_close_guard_enabled()) {}

void Mistral5StreamParser::reset(bool start_in_think) {
    state_ = start_in_think ? State::InThink : State::Init;
    buf_.clear();
    quoted_close_guard_.reset(think_quoted_close_guard_enabled());
}

void Mistral5StreamParser::set_quoted_close_guard_enabled(bool enabled) noexcept {
    quoted_close_guard_.reset(enabled);
}

bool Mistral5StreamParser::quoted_close_guard_enabled() const noexcept {
    return quoted_close_guard_.enabled();
}

int Mistral5StreamParser::suppressed_quoted_close_count() const noexcept {
    return quoted_close_guard_.suppressed_count();
}

size_t Mistral5StreamParser::safe_close_prefix_len(std::string_view s) {
    size_t best_hold = 0;
    for (std::string_view tag : {kTagThinkClose, kTagToolCalls}) {
        for (size_t k = std::min(tag.size() - 1, s.size()); k >= 1; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
                if (k > best_hold) best_hold = k;
                break;
            }
        }
    }
    return s.size() - best_hold;
}

std::pair<std::string, std::string> Mistral5StreamParser::feed(std::string_view delta) {
    std::string out_reasoning;
    std::string out_content;
    if (delta.empty()) return {out_reasoning, out_content};

    buf_.append(delta.data(), delta.size());

    while (!buf_.empty()) {
        if (state_ == State::Init) {
            size_t ws = 0;
            while (ws < buf_.size() &&
                   (buf_[ws] == ' ' || buf_[ws] == '\t' || buf_[ws] == '\r' || buf_[ws] == '\n')) {
                ++ws;
            }
            if (ws == buf_.size()) {
                // Only leading whitespace so far; hold until non-whitespace arrives so
                // leading whitespace before "[THINK]" does not miss the think block.
                break;
            }
            const std::string_view tail(buf_.data() + ws, buf_.size() - ws);
            if (tail.size() >= kTagThinkOpen.size()) {
                if (tail.compare(0, kTagThinkOpen.size(), kTagThinkOpen) == 0) {
                    buf_.erase(0, ws + kTagThinkOpen.size());
                    state_ = State::InThink;
                    quoted_close_guard_.reset_context();
                    continue;
                }
                state_ = State::InContent;
                continue;
            }
            // Non-whitespace tail is shorter than "[THINK]"; hold only while it is a strict prefix.
            if (kTagThinkOpen.compare(0, tail.size(), tail) == 0) {
                break;
            }
            state_ = State::InContent;
            continue;
        }

        if (state_ == State::InThink) {
            size_t close_pos = buf_.find(kTagThinkClose);
            if (close_pos != std::string::npos) {
                const std::string_view prefix(buf_.data(), close_pos);
                if (quoted_close_guard_.should_suppress_close_with_pending(prefix)) {
                    out_reasoning.append(buf_, 0, close_pos + kTagThinkClose.size());
                    quoted_close_guard_.observe_text(prefix);
                    quoted_close_guard_.record_suppressed_close(kTagThinkClose);
                    buf_.erase(0, close_pos + kTagThinkClose.size());
                    continue;
                }
                out_reasoning.append(buf_, 0, close_pos);
                quoted_close_guard_.observe_text(prefix);
                buf_.erase(0, close_pos + kTagThinkClose.size());
                state_ = State::InContent;
                continue;
            }
            size_t safe = safe_close_prefix_len(buf_);
            // Hold a possible unclosed-THINK call, but stream quoted markers as reasoning.
            const size_t tc = buf_.find(kTagToolCalls);
            if (tc != std::string::npos) {
                const auto tail = std::string_view(buf_).substr(tc + kTagToolCalls.size());
                const auto bracket = tail.find('[');
                const auto name = tail.substr(0, bracket);
                if (tail.empty() || (is_valid_tool_call_name(name, nullptr) &&
                    (bracket == tail.npos || tail.substr(bracket).starts_with(kTagArgs) ||
                     kTagArgs.starts_with(tail.substr(bracket))))) {
                    safe = tc;
                }
            }
            if (safe > 0) {
                quoted_close_guard_.observe_text(std::string_view(buf_.data(), safe));
                out_reasoning.append(buf_, 0, safe);
                buf_.erase(0, safe);
            }
            break;
        }

        // State::InContent
        out_content.append(buf_);
        buf_.clear();
        break;
    }

    return {out_reasoning, out_content};
}

std::pair<std::string, std::string> Mistral5StreamParser::feed_token(
    int64_t token_id,
    const TekkenTokenizer& tok
) {
    if (token_id == tok.eos_token_id()) {
        return {};
    }
    if (token_id == tok.think_open_id()) {
        return feed(kTagThinkOpen);
    }
    if (token_id == tok.think_close_id()) {
        if (state_ != State::InThink && quoted_close_guard_.should_suppress_stray_close()) {
            return {};
        }
        return feed(kTagThinkClose);
    }
    return feed(tok.decode_one(token_id, /*skip_special_tokens=*/false));
}

std::string Mistral5StreamParser::decode_tokens_with_think_guard(
    const TekkenTokenizer& tok,
    const std::vector<int64_t>& gen_ids,
    std::string_view prefill_forced_prefix
) {
    if (!think_quoted_close_guard_enabled()) {
        return std::string(prefill_forced_prefix) + tok.decode(gen_ids, /*skip_special_tokens=*/false);
    }
    enum class DecodeState : uint8_t { Init = 0, InThink = 1, InContent = 2 };
    DecodeState st = DecodeState::Init;
    ThinkQuotedCloseGuard guard(true);
    std::string out(prefill_forced_prefix);
    {
        size_t ws = 0;
        while (ws < prefill_forced_prefix.size() &&
               (prefill_forced_prefix[ws] == ' ' || prefill_forced_prefix[ws] == '\t' ||
                prefill_forced_prefix[ws] == '\r' || prefill_forced_prefix[ws] == '\n')) {
            ++ws;
        }
        const std::string_view tail = prefill_forced_prefix.substr(ws);
        if (tail.starts_with(kTagThinkOpen)) {
            st = DecodeState::InThink;
            guard.reset_context();
            const std::string_view after_open = tail.substr(kTagThinkOpen.size());
            size_t scan = 0;
            while (scan < after_open.size()) {
                const size_t cand = after_open.find(kTagThinkClose, scan);
                if (cand == std::string_view::npos) {
                    guard.observe_text(after_open.substr(scan));
                    break;
                }
                const std::string_view seg = after_open.substr(scan, cand - scan);
                if (guard.should_suppress_close_with_pending(seg)) {
                    guard.observe_text(seg);
                    guard.record_suppressed_close(kTagThinkClose);
                    scan = cand + kTagThinkClose.size();
                    continue;
                }
                guard.observe_text(seg);
                st = DecodeState::InContent;
                break;
            }
        } else if (!tail.empty()) {
            st = DecodeState::InContent;
        }
    }
    const int64_t open_id = tok.think_open_id();
    const int64_t close_id = tok.think_close_id();
    for (int64_t tid : gen_ids) {
        if (close_id >= 0 && tid == close_id) {
            if (st != DecodeState::InThink) {
                continue;
            }
            const std::string piece = tok.decode_one(tid, /*skip_special_tokens=*/false);
            if (guard.should_suppress_close()) {
                guard.record_suppressed_close(piece);
            } else {
                st = DecodeState::InContent;
            }
            out += piece;
            continue;
        }
        const std::string piece = tok.decode_one(tid, /*skip_special_tokens=*/false);
        if (open_id >= 0 && tid == open_id && st != DecodeState::InThink) {
            st = DecodeState::InThink;
            guard.reset_context();
            out += piece;
            continue;
        }
        if (st == DecodeState::Init) {
            for (char c : piece) {
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                    st = DecodeState::InContent;
                    break;
                }
            }
        } else if (st == DecodeState::InThink) {
            guard.observe_text(piece);
        }
        out += piece;
    }
    return out;
}

std::pair<std::string, std::string> Mistral5StreamParser::finish() {
    std::string out_reasoning;
    std::string out_content;
    if (!buf_.empty()) {
        if (state_ == State::InThink) {
            const size_t tc = unclosed_think_call(buf_);
            out_reasoning = buf_.substr(0, tc);
            if (tc != std::string::npos) out_content = buf_.substr(tc);
        } else {
            out_content = std::move(buf_);
        }
        buf_.clear();
    }
    return {out_reasoning, out_content};
}

void parse_mistral5_response(
    const std::string& raw_text,
    std::string& out_reasoning,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    const std::string& id_prefix,
    const nlohmann::json* tools
) {
    out_tool_calls = nlohmann::json::array();
    out_clean_content.clear();
    out_reasoning.clear();

    // Detect whether the raw response ended with an explicit EOS token before stripping </s>.
    // A bare "[TOOL_CALLS]name[ARGS]" followed by explicit </s> (or by another [TOOL_CALLS])
    // is a complete zero-arg tool call; without </s> at EOF it is a truncated tail and must be dropped.
    bool ended_with_eos = false;
    {
        std::string_view sv(raw_text);
        if (sv.size() >= kTagEos.size() &&
            sv.compare(sv.size() - kTagEos.size(), kTagEos.size(), kTagEos) == 0) {
            ended_with_eos = true;
        }
    }

    std::string body;
    strip_think_and_eos(raw_text, &out_reasoning, body);
    out_reasoning = strip_ws(out_reasoning);

    size_t pos = 0;
    int call_idx = 0;
    while (pos < body.size()) {
        size_t tc_pos = body.find(kTagToolCalls, pos);
        if (tc_pos == std::string::npos) {
            out_clean_content.append(body, pos, body.size() - pos);
            break;
        }
        out_clean_content.append(body, pos, tc_pos - pos);

        const size_t name_start = tc_pos + kTagToolCalls.size();
        const size_t next_tc = body.find(kTagToolCalls, name_start);
        const size_t args_tag = body.find(kTagArgs, name_start);
        const size_t name_end = std::min(next_tc, args_tag);
        const std::string fn_name = body.substr(name_start, name_end - name_start);
        if (!is_valid_tool_call_name(fn_name, tools)) {
            // Preserve prose and resynchronize without counting a bogus zero-arg call.
            pos = name_start;
            if (args_tag < next_tc) {
                // A quoted marker inside rejected arguments is not another call.
                size_t start = 0;
                const size_t end = find_balanced_json_end(body, args_tag + kTagArgs.size(), start);
                if (end != std::string::npos) {
                    out_clean_content.append(body, name_start, end - name_start);
                    pos = end;
                }
            }
            continue;
        }
        if (args_tag == std::string::npos || next_tc < args_tag) {
            if (next_tc != std::string::npos || ended_with_eos) {
                out_tool_calls.push_back({
                    {"id", id_prefix + std::to_string(++call_idx)},
                    {"type", "function"},
                    {"function", {{"name", fn_name}, {"arguments", "{}"}}}
                });
            }
            pos = next_tc;
            continue;
        }
        const size_t args_start = args_tag + kTagArgs.size();

        size_t json_start = 0;
        size_t json_end = find_balanced_json_end(body, args_start, json_start);
        if (json_end == std::string::npos) {
            // Empty arguments are valid ONLY when closed by a following [TOOL_CALLS] or explicit </s>.
            // A stream cut right after [ARGS] (without </s>) or mid-JSON is a truncated tail -> drop cleanly.
            size_t next_tc = body.find(kTagToolCalls, args_start);
            std::string tail = strip_ws(
                std::string_view(body).substr(args_start,
                    next_tc == std::string::npos ? std::string_view::npos : next_tc - args_start));
            if (tail.empty() &&
                (next_tc != std::string::npos || ended_with_eos)) {
                out_tool_calls.push_back({
                    {"id", id_prefix + std::to_string(++call_idx)},
                    {"type", "function"},
                    {"function", {
                        {"name", fn_name},
                        {"arguments", "{}"}
                    }}
                });
                pos = (next_tc == std::string::npos) ? body.size() : next_tc;
                continue;
            }
            // Truncated [TOOL_CALLS]... tail -> drop cleanly (no bogus {} call, no raw leak).
            break;
        }

        std::string json_slice = body.substr(json_start, json_end - json_start);
        bool valid = false;
        std::string normalized_args;
        try {
            auto parsed = nlohmann::ordered_json::parse(json_slice);
            if (!parsed.is_object()) {
                out_clean_content += "\nTool call rejected: arguments must be a JSON object.\n";
                pos = json_end;
                continue;
            }
            normalized_args = parsed.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
            valid = true;
        } catch (...) {
            valid = false;
        }

        if (valid) {
            out_tool_calls.push_back({
                {"id", id_prefix + std::to_string(++call_idx)},
                {"type", "function"},
                {"function", {
                    {"name", fn_name},
                    {"arguments", normalized_args}
                }}
            });
            pos = json_end;
        } else {
            // Malformed / unparseable [TOOL_CALLS] block -> drop tail cleanly (never leak raw markup).
            break;
        }
    }

    out_clean_content = strip_ws(out_clean_content);
}

void Mistral5StreamParser::parse_tool_calls(
    const std::string& content, std::string& clean, nlohmann::json& calls,
    const nlohmann::json& tools, const std::string& prefix) {
    std::string reasoning;
    parse_mistral5_response(content, reasoning, clean, calls, prefix, &tools);
}

void Mistral5StreamParser::parse_response(
    const std::string& raw, std::string& reasoning, std::string& clean,
    nlohmann::json& calls, const std::string& prefix) {
    parse_mistral5_response(raw, reasoning, clean, calls, prefix, nullptr);
}

} // namespace nemochonk
} // namespace hf
