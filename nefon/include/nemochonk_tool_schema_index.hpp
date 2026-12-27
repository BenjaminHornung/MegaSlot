#pragma once
// Clean-room atomic tool-schema parser, compact [Tool Directory] builder, BM25+MMR
// schema selector, and pin-position sampler for large agentic system prompts
// (<tools>, OpenAI JSON, Anthropic, MCP, Gemini).
//
// Zero external dependencies (C++20 STL + nemochonk_2pass_prefill.hpp).
// Opt-in runtime gate: NEFON_ATOMIC_TOOL_PIN=1 (or true / on).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nemochonk_2pass_prefill.hpp"

namespace hf::nemochonk::tool_pin {

inline bool atomic_tool_schema_enabled() noexcept {
    const char* s = std::getenv("NEFON_ATOMIC_TOOL_PIN");
    if (!s || !*s) return false;
    return std::strcmp(s, "1") == 0 ||
           std::strcmp(s, "true") == 0 ||
           std::strcmp(s, "on") == 0;
}

struct ToolSchemaEntry {
    std::string name;
    std::string description;
    size_t byte_begin = 0; // inclusive byte offset in prompt_text
    size_t byte_end = 0;   // exclusive byte offset in prompt_text
    int tok_begin = -1;    // inclusive token offset (populated by map_tool_byte_spans_to_tokens)
    int tok_end = -1;      // exclusive token offset
};

namespace detail {

inline constexpr std::string_view kTekkenToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kTekkenToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kTekkenSystem = "<s>[SYSTEM_PROMPT]";
inline constexpr std::string_view kTekkenNoTools = "[/SYSTEM_PROMPT][MODEL_SETTINGS]";

// The encoder places tools immediately after the final system/developer message
// and before settings. Quoted examples inside those messages are just content.
inline size_t tekken_tools_open(std::string_view head) {
    if (!head.starts_with(kTekkenSystem)) return head.find(kTekkenToolsOpen);
    const size_t pos = head.find("[/SYSTEM_PROMPT][AVAILABLE_TOOLS]");
    if (pos == std::string_view::npos || head.find(kTekkenNoTools) < pos)
        return std::string_view::npos;
    return pos + std::string_view("[/SYSTEM_PROMPT]").size();
}

inline constexpr std::string_view kXmlToolWrappers[][2] = {
    {"<tools>", "</tools>"},
    {"<tool_definitions>", "</tool_definitions>"},
    {"<functions>", "</functions>"},
    {"<available_tools>", "</available_tools>"},
    {"<tool_declarations>", "</tool_declarations>"},
};

// Truncate non-Tekken prefix scans before mutable multi-turn conversation/tool-call
// markers so later [TOOL_CALLS]/[TOOL_RESULTS] or user turns can never inject new pins.
inline std::string_view truncate_before_conversation_turn(std::string_view head) {
    static constexpr std::string_view kTurnMarkers[] = {
        "[TOOL_CALLS]",
        "[TOOL_RESULTS]",
        "<|im_start|>user",
        "<|start_header_id|>user",
    };
    size_t cut = head.size();
    for (std::string_view marker : kTurnMarkers) {
        const size_t pos = head.find(marker);
        if (pos != std::string_view::npos && pos < cut) cut = pos;
    }
    return head.substr(0, cut);
}

// Build deterministic, prefix-invariant [tok_begin, tok_end) pin ranges strictly from
// overflowing prefix tool-schema definitions (never reading mutable query_tail / late turns).
// When all overflowing schemas fit in `max_pin_tokens`, every schema is pinned verbatim.
// When they exceed `max_pin_tokens`, water-filling assigns every overflowing schema a fair
// deterministic token budget (75% head for name/description/params + 25% tail for required
// fields and closing schema boundary) so total pinned tokens <= max_pin_tokens and every
// schema stays protected under DSA sparse attention.
inline std::vector<std::pair<int32_t, int32_t>> build_prefix_stable_schema_pin_ranges(
    const std::vector<ToolSchemaEntry>& schemas,
    int front_exact_tokens,
    int max_pin_tokens)
{
    if (schemas.empty() || max_pin_tokens <= 0) return {};

    std::vector<std::pair<int32_t, int32_t>> overflow;
    overflow.reserve(schemas.size());
    int32_t prev_end = front_exact_tokens;
    int64_t total_len = 0;
    for (const auto& s : schemas) {
        if (s.tok_begin < 0 || s.tok_end <= front_exact_tokens) continue;
        const int32_t a = std::max<int32_t>(prev_end, static_cast<int32_t>(s.tok_begin));
        const int32_t b = static_cast<int32_t>(s.tok_end);
        if (b <= a) continue;
        overflow.emplace_back(a, b);
        total_len += static_cast<int64_t>(b - a);
        prev_end = b;
    }
    if (overflow.empty()) return {};

    std::vector<std::pair<int32_t, int32_t>> raw_ranges;
    if (total_len <= static_cast<int64_t>(max_pin_tokens)) {
        raw_ranges = std::move(overflow);
    } else {
        const size_t k = overflow.size();
        const size_t cap = static_cast<size_t>(max_pin_tokens);
        if (k > cap) {
            raw_ranges.reserve(cap);
            for (size_t i = 0; i < cap; ++i) {
                const size_t idx = (cap == 1) ? 0u : (i * (k - 1u)) / (cap - 1u);
                raw_ranges.emplace_back(overflow[idx].first, overflow[idx].first + 1);
            }
        } else {
            std::vector<size_t> order(k);
            for (size_t i = 0; i < k; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
                const int32_t ll = overflow[lhs].second - overflow[lhs].first;
                const int32_t rl = overflow[rhs].second - overflow[rhs].first;
                if (ll != rl) return ll < rl;
                return lhs < rhs;
            });

            std::vector<int32_t> budget(k, 0);
            std::vector<uint8_t> saturated(k, 0);
            int64_t remaining = static_cast<int64_t>(max_pin_tokens);
            size_t rem_cnt = k;
            for (size_t idx : order) {
                const int32_t len = overflow[idx].second - overflow[idx].first;
                const int64_t share = remaining / static_cast<int64_t>(rem_cnt);
                if (static_cast<int64_t>(len) <= share) {
                    budget[idx] = len;
                    saturated[idx] = 1;
                    remaining -= static_cast<int64_t>(len);
                    --rem_cnt;
                } else {
                    break;
                }
            }
            if (rem_cnt > 0) {
                const int32_t base = static_cast<int32_t>(remaining / static_cast<int64_t>(rem_cnt));
                int64_t extra = remaining % static_cast<int64_t>(rem_cnt);
                for (size_t i = 0; i < k; ++i) {
                    if (saturated[i]) continue;
                    budget[i] = base + (extra > 0 ? 1 : 0);
                    if (extra > 0) --extra;
                }
            }

            raw_ranges.reserve(k * 2u);
            for (size_t i = 0; i < k; ++i) {
                const int32_t a = overflow[i].first;
                const int32_t b = overflow[i].second;
                const int32_t len = b - a;
                const int32_t q = budget[i];
                if (q <= 0) continue;
                if (q >= len) {
                    raw_ranges.emplace_back(a, b);
                } else if (q == 1) {
                    raw_ranges.emplace_back(a, a + 1);
                } else {
                    const int32_t tail = std::max<int32_t>(1, q / 4);
                    const int32_t head = q - tail;
                    raw_ranges.emplace_back(a, a + head);
                    raw_ranges.emplace_back(b - tail, b);
                }
            }
        }
    }

    if (raw_ranges.empty()) return {};
    std::sort(raw_ranges.begin(), raw_ranges.end());
    std::vector<std::pair<int32_t, int32_t>> merged;
    merged.reserve(raw_ranges.size());
    for (const auto& iv : raw_ranges) {
        if (!merged.empty() && iv.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, iv.second);
        } else {
            merged.push_back(iv);
        }
    }
    return merged;
}

struct SchemaScoreConfig {
    float bm25_k1 = 1.5f;
    float bm25_b = 0.75f;
    float mmr_lambda = 0.85f;
    float ident_boost = 1.35f;
};

// Tokenize `text` lowercased, dropping stopwords, and adding split underscore parts for code
// identifiers so both exact tool names (`run_sql_query`) and sub-terms (`sql`, `query`) match.
inline void tokenize_schema_terms(
    std::string_view text,
    std::string& lower_scratch,
    std::vector<std::string_view>& raw_scratch,
    std::vector<std::string>& out_terms)
{
    using namespace hf::nemochonk::prefill_2pass::detail;
    out_terms.clear();
    lower_scratch = lower_copy(text);
    tokenize_lower(lower_scratch, raw_scratch);
    out_terms.reserve(raw_scratch.size());
    for (std::string_view tok : raw_scratch) {
        if (tok.empty() || is_stopword(tok)) continue;
        out_terms.emplace_back(tok);
        if (tok.find('_') != std::string_view::npos) {
            size_t p = 0;
            while (p < tok.size()) {
                while (p < tok.size() && tok[p] == '_') ++p;
                size_t q = p;
                while (q < tok.size() && tok[q] != '_') ++q;
                if (q > p && (q - p) < tok.size()) {
                    const std::string_view part = tok.substr(p, q - p);
                    if (part.size() >= 2 && !is_stopword(part)) {
                        out_terms.emplace_back(part);
                    }
                }
                p = q;
            }
        }
    }
}

inline std::vector<int> select_schemas_bm25_mmr(
    const std::vector<std::string_view>& docs,
    std::string_view query_text,
    int max_select,
    const SchemaScoreConfig& cfg = {})
{
    using namespace hf::nemochonk::prefill_2pass::detail;
    const size_t n_docs = docs.size();
    if (n_docs == 0 || query_text.empty() || max_select <= 0) return {};

    std::string lower_buf;
    std::vector<std::string_view> raw_toks;
    std::vector<std::string> q_terms_vec;
    tokenize_schema_terms(query_text, lower_buf, raw_toks, q_terms_vec);
    if (q_terms_vec.empty()) return {};

    std::unordered_map<std::string, float> q_weights;
    q_weights.reserve(q_terms_vec.size() * 2u);
    for (const auto& qt : q_terms_vec) {
        const float w = is_code_identifier(qt) ? cfg.ident_boost : 1.0f;
        auto it = q_weights.find(qt);
        if (it == q_weights.end()) q_weights.emplace(qt, w);
        else if (w > it->second) it->second = w;
    }

    std::vector<std::unordered_map<std::string, int>> doc_tf(n_docs);
    std::vector<std::unordered_set<std::string>> doc_sets(n_docs);
    std::vector<float> doc_len(n_docs, 0.0f);
    std::unordered_map<std::string, int> df;
    double sum_dl = 0.0;
    std::vector<std::string> d_terms;

    for (size_t i = 0; i < n_docs; ++i) {
        tokenize_schema_terms(docs[i], lower_buf, raw_toks, d_terms);
        doc_len[i] = static_cast<float>(d_terms.size());
        sum_dl += static_cast<double>(d_terms.size());
        auto& tf = doc_tf[i];
        auto& dset = doc_sets[i];
        tf.reserve(d_terms.size() * 2u + 1u);
        dset.reserve(d_terms.size() * 2u + 1u);
        for (const auto& dt : d_terms) {
            ++tf[dt];
            if (dset.insert(dt).second) {
                ++df[dt];
            }
        }
    }
    const float avgdl = static_cast<float>(std::max(1.0, sum_dl / static_cast<double>(n_docs)));
    const float nf = static_cast<float>(n_docs);

    std::vector<float> scores(n_docs, 0.0f);
    float max_score = 0.0f;
    for (size_t i = 0; i < n_docs; ++i) {
        const float dl = doc_len[i];
        const float denom_norm = cfg.bm25_k1 * (1.0f - cfg.bm25_b + cfg.bm25_b * (dl / avgdl));
        float sc = 0.0f;
        for (const auto& [qt, qw] : q_weights) {
            auto tf_it = doc_tf[i].find(qt);
            if (tf_it == doc_tf[i].end()) continue;
            const float tf = static_cast<float>(tf_it->second);
            const auto df_it = df.find(qt);
            const float df_v = (df_it != df.end()) ? static_cast<float>(df_it->second) : 0.0f;
            const float idf = std::log(1.0f + (nf - df_v + 0.5f) / (df_v + 0.5f));
            const float tf_part = (tf * (cfg.bm25_k1 + 1.0f)) / (tf + denom_norm);
            sc += qw * idf * tf_part;
        }
        scores[i] = sc;
        if (sc > max_score) max_score = sc;
    }
    if (max_score <= 0.0f) return {};

    auto jaccard = [&](size_t a, size_t b) -> float {
        const auto& sa = doc_sets[a];
        const auto& sb = doc_sets[b];
        if (sa.empty() || sb.empty()) return 0.0f;
        const auto& small = (sa.size() <= sb.size()) ? sa : sb;
        const auto& large = (sa.size() <= sb.size()) ? sb : sa;
        size_t inter = 0;
        for (const auto& tok : small) {
            if (large.find(tok) != large.end()) ++inter;
        }
        const size_t uni = sa.size() + sb.size() - inter;
        return (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
    };

    const size_t target = std::min(n_docs, static_cast<size_t>(max_select));
    std::vector<uint8_t> used(n_docs, 0);
    std::vector<int> chosen;
    chosen.reserve(target);

    for (size_t step = 0; step < target; ++step) {
        size_t best_idx = n_docs;
        float best_val = -1e30f;
        for (size_t i = 0; i < n_docs; ++i) {
            if (used[i] || scores[i] <= 0.0f) continue;
            float val = scores[i] / max_score;
            if (!chosen.empty()) {
                float max_sim = 0.0f;
                for (int c_idx : chosen) {
                    const float sim = jaccard(i, static_cast<size_t>(c_idx));
                    if (sim > max_sim) max_sim = sim;
                }
                val = cfg.mmr_lambda * val - (1.0f - cfg.mmr_lambda) * max_sim;
            }
            if (val > best_val || (val == best_val && i < best_idx)) {
                best_val = val;
                best_idx = i;
            }
        }
        if (best_idx == n_docs) break;
        used[best_idx] = 1;
        chosen.push_back(static_cast<int>(best_idx));
    }
    return chosen;
}

// Find matching closing '}' starting at `open_pos` (where text[open_pos] == '{'), respecting JSON strings/escapes.
inline size_t find_matching_brace(std::string_view text, size_t open_pos) {
    if (open_pos >= text.size() || text[open_pos] != '{') return std::string_view::npos;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = open_pos; i < text.size(); ++i) {
        const char c = text[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) return i + 1;
        }
    }
    return std::string_view::npos;
}

// Extract the string value of a shallow JSON field `"key": "value"` inside an object slice.
inline std::string extract_json_string_field(std::string_view obj, std::string_view key, size_t max_len = 180) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = 0;
    while (pos < obj.size()) {
        pos = obj.find(needle, pos);
        if (pos == std::string_view::npos) return {};
        size_t p = pos + needle.size();
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p >= obj.size() || obj[p] != ':') {
            pos += needle.size();
            continue;
        }
        ++p;
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p >= obj.size() || obj[p] != '"') {
            pos += needle.size();
            continue;
        }
        ++p;
        std::string out;
        out.reserve(std::min<size_t>(max_len, 128));
        bool esc = false;
        while (p < obj.size()) {
            const char c = obj[p++];
            if (esc) {
                if (c == 'n' || c == 'r' || c == 't') {
                    if (!out.empty() && out.back() != ' ') out.push_back(' ');
                } else {
                    out.push_back(c);
                }
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                break;
            } else if (c == '\n' || c == '\r' || c == '\t') {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            } else {
                out.push_back(c);
            }
            if (out.size() >= max_len) break;
        }
        return out;
    }
    return {};
}

// Check whether a JSON object looks like a tool/function schema definition (OpenAI, Anthropic, MCP, Gemini).
inline bool looks_like_tool_object(std::string_view obj) {
    if (obj.size() < 24) return false;
    const bool has_name = (obj.find("\"name\"") != std::string_view::npos);
    if (!has_name) return false;
    return (obj.find("\"parameters\"") != std::string_view::npos) ||
           (obj.find("\"input_schema\"") != std::string_view::npos) ||
           (obj.find("\"inputSchema\"") != std::string_view::npos) ||
           (obj.find("\"parametersJsonSchema\"") != std::string_view::npos) ||
           (obj.find("\"function\"") != std::string_view::npos);
}

// Extract top-level JSON tool objects inside a slice [base_off, base_off + slice.size()).
inline void scan_json_tool_objects(std::string_view slice, size_t base_off, std::vector<ToolSchemaEntry>& out) {
    size_t i = 0;
    bool in_str = false;
    bool esc = false;
    while (i < slice.size()) {
        const char c = slice[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = true;
            ++i;
            continue;
        }
        if (c == '{') {
            const size_t end = find_matching_brace(slice, i);
            if (end == std::string_view::npos) break;
            const std::string_view obj = slice.substr(i, end - i);
            // If this is a wrapper like {"function_declarations": [ ... ]}, descend into its body.
            const size_t fd_pos = obj.find("\"function_declarations\"");
            if (fd_pos != std::string_view::npos && fd_pos < 64) {
                scan_json_tool_objects(obj.substr(fd_pos + 23), base_off + i + fd_pos + 23, out);
                i = end;
                continue;
            }
            if (looks_like_tool_object(obj)) {
                std::string name;
                std::string desc;
                // OpenAI nested {"type": "function", "function": {"name": ..., "description": ...}}
                const size_t fn_pos = obj.find("\"function\"");
                if (fn_pos != std::string_view::npos) {
                    const size_t brace = obj.find('{', fn_pos + 10);
                    if (brace != std::string_view::npos) {
                        const size_t fn_end = find_matching_brace(obj, brace);
                        if (fn_end != std::string_view::npos) {
                            const std::string_view fn_obj = obj.substr(brace, fn_end - brace);
                            name = extract_json_string_field(fn_obj, "name", 96);
                            desc = extract_json_string_field(fn_obj, "description", 160);
                        }
                    }
                }
                if (name.empty()) {
                    name = extract_json_string_field(obj, "name", 96);
                    desc = extract_json_string_field(obj, "description", 160);
                }
                if (!name.empty()) {
                    ToolSchemaEntry e;
                    e.name = std::move(name);
                    e.description = std::move(desc);
                    e.byte_begin = base_off + i;
                    e.byte_end = base_off + end;
                    out.push_back(std::move(e));
                }
            }
            i = end;
            continue;
        }
        ++i;
    }
}

// Extract XML-wrapped tool blocks (`<function=name>...</function>` or `<tool>...</tool>`).
inline void scan_xml_tool_entries(std::string_view slice, size_t base_off, std::vector<ToolSchemaEntry>& out) {
    static constexpr const char* kEntryTags[][2] = {
        {"<function=", "</function>"},
        {"<function>", "</function>"},
        {"<tool>", "</tool>"},
        {"<|tool_declaration|>", "<|/tool_declaration|>"},
    };
    for (const auto& pair : kEntryTags) {
        const std::string_view open_tag = pair[0];
        const std::string_view close_tag = pair[1];
        size_t pos = 0;
        while (pos < slice.size()) {
            const size_t s = slice.find(open_tag, pos);
            if (s == std::string_view::npos) break;
            const size_t e = slice.find(close_tag, s + open_tag.size());
            if (e == std::string_view::npos) break;
            const size_t full_end = e + close_tag.size();
            const std::string_view entry_txt = slice.substr(s, full_end - s);

            std::string name;
            std::string desc;
            if (open_tag == "<function=") {
                const size_t gt = entry_txt.find('>', open_tag.size());
                if (gt != std::string_view::npos) {
                    name = std::string(entry_txt.substr(open_tag.size(), gt - open_tag.size()));
                }
                const size_t d0 = entry_txt.find("<description>");
                const size_t d1 = (d0 != std::string_view::npos) ? entry_txt.find("</description>", d0 + 13) : std::string_view::npos;
                if (d0 != std::string_view::npos && d1 != std::string_view::npos) {
                    desc = std::string(entry_txt.substr(d0 + 13, std::min<size_t>(160, d1 - (d0 + 13))));
                }
            } else {
                // Might contain JSON inside `<tool>{...}</tool>` or `<function>{...}</function>`
                name = extract_json_string_field(entry_txt, "name", 96);
                desc = extract_json_string_field(entry_txt, "description", 160);
                if (name.empty()) {
                    const size_t n0 = entry_txt.find("<name>");
                    const size_t n1 = (n0 != std::string_view::npos) ? entry_txt.find("</name>", n0 + 6) : std::string_view::npos;
                    if (n0 != std::string_view::npos && n1 != std::string_view::npos) {
                        name = std::string(entry_txt.substr(n0 + 6, std::min<size_t>(96, n1 - (n0 + 6))));
                    }
                }
            }

            if (!name.empty()) {
                ToolSchemaEntry entry;
                entry.name = std::move(name);
                entry.description = std::move(desc);
                entry.byte_begin = base_off + s;
                entry.byte_end = base_off + full_end;
                out.push_back(std::move(entry));
            }
            pos = full_end;
        }
    }
}

} // namespace detail

// Parse all atomic tool schema blocks in `prompt_text` (restricted to the first `max_scan_bytes`,
// which covers system/developer headers even on 1M-token prompts).
inline std::vector<ToolSchemaEntry> extract_tool_schemas_from_text(
    std::string_view prompt_text,
    size_t max_scan_bytes = 262144)
{
    std::vector<ToolSchemaEntry> out;
    if (prompt_text.size() < 64) return out;
    const std::string_view head = prompt_text.substr(0, std::min(prompt_text.size(), max_scan_bytes));

    if (head.starts_with("<s>[MODEL_SETTINGS]")) return out;
    const size_t tekken_open = detail::tekken_tools_open(head);
    if (tekken_open != std::string_view::npos) {
        const size_t body_s = tekken_open + detail::kTekkenToolsOpen.size();
        const size_t end = head.find(detail::kTekkenToolsClose, body_s);
        if (end != std::string_view::npos) {
            detail::scan_json_tool_objects(head.substr(body_s, end - body_s), body_s, out);
        }
        return out;
    }

    if (head.starts_with(detail::kTekkenSystem)) return out;
    const std::string_view prefix_head = detail::truncate_before_conversation_turn(head);
    // Fast pre-check so normal non-tool prompts exit in < 1 us.
    const bool maybe_tools =
        (prefix_head.find("<tools") != std::string_view::npos) ||
        (prefix_head.find("<tool_") != std::string_view::npos) ||
        (prefix_head.find("<functions") != std::string_view::npos) ||
        (prefix_head.find("<available_tools") != std::string_view::npos) ||
        (prefix_head.find("\"inputSchema\"") != std::string_view::npos) ||
        (prefix_head.find("\"input_schema\"") != std::string_view::npos) ||
        (prefix_head.find("\"parametersJsonSchema\"") != std::string_view::npos) ||
        (prefix_head.find("\"function_declarations\"") != std::string_view::npos) ||
        (prefix_head.find("\"parameters\"") != std::string_view::npos);
    if (!maybe_tools) return out;

    // 1. Scan recognized XML container wrappers first so we keep exact wrapper boundaries.
    bool found_wrapper = false;
    for (const auto& pair : detail::kXmlToolWrappers) {
        const std::string_view otag = pair[0];
        const std::string_view ctag = pair[1];
        size_t pos = 0;
        while (pos < prefix_head.size()) {
            const size_t s = prefix_head.find(otag, pos);
            if (s == std::string_view::npos) break;
            const size_t body_s = s + otag.size();
            const size_t e = prefix_head.find(ctag, body_s);
            if (e == std::string_view::npos) break;
            found_wrapper = true;
            const std::string_view body = prefix_head.substr(body_s, e - body_s);
            const size_t before = out.size();
            detail::scan_xml_tool_entries(body, body_s, out);
            if (out.size() == before) {
                detail::scan_json_tool_objects(body, body_s, out);
            }
            pos = e + ctag.size();
        }
    }

    // 2. Fallback: raw JSON arrays / MCP / Gemini tool schemas without XML wrappers.
    if (!found_wrapper || out.empty()) {
        detail::scan_json_tool_objects(prefix_head, 0, out);
    }

    // Deduplicate overlapping spans (keep earliest/outermost) and sort by byte_begin.
    std::sort(out.begin(), out.end(), [](const ToolSchemaEntry& a, const ToolSchemaEntry& b) {
        if (a.byte_begin != b.byte_begin) return a.byte_begin < b.byte_begin;
        return a.byte_end > b.byte_end;
    });
    std::vector<ToolSchemaEntry> dedup;
    dedup.reserve(out.size());
    for (auto& e : out) {
        if (!dedup.empty() && e.byte_begin < dedup.back().byte_end) continue;
        dedup.push_back(std::move(e));
    }
    return dedup;
}

// Format a compact one-line-per-tool [Tool Directory] suitable for pinning inside a small anchor.
inline std::string format_tool_directory(
    const std::vector<ToolSchemaEntry>& schemas,
    size_t max_chars = 1024)
{
    if (schemas.empty() || max_chars < 32) return {};
    std::string out = "Available tools:\n";
    for (const auto& s : schemas) {
        std::string line = "- " + s.name;
        if (!s.description.empty()) {
            const size_t desc_cap = 72;
            line += ": ";
            line.append(s.description, 0, std::min(desc_cap, s.description.size()));
            if (s.description.size() > desc_cap) line += "...";
        }
        line.push_back('\n');
        if (out.size() + line.size() > max_chars) break;
        out += line;
    }
    return out;
}

// Select top-K tool schemas relevant to `query_text` using Okapi BM25 (k1=1.2, b=0.50) + MMR.
inline std::vector<int> select_relevant_tool_schemas(
    const std::vector<ToolSchemaEntry>& schemas,
    std::string_view prompt_text,
    std::string_view query_text,
    int max_schemas = 4,
    size_t max_chars = 8192)
{
    if (schemas.empty() || query_text.empty() || max_schemas <= 0) return {};
    std::vector<std::string_view> docs;
    docs.reserve(schemas.size());
    for (const auto& s : schemas) {
        if (s.byte_begin < s.byte_end && s.byte_end <= prompt_text.size()) {
            docs.push_back(prompt_text.substr(s.byte_begin, s.byte_end - s.byte_begin));
        } else {
            docs.push_back(s.name);
        }
    }
    detail::SchemaScoreConfig cfg;
    cfg.bm25_k1 = 1.2f;
    cfg.bm25_b = 0.50f; // gentle length norm so verbose schemas with rich parameter docs aren't over-penalized
    cfg.mmr_lambda = 0.85f;
    cfg.ident_boost = 1.35f;

    const auto ranked = detail::select_schemas_bm25_mmr(docs, query_text, max_schemas * 2, cfg);
    std::vector<int> chosen;
    chosen.reserve(static_cast<size_t>(max_schemas));
    size_t acc_chars = 0;
    for (int idx : ranked) {
        if (static_cast<int>(chosen.size()) >= max_schemas) break;
        const size_t sz = (schemas[idx].byte_end > schemas[idx].byte_begin)
            ? (schemas[idx].byte_end - schemas[idx].byte_begin)
            : schemas[idx].name.size();
        if (!chosen.empty() && acc_chars + sz > max_chars) continue;
        chosen.push_back(idx);
        acc_chars += sz;
    }
    return chosen;
}

// Map selected byte spans [byte_begin, byte_end) in `prompt_text` into token spans [tok_begin, tok_end).
// If `tok_byte_len_fn` is provided, computes exact prefix byte offsets; otherwise uses proportional
// mapping with a conservative +/- pad_tokens safety margin so no JSON schema is ever clipped.
inline void map_tool_byte_spans_to_tokens(
    std::string_view prompt_text,
    int total_tokens,
    std::vector<ToolSchemaEntry>& schemas,
    const std::function<int(int)>& tok_byte_len_fn = {},
    int pad_tokens = 12)
{
    if (schemas.empty() || total_tokens <= 0 || prompt_text.empty()) return;
    if (tok_byte_len_fn) {
        size_t max_b = 0;
        for (const auto& s : schemas) max_b = std::max(max_b, s.byte_end);
        std::vector<size_t> cum_bytes;
        cum_bytes.reserve(static_cast<size_t>(total_tokens) + 1);
        cum_bytes.push_back(0);
        size_t acc = 0;
        for (int t = 0; t < total_tokens; ++t) {
            acc += static_cast<size_t>(std::max(0, tok_byte_len_fn(t)));
            cum_bytes.push_back(acc);
            if (acc >= max_b) break;
        }
        const int mapped_toks = static_cast<int>(cum_bytes.size()) - 1;
        for (auto& s : schemas) {
            auto it0 = std::upper_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_begin);
            int tb = static_cast<int>(it0 - cum_bytes.begin()) - 1;
            tb = std::clamp(tb, 0, std::max(0, mapped_toks - 1));
            auto it1 = std::lower_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_end);
            int te = static_cast<int>(it1 - cum_bytes.begin());
            te = std::clamp(te, tb + 1, total_tokens);
            s.tok_begin = tb;
            s.tok_end = te;
        }
        return;
    }

    const double tok_per_byte = static_cast<double>(total_tokens) / static_cast<double>(prompt_text.size());
    for (auto& s : schemas) {
        const int tb = std::max(0, static_cast<int>(std::floor(static_cast<double>(s.byte_begin) * tok_per_byte)) - pad_tokens);
        const int te = std::min(total_tokens, static_cast<int>(std::ceil(static_cast<double>(s.byte_end) * tok_per_byte)) + pad_tokens);
        s.tok_begin = tb;
        s.tok_end = std::max(tb + 1, te);
    }
}

// High-level helper: detect atomic tool schemas overflowing past `front_exact_tokens`
// and return prefix-invariant, sorted, merged [tok_begin, tok_end) ranges bounded by
// `max_pin_tokens`. Intentionally independent of the mutable prompt tail (user turns,
// [TOOL_CALLS], [TOOL_RESULTS]) so Block-0 prefix-cache seed hashes remain bit-identical
// across all rounds of a multi-turn agentic conversation.
inline std::vector<std::pair<int32_t, int32_t>> build_atomic_tool_pin_ranges(
    std::string_view prompt_text,
    int total_tokens,
    int front_exact_tokens = 512,
    int max_schemas = 4,
    int max_pin_tokens = 2048,
    const std::function<int(int)>& tok_byte_len_fn = {})
{
    (void)max_schemas;
    if (!atomic_tool_schema_enabled() || total_tokens <= front_exact_tokens || prompt_text.size() < 64) {
        return {};
    }
    auto schemas = extract_tool_schemas_from_text(prompt_text);
    if (schemas.empty()) return {};

    map_tool_byte_spans_to_tokens(prompt_text, total_tokens, schemas, tok_byte_len_fn);
    return detail::build_prefix_stable_schema_pin_ranges(schemas, front_exact_tokens, max_pin_tokens);
}

// Token-array entry point for servers that only hold `prompt_ids` + `decode_one(tok)`.
// Probes the first 2,048 tokens for tool markers or a Tekken system header and emits
// prefix-invariant pin ranges derived exclusively from prefix tool declarations.
template <typename IntT, typename DecodeOneFn>
inline std::vector<std::pair<int32_t, int32_t>> build_atomic_tool_pin_ranges_from_tokens(
    const IntT* prompt_ids,
    int total_tokens,
    DecodeOneFn&& decode_one,
    int front_exact_tokens = 512,
    int max_schemas = 4,
    int max_pin_tokens = 2048,
    int max_scan_tokens = 24576)
{
    (void)max_schemas;
    if (!atomic_tool_schema_enabled() || !prompt_ids || total_tokens <= front_exact_tokens) {
        return {};
    }
    const int scan_lim = std::min(total_tokens, max_scan_tokens);
    if (scan_lim <= 0) return {};
    const int probe_lim = std::min(scan_lim, 2048);
    std::string head_text;
    head_text.reserve(static_cast<size_t>(probe_lim) * 5);
    std::vector<size_t> cum_bytes;
    cum_bytes.reserve(static_cast<size_t>(scan_lim) + 1);
    cum_bytes.push_back(0);

    for (int t = 0; t < probe_lim; ++t) {
        head_text += decode_one(prompt_ids[t]);
        cum_bytes.push_back(head_text.size());
    }
    if (head_text.starts_with("<s>[MODEL_SETTINGS]")) return {};
    const bool maybe_tools =
        (head_text.find(detail::kTekkenToolsOpen) != std::string::npos) ||
        (head_text.find("<tools") != std::string::npos) ||
        (head_text.find("<tool_") != std::string::npos) ||
        (head_text.find("<functions") != std::string::npos) ||
        (head_text.find("<available_tools") != std::string::npos) ||
        (head_text.find("\"inputSchema\"") != std::string::npos) ||
        (head_text.find("\"input_schema\"") != std::string::npos) ||
        (head_text.find("\"parametersJsonSchema\"") != std::string::npos) ||
        (head_text.find("\"function_declarations\"") != std::string::npos) ||
        (head_text.find("\"parameters\"") != std::string::npos);
    // A long Tekken system header can push the tool block past the initial probe.
    const bool tekken_header = head_text.starts_with(detail::kTekkenSystem);
    if (!maybe_tools && !tekken_header) return {};

    auto done_scanning = [&]() {
        const size_t tekken_open = detail::tekken_tools_open(head_text);
        if (tekken_open != std::string::npos) {
            return head_text.find(detail::kTekkenToolsClose,
                                  tekken_open + detail::kTekkenToolsOpen.size()) != std::string::npos;
        }
        if (tekken_header) {
            return head_text.find(detail::kTekkenNoTools) != std::string::npos;
        }
        for (const auto& [open, close] : detail::kXmlToolWrappers) {
            const size_t start = head_text.find(open);
            if (start != std::string::npos &&
                head_text.find(close, start + open.size()) != std::string::npos) return true;
        }
        return detail::truncate_before_conversation_turn(head_text).size() < head_text.size();
    };
    bool done = done_scanning();
    for (int t = probe_lim; t < scan_lim && !done; ++t) {
        head_text += decode_one(prompt_ids[t]);
        cum_bytes.push_back(head_text.size());
        if ((t & 63) == 63) done = done_scanning();
    }

    auto schemas = extract_tool_schemas_from_text(head_text, head_text.size());
    if (schemas.empty()) return {};

    const int mapped_toks = static_cast<int>(cum_bytes.size()) - 1;
    for (auto& s : schemas) {
        auto it0 = std::upper_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_begin);
        int tb = std::clamp(static_cast<int>(it0 - cum_bytes.begin()) - 1, 0, std::max(0, mapped_toks - 1));
        auto it1 = std::lower_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_end);
        int te = std::clamp(static_cast<int>(it1 - cum_bytes.begin()), tb + 1, mapped_toks);
        s.tok_begin = tb;
        s.tok_end = te;
    }

    return detail::build_prefix_stable_schema_pin_ranges(schemas, front_exact_tokens, max_pin_tokens);
}

// Flatten and deterministically sample up to `max_inject` unique, strictly sorted KV positions
// from [begin, end) ranges clipped to [0, limit).
inline void sample_pin_positions(
    const std::vector<std::pair<int32_t, int32_t>>& ranges,
    int32_t limit,
    int32_t max_inject,
    std::vector<int32_t>& out)
{
    out.clear();
    if (ranges.empty() || limit <= 0 || max_inject <= 0) return;

    std::vector<std::pair<int32_t, int32_t>> clipped;
    clipped.reserve(ranges.size());
    for (const auto& r : ranges) {
        const int32_t a = std::max<int32_t>(0, r.first);
        const int32_t b = std::min<int32_t>(limit, r.second);
        if (b > a) clipped.emplace_back(a, b);
    }
    if (clipped.empty()) return;

    std::sort(clipped.begin(), clipped.end());
    std::vector<std::pair<int32_t, int32_t>> merged;
    merged.reserve(clipped.size());
    int64_t total = 0;
    for (const auto& iv : clipped) {
        if (!merged.empty() && iv.first <= merged.back().second) {
            if (iv.second > merged.back().second) {
                total += static_cast<int64_t>(iv.second - merged.back().second);
                merged.back().second = iv.second;
            }
        } else {
            merged.push_back(iv);
            total += static_cast<int64_t>(iv.second - iv.first);
        }
    }
    if (total <= 0) return;

    if (total <= static_cast<int64_t>(max_inject)) {
        out.reserve(static_cast<size_t>(total));
        for (const auto& iv : merged) {
            for (int32_t p = iv.first; p < iv.second; ++p) {
                out.push_back(p);
            }
        }
        return;
    }

    out.reserve(static_cast<size_t>(max_inject));
    size_t iv_idx = 0;
    int64_t iv_base = 0;
    for (int32_t k = 0; k < max_inject; ++k) {
        const int64_t target = (max_inject == 1)
            ? 0
            : (static_cast<int64_t>(k) * (total - 1)) / static_cast<int64_t>(max_inject - 1);
        while (iv_idx + 1 < merged.size()) {
            const int64_t iv_len = static_cast<int64_t>(merged[iv_idx].second - merged[iv_idx].first);
            if (target < iv_base + iv_len) break;
            iv_base += iv_len;
            ++iv_idx;
        }
        out.push_back(merged[iv_idx].first + static_cast<int32_t>(target - iv_base));
    }
}

} // namespace hf::nemochonk::tool_pin
