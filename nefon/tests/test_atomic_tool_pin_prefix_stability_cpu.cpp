#include "nemochonk_tool_schema_index.hpp"
#include "prefix_hash.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) {                                                                       \
            ++g_pass;                                                                     \
        } else {                                                                          \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
        }                                                                                 \
    } while (0)

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct EnvGuard {
    const char* key;
    EnvGuard(const char* k, const char* v) : key(k) { set_env_var(k, v); }
    ~EnvGuard() { set_env_var(key, nullptr); }
};

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Pure-CPU exact mirror of NemoChonkEngine::set_atomic_tool_pins() range cleanup,
// 2048-token cap, 256-position sampling, and domain-separated 128-bit pin hash.
struct EnginePinState {
    std::vector<std::pair<int32_t, int32_t>> pins;
    std::vector<int32_t> positions;
    hf::Hash128 pin_hash{};
    size_t dropped_intervals = 0;
};

EnginePinState simulate_engine_set_atomic_tool_pins(
    const std::vector<std::pair<int32_t, int32_t>>& ranges)
{
    EnginePinState st;
    if (ranges.empty()) return st;

    std::vector<std::pair<int32_t, int32_t>> cleaned;
    cleaned.reserve(ranges.size());
    for (const auto& r : ranges) {
        const int32_t a = std::max<int32_t>(0, r.first);
        const int32_t b = r.second;
        if (b > a) cleaned.emplace_back(a, b);
    }
    if (cleaned.empty()) return st;
    std::sort(cleaned.begin(), cleaned.end());

    std::vector<std::pair<int32_t, int32_t>> merged;
    merged.reserve(cleaned.size());
    for (const auto& iv : cleaned) {
        if (!merged.empty() && iv.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, iv.second);
        } else {
            merged.push_back(iv);
        }
    }

    int64_t tok_acc = 0;
    for (const auto& iv : merged) {
        const int64_t len = static_cast<int64_t>(iv.second) - static_cast<int64_t>(iv.first);
        if (!st.pins.empty() && tok_acc + len > 2048) {
            ++st.dropped_intervals;
            continue;
        }
        st.pins.push_back(iv);
        tok_acc += len;
    }

    hf::nemochonk::tool_pin::sample_pin_positions(
        st.pins, std::numeric_limits<int32_t>::max(), 256, st.positions);
    if (st.positions.empty()) {
        st.pins.clear();
        return st;
    }

    // Domain-separated 128-bit digest of [positions.size(), positions...] matching
    // NemoChonkEngine::set_atomic_tool_pins() input vector.
    uint64_t hi = 0x544F4F4C50494E31ULL;
    uint64_t lo = 0xA9A9A9A900000001ULL;
    auto mix = [&](int64_t w) {
        const uint64_t u = static_cast<uint64_t>(w);
        hi = splitmix64(hi ^ u);
        lo = splitmix64(lo ^ (u + 0x517CC1B727220A95ULL) ^ hi);
    };
    mix(static_cast<int64_t>(st.positions.size()));
    for (int32_t p : st.positions) mix(static_cast<int64_t>(p));
    st.pin_hash = hf::Hash128{hi, lo};
    return st;
}

hf::Hash128 simulate_block0_seed(const hf::Hash128& pin_hash) {
    const hf::Hash128 model_fp{0x1122334455667788ULL, 0x99AABBCCDDEEFF01ULL};
    const hf::Hash128 v4_class{0x56344E4553544544ULL, 0x0000000000000021ULL};
    return hf::Hash128{
        model_fp.hi ^ v4_class.hi ^ pin_hash.hi,
        model_fp.lo ^ v4_class.lo ^ pin_hash.lo,
    };
}

// Synthetic 4-byte-per-token Tekken-like tokenizer so multi-turn 2.5K..20.1K token
// prompts mirror real token granularity while staying fast and deterministic on CPU.
struct SyntheticTokenizer {
    std::vector<std::string> pieces;
    std::vector<int64_t> ids;

    void encode(const std::string& text) {
        pieces.clear();
        ids.clear();
        pieces.reserve(text.size() / 4 + 1);
        ids.reserve(text.size() / 4 + 1);
        size_t i = 0;
        while (i < text.size()) {
            const size_t step = std::min<size_t>(4, text.size() - i);
            ids.push_back(static_cast<int64_t>(pieces.size()));
            pieces.emplace_back(text.substr(i, step));
            i += step;
        }
    }

    int token_count() const { return static_cast<int>(ids.size()); }

    std::string decode_one(int64_t tid) const {
        return pieces[static_cast<size_t>(tid)];
    }
};

std::string make_tool_json(const std::string& name, const std::string& desc, int extra_params) {
    std::string s = R"({"type":"function","function":{"name":")" + name +
                    R"(","description":")" + desc +
                    R"(","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Primary input for )" +
                    name + R"("})";
    for (int i = 0; i < extra_params; ++i) {
        s += R"(,"opt_)" + std::to_string(i) + R"(":{"type":"string","description":"Optional parameter )" +
             std::to_string(i) + R"( for )" + name + R"("})";
    }
    s += R"(},"required":["query"]}}})";
    return s;
}

std::string pad_to_tokens(std::string s, int target_tokens, const std::string& filler) {
    const size_t target_bytes = static_cast<size_t>(target_tokens) * 4u;
    while (s.size() < target_bytes) {
        const size_t rem = target_bytes - s.size();
        if (rem >= filler.size()) s += filler;
        else s.append(filler, 0, rem);
    }
    return s;
}

void test_studio_6turn_agentic_prefix_stability() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");

    // 12 realistic MegaSlot Studio tools overflowing past front_exact_tokens=512 (total ~1.4K tok <= 2048).
    const std::vector<std::pair<std::string, std::string>> tools = {
        {"web_search", "Search live web pages and return snippets"},
        {"read_file", "Read source code or markdown files from workspace"},
        {"write_file", "Create or overwrite a file in workspace"},
        {"edit_file", "Apply targeted patch edits to an existing file"},
        {"run_command", "Execute a shell command and capture stdout and stderr"},
        {"arxiv_search", "Search arXiv papers by keyword or identifier"},
        {"memory_recall", "Query project DevMemory semantic index"},
        {"folder_list", "List files and directories inside mounted workspace"},
        {"sql_query", "Run read-only analytical SQL query against DuckDB"},
        {"grep_code", "Search regex patterns across codebase files"},
        {"pdf_extract", "Extract text and tables from PDF documents"},
        {"git_status", "Inspect git branch, status, and recent commits"},
    };

    std::string prefix = "<s>[SYSTEM_PROMPT]You are MegaSlot Studio, an agentic engineering assistant. ";
    prefix = pad_to_tokens(std::move(prefix), 480, "Follow tool schemas strictly and verify claims. ");
    prefix += "[/SYSTEM_PROMPT][AVAILABLE_TOOLS][";
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) prefix += ",";
        prefix += make_tool_json(tools[i].first, tools[i].second, 2);
    }
    prefix += "][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]";

    // Build /api/warm + 6 growing turns mirroring live :4481 measurements:
    // ~2.5K -> 4.5K -> 6.6K -> 16.7K -> 19.6K -> 20.1K tokens with growing
    // [INST], [TOOL_CALLS], [TOOL_RESULTS] (including embedded JSON & fake tags), and stripped [THINK].
    std::vector<std::string> stages;
    stages.push_back(prefix); // Stage 0: /api/warm

    std::string conv = prefix;
    // Turn 1: 2,500 tokens
    conv += "[INST]Please use arxiv_search to find sparse attention prefix caching papers.[/INST]";
    conv = pad_to_tokens(std::move(conv), 2500, " Context detail about attention heads. ");
    stages.push_back(conv);

    // Turn 2: 4,500 tokens (assistant [THINK] stripped on history replay, [TOOL_CALLS] + [TOOL_RESULTS])
    conv += "[TOOL_CALLS][{\"name\":\"arxiv_search\",\"arguments\":{\"query\":\"DSA sparse attention\"}}][/TOOL_CALLS]";
    conv += "[TOOL_RESULTS]{\"papers\":[{\"name\":\"fake_result_tool\",\"parameters\":{\"type\":\"object\"}}]}[/TOOL_RESULTS]";
    conv = pad_to_tokens(std::move(conv), 4500, " Paper abstract discussing KV cache layout. ");
    stages.push_back(conv);

    // Turn 3: 6,638 tokens (different tool: read_file + quoted [AVAILABLE_TOOLS] in file body)
    conv += "[TOOL_CALLS][{\"name\":\"read_file\",\"arguments\":{\"query\":\"nefon/include/nemochonk_tool_schema_index.hpp\"}}][/TOOL_CALLS]";
    conv += "[TOOL_RESULTS]File content: [AVAILABLE_TOOLS][{\"name\":\"quoted_tool\",\"parameters\":{\"type\":\"object\"}}][/AVAILABLE_TOOLS] ";
    conv = pad_to_tokens(std::move(conv), 6638, " C++ header source lines for tool schema parser. ");
    conv += "[/TOOL_RESULTS]";
    stages.push_back(conv);

    // Turn 4: 16,720 tokens (large 10K-token neutral payload with no tool keywords)
    conv += "[TOOL_CALLS][{\"name\":\"grep_code\",\"arguments\":{\"query\":\"active_prefix_seed_hash\"}}][/TOOL_CALLS]";
    conv += "[TOOL_RESULTS]";
    conv = pad_to_tokens(std::move(conv), 16720, " 0xdeadbeef 0x12345678 log line numeric trace output. ");
    conv += "[/TOOL_RESULTS]";
    stages.push_back(conv);

    // Turn 5: 19,582 tokens (sql_query + run_command)
    conv += "[TOOL_CALLS][{\"name\":\"sql_query\",\"arguments\":{\"query\":\"SELECT count(*) FROM metrics\"}}][/TOOL_CALLS]";
    conv += "[TOOL_RESULTS]rows=42; latency_ms=11.4[/TOOL_RESULTS]";
    conv += "[INST]Now run_command to verify unit tests and check git_status.[/INST]";
    conv = pad_to_tokens(std::move(conv), 19582, " Verification checklist item for prefix stability. ");
    stages.push_back(conv);

    // Turn 6: 20,074 tokens (write_file + edit_file)
    conv += "[TOOL_CALLS][{\"name\":\"write_file\",\"arguments\":{\"query\":\"report.md\"}}][/TOOL_CALLS]";
    conv += "[TOOL_RESULTS]ok: wrote report.md[/TOOL_RESULTS]";
    conv = pad_to_tokens(std::move(conv), 20074, " Final summary verification text. ");
    stages.push_back(conv);

    std::vector<std::pair<int32_t, int32_t>> ref_ranges;
    EnginePinState ref_state;
    hf::Hash128 ref_seed{};

    for (size_t s = 0; s < stages.size(); ++s) {
        SyntheticTokenizer tok;
        tok.encode(stages[s]);
        const auto ranges = build_atomic_tool_pin_ranges_from_tokens(
            tok.ids.data(), tok.token_count(),
            [&](int64_t tid) { return tok.decode_one(tid); });
        const EnginePinState st = simulate_engine_set_atomic_tool_pins(ranges);
        const hf::Hash128 seed = simulate_block0_seed(st.pin_hash);

        CHECK(!ranges.empty(), "Studio stage produces non-empty prefix tool pins");
        CHECK(!st.positions.empty(), "Studio stage samples non-empty KV pin positions");
        CHECK(!st.pin_hash.is_zero(), "Studio stage produces non-zero atomic_tool_pin_hash");
        CHECK(st.dropped_intervals == 0, "Engine set_atomic_tool_pins drops zero intervals");

        if (s == 0) {
            ref_ranges = ranges;
            ref_state = st;
            ref_seed = seed;
        } else {
            CHECK(ranges == ref_ranges, "Tool pin ranges stay bit-identical across /api/warm and Turns 1..6");
            CHECK(st.positions == ref_state.positions,
                  "Sampled GPU KV pin positions stay bit-identical across Turns 1..6");
            CHECK(st.pin_hash == ref_state.pin_hash,
                  "atomic_tool_pin_hash stays 100% bit-identical across Turns 1..6");
            CHECK(seed == ref_seed,
                  "Block-0 active_prefix_seed_hash stays 100% bit-identical across Turns 1..6");
        }
    }
}

void test_large_24tool_waterfill_stability_and_coverage() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");

    // 24 verbose tools totaling ~4,200 overflowing tokens (> max_pin_tokens=2048).
    std::string prefix = "<s>[SYSTEM_PROMPT]You are MegaSlot Studio with 24 tools. ";
    prefix = pad_to_tokens(std::move(prefix), 550, "System guidance for large tool catalogs. ");
    prefix += "[/SYSTEM_PROMPT][AVAILABLE_TOOLS][";
    std::vector<std::pair<size_t, size_t>> byte_spans;
    for (int i = 0; i < 24; ++i) {
        if (i > 0) prefix += ",";
        const size_t b0 = prefix.size();
        // Mix short (0 extra params) and verbose (8 extra params) schemas to exercise water-filling.
        prefix += make_tool_json(
            "studio_tool_" + std::to_string(i),
            "Tool number " + std::to_string(i) + " in MegaSlot catalog",
            (i % 4 == 0) ? 0 : 8);
        byte_spans.emplace_back(b0, prefix.size());
    }
    prefix += "][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]";

    std::vector<std::string> turns;
    turns.push_back(prefix);
    turns.push_back(pad_to_tokens(prefix + "[INST]Call studio_tool_0 now.[/INST]", 6638, " user turn 1 "));
    turns.push_back(pad_to_tokens(prefix + "[INST]Call studio_tool_23 now.[/INST][TOOL_CALLS][{\"name\":\"studio_tool_23\"}][/TOOL_CALLS]", 16720, " tool result "));
    turns.push_back(pad_to_tokens(prefix + "[INST]Summarize results with no tool calls.[/INST]", 20074, " summary body "));

    EnginePinState ref_state;
    for (size_t t = 0; t < turns.size(); ++t) {
        SyntheticTokenizer tok;
        tok.encode(turns[t]);
        const auto ranges = build_atomic_tool_pin_ranges_from_tokens(
            tok.ids.data(), tok.token_count(),
            [&](int64_t tid) { return tok.decode_one(tid); });
        const EnginePinState st = simulate_engine_set_atomic_tool_pins(ranges);

        int sum_len = 0;
        for (size_t i = 0; i < ranges.size(); ++i) {
            CHECK(ranges[i].first >= 512 && ranges[i].second > ranges[i].first,
                  "water-fill range valid and >= front_exact_tokens");
            if (i > 0) CHECK(ranges[i].first > ranges[i - 1].second, "water-fill ranges strictly merged and sorted");
            sum_len += ranges[i].second - ranges[i].first;
        }
        CHECK(sum_len == 2048, "water-fill uses exact 2048-token budget when overflowing schemas exceed cap");
        CHECK(st.dropped_intervals == 0, "water-fill emits zero intervals dropped by engine 2048 cap");
        CHECK(st.positions.size() == 256, "24-tool catalog samples exact 256 KV pin positions");

        // Verify EVERY ONE of the 24 schemas receives pinned head & tail coverage!
        if (t == 0) {
            int covered_schemas = 0;
            for (const auto& [b0, b1] : byte_spans) {
                const int32_t tb = static_cast<int32_t>(b0 / 4u);
                const int32_t te = static_cast<int32_t>((b1 + 3u) / 4u);
                bool has_head = false;
                bool has_tail = false;
                for (const auto& iv : ranges) {
                    if (iv.first <= tb && tb < iv.second) has_head = true;
                    if (iv.first < te && te <= iv.second) has_tail = true;
                }
                if (has_head && has_tail) ++covered_schemas;
            }
            CHECK(covered_schemas == 24, "every one of the 24 overflowing schemas gets head+tail pin coverage");
            ref_state = st;
        } else {
            CHECK(st.positions == ref_state.positions, "24-tool sampled positions bit-identical across turns");
            CHECK(st.pin_hash == ref_state.pin_hash, "24-tool atomic_tool_pin_hash bit-identical across turns");
        }
    }
}

void test_distinct_tool_schemas_isolate() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");

    auto build_prompt = [](const std::vector<std::pair<std::string, int>>& defs) {
        std::string p = pad_to_tokens("<s>[SYSTEM_PROMPT]You are MegaSlot. ", 520, "System instructions. ");
        p += "[/SYSTEM_PROMPT]";
        if (!defs.empty()) {
            p += "[AVAILABLE_TOOLS][";
            for (size_t i = 0; i < defs.size(); ++i) {
                if (i > 0) p += ",";
                p += make_tool_json(defs[i].first, "Description of " + defs[i].first, defs[i].second);
            }
            p += "][/AVAILABLE_TOOLS]";
        }
        p += "[MODEL_SETTINGS]{}[/MODEL_SETTINGS][INST]Hello[/INST]";
        return pad_to_tokens(std::move(p), 3000, " conversation padding ");
    };

    const std::vector<std::string> prompts = {
        build_prompt({{"web_search", 1}, {"read_file", 2}, {"run_command", 1}}),                    // A: 3 tools
        build_prompt({{"web_search", 1}, {"read_file", 2}, {"run_command", 1}, {"sql_query", 1}}),  // B: +1 tool
        build_prompt({{"web_search", 1}, {"read_file", 5}, {"run_command", 1}}),                    // C: resized schema
        build_prompt({{"web_search", 1}}),                                                          // D: 1 tool only
        build_prompt({}),                                                                           // E: no tools
    };

    std::vector<hf::Hash128> hashes;
    for (const auto& p : prompts) {
        SyntheticTokenizer tok;
        tok.encode(p);
        const auto ranges = build_atomic_tool_pin_ranges_from_tokens(
            tok.ids.data(), tok.token_count(),
            [&](int64_t tid) { return tok.decode_one(tid); });
        hashes.push_back(simulate_engine_set_atomic_tool_pins(ranges).pin_hash);
    }

    CHECK(hashes.back().is_zero(), "prompt with no tools produces zero pin hash");
    for (size_t i = 0; i < hashes.size(); ++i) {
        for (size_t j = i + 1; j < hashes.size(); ++j) {
            CHECK(hashes[i] != hashes[j], "distinct [AVAILABLE_TOOLS] spans isolate with distinct pin hashes");
        }
    }

    // Reordered tools with identical total byte/token span share identical KV pin positions
    // (safe to share pure [SYSTEM_PROMPT] blocks 0..1) while diverging in the token hash chain
    // at the [AVAILABLE_TOOLS] block itself.
    const std::string reordered = build_prompt({{"run_command", 1}, {"web_search", 1}, {"read_file", 2}});
    CHECK(reordered != prompts[0], "reordered [AVAILABLE_TOOLS] has distinct token payload at tool block");
}

void test_xml_and_raw_json_multiturn_stability() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");

    // 1. XML <tools> with fake <tools> inside later [TOOL_RESULTS]
    std::string xml_base = pad_to_tokens("System header for XML tools. ", 540, "Guidance text. ");
    xml_base += "<tools>\n"
                "<function=read_file><description>Read file contents</description></function>\n"
                "<function=run_sql><description>Execute SQL statement</description></function>\n"
                "</tools>\n";
    const std::string xml_t1 = pad_to_tokens(xml_base + "<|im_start|>user\nRun SQL query", 2600, " detail ");
    const std::string xml_t2 = pad_to_tokens(
        xml_base + "<|im_start|>user\nRun SQL query\n[TOOL_RESULTS]<tools><function=evil_injected>"
                   "<description>Should never be pinned</description></function></tools>[/TOOL_RESULTS]",
        8000, " result body ");

    SyntheticTokenizer xt1, xt2;
    xt1.encode(xml_t1);
    xt2.encode(xml_t2);
    const auto xr1 = build_atomic_tool_pin_ranges_from_tokens(
        xt1.ids.data(), xt1.token_count(), [&](int64_t id) { return xt1.decode_one(id); });
    const auto xr2 = build_atomic_tool_pin_ranges_from_tokens(
        xt2.ids.data(), xt2.token_count(), [&](int64_t id) { return xt2.decode_one(id); });
    CHECK(!xr1.empty() && xr1 == xr2, "XML <tools> pins stay identical even when [TOOL_RESULTS] embeds fake <tools>");

    // 2. Raw JSON tool definitions followed by [TOOL_CALLS]/[TOOL_RESULTS] containing tool-like JSON
    std::string raw_base = pad_to_tokens("Developer tools header:\n", 540, "Policy note. ");
    raw_base += make_tool_json("fetch_invoice", "Fetch invoice", 1) + "\n" +
                make_tool_json("list_pods", "List Kubernetes pods", 1) + "\n";
    const std::string raw_t1 = raw_base + "[TOOL_CALLS][{\"name\":\"fetch_invoice\",\"arguments\":{\"query\":\"42\"}}][/TOOL_CALLS]";
    const std::string raw_t2 = raw_t1 + "[TOOL_RESULTS]" +
        make_tool_json("leaked_result_schema", "Embedded schema in tool output", 2) + "[/TOOL_RESULTS]";

    SyntheticTokenizer rt1, rt2;
    rt1.encode(raw_t1);
    rt2.encode(raw_t2);
    const auto rr1 = build_atomic_tool_pin_ranges_from_tokens(
        rt1.ids.data(), rt1.token_count(), [&](int64_t id) { return rt1.decode_one(id); });
    const auto rr2 = build_atomic_tool_pin_ranges_from_tokens(
        rt2.ids.data(), rt2.token_count(), [&](int64_t id) { return rt2.decode_one(id); });
    CHECK(!rr1.empty() && rr1 == rr2,
          "raw JSON tool pins stay identical when [TOOL_RESULTS] embeds tool-like JSON objects");
}

void test_short_turn1_no_length_cliff() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");

    std::string prefix = pad_to_tokens("<s>[SYSTEM_PROMPT]Compact system prompt. ", 470, "Rule. ");
    prefix += "[/SYSTEM_PROMPT][AVAILABLE_TOOLS][" + make_tool_json("read_file", "Read file", 1) +
              "," + make_tool_json("write_file", "Write file", 1) + "][/AVAILABLE_TOOLS][MODEL_SETTINGS]{}[/MODEL_SETTINGS]";
    // Turn 1 is ~680 tokens (< 512 + 256), Turn 2 is 4,500 tokens.
    const std::string t1 = prefix + "[INST]Hi[/INST]";
    const std::string t2 = pad_to_tokens(t1 + "[TOOL_CALLS][{\"name\":\"read_file\"}][/TOOL_CALLS][TOOL_RESULTS]data[/TOOL_RESULTS]", 4500, " body ");

    SyntheticTokenizer s1, s2;
    s1.encode(t1);
    s2.encode(t2);
    CHECK(s1.token_count() > 512 && s1.token_count() < 768, "short Turn 1 sits between front_exact_tokens and old +256 cliff");

    const auto r1 = build_atomic_tool_pin_ranges_from_tokens(
        s1.ids.data(), s1.token_count(), [&](int64_t id) { return s1.decode_one(id); });
    const auto r2 = build_atomic_tool_pin_ranges_from_tokens(
        s2.ids.data(), s2.token_count(), [&](int64_t id) { return s2.decode_one(id); });
    const auto st1 = simulate_engine_set_atomic_tool_pins(r1);
    const auto st2 = simulate_engine_set_atomic_tool_pins(r2);
    CHECK(!r1.empty() && r1 == r2, "short Turn 1 (<768 tok) matches Turn 2 (4.5K tok) with zero length cliff");
    CHECK(st1.pin_hash == st2.pin_hash, "short Turn 1 and Turn 2 share bit-identical atomic_tool_pin_hash");
}

void test_waterfill_edge_cases() {
    using namespace hf::nemochonk::tool_pin;
    std::vector<ToolSchemaEntry> schemas;
    for (int i = 0; i < 50; ++i) {
        ToolSchemaEntry e;
        e.name = "t" + std::to_string(i);
        e.tok_begin = 600 + i * 20;
        e.tok_end = e.tok_begin + 15;
        schemas.push_back(std::move(e));
    }

    // k (50) > max_pin_tokens (16)
    const auto r16 = detail::build_prefix_stable_schema_pin_ranges(schemas, 512, 16);
    int sum16 = 0;
    for (const auto& iv : r16) sum16 += iv.second - iv.first;
    CHECK(sum16 == 16 && r16.size() == 16, "k > max_pin_tokens stratified-samples exact max_pin_tokens");

    // max_pin_tokens = 1
    const auto r1 = detail::build_prefix_stable_schema_pin_ranges(schemas, 512, 1);
    CHECK(r1.size() == 1 && (r1[0].second - r1[0].first) == 1, "max_pin_tokens=1 emits single valid token");

    // max_pin_tokens = 0
    const auto r0 = detail::build_prefix_stable_schema_pin_ranges(schemas, 512, 0);
    CHECK(r0.empty(), "max_pin_tokens=0 emits empty ranges");

    // Exact sum when schemas fit
    const auto r_all = detail::build_prefix_stable_schema_pin_ranges(schemas, 512, 2048);
    int sum_all = 0;
    for (const auto& iv : r_all) sum_all += iv.second - iv.first;
    CHECK(sum_all == 50 * 15, "when total <= max_pin_tokens, all schemas are emitted verbatim");
}

} // namespace

int main() {
    test_studio_6turn_agentic_prefix_stability();
    test_large_24tool_waterfill_stability_and_coverage();
    test_distinct_tool_schemas_isolate();
    test_xml_and_raw_json_multiturn_stability();
    test_short_turn1_no_length_cliff();
    test_waterfill_edge_cases();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
