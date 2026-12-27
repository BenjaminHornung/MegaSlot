#include "nemochonk_tool_schema_index.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// Mirrors NemoChonkEngine::maybe_inject_tool_pins_row0 (A8') for pure-CPU contract checks.
void a8_inject_ref(
    std::vector<int32_t>& sel_ids,
    int32_t& sel_cnt,
    const std::vector<int32_t>& pins,
    int32_t causal_end,
    int32_t cap)
{
    if (pins.empty() || causal_end <= 4 || cap <= 0) return;
    const int32_t cur_cnt = std::clamp(sel_cnt, 0, cap);
    for (int32_t i = 0; i < cur_cnt; ++i) {
        if (sel_ids[i] < 0 || sel_ids[i] >= causal_end) return;
    }
    const int32_t rec_start = std::max<int32_t>(0, causal_end - 256);
    std::vector<int32_t> uniq;
    uniq.reserve(pins.size());
    for (int32_t p : pins) {
        if (p < 0 || p >= causal_end) continue;
        if (std::find(uniq.begin(), uniq.end(), p) == uniq.end()) uniq.push_back(p);
    }
    auto prot = [&](int32_t id) {
        return (id >= 0 && id < 4) ||
               (id >= rec_start && id < causal_end) ||
               std::find(uniq.begin(), uniq.end(), id) != uniq.end();
    };
    std::vector<int32_t> new_pins;
    for (int32_t pid : uniq) {
        bool dup = false;
        for (int32_t i = 0; i < cur_cnt; ++i) {
            if (sel_ids[i] == pid) { dup = true; break; }
        }
        if (!dup) new_pins.push_back(pid);
    }
    int32_t victims = cap - cur_cnt;
    for (int32_t i = cur_cnt - 1; i >= 0; --i) {
        if (!prot(sel_ids[i])) ++victims;
    }
    if (static_cast<int32_t>(new_pins.size()) > victims) return;
    int32_t cnt = cur_cnt;
    int32_t rep = cap - 1;
    for (int32_t pid : new_pins) {
        if (cnt < cap) {
            sel_ids[cnt++] = pid;
            continue;
        }
        while (rep >= 0 && prot(sel_ids[rep])) --rep;
        sel_ids[rep--] = pid;
    }
    sel_cnt = cnt;
}

void test_env_gate_opt_in() {
    using hf::nemochonk::tool_pin::atomic_tool_schema_enabled;
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", nullptr);
        CHECK(!atomic_tool_schema_enabled(), "unset env must default disabled");
    }
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "0");
        CHECK(!atomic_tool_schema_enabled(), "0 must be disabled");
    }
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "off");
        CHECK(!atomic_tool_schema_enabled(), "off must be disabled");
    }
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "1");
        CHECK(atomic_tool_schema_enabled(), "1 must enable");
    }
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "true");
        CHECK(atomic_tool_schema_enabled(), "true must enable");
    }
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "on");
        CHECK(atomic_tool_schema_enabled(), "on must enable");
    }
}

void test_xml_and_json_extraction() {
    using namespace hf::nemochonk::tool_pin;
    const std::string xml_prompt =
        "System header.\n<tools>\n"
        "<function=run_sql_query><description>Execute read-only SQL query against analytics warehouse</description>"
        "<parameter name=\"sql\">Query string</parameter></function>\n"
        "<function=send_email><description>Send SMTP notification message to recipient</description>"
        "<parameter name=\"to\">Email address</parameter></function>\n"
        "</tools>\nUser asks something.";
    const auto xml = extract_tool_schemas_from_text(xml_prompt);
    CHECK(xml.size() == 2, "xml extraction should find 2 functions");
    if (xml.size() == 2) {
        CHECK(xml[0].name == "run_sql_query", "first xml tool name");
        CHECK(xml[1].name == "send_email", "second xml tool name");
        CHECK(xml[0].byte_begin < xml[0].byte_end && xml[0].byte_end <= xml[1].byte_begin,
              "xml spans ordered and non-overlapping");
        const std::string dir = format_tool_directory(xml, 512);
        CHECK(dir.find("run_sql_query") != std::string::npos && dir.find("send_email") != std::string::npos,
              "tool directory lists all parsed names");
    }

    const std::string json_prompt =
        "Developer tools:\n"
        "{\"type\":\"function\",\"function\":{\"name\":\"fetch_invoice\",\"description\":\"Fetch billing invoice\",\"parameters\":{\"type\":\"object\",\"properties\":{\"invoice_id\":{\"type\":\"string\"}}}}}\n"
        "{\"name\":\"list_pods\",\"description\":\"List Kubernetes pods\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"namespace\":{\"type\":\"string\"}}}}\n"
        "{\"name\":\"create_ticket\",\"description\":\"Open Jira ticket\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\"}}}}\n";
    const auto js = extract_tool_schemas_from_text(json_prompt);
    CHECK(js.size() == 3, "json extraction should find OpenAI + MCP + Anthropic tools");
    if (js.size() == 3) {
        CHECK(js[0].name == "fetch_invoice", "OpenAI nested name");
        CHECK(js[1].name == "list_pods", "MCP inputSchema name");
        CHECK(js[2].name == "create_ticket", "Anthropic input_schema name");
    }

    const std::string gemini_prompt =
        "{\"function_declarations\":["
        "{\"name\":\"get_weather\",\"description\":\"Forecast temperature and rain\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}},"
        "{\"name\":\"calc_tax\",\"description\":\"Compute VAT rate for region\",\"parameters\":{\"type\":\"object\",\"properties\":{\"region\":{\"type\":\"string\"}}}}"
        "]}\n";
    const auto gm = extract_tool_schemas_from_text(gemini_prompt);
    CHECK(gm.size() == 2, "Gemini function_declarations should extract 2 tools");
}

void test_bm25_mmr_b050() {
    using namespace hf::nemochonk::tool_pin;
    // Deliberately make run_sql_query verbose to verify b=0.50 does not over-penalize rich schemas.
    std::string verbose_sql =
        "<function=run_sql_query><description>Run analytical SQL query against PostgreSQL warehouse tables</description>";
    for (int i = 0; i < 20; ++i) {
        verbose_sql += " <parameter name=\"opt_col_" + std::to_string(i) + "\">Optional filter column documentation text</parameter>";
    }
    verbose_sql += "</function>";
    const std::string email_tool =
        "<function=send_email><description>Send email notifications via SMTP relay</description></function>";
    const std::string weather_tool =
        "<function=get_weather><description>Fetch local weather forecast and wind speed</description></function>";

    const std::string prompt = "<tools>\n" + verbose_sql + "\n" + email_tool + "\n" + weather_tool + "\n</tools>\n";
    const auto schemas = extract_tool_schemas_from_text(prompt);
    CHECK(schemas.size() == 3, "bm25 test parses 3 schemas");

    std::vector<std::string_view> docs;
    for (const auto& s : schemas) docs.push_back(std::string_view(prompt).substr(s.byte_begin, s.byte_end - s.byte_begin));   // view into `prompt` (a std::string::substr temporary would dangle)

    detail::SchemaScoreConfig cfg;
    cfg.bm25_k1 = 1.2f;
    cfg.bm25_b = 0.50f;
    cfg.mmr_lambda = 0.85f;
    const auto direct = detail::select_schemas_bm25_mmr(
        docs, "Please invoke run_sql_query to query the revenue warehouse table", 2, cfg);
    CHECK(!direct.empty() && direct[0] == 0, "select_schemas_bm25_mmr returns run_sql_query first with b=0.50");

    const auto picked = select_relevant_tool_schemas(
        schemas, prompt, "Please invoke run_sql_query to query the revenue warehouse table", 2);
    CHECK(!picked.empty() && picked[0] == 0, "select_relevant_tool_schemas returns run_sql_query first");
}

void test_build_pin_ranges_text_and_tokens() {
    using namespace hf::nemochonk::tool_pin;
    std::string prompt;
    prompt += std::string(1200, 'x'); // push schemas well past front_exact_tokens=512
    prompt += "\n<tools>\n";
    prompt += "<function=get_weather><description>Fetch weather temperature forecast for city</description>"
              "<parameter name=\"city\">City name string</parameter></function>\n";
    prompt += "<function=run_sql_query><description>Run SQL warehouse query and aggregate metrics</description>"
              "<parameter name=\"sql\">SQL query statement</parameter></function>\n";
    prompt += "</tools>\n";
    prompt += std::string(1600, 'y');
    prompt += "\nUser: Please execute run_sql_query to inspect daily warehouse metrics.\n";

    // One char per synthetic token for exact span checking.
    const int total_tokens = static_cast<int>(prompt.size());
    std::vector<int32_t> token_ids(static_cast<size_t>(total_tokens));
    for (int i = 0; i < total_tokens; ++i) token_ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    auto decode_one = [&](int32_t tid) { return std::string(1, prompt[static_cast<size_t>(tid)]); };

    // Disabled -> empty
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "0");
        const auto off_txt = build_atomic_tool_pin_ranges(prompt, total_tokens, 512, 2, 2048);
        const auto off_tok = build_atomic_tool_pin_ranges_from_tokens(token_ids.data(), total_tokens, decode_one, 512, 2, 2048);
        CHECK(off_txt.empty() && off_tok.empty(), "disabled gate produces no ranges");
    }
    // Enabled -> valid sorted merged overflowing ranges
    {
        EnvGuard g("NEFON_ATOMIC_TOOL_PIN", "1");
        const auto r_txt = build_atomic_tool_pin_ranges(
            prompt, total_tokens, 512, 1, 2048, [](int) { return 1; });
        const auto r_tok = build_atomic_tool_pin_ranges_from_tokens(
            token_ids.data(), total_tokens, decode_one, 512, 1, 2048);
        CHECK(!r_txt.empty() && !r_tok.empty(), "enabled gate emits pin ranges for overflowing tool schema");
        CHECK(r_txt == r_tok, "text and token-array paths match identically with 1-byte tokens");
        int sum_len = 0;
        for (size_t i = 0; i < r_tok.size(); ++i) {
            CHECK(r_tok[i].first >= 512 && r_tok[i].second > r_tok[i].first && r_tok[i].second <= total_tokens,
                  "pin range clipped within [front_exact, total_tokens]");
            if (i > 0) CHECK(r_tok[i].first > r_tok[i - 1].second, "pin ranges strictly merged and sorted");
            sum_len += r_tok[i].second - r_tok[i].first;
        }
        CHECK(sum_len <= 2048, "total pin tokens bounded by max_pin_tokens");
        if (!r_tok.empty()) {
            std::string covered;
            for (const auto& iv : r_tok) {
                covered += prompt.substr(
                    static_cast<size_t>(iv.first),
                    static_cast<size_t>(iv.second - iv.first));
            }
            CHECK(covered.find("get_weather") != std::string::npos, "prefix-stable ranges cover get_weather");
            CHECK(covered.find("run_sql_query") != std::string::npos, "prefix-stable ranges cover run_sql_query");

            // Mutating the trailing user query must NOT change the returned pin ranges (Block-0 cache stability).
            std::string prompt2 = prompt;
            prompt2 += "\n[TOOL_CALLS][{\"name\":\"get_weather\"}][/TOOL_CALLS][TOOL_RESULTS]sunny 22C[/TOOL_RESULTS]\n";
            const int total_tokens2 = static_cast<int>(prompt2.size());
            std::vector<int32_t> token_ids2(static_cast<size_t>(total_tokens2));
            for (int i = 0; i < total_tokens2; ++i) token_ids2[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            auto decode_one2 = [&](int32_t tid) { return std::string(1, prompt2[static_cast<size_t>(tid)]); };
            const auto r_tok2 = build_atomic_tool_pin_ranges_from_tokens(
                token_ids2.data(), total_tokens2, decode_one2, 512, 1, 2048);
            CHECK(r_tok2 == r_tok, "appending tool calls/results preserves bit-identical pin ranges");
        }

        // Non-tool prompt -> empty
        const std::string plain(3000, 'a');
        std::vector<int32_t> plain_ids(plain.size(), 0);
        const auto r_plain = build_atomic_tool_pin_ranges_from_tokens(
            plain_ids.data(), static_cast<int>(plain.size()),
            [](int32_t) { return std::string("a"); }, 512, 2, 2048);
        CHECK(r_plain.empty(), "non-tool prompt yields empty ranges");
    }
}

void test_tekken_pin_ranges() {
    using namespace hf::nemochonk::tool_pin;
    EnvGuard gate("NEFON_ATOMIC_TOOL_PIN", "1");
    const std::string real =
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}})";
    const std::string mounted =
        R"({"name":"mounted_manifest","description":"Mounted manifest","parameters":{"type":"object"}})";
    auto scan = [](const std::string& prompt, int& head_decodes) {
        const int total_tokens = static_cast<int>(prompt.size());
        std::vector<int32_t> token_ids(prompt.size());
        for (int32_t i = 0; i < total_tokens; ++i) token_ids[i] = i;
        return build_atomic_tool_pin_ranges_from_tokens(
            token_ids.data(), total_tokens,
            [&](int32_t id) {
                if (id < total_tokens - 512) ++head_decodes;
                return std::string(1, prompt[id]);
            }, 512, 4, 2048);
    };
    struct TestCase {
        int opener_at;
        const char* prose;
    };
    for (const auto& [opener_at, prose] : {
             TestCase{900, "System prose with a stray {"},
             TestCase{900, "System prose"},
             TestCase{2040, "System prose with a stray {"},
             TestCase{2300, "System prose with a stray {"}}) {
        std::string prompt = "<s>[SYSTEM_PROMPT]";
        prompt += prose;
        const std::string system_close = "[/SYSTEM_PROMPT]";
        prompt.resize(static_cast<size_t>(opener_at) - system_close.size(), ' ');
        prompt += system_close + "[AVAILABLE_TOOLS][";
        const int32_t begin = static_cast<int32_t>(prompt.size());
        prompt += real;
        const int32_t end = static_cast<int32_t>(prompt.size());
        prompt += "][/AVAILABLE_TOOLS]";
        const int wrapper_end = static_cast<int>(prompt.size());
        prompt += "[MODEL_SETTINGS]{}[/MODEL_SETTINGS]\n" + mounted;
        prompt.resize(8192, ' ');
        prompt += "User: get_weather and mounted_manifest";

        // One byte per token splits both wrapper tags, including an opener across the probe boundary.
        int head_decodes = 0;
        const auto ranges = scan(prompt, head_decodes);
        const std::vector<std::pair<int32_t, int32_t>> expected = {{begin, end}};
        CHECK(ranges == expected, "Tekken pins only the real schema span, excluding mounted JSON and stray prose");
        CHECK(head_decodes >= wrapper_end && head_decodes <= std::max(2048, wrapper_end + 63),
              "Tekken scan ends at the probe or the next cadence after its complete closing tag");
    }

    std::string no_tools = "<s>[SYSTEM_PROMPT]" + std::string(900, ' ') + mounted + std::string(1400, ' ') +
                           "[/SYSTEM_PROMPT][MODEL_SETTINGS]{}[/MODEL_SETTINGS][INST]";
    const int settings_end = static_cast<int>(no_tools.find("[MODEL_SETTINGS]") + sizeof("[MODEL_SETTINGS]") - 1);
    no_tools.resize(8192, ' ');
    int head_decodes = 0;
    CHECK(scan(no_tools, head_decodes).empty(), "long Tekken system header without tools produces no pins");
    CHECK(head_decodes >= settings_end && head_decodes <= settings_end + 63,
          "long Tekken header without tools stops scanning at model settings");

    std::string files_only = "<s>[MODEL_SETTINGS]{}[/MODEL_SETTINGS][INST]" + std::string(800, ' ') +
                             mounted + "[AVAILABLE_TOOLS][" + mounted + "][/AVAILABLE_TOOLS]";
    files_only.resize(8192, ' ');
    head_decodes = 0;
    CHECK(scan(files_only, head_decodes).empty() && head_decodes <= 2048,
          "Tekken without a system message ignores tool examples in user files");
    CHECK(extract_tool_schemas_from_text(files_only).empty(),
          "text scanner also rejects tool examples after model settings");

    std::string quoted = "<s>[SYSTEM_PROMPT]" + std::string(700, ' ') +
                         "[AVAILABLE_TOOLS][" + mounted + "][/AVAILABLE_TOOLS]" + std::string(1600, ' ') +
                         "[/SYSTEM_PROMPT][AVAILABLE_TOOLS][" + real + "][/AVAILABLE_TOOLS]";
    const auto schemas = extract_tool_schemas_from_text(quoted);
    CHECK(schemas.size() == 1 && schemas.front().name == "get_weather",
          "only the wrapper outside a Tekken system message declares tools");
    head_decodes = 0;
    const auto pins = scan(quoted, head_decodes);
    CHECK(pins.size() == 1 && pins.front().first == static_cast<int32_t>(quoted.find(real)),
          "a quoted wrapper does not end the token scan before the real block");
}

void test_sample_pin_positions() {
    using hf::nemochonk::tool_pin::sample_pin_positions;
    std::vector<int32_t> out;

    // Small overlapping + out-of-bounds ranges
    sample_pin_positions({{10, 14}, {12, 16}, {-5, 2}, {98, 120}}, 100, 16, out);
    const std::vector<int32_t> exp_small = {0, 1, 10, 11, 12, 13, 14, 15, 98, 99};
    CHECK(out == exp_small, "sample_pin_positions clips, merges, deduplicates, and sorts");

    // Stratified downsampling 2048 -> 256
    sample_pin_positions({{1000, 3048}}, 4096, 256, out);
    CHECK(out.size() == 256, "downsampling hits exact max_inject");
    CHECK(std::is_sorted(out.begin(), out.end()), "sampled positions sorted");
    CHECK(std::adjacent_find(out.begin(), out.end()) == out.end(), "sampled positions unique");
    CHECK(!out.empty() && out.front() == 1000 && out.back() == 3047, "downsampling covers both endpoints");

    // Empty / limit 0
    sample_pin_positions({{10, 20}}, 0, 16, out);
    CHECK(out.empty(), "limit 0 yields empty output");
    sample_pin_positions({{10, 20}}, 100, 0, out);
    CHECK(out.empty(), "max_inject 0 yields empty output");
}

void test_a8_cpu_injector_logic() {
    // Overflow with all-protected slots must skip the entire group without mutation.
    {
        std::vector<int32_t> ids = {0, 1, 2, 3, 290, 291, 292, 293}; // sinks + recency (end=300, rec_start=44)
        int32_t cnt = 8;
        const auto orig = ids;
        a8_inject_ref(ids, cnt, {50, 60}, 300, 8);
        CHECK(ids == orig && cnt == 8, "all-protected row skips whole pin group atomically");
    }
    // Already-placed requested pin in last slot must survive injection of a second pin.
    {
        std::vector<int32_t> ids = {0, 1, 100, 101, 102, 50};
        int32_t cnt = 6;
        a8_inject_ref(ids, cnt, {50, 60}, 1000, 6);
        CHECK(std::find(ids.begin(), ids.end(), 50) != ids.end(), "already-placed pin 50 preserved");
        CHECK(std::find(ids.begin(), ids.end(), 60) != ids.end(), "new pin 60 injected");
        CHECK(ids[5] == 50 && ids[4] == 60, "evicts slot 4 (102), not protected pin 50 at slot 5");
    }
    // Out-of-range id inside selection skips row without mutation.
    {
        std::vector<int32_t> ids = {0, 1, 999, 10};
        int32_t cnt = 4;
        const auto orig = ids;
        a8_inject_ref(ids, cnt, {20}, 500, 4);
        CHECK(ids == orig && cnt == 4, "invalid id in selection aborts row mutation");
    }
    // Free-slot fill path
    {
        std::vector<int32_t> ids = {0, 1, 2, -1, -1, -1};
        int32_t cnt = 3;
        a8_inject_ref(ids, cnt, {40, 40, 50}, 500, 6);
        CHECK(cnt == 5 && ids[3] == 40 && ids[4] == 50, "free slots filled deduplicated");
    }
}

} // namespace

int main() {
    test_env_gate_opt_in();
    test_xml_and_json_extraction();
    test_bm25_mmr_b050();
    test_build_pin_ranges_text_and_tokens();
    test_tekken_pin_ranges();
    test_sample_pin_positions();
    test_a8_cpu_injector_logic();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
