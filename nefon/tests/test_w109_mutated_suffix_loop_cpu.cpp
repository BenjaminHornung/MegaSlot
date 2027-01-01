// W109 Opus CPU unit test (0% GPU, ASan+UBSan): Prong 5 mutated-suffix loop-breaker.
//  - live :4481 runaway ".hip.hip.hip...(24x)...cu' -o -name '...h' -o ... hpp/cuh" (tool_call phase)
//  - alternative tokenizations (".hip" single token, "." + "hip", ".h" + "ip")
//  - 4-gram diversity prong on a mutated clause with motif runs < 16
//  - zero false positives: real C++ source, JSON arrays (numeric/bool/varied records),
//    markdown tables, ASCII rulers, repeated indentation, base64 zero padding, hex constants
//  - env gate NEFON_CONTENT_LOOP_MUTATED_SUFFIX (default 1, "0"/"off"/"false" disable)
#include "nemochonk_http_server.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hf;
using namespace hf::nemochonk;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Deterministic toy BPE-ish tokenizer: letter runs (optionally with one leading space),
// single digits, single punctuation, whitespace runs. Pieces map to stable ids.
struct ToyTok {
    std::unordered_map<std::string, int64_t> ids;
    int64_t id(const std::string& p) {
        auto it = ids.find(p);
        if (it != ids.end()) return it->second;
        const int64_t v = static_cast<int64_t>(ids.size()) + 1000;
        ids.emplace(p, v);
        return v;
    }
    std::vector<std::string> split(const std::string& s) const {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            size_t j = i + 1;
            if (c == ' ' && i + 1 < s.size() && std::isalpha(static_cast<unsigned char>(s[i + 1]))) {
                j = i + 1;
                while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            } else if (std::isalpha(c) || c == '_') {
                while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            } else if (c == ' ' || c == '\t') {
                while (j < s.size() && (s[j] == ' ' || s[j] == '\t')) ++j;
            }
            out.emplace_back(s.substr(i, j - i));
            i = j;
        }
        return out;
    }
};

PersistentContentLoopGuard make_guard(bool tool_phase) {
    PersistentContentLoopGuard g;
    g.allow_tool_call_latch = true;
    g.ws_norm_enabled = true;
    g.mutated_suffix_enabled = true;
    if (tool_phase) g.note_tool_call_started();
    return g;
}

// Feed pieces; emulate the server per-token hard-stop poll. Returns token index of stop or -1.
long feed_pieces(PersistentContentLoopGuard& g, ToyTok& tt, const std::vector<std::string>& pieces) {
    long n = 0;
    for (const auto& p : pieces) {
        g.observe(tt.id(p), p);
        ++n;
        if (g.mutated_suffix_hard_stop()) return n;
    }
    return -1;
}

long feed_text(PersistentContentLoopGuard& g, ToyTok& tt, const std::string& text) {
    return feed_pieces(g, tt, tt.split(text));
}

std::string rep(const std::string& s, int n) {
    std::string o;
    for (int i = 0; i < n; ++i) o += s;
    return o;
}

// Exact shape of the live runaway (outer ~150-char clause mutating the extension).
std::string live_hip_runaway(int clauses, int hip_reps) {
    static const char* kExt[] = {"cu", "h", "hpp", "cuh"};
    std::string s = "find nefon -type f \\( -name 'nemochonk_dsa_kernels_gfx906";
    for (int c = 0; c < clauses; ++c) {
        s += rep(".hip", hip_reps);
        s += ".";
        s += kExt[c % 4];
        s += "' -o -name 'nemochonk_dsa_kernels_gfx906";
    }
    return s;
}

void test_live_hip_runaway() {
    {   // toy tokenizer: "." + "hip" (period 2), tool_call phase
        ToyTok tt;
        auto g = make_guard(/*tool_phase=*/true);
        const long at = feed_text(g, tt, live_hip_runaway(400, 24));
        check(at > 0, "live .hip x24 runaway hard-stops (tool_call phase)");
        check(at > 0 && at < 64, "live .hip runaway stops within first clause (< 64 tokens)");
        check(g.mutated_suffix_kind() == 1 && g.mutated_suffix_period() == 2,
              "live .hip runaway: kind=motif_streak period=2");
        std::string r;
        check(g.check(r) && g.last_trigger == ContentLoopTrigger::MutatedSuffix,
              "check() reports MutatedSuffix even with tool_call_active");
        check(std::string(content_loop_trigger_reason(g.last_trigger)) == "content_loop:mutated_suffix",
              "trigger reason string");
        check(!g.ws_norm_hard_stop(), "ws_norm alone did NOT catch it (reproduces live miss)");
    }
    {   // ws_norm-only guard misses the live runaway entirely (regression evidence)
        ToyTok tt;
        PersistentContentLoopGuard g;
        g.allow_tool_call_latch = true;
        g.ws_norm_enabled = true;
        g.note_tool_call_started();
        std::string r;
        bool hit = false;
        for (const auto& p : tt.split(live_hip_runaway(120, 24))) {
            g.observe(tt.id(p), p);
            if (g.due_for_check()) { g.mark_checked(); hit |= g.check(r); }
            if (g.ws_norm_hard_stop()) hit = true;
        }
        std::printf("  info: ws_norm-only on live runaway hit=%d\n", hit ? 1 : 0);
        check(!g.mutated_suffix_hard_stop(), "prong 5 disabled => no mutated-suffix latch");
    }
    {   // single-token ".hip" (period 1)
        ToyTok tt;
        auto g = make_guard(true);
        std::vector<std::string> pieces = {"find", " .", " -name", " '", "foo"};
        for (int i = 0; i < 40; ++i) pieces.push_back(".hip");
        const long at = feed_pieces(g, tt, pieces);
        check(at > 0 && g.mutated_suffix_period() == 1, "single-token .hip motif (period 1) x16 stops");
        check(at == 5 + 16, "period-1 motif stops exactly at 16th repeat");
    }
    {   // ".h" + "ip" (period 2) and ".hi"+"p"+"." style period 3
        ToyTok tt;
        auto g = make_guard(false);
        std::vector<std::string> pieces = {"x"};
        for (int i = 0; i < 40; ++i) { pieces.push_back(".h"); pieces.push_back("ip"); }
        check(feed_pieces(g, tt, pieces) == 1 + 32, ".h+ip period-2 stops at 16th repeat (answer phase)");
        ToyTok t2;
        auto g2 = make_guard(false);
        std::vector<std::string> p2 = {"x"};
        for (int i = 0; i < 40; ++i) { p2.push_back("_"); p2.push_back("hip"); p2.push_back("."); }
        check(feed_pieces(g2, t2, p2) == 1 + 48, "period-3 motif stops at 16th repeat");
    }
    {   // 15 repeats must NOT stop
        ToyTok tt;
        auto g = make_guard(false);
        std::string s = "name 'kernels" + rep(".hip", 15) + ".cu' and then something else entirely.";
        check(feed_text(g, tt, s) < 0, ".hip x15 (below threshold) does not stop");
    }
}

void test_diversity_prong() {
    // Motif runs capped at 12 (< 16): only the 4-gram diversity prong can catch it.
    ToyTok tt;
    auto g = make_guard(true);
    const long at = feed_text(g, tt, live_hip_runaway(400, 12));
    check(at > 0, "mutated clause with .hip x12 stops via diversity prong");
    check(g.mutated_suffix_kind() == 2, "diversity prong kind=2");
    check(at >= PersistentContentLoopGuard::kMsDivMinTokens, "diversity prong respects 512-token warmup");
    std::printf("  info: diversity stop at token %ld, permille=%d\n", at, g.mutated_suffix_diversity_permille());
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void expect_no_stop(const std::string& text, const char* what, bool tool_phase = false) {
    ToyTok tt;
    auto g = make_guard(tool_phase);
    const long at = feed_text(g, tt, text);
    if (at >= 0) {
        std::fprintf(stderr, "  false positive in %s at token %ld kind=%d period=%d div=%d\n", what, at,
                     g.mutated_suffix_kind(), g.mutated_suffix_period(), g.mutated_suffix_diversity_permille());
    }
    check(at < 0, what);
}

void test_negatives(const char* src_root) {
    // Real source files (legit code, heavy indentation, repeated idioms).
    const char* files[] = {
        "nefon/include/nemochonk_http_server.hpp",
        "nefon/include/live_session_monitor.hpp",
        "nefon/pro7_sidecar/pro7_sidecar_main.cpp",
        "nefon/pro7_sidecar/pro7_dsa_kernels_gfx906.cu",
        "nefon/include/settings_registry.hpp",
    };
    for (const char* f : files) {
        const std::string path = std::string(src_root) + "/" + f;
        std::string text = read_file(path.c_str());
        if (text.size() > 400000) text.resize(400000);
        check(!text.empty(), "read negative-corpus source file");
        // Feed in 64 KiB slices as separate turns so warmup/diversity is exercised many times.
        for (size_t off = 0; off < text.size(); off += 65536) {
            expect_no_stop(text.substr(off, 65536), f, /*tool_phase=*/true);
        }
    }
    // JSON arrays.
    {
        std::string a = "[";
        for (int i = 0; i < 600; ++i) a += (i ? ", " : "") + std::string("0");
        a += "]";
        expect_no_stop(a, "JSON numeric zeros array x600");
        std::string b = "{\"mask\": [";
        for (int i = 0; i < 600; ++i) b += (i ? ", " : "") + std::string(i % 7 ? "true" : "false");
        b += "]}";
        expect_no_stop(b, "JSON bool array x600");
        std::string n = "[";
        for (int i = 0; i < 400; ++i) n += (i ? ", " : "") + std::string("null");
        n += "]";
        expect_no_stop(n, "JSON null array x400");
        std::string c = "[\n";
        for (int i = 0; i < 300; ++i) {
            c += "  {\"id\": " + std::to_string(i * 37 % 1000) + ", \"name\": \"item_" + std::to_string(i) +
                 "\", \"enabled\": " + (i % 3 ? "true" : "false") + ", \"weight\": 0." + std::to_string(i % 97) + "},\n";
        }
        c += "]\n";
        expect_no_stop(c, "JSON varied records x300", true);
    }
    // Markdown tables.
    {
        std::string t = "| Tokens | Speed | Status | Notes |\n|---|---|---|---|\n";
        for (int i = 0; i < 200; ++i)
            t += "| " + std::to_string(1000 + i * 512) + " | " + std::to_string(100 + i % 17) + " | ok | yes |\n";
        expect_no_stop(t, "markdown table x200 rows");
        std::string t2 = "| yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |\n";
        expect_no_stop(rep(t2, 60), "markdown table of identical yes cells");
    }
    // ASCII rulers / dividers / indentation.
    {
        expect_no_stop(rep("=", 2000) + "\n" + rep("-", 2000) + "\n" + rep("#", 500) + rep("*", 500) + rep(".", 500),
                       "ASCII rulers");
        std::string ind;
        for (int i = 0; i < 300; ++i) ind += std::string(static_cast<size_t>(i % 40) * 2, ' ') + "x = f(x" + std::to_string(i) + ")\n";
        expect_no_stop(ind, "repeated growing indentation");
        expect_no_stop(rep("    \n", 500), "whitespace-only lines");
        expect_no_stop(rep("../", 200) + "file.txt", "../../ path chain");
        expect_no_stop(rep(")", 300) + rep("}", 300) + rep(">", 300), "closing delimiter runs");
    }
    // Base64 zero padding / hex constants / long digit runs.
    {
        expect_no_stop("data:image/png;base64,iVBORw0KGgo" + rep("AAAA", 300) + "SUVORK5CYII=", "base64 AAAA padding");
        expect_no_stop("constexpr uint64_t kZero = 0x" + rep("0", 64) + "ULL; uint64_t m = 0xFFFFFFFFFFFFFFFFULL;", "hex zero constants");
        std::string h;
        for (int i = 0; i < 200; ++i) h += "0x" + rep("00", 8) + ", ";
        expect_no_stop(h, "hex zero table");
        expect_no_stop(rep("xxxx", 200), "xxxx placeholder run");
    }
    // Prose (varied).
    {
        std::string p;
        const char* w[] = {"the", "decode", "path", "spills", "to", "Pro", "VII", "when", "position", "exceeds",
                           "hot", "window", "and", "each", "layer", "performs", "a", "remote", "attention", "call"};
        uint32_t x = 12345;
        for (int i = 0; i < 3000; ++i) {
            x = x * 1103515245u + 12345u;
            p += std::string(" ") + w[(x >> 16) % 20];
            if (i % 17 == 16) p += ".";
        }
        expect_no_stop(p, "pseudo-random prose x3000 words");
    }
}

void test_env_gate() {
    ::unsetenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX");
    check(resolve_content_loop_mutated_suffix_from_env(), "default enabled");
    ::setenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX", "0", 1);
    check(!resolve_content_loop_mutated_suffix_from_env(), "0 disables");
    ::setenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX", "OFF", 1);
    check(!resolve_content_loop_mutated_suffix_from_env(), "OFF disables");
    ::setenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX", "false", 1);
    check(!resolve_content_loop_mutated_suffix_from_env(), "false disables");
    ::setenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX", "1", 1);
    check(resolve_content_loop_mutated_suffix_from_env(), "1 enables");
    ::unsetenv("NEFON_CONTENT_LOOP_MUTATED_SUFFIX");
    // reset() clears latch
    ToyTok tt;
    auto g = make_guard(false);
    feed_text(g, tt, "a" + rep(".hip", 30));
    check(g.mutated_suffix_hard_stop(), "latched before reset");
    g.reset();
    check(!g.mutated_suffix_hard_stop() && g.mutated_suffix_kind() == 0, "reset clears prong 5 state");
    PersistentContentLoopGuard off;
    off.allow_tool_call_latch = true;
    feed_text(off, tt, "a" + rep(".hip", 30));
    check(!off.mutated_suffix_hard_stop(), "struct default (disabled) never latches (think guard unaffected)");
}

void test_w124_c2_tool_regex_pipe_runaway() {
    // Live W124B rid=13 (39,185 tokens in tool_call): "'V2|K4V2|K4V2|K4V2|...'"
    // Period 5 tokenization: "|" + "K" + "4" + "V" + "2"
    {
        ToyTok tt;
        auto g = make_guard(/*tool_phase=*/true);
        const std::string s = "{\"pattern\": \"V2" + rep("|K4V2", 80) + "\"}";
        const long at = feed_text(g, tt, s);
        check(at > 0 && at < 220, "W124-C2 live |K4V2 period-5 tool_call runaway hard-stops quickly (<220 tok)");
        check(g.mutated_suffix_kind() == 1 && g.mutated_suffix_period() == 5,
              "W124-C2 |K4V2 period-5 motif detected");
    }
    // Period 4 tokenization: "|K" + "4" + "V" + "2"
    {
        ToyTok tt;
        auto g = make_guard(/*tool_phase=*/true);
        std::vector<std::string> pieces = {"{\"pattern\":", "\"V2"};
        for (int i = 0; i < 50; ++i) {
            pieces.push_back("|K");
            pieces.push_back("4");
            pieces.push_back("V");
            pieces.push_back("2");
        }
        const long at = feed_pieces(g, tt, pieces);
        check(at == 2 + 4 * 32, "W124-C2 |K4V2 period-4 stops exactly at 32nd repeat");
    }
    // Below threshold (31 repeats) must NOT fire, and Markdown table with spaces/newlines inside tool_call must NOT fire.
    {
        ToyTok tt;
        auto g = make_guard(/*tool_phase=*/true);
        const std::string s = "{\"pattern\": \"V2" + rep("|K4V2", 31) + "\"}";
        check(feed_text(g, tt, s) < 0, "W124-C2 |K4V2 x31 (below 32 threshold) does not stop");
        std::string t2 = "| yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |\n";
        expect_no_stop(rep(t2, 60), "W124-C2 markdown table in tool_call stays clean", /*tool_phase=*/true);
        std::string n = "[";
        for (int i = 0; i < 400; ++i) n += (i ? ", " : "") + std::string("null");
        n += "]";
        expect_no_stop(n, "W124-C2 JSON null array in tool_call stays clean", /*tool_phase=*/true);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* root = (argc > 1) ? argv[1] : ".";
    test_live_hip_runaway();
    test_w124_c2_tool_regex_pipe_runaway();
    test_diversity_prong();
    test_negatives(root);
    test_env_gate();
    std::printf("test_w109_mutated_suffix_loop_cpu: %d passed, %d failed\n", g_checks - g_fails, g_fails);
    return g_fails ? 1 : 0;
}
