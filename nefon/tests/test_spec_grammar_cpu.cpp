// CPU test for speculative decoding under a grammar (packet #18, 3D). Exit code: 0 = passed.
//
//  1. the mask is sound: no token is legal in the mask that accept_token() rejects. A violation ends in
//     Phase::FailedOpen, i.e. the rest of the reply is unconstrained. (The mask may be stricter than the automaton.)
//  2. save() / restore() round trip
//  3. speculative output == plain masked decoding, for drafts that are right, wrong or illegal

#include "constrained_grammar.hpp"
#include "nemochonk_spec_grammar.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;
namespace sg = hf::nemochonk::spec_grammar;

namespace {
uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<std::string> make_vocab() {
    std::set<std::string> s;
    const char* parts[] = {
        "{\"", "\"}", "\"},", "\":", "\": ", "\": \"", "\", \"", "\",\"", ",", ", ", ": ", " {", "[", "]", "[]", "[\"", "\"]", "}}", "}]}", "\n", "\n  ", "  ", "    ", "\t",
        "name", "na", "me", "path", "pa", "th", "line", "li", "ne", "count", "ratio", "ok", "tags", "mode", "fast", "exact", "fa", "st", "ex", "act", "true", "false", "null", "tr", "ue",
        "src", "/", ".cu", ".hpp", "nefon", "_engine", "kernel", "\\n", "\\\"", "\\\\", "\\u00", "e4", "\xc3\xa4", "\xe2\x82\xac", "00", "000", "04", "12", "120", "7", "-", "-1", "1.", ".5",
        "e", "e+", "E-", "1e", "0.", "0"};
    constexpr size_t n_parts = sizeof(parts) / sizeof(parts[0]);
    for (const char* p : parts) s.insert(p);
    for (int b = 1; b < 256; ++b) s.insert(std::string(1, static_cast<char>(b)));
    std::vector<std::string> v(s.begin(), s.end());
    uint64_t r = 7;
    while (v.size() < 3000) {  // random concatenations: tokens that cross field borders
        std::string t;
        r = mix(r);
        for (int i = 0, n = 2 + static_cast<int>(r % 2); i < n; ++i) {
            r = mix(r);
            t += parts[r % n_parts];
        }
        if (s.insert(t).second) v.push_back(t);
    }
    v.push_back("</s>");
    return v;
}
}  // namespace

int main() {
    const auto toks = std::make_shared<std::vector<std::string>>(make_vocab());
    const int V = static_cast<int>(toks->size()), eos = V - 1;
    const auto vocab = GrammarVocabIndex::from_decoder(
        V, eos, [toks](int64_t i) { return (*toks)[static_cast<size_t>(i)]; }, [eos](int64_t i) { return i == eos; });
    const json str = {{"type", "string"}}, integer = {{"type", "integer"}}, number = {{"type", "number"}}, boolean = {{"type", "boolean"}};
    const std::vector<json> schemas = {
        {{"type", "object"},
         {"properties", {{"name", str}, {"line", integer}, {"ratio", number}, {"ok", boolean}}},
         {"required", {"name", "line", "ratio", "ok"}},
         {"additionalProperties", false}},
        {{"type", "object"},
         {"properties", {{"mode", {{"type", "string"}, {"enum", {"fast", "exact"}}}}, {"tags", {{"type", "array"}, {"items", str}}}, {"count", integer}}},
         {"required", {"mode", "tags", "count"}},
         {"additionalProperties", false}},
        {{"type", "object"},
         {"properties", {{"tags", {{"type", "array"}, {"items", {{"type", "object"}, {"properties", {{"path", str}, {"ratio", number}}}, {"required", {"path", "ratio"}}, {"additionalProperties", false}}}}}}},
         {"required", {"tags"}},
         {"additionalProperties", false}},
    };
    const size_t W = static_cast<size_t>(vocab->mask_words()), S = W + 3;  // a stride wider than the grammar vocabulary
    constexpr int K = 5;
    std::vector<uint32_t> m(S * (K + 1));
    size_t states = 0, unsound = 0, sessions = 0, wrong = 0, steps = 0, tokens = 0;

    for (size_t si = 0; si < schemas.size(); ++si) {
        for (uint64_t seed = 0; seed < 40; ++seed) {
            // the target may be any function of the context: here a hash
            auto emit = [&](const std::vector<int32_t>& ctx, const uint32_t* mask) {
                uint64_t h = mix(seed * 1000 + si), best = 0;
                for (size_t i = ctx.size() > 5 ? ctx.size() - 5 : 0; i < ctx.size(); ++i) h = mix(h ^ static_cast<uint64_t>(ctx[i]));
                h = mix(h ^ ctx.size());
                int32_t bi = -1;
                for (size_t w = 0; w < W; ++w)
                    for (uint32_t b = mask[w]; b; b &= b - 1) {
                        const int32_t id = static_cast<int32_t>(w * 32) + std::countr_zero(b);
                        const uint64_t s = mix(h ^ static_cast<uint64_t>(id));
                        if (bi < 0 || s > best) { best = s; bi = id; }
                    }
                return bi;
            };
            std::vector<int32_t> plain, spec;
            auto g = ConstrainedGrammar::json_schema(vocab, schemas[si]);
            while (plain.size() < 90 && !g->finished() && !g->failed()) {
                g->fill_mask(m.data());
                if (seed < 6) {  // every token of the vocabulary in this state
                    ++states;
                    ConstrainedGrammar::Checkpoint cp;
                    g->save(cp);
                    for (int32_t id = 0; id < V; ++id) {
                        if (sg::legal(m.data(), id) && !g->accept_token(id) && ++unsound <= 6)
                            std::printf("  legal in the mask but rejected: token '%s' after '...%s'\n", (*toks)[static_cast<size_t>(id)].c_str(),
                                        plain.empty() ? "" : (*toks)[static_cast<size_t>(plain.back())].c_str());
                        g->restore(cp);
                    }
                }
                const int32_t t = emit(plain, m.data());
                plain.push_back(t);
                if (!g->accept_token(t)) break;
            }
            g = ConstrainedGrammar::json_schema(vocab, schemas[si]);
            uint64_t r = mix(seed ^ 99);
            while (spec.size() < plain.size() && !g->finished() && !g->failed()) {
                int32_t d[K];
                for (int i = 0; i < K; ++i) {
                    r = mix(r);
                    const size_t at = spec.size() + static_cast<size_t>(i);
                    d[i] = (r % 100 < 75 && at < plain.size()) ? plain[at] : static_cast<int32_t>(mix(r) % static_cast<uint64_t>(V));
                }
                const int k = sg::legal_prefix(*g, d, K);
                const int rows = sg::plan_rows(*g, d, k, m.data(), static_cast<int>(S));
                if (rows < 1 || rows > k + 1) ++wrong;
                std::vector<int32_t> ctx = spec, out;
                for (int i = 0; i < rows; ++i) {
                    const int32_t t = emit(ctx, m.data() + static_cast<size_t>(i) * S);
                    out.push_back(t);
                    if (i == k || t != d[i]) break;
                    ctx.push_back(t);
                }
                ++steps;
                tokens += out.size();
                if (!sg::commit(*g, out.data(), static_cast<int>(out.size()))) { ++wrong; break; }
                spec.insert(spec.end(), out.begin(), out.end());
            }
            spec.resize(std::min(spec.size(), plain.size()));
            ++sessions;
            if (spec != plain) ++wrong;
        }
    }
    std::printf("states %zu x %d tokens: %zu unsound mask bits | sessions %zu: %zu mismatches, %.2f tokens per step\n",
                states, V, unsound, sessions, wrong, static_cast<double>(tokens) / static_cast<double>(steps));
    // numbers: a digit token may start with '0' behind the first digit (12|000), an incomplete number may not end
    auto after = [&](const char* text, const char* token) {
        auto g = ConstrainedGrammar::json_schema(vocab, schemas[0]);
        if (!g->accept_text(text)) return false;
        const auto it = std::find(toks->begin(), toks->end(), std::string(token));
        return it != toks->end() && sg::legal(g->mask(), static_cast<int32_t>(it - toks->begin()));
    };
    size_t bad = 0;
    auto expect = [&](bool got, bool want, const char* what) { if (got != want) { ++bad; std::printf("  FAIL: %s\n", what); } };
    expect(after("{\"name\": \"a\", \"line\": 12", "000"), true, "12|000 is a legal integer");
    expect(after("{\"name\": \"a\", \"line\": ", "000"), false, "an integer must not start with 000");
    expect(after("{\"name\": \"a\", \"line\": -", "\n"), false, "whitespace after a lone minus");
    expect(after("{\"name\": \"a\", \"line\": 1, \"ratio\": 1.", "\n"), false, "whitespace after '1.'");
    expect(after("{\"name\": \"a\", \"line\": 1, \"ratio\": 1.5e", "  "), false, "whitespace after '1.5e'");
    expect(after("{\"name\": \"a\", \"line\": 1, \"ratio\": 1.5", "\n"), true, "whitespace after a complete number");
    return (unsound || wrong || bad) ? 1 : 0;
}
