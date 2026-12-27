// CPU-only tests for nemochonk_trie_automaton.hpp (no GPU, no network, no engine linkage).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include -pthread nefon/tests/test_trie_automaton_cpu.cpp
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include -pthread nefon/tests/test_trie_automaton_cpu.cpp

#include "nemochonk_trie_automaton.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace hf::nemochonk::trie;

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);          \
        }                                                                     \
    } while (0)

using Clock = std::chrono::steady_clock;
static double ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}
static double ms_between(Clock::time_point a, Clock::time_point b) { return ns_between(a, b) / 1e6; }

// ---------------------------------------------------------------------------
// Fixtures: realistic workspace paths + a BPE-like vocabulary
// ---------------------------------------------------------------------------

static const char* kTop[]  = {"nefon", "studio", "docs", "scripts", "tools", "examples", "bench", "third_party"};
static const char* kSub[]  = {"include", "csrc", "tests", "src", "kernels", "fixtures", "static", "audits"};
static const char* kWord[] = {"nemochonk", "engine", "kernels", "sparse", "verify", "trie", "automaton", "dsa",
                              "index", "cache", "prefill", "decode", "tree", "spec", "draft", "lora", "runtime",
                              "moe", "pool", "attn", "gemm", "trellis", "settings", "registry", "bridge", "speed",
                              "omni", "audio", "voice", "video", "persist", "recall", "corpus", "artifacts", "mcp",
                              "hub", "skills", "research", "sinkloop", "agspec", "pro7", "plan", "ring"};
static const char* kExt[]  = {".cpp", ".hpp", ".cu", ".cuh", ".py", ".md", ".json", ".js", ".css", ".html"};

template <size_t N>
static const char* pick(std::mt19937& rng, const char* (&a)[N]) { return a[rng() % N]; }

static std::vector<std::string> gen_paths(size_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::set<std::string> seen;
    std::vector<std::string> out;
    while (out.size() < K) {
        std::string p = pick(rng, kTop);
        p += '/';
        p += pick(rng, kSub);
        p += '/';
        if (rng() % 3 == 0) {
            p += pick(rng, kWord);
            p += '/';
        }
        if (rng() % 2) p += "test_";
        p += pick(rng, kWord);
        const int extra = static_cast<int>(rng() % 3);
        for (int i = 0; i < extra; ++i) {
            p += '_';
            p += pick(rng, kWord);
        }
        p += pick(rng, kExt);
        if (seen.insert(p).second) out.push_back(p);
    }
    return out;
}

struct Vocab {
    std::vector<std::string> bytes;  // token id -> bytes (empty = special)
    int32_t eos = -1;
    int32_t quote = -1;               // the token `"`
    std::vector<std::string_view> views() const {
        std::vector<std::string_view> v;
        v.reserve(bytes.size());
        for (const auto& s : bytes) v.emplace_back(s);
        return v;
    }
};

static Vocab make_vocab(size_t target, uint32_t seed) {
    std::mt19937 rng(seed);
    Vocab v;
    for (int b = 0; b < 256; ++b) v.bytes.emplace_back(1, static_cast<char>(b));  // ids 0..255 = raw bytes
    v.quote = '"';
    std::set<std::string> have;
    for (const auto& s : v.bytes) have.insert(s);
    auto add = [&](std::string s) {
        if (!s.empty() && have.insert(s).second) v.bytes.push_back(std::move(s));
    };
    for (const char* w : kWord) {
        const std::string ws(w);
        for (size_t l = 2; l <= ws.size(); ++l) add(ws.substr(0, l));
        add("_" + ws);
        add(ws + "_");
        add("/" + ws);
        add("test_" + ws);
    }
    for (const char* e : kExt) { add(e); add(std::string(e) + "\""); }
    for (const char* t : kTop) { add(t); add(std::string(t) + "/"); }
    for (const char* t : kSub) { add(t); add(std::string("/") + t + "/"); add(std::string(t) + "/"); }
    add("test_"); add("nemochonk_"); add("../"); add("./"); add("\""); add("\",");
    for (char a = 'a'; a <= 'z'; ++a)
        for (char b = 'a'; b <= 'z'; ++b) add(std::string{a, b});
    while (v.bytes.size() < target) {  // random 3-letter combos and random byte junk
        std::string s;
        const int len = 2 + static_cast<int>(rng() % 4);
        const bool junk = rng() % 3 == 0;
        for (int i = 0; i < len; ++i) s += junk ? static_cast<char>(1 + rng() % 254) : static_cast<char>('a' + rng() % 26);
        add(s);
    }
    v.bytes.emplace_back("src/");  // duplicate byte string, distinct id (must both be allowed)
    v.bytes.emplace_back("src/");
    v.eos = static_cast<int32_t>(v.bytes.size());
    v.bytes.emplace_back();  // EOS: special, no bytes
    v.bytes.emplace_back();  // another special token, never allowed
    return v;
}

// ---------------------------------------------------------------------------
// Brute-force oracle: string-prefix semantics
// ---------------------------------------------------------------------------

struct Oracle {
    std::vector<std::string> full;  // valid strings (+ terminator), sorted unique
    const Vocab* vocab = nullptr;
    std::string terminator;
    std::vector<int32_t> end_tokens;

    Oracle(const std::vector<std::string>& strs, const Vocab& v, std::string term, std::vector<int32_t> ends)
        : vocab(&v), terminator(std::move(term)), end_tokens(std::move(ends)) {
        for (const auto& s : strs) full.push_back(s + terminator);
        std::sort(full.begin(), full.end());
        full.erase(std::unique(full.begin(), full.end()), full.end());
        for (size_t t = 0; t < v.bytes.size(); ++t) {
            if (!v.bytes[t].empty()) by_first_[static_cast<unsigned char>(v.bytes[t][0])].push_back(static_cast<int32_t>(t));
        }
    }
    bool is_prefix(const std::string& q) const {
        auto it = std::lower_bound(full.begin(), full.end(), q);
        return it != full.end() && it->compare(0, q.size(), q) == 0;
    }
    bool is_full(const std::string& q) const { return std::binary_search(full.begin(), full.end(), q); }
    bool is_end(int32_t t) const { return std::find(end_tokens.begin(), end_tokens.end(), t) != end_tokens.end(); }
    // Allowed token ids (ascending) after prefix p. Brute-force string-prefix semantics; tokens are
    // only pre-grouped by first byte (a token whose first byte cannot extend p is trivially out).
    std::vector<int32_t> allowed(const std::string& p) const {
        auto cit = cache_.find(p);
        if (cit != cache_.end()) return cit->second;
        std::set<unsigned char> next;
        for (auto it = std::lower_bound(full.begin(), full.end(), p);
             it != full.end() && it->compare(0, p.size(), p) == 0; ++it) {
            if (it->size() > p.size()) next.insert(static_cast<unsigned char>((*it)[p.size()]));
        }
        std::vector<int32_t> out;
        for (unsigned char b : next) {
            for (int32_t id : by_first_[b]) {
                if (is_end(id)) continue;
                if (is_prefix(p + vocab->bytes[static_cast<size_t>(id)])) out.push_back(id);
            }
        }
        if (is_full(p)) out.insert(out.end(), end_tokens.begin(), end_tokens.end());
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        cache_.emplace(p, out);
        return out;
    }

private:
    mutable std::map<std::string, std::vector<int32_t>> cache_;
    std::array<std::vector<int32_t>, 256> by_first_;
};

static std::vector<int32_t> automaton_allowed(const TrieAutomaton& a, int32_t n) {
    const int32_t* p = a.allowed_ids(n);
    return std::vector<int32_t>(p, p + a.allowed_count(n));
}

static std::set<std::string> all_prefixes(const std::vector<std::string>& full) {
    std::set<std::string> s;
    for (const auto& f : full)
        for (size_t l = 0; l <= f.size(); ++l) s.insert(f.substr(0, l));
    return s;
}

// ---------------------------------------------------------------------------
// 1. Exhaustive exactness on a small instance (both terminator modes)
// ---------------------------------------------------------------------------

static void exact_instance(const char* name, size_t K, size_t V, const std::string& term, bool use_end_tokens, uint32_t seed) {
    const auto paths = gen_paths(K, seed);
    const Vocab voc  = make_vocab(V, seed + 1);
    const auto views = voc.views();
    std::vector<std::string_view> sv(paths.begin(), paths.end());
    TrieConfig cfg;
    cfg.terminator = term;
    if (use_end_tokens) cfg.end_tokens = {voc.eos};
    const TrieAutomaton a = TrieAutomaton::compile(views, sv, cfg);
    CHECK(a.ok());
    Oracle orc(paths, voc, term, cfg.end_tokens);
    const auto prefixes = all_prefixes(orc.full);
    CHECK(a.node_count() == prefixes.size());  // trie has exactly one node per distinct prefix

    size_t mism = 0, singles = 0, forced_mism = 0, complete = 0;
    for (const std::string& p : prefixes) {
        const int32_t n = a.node_for_prefix(p);
        if (n < 0) { ++mism; continue; }
        const auto want = orc.allowed(p);
        const auto got  = automaton_allowed(a, n);
        if (want != got) ++mism;
        if ((want.size() == 1) != a.is_singleton_forced(n)) ++forced_mism;
        if (want.size() == 1) {
            ++singles;
            if (a.forced_token(n) != want[0]) ++forced_mism;
        }
        if (a.is_terminal(n) != orc.is_full(p)) ++mism;
        if (a.is_complete_leaf(n)) ++complete;
        // step(): allowed tokens lead to the right node, every other token is rejected.
        for (int32_t t : got) {
            const int32_t nx = a.step(n, t);
            if (orc.is_end(t)) {
                if (nx != kFreeNode) ++mism;
            } else if (nx != a.node_for_prefix(p + voc.bytes[static_cast<size_t>(t)])) {
                ++mism;
            }
        }
    }
    // Non-members rejected (sampled).
    std::mt19937 rng(seed * 31u + 7u);
    size_t fp = 0, probes = 0;
    {
        std::vector<std::string> plist(prefixes.begin(), prefixes.end());
        for (int it = 0; it < 300; ++it) {
            const std::string& p = plist[rng() % plist.size()];
            const int32_t n = a.node_for_prefix(p);
            const auto want = orc.allowed(p);
            for (int j = 0; j < 400; ++j) {
                const int32_t t = static_cast<int32_t>(rng() % voc.bytes.size());
                ++probes;
                const bool in = std::binary_search(want.begin(), want.end(), t);
                if (a.allows(n, t) != in) ++fp;
            }
        }
    }
    std::printf("    %-34s K=%zu V=%zu nodes=%zu entries=%zu max|A|=%zu forced=%zu complete-leaves=%zu\n", name, K,
                voc.bytes.size(), a.node_count(), a.entry_count(), a.max_allowed(), singles, complete);
    CHECK(mism == 0);          // 100 % exact valid-set match vs brute-force string-prefix oracle
    CHECK(forced_mism == 0);   // |A_t| == 1  <=>  forced
    CHECK(fp == 0 && probes > 0);  // 0 false positives, 0 false negatives on sampled probes
    CHECK(singles > 0);
}

static void test_exactness() {
    std::printf("[1] exact valid-set match vs brute-force oracle\n");
    exact_instance("end-token mode (EOS)", 120, 2500, "", true, 11);
    exact_instance("terminator '\"' mode", 120, 2500, "\"", false, 12);
    exact_instance("terminator + EOS", 80, 1800, "\"", true, 13);
}

// ---------------------------------------------------------------------------
// 2. K = 2,000 realistic paths: compile time, lookup latency, FP/FN
// ---------------------------------------------------------------------------

static std::string tokens_to_string(const Vocab& v, const std::vector<int32_t>& toks) {
    std::string s;
    for (int32_t t : toks) s += v.bytes[static_cast<size_t>(t)];
    return s;
}

static uint64_t digest(const TrieAutomaton& a) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
    mix(a.node_count());
    for (size_t n = 0; n < a.node_count(); ++n) {
        const int32_t id = static_cast<int32_t>(n);
        const uint32_t c = a.allowed_count(id);
        mix(c);
        for (uint32_t i = 0; i < c; ++i) {
            mix(static_cast<uint64_t>(static_cast<uint32_t>(a.allowed_ids(id)[i])));
            mix(static_cast<uint64_t>(static_cast<uint32_t>(a.allowed_next(id)[i])));
        }
    }
    return h;
}

static void test_k2000() {
    std::printf("[2] K=2000 workspace paths: compile, latency, 0 FP / 0 FN\n");
    const size_t K   = 2000;
    const auto paths = gen_paths(K, 2026);
    const Vocab voc  = make_vocab(16000, 77);
    const auto views = voc.views();
    std::vector<std::string_view> sv(paths.begin(), paths.end());

    TrieConfig cfgA;  // end-token mode
    cfgA.end_tokens = {voc.eos};
    const auto t0 = Clock::now();
    const TrieAutomaton a = TrieAutomaton::compile(views, sv, cfgA);
    const auto t1 = Clock::now();
    CHECK(a.ok() && a.string_count() == K);
    std::printf("    compile: %.1f ms  nodes=%zu entries=%zu (%.2f MiB)  max|A|=%zu  nodes with |A|>256: %zu (%.3f%%)\n",
                ms_between(t0, t1), a.node_count(), a.entry_count(),
                static_cast<double>(a.memory_bytes()) / (1024.0 * 1024.0), a.max_allowed(), a.overflow_nodes(),
                100.0 * static_cast<double>(a.overflow_nodes()) / static_cast<double>(a.node_count()));
    CHECK(ms_between(t0, t1) < 20000.0);
    CHECK(a.overflow_nodes() * 100 < a.node_count());  // < 1 % of nodes fall back to the dense mask
    const uint64_t dig0 = digest(a);

    Oracle orc(paths, voc, "", cfgA.end_tokens);

    // (a) oracle equality on sampled prefixes (full allowed-set equality, both directions)
    std::mt19937 rng(5);
    size_t bad = 0;
    for (int it = 0; it < 500; ++it) {
        const std::string& f = orc.full[rng() % orc.full.size()];
        const std::string p = f.substr(0, rng() % (f.size() + 1));
        const int32_t n = a.node_for_prefix(p);
        if (n < 0 || orc.allowed(p) != automaton_allowed(a, n)) ++bad;
    }
    CHECK(bad == 0);

    // (b) 0 false negatives: every string, canonical (greedy longest-match) AND random tokenisations.
    std::unordered_map<std::string, int32_t> tok_of;
    size_t max_tok = 0;
    for (size_t t = 0; t < voc.bytes.size(); ++t) {
        if (!voc.bytes[t].empty()) tok_of.emplace(voc.bytes[t], static_cast<int32_t>(t));
        max_tok = std::max(max_tok, voc.bytes[t].size());
    }
    size_t fn = 0;
    for (const std::string& s : paths) {
        int32_t n = a.root();
        size_t i = 0;
        while (i < s.size() && n >= 0) {  // greedy longest match
            int32_t best = -1;
            size_t blen = 0;
            for (size_t l = std::min(max_tok, s.size() - i); l >= 1; --l) {
                auto it = tok_of.find(s.substr(i, l));
                if (it != tok_of.end()) { best = it->second; blen = l; break; }
            }
            n = (best >= 0) ? a.step(n, best) : kInvalidNode;
            i += blen;
        }
        if (n < 0 || !a.is_terminal(n) || a.step(n, voc.eos) != kFreeNode) ++fn;
        // random tokenisation: random split into allowed multi-byte tokens
        int32_t m = a.root();
        size_t j = 0;
        while (j < s.size() && m >= 0) {
            std::vector<size_t> cands;
            for (size_t l = 1; l <= std::min<size_t>(8, s.size() - j); ++l) {
                if (tok_of.count(s.substr(j, l))) cands.push_back(l);
            }
            const size_t l = cands[rng() % cands.size()];
            m = a.step(m, tok_of[s.substr(j, l)]);
            j += l;
        }
        if (m < 0 || !a.is_terminal(m)) ++fn;
    }
    CHECK(fn == 0);

    // (c) 0 false positives: random walks over the automaton only ever spell valid strings.
    size_t fp = 0, walks = 3000;
    for (size_t w = 0; w < walks; ++w) {
        int32_t n = a.root();
        std::vector<int32_t> toks;
        for (int guard = 0; guard < 400; ++guard) {
            const uint32_t c = a.allowed_count(n);
            if (c == 0) { fp += 1000; break; }
            int32_t t;
            if (a.is_terminal(n) && rng() % 2) t = voc.eos;  // may stop at any terminal node
            else t = a.allowed_ids(n)[rng() % c];
            if (t == voc.eos) break;
            toks.push_back(t);
            n = a.step(n, t);
            if (n < 0) { fp += 1000; break; }
        }
        const std::string s = tokens_to_string(voc, toks);
        if (!std::binary_search(orc.full.begin(), orc.full.end(), s)) ++fp;
    }
    CHECK(fp == 0);

    // (d) step() latency: p50 per lookup.
    struct Probe { int32_t n; int32_t t; int32_t expect; };
    std::vector<Probe> probes;
    probes.reserve(200000);
    while (probes.size() < 200000) {
        const int32_t n = static_cast<int32_t>(rng() % a.node_count());
        const uint32_t c = a.allowed_count(n);
        if (c == 0) continue;
        if (rng() % 4 == 0) {  // negative probe
            const int32_t t = static_cast<int32_t>(rng() % voc.bytes.size());
            probes.push_back({n, t, a.step(n, t)});
        } else {
            const uint32_t k = static_cast<uint32_t>(rng() % c);
            probes.push_back({n, a.allowed_ids(n)[k], a.allowed_next(n)[k]});
        }
    }
    std::vector<double> lat;
    lat.reserve(probes.size());
    size_t wrong = 0;
    for (const Probe& p : probes) {
        const auto s0 = Clock::now();
        const int32_t r = a.step(p.n, p.t);
        const auto s1 = Clock::now();
        lat.push_back(ns_between(s0, s1));
        if (r != p.expect) ++wrong;
    }
    std::nth_element(lat.begin(), lat.begin() + static_cast<std::ptrdiff_t>(lat.size() / 2), lat.end());
    const double p50 = lat[lat.size() / 2];
    std::nth_element(lat.begin(), lat.begin() + static_cast<std::ptrdiff_t>(lat.size() * 99 / 100), lat.end());
    const double p99 = lat[lat.size() * 99 / 100];
    std::printf("    step() latency over %zu lookups: p50 = %.0f ns, p99 = %.0f ns (limit 2000 ns p50)\n",
                probes.size(), p50, p99);
    CHECK(wrong == 0);
    CHECK(p50 < 2000.0);

    // (e) terminator mode on the same set compiles and stays exact on samples.
    {
        TrieConfig cfgB;
        cfgB.terminator = "\"";
        const TrieAutomaton b = TrieAutomaton::compile(views, sv, cfgB);
        CHECK(b.ok() && b.string_count() == K);
        Oracle ob(paths, voc, "\"", {});
        size_t badb = 0, leaves = 0;
        for (int it = 0; it < 300; ++it) {
            const std::string& f = ob.full[rng() % ob.full.size()];
            const std::string p = f.substr(0, rng() % (f.size() + 1));
            const int32_t n = b.node_for_prefix(p);
            if (n < 0 || ob.allowed(p) != automaton_allowed(b, n)) ++badb;
            if (b.is_complete_leaf(n)) ++leaves;
        }
        CHECK(badb == 0);
        for (const std::string& f : ob.full) CHECK(b.is_complete_leaf(b.node_for_prefix(f)));
        (void)leaves;
    }

    // (f) K = 10,000 compile.
    {
        const auto big = gen_paths(10000, 99);
        std::vector<std::string_view> bsv(big.begin(), big.end());
        const auto c0 = Clock::now();
        const TrieAutomaton b = TrieAutomaton::compile(views, bsv, cfgA);
        const auto c1 = Clock::now();
        CHECK(b.ok() && b.string_count() == 10000);
        std::printf("    K=10,000 compile: %.1f ms nodes=%zu entries=%zu (%.2f MiB) |A|>256 nodes: %zu\n",
                    ms_between(c0, c1), b.node_count(), b.entry_count(),
                    static_cast<double>(b.memory_bytes()) / (1024.0 * 1024.0), b.overflow_nodes());
        CHECK(b.overflow_nodes() * 100 < b.node_count());
    }

    // (g) immutability: all of the above used only const access.
    CHECK(digest(a) == dig0);

    // (h) lock-free concurrent readers get identical answers.
    {
        std::vector<size_t> bad_per(4, 0);
        std::vector<std::thread> th;
        for (size_t k = 0; k < 4; ++k) {
            th.emplace_back([&, k] {
                for (size_t r = 0; r < 3; ++r) {
                    for (size_t i = k; i < probes.size(); i += 4) {
                        if (a.step(probes[i].n, probes[i].t) != probes[i].expect) ++bad_per[k];
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        CHECK(bad_per[0] + bad_per[1] + bad_per[2] + bad_per[3] == 0);
    }
}

// ---------------------------------------------------------------------------
// 3. Stateless tree DFS (M = 8, 16), forced tokens, M8 export, mutations
// ---------------------------------------------------------------------------

struct TreeCase {
    int M = 0;
    std::array<int32_t, 16> parent{};
    std::array<int32_t, 16> tok{};
};

static void dfs_rows(const TrieAutomaton& a, const TreeCase& t, int c, int32_t node, int32_t* rows) {
    rows[c] = node;  // only an int32_t is pushed / popped per branch
    for (int k = c + 1; k < t.M; ++k) {
        if (t.parent[static_cast<size_t>(k)] == c) dfs_rows(a, t, k, a.step(node, t.tok[static_cast<size_t>(k)]), rows);
    }
}

static bool row_matches_oracle(const Oracle& orc, const std::string& prefix, const int32_t* ids, int32_t cnt) {
    std::vector<int32_t> got(ids, ids + cnt);
    std::sort(got.begin(), got.end());
    return got == orc.allowed(prefix);
}

static void test_tree_and_m8() {
    std::printf("[3] stateless tree DFS, forced tokens, M8 export, mutations\n");
    const auto paths = gen_paths(300, 321);
    const Vocab voc  = make_vocab(3000, 322);
    const auto views = voc.views();
    std::vector<std::string_view> sv(paths.begin(), paths.end());
    TrieConfig cfg;
    cfg.end_tokens = {voc.eos};
    const TrieAutomaton a = TrieAutomaton::compile(views, sv, cfg);
    CHECK(a.ok());
    Oracle orc(paths, voc, "", cfg.end_tokens);
    const uint64_t dig0 = digest(a);

    std::mt19937 rng(8);
    size_t trees_ok = 0, trees = 0, forced_rows = 0, free_rows = 0, dead_rows = 0, rows_total = 0, filled_ok = 0;
    for (int iter = 0; iter < 3000; ++iter) {
        const int M = (iter % 2) ? 8 : 16;
        TreeCase tc;
        tc.M = M;
        // base prefix = random prefix of a valid string
        const std::string& f = orc.full[rng() % orc.full.size()];
        const std::string base = f.substr(0, rng() % (f.size() + 1));
        const int32_t base_node = a.node_for_prefix(base);
        // expected state per row, computed from strings only (independent of the automaton)
        enum class St { Valid, Free, Dead };
        std::array<St, 16> st{};
        std::array<std::string, 16> pre;
        st[0] = St::Valid;
        pre[0] = base;
        tc.parent[0] = -1;
        for (int c = 1; c < M; ++c) {
            tc.parent[static_cast<size_t>(c)] = static_cast<int32_t>(rng() % static_cast<unsigned>(c));
            const size_t p = static_cast<size_t>(tc.parent[static_cast<size_t>(c)]);
            int32_t t;
            if (st[p] == St::Valid && rng() % 5 != 0) {
                const auto al = orc.allowed(pre[p]);
                t = al.empty() ? 0 : al[rng() % al.size()];
            } else {
                t = static_cast<int32_t>(rng() % voc.bytes.size());
            }
            tc.tok[static_cast<size_t>(c)] = t;
            if (st[p] != St::Valid) {
                st[static_cast<size_t>(c)] = st[p];
            } else {
                const auto al = orc.allowed(pre[p]);
                if (!std::binary_search(al.begin(), al.end(), t)) st[static_cast<size_t>(c)] = St::Dead;
                else if (orc.is_end(t)) st[static_cast<size_t>(c)] = St::Free;
                else { st[static_cast<size_t>(c)] = St::Valid; pre[static_cast<size_t>(c)] = pre[p] + voc.bytes[static_cast<size_t>(t)]; }
            }
        }
        std::array<int32_t, 16> rows{}, rows_dfs{};
        a.tree_row_nodes(base_node, tc.parent.data(), tc.tok.data(), M, rows.data());
        dfs_rows(a, tc, 0, base_node, rows_dfs.data());
        bool ok = true;
        for (int c = 0; c < M; ++c) {
            if (rows[static_cast<size_t>(c)] != rows_dfs[static_cast<size_t>(c)]) ok = false;  // order independent
            const auto s = st[static_cast<size_t>(c)];
            if (s == St::Valid) { if (rows[static_cast<size_t>(c)] != a.node_for_prefix(pre[static_cast<size_t>(c)])) ok = false; }
            else if (s == St::Free) { if (rows[static_cast<size_t>(c)] != kFreeNode) ok = false; }
            else if (rows[static_cast<size_t>(c)] != kInvalidNode) ok = false;
        }
        ++trees;
        if (ok) ++trees_ok;

        // sparse export (M <= 8 uses the m8 entry point)
        const int Mx = std::min(M, 8);
        alignas(64) int32_t out_ids[8][256];
        int32_t out_cnt[8] = {-7, -7, -7, -7, -7, -7, -7, -7};
        const TreeFill fr = a.fill_m8_allowed_ids(rows.data(), Mx, out_ids, out_cnt);
        for (int c = 0; c < Mx; ++c) {
            const uint32_t bit = 1u << c;
            ++rows_total;
            const auto s = st[static_cast<size_t>(c)];
            if (s == St::Free) { ++free_rows; if (!(fr.free_mask & bit) || out_cnt[c] != 0) ok = false; }
            else if (s == St::Dead) { ++dead_rows; if (!(fr.dead_mask & bit) || out_cnt[c] != 0) ok = false; }
            else {
                const auto want = orc.allowed(pre[static_cast<size_t>(c)]);
                if (want.size() > kMaxAllowedPerRow) { if (!(fr.overflow_mask & bit)) ok = false; }
                else {
                    if (!(fr.sparse_mask & bit) || !row_matches_oracle(orc, pre[static_cast<size_t>(c)], out_ids[c], out_cnt[c])) ok = false;
                    else ++filled_ok;
                    if ((want.size() == 1) != ((fr.forced_mask & bit) != 0)) ok = false;
                    if (want.size() == 1) ++forced_rows;
                    // ascending ids (kernel tie-break friendly)
                    if (!std::is_sorted(out_ids[c], out_ids[c] + out_cnt[c])) ok = false;
                }
            }
        }
        if (!ok) { --trees_ok; ++g_fail; std::printf("FAIL tree case %d\n", iter); }
    }
    std::printf("    %zu trees (M=8/16), %zu rows exported ok, forced rows %zu, free rows %zu, dead rows %zu\n", trees,
                filled_ok, forced_rows, free_rows, dead_rows);
    CHECK(trees_ok == trees);
    CHECK(forced_rows > 50 && free_rows > 0 && dead_rows > 0 && rows_total > 0);

    // Malformed topology fails closed; M > 8 export fails closed.
    {
        const int32_t parent[4] = {-1, 5, 0, -1};
        const int32_t toks[4]   = {0, 0, 0, 0};
        int32_t rows[4];
        a.tree_row_nodes(a.root(), parent, toks, 4, rows);
        CHECK(rows[0] == a.root() && rows[1] == kInvalidNode && rows[3] == kInvalidNode);
        int32_t nine[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int32_t cnt[16];
        int32_t big[16][256];
        const TreeFill f9 = a.fill_m8_allowed_ids(nine, 9, big, cnt);
        CHECK(f9.overflow_mask == 0x1FFu && !f9.all_sparse());
    }

    // Forced-token fast path: every |A|==1 node has exactly that token, EOS or a single byte.
    {
        size_t singles = 0, bad = 0;
        for (size_t n = 0; n < a.node_count(); ++n) {
            const int32_t id = static_cast<int32_t>(n);
            if (a.is_singleton_forced(id)) {
                ++singles;
                const int32_t t = a.forced_token(id);
                if (t != a.allowed_ids(id)[0] || a.step(id, t) == kInvalidNode) ++bad;
            } else if (a.forced_token(id) != -1) {
                ++bad;
            }
        }
        std::printf("    singleton-forced nodes: %zu / %zu\n", singles, a.node_count());
        CHECK(bad == 0 && singles > 0);
    }

    // Negative mutation tests on exported rows: any corruption MUST fail the oracle check.
    {
        // find a node with >= 4 allowed tokens
        std::string pre;
        int32_t node = -1;
        for (const std::string& f : orc.full) {
            for (size_t l = 0; l <= f.size(); ++l) {
                const int32_t n = a.node_for_prefix(f.substr(0, l));
                if (a.allowed_count(n) >= 4 && a.allowed_count(n) <= 256) { node = n; pre = f.substr(0, l); break; }
            }
            if (node >= 0) break;
        }
        CHECK(node >= 0);
        alignas(64) int32_t ids[8][256];
        int32_t cnt[8];
        a.fill_m8_allowed_ids(&node, 1, ids, cnt);
        CHECK(row_matches_oracle(orc, pre, ids[0], cnt[0]));  // control

        const auto al = orc.allowed(pre);
        int32_t invalid_tok = -1;
        for (int32_t t = 256; t < static_cast<int32_t>(voc.bytes.size()); ++t) {
            if (!voc.bytes[static_cast<size_t>(t)].empty() && !std::binary_search(al.begin(), al.end(), t)) { invalid_tok = t; break; }
        }
        CHECK(invalid_tok >= 0);
        {   // inject one invalid token (replace)
            int32_t m[256];
            std::copy(ids[0], ids[0] + cnt[0], m);
            m[1] = invalid_tok;
            CHECK(!row_matches_oracle(orc, pre, m, cnt[0]));
        }
        {   // inject one invalid token (append)
            int32_t m[256];
            std::copy(ids[0], ids[0] + cnt[0], m);
            m[cnt[0]] = invalid_tok;
            CHECK(!row_matches_oracle(orc, pre, m, cnt[0] + 1));
            CHECK(!a.allows(node, invalid_tok));
        }
        {   // drop a valid token
            CHECK(!row_matches_oracle(orc, pre, ids[0], cnt[0] - 1));
        }
        {   // duplicate a token in place of another
            int32_t m[256];
            std::copy(ids[0], ids[0] + cnt[0], m);
            m[2] = m[0];
            CHECK(!row_matches_oracle(orc, pre, m, cnt[0]));
        }
        {   // wrong row: another node's list
            const int32_t other = a.node_for_prefix(pre.substr(0, pre.size() > 1 ? pre.size() - 1 : 0));
            if (other != node && automaton_allowed(a, other) != automaton_allowed(a, node)) {
                CHECK(!row_matches_oracle(orc, pre, a.allowed_ids(other), static_cast<int32_t>(a.allowed_count(other))));
            }
        }
    }
    CHECK(digest(a) == dig0);

    // Empty / degenerate inputs fail closed.
    {
        std::vector<std::string_view> none;
        const TrieAutomaton e = TrieAutomaton::compile(views, none);
        CHECK(!e.ok() && e.error() == TrieAutomaton::Error::EmptyStringSet);
        const std::vector<std::string_view> blanks = {"", ""};
        CHECK(!TrieAutomaton::compile(views, blanks).ok());
        TrieConfig tiny;
        tiny.max_nodes = 8;
        CHECK(TrieAutomaton::compile(views, sv, tiny).error() == TrieAutomaton::Error::TooManyNodes);
        TrieConfig lim;
        lim.max_entries = 10;
        CHECK(TrieAutomaton::compile(views, sv, lim).error() == TrieAutomaton::Error::TooManyEntries);
        CHECK(a.step(-5, 3) == kInvalidNode && a.step(kFreeNode, 3) == kFreeNode &&
              a.step(static_cast<int32_t>(a.node_count()), 3) == kInvalidNode);
    }
}

// ---------------------------------------------------------------------------

int main() {
    test_exactness();
    test_k2000();
    test_tree_and_m8();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILED\n");
    return 1;
}
