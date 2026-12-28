// CPU-only tests for nemochonk_agspec_sam.hpp (no GPU, no network, no engine linkage).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include nefon/tests/test_agspec_sam_cpu.cpp
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include nefon/tests/test_agspec_sam_cpu.cpp

#include "nemochonk_agspec_sam.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace hf::nemochonk::agspec;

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

#if defined(__SANITIZE_ADDRESS__)
static constexpr bool   kSanitized  = true;
static constexpr double kLatLimitNs = 5000.0;  // sanitizer builds measure ~0.3 us p50: same limit
#else
static constexpr bool   kSanitized  = false;
static constexpr double kLatLimitNs = 5000.0;  // < 5 us p50
#endif

using Clock = std::chrono::steady_clock;

static double ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

static std::vector<int32_t> gen_code_like(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<int32_t> out;
    out.reserve(n);
    while (out.size() < n) {
        if (out.size() > 64 && rng() % 100 < 55) {
            const size_t len = 4 + rng() % 37;
            const size_t st  = rng() % (out.size() - len > 0 ? out.size() - len : 1);
            for (size_t i = 0; i < len && out.size() < n; ++i) out.push_back(out[st + i]);
        } else {
            const double x = u(rng);
            out.push_back(static_cast<int32_t>(8000.0 * x * x * x));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. CompactTokenSAM correctness vs brute force
// ---------------------------------------------------------------------------

static void sam_vs_brute(const std::vector<int32_t>& s) {
    CompactTokenSAM sam;
    for (int32_t t : s) CHECK(sam.append(t));
    const size_t N = s.size();
    if (N >= 2) CHECK(sam.state_count() <= 2 * N - 1);
    if (N >= 3) CHECK(sam.transition_count() <= 3 * N - 4);
    CHECK(sam.occ_is_exact());  // link-chain depth <= N <= 64

    struct Info { uint32_t count = 0; int32_t first_end = 0; };
    std::map<std::vector<int32_t>, Info> all;
    for (size_t i = 0; i < N; ++i) {
        std::vector<int32_t> sub;
        for (size_t j = i; j < N; ++j) {
            sub.push_back(s[j]);
            auto it = all.find(sub);
            if (it == all.end()) {
                all[sub] = Info{1, static_cast<int32_t>(j)};
            } else {
                ++it->second.count;
                it->second.first_end = std::min(it->second.first_end, static_cast<int32_t>(j));
            }
        }
    }
    bool all_ok = true;
    for (const auto& kv : all) {
        const int32_t st = sam.find(kv.first.data(), kv.first.size());
        if (st < 0 || sam.occ_count(st) != kv.second.count ||
            sam.min_endpos(st) != kv.second.first_end ||
            sam.len(st) < static_cast<int32_t>(kv.first.size())) {
            all_ok = false;
        }
    }
    CHECK(all_ok);
    // Non-substrings must be rejected.
    std::mt19937 rng(static_cast<uint32_t>(N) * 7919u + 3u);
    bool neg_ok = true;
    for (int it = 0; it < 200; ++it) {
        std::vector<int32_t> pat(1 + rng() % 6);
        for (auto& x : pat) x = static_cast<int32_t>(rng() % 4);
        const bool present = all.count(pat) != 0;
        const bool found   = sam.find(pat.data(), pat.size()) >= 0;
        if (present != found) neg_ok = false;
    }
    CHECK(neg_ok);
}

static void test_sam_correctness() {
    std::printf("[1] SAM correctness vs brute force\n");
    for (uint32_t seed = 1; seed <= 40; ++seed) {
        std::mt19937 rng(seed);
        const size_t N   = 1 + rng() % 60;
        const uint32_t A = 1 + rng() % 4;
        std::vector<int32_t> s(N);
        for (auto& x : s) x = static_cast<int32_t>(rng() % A);
        sam_vs_brute(s);
    }
    // Deep suffix-link chains: online occ is a capped lower bound, refresh makes it exact.
    {
        CompactTokenSAM sam;
        const size_t N = 500;
        for (size_t i = 0; i < N; ++i) sam.append(7);
        CHECK(!sam.occ_is_exact());
        sam.refresh_exact_occ();
        CHECK(sam.occ_is_exact());
        bool ok = true;
        for (size_t k : {size_t{1}, size_t{10}, size_t{100}, size_t{499}, size_t{500}}) {
            std::vector<int32_t> pat(k, 7);
            const int32_t st = sam.find(pat.data(), pat.size());
            if (st < 0 || sam.occ_count(st) != N - k + 1) ok = false;
        }
        CHECK(ok);
    }
    {
        std::mt19937 rng(99);
        std::vector<int32_t> s(2000);
        for (auto& x : s) x = static_cast<int32_t>(rng() % 3);
        CompactTokenSAM sam;
        sam.append_batch(s.data(), s.size());
        sam.refresh_exact_occ();
        bool ok = true;
        for (int it = 0; it < 200; ++it) {
            std::vector<int32_t> pat(1 + rng() % 8);
            for (auto& x : pat) x = static_cast<int32_t>(rng() % 3);
            uint32_t cnt = 0;
            for (size_t i = 0; i + pat.size() <= s.size(); ++i) {
                if (std::equal(pat.begin(), pat.end(), s.begin() + static_cast<std::ptrdiff_t>(i))) ++cnt;
            }
            const int32_t st = sam.find(pat.data(), pat.size());
            if ((cnt == 0) != (st < 0)) ok = false;
            if (st >= 0 && sam.occ_count(st) != cnt) ok = false;
        }
        CHECK(ok);
    }
}

// ---------------------------------------------------------------------------
// 2. State / transition bounds on adversarial strings
// ---------------------------------------------------------------------------

static void bound_check(const char* name, const std::vector<int32_t>& s) {
    CompactTokenSAM sam;
    sam.append_batch(s.data(), s.size());
    const size_t N = s.size();
    std::printf("    %-22s N=%zu states=%zu (<=%zu) trans=%zu (<=%zu) B/tok=%.1f\n", name, N,
                sam.state_count(), 2 * N - 1, sam.transition_count(), 3 * N - 4,
                static_cast<double>(sam.memory_bytes()) / static_cast<double>(N));
    CHECK(sam.state_count() <= 2 * N - 1);
    CHECK(sam.transition_count() <= 3 * N - 4);
}

static void test_bounds() {
    std::printf("[2] <=2N-1 states / <=3N-4 transitions\n");
    {
        std::vector<int32_t> s(3000, 1);
        s[0] = 0;  // a b b b ... b  (state-count worst case)
        bound_check("a b^(N-1)", s);
    }
    {
        std::mt19937 rng(5);
        std::vector<int32_t> s(20000);
        for (auto& x : s) x = static_cast<int32_t>(rng() & 1);
        bound_check("random binary", s);
    }
    {
        std::vector<int32_t> f0{0}, f1{0, 1};
        while (f1.size() < 20000) {
            std::vector<int32_t> f2 = f1;
            f2.insert(f2.end(), f0.begin(), f0.end());
            f0 = f1;
            f1 = f2;
        }
        bound_check("fibonacci word", f1);
    }
    {
        std::mt19937 rng(6);
        std::vector<int32_t> s(20000);
        for (auto& x : s) x = static_cast<int32_t>(rng() % 32000);
        bound_check("uniform vocab 32000", s);
    }
}

// ---------------------------------------------------------------------------
// 3. Memory footprint (N = 50,000)
// ---------------------------------------------------------------------------

static void test_memory() {
    std::printf("[3] memory footprint at N=50000\n");
    const size_t N = 50000;
    const auto s   = gen_code_like(N, 42);
    CompactTokenSAM sam;
    sam.append_batch(s.data(), s.size());
    const double cap_bpt  = static_cast<double>(sam.memory_bytes()) / static_cast<double>(N);
    const double live_bpt = static_cast<double>(sam.live_bytes()) / static_cast<double>(N);
    std::printf("    code-like: states=%zu trans=%zu  capacity=%.1f B/tok live=%.1f B/tok\n",
                sam.state_count(), sam.transition_count(), cap_bpt, live_bpt);
    CHECK(cap_bpt <= 96.0);
    CHECK(live_bpt <= 80.0);  // spec target <= 80 B/token average
    sam.shrink_to_fit();
    const double shr_bpt = static_cast<double>(sam.memory_bytes()) / static_cast<double>(N);
    std::printf("    after shrink_to_fit: %.1f B/tok\n", shr_bpt);
    CHECK(shr_bpt <= 80.0);

    // Worst-case state structure (2N-2 states) still fits the 96 B/token ceiling.
    std::vector<int32_t> w(N, 1);
    w[0] = 0;
    CompactTokenSAM ws;
    ws.append_batch(w.data(), w.size());
    const double w_bpt = static_cast<double>(ws.memory_bytes()) / static_cast<double>(N);
    std::printf("    a b^(N-1): states=%zu trans=%zu capacity=%.1f B/tok\n", ws.state_count(),
                ws.transition_count(), w_bpt);
    CHECK(w_bpt <= 96.0);
    // Structure must be flat: the SAM object itself holds only three vectors + counters.
    CHECK(sizeof(CompactTokenSAM) <= 256);
}

// ---------------------------------------------------------------------------
// 4. O(1) append / query latency
// ---------------------------------------------------------------------------

static double p50(std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

static void test_latency() {
    std::printf("[4] O(1) append / query latency (sanitized=%d, limit %.0f ns)\n", kSanitized ? 1 : 0,
                kLatLimitNs);
    const size_t N = 50000;
    const auto s   = gen_code_like(N, 7);
    CompactTokenSAM sam;
    sam.append_batch(s.data(), 40000);
    std::vector<double> app;
    app.reserve(10000);
    for (size_t i = 40000; i < N; ++i) {
        const auto t0 = Clock::now();
        sam.append(s[i]);
        const auto t1 = Clock::now();
        app.push_back(ns_between(t0, t1));
    }
    const double a50 = p50(app);

    std::mt19937 rng(11);
    std::vector<double> qry;
    qry.reserve(10000);
    std::array<int32_t, 16> cont{};
    size_t sink = 0;
    for (int i = 0; i < 10000; ++i) {
        const size_t pos = 40 + rng() % (N - 80);
        const auto t0    = Clock::now();
        const auto m     = sam.longest_suffix_match(s.data() + pos, 24);
        sink += sam.continuation(m.state, cont.data(), cont.size()) + static_cast<size_t>(m.len);
        const auto t1 = Clock::now();
        qry.push_back(ns_between(t0, t1));
    }
    const double q50 = p50(qry);
    std::printf("    append p50 = %.0f ns   query(24-token ctx + 16-token draft) p50 = %.0f ns (sink=%zu)\n",
                a50, q50, sink);
    CHECK(a50 < kLatLimitNs);
    CHECK(q50 < kLatLimitNs);

    // Amortized cost must not grow with N (guards against accidental O(N) append).
    auto mean_append = [](size_t from, size_t count) {
        const auto big = gen_code_like(from + count, 3);
        CompactTokenSAM m;
        m.append_batch(big.data(), from);
        const auto t0 = Clock::now();
        for (size_t i = from; i < from + count; ++i) m.append(big[i]);
        const auto t1 = Clock::now();
        return ns_between(t0, t1) / static_cast<double>(count);
    };
    const double m_small = mean_append(5000, 20000);
    const double m_big   = mean_append(150000, 20000);
    std::printf("    mean append: N~5k %.0f ns, N~150k %.0f ns (ratio %.2f)\n", m_small, m_big,
                m_big / std::max(m_small, 1.0));
    CHECK(m_big < 8.0 * std::max(m_small, 50.0));
}

// ---------------------------------------------------------------------------
// 5. AGSPEC emission-form recovery
// ---------------------------------------------------------------------------

static int32_t piece_id(std::string_view s) {
    uint32_t h = 2166136261u;
    for (char c : s) h = (h ^ static_cast<uint8_t>(c)) * 16777619u;
    return static_cast<int32_t>(h & 0x3FFFFFFFu) + 16;
}

// BPE-like toy tokenizer: a line-leading ' ' / '-' prefix merges with the indentation
// run (so the emission-form prefix changes the token), JSON escapes are single tokens.
static void toy_tokenize(std::string_view t, std::vector<int32_t>& out) {
    auto is_word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    size_t i = 0;
    bool line_start = true;
    while (i < t.size()) {
        const char c = t[i];
        if (c == '\n') {
            out.push_back(piece_id("\n"));
            ++i;
            line_start = true;
            continue;
        }
        if (line_start) {
            line_start = false;
            if (c == ' ' || c == '-') {
                size_t j = i + (c == '-' ? 1 : 0);
                while (j < t.size() && t[j] == ' ') ++j;
                out.push_back(piece_id(t.substr(i, j - i)));
                i = j;
                continue;
            }
        }
        size_t j = i + 1;
        if (is_word(c)) {
            while (j < t.size() && is_word(t[j])) ++j;
        } else if (c == ' ') {
            while (j < t.size() && t[j] == ' ') ++j;
        } else if (c == '\\' && i + 1 < t.size() && std::strchr("ntr\"\\", t[i + 1]) != nullptr) {
            j = i + 2;
        }
        out.push_back(piece_id(t.substr(i, j - i)));
        i = j;
    }
}

static std::vector<int32_t> tok(std::string_view s) {
    std::vector<int32_t> v;
    toy_tokenize(s, v);
    return v;
}

static const char* kSnippet =
    "int add(int a, int b) {\n"
    "    return a + b;\n"
    "}\n"
    "int sub(int a, int b) {\n"
    "    return a - b;\n"
    "}\n"
    "void hello() {\n"
    "    puts(\"hello world\");\n"
    "}\n";

static void test_emission_forms() {
    std::printf("[5] AGSPEC emission-form recovery\n");
    // View generators.
    CHECK(make_keep_view("a\n b\n") == " a\n  b\n");
    CHECK(make_delete_view("a\n\nb") == "-a\n-\n-b");
    CHECK(make_json_escaped_view("x\"\\\n\t\x01") == "x\\\"\\\\\\n\\t\\u0001");

    AgspecConfig raw_cfg;
    raw_cfg.shadow_keep = raw_cfg.shadow_delete = raw_cfg.shadow_json = false;
    raw_cfg.require_corroboration = false;
    AgspecConfig ag_cfg;
    ag_cfg.require_corroboration = false;  // isolate emission-form shadow recovery from 2-occ corroboration
    AgspecCorpus raw_only(raw_cfg), agspec(ag_cfg);
    CHECK(raw_only.add_workspace_file(kSnippet, toy_tokenize));
    CHECK(agspec.add_workspace_file(kSnippet, toy_tokenize));
    CHECK(agspec.workspace().size() > 3 * raw_only.workspace().size());

    std::array<Candidate, 8> c{};

    // (a) Unified-diff deleted-line emission: "\n-    " then the model needs `return a + b;`
    {
        const auto ctx = tok("\n-    ");
        CHECK(ctx.size() == 2);
        const auto m = raw_only.workspace().longest_suffix_match(ctx.data(), ctx.size());
        CHECK(m.len == 0);                                                   // raw-only SAM: 0 match
        CHECK(raw_only.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) == 0);
        const size_t n = agspec.retrieve(ctx.data(), ctx.size(), 4, 16, c.data());
        CHECK(n >= 1);
        if (n >= 1) {
            CHECK(c[0].tier == Tier::Workspace);
            CHECK(c[0].match_len >= 2);
            CHECK(c[0].len >= 8);
            CHECK(c[0].tok[0] == piece_id("return"));
            CHECK(c[0].tok[2] == piece_id("a"));
        }
    }
    // (b) Unified-diff kept-line emission: "\n     " (' ' prefix + 4 indent).
    {
        const auto ctx = tok("\n     ");
        CHECK(ctx.size() == 2);
        CHECK(raw_only.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) == 0);
        const size_t n = agspec.retrieve(ctx.data(), ctx.size(), 4, 16, c.data());
        CHECK(n >= 1 && c[0].tok[0] == piece_id("return"));
    }
    // (c) JSON-escaped emission: `{\n` as a JSON string escape, next comes the indent + `return`.
    {
        const auto ctx = tok("{\\n");
        CHECK(ctx.size() == 2);
        CHECK(raw_only.workspace().longest_suffix_match(ctx.data(), ctx.size()).len == 0);
        CHECK(raw_only.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) == 0);
        const size_t n = agspec.retrieve(ctx.data(), ctx.size(), 4, 16, c.data());
        CHECK(n >= 1);
        if (n >= 1) {
            CHECK(c[0].tok[0] == piece_id("    "));
            CHECK(c[0].tok[1] == piece_id("return"));
        }
    }
    // (d) JSON-escaped quote: puts(\"  -> hello
    {
        const auto ctx = tok("puts(\\\"");
        CHECK(ctx.size() == 3);
        CHECK(raw_only.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) == 0);
        const size_t n = agspec.retrieve(ctx.data(), ctx.size(), 4, 16, c.data());
        CHECK(n >= 1 && c[0].tok[0] == piece_id("hello"));
    }
    // (e) Raw-form emission keeps working in both.
    {
        const auto ctx = tok("int add(");
        CHECK(raw_only.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) >= 1);
        CHECK(agspec.retrieve(ctx.data(), ctx.size(), 4, 16, c.data()) >= 1);
    }
    // (f) Workspace cap is fail-closed.
    {
        AgspecConfig tiny;
        tiny.workspace_cap = 16;
        AgspecCorpus small(tiny);
        CHECK(!small.add_workspace_file(kSnippet, toy_tokenize));
        CHECK(small.workspace().size() <= 16);
    }
}

// ---------------------------------------------------------------------------
// 6. Tiers: session window, cross-tier retrieval
// ---------------------------------------------------------------------------

static void test_tiers() {
    std::printf("[6] session window + tiered retrieval\n");
    AgspecCorpus corp;
    CHECK(corp.config().session_window == AgspecConfig::kDefaultSessionWindow);
    std::mt19937 rng(21);
    std::vector<int32_t> hist;
    const int n_total = static_cast<int>(corp.config().session_window + corp.config().session_slack + 2000);
    for (int i = 0; i < n_total; ++i) {
        const int32_t t = static_cast<int32_t>(rng() % 500) + 1000;
        hist.push_back(t);
        corp.session_append(t);
        CHECK(corp.session().size() < corp.config().session_window + corp.config().session_slack);
    }
    CHECK(corp.session().size() >= corp.config().session_window);
    // The trailing session_window (8192) tokens are always indexed.
    {
        bool ok = true;
        const size_t win = corp.config().session_window;
        for (size_t off = 0; off < win - 32; off += 257) {
            const size_t st = hist.size() - win + off;
            if (corp.session().find(hist.data() + st, 32) < 0) ok = false;
        }
        CHECK(ok);
        CHECK(corp.session().find(hist.data(), 32) < 0);  // far past the window: evicted
    }
    CHECK(corp.session().memory_bytes() < (corp.config().session_window + corp.config().session_slack) * 100u);

    AgspecConfig c2_cfg;
    c2_cfg.require_corroboration = false;  // tier precedence & cross-tier dedup on short synthetic spans
    AgspecCorpus c2(c2_cfg);
    for (int32_t t = 1; t <= 20; ++t) c2.session_append(t);
    std::vector<int32_t> g;
    for (int32_t t = 100; t <= 130; ++t) g.push_back(t);
    CHECK(c2.add_global_tokens(g.data(), g.size()));
    std::array<Candidate, 8> cand{};
    {
        const int32_t ctx[] = {5, 6, 7};
        const size_t n = c2.retrieve(ctx, 3, 4, 8, cand.data());
        CHECK(n == 1 && cand[0].tier == Tier::Session && cand[0].tok[0] == 8 && cand[0].len == 8);
    }
    {
        const int32_t ctx[] = {110, 111};
        const size_t n = c2.retrieve(ctx, 2, 4, 8, cand.data());
        CHECK(n == 1 && cand[0].tier == Tier::Global && cand[0].tok[0] == 112);
    }
    {
        const int32_t ctx[] = {900, 901};  // no match anywhere
        CHECK(c2.retrieve(ctx, 2, 4, 8, cand.data()) == 0);
    }
    // Same phrase in two tiers -> exactly one candidate (cross-tier prefix dedup).
    {
        CHECK(c2.add_global_tokens(g.data(), 0));
        const int32_t phrase[] = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        CHECK(c2.add_global_tokens(phrase, 11));
        const int32_t ctx[] = {5, 6, 7};
        CHECK(c2.retrieve(ctx, 3, 4, 8, cand.data()) == 1);
    }
}

// ---------------------------------------------------------------------------
// 7. Draft-length scale
// ---------------------------------------------------------------------------

static void test_draft_scale() {
    std::printf("[7] draft-length scale alpha\n");
    DraftLengthScale a;
    CHECK(a.alpha() == 1.0);
    CHECK(DraftLengthScale::kEta == 0.5);
    for (int i = 0; i < 200; ++i) a.observe(8, 8);
    CHECK(a.alpha() == 12.0);
    for (int i = 0; i < 500; ++i) a.observe(0, 8);
    CHECK(a.alpha() == 0.05);
    a.reset();
    a.observe(4, 8);  // 50 % acceptance: neutral
    CHECK(std::fabs(a.alpha() - 1.0) < 1e-12);
    a.observe(0, 0);  // no draft: no update
    CHECK(std::fabs(a.alpha() - 1.0) < 1e-12);
    a.observe(100, 8);  // over-report clamps at f = 1
    CHECK(std::fabs(a.alpha() - std::exp(0.5)) < 1e-12);

    CHECK(DraftLengthScale::cap_for_batch(0) == 64);
    CHECK(DraftLengthScale::cap_for_batch(1) == 64);
    CHECK(DraftLengthScale::cap_for_batch(16) == 24);
    CHECK(DraftLengthScale::cap_for_batch(64) == 24);
    bool mono = true;
    for (uint32_t b = 1; b < 16; ++b) {
        if (DraftLengthScale::cap_for_batch(b + 1) > DraftLengthScale::cap_for_batch(b)) mono = false;
    }
    CHECK(mono);
    DraftLengthScale big;
    for (int i = 0; i < 200; ++i) big.observe(8, 8);
    CHECK(big.draft_len(32, 1) == 64);   // 12 * 32 capped at 64 for b = 1
    CHECK(big.draft_len(32, 16) == 24);  // capped at 24 for b = 16
    CHECK(big.draft_len(0, 1) >= 1);
    DraftLengthScale small;
    for (int i = 0; i < 500; ++i) small.observe(0, 8);
    CHECK(small.draft_len(8, 1) == 1);
}

// ---------------------------------------------------------------------------
// 8. TLAR
// ---------------------------------------------------------------------------

static void test_tlar() {
    std::printf("[8] TLAR causal gate\n");
    {
        TlarController t;
        CHECK(std::fabs(t.ema_alpha() - (1.0 - std::pow(2.0, -1.0 / 32.0))) < 1e-15);
        // Half-life: 32 pure misses halve rho_hat exactly.
        const double r0 = t.rho_hat();
        for (int i = 0; i < 32; ++i) {
            const auto d = t.decide();
            CHECK(d.gate);
            t.observe(0.0);
        }
        CHECK(std::fabs(t.rho_hat() - 0.5 * r0) < 1e-12);
    }
    {
        TlarController t;  // success stream: full width
        for (int i = 0; i < 300; ++i) {
            const auto d = t.decide();
            CHECK(d.gate && !d.probe);
            t.observe(1.0);
        }
        CHECK(t.rho_hat() > 0.99);
        CHECK(t.decide().k == 4);
    }
    {
        TlarController t;  // high-entropy misses: suppression
        int closed_at = -1, attempts_late = 0;
        for (int i = 0; i < 1200; ++i) {
            const auto d = t.decide();
            if (d.gate) {
                if (i >= 400) ++attempts_late;
                t.observe(0.0);
            }
            if (closed_at < 0 && !t.gate_open()) closed_at = i;
        }
        std::printf("    gate closed at step %d, late attempts %d/800 (probes only)\n", closed_at,
                    attempts_late);
        CHECK(closed_at >= 0 && closed_at < 120);
        CHECK(attempts_late <= 800 / 16 + 2);
        CHECK(t.width() == 1);  // k_t clipped to k_min
        CHECK(!t.gate_open());

        // Recovery: sustained hits on probes re-open the gate.
        int reopened_at = -1;
        for (int i = 0; i < 800 && reopened_at < 0; ++i) {
            const auto d = t.decide();
            if (d.gate) t.observe(1.0);
            if (t.gate_open()) reopened_at = i;
        }
        std::printf("    reopened after %d steps of probe hits\n", reopened_at);
        CHECK(reopened_at >= 0 && reopened_at < 400);
    }
    {
        TlarController t;  // mixed 60 % stream stays open with 1 < k < k_max band
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> u(0, 1);
        int closed = 0;
        for (int i = 0; i < 2000; ++i) {
            const auto d = t.decide();
            if (!d.gate) ++closed;
            else t.observe(u(rng) < 0.6 ? 1.0 : 0.0);
        }
        CHECK(closed == 0);
        CHECK(t.rho_hat() > 0.3 && t.rho_hat() < 0.9);
        const uint32_t k = t.width();
        CHECK(k >= 1 && k <= 4);
    }
    {
        TlarController t;  // NaN / out of range outcomes are treated as misses / clamped
        t.observe(std::nan(""));
        CHECK(t.rho_hat() < 0.5);
        t.reset();
        t.observe(7.0);
        CHECK(t.rho_hat() <= 1.0);
    }
}

// ---------------------------------------------------------------------------
// 9. SpecSplice
// ---------------------------------------------------------------------------

using Paths = std::set<std::vector<int32_t>>;

static std::vector<std::vector<int32_t>> tree_paths(const HybridTree& t) {
    std::vector<std::vector<int32_t>> p(t.n);
    for (uint32_t i = 0; i < t.n; ++i) {
        if (t.parent[i] >= 0) p[i] = p[static_cast<size_t>(t.parent[i])];
        p[i].push_back(t.token[i]);
    }
    return p;
}

// Deliberately naive merge (no dedup): the mutation baseline that MUST fail verify_tree.
static HybridTree naive_merge(const std::vector<NeuralNode>& neural,
                              const std::vector<std::pair<int32_t, std::vector<int32_t>>>& chains) {
    HybridTree t;
    for (const auto& nd : neural) {
        const uint32_t k = t.n++;
        t.parent[k] = nd.parent;
        t.token[k]  = nd.token;
        t.s_hat[k]  = std::min(nd.s_hat, 1.0f);
        t.source[k] = kSrcNeural;
    }
    for (const auto& ch : chains) {
        int32_t cur = ch.first;
        for (int32_t x : ch.second) {
            if (t.n >= HybridTree::kMaxNodes) break;
            const uint32_t k = t.n++;
            t.parent[k] = cur;
            t.token[k]  = x;
            t.s_hat[k]  = 0.01f;
            t.source[k] = kSrcCpu;
            cur = static_cast<int32_t>(k);
        }
    }
    return t;
}

static void test_splice_explicit() {
    std::printf("[9a] SpecSplice explicit dedup\n");
    std::vector<NeuralNode> nn = {
        {-1, 10, 0.80f}, {0, 11, 0.60f}, {1, 12, 0.50f}, {0, 13, 0.30f}, {-1, 20, 0.25f},
    };
    SpecSpliceBuilder b;
    CHECK(b.set_neural(nn.data(), nn.size()) == SpecSpliceBuilder::Status::Ok);
    const int32_t c1[] = {10, 11, 12, 14};  // 3 dup edges + 1 new (under neural node 2)
    const int32_t c2[] = {14};              // splice at node 3 -> new, different parent
    const int32_t c3[] = {20, 21};          // 1 dup + 1 new (under neural node 4)
    CHECK(b.add_cpu_continuation(-1, c1, 4, 0.9f) == 1);
    CHECK(b.add_cpu_continuation(3, c2, 1, 0.9f) == 1);
    CHECK(b.add_cpu_continuation(-1, c3, 2, 0.9f) == 1);
    CHECK(b.add_cpu_continuation(-1, c1, 4, 0.9f) == 0);  // fully duplicate chain: 0 new slots
    CHECK(b.union_size() == 8);
    CHECK(b.dup_edges_merged() == 3 + 1 + 4);
    HybridTree t;
    b.build(t);
    CHECK(t.n == 8);
    CHECK(verify_tree(t));
    CHECK(t.dup_edges_merged == 8);
    // Merged nodes carry both source bits; every CPU-only node respects the lambda bound.
    for (uint32_t i = 0; i < t.n; ++i) {
        if (t.source[i] != kSrcCpu) continue;
        const float sp = t.parent[i] < 0 ? 1.0f : t.s_hat[static_cast<size_t>(t.parent[i])];
        const bool cpu_parent = t.parent[i] >= 0 && t.source[static_cast<size_t>(t.parent[i])] == kSrcCpu;
        CHECK(t.s_hat[i] <= (cpu_parent ? sp : 0.20f * sp) + 1e-6f);
    }
    // Same result, but via paths: neural nodes are the only ones present with both bits.
    uint32_t both = 0;
    for (uint32_t i = 0; i < t.n; ++i) both += (t.source[i] == (kSrcNeural | kSrcCpu)) ? 1u : 0u;
    CHECK(both == 4);  // 10, 11, 12, 20

    // Naive concatenation wastes slots on duplicate edges and MUST be rejected.
    std::vector<std::pair<int32_t, std::vector<int32_t>>> chains = {
        {-1, {10, 11, 12, 14}}, {3, {14}}, {-1, {20, 21}}};
    const HybridTree naive = naive_merge(nn, chains);
    CHECK(naive.n == 5 + 4 + 1 + 2);
    CHECK(!verify_tree(naive));

    // Splice outside range / negative junk is ignored.
    CHECK(b.add_cpu_continuation(99, c2, 1, 0.9f) == 0);
    CHECK(b.add_cpu_continuation(-7, c2, 1, 0.9f) == 0);
    CHECK(b.add_cpu_continuation(-1, c2, 1, 0.0f) == 0);
    CHECK(b.add_cpu_continuation(-1, c2, 1, std::nanf("")) == 0);
    CHECK(b.add_cpu_continuation(-1, nullptr, 1, 0.5f) == 0);

    // neural_path gives the SAM retrieval context for a splice point.
    std::array<int32_t, 8> path{};
    CHECK(b.neural_path(2, path.data(), path.size()) == 3 && path[0] == 10 && path[1] == 11 && path[2] == 12);
    CHECK(b.neural_path(2, path.data(), 2) == 0);
    CHECK(b.neural_path(-1, path.data(), path.size()) == 0);

    // Budget truncation keeps the highest-survival, ancestor-closed prefix.
    SpecSpliceBuilder::Config cfg;
    cfg.budget = 4;
    SpecSpliceBuilder b4(cfg);
    CHECK(b4.set_neural(nn.data(), nn.size()) == SpecSpliceBuilder::Status::Ok);
    HybridTree t4;
    b4.build(t4);
    CHECK(t4.n == 4 && verify_tree(t4));
    CHECK(t4.token[0] == 10 && t4.token[1] == 11 && t4.token[2] == 12 && t4.token[3] == 13);

    // Fail-closed neural input validation.
    {
        SpecSpliceBuilder v;
        std::vector<NeuralNode> bad = {{-1, 1, 0.5f}, {1, 2, 0.5f}};  // forward parent ref
        CHECK(v.set_neural(bad.data(), bad.size()) == SpecSpliceBuilder::Status::BadNeuralInput);
        v.begin();
        bad = {{-1, 1, std::nanf("")}};
        CHECK(v.set_neural(bad.data(), bad.size()) == SpecSpliceBuilder::Status::BadNeuralInput);
        v.begin();
        bad = {{-1, -5, 0.5f}};
        CHECK(v.set_neural(bad.data(), bad.size()) == SpecSpliceBuilder::Status::BadNeuralInput);
        v.begin();
        std::vector<NeuralNode> seventeen(17, NeuralNode{-1, 0, 0.1f});
        for (size_t i = 0; i < seventeen.size(); ++i) seventeen[i].token = static_cast<int32_t>(i);
        CHECK(v.set_neural(seventeen.data(), seventeen.size()) == SpecSpliceBuilder::Status::BadNeuralInput);
        CHECK(v.union_size() == 0);
    }
}

static void test_splice_fuzz() {
    std::printf("[9b] SpecSplice fuzz vs independent path-set oracle\n");
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    uint64_t probes = 0, lookups = 0;
    size_t trunc_cases = 0, dup_cases = 0;
    bool all_ok = true;
    for (int iter = 0; iter < 4000; ++iter) {
        const size_t M = rng() % 17;
        std::vector<NeuralNode> nn(M);
        for (size_t i = 0; i < M; ++i) {
            nn[i].parent = (i == 0 || rng() % 4 == 0) ? -1 : static_cast<int32_t>(rng() % i);
            nn[i].token  = static_cast<int32_t>(rng() % 5);  // tiny alphabet: duplicates are common
            nn[i].s_hat  = u(rng);                           // may violate monotonicity: clamped
        }
        SpecSpliceBuilder::Config cfg;
        cfg.budget = (iter % 3 == 0) ? 64 : 1 + rng() % 40;
        SpecSpliceBuilder b(cfg);
        if (b.set_neural(nn.data(), nn.size()) != SpecSpliceBuilder::Status::Ok) { all_ok = false; continue; }

        Paths oracle;
        std::vector<std::vector<int32_t>> npath(M);
        for (size_t i = 0; i < M; ++i) {
            if (nn[i].parent >= 0) npath[i] = npath[static_cast<size_t>(nn[i].parent)];
            npath[i].push_back(nn[i].token);
            oracle.insert(npath[i]);
        }
        const size_t nc = rng() % 7;
        for (size_t c = 0; c < nc; ++c) {
            const int32_t splice = (M > 0 && rng() % 2) ? static_cast<int32_t>(rng() % M) : -1;
            std::vector<int32_t> chain(1 + rng() % 8);
            for (auto& x : chain) x = static_cast<int32_t>(rng() % 5);
            const float conf = 0.1f + 0.9f * u(rng);
            b.add_cpu_continuation(splice, chain.data(), chain.size(), conf);
            std::vector<int32_t> p = splice >= 0 ? npath[static_cast<size_t>(splice)] : std::vector<int32_t>{};
            for (int32_t x : chain) {
                p.push_back(x);
                oracle.insert(p);
            }
        }
        HybridTree t;
        b.build(t);
        probes += b.probes();
        lookups += b.lookups();
        if (b.dup_edges_merged() > 0) ++dup_cases;

        const size_t expect = std::min<size_t>(oracle.size(), cfg.budget);
        if (b.union_size() != oracle.size()) all_ok = false;
        if (t.n != expect) all_ok = false;
        if (!verify_tree(t)) all_ok = false;
        if (oracle.size() > cfg.budget) ++trunc_cases;

        // Output is a subset of the oracle; equal when nothing was truncated.
        const auto paths = tree_paths(t);
        Paths got(paths.begin(), paths.end());
        if (got.size() != t.n) all_ok = false;  // zero duplicate paths
        for (const auto& p : got) {
            if (!oracle.count(p)) all_ok = false;
        }
        if (oracle.size() <= cfg.budget && got != oracle) all_ok = false;
        // Best-first: survival is non-increasing in pop order; CPU bounds hold.
        for (uint32_t i = 1; i < t.n; ++i) {
            if (t.s_hat[i] > t.s_hat[i - 1] + 1e-6f) all_ok = false;
        }
        for (uint32_t i = 0; i < t.n; ++i) {
            if (t.source[i] != kSrcCpu) continue;
            const float sp = t.parent[i] < 0 ? 1.0f : t.s_hat[static_cast<size_t>(t.parent[i])];
            const bool cpu_parent = t.parent[i] >= 0 && t.source[static_cast<size_t>(t.parent[i])] == kSrcCpu;
            if (t.s_hat[i] > (cpu_parent ? sp : 0.20f * sp) + 1e-6f) all_ok = false;
        }
    }
    CHECK(all_ok);
    const double avg_probes = static_cast<double>(probes) / static_cast<double>(std::max<uint64_t>(lookups, 1));
    std::printf("    4000 cases (%zu with dup merges, %zu truncated), avg probes/lookup = %.3f\n",
                dup_cases, trunc_cases, avg_probes);
    CHECK(dup_cases > 1000 && trunc_cases > 50);
    CHECK(avg_probes < 2.5);  // O(1) per element => O(M) total
}

static void test_splice_mutations() {
    std::printf("[9c] negative mutation tests\n");
    std::vector<NeuralNode> nn = {{-1, 1, 0.9f}, {0, 2, 0.7f}, {1, 3, 0.5f}, {0, 4, 0.4f}, {-1, 5, 0.3f}};
    SpecSpliceBuilder b;
    CHECK(b.set_neural(nn.data(), nn.size()) == SpecSpliceBuilder::Status::Ok);
    const int32_t chain[] = {6, 7, 8};
    b.add_cpu_continuation(2, chain, 3, 0.8f);
    HybridTree good;
    b.build(good);
    CHECK(good.n >= 6 && verify_tree(good));

    auto mutated = [&](auto&& fn) {
        HybridTree m = good;
        fn(m);
        return verify_tree(m);
    };
    // Broken ancestor closure.
    CHECK(!mutated([](HybridTree& m) { m.parent[1] = 1; }));                       // self parent
    CHECK(!mutated([](HybridTree& m) { m.parent[1] = 4; }));                       // forward parent
    CHECK(!mutated([](HybridTree& m) { m.parent[0] = 0; }));                       // root points to self
    CHECK(!mutated([](HybridTree& m) { m.parent[2] = -2; }));                      // invalid parent id
    CHECK(!mutated([](HybridTree& m) { m.parent[m.n - 1] = static_cast<int32_t>(m.n); }));
    // Duplicate edge (same parent + token occupies two verify slots).
    CHECK(!mutated([](HybridTree& m) {
        m.parent[m.n] = m.parent[0];
        m.token[m.n]  = m.token[0];
        m.s_hat[m.n]  = m.s_hat[0] * 0.5f;
        m.source[m.n] = kSrcCpu;
        ++m.n;
    }));
    CHECK(!mutated([](HybridTree& m) {
        // Make two siblings share a token.
        for (uint32_t i = 1; i < m.n; ++i)
            for (uint32_t j = 0; j < i; ++j)
                if (m.parent[i] == m.parent[j]) { m.token[i] = m.token[j]; return; }
    }));
    // Survival monotonicity break and non-finite survival.
    CHECK(!mutated([](HybridTree& m) { m.s_hat[1] = m.s_hat[static_cast<size_t>(m.parent[1])] + 0.2f; }));
    CHECK(!mutated([](HybridTree& m) { m.s_hat[0] = std::nanf(""); }));
    // Oversized tree.
    CHECK(!mutated([](HybridTree& m) { m.n = HybridTree::kMaxNodes + 1; }));
    // Control: identity mutation passes.
    CHECK(mutated([](HybridTree&) {}));
}

// ---------------------------------------------------------------------------

int main() {
    test_sam_correctness();
    test_bounds();
    test_memory();
    test_latency();
    test_emission_forms();
    test_tiers();
    test_draft_scale();
    test_tlar();
    test_splice_explicit();
    test_splice_fuzz();
    test_splice_mutations();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILED\n");
    return 1;
}
