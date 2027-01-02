#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace hf::nemochonk;
using Draft = NemoChonkEngine::BatchMtpDraftResult;
using b4_splice::Config;
using b4_splice::History;
using b4_splice::Round;

namespace {

int lookup(History& h, int limit, int64_t* out) {
    return h.lookup(limit, -1, -1, -1, [](int64_t) { return false; }, out);
}

std::vector<int64_t> bytes(std::string_view s) {
    std::vector<int64_t> out;
    out.reserve(s.size());
    for (const unsigned char c : s) out.push_back(c);
    return out;
}

struct FixtureResult {
    int hits = 0;
    int correct = 0;
};

// A repeated short code/JSON/file fragment gives the suffix table a real
// anchor to find.  Every hit is checked token-for-token against the expected
// continuation, which is the TVD=0 exactness condition for this CPU test.
FixtureResult repeated_fixture(const std::vector<int64_t>& block, int min_anchor) {
    assert(block.size() == 3);
    const std::vector<int64_t> continuation{20, 21};
    std::vector<int64_t> prompt{1000};
    prompt.insert(prompt.end(), block.begin(), block.end());
    prompt.insert(prompt.end(), continuation.begin(), continuation.end());

    Config cfg{4, 65536, false};
    cfg.min_anchor = min_anchor;
    History h(prompt, 512, cfg);
    int64_t out[4]{};
    FixtureResult result;
    for (int event = 1; event <= 16; ++event) {
        // Every occurrence of the 3-token anchor has a different preceding
        // token.  Thus a 3-gram hit is exact, while a 4-gram hit is impossible.
        h.append(1000 + event);
        h.append(block[0]);
        h.append(block[1]);
        h.append(block[2]);
        const int k = lookup(h, 2, out);
        if (k > 0) {
            ++result.hits;
            assert(k == 2);
            assert(out[0] == continuation[0] && out[1] == continuation[1]);
            ++result.correct;
        }
        h.append(continuation[0]);
        h.append(continuation[1]);
    }
    return result;
}

void check_fixture(const char* name, const std::vector<int64_t>& block) {
    const FixtureResult legacy = repeated_fixture(block, 4);
    const FixtureResult turbo = repeated_fixture(block, 3);
    std::printf("%s: min_anchor=4 hits=%d correct=%d; min_anchor=3 hits=%d correct=%d\n",
                name, legacy.hits, legacy.correct, turbo.hits, turbo.correct);
    assert(legacy.correct == legacy.hits);
    assert(turbo.correct == turbo.hits);
    assert(turbo.hits > legacy.hits);
}

void test_registry() {
    std::set<std::string> names;
    for (const auto& spec : hf::settings::registry()) {
        assert(names.insert(spec.name).second);
    }
    const auto* min_anchor = hf::settings::find_spec("NEFON_B4_SPECSPLICE_MIN_ANCHOR");
    const auto* window = hf::settings::find_spec("NEFON_B4_SPECSPLICE_PROMPT_WINDOW");
    const auto* allow_k1 = hf::settings::find_spec("NEFON_B4_SPECSPLICE_ALLOW_K1");
    assert(min_anchor && window && allow_k1);
    assert(min_anchor->type == hf::settings::Type::Int);
    assert(std::string_view(min_anchor->default_value) == "4");
    assert(min_anchor->min_value == 2 && min_anchor->max_value == 6);
    assert(window->type == hf::settings::Type::Int);
    assert(std::string_view(window->default_value) == "16384");
    assert(window->min_value == 4096 && window->max_value == 131072);
    assert(allow_k1->type == hf::settings::Type::Bool);
    assert(std::string_view(allow_k1->default_value) == "0");
    std::printf("registry=%zu unique; W134-A settings present\n", names.size());
}

void test_env_parsing() {
    hf::env::set("NEFON_B4_SPECSPLICE_MIN_ANCHOR", "3");
    hf::env::set("NEFON_B4_SPECSPLICE_PROMPT_WINDOW", "65536");
    hf::env::set("NEFON_B4_SPECSPLICE_ALLOW_K1", "1");
    Config c = Config::from_env();
    assert(c.min_anchor == 3 && c.prompt_window == 65536 && c.allow_k1);

    hf::env::set("NEFON_B4_SPECSPLICE_MIN_ANCHOR", "1");
    hf::env::set("NEFON_B4_SPECSPLICE_PROMPT_WINDOW", "4095");
    c = Config::from_env();
    assert(c.min_anchor == 2 && c.prompt_window == 4096);
    hf::env::set("NEFON_B4_SPECSPLICE_MIN_ANCHOR", "7");
    hf::env::set("NEFON_B4_SPECSPLICE_PROMPT_WINDOW", "131073");
    c = Config::from_env();
    assert(c.min_anchor == 6 && c.prompt_window == 131072);
    hf::env::set("NEFON_B4_SPECSPLICE_MIN_ANCHOR", "not-a-number");
    hf::env::set("NEFON_B4_SPECSPLICE_PROMPT_WINDOW", "bad");
    c = Config::from_env();
    assert(c.min_anchor == 4 && c.prompt_window == 16384);

    hf::env::unset("NEFON_B4_SPECSPLICE_MIN_ANCHOR");
    hf::env::unset("NEFON_B4_SPECSPLICE_PROMPT_WINDOW");
    hf::env::unset("NEFON_B4_SPECSPLICE_ALLOW_K1");
}

void test_legacy_defaults() {
    const std::vector<int64_t> prompt{4, 5, 6, 7, 4, 5, 6, 7, 8, 9};
    History a(prompt, 512);
    History b(prompt, 512, Config{});
    assert(a.ids == b.ids);
    assert(a.index.memory_bytes() == b.index.memory_bytes());
    for (int limit = 1; limit <= 4; ++limit) {
        int64_t out_a[4]{}, out_b[4]{};
        const int ka = lookup(a, limit, out_a);
        const int kb = lookup(b, limit, out_b);
        assert(ka == kb);
        assert(std::equal(out_a, out_a + ka, out_b));
    }

    Draft base{};
    base.draft_k[0] = 2;
    base.draft_k[1] = 1;
    base.draft_ids[0][0] = 77;
    base.draft_ids[1][0] = 88;
    Round r1;
    Round r2(Config{});
    for (Round* r : {&r1, &r2}) {
        r->suffix.draft_k[0] = 4;
        r->suffix.draft_ids[0][0] = 99;
        r->suffix.draft_k[1] = 3;
        r->suffix.draft_ids[1][0] = 66;
    }
    for (bool keep : {false, true}) {
        for (int budget : {0, 4, 8}) {
            auto d1 = r1.select(2, budget, keep, [&] { return base; });
            auto d2 = r2.select(2, budget, keep, [&] { return base; });
            assert(r1.skip == r2.skip);
            for (int b = 0; b < 2; ++b) {
                assert(d1.draft_k[b] == d2.draft_k[b]);
                assert(d1.draft_ids[b][0] == d2.draft_ids[b][0]);
            }
        }
    }
    std::printf("legacy defaults match W132-B\n");
}

void test_prompt_window() {
    const std::vector<int64_t> anchor{10, 11, 12, 13};
    const std::vector<int64_t> continuation{20, 21, 22, 23};
    std::vector<int64_t> prompt = anchor;
    prompt.insert(prompt.end(), continuation.begin(), continuation.end());
    prompt.insert(prompt.end(), 20000, 99);
    prompt.insert(prompt.end(), anchor.begin(), anchor.end());

    History wide(prompt, 512, Config{4, 65536, false});
    History narrow(prompt, 512, Config{4, 16384, false});
    assert(wide.ids.size() == prompt.size());
    assert(narrow.ids.size() == 16384);

    int64_t out[4]{};
    const int kw = lookup(wide, 4, out);
    assert(kw == 4);
    assert(std::equal(out, out + 4, continuation.begin()));
    int64_t out_narrow[4]{};
    assert(lookup(narrow, 4, out_narrow) == 0);
    std::printf("prompt_window=65536 recovered the earlier anchor; 16384 did not\n");
}

void test_allow_k1() {
    const std::vector<int64_t> prompt{10, 11, 12, 13, 10, 11, 12, 13};
    History off(prompt, 16, Config{4, 16384, false});
    History on(prompt, 16, Config{4, 16384, true});
    int64_t out_off[4]{}, out_on[4]{};
    assert(lookup(off, 1, out_off) == 0);
    const int k = lookup(on, 1, out_on);
    assert(k == 1);
    assert(out_on[0] == 10);

    Draft base{};
    base.draft_k[0] = 1;
    base.draft_k[1] = 1;
    base.draft_ids[0][0] = 77;
    base.draft_ids[1][0] = 88;
    Round r(Config{4, 16384, true});
    r.suffix.draft_k[0] = 1;
    r.suffix.draft_ids[0][0] = 99;
    r.suffix.draft_k[1] = 1;
    r.suffix.draft_ids[1][0] = 88;
    int calls = 0;
    auto result = r.select(2, 4, true, [&] { ++calls; return base; });
    assert(calls == 1);
    assert(result.draft_k[0] == 1 && result.draft_k[1] == 1);
    assert(result.draft_ids[0][0] == 99 && result.draft_ids[1][0] == 88);
    assert(r.suffix.draft_k[0] == 1 && r.suffix.draft_k[1] == 1);

    Round legacy(Config{4, 16384, false});
    legacy.suffix = r.suffix;
    legacy.suffix.draft_k[0] = 1;
    legacy.suffix.draft_k[1] = 1;
    auto legacy_result = legacy.select(2, 4, true, [&] { return base; });
    assert(legacy_result.draft_k[0] == 1 && legacy_result.draft_k[1] == 1);
    assert(legacy_result.draft_ids[0][0] == 77);
    std::printf("allow_k1=1 preserves keep_shape at old==1; legacy rejects K=1\n");
}

} // namespace

int main() {
    hf::env::unset("NEFON_B4_SPECSPLICE_MIN_ANCHOR");
    hf::env::unset("NEFON_B4_SPECSPLICE_PROMPT_WINDOW");
    hf::env::unset("NEFON_B4_SPECSPLICE_ALLOW_K1");

    test_registry();
    test_env_parsing();
    test_legacy_defaults();
    check_fixture("code", bytes("x=1"));
    check_fixture("json", bytes("{} "));
    check_fixture("file", bytes("txt"));
    test_prompt_window();
    test_allow_k1();

    hf::env::unset("NEFON_B4_SPECSPLICE_MIN_ANCHOR");
    hf::env::unset("NEFON_B4_SPECSPLICE_PROMPT_WINDOW");
    hf::env::unset("NEFON_B4_SPECSPLICE_ALLOW_K1");
    std::printf("W134-A B4 SpecSplice turbo CPU tests PASS\n");
    return 0;
}
