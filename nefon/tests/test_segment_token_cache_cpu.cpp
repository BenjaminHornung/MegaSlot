// Native-Linux pack / I: CPU test of include/segment_token_cache.hpp.
//   1. random inserts and lookups against a plain reference: a hit returns exactly the tokens that were stored for this text and
//      flag, the byte limit holds, and the entry that was used longest ago goes first
//   2. several threads at once
#include "segment_token_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <thread>

using hf::SegmentTokenCache;
static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 20) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static std::string text_of(unsigned id) { // long common prefixes, so that only the full text tells two entries apart
    std::string s(64 + id % 200, 'x');
    s += std::to_string(id);
    return s;
}
static std::vector<int64_t> tokens_of(unsigned id, bool special) {
    std::vector<int64_t> v(1 + id % 37);
    for (size_t i = 0; i < v.size(); ++i) v[i] = int64_t((id * 7919u + i * 13u + (special ? 5u : 0u)) % 262144u);
    return v;
}

static void test_against_reference() {
    std::mt19937 g(3);
    for (size_t limit : {size_t(0), size_t(3000), size_t(20000), size_t(1) << 20}) {
        SegmentTokenCache c;
        c.set_limit(limit);
        struct E { unsigned id; bool special; size_t cost; };
        std::vector<E> ref; // front = used last
        const auto at = [&](unsigned id, bool sp) { return std::find_if(ref.begin(), ref.end(), [&](const E& e) { return e.id == id && e.special == sp; }); };
        for (int step = 0; step < 40000; ++step) {
            const unsigned id = unsigned(g() % 97) * (g() % 5 ? 1 : 3);
            const bool sp = g() % 4 == 0;
            const std::string t = text_of(id);
            std::vector<int64_t> out{42};
            const bool hit = c.find(t, sp, out);
            auto it = at(id, sp);
            CHECK(hit == (it != ref.end()), "limit %zu step %d: hit %d, expected %d", limit, step, hit, it != ref.end());
            const auto want = tokens_of(id, sp);
            if (hit) {
                CHECK(out.size() == want.size() + 1 && out[0] == 42 && std::equal(want.begin(), want.end(), out.begin() + 1), "wrong tokens");
                std::rotate(ref.begin(), it, it + 1);
            } else {
                CHECK(out.size() == 1, "a miss must not append");
                c.insert(t, sp, want.data(), want.size());
                const size_t cost = t.size() + want.size() * 4 + 160;
                if (cost <= limit) ref.insert(ref.begin(), E{id, sp, cost});
                size_t sum = 0;
                for (const E& e : ref) sum += e.cost;
                while (sum > limit) { sum -= ref.back().cost; ref.pop_back(); }
                CHECK(c.stats().bytes == sum && c.stats().entries == ref.size() && sum <= limit, "%zu bytes in %zu entries, expected %zu in %zu", c.stats().bytes,
                      c.stats().entries, sum, ref.size());
            }
        }
        c.clear();
        std::vector<int64_t> out;
        CHECK(!c.find(text_of(1), false, out) && c.stats().bytes == 0, "clear");
    }
    SegmentTokenCache c;
    c.set_limit(1 << 20);
    const int64_t id = 7, big = int64_t(1) << 40;
    c.insert("short", false, &id, 1);
    std::vector<int64_t> out;
    CHECK(!c.find("short", false, out) && c.stats().entries == 0, "short texts are not stored");
    c.insert(text_of(5), false, &big, 1);
    CHECK(!c.find(text_of(5), false, out) && c.stats().entries == 0 && c.stats().bytes == 0, "a token id that does not fit is not stored");
}

static void test_threads() {
    SegmentTokenCache c;
    c.set_limit(30000);
    std::vector<std::thread> th;
    std::vector<int> bad(4, 0);
    for (int k = 0; k < 4; ++k)
        th.emplace_back([&, k] {
            std::mt19937 g(unsigned(k) + 1);
            for (int i = 0; i < 50000; ++i) {
                const unsigned id = unsigned(g() % 150);
                const bool sp = g() % 2;
                std::vector<int64_t> out;
                const auto want = tokens_of(id, sp);
                if (c.find(text_of(id), sp, out)) bad[size_t(k)] += out != want;
                else c.insert(text_of(id), sp, want.data(), want.size());
            }
        });
    for (auto& t : th) t.join();
    for (int b : bad) CHECK(b == 0, "%d wrong results in one thread", b);
    CHECK(c.stats().hits > 1000 && c.stats().evicted > 1000 && c.stats().bytes <= 30000, "threads: hits %llu evicted %llu", (unsigned long long)c.stats().hits,
          (unsigned long long)c.stats().evicted);
}

int main() {
    test_against_reference();
    test_threads();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
