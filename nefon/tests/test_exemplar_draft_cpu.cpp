// CPU test of the Exemplar Draft Memory (packet #18). Exit code: 0 = passed.
//  1. match: finds the stored key among 256, respects tau, ignores empty entries
//  2. bookkeeping: insert on a base mistake, override accounting, deactivation after two misses, relearning
//  3. closed loop: a linear head that keeps making the same mistakes is corrected after one exposure

#include "nemochonk_exemplar_draft.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <vector>

using namespace hf::nemochonk;

static int g_fail = 0;
static void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok  " : "FAIL", what); g_fail += ok ? 0 : 1; }

int main() {
    std::mt19937 rng(5);
    std::normal_distribution<float> N;
    auto vec = [&] { std::vector<float> v(edm::kDim); for (auto& x : v) x = N(rng) * 0.37f; return v; };  // any scale: the kernel normalizes
    auto mixv = [&](const std::vector<float>& a, float noise) { auto v = a; for (auto& x : v) x += noise * 0.37f * N(rng); return v; };
    std::vector<int8_t> keys(size_t(edm::kWords) * edm::kEntries * 4, 0), q(edm::kDim);
    edm::Meta meta;
    {
        edm::Memory mem;
        mem.fill_meta(meta);
        edm::quantize_cpu(vec().data(), q.data());
        check(edm::match_cpu(keys.data(), meta, q.data(), 0.0f, 11).entry == -1, "empty memory never matches");
        std::vector<std::vector<float>> ks;
        for (int e = 0; e < edm::kEntries; ++e) {
            ks.push_back(vec());
            edm::quantize_cpu(ks.back().data(), q.data());
            edm::insert_cpu(keys.data(), q.data(), e);
            meta.token[e] = 1000 + e;
            meta.active[e] = 1;
        }
        int right = 0;
        float lo = 1.0f;
        for (int e = 0; e < edm::kEntries; e += 5) {
            edm::quantize_cpu(mixv(ks[size_t(e)], 0.4f).data(), q.data());
            const edm::Hit h = edm::match_cpu(keys.data(), meta, q.data(), 0.85f, 7);
            right += h.entry == e && h.base_token == 7;
            lo = std::min(lo, h.cosine);
        }
        check(right == (edm::kEntries + 4) / 5, "noisy copies find their key");
        check(lo > 0.90f && lo < 0.96f, "INT8 cosine matches 1/sqrt(1+0.16) = 0.928");
        edm::quantize_cpu(vec().data(), q.data());
        check(edm::match_cpu(keys.data(), meta, q.data(), 0.85f, 7).entry == -1, "an unrelated vector stays below tau");
    }
    {
        edm::Memory mem;
        edm::Hit ring[edm::kRing] = {};
        for (auto& h : ring) h = {-1, 5, 0.1f, 0};
        int32_t truth[3] = {5, 5, 9};                 // two accepted, the third corrected
        edm::Update u = mem.observe(ring, 14, truth, 3);  // positions 14, 15, 16 -> ring rows 14, 15, 0
        check(u.insert_entry == 0 && u.insert_row == 0 && u.meta_dirty, "a base mistake is stored from the right ring row");
        ring[1] = {0, 5, 0.9f, 0};
        truth[0] = 9;
        mem.observe(ring, 1, truth, 1);
        check(mem.stats().override_gain == 1 && mem.stats().repeat_fixable == 1, "the repeated mistake counts as fixed");
        truth[0] = 5;                                  // now the entry is wrong where the base head is right
        for (int i = 0; i < 2; ++i) mem.observe(ring, 1, truth, 1);
        mem.fill_meta(meta);
        check(mem.stats().override_loss == 2 && meta.active[0] == 0, "an entry that hurts is switched off");
        truth[0] = 77;
        mem.observe(ring, 1, truth, 1);
        mem.fill_meta(meta);
        check(meta.token[0] == 77 && meta.active[0] == 1, "a second miss replaces the token");
    }
    {
        edm::Memory mem;
        std::fill(keys.begin(), keys.end(), int8_t(0));
        std::vector<std::vector<float>> ctx;
        for (int c = 0; c < 60; ++c) ctx.push_back(vec());
        int ok_base = 0, ok_mem = 0, n = 0;
        std::vector<int8_t> ring(size_t(edm::kRing) * edm::kDim);
        for (int step = 0; step < 1500; ++step) {
            const int c = int(rng() % 60), base = c, target = c < 25 ? 500 + c : c;  // 25 contexts are session-specific
            const int row = step & (edm::kRing - 1);
            int8_t* r = ring.data() + size_t(row) * edm::kDim;
            edm::quantize_cpu(mixv(ctx[size_t(c)], 0.3f).data(), r);  // two noisy copies: cosine 1/(1 + 0.09) = 0.92
            mem.fill_meta(meta);
            edm::Hit hits[edm::kRing] = {};
            hits[row] = edm::match_cpu(keys.data(), meta, r, 0.85f, base);
            const int draft = (hits[row].entry >= 0 && meta.active[hits[row].entry]) ? meta.token[hits[row].entry] : base;
            const int32_t truth = target;
            const edm::Update u = mem.observe(hits, step, &truth, 1);
            if (u.insert_entry >= 0) edm::insert_cpu(keys.data(), r, u.insert_entry);
            if (step >= 500) { ++n; ok_base += base == target; ok_mem += draft == target; }
        }
        std::printf("  closed loop: base %.3f, with memory %.3f, R = %.3f\n", double(ok_base) / n, double(ok_mem) / n,
                    double(mem.stats().repeat_fixable) / double(mem.stats().base_wrong));
        check(ok_mem == n, "every repeated mistake is corrected after one exposure");
    }
    std::printf("== exemplar draft: %s ==\n", g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
