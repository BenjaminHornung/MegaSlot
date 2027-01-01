#include "nemochonk_w124_b4_prefill_turbo.hpp"
#include "nemochonk_config.hpp"
#include "settings_registry.hpp"
#include <cassert>
#include <cstdio>
#include <set>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w124;

static void ranges() {
    Tier t{false, true, 16384, 8192, 1, 1, 16384};
    auto check = [&](int pos, int end, int limit, int expected, Reject why) {
        auto r = Reject::ok;
        assert(wide_rows(r, t, pos, end, limit, 4096, 2048, nullptr, false, -1, -1,
                         false, true) == expected);
        assert(r == why);
    };
    for (int p = 0; p < 256; ++p) {
        check(p, p+255, 8192, 0, Reject::short_range);
        check(p, p+256, 8192, 256, Reject::ok);
        check(p, p+300, 8192, 256, Reject::ok);
        check(p, p+511, 8192, 256, Reject::ok);
        check(p, p+512, 8192, 512, Reject::ok);
        check(p, p+2000, 8192, 1792, Reject::ok);
        check(p, p+4097, 8192, 4096, Reject::ok);
        check(p, p+2048, p+256, 256, Reject::ok);
        check(p, p+2048, p, 0, Reject::tail);
        auto r = Reject::ok;
        assert(!wide_rows(r, t, p, p+300, 8192, 4096, 2048));
        assert(r == (p ? Reject::alignment : Reject::short_range));
    }
    check(-1, 300, 300, 0, Reject::alignment);
    check(7936, 8192, 9000, 256, Reject::ok);
    check(7937, 8193, 9000, 0, Reject::straddle);
    check(8192, 8448, 9000, 256, Reject::ok);
    check(16129, 16385, 16385, 0, Reject::tier);
    // W125 classified a 255-row pre-tail remainder and the V4 tail separately.
    // 1023 tokens, last 256 protected, cache checkpoint at 512.
    Prefill p;
    p.total = 1023;
    p.turbo = true;
    p.v4_tail = 256;
    assert(p.aligned() == 512);
    auto old = Reject::ok;
    assert(!wide_rows(old, t, 767, 1023, 767, 4096, 2048) && old == Reject::alignment);
    check(512, 1023, 767, 0, Reject::short_range);
    check(767, 1023, 767, 0, Reject::tail);
    assert(unaligned_prologue_rows(true, Reject::ok, t, 1, 768, 768, 4096, 2048, 256) == 255);
    check(1, 768, 768, 512, Reject::ok);
    int64_t ids[512]{};
    ids[256] = 9;
    auto r = Reject::ok;
    assert(wide_rows(r, t, 3, 515, 515, 4096, 2048, ids, false, 9, 10, false, true) == 256);
    ids[255] = 9;
    assert(!wide_rows(r, t, 3, 515, 515, 4096, 2048, ids, false, 9, 10, false, true));
    assert(r == Reject::decensor_mode);
}

static void scheduling() {
    assert(!interleave_budget(false, false, 2048));
    assert(!interleave_budget(true, false, 0));
    assert(interleave_budget(false, true, 8192) == 8192);
    Prefill p;
    p.total = 11264;
    auto tick = [&](bool busy, int tokens, int expected) {
        const int n = interleave_budget(true, busy, tokens);
        auto result = advance(p, true, n, [] { return false; },
            [&](int start, int end) { assert(start == p.cursor && end == expected); }, [] {});
        assert(result == (expected == p.total ? Result::Complete : Result::Yield));
    };
    tick(false, 2048, 4096);
    tick(true, 4096, 6144);
    tick(true, 1024, 7168);
    tick(false, 1024, 11264);
}

// Each word labels one FP32 row (all H columns share the same lifetime).
// Poison every reused range, including the DSA indexer and shared QKV.
static void simulate(int rows, bool grouped) {
    constexpr int S = 2048, H = 3072;
    static_assert(size_t(S)*H*sizeof(float) == (24u << 20));
    const int n = rows - S;
    assert(dual_shape(rows, S, H, 4096*H));
    assert(!dual_shape(rows, S, H, rows*H-1));
    assert(!dual_shape(S, S, H, 4096*H) && !dual_shape(4097, S, H, 8192*H));
    NemoChonkConfig cfg;
    cfg.parse_hybrid_pattern();
    using Buf = std::vector<int>;
    Buf mixed(S), sc(S), ffn(S), y(S), shared(2*S);
    int pairs = 0, solo = 0;
    bool ready = false;
    auto expect = [](const Buf& buf, int count, int value) {
        assert(std::all_of(buf.begin(), buf.begin()+count, [=](int v){ return v == value; }));
    };
    for (int b = 0; b < cfg.num_blocks; ++b) {
        const auto& spec = cfg.blocks[b];
        if (spec.ffn_type == FfnType::Moe) {
            if (!ready) continue;
            assert(!spec.is_gdp);
            ++pairs;
            std::copy_n(ffn.begin(), n, y.begin());
            expect(sc, S, 10*b+2);
            if (grouped) {
                std::copy_n(sc.begin(), S, shared.begin());
                expect(shared, S, 10*b+2);
            }
            std::copy_n(shared.begin()+S, n, sc.begin());
            for (int i = 0; i < 2; ++i) {
                expect(i ? y : mixed, i ? n : S, 10*b+i);
                if (i) expect(sc, n, 10*b+3);
                std::fill(shared.begin(), shared.end(), -1);
                std::fill(ffn.begin(), ffn.end(), -2);
            }
            ready = false;
            continue;
        }
        assert(spec.is_gdp);
        const bool emit = b+1 < cfg.num_blocks;
        const bool shortcut = emit && cfg.blocks[b+1].ffn_type == FfnType::Moe;
        if (emit && !shortcut) ++solo;
        if (ready && shortcut) std::copy_n(sc.begin(), n, ffn.begin());
        for (int i = 0; i < 2; ++i) {
            Buf& input = !i ? mixed : (ready && !shortcut ? sc : ffn);
            const int count = i ? n : S;
            if (ready) expect(input, count, 10*b+i);
            else std::fill_n(input.begin(), count, -3);
            std::fill(shared.begin(), shared.end(), -4);
            std::fill_n(y.begin(), count, -5);
            if (spec.ffn_type == FfnType::Dense) std::fill_n(ffn.begin(), count, -6);
            if (!emit) continue;
            Buf& out = i ? (shortcut ? ffn : sc) : mixed;
            std::fill_n(out.begin(), count, 10*(b+1)+i);
            if (shortcut) std::fill_n(i ? shared.begin()+S : sc.begin(), count, 10*(b+1)+2+i);
        }
        ready = emit;
    }
    assert(pairs == 8 && solo == 3 && !ready);
}

int main() {
    ranges();
    scheduling();
    simulate(4096, true);
    simulate(4096, false);
    simulate(2304, false);
    std::set<std::string> seen;
    std::set<std::string> flags{"NEFON_B4_SB_SHORT_RANGE_256", "NEFON_B4_SB_DUAL_FUSE_OUT",
                                "NEFON_B4_PREFILL_INTERLEAVE_ADAPTIVE"};
    for (const auto& d : hf::settings::registry()) {
        assert(seen.insert(d.name).second);
        if (flags.erase(d.name))
            assert(d.type == hf::settings::Type::Bool && !std::strcmp(d.default_value, "0"));
    }
    assert(flags.empty());
    std::printf("PASS ranges, scheduling, 8 pairs + 3 solo, %zu unique settings\n", seen.size());
}
