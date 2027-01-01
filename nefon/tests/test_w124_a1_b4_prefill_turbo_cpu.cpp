#include "nemochonk_w124_b4_prefill_turbo.hpp"

#include <array>
#include <cassert>
#include <cstdio>

using namespace hf::nemochonk::w124;

static void boundaries() {
    assert(slice_budget(nullptr) == 2048 && slice_budget("2303") == 2048);
    assert(slice_budget("256") == 256 && slice_budget("512junk") == 2048);
    assert(slice_budget("999999999999999") == 2048);
    assert(skip_v4(true, false) && !skip_v4(true, true) && !skip_v4(false, false));
    assert(prefix_limit(8192, true, true, true, 256) == 8192);
    assert(prefix_limit(8192, true, false, false, 256) == 0);
    assert(prefix_limit(8192, true, false, true, 0) == 0);
    assert(prefix_limit(128, true, false, true, 256) == 0);
    const int prefix = prefix_limit(8192, true, false, true, 256);
    Tier hot{true, false, 8192, 8192, 3, 3, 24576};
    assert(wide_rows(true, hot, 0, 8192, prefix, 4096, 512) == 4096);
    assert(wide_rows(true, hot, 4096, 8192, prefix, 4096, 512) == 3840);
    assert(wide_rows(true, hot, prefix, 8192, prefix, 4096, 512) == 0);
    assert(wide_rows(true, hot, 0, 2048, prefix, 4096, 512) == 2048);
    assert(wide_rows(false, hot, 0, 2048, prefix, 4096, 512) == 0);
    assert(wide_rows(true, hot, 0, 2048, prefix, 512, 512) == 0);
    assert(wide_rows(true, hot, 0, 511, prefix, 4096, 512) == 0);
    assert(!hot.permits(8192, 1));
    hot.gdp_slot = 2;
    assert(!hot.permits(0, 4096));
    Tier spill{false, true, 65536, 8192, 1, 1, 65536};
    assert(spill.permits(4096, 4096) && spill.permits(8192, 4096));
    assert(wide_rows(true, spill, 7936, 16384, 16384, 4096, 512) == 0);
    spill.offset = 8192;
    assert(!spill.permits(8192, 4096));
    spill.offset = 65536;
    spill.hot = true;
    assert(!spill.permits(0, 4096));
}

static void schedule() {
    std::array<Prefill, 4> slots{};
    slots[1].total = 6400;
    slots[1].cursor = slots[1].restored = 256;
    slots[2].total = 4352;
    slots[3].total = 4097;
    std::array<int, 4> rows{0, 256, 0, 0};
    std::array<int, 4> saves{};
    bool abort = false;
    auto tick = [&](int slot, bool cancel_after = false) {
        Prefill& p = slots[slot];
        auto result = advance(p, true, 2048, [&] { return abort; },
            [&](int start, int end) {
                assert(start == rows[slot] && end > start && end - start <= 2048);
                rows[slot] = end;
                if (cancel_after) abort = true;
                if (end == p.total && p.aligned() < end)
                    p.aligned_state = std::make_shared<std::vector<uint8_t>>(1, 42);
            }, [&] {
                assert(rows[slot] == p.total && !abort);
                if (slot == 3) assert(p.aligned() == 4096 && p.aligned_state->at(0) == 42);
                ++saves[slot];
            });
        if (result == Result::Yield) ++rows[0]; // existing sibling's decode turn
        return result;
    };
    assert(tick(1) == Result::Yield && tick(2) == Result::Yield);
    assert(tick(1) == Result::Yield && saves[1] == 0);
    assert(tick(2, true) == Result::Cancelled && saves[2] == 0);
    assert(tick(2) == Result::Cancelled && rows[2] == 4096);
    abort = false;
    assert(tick(1) == Result::Complete && saves[1] == 1 && rows[0] == 3);
    assert(tick(3) == Result::Yield && tick(3) == Result::Yield && saves[3] == 0);
    assert(tick(3) == Result::Complete && saves[3] == 1);
    Prefill p;
    p.total = 8192;
    assert(p.next_end(false, 2048) == 8192 && p.next_end(true, 0) == 8192);
    assert(p.cache_tag() == 0);
    p.turbo = true;
    auto tag = p.cache_tag();
    p.skip = true;
    assert(tag && p.cache_tag() != tag);
    p.cursor = p.restored = p.total;
    assert(advance(p, true, 2048, [] { return false; }, [](int, int) { assert(false); },
                   [] { assert(false); }) == Result::Complete);
}

int main() {
    boundaries();
    schedule();
    Counters c;
    c.verify(0, 1);
    c.verify(2, 1);
    c.verify(1, 2);
    c.verify(3, -1);
    assert(c.steps == 3 && c.verified == 6 && c.accepted == 2);
    std::puts("W124-A1 planner, resume, cancellation, checkpoint and batch verification PASS");
}
