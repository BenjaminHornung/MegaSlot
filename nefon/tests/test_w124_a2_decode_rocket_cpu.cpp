#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_w123_b4_reuse_and_grid.hpp"
#include "nemochonk_w124_decode.hpp"
#include <cassert>
#include <cstdio>
#include <memory>

using namespace hf::nemochonk;

int main() {
    using namespace hf::exl3_dot2_m16;
    for (int m = 1; m <= 17; ++m) {
        for (bool enabled : {false, true}) {
            const bool dot = use_hip_dot2_for_m(1, m, enabled);
            assert(dot == (m >= 2 && m <= (enabled ? 16 : 8)));
            assert(!use_hip_dot2_for_m(0, m, enabled));
            for (bool exact : {false, true}) {
                const int cap = select_fast_kernel_mcap(m, dot, exact, enabled);
                assert(dot ? cap >= m : cap == 0);
                for (int nw : {4, 8}) {
                    assert(validate_mcap_bounds(m, cap, nw, 32768));
                    if (dot) assert(verify_epilogue_row_coverage(m, nw));
                }
                if (dot && m > 8) {
                    assert(cap == 16 && !validate_mcap_bounds(m, 8, 8));
                    assert(size_t(m) * 768 * 2 <= kWideSplitKDynamicBytes);
                }
            }
        }
    }
    assert(kWideSplitKDynamicBytes + 512 <= 32768);
    assert(16 * 1024 * 2 > kWideSplitKDynamicBytes);

    struct Entry { int exec, key, last_use; };
    std::array<Entry, w124::mtp_slots> cache{};
    int destroyed = 0;
    auto get = [&](int key, bool enabled = true) -> Entry& {
        return w124::graph_entry(cache, key, enabled, [&](int handle) { destroyed = handle; });
    };
    static_assert(w124::decode_slots == 64 && w124::mtp_slots == 128);
    for (int i = 1; i <= 128; ++i) get(i) = {i, i, i};
    assert(!destroyed && get(1).exec == 1);
    get(1).last_use = 129;
    assert(!get(129).exec && destroyed == 2);
    assert(get(128).exec == 128 && get(1).exec == 1);
    assert(!get(128, false).exec && destroyed == 1);

    using enum w124::VerifyGraph;
    assert(w124::verify_graph(true, true, false) == eager);
    assert(w124::verify_graph(true, true, true) == prefix);
    assert(w124::verify_graph(true, false, true) == full);
    assert(w124::verify_graph(true, false, false) == full);
    assert(w124::verify_graph(false, true, true) == eager);

    w123::B4ActiveLenGridInput grid{true, 54000, 2097152, 2048, 32u << 20, 3};
    assert(w123::b4_active_len_partitions(grid) == 27);
    for (int floor : {96, 128, 999}) {
        grid.pcie_min_ctas = floor;
        grid.idx_is_vram = false;
        assert(w123::b4_active_len_partitions(grid) == std::min(floor, 192));
        grid.idx_is_vram = true;
        assert(w123::b4_active_len_partitions(grid) == 27);
    }
    grid.idx_is_vram = false;
    grid.slot_cap = 65536;
    assert(w123::b4_active_len_partitions(grid) == 32);
    grid.scores_buf_bytes = 16 * 65536;
    assert(w123::b4_active_len_partitions(grid) == 16);
    grid.enabled = false;
    assert(w123::b4_active_len_seq_cap(grid) == grid.slot_cap);

    const auto plan = [](bool reclaim, bool batch_only, int k) {
        return w124::wy_plan(reclaim, batch_only, 4 * k, 8, 32, 24, 128, 64, 3, 16896);
    };
    const auto old = plan(false, true, 2);
    const auto compact = plan(true, true, 2);
    assert(old.bytes() == 32562688 && old.scratch == 957184);
    assert(plan(true, false, 0).bytes() == old.bytes());
    assert(plan(true, true, 0).bytes() == 0);
    assert(!compact.scratch && compact.commit == 14180352 && compact.history == 17301504);
    assert(old.bytes() - compact.bytes() == 1080832);
    std::unique_ptr<unsigned char[]> storage;
    auto allocate = [&](size_t n) {
        storage = std::make_unique<unsigned char[]>(n + 1);
        return storage.get() + 1;
    };
    assert(compact.solo_scratch(allocate) == nullptr && !storage);
    assert(plan(true, true, 0).solo_scratch(allocate) == nullptr && !storage);
    auto* aligned = static_cast<unsigned char*>(old.solo_scratch(allocate));
    assert(aligned && reinterpret_cast<uintptr_t>(aligned) % 256 == 0);
    aligned[956928 - 1] = 1;
    assert(aligned >= storage.get() + 1 && aligned + 956928 <= storage.get() + old.scratch + 1);
    assert(plan(true, true, 1).history == compact.history / 2);
    assert(plan(true, true, 3).bytes() == compact.bytes());
    assert(w124::wy_plan(true, false, 0, 0, 32, 24, 128, 64, 3, 16896).bytes() == 0);
    assert(w124::reserve_fastloop(false, false, false));
    assert(!w124::reserve_fastloop(true, false, true));
    assert(!w124::reserve_fastloop(true, true, false));
    assert(w124::reserve_fastloop(true, true, true));
    std::puts("W124 A2 PASS (B4 K2 WY delta 1080832 bytes)");
}
