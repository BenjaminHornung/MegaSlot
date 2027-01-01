#include "graph_any_order.hpp"
#include "nemochonk_w124_decode.hpp"
#include "nemochonk_w125_b_specdepth_kvstash.hpp"
#define W85_BOX64_STANDALONE_CPU_TEST 1
#include "nemochonk_w125_b4_vram_box64.hpp"
#include "settings_registry.hpp"
#include <cassert>
#include <cstdio>
#include <set>

using namespace hf::nemochonk;

int main() {
    std::set<std::string_view> names;
    for (const auto& s : hf::settings::registry()) {
        assert(names.insert(s.name).second);
        const std::string_view name = s.name;
        if (name == "NEFON_B4_COMPACT_PKT_DRIVEN" || name == "NEFON_B4_KV_STASH_MIXED" ||
            name == "NEFON_B4_KV_STASH_ALL_M" || name == "NEFON_B4_VERIFY_KEY_SLIM" ||
            name == "NEFON_B4_GRAPH_CACHE_512") assert(std::string_view(s.default_value) == "0");
    }
    assert(names.count("NEFON_B4_COMPACT_PKT_DRIVEN") && names.count("NEFON_B4_KV_STASH_MIXED") &&
           names.count("NEFON_B4_GRAPH_CACHE_512"));
    const auto sig = hf::any_order::parse_signature("b4_compaction_build_kernel(unsigned char const*, unsigned char*, int, int, hf::nemochonk::w125b::B4PktLayout const*, int const*, int*, int*)");
    assert(names.count("NEFON_B4_KV_STASH_ALL_M") && names.count("NEFON_B4_VERIFY_KEY_SLIM"));
    std::printf("Registry: %zu unique names, no duplicates\n", names.size());
    assert(!sig.opaque && sig.args.size() == 8);

    // Reuse a graph across alternating equal-width hard sets. The next launch must read fresh rows.
    std::set<uint32_t> baked, packet;
    for (unsigned mask = 1; mask < 15; ++mask) {
        w125b::B4PerSlotPlan p{};
        p.valid = p.mixed = true;
        for (int b = 0; b < 4; ++b) {
            p.rows[b] = 3;
            if (mask & (1u << b)) {
                p.depth[b] = w125b::B4SlotDepth::Hard;
                for (int r = 0; r < 3; ++r) p.hard_row_map[p.rows_hard++] = 3*b + r;
            }
        }
        baked.insert(w125b::b4_compaction_graph_key_mask(p));
        packet.insert(w125b::b4_compaction_graph_key_mask(p, true));
        assert(w125b::b4_stash_row(0, p.hard_row_map) == 3 * std::countr_zero(mask));
        assert(w125b::b4_stash_row(0, nullptr) == 0);
    }
    assert(baked.size() == 14 && packet == std::set<uint32_t>({3,6,9}));
    struct Entry { int exec, key, last_use; };
    for (int cap : {128, 512}) {
        std::vector<Entry> cache(cap);
        int misses = 0, destroyed = 0;
        for (int i = 0; i < 512; ++i) {
            int victim = -1;
            auto& e = w124::graph_entry(cache, i % 256, true, [&](int){ ++destroyed; }, &victim);
            if (!e.exec) { ++misses; e.exec = 1; }
            if (cap == 128 && i >= cap) assert(victim == (i-cap) % 256);
            else assert(victim == -1);
            e.last_use = i + 1;
        }
        assert(misses == (cap == 128 ? 512 : 256) && destroyed == (cap == 128 ? 384 : 0));
        std::printf("[SIM] slots=%d misses=%d evictions=%d\n", cap, misses, destroyed);
    }
    assert(!w125::should_keep_active(86, 100) && w125::should_keep_active(85, 100));
    std::printf("PASS settings=%zu duplicates=0 mixed keys=14->3\n", names.size());
}
