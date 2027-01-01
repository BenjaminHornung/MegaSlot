#include "graph_any_order.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w125_b_specdepth_kvstash.hpp"
#include "nemochonk_w126_a_router_m16_mtp.hpp"
#include <cassert>
#include <cstdio>
#include <set>

using namespace hf::nemochonk;

int main() {
    for (int m = 1; m <= 16; ++m) {
        assert(w125b::b4_stash_all_m_shape(m, 16));
        assert(w125b::b4_stash_all_m_shape(m, 32));
    }
    assert(!w125b::b4_stash_all_m_shape(0, 16));
    assert(!w125b::b4_stash_all_m_shape(17, 16));
    assert(!w125b::b4_stash_all_m_shape(1, 0));

    std::set<uint64_t> layouts;
    for (int mask = 0; mask < 16; ++mask) {
        int32_t phys[16]{}, lens[16]{}, last[16]{};
        uint64_t perm = 0;
        int m = 0;
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < 3 + ((mask >> b) & 1); ++k, ++m) {
                phys[m] = b * 65536;
                lens[m] = 52000 + k;
                last[m] = lens[m] - 1;
                perm |= uint64_t(12 + b) << (4 * m);
            }
        }
        w111::B4SlabIdxRun runs[16]{};
        assert(w111::plan_b4_slab_indexer_runs(phys, lens, last, m, 8, runs, 16) == 4);
        assert(runs[1].start == 3 + (mask & 1));
        assert(runs[1].count == 3 + ((mask >> 1) & 1));
        assert(layouts.insert(perm).second);
        assert(w126a::prefix_key_covers_dk(true, 0, perm, m, 4));
        assert(!w126a::prefix_key_covers_dk(false, 0, perm, m, 4));
        assert(!w126a::prefix_key_covers_dk(true, 1, perm, m, 4));
        assert(!w126a::prefix_key_covers_dk(true, 0, perm & ~0x3333333333333333ULL, m, 4));
        assert(!w126a::prefix_key_covers_dk(true, 0, 0, m, 4));
    }
    const auto sig = hf::any_order::parse_signature(
        "nemochonk_remap_mtp_dig_topk_batch_kernel(int const*, int const*, int*, int*, int, int, int, int, int const*, bool, int, int, int const*)");
    assert(!sig.opaque && sig.args.size() == 13);
    assert(sig.args[0] == hf::any_order::Arg::Read && sig.args[2] == hf::any_order::Arg::Write);
    std::puts("PASS all M, 16 adaptive slab layouts, prefix guards, DIG signature");
}
