#include "nemochonk_w142_a_elastic12_draft.hpp"
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include <string_view>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w142a;

static void check(int B, const SlotSignals* slots, int rows, int cap, unsigned seed) {
    const auto p = allocate_elastic12(B, slots, rows, cap);
    assert(p.ok && p.rows <= std::min(rows, 12));
    struct Ctrl {
        int32_t want_k[4]{}, n_emit[4]{};
    } ctrl;
    w135c::SpliceOverride sp{};
    sp.B = B;
    sp.budget = std::min(rows, 12) - B;
    int total = B, extra = 0, max_k = 0;
    for (int b = 0; b < B; ++b) {
        const int k = p.k[b];
        assert(k >= 0 && k <= std::min({4, cap, slots[b].cap}));
        if (k == 4) assert(slots[b].splice >= 4 || slots[b].trie >= 4);
        total += k;
        extra += std::max(0, k - 2);
        max_k = std::max(max_k, k);
        ctrl.want_k[b] = k;
        sp.suffix_k[b] = std::min(k, slots[b].splice);
    }
    assert(total == p.rows && extra == p.redistributed);
    w134c::EligibilityInput in{};
    in.flag_enabled = in.graph_draft_path = in.has_draft_ctrl = in.ragged_want_k = true;
    in.B = B;
    in.want_k = ctrl.want_k;
    in.chain_k = max_k;
    in.batch_mtp_max_k = 4;
    in.max_spec_m = in.max_chunk = 12;
    in.drafts_cap_applies = true;
    in.drafts_cap = sp.budget;
    const auto d = w134c::evaluate_eligibility(in);
    assert(d.eligible && d.M == total);
    for (bool keep : {false, true}) {
        sp.keep_shape = keep;
        int chain = 0;
        for (int b = 0; b < B; ++b)
            chain = std::max(chain, mtp_steps(p.k[b], sp.suffix_k[b], keep));
        for (int b = 0; b < B; ++b)
            ctrl.n_emit[b] = std::min({p.k[b], chain, int((seed >> (3 * b)) & 7)});
        int32_t merged[4]{};
        w135c::resolve_splice_merge(ctrl, sp, merged);
        for (int b = 0; b < B; ++b) {
            assert(merged[b] == w135c::resolve_splice_merge_slot(ctrl, sp, b));
            const int expected = keep ? std::min(sp.suffix_k[b], ctrl.n_emit[b]) : sp.suffix_k[b];
            assert(merged[b] == (expected >= 2 && (!keep || expected == ctrl.n_emit[b]) ? expected : 0));
            if (!merged[b]) {
                const auto pick = w135c::decide_trie_fusion(true, slots[b].trie, 0.1f, ctrl.n_emit[b], 0.75f);
                assert(pick.trie_use == std::min(slots[b].trie, ctrl.n_emit[b]));
            }
        }
    }
}

int main() {
    SlotSignals s[4]{};
    assert(!allocate_elastic12(0, s).ok && !allocate_elastic12(5, s).ok);
    assert(!allocate_elastic12(4, nullptr).ok && !allocate_elastic12(4, s, 3).ok);
    for (auto& x : s) x = {4, 0, 0, 0.9f, 0.95f};
    for (int k : allocate_elastic12(4, s).k) assert(k == 2);
    s[0].trie = 4;
    s[1].splice = 4;
    s[3].cap = 0;
    auto p = allocate_elastic12(4, s);
    assert(p.k[0] == 2 && p.k[1] == 4 && p.k[2] == 2 && p.k[3] == 0);
    assert(mtp_steps(4, 4, false) == 2 && mtp_steps(4, 4, true) == 4);
    assert(mtp_steps(4, 0, false) == 4);
    s[1].splice = 0;
    assert(allocate_elastic12(4, s).k[0] == 4);
    s[0].trie = 0;
    s[3].cap = 4;
    s[3].probability = 0.1f;
    p = allocate_elastic12(4, s);
    assert(p.k[0] == 3 && p.k[3] == 1 && p.rows == 12);

    unsigned cases = 0;
    for (int B = 1, count = 24; B <= 4; ++B, count *= 24) {
        for (int i = 0; i < count; ++i) {
            int code = i;
            for (int b = 0; b < B; ++b, code /= 24) {
                const int v = code % 24;
                constexpr float confidence[] = {0.1f, 0.6f, 0.95f};
                s[b] = {v & 1 ? 0 : 4, v & 2 ? 4 : 0, v & 4 ? 4 : 0, confidence[v / 8], 0.9f};
            }
            check(B, s, 12, 4, cases++);
        }
    }
    std::mt19937 rng(142);
    for (int i = 0; i < 100000; ++i) {
        const int B = 1 + rng() % 4;
        for (auto& x : s)
            x = {int(rng() % 5), int(rng() % 5), int(rng() % 5), (rng() % 101) / 100.f, (rng() % 101) / 100.f};
        check(B, s, B + rng() % 17, rng() % 6, rng());
    }
    std::set<std::string_view> names;
    for (const auto& spec : hf::settings::registry()) {
        assert(names.insert(spec.name).second);
        if (std::string_view(spec.name) == "NEFON_B4_ELASTIC12_DRAFT") {
            assert(spec.type == hf::settings::Type::Bool && std::string_view(spec.default_value) == "0");
        }
    }
    assert(names.contains("NEFON_B4_ELASTIC12_DRAFT"));
    std::printf("PASS %u exhaustive + 100000 random, %zu unique settings\n", cases, names.size());
}
