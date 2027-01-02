#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <random>
#include <set>

using namespace hf::nemochonk;
using Draft = NemoChonkEngine::BatchMtpDraftResult;

static void lookup() {
    const std::string call = R"({"name":"edit","arguments":{"path":"src/server/verify.cpp","old":"return slot.id;","new":"return slot.id + 1;"}})";
    const std::string turn = "user: patch verify\nassistant: " + call +
                             "\ntool: conflict\nuser: retry\nassistant: ";
    std::vector<int64_t> prompt(100000, 7);
    prompt.insert(prompt.end(), turn.begin(), turn.end());
    b4_splice::History history(prompt, 512);
    assert(history.ids.size() == 16384);
    assert(history.index.memory_bytes() + history.ids.capacity() * sizeof(int64_t) < 2 * 1024 * 1024);
    int64_t out[4]{};
    int hits = 0, correct = 0;
    for (size_t i = 0; i < call.size(); ++i) {
        int k = history.lookup(4, -1, -1, -1, [](auto) { return false; }, out);
        if (k) {
            ++hits;
            if (out[0] == call[i]) ++correct;
            if (i == 0) assert(k == 4 && std::equal(out, out + 4, call.begin()));
        }
        history.append(call[i]);
    }
    std::printf("repeated JSON bytes=%zu hits=%d correct_first=%d\n", call.size(), hits, correct);
    assert(correct * 10 > int(call.size()) * 8);
    for (int stop : {11, 12, 13, 14}) {
        b4_splice::History h({4,5,6,7,8,9,stop,10,4,5,6,7}, 20);
        auto barrier = [](int64_t t) { return t == 14; };
        assert(h.lookup(4, 11, 12, 13, barrier, out) == 2 && out[0] == 8 && out[1] == 9);
        h.append(8);
        assert(h.lookup(4, 11, 12, 13, barrier, out) == 0);
    }
}

static void budgets() {
    b4_studio_turbo::B4SlotStepInput in[4]{};
    for (int b = 0; b < 4; ++b) {
        in[b].slot_id = b;
        in[b].bmtp_live = true;
        in[b].max_new_rem = 10;
    }
    in[0].think_rem = 3;
    in[1].max_new_rem = 2;
    in[2].has_forced_toks = true;
    in[3].slot_cap = 6;
    const auto plan = b4_studio_turbo::choose_b4_batch_step_mode(in, 4, 4, true);
    assert(plan.slot_max_k[0] == 2 && plan.slot_max_k[1] == 1 &&
           plan.slot_max_k[2] == 0 && plan.slot_max_k[3] == 4);
    for (int B = 2; B <= 4; ++B) {
        for (int cap = 2 * B; cap <= 12; ++cap) {
            b4_splice::Round r;
            for (int b = 0; b < B; ++b) r.suffix.draft_k[b] = 4;
            auto d = r.select(B, cap, false, [] { assert(false); return Draft{}; });
            int total = 0;
            for (int b = 0; b < B; ++b) {
                assert(d.draft_k[b] >= 2 && d.draft_k[b] <= 4);
                total += d.draft_k[b];
            }
            assert(r.skip && total == std::min(cap, 4 * B) && total + B <= 16);
        }
    }
    Draft base{};
    base.draft_k[0] = 2;
    base.draft_k[1] = 1;
    base.draft_ids[1][0] = 123;
    for (bool keep : {false, true}) {
        b4_splice::Round r;
        r.suffix.draft_k[0] = 4;
        r.suffix.draft_ids[0][0] = 99;
        int calls = 0;
        auto d = r.select(2, 4, keep, [&] { ++calls; return base; });
        assert(!r.skip && calls == 1 && d.draft_k[0] == (keep ? 2 : 3));
        assert(d.draft_ids[0][0] == 99 && d.draft_k[1] == 1 && d.draft_ids[1][0] == 123);
    }
    b4_splice::Round off;
    auto legacy = off.select(2, 4, false, [&] { return base; });
    assert(!off.skip && legacy.draft_k[0] == 2 && legacy.draft_ids[1][0] == 123);
}

// Couple by absolute token index so regrouping rounds cannot change the random tape.
static std::vector<int64_t> simulate(unsigned seed, bool splice) {
    std::mt19937 rng(seed);
    std::vector<int64_t> out;
    b4_splice::History h({4,5,6,7,4,5,6,7}, 512);
    int accepted = 0, rejected = 0;
    while (out.size() < 512) {
        int64_t ids[4]{};
        const int dk = splice ? h.lookup(4, -1, -1, -1, [](auto){ return false; }, ids) : 0;
        int64_t prev = out.empty() ? 7 : out.back();
        for (int j = 0; j <= dk && out.size() < 512; ++j) {
            const int64_t y = 4 + (prev + 1 + (rng() % 7 == 0)) % 4;
            out.push_back(y);
            h.append(y);
            if (j == dk) break;
            if (y != ids[j]) { ++rejected; break; }
            ++accepted;
            prev = ids[j];
        }
    }
    assert(!splice || (accepted > 0 && rejected > 0));
    return out;
}

int main() {
    std::set<std::string> names;
    for (const auto& spec : hf::settings::registry()) {
        assert(names.insert(spec.name).second);
        if (std::string_view(spec.name) == "NEFON_B4_SPECSPLICE_K4")
            assert(std::string_view(spec.default_value) == "0");
    }
    assert(names.count("NEFON_B4_SPECSPLICE_K4"));
    std::printf("registry=%zu unique\n", names.size());
    lookup();
    budgets();
    for (unsigned seed = 0; seed < 64; ++seed)
        assert(simulate(seed, true) == simulate(seed, false));
}
