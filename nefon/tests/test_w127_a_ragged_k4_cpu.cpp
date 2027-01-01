#include "nemochonk_w126_a_router_m16_mtp.hpp"
#include "nemochonk_w127_a_ragged_k4.hpp"
#include "nemochonk_batch_mtp_slots.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cstdio>
#include <map>
#include <string>

using namespace hf::nemochonk::w127a;

static Plan plan(const Slot* s, int B = 4, int m = 16, int drafts = 12) {
    return allocate_ragged_slot_k(B, s, m, drafts, .88f, .78f, .35f);
}

int main() {
    std::map<std::string, std::string> settings;
    for (const auto& spec : hf::settings::registry())
        assert(settings.emplace(spec.name, spec.default_value).second);
    assert(settings.at("NEFON_B4_MTP_RAGGED_K4") == "0");
    assert(settings.at("NEFON_B4_MTP_RAGGED_K4_PROB_HI") == "0.88");
    assert(settings.at("NEFON_B4_MTP_RAGGED_K4_PROB_MID") == "0.78");
    assert(settings.at("NEFON_B4_MTP_RAGGED_K4_PROB_LO") == "0.35");
    for (int B = 2; B <= 4; ++B) {
        hf::nemochonk::w126a::M16InvariantInput in{};
        in.batch_mtp_max_k = 4;
        in.batch_mtp_max_spec_m = B * (1 + storage_k(B));
        in.max_chunk = in.verify_buf_rows = 16;
        in.num_gdp_layers = 1;
        in.gdp_delta_max_drafts = B * storage_k(B);
        in.wide_splitk_dynamic_bytes = 24576;
        assert(hf::nemochonk::w126a::validate_m16_invariants(in).ok);
        --in.gdp_delta_max_drafts;
        assert(!hf::nemochonk::w126a::validate_m16_invariants(in).ok);
    }

    Slot code{true, .88f, .85f, 4, 4};
    Slot mid{true, .78f, .72f, 4, 4};
    Slot think{true, .34f, .95f, 4, 4};
    Slot cold{false, .99f, .95f, 4, 4};
    Slot s[]{code, code, mid, think};
    auto p = plan(s);
    assert(p.ok && p.k[0] == 4 && p.k[1] == 4 && p.k[2] == 3 && p.k[3] == 1 && !p.trims);
    s[2] = s[3] = cold;
    s[2].prob_valid = true;
    s[2].last_draft_prob = .35f;
    p = plan(s);
    assert(p.k[0] == 4 && p.k[1] == 4 && p.k[2] == 2 && p.k[3] == 2);
    s[2] = s[3] = code;
    p = plan(s);
    assert(p.trims == 4 && p.k[0] == 1 && p.k[1] == 3 && p.k[2] == 4 && p.k[3] == 4);
    s[0].last_draft_prob = .99f;
    assert(plan(s, 3, 14).k[1] == 3 && plan(s, 3, 16, 11).k[1] == 3);
    assert(!plan(s, 4, 7).ok);
    for (int B = 1; B <= 3; ++B) assert(plan(s, B).k[B - 1] == 4);

    History h;
    assert(h.ema < .72f);
    for (int i = 0; i < 3; ++i) h.observe(2, 2);
    assert(h.observations == 3 && h.ema >= .85f);
    code.previous_request = 2;
    auto first = plan(&code, 1);
    assert(first.k[0] == 2);
    code.previous_request = first.request[0];
    assert(plan(&code, 1).k[0] == 4);
    code.ema_accept_rate = .849f;
    assert(plan(&code, 1).k[0] == 3);
    code.ema_accept_rate = .719f;
    assert(plan(&code, 1).k[0] == 2);
    code.last_draft_prob = NAN;
    assert(plan(&code, 1).k[0] == 2);
    mid.previous_request = 2;
    for (int i = 0; i < 20; ++i) {
        mid.last_draft_prob = i % 2 ? .77f : .79f;
        const auto step = plan(&mid, 1);
        assert(step.k[0] == 2);
        mid.previous_request = step.request[0];
    }

    // Enumerate caps, including inactive slots, with all four slots confident.
    for (int B = 1; B <= 4; ++B) {
        for (int shape = 0; shape < 625; ++shape) {
            int n = shape;
            for (auto& slot : s) { slot.cap = n % 5; n /= 5; }
            p = plan(s, B);
            assert(p.ok);
            int total = 0;
            for (int b = 0; b < B; ++b) {
                assert(p.k[b] >= (s[b].cap > 0) && p.k[b] <= s[b].cap);
                total += p.k[b];
            }
            assert(total <= 12 && B + total <= 16);
        }
    }
    for (int n = 0; n < 390625; ++n) {
        uint32_t key = 0;
        int x = n;
        for (int b = 0; b < 8; ++b) { key |= pack_slot_k(b, x % 5, true); x /= 5; }
        x = n;
        for (int b = 0; b < 8; ++b) { assert(int((key >> (3*b)) & 7) == x % 5); x /= 5; }
    }
    assert(pack_slot_k(3, 3, false) == 192);

    using Manager = hf::nemochonk::batch_mtp_iso::BatchMtpSlotStateManager;
    Manager manager;
    manager.configure({4, 4, 2048, 2048, 1024, 512, 16, true, true, true});
    assert(manager.validate_config());
    int32_t ids[]{3, 0, 1, 2}, dk[]{4, 4, 3, 1}, pos[]{510, 511, 512, 513};
    Manager::VerifyPlan v;
    assert(manager.plan_verify_step(ids, dk, pos, pos, 0, 4, v));
    assert(v.total_m == 16 && v.total_drafts == 12 && v.all_mtp_fit);
    int delta = 0;
    for (int r = 0; r < 16; ++r) {
        assert(v.draft_delta_idx[r] == (v.row_k_idx[r] ? delta++ : -1));
        assert(v.mtp_write_pos[r] / 512 == v.row_slot_ids[r]);
    }
    assert(delta == 12 && v.mtp_write_pos[2] == 3 * 512 + 16);
    Manager::CommitResult result;
    int32_t accepted[]{4, 0, 2, 1};
    assert(manager.commit_verify_step(ids, dk, accepted, nullptr, nullptr, nullptr, 4, result));
    assert(result.advanced[0] == 5 && result.gdp_commit_deltas[0] == 4 && result.advanced[1] == 1);
    dk[3] = 2;
    assert(!manager.plan_verify_step(ids, dk, pos, pos, 0, 4, v));
    std::printf("W127A PASS, %zu unique settings, 390625 graph keys, DIG wrap and commit\n", settings.size());
}
