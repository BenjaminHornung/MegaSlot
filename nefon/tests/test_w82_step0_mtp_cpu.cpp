#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "nemochonk_ingraph_step0.hpp"
#include "nemochonk_kernels.cuh"

using namespace hf::nemochonk::ingraph_step0;

namespace {

EligibilityInput make_valid_input() {
    EligibilityInput in{};
    in.enabled = true;
    in.v_mtp_spec = true;
    in.has_ingraph_commit = true;
    in.v4_active = false;
    in.skip_p1_commit_for_macro = false;
    in.M = 4; // K = 3
    in.dfly21_active = false;
    in.nanospec_valid = false;
    in.mtp_window_tokens = 0;
    in.tok_emb_wide = false;
    in.has_dev_emb = true;
    in.has_turbo_v3_ctrl = true;
    in.mtp_moe_graph_ok = true;
    in.sampled_dice_ok = true;
    in.past_len = 128;
    in.max_seq_len = 4096;
    in.regime_at_min_acc = 0x10;
    in.regime_at_max_acc = 0x10;
    in.edm_active = false;
    in.audit_enabled = false;
    in.dig_active = false;
    in.has_mtp_idx_pos = false;
    in.aql_bridge_ok = true;
    return in;
}

struct MockDraftPair {
    int32_t tok;
    float   prob;
};

struct MockDraftOutcome {
    std::vector<int64_t> ids;
    int gpu_steps_run = 0;
    float last_d0_prob = 0.0f;
    int32_t last_d0_tok = -1;
};

MockDraftOutcome simulate_draft(
    bool use_ingraph_step0,
    int k_steps,
    const MockDraftPair* step_pairs,
    bool bellman_mode,
    float spec_min,
    float spec_chain1,
    float spec_chain2,
    bool spec_always_d0,
    const ConsumeKey& latched,
    const ConsumeKey& cur)
{
    MockDraftOutcome out{};
    float cum_prob = 1.0f;
    int d0_start = 0;

    auto process_pair = [&](int d, const MockDraftPair& p) -> int {
        if (d == 0) {
            out.last_d0_tok = p.tok;
            out.last_d0_prob = p.prob;
        }
        int32_t n_emit = static_cast<int32_t>(out.ids.size());
        const int rc = hf::nemochonk::turbo_v3_gate_step_decision(
            d, k_steps, p.prob, cum_prob, n_emit,
            bellman_mode, spec_min, spec_chain1, spec_chain2,
            0.23f, 0.46f, spec_always_d0);
        if (n_emit > static_cast<int32_t>(out.ids.size())) {
            out.ids.push_back(static_cast<int64_t>(p.tok));
        }
        return rc;
    };

    if (use_ingraph_step0 && can_consume(latched, cur, k_steps)) {
        const int rc0 = process_pair(0, step_pairs[0]);
        if (rc0 < 0) {
            out.ids.clear();
            return out;
        }
        if (rc0 == 0 || k_steps <= 1) {
            return out;
        }
        d0_start = 1;
    }

    for (int d = d0_start; d < k_steps; ++d) {
        ++out.gpu_steps_run;
        const int rc = process_pair(d, step_pairs[d]);
        if (rc < 0) {
            out.ids.clear();
            return out;
        }
        if (rc == 0) break;
    }
    return out;
}

void test_default_off_and_eligibility() {
    auto ok = make_valid_input();
    assert(eligible(ok));

    // Default-OFF must fail closed unconditionally.
    auto off = ok;
    off.enabled = false;
    assert(!eligible(off));

    // K <= 1 (M <= 2) must fall back cleanly.
    for (int m : {0, 1, 2}) {
        auto x = ok;
        x.M = m;
        assert(!eligible(x));
    }

    // V4 / macro / rollback / non-graph / boundary conditions.
    { auto x = ok; x.v_mtp_spec = false; assert(!eligible(x)); }
    { auto x = ok; x.has_ingraph_commit = false; assert(!eligible(x)); }
    { auto x = ok; x.v4_active = true; assert(!eligible(x)); }
    { auto x = ok; x.skip_p1_commit_for_macro = true; assert(!eligible(x)); }
    { auto x = ok; x.dfly21_active = true; assert(!eligible(x)); }
    { auto x = ok; x.nanospec_valid = true; assert(!eligible(x)); }
    { auto x = ok; x.mtp_window_tokens = 256; assert(!eligible(x)); }
    { auto x = ok; x.tok_emb_wide = true; assert(!eligible(x)); }
    { auto x = ok; x.has_dev_emb = false; assert(!eligible(x)); }
    { auto x = ok; x.has_turbo_v3_ctrl = false; assert(!eligible(x)); }
    { auto x = ok; x.mtp_moe_graph_ok = false; assert(!eligible(x)); }
    { auto x = ok; x.sampled_dice_ok = false; assert(!eligible(x)); }
    { auto x = ok; x.edm_active = true; assert(!eligible(x)); }
    { auto x = ok; x.audit_enabled = true; assert(!eligible(x)); }
    { auto x = ok; x.aql_bridge_ok = false; assert(!eligible(x)); }
    { auto x = ok; x.dice_coupled_seed_active = true; assert(!eligible(x)); }
    { auto x = ok; x.dsa_str_active = true; assert(!eligible(x)); }

    // Max-seq boundary: past_len + K must be strictly < max_seq_len.
    { auto x = ok; x.past_len = 4093; x.M = 4; assert(!eligible(x)); }
    { auto x = ok; x.past_len = 4092; x.M = 4; assert(eligible(x)); }
    { auto x = ok; x.past_len = -1; assert(!eligible(x)); }

    // Regime boundary crossing between n_acc=0 and n_acc=K must fall back cleanly.
    { auto x = ok; x.regime_at_max_acc = 0x12; assert(!eligible(x)); }
    { auto x = ok; x.regime_at_min_acc = -1; assert(!eligible(x)); }

    // DIG-MTP requires d_mtp_idx_pos_.
    { auto x = ok; x.dig_active = true; x.has_mtp_idx_pos = false; assert(!eligible(x)); }
    { auto x = ok; x.dig_active = true; x.has_mtp_idx_pos = true; assert(eligible(x)); }

    std::printf("[PASS] test_default_off_and_eligibility\n");
}

void test_prepare_and_latch() {
    constexpr int32_t V = 147456;
    constexpr int32_t MAX_SEQ = 256;
    const int32_t toks[4] = {10, 20, 30, 40};
    const int32_t argmax[4] = {20, 30, 999, 50}; // n_acc = 2, next_tok = 999

    // Greedy non-WY path.
    auto p = prepare_step0_host(argmax, nullptr, toks, nullptr, 100, 3, V, MAX_SEQ);
    assert(p.stop_flag == 0 && p.sentinel == kStep0Sentinel);
    assert(p.n_acc == 2 && p.tok_in == 999 && p.kv_pos == 102);

    LatchCheckInput lc{};
    lc.last_verify_ingraph_step0 = true;
    lc.ctrl_tok_in = p.tok_in;
    lc.ctrl_kv_pos = p.kv_pos;
    lc.ctrl_stop_flag = p.stop_flag;
    lc.ctrl_n_acc = p.n_acc;
    lc.ctrl_sentinel = p.sentinel;
    lc.expected_n_acc = 2;
    lc.expected_next_tok = 999;
    lc.expected_kv_pos = 102;
    lc.vocab_size = V;
    assert(can_latch(lc));

    // Reject mismatch on any rollback/stale field.
    { auto b = lc; b.last_verify_ingraph_step0 = false; assert(!can_latch(b)); }
    { auto b = lc; b.ctrl_sentinel = 0; assert(!can_latch(b)); }
    { auto b = lc; b.ctrl_stop_flag = 1; assert(!can_latch(b)); }
    { auto b = lc; b.expected_n_acc = 1; assert(!can_latch(b)); }
    { auto b = lc; b.expected_kv_pos = 101; assert(!can_latch(b)); }
    { auto b = lc; b.expected_next_tok = 1000; assert(!can_latch(b)); }

    // WY sampled path with out-of-range token clamping.
    const int32_t wy_acc = 4; // n_acc = 3
    const int32_t samp[4] = {1, 2, 3, V + 7};
    auto ps = prepare_step0_host(argmax, samp, toks, &wy_acc, 50, 3, V, MAX_SEQ);
    assert(ps.stop_flag == 0 && ps.n_acc == 3 && ps.tok_in == 0 && ps.kv_pos == 53);

    // Negative token clamping.
    const int32_t samp_neg[4] = {-5, 2, 3, 4};
    const int32_t wy_acc0 = 1;
    auto pn = prepare_step0_host(argmax, samp_neg, toks, &wy_acc0, 50, 3, V, MAX_SEQ);
    assert(pn.stop_flag == 0 && pn.n_acc == 0 && pn.tok_in == 0 && pn.kv_pos == 50);

    // End-of-sequence OOB guard.
    auto pe = prepare_step0_host(argmax, nullptr, toks, nullptr, MAX_SEQ - 2, 3, V, MAX_SEQ);
    assert(pe.stop_flag == 1 && pe.sentinel == 0 && pe.kv_pos == -1);

    std::printf("[PASS] test_prepare_and_latch\n");
}

void test_consume_keys_and_parity() {
    ConsumeKey latched{};
    latched.enabled = true;
    latched.valid = true;
    latched.tok_in = 999;
    latched.kv_pos = 102;
    latched.lora_variant = 0;
    latched.use_sl = false;
    latched.sl_refreshes = 2;
    latched.dice_16k = true;
    latched.dice_temp = 0.6f;
    latched.dice_min_p = 0.05f;
    latched.dice_dh16_fix = true;
    latched.dice_seed = 0x123456789ABCDEF0ULL;
    latched.mask_reserved = true;
    latched.banned_tok = 42;
    latched.banned_tok2 = -1;

    ConsumeKey cur = latched;
    assert(can_consume(latched, cur, 3));
    assert(!can_consume(latched, cur, 0));

    // Default-OFF is always a no-op.
    { auto c = cur; c.enabled = false; assert(!can_consume(latched, c, 3)); }
    // Every key mismatch must fail closed.
    { auto c = cur; c.tok_in = 998; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.kv_pos = 103; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.lora_variant = 1; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.use_sl = true; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.sl_refreshes = 3; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.dice_16k = false; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.dice_temp = 0.7f; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.dice_min_p = 0.10f; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.dice_dh16_fix = false; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.dice_seed ^= 1ULL; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.mask_reserved = false; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.banned_tok = 43; assert(!can_consume(latched, c, 3)); }
    { auto c = cur; c.banned_tok2 = 99; assert(!can_consume(latched, c, 3)); }

    // Exact bit-for-bit Step-0 + full K=3 parity across multiple gate profiles.
    const MockDraftPair chains[4][3] = {
        {{101, 0.94f}, {202, 0.89f}, {303, 0.82f}}, // full K=3 continue
        {{101, 0.55f}, {202, 0.91f}, {303, 0.88f}}, // stop after d=0 (below spec_chain1=0.85)
        {{101, 0.12f}, {202, 0.95f}, {303, 0.95f}}, // abort at d=0 (below spec_min=0.30)
        {{101, 0.91f}, {202, 0.45f}, {303, 0.90f}}, // stop at d=1 (below spec_chain2=0.70)
    };
    const int expected_steps_on[4] = {2, 0, 0, 1};
    for (int ci = 0; ci < 4; ++ci) {
        const auto base = simulate_draft(false, 3, chains[ci], false, 0.30f, 0.85f, 0.70f, false, latched, cur);
        const auto opt  = simulate_draft(true,  3, chains[ci], false, 0.30f, 0.85f, 0.70f, false, latched, cur);
        assert(base.ids == opt.ids);
        assert(base.last_d0_tok == opt.last_d0_tok);
        assert(std::memcmp(&base.last_d0_prob, &opt.last_d0_prob, sizeof(float)) == 0);
        assert(opt.gpu_steps_run == expected_steps_on[ci]);
        assert(opt.gpu_steps_run <= base.gpu_steps_run);
    }

    // k_steps = 1 must execute 0 GPU draft steps.
    {
        const auto base = simulate_draft(false, 1, chains[0], false, 0.30f, 0.85f, 0.70f, false, latched, cur);
        const auto opt  = simulate_draft(true,  1, chains[0], false, 0.30f, 0.85f, 0.70f, false, latched, cur);
        assert(base.ids == opt.ids && opt.ids.size() == 1 && opt.gpu_steps_run == 0);
    }

    // Bellman gate parity.
    for (int ci = 0; ci < 4; ++ci) {
        const auto base = simulate_draft(false, 3, chains[ci], true, 0.30f, 0.85f, 0.70f, false, latched, cur);
        const auto opt  = simulate_draft(true,  3, chains[ci], true, 0.30f, 0.85f, 0.70f, false, latched, cur);
        assert(base.ids == opt.ids);
        assert(std::memcmp(&base.last_d0_prob, &opt.last_d0_prob, sizeof(float)) == 0);
    }

    std::printf("[PASS] test_consume_keys_and_parity\n");
}

} // namespace

int main() {
    test_default_off_and_eligibility();
    test_prepare_and_latch();
    test_consume_keys_and_parity();
    std::printf("ALL test_w82_step0_mtp_cpu CHECKS PASSED (0 failures)\n");
    return 0;
}
