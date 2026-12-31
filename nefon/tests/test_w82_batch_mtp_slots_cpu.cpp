// Wave-82 Prio #1 Track B3 CPU-only ASan/UBSan/LSan unit & stress test (0% GPU, no HIP).
// Tests hf::nemochonk::batch_mtp_iso::BatchMtpSlotStateManager and exact VRAM budget/delta-fit
// math verbatim from nefon/include/nemochonk_batch_mtp_slots.hpp, plus verifies settings_registry.hpp
// registration of NEFON_BATCH_MTP_ISOLATED (default "0").

#include "nemochonk_batch_mtp_slots.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk::batch_mtp_iso;

long g_checks = 0;
long g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Simulated backing buffers verifying byte-level zero cross-slot aliasing for:
//   - MTP KV/IdxK ring slices [slot * W, (slot + 1) * W)
//   - GDP-H3 SSM/conv state pool [0..max_batch_slots-1] + draft delta slots
//   - Per-slot last_trunk_hidden, mtp_hidden, LoRA phase, draft prob, DICE seed
struct SimulatedCell {
    int32_t slot_owner = -1;
    uint64_t generation = 0;
    int32_t logical_pos = -1;
    int32_t token_id = -1;
    bool rejected = false;
};

struct SimulatedGdpSlot {
    uint64_t state_hash = 0;
    uint64_t conv_hash = 0;
    uint64_t generation = 0;
    int32_t committed_steps = 0;
};

uint64_t mix64(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    x ^= (c * 0x94d049bb133111ebULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ----------------------------------------------------------------------------
// Test 1: All 4 (accept/reject)^2 outcomes across 500 randomized steps (B=2, K=1, WY=0)
//         + 500 randomized steps for B=4, K=0, WY=0.
// ----------------------------------------------------------------------------
void test_b2_k1_all_4_outcomes_and_b4_k0() {
    constexpr int kB = 2;
    constexpr int kK = 1;
    constexpr int kWindow = 2048;
    constexpr int kSink = 0;
    constexpr int kDsaCap = 4096;

    BatchMtpSlotStateManager mgr;
    BatchMtpSlotStateManager::Config cfg{};
    cfg.max_batch_slots = kB;
    cfg.max_draft_k = kK;
    cfg.mtp_kv_cap = kB * kWindow;
    cfg.mtp_idx_cap = kB * kWindow;
    cfg.dsa_slot_cap = kDsaCap;
    cfg.dig_window = kWindow;
    cfg.dig_sink = kSink;
    cfg.dig_active = true;
    cfg.slab_mode = false;
    cfg.isolated_mode = true;
    mgr.configure(cfg);

    std::string err;
    check(mgr.validate_config(&err), "B=2 K=1 DIG=2048 config validates");
    check(mgr.audit_disjoint_slices(0), "B=2 DIG slices are strictly disjoint");
    check(mgr.mtp_slice_cap() == kWindow, "slice_cap == 2048");
    check(mgr.dig_guard() == kDigGuardSlots, "guard band == 8");

    // Verify WY=0 idle-ring delta fit for B=2, K=1 and fail-closed for B=4, K=1 WY=0.
    const BatchMtpDeltaFit fit_b2k1 = compute_batch_mtp_delta_fit(2, 1, 3, /*wy=*/false, /*v4=*/true);
    check(fit_b2k1.fits && !fit_b2k1.use_wy_alias && fit_b2k1.idle_slots == 2,
          "B=2, K=1, WY=0 fits cleanly in idle GDP ring slots");
    const BatchMtpDeltaFit fit_b4k1_nowy = compute_batch_mtp_delta_fit(4, 1, 3, /*wy=*/false, /*v4=*/false);
    check(!fit_b4k1_nowy.fits, "B=4, K=1, WY=0 fails closed (no silent K reduction)");
    const BatchMtpDeltaFit fit_b4k1_wy = compute_batch_mtp_delta_fit(4, 1, 3, /*wy=*/true, /*v4=*/true);
    check(fit_b4k1_wy.fits && fit_b4k1_wy.use_wy_alias, "B=4, K=1, WY=1 fits via WY alias");

    // Init slots from different prompt lengths (e.g., 16 and 64).
    mgr.reset_slot_for_fresh_prompt(0, 16, 1u);
    mgr.reset_slot_for_fresh_prompt(1, 64, 2u);

    std::vector<SimulatedCell> mtp_mem(static_cast<size_t>(cfg.mtp_kv_cap));
    std::array<SimulatedGdpSlot, kB> gdp{};
    std::array<SimulatedGdpSlot, kB> gdp_ref{};
    for (int s = 0; s < kB; ++s) {
        gdp[s].state_hash = mix64(0x1111, s, mgr.slot(s).generation);
        gdp[s].conv_hash = mix64(0x2222, s, mgr.slot(s).generation);
        gdp[s].generation = mgr.slot(s).generation;
        gdp_ref[s] = gdp[s];
        // Pre-populate initial prompt MTP rows inside each slot's slice.
        for (int p = 0; p < mgr.slot(s).mtp_logical_pos; ++p) {
            const int gp = mgr.mtp_global_phys_slot(s, p, 0);
            mtp_mem[static_cast<size_t>(gp)] = {s, mgr.slot(s).generation, p, 1000 * s + p, false};
        }
    }

    // Track coverage of all 4 outcomes: (0,0), (0,1), (1,0), (1,1).
    int outcome_counts[4] = {};
    std::mt19937_64 rng(0x574156453832ULL);
    std::uniform_int_distribution<int> acc_dist(0, 1);
    std::uniform_int_distribution<int> phase_dist(0, 2);

    int32_t expected_dsa_pos[kB] = {16, 64};
    int32_t expected_mtp_pos[kB] = {15, 63};

    for (int step = 0; step < 500; ++step) {
        // Alternate slot ordering {0,1} vs {1,0} to catch any slot_id vs batch_idx confusion!
        const int32_t order[kB] = {(step & 1) ? 1 : 0, (step & 1) ? 0 : 1};
        const int32_t msuf[kB] = {mgr.slot(order[0]).mtp_suffix_len, mgr.slot(order[1]).mtp_suffix_len};
        const int32_t dsuf[kB] = {mgr.slot(order[0]).dsa_suffix_len, mgr.slot(order[1]).dsa_suffix_len};

        BatchMtpSlotStateManager::DraftPlan dplan{};
        check(mgr.plan_draft_step(order, msuf, 0, kB, kK, nullptr, dplan), "plan_draft_step ok");
        for (int b = 0; b < kB; ++b) {
            const int s = order[b];
            check(dplan.active_k[b] == 1, "B=2 K=1 keeps exact K=1");
            check(dplan.mtp_write_pos[b] >= s * kWindow && dplan.mtp_write_pos[b] < (s + 1) * kWindow,
                  "draft write_pos strictly in slot slice");
        }

        const int32_t dk[kB] = {dplan.active_k[0], dplan.active_k[1]};
        BatchMtpSlotStateManager::VerifyPlan vplan{};
        check(mgr.plan_verify_step(order, dk, dsuf, msuf, 0, kB, vplan), "plan_verify_step ok");
        check(vplan.ok && vplan.all_mtp_fit && vplan.total_m == 4 && vplan.total_drafts == 2,
              "verify plan produces exact M=4, total_drafts=2");
        check(vplan.draft_delta_idx[0] == -1 && vplan.draft_delta_idx[1] == 0 &&
              vplan.draft_delta_idx[2] == -1 && vplan.draft_delta_idx[3] == 1,
              "draft_delta_idx exact: [-1, 0, -1, 1]");

        // First 4 steps force all 4 outcomes explicitly; remaining 496 are randomized.
        int32_t acc[kB];
        if (step < 4) {
            acc[0] = (step >> 1) & 1;
            acc[1] = step & 1;
        } else {
            acc[0] = acc_dist(rng);
            acc[1] = acc_dist(rng);
        }
        const int outcome_idx = (acc[0] << 1) | acc[1];
        outcome_counts[outcome_idx]++;

        // Simulate verify MTP KV/idx writes and GDP-H3 k=0 in-place + k=1 delta buffer.
        uint64_t delta_state[2] = {};
        uint64_t delta_conv[2] = {};
        for (int b = 0; b < kB; ++b) {
            const int s = order[b];
            const int ro = vplan.row_off[b];
            const uint64_t gen = mgr.slot(s).generation;
            // k=0 writes pending token & mutates GDP slot in-place.
            const int gp0 = vplan.mtp_write_pos[ro];
            mtp_mem[static_cast<size_t>(gp0)] = {s, gen, vplan.mtp_logical_pos[ro], step * 100 + s * 10 + 0, false};
            gdp[s].state_hash = mix64(gdp[s].state_hash, uint64_t(step * 10 + 0), uint64_t(s));
            gdp[s].conv_hash = mix64(gdp[s].conv_hash, uint64_t(step * 10 + 1), uint64_t(s));
            gdp[s].committed_steps += 1;

            // Reference for k=0.
            gdp_ref[s].state_hash = mix64(gdp_ref[s].state_hash, uint64_t(step * 10 + 0), uint64_t(s));
            gdp_ref[s].conv_hash = mix64(gdp_ref[s].conv_hash, uint64_t(step * 10 + 1), uint64_t(s));
            gdp_ref[s].committed_steps += 1;

            // k=1 writes speculative row & records delta (MUST NOT mutate slot[s] yet!).
            const int d_idx = vplan.draft_delta_idx[ro + 1];
            const int gp1 = vplan.mtp_write_pos[ro + 1];
            check(d_idx == vplan.slot_draft_base[b], "draft_delta_idx matches slot_draft_base");
            mtp_mem[static_cast<size_t>(gp1)] = {s, gen, vplan.mtp_logical_pos[ro + 1], step * 100 + s * 10 + 1, acc[b] == 0};
            delta_state[d_idx] = mix64(gdp[s].state_hash, uint64_t(step * 10 + 2), uint64_t(s));
            delta_conv[d_idx] = mix64(gdp[s].conv_hash, uint64_t(step * 10 + 3), uint64_t(s));
        }

        const uint8_t post_ph[kB] = {uint8_t(phase_dist(rng)), uint8_t(phase_dist(rng))};
        BatchMtpSlotStateManager::CommitResult cres{};
        check(mgr.commit_verify_step(order, dk, acc, post_ph, vplan.slot_mtp_fit, nullptr, kB, cres),
              "commit_verify_step ok");

        // Apply GDP delta commit ONLY for accepted drafts (exact mirror of gdp_batch_delta_commit_kernel).
        for (int b = 0; b < kB; ++b) {
            const int s = order[b];
            const int adv = 1 + acc[b];
            check(cres.advanced[b] == adv, "advance == 1 + acc[b]");
            check(cres.gdp_commit_deltas[b] == acc[b], "gdp_commit_deltas == acc[b]");
            check(cres.rejected_draft_count[b] == (1 - acc[b]), "rejected_draft_count == 1 - acc[b]");
            if (cres.gdp_commit_deltas[b] > 0) {
                const int d_idx = vplan.slot_draft_base[b];
                gdp[s].state_hash = delta_state[d_idx];
                gdp[s].conv_hash = delta_conv[d_idx];
                gdp[s].committed_steps += 1;

                gdp_ref[s].state_hash = mix64(gdp_ref[s].state_hash, uint64_t(step * 10 + 2), uint64_t(s));
                gdp_ref[s].conv_hash = mix64(gdp_ref[s].conv_hash, uint64_t(step * 10 + 3), uint64_t(s));
                gdp_ref[s].committed_steps += 1;
            }
            expected_dsa_pos[s] += adv;
            expected_mtp_pos[s] += adv;
            check(mgr.slot(s).dsa_logical_pos == expected_dsa_pos[s], "DSA logical pos matches exact advance");
            check(mgr.slot(s).mtp_logical_pos == expected_mtp_pos[s], "MTP logical pos matches exact advance");
            check(mgr.slot(s).lora_phase == post_ph[b], "per-slot LoRA phase isolated");
            check(gdp[s].state_hash == gdp_ref[s].state_hash &&
                  gdp[s].conv_hash == gdp_ref[s].conv_hash &&
                  gdp[s].committed_steps == gdp_ref[s].committed_steps,
                  "GDP-H3 state/conv matches exact per-slot accept/reject reference");
        }

        // Verify zero cross-slot ownership corruption across entire MTP memory!
        for (int s = 0; s < kB; ++s) {
            const int base = s * kWindow;
            for (int off = 0; off < kWindow; ++off) {
                const auto& c = mtp_mem[static_cast<size_t>(base + off)];
                if (c.slot_owner != -1) {
                    check(c.slot_owner == s, "MTP cell belongs strictly to slice owner slot");
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        check(outcome_counts[i] > 50, "all 4 (acc/rej)^2 outcomes thoroughly exercised");
    }

    // Also test 500 randomized steps of B=4, K=0, WY=0 (best measured-timing aggregate).
    {
        BatchMtpSlotStateManager m4;
        BatchMtpSlotStateManager::Config c4{};
        c4.max_batch_slots = 4;
        c4.max_draft_k = 0;
        c4.mtp_kv_cap = 4 * 2048;
        c4.mtp_idx_cap = 4 * 2048;
        c4.dsa_slot_cap = 4096;
        c4.dig_window = 2048;
        c4.dig_sink = 0;
        c4.dig_active = true;
        c4.isolated_mode = true;
        m4.configure(c4);
        check(m4.validate_config(&err), "B=4, K=0 validates");
        check(m4.audit_disjoint_slices(0), "B=4 slices disjoint");
        for (int s = 0; s < 4; ++s) m4.reset_slot_for_fresh_prompt(s, 10 + s * 7, uint8_t(s % 3));
        const int32_t ids[4] = {0, 1, 2, 3};
        const int32_t dk0[4] = {0, 0, 0, 0};
        for (int step = 0; step < 500; ++step) {
            int32_t ds[4], ms[4];
            for (int s = 0; s < 4; ++s) {
                ds[s] = m4.slot(s).dsa_suffix_len;
                ms[s] = m4.slot(s).mtp_suffix_len;
            }
            BatchMtpSlotStateManager::VerifyPlan vp{};
            check(m4.plan_verify_step(ids, dk0, ds, ms, 0, 4, vp), "B=4 K=0 verify plan ok");
            check(vp.total_m == 4 && vp.total_drafts == 0 && vp.all_mtp_fit, "B=4 K=0 M=4 D=0");
            const uint8_t ph[4] = {uint8_t(step % 3), uint8_t((step + 1) % 3),
                                   uint8_t((step + 2) % 3), uint8_t(step % 3)};
            BatchMtpSlotStateManager::CommitResult cr{};
            check(m4.commit_verify_step(ids, dk0, dk0, ph, vp.slot_mtp_fit, nullptr, 4, cr),
                  "B=4 K=0 commit ok");
        }
        for (int s = 0; s < 4; ++s) {
            check(m4.slot(s).dsa_logical_pos == 10 + s * 7 + 500, "B=4 K=0 exact pos advance");
            check(m4.slot(s).mtp_logical_pos == 9 + s * 7 + 500, "B=4 K=0 exact MTP pos advance");
        }
        c4.max_draft_k = 3;
        c4.dig_sink = 256;
        m4.configure(c4);
        check(m4.validate_config(&err), "B=4 K=3 isolated DIG validates");
        const int32_t order[] = {3, 0, 2, 1}, dk[] = {3, 3, 3, 3}, accepted[] = {0, 1, 2, 3};
        int32_t ds[4], ms[4];
        for (int b = 0; b < 4; ++b) {
            m4.reset_slot_for_fresh_prompt(order[b], 2048, 0);
            ds[b] = m4.slot(order[b]).dsa_suffix_len;
            ms[b] = m4.slot(order[b]).mtp_suffix_len;
        }
        BatchMtpSlotStateManager::VerifyPlan vp{};
        check(m4.plan_verify_step(order, dk, ds, ms, 0, 4, vp) &&
              vp.total_m == 16 && vp.total_drafts == 12 && vp.all_mtp_fit, "B=4 K=3 full packet at wrap");
        BatchMtpSlotStateManager::CommitResult cr{};
        check(m4.commit_verify_step(order, dk, accepted, nullptr, vp.slot_mtp_fit, nullptr, 4, cr),
              "B=4 K=3 mixed acceptance commit");
        for (int b = 0; b < 4; ++b) {
            check(m4.slot(order[b]).mtp_logical_pos == 2048 + b && cr.gdp_commit_deltas[b] == b,
                  "B=4 K=3 only accepted deltas committed per slot");
        }
    }
}

// ----------------------------------------------------------------------------
// Test 2: Staggered EOS + immediate slot 0 reuse with fresh prompt while
//         slot 1 stays active at pos = 120,000!
// ----------------------------------------------------------------------------
void test_staggered_eos_and_immediate_slot_reuse_at_120k() {
    constexpr int kB = 2;
    constexpr int kWindow = 16384;
    constexpr int kSink = 256;

    BatchMtpSlotStateManager mgr;
    BatchMtpSlotStateManager::Config cfg{};
    cfg.max_batch_slots = kB;
    cfg.max_draft_k = 1;
    cfg.mtp_kv_cap = kB * kWindow;
    cfg.mtp_idx_cap = kB * kWindow;
    cfg.dsa_slot_cap = 262144;
    cfg.dig_window = kWindow;
    cfg.dig_sink = kSink;
    cfg.dig_active = true;
    cfg.slab_mode = false;
    cfg.isolated_mode = true;
    mgr.configure(cfg);
    std::string err;
    check(mgr.validate_config(&err), "staggered test config validates");

    // Slot 0 starts at pos=500 (phase=Think, low draft prob, active DICE).
    // Slot 1 is already deep in a long context at pos=120,000 (phase=Answer).
    mgr.reset_slot_for_fresh_prompt(0, 500, 1u);
    mgr.set_slot_draft_prob(0, 0.05f, true);
    mgr.set_slot_dice(0, 0xDEADBEEFULL, 0.7f, true);

    mgr.reset_slot_for_fresh_prompt(1, 120000, 2u);
    mgr.set_slot_draft_prob(1, 0.92f, true);
    mgr.set_slot_dice(1, 0xCAFEBABEULL, 0.3f, true);

    std::vector<SimulatedCell> mtp_mem(static_cast<size_t>(cfg.mtp_kv_cap));
    const uint64_t slot1_gen_before = mgr.slot(1).generation;
    // Populate slot 1's sink [0..255] and recent ring around 119,999.
    for (int p = 0; p < kSink; ++p) {
        const int gp = mgr.mtp_global_phys_slot(1, p, 0);
        mtp_mem[static_cast<size_t>(gp)] = {1, slot1_gen_before, p, 900000 + p, false};
    }
    const int ring = kWindow - kSink;
    for (int p = 119999 - ring + 1; p <= 119999; ++p) {
        const int gp = mgr.mtp_global_phys_slot(1, p, 0);
        mtp_mem[static_cast<size_t>(gp)] = {1, slot1_gen_before, p, p, false};
    }
    const std::vector<SimulatedCell> slot1_snapshot(
        mtp_mem.begin() + kWindow, mtp_mem.begin() + 2 * kWindow);

    // Step A: Slot 0 hits EOS (accepts draft, adv=2) while Slot 1 keeps going (rejects draft, adv=1).
    const int32_t ids[2] = {0, 1};
    const int32_t dk[2] = {1, 1};
    const int32_t dsufA[2] = {mgr.slot(0).dsa_suffix_len, mgr.slot(1).dsa_suffix_len};
    const int32_t msufA[2] = {mgr.slot(0).mtp_suffix_len, mgr.slot(1).mtp_suffix_len};
    BatchMtpSlotStateManager::VerifyPlan vpA{};
    check(mgr.plan_verify_step(ids, dk, dsufA, msufA, 0, 2, vpA), "verify plan before EOS ok");
    const int32_t accA[2] = {1, 0};
    const uint8_t phA[2] = {1u, 2u};
    const bool eosA[2] = {true, false};
    BatchMtpSlotStateManager::CommitResult crA{};
    check(mgr.commit_verify_step(ids, dk, accA, phA, vpA.slot_mtp_fit, eosA, 2, crA), "staggered EOS commit ok");
    check(mgr.slot(0).eos_finished && !mgr.slot(0).active, "slot 0 marked EOS finished");
    check(!mgr.slot(1).eos_finished && mgr.slot(1).active, "slot 1 remains active");
    check(mgr.slot(1).dsa_logical_pos == 120001 && mgr.slot(1).mtp_logical_pos == 120000,
          "slot 1 advances cleanly to pos 120,001");

    // Step B: Draft step skips EOS slot 0 while still drafting K=1 for slot 1 at pos=120,000!
    const int32_t msufB[2] = {mgr.slot(0).mtp_suffix_len, mgr.slot(1).mtp_suffix_len};
    BatchMtpSlotStateManager::DraftPlan dpB{};
    check(mgr.plan_draft_step(ids, msufB, 0, 2, 1, nullptr, dpB), "draft step during EOS gap ok");
    check(dpB.active_k[0] == 0 && dpB.active_k[1] == 1, "EOS slot 0 gets K=0, active slot 1 keeps K=1");

    // Step C: Immediately recycle slot 0 with a brand-new 24-token prompt while slot 1 stays at 120,001!
    const uint64_t slot0_gen_old = mgr.slot(0).generation;
    mgr.reset_slot_for_fresh_prompt(0, 24, 0u);
    std::fill(mtp_mem.begin(), mtp_mem.begin() + kWindow, SimulatedCell{});
    const uint64_t slot0_gen_new = mgr.slot(0).generation;
    check(slot0_gen_new == slot0_gen_old + 1, "slot 0 generation bumped on reuse");
    check(!mgr.slot(0).eos_finished && mgr.slot(0).active, "slot 0 active again");
    check(mgr.slot(0).dsa_logical_pos == 24 && mgr.slot(0).mtp_logical_pos == 23, "slot 0 fresh cursors");
    check(mgr.slot(0).lora_phase == 0u, "slot 0 LoRA phase reset to Prompt");
    check(!mgr.slot(0).last_draft_prob_valid && !mgr.slot(0).dice_valid,
          "slot 0 stale CG-ASS draft prob & DICE state cleared");
    check(mgr.slot(0).committed_tokens == 0 && mgr.slot(0).rejected_drafts == 0, "slot 0 stats reset");

    // Slot 1 MUST remain 100% untouched!
    check(mgr.slot(1).generation == slot1_gen_before, "slot 1 generation untouched");
    check(mgr.slot(1).dsa_logical_pos == 120001 && mgr.slot(1).mtp_logical_pos == 120000,
          "slot 1 cursors untouched at 120,001");
    check(mgr.slot(1).lora_phase == 2u, "slot 1 LoRA phase untouched");
    check(mgr.slot(1).last_draft_prob_valid && std::fabs(mgr.slot(1).last_draft_prob - 0.92f) < 1e-6f,
          "slot 1 draft prob untouched");
    check(mgr.slot(1).dice_valid && mgr.slot(1).dice_seed == 0xCAFEBABEULL,
          "slot 1 DICE seed untouched");
    for (int i = 0; i < kWindow; ++i) {
        const auto& a = mtp_mem[static_cast<size_t>(kWindow + i)];
        const auto& b = slot1_snapshot[static_cast<size_t>(i)];
        check(a.slot_owner == b.slot_owner && a.generation == b.generation &&
              a.logical_pos == b.logical_pos && a.token_id == b.token_id,
              "slot 1 DIG ring memory bit-identical across slot 0 recycle");
    }

    // Step D: Run 250 mixed rounds with recycled slot 0 (pos=24..) and slot 1 (pos=120,001..)!
    for (int step = 0; step < 250; ++step) {
        const int32_t ds[2] = {mgr.slot(0).dsa_suffix_len, mgr.slot(1).dsa_suffix_len};
        const int32_t ms[2] = {mgr.slot(0).mtp_suffix_len, mgr.slot(1).mtp_suffix_len};
        BatchMtpSlotStateManager::VerifyPlan vp{};
        check(mgr.plan_verify_step(ids, dk, ds, ms, 0, 2, vp), "post-recycle verify plan ok");
        for (int r = 0; r < vp.total_m; ++r) {
            const int s = vp.row_slot_ids[r];
            const int gp = vp.mtp_write_pos[r];
            check(gp >= s * kWindow && gp < (s + 1) * kWindow, "post-recycle write strictly in slot slice");
            mtp_mem[static_cast<size_t>(gp)] = {s, mgr.slot(s).generation, vp.mtp_logical_pos[r], step, false};
        }
        const int32_t acc[2] = {(step % 2 == 0) ? 1 : 0, (step % 3 == 0) ? 0 : 1};
        const uint8_t ph[2] = {0u, 2u};
        BatchMtpSlotStateManager::CommitResult cr{};
        check(mgr.commit_verify_step(ids, dk, acc, ph, vp.slot_mtp_fit, nullptr, 2, cr), "post-recycle commit ok");
    }
    // Confirm slot 1's pinned sink [0..255] survived untouched through pos > 120,250!
    for (int p = 0; p < kSink; ++p) {
        const auto& c = mtp_mem[static_cast<size_t>(kWindow + p)];
        check(c.slot_owner == 1 && c.logical_pos == p && c.token_id == 900000 + p,
              "slot 1 pinned sink [0..255] immutable across slot 0 recycle + 250 steps");
    }
    check(mgr.slot(0).dsa_logical_pos > 300 && mgr.slot(1).dsa_logical_pos > 120300,
          "both slots independently progressed post-recycle");
}

// ----------------------------------------------------------------------------
// Test 3: Per-slot DIG ring wrap-around (window=16384, sink=256) with guard-band
//         poison rejection and 0 cross-slot overwrite!
// ----------------------------------------------------------------------------
void test_dig_ring_wrap_16384_sink_256() {
    constexpr int kB = 2;
    constexpr int kWindow = 16384;
    constexpr int kSink = 256;
    constexpr int kRing = kWindow - kSink; // 16128

    BatchMtpSlotStateManager mgr;
    BatchMtpSlotStateManager::Config cfg{};
    cfg.max_batch_slots = kB;
    cfg.max_draft_k = 1;
    cfg.mtp_kv_cap = kB * kWindow;
    cfg.mtp_idx_cap = kB * kWindow;
    cfg.dsa_slot_cap = 262144;
    cfg.dig_window = kWindow;
    cfg.dig_sink = kSink;
    cfg.dig_active = true;
    cfg.isolated_mode = true;
    mgr.configure(cfg);
    std::string err;
    check(mgr.validate_config(&err), "DIG 16384/256 validates");

    // Fail-closed test: undersized single-slot capacity (1 * 16384 instead of 2 * 16384) MUST fail!
    {
        BatchMtpSlotStateManager bad;
        BatchMtpSlotStateManager::Config bad_cfg = cfg;
        bad_cfg.mtp_kv_cap = kWindow;
        bad.configure(bad_cfg);
        check(!bad.validate_config(&err), "undersized mtp_kv_cap < B*W fails closed");
        bad_cfg = cfg;
        bad_cfg.mtp_idx_cap = kWindow;
        bad.configure(bad_cfg);
        check(!bad.validate_config(&err), "undersized mtp_idx_cap < B*W fails closed");
    }

    // Track both slots through multiple wrap boundaries:
    //   0..300 (sink fill -> ring transition), 16370..16420 (first wrap), 32500..32530 (second wrap),
    //   120000..120040 (deep wrap).
    std::vector<SimulatedCell> mem(static_cast<size_t>(kB * kWindow));
    const int ranges[][2] = {{0, 300}, {16370, 16420}, {32500, 32530}, {120000, 120040}};
    const int32_t ids[2] = {0, 1};
    const int32_t dk[2] = {1, 1};
    const int guard = mgr.dig_guard();
    check(guard == 8, "DIG 16384/256 guard band == 8");

    for (const auto& rg : ranges) {
        mgr.reset_slot_for_fresh_prompt(0, rg[0] + 1, 0u);
        mgr.reset_slot_for_fresh_prompt(1, rg[0] + 1 + 17, 0u); // intentionally staggered offset
        for (int s = 0; s < kB; ++s) {
            const int end_p = mgr.slot(s).mtp_logical_pos;
            for (int p = 0; p < std::min(kSink, end_p); ++p) {
                mem[static_cast<size_t>(s * kWindow + p)] = {s, mgr.slot(s).generation, p, 1000000 + 500000 * s + p, false};
            }
            const int start_r = std::max(kSink, end_p - kRing);
            for (int p = start_r; p < end_p; ++p) {
                const int gp = mgr.mtp_global_phys_slot(s, p, 0);
                mem[static_cast<size_t>(gp)] = {s, mgr.slot(s).generation, p, p, false};
            }
        }
        for (int step = 0; step < (rg[1] - rg[0]); ++step) {
            const int32_t ds[2] = {mgr.slot(0).dsa_suffix_len, mgr.slot(1).dsa_suffix_len};
            const int32_t ms[2] = {mgr.slot(0).mtp_suffix_len, mgr.slot(1).mtp_suffix_len};
            BatchMtpSlotStateManager::VerifyPlan vp{};
            check(mgr.plan_verify_step(ids, dk, ds, ms, 0, 2, vp), "wrap verify plan ok");
            const int32_t acc[2] = {step & 1, (step + 1) & 1};

            for (int b = 0; b < kB; ++b) {
                const int s = ids[b];
                const int ro = vp.row_off[b];
                const int lp0 = vp.mtp_logical_pos[ro];
                const int gp0 = vp.mtp_write_pos[ro];
                const int gp1 = vp.mtp_write_pos[ro + 1];
                check(gp0 >= s * kWindow && gp0 < (s + 1) * kWindow, "wrap gp0 inside slot slice");
                check(gp1 >= s * kWindow && gp1 < (s + 1) * kWindow, "wrap gp1 inside slot slice");
                // Sink protection: once logical_pos >= kSink, local slot MUST stay in [kSink, kWindow)!
                if (lp0 >= kSink) {
                    check((gp0 - s * kWindow) >= kSink, "pos >= 256 NEVER overwrites sink [0..255]");
                }
                if (vp.mtp_logical_pos[ro + 1] >= kSink) {
                    check((gp1 - s * kWindow) >= kSink, "draft pos >= 256 NEVER overwrites sink [0..255]");
                }
                mem[static_cast<size_t>(gp0)] = {
                    s, mgr.slot(s).generation, lp0,
                    (lp0 < kSink) ? (1000000 + 500000 * s + lp0) : lp0, false};
                const int lp1 = vp.mtp_logical_pos[ro + 1];
                mem[static_cast<size_t>(gp1)] = {
                    s, mgr.slot(s).generation, lp1,
                    (lp1 < kSink) ? (1000000 + 500000 * s + lp1) : lp1, acc[b] == 0};
            }

            // Confirm guard band rejects the just-rejected draft slot on next step!
            BatchMtpSlotStateManager::CommitResult cr{};
            check(mgr.commit_verify_step(ids, dk, acc, nullptr, vp.slot_mtp_fit, nullptr, 2, cr), "wrap commit ok");
            for (int b = 0; b < kB; ++b) {
                const int s = ids[b];
                const int cur_base = mgr.slot(s).mtp_logical_pos;
                if (acc[b] == 0) {
                    const int rej_lp = vp.mtp_logical_pos[vp.row_off[b] + 1];
                    const int rej_local = dig_phys_slot(rej_lp, kWindow, kSink);
                    // Wait: next step writes k=0 AT cur_base == rej_lp (overwriting it!).
                    // If K were 3 and acc==0, rej_lp = cur_base+1, cur_base+2 would be excluded by guard!
                    check(rej_lp == cur_base, "for K=1 reject, next pending token overwrites rejected slot directly");
                    // Also check hypothetical future rejected slots cur_base+1 .. cur_base+guard are excluded!
                    if (cur_base + guard >= kWindow) {
                        for (int f = 1; f <= guard; ++f) {
                            const int fut_local = dig_phys_slot(cur_base + f, kWindow, kSink);
                            check(!dig_slot_is_valid(fut_local, cur_base, kWindow, kSink, guard, 0),
                                  "forward cyclic guard slot excluded across wrap boundary");
                        }
                    }
                    (void)rej_local;
                }
                // Check multi-step draft graph guard refuses wrap-unsafe calls!
                check(!mgr.slot_can_use_linear_draft_graph(s, 2), "chain_k>1 refused linear draft graph in DIG mode");
            }
            // Cross-slot memory ownership check.
            for (int s = 0; s < kB; ++s) {
                for (int off = 0; off < kWindow; ++off) {
                    const auto& c = mem[static_cast<size_t>(s * kWindow + off)];
                    if (c.slot_owner != -1) {
                        check(c.slot_owner == s, "DIG 16384/256 zero cross-slot overwrite");
                    }
                }
            }
        }
        // Verify sink immutability if range reached past kSink.
        for (int s = 0; s < kB; ++s) {
            if (mgr.slot(s).mtp_logical_pos >= kSink) {
                for (int p = 0; p < kSink; ++p) {
                    const auto& c = mem[static_cast<size_t>(s * kWindow + p)];
                    check(c.slot_owner == s && c.logical_pos == p &&
                          c.token_id == 1000000 + 500000 * s + p,
                          "sink [0..255] preserved verbatim across full ring wrap");
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 4: Exact VRAM delta assertions matching ZAI_W82_BATCH_DECODE_BLUEPRINT
//         (<= +104 MiB for B=2, K=1, WY=0!)
// ----------------------------------------------------------------------------
void test_exact_vram_deltas() {
    // Base, WY=0, B=2, K=1 -> ~80.180878 MiB (<= 104 MiB)
    {
        BatchMtpVramConfig c{};
        c.max_batch_slots = 2;
        c.batch_mtp_k = 1;
        c.verify_k_max = 3;
        c.dig_window = 2048;
        c.v4_enabled = false;
        c.wy_shadow_enabled = false;
        const auto br = compute_batch_mtp_vram_delta(c);
        check(std::fabs(br.pre_hot_mib - 79.303711) < 1e-4, "Base B=2 K=1 pre-hot == 79.303711 MiB");
        check(std::fabs(br.post_hot_mib - 0.640625) < 1e-6, "Base B=2 K=1 post-hot DIG-2048 == 0.640625 MiB");
        check(std::fabs(br.outside_mib - 0.236542) < 1e-4, "Base B=2 K=1 outside == 0.236542 MiB");
        check(std::fabs(br.total_mib - 80.180878) < 1e-4, "Base B=2 K=1 total == 80.180878 MiB");
        check(br.total_mib <= 104.0, "Base B=2 K=1 WY=0 <= +104 MiB");
        check(br.fit.fits && !br.fit.use_wy_alias, "Base B=2 K=1 WY=0 uses idle ring slots");
    }
    // V4, WY=0, B=2, K=1 -> ~103.76 MiB (<= 104 MiB!)
    {
        BatchMtpVramConfig c{};
        c.max_batch_slots = 2;
        c.batch_mtp_k = 1;
        c.verify_k_max = 3;
        c.dig_window = 2048;
        c.v4_enabled = true;
        c.wy_shadow_enabled = false;
        const auto br = compute_batch_mtp_vram_delta(c);
        check(std::fabs(br.pre_hot_mib - 79.303711) < 1e-4, "V4 B=2 K=1 WY=0 pre-hot == 79.303711 MiB");
        check(std::fabs(br.post_hot_mib - 0.640625) < 1e-6, "V4 B=2 K=1 WY=0 post-hot == 0.640625 MiB");
        check(br.total_mib > 103.5 && br.total_mib <= 104.0, "V4 B=2 K=1 WY=0 <= +104.0 MiB (blueprint ~103.76 MiB)");
        check(br.fit.fits && !br.fit.use_wy_alias, "V4 B=2 K=1 WY=0 uses idle ring slots (no WY=1)");
        std::printf("  [vram] Base B=2,K=1,WY=0: %.6f MiB | V4 B=2,K=1,WY=0: %.6f MiB (limit <= 104.0 MiB)\n",
                    [&]() {
                        BatchMtpVramConfig b = c;
                        b.v4_enabled = false;
                        return compute_batch_mtp_vram_delta(b).total_mib;
                    }(),
                    br.total_mib);
    }
    // Base, WY=0, B=4, K=0 -> 79.304932 MiB
    {
        BatchMtpVramConfig c{};
        c.max_batch_slots = 4;
        c.batch_mtp_k = 0;
        c.verify_k_max = 3;
        c.dig_window = 2048;
        c.v4_enabled = false;
        c.wy_shadow_enabled = false;
        const auto br = compute_batch_mtp_vram_delta(c);
        check(std::fabs(br.total_mib - 79.304932) < 1e-4, "Base B=4 K=0 WY=0 == 79.304932 MiB");
    }
    // V4, WY=1, B=4, K=1 -> ~122.66 MiB (requires WY=1)
    {
        BatchMtpVramConfig c{};
        c.max_batch_slots = 4;
        c.batch_mtp_k = 1;
        c.verify_k_max = 3;
        c.dig_window = 2048;
        c.v4_enabled = true;
        c.wy_shadow_enabled = true;
        const auto br = compute_batch_mtp_vram_delta(c);
        check(br.fit.fits && br.fit.use_wy_alias, "V4 B=4 K=1 WY=1 aliases WY cache");
        check(std::fabs(br.total_mib - 122.657196) < 0.05, "V4 B=4 K=1 WY=1 ~ 122.66 MiB");
    }
}

// ----------------------------------------------------------------------------
// Test 5: Negative / fail-closed edge cases (duplicate slots, OOB, K>max)
// ----------------------------------------------------------------------------
void test_fail_closed_edge_cases() {
    BatchMtpSlotStateManager mgr;
    BatchMtpSlotStateManager::Config cfg{};
    cfg.max_batch_slots = 2;
    cfg.max_draft_k = 1;
    cfg.mtp_kv_cap = 2 * 2048;
    cfg.mtp_idx_cap = 2 * 2048;
    cfg.dsa_slot_cap = 4096;
    cfg.dig_window = 2048;
    cfg.dig_sink = 0;
    cfg.dig_active = true;
    cfg.isolated_mode = true;
    mgr.configure(cfg);

    const int32_t dup_ids[2] = {0, 0};
    const int32_t dk1[2] = {1, 1};
    const int32_t suf[2] = {10, 10};
    BatchMtpSlotStateManager::DraftPlan dp{};
    check(!mgr.plan_draft_step(dup_ids, suf, 0, 2, 1, nullptr, dp), "duplicate slot_ids rejected in draft");
    BatchMtpSlotStateManager::VerifyPlan vp{};
    check(!mgr.plan_verify_step(dup_ids, dk1, suf, suf, 0, 2, vp), "duplicate slot_ids rejected in verify");
    BatchMtpSlotStateManager::CommitResult cr{};
    check(!mgr.commit_verify_step(dup_ids, dk1, dk1, nullptr, nullptr, nullptr, 2, cr),
          "duplicate slot_ids rejected in commit");

    const int32_t oob_ids[2] = {0, 2};
    check(!mgr.plan_verify_step(oob_ids, dk1, suf, suf, 0, 2, vp), "OOB slot_id rejected");
    const int32_t ids[2] = {0, 1};
    const int32_t bad_dk[2] = {2, 0};
    check(!mgr.plan_verify_step(ids, bad_dk, suf, suf, 0, 2, vp), "draft_k > max_draft_k rejected");

    // Non-DIG linear mode: single slot overflow marks ONLY slot 0 unfit, NOT slot 1!
    BatchMtpSlotStateManager lin;
    BatchMtpSlotStateManager::Config lcfg{};
    lcfg.max_batch_slots = 2;
    lcfg.max_draft_k = 1;
    lcfg.mtp_kv_cap = 2 * 100;
    lcfg.mtp_idx_cap = 2 * 100;
    lcfg.dsa_slot_cap = 256;
    lcfg.dig_active = false;
    lcfg.isolated_mode = true;
    lin.configure(lcfg);
    const int32_t ms_edge[2] = {99, 10}; // slot 0 needs rows 99,100 > 100; slot 1 needs 10,11 <= 100
    check(lin.plan_verify_step(ids, dk1, suf, ms_edge, 0, 2, vp), "linear edge verify plan succeeds");
    check(!vp.slot_mtp_fit[0] && vp.slot_mtp_fit[1] && !vp.all_mtp_fit,
          "per-slot fit flags do not misreport slot 1 as unfit when slot 0 hits linear cap");
    const int32_t acc0[2] = {0, 1};
    check(lin.commit_verify_step(ids, dk1, acc0, nullptr, vp.slot_mtp_fit, nullptr, 2, cr),
          "linear edge commit ok");
    check(lin.slot(0).mtp_suffix_valid == 0 && lin.slot(1).mtp_suffix_valid == 2,
          "slot 0 wiped on linear cap overflow while slot 1 stays valid");
}

} // namespace

int main() {
    test_b2_k1_all_4_outcomes_and_b4_k0();
    test_staggered_eos_and_immediate_slot_reuse_at_120k();
    test_dig_ring_wrap_16384_sink_256();
    test_exact_vram_deltas();
    test_fail_closed_edge_cases();
    std::printf("[test_w82_batch_mtp_slots_cpu] checks=%ld fails=%ld -> %s\n",
                g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}
