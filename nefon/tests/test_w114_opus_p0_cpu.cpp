// Wave-114 P0 (Opus audit) CPU regression test. 0 % GPU.
//   #1 NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 + NEFON_PRO7_B4_MULTI_SLOT=1: the Pro VII slot stride
//      (1,550,208) must never lift the per-slot cap above NEFON_BATCH_MAX_SLOT_TOKENS (262,144),
//      and the B=4 Pro VII router must use the solo smart crossover (393,216), not 32,768.
//   #2 Decode prefix checkpoints skip/postpone instead of joining the deferred prefill ladder,
//      without ever losing a KV block that the legacy always-join path would have saved.
#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_longctx_zero_collapse.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

namespace hf::nemochonk {
#include "w114_policy.inc"
}

using namespace hf::nemochonk::pro7_ipc;
namespace w108h = hf::nemochonk::longctx_w108h;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static BatchSlotEffectiveCapInput w112_live_in() {
    // W112 live :4481 shape: B=4, HOT=131072 -> slot_hot_vram_cap=32768, pageable_slot_cap=8M/4,
    // unlock=1 cfg=262144, Pro VII B=4 multi-slot stride=1,550,208, already spilled.
    BatchSlotEffectiveCapInput in{};
    in.w49a_batch_hot_active = false;
    in.w49a_batch_spilled_active = true;
    in.batch_host_2mib_spill_ready = true;
    in.batch_hugepage_and_unlock = true;
    in.pro7_b4_multi_slot_active = true;
    in.slot_hot_vram_cap = 32768;
    in.slot_suffix_cap = 4096;
    in.pageable_slot_cap = 2097152;
    in.batch_unlocked_slot_cap = 1550208; // value init_pro7_dual_gpu_if_enabled() produced pre-W114
    in.pro7_slot_stride = 1550208ull;
    return in;
}

static void test_cap_respects_operator_limit() {
    auto in = w112_live_in();
    // Legacy (operator cap unknown): reproduces the W112 bug -> 369,964 admitted.
    in.needed_end = 369964;
    CHECK(resolve_batch_effective_slot_cap(in).admissible);
    CHECK(resolve_batch_effective_slot_cap(in).max_admissible_cap == 1550208);
    // W114: operator cap 262,144 bounds admission, CoW and hetero slot_cap.
    in.operator_slot_cap = 262144;
    const auto p = resolve_batch_effective_slot_cap(in);
    CHECK(p.max_admissible_cap == 262144);
    CHECK(!p.admissible);
    in.needed_end = 262144;
    CHECK(resolve_batch_effective_slot_cap(in).admissible);
    in.needed_end = 262145;
    CHECK(!resolve_batch_effective_slot_cap(in).admissible);
    // Hot-active branch (pre-spill) also clamps and still requests the spill above hot cap.
    in.w49a_batch_hot_active = true;
    in.w49a_batch_spilled_active = false;
    in.needed_end = 200000;
    const auto ph = resolve_batch_effective_slot_cap(in);
    CHECK(ph.admissible && ph.needs_multislot_spill && ph.active_phys_stride == 2097152);
    CHECK(ph.max_admissible_cap == 262144);
    in.needed_end = 369964;
    CHECK(!resolve_batch_effective_slot_cap(in).admissible);
    // Operator cap above the stride never widens past physical bounds.
    in.operator_slot_cap = 524288;
    in.batch_unlocked_slot_cap = 524288;
    in.needed_end = 524288;
    CHECK(resolve_batch_effective_slot_cap(in).max_admissible_cap == 524288);
}

static void test_pro7_lifted_slot_cap() {
    CHECK(pro7_lifted_slot_cap(1550208ull, 2097152, 0) == 1550208);       // legacy
    CHECK(pro7_lifted_slot_cap(1550208ull, 2097152, 262144) == 262144);   // W114 rocket
    CHECK(pro7_lifted_slot_cap(1550208ull, 1048576, 0) == 1048576);       // pageable-bound
    CHECK(pro7_lifted_slot_cap(1550208ull, 0, 262144) == 0);              // no pageable pool
    CHECK(pro7_lifted_slot_cap(0ull, 2097152, 262144) == 0);              // no stride
}

static void test_batch_route_uses_smart_crossover() {
    // pro7_effective_min_pos() on the live rocket profile: NEFON_PRO7_MIN_POS=0,
    // HOT=131072, mirror=12288, topk=2048, native whole-graph ready, floor 393,216.
    const int eff = w108h::resolve_pro7_effective_min_pos(0, 131072, 12288, 2048, true, 393216);
    CHECK(eff == 393216);
    BatchSlotRouteInput ri{};
    ri.slot_id = 2;
    ri.dsa_topk = 2048;
    ri.slot_hot_vram_cap = 32768;
    ri.pro7_num_slots = 4u;
    ri.pro7_slot_stride = 1550208ull;
    ri.hot_vram_tier_active = false;
    ri.pro7_b4_multi_slot_ready = true;
    for (int len : {74203, 158489, 230934, 310824, 369964}) {
        ri.row_len = len;
        ri.pro7_min_pos = 0;   // pre-W114 batch call site (pro7_min_pos_ raw)
        CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::Pro7Hbm2);
        ri.pro7_min_pos = eff; // W114 call site (pro7_effective_min_pos())
        CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::LocalHostDdr5);
    }
    ri.row_len = 416179;
    ri.pro7_min_pos = eff;
    CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::Pro7Hbm2);
    // Explicit NEFON_PRO7_MIN_POS still wins verbatim.
    const int eff_explicit = w108h::resolve_pro7_effective_min_pos(65536, 131072, 12288, 2048, true, 393216);
    CHECK(eff_explicit == 65536);
    ri.row_len = 158489;
    ri.pro7_min_pos = eff_explicit;
    CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::Pro7Hbm2);
}

namespace w114 = hf::nemochonk::w114;
using w114::DecodeCkptAction;

static_assert(w114::decode_ckpt_action(true, true, 74203, 74204, 256, true) == DecodeCkptAction::SkipNoBlock);
static_assert(w114::decode_ckpt_action(true, true, 74203, 74240, 256, true) == DecodeCkptAction::Postpone);
static_assert(w114::decode_ckpt_action(true, true, 74203, 74240, 256, false) == DecodeCkptAction::Proceed);
static_assert(w114::decode_ckpt_action(false, true, 74203, 74204, 256, true) == DecodeCkptAction::Proceed);
static_assert(w114::decode_ckpt_action(true, false, 74203, 74204, 256, true) == DecodeCkptAction::Proceed);
static_assert(w114::decode_ckpt_action(true, true, 255, 256, 256, false) == DecodeCkptAction::Proceed);
static_assert(w114::decode_ckpt_action(true, true, -5, 255, 256, false) == DecodeCkptAction::SkipNoBlock);
static_assert(w114::decode_ckpt_effective_old(500, -1) == 500);
static_assert(w114::decode_ckpt_effective_old(500, 300) == 300);
static_assert(w114::decode_ckpt_effective_old(300, 500) == 300);

// Randomised decode trajectories (spec accepts 1..5, occasional rollbacks) with the ladder busy for
// the first N steps. Model the engine exactly: blocks saved = [max(old,hashed)/256, new/256) per
// executed save; prefix_hashed_blocks_ tracks the highest saved block. Assert (a) the set of saved
// KV blocks equals the legacy always-join set at the end, (b) no join happens while the ladder runs.
static void test_decode_ckpt_sim() {
    constexpr int B = 256;
    std::mt19937 rng(114);
    for (int trial = 0; trial < 20000; ++trial) {
        const int start = 1000 + static_cast<int>(rng() % 400000);
        const int ladder_steps = static_cast<int>(rng() % 200);
        int pos = start;
        int pending = -1;
        int hashed_new = start / B, hashed_old = start / B;
        std::set<int> saved_new, saved_old;
        auto do_save = [&](int old_p, int new_p, int& hashed, std::set<int>& out) {
            int first = std::max(0, old_p / B);
            if (first < hashed) first = hashed;
            const int last = new_p / B;
            for (int b = first; b < last; ++b) out.insert(b);
            if (last > first && last >= hashed) hashed = last;
        };
        const int steps = 50 + static_cast<int>(rng() % 600);
        for (int st = 0; st < steps; ++st) {
            int old_p = pos;
            if (rng() % 50 == 0 && pos > start + 8) {
                pos -= 1 + static_cast<int>(rng() % 4);  // rollback (dirty_kv_write path)
                old_p = pos;
                if (hashed_new > pos / B) hashed_new = pos / B;
                if (hashed_old > pos / B) hashed_old = pos / B;
            }
            pos += 1 + static_cast<int>(rng() % 5);
            const bool ladder = st < ladder_steps;
            do_save(old_p, pos, hashed_old, saved_old);  // legacy: join then save
            const int eff = w114::decode_ckpt_effective_old(old_p, pending);
            const auto act = w114::decode_ckpt_action(true, true, eff, pos, B, ladder);
            if (act == DecodeCkptAction::SkipNoBlock) continue;
            if (act == DecodeCkptAction::Postpone) { CHECK(ladder); pending = eff; continue; }
            CHECK(!ladder);  // (b) never join while the ladder is still saving
            do_save(eff, pos, hashed_new, saved_new);
            pending = -1;
        }
        // End of request: one final checkpoint after the ladder has ended flushes any postponed span.
        if (pending >= 0) {
            const int eff = w114::decode_ckpt_effective_old(pos, pending);
            do_save(eff, pos, hashed_new, saved_new);
        }
        for (int b : saved_old) {
            if (saved_new.count(b) == 0) { CHECK(false); break; }  // (a) never loses a block
        }
    }
}

int main() {
    test_decode_ckpt_sim();
    test_cap_respects_operator_limit();
    test_pro7_lifted_slot_cap();
    test_batch_route_uses_smart_crossover();
    if (g_fail) { std::fprintf(stderr, "test_w114_opus_p0_cpu: %d FAIL\n", g_fail); return 1; }
    std::printf("test_w114_opus_p0_cpu: PASS\n");
    return 0;
}
