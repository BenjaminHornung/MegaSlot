#include "nemochonk_w109g_arena_b4.hpp"
#include "nemochonk_v4_leapstep.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_slot2_outside_arena_plan() {
    using namespace hf::nemochonk::w109g;

    // Live B=4 core_v75s_final_exl3 + 3 Slot-2 cassettes (slot3a 60.78 + slot3b 60.78 + slot2 48.62 MiB).
    // BF16 elems: 60.78 MiB = 31,866,240 elems each; 48.62 MiB = 25,491,200 elems; 128 target slots x 48 B.
    const size_t resident_elems = 2ULL * 31866240ULL; // 121.56 MiB
    const size_t cold_elems     = 25491200ULL;        //  48.62 MiB
    const size_t num_slots      = 128ULL;
    const size_t desc_bytes     = 48ULL;

    // Case 1: NEFON_LORA_OUTSIDE_ARENA=1, cold boot (no mslot hit).
    {
        const auto p = plan_slot2_lora_outside_arena(
            /*env_lora_outside_arena=*/true,
            /*mslot_hit=*/false,
            /*mslot_rt_lora_present=*/false,
            /*mslot_v3_lora=*/false,
            resident_elems, cold_elems, num_slots, desc_bytes);
        check(p.allocate_outside, "slot2 outside arena enabled on cold boot");
        check(!p.encode_mslot_rt_lora, "legacy mslot rt_lora encoding suppressed when outside arena");
        const double reclaimed_mib = double(p.arena_bytes_reclaimed) / (1024.0 * 1024.0);
        check(reclaimed_mib > 170.0 && reclaimed_mib < 171.0,
              "reclaimed arena bytes match ~170.19 MiB (exceeds 161.02 MiB cold MTP gap)");
        // Verify reclaimed bytes cover all 106 cold MTP experts (106 * 1,592,832 B = 168,840,192 B).
        const size_t cold_mtp_106_bytes = 106ULL * 1592832ULL;
        check(p.arena_bytes_reclaimed > cold_mtp_106_bytes,
              "Slot-2 outside arena alone exceeds 106 cold MTP expert payload (168,840,192 B)");
    }

    // Case 2: NEFON_LORA_OUTSIDE_ARENA=1 with .mslot v3 hit (rt_lora not in base image).
    {
        const auto p = plan_slot2_lora_outside_arena(
            /*env_lora_outside_arena=*/true,
            /*mslot_hit=*/true,
            /*mslot_rt_lora_present=*/false,
            /*mslot_v3_lora=*/true,
            resident_elems, cold_elems, num_slots, desc_bytes);
        check(p.allocate_outside, "slot2 outside arena enabled on .mslot v3 warm hit");
        check(!p.encode_mslot_rt_lora, ".mslot v3 never encodes rt_lora arena spans");
        check(p.arena_bytes_reclaimed > 170ULL * 1024ULL * 1024ULL, "reclaimed > 170 MiB on v3 hit");
    }

    // Case 3: Legacy non-v3 .mslot hit with embedded rt_lora arena spans -> preserve arena layout!
    {
        const auto p = plan_slot2_lora_outside_arena(
            /*env_lora_outside_arena=*/true,
            /*mslot_hit=*/true,
            /*mslot_rt_lora_present=*/true,
            /*mslot_v3_lora=*/false,
            resident_elems, cold_elems, num_slots, desc_bytes);
        check(!p.allocate_outside, "legacy mslot hit with embedded rt_lora stays inside arena");
        check(p.arena_bytes_reclaimed == 0ULL, "no arena reclaimed on legacy mslot hit");
    }

    // Case 4: NEFON_LORA_OUTSIDE_ARENA=0 explicit opt-out.
    {
        const auto p = plan_slot2_lora_outside_arena(
            /*env_lora_outside_arena=*/false,
            /*mslot_hit=*/false,
            /*mslot_rt_lora_present=*/false,
            /*mslot_v3_lora=*/false,
            resident_elems, cold_elems, num_slots, desc_bytes);
        check(!p.allocate_outside, "opt-out NEFON_LORA_OUTSIDE_ARENA=0 stays in arena");
        check(p.encode_mslot_rt_lora, "legacy mslot rt_lora encoding still active when in arena");
        check(p.arena_bytes_reclaimed == 0ULL, "0 bytes reclaimed when opted out");
    }

    // Case 5: Zero cold adapters (all 3 fit in hotpool, e.g. NEFON_LORA_HOTPOOL_MIB=192).
    {
        const auto p = plan_slot2_lora_outside_arena(
            /*env_lora_outside_arena=*/true, false, false, true,
            resident_elems + cold_elems, 0ULL, num_slots, desc_bytes);
        check(p.allocate_outside, "all-hotpool slot2 allocates outside arena");
        check(p.cold_weights_bytes == 0ULL && p.cold_slots_bytes == 0ULL, "no cold stage when all resident");
        check(p.arena_bytes_reclaimed > 170ULL * 1024ULL * 1024ULL, "same ~170.18 MiB reclaimed");
    }
}

void test_batch_v4_speed_mask_policy() {
    using namespace hf::nemochonk::w109g;
    // B=4 V4 active (even when M=12 > v4_speed_row_cap=8, B=4 <= 8 -> FillOnes!).
    check(resolve_batch_v4_speed_mask_action(true, true, true, 4, 8) == BatchV4SpeedMaskAction::FillOnes,
          "B=4 V4 active -> FillOnes for CD-DAB/DH16");
    // B=4 effort=none (!step_v4_active) -> FillZeros so stale 1s never leak!
    check(resolve_batch_v4_speed_mask_action(true, true, false, 4, 8) == BatchV4SpeedMaskAction::FillZeros,
          "B=4 V4 inactive -> FillZeros");
    // Disabled or out-of-bounds -> None (fail closed).
    check(resolve_batch_v4_speed_mask_action(false, true, true, 4, 8) == BatchV4SpeedMaskAction::None,
          "speed bridges disabled -> None");
    check(resolve_batch_v4_speed_mask_action(true, false, true, 4, 8) == BatchV4SpeedMaskAction::None,
          "null mask buffer -> None");
    check(resolve_batch_v4_speed_mask_action(true, true, true, 0, 8) == BatchV4SpeedMaskAction::None,
          "B=0 -> None");
    check(resolve_batch_v4_speed_mask_action(true, true, true, 9, 8) == BatchV4SpeedMaskAction::None,
          "B > v4_speed_row_cap -> None");
}

void test_dsa_indexer_and_v4_m2_reuse_policies() {
    using namespace hf::nemochonk::w109g;
    // B=4 K=2 (M=12) dense dpos context (<=2048): MUST skip dead indexer query!
    check(!dsa_need_idx_query(false, false, /*dsa_use_dpos=*/true, /*dsa_sparse_mode=*/false,
                              /*M=*/12, /*is_batch_pkt=*/true, /*audit=*/false),
          "B=4 M=12 dense dpos skips dead idx_q");
    // B=4 K=2 (M=12) sparse dpos context (>2048), m=1: needs idx_q.
    check(dsa_need_idx_query(false, false, true, true, 12, true, false),
          "B=4 M=12 sparse dpos m=1 runs idx_q");
    // B=4 K=2 (M=12) sparse dpos context (>2048), m=2/3 with m1 reuse: skips idx_q!
    check(!dsa_need_idx_query(true, false, true, true, 12, true, false),
          "B=4 M=12 sparse dpos m=2/3 reuse skips idx_q");
    // Prefill chunk (dsa_use_dpos=false, M=1024, !is_batch_pkt): still runs idx_q.
    check(dsa_need_idx_query(false, false, false, false, 1024, false, false),
          "prefill M=1024 still runs idx_q");
    // Non-batch dpos M=12 (e.g. Schnellspur burst): preserves legacy M>8 behavior.
    check(dsa_need_idx_query(false, false, true, false, 12, false, false),
          "non-batch dpos M=12 preserves legacy behavior");
    // Audit dump forces idx_q.
    check(dsa_need_idx_query(false, false, true, false, 12, true, true),
          "audit dump forces idx_q");

    // Read-only V4 m=2/3 passes never store d_idx_k_: skip dead idx_wk!
    check(!dsa_need_idx_wk(false, false, /*dsa_read_only=*/true, /*audit=*/false),
          "read-only V4 m=2/3 skips dead idx_wk");
    check(dsa_need_idx_wk(false, false, /*dsa_read_only=*/false, /*audit=*/false),
          "m=1 non-fused write pass runs idx_wk");
    check(dsa_need_idx_wk(false, false, /*dsa_read_only=*/true, /*audit=*/true),
          "audit dump keeps idx_wk");
    check(!dsa_need_idx_wk(true, false, false, false),
          "already fused idx_wk skipped");

    // V4 m=1 -> m=2/3 top-K reuse in B=4 M=12, with zero-copy swap strictly solo-only.
    check(v4_m2_reuse_m1_topk_eligible(true, true, 12, 256, false),
          "B=4 M=12 eligible for m1->m2/3 top-K reuse");
    check(!v4_m2_zero_copy_swap_eligible(true, /*is_batch_pkt=*/true, 4, true),
          "batch mode disables zero-copy pointer swap to protect d_packed alias");
    check(v4_m2_zero_copy_swap_eligible(true, /*is_batch_pkt=*/false, 4, true),
          "solo M<=8 keeps zero-copy pointer swap");
    check(!v4_m2_zero_copy_swap_eligible(true, /*is_batch_pkt=*/false, 12, true),
          "solo M>8 disables zero-copy pointer swap");
}

void test_v4_leapstep_b4_m12_m16() {
    using namespace hf::nemochonk::w109g;
    using namespace hf::nemochonk::v4_leapstep;
    check(kLeapStepMaxVerifyM == 16, "kLeapStepMaxVerifyM lifted to 16 for B=4 K=2/3");
    check(compute_v4_leapstep_max_m(kLeapStepMaxVerifyM, 8, 4, 12) == 12,
          "B=4 K=2 (M=12) sizes LeapStep max_m to 12");
    check(compute_v4_leapstep_max_m(kLeapStepMaxVerifyM, 8, 4, 16) == 16,
          "B=4 K=3 (M=16) sizes LeapStep max_m to 16");
    check(compute_v4_leapstep_max_m(kLeapStepMaxVerifyM, 8, 4, 24) == 16,
          "clamps safely at kLeapStepMaxVerifyM=16");
    check(should_apply_leapstep_for_step(true, true, false, 12, 12),
          "LeapStep activates at M=12 when max_m=12");
    check(should_apply_leapstep_for_step(true, true, false, 16, 16),
          "LeapStep activates at M=16 when max_m=16");
    check(!should_apply_leapstep_for_step(true, true, false, 17, 16),
          "LeapStep rejects M=17 > kLeapStepMaxVerifyM");
    check(!should_apply_leapstep_for_step(true, true, true, 12, 12),
          "LeapStep stays off when macro r=2 ran");
}

void test_settings_registry_unique() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    bool found_lora_outside = false;
    for (const auto& s : reg) {
        check(seen.insert(s.name).second, "settings_registry unique flag name");
        if (std::strcmp(s.name, "NEFON_LORA_OUTSIDE_ARENA") == 0) {
            found_lora_outside = true;
            check(std::strcmp(s.default_value, "1") == 0, "NEFON_LORA_OUTSIDE_ARENA default is 1");
            check(std::strstr(s.doc, "Slot 0/1/2") != nullptr,
                  "NEFON_LORA_OUTSIDE_ARENA doc covers Slot 0/1/2");
        }
    }
    check(found_lora_outside, "NEFON_LORA_OUTSIDE_ARENA present in registry");
}

} // namespace

int main() {
    test_slot2_outside_arena_plan();
    test_batch_v4_speed_mask_policy();
    test_dsa_indexer_and_v4_m2_reuse_policies();
    test_v4_leapstep_b4_m12_m16();
    test_settings_registry_unique();
    std::printf("[test_w109g_arena_b4_cpu] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
