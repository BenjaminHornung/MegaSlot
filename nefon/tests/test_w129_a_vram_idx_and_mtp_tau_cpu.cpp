#include "nemochonk_w129_a_vram_idx_mtp_tau.hpp"
#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "nemochonk_w128_a_pkt_indexer.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string_view>
#include <vector>

namespace w129a = hf::nemochonk::w129a;
namespace w123  = hf::nemochonk::w123;
namespace w128a = hf::nemochonk::w128a;

static void test_settings_registry_unique_and_zero_defaults() {
    std::set<std::string_view> names;
    const std::array<std::string_view, 5> expected = {
        "NEFON_B4_VRAM_IDX_POOL_TOKENS",
        "NEFON_B4_VRAM_IDX_MIN_FREE_MIB",
        "NEFON_B4_VRAM_IDX_PROBE_MIN_GBS",
        "NEFON_MTP_ONLY_TOPK_TAU",
        "NEFON_MTP_ONLY_MIN_K",
    };
    std::set<std::string_view> found;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        assert(names.insert(nm).second && "duplicate setting name in settings_registry.hpp");
        for (const auto want : expected) {
            if (nm == want) {
                assert(std::string_view(s.default_value) == "0" &&
                       "all Wave-129A settings MUST default to \"0\"");
                found.insert(nm);
            }
        }
    }
    assert(found.size() == expected.size());
    std::printf("[T1] settings_registry unique (%zu total, 0 duplicates), all 5 W129-A defaults == \"0\"\n",
                names.size());
}

static void test_elastic_pool_planner_and_ttm_guards() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kHotIdxBytes = 131072ULL * 72ULL * 8ULL; // 72.00 MiB (75,497,472 B)
    static_assert(kHotIdxBytes == 72ULL * kMiB);

    w129a::B4VramIdxPoolConfig cfg{};
    cfg.max_batch_slots     = 4;
    cfg.slot_hot_vram_cap   = 32768;
    cfg.pageable_slot_cap   = 2097152;
    cfg.num_idx_layers      = 8;
    cfg.idx_row_bytes       = 72;
    cfg.hot_idx_total_bytes = kHotIdxBytes;
    cfg.allow_hot_idx_reuse = true;
    cfg.min_free_mib        = w129a::resolve_min_free_mib(0);   // auto -> 450 MiB
    cfg.probe_min_gbs       = w129a::resolve_probe_min_gbs(0.0); // auto -> 250.0 GB/s
    assert(cfg.min_free_mib == 450ULL);
    assert(std::fabs(cfg.probe_min_gbs - 250.0) < 1e-9);

    // 1. Default OFF (0) => Disabled, 0 B allocated.
    cfg.requested_slot_tokens = 0;
    const auto p_off = w129a::plan_b4_vram_idx_pool(cfg, 2000ULL * kMiB);
    assert(!p_off.valid && p_off.decision == w129a::B4VramIdxPoolDecision::Disabled);
    assert(p_off.outside_bytes == 0ULL && p_off.total_pool_bytes == 0ULL);

    // 2. Exact 131,072/slot => 36 MiB/layer => 2 hot layers reused (100% of 72 MiB!) + 216 MiB outside = 288 MiB.
    cfg.requested_slot_tokens = 131072;
    const auto p_128k = w129a::plan_b4_vram_idx_pool(cfg, 822ULL * kMiB);
    assert(p_128k.valid && p_128k.decision == w129a::B4VramIdxPoolDecision::Eligible);
    assert(p_128k.effective_slot_tokens == 131072);
    assert(p_128k.layer_bytes == 36ULL * kMiB);
    assert(p_128k.hot_reused_layers == 2 && p_128k.hot_reused_bytes == 72ULL * kMiB);
    assert(p_128k.outside_layers == 6 && p_128k.outside_bytes == 216ULL * kMiB);
    assert(p_128k.total_pool_bytes == 288ULL * kMiB);

    // 3. Exact 196,608/slot => 54 MiB/layer => 1 hot layer (54 MiB) + 7 outside (378 MiB) = 432 MiB.
    cfg.requested_slot_tokens = 196608;
    const auto p_192k = w129a::plan_b4_vram_idx_pool(cfg, 850ULL * kMiB);
    assert(p_192k.valid && p_192k.effective_slot_tokens == 196608);
    assert(p_192k.layer_bytes == 54ULL * kMiB);
    assert(p_192k.hot_reused_layers == 1 && p_192k.outside_layers == 7);
    assert(p_192k.outside_bytes == 378ULL * kMiB && p_192k.total_pool_bytes == 432ULL * kMiB);

    // 4. Exact 262,144/slot => 72 MiB/layer => 1 hot layer (100% of 72 MiB!) + 7 outside (504 MiB) = 576 MiB.
    cfg.requested_slot_tokens = 262144;
    const auto p_256k = w129a::plan_b4_vram_idx_pool(cfg, 1000ULL * kMiB);
    assert(p_256k.valid && p_256k.effective_slot_tokens == 262144);
    assert(p_256k.layer_bytes == 72ULL * kMiB);
    assert(p_256k.hot_reused_layers == 1 && p_256k.hot_reused_bytes == 72ULL * kMiB);
    assert(p_256k.outside_layers == 7 && p_256k.outside_bytes == 504ULL * kMiB);
    assert(p_256k.total_pool_bytes == 576ULL * kMiB);

    // 5. Elastic rung stepdown on live Wave-127 822 MiB free VRAM (450 MiB floor => 372 MiB outside budget):
    //    7 * (4 * 192,512 * 72) = 370.125 MiB <= 372 MiB (leaves 451.875 MiB >= 450 MiB free!).
    const auto p_elastic = w129a::plan_b4_vram_idx_pool(cfg, 822ULL * kMiB);
    assert(p_elastic.valid && p_elastic.effective_slot_tokens == 192512);
    assert((822ULL * kMiB - p_elastic.outside_bytes) >= 450ULL * kMiB);

    // 6. Elastic stepdown across the hot_reused_layers 1->2 cliff (680 MiB free, 450 MiB floor => 230 MiB budget):
    //    At S=135,168 outside is 7 * 37.125 = 259.875 MiB (> 230 MiB); at S=131,072 outside drops to 6 * 36 = 216 MiB!
    const auto p_cliff = w129a::plan_b4_vram_idx_pool(cfg, 680ULL * kMiB);
    assert(p_cliff.valid && p_cliff.effective_slot_tokens == 131072);
    assert(p_cliff.hot_reused_layers == 2 && p_cliff.outside_bytes == 216ULL * kMiB);

    // 7. Insufficient free VRAM (< 450 MiB floor even at min rung) => fail-closed InsufficientFreeFloor.
    const auto p_low = w129a::plan_b4_vram_idx_pool(cfg, 440ULL * kMiB);
    assert(!p_low.valid && p_low.decision == w129a::B4VramIdxPoolDecision::InsufficientFreeFloor);

    // 8. Post-alloc TTM-cliff bandwidth & free-floor guards.
    const size_t probe_chunk = w129a::compute_probe_chunk_bytes(378ULL * kMiB);
    assert(probe_chunk == 32ULL * kMiB);
    const double gbs_gddr6 = w129a::compute_one_way_gbs(probe_chunk, 4, 0.42); // ~319.6 GB/s
    const double gbs_ttm   = w129a::compute_one_way_gbs(probe_chunk, 4, 7.60); // ~17.7 GB/s PCIe GTT cliff
    assert(gbs_gddr6 > 300.0 && gbs_ttm < 25.0);
    assert(w129a::evaluate_b4_vram_idx_post_alloc(450, 250.0, 470ULL * kMiB, gbs_gddr6, true) ==
           w129a::B4VramIdxPoolDecision::Eligible);
    assert(w129a::evaluate_b4_vram_idx_post_alloc(450, 250.0, 449ULL * kMiB, gbs_gddr6, true) ==
           w129a::B4VramIdxPoolDecision::PostAllocBelowFreeFloor);
    assert(w129a::evaluate_b4_vram_idx_post_alloc(450, 250.0, 470ULL * kMiB, gbs_ttm, true) ==
           w129a::B4VramIdxPoolDecision::ProbeBelowMinGbs);

    // 9. 64-bit pointer resolution across > 32 GiB separation (zero 32-bit truncation).
    uint8_t* const fake_hot     = reinterpret_cast<uint8_t*>(uintptr_t{0x100000000ULL});
    uint8_t* const fake_outside = reinterpret_cast<uint8_t*>(uintptr_t{0x900000000ULL}); // +32 GiB
    for (int l = 0; l < 8; ++l) {
        uint8_t* p = w129a::resolve_b4_vram_idx_layer_ptr(
            l, p_128k.hot_reused_layers, 8, p_128k.layer_bytes, fake_hot, fake_outside);
        if (l < 2) {
            assert(p == fake_hot + size_t(l) * p_128k.layer_bytes);
        } else {
            assert(p == fake_outside + size_t(l - 2) * p_128k.layer_bytes);
        }
    }

    std::printf("[T2] elastic sizing, 72 MiB hot_idx reuse (2L@128K, 1L@192K/256K), & Zero-TTM-Cliff rollback verified (gddr6=%.1f GB/s, ttm=%.1f GB/s)\n",
                gbs_gddr6, gbs_ttm);
}

static void test_lifecycle_sync_and_overflow_fallback() {
    // Compact scaling test (4 slots, 8 layers, 72 B/row, hot_cap=64, vram_cap=256, host_cap=512)
    // exercising every lifecycle transition byte-for-byte under ASan+UBSan.
    constexpr int kSlots    = 4;
    constexpr int kLayers   = 8;
    constexpr int kHotCap   = 64;
    constexpr int kVramCap  = 256;
    constexpr int kHostCap  = 512;
    constexpr size_t kRowB  = 72;
    constexpr int kTopK     = 16;

    std::vector<uint8_t> host_pool(size_t(kLayers) * size_t(kSlots * kHostCap) * kRowB, 0u);
    // 2 layers in hot_buf, 6 layers in outside_buf:
    const size_t vram_layer_b = size_t(kSlots * kVramCap) * kRowB;
    std::vector<uint8_t> hot_buf(2ULL * vram_layer_b, 0xAAu);
    std::vector<uint8_t> outside_buf(6ULL * vram_layer_b, 0xBBu);

    auto host_row = [&](int l, int slot, int pos) -> uint8_t* {
        return host_pool.data() +
               (size_t(l) * size_t(kSlots * kHostCap) + size_t(slot * kHostCap + pos)) * kRowB;
    };
    auto vram_layer = [&](int l) -> uint8_t* {
        return w129a::resolve_b4_vram_idx_layer_ptr(l, 2, kLayers, vram_layer_b, hot_buf.data(), outside_buf.data());
    };
    auto vram_row = [&](int l, int slot, int pos) -> uint8_t* {
        return vram_layer(l) + size_t(slot * kVramCap + pos) * kRowB;
    };
    auto stamp_host_row = [&](int slot, int pos, uint8_t gen) {
        for (int l = 0; l < kLayers; ++l) {
            uint8_t* r = host_row(l, slot, pos);
            for (size_t b = 0; b < kRowB; ++b) {
                r[b] = static_cast<uint8_t>((gen * 31u + unsigned(l) * 17u + unsigned(slot) * 7u + unsigned(pos) + b) & 0xFFu);
            }
        }
    };

    w129a::B4VramIdxWatermarkTracker tracker{};
    tracker.reset(kVramCap, kSlots);

    auto sync_slot_range = [&](int slot, int start_tok, int end_tok) {
        int beg = 0, end = 0;
        if (!tracker.compute_sync_range(slot, start_tok, end_tok, beg, end)) return;
        const size_t bytes = size_t(end - beg) * kRowB;
        for (int l = 0; l < kLayers; ++l) {
            std::memcpy(vram_row(l, slot, beg), host_row(l, slot, beg), bytes);
        }
        tracker.record_synced(slot, end);
    };
    auto verify_parity = [&](int slot, int valid_len) {
        assert(valid_len <= kVramCap);
        assert(tracker.valid_rows[size_t(slot)] >= valid_len);
        for (int l = 0; l < kLayers; ++l) {
            assert(std::memcmp(vram_row(l, slot, 0), host_row(l, slot, 0), size_t(valid_len) * kRowB) == 0);
        }
    };

    // Phase 1: W49A Multislot Spill [0..kHotCap) across all 4 slots.
    for (int s = 0; s < kSlots; ++s) {
        for (int p = 0; p < kHotCap; ++p) stamp_host_row(s, p, 1u);
        sync_slot_range(s, 0, kHotCap);
        verify_parity(s, kHotCap);
    }

    // Phase 2: Slot 0 prefills [64..180), Slot 1 W122 restores [0..200), Slot 2 copies prefix [0..150) from Slot 1,
    //          Slot 3 prefills [64..254) (2 tokens shy of kVramCap=256).
    for (int p = kHotCap; p < 180; ++p) stamp_host_row(0, p, 2u);
    sync_slot_range(0, kHotCap, 180);

    tracker.invalidate_slot(1, 0);
    for (int p = 0; p < 200; ++p) stamp_host_row(1, p, 3u);
    sync_slot_range(1, 0, 200);

    tracker.invalidate_slot(2, 0);
    for (int l = 0; l < kLayers; ++l) {
        std::memcpy(host_row(l, 2, 0), host_row(l, 1, 0), 150ULL * kRowB);
    }
    sync_slot_range(2, 0, 150);

    for (int p = kHotCap; p < 254; ++p) stamp_host_row(3, p, 4u);
    sync_slot_range(3, kHotCap, 254);

    int slot_lens[kSlots] = {180, 200, 150, 254};
    for (int s = 0; s < kSlots; ++s) verify_parity(s, slot_lens[s]);

    // Phase 3: Speculative B=4 verify step (dk = {2, 2, 2, 1}, M = 11; slot 3 reaches 254 + 2 = 256 == kVramCap!).
    const int dk[kSlots]  = {2, 2, 2, 1};
    const int acc[kSlots] = {1, 2, 0, 1}; // partial draft acceptances!
    int32_t gdp_slots[16]{}, host_base[16]{}, host_wp[16]{}, rlens[16]{}, rlast[16]{};
    int M = 0;
    for (int s = 0; s < kSlots; ++s) {
        for (int k = 0; k <= dk[s]; ++k) {
            gdp_slots[M] = s;
            host_base[M] = s * kHostCap;
            rlast[M]     = slot_lens[s] + k;
            rlens[M]     = rlast[M] + 1;
            host_wp[M]   = host_base[M] + rlast[M];
            ++M;
        }
    }
    assert(M == 11);

    w129a::B4VramIdxStepInput sin{};
    sin.pool_active         = true;
    sin.w49a_spilled_active = true;
    sin.disjoint_slot_mode  = true;
    sin.pkt_slab_mode       = true;
    sin.idx_int4            = true;
    sin.idx_row_bytes       = kRowB;
    sin.pro7_would_dispatch = false;
    sin.M                   = M;
    sin.num_slots           = kSlots;
    sin.pageable_slot_cap   = kHostCap;
    sin.vram_slot_cap       = kVramCap;
    sin.topk_cap            = kTopK;
    sin.gdp_slots           = gdp_slots;
    sin.slot_phys_base      = host_base;
    sin.write_pos           = host_wp;
    sin.row_lens            = rlens;
    sin.row_last_pos        = rlast;

    const auto splan = w129a::evaluate_b4_vram_idx_step(sin);
    assert(splan.eligible && splan.reject == w129a::B4VramIdxStepReject::None);
    assert(splan.sparse_scan_bytes_per_layer == uint64_t(183 + 203 + 153 + 256) * kRowB);

    // Zero catch-up needed in steady state!
    for (int s = 0; s < kSlots; ++s) {
        int cb = 0, ce = 0;
        assert(!tracker.compute_catchup_range(s, splan.slot_min_prior_rows[size_t(s)], cb, ce));
    }

    // Write-through dual-store of all M candidate rows + verify byte-exact parity across all 8 layers!
    for (int r = 0; r < M; ++r) {
        const int s   = gdp_slots[r];
        const int pos = rlast[r];
        stamp_host_row(s, pos, 5u);
        assert(splan.remapped_slot_phys_base[size_t(r)] == s * kVramCap);
        assert(splan.remapped_write_pos[size_t(r)] == s * kVramCap + pos);
        for (int l = 0; l < kLayers; ++l) {
            std::memcpy(vram_layer(l) + size_t(splan.remapped_write_pos[size_t(r)]) * kRowB,
                        host_row(l, s, pos), kRowB);
        }
    }
    for (int s = 0; s < kSlots; ++s) {
        const int emitted = 1 + acc[s];
        tracker.record_committed(s, slot_lens[s], emitted);
        slot_lens[s] += emitted;
        verify_parity(s, slot_lens[s]);
    }
    assert(slot_lens[3] == 256); // right at kVramCap!

    // Phase 4: Next step pushes Slot 3 to row_len = 257 > kVramCap (256) -> seamless fail-closed Host-DDR5 fallback
    //          AND distinct B4SpillGraphKeyExt (vram_idx_pool: true != false)!
    M = 0;
    for (int s = 0; s < kSlots; ++s) {
        gdp_slots[M] = s;
        host_base[M] = s * kHostCap;
        rlast[M]     = slot_lens[s];
        rlens[M]     = rlast[M] + 1;
        host_wp[M]   = host_base[M] + rlast[M];
        ++M;
    }
    sin.M = M;
    const auto splan_ovf = w129a::evaluate_b4_vram_idx_step(sin);
    assert(!splan_ovf.eligible && splan_ovf.reject == w129a::B4VramIdxStepReject::CapExceeded);

    w123::B4SpillGraphKeyExt k_vram{};
    k_vram.tier_spilled      = true;
    k_vram.phys_stride       = kHostCap;
    k_vram.active_len_bucket = 18;
    k_vram.vram_idx_pool     = true;
    w123::B4SpillGraphKeyExt k_host = k_vram;
    k_host.vram_idx_pool     = false;
    assert(!(k_vram == k_host) && "VRAM-idx and Host-DDR5 graphs in same bucket 18 must NEVER alias");

    // Host-DDR5 continues writing Slot 3 at pos=256 while Slots 0..2 also write on Host-DDR5 during fallback step!
    for (int s = 0; s < kSlots; ++s) {
        stamp_host_row(s, slot_lens[s], 6u);
        slot_lens[s] += 1;
    }

    // Phase 5: Slot 3 finishes and resets to a new 90-token prompt -> cohort re-enters VRAM Index Pool,
    //          and Slots 0..2 lazily catch up the 1 row written on Host-DDR5 during the overflow step!
    tracker.invalidate_slot(3, 0);
    slot_lens[3] = 90;
    for (int p = 0; p < 90; ++p) stamp_host_row(3, p, 7u);
    sync_slot_range(3, 0, 90);

    M = 0;
    for (int s = 0; s < kSlots; ++s) {
        gdp_slots[M] = s;
        host_base[M] = s * kHostCap;
        rlast[M]     = slot_lens[s];
        rlens[M]     = rlast[M] + 1;
        host_wp[M]   = host_base[M] + rlast[M];
        ++M;
    }
    sin.M = M;
    const auto splan_reenter = w129a::evaluate_b4_vram_idx_step(sin);
    assert(splan_reenter.eligible);
    int catchups = 0;
    for (int s = 0; s < kSlots; ++s) {
        int cb = 0, ce = 0;
        if (tracker.compute_catchup_range(s, splan_reenter.slot_min_prior_rows[size_t(s)], cb, ce)) {
            sync_slot_range(s, cb, ce);
            ++catchups;
        }
        verify_parity(s, slot_lens[s]);
    }
    assert(catchups == 3); // Slots 0, 1, 2 caught up their 1 Host-only fallback row!

    // Phase 6: Tool-peek truncation rollback on Slot 0 (182 -> 120) + re-grow to 140.
    tracker.invalidate_slot(0, 120);
    assert(tracker.valid_rows[0] == 120);
    for (int p = 120; p < 140; ++p) stamp_host_row(0, p, 8u);
    sync_slot_range(0, 120, 140);
    verify_parity(0, 140);

    std::puts("[T3] end-to-end multislot spill + prefill + W122 restore + write-through + >cap Host-DDR5 fallback + lazy catch-up re-entry verified");
}

static void test_mtp_only_topk_tau_and_zero_verify_key_impact() {
    // 1. Flag OFF ("0", "", nullptr) => disabled (0.0f / 0), bit-identical inheritance.
    assert(w129a::parse_mtp_only_topk_tau(nullptr) == 0.0f);
    assert(w129a::parse_mtp_only_topk_tau("") == 0.0f);
    assert(w129a::parse_mtp_only_topk_tau("0") == 0.0f);
    assert(w129a::parse_mtp_only_topk_tau("0.0") == 0.0f);
    assert(w129a::parse_mtp_only_min_k(nullptr) == 0);
    assert(w129a::parse_mtp_only_min_k("") == 0);
    assert(w129a::parse_mtp_only_min_k("0") == 0);

    const auto off_1 = w129a::resolve_effective_draft_router_params(
        /*base_tau_root=*/1.0f, /*base_tau_draft=*/1.0f, /*base_min_k_draft=*/6,
        /*mtp_only_tau=*/0.0f, /*mtp_only_min_k=*/0, /*any_draft_row=*/true, /*M=*/4, /*eff_k=*/10);
    assert(!off_1.apply_kdown && off_1.tau_draft == 1.0f && off_1.min_k_draft == 6);

    const auto off_85 = w129a::resolve_effective_draft_router_params(
        /*base_tau_root=*/0.85f, /*base_tau_draft=*/0.85f, /*base_min_k_draft=*/4,
        /*mtp_only_tau=*/0.0f, /*mtp_only_min_k=*/0, /*any_draft_row=*/true, /*M=*/4, /*eff_k=*/10);
    assert(off_85.apply_kdown && std::fabs(off_85.tau_draft - 0.85f) < 1e-6f && off_85.min_k_draft == 4);

    // 2. Flag ON (NEFON_MTP_ONLY_TOPK_TAU=0.70, NEFON_MTP_ONLY_MIN_K=3):
    const float mtp_tau   = w129a::parse_mtp_only_topk_tau("0.70");
    const int   mtp_min_k = w129a::parse_mtp_only_min_k("3");
    assert(std::fabs(mtp_tau - 0.70f) < 1e-6f && mtp_min_k == 3);
    // Clamping bounds:
    assert(std::fabs(w129a::parse_mtp_only_topk_tau("0.25") - 0.50f) < 1e-6f);
    assert(std::fabs(w129a::parse_mtp_only_topk_tau("1.50") - 1.00f) < 1e-6f);
    assert(w129a::parse_mtp_only_min_k("1") == 3);
    assert(w129a::parse_mtp_only_min_k("16") == 10);

    // Inside draft_mtp_batch (even when target/verify tau == tau_draft == 1.0 or 0.85):
    const auto mtp_on = w129a::resolve_effective_draft_router_params(
        /*base_tau_root=*/0.85f, /*base_tau_draft=*/0.85f, /*base_min_k_draft=*/4,
        /*mtp_only_tau=*/mtp_tau, /*mtp_only_min_k=*/mtp_min_k,
        /*any_draft_row=*/true, /*M=*/4, /*eff_k=*/10);
    assert(mtp_on.apply_kdown && std::fabs(mtp_on.tau_draft - 0.70f) < 1e-6f && mtp_on.min_k_draft == 3);

    // Inside forward_batch_verify (overrides = 0, tau == tau_draft == 0.85, min_k == min_k_draft == 4):
    // Verify keeps exact target routing (TVD=0) AND router_root_row_mask == 0 => W128-A collapsed_perm_key preserved!
    const auto verify_untouched = w129a::resolve_effective_draft_router_params(
        /*base_tau_root=*/0.85f, /*base_tau_draft=*/0.85f, /*base_min_k_draft=*/4,
        /*mtp_only_tau=*/0.0f, /*mtp_only_min_k=*/0,
        /*any_draft_row=*/true, /*M=*/12, /*eff_k=*/10);
    assert(std::fabs(verify_untouched.tau_draft - 0.85f) < 1e-6f && verify_untouched.min_k_draft == 4);
    const uint32_t verify_router_mask = 0u; // tau == tau_draft && min_k == min_k_draft
    assert(w128a::collapsed_perm_key(true, true, true, true, false, verify_router_mask, true) == 2ULL);

    std::puts("[T4] NEFON_MTP_ONLY_TOPK_TAU=0.70 / NEFON_MTP_ONLY_MIN_K=3 TVD=0 isolation & W128-A collapsed_perm_key preservation verified");
}

int main() {
    test_settings_registry_unique_and_zero_defaults();
    test_elastic_pool_planner_and_ttm_guards();
    test_lifecycle_sync_and_overflow_fallback();
    test_mtp_only_topk_tau_and_zero_verify_key_impact();
    std::puts("PASS Wave-129A CPU tests (Elastic Zero-TTM-Cliff B=4 VRAM Index Pool + MTP-1L-only TVD=0 Top-K Tau/MinK)");
    return 0;
}
