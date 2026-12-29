// Wave-82 Track B1: Offline CPU unit test (ASan/UBSan/LSan clean, 0% GPU) for
// W49A 8M + Hot-VRAM + B=2..4 non-slab batch route.
//
// Verifies:
//   1. Exact W49A batch reserve VRAM math vs ZAI_W82_BATCH_DECODE_BLUEPRINT.md §1.3 & §1.4
//      (Base K=0, V4 K=0, V4 WY=1 K=0, Base/V4 B=2 K=1 WY=0, V4 B=4 K=1 WY=1, V4 B=4 K=2 WY=1).
//   2. Auto-trim of hot_tokens (524,288 -> 262,144) preserving 100% (14,848/14,848) experts
//      and >= 128 MiB arena slack, plus fail-closed shortfall detection.
//   3. Disjoint 4-slot KV_8M / IDX_8M / h_dsa_kv_hot_ / d_dsa_idx_k_hot_ partitions (0 overlap).
//   4. Disjoint slot permutation + hist11 graph cache key uniqueness (no aliasing across B=2..4 / M<=16).
//   5. can_batch_graph truth table (B=2..4 decode + B=2,K=1,WY=0 verify; rejects WY=1/B=4 verify).
//   6. settings_registry.hpp registers NEFON_W49A_BATCH_DECODE with default "0".
//   7. Default-off (0) no-op behavior & non_slab_batch_ready() truth table.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "settings_registry.hpp"
#include "nemochonk_engine.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void check_near_mib(size_t bytes, double expected_mib, double tol_mib, const char* label) {
    const double actual_mib = double(bytes) / (1024.0 * 1024.0);
    if (std::fabs(actual_mib - expected_mib) <= tol_mib) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s got=%.6f MiB expected=%.6f MiB (tol=%.6f)\n",
                     label, actual_mib, expected_mib, tol_mib);
    }
}

// Replicates the exact ZAI §1.1-1.3 arena geometry (binary MiB).
constexpr double kMiB = 1024.0 * 1024.0;
constexpr size_t mib_to_bytes(double m) { return static_cast<size_t>(m * kMiB + 0.5); }

// Derived from w80b log: expert(20219.5) + step5(512.0) + hot_524k(288.0) + B=1 slack(108.7) = 21128.2 MiB
constexpr size_t kExpertReserveBytes = mib_to_bytes(20219.5);
constexpr size_t kStep5ReserveBytes  = mib_to_bytes(512.0);
constexpr size_t kB1ArenaFreeBeforeHot = mib_to_bytes(20219.5 + 512.0 + 288.0 + 108.7);
constexpr size_t kGdpSlotBytes = 31653888ULL;              // 30.1875 MiB
constexpr size_t kDeltaLogBytes = 32ULL * 3ULL * 122976ULL; // 11.258789 MiB
constexpr size_t kWyM4Bytes = mib_to_bytes(15.500488);
constexpr size_t kWyM6Bytes = mib_to_bytes(23.274658);
constexpr size_t kWyM8Bytes = mib_to_bytes(31.053467);
constexpr size_t kIdxRowBytes = 72ULL;
constexpr size_t kKvRowBytes  = 256ULL;
constexpr int    kNumIdxLayers = 8;
constexpr int    kNumDsaLayers = 8;
constexpr int    kMaxSeq8M = 8388608;

using hf::nemochonk::w78_t3a::W49aBatchReserveInput;
using hf::nemochonk::w78_t3a::W49aBatchReserveBreakdown;
using hf::nemochonk::w78_t3a::compute_w49a_batch_reserve;
using hf::nemochonk::w78_t3a::arm_hot_vram_tier_tokens_for_batch;
using hf::nemochonk::w78_t3a::compute_w49a_slot_partition;
using hf::nemochonk::w78_t3a::pack_disjoint_slot_perm_key;
using hf::nemochonk::w78_t3a::w49a_batch_graph_allowed;
using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorBytes;
using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorMtpBytes;
using hf::nemochonk::w78_t3a::w49a_batch_slack_floor_bytes;
constexpr size_t kZaiTableSlackFloor128MiB = 128ULL << 20;

W49aBatchReserveInput base_input(int B, int K, bool v4, bool wy, size_t wy_bytes_new) {
    W49aBatchReserveInput in{};
    in.max_batch_slots = B;
    in.max_seq_len = kMaxSeq8M;
    in.orig_spec_ring_slots = 4;
    in.new_ring_slots = std::max(4, B);
    in.baseline_deltalog_active = true;
    in.gdp_slot_bytes = kGdpSlotBytes;
    in.baseline_deltalog_bytes = kDeltaLogBytes;
    in.v4_enabled = v4;
    in.wy_shadow_active = wy;
    in.wy_force_batch_only = v4 && wy;
    in.wy_arena_bytes_new = wy ? wy_bytes_new : 0ULL;
    in.wy_arena_bytes_baseline = (!v4 && wy) ? kWyM4Bytes : 0ULL;
    in.mtp_loaded = true;
    in.dig_window = 2048;
    in.dig_outside_arena = false;
    in.batch_mtp_max_k = K;
    in.dsa_kv_row_bytes = kKvRowBytes;
    in.mtp_idx_k_row_bytes = kIdxRowBytes;
    in.hidden_dim = 3072; // NemoChonk cfg_.dim (matches ZAI §1.1 to 6 decimals)
    in.vocab_size = 129280;
    in.verify_buf_rows = 8;
    in.zerosync_bridge_active = false;
    in.slack_floor_bytes = kZaiTableSlackFloor128MiB;
    return in;
}

void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    bool found = false;
    for (const auto& s : specs) {
        if (std::strcmp(s.name, "NEFON_W49A_BATCH_DECODE") == 0) {
            found = true;
            check(std::strcmp(s.default_value, "0") == 0, "NEFON_W49A_BATCH_DECODE default must be '0'");
            check(s.type == hf::settings::Type::Bool, "NEFON_W49A_BATCH_DECODE must be Bool");
        }
    }
    check(found, "NEFON_W49A_BATCH_DECODE registered in settings_registry.hpp");
}

void test_vram_budget_table() {
    // 1. Base, WY=0, B=2 or B=4, K=0 -> +79.304932 MiB total device delta (79.303711 pre-hot + 0.001221 pkt)
    for (int B : {2, 4}) {
        const auto r = compute_w49a_batch_reserve(base_input(B, 0, false, false, 0));
        check_near_mib(r.pre_hot_ring_delta_bytes, 79.303711, 0.001, "Base K=0 pre_hot_ring");
        check(r.pre_hot_wy_delta_bytes == 0, "Base K=0 pre_hot_wy == 0");
        check(r.post_hot_dig_delta_bytes == 0, "Base K=0 post_hot_dig == 0");
        check_near_mib(r.total_device_delta_bytes, 79.304932, 0.001, "Base K=0 total_device");
        const size_t free_after_pre = kB1ArenaFreeBeforeHot - r.pre_hot_arena_delta_bytes;
        const size_t hot_524k_bytes = 524288ULL * kIdxRowBytes * kNumIdxLayers;
        const size_t slack_524k = free_after_pre - kExpertReserveBytes - kStep5ReserveBytes - hot_524k_bytes;
        check_near_mib(slack_524k, 29.396289, 0.01, "Base K=0 slack@524K");

        bool shortfall = false;
        const int trimmed = arm_hot_vram_tier_tokens_for_batch(
            kMaxSeq8M, 524288, B, free_after_pre, kExpertReserveBytes, kStep5ReserveBytes,
            r.post_hot_dig_delta_bytes, kZaiTableSlackFloor128MiB,
            kIdxRowBytes, kKvRowBytes, kNumIdxLayers, kNumDsaLayers,
            512ULL << 20, 8ULL << 30, /*batch_slab_mode=*/false, shortfall);
        check(!shortfall, "Base K=0 no shortfall");
        check(trimmed == 262144, "Base K=0 auto-trims 524288 -> 262144 for 128 MiB slack");
        const size_t hot_trim_bytes = size_t(trimmed) * kIdxRowBytes * kNumIdxLayers;
        const size_t slack_after_trim = free_after_pre - kExpertReserveBytes - kStep5ReserveBytes - hot_trim_bytes;
        check(slack_after_trim >= kZaiTableSlackFloor128MiB, "Base K=0 slack >= 128 MiB after trim");
        check_near_mib(slack_after_trim, 173.396289, 0.01, "Base K=0 slack@262K");
    }

    // 2. V4, WY=0, B=4, K=0 -> +101.007324 MiB total device delta
    {
        const auto r = compute_w49a_batch_reserve(base_input(4, 0, true, false, 0));
        check_near_mib(r.pre_hot_ring_delta_bytes, 79.303711, 0.001, "V4 K=0 pre_hot_ring");
        check_near_mib(r.outside_v4_m2_delta_bytes, 21.702393, 0.001, "V4 K=0 outside_v4_m2");
        check_near_mib(r.total_device_delta_bytes, 101.007324, 0.001, "V4 K=0 total_device");
    }

    // 3. V4, WY=1, B=4, K=0 -> +116.507813 MiB total device delta
    {
        const auto r = compute_w49a_batch_reserve(base_input(4, 0, true, true, kWyM4Bytes));
        check_near_mib(r.pre_hot_arena_delta_bytes, 94.804199, 0.002, "V4 WY=1 K=0 pre_hot_arena");
        check_near_mib(r.total_device_delta_bytes, 116.507813, 0.002, "V4 WY=1 K=0 total_device");
    }

    // 4. V4, WY=0, B=2, K=1 -> +103.762177 MiB (within 0.25 MiB for conservative ctrl struct bound)
    {
        const auto r = compute_w49a_batch_reserve(base_input(2, 1, true, false, 0));
        check_near_mib(r.post_hot_dig_delta_bytes, 0.640625, 0.001, "B=2 K=1 post_hot_dig");
        check_near_mib(r.total_device_delta_bytes, 103.762177, 0.002, "V4 B=2 K=1 WY=0 total_device");
        const size_t free_after_pre = kB1ArenaFreeBeforeHot - r.pre_hot_arena_delta_bytes;
        bool shortfall = false;
        const int trimmed = arm_hot_vram_tier_tokens_for_batch(
            kMaxSeq8M, 524288, 2, free_after_pre, kExpertReserveBytes, kStep5ReserveBytes,
            r.post_hot_dig_delta_bytes, kZaiTableSlackFloor128MiB,
            kIdxRowBytes, kKvRowBytes, kNumIdxLayers, kNumDsaLayers,
            512ULL << 20, 8ULL << 30, false, shortfall);
        check(!shortfall && trimmed == 262144, "V4 B=2 K=1 WY=0 trims to 262144");
        const size_t slack = free_after_pre - kExpertReserveBytes - kStep5ReserveBytes -
                             r.post_hot_dig_delta_bytes - size_t(trimmed) * kIdxRowBytes * kNumIdxLayers;
        check_near_mib(slack, 172.755664, 0.01, "V4 B=2 K=1 slack@262K");
    }

    // 5. V4, WY=1, B=4, K=1 -> +122.657196 MiB total device delta
    {
        const auto r = compute_w49a_batch_reserve(base_input(4, 1, true, true, kWyM4Bytes));
        check_near_mib(r.post_hot_dig_delta_bytes, 1.921875, 0.001, "B=4 K=1 post_hot_dig");
        check_near_mib(r.total_device_delta_bytes, 122.657196, 0.002, "V4 B=4 K=1 WY=1 total_device");
        const size_t free_after_pre = kB1ArenaFreeBeforeHot - r.pre_hot_arena_delta_bytes;
        bool shortfall = false;
        const int trimmed = arm_hot_vram_tier_tokens_for_batch(
            kMaxSeq8M, 524288, 4, free_after_pre, kExpertReserveBytes, kStep5ReserveBytes,
            r.post_hot_dig_delta_bytes, kZaiTableSlackFloor128MiB,
            kIdxRowBytes, kKvRowBytes, kNumIdxLayers, kNumDsaLayers,
            512ULL << 20, 8ULL << 30, false, shortfall);
        check(!shortfall && trimmed == 262144, "V4 B=4 K=1 WY=1 trims to 262144");
        const size_t slack = free_after_pre - kExpertReserveBytes - kStep5ReserveBytes -
                             r.post_hot_dig_delta_bytes - size_t(trimmed) * kIdxRowBytes * kNumIdxLayers;
        check_near_mib(slack, 155.973926, 0.01, "V4 B=4 K=1 slack@262K");
    }

    // 6. V4, WY=1, B=4, K=2 -> negative slack @524K (-3.579 MiB), trims cleanly to 262,144 (+140.42 MiB slack)
    {
        const auto r = compute_w49a_batch_reserve(base_input(4, 2, true, true, kWyM8Bytes));
        check_near_mib(r.pre_hot_arena_delta_bytes, 110.357178, 0.002, "V4 B=4 K=2 pre_hot_arena");
        const size_t free_after_pre = kB1ArenaFreeBeforeHot - r.pre_hot_arena_delta_bytes;
        const size_t need_524k = kExpertReserveBytes + kStep5ReserveBytes +
                                 r.post_hot_dig_delta_bytes + 524288ULL * kIdxRowBytes * kNumIdxLayers;
        check(need_524k > free_after_pre, "V4 B=4 K=2 @524K has negative slack");
        const double deficit_mib = double(need_524k - free_after_pre) / kMiB;
        check(std::fabs(deficit_mib - 3.579) < 0.02, "V4 B=4 K=2 @524K deficit ~3.579 MiB");

        bool shortfall = false;
        const int trimmed = arm_hot_vram_tier_tokens_for_batch(
            kMaxSeq8M, 524288, 4, free_after_pre, kExpertReserveBytes, kStep5ReserveBytes,
            r.post_hot_dig_delta_bytes, kZaiTableSlackFloor128MiB,
            kIdxRowBytes, kKvRowBytes, kNumIdxLayers, kNumDsaLayers,
            512ULL << 20, 8ULL << 30, false, shortfall);
        check(!shortfall && trimmed == 262144, "V4 B=4 K=2 trims 524288 -> 262144");
        const size_t slack = free_after_pre - kExpertReserveBytes - kStep5ReserveBytes -
                             r.post_hot_dig_delta_bytes - size_t(trimmed) * kIdxRowBytes * kNumIdxLayers;
        check_near_mib(slack, 140.421, 0.02, "V4 B=4 K=2 slack@262K");
    }

    // 7. V4, WY=1, B=2, K=3 check
    {
        const auto r = compute_w49a_batch_reserve(base_input(2, 3, true, true, kWyM6Bytes));
        check_near_mib(r.pre_hot_arena_delta_bytes, 102.578369, 0.002, "V4 B=2 K=3 WY=1 pre_hot_arena");
    }

    // 8. Fail-closed shortfall: NEVER trim experts!
    {
        bool shortfall = false;
        const int got = arm_hot_vram_tier_tokens_for_batch(
            kMaxSeq8M, 262144, 4, kExpertReserveBytes + kStep5ReserveBytes + (64ULL << 20),
            kExpertReserveBytes, kStep5ReserveBytes, 0ULL, kZaiTableSlackFloor128MiB,
            kIdxRowBytes, kKvRowBytes, kNumIdxLayers, kNumDsaLayers,
            512ULL << 20, 8ULL << 30, false, shortfall);
        check(shortfall && got == 0, "Fail-closed shortfall when arena cannot cover 100% experts + 128 MiB slack");
        // Wave-83 P0 #4B: lowered default slack floors (32 MiB for K=0, 48 MiB for K>=1).
        check(kW49aBatchSlackFloorBytes == (32ULL << 20), "default K=0 batch slack floor == 32 MiB");
        check(kW49aBatchSlackFloorMtpBytes == (48ULL << 20), "default K>=1 batch slack floor == 48 MiB");
        check(w49a_batch_slack_floor_bytes(0) == (32ULL << 20), "helper(K=0) == 32 MiB");
        check(w49a_batch_slack_floor_bytes(1) == (48ULL << 20), "helper(K=1) == 48 MiB");
    }
    // 9. Slab mode & B=1 return 0 without disturbing existing paths.
    {
        bool shortfall = false;
        check(arm_hot_vram_tier_tokens_for_batch(
                  kMaxSeq8M, 262144, 4, kB1ArenaFreeBeforeHot, kExpertReserveBytes, kStep5ReserveBytes,
                  0, kW49aBatchSlackFloorBytes, kIdxRowBytes, kKvRowBytes, 8, 8, 0, 8ULL << 30, true, shortfall) == 0 &&
              !shortfall, "batch_slab_mode returns 0");
        check(arm_hot_vram_tier_tokens_for_batch(
                  kMaxSeq8M, 262144, 1, kB1ArenaFreeBeforeHot, kExpertReserveBytes, kStep5ReserveBytes,
                  0, kW49aBatchSlackFloorBytes, kIdxRowBytes, kKvRowBytes, 8, 8, 0, 8ULL << 30, false, shortfall) == 0 &&
              !shortfall, "B=1 returns 0");
    }
}

void test_disjoint_4slot_partitions() {
    for (int B : {2, 3, 4}) {
        std::vector<std::pair<int, int>> pg_ranges, hot_ranges;
        for (int s = 0; s < B; ++s) {
            const auto pg = compute_w49a_slot_partition(kMaxSeq8M, B, s);
            const auto ht = compute_w49a_slot_partition(262144, B, s);
            check(pg.slot_stride > 0 && (pg.slot_stride % 256) == 0, "pageable stride 256-aligned");
            check(ht.slot_stride > 0 && (ht.slot_stride % 256) == 0, "hot stride 256-aligned");
            check(pg.end <= kMaxSeq8M, "pageable end within 8M");
            check(ht.end <= 262144, "hot end within 262144");
            for (const auto& prev : pg_ranges) {
                check(pg.end <= prev.first || pg.begin >= prev.second, "pageable slot ranges disjoint");
            }
            for (const auto& prev : hot_ranges) {
                check(ht.end <= prev.first || ht.begin >= prev.second, "hot slot ranges disjoint");
            }
            pg_ranges.push_back({pg.begin, pg.end});
            hot_ranges.push_back({ht.begin, ht.end});
        }
        if (B == 4) {
            check(pg_ranges[0].second - pg_ranges[0].first == 2097152, "B=4 pageable slot == 2M");
            check(hot_ranges[0].second - hot_ranges[0].first == 65536, "B=4 hot slot == 65536");
        }
    }
    // Check physical byte ranges for kv_8m (240 B/tok), idx_8m (72 B/tok), h_dsa_kv_hot_ (256 B/tok), d_dsa_idx_k_hot_ (72 B/tok)
    const size_t strides[] = {240, 256, 72};
    for (size_t rb : strides) {
        const auto p0 = compute_w49a_slot_partition(262144, 4, 0);
        const auto p3 = compute_w49a_slot_partition(262144, 4, 3);
        check(size_t(p0.end) * rb <= size_t(p3.begin) * rb, "byte offset separation");
        check(size_t(p3.end) * rb == 262144ULL * rb, "exact full hot pool coverage");
    }
}

void test_perm_key_and_graph_table() {
    const int32_t slots_a[4] = {0, 1, 2, 3};
    const int32_t slots_b[4] = {1, 0, 2, 3};
    const int32_t lens_short[4] = {512, 512, 512, 512};
    const int32_t lens_mix[4]   = {512, 4096, 512, 512};
    const uint64_t ka = pack_disjoint_slot_perm_key(slots_a, lens_short, 4);
    const uint64_t kb = pack_disjoint_slot_perm_key(slots_b, lens_short, 4);
    const uint64_t kc = pack_disjoint_slot_perm_key(slots_a, lens_mix, 4);
    check(ka != 0ULL && kb != 0ULL && kc != 0ULL, "perm key nonzero");
    check(ka != kb, "different slot permutation yields different graph key");
    check(ka != kc, "mixed hist11 row_len yields different graph key");

    // 16-row verify packing test
    int32_t s16[16], l16a[16], l16b[16];
    for (int i = 0; i < 16; ++i) {
        s16[i] = i % 4;
        l16a[i] = 1000;
        l16b[i] = (i == 15) ? 3000 : 1000;
    }
    check(pack_disjoint_slot_perm_key(s16, l16a, 16) != pack_disjoint_slot_perm_key(s16, l16b, 16),
          "16th packed row hist11 flips uint64_t graph key");

    // can_batch_graph truth table
    check(!w49a_batch_graph_allowed(false, 2, 0, false, false), "graph off when w49a_hot_ok=false");
    check(!w49a_batch_graph_allowed(true, 1, 0, false, false), "graph off for B=1");
    check(w49a_batch_graph_allowed(true, 2, 0, false, false), "decode graph ON B=2 K=0");
    check(w49a_batch_graph_allowed(true, 3, 0, false, false), "decode graph ON B=3 K=0");
    check(w49a_batch_graph_allowed(true, 4, 0, false, false), "decode graph ON B=4 K=0");
    check(w49a_batch_graph_allowed(true, 2, 1, false, true), "verify graph ON B=2 K=1 WY=0");
    check(!w49a_batch_graph_allowed(true, 2, 1, true, true), "verify graph OFF B=2 K=1 WY=1");
    check(!w49a_batch_graph_allowed(true, 4, 1, false, true), "verify graph OFF B=4 K=1");
    check(!w49a_batch_graph_allowed(true, 2, 2, false, true), "verify graph OFF B=2 K=2");
}

void test_engine_seam_and_default_off() {
    // Compile-time check for Track B2's exact concept seam!
    static_assert(std::is_same_v<decltype(std::declval<const hf::nemochonk::NemoChonkEngine&>().non_slab_batch_ready()), bool>);
    static_assert(noexcept(std::declval<const hf::nemochonk::NemoChonkEngine&>().non_slab_batch_ready()));
    static_assert(std::is_same_v<decltype(std::declval<const hf::nemochonk::NemoChonkEngine&>().slot_hot_vram_cap()), int>);
    static_assert(noexcept(std::declval<const hf::nemochonk::NemoChonkEngine&>().slot_hot_vram_cap()));

    // Full truth table for non_slab_batch_ready() predicate (same helper called by NemoChonkEngine).
    using hf::nemochonk::w78_t3a::w49a_non_slab_batch_ready_check;
    check(w49a_non_slab_batch_ready_check(true, true, false, 2, true, true, 262144, 131072, 4194304, true, true, true, true, false, true),
          "non_slab_batch_ready true for B=2 W49A hot");
    check(w49a_non_slab_batch_ready_check(true, true, false, 3, true, true, 262144, 87296, 2796032, true, true, true, true, false, true),
          "non_slab_batch_ready true for B=3 W49A hot");
    check(w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "non_slab_batch_ready true for B=4 W49A hot");
    // Default NEFON_W49A_BATCH_DECODE=0 -> false (no-op)
    check(!w49a_non_slab_batch_ready_check(true, false, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "non_slab_batch_ready false when NEFON_W49A_BATCH_DECODE=0");
    // Every negative condition must fail closed:
    check(!w49a_non_slab_batch_ready_check(false, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "false when uninitialized");
    check(!w49a_non_slab_batch_ready_check(true, true, true, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "false when batch_slab_mode=1");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 1, true, true, 262144, 262144, 8388608, true, true, true, true, false, true),
          "false when B=1");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 5, true, true, 262144, 52224, 1677568, true, true, true, true, false, true),
          "false when B=5");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, false, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "false when !longctx_pageable_8m_active");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, false, 262144, 65536, 2097152, true, true, true, true, false, true),
          "false when !hot_vram_tier_active");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 0, 0, 2097152, true, true, true, true, false, true),
          "false when hot_tokens=0");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 0, true, true, true, true, false, true),
          "false when pageable_slot_cap=0");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, false, true, false, true),
          "false when idx not pointing to hot");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, false, false, true),
          "false when kv not pointing to hot");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, true, true),
          "false when dsa_idx_is_host=true");
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, false),
          "false when batch_pkt null");
}

}  // namespace

int main() {
    test_settings_registry();
    test_vram_budget_table();
    test_disjoint_4slot_partitions();
    test_perm_key_and_graph_table();
    test_engine_seam_and_default_off();

    std::printf("test_w82_b24_w49a_engine_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
