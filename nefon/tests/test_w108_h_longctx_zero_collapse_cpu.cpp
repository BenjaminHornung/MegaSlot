// ============================================================================
// Wave-108H: Long-Context Zero-Collapse Standalone C++20 Unit Tests
// (0% GPU execution, ASan + UBSan clean, -Wall -Wextra -Werror)
//
// Covers all 7 root-cause fixes (H1..H7):
//   1. settings_registry.hpp uniqueness + defaults/bounds for W108H settings
//   2. H1: W49A B=4 + Native-Pin/HugePage coexistence (decoupled from UNLOCK,
//          hot_kv_aliases_pageable=false for B>1, B=2..4 slot cap preserved)
//   3. H2: 1-GiB static hugetlbfs auto-tiering (16G kv_8m + 5G idx_8m = 21x1G,
//          128M hot_kv stays on 2M, synthetic 1G smaps 262,144x PTE reduction,
//          live CPU HugePagePinnedPool + mock 0xA MTYPE_NC registration)
//   4. H3: Wave-85 GPU Pinned KV Gather vs full-prefix 68.8 MiB/layer PCIe stage
//          suppression on >65K spilled prefills + bit-exact CPU gather parity
//   5. H4: Zero-VRAM post-spill P1-C hot-alias + lazy pre-decode Dual-Zone
//          re-mirror state machine + W50 GSK 8-layer slice collision elimination
//   6. H5: Pro VII spilled hot_prefix_end=0 fix (kills 384 MiB/round H2D +
//          67,584-key dense distortion; exact full-range top-K attention parity)
//   7. H6 & H7: Pro VII prefix/tail restore truncate watermark, POSIX SHM mock
//          sidecar V4 m=1..3 query-idx reuse & hot_prefix_end=0 wire audit, and
//          393,216 smart Dual-GPU auto crossover vs explicit NEFON_PRO7_MIN_POS
// ============================================================================

#include "nemochonk_batch_unlock_policy.hpp"
#include "nemochonk_hugepage_pin.hpp"
#include "nemochonk_longctx_zero_collapse.hpp"
#include "nemochonk_prefill_kv_gather.cuh"
#include "nemochonk_pro7_ipc_client.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

// 1. Settings registry uniqueness & defaults
void test_settings_registry_w108h() {
    const auto& reg = hf::settings::registry();
    CHECK(!reg.empty());

    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* s_coexist = nullptr;
    const hf::settings::Spec* s_p1c = nullptr;
    const hf::settings::Spec* s_pro7_auto = nullptr;

    for (const auto& sp : reg) {
        CHECK(sp.name != nullptr && sp.name[0] != '\0');
        const std::string name(sp.name);
        if (!seen.insert(name).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate settings_registry key: %s\n", sp.name);
        }
        if (name == "NEFON_W49A_NATIVE_PIN_COEXIST") s_coexist = &sp;
        if (name == "NEFON_P1C_AUTO_HOT_ALIAS_WITH_REMIRROR") s_p1c = &sp;
        if (name == "NEFON_PRO7_NATIVE_AUTO_MIN_POS") s_pro7_auto = &sp;
    }
    CHECK(dupes == 0);

    CHECK(s_coexist != nullptr);
    if (s_coexist) {
        CHECK(s_coexist->type == hf::settings::Type::Bool);
        CHECK(std::string(s_coexist->default_value) == "1");
    }

    CHECK(s_p1c != nullptr);
    if (s_p1c) {
        CHECK(s_p1c->type == hf::settings::Type::Bool);
        CHECK(std::string(s_p1c->default_value) == "1");
    }

    CHECK(s_pro7_auto != nullptr);
    if (s_pro7_auto) {
        CHECK(s_pro7_auto->type == hf::settings::Type::Int);
        CHECK(std::string(s_pro7_auto->default_value) == "393216");
        CHECK(s_pro7_auto->has_range);
        CHECK(s_pro7_auto->min_value == 0.0);
        CHECK(s_pro7_auto->max_value == 8388608.0);
    }
}

// 2. H1: W49A B=4 + Native-Pin / HugePage coexistence without multi-slot unlock leakage
void test_h1_w49a_native_pin_coexistence() {
    using namespace hf::nemochonk::longctx_w108h;
    using namespace hf::nemochonk::batch_unlock;

    // Live :4481 production config: W49A B=4, !slab, UNLOCK=0, COEXIST=1 -> MUST allow native pin!
    CHECK(effective_host_pool_pin_batch_ok(
        /*batch_slab_mode=*/false, /*max_batch_slots=*/4,
        /*batch_hugepage_unlock=*/false, /*w49a_batch_decode=*/true,
        /*w49a_native_pin_coexist=*/true));
    CHECK(effective_host_pool_pin_batch_ok(false, 2, false, true, true));
    CHECK(effective_host_pool_pin_batch_ok(false, 3, false, true, true));

    // Single-slot always allowed when !slab
    CHECK(effective_host_pool_pin_batch_ok(false, 1, false, false, false));

    // Explicit disable of NEFON_W49A_NATIVE_PIN_COEXIST=0 reverts cleanly to legacy false
    CHECK(!effective_host_pool_pin_batch_ok(false, 4, false, true, false));

    // Fail-closed boundaries: slab mode, non-W49A multi-slot without UNLOCK, or >4 slots
    CHECK(!effective_host_pool_pin_batch_ok(true, 1, true, true, true));
    CHECK(!effective_host_pool_pin_batch_ok(true, 4, true, true, true));
    CHECK(!effective_host_pool_pin_batch_ok(false, 4, false, false, true));
    CHECK(!effective_host_pool_pin_batch_ok(false, 5, false, true, true));

    // Explicit Wave-99 UNLOCK=1 still works
    CHECK(effective_host_pool_pin_batch_ok(false, 4, true, false, false));

    // hot_kv zero-copy alias onto kv_8m MUST stay false for B=2..4 so W108-E's
    // try_rearm_hot_vram_for_batch keeps disjoint hot_kv vs solo kv_8m storage!
    CHECK(can_alias_hot_kv_onto_pageable(/*hot_hp_ok=*/true, /*max_batch_slots=*/1, /*kv_valid=*/true));
    CHECK(!can_alias_hot_kv_onto_pageable(/*hot_hp_ok=*/true, /*max_batch_slots=*/2, /*kv_valid=*/true));
    CHECK(!can_alias_hot_kv_onto_pageable(/*hot_hp_ok=*/true, /*max_batch_slots=*/4, /*kv_valid=*/true));
    CHECK(!can_alias_hot_kv_onto_pageable(/*hot_hp_ok=*/false, /*max_batch_slots=*/1, /*kv_valid=*/true));

    // Verify B=4 slot admission cap remains strictly 16,384 when NEFON_BATCH_HUGEPAGE_AND_UNLOCK=0,
    // even while host pools are 1G/2M native-pinned!
    BatchSlotCapInput cap_in{};
    cap_in.unlock_enabled = false;
    cap_in.requested_max_slot_tokens = 262144;
    cap_in.max_batch_slots = 4;
    cap_in.hot_vram_tier_tokens = 65536;
    cap_in.pageable_slot_cap = 2097152;
    cap_in.hugepage_host_backing_ready = true;
    const auto cap_dec = plan_batch_slot_token_cap(cap_in);
    CHECK(cap_dec.ok);
    CHECK(cap_dec.clamp_reason == SlotCapClampReason::UnlockDisabledLegacy);
    CHECK(cap_dec.effective_slot_tokens == 16384);
    CHECK(cap_dec.host_overflow_slot_tokens == 0);
}

// 3. H2: 1-GiB HugePage auto-tiering (21x1G = 16G + 5G) + synthetic smaps + pool lifecycle
void test_h2_1gib_hugepage_tiering() {
    using namespace hf::nemochonk::hugepage_pin;
    using namespace hf::nemochonk::longctx_w108h;

    CHECK(kHugePage1GiB == (1ULL << 30));
    CHECK(kPagesPer1GiB == 262144ULL);
    CHECK(align_up_1gib(1) == kHugePage1GiB);
    CHECK(align_up_1gib(16ULL << 30) == (16ULL << 30));
    CHECK(align_up_1gib((9ULL << 29)) == (5ULL << 30)); // 4.5 GiB -> 5.0 GiB (5 x 1G)
    CHECK(is_1gib_aligned(static_cast<uintptr_t>(16ULL << 30)));
    CHECK(!is_1gib_aligned(static_cast<uintptr_t>((16ULL << 30) + kHugePage2MiB)));
    CHECK(std::string(backing_mode_name(BackingMode::HugeTlb1GiB)) == "hugetlb_1g");

    // Simulate exact 21 x 1G reservation across kv_8m (16.0 GiB), idx_8m (4.5 GiB), hot_kv (128 MiB):
    uint64_t free_1g = 21;
    // Even if hot_kv (128 MiB) were checked first, < 512 MiB MUST NOT claim a 1G page!
    CHECK(!should_try_auto_1gib_hugetlb(128ULL << 20, free_1g));
    CHECK(!should_try_auto_1gib_hugetlb(32ULL << 20, free_1g));

    // kv_8m = 16.0 GiB claims 16 x 1G -> 5 free remaining
    CHECK(should_try_auto_1gib_hugetlb(16ULL << 30, free_1g));
    free_1g -= 16;
    CHECK(free_1g == 5);

    // idx_8m = 4.5 GiB aligns up to 5.0 GiB -> claims remaining 5 x 1G -> 0 free remaining!
    CHECK(should_try_auto_1gib_hugetlb(9ULL << 29, free_1g));
    free_1g -= 5;
    CHECK(free_1g == 0);

    // Insufficient 1G pages falls back cleanly to 2M HugeTLB / 2M THP
    CHECK(!should_try_auto_1gib_hugetlb(9ULL << 29, 4));

    // Synthetic /proc/self/smaps verification for a 16-GiB 1-GiB hugetlbfs VMA:
    const char* synthetic_1g_smaps =
        "7f0000000000-7f0400000000 rw-p 00000000 00:0e 12345 /anon_hugepage (deleted)\n"
        "Size:           16777216 kB\n"
        "KernelPageSize:  1048576 kB\n"
        "MMUPageSize:     1048576 kB\n"
        "Rss:            16777216 kB\n"
        "Anonymous:             0 kB\n"
        "AnonHugePages:         0 kB\n"
        "Private_Hugetlb: 16777216 kB\n"
        "Shared_Hugetlb:        0 kB\n"
        "VmFlags: rd wr mr mw me de ht dc dd\n";
    std::istringstream iss(synthetic_1g_smaps);
    const auto rep = parse_smaps_stream(iss, 0x7f0000000000ULL, 0x7f0400000000ULL);
    CHECK(rep.parsed);
    CHECK(rep.matched_vmas == 1);
    CHECK(rep.min_kernel_page_size_bytes == kHugePage1GiB);
    CHECK(rep.huge_backed_bytes() == (16ULL << 30));
    CHECK(rep.huge_coverage_ratio() == 1.0);
    CHECK(rep.has_vmflag_ht);
    CHECK(rep.estimated_gpu_pte_count() == 16ULL);
    CHECK(rep.baseline_4k_pte_count() == 4194304ULL);

    // Live CPU allocation (< 512 MiB so it stays on 2M THP/BasePages without touching host 1G pool)
    // + dependency-injected AMD HIP 0xA (Mapped | CoarseGrained = MTYPE_NC) pin/unpin lifecycle:
    HugePagePinnedPool pool;
    AllocOptions opts{};
    opts.policy = HugePagePolicy::ThpOnly;
    opts.touch_mode = TouchMode::Stride2MiB;
    opts.touch_threads = 2;
    const auto ar = pool.allocate(8ULL << 20, opts);
    CHECK(ar.ok);
    CHECK(pool.valid());
    CHECK(pool.is_host_2mib_aligned());
    CHECK(pool.mapped_bytes() == (8ULL << 20));

    unsigned int seen_flags = 0;
    int unreg_calls = 0;
    const auto pr = pool.pin_with_callbacks(
        /*noncoherent=*/true, /*portable=*/false, /*is_amd_hip=*/true,
        [&](void* hptr, size_t bytes, unsigned int flags, void** out_dptr) -> int {
            seen_flags = flags;
            CHECK(bytes == (8ULL << 20));
            *out_dptr = hptr;
            return 0;
        },
        [&](void*) -> int {
            ++unreg_calls;
            return 0;
        });
    CHECK(pr.ok);
    CHECK(pr.noncoherent_active);
    CHECK(seen_flags == (kHipHostRegisterMapped | kHipExtHostRegisterCoarseGrained)); // 0xA
    pool.release();
    CHECK(unreg_calls == 1);
    CHECK(!pool.valid());
}

// 4. H3: Spilled Prefill GPU Pinned KV Gather vs Full-Prefix Staging + Bit-Exact Gather
void test_h3_spilled_prefill_gpu_pinned_kv_gather() {
    using namespace hf::nemochonk::longctx_w108h;
    using namespace hf::nemochonk::w85_prefill_kv_gather;

    constexpr size_t kScratchBytes = (92ULL << 20) + (512ULL << 10); // 92.5 MiB
    constexpr size_t kKvRowBytes = 256;
    constexpr int kTopK = 2048;

    // Across every spilled context length (65,536 .. 6.20M) at M=64..2048:
    for (int total_pos : {65536, 100000, 148000, 268730, 330000, 378880, 524288, 2097152}) {
        for (int M : {64, 256, 512, 1024, 2048}) {
            const int sub_m = dsa_pfg_max_sub_m(total_pos, kTopK, kKvRowBytes, kScratchBytes);
            CHECK(sub_m > 0);
            CHECK(should_prefer_gpu_pinned_kv_gather_over_full_stage(
                /*pfg_enabled=*/true, /*kv_native=*/true, /*sparse_all_rows=*/true,
                /*dsa_use_dpos=*/false, /*is_batch_pkt=*/false, /*has_scratch_bf16=*/true,
                M, total_pos, kTopK, sub_m));
        }
    }

    // Pre-spill (<65K), decode (M<=8), unpinned (!kv_native), or disabled PFG must return false:
    const int sub_m_32k = dsa_pfg_max_sub_m(32768, kTopK, kKvRowBytes, kScratchBytes);
    CHECK(!should_prefer_gpu_pinned_kv_gather_over_full_stage(
        true, true, true, false, false, true, 1024, 32768, kTopK, sub_m_32k));
    const int sub_m_268k = dsa_pfg_max_sub_m(268730, kTopK, kKvRowBytes, kScratchBytes);
    CHECK(!should_prefer_gpu_pinned_kv_gather_over_full_stage(
        true, true, true, false, false, true, 4, 268730, kTopK, sub_m_268k));
    CHECK(!should_prefer_gpu_pinned_kv_gather_over_full_stage(
        true, false, true, false, false, true, 1024, 268730, kTopK, sub_m_268k));
    CHECK(!should_prefer_gpu_pinned_kv_gather_over_full_stage(
        false, true, true, false, false, true, 1024, 268730, kTopK, sub_m_268k));

    // Bit-exact CPU reference gather verification (including fail-closed when !kv_native_pinned):
    constexpr int kSimTotalPos = 4096;
    constexpr int kSimM = 16;
    constexpr int kSimTopK = 32;
    constexpr size_t kSimRowBytes = 256;
    std::vector<uint8_t> host_kv(static_cast<size_t>(kSimTotalPos) * kSimRowBytes);
    for (size_t i = 0; i < host_kv.size(); ++i) {
        host_kv[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    std::vector<int32_t> raw_topk(static_cast<size_t>(kSimM * kSimTopK));
    std::vector<int32_t> counts(static_cast<size_t>(kSimM), kSimTopK);
    for (int m = 0; m < kSimM; ++m) {
        for (int k = 0; k < kSimTopK; ++k) {
            raw_topk[static_cast<size_t>(m * kSimTopK + k)] =
                (k < 16) ? k : ((m * 19 + k * 97) % (kSimTotalPos - kSimM + m));
        }
    }

    const auto fail_unpinned = w85_pfg_gather_emulate_cpu(
        /*kv_native_pinned=*/false, host_kv.data(), nullptr, 0, 0,
        raw_topk.data(), counts.data(),
        kSimTotalPos - kSimM, kSimM, kSimTopK, kSimRowBytes, 4ULL << 20);
    CHECK(!fail_unpinned.ok);

    const auto emu = w85_pfg_gather_emulate_cpu(
        /*kv_native_pinned=*/true, host_kv.data(), nullptr, 0, 0,
        raw_topk.data(), counts.data(),
        kSimTotalPos - kSimM, kSimM, kSimTopK, kSimRowBytes, 4ULL << 20);
    CHECK(emu.ok);
    const int unique_count = static_cast<int>(emu.unique_pos.size());
    CHECK(unique_count > 0 && unique_count < kSimM * kSimTopK);
    for (int m = 0; m < kSimM; ++m) {
        for (int k = 0; k < kSimTopK; ++k) {
            const int orig_row = raw_topk[static_cast<size_t>(m * kSimTopK + k)];
            const int new_row = emu.remapped_topk[static_cast<size_t>(m * kSimTopK + k)];
            CHECK(new_row >= 0 && new_row < unique_count);
            CHECK(std::memcmp(
                      host_kv.data() + static_cast<size_t>(orig_row) * kSimRowBytes,
                      emu.compact_kv.data() + static_cast<size_t>(new_row) * kSimRowBytes,
                      kSimRowBytes) == 0);
        }
    }
}

// 5. H4: P1-C Zero-VRAM Hot-Alias + Lazy Pre-Decode Dual-Zone Re-Mirror + W50 GSK 8-Layer Slots
void test_h4_p1c_hot_alias_remirror_and_gsk_slots() {
    using namespace hf::nemochonk::longctx_w108h;

    // Auto hot-alias activates post-spill when outside-arena d_vram_idx_slab_ is absent (0 MiB):
    CHECK(should_enable_p1c_hot_alias(
        /*explicit_hot_alias_flag=*/false,
        /*explicit_hot_alias_env_forced_off=*/false,
        /*auto_hot_alias_with_remirror=*/true,
        /*has_dedicated_vram_idx_slab=*/false,
        /*hot_vram_tier_spilled=*/true,
        /*rqbalsa18_morphed=*/false));

    // When dedicated outside-arena slab exists, auto hot-alias yields to it (preserving Dual-Zone untouched):
    CHECK(!should_enable_p1c_hot_alias(false, false, true, /*has_dedicated=*/true, true, false));

    // Explicit NEFON_IDX_VRAM_SLAB_HOT_ALIAS=0 in env forces hot-alias OFF:
    CHECK(!should_enable_p1c_hot_alias(false, /*forced_off=*/true, true, false, true, false));

    // Never alias over morphed 18 B/row RqBalsa18 sketches or pre-spill hot tier:
    CHECK(!should_enable_p1c_hot_alias(true, false, true, false, true, /*rqbalsa18=*/true));
    CHECK(!should_enable_p1c_hot_alias(true, false, true, false, /*spilled=*/false, false));

    // Lazy Dual-Zone re-mirror stays 0 during multi-chunk prefill (is_decode_step=false)
    // and fires exact min(cur_pos, 65536) rows on the very first decode step:
    CHECK(compute_dual_zone_remirror_rows(
              /*dirtied=*/true, /*is_decode=*/false, /*spilled=*/true, /*rq18=*/false,
              /*dz=*/true, /*idx_native=*/true, /*idx_i4=*/true, 268730, 65536) == 0);
    CHECK(compute_dual_zone_remirror_rows(
              /*dirtied=*/true, /*is_decode=*/true, /*spilled=*/true, /*rq18=*/false,
              /*dz=*/true, /*idx_native=*/true, /*idx_i4=*/true, 268730, 65536) == 65536);
    CHECK(compute_dual_zone_remirror_rows(
              /*dirtied=*/true, /*is_decode=*/true, /*spilled=*/true, /*rq18=*/false,
              /*dz=*/true, /*idx_native=*/true, /*idx_i4=*/true, 40000, 65536) == 40000);

    // W50 GSK 8-layer slice distribution:
    // Case A: total_rows = 180,000 <= slice_rows = 232,960 (1 slab/layer, 8 slices):
    // Every DSA layer 0..7 MUST get a unique slice (0 collisions vs legacy 8-way slot 0 collision!).
    std::unordered_set<int> single_slab_slots;
    for (int l = 0; l < 8; ++l) {
        const int sl = resolve_gsk_layer_slot(/*slab_idx=*/0, l, /*n_slices=*/8, 180000, 232960);
        CHECK(sl >= 0 && sl < 8);
        single_slab_slots.insert(sl);
    }
    CHECK(single_slab_slots.size() == 8u);

    // Case B: total_rows = 341,000 (2 slabs/layer, slice_rows = 232,960, 8 slices):
    // Consecutive layers l and l+1 have disjoint pairs {2l%8, (2l+1)%8} — 4 layers fit simultaneously!
    for (int g = 0; g < 4; ++g) {
        const int s0 = resolve_gsk_layer_slot(0, g, 8, 341000, 232960);
        const int s1 = resolve_gsk_layer_slot(1, g, 8, 341000, 232960);
        CHECK(s0 != s1);
        CHECK(s0 == 2 * g);
        CHECK(s1 == 2 * g + 1);
    }
}

// 6. H5: Pro VII Spilled hot_prefix_end = 0 Fix & Attention Fidelity Proof
void test_h5_pro7_spilled_hot_prefix_end_zero() {
    using namespace hf::nemochonk::longctx_w108h;

    // Pre-spill (hot_vram_tier_active=true, spilled=false):
    CHECK(resolve_pro7_hot_prefix_end(true, false, 32768, 65536) == 32768);
    CHECK(resolve_pro7_hot_prefix_end(true, false, 65536, 65536) == 65536);

    // Post-spill (hot_vram_tier_active=false, spilled=true): MUST be 0!
    // (KV is on host and Pro VII HBM2 already holds contiguous [0..remote_end) from row 0!)
    CHECK(resolve_pro7_hot_prefix_end(false, true, 65537, 65536) == 0);
    CHECK(resolve_pro7_hot_prefix_end(false, true, 268730, 65536) == 0);
    CHECK(resolve_pro7_hot_prefix_end(false, true, 2097152, 65536) == 0);
    CHECK(resolve_pro7_hot_prefix_end(false, true, 6200000, 65536) == 0);

    // Numeric proof: with hot_prefix_end = 0, Pro VII selects true global top-K across [0..N),
    // matching local XTX exact top-K bit-for-bit, whereas the old hot_prefix_end = 65,536 bug
    // forced dense attention over 65,536 low-score tokens + 2,048 tail tokens (67,584 keys!),
    // diluting attention mass with 63,000+ background tokens AND wasting 384 MiB/round PCIe H2D.
    constexpr int kN = 512;
    constexpr int kHot = 256;
    constexpr int kTop = 16;
    std::vector<float> scores(kN, -2.0f);
    std::vector<float> values(kN, 0.1f);
    scores[10] = 6.0f;
    values[10] = 10.0f;
    scores[400] = 5.5f;
    values[400] = 8.0f;

    std::vector<int> idx(kN);
    for (int i = 0; i < kN; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + kTop, idx.end(),
                      [&](int a, int b) { return scores[a] > scores[b]; });
    auto softmax_avg = [&](const std::vector<int>& sel) {
        float m = -1e30f;
        for (int i : sel) m = std::max(m, scores[i]);
        double num = 0.0, den = 0.0;
        for (int i : sel) {
            const double w = std::exp(static_cast<double>(scores[i] - m));
            num += w * static_cast<double>(values[i]);
            den += w;
        }
        return static_cast<float>(num / den);
    };
    const std::vector<int> exact_topk(idx.begin(), idx.begin() + kTop);
    const float gt_out = softmax_avg(exact_topk);

    const int fixed_hot_end = resolve_pro7_hot_prefix_end(false, true, kN, kHot);
    CHECK(fixed_hot_end == 0);
    std::vector<int> pro7_idx;
    for (int i = fixed_hot_end; i < kN; ++i) pro7_idx.push_back(i);
    std::partial_sort(pro7_idx.begin(), pro7_idx.begin() + kTop, pro7_idx.end(),
                      [&](int a, int b) { return scores[a] > scores[b]; });
    pro7_idx.resize(kTop);
    const float pro7_fixed_out = softmax_avg(pro7_idx);
    CHECK(std::fabs(pro7_fixed_out - gt_out) == 0.0f); // 0-ULP exact match!
}

// Mock SHM sidecar using the exact Pro7ShmLayout ring ABI
struct MockPro7ShmSidecar {
    std::string path;
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes;
    hf::pro7_sidecar::Pro7ShmHeader* hdr = nullptr;
    hf::pro7_sidecar::Pro7CmdRing* cmd_ring = nullptr;
    hf::pro7_sidecar::Pro7RspRing* rsp_ring = nullptr;
    uint8_t* qo_slab = nullptr;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> reset_or_trunc_count{0};
    std::atomic<uint32_t> last_reset_past_len{999999u};
    std::atomic<uint32_t> decode_count{0};
    std::atomic<uint32_t> nonzero_hot_prefix_count{0};
    std::thread srv;

    bool start() {
        path = "/dev/shm/megaslot_w108h_test_" + std::to_string(::getpid()) + "_" +
               std::to_string(reinterpret_cast<uintptr_t>(this));
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) return false;
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) return false;
        ptr = static_cast<uint8_t*>(p);
        std::memset(ptr, 0, bytes);

        hdr = reinterpret_cast<hf::pro7_sidecar::Pro7ShmHeader*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kHeaderOffset);
        cmd_ring = reinterpret_cast<hf::pro7_sidecar::Pro7CmdRing*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kCmdRingOffset);
        rsp_ring = reinterpret_cast<hf::pro7_sidecar::Pro7RspRing*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kRspRingOffset);
        qo_slab = ptr + hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset;

        hdr->magic0 = hf::pro7_sidecar::kShmMagic0;
        hdr->magic1 = hf::pro7_sidecar::kShmMagic1;
        hdr->abi_ver = hf::pro7_sidecar::kShmAbiVer;
        hdr->arena_bytes = 16ull * hf::pro7_sidecar::kGiB;
        hdr->max_ctx = 6200000ull;
        hdr->k_pro = 0u;
        hdr->shutdown_flag.store(0u, std::memory_order_release);
        hdr->ready_flag.store(1u, std::memory_order_release);

        srv = std::thread([this]() { run(); });
        return true;
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        if (hdr) hdr->shutdown_flag.store(1u, std::memory_order_release);
        if (srv.joinable()) srv.join();
        if (ptr) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
        }
        hdr = nullptr;
        cmd_ring = nullptr;
        rsp_ring = nullptr;
        qo_slab = nullptr;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!path.empty()) {
            ::unlink(path.c_str());
            path.clear();
        }
    }

    ~MockPro7ShmSidecar() { shutdown(); }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            hf::pro7_sidecar::Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::yield();
                continue;
            }
            hf::pro7_sidecar::Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.layer = cmd.layer;
            rsp.payload_offset = cmd.payload_offset;
            rsp.aux = cmd.aux;
            rsp.status = static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok);

            const auto op = static_cast<hf::pro7_sidecar::Pro7Opcode>(cmd.opcode);
            if (op == hf::pro7_sidecar::Pro7Opcode::PingRttBench) {
                rsp.payload_bytes = cmd.payload_bytes;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::AppendKvChunk) {
                rsp.payload_bytes = 0u;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::ResetSeq) {
                reset_or_trunc_count.fetch_add(1u, std::memory_order_relaxed);
                last_reset_past_len.store(cmd.past_len, std::memory_order_relaxed);
                rsp.payload_bytes = 0u;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep) {
                decode_count.fetch_add(1u, std::memory_order_relaxed);
                if (cmd.aux != 0u || (cmd.flags & hf::pro7_sidecar::kPro7FlagHotPrefix) != 0u) {
                    nonzero_hot_prefix_count.fetch_add(1u, std::memory_order_relaxed);
                }
                const uint32_t M = cmd.n_tokens;
                const uint8_t* req_ptr = qo_slab + cmd.payload_offset;
                const uint8_t* src_qa = req_ptr;
                const uint8_t* src_qi = src_qa + hf::pro7_sidecar::decode_q_attn_bytes(M);
                const uint8_t* src_wp = src_qi + hf::pro7_sidecar::decode_q_idx_bytes(M);
                uint16_t qa0_h = 0, qi0_h = 0;
                float wp0 = 0.0f;
                std::memcpy(&qa0_h, src_qa, sizeof(uint16_t));
                std::memcpy(&qi0_h, src_qi, sizeof(uint16_t));
                std::memcpy(&wp0, src_wp, sizeof(float));
                const float out_val =
                    hf::pro7_sidecar::pro7_fp16_to_f32(qa0_h) * 0.5f +
                    hf::pro7_sidecar::pro7_fp16_to_f32(qi0_h) * 0.25f + wp0;
                const uint16_t out_h = hf::pro7_sidecar::pro7_f32_to_fp16(out_val);

                const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
                uint8_t* out = qo_slab + cmd.payload_offset;
                for (size_t i = 0; i < static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim; ++i) {
                    std::memcpy(out + i * sizeof(uint16_t), &out_h, sizeof(uint16_t));
                }
                const float lse_val = 1.25f;
                const size_t lse_off = static_cast<size_t>(hf::pro7_sidecar::decode_attn_out_bytes(M));
                for (size_t i = 0; i < static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads; ++i) {
                    std::memcpy(out + lse_off + i * sizeof(float), &lse_val, sizeof(float));
                }
                rsp.payload_bytes = static_cast<uint32_t>(rsp_bytes);
            }
            hf::pro7_sidecar::sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    }
};

// 7. H6 & H7: Pro VII Restore Truncate Watermark, POSIX SHM Mock Sidecar Loopback, & 393K Crossover
void test_h6_h7_pro7_restore_v4_reuse_and_crossover() {
    using namespace hf::nemochonk::longctx_w108h;
    using namespace hf::nemochonk::pro7_ipc;
    using namespace hf::pro7_sidecar;

    // H6a: Restore truncate watermark math
    CHECK(compute_pro7_valid_prefix_on_restore(200000, -1, 256, -1) == 200000);
    CHECK(compute_pro7_valid_prefix_on_restore(200000, 120, 256, -1) == 30720);
    CHECK(compute_pro7_valid_prefix_on_restore(200000, 0, 256, -1) == 0);
    CHECK(compute_pro7_valid_prefix_on_restore(102437, -1, 256, 102400) == 102400);
    CHECK(compute_pro7_valid_prefix_on_restore(102437, 100, 256, 102400) == 25600);

    // H7: Smart Dual-GPU Auto Crossover
    CHECK(resolve_pro7_effective_min_pos(0, 65536, 0, 2048, /*native_whole_ready=*/true) == 393216);
    CHECK(resolve_pro7_effective_min_pos(0, 524288, 0, 2048, /*native_whole_ready=*/true) == 524288);
    CHECK(resolve_pro7_effective_min_pos(0, 65536, 0, 2048, /*native_whole_ready=*/false) == 65536);
    CHECK(resolve_pro7_effective_min_pos(65536, 65536, 0, 2048, /*native_whole_ready=*/true) == 65536);
    CHECK(resolve_pro7_effective_min_pos(131072, 65536, 0, 2048, /*native_whole_ready=*/true) == 131072);
    CHECK(resolve_pro7_effective_min_pos(0, 65536, 0, 2048, /*native_whole_ready=*/true, /*floor=*/0) == 65536);

    // Real POSIX SHM mock sidecar loopback verifying TruncateSeq + V4 m=1..3 attend RPCs with hot_prefix_end=0:
    MockPro7ShmSidecar mock;
    CHECK(mock.start());
    if (!mock.ptr) return;

    Pro7IpcClient client;
    CHECK(client.connect(mock.path, 500));
    CHECK(client.reset_sequence());
    CHECK(mock.last_reset_past_len.load() == 0u);

    std::vector<uint8_t> kv_row(256, 0x2Au);
    std::vector<uint8_t> idx_row(kIdxI4RowBytes, 0x11u);
    CHECK(client.append_kv_rows(0, 0, 1, kv_row.data(), idx_row.data(), 256));

    // Simulate V4 m=1 -> stash q_idx/w_proj -> m=2 reuse with hot_prefix_end = 0 @ 400,004 (>393K):
    constexpr uint32_t M = 4;
    std::vector<float> q_attn_m1(M * kQHeads * kHeadDim, 2.0f);
    std::vector<float> q_attn_m2(M * kQHeads * kHeadDim, 4.0f);
    std::vector<float> q_idx_m1(M * kIdxHeads * kIdxDim, 8.0f);
    std::vector<float> w_proj_m1(M * kIdxHeads, 0.5f);
    std::vector<float> o_m1(M * kQHeads * kHeadDim, 0.0f);
    std::vector<float> o_m2(M * kQHeads * kHeadDim, 0.0f);
    std::vector<float> lse(M * kQHeads, 0.0f);

    const int hot_end = resolve_pro7_hot_prefix_end(false, true, 400000, 65536);
    CHECK(hot_end == 0);
    CHECK(client.attend_remote_dsa(
        0, M, q_attn_m1.data(), w_proj_m1.data(), 400004,
        o_m1.data(), lse.data(), q_idx_m1.data(), 2048,
        static_cast<uint32_t>(hot_end), kPro7FlagBox64 | kPro7FlagCausal));
    CHECK(client.attend_remote_dsa(
        0, M, q_attn_m2.data(), w_proj_m1.data(), 400004,
        o_m2.data(), lse.data(), q_idx_m1.data(), 2048,
        static_cast<uint32_t>(hot_end), kPro7FlagBox64 | kPro7FlagCausal));
    CHECK(std::fabs(o_m1[0] - (2.0f * 0.5f + 8.0f * 0.25f + 0.5f)) < 1e-3f);
    CHECK(std::fabs(o_m2[0] - (4.0f * 0.5f + 8.0f * 0.25f + 0.5f)) < 1e-3f);
    CHECK(mock.decode_count.load() == 2u);
    CHECK(mock.nonzero_hot_prefix_count.load() == 0u);

    // Simulate prefix-cache restore overwriting from block 120 (pos 30,720):
    const int valid_prefix = compute_pro7_valid_prefix_on_restore(200000, 120, 256);
    CHECK(valid_prefix == 30720);
    CHECK(client.truncate_sequence(static_cast<uint32_t>(valid_prefix)));
    CHECK(mock.last_reset_past_len.load() == 30720u);

    client.disconnect(false);
    mock.shutdown();
}

} // namespace

int main() {
    test_settings_registry_w108h();
    test_h1_w49a_native_pin_coexistence();
    test_h2_1gib_hugepage_tiering();
    test_h3_spilled_prefill_gpu_pinned_kv_gather();
    test_h4_p1c_hot_alias_remirror_and_gsk_slots();
    test_h5_pro7_spilled_hot_prefix_end_zero();
    test_h6_h7_pro7_restore_v4_reuse_and_crossover();

    std::printf("[test_w108_h_longctx_zero_collapse_cpu] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
