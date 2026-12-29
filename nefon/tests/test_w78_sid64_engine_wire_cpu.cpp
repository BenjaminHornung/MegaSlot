// Wave-78 Track 3B + Wave-79 CPU-only ASan/UBSan unit & adversarial test (0% GPU, no HIP).
//
// Compiles the REAL engine policy block verbatim from include/nemochonk_engine.hpp between
// [W78_T3B_POLICY_BEGIN] and [W78_T3B_POLICY_END], plus include/nemochonk_hugepage_pin.hpp
// and include/graph_any_order.hpp.
//
// Build & run:
//   cd /home/hornung/AI/MegaSlot/nefon
//   sed -n '/\[W78_T3B_POLICY_BEGIN\]/,/\[W78_T3B_POLICY_END\]/p' include/nemochonk_engine.hpp > /tmp/w78_t3b/w78_t3b_policy_block.inc
//   g++ -std=gnu++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread -I include -I /tmp/w78_t3b tests/test_w78_sid64_engine_wire_cpu.cpp -o /tmp/w78_t3b/test_w78_sid64_engine_wire_cpu
//   /tmp/w78_t3b/test_w78_sid64_engine_wire_cpu

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "graph_any_order.hpp"
#include "nemochonk_hugepage_pin.hpp"

namespace hf {
namespace nemochonk {
namespace w78_t3b {
#include "w78_t3b_policy_block.inc"
} // namespace w78_t3b
} // namespace nemochonk
} // namespace hf

namespace {

using namespace hf::nemochonk::w78_t3b;

long g_checks = 0;
long g_fails  = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// ============================================================================
// Suite 1: D1 NEFON_DSA_DUAL_ZONE_IDX Split Math & Zero-Stale Watermark Rules
// ============================================================================
void test_dual_zone_split_and_watermarks() {
    // 1. Active post-spill Dual-Zone split
    {
        const auto dz = compute_dual_zone_split(
            /*env_dual_zone_enabled=*/true, /*idx_native_active=*/true, /*idx_int4=*/true,
            /*idx_h=*/4, /*idx_d=*/128, /*has_hot_buffer=*/true,
            /*hot_tier_tokens=*/163840, /*valid_hot_rows=*/163840,
            /*kv_row_offset=*/0, /*idx_o=*/0, /*num_idx_layers=*/8);
        check(dz.active && dz.hot_prefix_end == 163840, "D1 active at H=163,840");
    }
    // Partial spill watermark clamps strictly to valid_hot_rows < hot_tier_tokens (never reads unwritten tail!)
    {
        const auto dz = compute_dual_zone_split(
            true, true, true, 4, 128, true, 163840, 163000, 0, 7, 8);
        check(dz.active && dz.hot_prefix_end == 163000, "D1 partial watermark respected (163,000 < 163,840)");
    }
    // Over-reported watermark clamps strictly to hot_tier_tokens (never OOB past d_dsa_idx_k_hot_!)
    {
        const auto dz = compute_dual_zone_split(
            true, true, true, 4, 128, true, 163840, 999999, 0, 3, 8);
        check(dz.active && dz.hot_prefix_end == 163840, "D1 clamps hot_prefix_end <= hot_tier_tokens");
    }

    // 2. Every fail-closed condition -> pure single-zone PCIe (active == false, hot_prefix_end == 0)
    check(!compute_dual_zone_split(false, true,  true,  4, 128, true,  163840, 163840, 0, 0, 8).active, "D1 off when env=0");
    check(!compute_dual_zone_split(true,  false, true,  4, 128, true,  163840, 163840, 0, 0, 8).active, "D1 off when !idx_native");
    check(!compute_dual_zone_split(true,  true,  false, 4, 128, true,  163840, 163840, 0, 0, 8).active, "D1 off when FP8 (!idx_int4)");
    check(!compute_dual_zone_split(true,  true,  true,  8, 128, true,  163840, 163840, 0, 0, 8).active, "D1 off when idx_h != 4");
    check(!compute_dual_zone_split(true,  true,  true,  4, 64,  true,  163840, 163840, 0, 0, 8).active, "D1 off when idx_d != 128");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, false, 163840, 163840, 0, 0, 8).active, "D1 off when hot buffer null");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, true,  0,      163840, 0, 0, 8).active, "D1 off when hot_tier_tokens == 0");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, true,  163840, 0,      0, 0, 8).active, "D1 off when valid_hot_rows == 0");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, true,  163840, 163840, 1, 0, 8).active, "D1 off when kv_row_offset != 0");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, true,  163840, 163840, 0, -1, 8).active, "D1 off when idx_o < 0");
    check(!compute_dual_zone_split(true,  true,  true,  4, 128, true,  163840, 163840, 0, 8, 8).active, "D1 off when idx_o >= num_layers");

    // 3. Zero-stale watermark lifecycle transitions
    int wm = dual_zone_watermark_on_reset();
    check(wm == 0, "starts at 0");
    wm = dual_zone_watermark_on_spill(163200, 163840);
    check(wm == 163200, "spill sets exact n_rows");
    wm = dual_zone_watermark_on_truncate(wm, 200000);
    check(wm == 163200, "truncate above watermark preserves watermark");
    wm = dual_zone_watermark_on_truncate(wm, 120000);
    check(wm == 120000, "truncate below watermark clamps to new_len");
    wm = dual_zone_watermark_on_truncate(wm, 0);
    check(wm == 0, "truncate to 0 clears watermark");
    wm = dual_zone_watermark_on_spill(200000, 163840);
    check(wm == 163840, "spill clamps at hot_tier_tokens");
    wm = dual_zone_watermark_on_reset();
    check(wm == 0, "reset_sequence clears watermark to 0 (zero stale rows)");
    wm = dual_zone_watermark_on_restore(335104, /*mirrored_to_hot=*/false, 163840);
    check(wm == 0, "restore without hot mirror keeps watermark=0");
    wm = dual_zone_watermark_on_restore(335104, /*mirrored_to_hot=*/true, 163840);
    check(wm == 163840, "restore WITH hot mirror sets watermark=min(restored, H)");
    wm = dual_zone_watermark_on_restore(100000, /*mirrored_to_hot=*/true, 163840);
    check(wm == 100000, "restore < H with hot mirror sets watermark=restored");
}

// ============================================================================
// Suite 2: D2 GpuSid64 Slab Carving, Budget <= 72 MiB, RegionTable & Invalidation
// ============================================================================
void test_sid64_slab_carving_and_invalidation() {
    // 1. Slab MiB resolution (explicit env wins; sid64=1 forces 72 MiB even if hot >= 524K)
    check(resolve_vram_idx_slab_mib_with_sid64(163840, nullptr, nullptr, false) == 72, "sid64=0 hot=164K -> 72 MiB");
    check(resolve_vram_idx_slab_mib_with_sid64(524288, nullptr, nullptr, false) == 0,  "sid64=0 hot=524K -> 0 MiB (Track 3A compat)");
    check(resolve_vram_idx_slab_mib_with_sid64(1430272, nullptr, nullptr, false) == 0, "sid64=0 hot=1.43M -> 0 MiB (Track 3A compat)");
    check(resolve_vram_idx_slab_mib_with_sid64(1430272, nullptr, nullptr, true) == 72, "sid64=1 forces 72 MiB even at hot=1.43M");
    check(resolve_vram_idx_slab_mib_with_sid64(163840, "0", nullptr, true) == 0,       "explicit NEFON_IDX_VRAM_SLAB_MIB=0 overrides sid64=1 (fail-closed)");
    check(resolve_vram_idx_slab_mib_with_sid64(163840, "36", nullptr, true) == 36,     "explicit 36 MiB honored");
    check(resolve_vram_idx_slab_mib_with_sid64(163840, nullptr, "54", true) == 54,     "alias env honored");

    // 2. Exact carving inside 72 MiB (8 x 9 MiB) for L=8, topk=2048, max_seq=8M
    constexpr size_t k72MiB = 72ULL << 20;
    const Sid64SlabPlan p72 = carve_sid64_in_slab(k72MiB, /*num_layers=*/8, /*topk=*/2048, /*max_seq_len=*/8388608);
    check(p72.valid, "72 MiB slab carves validly for L=8, topk=2048, 8M");
    check(p72.prefill_bytes == (36ULL << 20), "72 MiB reserves 36 MiB lower half for p1c prefill (524K single-shot)");
    check(p72.sid64_base_off == (36ULL << 20), "sid64 starts cleanly at 36 MiB");
    check(p72.prefill_bytes + p72.sid64_used_bytes <= k72MiB, "total slab footprint strictly <= 72 MiB (0.00 MiB new VRAM)");
    check(p72.max_tokens >= 2097152, "72 MiB slab supports >= 2,097,152 tokens in GpuSid64");
    check(p72.max_tokens == p72.max_blocks * 64, "max_tokens == max_blocks * 64");

    // 3. Verify EVERY carved sub-buffer is 256B-aligned, strictly pairwise disjoint, inside [0, total_slab_bytes),
    //    and resolves/drops cleanly in hf::any_order::RegionTable!
    constexpr uintptr_t kFakeBase = 0x7F0000000000ULL;
    auto verify_disjoint_and_region_table = [&](const Sid64SlabPlan& pl, const char* tag) {
        std::vector<std::pair<size_t, size_t>> spans;
        if (pl.prefill_bytes > 0) spans.emplace_back(0ULL, pl.prefill_bytes);
        for (int l = 0; l < pl.num_layers; ++l) {
            const size_t ul = static_cast<size_t>(l);
            spans.emplace_back(pl.centroids_off + ul * pl.centroids_layer_stride, pl.centroids_layer_stride);
            spans.emplace_back(pl.meta8_off     + ul * pl.meta8_layer_stride,     pl.meta8_layer_stride);
            spans.emplace_back(pl.anc_bmax_off  + ul * pl.anc_bmax_layer_stride,  pl.anc_bmax_layer_stride);
            spans.emplace_back(pl.anc_q_off     + ul * pl.anc_q_layer_stride,     pl.anc_q_layer_stride);
            spans.emplace_back(pl.prev_topk_off + ul * pl.prev_topk_layer_stride, pl.prev_topk_layer_stride);
            spans.emplace_back(pl.ctrl_off      + ul * pl.ctrl_layer_stride,      pl.ctrl_layer_stride);
        }
        spans.emplace_back(pl.active_blocks_off, pl.active_blocks_bytes);
        spans.emplace_back(pl.warm_tau_off,      pl.warm_tau_bytes);

        std::sort(spans.begin(), spans.end());
        size_t prev_end = 0;
        hf::any_order::RegionTable rt;
        for (const auto& sp : spans) {
            check((sp.first % kSid64SubAlignBytes) == 0ULL, tag);
            check(sp.second > 0ULL && (sp.second % kSid64SubAlignBytes) == 0ULL, "sub-buffer size 256B-aligned and > 0");
            check(sp.first >= prev_end, "strictly pairwise disjoint (zero overlap)");
            check(sp.first + sp.second <= pl.total_slab_bytes, "strictly within slab bounds");
            prev_end = sp.first + sp.second;
            rt.add(reinterpret_cast<const void*>(kFakeBase + sp.first), sp.second);
        }

        // Verify ctrl[l], &ctrl[l]->active_count (+4), &ctrl[l]->overflow_flag (+8) all map to same ctrl[l] Region!
        for (int l = 0; l < pl.num_layers; ++l) {
            const uintptr_t ctrl_addr = kFakeBase + pl.ctrl_off + static_cast<size_t>(l) * pl.ctrl_layer_stride;
            hf::any_order::Region r0{}, r4{}, r8{};
            check(rt.find(reinterpret_cast<const void*>(ctrl_addr), r0), "ctrl[l] found in RegionTable");
            check(rt.find(reinterpret_cast<const void*>(ctrl_addr + 4), r4), "ctrl[l]+4 (active_count) found");
            check(rt.find(reinterpret_cast<const void*>(ctrl_addr + 8), r8), "ctrl[l]+8 (overflow_flag) found");
            check(r0.lo == r4.lo && r0.hi == r4.hi && r0.lo == r8.lo && r0.hi == r8.hi,
                  "ctrl[l], active_count, overflow_flag alias exact same Region");
        }
        // Single drop(base, total_slab_bytes) removes ALL 51 sub-regions cleanly!
        rt.drop(reinterpret_cast<const void*>(kFakeBase), pl.total_slab_bytes);
        hf::any_order::Region dummy{};
        for (const auto& sp : spans) {
            check(!rt.find(reinterpret_cast<const void*>(kFakeBase + sp.first), dummy),
                  "single drop(base, total_slab_bytes) removes all carved sub-regions");
        }
    };
    verify_disjoint_and_region_table(p72, "72 MiB alignment/disjointness");

    // 4. Sweep other slab sizes (0, 9 MiB, 18 MiB, 36 MiB, 54 MiB, 128 MiB) & smaller max_seq_len
    check(!carve_sid64_in_slab(0ULL, 8, 2048, 8388608).valid, "0-byte slab fails closed");
    check(!carve_sid64_in_slab(64ULL << 10, 8, 2048, 8388608).valid, "tiny 64 KiB slab fails closed");
    const auto p18 = carve_sid64_in_slab(18ULL << 20, 8, 2048, 8388608);
    check(p18.valid && p18.prefill_bytes == 0ULL && p18.max_tokens >= 1048576,
          "18 MiB slab dedicates full slab to Sid64 (>=1M tokens) and disables prefill clobber");
    verify_disjoint_and_region_table(p18, "18 MiB alignment/disjointness");

    const auto p36 = carve_sid64_in_slab(36ULL << 20, 8, 2048, 8388608);
    check(p36.valid && p36.prefill_bytes == (18ULL << 20) && p36.max_tokens >= 1048576,
          "36 MiB slab splits 18 MiB prefill + 18 MiB Sid64 (>=1M tokens)");
    verify_disjoint_and_region_table(p36, "36 MiB alignment/disjointness");

    const auto p512k = carve_sid64_in_slab(k72MiB, 8, 2048, 524288);
    check(p512k.valid && p512k.max_blocks == 8192 && p512k.max_tokens == 524288 &&
          p512k.sid64_used_bytes <= (9ULL << 20),
          "max_seq=512K caps max_blocks cleanly at 8,192 (<= 9 MiB)");

    // 5. Eligibility & fail-closed capacity guard + rollback/truncation invalidation rules
    check(sid64_decode_step_eligible(true, true, true, true, 4, 128, 4, 335255, 2048, p72.max_tokens, 0, 8, 0, false),
          "Sid64 eligible at 335K M=4");
    check(sid64_decode_step_eligible(true, true, true, true, 4, 128, 1, p72.max_tokens - 1, 2048, p72.max_tokens, 7, 8, 0, false),
          "Sid64 eligible right at max_tokens boundary");
    check(!sid64_decode_step_eligible(true, true, true, true, 4, 128, 1, p72.max_tokens, 2048, p72.max_tokens, 0, 8, 0, false),
          "Sid64 FAILS CLOSED when past_len + M > max_tokens (no silent truncation!)");
    check(!sid64_decode_step_eligible(true, true, true, true, 4, 128, 4, 2044, 2048, p72.max_tokens, 0, 8, 0, false),
          "Sid64 off when dense (past_len + M <= topk)");
    check(!sid64_decode_step_eligible(true, true, true, true, 4, 128, 9, 335255, 2048, p72.max_tokens, 0, 8, 0, false),
          "Sid64 off when M > 8");
    check(!sid64_decode_step_eligible(true, true, true, true, 4, 128, 4, 335255, 2048, p72.max_tokens, 0, 8, 0, true),
          "Sid64 off when audit dumper active");
    check(!sid64_decode_step_eligible(false, true, true, true, 4, 128, 4, 335255, 2048, p72.max_tokens, 0, 8, 0, false),
          "Sid64 off when inactive");

    // Truncation / rollback partial-block invalidation (block 5238 covers [335232..335296))
    check(sid64_built_blocks_on_truncate(5239, 335298) == 5239, "no shrink when new_len >= 5239*64");
    check(sid64_built_blocks_on_truncate(5239, 335296) == 5239, "exact 64-tok boundary keeps full block 5238");
    check(sid64_built_blocks_on_truncate(5239, 335295) == 5238, "rollback 1 token into block 5238 invalidates partial tail block!");
    check(sid64_built_blocks_on_truncate(5239, 335232) == 5238, "truncate to block start invalidates block 5238");
    check(sid64_built_blocks_on_truncate(5239, 335231) == 5237, "truncate below block 5238 start invalidates 5237 & 5238");
    check(sid64_built_blocks_on_truncate(5239, 0) == 0,         "truncate to 0 resets built_blocks to 0");
    check(sid64_built_blocks_on_truncate(5239, -5) == 0,        "negative new_len safe -> 0");
}

// ============================================================================
// Suite 3: D3 Wave-79 HugePagePinnedPool Opt-In Policy & CPU RAII Verification
// ============================================================================
void test_hugepage_pin_opt_in_policy_and_raii() {
    namespace hp = hf::nemochonk::hugepage_pin;

    // 1. Default NEFON_KV_HUGEPAGE_PIN=0 -> 100% unchanged hipHostMalloc path
    {
        const auto d = resolve_hugepage_pin_policy(false, true, true, false, 1, true);
        check(!d.use_hugepage_pool && !d.request_noncoherent, "NEFON_KV_HUGEPAGE_PIN=0 disables HugePagePinnedPool");
    }
    // Opt-in = 1 on native Linux single-seq with native pin -> ON, preserving noncoherent flag!
    {
        const auto d_nc = resolve_hugepage_pin_policy(true, true, true, false, 1, true);
        check(d_nc.use_hugepage_pool && d_nc.request_noncoherent, "NEFON_KV_HUGEPAGE_PIN=1 + NC=1 enables MTYPE_NC");
        const auto d_cc = resolve_hugepage_pin_policy(true, true, true, false, 1, false);
        check(d_cc.use_hugepage_pool && !d_cc.request_noncoherent, "NEFON_KV_HUGEPAGE_PIN=1 + NC=0 preserves coherent");
    }
    // Fail-closed guards
    check(!resolve_hugepage_pin_policy(true, false, true,  false, 1, true).use_hugepage_pool, "requires native pin active");
    check(!resolve_hugepage_pin_policy(true, true,  false, false, 1, true).use_hugepage_pool, "requires native Linux");
    check(!resolve_hugepage_pin_policy(true, true,  true,  true,  1, true).use_hugepage_pool, "disabled in batch_slab_mode");
    check(!resolve_hugepage_pin_policy(true, true,  true,  false, 2, true).use_hugepage_pool, "disabled for max_batch_slots > 1");

    // 2. Flag parity: AMD HIP MTYPE_NC == 0xA (Mapped | CoarseGrained), CUDA NEVER sets 0x8!
    check(hp::resolve_host_register_flags(true, true, false, /*is_amd_hip=*/true) == 0xAu,
          "AMD HIP noncoherent uses Mapped|CoarseGrained == 0xA (MTYPE_NC)");
    check(hp::resolve_host_register_flags(true, false, false, /*is_amd_hip=*/true) == 0x2u,
          "AMD HIP coherent uses Mapped == 0x2");
    check(hp::resolve_host_register_flags(true, true, false, /*is_amd_hip=*/false) == 0x2u,
          "NVIDIA CUDA never sets bit 0x8 (cudaHostRegisterReadOnly)");

    // 3. Real pure-CPU HugePagePinnedPool RAII allocate + mock register + smaps + single clean release!
    int reg_calls = 0;
    int unreg_calls = 0;
    unsigned int observed_flags = 0;
    {
        hp::HugePagePinnedPool pool;
        hp::AllocOptions opt{};
        opt.policy = hp::HugePagePolicy::Auto;
        opt.touch_mode = hp::TouchMode::Stride4KiB;
        opt.touch_threads = 2;
        opt.dontfork = true;
        opt.dontdump = true;
        opt.verify_smaps = true;
        const auto ar = pool.allocate(4ULL << 20, opt);
        check(ar.ok && pool.valid() && pool.is_host_2mib_aligned(), "4 MiB HugePagePinnedPool allocated & 2-MiB aligned");

        const auto pr = pool.pin_with_callbacks(
            /*noncoherent=*/true, /*portable=*/false, /*is_amd_hip=*/true,
            [&](void* hptr, size_t /*bytes*/, unsigned int flags, void** out_dptr) -> int {
                ++reg_calls;
                observed_flags = flags;
                *out_dptr = hptr;
                return 0;
            },
            [&](void* /*hptr*/) -> int {
                ++unreg_calls;
                return 0;
            });
        check(pr.ok && pr.noncoherent_active && pr.used_flags == 0xAu && pr.device_ptr_2mib_aligned,
              "pin_with_callbacks sets flags=0xA, nc=true, 2-MiB dev ptr");
        const auto sm = pool.refresh_smaps();
        check(sm.parsed && sm.total_vma_bytes == (4ULL << 20), "refresh_smaps parses isolated 4 MiB VMA");
        check(!pool.summary_line("test_kv").empty(), "summary_line formats cleanly");
        pool.release();
        check(!pool.valid() && unreg_calls == 1, "explicit release unpins once");
    }
    check(reg_calls == 1 && unreg_calls == 1, "destructor after release is idempotent (0 double-unpin/double-free)");
}

// ============================================================================
// Suite 4: Carbon Audit P1-3 (DIG-MTP Multi-Turn Restore) & Zero Arg::Opaque Proof
// ============================================================================
void test_dig_mtp_restore_and_zero_opaque_signatures() {
    // 1. P1-3 DIG-MTP restore cursor preserves mtp_kv_pos == restored - 1 on Turn >= 2!
    for (int W : {2048, 8192, 16384}) {
        const int S = (W > 2048) ? 256 : 0;
        const auto st_335k = resolve_dig_mtp_restore_cursor(335104, W, 2048, S, true, true);
        check(st_335k.mtp_kv_pos == 335103 && st_335k.valid_floor_pos == 335103,
              "P1-3: 335K restore keeps mtp_kv_pos == restored-1 (v_mtp_spec ON!) + valid_floor_pos == restored-1");

        // Short restore <= mqa_topk stays 0 (dense MQA cannot read zeroed slots!)
        const auto st_short = resolve_dig_mtp_restore_cursor(1024, W, 2048, S, true, true);
        check(st_short.mtp_kv_pos == 0 && st_short.valid_floor_pos == 0,
              "P1-3: short restore <= mqa_topk resets cursor to 0 safely");

        // Adversarial slot check across Turn-2 tokens [335103 .. 335103 + W + 32]
        const int floor_pos = st_335k.valid_floor_pos;
        const int ring = W - S;
        const int G = 8;
        for (int delta : {0, 1, 15, 151, 1024, ring - G - 1, ring - G, ring + 16}) {
            const int base = floor_pos + delta;
            int valid_cnt = 0;
            for (int sl = 0; sl < W; ++sl) {
                const bool ok = dig_mtp_slot_valid_with_floor(sl, base, W, S, G, floor_pos);
                if (sl < S) {
                    check(!ok, "P1-3: zeroed sink slot < floor_pos MUST be masked to -1");
                } else {
                    const int base_u = (base - S) % ring;
                    const int u = sl - S;
                    int fwd = u - base_u;
                    if (fwd < 0) fwd += ring;
                    int diff = base_u - u;
                    if (diff < 0) diff += ring;
                    const int mapped = base - diff;
                    const bool in_guard = (fwd >= 1 && fwd <= G);
                    const bool populated = (mapped >= floor_pos && mapped <= base);
                    check(ok == (!in_guard && populated),
                          "P1-3: exact match between valid_floor mask and populated non-guard ring slots");
                    if (ok) ++valid_cnt;
                }
            }
            const int expected = std::min(delta + 1, ring - G);
            check(valid_cnt == expected, "P1-3: exact count of attendable populated ring slots");
        }
    }

    // 2. Zero Arg::Opaque & zero mutable-global hazards on ALL Track-1 / Track-3B / P1-3 kernels!
    const char* const kDemangledKernels[] = {
        "void hf::nemochonk::dsa_idx_stream_decode_i4_fast_kernel<4, 512, true>(float const*, float const*, unsigned char const*, unsigned int*, int*, int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, int const*, int const*, int const*, int, float const*, unsigned short*, hf::nemochonk::Sid64LayerCtrl*, int)",
        "void hf::nemochonk::dsa_idx_stream_decode_merge_par_stage1_kernel(unsigned int const*, int const*, unsigned int*, int*, int, int, int, int, int, int const*, int const*, bool, bool, int const*, int const*, int)",
        "void hf::nemochonk::dsa_idx_stream_decode_merge_par_stage2_kernel(unsigned int const*, int const*, int*, int*, int, int, int, int, int const*, int const*, bool, int*, hf::nemochonk::Sid64LayerCtrl*, int)",
        "void hf::nemochonk::dsa_sid64_build_incremental_dpos_kernel(unsigned char const*, signed char*, hf::nemochonk::Sid64Meta8*, hf::nemochonk::Sid64LayerCtrl*, int const*, int, int, hf::nemochonk::Sid64AnchorQ*, unsigned char const*, int, int, int, unsigned char const*, int const*)",
        "void hf::nemochonk::dsa_sid64_seed_tau_kernel(float const*, float const*, unsigned char const*, int const*, float*, int, int const*, int, int, int const*, unsigned char const*, int, int, int, hf::nemochonk::Sid64LayerCtrl*)",
        "void hf::nemochonk::dsa_sid64_prune_blocks_kernel<4>(float const*, float const*, signed char const*, hf::nemochonk::Sid64Meta8 const*, float const*, hf::nemochonk::Sid64AnchorQ*, unsigned short*, hf::nemochonk::Sid64LayerCtrl*, int*, int, int, int, int const*, int, int, int const*)",
        "void hf::nemochonk::nemochonk_remap_mtp_dig_topk_kernel(int const*, int, int*, int*, int, int, int const*, bool, int, int, int const*)",
        "void hf::nemochonk::nemochonk_set_mtp_dig_pos_kernel(int const*, int*, int*, int, int, int const*, int)"
    };
    for (const char* sig_str : kDemangledKernels) {
        const hf::any_order::Signature s = hf::any_order::parse_signature(sig_str);
        check(!s.opaque && !s.uses_globals, sig_str);
        for (hf::any_order::Arg a : s.args) {
            check(a != hf::any_order::Arg::Opaque, "zero Arg::Opaque arguments");
        }
    }
}

} // namespace

int main() {
    test_dual_zone_split_and_watermarks();
    test_sid64_slab_carving_and_invalidation();
    test_hugepage_pin_opt_in_policy_and_raii();
    test_dig_mtp_restore_and_zero_opaque_signatures();
    std::printf("[test_w78_sid64_engine_wire_cpu] checks=%ld fails=%ld -> %s\n",
                g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}
