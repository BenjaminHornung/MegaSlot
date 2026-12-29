// Wave-67A Track 1 CPU-only verification test suite (0% GPU, pure LF).
// Tests nefon/include/nemochonk_dd3_hoist_plan.hpp byte-offset invariants:
//   1. Slot 1 tight_fits (BF16 & Auto-INT8, r=40): 80 MiB MUST reject, 82 MiB & 96 MiB MUST accept,
//      exact boundary (48 + 32 + 1.875 MiB + 256 B) and regression vs pre-W59 buggy formula.
//   2. All slots (Base r=0, Slot 0 r=32, Slot 1 r=40, Slot 2 r=64, Slot 3 r=128) disjointness
//      in both d_shared_big_ (176 MiB) and d_scratch_bf16_ (96 MiB), plus overflow/bad-shape guards.
//   3. DD3 Hoist #3 (Dense FFN 2x4096): x_rot (24 MiB) + a1_rot (96 MiB) = 120 <= 176 MiB,
//      + out (48 MiB) = 168 <= 176 MiB, FP32 inter (192 MiB) strictly > 176 MiB and rejected,
//      phase/shape/alias/LoRA/decensor/prefetch guards.
//   4. DD3 Hoist #4 (NEFON_SB_HOIST_WO) + rd_group=4 coexistence:
//      GDP (112 + 24 <= 176 MiB, [152,176)), DSA (112 + 48 <= 176 MiB, [128,176)),
//      y_wo (96 <= 128 MiB), K2 defer_wo_scratch_lim safety, stream_index=0 & bad-shape rejection.
//   5. Opt-in Gate-only Step 1 hoist (NEFON_SB_HOIST_GATE): LoRA-safe routed_down+gate hoisting,
//      sc_all+logits_all <= 176 MiB, rd_gate_fused_exl3 scratch fallback g=4 -> g=3 on 96 MiB scratch,
//      missing d_lora_tmp_ / row_flags cap rejection.
//   6. Opt-in Routed-Up 1x8192 hoist (NEFON_SB_HOIST_ROUTED_UP): Base disjointness
//      (shared[0,80) ws, [80,128) half0, [128,176) half1, scratch[0,96) routed_out),
//      Slot 1 rejection (48 + 136 = 184 MiB > 176 MiB), alias & cublas_mode rejection.

#include "nemochonk_dd3_hoist_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace hf::nemochonk::dd3;

namespace {

int g_pass = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::abort();
    }
    ++g_pass;
}

#define CHECK(cond) check((cond), #cond, __LINE__)

// Pre-Wave-59 buggy tight_fits check (omitted lora_tmp from a1_off + lora_tmp).
bool pre_w59_buggy_tight_fits(size_t step4_sc_avail, int m, int h, int l, int sh_ff, int rank) {
    size_t wh = 0, xrot_moe = 0, a1_off = 0, lora_tmp = 0;
    CHECK(checked_elem_bytes_256(m, h, 4ULL, wh));
    CHECK(checked_elem_bytes_256(m, l, 2ULL, xrot_moe));
    CHECK(checked_elem_bytes_256(m, sh_ff, 2ULL, a1_off));
    CHECK(checked_lora_tmp_bytes(m, rank, true, lora_tmp));
    const size_t keep_bottom = std::max(xrot_moe + kMinXrotMoeReserve, lora_tmp + kAlignBytes);
    return step4_sc_avail >= wh + std::max(keep_bottom, a1_off);
}

TightFitsInput make_tight_base(size_t scratch_bytes, bool shexp_lora, bool any_lora, int rank) {
    TightFitsInput in{};
    in.has_shared_big = true;
    in.shared_big_bytes = kCoreSharedBigBytes;
    in.step4_sc_avail = scratch_bytes;
    in.m = 4096;
    in.h = 3072;
    in.l = 768;
    in.sh_ff = 4096;
    in.has_shexp_lora_wide = shexp_lora;
    in.has_any_shexp_lora = any_lora;
    in.lora_max_rank = rank;
    in.k3_expected = true;
    in.cublas_mode = 0;
    return in;
}

DenseHoistInput make_dense_base() {
    DenseHoistInput in{};
    in.enabled = true;
    in.is_dense = true;
    in.phase_is_all = true;
    in.m_wide = 8192;
    in.s = 2048;
    in.h = 3072;
    in.hidden_dim = 12288;
    in.w1_is_exl3 = true;
    in.w2_is_exl3 = true;
    in.has_shared_big = true;
    in.has_scratch = true;
    in.opus_k3_enabled = true;
    in.opus_k3_w1_ok = true;
    in.opus_k3_pair_ok = true;
    in.w1_in_features = 3072;
    in.w1_out_features = 12288;
    in.w2_in_features = 12288;
    in.w2_out_features = 3072;
    in.shared_big_bytes = kCoreSharedBigBytes;
    in.scratch_bytes = kCoreScratchBytes;
    in.shared_base = 0x100000000ULL;
    in.next_out1 = 0x200000000ULL;
    in.next_out2 = 0x202000000ULL;
    in.wr_row_bytes = 2048ULL * 3072ULL * 4ULL;
    return in;
}

WoHoistInput make_wo_base(bool is_gdp) {
    WoHoistInput in{};
    in.enabled = true;
    in.rd_group = 4;
    in.m_wide = 8192;
    in.s = 2048;
    in.h = 3072;
    in.num_experts = 512;
    in.wo_in_dim = is_gdp ? 1536 : 3072;
    in.is_gdp = is_gdp;
    in.has_shared_big = true;
    in.shared_big_bytes = kCoreSharedBigBytes;
    in.scratch_bytes = kCoreScratchBytes;
    in.gdp_qkv_bytes = is_gdp ? (2048ULL * (24ULL * 128ULL + 24ULL * 3ULL * 128ULL + 24ULL * 3ULL * 64ULL) * 4ULL) : 0ULL;
    in.buf_qkv_aliases_shared = is_gdp;
    in.stream_index_enabled = !is_gdp;
    in.shared_base = 0x100000000ULL;
    in.dsa_attn_out_addr = is_gdp ? 0ULL : (in.shared_base + 16ULL * kMiB);
    in.idx_scores_addr = is_gdp ? 0ULL : (in.shared_base + 48ULL * kMiB);
    in.wo_is_exl3 = true;
    in.wo_has_suh_svh = true;
    in.wo_in_features = in.wo_in_dim;
    in.wo_out_features = 3072;
    return in;
}

GateHoistInput make_gate_base() {
    GateHoistInput in{};
    in.enabled = true;
    in.rd_hoist_already_on = false;
    in.has_rd_lora_wide = true;
    in.has_lora_tmp = true;
    in.lora_max_rank = 32;
    in.has_row_flags = true;
    in.lora_row_think_cap = 8192;
    in.m_wide = 8192;
    in.s = 2048;
    in.max_chunk = 2048;
    in.h = 3072;
    in.num_experts = 512;
    in.moe_out_fits_slot = true;
    in.rd_is_exl3 = true;
    in.gate_is_q4 = false;
    in.gate_is_fp8 = false;
    in.rd_gate_fused_exl3 = false;
    in.audit_enabled = false;
    in.has_shared_big = true;
    in.has_scratch = true;
    in.ffn_in_follows_sc_in = true;
    in.shared_big_bytes = kCoreSharedBigBytes;
    in.step1_sc_avail = kCoreScratchBytes;
    return in;
}

RoutedUpHoistInput make_routed_up_base() {
    RoutedUpHoistInput in{};
    in.enabled = true;
    in.hoist_tight = true;
    in.hoist_chunk = 4096;
    in.m_wide = 8192;
    in.s = 2048;
    in.h = 3072;
    in.l = 768;
    in.sh_ff = 4096;
    in.num_res = 4;
    in.opus_k3_enabled = true;
    in.shexp_pair_shape_ok = true;
    in.routed_up_shape_ok = true;
    in.has_shared_big = true;
    in.has_scratch = true;
    in.no_live_aliases = true;
    in.shared_big_bytes = kCoreSharedBigBytes;
    in.step4_sc_avail = kCoreScratchBytes;
    return in;
}

void test_slot1_tight_fits_and_all_ranks() {
    // Exact Slot 1 (r=40, BF16 & Auto-INT8) edge cases requested in Wave-67A.
    const size_t r40_tmp = 3ULL * 4096ULL * 40ULL * 4ULL;
    CHECK(r40_tmp == 1966080ULL); // exactly 1.875 MiB

    // Pre-W59 buggy check erroneously accepted 80 MiB (1.875 MiB overlap with routed_out_wide!).
    CHECK(pre_w59_buggy_tight_fits(80ULL * kMiB, 4096, 3072, 768, 4096, 40));

    // Fixed validator MUST reject 80 MiB, 81.875 MiB, and (exact - 1), and accept exact, 82 MiB, 96 MiB.
    const TightFitsPlan p80 = plan_slot_tight_fits(make_tight_base(80ULL * kMiB, true, true, 40));
    CHECK(!p80.fits);
    CHECK(p80.xb == 24ULL * kMiB);
    CHECK(p80.wh == 48ULL * kMiB);
    CHECK(p80.wsh == 64ULL * kMiB);
    CHECK(p80.shared_need == 136ULL * kMiB);
    CHECK(p80.a1_off == 32ULL * kMiB);
    CHECK(p80.lora_tmp == r40_tmp);
    CHECK(p80.keep_bottom == 10ULL * kMiB);
    CHECK(p80.a1_plus_tmp == 32ULL * kMiB + r40_tmp + 256ULL);
    CHECK(p80.scratch_need == 48ULL * kMiB + 32ULL * kMiB + r40_tmp + 256ULL);

    CHECK(!plan_slot_tight_fits(make_tight_base(48ULL * kMiB + 32ULL * kMiB + r40_tmp, true, true, 40)).fits);
    CHECK(!plan_slot_tight_fits(make_tight_base(p80.scratch_need - 1ULL, true, true, 40)).fits);
    const TightFitsPlan p_exact = plan_slot_tight_fits(make_tight_base(p80.scratch_need, true, true, 40));
    CHECK(p_exact.fits);
    CHECK(p_exact.routed_off >= p_exact.a1_off + p_exact.lora_tmp);

    const TightFitsPlan p82 = plan_slot_tight_fits(make_tight_base(82ULL * kMiB, true, true, 40));
    CHECK(p82.fits);
    CHECK(p82.routed_off == 34ULL * kMiB);
    CHECK(!ranges_overlap(p82.scratch_a1_rot, p82.scratch_lora_tmp));
    CHECK(!ranges_overlap(p82.scratch_a1_rot, p82.scratch_routed_out));
    CHECK(!ranges_overlap(p82.scratch_lora_tmp, p82.scratch_routed_out));

    // Also verify unaligned scratch size (rounding routed_off down by up to 255 B still never overlaps).
    const TightFitsPlan p_unaligned = plan_slot_tight_fits(make_tight_base(p80.scratch_need + 255ULL, true, true, 40));
    CHECK(p_unaligned.fits);
    CHECK(p_unaligned.routed_off >= p_unaligned.a1_off + p_unaligned.lora_tmp + 1ULL);

    const TightFitsPlan p96 = plan_slot_tight_fits(make_tight_base(96ULL * kMiB, true, true, 40));
    CHECK(p96.fits);
    CHECK(p96.routed_off == 48ULL * kMiB);
    CHECK(p96.shared_x_rot.lo == 0 && p96.shared_x_rot.hi == 24ULL * kMiB);
    CHECK(p96.shared_ffn_in.lo == 24ULL * kMiB && p96.shared_ffn_in.hi == 72ULL * kMiB);
    CHECK(p96.shared_shexp_inter.lo == 72ULL * kMiB && p96.shared_shexp_inter.hi == 136ULL * kMiB);
    CHECK(p96.scratch_a1_rot.lo == 0 && p96.scratch_a1_rot.hi == 32ULL * kMiB);
    CHECK(p96.scratch_lora_tmp.lo == 32ULL * kMiB && p96.scratch_lora_tmp.hi == 32ULL * kMiB + r40_tmp);
    CHECK(p96.scratch_routed_out.lo == 48ULL * kMiB && p96.scratch_routed_out.hi == 96ULL * kMiB);
    // Both BF16 and Auto-INT8 share the exact same a1_rot + lora_tmp reservation.
    CHECK(p96.scratch_routed_out.lo - p96.scratch_lora_tmp.hi == 14ULL * kMiB + (2ULL * kMiB - r40_tmp));

    // Base (r=0), Slot 0 (r=32), Slot 2 (r=64), Slot 3 (r=128), plus routed_up-only LoRA.
    const int ranks[] = {0, 32, 40, 64, 128};
    for (int r : ranks) {
        const bool any = (r > 0);
        const TightFitsPlan pl = plan_slot_tight_fits(make_tight_base(kCoreScratchBytes, any, any, r));
        CHECK(pl.fits);
        CHECK(pl.routed_off >= pl.a1_off + pl.lora_tmp);
    }
    // routed_up-only LoRA (shexp_lora=false, any_lora=true) still reserves cleanly.
    CHECK(plan_slot_tight_fits(make_tight_base(kCoreScratchBytes, false, true, 64)).fits);
    CHECK(!plan_slot_tight_fits(make_tight_base(80ULL * kMiB, false, true, 64)).fits);

    // Rejection guards: missing shared_big, tiny shared_big, non-K3 cublas_mode!=0, rank=0 with any_lora=true, overflow.
    {
        auto in = make_tight_base(kCoreScratchBytes, true, true, 40);
        in.has_shared_big = false;
        CHECK(!plan_slot_tight_fits(in).fits);
    }
    {
        auto in = make_tight_base(kCoreScratchBytes, true, true, 40);
        in.shared_big_bytes = 136ULL * kMiB - 1ULL;
        CHECK(!plan_slot_tight_fits(in).fits);
    }
    {
        auto in = make_tight_base(kCoreScratchBytes, true, true, 40);
        in.k3_expected = false;
        in.cublas_mode = 1;
        CHECK(!plan_slot_tight_fits(in).fits);
    }
    {
        auto in = make_tight_base(kCoreScratchBytes, true, true, 0);
        CHECK(!plan_slot_tight_fits(in).fits);
    }
    {
        auto in = make_tight_base(kCoreScratchBytes, true, true, std::numeric_limits<int>::max());
        CHECK(!plan_slot_tight_fits(in).fits);
    }
    {
        auto in = make_tight_base(kCoreScratchBytes, false, false, 0);
        in.m = std::numeric_limits<int>::max();
        CHECK(!plan_slot_tight_fits(in).fits);
    }
}

void test_dense_ffn_hoist() {
    const DenseHoistPlan p = plan_dense_ffn_hoist(make_dense_base());
    CHECK(p.eligible);
    CHECK(p.hoist_m == 4096);
    CHECK(p.xb == 24ULL * kMiB);
    CHECK(p.a1b == 96ULL * kMiB);
    CHECK(p.fp16_core_bytes == 120ULL * kMiB);
    CHECK(p.fp16_core_bytes <= kCoreSharedBigBytes);
    CHECK(p.outb == 48ULL * kMiB);
    CHECK(p.shared_used_bytes == 168ULL * kMiB);
    CHECK(p.shared_used_bytes <= kCoreSharedBigBytes);
    // FP32 intermediate would be 192 MiB > 176 MiB — must be flagged and never used.
    CHECK(p.fp32_inter_bytes == 192ULL * kMiB);
    CHECK(p.fp32_inter_exceeds_shared);
    CHECK(all_disjoint_within<3>({p.shared_x_rot, p.shared_a1_rot, p.shared_out}, kCoreSharedBigBytes));

    // Also accept M_wide == 4096, S == 2048.
    {
        auto in = make_dense_base();
        in.m_wide = 4096;
        CHECK(plan_dense_ffn_hoist(in).eligible);
    }
    // Reject disabled, non-Dense, non-All phase, too-small shared_big, tiny scratch, LoRA, decensor, prefetch,
    // mismatched w1/w2 dims, and overlapping next_out1/next_out2.
    { auto in = make_dense_base(); in.enabled = false; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.is_dense = false; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.phase_is_all = false; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.m_wide = 2048; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.m_wide = 6000; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.shared_big_bytes = 160ULL * kMiB; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.scratch_bytes = 47ULL * kMiB; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.has_dense_lora_wide = true; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.decensor_valid = true; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.kv_prefetch_active = true; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.w1_out_features = 8192; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.w2_out_features = 2048; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.next_out1 = in.shared_base + 128ULL * kMiB; CHECK(!plan_dense_ffn_hoist(in).eligible); }
    { auto in = make_dense_base(); in.next_out2 = in.shared_base; CHECK(!plan_dense_ffn_hoist(in).eligible); }

    // Regression test (Astra P1): S = 1600, M = 8000 (4096 % 1600 != 0) when fused W1 is declined.
    // Old fallback used sm = min(S, M_wide - (off + sub)) which processed rows [4096, 4800) twice (704 extra rows).
    auto verify_dense_fallback_coverage = [](int m_wide, int s, int hoist_m, bool kv_pf, bool decline_first) {
        std::vector<int> hits(static_cast<size_t>(m_wide), 0);
        int total_rows = 0;
        for (int off = 0; off < m_wide; ) {
            const int mh = dense_ffn_outer_chunk_len(m_wide, off, s, hoist_m, kv_pf);
            CHECK(mh > 0 && off + mh <= m_wide);
            const bool hoisted_ok = (mh == hoist_m) && !decline_first;
            if (hoisted_ok) {
                for (int r = off; r < off + mh; ++r) {
                    ++hits[static_cast<size_t>(r)];
                    ++total_rows;
                }
            } else {
                for (int sub = 0; sub < mh; sub += s) {
                    const int sm = dense_ffn_fallback_slice_len(mh, sub, s);
                    CHECK(sm > 0 && sm <= s && sub + sm <= mh);
                    for (int r = off + sub; r < off + sub + sm; ++r) {
                        ++hits[static_cast<size_t>(r)];
                        ++total_rows;
                    }
                }
            }
            off += mh;
        }
        CHECK(total_rows == m_wide);
        for (int r = 0; r < m_wide; ++r) {
            CHECK(hits[static_cast<size_t>(r)] == 1);
        }
    };
    {
        auto in = make_dense_base();
        in.m_wide = 8000;
        in.s = 1600;
        CHECK(plan_dense_ffn_hoist(in).eligible);
        // Confirm old buggy formula really double-processed 704 rows on [4096, 4800).
        int old_total = 0;
        for (int off = 0; off < 8000; ) {
            const int mh = dense_ffn_outer_chunk_len(8000, off, 1600, 4096, false);
            for (int sub = 0; sub < mh; sub += 1600) {
                old_total += std::min(1600, 8000 - (off + sub));
            }
            off += mh;
        }
        CHECK(old_total == 8704); // 8000 + 704 double-processed rows!
        verify_dense_fallback_coverage(8000, 1600, 4096, false, true);
        verify_dense_fallback_coverage(8000, 1600, 4096, false, false);
        verify_dense_fallback_coverage(8000, 1600, 4096, true, true);
        verify_dense_fallback_coverage(8192, 2048, 4096, false, true);
        verify_dense_fallback_coverage(6144, 2048, 4096, false, true);
        CHECK(dense_ffn_fallback_slice_len(4096, 3200, 1600) == 896);
        CHECK(dense_ffn_fallback_slice_len(4096, 4096, 1600) == 0);
        CHECK(dense_ffn_fallback_slice_len(4096, -1, 1600) == 0);
    }
}

void test_wo_hoist_and_rd_group4_coexistence() {
    // GDP: sc_all (96 MiB) + logits_all (16 MiB) = 112 MiB <= 152 MiB, stash = 24 MiB @ [152, 176).
    const WoHoistPlan pg = plan_wo_hoist(make_wo_base(true));
    CHECK(pg.eligible);
    CHECK(pg.stash_bytes == 24ULL * kMiB);
    CHECK(pg.stash_off == 152ULL * kMiB);
    CHECK(pg.sc_all_bytes + pg.logits_all_bytes == 112ULL * kMiB);
    CHECK(pg.y_wo_bytes == 96ULL * kMiB);
    CHECK(all_disjoint_within<3>({pg.sc_all, pg.logits_all, pg.stash}, kCoreSharedBigBytes));
    CHECK(all_disjoint_within<2>({pg.y_wo, pg.stash}, kCoreSharedBigBytes));

    // DSA: sc_all (96 MiB) + logits_all (16 MiB) = 112 MiB <= 128 MiB, stash = 48 MiB @ [128, 176).
    const WoHoistPlan pd = plan_wo_hoist(make_wo_base(false));
    CHECK(pd.eligible);
    CHECK(pd.stash_bytes == 48ULL * kMiB);
    CHECK(pd.stash_off == 128ULL * kMiB);
    CHECK(pd.sc_all_bytes + pd.logits_all_bytes + pd.stash_bytes == 160ULL * kMiB);
    CHECK(160ULL * kMiB <= kCoreSharedBigBytes);
    CHECK(all_disjoint_within<3>({pd.sc_all, pd.logits_all, pd.stash}, kCoreSharedBigBytes));
    CHECK(all_disjoint_within<2>({pd.y_wo, pd.stash}, kCoreSharedBigBytes));

    // Verify all 4 chunk slices stay strictly above [0, 128 MiB) (defer_wo_scratch_lim).
    for (int gi = 0; gi < 4; ++gi) {
        const size_t lo = pd.stash_off + size_t(gi) * (12ULL * kMiB);
        const size_t hi = lo + (12ULL * kMiB);
        CHECK(!ranges_overlap({0, pd.stash_off}, {lo, hi}));
    }

    // Reject missing guards added in Wave-67A.
    { auto in = make_wo_base(false); in.stream_index_enabled = false; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(true); in.buf_qkv_aliases_shared = false; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.wo_has_suh_svh = false; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.wo_in_features = 2048; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.wo_out_features = 2048; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.scratch_bytes = 48ULL * kMiB; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.rd_group = 3; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.has_wo_lora_wide = true; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.idx_scores_addr = in.shared_base + 127ULL * kMiB; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.dsa_attn_out_addr = in.shared_base + 110ULL * kMiB; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(true); in.gdp_qkv_bytes = 153ULL * kMiB; CHECK(!plan_wo_hoist(in).eligible); }
    { auto in = make_wo_base(false); in.dsa_stride_kv = 4; CHECK(!plan_wo_hoist(in).eligible); }
}

void test_gate_only_hoist() {
    // Unfused: x_rot_g(4) = 48 MiB, + 16 = 64 <= 96 MiB -> group = 4, sc_all(96) + logits(16) = 112 <= 176 MiB.
    const GateHoistPlan p4 = plan_gate_only_hoist(make_gate_base());
    CHECK(p4.eligible);
    CHECK(p4.group == 4);
    CHECK(p4.sc_all_bytes == 96ULL * kMiB);
    CHECK(p4.logits_all_bytes == 16ULL * kMiB);
    CHECK(p4.sc_all_bytes + p4.logits_all_bytes <= kCoreSharedBigBytes);
    CHECK(p4.x_rot_g_bytes == 48ULL * kMiB);

    // Fused EXL3: g=4 needs 96 + 16 = 112 MiB > 96 MiB scratch, so safely drops to g=3 (72 + 16 = 88 <= 96 MiB).
    {
        auto in = make_gate_base();
        in.rd_gate_fused_exl3 = true;
        const GateHoistPlan p3 = plan_gate_only_hoist(in);
        CHECK(p3.eligible);
        CHECK(p3.group == 3);
        CHECK(p3.x_rot_g_bytes == 72ULL * kMiB);
    }
    // Without moe_out_fits_slot, max_g caps at 3.
    {
        auto in = make_gate_base();
        in.moe_out_fits_slot = false;
        const GateHoistPlan p3 = plan_gate_only_hoist(in);
        CHECK(p3.eligible);
        CHECK(p3.group == 3);
    }
    // Rejection guards.
    { auto in = make_gate_base(); in.enabled = false; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.rd_hoist_already_on = true; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.has_rd_lora_wide = false; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.has_lora_tmp = false; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.lora_row_think_cap = 4096; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.s = 4096; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.step1_sc_avail = 32ULL * kMiB; CHECK(!plan_gate_only_hoist(in).eligible); }
    { auto in = make_gate_base(); in.ffn_in_follows_sc_in = false; CHECK(!plan_gate_only_hoist(in).eligible); }
}

void test_routed_up_1x8192_hoist() {
    const RoutedUpHoistPlan p = plan_routed_up_1x8192(make_routed_up_base());
    CHECK(p.eligible);
    CHECK(p.shared_ws.lo == 0 && p.shared_ws.hi == 80ULL * kMiB);
    CHECK(p.shared_shexp_half0.lo == 80ULL * kMiB && p.shared_shexp_half0.hi == 128ULL * kMiB);
    CHECK(p.shared_shexp_half1.lo == 128ULL * kMiB && p.shared_shexp_half1.hi == 176ULL * kMiB);
    CHECK(p.scratch_routed_out.lo == 0 && p.scratch_routed_out.hi == 96ULL * kMiB);
    CHECK(all_disjoint_within<3>({p.shared_ws, p.shared_shexp_half0, p.shared_shexp_half1}, kCoreSharedBigBytes));
    // Half-0 x_rot (24 MiB) fits inside shared_ws [0, 80 MiB).
    CHECK(24ULL * kMiB <= p.shared_ws.hi);

    // Slot 1 MUST be rejected (48 MiB half0 + 136 MiB shexp LoRA live = 184 MiB > 176 MiB).
    {
        auto in = make_routed_up_base();
        in.has_shexp_lora_wide = true;
        in.has_any_shexp_lora = true;
        in.orig_lora_active = true;
        CHECK(!plan_routed_up_1x8192(in).eligible);
    }
    // Other guards.
    { auto in = make_routed_up_base(); in.enabled = false; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.hoist_tight = false; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.hoist_chunk = 2048; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.parallel_out_active = true; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.cublas_mode = 1; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.kv_prefetch_active = true; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.no_live_aliases = false; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.step4_sc_avail = 96ULL * kMiB - 1ULL; CHECK(!plan_routed_up_1x8192(in).eligible); }
    { auto in = make_routed_up_base(); in.shared_big_bytes = 176ULL * kMiB - 1ULL; CHECK(!plan_routed_up_1x8192(in).eligible); }
}

void test_w80_p1e1_direct_i8_dense_and_wo_4096() {
    // 1. Direct-I8 Dense FFN hoist resurrected at M_wide=4096 with d_shared_big_=132..144 MiB:
    //    shared_x_i8 (~12.035 MiB) + shared_out (48 MiB) = ~60.035 MiB <= 144 MiB,
    //    shared_w2_scratch (>= 48.035 MiB) disjoint in d_shared_big_, scratch_a1_rot (96 MiB) in d_scratch_bf16_.
    {
        auto in = make_dense_base();
        in.m_wide = 4096;
        in.shared_big_bytes = 144ULL * kMiB;
        in.scratch_bytes = 120ULL * kMiB;
        in.scratch_base = 0x180000000ULL;
        in.opus_k3_direct_i8_ok = false;
        // Without Direct-I8, 144 MiB < 168 MiB FP16 layout -> rejected.
        CHECK(!plan_dense_ffn_hoist(in).eligible);

        in.opus_k3_direct_i8_ok = true;
        const DenseHoistPlan p = plan_dense_ffn_hoist(in);
        CHECK(p.eligible);
        CHECK(p.use_direct_i8);
        CHECK(p.shared_used_bytes <= 61ULL * kMiB);
        CHECK(p.shared_used_bytes + p.w2_scratch_need <= 112ULL * kMiB);
        CHECK(p.scratch_a1_rot.lo == 0 && p.scratch_a1_rot.hi == 96ULL * kMiB);
        CHECK(all_disjoint_within<3>({p.shared_x_i8, p.shared_out, p.shared_w2_scratch}, in.shared_big_bytes));
        CHECK((p.shared_w2_scratch.hi - p.shared_w2_scratch.lo) >= p.w2_scratch_need);

        // Also fits at 132 MiB d_shared_big_ and exact 96 MiB d_scratch_bf16_.
        in.shared_big_bytes = 132ULL * kMiB;
        in.scratch_bytes = 96ULL * kMiB;
        const DenseHoistPlan p132 = plan_dense_ffn_hoist(in);
        CHECK(p132.eligible && p132.use_direct_i8);

        // Reject if scratch_bytes < 96 MiB (a1_rot doesn't fit).
        in.scratch_bytes = 96ULL * kMiB - 1ULL;
        CHECK(!plan_dense_ffn_hoist(in).eligible);

        // With NEFON_SHEXP_FUSED_I8_EPI=1 (0 B W2 quant scratch), even 64 MiB shared_big fits!
        in.scratch_bytes = 96ULL * kMiB;
        in.shared_big_bytes = 64ULL * kMiB;
        CHECK(!plan_dense_ffn_hoist(in).eligible);
        in.shexp_fused_i8_epi_ok = true;
        const DenseHoistPlan p_epi = plan_dense_ffn_hoist(in);
        CHECK(p_epi.eligible && p_epi.use_direct_i8 && p_epi.w2_scratch_need == 0ULL);

        // Reject if next_out1 aliases scratch_a1_rot.
        in.next_out1 = in.scratch_base + 16ULL * kMiB;
        CHECK(!plan_dense_ffn_hoist(in).eligible);
    }

    // 2. DSA wo hoist extended to M_wide=4096, rd_group=2, S=2048 (Core v7++ wo_in_dim=4096 -> 32 MiB stash).
    {
        auto in = make_wo_base(/*is_gdp=*/false);
        in.m_wide = 4096;
        in.rd_group = 2;
        in.wo_in_dim = 4096;
        in.wo_in_features = 4096;
        in.shared_big_bytes = 144ULL * kMiB;
        in.scratch_bytes = 120ULL * kMiB;
        // Core v7++ d_shared_big_ DSA layout: dsa_q [0,32), topk [32,48), attn_out [48,80), idx_scores [80,...).
        in.dsa_attn_out_addr = in.shared_base + 48ULL * kMiB;
        in.idx_scores_addr = in.shared_base + 80ULL * kMiB;
        const WoHoistPlan pd = plan_wo_hoist(in);
        CHECK(pd.eligible);
        CHECK(pd.stash_bytes == 32ULL * kMiB);
        CHECK(pd.stash_off == 112ULL * kMiB);
        CHECK(pd.sc_all_bytes == 48ULL * kMiB);
        CHECK(pd.logits_all_bytes == 8ULL * kMiB);
        CHECK(pd.y_wo_bytes == 48ULL * kMiB);
        CHECK(all_disjoint_within<3>({pd.sc_all, pd.logits_all, pd.stash}, in.shared_big_bytes));
        CHECK(all_disjoint_within<2>({pd.y_wo, pd.stash}, in.shared_big_bytes));

        // Also fits at 132 MiB shared_big_bytes: stash = [100, 132 MiB), idx_scores [80, 100 MiB).
        in.shared_big_bytes = 132ULL * kMiB;
        const WoHoistPlan pd132 = plan_wo_hoist(in);
        CHECK(pd132.eligible);
        CHECK(pd132.stash_off == 100ULL * kMiB);

        // Reject if idx_scores would crowd stash (< 2 MiB scores room).
        in.idx_scores_addr = in.shared_base + 99ULL * kMiB;
        CHECK(!plan_wo_hoist(in).eligible);
    }

    // 3. GDP wo at M_wide=4096 MUST stay rejected so NEFON_GDP_WO_FUSED_I8=1 remains active.
    {
        auto in = make_wo_base(/*is_gdp=*/true);
        in.m_wide = 4096;
        in.rd_group = 2;
        in.shared_big_bytes = 144ULL * kMiB;
        CHECK(!plan_wo_hoist(in).eligible);
    }
}

}  // namespace

int main() {
    test_slot1_tight_fits_and_all_ranks();
    test_dense_ffn_hoist();
    test_wo_hoist_and_rd_group4_coexistence();
    test_gate_only_hoist();
    test_routed_up_1x8192_hoist();
    test_w80_p1e1_direct_i8_dense_and_wo_4096();
    std::printf("PASS: test_w67_dd3_hoists_cpu (%d checks)\n", g_pass);
    return 0;
}
