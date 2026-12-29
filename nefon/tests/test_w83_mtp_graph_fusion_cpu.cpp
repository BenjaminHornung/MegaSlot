// Wave-83 Track 5: CPU verification of NEFON_GRAPH_MTP_KNOWN + NEFON_MTP_GRAPH_OPT.
// 1. All audited draft_mtp kernel signatures (real nm -C demangled __device_stub__ names + 2 new kernels)
//    parse opaque=0, match is_known_mtp_kernel(), keep exact kBankUsers / kGlobalUsers classification.
// 2. Arg::MtpTail fails closed when allow_mtp_known=false, extracts exact R/W spans when true.
// 3. Exact byte-span narrowing on disjoint 4 MiB slices inside 64 MiB d_scratch_bf16_ preserves
//    shexp_w1 -> shexp_w2 RAW on a1_rot and fails closed on OPT1/BIASFREE_4B/M>8/overflow/OOB.
// 4. Full MTP step trace + K=3 TurboV3 chain replayed through real hf::any_order::plan_levels()
//    under all 4 (MTP_KNOWN, MTP_OPT) flag combos, with an independent RAW/WAR/WAW hazard oracle
//    verifying EVERY dependency (incl. d_early_stop, d_mtp_kv_cache_, d_mtp_idx_k_cache_,
//    d_turbo_v3_ctrl_, d_mtp_res_, d_mtp_hidden_, a1_rot, g_dh16_part_*).
// 5. 0-ULP bit-exact parity of run_mtp_norm_tail_cpu (DualNorm, AddNorm, Add2Norm) vs exact
//    256-thread float4 reduction order of dual_rmsnorm_f32 / add_rmsnorm_f32 / add2_rmsnorm_f32.
#include "graph_any_order.hpp"
#include "lora_tail.hpp"
#include "mtp_norm_tail.hpp"
#include "wide_res_tail.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::any_order;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct FakeExl3MultiArgs {
    const void* rd[12];
    void* wr[8];
    int out_n[4];
    int y_row_stride[4];
    int n_off[4];
    int cta_off[5];
    int blk128_off[5];
    int count;
    int K;
    int total_N;
    int pad;
    const void* gdn_rd[2];
    void* gdn_wr[3];
};
static_assert(offsetof(FakeExl3MultiArgs, count) == kExl3MultiCountOff);
static_assert(offsetof(FakeExl3MultiArgs, K) == kExl3MultiKOff);
static_assert(offsetof(FakeExl3MultiArgs, total_N) == kExl3MultiTotalNOff);
static_assert(sizeof(FakeExl3MultiArgs) == kExl3MultiGdnOff + 40);

static bool spans_conflict(const std::vector<Access>& a, const std::vector<Access>& b) {
    for (const Access& x : a)
        for (const Access& y : b)
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
    return false;
}

static void test_all_mtp_signatures() {
    struct Case { const char* sig; bool want_glob; bool want_bank; };
    const Case kCases[] = {
        {"void hf::nemochonk::(anonymous namespace)::nemochonk_embed_lookup_rows_kernel<0>(void const*, int const*, float*, int, int, int, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::nemochonk_inc_i32_pred_kernel(int*, int const*)", false, false},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_cd_dab_fused_kernel<false>(unsigned short const*, unsigned char const*, float const*, float const*, float*)", false, false},
        {"hf::nemochonk::v4_speed::(anonymous namespace)::dh_stage1_kernel(unsigned short const*, unsigned char const*, float const*, float*)", false, false},
        {"hf::nemochonk::v4_speed::(anonymous namespace)::dh_stage2_kernel(unsigned short const*, unsigned char const*, float const*, float*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::rmsnorm_concat_pair_f32_kernel(float const*, float const*, float const*, float const*, float*, int, int, float, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dual_rmsnorm_f32_kernel(float const*, float const*, float*, float const*, float*, int, float, int const*)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::rmsnorm_f32_f4_kernel<1, false>(float const*, float const*, float*, int, int, float, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::add_rmsnorm_f32_kernel(float*, float const*, float const*, float*, int, float, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::add2_rmsnorm_f32_kernel(float*, float const*, float const*, float const*, float*, int, float, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::layernorm_f32_kernel(float const*, float const*, float const*, float*, int, int, float, int const*)", false, false},
        {"void hf::exl3_splitk_f32_lds_kernel<4, 8, true, true, false, true, false, false, 0, false, false, false, false>(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)", false, true},
        {"void hf::exl3_multi_splitk_f32_lds_kernel<8, true, 4, false, true, 0, false, false, false>(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)", false, true},
        {"void hf::exl3_rmsnorm_splitk_f32_lds_kernel<4, true, false, true>(float const*, float const*, float, unsigned short const*, __half const*, __half const*, float*, float*, int, int, int, int, int const*, int)", false, true},
        {"void hf::exl3_splitk_m1_mtp_tail_kernel<4, false, false>(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, int, int, int, hf::MtpNormTail, int const*, int)", false, true},
        {"hf::wht128_in_multi_f32_kernel(float const*, hf::Exl3MultiKernelArgs, __half*, int, int const*)", false, false},
        {"void hf::wht128_reduce_out_svh_kernel<true>(float const*, float*, __half*, __half const*, int, int, int, int const*)", false, false},
        {"void hf::exl3_transposed_mma_fast_kernel<15, 8, false, true, true, false, 0>(__half const*, unsigned short const*, __half const*, float*, __half*, int, int, int, int, int const*)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::nemochonk_router_topk_w32_e512_fast_kernel<false, false>(float const*, float const*, bool, float, int*, float*, int, int, int, int const*, float, int, float, int, bool)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::nemochonk_router_topk_w32_e512_kernel<false>(float const*, float const*, bool, float, int*, float*, int, int, int, int const*, float, int, float, int, bool)", false, false},
        {"hf::nemochonk::(anonymous namespace)::nemochonk_psr_rerank_kernel(float const*, float const*, bool, int const*, float, int*, float*, int, int, int, int, int, unsigned long*, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::nemochonk_set_mtp_dig_pos_kernel(int const*, int*, int*, int, int, int const*, int)", false, false},
        {"hf::nemochonk::(anonymous namespace)::nemochonk_remap_mtp_dig_topk_kernel(int const*, int, int*, int*, int, int, int const*, bool, int, int, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_kv_quant_store_k4v2_eden_d256_kernel(float const*, float const*, unsigned char*, int, int, int, unsigned int, int const*, int const*, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_q_prepare_kernel(float const*, float const*, float*, float*, int, int, int, float, int const*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_k_quant_store_i4_d128_kernel(float const*, float const*, float const*, float, unsigned char*, int, int, int, int const*, int const*, int const*)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::dsa_idx_stream_decode_i4_fast_kernel<1, 2048, true>(float const*, float const*, unsigned char const*, unsigned int*, int*, int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, int const*, int const*, int const*, int, float const*, unsigned short*, hf::nemochonk::Sid64LayerCtrl*, int)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_stream_decode_merge_par_stage1_kernel(unsigned int const*, int const*, unsigned int*, int*, int, int, int, int, int, int const*, int const*, bool, bool, int const*, int const*, int)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_stream_decode_merge_par_stage2_kernel(unsigned int const*, int const*, int*, int*, int, int, int, int, int const*, int const*, bool, int*, hf::nemochonk::Sid64LayerCtrl*, int)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_stream_decode_merge_fast_kernel(unsigned int const*, int const*, int*, int*, int, int, int, int, int const*, int const*, bool, bool, int const*, int const*, int, int*, hf::nemochonk::Sid64LayerCtrl*, int)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_idx_dense_counts_kernel(int*, int, int, int const*, int const*, bool)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<false, false, false>(float const*, unsigned char const*, int const*, int const*, float*, float*, float*, float*, int, int, int, int, float, int, unsigned int, int const*, int const*, float const*, int const*, int const*, int const*, int, hf::nemochonk::dsa_str::Cand*)", false, false},
        {"hf::nemochonk::(anonymous namespace)::dsa_mqa_split_reduce_d256_kernel(float const*, float const*, float const*, float*, int, int, int, int const*)", false, false},
        {"hf::nemochonk::dsa_str_reduce_top8_w32_kernel(hf::nemochonk::dsa_str::Cand const*, float const*, float const*, int, int, int const*, int, int, int, int, int, int, int const*, hf::nemochonk::dsa_str::Top8*, int const*)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::nemochonk_exl3_moe_w1_fused_m1_2n_kernel<0, false, true, false, false>(float const*, int const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int, int, int, int, float, int const*)", false, false},
        {"void hf::nemochonk::(anonymous namespace)::nemochonk_exl3_moe_w2_splitk_2n_kernel<0, false, false, true, false, false>(__half const*, int const*, hf::nemochonk::Exl3MoeExpertDev const*, float*, int, int, int, int, int, int const*, float const*, float*, unsigned int*, int, int, bool, int const*)", false, false},
        {"void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)6, false, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*, unsigned int, unsigned short const*, int const*, float const*)", true, false},
        {"hf::nemochonk::v7_rdna3::draft_head_16k_stage2_kernel(unsigned int, unsigned int, int*, float*, int const*)", true, false},
        {"hf::nemochonk::v7_rdna3::draft_head_16k_dice_stage2_kernel(unsigned int, unsigned int, int*, float*, int const*, float const*, float, float const*, float, unsigned int)", true, false},
        {"void hf::nemochonk::v7_rdna3::draft_head_16k_m1_fused_stage12_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)6, false, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*, float const*, float, unsigned int, int*, float*, int*, int*, int*, float*, int, int, bool, float, float, float, float, float, bool, unsigned short const*, int const*, float const*)", true, false},
        {"hf::nemochonk::(anonymous namespace)::nemochonk_turbo_v3_gate_kernel(hf::nemochonk::TurboV3DraftCtrl*, int, int, bool, float, float, float, float, float, bool)", false, false},
    };
    for (const Case& c : kCases) {
        const Signature s = parse_signature(c.sig);
        CHECK(!s.opaque, "MTP kernel must not be opaque: %s", c.sig);
        CHECK(is_known_mtp_kernel(c.sig), "MTP kernel missing from kMtpKnownKernels: %s", c.sig);
        CHECK(s.uses_globals == c.want_glob, "glob mismatch (%d vs %d): %s", s.uses_globals, c.want_glob, c.sig);
        CHECK((s.bank_arg >= 0) == c.want_bank, "bank_arg mismatch (%d vs %d): %s", s.bank_arg, c.want_bank, c.sig);
    }
    std::printf("signatures: %zu audited MTP kernels -> 0 opaque, 100%% classified\n", std::size(kCases));
}

static void test_span_narrowing_and_mtp_tail() {
    alignas(16) static uint8_t scratch[64ULL << 20];
    alignas(16) static uint8_t wbuf[4096], xbuf[4096], y1[4096], y2[4096], res[4096], add[4096], ext[4096], nw1[4096], nw2[4096];
    RegionTable rt;
    rt.add(scratch, sizeof(scratch));
    for (auto* p : {wbuf, xbuf, y1, y2, res, add, ext, nw1, nw2}) rt.add(p, 4096);
    auto resolve = [&](const void* p, Region& out) { return rt.find(p, out); };

    // 1. Disjoint 4 MiB slices of exl3_multi_splitk_f32_lds_kernel (routed_down+gate vs wq+wk+wv+idx_wk).
    const std::string multi_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, true, 4, false, true, 0, false, false, false>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    const Signature ms = parse_signature(multi_sig);
    const void* xp = xbuf;
    FakeExl3MultiArgs ma{}; ma.count = 2; ma.K = 3072; ma.total_N = 1280; ma.rd[0] = wbuf; ma.wr[0] = y1;
    FakeExl3MultiArgs ma3{}; ma3.count = 2; ma3.K = 3072; ma3.total_N = 1280; ma3.rd[0] = wbuf; ma3.wr[0] = y2;
    void* p_slot1 = scratch + 1 * kMtpScratchSlotBytes;
    void* p_slot3 = scratch + 3 * kMtpScratchSlotBytes;
    int M = 1, kg = 4, bank = 0; const void* es = nullptr;
    void* args1[] = {&xp, &ma, &p_slot1, &M, &kg, &es, &bank};
    void* args3[] = {&xp, &ma3, &p_slot3, &M, &kg, &es, &bank};
    std::vector<Access> a1_old, a3_old, a1_new, a3_new;
    CHECK(collect_accesses(ms, args1, resolve, a1_old, true, multi_sig, false), "multi legacy 1");
    CHECK(collect_accesses(ms, args3, resolve, a3_old, true, multi_sig, false), "multi legacy 3");
    CHECK(spans_conflict(a1_old, a3_old), "legacy full-region scratch MUST conflict");
    CHECK(collect_accesses(ms, args1, resolve, a1_new, true, multi_sig, true), "multi known 1");
    CHECK(collect_accesses(ms, args3, resolve, a3_new, true, multi_sig, true), "multi known 3");
    CHECK(!spans_conflict(a1_new, a3_new), "disjoint 4 MiB slots MUST NOT conflict under MTP_KNOWN");

    // 2. Fail-closed on BIASFREE_4B=true, OPT1=true, M>8, and out-of-bounds span.
    const std::string bf_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, false, true, 4, false, true, false>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    std::vector<Access> abf;
    CHECK(collect_accesses(parse_signature(bf_sig), args1, resolve, abf, true, bf_sig, true), "bf4b ok");
    CHECK(spans_conflict(abf, a3_new), "BIASFREE_4B=true must fail closed to full 64 MiB region");

    const std::string opt1_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, false, true, 4, false, false, true>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    std::vector<Access> aopt;
    CHECK(collect_accesses(parse_signature(opt1_sig), args1, resolve, aopt, true, opt1_sig, true), "opt1 ok");
    CHECK(spans_conflict(aopt, a3_new), "OPT1=true must fail closed to full 64 MiB region");

    int M9 = 9; void* args_m9[] = {&xp, &ma, &p_slot1, &M9, &kg, &es, &bank};
    std::vector<Access> am9;
    CHECK(collect_accesses(ms, args_m9, resolve, am9, true, multi_sig, true), "m9 ok");
    CHECK(spans_conflict(am9, a3_new), "M=9 must fail closed to full 64 MiB region");

    void* p_oob = scratch + sizeof(scratch) - 16; // 16B left, span needs 20480B
    void* args_oob[] = {&xp, &ma, &p_oob, &M, &kg, &es, &bank};
    std::vector<Access> aoob;
    CHECK(collect_accesses(ms, args_oob, resolve, aoob, true, multi_sig, true), "oob ok");
    CHECK(spans_conflict(aoob, a3_new), "tail-overflowing span must fail closed to full 64 MiB region");

    // 3. shexp_w1 (FFN_RELU2_ROT=true) -> shexp_w2 (PREROT_IN=true) MUST keep RAW hazard on a1_rot!
    const std::string w1_sig =
        "void hf::exl3_splitk_f32_lds_kernel<4, 8, false, true, false, true, true, false, 0, false, false, false, false>"
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)";
    const std::string w2_sig =
        "void hf::exl3_splitk_m1_mtp_tail_kernel<4, true, false>"
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, int, int, int, hf::MtpNormTail, int const*, int)";
    uint8_t* slot8 = scratch + 8 * kMtpScratchSlotBytes;
    void* a1_rot = slot8;
    void* part_s8 = slot8 + 65536;
    const void* np = nullptr;
    float cs = 1.0f;
    int K = 3072, N1 = 12288, N2 = 3072;
    hf::WideResTail wr_empty{}; hf::LoraTail lr_empty{};
    void* w1_args[] = {&xp, &np, &wbuf, &wbuf, &wbuf, &part_s8, &np, &a1_rot, &wbuf, &cs, &M, &K, &N1, &kg, &es, &bank, &wr_empty, &lr_empty};
    MtpNormTail mt{};
    mt.res_or_x = reinterpret_cast<float*>(res);
    mt.addend = reinterpret_cast<float*>(y1);
    mt.extra = reinterpret_cast<float*>(ext);
    mt.norm_w1 = reinterpret_cast<float*>(nw1);
    mt.out1 = reinterpret_cast<float*>(y2);
    mt.H = 3072; mt.eps = 1e-6f; mt.mode = static_cast<int32_t>(MtpNormTailMode::Add2Norm);
    void* w2_args[] = {&np, &a1_rot, &wbuf, &np, &wbuf, &part_s8, &y1, &N1, &N2, &kg, &mt, &es, &bank};
    std::vector<Access> aw1, aw2_off, aw2_on;
    CHECK(collect_accesses(parse_signature(w1_sig), w1_args, resolve, aw1, true, w1_sig, true), "w1 known");
    CHECK(!collect_accesses(parse_signature(w2_sig), w2_args, resolve, aw2_off, true, w2_sig, false), "MtpNormTail must fail closed when MTP_KNOWN=0");
    CHECK(collect_accesses(parse_signature(w2_sig), w2_args, resolve, aw2_on, true, w2_sig, true), "w2 known");
    CHECK(spans_conflict(aw1, aw2_on), "shexp_w1 -> shexp_w2 MUST preserve RAW on a1_rot");
    // Unrelated slot 9 (routed_up writing `ext`) vs shexp_w1 (slot 8) MUST NOT conflict!
    CHECK(!spans_conflict(aw1, a1_new), "shexp_w1 (slot8) and multi (slot1) MUST NOT conflict");
    // Invalid MtpNormTail mode must fail closed.
    mt.mode = 99;
    CHECK(!collect_accesses(parse_signature(w2_sig), w2_args, resolve, aw2_on, true, w2_sig, true), "invalid MtpNormTail mode must fail closed");
    std::printf("span narrowing & MtpNormTail: 100%% PASS (disjoint slots + RAW preserved + fail-closed)\n");
}

struct TraceCmd {
    const char* name;
    bool known;
    std::vector<Access> acc;
};

static int verify_and_schedule(const std::vector<TraceCmd>& cmds, int max_width, const char* label) {
    std::vector<PlanItem> items(cmds.size());
    for (size_t i = 0; i < cmds.size(); ++i) {
        items[i].known = cmds[i].known;
        items[i].acc = cmds[i].acc;
        items[i].threads = 256;
    }
    const LevelPlan plan = plan_levels(items, max_width);
    const size_t n = cmds.size();
    CHECK(plan.order.size() == n, "%s: order size", label);
    std::vector<int> wave(n, 0), seen(n, 0);
    int w = 0, barriers = 0;
    for (size_t k = 0; k < n; ++k) {
        const int idx = plan.order[k];
        CHECK(idx >= 0 && static_cast<size_t>(idx) < n && !seen[static_cast<size_t>(idx)], "%s: permutation", label);
        seen[static_cast<size_t>(idx)] = 1;
        if (plan.barrier[k]) { ++w; ++barriers; }
        wave[static_cast<size_t>(idx)] = w;
    }
    CHECK(barriers == plan.levels, "%s: barrier count", label);
    // Brute-force RAW/WAR/WAW hazard oracle across EVERY pair (u < v).
    for (size_t u = 0; u < n; ++u) {
        for (size_t v = u + 1; v < n; ++v) {
            const bool dep = !cmds[u].known || !cmds[v].known || spans_conflict(cmds[u].acc, cmds[v].acc);
            if (dep) {
                CHECK(wave[u] < wave[v], "%s: hazard violation %s (w=%d) -> %s (w=%d)",
                      label, cmds[u].name, wave[u], cmds[v].name, wave[v]);
            }
        }
    }
    std::printf("  %-42s : %2zu cmds -> %2d barriers (0 hazard violations)\n", label, n, plan.levels);
    return plan.levels;
}

static std::vector<TraceCmd> build_mtp_trace(int n_steps, bool mtp_known, bool mtp_opt, bool mqa_split, bool v4_cd, bool si2) {
    // Disjoint Region IDs mirroring real MegaSlot NemoChonkEngine allocations.
    auto span = [](uint64_t id, uint64_t off, uint64_t len, bool write) -> Access {
        const uintptr_t base = static_cast<uintptr_t>(0x100000000ULL + (id << 28) + off);
        return Access{Region{base, base + len}, write, false, base};
    };
    enum Buf : uint64_t {
        kGlob = 0, kWeights, kMixed, kTrunkH, kV4Cd, kMtpCat, kMtpRes, kMtpNormed, kMtpScIn,
        kScratch, kDsaQ, kDsaK, kDsaV, kIdxK, kIdxQIn_RoutedOut, kIdxQ, kIdxW, kIdxWScaled,
        kIdxScores, kIdxTopk, kIdxCounts, kMtpKv, kMtpIdxK, kDsaAttnOut, kSubY_ShexpOut,
        kMoeIn, kRouterLogits, kTopkIds, kTopkW, kSmallWs, kA1Rot, kW2Done, kMoeOut, kMtpHidden,
        kTurboCtrl, kDsaFastSc
    };
    auto R = [&](Buf b) { return span(b, 0, 0x1000, false); };
    auto W = [&](Buf b) { return span(b, 0, 0x1000, true); };
    auto SC = [&](int slot, uint64_t off, uint64_t len, bool write) {
        return mtp_known ? span(kScratch, uint64_t(slot) * kMtpScratchSlotBytes + off, len, write)
                         : span(kScratch, 0, 64ULL << 20, write);
    };
    std::vector<TraceCmd> cmds;
    for (int s = 0; s < n_steps; ++s) {
        const bool has_es = (s > 0);
        auto add_es = [&](std::vector<Access>& a) { if (has_es) a.push_back(R(kTurboCtrl)); };
        auto push = [&](const char* nm, std::vector<Access> a) { cmds.push_back({nm, true, std::move(a)}); };
        if (s > 0) push("inc_i32_pred", {W(kTurboCtrl)});
        { std::vector<Access> a = {R(kWeights), R(kTurboCtrl), W(kMixed)}; push("embed_lookup", std::move(a)); }
        if (s == 0 && v4_cd) push("w80_cd_dab", {R(kWeights), R(kTrunkH), W(kV4Cd)});
        const Buf hprev = (s == 0 && v4_cd) ? kV4Cd : (s == 0 ? kTrunkH : kMtpHidden);
        { std::vector<Access> a = {R(kMixed), R(hprev), W(kMtpCat)}; add_es(a); push("rmsnorm_concat_pair", std::move(a)); }
        if (mtp_opt) {
            std::vector<Access> a = {R(kMtpCat), R(kWeights), SC(0, 0, 49152, true), W(kMtpRes), W(kMtpNormed), W(kMtpScIn)};
            add_es(a); push("mtp_linear+dual_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {R(kMtpCat), R(kWeights), SC(0, 0, 49152, true), W(kMtpRes)}; add_es(a); push("mtp_linear", std::move(a)); }
            { std::vector<Access> a = {R(kMtpRes), R(kWeights), W(kMtpNormed), W(kMtpScIn)}; add_es(a); push("dual_rmsnorm", std::move(a)); }
        }
        { std::vector<Access> a = {R(kMtpScIn), R(kWeights), SC(1, 0, 20480, true), W(kMoeIn), W(kRouterLogits)}; add_es(a); push("routed_down+gate", std::move(a)); }
        { std::vector<Access> a = {R(kRouterLogits), R(kWeights), W(kTopkIds), W(kTopkW)}; add_es(a); push("router_topk", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(3, 0, 163840, true), W(kDsaQ), W(kDsaK), W(kDsaV), W(kIdxK)}; add_es(a); push("wq+wk+wv+idx_wk", std::move(a)); }
        { std::vector<Access> a = {R(kDsaK), R(kDsaV), W(kMtpKv), R(kTurboCtrl)}; push("kv_quant_store", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), W(kIdxQIn_RoutedOut)}; add_es(a); push("layernorm_idx_q_in", std::move(a)); }
        { std::vector<Access> a = {R(kIdxQIn_RoutedOut), R(kWeights), SC(5, 0, 16384, true), W(kIdxQ)}; add_es(a); push("idx_wq_b", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(6, 0, 4096, true), W(kIdxW)}; add_es(a); push("idx_weights_proj", std::move(a)); }
        { std::vector<Access> a = {R(kIdxQ), R(kIdxW), W(kIdxQ), W(kIdxWScaled)}; add_es(a); push("idx_q_prepare", std::move(a)); }
        { std::vector<Access> a = {R(kIdxK), R(kWeights), W(kMtpIdxK), R(kTurboCtrl)}; push("idx_k_quant_store", std::move(a)); }
        { std::vector<Access> a = {R(kIdxQ), R(kIdxWScaled), R(kMtpIdxK), W(kIdxScores), R(kTurboCtrl)}; push("idx_stream_decode", std::move(a)); }
        if (si2) {
            { std::vector<Access> a = {R(kIdxScores), W(kIdxScores), R(kTurboCtrl)}; push("idx_merge_s1", std::move(a)); }
            { std::vector<Access> a = {R(kIdxScores), W(kIdxTopk), W(kIdxCounts), R(kTurboCtrl)}; push("idx_merge_s2", std::move(a)); }
        } else {
            { std::vector<Access> a = {R(kIdxScores), W(kIdxTopk), W(kIdxCounts), R(kTurboCtrl)}; push("idx_merge_fast", std::move(a)); }
        }
        {
            std::vector<Access> a = {R(kDsaQ), R(kMtpKv), R(kIdxTopk), R(kIdxCounts), W(kDsaAttnOut), R(kTurboCtrl)};
            if (mqa_split) a.push_back(W(kDsaFastSc));
            push("dsa_sparse_mqa", std::move(a));
        }
        if (mqa_split) { std::vector<Access> a = {R(kDsaFastSc), W(kDsaAttnOut)}; add_es(a); push("mqa_split_reduce", std::move(a)); }
        if (mtp_opt) {
            std::vector<Access> a = {R(kDsaAttnOut), R(kWeights), SC(7, 0, 49152, true), W(kSubY_ShexpOut), W(kMtpRes), W(kMtpNormed)};
            add_es(a); push("wo+add_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {R(kDsaAttnOut), R(kWeights), SC(7, 0, 49152, true), W(kSubY_ShexpOut)}; add_es(a); push("wo", std::move(a)); }
            { std::vector<Access> a = {W(kMtpRes), R(kSubY_ShexpOut), R(kWeights), W(kMtpNormed)}; add_es(a); push("add_rmsnorm", std::move(a)); }
        }
        auto push_routed = [&]() {
            { std::vector<Access> a = {R(kMoeIn), R(kTopkIds), R(kWeights), W(kA1Rot)}; add_es(a); push("moe_w1_m1", std::move(a)); }
            { std::vector<Access> a = {R(kA1Rot), R(kTopkIds), R(kTopkW), R(kWeights), W(kSmallWs), W(kMoeOut), W(kW2Done)}; add_es(a); push("moe_w2_m1", std::move(a)); }
            if (mtp_opt) {
                std::vector<Access> a = {R(kMoeOut), R(kWeights), SC(9, 0, 49152, true), W(kIdxQIn_RoutedOut)};
                add_es(a); push("routed_norm+routed_up", std::move(a));
            } else {
                { std::vector<Access> a = {W(kMoeOut), R(kWeights)}; add_es(a); push("rmsnorm_routed", std::move(a)); }
                { std::vector<Access> a = {R(kMoeOut), R(kWeights), SC(9, 0, 49152, true), W(kIdxQIn_RoutedOut)}; add_es(a); push("routed_up", std::move(a)); }
            }
        };
        if (mtp_opt) push_routed();
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(8, 0, 24576, true), SC(8, 24576, 196608, true)}; add_es(a); push("shexp_w1", std::move(a)); }
        if (mtp_opt) {
            std::vector<Access> a = {SC(8, 0, 24576, false), SC(8, 24576, 49152, true), R(kWeights), W(kSubY_ShexpOut), W(kMtpRes), R(kIdxQIn_RoutedOut), W(kMtpHidden)};
            add_es(a); push("shexp_w2+add2_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {SC(8, 0, 24576, false), SC(8, 24576, 49152, true), R(kWeights), W(kSubY_ShexpOut)}; add_es(a); push("shexp_w2", std::move(a)); }
            push_routed();
            { std::vector<Access> a = {W(kMtpRes), R(kSubY_ShexpOut), R(kIdxQIn_RoutedOut), R(kWeights), W(kMtpHidden)}; add_es(a); push("add2_rmsnorm", std::move(a)); }
        }
        if (mtp_opt) {
            push("dh16_s1+s2+turbo_v3_gate", {R(kWeights), R(kMtpHidden), W(kGlob), W(kTurboCtrl)});
        } else {
            { std::vector<Access> a = {R(kWeights), R(kMtpHidden), W(kGlob)}; add_es(a); push("dh16_s1", std::move(a)); }
            { std::vector<Access> a = {W(kGlob), W(kTurboCtrl)}; add_es(a); push("dh16_s2", std::move(a)); }
            push("turbo_v3_gate", {W(kTurboCtrl)});
        }
    }
    return cmds;
}

static void test_mtp_norm_tail_0ulp() {
    std::mt19937 rng(83);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int H : {128, 768, 3072, 4096}) {
        std::vector<float> r(H), a(H), b(H), w1(H), w2(H), o1_ref(H), o2_ref(H), o1_got(H), o2_got(H), r_ref(H), r_got(H);
        for (int i = 0; i < H; ++i) {
            r[i] = dist(rng); a[i] = dist(rng); b[i] = dist(rng); w1[i] = dist(rng); w2[i] = dist(rng);
        }
        const float eps = 1e-6f;
        for (int mode : {1, 2, 3}) {
            r_ref = r; r_got = r;
            // Independent exact 256-thread float4 reduction reference.
            float warp_sum[8] = {}, lane_sq[256] = {};
            std::vector<float> vbuf(H);
            const int H4 = H >> 2;
            for (int tid = 0; tid < 256; ++tid) {
                float sq = 0.0f;
                for (int it = 0; it < 4; ++it) {
                    const int idx4 = tid + it * 256;
                    if (idx4 < H4) {
                        const int d = idx4 << 2;
                        float v[4];
                        for (int c = 0; c < 4; ++c) {
                            v[c] = (mode == 1) ? r_ref[d + c]
                                 : (mode == 2) ? (r_ref[d + c] + a[d + c])
                                               : (r_ref[d + c] + (a[d + c] + b[d + c]));
                            if (mode >= 2) r_ref[d + c] = v[c];
                            vbuf[d + c] = v[c];
                        }
                        sq = std::fmaf(v[0], v[0], std::fmaf(v[1], v[1], std::fmaf(v[2], v[2], std::fmaf(v[3], v[3], sq))));
                    }
                }
                lane_sq[tid] = sq;
            }
            for (int w = 0; w < 8; ++w) {
                float ws[32]; for (int l = 0; l < 32; ++l) ws[l] = lane_sq[w * 32 + l];
                for (int off = 16; off > 0; off >>= 1) {
                    float nxt[32]; for (int l = 0; l < 32; ++l) nxt[l] = ws[l] + ws[l ^ off];
                    for (int l = 0; l < 32; ++l) ws[l] = nxt[l];
                }
                warp_sum[w] = ws[0];
            }
            float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += warp_sum[w];
            const float inv = 1.0f / std::sqrt(tot / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                o1_ref[d] = (vbuf[d] * inv) * w1[d];
                if (mode == 1) o2_ref[d] = (vbuf[d] * inv) * w2[d];
            }
            MtpNormTail t{r_got.data(), a.data(), b.data(), w1.data(), w2.data(),
                          o1_got.data(), mode == 1 ? o2_got.data() : nullptr, H, eps, mode, 0};
            CHECK(run_mtp_norm_tail_cpu(t), "run_mtp_norm_tail_cpu H=%d mode=%d", H, mode);
            CHECK(std::memcmp(r_ref.data(), r_got.data(), size_t(H) * 4) == 0, "0-ULP res H=%d mode=%d", H, mode);
            CHECK(std::memcmp(o1_ref.data(), o1_got.data(), size_t(H) * 4) == 0, "0-ULP out1 H=%d mode=%d", H, mode);
            if (mode == 1) CHECK(std::memcmp(o2_ref.data(), o2_got.data(), size_t(H) * 4) == 0, "0-ULP out2 H=%d", H);
        }
    }
    std::printf("MtpNormTail CPU parity: 0-ULP bit-exact across H={128,768,3072,4096}, modes={Dual,Add,Add2}\n");
}

int main() {
    test_all_mtp_signatures();
    test_span_narrowing_and_mtp_tail();
    std::printf("MTP graph barrier schedules (max_width=4):\n");
    const int s1_base = verify_and_schedule(build_mtp_trace(1, false, false, true, true, false), 4, "1-step MQA-split baseline (0,0)");
    const int s1_k = verify_and_schedule(build_mtp_trace(1, true, false, true, true, false), 4, "1-step MQA-split +MTP_KNOWN (1,0)");
    const int s1_o = verify_and_schedule(build_mtp_trace(1, false, true, true, true, false), 4, "1-step MQA-split +MTP_OPT (0,1)");
    const int s1_both = verify_and_schedule(build_mtp_trace(1, true, true, true, true, false), 4, "1-step MQA-split +BOTH (1,1)");
    const int s1_ns_base = verify_and_schedule(build_mtp_trace(1, false, false, false, false, false), 4, "1-step no-split/no-cd baseline (0,0)");
    const int s1_ns_both = verify_and_schedule(build_mtp_trace(1, true, true, false, false, false), 4, "1-step no-split/no-cd +BOTH (1,1)");
    const int k3_base = verify_and_schedule(build_mtp_trace(3, false, false, true, true, false), 4, "K=3 TurboV3 baseline (0,0)");
    const int k3_k = verify_and_schedule(build_mtp_trace(3, true, false, true, true, false), 4, "K=3 TurboV3 +MTP_KNOWN (1,0)");
    const int k3_o = verify_and_schedule(build_mtp_trace(3, false, true, true, true, false), 4, "K=3 TurboV3 +MTP_OPT (0,1)");
    const int k3_both = verify_and_schedule(build_mtp_trace(3, true, true, true, true, false), 4, "K=3 TurboV3 +BOTH (1,1)");
    CHECK(s1_k < s1_base && s1_o < s1_base && s1_both < s1_k && s1_both < s1_o, "1-step monotonic barrier drop");
    CHECK(s1_ns_both <= 13 && s1_ns_both < s1_ns_base, "no-split <= 13 barriers");
    CHECK(k3_k < k3_base && k3_o < k3_base && k3_both < k3_k && k3_both < k3_o && k3_both <= 44, "K=3 monotonic barrier drop");
    test_mtp_norm_tail_0ulp();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
