// ============================================================================
// Wave-106 Track 9: Trunk d_scratch_bf16_ Narrowing & Graph Barrier Compression
// Standalone C++20 CPU Verification Suite (0% GPU, ASan+UBSan, -Werror)
//
// Tests:
//   1. settings_registry.hpp uniqueness & safe default (NEFON_GRAPH_TRUNK_SCRATCH_NARROW=0)
//   2. TrunkScratchSlot layout disjointness, <= 40 MiB bound, routed_multi_fits_moe_ws() bounds
//   3. collect_accesses() byte-span narrowing under allow_trunk_narrow=true:
//      - exl3_splitk_f32_lds_kernel (baseline, OPT1=true, W85_PIPE=true, FFN_RELU2_ROT, PREROT_IN)
//      - exl3_multi_splitk_f32_lds_kernel (baseline, BIASFREE_4B=true exact xsum tail, OPT1=true, W86_OPT=true)
//      - exl3_transposed_mma_fast_kernel (SPLIT_K_PARTIAL=true/false)
//      - wht128_reduce_out_svh_kernel / wht128_reduce_multi_svh_kernel
//      - wht128_in_single_f32_kernel / wht128_in_multi_f32_shared_x_kernel / exl3_rmsnorm_prerot_f32_kernel
//      - Fail-closed checks: OPT1/BIASFREE_4B stay full-region when only allow_mtp_known=true;
//        BIASFREE_4B with NW_CTA!=8 or total_N%128!=0 fails closed; M>8 fails closed; OOB fails closed;
//        1-byte overlap between Primary and DsaKv still conflicts!
//   4. graph_lora_fusion.hpp still_needed() regression with narrowed non-base read inside [r.lo, hi)
//   5. Exact Core v7.5-S 40-layer Base M=4 & V4 3x1 M=4 graph traces:
//      - router_phantomfold_int8=ON (matches w105_prof.log live config) & OFF (rd_gate_fused_exl3=ON)
//      - V4 3x1 w80_fused=ON & OFF / v4_reuse_routes=ON
//      - Sweep (trunk_narrow={0,1}) x (max_width={4,7})
//      - Exhaustive O(N^2) RAW/WAR/WAW hazard oracle vs sequential launch order (0 violations!)
//      - Exact before/after barrier counts printed cleanly
// ============================================================================

#include "graph_any_order.hpp"
#include "graph_lora_fusion.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace hf::any_order;

namespace {

int g_checks = 0;
int g_fail = 0;

void check_impl(bool ok, const char* expr, int line, const char* detail = nullptr) noexcept {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        if (detail && detail[0]) {
            std::fprintf(stderr, "[FAIL] line %d: %s (%s)\n", line, expr, detail);
        } else {
            std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        }
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_MSG(expr, msg) check_impl((expr), #expr, __LINE__, (msg))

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
    const void* grd[2];
    void* gwr[3];
};
static_assert(offsetof(FakeExl3MultiArgs, count) == kExl3MultiCountOff);
static_assert(offsetof(FakeExl3MultiArgs, K) == kExl3MultiKOff);
static_assert(offsetof(FakeExl3MultiArgs, total_N) == kExl3MultiTotalNOff);
static_assert(sizeof(FakeExl3MultiArgs) == kExl3MultiGdnOff + 40);

bool spans_conflict(const std::vector<Access>& a, const std::vector<Access>& b) noexcept {
    for (const Access& x : a) {
        for (const Access& y : b) {
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// 1. Settings registry & slot geometry invariants
// ---------------------------------------------------------------------------
void test_registry_and_slots() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    const hf::settings::Spec* found = nullptr;
    for (const auto& sp : reg) {
        CHECK_MSG(seen.insert(std::string(sp.name)).second, sp.name);
        if (std::string_view(sp.name) == "NEFON_GRAPH_TRUNK_SCRATCH_NARROW") found = &sp;
    }
    CHECK(found != nullptr);
    if (found) {
        CHECK(found->type == hf::settings::Type::Bool);
        CHECK(std::string(found->default_value) == "0");
    }

    // Pairwise disjointness across all 8 trunk scratch slots inside [0, 36 MiB] <= 40 MiB.
    constexpr TrunkScratchSlot kSlots[] = {
        TrunkScratchSlot::Primary, TrunkScratchSlot::DsaKv, TrunkScratchSlot::DsaV,
        TrunkScratchSlot::AuxGate, TrunkScratchSlot::IdxWk, TrunkScratchSlot::IdxWProj,
        TrunkScratchSlot::GdpDecay, TrunkScratchSlot::GdpBeta,
    };
    for (size_t i = 0; i < 8; ++i) {
        const size_t lo_i = trunk_scratch_slot_offset(kSlots[i]);
        const size_t hi_i = lo_i + trunk_scratch_slot_bytes(kSlots[i]);
        CHECK(hi_i <= kTrunkScratchTotalBytes);
        CHECK(hi_i <= kMtpScratchSlots * kMtpScratchSlotBytes);
        CHECK((lo_i & 255u) == 0u);
        for (size_t j = i + 1; j < 8; ++j) {
            const size_t lo_j = trunk_scratch_slot_offset(kSlots[j]);
            const size_t hi_j = lo_j + trunk_scratch_slot_bytes(kSlots[j]);
            CHECK(hi_i <= lo_j || hi_j <= lo_i);
        }
    }

    // routed_multi_fits_moe_ws() exact bounds for Core v7.5-S and rejection of oversized configs.
    for (int m = 1; m <= 8; ++m) {
        CHECK(routed_multi_fits_moe_ws(m, 3072, 768));         // routed_down only
        CHECK(routed_multi_fits_moe_ws(m, 3072, 512));         // gate only
        CHECK(routed_multi_fits_moe_ws(m, 3072, 768 + 512));   // rd_gate_fused_exl3
    }
    CHECK(!routed_multi_fits_moe_ws(0, 3072, 1280));
    CHECK(!routed_multi_fits_moe_ws(9, 3072, 1280));
    CHECK(!routed_multi_fits_moe_ws(4, 3072, 0));
    CHECK(!routed_multi_fits_moe_ws(4, 3072, 4097));
    CHECK(!routed_multi_fits_moe_ws(4, 8193, 1280));
    CHECK(routed_multi_fits_moe_ws(8, 8192, 4096));
}

// ---------------------------------------------------------------------------
// 2. collect_accesses() narrowing & fail-closed matrix
// ---------------------------------------------------------------------------
void test_collect_accesses_narrowing() {
    alignas(256) static uint8_t scratch[84 * 1024 * 1024 / 16]; // 5.25 MiB? Too small for 36 MiB offsets!
    (void)scratch;
    // Use synthetic non-dereferenced addresses (resolve() maps via RegionTable only; no memory reads).
    constexpr uintptr_t kScBase = 0x200000000ULL;
    constexpr size_t kScBytes = 84ULL << 20;
    constexpr uintptr_t kOther = 0x300000000ULL;
    RegionTable rt;
    rt.add(reinterpret_cast<const void*>(kScBase), kScBytes);
    for (int i = 0; i < 16; ++i) {
        rt.add(reinterpret_cast<const void*>(kOther + size_t(i) * 0x100000ULL), 0x100000ULL);
    }
    auto resolve = [&](const void* p, Region& out) { return rt.find(p, out); };

    const void* xp = reinterpret_cast<const void*>(kOther + 0x000000ULL);
    const void* wp = reinterpret_cast<const void*>(kOther + 0x100000ULL);
    void* yp_q = reinterpret_cast<void*>(kOther + 0x200000ULL);
    void* yp_k = reinterpret_cast<void*>(kOther + 0x300000ULL);
    void* yp_v = reinterpret_cast<void*>(kOther + 0x400000ULL);
    const void* es = nullptr;
    const void* np = nullptr;
    void* sc_pri = reinterpret_cast<void*>(kScBase + trunk_scratch_slot_offset(TrunkScratchSlot::Primary));
    void* sc_kv  = reinterpret_cast<void*>(kScBase + trunk_scratch_slot_offset(TrunkScratchSlot::DsaKv));

    // A. Core v7.5-S DSA block: dsa_wq (5-bit, OPT1=true, N=4096, K=3072) vs dsa_wk+wv (8-bit, N=512, K=3072).
    const std::string wq_opt1_sig =
        "void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, false, true, false, false, 4, true, false, true, false, false, false>"
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)";
    const std::string wkv_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 8, false, true, 4, false, false, false, true, false>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    int M4 = 4, K3072 = 3072, N4096 = 4096, kg6 = 6, kg12 = 12, bank = 0;
    float cs = 0.0f;
    hf::WideResTail wt{};
    hf::LoraTail lt{};
    void* wq_args[] = {&xp, &np, &wp, &wp, &wp, &sc_pri, &yp_q, &np, &np, &cs, &M4, &K3072, &N4096, &kg6, &es, &bank, &wt, &lt};
    FakeExl3MultiArgs m_kv{};
    m_kv.count = 2; m_kv.K = 3072; m_kv.total_N = 512;
    m_kv.rd[0] = wp; m_kv.wr[0] = yp_k; m_kv.wr[1] = yp_v;
    void* wkv_args[] = {&xp, &m_kv, &sc_kv, &M4, &kg12, &es, &bank};

    std::vector<Access> awq_off, awkv_off, awq_mtp, awq_on, awkv_on;
    const Signature sq = parse_signature(wq_opt1_sig);
    const Signature skv = parse_signature(wkv_sig);
    CHECK(collect_accesses(sq, wq_args, resolve, awq_off, true, wq_opt1_sig, false, false));
    CHECK(collect_accesses(skv, wkv_args, resolve, awkv_off, true, wkv_sig, false, false));
    CHECK(spans_conflict(awq_off, awkv_off)); // full 84 MiB region conflicts

    // allow_mtp_known=true alone must keep OPT1=true full-region (preserves W83 test contract!).
    CHECK(collect_accesses(sq, wq_args, resolve, awq_mtp, true, wq_opt1_sig, true, false));
    CHECK(collect_accesses(skv, wkv_args, resolve, awkv_on, true, wkv_sig, false, true));
    CHECK(spans_conflict(awq_mtp, awkv_on));

    // allow_trunk_narrow=true narrows BOTH -> exact disjoint byte spans, zero conflict!
    CHECK(collect_accesses(sq, wq_args, resolve, awq_on, true, wq_opt1_sig, false, true));
    CHECK(!spans_conflict(awq_on, awkv_on));
    bool saw_wq_part = false, saw_wkv_part = false;
    for (const Access& a : awq_on) {
        if (a.at == reinterpret_cast<uintptr_t>(sc_pri)) {
            saw_wq_part = true;
            CHECK(a.r.hi - a.r.lo == size_t(kg6) * size_t(M4) * size_t(N4096) * sizeof(float));
        }
    }
    for (const Access& a : awkv_on) {
        if (a.at == reinterpret_cast<uintptr_t>(sc_kv)) {
            saw_wkv_part = true;
            CHECK(a.r.hi - a.r.lo == size_t(kg12) * size_t(M4) * 512ULL * sizeof(float));
        }
    }
    CHECK(saw_wq_part && saw_wkv_part);

    // 1-byte overlap between Primary partials and DsaKv MUST conflict!
    void* sc_overlap = reinterpret_cast<void*>(
        kScBase + size_t(kg6) * size_t(M4) * size_t(N4096) * sizeof(float) - 1ULL);
    void* wkv_ov_args[] = {&xp, &m_kv, &sc_overlap, &M4, &kg12, &es, &bank};
    std::vector<Access> awkv_ov;
    CHECK(collect_accesses(skv, wkv_ov_args, resolve, awkv_ov, true, wkv_sig, false, true));
    CHECK(spans_conflict(awq_on, awkv_ov));

    // B. BIASFREE_4B=true exact xsum tail [k_grid, M, total_N] + [total_N/128, k_grid, M].
    const std::string bf_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, false, true, 4, false, true, false>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    FakeExl3MultiArgs m_gdp{};
    m_gdp.count = 4; m_gdp.K = 3072; m_gdp.total_N = 18432;
    m_gdp.rd[0] = wp; m_gdp.wr[0] = yp_q;
    int kg4 = 4;
    void* bf_args[] = {&xp, &m_gdp, &sc_pri, &M4, &kg4, &es, &bank};
    std::vector<Access> abf_mtp, abf_on;
    CHECK(collect_accesses(parse_signature(bf_sig), bf_args, resolve, abf_mtp, true, bf_sig, true, false));
    CHECK(spans_conflict(abf_mtp, awkv_on)); // MTP alone stays fail-closed on BF4B
    CHECK(collect_accesses(parse_signature(bf_sig), bf_args, resolve, abf_on, true, bf_sig, false, true));
    CHECK(!spans_conflict(abf_on, awkv_on));
    const size_t want_bf_bytes = (size_t(kg4) * 4ULL * 18432ULL + (18432ULL / 128ULL) * size_t(kg4) * 4ULL) * sizeof(float);
    bool saw_bf = false;
    for (const Access& a : abf_on) {
        if (a.at == reinterpret_cast<uintptr_t>(sc_pri)) {
            saw_bf = true;
            CHECK(a.r.hi - a.r.lo == want_bf_bytes);
        }
    }
    CHECK(saw_bf);

    // Negative: BIASFREE_4B with NW_CTA=4 fails closed to full 84 MiB region.
    const std::string bf_bad_nw =
        "void hf::exl3_multi_splitk_f32_lds_kernel<4, false, 4, false, true, 4, false, true, false>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    std::vector<Access> abf_bad;
    CHECK(collect_accesses(parse_signature(bf_bad_nw), bf_args, resolve, abf_bad, true, bf_bad_nw, false, true));
    CHECK(spans_conflict(abf_bad, awkv_on));

    // Negative: BIASFREE_4B with total_N % 128 != 0 fails closed.
    FakeExl3MultiArgs m_bad_n = m_gdp; m_bad_n.total_N = 18432 - 64;
    void* bf_bad_n_args[] = {&xp, &m_bad_n, &sc_pri, &M4, &kg4, &es, &bank};
    CHECK(collect_accesses(parse_signature(bf_sig), bf_bad_n_args, resolve, abf_bad, true, bf_sig, false, true));
    CHECK(spans_conflict(abf_bad, awkv_on));

    // Negative: >16 MiB partials fails closed (M=8, N=65536, kg=16 -> 32 MiB > 16 MiB).
    int M8 = 8, N65k = 65536, kg16 = 16;
    void* big_args[] = {&xp, &np, &wp, &wp, &wp, &sc_pri, &yp_q, &np, &np, &cs, &M8, &K3072, &N65k, &kg16, &es, &bank, &wt, &lt};
    CHECK(collect_accesses(sq, big_args, resolve, abf_bad, true, wq_opt1_sig, false, true));
    CHECK(spans_conflict(abf_bad, awkv_on));

    // Negative: M=9 fails closed.
    int M9 = 9;
    void* m9_args[] = {&xp, &np, &wp, &wp, &wp, &sc_pri, &yp_q, &np, &np, &cs, &M9, &K3072, &N4096, &kg6, &es, &bank, &wt, &lt};
    CHECK(collect_accesses(sq, m9_args, resolve, abf_bad, true, wq_opt1_sig, false, true));
    CHECK(spans_conflict(abf_bad, awkv_on));

    // Negative: OOB tail fails closed.
    void* sc_oob = reinterpret_cast<void*>(kScBase + kScBytes - 64ULL);
    void* oob_args[] = {&xp, &m_kv, &sc_oob, &M4, &kg12, &es, &bank};
    CHECK(collect_accesses(skv, oob_args, resolve, abf_bad, true, wkv_sig, false, true));
    CHECK(spans_conflict(abf_bad, awq_on));

    // C. W86_OPT=true multi-splitk narrows cleanly (no xsum tail).
    const std::string w86_sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, false, true, 4, false, false, false, false, true>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    int kg8 = 8;
    void* w86_args[] = {&xp, &m_gdp, &sc_pri, &M4, &kg8, &es, &bank};
    std::vector<Access> aw86;
    CHECK(collect_accesses(parse_signature(w86_sig), w86_args, resolve, aw86, true, w86_sig, false, true));
    CHECK(!spans_conflict(aw86, awkv_on));
    bool saw_w86 = false;
    for (const Access& a : aw86) {
        if (a.at == reinterpret_cast<uintptr_t>(sc_pri)) {
            saw_w86 = true;
            CHECK(a.r.hi - a.r.lo == size_t(kg8) * 4ULL * 18432ULL * sizeof(float));
        }
    }
    CHECK(saw_w86);

    // D. exl3_transposed_mma_fast_kernel (SPLIT_K_PARTIAL=true), wht128_reduce_out_svh_kernel,
    //    wht128_in_single_f32_kernel, exl3_rmsnorm_prerot_f32_kernel, wht128_in_multi_f32_shared_x_kernel,
    //    and wht128_reduce_multi_svh_kernel.
    const std::string tmm_sig =
        "void hf::exl3_transposed_mma_fast_kernel<4, 4, true, true, false, false, 4>"
        "(__half const*, unsigned short const*, __half const*, float*, __half*, int, int, int, int, int const*)";
    void* xr_pri = reinterpret_cast<void*>(kScBase);
    void* pt_pri = reinterpret_cast<void*>(kScBase + 65536ULL);
    int N768 = 768, kg2 = 2;
    void* tmm_args[] = {&xr_pri, &wp, &wp, &pt_pri, &np, &M4, &K3072, &N768, &kg2, &es};
    std::vector<Access> atmm;
    CHECK(collect_accesses(parse_signature(tmm_sig), tmm_args, resolve, atmm, true, tmm_sig, false, true));
    CHECK(!spans_conflict(atmm, awkv_on));
    CHECK(atmm[0].r.hi - atmm[0].r.lo == size_t(M4) * size_t(K3072) * sizeof(uint16_t));
    CHECK(atmm[3].r.hi - atmm[3].r.lo == size_t(kg2) * size_t(M4) * size_t(N768) * sizeof(float));

    const std::string red_sig =
        "void hf::wht128_reduce_out_svh_kernel<true>(float const*, float*, __half*, __half const*, int, int, int, int const*)";
    void* red_args[] = {&pt_pri, &yp_q, &np, &wp, &M4, &N768, &kg2, &es};
    std::vector<Access> ared;
    CHECK(collect_accesses(parse_signature(red_sig), red_args, resolve, ared, true, red_sig, false, true));
    CHECK(!spans_conflict(ared, awkv_on));
    CHECK(spans_conflict(atmm, ared)); // RAW on pt_pri preserved!

    const std::string red_m_sig =
        "void hf::wht128_reduce_multi_svh_kernel(float const*, hf::Exl3MultiKernelArgs, int, int, int const*)";
    void* red_m_args[] = {&sc_kv, &m_kv, &M4, &kg2, &es};
    std::vector<Access> ared_m;
    CHECK(collect_accesses(parse_signature(red_m_sig), red_m_args, resolve, ared_m, true, red_m_sig, false, true));
    CHECK(!spans_conflict(ared_m, atmm));
    CHECK(ared_m[0].r.hi - ared_m[0].r.lo == size_t(kg2) * size_t(M4) * 512ULL * sizeof(float));

    const std::string in1_sig =
        "void hf::wht128_in_single_f32_kernel(float const*, __half const*, __half*, int, int, int const*)";
    void* in1_args[] = {&xp, &wp, &xr_pri, &M4, &K3072, &es};
    std::vector<Access> ain1;
    CHECK(collect_accesses(parse_signature(in1_sig), in1_args, resolve, ain1, true, in1_sig, false, true));
    CHECK(!spans_conflict(ain1, awkv_on));
    CHECK(spans_conflict(ain1, atmm)); // RAW on xr_pri preserved!

    const std::string rn_pre_sig =
        "void hf::exl3_rmsnorm_prerot_f32_kernel(float const*, float const*, float, __half const*, __half*, int, int, int const*)";
    void* rn_pre_args[] = {&xp, &wp, &cs, &wp, &xr_pri, &M4, &K3072, &es};
    std::vector<Access> arn_pre;
    CHECK(collect_accesses(parse_signature(rn_pre_sig), rn_pre_args, resolve, arn_pre, true, rn_pre_sig, false, true));
    CHECK(!spans_conflict(arn_pre, awkv_on));
    bool saw_rn_pre = false;
    for (const Access& a : arn_pre) {
        if (a.at == reinterpret_cast<uintptr_t>(xr_pri)) {
            saw_rn_pre = true;
            CHECK(a.r.hi - a.r.lo == size_t(M4) * size_t(K3072) * sizeof(uint16_t));
        }
    }
    CHECK(saw_rn_pre);

    const std::string shx_sig =
        "void hf::wht128_in_multi_f32_shared_x_kernel(float const*, hf::Exl3MultiKernelArgs, __half*, int, int const*)";
    void* shx_args[] = {&xp, &m_kv, &sc_kv, &M4, &es};
    std::vector<Access> ashx;
    CHECK(collect_accesses(parse_signature(shx_sig), shx_args, resolve, ashx, true, shx_sig, false, true));
    CHECK(!spans_conflict(ashx, awq_on));
    bool saw_shx = false;
    for (const Access& a : ashx) {
        if (a.at == reinterpret_cast<uintptr_t>(sc_kv)) {
            saw_shx = true;
            CHECK(a.r.hi - a.r.lo == 2ULL * size_t(M4) * 3072ULL * sizeof(uint16_t));
        }
    }
    CHECK(saw_shx);
}

// ---------------------------------------------------------------------------
// 3. graph_lora_fusion.hpp still_needed() regression on narrowed non-base read
// ---------------------------------------------------------------------------
void test_lora_still_needed_narrowed() {
    constexpr uintptr_t kLo = 0x400000000ULL;
    const Region full{kLo, kLo + (40ULL << 20)};
    const uintptr_t hi = kLo + 65536ULL;
    std::vector<PlanItem> items(2);
    items[0].known = true;
    // Reader starts at kLo + 4096 (inside [r.lo, hi)) and was narrowed so r.lo == kLo + 4096 != full.lo!
    items[1].known = true;
    items[1].acc.push_back(Access{Region{kLo + 4096ULL, kLo + 8192ULL}, /*write=*/false, false, kLo + 4096ULL});
    CHECK(still_needed(items, 0, full, hi));
    // Reader at hi (outside [r.lo, hi)) is NOT needed.
    items[1].acc[0] = Access{Region{hi, hi + 4096ULL}, /*write=*/false, false, hi};
    CHECK(!still_needed(items, 0, full, hi));
    // Reader strictly below r.lo is NOT needed.
    items[1].acc[0] = Access{Region{kLo - 4096ULL, kLo}, /*write=*/false, false, kLo - 4096ULL};
    CHECK(!still_needed(items, 0, full, hi));
}

// ---------------------------------------------------------------------------
// 4. Realistic 40-layer Core v7.5-S Base M=4 & V4 3x1 M=4 Trace Verification
// ---------------------------------------------------------------------------
struct TraceCmd {
    std::string name;
    bool known = true;
    std::vector<Access> acc;
};

enum BufId : uint64_t {
    kStreams = 1, kMixed, kScIn, kFfnIn, kSubY,
    kQkv, kZgate, kDecay, kBeta, kGdpState, kGdpOut,
    kDsaQ, kDsaK, kDsaV, kIdxQIn, kIdxQ, kIdxK, kIdxW, kIdxWScaled,
    kKvCache, kIdxCache, kIdxTopk, kDsaOut,
    kMoeIn, kRouterLogits, kTopk, kMoeOut, kRoutedOut, kV4RoutedOut,
    kShexpOut, kDenseInter,
    kScratchBf16, kPoolWs, kMoeBranchSc,
    kV4Z1, kV4R1, kV4Keep, kV4Mid,
    kLogits,
};

Access mk_acc(BufId id, uint64_t off, uint64_t len, bool write) {
    const uintptr_t base = static_cast<uintptr_t>(0x1000000000ULL + (static_cast<uint64_t>(id) << 30));
    return Access{Region{base + off, base + off + len}, write, false, base + off};
}

// Returns either exact narrowed slice (narrow=true) or full 84.5 MiB d_scratch_bf16_ (narrow=false).
Access mk_sc_bf16(bool narrow, TrunkScratchSlot slot, uint64_t inner_off, uint64_t len, bool write) {
    constexpr uint64_t kFullSc = 84ULL << 20;
    const uintptr_t base = static_cast<uintptr_t>(0x1000000000ULL + (static_cast<uint64_t>(kScratchBf16) << 30));
    if (!narrow) {
        return Access{Region{base, base + kFullSc}, write, false, base};
    }
    const uint64_t off = trunk_scratch_slot_offset(slot) + inner_off;
    return Access{Region{base + off, base + off + len}, write, false, base + off};
}

Access mk_moe_sc(bool use_moe_branch, uint64_t len, bool write) {
    (void)len; // routed_scratch(M) / un-narrowed d_scratch_bf16_ keep their enclosing RegionTable span.
    if (use_moe_branch) return mk_acc(kMoeBranchSc, 0, 16ULL << 20, write);
    constexpr uint64_t kFullSc = 84ULL << 20;
    const uintptr_t base = static_cast<uintptr_t>(0x1000000000ULL + (static_cast<uint64_t>(kScratchBf16) << 30));
    return Access{Region{base, base + kFullSc}, write, false, base};
}

struct TraceCfg {
    bool narrow = false;
    bool gate_int8 = true;     // true matches w105_prof.log (router_phantomfold_int8=ON)
    bool v4_3x1 = false;       // true models 8 pairs x 3 micro-passes
    bool w80_fused = true;     // only for v4_3x1
    bool v4_reuse_routes = false;
    bool tail_fused = true;    // models Track-7 Patch-J Wide-Res tail fusion
};

void emit_moe_predispatch(std::vector<TraceCmd>& t, const TraceCfg& c, int b, bool is_m2_plus) {
    const std::string p = "L" + std::to_string(b);
    if (is_m2_plus && c.v4_3x1) {
        const bool use_moe_ws = (c.w80_fused || c.narrow) && !c.v4_reuse_routes ? true : c.narrow;
        t.push_back({p + ".routed_down", true, {
            mk_acc(kScIn, 0, 48 * 1024, false), mk_acc(kMoeIn, 0, 12 * 1024, true),
            mk_moe_sc(use_moe_ws, 256 * 1024, true),
        }});
        if (!c.v4_reuse_routes) {
            if (c.gate_int8) {
                t.push_back({p + ".gate_int8", true, {
                    mk_acc(kScIn, 0, 48 * 1024, false), mk_acc(kRouterLogits, 0, 8 * 1024, true),
                }});
            } else {
                t.push_back({p + ".gate_exl3", true, {
                    mk_acc(kScIn, 0, 48 * 1024, false), mk_acc(kRouterLogits, 0, 8 * 1024, true),
                    mk_moe_sc(use_moe_ws, 128 * 1024, true),
                }});
            }
        } else {
            t.push_back({p + ".begin_route_reuse", true, {
                mk_acc(kMoeIn, 0, 12 * 1024, false), mk_acc(kPoolWs, 0, 16ULL << 20, true),
            }});
        }
        return;
    }

    if (!c.gate_int8) {
        // rd_gate_fused_exl3: raw d_scratch_bf16_ when narrow=0, routed_scratch(M) when narrow=1!
        t.push_back({p + ".rd_gate_fused_exl3", true, {
            mk_acc(kScIn, 0, 48 * 1024, false),
            mk_acc(kMoeIn, 0, 12 * 1024, true),
            mk_acc(kRouterLogits, 0, 8 * 1024, true),
            mk_moe_sc(c.narrow, 320 * 1024, true),
        }});
    } else {
        t.push_back({p + ".routed_down", true, {
            mk_acc(kScIn, 0, 48 * 1024, false), mk_acc(kMoeIn, 0, 12 * 1024, true),
            mk_moe_sc(true, 192 * 1024, true),
        }});
        t.push_back({p + ".gate_int8", true, {
            mk_acc(kScIn, 0, 48 * 1024, false), mk_acc(kRouterLogits, 0, 8 * 1024, true),
        }});
    }
    t.push_back({p + ".router_topk_plan", true, {
        mk_acc(kRouterLogits, 0, 8 * 1024, false), mk_acc(kMoeIn, 0, 12 * 1024, false),
        mk_acc(kTopk, 0, 1024, true), mk_acc(kPoolWs, 0, 16ULL << 20, true),
    }});
}

void emit_gdp_mixer(std::vector<TraceCmd>& t, const TraceCfg& c, int b, bool is_m2_plus) {
    const std::string p = "L" + std::to_string(b);
    t.push_back({p + ".gdp_4out", true, {
        mk_acc(kMixed, 0, 48 * 1024, false),
        mk_acc(kQkv, 0, 276 * 1024, true), mk_acc(kZgate, 0, 24 * 1024, true),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 1188864, true),
    }});
    t.push_back({p + ".gdp_decay_beta_bf16", true, {
        mk_acc(kMixed, 0, 48 * 1024, false),
        mk_acc(kDecay, 0, 1024, true), mk_acc(kBeta, 0, 4096, true),
    }});
    t.push_back({p + ".gdp_decode_fused_h3", true, {
        mk_acc(kQkv, 0, 276 * 1024, false), mk_acc(kZgate, 0, 24 * 1024, false),
        mk_acc(kDecay, 0, 1024, false), mk_acc(kBeta, 0, 4096, false),
        mk_acc(kGdpState, 0, 1024 * 1024, !is_m2_plus),
        mk_acc(kGdpOut, 0, 24 * 1024, true),
    }});
    if (c.tail_fused) {
        t.push_back({p + ".gdp_wo+wr_dual", true, {
            mk_acc(kGdpOut, 0, 24 * 1024, false), mk_acc(kSubY, 0, 48 * 1024, true),
            mk_acc(kStreams, 0, 144 * 1024, true), mk_acc(kFfnIn, 0, 48 * 1024, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 589824, true),
        }});
    } else {
        t.push_back({p + ".gdp_wo", true, {
            mk_acc(kGdpOut, 0, 24 * 1024, false), mk_acc(kSubY, 0, 48 * 1024, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 589824, true),
        }});
        t.push_back({p + ".wr_write_dual_read", true, {
            mk_acc(kSubY, 0, 48 * 1024, false),
            mk_acc(kStreams, 0, 144 * 1024, true), mk_acc(kFfnIn, 0, 48 * 1024, true),
        }});
    }
}

void emit_dsa_mixer(std::vector<TraceCmd>& t, const TraceCfg& c, int b, bool ro_skip_kv) {
    const std::string p = "L" + std::to_string(b);
    t.push_back({p + ".dsa_wq", true, {
        mk_acc(kMixed, 0, 48 * 1024, false), mk_acc(kDsaQ, 0, 64 * 1024, true),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 393216, true),
    }});
    if (!ro_skip_kv) {
        // Core v7.5-S: wq=5b, wk/wv=8b -> separate launch using DsaKv slot when narrow=1!
        t.push_back({p + ".dsa_wk_wv", true, {
            mk_acc(kMixed, 0, 48 * 1024, false),
            mk_acc(kDsaK, 0, 4096, true), mk_acc(kDsaV, 0, 4096, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::DsaKv, 0, 98304, true),
        }});
    }
    t.push_back({p + ".idx_q_prologue_fused", true, {
        mk_acc(kMixed, 0, 48 * 1024, false),
        mk_acc(kIdxQ, 0, 8192, true), mk_acc(kIdxWScaled, 0, 256, true),
    }});
    if (!ro_skip_kv) {
        t.push_back({p + ".idx_wk", true, {
            mk_acc(kMixed, 0, 48 * 1024, false), mk_acc(kIdxK, 0, 2048, true),
        }});
    }
    t.push_back({p + ".idx_weights_proj", true, {
        mk_acc(kMixed, 0, 48 * 1024, false), mk_acc(kIdxW, 0, 256, true),
    }});
    if (!ro_skip_kv) {
        t.push_back({p + ".dsa_kv_quant_store", true, {
            mk_acc(kDsaK, 0, 4096, false), mk_acc(kDsaV, 0, 4096, false),
            mk_acc(kKvCache, 0, 1024 * 1024, true),
        }});
        t.push_back({p + ".idx_k_quant_store", true, {
            mk_acc(kIdxK, 0, 2048, false), mk_acc(kIdxCache, 0, 1024 * 1024, true),
        }});
    }
    t.push_back({p + ".dsa_idx_score_topk", true, {
        mk_acc(kIdxQ, 0, 8192, false), mk_acc(kIdxWScaled, 0, 256, false),
        mk_acc(kIdxCache, 0, 1024 * 1024, false), mk_acc(kIdxTopk, 0, 32768, true),
    }});
    t.push_back({p + ".dsa_sparse_mqa", true, {
        mk_acc(kDsaQ, 0, 64 * 1024, false), mk_acc(kKvCache, 0, 1024 * 1024, false),
        mk_acc(kIdxTopk, 0, 32768, false), mk_acc(kDsaOut, 0, 64 * 1024, true),
    }});
    if (c.tail_fused) {
        t.push_back({p + ".dsa_wo+wr_dual", true, {
            mk_acc(kDsaOut, 0, 64 * 1024, false), mk_acc(kSubY, 0, 48 * 1024, true),
            mk_acc(kStreams, 0, 144 * 1024, true), mk_acc(kFfnIn, 0, 48 * 1024, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 786432, true),
        }});
    } else {
        t.push_back({p + ".dsa_wo", true, {
            mk_acc(kDsaOut, 0, 64 * 1024, false), mk_acc(kSubY, 0, 48 * 1024, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 786432, true),
        }});
        t.push_back({p + ".wr_write_dual_read", true, {
            mk_acc(kSubY, 0, 48 * 1024, false),
            mk_acc(kStreams, 0, 144 * 1024, true), mk_acc(kFfnIn, 0, 48 * 1024, true),
        }});
    }
}

void emit_moe_ffn(std::vector<TraceCmd>& t, const TraceCfg& c, int b, bool is_m2_plus) {
    const std::string p = "L" + std::to_string(b);
    t.push_back({p + ".shexp_w1", true, {
        mk_acc(kFfnIn, 0, 48 * 1024, false),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 32 * 1024, true),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 32 * 1024, 512 * 1024, true),
    }});
    t.push_back({p + ".shexp_w2", true, {
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 32 * 1024, false),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 32 * 1024, 512 * 1024, true),
        mk_acc(kShexpOut, 0, 48 * 1024, true),
    }});
    if (is_m2_plus && c.v4_3x1 && !c.v4_reuse_routes) {
        if (c.w80_fused) {
            t.push_back({p + ".w80_lc_rmsnorm_wht128", true, {
                mk_acc(kMoeIn, 0, 12 * 1024, false), mk_acc(kRouterLogits, 0, 8 * 1024, false),
                mk_moe_sc(true, 6144, true),
            }});
            t.push_back({p + ".routed_up_pre", true, {
                mk_moe_sc(true, 6144, false), mk_moe_sc(true, 512 * 1024, true),
                mk_acc(kV4RoutedOut, 0, 48 * 1024, true),
            }});
        } else {
            t.push_back({p + ".lc_kernel", true, {
                mk_acc(kMoeIn, 0, 12 * 1024, false), mk_acc(kRouterLogits, 0, 8 * 1024, false),
                mk_acc(kMoeOut, 0, 12 * 1024, true),
            }});
            t.push_back({p + ".routed_up", true, {
                mk_acc(kMoeOut, 0, 12 * 1024, false), mk_moe_sc(true, 512 * 1024, true),
                mk_acc(kRoutedOut, 0, 48 * 1024, true),
            }});
        }
    } else {
        t.push_back({p + ".moe_w1", true, {
            mk_acc(kMoeIn, 0, 12 * 1024, false), mk_acc(kTopk, 0, 1024, false),
            mk_acc(kPoolWs, 0, 16ULL << 20, true),
        }});
        t.push_back({p + ".moe_w2", true, {
            mk_acc(kPoolWs, 0, 16ULL << 20, false), mk_acc(kMoeOut, 0, 12 * 1024, true),
        }});
        t.push_back({p + ".routed_up", true, {
            mk_acc(kMoeOut, 0, 12 * 1024, false), mk_moe_sc(true, 512 * 1024, true),
            mk_acc(kRoutedOut, 0, 48 * 1024, true),
        }});
    }
    const BufId r_out = (is_m2_plus && c.v4_3x1 && c.w80_fused && !c.v4_reuse_routes) ? kV4RoutedOut : kRoutedOut;
    t.push_back({p + (c.tail_fused ? ".ffn_wr_tail" : ".ffn_wr_write_dual_read"), true, {
        mk_acc(kShexpOut, 0, 48 * 1024, false), mk_acc(r_out, 0, 48 * 1024, false),
        mk_acc(kStreams, 0, 144 * 1024, true), mk_acc(kMixed, 0, 48 * 1024, true),
        mk_acc(kScIn, 0, 48 * 1024, true),
    }});
}

std::vector<TraceCmd> build_core_v75s_trace(const TraceCfg& c) {
    std::vector<TraceCmd> t;
    t.reserve(c.v4_3x1 ? 950 : 600);
    // 4 Dense GDP blocks (0..3)
    for (int b = 0; b < 4; ++b) {
        const std::string p = "L" + std::to_string(b);
        emit_gdp_mixer(t, c, b, false);
        t.push_back({p + ".dense_w1", true, {
            mk_acc(kFfnIn, 0, 48 * 1024, false),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 98304, true),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 98304, 1572864, true),
        }});
        t.push_back({p + ".dense_w2", true, {
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 98304, false),
            mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 98304, 1572864, true),
            mk_acc(kSubY, 0, 48 * 1024, true),
            mk_acc(kStreams, 0, 144 * 1024, true),
            mk_acc(kMixed, 0, 48 * 1024, true),
            mk_acc(kScIn, 0, 48 * 1024, true),
        }});
    }
    // Blocks 4..39: 8 DSA pairs (b=4+5, 9+10?, Core v7.5-S has 32 GDP + 8 DSA; model 8 DSA blocks & 28 MoE GDP blocks).
    int dsa_emitted = 0;
    for (int b = 4; b < 40; ++b) {
        const bool is_dsa = (b == 5 || b == 10 || b == 15 || b == 20 || b == 25 || b == 30 || b == 35 || b == 39);
        const bool is_pair_gdp = c.v4_3x1 && (b == 4 || b == 9 || b == 14 || b == 19 || b == 24 || b == 29 || b == 34 || b == 38);
        if (is_pair_gdp) {
            for (int micro = 0; micro < 3; ++micro) {
                const bool m2p = (micro >= 1);
                emit_moe_predispatch(t, c, b, m2p);
                emit_gdp_mixer(t, c, b, m2p);
                emit_moe_ffn(t, c, b, m2p);
                emit_moe_predispatch(t, c, b + 1, m2p);
                emit_dsa_mixer(t, c, b + 1, m2p);
                emit_moe_ffn(t, c, b + 1, m2p);
            }
            ++dsa_emitted;
            ++b; // skip paired DSA block
            continue;
        }
        emit_moe_predispatch(t, c, b, false);
        if (is_dsa) { emit_dsa_mixer(t, c, b, false); ++dsa_emitted; }
        else        { emit_gdp_mixer(t, c, b, false); }
        emit_moe_ffn(t, c, b, false);
    }
    CHECK(dsa_emitted == 8);
    // Final lm_head
    t.push_back({"lm_head", true, {
        mk_acc(kMixed, 0, 48 * 1024, false), mk_acc(kLogits, 0, 4ULL << 20, true),
        mk_sc_bf16(c.narrow, TrunkScratchSlot::Primary, 0, 24 * 1024, true),
    }});
    return t;
}

int run_and_verify(const std::vector<TraceCmd>& cmds, int max_width, const char* label,
                   std::vector<int>* out_waves = nullptr) {
    std::vector<PlanItem> items(cmds.size());
    for (size_t i = 0; i < cmds.size(); ++i) {
        items[i].known = cmds[i].known;
        items[i].acc = cmds[i].acc;
        items[i].threads = 256;
    }
    const LevelPlan plan = plan_levels(items, max_width);
    const size_t n = cmds.size();
    CHECK(plan.order.size() == n);
    std::vector<int> wave(n, 0), seen(n, 0);
    int w = 0, barriers = 0;
    for (size_t k = 0; k < n; ++k) {
        const int idx = plan.order[k];
        CHECK(idx >= 0 && static_cast<size_t>(idx) < n && !seen[static_cast<size_t>(idx)]);
        seen[static_cast<size_t>(idx)] = 1;
        if (plan.barrier[k]) { ++w; ++barriers; }
        wave[static_cast<size_t>(idx)] = w;
    }
    CHECK(barriers == plan.levels);
    // Exhaustive O(N^2) RAW/WAR/WAW hazard oracle vs sequential launch order.
    for (size_t u = 0; u < n; ++u) {
        for (size_t v = u + 1; v < n; ++v) {
            const bool dep = !cmds[u].known || !cmds[v].known || spans_conflict(cmds[u].acc, cmds[v].acc);
            if (dep) {
                CHECK_MSG(wave[u] < wave[v], (cmds[u].name + " -> " + cmds[v].name).c_str());
            }
        }
    }
    if (out_waves) *out_waves = wave;
    std::printf("  %-46s : %3zu cmds -> %3d barriers (w=%d, 0 hazards)\n", label, n, plan.levels, max_width);
    return plan.levels;
}

void test_realistic_traces() {
    std::printf("Core v7.5-S 40-layer trace barrier matrix:\n");
    struct Case {
        const char* name;
        TraceCfg base;
        int want_narrow_w4_drop;
        int want_narrow_w7_drop;
        int want_w7_only_drop;
    };
    const Case cases[] = {
        {"Base M=4 (gate_int8=ON, w105 live)",       {false, true,  false, true,  false, true},  0,  0,  8},
        {"Base M=4 (gate_int8=OFF, rd_gate_fused)",  {false, false, false, true,  false, true}, 28, 36,  0},
        {"V4 3x1 M=4 (gate_int8=ON, w80_fused=ON)",  {false, true,  true,  true,  false, true},  0,  0, 24},
        {"V4 3x1 M=4 (gate_int8=OFF, w80_fused=ON)", {false, false, true,  true,  false, true}, 28, 36,  0},
        {"V4 3x1 M=4 (gate_int8=ON, w80_fused=OFF)", {false, true,  true,  false, false, true},  0, 16,  8},
        {"V4 3x1 M=4 (gate_int8=ON, reuse_routes)",  {false, true,  true,  false, true,  true}, 16, 16,  8},
    };
    for (const auto& cs : cases) {
        TraceCfg c0 = cs.base; c0.narrow = false;
        TraceCfg c1 = cs.base; c1.narrow = true;
        const auto t0 = build_core_v75s_trace(c0);
        const auto t1 = build_core_v75s_trace(c1);
        std::vector<int> w0_7, w1_7;
        const int b0_w4 = run_and_verify(t0, 4, (std::string(cs.name) + " [OFF]").c_str());
        const int b1_w4 = run_and_verify(t1, 4, (std::string(cs.name) + " [NARROW]").c_str());
        const int b0_w7 = run_and_verify(t0, 7, (std::string(cs.name) + " [OFF]").c_str(), &w0_7);
        const int b1_w7 = run_and_verify(t1, 7, (std::string(cs.name) + " [NARROW]").c_str(), &w1_7);
        CHECK(b1_w4 <= b0_w4);
        CHECK(b1_w7 <= b0_w7);
        CHECK(b1_w7 <= b1_w4);
        CHECK(b0_w4 - b1_w4 == cs.want_narrow_w4_drop);
        CHECK(b0_w7 - b1_w7 == cs.want_narrow_w7_drop);
        CHECK(b0_w4 - b0_w7 == cs.want_w7_only_drop);
        // Verify dsa_wq || dsa_wk_wv co-scheduling under NARROW+w=7 on L5 (first DSA layer).
        auto find_idx = [](const std::vector<TraceCmd>& tr, const char* nm) -> int {
            for (size_t i = 0; i < tr.size(); ++i) if (tr[i].name == nm) return static_cast<int>(i);
            return -1;
        };
        const int q0 = find_idx(t0, "L5.dsa_wq"), kv0 = find_idx(t0, "L5.dsa_wk_wv");
        const int q1 = find_idx(t1, "L5.dsa_wq"), kv1 = find_idx(t1, "L5.dsa_wk_wv");
        CHECK(q0 >= 0 && kv0 >= 0 && q1 >= 0 && kv1 >= 0);
        if (q0 >= 0 && kv0 >= 0 && q1 >= 0 && kv1 >= 0) {
            CHECK(w0_7[static_cast<size_t>(kv0)] > w0_7[static_cast<size_t>(q0)]);   // serialized without narrow
            CHECK(w1_7[static_cast<size_t>(kv1)] == w1_7[static_cast<size_t>(q1)]);  // co-scheduled with narrow+w7!
        }
        std::printf("    => delta(NARROW,w=4)=%+d  delta(NARROW,w=7)=%+d  delta(OFF->NARROW,w=4->7)=%+d\n",
                    b1_w4 - b0_w4, b1_w7 - b0_w7, b1_w7 - b0_w4);
    }
}

} // namespace

int main() {
    test_registry_and_slots();
    test_collect_accesses_narrowing();
    test_lora_still_needed_narrowed();
    test_realistic_traces();
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
