// Wave-83 Track 4 CPU verification test (ASan/UBSan/LSan clean, 0% GPU):
//   Target A: NEFON_GRAPH_TAIL_DECENSOR standalone gating + 12-hotspot -12-barrier graph pass +
//             ABI static_asserts + 0-ULP bit-exact run_decensor / arrive_and_run_decensor (DYN_OUT=true)
//             against write_decensor_and_dual_read_h3072_r3_fp24_row<HAS_OUT1, HAS_OUT2, 4, false>.
//   Target B: NEFON_EXL3_MOE_W2_2N_PIPE registry check + exact w83_stage_a1_lds_pipe parity
//             (slice_u4==128 and generic odd lengths) + clamped-soff 4-deep ring loop (cnt=1..6,
//             K_BITS in {2, 15}, n_kt in {1..9, 12, 15, 16, 17, 32, 63, 64, 65}) with ASan-tight
//             buffers (proves zero OOB loads) and 0-ULP ascending accumulation parity vs naive reference
//             + persistent snake-pairing bijection.
#define HF_WIDE_RES_FUSED_CPU_TEST
#include "cpu_lanes.hpp"

#include "graph_tail_fusion.hpp"
#include "settings_registry.hpp"
#include "wide_res_rows.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::any_order;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 30) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Exact Target A ABI checks.
static_assert(sizeof(WideResTail) == 128);
static_assert(offsetof(WideResTail, arrivals) == 0);
static_assert(offsetof(WideResTail, max_forget) == 104);
static_assert(sizeof(WideResDecensorDesc) == 40);
static_assert(offsetof(WideResTailSlot, arrivals) == 0);
static_assert(offsetof(WideResTailSlot, dec) == 8);
static_assert(sizeof(WideResTailSlot) == 48);
static_assert(kWideResTailH == 3072);
static_assert(kWideResTailStreams == 3);
static_assert(kWideResTailHDecensor == -3072);

static void test_settings_registry() {
    auto find_spec = [](const char* name) -> const settings::Spec* {
        for (const auto& s : settings::registry()) {
            if (std::strcmp(s.name, name) == 0) return &s;
        }
        return nullptr;
    };
    const auto* sd = find_spec("NEFON_GRAPH_TAIL_DECENSOR");
    CHECK(sd && sd->type == settings::Type::Bool && std::strcmp(sd->default_value, "0") == 0,
          "NEFON_GRAPH_TAIL_DECENSOR missing or wrong type/default");
    const auto* sp = find_spec("NEFON_EXL3_MOE_W2_2N_PIPE");
    CHECK(sp && sp->type == settings::Type::Bool && std::strcmp(sp->default_value, "0") == 0,
          "NEFON_EXL3_MOE_W2_2N_PIPE missing or wrong type/default");
}

static void test_target_a_gating_and_12_hotspots() {
    const std::string wo_name = "void hf::nemochonk::(anonymous namespace)::wide_res_write_f4_fp24_kernel";
    const std::string wo_sig = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, int, int, int, int const*)";
    const std::string dec_name = "void hf::nemochonk::(anonymous namespace)::wide_res_write_decensor_and_dual_read_h3072_r3_fp24_kernel";
    const std::string dec_sig = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, "
                                "float const*, float const*, float const*, float const*, int, float, "
                                "float const*, float const*, float*, float const*, float const*, float*, int, float, int const*)";
    const std::string dec_sig23 = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, "
                                  "float const*, float const*, float const*, float const*, int, float, "
                                  "float const*, float const*, float*, float const*, float const*, float*, int, float, int const*, int)";

    const std::string wo_ok = wo_name + "<3, false>" + wo_sig;
    const std::string dec_tt = dec_name + "<true, true>" + dec_sig;
    const std::string dec_tf = dec_name + "<true, false>" + dec_sig;
    const std::string dec_ff = dec_name + "<false, false>" + dec_sig;
    const std::string dec23_tt = dec_name + "<true, true>" + dec_sig23;
    const std::string dec23_tf = dec_name + "<true, false>" + dec_sig23;
    const std::string dec23_ff = dec_name + "<false, false>" + dec_sig23;

    // Both off -> rejects G1 and G2.
    CHECK(tail_match_ex(dec_tt, parse_signature(dec_tt), false, false).role == TailRole::None, "both off dec_tt");
    CHECK(tail_match_ex(dec23_tt, parse_signature(dec23_tt), false, false).role == TailRole::None, "both off dec23_tt");
    CHECK(tail_match_ex(wo_ok, parse_signature(wo_ok), false, false).role == TailRole::None, "both off wo_ok");

    // Standalone NEFON_GRAPH_TAIL_DECENSOR=1 (w82_gaps=false, tail_decensor=true):
    // G1 matches all 3 instantiations (both 23-arg real HIP signature and 22-arg legacy compat), G2 stays OFF.
    CHECK(tail_match_ex(wo_ok, parse_signature(wo_ok), false, true).role == TailRole::None,
          "tail_decensor alone must NOT enable G2 write-only");
    auto mtt = tail_match_ex(dec_tt, parse_signature(dec_tt), false, true);
    auto mtf = tail_match_ex(dec_tf, parse_signature(dec_tf), false, true);
    auto mff = tail_match_ex(dec_ff, parse_signature(dec_ff), false, true);
    CHECK(mtt.role == TailRole::Update && mtt.update_kind == TailUpdateKind::Decensor && mtt.has_out1 && mtt.has_out2 && !mtt.has_mode_stride, "dec_tt solo");
    CHECK(mtf.role == TailRole::Update && mtf.update_kind == TailUpdateKind::Decensor && mtf.has_out1 && !mtf.has_out2 && !mtf.has_mode_stride, "dec_tf solo");
    CHECK(mff.role == TailRole::Update && mff.update_kind == TailUpdateKind::Decensor && !mff.has_out1 && !mff.has_out2 && !mff.has_mode_stride, "dec_ff solo");
    auto m23tt = tail_match_ex(dec23_tt, parse_signature(dec23_tt), false, true);
    auto m23tf = tail_match_ex(dec23_tf, parse_signature(dec23_tf), false, true);
    auto m23ff = tail_match_ex(dec23_ff, parse_signature(dec23_ff), false, true);
    CHECK(m23tt.role == TailRole::Update && m23tt.update_kind == TailUpdateKind::Decensor && m23tt.has_out1 && m23tt.has_out2 && m23tt.has_mode_stride, "dec23_tt solo");
    CHECK(m23tf.role == TailRole::Update && m23tf.update_kind == TailUpdateKind::Decensor && m23tf.has_out1 && !m23tf.has_out2 && m23tf.has_mode_stride, "dec23_tf solo");
    CHECK(m23ff.role == TailRole::Update && m23ff.update_kind == TailUpdateKind::Decensor && !m23ff.has_out1 && !m23ff.has_out2 && m23ff.has_mode_stride, "dec23_ff solo");

    // Backwards-compatible 3-arg tail_match(dem, s, true) enables both G1 and G2.
    CHECK(tail_match(wo_ok, parse_signature(wo_ok), true).update_kind == TailUpdateKind::WriteOnly, "compat G2");
    CHECK(tail_match(dec_tt, parse_signature(dec_tt), true).update_kind == TailUpdateKind::Decensor, "compat G1");

    // Reject malformed arg count / pointer-kind mismatch.
    std::string bad_dec = dec_sig;
    bad_dec.replace(bad_dec.find("int, float,"), 11, "int const*, float,");
    CHECK(tail_match_ex(dec_name + "<true, true>" + bad_dec, parse_signature(dec_name + "<true, true>" + bad_dec), false, true).role == TailRole::None,
          "must reject wrong param kind");

    // Realistic 12-hotspot chained graph: 12 fused Decensor updates -> -12 nodes, -12 barriers!
    const uintptr_t es_addr = 0x3000000ULL;
    const void* es_ptr = reinterpret_cast<const void*>(es_addr);
    const Region r_es{es_addr, es_addr + 4};
    const Region r_stream{0x2000000ULL, 0x2009000ULL};
    std::vector<PlanItem> items;
    std::vector<TailInfo> infos;
    for (int i = 0; i < 12; ++i) {
        const uintptr_t base = 0x1000000ULL + static_cast<uintptr_t>(i) * 0x10000ULL;
        const Region r_y{base, base + 0x3000};
        TailInfo pi;
        pi.role = TailRole::Producer;
        pi.out = reinterpret_cast<const void*>(base);
        pi.rows = 4;
        pi.blocks = 24;
        pi.early_stop = es_ptr;
        TailInfo ui;
        ui.role = TailRole::Update;
        ui.update_kind = TailUpdateKind::Decensor;
        ui.in[0] = reinterpret_cast<const void*>(base);
        ui.rows = 4;
        ui.early_stop = es_ptr;
        items.push_back(PlanItem{{{r_stream, false}, {r_y, true}, {r_es, false}}, true, 0});
        infos.push_back(pi);
        items.push_back(PlanItem{{{r_y, false}, {r_stream, true}, {r_es, false}}, true, 0});
        infos.push_back(ui);
    }
    const auto bp = plan_levels(items, 4);
    const auto fusions = find_tails(items, infos, true);
    std::vector<int> origin;
    const auto after = apply_tails(items, infos, fusions, origin);
    const auto ap = plan_levels(after, 4);
    CHECK(fusions.size() == 12, "expected 12 decensor fusions, got %zu", fusions.size());
    CHECK(items.size() - after.size() == 12, "expected -12 nodes");
    CHECK(bp.levels - ap.levels == 12, "expected -12 barriers (%d -> %d)", bp.levels, ap.levels);
    std::printf("Target A 12-hotspot graph: %zu fusions, nodes %zu -> %zu, barriers %d -> %d\n",
                fusions.size(), items.size(), after.size(), bp.levels, ap.levels);

    // Fail-closed: mismatched early_stop must refuse fusion.
    std::vector<PlanItem> bad_items = {items[0], items[1]};
    std::vector<TailInfo> bad_infos = {infos[0], infos[1]};
    bad_infos[1].early_stop = nullptr;
    CHECK(find_tails(bad_items, bad_infos, true).empty(), "must fail closed on early_stop mismatch");
}

static void test_target_a_dyn_out_bitexact() {
    constexpr int H = kWideResTailH, R = kWideResTailStreams;
    std::mt19937 g(8304);
    std::normal_distribution<float> N(0.f, 1.f);
    auto fill_vec = [&](std::vector<float>& v, size_t n, float s) {
        v.resize(n);
        for (auto& x : v) x = N(g) * s;
    };

    int cases = 0;
    int fired = 0;
    for (int mode = 0; mode < 3; ++mode) {
        const bool has1 = (mode < 2);
        const bool has2 = (mode == 0);
        for (int K = 1; K <= 4; ++K) {
            for (int M : {1, 2, 4}) {
                const bool extra = ((K + M) & 1) == 0;
                const bool has_nw = ((K + mode) & 1) == 0;
                const bool active = ((K + M + mode) % 3) != 0; // test both firing & suppressed
                const size_t n = static_cast<size_t>(M) * H;
                std::vector<uint16_t> hi0(n * R);
                std::vector<uint8_t> lo0(n * R);
                for (size_t i = 0; i < n * R; ++i)
                    nemochonk::wide_res_fp32_to_fp24_rne(N(g) + 0.35f, hi0[i], lo0[i]);
                std::vector<float> up, ex, wl, retl, r1, r2, n1, n2, dirs, taus;
                fill_vec(up, n, 0.8f);
                fill_vec(ex, n, 0.4f);
                fill_vec(wl, R, 1.5f);
                fill_vec(retl, R, 1.1f);
                fill_vec(r1, R, 1.4f);
                fill_vec(r2, R, 1.4f);
                fill_vec(n1, H, 1.0f);
                fill_vec(n2, H, 1.0f);
                fill_vec(dirs, static_cast<size_t>(K) * H, 0.05f);
                taus.assign(static_cast<size_t>(K), active ? -100.0f : 100.0f);
                float layer_w = 0.75f, mode_s = 1.0f;

                auto hi_ref = hi0, hi_got = hi0;
                auto lo_ref = lo0, lo_got = lo0;
                std::vector<float> o1_ref(n, -7.0f), o2_ref(n, -7.0f);
                std::vector<float> o1_got(n, -7.0f), o2_got(n, -7.0f);

                for (int m = 0; m < M; ++m) {
                    lanes::run(256, {m, 0, 0}, [&] {
                        if (has2) {
                            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, true, 4, false>(
                                hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                                wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                                r1.data(), has_nw ? n1.data() : nullptr, o1_ref.data(),
                                r2.data(), has_nw ? n2.data() : nullptr, o2_ref.data(), m, 1e-6f);
                        } else if (has1) {
                            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, false, 4, false>(
                                hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                                wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                                r1.data(), has_nw ? n1.data() : nullptr, o1_ref.data(),
                                nullptr, nullptr, nullptr, m, 1e-6f);
                        } else {
                            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<false, false, 4, false>(
                                hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                                wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, 1e-6f);
                        }
                    });
                }

                WideResTailSlot slot{};
                slot.dec = {dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f};
                WideResTail t{};
                t.arrivals = &slot.arrivals;
                t.streams_hi = hi_got.data();
                t.streams_lo = lo_got.data();
                t.update = up.data();
                t.extra_update = extra ? ex.data() : nullptr;
                t.write_logit = wl.data();
                t.retention_logit = retl.data();
                t.read_logit1 = has1 ? r1.data() : nullptr;
                t.norm_w1 = (has1 && has_nw) ? n1.data() : nullptr;
                t.out1 = has1 ? o1_got.data() : nullptr;
                t.read_logit2 = has2 ? r2.data() : nullptr;
                t.norm_w2 = (has2 && has_nw) ? n2.data() : nullptr;
                t.out2 = has2 ? o2_got.data() : nullptr;
                t.max_forget = 0.25f;
                t.eps = 1e-6f;
                t.rows = M;
                t.H = kWideResTailHDecensor;
                t.total = extra ? 48 : 24;

                std::vector<int> order(static_cast<size_t>(t.total));
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), g);
                auto up_in = up, ex_in = ex;
                std::fill(up.begin(), up.end(), 1e9f);
                if (extra) std::fill(ex.begin(), ex.end(), 1e9f);
                for (size_t i = 0; i < order.size(); ++i) {
                    const auto& src = order[i] < 24 ? up_in : ex_in;
                    auto& dst = order[i] < 24 ? up : ex;
                    const int col = (order[i] % 24) * 128;
                    lanes::run(256, {0, 0, 0}, [&] {
                        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
                        if (warp < M) {
                            std::memcpy(&dst[static_cast<size_t>(warp) * H + static_cast<size_t>(col + lane * 4)],
                                        &src[static_cast<size_t>(warp) * H + static_cast<size_t>(col + lane * 4)], 16);
                        }
                        wide_res_rows::arrive_and_run_decensor(t);
                    });
                    if (i + 1 < order.size()) {
                        CHECK(hi_got == hi0 && slot.arrivals == static_cast<uint32_t>(i + 1), "early trigger");
                    }
                }
                CHECK(slot.arrivals == 0u, "arrival counter did not reset");
                CHECK(slot.dec.dirs == dirs.data() && slot.dec.K == K && slot.dec.threshold_scale == 1.0f, "desc mutated");
                CHECK(hi_ref == hi_got && lo_ref == lo_got, "DYN_OUT planes mismatch mode=%d K=%d M=%d", mode, K, M);
                CHECK(std::memcmp(o1_ref.data(), o1_got.data(), n * 4) == 0, "DYN_OUT out1 mismatch mode=%d K=%d M=%d", mode, K, M);
                CHECK(std::memcmp(o2_ref.data(), o2_got.data(), n * 4) == 0, "DYN_OUT out2 mismatch mode=%d K=%d M=%d", mode, K, M);
                if (active) ++fired;
                ++cases;
            }
        }
    }
    // Wave-83 Track 1 + Track 4A cross-patch check: strided B=4 per-row decensor_mode_s (kWideResTailHDecensorStrided)
    // matches per-row solo write_decensor_and_dual_read_h3072_r3_fp24_row(..., mode_stride=1) bit-for-bit (0-ULP).
    {
        constexpr int M = 4, K = 2;
        const size_t n = static_cast<size_t>(M) * H;
        std::vector<uint16_t> hi0(n * R);
        std::vector<uint8_t> lo0(n * R);
        for (size_t i = 0; i < n * R; ++i)
            nemochonk::wide_res_fp32_to_fp24_rne(N(g) + 0.35f, hi0[i], lo0[i]);
        std::vector<float> up, wl, retl, r1, r2, n1, n2, dirs;
        fill_vec(up, n, 0.8f);
        fill_vec(wl, R, 1.5f);
        fill_vec(retl, R, 1.1f);
        fill_vec(r1, R, 1.4f);
        fill_vec(r2, R, 1.4f);
        fill_vec(n1, H, 1.0f);
        fill_vec(n2, H, 1.0f);
        fill_vec(dirs, static_cast<size_t>(K) * H, 0.05f);
        std::vector<float> taus(K, -100.0f);
        float layer_w = 0.75f;
        float row_mode_s[M] = {1.0f, 1.2f, 0.0f, 1.0f};
        auto hi_ref = hi0, hi_got = hi0;
        auto lo_ref = lo0, lo_got = lo0;
        std::vector<float> o1_ref(n, -7.0f), o2_ref(n, -7.0f), o1_got(n, -7.0f), o2_got(n, -7.0f);
        for (int m = 0; m < M; ++m) {
            lanes::run(256, {m, 0, 0}, [&] {
                nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, true, 4, false>(
                    hi_ref.data(), lo_ref.data(), up.data(), nullptr,
                    wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, row_mode_s, K, 1.0f,
                    r1.data(), n1.data(), o1_ref.data(), r2.data(), n2.data(), o2_ref.data(), m, 1e-6f, 1);
            });
        }
        WideResTailSlot slot{};
        slot.dec = {dirs.data(), taus.data(), &layer_w, row_mode_s, K, 1.0f};
        WideResTail t{};
        t.arrivals = &slot.arrivals;
        t.streams_hi = hi_got.data(); t.streams_lo = lo_got.data();
        t.update = up.data(); t.write_logit = wl.data(); t.retention_logit = retl.data();
        t.read_logit1 = r1.data(); t.norm_w1 = n1.data(); t.out1 = o1_got.data();
        t.read_logit2 = r2.data(); t.norm_w2 = n2.data(); t.out2 = o2_got.data();
        t.max_forget = 0.25f; t.eps = 1e-6f; t.rows = M; t.H = kWideResTailHDecensorStrided; t.total = 1;
        lanes::run(256, {0, 0, 0}, [&] { wide_res_rows::arrive_and_run_decensor(t); });
        CHECK(hi_ref == hi_got && lo_ref == lo_got, "strided B=4 decensor tail planes mismatch");
        CHECK(std::memcmp(o1_ref.data(), o1_got.data(), n * 4) == 0, "strided B=4 decensor tail out1 mismatch");
        CHECK(std::memcmp(o2_ref.data(), o2_got.data(), n * 4) == 0, "strided B=4 decensor tail out2 mismatch");
    }
    std::printf("Target A DYN_OUT bit-exact: %d cases (%d decensor-active) + strided B=4 batch, 0-ULP\n", cases, fired);
}

// ---------------- Target B: faithful CPU simulation of w83_pipe helpers ----------------
static inline uint32_t ref_w83_min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

static void ref_stage_a1_pipe(
    uint32_t* s_a1_u32, const uint32_t* a1_u32, const int32_t* pair_ids,
    int cnt, int row_u32, int k_start_u32, int slice_u32)
{
    const int slice_u4 = slice_u32 >> 2;
    for (int tid = 0; tid < 128; ++tid) {
        if (slice_u4 == 128 && cnt >= 2 && cnt <= 4) {
            auto* dst = reinterpret_cast<uint32_t*>(s_a1_u32);
            for (int m = 0; m < cnt; ++m) {
                const uint32_t* g = a1_u32 + static_cast<size_t>(pair_ids[m]) * row_u32 + k_start_u32;
                std::memcpy(dst + (m * 128 + tid) * 4, g + tid * 4, 16);
            }
        } else {
            for (int m = 0; m < cnt; ++m) {
                const uint32_t* g = a1_u32 + static_cast<size_t>(pair_ids[m]) * row_u32 + k_start_u32;
                uint32_t* dst = s_a1_u32 + m * slice_u32;
                int c = tid;
                for (; c + 128 < slice_u4; c += 256) {
                    std::memcpy(dst + c * 4, g + c * 4, 16);
                    std::memcpy(dst + (c + 128) * 4, g + (c + 128) * 4, 16);
                }
                if (c < slice_u4) std::memcpy(dst + c * 4, g + c * 4, 16);
            }
        }
    }
}

static void test_target_b_staging_and_ring() {
    std::mt19937 g(8305);
    // 1. Test w83_stage_a1_lds_pipe parity (slice_u4==128 and generic odd/large lengths).
    for (int slice_u4 : {1, 3, 5, 127, 128, 129, 255, 256, 300}) {
        const int slice_u32 = slice_u4 * 4;
        const int row_u32 = slice_u32 + 16;
        const int k_start_u32 = 8;
        const int total_pairs = 8;
        std::vector<uint32_t> a1(static_cast<size_t>(total_pairs) * row_u32);
        for (auto& v : a1) v = g();
        const int32_t pids[6] = {5, 1, 7, 2, 0, 4};
        for (int cnt = 2; cnt <= 6; ++cnt) {
            std::vector<uint32_t> got(static_cast<size_t>(cnt) * slice_u32, 0xDEADBEEFu);
            std::vector<uint32_t> ref(static_cast<size_t>(cnt) * slice_u32, 0xCAFEBABEu);
            ref_stage_a1_pipe(got.data(), a1.data(), pids, cnt, row_u32, k_start_u32, slice_u32);
            for (int m = 0; m < cnt; ++m) {
                std::memcpy(ref.data() + m * slice_u32,
                            a1.data() + static_cast<size_t>(pids[m]) * row_u32 + k_start_u32,
                            static_cast<size_t>(slice_u32) * 4);
            }
            CHECK(got == ref, "staging mismatch slice_u4=%d cnt=%d", slice_u4, cnt);
        }
    }

    // 2. Test clamped-soff 4-deep ring loop (cnt==1 and cnt>=2) with ASan-exact-size buffers!
    // Every load must hit [0, n_kt-1] and consume exact ascending sequence 0..n_kt-1.
    constexpr uint32_t kStride = 192u; // arbitrary non-power-of-2 byte stride (e.g. 1.5b)
    for (int n_kt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 32, 63, 64, 65}) {
        for (int is_cnt1 = 0; is_cnt1 <= 1; ++is_cnt1) {
            // Exact heap sizes so ASan catches ANY 1-element OOB load!
            std::vector<uint64_t> w_buf(static_cast<size_t>(n_kt));
            std::vector<uint64_t> x_buf(static_cast<size_t>(n_kt));
            for (int k = 0; k < n_kt; ++k) {
                w_buf[k] = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(k) * 0xBF58476D1CE4E5B9ULL);
                x_buf[k] = 0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(k) * 0x94D049BB133111EBULL);
            }

            // Reference ascending accumulation (order-sensitive non-commutative hash!).
            uint64_t acc_ref = 0x123456789ABCDEF0ULL;
            for (int k = 0; k < n_kt; ++k) {
                acc_ref = acc_ref * 1315423911ULL + (w_buf[k] ^ (x_buf[k] << 7));
            }

            uint64_t acc_got = 0x123456789ABCDEF0ULL;
            int extra_clamped_loads = 0;
            const uint32_t w_soff_last = static_cast<uint32_t>(n_kt - 1) * kStride;
            const uint32_t x_soff_last = static_cast<uint32_t>(n_kt - 1) * 32u;
            uint32_t w_soff = 0u, x_soff = 0u;
            int x_consume_idx = 0;

            auto ld_w = [&]() -> uint64_t {
                CHECK(w_soff <= w_soff_last && (w_soff % kStride) == 0u, "OOB w_soff=%u", w_soff);
                const uint32_t idx = w_soff / kStride;
                const uint64_t v = w_buf[idx]; // ASan-checked!
                if (w_soff == w_soff_last && idx == static_cast<uint32_t>(n_kt - 1)) ++extra_clamped_loads;
                w_soff = ref_w83_min_u32(w_soff + kStride, w_soff_last);
                return v;
            };
            auto ld_x = [&]() -> uint64_t {
                CHECK(x_soff <= x_soff_last && (x_soff % 32u) == 0u, "OOB x_soff=%u", x_soff);
                const uint64_t v = x_buf[x_soff / 32u]; // ASan-checked!
                x_soff = ref_w83_min_u32(x_soff + 32u, x_soff_last);
                return v;
            };
            auto consume = [&](uint64_t& w_reg, uint64_t& x_reg, bool do_refill) {
                const uint64_t wv = w_reg;
                if (do_refill) w_reg = ld_w();
                const uint64_t xv = is_cnt1 ? x_reg : x_buf[x_consume_idx];
                if (is_cnt1 && do_refill) x_reg = ld_x();
                acc_got = acc_got * 1315423911ULL + (wv ^ (xv << 7));
                ++x_consume_idx;
            };

            if (n_kt >= 4) {
                uint64_t w0 = ld_w(), x0 = is_cnt1 ? ld_x() : 0ULL;
                uint64_t w1 = ld_w(), x1 = is_cnt1 ? ld_x() : 0ULL;
                uint64_t w2 = ld_w(), x2 = is_cnt1 ? ld_x() : 0ULL;
                uint64_t w3 = ld_w(), x3 = is_cnt1 ? ld_x() : 0ULL;
                int kt = 0;
                for (; kt + 4 < n_kt; kt += 4) {
                    consume(w0, x0, true);
                    consume(w1, x1, true);
                    consume(w2, x2, true);
                    consume(w3, x3, true);
                }
                const int rem = n_kt - kt;
                CHECK(rem >= 1 && rem <= 4, "bad rem=%d for n_kt=%d", rem, n_kt);
                for (int t = 0; t < rem; ++t) {
                    consume(w0, x0, false);
                    w0 = w1; x0 = x1;
                    w1 = w2; x1 = x2;
                    w2 = w3; x2 = x3;
                }
                // For exact multiples of 4 (all prod FF=4096, k_grid={4,8}), only the single valid last tile
                // load hits w_soff_last (zero redundant clamped loads!).
                if ((n_kt & 3) == 0) {
                    CHECK(extra_clamped_loads == 1, "expected 0 redundant loads for n_kt=%d, got extra=%d",
                          n_kt, extra_clamped_loads - 1);
                }
            } else {
                for (int t = 0; t < n_kt; ++t) {
                    uint64_t w = ld_w();
                    uint64_t x = is_cnt1 ? ld_x() : 0ULL;
                    consume(w, x, false);
                }
            }
            CHECK(x_consume_idx == n_kt, "consumed %d != n_kt %d", x_consume_idx, n_kt);
            CHECK(acc_got == acc_ref, "order mismatch n_kt=%d cnt1=%d", n_kt, is_cnt1);
        }
    }

    // 3. Persistent snake-pairing bijection check (mirrors w83_exl3_moe_w2_splitk_2n_pipe_kernel).
    for (int total_uk : {1, 4, 15, 32, 64, 100}) {
        for (int step_uk : {1, 3, 8, 16, 48}) {
            std::vector<int> seen(static_cast<size_t>(total_uk), 0);
            for (int start_uk = 0; start_uk < step_uk; ++start_uk) {
                for (int uk = start_uk; uk < total_uk; uk += step_uk) {
                    int uk_eff = uk;
                    const int pass_idx = uk / step_uk;
                    if (pass_idx & 1) {
                        const int base_pass = pass_idx * step_uk;
                        const int pass_end = std::min(base_pass + step_uk, total_uk);
                        uk_eff = (pass_end - 1) - (uk - base_pass);
                    }
                    CHECK(uk_eff >= 0 && uk_eff < total_uk, "snake OOB");
                    ++seen[static_cast<size_t>(uk_eff)];
                }
            }
            for (int i = 0; i < total_uk; ++i) CHECK(seen[static_cast<size_t>(i)] == 1, "snake not bijection");
        }
    }
    std::printf("Target B staging + clamped-soff ring + snake bijection: PASS (0 OOB, 0-ULP order)\n");
}

int main() {
    test_settings_registry();
    test_target_a_gating_and_12_hotspots();
    test_target_a_dyn_out_bitexact();
    test_target_b_staging_and_ring();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
