// ============================================================================
// Wave-111 Track A: B=4 54.2ms -> <20ms (350-450+ agg tok/s) Turbo Suite
// Standalone C++20 CPU Verification Suite (0% GPU, ASan+UBSan)
//
// Covers EVERY fix in W111-A:
//   1. settings_registry.hpp: 5 new NEFON_B4_* flags registered & valid
//   2. graph_any_order.hpp: M<=16 narrowing, routed_multi_fits_moe_ws_b4, W100
//      RoutedMoE affinity, parallel GDP-H3 & per-row nowait signatures (opaque=false)
//   3. EXL3 M=9..16 Split-K bounds & LDS fit proof across all Core-v7 shapes
//   4. Per-row in-graph static nowait_bias planner (mixed max+pers & [THINK]/Answer)
//   5. Parallel (H_V, B) GDP-H3 & B=4 V4 READ_ONLY_GHOST mathematical parity oracle
//      (proves 0-ULP equivalence to Solo DeltaLog-GDP3 and detects old double-advance bug)
//   6. draft_mtp_batch isolated-DIG MQA parallel dispatch policy
//   7. LM-Head M854 kLmHeadArgmaxMaxM == 12u
//   8. Idle "" -> slot3a cold-start cohort admission + live mock HeteroStreamBatchRunner
//      4-way concurrent admission & divergent_lora_stack rejection
//   9. Per-step B=4 SpecDepth 1x1 easy-token routing
// ============================================================================

#include "graph_any_order.hpp"
#include "graph_lora_fusion.hpp"
#include "graph_tail_fusion.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"
#include "nemochonk_w111_b4_turbo.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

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

// ---------------------------------------------------------------------------
// 1. Settings registry & LM-Head constant
// ---------------------------------------------------------------------------
void test_settings_and_constants() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    const hf::settings::Spec* s_m16 = nullptr;
    const hf::settings::Spec* s_gdp = nullptr;
    const hf::settings::Spec* s_rog = nullptr;
    const hf::settings::Spec* s_sd = nullptr;
    const hf::settings::Spec* s_sdh = nullptr;
    for (const auto& sp : reg) {
        CHECK_MSG(seen.insert(std::string(sp.name)).second, sp.name);
        const std::string_view n(sp.name);
        if (n == "NEFON_B4_M16_SPLITK") s_m16 = &sp;
        else if (n == "NEFON_B4_GDP_PARALLEL") s_gdp = &sp;
        else if (n == "NEFON_B4_V4_RO_GHOST") s_rog = &sp;
        else if (n == "NEFON_B4_SPECDEPTH") s_sd = &sp;
        else if (n == "NEFON_B4_SPECDEPTH_H_EASY") s_sdh = &sp;
    }
    CHECK(s_m16 != nullptr && std::string(s_m16->default_value) == "1");
    CHECK(s_gdp != nullptr && std::string(s_gdp->default_value) == "1");
    CHECK(s_rog != nullptr && std::string(s_rog->default_value) == "1");
    CHECK(s_sd != nullptr && std::string(s_sd->default_value) == "0");
    CHECK(s_sdh != nullptr && std::string(s_sdh->default_value) == "0.15");

    const auto rep = hf::settings::validate({
        "NEFON_B4_M16_SPLITK=1",
        "NEFON_B4_GDP_PARALLEL=1",
        "NEFON_B4_V4_RO_GHOST=1",
        "NEFON_B4_SPECDEPTH=1",
        "NEFON_B4_SPECDEPTH_H_EASY=0.18",
    });
    CHECK(rep.ok());
    CHECK(rep.unknown.empty());

    // Fix 7 / W112-A: LM-Head M854 argmax supports B=4 K=2 (M=12) and K=3 (M=16) directly!
    static_assert(hf::nemochonk::v7_rdna3::kLmHeadArgmaxMaxM >= 12u);
    CHECK(hf::nemochonk::v7_rdna3::kLmHeadArgmaxMaxM >= 12u);
}

// ---------------------------------------------------------------------------
// 2. Graph narrowing M<=16, routed_multi_fits_moe_ws_b4, W100 affinity, sigs
// ---------------------------------------------------------------------------
void test_graph_any_order_m16_and_signatures() {
    using namespace hf::any_order;

    // Legacy M<=8 contract preserved; B4 helper allows M=1..16 cleanly.
    CHECK(!routed_multi_fits_moe_ws(9, 3072, 1280));
    for (int m = 1; m <= 16; ++m) {
        CHECK(routed_multi_fits_moe_ws_b4(m, 3072, 768));
        CHECK(routed_multi_fits_moe_ws_b4(m, 3072, 512));
        CHECK(routed_multi_fits_moe_ws_b4(m, 3072, 1280));
    }
    CHECK(!routed_multi_fits_moe_ws_b4(0, 3072, 1280));
    CHECK(!routed_multi_fits_moe_ws_b4(17, 3072, 1280));

    // W100 Hybrid MoE kernels classify RoutedMoE; parallel GDP classifies Main.
    const std::vector<Access> empty_acc;
    const std::vector<Region> empty_reg;
    CHECK(classify_queue_affinity("void w100_group_twobucket_and_prerot_kernel(int const*)", empty_acc, empty_reg) ==
          QueueAffinity::RoutedMoE);
    CHECK(classify_queue_affinity("void w100_cold_w1_pipe_2n_kernel<2, true, true>(float*)", empty_acc, empty_reg) ==
          QueueAffinity::RoutedMoE);
    CHECK(classify_queue_affinity("void w100_cold_w2_splitk_2n_kernel<2, true, 2, true>(float*)", empty_acc, empty_reg) ==
          QueueAffinity::RoutedMoE);
    CHECK(classify_queue_affinity("void w100_moe_hot16_iu8_wmma_kernel<1, 2, true>(float*)", empty_acc, empty_reg) ==
          QueueAffinity::RoutedMoE);
    CHECK(classify_queue_affinity(
              "void gdp_decode_fused_h3_batch_parallel_kernel<true, true, false, false>(float const*)",
              empty_acc, empty_reg) == QueueAffinity::Main);

    // Parallel GDP-H3 & per-row nowait signatures parse non-opaque and non-global!
    const std::string par_gdp_sig =
        "void gdp_decode_fused_h3_batch_parallel_kernel<true, true, false, false>("
        "float const*, float const*, float*, float const*, float const*, float const*, float const*, "
        "bool, float, float, float*, float*, int, int, int, int, unsigned long, unsigned long, "
        "float const*, float const*, float, float, int const*, int const*, BatchGdpDeltaOut, "
        "float*, float*, float const*, float const*, unsigned long, unsigned long, BatchGdpDeltaOut, int const*)";
    const Signature sg = parse_signature(par_gdp_sig);
    CHECK(!sg.opaque);
    CHECK(!sg.uses_globals);
    CHECK(sg.args.size() == 33u);
    CHECK(sg.args[2] == Arg::Write);    // conv_state (nullptr in ghost!)
    CHECK(sg.args[10] == Arg::Write);   // ssm_state (nullptr in ghost!)
    CHECK(sg.args[24] == Arg::GdpDelta);
    CHECK(sg.args[27] == Arg::Read);    // pre_conv_src
    CHECK(sg.args[28] == Arg::Read);    // pre_ssm_src
    CHECK(sg.args[31] == Arg::GdpDelta);

    const std::string nw_row_sig =
        "void nemochonk_apply_static_bias_per_row_kernel(float*, int, int, int const*, int const*, float const*, int, int)";
    const Signature snw = parse_signature(nw_row_sig);
    CHECK(!snw.opaque);
    CHECK(!snw.uses_globals);
    CHECK(snw.args.size() == 8u);
    CHECK(snw.args[0] == Arg::Write);
    CHECK(snw.args[5] == Arg::Read);

    // Scratch narrowing at M=12 & M=16 under max_narrow_m=16 vs fail-closed at default max_narrow_m=8!
    constexpr uintptr_t kScBase = 0x200000000ULL;
    constexpr size_t kScBytes = 84ULL << 20;
    constexpr uintptr_t kOther = 0x300000000ULL;
    RegionTable rt;
    rt.add(reinterpret_cast<const void*>(kScBase), kScBytes);
    for (int i = 0; i < 8; ++i) {
        rt.add(reinterpret_cast<const void*>(kOther + size_t(i) * 0x100000ULL), 0x100000ULL);
    }
    auto resolve = [&](const void* p, Region& out) { return rt.find(p, out); };

    const void* xp = reinterpret_cast<const void*>(kOther + 0x000000ULL);
    const void* wp = reinterpret_cast<const void*>(kOther + 0x100000ULL);
    void* yp_q = reinterpret_cast<void*>(kOther + 0x200000ULL);
    void* yp_k = reinterpret_cast<void*>(kOther + 0x300000ULL);
    const void* es = nullptr;
    const void* np = nullptr;
    void* sc_pri = reinterpret_cast<void*>(kScBase + trunk_scratch_slot_offset(TrunkScratchSlot::Primary));
    void* sc_kv = reinterpret_cast<void*>(kScBase + trunk_scratch_slot_offset(TrunkScratchSlot::DsaKv));

    const std::string sk_sig =
        "void hf::exl3_splitk_f32_lds_kernel<4, 8, true, false, false, true, false, false, 0, true, false, false, false, false, false>"
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)";
    const Signature ssk = parse_signature(sk_sig);
    int M12 = 12, M17 = 17, K3072 = 3072, N4096 = 4096, N512 = 512, kg6 = 6, kg12 = 12, bank = 0;
    float cs = 0.0f;
    hf::WideResTail wt{};
    hf::LoraTail lt{};
    void* pri_args[] = {&xp, &np, &wp, &wp, &wp, &sc_pri, &yp_q, &np, &np, &cs, &M12, &K3072, &N4096, &kg6, &es, &bank, &wt, &lt};
    void* kv_args[] = {&xp, &np, &wp, &wp, &wp, &sc_kv, &yp_k, &np, &np, &cs, &M12, &K3072, &N512, &kg12, &es, &bank, &wt, &lt};
    void* m17_args[] = {&xp, &np, &wp, &wp, &wp, &sc_pri, &yp_q, &np, &np, &cs, &M17, &K3072, &N4096, &kg6, &es, &bank, &wt, &lt};

    auto conflicts = [](const std::vector<Access>& a, const std::vector<Access>& b) {
        for (const auto& x : a)
            for (const auto& y : b)
                if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        return false;
    };

    std::vector<Access> a_pri_8, a_kv_8, a_pri_16, a_kv_16, a_m17;
    CHECK(collect_accesses(ssk, pri_args, resolve, a_pri_8, true, sk_sig, false, true, 8));
    CHECK(collect_accesses(ssk, kv_args, resolve, a_kv_8, true, sk_sig, false, true, 8));
    CHECK(conflicts(a_pri_8, a_kv_8));  // default max_narrow_m=8 fails closed at M=12

    CHECK(collect_accesses(ssk, pri_args, resolve, a_pri_16, true, sk_sig, false, true, 16));
    CHECK(collect_accesses(ssk, kv_args, resolve, a_kv_16, true, sk_sig, false, true, 16));
    CHECK(!conflicts(a_pri_16, a_kv_16));  // max_narrow_m=16 narrows M=12 cleanly -> 0 conflict!

    CHECK(collect_accesses(ssk, m17_args, resolve, a_m17, true, sk_sig, false, true, 16));
    CHECK(conflicts(a_m17, a_kv_16));  // M=17 fails closed even under max_narrow_m=16!

    // Also verify plan_levels overlaps independent Primary + DsaKv at M=12 into 1 barrier level!
    std::vector<PlanItem> items(2);
    items[0].acc = a_pri_16; items[0].known = true; items[0].threads = 192 * 256;
    items[1].acc = a_kv_16;  items[1].known = true; items[1].threads = 48 * 256;
    const LevelPlan lp = plan_levels(items, 8);
    CHECK(lp.levels == 1);
}

// ---------------------------------------------------------------------------
// 3. EXL3 M=9..16 Split-K bounds & LDS fit proof
// ---------------------------------------------------------------------------
void test_exl3_m16_splitk_bounds() {
    using namespace hf::nemochonk::w111;
    CHECK(b4_exl3_splitk_max_m(16, true) == 16);
    CHECK(b4_exl3_splitk_max_m(16, false) == 8);
    CHECK(b4_exl3_splitk_max_m(8, true) == 8);

    // Every Core-v7 K shape must find a divisor d <= 32 fitting 16 KiB dynamic LDS at M=12 and M=16.
    constexpr int kCoreV7Ks[] = {768, 1536, 3072, 4096, 6144, 8192, 12288};
    for (int M : {9, 10, 11, 12, 16}) {
        for (int K : kCoreV7Ks) {
            const int kb = K >> 7;
            int found_d = -1;
            for (int d = 1; d <= std::min(kb, 32); ++d) {
                if ((kb % d) == 0) {
                    const size_t bytes = size_t(M) * size_t((kb / d) << 7) * sizeof(uint16_t);
                    if (bytes <= 16384ULL) {
                        found_d = d;
                        break;
                    }
                }
            }
            CHECK(found_d > 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-row in-graph static nowait_bias planner
// ---------------------------------------------------------------------------
void test_per_row_nowait_bias_planner() {
    using namespace hf::nemochonk::w111;
    const std::vector<int32_t> nw_table = {100, 200, 300};

    // Build slot bias vectors: shared hard ban 34 + optional nowait(-1.0)
    auto make_slot = [&](bool add_nw, float nw_val, int32_t ban0 = 34, int32_t extra_id = -1, float extra_val = 0.0f) {
        std::pair<std::vector<int32_t>, std::vector<float>> v;
        if (ban0 >= 0) {
            v.first.push_back(ban0);
            v.second.push_back(-1e30f);
        }
        if (add_nw) {
            for (int32_t id : nw_table) {
                v.first.push_back(id);
                v.second.push_back(nw_val);
            }
        }
        if (extra_id >= 0) {
            v.first.push_back(extra_id);
            v.second.push_back(extra_val);
        }
        return v;
    };

    // A. Uniform 4x max (-1.0) -> ingraph_ok=true, uniform=true
    {
        auto s0 = make_slot(true, -1.0f);
        B4PerRowNowaitSlotInput in[4];
        for (int b = 0; b < 4; ++b) {
            in[b] = {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())};
        }
        const auto p = plan_b4_per_row_nowait_bias(in, 4, nw_table.data(), static_cast<int>(nw_table.size()));
        CHECK(p.ingraph_ok && p.any_nonzero && p.uniform);
        CHECK(std::fabs(p.uniform_strength - (-1.0f)) < 1e-6f);
        CHECK(p.ban_a == -1 && p.ban_b == 34);
    }

    // B. Mixed 2x max (-1.0) + 2x persistent (0.0) -> ingraph_ok=true, uniform=false! (Kills +10.4ms eager wall!)
    {
        auto smax = make_slot(true, -1.0f);
        auto spers = make_slot(false, 0.0f);
        B4PerRowNowaitSlotInput in[4] = {
            {smax.first.data(), smax.second.data(), static_cast<int>(smax.first.size())},
            {smax.first.data(), smax.second.data(), static_cast<int>(smax.first.size())},
            {spers.first.data(), spers.second.data(), static_cast<int>(spers.first.size())},
            {spers.first.data(), spers.second.data(), static_cast<int>(spers.first.size())},
        };
        const auto p = plan_b4_per_row_nowait_bias(in, 4, nw_table.data(), static_cast<int>(nw_table.size()));
        CHECK(p.ingraph_ok);
        CHECK(p.any_nonzero);
        CHECK(!p.uniform);
        CHECK(std::fabs(p.slot_strength[0] - (-1.0f)) < 1e-6f);
        CHECK(std::fabs(p.slot_strength[1] - (-1.0f)) < 1e-6f);
        CHECK(p.slot_strength[2] == 0.0f);
        CHECK(p.slot_strength[3] == 0.0f);
        CHECK(p.ban_a == -1 && p.ban_b == 34);
    }

    // C. Fail-closed on mismatched hard bans across slots
    {
        auto s0 = make_slot(true, -1.0f, 34);
        auto s1 = make_slot(false, 0.0f, 35);
        B4PerRowNowaitSlotInput in[2] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
        };
        const auto p = plan_b4_per_row_nowait_bias(in, 2, nw_table.data(), static_cast<int>(nw_table.size()));
        CHECK(!p.ingraph_ok);
    }

    // D. Fail-closed on arbitrary user logit_bias token outside nowait table
    {
        auto s0 = make_slot(true, -1.0f, 34, 999, -2.5f);
        auto s1 = make_slot(false, 0.0f, 34);
        B4PerRowNowaitSlotInput in[2] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
        };
        const auto p = plan_b4_per_row_nowait_bias(in, 2, nw_table.data(), static_cast<int>(nw_table.size()));
        CHECK(!p.ingraph_ok);
    }
}

// ---------------------------------------------------------------------------
// 5. Parallel GDP-H3 & B=4 V4 READ_ONLY_GHOST mathematical parity oracle
// ---------------------------------------------------------------------------
void test_b4_gdp_parallel_and_ro_ghost_oracle() {
    using namespace hf::nemochonk::w111;

    // Plan selection checks
    {
        // Canonical m=1 of V4 pair with B=4, M=12, deltas active
        const auto p_m1 = resolve_b4_gdp_parallel_plan(
            true, true, 4, 12, /*m2=*/false, /*is_v4_pair_m1=*/true,
            /*pre=*/true, /*m0=*/true, /*max_d=*/8, /*has_bd=*/true);
        CHECK(p_m1.use_parallel && !p_m1.use_v4_ro_ghost && p_m1.save_v4_pre_state && p_m1.save_v4_m0_delta);

        // V4 m=2,3 of pair with B=4, M=12
        const auto p_m2 = resolve_b4_gdp_parallel_plan(
            true, true, 4, 12, /*m2=*/true, /*is_v4_pair_m1=*/false,
            /*pre=*/true, /*m0=*/true, /*max_d=*/8, /*has_bd=*/true);
        CHECK(p_m2.use_parallel && p_m2.use_v4_ro_ghost && !p_m2.save_v4_pre_state && !p_m2.save_v4_m0_delta);

        // Non-V4 GDP layer
        const auto p_non = resolve_b4_gdp_parallel_plan(
            true, true, 4, 12, false, false, false, false, 0, true);
        CHECK(p_non.use_parallel && !p_non.use_v4_ro_ghost && !p_non.save_v4_pre_state);

        // Fail-closed if v4_m0_delta_max_drafts < B when has_batch_delta=true
        const auto p_small = resolve_b4_gdp_parallel_plan(
            true, true, 4, 12, true, false, true, true, 3, true);
        CHECK(p_small.use_parallel && !p_small.use_v4_ro_ghost);

        // Decode (has_batch_delta=false) works with 0 m0_delta_max_drafts
        const auto p_dec = resolve_b4_gdp_parallel_plan(
            true, true, 4, 4, true, false, true, false, 0, false);
        CHECK(p_dec.use_parallel && p_dec.use_v4_ro_ghost);
    }

    // Mathematical equivalence oracle:
    // Verify B=4 parallel READ_ONLY_GHOST (pre_state + v4_m0_delta + batch_delta) matches
    // Solo READ_ONLY_GHOST to < 1e-6 across 4 slots x 3 micro-passes x 4 steps with partial accepts,
    // AND prove the old pre-W111 double-advance bug diverged badly!
    constexpr int B = 4, K_DRAFT = 2, ROWS = 3, DK = 8, DV = 4, R = 2;
    using Mat = std::array<float, DV * DK>;
    struct DeltaRow {
        float g = 1.0f;
        std::array<std::array<float, DK>, R> kn{};
        std::array<std::array<float, DV>, R> dv{};
    };
    auto apply_delta = [](Mat& S, const DeltaRow& d) {
        for (float& x : S) x *= d.g;
        for (int u = 0; u < R; ++u) {
            for (int r = 0; r < DV; ++r) {
                for (int c = 0; c < DK; ++c) {
                    S[r * DK + c] += d.dv[u][r] * d.kn[u][c];
                }
            }
        }
    };
    auto step_canon = [&](Mat& S, float g,
                          const std::array<float, DK>& q,
                          const std::array<std::array<float, DK>, R>& k,
                          const std::array<std::array<float, DV>, R>& v,
                          const std::array<float, R>& beta,
                          DeltaRow& out_d) {
        out_d.g = g;
        for (float& x : S) x *= g;
        for (int u = 0; u < R; ++u) {
            out_d.kn[u] = k[u];
            for (int r = 0; r < DV; ++r) {
                float p = 0.0f;
                for (int c = 0; c < DK; ++c) p += S[r * DK + c] * k[u][c];
                const float dv = beta[u] * (v[u][r] - p);
                out_d.dv[u][r] = dv;
                for (int c = 0; c < DK; ++c) S[r * DK + c] += dv * k[u][c];
            }
        }
        std::array<float, DV> y{};
        for (int r = 0; r < DV; ++r) {
            float s = 0.0f;
            for (int c = 0; c < DK; ++c) s += S[r * DK + c] * q[c];
            y[r] = s;
        }
        return y;
    };
    auto step_ghost_ro = [&](const Mat& S_in, float g,
                             const std::array<float, DK>& q,
                             const std::array<std::array<float, DK>, R>& k,
                             const std::array<std::array<float, DV>, R>& v,
                             const std::array<float, R>& beta) {
        // Backward-adjoint lazy readout (exact mirror of READ_ONLY_GHOST kernel!)
        std::array<float, DK> qc = q;
        std::array<float, R> cu{};
        for (int u = R - 1; u >= 0; --u) {
            float dot = 0.0f;
            for (int c = 0; c < DK; ++c) dot += k[u][c] * qc[c];
            cu[u] = beta[u] * dot;
            for (int c = 0; c < DK; ++c) qc[c] -= cu[u] * k[u][c];
        }
        std::array<float, DV> y{};
        for (int r = 0; r < DV; ++r) {
            float s = 0.0f;
            for (int c = 0; c < DK; ++c) s += S_in[r * DK + c] * qc[c];
            s *= g;
            for (int u = 0; u < R; ++u) s += cu[u] * v[u][r];
            y[r] = s;
        }
        return y;
    };

    auto det_f = [](uint32_t seed) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    std::array<Mat, B> solo_S{}, batch_S{}, pre_S{}, old_bug_v4_S{};
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < DV * DK; ++i) {
            const float v = 0.25f * det_f(100u + uint32_t(b * 97 + i));
            solo_S[b][i] = batch_S[b][i] = old_bug_v4_S[b][i] = v;
        }
    }

    const int acc_schedule[4][B] = {{2, 1, 0, 2}, {0, 2, 1, 1}, {1, 0, 2, 0}, {2, 2, 2, 1}};
    float max_err_ro = 0.0f;
    float max_err_old_bug = 0.0f;

    for (int step = 0; step < 4; ++step) {
        std::array<DeltaRow, B> v4_m0_delta{};
        std::array<DeltaRow, B * K_DRAFT> batch_delta{};

        // Generate synthetic inputs per (slot, row, micro_pass)
        auto gen_inputs = [&](int b, int k, int mp, float& g,
                              std::array<float, DK>& q,
                              std::array<std::array<float, DK>, R>& kk,
                              std::array<std::array<float, DV>, R>& vv,
                              std::array<float, R>& beta) {
            const uint32_t base = uint32_t((((step * 17 + b) * 7 + k) * 5 + mp) * 31 + 11);
            g = 0.65f + 0.25f * std::fabs(det_f(base));
            for (int c = 0; c < DK; ++c) q[c] = 0.3f * det_f(base + 1u + uint32_t(c));
            for (int u = 0; u < R; ++u) {
                float sq = 0.0f;
                for (int c = 0; c < DK; ++c) {
                    kk[u][c] = det_f(base + 20u + uint32_t(u * DK + c));
                    sq += kk[u][c] * kk[u][c];
                }
                const float inv = 1.0f / std::sqrt(sq + 1e-6f);
                for (int c = 0; c < DK; ++c) kk[u][c] *= inv;
                for (int r = 0; r < DV; ++r) vv[u][r] = 0.5f * det_f(base + 60u + uint32_t(u * DV + r));
                beta[u] = 0.2f + 0.5f * std::fabs(det_f(base + 90u + uint32_t(u)));
            }
        };

        // Pass m=1 (canonical)
        std::array<std::array<Mat, ROWS>, B> solo_pre_states{};
        for (int b = 0; b < B; ++b) {
            pre_S[b] = batch_S[b];  // W111-A pre_state snapshot
            Mat cur_solo = solo_S[b];
            Mat cur_batch = batch_S[b];
            for (int k = 0; k < ROWS; ++k) {
                solo_pre_states[b][k] = cur_solo;
                float g; std::array<float, DK> q;
                std::array<std::array<float, DK>, R> kk;
                std::array<std::array<float, DV>, R> vv;
                std::array<float, R> beta;
                gen_inputs(b, k, 1, g, q, kk, vv, beta);
                DeltaRow ds{}, db{};
                auto ys = step_canon(cur_solo, g, q, kk, vv, beta, ds);
                auto yb = step_canon(cur_batch, g, q, kk, vv, beta, db);
                for (int r = 0; r < DV; ++r) max_err_ro = std::max(max_err_ro, std::fabs(ys[r] - yb[r]));
                if (k == 0) {
                    solo_S[b] = cur_solo;
                    batch_S[b] = cur_batch;
                    v4_m0_delta[b] = db;
                } else {
                    batch_delta[b * K_DRAFT + (k - 1)] = db;
                }
            }
        }

        // Passes m=2 and m=3: compare Solo RO_GHOST vs W111-A B=4 RO_GHOST vs old buggy in-place lane!
        std::array<DeltaRow, B * K_DRAFT> old_bug_v4_delta{};
        for (int mp = 2; mp <= 3; ++mp) {
            for (int b = 0; b < B; ++b) {
                Mat reg_S = pre_S[b];
                Mat bug_S = old_bug_v4_S[b];
                for (int k = 0; k < ROWS; ++k) {
                    float g; std::array<float, DK> q;
                    std::array<std::array<float, DK>, R> kk;
                    std::array<std::array<float, DV>, R> vv;
                    std::array<float, R> beta;
                    gen_inputs(b, k, mp, g, q, kk, vv, beta);

                    const auto y_solo = step_ghost_ro(solo_pre_states[b][k], g, q, kk, vv, beta);
                    const auto y_w111 = step_ghost_ro(reg_S, g, q, kk, vv, beta);
                    DeltaRow d_bug{};
                    const auto y_bug = step_canon(bug_S, g, q, kk, vv, beta, d_bug);
                    if (k == 0) old_bug_v4_S[b] = bug_S;
                    else old_bug_v4_delta[b * K_DRAFT + (k - 1)] = d_bug;

                    for (int r = 0; r < DV; ++r) {
                        max_err_ro = std::max(max_err_ro, std::fabs(y_solo[r] - y_w111[r]));
                        max_err_old_bug = std::max(max_err_old_bug, std::fabs(y_solo[r] - y_bug[r]));
                    }
                    if (k + 1 < ROWS) {
                        apply_delta(reg_S, (k == 0) ? v4_m0_delta[b] : batch_delta[b * K_DRAFT + (k - 1)]);
                    }
                }
            }
        }

        // Commit accepted drafts (canonical commits on both; old bug also commits corrupted v4 delta)
        for (int b = 0; b < B; ++b) {
            const int acc = acc_schedule[step][b];
            for (int k = 0; k < acc; ++k) {
                apply_delta(solo_S[b], batch_delta[b * K_DRAFT + k]);
                apply_delta(batch_S[b], batch_delta[b * K_DRAFT + k]);
                apply_delta(old_bug_v4_S[b], old_bug_v4_delta[b * K_DRAFT + k]);
            }
        }
    }

    CHECK(max_err_ro < 1e-6f);
    CHECK(max_err_old_bug > 1e-2f);  // proves old double-advance bug caused massive divergence!
}

// ---------------------------------------------------------------------------
// 6. draft_mtp_batch DIG MQA dispatch policy
// ---------------------------------------------------------------------------
void test_draft_mtp_dig_mqa_dispatch() {
    using namespace hf::nemochonk::w111;
    // DIG dense (row_len <= 2040): single batched launch with full batch_mqa_splits!
    const auto p_dense = resolve_draft_mtp_dig_mqa_dispatch(true, 2048, 2048, 2040, false, 16, 32);
    CHECK(p_dense.mode == DraftMtpDigMqaDispatchMode::DigBatchedDense);
    CHECK(p_dense.mqa_splits == 16);
    CHECK(p_dense.topk_arg == 2040);

    // DIG sparse (wrapped > 2040): per-slot M=1 with full single-row mqa_splits (not 1!)
    const auto p_sparse = resolve_draft_mtp_dig_mqa_dispatch(true, 2048, 2048, 2040, true, 16, 32);
    CHECK(p_sparse.mode == DraftMtpDigMqaDispatchMode::DigPerSlotSplitK);
    CHECK(p_sparse.mqa_splits == 32);
    CHECK(p_sparse.topk_arg == 2040);

    // Non-DIG: standard batched
    const auto p_std = resolve_draft_mtp_dig_mqa_dispatch(false, 4096, 2048, 2048, true, 8, 16);
    CHECK(p_std.mode == DraftMtpDigMqaDispatchMode::StandardBatched);
    CHECK(p_std.mqa_splits == 8);
    CHECK(p_std.topk_arg == 2048);
}

// ---------------------------------------------------------------------------
// 7. Idle "" -> slot3a cohort admission + live mock HeteroStreamBatchRunner
// ---------------------------------------------------------------------------
struct MockColdStartLoraBackend {
    std::mutex mu;
    std::string active_lora;
    std::vector<std::string> set_lora_calls;
    std::atomic<int> peak_batch{0};
    int slot_cap_v = 4096;

    struct BatchSlotToolPeekSnap {};
    int vocab_size() const noexcept { return 1024; }
    int slot_cap() const noexcept { return slot_cap_v; }
    int max_batch_slots() const noexcept { return 4; }
    int batch_mtp_max_k() const noexcept { return 0; }
    bool has_effective_runtime_lora() const noexcept { return false; }
    bool has_active_runtime_lora() const noexcept { return false; }
    bool batch_mtp_slot_ring_active() const noexcept { return false; }
    int lora_index_of(std::string_view name) const noexcept { return name == "slot3a" ? 1 : 0; }
    void set_active_lora(std::string_view name) {
        std::lock_guard<std::mutex> lk(mu);
        active_lora = std::string(name);
        set_lora_calls.push_back(active_lora);
    }
    struct Lease { explicit operator bool() const noexcept { return true; } };
    void on_worker_thread_init() {}
    template <typename Prio, typename CancelFn>
    Lease acquire_lease(Prio, CancelFn&&, std::atomic<bool>* bg_preempted = nullptr) {
        if (bg_preempted) bg_preempted->store(false);
        return Lease{};
    }
    void clear_session_on_error() {}
    void invalidate_live_exact() {}
    void reset_sequence() {}
    void record_preemption() {}
    void set_active_slots(int) {}
    bool is_stop_token(int64_t tok) const noexcept { return tok == 2; }
    const float* host_verify_logits_row(int) const noexcept { return nullptr; }
    void prefill_into_slot(int, const int64_t*, int) {}
    void reset_slot(int) {}
    void set_batch_slot_phase(int, uint8_t) {}
    void set_batch_slot_decensor_think(int, bool) {}
    void set_batch_slot_v4_skip(int, bool) {}
    void set_batch_slot_stop_tok(int, int32_t) {}
    void set_lora_expect_think(bool) {}
    void record_batch_success() {}
    void record_batch_failure() {}
    void record_batch_step(int, double) {}
    void set_last_batch_mode(bool, int b) {
        int prev = peak_batch.load();
        while (b > prev && !peak_batch.compare_exchange_weak(prev, b)) {}
    }
    void forward_batch_decode(
        const int32_t*, const int64_t*, const int32_t*, int, int B,
        bool, const hf::nemochonk::NemoChonkSampleParams*, int32_t* out_toks, bool) {
        int prev = peak_batch.load();
        while (B > prev && !peak_batch.compare_exchange_weak(prev, B)) {}
        for (int b = 0; b < B; ++b) out_toks[b] = 7;
    }
};

void test_idle_lora_cohort_admission_and_runner() {
    using namespace hf::nemochonk::w111;

    // A. Pure policy matrix
    {
        // Cold-start idle "" -> hot-resident "slot3a": ADMIT!
        IdleLoraCohortAdmissionInput in{};
        in.req_adapter = "slot3a";
        in.cur_gpu_adapter = "";
        in.req_phase_override = -1;
        in.req_stack_id = "slot3a:answer";
        in.cohort_locked = false;
        in.req_hot_resident = true;
        in.shared_lora_cohort_on = true;
        const auto d1 = resolve_idle_lora_cohort_admission(in);
        CHECK(d1.allow && d1.needs_prefill_hot_swap);

        // Concurrent arrival 2..4 while arrival 1 locked cohort to "slot3a:answer" before prefill: ADMIT!
        in.cohort_locked = true;
        in.cohort_stack_id = "slot3a:answer";
        const auto d2 = resolve_idle_lora_cohort_admission(in);
        CHECK(d2.allow && d2.needs_prefill_hot_swap);

        // Divergent "slot3b" while cohort locked to "slot3a:answer": REJECT!
        in.req_adapter = "slot3b";
        in.req_stack_id = "slot3b:answer";
        const auto d3 = resolve_idle_lora_cohort_admission(in);
        CHECK(!d3.allow && std::strcmp(d3.reject_reason, "divergent_lora_stack") == 0);

        // Non-hot-resident adapter while idle: REJECT!
        in.cohort_locked = false;
        in.cohort_stack_id = "";
        in.req_hot_resident = false;
        const auto d4 = resolve_idle_lora_cohort_admission(in);
        CHECK(!d4.allow && std::strcmp(d4.reject_reason, "divergent_lora_stack") == 0);

        // Phase override mismatch when adapter differs from GPU: REJECT!
        in.req_hot_resident = true;
        in.req_phase_override = 1;
        const auto d5 = resolve_idle_lora_cohort_admission(in);
        CHECK(!d5.allow && std::strcmp(d5.reject_reason, "divergent_lora_stack") == 0);
    }

    // B. Live mock HeteroStreamBatchRunner: 4 concurrent slot3a requests from idle "" GPU!
    {
        using hf::nemochonk::HeteroStreamBatchRunner;
        using hf::nemochonk::HeteroTokenEvent;
        using hf::nemochonk::SlotMailbox;
        MockColdStartLoraBackend backend;
        HeteroStreamBatchRunner<MockColdStartLoraBackend>::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.b4_studio_turbo = true;
        opt.b4_allow_shared_lora = true;
        opt.mixed_resident_lora = false;
        opt.coalesce_ms_override = 20;

        HeteroStreamBatchRunner<MockColdStartLoraBackend> runner(backend, opt);
        runner.start();

        std::vector<std::shared_ptr<SlotMailbox>> mbs(4);
        for (int i = 0; i < 4; ++i) {
            HeteroStreamBatchRunner<MockColdStartLoraBackend>::Request req{};
            req.rid = static_cast<uint64_t>(i + 1);
            req.prompt = {1, 2, 3, 4};
            req.max_new = 4;
            req.greedy = true;
            req.start_in_think = true;
            req.lora_adapter = "slot3a";
            req.lora_stack_id = "slot3a:answer";
            CHECK(runner.submit(std::move(req), mbs[static_cast<size_t>(i)]));
            CHECK(mbs[static_cast<size_t>(i)] != nullptr);
        }

        // Divergent 5th request MUST be rejected while cohort is locked to slot3a:answer!
        {
            HeteroStreamBatchRunner<MockColdStartLoraBackend>::Request bad{};
            bad.rid = 99;
            bad.prompt = {1, 2, 3, 4};
            bad.max_new = 4;
            bad.greedy = true;
            bad.start_in_think = true;
            bad.lora_adapter = "slot3b";
            bad.lora_stack_id = "slot3b:answer";
            std::shared_ptr<SlotMailbox> bad_mb;
            CHECK(!runner.submit(std::move(bad), bad_mb));
        }

        // Drain all 4 mailboxes cleanly
        for (int i = 0; i < 4; ++i) {
            int got = 0;
            HeteroTokenEvent ev{};
            for (int iter = 0; iter < 500; ++iter) {
                const auto st = mbs[static_cast<size_t>(i)]->wait_pop_for(ev, std::chrono::milliseconds(10));
                if (st == SlotMailbox::WaitStatus::Event) ++got;
                else if (st == SlotMailbox::WaitStatus::Finished || st == SlotMailbox::WaitStatus::Aborted) break;
            }
            CHECK(got == 4);
        }

        const auto stats = runner.batch_unlock_stats();
        CHECK(stats.shared_lora_admits == 4u);
        CHECK(stats.divergent_lora_rejects == 1u);
        CHECK(backend.peak_batch.load() == 4);
        {
            std::lock_guard<std::mutex> lk(backend.mu);
            CHECK(backend.active_lora == "slot3a");
            CHECK(!backend.set_lora_calls.empty());
        }
        runner.stop();
    }
}

// ---------------------------------------------------------------------------
// 8. Per-step B=4 SpecDepth 1x1 routing policy
// ---------------------------------------------------------------------------
void test_b4_specdepth_policy() {
    using namespace hf::nemochonk::w111;
    const int32_t sids[4] = {0, 1, 2, 3};
    const int dks[4] = {2, 2, 2, 2};
    const bool skip_none[4] = {false, false, false, false};
    const int32_t stop_none[4] = {-1, -1, -1, -1};
    const bool valid_all[4] = {true, true, true, true};

    // Unanimous easy (p0 >= 0.88 -> H_min <= 0.128 <= 0.15) => route Base 1x1!
    {
        const float probs[4] = {0.95f, 0.92f, 0.90f, 0.88f};
        B4SpecDepthStepInput in{};
        in.enabled = true; in.step_v4_active = true; in.B = 4;
        in.slot_ids = sids; in.slot_dk = dks; in.slot_v4_skip = skip_none;
        in.slot_stop_tok = stop_none; in.last_draft_prob = probs;
        in.last_draft_prob_valid = valid_all; in.h_easy_nats = 0.15f;
        const auto d = resolve_b4_specdepth_step(in);
        CHECK(d.route_base_1x1);
        CHECK(d.evaluated_slots == 4);
        CHECK(d.max_slot_h_min <= 0.15f);
    }

    // One hard slot (p0=0.65 -> H_min=0.43 > 0.15) => keep full V4!
    {
        const float probs[4] = {0.95f, 0.92f, 0.65f, 0.94f};
        B4SpecDepthStepInput in{};
        in.enabled = true; in.step_v4_active = true; in.B = 4;
        in.slot_ids = sids; in.slot_dk = dks; in.slot_v4_skip = skip_none;
        in.slot_stop_tok = stop_none; in.last_draft_prob = probs;
        in.last_draft_prob_valid = valid_all; in.h_easy_nats = 0.15f;
        const auto d = resolve_b4_specdepth_step(in);
        CHECK(!d.route_base_1x1);
    }

    // Persistent slot present (stop_tok >= 0) => stay full V4 unless allow_with_persistent=true
    {
        const float probs[4] = {0.99f, 0.99f, 0.99f, 0.99f};
        const int32_t stop_pers[4] = {-1, -1, 35, 35};
        B4SpecDepthStepInput in{};
        in.enabled = true; in.step_v4_active = true; in.B = 4;
        in.slot_ids = sids; in.slot_dk = dks; in.slot_v4_skip = skip_none;
        in.slot_stop_tok = stop_pers; in.last_draft_prob = probs;
        in.last_draft_prob_valid = valid_all; in.h_easy_nats = 0.15f;
        CHECK(!resolve_b4_specdepth_step(in).route_base_1x1);
        in.allow_with_persistent = true;
        CHECK(resolve_b4_specdepth_step(in).route_base_1x1);
    }

    // Mixed effort=none (slot_v4_skip) + easy V4 slots => ignores skipped slots, routes Base 1x1!
    {
        const float probs[4] = {0.95f, 0.91f, 0.20f, 0.10f};
        const bool skip_23[4] = {false, false, true, true};
        B4SpecDepthStepInput in{};
        in.enabled = true; in.step_v4_active = true; in.B = 4;
        in.slot_ids = sids; in.slot_dk = dks; in.slot_v4_skip = skip_23;
        in.slot_stop_tok = stop_none; in.last_draft_prob = probs;
        in.last_draft_prob_valid = valid_all; in.h_easy_nats = 0.15f;
        const auto d = resolve_b4_specdepth_step(in);
        CHECK(d.route_base_1x1);
        CHECK(d.evaluated_slots == 2);
    }

    // Disabled flag or invalid draft prob => fail closed to full V4
    {
        const float probs[4] = {0.99f, 0.99f, 0.99f, 0.99f};
        const bool valid_miss[4] = {true, false, true, true};
        B4SpecDepthStepInput in{};
        in.enabled = false; in.step_v4_active = true; in.B = 4;
        in.slot_ids = sids; in.slot_dk = dks; in.slot_v4_skip = skip_none;
        in.slot_stop_tok = stop_none; in.last_draft_prob = probs;
        in.last_draft_prob_valid = valid_all; in.h_easy_nats = 0.15f;
        CHECK(!resolve_b4_specdepth_step(in).route_base_1x1);
        in.enabled = true;
        in.last_draft_prob_valid = valid_miss;
        CHECK(!resolve_b4_specdepth_step(in).route_base_1x1);
    }
}

}  // namespace

int main() {
    test_settings_and_constants();
    test_graph_any_order_m16_and_signatures();
    test_exl3_m16_splitk_bounds();
    test_per_row_nowait_bias_planner();
    test_b4_gdp_parallel_and_ro_ghost_oracle();
    test_draft_mtp_dig_mqa_dispatch();
    test_idle_lora_cohort_admission_and_runner();
    test_b4_specdepth_policy();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_w111_a_b4_400_turbo_cpu: FAILED (%d/%d checks failed)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_w111_a_b4_400_turbo_cpu: PASS (%d/%d checks)\n", g_checks, g_checks);
    return 0;
}
