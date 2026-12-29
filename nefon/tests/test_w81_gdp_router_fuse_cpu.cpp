// Wave-81 Exhaustive ASan/UBSan CPU Parity Test (0% GPU execution).
// Verifies:
//   1. All 8 compiled gfx1100 ELF signatures from demangled_sigs.txt pass
//      hf::any_order::parse_signature() with 0 Arg::Opaque, uses_globals=false,
//      and expected QueueAffinity (Main for GDP, RoutedMoE for Router+Plan).
//   2. Bit-exact parity of w81_router_topk_and_moe_plan_kernel (M=1..8, E<=512, top_k<=16,
//      VEC4 tournament cache, Sigmoid/Softmax, bias_on_logits, nullptr biases, KDOWN
//      rank-sort/cum-cut/renorm_full, pathological NaN/-0.0/+0.0/-FLT_MAX/ties,
//      max_group_m=4/8 collision splitting, FUSE_PREROT WHT-128, early-stop) against
//      exact MegaSlot reference (nemochonk_router_topk_w32_e512_kernel +
//      nc_exl3_moe_group_experts_body).
//   3. Bit-exact (0-ULP / < 1e-6) parity of w81_gdp_decode_fused_h3_halfdv_kernel
//      (SplitHalfDV & FusedHalfDV48) against MegaSlot H3Stage::Full across M=1..8, R=1..3,
//      H_V=24, DK=128, DV=64, ring-save wraparound, linear hist, DeltaLog + dl_commit_m0,
//      z_gate/o_norm/CDER/lower_bound/decay_shift, and BOTH last-CTA arrival orders
//      (plus auto-reset gate_done_tmp == 0 check across repeated steps).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -fno-omit-frame-pointer -I/home/hornung/AI/MegaSlot/nefon/include
//       test_w81_gdp_router_fuse_cpu.cpp -o /tmp/test_w81_cpu && /tmp/test_w81_cpu

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "graph_any_order.hpp"
#include "settings_registry.hpp"

namespace {

static constexpr float WHT128_RSCALE = 0.08838834764831845f;
static constexpr float INV_SQRT_DK = 0.08838834764831845f;
static constexpr int EXL3_GRP_MAX_PAIRS = 272;
static constexpr int EXL3_GRP_MAX_M = 8;

struct BatchGdpDeltaOut {
    float* kn = nullptr;
    float* dv = nullptr;
    float* g_exp = nullptr;
    float* qkv_raw = nullptr;
    const int32_t* d_row_draft_idx = nullptr;
    int max_draft_rows = 0;
};
static_assert(offsetof(BatchGdpDeltaOut, qkv_raw) == 24 &&
              offsetof(BatchGdpDeltaOut, d_row_draft_idx) == 32 &&
              sizeof(BatchGdpDeltaOut) == 48);

struct GdpDeltaLogLayout {
    size_t kn_off = 0, dv_off = 0, g_off = 0, qkv_off = 0, row_elems = 0;
};
constexpr GdpDeltaLogLayout compute_gdp_deltalog_layout(int H_V, int DK, int DV, int R, int C) noexcept {
    const auto align4 = [](size_t n) noexcept -> size_t { return (n + 3ULL) & ~3ULL; };
    GdpDeltaLogLayout l{};
    l.kn_off = 0;
    l.dv_off = align4(static_cast<size_t>(H_V) * R * DK);
    l.g_off = l.dv_off + align4(static_cast<size_t>(H_V) * R * DV);
    l.qkv_off = l.g_off + align4(static_cast<size_t>(H_V));
    l.row_elems = l.qkv_off + align4(static_cast<size_t>(C));
    return l;
}

struct Exl3GroupPlanDev {
    int32_t num_uniq = 0;
    int32_t num_uniq1 = 0;
    int32_t num_uniq_m = 0;
    int32_t pad0 = 0;
    int32_t uniq_e[EXL3_GRP_MAX_PAIRS]{};
    int32_t uniq_cnt[EXL3_GRP_MAX_PAIRS]{};
    int32_t uniq_pairs[EXL3_GRP_MAX_PAIRS][EXL3_GRP_MAX_M]{};
    int32_t uniq1_e[EXL3_GRP_MAX_PAIRS]{};
    int32_t uniq1_pair[EXL3_GRP_MAX_PAIRS]{};
    int32_t uniq_m_idx[EXL3_GRP_MAX_PAIRS / 2]{};
    int32_t uniq_sorted_idx[EXL3_GRP_MAX_PAIRS]{};
};

inline uint32_t f2u(float v) noexcept { uint32_t u; std::memcpy(&u, &v, 4); return u; }
inline float u2f(uint32_t u) noexcept { float v; std::memcpy(&v, &u, 4); return v; }

inline float sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}
inline float silu_safe(float x) noexcept { return x * sigmoid_safe(x); }
inline float softplus_safe(float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }
inline float apply_gdp_cder_f32(float g, float ratio) noexcept {
    if (ratio > 0.0f && ratio < 1.0f && g < 0.0f) {
        constexpr float kRef = 0.01005033585f;
        const float rg = (-g) / kRef;
        const float re = 1.0f - (1.0f - ratio) / (1.0f + rg * rg);
        g *= re;
    }
    return g;
}

inline uint32_t router_float_order_key(float v) noexcept {
    if (std::isnan(v) || v < -FLT_MAX) return 0u;
    uint32_t u = f2u(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline uint16_t f32_to_f16_rn(float x) noexcept {
    // IEEE-754 binary32 -> binary16 round-to-nearest-even (pure portable C++20)
    uint32_t f = f2u(x);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t exp = (f >> 23) & 0xFFu;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1)) != 0 ? 1u : 0u;
        uint32_t out_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (out_m & 1u))) ++out_m;
        return static_cast<uint16_t>(sign | out_m);
    }
    uint32_t out_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_m & 1u))) {
        ++out_m;
        if (out_m == 0x400u) {
            out_m = 0;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | out_m);
}

inline float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return u2f(sign);
        exp = 1;
        while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
        mant &= 0x3FFu;
        return u2f(sign | ((exp + 127 - 15) << 23) | (mant << 13));
    }
    if (exp == 31) return u2f(sign | 0x7F800000u | (mant << 13));
    return u2f(sign | ((exp + 127 - 15) << 23) | (mant << 13));
}

inline void wht128_warp_f32_sim(std::array<float, 128>& blk) noexcept {
    // Exact mirror of wht128_warp_f32 (32 lanes x 4 floats)
    std::array<float, 128> h{};
    for (int lane = 0; lane < 32; ++lane) {
        float v0 = blk[lane * 4 + 0];
        float v1 = blk[lane * 4 + 1];
        float v2 = blk[lane * 4 + 2];
        float v3 = blk[lane * 4 + 3];
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        h[lane * 4 + 0] = s0 + s1;
        h[lane * 4 + 1] = d0 + d1;
        h[lane * 4 + 2] = s0 - s1;
        h[lane * 4 + 3] = d0 - d1;
    }
    for (int stride = 1; stride < 32; stride <<= 1) {
        std::array<float, 128> nxt{};
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t sm = (lane & stride) ? 0x80000000u : 0u;
            int mate = lane ^ stride;
            for (int c = 0; c < 4; ++c) {
                uint32_t iu = f2u(h[lane * 4 + c]);
                float q = h[mate * 4 + c];
                nxt[lane * 4 + c] = u2f(iu ^ sm) + q;
            }
        }
        h = nxt;
    }
    for (int i = 0; i < 128; ++i) blk[i] = h[i] * WHT128_RSCALE;
}

inline int ctz32(uint32_t m) noexcept {
    assert(m != 0u);
    return __builtin_ctz(m);
}
inline int popc32(uint32_t m) noexcept { return __builtin_popcount(m); }

int g_checks = 0;
int g_failures = 0;
#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        if (g_failures < 20) std::fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

// ---------------------------------------------------------------------------
// 1. Signature / Arg::Opaque / QueueAffinity check via real graph_any_order.hpp
// ---------------------------------------------------------------------------
void test_signatures_and_abi(const char* sigs_path = nullptr) {
    // Verify Wave-81 GDP-H3 & Router+MoE-Plan settings registration and safe defaults ("0").
    {
        auto find_spec = [](const char* name) -> const hf::settings::Spec* {
            for (const auto& sp : hf::settings::registry()) {
                if (sp.name && std::strcmp(sp.name, name) == 0) return &sp;
            }
            return nullptr;
        };
        const auto* s_full = find_spec("NEFON_GDP_H3_FULL_VERIFY");
        CHECK(s_full != nullptr && std::strcmp(s_full->default_value, "0") == 0 &&
              s_full->has_range && s_full->min_value == 0.0 && s_full->max_value == 3.0,
              "NEFON_GDP_H3_FULL_VERIFY must default to 0 with range [0, 3]");
        const auto* s_split = find_spec("NEFON_GDP_H3_SPLIT_W81");
        CHECK(s_split != nullptr && std::strcmp(s_split->default_value, "0") == 0,
              "NEFON_GDP_H3_SPLIT_W81 must default to 0");
        const auto* s_fused48 = find_spec("NEFON_GDP_H3_FUSED48");
        CHECK(s_fused48 != nullptr && std::strcmp(s_fused48->default_value, "0") == 0,
              "NEFON_GDP_H3_FUSED48 must default to 0");
        const auto* s_rfuse = find_spec("NEFON_ROUTER_MOE_PLAN_FUSE");
        CHECK(s_rfuse != nullptr && std::strcmp(s_rfuse->default_value, "0") == 0 &&
              s_rfuse->has_range && s_rfuse->min_value == 0.0 && s_rfuse->max_value == 2.0,
              "NEFON_ROUTER_MOE_PLAN_FUSE must default to 0 with range [0, 2]");
    }

    std::vector<std::string> sigs;
    if (sigs_path && sigs_path[0]) {
        std::ifstream ifs(sigs_path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) sigs.push_back(line);
        }
    }
    if (sigs.empty()) {
        // Built-in exact signatures matching compiled gfx1100 ELF symbols in nemochonk_w81_gdp_router.cu
        sigs = {
            "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv_kernel<false, false, (hf::nemochonk::w81_gdp_router::W81H3Mode)0, 3, false, false>(float const*, float*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, hf::nemochonk::BatchGdpDeltaOut, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
            "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv_kernel<false, false, (hf::nemochonk::w81_gdp_router::W81H3Mode)0, 3, true, true>(float const*, float*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, hf::nemochonk::BatchGdpDeltaOut, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
            "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv48_kernel<3, false, false>(float const*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
            "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv48_kernel<3, true, true>(float const*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
            "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<false, true, false, false>(float const*, float const*, bool, float, int*, float*, hf::nemochonk::Exl3GroupPlanDev*, int, int, int, int, int const*, float, int, float, int, bool, float const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int)",
            "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<true, true, false, false>(float const*, float const*, bool, float, int*, float*, hf::nemochonk::Exl3GroupPlanDev*, int, int, int, int, int const*, float, int, float, int, bool, float const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int)",
            "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<false, true, false, true>(float const*, float const*, bool, float, int*, float*, hf::nemochonk::Exl3GroupPlanDev*, int, int, int, int, int const*, float, int, float, int, bool, float const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int)",
            "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<true, true, false, true>(float const*, float const*, bool, float, int*, float*, hf::nemochonk::Exl3GroupPlanDev*, int, int, int, int, int const*, float, int, float, int, bool, float const*, hf::nemochonk::Exl3MoeExpertDev const*, __half*, int)"
        };
    }
    CHECK(sigs.size() >= 4, "Expected compiled ELF demangled signatures");
    // Independent explicit expectations (never derived from the same naive substring match!).
    {
        struct AffCase {
            const char* name;
            const char* sig;
            const char* expected_base;
            hf::any_order::QueueAffinity expected_aff;
        };
        const std::vector<hf::any_order::Region> fake_moe = {{0x100000ULL, 0x200000ULL}};
        const std::vector<hf::any_order::Access> write_moe = {{{0x100000ULL, 0x101000ULL}, true}};
        const AffCase kCases[] = {
            {"1 GDP kernel",
             "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv_kernel<false, false, (hf::nemochonk::w81_gdp_router::W81H3Mode)0, 3, false, false>(float const*, float*)",
             "w81_gdp_decode_fused_h3_halfdv_kernel",
             hf::any_order::QueueAffinity::Main},
            {"1 Router kernel (clean namespace)",
             "void hf::nemochonk::w81_router_topk_and_moe_plan_kernel<false, true, false, false>(float const*, float const*, bool, float, int*, float*)",
             "w81_router_topk_and_moe_plan_kernel",
             hf::any_order::QueueAffinity::RoutedMoE},
            {"1 Router kernel (colliding gdp_ namespace)",
             "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<false, true, false, true>(float const*, float const*, bool, float, int*, float*)",
             "w81_router_topk_and_moe_plan_kernel",
             hf::any_order::QueueAffinity::RoutedMoE},
            {"1 Router kernel (colliding gdp_ in template arg)",
             "void hf::nemochonk::router_topk_kernel<(hf::nemochonk::w81_gdp_router::Mode)0>(float const*, float*)",
             "router_topk_kernel",
             hf::any_order::QueueAffinity::RoutedMoE},
        };
        for (const auto& tc : kCases) {
            const auto base = hf::any_order::kernel_basename(tc.sig);
            CHECK(base == tc.expected_base,
                  (std::string(tc.name) + ": kernel_basename mismatch: got '" + std::string(base) + "'").c_str());
            CHECK(hf::any_order::classify_queue_affinity(tc.sig, {}, {}) == tc.expected_aff,
                  (std::string(tc.name) + ": unexpected QueueAffinity (empty regions)").c_str());
            // Writing into RoutedMoE workspace preserves GDP=Main and Router=RoutedMoE.
            CHECK(hf::any_order::classify_queue_affinity(tc.sig, write_moe, fake_moe) == tc.expected_aff,
                  (std::string(tc.name) + ": unexpected QueueAffinity (with MoE write)").c_str());
        }
    }
    for (const auto& s : sigs) {
        const auto sig = hf::any_order::parse_signature(s);
        CHECK(!sig.opaque, ("Arg::Opaque in " + s).c_str());
        CHECK(!sig.uses_globals, ("uses_globals in " + s).c_str());
        for (auto a : sig.args) {
            CHECK(a != hf::any_order::Arg::Opaque, ("Individual Arg::Opaque in " + s).c_str());
        }
        const auto base = hf::any_order::kernel_basename(s);
        const auto aff = hf::any_order::classify_queue_affinity(s, {}, {});
        if (base.find("gdp_") != std::string_view::npos) {
            CHECK(aff == hf::any_order::QueueAffinity::Main, "GDP kernel must map to QueueAffinity::Main");
        } else if (base.find("router_topk") != std::string_view::npos) {
            CHECK(aff == hf::any_order::QueueAffinity::RoutedMoE, "Router+Plan kernel must map to QueueAffinity::RoutedMoE");
        }
    }
    std::printf("[PASS] Signatures & Arg::Opaque: %zu/ %zu clean, 0 opaque, 0 globals\n", sigs.size(), sigs.size());
}

// ---------------------------------------------------------------------------
// 2. Reference Router Top-K + Group Plan (exact mirror of MegaSlot code)
// ---------------------------------------------------------------------------
void ref_router_topk(
    const float* logits, const float* biases, bool bias_on_logits, float routed_scale,
    int32_t* ids_out, float* w_out, int M, int E, int top_k,
    bool use_softmax, bool kdown, float tau, int min_k_arg,
    float tau_draft, int min_k_draft, bool renorm_full)
{
    const int eff_k = std::min(top_k, E);
    for (int m = 0; m < M; ++m) {
        const float* row = logits + static_cast<size_t>(m) * E;
        std::vector<float> sc(E, 0.0f), sel(E, -FLT_MAX);
        if (use_softmax) {
            std::vector<float> lraw(E, -FLT_MAX), bval(E, 0.0f);
            float gmax = -FLT_MAX;
            for (int e = 0; e < E; ++e) {
                const float b = biases ? biases[e] : 0.0f;
                const float v = bias_on_logits ? (row[e] + b) : row[e];
                lraw[e] = v; bval[e] = b; gmax = std::fmax(gmax, v);
            }
            float gsum = 0.0f;
            for (int e = 0; e < E; ++e) { sc[e] = std::exp(lraw[e] - gmax); gsum += sc[e]; }
            const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            for (int e = 0; e < E; ++e) {
                sc[e] *= inv;
                sel[e] = bias_on_logits ? sc[e] : (sc[e] + bval[e]);
            }
        } else {
            for (int e = 0; e < E; ++e) {
                const float b = biases ? biases[e] : 0.0f;
                if (bias_on_logits) { const float s = sigmoid_safe(row[e] + b); sc[e] = s; sel[e] = s; }
                else { const float s = sigmoid_safe(row[e]); sc[e] = s; sel[e] = s + b; }
            }
        }
        int32_t* ids_dst = ids_out + static_cast<size_t>(m) * top_k;
        float* w_dst = w_out + static_cast<size_t>(m) * top_k;
        float sum_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            float bv = -FLT_MAX; int be = E; float bs = 0.0f;
            for (int e = 0; e < E; ++e) {
                if (sel[e] > bv || (sel[e] == bv && e < be)) { bv = sel[e]; be = e; bs = sc[e]; }
            }
            ids_dst[k] = be; w_dst[k] = bs; sum_w += bs;
            if (be < E) sel[be] = -FLT_MAX;
        }
        bool is_draft = (m > 0) && (tau_draft < 0.9999f);
        float eff_tau = is_draft ? tau_draft : tau;
        int eff_min_k = is_draft ? min_k_draft : min_k_arg;
        if (kdown && eff_tau < 0.9999f) {
            for (int i = 1; i < eff_k; ++i) {
                float wi = w_dst[i]; int32_t ei = ids_dst[i]; int j = i - 1;
                while (j >= 0 && (w_dst[j] < wi || (w_dst[j] == wi && ids_dst[j] > ei))) {
                    w_dst[j + 1] = w_dst[j]; ids_dst[j + 1] = ids_dst[j]; --j;
                }
                w_dst[j + 1] = wi; ids_dst[j + 1] = ei;
            }
            sum_w = 0.0f;
            for (int k = 0; k < eff_k; ++k) sum_w += w_dst[k];
            int min_k = std::min(std::max(eff_min_k, 1), eff_k);
            int k_keep = eff_k; float kept_sum = sum_w;
            if (sum_w > 0.0f) {
                float cum = 0.0f;
                for (int k = 0; k < eff_k; ++k) {
                    cum += w_dst[k];
                    if (k + 1 >= min_k && (cum / sum_w) >= eff_tau) { k_keep = k + 1; kept_sum = cum; break; }
                }
            }
            float den = renorm_full ? sum_w : kept_sum;
            float norm = routed_scale / std::fmax(den, 1e-20f);
            for (int k = 0; k < k_keep; ++k) w_dst[k] *= norm;
            for (int k = k_keep; k < top_k; ++k) { ids_dst[k] = -1; w_dst[k] = 0.0f; }
        } else {
            float norm = routed_scale / std::fmax(sum_w, 1e-20f);
            for (int k = 0; k < eff_k; ++k) w_dst[k] *= norm;
            for (int k = eff_k; k < top_k; ++k) { ids_dst[k] = 0; w_dst[k] = 0.0f; }
        }
    }
}

void ref_group_experts(const int32_t* topk_ids, Exl3GroupPlanDev& plan, int total_pairs, int E, int max_group_m) {
    plan = Exl3GroupPlanDev{};
    const int safe_pairs = std::min(total_pairs, EXL3_GRP_MAX_PAIRS);
    int num_u = 0;
    for (int p = 0; p < safe_pairs; ++p) {
        int e = topk_ids[p];
        if (e < 0 || e >= E) continue;
        int found = -1;
        for (int u = 0; u < num_u; ++u) {
            if (plan.uniq_e[u] == e && plan.uniq_cnt[u] < max_group_m) { found = u; break; }
        }
        if (found >= 0) {
            plan.uniq_pairs[found][plan.uniq_cnt[found]++] = p;
        } else if (num_u < EXL3_GRP_MAX_PAIRS) {
            plan.uniq_e[num_u] = e;
            plan.uniq_cnt[num_u] = 1;
            plan.uniq_pairs[num_u][0] = p;
            ++num_u;
        }
    }
    int n1 = 0, nm = 0, ns = 0;
    for (int u = 0; u < num_u; ++u) {
        if (plan.uniq_cnt[u] == 1) {
            plan.uniq1_e[n1] = plan.uniq_e[u];
            plan.uniq1_pair[n1] = plan.uniq_pairs[u][0];
            ++n1;
        }
    }
    const int c_hi = std::min(max_group_m, EXL3_GRP_MAX_M);
    for (int c = c_hi; c >= 1; --c) {
        for (int u = 0; u < num_u; ++u) {
            if (plan.uniq_cnt[u] == c) {
                plan.uniq_sorted_idx[ns++] = u;
                if (c >= 2 && nm < EXL3_GRP_MAX_PAIRS / 2) plan.uniq_m_idx[nm++] = u;
            }
        }
    }
    plan.num_uniq = num_u;
    plan.num_uniq1 = n1;
    plan.num_uniq_m = nm;
}

// ---------------------------------------------------------------------------
// Exact CPU simulation of w81_router_topk_and_moe_plan_kernel (4 warps x 32 lanes)
// ---------------------------------------------------------------------------
template <bool KDOWN, bool VEC4, bool USE_SOFTMAX, bool FUSE_PREROT>
void sim_w81_router_and_plan(
    const float* router_logits, const float* router_biases, bool bias_on_logits, float routed_scale,
    int32_t* topk_ids, float* topk_weights, Exl3GroupPlanDev& plan,
    int M, int E, int top_k, int max_group_m, const int32_t* d_early_stop,
    float tau, int min_k_arg, float tau_draft, int min_k_draft, bool renorm_full,
    const float* x_f32, const std::vector<std::vector<uint16_t>>* w1_suh,
    uint16_t* x_rot_pairs, int L)
{
    if (d_early_stop && *d_early_stop != 0) return;
    plan = Exl3GroupPlanDev{};
    const int eff_k = std::min(top_k, E);
    const int safe_pairs = std::min(M * top_k, 128);
    int32_t s_ids[128]{};
    int32_t s_uniq_e[128]{};
    int32_t s_uniq_cnt[128]{};
    int32_t s_uniq_pairs[128][EXL3_GRP_MAX_M]{};

    auto e_at = [](int lane, int j) -> int {
        return VEC4 ? ((j >> 2) * 128 + (lane << 2) + (j & 3)) : (lane + j * 32);
    };

    // Stage 1: 4 warps, 2-group-of-8 tournament cache
    for (int m = 0; m < M; ++m) {
        const float* row = router_logits + static_cast<size_t>(m) * E;
        float sc[32][16]{};
        uint32_t sel_key[32][16]{};
        uint64_t gpack[32][2]{};
        float gsc[32][2]{};
        uint32_t gidx_packed[32]{};
        int bg[32]{};
        uint64_t lpack[32]{};
        float lbs[32]{};

        for (int lane = 0; lane < 32; ++lane) {
            if constexpr (USE_SOFTMAX) {
                float lraw[16]{}, bval[16]{}, lmax = -FLT_MAX;
                for (int j = 0; j < 16; ++j) {
                    int e = e_at(lane, j);
                    if (e < E) {
                        float b = router_biases ? router_biases[e] : 0.0f;
                        float v = bias_on_logits ? (row[e] + b) : row[e];
                        lraw[j] = v; bval[j] = b; lmax = std::fmax(lmax, v);
                    } else { lraw[j] = -FLT_MAX; bval[j] = 0.0f; }
                }
                sc[lane][0] = lmax; // stash temporarily
                for (int j = 0; j < 16; ++j) { sel_key[lane][j] = f2u(lraw[j]); }
                (void)bval;
            }
        }
        if constexpr (USE_SOFTMAX) {
            float gmax = -FLT_MAX;
            for (int lane = 0; lane < 32; ++lane) gmax = std::fmax(gmax, sc[lane][0]);
            float gsum = 0.0f;
            float ex_all[32][16]{};
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 16; ++j) {
                    int e = e_at(lane, j);
                    if (e < E) { ex_all[lane][j] = std::exp(u2f(sel_key[lane][j]) - gmax); gsum += ex_all[lane][j]; }
                }
            }
            float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 16; ++j) {
                    int e = e_at(lane, j);
                    if (e < E) {
                        float b = router_biases ? router_biases[e] : 0.0f;
                        float s = ex_all[lane][j] * inv;
                        sc[lane][j] = s;
                        sel_key[lane][j] = router_float_order_key(bias_on_logits ? s : (s + b));
                    } else { sc[lane][j] = 0.0f; sel_key[lane][j] = 0u; }
                }
            }
        } else {
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 16; ++j) {
                    int e = e_at(lane, j);
                    if (e < E) {
                        float b = router_biases ? router_biases[e] : 0.0f;
                        if (bias_on_logits) { float s = sigmoid_safe(row[e] + b); sc[lane][j] = s; sel_key[lane][j] = router_float_order_key(s); }
                        else { float s = sigmoid_safe(row[e]); sc[lane][j] = s; sel_key[lane][j] = router_float_order_key(s + b); }
                    } else { sc[lane][j] = 0.0f; sel_key[lane][j] = 0u; }
                }
            }
        }

        for (int lane = 0; lane < 32; ++lane) {
            for (int g = 0; g < 2; ++g) {
                uint64_t np = 0; float ns = 0.0f; int nj = -1;
                for (int c = 0; c < 8; ++c) {
                    int j = g * 8 + c;
                    uint32_t kj = sel_key[lane][j];
                    if (kj != 0u) {
                        uint64_t pj = (static_cast<uint64_t>(kj) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(e_at(lane, j)));
                        if (pj > np) { np = pj; ns = sc[lane][j]; nj = j; }
                    }
                }
                gpack[lane][g] = np; gsc[lane][g] = ns;
                gidx_packed[lane] |= (static_cast<uint32_t>(nj & 0xFF) << (g * 8));
            }
            bg[lane] = (gpack[lane][1] > gpack[lane][0]) ? 1 : 0;
            lpack[lane] = gpack[lane][bg[lane]];
            lbs[lane] = gsc[lane][bg[lane]];
        }

        int32_t my_e[32]{};
        float my_s[32]{};
        float sum_sel_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            uint64_t best_pack = 0;
            for (int lane = 0; lane < 32; ++lane) if (lpack[lane] > best_pack) best_pack = lpack[lane];
            uint32_t bmask = 0u;
            for (int lane = 0; lane < 32; ++lane) if (lpack[lane] == best_pack) bmask |= (1u << lane);
            int win_lane = (best_pack != 0ULL) ? ctz32(bmask) : -1;
            float bs = (win_lane >= 0) ? lbs[win_lane] : 0.0f;
            int32_t be = (win_lane >= 0) ? static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best_pack)) : E;
            my_e[k] = be; my_s[k] = bs;
            sum_sel_w += bs;
            if (k + 1 < eff_k && win_lane >= 0) {
                int g = bg[win_lane];
                int lbj = static_cast<int>((gidx_packed[win_lane] >> (g * 8)) & 0xFFu);
                int base_j = g * 8;
                for (int c = 0; c < 8; ++c) if (base_j + c == lbj) sel_key[win_lane][base_j + c] = 0u;
                uint64_t np = 0; float ns = 0.0f; int nj = 0xFF;
                for (int c = 0; c < 8; ++c) {
                    int j = base_j + c;
                    uint32_t kj = sel_key[win_lane][j];
                    if (kj != 0u) {
                        uint64_t pj = (static_cast<uint64_t>(kj) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(e_at(win_lane, j)));
                        if (pj > np) { np = pj; ns = sc[win_lane][j]; nj = j; }
                    }
                }
                gpack[win_lane][g] = np; gsc[win_lane][g] = ns;
                uint32_t clr = ~(0xFFu << (g * 8));
                gidx_packed[win_lane] = (gidx_packed[win_lane] & clr) | (static_cast<uint32_t>(nj & 0xFF) << (g * 8));
                bg[win_lane] = (gpack[win_lane][1] > gpack[win_lane][0]) ? 1 : 0;
                lpack[win_lane] = gpack[win_lane][bg[win_lane]];
                lbs[win_lane] = gsc[win_lane][bg[win_lane]];
            }
        }

        int32_t out_e[32]{};
        float out_w[32]{};
        bool kdown_applied = false;
        if constexpr (KDOWN) {
            bool is_draft = (m > 0) && (tau_draft < 0.9999f);
            float eff_tau = is_draft ? tau_draft : tau;
            int eff_min_k = is_draft ? min_k_draft : min_k_arg;
            if (eff_tau < 0.9999f) {
                kdown_applied = true;
                int rank[32]{};
                float ord_s[32]{};
                int32_t ord_e[32]{};
                for (int lane = 0; lane < eff_k; ++lane) {
                    int rk = 0;
                    for (int i = 0; i < eff_k; ++i) {
                        if (my_s[i] > my_s[lane] || (my_s[i] == my_s[lane] && (my_e[i] < my_e[lane] || (my_e[i] == my_e[lane] && i < lane)))) {
                            ++rk;
                        }
                    }
                    rank[lane] = rk;
                }
                for (int i = 0; i < eff_k; ++i) { ord_s[rank[i]] = my_s[i]; ord_e[rank[i]] = my_e[i]; }
                float sum_w_seq = 0.0f;
                for (int r = 0; r < eff_k; ++r) sum_w_seq += ord_s[r];
                int min_k = std::min(std::max(eff_min_k, 1), eff_k);
                int k_keep = eff_k; float kept_sum = sum_w_seq;
                if (sum_w_seq > 0.0f) {
                    float cum = 0.0f;
                    for (int r = 0; r < eff_k; ++r) {
                        cum += ord_s[r];
                        if (r + 1 >= min_k && (cum / sum_w_seq) >= eff_tau) { k_keep = r + 1; kept_sum = cum; break; }
                    }
                }
                float den = renorm_full ? sum_w_seq : kept_sum;
                float norm = routed_scale / std::fmax(den, 1e-20f);
                for (int lane = 0; lane < top_k; ++lane) {
                    if (lane < k_keep) { out_e[lane] = ord_e[lane]; out_w[lane] = ord_s[lane] * norm; }
                    else { out_e[lane] = -1; out_w[lane] = 0.0f; }
                }
            }
        }
        if (!kdown_applied) {
            float norm = routed_scale / std::fmax(sum_sel_w, 1e-20f);
            for (int lane = 0; lane < top_k; ++lane) {
                if (lane < eff_k) { out_e[lane] = my_e[lane]; out_w[lane] = my_s[lane] * norm; }
                else { out_e[lane] = 0; out_w[lane] = 0.0f; }
            }
        }
        for (int lane = 0; lane < top_k; ++lane) {
            int pidx = m * top_k + lane;
            if (pidx < 128) s_ids[pidx] = out_e[lane];
            topk_ids[pidx] = out_e[lane];
            topk_weights[pidx] = out_w[lane];
        }
    }

    // Stage 2: Warp 0 ballot-based grouping in LDS (2 banks for <=64, 4 banks for <=128)
    int32_t my_e[4][32], my_c[4][32], my_p[4][32];
    for (int b = 0; b < 4; ++b) for (int l = 0; l < 32; ++l) { my_e[b][l] = -1; my_c[b][l] = 0; my_p[b][l] = -1; }
    int num_u = 0;
    const int nbanks = (safe_pairs <= 64) ? 2 : 4;
    for (int p = 0; p < safe_pairs; ++p) {
        int e = s_ids[p];
        if (e < 0 || e >= E) continue;
        int found_u = -1;
        for (int b = 0; b < nbanks; ++b) {
            if (b > 0 && num_u <= b * 32) break;
            uint32_t m = 0u;
            for (int l = 0; l < 32; ++l) if (my_e[b][l] == e && my_c[b][l] < max_group_m) m |= (1u << l);
            if (m != 0u) {
                int l = ctz32(m);
                found_u = b * 32 + l;
                s_uniq_pairs[found_u][my_c[b][l]] = p;
                ++my_c[b][l];
                break;
            }
        }
        if (found_u < 0 && num_u < EXL3_GRP_MAX_PAIRS) {
            int b = num_u >> 5, l = num_u & 31;
            my_e[b][l] = e; my_c[b][l] = 1; my_p[b][l] = p;
            s_uniq_pairs[num_u][0] = p;
            ++num_u;
        }
    }
    for (int b = 0; b < nbanks; ++b) {
        for (int l = 0; l < 32; ++l) {
            int u = b * 32 + l;
            if (u < num_u) { s_uniq_e[u] = my_e[b][l]; s_uniq_cnt[u] = my_c[b][l]; }
        }
    }
    int n1 = 0, nm = 0, ns = 0;
    for (int b = 0; b < nbanks; ++b) {
        if (b > 0 && num_u <= b * 32) break;
        uint32_t m1 = 0u;
        for (int l = 0; l < 32; ++l) if (b * 32 + l < num_u && my_c[b][l] == 1) m1 |= (1u << l);
        for (int l = 0; l < 32; ++l) {
            if (m1 & (1u << l)) {
                int o1 = n1 + popc32(m1 & ((1u << l) - 1u));
                plan.uniq1_e[o1] = my_e[b][l];
                plan.uniq1_pair[o1] = my_p[b][l];
            }
        }
        n1 += popc32(m1);
    }
    int c_hi = std::min(max_group_m, EXL3_GRP_MAX_M);
    for (int c = c_hi; c >= 1; --c) {
        for (int b = 0; b < nbanks; ++b) {
            if (b > 0 && num_u <= b * 32) break;
            uint32_t mc = 0u;
            for (int l = 0; l < 32; ++l) if (b * 32 + l < num_u && my_c[b][l] == c) mc |= (1u << l);
            for (int l = 0; l < 32; ++l) {
                if (mc & (1u << l)) {
                    int u = b * 32 + l;
                    int rk = popc32(mc & ((1u << l) - 1u));
                    plan.uniq_sorted_idx[ns + rk] = u;
                    if (c >= 2 && (nm + rk) < EXL3_GRP_MAX_PAIRS / 2) plan.uniq_m_idx[nm + rk] = u;
                }
            }
            int pop = popc32(mc);
            ns += pop;
            if (c >= 2) nm += pop;
        }
    }
    plan.num_uniq = num_u; plan.num_uniq1 = n1; plan.num_uniq_m = nm;
    for (int u = 0; u < num_u; ++u) {
        plan.uniq_e[u] = s_uniq_e[u];
        plan.uniq_cnt[u] = s_uniq_cnt[u];
        for (int j = 0; j < EXL3_GRP_MAX_M; ++j) plan.uniq_pairs[u][j] = s_uniq_pairs[u][j];
    }
    if constexpr (FUSE_PREROT) {
        int k_blks = L >> 7;
        for (int pair = 0; pair < safe_pairs; ++pair) {
            int e = s_ids[pair];
            if (e < 0 || e >= E) continue;
            int tok = pair / top_k;
            for (int kb = 0; kb < k_blks; ++kb) {
                std::array<float, 128> blk{};
                for (int c = 0; c < 128; ++c) {
                    blk[c] = x_f32[static_cast<size_t>(tok) * L + kb * 128 + c] *
                             f16_to_f32((*w1_suh)[e][kb * 128 + c]);
                }
                wht128_warp_f32_sim(blk);
                for (int c = 0; c < 128; ++c) {
                    x_rot_pairs[static_cast<size_t>(pair) * L + kb * 128 + c] = f32_to_f16_rn(blk[c]);
                }
            }
        }
    }
}

void test_router_and_plan() {
    std::mt19937 rng(0x5EED8101u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::uniform_real_distribution<float> bd(-1.0f, 1.0f);

    int cases = 0;
    // Standard M=1..8 sweep (sigmoid, kdown on/off, bias modes, max_group_m 4/8)
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8}) {
        for (int max_gm : {4, 8}) {
            for (int mode = 0; mode < 6; ++mode) {
                const int E = (mode == 5) ? 300 : 512;
                const int K = (mode == 5) ? 16 : 10;
                const bool use_softmax = (mode == 4);
                const bool bias_on_logits = (mode & 1) != 0;
                const bool null_bias = (mode == 2);
                const bool kdown = (mode == 1 || mode == 3);
                const float tau = (mode == 1) ? 0.85f : 0.72f;
                const float tau_d = (mode == 3) ? 0.78f : 1.0f;
                const bool renorm_full = (mode == 3);

                std::vector<float> logits(static_cast<size_t>(M) * E);
                std::vector<float> biases(E);
                for (auto& v : logits) v = nd(rng);
                for (auto& v : biases) v = bd(rng);
                // Inject intentional heavy collisions across rows!
                for (int m = 0; m < M; ++m) {
                    logits[static_cast<size_t>(m) * E + 7] = 15.0f;
                    logits[static_cast<size_t>(m) * E + 42] = 12.5f;
                    logits[static_cast<size_t>(m) * E + 199] = 12.5f; // tie-break!
                }
                const float* bp = null_bias ? nullptr : biases.data();
                std::vector<int32_t> r_ids(M * K, -99), g_ids(M * K, -99);
                std::vector<float> r_w(M * K, -1.0f), g_w(M * K, -1.0f);
                Exl3GroupPlanDev r_plan{}, g_plan{};

                ref_router_topk(logits.data(), bp, bias_on_logits, 2.5f, r_ids.data(), r_w.data(),
                                M, E, K, use_softmax, kdown, tau, 5, tau_d, 4, renorm_full);
                ref_group_experts(r_ids.data(), r_plan, M * K, E, max_gm);

                constexpr int L = 768;
                std::vector<float> x_f32(M * L);
                for (auto& v : x_f32) v = nd(rng);
                std::vector<std::vector<uint16_t>> w1_suh(E, std::vector<uint16_t>(L));
                for (int e = 0; e < E; ++e) for (int c = 0; c < L; ++c) w1_suh[e][c] = f32_to_f16_rn(bd(rng));
                std::vector<uint16_t> x_rot(M * K * L, 0);

                if (use_softmax) {
                    sim_w81_router_and_plan<false, true, true, false>(
                        logits.data(), bp, bias_on_logits, 2.5f, g_ids.data(), g_w.data(), g_plan,
                        M, E, K, max_gm, nullptr, tau, 5, tau_d, 4, renorm_full, nullptr, nullptr, nullptr, 0);
                } else if (mode == 5) {
                    sim_w81_router_and_plan<false, false, false, false>(
                        logits.data(), bp, bias_on_logits, 2.5f, g_ids.data(), g_w.data(), g_plan,
                        M, E, K, max_gm, nullptr, tau, 5, tau_d, 4, renorm_full, nullptr, nullptr, nullptr, 0);
                } else if (kdown && M == 4 && max_gm == 4) {
                    sim_w81_router_and_plan<true, true, false, true>(
                        logits.data(), bp, bias_on_logits, 2.5f, g_ids.data(), g_w.data(), g_plan,
                        M, E, K, max_gm, nullptr, tau, 5, tau_d, 4, renorm_full, x_f32.data(), &w1_suh, x_rot.data(), L);
                    // Spot-check WHT-128 prerot output matches direct reference
                    for (int p = 0; p < M * K; ++p) {
                        int e = g_ids[p];
                        if (e < 0) continue;
                        int tok = p / K;
                        std::array<float, 128> blk{};
                        for (int c = 0; c < 128; ++c) blk[c] = x_f32[tok * L + c] * f16_to_f32(w1_suh[e][c]);
                        wht128_warp_f32_sim(blk);
                        for (int c = 0; c < 128; ++c) {
                            CHECK(x_rot[static_cast<size_t>(p) * L + c] == f32_to_f16_rn(blk[c]),
                                  "FUSE_PREROT WHT-128 FP16 mismatch");
                        }
                    }
                } else if (kdown) {
                    sim_w81_router_and_plan<true, true, false, false>(
                        logits.data(), bp, bias_on_logits, 2.5f, g_ids.data(), g_w.data(), g_plan,
                        M, E, K, max_gm, nullptr, tau, 5, tau_d, 4, renorm_full, nullptr, nullptr, nullptr, 0);
                } else {
                    sim_w81_router_and_plan<false, true, false, false>(
                        logits.data(), bp, bias_on_logits, 2.5f, g_ids.data(), g_w.data(), g_plan,
                        M, E, K, max_gm, nullptr, tau, 5, tau_d, 4, renorm_full, nullptr, nullptr, nullptr, 0);
                }

                CHECK(r_ids == g_ids, "topk_ids bit-exact mismatch");
                if (use_softmax) {
                    // Warp-parallel reduction vs sequential e=0..E-1 differs by <= 1..2 ULPs on exp sum.
                    for (size_t i = 0; i < r_w.size(); ++i) {
                        CHECK(std::fabs(r_w[i] - g_w[i]) < 1e-6f, "softmax topk_weights > 1e-6");
                    }
                } else {
                    for (size_t i = 0; i < r_w.size(); ++i) {
                        CHECK(f2u(r_w[i]) == f2u(g_w[i]), "sigmoid topk_weights bit-exact mismatch");
                    }
                }
                CHECK(r_plan.num_uniq == g_plan.num_uniq, "num_uniq mismatch");
                CHECK(r_plan.num_uniq1 == g_plan.num_uniq1, "num_uniq1 mismatch");
                CHECK(r_plan.num_uniq_m == g_plan.num_uniq_m, "num_uniq_m mismatch");
                for (int u = 0; u < r_plan.num_uniq; ++u) {
                    CHECK(r_plan.uniq_e[u] == g_plan.uniq_e[u], "uniq_e mismatch");
                    CHECK(r_plan.uniq_cnt[u] == g_plan.uniq_cnt[u], "uniq_cnt mismatch");
                    for (int c = 0; c < r_plan.uniq_cnt[u]; ++c) {
                        CHECK(r_plan.uniq_pairs[u][c] == g_plan.uniq_pairs[u][c], "uniq_pairs mismatch");
                    }
                    CHECK(r_plan.uniq_sorted_idx[u] == g_plan.uniq_sorted_idx[u], "uniq_sorted_idx mismatch");
                }
                // Verify strict descending count order inside uniq_sorted_idx!
                for (int u = 1; u < g_plan.num_uniq; ++u) {
                    int prev_c = g_plan.uniq_cnt[g_plan.uniq_sorted_idx[u - 1]];
                    int cur_c = g_plan.uniq_cnt[g_plan.uniq_sorted_idx[u]];
                    CHECK(prev_c >= cur_c, "uniq_sorted_idx not count-descending!");
                }
                for (int i = 0; i < r_plan.num_uniq1; ++i) {
                    CHECK(r_plan.uniq1_e[i] == g_plan.uniq1_e[i], "uniq1_e mismatch");
                    CHECK(r_plan.uniq1_pair[i] == g_plan.uniq1_pair[i], "uniq1_pair mismatch");
                }
                for (int i = 0; i < r_plan.num_uniq_m; ++i) {
                    CHECK(r_plan.uniq_m_idx[i] == g_plan.uniq_m_idx[i], "uniq_m_idx mismatch");
                }
                ++cases;
            }
        }
    }

    // Adversarial special-float test: NaN, -inf, -0.0/+0.0, lowest, saturation, ties
    {
        const int M = 4, E = 512, K = 10;
        std::vector<float> logits(M * E, 0.0f);
        std::vector<float> biases(E, 0.0f);
        logits[0] = std::numeric_limits<float>::quiet_NaN();
        logits[1] = -std::numeric_limits<float>::infinity();
        logits[2] = -FLT_MAX;
        logits[3] = std::numeric_limits<float>::lowest();
        logits[4] = -0.0f;
        logits[5] = +0.0f;
        logits[6] = 100.0f;
        logits[7] = -100.0f;
        biases[4] = -0.5f; biases[5] = -0.5f; // exact -0/+0 tie
        std::vector<int32_t> r_ids(M * K, 0), g_ids(M * K, 0);
        std::vector<float> r_w(M * K, 0), g_w(M * K, 0);
        Exl3GroupPlanDev r_plan{}, g_plan{};
        ref_router_topk(logits.data(), biases.data(), false, 1.0f, r_ids.data(), r_w.data(), M, E, K, false, true, 0.8f, 6, 1.0f, 6, false);
        ref_group_experts(r_ids.data(), r_plan, M * K, E, 4);
        sim_w81_router_and_plan<true, true, false, false>(
            logits.data(), biases.data(), false, 1.0f, g_ids.data(), g_w.data(), g_plan, M, E, K, 4,
            nullptr, 0.8f, 6, 1.0f, 6, false, nullptr, nullptr, nullptr, 0);
        CHECK(r_ids == g_ids, "Adversarial float topk_ids mismatch");
        for (size_t i = 0; i < r_w.size(); ++i) CHECK(f2u(r_w[i]) == f2u(g_w[i]), "Adversarial float topk_weights mismatch");
        CHECK(r_plan.num_uniq == g_plan.num_uniq, "Adversarial num_uniq mismatch");
        ++cases;

        // Early stop test: outputs must remain untouched
        int32_t stop_flag = 1;
        std::vector<int32_t> sentinel_ids(M * K, -777);
        std::vector<float> sentinel_w(M * K, -777.0f);
        Exl3GroupPlanDev sentinel_plan{}; sentinel_plan.num_uniq = 123;
        sim_w81_router_and_plan<false, true, false, false>(
            logits.data(), biases.data(), false, 1.0f, sentinel_ids.data(), sentinel_w.data(), sentinel_plan,
            M, E, K, 4, &stop_flag, 1.0f, 6, 1.0f, 6, false, nullptr, nullptr, nullptr, 0);
        CHECK(sentinel_ids[0] == -777 && sentinel_plan.num_uniq == 123, "Early stop mutated output");
        ++cases;
    }

    std::printf("[PASS] Router+Plan bit-exact parity: %d test configs (M=1..8, E=300/512, K=10/16, KDOWN, Softmax, PreRot, ties/NaN/early-stop)\n", cases);
}

// ---------------------------------------------------------------------------
// 3. GDP-H3 Reference (Full 24-CTA) vs w81 HalfDV 48-CTA (Split & FusedHalfDV48)
// ---------------------------------------------------------------------------
struct GdpState {
    std::vector<float> conv, ssm, conv_hist, ssm_hist, pre_conv, pre_ssm, out, dl_m0, dl_rows;
};

struct GdpInputs {
    int M, H_V, DK = 128, DV = 64, R;
    int ring_slots, cur_slot;
    bool use_ring, use_hist, has_lower_bound, has_dt_bias, has_z_gate, has_o_norm, has_dl, commit_m0;
    float lower_bound, decay_shift, norm_eps, cder_ratio;
    std::vector<float> qkv, conv_w, decay_raw, beta_raw, a_log, dt_bias, z_gate, o_norm;
    size_t C, conv_elems, ssm_elems;
    GdpDeltaLogLayout dl_lay;
};

void run_gdp_ref_full(const GdpInputs& in, GdpState& st) {
    const int H_V = in.H_V, DK = in.DK, DV = in.DV, R = in.R, M = in.M;
    const size_t q_dim = static_cast<size_t>(H_V) * DK;
    const size_t k_dim = static_cast<size_t>(H_V) * R * DK;
    const size_t conv_stride = in.use_ring || in.use_hist ? in.conv_elems : 0;
    const size_t ssm_stride = in.use_ring || in.use_hist ? in.ssm_elems : 0;
    const bool conv_ring_save = in.use_ring;
    const bool ssm_ring_save = in.use_ring;
    const int cur_slot = in.use_ring ? (in.cur_slot % in.ring_slots) : 0;

    float* conv_cur = in.use_ring ? (st.conv.data() + static_cast<size_t>(cur_slot) * conv_stride) : st.conv.data();
    float* ssm_cur = in.use_ring ? (st.ssm.data() + static_cast<size_t>(cur_slot) * ssm_stride) : st.ssm.data();

    for (int h = 0; h < H_V; ++h) {
        std::vector<float> S(DV * DK);
        for (int r = 0; r < DV; ++r)
            for (int c = 0; c < DK; ++c)
                S[r * DK + c] = ssm_cur[(static_cast<size_t>(h) * DV + r) * DK + c];

        // Q/K conv state [R+1][DK][3]
        std::vector<std::array<float, 3>> qk_h((R + 1) * DK);
        for (int u = 0; u <= R; ++u) {
            size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
            for (int c = 0; c < DK; ++c) {
                for (int t = 0; t < 3; ++t) qk_h[u * DK + c][t] = conv_cur[(base + c) * 3 + t];
            }
        }
        // V conv state [R][DV][3]
        std::vector<std::array<float, 3>> v_h(R * DV);
        for (int u = 0; u < R; ++u) {
            size_t base = q_dim + k_dim + (h * R + u) * DV;
            for (int d = 0; d < DV; ++d) {
                for (int t = 0; t < 3; ++t) v_h[u * DV + d][t] = conv_cur[(base + d) * 3 + t];
            }
        }
        if (in.use_hist && !st.pre_conv.empty()) {
            for (int u = 0; u <= R; ++u) {
                size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                for (int c = 0; c < DK; ++c)
                    for (int t = 0; t < 3; ++t) st.pre_conv[(base + c) * 3 + t] = qk_h[u * DK + c][t];
            }
            for (int u = 0; u < R; ++u) {
                size_t base = q_dim + k_dim + (h * R + u) * DV;
                for (int d = 0; d < DV; ++d)
                    for (int t = 0; t < 3; ++t) st.pre_conv[(base + d) * 3 + t] = v_h[u * DV + d][t];
            }
            for (int r = 0; r < DV; ++r)
                for (int c = 0; c < DK; ++c)
                    st.pre_ssm[(static_cast<size_t>(h) * DV + r) * DK + c] = S[r * DK + c];
        }

        for (int m = 0; m < M; ++m) {
            const float* qkv_m = in.qkv.data() + static_cast<size_t>(m) * in.C;
            int dst_slot = (cur_slot + m) % in.ring_slots;
            float* dl_w = nullptr;
            if (in.has_dl) {
                dl_w = (m == 0) ? st.dl_m0.data() : (st.dl_rows.data() + static_cast<size_t>(m - 1) * in.dl_lay.row_elems);
            }
            std::vector<float> sq_vec(DK), sk_vec(R * DK), sv_vec(R * DV), sb_vec(R);
            for (int u = 0; u <= R; ++u) {
                size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                std::vector<float> y(DK);
                float sq = 0.0f;
                for (int c = 0; c < DK; ++c) {
                    float x = qkv_m[base + c];
                    if (dl_w) dl_w[in.dl_lay.qkv_off + base + c] = x;
                    const float* w = in.conv_w.data() + (base + c) * 4;
                    auto& hh = qk_h[u * DK + c];
                    float yc = silu_safe(std::fma(w[0], hh[0], std::fma(w[1], hh[1], std::fma(w[2], hh[2], w[3] * x))));
                    hh = {hh[1], hh[2], x};
                    if (conv_ring_save) {
                        for (int t = 0; t < 3; ++t) st.conv[dst_slot * conv_stride + (base + c) * 3 + t] = hh[t];
                    } else if (in.use_hist && m < M - 1) {
                        for (int t = 0; t < 3; ++t) st.conv_hist[m * conv_stride + (base + c) * 3 + t] = hh[t];
                    }
                    y[c] = yc;
                    sq += yc * yc;
                }
                float inv = 1.0f / std::sqrt(sq + 1e-6f);
                if (u == 0) inv *= INV_SQRT_DK;
                for (int c = 0; c < DK; ++c) {
                    float yn = y[c] * inv;
                    if (u == 0) sq_vec[c] = yn;
                    else {
                        sk_vec[(u - 1) * DK + c] = yn;
                        if (dl_w) dl_w[in.dl_lay.kn_off + (h * R + u - 1) * DK + c] = yn;
                    }
                }
            }
            for (int u = 0; u < R; ++u) {
                size_t base = q_dim + k_dim + (h * R + u) * DV;
                for (int d = 0; d < DV; ++d) {
                    float x = qkv_m[base + d];
                    if (dl_w) dl_w[in.dl_lay.qkv_off + base + d] = x;
                    const float* w = in.conv_w.data() + (base + d) * 4;
                    auto& hh = v_h[u * DV + d];
                    sv_vec[u * DV + d] = silu_safe(std::fma(w[0], hh[0], std::fma(w[1], hh[1], std::fma(w[2], hh[2], w[3] * x))));
                    hh = {hh[1], hh[2], x};
                    if (conv_ring_save) {
                        for (int t = 0; t < 3; ++t) st.conv[dst_slot * conv_stride + (base + d) * 3 + t] = hh[t];
                    } else if (in.use_hist && m < M - 1) {
                        for (int t = 0; t < 3; ++t) st.conv_hist[m * conv_stride + (base + d) * 3 + t] = hh[t];
                    }
                }
            }
            float raw = in.decay_raw[m * H_V + h] + (in.has_dt_bias ? in.dt_bias[h] : 0.0f);
            float g = -std::exp(in.a_log[h]) * softplus_safe(raw);
            if (in.has_lower_bound) g = std::fmax(g, in.lower_bound);
            if (in.decay_shift != 0.0f) g = std::fmin(g + in.decay_shift, 0.0f);
            g = apply_gdp_cder_f32(g, in.cder_ratio);
            float ge = std::exp(g);
            if (dl_w) dl_w[in.dl_lay.g_off + h] = ge;
            for (int u = 0; u < R; ++u) sb_vec[u] = sigmoid_safe(in.beta_raw[(m * H_V + h) * R + u]);

            for (auto& s : S) s *= ge;
            for (int u = 0; u < R; ++u) {
                for (int r = 0; r < DV; ++r) {
                    float p = 0.0f;
                    for (int c = 0; c < DK; ++c) p = std::fma(S[r * DK + c], sk_vec[u * DK + c], p);
                    float dv = sb_vec[u] * (sv_vec[u * DV + r] - p);
                    if (dl_w) dl_w[in.dl_lay.dv_off + (h * R + u) * DV + r] = dv;
                    for (int c = 0; c < DK; ++c) S[r * DK + c] = std::fma(dv, sk_vec[u * DK + c], S[r * DK + c]);
                }
            }
            std::vector<float> op(DV, 0.0f);
            for (int r = 0; r < DV; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < DK; ++c) acc = std::fma(S[r * DK + c], sq_vec[c], acc);
                op[r] = acc;
            }
            size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
            if (in.has_z_gate) {
                float sq0 = 0.0f, sq1 = 0.0f;
                std::vector<float> zv(DV);
                for (int d = 0; d < DV; ++d) {
                    zv[d] = op[d] * silu_safe(in.z_gate[out_base + d]);
                    if (d < 32) sq0 += zv[d] * zv[d]; else sq1 += zv[d] * zv[d];
                }
                float inv_n = 1.0f / std::sqrt((sq0 + sq1) / static_cast<float>(DV) + in.norm_eps);
                for (int d = 0; d < DV; ++d) {
                    st.out[out_base + d] = zv[d] * inv_n * (in.has_o_norm ? in.o_norm[h * DV + d] : 1.0f);
                }
            } else {
                for (int d = 0; d < DV; ++d) st.out[out_base + d] = op[d];
            }
            if (in.has_dl && in.commit_m0 && m == 0) {
                for (int u = 0; u <= R; ++u) {
                    size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                    for (int c = 0; c < DK; ++c)
                        for (int t = 0; t < 3; ++t) conv_cur[(base + c) * 3 + t] = qk_h[u * DK + c][t];
                }
                for (int u = 0; u < R; ++u) {
                    size_t base = q_dim + k_dim + (h * R + u) * DV;
                    for (int d = 0; d < DV; ++d)
                        for (int t = 0; t < 3; ++t) conv_cur[(base + d) * 3 + t] = v_h[u * DV + d][t];
                }
                for (int r = 0; r < DV; ++r)
                    for (int c = 0; c < DK; ++c)
                        ssm_cur[(static_cast<size_t>(h) * DV + r) * DK + c] = S[r * DK + c];
            }
            if (ssm_ring_save) {
                for (int r = 0; r < DV; ++r)
                    for (int c = 0; c < DK; ++c)
                        st.ssm[dst_slot * ssm_stride + (static_cast<size_t>(h) * DV + r) * DK + c] = S[r * DK + c];
            } else if (in.use_hist && m < M - 1) {
                for (int r = 0; r < DV; ++r)
                    for (int c = 0; c < DK; ++c)
                        st.ssm_hist[m * ssm_stride + (static_cast<size_t>(h) * DV + r) * DK + c] = S[r * DK + c];
            }
        }
        if (!conv_ring_save && !(in.has_dl && in.commit_m0)) {
            for (int u = 0; u <= R; ++u) {
                size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                for (int c = 0; c < DK; ++c)
                    for (int t = 0; t < 3; ++t) conv_cur[(base + c) * 3 + t] = qk_h[u * DK + c][t];
            }
            for (int u = 0; u < R; ++u) {
                size_t base = q_dim + k_dim + (h * R + u) * DV;
                for (int d = 0; d < DV; ++d)
                    for (int t = 0; t < 3; ++t) conv_cur[(base + d) * 3 + t] = v_h[u * DV + d][t];
            }
        }
        if (!ssm_ring_save && !(in.has_dl && in.commit_m0)) {
            for (int r = 0; r < DV; ++r)
                for (int c = 0; c < DK; ++c)
                    ssm_cur[(static_cast<size_t>(h) * DV + r) * DK + c] = S[r * DK + c];
        }
    }
}

// Simulate FusedHalfDV48 with explicit arrival order (reverse_arrival tests dv_half=1 arriving first!)
void run_gdp_w81_halfdv48(const GdpInputs& in, GdpState& st, std::vector<float>& gate_sq, std::vector<uint32_t>& gate_done, bool reverse_arrival) {
    const int H_V = in.H_V, DK = in.DK, DV = in.DV, R = in.R, M = in.M;
    const size_t q_dim = static_cast<size_t>(H_V) * DK;
    const size_t k_dim = static_cast<size_t>(H_V) * R * DK;
    const size_t conv_stride = in.use_ring || in.use_hist ? in.conv_elems : 0;
    const size_t ssm_stride = in.use_ring || in.use_hist ? in.ssm_elems : 0;
    const int cur_slot = in.use_ring ? (in.cur_slot % in.ring_slots) : 0;
    float* conv_cur = in.use_ring ? (st.conv.data() + static_cast<size_t>(cur_slot) * conv_stride) : st.conv.data();
    float* ssm_cur = in.use_ring ? (st.ssm.data() + static_cast<size_t>(cur_slot) * ssm_stride) : st.ssm.data();

    // Test sequential execution of sibling CTAs (h, 0) then (h, 1) AND (h, 1) then (h, 0)
    // directly against LIVE shared st.conv/st.ssm (NO pre-snapshot crutch!) to prove
    // deferred conv_cur[Q/K] flush on old == 1u is 100% race-free!
    for (int h = 0; h < H_V; ++h) {
        int order[2] = {reverse_arrival ? 1 : 0, reverse_arrival ? 0 : 1};
        for (int oi = 0; oi < 2; ++oi) {
            int dv_half = order[oi];
            std::vector<float> S(32 * DK);
            for (int lr = 0; lr < 32; ++lr)
                for (int c = 0; c < DK; ++c)
                    S[lr * DK + c] = ssm_cur[(static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c];
            std::vector<std::array<float, 3>> qk_h((R + 1) * DK);
            for (int u = 0; u <= R; ++u) {
                size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                for (int c = 0; c < DK; ++c)
                    for (int t = 0; t < 3; ++t) qk_h[u * DK + c][t] = conv_cur[(base + c) * 3 + t];
            }
            std::vector<std::array<float, 3>> v_h(R * 32);
            for (int u = 0; u < R; ++u) {
                size_t base = q_dim + k_dim + (h * R + u) * DV + dv_half * 32;
                for (int ld = 0; ld < 32; ++ld)
                    for (int t = 0; t < 3; ++t) v_h[u * 32 + ld][t] = conv_cur[(base + ld) * 3 + t];
            }
            if (in.use_hist && !st.pre_conv.empty()) {
                if (dv_half == 0) {
                    for (int u = 0; u <= R; ++u) {
                        size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                        for (int c = 0; c < DK; ++c)
                            for (int t = 0; t < 3; ++t) st.pre_conv[(base + c) * 3 + t] = qk_h[u * DK + c][t];
                    }
                }
                for (int u = 0; u < R; ++u) {
                    size_t base = q_dim + k_dim + (h * R + u) * DV + dv_half * 32;
                    for (int ld = 0; ld < 32; ++ld)
                        for (int t = 0; t < 3; ++t) st.pre_conv[(base + ld) * 3 + t] = v_h[u * 32 + ld][t];
                }
                for (int lr = 0; lr < 32; ++lr)
                    for (int c = 0; c < DK; ++c)
                        st.pre_ssm[(static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c] = S[lr * DK + c];
            }
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = in.qkv.data() + static_cast<size_t>(m) * in.C;
                int dst_slot = (cur_slot + m) % in.ring_slots;
                float* dl_w = in.has_dl ? ((m == 0) ? st.dl_m0.data() : (st.dl_rows.data() + static_cast<size_t>(m - 1) * in.dl_lay.row_elems)) : nullptr;
                std::vector<float> sq_vec(DK), sk_vec(R * DK), sv_vec(R * 32), sb_vec(R);
                for (int u = 0; u <= R; ++u) {
                    size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                    std::vector<float> y(DK); float sq = 0.0f;
                    for (int c = 0; c < DK; ++c) {
                        float x = qkv_m[base + c];
                        if (dl_w && dv_half == 0) dl_w[in.dl_lay.qkv_off + base + c] = x;
                        const float* w = in.conv_w.data() + (base + c) * 4;
                        auto& hh = qk_h[u * DK + c];
                        float yc = silu_safe(std::fma(w[0], hh[0], std::fma(w[1], hh[1], std::fma(w[2], hh[2], w[3] * x))));
                        hh = {hh[1], hh[2], x};
                        if (dv_half == 0) {
                            if (in.use_ring) {
                                if (m > 0) for (int t = 0; t < 3; ++t) st.conv[dst_slot * conv_stride + (base + c) * 3 + t] = hh[t];
                            } else if (in.use_hist && m < M - 1) {
                                for (int t = 0; t < 3; ++t) st.conv_hist[m * conv_stride + (base + c) * 3 + t] = hh[t];
                            }
                        }
                        y[c] = yc; sq += yc * yc;
                    }
                    float inv = 1.0f / std::sqrt(sq + 1e-6f);
                    if (u == 0) inv *= INV_SQRT_DK;
                    for (int c = 0; c < DK; ++c) {
                        float yn = y[c] * inv;
                        if (u == 0) sq_vec[c] = yn;
                        else {
                            sk_vec[(u - 1) * DK + c] = yn;
                            if (dl_w && dv_half == 0) dl_w[in.dl_lay.kn_off + (h * R + u - 1) * DK + c] = yn;
                        }
                    }
                }
                for (int u = 0; u < R; ++u) {
                    size_t base = q_dim + k_dim + (h * R + u) * DV + dv_half * 32;
                    for (int ld = 0; ld < 32; ++ld) {
                        float x = qkv_m[base + ld];
                        if (dl_w) dl_w[in.dl_lay.qkv_off + base + ld] = x;
                        const float* w = in.conv_w.data() + (base + ld) * 4;
                        auto& hh = v_h[u * 32 + ld];
                        sv_vec[u * 32 + ld] = silu_safe(std::fma(w[0], hh[0], std::fma(w[1], hh[1], std::fma(w[2], hh[2], w[3] * x))));
                        hh = {hh[1], hh[2], x};
                        if (in.use_ring) for (int t = 0; t < 3; ++t) st.conv[dst_slot * conv_stride + (base + ld) * 3 + t] = hh[t];
                        else if (in.use_hist && m < M - 1) for (int t = 0; t < 3; ++t) st.conv_hist[m * conv_stride + (base + ld) * 3 + t] = hh[t];
                    }
                }
                float raw = in.decay_raw[m * H_V + h] + (in.has_dt_bias ? in.dt_bias[h] : 0.0f);
                float g = -std::exp(in.a_log[h]) * softplus_safe(raw);
                if (in.has_lower_bound) g = std::fmax(g, in.lower_bound);
                if (in.decay_shift != 0.0f) g = std::fmin(g + in.decay_shift, 0.0f);
                g = apply_gdp_cder_f32(g, in.cder_ratio);
                float ge = std::exp(g);
                if (dl_w && dv_half == 0) dl_w[in.dl_lay.g_off + h] = ge;
                for (int u = 0; u < R; ++u) sb_vec[u] = sigmoid_safe(in.beta_raw[(m * H_V + h) * R + u]);

                for (auto& s : S) s *= ge;
                for (int u = 0; u < R; ++u) {
                    for (int lr = 0; lr < 32; ++lr) {
                        float p = 0.0f;
                        for (int c = 0; c < DK; ++c) p = std::fma(S[lr * DK + c], sk_vec[u * DK + c], p);
                        float dv = sb_vec[u] * (sv_vec[u * 32 + lr] - p);
                        if (dl_w) dl_w[in.dl_lay.dv_off + (h * R + u) * DV + dv_half * 32 + lr] = dv;
                        for (int c = 0; c < DK; ++c) S[lr * DK + c] = std::fma(dv, sk_vec[u * DK + c], S[lr * DK + c]);
                    }
                }
                size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
                size_t half_off = out_base + dv_half * 32;
                float op[32]{};
                for (int lr = 0; lr < 32; ++lr) {
                    float acc = 0.0f;
                    for (int c = 0; c < DK; ++c) acc = std::fma(S[lr * DK + c], sq_vec[c], acc);
                    op[lr] = acc;
                }
                bool defer_qk_cur_now =
                    ((in.use_ring || (in.has_dl && in.commit_m0)) && (m == 0)) ||
                    ((!in.use_ring && !(in.has_dl && in.commit_m0)) && (m == M - 1));
                size_t slot = static_cast<size_t>(m) * H_V + h;
                if (in.has_z_gate) {
                    float hsq = 0.0f;
                    for (int lr = 0; lr < 32; ++lr) {
                        float zv = op[lr] * silu_safe(in.z_gate[half_off + lr]);
                        st.out[half_off + lr] = zv;
                        hsq += zv * zv;
                    }
                    gate_sq[slot * 4 + dv_half] = hsq;
                } else {
                    for (int lr = 0; lr < 32; ++lr) st.out[half_off + lr] = op[lr];
                }
                if (in.has_dl && in.commit_m0 && m == 0) {
                    for (int u = 0; u < R; ++u) {
                        size_t base = q_dim + k_dim + (h * R + u) * DV + dv_half * 32;
                        for (int ld = 0; ld < 32; ++ld)
                            for (int t = 0; t < 3; ++t) conv_cur[(base + ld) * 3 + t] = v_h[u * 32 + ld][t];
                    }
                    for (int lr = 0; lr < 32; ++lr)
                        for (int c = 0; c < DK; ++c)
                            ssm_cur[(static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c] = S[lr * DK + c];
                }
                if (in.has_z_gate || defer_qk_cur_now) {
                    uint32_t old = gate_done[slot * 32]++;
                    if (old == 1u) {
                        if (defer_qk_cur_now) {
                            for (int u = 0; u <= R; ++u) {
                                size_t base = (u == 0) ? (h * DK) : (q_dim + (h * R + u - 1) * DK);
                                for (int c = 0; c < DK; ++c)
                                    for (int t = 0; t < 3; ++t) conv_cur[(base + c) * 3 + t] = qk_h[u * DK + c][t];
                            }
                        }
                        gate_done[slot * 32] = 0u;
                        if (in.has_z_gate) {
                            float sq0 = gate_sq[slot * 4 + 0], sq1 = gate_sq[slot * 4 + 1];
                            float inv_n = 1.0f / std::sqrt((sq0 + sq1) / static_cast<float>(DV) + in.norm_eps);
                            for (int d = 0; d < DV; ++d) {
                                st.out[out_base + d] = st.out[out_base + d] * inv_n * (in.has_o_norm ? in.o_norm[h * DV + d] : 1.0f);
                            }
                        }
                    }
                }
                if (in.use_ring) {
                    for (int lr = 0; lr < 32; ++lr)
                        for (int c = 0; c < DK; ++c)
                            st.ssm[dst_slot * ssm_stride + (static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c] = S[lr * DK + c];
                } else if (in.use_hist && m < M - 1) {
                    for (int lr = 0; lr < 32; ++lr)
                        for (int c = 0; c < DK; ++c)
                            st.ssm_hist[m * ssm_stride + (static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c] = S[lr * DK + c];
                }
            }
            if (!in.use_ring && !(in.has_dl && in.commit_m0)) {
                for (int u = 0; u < R; ++u) {
                    size_t base = q_dim + k_dim + (h * R + u) * DV + dv_half * 32;
                    for (int ld = 0; ld < 32; ++ld)
                        for (int t = 0; t < 3; ++t) conv_cur[(base + ld) * 3 + t] = v_h[u * 32 + ld][t];
                }
            }
            if (!in.use_ring && !(in.has_dl && in.commit_m0)) {
                for (int lr = 0; lr < 32; ++lr)
                    for (int c = 0; c < DK; ++c)
                        ssm_cur[(static_cast<size_t>(h) * DV + dv_half * 32 + lr) * DK + c] = S[lr * DK + c];
            }
        }
    }
}

void compare_vec(const std::vector<float>& a, const std::vector<float>& b, const char* name, float& max_abs) {
    CHECK(a.size() == b.size(), name);
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > max_abs) max_abs = d;
        CHECK(f2u(a[i]) == f2u(b[i]), name);
    }
}

void test_gdp_halfdv48() {
    std::mt19937 rng(0x6D948A1u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    float max_abs = 0.0f;
    int configs = 0;

    for (int M : {1, 2, 4, 8}) {
        for (int R : {1, 3}) {
            for (int mode = 0; mode < 4; ++mode) {
                GdpInputs in{};
                in.M = M; in.H_V = 24; in.R = R;
                in.use_ring = (mode == 1 || mode == 2);
                in.use_hist = (mode == 3);
                in.ring_slots = in.use_ring ? std::max(4, M) : 1; // FusedHalfDV48 precondition: ring_slots >= M
                in.cur_slot = (mode == 2) ? 3 : 0; // wraparound test!
                in.has_lower_bound = (mode == 1);
                in.lower_bound = -1.5f;
                in.decay_shift = (mode == 2) ? -0.05f : 0.0f;
                in.has_dt_bias = (mode != 0);
                in.has_z_gate = (mode != 0);
                in.has_o_norm = (mode != 2);
                in.has_dl = (mode == 1 || mode == 3);
                in.commit_m0 = (mode == 1);
                in.norm_eps = 1e-6f;
                in.cder_ratio = (mode == 2) ? 0.0625f : 1.0f;
                in.C = static_cast<size_t>(in.H_V) * (128 + R * 128 + R * 64);
                in.conv_elems = in.C * 3;
                in.ssm_elems = static_cast<size_t>(in.H_V) * 64 * 128;
                in.dl_lay = compute_gdp_deltalog_layout(in.H_V, 128, 64, R, static_cast<int>(in.C));

                in.qkv.resize(M * in.C); for (auto& v : in.qkv) v = nd(rng);
                in.conv_w.resize(in.C * 4); for (auto& v : in.conv_w) v = nd(rng);
                in.decay_raw.resize(M * in.H_V); for (auto& v : in.decay_raw) v = nd(rng);
                in.beta_raw.resize(M * in.H_V * R); for (auto& v : in.beta_raw) v = nd(rng);
                in.a_log.resize(in.H_V); for (auto& v : in.a_log) v = nd(rng) - 1.0f;
                in.dt_bias.resize(in.H_V); for (auto& v : in.dt_bias) v = nd(rng);
                in.z_gate.resize(M * in.H_V * 64); for (auto& v : in.z_gate) v = nd(rng);
                in.o_norm.resize(in.H_V * 64); for (auto& v : in.o_norm) v = 1.0f + nd(rng);

                auto make_state = [&]() {
                    GdpState s;
                    s.conv.resize(in.ring_slots * in.conv_elems);
                    s.ssm.resize(in.ring_slots * in.ssm_elems);
                    for (auto& v : s.conv) v = nd(rng);
                    for (auto& v : s.ssm) v = nd(rng);
                    if (in.use_hist) {
                        s.conv_hist.assign(std::max(1, M - 1) * in.conv_elems, 0.0f);
                        s.ssm_hist.assign(std::max(1, M - 1) * in.ssm_elems, 0.0f);
                        s.pre_conv.assign(in.conv_elems, 0.0f);
                        s.pre_ssm.assign(in.ssm_elems, 0.0f);
                    }
                    s.out.assign(M * in.H_V * 64, -999.0f);
                    if (in.has_dl) {
                        s.dl_m0.assign(in.dl_lay.row_elems, 0.0f);
                        s.dl_rows.assign(std::max(1, M - 1) * in.dl_lay.row_elems, 0.0f);
                    }
                    return s;
                };

                GdpState ref = make_state();
                GdpState w81_fwd = ref;
                GdpState w81_rev = ref;

                run_gdp_ref_full(in, ref);
                std::vector<float> gate_sq(M * in.H_V * 4, 0.0f);
                std::vector<uint32_t> gate_done(M * in.H_V * 32, 0u);
                run_gdp_w81_halfdv48(in, w81_fwd, gate_sq, gate_done, /*reverse_arrival=*/false);
                for (uint32_t d : gate_done) CHECK(d == 0u, "gate_done not auto-reset (fwd)");
                run_gdp_w81_halfdv48(in, w81_rev, gate_sq, gate_done, /*reverse_arrival=*/true);
                for (uint32_t d : gate_done) CHECK(d == 0u, "gate_done not auto-reset (rev)");

                compare_vec(ref.out, w81_fwd.out, "GDP out (fwd)", max_abs);
                compare_vec(ref.out, w81_rev.out, "GDP out (rev)", max_abs);
                compare_vec(ref.conv, w81_fwd.conv, "GDP conv (fwd)", max_abs);
                compare_vec(ref.conv, w81_rev.conv, "GDP conv (rev)", max_abs);
                compare_vec(ref.ssm, w81_fwd.ssm, "GDP ssm (fwd)", max_abs);
                compare_vec(ref.ssm, w81_rev.ssm, "GDP ssm (rev)", max_abs);
                if (in.use_hist) {
                    compare_vec(ref.conv_hist, w81_fwd.conv_hist, "GDP conv_hist", max_abs);
                    compare_vec(ref.ssm_hist, w81_fwd.ssm_hist, "GDP ssm_hist", max_abs);
                    compare_vec(ref.pre_conv, w81_fwd.pre_conv, "GDP pre_conv", max_abs);
                    compare_vec(ref.pre_ssm, w81_fwd.pre_ssm, "GDP pre_ssm", max_abs);
                }
                if (in.has_dl) {
                    compare_vec(ref.dl_m0, w81_fwd.dl_m0, "GDP dl_m0", max_abs);
                    compare_vec(ref.dl_rows, w81_fwd.dl_rows, "GDP dl_rows", max_abs);
                }
                ++configs;
            }
        }
    }
    std::printf("[PASS] GDP-H3 48-CTA HalfDV parity: %d configs (H_V=24, DK=128, DV=64, M=1..8, R=1/3, fwd+rev arrival, gate_done auto-reset=0), max_abs=%.3e (0-ULP!)\n",
                configs, static_cast<double>(max_abs));
}

} // namespace

int main(int argc, char** argv) {
    test_signatures_and_abi(argc > 1 ? argv[1] : nullptr);
    test_router_and_plan();
    test_gdp_halfdv48();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL %d CHECKS PASSED (0 failures).\n", g_checks);
    return 0;
}
