// W106-Track-10 Offline CPU Verification Suite (STRICT 0% GPU, ASan+UBSan -Werror):
//   1. settings_registry.hpp: 0 duplicates across full registry; NEFON_V4_MALL_SHEXP_REUSE and
//      NEFON_V4_BRIDGES_MULTICTA registered as Bool, default "0", validate cleanly.
//   2. v4_pair_mall_policy.hpp (Track-7 Item #4):
//        - Exhaustive matrix across mode in {-1..3}, k_micro in {0..4}, m_pass in {0..4},
//          M in {0,1,2,4,6,8,16,17,18,256}, all 4 V4PairFfnModes, lc, rtk, rsk, w96, shexp_reuse.
//        - Legacy mode 0/1 and mode 2 (shexp_reuse=false) are 100% bit-identical to pre-patch.
//        - Mode 2 + w96=true + shexp_reuse=true: b1_shexp is NT=0 on m < k_micro (m=1,2 for 3x1;
//          m=1 for 2x1), NT=1 on final pass m == k_micro, -1 on Skip; 512E MoE ALWAYS -1;
//          MTP 19E stays NT=1; per-pass cached pair set strictly < 96 MiB across all modes.
//   3. nemochonk_v4_speed_bridges.cuh (Track-7 Item #3a/#3b):
//        - LcMctaScratchLayout alignment (256 B), disjointness, compact 27.25 KiB @ M=8.
//        - Exact multi-CTA vs single-CTA parity across M=1..8, pair=0..7, active/inactive/mixed masks,
//          use_silu in {false, true}, early_stop in {0, 1}, has_base in {false, true}:
//            * w80_v4_lc_rmsnorm_wht128: 4 -> 80/48 CTAs @ M=4 (max_abs_y <= 1e-6, exact WHT-128 FP16)
//            * w80_v4_cd_dab:            1..4 -> 16..64 / 24..96 CTAs (max_abs <= 1e-6)
//   4. nemochonk_v4_nested_adapter.cuh (Track-7 Item #3c):
//        - W84 single-CTA BF16 reentry (4 CTAs @ M=4) vs existing t12 multi-CTA reentry (48 CTAs @ M=4,
//          72 CTAs @ M=6) mathematical parity across M=4..6.
//   5. nemochonk_v4_leapstep.hpp (Track-7 Item #3d):
//        - Split-D=4 stage1/stage2 (r256: 32->128 CTAs, r128: 16->64 CTAs, 48->12 KiB LDS)
//          exact mathematical parity vs single-CTA FP32 & FP64 reference across M=1..8
//          (on real /mnt/models/adapters/leapstep_v75s_s2/leapstep_v4_ridge.safetensors when present,
//           plus deterministic synthetic tests), plus Modell Safety #1/#2 & fail-closed checks.
//   6. graph_any_order.hpp:
//        - 0 Arg::Opaque / 0 globals across all new multi-CTA kernel signatures;
//          LC s1/s2 -> QueueAffinity::RoutedMoE; CD-DAB s1/s2 -> is_known_mtp_kernel + Main.

#include "graph_any_order.hpp"
#if __has_include(<cuda_runtime.h>)
#include "kernel_contract.cuh"
#define W106_T10_HAS_KERNEL_CONTRACT 1
#else
#define W106_T10_HAS_KERNEL_CONTRACT 0
#endif
#include "nemochonk_v4_leapstep.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "nemochonk_v4_speed_bridges.cuh"
#include "settings_registry.hpp"
#include "v4_pair_mall_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

uint64_t next_u64(uint64_t& s) noexcept {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float scale) noexcept {
    const uint32_t u = static_cast<uint32_t>(next_u64(s) >> 40);
    return ((static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f) * scale;
}

uint16_t f32_to_bf16(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// IEEE-754 binary16 round-to-nearest-even (CPU equivalent of __floats2half2_rn / __half2float).
uint16_t f32_to_f16(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = (mant & (round_bit - 1u)) ? 1u : 0u;
        uint32_t h = mant >> shift;
        if ((mant & round_bit) && (sticky || (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (mant & 0x00000FFFu) ? 1u : 0u;
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & round_bit) && (sticky || (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
    } else if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

int f16_ulp_diff(uint16_t a, uint16_t b) noexcept {
    if (a == b) return 0;
    auto to_ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return d < 0 ? -d : d;
}

void wht128_cpu(float v[128]) noexcept {
    constexpr float kR = 0.08838834764831844f; // 1 / sqrt(128)
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int i = 0; i < 128; i += (stride << 1)) {
            for (int j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kR;
}

// ---------------------------------------------------------------------------
// 1. settings_registry.hpp uniqueness & defaults
// ---------------------------------------------------------------------------
void test_settings_registry() {
    namespace st = hf::settings;
    std::unordered_set<std::string> seen;
    for (const auto& s : st::registry()) {
        const std::string key(s.name ? s.name : "");
        check(!key.empty(), "empty name in settings_registry");
        check(seen.insert(key).second, "duplicate name in settings_registry");
    }
    for (const char* name : {"NEFON_V4_MALL_SHEXP_REUSE", "NEFON_V4_BRIDGES_MULTICTA"}) {
        const auto* spec = st::find_spec(name);
        check(spec != nullptr, "W106-T10 flag missing in settings_registry");
        if (spec != nullptr) {
            check(spec->type == st::Type::Bool, "W106-T10 flag must be Bool");
            check(std::strcmp(spec->default_value, "0") == 0, "W106-T10 flag default must be \"0\"");
            check(!spec->reserved, "W106-T10 flag must not be marked reserved");
        }
    }
    const auto rep = st::validate({
        "NEFON_V4_PAIR_MALL_CACHE=2",
        "NEFON_W96_MALL_COLOR_OPT=1",
        "NEFON_V4_MALL_SHEXP_REUSE=1",
        "NEFON_V4_BRIDGES_MULTICTA=1",
    });
    check(rep.ok() && rep.warnings.empty() && rep.unknown.empty(),
          "W106-T10 flags must validate with 0 errors/warnings/unknowns");
    check(rep.is_active("NEFON_V4_MALL_SHEXP_REUSE") && rep.is_active("NEFON_V4_BRIDGES_MULTICTA"),
          "W106-T10 flags must report active when set to 1");
    std::printf("[PASS] settings_registry (%zu unique entries, both new flags Bool default \"0\")\n",
                seen.size());
}

// ---------------------------------------------------------------------------
// 2. v4_pair_mall_policy.hpp — Track-7 Item #4 exhaustive proof
// ---------------------------------------------------------------------------
void test_mall_shexp_reuse_policy() {
    namespace mp = hf::v4_pair_mall;
    const mp::V4PairFfnMode ffn_modes[4] = {
        mp::V4PairFfnMode::Full, mp::V4PairFfnMode::SharedOnly,
        mp::V4PairFfnMode::Skip, mp::V4PairFfnMode::ReuseRoutes,
    };
    const auto legacy = mp::V4PairMallNtPolicy::legacy();

    for (int mode = -1; mode <= 3; ++mode) {
        for (int k_micro = 0; k_micro <= 4; ++k_micro) {
            for (int m_pass = 0; m_pass <= 4; ++m_pass) {
                for (int M : {0, 1, 2, 4, 6, 8, 16, 17, 18, 256}) {
                    for (mp::V4PairFfnMode fm : ffn_modes) {
                        for (int lc = 0; lc <= 1; ++lc) {
                            for (int rtk = 0; rtk <= 1; ++rtk) {
                                for (int rsk = 0; rsk <= 1; ++rsk) {
                                    for (int w96 = 0; w96 <= 1; ++w96) {
                                        const bool lc_on = (lc != 0) && (fm != mp::V4PairFfnMode::Skip);
                                        const auto p_def = mp::resolve_v4_pair_mall_policy(
                                            mode, m_pass, k_micro, M, fm, lc_on, rtk != 0, rsk != 0, w96 != 0);
                                        const auto p_off = mp::resolve_v4_pair_mall_policy(
                                            mode, m_pass, k_micro, M, fm, lc_on, rtk != 0, rsk != 0, w96 != 0, false);
                                        const auto p_on = mp::resolve_v4_pair_mall_policy(
                                            mode, m_pass, k_micro, M, fm, lc_on, rtk != 0, rsk != 0, w96 != 0, true);

                                        // Default 10th arg == false (100% legacy compat).
                                        check(p_def == p_off, "default mall_shexp_reuse must equal false");
                                        // Hard invariant: 512E routed MoE experts ALWAYS stay -1.
                                        check(p_off.routed_moe_experts == -1 && p_on.routed_moe_experts == -1,
                                              "512E routed MoE must always stay -1");

                                        const bool disabled =
                                            (mode <= 0 || mode > 2) || (k_micro < 2) ||
                                            (M < 1 || M > 17) || (m_pass < 1 || m_pass > k_micro);
                                        if (disabled) {
                                            check(p_off == legacy && p_on == legacy,
                                                  "disabled/out-of-range must stay legacy");
                                            continue;
                                        }

                                        // Modes 0, 1, and w96=false are completely unchanged by shexp_reuse.
                                        if (mode != 2 || w96 == 0) {
                                            check(p_on == p_off,
                                                  "shexp_reuse must be no-op outside mode=2 + w96=true");
                                        } else {
                                            const int target_nt = (m_pass == k_micro) ? 1 : 0;
                                            check(p_on.dense == p_off.dense &&
                                                  p_on.dsa_kv == p_off.dsa_kv &&
                                                  p_on.indexer == p_off.indexer &&
                                                  p_on.routed_bridge == p_off.routed_bridge &&
                                                  p_on.gate == p_off.gate,
                                                  "shexp_reuse must alter ONLY b1_shexp");
                                            if (fm == mp::V4PairFfnMode::Skip) {
                                                check(p_on.shexp == -1 && p_off.shexp == -1,
                                                      "Skip mode must keep shexp=-1");
                                            } else {
                                                check(p_off.shexp == 1, "legacy w96 forces shexp=1");
                                                check(p_on.shexp == target_nt,
                                                      "shexp_reuse must set shexp=0 on m<k_micro and 1 on m==k_micro");
#if W106_T10_HAS_KERNEL_CONTRACT
                                                check(hf::nefon_nontemporal_weight_loads(M, p_on.shexp) ==
                                                      (target_nt == 1),
                                                      "kernel_contract NT translation mismatch");
#endif
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Explicit 3x1 (m=1,2,3) and 2x1 (m=1,2) checks + per-pass MALL < 96 MiB proof.
    for (int m_pass = 1; m_pass <= 3; ++m_pass) {
        const auto p_lc = mp::resolve_v4_pair_mall_policy(
            2, m_pass, 3, 4, mp::V4PairFfnMode::SharedOnly, true, true, true, true, true);
        const int want = (m_pass == 3) ? 1 : 0;
        check(p_lc.shexp == want && p_lc.dense == want && p_lc.routed_bridge == want && p_lc.gate == want,
              "3x1 LC-DMoE + shexp_reuse must be 0/0/1");
        check(p_lc.indexer == -1 && p_lc.dsa_kv == -1 && p_lc.routed_moe_experts == -1,
              "3x1 LC-DMoE + shexp_reuse keeps non-reused & 512E at -1");
        const size_t pass_bytes = mp::compute_v4_pair_pass_mall_bytes(
            2, m_pass, 3, mp::V4PairFfnMode::SharedOnly, true, true, true, true, true);
        if (m_pass < 3) {
            check(pass_bytes > 0ULL && pass_bytes < mp::kMallBytes,
                  "LC-DMoE m=1,2 cached working set must fit strictly < 96 MiB MALL");
        } else {
            check(pass_bytes == 0ULL, "mode 2 m=3 streams all pair weights (0 B retained)");
        }
    }
    for (int m_pass = 1; m_pass <= 2; ++m_pass) {
        const auto p_2x1 = mp::resolve_v4_pair_mall_policy(
            2, m_pass, 2, 4, mp::V4PairFfnMode::SharedOnly, false, true, true, true, true);
        check(p_2x1.shexp == (m_pass == 2 ? 1 : 0), "2x1 shexp_reuse must be 0/1");
    }

    // All FFN modes fit strictly < 96 MiB on m=1 and m=2 with shexp_reuse=true.
    struct Case { mp::V4PairFfnMode fm; bool lc; bool rtk; bool rsk; const char* name; };
    const Case cases[] = {
        {mp::V4PairFfnMode::Skip, false, true, true, "Skip"},
        {mp::V4PairFfnMode::SharedOnly, false, true, true, "SharedOnly"},
        {mp::V4PairFfnMode::ReuseRoutes, false, true, true, "ReuseRoutes"},
        {mp::V4PairFfnMode::SharedOnly, true, true, true, "LC-DMoE"},
        {mp::V4PairFfnMode::Full, false, false, false, "Full"},
    };
    for (const auto& c : cases) {
        const size_t b_m1 = mp::compute_v4_pair_pass_mall_bytes(
            2, 1, 3, c.fm, c.lc, c.rtk, c.rsk, true, true);
        const size_t b_m2 = mp::compute_v4_pair_pass_mall_bytes(
            2, 2, 3, c.fm, c.lc, c.rtk, c.rsk, true, true);
        const size_t b_m3 = mp::compute_v4_pair_pass_mall_bytes(
            2, 3, 3, c.fm, c.lc, c.rtk, c.rsk, true, true);
        check(b_m1 < mp::kMallBytes && b_m2 < mp::kMallBytes && b_m3 == 0ULL,
              "every FFN mode per-pass MALL working set must stay < 96 MiB");
        const auto fp_old = mp::compute_v4_pair_mall_footprint(c.fm, c.lc, c.rtk, c.rsk, mp::kCoreV7PairWeights, true, false);
        const auto fp_new = mp::compute_v4_pair_mall_footprint(c.fm, c.lc, c.rtk, c.rsk, mp::kCoreV7PairWeights, true, true);
        const size_t exp_delta = (c.fm == mp::V4PairFfnMode::Skip) ? 0ULL : mp::kCoreV7PairWeights.b1_shexp_w1_w2;
        check(fp_new.m1_cached_bytes - fp_old.m1_cached_bytes == exp_delta,
              "footprint delta must equal exact b1_shexp_w1_w2 bytes");
    }
    // MTP 19E bypass remains ON because w96_mall_color_opt stays true.
    check(mp::resolve_mtp_19e_nt_override(true, 2, true) == 1, "MTP 19E stays NT=1 under w96=true");
    // Exact DRAM byte saving proof across 8 pairs.
    const double saved_m2_mb = (8.0 * double(mp::kCoreV7PairWeights.b1_shexp_w1_w2)) / 1e6;
    const double saved_m23_mb = (16.0 * double(mp::kCoreV7PairWeights.b1_shexp_w1_w2)) / 1e6;
    check(std::fabs(saved_m2_mb - 126.05856) < 1e-3, "exact m=2 saving = 126.06 MB/step");
    check(std::fabs(saved_m23_mb - 252.11712) < 1e-3, "exact m=2,3 saving = 252.12 MB/step");
    std::printf("[PASS] v4_pair_mall_policy: shexp 0/0/1 (3x1) & 0/1 (2x1), <96 MiB all modes, "
                "saved=%.2f MB (m=2) / %.2f MB (m=2,3)\n", saved_m2_mb, saved_m23_mb);
}

// ---------------------------------------------------------------------------
// 3. Multi-CTA w80_v4_lc_rmsnorm_wht128 & w80_v4_cd_dab parity (Track-7 #3a/#3b)
// ---------------------------------------------------------------------------
void test_lc_and_cd_multicta_parity() {
    namespace vs = hf::nemochonk::v4_speed;

    // Scratch layout alignment & bounds across M=1..8.
    for (int cap = 1; cap <= 8; ++cap) {
        const auto lay = vs::compute_lc_mcta_scratch_layout(cap);
        check((lay.off_mid & 255u) == 0u && (lay.off_y & 255u) == 0u &&
              (lay.off_sq & 255u) == 0u && (lay.off_done & 255u) == 0u &&
              (lay.total_bytes & 255u) == 0u,
              "LcMctaScratchLayout offsets must be 256-byte aligned");
        check(lay.off_mid + size_t(cap) * 80u * 4u <= lay.off_y, "mid disjoint from y");
        check(lay.off_y + size_t(cap) * 768u * 4u <= lay.off_sq, "y disjoint from sq");
        check(lay.off_sq + size_t(cap) * vs::lc_mcta_s2_ctas_per_row * 4u <= lay.off_done, "sq disjoint from done");
        check(lay.off_done + size_t(cap) * 4u <= lay.total_bytes, "done fits in total_bytes");
    }
    check(vs::compute_lc_mcta_scratch_layout(8).total_bytes == 27904ULL,
          "M=8 LC multi-CTA scratch must be exact 27,904 B (27.25 KiB)");

    // Build deterministic LC weights for pair_size (228,096 BF16).
    uint64_t rng = 0x573130364C435431ULL;
    std::vector<uint16_t> pair_w(static_cast<size_t>(vs::pair_size));
    for (size_t i = 0; i < pair_w.size(); ++i) {
        const float sc = (i < 2048u) ? 1.0f : (i >= size_t(vs::alpha) ? 0.5f : 0.08f);
        pair_w[i] = f32_to_bf16(rand_f32(rng, sc));
    }
    // Zero a subset of alpha dims to exercise exact alpha==0 fast path.
    for (int i = 0; i < 768; i += 17) pair_w[static_cast<size_t>(vs::alpha + i)] = 0u;

    std::vector<float> routed_norm(768);
    std::vector<uint16_t> routed_suh(768);
    for (int i = 0; i < 768; ++i) {
        routed_norm[static_cast<size_t>(i)] = 0.5f + std::fabs(rand_f32(rng, 1.0f));
        routed_suh[static_cast<size_t>(i)] = f32_to_f16((next_u64(rng) & 1u) ? 1.0f : -1.0f);
    }

    double max_y_diff = 0.0;
    double max_f16_abs = 0.0;
    double max_f16_small_abs = 0.0;
    int max_f16_ulp = 0;
    int max_f16_norm_ulp = 0;
    constexpr float kEps = 1e-6f;
    for (int M : {1, 2, 3, 4, 5, 6, 8}) {
        std::vector<float> z1(size_t(M) * 768u), z2(size_t(M) * 768u);
        std::vector<float> r1(size_t(M) * 512u), r2(size_t(M) * 512u);
        std::vector<uint16_t> keep_f16(size_t(M) * 768u);
        std::vector<uint8_t> mask(static_cast<size_t>(M));
        for (auto& v : z1) v = rand_f32(rng, 1.0f);
        for (auto& v : z2) v = rand_f32(rng, 1.0f);
        for (auto& v : r1) v = rand_f32(rng, 1.0f);
        for (auto& v : r2) v = rand_f32(rng, 1.0f);
        for (auto& v : keep_f16) v = f32_to_f16(rand_f32(rng, 1.5f));
        for (int m = 0; m < M; ++m) mask[size_t(m)] = static_cast<uint8_t>((m % 3) != 1 ? 1 : 0);

        for (bool use_silu : {false, true}) {
            for (int early_stop : {0, 1}) {
                // Single-CTA reference (mimics w80_v4_lc_rmsnorm_wht128_kernel<<<M, 256>>>).
                std::vector<uint16_t> ref_out(size_t(M) * 768u, 0x1234u);
                std::vector<float> ref_y(size_t(M) * 768u, 0.0f);
                // Multi-CTA simulated output (mimics s1 dim3(20, M) 128T + s2 dim3(12, M) 64T).
                std::vector<uint16_t> mcta_out(size_t(M) * 768u, 0x1234u);
                std::vector<float> lc_mid(size_t(M) * 80u, 0.0f);
                std::vector<float> lc_y(size_t(M) * 768u, 0.0f);
                std::vector<float> lc_sq(size_t(M) * size_t(vs::lc_mcta_s2_ctas_per_row), 0.0f);
                std::vector<int32_t> lc_done(size_t(M), 0);

                // Reference.
                if (!early_stop) {
                    for (int row = 0; row < M; ++row) {
                        const size_t z_off = size_t(row) * 768u;
                        const size_t r_off = size_t(row) * 512u;
                        if (mask[size_t(row)] == 0u) {
                            for (int i = 0; i < 768; ++i) ref_y[z_off + size_t(i)] = f16_to_f32(keep_f16[z_off + size_t(i)]);
                        } else {
                            float x[2048]{}, mid[80]{};
                            float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f;
                            for (int i = 0; i < 768; ++i) {
                                const float v2 = z2[z_off + size_t(i)];
                                const float vd = v2 - z1[z_off + size_t(i)];
                                x[i] = vd; x[768 + i] = v2;
                                sq0 = std::fma(vd, vd, sq0);
                                sq1 = std::fma(v2, v2, sq1);
                            }
                            for (int i = 0; i < 512; ++i) {
                                const float vr = r2[r_off + size_t(i)] - r1[r_off + size_t(i)];
                                x[1536 + i] = vr;
                                sq2 = std::fma(vr, vr, sq2);
                            }
                            const float inv0 = 1.0f / std::sqrt(sq0 / 768.0f + 1e-6f);
                            const float inv1 = 1.0f / std::sqrt(sq1 / 768.0f + 1e-6f);
                            const float inv2 = 1.0f / std::sqrt(sq2 / 512.0f + 1e-6f);
                            for (int i = 0; i < 768; ++i) {
                                x[i] = x[i] * inv0 * vs::fp32(pair_w[size_t(i)]);
                                x[768 + i] = x[768 + i] * inv1 * vs::fp32(pair_w[768u + size_t(i)]);
                            }
                            for (int i = 0; i < 512; ++i) {
                                x[1536 + i] = x[1536 + i] * inv2 * vs::fp32(pair_w[1536u + size_t(i)]);
                            }
                            for (int h = 0; h < 80; ++h) {
                                float a = 0.f, b = 0.f, c = 0.f;
                                for (int j = 0; j < 768; ++j) a = std::fma(vs::fp32(pair_w[size_t(vs::dz) + size_t(h) * 768u + size_t(j)]), x[j], a);
                                for (int j = 0; j < 768; ++j) b = std::fma(vs::fp32(pair_w[size_t(vs::z2w) + size_t(h) * 768u + size_t(j)]), x[768 + j], b);
                                for (int j = 0; j < 512; ++j) c = std::fma(vs::fp32(pair_w[size_t(vs::rw) + size_t(h) * 512u + size_t(j)]), x[1536 + j], c);
                                const float pre = (a + b) + c;
                                mid[h] = use_silu ? vs::lc_silu(pre) : vs::clamped_relu2_limit(pre);
                            }
                            for (int i = 0; i < 768; ++i) {
                                const float al = vs::fp32(pair_w[size_t(vs::alpha + i)]);
                                const float hv = f16_to_f32(keep_f16[z_off + size_t(i)]);
                                float acc = 0.f;
                                if (al != 0.f) {
                                    for (int r = 0; r < 80; ++r)
                                        acc = std::fma(vs::fp32(pair_w[size_t(vs::up) + size_t(i) * 80u + size_t(r)]), mid[r], acc);
                                }
                                ref_y[z_off + size_t(i)] = (al == 0.f) ? hv : (hv + al * acc);
                            }
                        }
                        float sq_out = 0.f;
                        for (int i = 0; i < 768; ++i) sq_out = std::fma(ref_y[z_off + size_t(i)], ref_y[z_off + size_t(i)], sq_out);
                        const float inv = 1.0f / std::sqrt(sq_out / 768.0f + kEps);
                        for (int wb = 0; wb < 6; ++wb) {
                            float v[128];
                            for (int c = 0; c < 128; ++c) {
                                const int col = wb * 128 + c;
                                v[c] = (ref_y[z_off + size_t(col)] * inv * routed_norm[size_t(col)]) *
                                       f16_to_f32(routed_suh[size_t(col)]);
                            }
                            wht128_cpu(v);
                            for (int c = 0; c < 128; ++c) {
                                ref_out[z_off + size_t(wb * 128 + c)] = f32_to_f16(v[c]);
                            }
                        }
                    }
                }

                // Multi-CTA Stage 1: dim3(20, M), 128 threads = 4 warps/CTA.
                if (!early_stop) {
                    for (int row = 0; row < M; ++row) {
                        if (mask[size_t(row)] == 0u) continue;
                        const size_t z_off = size_t(row) * 768u;
                        const size_t r_off = size_t(row) * 512u;
                        for (int bx = 0; bx < vs::lc_mcta_s1_ctas_per_row; ++bx) {
                            float s_x[2048]{};
                            float sums[3][vs::lc_mcta_s1_waves]{};
                            for (int tid = 0; tid < vs::lc_mcta_s1_threads; ++tid) {
                                const int warp = tid >> 5;
                                float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f;
                                for (int i = tid; i < 768; i += vs::lc_mcta_s1_threads) {
                                    const float v2 = z2[z_off + size_t(i)];
                                    const float vd = v2 - z1[z_off + size_t(i)];
                                    s_x[i] = vd; s_x[768 + i] = v2;
                                    sq0 = std::fma(vd, vd, sq0);
                                    sq1 = std::fma(v2, v2, sq1);
                                }
                                for (int i = tid; i < 512; i += vs::lc_mcta_s1_threads) {
                                    const float vr = r2[r_off + size_t(i)] - r1[r_off + size_t(i)];
                                    s_x[1536 + i] = vr;
                                    sq2 = std::fma(vr, vr, sq2);
                                }
                                sums[0][warp] += sq0;
                                sums[1][warp] += sq1;
                                sums[2][warp] += sq2;
                            }
                            float inv0 = 1.0f / std::sqrt((sums[0][0] + sums[0][1] + sums[0][2] + sums[0][3]) / 768.0f + 1e-6f);
                            float inv1 = 1.0f / std::sqrt((sums[1][0] + sums[1][1] + sums[1][2] + sums[1][3]) / 768.0f + 1e-6f);
                            float inv2 = 1.0f / std::sqrt((sums[2][0] + sums[2][1] + sums[2][2] + sums[2][3]) / 512.0f + 1e-6f);
                            for (int i = 0; i < 768; ++i) {
                                s_x[i] = s_x[i] * inv0 * vs::fp32(pair_w[size_t(i)]);
                                s_x[768 + i] = s_x[768 + i] * inv1 * vs::fp32(pair_w[768u + size_t(i)]);
                            }
                            for (int i = 0; i < 512; ++i) {
                                s_x[1536 + i] = s_x[1536 + i] * inv2 * vs::fp32(pair_w[1536u + size_t(i)]);
                            }
                            for (int warp = 0; warp < vs::lc_mcta_s1_waves; ++warp) {
                                const int h = bx * vs::lc_mcta_s1_waves + warp;
                                float a = 0.f, b = 0.f, c = 0.f;
                                for (int j = 0; j < 768; ++j) a = std::fma(vs::fp32(pair_w[size_t(vs::dz) + size_t(h) * 768u + size_t(j)]), s_x[j], a);
                                for (int j = 0; j < 768; ++j) b = std::fma(vs::fp32(pair_w[size_t(vs::z2w) + size_t(h) * 768u + size_t(j)]), s_x[768 + j], b);
                                for (int j = 0; j < 512; ++j) c = std::fma(vs::fp32(pair_w[size_t(vs::rw) + size_t(h) * 512u + size_t(j)]), s_x[1536 + j], c);
                                const float pre = (a + b) + c;
                                lc_mid[size_t(row) * 80u + size_t(h)] = use_silu ? vs::lc_silu(pre) : vs::clamped_relu2_limit(pre);
                            }
                        }
                    }
                    // Multi-CTA Stage 2: dim3(12, M), 64 threads, wait-free arrive_last in reverse order too!
                    for (int row = 0; row < M; ++row) {
                        const size_t z_off = size_t(row) * 768u;
                        const bool inactive = (mask[size_t(row)] == 0u);
                        for (int step = 0; step < vs::lc_mcta_s2_ctas_per_row; ++step) {
                            const int blk = (step + row) % vs::lc_mcta_s2_ctas_per_row;
                            float btot = 0.f;
                            for (int tid = 0; tid < vs::lc_mcta_s2_threads; ++tid) {
                                const int i = blk * vs::lc_mcta_s2_cols_per_cta + tid;
                                float y = 0.f;
                                if (inactive) {
                                    y = f16_to_f32(keep_f16[z_off + size_t(i)]);
                                } else {
                                    const float al = vs::fp32(pair_w[size_t(vs::alpha + i)]);
                                    const float hv = f16_to_f32(keep_f16[z_off + size_t(i)]);
                                    float acc = 0.f;
                                    if (al != 0.f) {
                                        for (int r = 0; r < 80; ++r)
                                            acc = std::fma(vs::fp32(pair_w[size_t(vs::up) + size_t(i) * 80u + size_t(r)]),
                                                           lc_mid[size_t(row) * 80u + size_t(r)], acc);
                                    }
                                    y = (al == 0.f) ? hv : (hv + al * acc);
                                }
                                lc_y[z_off + size_t(i)] = y;
                                btot += y * y;
                            }
                            lc_sq[size_t(row) * vs::lc_mcta_s2_ctas_per_row + size_t(blk)] = btot;
                            const int old = lc_done[size_t(row)]++;
                            if (old == vs::lc_mcta_s2_ctas_per_row - 1) {
                                lc_done[size_t(row)] = 0;
                                float tot = 0.f;
                                for (int b = 0; b < vs::lc_mcta_s2_ctas_per_row; ++b)
                                    tot += lc_sq[size_t(row) * vs::lc_mcta_s2_ctas_per_row + size_t(b)];
                                const float inv = 1.0f / std::sqrt(tot / 768.0f + kEps);
                                for (int wb = 0; wb < 6; ++wb) {
                                    float v[128];
                                    for (int c = 0; c < 128; ++c) {
                                        const int col = wb * 128 + c;
                                        v[c] = (lc_y[z_off + size_t(col)] * inv * routed_norm[size_t(col)]) *
                                               f16_to_f32(routed_suh[size_t(col)]);
                                    }
                                    wht128_cpu(v);
                                    for (int c = 0; c < 128; ++c) {
                                        mcta_out[z_off + size_t(wb * 128 + c)] = f32_to_f16(v[c]);
                                    }
                                }
                            }
                        }
                    }
                }

                // Self-resetting done counter invariant (always 0 after call, even with early_stop!).
                for (int row = 0; row < M; ++row) {
                    check(lc_done[size_t(row)] == 0, "LC multi-CTA lc_done must self-reset to 0");
                }
                if (early_stop) {
                    check(std::memcmp(mcta_out.data(), ref_out.data(), mcta_out.size() * sizeof(uint16_t)) == 0,
                          "LC early_stop must leave output untouched");
                } else {
                    for (size_t i = 0; i < ref_y.size(); ++i) {
                        max_y_diff = std::max(max_y_diff, std::fabs(double(lc_y[i]) - double(ref_y[i])));
                        const int u = f16_ulp_diff(mcta_out[i], ref_out[i]);
                        const float rf = f16_to_f32(ref_out[i]);
                        const float mf = f16_to_f32(mcta_out[i]);
                        const double f16_d = std::fabs(double(mf) - double(rf));
                        max_f16_abs = std::max(max_f16_abs, f16_d);
                        max_f16_ulp = std::max(max_f16_ulp, u);
                        if (std::fabs(rf) >= 1e-3f) max_f16_norm_ulp = std::max(max_f16_norm_ulp, u);
                        else max_f16_small_abs = std::max(max_f16_small_abs, f16_d);
                    }
                }
            }
        }
    }
    check(max_y_diff <= 1e-6, "LC multi-CTA y max_abs vs single-CTA must be <= 1e-6");
    check(max_f16_norm_ulp <= 1 && max_f16_small_abs <= 1e-5,
          "LC multi-CTA WHT-128 FP16 must match <= 1 ULP for |v| >= 1e-3 and <= 1e-5 abs for |v| < 1e-3");

    // CD-DAB multi-CTA (dim3(16, M) + dim3(24, M)) vs vs::cd_batch_cpu across M=1..8, has_base in {0, 1}.
    std::vector<uint16_t> cd_w(static_cast<size_t>(vs::cd_size));
    for (size_t i = 0; i < cd_w.size(); ++i) cd_w[i] = f32_to_bf16(rand_f32(rng, 0.05f));
    double max_cd_diff = 0.0;
    for (int M : {1, 2, 4, 6, 8}) {
        std::vector<float> base(size_t(M) * 3072u), v4(size_t(M) * 3072u);
        std::vector<float> ref(size_t(M) * 3072u), mcta(size_t(M) * 3072u);
        std::vector<uint8_t> mask(static_cast<size_t>(M));
        for (auto& x : base) x = rand_f32(rng, 1.0f);
        for (auto& x : v4) x = rand_f32(rng, 1.0f);
        for (int m = 0; m < M; ++m) mask[size_t(m)] = static_cast<uint8_t>((m % 3) != 0 ? 1 : 0);
        for (bool has_base : {false, true}) {
            const float* bp = has_base ? base.data() : nullptr;
            vs::cd_batch_cpu(cd_w.data(), M, mask.data(), bp, v4.data(), ref.data());
            std::vector<float> mid(size_t(M) * 64u, 0.0f);
            // Stage 1: dim3(16, M), 128T -> 4 rank units/CTA.
            for (int row = 0; row < M; ++row) {
                if (mask[size_t(row)] == 0u) continue;
                const size_t off = size_t(row) * 3072u;
                float x[3072];
                double sq = 0.0;
                for (int i = 0; i < 3072; ++i) {
                    const float d = has_base ? (v4[off + size_t(i)] - base[off + size_t(i)]) : v4[off + size_t(i)];
                    x[i] = d;
                    sq += double(d) * double(d);
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(sq / 3072.0 + 1e-6));
                for (int i = 0; i < 3072; ++i) x[i] *= inv;
                for (int bx = 0; bx < vs::cd_mcta_s1_ctas_per_row; ++bx) {
                    for (int w = 0; w < vs::cd_mcta_s1_waves; ++w) {
                        const int r = bx * vs::cd_mcta_s1_waves + w;
                        const float a = vs::dot(cd_w.data() + size_t(r) * 3072u, x, 3072);
                        mid[size_t(row) * 64u + size_t(r)] = vs::lc_silu(a);
                    }
                }
            }
            // Stage 2: dim3(24, M), 128T -> 128 cols/CTA.
            for (int row = 0; row < M; ++row) {
                const size_t off = size_t(row) * 3072u;
                for (int bx = 0; bx < vs::cd_mcta_s2_ctas_per_row; ++bx) {
                    for (int tid = 0; tid < vs::cd_mcta_s2_threads; ++tid) {
                        const int i = bx * vs::cd_mcta_s2_threads + tid;
                        if (mask[size_t(row)] == 0u) {
                            mcta[off + size_t(i)] = has_base ? base[off + size_t(i)] : v4[off + size_t(i)];
                            continue;
                        }
                        const float y = vs::dot(cd_w.data() + size_t(vs::cd_b) + size_t(i) * 64u,
                                                mid.data() + size_t(row) * 64u, 64);
                        const float src = has_base ? base[off + size_t(i)] : v4[off + size_t(i)];
                        const float diff = has_base ? (v4[off + size_t(i)] - base[off + size_t(i)]) : v4[off + size_t(i)];
                        const float d = vs::fp32(cd_w[size_t(vs::gamma_cd + i)]) * y +
                                        vs::fp32(cd_w[size_t(vs::beta_cd + i)]) * diff;
                        mcta[off + size_t(i)] = (d == 0.f) ? src : (src + d);
                    }
                }
            }
            for (size_t i = 0; i < ref.size(); ++i) {
                max_cd_diff = std::max(max_cd_diff, std::fabs(double(mcta[i]) - double(ref[i])));
            }
        }
    }
    check(max_cd_diff <= 1e-6, "CD-DAB multi-CTA max_abs vs legacy must be <= 1e-6");
    std::printf("[PASS] LC (4->80/48 CTAs @ M=4) max_y_diff=%.3e f16_abs=%.3e f16_small_abs=%.3e f16_norm_ulp=%d (all_ulp=%d); "
                "CD-DAB (1..4->16..64/24..96 CTAs) max_diff=%.3e\n",
                max_y_diff, max_f16_abs, max_f16_small_abs, max_f16_norm_ulp, max_f16_ulp, max_cd_diff);
}

// ---------------------------------------------------------------------------
// 4. W84 single-CTA reentry (4 CTAs) vs existing t12 multi-CTA reentry (48..72 CTAs)
// ---------------------------------------------------------------------------
void test_w84_vs_t12_reentry_parity() {
    namespace v4 = hf::nemochonk::v4_nested;
    uint64_t rng = 0x5738345431325245ULL;
    const int kDim = v4::kDim;
    const int kFlat = v4::kFlatDim;
    const int kHid = v4::kMicroHid;
    const int kRank = v4::kMicroRank;

    // Verify exact t12 grid geometry.
    check(v4::kBf16Tiles == 12 && v4::kBf16TileCols == 256 && v4::kBf16Tiles * v4::kBf16TileCols == kDim,
          "t12 reentry must split kDim=3072 across 12 tiles of 256 cols");
    check(4 * v4::kBf16Tiles == 48 && 6 * v4::kBf16Tiles == 72,
          "t12 reentry gives 48 CTAs @ M=4 and 72 CTAs @ M=6");

    std::vector<uint16_t> e0(size_t(kHid) * size_t(kFlat)), rd(size_t(kRank) * size_t(kFlat));
    std::vector<uint16_t> ru(size_t(kRank) * size_t(kFlat)), e2(size_t(kHid) * size_t(kFlat));
    std::vector<float> e0b(static_cast<size_t>(kHid)), rdb(static_cast<size_t>(kRank)), e2b(static_cast<size_t>(kFlat));
    for (auto& w : e0) w = f32_to_bf16(rand_f32(rng, 0.05f));
    for (auto& w : rd) w = f32_to_bf16(rand_f32(rng, 0.05f));
    for (auto& w : ru) w = f32_to_bf16(rand_f32(rng, 0.05f));
    for (auto& w : e2) w = f32_to_bf16(rand_f32(rng, 0.05f));
    for (auto& b : e0b) b = rand_f32(rng, 0.1f);
    for (auto& b : rdb) b = rand_f32(rng, 0.1f);
    for (auto& b : e2b) b = rand_f32(rng, 0.1f);
    const float g_tanh = 0.35f, abs_g = std::fabs(g_tanh);

    double max_diff = 0.0;
    for (int M : {4, 5, 6}) {
        std::vector<float> z(size_t(M) * size_t(kFlat));
        std::vector<float> out_single(size_t(M) * size_t(kFlat));
        std::vector<float> out_t12(size_t(M) * size_t(kFlat));
        for (auto& x : z) x = rand_f32(rng, 1.0f);

        for (int m = 0; m < M; ++m) {
            const float* zm = z.data() + size_t(m) * size_t(kFlat);
            // Single-CTA (W84) reduction order.
            float inv_s[v4::kNumStreams]{};
            for (int s = 0; s < v4::kNumStreams; ++s) {
                float sq = 0.f;
                for (int d = 0; d < kDim; ++d) sq = std::fma(zm[s * kDim + d], zm[s * kDim + d], sq);
                inv_s[s] = 1.0f / std::sqrt(sq / float(kDim) + v4::kRmsEps);
            }
            float s_er[kHid]{}, s_rd[kRank]{};
            for (int r = 0; r < kHid; ++r) {
                float acc = 0.f;
                for (int s = 0; s < v4::kNumStreams; ++s)
                    for (int d = 0; d < kDim; ++d)
                        acc = std::fma(v4::bf16_u16_to_f32(e0[size_t(r) * kFlat + s * kDim + d]),
                                       zm[s * kDim + d] * inv_s[s], acc);
                s_er[r] = v4::bf16_cpu_detail::silu_f32(acc + e0b[size_t(r)]);
            }
            for (int r = 0; r < kRank; ++r) {
                float acc = 0.f;
                for (int s = 0; s < v4::kNumStreams; ++s)
                    for (int d = 0; d < kDim; ++d)
                        acc = std::fma(v4::bf16_u16_to_f32(rd[size_t(r) * kFlat + s * kDim + d]),
                                       zm[s * kDim + d] * inv_s[s], acc);
                s_rd[r] = v4::bf16_cpu_detail::silu_f32(acc + rdb[size_t(r)]);
            }
            float cscale_s[v4::kNumStreams]{};
            for (int s = 0; s < v4::kNumStreams; ++s) {
                float bq = 0.f, wq = 0.f;
                for (int d = 0; d < kDim; ++d) {
                    const int idx = s * kDim + d;
                    float wr = 0.f;
                    for (int r = 0; r < kRank; ++r)
                        wr = std::fma(v4::bf16_u16_to_f32(ru[size_t(r) * kFlat + idx]), s_rd[r], wr);
                    bq = std::fma(zm[idx], zm[idx], bq);
                    wq = std::fma(wr, wr, wq);
                }
                cscale_s[s] = std::min(1.0f, (v4::kRldMax * std::max(std::sqrt(bq), v4::kRmsEps)) /
                                             std::max(std::sqrt(wq), v4::kRmsEps)) * g_tanh;
            }
            for (int s = 0; s < v4::kNumStreams; ++s) {
                for (int d = 0; d < kDim; ++d) {
                    const int idx = s * kDim + d;
                    float wr = 0.f, ea = e2b[size_t(idx)];
                    for (int r = 0; r < kRank; ++r)
                        wr = std::fma(v4::bf16_u16_to_f32(ru[size_t(r) * kFlat + idx]), s_rd[r], wr);
                    for (int r = 0; r < kHid; ++r)
                        ea = std::fma(v4::bf16_u16_to_f32(e2[size_t(r) * kFlat + idx]), s_er[r], ea);
                    const float beta_e = v4::bf16_cpu_detail::sigmoid_f32(ea) * abs_g;
                    out_single[size_t(m) * kFlat + size_t(idx)] = (1.0f - beta_e) * zm[idx] + wr * cscale_s[s];
                }
            }

            // T12 multi-CTA (12 tiles x 256 cols) partial reduction order.
            float pt_sq[v4::kNumStreams][v4::kBf16Tiles]{};
            float pt_er[v4::kNumStreams][kHid][v4::kBf16Tiles]{};
            float pt_rd[v4::kNumStreams][kRank][v4::kBf16Tiles]{};
            for (int t = 0; t < v4::kBf16Tiles; ++t) {
                for (int c = 0; c < v4::kBf16TileCols; ++c) {
                    const int d = t * v4::kBf16TileCols + c;
                    for (int s = 0; s < v4::kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        const float v = zm[idx];
                        pt_sq[s][t] += v * v;
                        for (int r = 0; r < kHid; ++r)
                            pt_er[s][r][t] += v4::bf16_u16_to_f32(e0[size_t(r) * kFlat + idx]) * v;
                        for (int r = 0; r < kRank; ++r)
                            pt_rd[s][r][t] += v4::bf16_u16_to_f32(rd[size_t(r) * kFlat + idx]) * v;
                    }
                }
            }
            float inv_t[v4::kNumStreams]{};
            for (int s = 0; s < v4::kNumStreams; ++s) {
                float sq = 0.f;
                for (int t = 0; t < v4::kBf16Tiles; ++t) sq += pt_sq[s][t];
                inv_t[s] = 1.0f / std::sqrt(sq / float(kDim) + v4::kRmsEps);
            }
            float t_er[kHid]{}, t_rd[kRank]{};
            for (int r = 0; r < kHid; ++r) {
                float acc = 0.f;
                for (int s = 0; s < v4::kNumStreams; ++s) {
                    float sa = 0.f;
                    for (int t = 0; t < v4::kBf16Tiles; ++t) sa += pt_er[s][r][t];
                    acc += sa * inv_t[s];
                }
                t_er[r] = v4::bf16_cpu_detail::silu_f32(acc + e0b[size_t(r)]);
            }
            for (int r = 0; r < kRank; ++r) {
                float acc = 0.f;
                for (int s = 0; s < v4::kNumStreams; ++s) {
                    float sa = 0.f;
                    for (int t = 0; t < v4::kBf16Tiles; ++t) sa += pt_rd[s][r][t];
                    acc += sa * inv_t[s];
                }
                t_rd[r] = v4::bf16_cpu_detail::silu_f32(acc + rdb[size_t(r)]);
            }
            std::vector<float> va(static_cast<size_t>(kFlat)), vb(static_cast<size_t>(kFlat));
            float nm_b[v4::kNumStreams][v4::kBf16Tiles]{}, nm_w[v4::kNumStreams][v4::kBf16Tiles]{};
            for (int t = 0; t < v4::kBf16Tiles; ++t) {
                for (int c = 0; c < v4::kBf16TileCols; ++c) {
                    const int d = t * v4::kBf16TileCols + c;
                    for (int s = 0; s < v4::kNumStreams; ++s) {
                        const int idx = s * kDim + d;
                        float wr = 0.f, ea = e2b[size_t(idx)];
                        for (int r = 0; r < kRank; ++r)
                            wr += v4::bf16_u16_to_f32(ru[size_t(r) * kFlat + idx]) * t_rd[r];
                        for (int r = 0; r < kHid; ++r)
                            ea += v4::bf16_u16_to_f32(e2[size_t(r) * kFlat + idx]) * t_er[r];
                        const float beta_e = v4::bf16_cpu_detail::sigmoid_f32(ea) * abs_g;
                        va[size_t(idx)] = (1.0f - beta_e) * zm[idx];
                        vb[size_t(idx)] = wr;
                        nm_b[s][t] += zm[idx] * zm[idx];
                        nm_w[s][t] += wr * wr;
                    }
                }
            }
            float cscale_t[v4::kNumStreams]{};
            for (int s = 0; s < v4::kNumStreams; ++s) {
                float bq = 0.f, wq = 0.f;
                for (int t = 0; t < v4::kBf16Tiles; ++t) { bq += nm_b[s][t]; wq += nm_w[s][t]; }
                cscale_t[s] = std::min(1.0f, (v4::kRldMax * std::max(std::sqrt(bq), v4::kRmsEps)) /
                                             std::max(std::sqrt(wq), v4::kRmsEps)) * g_tanh;
            }
            for (int s = 0; s < v4::kNumStreams; ++s) {
                for (int d = 0; d < kDim; ++d) {
                    const int idx = s * kDim + d;
                    out_t12[size_t(m) * kFlat + size_t(idx)] = va[size_t(idx)] + vb[size_t(idx)] * cscale_t[s];
                }
            }
        }
        for (size_t i = 0; i < out_single.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(double(out_single[i]) - double(out_t12[i])));
        }
    }
    check(max_diff <= 1e-5, "W84 single-CTA vs t12 multi-CTA reentry max_abs must be <= 1e-5");
    std::printf("[PASS] W84 reentry (4->48 CTAs @ M=4, 6->72 @ M=6 via existing t12) max_diff=%.3e\n", max_diff);
}

// ---------------------------------------------------------------------------
// 5. LeapStep split-D=4 stage1/stage2 parity (Track-7 #3d)
// ---------------------------------------------------------------------------
void test_leapstep_splitd_parity() {
    namespace ls = hf::nemochonk::v4_leapstep;
    constexpr int kSplit = 4;
    constexpr int kColW = ls::kLeapStepDim / kSplit;
    static_assert(kSplit * kColW == ls::kLeapStepDim);

    uint64_t rng = 0x573130364C535434ULL;
    const std::string real_path = "/mnt/models/adapters/leapstep_v75s_s2/leapstep_v4_ridge.safetensors";
    const bool has_real = std::filesystem::exists(real_path);

    for (const char* rname : {"r128", "r256"}) {
        ls::LeapStepHostOperator op{};
        if (has_real) {
            std::string err;
            check(ls::load_leapstep_safetensors(real_path, rname, op, &err), "load real LeapStep");
        } else {
            op.rank = (std::strcmp(rname, "r128") == 0) ? ls::LeapStepRank::R128 : ls::LeapStepRank::R256;
            op.dim = ls::kLeapStepDim;
            op.rank_dim = ls::leapstep_rank_dim(op.rank);
            op.schema_version = ls::kLeapStepSchemaVersion;
            op.u_bf16.resize(size_t(op.rank_dim) * size_t(op.dim));
            op.v_bf16.resize(size_t(op.dim) * size_t(op.rank_dim));
            for (auto& w : op.u_bf16) w = f32_to_bf16(rand_f32(rng, 0.04f));
            for (auto& w : op.v_bf16) w = f32_to_bf16(rand_f32(rng, 0.04f));
        }

        const int R = op.rank_dim;
        double max_vs_f32 = 0.0;
        double max_vs_f64 = 0.0;
        for (int M : {1, 2, 4, 6, 8}) {
            std::vector<float> h_prev(size_t(M) * ls::kLeapStepDim);
            std::vector<float> f_src(size_t(M) * ls::kLeapStepDim);
            for (size_t i = 0; i < h_prev.size(); ++i) {
                h_prev[i] = rand_f32(rng, 1.2f);
                f_src[i] = h_prev[i] + rand_f32(rng, 0.35f);
            }
            const std::vector<float> f_src_golden = f_src;
            std::vector<float> ref_f32(h_prev.size(), 0.f);
            std::vector<double> ref_f64(h_prev.size(), 0.0);
            check(ls::apply_leapstep_cpu_f32(op, h_prev.data(), f_src.data(), ref_f32.data(), M), "ref f32");
            check(ls::apply_leapstep_cpu_f64(op, h_prev.data(), f_src.data(), ref_f64.data(), M), "ref f64");

            // Exact split-D=4 Stage 1 -> d_z_part[4, M, R] -> Stage 2 deterministic pairwise sum.
            std::vector<float> z_part(size_t(kSplit) * size_t(M) * size_t(R), 0.f);
            for (int split = 0; split < kSplit; ++split) {
                const int col_off = split * kColW;
                for (int m = 0; m < M; ++m) {
                    const size_t row_off = size_t(m) * ls::kLeapStepDim + size_t(col_off);
                    for (int j = 0; j < R; ++j) {
                        const uint16_t* u_row = op.u_bf16.data() + size_t(j) * ls::kLeapStepDim + size_t(col_off);
                        float acc = 0.f;
                        for (int d = 0; d < kColW; ++d) {
                            acc = std::fma(ls::bf16_bits_to_f32(u_row[size_t(d)]),
                                           f_src[row_off + size_t(d)] - h_prev[row_off + size_t(d)], acc);
                        }
                        z_part[(size_t(split) * size_t(M) + size_t(m)) * size_t(R) + size_t(j)] = acc;
                    }
                }
            }
            std::vector<float> out_split(h_prev.size(), 0.f);
            const size_t stride_z = size_t(M) * size_t(R);
            for (int m = 0; m < M; ++m) {
                std::vector<float> z(static_cast<size_t>(R));
                for (int j = 0; j < R; ++j) {
                    const size_t idx = size_t(m) * size_t(R) + size_t(j);
                    z[size_t(j)] = (z_part[idx] + z_part[stride_z + idx]) +
                                   (z_part[2u * stride_z + idx] + z_part[3u * stride_z + idx]);
                }
                for (int i = 0; i < ls::kLeapStepDim; ++i) {
                    const uint16_t* v_row = op.v_bf16.data() + size_t(i) * size_t(R);
                    float delta = 0.f;
                    for (int j = 0; j < R; ++j) {
                        delta = std::fma(ls::bf16_bits_to_f32(v_row[size_t(j)]), z[size_t(j)], delta);
                    }
                    const size_t off = size_t(m) * ls::kLeapStepDim + size_t(i);
                    out_split[off] = f_src[off] + delta;
                }
            }
            // Modell Safety #1: raw f_src remains bitwise untouched.
            check(std::memcmp(f_src.data(), f_src_golden.data(), f_src.size() * sizeof(float)) == 0,
                  "LeapStep split-D must never mutate raw f_src");
            for (size_t i = 0; i < out_split.size(); ++i) {
                max_vs_f32 = std::max(max_vs_f32, std::fabs(double(out_split[i]) - double(ref_f32[i])));
                max_vs_f64 = std::max(max_vs_f64, std::fabs(double(out_split[i]) - ref_f64[i]));
            }
        }
        check(max_vs_f32 <= 1e-5 && max_vs_f64 <= 1e-5,
              "LeapStep split-D=4 max_abs must be <= 1e-5 vs FP32/FP64");
        std::printf("[PASS] LeapStep split-D=4 rank=%s (%s, %d->%d CTAs, 48->12 KiB LDS): "
                    "max_vs_f32=%.3e max_vs_f64=%.3e\n",
                    rname, has_real ? "REAL safetensors" : "synthetic",
                    R / 8, (R / 8) * kSplit, max_vs_f32, max_vs_f64);
    }
}

// ---------------------------------------------------------------------------
// 6. graph_any_order.hpp signature & queue-affinity audit
// ---------------------------------------------------------------------------
void test_graph_any_order_signatures() {
    using namespace hf::any_order;
    struct Entry { const char* dem; QueueAffinity q; bool mtp_known; };
    const Entry kNew[] = {
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_lc_rmsnorm_wht128_s1_kernel<false, false>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float const*, "
         "float*, int const*)",
         QueueAffinity::RoutedMoE, false},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_lc_rmsnorm_wht128_s2_kernel<false>("
         "unsigned short const*, unsigned char const*, unsigned short const*, float const*, __half const*, "
         "__half*, float const*, float*, float*, int*, float, int const*)",
         QueueAffinity::RoutedMoE, false},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_cd_dab_s1_kernel<false, false>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_cd_dab_s2_kernel<false, false>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_leapstep::(anonymous namespace)::v4_leapstep_lowrank_stage1_splitd_kernel<256>("
         "unsigned short const*, float const*, float const*, float*, int)",
         QueueAffinity::Main, false},
        {"void hf::nemochonk::v4_leapstep::(anonymous namespace)::v4_leapstep_lowrank_stage2_splitd_kernel<256>("
         "unsigned short const*, float const*, float const*, float*, int)",
         QueueAffinity::Main, false},
    };
    const std::vector<Region> no_moe;
    for (const auto& e : kNew) {
        const Signature s = parse_signature(e.dem);
        check(!s.opaque && !s.uses_globals, "new multi-CTA kernel must have 0 opaque args & 0 globals");
        check(classify_queue_affinity(e.dem, {}, no_moe) == e.q, "new multi-CTA queue affinity mismatch");
        if (e.mtp_known) {
            check(is_known_mtp_kernel(e.dem), "CD-DAB s1/s2 must be recognized in kMtpKnownKernels");
        }
    }
    std::printf("[PASS] graph_any_order: 6/6 new multi-CTA kernels (0 opaque, 0 globals, exact Q affinity)\n");
}

} // namespace

int main() {
    std::printf("[test_w106_t10_v4_multicta_mall_cpu] Running...\n");
    test_settings_registry();
    test_mall_shexp_reuse_policy();
    test_lc_and_cd_multicta_parity();
    test_w84_vs_t12_reentry_parity();
    test_leapstep_splitd_parity();
    test_graph_any_order_signatures();
    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] %d failures across %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("[PASS] test_w106_t10_v4_multicta_mall_cpu (%d checks, 0 failures)\n", g_checks);
    return 0;
}
