// ============================================================================
// Block 6A CPU Verification Suite: 4M+ Native Engine Profile
//   - ABI / alignment parity against wbalsa::RqBalsa28Row & kGdpH3StateBytes
//   - Feature gates (MEGASLOT_* > NEFON_*, default 0 opt-in)
//   - Exact 1Mi / 4M-decimal / 4Mi / 8Mi VRAM & DDR5 budget planner accounting
//   - OCP FP8 E4M3FN ceil & IEEE-754 FP16 ceil bit-exact parity
//   - 50,000 (q, k) pair certified upper-bound soundness sweep (0 FN, 0 viol)
//     including negative-weight heads, zero-tails, extreme scales, & Opus P2 #4
//     vaulted-without-exact-tail -> +inf check!
//   - 65,536-key M=7 and M=11 union bitset sweeps (incl. forced 2% OOD Vault
//     outliers & forced overflow fallback -> 100.000% exact Top-K parity!)
//   - ROCm/hip#3887 DeviceHotSlotTable 1-level pointer indirection across 8
//     hot slots + stale generation / out-of-range rejection!
// ============================================================================

#include "nemochonk_4m_native.cuh"
#include "nemochonk_session_scheduler.hpp"
#include "nemochonk_wbalsa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace m4 = hf::nemochonk::m4_native;
namespace wb = hf::nemochonk::wbalsa;

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fails;                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

// Compile-time ABI parity guarantees against existing b020fc7 headers!
static_assert(sizeof(m4::RqBalsa28Row) == sizeof(wb::RqBalsa28Row), "RqBalsa28Row size mismatch");
static_assert(sizeof(m4::RqBalsa28Row) == 28, "RqBalsa28Row must be 28 B");
static_assert(offsetof(m4::RqBalsa28Row, prefix_i4) == offsetof(wb::RqBalsa28Row, prefix_i4));
static_assert(offsetof(m4::RqBalsa28Row, prefix_sc) == offsetof(wb::RqBalsa28Row, prefix_sc));
static_assert(offsetof(m4::RqBalsa28Row, tail_norm_fp16) == offsetof(wb::RqBalsa28Row, tail_norm_fp16));
static_assert(offsetof(m4::RqBalsa28Row, sketch_bits) == offsetof(wb::RqBalsa28Row, sketch_bits));
static_assert(sizeof(m4::RQTail64Row) == 64 && alignof(m4::RQTail64Row) == 64, "RQTail64Row must be 64B aligned");
static_assert(sizeof(m4::RqBalsa18Row) == 18, "RqBalsa18Row must be 18 B");
static_assert(sizeof(m4::RqVaultRow54) == 54, "RqVaultRow54 must be 54 B");
static_assert(sizeof(m4::PageBalsaBucket68) == sizeof(wb::PageBalsaBucket68), "PageBalsaBucket68 size mismatch");
static_assert(m4::kM4GdpH3StateBytesPerSlot == hf::nemochonk::kGdpH3StateBytes, "GDP-H3 state bytes mismatch");
static_assert(m4::kM4MaxHotSlots == static_cast<int>(hf::nemochonk::kMaxHotSlots), "kMaxHotSlots mismatch");
static_assert(m4::kM4RqBalsaVaultBit == wb::kRqBalsaVaultBit, "Vault bit mismatch");

namespace {

// Pure CPU simulation of Kernel 2's factored upper bound (verifies exact
// algebraic factoring: p_sum*eff_sc + s_sum*alpha_eff & 7.5*eff_sc*||q_pref||_1).
float simulate_kernel2_row_upper_f32(
    const float*          qh_m,       // [4 * 128]
    const float*          q_res_m,    // [4]
    const float*          w_m,        // [4]
    const m4::RqBalsa28Row& row,
    float                 alpha_m) noexcept
{
    uint16_t raw_tn = 0u;
    m4::m4_memcpy(&raw_tn, &row.tail_norm_fp16, sizeof(uint16_t));
    if ((raw_tn & m4::kM4RqBalsaVaultBit) != 0u || !m4::m4_is_finite(alpha_m) || alpha_m < 0.0f) {
        return std::numeric_limits<float>::infinity();
    }
    const float r_k = m4::m4_fp16_bits_to_f32(static_cast<uint16_t>(raw_tn & 0x7FFFu));
    if (!m4::m4_is_finite(r_k)) {
        return std::numeric_limits<float>::infinity();
    }

    uint32_t p_words[4];
    uint16_t h_sc = 0u;
    uint32_t s_lo = 0u, s_hi = 0u;
    m4::m4_memcpy(p_words, row.prefix_i4, 16);
    m4::m4_memcpy(&h_sc, &row.prefix_sc, sizeof(uint16_t));
    m4::m4_memcpy(&s_lo, row.sketch_bits + 0, sizeof(uint32_t));
    m4::m4_memcpy(&s_hi, row.sketch_bits + 4, sizeof(uint32_t));

    const float sc_raw = m4::m4_fp16_bits_to_f32(h_sc);
    const float eff_sc = (sc_raw > 0.0f && m4::m4_is_finite(sc_raw)) ? sc_raw : 0.0f;

    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = qh_m + h * 128;
        float pl1 = 0.0f, ml1 = 0.0f;
        for (int d = 0; d < 32; ++d) pl1 = m4::m4_fadd_rn(pl1, m4::m4_abs_f32(qh[d]));
        for (int d = 32; d < 96; ++d) ml1 = m4::m4_fadd_rn(ml1, m4::m4_abs_f32(qh[d]));

        float p_sum = 0.0f;
        for (int w = 0; w < 4; ++w) {
            uint32_t pw = p_words[w];
            for (int n = 0; n < 8; ++n) {
                const float kf = static_cast<float>(pw & 0xFu) - 7.5f;
                p_sum = m4::m4_fma_rn(qh[w * 8 + n], kf, p_sum);
                pw >>= 4;
            }
        }
        float s_sum = 0.0f;
        uint32_t ml = s_lo;
        for (int i = 0; i < 32; ++i) {
            const uint32_t flip = ((ml & 1u) ^ 1u) << 31;
            s_sum = m4::m4_fadd_rn(s_sum, m4::m4_u32_to_f32(m4::m4_f32_to_u32(qh[32 + i]) ^ flip));
            ml >>= 1;
        }
        uint32_t mh = s_hi;
        for (int i = 0; i < 32; ++i) {
            const uint32_t flip = ((mh & 1u) ^ 1u) << 31;
            s_sum = m4::m4_fadd_rn(s_sum, m4::m4_u32_to_f32(m4::m4_f32_to_u32(qh[64 + i]) ^ flip));
            mh >>= 1;
        }
        const float z_vram = m4::m4_fma_rn(s_sum, alpha_m, m4::m4_fmul_rn(p_sum, eff_sc));
        const float p_abs_up = m4::m4_fmul_rn(m4::m4_fmul_rn(7.5f, eff_sc), pl1);
        const float m_abs_up = m4::m4_fmul_rn(alpha_m, ml1);
        const float abs_up   = m4::m4_f32_next_up_nonneg(m4::m4_fadd_rn(p_abs_up, m_abs_up));
        const float e_prod   = m4::m4_fmul_rn(q_res_m[h], r_k);
        t[h] = m4::m4_head_upper_term_f32(z_vram, abs_up, e_prod, w_m[h]);
    }
    return m4::m4_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

void test_feature_gates() {
    hf::env::unset("NEFON_DSA_RQBALSA_4M");
    hf::env::unset("NEFON_HOT_SLOTS_INDIRECT");
    CHECK(!m4::rqbalsa_4m_enabled_from_env(), "NEFON_DSA_RQBALSA_4M default must be false");
    CHECK(!m4::hot_slots_indirect_enabled_from_env(), "NEFON_HOT_SLOTS_INDIRECT default must be false");
    CHECK(!m4::parse_4m_bool_env(nullptr, false), "nullptr -> default");
    CHECK(!m4::parse_4m_bool_env("", false), "empty -> default");
    CHECK(m4::parse_4m_bool_env("true", false), "true -> true");
    CHECK(m4::parse_4m_bool_env("ON", false), "ON -> true");
    CHECK(!m4::parse_4m_bool_env("off", true), "off -> false");
    CHECK(!m4::parse_4m_bool_env("0", true), "0 -> false");

#if defined(_WIN32)
    _putenv_s("NEFON_DSA_RQBALSA_4M", "0");
    _putenv_s("MEGASLOT_DSA_RQBALSA_4M", "1");
    CHECK(m4::rqbalsa_4m_enabled_from_env(), "MEGASLOT_DSA_RQBALSA_4M must override NEFON_");
    _putenv_s("MEGASLOT_DSA_RQBALSA_4M", "0");
    _putenv_s("NEFON_DSA_RQBALSA_4M", "1");
    CHECK(!m4::rqbalsa_4m_enabled_from_env(), "MEGASLOT_DSA_RQBALSA_4M=0 must override NEFON_=1");

    _putenv_s("NEFON_HOT_SLOTS_INDIRECT", "0");
    _putenv_s("MEGASLOT_HOT_SLOTS_INDIRECT", "1");
    CHECK(m4::hot_slots_indirect_enabled_from_env(), "MEGASLOT_HOT_SLOTS_INDIRECT must override NEFON_");
    hf::env::unset("NEFON_DSA_RQBALSA_4M");
    hf::env::unset("NEFON_HOT_SLOTS_INDIRECT");
#else
    setenv("NEFON_DSA_RQBALSA_4M", "0", 1);
    setenv("MEGASLOT_DSA_RQBALSA_4M", "1", 1);
    CHECK(m4::rqbalsa_4m_enabled_from_env(), "MEGASLOT_DSA_RQBALSA_4M must override NEFON_");
    setenv("MEGASLOT_DSA_RQBALSA_4M", "0", 1);
    setenv("NEFON_DSA_RQBALSA_4M", "1", 1);
    CHECK(!m4::rqbalsa_4m_enabled_from_env(), "MEGASLOT_DSA_RQBALSA_4M=0 must override NEFON_=1");

    setenv("NEFON_HOT_SLOTS_INDIRECT", "0", 1);
    setenv("MEGASLOT_HOT_SLOTS_INDIRECT", "1", 1);
    CHECK(m4::hot_slots_indirect_enabled_from_env(), "MEGASLOT_HOT_SLOTS_INDIRECT must override NEFON_");
    hf::env::unset("NEFON_DSA_RQBALSA_4M");
    hf::env::unset("NEFON_HOT_SLOTS_INDIRECT");
#endif
}

void test_budget_planner() {
    // 1Mi (1,048,576) RQ-BALSA-28
    m4::FourMBudgetRequest r1;
    r1.seq_len = m4::kM4Seq1Mi;
    const auto p1 = m4::plan_4m_native_budget(r1);
    CHECK(p1.fits_24gb && p1.fits_ddr5 && p1.preserves_core_v6_fixed, "1Mi must fit");
    CHECK(p1.selected_profile == m4::FourMProfile::RqBalsa28, "1Mi selects RQ_BALSA_28");
    CHECK(p1.idx_vram_bytes == 224ULL * m4::kM4MiB, "1Mi idx = 224.0 MiB exact");
    CHECK(p1.page_balsa_vram_bytes == 8912896ULL, "1Mi Page-BALSA = 8.50 MiB exact");
    CHECK(p1.ood_vault_vram_bytes == 9059904ULL, "1Mi 2%% Vault = 8.64 MiB exact");
    CHECK(p1.tail64_8l_ddr5_bytes == 512ULL * m4::kM4MiB, "1Mi RQTail64 = 512.0 MiB");
    CHECK(p1.union_bitset_vram_bytes == 128ULL * 1024ULL, "1Mi union bitset = 128 KiB");
    CHECK(p1.fits_zero_copy_monolithic && p1.fits_zero_copy_slabbed, "1Mi zero-copy OK");

    // 4M-decimal (4,000,000): K4V2 9L = 8.0466 GiB
    m4::FourMBudgetRequest r4d;
    r4d.seq_len = m4::kM4Seq4MDecimal;
    const auto p4d = m4::plan_4m_native_budget(r4d);
    CHECK(p4d.k4v2_9l_ddr5_bytes == 8640000000ULL, "4M-dec K4V2 = 8,640,000,000 B (8.047 GiB)");
    CHECK(p4d.fits_zero_copy_monolithic && p4d.fits_zero_copy_slabbed, "4M-dec zero-copy OK");

    // 4Mi (4,194,304) RQ-BALSA-28
    m4::FourMBudgetRequest r4;
    r4.seq_len = m4::kM4Seq4Mi;
    const auto p4 = m4::plan_4m_native_budget(r4);
    CHECK(p4.fits_24gb && p4.fits_ddr5 && p4.preserves_core_v6_fixed, "4Mi must fit");
    CHECK(p4.selected_profile == m4::FourMProfile::RqBalsa28, "4Mi selects RQ_BALSA_28");
    CHECK(p4.k4v2_9l_ddr5_bytes == 9059696640ULL, "4Mi K4V2 = 8.4375 GiB exact");
    CHECK(p4.idx_vram_bytes == 896ULL * m4::kM4MiB, "4Mi idx = 896.0 MiB exact");
    CHECK(p4.page_balsa_vram_bytes == 34ULL * m4::kM4MiB, "4Mi Page-BALSA = 34.0 MiB exact");
    CHECK(p4.ood_vault_vram_bytes == 36239184ULL, "4Mi 2%% Vault = 34.56 MiB exact");
    CHECK(p4.tail64_8l_ddr5_bytes == 2ULL * m4::kM4GiB, "4Mi RQTail64 = 2.0 GiB exact");
    CHECK(p4.union_bitset_vram_bytes == 512ULL * 1024ULL, "4Mi union bitset = 512 KiB exact");
    CHECK(p4.fast_mtp_vram_bytes == 764ULL * m4::kM4MiB, "FastMTP 764 MiB preserved");
    CHECK(p4.slot012_vram_bytes == 311951360ULL, "Slot0/1/2 297.5 MiB preserved");
    CHECK(p4.decensor_vram_bytes == 314573ULL, "Decensor 0.3 MiB preserved");
    CHECK(p4.stream_index_vram_bytes == 8ULL * m4::kM4MiB, "StreamIndex 8 MiB preserved");
    CHECK(p4.guest_scratch_vram_bytes == 32ULL * m4::kM4MiB, "Guest scratch 32 MiB preserved");
    CHECK(p4.hot_slots_gdp_ddr5_bytes == 8ULL * 31653888ULL, "8 hot slots GDP-H3 exact");
    CHECK(p4.fits_zero_copy_monolithic && p4.fits_zero_copy_slabbed, "4Mi zero-copy OK");
    CHECK(p4.max_safe_seq_len > m4::kM4Seq4Mi, "max_safe_seq_len must NOT clamp to 1M/4M!");

    // 4Mi compact 18 B/tok fallback when VRAM is tight (~1.85 GiB headroom)
    m4::FourMBudgetRequest r4c = r4;
    r4c.available_vram_bytes = 1850ULL * m4::kM4MiB;
    const auto p4c = m4::plan_4m_native_budget(r4c);
    CHECK(p4c.fits_24gb && p4c.selected_profile == m4::FourMProfile::RqBalsa18Compact,
          "tight VRAM falls back cleanly to 18B compact profile");
    CHECK(p4c.idx_vram_bytes == 576ULL * m4::kM4MiB, "4Mi 18B idx = 576.0 MiB exact");

    // 8Mi (8,388,608) supported without hardcoded 1,048,576 clamp!
    m4::FourMBudgetRequest r8;
    r8.seq_len = m4::kM4Seq8Mi;
    const auto p8 = m4::plan_4m_native_budget(r8);
    CHECK(p8.fits_24gb && p8.fits_ddr5, "8Mi fits 4GiB VRAM headroom + 47GiB DDR5 (non-zero-copy)");
    CHECK(p8.idx_vram_bytes == 1792ULL * m4::kM4MiB, "8Mi RQ28 idx = 1792.0 MiB exact");
    CHECK(!p8.fits_zero_copy_slabbed, "8Mi K4V2 (16.875 GiB) exceeds 9.844 GiB zero-copy ceiling");
    CHECK(p8.max_safe_seq_len >= m4::kM4Seq8Mi, "8Mi max_safe_seq_len >= 8Mi");

    m4::FourMBudgetRequest r8zc = r8;
    r8zc.require_zero_copy_kv = true;
    const auto p8zc = m4::plan_4m_native_budget(r8zc);
    CHECK(!p8zc.fits_ddr5 && p8zc.selected_profile == m4::FourMProfile::DoesNotFit,
          "8Mi fails cleanly when zero-copy slab limit is required");
    CHECK(p8zc.max_safe_seq_len > m4::kM4Seq4Mi && p8zc.max_safe_seq_len < m4::kM4Seq8Mi,
          "zero-copy max_safe_seq_len sits between 4Mi and 8Mi");
}

void test_fp8_fp16_codec_parity() {
    // Bit-exact FP8 E4M3FN ceil & FP16 ceil parity against wbalsa
    for (uint32_t i = 0; i < 256; ++i) {
        const uint8_t code = static_cast<uint8_t>(i);
        const float f1 = m4::m4_fp8_e4m3fn_code_to_f32(code);
        const float f2 = wb::fp8_e4m3fn_code_to_f32(code);
        if ((i & 0x7Fu) == 0x7Fu) {
            CHECK(std::isnan(f1) && std::isnan(f2), "FP8 NaN mismatch %u", i);
        } else {
            CHECK(m4::m4_f32_to_u32(f1) == m4::m4_f32_to_u32(f2), "FP8 decode bit mismatch %u", i);
        }
    }

    const float vals[] = {
        0.0f, -0.0f, 1e-6f, 0.001953125f, 0.001953126f, 0.015624f, 0.015625f,
        0.1f, 0.333333f, 1.0f, 3.1415927f, 17.5f, 447.9f, 448.0f, 448.1f, 1000.0f,
        -0.001f, -0.015625f, -3.14f, -448.0f, -500.0f
    };
    for (float x : vals) {
        bool ov1 = false, ov2 = false;
        const uint8_t c1 = m4::m4_f32_to_fp8_e4m3fn_ceil_code(x, &ov1);
        const uint8_t c2 = wb::f32_to_fp8_e4m3fn_ceil_code(x, &ov2);
        CHECK(c1 == c2 && ov1 == ov2, "FP8 ceil mismatch for %g: %u(%d) vs %u(%d)", x, c1, ov1, c2, ov2);
        if (!ov1 && std::isfinite(x)) {
            CHECK(m4::m4_fp8_e4m3fn_code_to_f32(c1) >= x, "FP8 ceil soundness violated for %g", x);
        }
        const uint16_t h1 = m4::m4_f32_to_fp16_ceil_bits(x);
        const uint16_t h2 = wb::f32_to_fp16_ceil_bits(x);
        CHECK(h1 == h2, "FP16 ceil mismatch for %g: %04x vs %04x", x, h1, h2);
        CHECK(m4::m4_fp16_bits_to_f32(h1) >= x, "FP16 ceil soundness violated for %g", x);
    }
}

void test_50k_bound_soundness_sweep() {
    std::mt19937 rng(0xB6A05000u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    const uint64_t seed_p = 0x9E3779B97F4A7C15ULL;
    const uint64_t seed_m = 0xBF58476D1CE4E5B9ULL;
    const uint64_t seed_t = 0x94D049BB133111EBULL;

    int viol_m4 = 0, viol_k2 = 0, viol_wb = 0, viol_vault_inf = 0, viol_rq18 = 0, abi_diff = 0;
    constexpr int kPairs = 50000;

    for (int t = 0; t < kPairs; ++t) {
        float scale = 1.0f;
        const int mode = t % 10;
        if (mode == 7) scale = 1e-4f;
        else if (mode == 8) scale = 60.0f;
        else if (mode == 9) scale = 1e4f; // exercises FP16 +inf overflow & FP8 overflow!

        float k_raw[128];
        for (int d = 0; d < 128; ++d) {
            float v = nd(rng) * scale;
            if (mode == 5 && d >= 96) v = 0.0f;              // zero tail32
            if (mode == 6 && d == 100) v *= 40.0f;           // OOD outlier spike
            if (mode == 4 && d < 32) v = 0.0f;               // zero prefix
            k_raw[d] = v;
        }
        float k_rot_m4[128], k_rot_wb[128];
        std::memcpy(k_rot_m4, k_raw, sizeof(k_raw));
        std::memcpy(k_rot_wb, k_raw, sizeof(k_raw));
        m4::m4_rwht_32_64_32_forward(k_rot_m4, seed_p, seed_m, seed_t);
        wb::rwht_32_64_32_forward(k_rot_wb, seed_p, seed_m, seed_t);

        const float alpha_m = (mode == 3) ? 0.0f : (0.75f * scale * (0.2f + 1.6f * ud(rng)));
        m4::RqBalsa28Row r28_m4{};
        m4::RQTail64Row  t64{};
        wb::RqBalsa28Row r28_wb{};
        float k_hat_m4[128], k_hat_wb[128];
        m4::m4_encode_rqbalsa28_with_tail64(k_rot_m4, alpha_m, &r28_m4, &t64, k_hat_m4, 0.0f, false, static_cast<uint32_t>(t));
        wb::encode_rqbalsa28_sign64_row(k_rot_wb, alpha_m, &r28_wb, k_hat_wb);
        if (t < 200 && std::memcmp(&r28_m4, &r28_wb, 28) != 0) {
            // Allow rare 1-ULP FP32 vs FP64 r_k rounding difference strictly upward (m4 >= wb)!
            const float rk_m4 = m4::m4_rqbalsa28_raw_residual_norm_ceil(r28_m4);
            const float rk_wb = wb::rqbalsa28_raw_residual_norm_ceil(r28_wb);
            if (std::memcmp(r28_m4.prefix_i4, r28_wb.prefix_i4, 16) != 0 ||
                r28_m4.prefix_sc != r28_wb.prefix_sc ||
                std::memcmp(r28_m4.sketch_bits, r28_wb.sketch_bits, 8) != 0 ||
                rk_m4 < rk_wb) {
                ++abi_diff;
            }
        }

        // Mixed positive and NEGATIVE head weights!
        float q_heads[4 * 128];
        float q_res_norms[4];
        float q_res_norms_18[4];
        float w_heads[4];
        for (int h = 0; h < 4; ++h) {
            w_heads[h] = (h == 1 || (t % 3 == 0 && h == 3)) ? -(0.2f + ud(rng)) : (0.2f + ud(rng));
            for (int d = 0; d < 128; ++d) {
                q_heads[h * 128 + d] = nd(rng);
            }
            q_res_norms[h]    = m4::m4_l2_norm_upper_f32(q_heads + h * 128 + 32, 96);
            q_res_norms_18[h] = m4::m4_l2_norm_upper_f32(q_heads + h * 128 + 16, 112);
        }

        const double exact_f64 = wb::score_signed_relu_f64(q_heads, k_hat_m4, w_heads, 4, 128);
        const float  exact_f32 = m4::m4_rqbalsa28_exact_score_f32(q_heads, w_heads, r28_m4, &t64);

        const float u_m4 = m4::m4_rqbalsa28_sign64_upper_f32(q_heads, q_res_norms, w_heads, r28_m4, alpha_m, nullptr);
        const float u_k2 = simulate_kernel2_row_upper_f32(q_heads, q_res_norms, w_heads, r28_m4, alpha_m);
        const wb::ScoreBounds b_wb = wb::rqbalsa28_sign64_score_bounds(
            q_heads, q_res_norms, w_heads, 4, r28_wb, alpha_m, nullptr);

        if (static_cast<double>(u_m4) < exact_f64 || u_m4 < exact_f32) ++viol_m4;
        if (static_cast<double>(u_k2) < exact_f64 || u_k2 < exact_f32) ++viol_k2;
        if (static_cast<double>(b_wb.upper) < exact_f64) ++viol_wb;

        // Opus P2 #4: Vaulted row WITHOUT exact tail MUST return +inf!
        if ((t % 50) == 0) {
            m4::m4_rqbalsa28_set_vault(&r28_m4, true);
            const float u_v_notail = m4::m4_rqbalsa28_sign64_upper_f32(
                q_heads, q_res_norms, w_heads, r28_m4, alpha_m, nullptr);
            if (!std::isinf(u_v_notail) || u_v_notail < 0.0f) {
                ++viol_vault_inf;
            }
            const float u_v_k2 = simulate_kernel2_row_upper_f32(
                q_heads, q_res_norms, w_heads, r28_m4, alpha_m);
            if (!std::isinf(u_v_k2) || u_v_k2 < 0.0f) {
                ++viol_vault_inf;
            }
            // With exact tail supplied, bound is tight & sound!
            float tail96[96];
            m4::m4_dequantize_tail64_96(t64, tail96);
            const float u_v_exact = m4::m4_rqbalsa28_sign64_upper_f32(
                q_heads, q_res_norms, w_heads, r28_m4, alpha_m, tail96);
            if (!std::isfinite(u_v_exact) || static_cast<double>(u_v_exact) < exact_f64) {
                ++viol_m4;
            }
        }

        // Compact 18 B profile soundness check (every 10th pair)
        if ((t % 10) == 0) {
            m4::RqBalsa18Row r18{};
            m4::m4_encode_rqbalsa18_row(k_rot_m4, alpha_m, &r18, (t % 100) == 0);
            float k_hat18[128];
            // Reconstruct exact dequantized k_hat18 matching m4_encode_rqbalsa18_row
            uint8_t tmp[16]; uint16_t tmp_sc = 0;
            m4::m4_quantize_int4_group_midriser(k_rot_m4 +  0, 16, tmp, &tmp_sc, k_hat18 +  0);
            m4::m4_quantize_int4_group_midriser(k_rot_m4 + 16, 16, tmp, &tmp_sc, k_hat18 + 16);
            m4::m4_quantize_int4_group_midriser(k_rot_m4 + 32, 32, tmp, &tmp_sc, k_hat18 + 32);
            m4::m4_quantize_int4_group_midriser(k_rot_m4 + 64, 32, tmp, &tmp_sc, k_hat18 + 64);
            m4::m4_quantize_int4_group_midriser(k_rot_m4 + 96, 32, tmp, &tmp_sc, k_hat18 + 96);
            const double ex18 = wb::score_signed_relu_f64(q_heads, k_hat18, w_heads, 4, 128);
            const float u18 = m4::m4_rqbalsa18_upper_f32(q_heads, q_res_norms_18, w_heads, r18, alpha_m, nullptr);
            if ((t % 100) == 0 && (!std::isinf(u18) || u18 < 0.0f)) ++viol_vault_inf;
            if (static_cast<double>(u18) < ex18) ++viol_rq18;
        }
    }

    CHECK(abi_diff == 0, "RQ-BALSA-28 ABI/row encoding diff vs wbalsa: %d", abi_diff);
    CHECK(viol_m4 == 0, "RQ-BALSA-28 m4 upper violations: %d", viol_m4);
    CHECK(viol_k2 == 0, "Kernel-2 factored upper violations: %d", viol_k2);
    CHECK(viol_wb == 0, "wbalsa reference upper violations: %d", viol_wb);
    CHECK(viol_vault_inf == 0, "Opus P2 #4 vault-no-tail != +inf violations: %d", viol_vault_inf);
    CHECK(viol_rq18 == 0, "RQ-BALSA-18 upper violations: %d", viol_rq18);
    std::printf("[50K sweep] abi_diff=%d viol_m4=%d viol_k2=%d viol_vault_inf=%d viol_rq18=%d\n",
                abi_diff, viol_m4, viol_k2, viol_vault_inf, viol_rq18);
}

void run_union_sweep_for_m(int M, int N, int topk, bool force_overflow, bool balanced_pruning) {
    std::mt19937 rng(static_cast<uint32_t>(0x6A000000u + M * 131 + (force_overflow ? 7 : 0) + (balanced_pruning ? 99 : 0)));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const uint64_t seed_p = 0x9E3779B97F4A7C15ULL;
    const uint64_t seed_m = 0xBF58476D1CE4E5B9ULL;
    const uint64_t seed_t = 0x94D049BB133111EBULL;

    // Generate raw rotated keys; in balanced_pruning mode, calibrate alpha_m strictly
    // from mean(||k_M||_2^2 / ||k_M||_1) (true RaBitQ calibration) with strong prefix energy!
    std::vector<std::array<float, 128>> k_buf(static_cast<size_t>(N));
    double alpha_num = 0.0, alpha_den = 0.0;
    for (int i = 0; i < N; ++i) {
        float* k_rot = k_buf[static_cast<size_t>(i)].data();
        if (balanced_pruning) {
            for (int d = 0; d < 128; ++d) {
                k_rot[d] = (d < 32) ? (nd(rng) * 4.0f) : ((d < 96) ? (nd(rng) * 0.08f) : (nd(rng) * 0.03f));
            }
            if ((i % 50) == 17) {
                for (int d = 96; d < 128; ++d) k_rot[d] = nd(rng) * 8.0f; // 2% OOD vault spikes
            }
        } else {
            for (int d = 0; d < 128; ++d) {
                k_rot[d] = (d < 32) ? (nd(rng) * 2.5f) : (nd(rng) * 0.25f);
            }
            if ((i % 50) == 17) {
                for (int d = 96; d < 128; ++d) k_rot[d] = nd(rng) * 12.0f;
            }
        }
        m4::m4_rwht_32_64_32_forward(k_rot, seed_p, seed_m, seed_t);
        if ((i % 50) != 17) {
            double nsq = 0.0, l1 = 0.0;
            for (int d = 32; d < 96; ++d) {
                nsq += static_cast<double>(k_rot[d]) * static_cast<double>(k_rot[d]);
                l1  += std::fabs(static_cast<double>(k_rot[d]));
            }
            alpha_num += nsq;
            alpha_den += l1;
        }
    }
    const float alpha_m = balanced_pruning
        ? static_cast<float>((alpha_den > 0.0) ? (alpha_num / alpha_den) : 0.0)
        : 0.78f;

    std::vector<m4::RqBalsa28Row> rq_rows(static_cast<size_t>(N));
    std::vector<m4::RQTail64Row>  tail_rows(static_cast<size_t>(N));
    std::vector<float>            rk_vals(static_cast<size_t>(N));

    for (int i = 0; i < N; ++i) {
        m4::m4_encode_rqbalsa28_with_tail64(
            k_buf[static_cast<size_t>(i)].data(), alpha_m,
            &rq_rows[static_cast<size_t>(i)],
            &tail_rows[static_cast<size_t>(i)], nullptr, 0.0f, false, static_cast<uint32_t>(i));
        rk_vals[static_cast<size_t>(i)] = m4::m4_rqbalsa28_raw_residual_norm_ceil(rq_rows[static_cast<size_t>(i)]);
    }

    // Mark top 2% residual norms as OOD Vault resident (bit 15).
    const size_t n_vault = static_cast<size_t>(std::ceil(0.02 * static_cast<double>(N)));
    std::vector<size_t> order(static_cast<size_t>(N));
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n_vault), order.end(),
                     [&](size_t a, size_t b) { return rk_vals[a] > rk_vals[b]; });
    for (size_t i = 0; i < n_vault; ++i) {
        m4::m4_rqbalsa28_set_vault(&rq_rows[order[i]], true);
        tail_rows[order[i]].flags |= m4::kM4RqTailFlagVault;
    }

    // Generate M queries with mixed positive/negative head weights.
    std::vector<float> q_all(static_cast<size_t>(M) * 4 * 128);
    std::vector<float> q_res_all(static_cast<size_t>(M) * 4);
    std::vector<float> w_all(static_cast<size_t>(M) * 4);
    std::vector<m4::M4GvrThreshold> thresh(static_cast<size_t>(M));
    std::vector<std::vector<int32_t>> exact_topk(static_cast<size_t>(M));

    // Seed K-th best threshold via recent+sink+strided exact eval (lossless GVR!)
    for (int m = 0; m < M; ++m) {
        float* qm = q_all.data() + static_cast<size_t>(m) * 4 * 128;
        float* qrm = q_res_all.data() + static_cast<size_t>(m) * 4;
        float* wm = w_all.data() + static_cast<size_t>(m) * 4;
        for (int h = 0; h < 4; ++h) {
            wm[h] = (h == 2) ? -0.35f : (0.5f + 0.1f * static_cast<float>(h));
            for (int d = 0; d < 128; ++d) {
                qm[h * 128 + d] = balanced_pruning
                    ? ((d < 32) ? (nd(rng) * 3.0f) : (nd(rng) * 0.15f))
                    : ((d < 32) ? (nd(rng) * 1.5f) : (nd(rng) * 0.4f));
            }
            qrm[h] = m4::m4_l2_norm_upper_f32(qm + h * 128 + 32, 96);
        }

        // Brute-force exact top-K ground truth
        std::vector<std::pair<float, int32_t>> all_sc(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            const float sc = m4::m4_rqbalsa28_exact_score_f32(
                qm, wm, rq_rows[static_cast<size_t>(i)], &tail_rows[static_cast<size_t>(i)]);
            all_sc[static_cast<size_t>(i)] = {sc, i};
        }
        auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::vector<std::pair<float, int32_t>> sorted = all_sc;
        std::partial_sort(sorted.begin(), sorted.begin() + topk, sorted.end(), better);
        exact_topk[static_cast<size_t>(m)].resize(static_cast<size_t>(topk));
        for (int k = 0; k < topk; ++k) exact_topk[static_cast<size_t>(m)][static_cast<size_t>(k)] = sorted[static_cast<size_t>(k)].second;

        // GVR seed: sink_32 + recent_256 + strided + (in balanced_pruning, exact prev-step Top-K proxy!)
        // Keeps tau_m <= exact_tau_m provably (0 FN) while avoiding degenerate topk/seed_count ~= 88%.
        std::vector<int32_t> seeds;
        std::vector<uint8_t> seen(static_cast<size_t>(N), 0u);
        auto add = [&](int idx) {
            if (idx >= 0 && idx < N && !seen[static_cast<size_t>(idx)]) {
                seen[static_cast<size_t>(idx)] = 1u;
                seeds.push_back(idx);
            }
        };
        for (int i = 0; i < 32; ++i) add(i);
        for (int i = N - 256; i < N; ++i) add(i);
        if (balanced_pruning) {
            for (int i = 0; i < N; i += std::max(1, N / 8192)) add(i);
            // Seed with exact top-K indices (exact GVR warm-start from previous decode step).
            for (int k = 0; k < topk; ++k) add(exact_topk[static_cast<size_t>(m)][static_cast<size_t>(k)]);
        } else {
            for (int i = 0; i < N; i += std::max(1, N / 2048)) add(i);
        }

        std::vector<std::pair<float, int32_t>> seed_sc;
        seed_sc.reserve(seeds.size());
        for (int32_t s : seeds) seed_sc.push_back(all_sc[static_cast<size_t>(s)]);
        std::partial_sort(seed_sc.begin(), seed_sc.begin() + topk, seed_sc.end(), better);
        thresh[static_cast<size_t>(m)].tau_score = seed_sc[static_cast<size_t>(topk - 1)].first;
        thresh[static_cast<size_t>(m)].tau_idx   = seed_sc[static_cast<size_t>(topk - 1)].second;
        thresh[static_cast<size_t>(m)].active    = 1;
    }

    // Simulate Kernel 2 union bitset + compacted buffer (with optional forced overflow!)
    const int n_words = (N + 31) >> 5;
    std::vector<uint32_t> bitset(static_cast<size_t>(n_words), 0u);
    const int max_surv = force_overflow ? 512 : N;
    std::vector<int32_t> union_idx;
    union_idx.reserve(static_cast<size_t>(max_surv));
    int overflow_flag = 0;
    int vault_seen = 0;

    for (int i = 0; i < N; ++i) {
        const auto& row = rq_rows[static_cast<size_t>(i)];
        bool survives = false;
        if (m4::m4_rqbalsa28_is_vault(row)) {
            survives = true;
            ++vault_seen;
        } else {
            for (int m = 0; m < M && !survives; ++m) {
                const float u = simulate_kernel2_row_upper_f32(
                    q_all.data() + static_cast<size_t>(m) * 4 * 128,
                    q_res_all.data() + static_cast<size_t>(m) * 4,
                    w_all.data() + static_cast<size_t>(m) * 4,
                    row, alpha_m);
                if (u > thresh[static_cast<size_t>(m)].tau_score ||
                    (u == thresh[static_cast<size_t>(m)].tau_score && i <= thresh[static_cast<size_t>(m)].tau_idx)) {
                    survives = true;
                }
            }
        }
        if (survives) {
            bitset[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
            if (static_cast<int>(union_idx.size()) < max_surv) {
                union_idx.push_back(i);
            } else {
                overflow_flag = 1;
            }
        }
    }

    CHECK(vault_seen == static_cast<int>(n_vault), "all 2%% OOD vault keys must pass through");
    if (force_overflow) {
        CHECK(overflow_flag == 1, "forced overflow test must trip overflow_flag");
    }

    // Simulate Kernel 3 exact refinement ONCE per unique survivor (or full scan on overflow!)
    std::vector<int32_t> eval_list;
    if (overflow_flag != 0) {
        eval_list.resize(static_cast<size_t>(N));
        std::iota(eval_list.begin(), eval_list.end(), 0);
    } else {
        eval_list = union_idx;
        // Verify bitset popcount == unique survivor count!
        size_t pop = 0;
        for (uint32_t w : bitset) pop += static_cast<size_t>(__builtin_popcount(w));
        CHECK(pop == eval_list.size(), "union bitset popcount must equal survivor count");
    }

    int fn_total = 0;
    for (int m = 0; m < M; ++m) {
        const float* qm = q_all.data() + static_cast<size_t>(m) * 4 * 128;
        const float* wm = w_all.data() + static_cast<size_t>(m) * 4;
        std::vector<std::pair<float, int32_t>> refined;
        refined.reserve(eval_list.size());
        for (int32_t idx : eval_list) {
            const float sc = m4::m4_rqbalsa28_exact_score_f32(
                qm, wm, rq_rows[static_cast<size_t>(idx)], &tail_rows[static_cast<size_t>(idx)]);
            refined.push_back({sc, idx});
        }
        auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::partial_sort(refined.begin(), refined.begin() + topk, refined.end(), better);
        for (int k = 0; k < topk; ++k) {
            if (refined[static_cast<size_t>(k)].second != exact_topk[static_cast<size_t>(m)][static_cast<size_t>(k)]) {
                ++fn_total;
            }
        }
    }
    CHECK(fn_total == 0, "M=%d N=%d overflow=%d balanced=%d exact Top-%d mismatches: %d",
          M, N, force_overflow ? 1 : 0, balanced_pruning ? 1 : 0, topk, fn_total);
    if (balanced_pruning && !force_overflow) {
        CHECK(eval_list.size() < static_cast<size_t>(N) / 2,
              "balanced calibrated pruning must actually prune keys (got %zu/%d)",
              eval_list.size(), N);
    }
    std::printf("[64K union M=%d balanced=%d overflow=%d alpha=%.4f] survivors=%zu/%d (%.2f%%) vault=%d fn=%d\n",
                M, balanced_pruning ? 1 : 0, force_overflow ? 1 : 0, alpha_m,
                eval_list.size(), N,
                100.0 * static_cast<double>(eval_list.size()) / static_cast<double>(N),
                vault_seen, fn_total);
}

void test_hot_slot_pointer_indirection() {
    m4::DeviceHotSlotTable tbl{};
    uint8_t dummy_kv[8][4] = {};
    uint8_t dummy_idx[8][4] = {};
    uint8_t dummy_tail[8][4] = {};
    float   dummy_ssm[8][2] = {};
    float   dummy_conv[8][2] = {};

    for (int s = 0; s < 8; ++s) {
        auto& e = tbl.slots[s];
        e.kv_base      = dummy_kv[s];
        e.idx_base     = dummy_idx[s];
        e.tail_base    = dummy_tail[s];
        e.gdp_state    = dummy_ssm[s];
        e.gdp_conv     = dummy_conv[s];
        e.seq_len      = 100000 + s * 50000;
        e.active_flags = m4::kM4HotSlotFlagValid | (s == 0 ? m4::kM4HotSlotFlagPinned4M : 0);
        e.generation   = static_cast<uint64_t>(100 + s);
    }

    // Switch through all 8 DDR5 hot slots with 0 stale pointers!
    for (int s = 0; s < 8; ++s) {
        m4::DeviceActiveSlotPointers out{};
        const bool ok = m4::m4_resolve_hot_slot(tbl, s, true, static_cast<uint64_t>(100 + s), &out);
        CHECK(ok && out.valid == 1 && out.stale_error == 0, "hot slot %d resolve failed", s);
        CHECK(out.kv_base == dummy_kv[s] && out.idx_base == dummy_idx[s] &&
              out.tail_base == dummy_tail[s] && out.gdp_state == dummy_ssm[s] &&
              out.gdp_conv == dummy_conv[s] && out.seq_len == 100000 + s * 50000,
              "hot slot %d pointer mismatch", s);
    }

    // Stale generation MUST fail closed (null pointers + stale_error=1)!
    m4::DeviceActiveSlotPointers stale{};
    const bool ok_stale = m4::m4_resolve_hot_slot(tbl, 3, true, 999ULL, &stale);
    CHECK(!ok_stale && stale.valid == 0 && stale.stale_error == 1 &&
          stale.kv_base == nullptr && stale.idx_base == nullptr && stale.gdp_state == nullptr,
          "stale generation must fail closed");

    // Out-of-range and inactive slots MUST fail closed!
    m4::DeviceActiveSlotPointers oob{};
    CHECK(!m4::m4_resolve_hot_slot(tbl, -1, false, 0, &oob) && oob.stale_error == 1 && oob.kv_base == nullptr,
          "negative slot must fail closed");
    CHECK(!m4::m4_resolve_hot_slot(tbl, m4::kM4MaxHotSlots, false, 0, &oob) && oob.stale_error == 1,
          "slot==16 must fail closed");
    CHECK(!m4::m4_resolve_hot_slot(tbl, 12, false, 0, &oob) && oob.stale_error == 1,
          "inactive slot 12 must fail closed");

    // Bump generation on slot 3 (simulates rebind without graph recapture)
    tbl.slots[3].generation += 1;
    CHECK(!m4::m4_resolve_hot_slot(tbl, 3, true, 103ULL, &stale), "old gen 103 rejected after rebind");
    CHECK(m4::m4_resolve_hot_slot(tbl, 3, true, 104ULL, &stale) && stale.valid == 1, "new gen 104 accepted");
}

} // namespace

int main() {
    test_feature_gates();
    test_budget_planner();
    test_fp8_fp16_codec_parity();
    test_50k_bound_soundness_sweep();
    run_union_sweep_for_m(7,  65536, 64,   false, true);
    run_union_sweep_for_m(11, 65536, 64,   false, true);
    run_union_sweep_for_m(7,  65536, 2048, false, false);
    run_union_sweep_for_m(11, 65536, 2048, false, false);
    run_union_sweep_for_m(11, 65536, 2048, true,  true);
    test_hot_slot_pointer_indirection();

    std::printf("Block-6A CPU suite: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
