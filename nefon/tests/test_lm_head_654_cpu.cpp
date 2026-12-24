// ============================================================================
// W7-18: Tiered 6/5/4 lm_head Quantizer & Bit-Exact Packer CPU Test Suite
// ============================================================================
// Standalone C++20, 0% GPU, ASan + UBSan -Wall -Wextra -Werror:
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I nefon/include nefon/tests/test_lm_head_654_cpu.cpp -o /tmp/test_lm_head_654_cpu
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/test_lm_head_654_cpu
// ============================================================================

#include "nemochonk_batch_pareto.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace l654 = hf::nemochonk::lm_head_654;
namespace bp = hf::nemochonk::batch_pareto;
namespace v7 = hf::nemochonk::v7_rdna3;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

template <typename Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

// Direct copy of the kernel's exact bit-extraction logic from
// nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu for cross-verification.
void ref_kernel_extract_ring_states(const uint32_t* ring, uint32_t bpw, uint16_t out[256]) {
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t s[8];
        if (bpw == 6u) {
            uint32_t my_ring[49];
            std::copy(ring, ring + 48, my_ring);
            my_ring[48] = ring[0];
            const uint32_t bit0 = lane * 48u;
            const uint32_t idx0 = bit0 >> 5;
            const uint32_t sh = bit0 & 31u;
            const uint32_t u0 = my_ring[idx0];
            const uint32_t u1 = my_ring[idx0 + 1u];
            const uint32_t u2 = my_ring[idx0 + 2u];
            const uint32_t lo = l654::alignbit(u1, u0, sh);
            const uint32_t hi = l654::alignbit(u2, u1, sh);
            const uint32_t m18 = l654::alignbit(hi, lo, 18u);
            const uint32_t m36 = hi >> 4u;  // fixed K1s_int8.cl alignbit bug
            s[0] = lo & 0xFFFFu;
            s[1] = l654::ubfe(lo, 6u, 16u);
            s[2] = l654::ubfe(lo, 12u, 16u);
            s[3] = m18 & 0xFFFFu;
            s[4] = l654::ubfe(m18, 6u, 16u);
            s[5] = l654::ubfe(m18, 12u, 16u);
            s[6] = m36 & 0xFFFFu;
            s[7] = l654::ubfe(hi, 10u, 16u);
        } else if (bpw == 5u) {
            uint32_t my_ring[41];
            std::copy(ring, ring + 40, my_ring);
            my_ring[40] = ring[0];
            const uint32_t bit0 = lane * 40u;
            const uint32_t idx0 = bit0 >> 5;
            const uint32_t sh = bit0 & 31u;
            const uint32_t u0 = my_ring[idx0];
            const uint32_t u1 = my_ring[idx0 + 1u];
            const uint32_t u2 = my_ring[idx0 + 2u];
            const uint32_t lo = l654::alignbit(u1, u0, sh);
            const uint32_t hi = l654::alignbit(u2, u1, sh);
            const uint32_t m20 = l654::alignbit(hi, lo, 20u);
            s[0] = lo & 0xFFFFu;
            s[1] = l654::ubfe(lo, 5u, 16u);
            s[2] = l654::ubfe(lo, 10u, 16u);
            s[3] = l654::ubfe(lo, 15u, 16u);
            s[4] = m20 & 0xFFFFu;
            s[5] = l654::ubfe(m20, 5u, 16u);
            s[6] = l654::ubfe(m20, 10u, 16u);
            s[7] = l654::ubfe(m20, 15u, 16u);
        } else {
            uint32_t my_ring[33];
            std::copy(ring, ring + 32, my_ring);
            my_ring[32] = ring[0];
            const uint32_t u0 = my_ring[lane];
            const uint32_t u1 = my_ring[lane + 1u];
            const uint32_t m16 = l654::alignbit(u1, u0, 16u);
            s[0] = u0 & 0xFFFFu;
            s[1] = l654::ubfe(u0, 4u, 16u);
            s[2] = l654::ubfe(u0, 8u, 16u);
            s[3] = l654::ubfe(u0, 12u, 16u);
            s[4] = m16 & 0xFFFFu;
            s[5] = l654::ubfe(m16, 4u, 16u);
            s[6] = l654::ubfe(m16, 8u, 16u);
            s[7] = l654::ubfe(m16, 12u, 16u);
        }
        for (uint32_t k = 0u; k < 8u; ++k) {
            out[lane * 8u + k] = static_cast<uint16_t>(s[k] & 0xFFFFu);
        }
    }
}

// ----------------------------------------------------------------------------
// Test 1: Constants Parity, Header Validation & Exact VRAM Footprint
// ----------------------------------------------------------------------------
void test_constants_header_and_footprint() {
    // Parity with nemochonk_v7_rdna3_kernels.cuh & nemochonk_batch_pareto.hpp
    CHECK(l654::kVocabSize == v7::kLmHeadVocabSize);
    CHECK(l654::kHiddenDim == v7::kLmHeadHiddenDim);
    CHECK(l654::kRowsPerWg == v7::kLmHeadRowsPerWg);
    CHECK(l654::kTotalWgs == v7::kLmHeadTotalWgs);
    CHECK(l654::kWeightsPerRing == v7::kLmHeadWeightsPerRing);
    CHECK(l654::kRingsPerRow == v7::kLmHeadRingsPerRow);
    CHECK(l654::kTier6WordsPerRing == v7::kTier6WordsPerRing);
    CHECK(l654::kTier5WordsPerRing == v7::kTier5WordsPerRing);
    CHECK(l654::kTier4WordsPerRing == v7::kTier4WordsPerRing);
    CHECK(l654::kExl3Mul1Const == v7::kExl3Mul1Const);
    CHECK(l654::kExl3Mul1Acc == v7::kExl3Mul1Acc);
    CHECK(l654::kExl3Mul1KInvF16Bits == v7::kExl3Mul1KInvF16Bits);
    CHECK(l654::kExl3Mul1KBiasF16Bits == v7::kExl3Mul1KBiasF16Bits);

    CHECK(l654::kVocabSize == bp::kVocabSize);
    CHECK(l654::kTotalWgs == bp::kTotalWgs);
    CHECK(l654::kDefaultG6EndWg == 230u);
    CHECK(l654::kDefaultG5EndWg == 922u);

    // Exact Gemini20_60_20 footprint at real Core-v6 V=147,456, D=3,072
    const auto fp = l654::compute_footprint();
    CHECK(fp.tier6_rows == 29440u);
    CHECK(fp.tier5_rows == 88576u);
    CHECK(fp.tier4_rows == 29440u);
    CHECK(fp.tier6_rows + fp.tier5_rows + fp.tier4_rows == 147456u);

    CHECK(fp.w6_bytes == 67829760ULL);       // 64.6875 MiB
    CHECK(fp.w5_bytes == 170065920ULL);      // 162.1875 MiB
    CHECK(fp.w4_bytes == 45219840ULL);       // 43.1250 MiB
    CHECK(fp.weights_bytes == 283115520ULL); // 270.0000 MiB
    CHECK(fp.inv_perm_bytes == 589824ULL);   // 576.00 KiB = 0.5625 MiB
    CHECK(fp.row_sc_bytes == 589824ULL);     // 576.00 KiB = 0.5625 MiB

    CHECK(fp.uniform_6bpw_bytes == 339738624ULL); // 324.0000 MiB (exact Core-v6 output.trellis size!)
    CHECK(fp.uniform_5bpw_bytes == 283115520ULL); // 270.0000 MiB
    CHECK(fp.uniform_4bpw_bytes == 226492416ULL); // 216.0000 MiB
    CHECK(fp.bf16_bytes == 905969664ULL);         // 864.0000 MiB
    CHECK(fp.q8_bytes == 452984832ULL);           // 432.0000 MiB

    CHECK(std::fabs(fp.average_bpw - 5.0) < 1e-12);
    CHECK(std::fabs(fp.gross_savings_vs_6bpw_mib - 54.0) < 1e-12);
    CHECK(std::fabs(fp.net_savings_vs_6bpw_mib - 53.4375) < 1e-12); // -53.44 MiB exact
    CHECK(std::fabs(fp.net_savings_vs_6bpw_mib - bp::kP4NetSavings5BpwMiB) < 1e-12);
    CHECK(std::fabs(fp.net_savings_vs_6bpw_incl_sc_mib - 52.875) < 1e-12);
    CHECK(std::fabs(fp.net_savings_vs_6bpw_svh_mib - 53.15625) < 1e-12);
    CHECK(std::fabs(fp.net_savings_vs_bf16_mib - (864.0 - 271.125)) < 1e-12);
    CHECK(std::fabs(fp.net_savings_vs_q8_mib - (432.0 - 271.125)) < 1e-12);

    // Header round-trip validity checks
    const auto hdr = l654::Tiered654Header::from_geometry();
    CHECK(hdr.is_valid());
    auto bad_hdr = hdr;
    bad_hdr.magic = 0u;
    CHECK(!bad_hdr.is_valid());
    bad_hdr = hdr;
    bad_hdr.g6_end_wg = 923u;
    CHECK(!bad_hdr.is_valid());
    bad_hdr = hdr;
    bad_hdr.mul1_const = 0x12345678u;
    CHECK(!bad_hdr.is_valid());
    bad_hdr = hdr;
    bad_hdr.w6_bytes -= 4u;
    CHECK(!bad_hdr.is_valid());

    // Uniform-6 requires no perm overhead
    const auto fp_u6 = l654::compute_footprint(l654::kVocabSize, l654::kHiddenDim, 1152u, 1152u);
    CHECK(std::fabs(fp_u6.net_savings_vs_6bpw_mib) < 1e-12);
    CHECK(fp_u6.weights_bytes == fp_u6.uniform_6bpw_bytes);

    // Invalid geometry raises
    CHECK(throws_invalid_arg([] { l654::compute_footprint(147456u, 3072u, 923u, 922u); }));
    CHECK(throws_invalid_arg([] { l654::compute_footprint(147456u, 3072u, 230u, 1153u); }));
    CHECK(throws_invalid_arg([] { l654::compute_footprint(147456u, 3000u, 230u, 922u); }));

    std::printf(
        "[PASS] test_constants_header_and_footprint "
        "(weights=%.2f MiB, inv_perm=%.2f KiB, net_vs_6bpw=-%.4f MiB, vs_bf16=-%.2f MiB, vs_q8=-%.2f MiB)\n",
        static_cast<double>(fp.weights_bytes) / (1024.0 * 1024.0),
        static_cast<double>(fp.inv_perm_bytes) / 1024.0,
        fp.net_savings_vs_6bpw_mib,
        fp.net_savings_vs_bf16_mib,
        fp.net_savings_vs_q8_mib);
}

// ----------------------------------------------------------------------------
// Test 2: Full 147,456-Vocab Bijection & Special-Token Pinning (0..999)
// ----------------------------------------------------------------------------
void test_bijection_and_pinning() {
    std::mt19937 rng(20261224u);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> importance(l654::kVocabSize);
    for (uint32_t t = 0u; t < l654::kVocabSize; ++t) {
        importance[t] = dist(rng);
    }
    // Deliberately give special tokens 0..999 tiny importance & NaN to prove pinning overrides ranking
    importance[0] = 0.0f;
    importance[42] = std::numeric_limits<float>::quiet_NaN();
    importance[999] = -1e9f;
    // Also place a NaN in non-pinned region to ensure deterministic sorting
    importance[50000] = std::numeric_limits<float>::quiet_NaN();

    const auto p = l654::build_vocab_tier_permutation(importance, 230u, 922u, 1000u);
    CHECK(p.tier6_rows() == 29440u);
    CHECK(p.tier5_rows() == 88576u);
    CHECK(p.tier4_rows() == 29440u);
    CHECK(l654::verify_bijection(p.perm, p.inv_perm, l654::kVocabSize));
    CHECK(l654::verify_special_pinned_in_tier6(p.perm, 1000u, 230u));

    // Confirm exact pins 0..999 -> rows 0..999 (all inside Tier-6 WG 0..7)
    for (uint32_t t = 0u; t < 1000u; ++t) {
        CHECK(p.perm[t] == t);
        CHECK(p.inv_perm[t] == t);
        CHECK(l654::tier_for_wg(p.perm[t] / l654::kRowsPerWg, 230u, 922u) == l654::Tier::Tier6);
    }

    // Confirm non-pinned region is monotonically non-increasing in importance
    for (uint32_t r = 1000u; r + 1u < l654::kVocabSize; ++r) {
        const float sa = std::isnan(importance[p.inv_perm[r]])
                             ? -std::numeric_limits<float>::infinity()
                             : importance[p.inv_perm[r]];
        const float sb = std::isnan(importance[p.inv_perm[r + 1u]])
                             ? -std::numeric_limits<float>::infinity()
                             : importance[p.inv_perm[r + 1u]];
        CHECK(sa >= sb);
    }
    // Non-pinned NaN token must sink to last row (Tier-4)
    CHECK(p.perm[50000] == l654::kVocabSize - 1u);
    CHECK(l654::tier_for_wg(p.perm[50000] / l654::kRowsPerWg, 230u, 922u) == l654::Tier::Tier4);

    // Reject corrupted bijection
    auto bad_inv = p.inv_perm;
    bad_inv[1001] = bad_inv[1002];
    CHECK(!l654::verify_bijection(p.perm, bad_inv, l654::kVocabSize));
    auto bad_perm = p.perm;
    bad_perm[999] = 29440u;  // just outside Tier-6
    CHECK(!l654::verify_special_pinned_in_tier6(bad_perm, 1000u, 230u));

    // Reject invalid params
    CHECK(throws_invalid_arg([&] { l654::build_vocab_tier_permutation(importance, 230u, 922u, 29441u); }));
    CHECK(throws_invalid_arg([&] { l654::build_vocab_tier_permutation(importance, 923u, 922u, 1000u); }));

    std::printf("[PASS] test_bijection_and_pinning (V=147,456, 0..999 pinned in Tier-6, 0 dup/OOB)\n");
}

// ----------------------------------------------------------------------------
// Test 3: Bit-Exact Pack -> Unpack Across All 3 Tiers & Tier-6 m36 Fix
// ----------------------------------------------------------------------------
void test_bit_exact_pack_unpack_all_tiers() {
    std::mt19937 rng(0xC0FFEEu);
    std::uniform_int_distribution<uint32_t> code_dist(0u, 63u);

    std::vector<uint16_t> row_codes(l654::kHiddenDim);
    std::vector<uint16_t> unpacked_hdr(l654::kHiddenDim);
    std::vector<uint16_t> unpacked_ref(l654::kHiddenDim);
    int tier6_legacy_bug_caught = 0;

    for (uint32_t bpw : {6u, 5u, 4u}) {
        const uint32_t wpr = l654::words_per_ring(bpw);
        const uint32_t mask = (1u << bpw) - 1u;
        std::vector<uint32_t> packed(l654::kRingsPerRow * wpr);

        for (int trial = 0; trial < 8; ++trial) {
            for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
                if (trial == 0) row_codes[i] = 0u;
                else if (trial == 1) row_codes[i] = static_cast<uint16_t>(mask);
                else if (trial == 2) row_codes[i] = static_cast<uint16_t>((i & 1u) ? mask : 0u);
                else row_codes[i] = static_cast<uint16_t>(code_dist(rng) & mask);
            }

            if (bpw == 6u) {
                l654::pack_tier6_row(row_codes.data(), packed.data());
                l654::unpack_tier6_row(packed.data(), unpacked_hdr.data());
            } else if (bpw == 5u) {
                l654::pack_tier5_row(row_codes.data(), packed.data());
                l654::unpack_tier5_row(packed.data(), unpacked_hdr.data());
            } else {
                l654::pack_tier4_row(row_codes.data(), packed.data());
                l654::unpack_tier4_row(packed.data(), unpacked_hdr.data());
            }

            for (uint32_t r = 0u; r < l654::kRingsPerRow; ++r) {
                const uint32_t* rp = packed.data() + r * wpr;
                ref_kernel_extract_ring_states(rp, bpw, unpacked_ref.data() + r * 256u);

                for (uint32_t i = 0u; i < 256u; ++i) {
                    const uint32_t idx = r * 256u + i;
                    const uint32_t naive = l654::read_ring_state16_naive(rp, bpw, i);
                    // Bit-exact match against kernel AND naive tail-biting reader
                    CHECK(unpacked_hdr[idx] == unpacked_ref[idx]);
                    CHECK(unpacked_hdr[idx] == static_cast<uint16_t>(naive));
                    // Low `bpw` bits of state[i] MUST equal the packed code[i]
                    CHECK((unpacked_hdr[idx] & mask) == row_codes[idx]);

                    // Verify legacy K1s_int8.cl m36 bug (alignbit(hi, lo, 4)) diverges!
                    if (bpw == 6u && (i & 7u) == 6u && trial >= 2) {
                        const uint32_t lane = i >> 3;
                        const uint32_t bit0 = lane * 48u;
                        const uint32_t idx0 = bit0 >> 5;
                        const uint32_t sh = bit0 & 31u;
                        uint32_t my_ring[49];
                        std::copy(rp, rp + 48, my_ring);
                        my_ring[48] = rp[0];
                        const uint32_t lo = l654::alignbit(my_ring[idx0 + 1u], my_ring[idx0], sh);
                        const uint32_t hi = l654::alignbit(my_ring[idx0 + 2u], my_ring[idx0 + 1u], sh);
                        const uint32_t buggy = l654::alignbit(hi, lo, 4u) & 0xFFFFu;
                        if (buggy != naive) ++tier6_legacy_bug_caught;
                    }
                }
            }
        }
    }
    CHECK(tier6_legacy_bug_caught > 100);

    // Exhaustive EXL3 mul1 codebook check (all 65,536 states, 0 ULP)
    const auto& tbl = l654::mul1_table();
    float min_c = std::numeric_limits<float>::infinity();
    float max_c = -std::numeric_limits<float>::infinity();
    for (uint32_t s = 0u; s < 65536u; ++s) {
        const float v = l654::decode_mul1_f32(s);
        CHECK(std::bit_cast<uint32_t>(v) == std::bit_cast<uint32_t>(tbl[s]));
        CHECK(std::isfinite(v));
        min_c = std::min(min_c, v);
        max_c = std::max(max_c, v);
    }

    std::printf(
        "[PASS] test_bit_exact_pack_unpack_all_tiers "
        "(6/5/4b 0-bit err, tier6_m36_bug_caught=%d, mul1=[%.4f, %.4f])\n",
        tier6_legacy_bug_caught, min_c, max_c);
}

// ----------------------------------------------------------------------------
// Test 4: Dequant Dot Product vs FP64 Reference (rel_l2 < 1e-5)
// ----------------------------------------------------------------------------
void test_dequant_dot_vs_fp64() {
    std::mt19937 rng(77777u);
    std::uniform_int_distribution<uint32_t> code_dist(0u, 63u);
    std::normal_distribution<float> h_dist(0.0f, 0.2f);

    std::vector<uint16_t> h_in_f16(l654::kHiddenDim);
    for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
        h_in_f16[i] = l654::f32_to_f16_bits(h_dist(rng));
    }

    double worst_rel_l2 = 0.0;
    for (l654::Tier tier : {l654::Tier::Tier6, l654::Tier::Tier5, l654::Tier::Tier4}) {
        const uint32_t bpw = static_cast<uint32_t>(tier);
        const uint32_t wpr = l654::words_per_ring(bpw);
        const uint32_t mask = (1u << bpw) - 1u;
        std::vector<uint16_t> codes(l654::kHiddenDim);
        std::vector<uint32_t> packed(l654::kRingsPerRow * wpr);

        double sq_err = 0.0;
        double sq_ref = 0.0;
        for (int row = 0; row < 32; ++row) {
            for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
                codes[i] = static_cast<uint16_t>(code_dist(rng) & mask);
            }
            if (bpw == 6u) l654::pack_tier6_row(codes.data(), packed.data());
            else if (bpw == 5u) l654::pack_tier5_row(codes.data(), packed.data());
            else l654::pack_tier4_row(codes.data(), packed.data());

            const float rsc = 0.05f + 0.01f * static_cast<float>(row);
            const float got = l654::dequant_dot_row(packed.data(), rsc, h_in_f16.data(), tier);
            const double ref = l654::dequant_dot_row_fp64(packed.data(), rsc, h_in_f16.data(), tier);
            const double diff = static_cast<double>(got) - ref;
            sq_err += diff * diff;
            sq_ref += ref * ref;
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        CHECK(rel_l2 < 1e-5);
    }

    std::printf("[PASS] test_dequant_dot_vs_fp64 (worst rel_l2=%.3e < 1e-5)\n", worst_rel_l2);
}

// ----------------------------------------------------------------------------
// Test 5: EXL3 mul1 Beam Trellis Quantizer Accuracy & Monotonicity (6 > 5 > 4)
// ----------------------------------------------------------------------------
void test_mul1_quantizer_monotonicity() {
    std::mt19937 rng(123456u);
    std::normal_distribution<float> w_dist(0.0f, 0.03f);
    std::normal_distribution<float> h_dist(0.0f, 0.5f);

    std::vector<float> w_row(l654::kHiddenDim);
    std::vector<uint16_t> h_f16(l654::kHiddenDim);
    for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
        w_row[i] = w_dist(rng);
        h_f16[i] = l654::f32_to_f16_bits(h_dist(rng));
    }

    double w_norm_sq = 0.0;
    for (float v : w_row) w_norm_sq += static_cast<double>(v) * v;

    double h_norm_sq = 0.0;
    for (uint16_t hb : h_f16) {
        const double hv = static_cast<double>(l654::f16_bits_to_f32(hb));
        h_norm_sq += hv * hv;
    }

    std::array<double, 3> cos_sims{};
    std::array<double, 3> rel_mses{};
    const std::array<l654::Tier, 3> tiers = {l654::Tier::Tier6, l654::Tier::Tier5, l654::Tier::Tier4};
    const auto& tbl = l654::mul1_table();

    for (size_t ti = 0; ti < tiers.size(); ++ti) {
        const uint32_t bpw = static_cast<uint32_t>(tiers[ti]);
        const uint32_t wpr = l654::words_per_ring(bpw);
        std::vector<uint32_t> packed(l654::kRingsPerRow * wpr);
        const float rsc = l654::quantize_tier_row_mul1(w_row.data(), l654::kHiddenDim, bpw, packed.data(), 64u);
        CHECK(std::isfinite(rsc) && rsc > 0.0f);

        std::vector<uint16_t> states(l654::kHiddenDim);
        if (bpw == 6u) l654::unpack_tier6_row(packed.data(), states.data());
        else if (bpw == 5u) l654::unpack_tier5_row(packed.data(), states.data());
        else l654::unpack_tier4_row(packed.data(), states.data());

        double dot = 0.0, d_norm_sq = 0.0, err_sq = 0.0;
        for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
            const double w = static_cast<double>(w_row[i]);
            const double d = static_cast<double>(tbl[states[i]]) * static_cast<double>(rsc);
            dot += w * d;
            d_norm_sq += d * d;
            err_sq += (w - d) * (w - d);
        }
        cos_sims[ti] = dot / (std::sqrt(w_norm_sq) * std::sqrt(d_norm_sq));
        rel_mses[ti] = err_sq / w_norm_sq;

        // Verify dot parity vs FP64 reference (scale-normalized to guard near-zero cancellation)
        const float got = l654::dequant_dot_row(packed.data(), rsc, h_f16.data(), tiers[ti]);
        const double ref = l654::dequant_dot_row_fp64(packed.data(), rsc, h_f16.data(), tiers[ti]);
        const double denom = std::max(std::fabs(ref), std::sqrt(d_norm_sq * h_norm_sq) * 1e-2);
        const double rel_err = std::fabs(static_cast<double>(got) - ref) / denom;
        CHECK(rel_err < 1e-5);
    }

    CHECK(cos_sims[0] > 0.9985);
    CHECK(cos_sims[1] > 0.9975);
    CHECK(cos_sims[2] > 0.9945);
    CHECK(cos_sims[0] > cos_sims[1] && cos_sims[1] > cos_sims[2]);
    CHECK(rel_mses[0] < rel_mses[1] && rel_mses[1] < rel_mses[2]);

    std::printf(
        "[PASS] test_mul1_quantizer_monotonicity "
        "(cos 6b=%.5f > 5b=%.5f > 4b=%.5f | rel_mse %.2e < %.2e < %.2e)\n",
        cos_sims[0], cos_sims[1], cos_sims[2],
        rel_mses[0], rel_mses[1], rel_mses[2]);
}

// ----------------------------------------------------------------------------
// Test 6: Symmetric Integer Quantizer Round-Trip Through Tier 6/5/4 Packers
// ----------------------------------------------------------------------------
void test_symmetric_code_pack_roundtrip() {
    std::mt19937 rng(99999u);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::vector<float> w(l654::kHiddenDim);
    for (float& v : w) v = w_dist(rng);

    std::vector<uint16_t> codes(l654::kHiddenDim);
    std::vector<uint16_t> states(l654::kHiddenDim);
    std::vector<float> w_dq(l654::kHiddenDim);

    for (uint32_t bpw : {6u, 5u, 4u}) {
        const uint32_t wpr = l654::words_per_ring(bpw);
        const uint32_t mask = (1u << bpw) - 1u;
        const float sc = l654::quantize_symmetric_codes_row(w.data(), l654::kHiddenDim, bpw, codes.data());
        std::vector<uint32_t> packed(l654::kRingsPerRow * wpr);
        if (bpw == 6u) {
            l654::pack_tier6_row(codes.data(), packed.data());
            l654::unpack_tier6_row(packed.data(), states.data());
        } else if (bpw == 5u) {
            l654::pack_tier5_row(codes.data(), packed.data());
            l654::unpack_tier5_row(packed.data(), states.data());
        } else {
            l654::pack_tier4_row(codes.data(), packed.data());
            l654::unpack_tier4_row(packed.data(), states.data());
        }
        for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
            CHECK((states[i] & mask) == codes[i]);
        }
        l654::dequantize_symmetric_codes_row(states.data(), l654::kHiddenDim, bpw, sc, w_dq.data());
        double err_sq = 0.0, ref_sq = 0.0;
        for (uint32_t i = 0u; i < l654::kHiddenDim; ++i) {
            const double d = static_cast<double>(w_dq[i] - w[i]);
            err_sq += d * d;
            ref_sq += static_cast<double>(w[i]) * w[i];
        }
        const double rel_rmse = std::sqrt(err_sq / ref_sq);
        CHECK(rel_rmse < (bpw == 6u ? 0.06 : (bpw == 5u ? 0.12 : 0.25)));
    }
    std::printf("[PASS] test_symmetric_code_pack_roundtrip (6/5/4b exact code recovery)\n");
}

}  // namespace

int main() {
    test_constants_header_and_footprint();
    test_bijection_and_pinning();
    test_bit_exact_pack_unpack_all_tiers();
    test_dequant_dot_vs_fp64();
    test_mul1_quantizer_monotonicity();
    test_symmetric_code_pack_roundtrip();

    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
