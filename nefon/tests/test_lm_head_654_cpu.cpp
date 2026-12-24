// ============================================================================
// W7-18: Tiered 6/5/4 lm_head Quantizer & Bit-Exact Packer CPU Test Suite
// W8-1:  + Runtime Manager (env gate, M654 container, CPU fallback dispatch)
// ============================================================================
// Standalone C++20, 0% GPU, ASan + UBSan -Wall -Wextra -Werror:
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I nefon/include nefon/tests/test_lm_head_654_cpu.cpp -o /tmp/test_lm_head_654_cpu
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/test_lm_head_654_cpu
// ============================================================================

#include "nemochonk_batch_pareto.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "nemochonk_lm_head_654_runtime.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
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

template <typename Fn>
bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("read_bytes: cannot open " + p.string());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("write_bytes: cannot open " + p.string());
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("write_bytes: write failed " + p.string());
}

// In-place single-byte XOR at `off` (no full-file read/rewrite for 284 MB cases).
void xor_byte_at(const std::filesystem::path& p, uint64_t off, uint8_t mask) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) throw std::runtime_error("xor_byte_at: cannot open " + p.string());
    f.seekp(static_cast<std::streamoff>(off));
    uint8_t b = 0u;
    f.read(reinterpret_cast<char*>(&b), 1);
    b ^= mask;
    f.seekp(static_cast<std::streamoff>(off));
    f.write(reinterpret_cast<const char*>(&b), 1);
    if (!f) throw std::runtime_error("xor_byte_at: write failed " + p.string());
}

// Scaled synthetic image with ALL three tiers populated and a non-identity
// bijective inv_perm (first `pin` tokens pinned at the front of Tier-6).
l654::Tiered654LmHeadHostImage make_scaled_image(uint32_t vocab, uint32_t rows_per_wg,
                                                 uint32_t g6, uint32_t g5, uint32_t pin,
                                                 std::mt19937& rng) {
    auto img = l654::Tiered654LmHeadHostImage::allocate(
        l654::Tiered654Header::from_geometry(vocab, l654::kHiddenDim, g6, g5, pin, rows_per_wg));
    std::uniform_int_distribution<uint32_t> w32(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> rsc(0.005f, 0.25f);
    std::generate(img.w6_buf.begin(), img.w6_buf.end(), [&] { return w32(rng); });
    std::generate(img.w5_buf.begin(), img.w5_buf.end(), [&] { return w32(rng); });
    std::generate(img.w4_buf.begin(), img.w4_buf.end(), [&] { return w32(rng); });
    std::generate(img.row_sc.begin(), img.row_sc.end(), [&] { return rsc(rng); });
    std::vector<float> importance(vocab);
    std::uniform_real_distribution<float> imp(0.0f, 1.0f);
    for (float& v : importance) v = imp(rng);
    img.inv_perm = l654::build_vocab_tier_permutation(importance, g6, g5, pin, rows_per_wg).inv_perm;
    return img;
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

// ----------------------------------------------------------------------------
// Test 7: NEFON_LM_HEAD_TIERED_654 Env Gate (default OFF, MEGASLOT_* precedence)
// ----------------------------------------------------------------------------
void test_env_gate_default_off() {
    hf::env::unset(l654::kEnvTiered654);
    CHECK(!l654::parse_lm_head_tiered_654_env());  // unset -> OFF (pure opt-in)

    for (const char* v : {"", "0", "false", "FALSE", "off", "no", "garbage", "2", "-1", "01", "enabled"}) {
        hf::env::set(l654::kEnvTiered654, v);
        CHECK(!l654::parse_lm_head_tiered_654_env());
    }
    for (const char* v : {"1", "true", "TRUE", "Yes", "on", " true "}) {
        hf::env::set(l654::kEnvTiered654, v);
        CHECK(l654::parse_lm_head_tiered_654_env());
    }
    CHECK(!l654::parse_lm_head_tiered_654_flag(nullptr));
    CHECK(!l654::parse_lm_head_tiered_654_flag("00000000000000000000000000000001"));  // over-long -> OFF

    // MEGASLOT_LM_HEAD_TIERED_654 wins over NEFON_LM_HEAD_TIERED_654 (both directions)
    hf::env::set(l654::kEnvTiered654, "1");
#if defined(_WIN32)
    _putenv_s("MEGASLOT_LM_HEAD_TIERED_654", "0");
#else
    setenv("MEGASLOT_LM_HEAD_TIERED_654", "0", 1);
#endif
    CHECK(!l654::parse_lm_head_tiered_654_env());
#if defined(_WIN32)
    _putenv_s("MEGASLOT_LM_HEAD_TIERED_654", "1");
    _putenv_s("NEFON_LM_HEAD_TIERED_654", "0");
#else
    setenv("MEGASLOT_LM_HEAD_TIERED_654", "1", 1);
    setenv("NEFON_LM_HEAD_TIERED_654", "0", 1);
#endif
    CHECK(l654::parse_lm_head_tiered_654_env());
    hf::env::unset(l654::kEnvTiered654);
    CHECK(!l654::parse_lm_head_tiered_654_env());  // both spellings cleared

    std::printf("[PASS] test_env_gate_default_off (NEFON_LM_HEAD_TIERED_654 unset/invalid -> OFF, MEGASLOT_* wins)\n");
}

// ----------------------------------------------------------------------------
// Test 8: M654 Container Save -> Load Round-Trip (scaled, all 3 tiers) +
//         Fail-Closed Corruption Matrix
// ----------------------------------------------------------------------------
void test_m654_file_roundtrip_and_corruption() {
    namespace fs = std::filesystem;

    // Known-answer + streaming-vs-one-shot checks for both checksums.
    CHECK(l654::crc32_ieee("123456789", 9u) == 0xCBF43926u);
    CHECK(l654::fnv1a64_append(l654::kFnv1a64OffsetBasis, "", 0u) == 0xcbf29ce484222325ull);
    CHECK(l654::fnv1a64_append(l654::kFnv1a64OffsetBasis, "a", 1u) == 0xaf63dc4c8601ec8cull);
    {
        std::mt19937 rng(7u);
        std::vector<uint8_t> buf(100000u);
        for (uint8_t& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
        const uint32_t one_shot = l654::crc32_ieee(buf.data(), buf.size());
        uint32_t crc = 0xFFFFFFFFu;
        crc = l654::crc32_append(crc, buf.data(), 12345u);
        crc = l654::crc32_append(crc, buf.data() + 12345u, buf.size() - 12345u);
        CHECK(~crc == one_shot);
        const uint64_t f_one = l654::fnv1a64_append(l654::kFnv1a64OffsetBasis, buf.data(), buf.size());
        uint64_t fv = l654::fnv1a64_append(l654::kFnv1a64OffsetBasis, buf.data(), 12345u);
        fv = l654::fnv1a64_append(fv, buf.data() + 12345u, buf.size() - 12345u);
        CHECK(fv == f_one);
    }

    // Scaled image: V=1,536 (12 WGs x 128), g6=3 (384 rows), g5=8 (640 rows), 512 Tier-4 rows.
    std::mt19937 rng(20261226u);
    auto img = make_scaled_image(1536u, 128u, 3u, 8u, 7u, rng);
    CHECK(img.header.is_valid());
    CHECK(img.validate_buffers());
    const uint64_t w6 = 384ull * 12u * 48u * 4u;    // 884,736
    const uint64_t w5 = 640ull * 12u * 40u * 4u;    // 1,228,800
    const uint64_t w4 = 512ull * 12u * 32u * 4u;    // 786,432
    CHECK(img.header.w6_bytes == w6 && img.header.w5_bytes == w5 && img.header.w4_bytes == w4);
    CHECK(img.weights_bytes() == w6 + w5 + w4);
    CHECK(img.total_vram_bytes() == w6 + w5 + w4 + 1536u * 4u + 1536u * 4u);
    const uint64_t uniform6 = 1536ull * 3072ull * 6u / 8u;  // 3,538,944 B at 6 bpw
    CHECK(std::fabs(img.savings_vs_6bpw_mib() -
                    static_cast<double>(uniform6 - (w6 + w5 + w4) - 1536u * 4u) / 1048576.0) < 1e-12);  // 632,832 B
    CHECK(std::fabs(img.savings_vs_6bpw_incl_sc_mib() -
                    static_cast<double>(uniform6 - (w6 + w5 + w4) - 2u * 1536u * 4u) / 1048576.0) < 1e-12);
    // inv_perm is a non-identity bijection with the 7 pinned tokens at rows 0..6
    {
        std::vector<uint8_t> seen(1536u, 0u);
        uint32_t fixed = 0u;
        for (uint32_t i = 0u; i < 1536u; ++i) {
            seen[img.inv_perm[i]] = 1u;
            if (img.inv_perm[i] == i) ++fixed;
        }
        CHECK(std::accumulate(seen.begin(), seen.end(), 0u) == 1536u);
        CHECK(fixed < 1536u / 2u);
        for (uint32_t t = 0u; t < 7u; ++t) CHECK(img.inv_perm[t] == t);
    }

    const fs::path dir = fs::temp_directory_path() / "nefon_m654_cpu_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path good = dir / "scaled.m654";

    // ---- Save -> load round-trip (byte-exact) ----
    l654::save_m654_file(good, img);
    CHECK(fs::file_size(good) == l654::kM654HeaderSize + img.total_vram_bytes());
    const auto back = l654::load_m654_file(good);
    CHECK(back.header.is_valid());
    CHECK(back.header.magic == l654::kFormatMagic && back.header.version == l654::kFormatVersion);
    CHECK(back.header.vocab_size == 1536u && back.header.hidden_dim == 3072u && back.header.rows_per_wg == 128u);
    CHECK(back.header.weights_per_ring == 256u && back.header.rings_per_row == 12u);
    CHECK(back.header.g6_end_wg == 3u && back.header.g5_end_wg == 8u && back.header.pin_special_count == 7u);
    CHECK(back.header.mul1_const == img.header.mul1_const && back.header.flags == img.header.flags);
    CHECK(back.header.w6_bytes == img.header.w6_bytes && back.header.w5_bytes == img.header.w5_bytes &&
          back.header.w4_bytes == img.header.w4_bytes && back.header.row_sc_bytes == img.header.row_sc_bytes &&
          back.header.inv_perm_bytes == img.header.inv_perm_bytes);
    CHECK(back.w6_buf.size() == img.w6_buf.size() && back.w5_buf.size() == img.w5_buf.size() &&
          back.w4_buf.size() == img.w4_buf.size() && back.row_sc.size() == img.row_sc.size() &&
          back.inv_perm.size() == img.inv_perm.size());
    CHECK(std::memcmp(back.w6_buf.data(), img.w6_buf.data(), static_cast<size_t>(w6)) == 0);
    CHECK(std::memcmp(back.w5_buf.data(), img.w5_buf.data(), static_cast<size_t>(w5)) == 0);
    CHECK(std::memcmp(back.w4_buf.data(), img.w4_buf.data(), static_cast<size_t>(w4)) == 0);
    CHECK(std::memcmp(back.row_sc.data(), img.row_sc.data(), 1536u * 4u) == 0);
    CHECK(std::memcmp(back.inv_perm.data(), img.inv_perm.data(), 1536u * 4u) == 0);
    CHECK(back.total_vram_bytes() == img.total_vram_bytes());

    // Raw header decode path + zero padding [104, 128)
    const std::vector<uint8_t> raw = read_bytes(good);
    CHECK(raw.size() == l654::kM654HeaderSize + img.total_vram_bytes());
    l654::M654HeaderBytes hb{};
    std::copy(raw.begin(), raw.begin() + static_cast<ptrdiff_t>(l654::kM654HeaderSize), hb.begin());
    const auto meta = l654::decode_m654_header(hb);
    CHECK(meta.header.is_valid() && meta.payload_bytes() == img.total_vram_bytes());
    CHECK(meta.header_crc32 == l654::crc32_ieee(raw.data(), l654::kM654HeaderCrcOffset));
    CHECK(std::all_of(raw.begin() + 104, raw.begin() + 128, [](uint8_t b) { return b == 0u; }));

    // ---- Corruption matrix: every case must fail closed ----
    auto expect_reject = [&](const char* name, std::vector<uint8_t> bytes) {
        const fs::path q = dir / (std::string(name) + ".m654");
        write_bytes(q, bytes);
        CHECK(throws_runtime_error([&] { l654::load_m654_file(q); }));
        fs::remove(q);
    };
    auto mutated = [&](size_t off, uint8_t mask) {
        std::vector<uint8_t> v = raw;
        v[off] ^= mask;
        return v;
    };
    expect_reject("bad_magic", mutated(0u, 0xFFu));
    expect_reject("bad_magic_2", mutated(1u, 0x10u));
    expect_reject("bad_version", mutated(4u, 0x7Fu));
    expect_reject("header_geom_tamper_no_crc_fix", mutated(28u, 0x01u));  // g6_end_wg
    expect_reject("header_crc_tamper", mutated(88u, 0x01u));
    expect_reject("payload_crc_field_tamper", mutated(92u, 0x01u));
    expect_reject("payload_fnv_field_tamper", mutated(96u, 0x01u));
    expect_reject("payload_bit_w6", mutated(l654::kM654HeaderSize + 12345u, 0x01u));
    expect_reject("payload_bit_rowsc", mutated(l654::kM654HeaderSize + static_cast<size_t>(w6 + w5 + w4 + 4u), 0x01u));
    expect_reject("payload_bit_invperm_tail", mutated(raw.size() - 1u, 0x80u));
    {
        std::vector<uint8_t> v = raw;
        v.resize(64u);
        expect_reject("truncated_header", v);
    }
    {
        std::vector<uint8_t> v = raw;
        v.resize(l654::kM654HeaderSize + 100u);
        expect_reject("truncated_payload", v);
    }
    {
        std::vector<uint8_t> v = raw;
        v.resize(v.size() - 1u);
        expect_reject("truncated_last_byte", v);
    }
    {
        std::vector<uint8_t> v = raw;
        v.push_back(0u);
        expect_reject("trailing_byte", v);
    }
    {
        std::vector<uint8_t> v = raw;
        v.resize(0u);
        expect_reject("empty_file", v);
    }
    // Crafted header with a VALID CRC but inconsistent geometry (w6_bytes+4):
    // proves the geometry checks are enforced independently of the checksums.
    {
        auto bad = img.header;
        bad.w6_bytes += 4u;
        const l654::M654HeaderBytes bad_hb = l654::encode_m654_header(bad, 0u, 0u);
        CHECK(throws_runtime_error([&] { l654::decode_m654_header(bad_hb); }));
        std::vector<uint8_t> v = raw;
        std::copy(bad_hb.begin(), bad_hb.end(), v.begin());
        expect_reject("valid_crc_bad_geometry", v);
        bad = img.header;
        bad.g5_end_wg = 2u;  // g5 < g6
        CHECK(throws_runtime_error([&] { l654::decode_m654_header(l654::encode_m654_header(bad, 0u, 0u)); }));
        bad = img.header;
        bad.pin_special_count = 385u;  // exceeds Tier-6 rows (384)
        CHECK(throws_runtime_error([&] { l654::decode_m654_header(l654::encode_m654_header(bad, 0u, 0u)); }));
    }
    CHECK(throws_runtime_error([&] { l654::load_m654_file(dir / "does_not_exist.m654"); }));
    CHECK(throws_runtime_error([&] { l654::save_m654_file(dir / "", img); }));  // open failure

    // Slab/header size disagreement is rejected before any I/O or evaluation.
    {
        auto bad = l654::Tiered654LmHeadHostImage::allocate(img.header);
        std::vector<uint16_t> h(l654::kHiddenDim, 0u);
        std::vector<float> out(1536u, 0.0f);
        bad.w5_buf.pop_back();
        CHECK(!bad.validate_buffers());
        CHECK(throws_invalid_arg([&] { l654::save_m654_file(good, bad); }));
        CHECK(!l654::eval_logits_cpu(bad, h.data(), out.data()));
        bad = l654::Tiered654LmHeadHostImage::allocate(img.header);
        bad.row_sc.push_back(1.0f);
        CHECK(!bad.validate_buffers());
        auto bad_hdr = img.header;
        bad_hdr.magic = 0u;
        CHECK(throws_invalid_arg([&] { l654::Tiered654LmHeadHostImage::allocate(bad_hdr); }));
    }

    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    std::printf(
        "[PASS] test_m654_file_roundtrip_and_corruption "
        "(V=1536 scaled, %llu B payload byte-exact, 18 fail-closed cases)\n",
        static_cast<unsigned long long>(img.total_vram_bytes()));
}

// ----------------------------------------------------------------------------
// Test 9: Full-Tier Core-v6 Host Image: Exact Byte Accounting (-53.44 MiB) +
//         Full-Size M654 Round-Trip
// ----------------------------------------------------------------------------
void test_full_tier_host_image_and_roundtrip() {
    namespace fs = std::filesystem;
    const auto img = l654::Tiered654LmHeadHostImage::allocate(l654::Tiered654Header::from_geometry());
    CHECK(img.header.is_valid());
    CHECK(img.validate_buffers());
    CHECK(img.header.vocab_size == 147456u && img.header.g6_end_wg == 230u && img.header.g5_end_wg == 922u);
    CHECK(img.w6_buf.size() * 4u == 67829760ull);      // 64.6875 MiB
    CHECK(img.w5_buf.size() * 4u == 170065920ull);     // 162.1875 MiB
    CHECK(img.w4_buf.size() * 4u == 45219840ull);      // 43.1250 MiB
    CHECK(img.row_sc.size() == 147456u && img.inv_perm.size() == 147456u);
    CHECK(img.weights_bytes() == 283115520ull);        // 270.0000 MiB
    CHECK(img.total_vram_bytes() == 284295168ull);     // 271.1250 MiB resident
    CHECK(std::fabs(img.savings_vs_6bpw_mib() - 53.4375) < 1e-12);          // -53.44 MiB
    CHECK(std::fabs(img.savings_vs_6bpw_incl_sc_mib() - 52.875) < 1e-12);
    const auto fp = l654::compute_footprint();
    CHECK(img.total_vram_bytes() == fp.total_with_perm_and_sc_bytes);
    CHECK(std::fabs(img.savings_vs_6bpw_mib() - fp.net_savings_vs_6bpw_mib) < 1e-12);

    // Full-size container round-trip: exact file size + checksums over 284 MB.
    // Weight slabs stay zero (header/size/CRC path is what matters at this size).
    std::mt19937 rng(0x654u);
    std::uniform_real_distribution<float> rsc(0.01f, 0.1f);
    std::vector<float> importance(147456u);
    for (float& v : importance) v = static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f);
    auto full = l654::Tiered654LmHeadHostImage::allocate(img.header);
    std::generate(full.row_sc.begin(), full.row_sc.end(), [&] { return rsc(rng); });
    full.inv_perm = l654::build_vocab_tier_permutation(importance, 230u, 922u, 1000u).inv_perm;

    const fs::path dir = fs::temp_directory_path() / "nefon_m654_cpu_test_full";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path p = dir / "full_core_v6.m654";
    l654::save_m654_file(p, full);
    CHECK(fs::file_size(p) == l654::kM654HeaderSize + 284295168ull);
    const auto back = l654::load_m654_file(p);
    CHECK(back.header.is_valid() && back.validate_buffers());
    CHECK(back.total_vram_bytes() == 284295168ull);
    CHECK(std::memcmp(back.row_sc.data(), full.row_sc.data(), 589824u) == 0);
    CHECK(std::memcmp(back.inv_perm.data(), full.inv_perm.data(), 589824u) == 0);
    CHECK(back.inv_perm[999] == 999u && back.inv_perm[29440u] != 29440u);
    // Any single-bit flip anywhere in the 284 MB payload is caught (in-place mutation).
    {
        const fs::path q = dir / "full_flipped.m654";
        fs::copy_file(p, q, fs::copy_options::overwrite_existing);
        xor_byte_at(q, fs::file_size(q) - 1u, 0x01u);  // last byte of inv_perm
        CHECK(throws_runtime_error([&] { l654::load_m654_file(q); }));
        fs::copy_file(p, q, fs::copy_options::overwrite_existing);
        xor_byte_at(q, static_cast<uint64_t>(l654::kM654HeaderSize) + 67829760ull / 2u, 0x80u);  // mid Tier-6
        CHECK(throws_runtime_error([&] { l654::load_m654_file(q); }));
        fs::copy_file(p, q, fs::copy_options::overwrite_existing);
        xor_byte_at(q, static_cast<uint64_t>(l654::kM654HeaderSize) + 283115520ull + 100u, 0x01u);  // row_sc
        CHECK(throws_runtime_error([&] { l654::load_m654_file(q); }));
    }
    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    std::printf(
        "[PASS] test_full_tier_host_image_and_roundtrip "
        "(resident=%llu B, -%.4f MiB / -%.3f MiB incl. row_sc, 284 MB file round-trip + 2 flips caught)\n",
        static_cast<unsigned long long>(img.total_vram_bytes()),
        img.savings_vs_6bpw_mib(), img.savings_vs_6bpw_incl_sc_mib());
}

// ----------------------------------------------------------------------------
// Test 10: eval_logits_cpu Scatter (non-identity inv_perm) vs FP64 +
//          Move-only Runtime CPU Stub & Fallback Dispatch
// ----------------------------------------------------------------------------
void test_runtime_cpu_fallback_and_eval_logits_cpu() {
    using RT = l654::Tiered654LmHeadRuntime;
    static_assert(!std::is_copy_constructible_v<RT> && !std::is_copy_assignable_v<RT>, "runtime is move-only");
    static_assert(std::is_nothrow_move_constructible_v<RT> && std::is_nothrow_move_assignable_v<RT>);
    static_assert(std::is_nothrow_destructible_v<RT>);

    std::mt19937 rng(0x654u);
    auto img = make_scaled_image(1536u, 128u, 3u, 8u, 7u, rng);
    const uint32_t V = img.header.vocab_size;
    const uint32_t rpw = img.header.rows_per_wg;
    const uint32_t rings = img.header.rings_per_row;
    const uint32_t t6_rows = img.header.g6_end_wg * rpw;
    const uint32_t t5_rows = (img.header.g5_end_wg - img.header.g6_end_wg) * rpw;
    CHECK(t6_rows == 384u && t5_rows == 640u && V - t6_rows - t5_rows == 512u);

    std::normal_distribution<float> h_dist(0.0f, 0.2f);
    std::vector<uint16_t> h_f16(l654::kHiddenDim);
    for (uint16_t& hb : h_f16) hb = l654::f32_to_f16_bits(h_dist(rng));

    // ---- eval_logits_cpu: NaN sentinel pre-fill proves full scatter coverage ----
    std::vector<float> logits(V, std::numeric_limits<float>::quiet_NaN());
    CHECK(l654::eval_logits_cpu(img, h_f16.data(), logits.data()));
    int sentinel_hits = 0;
    float max_abs = 0.0f;
    for (float v : logits) {
        if (std::isnan(v)) ++sentinel_hits;
        max_abs = std::max(max_abs, std::fabs(v));
    }
    CHECK(sentinel_hits == 0);          // every original vocab id written
    CHECK(max_abs > 1e-3f);             // non-trivial outputs
    {
        std::vector<uint8_t> seen(V, 0u);
        for (uint32_t srow = 0u; srow < V; ++srow) seen[img.inv_perm[srow]] = 1u;
        CHECK(std::accumulate(seen.begin(), seen.end(), 0u) == V);  // written exactly once each
    }

    // ---- FP64 reference with independent tier / slab indexing ----
    std::vector<double> ref(V, 0.0);
    for (uint32_t srow = 0u; srow < V; ++srow) {
        double acc = 0.0;
        if (srow < t6_rows) {
            acc = l654::dequant_dot_row_fp64(img.w6_buf.data() + static_cast<size_t>(srow) * rings * 48u,
                                             img.row_sc[srow], h_f16.data(), l654::Tier::Tier6, rings);
        } else if (srow < t6_rows + t5_rows) {
            acc = l654::dequant_dot_row_fp64(img.w5_buf.data() + static_cast<size_t>(srow - t6_rows) * rings * 40u,
                                             img.row_sc[srow], h_f16.data(), l654::Tier::Tier5, rings);
        } else {
            acc = l654::dequant_dot_row_fp64(img.w4_buf.data() + static_cast<size_t>(srow - t6_rows - t5_rows) * rings * 32u,
                                             img.row_sc[srow], h_f16.data(), l654::Tier::Tier4, rings);
        }
        ref[img.inv_perm[srow]] = acc;
    }
    double sq_err = 0.0, sq_ref = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        const double d = static_cast<double>(logits[i]) - ref[i];
        sq_err += d * d;
        sq_ref += ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    CHECK(rel_l2 < 1e-6);

    // ---- Tier/slab indexing proof: row_sc = 0 on Tiers 6 and 4 makes exactly
    // those rows +-0.0f (acc * 0.0f) while every Tier-5 row stays bit-identical ----
    {
        auto img2 = img;
        std::fill(img2.row_sc.begin(), img2.row_sc.begin() + t6_rows, 0.0f);
        std::fill(img2.row_sc.begin() + t6_rows + t5_rows, img2.row_sc.end(), 0.0f);
        std::vector<float> lg(V, std::numeric_limits<float>::quiet_NaN());
        CHECK(l654::eval_logits_cpu(img2, h_f16.data(), lg.data()));
        int tier5_checked = 0;
        for (uint32_t srow = 0u; srow < V; ++srow) {
            const uint32_t orig = img2.inv_perm[srow];
            if (srow < t6_rows || srow >= t6_rows + t5_rows) {
                CHECK(lg[orig] == 0.0f);
            } else {
                CHECK(std::bit_cast<uint32_t>(lg[orig]) == std::bit_cast<uint32_t>(logits[orig]));
                ++tier5_checked;
            }
        }
        CHECK(tier5_checked == static_cast<int>(t5_rows));
        // Single-row row_sc = 0 affects exactly that original vocab id
        auto img3 = img;
        img3.row_sc[5u] = 0.0f;
        std::vector<float> lg3(V, 0.0f);
        CHECK(l654::eval_logits_cpu(img3, h_f16.data(), lg3.data()));
        CHECK(lg3[img3.inv_perm[5u]] == 0.0f);
        int changed = 0;
        for (uint32_t i = 0u; i < V; ++i) {
            if (std::bit_cast<uint32_t>(lg3[i]) != std::bit_cast<uint32_t>(logits[i])) ++changed;
        }
        CHECK(changed == 1);
    }

    // ---- Runtime: CPU-only stub (0% GPU), move-only lifecycle ----
    RT rt;
    CHECK(!rt.loaded());
    CHECK(rt.device_bytes() == 0u);
    CHECK(rt.device_logits() == nullptr && rt.device_hidden() == nullptr);
    rt.release();
    rt.release();  // idempotent
    CHECK(!rt.eval_logits_gpu(h_f16.data()));  // no resident image -> false, no deref
    float dummy = 123.0f;
    CHECK(!rt.copy_logits_to_host(&dummy));
    CHECK(dummy == 123.0f);
    CHECK(!rt.copy_hidden_to_device(h_f16.data()));
#if !NEFON_V7_RDNA3_HAS_HIP
    CHECK(!rt.upload(img));  // CPU-only build: never uploads, allocates nothing
    CHECK(!rt.loaded() && rt.device_bytes() == 0u);
    {
        const auto full = l654::Tiered654LmHeadHostImage::allocate(l654::Tiered654Header::from_geometry());
        CHECK(!rt.upload(full));
        CHECK(!rt.loaded() && rt.device_bytes() == 0u);
    }
#endif
    {
        RT a;
        RT b(std::move(a));
        RT c;
        c = std::move(b);
        CHECK(!a.loaded() && !b.loaded() && !c.loaded());
        CHECK(a.device_bytes() == 0u && b.device_bytes() == 0u && c.device_bytes() == 0u);
    }  // ASan: no double free

    // ---- v7 params validation used by the GPU dispatch path ----
    v7::LmHeadTiered654Params p{};
    CHECK(!v7::validate_lm_head_tiered_654_params(p));
    CHECK(!v7::launch_lm_head_tiered_654_1dispatch(p));  // null params rejected (stub or real)
    p.h_in_f16 = h_f16.data();
    p.w6_buf = img.w6_buf.data();
    p.w5_buf = img.w5_buf.data();
    p.w4_buf = img.w4_buf.data();
    p.row_sc = img.row_sc.data();
    p.inv_perm = img.inv_perm.data();
    p.logits = logits.data();
    p.g6_end_wg = img.header.g6_end_wg;
    p.g5_end_wg = img.header.g5_end_wg;
    CHECK(v7::validate_lm_head_tiered_654_params(p));
    {
        auto q = p;
        q.w5_buf = nullptr;
        CHECK(!v7::validate_lm_head_tiered_654_params(q));  // Tier-5 rows exist -> slab required
        q = p;
        q.g5_end_wg = 2u;
        CHECK(!v7::validate_lm_head_tiered_654_params(q));  // g5 < g6
        q = p;
        q.g5_end_wg = v7::kLmHeadTotalWgs + 1u;
        CHECK(!v7::validate_lm_head_tiered_654_params(q));  // beyond 1,152 WGs
        q = p;
        q.inv_perm = nullptr;
        CHECK(!v7::validate_lm_head_tiered_654_params(q));
    }

    // ---- Fallback dispatch: no resident device image -> CPU path, bit-identical ----
    std::vector<float> lg2(V, 0.0f);
    bool used_gpu = true;
    CHECK(l654::eval_logits_auto(rt, img, h_f16.data(), lg2.data(), &used_gpu));
    CHECK(!used_gpu);
    CHECK(std::memcmp(lg2.data(), logits.data(), V * sizeof(float)) == 0);
    CHECK(l654::eval_logits_auto(rt, img, h_f16.data(), lg2.data()));  // used_gpu optional
    CHECK(std::memcmp(lg2.data(), logits.data(), V * sizeof(float)) == 0);
    {
        auto bad = img;
        bad.w5_buf.pop_back();
        bool ug = true;
        std::vector<float> lg3(V, 7.0f);
        CHECK(!l654::eval_logits_auto(rt, bad, h_f16.data(), lg3.data(), &ug));  // fails closed
        CHECK(!ug);
        CHECK(lg3[0] == 7.0f);  // untouched output
    }
    CHECK(!l654::eval_logits_cpu(img, nullptr, logits.data()));
    CHECK(!l654::eval_logits_cpu(img, h_f16.data(), nullptr));
    CHECK(!l654::eval_logits_auto(rt, img, nullptr, logits.data()));
    CHECK(!l654::eval_logits_auto(rt, img, h_f16.data(), nullptr));

    std::printf(
        "[PASS] test_runtime_cpu_fallback_and_eval_logits_cpu "
        "(V=%u non-identity inv_perm, sentinel_hits=%d, rel_l2=%.3e < 1e-6, CPU fallback used_gpu=%d)\n",
        V, sentinel_hits, rel_l2, static_cast<int>(used_gpu));
}


}  // namespace

int main() {
    test_constants_header_and_footprint();
    test_bijection_and_pinning();
    test_bit_exact_pack_unpack_all_tiers();
    test_dequant_dot_vs_fp64();
    test_mul1_quantizer_monotonicity();
    test_symmetric_code_pack_roundtrip();
    test_env_gate_default_off();
    test_m654_file_roundtrip_and_corruption();
    test_full_tier_host_image_and_roundtrip();
    test_runtime_cpu_fallback_and_eval_logits_cpu();

    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
