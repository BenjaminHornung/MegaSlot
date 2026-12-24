// ============================================================================
// Wave-7D #1: Host CPU Parity & Contract Suite (0% GPU, ASan + UBSan -Werror)
// ============================================================================
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I nefon/include nefon/tests/test_v7_rdna3_kernels_cpu.cpp -o /tmp/test_v7_rdna3_kernels_cpu && /tmp/test_v7_rdna3_kernels_cpu
// ============================================================================

#include "nemochonk_batch_pareto.hpp"
#include "nemochonk_lora_int8.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace hf::nemochonk::v7_rdna3;
namespace bp = hf::nemochonk::batch_pareto;
namespace li8 = hf::nemochonk::lora_int8;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// ----------------------------------------------------------------------------
// Portable Bit-Exact Mirrors of AMDGPU Device Builtins
// ----------------------------------------------------------------------------
uint32_t cpu_alignbit(uint32_t hi, uint32_t lo, uint32_t amt) noexcept {
    const uint32_t s = amt & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

uint32_t cpu_ubfe(uint32_t val, uint32_t off, uint32_t width) noexcept {
    if (width == 0u) return 0u;
    const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    return (val >> (off & 31u)) & mask;
}

uint32_t cpu_sad_u8(uint32_t a, uint32_t b, uint32_t acc) noexcept {
    uint32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(std::abs(ba - bb));
    }
    return sum;
}

// IEEE-754 binary16 FMA matching __hfma(a, b, c) with round-to-nearest-even
uint16_t cpu_hfma_bits(uint16_t a_bits, uint16_t b_bits, uint16_t c_bits) noexcept {
    const double a = static_cast<double>(li8::f16_bits_to_f32(a_bits));
    const double b = static_cast<double>(li8::f16_bits_to_f32(b_bits));
    const double c = static_cast<double>(li8::f16_bits_to_f32(c_bits));
    const float exact_fma = static_cast<float>(std::fma(a, b, c));
    return li8::f32_to_f16_bits(exact_fma);
}

// Exact mirror of nemochonk_v7_rdna3_kernels.cu::decode_mul1_f32
float cpu_decode_mul1_f32(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = cpu_sad_u8(x, 0u, kExl3Mul1Acc);
    const uint16_t out_h = cpu_hfma_bits(
        static_cast<uint16_t>(sum), kExl3Mul1KInvF16Bits, kExl3Mul1KBiasF16Bits);
    return li8::f16_bits_to_f32(out_h);
}

// Exact Wave32 ds_swizzle butterfly reduction mirror
float cpu_wave32_sum_reduce(const std::array<float, 32>& vals) noexcept {
    std::array<float, 32> a = vals;
    for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
        std::array<float, 32> next{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            next[lane] = a[lane] + a[lane ^ bit];
        }
        a = next;
    }
    return a[0];
}

// ----------------------------------------------------------------------------
// EXL3 Ring Bit Packer & Naive Reader (Ground Truth for Tier 6 / 5 / 4)
// ----------------------------------------------------------------------------
void pack_ring_states(const uint16_t states[256], uint32_t bpw, uint32_t* dst_words) {
    const uint32_t words = (256u * bpw) / 32u;
    std::fill(dst_words, dst_words + words, 0u);
    const uint32_t val_mask = (1u << bpw) - 1u;
    const uint32_t ring_bits = 256u * bpw;
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t v = static_cast<uint32_t>(states[i]) & val_mask;
        const uint32_t bit0 = i * bpw;
        for (uint32_t b = 0u; b < bpw; ++b) {
            if ((v >> b) & 1u) {
                const uint32_t pos = (bit0 + b) % ring_bits;
                dst_words[pos >> 5] |= (1u << (pos & 31u));
            }
        }
    }
}

uint32_t naive_read_ring_state16(const uint32_t* ring, uint32_t bpw, uint32_t idx) {
    const uint32_t ring_bits = 256u * bpw;
    const uint32_t bit0 = idx * bpw;
    uint32_t state = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t pos = (bit0 + b) % ring_bits;
        const uint32_t bit = (ring[pos >> 5] >> (pos & 31u)) & 1u;
        state |= (bit << b);
    }
    return state;
}

// Exact mirror of lm_head_tiered_654_1dispatch_kernel's per-lane ring decode
void kernel_extract_8_states(const uint32_t* ring, uint32_t bpw, uint32_t lane, uint32_t s[8]) {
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
        const uint32_t lo = cpu_alignbit(u1, u0, sh);
        const uint32_t hi = cpu_alignbit(u2, u1, sh);
        const uint32_t m18 = cpu_alignbit(hi, lo, 18u);
        const uint32_t m36 = hi >> 4u;
        s[0] = lo & 0xFFFFu;
        s[1] = cpu_ubfe(lo, 6u, 16u);
        s[2] = cpu_ubfe(lo, 12u, 16u);
        s[3] = m18 & 0xFFFFu;
        s[4] = cpu_ubfe(m18, 6u, 16u);
        s[5] = cpu_ubfe(m18, 12u, 16u);
        s[6] = m36 & 0xFFFFu;
        s[7] = cpu_ubfe(hi, 10u, 16u);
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
        const uint32_t lo = cpu_alignbit(u1, u0, sh);
        const uint32_t hi = cpu_alignbit(u2, u1, sh);
        const uint32_t m20 = cpu_alignbit(hi, lo, 20u);
        s[0] = lo & 0xFFFFu;
        s[1] = cpu_ubfe(lo, 5u, 16u);
        s[2] = cpu_ubfe(lo, 10u, 16u);
        s[3] = cpu_ubfe(lo, 15u, 16u);
        s[4] = m20 & 0xFFFFu;
        s[5] = cpu_ubfe(m20, 5u, 16u);
        s[6] = cpu_ubfe(m20, 10u, 16u);
        s[7] = cpu_ubfe(m20, 15u, 16u);
    } else {
        uint32_t my_ring[33];
        std::copy(ring, ring + 32, my_ring);
        my_ring[32] = ring[0];
        const uint32_t u0 = my_ring[lane];
        const uint32_t u1 = my_ring[lane + 1u];
        const uint32_t m16 = cpu_alignbit(u1, u0, 16u);
        s[0] = u0 & 0xFFFFu;
        s[1] = cpu_ubfe(u0, 4u, 16u);
        s[2] = cpu_ubfe(u0, 8u, 16u);
        s[3] = cpu_ubfe(u0, 12u, 16u);
        s[4] = m16 & 0xFFFFu;
        s[5] = cpu_ubfe(m16, 4u, 16u);
        s[6] = cpu_ubfe(m16, 8u, 16u);
        s[7] = cpu_ubfe(m16, 12u, 16u);
    }
}

// ----------------------------------------------------------------------------
// Exact CPU Mirrors of K1s_int8 sudot4 & wmma_iu8 HIP Kernels
// ----------------------------------------------------------------------------
void cpu_k1s_int8_sudot4_mirror(const K1sSudot4Params& p) {
    CHECK(validate_k1s_sudot4_params(p));
    for (uint32_t m = 0u; m < p.M; ++m) {
        const int32_t* s_row = p.s_q8 + static_cast<size_t>(m) * kK1sPackedI32PerRow;
        const float* sc_row = p.s_scales + static_cast<size_t>(m) * kK1sNumGroups;
        std::array<float, kK1sNumGroups> sg{};
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            sg[g] = sc_row[g] * ((g < kK1sSlot0Groups) ? p.alpha_0 : 1.0f);
        }

        const size_t m_off = static_cast<size_t>(m) * p.N_out;
        for (uint32_t n_base = 0u; n_base < p.N_out; n_base += kK1sSudot4ColsPerWg) {
            std::array<float, 128> base_blk{};
            for (uint32_t i = 0u; i < 128u; ++i) {
                base_blk[i] = p.acc_base_in[m_off + n_base + i];
            }
            li8::wht128_inplace(base_blk.data());

            for (uint32_t i = 0u; i < 128u; ++i) {
                const uint32_t row = n_base + i;
                const int32_t* brow = p.B_q8 + static_cast<size_t>(row) * kK1sPackedI32PerRow;
                const uint16_t* bsc = p.B_scales_f16 + static_cast<size_t>(row) * kK1sNumGroups;
                float acc = 0.0f;
                for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
                    int32_t idot = 0;
                    for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                        idot = li8::sudot4_i8x4(brow[g * 8u + w], s_row[g * 8u + w], idot);
                    }
                    acc = std::fma(static_cast<float>(idot), li8::f16_bits_to_f32(bsc[g]) * sg[g], acc);
                }
                if (p.use_dual_hi != 0u) {
                    int32_t idot_lo = 0;
                    const int32_t* blr = p.B_lo_q8 + static_cast<size_t>(row) * kK1sPackedI32PerGroup;
                    for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                        idot_lo = li8::sudot4_i8x4(blr[w], s_row[w], idot_lo);
                    }
                    acc = std::fma(static_cast<float>(idot_lo),
                                   li8::f16_bits_to_f32(p.B_lo_sc_f16[row]) * sg[0], acc);
                }
                const float svh_val = li8::f16_bits_to_f32(p.svh_f16[row]);
                p.y_out[m_off + row] = std::fma(base_blk[i], svh_val, acc);
            }
        }
    }
}

// Mirrors exact RDNA3 Wave32 WMMA 16x16x16 lane mapping:
//   row16 = lane & 15, half_w = lane >> 4, C[2*i + half_w, row16] = dot(fa[m], fb[n])
void cpu_k1s_int8_wmma_iu8_mirror(const K1sWmmaIu8Params& p) {
    CHECK(validate_k1s_wmma_iu8_params(p));
    for (uint32_t n_base = 0u; n_base < p.N_out; n_base += kK1sWmmaTileN) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t row16 = lane & 15u;
            const uint32_t half_w = lane >> 4;
            const uint32_t col = n_base + row16;

            std::array<float, 8> acc_f{};
            for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
                const float slot_gain = (g < kK1sSlot0Groups) ? p.alpha_0 : 1.0f;
                // Simulate 16x16x16 x 2 K-tiles exact INT32 matrix multiply
                std::array<int32_t, 8> iacc{};
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t w_off = g * 8u + sub * 4u;
                    const int32_t* bp = p.B_q8 + static_cast<size_t>(col) * kK1sPackedI32PerRow + w_off;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t m = i * 2u + half_w;
                        if (m < p.M) {
                            const int32_t* sp = p.s_q8 + static_cast<size_t>(m) * kK1sPackedI32PerRow + w_off;
                            int32_t dot = 0;
                            for (uint32_t w = 0u; w < 4u; ++w) {
                                dot = li8::sudot4_i8x4(sp[w], bp[w], dot);
                            }
                            iacc[i] += dot;
                        }
                    }
                }
                const float b_sc = li8::f16_bits_to_f32(
                    p.B_scales_f16[static_cast<size_t>(col) * kK1sNumGroups + g]);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t m = i * 2u + half_w;
                    if (m < p.M) {
                        const float s_sc =
                            p.s_scales[static_cast<size_t>(m) * kK1sNumGroups + g] * slot_gain;
                        acc_f[i] = std::fma(static_cast<float>(iacc[i]), b_sc * s_sc, acc_f[i]);
                    }
                }
            }

            const bool has_svh = (p.svh_f16 != nullptr);
            const float svh_val = has_svh ? li8::f16_bits_to_f32(p.svh_f16[col]) : 1.0f;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t m = i * 2u + half_w;
                if (m < p.M) {
                    const size_t idx = static_cast<size_t>(m) * p.N_out + col;
                    const float base_val = p.acc_base_mat[idx];
                    p.y_out[idx] = has_svh ? std::fma(base_val, svh_val, acc_f[i])
                                           : (base_val + acc_f[i]);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 1: Contracts, Validation & Non-HIP Stubs
// ----------------------------------------------------------------------------
void test_contracts_and_validation() {
    CHECK(kK1sTotalRank == 160u);
    CHECK(kK1sNumGroups == 5u);
    CHECK(kK1sGroupSize == 32u);
    CHECK(kLmHeadVocabSize == bp::kVocabSize);
    CHECK(kLmHeadTotalWgs == bp::kTotalWgs);
    CHECK(kLmHeadRowsPerWg == bp::kRowsPerWg);
    CHECK(kMaxVgprTarget == 96u);

    float dummy_f = 0.0f;
    uint16_t dummy_u16 = 0u;
    int32_t dummy_i32 = 0;
    uint32_t dummy_u32 = 0u;

    K1sSudot4Params sp{};
    sp.acc_base_in = &dummy_f;
    sp.svh_f16 = &dummy_u16;
    sp.s_q8 = &dummy_i32;
    sp.s_scales = &dummy_f;
    sp.B_q8 = &dummy_i32;
    sp.B_scales_f16 = &dummy_u16;
    sp.y_out = &dummy_f;
    sp.N_out = 128u;
    sp.M = 1u;
    sp.alpha_0 = 1.0f;
    sp.use_dual_hi = 0u;
    CHECK(validate_k1s_sudot4_params(sp));
    CHECK(!launch_k1s_int8_sudot4(sp)); // CPU-only stub

    sp.M = 4u;
    sp.alpha_0 = 0.0f;
    CHECK(validate_k1s_sudot4_params(sp));
    sp.alpha_0 = 1.15f;
    CHECK(validate_k1s_sudot4_params(sp));
    sp.alpha_0 = 1.16f;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.alpha_0 = -0.01f;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.alpha_0 = std::numeric_limits<float>::quiet_NaN();
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.alpha_0 = 1.0f;
    sp.M = 0u;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.M = 5u;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.M = 2u;
    sp.N_out = 64u;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.N_out = 128u;
    sp.use_dual_hi = 1u;
    CHECK(!validate_k1s_sudot4_params(sp));
    sp.B_lo_q8 = &dummy_i32;
    sp.B_lo_sc_f16 = &dummy_u16;
    CHECK(validate_k1s_sudot4_params(sp));
    sp.use_dual_hi = 2u;
    CHECK(!validate_k1s_sudot4_params(sp));

    K1sWmmaIu8Params wp{};
    wp.acc_base_mat = &dummy_f;
    wp.s_q8 = &dummy_i32;
    wp.s_scales = &dummy_f;
    wp.B_q8 = &dummy_i32;
    wp.B_scales_f16 = &dummy_u16;
    wp.y_out = &dummy_f;
    wp.N_out = 128u;
    wp.M = 8u;
    wp.alpha_0 = 1.0f;
    CHECK(validate_k1s_wmma_iu8_params(wp));
    CHECK(!launch_k1s_int8_wmma_iu8(wp));
    wp.M = 16u;
    CHECK(validate_k1s_wmma_iu8_params(wp));
    wp.M = 7u;
    CHECK(!validate_k1s_wmma_iu8_params(wp));
    wp.M = 17u;
    CHECK(!validate_k1s_wmma_iu8_params(wp));
    wp.M = 12u;
    wp.N_out = 24u;
    CHECK(!validate_k1s_wmma_iu8_params(wp));

    LmHeadTiered654Params lp{};
    lp.h_in_f16 = &dummy_u16;
    lp.w6_buf = &dummy_u32;
    lp.w5_buf = &dummy_u32;
    lp.w4_buf = &dummy_u32;
    lp.row_sc = &dummy_f;
    lp.inv_perm = &dummy_u32;
    lp.logits = &dummy_f;
    lp.g6_end_wg = 230u;
    lp.g5_end_wg = 922u;
    CHECK(validate_lm_head_tiered_654_params(lp));
    CHECK(!launch_lm_head_tiered_654_1dispatch(lp));
    lp.g6_end_wg = 923u;
    CHECK(!validate_lm_head_tiered_654_params(lp));
    lp.g6_end_wg = 230u;
    lp.g5_end_wg = 1153u;
    CHECK(!validate_lm_head_tiered_654_params(lp));
    lp.g5_end_wg = 1152u;
    lp.w4_buf = nullptr;
    CHECK(validate_lm_head_tiered_654_params(lp)); // 0 Tier-4 WGs -> null ok
    lp.g5_end_wg = 922u;
    CHECK(!validate_lm_head_tiered_654_params(lp));

    std::printf("[PASS] test_contracts_and_validation\n");
}

// ----------------------------------------------------------------------------
// Test 2: Exhaustive EXL3 mul1 Codebook Verification (all 65,536 states)
// ----------------------------------------------------------------------------
void test_exl3_mul1_exhaustive() {
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    for (uint32_t s = 0u; s < 65536u; ++s) {
        const float v = cpu_decode_mul1_f32(s);
        CHECK(std::isfinite(v));
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;

        // Cross-check against direct byte-sum formula (mcg_codebook.cuh)
        const uint32_t x = s * 0x83DCD12Du;
        const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) +
                              ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
        const uint16_t h16 = static_cast<uint16_t>(0x6400u + bsum);
        const float expected = li8::f16_bits_to_f32(cpu_hfma_bits(h16, 0x1eeeu, 0xc931u));
        CHECK(std::bit_cast<uint32_t>(v) == std::bit_cast<uint32_t>(expected));
    }
    CHECK(min_v < -3.0f && min_v > -4.0f);
    CHECK(max_v > 3.0f && max_v < 4.0f);
    std::printf("[PASS] test_exl3_mul1_exhaustive (65536 states, range=[%.4f, %.4f])\n", min_v, max_v);
}

// ----------------------------------------------------------------------------
// Test 3: 1-Dispatch 6/5/4 bpw Tiered lm_head Ring Extraction & inv_perm Parity
// ----------------------------------------------------------------------------
void test_lm_head_tiered_654_parity() {
    std::mt19937 rng(20261224u);
    std::uniform_int_distribution<uint32_t> u16_dist(0u, 65535u);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    // Build full 147,456-vocab tiered layout using Gemini20_60_20 (g6=230, g5_end=922)
    auto layout = bp::LmHeadTieredLayout::from_preset(bp::LmHeadPreset::Gemini20_60_20, 1000u);
    CHECK(layout.g6_end_wg() == 230u);
    CHECK(layout.g5_end_wg() == 922u);
    CHECK(layout.total_wgs() == 1152u);

    std::vector<float> importance(bp::kVocabSize);
    for (uint32_t t = 0u; t < bp::kVocabSize; ++t) {
        importance[t] = std::fabs(f_dist(rng)) + (t < 2000u ? 10.0f : 0.0f);
    }
    layout.build_permutation(importance, 1000u);
    CHECK(layout.verify_bijection());
    CHECK(layout.all_special_tokens_in_tier6(1000u));

    // Also verify Opus50_0_50 (g6=576, g5_end=576 -> 0 Tier-5 WGs) and Aggressive12_38_50
    const auto opus = bp::LmHeadTieredLayout::from_preset(bp::LmHeadPreset::Opus50_0_50, 1000u);
    CHECK(opus.g6_end_wg() == 576u && opus.g5_end_wg() == 576u && opus.g4_wg() == 576u);
    const auto agg = bp::LmHeadTieredLayout::from_preset(bp::LmHeadPreset::Aggressive12_38_50, 1000u);
    CHECK(agg.g6_end_wg() == 138u && agg.g5_end_wg() == 576u && agg.g4_wg() == 576u);

    // Confirm exact bit extraction across ALL 32 lanes and ALL 3 tiers (6/5/4 bpw)
    // including explicit check that Tier-6 m36 = hi >> 4u fixes K1s_int8.cl's alignbit bug!
    int bug_caught_count = 0;
    for (uint32_t bpw : {6u, 5u, 4u}) {
        const uint32_t words = (256u * bpw) / 32u;
        std::vector<uint32_t> ring(words);
        uint16_t raw_states[256];
        for (int trial = 0; trial < 16; ++trial) {
            for (int i = 0; i < 256; ++i) {
                raw_states[i] = static_cast<uint16_t>(u16_dist(rng));
            }
            pack_ring_states(raw_states, bpw, ring.data());

            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t k_states[8];
                kernel_extract_8_states(ring.data(), bpw, lane, k_states);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t expected = naive_read_ring_state16(ring.data(), bpw, lane * 8u + k);
                    CHECK(k_states[k] == expected);
                    if (bpw == 6u && k == 6u) {
                        const uint32_t bit0 = lane * 48u;
                        const uint32_t idx0 = bit0 >> 5;
                        const uint32_t sh = bit0 & 31u;
                        uint32_t my_ring[49];
                        std::copy(ring.begin(), ring.end(), my_ring);
                        my_ring[48] = ring[0];
                        const uint32_t lo = cpu_alignbit(my_ring[idx0 + 1u], my_ring[idx0], sh);
                        const uint32_t hi = cpu_alignbit(my_ring[idx0 + 2u], my_ring[idx0 + 1u], sh);
                        const uint32_t buggy_m36 = cpu_alignbit(hi, lo, 4u) & 0xFFFFu;
                        if (buggy_m36 != expected) {
                            ++bug_caught_count;
                        }
                    }
                }
            }
        }
    }
    CHECK(bug_caught_count > 100);

    // Full-row GEMV parity across representative boundary WGs (6/5/4 tiers) + inv_perm scatter
    std::vector<uint16_t> h_in_f16(kLmHeadHiddenDim);
    for (uint32_t i = 0u; i < kLmHeadHiddenDim; ++i) {
        h_in_f16[i] = li8::f32_to_f16_bits(f_dist(rng) * 0.25f);
    }

    const uint32_t g6 = layout.g6_end_wg();
    const uint32_t g5 = layout.g5_end_wg();
    const std::array<uint32_t, 7> test_wgs = {0u, g6 - 1u, g6, g5 - 1u, g5, 1000u, 1151u};

    std::vector<float> logits_kernel(kLmHeadVocabSize, -9999.0f);
    std::vector<float> logits_naive(kLmHeadVocabSize, -9999.0f);
    std::vector<uint8_t> written(kLmHeadVocabSize, 0u);
    const auto& inv_perm = layout.inv_perm();

    double max_abs_err = 0.0;
    for (uint32_t wg_id : test_wgs) {
        const bp::LmHeadTier tier = layout.tier_for_wg(wg_id);
        const uint32_t bpw = static_cast<uint32_t>(tier);
        const uint32_t words = (256u * bpw) / 32u;
        std::vector<uint32_t> ring(words);
        uint16_t raw_states[256];

        // Check 4 rows per WG (one per wave, covering wave 0..3)
        for (uint32_t wave = 0u; wave < kLmHeadWavesPerWg; ++wave) {
            const uint32_t srow = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;
            const float rsc = 0.5f + 0.01f * static_cast<float>(wave + (wg_id & 7u));

            std::array<float, 32> lane_acc{};
            double naive_acc = 0.0;

            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                for (int i = 0; i < 256; ++i) {
                    raw_states[i] = static_cast<uint16_t>(u16_dist(rng));
                }
                pack_ring_states(raw_states, bpw, ring.data());

                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    uint32_t s[8];
                    kernel_extract_8_states(ring.data(), bpw, lane, s);
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint32_t h_idx = r * 256u + lane * 8u + k;
                        const float hv = li8::f16_bits_to_f32(h_in_f16[h_idx]);
                        lane_acc[lane] = std::fma(cpu_decode_mul1_f32(s[k]), hv, lane_acc[lane]);
                    }
                }
                for (uint32_t i = 0u; i < 256u; ++i) {
                    const uint32_t st = naive_read_ring_state16(ring.data(), bpw, i);
                    const double hv = static_cast<double>(li8::f16_bits_to_f32(h_in_f16[r * 256u + i]));
                    naive_acc += static_cast<double>(cpu_decode_mul1_f32(st)) * hv;
                }
            }

            const float reduced = cpu_wave32_sum_reduce(lane_acc);
            const uint32_t orig_id = inv_perm[srow];
            CHECK(orig_id < kLmHeadVocabSize);
            CHECK(written[orig_id] == 0u);
            written[orig_id] = 1u;

            logits_kernel[orig_id] = reduced * rsc;
            logits_naive[orig_id] = static_cast<float>(naive_acc * static_cast<double>(rsc));
            max_abs_err = std::max(
                max_abs_err,
                std::fabs(static_cast<double>(logits_kernel[orig_id] - logits_naive[orig_id])));
        }
    }
    CHECK(max_abs_err < 1e-4);

    // Full inv_perm bijection scatter test (every 147,456 vocab entry written exactly once)
    std::vector<uint32_t> scatter_hits(kLmHeadVocabSize, 0u);
    for (uint32_t srow = 0u; srow < kLmHeadVocabSize; ++srow) {
        scatter_hits[inv_perm[srow]] += 1u;
    }
    const bool all_once = std::all_of(scatter_hits.begin(), scatter_hits.end(),
                                      [](uint32_t c) { return c == 1u; });
    CHECK(all_once);

    std::printf("[PASS] test_lm_head_tiered_654_parity (max_err=%.3e, tier6_fix_verified=%d)\n",
                max_abs_err, bug_caught_count);
}

// ----------------------------------------------------------------------------
// Helper to Build Deterministic K1s_int8 Test Buffers
// ----------------------------------------------------------------------------
struct K1sTestFixture {
    uint32_t M = 16u;
    uint32_t N_out = 256u;
    std::vector<float> acc_base_in;
    std::vector<uint16_t> svh_f16;
    std::vector<int8_t> s_q8_i8;
    std::vector<int32_t> s_q8_packed;
    std::vector<float> s_scales;
    std::vector<int8_t> B_q8_i8;
    std::vector<int32_t> B_q8_packed;
    std::vector<uint16_t> B_scales_f16;
    std::vector<int8_t> B_lo_q8_i8;
    std::vector<int32_t> B_lo_q8_packed;
    std::vector<uint16_t> B_lo_sc_f16;
};

K1sTestFixture make_k1s_fixture(uint32_t M, uint32_t N_out, uint32_t seed) {
    K1sTestFixture fx;
    fx.M = M;
    fx.N_out = N_out;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q8_dist(-127, 127);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.05f);

    fx.acc_base_in.resize(static_cast<size_t>(M) * N_out);
    for (float& v : fx.acc_base_in) v = f_dist(rng);

    fx.svh_f16.resize(N_out);
    for (uint16_t& h : fx.svh_f16) h = li8::f32_to_f16_bits(0.25f + 0.75f * std::fabs(f_dist(rng)));

    fx.s_q8_i8.resize(static_cast<size_t>(M) * kK1sTotalRank);
    fx.s_q8_packed.resize(static_cast<size_t>(M) * kK1sPackedI32PerRow);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t r = 0u; r < kK1sTotalRank; ++r) {
            fx.s_q8_i8[static_cast<size_t>(m) * kK1sTotalRank + r] = static_cast<int8_t>(q8_dist(rng));
        }
        for (uint32_t w = 0u; w < kK1sPackedI32PerRow; ++w) {
            const size_t off = static_cast<size_t>(m) * kK1sTotalRank + w * 4u;
            fx.s_q8_packed[static_cast<size_t>(m) * kK1sPackedI32PerRow + w] =
                li8::pack_i8x4_le(fx.s_q8_i8[off], fx.s_q8_i8[off + 1],
                                  fx.s_q8_i8[off + 2], fx.s_q8_i8[off + 3]);
        }
    }

    fx.s_scales.resize(static_cast<size_t>(M) * kK1sNumGroups);
    for (float& v : fx.s_scales) v = sc_dist(rng);

    fx.B_q8_i8.resize(static_cast<size_t>(N_out) * kK1sTotalRank);
    fx.B_q8_packed.resize(static_cast<size_t>(N_out) * kK1sPackedI32PerRow);
    fx.B_lo_q8_i8.resize(static_cast<size_t>(N_out) * kK1sGroupSize);
    fx.B_lo_q8_packed.resize(static_cast<size_t>(N_out) * kK1sPackedI32PerGroup);
    fx.B_scales_f16.resize(static_cast<size_t>(N_out) * kK1sNumGroups);
    fx.B_lo_sc_f16.resize(N_out);

    for (uint32_t n = 0u; n < N_out; ++n) {
        for (uint32_t r = 0u; r < kK1sTotalRank; ++r) {
            fx.B_q8_i8[static_cast<size_t>(n) * kK1sTotalRank + r] = static_cast<int8_t>(q8_dist(rng));
        }
        for (uint32_t w = 0u; w < kK1sPackedI32PerRow; ++w) {
            const size_t off = static_cast<size_t>(n) * kK1sTotalRank + w * 4u;
            fx.B_q8_packed[static_cast<size_t>(n) * kK1sPackedI32PerRow + w] =
                li8::pack_i8x4_le(fx.B_q8_i8[off], fx.B_q8_i8[off + 1],
                                  fx.B_q8_i8[off + 2], fx.B_q8_i8[off + 3]);
        }
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            fx.B_scales_f16[static_cast<size_t>(n) * kK1sNumGroups + g] =
                li8::f32_to_f16_bits(sc_dist(rng));
        }
        for (uint32_t r = 0u; r < kK1sGroupSize; ++r) {
            fx.B_lo_q8_i8[static_cast<size_t>(n) * kK1sGroupSize + r] = static_cast<int8_t>(q8_dist(rng));
        }
        for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
            const size_t off = static_cast<size_t>(n) * kK1sGroupSize + w * 4u;
            fx.B_lo_q8_packed[static_cast<size_t>(n) * kK1sPackedI32PerGroup + w] =
                li8::pack_i8x4_le(fx.B_lo_q8_i8[off], fx.B_lo_q8_i8[off + 1],
                                  fx.B_lo_q8_i8[off + 2], fx.B_lo_q8_i8[off + 3]);
        }
        fx.B_lo_sc_f16[n] = li8::f32_to_f16_bits(sc_dist(rng) * 0.05f);
    }
    return fx;
}

std::vector<float> compute_post_wht_base(const K1sTestFixture& fx) {
    std::vector<float> out(static_cast<size_t>(fx.M) * fx.N_out);
    for (uint32_t m = 0u; m < fx.M; ++m) {
        const size_t m_off = static_cast<size_t>(m) * fx.N_out;
        for (uint32_t n_base = 0u; n_base < fx.N_out; n_base += 128u) {
            std::array<float, 128> blk{};
            for (uint32_t i = 0u; i < 128u; ++i) blk[i] = fx.acc_base_in[m_off + n_base + i];
            li8::wht128_inplace(blk.data());
            for (uint32_t i = 0u; i < 128u; ++i) out[m_off + n_base + i] = blk[i];
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// Test 4: K1s_int8 sudot4 (M=1..4) Bit-Exact Parity vs nemochonk_lora_int8.hpp
// ----------------------------------------------------------------------------
void test_k1s_sudot4_parity() {
    auto fx = make_k1s_fixture(4u, 256u, 1337u);
    std::vector<float> y_mirror(static_cast<size_t>(fx.M) * fx.N_out);
    std::vector<float> y_ref(static_cast<size_t>(fx.M) * fx.N_out);

    for (uint32_t dual_hi : {0u, 1u}) {
        for (uint32_t M = 1u; M <= 4u; ++M) {
            const float alpha_0 = (M == 1u) ? 0.0f : (M == 2u ? 0.65f : (M == 3u ? 1.0f : 1.15f));
            K1sSudot4Params p{};
            p.acc_base_in = fx.acc_base_in.data();
            p.svh_f16 = fx.svh_f16.data();
            p.s_q8 = fx.s_q8_packed.data();
            p.s_scales = fx.s_scales.data();
            p.B_q8 = fx.B_q8_packed.data();
            p.B_scales_f16 = fx.B_scales_f16.data();
            p.B_lo_q8 = dual_hi ? fx.B_lo_q8_packed.data() : nullptr;
            p.B_lo_sc_f16 = dual_hi ? fx.B_lo_sc_f16.data() : nullptr;
            p.y_out = y_mirror.data();
            p.N_out = fx.N_out;
            p.M = M;
            p.alpha_0 = alpha_0;
            p.use_dual_hi = dual_hi;
            cpu_k1s_int8_sudot4_mirror(p);

            for (uint32_t m = 0u; m < M; ++m) {
                const bool ok = li8::k1s_int8_fused_3slot_cpu_ref(
                    fx.acc_base_in.data() + static_cast<size_t>(m) * fx.N_out,
                    fx.svh_f16.data(),
                    fx.s_q8_i8.data() + static_cast<size_t>(m) * kK1sTotalRank,
                    fx.s_scales.data() + static_cast<size_t>(m) * kK1sNumGroups,
                    fx.B_q8_i8.data(),
                    fx.B_scales_f16.data(),
                    static_cast<int64_t>(fx.N_out),
                    alpha_0,
                    y_ref.data() + static_cast<size_t>(m) * fx.N_out,
                    dual_hi != 0u,
                    dual_hi ? fx.B_lo_q8_i8.data() : nullptr,
                    dual_hi ? fx.B_lo_sc_f16.data() : nullptr);
                CHECK(ok);
            }

            const size_t n_elem = static_cast<size_t>(M) * fx.N_out;
            for (size_t i = 0; i < n_elem; ++i) {
                CHECK(std::bit_cast<uint32_t>(y_mirror[i]) == std::bit_cast<uint32_t>(y_ref[i]));
            }
        }
    }

    // Also test end-to-end GaugeBalancedWht32Int8 quantizer -> K1s_int8 sudot4 accuracy
    {
        constexpr int64_t d_in = 128, d_out = 128, r = 160;
        std::mt19937 rng(4242u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> A(static_cast<size_t>(r * d_in));
        std::vector<float> B(static_cast<size_t>(d_out * r));
        std::vector<float> x(static_cast<size_t>(d_in));
        for (float& v : A) v = nd(rng);
        for (float& v : B) v = nd(rng);
        for (float& v : x) v = nd(rng) * 10.0f;

        li8::QuantizeOptions qopts{};
        qopts.mode = li8::QuantMode::GaugeBalancedWht32Int8;
        qopts.group_size = 32;
        qopts.use_f16_b_scales = true;
        li8::QuantizedLoraPair qp;
        std::string err;
        CHECK(li8::quantize_adapter_pair_int8(A.data(), B.data(), r, d_in, d_out, qopts, qp, &err));

        // Exact FP32 LoRA delta: y_exact = B @ (A @ x)
        std::vector<float> s_exact(static_cast<size_t>(r), 0.0f);
        for (int64_t j = 0; j < r; ++j) {
            for (int64_t i = 0; i < d_in; ++i) s_exact[j] += A[j * d_in + i] * x[i];
        }
        std::vector<float> y_exact(static_cast<size_t>(d_out), 0.0f);
        for (int64_t o = 0; o < d_out; ++o) {
            for (int64_t j = 0; j < r; ++j) y_exact[o] += B[o * r + j] * s_exact[j];
        }

        // Quantized K1s s = A_eff @ x
        std::vector<float> s_eff(static_cast<size_t>(r), 0.0f);
        for (int64_t j = 0; j < r; ++j) {
            for (int64_t i = 0; i < d_in; ++i) s_eff[j] += qp.a_eff_f32[j * d_in + i] * x[i];
        }
        std::vector<int8_t> s_q8;
        std::vector<float> s_sc;
        li8::quantize_s_group_int8(s_eff.data(), 1, r, 32, s_q8, s_sc);

        std::vector<float> zero_base(static_cast<size_t>(d_out), 0.0f);
        std::vector<uint16_t> ones_svh(static_cast<size_t>(d_out), li8::f32_to_f16_bits(1.0f));
        std::vector<float> y_q8(static_cast<size_t>(d_out), 0.0f);
        CHECK(li8::k1s_int8_fused_3slot_cpu_ref(
            zero_base.data(), ones_svh.data(), s_q8.data(), s_sc.data(),
            qp.b_q8.data(), qp.b_scales_f16.data(), d_out, 1.0f, y_q8.data()));

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int64_t o = 0; o < d_out; ++o) {
            dot += static_cast<double>(y_exact[o]) * static_cast<double>(y_q8[o]);
            n1 += static_cast<double>(y_exact[o]) * static_cast<double>(y_exact[o]);
            n2 += static_cast<double>(y_q8[o]) * static_cast<double>(y_q8[o]);
        }
        const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
        CHECK(cos_sim > 0.999);
    }

    std::printf("[PASS] test_k1s_sudot4_parity (M=1..4, dual_hi=0/1, 0-ULP + cos>0.999)\n");
}

// ----------------------------------------------------------------------------
// Test 5: K1s_int8 wmma_iu8 (M=8..16) Bit-Exact Parity & Cross-Kernel Match
// ----------------------------------------------------------------------------
void test_k1s_wmma_iu8_parity() {
    auto fx = make_k1s_fixture(16u, 256u, 9001u);
    auto post_wht = compute_post_wht_base(fx);

    for (uint32_t M : {8u, 12u, 15u, 16u}) {
        const float alpha_0 = (M == 8u) ? 0.0f : (M == 12u ? 0.73f : (M == 15u ? 1.0f : 1.15f));
        std::vector<float> y_wmma_svh(static_cast<size_t>(M) * fx.N_out);
        std::vector<float> y_wmma_nosvh(static_cast<size_t>(M) * fx.N_out);
        std::vector<float> y_sudot_ref(static_cast<size_t>(M) * fx.N_out);
        std::vector<float> prescaled_base(static_cast<size_t>(M) * fx.N_out);

        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < fx.N_out; ++n) {
                const size_t idx = static_cast<size_t>(m) * fx.N_out + n;
                prescaled_base[idx] = post_wht[idx] * li8::f16_bits_to_f32(fx.svh_f16[n]);
            }
        }

        // WMMA with fused svh_f16
        K1sWmmaIu8Params wp1{};
        wp1.acc_base_mat = post_wht.data();
        wp1.svh_f16 = fx.svh_f16.data();
        wp1.s_q8 = fx.s_q8_packed.data();
        wp1.s_scales = fx.s_scales.data();
        wp1.B_q8 = fx.B_q8_packed.data();
        wp1.B_scales_f16 = fx.B_scales_f16.data();
        wp1.y_out = y_wmma_svh.data();
        wp1.N_out = fx.N_out;
        wp1.M = M;
        wp1.alpha_0 = alpha_0;
        cpu_k1s_int8_wmma_iu8_mirror(wp1);

        // WMMA with pre-scaled acc_base_mat (svh_f16 == nullptr)
        K1sWmmaIu8Params wp2 = wp1;
        wp2.acc_base_mat = prescaled_base.data();
        wp2.svh_f16 = nullptr;
        wp2.y_out = y_wmma_nosvh.data();
        cpu_k1s_int8_wmma_iu8_mirror(wp2);

        // Compare against sudot4 reference across every (m, n)
        for (uint32_t m = 0u; m < M; ++m) {
            const bool ok = li8::k1s_int8_fused_3slot_cpu_ref(
                fx.acc_base_in.data() + static_cast<size_t>(m) * fx.N_out,
                fx.svh_f16.data(),
                fx.s_q8_i8.data() + static_cast<size_t>(m) * kK1sTotalRank,
                fx.s_scales.data() + static_cast<size_t>(m) * kK1sNumGroups,
                fx.B_q8_i8.data(),
                fx.B_scales_f16.data(),
                static_cast<int64_t>(fx.N_out),
                alpha_0,
                y_sudot_ref.data() + static_cast<size_t>(m) * fx.N_out);
            CHECK(ok);
        }

        const size_t total = static_cast<size_t>(M) * fx.N_out;
        double max_svh_diff = 0.0;
        double max_nosvh_diff = 0.0;
        for (size_t i = 0; i < total; ++i) {
            CHECK(std::bit_cast<uint32_t>(y_wmma_svh[i]) == std::bit_cast<uint32_t>(y_sudot_ref[i]));
            const double d_svh = std::fabs(static_cast<double>(y_wmma_svh[i] - y_sudot_ref[i]));
            const double d_nosvh = std::fabs(static_cast<double>(y_wmma_nosvh[i] - y_sudot_ref[i]));
            max_svh_diff = std::max(max_svh_diff, d_svh);
            max_nosvh_diff = std::max(max_nosvh_diff, d_nosvh);
            CHECK(d_nosvh <= 1e-5);
        }
        std::printf("    M=%u alpha_0=%.2f max_svh_diff=%.3e max_nosvh_diff=%.3e\n",
                    M, static_cast<double>(alpha_0), max_svh_diff, max_nosvh_diff);
    }

    std::printf("[PASS] test_k1s_wmma_iu8_parity (M=8,12,15,16, 0-ULP bit-exact vs sudot4 across all alpha_0!)\n");
}

// ----------------------------------------------------------------------------
// Test 6: 100x OP-Diag / svh Isolation Proof (0.0 LoRA Leakage!)
// ----------------------------------------------------------------------------
void test_opdiag_100x_isolation() {
    auto fx = make_k1s_fixture(16u, 256u, 7777u);
    auto post_wht = compute_post_wht_base(fx);

    std::vector<int32_t> zero_s(fx.s_q8_packed.size(), 0);
    std::vector<float> zero_sc(fx.s_scales.size(), 0.0f);

    std::mt19937 rng(5555u);
    std::uniform_real_distribution<float> sign_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> log_mag(-3.0f, 2.0f); // 1e-3 .. 100x

    // Reference baseline LoRA delta at svh == 1.0 (zero base isolates exact LoRA accumulator bits)
    std::vector<float> zero_base(static_cast<size_t>(16u) * fx.N_out, 0.0f);
    std::vector<uint16_t> svh_one(fx.N_out, li8::f32_to_f16_bits(1.0f));
    std::vector<float> ref_sudot_lora(static_cast<size_t>(4u) * fx.N_out);
    std::vector<float> ref_wmma_lora(static_cast<size_t>(16u) * fx.N_out);

    {
        std::vector<float> y_on(4u * fx.N_out), y_off(4u * fx.N_out);
        K1sSudot4Params p{zero_base.data(), svh_one.data(), fx.s_q8_packed.data(),
                          fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                          nullptr, nullptr, y_on.data(), fx.N_out, 4u, 0.85f, 0u};
        cpu_k1s_int8_sudot4_mirror(p);
        p.s_q8 = zero_s.data();
        p.s_scales = zero_sc.data();
        p.y_out = y_off.data();
        cpu_k1s_int8_sudot4_mirror(p);
        for (size_t i = 0; i < y_on.size(); ++i) ref_sudot_lora[i] = y_on[i] - y_off[i];
    }
    {
        std::vector<float> y_on(16u * fx.N_out), y_off(16u * fx.N_out);
        K1sWmmaIu8Params p{zero_base.data(), svh_one.data(), fx.s_q8_packed.data(),
                           fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                           y_on.data(), fx.N_out, 16u, 0.85f};
        cpu_k1s_int8_wmma_iu8_mirror(p);
        p.s_q8 = zero_s.data();
        p.s_scales = zero_sc.data();
        p.y_out = y_off.data();
        cpu_k1s_int8_wmma_iu8_mirror(p);
        for (size_t i = 0; i < y_on.size(); ++i) ref_wmma_lora[i] = y_on[i] - y_off[i];
    }

    // Check 100 adversarial svh vectors spanning [1e-3, 100x] and mixed signs
    std::vector<uint16_t> svh_trial(fx.N_out);
    std::vector<float> y_s_on(4u * fx.N_out), y_s_off(4u * fx.N_out);
    std::vector<float> y_w_on(16u * fx.N_out), y_w_off(16u * fx.N_out);

    for (int trial = 0; trial < 100; ++trial) {
        for (uint32_t n = 0u; n < fx.N_out; ++n) {
            const float mag = (trial == 99) ? 100.0f : std::pow(10.0f, log_mag(rng));
            const float sgn = (sign_dist(rng) >= 0.0f) ? 1.0f : -1.0f;
            svh_trial[n] = li8::f32_to_f16_bits(sgn * mag);
        }

        K1sSudot4Params ps{zero_base.data(), svh_trial.data(), fx.s_q8_packed.data(),
                           fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                           nullptr, nullptr, y_s_on.data(), fx.N_out, 4u, 0.85f, 0u};
        cpu_k1s_int8_sudot4_mirror(ps);
        ps.s_q8 = zero_s.data();
        ps.s_scales = zero_sc.data();
        ps.y_out = y_s_off.data();
        cpu_k1s_int8_sudot4_mirror(ps);

        for (size_t i = 0; i < y_s_on.size(); ++i) {
            const float lora = y_s_on[i] - y_s_off[i];
            CHECK(std::bit_cast<uint32_t>(lora) == std::bit_cast<uint32_t>(ref_sudot_lora[i]));
        }

        K1sWmmaIu8Params pw{zero_base.data(), svh_trial.data(), fx.s_q8_packed.data(),
                            fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                            y_w_on.data(), fx.N_out, 16u, 0.85f};
        cpu_k1s_int8_wmma_iu8_mirror(pw);
        pw.s_q8 = zero_s.data();
        pw.s_scales = zero_sc.data();
        pw.y_out = y_w_off.data();
        cpu_k1s_int8_wmma_iu8_mirror(pw);

        for (size_t i = 0; i < y_w_on.size(); ++i) {
            const float lora = y_w_on[i] - y_w_off[i];
            CHECK(std::bit_cast<uint32_t>(lora) == std::bit_cast<uint32_t>(ref_wmma_lora[i]));
        }
    }

    // Confirm non-zero base with 100x svh changes ONLY the base term, never the LoRA term
    // (exact check on y_with_base(svh=100) - y_base_only(svh=100) == ref_lora within fp32 rounding)
    std::vector<uint16_t> svh_100(fx.N_out, li8::f32_to_f16_bits(100.0f));
    std::vector<float> y_b_on(4u * fx.N_out), y_b_off(4u * fx.N_out);
    K1sSudot4Params pb{fx.acc_base_in.data(), svh_100.data(), fx.s_q8_packed.data(),
                       fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                       nullptr, nullptr, y_b_on.data(), fx.N_out, 4u, 0.85f, 0u};
    cpu_k1s_int8_sudot4_mirror(pb);
    pb.s_q8 = zero_s.data();
    pb.s_scales = zero_sc.data();
    pb.y_out = y_b_off.data();
    cpu_k1s_int8_sudot4_mirror(pb);
    double max_base_diff = 0.0;
    for (size_t i = 0; i < y_b_on.size(); ++i) {
        const float extracted = y_b_on[i] - y_b_off[i];
        max_base_diff = std::max(max_base_diff,
                                 std::fabs(static_cast<double>(extracted - ref_sudot_lora[i])));
    }
    std::vector<float> y_wb_on(16u * fx.N_out), y_wb_off(16u * fx.N_out);
    K1sWmmaIu8Params pwb{post_wht.data(), svh_100.data(), fx.s_q8_packed.data(),
                         fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                         y_wb_on.data(), fx.N_out, 16u, 0.85f};
    cpu_k1s_int8_wmma_iu8_mirror(pwb);
    pwb.s_q8 = zero_s.data();
    pwb.s_scales = zero_sc.data();
    pwb.y_out = y_wb_off.data();
    cpu_k1s_int8_wmma_iu8_mirror(pwb);
    for (size_t i = 0; i < y_wb_on.size(); ++i) {
        const float extracted = y_wb_on[i] - y_wb_off[i];
        max_base_diff = std::max(max_base_diff,
                                 std::fabs(static_cast<double>(extracted - ref_wmma_lora[i])));
    }
    CHECK(max_base_diff < 1e-4);

    std::printf("[PASS] test_opdiag_100x_isolation (100 svh trials, 0.0 exact LoRA leak, base_fp32_err=%.3e)\n",
                max_base_diff);
}

// ----------------------------------------------------------------------------
// Test 7: Live alpha_0 in [0, 1.15] Scaling (Slot 0 only; Slots 1 & 2 Untouched)
// ----------------------------------------------------------------------------
void test_alpha0_live_scaling() {
    auto fx = make_k1s_fixture(16u, 256u, 31415u);
    std::vector<float> zero_base(static_cast<size_t>(16u) * fx.N_out, 0.0f);
    std::vector<uint16_t> svh_one(fx.N_out, li8::f32_to_f16_bits(1.0f));

    // Zero out Slot 0 (groups 0..1) in a copy of s_scales to verify Slot 1+2 invariance
    std::vector<float> s_sc_no_slot0 = fx.s_scales;
    for (uint32_t m = 0u; m < 16u; ++m) {
        s_sc_no_slot0[static_cast<size_t>(m) * kK1sNumGroups + 0u] = 0.0f;
        s_sc_no_slot0[static_cast<size_t>(m) * kK1sNumGroups + 1u] = 0.0f;
    }

    const std::array<float, 6> alphas = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.15f};
    std::vector<float> y_s0(4u * fx.N_out), y_s1(4u * fx.N_out), y_s_nos0(4u * fx.N_out);
    std::vector<float> y_w0(16u * fx.N_out), y_w1(16u * fx.N_out), y_w_nos0(16u * fx.N_out);

    // sudot4 alpha_0 = 0 vs no-slot0
    K1sSudot4Params ps{zero_base.data(), svh_one.data(), fx.s_q8_packed.data(),
                       fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                       nullptr, nullptr, y_s0.data(), fx.N_out, 4u, 0.0f, 0u};
    cpu_k1s_int8_sudot4_mirror(ps);
    ps.alpha_0 = 1.0f;
    ps.y_out = y_s1.data();
    cpu_k1s_int8_sudot4_mirror(ps);
    ps.s_scales = s_sc_no_slot0.data();
    ps.y_out = y_s_nos0.data();
    cpu_k1s_int8_sudot4_mirror(ps);
    for (size_t i = 0; i < y_s0.size(); ++i) {
        CHECK(std::bit_cast<uint32_t>(y_s0[i]) == std::bit_cast<uint32_t>(y_s_nos0[i]));
    }

    // wmma_iu8 alpha_0 = 0 vs no-slot0
    K1sWmmaIu8Params pw{zero_base.data(), svh_one.data(), fx.s_q8_packed.data(),
                        fx.s_scales.data(), fx.B_q8_packed.data(), fx.B_scales_f16.data(),
                        y_w0.data(), fx.N_out, 16u, 0.0f};
    cpu_k1s_int8_wmma_iu8_mirror(pw);
    pw.alpha_0 = 1.0f;
    pw.y_out = y_w1.data();
    cpu_k1s_int8_wmma_iu8_mirror(pw);
    pw.s_scales = s_sc_no_slot0.data();
    pw.y_out = y_w_nos0.data();
    cpu_k1s_int8_wmma_iu8_mirror(pw);
    for (size_t i = 0; i < y_w0.size(); ++i) {
        CHECK(std::bit_cast<uint32_t>(y_w0[i]) == std::bit_cast<uint32_t>(y_w_nos0[i]));
    }

    // Linearity sweep across [0, 1.15]
    double max_lin_err = 0.0;
    std::vector<float> y_sa(4u * fx.N_out), y_wa(16u * fx.N_out);
    for (float a : alphas) {
        ps.s_scales = fx.s_scales.data();
        ps.alpha_0 = a;
        ps.y_out = y_sa.data();
        cpu_k1s_int8_sudot4_mirror(ps);
        for (size_t i = 0; i < y_sa.size(); ++i) {
            const double slot0_ref = static_cast<double>(y_s1[i] - y_s0[i]);
            const double slot0_got = static_cast<double>(y_sa[i] - y_s0[i]);
            max_lin_err = std::max(max_lin_err, std::fabs(slot0_got - static_cast<double>(a) * slot0_ref));
        }

        pw.s_scales = fx.s_scales.data();
        pw.alpha_0 = a;
        pw.y_out = y_wa.data();
        cpu_k1s_int8_wmma_iu8_mirror(pw);
        for (size_t i = 0; i < y_wa.size(); ++i) {
            const double slot0_ref = static_cast<double>(y_w1[i] - y_w0[i]);
            const double slot0_got = static_cast<double>(y_wa[i] - y_w0[i]);
            max_lin_err = std::max(max_lin_err, std::fabs(slot0_got - static_cast<double>(a) * slot0_ref));
        }
    }
    CHECK(max_lin_err < 1e-4);

    std::printf("[PASS] test_alpha0_live_scaling (alphas=[0..1.15], max_lin_err=%.3e)\n", max_lin_err);
}

// ----------------------------------------------------------------------------
// Test 8: Paket #7 P3 fused_dlc_gemv_lora_w32 CPU Reference & Coprime Pad
// ----------------------------------------------------------------------------
void test_fused_dlc_gemv_lora_cpu() {
    // 1. Coprime stride padding verification for Core-v6 strides {768, 2048, 3072, 4096}
    CHECK(kFusedDlcRowsPerWg == 2u);
    CHECK(kFusedDlcCoprimePadBytes == 128u);
    CHECK(kFusedDlcCoprimePadF4 == 8u);
    CHECK(kFusedDlcMaxVgprTarget == 32u);

    constexpr std::array<uint32_t, 4> kCoreV6Strides = {768u, 2048u, 3072u, 4096u};
    for (uint32_t s : kCoreV6Strides) {
        const uint32_t pad = coprime_stride_pad_bytes(s, 128u, 64u);
        CHECK(pad == 128u);
        const uint32_t padded_bytes = s + pad;
        CHECK((padded_bytes % 128u) == 0u);
        CHECK(std::gcd(padded_bytes / 128u, 64u) == 1u);
    }
    // Already-odd cache-line count (7 * 128 = 896 B) needs 0 B pad
    CHECK(coprime_stride_pad_bytes(896u, 128u, 64u) == 0u);

    // 2. Parameter validation & non-HIP stub check
    float dummy = 0.0f;
    FusedDlcGemvLoraParams vp{};
    vp.W_stream = &dummy;
    vp.x_in = &dummy;
    vp.y_out = &dummy;
    vp.M = 1u;
    vp.k_f4 = 1u;
    vp.k_stride_f4 = 1u;
    vp.lora_r = 0u;
    CHECK(validate_fused_dlc_gemv_lora_params(vp));
    CHECK(!launch_fused_dlc_gemv_lora_w32(vp)); // CPU-only stub
    vp.lora_r = 16u;
    CHECK(!validate_fused_dlc_gemv_lora_params(vp)); // null lora_z/lora_B
    vp.lora_z = &dummy;
    vp.lora_B = &dummy;
    CHECK(validate_fused_dlc_gemv_lora_params(vp));
    vp.k_stride_f4 = 0u;
    CHECK(!validate_fused_dlc_gemv_lora_params(vp)); // stride < k_f4

    // 3. Numerical parity vs FP64: (M=128, K=768, pad=+128B, r=32), odd M=127 tail, r=0
    std::mt19937 rng(20260723u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    constexpr uint32_t kK = 768u;
    constexpr uint32_t kKf4 = kK / 4u;
    constexpr uint32_t kPadF4 = kFusedDlcCoprimePadF4; // +128 B = +8 float4 = +32 floats
    constexpr uint32_t kStrideF4 = kKf4 + kPadF4;
    constexpr uint32_t kStrideF = kStrideF4 * 4u;
    constexpr uint32_t kR = 32u;

    struct Case {
        uint32_t M;
        uint32_t r;
        const char* name;
    };
    const std::array<Case, 3> cases = {{
        {128u, kR, "M=128,K=768,pad=+128B,r=32"},
        {127u, kR, "M=127(odd),K=768,pad=+128B,r=32"},
        {128u, 0u, "M=128,K=768,pad=+128B,r=0"},
    }};

    double worst_rel_l2 = 0.0;
    for (const auto& c : cases) {
        // Fill padding region with NaN sentinel to prove padding is never read
        std::vector<float> W(static_cast<size_t>(c.M) * kStrideF,
                             std::numeric_limits<float>::quiet_NaN());
        for (uint32_t row = 0u; row < c.M; ++row) {
            float* wrow = W.data() + static_cast<size_t>(row) * kStrideF;
            for (uint32_t k = 0u; k < kK; ++k) {
                wrow[k] = dist(rng);
            }
        }
        std::vector<float> x(kK);
        for (float& v : x) v = dist(rng);

        std::vector<float> z(c.r);
        std::vector<float> B(static_cast<size_t>(c.M) * c.r);
        for (float& v : z) v = dist(rng);
        for (float& v : B) v = dist(rng);

        std::vector<float> y(c.M, -9999.0f);
        FusedDlcGemvLoraParams p{};
        p.W_stream = W.data();
        p.x_in = x.data();
        p.lora_z = (c.r > 0u) ? z.data() : nullptr;
        p.lora_B = (c.r > 0u) ? B.data() : nullptr;
        p.y_out = y.data();
        p.M = c.M;
        p.k_f4 = kKf4;
        p.k_stride_f4 = kStrideF4;
        p.lora_r = c.r;

        CHECK(fused_dlc_gemv_lora_cpu_ref(p));

        double diff_sq = 0.0;
        double ref_sq = 0.0;
        double max_abs = 0.0;
        double max_rel = 0.0;
        for (uint32_t row = 0u; row < c.M; ++row) {
            CHECK(std::isfinite(y[row]));
            const float* wrow = W.data() + static_cast<size_t>(row) * kStrideF;
            double acc = 0.0;
            for (uint32_t k = 0u; k < kK; ++k) {
                acc += static_cast<double>(wrow[k]) * static_cast<double>(x[k]);
            }
            double e = 0.0;
            if (c.r > 0u) {
                const float* brow = B.data() + static_cast<size_t>(row) * c.r;
                for (uint32_t j = 0u; j < c.r; ++j) {
                    e += static_cast<double>(brow[j]) * static_cast<double>(z[j]);
                }
            }
            const double ref = acc + e;
            const double abs_err = std::fabs(static_cast<double>(y[row]) - ref);
            diff_sq += abs_err * abs_err;
            ref_sq += ref * ref;
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, abs_err / std::max(std::fabs(ref), 1.0));
        }
        const double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-6);
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        CHECK(rel_l2 < 1e-5);
        CHECK(max_rel < 1e-5);
        std::printf("    case %s: rel_l2=%.3e max_rel=%.3e max_abs=%.3e\n",
                    c.name, rel_l2, max_rel, max_abs);
    }

    std::printf("[PASS] test_fused_dlc_gemv_lora_cpu (coprime gcd=1, worst_rel_l2=%.3e)\n",
                worst_rel_l2);
}

}  // namespace

int main() {
    test_contracts_and_validation();
    test_exl3_mul1_exhaustive();
    test_lm_head_tiered_654_parity();
    test_k1s_sudot4_parity();
    test_k1s_wmma_iu8_parity();
    test_opdiag_100x_isolation();
    test_alpha0_live_scaling();
    test_fused_dlc_gemv_lora_cpu();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL WAVE-7D V7 RDNA3 CPU PARITY TESTS PASSED (0 failures)\n");
    return 0;
}
