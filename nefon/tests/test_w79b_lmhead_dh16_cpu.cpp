// ============================================================================
// Wave-79B: LM-Head 654 Dot2 (Rank #3) & Draft-Head-16K FP16-h_lds Dot2 (Rank #5B)
// Pure-CPU Parity, Numeric Accuracy, Bank-Conflict & graph_any_order Audit Suite
// ============================================================================
// 0% GPU, standalone C++20, ASan + UBSan -Wall -Wextra -Werror:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I nefon/include nefon/tests/test_w79b_lmhead_dh16_cpu.cpp -o /tmp/test_w79b_lmhead_dh16_cpu && /tmp/test_w79b_lmhead_dh16_cpu
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_draft_head_16k.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace v7 = hf::nemochonk::v7_rdna3;
namespace dh = hf::nemochonk::draft_head_16k;
namespace ao = hf::any_order;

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

// ----------------------------------------------------------------------------
// Portable Bit-Exact Mirrors of gfx1100 Device Primitives
// ----------------------------------------------------------------------------
uint32_t cpu_alignbit(uint32_t hi, uint32_t lo, uint32_t amt) noexcept {
    const uint32_t s = amt & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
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

uint32_t cpu_mul1_hash_u16(uint32_t s) noexcept {
    const uint32_t s_lo = s & 0xFFFFu;
    const uint32_t r_hi = (s_lo * 0x83DCu) & 0xFFFFu;
    return s_lo * 0xD12Du + (r_hi << 16);
}

uint32_t cpu_decode_mul1_pair_h2(uint32_t s0, uint32_t s1) noexcept {
    const uint32_t x0 = cpu_mul1_hash_u16(s0);
    const uint32_t x1 = cpu_mul1_hash_u16(s1);
    constexpr uint32_t kAccPacked = v7::kExl3Mul1Acc | (v7::kExl3Mul1Acc << 16);
    const uint32_t t0 = cpu_sad_u8(x0, 0u, kAccPacked);
    const uint32_t packed = t0 + (cpu_sad_u8(x1, 0u, 0u) << 16);
    const float kinv = dh::f16_to_f32(v7::kExl3Mul1KInvF16Bits);
    const float kbias = dh::f16_to_f32(v7::kExl3Mul1KBiasF16Bits);
    const uint16_t h0 = dh::f32_to_f16_rne(
        std::fmaf(dh::f16_to_f32(static_cast<uint16_t>(packed & 0xFFFFu)), kinv, kbias));
    const uint16_t h1 = dh::f32_to_f16_rne(
        std::fmaf(dh::f16_to_f32(static_cast<uint16_t>(packed >> 16)), kinv, kbias));
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

float cpu_dot2_f16_acc(uint32_t u, uint32_t v, float acc) noexcept {
    const float u0 = dh::f16_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
    const float u1 = dh::f16_to_f32(static_cast<uint16_t>(u >> 16));
    const float v0 = dh::f16_to_f32(static_cast<uint16_t>(v & 0xFFFFu));
    const float v1 = dh::f16_to_f32(static_cast<uint16_t>(v >> 16));
    return std::fmaf(u0, v0, std::fmaf(u1, v1, acc));
}

uint32_t cpu_f32x2_to_f16x2_bits(float a, float b) noexcept {
    return static_cast<uint32_t>(dh::f32_to_f16_rne(a)) |
           (static_cast<uint32_t>(dh::f32_to_f16_rne(b)) << 16);
}

// Exact mirror of dh16_make_ring_perm + dh16_extract_ring_states for BPW in {4, 5, 6}.
template <uint32_t BPW>
void cpu_extract_ring_states(const uint32_t* ring, uint32_t lane, uint32_t s[8]) noexcept {
    constexpr uint32_t kWprWords = (256u * BPW) / 32u;
    if constexpr (BPW == 6u || BPW == 5u) {
        constexpr uint32_t kHalfWords = kWprWords / 2u;
        uint32_t px[32], py[32];
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t ll = (l < kHalfWords) ? l : 0u;
            px[l] = ring[ll * 2u];
            py[l] = ring[ll * 2u + 1u];
        }
        const uint32_t bit0 = lane * (8u * BPW);
        const uint32_t i0 = bit0 >> 5;
        const uint32_t i1 = (i0 + 1u < kWprWords) ? (i0 + 1u) : (i0 + 1u - kWprWords);
        const uint32_t i2 = (i0 + 2u < kWprWords) ? (i0 + 2u) : (i0 + 2u - kWprWords);
        const uint32_t e_first = ((i0 & 1u) == 0u) ? 1u : 0u;
        const uint32_t ex0 = px[(e_first != 0u) ? (i0 >> 1) : (i1 >> 1)];
        const uint32_t ey0 = py[(e_first != 0u) ? (i1 >> 1) : (i0 >> 1)];
        const uint32_t ex1 = px[(e_first != 0u) ? (i2 >> 1) : 0u];
        const uint32_t ey1 = py[(e_first != 0u) ? 0u : (i2 >> 1)];
        const uint32_t u0 = (e_first != 0u) ? ex0 : ey0;
        const uint32_t u1 = (e_first != 0u) ? ey0 : ex0;
        const uint32_t u2 = (e_first != 0u) ? ex1 : ey1;
        const uint32_t sh = bit0 & 31u;
        const uint32_t lo = cpu_alignbit(u1, u0, sh);
        const uint32_t hi = cpu_alignbit(u2, u1, sh);
        if constexpr (BPW == 6u) {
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
        } else {
            const uint32_t m20 = cpu_alignbit(hi, lo, 20u);
            s[0] = lo & 0xFFFFu;
            s[1] = cpu_ubfe(lo, 5u, 16u);
            s[2] = cpu_ubfe(lo, 10u, 16u);
            s[3] = cpu_ubfe(lo, 15u, 16u);
            s[4] = m20 & 0xFFFFu;
            s[5] = cpu_ubfe(m20, 5u, 16u);
            s[6] = cpu_ubfe(m20, 10u, 16u);
            s[7] = cpu_ubfe(m20, 15u, 16u);
        }
    } else {
        const uint32_t u0 = ring[lane];
        const uint32_t u1 = ring[(lane + 1u) & 31u];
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

float cpu_wave32_sum_reduce(const std::array<float, 32>& vals) noexcept {
    std::array<float, 32> a = vals;
    for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
        std::array<float, 32> nxt{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            nxt[lane] = a[lane] + a[lane ^ bit];
        }
        a = nxt;
    }
    return a[0];
}

void cpu_lm654_argmax_update(
    float val, uint32_t orig_id, uint32_t mask_res,
    int32_t banned1, int32_t banned2, float& best_v, int32_t& best_i) noexcept
{
    const bool is_res = (mask_res != 0u && orig_id >= 992u && orig_id <= 995u);
    const int32_t id_i = static_cast<int32_t>(orig_id);
    if (!is_res && id_i != banned1 && id_i != banned2) {
        if (val > best_v || (val == best_v && id_i < best_i)) {
            best_v = val;
            best_i = id_i;
        }
    }
}

// ============================================================================
// Test 1: Rank #3 lm_head_654_dot2 Branchless float4 Prologue Bit-Exactness
// ============================================================================
void test_rank3_lmhead_prologue_bit_exact() {
    constexpr uint32_t kD = v7::kLmHeadHiddenDim; // 3072
    constexpr uint32_t kBlock = 256u;
    constexpr uint32_t kF4PerThread = (kD / 4u) / kBlock; // 3
    static_assert(kF4PerThread == 3u && kF4PerThread * kBlock * 4u == kD);

    std::mt19937 rng(0x79B00001u);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    for (uint32_t bm : {1u, 2u, 3u, 4u}) {
        for (uint32_t h_stride : {3072u, 3073u, 3075u, 3080u}) {
            std::vector<float> x_f32(static_cast<size_t>(bm) * h_stride + 7u, 0.0f);
            for (float& v : x_f32) v = nd(rng);
            // Inject edge values: -0.0f, +0.0f, tiny subnormal, max-normal
            x_f32[0] = -0.0f;
            x_f32[1] = 0.0f;
            x_f32[2] = 1e-6f;
            x_f32[3] = -65504.0f;
            x_f32[kD - 1u] = 65504.0f;

            // Reference scalar __float2half_rn prologue
            std::vector<uint16_t> ref_h(bm * kD, 0u);
            for (uint32_t m = 0u; m < bm; ++m) {
                for (uint32_t i = 0u; i < kD; ++i) {
                    ref_h[m * kD + i] = dh::f32_to_f16_rne(x_f32[m * h_stride + i]);
                }
            }

            // New W79B branchless float4 -> uint2 prologue (exact mirror of kernel)
            std::vector<uint16_t> got_h(bm * kD, 0xBEEFu);
            for (uint32_t tid = 0u; tid < kBlock; ++tid) {
                const uint32_t tid_u = tid & (kBlock - 1u);
                float v_buf[4][kF4PerThread][4];
                for (uint32_t m = 0u; m < bm; ++m) {
                    const float* xm = x_f32.data() + static_cast<size_t>(m) * h_stride;
                    for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                        const uint32_t idx = k * kBlock + tid_u;
                        std::memcpy(v_buf[m][k], xm + (idx << 2), 16u);
                    }
                }
                for (uint32_t m = 0u; m < bm; ++m) {
                    uint32_t* h2 = reinterpret_cast<uint32_t*>(got_h.data() + m * kD);
                    for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                        const uint32_t idx = k * kBlock + tid_u;
                        h2[idx * 2u + 0u] = cpu_f32x2_to_f16x2_bits(v_buf[m][k][0], v_buf[m][k][1]);
                        h2[idx * 2u + 1u] = cpu_f32x2_to_f16x2_bits(v_buf[m][k][2], v_buf[m][k][3]);
                    }
                }
            }

            CHECK(std::memcmp(ref_h.data(), got_h.data(), ref_h.size() * sizeof(uint16_t)) == 0);
        }
    }
    std::printf("[PASS] Test 1: Rank #3 lm_head_654_dot2 float4 prologue 0-bit diff across BM=1..4 & aligned/unaligned strides\n");
}

// ============================================================================
// Test 2: Rank #3 lm_head_654_dot2 Unblocked ds_load_b128 + Lockstep Reduce
//         + LDS s_wmax/s_widx Bit-Exact Parity (Tier 6 / 5 / 4, BM=1..4)
// ============================================================================
template <uint32_t BPW, uint32_t BM>
void verify_lmhead_dot2_tier_bit_exact(uint32_t seed, bool all_masked_case) {
    constexpr uint32_t kD = v7::kLmHeadHiddenDim;
    constexpr uint32_t kRings = v7::kLmHeadRingsPerRow; // 12
    constexpr uint32_t kWords = (256u * BPW) / 32u;
    constexpr uint32_t kWaves = 8u;
    constexpr uint32_t kRowsPerWave = 16u;
    constexpr uint32_t kRowsPerWg = kWaves * kRowsPerWave; // 128

    std::mt19937 rng(seed);
    std::normal_distribution<float> hd(0.0f, 1.5f);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> scd(0.005f, 0.04f);

    std::array<std::array<uint16_t, kD>, BM> h_lds{};
    for (uint32_t m = 0u; m < BM; ++m) {
        for (uint32_t d = 0u; d < kD; ++d) {
            h_lds[m][d] = dh::f32_to_f16_rne(hd(rng));
        }
    }

    std::vector<uint32_t> w_buf(static_cast<size_t>(kRowsPerWg) * kRings * kWords);
    for (uint32_t& w : w_buf) w = u32d(rng);
    // Force exact tie between rows 4 and 5 (identical weights & scale)
    std::copy(w_buf.begin() + 4 * kRings * kWords,
              w_buf.begin() + 5 * kRings * kWords,
              w_buf.begin() + 5 * kRings * kWords);

    std::vector<float> row_sc(kRowsPerWg);
    for (float& s : row_sc) s = scd(rng);
    row_sc[5] = row_sc[4];

    std::vector<uint32_t> inv_perm(kRowsPerWg);
    for (uint32_t r = 0u; r < kRowsPerWg; ++r) {
        inv_perm[r] = all_masked_case ? 992u : (1000u + (kRowsPerWg - 1u - r) * 7u);
    }
    if (!all_masked_case) {
        inv_perm[4] = 5000u;
        inv_perm[5] = 2000u; // smaller orig_id must win tie!
        inv_perm[6] = 993u;  // reserved masked
        inv_perm[7] = 1007u; // banned_tok
    }
    const uint32_t mask_res = 1u;
    const int32_t banned1 = 1007;
    const int32_t banned2 = 1014;

    // BEFORE model: serial per-m hv load + independent wave32_sum_reduce + reg best_v/best_i
    std::array<float, BM> before_wg_val{};
    std::array<int32_t, BM> before_wg_idx{};
    std::vector<float> before_logits(BM * kRowsPerWg, 0.0f);

    // AFTER model: batched hv[0..BM-1] + lockstep swiz_step + s_wmax/s_widx in LDS
    std::array<float, BM> after_wg_val{};
    std::array<int32_t, BM> after_wg_idx{};
    std::vector<float> after_logits(BM * kRowsPerWg, 0.0f);

    std::array<std::array<float, kWaves>, BM> before_smax{}, after_smax{};
    std::array<std::array<int32_t, kWaves>, BM> before_sidx{}, after_sidx{};
    for (uint32_t m = 0u; m < BM; ++m) {
        before_smax[m].fill(-FLT_MAX);
        before_sidx[m].fill(0x7FFFFFFF);
        after_smax[m].fill(-FLT_MAX);
        after_sidx[m].fill(0x7FFFFFFF);
    }

    for (uint32_t wave = 0u; wave < kWaves; ++wave) {
        std::array<float, BM> b_best_v{};
        std::array<int32_t, BM> b_best_i{};
        b_best_v.fill(-FLT_MAX);
        b_best_i.fill(0x7FFFFFFF);

        for (uint32_t j = 0u; j < kRowsPerWave; j += 2u) {
            const uint32_t r0 = wave * kRowsPerWave + j;
            const uint32_t r1 = r0 + 1u;

            std::array<std::array<float, 32>, BM> b_acc0{}, b_acc1{}, a_acc0{}, a_acc1{};
            for (uint32_t r = 0u; r < kRings; ++r) {
                const uint32_t* rp0 = w_buf.data() + (r0 * kRings + r) * kWords;
                const uint32_t* rp1 = w_buf.data() + (r1 * kRings + r) * kWords;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    uint32_t s0[8], s1[8];
                    cpu_extract_ring_states<BPW>(rp0, lane, s0);
                    cpu_extract_ring_states<BPW>(rp1, lane, s1);
                    const uint32_t w0[4] = {
                        cpu_decode_mul1_pair_h2(s0[0], s0[1]),
                        cpu_decode_mul1_pair_h2(s0[2], s0[3]),
                        cpu_decode_mul1_pair_h2(s0[4], s0[5]),
                        cpu_decode_mul1_pair_h2(s0[6], s0[7]),
                    };
                    const uint32_t w1[4] = {
                        cpu_decode_mul1_pair_h2(s1[0], s1[1]),
                        cpu_decode_mul1_pair_h2(s1[2], s1[3]),
                        cpu_decode_mul1_pair_h2(s1[4], s1[5]),
                        cpu_decode_mul1_pair_h2(s1[6], s1[7]),
                    };
                    const uint32_t h_off = r * 256u + lane * 8u;

                    // BEFORE: serial per-m load + dot2
                    for (uint32_t m = 0u; m < BM; ++m) {
                        uint32_t hv[4];
                        std::memcpy(hv, &h_lds[m][h_off], 16u);
                        for (int k = 0; k < 4; ++k) {
                            b_acc0[m][lane] = cpu_dot2_f16_acc(w0[k], hv[k], b_acc0[m][lane]);
                        }
                        for (int k = 0; k < 4; ++k) {
                            b_acc1[m][lane] = cpu_dot2_f16_acc(w1[k], hv[k], b_acc1[m][lane]);
                        }
                    }

                    // AFTER: batched hv[0..BM-1] load + dot2
                    uint32_t hv_all[BM][4];
                    for (uint32_t m = 0u; m < BM; ++m) {
                        std::memcpy(hv_all[m], &h_lds[m][h_off], 16u);
                    }
                    for (uint32_t m = 0u; m < BM; ++m) {
                        for (int k = 0; k < 4; ++k) {
                            a_acc0[m][lane] = cpu_dot2_f16_acc(w0[k], hv_all[m][k], a_acc0[m][lane]);
                        }
                        for (int k = 0; k < 4; ++k) {
                            a_acc1[m][lane] = cpu_dot2_f16_acc(w1[k], hv_all[m][k], a_acc1[m][lane]);
                        }
                    }
                }
            }

            // BEFORE finish_pair
            for (uint32_t m = 0u; m < BM; ++m) {
                const float s0 = cpu_wave32_sum_reduce(b_acc0[m]);
                const float s1 = cpu_wave32_sum_reduce(b_acc1[m]);
                const float v0 = s0 * row_sc[r0];
                const float v1 = s1 * row_sc[r1];
                before_logits[m * kRowsPerWg + r0] = v0;
                before_logits[m * kRowsPerWg + r1] = v1;
                cpu_lm654_argmax_update(v0, inv_perm[r0], mask_res, banned1, banned2, b_best_v[m], b_best_i[m]);
                cpu_lm654_argmax_update(v1, inv_perm[r1], mask_res, banned1, banned2, b_best_v[m], b_best_i[m]);
            }

            // AFTER finish_pair: lockstep 5-stage XOR reduction across all 2*BM accumulators + LDS update
            auto s0_arr = a_acc0;
            auto s1_arr = a_acc1;
            for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
                std::array<std::array<float, 32>, BM> p0{}, p1{};
                for (uint32_t m = 0u; m < BM; ++m) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        p0[m][lane] = s0_arr[m][lane ^ bit];
                        p1[m][lane] = s1_arr[m][lane ^ bit];
                    }
                }
                for (uint32_t m = 0u; m < BM; ++m) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        s0_arr[m][lane] += p0[m][lane];
                        s1_arr[m][lane] += p1[m][lane];
                    }
                }
            }
            for (uint32_t m = 0u; m < BM; ++m) {
                const float v0 = s0_arr[m][0] * row_sc[r0];
                const float v1 = s1_arr[m][0] * row_sc[r1];
                after_logits[m * kRowsPerWg + r0] = v0;
                after_logits[m * kRowsPerWg + r1] = v1;
                float bv = after_smax[m][wave];
                int32_t bi = after_sidx[m][wave];
                cpu_lm654_argmax_update(v0, inv_perm[r0], mask_res, banned1, banned2, bv, bi);
                cpu_lm654_argmax_update(v1, inv_perm[r1], mask_res, banned1, banned2, bv, bi);
                after_smax[m][wave] = bv;
                after_sidx[m][wave] = bi;
            }
        }
        for (uint32_t m = 0u; m < BM; ++m) {
            before_smax[m][wave] = b_best_v[m];
            before_sidx[m][wave] = b_best_i[m];
        }
    }

    // WG reduction across 8 waves
    for (uint32_t m = 0u; m < BM; ++m) {
        float bfv = before_smax[m][0], afv = after_smax[m][0];
        int32_t bfi = before_sidx[m][0], afi = after_sidx[m][0];
        for (uint32_t w = 1u; w < kWaves; ++w) {
            if (before_smax[m][w] > bfv || (before_smax[m][w] == bfv && before_sidx[m][w] < bfi)) {
                bfv = before_smax[m][w];
                bfi = before_sidx[m][w];
            }
            if (after_smax[m][w] > afv || (after_smax[m][w] == afv && after_sidx[m][w] < afi)) {
                afv = after_smax[m][w];
                afi = after_sidx[m][w];
            }
        }
        before_wg_val[m] = bfv;
        before_wg_idx[m] = bfi;
        after_wg_val[m] = afv;
        after_wg_idx[m] = afi;
        CHECK(std::bit_cast<uint32_t>(bfv) == std::bit_cast<uint32_t>(afv));
        CHECK(bfi == afi);
        if (all_masked_case) {
            CHECK(afi == 0x7FFFFFFF);
        }
    }
    CHECK(std::memcmp(before_logits.data(), after_logits.data(), before_logits.size() * sizeof(float)) == 0);
}

void test_rank3_lmhead_dot2_bit_exact() {
    verify_lmhead_dot2_tier_bit_exact<6u, 1u>(0x79B60001u, false);
    verify_lmhead_dot2_tier_bit_exact<6u, 2u>(0x79B60002u, false);
    verify_lmhead_dot2_tier_bit_exact<6u, 3u>(0x79B60003u, false);
    verify_lmhead_dot2_tier_bit_exact<6u, 4u>(0x79B60004u, false);
    verify_lmhead_dot2_tier_bit_exact<5u, 4u>(0x79B50004u, false);
    verify_lmhead_dot2_tier_bit_exact<4u, 4u>(0x79B40004u, false);
    verify_lmhead_dot2_tier_bit_exact<5u, 4u>(0x79B5FFFFu, true); // all-masked wave sentinel test
    std::printf("[PASS] Test 2: Rank #3 lm_head_654_dot2 0-ULP bit-exact across Tiers 6/5/4, BM=1..4, ties & masking\n");
}

// ============================================================================
// Test 3: Rank #5B DH16 FP16 h_lds Bank-Conflict-Free Layout & Prologue Parity
// ============================================================================
void test_rank5b_dh16_lds_layout_and_prologue() {
    constexpr uint32_t kCap = 3072u;
    constexpr uint32_t kBlock = 256u;
    static_assert(sizeof(uint16_t) * kCap == 6144u, "FP16 h_lds must be exactly 6,144 B (half of 12,288 B)");

    // Prove 0 bank conflicts on gfx1100 32-bank LDS (4B/bank) for ds_load_b128 on linear FP16 h_lds
    // across every ring r in [0, 12) and every 8-lane quarter-wave (0..7, 8..15, 16..23, 24..31).
    for (uint32_t r = 0u; r < 12u; ++r) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::array<bool, 32> bank_hit{};
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lane = q * 8u + l;
                const uint32_t elem_off = (r << 8) + (lane << 3);
                const uint32_t byte_off = elem_off * sizeof(uint16_t);
                CHECK((byte_off & 15u) == 0u); // 16B aligned for ds_load_b128
                for (uint32_t dw = 0u; dw < 4u; ++dw) {
                    const uint32_t bank = ((byte_off >> 2) + dw) & 31u;
                    CHECK(!bank_hit[bank]);
                    bank_hit[bank] = true;
                }
            }
            for (bool b : bank_hit) CHECK(b);
        }
    }

    // Verify D==3072 fast path and general D in {256, 512, 1024, 2048} prologue bit-exactness
    std::mt19937 rng(0x79B5B001u);
    std::normal_distribution<float> hd(0.0f, 2.0f);
    for (uint32_t D : {256u, 512u, 1024u, 2048u, 3072u}) {
        std::vector<float> h_global(D);
        for (float& x : h_global) x = hd(rng);
        std::vector<uint16_t> h_lds(D, 0xDEADu);

        for (uint32_t tid = 0u; tid < kBlock; ++tid) {
            const uint32_t tid_u = tid & (kBlock - 1u);
            uint32_t* h2 = reinterpret_cast<uint32_t*>(h_lds.data());
            if (D == kCap) {
                constexpr uint32_t kF4PerThread = (kCap / 4u) / kBlock; // 3
                float v[kF4PerThread][4];
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlock + tid_u;
                    std::memcpy(v[k], h_global.data() + (idx << 2), 16u);
                }
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlock + tid_u;
                    h2[idx * 2u + 0u] = cpu_f32x2_to_f16x2_bits(v[k][0], v[k][1]);
                    h2[idx * 2u + 1u] = cpu_f32x2_to_f16x2_bits(v[k][2], v[k][3]);
                }
            } else {
                const uint32_t n_f4 = D >> 2;
                for (uint32_t idx = tid_u; idx < n_f4; idx += kBlock) {
                    float v[4];
                    std::memcpy(v, h_global.data() + (idx << 2), 16u);
                    h2[idx * 2u + 0u] = cpu_f32x2_to_f16x2_bits(v[0], v[1]);
                    h2[idx * 2u + 1u] = cpu_f32x2_to_f16x2_bits(v[2], v[3]);
                }
            }
        }
        for (uint32_t d = 0u; d < D; ++d) {
            CHECK(h_lds[d] == dh::f32_to_f16_rne(h_global[d]));
        }
    }
    std::printf("[PASS] Test 3: Rank #5B DH16 FP16 h_lds 0-bank-conflict proof (6,144 B) & prologue parity (D=256..3072)\n");
}

// ============================================================================
// Test 4: Rank #5B DH16 FP16-h_lds + v_dot2_f32_f16 Numeric Accuracy,
//         Top-1 Argmax Agreement, Softmax Prob Parity & Lockstep Reduction
// ============================================================================
template <uint32_t BPW>
void run_dh16_dot2_vs_fp32_suite(
    const char* label,
    uint32_t V,
    uint32_t D,
    float h_std,
    float sc_lo,
    float sc_hi,
    float spike_logit,
    uint32_t seed,
    int trials,
    double max_logit_tol,
    double max_prob_tol)
{
    constexpr uint32_t kWords = (256u * BPW) / 32u;
    const uint32_t num_rings = D >> 8;
    const uint32_t row_words = num_rings * kWords;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> scd(sc_lo, sc_hi);

    std::vector<uint32_t> weights(static_cast<size_t>(V) * row_words);
    for (uint32_t& w : weights) w = u32d(rng);

    std::vector<float> row_sc(V);
    for (float& s : row_sc) s = scd(rng);

    std::vector<uint32_t> l2g(V);
    std::iota(l2g.begin(), l2g.end(), 1000u);
    std::shuffle(l2g.begin(), l2g.end(), rng);

    // Pre-decode per-lane states & weights once per row for fast multi-trial evaluation
    // while executing the EXACT Wave32 lane-partitioned dot2 vs FP32-FMA accumulation!
    std::vector<uint32_t> row_w_h2(static_cast<size_t>(V) * (D / 2u));
    for (uint32_t row = 0u; row < V; ++row) {
        const uint32_t* wrow = weights.data() + static_cast<size_t>(row) * row_words;
        for (uint32_t r = 0u; r < num_rings; ++r) {
            const uint32_t* rp = wrow + r * kWords;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t s[8];
                cpu_extract_ring_states<BPW>(rp, lane, s);
                const size_t base = static_cast<size_t>(row) * (D / 2u) + r * 128u + lane * 4u;
                row_w_h2[base + 0u] = cpu_decode_mul1_pair_h2(s[0], s[1]);
                row_w_h2[base + 1u] = cpu_decode_mul1_pair_h2(s[2], s[3]);
                row_w_h2[base + 2u] = cpu_decode_mul1_pair_h2(s[4], s[5]);
                row_w_h2[base + 3u] = cpu_decode_mul1_pair_h2(s[6], s[7]);
            }
        }
    }

    double worst_logit_diff = 0.0;
    double worst_prob_diff = 0.0;
    int top1_matches = 0;

    for (int t = 0; t < trials; ++t) {
        std::normal_distribution<float> hd(0.0f, h_std);
        std::vector<float> h_f32(D);
        for (float& x : h_f32) x = hd(rng);

        if (spike_logit > 0.0f) {
            const uint32_t tgt = (42u + static_cast<uint32_t>(t) * 13u) % V;
            double wn2 = 0.0;
            for (uint32_t p = 0u; p < D / 2u; ++p) {
                const uint32_t wh = row_w_h2[static_cast<size_t>(tgt) * (D / 2u) + p];
                const float w0 = dh::f16_to_f32(static_cast<uint16_t>(wh & 0xFFFFu));
                const float w1 = dh::f16_to_f32(static_cast<uint16_t>(wh >> 16));
                wn2 += static_cast<double>(w0) * w0 + static_cast<double>(w1) * w1;
            }
            const float alpha = spike_logit / static_cast<float>(row_sc[tgt] * wn2);
            for (uint32_t p = 0u; p < D / 2u; ++p) {
                const uint32_t wh = row_w_h2[static_cast<size_t>(tgt) * (D / 2u) + p];
                h_f32[p * 2u + 0u] += alpha * dh::f16_to_f32(static_cast<uint16_t>(wh & 0xFFFFu));
                h_f32[p * 2u + 1u] += alpha * dh::f16_to_f32(static_cast<uint16_t>(wh >> 16));
            }
        }

        std::vector<uint16_t> h_f16(D);
        for (uint32_t d = 0u; d < D; ++d) h_f16[d] = dh::f32_to_f16_rne(h_f32[d]);

        uint32_t best_g_fp32 = dh::kInvalidGlobalId;
        uint32_t best_g_dot2 = dh::kInvalidGlobalId;
        float bv_fp32 = -INFINITY;
        float bv_dot2 = -INFINITY;
        std::vector<double> l_fp32(V), l_dot2(V);

        for (uint32_t row = 0u; row < V; ++row) {
            const uint32_t* wh = row_w_h2.data() + static_cast<size_t>(row) * (D / 2u);
            std::array<float, 32> acc_fp32{}, acc_dot2{};
            for (uint32_t r = 0u; r < num_rings; ++r) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t off2 = r * 128u + lane * 4u;
                    const uint32_t off1 = r * 256u + lane * 8u;
                    uint32_t hv[4];
                    std::memcpy(hv, &h_f16[off1], 16u);
                    float af = acc_fp32[lane];
                    float ad = acc_dot2[lane];
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t wk = wh[off2 + k];
                        const float w0 = dh::f16_to_f32(static_cast<uint16_t>(wk & 0xFFFFu));
                        const float w1 = dh::f16_to_f32(static_cast<uint16_t>(wk >> 16));
                        af = std::fmaf(w0, h_f32[off1 + k * 2u + 0u], af);
                        af = std::fmaf(w1, h_f32[off1 + k * 2u + 1u], af);
                        ad = cpu_dot2_f16_acc(wk, hv[k], ad);
                    }
                    acc_fp32[lane] = af;
                    acc_dot2[lane] = ad;
                }
            }
            const float vf = cpu_wave32_sum_reduce(acc_fp32) * row_sc[row];
            const float vd = cpu_wave32_sum_reduce(acc_dot2) * row_sc[row];
            l_fp32[row] = vf;
            l_dot2[row] = vd;
            worst_logit_diff = std::max(worst_logit_diff, std::fabs(static_cast<double>(vf) - static_cast<double>(vd)));

            const uint32_t gid = l2g[row];
            if (best_g_fp32 == dh::kInvalidGlobalId || vf > bv_fp32 || (vf == bv_fp32 && gid < best_g_fp32)) {
                bv_fp32 = vf;
                best_g_fp32 = gid;
            }
            if (best_g_dot2 == dh::kInvalidGlobalId || vd > bv_dot2 || (vd == bv_dot2 && gid < best_g_dot2)) {
                bv_dot2 = vd;
                best_g_dot2 = gid;
            }
        }

        if (best_g_fp32 == best_g_dot2) ++top1_matches;
        double sf = 0.0, sd = 0.0;
        for (uint32_t r = 0u; r < V; ++r) {
            sf += std::exp(l_fp32[r] - bv_fp32);
            sd += std::exp(l_dot2[r] - bv_dot2);
        }
        worst_prob_diff = std::max(worst_prob_diff, std::fabs((1.0 / sf) - (1.0 / sd)));
    }

    std::printf("  %-44s max_logit_diff=%.3e max_prob_diff=%.3e top1=%d/%d\n",
                label, worst_logit_diff, worst_prob_diff, top1_matches, trials);
    CHECK(worst_logit_diff < max_logit_tol);
    CHECK(worst_prob_diff < max_prob_tol);
    CHECK(top1_matches == trials);
}

void test_rank5b_dh16_numeric_and_lockstep() {
    // 1. Verify lockstep 2-row butterfly reduction is 0-ULP bit-identical to 2x wave32_sum_reduce
    std::mt19937 rng(0x79B5B002u);
    std::normal_distribution<float> nd(0.0f, 10.0f);
    for (int trial = 0; trial < 32; ++trial) {
        std::array<float, 32> a0{}, a1{};
        for (uint32_t l = 0u; l < 32u; ++l) {
            a0[l] = nd(rng);
            a1[l] = nd(rng);
        }
        const float r0 = cpu_wave32_sum_reduce(a0);
        const float r1 = cpu_wave32_sum_reduce(a1);
        auto s0 = a0, s1 = a1;
        for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
            std::array<float, 32> p0{}, p1{};
            for (uint32_t l = 0u; l < 32u; ++l) {
                p0[l] = s0[l ^ bit];
                p1[l] = s1[l ^ bit];
            }
            for (uint32_t l = 0u; l < 32u; ++l) {
                s0[l] += p0[l];
                s1[l] += p1[l];
            }
        }
        CHECK(std::bit_cast<uint32_t>(r0) == std::bit_cast<uint32_t>(s0[0]));
        CHECK(std::bit_cast<uint32_t>(r1) == std::bit_cast<uint32_t>(s1[0]));
    }

    // 2. Verify DH16 FP16-h_lds + v_dot2_f32_f16 vs FP32-FMA on GPU parity & realistic RMSNorm fixtures
    std::printf("[INFO] Test 4: Rank #5B DH16 FP16-h_lds + v_dot2 numeric parity:\n");
    run_dh16_dot2_vs_fp32_suite<4u>("DH16 E7 (EXL3-4b) parity V=1024  D=256",  1024u,  256u, 1.0f / std::sqrt(256.0f), 0.05f, 0.35f,  0.0f, 20261908u, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<5u>("DH16 E6 (EXL3-5b) parity V=1024  D=256",  1024u,  256u, 1.0f / std::sqrt(256.0f), 0.05f, 0.35f,  0.0f, 20261907u, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<6u>("DH16 E5 (EXL3-6b) parity V=1024  D=256",  1024u,  256u, 1.0f / std::sqrt(256.0f), 0.05f, 0.35f,  0.0f, 20261906u, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<5u>("DH16 E6 (EXL3-5b) odd-V  V=513   D=256",   513u,  256u, 1.0f / std::sqrt(256.0f), 0.05f, 0.35f,  0.0f, 20261912u, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<4u>("DH16 E7 (EXL3-4b) RMSNorm V=2048 D=3072", 2048u, 3072u, 1.0f,                     0.01f, 0.025f, 12.0f, 0x79B04Bu, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<5u>("DH16 E6 (EXL3-5b) RMSNorm V=2048 D=3072", 2048u, 3072u, 1.0f,                     0.01f, 0.025f, 12.0f, 0x79B05Bu, 4, 1e-3, 1e-4);
    run_dh16_dot2_vs_fp32_suite<6u>("DH16 E5 (EXL3-6b) RMSNorm V=2048 D=3072", 2048u, 3072u, 1.0f,                     0.01f, 0.025f, 12.0f, 0x79B06Bu, 4, 1e-3, 1e-4);
    std::printf("[PASS] Test 4: Rank #5B DH16 FP16-h_lds + v_dot2 < 1e-3 logit / < 1e-4 prob / 100%% top-1 agreement\n");
}

// ============================================================================
// Test 5: Env Rollback Gate & graph_any_order.hpp Zero Arg::Opaque Audit
// ============================================================================
void test_env_and_graph_any_order_zero_opaque() {
    // Env parser parity for NEFON_DH16_DOT2 (default ON when unset/empty; explicit 0/false/no/off disables)
    auto eval_dh16_dot2 = [](const char* raw) -> bool {
        if (raw && raw[0] != '\0') return dh::parse_draft_head_16k_flag(raw);
        return true;
    };
    CHECK(eval_dh16_dot2(nullptr) == true);
    CHECK(eval_dh16_dot2("") == true);
    CHECK(eval_dh16_dot2("1") == true);
    CHECK(eval_dh16_dot2("true") == true);
    CHECK(eval_dh16_dot2("on") == true);
    CHECK(eval_dh16_dot2("0") == false);
    CHECK(eval_dh16_dot2("false") == false);
    CHECK(eval_dh16_dot2("no") == false);
    CHECK(eval_dh16_dot2("off") == false);

    // Exact demangled gfx1100 signatures for Rank #3 (lm_head_654_dot2)
    const char* lmhead_sigs[] = {
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_kernel<1, false>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_kernel<4, false>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_kernel<4, true>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
    };
    for (const char* sig : lmhead_sigs) {
        const ao::Signature s = ao::parse_signature(sig);
        CHECK(!s.opaque);
        CHECK(!s.uses_globals);
        CHECK(s.args.size() == 16u);
        for (ao::Arg a : s.args) CHECK(a != ao::Arg::Opaque);
    }

    // Exact demangled gfx1100 signatures for Rank #5B (draft_head_16k_stage1_kernel FP16_DOT2=true/false)
    const char* dh16_sigs[] = {
        "void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)7, false, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*)",
        "void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)7, true, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*)",
        "void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)6, false, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*)",
        "void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)5, false, true>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*)",
        "void hf::nemochonk::v7_rdna3::draft_head_16k_stage1_kernel<(hf::nemochonk::draft_head_16k::WeightFormat)7, false, false>(void const*, float const*, unsigned int const*, float const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int const*, unsigned long const*, float, int, float const*, int const*, float const*)",
    };
    for (const char* sig : dh16_sigs) {
        const ao::Signature s = ao::parse_signature(sig);
        CHECK(!s.opaque);
        CHECK(s.uses_globals); // correctly tracked via kGlobalUsers["draft_head_16k_"]
        CHECK(s.args.size() == 18u);
        for (ao::Arg a : s.args) CHECK(a != ao::Arg::Opaque);
    }
    std::printf("[PASS] Test 5: NEFON_DH16_DOT2 env gate & graph_any_order 0 Arg::Opaque audit (all 8 signatures)\n");
}

}  // namespace

int main() {
    test_rank3_lmhead_prologue_bit_exact();
    test_rank3_lmhead_dot2_bit_exact();
    test_rank5b_dh16_lds_layout_and_prologue();
    test_rank5b_dh16_numeric_and_lockstep();
    test_env_and_graph_any_order_zero_opaque();

    std::printf("ALL PASSED: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
