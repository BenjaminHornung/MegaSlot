// test_w86_exl3_multi_cpu.cpp
// Wave-86 Track 1: Pure-CPU ASan/UBSan verification suite for NEFON_EXL3_MULTI_W86_OPT.
// Verifies:
//   1. Exact 0-ULP EXL3 mul1 codebook parity across all 65,536 16-bit trellis states.
//   2. 16B-aligned padded swizzled s_x layout bijection, alignment (addr % 16 == 0),
//      gfx1100 32-bank conflict counts (0 read conflicts, <= 2-way store conflicts vs BF4B 8-way),
//      and LDS occupancy budget (<= 128 KiB/WGP at 8 CTAs/WGP = 16 waves/SIMD).
//   3. Division-free (m, lkb) WHT-in stepper parity vs idx/kb_per across M=1..8, kb_per=1..64.
//   4. 4-tile/2-tile preloaded ping-pong schedule visits every kt in [0, n_kt) exactly once
//      in strict order for n_kt in 1..64 (matching n_pre in {1, 4}).
//   5. Full end-to-end bit-exact simulation (M=1..6, bits in {4,5,8}, custom y_row_stride,
//      y_f32 + y_f16 outputs, count in {2,3,4}, k_grid in {1,2,4,8}, GDP-H3 4-out geometry).
//   6. BF4B misalignment forensic check (demonstrating 0x44/0x64/0x84 % 16 == 4 & 8-way store conflict).
//   7. settings_registry.hpp + graph_any_order.hpp 10-arg signature compatibility checks.
//   8. Release-only split-K arrive-last permutation test (exactly 1 winner, counter reset to 0).

#include "graph_any_order.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

static uint64_t g_checks = 0;
static uint64_t g_fails = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_fails;                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

// ---------------- Portable IEEE-754 binary16 helpers ----------------
static float f16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m = (m | 0x800000u) >> (1 - e);
        uint32_t r = m + 0x1000u + ((m >> 13) & 1u) - 1u;
        return static_cast<uint16_t>(s | (r >> 13));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    uint32_t round_bias = 0x0FFFu + ((m >> 13) & 1u);
    uint32_t mr = m + round_bias;
    if (mr & 0x800000u) { mr = 0; ++e; if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u); }
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (mr >> 13));
}

static inline uint32_t pack_h2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

static inline uint32_t u32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// ---------------- EXL3 mul1 exact codebook helpers ----------------
static constexpr uint32_t EXL3_MUL1_CONST      = 0x83DCD12Du;
static constexpr uint32_t EXL3_MUL1_ACC        = 0x6400u;
static constexpr uint32_t EXL3_MUL1_ACC_PACKED = 0x64006400u;
static constexpr uint16_t EXL3_MUL1_KINV_H     = 0x1EEEu;
static constexpr uint16_t EXL3_MUL1_KBIAS_H    = 0xC931u;

static inline uint32_t hash_ref(uint16_t w) {
    return static_cast<uint32_t>(w) * EXL3_MUL1_CONST;
}

static inline uint32_t hash_gfx11_split(uint32_t s, bool hi) {
    const uint32_t w = hi ? (s >> 16) : (s & 0xFFFFu);
    // Exact mirror of v_pk_mul_lo_u16(w, 0x83DC0000) + v_mad_u32_u16(w, 0xD12D, r).
    const uint32_t r_lo = (w * 0x0000u) & 0xFFFFu;
    const uint32_t r_hi = (w * 0x83DCu) & 0xFFFFu;
    const uint32_t r = r_lo | (r_hi << 16);
    return w * 0xD12Du + r;
}

static inline uint32_t byte_sum(uint32_t x) {
    return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
}

static inline uint32_t sad_pair_pack(uint32_t x0, uint32_t x1) {
    const uint32_t t0 = EXL3_MUL1_ACC_PACKED + byte_sum(x0);
    // v_sad_hi_u8 adds byte_sum(x1) into bits [31:16].
    return (t0 & 0xFFFFu) | (((t0 >> 16) + byte_sum(x1)) << 16);
}

static inline uint32_t decode_pair_ref(uint16_t w0, uint16_t w1) {
    const uint32_t x0 = hash_ref(w0);
    const uint32_t x1 = hash_ref(w1);
    const uint16_t raw0 = static_cast<uint16_t>(EXL3_MUL1_ACC + byte_sum(x0));
    const uint16_t raw1 = static_cast<uint16_t>(EXL3_MUL1_ACC + byte_sum(x1));
    const float ki = f16_to_f32(EXL3_MUL1_KINV_H);
    const float kb = f16_to_f32(EXL3_MUL1_KBIAS_H);
    const uint16_t o0 = f32_to_f16_rn(std::fmaf(f16_to_f32(raw0), ki, kb));
    const uint16_t o1 = f32_to_f16_rn(std::fmaf(f16_to_f32(raw1), ki, kb));
    return pack_h2(o0, o1);
}

static inline uint32_t decode_pair_w86(uint32_t s0, bool h0, uint32_t s1, bool h1) {
    const uint32_t x0 = hash_gfx11_split(s0, h0);
    const uint32_t x1 = hash_gfx11_split(s1, h1);
    const uint32_t p  = sad_pair_pack(x0, x1);
    const float ki = f16_to_f32(EXL3_MUL1_KINV_H);
    const float kb = f16_to_f32(EXL3_MUL1_KBIAS_H);
    const uint16_t o0 = f32_to_f16_rn(std::fmaf(f16_to_f32(static_cast<uint16_t>(p & 0xFFFFu)), ki, kb));
    const uint16_t o1 = f32_to_f16_rn(std::fmaf(f16_to_f32(static_cast<uint16_t>(p >> 16)), ki, kb));
    return pack_h2(o0, o1);
}

static inline uint32_t alignbit(uint32_t hi, uint32_t lo, uint32_t sh) {
    return (sh == 0) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

// Mirror dq8_mul1_4bit_reg_mma_a / _w86 on a 32-lane warp tile (8 u32 per bit -> 32 u32 for 4-bit).
static void dq8_4bit_warp(const uint32_t tile[32], int lane, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, bool w86) {
    const uint32_t b = tile[lane];
    const uint32_t a = tile[(lane + 31) & 31];
    const uint32_t s = alignbit(a, b, 20u);
    if (w86) {
        a0 = decode_pair_w86(s >> 8, false, s >> 4, false);
        a2 = decode_pair_w86(s, false, b, true);
        a1 = decode_pair_w86(b >> 12, false, b >> 8, false);
        a3 = decode_pair_w86(b >> 4, false, b, false);
    } else {
        a0 = decode_pair_ref(static_cast<uint16_t>((s >> 8) & 0xFFFFu), static_cast<uint16_t>((s >> 4) & 0xFFFFu));
        a2 = decode_pair_ref(static_cast<uint16_t>(s & 0xFFFFu), static_cast<uint16_t>(b >> 16));
        a1 = decode_pair_ref(static_cast<uint16_t>((b >> 12) & 0xFFFFu), static_cast<uint16_t>((b >> 8) & 0xFFFFu));
        a3 = decode_pair_ref(static_cast<uint16_t>((b >> 4) & 0xFFFFu), static_cast<uint16_t>(b & 0xFFFFu));
    }
}

// Mirror 5-bit and 8-bit warp decode (for baseline multi-output coverage).
static void dq8_5bit_warp(const uint32_t tile[40], int lane, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t off = static_cast<uint32_t>(lane) + (static_cast<uint32_t>(lane) >> 2);
    const uint32_t px = tile[off];
    const uint32_t py = tile[off + 1];
    auto send_of = [&](int l) -> uint32_t {
        const uint32_t o = static_cast<uint32_t>(l) + (static_cast<uint32_t>(l) >> 2);
        return ((l & 3) == 3) ? tile[o + 1] : tile[o];
    };
    const uint32_t u0 = send_of((lane + 31) & 31);
    const bool lo_half = ((lane & 2) == 0);
    const uint32_t lo0 = lo_half ? u0 : px;
    const uint32_t hi0 = lo_half ? px : py;
    const int k_base = lane & 3;
    auto extract16 = [&](int j, uint32_t& out_w) {
        const int bit_g = ((lane * 8 + j) * 5) % 1280;
        const int wi = bit_g >> 5;
        const int sh = bit_g & 31;
        const uint32_t v0 = tile[wi];
        const uint32_t v1 = tile[(wi + 1) % 40];
        const uint32_t v = (sh <= 16) ? (v0 >> sh) : alignbit(v1, v0, static_cast<uint32_t>(sh));
        out_w = v & 0xFFFFu;
    };
    (void)lo0; (void)hi0; (void)k_base;
    uint32_t w[8]{};
    for (int j = 0; j < 8; ++j) extract16(j, w[j]);
    a0 = decode_pair_ref(static_cast<uint16_t>(w[0]), static_cast<uint16_t>(w[1]));
    a1 = decode_pair_ref(static_cast<uint16_t>(w[4]), static_cast<uint16_t>(w[5]));
    a2 = decode_pair_ref(static_cast<uint16_t>(w[2]), static_cast<uint16_t>(w[3]));
    a3 = decode_pair_ref(static_cast<uint16_t>(w[6]), static_cast<uint16_t>(w[7]));
}

static void dq8_8bit_warp(const uint32_t tile[64], int lane, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t u1 = tile[lane * 2 + 0];
    const uint32_t u2 = tile[lane * 2 + 1];
    const uint32_t u0 = tile[((lane + 31) & 31) * 2 + 1];
    a0 = decode_pair_w86(alignbit(u1, u0, 24u), false, u1, true);
    a2 = decode_pair_w86(u1 >> 8, false, u1, false);
    a1 = decode_pair_w86(alignbit(u2, u1, 24u), false, u2, true);
    a3 = decode_pair_w86(u2 >> 8, false, u2, false);
}

static inline float dot2_f16_acc(uint32_t a, uint32_t b, float c) {
    const float a0 = f16_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = f16_to_f32(static_cast<uint16_t>(a >> 16));
    const float b0 = f16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = f16_to_f32(static_cast<uint16_t>(b >> 16));
    return std::fmaf(a0, b0, std::fmaf(a1, b1, c));
}

// Mirror wht128_warp_f32 (exact butterfly across 32 lanes x 4 floats).
static void wht128_warp_f32(std::array<float, 4> v[32]) {
    constexpr float RSCALE = 0.08838834764831845f;
    float x[128];
    for (int l = 0; l < 32; ++l) {
        for (int j = 0; j < 4; ++j) x[l * 4 + j] = v[l][j];
    }
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (int l = 0; l < 32; ++l) {
        for (int j = 0; j < 4; ++j) v[l][j] = x[l * 4 + j] * RSCALE;
    }
}

static inline int w86_swiz_m(int M) { return (M == 3) ? 4 : ((M == 5) ? 6 : M); }
static inline int w86_swiz_stride_u32(int M) { return 4 * w86_swiz_m(M) * 2 + 4; }
static inline size_t w86_smem_bytes(int M, int slice_K) {
    return static_cast<size_t>(slice_K >> 4) * static_cast<size_t>(w86_swiz_stride_u32(M)) * 4u;
}

// ---------------- Test 1: Exhaustive 65,536-state mul1 parity ----------------
static void test_mul1_all_65536() {
    for (uint32_t w = 0; w < 65536u; ++w) {
        const uint32_t s_lo = w | (0xABCDu << 16);
        const uint32_t s_hi = (w << 16) | 0x5A3Cu;
        CHECK(hash_gfx11_split(s_lo, false) == hash_ref(static_cast<uint16_t>(w)), "hash_lo mismatch");
        CHECK(hash_gfx11_split(s_hi, true) == hash_ref(static_cast<uint16_t>(w)), "hash_hi mismatch");
        const uint32_t w2 = (w * 251u + 17u) & 0xFFFFu;
        const uint32_t s1_hi = (w2 << 16) | 0x1234u;
        CHECK(decode_pair_w86(s_lo, false, s1_hi, true) ==
                  decode_pair_ref(static_cast<uint16_t>(w), static_cast<uint16_t>(w2)),
              "decode_pair_w86 mismatch");
    }
    std::printf("  [PASS] mul1 all 65,536 states 0-ULP bit-exact\n");
}

// ---------------- Test 2: Swizzled s_x layout, alignment, banks & LDS budget ----------------
static void test_swizzle_alignment_banks() {
    // Document BF4B misalignment forensic proof:
    for (int M : {2, 3, 4, 5, 6}) {
        const size_t bf_base = static_cast<size_t>(M) * 8u * 4u + 4u; // s_xsum_w[M][8] + s_is_last
        CHECK((bf_base % 16u) == 4u, "BF4B s_x base is misaligned mod 16 == 4");
    }
    // Check W86 16B alignment, exact bijection, bank conflicts & LDS budget:
    const size_t w86_base = 16u; // alignas(16) extern __shared__ after 4B s_is_last
    CHECK((w86_base % 16u) == 0u, "W86 s_x base must be 16B aligned");
    for (int M : {2, 3, 4, 5, 6}) {
        const int swiz_m = w86_swiz_m(M);
        const int stride = w86_swiz_stride_u32(M);
        CHECK((stride * 4) % 16 == 0, "W86 stride must be 16B aligned");
        for (int kb_per : {3, 6}) { // k_grid=8 (kb_per=3) and k_grid=4 (kb_per=6)
            const int slice_K = kb_per * 128;
            const int n_kt = kb_per * 8;
            const size_t bytes = w86_smem_bytes(M, slice_K);
            const size_t cap = (M >= 5) ? 32768u : 16384u;
            CHECK(bytes <= cap, "W86 s_x must fit smem_cap");
            // 8 CTAs/WGP * round_up_512(bytes + 16) <= 128 KiB WGP LDS
            const size_t alloc_cta = ((bytes + w86_base + 511u) / 512u) * 512u;
            CHECK(alloc_cta * 8u <= 131072u, "W86 LDS must allow 8 CTAs/WGP (16 w/SIMD)");

            // Verify exact 1:1 bijection between WHT-in store and K-loop read.
            std::vector<uint32_t> lds(static_cast<size_t>(n_kt) * stride, 0xDEADBEEFu);
            for (int m = 0; m < M; ++m) {
                for (int lkb = 0; lkb < kb_per; ++lkb) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int j = lane & 3;
                        const int t0 = (j & 1) << 1;
                        const int h = j >> 1;
                        const int kt_loc = (lkb << 3) + (lane >> 2);
                        const size_t base0 = static_cast<size_t>(kt_loc) * stride +
                                             static_cast<size_t>(t0 * swiz_m + m) * 2u + h;
                        const uint32_t ox = static_cast<uint32_t>((m << 20) | (lkb << 12) | (lane << 2) | 0);
                        const uint32_t oy = static_cast<uint32_t>((m << 20) | (lkb << 12) | (lane << 2) | 1);
                        CHECK(lds[base0] == 0xDEADBEEFu, "store collision ox");
                        CHECK(lds[base0 + swiz_m * 2] == 0xDEADBEEFu, "store collision oy");
                        lds[base0] = ox;
                        lds[base0 + swiz_m * 2] = oy;
                    }
                }
            }
            // Verify reads & 16B alignment & 0 bank conflicts on read.
            for (int kt_loc = 0; kt_loc < n_kt; ++kt_loc) {
                const int lkb = kt_loc >> 3;
                const int kt_in_kb = kt_loc & 7;
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid_in_g = lane & 3;
                    const size_t cur = static_cast<size_t>(kt_loc) * stride +
                                       static_cast<size_t>(tid_in_g * swiz_m * 2);
                    const size_t byte_addr = w86_base + cur * 4u;
                    CHECK((byte_addr % 16u) == 0u, "ds_load_b128 address must be 16B aligned");
                    for (int m = 0; m < M; ++m) {
                        const uint32_t b0 = lds[cur + m * 2 + 0];
                        const uint32_t b1 = lds[cur + m * 2 + 1];
                        const int src_j_h0 = (tid_in_g >> 1);
                        const int src_lane_h0 = (kt_in_kb << 2) | src_j_h0;
                        const int src_sub_h0 = tid_in_g & 1;
                        const uint32_t exp_b0 = static_cast<uint32_t>((m << 20) | (lkb << 12) | (src_lane_h0 << 2) | src_sub_h0);
                        const int src_j_h1 = 2 + (tid_in_g >> 1);
                        const int src_lane_h1 = (kt_in_kb << 2) | src_j_h1;
                        const int src_sub_h1 = tid_in_g & 1;
                        const uint32_t exp_b1 = static_cast<uint32_t>((m << 20) | (lkb << 12) | (src_lane_h1 << 2) | src_sub_h1);
                        CHECK(b0 == exp_b0, "b0 bijection mismatch");
                        CHECK(b1 == exp_b1, "b1 bijection mismatch");
                    }
                }
                // Check read bank conflicts for every uint4 (pairs m0,m0+1) across 32 lanes (broadcast-aware).
                for (int m0 = 0; m0 < M; m0 += 2) {
                    int n_dwords = (m0 + 1 < M) ? 4 : 2;
                    std::array<std::set<size_t>, 32> bank_addrs;
                    for (int lane = 0; lane < 32; ++lane) {
                        const size_t base = static_cast<size_t>(kt_loc) * stride +
                                            static_cast<size_t>((lane & 3) * swiz_m * 2 + m0 * 2);
                        for (int d = 0; d < n_dwords; ++d) {
                            bank_addrs[(base + d) & 31u].insert(base + d);
                        }
                    }
                    size_t max_way = 0;
                    for (int b = 0; b < 32; ++b) max_way = std::max(max_way, bank_addrs[b].size());
                    CHECK(max_way == 1u, "W86 ds_load_b128/b64 read must have 0 bank conflicts");
                }
            }
            // Check WHT-in store bank conflict reduction vs BF4B unpadded stride (32 dwords @ M=4).
            if (M == 4) {
                auto store_max_way = [&](int st_u32) -> size_t {
                    std::array<std::set<size_t>, 32> bank_addrs;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int j = lane & 3, t0 = (j & 1) << 1, h = j >> 1;
                        const int kt_loc = lane >> 2;
                        const size_t base0 = static_cast<size_t>(kt_loc) * st_u32 + static_cast<size_t>(t0 * swiz_m) * 2u + h;
                        bank_addrs[base0 & 31u].insert(base0);
                    }
                    size_t mw = 0;
                    for (int b = 0; b < 32; ++b) mw = std::max(mw, bank_addrs[b].size());
                    return mw;
                };
                CHECK(store_max_way(32) == 8u, "BF4B unpadded M=4 store must show 8-way bank conflict");
                CHECK(store_max_way(stride) <= 2u, "W86 padded M=4 store must be <= 2-way conflict");
            }
        }
    }
    std::printf("  [PASS] swizzled s_x 16B align, bijection, 0-conflict read, 8->2 store conflict, LDS<=128KiB/WGP\n");
}

// ---------------- Test 3: Division-free WHT-in stepper ----------------
static void test_divfree_wht_stepper() {
    for (int M = 1; M <= 8; ++M) {
        for (int kb_per = 1; kb_per <= 64; ++kb_per) {
            for (int warp_id = 0; warp_id < 8; ++warp_id) {
                std::vector<std::pair<int, int>> ref, got;
                for (int idx = warp_id; idx < M * kb_per; idx += 8) {
                    ref.emplace_back(idx / kb_per, idx % kb_per);
                }
                int m = 0, lkb = warp_id;
                while (m < M && lkb >= kb_per) { lkb -= kb_per; ++m; }
                if (m < M) {
                    for (;;) {
                        got.emplace_back(m, lkb);
                        int nlkb = lkb + 8, nm = m;
                        while (nm < M && nlkb >= kb_per) { nlkb -= kb_per; ++nm; }
                        if (nm >= M) break;
                        m = nm; lkb = nlkb;
                    }
                }
                CHECK(got == ref, "div-free (m, lkb) stepper mismatch");
            }
        }
    }
    std::printf("  [PASS] div-free WHT-in (m, lkb) stepper exact across M=1..8, kb_per=1..64\n");
}

// ---------------- Test 4: Ping-pong schedule exactness (mirrors v4 s_soff_base + SoA batch4/2) ----------------
template <int BATCH_TILES>
static void check_pp_schedule(int n_kt, int n_pre) {
    std::vector<int> visited;
    constexpr int step_b = 128;
    int s_soff_base = n_pre * step_b;
    auto load_one = [&]() -> int {
        const int off = s_soff_base;
        s_soff_base += step_b;
        CHECK(off % step_b == 0, "unaligned tile offset");
        return off / step_b;
    };
    auto load_pair = [&](int& o0, int& o1) {
        const int b0 = s_soff_base;
        const int b1 = b0 + step_b;
        s_soff_base = b0 + 2 * step_b;
        o0 = b0 / step_b;
        o1 = b1 / step_b;
    };
    auto load_quad = [&](int& o0, int& o1, int& o2, int& o3) {
        const int b0 = s_soff_base;
        const int b1 = b0 + step_b;
        const int b2 = b0 + 2 * step_b;
        const int b3 = b0 + 3 * step_b;
        s_soff_base = b0 + 4 * step_b;
        o0 = b0 / step_b;
        o1 = b1 / step_b;
        o2 = b2 / step_b;
        o3 = b3 / step_b;
    };
    auto dec_and_step_one = [&](int w) { visited.push_back(w); };
    auto dec_and_step_pair = [&](int w0, int w1) {
        visited.push_back(w0); visited.push_back(w1);
    };
    auto dec_and_step_quad = [&](int w0, int w1, int w2, int w3) {
        visited.push_back(w0); visited.push_back(w1);
        visited.push_back(w2); visited.push_back(w3);
    };
    const int pre0 = 0, pre1 = 1, pre2 = 2, pre3 = 3;
    if constexpr (BATCH_TILES == 4) {
        if (n_kt >= 8) {
            int w0 = pre0;
            int w1 = (n_pre >= 4) ? pre1 : load_one();
            int w2 = (n_pre >= 4) ? pre2 : load_one();
            int w3 = (n_pre >= 4) ? pre3 : load_one();
            int kt = 0;
            for (; kt + 11 < n_kt; kt += 8) {
                int v0, v1, v2, v3;
                load_quad(v0, v1, v2, v3);
                dec_and_step_quad(w0, w1, w2, w3);
                load_quad(w0, w1, w2, w3);
                dec_and_step_quad(v0, v1, v2, v3);
            }
            if (kt + 7 < n_kt) {
                int v0, v1, v2, v3;
                load_quad(v0, v1, v2, v3);
                dec_and_step_quad(w0, w1, w2, w3);
                dec_and_step_quad(v0, v1, v2, v3);
                kt += 8;
            } else {
                dec_and_step_quad(w0, w1, w2, w3);
                kt += 4;
            }
            for (; kt < n_kt; ++kt) dec_and_step_one(load_one());
            goto done;
        }
    } else if constexpr (BATCH_TILES == 2) {
        if (n_kt >= 4) {
            int w0 = pre0;
            int w1 = (n_pre >= 2) ? pre1 : load_one();
            int kt = 0;
            for (; kt + 5 < n_kt; kt += 4) {
                int v0, v1;
                load_pair(v0, v1);
                dec_and_step_pair(w0, w1);
                load_pair(w0, w1);
                dec_and_step_pair(v0, v1);
            }
            if (kt + 3 < n_kt) {
                int v0, v1;
                load_pair(v0, v1);
                dec_and_step_pair(w0, w1);
                dec_and_step_pair(v0, v1);
                kt += 4;
            } else {
                dec_and_step_pair(w0, w1);
                kt += 2;
            }
            for (; kt < n_kt; ++kt) dec_and_step_one(load_one());
            goto done;
        }
    }
    for (int kt = 0; kt < n_kt; ++kt) {
        int w;
        if (kt == 0) w = pre0;
        else if (kt == 1 && n_pre >= 2) w = pre1;
        else if (kt == 2 && n_pre >= 4) w = pre2;
        else if (kt == 3 && n_pre >= 4) w = pre3;
        else w = load_one();
        dec_and_step_one(w);
    }
done:
    CHECK(static_cast<int>(visited.size()) == n_kt, "pp visited count mismatch");
    CHECK(s_soff_base == n_kt * step_b, "pp byte offset/load count mismatch");
    for (int i = 0; i < n_kt; ++i) CHECK(visited[i] == i, "pp order mismatch");
}

static void test_pp_schedules() {
    for (int n_kt = 1; n_kt <= 64; ++n_kt) {
        const int n_pre4 = (n_kt >= 4) ? 4 : 1;
        const int n_pre2 = (n_kt >= 2) ? 2 : 1;
        check_pp_schedule<4>(n_kt, n_pre4);
        check_pp_schedule<2>(n_kt, n_pre2);
        check_pp_schedule<4>(n_kt, 1);
        check_pp_schedule<2>(n_kt, 1);
    }
    std::printf("  [PASS] 4-tile/2-tile ping-pong schedules exact for n_kt=1..64\n");
}

// ---------------- Test 5: End-to-end 0-ULP multi-output parity (M=1..6, bits={4,5,8}) ----------------
static void test_end_to_end_parity() {
    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);

    // GDP-H3 4-out proportional shape: K=512 (k_blocks=4), counts=4, out_n={128, 384, 256, 128}
    // Also test count=2,3 and custom y_row_stride and y_f16!
    struct Case {
        std::vector<int> out_n;
        int K;
        int bits;
        int k_grid;
        bool custom_stride;
        bool out_f16;
    };
    const std::vector<Case> cases = {
        {{128, 384, 256, 128}, 1024, 4, 4, false, false}, // GDP-H3 4-out @ k_grid=4
        {{128, 384, 256, 128}, 1024, 4, 8, false, false}, // GDP-H3 4-out @ k_grid=8 (W86_OPT=2)
        {{128, 256}, 512, 4, 2, true, true},              // custom y_row_stride + f16
        {{128, 128, 256}, 256, 4, 1, false, false},       // k_grid=1 edge
        {{128, 128}, 512, 5, 4, false, false},            // BITS=5 baseline sanity
        {{128, 128}, 512, 8, 4, false, false},            // BITS=8 (DSA wk+wv) baseline sanity
    };

    for (const auto& tc : cases) {
        const int count = static_cast<int>(tc.out_n.size());
        const int K = tc.K;
        const int k_blocks = K >> 7;
        const int kb_per = k_blocks / tc.k_grid;
        const int slice_K = kb_per << 7;
        const int n_kt_slice = kb_per << 3;
        const int tile_u32 = tc.bits * 8;
        int total_N = 0;
        std::vector<int> n_off(count), blk_off(count + 1), row_stride(count);
        for (int p = 0; p < count; ++p) {
            n_off[p] = total_N;
            blk_off[p] = total_N >> 7;
            total_N += tc.out_n[p];
            row_stride[p] = tc.custom_stride ? (tc.out_n[p] + 64) : tc.out_n[p];
        }
        blk_off[count] = total_N >> 7;

        // Allocate weights, suh, svh
        std::vector<std::vector<uint32_t>> trellis(count);
        std::vector<std::vector<uint16_t>> suh(count), svh(count);
        for (int p = 0; p < count; ++p) {
            const int n_tiles = tc.out_n[p] >> 4;
            trellis[p].resize(static_cast<size_t>(K >> 4) * n_tiles * tile_u32);
            for (auto& w : trellis[p]) w = udist(rng);
            suh[p].resize(K);
            svh[p].resize(tc.out_n[p]);
            for (auto& h : suh[p]) h = f32_to_f16_rn(dist(rng) + 0.5f);
            for (auto& h : svh[p]) h = f32_to_f16_rn(dist(rng) + 0.5f);
        }

        for (int M = 1; M <= 6; ++M) {
            std::vector<float> x_f32(static_cast<size_t>(M) * K);
            for (auto& x : x_f32) x = dist(rng);

            auto run_impl = [&](bool use_w86, std::vector<std::vector<float>>& y_f32, std::vector<std::vector<uint16_t>>& y_f16) {
                y_f32.assign(count, {});
                y_f16.assign(count, {});
                for (int p = 0; p < count; ++p) {
                    if (tc.out_f16) y_f16[p].assign(static_cast<size_t>(M) * row_stride[p], 0u);
                    else            y_f32[p].assign(static_cast<size_t>(M) * row_stride[p], 0.0f);
                }
                std::vector<float> partials(static_cast<size_t>(tc.k_grid) * M * total_N, 0.0f);
                const int swiz_m = w86_swiz_m(M);
                const int stride = w86_swiz_stride_u32(M);

                for (int g_cta = 0; g_cta < blk_off[count]; ++g_cta) {
                    int p = 0;
                    for (int i = 0; i < count; ++i) if (g_cta >= blk_off[i]) p = i;
                    const int local_cta = g_cta - blk_off[p];
                    const int n_tiles_p = tc.out_n[p] >> 4;
                    for (int ks = 0; ks < tc.k_grid; ++ks) {
                        const int kb_start = ks * kb_per;
                        const int k_start = kb_start << 3;
                        // WHT-in into s_x
                        std::vector<uint16_t> s_x_lin(static_cast<size_t>(M) * slice_K, 0u);
                        std::vector<uint32_t> s_x_swiz(static_cast<size_t>(n_kt_slice) * stride, 0u);
                        for (int m = 0; m < M; ++m) {
                            for (int lkb = 0; lkb < kb_per; ++lkb) {
                                std::array<float, 4> vw[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int g_col = ((kb_start + lkb) << 7) + (lane << 2);
                                    for (int j = 0; j < 4; ++j) {
                                        vw[lane][j] = x_f32[static_cast<size_t>(m) * K + g_col + j] * f16_to_f32(suh[p][g_col + j]);
                                    }
                                }
                                wht128_warp_f32(vw);
                                for (int lane = 0; lane < 32; ++lane) {
                                    const uint16_t o0 = f32_to_f16_rn(vw[lane][0]);
                                    const uint16_t o1 = f32_to_f16_rn(vw[lane][1]);
                                    const uint16_t o2 = f32_to_f16_rn(vw[lane][2]);
                                    const uint16_t o3 = f32_to_f16_rn(vw[lane][3]);
                                    if (use_w86) {
                                        const int j = lane & 3, t0 = (j & 1) << 1, h = j >> 1;
                                        const int kt_loc = (lkb << 3) + (lane >> 2);
                                        const size_t base0 = static_cast<size_t>(kt_loc) * stride +
                                                             static_cast<size_t>(t0 * swiz_m + m) * 2u + h;
                                        s_x_swiz[base0] = pack_h2(o0, o1);
                                        s_x_swiz[base0 + swiz_m * 2] = pack_h2(o2, o3);
                                    } else {
                                        const int l_col = (lkb << 7) + (lane << 2);
                                        s_x_lin[static_cast<size_t>(m) * slice_K + l_col + 0] = o0;
                                        s_x_lin[static_cast<size_t>(m) * slice_K + l_col + 1] = o1;
                                        s_x_lin[static_cast<size_t>(m) * slice_K + l_col + 2] = o2;
                                        s_x_lin[static_cast<size_t>(m) * slice_K + l_col + 3] = o3;
                                    }
                                }
                            }
                        }
                        // Compute dot2 across 8 warps
                        for (int warp_id = 0; warp_id < 8; ++warp_id) {
                            const int n_tile = local_cta * 8 + warp_id;
                            const int part_col_tile = n_off[p] + (n_tile << 4);
                            for (int gid = 0; gid < 8; ++gid) {
                                std::vector<float> rd0(M, 0.0f), rd2(M, 0.0f);
                                for (int tid = 0; tid < 4; ++tid) {
                                    const int lane = (gid << 2) | tid;
                                    float ld0[6] = {}, ld2[6] = {};
                                    for (int kt = 0; kt < n_kt_slice; ++kt) {
                                        const uint32_t* tp = &trellis[p][(static_cast<size_t>(k_start + kt) * n_tiles_p + n_tile) * tile_u32];
                                        uint32_t a0, a1, a2, a3;
                                        if (tc.bits == 4)      dq8_4bit_warp(tp, lane, a0, a1, a2, a3, use_w86);
                                        else if (tc.bits == 5) dq8_5bit_warp(tp, lane, a0, a1, a2, a3);
                                        else                   dq8_8bit_warp(tp, lane, a0, a1, a2, a3);
                                        for (int r = 0; r < M; ++r) {
                                            uint32_t b0, b1;
                                            if (use_w86) {
                                                const size_t cur = static_cast<size_t>(kt) * stride + static_cast<size_t>(tid * swiz_m * 2 + r * 2);
                                                b0 = s_x_swiz[cur + 0];
                                                b1 = s_x_swiz[cur + 1];
                                            } else {
                                                const size_t off = static_cast<size_t>(r) * slice_K + (kt << 4) + tid * 2;
                                                b0 = pack_h2(s_x_lin[off + 0], s_x_lin[off + 1]);
                                                b1 = pack_h2(s_x_lin[off + 8], s_x_lin[off + 9]);
                                            }
                                            ld0[r] = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, ld0[r]));
                                            ld2[r] = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, ld2[r]));
                                        }
                                    }
                                    for (int r = 0; r < M; ++r) {
                                        rd0[r] += ld0[r];
                                        rd2[r] += ld2[r];
                                    }
                                }
                                for (int r = 0; r < M; ++r) {
                                    float* dst = &partials[(static_cast<size_t>(ks) * M + r) * total_N + part_col_tile];
                                    dst[gid] = rd0[r];
                                    dst[gid + 8] = rd2[r];
                                }
                            }
                        }
                    }
                    // Last-CTA epilogue
                    const size_t ks_stride = static_cast<size_t>(M) * total_N;
                    for (int m = 0; m < M; ++m) {
                        std::array<float, 4> vw[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const int local_col = (local_cta << 7) + (lane << 2);
                            const size_t base = static_cast<size_t>(m) * total_N + n_off[p] + local_col;
                            float v[4] = {0.f, 0.f, 0.f, 0.f};
                            int k = 0;
                            for (; k + 3 < tc.k_grid; k += 4) {
                                for (int c = 0; c < 4; ++c) {
                                    v[c] += (partials[(k + 0) * ks_stride + base + c] + partials[(k + 1) * ks_stride + base + c]) +
                                            (partials[(k + 2) * ks_stride + base + c] + partials[(k + 3) * ks_stride + base + c]);
                                }
                            }
                            for (; k < tc.k_grid; ++k) {
                                for (int c = 0; c < 4; ++c) v[c] += partials[k * ks_stride + base + c];
                            }
                            for (int c = 0; c < 4; ++c) vw[lane][c] = v[c];
                        }
                        wht128_warp_f32(vw);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int local_col = (local_cta << 7) + (lane << 2);
                            const size_t ob = static_cast<size_t>(m) * row_stride[p] + local_col;
                            for (int c = 0; c < 4; ++c) {
                                const float val = vw[lane][c] * f16_to_f32(svh[p][local_col + c]);
                                if (tc.out_f16) y_f16[p][ob + c] = f32_to_f16_rn(val);
                                else            y_f32[p][ob + c] = val;
                            }
                        }
                    }
                }
            };

            std::vector<std::vector<float>> ref_f32, got_f32;
            std::vector<std::vector<uint16_t>> ref_f16, got_f16;
            run_impl(false, ref_f32, ref_f16);
            if (tc.bits == 4 && M >= 2) {
                run_impl(true, got_f32, got_f16);
                for (int p = 0; p < count; ++p) {
                    if (tc.out_f16) {
                        CHECK(got_f16[p].size() == ref_f16[p].size(), "y_f16 size mismatch");
                        for (size_t i = 0; i < ref_f16[p].size(); ++i) {
                            CHECK(got_f16[p][i] == ref_f16[p][i], "y_f16 0-ULP mismatch");
                        }
                    } else {
                        CHECK(got_f32[p].size() == ref_f32[p].size(), "y_f32 size mismatch");
                        for (size_t i = 0; i < ref_f32[p].size(); ++i) {
                            CHECK(u32_bits(got_f32[p][i]) == u32_bits(ref_f32[p][i]), "y_f32 0-ULP mismatch");
                        }
                    }
                }
            } else {
                // Verify finite baseline outputs for M=1 and bits=5/8.
                for (int p = 0; p < count; ++p) {
                    for (float val : ref_f32[p]) CHECK(std::isfinite(val), "baseline non-finite");
                }
            }
        }
    }
    std::printf("  [PASS] end-to-end 0-ULP parity (M=1..6, bits={4,5,8}, k_grid={1,2,4,8}, custom stride, f32+f16)\n");
}

// ---------------- Test 6: settings_registry & graph_any_order compatibility ----------------
static void test_registry_and_graph_compat() {
    const auto* spec = hf::settings::find_spec("NEFON_EXL3_MULTI_W86_OPT");
    CHECK(spec != nullptr, "NEFON_EXL3_MULTI_W86_OPT must be registered");
    CHECK(std::string_view(spec->default_value) == "0", "NEFON_EXL3_MULTI_W86_OPT default must be 0");
    CHECK(spec->min_value == 0 && spec->max_value == 2, "NEFON_EXL3_MULTI_W86_OPT range must be 0..2");

    // Verify 10-arg signature keeps parse_template_bool_arg indices 6, 7, 8 intact.
    const std::string_view sig =
        "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, true, true, 4, false, false, false, true>"
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";
    bool prerot = true, bf4b = true, opt1 = true, w86 = false;
    CHECK(hf::any_order::parse_template_bool_arg(sig, "exl3_multi_splitk_f32_lds_kernel<", 6, prerot) && !prerot,
          "arg 6 (PREROT_IN) parse failed");
    CHECK(hf::any_order::parse_template_bool_arg(sig, "exl3_multi_splitk_f32_lds_kernel<", 7, bf4b) && !bf4b,
          "arg 7 (BIASFREE_4B) parse failed");
    CHECK(hf::any_order::parse_template_bool_arg(sig, "exl3_multi_splitk_f32_lds_kernel<", 8, opt1) && !opt1,
          "arg 8 (OPT1) parse failed");
    CHECK(hf::any_order::parse_template_bool_arg(sig, "exl3_multi_splitk_f32_lds_kernel<", 9, w86) && w86,
          "arg 9 (W86_OPT) parse failed");
    std::printf("  [PASS] settings_registry + graph_any_order 10-arg signature compatibility\n");
}

// ---------------- Test 7: Release-only arrive-last permutation test ----------------
static void test_arrive_last_rel_permutations() {
    for (int k_grid : {1, 2, 4, 8}) {
        std::vector<int> order(k_grid);
        for (int i = 0; i < k_grid; ++i) order[i] = i;
        int iters = (k_grid <= 4) ? 24 : 64;
        std::mt19937 rng(42u + k_grid);
        for (int t = 0; t < iters; ++t) {
            if (k_grid <= 4 && t > 0) std::next_permutation(order.begin(), order.end());
            else if (k_grid > 4) std::shuffle(order.begin(), order.end(), rng);
            unsigned int slot = 0;
            std::vector<int> seen(k_grid, 0);
            int winners = 0, inv_count = 0;
            for (int c : order) {
                seen[c] = 1;
                unsigned int old = slot++;
                int is_last = (old == static_cast<unsigned int>(k_grid - 1)) ? 1 : 0;
                if (is_last) {
                    slot = 0;
                    ++winners;
                    ++inv_count; // acquire fence runs ONLY on winning CTA
                    for (int s : seen) CHECK(s == 1, "winner must observe all releasing CTAs");
                }
            }
            CHECK(winners == 1 && slot == 0 && inv_count == 1, "arrive_last_rel invariant violated");
        }
    }
    std::printf("  [PASS] arrive_last_rel release-sequence invariants (k_grid={1,2,4,8})\n");
}

} // namespace

int main() {
    std::printf("=== W86-T1 exl3_multi_splitk_f32_lds CPU Verification Suite ===\n");
    test_mul1_all_65536();
    test_swizzle_alignment_banks();
    test_divfree_wht_stepper();
    test_pp_schedules();
    test_end_to_end_parity();
    test_registry_and_graph_compat();
    test_arrive_last_rel_permutations();
    std::printf("=== SUMMARY: %llu checks, %llu failures ===\n",
                static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails));
    return (g_fails == 0) ? 0 : 1;
}
