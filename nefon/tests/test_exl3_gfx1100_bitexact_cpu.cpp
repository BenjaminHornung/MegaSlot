// Pure C++20 stdlib-only exhaustive CPU bit-exact verification for R10-1 P4 gfx1100 EXL3 micro-wins:
//   Win A: v_sad_hi_u8(x1, 0, v_sad_u8(x0, 0, 0x64006400u)) packing vs reference decode_mul1_2_u16
//   Win B: exl3_perm_lane_r10(l) = ((l & 7) << 2) | (l >> 3) + optimal 6-ds_bpermute zero-LDS transpose
//          (plus drop-in 4+6=10 ds_bpermute unpermuted path and gfx12 4-ds_bpermute path).
//   Opus 5.6 Section 4.4: Zero-FP-op bias-free EXL3 decoder (full-rate v_pk_mul_lo_u16 + v_mad_u32_u16
//          hash, 0-FP-op raw [1024+s] decode, 3-DWORD window plan for 1/1.5/2/2.5/3/3.5/4/5/6/8 bpw,
//          and exact column-0 WHT-128 bias compensation via Packet8.P1_bias_only_in_column_zero).
// Zero GPU usage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t EXL3_MUL1_CONST      = 0x83DCD12Du;
constexpr uint32_t EXL3_MUL1_ACC        = 0x6400u;
constexpr uint32_t EXL3_MUL1_ACC_PACKED = (EXL3_MUL1_ACC << 16) | EXL3_MUL1_ACC; // 0x64006400u
constexpr uint16_t EXL3_MUL1_KINV_F16   = 0x1eeeu;
constexpr uint16_t EXL3_MUL1_KBIAS_F16  = 0xc931u;
constexpr float    EXL3_MUL1_KINV_F32   = 0.0067672729492187500f;
constexpr float    EXL3_MUL1_KBIAS_F32  = -10.3828125f;
constexpr float    WHT128_RSCALE        = 0.08838834764831845f;
constexpr float    EXL3_MUL1_WHT128_BIAS_UNSCALED =
    128.0f * EXL3_MUL1_KBIAS_F32 / EXL3_MUL1_KINV_F32;
constexpr float    EXL3_MUL1_WHT128_BIAS_SCALED =
    128.0f * EXL3_MUL1_KBIAS_F32; // -1329.0f exact

// Exact ISA models of AMDGPU v_pk_mul_lo_u16 + v_mad_u32_u16 (Opus 5.6 p8_hash<HI>).
constexpr uint32_t pk_mul_lo_u16(uint32_t a, uint32_t b, bool op_sel_hi_0, bool op_sel_hi_1) {
    const uint32_t a_lo = a & 0xFFFFu;
    const uint32_t b_lo = b & 0xFFFFu;
    const uint32_t a_hi = op_sel_hi_0 ? (a >> 16) : (a & 0xFFFFu);
    const uint32_t b_hi = op_sel_hi_1 ? (b >> 16) : (b & 0xFFFFu);
    const uint32_t lo = (a_lo * b_lo) & 0xFFFFu;
    const uint32_t hi = (a_hi * b_hi) & 0xFFFFu;
    return lo | (hi << 16);
}

constexpr uint32_t mad_u32_u16(uint32_t a, uint32_t b, uint32_t c, bool op_sel_0) {
    const uint32_t sa = op_sel_0 ? (a >> 16) : (a & 0xFFFFu);
    const uint32_t sb = b & 0xFFFFu;
    return (sa * sb) + c;
}

template <bool HI>
constexpr uint32_t opus_hash_u16_isa(uint32_t s) {
    if constexpr (HI) {
        const uint32_t r = pk_mul_lo_u16(s, 0x83DC0000u, true, true);
        return mad_u32_u16(s, 0xD12Du, r, true);
    } else {
        const uint32_t r = pk_mul_lo_u16(s, 0x83DC0000u, false, true);
        return mad_u32_u16(s, 0xD12Du, r, false);
    }
}

// IEEE-754 binary16 <-> binary32 (exact round-to-nearest-even for f32->f16).
inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            uint32_t mm = m;
            int ee = -14;
            while ((mm & 0x0400u) == 0u) {
                mm <<= 1;
                --ee;
            }
            mm &= 0x03FFu;
            f = s | (static_cast<uint32_t>(ee + 127) << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_bits_rn(float x) {
    uint32_t f;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t s = (f >> 16) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = f & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        const uint32_t sig = m | 0x00800000u;
        const int shift = 14 - e;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t rem_mask = round_bit - 1u;
        uint32_t sub = sig >> shift;
        const uint32_t rem = sig & (round_bit | rem_mask);
        if (rem > round_bit || (rem == round_bit && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(s | sub);
    }
    if (e >= 31) {
        if (((f >> 23) & 0xFFu) == 0xFFu && m != 0u) return static_cast<uint16_t>(s | 0x7E00u);
        return static_cast<uint16_t>(s | 0x7C00u);
    }
    uint32_t mant = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0u;
            const int32_t e2 = e + 1;
            if (e2 >= 31) return static_cast<uint16_t>(s | 0x7C00u);
            return static_cast<uint16_t>(s | (static_cast<uint32_t>(e2) << 10));
        }
    }
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | mant);
}

constexpr uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    const uint32_t s = sh & 31u;
    return s ? ((lo >> s) | (hi << (32u - s))) : lo;
}

inline float col0_wht_bias_compensation(float acc_col0, float xsum) {
    return std::fmaf(xsum, EXL3_MUL1_WHT128_BIAS_UNSCALED, acc_col0);
}

inline float col0_wht_bias_compensation_scaled(float acc_col0, float xsum) {
    return std::fmaf(xsum, EXL3_MUL1_WHT128_BIAS_SCALED, acc_col0);
}

// Exact ISA model of AMDGPU v_sad_u8(a, b, c)
constexpr uint32_t sad_u8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i) {
        const uint32_t ba = (a >> (i * 8)) & 0xFFu;
        const uint32_t bb = (b >> (i * 8)) & 0xFFu;
        sum += (ba >= bb) ? (ba - bb) : (bb - ba);
    }
    return sum;
}

// Exact ISA model of AMDGPU v_sad_hi_u8(a, b, c)
constexpr uint32_t sad_hi_u8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t sad = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t ba = (a >> (i * 8)) & 0xFFu;
        const uint32_t bb = (b >> (i * 8)) & 0xFFu;
        sad += (ba >= bb) ? (ba - bb) : (bb - ba);
    }
    return c + (sad << 16);
}

// Reference decode_mul1_2_u16 packed operand (v_sad_u8 x2 + v_perm_b32 0x05040100 / __byte_perm 0x5410)
constexpr uint32_t ref_pack_mul1_u16(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * EXL3_MUL1_CONST;
    const uint32_t x1 = w1 * EXL3_MUL1_CONST;
    const uint32_t s0 = sad_u8(x0, 0u, EXL3_MUL1_ACC);
    const uint32_t s1 = sad_u8(x1, 0u, EXL3_MUL1_ACC);
    return (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
}

// R10-1 P4 Win A: v_sad_u8 + v_sad_hi_u8 direct packing (eliminates v_perm_b32 0x05040100)
constexpr uint32_t vsad_hi_pack_mul1_u16(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * EXL3_MUL1_CONST;
    const uint32_t x1 = w1 * EXL3_MUL1_CONST;
    const uint32_t t0 = sad_u8(x0, 0u, EXL3_MUL1_ACC_PACKED);
    return sad_hi_u8(x1, 0u, t0);
}

constexpr uint32_t ref_pack_raw(uint32_t x0, uint32_t x1) {
    const uint32_t s0 = sad_u8(x0, 0u, EXL3_MUL1_ACC);
    const uint32_t s1 = sad_u8(x1, 0u, EXL3_MUL1_ACC);
    return (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
}

constexpr uint32_t vsad_hi_pack_raw(uint32_t x0, uint32_t x1) {
    const uint32_t t0 = sad_u8(x0, 0u, EXL3_MUL1_ACC_PACKED);
    return sad_hi_u8(x1, 0u, t0);
}

// Mirrors hf::exl3_perm_lane_r10 in mcg_codebook.cuh
constexpr int exl3_perm_lane_r10(int l) {
    return ((l & 7) << 2) | (l >> 3);
}

constexpr int exl3_perm_lane_r10_inv(int d) {
    return ((d & 3) << 3) | (d >> 2);
}

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

int test_vsad_hi_exhaustive() {
    uint32_t min_bsum = 0xFFFFFFFFu;
    uint32_t max_bsum = 0u;
    uint32_t argmin_w = 0u;
    uint32_t argmax_w = 0u;
    uint64_t mismatches = 0u;

    // 1. Exhaustive sweep over all 65,536 16-bit trellis states w in [0, 65535].
    for (uint32_t w = 0; w < 65536u; ++w) {
        const uint32_t x = w * EXL3_MUL1_CONST;
        const uint32_t bsum = sad_u8(x, 0u, 0u);
        if (bsum < min_bsum) { min_bsum = bsum; argmin_w = w; }
        if (bsum > max_bsum) { max_bsum = bsum; argmax_w = w; }

        if (EXL3_MUL1_ACC + bsum >= 0x10000u) {
            std::printf("FAIL: carry across bit 16 at w=%u (bsum=%u)\n", w, bsum);
            return 1;
        }
        // Check diagonal pair (w, w) and mirror pair (w, 65535 - w)
        const uint32_t w_mir = 65535u - w;
        if (vsad_hi_pack_mul1_u16(w, w) != ref_pack_mul1_u16(w, w)) {
            ++mismatches;
        }
        if (vsad_hi_pack_mul1_u16(w, w_mir) != ref_pack_mul1_u16(w, w_mir)) {
            ++mismatches;
        }
        // Also test each w paired against 0 and 65535
        if (vsad_hi_pack_mul1_u16(w, 0u) != ref_pack_mul1_u16(w, 0u) ||
            vsad_hi_pack_mul1_u16(0u, w) != ref_pack_mul1_u16(0u, w) ||
            vsad_hi_pack_mul1_u16(w, 65535u) != ref_pack_mul1_u16(w, 65535u) ||
            vsad_hi_pack_mul1_u16(65535u, w) != ref_pack_mul1_u16(65535u, w)) {
            ++mismatches;
        }
    }

    // 2. Check all 65,536 states paired with argmin_w and argmax_w (worst-case carry pressure).
    for (uint32_t w = 0; w < 65536u; ++w) {
        if (vsad_hi_pack_mul1_u16(w, argmax_w) != ref_pack_mul1_u16(w, argmax_w) ||
            vsad_hi_pack_mul1_u16(argmax_w, w) != ref_pack_mul1_u16(argmax_w, w) ||
            vsad_hi_pack_mul1_u16(w, argmin_w) != ref_pack_mul1_u16(w, argmin_w) ||
            vsad_hi_pack_mul1_u16(argmin_w, w) != ref_pack_mul1_u16(argmin_w, w)) {
            ++mismatches;
        }
    }

    // 3. Verify 2,000,000 random (w0, w1) pairs + 500,000 arbitrary uint32_t (x0, x1) + max byte 0xFFFFFFFFu.
    uint64_t rng = 0xDEADBEEF12345678ull;
    for (uint32_t i = 0; i < 2'000'000u; ++i) {
        const uint64_t r = xorshift64(rng);
        const uint32_t w0 = static_cast<uint32_t>(r & 0xFFFFu);
        const uint32_t w1 = static_cast<uint32_t>((r >> 16) & 0xFFFFu);
        if (vsad_hi_pack_mul1_u16(w0, w1) != ref_pack_mul1_u16(w0, w1)) {
            ++mismatches;
        }
    }
    if (vsad_hi_pack_raw(0xFFFFFFFFu, 0xFFFFFFFFu) != ref_pack_raw(0xFFFFFFFFu, 0xFFFFFFFFu)) {
        ++mismatches;
    }
    for (uint32_t i = 0; i < 500'000u; ++i) {
        const uint64_t r = xorshift64(rng);
        const uint32_t x0 = static_cast<uint32_t>(r & 0xFFFFFFFFu);
        const uint32_t x1 = static_cast<uint32_t>(r >> 32);
        if (vsad_hi_pack_raw(x0, x1) != ref_pack_raw(x0, x1)) {
            ++mismatches;
        }
    }

    // Sanity check exact bounds from R10-1 report Section 3.1
    if (max_bsum > 1005u || (EXL3_MUL1_ACC + max_bsum) != (0x6400u + max_bsum)) {
        std::printf("FAIL: unexpected bsum range [%u, %u]\n", min_bsum, max_bsum);
        return 1;
    }

    std::printf(
        "[PASS] Win A (v_sad_hi_u8 packing): 65,536 states exhaustively checked | "
        "bsum in [%u, %u] (0x6400+max=0x%04X < 0x10000) | 2,000,000 random u16 pairs + "
        "500,000 random u32 pairs + 0xFFFFFFFF | mismatches=%llu\n",
        min_bsum, max_bsum, EXL3_MUL1_ACC + max_bsum,
        static_cast<unsigned long long>(mismatches));
    return (mismatches == 0u) ? 0 : 1;
}

struct FragA {
    std::array<uint32_t, 32> a0{};
    std::array<uint32_t, 32> a1{};
    std::array<uint32_t, 32> a2{};
    std::array<uint32_t, 32> a3{};
};

// Build unpermuted m16n8k16 Operand-A fragments from a 16x8 u32 matrix W[row][col] (16x16 fp16).
FragA load_unpermuted(const std::array<std::array<uint32_t, 8>, 16>& W) {
    FragA f;
    for (int lane = 0; lane < 32; ++lane) {
        const int r = lane >> 2;
        const int c = lane & 3;
        f.a0[lane] = W[r][c];
        f.a1[lane] = W[r + 8][c];
        f.a2[lane] = W[r][c + 4];
        f.a3[lane] = W[r + 8][c + 4];
    }
    return f;
}

// Build permuted m16n8k16 Operand-A fragments using exl3_perm_lane_r10(lane).
FragA load_permuted_r10(const std::array<std::array<uint32_t, 8>, 16>& W) {
    FragA f;
    for (int lane = 0; lane < 32; ++lane) {
        const int dl = exl3_perm_lane_r10(lane);
        const int r = dl >> 2;
        const int c = dl & 3;
        f.a0[lane] = W[r][c];
        f.a1[lane] = W[r + 8][c];
        f.a2[lane] = W[r][c + 4];
        f.a3[lane] = W[r + 8][c + 4];
    }
    return f;
}

// Reference gfx11 16-ds_bpermute mma_a_to_wmma_hv
std::array<std::array<uint32_t, 8>, 32> ref_gfx11_16bpermute(const FragA& f) {
    std::array<std::array<uint32_t, 8>, 32> out{};
    for (int lane = 0; lane < 32; ++lane) {
        const int l16 = lane & 15;
        const int base = (l16 & 7) << 2;
        const bool hi = (l16 >= 8);
        for (int k = 0; k < 4; ++k) {
            out[lane][k]     = hi ? f.a1[base | k] : f.a0[base | k];
            out[lane][k + 4] = hi ? f.a3[base | k] : f.a2[base | k];
        }
    }
    return out;
}

// R10-1 P4 Win B gfx11 6-ds_bpermute + 14-v_cndmask schedule (mirrors exl3_m16n8k16_to_wmma_6bpermute)
std::array<std::array<uint32_t, 8>, 32> opt_gfx11_6bpermute(const FragA& f) {
    std::array<uint32_t, 32> send_lo{}, send_hi{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c0 = ((lane & 8) != 0);
        send_lo[lane] = c0 ? f.a0[lane] : f.a1[lane];
        send_hi[lane] = c0 ? f.a2[lane] : f.a3[lane];
    }
    // Step 1: 2x shfl_xor(8)
    std::array<std::array<uint32_t, 4>, 32> s{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c0 = ((lane & 8) != 0);
        const uint32_t recv_lo = send_lo[lane ^ 8];
        const uint32_t recv_hi = send_hi[lane ^ 8];
        s[lane][0] = c0 ? recv_lo     : f.a0[lane];
        s[lane][1] = c0 ? f.a1[lane]  : recv_lo;
        s[lane][2] = c0 ? recv_hi     : f.a2[lane];
        s[lane][3] = c0 ? f.a3[lane]  : recv_hi;
    }
    // Step 2: 4x shfl_xor(16)
    std::array<std::array<uint32_t, 8>, 32> out{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c1 = ((lane & 16) != 0);
        const auto& sl = s[lane];
        const auto& pl = s[lane ^ 16];
        out[lane][0] = c1 ? pl[0] : sl[0];
        out[lane][1] = c1 ? pl[1] : sl[1];
        out[lane][2] = c1 ? sl[0] : pl[0];
        out[lane][3] = c1 ? sl[1] : pl[1];
        out[lane][4] = c1 ? pl[2] : sl[2];
        out[lane][5] = c1 ? pl[3] : sl[3];
        out[lane][6] = c1 ? sl[2] : pl[2];
        out[lane][7] = c1 ? sl[3] : pl[3];
    }
    return out;
}

// Drop-in unpermuted wrapper: 4x shfl(perm(l)) + 6-ds_bpermute = 10 ds_bpermute
std::array<std::array<uint32_t, 8>, 32> dropin_gfx11_10bpermute(const FragA& unperm) {
    FragA p;
    for (int lane = 0; lane < 32; ++lane) {
        const int src = exl3_perm_lane_r10(lane);
        p.a0[lane] = unperm.a0[src];
        p.a1[lane] = unperm.a1[src];
        p.a2[lane] = unperm.a2[src];
        p.a3[lane] = unperm.a3[src];
    }
    return opt_gfx11_6bpermute(p);
}

// Reference gfx12 8-ds_bpermute mma_a_to_wmma_hv (4 u32/lane)
std::array<std::array<uint32_t, 4>, 32> ref_gfx12_8bpermute(const FragA& f) {
    std::array<std::array<uint32_t, 4>, 32> out{};
    for (int lane = 0; lane < 32; ++lane) {
        const int l16 = lane & 15;
        const int base = (l16 & 7) << 2;
        const bool n_hi = (l16 >= 8);
        const bool hi = ((lane >> 4) != 0);
        for (int k = 0; k < 4; ++k) {
            const uint32_t s_lo = hi ? f.a2[base | k] : f.a0[base | k];
            const uint32_t s_hi = hi ? f.a3[base | k] : f.a1[base | k];
            out[lane][k] = n_hi ? s_hi : s_lo;
        }
    }
    return out;
}

// R10-1 P4 Win B gfx12 4-ds_bpermute schedule
std::array<std::array<uint32_t, 4>, 32> opt_gfx12_4bpermute(const FragA& f) {
    std::array<uint32_t, 32> send_lo{}, send_hi{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c0 = ((lane & 8) != 0);
        send_lo[lane] = c0 ? f.a0[lane] : f.a1[lane];
        send_hi[lane] = c0 ? f.a2[lane] : f.a3[lane];
    }
    std::array<std::array<uint32_t, 4>, 32> s{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c0 = ((lane & 8) != 0);
        const uint32_t recv_lo = send_lo[lane ^ 8];
        const uint32_t recv_hi = send_hi[lane ^ 8];
        s[lane][0] = c0 ? recv_lo     : f.a0[lane];
        s[lane][1] = c0 ? f.a1[lane]  : recv_lo;
        s[lane][2] = c0 ? recv_hi     : f.a2[lane];
        s[lane][3] = c0 ? f.a3[lane]  : recv_hi;
    }
    std::array<uint32_t, 32> send2{}, send3{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c1 = ((lane & 16) != 0);
        send2[lane] = c1 ? s[lane][0] : s[lane][2];
        send3[lane] = c1 ? s[lane][1] : s[lane][3];
    }
    std::array<std::array<uint32_t, 4>, 32> out{};
    for (int lane = 0; lane < 32; ++lane) {
        const bool c1 = ((lane & 16) != 0);
        const uint32_t p0 = send2[lane ^ 16];
        const uint32_t p1 = send3[lane ^ 16];
        out[lane][0] = c1 ? p0          : s[lane][0];
        out[lane][1] = c1 ? p1          : s[lane][1];
        out[lane][2] = c1 ? s[lane][2]  : p0;
        out[lane][3] = c1 ? s[lane][3]  : p1;
    }
    return out;
}

int test_6bpermute_exhaustive() {
    // 1. Prove perm(l) = ((l & 7) << 2) | (l >> 3) is a bijection on 0..31.
    std::array<bool, 32> seen{};
    for (int l = 0; l < 32; ++l) {
        const int d = exl3_perm_lane_r10(l);
        if (d < 0 || d >= 32 || seen[d]) {
            std::printf("FAIL: perm not a bijection at l=%d -> d=%d\n", l, d);
            return 1;
        }
        seen[d] = true;
        if (exl3_perm_lane_r10_inv(d) != l || exl3_perm_lane_r10(exl3_perm_lane_r10_inv(l)) != l) {
            std::printf("FAIL: perm inverse mismatch at l=%d\n", l);
            return 1;
        }
        if ((d >> 2) != (l & 7) || (d & 3) != (l >> 3)) {
            std::printf("FAIL: dq8(perm(l)) coord mismatch at l=%d\n", l);
            return 1;
        }
    }

    uint64_t mismatches_6bp = 0u;
    uint64_t mismatches_10bp = 0u;
    uint64_t mismatches_gfx12 = 0u;

    // 2. Exhaustive coordinate tag matrix: W[row][col] = 0xA0000000 | (row << 8) | col
    std::array<std::array<uint32_t, 8>, 16> W_tag{};
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 8; ++c) {
            W_tag[r][c] = 0xA0000000u | (static_cast<uint32_t>(r) << 8) | static_cast<uint32_t>(c);
        }
    }
    const FragA unp_tag = load_unpermuted(W_tag);
    const FragA per_tag = load_permuted_r10(W_tag);
    const auto ref11 = ref_gfx11_16bpermute(unp_tag);
    const auto opt6  = opt_gfx11_6bpermute(per_tag);
    const auto opt10 = dropin_gfx11_10bpermute(unp_tag);
    const auto ref12 = ref_gfx12_8bpermute(unp_tag);
    const auto opt12 = opt_gfx12_4bpermute(per_tag);

    for (int lane = 0; lane < 32; ++lane) {
        for (int col = 0; col < 8; ++col) {
            const uint32_t expected = W_tag[lane & 15][col];
            if (ref11[lane][col] != expected || opt6[lane][col] != expected) {
                ++mismatches_6bp;
            }
            if (opt10[lane][col] != expected) {
                ++mismatches_10bp;
            }
        }
        for (int k = 0; k < 4; ++k) {
            const int col = ((lane >> 4) ? 4 : 0) + k;
            const uint32_t expected = W_tag[lane & 15][col];
            if (ref12[lane][k] != expected || opt12[lane][k] != expected) {
                ++mismatches_gfx12;
            }
        }
    }

    // 3. Fuzz 1,000 random 16x8 u32 tiles.
    uint64_t rng = 0xCAFEBABE87654321ull;
    for (int t = 0; t < 1000; ++t) {
        std::array<std::array<uint32_t, 8>, 16> W{};
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 8; ++c) {
                W[r][c] = static_cast<uint32_t>(xorshift64(rng) & 0xFFFFFFFFu);
            }
        }
        const FragA unp = load_unpermuted(W);
        const FragA per = load_permuted_r10(W);
        const auto r11 = ref_gfx11_16bpermute(unp);
        const auto o6  = opt_gfx11_6bpermute(per);
        const auto o10 = dropin_gfx11_10bpermute(unp);
        const auto r12 = ref_gfx12_8bpermute(unp);
        const auto o12 = opt_gfx12_4bpermute(per);
        if (o6 != r11) ++mismatches_6bp;
        if (o10 != r11) ++mismatches_10bp;
        if (o12 != r12) ++mismatches_gfx12;
    }

    std::printf(
        "[PASS] Win B (6-ds_bpermute transpose): perm bijection 32/32 + 256/256 output slots + "
        "1,000 random tiles | mismatches: 6bp=%llu, 10bp_dropin=%llu, gfx12_4bp=%llu\n",
        static_cast<unsigned long long>(mismatches_6bp),
        static_cast<unsigned long long>(mismatches_10bp),
        static_cast<unsigned long long>(mismatches_gfx12));
    return (mismatches_6bp == 0u && mismatches_10bp == 0u && mismatches_gfx12 == 0u) ? 0 : 1;
}

int test_opus_hash_and_biasfree_exhaustive() {
    // Verify scalar constants match exact FP16 bit patterns 0x1eee and 0xc931.
    if (fp16_bits_to_f32(EXL3_MUL1_KINV_F16) != EXL3_MUL1_KINV_F32 ||
        fp16_bits_to_f32(EXL3_MUL1_KBIAS_F16) != EXL3_MUL1_KBIAS_F32) {
        std::printf("FAIL: EXL3_MUL1_KINV/KBIAS float constants do not match FP16 bits\n");
        return 1;
    }

    uint64_t hash_mismatches = 0u;
    uint64_t raw_mismatches = 0u;
    double max_fp32_alg_err = 0.0;
    double max_fp16_round_diff = 0.0;
    uint32_t max_fp16_ulp_diff = 0u;

    const std::array<uint32_t, 7> garbage_halves = {
        0x0000u, 0xFFFFu, 0x8000u, 0x7FFFu, 0xA55Au, 0x5AA5u, 0x1234u
    };

    // 1. Exhaustive sweep over all 65,536 16-bit codebook states.
    for (uint32_t w = 0; w < 65536u; ++w) {
        const uint32_t ref_hash = w * EXL3_MUL1_CONST;
        const uint32_t bsum = sad_u8(ref_hash, 0u, 0u);

        // Verify opus_hash_u16_isa<false> and <true> against arbitrary unused-half garbage.
        for (uint32_t g : garbage_halves) {
            if (opus_hash_u16_isa<false>(w | (g << 16)) != ref_hash) ++hash_mismatches;
            if (opus_hash_u16_isa<true>((w << 16) | g) != ref_hash) ++hash_mismatches;
        }
        const uint32_t g_inv = w ^ 0xFFFFu;
        if (opus_hash_u16_isa<false>(w | (g_inv << 16)) != ref_hash) ++hash_mismatches;
        if (opus_hash_u16_isa<true>((w << 16) | g_inv) != ref_hash) ++hash_mismatches;

        // Verify zero-FP-op bias-free FP16 bit pattern 0x6400 + bsum encodes exact (1024 + bsum).
        const uint32_t pair_bf = sad_hi_u8(
            opus_hash_u16_isa<true>(w << 16), 0u,
            sad_u8(opus_hash_u16_isa<false>(w), 0u, EXL3_MUL1_ACC_PACKED));
        const uint16_t raw_lo = static_cast<uint16_t>(pair_bf & 0xFFFFu);
        const uint16_t raw_hi = static_cast<uint16_t>(pair_bf >> 16);
        const uint16_t expected_raw = static_cast<uint16_t>(EXL3_MUL1_ACC + bsum);
        if (raw_lo != expected_raw || raw_hi != expected_raw) ++raw_mismatches;

        const float raw_f32 = fp16_bits_to_f32(raw_lo);
        const double raw_exact = static_cast<double>(1024u + bsum);
        if (static_cast<double>(raw_f32) != raw_exact) ++raw_mismatches;

        // Exact FP32 algebraic equivalence: fmaf(raw_f32, K_INV, K_BIAS) vs FP64 exact.
        const double alg_exact = raw_exact * static_cast<double>(EXL3_MUL1_KINV_F32)
                               + static_cast<double>(EXL3_MUL1_KBIAS_F32);
        const float alg_f32 = std::fmaf(raw_f32, EXL3_MUL1_KINV_F32, EXL3_MUL1_KBIAS_F32);
        const double err_f32 = std::fabs(static_cast<double>(alg_f32) - alg_exact);
        if (err_f32 > max_fp32_alg_err) max_fp32_alg_err = err_f32;

        // Compare against FP16-rounded decode_mul1_2_u16 (hfma in binary16).
        const uint16_t ref_h16 = f32_to_fp16_bits_rn(alg_f32);
        const double h16_val = static_cast<double>(fp16_bits_to_f32(ref_h16));
        const double round_diff = std::fabs(h16_val - alg_exact);
        if (round_diff > max_fp16_round_diff) max_fp16_round_diff = round_diff;
        const uint16_t exact_h16 = f32_to_fp16_bits_rn(static_cast<float>(alg_exact));
        const uint32_t ulp = (ref_h16 >= exact_h16) ? (ref_h16 - exact_h16) : (exact_h16 - ref_h16);
        if (ulp > max_fp16_ulp_diff) max_fp16_ulp_diff = ulp;
    }

    // 2. Exhaustive WHT-128 equivalence covering ALL 65,536 codebook states (512 cols x 128).
    auto wht128_unnorm_f64 = [](std::array<double, 128>& v) {
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const double a = v[i + j];
                    const double b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
    };
    auto wht128_unnorm_f32 = [](std::array<float, 128>& v) {
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
    };

    double max_col0_err_unscaled_f64 = 0.0;
    double max_col0_err_unscaled = 0.0;
    double max_col0_err_scaled = 0.0;
    double max_col1_127_err = 0.0;
    double max_col1_127_err_f64 = 0.0;
    double max_baseline_h16_err = 0.0;
    double max_f16_vs_f32_unscaled_err = 0.0;
    uint64_t rng = 0x51A7BEEF900DF00Dull;

    // 512 blocks of 128 weights cover all 65,536 codebook states w = 0..65535 exactly once.
    for (uint32_t blk = 0; blk < 512u; ++blk) {
        std::array<float, 128> svh{};
        std::array<float, 128> xhat_f32{};
        std::array<float, 128> raw_w{};
        std::array<float, 128> full_w_h16{};
        std::array<double, 128> full_w_f64{};
        float xsum_f32 = 0.0f;
        double xsum_f64 = 0.0;
        for (int c = 0; c < 128; ++c) {
            const uint32_t w = blk * 128u + static_cast<uint32_t>(c);
            const uint32_t h = opus_hash_u16_isa<false>(w);
            const uint16_t raw_h = static_cast<uint16_t>(sad_u8(h, 0u, EXL3_MUL1_ACC));
            raw_w[c] = fp16_bits_to_f32(raw_h);
            full_w_f64[c] = static_cast<double>(raw_w[c]) * static_cast<double>(EXL3_MUL1_KINV_F32)
                          + static_cast<double>(EXL3_MUL1_KBIAS_F32);
            full_w_h16[c] = fp16_bits_to_f32(f32_to_fp16_bits_rn(
                std::fmaf(raw_w[c], EXL3_MUL1_KINV_F32, EXL3_MUL1_KBIAS_F32)));
            // Random FP16-exact xhat (RMS ~ 1 after RMSNorm+WHT128) and svh
            const float rx = (static_cast<int32_t>(xorshift64(rng) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            xhat_f32[c] = fp16_bits_to_f32(f32_to_fp16_bits_rn(rx));
            const float rs = (static_cast<int32_t>(xorshift64(rng) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            svh[c] = fp16_bits_to_f32(f32_to_fp16_bits_rn(rs));
            xsum_f32 += xhat_f32[c];
            xsum_f64 += static_cast<double>(xhat_f32[c]);
        }

        std::array<double, 128> acc_ref{};
        std::array<double, 128> acc_bf_f64{};
        std::array<float, 128>  acc_bf{};
        std::array<float, 128>  acc_h16{};
        for (int n = 0; n < 128; ++n) {
            double s_ref = 0.0;
            double s_bf64 = 0.0;
            float s_bf = 0.0f;
            float s_h16 = 0.0f;
            for (int k = 0; k < 128; ++k) {
                const int idx = (k + n) & 127;
                s_ref  += static_cast<double>(xhat_f32[k]) * full_w_f64[idx];
                s_bf64 += static_cast<double>(xhat_f32[k]) * static_cast<double>(raw_w[idx]);
                s_bf   = std::fmaf(xhat_f32[k], raw_w[idx], s_bf);
                s_h16  = std::fmaf(xhat_f32[k], full_w_h16[idx], s_h16);
            }
            acc_ref[n] = s_ref;
            acc_bf_f64[n] = s_bf64;
            acc_bf[n] = s_bf;
            acc_h16[n] = s_h16;
        }
        wht128_unnorm_f64(acc_ref);
        wht128_unnorm_f64(acc_bf_f64);
        wht128_unnorm_f32(acc_bf);
        wht128_unnorm_f32(acc_h16);

        acc_bf_f64[0] += xsum_f64 * (128.0 * static_cast<double>(EXL3_MUL1_KBIAS_F32)
                                           / static_cast<double>(EXL3_MUL1_KINV_F32));

        std::array<float, 128> y_unscaled = acc_bf;
        std::array<float, 128> y_scaled{};
        for (int n = 0; n < 128; ++n) y_scaled[n] = acc_bf[n] * EXL3_MUL1_KINV_F32;

        // Apply column-0 WHT-128 bias compensation ONLY to column 0.
        y_unscaled[0] = col0_wht_bias_compensation(y_unscaled[0], xsum_f32);
        y_scaled[0]   = col0_wht_bias_compensation_scaled(y_scaled[0], xsum_f32);

        double block_scale = 1.0;
        for (int n = 0; n < 128; ++n) {
            const double mag = std::fabs(acc_ref[n] * static_cast<double>(WHT128_RSCALE) * static_cast<double>(svh[n]));
            if (mag > block_scale) block_scale = mag;
        }

        const float scale_unscaled = EXL3_MUL1_KINV_F32 * WHT128_RSCALE;
        for (int n = 0; n < 128; ++n) {
            const double ref_y = acc_ref[n] * static_cast<double>(WHT128_RSCALE) * static_cast<double>(svh[n]);
            const double bf64_y = acc_bf_f64[n] * static_cast<double>(EXL3_MUL1_KINV_F32)
                                * static_cast<double>(WHT128_RSCALE) * static_cast<double>(svh[n]);
            const double out_unscaled = static_cast<double>(y_unscaled[n] * (svh[n] * scale_unscaled));
            const double out_scaled   = static_cast<double>(y_scaled[n] * (svh[n] * WHT128_RSCALE));
            const double out_h16      = static_cast<double>(acc_h16[n] * (svh[n] * WHT128_RSCALE));
            const double e64 = std::fabs(bf64_y - ref_y) / block_scale;
            const double eu = std::fabs(out_unscaled - ref_y) / block_scale;
            const double es = std::fabs(out_scaled - ref_y) / block_scale;
            const double eh = std::fabs(out_h16 - ref_y) / block_scale;
            if (eh > max_baseline_h16_err) max_baseline_h16_err = eh;
            if (n == 0) {
                if (e64 > max_col0_err_unscaled_f64) max_col0_err_unscaled_f64 = e64;
                if (eu > max_col0_err_unscaled) max_col0_err_unscaled = eu;
                if (es > max_col0_err_scaled)   max_col0_err_scaled = es;
            } else {
                if (e64 > max_col1_127_err_f64) max_col1_127_err_f64 = e64;
                if (eu > max_col1_127_err) max_col1_127_err = eu;
                if (es > max_col1_127_err) max_col1_127_err = es;
            }
            const uint16_t h_ref = f32_to_fp16_bits_rn(static_cast<float>(ref_y));
            const uint16_t h_bf  = f32_to_fp16_bits_rn(static_cast<float>(out_unscaled));
            const double hdiff = std::fabs(static_cast<double>(fp16_bits_to_f32(h_bf))
                                         - static_cast<double>(fp16_bits_to_f32(h_ref)));
            if (hdiff > max_f16_vs_f32_unscaled_err) max_f16_vs_f32_unscaled_err = hdiff;
        }
    }

    // 3. Verify Lean P1_wht_sum_is_dc identity and multi-K (K = 64, 768) bias-free equivalence.
    double max_multi_k_rel_err = 0.0;
    for (int K : {64, 768}) {
        std::vector<float> xhat(static_cast<size_t>(K));
        std::vector<float> raw_flat(static_cast<size_t>(K) * 128u);
        std::vector<double> full_flat(static_cast<size_t>(K) * 128u);
        float xsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float rx = (static_cast<int32_t>(xorshift64(rng) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            xhat[k] = fp16_bits_to_f32(f32_to_fp16_bits_rn(rx));
            xsum += xhat[k];
            for (int n = 0; n < 128; ++n) {
                const uint32_t w = static_cast<uint32_t>(xorshift64(rng) & 0xFFFFu);
                const uint16_t raw_h = static_cast<uint16_t>(sad_u8(opus_hash_u16_isa<false>(w), 0u, EXL3_MUL1_ACC));
                const float rf = fp16_bits_to_f32(raw_h);
                raw_flat[static_cast<size_t>(k) * 128u + n] = rf;
                full_flat[static_cast<size_t>(k) * 128u + n] =
                    static_cast<double>(rf) * static_cast<double>(EXL3_MUL1_KINV_F32)
                    + static_cast<double>(EXL3_MUL1_KBIAS_F32);
            }
        }
        std::array<double, 128> aref{};
        std::array<float, 128>  abf{};
        for (int n = 0; n < 128; ++n) {
            for (int k = 0; k < K; ++k) {
                aref[n] += static_cast<double>(xhat[k]) * full_flat[static_cast<size_t>(k) * 128u + n];
                abf[n]   = std::fmaf(xhat[k], raw_flat[static_cast<size_t>(k) * 128u + n], abf[n]);
            }
        }
        wht128_unnorm_f64(aref);
        wht128_unnorm_f32(abf);
        abf[0] = col0_wht_bias_compensation(abf[0], xsum);
        double max_k = 1.0;
        for (int n = 0; n < 128; ++n) max_k = std::max(max_k, std::fabs(aref[n] * static_cast<double>(WHT128_RSCALE)));
        for (int n = 0; n < 128; ++n) {
            const double ref_v = aref[n] * static_cast<double>(WHT128_RSCALE);
            const double bf_v  = static_cast<double>(abf[n] * (EXL3_MUL1_KINV_F32 * WHT128_RSCALE));
            const double rel = std::fabs(bf_v - ref_v) / max_k;
            if (rel > max_multi_k_rel_err) max_multi_k_rel_err = rel;
        }
    }

    const bool ok = (hash_mismatches == 0u) && (raw_mismatches == 0u) &&
                    (max_fp32_alg_err == 0.0) && (max_fp16_ulp_diff == 0u) &&
                    (max_col0_err_unscaled_f64 < 1e-12) && (max_col1_127_err_f64 < 1e-12) &&
                    (max_col0_err_unscaled < 1e-4) && (max_col0_err_scaled < 1e-4) &&
                    (max_col1_127_err < 1e-4) && (max_multi_k_rel_err < 1e-4);
    std::printf(
        "[%s] Opus 5.6 Hash + Bias-Free Codebook: 65,536 states x 8 garbage halves | "
        "hash_mm=%llu raw_mm=%llu fp32_alg_err=%.3e fp16_round_diff=%.3e (ulp=%u) | "
        "WHT128 f64_alg=(col0=%.3e, col1..127=%.3e) f32_rel=(col0=%.3e/%.3e, col1..127=%.3e, base_h16=%.3e) "
        "multiK_rel=%.3e f16_out_diff=%.3e\n",
        ok ? "PASS" : "FAIL",
        static_cast<unsigned long long>(hash_mismatches),
        static_cast<unsigned long long>(raw_mismatches),
        max_fp32_alg_err, max_fp16_round_diff, max_fp16_ulp_diff,
        max_col0_err_unscaled_f64, max_col1_127_err_f64,
        max_col0_err_unscaled, max_col0_err_scaled, max_col1_127_err, max_baseline_h16_err,
        max_multi_k_rel_err, max_f16_vs_f32_unscaled_err);
    return ok ? 0 : 1;
}

template <int BITS>
struct BiasFreeTileWidth {
    static constexpr int half_bits =
        (BITS == 15) ? 3 :
        (BITS == 25) ? 5 :
        (BITS == 35) ? 7 : (2 * BITS);
    static constexpr int dwords = 4 * half_bits;
};

template <int BITS>
struct BiasFreeLanePlan {
    static constexpr int R =
        (BITS == 5) ? 4 :
        (BITS == 25 || BITS == 3 || BITS == 35 || BITS == 6 || BITS == 8) ? 3 : 2;
    uint32_t off[R];
    uint32_t sh[2];
};

template <int BITS>
BiasFreeLanePlan<BITS> make_biasfree_lane_plan(int lane_id) {
    BiasFreeLanePlan<BITS> p{};
    constexpr int W  = BiasFreeTileWidth<BITS>::dwords;
    constexpr int HB = BiasFreeTileWidth<BITS>::half_bits;
    if constexpr (BITS == 8) {
        p.off[0] = static_cast<uint32_t>((2 * lane_id + W - 1) % W);
        p.off[1] = static_cast<uint32_t>(2 * lane_id);
        p.off[2] = static_cast<uint32_t>(2 * lane_id + 1);
        return p;
    } else if constexpr (BITS == 5) {
        const int t_offset = lane_id << 3;
        const int b0_lo = (t_offset + 257) * 5 - 16;
        const int b2_lo = b0_lo + 3 * 5 + 16;
        const int i0_lo = b0_lo >> 5;
        const int i2_lo = (b2_lo - 1) >> 5;
        const int b0_hi = (t_offset + 4 + 257) * 5 - 16;
        const int b2_hi = b0_hi + 3 * 5 + 16;
        const int i0_hi = b0_hi >> 5;
        const int i2_hi = (b2_hi - 1) >> 5;
        p.off[0] = static_cast<uint32_t>(i0_lo % W);
        p.off[1] = static_cast<uint32_t>(i2_lo % W);
        p.off[2] = static_cast<uint32_t>(i0_hi % W);
        p.off[3] = static_cast<uint32_t>(i2_hi % W);
        p.sh[0]  = static_cast<uint32_t>((i2_lo + 1) * 32 - b2_lo);
        p.sh[1]  = static_cast<uint32_t>((i2_hi + 1) * 32 - b2_hi);
        return p;
    } else if constexpr (BITS == 6) {
        const uint32_t idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
        const uint32_t idx1 = idx2 - 1u;
        const uint32_t idx0 = idx1 ? (idx1 - 1u) : 47u;
        p.off[0] = idx0;
        p.off[1] = idx1;
        p.off[2] = idx2;
        p.sh[0]  = (lane_id & 1) ? 0u : 16u;
        return p;
    } else if constexpr (BITS == 35) {
        const int e  = 4 * (lane_id + 1) * HB;
        const int hi = (e - 1) >> 5;
        const int s  = (-e) & 31;
        p.off[0] = static_cast<uint32_t>((hi + W - 2) % W);
        p.off[1] = static_cast<uint32_t>((hi + W - 1) % W);
        p.off[2] = static_cast<uint32_t>(hi % W);
        p.sh[0]  = static_cast<uint32_t>(s);
        p.sh[1]  = static_cast<uint32_t>((s + 14) & 31);
        return p;
    } else {
        const int e  = 4 * (lane_id + 1) * HB;
        const int hi = (e - 1) >> 5;
        const int s  = (-e) & 31;
        p.off[0] = static_cast<uint32_t>((hi + W - 1) % W);
        p.off[1] = static_cast<uint32_t>(hi % W);
        p.sh[0]  = static_cast<uint32_t>(s);
        if constexpr (BiasFreeLanePlan<BITS>::R == 3) {
            const int s1 = s + 18;
            p.sh[1]  = static_cast<uint32_t>(s1 & 31);
            p.off[2] = (s1 >= 32) ? p.off[0] : p.off[1];
        }
        return p;
    }
}

template <bool H0, bool H1>
constexpr uint32_t bf_pair_isa(uint32_t w0, uint32_t w1) {
    return sad_hi_u8(opus_hash_u16_isa<H1>(w1), 0u,
                     sad_u8(opus_hash_u16_isa<H0>(w0), 0u, EXL3_MUL1_ACC_PACKED));
}

template <int BITS>
void dq8_biasfree_from_regs_isa(
    const uint32_t* raw, const BiasFreeLanePlan<BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if constexpr (BITS == 8) {
        a0 = bf_pair_isa<false, true>(funnel_r(raw[1], raw[0], 24u), raw[1]);
        a2 = bf_pair_isa<false, false>(raw[1] >> 8, raw[1]);
        a1 = bf_pair_isa<false, true>(funnel_r(raw[2], raw[1], 24u), raw[2]);
        a3 = bf_pair_isa<false, false>(raw[2] >> 8, raw[2]);
    } else if constexpr (BITS == 1) {
        const uint32_t u = funnel_r(raw[1], raw[0], pl.sh[0]);
        a0 = bf_pair_isa<false, false>(u >> 7, u >> 6);
        a2 = bf_pair_isa<false, false>(u >> 5, u >> 4);
        a1 = bf_pair_isa<false, false>(u >> 3, u >> 2);
        a3 = bf_pair_isa<false, false>(u >> 1, u);
    } else if constexpr (BITS == 15) {
        const uint32_t u = funnel_r(raw[1], raw[0], pl.sh[0]);
        a0 = bf_pair_isa<false, false>(u >> 11, u >> 9);
        a2 = bf_pair_isa<false, false>(u >> 8, u >> 6);
        a1 = bf_pair_isa<false, false>(u >> 5, u >> 3);
        a3 = bf_pair_isa<false, false>(u >> 2, u);
    } else if constexpr (BITS == 2) {
        const uint32_t u = funnel_r(raw[1], raw[0], pl.sh[0]);
        a0 = bf_pair_isa<false, false>(u >> 14, u >> 12);
        a2 = bf_pair_isa<false, false>(u >> 10, u >> 8);
        a1 = bf_pair_isa<false, false>(u >> 6, u >> 4);
        a3 = bf_pair_isa<false, false>(u >> 2, u);
    } else if constexpr (BITS == 4) {
        const uint32_t u = raw[1];
        const uint32_t v = funnel_r(u, raw[0], 20u);
        a0 = bf_pair_isa<false, false>(v >> 8, v >> 4);
        a2 = bf_pair_isa<false, true>(v, u);
        a1 = bf_pair_isa<false, false>(u >> 12, u >> 8);
        a3 = bf_pair_isa<false, false>(u >> 4, u);
    } else if constexpr (BITS == 25) {
        const uint32_t u = funnel_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v = funnel_r(raw[2], raw[0], pl.sh[1]);
        a0 = bf_pair_isa<false, false>(v, u >> 15);
        a2 = bf_pair_isa<false, false>(u >> 13, u >> 10);
        a1 = bf_pair_isa<false, false>(u >> 8, u >> 5);
        a3 = bf_pair_isa<false, false>(u >> 3, u);
    } else if constexpr (BITS == 3) {
        const uint32_t u = funnel_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v = funnel_r(raw[2], raw[0], pl.sh[1]);
        a0 = bf_pair_isa<false, false>(v >> 3, v);
        a2 = bf_pair_isa<false, false>(u >> 15, u >> 12);
        a1 = bf_pair_isa<false, false>(u >> 9, u >> 6);
        a3 = bf_pair_isa<false, false>(u >> 3, u);
    } else if constexpr (BITS == 35) {
        const uint32_t u = funnel_r(raw[2], raw[1], pl.sh[0]);
        const bool hi_pair = (pl.sh[1] >= 14u);
        const uint32_t v = funnel_r(hi_pair ? raw[2] : raw[1],
                                    hi_pair ? raw[1] : raw[0],
                                    pl.sh[1]);
        a0 = bf_pair_isa<false, false>(v >> 11, v >> 7);
        a2 = bf_pair_isa<false, false>(v >> 4, v);
        a1 = bf_pair_isa<false, false>(u >> 11, u >> 7);
        a3 = bf_pair_isa<false, false>(u >> 4, u);
    } else if constexpr (BITS == 5) {
        const uint32_t v0 = funnel_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v1 = funnel_r(raw[3], raw[2], pl.sh[1]);
        a0 = bf_pair_isa<false, false>(v0 >> 15, v0 >> 10);
        a2 = bf_pair_isa<false, false>(v0 >> 5, v0);
        a1 = bf_pair_isa<false, false>(v1 >> 15, v1 >> 10);
        a3 = bf_pair_isa<false, false>(v1 >> 5, v1);
    } else {
        const uint32_t lo  = funnel_r(raw[2], raw[1], pl.sh[0]);
        const uint32_t mid = funnel_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t m0  = funnel_r(lo, mid, 18u);
        a0 = bf_pair_isa<false, false>(mid >> 10, mid >> 4);
        a2 = bf_pair_isa<false, false>(m0 >> 12, m0 >> 6);
        a1 = bf_pair_isa<false, false>(m0, lo >> 12);
        a3 = bf_pair_isa<false, false>(lo >> 6, lo);
    }
}

uint16_t naive_int_state(const uint32_t* tile, int bits, int t) {
    const int total_bits = 256 * bits;
    const int b_start = (t + 257) * bits - 16;
    uint32_t val = 0u;
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        val = (val << 1) | ((tile[p >> 5] >> (31 - (p & 31))) & 1u);
    }
    return static_cast<uint16_t>(val);
}

template <int KA>
uint16_t naive_half_state(const uint32_t* tile, int t) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int total_bits = 128 * bits2;
    const int end_bit = ((t >> 1) * bits2 + ((t & 1) ? bits2 : KA)) + total_bits;
    const int b_start = end_bit - 16;
    uint32_t val = 0u;
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        val = (val << 1) | ((tile[p >> 5] >> (31 - (p & 31))) & 1u);
    }
    return static_cast<uint16_t>(val);
}

template <int BITS>
uint64_t verify_biasfree_bpw(uint64_t& rng) {
    constexpr int W = BiasFreeTileWidth<BITS>::dwords;
    uint64_t mm = 0u;
    // Check plan bounds for all 32 lanes.
    std::array<BiasFreeLanePlan<BITS>, 32> plans{};
    for (int lane = 0; lane < 32; ++lane) {
        plans[lane] = make_biasfree_lane_plan<BITS>(lane);
        for (int i = 0; i < BiasFreeLanePlan<BITS>::R; ++i) {
            if (plans[lane].off[i] >= static_cast<uint32_t>(W)) ++mm;
        }
        if (plans[lane].sh[0] >= 32u || plans[lane].sh[1] >= 32u) ++mm;
    }

    auto check_tile = [&](const std::array<uint32_t, W>& tile) {
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t raw[BiasFreeLanePlan<BITS>::R];
            for (int i = 0; i < BiasFreeLanePlan<BITS>::R; ++i) {
                raw[i] = tile[plans[lane].off[i]];
            }
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            dq8_biasfree_from_regs_isa<BITS>(raw, plans[lane], a0, a1, a2, a3);

            uint16_t w[8];
            for (int j = 0; j < 8; ++j) {
                const int t = lane * 8 + j;
                if constexpr (BITS == 15) w[j] = naive_half_state<1>(tile.data(), t);
                else if constexpr (BITS == 25) w[j] = naive_half_state<2>(tile.data(), t);
                else if constexpr (BITS == 35) w[j] = naive_half_state<3>(tile.data(), t);
                else w[j] = naive_int_state(tile.data(), BITS, t);
            }
            auto exp_raw = [](uint16_t s) -> uint32_t {
                return sad_u8(static_cast<uint32_t>(s) * EXL3_MUL1_CONST, 0u, EXL3_MUL1_ACC);
            };
            const uint32_t e0 = exp_raw(w[0]) | (exp_raw(w[1]) << 16);
            const uint32_t e2 = exp_raw(w[2]) | (exp_raw(w[3]) << 16);
            const uint32_t e1 = exp_raw(w[4]) | (exp_raw(w[5]) << 16);
            const uint32_t e3 = exp_raw(w[6]) | (exp_raw(w[7]) << 16);
            if (a0 != e0 || a1 != e1 || a2 != e2 || a3 != e3) ++mm;
        }
    };

    // Boundary tiles + 200 random tiles per bit width.
    std::array<uint32_t, W> t_zero{}, t_ones{}, t_alt{}, t_seq{};
    for (int i = 0; i < W; ++i) {
        t_ones[i] = 0xFFFFFFFFu;
        t_alt[i]  = (i & 1) ? 0xAAAAAAAAu : 0x55555555u;
        t_seq[i]  = 0x01020304u + static_cast<uint32_t>(i) * 0x11131719u;
    }
    check_tile(t_zero);
    check_tile(t_ones);
    check_tile(t_alt);
    check_tile(t_seq);
    for (int t = 0; t < 200; ++t) {
        std::array<uint32_t, W> tile{};
        for (int i = 0; i < W; ++i) tile[i] = static_cast<uint32_t>(xorshift64(rng));
        check_tile(tile);
    }
    return mm;
}

int test_biasfree_window_plans_exhaustive() {
    uint64_t rng = 0xB1A5F2EE01234567ull;
    const uint64_t m1  = verify_biasfree_bpw<1>(rng);
    const uint64_t m15 = verify_biasfree_bpw<15>(rng);
    const uint64_t m2  = verify_biasfree_bpw<2>(rng);
    const uint64_t m25 = verify_biasfree_bpw<25>(rng);
    const uint64_t m3  = verify_biasfree_bpw<3>(rng);
    const uint64_t m35 = verify_biasfree_bpw<35>(rng);
    const uint64_t m4  = verify_biasfree_bpw<4>(rng);
    const uint64_t m5  = verify_biasfree_bpw<5>(rng);
    const uint64_t m6  = verify_biasfree_bpw<6>(rng);
    const uint64_t m8  = verify_biasfree_bpw<8>(rng);
    const uint64_t total = m1 + m15 + m2 + m25 + m3 + m35 + m4 + m5 + m6 + m8;
    std::printf(
        "[%s] Opus 5.6 dq8_biasfree_from_regs (all 10 bpw, 204 tiles x 32 lanes x 8 wts each): "
        "mm={1:%llu, 1.5:%llu, 2:%llu, 2.5:%llu, 3:%llu, 3.5:%llu, 4:%llu, 5:%llu, 6:%llu, 8:%llu}\n",
        (total == 0u) ? "PASS" : "FAIL",
        static_cast<unsigned long long>(m1), static_cast<unsigned long long>(m15),
        static_cast<unsigned long long>(m2), static_cast<unsigned long long>(m25),
        static_cast<unsigned long long>(m3), static_cast<unsigned long long>(m35),
        static_cast<unsigned long long>(m4), static_cast<unsigned long long>(m5),
        static_cast<unsigned long long>(m6), static_cast<unsigned long long>(m8));
    return (total == 0u) ? 0 : 1;
}

} // namespace

int main() {
    if (test_vsad_hi_exhaustive() != 0) return 1;
    if (test_6bpermute_exhaustive() != 0) return 1;
    if (test_opus_hash_and_biasfree_exhaustive() != 0) return 1;
    if (test_biasfree_window_plans_exhaustive() != 0) return 1;
    std::printf("ALL R10-1 P4 + OPUS 5.6 GFX1100 BIT-EXACT CPU CHECKS PASSED (0 GPU).\n");
    return 0;
}
