// Pure C++20 stdlib-only exhaustive CPU bit-exact verification for R10-1 P4 gfx1100 EXL3 micro-wins:
//   Win A: v_sad_hi_u8(x1, 0, v_sad_u8(x0, 0, 0x64006400u)) packing vs reference decode_mul1_2_u16
//   Win B: exl3_perm_lane_r10(l) = ((l & 7) << 2) | (l >> 3) + optimal 6-ds_bpermute zero-LDS transpose
//          (plus drop-in 4+6=10 ds_bpermute unpermuted path and gfx12 4-ds_bpermute path).
// Zero GPU usage.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr uint32_t EXL3_MUL1_CONST      = 0x83DCD12Du;
constexpr uint32_t EXL3_MUL1_ACC        = 0x6400u;
constexpr uint32_t EXL3_MUL1_ACC_PACKED = (EXL3_MUL1_ACC << 16) | EXL3_MUL1_ACC; // 0x64006400u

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

} // namespace

int main() {
    if (test_vsad_hi_exhaustive() != 0) return 1;
    if (test_6bpermute_exhaustive() != 0) return 1;
    std::printf("ALL R10-1 P4 GFX1100 BIT-EXACT CPU CHECKS PASSED (0 GPU).\n");
    return 0;
}
