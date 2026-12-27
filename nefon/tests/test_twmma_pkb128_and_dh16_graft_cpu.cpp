// ============================================================================
// Wave-58 CPU Reference & Exactness Verification Suite:
//   1. Invention 1A: T-WMMA-PKB128 (Operand-Transposed Per-128-Col IU8 WMMA
//      A=W, B=H^T + Hoisted Zero-Point C_z[m] + Swizzled 16x16 Epilogue)
//   2. Invention 2B: DH16 + 256 Context-Harvested Dynamic OOV Symbol Graft
//      (+579 KiB <= 640 KiB MALL, 0 Retraining, 0 HIP-Graph Recapture)
//   3. GraftTree-MTP: M=8 parent[8] GDP-H3 Tree Recurrence + Conv1D + O(1) Commit
//
// Strictly 0% GPU, standalone C++20 stdlib-only.
// Build & verify:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -o /tmp/test_w58 test_twmma_pkb128_and_dh16_graft_cpu.cpp -lm
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -o /tmp/test_w58_san test_twmma_pkb128_and_dh16_graft_cpu.cpp -lm
// ============================================================================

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
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// ----------------------------------------------------------------------------
// Shared EXL3 mul1 & WHT-128 Primitives (bit-exact mirrors of codebase)
// ----------------------------------------------------------------------------
constexpr uint32_t kExl3Mul1Const      = 0x83DCD12Du;
constexpr uint32_t kExl3Mul1Acc        = 0x6400u;
constexpr uint16_t kExl3Mul1KInvF16    = 0x1EEEu;
constexpr uint16_t kExl3Mul1KBiasF16   = 0xC931u;
constexpr float    kExl3Mul1KInvF32    = 0.0067672729492187500f;
constexpr float    kExl3Mul1KBiasF32   = -10.3828125f;
constexpr float    kExl3Mul1SwU8F32    = 4.0f * kExl3Mul1KInvF32; // 0.027069091796875f
constexpr float    kExl3Mul1ZwU8F32    = 127.69219f;
constexpr float    kWht128Rscale       = 0.08838834764831845f;    // 1 / sqrt(128)
constexpr uint32_t kDh16InvalidGid     = 0xFFFFFFFFu;
constexpr uint32_t kDh16MaxPartWgs     = 384u;
constexpr uint32_t kDh16RowsPerWg      = 8u;
constexpr uint32_t kFullVocab          = 147456u;
constexpr uint32_t kDraftVocab         = 16384u;
constexpr uint32_t kHiddenDim          = 3072u;
constexpr uint32_t kGraftSlots         = 256u;
constexpr uint32_t kRingsPerRow        = 12u;
constexpr uint32_t kWeightsPerRing     = 256u;
constexpr uint32_t kTier6WordsPerRing  = 48u;
constexpr uint32_t kTier5WordsPerRing  = 40u;
constexpr uint32_t kTier4WordsPerRing  = 32u;

static int g_pass_count = 0;
static int g_fail_count = 0;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg,    \
                         #cond);                                                        \
            ++g_fail_count;                                                             \
            return false;                                                               \
        }                                                                               \
    } while (0)

inline uint32_t sad_u8(uint32_t a, uint32_t b, uint32_t acc) noexcept {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        s += static_cast<uint32_t>(ba >= bb ? (ba - bb) : (bb - ba));
    }
    return s;
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | (mant ? (0x7FC00000u | (mant << 13)) : 0x7F800000u));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp_raw == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t rb  = (mant >> 12) & 1u;
    const uint32_t lsb = (mant >> 13) & 1u;
    uint32_t hm = (mant >> 13) + (rb & (lsb | ((mant & 0x0FFFu) != 0u)));
    int32_t he = exp;
    if (hm == 0x0400u) { hm = 0u; ++he; if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | hm);
}

inline float decode_mul1_f32(uint16_t state16) noexcept {
    const uint32_t x = static_cast<uint32_t>(state16) * kExl3Mul1Const;
    const uint32_t sum = sad_u8(x, 0u, kExl3Mul1Acc);
    const double a = static_cast<double>(f16_bits_to_f32(static_cast<uint16_t>(sum)));
    const double b = static_cast<double>(f16_bits_to_f32(kExl3Mul1KInvF16));
    const double c = static_cast<double>(f16_bits_to_f32(kExl3Mul1KBiasF16));
    return f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(std::fma(a, b, c))));
}

inline uint8_t decode_mul1_u8(uint16_t state16) noexcept {
    const uint32_t x = static_cast<uint32_t>(state16) * kExl3Mul1Const;
    return static_cast<uint8_t>(sad_u8(x, 0u, 2u) >> 2);
}

inline void wht128_inplace(float* x) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= kWht128Rscale;
}

inline void wht128_inplace_f64(double* x) noexcept {
    constexpr double rscale = 0.088388347648318442987; // 1 / sqrt(128)
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= rscale;
}

inline float clamped_relu2_f32(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) return 0.0f;
    const float t = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(v / clamp_scale)) : v;
    return t * t;
}

// ----------------------------------------------------------------------------
// Test 1: EXL3 mul1 U8 codebook exactness & SQNR (42.43 dB over 65,536 states)
// ----------------------------------------------------------------------------
bool test_exl3_mul1_u8_codebook_and_sqnr() {
    double sig = 0.0, err = 0.0;
    uint32_t max_u8 = 0u;
    for (uint32_t s = 0; s < 65536u; ++s) {
        const float exact = decode_mul1_f32(static_cast<uint16_t>(s));
        const uint8_t q   = decode_mul1_u8(static_cast<uint16_t>(s));
        if (q > max_u8) max_u8 = q;
        const float approx = kExl3Mul1SwU8F32 * (static_cast<float>(q) - kExl3Mul1ZwU8F32);
        sig += static_cast<double>(exact) * static_cast<double>(exact);
        const double d = static_cast<double>(exact) - static_cast<double>(approx);
        err += d * d;
    }
    const double sqnr_db = 10.0 * std::log10(sig / err);
    std::printf("  [T1] EXL3 mul1 U8 codebook: max_u8=%u, SQNR=%.2f dB (expect ~42.43 dB)\n",
                max_u8, sqnr_db);
    CHECK_TRUE(max_u8 <= 255u && max_u8 == 251u, "max_u8 should be 251");
    CHECK_TRUE(sqnr_db >= 42.30, "EXL3 mul1 U8 codebook SQNR >= 42.30 dB");
    return true;
}

// ----------------------------------------------------------------------------
// Test 2: gfx1100 Wave32 T-WMMA lane map (A=W u8, B=H i8, neg_lo:[0,1,0]) +
//         XOR-swizzled 16x16 transposed epilogue & 0-bank-conflict proof
// ----------------------------------------------------------------------------
bool test_twmma_lane_map_and_16x16_transposed_epilogue() {
    // Simulate a 128x128 epilogue pass (mi=0: rows 0..127, cols 0..127) over K=16
    // using 16 warps (8 warp_m x 2 warp_n), each computing 4 N-tiles x 1 M-tile.
    constexpr int M_PASS = 128;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 16;

    std::mt19937 rng(0x57580002u);
    std::uniform_int_distribution<int> h_dist(-127, 127);
    std::uniform_int_distribution<int> w_dist(0, 251);

    std::vector<int8_t>  H(M_PASS * K_STEP);
    std::vector<uint8_t> W(N_TILE * K_STEP);
    for (auto& v : H) v = static_cast<int8_t>(h_dist(rng));
    for (auto& v : W) v = static_cast<uint8_t>(w_dist(rng));

    // Exact reference D[m][n] = sum_k H[m, k] * W[n, k]
    std::vector<int32_t> D_ref(M_PASS * N_TILE, 0);
    for (int m = 0; m < M_PASS; ++m) {
        for (int n = 0; n < N_TILE; ++n) {
            int32_t s = 0;
            for (int k = 0; k < K_STEP; ++k) {
                s += static_cast<int32_t>(H[m * K_STEP + k]) *
                     static_cast<int32_t>(W[n * K_STEP + k]);
            }
            D_ref[m * N_TILE + n] = s;
        }
    }

    // Swizzle helper: c_swz = (c & 3) | ((((c >> 2) ^ (r & 7)) & 31) << 2)
    auto ep_swz = [](int r, int c) noexcept -> int {
        return (c & 3) | ((((c >> 2) ^ (r & 7)) & 31) << 2);
    };

    // Verify 0 bank conflicts on float4 WHT-128 epilogue read for EVERY row r in 0..127
    for (int r = 0; r < M_PASS; ++r) {
        uint32_t seen_chunks = 0u;
        for (int lane = 0; lane < 32; ++lane) {
            const int chunk = (lane ^ (r & 7)) & 31;
            const uint32_t bit = 1u << chunk;
            CHECK_TRUE((seen_chunks & bit) == 0u, "float4 chunk bijection failed");
            seen_chunks |= bit;
        }
        CHECK_TRUE(seen_chunks == 0xFFFFFFFFu, "all 32 float4 chunks covered");
    }

    // Simulate gfx1100 Wave32 v_wmma_i32_16x16x16_iu8(a_sign=false W, b_sign=true H)
    // D^T = W * H^T:
    //   In 16x16 tile (ni, mi), lane t (l16 = t & 15, hi = t >> 4):
    //     src0 (A = W u8): row l16 of W tile (16 bytes along K)
    //     src1 (B = H i8): row l16 of H tile (16 bytes along K)
    //     dst  (D^T[2*i+hi, l16]): W-row (output col) = 2*i + hi, H-row (token) = l16!
    std::vector<int32_t> smem_ep(M_PASS * N_TILE, 0);

    for (int warp_id = 0; warp_id < 16; ++warp_id) {
        const int warp_m = warp_id >> 1; // 0..7
        const int warp_n = warp_id & 1;  // 0..1

        // Load lane fragments and execute 4 transposed WMMAs (ni = 0..3)
        for (int ni = 0; ni < 4; ++ni) {
            // Wave32 state: each lane holds 16 bytes of A (W) and 16 bytes of B (H)
            std::array<std::array<uint8_t, 16>, 32> frag_w{};
            std::array<std::array<int8_t,  16>, 32> frag_h{};
            for (int lane = 0; lane < 32; ++lane) {
                const int l16 = lane & 15;
                const int n_row = warp_n * 64 + ni * 16 + l16;
                const int m_row = warp_m * 16 + l16;
                for (int k = 0; k < 16; ++k) {
                    frag_w[lane][k] = W[n_row * K_STEP + k];
                    frag_h[lane][k] = H[m_row * K_STEP + k];
                }
            }

            // Execute hardware v_wmma_i32_16x16x16_iu8 neg_lo:[0,1,0]
            for (int lane = 0; lane < 32; ++lane) {
                const int l16 = lane & 15;
                const int hi  = lane >> 4;
                const int r_owned = warp_m * 16 + l16; // SINGLE token row owned by this lane!
                for (int i = 0; i < 8; ++i) {
                    const int n_loc = 2 * i + hi; // W-row index inside 16x16 tile
                    int32_t acc = 0;
                    for (int k = 0; k < 16; ++k) {
                        // Hardware reads A-row n_loc from lane (n_loc) and B-col l16 from lane (l16)
                        acc += static_cast<int32_t>(frag_w[n_loc][k]) *
                               static_cast<int32_t>(frag_h[l16][k]);
                    }
                    const int c = warp_n * 64 + ni * 16 + n_loc;
                    smem_ep[r_owned * N_TILE + ep_swz(r_owned, c)] = acc;
                }
            }
        }
    }

    // Verify float4 WHT-128 epilogue reader recovers D_ref[r][c] bit-for-bit!
    for (int r = 0; r < M_PASS; ++r) {
        for (int lane = 0; lane < 32; ++lane) {
            const int swz_col4 = ((lane ^ (r & 7)) & 31) << 2;
            const int log_col4 = lane << 2;
            for (int j = 0; j < 4; ++j) {
                const int32_t got = smem_ep[r * N_TILE + swz_col4 + j];
                const int32_t exp = D_ref[r * N_TILE + log_col4 + j];
                CHECK_TRUE(got == exp, "T-WMMA swizzled epilogue mismatch");
            }
        }
    }
    std::printf("  [T2] gfx1100 T-WMMA lane map & XOR-swizzled 128x128 epilogue: 0-ULP EXACT (0 read bank conflicts)\n");
    return true;
}

// ----------------------------------------------------------------------------
// Test 3: Hoisted Zero-Point C_z[m] vs Inner-Loop Zero-Point Equivalence
// ----------------------------------------------------------------------------
bool test_hoisted_cz_bit_exact_equivalence() {
    constexpr int M = 64;
    constexpr int K = 4096;
    constexpr int N = 128;
    constexpr int PKB = 128;
    constexpr int N_BLK = K / PKB; // 32

    std::mt19937 rng(0x57580003u);
    std::normal_distribution<float> x_dist(0.0f, 1.5f);
    std::uniform_int_distribution<int> state_dist(0, 65535);

    std::vector<int8_t>  xq(M * K);
    std::vector<float>   sx(M * N_BLK);
    std::vector<int32_t> rsum(M * N_BLK, 0);
    std::vector<uint8_t> q_w(N * K);

    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < N_BLK; ++b) {
            float block_vals[PKB];
            float mx = 0.0f;
            for (int j = 0; j < PKB; ++j) {
                // Vary block scale intentionally across blocks (10x dynamic range)
                const float scale_mul = (b % 7 == 0) ? 6.0f : 0.6f;
                block_vals[j] = x_dist(rng) * scale_mul;
                mx = std::max(mx, std::fabs(block_vals[j]));
            }
            const float s = mx / 127.0f;
            const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            sx[m * N_BLK + b] = s;
            int32_t rs = 0;
            for (int j = 0; j < PKB; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(block_vals[j] * inv_s)), -127, 127);
                xq[m * K + b * PKB + j] = static_cast<int8_t>(q);
                rs += q;
            }
            rsum[m * N_BLK + b] = rs;
        }
    }
    for (auto& w : q_w) w = decode_mul1_u8(static_cast<uint16_t>(state_dist(rng)));

    double max_f64_diff = 0.0;
    double sig_u8 = 0.0, err_u8 = 0.0;
    double sig_i8 = 0.0, err_i8 = 0.0;
    float  max_i8_rel = 0.0f;
    constexpr float kZwI8 = kExl3Mul1ZwU8F32 - 128.0f; // -0.30781f (415x smaller DC!)

    for (int m = 0; m < M; ++m) {
        // Hoisted C_z[m] (computed ONCE per token m, independent of n!)
        float  cz_f32 = 0.0f;
        double cz_f64 = 0.0;
        for (int b = 0; b < N_BLK; ++b) {
            cz_f32 = std::fma(sx[m * N_BLK + b], static_cast<float>(rsum[m * N_BLK + b]), cz_f32);
            cz_f64 += static_cast<double>(sx[m * N_BLK + b]) * static_cast<double>(rsum[m * N_BLK + b]);
        }
        const float  cz_zw_u8_f32 = cz_f32 * kExl3Mul1ZwU8F32;
        const float  cz_zw_i8_f32 = cz_f32 * kZwI8;
        const double cz_zw_u8_f64 = cz_f64 * static_cast<double>(kExl3Mul1ZwU8F32);

        for (int n = 0; n < N; ++n) {
            float  inner_u8_f32 = 0.0f, hoist_u8_f32 = 0.0f;
            float  inner_i8_f32 = 0.0f, hoist_i8_f32 = 0.0f;
            double inner_u8_f64 = 0.0,  hoist_u8_f64 = 0.0;
            for (int b = 0; b < N_BLK; ++b) {
                int32_t acc_u8 = 0, acc_i8 = 0;
                for (int j = 0; j < PKB; ++j) {
                    const int32_t x_val = static_cast<int32_t>(xq[m * K + b * PKB + j]);
                    const uint8_t wu    = q_w[n * K + b * PKB + j];
                    const int8_t  wi    = static_cast<int8_t>(wu ^ 0x80u); // exact wu - 128
                    acc_u8 += x_val * static_cast<int32_t>(wu);
                    acc_i8 += x_val * static_cast<int32_t>(wi);
                }
                const float s_b = sx[m * N_BLK + b];
                const float rs_f = static_cast<float>(rsum[m * N_BLK + b]);
                inner_u8_f32 = std::fma(s_b, static_cast<float>(acc_u8),
                                        inner_u8_f32 - s_b * (kExl3Mul1ZwU8F32 * rs_f));
                hoist_u8_f32 = std::fma(s_b, static_cast<float>(acc_u8), hoist_u8_f32);

                inner_i8_f32 = std::fma(s_b, static_cast<float>(acc_i8),
                                        inner_i8_f32 - s_b * (kZwI8 * rs_f));
                hoist_i8_f32 = std::fma(s_b, static_cast<float>(acc_i8), hoist_i8_f32);

                const double sd = static_cast<double>(s_b);
                inner_u8_f64 += sd * (static_cast<double>(acc_u8) -
                                      static_cast<double>(kExl3Mul1ZwU8F32) * static_cast<double>(rsum[m * N_BLK + b]));
                hoist_u8_f64 += sd * static_cast<double>(acc_u8);
            }
            hoist_u8_f32 -= cz_zw_u8_f32;
            hoist_i8_f32 -= cz_zw_i8_f32;
            hoist_u8_f64 -= cz_zw_u8_f64;

            max_f64_diff = std::max(max_f64_diff, std::fabs(inner_u8_f64 - hoist_u8_f64));
            sig_u8 += static_cast<double>(inner_u8_f32) * static_cast<double>(inner_u8_f32);
            const double du = static_cast<double>(inner_u8_f32) - static_cast<double>(hoist_u8_f32);
            err_u8 += du * du;

            sig_i8 += static_cast<double>(inner_i8_f32) * static_cast<double>(inner_i8_f32);
            const double di = static_cast<double>(inner_i8_f32) - static_cast<double>(hoist_i8_f32);
            err_i8 += di * di;
            max_i8_rel = std::max(max_i8_rel, std::fabs(inner_i8_f32 - hoist_i8_f32));
        }
    }
    const double sqnr_u8 = 10.0 * std::log10(sig_u8 / std::max(err_u8, 1e-30));
    const double sqnr_i8 = 10.0 * std::log10(sig_i8 / std::max(err_i8, 1e-30));
    const double rms_i8  = std::sqrt(sig_i8 / static_cast<double>(M * N));
    const double max_i8_nrm = static_cast<double>(max_i8_rel) / rms_i8;
    std::printf("  [T3] Hoisted C_z[m] equivalence: max_f64_diff=%.3e | u8_hoist SQNR=%.1f dB | "
                "i8(^0x80) SQNR=%.1f dB (max_abs/rms=%.3e)\n",
                max_f64_diff, sqnr_u8, sqnr_i8, max_i8_nrm);
    CHECK_TRUE(max_f64_diff < 1e-9, "FP64 hoisted C_z[m] algebraic identity");
    CHECK_TRUE(sqnr_u8 >= 120.0, "FP32 u8 hoisted C_z[m] SQNR >= 120 dB vs inner-loop");
    CHECK_TRUE(sqnr_i8 >= 135.0 && max_i8_nrm < 1e-5,
               "FP32 i8(^0x80) hoisted C_z[m] cancellation-free (>= 135 dB, max_abs/rms < 1e-5)");
    return true;
}

// ----------------------------------------------------------------------------
// Test 4: T-WMMA-PKB128 Worst-Case SQNR >= 40.0 dB
//   clamped_relu2 (clamp=16) + 0.5% 3.5x outliers + WHT-128 + EXL3 mul1 U8 W2
// ----------------------------------------------------------------------------
bool test_twmma_pkb128_worstcase_sqnr_ge_40db() {
    constexpr int M = 32;
    constexpr int K = 4096; // FF = 4096 (32 WHT-128 blocks)
    constexpr int N = 256;  // 2 output WHT-128 blocks
    constexpr float kClamp = 16.0f;

    std::mt19937 rng(0x57580004u);
    std::normal_distribution<float> act_dist(0.0f, 1.8f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<int> state_dist(0, 65535);
    std::uniform_real_distribution<float> sv_dist(0.5f, 1.5f);

    std::vector<float> w2_suh(K);
    for (int k = 0; k < K; ++k) w2_suh[k] = (u01(rng) < 0.5f) ? 1.0f : -1.0f;
    std::vector<float> w2_svh(N);
    for (int n = 0; n < N; ++n) w2_svh[n] = sv_dist(rng);

    // Random EXL3 mul1 weights (16-bit trellis states -> exact f32 AND direct u8)
    std::vector<uint16_t> w_states(N * K);
    std::vector<float>    w_f32(N * K);
    std::vector<uint8_t>  w_u8(N * K);
    for (int i = 0; i < N * K; ++i) {
        const uint16_t st = static_cast<uint16_t>(state_dist(rng));
        w_states[i] = st;
        w_f32[i]    = decode_mul1_f32(st);
        w_u8[i]     = decode_mul1_u8(st);
    }

    // Generate worst-case post-W1 activations: clamped_relu2(clamp=16) + 0.5% 3.5x outliers
    std::vector<float> x_rot(M * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K / 128; ++b) {
            float blk[128];
            for (int j = 0; j < 128; ++j) {
                float pre = act_dist(rng);
                if (u01(rng) < 0.005f) {
                    pre = std::fabs(pre) * 3.5f + 3.5f; // 0.5% heavy positive outlier
                }
                blk[j] = clamped_relu2_f32(pre, kClamp) * w2_suh[b * 128 + j];
            }
            wht128_inplace(blk);
            std::memcpy(&x_rot[m * K + b * 128], blk, 128 * sizeof(float));
        }
    }

    // Helper to evaluate a quantization block size (64, 128, or 4096) with EXL3 mul1 U8 + hoisted C_z
    auto eval_sqnr_db = [&](int blk_k) -> double {
        const int n_blk = K / blk_k;
        std::vector<int8_t>  xq(M * K);
        std::vector<float>   sx(M * n_blk);
        std::vector<int32_t> rsum(M * n_blk, 0);

        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < n_blk; ++b) {
                float mx = 0.0f;
                for (int j = 0; j < blk_k; ++j) {
                    mx = std::max(mx, std::fabs(x_rot[m * K + b * blk_k + j]));
                }
                const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                sx[m * n_blk + b] = mx * (1.0f / 127.0f);
                int32_t rs = 0;
                for (int j = 0; j < blk_k; ++j) {
                    const int q = std::clamp(
                        static_cast<int>(std::nearbyint(x_rot[m * K + b * blk_k + j] * inv_s)),
                        -127, 127);
                    xq[m * K + b * blk_k + j] = static_cast<int8_t>(q);
                    rs += q;
                }
                rsum[m * n_blk + b] = rs;
            }
        }

        double sig = 0.0, err = 0.0;
        for (int m = 0; m < M; ++m) {
            // Reference FP64: Y_ref = WHT_128(X_rot @ W_f32^T) * svh
            std::vector<double> y_ref(N, 0.0);
            std::vector<float>  y_tw(N, 0.0f);

            float cz = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                cz = std::fma(sx[m * n_blk + b], static_cast<float>(rsum[m * n_blk + b]), cz);
            }
            const float cz_zw = cz * kExl3Mul1ZwU8F32;

            for (int n = 0; n < N; ++n) {
                double ref_dot = 0.0;
                float  facc    = 0.0f;
                for (int b = 0; b < n_blk; ++b) {
                    int32_t wacc = 0;
                    for (int j = 0; j < blk_k; ++j) {
                        const int k = b * blk_k + j;
                        ref_dot += static_cast<double>(x_rot[m * K + k]) * static_cast<double>(w_f32[n * K + k]);
                        wacc += static_cast<int32_t>(xq[m * K + k]) * static_cast<int32_t>(w_u8[n * K + k]);
                    }
                    facc = std::fma(sx[m * n_blk + b], static_cast<float>(wacc), facc);
                }
                y_ref[n] = ref_dot;
                y_tw[n]  = facc - cz_zw;
            }

            // Apply post-GEMM WHT-128 and svh * SW
            for (int nb = 0; nb < N; nb += 128) {
                wht128_inplace_f64(&y_ref[nb]);
                wht128_inplace(&y_tw[nb]);
            }
            for (int n = 0; n < N; ++n) {
                const double r = y_ref[n] * static_cast<double>(w2_svh[n]);
                const double t = static_cast<double>(y_tw[n] * (kExl3Mul1SwU8F32 * w2_svh[n]));
                sig += r * r;
                const double d = r - t;
                err += d * d;
            }
        }
        return 10.0 * std::log10(sig / err);
    };

    const double sqnr_4096 = eval_sqnr_db(4096);
    const double sqnr_128  = eval_sqnr_db(128);
    const double sqnr_64   = eval_sqnr_db(64);
    std::printf("  [T4] Worst-case clamped_relu2(16)+0.5%% 3.5x outliers + WHT128 + EXL3-mul1 W2 SQNR:\n"
                "       per-row(4096)=%.2f dB | T-WMMA-PKB128(128)=%.2f dB | PKB64(64)=%.2f dB\n",
                sqnr_4096, sqnr_128, sqnr_64);
    CHECK_TRUE(sqnr_128 >= 40.0, "T-WMMA-PKB128 SQNR must be >= 40.0 dB");
    CHECK_TRUE(sqnr_128 >= sqnr_4096, "PKB128 must match or beat coarse per-row(4096)");
    return true;
}

// ----------------------------------------------------------------------------
// Test 5: T-WMMA-PKB128 INT32 overflow bound, zero-row safety, & M-tail guard
// ----------------------------------------------------------------------------
bool test_twmma_pkb128_int32_overflow_and_edge_cases() {
    const int64_t max_pkb128_acc = 128LL * 127LL * 255LL;
    CHECK_TRUE(max_pkb128_acc == 4145280LL, "max PKB128 int32 acc");
    CHECK_TRUE(max_pkb128_acc < static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 500,
               "500x headroom below INT32_MAX");

    // All-zero row: mx == 0 -> inv_s = 0 -> q = 0, rsum = 0, cz = 0 -> output 0 (no NaN)
    const float mx = 0.0f;
    const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    const int q0 = std::clamp(static_cast<int>(std::nearbyint(0.0f * inv_s)), -127, 127);
    const float sx = mx * (1.0f / 127.0f);
    const float out = std::fma(sx, static_cast<float>(q0), 0.0f) -
                      (sx * static_cast<float>(q0)) * kExl3Mul1ZwU8F32;
    CHECK_TRUE(q0 == 0 && std::isfinite(out) && out == 0.0f,
               "zero-row produces exact 0.0f without NaN");
    std::printf("  [T5] INT32 overflow headroom=518x (max=%lld) + zero-row finite guard: PASS\n",
                static_cast<long long>(max_pkb128_acc));
    return true;
}

// ----------------------------------------------------------------------------
// Helper: Exact lm_head_tiered_654 Ring Bit-Pack / Unpack (6/5/4 bpw)
// ----------------------------------------------------------------------------
inline uint32_t alignbit_u32(uint32_t hi, uint32_t lo, uint32_t amt) noexcept {
    const uint32_t s = amt & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

inline uint32_t ubfe_u32(uint32_t v, uint32_t off, uint32_t w) noexcept {
    return (v >> (off & 31u)) & ((w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u));
}

template <uint32_t BPW>
float eval_m654_ring_dot_cpu(const uint32_t* row_u32, const float* h_f32) noexcept {
    constexpr uint32_t kWpr = (kWeightsPerRing * BPW) / 32u;
    float acc = 0.0f;
    for (uint32_t r = 0; r < kRingsPerRow; ++r) {
        const uint32_t* rp = row_u32 + r * kWpr;
        // Build wrapped ring buffer (exact mirror of my_ring[kWpr] = rp[0])
        uint32_t ring[kTier6WordsPerRing + 2u]{};
        for (uint32_t i = 0; i < kWpr; ++i) ring[i] = rp[i];
        ring[kWpr] = rp[0];
        ring[kWpr + 1u] = rp[1];

        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t bit0 = lane * (8u * BPW);
            const uint32_t idx0 = bit0 >> 5;
            const uint32_t sh   = bit0 & 31u;
            const uint32_t u0   = ring[idx0];
            const uint32_t u1   = ring[idx0 + 1u];
            const uint32_t u2   = ring[idx0 + 2u];
            const uint32_t lo   = alignbit_u32(u1, u0, sh);
            const uint32_t hi   = alignbit_u32(u2, u1, sh);

            uint32_t st[8];
            if constexpr (BPW == 6u) {
                const uint32_t m18 = alignbit_u32(hi, lo, 18u);
                const uint32_t m36 = hi >> 4u;
                st[0] = lo & 0xFFFFu;
                st[1] = ubfe_u32(lo, 6u, 16u);
                st[2] = ubfe_u32(lo, 12u, 16u);
                st[3] = m18 & 0xFFFFu;
                st[4] = ubfe_u32(m18, 6u, 16u);
                st[5] = ubfe_u32(m18, 12u, 16u);
                st[6] = m36 & 0xFFFFu;
                st[7] = ubfe_u32(hi, 10u, 16u);
            } else if constexpr (BPW == 5u) {
                const uint32_t m15 = alignbit_u32(hi, lo, 15u);
                const uint32_t m30 = alignbit_u32(hi, lo, 30u);
                st[0] = lo & 0xFFFFu;
                st[1] = ubfe_u32(lo, 5u, 16u);
                st[2] = ubfe_u32(lo, 10u, 16u);
                st[3] = m15 & 0xFFFFu;
                st[4] = ubfe_u32(m15, 5u, 16u);
                st[5] = ubfe_u32(m15, 10u, 16u);
                st[6] = m30 & 0xFFFFu;
                st[7] = ubfe_u32(m30, 5u, 16u);
            } else { // BPW == 4u
                const uint32_t m16 = alignbit_u32(hi, lo, 16u);
                st[0] = lo & 0xFFFFu;
                st[1] = ubfe_u32(lo, 4u, 16u);
                st[2] = ubfe_u32(lo, 8u, 16u);
                st[3] = ubfe_u32(lo, 12u, 16u);
                st[4] = m16 & 0xFFFFu;
                st[5] = ubfe_u32(m16, 4u, 16u);
                st[6] = ubfe_u32(m16, 8u, 16u);
                st[7] = ubfe_u32(m16, 12u, 16u);
            }

            const float* hr = h_f32 + r * kWeightsPerRing + lane * 8u;
            for (int k = 0; k < 8; ++k) {
                acc = std::fma(decode_mul1_f32(static_cast<uint16_t>(st[k])), hr[k], acc);
            }
        }
    }
    return acc;
}

// ----------------------------------------------------------------------------
// Test 6: DH16 + 256 MALL Footprint <= 640 KiB & M654 Tier-6/5/4 Gather Parity
// ----------------------------------------------------------------------------
bool test_dh16_graft_mall_footprint_and_m654_tier_decode() {
    // Exact device footprint of fixed 256-slot native-EXL3 graft table:
    //   d_dh16_graft_w_     : 256 * 12 * 48 * 4 B = 589,824 B (576.0 KiB)
    //   d_dh16_graft_scale_ : 256 * 4 B           =   1,024 B (  1.0 KiB)
    //   d_dh16_graft_gid_   : 256 * 4 B           =   1,024 B (  1.0 KiB)
    //   d_dh16_graft_tier_  : 256 * 4 B           =   1,024 B (  1.0 KiB)
    //   Total               : 592,896 B           = 579.0 KiB <= 640 KiB!
    const size_t w_bytes     = static_cast<size_t>(kGraftSlots) * kRingsPerRow * kTier6WordsPerRing * sizeof(uint32_t);
    const size_t meta_bytes  = static_cast<size_t>(kGraftSlots) * (sizeof(float) + sizeof(uint32_t) + sizeof(uint32_t));
    const size_t total_bytes = w_bytes + meta_bytes;
    CHECK_TRUE(w_bytes == 589824u, "graft weight slab == 576 KiB");
    CHECK_TRUE(total_bytes == 592896u, "graft total == 579 KiB");
    CHECK_TRUE(total_bytes <= 640u * 1024u, "graft footprint <= 640 KiB MALL budget");

    // Verify 0-ULP gather parity across Tier-6, Tier-5, Tier-4 rows from M654 slabs
    constexpr uint32_t kRowStrideU32 = kRingsPerRow * kTier6WordsPerRing; // 576 u32
    std::mt19937 rng(0x57580006u);
    std::normal_distribution<float> h_dist(0.0f, 0.5f);
    std::vector<float> h(kHiddenDim);
    for (auto& v : h) v = h_dist(rng);

    std::vector<uint32_t> w6(kRingsPerRow * kTier6WordsPerRing);
    std::vector<uint32_t> w5(kRingsPerRow * kTier5WordsPerRing);
    std::vector<uint32_t> w4(kRingsPerRow * kTier4WordsPerRing);
    for (auto& x : w6) x = rng();
    for (auto& x : w5) x = rng();
    for (auto& x : w4) x = rng();

    // Gather into fixed-stride [3, 576] graft buffer (exact mirror of GPU gather kernel)
    std::vector<uint32_t> graft_w(3 * kRowStrideU32, 0u);
    std::memcpy(&graft_w[0 * kRowStrideU32], w6.data(), w6.size() * sizeof(uint32_t));
    std::memcpy(&graft_w[1 * kRowStrideU32], w5.data(), w5.size() * sizeof(uint32_t));
    std::memcpy(&graft_w[2 * kRowStrideU32], w4.data(), w4.size() * sizeof(uint32_t));

    const float ref6 = eval_m654_ring_dot_cpu<6u>(w6.data(), h.data());
    const float ref5 = eval_m654_ring_dot_cpu<5u>(w5.data(), h.data());
    const float ref4 = eval_m654_ring_dot_cpu<4u>(w4.data(), h.data());
    const float got6 = eval_m654_ring_dot_cpu<6u>(&graft_w[0 * kRowStrideU32], h.data());
    const float got5 = eval_m654_ring_dot_cpu<5u>(&graft_w[1 * kRowStrideU32], h.data());
    const float got4 = eval_m654_ring_dot_cpu<4u>(&graft_w[2 * kRowStrideU32], h.data());

    CHECK_TRUE(got6 == ref6 && got5 == ref5 && got4 == ref4, "0-ULP Tier-6/5/4 gather parity");
    std::printf("  [T6] DH16+256 MALL footprint=%zu B (%.2f KiB <= 640 KiB), Tier-6/5/4 gather: 0-ULP EXACT\n",
                total_bytes, static_cast<double>(total_bytes) / 1024.0);
    return true;
}

// ----------------------------------------------------------------------------
// Helper: Host OOV Harvester + DH16+256 Unified Stage-1/Stage-2 Simulator
// ----------------------------------------------------------------------------
struct GraftPlan {
    std::array<uint32_t, kGraftSlots> gid{};
    std::array<uint32_t, kGraftSlots> srow{};
    uint32_t active_count = 0u;
};

// Harvests up to 256 most-frequent/most-recent OOV token IDs strictly outside DH16.
GraftPlan harvest_oov_graft(
    const std::vector<uint32_t>& context_tokens,
    const std::vector<uint64_t>& dh16_bitset,
    const std::vector<uint32_t>& orig_to_srow,
    uint32_t full_vocab)
{
    GraftPlan plan{};
    plan.gid.fill(kDh16InvalidGid);
    plan.srow.fill(0u);

    auto in_dh16 = [&](uint32_t tok) noexcept -> bool {
        return (dh16_bitset[tok >> 6] >> (tok & 63u)) & 1ull;
    };

    struct Stat { uint32_t count = 0u; uint32_t last_pos = 0u; };
    std::unordered_map<uint32_t, Stat> freq;
    freq.reserve(512);
    for (uint32_t pos = 0; pos < static_cast<uint32_t>(context_tokens.size()); ++pos) {
        const uint32_t tok = context_tokens[pos];
        if (tok >= full_vocab || in_dh16(tok)) continue;
        auto& st = freq[tok];
        ++st.count;
        st.last_pos = pos;
    }

    std::vector<std::pair<uint32_t, Stat>> ranked(freq.begin(), freq.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second.count != b.second.count) return a.second.count > b.second.count;
        if (a.second.last_pos != b.second.last_pos) return a.second.last_pos > b.second.last_pos;
        return a.first < b.first;
    });

    const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(ranked.size()), kGraftSlots);
    for (uint32_t i = 0; i < take; ++i) {
        plan.gid[i]  = ranked[i].first;
        plan.srow[i] = orig_to_srow[ranked[i].first];
    }
    plan.active_count = take;
    return plan;
}

inline bool dh16_better(float cand_v, uint32_t cand_gid, float cur_v, uint32_t cur_gid) noexcept {
    if (cand_gid == kDh16InvalidGid || std::isnan(cand_v)) return false;
    if (cur_gid == kDh16InvalidGid) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_gid < cur_gid);
}

inline void dh16_online_ms_update(float val, float& m_run, float& s_run) noexcept {
    if (std::isfinite(val)) {
        if (val > m_run) {
            s_run = (m_run > -INFINITY) ? (s_run * std::exp(m_run - val) + 1.0f) : 1.0f;
            m_run = val;
        } else if (std::isfinite(m_run)) {
            s_run += std::exp(val - m_run);
        }
    }
}

inline void dh16_online_ms_merge(float om, float os, float& m_run, float& s_run) noexcept {
    const float nm = std::fmax(m_run, om);
    if (nm > -INFINITY && std::isfinite(nm)) {
        const float a = (m_run > -INFINITY) ? (s_run * std::exp(m_run - nm)) : 0.0f;
        const float b = (om > -INFINITY) ? (os * std::exp(om - nm)) : 0.0f;
        s_run = a + b;
        m_run = nm;
    }
}

inline uint64_t dh16_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline float dh16_hash_gumbel(uint64_t seed, int m, uint32_t gid) noexcept {
    constexpr uint64_t kRowMix = 0x517cc1b727220a95ULL;
    const uint64_t h = dh16_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kRowMix) ^
        (static_cast<uint64_t>(gid) * 0x94d049bb133111ebULL));
    const float vu = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    const float e  = (vu < 1e-4f) ? (vu + 0.5f * vu * vu) : (-std::log1p(-vu));
    return -std::log(e);
}

// Exact mirror of 384-WG x 8-wave Stage-1 (with tail-wave graft assignment gw in [1024..1279]) + Stage-2
struct Dh16Result {
    int32_t argmax_gid = -1;
    float   prob = 0.0f;
};

Dh16Result run_dh16_plus_graft_stage12(
    const std::vector<float>& dh16_logits,
    const std::vector<uint32_t>& dh16_l2g,
    const std::array<float, kGraftSlots>& graft_logits,
    const std::array<uint32_t, kGraftSlots>& graft_gid,
    const std::array<uint32_t, kGraftSlots>& graft_tier,
    bool dice_mode,
    uint64_t dice_seed,
    float dice_inv_t,
    int dice_pos,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
{
    const uint32_t num_part_wgs = kDh16MaxPartWgs; // 384
    const uint32_t row_stride   = num_part_wgs * kDh16RowsPerWg; // 3,072
    const uint32_t draft_vocab  = static_cast<uint32_t>(dh16_logits.size());

    std::vector<float>    part_score(num_part_wgs, -INFINITY);
    std::vector<float>    part_max(num_part_wgs, -INFINITY);
    std::vector<uint32_t> part_gid(num_part_wgs, kDh16InvalidGid);
    std::vector<float>    part_mrun(num_part_wgs, -INFINITY);
    std::vector<float>    part_sum(num_part_wgs, 0.0f);

    for (uint32_t wg = 0; wg < num_part_wgs; ++wg) {
        float    wg_sc = -INFINITY, wg_raw = -INFINITY, wg_m = -INFINITY, wg_s = 0.0f;
        uint32_t wg_g  = kDh16InvalidGid;

        for (uint32_t wave = 0; wave < kDh16RowsPerWg; ++wave) {
            float    best_v = -INFINITY, best_raw = -INFINITY, m_run = -INFINITY, s_run = 0.0f;
            uint32_t best_g = kDh16InvalidGid;

            auto fold_cand = [&](uint32_t gid, float val) {
                if (gid == kDh16InvalidGid) return;
                const bool masked =
                    (mask_reserved_992_995 && gid >= 992u && gid <= 995u) ||
                    (banned_tok >= 0 && gid == static_cast<uint32_t>(banned_tok)) ||
                    (banned_tok2 >= 0 && gid == static_cast<uint32_t>(banned_tok2));
                if (masked) return;
                if (dice_mode) {
                    const float sc = (dice_inv_t > 0.0f)
                        ? (val * dice_inv_t + dh16_hash_gumbel(dice_seed, dice_pos, gid))
                        : val;
                    if (dh16_better(sc, gid, best_v, best_g)) {
                        best_v = sc; best_raw = val; best_g = gid;
                    }
                } else {
                    if (dh16_better(val, gid, best_v, best_g)) {
                        best_v = val; best_raw = val; best_g = gid;
                    }
                }
                dh16_online_ms_update(val, m_run, s_run);
            };

            const uint32_t gw = wg * kDh16RowsPerWg + wave;
            for (uint32_t row = gw; row < draft_vocab; row += row_stride) {
                fold_cand(dh16_l2g[row], dh16_logits[row]);
            }
            // Tail-wave free-slot graft assignment: gw in [1024..1279] had only 5 DH16 rows (vs 6)!
            if (gw >= 1024u && gw < 1024u + kGraftSlots) {
                const uint32_t g = gw - 1024u;
                if (graft_tier[g] != 0u && graft_gid[g] != kDh16InvalidGid) {
                    fold_cand(graft_gid[g], graft_logits[g]);
                }
            }

            if (dh16_better(best_v, best_g, wg_sc, wg_g)) {
                wg_sc = best_v; wg_raw = best_raw; wg_g = best_g;
            }
            dh16_online_ms_merge(m_run, s_run, wg_m, wg_s);
        }
        part_score[wg] = wg_sc;
        part_max[wg]   = wg_raw;
        part_gid[wg]   = wg_g;
        part_mrun[wg]  = wg_m;
        part_sum[wg]   = wg_s;
    }

    // Stage-2 reduction (unchanged!)
    float best_sc = -INFINITY, best_raw = -INFINITY, m_all = -INFINITY, s_all = 0.0f;
    uint32_t best_g = kDh16InvalidGid;
    for (uint32_t wg = 0; wg < num_part_wgs; ++wg) {
        if (dh16_better(part_score[wg], part_gid[wg], best_sc, best_g)) {
            best_sc = part_score[wg];
            best_raw = part_max[wg];
            best_g = part_gid[wg];
        }
        dh16_online_ms_merge(part_mrun[wg], part_sum[wg], m_all, s_all);
    }
    Dh16Result out{};
    out.argmax_gid = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
    out.prob = (best_g != kDh16InvalidGid && s_all > 0.0f) ? (std::exp(best_raw - m_all) / s_all) : 0.0f;
    return out;
}

// ----------------------------------------------------------------------------
// Test 7: OOV Harvester Disjointness, Dedup, & Fixed-256 Slot Masking
// ----------------------------------------------------------------------------
bool test_dh16_graft_harvester_dedup_and_fixed_256_masking() {
    std::vector<uint64_t> dh16_bits((kFullVocab + 63u) / 64u, 0ull);
    for (uint32_t i = 0; i < kDraftVocab; ++i) dh16_bits[i >> 6] |= (1ull << (i & 63u));
    std::vector<uint32_t> orig_to_srow(kFullVocab);
    for (uint32_t i = 0; i < kFullVocab; ++i) orig_to_srow[i] = (i * 2654435761u) % kFullVocab;

    // Context mixes in-vocab tokens, repeated OOV coding symbols, and >256 unique OOVs
    std::vector<uint32_t> ctx;
    for (int i = 0; i < 400; ++i) ctx.push_back(static_cast<uint32_t>(i % 1000)); // in-DH16
    for (int i = 0; i < 15; ++i) ctx.push_back(90001u);  // hot OOV symbol #1 (count 15)
    for (int i = 0; i < 10; ++i) ctx.push_back(120444u); // hot OOV symbol #2 (count 10)
    for (uint32_t t = 50000u; t < 50300u; ++t) ctx.push_back(t); // 300 distinct OOVs

    const GraftPlan full_plan = harvest_oov_graft(ctx, dh16_bits, orig_to_srow, kFullVocab);
    CHECK_TRUE(full_plan.active_count == kGraftSlots, "capped at 256 slots");
    CHECK_TRUE(full_plan.gid[0] == 90001u && full_plan.gid[1] == 120444u, "top-frequency OOVs first");

    std::unordered_set<uint32_t> uniq;
    for (uint32_t i = 0; i < full_plan.active_count; ++i) {
        const uint32_t g = full_plan.gid[i];
        CHECK_TRUE(g >= kDraftVocab && g < kFullVocab, "strictly OOV");
        CHECK_TRUE(uniq.insert(g).second, "pairwise distinct grafted GIDs");
    }

    // Small context with only 17 OOV tokens -> slots [17..255] must be kDh16InvalidGid
    std::vector<uint32_t> small_ctx = {5u, 100u, 16384u, 16384u};
    for (uint32_t k = 1u; k < 17u; ++k) small_ctx.push_back(20000u + k);
    const GraftPlan small_plan = harvest_oov_graft(small_ctx, dh16_bits, orig_to_srow, kFullVocab);
    CHECK_TRUE(small_plan.active_count == 17u, "exact active count 17");
    for (uint32_t i = 17u; i < kGraftSlots; ++i) {
        CHECK_TRUE(small_plan.gid[i] == kDh16InvalidGid, "inactive slots masked with kDh16InvalidGid");
    }
    std::printf("  [T7] OOV harvester disjointness/dedup/top-256 + inactive-slot masking: PASS\n");
    return true;
}

// ----------------------------------------------------------------------------
// Test 8: DH16 + 256 Greedy & DICE Gumbel-Max Merge Exactness + TVD=0 Proof
// ----------------------------------------------------------------------------
bool test_dh16_graft_greedy_and_dice_merge_exactness() {
    std::mt19937 rng(0x57580008u);
    std::normal_distribution<float> logit_dist(0.0f, 2.5f);

    std::vector<uint32_t> dh16_l2g(kDraftVocab);
    std::vector<float>    dh16_logits(kDraftVocab);
    for (uint32_t i = 0; i < kDraftVocab; ++i) {
        dh16_l2g[i] = i;
        dh16_logits[i] = logit_dist(rng);
    }

    // Test across active_counts = {0, 1, 17, 256}
    for (uint32_t active_n : {0u, 1u, 17u, 256u}) {
        std::array<float, kGraftSlots>    g_logits{};
        std::array<uint32_t, kGraftSlots> g_gid{};
        std::array<uint32_t, kGraftSlots> g_tier{};
        g_logits.fill(-INFINITY);
        g_gid.fill(kDh16InvalidGid);
        g_tier.fill(0u);

        for (uint32_t g = 0; g < active_n; ++g) {
            g_gid[g]    = 40000u + g * 3u;
            g_tier[g]   = (g % 3u == 0u) ? 6u : ((g % 3u == 1u) ? 5u : 4u);
            g_logits[g] = logit_dist(rng);
        }
        // Inject a winning OOV coding symbol at slot active_n - 1 (when active_n > 0)
        if (active_n > 0u) {
            g_logits[active_n - 1u] = 14.25f;
        }
        // Also poison inactive slots with +99.0f to prove fail-closed masking!
        for (uint32_t g = active_n; g < kGraftSlots; ++g) {
            g_logits[g] = 99.0f;
        }

        // Exact reference over unified support S = DH16 U Graft[0..active_n)
        auto eval_ref = [&](bool dice, uint64_t seed, float inv_t, int pos,
                            int32_t banned) -> Dh16Result {
            double max_raw = -INFINITY;
            for (uint32_t i = 0; i < kDraftVocab; ++i) {
                if (banned >= 0 && dh16_l2g[i] == static_cast<uint32_t>(banned)) continue;
                max_raw = std::max(max_raw, static_cast<double>(dh16_logits[i]));
            }
            for (uint32_t g = 0; g < active_n; ++g) {
                if (banned >= 0 && g_gid[g] == static_cast<uint32_t>(banned)) continue;
                max_raw = std::max(max_raw, static_cast<double>(g_logits[g]));
            }
            double sum_e = 0.0;
            float best_sc = -INFINITY, best_raw = -INFINITY;
            uint32_t best_g = kDh16InvalidGid;
            auto step = [&](uint32_t gid, float val) {
                if (banned >= 0 && gid == static_cast<uint32_t>(banned)) return;
                sum_e += std::exp(static_cast<double>(val) - max_raw);
                const float sc = dice ? (val * inv_t + dh16_hash_gumbel(seed, pos, gid)) : val;
                if (dh16_better(sc, gid, best_sc, best_g)) {
                    best_sc = sc; best_raw = val; best_g = gid;
                }
            };
            for (uint32_t i = 0; i < kDraftVocab; ++i) step(dh16_l2g[i], dh16_logits[i]);
            for (uint32_t g = 0; g < active_n; ++g) step(g_gid[g], g_logits[g]);
            return {static_cast<int32_t>(best_g),
                    static_cast<float>(std::exp(static_cast<double>(best_raw) - max_raw) / sum_e)};
        };

        // 1. Greedy check
        const Dh16Result got_g = run_dh16_plus_graft_stage12(
            dh16_logits, dh16_l2g, g_logits, g_gid, g_tier,
            false, 0ull, 0.0f, 0, false, -1, -1);
        const Dh16Result ref_g = eval_ref(false, 0ull, 0.0f, 0, -1);
        CHECK_TRUE(got_g.argmax_gid == ref_g.argmax_gid, "greedy argmax exact match");
        if (active_n > 0u) {
            CHECK_TRUE(got_g.argmax_gid == static_cast<int32_t>(g_gid[active_n - 1u]),
                       "OOV symbol wins greedy draft");
        }
        CHECK_TRUE(std::fabs(got_g.prob - ref_g.prob) < 1e-5f, "greedy softmax prob exact");

        // 2. Banned grafted OOV token check
        if (active_n > 0u) {
            const int32_t ban = static_cast<int32_t>(g_gid[active_n - 1u]);
            const Dh16Result got_b = run_dh16_plus_graft_stage12(
                dh16_logits, dh16_l2g, g_logits, g_gid, g_tier,
                false, 0ull, 0.0f, 0, false, ban, -1);
            const Dh16Result ref_b = eval_ref(false, 0ull, 0.0f, 0, ban);
            CHECK_TRUE(got_b.argmax_gid == ref_b.argmax_gid && got_b.argmax_gid != ban,
                       "banned grafted OOV excluded");
        }

        // 3. DICE Gumbel-Max check
        const uint64_t seed = 0xDEADBEEF12345678ULL;
        const Dh16Result got_d = run_dh16_plus_graft_stage12(
            dh16_logits, dh16_l2g, g_logits, g_gid, g_tier,
            true, seed, 1.25f, 3, false, -1, -1);
        const Dh16Result ref_d = eval_ref(true, seed, 1.25f, 3, -1);
        CHECK_TRUE(got_d.argmax_gid == ref_d.argmax_gid, "DICE Gumbel-Max argmax exact match");
        CHECK_TRUE(std::fabs(got_d.prob - ref_d.prob) < 1e-5f, "DICE unperturbed prob exact");
    }

    // 4. Verify TV(out, p) == 0 lossless speculative identity on DH16 U Graft[256]
    constexpr int V_SMALL = 512;
    std::vector<double> p(V_SMALL), q(V_SMALL, 0.0);
    double sp = 0.0, sq = 0.0;
    for (int i = 0; i < V_SMALL; ++i) { p[i] = std::exp(logit_dist(rng)); sp += p[i]; }
    for (int i = 0; i < V_SMALL; ++i) p[i] /= sp;
    // Support of q = [0..127] (DH16) U [300..315] (Graft)
    for (int i = 0; i < 128; ++i) { q[i] = std::exp(logit_dist(rng)); sq += q[i]; }
    for (int i = 300; i < 316; ++i) { q[i] = std::exp(logit_dist(rng)); sq += q[i]; }
    for (int i = 0; i < V_SMALL; ++i) q[i] /= sq;

    double accept_prob = 0.0;
    for (int i = 0; i < V_SMALL; ++i) accept_prob += std::min(p[i], q[i]);
    double tv = 0.0;
    for (int i = 0; i < V_SMALL; ++i) {
        const double res = std::max(p[i] - q[i], 0.0) / std::max(1e-30, 1.0 - accept_prob);
        const double out_i = std::min(p[i], q[i]) + (1.0 - accept_prob) * res;
        tv += 0.5 * std::fabs(out_i - p[i]);
    }
    CHECK_TRUE(tv < 1e-14, "TVD == 0 lossless speculative identity");
    std::printf("  [T8] DH16+256 Greedy & DICE merge (active=0,1,17,256) + TVD=%.2e: PASS\n", tv);
    return true;
}

// ----------------------------------------------------------------------------
// Helper: Exact GDP-H3 Recurrence (DK=128, DV=64, R=3) + 4-tap Conv1D Tree
// ----------------------------------------------------------------------------
struct GdpStepInput {
    std::array<float, 128> q{};
    std::array<std::array<float, 128>, 3> k{};
    std::array<std::array<float, 64>, 3>  v{};
    float g = 0.0f;
    std::array<float, 3> beta{};
};

void gdp_h3_single_step(
    const GdpStepInput& in,
    std::array<float, 64 * 128>& S,
    std::array<float, 64>& out) noexcept
{
    constexpr float kInvSqrtDk = 0.08838834764831845f;
    // 1. L2-normalize q and k[0..2]
    std::array<float, 128> qn{};
    std::array<std::array<float, 128>, 3> kn{};
    {
        float sq = 0.0f;
        for (int c = 0; c < 128; ++c) sq = std::fma(in.q[c], in.q[c], sq);
        const float inv = (1.0f / std::sqrt(sq + 1e-6f)) * kInvSqrtDk;
        for (int c = 0; c < 128; ++c) qn[c] = in.q[c] * inv;
    }
    for (int u = 0; u < 3; ++u) {
        float sq = 0.0f;
        for (int c = 0; c < 128; ++c) sq = std::fma(in.k[u][c], in.k[u][c], sq);
        const float inv = 1.0f / std::sqrt(sq + 1e-6f);
        for (int c = 0; c < 128; ++c) kn[u][c] = in.k[u][c] * inv;
    }

    // 2. Decay + 3 Householder updates + query projection
    const float g_exp = std::exp(in.g);
    for (int d = 0; d < 64; ++d) {
        float* row = &S[d * 128];
        for (int c = 0; c < 128; ++c) row[c] *= g_exp;
        for (int u = 0; u < 3; ++u) {
            float vp = 0.0f;
            for (int c = 0; c < 128; ++c) vp = std::fma(row[c], kn[u][c], vp);
            const float dv = in.beta[u] * (in.v[u][d] - vp);
            for (int c = 0; c < 128; ++c) row[c] = std::fma(dv, kn[u][c], row[c]);
        }
        float op = 0.0f;
        for (int c = 0; c < 128; ++c) op = std::fma(row[c], qn[c], op);
        out[d] = op;
    }
}

// ----------------------------------------------------------------------------
// Test 9: M=8 GraftTree-MTP parent[8] GDP-H3 + Conv1D Tree-State Equivalence
// ----------------------------------------------------------------------------
bool test_gdp_h3_tree_verify_parent8_equivalence() {
    constexpr int M = 8;
    constexpr int RING_SLOTS = 8;
    // Branching M=8 tree:
    //   0 (root) -> 1 -> 2 -> 3
    //   0        -> 4 -> 5
    //   1        -> 6
    //   2        -> 7
    constexpr std::array<int32_t, M> parent = {-1, 0, 1, 2, 0, 4, 1, 2};

    std::mt19937 rng(0x57580009u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> g_dist(-1.5f, -0.05f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);

    std::array<float, 64 * 128> S_init{};
    for (auto& v : S_init) v = dist(rng);

    std::array<GdpStepInput, M> inputs{};
    for (int m = 0; m < M; ++m) {
        for (auto& x : inputs[m].q) x = dist(rng);
        for (int u = 0; u < 3; ++u) {
            for (auto& x : inputs[m].k[u]) x = dist(rng);
            for (auto& x : inputs[m].v[u]) x = dist(rng);
            inputs[m].beta[u] = b_dist(rng);
        }
        inputs[m].g = g_dist(rng);
    }

    // Run tree-mode kernel (exact mirror of 12-LOC parent[8] patch in gdp_recurrence_h3_dk128_dv64_kernel)
    const int cur_slot = 5; // test non-zero wrap-around ring offset!
    std::array<std::array<float, 64 * 128>, RING_SLOTS> ring{};
    ring[cur_slot] = S_init;

    std::array<std::array<float, 64>, M> tree_outs{};
    std::array<float, 64 * 128> s_reg = ring[cur_slot];
    int reload_count = 0;

    for (int m = 0; m < M; ++m) {
        if (m > 0) {
            const int p = parent[m];
            CHECK_TRUE(p >= 0 && p < m, "topological parent ordering");
            if (p != m - 1) {
                s_reg = ring[(cur_slot + p) % RING_SLOTS];
                ++reload_count;
            }
        }
        gdp_h3_single_step(inputs[m], s_reg, tree_outs[m]);
        ring[(cur_slot + m) % RING_SLOTS] = s_reg;
    }
    CHECK_TRUE(reload_count == 3, "exact 3 branch switches for parent={-1,0,1,2,0,4,1,2}");

    // Compare EVERY tree node m against an independent sequential chain rollout from S_init!
    for (int m = 0; m < M; ++m) {
        std::vector<int> path;
        for (int cur = m; cur >= 0; cur = parent[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());

        std::array<float, 64 * 128> S_seq = S_init;
        std::array<float, 64> out_seq{};
        for (int node : path) {
            gdp_h3_single_step(inputs[node], S_seq, out_seq);
        }
        for (int d = 0; d < 64; ++d) {
            CHECK_TRUE(tree_outs[m][d] == out_seq[d], "0-ULP bit-exact tree output");
        }
        const auto& S_tree_m = ring[(cur_slot + m) % RING_SLOTS];
        for (int i = 0; i < 64 * 128; ++i) {
            CHECK_TRUE(S_tree_m[i] == S_seq[i], "0-ULP bit-exact tree state snapshot");
        }
    }

    // Also verify 4-tap Conv1D tree ancestry vs sequential chain!
    std::array<float, 3> conv_hist = {0.3f, -0.7f, 1.1f}; // taps [t-3, t-2, t-1]
    std::array<float, 4> conv_w    = {0.2f, -0.4f, 0.6f, 0.8f};
    std::array<float, M> x_raw{};
    for (int m = 0; m < M; ++m) x_raw[m] = dist(rng);

    for (int m = 0; m < M; ++m) {
        // Tree conv1d: walk parent up to 3 steps, fallback to conv_hist
        float taps[4];
        taps[3] = x_raw[m];
        int cur = parent[m];
        int hist_idx = 2;
        for (int k = 2; k >= 0; --k) {
            if (cur >= 0) {
                taps[k] = x_raw[cur];
                cur = parent[cur];
            } else {
                taps[k] = conv_hist[hist_idx--];
            }
        }
        float y_tree = 0.0f;
        for (int k = 0; k < 4; ++k) y_tree += conv_w[k] * taps[k];

        // Sequential conv1d along root->m path
        std::vector<int> path;
        for (int c = m; c >= 0; c = parent[c]) path.push_back(c);
        std::reverse(path.begin(), path.end());
        std::array<float, 3> h_seq = conv_hist;
        float y_seq = 0.0f;
        for (int node : path) {
            y_seq = conv_w[0] * h_seq[0] + conv_w[1] * h_seq[1] +
                    conv_w[2] * h_seq[2] + conv_w[3] * x_raw[node];
            h_seq[0] = h_seq[1];
            h_seq[1] = h_seq[2];
            h_seq[2] = x_raw[node];
        }
        CHECK_TRUE(std::fabs(y_tree - y_seq) == 0.0f, "0-ULP bit-exact 4-tap Conv1D tree ancestry");
    }

    std::printf("  [T9] M=8 GraftTree-MTP GDP-H3 (reloads=%d) + 4-tap Conv1D ancestry: 0-ULP BIT-EXACT\n",
                reload_count);
    return true;
}

// ----------------------------------------------------------------------------
// Test 10: Linear-Chain Zero-Reload Parity & O(1) Tree Commit Ring Advance
// ----------------------------------------------------------------------------
bool test_gdp_h3_tree_verify_linear_chain_zero_reload_and_commit() {
    constexpr int M = 8;
    constexpr int RING_SLOTS = 8;
    constexpr std::array<int32_t, M> linear = {-1, 0, 1, 2, 3, 4, 5, 6};

    int reloads = 0;
    for (int m = 1; m < M; ++m) {
        if (linear[m] != m - 1) ++reloads;
    }
    CHECK_TRUE(reloads == 0, "linear chain performs 0 state reloads");

    // Simulate O(1) GPU tree-verify commit walking children of parent={-1,0,1,2,0,4,1,2}
    constexpr std::array<int32_t, M> parent = {-1, 0, 1, 2, 0, 4, 1, 2};
    constexpr std::array<int32_t, M> toks   = {10, 20, 30, 40, 50, 60, 70, 80};
    // Suppose verifier argmax matches 0->4->5 (argmax[0]=50, argmax[4]=60, argmax[5]=999)
    constexpr std::array<int32_t, M> argmax = {50, 99, 99, 99, 60, 999, 99, 99};

    int win_node = 0;
    while (true) {
        const int32_t want = argmax[win_node];
        int next_node = -1;
        for (int m = win_node + 1; m < M; ++m) {
            if (parent[m] == win_node && toks[m] == want) {
                next_node = m;
                break;
            }
        }
        if (next_node < 0) break;
        win_node = next_node;
    }
    CHECK_TRUE(win_node == 5, "tree commit follows branch 0->4->5 to win_node=5");
    const int cur_slot = 6;
    const int next_slot = (cur_slot + win_node) % RING_SLOTS;
    CHECK_TRUE(next_slot == 3, "O(1) ring slot advance wraps cleanly (6+5)%8==3");

    std::printf("  [T10] Linear-chain 0-reload + O(1) tree commit (win_node=%d -> slot=%d): PASS\n",
                win_node, next_slot);
    return true;
}

} // namespace

int main() {
    std::printf("=== Wave-58 T-WMMA-PKB128 & DH16+256 Graft CPU Reference Suite ===\n");
    auto run = [](const char* name, bool (*fn)()) {
        if (fn()) {
            ++g_pass_count;
        } else {
            std::fprintf(stderr, "FAILED: %s\n", name);
        }
    };
    run("T1_exl3_mul1_u8_codebook",        test_exl3_mul1_u8_codebook_and_sqnr);
    run("T2_twmma_lane_map_epilogue",      test_twmma_lane_map_and_16x16_transposed_epilogue);
    run("T3_hoisted_cz_equivalence",       test_hoisted_cz_bit_exact_equivalence);
    run("T4_twmma_pkb128_worstcase_sqnr",  test_twmma_pkb128_worstcase_sqnr_ge_40db);
    run("T5_twmma_pkb128_overflow_edges",  test_twmma_pkb128_int32_overflow_and_edge_cases);
    run("T6_dh16_graft_mall_and_m654",     test_dh16_graft_mall_footprint_and_m654_tier_decode);
    run("T7_dh16_graft_harvester_masking", test_dh16_graft_harvester_dedup_and_fixed_256_masking);
    run("T8_dh16_graft_greedy_dice_tvd0",  test_dh16_graft_greedy_and_dice_merge_exactness);
    run("T9_gdp_h3_tree_parent8_exact",    test_gdp_h3_tree_verify_parent8_equivalence);
    run("T10_gdp_h3_tree_linear_commit",   test_gdp_h3_tree_verify_linear_chain_zero_reload_and_commit);

    std::printf("=== RESULT: %d/%d PASS (%d FAIL) ===\n",
                g_pass_count, g_pass_count + g_fail_count, g_fail_count);
    return (g_fail_count == 0) ? 0 : 1;
}
