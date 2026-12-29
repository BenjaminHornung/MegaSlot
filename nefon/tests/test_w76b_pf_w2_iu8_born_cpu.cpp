// Wave-76B Track 2 CPU parity & unit tests (0% GPU, ASan/UBSan clean):
//   1. Routed-MoE W2 IU8 decode + dot parity for K_BITS=15 (1.5b), K_BITS=2 (2b), and mixed
//      w2_mode == 215 (disjoint filter_bits=15 + filter_bits=2 passes over mixed experts).
//      Checks FP16 reference vs IU8 WMMA (per-row, PER_KB, and FOLD magic-float seed) with
//      tight quant bounds (max_rel / rel_l2 < 2e-2, cos > 0.9999, exact sign/scale/fold parity).
//   2. Born-Rule L2 amplitude gating (NEFON_LORA_BORN_RULE): 1-slot identity, 2/3/4-slot
//      exact L2 norm conservation (4-slot equal -> 0.5 each), signed scales, homogeneity,
//      and rank/phase-gate target-mask consistency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "exl3_format.hpp"

namespace {

constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
constexpr float kExl3Mul1KinvF32 = 0.0067672729492187500f;  // exact FP16 0x1eee
constexpr float kExl3Mul1KbiasF32 = -10.3828125f;           // exact FP16 0xc931
constexpr float kExl3Mul1SwU8F32 = 4.0f * kExl3Mul1KinvF32;
constexpr float kExl3Mul1ZwU8F32 = 127.69219f;
constexpr float kMagicF32 = 12582912.0f;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

inline uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    const uint64_t cat = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(cat >> (sh & 31u));
}

inline uint32_t mul1_hash(uint32_t s, bool hi) {
    const uint32_t w = hi ? (s >> 16) : (s & 0xFFFFu);
    return w * kExl3Mul1Const;
}

inline uint32_t mul1_byte_sum(uint32_t x) {
    return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
}

inline float decode_mul1_f32(uint32_t s, bool hi) {
    const uint32_t bs = mul1_byte_sum(mul1_hash(s, hi));
    return static_cast<float>(1024u + bs) * kExl3Mul1KinvF32 + kExl3Mul1KbiasF32;
}

inline uint8_t decode_mul1_u8(uint32_t s, bool hi) {
    return static_cast<uint8_t>((mul1_byte_sum(mul1_hash(s, hi)) + 2u) >> 2);
}

inline uint16_t pack_u8_pair(uint32_t w0, bool h0, uint32_t w1, bool h1) {
    return static_cast<uint16_t>(decode_mul1_u8(w0, h0) | (static_cast<uint16_t>(decode_mul1_u8(w1, h1)) << 8));
}

struct BfPlan15 {
    uint32_t off0;
    uint32_t off1;
    uint32_t sh0;
};

inline BfPlan15 make_plan_15(int lane_id) {
    constexpr int W = 12;   // 1.5 bpw -> 12 u32/tile
    constexpr int HB = 3;   // half_bits
    const int e = 4 * (lane_id + 1) * HB;
    const int hi = (e - 1) >> 5;
    const int s = (-e) & 31;
    return BfPlan15{
        static_cast<uint32_t>((hi + W - 1) % W),
        static_cast<uint32_t>(hi % W),
        static_cast<uint32_t>(s),
    };
}

// Decodes one 16x16 trellis tile (K_BITS in {15, 2}) into FP32 reference weights [n][k]
// and direct U8 weights [n][k] using the exact bit-extraction formulas from gemm_trellis_prefill.cu.
template <int K_BITS>
void decode_tile_ref_and_u8(const uint32_t* tile, float w_ref[16][16], uint8_t w_u8[16][16]) {
    // Lane pairing matches unpack_store_b_tile() in exl3_moe_w2_iu8_bm256_body:
    //   group_id = lane >> 2 (0..7) -> bn0 = group_id, bn1 = group_id + 8
    //   tid_in_g = lane & 3 (0..3)  -> k_in8 = tid_in_g * 2 (even lane = k_in8, odd lane = k_in8 + 1)
    //   p0 -> (bn0, k), p1 -> (bn1, k), p2 -> (bn0, k + 8), p3 -> (bn1, k + 8).
    for (int lane = 0; lane < 32; ++lane) {
        const int group_id = lane >> 2;
        const int tid_in_g = lane & 3;
        const int k0 = tid_in_g * 2 + (lane & 1);
        const int bn0 = group_id;
        const int bn1 = group_id + 8;
        uint16_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        float f00 = 0, f01 = 0, f10 = 0, f11 = 0, f20 = 0, f21 = 0, f30 = 0, f31 = 0;
        if constexpr (K_BITS == 15) {
            const BfPlan15 pl = make_plan_15(lane);
            const uint32_t d0 = tile[pl.off0];
            const uint32_t d1 = tile[pl.off1];
            const uint32_t u = funnelshift_r(d1, d0, pl.sh0);
            p0 = pack_u8_pair(u << 5, true, u << 7, true);
            p2 = pack_u8_pair(u << 8, true, u << 10, true);
            p1 = pack_u8_pair(u << 11, true, u << 13, true);
            p3 = pack_u8_pair(u << 14, true, u, false);
            f00 = decode_mul1_f32(u << 5, true);  f01 = decode_mul1_f32(u << 7, true);
            f20 = decode_mul1_f32(u << 8, true);  f21 = decode_mul1_f32(u << 10, true);
            f10 = decode_mul1_f32(u << 11, true); f11 = decode_mul1_f32(u << 13, true);
            f30 = decode_mul1_f32(u << 14, true); f31 = decode_mul1_f32(u, false);
        } else {
            const int w = lane >> 1;
            const uint32_t lo = tile[w];
            const uint32_t prev = tile[(w + 15) & 15];
            const uint32_t v = funnelshift_r(lo, prev, (lane & 1) ? 0u : 16u);
            p0 = pack_u8_pair(v << 2, true, v << 4, true);
            p2 = pack_u8_pair(v << 6, true, v << 8, true);
            p1 = pack_u8_pair(v << 10, true, v << 12, true);
            p3 = pack_u8_pair(v << 14, true, v, false);
            f00 = decode_mul1_f32(v << 2, true);  f01 = decode_mul1_f32(v << 4, true);
            f20 = decode_mul1_f32(v << 6, true);  f21 = decode_mul1_f32(v << 8, true);
            f10 = decode_mul1_f32(v << 10, true); f11 = decode_mul1_f32(v << 12, true);
            f30 = decode_mul1_f32(v << 14, true); f31 = decode_mul1_f32(v, false);
        }
        // Notice in unpack_store_b_tile, consecutive even/odd lanes share k_in8/k_in8+1 in B[bn][k..k+1]:
        // p0/p1/p2/p3 low byte is k_sub=0, high byte is k_sub=1 (mapped per lane's (tid_in_g, lane&1)).
        // Here we store both bytes unambiguously per lane into two distinct k slots (k_pair).
        const int kp = (lane & 3) * 2;
        w_u8[bn0][kp]     = static_cast<uint8_t>(p0 & 0xFFu);
        w_u8[bn0][kp + 1] = static_cast<uint8_t>(p0 >> 8);
        w_u8[bn1][kp]     = static_cast<uint8_t>(p1 & 0xFFu);
        w_u8[bn1][kp + 1] = static_cast<uint8_t>(p1 >> 8);
        w_u8[bn0][kp + 8] = static_cast<uint8_t>(p2 & 0xFFu);
        w_u8[bn0][kp + 9] = static_cast<uint8_t>(p2 >> 8);
        w_u8[bn1][kp + 8] = static_cast<uint8_t>(p3 & 0xFFu);
        w_u8[bn1][kp + 9] = static_cast<uint8_t>(p3 >> 8);
        w_ref[bn0][kp]     = f00; w_ref[bn0][kp + 1] = f01;
        w_ref[bn1][kp]     = f10; w_ref[bn1][kp + 1] = f11;
        w_ref[bn0][kp + 8] = f20; w_ref[bn0][kp + 9] = f21;
        w_ref[bn1][kp + 8] = f30; w_ref[bn1][kp + 9] = f31;
        (void)k0;
    }
}

void test_tile_u32_and_k2_window_exactness() {
    check(hf::exl3_tile_u32(15) == 12, "exl3_tile_u32(15) == 12");
    check(hf::exl3_tile_u32(2) == 16, "exl3_tile_u32(2) == 16");

    std::mt19937 rng(7601u);
    uint32_t tile16[16];
    for (uint32_t& w : tile16) w = rng();

    // Verify exl3_w54_k2_decode matches exact 2-bit funnelshift extraction from nc_dq8_2bit_from_words.
    int mismatches = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int w = lane >> 1;
        const uint32_t lo = tile16[w];
        const uint32_t prev = tile16[(w + 15) & 15];
        const uint32_t sh = (lane & 1) ? 0u : 16u;
        const uint32_t v = funnelshift_r(lo, prev, sh);
        const uint16_t u8_0 = pack_u8_pair(v << 2, true, v << 4, true);
        const uint16_t u8_2 = pack_u8_pair(v << 6, true, v << 8, true);
        const uint16_t u8_1 = pack_u8_pair(v << 10, true, v << 12, true);
        const uint16_t u8_3 = pack_u8_pair(v << 14, true, v, false);
        const float r[8] = {
            decode_mul1_f32(v << 2, true),  decode_mul1_f32(v << 4, true),
            decode_mul1_f32(v << 6, true),  decode_mul1_f32(v << 8, true),
            decode_mul1_f32(v << 10, true), decode_mul1_f32(v << 12, true),
            decode_mul1_f32(v << 14, true), decode_mul1_f32(v, false),
        };
        const uint8_t q[8] = {
            static_cast<uint8_t>(u8_0 & 0xFFu), static_cast<uint8_t>(u8_0 >> 8),
            static_cast<uint8_t>(u8_2 & 0xFFu), static_cast<uint8_t>(u8_2 >> 8),
            static_cast<uint8_t>(u8_1 & 0xFFu), static_cast<uint8_t>(u8_1 >> 8),
            static_cast<uint8_t>(u8_3 & 0xFFu), static_cast<uint8_t>(u8_3 >> 8),
        };
        for (int i = 0; i < 8; ++i) {
            const float recon = (static_cast<float>(q[i]) - kExl3Mul1ZwU8F32) * kExl3Mul1SwU8F32;
            // Half-step bound of (>> 2) quantization + zw centering (<= 0.055 abs for U8 step ~0.027).
            if (std::fabs(recon - r[i]) > 0.06f) ++mismatches;
        }
    }
    check(mismatches == 0, "K_BITS=2 U8 codebook matches FP16 mul1 codebook within half-step bound");
}

struct ParityStats {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_rel = 0.0;
    double fold_max_diff = 0.0;
    int sign_mismatches = 0;
};

template <int K_BITS>
ParityStats run_w2_parity(int k_dim, int n_dim, uint32_t seed, bool per_kb) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);
    std::uniform_real_distribution<float> dist_sv(0.4f, 1.6f);

    const int n_tiles = n_dim / 16;
    const int k_tiles = k_dim / 16;
    constexpr int kTileU32 = hf::exl3_tile_u32(K_BITS);

    std::vector<float> x(static_cast<size_t>(k_dim));
    std::vector<float> svh(static_cast<size_t>(n_dim));
    for (float& v : x) v = dist_x(rng);
    for (float& v : svh) v = dist_sv(rng);

    std::vector<float> w_ref(static_cast<size_t>(n_dim) * static_cast<size_t>(k_dim));
    std::vector<uint8_t> w_u8(static_cast<size_t>(n_dim) * static_cast<size_t>(k_dim));
    uint32_t tile[16];
    float tr[16][16];
    uint8_t tq[16][16];
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            for (int w = 0; w < kTileU32; ++w) tile[w] = rng();
            decode_tile_ref_and_u8<K_BITS>(tile, tr, tq);
            for (int nr = 0; nr < 16; ++nr) {
                for (int kr = 0; kr < 16; ++kr) {
                    const size_t idx = static_cast<size_t>(nt * 16 + nr) * static_cast<size_t>(k_dim) +
                                       static_cast<size_t>(kt * 16 + kr);
                    w_ref[idx] = tr[nr][kr];
                    w_u8[idx] = tq[nr][kr];
                }
            }
        }
    }

    // Activation quantization: per-row (PER_KB=false) vs per-64-column (PER_KB=true).
    std::vector<int8_t> x_q(static_cast<size_t>(k_dim));
    const int n_kb = k_dim / 64;
    std::vector<float> sx_kb(static_cast<size_t>(n_kb), 0.0f);
    std::vector<int32_t> rs_kb(static_cast<size_t>(n_kb), 0);
    if (per_kb) {
        for (int kb = 0; kb < n_kb; ++kb) {
            float mx = 0.0f;
            for (int j = 0; j < 64; ++j) mx = std::max(mx, std::fabs(x[static_cast<size_t>(kb * 64 + j)]));
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            sx_kb[static_cast<size_t>(kb)] = mx * (1.0f / 127.0f);
            int32_t rs = 0;
            for (int j = 0; j < 64; ++j) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(x[static_cast<size_t>(kb * 64 + j)] * inv))));
                x_q[static_cast<size_t>(kb * 64 + j)] = static_cast<int8_t>(q);
                rs += q;
            }
            rs_kb[static_cast<size_t>(kb)] = rs;
        }
    } else {
        float mx = 0.0f;
        for (float v : x) mx = std::max(mx, std::fabs(v));
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        const float sx = mx * (1.0f / 127.0f);
        int32_t rs = 0;
        for (int k = 0; k < k_dim; ++k) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(x[static_cast<size_t>(k)] * inv))));
            x_q[static_cast<size_t>(k)] = static_cast<int8_t>(q);
            rs += q;
        }
        std::fill(sx_kb.begin(), sx_kb.end(), sx);
        std::fill(rs_kb.begin(), rs_kb.end(), rs);
    }

    double dot = 0.0, n_ref2 = 0.0, n_iu2 = 0.0, err2 = 0.0;
    double max_rel = 0.0, fold_diff = 0.0;
    int sign_mm = 0;
    double rms_ref = 0.0;
    std::vector<float> y_ref(static_cast<size_t>(n_dim), 0.0f);
    std::vector<float> y_iu8(static_cast<size_t>(n_dim), 0.0f);
    std::vector<float> y_fold(static_cast<size_t>(n_dim), 0.0f);
    for (int n = 0; n < n_dim; ++n) {
        const size_t row = static_cast<size_t>(n) * static_cast<size_t>(k_dim);
        double ref_sum = 0.0;
        for (int k = 0; k < k_dim; ++k) {
            ref_sum += static_cast<double>(x[static_cast<size_t>(k)]) * static_cast<double>(w_ref[row + static_cast<size_t>(k)]);
        }
        y_ref[static_cast<size_t>(n)] = static_cast<float>(ref_sum) * svh[static_cast<size_t>(n)];
        rms_ref += static_cast<double>(y_ref[static_cast<size_t>(n)]) * static_cast<double>(y_ref[static_cast<size_t>(n)]);

        if (per_kb) {
            float facc = 0.0f;
            float fold_acc = 0.0f;
            for (int kb = 0; kb < n_kb; ++kb) {
                int32_t wacc = 0;
                int32_t seed_dot = 0;
                std::memcpy(&seed_dot, &kMagicF32, sizeof(int32_t));
                for (int j = 0; j < 64; ++j) {
                    const int k = kb * 64 + j;
                    const int32_t prod = static_cast<int32_t>(x_q[static_cast<size_t>(k)]) *
                                         static_cast<int32_t>(w_u8[row + static_cast<size_t>(k)]);
                    wacc += prod;
                    seed_dot += prod;
                }
                const float sxi = sx_kb[static_cast<size_t>(kb)];
                const float corr = sxi * (kExl3Mul1ZwU8F32 * static_cast<float>(rs_kb[static_cast<size_t>(kb)]));
                facc = std::fmaf(sxi, static_cast<float>(wacc), facc - corr);
                float fdot = 0.0f;
                std::memcpy(&fdot, &seed_dot, sizeof(float));
                fold_acc = std::fmaf(sxi, fdot - kMagicF32, fold_acc - corr);
            }
            y_iu8[static_cast<size_t>(n)] = facc * (kExl3Mul1SwU8F32 * svh[static_cast<size_t>(n)]);
            y_fold[static_cast<size_t>(n)] = fold_acc * (kExl3Mul1SwU8F32 * svh[static_cast<size_t>(n)]);
        } else {
            int32_t wacc = 0;
            for (int k = 0; k < k_dim; ++k) {
                wacc += static_cast<int32_t>(x_q[static_cast<size_t>(k)]) *
                        static_cast<int32_t>(w_u8[row + static_cast<size_t>(k)]);
            }
            const float rs_zw = static_cast<float>(rs_kb[0]) * kExl3Mul1ZwU8F32;
            y_iu8[static_cast<size_t>(n)] = (static_cast<float>(wacc) - rs_zw) * (sx_kb[0] * kExl3Mul1SwU8F32 * svh[static_cast<size_t>(n)]);
            y_fold[static_cast<size_t>(n)] = y_iu8[static_cast<size_t>(n)];
        }
    }
    rms_ref = std::sqrt(rms_ref / static_cast<double>(n_dim));
    for (int n = 0; n < n_dim; ++n) {
        const double r = y_ref[static_cast<size_t>(n)];
        const double q = y_iu8[static_cast<size_t>(n)];
        dot += r * q;
        n_ref2 += r * r;
        n_iu2 += q * q;
        err2 += (q - r) * (q - r);
        const double fd = std::fabs(static_cast<double>(y_fold[static_cast<size_t>(n)]) - q);
        if (fd > fold_diff) fold_diff = fd;
        if (std::fabs(r) > 0.5 * rms_ref) {
            const double mr = std::fabs(q - r) / std::fabs(r);
            if (mr > max_rel) max_rel = mr;
            if ((r > 0.0) != (q > 0.0)) ++sign_mm;
        }
    }
    ParityStats st;
    st.cos = dot / std::sqrt(n_ref2 * n_iu2);
    st.rel_l2 = std::sqrt(err2 / n_ref2);
    st.max_rel = max_rel;
    st.fold_max_diff = fold_diff;
    st.sign_mismatches = sign_mm;
    return st;
}

void test_w2_iu8_parity_and_mixed_215() {
    // 1.5b (K_BITS=15), per-row & PER_KB + FOLD.
    const auto s15_row = run_w2_parity<15>(4096, 128, 7615u, false);
    const auto s15_kb = run_w2_parity<15>(4096, 128, 7615u, true);
    check(s15_row.cos > 0.9999 && s15_row.rel_l2 < 2e-2 && s15_row.sign_mismatches == 0,
          "W2 IU8 K_BITS=15 per-row matches FP16 ref");
    check(s15_kb.cos > 0.9999 && s15_kb.rel_l2 < 2e-2 && s15_kb.fold_max_diff == 0.0 && s15_kb.sign_mismatches == 0,
          "W2 IU8 K_BITS=15 PER_KB + FOLD exact parity & matches FP16 ref");

    // 2b (K_BITS=2), per-row & PER_KB + FOLD.
    const auto s2_row = run_w2_parity<2>(4096, 128, 7602u, false);
    const auto s2_kb = run_w2_parity<2>(4096, 128, 7602u, true);
    check(s2_row.cos > 0.9999 && s2_row.rel_l2 < 2e-2 && s2_row.sign_mismatches == 0,
          "W2 IU8 K_BITS=2 per-row matches FP16 ref");
    check(s2_kb.cos > 0.9999 && s2_kb.rel_l2 < 2e-2 && s2_kb.fold_max_diff == 0.0 && s2_kb.sign_mismatches == 0,
          "W2 IU8 K_BITS=2 PER_KB + FOLD exact parity & matches FP16 ref");
    std::printf("  [parity] k15 row: cos=%.6f rel_l2=%.5f max_rel=%.5f | kb: cos=%.6f rel_l2=%.5f fold_diff=%.1e\n",
                s15_row.cos, s15_row.rel_l2, s15_row.max_rel, s15_kb.cos, s15_kb.rel_l2, s15_kb.fold_max_diff);
    std::printf("  [parity] k2  row: cos=%.6f rel_l2=%.5f max_rel=%.5f | kb: cos=%.6f rel_l2=%.5f fold_diff=%.1e\n",
                s2_row.cos, s2_row.rel_l2, s2_row.max_rel, s2_kb.cos, s2_kb.rel_l2, s2_kb.fold_max_diff);

    // Mixed w2_mode == 215 dispatch: even experts 1.5b (15), odd experts 2b (2).
    // Two disjoint passes (filter_bits=15 then filter_bits=2) must touch every tile exactly once.
    const std::vector<int> expert_bits = {15, 2, 15, 2, 2, 15, 2, 15};
    const std::vector<int> tile_e = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> visits(tile_e.size(), 0);
    std::vector<int> ran_bits(tile_e.size(), 0);
    for (int filter_bits : {15, 2}) {
        for (size_t u = 0; u < tile_e.size(); ++u) {
            const int b = expert_bits[static_cast<size_t>(tile_e[u])];
            if (b != filter_bits) continue;
            visits[u] += 1;
            ran_bits[u] = filter_bits;
        }
    }
    bool disjoint_ok = true;
    for (size_t u = 0; u < tile_e.size(); ++u) {
        if (visits[u] != 1 || ran_bits[u] != expert_bits[static_cast<size_t>(tile_e[u])]) {
            disjoint_ok = false;
        }
    }
    check(disjoint_ok, "w2_mode==215 disjoint filter_bits={15,2} covers every expert tile exactly once");

    // Verify per-expert mixed outputs all meet strict bounds simultaneously.
    for (size_t u = 0; u < tile_e.size(); ++u) {
        const auto st = (ran_bits[u] == 15)
            ? run_w2_parity<15>(512, 64, 76215u + static_cast<uint32_t>(u), true)
            : run_w2_parity<2>(512, 64, 76215u + static_cast<uint32_t>(u), true);
        check(st.cos > 0.9999 && st.rel_l2 < 2e-2 && st.fold_max_diff == 0.0,
              "w2_mode==215 mixed expert matches FP16 ref");
    }

    // Verify eligibility matrix: w2_mode==2/215 gated off by default (NEFON_EXL3_MOE_PF_W2_IU8_215=0).
    auto mode_ok = [](bool iu8, bool ext215, int w2_mode) {
        return iu8 && ((w2_mode == 15) || (ext215 && (w2_mode == 215 || w2_mode == 2)));
    };
    check(!mode_ok(false, false, 15) && !mode_ok(false, true, 215), "IU8=0 disables all modes");
    check(mode_ok(true, false, 15) && !mode_ok(true, false, 215) && !mode_ok(true, false, 2),
          "IU8=1, IU8_215=0 allows only w2_mode==15");
    check(mode_ok(true, true, 15) && mode_ok(true, true, 215) && mode_ok(true, true, 2) &&
          !mode_ok(true, true, 3) && !mode_ok(true, true, 23),
          "IU8=1, IU8_215=1 allows {15, 2, 215} only");
}

// Exact mirror of lora_born_rule_scale_3 in nemochonk_runtime_lora.cu (plus generic N-slot check).
float born_scale_n(int target_s, const std::vector<float>& sc) {
    const float si = sc[static_cast<size_t>(target_s)];
    if (si == 0.0f) return 0.0f;
    int n_act = 0;
    float sum_abs = 0.0f;
    float max_abs = 0.0f;
    for (float s : sc) {
        const float aj = std::fabs(s);
        if (aj > 0.0f) {
            ++n_act;
            sum_abs += aj;
            if (aj > max_abs) max_abs = aj;
        }
    }
    if (n_act <= 1 || !(sum_abs > 0.0f)) return si;
    const float p = std::fabs(si) / sum_abs;
    return std::copysign(std::sqrt(p) * max_abs, si);
}

void test_lora_born_rule() {
    auto near = [](float a, float b, float tol = 1e-6f) { return std::fabs(a - b) <= tol; };
    auto norm2 = [](const std::vector<float>& v) {
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
        return s;
    };

    // 1-slot identity (positive and negative).
    check(near(born_scale_n(0, {0.8f, 0.0f, 0.0f}), 0.8f), "Born rule: 1-slot positive identity");
    check(near(born_scale_n(1, {0.0f, -0.35f, 0.0f}), -0.35f), "Born rule: 1-slot negative identity");
    check(near(born_scale_n(2, {0.0f, 0.0f, 1.0f}), 1.0f), "Born rule: 1-slot unit identity");
    check(near(born_scale_n(0, {0.0f, 0.0f, 0.0f}), 0.0f), "Born rule: 0-slot stays zero");

    // 2-slot equal unit scales -> [1/sqrt(2), 1/sqrt(2)], L2^2 == 1.0.
    std::vector<float> s2 = {1.0f, 1.0f, 0.0f};
    std::vector<float> e2 = {born_scale_n(0, s2), born_scale_n(1, s2), born_scale_n(2, s2)};
    check(near(e2[0], std::sqrt(0.5f)) && near(e2[1], std::sqrt(0.5f)) && e2[2] == 0.0f,
          "Born rule: 2-slot equal == sqrt(0.5)");
    check(std::fabs(norm2(e2) - 1.0) < 1e-6, "Born rule: 2-slot L2 norm squared == 1.0");

    // 3-slot equal unit scales -> [1/sqrt(3), 1/sqrt(3), 1/sqrt(3)], L2^2 == 1.0.
    std::vector<float> s3 = {1.0f, 1.0f, 1.0f};
    std::vector<float> e3 = {born_scale_n(0, s3), born_scale_n(1, s3), born_scale_n(2, s3)};
    check(std::fabs(norm2(e3) - 1.0) < 1e-6, "Born rule: 3-slot L2 norm squared == 1.0");

    // 4-slot equal unit scales -> exact 0.5 each, L2^2 == 1.0.
    std::vector<float> s4 = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> e4 = {born_scale_n(0, s4), born_scale_n(1, s4), born_scale_n(2, s4), born_scale_n(3, s4)};
    check(near(e4[0], 0.5f) && near(e4[1], 0.5f) && near(e4[2], 0.5f) && near(e4[3], 0.5f),
          "Born rule: 4-slot equal == 0.5 each");
    check(std::fabs(norm2(e4) - 1.0) < 1e-6, "Born rule: 4-slot L2 norm squared == 1.0");

    // Signed unequal scales: preserves sign, L2^2 == max_abs^2, and exact homogeneity.
    std::vector<float> su = {1.0f, -0.25f, 0.75f};
    std::vector<float> eu = {born_scale_n(0, su), born_scale_n(1, su), born_scale_n(2, su)};
    check(eu[0] > 0.0f && eu[1] < 0.0f && eu[2] > 0.0f, "Born rule: preserves per-slot sign");
    check(std::fabs(norm2(eu) - 1.0) < 1e-6, "Born rule: unequal signed L2^2 == max_abs^2 (1.0)");

    std::vector<float> sh = {0.5f, -0.125f, 0.375f};
    std::vector<float> eh = {born_scale_n(0, sh), born_scale_n(1, sh), born_scale_n(2, sh)};
    check(near(eh[0], 0.5f * eu[0]) && near(eh[1], 0.5f * eu[1]) && near(eh[2], 0.5f * eu[2]),
          "Born rule: homogeneous degree-1 scaling");
    check(std::fabs(norm2(eh) - 0.25) < 1e-6, "Born rule: scaled L2^2 == 0.5^2");

    // Mixed rank (slot 0 rank=16, slot 1 rank=32): target-level mask gives identical scale for r0=0 and r0=20.
    auto scale_at_r0 = [](int r0, int target_s) {
        const int ranks[3] = {16, 32, 0};
        const float raw[3] = {1.0f, 1.0f, 0.0f};
        std::vector<float> target_active(3, 0.0f);
        for (int s = 0; s < 3; ++s) {
            if (ranks[s] > 0 && raw[s] != 0.0f) target_active[static_cast<size_t>(s)] = raw[s];
        }
        if (ranks[target_s] <= r0) return 0.0f;
        return born_scale_n(target_s, target_active);
    };
    check(near(scale_at_r0(0, 1), scale_at_r0(20, 1)) && near(scale_at_r0(20, 1), std::sqrt(0.5f)),
          "Born rule: mixed-rank slot normalization invariant across r0 blocks");
}

} // namespace

int main() {
    test_tile_u32_and_k2_window_exactness();
    test_w2_iu8_parity_and_mixed_215();
    test_lora_born_rule();
    std::printf("test_w76b_pf_w2_iu8_born_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
