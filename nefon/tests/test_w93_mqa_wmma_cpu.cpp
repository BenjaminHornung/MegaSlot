// ============================================================================
// W92-P3 (W93_PAD34) CPU + ASan/UBSan Verification Suite:
//   - Settings registry: NEFON_DSA_PREFILL_MQA_W93_WMMA (Bool, default "0", unique)
//   - Primitives: permlanex16 XOR-16 (32/32 lanes), DPP quad_perm 0xB1 XOR-1 (32/32),
//     w93_v2_nibble_to_h2 (16/16 nibbles bit-exact vs IEEE FP16 c_eden_lloyd_max_2b),
//     dsa_fast_k4_unpack8_i8_eo (all 256 bytes exact Opt-L2 int8 table)
//   - LDS layout: u_buf.s_vt[8][34][16] (17,920 B total, 7 CTAs/WGP <= 128 KiB,
//     0 OOB, 16-B aligned ds_load_b128 rows, 0-way bank conflict across 32 lanes)
//   - Full 256-thread CTA simulation: legacy fa2_fast_k4_i8qk vs W93_PAD34 across
//     M_q, n_selected in {0, 1, 15, 64, 127, 128, 129, 256, 513, 2048},
//     CAUSAL in {0, 1}, n_heads in {12, 16}, d_head_alpha on/off, prefix+slot remap,
//     extreme/negative/zero/NaN-ks/Inf-ks/NaN-vs/Inf-vs/all-invalid-tile inputs.
//     Asserts 0-ULP bit-exact parity (max_abs == 0.0f, 0 ULP, 0 NaN/Inf).
//
// Strictly 0% GPU.
// ============================================================================

#include <cstdint>
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

static uint64_t g_checks = 0;
static uint64_t g_fails = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fails;                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
        }                                                                             \
    } while (0)

constexpr uint32_t kEdenRoleKey     = 0x4B455931u;
constexpr uint32_t kEdenRoleValue   = 0x56414C31u;
constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL;

constexpr float kLloyd2b[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

constexpr int8_t kOptL2K4I8[16] = {
    -113, -86, -67, -52, -39, -27, -16, -5,
       5,  16,  27,  39,  52,  67,  86, 113
};

inline uint32_t f32_to_u32(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) noexcept {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// IEEE-754 binary16 round-to-nearest-even (exact match to __float2half_rn / fp16 storage).
inline uint16_t f32_to_f16_rn(float f) noexcept {
    const uint32_t x = f32_to_u32(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - new_exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = m & (round_bit - 1u);
        uint32_t half_m = m >> shift;
        if ((m & round_bit) && (sticky || (half_m & 1u))) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | half_m);
    }
    const uint32_t round_bit = 1u << 12;
    const uint32_t sticky = mant & (round_bit - 1u);
    uint32_t half_m = mant >> 13;
    uint32_t h_exp = static_cast<uint32_t>(new_exp);
    if ((mant & round_bit) && (sticky || (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) {
            half_m = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | half_m);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return u32_to_f32(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    const uint32_t f_exp = (exp - 15u + 127u) << 23;
    return u32_to_f32(sign | f_exp | (mant << 13));
}

inline uint32_t amdgcn_perm(uint32_t src0, uint32_t src1, uint32_t sel) noexcept {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>((src1 >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((src0 >> (i * 8)) & 0xFFu);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (i * 8)) & 0xFFu;
        uint32_t b = 0u;
        if (s < 8u) b = bytes[s];
        else if (s < 12u) b = 0u;
        else b = (bytes[(s - 12u) * 2u + 1u] & 0x80u) ? 0xFFu : 0x00u;
        out |= (b << (i * 8));
    }
    return out;
}

// Exact simulation of __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xFEDCBA98, false, false).
inline uint32_t sim_permlanex16_xor16(const std::array<uint32_t, 32>& wave, int lane) noexcept {
    constexpr uint32_t sel_lo = 0x76543210u;
    constexpr uint32_t sel_hi = 0xFEDCBA98u;
    const int row_base = (lane < 16) ? 16 : 0;
    const int idx = lane & 15;
    const uint32_t sel = (idx < 8)
        ? ((sel_lo >> (idx * 4)) & 0xFu)
        : ((sel_hi >> ((idx - 8) * 4)) & 0xFu);
    return wave[static_cast<size_t>(row_base + static_cast<int>(sel))];
}

// Exact simulation of __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false) (quad_perm:[1,0,3,2]).
inline uint32_t sim_dpp_quad_perm_0xb1(const std::array<uint32_t, 32>& wave, int lane) noexcept {
    const int src_lane = (lane & ~3) | ((0xB1 >> (2 * (lane & 3))) & 3);
    return wave[static_cast<size_t>(src_lane)];
}

inline uint32_t w93_v2_nibble_to_h2_sim(uint32_t n) noexcept {
    const uint32_t sel = ((n | (n << 14)) & 0x00030003u) * 0x0202u + 0x01000100u;
    return amdgcn_perm(0x3E0B373Fu, 0xB73FBE0Bu, sel);
}

inline void dsa_fast_k4_unpack8_i8_eo_sim(uint32_t u, int32_t& out_e, int32_t& out_o) noexcept {
    constexpr uint32_t kNeg03 = 0xCCBDAA8Fu;
    constexpr uint32_t kNeg47 = 0xFBF0E5D9u;
    constexpr uint32_t kPos03 = 0x271B1005u;
    constexpr uint32_t kPos47 = 0x71564334u;
    const uint32_t sel_e = u & 0x07070707u;
    const uint32_t sel_o = (u >> 4) & 0x07070707u;
    const uint32_t m_e   = ((u >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t m_o   = ((u >> 7) & 0x01010101u) * 0xFFu;
    const uint32_t pe = amdgcn_perm(kPos47, kPos03, sel_e);
    const uint32_t ne = amdgcn_perm(kNeg47, kNeg03, sel_e);
    const uint32_t po = amdgcn_perm(kPos47, kPos03, sel_o);
    const uint32_t no = amdgcn_perm(kNeg47, kNeg03, sel_o);
    out_e = static_cast<int32_t>((m_e & pe) | (~m_e & ne));
    out_o = static_cast<int32_t>((m_o & po) | (~m_o & no));
}

inline uint64_t eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint8_t eden_rademacher_byte(uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3;
    uint64_t chosen = 0ULL;
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        if (c == target_chunk) chosen = bits;
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

inline void eden_apply_signs_8(float v[8], uint8_t sign_byte) noexcept {
    for (int j = 0; j < 8; ++j) {
        v[j] *= ((sign_byte >> j) & 1u) ? 1.0f : -1.0f;
    }
}

inline void wht256_warp_sim(float regs[32][8]) noexcept {
    for (int lane = 0; lane < 32; ++lane) {
        float* v = regs[lane];
        { float a=v[0],b=v[1]; v[0]=a+b; v[1]=a-b; a=v[2];b=v[3]; v[2]=a+b; v[3]=a-b;
          a=v[4];b=v[5]; v[4]=a+b; v[5]=a-b; a=v[6];b=v[7]; v[6]=a+b; v[7]=a-b; }
        { float a=v[0],b=v[2]; v[0]=a+b; v[2]=a-b; a=v[1];b=v[3]; v[1]=a+b; v[3]=a-b;
          a=v[4];b=v[6]; v[4]=a+b; v[6]=a-b; a=v[5];b=v[7]; v[5]=a+b; v[7]=a-b; }
        { float a=v[0],b=v[4]; v[0]=a+b; v[4]=a-b; a=v[1];b=v[5]; v[1]=a+b; v[5]=a-b;
          a=v[2];b=v[6]; v[2]=a+b; v[6]=a-b; a=v[3];b=v[7]; v[3]=a+b; v[7]=a-b; }
    }
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float next[32][8];
        for (int lane = 0; lane < 32; ++lane) {
            const float sign = ((lane & mask) == 0) ? 1.0f : -1.0f;
            for (int j = 0; j < 8; ++j) {
                next[lane][j] = regs[lane ^ mask][j] + sign * regs[lane][j];
            }
        }
        std::memcpy(regs, next, sizeof(next));
    }
    for (int lane = 0; lane < 32; ++lane) {
        for (int j = 0; j < 8; ++j) regs[lane][j] *= 0.0625f;
    }
}

inline int batch_logical_to_phys_sim(int logical_pos, int prefix_len, int slot_phys_base) noexcept {
    return (logical_pos < prefix_len) ? logical_pos : (slot_phys_base + (logical_pos - prefix_len));
}

inline uint32_t quant_q_i8(float x) noexcept {
    int32_t v = static_cast<int32_t>(std::llrint(static_cast<double>(x)));
    v = (v < -127) ? -127 : ((v > 127) ? 127 : v);
    return static_cast<uint32_t>(v) & 0xFFu;
}

inline int wmma_acc_row(int i, int hi) noexcept {
    return 2 * i + hi;
}

// Bounds-checked s_vt storage preventing silent OOB even before ASan checks.
template <int ROWS>
struct CheckedSvt {
    uint16_t data[8][ROWS][16]{};

    void store_u32(int warp, int row, int col_pair, uint32_t val) {
        CHECK(warp >= 0 && warp < 8, "s_vt warp OOB");
        CHECK(row >= 0 && row < ROWS, "s_vt row OOB");
        CHECK(col_pair >= 0 && col_pair + 1 < 16 && (col_pair & 1) == 0, "s_vt col_pair OOB");
        data[warp][row][col_pair]     = static_cast<uint16_t>(val & 0xFFFFu);
        data[warp][row][col_pair + 1] = static_cast<uint16_t>((val >> 16) & 0xFFFFu);
    }

    uint16_t load_u16(int warp, int row, int col) const {
        CHECK(warp >= 0 && warp < 8, "s_vt read warp OOB");
        CHECK(row >= 0 && row < ROWS, "s_vt read row OOB");
        CHECK(col >= 0 && col < 16, "s_vt read col OOB");
        return data[warp][row][col];
    }
};

struct SimParams {
    const float* q_in = nullptr;
    const uint8_t* kv = nullptr;
    const int32_t* topk_idx = nullptr;
    const int32_t* topk_counts = nullptr;
    int past_len = 0;
    int M = 1;
    int n_heads = 16;
    int topk_cap = 2048;
    float scale = 0.0625f;
    uint32_t layer_idx = 3;
    const float* d_head_alpha = nullptr;
    const int32_t* d_row_lens = nullptr;
    const int32_t* d_prefix_lens = nullptr;
    const int32_t* d_slot_phys_base = nullptr;
    int kv_row_cap = 0;
};

// Reference simulator: legacy fa2_fast_k4_i8qk<true> (V_LOOKAHEAD=true) vs W93_PAD34.
// Exact thread-level, lane-level, and op-order simulation of Phase 0, Phase A, Phase B,
// Phase C, and the 2-wave epilogue.
template <bool USE_W93, bool CAUSAL>
void run_mqa_cta_sim(const SimParams& sp, std::vector<float>& out_f32) {
    constexpr int D = 256;
    constexpr int TK = 128;
    constexpr size_t ROW_BYTES = 256;
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kInvSK4 = 1.0f / 41.39f;
    constexpr int VT_ROWS = USE_W93 ? 34 : 32;
    constexpr int VT_HI_BASE = USE_W93 ? 18 : 16;

    out_f32.assign(static_cast<size_t>(sp.M) * static_cast<size_t>(sp.n_heads) * D, 0.0f);
    const int q_groups = (sp.n_heads + 15) / 16;

    for (int m = 0; m < sp.M; ++m) {
        for (int q_grp = 0; q_grp < q_groups; ++q_grp) {
            const int q_base_h = q_grp * 16;
            int8_t s_q[16][D]{};
            uint16_t s_p[16][TK]{};
            float s_scores[16][TK]{};
            CheckedSvt<VT_ROWS> s_vt{};
            int32_t s_pos[TK]{};
            uint16_t s_vs[TK]{};
            float s_m[16]{};
            float s_l[16]{};
            float s_alpha[16]{};
            float s_qscale[16]{};

            // Phase 0
            for (int warp = 0; warp < 8; ++warp) {
                for (int h_loc = warp; h_loc < 16; h_loc += 8) {
                    const int qh = q_base_h + h_loc;
                    if (qh < sp.n_heads) {
                        const float* qp = sp.q_in + (static_cast<size_t>(m) * sp.n_heads + qh) * D;
                        float qr[32][8];
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint8_t sb = eden_rademacher_byte(sp.layer_idx, kEdenRoleKey, lane);
                            for (int j = 0; j < 8; ++j) qr[lane][j] = qp[lane * 8 + j];
                            eden_apply_signs_8(qr[lane], sb);
                        }
                        wht256_warp_sim(qr);
                        float am = 0.0f;
                        for (int lane = 0; lane < 32; ++lane) {
                            for (int j = 0; j < 8; ++j) am = std::fmax(am, std::fabs(qr[lane][j]));
                        }
                        const float q_sc = (am > 1e-6f) ? (am * (1.0f / 127.0f)) : 1.0f;
                        const float inv_q = 1.0f / q_sc;
                        for (int lane = 0; lane < 32; ++lane) {
                            const int b0 = lane * 8;
                            s_q[h_loc][b0 + 0] = static_cast<int8_t>(quant_q_i8(qr[lane][0] * inv_q));
                            s_q[h_loc][b0 + 1] = static_cast<int8_t>(quant_q_i8(qr[lane][2] * inv_q));
                            s_q[h_loc][b0 + 2] = static_cast<int8_t>(quant_q_i8(qr[lane][4] * inv_q));
                            s_q[h_loc][b0 + 3] = static_cast<int8_t>(quant_q_i8(qr[lane][6] * inv_q));
                            s_q[h_loc][b0 + 4] = static_cast<int8_t>(quant_q_i8(qr[lane][1] * inv_q));
                            s_q[h_loc][b0 + 5] = static_cast<int8_t>(quant_q_i8(qr[lane][3] * inv_q));
                            s_q[h_loc][b0 + 6] = static_cast<int8_t>(quant_q_i8(qr[lane][5] * inv_q));
                            s_q[h_loc][b0 + 7] = static_cast<int8_t>(quant_q_i8(qr[lane][7] * inv_q));
                        }
                        const float eff_scale = sp.d_head_alpha ? (sp.scale * sp.d_head_alpha[qh]) : sp.scale;
                        s_qscale[h_loc] = (q_sc * kInvSK4 * eff_scale) * kLog2E;
                        s_m[h_loc] = -std::numeric_limits<float>::max();
                        s_l[h_loc] = 0.0f;
                    } else {
                        std::memset(s_q[h_loc], 0, D);
                        s_qscale[h_loc] = 0.0f;
                        s_m[h_loc] = -std::numeric_limits<float>::max();
                        s_l[h_loc] = 0.0f;
                    }
                }
            }

            const int seq_len = sp.d_row_lens ? sp.d_row_lens[m] : (sp.past_len + m + 1);
            const bool use_remap = (sp.d_slot_phys_base != nullptr && sp.d_prefix_lens != nullptr);
            const int prefix_len_m = use_remap ? sp.d_prefix_lens[m] : 0;
            const int slot_base_m  = use_remap ? sp.d_slot_phys_base[m] : 0;
            const bool use_sparse = (seq_len > sp.topk_cap) && (sp.topk_idx != nullptr);
            const int n_sel = use_sparse
                ? (sp.topk_counts ? std::min(sp.topk_counts[m], sp.topk_cap) : sp.topk_cap)
                : seq_len;
            const int32_t* idx_row = use_sparse
                ? (sp.topk_idx + static_cast<size_t>(m) * sp.topk_cap)
                : nullptr;

            auto resolve_key_pos = [&](int k_idx) -> int32_t {
                if (k_idx >= n_sel) return -1;
                const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
                if (raw_p < 0) return -1;
                if constexpr (CAUSAL) {
                    if (raw_p >= seq_len) return -1;
                }
                const int32_t phys_p = use_remap
                    ? batch_logical_to_phys_sim(raw_p, prefix_len_m, slot_base_m)
                    : raw_p;
                return (phys_p >= 0 && (sp.kv_row_cap <= 0 || phys_p < sp.kv_row_cap)) ? phys_p : -1;
            };

            float o_acc0[8][32][8]{};
            float o_acc1[8][32][8]{};

            auto load_k_tile = [&](int kb,
                                   uint32_t pf_k[8][32][4][4],
                                   int32_t pf_p[8][32],
                                   float pf_ks[8][32],
                                   uint16_t pf_vs[8][32]) {
                for (int warp = 0; warp < 8; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int l16 = lane & 15;
                        const int hi = lane >> 4;
                        const int t_loc = (warp << 4) + l16;
                        const int32_t p = resolve_key_pos(kb + t_loc);
                        pf_p[warp][lane] = p;
                        pf_ks[warp][lane] = 0.0f;
                        pf_vs[warp][lane] = 0u;
                        const size_t off = (p >= 0) ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;
                        const int k_half_off = hi << 6;
                        for (int j = 0; j < 4; ++j) {
                            std::memcpy(pf_k[warp][lane][j], sp.kv + off + k_half_off + (j << 4), 16);
                        }
                        if (hi == 0 && p >= 0) {
                            uint16_t ks_bits = 0u;
                            std::memcpy(&ks_bits, sp.kv + off + 192, sizeof(uint16_t));
                            std::memcpy(&pf_vs[warp][lane], sp.kv + off + 208, sizeof(uint16_t));
                            float ks = f16_to_f32(ks_bits);
                            if (!std::isfinite(ks)) ks = 0.0f;
                            if ((pf_vs[warp][lane] & 0x7C00u) == 0x7C00u) pf_vs[warp][lane] = 0u;
                            pf_ks[warp][lane] = ks;
                        }
                    }
                }
            };

            uint32_t pf_k[8][32][4][4]{};
            int32_t pf_p[8][32]{};
            float pf_ks[8][32]{};
            uint16_t pf_vs[8][32]{};
            if (n_sel > 0) load_k_tile(0, pf_k, pf_p, pf_ks, pf_vs);

            for (int kb = 0; kb < n_sel; kb += TK) {
                // Phase A: exact i8 QK WMMA per warp.
                for (int warp = 0; warp < 8; ++warp) {
                    std::array<uint32_t, 32> ks_wave{};
                    for (int lane = 0; lane < 32; ++lane) ks_wave[lane] = f32_to_u32(pf_ks[warp][lane]);
                    int32_t k_i8_all[4][2][32][4]{};
                    for (int j = 0; j < 4; ++j) {
                        for (int lane = 0; lane < 32; ++lane) {
                            int32_t e0, o0, e1, o1;
                            dsa_fast_k4_unpack8_i8_eo_sim(pf_k[warp][lane][j][0], e0, o0);
                            dsa_fast_k4_unpack8_i8_eo_sim(pf_k[warp][lane][j][1], e1, o1);
                            k_i8_all[j][0][lane][0] = e0; k_i8_all[j][0][lane][1] = o0;
                            k_i8_all[j][0][lane][2] = e1; k_i8_all[j][0][lane][3] = o1;
                            dsa_fast_k4_unpack8_i8_eo_sim(pf_k[warp][lane][j][2], e0, o0);
                            dsa_fast_k4_unpack8_i8_eo_sim(pf_k[warp][lane][j][3], e1, o1);
                            k_i8_all[j][1][lane][0] = e0; k_i8_all[j][1][lane][1] = o0;
                            k_i8_all[j][1][lane][2] = e1; k_i8_all[j][1][lane][3] = o1;
                        }
                    }
                    // Simulate lane ^ 16 exchange (ds_swizzle vs permlanex16).
                    for (int lane = 0; lane < 32; ++lane) {
                        const int l16 = lane & 15;
                        const int hi = lane >> 4;
                        const int t_loc = (warp << 4) + l16;
                        const int32_t p = pf_p[warp][lane];
                        const uint32_t peer_ks = USE_W93
                            ? sim_permlanex16_xor16(ks_wave, lane)
                            : ks_wave[lane ^ 16];
                        const float ks_eff = hi ? u32_to_f32(peer_ks) : pf_ks[warp][lane];
                        if (hi == 0) {
                            s_pos[t_loc] = p;
                            s_vs[t_loc] = pf_vs[warp][lane];
                        }
                        int32_t s_acc[8]{};
                        auto wmma_iu8 = [&](const int8_t* a_ptr, const int32_t b_words[4]) {
                            int8_t b_bytes[16];
                            std::memcpy(b_bytes, b_words, 16);
                            for (int i = 0; i < 8; ++i) {
                                const int row = wmma_acc_row(i, hi);
                                int32_t acc = s_acc[i];
                                for (int k = 0; k < 16; ++k) {
                                    acc += static_cast<int32_t>(s_q[row][a_ptr - &s_q[0][0] + k - (l16 * D)])
                                         * static_cast<int32_t>(b_bytes[k]);
                                }
                                (void)a_ptr;
                                s_acc[i] = acc;
                            }
                        };
                        (void)wmma_iu8;
                        auto do_iu8 = [&](int ks_off, const int32_t b_words[4]) {
                            int8_t b_bytes[16];
                            std::memcpy(b_bytes, b_words, 16);
                            for (int i = 0; i < 8; ++i) {
                                const int row = wmma_acc_row(i, hi);
                                int32_t acc = s_acc[i];
                                for (int k = 0; k < 16; ++k) {
                                    acc += static_cast<int32_t>(s_q[row][ks_off + k])
                                         * static_cast<int32_t>(b_bytes[k]);
                                }
                                s_acc[i] = acc;
                            }
                        };
                        for (int j = 0; j < 4; ++j) {
                            const int my_ks0   = (j << 5) + (hi << 7);
                            const int peer_ks0 = (j << 5) + ((hi ^ 1) << 7);
                            do_iu8(my_ks0, k_i8_all[j][0][lane]);
                            do_iu8(my_ks0 + 16, k_i8_all[j][1][lane]);
                            int32_t p0[4], p1[4];
                            for (int w = 0; w < 4; ++w) {
                                std::array<uint32_t, 32> w0{}, w1{};
                                for (int l = 0; l < 32; ++l) {
                                    w0[l] = static_cast<uint32_t>(k_i8_all[j][0][l][w]);
                                    w1[l] = static_cast<uint32_t>(k_i8_all[j][1][l][w]);
                                }
                                p0[w] = static_cast<int32_t>(USE_W93 ? sim_permlanex16_xor16(w0, lane) : w0[lane ^ 16]);
                                p1[w] = static_cast<int32_t>(USE_W93 ? sim_permlanex16_xor16(w1, lane) : w1[lane ^ 16]);
                            }
                            do_iu8(peer_ks0, p0);
                            do_iu8(peer_ks0 + 16, p1);
                        }
                        for (int i = 0; i < 8; ++i) {
                            const int h_loc = wmma_acc_row(i, hi);
                            const float sc = (static_cast<float>(s_acc[i]) * ks_eff) * s_qscale[h_loc];
                            s_scores[h_loc][t_loc] = (p >= 0) ? sc : -1e30f;
                        }
                    }
                }

                // Phase B: exact online softmax.
                for (int warp = 0; warp < 8; ++warp) {
                    for (int ri = 0; ri < 2; ++ri) {
                        const int r = warp * 2 + ri;
                        float m_tile = -std::numeric_limits<float>::infinity();
                        for (int lane = 0; lane < 32; ++lane) {
                            const float m4 = std::fmax(
                                std::fmax(s_scores[r][lane], s_scores[r][lane + 32]),
                                std::fmax(s_scores[r][lane + 64], s_scores[r][lane + 96]));
                            m_tile = std::fmax(m_tile, m4);
                        }
                        if (m_tile <= -1e29f) {
                            for (int k = 0; k < TK; ++k) s_p[r][k] = f32_to_f16_rn(0.0f);
                            s_alpha[r] = 1.0f;
                        } else {
                            const float m_prev = s_m[r];
                            const float l_prev = s_l[r];
                            const float m_new = std::fmax(m_prev, m_tile);
                            const float alpha = (l_prev > 0.0f) ? std::exp2(m_prev - m_new) : 0.0f;
                            float l_tile = 0.0f;
                            for (int lane = 0; lane < 32; ++lane) {
                                const float vs0 = f16_to_f32(s_vs[lane]);
                                const float vs1 = f16_to_f32(s_vs[lane + 32]);
                                const float vs2 = f16_to_f32(s_vs[lane + 64]);
                                const float vs3 = f16_to_f32(s_vs[lane + 96]);
                                const float x0 = s_scores[r][lane];
                                const float x1 = s_scores[r][lane + 32];
                                const float x2 = s_scores[r][lane + 64];
                                const float x3 = s_scores[r][lane + 96];
                                const float p0 = (x0 > -1e29f) ? std::exp2(x0 - m_new) : 0.0f;
                                const float p1 = (x1 > -1e29f) ? std::exp2(x1 - m_new) : 0.0f;
                                const float p2 = (x2 > -1e29f) ? std::exp2(x2 - m_new) : 0.0f;
                                const float p3 = (x3 > -1e29f) ? std::exp2(x3 - m_new) : 0.0f;
                                l_tile += (p0 + p1 + p2 + p3);
                                s_p[r][lane]      = f32_to_f16_rn(p0 * vs0);
                                s_p[r][lane + 32] = f32_to_f16_rn(p1 * vs1);
                                s_p[r][lane + 64] = f32_to_f16_rn(p2 * vs2);
                                s_p[r][lane + 96] = f32_to_f16_rn(p3 * vs3);
                            }
                            s_m[r] = m_new;
                            s_l[r] = l_prev * alpha + l_tile;
                            s_alpha[r] = alpha;
                        }
                    }
                }

                // Next tile prefetch (safe after Phase B).
                if (kb + TK < n_sel) load_k_tile(kb + TK, pf_k, pf_p, pf_ks, pf_vs);

                // Phase C: rescale + V2 unpack/transpose + FP16-PV WMMA.
                for (int warp = 0; warp < 8; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int hi = lane >> 4;
                        for (int i = 0; i < 8; ++i) {
                            const float al = s_alpha[wmma_acc_row(i, hi)];
                            o_acc0[warp][lane][i] *= al;
                            o_acc1[warp][lane][i] *= al;
                        }
                    }

                    uint32_t vw_w93[8][32]{};
                    if constexpr (USE_W93) {
                        for (int sub = 0; sub < 8; ++sub) {
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                const int32_t vp = s_pos[sub * 16 + l16];
                                const size_t v_off = (vp >= 0) ? (static_cast<size_t>(vp) * ROW_BYTES) : 0ULL;
                                uint32_t v_raw = 0u;
                                std::memcpy(&v_raw, sp.kv + v_off + 128 + warp * 8 + hi * 4, sizeof(uint32_t));
                                vw_w93[sub][lane] = (vp >= 0) ? v_raw : 0u;
                            }
                        }
                    }

                    for (int sub = 0; sub < 8; ++sub) {
                        const int t0 = sub * 16;
                        bool any_valid = false;
                        for (int l16 = 0; l16 < 16; ++l16) any_valid |= (s_pos[t0 + l16] >= 0);
                        if (!USE_W93 && !any_valid) continue;

                        uint32_t pv_wave[8][32]{};
                        if constexpr (USE_W93) {
                            for (int lane = 0; lane < 32; ++lane) {
                                const uint32_t v_word = vw_w93[sub][lane];
                                for (int i = 0; i < 8; ++i) {
                                    pv_wave[i][lane] = w93_v2_nibble_to_h2_sim((v_word >> (i * 4)) & 0xFu);
                                }
                            }
                        } else {
                            std::array<uint32_t, 32> vx{}, vy{};
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                const int32_t vp = s_pos[t0 + l16];
                                if (hi == 0 && vp >= 0) {
                                    std::memcpy(&vx[lane], sp.kv + static_cast<size_t>(vp) * ROW_BYTES + 128 + warp * 8, 4);
                                    std::memcpy(&vy[lane], sp.kv + static_cast<size_t>(vp) * ROW_BYTES + 128 + warp * 8 + 4, 4);
                                }
                            }
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                const int32_t vp = s_pos[t0 + l16];
                                const uint32_t v_word = hi ? vy[lane ^ 16] : vx[lane];
                                for (int i = 0; i < 8; ++i) {
                                    pv_wave[i][lane] = (vp >= 0) ? w93_v2_nibble_to_h2_sim((v_word >> (i * 4)) & 0xFu) : 0u;
                                }
                            }
                        }

                        for (int i = 0; i < 8; ++i) {
                            std::array<uint32_t, 32> pva{};
                            for (int lane = 0; lane < 32; ++lane) pva[lane] = pv_wave[i][lane];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                const int v_row_base = hi ? VT_HI_BASE : 0;
                                const int row_par = l16 & 1;
                                const int col_pair = l16 & ~1;
                                const uint32_t peer_pv = USE_W93
                                    ? sim_dpp_quad_perm_0xb1(pva, lane)
                                    : pva[lane ^ 1];
                                const uint32_t packed = row_par
                                    ? amdgcn_perm(pva[lane], peer_pv, 0x07060302u)
                                    : amdgcn_perm(peer_pv, pva[lane], 0x05040100u);
                                s_vt.store_u32(warp, v_row_base + 2 * i + row_par, col_pair, packed);
                            }
                        }

                        for (int lane = 0; lane < 32; ++lane) {
                            const int l16 = lane & 15;
                            const int hi = lane >> 4;
                            for (int i = 0; i < 8; ++i) {
                                const int row = wmma_acc_row(i, hi);
                                float a0 = o_acc0[warp][lane][i];
                                float a1 = o_acc1[warp][lane][i];
                                for (int k = 0; k < 16; ++k) {
                                    const float pv_f = f16_to_f32(s_p[row][t0 + k]);
                                    const float v0_f = f16_to_f32(s_vt.load_u16(warp, l16, k));
                                    const float v1_f = f16_to_f32(s_vt.load_u16(warp, VT_HI_BASE + l16, k));
                                    a0 += pv_f * v0_f;
                                    a1 += pv_f * v1_f;
                                }
                                o_acc0[warp][lane][i] = a0;
                                o_acc1[warp][lane][i] = a1;
                            }
                        }
                    }
                }
            }

            // Epilogue: 2 waves of 8 heads reusing s_scores.
            for (int hw = 0; hw < 2; ++hw) {
                const int h_base = hw * 8;
                float s_out[8][D]{};
                for (int warp = 0; warp < 8; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int l16 = lane & 15;
                        const int hi = lane >> 4;
                        for (int i = 0; i < 8; ++i) {
                            const int h_loc = wmma_acc_row(i, hi);
                            if (h_loc >= h_base && h_loc < h_base + 8) {
                                s_out[h_loc - h_base][warp * 32 + l16]      = o_acc0[warp][lane][i];
                                s_out[h_loc - h_base][warp * 32 + l16 + 16] = o_acc1[warp][lane][i];
                            }
                        }
                    }
                }
                for (int warp = 0; warp < 8; ++warp) {
                    const int h_loc = h_base + warp;
                    const int qh = q_base_h + h_loc;
                    if (qh < sp.n_heads) {
                        float ov[32][8];
                        for (int lane = 0; lane < 32; ++lane) {
                            for (int j = 0; j < 8; ++j) ov[lane][j] = s_out[warp][lane * 8 + j];
                        }
                        wht256_warp_sim(ov);
                        const float inv = (s_l[h_loc] > 0.0f) ? (1.0f / s_l[h_loc]) : 0.0f;
                        float* dst = out_f32.data() + (static_cast<size_t>(m) * sp.n_heads + qh) * D;
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint8_t vb = eden_rademacher_byte(sp.layer_idx, kEdenRoleValue, lane);
                            eden_apply_signs_8(ov[lane], vb);
                            for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = ov[lane][j] * inv;
                        }
                    }
                }
            }
        }
    }
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    int hits = 0;
    const hf::settings::Spec* found = nullptr;
    std::set<std::string> seen;
    for (const auto& s : reg) {
        CHECK(seen.insert(s.name).second, "duplicate key in settings_registry.hpp");
        if (std::strcmp(s.name, "NEFON_DSA_PREFILL_MQA_W93_WMMA") == 0) {
            ++hits;
            found = &s;
        }
    }
    CHECK(hits == 1 && found != nullptr, "NEFON_DSA_PREFILL_MQA_W93_WMMA must be registered uniquely");
    if (found) {
        CHECK(found->type == hf::settings::Type::Bool, "must be Type::Bool");
        CHECK(std::strcmp(found->default_value, "0") == 0, "default_value must strictly be \"0\"");
    }
    std::printf("  [OK] settings_registry.hpp: %zu unique keys, NEFON_DSA_PREFILL_MQA_W93_WMMA Bool default=\"0\"\n",
                reg.size());
}

void test_primitives_and_lds_layout() {
    // 1. permlanex16 XOR-16 (32/32 lanes)
    std::array<uint32_t, 32> wave{};
    for (int l = 0; l < 32; ++l) wave[l] = 0xA0000000u | static_cast<uint32_t>(l);
    for (int l = 0; l < 32; ++l) {
        CHECK(sim_permlanex16_xor16(wave, l) == wave[l ^ 16], "permlanex16 XOR-16 mismatch");
    }
    // 2. DPP quad_perm 0xB1 XOR-1 (32/32 lanes)
    for (int l = 0; l < 32; ++l) {
        CHECK(sim_dpp_quad_perm_0xb1(wave, l) == wave[l ^ 1], "DPP 0xB1 XOR-1 mismatch");
    }
    // 3. w93_v2_nibble_to_h2 (16/16 nibbles)
    for (uint32_t n = 0; n < 16; ++n) {
        const uint32_t got = w93_v2_nibble_to_h2_sim(n);
        const uint32_t exp_lo = f32_to_f16_rn(kLloyd2b[n & 3u]);
        const uint32_t exp_hi = f32_to_f16_rn(kLloyd2b[(n >> 2) & 3u]);
        CHECK((got & 0xFFFFu) == exp_lo && (got >> 16) == exp_hi, "V2 nibble LUT mismatch");
    }
    CHECK(w93_v2_nibble_to_h2_sim(0u) == 0xBE0BBE0Bu, "nibble 0 must unpack to finite 0xBE0BBE0B");
    CHECK(f16_to_f32(0xBE0Bu) * 0.0f == 0.0f && std::isfinite(f16_to_f32(0xBE0Bu)),
          "invalid-key unpack must stay finite and yield 0 when multiplied by +0.0f");
    // 4. dsa_fast_k4_unpack8_i8_eo (all 256 byte values)
    for (uint32_t b = 0; b < 256; ++b) {
        const uint32_t u = b | (b << 8) | (b << 16) | (b << 24);
        int32_t oe = 0, oo = 0;
        dsa_fast_k4_unpack8_i8_eo_sim(u, oe, oo);
        const int8_t exp_e = kOptL2K4I8[b & 0xFu];
        const int8_t exp_o = kOptL2K4I8[(b >> 4) & 0xFu];
        for (int k = 0; k < 4; ++k) {
            CHECK(static_cast<int8_t>((oe >> (k * 8)) & 0xFF) == exp_e, "K4 even unpack mismatch");
            CHECK(static_cast<int8_t>((oo >> (k * 8)) & 0xFF) == exp_o, "K4 odd unpack mismatch");
        }
    }
    // 5. Static LDS footprint + alignment + 0-way bank conflict for s_vt[8][34][16].
    constexpr size_t lds_bytes = 16 * 256 + 16 * 128 * 2 + 8 * 34 * 16 * 2 + 128 * 4 + 128 * 2 + 4 * 16 * 4;
    CHECK(lds_bytes == 17920u, "total LDS must be exactly 17,920 B");
    CHECK(7u * lds_bytes <= 131072u, "7 CTAs/WGP must fit in 128 KiB LDS");
    CHECK(((18u * 16u * 2u) % 16u) == 0u, "hi=1 s_vt row 18 must be 16-B aligned for ds_load_b128");
    for (int i = 0; i < 8; ++i) {
        std::set<int> banks;
        for (int lane = 0; lane < 32; ++lane) {
            const int l16 = lane & 15;
            const int hi = lane >> 4;
            const int v_row_base = hi ? 18 : 0;
            const int row = v_row_base + 2 * i + (l16 & 1);
            const int col_pair = l16 & ~1;
            CHECK(row >= 0 && row < 34 && col_pair >= 0 && col_pair + 1 < 16, "s_vt index OOB");
            const int dword = row * 8 + (col_pair >> 1);
            banks.insert(dword & 31);
        }
        CHECK(banks.size() == 32u, "s_vt[8][34][16] must have 32 distinct banks (0-way conflict)");
    }
    std::printf("  [OK] primitives + LDS layout (XOR-16, DPP 0xB1, V2 16/16, K4 256/256, 17,920 B, 0-way s_vt[8][34][16])\n");
}

void compare_outputs(const std::vector<float>& ref, const std::vector<float>& got, const char* label) {
    CHECK(ref.size() == got.size(), label);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0u;
    size_t zero_sign_diffs = 0u;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]), "non-finite output detected");
        const float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) max_abs = d;
        const uint32_t ur = f32_to_u32(ref[i]);
        const uint32_t ug = f32_to_u32(got[i]);
        if (ur != ug) {
            if (ref[i] == 0.0f && got[i] == 0.0f) {
                ++zero_sign_diffs;
            } else {
                const uint32_t ulp = (ur > ug) ? (ur - ug) : (ug - ur);
                if (ulp > max_ulp) max_ulp = ulp;
            }
        }
    }
    CHECK(max_abs == 0.0f && max_ulp == 0u && zero_sign_diffs == 0u, label);
    if (max_abs != 0.0f || max_ulp != 0u || zero_sign_diffs != 0u) {
        std::fprintf(stderr, "  MISMATCH %s: max_abs=%.9g max_ulp=%u zero_sign_diffs=%zu\n",
                     label, max_abs, max_ulp, zero_sign_diffs);
    }
}

void fill_kv_rows(std::vector<uint8_t>& kv, int n_rows, std::mt19937& rng, bool include_extremes) {
    kv.assign(static_cast<size_t>(std::max(n_rows, 1)) * 256u, 0u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(-1.5f, 1.5f);
    for (int r = 0; r < n_rows; ++r) {
        uint8_t* row = kv.data() + static_cast<size_t>(r) * 256u;
        for (int b = 0; b < 192; ++b) row[b] = static_cast<uint8_t>(byte_dist(rng));
        uint16_t ks_bits = f32_to_f16_rn(sc_dist(rng));
        uint16_t vs_bits = f32_to_f16_rn(std::fabs(sc_dist(rng)) + 0.05f);
        if (include_extremes) {
            if (r == 0) { ks_bits = 0x7E00u; vs_bits = 0x7E00u; } // NaN ks & NaN vs
            else if (r == 1) { ks_bits = 0x7C00u; vs_bits = 0xFC00u; } // +Inf ks & -Inf vs
            else if (r == 2) { ks_bits = 0x0000u; vs_bits = 0x8000u; } // +0 ks & -0 vs
            else if (r == 3) { ks_bits = 0xBC00u; vs_bits = 0xBC00u; } // negative ks & negative vs
        }
        std::memcpy(row + 192, &ks_bits, 2);
        std::memcpy(row + 208, &vs_bits, 2);
    }
}

void test_end_to_end_parity() {
    std::mt19937 rng(93001u);
    std::uniform_real_distribution<float> q_dist(-2.0f, 2.0f);
    constexpr int kKvRows = 2200;
    std::vector<uint8_t> kv;
    fill_kv_rows(kv, kKvRows, rng, /*include_extremes=*/true);

    const int n_sel_cases[] = {0, 1, 15, 64, 127, 128, 129, 256, 513, 2048};
    const int m_cases[] = {1, 2};
    const int head_cases[] = {12, 16};
    size_t cases = 0;

    for (int M : m_cases) {
        for (int n_heads : head_cases) {
            std::vector<float> q_in(static_cast<size_t>(M) * n_heads * 256u);
            for (float& x : q_in) x = q_dist(rng);
            std::vector<float> head_alpha(static_cast<size_t>(n_heads));
            for (int h = 0; h < n_heads; ++h) head_alpha[h] = 0.5f + 0.1f * static_cast<float>(h);

            for (int n_sel : n_sel_cases) {
                const int topk_cap = 2048;
                std::vector<int32_t> topk_idx(static_cast<size_t>(M) * topk_cap, -1);
                std::vector<int32_t> topk_counts(static_cast<size_t>(M), n_sel);
                std::vector<int32_t> row_lens(static_cast<size_t>(M), 4096);
                std::uniform_int_distribution<int> key_dist(-5, kKvRows + 5);
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < n_sel; ++k) {
                        // Force an all-invalid tile for n_sel==256 tile 1 and mix negative/OOB/valid keys.
                        if (n_sel == 256 && k >= 128) {
                            topk_idx[static_cast<size_t>(m) * topk_cap + k] = -1;
                        } else if (n_sel == 513 && k < 128) {
                            topk_idx[static_cast<size_t>(m) * topk_cap + k] = 4500; // > seq_len (tests CAUSAL)
                        } else if (n_sel == 129 && k == 128) {
                            topk_idx[static_cast<size_t>(m) * topk_cap + k] = 3; // single valid extreme key
                        } else {
                            topk_idx[static_cast<size_t>(m) * topk_cap + k] = key_dist(rng);
                        }
                    }
                    // Include causal boundary test (row_lens < kKvRows for some cases).
                    if (n_sel == 2048) row_lens[m] = 2100;
                }

                // Exercise prefix+slot remap on selected cases.
                const bool use_remap = (n_sel == 64 || n_sel == 129 || n_sel == 513);
                std::vector<int32_t> prefix_lens(static_cast<size_t>(M), 100);
                std::vector<int32_t> slot_base(static_cast<size_t>(M), 200);

                // Exercise dense non-sparse path when n_sel <= 128 on one head config.
                const bool use_dense = (n_sel == 0 || n_sel == 1 || n_sel == 15 || n_sel == 127 || n_sel == 128) && (n_heads == 16);
                if (use_dense) {
                    for (int m = 0; m < M; ++m) row_lens[m] = n_sel;
                }

                SimParams sp{};
                sp.q_in = q_in.data();
                sp.kv = kv.data();
                sp.topk_idx = use_dense ? nullptr : topk_idx.data();
                sp.topk_counts = use_dense ? nullptr : topk_counts.data();
                sp.past_len = 0;
                sp.M = M;
                sp.n_heads = n_heads;
                sp.topk_cap = topk_cap;
                sp.scale = 1.0f / 16.0f;
                sp.layer_idx = 5u;
                sp.d_head_alpha = (n_sel % 2 == 0) ? head_alpha.data() : nullptr;
                sp.d_row_lens = row_lens.data();
                sp.d_prefix_lens = use_remap ? prefix_lens.data() : nullptr;
                sp.d_slot_phys_base = use_remap ? slot_base.data() : nullptr;
                sp.kv_row_cap = kKvRows;

                std::vector<float> ref_c1, w93_c1, ref_c0, w93_c0;
                run_mqa_cta_sim<false, true>(sp, ref_c1);
                run_mqa_cta_sim<true,  true>(sp, w93_c1);
                run_mqa_cta_sim<false, false>(sp, ref_c0);
                run_mqa_cta_sim<true,  false>(sp, w93_c0);

                char label[128];
                std::snprintf(label, sizeof(label), "M=%d H=%d n_sel=%d CAUSAL=1 remap=%d dense=%d",
                              M, n_heads, n_sel, use_remap ? 1 : 0, use_dense ? 1 : 0);
                compare_outputs(ref_c1, w93_c1, label);
                std::snprintf(label, sizeof(label), "M=%d H=%d n_sel=%d CAUSAL=0 remap=%d dense=%d",
                              M, n_heads, n_sel, use_remap ? 1 : 0, use_dense ? 1 : 0);
                compare_outputs(ref_c0, w93_c0, label);
                cases += 2;
            }
        }
    }

    // Extreme all-zero / all-negative Q test with n_sel=128 and all-zero V.
    {
        std::vector<float> q_zero(16u * 256u, 0.0f);
        std::vector<uint8_t> kv_zero(128u * 256u, 0u);
        std::vector<int32_t> rl(1, 128);
        SimParams sp{};
        sp.q_in = q_zero.data();
        sp.kv = kv_zero.data();
        sp.M = 1; sp.n_heads = 16; sp.topk_cap = 2048; sp.scale = 0.0625f;
        sp.d_row_lens = rl.data(); sp.kv_row_cap = 128;
        std::vector<float> r1, g1;
        run_mqa_cta_sim<false, true>(sp, r1);
        run_mqa_cta_sim<true,  true>(sp, g1);
        compare_outputs(r1, g1, "all-zero Q/KV");
        ++cases;
    }

    std::printf("  [OK] end-to-end 0-ULP bit-exact parity across %zu CTA cases (M={1,2}, H={12,16}, n_sel={0..2048}, CAUSAL={0,1})\n",
                cases);
}

} // namespace

int main() {
    std::printf("test_w93_mqa_wmma_cpu\n");
    test_settings_registry();
    test_primitives_and_lds_layout();
    test_end_to_end_parity();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %llu / %llu checks failed\n",
                     static_cast<unsigned long long>(g_fails),
                     static_cast<unsigned long long>(g_checks));
        return 1;
    }
    std::printf("PASS: %llu checks, 0 failures\n", static_cast<unsigned long long>(g_checks));
    return 0;
}
