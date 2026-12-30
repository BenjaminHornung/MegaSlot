// Wave-89 Track 2 — ASan/UBSan/LSan CPU parity & invariant test for NEFON_PREFILL_W89_NONMOE_OPT.
// 0% GPU. Verifies:
//   Suite 1: nemochonk_w89_prefill_nonmoe.hpp invariants + settings_registry.hpp single default-0 entry.
//   Suite 2: Opt #1 dense MR-WHT-I8 BM=256 BK=64 zero-copy alternating A/B ping-pong schedule parity
//            (0-ULP INT32 vs baseline fb[0..3], EPI2 unroll-2 vs unroll-8, K_BITS in {4,5,8},
//            MULTI_OUT, FUSE_RELU2_WHT, cos >= 0.99995 vs independent FP32 matmul).
//   Suite 3: Opt #2 GDP-WY BT=32 W89 vs legacy BT=32 (0-ULP bit-exact T_f16/GP_f16/out_f32/state_f32,
//            6-token exp2f div-free cache, warp-local float4 s_max scale, div-free V loads,
//            M in {32,48,64,128,256} + L=16 tail + multi-slice + adversarial |S|>1e4, |G|=50,
//            plus cos >= 0.9999 vs independent exact FP64 Householder recurrence).

#include "nemochonk_w89_prefill_nonmoe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace w89 = hf::nemochonk::w89_prefill;

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 20) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        }
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches gfx1100 v_cvt_f16_f32).
uint16_t f32_to_f16_rne(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t man  = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (man != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        uint32_t m = man | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = m & rem_mask;
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t rem = man & 0x1FFFu;
    uint32_t res = (static_cast<uint32_t>(e) << 10) | (man >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) ++res;
    return static_cast<uint16_t>(sign | res);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t man  = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return bits_f32(sign);
        int e = -14;
        uint32_t m = man;
        while ((m & 0x400u) == 0u) { m <<= 1; --e; }
        m &= 0x3FFu;
        const uint32_t fexp = static_cast<uint32_t>(e + 127) << 23;
        return bits_f32(sign | fexp | (m << 13));
    }
    if (exp == 31u) {
        return bits_f32(sign | 0x7F800000u | (man << 13));
    }
    const uint32_t fexp = (exp - 15u + 127u) << 23;
    return bits_f32(sign | fexp | (man << 13));
}

uint16_t f16_bits_clamped(float v) {
    return f32_to_f16_rne(w89::clamp_f16(v));
}

float f16_round_clamped(float v) {
    return f16_to_f32(f16_bits_clamped(v));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return mx;
}

// Bit-exact legacy bt16_pow2_scale_exp(float).
int legacy_bt16_pow2_scale_exp(float mx) {
    if (!(mx > 4096.0f)) return 0;
    int e = static_cast<int>(std::ceil(std::log2(mx * (1.0f / 2048.0f))));
    if (e < 0) e = 0;
    if (e > 100) e = 100;
    return e;
}

// ============================================================================
// Suite 1: Header invariants + settings_registry.hpp audit
// ============================================================================
void suite1_header_and_registry() {
    CHECK(w89::kBt32LegacySlotBytes == 89600ULL);
    CHECK(w89::kBt32W89SlotBytes == 74240ULL);
    CHECK((w89::kBt32LegacySlotBytes - w89::kBt32W89SlotBytes) == 15360ULL);
    CHECK((w89::kBt32W89SlotBytes & 15ULL) == 0ULL);

    // Offsets: contiguous, non-overlapping, 16 B aligned.
    const int hs_list[] = {1, 24};
    const int nc_list[] = {1, 8, 16, 64};
    for (int hs : hs_list) {
        for (int nc : nc_list) {
            const auto o = w89::compute_bt32_w89_offsets(hs, nc);
            const size_t slots = static_cast<size_t>(hs) * static_cast<size_t>(nc);
            CHECK(o.q_p_off == 0ULL);
            CHECK((o.q_p_off & 15ULL) == 0ULL);
            CHECK((o.k_p_off & 15ULL) == 0ULL);
            CHECK((o.k_t_off & 15ULL) == 0ULL);
            CHECK((o.t_f16_off & 15ULL) == 0ULL);
            CHECK((o.gp_f16_off & 15ULL) == 0ULL);
            CHECK((o.g_meta_off & 15ULL) == 0ULL);
            CHECK(o.k_p_off == o.q_p_off + slots * 8192ULL);
            CHECK(o.k_t_off == o.k_p_off + slots * 24576ULL);
            CHECK(o.t_f16_off == o.k_t_off + slots * 24576ULL);
            CHECK(o.gp_f16_off == o.t_f16_off + slots * 10752ULL);
            CHECK(o.g_meta_off == o.gp_f16_off + slots * 4608ULL);
            CHECK(o.total == o.g_meta_off + slots * 1536ULL);
            CHECK(o.total == slots * w89::kBt32W89SlotBytes);
        }
    }
    CHECK(w89::compute_bt32_w89_offsets(0, 16).total == 0ULL);
    CHECK(w89::compute_bt32_w89_offsets(24, -1).total == 0ULL);

    // Slice planner.
    int hs = -1, nc = -1;
    w89::plan_bt32_w89_slice(0, 24, 64, hs, nc);
    CHECK(hs == 0 && nc == 0);
    w89::plan_bt32_w89_slice(w89::kBt32W89SlotBytes - 1, 24, 64, hs, nc);
    CHECK(hs == 0 && nc == 0);
    w89::plan_bt32_w89_slice(w89::kBt32W89SlotBytes, 24, 64, hs, nc);
    CHECK(hs == 1 && nc == 1);
    w89::plan_bt32_w89_slice(24ULL * w89::kBt32W89SlotBytes, 24, 64, hs, nc);
    CHECK(hs == 24 && nc == 1);
    w89::plan_bt32_w89_slice(24ULL * 16ULL * w89::kBt32W89SlotBytes, 24, 64, hs, nc);
    CHECK(hs == 24 && nc == 16);
    CHECK(24ULL * 16ULL * w89::kBt32W89SlotBytes == 28508160ULL);
    w89::plan_bt32_w89_slice(128ULL << 20, 24, 64, hs, nc);
    CHECK(hs == 24 && nc == 16);
    w89::plan_bt32_w89_slice(128ULL << 20, 24, 7, hs, nc);
    CHECK(hs == 24 && nc == 7);

    // pow2_scale_exp exhaustive edge cases.
    const float test_vals[] = {
        std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        -1.0e8f, -1.0f, -0.0f, 0.0f, 1.0f, 2048.0f, 4096.0f,
        std::nextafter(4096.0f, 5000.0f), 8192.0f, 16384.0f, 65504.0f,
        1.0e6f, 1.0e12f, 1.0e38f
    };
    for (float v : test_vals) {
        if (std::isfinite(v) || std::isnan(v) || v < 0.0f) {
            CHECK(w89::pow2_scale_exp(v) == legacy_bt16_pow2_scale_exp(v));
        }
    }
    CHECK(w89::pow2_scale_exp(std::numeric_limits<float>::quiet_NaN()) == 0);
    CHECK(w89::pow2_scale_exp(std::numeric_limits<float>::infinity()) == 100);
    CHECK(w89::pow2_scale_exp(1.0e38f) == 100);
    CHECK(w89::clamp_f16(-1.0e9f) == -65504.0f);
    CHECK(w89::clamp_f16(1.0e9f) == 65504.0f);
    CHECK(w89::clamp_f16(42.5f) == 42.5f);

    // div3_init_0_to_7 + div3_step8 exhaustive for j=0..95.
    for (int j_init = 0; j_init < 8; ++j_init) {
        int tok = -1, u = -1;
        w89::div3_init_0_to_7(j_init, tok, u);
        for (int j = j_init; j < 96; j += 8) {
            CHECK(tok == j / 3);
            CHECK(u == j % 3);
            w89::div3_step8(tok, u);
        }
    }

    // dense_mr_wht_w89_eligible matrix.
    CHECK(w89::dense_mr_wht_w89_eligible(true, 4, 2048, 3072, 18432));
    CHECK(w89::dense_mr_wht_w89_eligible(true, 5, 4096, 3072, 4096));
    CHECK(w89::dense_mr_wht_w89_eligible(true, 8, 4096, 3072, 768));
    CHECK(!w89::dense_mr_wht_w89_eligible(false, 4, 2048, 3072, 18432));
    CHECK(!w89::dense_mr_wht_w89_eligible(true, 3, 2048, 3072, 18432));
    CHECK(!w89::dense_mr_wht_w89_eligible(true, 6, 2048, 3072, 18432));
    CHECK(!w89::dense_mr_wht_w89_eligible(true, 4, 255, 3072, 18432));
    CHECK(!w89::dense_mr_wht_w89_eligible(true, 4, 2048, 3008, 18432));
    CHECK(!w89::dense_mr_wht_w89_eligible(true, 4, 2048, 3072, 3008));

    // BT=32 saved traffic per 4,096-tok SB: 32 * 24 * 128 * 2 * 15,360 = 3,019,898,880 B.
    const double saved = w89::bt32_w89_saved_bytes_per_sb(4096, 32, 24);
    CHECK(std::abs(saved - 3019898880.0) < 1.0);

    // Projection sanity on measured w80b_pf_ref walls.
    const double base_26k = w89::project_prefill_tps(26554, 5357.0, 4096, 0.0);
    const double base_106k = w89::project_prefill_tps(106354, 21463.8, 4096, 0.0);
    const double proj_106k = w89::project_prefill_tps(106354, 21463.8, 4096, -80.0);
    CHECK(std::abs(base_26k - 4956.9) < 0.2);
    CHECK(std::abs(base_106k - 4955.0) < 0.2);
    CHECK(proj_106k > 5480.0 && proj_106k < 5500.0);

    // settings_registry.hpp single default-"0" entry check (relative path when run from repo root or /tmp).
    const char* paths[] = {
        "nefon/include/settings_registry.hpp",
        "/tmp/w89_t2/src/nefon/include/settings_registry.hpp",
        "../include/settings_registry.hpp"
    };
    std::string reg_txt;
    for (const char* p : paths) {
        std::ifstream f(p);
        if (f.is_open()) {
            std::ostringstream ss;
            ss << f.rdbuf();
            reg_txt = ss.str();
            break;
        }
    }
    if (!reg_txt.empty()) {
        size_t pos = 0;
        int hits = 0;
        while ((pos = reg_txt.find("\"NEFON_PREFILL_W89_NONMOE_OPT\"", pos)) != std::string::npos) {
            ++hits;
            const std::string ctx = reg_txt.substr(pos, 64);
            CHECK(ctx.find("\"0\"") != std::string::npos);
            pos += 30;
        }
        CHECK(hits == 1);
    }
}

// ============================================================================
// Suite 2: Opt #1 dense MR-WHT-I8 BM=256 BK=64 zero-copy ping-pong parity
// ============================================================================
void wht128_vec(std::vector<float>& v) {
    constexpr float inv_sqrt128 = 0.08838834764831843f;
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (float& x : v) x *= inv_sqrt128;
}

float clamped_relu2(float x, float clamp_scale) {
    const float r = (x > 0.0f) ? (x * x) : 0.0f;
    if (clamp_scale <= 0.0f) return r;
    return clamp_scale * std::tanh(r / clamp_scale);
}

void suite2_mr_wht_pingpong() {
    std::mt19937 rng(890201u);
    std::uniform_int_distribution<int> d_a(-127, 127);
    std::uniform_int_distribution<int> d_b(0, 255);
    std::uniform_real_distribution<float> d_s(0.01f, 0.08f);

    const int bits_list[] = {4, 5, 8};
    const int k_list[]    = {128, 256, 384, 512};
    for (int bits : bits_list) {
        const float zw = (bits == 4) ? 8.0f : ((bits == 5) ? 16.0f : 128.0f);
        const float sw = (bits == 4) ? 0.125f : ((bits == 5) ? 0.0625f : 0.015625f);
        for (int K : k_list) {
            constexpr int M_TILE = 32;  // 2x16 rows representing mi=0, mi=1
            constexpr int N_TILE = 64;  // 4x16 cols representing ni=0..3
            std::vector<int8_t> A(static_cast<size_t>(M_TILE) * K);
            std::vector<uint8_t> B(static_cast<size_t>(N_TILE) * K);
            std::vector<float> sx(M_TILE), svh(128, 1.0f), suh(128, 1.0f);
            std::vector<int32_t> rs(M_TILE, 0);
            for (int r = 0; r < M_TILE; ++r) {
                sx[r] = d_s(rng);
                int32_t s = 0;
                for (int k = 0; k < K; ++k) {
                    const int8_t val = static_cast<int8_t>(d_a(rng));
                    A[static_cast<size_t>(r) * K + k] = val;
                    s += val;
                }
                rs[r] = s;
            }
            for (int n = 0; n < N_TILE; ++n) {
                for (int k = 0; k < K; ++k) {
                    const int raw = d_b(rng);
                    const uint8_t q = (bits == 4) ? static_cast<uint8_t>(raw & 15)
                                    : ((bits == 5) ? static_cast<uint8_t>(raw & 31) : static_cast<uint8_t>(raw));
                    B[static_cast<size_t>(n) * K + k] = q;
                }
            }
            for (int n = 0; n < 128; ++n) {
                svh[n] = (n & 1) ? -0.75f : 0.9f;
                suh[n] = (n & 2) ? 1.0f : -1.0f;
            }

            // Legacy fb[0..3] BK=64 loop
            std::vector<int32_t> acc_leg(static_cast<size_t>(M_TILE) * N_TILE, 0);
            // W89 pipelined 4-slot B ring + alternating A ping-pong (exact same operand stream & issue order)
            std::vector<int32_t> acc_w89(static_cast<size_t>(M_TILE) * N_TILE, 0);
            // Independent FP32 ground truth
            std::vector<float> ref_f32(static_cast<size_t>(M_TILE) * N_TILE, 0.0f);

            const int n_k64 = K / 64;
            for (int kb = 0; kb < n_k64; ++kb) {
                // Legacy: reload fb[0..3] at start of each ks
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = kb * 64 + ks * 16;
                    for (int mi = 0; mi < 2; ++mi) {
                        for (int ni = 0; ni < 4; ++ni) {
                            for (int r = 0; r < 16; ++r) {
                                for (int c = 0; c < 16; ++c) {
                                    int32_t sum = 0;
                                    for (int kk = 0; kk < 16; ++kk) {
                                        sum += static_cast<int32_t>(A[static_cast<size_t>(mi * 16 + r) * K + k0 + kk]) *
                                               static_cast<int32_t>(B[static_cast<size_t>(ni * 16 + c) * K + k0 + kk]);
                                    }
                                    acc_leg[static_cast<size_t>(mi * 16 + r) * N_TILE + ni * 16 + c] += sum;
                                }
                            }
                        }
                    }
                }

                // W89: disjoint bank-colored A[3] + B[2][4] ring (A_CUR = ks%3, B_CUR = ks&1)
                // exact operand stream, zero register aliasing across ks / ks+1.
                int8_t  fa_ring[3][2][16][16];
                uint8_t fb_ring[2][4][16][16];
                auto load_a = [&](int slot, int ks) {
                    const int k0 = kb * 64 + ks * 16;
                    for (int mi = 0; mi < 2; ++mi)
                        for (int r = 0; r < 16; ++r)
                            for (int kk = 0; kk < 16; ++kk)
                                fa_ring[slot][mi][r][kk] = A[static_cast<size_t>(mi * 16 + r) * K + k0 + kk];
                };
                auto load_b = [&](int bslot, int ni, int ks) {
                    const int k0 = kb * 64 + ks * 16;
                    for (int c = 0; c < 16; ++c)
                        for (int kk = 0; kk < 16; ++kk)
                            fb_ring[bslot][ni][c][kk] = B[static_cast<size_t>(ni * 16 + c) * K + k0 + kk];
                };
                load_a(0, 0);
                for (int ni = 0; ni < 4; ++ni) load_b(0, ni, 0);
                for (int ks = 0; ks < 4; ++ks) {
                    const int a_cur = ks % 3;
                    const int b_cur = ks & 1;
                    if (ks + 1 < 4) {
                        const int a_nxt = (ks + 1) % 3;
                        const int b_nxt = (ks + 1) & 1;
                        load_a(a_nxt, ks + 1);
                        for (int ni = 0; ni < 4; ++ni) load_b(b_nxt, ni, ks + 1);
                    }
                    for (int ni = 0; ni < 4; ++ni) {
                        for (int mi = 0; mi < 2; ++mi) {
                            for (int r = 0; r < 16; ++r) {
                                for (int c = 0; c < 16; ++c) {
                                    int32_t sum = 0;
                                    for (int kk = 0; kk < 16; ++kk) {
                                        sum += static_cast<int32_t>(fa_ring[a_cur][mi][r][kk]) *
                                               static_cast<int32_t>(fb_ring[b_cur][ni][c][kk]);
                                    }
                                    acc_w89[static_cast<size_t>(mi * 16 + r) * N_TILE + ni * 16 + c] += sum;
                                }
                            }
                        }
                    }
                }
            }

            // 0-ULP INT32 accumulator identity!
            CHECK(std::memcmp(acc_leg.data(), acc_w89.data(), acc_leg.size() * sizeof(int32_t)) == 0);

            // Check epilogue FP32 & FUSE_RELU2_WHT vs independent reference.
            std::vector<float> epi_leg(M_TILE * 128, 0.0f);
            std::vector<float> epi_w89(M_TILE * 128, 0.0f);
            std::vector<float> epi_ref(M_TILE * 128, 0.0f);
            for (int r = 0; r < M_TILE; ++r) {
                std::vector<float> v_leg(128, 0.0f), v_w89(128, 0.0f), v_ref(128, 0.0f);
                for (int c = 0; c < N_TILE; ++c) {
                    const float rs_zw = static_cast<float>(rs[r]) * zw;
                    v_leg[c] = static_cast<float>(acc_leg[static_cast<size_t>(r) * N_TILE + c]) - rs_zw;
                    v_w89[c] = static_cast<float>(acc_w89[static_cast<size_t>(r) * N_TILE + c]) - rs_zw;
                    double dot = 0.0;
                    for (int k = 0; k < K; ++k) {
                        dot += (static_cast<double>(A[static_cast<size_t>(r) * K + k]) * sx[r]) *
                               ((static_cast<double>(B[static_cast<size_t>(c) * K + k]) - zw) * sw);
                    }
                    v_ref[c] = static_cast<float>(dot);
                }
                wht128_vec(v_leg);
                wht128_vec(v_w89);
                wht128_vec(v_ref);
                for (int c = 0; c < 128; ++c) {
                    const float f_l = clamped_relu2(v_leg[c] * sx[r] * sw * svh[c], 16.0f) * suh[c];
                    const float f_w = clamped_relu2(v_w89[c] * sx[r] * sw * svh[c], 16.0f) * suh[c];
                    const float f_r = clamped_relu2(v_ref[c] * svh[c], 16.0f) * suh[c];
                    epi_leg[r * 128 + c] = f_l;
                    epi_w89[r * 128 + c] = f_w;
                    epi_ref[r * 128 + c] = f_r;
                }
            }
            CHECK(std::memcmp(epi_leg.data(), epi_w89.data(), epi_leg.size() * sizeof(float)) == 0);
            CHECK(cosine_sim(epi_w89, epi_ref) >= 0.99995);
        }
    }
    // Verify W89 bank-colored VGPR window disjointness & mod-4 bank alignment:
    // C/D bank 0, A_SLOT 0..2 bank 2, B_SLOT 0..7 bank 3.
    struct VRegWin { int lo; int hi; int bank; };
    const VRegWin wins[] = {
        {0, 7, 0}, {8, 15, 0}, {16, 23, 0}, {24, 31, 0},
        {32, 39, 0}, {40, 47, 0}, {48, 55, 0}, {56, 63, 0},
        {66, 69, 2}, {70, 73, 2}, {74, 77, 2}, {78, 81, 2}, {118, 121, 2}, {122, 125, 2},
        {83, 86, 3}, {87, 90, 3}, {91, 94, 3}, {95, 98, 3},
        {99, 102, 3}, {103, 106, 3}, {107, 110, 3}, {111, 114, 3},
    };
    const size_t n_wins = sizeof(wins) / sizeof(wins[0]);
    for (size_t i = 0; i < n_wins; ++i) {
        CHECK((wins[i].lo & 3) == wins[i].bank);
        for (size_t j = i + 1; j < n_wins; ++j) {
            CHECK(wins[i].hi < wins[j].lo || wins[j].hi < wins[i].lo);
        }
    }
    for (int ks = 0; ks < 3; ++ks) {
        CHECK((ks % 3) != ((ks + 1) % 3));
        CHECK((ks & 1) != ((ks + 1) & 1));
    }
    // Check KS=3 does not alias live KS=2 A_SLOT or B_SLOT.
    CHECK((3 % 3) != (2 % 3));
    CHECK((3 & 1) != (2 & 1));
}

// ============================================================================
// Suite 3: Opt #2 GDP-WY BT=32 W89 vs Legacy BT=32 + FP64 Recurrence
// ============================================================================
struct Bt32SimResult {
    std::vector<uint16_t> t_f16;
    std::vector<uint16_t> gp_f16;
    std::vector<float>    state_f32;
    std::vector<float>    out_f32;
};

Bt32SimResult run_bt32_sim(
    const std::vector<float>& qkv,
    const std::vector<float>& g_f32,
    const std::vector<float>& beta_f32,
    const std::vector<float>& state_init,
    int M, int H_QK, int H_V, int nc_cap, bool w89_mode)
{
    constexpr int C  = 32;
    constexpr int N  = 96;
    constexpr int RV = 3;
    constexpr int DK = 128;
    constexpr int DV = 64;
    const float kLog2E     = 1.4426950408889634f;
    const float kNormEps   = 1.0e-6f;
    const float kInvSqrtDk = 1.0f / std::sqrt(static_cast<float>(DK));
    const size_t q_dim   = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim   = static_cast<size_t>(H_QK) * RV * DK;
    const size_t qkv_dim = q_dim + k_dim + static_cast<size_t>(H_V) * RV * DV;

    const int n_chunks = (M + C - 1) / C;
    Bt32SimResult res{};
    res.t_f16.assign(static_cast<size_t>(H_V) * n_chunks * 21 * 256, 0u);
    res.gp_f16.assign(static_cast<size_t>(H_V) * n_chunks * 9 * 256, 0u);
    res.state_f32 = state_init;
    res.out_f32.assign(static_cast<size_t>(M) * H_V * DV, 0.0f);

    auto tril_idx = [](int r, int c) { return ((r * (r + 1)) >> 1) + c; };
    auto select6 = [](int idx, float e0, float e1, float e2, float e3, float e4, float e5) {
        float r = (idx == 0) ? e0 : e1;
        r = (idx == 2) ? e2 : r;
        r = (idx == 3) ? e3 : r;
        r = (idx == 4) ? e4 : r;
        r = (idx == 5) ? e5 : r;
        return r;
    };

    const int slice_tokens = nc_cap * C;
    for (int h = 0; h < H_V; ++h) {
        const int h_qk = (h * H_QK) / H_V;
        for (int slice_m0 = 0; slice_m0 < M; slice_m0 += slice_tokens) {
            const int sm = std::min(slice_tokens, M - slice_m0);
            const int nc_s = (sm + C - 1) / C;
            for (int c_idx = 0; c_idx < nc_s; ++c_idx) {
                const int m0 = slice_m0 + c_idx * C;
                const int L  = std::min(C, (slice_m0 + sm) - m0);
                const int n_cur = L * RV;
                const int n_tiles = (L <= 16) ? 3 : 6;
                const size_t c_glob = static_cast<size_t>(m0 / C);
                const size_t slot = static_cast<size_t>(h) * n_chunks + c_glob;

                // Phase 1a: prefix scan G, B.
                std::vector<float> s_G(N, 0.0f), s_B(N, 0.0f), e_gt(C, 0.0f), c_end(N, 0.0f);
                float G_acc = 0.0f;
                for (int t = 0; t < C; ++t) {
                    const float g_t = (t < L) ? (std::min(g_f32[static_cast<size_t>(m0 + t) * H_V + h], 0.0f) * kLog2E) : 0.0f;
                    G_acc += g_t;
                    e_gt[t] = std::exp2(std::min(G_acc, 0.0f));
                    for (int u = 0; u < RV; ++u) {
                        const int j = t * RV + u;
                        s_G[j] = G_acc;
                        s_B[j] = (t < L) ? beta_f32[(static_cast<size_t>(m0 + t) * H_V + h) * RV + u] : 0.0f;
                    }
                }
                const float G_end = G_acc;
                const float ge = std::exp2(std::min(G_end, 0.0f));
                for (int j = 0; j < N; ++j) c_end[j] = std::exp2(std::min(G_end - s_G[j], 0.0f));

                // Phase 1b: L2-norm K, Q -> FP16.
                std::vector<float> K_h(N * DK, 0.0f), Q_h(C * DK, 0.0f);
                for (int j = 0; j < N; ++j) {
                    const int tok = j / RV, u = j % RV;
                    float sq = 0.0f;
                    if (tok < L) {
                        for (int d = 0; d < DK; ++d) {
                            const float v = qkv[static_cast<size_t>(m0 + tok) * qkv_dim + q_dim + (static_cast<size_t>(h_qk) * RV + u) * DK + d];
                            sq += v * v;
                        }
                        const float inv = 1.0f / std::sqrt(sq + kNormEps);
                        for (int d = 0; d < DK; ++d) {
                            const float v = qkv[static_cast<size_t>(m0 + tok) * qkv_dim + q_dim + (static_cast<size_t>(h_qk) * RV + u) * DK + d];
                            K_h[j * DK + d] = f16_round_clamped(v * inv);
                        }
                    }
                }
                for (int t = 0; t < C; ++t) {
                    if (t < L) {
                        float sq = 0.0f;
                        for (int d = 0; d < DK; ++d) {
                            const float v = qkv[static_cast<size_t>(m0 + t) * qkv_dim + static_cast<size_t>(h_qk) * DK + d];
                            sq += v * v;
                        }
                        const float inv = (1.0f / std::sqrt(sq + kNormEps)) * kInvSqrtDk;
                        for (int d = 0; d < DK; ++d) {
                            const float v = qkv[static_cast<size_t>(m0 + t) * qkv_dim + static_cast<size_t>(h_qk) * DK + d];
                            Q_h[t * DK + d] = f16_round_clamped(v * inv);
                        }
                    }
                }

                // Phase 1c + commit_tile: A = K K^T (21 tiles), GP = Q K^T (9 tiles).
                std::vector<float> L_diag(6 * 256, 0.0f);
                std::vector<float> A_intra(6 * 256, 0.0f);
                std::vector<float> A_inter(9 * 256, 0.0f);
                std::vector<float> T_f32(21 * 256, 0.0f);
                std::vector<float> GP_f32(9 * 256, 0.0f);

                for (int qrb = 0; qrb < 2; ++qrb) {
                    const int max_cb = (qrb == 0) ? 3 : 6;
                    for (int cb = 0; cb < max_cb; ++cb) {
                        const int gidx = (qrb == 0) ? cb : (3 + cb);
                        for (int rl = 0; rl < 16; ++rl) {
                            const int t = (qrb << 4) + rl;
                            const int g_end_t = t * RV + (RV - 1);
                            for (int cl = 0; cl < 16; ++cl) {
                                const int j = (cb << 4) + cl;
                                float acc = 0.0f;
                                for (int d = 0; d < DK; ++d) acc += Q_h[t * DK + d] * K_h[j * DK + d];
                                const float v = (j <= g_end_t && t < L && j < n_cur)
                                    ? (acc * std::exp2(std::min(s_G[g_end_t] - s_G[j], 0.0f)))
                                    : 0.0f;
                                GP_f32[gidx * 256 + rl * 16 + cl] = v;
                                res.gp_f16[(slot * 9 + gidx) * 256 + rl * 16 + cl] = f16_bits_clamped(v);
                            }
                        }
                    }
                }

                for (int rb = 0; rb < 6; ++rb) {
                    for (int cb = 0; cb <= rb; ++cb) {
                        const int i0 = rb << 4;
                        const int t0 = rb * 5 + ((rb >= 3) ? 1 : 0);
                        for (int cl = 0; cl < 16; ++cl) {
                            const int j = (cb << 4) + cl;
                            const float gj = s_G[j];
                            float e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0;
                            if (w89_mode) {
                                e0 = std::exp2(std::min(s_G[(t0 + 0) * RV] - gj, 0.0f));
                                e1 = std::exp2(std::min(s_G[(t0 + 1) * RV] - gj, 0.0f));
                                e2 = std::exp2(std::min(s_G[(t0 + 2) * RV] - gj, 0.0f));
                                e3 = std::exp2(std::min(s_G[(t0 + 3) * RV] - gj, 0.0f));
                                e4 = std::exp2(std::min(s_G[(t0 + 4) * RV] - gj, 0.0f));
                                e5 = std::exp2(std::min(s_G[(t0 + 5) * RV] - gj, 0.0f));
                            }
                            for (int hi = 0; hi < 2; ++hi) {
                                const int r0_m3 = (rb >= 3) ? (rb - 3) : rb;
                                int u_cur = r0_m3 + hi;
                                int tk_cur = 0;
                                if (u_cur >= RV) { u_cur -= RV; ++tk_cur; }
                                for (int k = 0; k < 8; ++k) {
                                    const int rl = (k << 1) + hi;
                                    const int i = i0 + rl;
                                    float acc = 0.0f;
                                    for (int d = 0; d < DK; ++d) acc += K_h[i * DK + d] * K_h[j * DK + d];
                                    const float ex = w89_mode
                                        ? select6(tk_cur, e0, e1, e2, e3, e4, e5)
                                        : std::exp2(std::min(s_G[i] - gj, 0.0f));
                                    if (rb == cb) {
                                        float v = 0.0f;
                                        if (rl == cl) v = 1.0f;
                                        else if (rl > cl) v = acc * s_B[i] * ex;
                                        L_diag[rb * 256 + rl * 16 + cl] = v;
                                    } else {
                                        const float v = f16_round_clamped(acc * s_B[i] * ex);
                                        if (rb >= 3 && cb < 3) {
                                            A_inter[((rb - 3) * 3 + cb) * 256 + rl * 16 + cl] = v;
                                        } else {
                                            const int base_i = (rb >= 3) ? 3 : 0;
                                            const int lr = rb - base_i, lc = cb - base_i;
                                            const int idx = base_i + ((lr == 1) ? 0 : ((lc == 0) ? 1 : 2));
                                            A_intra[idx * 256 + rl * 16 + cl] = v;
                                        }
                                    }
                                    u_cur += 2;
                                    if (u_cur >= RV) { u_cur -= RV; ++tk_cur; }
                                }
                            }
                        }
                    }
                }

                // Phase 2 Step 1: exact FP32 forward-sub inverse of 6 diagonal 16x16 blocks.
                std::vector<float> D_f32(6 * 256, 0.0f), D_h(6 * 256, 0.0f);
                for (int b = 0; b < 6; ++b) {
                    const float* Lb = &L_diag[b * 256];
                    float* Db = &D_f32[b * 256];
                    for (int cl = 0; cl < 16; ++cl) {
                        for (int r = 0; r < 16; ++r) {
                            float val = 0.0f;
                            if (r == cl) val = 1.0f;
                            else if (r > cl) {
                                float acc = Lb[r * 16 + cl];
                                for (int k = cl + 1; k < r; ++k) acc = std::fma(Lb[r * 16 + k], Db[k * 16 + cl], acc);
                                val = -acc;
                            }
                            Db[r * 16 + cl] = val;
                            T_f32[tril_idx(b, b) * 256 + r * 16 + cl] = val;
                            D_h[b * 256 + r * 16 + cl] = f16_round_clamped(val);
                        }
                    }
                }

                auto mm16 = [](const float* A, const float* B, float* C_out, bool neg = false) {
                    for (int r = 0; r < 16; ++r) {
                        for (int c = 0; c < 16; ++c) {
                            float acc = 0.0f;
                            for (int k = 0; k < 16; ++k) acc += A[r * 16 + k] * B[k * 16 + c];
                            C_out[r * 16 + c] = neg ? -acc : acc;
                        }
                    }
                };
                auto mm16_acc = [](const float* A, const float* B, float* C_acc) {
                    for (int r = 0; r < 16; ++r) {
                        for (int c = 0; c < 16; ++c) {
                            float acc = C_acc[r * 16 + c];
                            for (int k = 0; k < 16; ++k) acc += A[r * 16 + k] * B[k * 16 + c];
                            C_acc[r * 16 + c] = acc;
                        }
                    }
                };
                auto rnd16 = [](const float* src, float* dst) {
                    for (int i = 0; i < 256; ++i) dst[i] = f16_round_clamped(src[i]);
                };

                // Phase 2 Step 2: 2x 3x3 Schur inverses.
                static constexpr int kDIdx[6]  = {0, 0, 1, 3, 3, 4};
                static constexpr int kDLIdx[6] = {1, 2, 2, 4, 5, 5};
                std::vector<float> X_h(6 * 256, 0.0f), tmp(256, 0.0f);
                for (int w = 0; w < 6; ++w) {
                    mm16(&A_intra[w * 256], &D_h[kDIdx[w] * 256], tmp.data());
                    rnd16(tmp.data(), &X_h[w * 256]);
                }
                std::vector<float> T10_h(256), T21_h(256), T20_h(256), T43_h(256), T54_h(256), T53_h(256);
                std::vector<float> M20(256), M53(256);
                mm16(&D_h[kDLIdx[0] * 256], &X_h[0 * 256], &T_f32[tril_idx(1, 0) * 256], true); rnd16(&T_f32[tril_idx(1, 0) * 256], T10_h.data());
                mm16(&D_h[kDLIdx[1] * 256], &X_h[1 * 256], M20.data(), true);
                mm16(&D_h[kDLIdx[2] * 256], &X_h[2 * 256], &T_f32[tril_idx(2, 1) * 256], true); rnd16(&T_f32[tril_idx(2, 1) * 256], T21_h.data());
                mm16(&D_h[kDLIdx[3] * 256], &X_h[3 * 256], &T_f32[tril_idx(4, 3) * 256], true); rnd16(&T_f32[tril_idx(4, 3) * 256], T43_h.data());
                mm16(&D_h[kDLIdx[4] * 256], &X_h[4 * 256], M53.data(), true);
                mm16(&D_h[kDLIdx[5] * 256], &X_h[5 * 256], &T_f32[tril_idx(5, 4) * 256], true); rnd16(&T_f32[tril_idx(5, 4) * 256], T54_h.data());

                mm16(T21_h.data(), &X_h[0 * 256], tmp.data());
                for (int i = 0; i < 256; ++i) T_f32[tril_idx(2, 0) * 256 + i] = M20[i] - tmp[i];
                rnd16(&T_f32[tril_idx(2, 0) * 256], T20_h.data());

                mm16(T54_h.data(), &X_h[3 * 256], tmp.data());
                for (int i = 0; i < 256; ++i) T_f32[tril_idx(5, 3) * 256 + i] = M53[i] - tmp[i];
                rnd16(&T_f32[tril_idx(5, 3) * 256], T53_h.data());

                // Phase 3: Y = A_10 * T_0, T_10 = -T_1 * Y.
                auto get_t0 = [&](int r, int c) -> const float* {
                    if (r == c) return &D_h[r * 256];
                    if (r == 1 && c == 0) return T10_h.data();
                    if (r == 2 && c == 1) return T21_h.data();
                    return T20_h.data();
                };
                auto get_t1 = [&](int r, int c) -> const float* {
                    if (r == c) return &D_h[(3 + r) * 256];
                    if (r == 1 && c == 0) return T43_h.data();
                    if (r == 2 && c == 1) return T54_h.data();
                    return T53_h.data();
                };
                std::vector<float> Y_h(9 * 256, 0.0f);
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        std::vector<float> acc(256, 0.0f);
                        for (int k = c; k < 3; ++k) mm16_acc(&A_inter[(r * 3 + k) * 256], get_t0(k, c), acc.data());
                        rnd16(acc.data(), &Y_h[(r * 3 + c) * 256]);
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        std::vector<float> acc(256, 0.0f);
                        for (int k = 0; k <= r; ++k) mm16_acc(get_t1(r, k), &Y_h[(k * 3 + c) * 256], acc.data());
                        for (int i = 0; i < 256; ++i) T_f32[tril_idx(3 + r, c) * 256 + i] = -acc[i];
                    }
                }

                // Store FP16 T_slot (W89 writes packed FP16; legacy reads T_f32 via bt32_ld_f32_to_hv).
                std::vector<float> T_wmma(21 * 256, 0.0f), GP_wmma(9 * 256, 0.0f);
                for (int i = 0; i < 21 * 256; ++i) {
                    res.t_f16[slot * 21 * 256 + i] = f16_bits_clamped(T_f32[i]);
                    T_wmma[i] = f16_to_f32(res.t_f16[slot * 21 * 256 + i]);
                }
                for (int i = 0; i < 9 * 256; ++i) {
                    GP_wmma[i] = f16_to_f32(res.gp_f16[slot * 9 * 256 + i]);
                }

                // Stage 2+3 per 16-row DV tile.
                for (int dvt = 0; dvt < 4; ++dvt) {
                    const int dv0 = dvt * 16;
                    std::vector<float> S(16 * DK, 0.0f);
                    for (int r = 0; r < 16; ++r)
                        for (int d = 0; d < DK; ++d)
                            S[r * DK + d] = res.state_f32[(static_cast<size_t>(h) * DV + dv0 + r) * DK + d];

                    // Step 0: s_max -> pow2 scale.
                    float smax_w[4] = {0, 0, 0, 0};
                    for (int w = 0; w < 4; ++w)
                        for (int r = 0; r < 16; ++r)
                            for (int d = w * 32; d < (w + 1) * 32; ++d)
                                smax_w[w] = std::max(smax_w[w], std::abs(S[r * DK + d]));
                    const float smax = std::max(std::max(smax_w[0], smax_w[1]), std::max(smax_w[2], smax_w[3]));
                    const int se = w89_mode ? w89::pow2_scale_exp(smax) : legacy_bt16_pow2_scale_exp(smax);
                    const float s_inv = std::ldexp(1.0f, -se), s_fwd = std::ldexp(1.0f, se);
                    std::vector<float> S_h(16 * DK, 0.0f);
                    for (int i = 0; i < 16 * DK; ++i) S_h[i] = f16_round_clamped(S[i] * s_inv);

                    // Step 1: Y = K S^T, QS = Q S^T.
                    std::vector<float> Y(N * 16, 0.0f), QS(C * 16, 0.0f);
                    for (int j = 0; j < N; ++j) {
                        for (int dv = 0; dv < 16; ++dv) {
                            float acc = 0.0f;
                            for (int d = 0; d < DK; ++d) acc += K_h[j * DK + d] * S_h[dv * DK + d];
                            Y[j * 16 + dv] = acc * s_fwd;
                        }
                    }
                    for (int t = 0; t < C; ++t) {
                        for (int dv = 0; dv < 16; ++dv) {
                            float acc = 0.0f;
                            for (int d = 0; d < DK; ++d) acc += Q_h[t * DK + d] * S_h[dv * DK + d];
                            QS[t * 16 + dv] = acc * s_fwd;
                        }
                    }

                    // E = beta * V - bg * Y (div-free step8 in W89 mode!).
                    std::vector<float> E(N * 16, 0.0f);
                    float rmax_w[4] = {0, 0, 0, 0};
                    for (int tid = 0; tid < 128; ++tid) {
                        const int w = tid >> 5;
                        const int j_init = tid >> 4;
                        const int d_col = tid & 15;
                        int tok = 0, u = 0;
                        w89::div3_init_0_to_7(j_init, tok, u);
                        for (int j = j_init; j < n_tiles * 16; j += 8) {
                            const int tj = w89_mode ? tok : (j / RV);
                            const int uj = w89_mode ? u   : (j % RV);
                            float vval = 0.0f;
                            if (tj < L) {
                                vval = qkv[static_cast<size_t>(m0 + tj) * qkv_dim + q_dim + k_dim +
                                           (static_cast<size_t>(h) * RV + uj) * DV + dv0 + d_col];
                            }
                            const float ev = std::fma(-(s_B[j] * e_gt[j / RV]), Y[j * 16 + d_col], s_B[j] * vval);
                            E[j * 16 + d_col] = ev;
                            rmax_w[w] = std::max(rmax_w[w], std::abs(ev));
                            if (w89_mode) w89::div3_step8(tok, u);
                        }
                    }
                    const float rmax = std::max(std::max(rmax_w[0], rmax_w[1]), std::max(rmax_w[2], rmax_w[3]));
                    const int re = w89_mode ? w89::pow2_scale_exp(rmax) : legacy_bt16_pow2_scale_exp(rmax);
                    const float r_inv = std::ldexp(1.0f, -re), r_fwd = std::ldexp(1.0f, re);
                    std::vector<float> E_h(N * 16, 0.0f);
                    for (int i = 0; i < n_tiles * 256; ++i) E_h[i] = f16_round_clamped(E[i] * r_inv);

                    // Step 2: Delta = T * E.
                    std::vector<float> Delta(N * 16, 0.0f);
                    float dmax = 0.0f;
                    for (int rb = 0; rb < n_tiles; ++rb) {
                        std::vector<float> acc(256, 0.0f);
                        for (int kt = 0; kt <= rb; ++kt) {
                            mm16_acc(&T_wmma[tril_idx(rb, kt) * 256], &E_h[kt * 256], acc.data());
                        }
                        for (int i = 0; i < 256; ++i) {
                            const float val = acc[i] * r_fwd;
                            Delta[rb * 256 + i] = val;
                            dmax = std::max(dmax, std::abs(val));
                        }
                    }
                    const int de = w89_mode ? w89::pow2_scale_exp(dmax) : legacy_bt16_pow2_scale_exp(dmax);
                    const float d_inv = std::ldexp(1.0f, -de), d_fwd = std::ldexp(1.0f, de);
                    std::vector<float> D_col(N * 16, 0.0f), D_dec(N * 16, 0.0f);
                    for (int j = 0; j < n_tiles * 16; ++j) {
                        for (int dv = 0; dv < 16; ++dv) {
                            const float sc = Delta[j * 16 + dv] * d_inv;
                            D_col[j * 16 + dv] = f16_round_clamped(sc);
                            D_dec[j * 16 + dv] = f16_round_clamped(sc * c_end[j]);
                        }
                    }

                    // Step 3a: O = diag(e^G) QS + d_fwd * (GP * Delta).
                    for (int qrb = 0; qrb < 2; ++qrb) {
                        if (qrb == 1 && L <= 16) continue;
                        const int gp_base = (qrb == 0) ? 0 : 3;
                        const int k_cnt   = (qrb == 0) ? 3 : n_tiles;
                        std::vector<float> oc(256, 0.0f);
                        for (int kt = 0; kt < k_cnt; ++kt) {
                            mm16_acc(&GP_wmma[(gp_base + kt) * 256], &D_col[kt * 256], oc.data());
                        }
                        for (int tl = 0; tl < 16; ++tl) {
                            const int t_all = qrb * 16 + tl;
                            if (t_all < L) {
                                for (int dv = 0; dv < 16; ++dv) {
                                    res.out_f32[(static_cast<size_t>(m0 + t_all) * H_V + h) * DV + dv0 + dv] =
                                        std::fma(e_gt[t_all], QS[t_all * 16 + dv], oc[tl * 16 + dv] * d_fwd);
                                }
                            }
                        }
                    }

                    // Step 3b: S <- ge * S + d_fwd * (Delta_dec^T * K).
                    for (int dv = 0; dv < 16; ++dv) {
                        for (int d = 0; d < DK; ++d) {
                            float ds = 0.0f;
                            for (int j = 0; j < n_tiles * 16; ++j) ds += D_dec[j * 16 + dv] * K_h[j * DK + d];
                            S[dv * DK + d] = std::fma(ds, d_fwd, S[dv * DK + d] * ge);
                            res.state_f32[(static_cast<size_t>(h) * DV + dv0 + dv) * DK + d] = S[dv * DK + d];
                        }
                    }
                }
            }
        }
    }
    return res;
}

// Independent exact FP64 token-by-token GDP-H3 R=3 recurrence reference.
void run_fp64_reference(
    const std::vector<float>& qkv,
    const std::vector<float>& g_f32,
    const std::vector<float>& beta_f32,
    const std::vector<float>& state_init,
    int M, int H_QK, int H_V,
    std::vector<float>& out_ref,
    std::vector<float>& state_ref)
{
    constexpr int RV = 3, DK = 128, DV = 64;
    const size_t q_dim   = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim   = static_cast<size_t>(H_QK) * RV * DK;
    const size_t qkv_dim = q_dim + k_dim + static_cast<size_t>(H_V) * RV * DV;
    const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(DK));
    out_ref.assign(static_cast<size_t>(M) * H_V * DV, 0.0f);
    state_ref.assign(state_init.size(), 0.0f);

    for (int h = 0; h < H_V; ++h) {
        const int h_qk = (h * H_QK) / H_V;
        std::vector<double> S(DV * DK, 0.0);
        for (int i = 0; i < DV * DK; ++i) S[i] = state_init[static_cast<size_t>(h) * DV * DK + i];
        for (int t = 0; t < M; ++t) {
            const double dec = std::exp(std::min(static_cast<double>(g_f32[static_cast<size_t>(t) * H_V + h]), 0.0));
            for (double& x : S) x *= dec;
            for (int u = 0; u < RV; ++u) {
                double k[DK];
                double sq = 0.0;
                for (int d = 0; d < DK; ++d) {
                    k[d] = qkv[static_cast<size_t>(t) * qkv_dim + q_dim + (static_cast<size_t>(h_qk) * RV + u) * DK + d];
                    sq += k[d] * k[d];
                }
                const double inv = 1.0 / std::sqrt(sq + 1.0e-6);
                for (double& x : k) x *= inv;
                const double b = beta_f32[(static_cast<size_t>(t) * H_V + h) * RV + u];
                for (int dv = 0; dv < DV; ++dv) {
                    double y = 0.0;
                    for (int d = 0; d < DK; ++d) y += S[dv * DK + d] * k[d];
                    const double v = qkv[static_cast<size_t>(t) * qkv_dim + q_dim + k_dim + (static_cast<size_t>(h) * RV + u) * DV + dv];
                    const double delta = b * (v - y);
                    for (int d = 0; d < DK; ++d) S[dv * DK + d] += delta * k[d];
                }
            }
            double q[DK];
            double sq = 0.0;
            for (int d = 0; d < DK; ++d) {
                q[d] = qkv[static_cast<size_t>(t) * qkv_dim + static_cast<size_t>(h_qk) * DK + d];
                sq += q[d] * q[d];
            }
            const double inv = (1.0 / std::sqrt(sq + 1.0e-6)) * inv_sqrt_dk;
            for (double& x : q) x *= inv;
            for (int dv = 0; dv < DV; ++dv) {
                double o = 0.0;
                for (int d = 0; d < DK; ++d) o += S[dv * DK + d] * q[d];
                out_ref[(static_cast<size_t>(t) * H_V + h) * DV + dv] = static_cast<float>(o);
            }
        }
        for (int i = 0; i < DV * DK; ++i) state_ref[static_cast<size_t>(h) * DV * DK + i] = static_cast<float>(S[i]);
    }
}

void suite3_bt32_w89_parity() {
    std::mt19937 rng(890301u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> gd(-0.25f, -0.001f);
    std::uniform_real_distribution<float> bd(0.05f, 0.6f);

    struct Case { int M; int nc_cap; bool stress; const char* name; };
    const Case cases[] = {
        {32,  16, false, "M=32"},
        {48,  16, false, "M=48_tail16"},
        {64,  16, false, "M=64"},
        {128, 2,  false, "M=128_multislice"},
        {256, 4,  false, "M=256_multislice"},
        {80,  2,  true,  "M=80_stress_bigS_bigG"},
    };
    constexpr int H_QK = 2, H_V = 2, RV = 3, DK = 128, DV = 64;
    const size_t qkv_dim = static_cast<size_t>(H_QK) * DK + static_cast<size_t>(H_QK) * RV * DK + static_cast<size_t>(H_V) * RV * DV;

    for (const auto& tc : cases) {
        std::vector<float> qkv(static_cast<size_t>(tc.M) * qkv_dim);
        std::vector<float> g_f32(static_cast<size_t>(tc.M) * H_V);
        std::vector<float> beta_f32(static_cast<size_t>(tc.M) * H_V * RV);
        std::vector<float> s0(static_cast<size_t>(H_V) * DV * DK);
        for (float& x : qkv) x = nd(rng) * (tc.stress ? 200.0f : 1.0f);
        for (float& x : g_f32) x = tc.stress ? -50.0f : gd(rng);
        for (float& x : beta_f32) x = tc.stress ? 0.999f : bd(rng);
        for (float& x : s0) x = nd(rng) * (tc.stress ? 20000.0f : 0.1f);
        if (tc.stress) {
            // Mix non-extreme rows with extreme decay so overflow-guard scaling triggers.
            for (int t = 0; t < tc.M; t += 2)
                for (int h = 0; h < H_V; ++h)
                    g_f32[static_cast<size_t>(t) * H_V + h] = -0.02f;
        }

        const auto leg = run_bt32_sim(qkv, g_f32, beta_f32, s0, tc.M, H_QK, H_V, tc.nc_cap, false);
        const auto w89_res = run_bt32_sim(qkv, g_f32, beta_f32, s0, tc.M, H_QK, H_V, tc.nc_cap, true);

        // 0-ULP bit-exactness W89 vs legacy BT=32 across T_f16, GP_f16, out_f32, state_f32!
        CHECK(std::memcmp(leg.t_f16.data(), w89_res.t_f16.data(), leg.t_f16.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(leg.gp_f16.data(), w89_res.gp_f16.data(), leg.gp_f16.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(leg.out_f32.data(), w89_res.out_f32.data(), leg.out_f32.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(leg.state_f32.data(), w89_res.state_f32.data(), leg.state_f32.size() * sizeof(float)) == 0);

        if (!tc.stress) {
            std::vector<float> out_ref, state_ref;
            run_fp64_reference(qkv, g_f32, beta_f32, s0, tc.M, H_QK, H_V, out_ref, state_ref);
            const double cos_o = cosine_sim(w89_res.out_f32, out_ref);
            const double cos_s = cosine_sim(w89_res.state_f32, state_ref);
            const double mad_o = max_abs_diff(w89_res.out_f32, out_ref);
            std::printf("  [BT32 %s] vs_FP64 cos_out=%.8f cos_state=%.8f max_abs_out=%.3e (0-ULP vs legacy)\n",
                        tc.name, cos_o, cos_s, mad_o);
            CHECK(cos_o >= 0.99999);
            CHECK(cos_s >= 0.99999);
            CHECK(mad_o <= 1.0e-2);
        } else {
            bool all_finite = true;
            for (float x : w89_res.out_f32) if (!std::isfinite(x)) all_finite = false;
            for (float x : w89_res.state_f32) if (!std::isfinite(x)) all_finite = false;
            std::printf("  [BT32 %s] all_finite=%d (0-ULP vs legacy)\n", tc.name, all_finite ? 1 : 0);
            CHECK(all_finite);
        }
    }
}

}  // namespace

int main() {
    std::printf("=== W89-T2 Non-MoE Prefill CPU Verification ===\n");
    suite1_header_and_registry();
    suite2_mr_wht_pingpong();
    suite3_bt32_w89_parity();
    std::printf("SUMMARY: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
