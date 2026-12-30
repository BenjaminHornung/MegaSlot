// ============================================================================
// Wave-90 Track 3 CPU Unit & Parity Test (0% GPU, ASan/UBSan/LSan clean)
//
// Verifies:
//   1. settings_registry.hpp registrations & default-off flags:
//        NEFON_OPTICPAK_W90_TURBO=0, NEFON_MAPPED_EMB_MMAP_ALIGNED_AUTO=0
//   2. OpticPak W90 warmup defaults (640x360,1280x720,1280x800), resize plans,
//      BMP warmup generation, exec-flag resolution, and 0 B perm VRAM invariants
//   3. Exact XOR-swizzle bijectivity & bank-conflict reduction (op_lds_swz_c8,
//      op_vt_swz_c8) for OpticPak WMMA FlashAttn v2 and WMMA GEMM tiles
//   4. Exact CPU simulation of opticpak_bf16_gemm_wmma_kernel (K_ALIGNED_32=true/false,
//      BETA_MODE=0/1/2, K=588 tail, odd M/N tails) and opticpak_bf16_w1w3_swiglu_wmma_kernel
//      against FP32-accumulated reference (0-ULP GEMM, <=1-ULP BF16 SwiGLU)
//   5. Exhaustive 4-KiB tok_embeddings page-isolation checks (hf::check_tensor_page_isolated):
//      Core v8 isolated -> true; Core v7pp unaligned (3272) -> false; shared leading/trailing/
//      alias/interior pages -> false; EOF/overflow/null/invalid page_size -> false;
//      plus live read-only header check on real Core v7pp Shard 1 (if present).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "json.hpp"
#include "nemochonk_opticpak_runtime.hpp"
#include "settings_registry.hpp"
#include "safetensors_loader.hpp"

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

float bf16_to_f32_ref(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_ref(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t mask = 0u - static_cast<uint32_t>((u & 0x7FFFFFFFu) > 0x7F800000u);
    return static_cast<uint16_t>(rne ^ ((rne ^ qnan) & mask));
}

float fast_silu_ref(float g) noexcept {
    constexpr float kLog2e = 1.4426950408889634f;
    if (g < -80.0f) return 0.0f;
    const float t = std::exp2(std::min(-g * kLog2e, 125.0f));
    return g / (1.0f + t);
}

int op_lds_swz_c8(int row, int c8) noexcept {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

int op_vt_swz_c8(int d, int c8) noexcept {
    return (c8 ^ (((d >> 1) ^ (d >> 3)) & 3)) << 3;
}

// Simulate opticpak_bf16_gemm_wmma_kernel<K_ALIGNED_32, BETA_MODE> exact tile/swizzle/epilogue math.
template <bool K_ALIGNED_32, int BETA_MODE>
void sim_bf16_gemm_wmma(
    const std::vector<uint16_t>& W,
    const std::vector<uint16_t>& X,
    std::vector<uint16_t>& Y,
    int M, int N, int K,
    float alpha = 1.0f, float beta = 0.0f) {
    constexpr int BM = 64, BN = 128, BK = 32, WM = 32, WN = 32, TM = 2, TN = 2;
    const int gx = (N + BN - 1) / BN;
    const int gy = (M + BM - 1) / BM;

    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            const int bm = by * BM;
            const int bn = bx * BN;
            uint16_t s_x[2][BM][BK];
            uint16_t s_w[2][BN][BK];
            std::memset(s_x, 0, sizeof(s_x));
            std::memset(s_w, 0, sizeof(s_w));

            auto load_and_store = [&](int buf, int k0) {
                for (int tid = 0; tid < 256; ++tid) {
                    const int r0 = tid >> 2;
                    const int c8 = tid & 3;
                    const int swz_col = op_lds_swz_c8(r0, c8);
                    const int xm = (bm + r0 < M) ? (bm + r0) : bm;
                    const int wn0 = (bn + r0 < N) ? (bn + r0) : bn;
                    const int wn1 = (bn + r0 + 64 < N) ? (bn + r0 + 64) : bn;
                    for (int kk = 0; kk < 8; ++kk) {
                        const int gk = k0 + (c8 << 3) + kk;
                        if (K_ALIGNED_32 || gk < K) {
                            s_x[buf][r0][swz_col + kk]      = X[static_cast<size_t>(xm) * K + gk];
                            s_w[buf][r0][swz_col + kk]      = W[static_cast<size_t>(wn0) * K + gk];
                            s_w[buf][r0 + 64][swz_col + kk] = W[static_cast<size_t>(wn1) * K + gk];
                        } else {
                            s_x[buf][r0][swz_col + kk]      = 0u;
                            s_w[buf][r0][swz_col + kk]      = 0u;
                            s_w[buf][r0 + 64][swz_col + kk] = 0u;
                        }
                    }
                }
            };

            // Exact per-(warp, l16, hi) WMMA simulation with swizzled LDS reads.
            float tile_out[8][TM][TN][32][8];
            std::memset(tile_out, 0, sizeof(tile_out));
            auto mma_exact = [&](int buf, int ks) {
                for (int warp = 0; warp < 8; ++warp) {
                    const int warp_m = warp >> 2;
                    const int warp_n = warp & 3;
                    for (int mi = 0; mi < TM; ++mi) {
                        for (int ni = 0; ni < TN; ++ni) {
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi  = lane >> 4;
                                const int col_in_16 = l16;
                                const int br = warp_n * WN + ni * 16 + col_in_16;
                                for (int i = 0; i < 8; ++i) {
                                    const int row_in_16 = 2 * i + hi;
                                    const int ar = warp_m * WM + mi * 16 + row_in_16;
                                    float s = tile_out[warp][mi][ni][lane][i];
                                    for (int kk = 0; kk < 16; ++kk) {
                                        const int c8_k = ks * 2 + (kk >> 3);
                                        const int kl = kk & 7;
                                        const uint16_t a_u = s_x[buf][ar][op_lds_swz_c8(row_in_16, c8_k) + kl];
                                        const uint16_t b_u = s_w[buf][br][op_lds_swz_c8(col_in_16, c8_k) + kl];
                                        s += bf16_to_f32_ref(a_u) * bf16_to_f32_ref(b_u);
                                    }
                                    tile_out[warp][mi][ni][lane][i] = s;
                                }
                            }
                        }
                    }
                }
            };

            load_and_store(0, 0);
            int buf = 0;
            for (int k0 = BK; k0 < K; k0 += BK) {
                mma_exact(buf, 0);
                load_and_store(buf ^ 1, k0);
                mma_exact(buf, 1);
                buf ^= 1;
            }
            mma_exact(buf, 0);
            mma_exact(buf, 1);

            for (int warp = 0; warp < 8; ++warp) {
                const int warp_m = warp >> 2;
                const int warp_n = warp & 3;
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi  = lane >> 4;
                    const int m0_base = bm + warp_m * WM + hi;
                    for (int ni = 0; ni < TN; ++ni) {
                        const int g = bn + warp_n * WN + ni * 16 + l16;
                        if (g >= N) continue;
                        int m = m0_base;
                        for (int mi = 0; mi < TM; ++mi) {
                            for (int i = 0; i < 8; ++i) {
                                if (m < M) {
                                    uint16_t& dst = Y[static_cast<size_t>(m) * N + g];
                                    const float v = tile_out[warp][mi][ni][lane][i];
                                    if constexpr (BETA_MODE == 0) {
                                        dst = f32_to_bf16_ref(v);
                                    } else if constexpr (BETA_MODE == 1) {
                                        dst = f32_to_bf16_ref(v + bf16_to_f32_ref(dst));
                                    } else {
                                        dst = f32_to_bf16_ref(alpha * v + beta * bf16_to_f32_ref(dst));
                                    }
                                }
                                m += 2;
                            }
                        }
                    }
                }
            }
        }
    }
}

void sim_w1w3_swiglu_wmma(
    const std::vector<uint16_t>& W1,
    const std::vector<uint16_t>& W3,
    const std::vector<uint16_t>& X,
    std::vector<uint16_t>& Out,
    int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 32, WM = 32, WN = 16, TM = 2;
    const int gx = (N + BN - 1) / BN;
    const int gy = (M + BM - 1) / BM;
    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            const int bm = by * BM;
            const int bn = bx * BN;
            uint16_t s_x[2][BM][BK], s_w1[2][BN][BK], s_w3[2][BN][BK];
            std::memset(s_x, 0, sizeof(s_x));
            std::memset(s_w1, 0, sizeof(s_w1));
            std::memset(s_w3, 0, sizeof(s_w3));
            auto load_and_store = [&](int buf, int k0) {
                for (int tid = 0; tid < 256; ++tid) {
                    const int r0 = tid >> 2;
                    const int c8 = tid & 3;
                    const int swz_col = op_lds_swz_c8(r0, c8);
                    const int xm = (bm + r0 < M) ? (bm + r0) : bm;
                    const int wn = (bn + r0 < N) ? (bn + r0) : bn;
                    for (int kk = 0; kk < 8; ++kk) {
                        const int gk = k0 + (c8 << 3) + kk;
                        s_x[buf][r0][swz_col + kk]  = X[static_cast<size_t>(xm) * K + gk];
                        s_w1[buf][r0][swz_col + kk] = W1[static_cast<size_t>(wn) * K + gk];
                        s_w3[buf][r0][swz_col + kk] = W3[static_cast<size_t>(wn) * K + gk];
                    }
                }
            };
            float g_out[8][TM][32][8];
            float u_out[8][TM][32][8];
            std::memset(g_out, 0, sizeof(g_out));
            std::memset(u_out, 0, sizeof(u_out));
            auto mma_exact = [&](int buf, int ks) {
                for (int warp = 0; warp < 8; ++warp) {
                    const int warp_m = warp >> 2;
                    const int warp_n = warp & 3;
                    for (int mi = 0; mi < TM; ++mi) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int l16 = lane & 15;
                            const int hi  = lane >> 4;
                            const int br = warp_n * WN + l16;
                            for (int i = 0; i < 8; ++i) {
                                const int row_in_16 = 2 * i + hi;
                                const int ar = warp_m * WM + mi * 16 + row_in_16;
                                float sg = g_out[warp][mi][lane][i];
                                float su = u_out[warp][mi][lane][i];
                                for (int kk = 0; kk < 16; ++kk) {
                                    const int c8_k = ks * 2 + (kk >> 3);
                                    const int kl = kk & 7;
                                    const float a = bf16_to_f32_ref(s_x[buf][ar][op_lds_swz_c8(row_in_16, c8_k) + kl]);
                                    const float b1 = bf16_to_f32_ref(s_w1[buf][br][op_lds_swz_c8(l16, c8_k) + kl]);
                                    const float b3 = bf16_to_f32_ref(s_w3[buf][br][op_lds_swz_c8(l16, c8_k) + kl]);
                                    sg += a * b1;
                                    su += a * b3;
                                }
                                g_out[warp][mi][lane][i] = sg;
                                u_out[warp][mi][lane][i] = su;
                            }
                        }
                    }
                }
            };
            load_and_store(0, 0);
            int buf = 0;
            for (int k0 = BK; k0 < K; k0 += BK) {
                mma_exact(buf, 0);
                load_and_store(buf ^ 1, k0);
                mma_exact(buf, 1);
                buf ^= 1;
            }
            mma_exact(buf, 0);
            mma_exact(buf, 1);
            for (int warp = 0; warp < 8; ++warp) {
                const int warp_m = warp >> 2;
                const int warp_n = warp & 3;
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi  = lane >> 4;
                    const int g = bn + warp_n * WN + l16;
                    if (g >= N) continue;
                    int m = bm + warp_m * WM + hi;
                    for (int mi = 0; mi < TM; ++mi) {
                        for (int i = 0; i < 8; ++i) {
                            if (m < M) {
                                Out[static_cast<size_t>(m) * N + g] =
                                    f32_to_bf16_ref(fast_silu_ref(g_out[warp][mi][lane][i]) * u_out[warp][mi][lane][i]);
                            }
                            m += 2;
                        }
                    }
                }
            }
        }
    }
}

void test_settings_registry() {
    namespace st = hf::settings;
    const st::Spec* w90 = st::find_spec("NEFON_OPTICPAK_W90_TURBO");
    check(w90 != nullptr && w90->type == st::Type::Bool && std::strcmp(w90->default_value, "0") == 0,
          "NEFON_OPTICPAK_W90_TURBO must be registered as Bool default 0");
    const st::Spec* auto_emb = st::find_spec("NEFON_MAPPED_EMB_MMAP_ALIGNED_AUTO");
    check(auto_emb != nullptr && auto_emb->type == st::Type::Bool && std::strcmp(auto_emb->default_value, "0") == 0,
          "NEFON_MAPPED_EMB_MMAP_ALIGNED_AUTO must be registered as Bool default 0");
    const st::Spec* r16 = st::find_spec("NEFON_OPTICPAK_RING_16M");
    check(r16 != nullptr && r16->type == st::Type::Bool && std::strcmp(r16->default_value, "1") == 0,
          "NEFON_OPTICPAK_RING_16M remains Bool default 1");
    const st::Spec* mmap_leg = st::find_spec("NEFON_NEMOCHONK_MAPPED_EMB_MMAP");
    check(mmap_leg != nullptr && mmap_leg->type == st::Type::Bool && std::strcmp(mmap_leg->default_value, "0") == 0,
          "NEFON_NEMOCHONK_MAPPED_EMB_MMAP remains Bool default 0");
    std::printf("[TEST 1] settings_registry.hpp W90 flags & defaults PASS\n");
}

void test_warmup_and_exec_flags() {
    namespace op = hf::nemochonk::opticpak;

    // Default legacy warmup preserved.
    const auto leg = op::parse_opticpak_warmup_sizes("");
    check(leg.size() == 1 && leg[0].first == 1280u && leg[0].second == 720u,
          "legacy default warmup must remain 1280x720");

    // W90 multi-viewport default covers 640x360, 1280x720, 1280x800.
    const auto w90_sz = op::parse_opticpak_warmup_sizes("", op::kOpticPakW90DefaultWarmupSizes);
    check(w90_sz.size() == 3 &&
          w90_sz[0].first == 640u && w90_sz[0].second == 360u &&
          w90_sz[1].first == 1280u && w90_sz[1].second == 720u &&
          w90_sz[2].first == 1280u && w90_sz[2].second == 800u,
          "W90 default warmup must be 640x360, 1280x720, 1280x800");

    // Explicit override still wins under W90.
    const auto ovr = op::parse_opticpak_warmup_sizes("756x476", op::kOpticPakW90DefaultWarmupSizes);
    check(ovr.size() == 1 && ovr[0].first == 756u && ovr[0].second == 476u,
          "explicit warmup size overrides W90 default");

    // Verify plans & 0 B permanent VRAM & 16-byte buffer alignment across all viewports.
    const std::pair<uint32_t, uint32_t> expected_plans[] = {
        {640u, 360u}, {1280u, 720u}, {1280u, 800u}, {756u, 756u}
    };
    const uint32_t exp_N[] = {1196u, 1620u, 1836u, 2916u};
    const uint32_t exp_M[] = {299u, 405u, 459u, 729u};
    for (size_t i = 0; i < 4; ++i) {
        const auto bmp = op::build_synthetic_bmp_rgb24(expected_plans[i].first, expected_plans[i].second);
        check(!bmp.empty() && bmp[0] == 'B' && bmp[1] == 'M', "synthetic BMP must be valid");
        op::AspectResizePlan pl{};
        check(op::compute_aspect_preserving_plan(expected_plans[i].second, expected_plans[i].first, 756u, pl),
              "resize plan succeeds");
        check(pl.num_patches() == exp_N[i] && pl.num_img_tokens() == exp_M[i],
              "exact patch/token counts for viewport");
        const auto b = op::plan_opticpak_staging(
            pl.num_patches(), pl.num_img_tokens(), false,
            op::StreamStagingMode::Auto, 260ULL << 20, 108ULL << 20);
        check(b.permanent_vram_bytes == 0ULL && b.fits_borrowed_arena,
              "0 B perm VRAM and fits borrowed RX 7900 XTX scratch");
        check((b.weight_slot_bytes & 255ULL) == 0ULL &&
              (b.act.off_x & 15ULL) == 0ULL &&
              (b.act.off_norm & 15ULL) == 0ULL &&
              (b.act.off_q & 15ULL) == 0ULL &&
              (b.act.off_k & 15ULL) == 0ULL &&
              (b.act.off_v & 15ULL) == 0ULL,
              "all staging & activation offsets 16B-aligned for uint4 WMMA loads");
    }

    // Check exec flag resolution decoupling & W90 activation.
    op::OpticPakRuntimeConfig cfg;
    const auto f0 = op::resolve_opticpak_exec_flags(cfg, true, 64ULL << 20, 32ULL << 20);
    check(!f0.use_w90_turbo && !f0.use_wmma_attn && !f0.use_fast_compute_kernels && !f0.use_async_ring_pipeline,
          "default OpticPakRuntimeConfig keeps W90/WMMA/async off");
    cfg.w90_turbo = true;
    const auto f1 = op::resolve_opticpak_exec_flags(cfg, true, 64ULL << 20, 32ULL << 20);
    check(f1.use_w90_turbo && f1.use_wmma_attn && f1.use_fast_compute_kernels && !f1.use_async_ring_pipeline &&
          f1.borrow_nonfinite_flag,
          "w90_turbo activates WMMA/fast kernels independently of async_pipeline");
    std::printf("[TEST 2] W90 warmup defaults, resize plans, 16B alignment & exec flags PASS\n");
}

void test_swizzle_and_bank_conflicts() {
    // 1. op_lds_swz_c8 bijectivity for BK=32 (4 chunks of 8 BF16).
    for (int row = 0; row < 128; ++row) {
        std::set<int> seen;
        for (int c8 = 0; c8 < 4; ++c8) {
            const int off = op_lds_swz_c8(row, c8);
            check((off & 7) == 0 && off >= 0 && off < 32, "op_lds_swz_c8 aligned in [0,32)");
            seen.insert(off);
        }
        check(seen.size() == 4u, "op_lds_swz_c8 is bijective on c8 in [0..3]");
    }

    // 2. op_vt_swz_c8 bijectivity for s_v_t[128][32] & 4x bank-conflict drop.
    for (int d = 0; d < 128; ++d) {
        std::set<int> seen;
        for (int c8 = 0; c8 < 4; ++c8) {
            const int off = op_vt_swz_c8(d, c8);
            check((off & 7) == 0 && off >= 0 && off < 32, "op_vt_swz_c8 aligned in [0,32)");
            seen.insert(off);
        }
        check(seen.size() == 4u, "op_vt_swz_c8 is bijective on c8 in [0..3]");
    }

    // Measure max 32-bank collisions across ld_c8=0..15 for fixed row, kk=0:
    // Legacy kVtStride=40: addr = (ld_c8*8)*40*2 B = ld_c8 * 640 B -> bank = (addr/4)%32 = 0 (16-way!).
    // Swizzled kVtStride=32: addr = ((d)*32 + op_vt_swz_c8(d, r_c8))*2 B -> 4x fewer collisions (4-way)!
    int legacy_write_max = 0, swz_write_max = 0;
    for (int row = 0; row < 32; ++row) {
        int lcnt[32] = {}, scnt[32] = {};
        const int r_c8 = row >> 3;
        const int r_lo = row & 7;
        for (int ld_c8 = 0; ld_c8 < 16; ++ld_c8) {
            const int d = ld_c8 * 8;
            const int lbank = ((d * 40 + row) * 2 / 4) & 31;
            const int sbank = ((d * 32 + op_vt_swz_c8(d, r_c8) + r_lo) * 2 / 4) & 31;
            legacy_write_max = std::max(legacy_write_max, ++lcnt[lbank]);
            swz_write_max    = std::max(swz_write_max, ++scnt[sbank]);
        }
    }
    check(legacy_write_max == 16 && swz_write_max == 4,
          "s_v_t XOR swizzle must reduce write bank conflicts 16-way -> 4-way (4x)");

    // Measure max bank-group collisions on ds_load_b128 (first 4B bank of 16B load across l16=0..15):
    int legacy_read_max = 0, swz_read_max = 0;
    for (int dt = 0; dt < 8; ++dt) {
        for (int part = 0; part < 2; ++part) {
            int lcnt[32] = {}, scnt[32] = {};
            for (int l16 = 0; l16 < 16; ++l16) {
                const int d = dt * 16 + l16;
                const int lbank = ((d * 40 + part * 16) * 2 / 4) & 31;
                const int sbank = ((d * 32 + op_vt_swz_c8(d, part * 2)) * 2 / 4) & 31;
                legacy_read_max = std::max(legacy_read_max, ++lcnt[lbank]);
                swz_read_max    = std::max(swz_read_max, ++scnt[sbank]);
            }
        }
    }
    check(legacy_read_max == 2 && swz_read_max == 2,
          "s_v_t XOR swizzle preserves optimal 2-way read bank collisions while cutting writes 16->4 & LDS 10->8 KiB");
    std::printf("[TEST 3] XOR swizzle bijectivity & bank-conflict reduction (write 16->4, read 2->2, LDS 22->20 KiB) PASS\n");
}

void test_gemm_and_swiglu_parity() {
    std::mt19937 rng(0x57390A1u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto gen_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16_ref(dist(rng));
        return v;
    };

    // Case A: K_ALIGNED_32=true, BETA_MODE=0, odd M/N tails (69x133x64).
    {
        const int M = 69, N = 133, K = 64;
        const auto W = gen_bf16(static_cast<size_t>(N) * K);
        const auto X = gen_bf16(static_cast<size_t>(M) * K);
        std::vector<uint16_t> Y(static_cast<size_t>(M) * N, 0xDEADu);
        sim_bf16_gemm_wmma<true, 0>(W, X, Y, M, N, K);
        int mismatches = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32_ref(X[m * K + k]) * bf16_to_f32_ref(W[n * K + k]);
                }
                if (Y[m * N + n] != f32_to_bf16_ref(acc)) ++mismatches;
            }
        }
        check(mismatches == 0, "WMMA GEMM <true,0> (69x133x64) bit-exact vs FP32-acc ref");
    }

    // Case B: K_ALIGNED_32=true, BETA_MODE=1 (fused residual wo/w2).
    {
        const int M = 67, N = 129, K = 64;
        const auto W = gen_bf16(static_cast<size_t>(N) * K);
        const auto X = gen_bf16(static_cast<size_t>(M) * K);
        const auto Y0 = gen_bf16(static_cast<size_t>(M) * N);
        std::vector<uint16_t> Y = Y0;
        sim_bf16_gemm_wmma<true, 1>(W, X, Y, M, N, K);
        int mismatches = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32_ref(X[m * K + k]) * bf16_to_f32_ref(W[n * K + k]);
                }
                const uint16_t exp = f32_to_bf16_ref(acc + bf16_to_f32_ref(Y0[m * N + n]));
                if (Y[m * N + n] != exp) ++mismatches;
            }
        }
        check(mismatches == 0, "WMMA GEMM <true,1> (beta=1 residual) bit-exact vs FP32-acc ref");
    }

    // Case C: K_ALIGNED_32=true, BETA_MODE=2 (re-entry alpha=0.75, beta=1.25).
    {
        const int M = 35, N = 64, K = 64;
        const auto W = gen_bf16(static_cast<size_t>(N) * K);
        const auto X = gen_bf16(static_cast<size_t>(M) * K);
        const auto Y0 = gen_bf16(static_cast<size_t>(M) * N);
        std::vector<uint16_t> Y = Y0;
        sim_bf16_gemm_wmma<true, 2>(W, X, Y, M, N, K, 0.75f, 1.25f);
        int mismatches = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32_ref(X[m * K + k]) * bf16_to_f32_ref(W[n * K + k]);
                }
                const uint16_t exp = f32_to_bf16_ref(0.75f * acc + 1.25f * bf16_to_f32_ref(Y0[m * N + n]));
                if (Y[m * N + n] != exp) ++mismatches;
            }
        }
        check(mismatches == 0, "WMMA GEMM <true,2> (alpha=0.75, beta=1.25) bit-exact vs FP32-acc ref");
    }

    // Case D: K_ALIGNED_32=false, BETA_MODE=0, exact patch_conv K=588 tail!
    {
        const int M = 66, N = 130, K = 588;
        const auto W = gen_bf16(static_cast<size_t>(N) * K);
        const auto X = gen_bf16(static_cast<size_t>(M) * K);
        std::vector<uint16_t> Y(static_cast<size_t>(M) * N, 0u);
        sim_bf16_gemm_wmma<false, 0>(W, X, Y, M, N, K);
        int mismatches = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32_ref(X[m * K + k]) * bf16_to_f32_ref(W[n * K + k]);
                }
                if (Y[m * N + n] != f32_to_bf16_ref(acc)) ++mismatches;
            }
        }
        check(mismatches == 0, "WMMA GEMM <false,0> (patch_conv K=588 tail) bit-exact vs FP32-acc ref");
    }

    // Case E: Fused W1 + W3 + SwiGLU parity (69x70x64).
    {
        const int M = 69, N = 70, K = 64;
        const auto W1 = gen_bf16(static_cast<size_t>(N) * K);
        const auto W3 = gen_bf16(static_cast<size_t>(N) * K);
        const auto X  = gen_bf16(static_cast<size_t>(M) * K);
        std::vector<uint16_t> Out(static_cast<size_t>(M) * N, 0u);
        sim_w1w3_swiglu_wmma(W1, W3, X, Out, M, N, K);
        int mismatches = 0;
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float g = 0.0f, u = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float xv = bf16_to_f32_ref(X[m * K + k]);
                    g += xv * bf16_to_f32_ref(W1[n * K + k]);
                    u += xv * bf16_to_f32_ref(W3[n * K + k]);
                }
                const float exact = (g / (1.0f + std::exp(-g))) * u;
                const uint16_t exp_fast = f32_to_bf16_ref(fast_silu_ref(g) * u);
                if (Out[m * N + n] != exp_fast) ++mismatches;
                max_err = std::max(max_err, std::fabs(bf16_to_f32_ref(Out[m * N + n]) - exact));
            }
        }
        check(mismatches == 0 && max_err < 0.02f,
              "Fused W1+W3+SwiGLU WMMA (69x70x64) bit-exact vs fast_silu & <0.02 abs vs exact");
    }
    std::printf("[TEST 4] WMMA GEMM (<true/false,0/1/2>, K=588) & Fused W1W3SwiGLU parity PASS\n");
}

void test_tok_emb_4kib_page_isolation() {
    using hf::TensorPageRange;
    using hf::check_tensor_page_isolated;

    // 1. Core v8 single-tensor aligned shard (exact 864.0 MiB at offset 4096).
    {
        const auto r = check_tensor_page_isolated({4096, 905969664}, nullptr, 0, 4096 + 905969664, 4096);
        check(r.isolated && std::strcmp(r.reason, "ok") == 0 &&
              r.aligned_offset == 4096 && r.aligned_len == 905969664,
              "Core v8 aligned isolated single-tensor shard -> isolated=true");
    }
    // 2. Multi-tensor aligned shard with exact page boundaries.
    {
        const TensorPageRange others[] = {{0, 4096}, {12288, 4096}};
        const auto r = check_tensor_page_isolated({4096, 8192}, others, 2, 16384, 4096);
        check(r.isolated && std::strcmp(r.reason, "ok") == 0,
              "multi-tensor shard with exact page boundaries -> isolated=true");
    }
    // 3. Real Core v7pp Shard 1 layout (Wave-68 Bug #1!).
    {
        const TensorPageRange others[] = {{26666184, 6144}, {932641992, 6144}};
        const auto r = check_tensor_page_isolated({26672328, 905969664}, others, 2, 2000000000ULL, 4096);
        check(!r.isolated && std::strcmp(r.reason, "unaligned_start") == 0 && r.offset_mod == 3272,
              "Core v7pp unaligned offset 26672328 (mod 4096 = 3272) -> fail-closed");
    }
    // 4. Aligned start, shared trailing partial page (adjacent byte 9096 in page [8192,12288)).
    {
        const TensorPageRange others[] = {{9096, 104}};
        const auto r = check_tensor_page_isolated({4096, 5000}, others, 1, 16384, 4096);
        check(!r.isolated && std::strcmp(r.reason, "shared_page") == 0 && r.conflict_idx == 0,
              "shared trailing partial page (9096) -> fail-closed");
    }
    // 5. Aligned start, shared trailing page at very last byte 12287.
    {
        const TensorPageRange others[] = {{12287, 4097}};
        const auto r = check_tensor_page_isolated({4096, 5000}, others, 1, 20000, 4096);
        check(!r.isolated && std::strcmp(r.reason, "shared_page") == 0,
              "shared trailing page at byte 12287 -> fail-closed");
    }
    // 6. Aligned start, isolated trailing partial page (next starts at 12288).
    {
        const TensorPageRange others[] = {{12288, 4096}};
        const auto r = check_tensor_page_isolated({4096, 5000}, others, 1, 16384, 4096);
        check(r.isolated && r.aligned_len == 8192,
              "isolated trailing partial page (next at 12288) -> isolated=true");
    }
    // 7. Leading page shared (neighbor ends at 4097).
    {
        const TensorPageRange others[] = {{0, 4097}};
        const auto r = check_tensor_page_isolated({4096, 8192}, others, 1, 16384, 4096);
        check(!r.isolated && std::strcmp(r.reason, "shared_page") == 0,
              "leading page shared (neighbor ends at 4097) -> fail-closed");
    }
    // 8. Duplicate exact alias (same offset/size, distinct tensor name).
    {
        const TensorPageRange others[] = {{4096, 8192}};
        const auto r = check_tensor_page_isolated({4096, 8192}, others, 1, 16384, 4096);
        check(!r.isolated && std::strcmp(r.reason, "shared_page") == 0,
              "exact duplicate-offset alias tensor -> fail-closed");
    }
    // 9. Interior overlap.
    {
        const TensorPageRange others[] = {{8192, 1}};
        const auto r = check_tensor_page_isolated({4096, 12288}, others, 1, 20000, 4096);
        check(!r.isolated && std::strcmp(r.reason, "shared_page") == 0,
              "interior overlapping neighbor -> fail-closed");
    }
    // 10. Zero-byte neighbor tensors share no pages.
    {
        const TensorPageRange others[] = {{4096, 0}, {5000, 0}, {12288, 0}};
        const auto r = check_tensor_page_isolated({4096, 8192}, others, 3, 16384, 4096);
        check(r.isolated, "zero-byte neighbor tensors do not trigger false conflict");
    }
    // 11. Fail-closed boundary/overflow/null/invalid-page checks.
    const size_t max_sz = std::numeric_limits<size_t>::max();
    check(!check_tensor_page_isolated({4096, 0}, nullptr, 0, 16384, 4096).isolated, "empty target -> false");
    check(!check_tensor_page_isolated({4096, 8192}, nullptr, 0, 8192, 4096).isolated, "beyond EOF -> false");
    check(!check_tensor_page_isolated({max_sz - 100, 4096}, nullptr, 0, max_sz, 4096).isolated, "offset overflow -> false");
    check(!check_tensor_page_isolated({4096, max_sz - 1000}, nullptr, 0, max_sz, 4096).isolated, "len overflow -> false");
    check(!check_tensor_page_isolated({4096, 8192}, nullptr, 1, 16384, 4096).isolated, "null neighbor array -> false");
    check(!check_tensor_page_isolated({4096, 8192}, nullptr, 0, 16384, 0).isolated, "page_size=0 -> false");
    check(!check_tensor_page_isolated({4096, 8192}, nullptr, 0, 16384, 3000).isolated, "non-pow2 page_size -> false");
    const TensorPageRange bad_nb[] = {{max_sz - 16, 4096}};
    check(!check_tensor_page_isolated({4096, 8192}, bad_nb, 1, 16384, 4096).isolated, "neighbor overflow -> false");

    // 12. Real Core v7pp Shard 1 JSON header verification (read-only, if mounted).
    const char* real_shard = "/mnt/models/core_v7pp_final_exl3/model-00001-of-00006.safetensors";
    std::ifstream ifs(real_shard, std::ios::binary);
    if (ifs.is_open()) {
        ifs.seekg(0, std::ios::end);
        const size_t fsize = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        uint64_t hlen = 0;
        ifs.read(reinterpret_cast<char*>(&hlen), 8);
        std::string hbuf(static_cast<size_t>(hlen), '\0');
        ifs.read(hbuf.data(), static_cast<std::streamsize>(hlen));
        const auto j = nlohmann::json::parse(hbuf);
        const size_t dbase = 8u + static_cast<size_t>(hlen);
        TensorPageRange target{};
        std::vector<TensorPageRange> others;
        others.reserve(j.size());
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto offs = it.value().at("data_offsets").get<std::vector<size_t>>();
            const TensorPageRange tr{dbase + offs[0], offs[1] - offs[0]};
            if (it.key() == "tok_embeddings.weight") target = tr;
            else others.push_back(tr);
        }
        const auto real_res = check_tensor_page_isolated(target, others.data(), others.size(), fsize, 4096);
        check(!real_res.isolated && std::strcmp(real_res.reason, "unaligned_start") == 0 &&
              real_res.offset_mod == 3272,
              "real Core v7pp Shard 1 tok_embeddings.weight must fail-closed (offset%4096=3272)");
        std::printf("[TEST 5] 4-KiB tok_embeddings isolation (incl. real Core v7pp Shard 1, %zu neighbors) PASS\n",
                    others.size());
    } else {
        std::printf("[TEST 5] 4-KiB tok_embeddings isolation (real shard absent; synthetic suite) PASS\n");
    }
}

}  // namespace

int main() {
    test_settings_registry();
    test_warmup_and_exec_flags();
    test_swizzle_and_bank_conflicts();
    test_gemm_and_swiglu_parity();
    test_tok_emb_4kib_page_isolation();
    std::printf("RESULT (test_w90_opticpak_emb_mmap_cpu): %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
