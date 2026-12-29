// Wave-73 Track 2 CPU Verification (0% GPU):
//   1. NEFON_EXL3_KGRID_FULLWAVE full-wave k_grid selection + Patch J tail-fusion invariant.
//   2. GDP-H3 H3Stage::Full vs PrepareQK + HalfDV + gate_and_norm bit-exact math equivalence.
//   3. nemochonk_router_topk_w32_e512_fast_kernel vs legacy warp-32 kernel bit-exact equivalence
//      (including VEC4/scalar, bias_on_logits, exact ties, -0.0f/+0.0f, NaN/-Inf/+-FLT_MAX,
//       TAU=0.85 & min_k=4, draft rows, and topk_renorm_full={false,true}).
#include "graph_tail_fusion.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
static long g_checks = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            if (++g_fail <= 30) {                                              \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);               \
                std::printf(__VA_ARGS__);                                      \
                std::printf("\n");                                             \
            }                                                                  \
        }                                                                      \
    } while (0)

static bool f32_bits_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// ============================================================================
// 1. Mirror of moe_trellis_verify.cu k_grid selection + Patch J invariant
// ============================================================================
static int pick_exl3_kblk_divisor(
    int base_ctas, int k_blocks, int target_ctas, int max_kg, bool no_overshoot = false) {
    if (base_ctas >= target_ctas || k_blocks <= 1 || max_kg <= 1) return 1;
    const int cap = std::min(k_blocks, max_kg);
    const int want = std::min(cap, (target_ctas + base_ctas - 1) / base_ctas);
    int best_ge = -1, best_le = 1;
    for (int d = 1; d <= cap; ++d) {
        if (k_blocks % d != 0) continue;
        if (d <= want) best_le = d;
        if (d >= want && best_ge < 0) best_ge = d;
    }
    if (!no_overshoot && best_ge > 0 && best_ge * 2 <= want * 3) return best_ge;
    return best_le;
}

static int exl3_apply_kgrid_fullwave(
    int k_grid, int base_ctas, int k_blocks, int M, bool fused_reduce,
    int max_kg_mem, int env_target_override, int nw_cta, size_t smem_cap, int fullwave_mode) {
    if (fullwave_mode <= 0 || env_target_override > 0) return k_grid;
    if (!fused_reduce || nw_cta != 8 || base_ctas != 24 || k_blocks < 8 || k_grid != 6) return k_grid;
    const auto fits_smem = [&](int kg) {
        if (smem_cap == 0) return true;
        const size_t sx = static_cast<size_t>(M) * static_cast<size_t>((k_blocks / kg) << 7) * sizeof(uint16_t);
        return sx <= smem_cap;
    };
    if ((k_blocks % 8) == 0 && 8 <= max_kg_mem && fits_smem(8)) {
        return 8;
    }
    if (fullwave_mode >= 2 && k_blocks == 12 && 4 <= max_kg_mem && fits_smem(4)) {
        return 4;
    }
    if ((k_blocks % 12) == 0 && 12 <= max_kg_mem && fits_smem(12)) {
        return 12;
    }
    return k_grid;
}

static int exl3_pick_fused_sk_kgrid_96cu(
    int base_ctas, int k_blocks, int M, bool fused_reduce, int max_kg_mem,
    int env_target_override, int nw_cta, size_t smem_cap, int fullwave_mode,
    bool m1_small_nw4 = true) {
    const auto hip_target = [](int def_t, int mult) {
        return std::min(def_t, std::max(64, 96 * mult));
    };
    if (fused_reduce && nw_cta < 8) {
        const int base8 = base_ctas / (8 / nw_cta);
        const bool small_or_short = (base8 <= 12) || (k_blocks <= 12);
        const int target_ctas = (env_target_override > 0)
            ? env_target_override
            : (small_or_short ? hip_target(256, 2) : hip_target(384, 4));
        const int wave_kg_cap = (k_blocks >= 4) ? (k_blocks / 2) : k_blocks;
        return pick_exl3_kblk_divisor(
            base_ctas, k_blocks, target_ctas, std::min({32, max_kg_mem, wave_kg_cap}),
            env_target_override <= 0);
    }
    const bool favor_deeper_k =
        fused_reduce &&
        ((M == 1 && base_ctas <= 36 && k_blocks <= 32) ||
         (M > 1 && base_ctas <= 24 && k_blocks <= 24));
    const int target_ctas = (env_target_override > 0)
        ? env_target_override
        : (favor_deeper_k ? hip_target(256, 2) : hip_target(576, 6));
    const int wave_kg_cap = (fused_reduce && k_blocks >= 12)
        ? ((k_blocks >= 16 && base_ctas >= 24 && base_ctas <= 36 && M == 1)
               ? (k_blocks / 4)
               : ((k_blocks == 12 && base_ctas <= 24 && M == 1 && m1_small_nw4)
                      ? k_blocks
                      : (k_blocks / 2)))
        : 32;
    const int kg = pick_exl3_kblk_divisor(
        base_ctas, k_blocks, target_ctas, std::min({32, max_kg_mem, wave_kg_cap}));
    return exl3_apply_kgrid_fullwave(
        kg, base_ctas, k_blocks, M, fused_reduce, max_kg_mem,
        env_target_override, nw_cta, smem_cap, fullwave_mode);
}

static void test_kgrid_fullwave_and_patch_j() {
    // Mode 0: exact legacy behavior on 96-CU RX 7900 XTX
    for (int M : {2, 3, 4}) {
        // GDP W_o: N=3072 (base_ctas=24), K=1536 (k_blocks=12)
        CHECK(exl3_pick_fused_sk_kgrid_96cu(24, 12, M, true, 341, 0, 8, 16384, 0) == 6,
              "legacy M=%d K=1536 -> 6 (144 CTAs)", M);
        // N=3072, K=3072 (k_blocks=24) already hits 8 (192 CTAs)
        CHECK(exl3_pick_fused_sk_kgrid_96cu(24, 24, M, true, 341, 0, 8, 16384, 0) == 8,
              "legacy M=%d K=3072 -> 8 (192 CTAs)", M);
        // routed_up: N=3072, K=768 (k_blocks=6)
        CHECK(exl3_pick_fused_sk_kgrid_96cu(24, 6, M, true, 32, 0, 8, 16384, 0) == 6,
              "legacy M=%d K=768 -> 6 (144 CTAs)", M);
    }
    // M=1 silicon-proven path for N=3072, K=1536 already picks 12 (288 CTAs = 3 full waves)
    CHECK(exl3_pick_fused_sk_kgrid_96cu(24, 12, 1, true, 341, 0, 8, 32768, 0) == 12,
          "legacy M=1 K=1536 -> 12");

    // Mode 1: full-wave lift on N=3072 (exact divisors of k_blocks, 0 tail on 96 CUs!)
    for (int M : {2, 3, 4}) {
        const int kg1536 = exl3_pick_fused_sk_kgrid_96cu(24, 12, M, true, 341, 0, 8, 16384, 1);
        CHECK(kg1536 == 12, "mode1 M=%d K=1536 -> 12 (288 CTAs = 3.00w), got %d", M, kg1536);
        CHECK((12 % kg1536) == 0 && (24 * kg1536) % 96 == 0, "mode1 K=1536 exact divisor & full wave");

        const int kg3072 = exl3_pick_fused_sk_kgrid_96cu(24, 24, M, true, 341, 0, 8, 16384, 1);
        CHECK(kg3072 == 8, "mode1 M=%d K=3072 -> 8 (192 CTAs = 2.00w), got %d", M, kg3072);

        // routed_up K=768 (k_blocks=6 < 8) untouched
        CHECK(exl3_pick_fused_sk_kgrid_96cu(24, 6, M, true, 32, 0, 8, 16384, 1) == 6,
              "mode1 M=%d K=768 stays 6", M);
    }

    // Direct exl3_apply_kgrid_fullwave checks: 6 -> 8 for k_blocks % 8 == 0
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, true, 32, 0, 8, 16384, 1) == 8, "lift 6->8 (kb=24)");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 16, 4, true, 32, 0, 8, 16384, 1) == 8, "lift 6->8 (kb=16)");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 8, 4, true, 32, 0, 8, 16384, 1) == 8, "lift 6->8 (kb=8)");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 6, 4, true, 32, 0, 8, 16384, 1) == 6, "keep 6 (kb=6 < 8)");
    // Scratch cap guards
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, true, 7, 0, 8, 16384, 1) == 6, "cap max_kg_mem=7 blocks 8");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 12, 4, true, 11, 0, 8, 16384, 1) == 6, "cap max_kg_mem=11 blocks 12");
    // Mode 2: 96-CTA (1 full wave) option for kb=12, respecting smem_cap
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 12, 4, true, 341, 0, 8, 16384, 2) == 4, "mode2 kb=12 -> 4 (96 CTAs)");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 12, 4, true, 341, 0, 8, 2048, 2) == 12, "mode2 smem_cap=2048 skips 4 -> 12");
    // Guards: non-N=3072, nw_cta!=8, !fused_reduce, env_target_override>0, mode=0
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, true, 32, 0, 8, 16384, 0) == 6, "mode=0 no-op");
    CHECK(exl3_apply_kgrid_fullwave(6, 16, 24, 4, true, 32, 0, 8, 16384, 1) == 6, "base_ctas!=24 no-op");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, true, 32, 0, 4, 16384, 1) == 6, "nw_cta!=8 no-op");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, false, 32, 0, 8, 16384, 1) == 6, "!fused_reduce no-op");
    CHECK(exl3_apply_kgrid_fullwave(6, 24, 24, 4, true, 32, 144, 8, 16384, 1) == 6, "env override no-op");

    // Patch J tail-fusion compatibility check (exact signature & total_blocks == 24)
    using namespace hf::any_order;
    const std::string kProj =
        "void hf::exl3_splitk_f32_lds_kernel<4, 8, true, false, true, true, false, false, 4>"
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
        "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, hf::WideResTail)";
    const Signature sig = parse_signature(kProj);
    CHECK(tail_role(kProj, sig) == TailRole::Producer, "Patch J still recognizes W_o producer");
    float dummy_y[4] = {};
    const void* y_ptr = dummy_y;
    int M = 4, K = 1536, N = 3072, kg = 12;
    const void* no_stop = nullptr;
    void* args[17] = {};
    args[ProducerArgs::y_f32] = &y_ptr;
    args[ProducerArgs::M] = &M;
    args[ProducerArgs::N] = &N;
    args[ProducerArgs::d_early_stop] = &no_stop;
    const TailInfo ti = tail_info(TailRole::Producer, args);
    CHECK(ti.role == TailRole::Producer && ti.rows == 4 && ti.blocks == 24,
          "Patch J TailInfo blocks=24 independent of k_grid=%d", kg);
    (void)K;
}

// ============================================================================
// 2. GDP-H3 H3Stage::Full vs PrepareQK + HalfDV + gate_and_norm equivalence
// ============================================================================
static float silu_safe(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return x;
    return x / (1.0f + std::exp(-x));
}
static float sigmoid_safe(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(-x));
}
static float softplus_safe(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}
static float apply_gdp_cder_f32(float g, float ratio) {
    return (ratio < 1.0f && g < -1e-4f) ? (g * ratio) : g;
}

struct GdpState {
    std::vector<float> conv;
    std::vector<float> ssm;
    std::vector<float> pre_conv;
    std::vector<float> pre_ssm;
    std::vector<float> out;
};

static bool h3_use_split(int mode, int M, bool has_qkv_tmp_aligned) {
    const bool force_full = (mode == 1 && M >= 2 && M <= 4) || (mode >= 2 && M >= 1 && M <= 8);
    return !force_full && has_qkv_tmp_aligned;
}

static void run_h3_stage(
    int stage, // 0=Full, 1=PrepareQK, 2=HalfDV
    bool multi_slot,
    const std::vector<float>& qkv_raw, std::vector<float>& qk_tmp,
    const std::vector<float>& conv_w, std::vector<float>& conv_state,
    const std::vector<float>& decay_raw, const std::vector<float>& beta_raw,
    const std::vector<float>& a_log, const std::vector<float>& dt_bias,
    bool has_lb, float lb, float decay_shift, float cder_ratio,
    std::vector<float>& ssm_state, std::vector<float>& out_f32,
    int M, int H_V, int R, int cur_slot, int ring_slots,
    const std::vector<float>* z_gate, const std::vector<float>* o_norm_w, float norm_eps,
    const std::vector<int>* slot_ids,
    std::vector<float>* d_pre_conv, std::vector<float>* d_pre_ssm) {
    constexpr int DK = 128, DV = 64;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    const size_t q_dim = size_t(H_V) * DK;
    const size_t k_dim = size_t(H_V) * R * DK;
    const size_t v_dim = size_t(H_V) * R * DV;
    const size_t C = q_dim + k_dim + v_dim;
    const size_t conv_stride = C * 3;
    const size_t ssm_stride = size_t(H_V) * DV * DK;
    const bool prep = (stage == 1);
    const bool split = (stage == 2);
    const int n_halves = split ? 2 : 1;

    for (int h = 0; h < H_V; ++h) {
        for (int dv_half = 0; dv_half < n_halves; ++dv_half) {
            const int r_begin = split ? dv_half * 32 : 0;
            const int r_end = split ? r_begin + 32 : DV;
            const int c_base_slot = (!multi_slot && ring_slots > 1) ? cur_slot : 0;
            std::vector<float> s_reg(size_t(DV) * DK, 0.0f);
            std::vector<float> qk_hist(size_t(R + 1) * DK * 3, 0.0f);
            std::vector<float> v_hist(size_t(R) * size_t(r_end - r_begin) * 3, 0.0f);
            if (!multi_slot) {
                if (!prep) {
                    for (int r = r_begin; r < r_end; ++r) {
                        std::memcpy(&s_reg[size_t(r) * DK],
                                    &ssm_state[size_t(c_base_slot) * ssm_stride + (size_t(h) * DV + r) * DK],
                                    DK * sizeof(float));
                    }
                }
                if (!split) {
                    for (int u = 0; u <= R; ++u) {
                        const int ch0 = (u == 0) ? h * DK : int(q_dim) + (h * R + u - 1) * DK;
                        std::memcpy(&qk_hist[size_t(u) * DK * 3],
                                    &conv_state[size_t(c_base_slot) * conv_stride + size_t(ch0) * 3],
                                    DK * 3 * sizeof(float));
                    }
                }
                if (!prep) {
                    for (int u = 0; u < R; ++u) {
                        for (int d = r_begin; d < r_end; ++d) {
                            const int vc = int(q_dim + k_dim) + (h * R + u) * DV + d;
                            std::memcpy(&v_hist[size_t(u * (r_end - r_begin) + (d - r_begin)) * 3],
                                        &conv_state[size_t(c_base_slot) * conv_stride + size_t(vc) * 3],
                                        3 * sizeof(float));
                        }
                    }
                }
            }

            auto flush_to = [&](std::vector<float>* cd, std::vector<float>* sd, int sl) {
                if (cd && !split) {
                    for (int u = 0; u <= R; ++u) {
                        const int ch0 = (u == 0) ? h * DK : int(q_dim) + (h * R + u - 1) * DK;
                        std::memcpy(&(*cd)[size_t(sl) * conv_stride + size_t(ch0) * 3],
                                    &qk_hist[size_t(u) * DK * 3], DK * 3 * sizeof(float));
                    }
                }
                if (cd && !prep) {
                    for (int u = 0; u < R; ++u) {
                        for (int d = r_begin; d < r_end; ++d) {
                            const int vc = int(q_dim + k_dim) + (h * R + u) * DV + d;
                            std::memcpy(&(*cd)[size_t(sl) * conv_stride + size_t(vc) * 3],
                                        &v_hist[size_t(u * (r_end - r_begin) + (d - r_begin)) * 3],
                                        3 * sizeof(float));
                        }
                    }
                }
                if (sd && !prep) {
                    for (int r = r_begin; r < r_end; ++r) {
                        std::memcpy(&(*sd)[size_t(sl) * ssm_stride + (size_t(h) * DV + r) * DK],
                                    &s_reg[size_t(r) * DK], DK * sizeof(float));
                    }
                }
            };

            auto load_from = [&](int sl) {
                if (!prep) {
                    for (int r = r_begin; r < r_end; ++r) {
                        std::memcpy(&s_reg[size_t(r) * DK],
                                    &ssm_state[size_t(sl) * ssm_stride + (size_t(h) * DV + r) * DK],
                                    DK * sizeof(float));
                    }
                }
                if (!split) {
                    for (int u = 0; u <= R; ++u) {
                        const int ch0 = (u == 0) ? h * DK : int(q_dim) + (h * R + u - 1) * DK;
                        std::memcpy(&qk_hist[size_t(u) * DK * 3],
                                    &conv_state[size_t(sl) * conv_stride + size_t(ch0) * 3],
                                    DK * 3 * sizeof(float));
                    }
                }
                if (!prep) {
                    for (int u = 0; u < R; ++u) {
                        for (int d = r_begin; d < r_end; ++d) {
                            const int vc = int(q_dim + k_dim) + (h * R + u) * DV + d;
                            std::memcpy(&v_hist[size_t(u * (r_end - r_begin) + (d - r_begin)) * 3],
                                        &conv_state[size_t(sl) * conv_stride + size_t(vc) * 3],
                                        3 * sizeof(float));
                        }
                    }
                }
            };

            if (!multi_slot && d_pre_conv && d_pre_ssm) {
                flush_to(d_pre_conv, d_pre_ssm, 0);
            }

            int prev_slot = -1;
            for (int m = 0; m < M; ++m) {
                if (multi_slot) {
                    const int sm = (*slot_ids)[size_t(m)];
                    if (sm != prev_slot) {
                        if (prev_slot >= 0) flush_to(&conv_state, &ssm_state, prev_slot);
                        prev_slot = sm;
                        if (sm >= 0) load_from(sm);
                    }
                    if (sm < 0) continue;
                }

                std::vector<float> s_q(DK, 0.0f);
                std::vector<float> s_k(size_t(R) * DK, 0.0f);
                std::vector<float> s_v(size_t(R) * DV, 0.0f);
                const int dst_slot = (!multi_slot && ring_slots > 1) ? ((cur_slot + m) % ring_slots) : -1;

                if (!split) {
                    for (int u = 0; u <= R; ++u) {
                        const int ch0 = (u == 0) ? h * DK : int(q_dim) + (h * R + u - 1) * DK;
                        std::vector<float> y(DK);
                        float sq = 0.0f;
                        for (int d = 0; d < DK; ++d) {
                            const int c = ch0 + d;
                            const float x = qkv_raw[size_t(m) * C + c];
                            float* hh = &qk_hist[size_t(u) * DK * 3 + d * 3];
                            const float* ww = &conv_w[size_t(c) * 4];
                            const float v = silu_safe(std::fma(ww[0], hh[0], std::fma(ww[1], hh[1], std::fma(ww[2], hh[2], ww[3] * x))));
                            y[d] = v;
                            sq += v * v;
                            hh[0] = hh[1]; hh[1] = hh[2]; hh[2] = x;
                        }
                        if (dst_slot >= 0) {
                            std::memcpy(&conv_state[size_t(dst_slot) * conv_stride + size_t(ch0) * 3],
                                        &qk_hist[size_t(u) * DK * 3], DK * 3 * sizeof(float));
                        }
                        float inv = 1.0f / std::sqrt(sq + 1e-6f);
                        if (u == 0) inv *= INV_SQRT_DK;
                        for (int d = 0; d < DK; ++d) {
                            const float yn = y[d] * inv;
                            if (prep) qk_tmp[size_t(m) * C + ch0 + d] = yn;
                            else if (u == 0) s_q[d] = yn;
                            else s_k[size_t(u - 1) * DK + d] = yn;
                        }
                    }
                }
                if (prep) continue;
                if (split) {
                    std::memcpy(s_q.data(), &qk_tmp[size_t(m) * C + h * DK], DK * sizeof(float));
                    for (int u = 0; u < R; ++u) {
                        const size_t ch0 = q_dim + (size_t(h) * R + u) * DK;
                        std::memcpy(&s_k[size_t(u) * DK], &qk_tmp[size_t(m) * C + ch0], DK * sizeof(float));
                    }
                }

                for (int u = 0; u < R; ++u) {
                    for (int d = r_begin; d < r_end; ++d) {
                        const int vc = int(q_dim + k_dim) + (h * R + u) * DV + d;
                        const float x = qkv_raw[size_t(m) * C + vc];
                        float* hh = &v_hist[size_t(u * (r_end - r_begin) + (d - r_begin)) * 3];
                        const float* ww = &conv_w[size_t(vc) * 4];
                        s_v[size_t(u) * DV + d] = silu_safe(std::fma(ww[0], hh[0], std::fma(ww[1], hh[1], std::fma(ww[2], hh[2], ww[3] * x))));
                        hh[0] = hh[1]; hh[1] = hh[2]; hh[2] = x;
                        if (dst_slot >= 0) {
                            std::memcpy(&conv_state[size_t(dst_slot) * conv_stride + size_t(vc) * 3], hh, 3 * sizeof(float));
                        }
                    }
                }

                const float raw = decay_raw[size_t(m) * H_V + h] + dt_bias[h];
                float g = -std::exp(a_log[h]) * softplus_safe(raw);
                if (has_lb) g = std::fmax(g, lb);
                if (decay_shift != 0.0f) g = std::fmin(g + decay_shift, 0.0f);
                g = apply_gdp_cder_f32(g, cder_ratio);
                const float ge = std::exp(g);

                for (int r = r_begin; r < r_end; ++r) {
                    float* sr = &s_reg[size_t(r) * DK];
                    for (int d = 0; d < DK; ++d) sr[d] *= ge;
                    for (int u = 0; u < R; ++u) {
                        const float bu = sigmoid_safe(beta_raw[(size_t(m) * H_V + h) * R + u]);
                        float p = 0.0f;
                        for (int d = 0; d < DK; ++d) p = std::fma(sr[d], s_k[size_t(u) * DK + d], p);
                        const float dv = bu * (s_v[size_t(u) * DV + r] - p);
                        for (int d = 0; d < DK; ++d) sr[d] = std::fma(dv, s_k[size_t(u) * DK + d], sr[d]);
                    }
                    float op = 0.0f;
                    for (int d = 0; d < DK; ++d) op = std::fma(sr[d], s_q[d], op);
                    out_f32[(size_t(m) * H_V + h) * DV + r] = op;
                    if (dst_slot >= 0) {
                        std::memcpy(&ssm_state[size_t(dst_slot) * ssm_stride + (size_t(h) * DV + r) * DK],
                                    sr, DK * sizeof(float));
                    }
                }

                if (!split && z_gate != nullptr) {
                    const size_t base = (size_t(m) * H_V + h) * DV;
                    float sq = 0.0f;
                    std::vector<float> zv(DV);
                    for (int d = 0; d < DV; ++d) {
                        zv[d] = out_f32[base + d] * silu_safe((*z_gate)[base + d]);
                        sq += zv[d] * zv[d];
                    }
                    const float inv_n = 1.0f / std::sqrt(sq / float(DV) + norm_eps);
                    for (int d = 0; d < DV; ++d) {
                        const float nw = o_norm_w ? (*o_norm_w)[size_t(h) * DV + d] : 1.0f;
                        out_f32[base + d] = zv[d] * inv_n * nw;
                    }
                }
            }

            if (multi_slot) {
                if (prev_slot >= 0) flush_to(&conv_state, &ssm_state, prev_slot);
            } else if (ring_slots <= 1) {
                flush_to(&conv_state, &ssm_state, 0);
            }
        }
    }
}

static void run_gate_norm(
    std::vector<float>& out, const std::vector<float>& z_gate,
    const std::vector<float>* o_norm_w, int M, int H_V, float eps,
    const std::vector<int>* slot_ids) {
    constexpr int DV = 64;
    for (int m = 0; m < M; ++m) {
        if (slot_ids && (*slot_ids)[size_t(m)] < 0) continue;
        for (int h = 0; h < H_V; ++h) {
            const size_t base = (size_t(m) * H_V + h) * DV;
            float sq = 0.0f;
            std::vector<float> zv(DV);
            for (int d = 0; d < DV; ++d) {
                zv[d] = out[base + d] * silu_safe(z_gate[base + d]);
                sq += zv[d] * zv[d];
            }
            const float inv = 1.0f / std::sqrt(sq / float(DV) + eps);
            for (int d = 0; d < DV; ++d) {
                const float nw = o_norm_w ? (*o_norm_w)[size_t(h) * DV + d] : 1.0f;
                out[base + d] = zv[d] * inv * nw;
            }
        }
    }
}

static void test_h3_full_verify_equivalence() {
    // Dispatch gating checks
    CHECK(h3_use_split(0, 1, true) && h3_use_split(0, 4, true) && h3_use_split(0, 8, true), "mode 0 keeps split");
    CHECK(h3_use_split(1, 1, true) && !h3_use_split(1, 2, true) && !h3_use_split(1, 3, true) && !h3_use_split(1, 4, true) && h3_use_split(1, 5, true),
          "mode 1 forces Full only for M in [2,4]");
    CHECK(!h3_use_split(2, 1, true) && !h3_use_split(2, 4, true) && !h3_use_split(2, 8, true),
          "mode 2 forces Full for M in [1,8]");
    CHECK(!h3_use_split(0, 4, false), "null/unaligned qkv_tmp always uses Full");

    std::mt19937 rng(7302);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    constexpr int H_V = 4, DK = 128, DV = 64;

    for (int R : {1, 3, 8}) {
        for (int M : {1, 2, 3, 4}) {
            for (int cfg = 0; cfg < 4; ++cfg) {
                const bool multi_slot = (cfg == 3);
                const bool with_z = (cfg != 1);
                const bool with_onorm = (cfg == 0 || cfg == 3);
                const int ring_slots = multi_slot ? 3 : ((cfg == 2) ? 1 : 6);
                const int cur_slot = multi_slot ? 0 : (cfg == 0 ? 4 : 0); // tests ring wraparound

                const size_t C = size_t(H_V) * DK + size_t(H_V) * R * DK + size_t(H_V) * R * DV;
                const size_t conv_stride = C * 3;
                const size_t ssm_stride = size_t(H_V) * DV * DK;

                std::vector<float> qkv_raw(size_t(M) * C);
                std::vector<float> conv_w(C * 4);
                std::vector<float> decay_raw(size_t(M) * H_V);
                std::vector<float> beta_raw(size_t(M) * H_V * R);
                std::vector<float> a_log(H_V), dt_bias(H_V), z_gate(size_t(M) * H_V * DV), o_norm_w(size_t(H_V) * DV);
                for (float& v : qkv_raw) v = dist(rng);
                for (float& v : conv_w) v = dist(rng) * 0.25f;
                for (float& v : decay_raw) v = dist(rng);
                for (float& v : beta_raw) v = dist(rng);
                for (float& v : a_log) v = dist(rng) * 0.5f;
                for (float& v : dt_bias) v = dist(rng) * 0.2f;
                for (float& v : z_gate) v = dist(rng);
                for (float& v : o_norm_w) v = 0.5f + std::fabs(dist(rng));

                std::vector<int> slot_ids(M);
                if (multi_slot) {
                    for (int m = 0; m < M; ++m) slot_ids[size_t(m)] = (m == 1 && M >= 3) ? -1 : (m % 2);
                }

                GdpState full_st, split_st;
                full_st.conv.resize(size_t(ring_slots) * conv_stride);
                full_st.ssm.resize(size_t(ring_slots) * ssm_stride);
                for (float& v : full_st.conv) v = dist(rng) * 0.2f;
                for (float& v : full_st.ssm) v = dist(rng) * 0.1f;
                full_st.pre_conv.assign(conv_stride, -99.0f);
                full_st.pre_ssm.assign(ssm_stride, -99.0f);
                full_st.out.assign(size_t(M) * H_V * DV, -77.0f);
                split_st = full_st;

                std::vector<float> qk_tmp = qkv_raw; // tests raw QKV aliasing
                run_h3_stage(
                    0, multi_slot, qkv_raw, qk_tmp, conv_w, full_st.conv,
                    decay_raw, beta_raw, a_log, dt_bias, true, -2.0f, -0.05f, 0.9f,
                    full_st.ssm, full_st.out, M, H_V, R, cur_slot, ring_slots,
                    with_z ? &z_gate : nullptr, with_onorm ? &o_norm_w : nullptr, 1e-6f,
                    multi_slot ? &slot_ids : nullptr,
                    multi_slot ? nullptr : &full_st.pre_conv,
                    multi_slot ? nullptr : &full_st.pre_ssm);

                run_h3_stage(
                    1, multi_slot, qkv_raw, qk_tmp, conv_w, split_st.conv,
                    decay_raw, beta_raw, a_log, dt_bias, true, -2.0f, -0.05f, 0.9f,
                    split_st.ssm, split_st.out, M, H_V, R, cur_slot, ring_slots,
                    with_z ? &z_gate : nullptr, with_onorm ? &o_norm_w : nullptr, 1e-6f,
                    multi_slot ? &slot_ids : nullptr,
                    multi_slot ? nullptr : &split_st.pre_conv,
                    multi_slot ? nullptr : &split_st.pre_ssm);
                run_h3_stage(
                    2, multi_slot, qkv_raw, qk_tmp, conv_w, split_st.conv,
                    decay_raw, beta_raw, a_log, dt_bias, true, -2.0f, -0.05f, 0.9f,
                    split_st.ssm, split_st.out, M, H_V, R, cur_slot, ring_slots,
                    with_z ? &z_gate : nullptr, with_onorm ? &o_norm_w : nullptr, 1e-6f,
                    multi_slot ? &slot_ids : nullptr,
                    multi_slot ? nullptr : &split_st.pre_conv,
                    multi_slot ? nullptr : &split_st.pre_ssm);
                if (with_z) {
                    run_gate_norm(split_st.out, z_gate, with_onorm ? &o_norm_w : nullptr,
                                  M, H_V, 1e-6f, multi_slot ? &slot_ids : nullptr);
                }

                CHECK(full_st.out.size() == split_st.out.size(), "H3 out size");
                for (size_t i = 0; i < full_st.out.size(); ++i) {
                    CHECK(f32_bits_eq(full_st.out[i], split_st.out[i]),
                          "H3 out mismatch R=%d M=%d cfg=%d i=%zu full=%g split=%g",
                          R, M, cfg, i, full_st.out[i], split_st.out[i]);
                }
                for (size_t i = 0; i < full_st.conv.size(); ++i) {
                    CHECK(f32_bits_eq(full_st.conv[i], split_st.conv[i]),
                          "H3 conv mismatch R=%d M=%d cfg=%d i=%zu", R, M, cfg, i);
                }
                for (size_t i = 0; i < full_st.ssm.size(); ++i) {
                    CHECK(f32_bits_eq(full_st.ssm[i], split_st.ssm[i]),
                          "H3 ssm mismatch R=%d M=%d cfg=%d i=%zu", R, M, cfg, i);
                }
                for (size_t i = 0; i < full_st.pre_conv.size(); ++i) {
                    CHECK(f32_bits_eq(full_st.pre_conv[i], split_st.pre_conv[i]),
                          "H3 pre_conv mismatch R=%d M=%d cfg=%d i=%zu", R, M, cfg, i);
                }
                for (size_t i = 0; i < full_st.pre_ssm.size(); ++i) {
                    CHECK(f32_bits_eq(full_st.pre_ssm[i], split_st.pre_ssm[i]),
                          "H3 pre_ssm mismatch R=%d M=%d cfg=%d i=%zu", R, M, cfg, i);
                }
            }
        }
    }
}

// ============================================================================
// 3. Router top-k w32 legacy vs fast bit-exact simulation (all 32 lanes)
// ============================================================================
static uint32_t float_as_u32(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static uint32_t router_float_order_key(float v) {
    if (std::isnan(v) || v < -FLT_MAX) return 0u;
    uint32_t u = float_as_u32(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static int ctz32(uint32_t mask) {
    if (mask == 0u) return -1;
    return __builtin_ffs(static_cast<int>(mask)) - 1;
}

static void run_router_legacy(
    const float* router_logits, const float* router_biases, bool bias_on_logits,
    float routed_scale, int32_t* topk_ids, float* topk_weights,
    int M, int num_experts, int top_k, bool kdown,
    float topk_tau, int topk_min_k, float topk_tau_draft, int topk_min_k_draft,
    bool topk_renorm_full) {
    for (int m = 0; m < M; ++m) {
        const float* row = router_logits + size_t(m) * size_t(num_experts);
        float sc[32][16];
        float sel[32][16];
        for (int lane = 0; lane < 32; ++lane) {
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                if (e < num_experts) {
                    const float b = router_biases ? router_biases[e] : 0.0f;
                    if (bias_on_logits) {
                        const float s = sigmoid_safe(row[e] + b);
                        sc[lane][j] = s;
                        sel[lane][j] = s;
                    } else {
                        const float s = sigmoid_safe(row[e]);
                        sc[lane][j] = s;
                        sel[lane][j] = s + b;
                    }
                } else {
                    sc[lane][j] = 0.0f;
                    sel[lane][j] = -FLT_MAX;
                }
            }
        }
        int32_t* ids_dst = topk_ids + size_t(m) * size_t(top_k);
        float* w_dst = topk_weights + size_t(m) * size_t(top_k);
        float sum_w = 0.0f;
        const int eff_k = std::min(top_k, num_experts);
        for (int k = 0; k < eff_k; ++k) {
            float bv[32], bs[32];
            int be[32];
            for (int lane = 0; lane < 32; ++lane) {
                bv[lane] = -FLT_MAX;
                be[lane] = num_experts;
                bs[lane] = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int e = lane + j * 32;
                    if (e < num_experts && (sel[lane][j] > bv[lane] || (sel[lane][j] == bv[lane] && e < be[lane]))) {
                        bv[lane] = sel[lane][j];
                        be[lane] = e;
                        bs[lane] = sc[lane][j];
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float nbv[32], nbs[32];
                int nbe[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int src = lane ^ off;
                    if (bv[src] > bv[lane] || (bv[src] == bv[lane] && be[src] < be[lane])) {
                        nbv[lane] = bv[src]; nbe[lane] = be[src]; nbs[lane] = bs[src];
                    } else {
                        nbv[lane] = bv[lane]; nbe[lane] = be[lane]; nbs[lane] = bs[lane];
                    }
                }
                std::memcpy(bv, nbv, sizeof(bv));
                std::memcpy(be, nbe, sizeof(be));
                std::memcpy(bs, nbs, sizeof(bs));
            }
            ids_dst[k] = be[0];
            w_dst[k] = bs[0];
            sum_w += bs[0];
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 16; ++j) {
                    if (lane + j * 32 == be[lane]) sel[lane][j] = -FLT_MAX;
                }
            }
        }
        if (kdown) {
            const bool is_draft = (m > 0) && (topk_tau_draft < 0.9999f);
            const float eff_tau = is_draft ? topk_tau_draft : topk_tau;
            const int eff_min_k = is_draft ? topk_min_k_draft : topk_min_k;
            if (eff_tau < 0.9999f) {
                for (int i = 1; i < eff_k; ++i) {
                    const float wi = w_dst[i];
                    const int32_t ei = ids_dst[i];
                    int j = i - 1;
                    while (j >= 0) {
                        const float wj = w_dst[j];
                        const int32_t ej = ids_dst[j];
                        if (wj < wi || (wj == wi && ej > ei)) {
                            w_dst[j + 1] = wj;
                            ids_dst[j + 1] = ej;
                            --j;
                        } else {
                            break;
                        }
                    }
                    w_dst[j + 1] = wi;
                    ids_dst[j + 1] = ei;
                }
                sum_w = 0.0f;
                for (int k = 0; k < eff_k; ++k) sum_w += w_dst[k];
                const int min_k = std::min(std::max(eff_min_k, 1), eff_k);
                int k_keep = eff_k;
                float kept_sum = sum_w;
                if (sum_w > 0.0f) {
                    float cum = 0.0f;
                    for (int k = 0; k < eff_k; ++k) {
                        cum += w_dst[k];
                        if (k + 1 >= min_k && (cum / sum_w) >= eff_tau) {
                            k_keep = k + 1;
                            kept_sum = cum;
                            break;
                        }
                    }
                }
                const float den = topk_renorm_full ? sum_w : kept_sum;
                const float norm = routed_scale / std::fmax(den, 1e-20f);
                for (int k = 0; k < k_keep; ++k) w_dst[k] *= norm;
                for (int k = k_keep; k < top_k; ++k) { ids_dst[k] = -1; w_dst[k] = 0.0f; }
                continue;
            }
        }
        const float norm = routed_scale / std::fmax(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) w_dst[k] *= norm;
        for (int k = eff_k; k < top_k; ++k) { ids_dst[k] = 0; w_dst[k] = 0.0f; }
    }
}

static void run_router_fast(
    const float* router_logits, const float* router_biases, bool bias_on_logits,
    float routed_scale, int32_t* topk_ids, float* topk_weights,
    int M, int num_experts, int top_k, bool kdown, bool vec4,
    float topk_tau, int topk_min_k, float topk_tau_draft, int topk_min_k_draft,
    bool topk_renorm_full) {
    for (int m = 0; m < M; ++m) {
        const float* row = router_logits + size_t(m) * size_t(num_experts);
        auto e_at = [vec4](int lane, int j) {
            return vec4 ? ((j >> 2) * 128 + (lane << 2) + (j & 3)) : (lane + j * 32);
        };
        float sc[32][16];
        uint32_t sel_key[32][16];
        for (int lane = 0; lane < 32; ++lane) {
            if (vec4) {
                for (int g = 0; g < 4; ++g) {
                    const int base_e = g * 128 + (lane << 2);
                    for (int c = 0; c < 4; ++c) {
                        const int j = g * 4 + c;
                        const float b = router_biases ? router_biases[base_e + c] : 0.0f;
                        if (bias_on_logits) {
                            const float s = sigmoid_safe(row[base_e + c] + b);
                            sc[lane][j] = s;
                            sel_key[lane][j] = router_float_order_key(s);
                        } else {
                            const float s = sigmoid_safe(row[base_e + c]);
                            sc[lane][j] = s;
                            sel_key[lane][j] = router_float_order_key(s + b);
                        }
                    }
                }
            } else {
                for (int j = 0; j < 16; ++j) {
                    const int e = lane + j * 32;
                    if (e < num_experts) {
                        const float b = router_biases ? router_biases[e] : 0.0f;
                        if (bias_on_logits) {
                            const float s = sigmoid_safe(row[e] + b);
                            sc[lane][j] = s;
                            sel_key[lane][j] = router_float_order_key(s);
                        } else {
                            const float s = sigmoid_safe(row[e]);
                            sc[lane][j] = s;
                            sel_key[lane][j] = router_float_order_key(s + b);
                        }
                    } else {
                        sc[lane][j] = 0.0f;
                        sel_key[lane][j] = 0u;
                    }
                }
            }
        }
        uint64_t lpack[32] = {};
        float lbs[32] = {};
        int lbj[32];
        for (int lane = 0; lane < 32; ++lane) {
            lbj[lane] = -1;
            for (int j = 0; j < 16; ++j) {
                const uint32_t kj = sel_key[lane][j];
                if (kj != 0u) {
                    const uint32_t inv_e = 0xFFFFFFFFu - uint32_t(e_at(lane, j));
                    const uint64_t pj = (uint64_t(kj) << 32) | inv_e;
                    if (pj > lpack[lane]) { lpack[lane] = pj; lbs[lane] = sc[lane][j]; lbj[lane] = j; }
                }
            }
        }
        const int eff_k = std::min(top_k, num_experts);
        int32_t my_e[32] = {};
        float my_s[32] = {};
        float sum_sel_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            uint32_t b_hi[32], b_lo[32];
            for (int lane = 0; lane < 32; ++lane) {
                b_hi[lane] = uint32_t(lpack[lane] >> 32);
                b_lo[lane] = uint32_t(lpack[lane]);
            }
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t nh[32], nl[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int s = lane ^ off;
                    if (b_hi[s] > b_hi[lane] || (b_hi[s] == b_hi[lane] && b_lo[s] > b_lo[lane])) {
                        nh[lane] = b_hi[s]; nl[lane] = b_lo[s];
                    } else {
                        nh[lane] = b_hi[lane]; nl[lane] = b_lo[lane];
                    }
                }
                std::memcpy(b_hi, nh, sizeof(b_hi));
                std::memcpy(b_lo, nl, sizeof(b_lo));
            }
            const uint64_t best_pack = (uint64_t(b_hi[0]) << 32) | b_lo[0];
            uint32_t ballot = 0u;
            for (int lane = 0; lane < 32; ++lane) {
                if (lpack[lane] == best_pack) ballot |= (1u << lane);
            }
            const int win_lane = (best_pack != 0ULL) ? ctz32(ballot) : -1;
            const float bs = (win_lane >= 0) ? lbs[win_lane] : 0.0f;
            const int32_t be = (win_lane >= 0) ? int32_t(0xFFFFFFFFu - b_lo[0]) : num_experts;
            my_e[k] = be;
            my_s[k] = bs;
            sum_sel_w += bs;
            if (k + 1 < eff_k && win_lane >= 0) {
                sel_key[win_lane][lbj[win_lane]] = 0u;
                uint64_t np = 0ULL;
                float ns = 0.0f;
                int nj = -1;
                for (int j = 0; j < 16; ++j) {
                    const uint32_t kj = sel_key[win_lane][j];
                    if (kj != 0u) {
                        const uint32_t inv_e = 0xFFFFFFFFu - uint32_t(e_at(win_lane, j));
                        const uint64_t pj = (uint64_t(kj) << 32) | inv_e;
                        if (pj > np) { np = pj; ns = sc[win_lane][j]; nj = j; }
                    }
                }
                lpack[win_lane] = np;
                lbs[win_lane] = ns;
                lbj[win_lane] = nj;
            }
        }

        int32_t* ids_dst = topk_ids + size_t(m) * size_t(top_k);
        float* w_dst = topk_weights + size_t(m) * size_t(top_k);
        if (kdown) {
            const bool is_draft = (m > 0) && (topk_tau_draft < 0.9999f);
            const float eff_tau = is_draft ? topk_tau_draft : topk_tau;
            const int eff_min_k = is_draft ? topk_min_k_draft : topk_min_k;
            if (eff_tau < 0.9999f) {
                int rank[32];
                for (int lane = 0; lane < 32; ++lane) rank[lane] = (lane < eff_k) ? 0 : -1;
                for (int i = 0; i < eff_k; ++i) {
                    const float oi = my_s[i];
                    const int32_t oe = my_e[i];
                    for (int lane = 0; lane < eff_k; ++lane) {
                        if (oi > my_s[lane] || (oi == my_s[lane] && (oe < my_e[lane] || (oe == my_e[lane] && i < lane)))) {
                            ++rank[lane];
                        }
                    }
                }
                float ord_s[32] = {};
                int32_t ord_e[32];
                for (int lane = 0; lane < 32; ++lane) ord_e[lane] = -1;
                for (int i = 0; i < eff_k; ++i) {
                    ord_s[rank[i]] = my_s[i];
                    ord_e[rank[i]] = my_e[i];
                }
                float sum_w_seq = 0.0f;
                for (int r = 0; r < eff_k; ++r) sum_w_seq += ord_s[r];
                const int min_k = std::min(std::max(eff_min_k, 1), eff_k);
                int k_keep = eff_k;
                float kept_sum = sum_w_seq;
                if (sum_w_seq > 0.0f) {
                    float cum = 0.0f;
                    for (int r = 0; r < eff_k; ++r) {
                        cum += ord_s[r];
                        if (r + 1 >= min_k && (cum / sum_w_seq) >= eff_tau) {
                            k_keep = r + 1;
                            kept_sum = cum;
                            break;
                        }
                    }
                }
                const float den = topk_renorm_full ? sum_w_seq : kept_sum;
                const float norm = routed_scale / std::fmax(den, 1e-20f);
                for (int lane = 0; lane < 32; ++lane) {
                    if (lane < k_keep) { ids_dst[lane] = ord_e[lane]; w_dst[lane] = ord_s[lane] * norm; }
                    else if (lane < top_k) { ids_dst[lane] = -1; w_dst[lane] = 0.0f; }
                }
                continue;
            }
        }
        const float norm = routed_scale / std::fmax(sum_sel_w, 1e-20f);
        for (int lane = 0; lane < 32; ++lane) {
            if (lane < eff_k) { ids_dst[lane] = my_e[lane]; w_dst[lane] = my_s[lane] * norm; }
            else if (lane < top_k) { ids_dst[lane] = 0; w_dst[lane] = 0.0f; }
        }
    }
}

static void check_router_case(
    const char* name, const std::vector<float>& logits, const std::vector<float>* biases,
    bool bias_on_logits, float scale, int M, int E, int top_k, bool kdown, bool vec4,
    float tau, int min_k, float tau_d, int min_k_d, bool renorm_full) {
    std::vector<int32_t> id_ref(size_t(M) * top_k, 12345), id_fast(size_t(M) * top_k, 54321);
    std::vector<float> w_ref(size_t(M) * top_k, -1.0f), w_fast(size_t(M) * top_k, -2.0f);
    run_router_legacy(logits.data(), biases ? biases->data() : nullptr, bias_on_logits, scale,
                      id_ref.data(), w_ref.data(), M, E, top_k, kdown, tau, min_k, tau_d, min_k_d, renorm_full);
    run_router_fast(logits.data(), biases ? biases->data() : nullptr, bias_on_logits, scale,
                    id_fast.data(), w_fast.data(), M, E, top_k, kdown, vec4, tau, min_k, tau_d, min_k_d, renorm_full);
    for (size_t i = 0; i < id_ref.size(); ++i) {
        CHECK(id_ref[i] == id_fast[i], "%s id[%zu] ref=%d fast=%d", name, i, id_ref[i], id_fast[i]);
        CHECK(f32_bits_eq(w_ref[i], w_fast[i]), "%s w[%zu] ref=%.9g fast=%.9g", name, i, w_ref[i], w_fast[i]);
    }
}

static void test_router_topk_bit_exact() {
    std::mt19937 rng(7303);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
    std::uniform_real_distribution<float> bdist(-0.5f, 0.5f);

    // 1. Key ordering unit checks
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CHECK(router_float_order_key(qnan) == 0u, "NaN -> 0");
    CHECK(router_float_order_key(-inf) == 0u, "-Inf -> 0");
    CHECK(router_float_order_key(-FLT_MAX) > 0u, "-FLT_MAX > 0");
    CHECK(router_float_order_key(-0.0f) == router_float_order_key(+0.0f), "-0.0 == +0.0");
    CHECK(router_float_order_key(-FLT_MAX) < router_float_order_key(-1.0f), "-FLT_MAX < -1");
    CHECK(router_float_order_key(-1.0f) < router_float_order_key(-0.0f), "-1 < -0");
    CHECK(router_float_order_key(+0.0f) < router_float_order_key(1.0f), "+0 < 1");
    CHECK(router_float_order_key(1.0f) < router_float_order_key(FLT_MAX), "1 < FLT_MAX");
    CHECK(router_float_order_key(FLT_MAX) < router_float_order_key(inf), "FLT_MAX < +Inf");

    // 2. Randomized E=512 sweep across bias_on_logits, TAU=0.85/min_k=4, draft, renorm_full, VEC4/scalar
    for (int bias_on = 0; bias_on < 2; ++bias_on) {
        for (int use_bias = 0; use_bias < 2; ++use_bias) {
            for (int kdown = 0; kdown < 2; ++kdown) {
                for (int renorm = 0; renorm < 2; ++renorm) {
                    const int M = 4, E = 512, top_k = 10;
                    std::vector<float> logits(size_t(M) * E), biases(E);
                    for (float& v : logits) v = dist(rng);
                    for (float& v : biases) v = bdist(rng);
                    check_router_case(
                        "rand_e512_vec4", logits, use_bias ? &biases : nullptr, bias_on != 0,
                        2.5f, M, E, top_k, kdown != 0, true, 0.85f, 4, 0.70f, 3, renorm != 0);
                    check_router_case(
                        "rand_e512_scalar", logits, use_bias ? &biases : nullptr, bias_on != 0,
                        2.5f, M, E, top_k, kdown != 0, false, 0.85f, 4, 1.0f, 6, renorm != 0);
                }
            }
        }
    }

    // 3. Exact ties on selection score AND unbiased weight + -0.0f/+0.0f + non-512 E
    {
        const int M = 4, E = 512, top_k = 10;
        std::vector<float> logits(size_t(M) * E, 0.0f), biases(E, 0.0f);
        // Many exact ties across distinct lanes & vec4 slots
        for (int m = 0; m < M; ++m) {
            for (int e = 0; e < E; ++e) {
                logits[size_t(m) * E + e] = (e % 17 == 0) ? 1.5f : ((e % 2 == 0) ? +0.0f : -0.0f);
            }
            biases[5] = 0.0f;
            biases[133] = 0.0f;
        }
        check_router_case("ties_bias_on", logits, &biases, true, 1.0f, M, E, top_k, true, true, 0.85f, 4, 0.85f, 4, false);
        check_router_case("ties_bias_off", logits, &biases, false, 1.0f, M, E, top_k, true, true, 0.85f, 4, 0.85f, 4, true);
        // Bias pushes lower-sc experts ahead in sel while leaving ties in sc during KDOWN sort
        std::fill(logits.begin(), logits.end(), 0.25f);
        std::fill(biases.begin(), biases.end(), 0.0f);
        for (int e : {3, 67, 130, 255, 384, 511}) biases[e] = 0.5f;
        logits[67] = 0.25f; logits[130] = 0.25f;
        logits[511] = 2.0f;
        check_router_case("ties_kdown_bias_off", logits, &biases, false, 1.7f, M, E, top_k, true, true, 0.85f, 4, 0.85f, 4, false);
        check_router_case("ties_kdown_off", logits, &biases, false, 1.7f, M, E, top_k, true, true, 1.0f, 4, 1.0f, 4, false);
    }

    // 4. Special values: NaN, -Inf, +Inf, -FLT_MAX, +FLT_MAX, all-NaN row, non-512 E=317 & M=11
    {
        const int M = 3, E = 512, top_k = 10;
        std::vector<float> logits(size_t(M) * E, -100.0f), biases(E, 0.0f);
        // Row 0: mix of NaN, -Inf, +Inf, -FLT_MAX, +FLT_MAX
        logits[0] = qnan; logits[1] = -inf; logits[2] = inf; logits[3] = -FLT_MAX; logits[4] = FLT_MAX;
        logits[129] = 5.0f; logits[256] = 5.0f; logits[383] = qnan;
        // Row 1: all NaN (degenerate bijection check!)
        for (int e = 0; e < E; ++e) logits[size_t(E) + e] = qnan;
        // Row 2: bias_off with -FLT_MAX bias and +0.0f / -0.0f
        for (int e = 0; e < E; ++e) {
            logits[size_t(2 * E) + e] = (e < 20) ? -90.0f : -100.0f;
        }
        biases[10] = -FLT_MAX;
        biases[11] = qnan;
        biases[12] = -0.0f;
        biases[13] = +0.0f;
        check_router_case("special_bias_off", logits, &biases, false, 1.0f, M, E, top_k, true, true, 0.85f, 4, 0.85f, 4, false);
        check_router_case("special_bias_on", logits, &biases, true, 1.0f, M, E, top_k, true, true, 0.85f, 4, 0.85f, 4, true);

        // Non-512 experts (scalar fallback) + top_k=16 + M=11 (multi-warp CTA path)
        std::vector<float> l317(size_t(11) * 317), b317(317);
        for (float& v : l317) v = dist(rng);
        for (float& v : b317) v = bdist(rng);
        check_router_case("non512_m11_tk16", l317, &b317, false, 2.0f, 11, 317, 16, true, false, 0.85f, 4, 0.80f, 3, false);
    }
}

int main() {
    test_kgrid_fullwave_and_patch_j();
    test_h3_full_verify_equivalence();
    test_router_topk_bit_exact();
    if (g_fail != 0) {
        std::printf("FAILED: %d/%ld checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_w73_kgrid_h3_cpu (%ld checks, 0 failures)\n", g_checks);
    return 0;
}
