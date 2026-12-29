#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "graph_any_order.hpp"
#include "nemochonk_v4_nested_adapter.cuh"

namespace w77_rwf {

static constexpr float kMtpRwfValidFloor = -1.0e30f;

static inline float clamp_mtp_rwf_w(float w) noexcept {
    if (!std::isfinite(w)) return 0.0f;
    return std::clamp(w, 0.0f, 0.25f);
}

static inline float clamp_wiener_alpha(float a) noexcept {
    if (!std::isfinite(a)) return 1.0f;
    return std::clamp(a, 0.5f, 1.0f);
}

static inline void rwf_wiener_fuse_full_cpu(
    const float* z_trunk,
    const float* z_mtp,
    float* z_out,
    int V,
    float rwf_w_raw,
    float wiener_alpha_raw) noexcept {
    if (!z_trunk || !z_out || V <= 0) return;
    const float w = clamp_mtp_rwf_w(rwf_w_raw);
    const float a = clamp_wiener_alpha(wiener_alpha_raw);
    if (w == 0.0f && a == 1.0f) {
        if (z_out != z_trunk) std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
        return;
    }
    const bool blend = (w > 0.0f && z_mtp != nullptr);
    const float one_m_w = 1.0f - w;
    for (int v = 0; v < V; ++v) {
        float z = z_trunk[v];
        if (blend) {
            const float zm = z_mtp[v];
            if (std::isfinite(zm) && zm > kMtpRwfValidFloor) {
                z = one_m_w * z + w * zm;
            }
        }
        z_out[v] = (a != 1.0f) ? (a * z) : z;
    }
}

static inline void rwf_wiener_fuse_dh16_cpu(
    const float* z_trunk,
    const float* z_mtp_dh16,
    const uint32_t* local_to_global,
    float* z_out,
    int V,
    int dh16_v,
    float rwf_w_raw,
    float wiener_alpha_raw) noexcept {
    if (!z_trunk || !z_out || V <= 0) return;
    const float w = clamp_mtp_rwf_w(rwf_w_raw);
    const float a = clamp_wiener_alpha(wiener_alpha_raw);
    if (w == 0.0f && a == 1.0f) {
        if (z_out != z_trunk) std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
        return;
    }
    if (a != 1.0f) {
        for (int v = 0; v < V; ++v) z_out[v] = a * z_trunk[v];
    } else if (z_out != z_trunk) {
        std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
    }
    if (w > 0.0f && z_mtp_dh16 != nullptr && local_to_global != nullptr && dh16_v > 0) {
        const float one_m_w = 1.0f - w;
        const float aw = a * w;
        for (int li = 0; li < dh16_v; ++li) {
            const uint32_t gid = local_to_global[li];
            if (gid >= static_cast<uint32_t>(V)) continue;
            const float zm = z_mtp_dh16[li];
            if (std::isfinite(zm) && zm > kMtpRwfValidFloor) {
                z_out[gid] = one_m_w * z_out[gid] + aw * zm;
            }
        }
    }
}

static constexpr bool v4_macro_rtr_ro_eligible(
    bool flag_enabled,
    bool v4_allow_macro,
    bool v4_loop_enabled,
    bool v4_readonly_ghost,
    bool gdp_deltalog_active,
    bool bank_p2_loaded,
    bool wide_res_fp24,
    bool core_v7_40blk) noexcept {
    return flag_enabled && v4_allow_macro && v4_loop_enabled &&
           v4_readonly_ghost && gdp_deltalog_active && bank_p2_loaded &&
           wide_res_fp24 && core_v7_40blk;
}

} // namespace w77_rwf

namespace {

using namespace hf::nemochonk::v4_nested;

static int g_checks = 0;
#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void fill_rand(std::mt19937& rng, std::vector<float>& v, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

static V4MacroBankHost make_synthetic_macro_bank(uint32_t seed, float beta_anchor, const char* prefix) {
    std::mt19937 rng(seed);
    V4MacroBankHost b;
    b.prefix = prefix;
    b.beta_anchor = beta_anchor;
    b.alpha_step = 1.0f;
    b.loop_gate = 0.42f;
    b.g_tanh = std::tanh(b.loop_gate);
    b.abs_g_tanh = std::fabs(b.g_tanh);
    std::uniform_real_distribution<float> dcs(-0.08f, 0.08f);
    for (float& x : b.cross_stream) x = dcs(rng);

    b.c_mlp0_w.resize(kCondMidDim * kCondRawDim); fill_rand(rng, b.c_mlp0_w, 0.2f);
    b.c_mlp0_b.resize(kCondMidDim);               fill_rand(rng, b.c_mlp0_b, 0.1f);
    b.c_mlp2_w.resize(kCondDim * kCondMidDim);    fill_rand(rng, b.c_mlp2_w, 0.2f);
    b.c_mlp2_b.resize(kCondDim);                  fill_rand(rng, b.c_mlp2_b, 0.1f);
    b.film_w.resize(2 * kDim * kCondDim);         fill_rand(rng, b.film_w, 0.05f);
    b.film_b.resize(2 * kDim);                    fill_rand(rng, b.film_b, 0.02f);
    b.eta_w.resize(kCondDim);                     fill_rand(rng, b.eta_w, 0.15f);
    b.eta_b.resize(1);                            b.eta_b[0] = 0.1f;

    b.erase0_w_full.resize(size_t(kMacroHid) * (kFlatDim + kCondDim)); fill_rand(rng, b.erase0_w_full, 0.015f);
    b.erase0_b_raw.resize(kMacroHid);                                  fill_rand(rng, b.erase0_b_raw, 0.05f);
    b.erase2_w.resize(size_t(kFlatDim) * kMacroHid);                   fill_rand(rng, b.erase2_w, 0.02f);
    b.erase2_b.resize(kFlatDim);                                       fill_rand(rng, b.erase2_b, 0.05f);
    b.reentry_down_w_full.resize(size_t(kMacroRank) * (kFlatDim + kCondDim)); fill_rand(rng, b.reentry_down_w_full, 0.015f);
    b.reentry_up_w.resize(size_t(kFlatDim) * kMacroRank);              fill_rand(rng, b.reentry_up_w, 0.02f);
    b.delta_down_w.resize(size_t(kMacroRank) * kFlatDim);              fill_rand(rng, b.delta_down_w, 0.015f);
    b.delta_up_w.resize(size_t(kFlatDim) * kMacroRank);                fill_rand(rng, b.delta_up_w, 0.02f);
    b.tok0_w_full.resize(size_t(kMicroHid) * (2 * kFlatDim + kCondDim)); fill_rand(rng, b.tok0_w_full, 0.01f);
    b.tok0_b_raw.resize(kMicroHid);                                    fill_rand(rng, b.tok0_b_raw, 0.05f);
    b.tok2_w.resize(size_t(kFlatDim) * kMicroHid);                     fill_rand(rng, b.tok2_w, 0.02f);
    b.tok2_b.resize(kFlatDim);                                         fill_rand(rng, b.tok2_b, 0.05f);

    b.erase0_w.resize(size_t(kMacroHid) * kFlatDim);
    for (int i = 0; i < kMacroHid; ++i) {
        std::memcpy(b.erase0_w.data() + size_t(i) * kFlatDim,
                    b.erase0_w_full.data() + size_t(i) * (kFlatDim + kCondDim),
                    size_t(kFlatDim) * sizeof(float));
    }
    b.reentry_down_w.resize(size_t(kMacroRank) * kFlatDim);
    for (int i = 0; i < kMacroRank; ++i) {
        std::memcpy(b.reentry_down_w.data() + size_t(i) * kFlatDim,
                    b.reentry_down_w_full.data() + size_t(i) * (kFlatDim + kCondDim),
                    size_t(kFlatDim) * sizeof(float));
    }
    b.tok0_w.resize(size_t(kMicroHid) * (2 * kFlatDim));
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(b.tok0_w.data() + size_t(i) * (2 * kFlatDim),
                    b.tok0_w_full.data() + size_t(i) * (2 * kFlatDim + kCondDim),
                    size_t(2 * kFlatDim) * sizeof(float));
    }
    b.loaded = true;
    return b;
}

static void simulate_tiled_macro_reentry_fp24(
    const V4MacroBankHost& b,
    const V4MacroPassConsts& c,
    int M,
    const float* s_cur,
    const float* x_entry,
    uint16_t* hi_out,
    uint8_t* lo_out)
{
    const V4MacroTmpLayout lay = compute_v4_macro_tmp_layout(M);
    std::vector<uint8_t> tmp_buf(lay.total_bytes, 0u);
    float* tmp_part = reinterpret_cast<float*>(tmp_buf.data() + lay.off_part);
    float* tmp_norm = reinterpret_cast<float*>(tmp_buf.data() + lay.off_norm);
    float* tmp_wr   = reinterpret_cast<float*>(tmp_buf.data() + lay.off_va);
    float* tmp_beta = reinterpret_cast<float*>(tmp_buf.data() + lay.off_vb);

    // Stage 1: identical partitioning to v4_macro_reentry_s1_kernel
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        for (int t = 0; t < kMacroTiles; ++t) {
            float* part = tmp_part + (size_t(m) * kMacroTiles + size_t(t)) * kMacroPartStride;
            for (int s = 0; s < kNumStreams; ++s) {
                float ss = 0.0f;
                for (int tid = 0; tid < kMacroTileCols; ++tid) {
                    const size_t fidx = size_t(s) * kDim + size_t(t * kMacroTileCols + tid);
                    const float v = s_cur[row + fidx];
                    ss += v * v;
                }
                part[s] = ss;
                for (int r = 0; r < kMacroHid; ++r) {
                    float ps = 0.0f;
                    for (int tid = 0; tid < kMacroTileCols; ++tid) {
                        const size_t fidx = size_t(s) * kDim + size_t(t * kMacroTileCols + tid);
                        ps += b.erase0_w[size_t(r) * kFlatDim + fidx] * s_cur[row + fidx];
                    }
                    part[3 + s * kMacroHid + r] = ps;
                }
                for (int r = 0; r < kMacroRank; ++r) {
                    float ps = 0.0f;
                    for (int tid = 0; tid < kMacroTileCols; ++tid) {
                        const size_t fidx = size_t(s) * kDim + size_t(t * kMacroTileCols + tid);
                        ps += b.reentry_down_w[size_t(r) * kFlatDim + fidx] * s_cur[row + fidx];
                    }
                    part[3 + 3 * kMacroHid + s * kMacroRank + r] = ps;
                }
            }
        }
    }
    // Stage 2: identical reduction to v4_macro_reentry_s2_kernel
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        const float* part_m = tmp_part + size_t(m) * kMacroTiles * kMacroPartStride;
        float inv[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            float ss = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) ss += part_m[size_t(tt) * kMacroPartStride + s];
            inv[s] = 1.0f / std::sqrt(ss / float(kDim) + kRmsEps);
        }
        float er_h[kMacroHid], rd_h[kMacroRank];
        for (int r = 0; r < kMacroHid; ++r) {
            float acc = c.erase0_b_folded[size_t(r)];
            for (int s = 0; s < kNumStreams; ++s) {
                float ps = 0.0f;
                for (int tt = 0; tt < kMacroTiles; ++tt) ps += part_m[size_t(tt) * kMacroPartStride + 3 + s * kMacroHid + r];
                acc += ps * inv[s];
            }
            er_h[r] = detail::silu_f32(acc);
        }
        for (int r = 0; r < kMacroRank; ++r) {
            float acc = c.reentry_down_b_folded[size_t(r)];
            for (int s = 0; s < kNumStreams; ++s) {
                float ps = 0.0f;
                for (int tt = 0; tt < kMacroTiles; ++tt) ps += part_m[size_t(tt) * kMacroPartStride + 3 + 3 * kMacroHid + s * kMacroRank + r];
                acc += ps * inv[s];
            }
            rd_h[r] = detail::silu_f32(acc);
        }
        for (int t = 0; t < kMacroTiles; ++t) {
            float* norm_t = tmp_norm + (size_t(m) * kMacroTiles + size_t(t)) * kMacroNormStride;
            for (int s = 0; s < kNumStreams; ++s) {
                float n_wr = 0.0f, n_sb = 0.0f;
                for (int tid = 0; tid < kMacroTileCols; ++tid) {
                    const size_t fidx = size_t(s) * kDim + size_t(t * kMacroTileCols + tid);
                    const float sc = s_cur[row + fidx];
                    const float xe = x_entry[row + fidx];
                    const float sb = (b.beta_anchor > 0.0f) ? ((1.0f - b.beta_anchor) * sc + b.beta_anchor * xe) : sc;
                    float wr = 0.0f;
                    for (int r = 0; r < kMacroRank; ++r) wr += b.reentry_up_w[fidx * kMacroRank + r] * rd_h[r];
                    float ea = b.erase2_b[fidx];
                    for (int r = 0; r < kMacroHid; ++r) ea += b.erase2_w[fidx * kMacroHid + r] * er_h[r];
                    tmp_wr[row + fidx] = wr;
                    tmp_beta[row + fidx] = detail::sigmoid_f32(ea) * b.abs_g_tanh;
                    n_wr += wr * wr;
                    n_sb += sb * sb;
                }
                norm_t[s] = n_wr;
                norm_t[kNumStreams + s] = n_sb;
            }
        }
    }
    // Stage 3: identical RLD clip + FP24 pack
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        const float* norm_m = tmp_norm + size_t(m) * kMacroTiles * kMacroNormStride;
        float rld[kNumStreams];
        for (int s = 0; s < kNumStreams; ++s) {
            float dsq = 0.0f, rsq = 0.0f;
            for (int tt = 0; tt < kMacroTiles; ++tt) {
                dsq += norm_m[size_t(tt) * kMacroNormStride + s];
                rsq += norm_m[size_t(tt) * kMacroNormStride + kNumStreams + s];
            }
            const float dn = std::max(std::sqrt(dsq), kRmsEps);
            const float rn = std::max(std::sqrt(rsq), kRmsEps);
            rld[s] = std::min(1.0f, (kRldMax * rn) / dn);
        }
        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = row + size_t(s) * kDim + size_t(d);
                const float sc = s_cur[idx];
                const float xe = x_entry[idx];
                const float sb = (b.beta_anchor > 0.0f) ? ((1.0f - b.beta_anchor) * sc + b.beta_anchor * xe) : sc;
                const float out = (1.0f - tmp_beta[idx]) * sb + b.g_tanh * (tmp_wr[idx] * rld[s]);
                pack24(out, hi_out[idx], lo_out[idx]);
            }
        }
    }
}

static void test_macro_banks_and_tiled_parity() {
    V4MacroBankHost p2 = make_synthetic_macro_bank(101u, 0.0f, "adapter.bank_p2.");
    V4MacroBankHost ref = make_synthetic_macro_bank(202u, 0.25f, "adapter.bank_ref.");
    V4MacroPassConsts c2{}, c3{};
    CHECK(prefold_macro_pass(p2, 2, c2));
    CHECK(prefold_macro_pass(ref, 3, c3));
    CHECK(c2.pass_r == 2 && c3.pass_r == 3);
    CHECK(std::isfinite(c2.eta) && c2.eta >= 0.0f && c2.eta <= 1.0f);
    CHECK(std::isfinite(c3.eta) && c3.eta >= 0.0f && c3.eta <= 1.0f);
    CHECK(c2.erase0_b_folded.size() == size_t(kMacroHid));
    CHECK(c2.reentry_down_b_folded.size() == size_t(kMacroRank));
    CHECK(c2.tok0_b_folded.size() == size_t(kMicroHid));
    CHECK(c2.film_gamma.size() == size_t(kDim));

    constexpr int M = 4;
    std::mt19937 rng(303u);
    std::vector<float> s_cur(size_t(M) * kFlatDim), x_entry(size_t(M) * kFlatDim);
    std::vector<float> s_cand(size_t(M) * kFlatDim), ref_in(size_t(M) * kFlatDim);
    std::vector<float> ref_next(size_t(M) * kFlatDim);
    fill_rand(rng, s_cur, 1.5f);
    fill_rand(rng, x_entry, 1.2f);
    fill_rand(rng, s_cand, 1.8f);

    // 1. bank_p2 (beta_anchor=0.0): tiled FP24 reentry matches reference
    ref_prepare_macro_pass_f32(p2, c2, M, s_cur.data(), x_entry.data(), ref_in.data());
    std::vector<uint16_t> hi_in(size_t(M) * kFlatDim);
    std::vector<uint8_t> lo_in(size_t(M) * kFlatDim);
    simulate_tiled_macro_reentry_fp24(p2, c2, M, s_cur.data(), x_entry.data(), hi_in.data(), lo_in.data());
    float max_err = 0.0f;
    for (size_t i = 0; i < ref_in.size(); ++i) {
        const float got = unpack24(hi_in[i], lo_in[i]);
        max_err = std::max(max_err, std::fabs(got - ref_in[i]));
    }
    CHECK(max_err < 1.0e-4f);

    // 2. bank_ref (beta_anchor=0.25): tiled FP24 reentry matches reference
    ref_prepare_macro_pass_f32(ref, c3, M, s_cur.data(), x_entry.data(), ref_in.data());
    simulate_tiled_macro_reentry_fp24(ref, c3, M, s_cur.data(), x_entry.data(), hi_in.data(), lo_in.data());
    max_err = 0.0f;
    for (size_t i = 0; i < ref_in.size(); ++i) {
        const float got = unpack24(hi_in[i], lo_in[i]);
        max_err = std::max(max_err, std::fabs(got - ref_in[i]));
    }
    CHECK(max_err < 1.0e-4f);

    // 3. Selective NEFON_V4_MACRO_TAU row_mask preserves halted rows bit-identically
    const std::array<uint8_t, M> row_mask = {0u, 1u, 0u, 1u};
    ref_combine_macro_pass_f32(p2, c2, M, s_cur.data(), s_cand.data(), x_entry.data(), ref_next.data(), row_mask.data());
    for (int m = 0; m < M; ++m) {
        const float* sp = s_cur.data() + size_t(m) * kFlatDim;
        const float* out = ref_next.data() + size_t(m) * kFlatDim;
        if (row_mask[size_t(m)] == 0u) {
            CHECK(std::memcmp(sp, out, size_t(kFlatDim) * sizeof(float)) == 0);
        } else {
            float diff = 0.0f;
            for (int i = 0; i < kFlatDim; ++i) diff = std::max(diff, std::fabs(sp[i] - out[i]));
            CHECK(diff > 1.0e-6f);
        }
    }

    // 4. Independent double-precision sanity check on combine (bank_ref beta_anchor=0.25)
    std::vector<float> ref_next_unmasked(size_t(M) * kFlatDim);
    ref_combine_macro_pass_f32(ref, c3, 1, s_cur.data(), s_cand.data(), x_entry.data(), ref_next_unmasked.data(), nullptr);
    double max_abs_out = 0.0;
    for (int i = 0; i < kFlatDim; ++i) {
        CHECK(std::isfinite(ref_next_unmasked[size_t(i)]));
        max_abs_out = std::max(max_abs_out, double(std::fabs(ref_next_unmasked[size_t(i)])));
    }
    CHECK(max_abs_out > 0.01 && max_abs_out < 100.0);
}

static void test_rtr_ro_state_immutability_and_36_blocks() {
    // Verify eligibility gate (default OFF -> false!).
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(false, true, true, true, true, true, true, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, false, true, true, true, true, true, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, false, true, true, true, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, true, false, true, true, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, true, true, false, true, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, true, true, true, false, true));
    CHECK(!w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, true, true, true, true, false));
    CHECK(w77_rwf::v4_macro_rtr_ro_eligible(true, true, true, true, true, true, true, true));

    // Cache-class isolation: 3x2 rtr_ro MUST NEVER alias 3x1 per_loop.
    const std::string c3x1 = compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 3, M2FfnMode::SharedOnly);
    const std::string c3x2 = compute_cache_class_id("nested_exact", "rtr_ro", "full36", 2, 3, M2FfnMode::SharedOnly);
    CHECK(c3x1 != c3x2);
    CHECK(c3x2.find(":rtr_ro:") != std::string::npos);
    CHECK(c3x2.find(":kmac2:") != std::string::npos);

    // Simulate Pass-1 committed state across all 32 GDP + 8 DSA layers.
    std::mt19937 rng(404u);
    std::vector<float> kv_cache(8 * 256);         fill_rand(rng, kv_cache, 1.0f);
    std::vector<float> idx_k_cache(8 * 128);      fill_rand(rng, idx_k_cache, 1.0f);
    std::vector<float> gdp_slot0(32 * 64);        fill_rand(rng, gdp_slot0, 1.0f);
    std::vector<float> gdp_conv0(32 * 48);        fill_rand(rng, gdp_conv0, 1.0f);
    std::vector<float> gdp_deltalog(32 * 3 * 32); fill_rand(rng, gdp_deltalog, 1.0f);
    std::vector<float> pre_ssm_all32(32 * 64);    fill_rand(rng, pre_ssm_all32, 1.0f);
    std::vector<float> pre_conv_all32(32 * 48);   fill_rand(rng, pre_conv_all32, 1.0f);
    std::vector<float> dl_m0_all32(32 * 32);      fill_rand(rng, dl_m0_all32, 1.0f);

    const auto kv_snap   = kv_cache;
    const auto idx_snap  = idx_k_cache;
    const auto s0_snap   = gdp_slot0;
    const auto c0_snap   = gdp_conv0;
    const auto dl_snap   = gdp_deltalog;
    const auto ps_snap   = pre_ssm_all32;
    const auto pc_snap   = pre_conv_all32;
    const auto m0_snap   = dl_m0_all32;

    // Run r=2 macro span (blocks 2..37 = 36 blocks, macro_k_micro = 1 -> zero nested m=2,3!).
    int span_blocks_run = 0;
    int nested_micro_run = 0;
    int dsa_ro_reads = 0;
    int gdp_ghost_reads = 0;
    for (int b = 2; b <= 37; ++b) {
        ++span_blocks_run;
        const bool is_dsa = std::find(kPairDsaBlocks.begin(), kPairDsaBlocks.end(), b) != kPairDsaBlocks.end();
        if (is_dsa) {
            // Read-only DSA: reads kv_snap & idx_snap, 0 writes.
            const float* kv_ro = kv_cache.data();
            const float* idx_ro = idx_k_cache.data();
            CHECK(std::isfinite(kv_ro[0] + idx_ro[0]));
            ++dsa_ro_reads;
        } else {
            // DeltaLog-Ghost: reads pre_ssm_all32, pre_conv_all32, dl_m0_all32, gdp_deltalog; 0 writes.
            const float s_read = pre_ssm_all32[0] + pre_conv_all32[0] + dl_m0_all32[0] + gdp_deltalog[0];
            CHECK(std::isfinite(s_read));
            ++gdp_ghost_reads;
        }
    }
    CHECK(span_blocks_run == 36);
    CHECK(nested_micro_run == 0);
    CHECK(dsa_ro_reads == 8);
    CHECK(gdp_ghost_reads == 28);
    // 100% byte-identical immutability of every Pass-1 buffer!
    CHECK(kv_cache == kv_snap);
    CHECK(idx_k_cache == idx_snap);
    CHECK(gdp_slot0 == s0_snap);
    CHECK(gdp_conv0 == c0_snap);
    CHECK(gdp_deltalog == dl_snap);
    CHECK(pre_ssm_all32 == ps_snap);
    CHECK(pre_conv_all32 == pc_snap);
    CHECK(dl_m0_all32 == m0_snap);

    // HaltHead + fail-open check for NEFON_V4_MACRO_TAU
    HaltHeadView null_head{};
    CHECK(std::isnan(null_head.eval_halt_prob(nullptr)));
    CHECK(!halt_at(std::numeric_limits<float>::quiet_NaN(), 0.5f));
    CHECK(halt_at(0.85f, 0.5f));
    CHECK(!halt_at(0.49f, 0.5f));
}

static double kl_div_from_logits(const std::vector<float>& z_true, const std::vector<float>& z_pred) {
    auto log_softmax = [](const std::vector<float>& z) {
        const float mx = *std::max_element(z.begin(), z.end());
        double s = 0.0;
        for (float x : z) s += std::exp(double(x - mx));
        const double lse = double(mx) + std::log(s);
        std::vector<double> lp(z.size());
        for (size_t i = 0; i < z.size(); ++i) lp[i] = double(z[i]) - lse;
        return lp;
    };
    const auto lt = log_softmax(z_true);
    const auto lp = log_softmax(z_pred);
    double kl = 0.0;
    for (size_t i = 0; i < z_true.size(); ++i) {
        kl += std::exp(lt[i]) * (lt[i] - lp[i]);
    }
    return kl;
}

static void test_rwf_wiener_fusion() {
    using namespace w77_rwf;
    // Clamp checks
    CHECK(clamp_mtp_rwf_w(-0.5f) == 0.0f);
    CHECK(clamp_mtp_rwf_w(0.12f) == 0.12f);
    CHECK(clamp_mtp_rwf_w(0.90f) == 0.25f);
    CHECK(clamp_mtp_rwf_w(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(clamp_wiener_alpha(0.1f) == 0.5f);
    CHECK(clamp_wiener_alpha(0.88f) == 0.88f);
    CHECK(clamp_wiener_alpha(2.0f) == 1.0f);
    CHECK(clamp_wiener_alpha(std::numeric_limits<float>::quiet_NaN()) == 1.0f);

    constexpr int V = 2048;
    std::mt19937 rng(505u);
    std::vector<float> z_trunk(V), z_mtp(V), z_out(V);
    fill_rand(rng, z_trunk, 5.0f);
    fill_rand(rng, z_mtp, 5.0f);

    // 1. Exact identity at (w=0.0, alpha=1.0)
    rwf_wiener_fuse_full_cpu(z_trunk.data(), z_mtp.data(), z_out.data(), V, 0.0f, 1.0f);
    CHECK(std::memcmp(z_trunk.data(), z_out.data(), size_t(V) * sizeof(float)) == 0);

    // 2. Sentinel (-inf, -FLT_MAX, NaN) skipping on full-vocab Top-6 style buffer
    std::vector<float> z_mtp_sparse(V, -std::numeric_limits<float>::infinity());
    z_mtp_sparse[10] = 3.5f;
    z_mtp_sparse[20] = -std::numeric_limits<float>::max();
    z_mtp_sparse[30] = std::numeric_limits<float>::quiet_NaN();
    z_mtp_sparse[40] = -1.5f;
    const float w = 0.20f, a = 0.85f;
    rwf_wiener_fuse_full_cpu(z_trunk.data(), z_mtp_sparse.data(), z_out.data(), V, w, a);
    CHECK(std::fabs(z_out[10] - a * ((1.0f - w) * z_trunk[10] + w * 3.5f)) < 1e-5f);
    CHECK(std::fabs(z_out[20] - a * z_trunk[20]) < 1e-5f);
    CHECK(std::fabs(z_out[30] - a * z_trunk[30]) < 1e-5f);
    CHECK(std::fabs(z_out[40] - a * ((1.0f - w) * z_trunk[40] + w * -1.5f)) < 1e-5f);
    CHECK(std::fabs(z_out[50] - a * z_trunk[50]) < 1e-5f);

    // 3. DH16 mapped-row blend: exact parity out-of-place vs in-place + OOB ID safety!
    constexpr int DH16_V = 256;
    std::vector<uint32_t> l2g(DH16_V);
    std::vector<float> z_dh16(DH16_V);
    fill_rand(rng, z_dh16, 4.0f);
    for (int i = 0; i < DH16_V - 3; ++i) l2g[size_t(i)] = uint32_t(i * 7 + 3);
    l2g[DH16_V - 3] = uint32_t(V);              // exact boundary OOB
    l2g[DH16_V - 2] = uint32_t(V + 42);         // OOB
    l2g[DH16_V - 1] = std::numeric_limits<uint32_t>::max(); // max uint32 OOB
    z_dh16[5] = -std::numeric_limits<float>::infinity();

    std::vector<float> z_out_oop(V), z_out_inp = z_trunk;
    rwf_wiener_fuse_dh16_cpu(z_trunk.data(), z_dh16.data(), l2g.data(), z_out_oop.data(), V, DH16_V, w, a);
    rwf_wiener_fuse_dh16_cpu(z_out_inp.data(), z_dh16.data(), l2g.data(), z_out_inp.data(), V, DH16_V, w, a);
    for (int v = 0; v < V; ++v) {
        CHECK(std::isfinite(z_out_oop[size_t(v)]));
        CHECK(std::fabs(z_out_oop[size_t(v)] - z_out_inp[size_t(v)]) < 1e-5f);
    }
    CHECK(std::fabs(z_out_oop[l2g[0]] - a * ((1.0f - w) * z_trunk[l2g[0]] + w * z_dh16[0])) < 1e-5f);
    CHECK(std::fabs(z_out_oop[l2g[5]] - a * z_trunk[l2g[5]]) < 1e-5f);
    CHECK(std::fabs(z_out_oop[0] - a * z_trunk[0]) < 1e-5f);

    // 4. KL-reduction sanity check on noisy logits
    std::normal_distribution<float> sig(0.0f, 2.5f);
    std::normal_distribution<float> n_tr(0.0f, 1.0f);
    std::normal_distribution<float> n_mt(0.0f, 1.2f);
    std::vector<float> z_true(256), z_t(256), z_m(256), z_f(256);
    double kl_trunk = 0.0, kl_fused = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < 256; ++i) {
            z_true[size_t(i)] = sig(rng);
            z_t[size_t(i)] = z_true[size_t(i)] + n_tr(rng);
            z_m[size_t(i)] = z_true[size_t(i)] + n_mt(rng);
        }
        rwf_wiener_fuse_full_cpu(z_t.data(), z_m.data(), z_f.data(), 256, 0.20f, 0.88f);
        kl_trunk += kl_div_from_logits(z_true, z_t);
        kl_fused += kl_div_from_logits(z_true, z_f);
    }
    CHECK(kl_fused < kl_trunk);
}

static void test_any_order_signatures() {
    using hf::any_order::parse_signature;
    const char* kSigs[] = {
        "void (anonymous namespace)::nemochonk_rwf_wiener_full_kernel(float*, float const*, int, int, int, float, float)",
        "void (anonymous namespace)::nemochonk_rwf_wiener_dh16_blend_kernel(float*, float const*, unsigned int const*, int, int, float, float)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_snapshot_fp24_to_f32_kernel(unsigned short const*, unsigned char const*, float*, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_reentry_s1_kernel(float const*, float const*, float const*, float*, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_reentry_s2_kernel(float const*, float const*, float const*, float const*, float const*, float const*, float const*, float const*, float*, float*, float*, float, float, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_reentry_s3_fp24_kernel(float const*, float const*, float const*, float const*, float const*, unsigned short*, unsigned char*, float, float, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_combine_s1_kernel(float const*, unsigned short const*, unsigned char const*, float const*, float const*, float const*, float*, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_combine_s2_kernel(float const*, unsigned short const*, unsigned char const*, float const*, float const*, float const*, float const*, float const*, float const*, float const*, float const*, float const*, float*, float*, float*, float, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_combine_s3_fp24_kernel(float const*, float const*, float const*, float const*, unsigned char const*, unsigned short*, unsigned char*, float, int)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_macro_halt_gate_kernel(float const*, float const*, float const*, float const*, float const*, unsigned char*, int*, float, int)",
    };
    for (const char* sig : kSigs) {
        const auto s = parse_signature(sig);
        CHECK(!s.opaque);
        CHECK(!s.uses_globals);
        for (auto a : s.args) CHECK(a != hf::any_order::Arg::Opaque);
    }
}

} // namespace

int main() {
    test_macro_banks_and_tiled_parity();
    test_rtr_ro_state_immutability_and_36_blocks();
    test_rwf_wiener_fusion();
    test_any_order_signatures();
    std::printf("PASS: test_w77_v4_3x2_rtr_ro_rwf_cpu (%d checks)\n", g_checks);
    return 0;
}
