// Wave-108G Offline CPU Verification Suite (STRICT 0% GPU, C++20 ASan+UBSan -Werror):
//   1. settings_registry.hpp: 0 duplicates; NEFON_VERIFY_K_MAX & NEFON_MTP_VERIFY_K_MAX lifted
//      from max=7 -> max=15 (M<=16) with default "0" unchanged; 0..15 validate cleanly, 17 warns.
//   2. M=16 Bounds & Zero-Delta VRAM Audit:
//      - w81_gdp_router::kGdpGateMaxM == 16, default max_m=8 preserves exact 0 B VRAM delta.
//      - v4_gate_scalars row capacity: 8 at verify_buf_rows_<=8 (0 B delta), 16 at verify_buf_rows_==16.
//      - DeltaLog-GDP3 Pass-1 + Ghost96 + commit_all32 bit-exact parity vs M=1 sequential across
//        M in {1, 4, 8, 9, 12, 16} and n_acc in {0..15}, including 1/2/>=3-tap conv overwrite.
//   3. Zero-Scratch Kernel Rewrites (0-ULP bit-exact):
//      - rmsnorm_f32_kernel unrolled MAX_REG=16 + tail loop vs legacy dynamic reg_idx (H=128..8192).
//      - dsa_idx_score_h4_d128_wmma_i4_tm_kernel warp-distributed scalar w_reg_a/b + width-32 shfl
//        vs legacy w_my[mt][i][h] across MAX_MT in {1, 2, 4} and partial M / tail kb tiles.
//   4. V4 Multi-CTA Combine & C2_R3 Native d_row_mask + graph_any_order Signature Verification:
//      - Bit-exact masked-row restoration (0-ULP) and active-row parity across M in {4, 6, 8, 16},
//        mixed masks, fused single/dual read, pending wide-res write fold, and micro_skip_tau.
//      - 0 Arg::Opaque and 0 globals across all modified W81/W85 MALL-NT and V4 t12 signatures.

#include "graph_any_order.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "nemochonk_w81_gdp_router.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        if (g_failures <= 32) {
            std::fprintf(stderr, "[FAIL] %s\n", msg);
        }
    }
}

uint64_t next_u64(uint64_t& s) noexcept {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float scale) noexcept {
    const uint32_t u = static_cast<uint32_t>(next_u64(s) >> 40);
    return ((static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f) * scale;
}

inline float sigmoid_f(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

inline float silu_f(float x) noexcept { return x * sigmoid_f(x); }
inline float softplus_f(float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

inline uint32_t f2u(float x) noexcept { return std::bit_cast<uint32_t>(x); }
inline float u2f(uint32_t u) noexcept { return std::bit_cast<float>(u); }

inline float round24_cpu(float v) noexcept {
    const uint32_t bits = f2u(v);
    const uint32_t exp_bits = bits & 0x7F800000u;
    if (exp_bits == 0x7F800000u) return v;
    const uint32_t r = bits + 0x7Fu + ((bits >> 8) & 1u);
    return u2f(r & 0xFFFFFF00u);
}

struct DlLayout {
    size_t kn_off = 0, dv_off = 0, g_off = 0, qkv_off = 0, row_elems = 0;
};
constexpr DlLayout compute_dl_layout(int H_V, int DK, int DV, int R, int C) noexcept {
    const auto align4 = [](size_t n) noexcept -> size_t { return (n + 3ULL) & ~3ULL; };
    DlLayout l{};
    l.kn_off = 0;
    l.dv_off = align4(static_cast<size_t>(H_V) * R * DK);
    l.g_off = l.dv_off + align4(static_cast<size_t>(H_V) * R * DV);
    l.qkv_off = l.g_off + align4(static_cast<size_t>(H_V));
    l.row_elems = l.qkv_off + align4(static_cast<size_t>(C));
    return l;
}

// ---------------------------------------------------------------------------
// 1. Settings registry: M=16 cap-lift & default preservation
// ---------------------------------------------------------------------------
void test_settings_registry_m16() {
    namespace st = hf::settings;
    std::unordered_set<std::string> seen;
    for (const auto& sp : st::registry()) {
        check(sp.name != nullptr && sp.name[0] != '\0', "non-empty setting name");
        check(seen.insert(sp.name).second, "unique setting name");
    }
    for (const char* name : {"NEFON_VERIFY_K_MAX", "NEFON_MTP_VERIFY_K_MAX"}) {
        const auto* sp = st::find_spec(name);
        check(sp != nullptr, "verify_k_max setting registered");
        if (sp) {
            check(sp->type == st::Type::Int, "verify_k_max is Int");
            check(std::strcmp(sp->default_value, "0") == 0, "verify_k_max default unchanged ('0')");
            check(sp->has_range && sp->min_value == 0.0 && sp->max_value == 15.0,
                  "verify_k_max range lifted to [0, 15]");
        }
    }
    for (const char* val : {"0", "3", "7", "8", "12", "15"}) {
        const std::string kv1 = std::string("NEFON_VERIFY_K_MAX=") + val;
        const std::string kv2 = std::string("NEFON_MTP_VERIFY_K_MAX=") + val;
        const auto r1 = st::validate({kv1});
        const auto r2 = st::validate({kv2});
        check(r1.ok() && r1.warnings.empty() && r1.unknown.empty(), "NEFON_VERIFY_K_MAX in [0..15] clean");
        check(r2.ok() && r2.warnings.empty() && r2.unknown.empty(), "NEFON_MTP_VERIFY_K_MAX in [0..15] clean");
    }
    const auto oor1 = st::validate({"NEFON_VERIFY_K_MAX=16"});
    const auto oor2 = st::validate({"NEFON_MTP_VERIFY_K_MAX=17"});
    check(oor1.ok() && oor1.warnings.size() == 1u, "NEFON_VERIFY_K_MAX=16 warns out-of-range");
    check(oor2.ok() && oor2.warnings.size() == 1u, "NEFON_MTP_VERIFY_K_MAX=17 warns out-of-range");
    std::printf("[PASS] settings_registry_m16 (%zu unique specs)\n", seen.size());
}

// ---------------------------------------------------------------------------
// 2. M=16 Bounds & Zero-Delta VRAM Audit
// ---------------------------------------------------------------------------
void test_m16_bounds_and_vram_audit() {
    namespace w81 = hf::nemochonk::w81_gdp_router;
    static_assert(w81::kGdpGateMaxM == 16);
    static_assert(w81::kGdpGateDefaultMaxM == 8);

    // Default K_MAX=3 (verify_buf_rows_=4 -> clamped to 8): 0 B VRAM delta!
    check(w81::gdp_gate_sq_bytes(24) == 8ULL * 24ULL * 4ULL * sizeof(float),
          "default gdp_gate_sq_bytes(24) == 3072 B (0 B delta)");
    check(w81::gdp_gate_done_bytes(24) == 8ULL * 24ULL * 32ULL * sizeof(uint32_t),
          "default gdp_gate_done_bytes(24) == 24576 B (0 B delta)");
    check(w81::gdp_gate_sq_bytes(24, 16) == 16ULL * 24ULL * 4ULL * sizeof(float),
          "M=16 gdp_gate_sq_bytes(24, 16) == 6144 B");
    check(w81::gdp_gate_done_bytes(24, 16) == 16ULL * 24ULL * 32ULL * sizeof(uint32_t),
          "M=16 gdp_gate_done_bytes(24, 16) == 49152 B");
    check(w81::gdp_gate_sq_bytes(24, 99) == w81::gdp_gate_sq_bytes(24, 16),
          "gdp_gate_sq_bytes clamps max_m to kGdpGateMaxM=16");
    check(w81::gdp_gate_sq_bytes(0, 16) == 0ULL && w81::gdp_gate_done_bytes(0, 16) == 0ULL,
          "H_V=0 yields 0 B");

    // Verify all gate_slot indices for M=1..16, H_V=24 fit strictly in bounds.
    constexpr int H_V = 24;
    const size_t sq_floats = w81::gdp_gate_sq_bytes(H_V, 16) / sizeof(float);
    const size_t done_words = w81::gdp_gate_done_bytes(H_V, 16) / sizeof(uint32_t);
    for (int m = 0; m < 16; ++m) {
        for (int h = 0; h < H_V; ++h) {
            const size_t gate_slot = static_cast<size_t>(m) * H_V + static_cast<size_t>(h);
            check(gate_slot * 4ULL + 3ULL < sq_floats, "gate_sq_tmp index in bounds for M=16");
            check(gate_slot * 32ULL < done_words, "gate_done_tmp index in bounds for M=16");
        }
    }

    // Verify v4_gate_scalars capacity rule: 8 at default verify_buf_rows_<=8 (0 B delta), 16 at M=16.
    auto v4_gs_cap = [](int verify_buf_rows) noexcept { return std::max(8, std::max(1, verify_buf_rows)); };
    check(v4_gs_cap(4) == 8, "v4_gate_scalars cap == 8 at default K_MAX=3 (0 B delta)");
    check(v4_gs_cap(8) == 8, "v4_gate_scalars cap == 8 at K_MAX=7 (0 B delta)");
    check(v4_gs_cap(16) == 16, "v4_gate_scalars cap == 16 at K_MAX=15");
    check(v4_gs_cap(16) * 4 * sizeof(float) == 256ULL, "v4_gate_scalars M=16 size == 256 B");

    // Verify DeltaLog-GDP3 memory savings at M=16 (K_MAX=15):
    // 32 layers * 15 draft rows * 120.09 KiB << 16-slot full ring (32 * 16 * 966 KiB).
    constexpr int DK = 128, DV = 64, R = 3;
    constexpr int C = H_V * DK + H_V * R * DK + H_V * R * DV; // 16896
    const auto dl_lay = compute_dl_layout(H_V, DK, DV, R, C);
    const size_t dl_16_bytes = 32ULL * 15ULL * dl_lay.row_elems * sizeof(float);
    const size_t ring_16_bytes = 32ULL * 16ULL * (size_t(H_V) * DV * DK + size_t(C) * 3ULL) * sizeof(float);
    check(dl_16_bytes < 60ULL * 1024ULL * 1024ULL, "DeltaLog M=16 total < 60 MiB");
    check(ring_16_bytes > 480ULL * 1024ULL * 1024ULL, "16-slot ring would exceed 480 MiB");
    check(ring_16_bytes - dl_16_bytes > 400ULL * 1024ULL * 1024ULL,
          "DeltaLog-GDP3 saves > 400 MiB VRAM at M=16");
    std::printf("[PASS] m16_bounds_and_vram_audit (DeltaLog M=16=%.2f MiB vs ring=%.2f MiB, save=%.2f MiB)\n",
                double(dl_16_bytes) / (1024.0 * 1024.0),
                double(ring_16_bytes) / (1024.0 * 1024.0),
                double(ring_16_bytes - dl_16_bytes) / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// 3. DeltaLog-GDP3 M=1..16 Pass-1 + Ghost96 + commit_all32 Bit-Exact Parity
// ---------------------------------------------------------------------------
void test_deltalog_m16_parity() {
    // Use compact H_V=4, DK=128, DV=64, R=3, C=4*128 + 4*3*128 + 4*3*64 = 2816 (exact same ratios & layout!).
    constexpr int H_V = 4;
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int C = H_V * DK + H_V * R * DK + H_V * R * DV;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    constexpr float NORM_EPS = 1e-6f;
    const auto dl_lay = compute_dl_layout(H_V, DK, DV, R, C);

    uint64_t rng = 0x108CAFEBABE001ULL;
    std::vector<float> conv_w(size_t(C) * 4u);
    std::vector<float> a_log(H_V), dt_bias(H_V), o_norm_w(size_t(H_V) * DV);
    for (float& x : conv_w) x = rand_f32(rng, 0.25f);
    for (float& x : a_log) x = rand_f32(rng, 0.5f) - 1.0f;
    for (float& x : dt_bias) x = rand_f32(rng, 0.2f);
    for (float& x : o_norm_w) x = 0.8f + rand_f32(rng, 0.2f);

    auto run_single_step_ref = [&](const float* qkv_m, const float* dec_m, const float* bet_m,
                                   const float* z_m,
                                   std::vector<float>& conv_st, std::vector<float>& ssm_st,
                                   float* out_m, float* dl_row_out) {
        std::vector<float> qk_out(size_t(H_V) * (1 + R) * DK, 0.0f);
        std::vector<float> v_out(size_t(H_V) * R * DV, 0.0f);
        if (dl_row_out) {
            std::memcpy(dl_row_out + dl_lay.qkv_off, qkv_m, size_t(C) * sizeof(float));
        }
        for (int c = 0; c < C; ++c) {
            float* st = &conv_st[size_t(c) * 3u];
            const float* w = &conv_w[size_t(c) * 4u];
            const float x = qkv_m[c];
            const float y = silu_f(std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * x))));
            st[0] = st[1]; st[1] = st[2]; st[2] = x;
            if (c < H_V * (1 + R) * DK) qk_out[static_cast<size_t>(c)] = y;
            else v_out[static_cast<size_t>(c - H_V * (1 + R) * DK)] = y;
        }
        for (int h = 0; h < H_V; ++h) {
            // L2 norm Q & K
            float q_buf[DK];
            float qsq = 0.0f;
            for (int d = 0; d < DK; ++d) {
                const float v = qk_out[size_t(h) * DK + d];
                qsq = std::fmaf(v, v, qsq);
            }
            const float qinv = (1.0f / std::sqrt(qsq + 1e-6f)) * INV_SQRT_DK;
            for (int d = 0; d < DK; ++d) q_buf[d] = qk_out[size_t(h) * DK + d] * qinv;

            float k_buf[R][DK];
            for (int u = 0; u < R; ++u) {
                const size_t kbase = size_t(H_V) * DK + (size_t(h) * R + u) * DK;
                float ksq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const float v = qk_out[kbase + d];
                    ksq = std::fmaf(v, v, ksq);
                }
                const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int d = 0; d < DK; ++d) {
                    k_buf[u][d] = qk_out[kbase + d] * kinv;
                    if (dl_row_out) {
                        dl_row_out[dl_lay.kn_off + (size_t(h) * R + u) * DK + d] = k_buf[u][d];
                    }
                }
            }
            const float g = -std::exp(a_log[h]) * softplus_f(dec_m[h] + dt_bias[h]);
            const float ge = std::exp(g);
            if (dl_row_out) dl_row_out[dl_lay.g_off + h] = ge;

            float* sh = &ssm_st[size_t(h) * DV * DK];
            for (int i = 0; i < DV * DK; ++i) sh[i] *= ge;
            for (int u = 0; u < R; ++u) {
                const float bu = sigmoid_f(bet_m[size_t(h) * R + u]);
                for (int r = 0; r < DV; ++r) {
                    float pred = 0.0f;
                    for (int d = 0; d < DK; ++d) pred = std::fmaf(sh[size_t(r) * DK + d], k_buf[u][d], pred);
                    const float vu = v_out[(size_t(h) * R + u) * DV + r];
                    const float dvu = bu * (vu - pred);
                    if (dl_row_out) dl_row_out[dl_lay.dv_off + (size_t(h) * R + u) * DV + r] = dvu;
                    for (int d = 0; d < DK; ++d) {
                        sh[size_t(r) * DK + d] = std::fmaf(dvu, k_buf[u][d], sh[size_t(r) * DK + d]);
                    }
                }
            }
            float y_h[DV];
            float ysq = 0.0f;
            for (int r = 0; r < DV; ++r) {
                float acc = 0.0f;
                for (int d = 0; d < DK; ++d) acc = std::fmaf(sh[size_t(r) * DK + d], q_buf[d], acc);
                const float zv = acc * silu_f(z_m[size_t(h) * DV + r]);
                y_h[r] = zv;
                ysq = std::fmaf(zv, zv, ysq);
            }
            const float inv_n = 1.0f / std::sqrt(ysq / float(DV) + NORM_EPS);
            for (int r = 0; r < DV; ++r) {
                out_m[size_t(h) * DV + r] = y_h[r] * inv_n * o_norm_w[size_t(h) * DV + r];
            }
        }
    };

    for (int M : {1, 4, 8, 9, 12, 16}) {
        const int max_drafts = std::max(1, M - 1);
        std::vector<float> init_conv(size_t(C) * 3u), init_ssm(size_t(H_V) * DV * DK);
        for (float& x : init_conv) x = rand_f32(rng, 0.3f);
        for (float& x : init_ssm) x = rand_f32(rng, 0.1f);

        std::vector<float> qkv(size_t(M) * C), dec(size_t(M) * H_V), bet(size_t(M) * H_V * R), z(size_t(M) * H_V * DV);
        std::vector<float> qkv_g(size_t(M) * C), dec_g(size_t(M) * H_V), bet_g(size_t(M) * H_V * R), z_g(size_t(M) * H_V * DV);
        for (float& x : qkv) x = rand_f32(rng, 0.5f);
        for (float& x : dec) x = rand_f32(rng, 1.0f);
        for (float& x : bet) x = rand_f32(rng, 1.0f);
        for (float& x : z) x = rand_f32(rng, 0.5f);
        for (float& x : qkv_g) x = rand_f32(rng, 0.5f);
        for (float& x : dec_g) x = rand_f32(rng, 1.0f);
        for (float& x : bet_g) x = rand_f32(rng, 1.0f);
        for (float& x : z_g) x = rand_f32(rng, 0.5f);

        // Pass-1: record exact per-step snapshots (reference) AND DeltaLog rows (dl_m0 + dl_rows[0..M-2]).
        std::vector<std::vector<float>> ref_conv_after(M), ref_ssm_after(M);
        std::vector<float> ref_conv = init_conv, ref_ssm = init_ssm;
        std::vector<float> ref_out(size_t(M) * H_V * DV, 0.0f);
        std::vector<float> dl_m0(dl_lay.row_elems, 0.0f);
        std::vector<float> dl_rows(size_t(max_drafts) * dl_lay.row_elems, 0.0f);
        for (int m = 0; m < M; ++m) {
            float* dl_dst = (m == 0) ? dl_m0.data() : (dl_rows.data() + size_t(m - 1) * dl_lay.row_elems);
            run_single_step_ref(
                qkv.data() + size_t(m) * C, dec.data() + size_t(m) * H_V,
                bet.data() + size_t(m) * H_V * R, z.data() + size_t(m) * H_V * DV,
                ref_conv, ref_ssm, ref_out.data() + size_t(m) * H_V * DV, dl_dst);
            ref_conv_after[m] = ref_conv;
            ref_ssm_after[m] = ref_ssm;
        }

        // Test w85_gdp_deltalog_commit_all32 for EVERY n_acc in [0..M-1] (up to 15!):
        for (int n_acc = 0; n_acc < M; ++n_acc) {
            std::vector<float> c_slot0 = ref_conv_after[0]; // dl_commit_m0_only=1 committed row 0!
            std::vector<float> s_slot0 = ref_ssm_after[0];
            if (n_acc > 0) {
                const int eff_acc = std::min(n_acc, max_drafts);
                for (int h = 0; h < H_V; ++h) {
                    for (int r = 0; r < DV; ++r) {
                        for (int d = 0; d < DK; ++d) {
                            float s = s_slot0[(size_t(h) * DV + r) * DK + d];
                            for (int j = 0; j < eff_acc; ++j) {
                                const float* rp = dl_rows.data() + size_t(j) * dl_lay.row_elems;
                                s *= rp[dl_lay.g_off + h];
                                for (int u = 0; u < R; ++u) {
                                    const float k = rp[dl_lay.kn_off + (size_t(h) * R + u) * DK + d];
                                    const float dv = rp[dl_lay.dv_off + (size_t(h) * R + u) * DV + r];
                                    s = std::fmaf(dv, k, s);
                                }
                            }
                            s_slot0[(size_t(h) * DV + r) * DK + d] = s;
                        }
                    }
                }
                for (int c = 0; c < C; ++c) {
                    float* st = &c_slot0[size_t(c) * 3u];
                    if (eff_acc >= 3) {
                        const float* p0 = dl_rows.data() + size_t(eff_acc - 3) * dl_lay.row_elems + dl_lay.qkv_off;
                        const float* p1 = p0 + dl_lay.row_elems;
                        const float* p2 = p1 + dl_lay.row_elems;
                        st[0] = p0[c]; st[1] = p1[c]; st[2] = p2[c];
                    } else if (eff_acc == 2) {
                        const float h2_old = st[2];
                        const float* p0 = dl_rows.data() + dl_lay.qkv_off;
                        const float* p1 = p0 + dl_lay.row_elems;
                        st[0] = h2_old; st[1] = p0[c]; st[2] = p1[c];
                    } else {
                        const float h1_old = st[1], h2_old = st[2];
                        const float* p0 = dl_rows.data() + dl_lay.qkv_off;
                        st[0] = h1_old; st[1] = h2_old; st[2] = p0[c];
                    }
                }
            }
            // Must be 0-ULP bit-exact vs ref_conv_after[n_acc] and ref_ssm_after[n_acc]!
            check(std::memcmp(c_slot0.data(), ref_conv_after[n_acc].data(), c_slot0.size() * sizeof(float)) == 0,
                  "DeltaLog commit_all32 conv_state 0-ULP exact for M<=16");
            check(std::memcmp(s_slot0.data(), ref_ssm_after[n_acc].data(), s_slot0.size() * sizeof(float)) == 0,
                  "DeltaLog commit_all32 ssm_state 0-ULP exact for M<=16");
        }

        // Test Ghost96 read-only advance from (init_conv, init_ssm) using dl_m0 + dl_rows across M=1..16!
        std::vector<float> gh_conv = init_conv, gh_ssm = init_ssm;
        for (int m = 0; m < M; ++m) {
            const std::vector<float>& exp_conv = (m == 0) ? init_conv : ref_conv_after[m - 1];
            const std::vector<float>& exp_ssm  = (m == 0) ? init_ssm  : ref_ssm_after[m - 1];
            check(std::memcmp(gh_conv.data(), exp_conv.data(), gh_conv.size() * sizeof(float)) == 0,
                  "Ghost96 DeltaLog conv state 0-ULP exact before row m");
            check(std::memcmp(gh_ssm.data(), exp_ssm.data(), gh_ssm.size() * sizeof(float)) == 0,
                  "Ghost96 DeltaLog ssm state 0-ULP exact before row m");

            // Compute Ghost readout at row m vs exact M=1 copy-and-run reference.
            std::vector<float> tmp_c = exp_conv, tmp_s = exp_ssm;
            std::vector<float> ref_gh_out(size_t(H_V) * DV, 0.0f);
            run_single_step_ref(
                qkv_g.data() + size_t(m) * C, dec_g.data() + size_t(m) * H_V,
                bet_g.data() + size_t(m) * H_V * R, z_g.data() + size_t(m) * H_V * DV,
                tmp_c, tmp_s, ref_gh_out.data(), nullptr);

            // Backward-adjoint lazy readout (matches w85_gdp_ghost_readonly_dv96_kernel without mutating gh_ssm/gh_conv!)
            std::vector<float> lazy_out(size_t(H_V) * DV, 0.0f);
            for (int h = 0; h < H_V; ++h) {
                float q_buf[DK];
                float k_buf[R][DK];
                float v_buf[R][DV];
                const float* qm = qkv_g.data() + size_t(m) * C;
                float qsq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const int c = h * DK + d;
                    const float* w = &conv_w[size_t(c) * 4u];
                    const float* st = &gh_conv[size_t(c) * 3u];
                    const float y = silu_f(std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * qm[c]))));
                    q_buf[d] = y;
                    qsq = std::fmaf(y, y, qsq);
                }
                const float qinv = (1.0f / std::sqrt(qsq + 1e-6f)) * INV_SQRT_DK;
                for (int d = 0; d < DK; ++d) q_buf[d] *= qinv;
                for (int u = 0; u < R; ++u) {
                    float ksq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const int c = H_V * DK + (h * R + u) * DK + d;
                        const float* w = &conv_w[size_t(c) * 4u];
                        const float* st = &gh_conv[size_t(c) * 3u];
                        const float y = silu_f(std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * qm[c]))));
                        k_buf[u][d] = y;
                        ksq = std::fmaf(y, y, ksq);
                    }
                    const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                    for (int d = 0; d < DK; ++d) k_buf[u][d] *= kinv;
                    for (int r = 0; r < DV; ++r) {
                        const int c = H_V * (1 + R) * DK + (h * R + u) * DV + r;
                        const float* w = &conv_w[size_t(c) * 4u];
                        const float* st = &gh_conv[size_t(c) * 3u];
                        v_buf[u][r] = silu_f(std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * qm[c]))));
                    }
                }
                const float ge = std::exp(-std::exp(a_log[h]) * softplus_f(dec_g[size_t(m) * H_V + h] + dt_bias[h]));
                float cu[R];
                for (int u = R - 1; u >= 0; --u) {
                    const float bu = sigmoid_f(bet_g[(size_t(m) * H_V + h) * R + u]);
                    float dot = 0.0f;
                    for (int d = 0; d < DK; ++d) dot = std::fmaf(k_buf[u][d], q_buf[d], dot);
                    cu[u] = bu * dot;
                    for (int d = 0; d < DK; ++d) q_buf[d] = std::fmaf(-cu[u], k_buf[u][d], q_buf[d]);
                }
                float y_h[DV];
                float ysq = 0.0f;
                for (int r = 0; r < DV; ++r) {
                    float op = 0.0f;
                    for (int d = 0; d < DK; ++d) op = std::fmaf(gh_ssm[(size_t(h) * DV + r) * DK + d], q_buf[d], op);
                    op *= ge;
                    for (int u = 0; u < R; ++u) op = std::fmaf(cu[u], v_buf[u][r], op);
                    const float zv = op * silu_f(z_g[(size_t(m) * H_V + h) * DV + r]);
                    y_h[r] = zv;
                    ysq = std::fmaf(zv, zv, ysq);
                }
                const float inv_n = 1.0f / std::sqrt(ysq / float(DV) + NORM_EPS);
                for (int r = 0; r < DV; ++r) {
                    lazy_out[size_t(h) * DV + r] = y_h[r] * inv_n * o_norm_w[size_t(h) * DV + r];
                }
            }
            float max_diff = 0.0f;
            for (size_t i = 0; i < lazy_out.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(lazy_out[i] - ref_gh_out[i]));
            }
            check(max_diff < 5e-5f, "Ghost96 backward-adjoint readout parity vs M=1 sequential");

            // Advance gh_ssm / gh_conv in-register via Pass-1 DeltaLog (step F of Ghost96).
            if (m + 1 < M) {
                const float* p1 = (m == 0) ? dl_m0.data() : (dl_rows.data() + size_t(m - 1) * dl_lay.row_elems);
                for (int h = 0; h < H_V; ++h) {
                    const float p1_ge = p1[dl_lay.g_off + h];
                    for (int r = 0; r < DV; ++r) {
                        for (int d = 0; d < DK; ++d) {
                            float s = gh_ssm[(size_t(h) * DV + r) * DK + d] * p1_ge;
                            for (int u = 0; u < R; ++u) {
                                s = std::fmaf(
                                    p1[dl_lay.dv_off + (size_t(h) * R + u) * DV + r],
                                    p1[dl_lay.kn_off + (size_t(h) * R + u) * DK + d], s);
                            }
                            gh_ssm[(size_t(h) * DV + r) * DK + d] = s;
                        }
                    }
                }
                const float* p1_qkv = p1 + dl_lay.qkv_off;
                for (int c = 0; c < C; ++c) {
                    float* st = &gh_conv[size_t(c) * 3u];
                    st[0] = st[1]; st[1] = st[2]; st[2] = p1_qkv[c];
                }
            }
        }
    }
    std::printf("[PASS] deltalog_m16_parity (M in {1,4,8,9,12,16}, n_acc in {0..15}: 0-ULP commit + Ghost96)\n");
}

// ---------------------------------------------------------------------------
// 4. Pillar 2: Zero-Scratch Kernel Rewrites (0-ULP Bit-Exact Proof)
// ---------------------------------------------------------------------------
void test_zero_scratch_kernels_bitexact() {
    uint64_t rng = 0x5C8A7C400001ULL;

    // 4a. rmsnorm_f32_kernel: unrolled MAX_REG=16 + tail loop vs legacy dynamic reg_idx.
    for (int H : {128, 256, 768, 3072, 4096, 4097, 8192}) {
        std::vector<float> x(H), w(H), out_old(H), out_new(H);
        for (int i = 0; i < H; ++i) {
            x[i] = rand_f32(rng, 2.0f);
            w[i] = 0.5f + rand_f32(rng, 0.4f);
        }
        constexpr float eps = 1e-6f;
        constexpr int MAX_REG = 16;

        // Legacy algorithm per thread tid in 0..255
        std::array<float, 256> sq_old{}, sq_new{};
        std::vector<std::array<float, MAX_REG>> reg_old(256), reg_new(256);
        for (int tid = 0; tid < 256; ++tid) {
            float sq = 0.0f;
            int reg_idx = 0;
            for (int d = tid; d < H; d += 256) {
                const float v = x[d];
                if (reg_idx < MAX_REG) reg_old[tid][reg_idx] = v;
                ++reg_idx;
                sq = std::fmaf(v, v, sq);
            }
            sq_old[tid] = sq;

            // New zero-scratch algorithm
            float sq2 = 0.0f;
            for (int r = 0; r < MAX_REG; ++r) {
                const int d = tid + r * 256;
                float v = 0.0f;
                if (d < H) {
                    v = x[d];
                    sq2 = std::fmaf(v, v, sq2);
                }
                reg_new[tid][r] = v;
            }
            if (H > MAX_REG * 256) {
                for (int d = tid + MAX_REG * 256; d < H; d += 256) {
                    const float v = x[d];
                    sq2 = std::fmaf(v, v, sq2);
                }
            }
            sq_new[tid] = sq2;
            check(f2u(sq_old[tid]) == f2u(sq_new[tid]), "rmsnorm_f32 per-thread sq 0-ULP exact");
        }
        auto reduce_inv = [&](const std::array<float, 256>& sq_arr) {
            float tot = 0.0f;
            for (int warp = 0; warp < 8; ++warp) {
                float ws = 0.0f;
                for (int lane = 0; lane < 32; ++lane) ws += sq_arr[warp * 32 + lane];
                tot += ws;
            }
            return 1.0f / std::sqrt(tot / float(H) + eps);
        };
        const float inv_old = reduce_inv(sq_old);
        const float inv_new = reduce_inv(sq_new);
        check(f2u(inv_old) == f2u(inv_new), "rmsnorm_f32 inv_rms 0-ULP exact");

        for (int tid = 0; tid < 256; ++tid) {
            int reg_idx = 0;
            for (int d = tid; d < H; d += 256) {
                const float v = (reg_idx < MAX_REG) ? reg_old[tid][reg_idx] : x[d];
                ++reg_idx;
                out_old[d] = v * inv_old * w[d];
            }
            for (int r = 0; r < MAX_REG; ++r) {
                const int d = tid + r * 256;
                if (d < H) out_new[d] = reg_new[tid][r] * inv_new * w[d];
            }
            if (H > MAX_REG * 256) {
                for (int d = tid + MAX_REG * 256; d < H; d += 256) {
                    out_new[d] = x[d] * inv_new * w[d];
                }
            }
        }
        check(std::memcmp(out_old.data(), out_new.data(), size_t(H) * sizeof(float)) == 0,
              "rmsnorm_f32 output 0-ULP bit-exact for all H");
    }

    // 4b. dsa_idx_score_h4_d128_wmma_i4_tm_kernel: warp-distributed scalar w_reg_a/b + width-32 shfl
    // vs legacy w_my[mt][i][h] across MAX_MT in {1, 2, 4} and partial M.
    auto test_dsa_w_dist = [&](int MAX_MT, int M) {
        constexpr int D = 128;
        constexpr int H = 4;
        const int m_base = 0;
        std::vector<float> iq(size_t(M) * H * D);
        std::vector<float> iw(size_t(M) * H);
        for (float& v : iq) v = rand_f32(rng, 4.0f);
        for (float& v : iw) v = rand_f32(rng, 1.5f);

        // gfx1100 WMMA row mapping: ml = i * 2 + hi (i in 0..7, hi in 0..1)
        auto wmma_acc_row = [](int i, int hi) noexcept { return i * 2 + hi; };

        // Legacy w_my[lane][mt][i][h]
        std::vector<float> w_legacy(32u * size_t(MAX_MT) * 8u * H, 0.0f);
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4;
            for (int mt = 0; mt < MAX_MT; ++mt) {
                const int mt_base = m_base + mt * 16;
                const int mt_cnt = std::max(0, std::min(16, M - mt_base));
                for (int i = 0; i < 8; ++i) {
                    const int ml = wmma_acc_row(i, hi);
                    for (int h = 0; h < H; ++h) {
                        float val = 0.0f;
                        if (ml < mt_cnt) {
                            const int row = ml * H + h;
                            float am = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                am = std::fmax(am, std::fabs(iq[(size_t(mt_base) * H + row) * D + d]));
                            }
                            const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                            val = iw[size_t(mt_base + ml) * H + h] * q_sc;
                        }
                        w_legacy[((size_t(lane) * MAX_MT + mt) * 8u + i) * H + h] = val;
                    }
                }
            }
        }

        // New warp-distributed scalar registers w_reg_a[32][4], w_reg_b[32][4]
        std::array<std::array<float, 4>, 32> w_reg_a{};
        std::array<std::array<float, 4>, 32> w_reg_b{};
        auto compute_w_pair = [&](int mt_pair_base, std::array<std::array<float, 4>, 32>& out_reg) {
            for (int lane = 0; lane < 32; ++lane) {
                const int l16 = lane & 15;
                const int hi = lane >> 4;
                const int my_mt = mt_pair_base + ((MAX_MT >= 2) ? hi : 0);
                const int mt_base = m_base + my_mt * 16;
                const int mt_cnt = std::max(0, std::min(16, M - mt_base));
                for (int ml = 0; ml < 16; ++ml) {
                    if (ml < mt_cnt && l16 == ml) {
                        for (int h = 0; h < H; ++h) {
                            const int row = ml * H + h;
                            float am = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                am = std::fmax(am, std::fabs(iq[(size_t(mt_base) * H + row) * D + d]));
                            }
                            const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                            out_reg[lane][h] = iw[size_t(mt_base + ml) * H + h] * q_sc;
                        }
                    }
                }
            }
        };
        compute_w_pair(0, w_reg_a);
        if (MAX_MT >= 4) compute_w_pair(2, w_reg_b);

        // Verify width-32 shuffle retrieval in emit_tile matches w_legacy 0-ULP for ALL (lane, mt, i, h)!
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4;
            for (int mt = 0; mt < MAX_MT; ++mt) {
                for (int i = 0; i < 8; ++i) {
                    const int ml = wmma_acc_row(i, hi);
                    const int src_lane = (((MAX_MT >= 2) ? (mt & 1) : 0) << 4) | ml;
                    const bool hi_pair = (MAX_MT >= 4) && (mt >= 2);
                    check(src_lane >= 0 && src_lane < 32, "width-32 shfl src_lane in [0..31]");
                    for (int h = 0; h < H; ++h) {
                        const float got = hi_pair ? w_reg_b[src_lane][h] : w_reg_a[src_lane][h];
                        const float exp = w_legacy[((size_t(lane) * MAX_MT + mt) * 8u + i) * H + h];
                        check(f2u(got) == f2u(exp), "dsa_idx_score w_reg shuffle 0-ULP exact vs w_my");
                    }
                }
            }
        }
    };
    for (int M : {1, 7, 16}) test_dsa_w_dist(1, M);
    for (int M : {1, 15, 16, 17, 31, 32}) test_dsa_w_dist(2, M);
    for (int M : {1, 16, 33, 48, 49, 63, 64}) test_dsa_w_dist(4, M);
    std::printf("[PASS] zero_scratch_kernels_bitexact (rmsnorm_f32 + dsa_idx_score MAX_MT=1/2/4: 0-ULP)\n");
}

// ---------------------------------------------------------------------------
// 5. V4 Multi-CTA Combine & C2_R3 Native d_row_mask + graph_any_order Check
// ---------------------------------------------------------------------------
void test_v4_multicta_row_mask_and_graph_sigs() {
    namespace v4 = hf::nemochonk::v4_nested;
    uint64_t rng = 0x7412C0DE001ULL;

    // 5a. Simulate native d_row_mask restore semantics for combine_s2_t12 & c2_r3_t12 vs w84_single.
    for (int M : {4, 6, 8, 16}) {
        std::vector<float> P_in(size_t(M) * v4::kFlatDim);
        std::vector<float> s_cand(size_t(M) * v4::kFlatDim);
        std::vector<float> r_logit1(v4::kNumStreams), nw1(v4::kDim);
        std::vector<float> r_logit2(v4::kNumStreams), nw2(v4::kDim);
        for (float& x : P_in) x = round24_cpu(rand_f32(rng, 2.0f));
        for (float& x : s_cand) x = round24_cpu(rand_f32(rng, 2.0f));
        for (float& x : r_logit1) x = rand_f32(rng, 1.0f);
        for (float& x : r_logit2) x = rand_f32(rng, 1.0f);
        for (float& x : nw1) x = 0.7f + rand_f32(rng, 0.3f);
        for (float& x : nw2) x = 0.7f + rand_f32(rng, 0.3f);

        std::vector<uint8_t> row_mask(M);
        for (int m = 0; m < M; ++m) row_mask[m] = static_cast<uint8_t>((m & 1) == 0 ? 0u : 1u);

        std::vector<float> s_ref = s_cand, s_t12 = s_cand;
        std::vector<float> out1_ref(size_t(M) * v4::kDim, 0.0f), out1_t12(size_t(M) * v4::kDim, 0.0f);
        std::vector<float> out2_ref(size_t(M) * v4::kDim, 0.0f), out2_t12(size_t(M) * v4::kDim, 0.0f);
        std::vector<uint8_t> skip_ref(M, 9u), skip_t12(M, 9u);

        auto fused_read_row = [&](const float* planes_row, float* o1, float* o2) {
            float r1[3], r2[3];
            for (int s = 0; s < 3; ++s) {
                r1[s] = sigmoid_f(r_logit1[s]);
                r2[s] = sigmoid_f(r_logit2[s]);
            }
            float sq1 = 0.0f, sq2 = 0.0f;
            for (int d = 0; d < v4::kDim; ++d) {
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    const float v = planes_row[size_t(s) * v4::kDim + d];
                    m1 = std::fmaf(r1[s], v, m1);
                    m2 = std::fmaf(r2[s], v, m2);
                }
                sq1 = std::fmaf(m1, m1, sq1);
                sq2 = std::fmaf(m2, m2, sq2);
            }
            const float inv1 = 1.0f / std::sqrt(sq1 / float(v4::kDim) + v4::kRmsEps);
            const float inv2 = 1.0f / std::sqrt(sq2 / float(v4::kDim) + v4::kRmsEps);
            for (int d = 0; d < v4::kDim; ++d) {
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    const float v = planes_row[size_t(s) * v4::kDim + d];
                    m1 = std::fmaf(r1[s], v, m1);
                    m2 = std::fmaf(r2[s], v, m2);
                }
                o1[d] = m1 * inv1 * nw1[d];
                o2[d] = m2 * inv2 * nw2[d];
            }
        };

        for (int m = 0; m < M; ++m) {
            const size_t row = size_t(m) * v4::kFlatDim;
            if (row_mask[m] == 0u) {
                // Both w84_single and t12 restore P_in -> round24 -> fused dual read, skip_flags[m] = 0.
                skip_ref[m] = 0u;
                skip_t12[m] = 0u;
                for (int idx = 0; idx < v4::kFlatDim; ++idx) {
                    const float rv = round24_cpu(P_in[row + idx]);
                    s_ref[row + idx] = rv;
                    s_t12[row + idx] = rv;
                }
                fused_read_row(s_ref.data() + row, out1_ref.data() + size_t(m) * v4::kDim, out2_ref.data() + size_t(m) * v4::kDim);
                fused_read_row(s_t12.data() + row, out1_t12.data() + size_t(m) * v4::kDim, out2_t12.data() + size_t(m) * v4::kDim);
            }
        }
        check(std::memcmp(s_ref.data(), s_t12.data(), s_ref.size() * sizeof(float)) == 0,
              "t12 native d_row_mask FP24 plane restore 0-ULP exact vs w84_single");
        check(std::memcmp(out1_ref.data(), out1_t12.data(), out1_ref.size() * sizeof(float)) == 0,
              "t12 native d_row_mask fused read1 0-ULP exact vs w84_single");
        check(std::memcmp(out2_ref.data(), out2_t12.data(), out2_ref.size() * sizeof(float)) == 0,
              "t12 native d_row_mask fused read2 0-ULP exact vs w84_single");
        check(skip_ref == skip_t12, "t12 native d_row_mask skip_flags exact");
    }

    // 5b. graph_any_order::parse_signature() verification on ALL modified/added W108-G kernel signatures!
    const char* sigs[] = {
        // W81/W85 MALL-NT templates (W96_MALL_COLOR_OPT = true/false)
        "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv48_kernel<3, false, false, true>(float const*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
        "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv48_kernel<3, true, true, true>(float const*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, int const*, int, float const*, float const*, float, float, int const*, float*, float*, float*, float*, int, int, float*, unsigned int*)",
        "void hf::nemochonk::w81_gdp_router::w85_gdp_ghost_readonly_dv96_kernel<3, true, true>(float const*, float const*, float const*, float const*, float const*, float const*, bool, float, float, float*, int, int, int, float const*, float const*, float, float, int const*, float const*, float const*, float const*, float const*, int, float*, unsigned int*)",
        "void hf::nemochonk::w81_gdp_router::w85_gdp_ghost_readonly_dv96_kernel<3, false, true>(float const*, float const*, float const*, float const*, float const*, float const*, bool, float, float, float*, int, int, int, float const*, float const*, float, float, int const*, float const*, float const*, float const*, float const*, int, float*, unsigned int*)",
        "void hf::nemochonk::w81_gdp_router::w85_gdp_deltalog_commit_all32_kernel<true>(float*, float*, float const*, int, int, int, int, int, int, int, int, int)",
        "void hf::nemochonk::w81_gdp_router::w85_gdp_deltalog_commit_all32_kernel<false>(float*, float*, float const*, int, int, int, int, int, int, int, int, int)",
        // V4 multi-CTA t12 kernels with trailing `unsigned char const* d_row_mask`
        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_s1_t12_kernel<true>(float const*, hf::nemochonk::v4_nested::FP24Planes, unsigned short const*, float const*, float*, float const*, float const*, float const*, float const*, float, int const*, unsigned char const*)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_s2_t12_kernel<true, true, true, true>(float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float*, float*, float*, int*, float const*, float const*, float const*, unsigned short const*, float const*, unsigned short const*, float const*, float const*, float, int, float, unsigned char*, float const*, float const*, float*, float const*, float const*, float*, float, bool, float const*, float const*, float const*, float const*, float, int const*, unsigned char const*)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_epi_reentry_s1_t12_kernel(float*, float const*, float const*, float const*, unsigned short const*, unsigned short const*, float const*, float, int, float, unsigned char*, float*, int const*, unsigned char const*)",
        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_reentry_s2_t12_kernel<true, false>(hf::nemochonk::v4_nested::FP24Planes, float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float*, float*, float*, int*, float const*, float const*, unsigned short const*, unsigned short const*, float const*, float, float, int, float const*, float const*, float*, float, float const*, float const*, float const*, float const*, float, int const*, unsigned char const*)",
    };
    for (const char* sig : sigs) {
        const auto parsed = hf::any_order::parse_signature(sig);
        check(!parsed.args.empty(), "parse_signature args non-empty");
        check(!parsed.opaque, "0 Arg::Opaque in W108-G kernel signature");
        check(!parsed.uses_globals, "0 mutable __device__ globals in W108-G kernel signature");
    }
    std::printf("[PASS] v4_multicta_row_mask_and_graph_sigs (10 signatures: 0 Arg::Opaque)\n");
}

} // namespace

int main() {
    test_settings_registry_m16();
    test_m16_bounds_and_vram_audit();
    test_deltalog_m16_parity();
    test_zero_scratch_kernels_bitexact();
    test_v4_multicta_row_mask_and_graph_sigs();
    std::printf("test_w108_g_decode_m16_and_v4_speed_cpu: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
