// Wave-76B Track 1 CPU unit test: Frontier 3 — DeltaLog-GDP3 Stage A (NEFON_GDP_DELTALOG).
//
// Proves (0% GPU, ASan/UBSan clean):
//   1. Exact 0-ULP bit-for-bit equality (uint32 bit pattern) of DeltaLog-GDP3 Base commit
//      (m=0 committed in-place to S_slot0 + gdp_deltalog_commit_all32 for j=0..n_acc-1)
//      vs legacy multi-slot ring_save_hist across M in {1..4, 8}, all n_acc in {0..M-1},
//      both R=3 (Core v7 fast path) and R=5 (dynamic fallback), multiple layers/heads,
//      covering out[0..M-1] (including z_gate + per-head o_norm), SSM state, and conv state.
//   2. Zero-work commit invariant when n_acc == 0 (a = 1): S_slot0 and conv_slot0 already
//      equal exact (S_1, C_1) without launching the commit kernel or touching any byte.
//   3. Exact 0-ULP bit-for-bit equality of DeltaLog-Driven V4 READ_ONLY_GHOST across
//      M in {1..4, 8} and micro-passes m=2, m=3 vs multi-slot S_before(m) ring:
//        - Explicitly proves Opus #18 M>1 independence (Pass-2 row m sees Pass-1's
//          (C_before(m), S_before(m)), NOT Pass-2's writes from rows 0..m-1!).
//        - Proves Pass-1 S_slot0, conv_slot0, d_pre_ssm, d_pre_conv, dl_v4_m0, and dl_rows
//          are 100% bit-unchanged by Pass 2 and Pass 3.
//   4. Non-spec short prompt tail (save_spec_hist=false, M in {2..4}): Pass 1 commits all M
//      rows to S_slot0 AND writes DeltaLog so V4 READ_ONLY_GHOST matches legacy 0-ULP.
//   5. Exact DeltaLog layout alignment, Core v7 VRAM savings accounting (Base 120.75 -> 41.45 MiB,
//      V4 30.19 -> 8.49 MiB net, total net 101.01 MiB saved), and v4_prefix wire snapshot/restore
//      compatibility at slot=0, ring_slots=1.
//   6. Patch H (hf::any_order::parse_signature + collect_accesses) audit on exact kernel signatures:
//      0 Arg::Opaque, 0 uses_globals, known=true with RegionTable regions!

#include "graph_any_order.hpp"
#include "nemochonk_v4_prefix_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

bool bits_equal(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool vec_bits_equal(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!bits_equal(a[i], b[i])) return false;
    }
    return true;
}

// Mirror of GdpDeltaLogLayout / compute_gdp_deltalog_layout in nemochonk_kernels.cuh.
struct GdpDeltaLogLayout {
    size_t kn_off = 0;
    size_t dv_off = 0;
    size_t g_off = 0;
    size_t qkv_off = 0;
    size_t row_elems = 0;
};

constexpr GdpDeltaLogLayout compute_gdp_deltalog_layout(int H_V, int DK, int DV, int R, int C) noexcept {
    const auto align4 = [](size_t n) noexcept -> size_t { return (n + 3ULL) & ~3ULL; };
    GdpDeltaLogLayout l{};
    const size_t kn = static_cast<size_t>(H_V) * static_cast<size_t>(R) * static_cast<size_t>(DK);
    const size_t dv = static_cast<size_t>(H_V) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t ge = static_cast<size_t>(H_V);
    const size_t qk = static_cast<size_t>(C);
    l.kn_off = 0;
    l.dv_off = align4(kn);
    l.g_off = l.dv_off + align4(dv);
    l.qkv_off = l.g_off + align4(ge);
    l.row_elems = l.qkv_off + align4(qk);
    return l;
}

inline float sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

inline float silu_safe(float x) noexcept {
    return x * sigmoid_safe(x);
}

inline float softplus_safe(float x) noexcept {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

struct TestLayerInputs {
    int M = 0;
    int H_V = 0;
    int DK = 128;
    int DV = 64;
    int R = 3;
    int C = 0;
    std::vector<float> qkv_raw;    // [M, C]
    std::vector<float> conv_w;     // [C, 4]
    std::vector<float> decay_raw;  // [M, H_V]
    std::vector<float> beta_raw;   // [M, H_V, R]
    std::vector<float> a_log;      // [H_V]
    std::vector<float> dt_bias;    // [H_V]
    std::vector<float> z_gate;     // [M, H_V, DV]
    std::vector<float> o_norm_w;   // [H_V, DV]
    float norm_eps = 1e-5f;
};

TestLayerInputs make_inputs(std::mt19937& rng, int M, int H_V, int R) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    TestLayerInputs in{};
    in.M = M;
    in.H_V = H_V;
    in.DK = DK;
    in.DV = DV;
    in.R = R;
    in.C = H_V * DK + H_V * R * DK + H_V * R * DV;
    std::uniform_real_distribution<float> d(-0.6f, 0.6f);
    auto fill = [&](std::vector<float>& v, size_t n, float scale = 1.0f) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = d(rng) * scale;
    };
    fill(in.qkv_raw, size_t(M) * size_t(in.C));
    fill(in.conv_w, size_t(in.C) * 4u, 0.5f);
    fill(in.decay_raw, size_t(M) * size_t(H_V), 1.5f);
    fill(in.beta_raw, size_t(M) * size_t(H_V) * size_t(R), 1.2f);
    fill(in.a_log, size_t(H_V), 0.7f);
    fill(in.dt_bias, size_t(H_V), 0.4f);
    fill(in.z_gate, size_t(M) * size_t(H_V) * size_t(DV));
    fill(in.o_norm_w, size_t(H_V) * size_t(DV), 0.8f);
    return in;
}

// Exact bit-for-bit reference of gdp_decode_fused_h3_dk128_dv64_kernel (non-ghost).
// Models both:
//   - ring_save_hist mode (ring_slots >= M, dl_commit_m0_only == false, dl_rows == nullptr)
//   - DeltaLog-GDP3 mode  (ring_slots == 1, dl_commit_m0_only == true/false, dl_rows/dl_v4_m0 != nullptr)
void run_h3_forward_ref(
    const TestLayerInputs& in,
    std::vector<float>& conv_ring,      // [ring_slots, C * 3]
    std::vector<float>& ssm_ring,       // [ring_slots, H_V * DV * DK]
    int cur_slot,
    int ring_slots,
    std::vector<float>& out,            // [M, H_V * DV]
    std::vector<float>* pre_conv_out,   // [C * 3] (optional)
    std::vector<float>* pre_ssm_out,    // [H_V * DV * DK] (optional)
    std::vector<float>* dl_rows_out,    // [max_draft_rows * row_elems] (optional)
    std::vector<float>* dl_v4_m0_out,   // [row_elems] (optional)
    int max_draft_rows,
    bool dl_commit_m0_only)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    const int H_V = in.H_V;
    const int R = in.R;
    const int C = in.C;
    const size_t q_dim = size_t(H_V) * DK;
    const size_t k_dim = size_t(H_V) * R * DK;
    const size_t conv_stride = size_t(C) * 3u;
    const size_t ssm_stride = size_t(H_V) * DV * DK;
    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const bool ring_save = (ring_slots > 1);

    std::vector<float> conv_reg(conv_ring.begin() + cur_slot * conv_stride,
                                conv_ring.begin() + (cur_slot + 1) * conv_stride);
    std::vector<float> ssm_reg(ssm_ring.begin() + cur_slot * ssm_stride,
                               ssm_ring.begin() + (cur_slot + 1) * ssm_stride);
    if (pre_conv_out && pre_ssm_out) {
        *pre_conv_out = conv_reg;
        *pre_ssm_out = ssm_reg;
    }

    out.assign(size_t(in.M) * size_t(H_V) * DV, 0.0f);

    for (int m = 0; m < in.M; ++m) {
        const int dst_slot = (cur_slot + m) % ring_slots;
        float* dl_w = nullptr;
        if (m == 0) {
            if (dl_v4_m0_out) dl_w = dl_v4_m0_out->data();
        } else if (dl_rows_out && (m - 1) < max_draft_rows) {
            dl_w = dl_rows_out->data() + size_t(m - 1) * dl_lay.row_elems;
        }
        const float* qkv_m = in.qkv_raw.data() + size_t(m) * size_t(C);

        for (int h = 0; h < H_V; ++h) {
            std::vector<float> s_q(DK), s_k(size_t(R) * DK), s_v(size_t(R) * DV), s_b(R);
            // Q/K conv + SiLU + L2-norm
            for (int u = 0; u <= R; ++u) {
                const size_t c_base = (u == 0)
                    ? size_t(h) * DK
                    : (q_dim + (size_t(h) * R + size_t(u - 1)) * DK);
                std::vector<float> y(DK);
                float sq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const size_t c = c_base + d;
                    const float x = qkv_m[c];
                    if (dl_w) dl_w[dl_lay.qkv_off + c] = x;
                    const float* w = in.conv_w.data() + c * 4u;
                    float* st = conv_reg.data() + c * 3u;
                    const float acc = std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * x)));
                    y[d] = silu_safe(acc);
                    st[0] = st[1]; st[1] = st[2]; st[2] = x;
                    if (ring_save) {
                        float* dst = conv_ring.data() + dst_slot * conv_stride + c * 3u;
                        dst[0] = st[0]; dst[1] = st[1]; dst[2] = st[2];
                    }
                    sq = std::fmaf(y[d], y[d], sq);
                }
                float inv = 1.0f / std::sqrt(sq + 1e-6f);
                if (u == 0) inv *= INV_SQRT_DK;
                for (int d = 0; d < DK; ++d) {
                    const float yn = y[d] * inv;
                    if (u == 0) s_q[d] = yn;
                    else {
                        s_k[size_t(u - 1) * DK + d] = yn;
                        if (dl_w) dl_w[dl_lay.kn_off + (size_t(h) * R + size_t(u - 1)) * DK + d] = yn;
                    }
                }
            }
            // V conv + SiLU
            for (int u = 0; u < R; ++u) {
                for (int dv = 0; dv < DV; ++dv) {
                    const size_t c = q_dim + k_dim + (size_t(h) * R + size_t(u)) * DV + dv;
                    const float x = qkv_m[c];
                    if (dl_w) dl_w[dl_lay.qkv_off + c] = x;
                    const float* w = in.conv_w.data() + c * 4u;
                    float* st = conv_reg.data() + c * 3u;
                    s_v[size_t(u) * DV + dv] = silu_safe(
                        std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * x))));
                    st[0] = st[1]; st[1] = st[2]; st[2] = x;
                    if (ring_save) {
                        float* dst = conv_ring.data() + dst_slot * conv_stride + c * 3u;
                        dst[0] = st[0]; dst[1] = st[1]; dst[2] = st[2];
                    }
                }
            }
            // Gates
            const float raw = in.decay_raw[size_t(m) * H_V + h] + in.dt_bias[h];
            const float g = -std::exp(in.a_log[h]) * softplus_safe(raw);
            const float ge = std::exp(g);
            if (dl_w) dl_w[dl_lay.g_off + h] = ge;
            for (int u = 0; u < R; ++u) {
                s_b[u] = sigmoid_safe(in.beta_raw[(size_t(m) * H_V + h) * R + u]);
            }
            // Recurrence (exact same multiply + fmaf order as GPU kernel)
            float* sh = ssm_reg.data() + size_t(h) * DV * DK;
            for (int r = 0; r < DV; ++r) {
                float* row = sh + size_t(r) * DK;
                for (int d = 0; d < DK; ++d) row[d] *= ge;
                for (int u = 0; u < R; ++u) {
                    const float* ku = s_k.data() + size_t(u) * DK;
                    float p = 0.0f;
                    for (int d = 0; d < DK; ++d) p = std::fmaf(row[d], ku[d], p);
                    const float dvu = s_b[u] * (s_v[size_t(u) * DV + r] - p);
                    if (dl_w) dl_w[dl_lay.dv_off + (size_t(h) * R + u) * DV + r] = dvu;
                    for (int d = 0; d < DK; ++d) row[d] = std::fmaf(dvu, ku[d], row[d]);
                }
            }
            // Output + z_gate + per-head RMSNorm
            std::vector<float> zv(DV);
            float zsq = 0.0f;
            for (int r = 0; r < DV; ++r) {
                const float* row = sh + size_t(r) * DK;
                float op = 0.0f;
                for (int d = 0; d < DK; ++d) op = std::fmaf(row[d], s_q[d], op);
                const size_t ob = (size_t(m) * H_V + h) * DV + r;
                zv[r] = op * silu_safe(in.z_gate[ob]);
                zsq += zv[r] * zv[r];
            }
            const float inv_n = 1.0f / std::sqrt(zsq / float(DV) + in.norm_eps);
            for (int r = 0; r < DV; ++r) {
                const size_t ob = (size_t(m) * H_V + h) * DV + r;
                out[ob] = zv[r] * inv_n * in.o_norm_w[size_t(h) * DV + r];
            }
            if (ring_save) {
                std::memcpy(ssm_ring.data() + dst_slot * ssm_stride + size_t(h) * DV * DK,
                            sh, size_t(DV) * DK * sizeof(float));
            }
        }

        if (dl_commit_m0_only && m == 0) {
            std::memcpy(conv_ring.data() + cur_slot * conv_stride, conv_reg.data(), conv_stride * sizeof(float));
            std::memcpy(ssm_ring.data() + cur_slot * ssm_stride, ssm_reg.data(), ssm_stride * sizeof(float));
        }
    }

    if (!ring_save && !dl_commit_m0_only) {
        std::memcpy(conv_ring.data() + cur_slot * conv_stride, conv_reg.data(), conv_stride * sizeof(float));
        std::memcpy(ssm_ring.data() + cur_slot * ssm_stride, ssm_reg.data(), ssm_stride * sizeof(float));
    }
}

// Exact mirror of gdp_deltalog_commit_all32_kernel across num_layers layers.
// Returns number of kernel launches issued (0 when n_acc <= 0).
int run_deltalog_commit_all32_ref(
    std::vector<float>& ssm_slot0,     // [num_layers, H_V * DV * DK]
    std::vector<float>& conv_slot0,    // [num_layers, C * 3]
    const std::vector<float>& dl_base, // [num_layers, max_drafts, row_elems]
    int num_layers, int n_acc, int max_drafts,
    int H_V, int R, int C)
{
    if (n_acc <= 0) return 0; // 0 launches, 0 bytes, 0 us
    constexpr int DK = 128;
    constexpr int DV = 64;
    const size_t ssm_layer_elems = size_t(H_V) * DV * DK;
    const size_t conv_layer_elems = size_t(C) * 3u;
    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const size_t dl_layer_elems = size_t(max_drafts) * dl_lay.row_elems;
    const int eff_acc = std::min(n_acc, max_drafts);

    for (int g = 0; g < num_layers; ++g) {
        float* s_layer = ssm_slot0.data() + size_t(g) * ssm_layer_elems;
        float* c_layer = conv_slot0.data() + size_t(g) * conv_layer_elems;
        const float* dl_layer = dl_base.data() + size_t(g) * dl_layer_elems;
        for (int h = 0; h < H_V; ++h) {
            for (int r = 0; r < DV; ++r) {
                float* row = s_layer + (size_t(h) * DV + r) * DK;
                for (int j = 0; j < eff_acc; ++j) {
                    const float* rp = dl_layer + size_t(j) * dl_lay.row_elems;
                    const float ge = rp[dl_lay.g_off + h];
                    for (int d = 0; d < DK; ++d) row[d] *= ge;
                    for (int u = 0; u < R; ++u) {
                        const float* ku = rp + dl_lay.kn_off + (size_t(h) * R + u) * DK;
                        const float dvu = rp[dl_lay.dv_off + (size_t(h) * R + u) * DV + r];
                        for (int d = 0; d < DK; ++d) row[d] = std::fmaf(dvu, ku[d], row[d]);
                    }
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            float* st = c_layer + size_t(c) * 3u;
            float h0 = st[0], h1 = st[1], h2 = st[2];
            for (int j = 0; j < eff_acc; ++j) {
                const float* p_qkv = dl_layer + size_t(j) * dl_lay.row_elems + dl_lay.qkv_off;
                h0 = h1; h1 = h2; h2 = p_qkv[c];
            }
            st[0] = h0; st[1] = h1; st[2] = h2;
        }
    }
    return 1; // exactly 1 mega-kernel launch
}

// Exact mirror of READ_ONLY_GHOST (both ring_slot mode and DeltaLog-driven mode).
void run_h3_ghost_ref(
    const TestLayerInputs& in,
    const std::vector<float>& pre_conv_in,
    const std::vector<float>& pre_ssm_in,
    const std::vector<float>* conv_ring_in,   // non-null in legacy ring mode
    const std::vector<float>* ssm_ring_in,    // non-null in legacy ring mode
    int cur_slot, int ring_slots,
    const std::vector<float>* dl_rows_in,     // non-null in DeltaLog ghost mode
    const std::vector<float>* dl_v4_m0_in,    // non-null in DeltaLog ghost mode
    int dl_max_draft_rows,
    std::vector<float>& out)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    const int H_V = in.H_V;
    const int R = in.R;
    const int C = in.C;
    const size_t q_dim = size_t(H_V) * DK;
    const size_t k_dim = size_t(H_V) * R * DK;
    const size_t conv_stride = size_t(C) * 3u;
    const size_t ssm_stride = size_t(H_V) * DV * DK;
    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const bool dl_ghost = (dl_v4_m0_in != nullptr) &&
        (in.M == 1 || (dl_rows_in != nullptr && dl_max_draft_rows >= in.M - 1));

    std::vector<float> conv_reg = pre_conv_in;
    std::vector<float> ssm_reg = pre_ssm_in;
    out.assign(size_t(in.M) * size_t(H_V) * DV, 0.0f);

    for (int m = 0; m < in.M; ++m) {
        if (!dl_ghost && m > 0) {
            const int prev_slot_m = (cur_slot + m - 1) % ring_slots;
            conv_reg.assign(conv_ring_in->begin() + prev_slot_m * conv_stride,
                            conv_ring_in->begin() + (prev_slot_m + 1) * conv_stride);
            ssm_reg.assign(ssm_ring_in->begin() + prev_slot_m * ssm_stride,
                           ssm_ring_in->begin() + (prev_slot_m + 1) * ssm_stride);
        }
        const float* qkv_m = in.qkv_raw.data() + size_t(m) * size_t(C);
        for (int h = 0; h < H_V; ++h) {
            std::vector<float> s_q(DK), s_k(size_t(R) * DK), s_v(size_t(R) * DV), s_b(R);
            for (int u = 0; u <= R; ++u) {
                const size_t c_base = (u == 0)
                    ? size_t(h) * DK
                    : (q_dim + (size_t(h) * R + size_t(u - 1)) * DK);
                std::vector<float> y(DK);
                float sq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const size_t c = c_base + d;
                    const float x = qkv_m[c];
                    const float* w = in.conv_w.data() + c * 4u;
                    const float* st = conv_reg.data() + c * 3u;
                    y[d] = silu_safe(std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * x))));
                    sq = std::fmaf(y[d], y[d], sq);
                }
                float inv = 1.0f / std::sqrt(sq + 1e-6f);
                if (u == 0) inv *= INV_SQRT_DK;
                for (int d = 0; d < DK; ++d) {
                    if (u == 0) s_q[d] = y[d] * inv;
                    else s_k[size_t(u - 1) * DK + d] = y[d] * inv;
                }
            }
            for (int u = 0; u < R; ++u) {
                for (int dv = 0; dv < DV; ++dv) {
                    const size_t c = q_dim + k_dim + (size_t(h) * R + size_t(u)) * DV + dv;
                    const float x = qkv_m[c];
                    const float* w = in.conv_w.data() + c * 4u;
                    const float* st = conv_reg.data() + c * 3u;
                    s_v[size_t(u) * DV + dv] = silu_safe(
                        std::fmaf(w[0], st[0], std::fmaf(w[1], st[1], std::fmaf(w[2], st[2], w[3] * x))));
                }
            }
            const float raw = in.decay_raw[size_t(m) * H_V + h] + in.dt_bias[h];
            const float ge = std::exp(-std::exp(in.a_log[h]) * softplus_safe(raw));
            for (int u = 0; u < R; ++u) {
                s_b[u] = sigmoid_safe(in.beta_raw[(size_t(m) * H_V + h) * R + u]);
            }
            // Backward-adjoint lazy readout on s_q / s_b
            std::vector<float> qc = s_q;
            std::vector<float> cu(R);
            for (int u = R - 1; u >= 0; --u) {
                const float* ku = s_k.data() + size_t(u) * DK;
                float dot = 0.0f;
                for (int d = 0; d < DK; ++d) dot = std::fmaf(ku[d], qc[d], dot);
                cu[u] = s_b[u] * dot;
                for (int d = 0; d < DK; ++d) qc[d] = std::fmaf(-cu[u], ku[d], qc[d]);
            }
            const float* sh = ssm_reg.data() + size_t(h) * DV * DK;
            std::vector<float> zv(DV);
            float zsq = 0.0f;
            for (int r = 0; r < DV; ++r) {
                const float* row = sh + size_t(r) * DK;
                float op = 0.0f;
                for (int d = 0; d < DK; ++d) op = std::fmaf(row[d], qc[d], op);
                op *= ge;
                for (int u = 0; u < R; ++u) op = std::fmaf(cu[u], s_v[size_t(u) * DV + r], op);
                const size_t ob = (size_t(m) * H_V + h) * DV + r;
                zv[r] = op * silu_safe(in.z_gate[ob]);
                zsq += zv[r] * zv[r];
            }
            const float inv_n = 1.0f / std::sqrt(zsq / float(DV) + in.norm_eps);
            for (int r = 0; r < DV; ++r) {
                const size_t ob = (size_t(m) * H_V + h) * DV + r;
                out[ob] = zv[r] * inv_n * in.o_norm_w[size_t(h) * DV + r];
            }
        }
        // Advance registers from Pass-1 DeltaLog for m -> m+1 (exact FP32 multiply + fmaf!)
        if (dl_ghost && m + 1 < in.M) {
            const float* p1_row = (m == 0)
                ? dl_v4_m0_in->data()
                : (dl_rows_in->data() + size_t(m - 1) * dl_lay.row_elems);
            for (int h = 0; h < H_V; ++h) {
                const float p1_ge = p1_row[dl_lay.g_off + h];
                for (int r = 0; r < DV; ++r) {
                    float* row = ssm_reg.data() + (size_t(h) * DV + r) * DK;
                    for (int d = 0; d < DK; ++d) row[d] *= p1_ge;
                    for (int u = 0; u < R; ++u) {
                        const float* ku = p1_row + dl_lay.kn_off + (size_t(h) * R + u) * DK;
                        const float dvu = p1_row[dl_lay.dv_off + (size_t(h) * R + u) * DV + r];
                        for (int d = 0; d < DK; ++d) row[d] = std::fmaf(dvu, ku[d], row[d]);
                    }
                }
            }
            const float* p1_qkv = p1_row + dl_lay.qkv_off;
            for (int c = 0; c < C; ++c) {
                float* st = conv_reg.data() + size_t(c) * 3u;
                st[0] = st[1]; st[1] = st[2]; st[2] = p1_qkv[c];
            }
        }
    }
}

void test_base_deltalog_bit_exact() {
    std::mt19937 rng(0x76B0001u);
    constexpr int DK = 128;
    constexpr int DV = 64;
    const int configs[][2] = {{2, 3}, {3, 5}}; // (H_V, R)
    const int ms[] = {1, 2, 3, 4, 8};

    for (const auto& cfg : configs) {
        const int H_V = cfg[0];
        const int R = cfg[1];
        const int num_layers = 2;
        const int C = H_V * DK + H_V * R * DK + H_V * R * DV;
        const size_t ssm_layer_elems = size_t(H_V) * DV * DK;
        const size_t conv_layer_elems = size_t(C) * 3u;
        const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);

        for (int M : ms) {
            const int max_drafts = std::max(1, M - 1);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            std::vector<float> init_ssm(size_t(num_layers) * ssm_layer_elems);
            std::vector<float> init_conv(size_t(num_layers) * conv_layer_elems);
            for (float& v : init_ssm) v = nd(rng);
            for (float& v : init_conv) v = nd(rng);

            std::vector<TestLayerInputs> layer_in;
            for (int g = 0; g < num_layers; ++g) layer_in.push_back(make_inputs(rng, M, H_V, R));

            // Test non-zero ring wraparound start slot for legacy ring_save_hist.
            const int cur_slot = (M > 1) ? (M - 1) : 0;
            const int ring_slots = std::max(1, M);
            std::vector<std::vector<float>> ref_ssm_rings(num_layers), ref_conv_rings(num_layers), ref_outs(num_layers);
            for (int g = 0; g < num_layers; ++g) {
                ref_ssm_rings[g].assign(size_t(ring_slots) * ssm_layer_elems, -999.0f);
                ref_conv_rings[g].assign(size_t(ring_slots) * conv_layer_elems, -999.0f);
                std::memcpy(ref_ssm_rings[g].data() + cur_slot * ssm_layer_elems,
                            init_ssm.data() + g * ssm_layer_elems, ssm_layer_elems * sizeof(float));
                std::memcpy(ref_conv_rings[g].data() + cur_slot * conv_layer_elems,
                            init_conv.data() + g * conv_layer_elems, conv_layer_elems * sizeof(float));
                run_h3_forward_ref(layer_in[g], ref_conv_rings[g], ref_ssm_rings[g], cur_slot, ring_slots,
                                   ref_outs[g], nullptr, nullptr, nullptr, nullptr, 0, false);
            }

            // DeltaLog-GDP3 verify pass (single slot!).
            std::vector<float> dl_ssm0 = init_ssm;
            std::vector<float> dl_conv0 = init_conv;
            std::vector<float> dl_base(size_t(num_layers) * size_t(max_drafts) * dl_lay.row_elems, 777.0f);
            for (int g = 0; g < num_layers; ++g) {
                std::vector<float> s0(dl_ssm0.begin() + g * ssm_layer_elems, dl_ssm0.begin() + (g + 1) * ssm_layer_elems);
                std::vector<float> c0(dl_conv0.begin() + g * conv_layer_elems, dl_conv0.begin() + (g + 1) * conv_layer_elems);
                std::vector<float> dl_rows(size_t(max_drafts) * dl_lay.row_elems, 0.0f);
                std::vector<float> out_dl;
                run_h3_forward_ref(layer_in[g], c0, s0, 0, 1, out_dl, nullptr, nullptr,
                                   &dl_rows, nullptr, max_drafts, true);
                check(vec_bits_equal(out_dl, ref_outs[g]), "Base DeltaLog verify outputs 0-ULP vs ring_save_hist");
                std::memcpy(dl_ssm0.data() + g * ssm_layer_elems, s0.data(), ssm_layer_elems * sizeof(float));
                std::memcpy(dl_conv0.data() + g * conv_layer_elems, c0.data(), conv_layer_elems * sizeof(float));
                std::memcpy(dl_base.data() + size_t(g) * size_t(max_drafts) * dl_lay.row_elems,
                            dl_rows.data(), dl_rows.size() * sizeof(float));
            }

            // Test every possible accepted count n_acc in [0..M-1] (i.e. a in [1..M]).
            for (int n_acc = 0; n_acc < M; ++n_acc) {
                std::vector<float> s_work = dl_ssm0;
                std::vector<float> c_work = dl_conv0;
                const int launches = run_deltalog_commit_all32_ref(
                    s_work, c_work, dl_base, num_layers, n_acc, max_drafts, H_V, R, C);
                if (n_acc == 0) {
                    check(launches == 0, "n_acc==0 must issue 0 commit launches");
                } else {
                    check(launches == 1, "n_acc>=1 must issue exactly 1 mega-kernel launch");
                }
                const int ref_slot = (cur_slot + n_acc) % ring_slots;
                for (int g = 0; g < num_layers; ++g) {
                    std::vector<float> ref_s(ref_ssm_rings[g].begin() + ref_slot * ssm_layer_elems,
                                             ref_ssm_rings[g].begin() + (ref_slot + 1) * ssm_layer_elems);
                    std::vector<float> got_s(s_work.begin() + g * ssm_layer_elems,
                                             s_work.begin() + (g + 1) * ssm_layer_elems);
                    std::vector<float> ref_c(ref_conv_rings[g].begin() + ref_slot * conv_layer_elems,
                                             ref_conv_rings[g].begin() + (ref_slot + 1) * conv_layer_elems);
                    std::vector<float> got_c(c_work.begin() + g * conv_layer_elems,
                                             c_work.begin() + (g + 1) * conv_layer_elems);
                    check(vec_bits_equal(got_s, ref_s), "Base DeltaLog committed SSM 0-ULP vs ring_save_hist");
                    check(vec_bits_equal(got_c, ref_c), "Base DeltaLog committed conv 0-ULP vs ring_save_hist");
                }
            }
        }
    }
}

void test_v4_readonly_ghost_deltalog_and_tail() {
    std::mt19937 rng(0x76B0002u);
    constexpr int DK = 128;
    constexpr int DV = 64;
    const int H_V = 2;
    const int R = 3;
    const int C = H_V * DK + H_V * R * DK + H_V * R * DV;
    const size_t ssm_elems = size_t(H_V) * DV * DK;
    const size_t conv_elems = size_t(C) * 3u;
    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const int ms[] = {1, 2, 3, 4, 8};

    for (int M : ms) {
        const int max_drafts = std::max(1, M - 1);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> init_ssm(ssm_elems), init_conv(conv_elems);
        for (float& v : init_ssm) v = nd(rng);
        for (float& v : init_conv) v = nd(rng);

        TestLayerInputs in_p1 = make_inputs(rng, M, H_V, R);
        TestLayerInputs in_p2 = make_inputs(rng, M, H_V, R); // completely different Pass-2 inputs (Opus #18 test!)
        TestLayerInputs in_p3 = make_inputs(rng, M, H_V, R); // completely different Pass-3 inputs!

        // Legacy ring Pass 1 + Ghost Pass 2 & Pass 3 (wraparound cur_slot)
        const int cur_slot = (M > 1) ? (M - 1) : 0;
        const int ring_slots = std::max(1, M);
        std::vector<float> ref_conv_ring(size_t(ring_slots) * conv_elems, -123.0f);
        std::vector<float> ref_ssm_ring(size_t(ring_slots) * ssm_elems, -123.0f);
        std::memcpy(ref_conv_ring.data() + cur_slot * conv_elems, init_conv.data(), conv_elems * sizeof(float));
        std::memcpy(ref_ssm_ring.data() + cur_slot * ssm_elems, init_ssm.data(), ssm_elems * sizeof(float));
        std::vector<float> ref_pre_c, ref_pre_s, ref_out_p1, ref_out_p2, ref_out_p3;
        run_h3_forward_ref(in_p1, ref_conv_ring, ref_ssm_ring, cur_slot, ring_slots,
                           ref_out_p1, &ref_pre_c, &ref_pre_s, nullptr, nullptr, 0, false);
        run_h3_ghost_ref(in_p2, ref_pre_c, ref_pre_s, &ref_conv_ring, &ref_ssm_ring,
                         cur_slot, ring_slots, nullptr, nullptr, 0, ref_out_p2);
        run_h3_ghost_ref(in_p3, ref_pre_c, ref_pre_s, &ref_conv_ring, &ref_ssm_ring,
                         cur_slot, ring_slots, nullptr, nullptr, 0, ref_out_p3);

        // Test BOTH verify (save_spec_hist=true -> dl_commit_m0_only=true) and short prompt tail (dl_commit_m0_only=false).
        for (int spec_mode = 0; spec_mode < 2; ++spec_mode) {
            const bool dl_commit_m0 = (spec_mode == 1);
            if (!dl_commit_m0 && M == 1) continue;
            std::vector<float> dl_conv0 = init_conv, dl_ssm0 = init_ssm;
            std::vector<float> dl_pre_c, dl_pre_s, dl_out_p1, dl_out_p2, dl_out_p3;
            std::vector<float> dl_rows(size_t(max_drafts) * dl_lay.row_elems, 0.0f);
            std::vector<float> dl_v4_m0(dl_lay.row_elems, 0.0f);

            run_h3_forward_ref(in_p1, dl_conv0, dl_ssm0, 0, 1, dl_out_p1,
                               &dl_pre_c, &dl_pre_s, &dl_rows, &dl_v4_m0, max_drafts, dl_commit_m0);

            const std::vector<float> snap_ssm0 = dl_ssm0;
            const std::vector<float> snap_conv0 = dl_conv0;
            const std::vector<float> snap_pre_s = dl_pre_s;
            const std::vector<float> snap_pre_c = dl_pre_c;
            const std::vector<float> snap_dl_rows = dl_rows;
            const std::vector<float> snap_dl_m0 = dl_v4_m0;

            run_h3_ghost_ref(in_p2, dl_pre_c, dl_pre_s, nullptr, nullptr, 0, 1,
                             &dl_rows, &dl_v4_m0, max_drafts, dl_out_p2);
            run_h3_ghost_ref(in_p3, dl_pre_c, dl_pre_s, nullptr, nullptr, 0, 1,
                             &dl_rows, &dl_v4_m0, max_drafts, dl_out_p3);

            check(vec_bits_equal(dl_out_p1, ref_out_p1), "V4 Pass-1 outputs 0-ULP vs legacy");
            check(vec_bits_equal(dl_out_p2, ref_out_p2), "V4 m=2 READ_ONLY_GHOST 0-ULP vs ring_save_hist");
            check(vec_bits_equal(dl_out_p3, ref_out_p3), "V4 m=3 READ_ONLY_GHOST 0-ULP vs ring_save_hist");
            check(vec_bits_equal(dl_ssm0, snap_ssm0) && vec_bits_equal(dl_conv0, snap_conv0),
                  "V4 Ghost passes must leave S_slot0/conv_slot0 untouched");
            check(vec_bits_equal(dl_pre_s, snap_pre_s) && vec_bits_equal(dl_pre_c, snap_pre_c),
                  "V4 Ghost passes must leave d_pre_ssm/d_pre_conv untouched");
            check(vec_bits_equal(dl_rows, snap_dl_rows) && vec_bits_equal(dl_v4_m0, snap_dl_m0),
                  "V4 Ghost passes must leave DeltaLog untouched");

            if (!dl_commit_m0) {
                const int end_slot = (cur_slot + M - 1) % ring_slots;
                std::vector<float> ref_end_s(ref_ssm_ring.begin() + end_slot * ssm_elems,
                                             ref_ssm_ring.begin() + (end_slot + 1) * ssm_elems);
                std::vector<float> ref_end_c(ref_conv_ring.begin() + end_slot * conv_elems,
                                             ref_conv_ring.begin() + (end_slot + 1) * conv_elems);
                check(vec_bits_equal(dl_ssm0, ref_end_s) && vec_bits_equal(dl_conv0, ref_end_c),
                      "Non-spec short prompt tail must commit all M rows to S_slot0");
            } else {
                // Opus #18 M>1 independence proof: corrupting Pass-2's state (if it had mutated) would change row m>=1.
                // Confirm Pass-2's row m=1 output differs if we instead fed Pass-2's own delta log!
                if (M >= 2) {
                    std::vector<float> p2_mut_c = dl_pre_c, p2_mut_s = dl_pre_s, p2_self_out;
                    std::vector<float> p2_rows(size_t(max_drafts) * dl_lay.row_elems, 0.0f);
                    std::vector<float> p2_m0(dl_lay.row_elems, 0.0f);
                    run_h3_forward_ref(in_p2, p2_mut_c, p2_mut_s, 0, 1, p2_self_out,
                                       nullptr, nullptr, &p2_rows, &p2_m0, max_drafts, false);
                    bool any_diff_m1 = false;
                    for (int i = 0; i < H_V * DV; ++i) {
                        if (!bits_equal(dl_out_p2[size_t(H_V * DV) + i], p2_self_out[size_t(H_V * DV) + i])) {
                            any_diff_m1 = true;
                            break;
                        }
                    }
                    check(any_diff_m1, "Opus #18 proof: Pass-2 row m=1 must differ from self-advancing Pass-2");
                }
            }
        }
    }
}

void test_vram_budget_and_prefix_cache() {
    using namespace hf::nemochonk::v4_prefix;
    constexpr int num_layers = 32;
    constexpr int num_pairs = 8;
    constexpr int H_V = 24, DK = 128, DV = 64, R = 3;
    constexpr int C = H_V * DK + H_V * R * DK + H_V * R * DV; // 16896
    constexpr int max_m = 4;
    constexpr int max_drafts = max_m - 1;

    const GdpDeltaLogLayout lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    check(C == 16896, "Core v7 C == 16896");
    check(lay.kn_off == 0 && (lay.kn_off % 4 == 0), "kn_off 16B aligned");
    check(lay.dv_off == 9216 && (lay.dv_off % 4 == 0), "dv_off 16B aligned");
    check(lay.g_off == 13824 && (lay.g_off % 4 == 0), "g_off 16B aligned");
    check(lay.qkv_off == 13848 && (lay.qkv_off % 4 == 0), "qkv_off 16B aligned");
    check(lay.row_elems == 30744 && lay.row_elems * sizeof(float) == 122976u, "Core v7 row == 122,976 B");

    const size_t base_ssm_1 = size_t(num_layers) * size_t(H_V) * DV * DK * sizeof(float);
    const size_t base_conv_1 = size_t(num_layers) * size_t(C) * 3u * sizeof(float);
    const size_t base_slot_bytes = base_ssm_1 + base_conv_1;
    const size_t base_dl_bytes = size_t(num_layers) * size_t(max_drafts) * lay.row_elems * sizeof(float);
    const size_t orig_base_4 = 4u * base_slot_bytes;
    const size_t new_base = base_slot_bytes + base_dl_bytes;
    const double base_saved_mib = double(orig_base_4 - new_base) / (1024.0 * 1024.0);
    check(orig_base_4 == 126615552u, "Legacy 4-slot Base ring == 120.75 MiB");
    check(base_dl_bytes == 11805696u, "Base DeltaLog 32x3 == 11.2588 MiB");
    check(base_saved_mib > 79.30 && base_saved_mib < 79.31, "Base net savings == 79.30 MiB");

    const size_t v4_ssm_1 = size_t(num_pairs) * size_t(H_V) * DV * DK * sizeof(float);
    const size_t v4_conv_1 = size_t(num_pairs) * size_t(C) * 3u * sizeof(float);
    const size_t v4_slot_bytes = v4_ssm_1 + v4_conv_1;
    const size_t v4_m0_bytes = size_t(num_pairs) * lay.row_elems * sizeof(float);
    const size_t orig_v4_4 = 4u * v4_slot_bytes;
    const size_t new_v4 = v4_slot_bytes + v4_m0_bytes;
    const double v4_ring_saved_mib = double(orig_v4_4 - v4_slot_bytes) / (1024.0 * 1024.0);
    const double v4_net_saved_mib = double(orig_v4_4 - new_v4) / (1024.0 * 1024.0);
    const double total_net_saved_mib = base_saved_mib + v4_net_saved_mib;
    check(v4_ring_saved_mib > 22.64 && v4_ring_saved_mib < 22.65, "V4 ring savings == 22.64 MiB");
    check(v4_net_saved_mib > 21.70 && v4_net_saved_mib < 21.71, "V4 net savings (after m0 log) == 21.70 MiB");
    check(total_net_saved_mib > 101.00 && total_net_saved_mib < 101.01, "Total net savings == 101.01 MiB");

    // Prefix-cache wire envelope check at slot=0, ring_slots=1.
    const size_t v4_ssm_floats = size_t(num_pairs) * size_t(H_V) * DV * DK;
    const size_t v4_conv_floats = size_t(num_pairs) * size_t(C) * 3u;
    const size_t wire_bytes = v4_extra_bytes(/*v4_enabled=*/true, v4_ssm_floats, v4_conv_floats, /*include_wire_header=*/true);
    check(wire_bytes == kV4WireHeaderBytes + kCoreV7V4BlobBytes, "V4 wire bytes independent of ring_slots==1");
    std::vector<uint8_t> wire(wire_bytes, 0);
    V4WireHeader hdr{};
    hdr.v4_cache_class_id = 0x123456789ABCDEF0ULL;
    hdr.ssm_floats = v4_ssm_floats;
    hdr.conv_floats = v4_conv_floats;
    std::memcpy(wire.data(), &hdr, sizeof(hdr));
    check(can_restore_v4_wire(wire.data(), wire.size(), /*v4_enabled=*/true,
                              hdr.v4_cache_class_id, v4_ssm_floats, v4_conv_floats),
          "V4 prefix wire restore valid at ring_slots==1");
}

void test_graph_any_order_signatures() {
    using namespace hf::any_order;
    const char* h3_full =
        "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_dk128_dv64_kernel<false, false, "
        "(hf::nemochonk::(anonymous namespace)::H3Stage)0, false>("
        "float const*, float*, float const*, float*, float const*, float const*, float const*, float const*, "
        "bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, "
        "int const*, int, float const*, float const*, float, float, int const*, hf::nemochonk::BatchGdpDeltaOut, "
        "int const*, float*, float*, float*, float*, int, int)";
    const char* h3_ghost =
        "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_dk128_dv64_kernel<false, false, "
        "(hf::nemochonk::(anonymous namespace)::H3Stage)0, true>("
        "float const*, float*, float const*, float*, float const*, float const*, float const*, float const*, "
        "bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, "
        "int const*, int, float const*, float const*, float, float, int const*, hf::nemochonk::BatchGdpDeltaOut, "
        "int const*, float*, float*, float*, float*, int, int)";
    const char* commit_sig =
        "void hf::nemochonk::(anonymous namespace)::gdp_deltalog_commit_all32_kernel<3, true>("
        "float*, float*, float const*, int, int, int, int, int, int, int, int, int, int, int)";

    for (const char* sig_str : {h3_full, h3_ghost, commit_sig}) {
        const Signature s = parse_signature(sig_str);
        check(!s.opaque, "signature must not be opaque");
        check(!s.uses_globals, "signature must not use __device__ globals");
        for (Arg a : s.args) check(a != Arg::Opaque, "no Arg::Opaque parameter allowed");
    }

    // Verify RegionTable + collect_accesses resolves the commit kernel to known=true.
    const Signature cs = parse_signature(commit_sig);
    float fake_ssm[4]{}, fake_conv[4]{}, fake_dl[4]{};
    int iv = 1;
    void* p_ssm = fake_ssm;
    void* p_conv = fake_conv;
    const void* p_dl = fake_dl;
    void* args[] = {&p_ssm, &p_conv, &p_dl, &iv, &iv, &iv, &iv, &iv, &iv, &iv, &iv, &iv, &iv, &iv};
    RegionTable rt;
    rt.add(fake_ssm, sizeof(fake_ssm));
    rt.add(fake_conv, sizeof(fake_conv));
    rt.add(fake_dl, sizeof(fake_dl));
    std::vector<Access> acc;
    const bool known = collect_accesses(cs, args, [&](const void* p, Region& r) { return rt.find(p, r); }, acc);
    check(known && acc.size() == 3 && acc[0].write && acc[1].write && !acc[2].write,
          "gdp_deltalog_commit_all32_kernel collect_accesses known=true with exact R/W flags");
}

} // namespace

int main() {
    test_base_deltalog_bit_exact();
    test_v4_readonly_ghost_deltalog_and_tail();
    test_vram_budget_and_prefix_cache();
    test_graph_any_order_signatures();
    std::printf("[test_w76b_deltalog_gdp3_cpu] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
