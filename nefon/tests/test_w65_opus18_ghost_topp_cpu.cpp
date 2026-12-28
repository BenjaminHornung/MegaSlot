// Standalone CPU verifier for Wave-65 Phase-1 Track 4 (Opus #18 exactness fixes):
//   1. READONLY_GHOST true base_state_ghost fix (gdp_decode_fused_h3_dk128_dv64_kernel):
//      Pass 1 saves pre-batch (C_before(0), S_before(0)) to (d_pre_conv_out, d_pre_ssm_out)
//      before overwriting cur_slot. Each ghost row m=0..M-1 loads (C_before(m), S_before(m)):
//        - m == 0: (d_pre_conv_in, d_pre_ssm_in)
//        - m > 0:  ring slot (cur_slot + m - 1) % ring_slots == (C_after_p1(m-1), S_after_p1(m-1))
//      and runs backward-adjoint lazy readout without mutating VGPR state, ring, or pre-state.
//      Negative tests verify that reading (cur_slot + m) % ring_slots (the Wave-65 Bug #1)
//      corrupts conv1d (duplicate tap 2/3) and SSM output (double decay/Householder update).
//   2. EXPERT_TOPP weight-order fix (nemochonk_router_topk_w32_e512_kernel<true>):
//      Sorts selected top-K experts strictly by descending unbiased weight
//      (deterministic tie-break: smaller expert ID) before recomputing sum_w
//      and applying the cumsum >= eff_tau cut (respecting min_k and renorm_mode).
//
// Build & run (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined nefon/tests/test_w65_opus18_ghost_topp_cpu.cpp -o /tmp/w65_t4_cpu && /tmp/w65_t4_cpu

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

inline float silu_safe(float x) {
    const float c = std::max(-80.0f, std::min(80.0f, x));
    return x / (1.0f + std::exp(-c));
}

inline float sigmoid_safe(float x) {
    const float c = std::max(-80.0f, std::min(80.0f, x));
    return 1.0f / (1.0f + std::exp(-c));
}

inline float softplus_safe(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

// ============================================================================
// Part 1: Exact CPU mirror of gdp_decode_fused_h3_dk128_dv64_kernel
// ============================================================================

struct H3Params {
    int H_V = 2;
    int DK = 128;
    int DV = 64;
    int R = 3;
    float norm_eps = 1e-5f;
    float lower_bound = -10.0f;
    bool has_lower_bound = false;
    float decay_shift = 0.0f;
    float cder_ratio = 1.0f;

    int q_dim() const { return H_V * DK; }
    int k_dim() const { return H_V * R * DK; }
    int v_dim() const { return H_V * R * DV; }
    int C() const { return q_dim() + k_dim() + v_dim(); }
    size_t conv_stride() const { return static_cast<size_t>(C()) * 3ULL; }
    size_t ssm_stride() const { return static_cast<size_t>(H_V) * DV * DK; }
};

struct H3Weights {
    std::vector<float> conv_w;   // [C, 4]
    std::vector<float> a_log;    // [H_V]
    std::vector<float> dt_bias;  // [H_V]
    std::vector<float> o_norm_w; // [H_V, DV]
};

struct H3Inputs {
    std::vector<float> qkv_raw;   // [M, C]
    std::vector<float> decay_raw; // [M, H_V]
    std::vector<float> beta_raw;  // [M, H_V, R]
    std::vector<float> z_gate;    // [M, H_V, DV]
};

enum class GhostMode {
    Commit,            // READ_ONLY_GHOST=false: saves before(0) to pre_*, writes after_p1(m) to cur_slot + m
    PostRowBuggyGhost, // Wave-65 Bug #1: loads (cur_slot + m) % ring_slots (already after_p1(m)!) -> double conv/SSM
    BuggyGhost,        // Pre-fix 68be57c: loads cur_slot once, mutates registers for m < M-1, lazy on m == M-1
    FixedGhost,        // Wave-65B fix: m==0 loads pre_*, m>0 loads (cur_slot + m - 1) % ring_slots, lazy on ALL m
};

bool run_h3_kernel_cpu(
    const H3Params& p,
    const H3Weights& w,
    const H3Inputs& in,
    int M,
    std::vector<float>& conv_ring,
    std::vector<float>& ssm_ring,
    int cur_slot,
    int ring_slots,
    bool has_z_norm,
    GhostMode mode,
    std::vector<float>& out,
    std::vector<float>* pre_conv = nullptr,
    std::vector<float>* pre_ssm = nullptr)
{
    if (M < 1 || M > 8) return false;
    if (mode == GhostMode::FixedGhost) {
        if (pre_conv == nullptr || pre_ssm == nullptr ||
            pre_conv->size() < p.conv_stride() || pre_ssm->size() < p.ssm_stride()) {
            return false; // Mirrors launch_gdp_decode_fused_h3_ghost_readonly fail-closed guard
        }
        if (M > 1 && ring_slots < M) {
            return false; // Mirrors launch_gdp_decode_fused_h3_ghost_readonly fail-closed guard
        }
    }

    const int DK = p.DK;
    const int DV = p.DV;
    const int R = p.R;
    const int H_V = p.H_V;
    const int C = p.C();
    const int q_dim = p.q_dim();
    const int k_dim = p.k_dim();
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(DK));
    const size_t cs = p.conv_stride();
    const size_t ss = p.ssm_stride();

    out.assign(static_cast<size_t>(M) * H_V * DV, 0.0f);

    for (int h = 0; h < H_V; ++h) {
        // Initial load: FixedGhost row m==0 reads pre_*, all others read cur_slot
        const int slot0 = (ring_slots > 1) ? (cur_slot % ring_slots) : 0;
        const float* init_ssm_base = (mode == GhostMode::FixedGhost)
            ? pre_ssm->data()
            : (ssm_ring.data() + static_cast<size_t>(slot0) * ss);
        const float* init_conv_base = (mode == GhostMode::FixedGhost)
            ? pre_conv->data()
            : (conv_ring.data() + static_cast<size_t>(slot0) * cs);
        std::vector<float> ssm(static_cast<size_t>(DV) * DK);
        std::memcpy(ssm.data(), init_ssm_base + static_cast<size_t>(h) * DV * DK,
                    static_cast<size_t>(DV) * DK * sizeof(float));

        auto load_conv_q = [&](const float* base, int d) -> std::array<float, 3> {
            const int ch = h * DK + d;
            const float* src = base + static_cast<size_t>(ch) * 3ULL;
            return {src[0], src[1], src[2]};
        };
        auto load_conv_k = [&](const float* base, int u, int d) -> std::array<float, 3> {
            const int ch = q_dim + (h * R + u) * DK + d;
            const float* src = base + static_cast<size_t>(ch) * 3ULL;
            return {src[0], src[1], src[2]};
        };
        auto load_conv_v = [&](const float* base, int u, int d) -> std::array<float, 3> {
            const int ch = q_dim + k_dim + (h * R + u) * DV + d;
            const float* src = base + static_cast<size_t>(ch) * 3ULL;
            return {src[0], src[1], src[2]};
        };

        std::vector<std::array<float, 3>> hq(DK), hk(static_cast<size_t>(R) * DK), hv(static_cast<size_t>(R) * DV);
        auto load_all_conv = [&](const float* base) {
            for (int d = 0; d < DK; ++d) hq[d] = load_conv_q(base, d);
            for (int u = 0; u < R; ++u)
                for (int d = 0; d < DK; ++d) hk[static_cast<size_t>(u) * DK + d] = load_conv_k(base, u, d);
            for (int u = 0; u < R; ++u)
                for (int d = 0; d < DV; ++d) hv[static_cast<size_t>(u) * DV + d] = load_conv_v(base, u, d);
        };
        load_all_conv(init_conv_base);

        // Pass 1 snapshots pre-batch (C_before(0), S_before(0)) before row 0 overwrites cur_slot.
        if (mode == GhostMode::Commit && pre_conv != nullptr && pre_ssm != nullptr) {
            std::memcpy(pre_ssm->data() + static_cast<size_t>(h) * DV * DK,
                        ssm.data(), static_cast<size_t>(DV) * DK * sizeof(float));
            for (int d = 0; d < DK; ++d) {
                const int ch = h * DK + d;
                float* dst = pre_conv->data() + static_cast<size_t>(ch) * 3ULL;
                dst[0] = hq[d][0]; dst[1] = hq[d][1]; dst[2] = hq[d][2];
            }
            for (int u = 0; u < R; ++u) {
                for (int d = 0; d < DK; ++d) {
                    const int ch = q_dim + (h * R + u) * DK + d;
                    float* dst = pre_conv->data() + static_cast<size_t>(ch) * 3ULL;
                    const auto& hs = hk[static_cast<size_t>(u) * DK + d];
                    dst[0] = hs[0]; dst[1] = hs[1]; dst[2] = hs[2];
                }
                for (int d = 0; d < DV; ++d) {
                    const int ch = q_dim + k_dim + (h * R + u) * DV + d;
                    float* dst = pre_conv->data() + static_cast<size_t>(ch) * 3ULL;
                    const auto& hs = hv[static_cast<size_t>(u) * DV + d];
                    dst[0] = hs[0]; dst[1] = hs[1]; dst[2] = hs[2];
                }
            }
        }

        const bool is_pure_ghost = (mode == GhostMode::FixedGhost) || (mode == GhostMode::PostRowBuggyGhost);

        for (int m = 0; m < M; ++m) {
            const int slot_m = (ring_slots > 1) ? ((cur_slot + m) % ring_slots) : 0;

            if (mode == GhostMode::FixedGhost && m > 0) {
                const int prev_slot_m = (ring_slots > 1) ? ((cur_slot + m - 1) % ring_slots) : 0;
                std::memcpy(ssm.data(),
                            ssm_ring.data() + static_cast<size_t>(prev_slot_m) * ss + static_cast<size_t>(h) * DV * DK,
                            static_cast<size_t>(DV) * DK * sizeof(float));
                load_all_conv(conv_ring.data() + static_cast<size_t>(prev_slot_m) * cs);
            } else if (mode == GhostMode::PostRowBuggyGhost && m > 0) {
                std::memcpy(ssm.data(),
                            ssm_ring.data() + static_cast<size_t>(slot_m) * ss + static_cast<size_t>(h) * DV * DK,
                            static_cast<size_t>(DV) * DK * sizeof(float));
                load_all_conv(conv_ring.data() + static_cast<size_t>(slot_m) * cs);
            }

            const float* qkv_m = in.qkv_raw.data() + static_cast<size_t>(m) * C;

            // Section A: Q/K conv1d + SiLU + L2 norm
            std::vector<float> sq(DK, 0.0f);
            std::vector<std::vector<float>> sk(R, std::vector<float>(DK, 0.0f));
            {
                float nsq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const int ch = h * DK + d;
                    const float* cw = w.conv_w.data() + static_cast<size_t>(ch) * 4ULL;
                    const float x = qkv_m[ch];
                    const float y = silu_safe(std::fma(cw[0], hq[d][0], std::fma(cw[1], hq[d][1], std::fma(cw[2], hq[d][2], cw[3] * x))));
                    if (!is_pure_ghost) {
                        hq[d] = {hq[d][1], hq[d][2], x};
                    }
                    sq[d] = y;
                    nsq = std::fma(y, y, nsq);
                }
                const float inv = (1.0f / std::sqrt(nsq + 1e-6f)) * inv_sqrt_dk;
                for (int d = 0; d < DK; ++d) sq[d] *= inv;
            }
            for (int u = 0; u < R; ++u) {
                float nsq = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    const int ch = q_dim + (h * R + u) * DK + d;
                    const float* cw = w.conv_w.data() + static_cast<size_t>(ch) * 4ULL;
                    const float x = qkv_m[ch];
                    const auto& hs = hk[static_cast<size_t>(u) * DK + d];
                    const float y = silu_safe(std::fma(cw[0], hs[0], std::fma(cw[1], hs[1], std::fma(cw[2], hs[2], cw[3] * x))));
                    if (!is_pure_ghost) {
                        hk[static_cast<size_t>(u) * DK + d] = {hs[1], hs[2], x};
                    }
                    sk[u][d] = y;
                    nsq = std::fma(y, y, nsq);
                }
                const float inv = 1.0f / std::sqrt(nsq + 1e-6f);
                for (int d = 0; d < DK; ++d) sk[u][d] *= inv;
            }

            // Section B: V conv1d + SiLU
            std::vector<std::vector<float>> sv(R, std::vector<float>(DV, 0.0f));
            for (int u = 0; u < R; ++u) {
                for (int d = 0; d < DV; ++d) {
                    const int ch = q_dim + k_dim + (h * R + u) * DV + d;
                    const float* cw = w.conv_w.data() + static_cast<size_t>(ch) * 4ULL;
                    const float x = qkv_m[ch];
                    const auto& hs = hv[static_cast<size_t>(u) * DV + d];
                    sv[u][d] = silu_safe(std::fma(cw[0], hs[0], std::fma(cw[1], hs[1], std::fma(cw[2], hs[2], cw[3] * x))));
                    if (!is_pure_ghost) {
                        hv[static_cast<size_t>(u) * DV + d] = {hs[1], hs[2], x};
                    }
                }
            }

            // Section C: decay & beta
            const float raw = in.decay_raw[static_cast<size_t>(m) * H_V + h] + w.dt_bias[h];
            float g = -std::exp(w.a_log[h]) * softplus_safe(raw);
            if (p.has_lower_bound) g = std::max(g, p.lower_bound);
            if (p.decay_shift != 0.0f) g = std::min(g + p.decay_shift, 0.0f);
            if (p.cder_ratio < 1.0f) g *= p.cder_ratio;
            const float ge = std::exp(g);

            std::vector<float> sb(R);
            for (int u = 0; u < R; ++u) {
                sb[u] = sigmoid_safe(in.beta_raw[(static_cast<size_t>(m) * H_V + h) * R + u]);
            }

            // Save conv snapshot in Commit mode
            if (mode == GhostMode::Commit) {
                for (int d = 0; d < DK; ++d) {
                    const int ch = h * DK + d;
                    float* dst = conv_ring.data() + static_cast<size_t>(slot_m) * cs + static_cast<size_t>(ch) * 3ULL;
                    dst[0] = hq[d][0]; dst[1] = hq[d][1]; dst[2] = hq[d][2];
                }
                for (int u = 0; u < R; ++u) {
                    for (int d = 0; d < DK; ++d) {
                        const int ch = q_dim + (h * R + u) * DK + d;
                        float* dst = conv_ring.data() + static_cast<size_t>(slot_m) * cs + static_cast<size_t>(ch) * 3ULL;
                        const auto& hs = hk[static_cast<size_t>(u) * DK + d];
                        dst[0] = hs[0]; dst[1] = hs[1]; dst[2] = hs[2];
                    }
                    for (int d = 0; d < DV; ++d) {
                        const int ch = q_dim + k_dim + (h * R + u) * DV + d;
                        float* dst = conv_ring.data() + static_cast<size_t>(slot_m) * cs + static_cast<size_t>(ch) * 3ULL;
                        const auto& hs = hv[static_cast<size_t>(u) * DV + d];
                        dst[0] = hs[0]; dst[1] = hs[1]; dst[2] = hs[2];
                    }
                }
            }

            // Section D: recurrence / backward-adjoint readout
            std::vector<float> o_row(DV, 0.0f);
            const bool use_lazy = is_pure_ghost || (mode == GhostMode::BuggyGhost && m == M - 1);
            if (use_lazy) {
                std::vector<float> qc = sq;
                std::vector<float> cu(R, 0.0f);
                for (int u = R - 1; u >= 0; --u) {
                    float dot = 0.0f;
                    for (int d = 0; d < DK; ++d) dot = std::fma(sk[u][d], qc[d], dot);
                    cu[u] = sb[u] * dot;
                    for (int d = 0; d < DK; ++d) qc[d] = std::fma(-cu[u], sk[u][d], qc[d]);
                }
                for (int r = 0; r < DV; ++r) {
                    float op = 0.0f;
                    const float* sr = ssm.data() + static_cast<size_t>(r) * DK;
                    for (int d = 0; d < DK; ++d) op = std::fma(sr[d], qc[d], op);
                    op *= ge;
                    for (int u = 0; u < R; ++u) op = std::fma(cu[u], sv[u][r], op);
                    o_row[r] = op;
                }
            } else {
                for (float& x : ssm) x *= ge;
                for (int u = 0; u < R; ++u) {
                    const float bu = sb[u];
                    for (int r = 0; r < DV; ++r) {
                        float* sr = ssm.data() + static_cast<size_t>(r) * DK;
                        float pr = 0.0f;
                        for (int d = 0; d < DK; ++d) pr = std::fma(sr[d], sk[u][d], pr);
                        const float dvr = bu * (sv[u][r] - pr);
                        for (int d = 0; d < DK; ++d) sr[d] = std::fma(dvr, sk[u][d], sr[d]);
                    }
                }
                for (int r = 0; r < DV; ++r) {
                    const float* sr = ssm.data() + static_cast<size_t>(r) * DK;
                    float op = 0.0f;
                    for (int d = 0; d < DK; ++d) op = std::fma(sr[d], sq[d], op);
                    o_row[r] = op;
                }
            }

            if (mode == GhostMode::Commit) {
                std::memcpy(ssm_ring.data() + static_cast<size_t>(slot_m) * ss + static_cast<size_t>(h) * DV * DK,
                            ssm.data(), static_cast<size_t>(DV) * DK * sizeof(float));
            }

            const size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
            if (has_z_norm) {
                std::vector<float> zv(DV);
                float nsq = 0.0f;
                for (int r = 0; r < DV; ++r) {
                    zv[r] = o_row[r] * silu_safe(in.z_gate[out_base + r]);
                    nsq += zv[r] * zv[r];
                }
                const float inv_n = 1.0f / std::sqrt(nsq / static_cast<float>(DV) + p.norm_eps);
                for (int r = 0; r < DV; ++r) {
                    out[out_base + r] = zv[r] * inv_n * w.o_norm_w[static_cast<size_t>(h) * DV + r];
                }
            } else {
                std::memcpy(out.data() + out_base, o_row.data(), static_cast<size_t>(DV) * sizeof(float));
            }
        }
    }
    return true;
}

H3Inputs slice_inputs(const H3Params& p, const H3Inputs& all, int start, int len) {
    H3Inputs s;
    const int C = p.C();
    s.qkv_raw.assign(all.qkv_raw.begin() + static_cast<size_t>(start) * C,
                     all.qkv_raw.begin() + static_cast<size_t>(start + len) * C);
    s.decay_raw.assign(all.decay_raw.begin() + static_cast<size_t>(start) * p.H_V,
                       all.decay_raw.begin() + static_cast<size_t>(start + len) * p.H_V);
    s.beta_raw.assign(all.beta_raw.begin() + static_cast<size_t>(start) * p.H_V * p.R,
                      all.beta_raw.begin() + static_cast<size_t>(start + len) * p.H_V * p.R);
    s.z_gate.assign(all.z_gate.begin() + static_cast<size_t>(start) * p.H_V * p.DV,
                    all.z_gate.begin() + static_cast<size_t>(start + len) * p.H_V * p.DV);
    return s;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

void test_readonly_ghost() {
    std::mt19937 rng(20261228);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    for (int R : {3, 8}) {
        H3Params p;
        p.R = R;
        p.H_V = 2;
        p.DK = 128;
        p.DV = 64;
        const int C = p.C();

        H3Weights w;
        w.conv_w.resize(static_cast<size_t>(C) * 4ULL);
        for (float& x : w.conv_w) x = nd(rng);
        w.a_log.resize(p.H_V);
        w.dt_bias.resize(p.H_V);
        w.o_norm_w.resize(static_cast<size_t>(p.H_V) * p.DV);
        for (float& x : w.a_log) x = ud(rng) - 1.5f;
        for (float& x : w.dt_bias) x = ud(rng) * 0.5f;
        for (float& x : w.o_norm_w) x = 0.8f + 0.4f * std::fabs(ud(rng));

        constexpr int MAX_M = 8;
        constexpr int RING = 8;

        H3Inputs z1, z2;
        z1.qkv_raw.resize(static_cast<size_t>(MAX_M) * C);
        z1.decay_raw.resize(static_cast<size_t>(MAX_M) * p.H_V);
        z1.beta_raw.resize(static_cast<size_t>(MAX_M) * p.H_V * R);
        z1.z_gate.resize(static_cast<size_t>(MAX_M) * p.H_V * p.DV);
        for (float& x : z1.qkv_raw) x = nd(rng);
        for (float& x : z1.decay_raw) x = ud(rng);
        for (float& x : z1.beta_raw) x = ud(rng) * 2.0f;
        for (float& x : z1.z_gate) x = nd(rng);

        // Pass-2/3 differ from Pass-1 (and also test identical Pass-2 == Pass-1)
        for (float p2_delta : {0.0f, 0.35f}) {
            H3Inputs z3 = z1;
            z2 = z1;
            if (p2_delta > 0.0f) {
                for (float& x : z2.qkv_raw) x += p2_delta * nd(rng);
                for (float& x : z2.decay_raw) x += p2_delta * ud(rng);
                for (float& x : z2.beta_raw) x += p2_delta * ud(rng);
                for (float& x : z2.z_gate) x += p2_delta * nd(rng);
                for (float& x : z3.qkv_raw) x -= 0.7f * p2_delta * nd(rng);
                for (float& x : z3.decay_raw) x -= 0.7f * p2_delta * ud(rng);
                for (float& x : z3.beta_raw) x -= 0.7f * p2_delta * ud(rng);
                for (float& x : z3.z_gate) x -= 0.7f * p2_delta * nd(rng);
            }

            std::vector<float> init_conv(p.conv_stride(), 0.0f);
            std::vector<float> init_ssm(p.ssm_stride(), 0.0f);
            for (float& x : init_conv) x = nd(rng);
            for (float& x : init_ssm) x = nd(rng) * 0.2f;

            for (bool has_z_norm : {false, true}) {
                // True base_state_ghost M=1 sequential reference (for BOTH k_micro=2 and k_micro=3!):
                // Before Pass 1 updates token t, ghost Pass 2/3 MUST see (C_before(t), S_before(t)),
                // i.e. conv taps [t-3, t-2, t-1, x{2,3}_t] and single SSM update on S_before(t)!
                std::vector<float> ref_conv = init_conv;
                std::vector<float> ref_ssm = init_ssm;
                std::vector<float> ref_p2_all;
                std::vector<float> ref_p3_all;
                std::vector<float> tmp_out;
                for (int t = 0; t < MAX_M; ++t) {
                    const auto s1 = slice_inputs(p, z1, t, 1);
                    const auto s2 = slice_inputs(p, z2, t, 1);
                    const auto s3 = slice_inputs(p, z3, t, 1);
                    // Exact pre-token state BEFORE Pass 1 runs token t
                    std::vector<float> pre_c_t = ref_conv;
                    std::vector<float> pre_s_t = ref_ssm;
                    // Run Pass 1 commit (saves pre_c_t / pre_s_t and advances ref_conv/ref_ssm to after_p1(t))
                    std::vector<float> saved_pre_c(p.conv_stride(), 0.0f);
                    std::vector<float> saved_pre_s(p.ssm_stride(), 0.0f);
                    check(run_h3_kernel_cpu(p, w, s1, 1, ref_conv, ref_ssm, 0, 1, has_z_norm, GhostMode::Commit, tmp_out,
                                            &saved_pre_c, &saved_pre_s),
                          "ref Pass-1 M=1");
                    check(std::memcmp(saved_pre_c.data(), pre_c_t.data(), pre_c_t.size() * sizeof(float)) == 0,
                          "ref Pass-1 saves exact C_before(t)");
                    check(std::memcmp(saved_pre_s.data(), pre_s_t.data(), pre_s_t.size() * sizeof(float)) == 0,
                          "ref Pass-1 saves exact S_before(t)");
                    // Ground-truth Pass-2/3: fresh Commit on a COPY of (C_before(t), S_before(t))!
                    std::vector<float> gt_c2 = pre_c_t, gt_s2 = pre_s_t;
                    std::vector<float> gt_out2, gt_out3;
                    check(run_h3_kernel_cpu(p, w, s2, 1, gt_c2, gt_s2, 0, 1, has_z_norm, GhostMode::Commit, gt_out2),
                          "ground-truth base_state_ghost Pass-2 M=1");
                    std::vector<float> gt_c3 = pre_c_t, gt_s3 = pre_s_t;
                    check(run_h3_kernel_cpu(p, w, s3, 1, gt_c3, gt_s3, 0, 1, has_z_norm, GhostMode::Commit, gt_out3),
                          "ground-truth base_state_ghost Pass-3 M=1");
                    // Verify FixedGhost M=1 matches ground-truth Commit(C_before(t), S_before(t)) with 0 mutation!
                    const auto conv_snap = ref_conv;
                    const auto ssm_snap = ref_ssm;
                    check(run_h3_kernel_cpu(p, w, s2, 1, ref_conv, ref_ssm, 0, 1, has_z_norm, GhostMode::FixedGhost, tmp_out,
                                            &saved_pre_c, &saved_pre_s),
                          "ref Pass-2 FixedGhost M=1");
                    check(max_abs_diff(tmp_out, gt_out2) <= 1e-6f,
                          "FixedGhost M=1 Pass-2 matches true Commit(C_before, S_before)");
                    check(run_h3_kernel_cpu(p, w, s3, 1, ref_conv, ref_ssm, 0, 1, has_z_norm, GhostMode::FixedGhost, tmp_out,
                                            &saved_pre_c, &saved_pre_s),
                          "ref Pass-3 FixedGhost M=1");
                    check(max_abs_diff(tmp_out, gt_out3) <= 1e-6f,
                          "FixedGhost M=1 Pass-3 matches true Commit(C_before, S_before)");
                    check(std::memcmp(conv_snap.data(), ref_conv.data(), conv_snap.size() * sizeof(float)) == 0,
                          "ref M=1 conv zero mutation");
                    check(std::memcmp(ssm_snap.data(), ref_ssm.data(), ssm_snap.size() * sizeof(float)) == 0,
                          "ref M=1 ssm zero mutation");
                    check(std::memcmp(saved_pre_c.data(), pre_c_t.data(), pre_c_t.size() * sizeof(float)) == 0,
                          "ref M=1 pre_conv zero mutation");
                    check(std::memcmp(saved_pre_s.data(), pre_s_t.data(), pre_s_t.size() * sizeof(float)) == 0,
                          "ref M=1 pre_ssm zero mutation");
                    ref_p2_all.insert(ref_p2_all.end(), gt_out2.begin(), gt_out2.end());
                    ref_p3_all.insert(ref_p3_all.end(), gt_out3.begin(), gt_out3.end());
                }

                // NEGATIVE TEST 1: PostRowBuggyGhost (reading (cur_slot + m) % R == after_p1(m))
                // duplicates tap 2/3 in conv1d ([t-2, t-1, x1_t, x2_t]) and double-applies SSM update!
                {
                    std::vector<float> c_ring(static_cast<size_t>(RING) * p.conv_stride(), 0.0f);
                    std::vector<float> s_ring(static_cast<size_t>(RING) * p.ssm_stride(), 0.0f);
                    std::memcpy(c_ring.data(), init_conv.data(), p.conv_stride() * sizeof(float));
                    std::memcpy(s_ring.data(), init_ssm.data(), p.ssm_stride() * sizeof(float));
                    std::vector<float> p1_out, post_bug_out;
                    run_h3_kernel_cpu(p, w, z1, MAX_M, c_ring, s_ring, 0, RING, has_z_norm, GhostMode::Commit, p1_out);
                    run_h3_kernel_cpu(p, w, z2, MAX_M, c_ring, s_ring, 0, RING, has_z_norm, GhostMode::PostRowBuggyGhost, post_bug_out);
                    const float row0_err = max_abs_diff(
                        std::vector<float>(post_bug_out.begin(), post_bug_out.begin() + p.H_V * p.DV),
                        std::vector<float>(ref_p2_all.begin(), ref_p2_all.begin() + p.H_V * p.DV));
                    const float rows1_7_err = max_abs_diff(
                        std::vector<float>(post_bug_out.begin() + p.H_V * p.DV, post_bug_out.end()),
                        std::vector<float>(ref_p2_all.begin() + p.H_V * p.DV, ref_p2_all.end()));
                    check(row0_err > 1e-2f, "PostRowBuggyGhost corrupts row 0 via double conv1d/SSM");
                    check(rows1_7_err > 1e-2f, "PostRowBuggyGhost corrupts rows 1..M-1 via double conv1d/SSM");
                    // Also explicitly verify the corrupted tap window on row 0 channel 0:
                    // after_p1(0) holds [init[1], init[2], x1_0] instead of [init[0], init[1], init[2]].
                    check(c_ring[0] == init_conv[1] && c_ring[1] == init_conv[2] && c_ring[2] == z1.qkv_raw[0],
                          "ring slot 0 holds shifted post-row-0 conv taps [t-2, t-1, x1_0]");
                }

                // NEGATIVE TEST 2: Pre-fix 68be57c BuggyGhost also corrupts against true base_state_ghost
                {
                    std::vector<float> c_ring(static_cast<size_t>(RING) * p.conv_stride(), 0.0f);
                    std::vector<float> s_ring(static_cast<size_t>(RING) * p.ssm_stride(), 0.0f);
                    std::memcpy(c_ring.data(), init_conv.data(), p.conv_stride() * sizeof(float));
                    std::memcpy(s_ring.data(), init_ssm.data(), p.ssm_stride() * sizeof(float));
                    std::vector<float> p1_out, buggy_out;
                    run_h3_kernel_cpu(p, w, z1, MAX_M, c_ring, s_ring, 0, RING, has_z_norm, GhostMode::Commit, p1_out);
                    run_h3_kernel_cpu(p, w, z2, MAX_M, c_ring, s_ring, 0, RING, has_z_norm, GhostMode::BuggyGhost, buggy_out);
                    const float total_err = max_abs_diff(buggy_out, ref_p2_all);
                    check(total_err > 1e-2f, "BuggyGhost (68be57c) fails true base_state_ghost parity");
                }

                // Test FixedGhost across ring_slots in {3, 8}, M in 1..ring_slots, ALL wraparound cur_slot = 0..ring_slots-1,
                // and BOTH k_micro = 2 (Pass 2) and k_micro = 3 (Pass 2 followed by Pass 3 on untouched pre_* & ring)!
                for (int ring_sz : {3, 8}) {
                    for (int M = 1; M <= ring_sz; ++M) {
                        for (int cur_slot = 0; cur_slot < ring_sz; ++cur_slot) {
                            std::vector<float> c_ring(static_cast<size_t>(ring_sz) * p.conv_stride(), 0.0f);
                            std::vector<float> s_ring(static_cast<size_t>(ring_sz) * p.ssm_stride(), 0.0f);
                            std::vector<float> pre_c(p.conv_stride(), -999.0f);
                            std::vector<float> pre_s(p.ssm_stride(), -999.0f);
                            std::memcpy(c_ring.data() + static_cast<size_t>(cur_slot) * p.conv_stride(),
                                        init_conv.data(), p.conv_stride() * sizeof(float));
                            std::memcpy(s_ring.data() + static_cast<size_t>(cur_slot) * p.ssm_stride(),
                                        init_ssm.data(), p.ssm_stride() * sizeof(float));

                            const auto s1 = slice_inputs(p, z1, 0, M);
                            const auto s2 = slice_inputs(p, z2, 0, M);
                            const auto s3 = slice_inputs(p, z3, 0, M);
                            std::vector<float> p1_out, fixed_p2_out, fixed_p3_out;
                            check(run_h3_kernel_cpu(p, w, s1, M, c_ring, s_ring, cur_slot, ring_sz, has_z_norm,
                                                    GhostMode::Commit, p1_out, &pre_c, &pre_s),
                                  "FixedGhost Pass-1 commit");
                            const auto c_snap = c_ring;
                            const auto s_snap = s_ring;
                            const auto pc_snap = pre_c;
                            const auto ps_snap = pre_s;

                            // k_micro >= 2: Pass 2
                            check(run_h3_kernel_cpu(p, w, s2, M, c_ring, s_ring, cur_slot, ring_sz, has_z_norm,
                                                    GhostMode::FixedGhost, fixed_p2_out, &pre_c, &pre_s),
                                  "FixedGhost Pass-2 launch");
                            // k_micro == 3: Pass 3 reads the exact same untouched (pre_*, ring)
                            check(run_h3_kernel_cpu(p, w, s3, M, c_ring, s_ring, cur_slot, ring_sz, has_z_norm,
                                                    GhostMode::FixedGhost, fixed_p3_out, &pre_c, &pre_s),
                                  "FixedGhost Pass-3 launch");

                            check(std::memcmp(c_snap.data(), c_ring.data(), c_snap.size() * sizeof(float)) == 0,
                                  "FixedGhost conv ring 0.0 mutation");
                            check(std::memcmp(s_snap.data(), s_ring.data(), s_snap.size() * sizeof(float)) == 0,
                                  "FixedGhost ssm ring 0.0 mutation");
                            check(std::memcmp(pc_snap.data(), pre_c.data(), pc_snap.size() * sizeof(float)) == 0,
                                  "FixedGhost pre_conv 0.0 mutation");
                            check(std::memcmp(ps_snap.data(), pre_s.data(), ps_snap.size() * sizeof(float)) == 0,
                                  "FixedGhost pre_ssm 0.0 mutation");

                            const std::vector<float> ref_p2_slice(ref_p2_all.begin(), ref_p2_all.begin() + static_cast<size_t>(M) * p.H_V * p.DV);
                            const std::vector<float> ref_p3_slice(ref_p3_all.begin(), ref_p3_all.begin() + static_cast<size_t>(M) * p.H_V * p.DV);
                            check(max_abs_diff(fixed_p2_out, ref_p2_slice) <= 1e-6f,
                                  "FixedGhost Pass-2 matches true base_state_ghost (<= 1e-6)");
                            check(max_abs_diff(fixed_p3_out, ref_p3_slice) <= 1e-6f,
                                  "FixedGhost Pass-3 matches true base_state_ghost (<= 1e-6)");
                        }
                    }
                }

                // Multi-batch cut invariance: [8], [4, 4], [3, 1, 4], [2, 2, 2, 2] for BOTH k_micro=2 and k_micro=3
                const std::vector<std::vector<int>> cuts_list = {{8}, {4, 4}, {3, 1, 4}, {2, 2, 2, 2}};
                for (const auto& cuts : cuts_list) {
                    std::vector<float> c_ring(static_cast<size_t>(RING) * p.conv_stride(), 0.0f);
                    std::vector<float> s_ring(static_cast<size_t>(RING) * p.ssm_stride(), 0.0f);
                    std::vector<float> pre_c(p.conv_stride(), 0.0f);
                    std::vector<float> pre_s(p.ssm_stride(), 0.0f);
                    int slot = 5; // non-zero start to guarantee wraparound
                    std::memcpy(c_ring.data() + static_cast<size_t>(slot) * p.conv_stride(),
                                init_conv.data(), p.conv_stride() * sizeof(float));
                    std::memcpy(s_ring.data() + static_cast<size_t>(slot) * p.ssm_stride(),
                                init_ssm.data(), p.ssm_stride() * sizeof(float));
                    int t = 0;
                    std::vector<float> got_p2, got_p3;
                    for (int len : cuts) {
                        const auto s1 = slice_inputs(p, z1, t, len);
                        const auto s2 = slice_inputs(p, z2, t, len);
                        const auto s3 = slice_inputs(p, z3, t, len);
                        std::vector<float> p1_out, g2_out, g3_out;
                        run_h3_kernel_cpu(p, w, s1, len, c_ring, s_ring, slot, RING, has_z_norm,
                                          GhostMode::Commit, p1_out, &pre_c, &pre_s);
                        run_h3_kernel_cpu(p, w, s2, len, c_ring, s_ring, slot, RING, has_z_norm,
                                          GhostMode::FixedGhost, g2_out, &pre_c, &pre_s);
                        run_h3_kernel_cpu(p, w, s3, len, c_ring, s_ring, slot, RING, has_z_norm,
                                          GhostMode::FixedGhost, g3_out, &pre_c, &pre_s);
                        got_p2.insert(got_p2.end(), g2_out.begin(), g2_out.end());
                        got_p3.insert(got_p3.end(), g3_out.begin(), g3_out.end());
                        slot = (slot + len - 1) % RING; // state after last row of chunk
                        t += len;
                    }
                    check(max_abs_diff(got_p2, ref_p2_all) <= 1e-6f,
                          "FixedGhost Pass-2 cut-invariant across batch splits");
                    check(max_abs_diff(got_p3, ref_p3_all) <= 1e-6f,
                          "FixedGhost Pass-3 cut-invariant across batch splits");
                }
            }
        }

        // Fail-closed guards: missing pre-state pointers OR M > ring_slots must return false
        {
            std::vector<float> c_small(3 * p.conv_stride(), 0.0f);
            std::vector<float> s_small(3 * p.ssm_stride(), 0.0f);
            std::vector<float> pre_c(p.conv_stride(), 0.0f);
            std::vector<float> pre_s(p.ssm_stride(), 0.0f);
            std::vector<float> out;
            check(!run_h3_kernel_cpu(p, w, slice_inputs(p, z1, 0, 1), 1, c_small, s_small, 0, 1, false,
                                     GhostMode::FixedGhost, out, nullptr, &pre_s),
                  "FixedGhost fails closed when d_pre_conv_in is null");
            check(!run_h3_kernel_cpu(p, w, slice_inputs(p, z1, 0, 1), 1, c_small, s_small, 0, 1, false,
                                     GhostMode::FixedGhost, out, &pre_c, nullptr),
                  "FixedGhost fails closed when d_pre_ssm_in is null");
            check(!run_h3_kernel_cpu(p, w, z1, 4, c_small, s_small, 0, 3, false,
                                     GhostMode::FixedGhost, out, &pre_c, &pre_s),
                  "FixedGhost fails closed when M > ring_slots");
            check(run_h3_kernel_cpu(p, w, slice_inputs(p, z1, 0, 1), 1, c_small, s_small, 0, 1, false,
                                    GhostMode::FixedGhost, out, &pre_c, &pre_s),
                  "FixedGhost M=1 works with ring_slots == 1 and valid pre_*");
        }
    }
}

// ============================================================================
// Part 2: Exact CPU mirror of nemochonk_router_topk_w32_e512_kernel<true>
// ============================================================================

struct TopkOut {
    std::vector<int32_t> ids;
    std::vector<float> w;
};

TopkOut run_topk_kdown_cpu(
    int m,
    const std::vector<float>& logits,
    const std::vector<float>& biases,
    bool bias_on_logits,
    float routed_scale,
    int top_k,
    float topk_tau,
    int topk_min_k,
    float topk_tau_draft,
    int topk_min_k_draft,
    bool topk_renorm_full,
    bool sort_before_cut)
{
    const int E = static_cast<int>(logits.size());
    const int eff_k = std::min(top_k, E);
    std::vector<float> sc(E), sel(E);
    for (int e = 0; e < E; ++e) {
        const float b = biases.empty() ? 0.0f : biases[e];
        if (bias_on_logits) {
            const float s = sigmoid_safe(logits[e] + b);
            sc[e] = s;
            sel[e] = s;
        } else {
            const float s = sigmoid_safe(logits[e]);
            sc[e] = s;
            sel[e] = s + b;
        }
    }

    TopkOut out;
    out.ids.assign(top_k, 0);
    out.w.assign(top_k, 0.0f);
    float sum_w = 0.0f;

    for (int k = 0; k < eff_k; ++k) {
        float bv = -1e38f;
        int be = E;
        float bs = 0.0f;
        for (int e = 0; e < E; ++e) {
            if (sel[e] > bv || (sel[e] == bv && e < be)) {
                bv = sel[e];
                be = e;
                bs = sc[e];
            }
        }
        out.ids[k] = be;
        out.w[k] = bs;
        sum_w += bs;
        sel[be] = -1e38f;
    }

    const bool is_draft_row = (m > 0) && (topk_tau_draft < 0.9999f);
    const float eff_tau = is_draft_row ? topk_tau_draft : topk_tau;
    const int eff_min_k = is_draft_row ? topk_min_k_draft : topk_min_k;
    if (eff_tau < 0.9999f) {
        if (sort_before_cut) {
            for (int i = 1; i < eff_k; ++i) {
                const float wi = out.w[i];
                const int32_t ei = out.ids[i];
                int j = i - 1;
                while (j >= 0) {
                    const float wj = out.w[j];
                    const int32_t ej = out.ids[j];
                    if (wj < wi || (wj == wi && ej > ei)) {
                        out.w[j + 1] = wj;
                        out.ids[j + 1] = ej;
                        --j;
                    } else {
                        break;
                    }
                }
                out.w[j + 1] = wi;
                out.ids[j + 1] = ei;
            }
            sum_w = 0.0f;
            for (int k = 0; k < eff_k; ++k) {
                sum_w += out.w[k];
            }
        }

        const int min_k = std::min(std::max(eff_min_k, 1), eff_k);
        int k_keep = eff_k;
        float kept_sum = sum_w;
        if (sum_w > 0.0f) {
            float cum = 0.0f;
            for (int k = 0; k < eff_k; ++k) {
                cum += out.w[k];
                if (k + 1 >= min_k && (cum / sum_w) >= eff_tau) {
                    k_keep = k + 1;
                    kept_sum = cum;
                    break;
                }
            }
        }
        const float renorm_den = topk_renorm_full ? sum_w : kept_sum;
        const float norm = routed_scale / std::max(renorm_den, 1e-20f);
        for (int k = 0; k < k_keep; ++k) {
            out.w[k] *= norm;
        }
        for (int k = k_keep; k < top_k; ++k) {
            out.ids[k] = -1;
            out.w[k] = 0.0f;
        }
    } else {
        const float norm = routed_scale / std::max(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) out.w[k] *= norm;
        for (int k = eff_k; k < top_k; ++k) {
            out.ids[k] = 0;
            out.w[k] = 0.0f;
        }
    }
    return out;
}

// Direct test of the exact insertion-sort + cumsum + renorm block on an arbitrary permutation.
TopkOut run_prune_block(
    std::vector<int32_t> ids,
    std::vector<float> w,
    float routed_scale,
    float eff_tau,
    int eff_min_k,
    bool topk_renorm_full)
{
    const int top_k = static_cast<int>(ids.size());
    const int eff_k = top_k;
    for (int i = 1; i < eff_k; ++i) {
        const float wi = w[i];
        const int32_t ei = ids[i];
        int j = i - 1;
        while (j >= 0) {
            const float wj = w[j];
            const int32_t ej = ids[j];
            if (wj < wi || (wj == wi && ej > ei)) {
                w[j + 1] = wj;
                ids[j + 1] = ej;
                --j;
            } else {
                break;
            }
        }
        w[j + 1] = wi;
        ids[j + 1] = ei;
    }
    float sum_w = 0.0f;
    for (int k = 0; k < eff_k; ++k) sum_w += w[k];

    const int min_k = std::min(std::max(eff_min_k, 1), eff_k);
    int k_keep = eff_k;
    float kept_sum = sum_w;
    if (sum_w > 0.0f) {
        float cum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            cum += w[k];
            if (k + 1 >= min_k && (cum / sum_w) >= eff_tau) {
                k_keep = k + 1;
                kept_sum = cum;
                break;
            }
        }
    }
    const float renorm_den = topk_renorm_full ? sum_w : kept_sum;
    const float norm = routed_scale / std::max(renorm_den, 1e-20f);
    for (int k = 0; k < k_keep; ++k) w[k] *= norm;
    for (int k = k_keep; k < top_k; ++k) {
        ids[k] = -1;
        w[k] = 0.0f;
    }
    return {std::move(ids), std::move(w)};
}

void test_expert_topp() {
    // 1. Opus #18 counterexample: router bias reverses weight order so tau=0.85 unsorted keeps 10/10
    //    and drops high-weight experts relative to sorted cut (which keeps <= 9/10).
    {
        const int E = 512;
        const int K = 10;
        std::vector<float> logits(E, -10.0f);
        std::vector<float> biases(E, 0.0f);
        // Selected 10 experts: 9 low-weight experts with huge bias, 1 high-weight expert with small bias.
        for (int i = 0; i < 9; ++i) {
            logits[i] = -3.0f;   // sigmoid ~ 0.047
            biases[i] = +10.0f;  // dominates selection order
        }
        logits[9] = 4.0f;        // sigmoid ~ 0.982 (carries ~69% of total weight!)
        biases[9] = 0.0f;

        const auto buggy = run_topk_kdown_cpu(0, logits, biases, false, 2.5f, K, 0.85f, 1, 1.0f, 1, true, false);
        const auto fixed = run_topk_kdown_cpu(0, logits, biases, false, 2.5f, K, 0.85f, 1, 1.0f, 1, true, true);

        int buggy_kept = 0, fixed_kept = 0;
        for (int k = 0; k < K; ++k) {
            if (buggy.ids[k] >= 0) ++buggy_kept;
            if (fixed.ids[k] >= 0) ++fixed_kept;
        }
        check(buggy_kept == 10, "buggy router-order tau=0.85 keeps all 10/10 experts");
        check(fixed_kept <= 9, "fixed weight-order tau=0.85 keeps <= 9/10 experts");
        check(fixed.ids[0] == 9, "fixed weight-order puts highest-weight expert 9 first");
    }

    // 2. Exhaustive permutation invariance across ALL 8! = 40,320 permutations (with exact weight ties!)
    {
        const std::array<int32_t, 8> base_ids = {17, 3, 42, 9, 101, 5, 255, 1};
        const std::array<float, 8> base_w = {0.35f, 0.15f, 0.15f, 0.12f, 0.09f, 0.07f, 0.04f, 0.03f};
        for (bool renorm_full : {false, true}) {
            for (int min_k : {1, 4, 6}) {
                const float tau = 0.85f;
                const float scale = 2.5f;
                const auto ref = run_prune_block(
                    std::vector<int32_t>(base_ids.begin(), base_ids.end()),
                    std::vector<float>(base_w.begin(), base_w.end()),
                    scale, tau, min_k, renorm_full);

                // Verify deterministic tie-break: id=3 (w=0.15) precedes id=42 (w=0.15)
                check(ref.ids[0] == 17 && ref.ids[1] == 3 && ref.ids[2] == 42,
                      "deterministic tie-break smaller expert ID");

                // Check unboosted/normalized weight sum invariant
                float kept_sum_out = 0.0f;
                for (float v : ref.w) kept_sum_out += v;
                if (!renorm_full) {
                    check(std::fabs(kept_sum_out - scale) <= 1e-5f, "renorm_mode=0 kept weights sum to routed_scale");
                } else {
                    float raw_total = 0.0f, raw_kept = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        raw_total += base_w[k];
                        if (ref.ids[k] >= 0) raw_kept += base_w[k];
                    }
                    const float expected = scale * (raw_kept / raw_total);
                    check(std::fabs(kept_sum_out - expected) <= 1e-5f, "renorm_mode=1 unboosted gain matches kept/total");
                }

                // Exhaustive 8! = 40,320 permutations on (renorm_full=true, min_k=4); sampled 2000 otherwise
                std::array<int, 8> perm = {0, 1, 2, 3, 4, 5, 6, 7};
                const bool exhaustive = renorm_full && (min_k == 4);
                bool all_exact = true;
                int count = 0;
                do {
                    std::vector<int32_t> pids(8);
                    std::vector<float> pw(8);
                    for (int i = 0; i < 8; ++i) {
                        pids[i] = base_ids[perm[i]];
                        pw[i] = base_w[perm[i]];
                    }
                    const auto got = run_prune_block(pids, pw, scale, tau, min_k, renorm_full);
                    if (got.ids != ref.ids ||
                        std::memcmp(got.w.data(), ref.w.data(), 8 * sizeof(float)) != 0) {
                        all_exact = false;
                        break;
                    }
                    ++count;
                    if (!exhaustive && count >= 2000) break;
                } while (std::next_permutation(perm.begin(), perm.end()));
                check(all_exact, exhaustive
                    ? "bit-exact invariance across ALL 40,320 (8!) permutations"
                    : "bit-exact invariance across 2,000 permutations");
            }
        }
    }

    // 3. Random bias perturbations on full E=512, K=10 router: check m==0 vs m>0 symmetry
    //    when tau == tau_draft and min_k == min_k_draft, plus bias_on_logits=true/false.
    {
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        const int E = 512, K = 10;
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<float> logits(E), biases(E);
            for (int e = 0; e < E; ++e) {
                logits[e] = nd(rng);
                biases[e] = nd(rng) * 0.5f;
            }
            for (bool bias_on_logits : {false, true}) {
                for (bool renorm_full : {false, true}) {
                    for (float tau : {0.5f, 0.7f, 0.85f, 0.95f}) {
                        const auto r0 = run_topk_kdown_cpu(0, logits, biases, bias_on_logits, 2.5f, K, tau, 6, tau, 6, renorm_full, true);
                        const auto r1 = run_topk_kdown_cpu(3, logits, biases, bias_on_logits, 2.5f, K, tau, 6, tau, 6, renorm_full, true);
                        check(r0.ids == r1.ids && std::memcmp(r0.w.data(), r1.w.data(), K * sizeof(float)) == 0,
                              "m==0 and m>0 identical when tau==tau_draft and min_k==min_k_draft");

                        // Output kept weights must be strictly non-increasing with smaller-ID tie-break
                        bool sorted_ok = true;
                        bool seen_pruned = false;
                        for (int k = 0; k < K; ++k) {
                            if (r0.ids[k] == -1) {
                                seen_pruned = true;
                                if (r0.w[k] != 0.0f) sorted_ok = false;
                            } else {
                                if (seen_pruned) sorted_ok = false;
                                if (k > 0) {
                                    if (r0.w[k] > r0.w[k - 1] ||
                                        (r0.w[k] == r0.w[k - 1] && r0.ids[k] < r0.ids[k - 1])) {
                                        sorted_ok = false;
                                    }
                                }
                            }
                        }
                        check(sorted_ok, "kept experts strictly sorted descending with smaller-ID tie-break");
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    test_readonly_ghost();
    test_expert_topp();
    std::printf("test_w65_opus18_ghost_topp_cpu: %d/%d checks passed (%d failed)\n",
                g_checks - g_failures, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
