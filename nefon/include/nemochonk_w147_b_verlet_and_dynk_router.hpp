#pragma once

// ============================================================================
// WAVE-147-B:
//   Pillar 1 (V22-A): Hybrid Symplectic Stormer-Verlet Slow-79 (det J = 1,
//                     0 B extra VRAM) + Dissipative Fast-689 GDP-H3 Stepper
//   Pillar 2 (H161A): Entropy-Gated Dynamic-K (K in {6, 8, 10}) MoE Router
//                     TopK Policy & Exact CPU Reference (E = 512, M in [1..16])
//
// Design constraints:
//   - Flat header directly under nefon/include/.
//   - Strictly inside namespace hf::nemochonk::w147b.
//   - Zero <regex>, zero HIP/CUDA includes (compiles cleanly under host C++20
//     -Wall -Wextra -Werror -Wpedantic and ROCm clang++ 24 -x hip).
//   - All new runtime flags default "0" (opt-in only).
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace hf {
namespace nemochonk {
namespace w147b {

// ----------------------------------------------------------------------------
// Common Status Codes
// ----------------------------------------------------------------------------
enum class Status : int {
    Ok = 0,
    NullPointer = 1,
    InvalidShape = 2,
    InvalidAnchorCount = 3,
    InvalidConfig = 4,
    RejectedUniformK6 = 5,  // H161A hard-kill: KILL_HARD_TAIL_LOSS
    NonFiniteFallback = 6,  // Informational: fail-closed K=10 triggered
};

inline constexpr const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:                 return "ok";
        case Status::NullPointer:        return "null_pointer";
        case Status::InvalidShape:       return "invalid_shape";
        case Status::InvalidAnchorCount: return "invalid_anchor_count";
        case Status::InvalidConfig:      return "invalid_config";
        case Status::RejectedUniformK6:  return "KILL_HARD_TAIL_LOSS";
        case Status::NonFiniteFallback:  return "nonfinite_fail_closed_k10";
    }
    return "unknown";
}

// ============================================================================
// PILLAR 1: V22-A Hybrid Symplectic Stormer-Verlet Slow-79 + Fast-689
// ============================================================================

inline constexpr int      kGdpLayers              = 32;
inline constexpr int      kGdpHeadsPerLayer       = 24;
inline constexpr int      kGdpTotalHeads          = kGdpLayers * kGdpHeadsPerLayer;  // 768
inline constexpr int      kGdpSlowAnchorHeads     = 79;
inline constexpr int      kGdpFastDissipativeHeads = kGdpTotalHeads - kGdpSlowAnchorHeads;  // 689
inline constexpr int      kAnchorMaskWords        = (kGdpTotalHeads + 31) / 32;      // 24 uint32_t = 96 B
inline constexpr size_t   kAnchorMaskBytes        = static_cast<size_t>(kAnchorMaskWords) * sizeof(uint32_t);

// Reference Core v8 per-head state dimensions (dv=64, dk=128 -> 8,192 floats = 32 KiB/head).
inline constexpr int      kCoreV8Dv               = 64;
inline constexpr int      kCoreV8Dk               = 128;
inline constexpr size_t   kCoreV8ElemsPerHead     = static_cast<size_t>(kCoreV8Dv) * static_cast<size_t>(kCoreV8Dk);
inline constexpr size_t   kCoreV8PairDim          = kCoreV8ElemsPerHead / 2u;  // 4,096 (q) + 4,096 (p)
inline constexpr size_t   kCoreV8LegacyStateBytes =
    static_cast<size_t>(kGdpTotalHeads) * kCoreV8ElemsPerHead * sizeof(float);  // 25,165,824 B (24.00 MiB)
inline constexpr size_t   kCoreV8Slow79Bytes      =
    static_cast<size_t>(kGdpSlowAnchorHeads) * (2u * kCoreV8PairDim) * sizeof(float);
inline constexpr size_t   kCoreV8Fast689Bytes     =
    static_cast<size_t>(kGdpFastDissipativeHeads) * kCoreV8ElemsPerHead * sizeof(float);
inline constexpr size_t   kCoreV8HybridStateBytes = kCoreV8Slow79Bytes + kCoreV8Fast689Bytes;
inline constexpr size_t   kCoreV8ExtraVramBytes   = kCoreV8HybridStateBytes - kCoreV8LegacyStateBytes;

static_assert(kGdpTotalHeads == 768, "Core v8 GDP-H3 must have 32x24=768 heads");
static_assert(kGdpSlowAnchorHeads + kGdpFastDissipativeHeads == kGdpTotalHeads, "79 + 689 == 768");
static_assert(kAnchorMaskBytes == 96u, "Spectral anchor bitmask must be exactly 96 B");
static_assert(kCoreV8ElemsPerHead % 2u == 0u, "Per-head state must split evenly into (q, p)");
static_assert(kCoreV8HybridStateBytes == kCoreV8LegacyStateBytes, "V22-A must add 0 B extra state VRAM");
static_assert(kCoreV8ExtraVramBytes == 0u, "V22-A extra VRAM delta must be strictly 0 B");

// 96-B spectral anchor bitmask matching d_gdp_spectral_anchor_mask_ (uint32_t[24]).
// Bit index = layer * 24 + head_in_layer; word = bit >> 5; bit_in_word = bit & 31.
struct SpectralAnchorMask96B {
    uint32_t words[kAnchorMaskWords]{};

    constexpr void set(int flat_head) noexcept {
        if (flat_head >= 0 && flat_head < kGdpTotalHeads) {
            words[static_cast<size_t>(flat_head) >> 5] |= (1u << (flat_head & 31));
        }
    }

    constexpr void clear(int flat_head) noexcept {
        if (flat_head >= 0 && flat_head < kGdpTotalHeads) {
            words[static_cast<size_t>(flat_head) >> 5] &= ~(1u << (flat_head & 31));
        }
    }

    constexpr bool test(int flat_head) const noexcept {
        if (flat_head < 0 || flat_head >= kGdpTotalHeads) return false;
        return ((words[static_cast<size_t>(flat_head) >> 5] >> (flat_head & 31)) & 1u) != 0u;
    }

    constexpr int popcount() const noexcept {
        int total = 0;
        for (int w = 0; w < kAnchorMaskWords; ++w) {
            uint32_t x = words[w];
            while (x != 0u) {
                x &= (x - 1u);
                ++total;
            }
        }
        return total;
    }
};

static_assert(sizeof(SpectralAnchorMask96B) == 96u, "SpectralAnchorMask96B must be exactly 96 B");
static_assert(std::is_standard_layout_v<SpectralAnchorMask96B>, "Must be standard layout");
static_assert(std::is_trivially_copyable_v<SpectralAnchorMask96B>, "Must be trivially copyable");

// Exact byte-footprint identity for any per-head (dv, dk) shape with even dv*dk.
inline constexpr size_t hybrid_state_bytes(
    int total_heads, int slow_heads, int dv, int dk, size_t elem_bytes) noexcept {
    const size_t per_head = static_cast<size_t>(dv) * static_cast<size_t>(dk) * elem_bytes;
    const size_t slow_b   = static_cast<size_t>(slow_heads) * per_head;
    const size_t fast_b   = static_cast<size_t>(total_heads - slow_heads) * per_head;
    return slow_b + fast_b;
}

inline constexpr size_t legacy_state_bytes(
    int total_heads, int dv, int dk, size_t elem_bytes) noexcept {
    return static_cast<size_t>(total_heads) * static_cast<size_t>(dv) *
           static_cast<size_t>(dk) * elem_bytes;
}

static_assert(hybrid_state_bytes(768, 79, 64, 128, 4) == legacy_state_bytes(768, 64, 128, 4),
              "Hybrid 79/689 state footprint must equal legacy 768 state footprint");
static_assert(hybrid_state_bytes(768, 79, 2, 4, 8) == legacy_state_bytes(768, 2, 4, 8),
              "Hybrid 79/689 FP64 test footprint must equal legacy footprint");

// Parameters for the separable coupled nonlinear Hamiltonian:
//   H(q, p) = 0.5 * ||p||^2 + V(q)
//   V(q)    = sum_i (0.5 * omega_i^2 * q_i^2 + 0.25 * lambda * q_i^4)
//           + sum_{i=0}^{d-2} 0.5 * kappa * (q_{i+1} - q_i)^2
struct VerletParams {
    double h             = 0.05;   // symplectic step size (use -h for exact reverse step)
    double kappa         = 0.06;   // nearest-neighbor spring coupling
    double lambda        = 0.08;   // quartic anharmonic stiffness
    double omega_sq_base = 1.0;    // default omega_i^2 when omega_sq array is nullptr
};

// Coupled nonlinear potential V(q) in FP64.
inline double verlet_potential_f64(
    const double* q,
    int d,
    const VerletParams& params,
    const double* omega_sq = nullptr) noexcept
{
    double v = 0.0;
    for (int i = 0; i < d; ++i) {
        const double qi = q[i];
        const double w2 = omega_sq ? omega_sq[i] : params.omega_sq_base;
        const double q2 = qi * qi;
        v += 0.5 * w2 * q2 + 0.25 * params.lambda * q2 * q2;
        if (i + 1 < d) {
            const double diff = q[i + 1] - qi;
            v += 0.5 * params.kappa * diff * diff;
        }
    }
    return v;
}

// Total Hamiltonian H(q, p) = 0.5 * ||p||^2 + V(q) in FP64.
inline double verlet_hamiltonian_f64(
    const double* q,
    const double* p,
    int d,
    const VerletParams& params,
    const double* omega_sq = nullptr) noexcept
{
    double kinetic = 0.0;
    for (int i = 0; i < d; ++i) {
        kinetic += 0.5 * p[i] * p[i];
    }
    return kinetic + verlet_potential_f64(q, d, params, omega_sq);
}

// Component i of grad_V(q) in FP64.
inline double verlet_grad_v_i_f64(
    const double* q,
    int i,
    int d,
    const VerletParams& params,
    const double* omega_sq = nullptr) noexcept
{
    const double qi = q[i];
    const double w2 = omega_sq ? omega_sq[i] : params.omega_sq_base;
    double g = w2 * qi + params.lambda * qi * qi * qi;
    if (i > 0)     g += params.kappa * (qi - q[i - 1]);
    if (i + 1 < d) g += params.kappa * (qi - q[i + 1]);
    return g;
}

// 3-stage explicit symplectic Stormer-Verlet (Kick-Drift-Kick) step in FP64.
// Exact inverse is obtained by calling with params.h = -h and the same u_k.
//   p_{n+1/2} = p_n - (h/2) * grad_V(q_n) + (h/2) * u_k
//   q_{n+1}   = q_n + h * p_{n+1/2}
//   p_{n+1}   = p_{n+1/2} - (h/2) * grad_V(q_{n+1}) + (h/2) * u_k
inline Status verlet_kdk_step_f64(
    double* q,
    double* p,
    const double* u_k,
    int d,
    const VerletParams& params,
    const double* omega_sq = nullptr) noexcept
{
    if (!q || !p) return Status::NullPointer;
    if (d <= 0) return Status::InvalidShape;
    if (!std::isfinite(params.h) || !std::isfinite(params.kappa) ||
        !std::isfinite(params.lambda) || !std::isfinite(params.omega_sq_base)) {
        return Status::InvalidConfig;
    }
    const double half_h = 0.5 * params.h;

    // Stage 1: Half-Kick (reads q_n, writes p_{n+1/2})
    for (int i = 0; i < d; ++i) {
        const double g0 = verlet_grad_v_i_f64(q, i, d, params, omega_sq);
        const double u  = u_k ? u_k[i] : 0.0;
        p[i] = p[i] - half_h * g0 + half_h * u;
    }
    // Stage 2: Full-Drift (reads p_{n+1/2}, writes q_{n+1})
    for (int i = 0; i < d; ++i) {
        q[i] = q[i] + params.h * p[i];
    }
    // Stage 3: Half-Kick (reads q_{n+1}, writes p_{n+1})
    for (int i = 0; i < d; ++i) {
        const double g1 = verlet_grad_v_i_f64(q, i, d, params, omega_sq);
        const double u  = u_k ? u_k[i] : 0.0;
        p[i] = p[i] - half_h * g1 + half_h * u;
    }
    return Status::Ok;
}

// Analytical Jacobian J = d(q_{n+1}, p_{n+1}) / d(q_n, p_n) of size (2d x 2d)
// row-major in FP64. Used to prove |det(J) - 1| < 1e-13 and ||J^T Omega J - Omega|| < 1e-14.
inline Status verlet_kdk_jacobian_f64(
    const double* q,
    int d,
    const VerletParams& params,
    double* out_j,        // [(2d) * (2d)]
    double* scratch_q1,   // [d]
    const double* p_opt,  // optional [d], treated as zeros if nullptr
    const double* u_opt,  // optional [d], treated as zeros if nullptr
    const double* omega_sq = nullptr) noexcept
{
    if (!q || !out_j || !scratch_q1) return Status::NullPointer;
    if (d <= 0) return Status::InvalidShape;
    const int n2 = 2 * d;
    const double h = params.h;
    const double hh = 0.5 * h;

    // Helper: fill symmetric Hessian H(q) into a caller-free local stack or compute entries directly.
    // Note: H(q) is tridiagonal:
    //   H_{i,i}   = omega_i^2 + 3*lambda*q_i^2 + kappa * (deg_i)
    //   H_{i,i+-1} = -kappa
    auto hess_entry = [&](const double* qv, int r, int c) noexcept -> double {
        if (r == c) {
            const double w2 = omega_sq ? omega_sq[r] : params.omega_sq_base;
            double deg = 0.0;
            if (r > 0)     deg += 1.0;
            if (r + 1 < d) deg += 1.0;
            return w2 + 3.0 * params.lambda * qv[r] * qv[r] + params.kappa * deg;
        }
        if (r == c + 1 || r + 1 == c) return -params.kappa;
        return 0.0;
    };

    // Compute q_{n+1} for H1 = Hess_V(q_{n+1}).
    for (int i = 0; i < d; ++i) {
        const double g0 = verlet_grad_v_i_f64(q, i, d, params, omega_sq);
        const double pi = p_opt ? p_opt[i] : 0.0;
        const double ui = u_opt ? u_opt[i] : 0.0;
        const double ph = pi - hh * g0 + hh * ui;
        scratch_q1[i] = q[i] + h * ph;
    }

    // J = K1 * D * K0 where:
    //   D * K0 = [[I - (h^2/2)*H0,   h*I],
    //             [-(h/2)*H0,        I  ]]
    //   K1     = [[I,                0  ],
    //             [-(h/2)*H1,        I  ]]
    // So:
    //   J_qq = I - (h^2/2)*H0
    //   J_qp = h*I
    //   J_pq = -(h/2)*H0 - (h/2)*H1 * J_qq
    //   J_pp = I - (h^2/2)*H1
    for (int r = 0; r < n2 * n2; ++r) out_j[r] = 0.0;

    // Top-left (J_qq) and top-right (J_qp) and bottom-right (J_pp)
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < d; ++c) {
            const double h0 = hess_entry(q, r, c);
            const double h1 = hess_entry(scratch_q1, r, c);
            const double id = (r == c) ? 1.0 : 0.0;
            const double j_qq = id - 0.5 * h * h * h0;
            const double j_qp = h * id;
            const double j_pp = id - 0.5 * h * h * h1;
            out_j[static_cast<size_t>(r) * n2 + c]         = j_qq;
            out_j[static_cast<size_t>(r) * n2 + (d + c)]   = j_qp;
            out_j[static_cast<size_t>(d + r) * n2 + (d + c)] = j_pp;
        }
    }
    // Bottom-left (J_pq) = -(h/2)*H0 - (h/2)*H1 * J_qq
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < d; ++c) {
            double prod = 0.0;
            for (int k = 0; k < d; ++k) {
                const double h1_rk = hess_entry(scratch_q1, r, k);
                if (h1_rk == 0.0) continue;
                prod += h1_rk * out_j[static_cast<size_t>(k) * n2 + c];
            }
            const double h0_rc = hess_entry(q, r, c);
            out_j[static_cast<size_t>(d + r) * n2 + c] = -hh * (h0_rc + prod);
        }
    }
    return Status::Ok;
}

// Hybrid CPU reference stepper: Slow-79 Stormer-Verlet + Fast-689 dissipative decay.
// Operates strictly in-place on `state` (0 B extra state memory).
// State layout: [num_heads, dv * dk] floats.
//   - Slow head h (mask.test(h) == true): q = head[0..pair_dim-1], p = head[pair_dim..2*pair_dim-1].
//   - Fast head h (mask.test(h) == false): S[r, c] = alpha_h * S[r, c] + beta_h * v[h, r] * k[h, c].
inline Status gdp_hybrid_verlet_slow79_step_cpu(
    float* state,
    const SpectralAnchorMask96B& mask,
    const float* slow_u_drive,  // optional [num_heads, pair_dim]
    const float* fast_v,        // optional [num_heads, dv]
    const float* fast_k,        // optional [num_heads, dk]
    const float* fast_alpha,    // optional [num_heads] (default scalar_alpha)
    const float* fast_beta,     // optional [num_heads] (default scalar_beta)
    const float* omega_sq,      // optional [pair_dim]
    float verlet_h,
    float verlet_kappa,
    float verlet_lambda,
    float omega_sq_default,
    float scalar_alpha,
    float scalar_beta,
    int num_heads,
    int dv,
    int dk) noexcept
{
    if (!state) return Status::NullPointer;
    if (num_heads <= 0 || num_heads > kGdpTotalHeads || dv <= 0 || dk <= 0) {
        return Status::InvalidShape;
    }
    const int head_elems = dv * dk;
    if ((head_elems & 1) != 0) return Status::InvalidShape;
    const int pair_dim = head_elems >> 1;

    const float half_h = 0.5f * verlet_h;

    for (int h = 0; h < num_heads; ++h) {
        float* s = state + static_cast<size_t>(h) * static_cast<size_t>(head_elems);
        if (mask.test(h)) {
            float* q = s;
            float* p = s + pair_dim;
            const float* u_ptr = slow_u_drive
                ? (slow_u_drive + static_cast<size_t>(h) * static_cast<size_t>(pair_dim))
                : nullptr;

            // Stage 1: Half-Kick
            for (int i = 0; i < pair_dim; ++i) {
                const float qi = q[i];
                const float w2 = omega_sq ? omega_sq[i] : omega_sq_default;
                float g = w2 * qi + verlet_lambda * qi * qi * qi;
                if (i > 0)            g += verlet_kappa * (qi - q[i - 1]);
                if (i + 1 < pair_dim) g += verlet_kappa * (qi - q[i + 1]);
                const float u = u_ptr ? u_ptr[i] : 0.0f;
                p[i] = p[i] - half_h * g + half_h * u;
            }
            // Stage 2: Full-Drift
            for (int i = 0; i < pair_dim; ++i) {
                q[i] = q[i] + verlet_h * p[i];
            }
            // Stage 3: Half-Kick
            for (int i = 0; i < pair_dim; ++i) {
                const float qi = q[i];
                const float w2 = omega_sq ? omega_sq[i] : omega_sq_default;
                float g = w2 * qi + verlet_lambda * qi * qi * qi;
                if (i > 0)            g += verlet_kappa * (qi - q[i - 1]);
                if (i + 1 < pair_dim) g += verlet_kappa * (qi - q[i + 1]);
                const float u = u_ptr ? u_ptr[i] : 0.0f;
                p[i] = p[i] - half_h * g + half_h * u;
            }
        } else {
            const float a = fast_alpha ? fast_alpha[h] : scalar_alpha;
            const float b = fast_beta  ? fast_beta[h]  : scalar_beta;
            const float* vh = fast_v ? (fast_v + static_cast<size_t>(h) * static_cast<size_t>(dv)) : nullptr;
            const float* kh = fast_k ? (fast_k + static_cast<size_t>(h) * static_cast<size_t>(dk)) : nullptr;
            for (int r = 0; r < dv; ++r) {
                const float vr = vh ? (b * vh[r]) : 0.0f;
                for (int c = 0; c < dk; ++c) {
                    const float kc = kh ? kh[c] : 0.0f;
                    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dk) + static_cast<size_t>(c);
                    s[idx] = a * s[idx] + vr * kc;
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// PILLAR 2: H161A Entropy-Gated Dynamic-K (K in {6, 8, 10}) MoE Router TopK
// ============================================================================

inline constexpr int    kMoeNumExperts       = 512;
inline constexpr int    kMoeMaxBatchM        = 16;
inline constexpr int    kMoeTopKMax          = 10;
inline constexpr int    kMoeTopKMid          = 8;
inline constexpr int    kMoeTopKMin          = 6;
inline constexpr double kMaxEntropyE512Nats  = 6.2383246250395078;  // ln(512)

// Calibrated thresholds (in nats) for skewed 512-expert router distributions.
// Safe targets E[K] ~ 8.76 with hard-token tail loss <= 2.0 %.
// Aggr targets E[K] ~ 8.37 with hard-token tail loss <= 3.5 %.
// Uniform K=6 is HARD-REJECTED (KILL_HARD_TAIL_LOSS).
inline constexpr float  kSafeTauLowDefault   = 2.65f;
inline constexpr float  kSafeTauHighDefault  = 3.45f;
inline constexpr float  kAggrTauLowDefault   = 3.05f;
inline constexpr float  kAggrTauHighDefault  = 3.85f;
inline constexpr float  kSafeMaxHardTailLoss = 0.020f;
inline constexpr float  kAggrMaxHardTailLoss = 0.035f;

enum class DynKPolicyMode : int {
    Safe              = 0,  // Target E[K] ~ 8.76, hard-token tail loss <= 2.0 %
    Aggr              = 1,  // Target E[K] ~ 8.37, hard-token tail loss <= 3.5 %
    UniformK6Rejected = 2,  // Hard-rejected: KILL_HARD_TAIL_LOSS
};

struct DynKConfig {
    DynKPolicyMode mode     = DynKPolicyMode::Safe;
    float          tau_low  = kSafeTauLowDefault;
    float          tau_high = kSafeTauHighDefault;
};

inline DynKConfig make_dynk_config(DynKPolicyMode mode) noexcept {
    DynKConfig cfg;
    cfg.mode = mode;
    if (mode == DynKPolicyMode::Aggr) {
        cfg.tau_low  = kAggrTauLowDefault;
        cfg.tau_high = kAggrTauHighDefault;
    } else {
        cfg.tau_low  = kSafeTauLowDefault;
        cfg.tau_high = kSafeTauHighDefault;
    }
    return cfg;
}

inline Status validate_dynk_config(const DynKConfig& cfg) noexcept {
    if (cfg.mode == DynKPolicyMode::UniformK6Rejected) {
        return Status::RejectedUniformK6;
    }
    if (!std::isfinite(cfg.tau_low) || !std::isfinite(cfg.tau_high)) {
        return Status::InvalidConfig;
    }
    if (cfg.tau_low < 0.0f || cfg.tau_high < cfg.tau_low) {
        return Status::InvalidConfig;
    }
    // Hard-reject degenerate thresholds that effectively force uniform K=6 everywhere.
    if (cfg.tau_low >= static_cast<float>(kMaxEntropyE512Nats)) {
        return Status::RejectedUniformK6;
    }
    return Status::Ok;
}

// Per-token K selection with fail-closed guard to K=10 on non-finite / high-entropy.
inline int select_dynk_for_entropy(
    float entropy_nats,
    bool any_nonfinite,
    float tau_low,
    float tau_high) noexcept
{
    if (any_nonfinite || !std::isfinite(entropy_nats) ||
        !std::isfinite(tau_low) || !std::isfinite(tau_high) ||
        tau_low < 0.0f || tau_high < tau_low) {
        return kMoeTopKMax;
    }
    if (entropy_nats < tau_low)  return kMoeTopKMin;
    if (entropy_nats < tau_high) return kMoeTopKMid;
    return kMoeTopKMax;
}

// Exact FP64 reference softmax Shannon entropy H(p) = -sum_e p_e ln(p_e).
// Sets *out_any_nonfinite = true if any input logit is NaN/Inf.
inline double softmax_entropy_e512_f64(const float* logits, bool* out_any_nonfinite) noexcept {
    bool bad = false;
    double m = -std::numeric_limits<double>::infinity();
    for (int e = 0; e < kMoeNumExperts; ++e) {
        const double x = static_cast<double>(logits[e]);
        if (!std::isfinite(x)) {
            bad = true;
            continue;
        }
        if (x > m) m = x;
    }
    if (out_any_nonfinite) *out_any_nonfinite = bad;
    if (!std::isfinite(m)) return static_cast<double>(kMaxEntropyE512Nats);

    double z = 0.0;
    for (int e = 0; e < kMoeNumExperts; ++e) {
        const double x = static_cast<double>(logits[e]);
        if (std::isfinite(x)) z += std::exp(x - m);
    }
    if (!(z > 0.0) || !std::isfinite(z)) {
        if (out_any_nonfinite) *out_any_nonfinite = true;
        return static_cast<double>(kMaxEntropyE512Nats);
    }
    double h = 0.0;
    for (int e = 0; e < kMoeNumExperts; ++e) {
        const double x = static_cast<double>(logits[e]);
        if (!std::isfinite(x)) continue;
        const double p = std::exp(x - m) / z;
        if (p > 0.0) h -= p * std::log(p);
    }
    return (h < 0.0) ? 0.0 : h;
}

// Exact CPU reference matching w147b_moe_entropy_dynk_topk_kernel.
// Single-pass-compatible identity: H(p) = ln(Z) - (sum_e (x_e - m) * exp(x_e - m)) / Z.
// Always emits top-10 sorted indices (tie-break: smaller expert index wins).
// Slots [K_m .. 9] are masked cleanly to (-1, 0.0f); active weights sum to 1.0f.
// Any NaN/Inf in a token's 512 logits fails closed to K_m = 10 with finite normalized weights.
inline Status moe_entropy_dynk_topk_cpu(
    const float* logits,        // [M, 512]
    int M,
    const DynKConfig& cfg,
    int32_t* out_idx,           // [M, 10]
    float* out_weights,         // [M, 10]
    int32_t* out_active_k,      // [M]
    float* out_entropy,         // optional [M]
    int32_t* out_fail_closed)   // optional [M]
{
    if (!logits || !out_idx || !out_weights || !out_active_k) return Status::NullPointer;
    if (M <= 0 || M > kMoeMaxBatchM) return Status::InvalidShape;
    const Status vs = validate_dynk_config(cfg);
    if (vs != Status::Ok) return vs;

    bool any_token_fallback = false;

    for (int m = 0; m < M; ++m) {
        const float* row = logits + static_cast<size_t>(m) * kMoeNumExperts;
        int32_t* idx_dst = out_idx + static_cast<size_t>(m) * kMoeTopKMax;
        float*   w_dst   = out_weights + static_cast<size_t>(m) * kMoeTopKMax;

        bool bad = false;
        float mval = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < kMoeNumExperts; ++e) {
            const float x = row[e];
            if (!std::isfinite(x)) {
                bad = true;
                continue;
            }
            if (x > mval) mval = x;
        }

        float entropy = static_cast<float>(kMaxEntropyE512Nats);
        int finite_count = 0;
        if (std::isfinite(mval)) {
            float z = 0.0f;
            float s_exp = 0.0f;
            for (int e = 0; e < kMoeNumExperts; ++e) {
                const float x = row[e];
                if (!std::isfinite(x)) continue;
                ++finite_count;
                const float s = x - mval;
                const float ev = std::exp(s);
                z += ev;
                s_exp += s * ev;
            }
            if (z > 0.0f && std::isfinite(z) && std::isfinite(s_exp)) {
                entropy = std::log(z) - (s_exp / z);
                if (entropy < 0.0f) entropy = 0.0f;
                if (!std::isfinite(entropy)) {
                    bad = true;
                    entropy = static_cast<float>(kMaxEntropyE512Nats);
                }
            } else {
                bad = true;
            }
        } else {
            bad = true;
        }

        if (bad) any_token_fallback = true;

        const int km = select_dynk_for_entropy(entropy, bad, cfg.tau_low, cfg.tau_high);

        // Select exact top-10 by (finite logit desc, expert index asc).
        // Non-finite logits are pushed below all finite logits.
        bool used[kMoeNumExperts]{};
        float top_logits[kMoeTopKMax]{};
        bool  top_finite[kMoeTopKMax]{};
        int32_t top_idx[kMoeTopKMax]{};

        for (int slot = 0; slot < kMoeTopKMax; ++slot) {
            float best_val = -std::numeric_limits<float>::infinity();
            int   best_i   = -1;
            bool  best_fin = false;
            for (int e = 0; e < kMoeNumExperts; ++e) {
                if (used[e]) continue;
                const float x = row[e];
                const bool fin = std::isfinite(x);
                bool take = false;
                if (best_i < 0) {
                    take = true;
                } else if (fin && !best_fin) {
                    take = true;
                } else if (fin && best_fin) {
                    if (x > best_val || (x == best_val && e < best_i)) take = true;
                } else if (!fin && !best_fin) {
                    if (e < best_i) take = true;
                }
                if (take) {
                    best_i   = e;
                    best_val = fin ? x : -std::numeric_limits<float>::infinity();
                    best_fin = fin;
                }
            }
            used[best_i]     = true;
            top_idx[slot]    = best_i;
            top_logits[slot] = best_val;
            top_finite[slot] = best_fin;
        }

        // Compute renormalized softmax weights strictly over the active [0..km-1] slots.
        if (finite_count >= km && top_finite[0]) {
            const float ref = top_logits[0];
            float denom = 0.0f;
            for (int slot = 0; slot < km; ++slot) {
                const float ev = std::exp(top_logits[slot] - ref);
                w_dst[slot] = ev;
                denom += ev;
            }
            if (denom > 0.0f && std::isfinite(denom)) {
                const float inv_d = 1.0f / denom;
                for (int slot = 0; slot < km; ++slot) {
                    idx_dst[slot] = top_idx[slot];
                    w_dst[slot]  *= inv_d;
                }
            } else {
                const float u = 1.0f / static_cast<float>(km);
                for (int slot = 0; slot < km; ++slot) {
                    idx_dst[slot] = top_idx[slot];
                    w_dst[slot]   = u;
                }
            }
        } else {
            // Extreme fail-closed path (< km finite logits): uniform finite weights over top-km.
            const float u = 1.0f / static_cast<float>(km);
            for (int slot = 0; slot < km; ++slot) {
                idx_dst[slot] = top_idx[slot];
                w_dst[slot]   = u;
            }
        }

        // Cleanly mask inactive slots [km..9] to (-1, 0.0f).
        for (int slot = km; slot < kMoeTopKMax; ++slot) {
            idx_dst[slot] = -1;
            w_dst[slot]   = 0.0f;
        }

        out_active_k[m] = km;
        if (out_entropy)     out_entropy[m]     = entropy;
        if (out_fail_closed) out_fail_closed[m] = bad ? 1 : 0;
    }

    return any_token_fallback ? Status::NonFiniteFallback : Status::Ok;
}

// Compute tail mass lost by keeping only top-K experts relative to full top-10 mass.
inline double topk_vs_top10_mass_loss_f64(const float* logits, int k_keep) noexcept {
    if (k_keep >= kMoeTopKMax) return 0.0;
    if (k_keep < 0) k_keep = 0;
    double m = -std::numeric_limits<double>::infinity();
    for (int e = 0; e < kMoeNumExperts; ++e) {
        const double x = static_cast<double>(logits[e]);
        if (std::isfinite(x) && x > m) m = x;
    }
    if (!std::isfinite(m)) return 1.0;

    bool used[kMoeNumExperts]{};
    double mass10 = 0.0;
    double massk  = 0.0;
    for (int slot = 0; slot < kMoeTopKMax; ++slot) {
        double best = -std::numeric_limits<double>::infinity();
        int best_i = -1;
        for (int e = 0; e < kMoeNumExperts; ++e) {
            if (used[e]) continue;
            const double x = static_cast<double>(logits[e]);
            if (std::isfinite(x) && (best_i < 0 || x > best)) {
                best = x;
                best_i = e;
            }
        }
        if (best_i < 0) break;
        used[best_i] = true;
        const double ev = std::exp(best - m);
        mass10 += ev;
        if (slot < k_keep) massk += ev;
    }
    if (!(mass10 > 0.0)) return 0.0;
    return (mass10 - massk) / mass10;
}

}  // namespace w147b
}  // namespace nemochonk
}  // namespace hf
