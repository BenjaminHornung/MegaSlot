#pragma once

// Wave-95 (Invention AH): Zero-QKV LoRA Cartridge Hot-Swap KV Preservation.
//
// Pure C++20, host-only (0% GPU, zero CUDA/HIP includes, zero external dependencies).
// Implements the fail-closed eligibility gate (`ZeroQkvHotswapCert`) and tail-refresh
// preservation planner matching `nemochonk-lab/scripts/gate_zero_qkv_cartridge_hotswap.py`
// (Theorems AH1-AH5):
//   1. QKV_LEAK == 0: zero non-zero LoRA weights may touch ANY NoPE-DSA (or attention)
//      wq / wk / wv / wq_b / wqkv / q_proj / k_proj / v_proj / idx_wq / idx_wk /
//      idx_weights_proj / weights_proj target.
//   2. Spectral Norm Bound: exact FP64 compact Gram+Jacobi spectral norm
//        ||sum_i s_i B_i A_i||_2 = sqrt(lambda_max(S_b G_a S_b^T))
//      never materializes d_out x d_in and verifies:
//        w_s * max_t |scale_t| * ||B_t A_t||_2 <= NEFON_LORA_HOTSWAP_MAX_NORM (default 0.18)
//      plus optional exact pairwise difference bound:
//        w_s * max_t ||s_{a,t} B_{a,t} A_{a,t} - s_{b,t} B_{b,t} A_{b,t}||_2 <= threshold.
//   3. Same V4 depth & compatible trunk config: fail closed to full prefix invalidation on
//      any V4 depth mismatch, non-finite factor, unsupported INT8 payload, missing scan,
//      blind zero-refresh (W == 0), or NEFON_LORA_ZERO_QKV_KV_PRESERVE=0.
//   4. Tail-refresh preservation: preserves max(0, common_prefix_len - W) (aligned down to
//      block_tokens = 256 when block-aligned state restoration is used) and forces re-prefill
//      of ONLY the trailing W tokens under the new cartridge to heal fast GDP-H3 heads.

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hf {
namespace nemochonk {
namespace zero_qkv {

inline constexpr int kDefaultTailTokens = 512;
inline constexpr int kMinTailTokens = 64;
inline constexpr int kMaxTailTokens = 4096;
inline constexpr int kRecommendedTailMin = 512;
inline constexpr int kRecommendedTailMax = 1024;
inline constexpr double kDefaultMaxNorm = 0.18;
inline constexpr double kMinMaxNorm = 0.01;
inline constexpr double kMaxMaxNorm = 1.0;
inline constexpr size_t kDefaultBlockTokens = 256u;

struct ZeroQkvHotswapPolicy {
    bool enabled = false;                 // NEFON_LORA_ZERO_QKV_KV_PRESERVE (strict default 0)
    int tail_tokens = kDefaultTailTokens; // NEFON_LORA_HOTSWAP_TAIL_TOKENS (64..4096, default 512)
    double max_norm_threshold = kDefaultMaxNorm; // NEFON_LORA_HOTSWAP_MAX_NORM (0.01..1.0, default 0.18)
    double born_scale_w_s = 1.0;          // Born scale multiplier w_s (> 0, finite)
};

namespace detail {

inline bool ieq_char(char a, char b) noexcept {
    if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
    return a == b;
}

inline bool parse_strict_opt_in_bool(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (ieq_char(v[0], 't') && ieq_char(v[1], 'r') && ieq_char(v[2], 'u') &&
        ieq_char(v[3], 'e') && v[4] == '\0') return true;
    if (ieq_char(v[0], 'o') && ieq_char(v[1], 'n') && v[2] == '\0') return true;
    if (ieq_char(v[0], 'y') && ieq_char(v[1], 'e') && ieq_char(v[2], 's') &&
        v[3] == '\0') return true;
    return false;
}

inline int parse_clamped_int(const char* v, int def_val, int lo, int hi) noexcept {
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return def_val;
    if (parsed < static_cast<long>(lo)) return lo;
    if (parsed > static_cast<long>(hi)) return hi;
    return static_cast<int>(parsed);
}

inline double parse_clamped_double(const char* v, double def_val, double lo, double hi) noexcept {
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || !std::isfinite(parsed)) return def_val;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return def_val;
    return std::clamp(parsed, lo, hi);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = s | ((e + 113u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline std::string to_lower_copy(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

inline bool is_forbidden_qkv_token(std::string_view tok) noexcept {
    return tok == "wq" ||
           tok == "wk" ||
           tok == "wv" ||
           tok == "wq_b" ||
           tok == "wqkv" ||
           tok == "q_proj" ||
           tok == "k_proj" ||
           tok == "v_proj" ||
           tok == "qkv_proj" ||
           tok == "idx_wq" ||
           tok == "idx_wq_b" ||
           tok == "idx_wk" ||
           tok == "idx_weights_proj" ||
           tok == "weights_proj";
}

// Symmetric Jacobi eigendecomposition of an n x n matrix A (row-major).
// On exit, `evals` holds the eigenvalues (unsorted) and `evecs` holds orthonormal
// eigenvectors stored column-wise (`evecs[row * n + col]`).
// Returns false if any non-finite value is encountered.
inline bool jacobi_eigen_symmetric(
    std::vector<double>& a,
    int n,
    std::vector<double>& evals,
    std::vector<double>* evecs)
{
    if (n <= 0) {
        evals.clear();
        if (evecs) evecs->clear();
        return true;
    }
    const size_t N = static_cast<size_t>(n);
    if (evecs) {
        evecs->assign(N * N, 0.0);
        for (size_t i = 0; i < N; ++i) (*evecs)[i * N + i] = 1.0;
    }
    for (double v : a) {
        if (!std::isfinite(v)) return false;
    }
    if (n == 1) {
        evals.assign(1, a[0]);
        return true;
    }

    // Symmetrize strictly to guard against tiny rounding asymmetry.
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            const double sym = 0.5 * (a[i * N + j] + a[j * N + i]);
            a[i * N + j] = sym;
            a[j * N + i] = sym;
        }
    }

    double max_diag_scale = 0.0;
    for (size_t i = 0; i < N; ++i) {
        max_diag_scale = std::max(max_diag_scale, std::fabs(a[i * N + i]));
    }
    const int max_sweeps = 64;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = std::fabs(a[p * N + q]);
                if (apq > max_off) max_off = apq;
            }
        }
        const double tol = std::max(1e-14 * std::max(1.0, max_diag_scale), 1e-30);
        if (max_off <= tol) break;

        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = a[p * N + q];
                if (std::fabs(apq) <= tol * 0.1) continue;
                const double app = a[p * N + p];
                const double aqq = a[q * N + q];
                const double tau = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (tau >= 0.0) {
                    t = 1.0 / (tau + std::hypot(1.0, tau));
                } else {
                    t = -1.0 / (-tau + std::hypot(1.0, tau));
                }
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;

                a[p * N + p] = app - t * apq;
                a[q * N + q] = aqq + t * apq;
                a[p * N + q] = 0.0;
                a[q * N + p] = 0.0;
                max_diag_scale = std::max(
                    max_diag_scale,
                    std::max(std::fabs(a[p * N + p]), std::fabs(a[q * N + q])));

                for (size_t r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = a[r * N + p];
                    const double arq = a[r * N + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    a[r * N + p] = nrp;
                    a[p * N + r] = nrp;
                    a[r * N + q] = nrq;
                    a[q * N + r] = nrq;
                }
                if (evecs) {
                    for (size_t r = 0; r < N; ++r) {
                        const double vrp = (*evecs)[r * N + p];
                        const double vrq = (*evecs)[r * N + q];
                        (*evecs)[r * N + p] = c * vrp - s * vrq;
                        (*evecs)[r * N + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
    }

    evals.resize(N);
    for (size_t i = 0; i < N; ++i) {
        if (!std::isfinite(a[i * N + i])) return false;
        evals[i] = a[i * N + i];
    }
    return true;
}

} // namespace detail

// Pure (uncached) environment parser honoring MEGASLOT_* over NEFON_*.
inline ZeroQkvHotswapPolicy parse_zero_qkv_policy_from_env() noexcept {
    ZeroQkvHotswapPolicy p;
    p.enabled = detail::parse_strict_opt_in_bool(hf::env::get("NEFON_LORA_ZERO_QKV_KV_PRESERVE"));
    p.tail_tokens = detail::parse_clamped_int(
        hf::env::get("NEFON_LORA_HOTSWAP_TAIL_TOKENS"),
        kDefaultTailTokens, kMinTailTokens, kMaxTailTokens);
    p.max_norm_threshold = detail::parse_clamped_double(
        hf::env::get("NEFON_LORA_HOTSWAP_MAX_NORM"),
        kDefaultMaxNorm, kMinMaxNorm, kMaxMaxNorm);
    p.born_scale_w_s = 1.0;
    return p;
}

// Structural AH1 QKV / DSA-indexer target detector.
// Flags any module targeting wq / wk / wv / wq_b / wqkv / q_proj / k_proj / v_proj /
// qkv_proj inside an attention/indexer/mixer module, OR any idx_wq / idx_wq_b / idx_wk /
// idx_weights_proj / weights_proj target anywhere.
inline bool is_qkv_leak_module_name(std::string_view raw_name) {
    if (raw_name.empty()) return false;
    std::string s = detail::to_lower_copy(raw_name);
    if (s.rfind("base_model.model.", 0) == 0) {
        s.erase(0, std::strlen("base_model.model."));
    }
    for (const std::string_view suffix : {".lora_a", ".lora_b", ".weight"}) {
        if (s.size() >= suffix.size() &&
            s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
            s.erase(s.size() - suffix.size());
        }
    }

    const bool has_attn_ctx =
        (s.find("attention") != std::string::npos) ||
        (s.find("attn") != std::string::npos) ||
        (s.find("indexer") != std::string::npos) ||
        (s.find("mixer") != std::string::npos);

    // Split on '.' and inspect each path component.
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t dot = s.find('.', pos);
        const std::string_view tok = (dot == std::string::npos)
            ? std::string_view(s).substr(pos)
            : std::string_view(s).substr(pos, dot - pos);
        if (tok == "idx_wq" || tok == "idx_wq_b" || tok == "idx_wk" ||
            tok == "idx_weights_proj" || tok == "weights_proj") {
            return true;
        }
        if (has_attn_ctx && detail::is_forbidden_qkv_token(tok)) {
            return true;
        }
        if (dot == std::string::npos) break;
        pos = dot + 1;
    }
    return false;
}

// Host-side factor view for a single LoRA target matrix (FP32 or plain PerRank/Group128 INT8).
struct LoRATargetFactorView {
    std::string name;
    int out_dim = 0;
    int in_dim = 0;
    int rank = 0;
    double scale = 0.0;

    // FP32 factors (preferred when present).
    const float* a = nullptr; // [rank, in_dim] row-major
    const float* b = nullptr; // [rank, out_dim] if b_transposed else [out_dim, rank]
    bool b_transposed = false;

    // Optional plain INT8 fallback payload (device_int8_staged adapters).
    const int8_t* a_q8 = nullptr;          // [rank, in_dim]
    const int8_t* b_q8 = nullptr;          // [out_dim, rank]
    const float* a_scales_f32 = nullptr;   // [rank] (nullable -> use f16)
    const float* b_scales_f32 = nullptr;   // [rank] (nullable -> use f16)
    const uint16_t* a_scales_f16 = nullptr;// [rank]
    const uint16_t* b_scales_f16 = nullptr;// [rank]
    const float* a_group_scales_f32 = nullptr;
    const float* b_group_scales_f32 = nullptr;
    int scale_group = 0;
    bool has_int8_payload = false;
    bool int8_supported = false;

    bool has_fp32() const noexcept {
        return a != nullptr && b != nullptr && rank > 0 && in_dim > 0 && out_dim > 0;
    }

    bool has_supported_int8() const noexcept {
        return has_int8_payload && int8_supported && a_q8 != nullptr && b_q8 != nullptr &&
               rank > 0 && in_dim > 0 && out_dim > 0;
    }

    double read_a(int r, int i) const noexcept {
        if (has_fp32()) {
            return static_cast<double>(a[static_cast<size_t>(r) * static_cast<size_t>(in_dim) +
                                         static_cast<size_t>(i)]);
        }
        if (has_supported_int8()) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(in_dim) +
                               static_cast<size_t>(i);
            double sc = 1.0;
            if (scale_group > 0 && a_group_scales_f32 != nullptr) {
                const size_t ng = (static_cast<size_t>(in_dim) + static_cast<size_t>(scale_group) - 1u) /
                                  static_cast<size_t>(scale_group);
                sc = static_cast<double>(a_group_scales_f32[static_cast<size_t>(r) * ng +
                                                            static_cast<size_t>(i / scale_group)]);
            } else if (a_scales_f32 != nullptr) {
                sc = static_cast<double>(a_scales_f32[r]);
            } else if (a_scales_f16 != nullptr) {
                sc = static_cast<double>(detail::f16_bits_to_f32(a_scales_f16[r]));
            }
            return static_cast<double>(a_q8[idx]) * sc;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    double read_b(int o, int r) const noexcept {
        if (has_fp32()) {
            if (b_transposed) {
                return static_cast<double>(b[static_cast<size_t>(r) * static_cast<size_t>(out_dim) +
                                             static_cast<size_t>(o)]);
            }
            return static_cast<double>(b[static_cast<size_t>(o) * static_cast<size_t>(rank) +
                                         static_cast<size_t>(r)]);
        }
        if (has_supported_int8()) {
            const size_t idx = static_cast<size_t>(o) * static_cast<size_t>(rank) +
                               static_cast<size_t>(r);
            double sc = 1.0;
            if (scale_group > 0 && b_group_scales_f32 != nullptr) {
                const size_t ng = (static_cast<size_t>(out_dim) + static_cast<size_t>(scale_group) - 1u) /
                                  static_cast<size_t>(scale_group);
                sc = static_cast<double>(b_group_scales_f32[static_cast<size_t>(r) * ng +
                                                            static_cast<size_t>(o / scale_group)]);
            } else if (b_scales_f32 != nullptr) {
                sc = static_cast<double>(b_scales_f32[r]);
            } else if (b_scales_f16 != nullptr) {
                sc = static_cast<double>(detail::f16_bits_to_f32(b_scales_f16[r]));
            }
            return static_cast<double>(b_q8[idx]) * sc;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
};

// Returns true if either A or B contains a non-zero element (or false on exact all-zero).
// Sets `out_non_finite = true` if any NaN/Inf is encountered.
inline bool factor_has_nonzero(const LoRATargetFactorView& f, bool& out_non_finite) noexcept {
    out_non_finite = false;
    if (!std::isfinite(f.scale)) {
        out_non_finite = true;
        return true;
    }
    if (f.rank <= 0 || f.in_dim <= 0 || f.out_dim <= 0) {
        return false;
    }
    if (!f.has_fp32() && !f.has_supported_int8()) {
        out_non_finite = true;
        return true;
    }
    bool nonzero = false;
    for (int r = 0; r < f.rank; ++r) {
        for (int i = 0; i < f.in_dim; ++i) {
            const double v = f.read_a(r, i);
            if (!std::isfinite(v)) {
                out_non_finite = true;
                return true;
            }
            if (v != 0.0) nonzero = true;
        }
    }
    for (int o = 0; o < f.out_dim; ++o) {
        for (int r = 0; r < f.rank; ++r) {
            const double v = f.read_b(o, r);
            if (!std::isfinite(v)) {
                out_non_finite = true;
                return true;
            }
            if (v != 0.0) nonzero = true;
        }
    }
    return nonzero;
}

struct SignedFactorTerm {
    const LoRATargetFactorView* factor = nullptr;
    double sign = 1.0; // +1.0 for A, -1.0 for -B
};

// Exact FP64 spectral norm ||sum_t (sign_t * scale_t * B_t A_t)||_2 and Frobenius norm
// computed strictly via compact K x K Gram matrices (K = sum r_t) + symmetric Jacobi
// eigendecomposition, without ever materializing d_out x d_in:
//   G_a = A_cat A_cat^T,  G_b = B_cat^T B_cat = V diag(mu) V^T,
//   S_b = diag(sqrt(max(mu, 0))) V^T,
//   ||B_cat A_cat||_2 = sqrt(lambda_max(S_b G_a S_b^T)),
//   ||B_cat A_cat||_F = sqrt(tr(G_b G_a)).
//
// Pre-scales A_cat by 1/a_max and B_cat by 1/b_max so FP64 Gram matrices stay in [-1, 1]
// and never overflow or underflow. Returns false on non-finite / malformed / incompatible dims.
inline bool compute_exact_delta_norms(
    const std::vector<SignedFactorTerm>& terms,
    double& out_spec,
    double& out_frob)
{
    out_spec = 0.0;
    out_frob = 0.0;
    if (terms.empty()) return true;

    int in_dim = -1;
    int out_dim = -1;
    // Combine duplicate identical factor pointers (e.g. +fa and -fa) before Gram accumulation so
    // exact self-cancellation yields exact 0.0 without O(sqrt(eps_fp64)) FMA rounding noise.
    std::vector<SignedFactorTerm> active_terms;
    active_terms.reserve(terms.size());
    for (const auto& t : terms) {
        if (!t.factor || !std::isfinite(t.sign) || !std::isfinite(t.factor->scale)) return false;
        const auto& f = *t.factor;
        if (f.rank <= 0 || f.in_dim <= 0 || f.out_dim <= 0) return false;
        if (!f.has_fp32() && !f.has_supported_int8()) return false;
        if (in_dim < 0) {
            in_dim = f.in_dim;
            out_dim = f.out_dim;
        } else if (f.in_dim != in_dim || f.out_dim != out_dim) {
            return false;
        }
        bool combined = false;
        for (auto& m : active_terms) {
            if (m.factor == t.factor) {
                m.sign += t.sign;
                combined = true;
                break;
            }
        }
        if (!combined) {
            active_terms.push_back(t);
        }
    }
    int total_k = 0;
    for (const auto& t : active_terms) {
        if (std::fabs(t.sign * t.factor->scale) != 0.0) {
            total_k += t.factor->rank;
        }
    }
    if (total_k <= 0) return true;

    const size_t K = static_cast<size_t>(total_k);
    const size_t IN = static_cast<size_t>(in_dim);
    const size_t OUT = static_cast<size_t>(out_dim);

    // Track per-term effective magnitude |scale| and sign; absorb into B so A scaling is clean.
    double a_max = 0.0;
    double b_max = 0.0;
    for (const auto& t : active_terms) {
        const auto& f = *t.factor;
        const double eff_abs = std::fabs(t.sign * f.scale);
        if (eff_abs == 0.0) continue;
        for (int r = 0; r < f.rank; ++r) {
            for (int i = 0; i < f.in_dim; ++i) {
                const double v = f.read_a(r, i);
                if (!std::isfinite(v)) return false;
                const double av = std::fabs(v);
                if (av > a_max) a_max = av;
            }
        }
        for (int o = 0; o < f.out_dim; ++o) {
            for (int r = 0; r < f.rank; ++r) {
                const double v = f.read_b(o, r);
                if (!std::isfinite(v)) return false;
                const double av = std::fabs(v) * eff_abs;
                if (av > b_max) b_max = av;
            }
        }
    }
    if (a_max == 0.0 || b_max == 0.0) {
        out_spec = 0.0;
        out_frob = 0.0;
        return true;
    }
    const double inv_a = 1.0 / a_max;
    const double inv_b = 1.0 / b_max;
    const double scale_back = a_max * b_max;

    // Pack scaled A_cat [K, IN] and B_cat_T [K, OUT] in contiguous row-major FP64 so both
    // Gram products are cache-friendly sequential dot products.
    std::vector<double> a_cat(K * IN, 0.0);
    std::vector<double> bt_cat(K * OUT, 0.0);
    size_t k_off = 0;
    for (const auto& t : active_terms) {
        const auto& f = *t.factor;
        const double eff = t.sign * f.scale;
        if (eff == 0.0) {
            continue;
        }
        const double b_mul = eff * inv_b;
        for (int r = 0; r < f.rank; ++r) {
            double* a_dst = a_cat.data() + (k_off + static_cast<size_t>(r)) * IN;
            if (f.has_fp32()) {
                const float* a_src = f.a + static_cast<size_t>(r) * IN;
                for (size_t i = 0; i < IN; ++i) a_dst[i] = static_cast<double>(a_src[i]) * inv_a;
            } else {
                for (int i = 0; i < f.in_dim; ++i) a_dst[static_cast<size_t>(i)] = f.read_a(r, i) * inv_a;
            }
            double* b_dst = bt_cat.data() + (k_off + static_cast<size_t>(r)) * OUT;
            if (f.has_fp32() && f.b_transposed) {
                const float* b_src = f.b + static_cast<size_t>(r) * OUT;
                for (size_t o = 0; o < OUT; ++o) b_dst[o] = static_cast<double>(b_src[o]) * b_mul;
            } else {
                for (int o = 0; o < f.out_dim; ++o) b_dst[static_cast<size_t>(o)] = f.read_b(o, r) * b_mul;
            }
        }
        k_off += static_cast<size_t>(f.rank);
    }

    auto build_gram = [](const std::vector<double>& mat, size_t rows, size_t cols, std::vector<double>& out_g) {
        out_g.assign(rows * rows, 0.0);
        constexpr size_t kTile = 4u;
        for (size_t p = 0; p < rows; p += kTile) {
            const size_t p_end = std::min(p + kTile, rows);
            for (size_t q = p; q < rows; ++q) {
                const double* rq = mat.data() + q * cols;
                double acc[kTile] = {0.0, 0.0, 0.0, 0.0};
                for (size_t c = 0; c < cols; ++c) {
                    const double qv = rq[c];
                    for (size_t pt = p; pt < p_end; ++pt) {
                        if (pt <= q) {
                            acc[pt - p] += mat[pt * cols + c] * qv;
                        }
                    }
                }
                for (size_t pt = p; pt < p_end; ++pt) {
                    if (pt <= q) {
                        out_g[pt * rows + q] = acc[pt - p];
                        out_g[q * rows + pt] = acc[pt - p];
                    }
                }
            }
        }
    };

    std::vector<double> g_a;
    std::vector<double> g_b;
    build_gram(a_cat, K, IN, g_a);
    build_gram(bt_cat, K, OUT, g_b);

    // Exact Frobenius norm: sqrt(tr(G_b G_a)) = sqrt(sum_{p,q} G_b[p,q] * G_a[p,q]).
    double frob_sq = 0.0;
    for (size_t i = 0; i < K * K; ++i) {
        frob_sq += g_b[i] * g_a[i];
    }
    if (!std::isfinite(frob_sq)) return false;
    out_frob = scale_back * std::sqrt(std::max(frob_sq, 0.0));

    // Exact spectral norm: eigendecompose G_b = V diag(mu) V^T, form S_b = diag(sqrt(mu_+)) V^T,
    // and eigendecompose M_sym = S_b G_a S_b^T.
    std::vector<double> mu;
    std::vector<double> vb;
    if (!detail::jacobi_eigen_symmetric(g_b, total_k, mu, &vb)) return false;

    std::vector<double> sb(K * K, 0.0);
    for (size_t p = 0; p < K; ++p) {
        const double sp = std::sqrt(std::max(mu[p], 0.0));
        for (size_t j = 0; j < K; ++j) {
            sb[p * K + j] = sp * vb[j * K + p];
        }
    }

    // temp = S_b * G_a
    std::vector<double> temp(K * K, 0.0);
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            double acc = 0.0;
            for (size_t m = 0; m < K; ++m) acc += sb[i * K + m] * g_a[m * K + j];
            temp[i * K + j] = acc;
        }
    }
    // m_sym = temp * S_b^T
    std::vector<double> m_sym(K * K, 0.0);
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i; j < K; ++j) {
            double acc = 0.0;
            for (size_t m = 0; m < K; ++m) acc += temp[i * K + m] * sb[j * K + m];
            m_sym[i * K + j] = acc;
            m_sym[j * K + i] = acc;
        }
    }

    std::vector<double> lam;
    if (!detail::jacobi_eigen_symmetric(m_sym, total_k, lam, nullptr)) return false;
    double lam_max = 0.0;
    for (double v : lam) {
        if (!std::isfinite(v)) return false;
        if (v > lam_max) lam_max = v;
    }
    out_spec = scale_back * std::sqrt(std::max(lam_max, 0.0));
    if (!std::isfinite(out_spec) || !std::isfinite(out_frob)) return false;
    if (out_spec > out_frob) {
        out_spec = out_frob;
    }
    return true;
}

struct ZeroQkvHotswapCert {
    bool certified = false;
    bool qkv_scan_complete = false;
    int qkv_leak_count = 0;
    std::vector<std::string> qkv_leak_modules;
    double max_norm = 0.0;            // max_t |scale_t| * ||B_t A_t||_2
    double max_frob = 0.0;            // max_t |scale_t| * ||B_t A_t||_F
    std::string max_norm_module;
    size_t modules_scanned = 0;
    int v4_depth = 1;
    double born_scale_w_s = 1.0;
    double threshold = kDefaultMaxNorm;
    bool has_non_finite = false;
    std::string reject_reason;
};

inline ZeroQkvHotswapCert make_base_zero_qkv_cert(
    int v4_depth = 1,
    double born_scale_w_s = 1.0,
    double threshold = kDefaultMaxNorm)
{
    ZeroQkvHotswapCert c;
    c.qkv_scan_complete = true;
    c.v4_depth = v4_depth;
    c.born_scale_w_s = born_scale_w_s;
    c.threshold = threshold;
    c.certified = std::isfinite(born_scale_w_s) && born_scale_w_s > 0.0 &&
                  std::isfinite(threshold) && threshold > 0.0;
    if (!c.certified) {
        c.reject_reason = "invalid_threshold_or_scale";
    }
    return c;
}

inline ZeroQkvHotswapCert certify_factors(
    const std::vector<LoRATargetFactorView>& targets,
    int v4_depth = 1,
    double born_scale_w_s = 1.0,
    double max_norm_threshold = kDefaultMaxNorm)
{
    ZeroQkvHotswapCert cert;
    cert.v4_depth = v4_depth;
    cert.born_scale_w_s = born_scale_w_s;
    cert.threshold = max_norm_threshold;
    cert.modules_scanned = targets.size();

    if (!std::isfinite(born_scale_w_s) || born_scale_w_s <= 0.0 ||
        !std::isfinite(max_norm_threshold) || max_norm_threshold <= 0.0) {
        cert.reject_reason = "invalid_threshold_or_scale";
        return cert;
    }

    for (const auto& f : targets) {
        if (!std::isfinite(f.scale)) {
            cert.has_non_finite = true;
            cert.reject_reason = "non_finite_scale:" + f.name;
            return cert;
        }
        if (f.has_int8_payload && !f.int8_supported && !f.has_fp32()) {
            cert.reject_reason = "unsupported_int8_payload:" + f.name;
            return cert;
        }
        if (!f.has_fp32() && !f.has_supported_int8()) {
            if (is_qkv_leak_module_name(f.name) && f.scale != 0.0) {
                cert.qkv_leak_modules.push_back(f.name);
                ++cert.qkv_leak_count;
            }
            cert.reject_reason = "missing_host_factors:" + f.name;
            return cert;
        }

        // Gate 1 (AH1): scan EVERY target for QKV / DSA-indexer leak.
        if (is_qkv_leak_module_name(f.name)) {
            bool nf = false;
            const bool nz = factor_has_nonzero(f, nf);
            if (nf) {
                cert.has_non_finite = true;
                cert.reject_reason = "non_finite_factor:" + f.name;
                return cert;
            }
            if (f.scale != 0.0 && nz) {
                cert.qkv_leak_modules.push_back(f.name);
            }
        }

        // Gate 2 (AH4): exact spectral & Frobenius norms for |scale| * ||B A||_2.
        double spec = 0.0;
        double frob = 0.0;
        if (!compute_exact_delta_norms({SignedFactorTerm{&f, 1.0}}, spec, frob)) {
            cert.has_non_finite = true;
            cert.reject_reason = "norm_compute_failed:" + f.name;
            return cert;
        }
        if (spec > cert.max_norm) {
            cert.max_norm = spec;
            cert.max_norm_module = f.name;
        }
        if (frob > cert.max_frob) {
            cert.max_frob = frob;
        }
    }

    std::sort(cert.qkv_leak_modules.begin(), cert.qkv_leak_modules.end());
    cert.qkv_leak_count = static_cast<int>(cert.qkv_leak_modules.size());
    cert.qkv_scan_complete = true;

    if (cert.qkv_leak_count > 0) {
        cert.certified = false;
        cert.reject_reason = "qkv_leak";
        return cert;
    }
    if (cert.born_scale_w_s * cert.max_norm > cert.threshold) {
        cert.certified = false;
        cert.reject_reason = "spectral_norm_exceeded";
        return cert;
    }
    cert.certified = true;
    return cert;
}

// Compute exact max_t ||s_{a,t} B_{a,t} A_{a,t} - s_{b,t} B_{b,t} A_{b,t}||_2 across all modules.
inline bool compute_pair_diff_max_norm(
    const std::vector<LoRATargetFactorView>& a_targets,
    const std::vector<LoRATargetFactorView>& b_targets,
    double& out_max_spec,
    std::string* out_worst_module = nullptr)
{
    out_max_spec = 0.0;
    if (out_worst_module) out_worst_module->clear();

    std::unordered_map<std::string, const LoRATargetFactorView*> map_a;
    std::unordered_map<std::string, const LoRATargetFactorView*> map_b;
    std::vector<std::string> names;
    names.reserve(a_targets.size() + b_targets.size());
    std::unordered_set<std::string> seen;

    for (const auto& f : a_targets) {
        map_a[f.name] = &f;
        if (seen.insert(f.name).second) names.push_back(f.name);
    }
    for (const auto& f : b_targets) {
        map_b[f.name] = &f;
        if (seen.insert(f.name).second) names.push_back(f.name);
    }
    std::sort(names.begin(), names.end());

    for (const auto& name : names) {
        std::vector<SignedFactorTerm> terms;
        if (auto it = map_a.find(name); it != map_a.end()) {
            terms.push_back(SignedFactorTerm{it->second, 1.0});
        }
        if (auto it = map_b.find(name); it != map_b.end()) {
            terms.push_back(SignedFactorTerm{it->second, -1.0});
        }
        double spec = 0.0;
        double frob = 0.0;
        if (!compute_exact_delta_norms(terms, spec, frob)) {
            return false;
        }
        if (spec > out_max_spec) {
            out_max_spec = spec;
            if (out_worst_module) *out_worst_module = name;
        }
    }
    return true;
}

// Adapter-generic view builder for hf::nemochonk::SwiftLoRAAdapter (avoids header coupling).
template <typename AdapterT>
inline std::vector<LoRATargetFactorView> build_factor_views_from_swift_lora(const AdapterT& adapter) {
    using Tp = typename std::decay_t<decltype(adapter.targets())>::value_type;
    using ScaleMode = typename Tp::Int8BScaleMode;
    std::vector<LoRATargetFactorView> views;
    views.reserve(adapter.targets().size());
    for (const auto& tp : adapter.targets()) {
        LoRATargetFactorView v;
        v.name = tp.mistral_weight_name;
        v.out_dim = tp.out_dim;
        v.in_dim = tp.in_dim;
        v.rank = tp.rank;
        v.scale = static_cast<double>(tp.scale);
        const size_t a_need = static_cast<size_t>(std::max(0, tp.rank)) *
                              static_cast<size_t>(std::max(0, tp.in_dim));
        const size_t b_need = static_cast<size_t>(std::max(0, tp.out_dim)) *
                              static_cast<size_t>(std::max(0, tp.rank));
        if (tp.a.size() >= a_need && tp.b.size() >= b_need && a_need > 0 && b_need > 0) {
            v.a = tp.a.data();
            v.b = tp.b.data();
            v.b_transposed = tp.b_transposed;
        } else if (tp.int8_payload.populated) {
            const auto& p = tp.int8_payload;
            v.has_int8_payload = true;
            const bool mode_ok =
                p.valid() &&
                p.bf16_ranks == 0 &&
                p.int8_ranks == tp.rank &&
                !p.wht_rotated &&
                (p.b_scale_mode == ScaleMode::PerRank ||
                 p.b_scale_mode == ScaleMode::PerRankGroup128);
            if (mode_ok) {
                v.int8_supported = true;
                v.a_q8 = p.a_q8.data();
                v.b_q8 = p.b_q8.data();
                v.a_scales_f32 = p.a_scales_f32.empty() ? nullptr : p.a_scales_f32.data();
                v.b_scales_f32 = p.b_scales_f32.empty() ? nullptr : p.b_scales_f32.data();
                v.a_scales_f16 = p.a_scales_f16.empty() ? nullptr : p.a_scales_f16.data();
                v.b_scales_f16 = p.b_scales_f16.empty() ? nullptr : p.b_scales_f16.data();
                if (p.b_scale_mode == ScaleMode::PerRankGroup128 && p.scale_group > 0) {
                    v.scale_group = p.scale_group;
                    v.a_group_scales_f32 = p.a_group_scales_f32.data();
                    v.b_group_scales_f32 = p.b_group_scales_f32.data();
                }
            }
        }
        views.push_back(std::move(v));
    }
    return views;
}

template <typename AdapterT>
inline ZeroQkvHotswapCert certify_swift_lora_adapter(
    const AdapterT& adapter,
    int v4_depth = 1,
    double born_scale_w_s = 1.0,
    double max_norm_threshold = kDefaultMaxNorm)
{
    return certify_factors(
        build_factor_views_from_swift_lora(adapter),
        v4_depth, born_scale_w_s, max_norm_threshold);
}

template <typename AdapterT>
inline bool compute_swift_lora_pair_diff_max_norm(
    const AdapterT& a,
    const AdapterT& b,
    double& out_max_spec,
    std::string* out_worst_module = nullptr)
{
    return compute_pair_diff_max_norm(
        build_factor_views_from_swift_lora(a),
        build_factor_views_from_swift_lora(b),
        out_max_spec, out_worst_module);
}

struct ZeroQkvPairDecision {
    bool eligible = false;
    double effective_norm = 0.0;
    const char* reason = "disabled";
};

// Fail-closed gate evaluating a transition (prev_cert -> next_cert) at (prev_v4_depth -> next_v4_depth).
// Pass `pair_diff_norm >= 0.0` to enforce exact AH4 pairwise ||DeltaW_a - DeltaW_b||_2 <= threshold
// in addition to the per-cartridge load-time bound w_s * max_norm <= threshold.
inline ZeroQkvPairDecision evaluate_hotswap_pair(
    const ZeroQkvHotswapCert& prev_cert,
    const ZeroQkvHotswapCert& next_cert,
    int prev_v4_depth,
    int next_v4_depth,
    const ZeroQkvHotswapPolicy& policy,
    double pair_diff_norm = -1.0,
    bool fixed_slots_qkv_free = true) noexcept
{
    ZeroQkvPairDecision d;
    if (!policy.enabled) {
        d.reason = "disabled";
        return d;
    }
    if (policy.tail_tokens <= 0) {
        d.reason = "zero_tail_refresh_rejected";
        return d;
    }
    if (!std::isfinite(policy.born_scale_w_s) || policy.born_scale_w_s <= 0.0 ||
        !std::isfinite(policy.max_norm_threshold) || policy.max_norm_threshold <= 0.0) {
        d.reason = "invalid_policy";
        return d;
    }
    if (prev_v4_depth != next_v4_depth || prev_cert.v4_depth != next_cert.v4_depth ||
        prev_cert.v4_depth != prev_v4_depth) {
        d.reason = "v4_depth_changed";
        return d;
    }
    if (!fixed_slots_qkv_free) {
        d.reason = "fixed_slot_qkv_leak";
        return d;
    }
    if (!prev_cert.qkv_scan_complete || !next_cert.qkv_scan_complete) {
        d.reason = "missing_qkv_scan";
        return d;
    }
    if (prev_cert.has_non_finite || next_cert.has_non_finite) {
        d.reason = "non_finite_factor";
        return d;
    }
    if (prev_cert.qkv_leak_count > 0 || next_cert.qkv_leak_count > 0) {
        d.reason = "qkv_leak";
        return d;
    }
    if (!prev_cert.certified || !next_cert.certified) {
        d.reason = "cartridge_not_certified";
        return d;
    }
    const double g_prev = policy.born_scale_w_s * prev_cert.max_norm;
    const double g_next = policy.born_scale_w_s * next_cert.max_norm;
    d.effective_norm = std::max(g_prev, g_next);
    if (!std::isfinite(g_prev) || !std::isfinite(g_next) ||
        g_prev > policy.max_norm_threshold || g_next > policy.max_norm_threshold) {
        d.reason = "spectral_norm_exceeded";
        return d;
    }
    if (pair_diff_norm >= 0.0) {
        const double g_diff = policy.born_scale_w_s * pair_diff_norm;
        d.effective_norm = g_diff;
        if (!std::isfinite(g_diff) || g_diff > policy.max_norm_threshold) {
            d.reason = "pair_diff_norm_exceeded";
            return d;
        }
    }
    d.eligible = true;
    d.reason = "certified_zero_qkv_hotswap";
    return d;
}

struct ZeroQkvHotswapPlan {
    bool preserve_kv = false;
    size_t common_prefix_len = 0;
    size_t tail_refresh_tokens = 0;
    size_t raw_preserve_len = 0;      // max(0, common_prefix_len - W)
    size_t aligned_preserve_len = 0;  // rounded down to block_tokens (0 => unaligned)
    double effective_norm = 0.0;
    double speedup_estimate_x = 1.0;  // exact common_prefix_len / tail_refresh_tokens
    const char* reason = "disabled";
};

inline ZeroQkvHotswapPlan plan_zero_qkv_hotswap(
    const ZeroQkvHotswapCert& prev_cert,
    const ZeroQkvHotswapCert& next_cert,
    int prev_v4_depth,
    int next_v4_depth,
    size_t common_prefix_len,
    const ZeroQkvHotswapPolicy& policy,
    size_t block_tokens = kDefaultBlockTokens,
    double pair_diff_norm = -1.0,
    bool fixed_slots_qkv_free = true) noexcept
{
    ZeroQkvHotswapPlan plan;
    plan.common_prefix_len = common_prefix_len;
    plan.tail_refresh_tokens = (policy.tail_tokens > 0) ? static_cast<size_t>(policy.tail_tokens) : 0u;

    const ZeroQkvPairDecision dec = evaluate_hotswap_pair(
        prev_cert, next_cert, prev_v4_depth, next_v4_depth,
        policy, pair_diff_norm, fixed_slots_qkv_free);
    plan.effective_norm = dec.effective_norm;
    if (!dec.eligible) {
        plan.reason = dec.reason;
        return plan;
    }

    const size_t W = static_cast<size_t>(policy.tail_tokens);
    if (common_prefix_len <= W) {
        plan.raw_preserve_len = 0;
        plan.aligned_preserve_len = 0;
        plan.reason = "prefix_shorter_than_tail";
        return plan;
    }

    plan.raw_preserve_len = common_prefix_len - W;
    plan.aligned_preserve_len = (block_tokens > 0u)
        ? ((plan.raw_preserve_len / block_tokens) * block_tokens)
        : plan.raw_preserve_len;
    if (plan.aligned_preserve_len == 0u) {
        plan.reason = "aligned_prefix_zero";
        return plan;
    }

    plan.preserve_kv = true;
    const size_t refresh_span = common_prefix_len - plan.aligned_preserve_len;
    plan.speedup_estimate_x = (refresh_span > 0u)
        ? (static_cast<double>(common_prefix_len) / static_cast<double>(refresh_span))
        : 1.0;
    plan.reason = "certified_zero_qkv_hotswap";
    return plan;
}

// W108-E (P0-1): Runtime depth-aware wrapper over evaluate_hotswap_pair().
// Static cartridge certification at boot runs before V4 initializes v4_k_micro_,
// so cert.v4_depth is recorded as 1 even when runtime V4 executes at depth 3.
// The true KV-preservation invariant is owner_v4_depth == cur_v4_depth (> 0),
// alongside full QKV-leak scan, spectral norm, and pairwise-diff checks.
inline ZeroQkvPairDecision evaluate_hotswap_pair_for_depths(
    const ZeroQkvHotswapCert& prev_cert,
    const ZeroQkvHotswapCert& next_cert,
    int owner_v4_depth,
    int cur_v4_depth,
    const ZeroQkvHotswapPolicy& policy,
    double pair_diff_norm = -1.0,
    bool fixed_slots_qkv_free = true) noexcept
{
    if (!policy.enabled) {
        ZeroQkvPairDecision d;
        d.reason = "disabled";
        return d;
    }
    if (owner_v4_depth <= 0 || cur_v4_depth <= 0 || owner_v4_depth != cur_v4_depth) {
        ZeroQkvPairDecision d;
        d.reason = "v4_depth_changed";
        return d;
    }
    ZeroQkvHotswapCert eff_prev = prev_cert;
    ZeroQkvHotswapCert eff_next = next_cert;
    eff_prev.v4_depth = owner_v4_depth;
    eff_next.v4_depth = cur_v4_depth;
    return evaluate_hotswap_pair(
        eff_prev, eff_next, owner_v4_depth, cur_v4_depth,
        policy, pair_diff_norm, fixed_slots_qkv_free);
}

// W108-E (P0-1): Opt-in NEFON_LORA_ANSWER_DECODE_ONLY (default 0).
// When enabled, Slot-2 adapters gated to AnswerOnly are suppressed during prefill
// so multi-turn prompts keep 100% Base fast paths and bit-identical prefill KV/GDP
// across Base and all :answer cartridges, allowing prefix-hash sharing & zero-wipe swaps.
inline bool parse_answer_decode_only_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_LORA_ANSWER_DECODE_ONLY");
    return detail::parse_strict_opt_in_bool(v);
}

inline constexpr bool should_suppress_answer_lora_in_prefill(
    bool answer_decode_only_enabled,
    bool is_prefill,
    bool is_answer_only_gate) noexcept
{
    return answer_decode_only_enabled && is_prefill && is_answer_only_gate;
}

inline constexpr bool should_exclude_slot2_from_prefix_hash(
    bool answer_decode_only_enabled,
    bool is_base_slot2,
    bool is_answer_only_gate) noexcept
{
    return answer_decode_only_enabled && !is_base_slot2 && is_answer_only_gate;
}

inline constexpr bool can_noop_answer_lora_swap(
    bool answer_decode_only_enabled,
    bool prev_is_base_or_answer,
    bool next_is_base_or_answer) noexcept
{
    return answer_decode_only_enabled && prev_is_base_or_answer && next_is_base_or_answer;
}

} // namespace zero_qkv
} // namespace nemochonk
} // namespace hf
