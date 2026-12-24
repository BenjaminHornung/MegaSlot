#pragma once

// ============================================================================
// W4D-1: Hybrid QKLT-K32 + WHT-V2 + R-QKLT standalone C++20 core (pure CPU)
//
// Implements Opus Paket #3 §3.1-§3.4 + Packet #7 (Cauchy-Schwarz residual
// guard) for Core v6 geometry (head_dim=256, 1 KV head, 8 DSA layers,
// 256K-token chunks):
//
//   - Chunk-local QKLT-K32 for K only: 32 B/token (256 bits over d=256 dims,
//     greedy reverse water-filling `alloc` with the exact Lloyd-Max STEP/DIST
//     tables from paket3/src/20_qklt_sketch.py), generalized KLT basis per
//     256K chunk (A = (Sq + rho*tr(Sq)/d*I)^{1/2}, E = A*U, D = U^T*A^{-1}),
//     plus an UNWEIGHTED residual outlier store (||k - k_hat||^2 > tau),
//     capped at 2 % of tokens, with a 4-bit saturating overflow counter
//     (robust against Base64/ASCII floods). The counter is counted and
//     applicable ONLY in explicit-tau mode (residual_tau > 0); in auto
//     top-frac mode it is reported as not applicable (Audit2b A1 — see
//     overflow_counter_applicable()). Never weighted, never QKLT for V.
//   - WHT-V2 for V only: 96 B/token (randomized Hadamard H' = H*diag(s)/sqrt(128),
//     8 groups x 32 dims, 2-bit codes + FP16 scale + FP16 zero-point per group;
//     exact scheme from paket3/src/25_kv_k2v2.py `grp(V,2,true)`).
//     Packet #9: per-chunk FP16 mean vector for V (head_dim*2 B = 512 B @ d=256
//     per 256K-token chunk, +0.002 B/tok) is subtracted BEFORE the WHT
//     (V_c = V - mu_chunk) and added back on decode; this roughly halves the
//     WHT-V2 reconstruction/attention error on common-mode-heavy V.
//   - Budget (Packet #9 clarification): 138 B/tok/layer is the PAYLOAD
//     (32 K32 + 96 WHT-V2 + ~10.3 outlier at 2 % x 516 B; report §3.4 rounds
//     138.3 -> 138) and EXCLUDES the L2 indexer code. 202 B/tok/layer =
//     138 payload + 64 B L2 -> 8M x 8 layers = 13,555,990,528 B
//     = 12.625 GiB ~ 12.6 GiB (report §3.4).
//   - Rank-invariant R-QKLT L1 sketch for the indexer/router (d=128):
//     heterogeneous per-layer byte allocation (e.g. {14,6,6}, mean 8.67 B),
//     0.1 % outlier table (260 B/entry), FP16 chunk bases; 588 MiB @ 8M
//     (<= 600 MiB hard cap, report §3.1). Rank-invariant: ridge-regularized
//     query metric keeps recall stable when cov rank < sketch dim.
//   - Cauchy-Schwarz certified score bound (Packet #7):
//     |q.k - q.k_hat| = |q.r| <= ||q|| * ||r||, with per-token residual norm
//     stored as uint8 log-quantized with ceil (certificate-safe rounding) and
//     per-chunk tau = max ||r||^2 outside the outlier table (exact at encode).
//
// Kill list honored (EXECUTION_BACKLOG_4M_100M.md): QKLT is NEVER used for V
// (2.6-12x worse than WHT-V2); "QKLT + random rest" is not used as OOD fix
// (chunk-local basis + outlier table instead).
//
// Pure C++20, no CUDA/HIP, no heap in decode/score hot paths (shared scratch),
// deterministic (fixed seeds, fixed iteration order), NaN/Inf sanitized,
// ASan/UBSan clean. Single-threaded per instance (shared scratch buffer).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace qklt_kv {

// ---------------------------------------------------------------------------
// Geometry & budget constants (Core v6: head_dim=256, 1 KV head, 8 DSA layers)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kHeadDim = 256;
inline constexpr uint32_t kSketchDim = 128;
inline constexpr uint32_t kDefaultChunkTokens = 262144;  // 256K-token chunks
inline constexpr uint32_t kDsaLayers = 8;
inline constexpr uint64_t kTokens8M = 8ull << 20;        // 8,388,608
// Audit2 P2-5: explicit cap on chunk indices. Without it, `chunks_.resize(idx+1)`
// wraps idx+1 to 0 at UINT32_MAX (OOB write) and large idx force huge allocations.
// 1M chunks x 256K tokens = 256G tokens of headroom — far beyond any deployment.
inline constexpr uint32_t kMaxChunks = 1u << 20;

inline constexpr size_t kKeyCodeBytes = 32;    // QKLT-K32: 256 bits/token
inline constexpr size_t kValueCodeBytes = 96;  // WHT-V2 (8 x (32x2bit + fp16 s + fp16 zp))
inline constexpr size_t kL2CodeBytes = 64;     // L2 rerank code (QKLT, <= 12 bit/dim)
inline constexpr size_t kOutlierEntryBytes = 516;  // u32 token index + 256 x fp16 key
inline constexpr double kOutlierMaxFrac = 0.02;   // 2 % outlier cap
inline constexpr size_t kResidualNormBytes = 1;   // uint8 log-quantized residual norm (Packet #7)
// Report §3.4: 32 + 96 + 10.3 = 138.3 -> budgeted as 138; +64 L2 = 202.3 -> 202.
// Packet #9: 138 B/tok/layer is the PAYLOAD (K32 + WHT-V2 + 2 % outlier) and
// excludes the 64 B L2 indexer code; 202 B/tok/layer = 138 + 64 L2.
//
// Audit2 P2-8: the constants below are the NOMINAL design target (Packet #9:
// "138 payload = K32+WHT-V2(96)+2% Outlier, +64 B L2 = ~202 nominal"). They
// under-count the real footprint (~204.3 B/tok/layer) because they exclude the
// per-token residual norm (1 B), the exact outlier amortization (10.32 vs 10),
// the FP16 V chunk-mean (+0.002 B/tok) and the per-chunk FP16 basis (~1.01
// B/tok). Use qklt_kv_exact_bytes_per_token_layer() / projected_size_bytes()
// for allocation decisions; projected_size_bytes() is the source of truth.
inline constexpr size_t kOutlierOverheadNominalBytes = 10;
inline constexpr size_t kBytesPerTokenLayer = 138;        // NOMINAL payload: 32 + 96 + 10 (NO L2)
inline constexpr size_t kBytesPerTokenLayerWithL2 = 202;  // NOMINAL payload 138 + 64 B L2
inline constexpr double kSketchOutlierFrac = 0.001;       // 0.1 % sketch outlier table
inline constexpr size_t kSketchOutlierEntryBytes = 260;   // u32 + 128 x fp16
inline constexpr size_t kSketchMaxBytes8M = 600ull * 1024ull * 1024ull;  // hard cap

// Packet #9: per-chunk FP16 mean vector for V: head_dim x 2 B = 512 B @ d=256
// per chunk; at 256K-token chunks this amortizes to +0.002 B/tok (inside the
// 138.3 -> 138 rounding margin, so the 138/202 headline is unchanged).
constexpr size_t qklt_kv_value_mean_bytes_per_chunk(uint32_t head_dim) noexcept {
  return static_cast<size_t>(head_dim) * 2u;
}
constexpr double qklt_kv_value_mean_amortized_bytes(uint32_t head_dim,
                                                    uint32_t chunk_tokens) noexcept {
  return chunk_tokens
             ? static_cast<double>(qklt_kv_value_mean_bytes_per_chunk(head_dim)) /
                   static_cast<double>(chunk_tokens)
             : 0.0;
}

// Payload only: 138 B/tok/layer = K32 (32) + WHT-V2 (96) + 2 % outlier (~10.3).
// EXCLUDES the 64 B L2 indexer code (Packet #9 clarification).
constexpr size_t qklt_kv_payload_bytes_per_token(uint32_t layers) noexcept {
  return kBytesPerTokenLayer * static_cast<size_t>(layers);
}
constexpr size_t qklt_kv_payload_total_bytes(uint64_t tokens, uint32_t layers) noexcept {
  return static_cast<size_t>(tokens) * qklt_kv_payload_bytes_per_token(layers);
}

// Payload + 64 B L2 indexer code = 202 B/tok/layer -> 12.625 GiB @ 8M x 8 layers.
constexpr size_t qklt_kv_with_l2_bytes_per_token(uint32_t layers) noexcept {
  return kBytesPerTokenLayerWithL2 * static_cast<size_t>(layers);
}
constexpr size_t qklt_kv_with_l2_total_bytes(uint64_t tokens, uint32_t layers) noexcept {
  return static_cast<size_t>(tokens) * qklt_kv_with_l2_bytes_per_token(layers);
}

// Bytes per token summed over `layers` layers. Default is PAYLOAD ONLY
// (138 B/tok/layer, no L2); pass include_l2=true for the 202 B/tok/layer
// total incl. the 64 B L2 code (report §3.4).
constexpr size_t qklt_kv_bytes_per_token(uint32_t layers, bool include_l2 = false,
                                         bool include_residual_norms = false) noexcept {
  const size_t per_layer = kBytesPerTokenLayer + (include_l2 ? kL2CodeBytes : 0u) +
                           (include_residual_norms ? kResidualNormBytes : 0u);
  return per_layer * static_cast<size_t>(layers);
}

// Total bytes for `tokens` tokens x `layers` layers. Default is payload only;
// with include_l2=true: 8M x 8 x 202 B = 13,555,990,528 B = 12.625 GiB
// (~12.6 GiB, report §3.4).
constexpr size_t qklt_kv_total_bytes(uint64_t tokens, uint32_t layers, bool include_l2 = false,
                                     bool include_residual_norms = false) noexcept {
  return static_cast<size_t>(tokens) *
         qklt_kv_bytes_per_token(layers, include_l2, include_residual_norms);
}

// Exact amortized outlier-table cost at the full 2 % cap: 0.02 x 516 = 10.32 B
// (report §3.4 rounds this to "10,3 B" and budgets 138/202 B).
constexpr double qklt_kv_outlier_amortized_bytes_exact() noexcept {
  return kOutlierMaxFrac * static_cast<double>(kOutlierEntryBytes);
}

// Per-chunk FP16 QKLT basis bytes (must match HybridQkltKvCodec::basis_bytes):
// mu(d*4) + lambda(d*4) + scales(d*4) + bits(d) + E(d*d*2) + D(d*d*2) + 64.
constexpr size_t qklt_kv_basis_bytes_per_chunk(uint32_t head_dim) noexcept {
  const size_t d = head_dim;
  return 4u * d + 4u * d + 4u * d + d + 2u * d * d + 2u * d * d + 64u;
}

constexpr double qklt_kv_bytes_to_gib(size_t bytes) noexcept {
  return static_cast<double>(bytes) / 1073741824.0;
}

namespace detail {

// ---------------------------------------------------------------------------
// Sanitization: NaN -> 0, Inf/huge -> +-1e30 (keeps squares finite in double)
// ---------------------------------------------------------------------------
inline double sanitize_d(double v) noexcept {
  if (std::isnan(v)) return 0.0;
  if (v > 1e30) return 1e30;
  if (v < -1e30) return -1e30;
  return v;
}
inline float sanitize_f(float v) noexcept {
  if (std::isnan(v)) return 0.0f;
  if (v > 1e30f) return 1e30f;
  if (v < -1e30f) return -1e30f;
  return v;
}

// ---------------------------------------------------------------------------
// Splitmix64 (deterministic PRNG for Hadamard signs; tests bring their own)
// ---------------------------------------------------------------------------
struct Splitmix64 {
  uint64_t s;
  explicit Splitmix64(uint64_t seed) : s(seed) {}
  uint64_t next() noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
};

// ---------------------------------------------------------------------------
// IEEE-754 binary16 <-> binary32 conversion (bit-exact, round-to-nearest-even,
// handles subnormals/Inf/NaN; no aliasing UB)
// ---------------------------------------------------------------------------
inline uint16_t f32_to_f16(float f) noexcept {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {  // Inf or NaN
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  int e = static_cast<int>(exp) - 127 + 15;
  if (exp == 0) e = -112;  // float zero/subnormal -> half zero
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);  // too small -> zero
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);  // e in [-10,0] -> [14,24]
    uint32_t half_mant = mant >> shift;
    const uint32_t remainder = mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half_mant & 1u))) ++half_mant;
    // half_mant may round up to 0x400 == smallest normal; bit pattern is valid.
    return static_cast<uint16_t>(sign | half_mant);
  }
  uint32_t m = mant >> 13;
  const uint32_t remainder = mant & 0x1FFFu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (m & 1u))) {
    ++m;
    if (m == 0x400u) {
      m = 0;
      ++e;
      if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | m);
}

// Saturating variant for storage paths (FP16 outlier keys, E/D basis matrices,
// WHT scales): clamps to the FP16 normal range so extreme (sanitized) inputs
// can never produce Inf/NaN in stored codes. NaN -> 0.
inline uint16_t f32_to_f16_sat(double v) noexcept {
  if (std::isnan(v)) v = 0.0;
  if (v > 65504.0) v = 65504.0;
  if (v < -65504.0) v = -65504.0;
  return f32_to_f16(static_cast<float>(v));
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      int e = -14;
      while (mant < 0x400u) { mant <<= 1; --e; }
      mant &= 0x3FFu;
      x = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

// ---------------------------------------------------------------------------
// Symmetric eigendecomposition: Householder tridiagonalization (tred2) +
// implicit QL (tqli), Numerical-Recipes style, 0-based, deterministic.
// On return d[0..n) holds eigenvalues ASCENDING and z[i*n+j] is component i of
// eigenvector j (columns of z orthonormal), A = Z*diag(d)*Z^T. `a` destroyed.
// Returns false on non-convergence or NaN.
// ---------------------------------------------------------------------------
inline bool sym_eigh(std::vector<double>& a, uint32_t n, std::vector<double>& d,
                     std::vector<double>& z) {
  d.assign(n, 0.0);
  z.assign(static_cast<size_t>(n) * n, 0.0);
  if (n == 0) return true;
  std::vector<double> e(n, 0.0);
  // ---- Householder reduction to tridiagonal form ----
  for (uint32_t i = n - 1; i >= 1; --i) {
    const uint32_t l = i - 1;
    double h = 0.0, scale = 0.0;
    if (l >= 1) {
      for (uint32_t k = 0; k <= l; ++k) scale += std::fabs(a[static_cast<size_t>(i) * n + k]);
      if (scale == 0.0) {
        e[i] = a[static_cast<size_t>(i) * n + l];
      } else {
        for (uint32_t k = 0; k <= l; ++k) {
          a[static_cast<size_t>(i) * n + k] /= scale;
          h += a[static_cast<size_t>(i) * n + k] * a[static_cast<size_t>(i) * n + k];
        }
        double f = a[static_cast<size_t>(i) * n + l];
        const double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        a[static_cast<size_t>(i) * n + l] = f - g;
        f = 0.0;
        for (uint32_t j = 0; j <= l; ++j) {
          a[static_cast<size_t>(j) * n + i] = a[static_cast<size_t>(i) * n + j] / h;
          double gg = 0.0;
          for (uint32_t k = 0; k <= j; ++k)
            gg += a[static_cast<size_t>(j) * n + k] * a[static_cast<size_t>(i) * n + k];
          for (uint32_t k = j + 1; k <= l; ++k)
            gg += a[static_cast<size_t>(k) * n + j] * a[static_cast<size_t>(i) * n + k];
          e[j] = gg / h;
          f += e[j] * a[static_cast<size_t>(i) * n + j];
        }
        const double hh = f / (h + h);
        for (uint32_t j = 0; j <= l; ++j) {
          f = a[static_cast<size_t>(i) * n + j];
          const double ej = e[j] - hh * f;
          e[j] = ej;
          for (uint32_t k = 0; k <= j; ++k)
            a[static_cast<size_t>(j) * n + k] -= f * e[k] + ej * a[static_cast<size_t>(i) * n + k];
        }
      }
    } else {
      e[i] = a[static_cast<size_t>(i) * n + l];
    }
    d[i] = h;
    if (i == 1) break;
  }
  d[0] = 0.0;
  e[0] = 0.0;
  // ---- accumulate Householder transformations (a becomes the eigenvector matrix) ----
  for (uint32_t i = 0; i < n; ++i) {
    if (d[i] != 0.0 && i >= 1) {
      for (uint32_t j = 0; j < i; ++j) {
        double g = 0.0;
        for (uint32_t k = 0; k < i; ++k)
          g += a[static_cast<size_t>(i) * n + k] * a[static_cast<size_t>(k) * n + j];
        for (uint32_t k = 0; k < i; ++k)
          a[static_cast<size_t>(k) * n + j] -= g * a[static_cast<size_t>(k) * n + i];
      }
    }
    d[i] = a[static_cast<size_t>(i) * n + i];
    a[static_cast<size_t>(i) * n + i] = 1.0;
    for (uint32_t j = 0; j < i; ++j) {
      a[static_cast<size_t>(j) * n + i] = 0.0;
      a[static_cast<size_t>(i) * n + j] = 0.0;
    }
  }
  // ---- implicit QL on the tridiagonal problem ----
  for (uint32_t i = 1; i < n; ++i) e[i - 1] = e[i];
  e[n - 1] = 0.0;
  for (uint32_t l = 0; l < n; ++l) {
    uint32_t iter = 0;
    for (;;) {
      uint32_t m = l;
      for (; m + 1 < n; ++m) {
        const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
        if (std::fabs(e[m]) + dd == dd) break;
      }
      if (m == l) break;
      if (iter++ >= 100) return false;
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::sqrt(g * g + 1.0);
      g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? std::fabs(r) : -std::fabs(r)));
      double s = 1.0, c = 1.0, p = 0.0;
      for (uint32_t i = m; i > l;) {
        --i;
        double f = s * e[i];
        const double b = c * e[i];
        if (std::fabs(f) >= std::fabs(g)) {
          if (f == 0.0) return false;
          c = g / f;
          r = std::sqrt(c * c + 1.0);
          e[i + 1] = f * r;
          s = 1.0 / r;
          c *= s;
        } else {
          if (g == 0.0) return false;
          s = f / g;
          r = std::sqrt(s * s + 1.0);
          e[i + 1] = g * r;
          c = 1.0 / r;
          s *= c;
        }
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        for (uint32_t k = 0; k < n; ++k) {
          f = a[static_cast<size_t>(k) * n + i + 1];
          a[static_cast<size_t>(k) * n + i + 1] =
              s * a[static_cast<size_t>(k) * n + i] + c * f;
          a[static_cast<size_t>(k) * n + i] =
              c * a[static_cast<size_t>(k) * n + i] - s * f;
        }
      }
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  // ---- sort ascending, permuting eigenvector columns ----
  std::vector<uint32_t> order(n);
  for (uint32_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](uint32_t x, uint32_t y) { return d[x] < d[y]; });
  std::vector<double> d2(n), z2(static_cast<size_t>(n) * n);
  for (uint32_t j = 0; j < n; ++j) {
    d2[j] = d[order[j]];
    for (uint32_t i = 0; i < n; ++i)
      z2[static_cast<size_t>(i) * n + j] = a[static_cast<size_t>(i) * n + order[j]];
  }
  for (uint32_t i = 0; i < n; ++i)
    if (std::isnan(d2[i])) return false;
  d.swap(d2);
  z.swap(z2);
  return true;
}

// C = A * B for n x n row-major double matrices.
inline void matmul(const std::vector<double>& A, const std::vector<double>& B,
                   std::vector<double>& C, uint32_t n) {
  C.assign(static_cast<size_t>(n) * n, 0.0);
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t k = 0; k < n; ++k) {
      const double a = A[static_cast<size_t>(i) * n + k];
      if (a == 0.0) continue;
      const double* brow = &B[static_cast<size_t>(k) * n];
      double* crow = &C[static_cast<size_t>(i) * n];
      for (uint32_t j = 0; j < n; ++j) crow[j] += a * brow[j];
    }
  }
}

// ---------------------------------------------------------------------------
// Randomized Hadamard H' = H * diag(sign) / sqrt(n) (n power of two).
// H' is orthogonal (H' * H'^T = I). Encode: y = H' x ; decode: x = H'^T y.
// Scheme from paket3/src/20_qklt_sketch.py `wht()`; the sign PRNG is splitmix64
// (torch's RNG is not reproducible outside torch — documented deviation, the
// randomized-Hadamard scheme itself is identical).
// ---------------------------------------------------------------------------
inline std::vector<float> make_randomized_hadamard(uint32_t n, uint64_t seed) {
  std::vector<float> out;
  if (n == 0 || (n & (n - 1)) != 0) return out;
  std::vector<double> H(static_cast<size_t>(n) * n, 0.0);
  H[0] = 1.0;
  uint32_t cur = 1;
  while (cur < n) {
    const uint32_t nxt = cur * 2;
    std::vector<double> H2(static_cast<size_t>(nxt) * nxt, 0.0);
    for (uint32_t i = 0; i < cur; ++i) {
      for (uint32_t j = 0; j < cur; ++j) {
        const double v = H[static_cast<size_t>(i) * cur + j];
        H2[static_cast<size_t>(i) * nxt + j] = v;
        H2[static_cast<size_t>(i) * nxt + j + cur] = v;
        H2[static_cast<size_t>(i + cur) * nxt + j] = v;
        H2[static_cast<size_t>(i + cur) * nxt + j + cur] = -v;
      }
    }
    H.swap(H2);
    cur = nxt;
  }
  Splitmix64 rng(seed);
  std::vector<double> sign(n);
  for (uint32_t j = 0; j < n; ++j) sign[j] = (rng.next() & 1ull) ? 1.0 : -1.0;
  const double inv = 1.0 / std::sqrt(static_cast<double>(n));
  out.resize(static_cast<size_t>(n) * n);
  for (uint32_t i = 0; i < n; ++i)
    for (uint32_t j = 0; j < n; ++j)
      out[static_cast<size_t>(i) * n + j] =
          static_cast<float>(H[static_cast<size_t>(i) * n + j] * sign[j] * inv);
  return out;
}

// ---------------------------------------------------------------------------
// Exact Lloyd-Max tables from paket3/src/20_qklt_sketch.py:
//   STEP[b]  (b = 1..12): optimal uniform mid-tread step in units of sigma
//   DIST[b]  (b = 0..13): normalized Lloyd-Max distortion D(b)/D(0), unit Gaussian
// ---------------------------------------------------------------------------
inline constexpr double kLloydMaxStep[13] = {0.0,   1.596,  0.9957, 0.586,  0.3352,
                                             0.1881, 0.1041, 0.0568, 0.0308, 0.0166,
                                             0.0089, 0.0047, 0.0025};
inline constexpr double kLloydMaxDist[14] = {1.0,     0.3634,  0.1188,  0.03744, 0.01154,
                                             0.00349, 0.00104, 0.00031, 0.00009, 2.3e-5,
                                             6.6e-6,  1.8e-6,  5e-7,    1.4e-7};

// Greedy reverse water-filling bit allocation (paket3/src/20_qklt_sketch.py
// `alloc`): repeatedly give one more bit to the dim with the largest marginal
// distortion reduction lambda[i] * (DIST[b] - DIST[b+1]); ties -> lower index.
// Returns per-dim bit counts, sum == min(total_bits, d*max_bits).
inline std::vector<uint8_t> alloc_bits(const std::vector<double>& lambda_desc,
                                       uint32_t total_bits, uint32_t max_bits) {
  const uint32_t d = static_cast<uint32_t>(lambda_desc.size());
  std::vector<uint8_t> b(d, 0);
  if (d == 0 || total_bits == 0) return b;
  max_bits = std::min(max_bits, 12u);
  if (max_bits == 0) return b;
  struct Node {
    double gain;
    uint32_t idx;
  };
  struct Cmp {
    bool operator()(const Node& x, const Node& y) const {
      if (x.gain != y.gain) return x.gain < y.gain;  // max-heap by gain
      return x.idx > y.idx;                          // ties: smaller index first
    }
  };
  std::priority_queue<Node, std::vector<Node>, Cmp> heap;
  for (uint32_t i = 0; i < d; ++i)
    heap.push(Node{lambda_desc[i] * (kLloydMaxDist[0] - kLloydMaxDist[1]), i});
  uint32_t placed = 0;
  while (placed < total_bits && !heap.empty()) {
    const Node nd = heap.top();
    heap.pop();
    const uint32_t i = nd.idx;
    ++b[i];
    ++placed;
    if (b[i] < max_bits)
      heap.push(Node{lambda_desc[i] * (kLloydMaxDist[b[i]] - kLloydMaxDist[b[i] + 1]), i});
  }
  return b;
}

// ---------------------------------------------------------------------------
// Bounds-checked bit packer/unpacker (LSB-first within bytes). Never OOB.
// ---------------------------------------------------------------------------
struct BitWriter {
  uint8_t* out;
  size_t cap_bytes;
  size_t bitpos = 0;
  BitWriter(uint8_t* o, size_t cap) : out(o), cap_bytes(cap) {}
  void put(uint32_t v, uint32_t nbits) noexcept {
    for (uint32_t k = 0; k < nbits; ++k) {
      const size_t bp = bitpos + k;
      if ((bp >> 3) < cap_bytes) {
        if ((v >> k) & 1u) out[bp >> 3] |= static_cast<uint8_t>(1u << (bp & 7u));
      }
    }
    bitpos += nbits;
  }
};
struct BitReader {
  const uint8_t* in;
  size_t cap_bytes;
  size_t bitpos = 0;
  BitReader(const uint8_t* i, size_t cap) : in(i), cap_bytes(cap) {}
  uint32_t get(uint32_t nbits) noexcept {
    uint32_t v = 0;
    for (uint32_t k = 0; k < nbits; ++k) {
      const size_t bp = bitpos + k;
      if ((bp >> 3) < cap_bytes) {
        if ((in[bp >> 3] >> (bp & 7u)) & 1u) v |= (1u << k);
      }
    }
    bitpos += nbits;
    return v;
  }
};

}  // namespace detail

// ---------------------------------------------------------------------------
// QkltBasis: chunk-local generalized KLT basis (shared by codec and sketch).
//   z     = (k - mu) * E      (encode)
//   k_hat = mu + z_hat * D    (decode)
// with E = A*U, D = U^T*A^{-1}, A = (metric + rho*tr(metric)/d*I)^{1/2} and
// (l, U) = eigh(A * Sk * A) sorted descending — paket3/src/20_qklt_sketch.py
// `basis()` / 25_kv_k2v2.py `klt()`. E/D stored as FP16 (deployment format,
// report §3.1 basis accounting), mu/lambda/scales as FP32.
// ---------------------------------------------------------------------------
struct QkltBasis {
  uint32_t dim = 0;
  std::vector<float> mu;      // dim
  std::vector<float> lambda;  // dim, descending, >= max(lambda)*1e-12 (relative floor)
  std::vector<float> scales;  // dim, sqrt(lambda[j]) * STEP[bits[j]] (0 if bits==0)
  std::vector<uint8_t> bits;  // dim
  std::vector<uint16_t> e_fp16;  // dim*dim row-major
  std::vector<uint16_t> d_fp16;  // dim*dim row-major

  size_t matrix_bytes() const {
    return mu.size() * 4 + lambda.size() * 4 + scales.size() * 4 + bits.size() +
           e_fp16.size() * 2 + d_fp16.size() * 2;
  }
};

namespace detail {

// FP32 scratch decoded from the FP16 basis storage (single shared buffer per
// codec/sketch instance; rebuilt when the source basis changes).
struct BasisScratch {
  std::vector<float> e, d, z, zh, kh, xc;
  const QkltBasis* src = nullptr;
};

inline void ensure_scratch(const QkltBasis& B, BasisScratch& S) {
  if (S.src == &B && S.e.size() == static_cast<size_t>(B.dim) * B.dim) return;
  const size_t dd = static_cast<size_t>(B.dim) * B.dim;
  S.e.resize(dd);
  S.d.resize(dd);
  for (size_t i = 0; i < dd; ++i) {
    S.e[i] = f16_to_f32(B.e_fp16[i]);
    S.d[i] = f16_to_f32(B.d_fp16[i]);
  }
  S.z.resize(B.dim);
  S.zh.resize(B.dim);
  S.kh.resize(B.dim);
  S.xc.resize(B.dim);
  S.src = &B;
}

// Fit a chunk-local generalized KLT basis. `keys` = n x dim row-major (nullptr
// allowed when n == 0). `metric` = dim x dim row-major double PSD query/output
// metric, or nullptr to use the key covariance. Ridge rho regularizes the
// metric (rank invariance when cov rank < dim).
inline bool fit_basis(QkltBasis& B, const float* keys, size_t n, uint32_t dim,
                      const double* metric, float ridge_rho, uint32_t total_bits,
                      uint32_t max_bits) {
  if (dim == 0 || (n > 0 && !keys)) return false;
  const size_t dd = static_cast<size_t>(dim) * dim;
  // sanitized double copy of keys
  std::vector<double> X(static_cast<size_t>(n) * dim);
  for (size_t i = 0; i < X.size(); ++i) X[i] = sanitize_d(keys[i]);
  // mu
  std::vector<double> mu(dim, 0.0);
  if (n > 0) {
    for (size_t i = 0; i < n; ++i)
      for (uint32_t j = 0; j < dim; ++j) mu[j] += X[i * dim + j];
    for (uint32_t j = 0; j < dim; ++j) mu[j] /= static_cast<double>(n);
  }
  // Sk = Xc^T Xc / n (symmetric)
  std::vector<double> Sk(dd, 0.0);
  if (n > 0) {
    for (size_t i = 0; i < n; ++i) {
      const double* x = &X[i * dim];
      for (uint32_t a = 0; a < dim; ++a) {
        const double xa = x[a] - mu[a];
        if (xa == 0.0) continue;
        for (uint32_t b = 0; b <= a; ++b)
          Sk[static_cast<size_t>(a) * dim + b] += xa * (x[b] - mu[b]);
      }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (uint32_t a = 0; a < dim; ++a)
      for (uint32_t b = 0; b <= a; ++b) {
        Sk[static_cast<size_t>(a) * dim + b] *= inv_n;
        Sk[static_cast<size_t>(b) * dim + a] = Sk[static_cast<size_t>(a) * dim + b];
      }
  }
  // metric Sq
  std::vector<double> Sq(dd, 0.0);
  if (metric) {
    std::memcpy(Sq.data(), metric, dd * sizeof(double));
  } else {
    Sq = Sk;
  }
  double tr = 0.0;
  for (uint32_t i = 0; i < dim; ++i) tr += Sq[static_cast<size_t>(i) * dim + i];
  if (!(tr > 0.0) || std::isnan(tr)) {  // degenerate metric -> identity
    std::fill(Sq.begin(), Sq.end(), 0.0);
    for (uint32_t i = 0; i < dim; ++i) Sq[static_cast<size_t>(i) * dim + i] = 1.0;
    tr = static_cast<double>(dim);
  }
  const double rho = sanitize_d(ridge_rho);
  const double ridge = (rho > 0.0 ? rho : 0.0) * tr / static_cast<double>(dim);
  for (uint32_t i = 0; i < dim; ++i) Sq[static_cast<size_t>(i) * dim + i] += ridge;
  // eigh(Sq) -> Q, ev (ascending)
  std::vector<double> SqCopy = Sq, ev, Q;
  if (!sym_eigh(SqCopy, dim, ev, Q)) return false;
  // Audit2 P2-4: RELATIVE eigenvalue floor (was absolute 1e-12). M = A*Sk*A has
  // eigenvalues ~ sigma^4 in the key scale sigma, so an absolute 1e-12 clamp
  // flattened the spectrum for small-scale keys (124/128 dims clamped at
  // sigma=1e-3, d=128), degrading the greedy bit allocation. A relative floor
  // (max_ev * 1e-12) is scale-invariant: L2-normalised keys (ev ~ 1/d) and
  // tiny keys (ev ~ 1e-12) get identical relative spectra and identical bit
  // allocations. The certificate is unaffected: residual norms/tau are
  // measured from the actual encode/decode, whatever the basis.
  double ev_max = 0.0;
  for (uint32_t j = 0; j < dim; ++j) ev_max = std::max(ev_max, ev[j]);
  const double ev_floor = (ev_max > 0.0) ? ev_max * 1e-12 : 1e-300;
  // A = Q diag(sqrt(ev)) Q^T ; Ai = Q diag(1/sqrt(ev)) Q^T (ev clamped >= ev_floor)
  std::vector<double> A(dd, 0.0), Ai(dd, 0.0);
  for (uint32_t j = 0; j < dim; ++j) {
    const double e = std::max(ev[j], ev_floor);
    const double sq = std::sqrt(e);
    const double isq = 1.0 / sq;
    for (uint32_t i = 0; i < dim; ++i) {
      const double qij = Q[static_cast<size_t>(i) * dim + j];
      if (qij == 0.0) continue;
      for (uint32_t k = 0; k < dim; ++k) {
        const double qkj = Q[static_cast<size_t>(k) * dim + j];
        A[static_cast<size_t>(i) * dim + k] += qij * sq * qkj;
        Ai[static_cast<size_t>(i) * dim + k] += qij * isq * qkj;
      }
    }
  }
  // M = A * Sk * A (symmetrized)
  std::vector<double> AS, M;
  matmul(A, Sk, AS, dim);
  matmul(AS, A, M, dim);
  for (uint32_t i = 0; i < dim; ++i)
    for (uint32_t j = i + 1; j < dim; ++j) {
      const double v =
          0.5 * (M[static_cast<size_t>(i) * dim + j] + M[static_cast<size_t>(j) * dim + i]);
      M[static_cast<size_t>(i) * dim + j] = v;
      M[static_cast<size_t>(j) * dim + i] = v;
    }
  // eigh(M) -> l ascending, U columns
  std::vector<double> l, U;
  if (!sym_eigh(M, dim, l, U)) return false;
  // descending order (relative floor: scale-invariant, see Audit2 P2-4 above)
  double l_max = 0.0;
  for (uint32_t j = 0; j < dim; ++j) l_max = std::max(l_max, l[j]);
  const double l_floor = (l_max > 0.0) ? l_max * 1e-12 : 1e-300;
  std::vector<double> ldesc(dim);
  std::vector<double> Udesc(dd);
  for (uint32_t j = 0; j < dim; ++j) {
    const uint32_t src = dim - 1 - j;
    ldesc[j] = std::max(l[src], l_floor);
    for (uint32_t i = 0; i < dim; ++i)
      Udesc[static_cast<size_t>(i) * dim + j] = U[static_cast<size_t>(i) * dim + src];
  }
  // E = A * Udesc ; D = Udesc^T * Ai
  std::vector<double> E, D;
  matmul(A, Udesc, E, dim);
  {
    std::vector<double> Ut(dd);
    for (uint32_t i = 0; i < dim; ++i)
      for (uint32_t j = 0; j < dim; ++j)
        Ut[static_cast<size_t>(i) * dim + j] = Udesc[static_cast<size_t>(j) * dim + i];
    matmul(Ut, Ai, D, dim);
  }
  // store
  B.dim = dim;
  B.mu.resize(dim);
  B.lambda.resize(dim);
  for (uint32_t j = 0; j < dim; ++j) {
    B.mu[j] = static_cast<float>(mu[j]);
    B.lambda[j] = static_cast<float>(std::min(ldesc[j], 1e30));  // FP32-safe
  }
  B.bits = alloc_bits(ldesc, total_bits, max_bits);
  B.scales.assign(dim, 0.0f);
  for (uint32_t j = 0; j < dim; ++j) {
    const uint32_t b = B.bits[j];
    if (b == 0) continue;
    B.scales[j] = std::sqrt(B.lambda[j]) * static_cast<float>(kLloydMaxStep[b]);
  }
  B.e_fp16.resize(dd);
  B.d_fp16.resize(dd);
  for (size_t i = 0; i < dd; ++i) {
    B.e_fp16[i] = f32_to_f16_sat(E[i]);  // saturating: extreme inputs stay finite
    B.d_fp16[i] = f32_to_f16_sat(D[i]);
  }
  return true;
}

// Encode one token: z = (k-mu)*E, Lloyd-Max scalar quantize per dim with the
// chunk bit allocation, pack codes (LSB-first) into `codes` (stride bytes,
// zero-filled by caller), and output k_hat = mu + z_hat*D into `khat`.
inline void encode_token_qklt(const QkltBasis& B, BasisScratch& S,
                              const float* key, uint8_t* codes, size_t stride,
                              float* khat) {
  const uint32_t d = B.dim;
  for (uint32_t m = 0; m < d; ++m) S.xc[m] = sanitize_f(key[m]) - B.mu[m];
  for (uint32_t j = 0; j < d; ++j) {
    double acc = 0.0;
    for (uint32_t m = 0; m < d; ++m) acc += static_cast<double>(S.xc[m]) * S.e[static_cast<size_t>(m) * d + j];
    S.z[j] = static_cast<float>(sanitize_d(acc));
  }
  BitWriter bw(codes, stride);
  for (uint32_t j = 0; j < d; ++j) {
    const uint32_t b = B.bits[j];
    if (b == 0) {
      S.zh[j] = 0.0f;
      continue;
    }
    const double s = B.scales[j];
    if (!(s > 0.0) || !std::isfinite(s)) {  // defensive (corrupt basis): no code
      S.zh[j] = 0.0f;
      continue;
    }
    double t = std::floor(static_cast<double>(S.z[j]) / s);
    const double lo = -static_cast<double>(1u << (b - 1));
    const double hi = static_cast<double>((1u << (b - 1)) - 1u);
    if (t < lo) t = lo;
    if (t > hi) t = hi;
    if (std::isnan(t)) t = 0.0;
    const uint32_t code = static_cast<uint32_t>(static_cast<int64_t>(t) + (1u << (b - 1)));
    bw.put(code, b);
    S.zh[j] = static_cast<float>((t + 0.5) * s);
  }
  for (uint32_t m = 0; m < d; ++m) {
    double acc = B.mu[m];
    for (uint32_t j = 0; j < d; ++j)
      acc += static_cast<double>(S.zh[j]) * S.d[static_cast<size_t>(j) * d + m];
    khat[m] = static_cast<float>(sanitize_d(acc));
  }
}

// Decode one token from packed codes into `khat` (mu + z_hat*D).
inline void decode_token_qklt(const QkltBasis& B, BasisScratch& S,
                              const uint8_t* codes, size_t stride, float* khat) {
  const uint32_t d = B.dim;
  BitReader br(codes, stride);
  for (uint32_t j = 0; j < d; ++j) {
    const uint32_t b = B.bits[j];
    if (b == 0) {
      S.zh[j] = 0.0f;
      continue;
    }
    const uint32_t code = br.get(b);
    const double t = static_cast<double>(static_cast<int32_t>(code) - (1 << (b - 1)));
    S.zh[j] = static_cast<float>((t + 0.5) * static_cast<double>(B.scales[j]));
  }
  for (uint32_t m = 0; m < d; ++m) {
    double acc = B.mu[m];
    for (uint32_t j = 0; j < d; ++j)
      acc += static_cast<double>(S.zh[j]) * S.d[static_cast<size_t>(j) * d + m];
    khat[m] = static_cast<float>(sanitize_d(acc));
  }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// WhtCodec: randomized-Hadamard group scalar quantization (WHT-V2 scheme from
// paket3/src/25_kv_k2v2.py `grp`). dim = 2*half (half = Hadamard size, power of
// two); the transformed vector is split into `groups` consecutive groups of
// group_dim = dim/groups dims. Per group: group_dim*bits code bits + FP16 scale
// (+ FP16 zero-point if zero_point). V2 = dim 256, 8 groups, 2 bits, zp -> 96 B.
// ---------------------------------------------------------------------------
class WhtCodec {
 public:
  WhtCodec() = default;
  WhtCodec(uint32_t dim, uint32_t groups, uint32_t bits, bool zero_point, uint64_t seed) {
    init(dim, groups, bits, zero_point, seed);
  }

  bool init(uint32_t dim, uint32_t groups, uint32_t bits, bool zero_point, uint64_t seed) {
    valid_ = false;
    if (dim == 0 || (dim & 1u) != 0 || groups == 0 || dim % groups != 0 || bits == 0 || bits > 8)
      return false;
    const uint32_t half = dim / 2;
    if ((half & (half - 1)) != 0) return false;
    const uint32_t group_dim = dim / groups;
    if ((group_dim * bits) % 8 != 0) return false;
    dim_ = dim;
    half_ = half;
    groups_ = groups;
    group_dim_ = group_dim;
    bits_ = bits;
    zp_ = zero_point;
    code_bytes_ = static_cast<size_t>(group_dim) * bits / 8;
    group_bytes_ = code_bytes_ + (zp_ ? 4u : 2u);
    stride_ = static_cast<size_t>(groups) * group_bytes_;
    h_ = detail::make_randomized_hadamard(half, seed);
    if (h_.size() != static_cast<size_t>(half) * half) return false;
    y_.resize(dim);
    t_.resize(half);
    z_.resize(dim);
    valid_ = true;
    return true;
  }

  bool valid() const { return valid_; }
  uint32_t dim() const { return dim_; }
  uint32_t groups() const { return groups_; }
  uint32_t bits() const { return bits_; }
  bool zero_point() const { return zp_; }
  size_t code_bytes_per_token() const { return stride_; }
  size_t group_bytes() const { return group_bytes_; }
  const std::vector<float>& hadamard() const { return h_; }

  // x: dim floats (sanitized internally); out: stride_ bytes.
  void encode(const float* x, uint8_t* out) const {
    const uint32_t d = dim_, hf = half_;
    for (uint32_t i = 0; i < d; ++i) y_[i] = detail::sanitize_f(x[i]);
    // per half: y = H' * x  (y[j] = sum_i H'[j][i] * x[i])
    for (uint32_t half = 0; half < 2; ++half) {
      const float* xh = &y_[half * hf];
      for (uint32_t j = 0; j < hf; ++j) {
        double acc = 0.0;
        const float* hrow = &h_[static_cast<size_t>(j) * hf];
        for (uint32_t i = 0; i < hf; ++i) acc += static_cast<double>(hrow[i]) * xh[i];
        t_[j] = static_cast<float>(acc);
      }
      for (uint32_t j = 0; j < hf; ++j) y_[half * hf + j] = t_[j];
    }
    for (uint32_t g = 0; g < groups_; ++g) {
      const float* grp = &y_[static_cast<size_t>(g) * group_dim_];
      float lo = grp[0], hi = grp[0];
      for (uint32_t j = 1; j < group_dim_; ++j) {
        if (grp[j] < lo) lo = grp[j];
        if (grp[j] > hi) hi = grp[j];
      }
      uint8_t* gout = out + static_cast<size_t>(g) * group_bytes_;
      std::memset(gout, 0, code_bytes_);
      detail::BitWriter bw(gout, code_bytes_);
      if (zp_) {
        const double n = static_cast<double>((1u << bits_) - 1u);
        double s = (static_cast<double>(hi) - static_cast<double>(lo)) / n;
        if (!(s > 0.0)) s = 0.0;
        for (uint32_t j = 0; j < group_dim_; ++j) {
          uint32_t q = 0;
          if (s > 0.0) {
            double t = std::floor((static_cast<double>(grp[j]) - lo) / s + 0.5);
            if (t < 0.0) t = 0.0;
            if (t > n) t = n;
            if (std::isnan(t)) t = 0.0;
            q = static_cast<uint32_t>(t);
          }
          bw.put(q, bits_);
        }
        put_fp16(gout + code_bytes_, static_cast<float>(s));
        put_fp16(gout + code_bytes_ + 2, lo);
      } else {
        const double denom = static_cast<double>(1u << (bits_ - 1)) - 0.5;
        double s = static_cast<double>(std::max(-lo, hi)) / denom;
        if (!(s > 0.0)) s = 0.0;
        const int64_t lo_t = -(static_cast<int64_t>(1) << (bits_ - 1));
        const int64_t hi_t = (static_cast<int64_t>(1) << (bits_ - 1)) - 1;
        for (uint32_t j = 0; j < group_dim_; ++j) {
          int64_t t = 0;
          if (s > 0.0) {
            double tf = std::floor(static_cast<double>(grp[j]) / s);  // round(y/s-0.5)==floor(y/s)
            if (tf < static_cast<double>(lo_t)) tf = static_cast<double>(lo_t);
            if (tf > static_cast<double>(hi_t)) tf = static_cast<double>(hi_t);
            if (std::isnan(tf)) tf = 0.0;
            t = static_cast<int64_t>(tf);
          }
          bw.put(static_cast<uint32_t>(t + (static_cast<int64_t>(1) << (bits_ - 1))), bits_);
        }
        put_fp16(gout + code_bytes_, static_cast<float>(s));
      }
    }
  }

  // in: stride_ bytes; out: dim floats.
  void decode(const uint8_t* in, float* out) const {
    const uint32_t hf = half_;
    for (uint32_t g = 0; g < groups_; ++g) {
      const uint8_t* gin = in + static_cast<size_t>(g) * group_bytes_;
      detail::BitReader br(gin, code_bytes_);
      float* z = &z_[static_cast<size_t>(g) * group_dim_];
      if (zp_) {
        const float s = detail::sanitize_f(detail::f16_to_f32(rd_fp16(gin + code_bytes_)));
        const float lo = detail::sanitize_f(detail::f16_to_f32(rd_fp16(gin + code_bytes_ + 2)));
        for (uint32_t j = 0; j < group_dim_; ++j) {
          const uint32_t q = br.get(bits_);
          z[j] = static_cast<float>(static_cast<double>(q) * s + lo);
        }
      } else {
        const float s = detail::sanitize_f(detail::f16_to_f32(rd_fp16(gin + code_bytes_)));
        for (uint32_t j = 0; j < group_dim_; ++j) {
          const uint32_t code = br.get(bits_);
          const double t = static_cast<double>(static_cast<int32_t>(code) - (1 << (bits_ - 1)));
          z[j] = static_cast<float>((t + 0.5) * static_cast<double>(s));
        }
      }
    }
    // per half: x = H'^T * z  (x[i] = sum_j H'[j][i] * z[j])
    for (uint32_t half = 0; half < 2; ++half) {
      const float* zh = &z_[half * hf];
      for (uint32_t i = 0; i < hf; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < hf; ++j)
          acc += static_cast<double>(h_[static_cast<size_t>(j) * hf + i]) * zh[j];
        out[half * hf + i] = static_cast<float>(detail::sanitize_d(acc));
      }
    }
  }

 private:
  static void put_fp16(uint8_t* p, float v) {
    const uint16_t h = detail::f32_to_f16_sat(static_cast<double>(v));  // saturating
    std::memcpy(p, &h, 2);
  }
  static uint16_t rd_fp16(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return h;
  }

  uint32_t dim_ = 0, half_ = 0, groups_ = 0, group_dim_ = 0, bits_ = 0;
  bool zp_ = false, valid_ = false;
  size_t code_bytes_ = 0, group_bytes_ = 0, stride_ = 0;
  std::vector<float> h_;  // half_ x half_ row-major
  mutable std::vector<float> y_, t_, z_;
};

// ---------------------------------------------------------------------------
// QkltKVConfig
// ---------------------------------------------------------------------------
struct QkltKVConfig {
  uint32_t head_dim = kHeadDim;               // 256
  uint32_t chunk_tokens = kDefaultChunkTokens;  // 256K
  uint32_t key_code_bytes = kKeyCodeBytes;    // 32 (K32); 64 for the L2 code
  uint32_t max_bits_per_dim = 8;              // 8 (K32); 12 for L2
  float ridge_rho = 0.02f;                    // metric ridge (rank invariance)
  float residual_tau = 0.0f;                  // >0: ||r||^2 threshold (overflow
                                              //   counter counted+applicable);
                                              // <=0: auto top-frac (counter N/A,
                                              //   Audit2b A1)
  float max_outlier_frac = 0.02f;             // 2 % cap
  bool store_residual_norms = true;           // Packet #7 guard (+1 B/tok)
  uint32_t value_bits = 2;                    // WHT-V2
  uint32_t value_groups = 8;
  bool value_zero_point = true;
  uint64_t wht_seed = 5;
  bool center_values = true;                  // Packet #9: per-chunk FP16 V mean
                                              // (512 B/chunk @ d=256, +0.002 B/tok)

  bool valid() const noexcept {
    if (head_dim == 0 || (head_dim & 1u) != 0) return false;
    const uint32_t half = head_dim / 2;
    if ((half & (half - 1)) != 0) return false;
    if (chunk_tokens == 0) return false;
    if (key_code_bytes == 0 || key_code_bytes > 4096) return false;
    if (max_bits_per_dim == 0 || max_bits_per_dim > 12) return false;
    if (8ull * key_code_bytes > 8ull * head_dim * max_bits_per_dim) return false;
    if (!(ridge_rho >= 0.0f) || std::isnan(ridge_rho)) return false;
    if (std::isnan(residual_tau)) return false;
    if (!(max_outlier_frac >= 0.0f && max_outlier_frac <= 1.0f) || std::isnan(max_outlier_frac))
      return false;
    if (value_bits == 0 || value_bits > 8) return false;
    if (value_groups == 0 || head_dim % value_groups != 0) return false;
    const uint32_t group_dim = head_dim / value_groups;
    if ((group_dim * value_bits) % 8 != 0) return false;
    return true;
  }

  size_t value_code_bytes() const noexcept {
    if (value_groups == 0) return 0;
    const uint32_t group_dim = head_dim / value_groups;
    return static_cast<size_t>(value_groups) *
           (static_cast<size_t>(group_dim) * value_bits / 8 + (value_zero_point ? 4u : 2u));
  }
};

// ---------------------------------------------------------------------------
// Audit2 P2-8: EXACT per-token/layer byte accounting (allocation source of
// truth alongside HybridQkltKvCodec::projected_size_bytes). The nominal
// 138/202 B constants are the Packet-#9 design target; the real footprint
// additionally includes the per-token residual norm (1 B), the exact outlier
// amortization (10.32 B, not the nominal 10), the Packet-#9 FP16 V chunk-mean
// (head_dim*2 B per chunk) and the per-chunk FP16 QKLT basis.
//
// Formula (per token per layer, default d=256, chunk=256K, norms on, L2 on):
//   K codes          32 B
//   V codes (WHT-V2) 96 B
//   residual norm     1 B
//   outlier table    0.02 * 516 = 10.32 B    (amortized at the full cap)
//   V chunk-mean     512 / 262144 = 0.00195 B (amortized)
//   QKLT basis       265536 / 262144 = 1.0129 B (amortized)
//   L2 code          64 B
//   ------------------------------------------------
//   total           ~204.34 B/tok/layer  ->  8M x 8 = ~12.77 GiB
// ---------------------------------------------------------------------------

// Exact amortized bytes per token per layer for the given config. Per-chunk
// costs (basis, V mean) are amortized over chunk_tokens; the outlier table is
// charged at the full max_outlier_frac cap.
constexpr double qklt_kv_exact_bytes_per_token_layer(const QkltKVConfig& cfg,
                                                     bool include_l2) noexcept {
  if (cfg.chunk_tokens == 0 || cfg.head_dim == 0) return 0.0;
  const double d = static_cast<double>(cfg.head_dim);
  const double ct = static_cast<double>(cfg.chunk_tokens);
  double per_tok = static_cast<double>(cfg.key_code_bytes) +
                   static_cast<double>(cfg.value_code_bytes());
  if (cfg.store_residual_norms) per_tok += static_cast<double>(kResidualNormBytes);
  if (include_l2) per_tok += static_cast<double>(kL2CodeBytes);
  // outlier table at the full cap: frac * (u32 idx + d*fp16 key)
  per_tok += static_cast<double>(cfg.max_outlier_frac) * (4.0 + 2.0 * d);
  // per-chunk costs amortized over the chunk
  per_tok += static_cast<double>(qklt_kv_basis_bytes_per_chunk(cfg.head_dim)) / ct;
  if (cfg.center_values) per_tok += d * 2.0 / ct;
  return per_tok;
}

// Exact total bytes for `tokens` x `layers` (per-chunk fixed costs are
// amortized into the per-token rate, so this is exact when `tokens` is a
// multiple of chunk_tokens). For the allocation source of truth use
// HybridQkltKvCodec::projected_size_bytes.
constexpr double qklt_kv_exact_total_bytes(uint64_t tokens, uint32_t layers,
                                           const QkltKVConfig& cfg,
                                           bool include_l2) noexcept {
  return static_cast<double>(tokens) * static_cast<double>(layers) *
         qklt_kv_exact_bytes_per_token_layer(cfg, include_l2);
}

// ---------------------------------------------------------------------------
// HybridQkltKvCodec: chunk-local QKLT-K32 for K + WHT-V2 for V + unweighted
// residual outlier store (2 % cap, 4-bit saturating overflow counter — counted
// only in explicit-tau mode, see overflow_counter_applicable(), Audit2b A1) +
// per-token residual norms (Packet #7 Cauchy-Schwarz guard).
// ---------------------------------------------------------------------------
class HybridQkltKvCodec {
 public:
  explicit HybridQkltKvCodec(QkltKVConfig cfg = QkltKVConfig()) : cfg_(cfg) {
    valid_ = cfg_.valid();
    if (valid_)
      valid_ = wht_.init(cfg_.head_dim, cfg_.value_groups, cfg_.value_bits,
                         cfg_.value_zero_point, cfg_.wht_seed);
  }

  bool valid() const { return valid_; }
  const QkltKVConfig& config() const { return cfg_; }
  const WhtCodec& wht() const { return wht_; }
  size_t key_code_stride() const { return cfg_.key_code_bytes; }
  size_t value_code_stride() const { return wht_.code_bytes_per_token(); }
  uint32_t head_dim() const { return cfg_.head_dim; }

  // Fit the chunk-local QKLT basis for K. `queries`/`qweights` (nq x dim) build
  // the DSA query metric Sq = sum_i w_i^2 q_i q_i^T / nq; if null the key
  // covariance is used. n == 0 yields a degenerate (identity-metric) basis.
  bool fit_chunk_basis(uint32_t chunk_idx, const float* keys, size_t n,
                       const float* queries = nullptr, const float* qweights = nullptr,
                       size_t nq = 0) {
    if (!valid_ || (n > 0 && !keys) || n > cfg_.chunk_tokens) return false;
    if (chunk_idx >= kMaxChunks) return false;  // Audit2 P2-5
    const uint32_t d = cfg_.head_dim;
    std::vector<double> metric;
    const double* mp = nullptr;
    if (queries && nq > 0) {
      metric.assign(static_cast<size_t>(d) * d, 0.0);
      for (size_t i = 0; i < nq; ++i) {
        double w = qweights ? detail::sanitize_d(qweights[i]) : 1.0;
        w *= w;
        for (uint32_t a = 0; a < d; ++a) {
          const double qa = detail::sanitize_d(queries[i * d + a]);
          if (qa == 0.0) continue;
          for (uint32_t b = 0; b <= a; ++b)
            metric[static_cast<size_t>(a) * d + b] +=
                w * qa * detail::sanitize_d(queries[i * d + b]);
        }
      }
      const double inv = 1.0 / static_cast<double>(nq);
      for (uint32_t a = 0; a < d; ++a)
        for (uint32_t b = 0; b <= a; ++b) {
          metric[static_cast<size_t>(a) * d + b] *= inv;
          metric[static_cast<size_t>(b) * d + a] = metric[static_cast<size_t>(a) * d + b];
        }
      mp = metric.data();
    }
    KeyChunk* chp = ensure_chunk(chunk_idx);
    if (!chp) return false;
    KeyChunk& ch = *chp;
    if (!detail::fit_basis(ch.basis, keys, n, d, mp, cfg_.ridge_rho,
                           8u * cfg_.key_code_bytes, cfg_.max_bits_per_dim))
      return false;
    ch.fitted = true;
    ch.n = 0;
    ch.codes.clear();
    ch.norms.clear();
    ch.outlier_idx.clear();
    ch.outlier_keys.clear();
    ch.tau = 0.0;
    ch.norm_log_scale = 0.0;
    ch.overflow_counter = 0;
    scratch_.src = nullptr;
    return true;
  }

  // Encode K of one chunk (requires a fitted basis). Fills key_code_bytes B/tok
  // codes, the outlier table (||r||^2 > tau, capped at max_outlier_frac,
  // unweighted) and the per-token residual norms. Returns false on bad input.
  bool encode_keys(uint32_t chunk_idx, const float* keys, size_t n) {
    if (!valid_ || (n > 0 && !keys) || n > cfg_.chunk_tokens) return false;
    KeyChunk* chp = find_chunk(chunk_idx);
    if (!chp || !chp->fitted) return false;
    KeyChunk& ch = *chp;
    const uint32_t d = cfg_.head_dim;
    const size_t stride = cfg_.key_code_bytes;
    detail::ensure_scratch(ch.basis, scratch_);
    ch.n = static_cast<uint32_t>(n);
    ch.codes.assign(n * stride, 0);
    if (cfg_.store_residual_norms) ch.norms.assign(n, 0);
    else ch.norms.clear();
    ch.outlier_idx.clear();
    ch.outlier_keys.clear();
    ch.tau = 0.0;
    ch.norm_log_scale = 0.0;
    ch.overflow_counter = 0;  // Audit2 P2-7: reset on every re-encode (was: only on fit)
    if (n == 0) return true;

    std::vector<double> err(n, 0.0);
    std::vector<double> norm(n, 0.0);
    std::vector<float> khat(d);
    for (size_t i = 0; i < n; ++i) {
      const float* k = keys + i * d;
      detail::encode_token_qklt(ch.basis, scratch_, k, &ch.codes[i * stride], stride,
                                khat.data());
      double e = 0.0;
      for (uint32_t j = 0; j < d; ++j) {
        const double r = detail::sanitize_d(k[j]) - khat[j];
        e += r * r;
      }
      err[i] = e;
      norm[i] = std::sqrt(e);
    }
    // ---- unweighted residual outlier store (selection by ||r||^2 only) ----
    const size_t cap = static_cast<size_t>(std::floor(
        static_cast<double>(cfg_.max_outlier_frac) * static_cast<double>(n)));
    std::vector<uint32_t> cand;
    cand.reserve(n);
    if (cfg_.residual_tau > 0.0f) {
      const double tau = cfg_.residual_tau;
      for (size_t i = 0; i < n; ++i)
        if (err[i] > tau) cand.push_back(static_cast<uint32_t>(i));
    } else {
      for (size_t i = 0; i < n; ++i) cand.push_back(static_cast<uint32_t>(i));
    }
    std::vector<uint32_t> stored;
    if (cand.size() > cap) {
      std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
        if (err[a] != err[b]) return err[a] > err[b];
        return a < b;
      });
      stored.assign(cand.begin(), cand.begin() + cap);
      // 4-bit saturating overflow counter: dropped candidates (flood proof).
      // Audit2b A1: count ONLY in explicit-tau mode (residual_tau > 0), where
      // "dropped" means above-threshold outliers the cap could not store — a
      // real flood signal. In auto top-frac mode (residual_tau <= 0, the
      // default) cand is ALL n tokens, so dropped = n - cap whenever the cap
      // binds: Audit2 P2-7's auto-mode counting made the counter sit
      // saturated at 15 for any normal-sized chunk, saying nothing (the
      // pre-P2-7 permanently-0 behavior was equally uninformative). Auto mode
      // therefore leaves the counter at 0 and reports it as not applicable
      // via overflow_counter_applicable().
      if (cfg_.residual_tau > 0.0f) {
        const uint64_t dropped = static_cast<uint64_t>(cand.size() - cap);
        ch.overflow_counter = static_cast<uint8_t>(std::min<uint64_t>(
            15ull, static_cast<uint64_t>(ch.overflow_counter) + dropped));
      }
    } else {
      stored = cand;
    }
    std::sort(stored.begin(), stored.end());
    ch.outlier_idx = stored;
    ch.outlier_keys.resize(stored.size() * d);
    std::vector<char> is_out(n, 0);
    for (size_t s = 0; s < stored.size(); ++s) {
      const uint32_t i = stored[s];
      is_out[i] = 1;
      for (uint32_t j = 0; j < d; ++j)
        ch.outlier_keys[s * d + j] =
            detail::f32_to_f16_sat(detail::sanitize_d(keys[i * d + j]));
      // residual of the FP16-rounded exact key (decode returns fp16(k))
      double e = 0.0;
      for (uint32_t j = 0; j < d; ++j) {
        const double r = detail::sanitize_d(keys[i * d + j]) -
                         detail::f16_to_f32(ch.outlier_keys[s * d + j]);
        e += r * r;
      }
      norm[i] = std::sqrt(e);
    }
    // tau = max ||r||^2 OUTSIDE the table (exact at encode; certified radius^2)
    double tau = 0.0;
    for (size_t i = 0; i < n; ++i)
      if (!is_out[i] && err[i] > tau) tau = err[i];
    ch.tau = tau;
    // ---- per-token residual norms: uint8 log-quantized with CEIL (safe) ----
    if (cfg_.store_residual_norms) {
      double max_norm = 0.0;
      for (size_t i = 0; i < n; ++i)
        if (norm[i] > max_norm) max_norm = norm[i];
      if (max_norm > 0.0) {
        ch.norm_log_scale = std::log1p(max_norm);
        const double L = ch.norm_log_scale;
        for (size_t i = 0; i < n; ++i) {
          double q = std::ceil(255.0 * std::log1p(norm[i]) / L);
          if (q < 0.0) q = 0.0;
          if (q > 255.0) q = 255.0;
          if (std::isnan(q)) q = 0.0;
          ch.norms[i] = static_cast<uint8_t>(q);
        }
      } else {
        ch.norm_log_scale = 0.0;
        std::fill(ch.norms.begin(), ch.norms.end(), 0);
      }
    }
    return true;
  }

  // Encode V of one chunk with WHT-V2 (no basis fit needed; never QKLT for V).
  // Packet #9: with center_values (default) the per-chunk mean mu is accumulated
  // in double, rounded onto the stored FP16 grid (head_dim*2 B = 512 B @ d=256
  // per 256K chunk, +0.002 B/tok) and subtracted BEFORE the WHT, so the codes
  // describe V_c = V - mu and decode adds the same mu back. Centering roughly
  // halves the WHT-V2 error on common-mode-heavy V (report: 11.7 % -> 4.6 %).
  bool encode_values(uint32_t chunk_idx, const float* values, size_t n) {
    if (!valid_ || (n > 0 && !values) || n > cfg_.chunk_tokens) return false;
    if (chunk_idx >= kMaxChunks) return false;  // Audit2 P2-5
    KeyChunk* chp = ensure_chunk(chunk_idx);
    if (!chp) return false;
    KeyChunk& ch = *chp;
    const uint32_t d = cfg_.head_dim;
    const size_t stride = wht_.code_bytes_per_token();
    ch.value_n = static_cast<uint32_t>(n);
    ch.value_codes.assign(n * stride, 0);
    if (cfg_.center_values && n > 0) {
      if (value_mu_f32_.size() != d) {
        value_mean_acc_.resize(d);
        value_mu_f32_.resize(d);
        value_center_buf_.resize(d);
      }
      std::fill(value_mean_acc_.begin(), value_mean_acc_.end(), 0.0);
      for (size_t i = 0; i < n; ++i) {
        const float* row = values + i * d;
        for (uint32_t j = 0; j < d; ++j) value_mean_acc_[j] += detail::sanitize_d(row[j]);
      }
      ch.value_mean_fp16.resize(d);
      for (uint32_t j = 0; j < d; ++j) {
        // |mu| <= 1e30 (sanitize_d clamp), always finite in FP32.
        const float mu = static_cast<float>(value_mean_acc_[j] / static_cast<double>(n));
        const uint16_t h = detail::f32_to_f16_sat(mu);
        ch.value_mean_fp16[j] = h;
        value_mu_f32_[j] = detail::f16_to_f32(h);  // encode uses the stored grid
      }
      for (size_t i = 0; i < n; ++i) {
        const float* row = values + i * d;
        for (uint32_t j = 0; j < d; ++j)
          value_center_buf_[j] = detail::sanitize_f(row[j]) - value_mu_f32_[j];
        wht_.encode(value_center_buf_.data(), &ch.value_codes[i * stride]);
      }
    } else {
      ch.value_mean_fp16.clear();
      for (size_t i = 0; i < n; ++i)
        wht_.encode(values + i * d, &ch.value_codes[i * stride]);
    }
    ch.has_value = true;
    return true;
  }

  bool decode_key(uint32_t chunk_idx, uint32_t token, float* out) const {
    if (!valid_ || !out) return false;
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!ch || !ch->fitted || token >= ch->n) return false;
    const uint32_t d = cfg_.head_dim;
    const size_t stride = cfg_.key_code_bytes;
    const auto it = std::lower_bound(ch->outlier_idx.begin(), ch->outlier_idx.end(), token);
    if (it != ch->outlier_idx.end() && *it == token) {
      const size_t pos = static_cast<size_t>(it - ch->outlier_idx.begin());
      for (uint32_t j = 0; j < d; ++j) out[j] = detail::f16_to_f32(ch->outlier_keys[pos * d + j]);
      return true;
    }
    detail::ensure_scratch(ch->basis, scratch_);
    detail::decode_token_qklt(ch->basis, scratch_,
                              &ch->codes[static_cast<size_t>(token) * stride], stride, out);
    return true;
  }

  bool decode_value(uint32_t chunk_idx, uint32_t token, float* out) const {
    if (!valid_ || !out) return false;
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!ch || !ch->has_value || token >= ch->value_n) return false;
    const uint32_t d = cfg_.head_dim;
    wht_.decode(&ch->value_codes[static_cast<size_t>(token) * wht_.code_bytes_per_token()], out);
    // Packet #9: add the FP16 chunk mean back (V_hat = WHT_decode(V_c) + mu).
    // Both terms are finite (FP16-bounded), so the sum cannot overflow FP32.
    if (!ch->value_mean_fp16.empty())
      for (uint32_t j = 0; j < d; ++j) out[j] += detail::f16_to_f32(ch->value_mean_fp16[j]);
    return true;
  }

  // FP32 approximate attention score q . k_hat.
  float approx_score(const float* q, uint32_t chunk_idx, uint32_t token) const {
    if (!valid_ || !q) return 0.0f;
    const uint32_t d = cfg_.head_dim;
    if (score_buf_.size() != d) score_buf_.resize(d);
    if (!decode_key(chunk_idx, token, score_buf_.data())) return 0.0f;
    double acc = 0.0;  // double accumulation + clamp: finite for finite inputs
    for (uint32_t j = 0; j < d; ++j)
      acc += static_cast<double>(detail::sanitize_f(q[j])) * score_buf_[j];
    if (acc > 3.0e38) acc = 3.0e38;
    if (acc < -3.0e38) acc = -3.0e38;
    return static_cast<float>(acc);
  }

  // Dequantized per-token residual norm (>= true norm up to fp rounding; the
  // certified bound adds a guard). Audit2 P2-1/P2-2: returns +inf (fail closed)
  // for missing/unfitted chunks, out-of-range tokens, and for outlier tokens
  // when residual norms are not stored — the old 0.01*||k_hat||+1e-6 fallback
  // is unsound once a key component exceeds the FP16 max 65504, because
  // f32_to_f16_sat clamps the stored key and the true residual ||k - fp16(k)||
  // can then be arbitrarily larger than 1 % of ||k_hat||.
  double residual_norm(uint32_t chunk_idx, uint32_t token) const {
    const double inf = std::numeric_limits<double>::infinity();
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!ch || !ch->fitted || token >= ch->n) return inf;  // P2-1: fail closed
    if (!ch->norms.empty()) {
      if (std::isnan(ch->norm_log_scale) || ch->norm_log_scale < 0.0) return inf;
      if (ch->norm_log_scale == 0.0) return 0.0;  // max residual was exactly 0
      const double q = ch->norms[token];
      return std::expm1(q / 255.0 * ch->norm_log_scale);
    }
    const auto it = std::lower_bound(ch->outlier_idx.begin(), ch->outlier_idx.end(), token);
    if (it != ch->outlier_idx.end() && *it == token) {
      // P2-2: outlier without a stored norm -> residual unbounded (FP16 clamp)
      // -> fail closed with +inf rather than an unsound heuristic.
      return inf;
    }
    // Non-outlier without stored norms: ||r||^2 <= tau by construction.
    return std::sqrt(std::max(0.0, ch->tau));
  }

  // Packet #7 guard: |q.k - q.k_hat| <= ||q||_2 * ||r|| (Cauchy-Schwarz),
  // plus an FP32 score-rounding term (Audit2 P2-3): approx_score casts the
  // double-accumulated dot product to FP32, adding up to ~FLT_EPSILON*|score|
  // of error that pure Cauchy-Schwarz does not cover (visible for exactly
  // FP16-representable outliers where ||r||=0 but the FP32 cast still rounds).
  // Audit2 P2-1: returns +inf (fail closed) for invalid codec, null q,
  // missing/unfitted chunk, or out-of-range token — never a tight fake bound.
  double certified_score_bound(const float* q, uint32_t chunk_idx, uint32_t token) const {
    const double inf = std::numeric_limits<double>::infinity();
    if (!valid_ || !q) return inf;  // P2-1: fail closed
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!ch || !ch->fitted || token >= ch->n) return inf;  // P2-1
    const uint32_t d = cfg_.head_dim;
    double nq = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
      const double v = detail::sanitize_d(q[j]);
      nq += v * v;
    }
    nq = std::sqrt(nq);
    const double rn = residual_norm(chunk_idx, token);
    if (!std::isfinite(rn)) return inf;  // NaN or +inf -> fail closed
    // P2-3: FP32 score-rounding guard. Compute q.k_hat with the same double
    // accumulation approx_score uses, then add FLT_EPSILON*|score|.
    double score = 0.0;
    if (score_buf_.size() != d) score_buf_.resize(d);
    if (decode_key(chunk_idx, token, score_buf_.data())) {
      for (uint32_t j = 0; j < d; ++j)
        score += static_cast<double>(detail::sanitize_f(q[j])) * score_buf_[j];
    }
    const double round_guard =
        static_cast<double>(std::numeric_limits<float>::epsilon()) * std::fabs(score);
    return nq * rn * (1.0 + 1e-6) + 1e-30 + round_guard;
  }

  bool is_outlier(uint32_t chunk_idx, uint32_t token) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!ch) return false;
    const auto it = std::lower_bound(ch->outlier_idx.begin(), ch->outlier_idx.end(), token);
    return it != ch->outlier_idx.end() && *it == token;
  }
  uint32_t outlier_count(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch ? static_cast<uint32_t>(ch->outlier_idx.size()) : 0;
  }
  uint8_t overflow_counter(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch ? ch->overflow_counter : 0;
  }
  // Audit2b A1: whether the overflow counter is meaningful for this config.
  // True only in explicit-tau mode (residual_tau > 0): there the counter
  // counts above-threshold outlier candidates the 2 % cap could not store.
  // In auto top-frac mode (residual_tau <= 0, the default) every token is a
  // candidate, so the counter would saturate at 15 for any normal-sized chunk
  // and carry no information — consumers must treat overflow_counter() as
  // N/A (not applicable), not as a flood signal. The counter is left at 0 in
  // auto mode.
  bool overflow_counter_applicable() const noexcept {
    return cfg_.residual_tau > 0.0f;
  }
  double chunk_tau(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch ? ch->tau : 0.0;
  }
  size_t chunk_token_count(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch ? ch->n : 0;
  }
  const uint8_t* key_codes(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return (ch && !ch->codes.empty()) ? ch->codes.data() : nullptr;
  }
  const uint8_t* value_codes(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return (ch && !ch->value_codes.empty()) ? ch->value_codes.data() : nullptr;
  }
  // Packet #9: per-chunk FP16 mean vector for V (nullptr when centering is off
  // or the chunk has no values).
  bool has_value_mean(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch && !ch->value_mean_fp16.empty();
  }
  const uint16_t* value_mean_fp16(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return (ch && !ch->value_mean_fp16.empty()) ? ch->value_mean_fp16.data() : nullptr;
  }
  size_t value_mean_bytes(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return ch ? ch->value_mean_fp16.size() * 2u : 0u;
  }
  const QkltBasis* chunk_basis(uint32_t chunk_idx) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    return (ch && ch->fitted) ? &ch->basis : nullptr;
  }

  // Persistent footprint (vector sizes): bases (FP16 E/D + FP32 mu/lambda/
  // scales + bits), codes, norms, outlier tables, value codes, one shared FP32
  // scratch and the Hadamard matrix.
  size_t size_bytes() const {
    size_t total = wht_.hadamard().size() * 4;
    total += scratch_.e.size() * 4 + scratch_.d.size() * 4 +
             (scratch_.z.size() + scratch_.zh.size() + scratch_.kh.size() +
              scratch_.xc.size()) *
                 4 +
             score_buf_.size() * 4 +
             value_mean_acc_.size() * 8 + value_mu_f32_.size() * 4 +
             value_center_buf_.size() * 4;
    for (const KeyChunk& ch : chunks_) {
      if (ch.fitted) total += ch.basis.matrix_bytes();
      total += ch.codes.size() + ch.norms.size() + ch.value_codes.size() +
               ch.value_mean_fp16.size() * 2;
      total += ch.outlier_idx.size() * 4 + ch.outlier_keys.size() * 2;
      total += 64;  // per-chunk fixed fields
    }
    total += chunks_.size() * sizeof(KeyChunk);
    return total;
  }

  static size_t basis_bytes(uint32_t dim) {
    return 4ull * dim + 4ull * dim + 4ull * dim + dim + 2ull * dim * dim + 2ull * dim * dim + 64ull;
  }

  // Projected deployment footprint for total_tokens x layers (formula; no data
  // materialized). Includes codes, norms, outlier tables at the full cap,
  // per-chunk FP16 bases, the Packet-#9 FP16 V chunk-means (512 B/chunk @
  // d=256), one scratch and the Hadamard matrix.
  static size_t projected_size_bytes(uint64_t total_tokens, uint32_t layers,
                                     const QkltKVConfig& cfg, bool include_l2 = false) {
    if (!cfg.valid() || layers == 0) return 0;
    const uint64_t d = cfg.head_dim;
    const uint64_t chunks = (total_tokens + cfg.chunk_tokens - 1) / cfg.chunk_tokens;
    const uint64_t vstride = cfg.value_code_bytes();
    const uint64_t per_tok = cfg.key_code_bytes + vstride +
                             (cfg.store_residual_norms ? kResidualNormBytes : 0u) +
                             (include_l2 ? kL2CodeBytes : 0u);
    const uint64_t outliers = static_cast<uint64_t>(static_cast<double>(cfg.max_outlier_frac) *
                                                    static_cast<double>(total_tokens));
    // Packet #9: FP16 V chunk-mean, head_dim*2 B per chunk (512 B @ d=256).
    const uint64_t v_means =
        cfg.center_values ? chunks * static_cast<uint64_t>(cfg.head_dim) * 2ull : 0ull;
    const uint64_t per_layer = total_tokens * per_tok + chunks * basis_bytes(cfg.head_dim) +
                               outliers * (4ull + 2ull * d) + v_means;
    const uint64_t half = d / 2;
    const uint64_t fixed = 2ull * d * d * 4 + 5ull * d * 4 + half * half * 4;
    return static_cast<size_t>(static_cast<uint64_t>(layers) * per_layer + fixed);
  }

  // ---- serialization (bounded, UB-free, native little-endian) ----
  // Audit2 P2-6: v3 adds (a) a config fingerprint (FNV-1a/64 over wht_seed +
  // value-codec params + dims + flags-affecting config) so a blob written with
  // a different Hadamard seed or value codec is rejected instead of silently
  // decoding wrong V; (b) a CRC32 checksum over the whole blob; (c) strict
  // validation: NaN/negative tau, negative/NaN norm_log_scale, unknown flag
  // bits, and duplicate/unsorted outlier indices are all rejected.
  // v1/v2 blobs are rejected (version mismatch).
  static constexpr uint32_t kSerVersion = 3;
  static constexpr char kSerMagic[4] = {'Q', 'K', 'L', '1'};
  // v3 header layout (offsets in bytes):
  //   0  magic[4] | 4 version | 8 fingerprint(u64) | 16 dim | 20 chunk_tokens
  //  24  kstride  | 28 vstride | 32 n | 36 vn | 40 flags | 44 noc
  //  48  tau(f64) | 56 norm_log_scale(f64) | 64 overflow(u8) | 65 reserved[3]
  //  68  payload... | size-4 crc32(u32, over bytes [0, size-4))
  static constexpr size_t kSerOffVersion = 4;
  static constexpr size_t kSerOffFingerprint = 8;
  static constexpr size_t kSerOffDim = 16;
  static constexpr size_t kSerOffChunkTokens = 20;
  static constexpr size_t kSerOffKstride = 24;
  static constexpr size_t kSerOffVstride = 28;
  static constexpr size_t kSerOffN = 32;
  static constexpr size_t kSerOffVn = 36;
  static constexpr size_t kSerOffFlags = 40;
  static constexpr size_t kSerOffNoc = 44;
  static constexpr size_t kSerOffTau = 48;
  static constexpr size_t kSerOffNormLogScale = 56;
  static constexpr size_t kSerOffOverflow = 64;
  static constexpr size_t kSerHeaderBytes = 68;
  static constexpr size_t kSerChecksumBytes = 4;
  static constexpr uint32_t kSerFlagsKnown = 0x0Fu;  // bits 0..3 only

  // FNV-1a/64 over every config field that changes how a blob is decoded.
  static uint64_t config_fingerprint(const QkltKVConfig& cfg) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&h](uint64_t v) {
      for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
      }
    };
    mix(cfg.wht_seed);
    mix(cfg.value_bits);
    mix(cfg.value_groups);
    mix(cfg.value_zero_point ? 1ull : 0ull);
    mix(cfg.center_values ? 1ull : 0ull);
    mix(cfg.head_dim);
    mix(cfg.chunk_tokens);
    mix(cfg.key_code_bytes);
    mix(cfg.max_bits_per_dim);
    mix(cfg.store_residual_norms ? 1ull : 0ull);
    uint32_t fbits = 0;
    static_assert(sizeof(fbits) == sizeof(cfg.max_outlier_frac));
    std::memcpy(&fbits, &cfg.max_outlier_frac, 4);
    mix(fbits);
    return h;
  }

  // CRC32 (IEEE 802.3 reflected, poly 0xEDB88320), bitwise — serialization is
  // not a hot path, so the table-free variant keeps the header self-contained.
  static uint32_t crc32(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
      crc ^= data[i];
      for (int k = 0; k < 8; ++k)
        crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
    }
    return crc ^ 0xFFFFFFFFu;
  }

  bool write_chunk(uint32_t chunk_idx, std::vector<uint8_t>& out) const {
    const KeyChunk* ch = find_chunk(chunk_idx);
    if (!valid_ || !ch || !ch->fitted) return false;
    const uint32_t d = cfg_.head_dim;
    const uint32_t n = ch->n;
    const uint32_t vn = ch->has_value ? ch->value_n : 0;
    const uint32_t noc = static_cast<uint32_t>(ch->outlier_idx.size());
    const size_t kstride = cfg_.key_code_bytes;
    const size_t vstride = wht_.code_bytes_per_token();
    out.clear();
    auto put = [&](const void* p, size_t len) {
      const uint8_t* b = static_cast<const uint8_t*>(p);
      out.insert(out.end(), b, b + len);
    };
    auto put_u32 = [&](uint32_t v) { put(&v, 4); };
    auto put_u64 = [&](uint64_t v) { put(&v, 8); };
    auto put_f64 = [&](double v) { put(&v, 8); };
    put(kSerMagic, 4);
    put_u32(kSerVersion);
    put_u64(config_fingerprint(cfg_));  // P2-6: config fingerprint
    put_u32(d);
    put_u32(cfg_.chunk_tokens);
    put_u32(static_cast<uint32_t>(kstride));
    put_u32(static_cast<uint32_t>(vstride));
    put_u32(n);
    put_u32(vn);
    uint32_t flags = 1u;  // fitted
    if (!ch->norms.empty()) flags |= 2u;
    if (ch->has_value) flags |= 4u;
    if (ch->has_value && !ch->value_mean_fp16.empty()) flags |= 8u;  // Packet #9 V mean
    put_u32(flags);
    put_u32(noc);
    put_f64(ch->tau);
    put_f64(ch->norm_log_scale);
    const uint8_t ovf = ch->overflow_counter;
    put(&ovf, 1);
    const uint8_t res[3] = {0, 0, 0};
    put(res, 3);
    put(ch->basis.mu.data(), static_cast<size_t>(d) * 4);
    put(ch->basis.lambda.data(), static_cast<size_t>(d) * 4);
    put(ch->basis.bits.data(), d);
    put(ch->basis.e_fp16.data(), static_cast<size_t>(d) * d * 2);
    put(ch->basis.d_fp16.data(), static_cast<size_t>(d) * d * 2);
    if (n > 0) put(ch->codes.data(), static_cast<size_t>(n) * kstride);
    if (!ch->norms.empty()) put(ch->norms.data(), n);
    for (uint32_t s = 0; s < noc; ++s) {
      put_u32(ch->outlier_idx[s]);
      put(ch->outlier_keys.data() + static_cast<size_t>(s) * d, static_cast<size_t>(d) * 2);
    }
    if (vn > 0) put(ch->value_codes.data(), static_cast<size_t>(vn) * vstride);
    if (flags & 8u)  // Packet #9: FP16 V chunk-mean follows the value codes
      put(ch->value_mean_fp16.data(), static_cast<size_t>(d) * 2);
    // P2-6: CRC32 over the entire blob so far, appended as the last 4 bytes.
    const uint32_t crc = crc32(out.data(), out.size());
    put_u32(crc);
    return true;
  }

  bool read_chunk(uint32_t chunk_idx, const uint8_t* data, size_t size) {
    if (!valid_ || !data) return false;
    if (chunk_idx >= kMaxChunks) return false;  // P2-5: reject before any alloc
    if (size < kSerHeaderBytes + kSerChecksumBytes) return false;
    // P2-6: verify the CRC32 checksum first — any corruption anywhere in the
    // blob (header or payload) is rejected before a single field is trusted.
    {
      uint32_t stored_crc;
      std::memcpy(&stored_crc, data + size - kSerChecksumBytes, 4);
      if (crc32(data, size - kSerChecksumBytes) != stored_crc) return false;
    }
    const uint32_t d = cfg_.head_dim;
    const size_t kstride = cfg_.key_code_bytes;
    const size_t vstride = wht_.code_bytes_per_token();
    // The checksum covers the trailer; parse only the header+payload region.
    const size_t payload_end = size - kSerChecksumBytes;
    size_t pos = 0;
    auto take = [&](size_t len) -> const uint8_t* {
      if (pos > payload_end || len > payload_end - pos) return nullptr;
      const uint8_t* p = data + pos;
      pos += len;
      return p;
    };
    auto rd_u32 = [&](uint32_t& v) -> bool {
      const uint8_t* p = take(4);
      if (!p) return false;
      std::memcpy(&v, p, 4);
      return true;
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
      const uint8_t* p = take(8);
      if (!p) return false;
      std::memcpy(&v, p, 8);
      return true;
    };
    auto rd_f64 = [&](double& v) -> bool {
      const uint8_t* p = take(8);
      if (!p) return false;
      std::memcpy(&v, p, 8);
      return true;
    };
    const uint8_t* magic = take(4);
    if (!magic || std::memcmp(magic, kSerMagic, 4) != 0) return false;
    uint32_t version, dim, chunk_tokens, kstr, vstr, n, vn, flags, noc;
    uint64_t fingerprint;
    if (!rd_u32(version) || version != kSerVersion) return false;
    if (!rd_u64(fingerprint) || fingerprint != config_fingerprint(cfg_))
      return false;  // P2-6: seed/codec/dim mismatch -> reject, never silent
    if (!rd_u32(dim) || dim != d) return false;
    if (!rd_u32(chunk_tokens) || chunk_tokens != cfg_.chunk_tokens) return false;
    if (!rd_u32(kstr) || kstr != kstride) return false;
    if (!rd_u32(vstr) || vstr != vstride) return false;
    if (!rd_u32(n) || n > cfg_.chunk_tokens) return false;
    if (!rd_u32(vn) || vn > cfg_.chunk_tokens) return false;
    // P2-6: reject unknown flag bits; bit 0 (fitted) must be set.
    if (!rd_u32(flags) || !(flags & 1u) || (flags & ~kSerFlagsKnown)) return false;
    if (!rd_u32(noc)) return false;
    double tau, nls;
    if (!rd_f64(tau) || !rd_f64(nls)) return false;
    // P2-6: tau must be finite and non-negative (NaN/negative -> reject).
    if (!std::isfinite(tau) || tau < 0.0) return false;
    // P2-6: norm_log_scale must be finite and non-negative. Zero is valid only
    // when every stored norm byte is also zero (encode writes exactly that);
    // a zero scale with non-zero norm bytes would dequantize everything to 0
    // (fail-open), so it is rejected after the norms are read below.
    if (!std::isfinite(nls) || nls < 0.0) return false;
    const uint8_t* ovf = take(1);
    if (!ovf) return false;
    if (!take(3)) return false;
    const size_t cap = static_cast<size_t>(std::floor(
        static_cast<double>(cfg_.max_outlier_frac) * static_cast<double>(n)));
    if (noc > cap) return false;  // bounded: reject over-cap tables
    const uint8_t* mu = take(static_cast<size_t>(d) * 4);
    const uint8_t* lam = take(static_cast<size_t>(d) * 4);
    const uint8_t* bits = take(d);
    const uint8_t* e16 = take(static_cast<size_t>(d) * d * 2);
    const uint8_t* d16 = take(static_cast<size_t>(d) * d * 2);
    if (!mu || !lam || !bits || !e16 || !d16) return false;
    const uint8_t* codes = n ? take(static_cast<size_t>(n) * kstride) : nullptr;
    if (n && !codes) return false;
    const uint8_t* norms = (flags & 2u) ? take(n) : nullptr;
    if ((flags & 2u) && n && !norms) return false;
    // P2-6: norm_log_scale == 0 is only consistent with all-zero norm bytes.
    if ((flags & 2u) && n > 0 && nls == 0.0) {
      for (uint32_t i = 0; i < n; ++i)
        if (norms[i] != 0) return false;
    }
    KeyChunk ch;
    ch.fitted = true;
    ch.n = n;
    ch.tau = tau;
    ch.norm_log_scale = nls;
    ch.overflow_counter = static_cast<uint8_t>(std::min<unsigned>(*ovf, 15u));
    ch.basis.dim = d;
    ch.basis.mu.resize(d);
    ch.basis.lambda.resize(d);
    std::memcpy(ch.basis.mu.data(), mu, static_cast<size_t>(d) * 4);
    std::memcpy(ch.basis.lambda.data(), lam, static_cast<size_t>(d) * 4);
    // P2-6: basis mu/lambda must be finite (corrupt FP32 -> reject).
    for (uint32_t j = 0; j < d; ++j) {
      if (!std::isfinite(ch.basis.mu[j]) || !std::isfinite(ch.basis.lambda[j]))
        return false;
    }
    ch.basis.bits.assign(bits, bits + d);
    ch.basis.scales.assign(d, 0.0f);
    for (uint32_t j = 0; j < d; ++j) {
      const uint32_t b = ch.basis.bits[j];
      if (b > 12) return false;
      if (b == 0) continue;
      // Validate (not clamp) the stored FP32 lambda: fit_basis stores
      // min(ldesc,1e30) with no lower clamp, so read must not invent one
      // (the old 1e-12f floor broke round-trip for small-eigenvalue bases,
      // Audit2 P2-4). NaN/negative lambda in the blob is corruption -> reject.
      const float lamv = ch.basis.lambda[j];
      if (!std::isfinite(lamv) || lamv < 0.0f) return false;
      ch.basis.scales[j] =
          std::sqrt(lamv) * static_cast<float>(detail::kLloydMaxStep[b]);
    }
    ch.basis.e_fp16.resize(static_cast<size_t>(d) * d);
    ch.basis.d_fp16.resize(static_cast<size_t>(d) * d);
    std::memcpy(ch.basis.e_fp16.data(), e16, static_cast<size_t>(d) * d * 2);
    std::memcpy(ch.basis.d_fp16.data(), d16, static_cast<size_t>(d) * d * 2);
    if (n) ch.codes.assign(codes, codes + static_cast<size_t>(n) * kstride);
    if (flags & 2u) ch.norms.assign(norms, norms + n);
    ch.outlier_idx.resize(noc);
    ch.outlier_keys.resize(static_cast<size_t>(noc) * d);
    for (uint32_t s = 0; s < noc; ++s) {
      uint32_t idx;
      if (!rd_u32(idx) || idx >= n) return false;
      // P2-6: strictly increasing => sorted AND duplicate-free (the old code
      // accepted duplicate outlier indices via std::is_sorted alone).
      if (s > 0 && idx <= ch.outlier_idx[s - 1]) return false;
      const uint8_t* kb = take(static_cast<size_t>(d) * 2);
      if (!kb) return false;
      ch.outlier_idx[s] = idx;
      std::memcpy(ch.outlier_keys.data() + static_cast<size_t>(s) * d, kb,
                  static_cast<size_t>(d) * 2);
    }
    if (flags & 4u) {
      const uint8_t* vc = vn ? take(static_cast<size_t>(vn) * vstride) : nullptr;
      if (vn && !vc) return false;
      ch.has_value = true;
      ch.value_n = vn;
      if (vn) ch.value_codes.assign(vc, vc + static_cast<size_t>(vn) * vstride);
    }
    if (flags & 8u) {
      // Packet #9 V chunk-mean: only valid together with values in the chunk.
      if (!(flags & 4u) || vn == 0) return false;
      const uint8_t* vm = take(static_cast<size_t>(d) * 2);
      if (!vm) return false;
      ch.value_mean_fp16.resize(d);
      std::memcpy(ch.value_mean_fp16.data(), vm, static_cast<size_t>(d) * 2);
    }
    if (pos != payload_end) return false;  // exact size: reject trailing garbage
    if (chunk_idx >= chunks_.size()) chunks_.resize(static_cast<size_t>(chunk_idx) + 1u);
    chunks_[chunk_idx] = std::move(ch);
    scratch_.src = nullptr;
    return true;
  }

 private:
  struct KeyChunk {
    bool fitted = false;
    uint32_t n = 0;
    QkltBasis basis;
    double tau = 0.0;             // max ||r||^2 outside the outlier table
    double norm_log_scale = 0.0;  // log1p(max residual norm)
    uint8_t overflow_counter = 0; // 4-bit saturating (0..15)
    std::vector<uint8_t> codes;
    std::vector<uint8_t> norms;
    std::vector<uint32_t> outlier_idx;  // sorted ascending
    std::vector<uint16_t> outlier_keys; // count*dim FP16
    bool has_value = false;
    uint32_t value_n = 0;
    std::vector<uint8_t> value_codes;
    std::vector<uint16_t> value_mean_fp16;  // Packet #9: dim FP16 chunk mean for V
  };

  // Audit2 P2-5: nullptr when idx >= kMaxChunks (rejects UINT32_MAX wrap and
  // huge-allocation indices before any resize). Callers must null-check.
  KeyChunk* ensure_chunk(uint32_t idx) {
    if (idx >= kMaxChunks) return nullptr;
    if (idx >= chunks_.size()) chunks_.resize(static_cast<size_t>(idx) + 1u);
    return &chunks_[idx];
  }
  const KeyChunk* find_chunk(uint32_t idx) const {
    return idx < chunks_.size() ? &chunks_[idx] : nullptr;
  }
  KeyChunk* find_chunk(uint32_t idx) {
    return idx < chunks_.size() ? &chunks_[idx] : nullptr;
  }

  QkltKVConfig cfg_;
  bool valid_ = false;
  WhtCodec wht_;
  std::vector<KeyChunk> chunks_;
  mutable detail::BasisScratch scratch_;
  mutable std::vector<float> score_buf_;
  // Packet #9 encode scratches (sized once per head_dim, reused per chunk):
  std::vector<double> value_mean_acc_;   // chunk-mean accumulator
  std::vector<float> value_mu_f32_;      // FP16-rounded chunk mean (FP32 copy)
  std::vector<float> value_center_buf_;  // per-token centered V scratch
};

// ---------------------------------------------------------------------------
// Packet #7 Cauchy-Schwarz certified score bound (free function):
//   |q.k - q.k_hat| <= ||q||_2 * ||r|| + FLT_EPSILON*|q.k_hat|
// The FLT_EPSILON term (Audit2 P2-3) covers the FP32 rounding of the score
// itself when downstream consumes an FP32 cast of the dot product.
// `k_hat` is used only for the score-rounding term; null is accepted (term=0).
// Audit2 P2-1: null q / dim==0 / NaN residual norm -> +inf (fail closed).
// ---------------------------------------------------------------------------
inline double certified_score_bound(const float* q, const float* k_hat, double residual_norm,
                                    uint32_t dim) noexcept {
  const double inf = std::numeric_limits<double>::infinity();
  if (!q || dim == 0) return inf;  // P2-1: fail closed (was 0.0)
  double nq = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    const double v = detail::sanitize_d(q[i]);
    nq += v * v;
  }
  nq = std::sqrt(nq);
  if (std::isnan(residual_norm)) return inf;
  if (residual_norm < 0.0) residual_norm = 0.0;
  double score = 0.0;
  if (k_hat) {
    for (uint32_t i = 0; i < dim; ++i)
      score += static_cast<double>(detail::sanitize_f(q[i])) *
               static_cast<double>(detail::sanitize_f(k_hat[i]));
  }
  const double round_guard =
      static_cast<double>(std::numeric_limits<float>::epsilon()) * std::fabs(score);
  return nq * residual_norm * (1.0 + 1e-6) + 1e-30 + round_guard;
}

// ---------------------------------------------------------------------------
// RQkltL1Sketch: rank-invariant R-QKLT L1 sketch for the DSA indexer/router
// (d=128). Heterogeneous per-layer byte allocation (e.g. {14,6,6}, mean
// 8.67 B/tok), chunk-local bases (FP16), 0.1 % outlier table (260 B/entry).
// Report §3.1: 555 MiB codes + 16.6 MiB table + 16 MiB bases = 588 MiB @ 8M
// (<= 600 MiB hard cap). Rank-invariant via the ridge-regularized query metric.
// ---------------------------------------------------------------------------
struct RQkltL1SketchConfig {
  uint32_t dim = kSketchDim;                  // 128
  std::vector<uint32_t> layer_bytes;          // B/tok per layer, e.g. {14,6,6}
  uint32_t chunk_tokens = kDefaultChunkTokens;
  float outlier_frac = 0.001f;                // 0.1 %
  float ridge_rho = 0.02f;
  uint32_t max_bits_per_dim = 8;

  bool valid() const noexcept {
    if (dim == 0 || layer_bytes.empty() || chunk_tokens == 0) return false;
    if (!(outlier_frac >= 0.0f && outlier_frac <= 1.0f) || std::isnan(outlier_frac))
      return false;
    if (!(ridge_rho >= 0.0f) || std::isnan(ridge_rho)) return false;
    if (max_bits_per_dim == 0 || max_bits_per_dim > 12) return false;
    for (uint32_t b : layer_bytes) {
      if (b == 0) return false;
      if (8ull * b > 8ull * dim * max_bits_per_dim) return false;
    }
    return true;
  }
};

class RQkltL1Sketch {
 public:
  using Config = RQkltL1SketchConfig;

  explicit RQkltL1Sketch(Config cfg = Config()) : cfg_(std::move(cfg)) {
    valid_ = cfg_.valid();
    if (valid_) layers_.resize(cfg_.layer_bytes.size());
  }

  bool valid() const { return valid_; }
  const Config& config() const { return cfg_; }
  uint32_t num_layers() const { return static_cast<uint32_t>(layers_.size()); }
  uint32_t layer_bytes(uint32_t layer) const {
    return layer < cfg_.layer_bytes.size() ? cfg_.layer_bytes[layer] : 0;
  }

  // Append one token key (dim floats) to a layer. Sanitized.
  bool add(uint32_t layer, const float* key) {
    if (!valid_ || !key || layer >= layers_.size() || layers_[layer].finalized) return false;
    LayerData& L = layers_[layer];
    const size_t old = L.keys.size();
    L.keys.resize(old + cfg_.dim);
    for (uint32_t j = 0; j < cfg_.dim; ++j) L.keys[old + j] = detail::sanitize_f(key[j]);
    return true;
  }

  // Calibration query for the R-QKLT query metric: Sq += w^2 q q^T.
  bool add_query(uint32_t layer, const float* q, float weight) {
    if (!valid_ || !q || layer >= layers_.size() || layers_[layer].finalized) return false;
    LayerData& L = layers_[layer];
    const uint32_t d = cfg_.dim;
    if (L.sq.empty()) L.sq.assign(static_cast<size_t>(d) * d, 0.0);
    const double w = detail::sanitize_d(weight);
    const double w2 = w * w;
    for (uint32_t a = 0; a < d; ++a) {
      const double qa = detail::sanitize_d(q[a]);
      if (qa == 0.0) continue;
      for (uint32_t b = 0; b <= a; ++b)
        L.sq[static_cast<size_t>(a) * d + b] += w2 * qa * detail::sanitize_d(q[b]);
    }
    ++L.nq;
    return true;
  }

  // Fit chunk-local bases per layer, quantize codes at layer_bytes[l] B/tok and
  // build the 0.1 % outlier tables. Consumes (clears) the raw keys.
  bool finalize() {
    if (!valid_) return false;
    const uint32_t d = cfg_.dim;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      LayerData& L = layers_[l];
      if (L.finalized) continue;
      const size_t n = L.keys.size() / d;
      if (n == 0) continue;  // empty layer: stays open for later adds
      const size_t nchunks = (n + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
      L.chunks.clear();
      L.chunks.resize(nchunks);
      // metric: normalized accumulated query covariance, else nullptr (key cov)
      std::vector<double> metric;
      const double* mp = nullptr;
      if (L.nq > 0 && !L.sq.empty()) {
        metric = L.sq;
        const double inv = 1.0 / static_cast<double>(L.nq);
        for (double& v : metric) v *= inv;
        for (uint32_t a = 0; a < d; ++a)
          for (uint32_t b = a + 1; b < d; ++b)
            metric[static_cast<size_t>(b) * d + a] = metric[static_cast<size_t>(a) * d + b];
        mp = metric.data();
      }
      const uint32_t total_bits = 8u * cfg_.layer_bytes[l];
      for (size_t c = 0; c < nchunks; ++c) {
        const size_t begin = c * cfg_.chunk_tokens;
        const size_t cnt = std::min<size_t>(cfg_.chunk_tokens, n - begin);
        Chunk& C = L.chunks[c];
        if (!detail::fit_basis(C.basis, L.keys.data() + begin * d, cnt, d, mp,
                               cfg_.ridge_rho, total_bits, cfg_.max_bits_per_dim))
          return false;
        C.n = static_cast<uint32_t>(cnt);
        const size_t stride = cfg_.layer_bytes[l];
        C.codes.assign(cnt * stride, 0);
        detail::ensure_scratch(C.basis, scratch_);
        std::vector<double> err(cnt, 0.0);
        std::vector<float> khat(d);
        for (size_t i = 0; i < cnt; ++i) {
          detail::encode_token_qklt(C.basis, scratch_, L.keys.data() + (begin + i) * d,
                                    &C.codes[i * stride], stride, khat.data());
          double e = 0.0;
          for (uint32_t j = 0; j < d; ++j) {
            const double r = static_cast<double>(L.keys[(begin + i) * d + j]) - khat[j];
            e += r * r;
          }
          err[i] = e;
        }
        const size_t cap = static_cast<size_t>(std::floor(
            static_cast<double>(cfg_.outlier_frac) * static_cast<double>(cnt)));
        std::vector<uint32_t> order(cnt);
        for (size_t i = 0; i < cnt; ++i) order[i] = static_cast<uint32_t>(i);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
          if (err[a] != err[b]) return err[a] > err[b];
          return a < b;
        });
        const size_t keep = std::min(cap, cnt);
        std::vector<uint32_t> sel(order.begin(), order.begin() + keep);
        std::sort(sel.begin(), sel.end());
        C.outlier_idx = sel;
        C.outlier_keys.resize(keep * d);
        for (size_t s = 0; s < keep; ++s)
          for (uint32_t j = 0; j < d; ++j)
            C.outlier_keys[s * d + j] =
                detail::f32_to_f16_sat(static_cast<double>(L.keys[(begin + sel[s]) * d + j]));
      }
      L.keys.clear();
      L.keys.shrink_to_fit();
      L.finalized = true;
    }
    scratch_.src = nullptr;
    return true;
  }

  size_t num_tokens(uint32_t layer) const {
    if (layer >= layers_.size()) return 0;
    const LayerData& L = layers_[layer];
    size_t n = 0;
    for (const Chunk& C : L.chunks) n += C.n;
    return n;
  }

  bool decode_key(uint32_t layer, uint32_t token, float* out) const {
    if (!valid_ || !out || layer >= layers_.size()) return false;
    const LayerData& L = layers_[layer];
    if (!L.finalized || L.chunks.empty()) return false;
    const uint32_t d = cfg_.dim;
    const size_t c = token / cfg_.chunk_tokens;
    if (c >= L.chunks.size()) return false;
    const Chunk& C = L.chunks[c];
    const uint32_t local = token % cfg_.chunk_tokens;
    if (local >= C.n) return false;
    const auto it = std::lower_bound(C.outlier_idx.begin(), C.outlier_idx.end(), local);
    if (it != C.outlier_idx.end() && *it == local) {
      const size_t pos = static_cast<size_t>(it - C.outlier_idx.begin());
      for (uint32_t j = 0; j < d; ++j) out[j] = detail::f16_to_f32(C.outlier_keys[pos * d + j]);
      return true;
    }
    detail::ensure_scratch(C.basis, scratch_);
    detail::decode_token_qklt(C.basis, scratch_,
                              &C.codes[static_cast<size_t>(local) * cfg_.layer_bytes[layer]],
                              cfg_.layer_bytes[layer], out);
    return true;
  }

  // Approximate indexer score q . k_hat (double accumulation).
  double score(uint32_t layer, uint32_t token, const float* q) const {
    if (!valid_ || !q) return 0.0;
    const uint32_t d = cfg_.dim;
    if (score_buf_.size() != d) score_buf_.resize(d);
    if (!decode_key(layer, token, score_buf_.data())) return 0.0;
    double acc = 0.0;
    for (uint32_t j = 0; j < d; ++j) acc += detail::sanitize_d(q[j]) * score_buf_[j];
    return acc;
  }

  // Top-k token indices by approximate score (ties -> lower index first).
  std::vector<uint32_t> query_topk(uint32_t layer, const float* q, size_t k) const {
    std::vector<uint32_t> result;
    if (!valid_ || !q || layer >= layers_.size()) return result;
    const size_t n = num_tokens(layer);
    if (n == 0 || k == 0) return result;
    k = std::min(k, n);
    std::vector<std::pair<double, uint32_t>> all;
    all.reserve(n);
    for (size_t i = 0; i < n; ++i)
      all.emplace_back(score(layer, static_cast<uint32_t>(i), q), static_cast<uint32_t>(i));
    std::partial_sort(all.begin(), all.begin() + k, all.end(),
                      [](const std::pair<double, uint32_t>& a,
                         const std::pair<double, uint32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
    result.reserve(k);
    for (size_t i = 0; i < k; ++i) result.push_back(all[i].second);
    return result;
  }

  // Recall@K with overfetch: fraction of the true top-k (by true_scores) that
  // appears in the approximate top-(k*overfetch) (by approx_scores).
  // Deterministic tie-break: score desc, index asc. This is the 8M-ratio
  // evaluation helper (top-128 of 512K == top-2048 of 8M, ratio 1/4096).
  static double recall_at_k(const double* true_scores, const double* approx_scores, size_t n,
                            size_t k, size_t overfetch) {
    if (!true_scores || !approx_scores || n == 0 || k == 0) return 0.0;
    k = std::min(k, n);
    const size_t m = std::min(n, k * std::max<size_t>(overfetch, 1));
    std::vector<uint32_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = static_cast<uint32_t>(i);
    auto cmp_true = [&](uint32_t a, uint32_t b) {
      if (true_scores[a] != true_scores[b]) return true_scores[a] > true_scores[b];
      return a < b;
    };
    auto cmp_approx = [&](uint32_t a, uint32_t b) {
      if (approx_scores[a] != approx_scores[b]) return approx_scores[a] > approx_scores[b];
      return a < b;
    };
    std::vector<uint32_t> tidx = idx;
    std::partial_sort(tidx.begin(), tidx.begin() + k, tidx.end(), cmp_true);
    std::vector<uint32_t> aidx = idx;
    std::partial_sort(aidx.begin(), aidx.begin() + m, aidx.end(), cmp_approx);
    std::vector<char> in_true(n, 0);
    for (size_t i = 0; i < k; ++i) in_true[tidx[i]] = 1;
    size_t hit = 0;
    for (size_t i = 0; i < m; ++i)
      if (in_true[aidx[i]]) ++hit;
    return static_cast<double>(hit) / static_cast<double>(k);
  }

  uint32_t outlier_count(uint32_t layer) const {
    if (layer >= layers_.size()) return 0;
    uint32_t n = 0;
    for (const Chunk& C : layers_[layer].chunks)
      n += static_cast<uint32_t>(C.outlier_idx.size());
    return n;
  }

  static size_t basis_bytes(uint32_t dim) {
    return 4ull * dim + 4ull * dim + 4ull * dim + dim + 2ull * dim * dim + 2ull * dim * dim + 64ull;
  }

  // Actual persistent footprint (codes + FP16 bases + outlier tables + scratch).
  size_t size_bytes() const {
    size_t total = scratch_.e.size() * 4 + scratch_.d.size() * 4 +
                   (scratch_.z.size() + scratch_.zh.size() + scratch_.kh.size() +
                    scratch_.xc.size()) *
                       4 +
                   score_buf_.size() * 4;
    for (const LayerData& L : layers_) {
      for (const Chunk& C : L.chunks) {
        total += C.basis.matrix_bytes();
        total += C.codes.size();
        total += C.outlier_idx.size() * 4 + C.outlier_keys.size() * 2;
        total += 64;
      }
    }
    return total;
  }

  // Projected footprint for tokens_per_layer tokens in every layer (formula;
  // matches report §3.1 accounting: codes + 0.1 % table + FP16 bases).
  size_t projected_size_bytes(uint64_t tokens_per_layer) const {
    if (!valid_) return 0;
    const uint64_t d = cfg_.dim;
    const uint64_t chunks = (tokens_per_layer + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
    const uint64_t basis = basis_bytes(cfg_.dim);
    const uint64_t outliers = static_cast<uint64_t>(static_cast<double>(cfg_.outlier_frac) *
                                                    static_cast<double>(tokens_per_layer));
    uint64_t total = 0;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      total += tokens_per_layer * cfg_.layer_bytes[l];
      total += chunks * basis;
      total += outliers * (4ull + 2ull * d);
    }
    total += 2ull * d * d * 4 + 5ull * d * 4;  // one shared FP32 scratch
    return static_cast<size_t>(total);
  }

 private:
  struct Chunk {
    QkltBasis basis;
    uint32_t n = 0;
    std::vector<uint8_t> codes;
    std::vector<uint32_t> outlier_idx;  // sorted ascending, chunk-local
    std::vector<uint16_t> outlier_keys; // count*dim FP16
  };
  struct LayerData {
    std::vector<float> keys;   // n*dim raw keys (cleared by finalize)
    std::vector<double> sq;    // dim*dim accumulated query metric
    uint64_t nq = 0;
    std::vector<Chunk> chunks;
    bool finalized = false;
  };

  Config cfg_;
  bool valid_ = false;
  std::vector<LayerData> layers_;
  mutable detail::BasisScratch scratch_;
  mutable std::vector<float> score_buf_;
};

}  // namespace qklt_kv
}  // namespace nemochonk
}  // namespace hf
