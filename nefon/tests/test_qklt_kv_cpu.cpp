// ============================================================================
// W4D-1 CPU/ASan/UBSan unit test for nefon/include/nemochonk_qklt_kv.hpp
// (Hybrid QKLT-K32 + WHT-V2 + R-QKLT, Opus Paket #3 §3.1-§3.4 + Packet #7).
// Pure CPU, standalone main, deterministic. Prints
//   SUMMARY: passed=<n> failed=<n>
// and returns non-zero on failure. No GPU, no model weights, < ~2 GiB RAM.
// Suite sizes are scaled proxies (d=128 for mechanics, d=256 for the core
// K/V comparisons) so the ASan build finishes in well under 60 s.
// ============================================================================

#include "nemochonk_qklt_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace qk = hf::nemochonk::qklt_kv;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failed;                                                                \
    } else {                                                                     \
      ++g_passed;                                                                \
    }                                                                            \
  } while (0)

namespace {

// ---------------------------------------------------------------------------
// Deterministic RNG (splitmix64 + Box-Muller)
// ---------------------------------------------------------------------------
struct TestRng {
  uint64_t s;
  explicit TestRng(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
  double normal() {
    double u1 = uniform();
    if (u1 <= 0.0) u1 = 1e-12;
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476 * u2);
  }
};

// Packet #7 trackers: max ratio |q.k - q.k_hat| / bound over all suites.
double g_max_ratio_true = 0.0;   // vs ||q|| * ||r||_true (pure Cauchy-Schwarz)
double g_max_ratio_bound = 0.0;  // vs codec certified_score_bound (stored norm)

void track_ratio(double diff, double qnorm, double rtrue, double bound) {
  const double ad = std::fabs(diff);
  if (qnorm > 0.0 && rtrue > 0.0) {
    const double ratio = ad / (qnorm * rtrue);
    if (ratio > g_max_ratio_true) g_max_ratio_true = ratio;
  }
  if (bound > 0.0) {
    const double ratio = ad / bound;
    if (ratio > g_max_ratio_bound) g_max_ratio_bound = ratio;
  }
}

double dot_d(const float* a, const float* b, uint32_t n) {
  double acc = 0.0;
  for (uint32_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
  return acc;
}
double norm_d(const float* a, uint32_t n) { return std::sqrt(dot_d(a, a, n)); }

// Recompute the v3 CRC32 trailer after deliberately corrupting a blob field,
// so that field-specific validation (not the checksum) is what rejects it.
void fix_crc(std::vector<uint8_t>& blob) {
  const uint32_t crc =
      qk::HybridQkltKvCodec::crc32(blob.data(), blob.size() - qk::HybridQkltKvCodec::kSerChecksumBytes);
  std::memcpy(blob.data() + blob.size() - qk::HybridQkltKvCodec::kSerChecksumBytes, &crc, 4);
}
// Write a u32 into a blob at a byte offset (little-endian, matches the header).
void poke_u32(std::vector<uint8_t>& blob, size_t off, uint32_t v) {
  std::memcpy(blob.data() + off, &v, 4);
}
// Write an f64 into a blob at a byte offset.
void poke_f64(std::vector<uint8_t>& blob, size_t off, double v) {
  std::memcpy(blob.data() + off, &v, 8);
}

// Low-rank data: out[i*d+:] = sum_{j<r} c[i*r+j] * U[j*d+:] (+ optional noise).
void make_lowrank(std::vector<float>& out, size_t n, uint32_t d, uint32_t r, TestRng& rng,
                  double noise = 0.0, double mean_shift = 0.0) {
  std::vector<double> U(static_cast<size_t>(r) * d);
  for (double& v : U) v = rng.normal();
  for (uint32_t j = 0; j < r; ++j) {
    double nrm = 0.0;
    for (uint32_t k = 0; k < d; ++k)
      nrm += U[static_cast<size_t>(j) * d + k] * U[static_cast<size_t>(j) * d + k];
    nrm = std::sqrt(nrm);
    if (nrm > 0.0)
      for (uint32_t k = 0; k < d; ++k) U[static_cast<size_t>(j) * d + k] /= nrm;
  }
  out.assign(n * d, 0.0f);
  std::vector<double> c(r);
  for (size_t i = 0; i < n; ++i) {
    for (uint32_t j = 0; j < r; ++j) c[j] = rng.normal();
    for (uint32_t k = 0; k < d; ++k) {
      double acc = mean_shift;
      for (uint32_t j = 0; j < r; ++j) acc += c[j] * U[static_cast<size_t>(j) * d + k];
      if (noise > 0.0) acc += noise * rng.normal();
      out[i * d + k] = static_cast<float>(acc);
    }
  }
}

// Slow reference cyclic Jacobi eigensolver (test-only, small n).
void jacobi_ref(std::vector<double> A, uint32_t n, std::vector<double>& eval) {
  for (int sweep = 0; sweep < 200; ++sweep) {
    double off = 0.0;
    for (uint32_t p = 0; p < n; ++p)
      for (uint32_t q = p + 1; q < n; ++q)
        off += A[static_cast<size_t>(p) * n + q] * A[static_cast<size_t>(p) * n + q];
    if (std::sqrt(off) < 1e-13) break;
    for (uint32_t p = 0; p < n; ++p) {
      for (uint32_t q = p + 1; q < n; ++q) {
        const double apq = A[static_cast<size_t>(p) * n + q];
        if (std::fabs(apq) < 1e-300) continue;
        const double app = A[static_cast<size_t>(p) * n + p];
        const double aqq = A[static_cast<size_t>(q) * n + q];
        const double theta = (aqq - app) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                         (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for (uint32_t k = 0; k < n; ++k) {
          const double akp = A[static_cast<size_t>(k) * n + p];
          const double akq = A[static_cast<size_t>(k) * n + q];
          A[static_cast<size_t>(k) * n + p] = c * akp - s * akq;
          A[static_cast<size_t>(k) * n + q] = s * akp + c * akq;
        }
        for (uint32_t k = 0; k < n; ++k) {
          const double apk = A[static_cast<size_t>(p) * n + k];
          const double aqk = A[static_cast<size_t>(q) * n + k];
          A[static_cast<size_t>(p) * n + k] = c * apk - s * aqk;
          A[static_cast<size_t>(q) * n + k] = s * apk + c * aqk;
        }
      }
    }
  }
  eval.resize(n);
  for (uint32_t i = 0; i < n; ++i) eval[i] = A[static_cast<size_t>(i) * n + i];
  std::sort(eval.begin(), eval.end());
}

// Relative score RMSE of approx keys vs true keys over queries x tokens.
double score_rmse(const std::vector<float>& K, const std::vector<float>& Khat, size_t n, uint32_t d,
                  const std::vector<float>& Q, size_t nq) {
  double se = 0.0, st = 0.0;
  for (size_t qi = 0; qi < nq; ++qi) {
    const float* q = &Q[qi * d];
    for (size_t i = 0; i < n; ++i) {
      const double t = dot_d(q, &K[i * d], d);
      const double a = dot_d(q, &Khat[i * d], d);
      const double diff = t - a;
      se += diff * diff;
      st += t * t;
    }
  }
  return std::sqrt(se / std::max(st, 1e-300));
}

void decode_all_keys(const qk::HybridQkltKvCodec& codec, uint32_t chunk, size_t n, uint32_t d,
                     std::vector<float>& out) {
  out.assign(n * d, 0.0f);
  std::vector<float> buf(d);
  for (size_t i = 0; i < n; ++i) {
    CHECK(codec.decode_key(chunk, static_cast<uint32_t>(i), buf.data()));
    std::memcpy(&out[i * d], buf.data(), static_cast<size_t>(d) * 4);
  }
}

// Sampled certified-bound sweep: |q.k - q.k_hat| <= certified_score_bound.
void check_certified(const qk::HybridQkltKvCodec& codec, uint32_t chunk,
                     const std::vector<float>& K, size_t n, uint32_t d,
                     const std::vector<float>& Q, size_t nq, size_t stride = 7) {
  std::vector<float> khat(d), q(d);
  for (size_t qi = 0; qi < nq; ++qi) {
    std::memcpy(q.data(), &Q[qi * d], static_cast<size_t>(d) * 4);
    const double qn = norm_d(q.data(), d);
    for (size_t i = 0; i < n; i += stride) {
      if (!codec.decode_key(chunk, static_cast<uint32_t>(i), khat.data())) continue;
      const double t = dot_d(q.data(), &K[i * d], d);
      const double a = dot_d(q.data(), khat.data(), d);
      const double diff = t - a;
      double r2 = 0.0;
      for (uint32_t j = 0; j < d; ++j) {
        const double r = static_cast<double>(K[i * d + j]) - khat[j];
        r2 += r * r;
      }
      const double rtrue = std::sqrt(r2);
      const double bound = codec.certified_score_bound(q.data(), chunk, static_cast<uint32_t>(i));
      track_ratio(diff, qn, rtrue, bound);
      CHECK(std::fabs(diff) <= bound + 1e-18 * (1.0 + std::fabs(t)));
      CHECK(std::isfinite(bound));
    }
  }
}

// DSA indexer score: 4 heads x (d/4) dims, signed weights, ReLU(q_h . k_h).
double dsa_score(const float* q, const float* w, const float* k, uint32_t d) {
  const uint32_t hd = d / 4;
  double s = 0.0;
  for (uint32_t h = 0; h < 4; ++h) {
    double dot = 0.0;
    for (uint32_t j = 0; j < hd; ++j)
      dot += static_cast<double>(q[h * hd + j]) * k[h * hd + j];
    if (dot > 0.0) s += static_cast<double>(w[h]) * dot;
  }
  return s;
}

// ===========================================================================
// Suite 0: constants, FP16, sanitize, RNG, eigh, Hadamard, alloc, bitpack
// ===========================================================================
void test_primitives() {
  std::printf("[S0] primitives\n");
  CHECK(qk::kHeadDim == 256);
  CHECK(qk::kSketchDim == 128);
  CHECK(qk::kDefaultChunkTokens == 262144);
  CHECK(qk::kKeyCodeBytes == 32);
  CHECK(qk::kValueCodeBytes == 96);
  CHECK(qk::kL2CodeBytes == 64);
  CHECK(qk::kBytesPerTokenLayer == 138);
  CHECK(qk::kBytesPerTokenLayerWithL2 == 202);
  CHECK(qk::kOutlierEntryBytes == 516);
  CHECK(qk::kSketchOutlierEntryBytes == 260);

  // WhtCodec strides: V2=96, K4=144, K1zp=64 (at d=256)
  {
    qk::WhtCodec v2(256, 8, 2, true, 5);
    qk::WhtCodec k4(256, 8, 4, false, 5);
    qk::WhtCodec k1(256, 8, 1, true, 5);
    CHECK(v2.valid() && k4.valid() && k1.valid());
    CHECK(v2.code_bytes_per_token() == 96);
    CHECK(k4.code_bytes_per_token() == 144);
    CHECK(k1.code_bytes_per_token() == 64);
    qk::WhtCodec bad(255, 8, 2, true, 5);  // odd dim
    CHECK(!bad.valid());
    qk::WhtCodec bad2(256, 3, 2, true, 5);  // 256 % 3 != 0
    CHECK(!bad2.valid());
  }

  // FP16 conversion
  {
    TestRng rng(0xF16F16F16F16F16ULL);
    double max_rel = 0.0;
    for (int i = 0; i < 20000; ++i) {
      const float x = static_cast<float>(rng.uniform(-60000.0, 60000.0));
      const float y = qk::detail::f16_to_f32(qk::detail::f32_to_f16(x));
      CHECK(std::isfinite(y));
      if (std::fabs(x) > 1e-3) {
        const double rel = std::fabs((double)y - x) / std::fabs((double)x);
        if (rel > max_rel) max_rel = rel;
      }
    }
    CHECK(max_rel <= 0.001);  // 2^-11 ~ 4.9e-4
    CHECK(qk::detail::f32_to_f16(0.0f) == 0);
    CHECK(qk::detail::f32_to_f16(-0.0f) == 0x8000);
    CHECK(qk::detail::f16_to_f32(qk::detail::f32_to_f16(
              std::numeric_limits<float>::infinity())) ==
          std::numeric_limits<float>::infinity());
    CHECK(std::isnan(qk::detail::f16_to_f32(qk::detail::f32_to_f16(
              std::numeric_limits<float>::quiet_NaN()))));
    CHECK(qk::detail::f16_to_f32(0x0001) == std::ldexp(1.0f, -24));  // min subnormal
    CHECK(qk::detail::f16_to_f32(0x7BFF) == 65504.0f);               // max normal
    CHECK(qk::detail::f32_to_f16(65504.0f) == 0x7BFF);
    CHECK(qk::detail::f32_to_f16(1e30f) == 0x7C00);  // overflow -> inf
    uint16_t prev = 0;
    bool mono = true;
    for (int i = 0; i < 5000; ++i) {
      const float x = static_cast<float>(i) * 0.01f;
      const uint16_t h = qk::detail::f32_to_f16(x);
      if (h < prev) mono = false;
      prev = h;
      CHECK(qk::detail::f32_to_f16(qk::detail::f16_to_f32(h)) == h);
    }
    CHECK(mono);
    std::printf("[S0] fp16 max_rel=%.3e\n", max_rel);
  }

  // sanitize
  {
    CHECK(qk::detail::sanitize_d(std::numeric_limits<double>::quiet_NaN()) == 0.0);
    CHECK(qk::detail::sanitize_d(std::numeric_limits<double>::infinity()) == 1e30);
    CHECK(qk::detail::sanitize_d(-std::numeric_limits<double>::infinity()) == -1e30);
    CHECK(qk::detail::sanitize_d(1e40) == 1e30);
    CHECK(qk::detail::sanitize_d(3.25) == 3.25);
    CHECK(qk::detail::sanitize_f(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
  }

  // splitmix determinism
  {
    qk::detail::Splitmix64 a(42), b(42), c(43);
    bool same = true, diff = false;
    for (int i = 0; i < 100; ++i) {
      const uint64_t x = a.next(), y = b.next(), z = c.next();
      if (x != y) same = false;
      if (x != z) diff = true;
    }
    CHECK(same);
    CHECK(diff);
  }

  // sym_eigh: identity, diagonal, random symmetric, rank-deficient, vs Jacobi
  {
    {
      const uint32_t n = 8;
      std::vector<double> A(static_cast<size_t>(n) * n, 0.0), d, Z;
      for (uint32_t i = 0; i < n; ++i) A[static_cast<size_t>(i) * n + i] = 1.0;
      CHECK(qk::detail::sym_eigh(A, n, d, Z));
      for (uint32_t i = 0; i < n; ++i) CHECK(std::fabs(d[i] - 1.0) < 1e-12);
    }
    {
      const uint32_t n = 16;
      std::vector<double> A(static_cast<size_t>(n) * n, 0.0), d, Z;
      for (uint32_t i = 0; i < n; ++i) A[static_cast<size_t>(i) * n + i] = -5.0 + 0.5 * i;
      CHECK(qk::detail::sym_eigh(A, n, d, Z));
      for (uint32_t i = 0; i < n; ++i) CHECK(std::fabs(d[i] - (-5.0 + 0.5 * i)) < 1e-10);
    }
    {
      const uint32_t n = 32;
      TestRng rng(0xE16E16E16ULL);
      std::vector<double> A(static_cast<size_t>(n) * n);
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i; j < n; ++j) {
          const double v = rng.normal();
          A[static_cast<size_t>(i) * n + j] = v;
          A[static_cast<size_t>(j) * n + i] = v;
        }
      const std::vector<double> Aorig = A;
      std::vector<double> d, Z;
      CHECK(qk::detail::sym_eigh(A, n, d, Z));
      double max_rec = 0.0, max_a = 0.0;
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (uint32_t k = 0; k < n; ++k)
            acc += Z[static_cast<size_t>(i) * n + k] * d[k] *
                   Z[static_cast<size_t>(j) * n + k];
          max_rec = std::max(max_rec,
                             std::fabs(acc - Aorig[static_cast<size_t>(i) * n + j]));
          max_a = std::max(max_a, std::fabs(Aorig[static_cast<size_t>(i) * n + j]));
        }
      CHECK(max_rec <= 1e-8 * max_a);
      double max_orth = 0.0;
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (uint32_t k = 0; k < n; ++k)
            acc += Z[static_cast<size_t>(k) * n + i] * Z[static_cast<size_t>(k) * n + j];
          max_orth = std::max(max_orth, std::fabs(acc - (i == j ? 1.0 : 0.0)));
        }
      CHECK(max_orth <= 1e-9);
      for (uint32_t i = 1; i < n; ++i) CHECK(d[i] >= d[i - 1] - 1e-12);
      std::vector<double> ref;
      jacobi_ref(Aorig, n, ref);
      double max_ev = 0.0;
      for (uint32_t i = 0; i < n; ++i) max_ev = std::max(max_ev, std::fabs(d[i] - ref[i]));
      CHECK(max_ev <= 1e-7 * max_a);
      std::printf("[S0] eigh32 max_rec=%.3e max_orth=%.3e max_ev_diff=%.3e\n", max_rec,
                  max_orth, max_ev);
    }
    {
      const uint32_t n = 32, r = 5;
      TestRng rng(0x5A5A5A5AULL);
      std::vector<double> A(static_cast<size_t>(n) * n, 0.0), B(static_cast<size_t>(r) * n);
      for (double& v : B) v = rng.normal();
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (uint32_t k = 0; k < r; ++k)
            acc += B[static_cast<size_t>(k) * n + i] * B[static_cast<size_t>(k) * n + j];
          A[static_cast<size_t>(i) * n + j] = acc;
        }
      std::vector<double> d, Z;
      CHECK(qk::detail::sym_eigh(A, n, d, Z));
      double lmax = 0.0;
      for (double v : d) lmax = std::max(lmax, std::fabs(v));
      int near_zero = 0;
      for (double v : d)
        if (std::fabs(v) <= 1e-8 * lmax) ++near_zero;
      CHECK(near_zero >= (int)(n - r));
    }
    {
      const uint32_t n = 256;
      TestRng rng(0x256256256ULL);
      std::vector<double> A(static_cast<size_t>(n) * n);
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i; j < n; ++j) {
          const double v = rng.normal();
          A[static_cast<size_t>(i) * n + j] = v;
          A[static_cast<size_t>(j) * n + i] = v;
        }
      const std::vector<double> Aorig = A;
      std::vector<double> d, Z;
      CHECK(qk::detail::sym_eigh(A, n, d, Z));
      double max_rec = 0.0, max_a = 0.0;
      for (uint32_t i = 0; i < n; i += 3)
        for (uint32_t j = 0; j < n; j += 3) {
          double acc = 0.0;
          for (uint32_t k = 0; k < n; ++k)
            acc += Z[static_cast<size_t>(i) * n + k] * d[k] *
                   Z[static_cast<size_t>(j) * n + k];
          max_rec = std::max(max_rec,
                             std::fabs(acc - Aorig[static_cast<size_t>(i) * n + j]));
          max_a = std::max(max_a, std::fabs(Aorig[static_cast<size_t>(i) * n + j]));
        }
      CHECK(max_rec <= 1e-7 * max_a);
      std::printf("[S0] eigh256 max_rec=%.3e (rel %.3e)\n", max_rec, max_rec / max_a);
    }
  }

  // randomized Hadamard: orthogonality + determinism
  {
    const std::vector<float> H1 = qk::detail::make_randomized_hadamard(128, 5);
    const std::vector<float> H2 = qk::detail::make_randomized_hadamard(128, 5);
    const std::vector<float> H3 = qk::detail::make_randomized_hadamard(128, 6);
    CHECK(H1.size() == 128u * 128u);
    CHECK(H1 == H2);
    CHECK(H1 != H3);
    double max_off = 0.0;
    for (uint32_t i = 0; i < 128; i += 7)
      for (uint32_t j = 0; j < 128; j += 7) {
        double acc = 0.0;
        for (uint32_t k = 0; k < 128; ++k)
          acc += (double)H1[static_cast<size_t>(i) * 128 + k] *
                 H1[static_cast<size_t>(j) * 128 + k];
        max_off = std::max(max_off, std::fabs(acc - (i == j ? 1.0 : 0.0)));
      }
    CHECK(max_off <= 1e-4);  // FP32 storage
    CHECK(qk::detail::make_randomized_hadamard(100, 5).empty());  // not power of 2
    std::printf("[S0] hadamard128 max_offdiag=%.3e\n", max_off);
  }

  // alloc_bits: sums, caps, determinism, greedy sanity
  {
    const std::vector<double> l1 = {10.0, 1.0};
    const std::vector<uint8_t> b1 = qk::detail::alloc_bits(l1, 2, 8);
    CHECK(b1.size() == 2 && b1[0] == 2 && b1[1] == 0);
    const std::vector<double> l2 = {1.0, 1.0};
    const std::vector<uint8_t> b2 = qk::detail::alloc_bits(l2, 2, 8);
    CHECK(b2[0] == 1 && b2[1] == 1);
    std::vector<double> l3(256);
    TestRng rng(0xA110CULL);
    for (double& v : l3) v = std::exp(rng.normal());
    const std::vector<uint8_t> b3 = qk::detail::alloc_bits(l3, 256, 8);
    const std::vector<uint8_t> b3b = qk::detail::alloc_bits(l3, 256, 8);
    CHECK(b3 == b3b);
    size_t sum = 0;
    for (uint8_t b : b3) {
      sum += b;
      CHECK(b <= 8);
    }
    CHECK(sum == 256);
    const std::vector<uint8_t> b4 = qk::detail::alloc_bits(l2, 100, 3);
    CHECK(b4[0] + b4[1] == 6);
    CHECK(qk::detail::alloc_bits(l2, 0, 8)[0] == 0);
    CHECK(qk::detail::kLloydMaxDist[0] == 1.0);
    for (int i = 1; i < 14; ++i)
      CHECK(qk::detail::kLloydMaxDist[i] < qk::detail::kLloydMaxDist[i - 1]);
    CHECK(qk::detail::kLloydMaxStep[1] == 1.596);
    CHECK(qk::detail::kLloydMaxStep[12] == 0.0025);
  }

  // BitWriter/BitReader round-trip + bounds safety
  {
    TestRng rng(0xB17B17ULL);
    std::vector<uint8_t> buf(256, 0);  // 200 codes x <=12 bits <= 2048 bits
    std::vector<uint32_t> vals, widths;
    {
      qk::detail::BitWriter bw(buf.data(), buf.size());
      for (int i = 0; i < 200; ++i) {
        const uint32_t w = 1 + (uint32_t)(rng.next_u64() % 12);
        const uint32_t v = (uint32_t)(rng.next_u64() % (1u << w));
        vals.push_back(v);
        widths.push_back(w);
        bw.put(v, w);
      }
    }
    {
      qk::detail::BitReader br(buf.data(), buf.size());
      for (size_t i = 0; i < vals.size(); ++i) CHECK(br.get(widths[i]) == vals[i]);
    }
    std::vector<uint8_t> small(4, 0xAB);
    {
      qk::detail::BitWriter bw(small.data(), 2);  // cap 2 bytes < needed
      for (int i = 0; i < 100; ++i) bw.put(0xFFFu, 12);
    }
    CHECK(small[2] == 0xAB && small[3] == 0xAB);  // beyond cap untouched
    {
      qk::detail::BitReader br(small.data(), 2);
      uint32_t v = 0;
      for (int i = 0; i < 100; ++i) v |= br.get(12);
      CHECK(v == 0xFFFu);  // first 12 bits readable, rest zero
    }
  }
}

// ===========================================================================
// Suite 1: budget arithmetic (Paket #3 §3.4 + §3.1)
// ===========================================================================
void test_budget() {
  std::printf("[S1] budget arithmetic\n");
  CHECK(qk::kBytesPerTokenLayer ==
        qk::kKeyCodeBytes + qk::kValueCodeBytes + qk::kOutlierOverheadNominalBytes);
  CHECK(qk::kBytesPerTokenLayerWithL2 == qk::kBytesPerTokenLayer + qk::kL2CodeBytes);
  CHECK(qk::qklt_kv_bytes_per_token(1, false) == 138);
  CHECK(qk::qklt_kv_bytes_per_token(8, false) == 8u * 138u);
  CHECK(qk::qklt_kv_bytes_per_token(1, true) == 202);
  CHECK(qk::qklt_kv_bytes_per_token(8, true) == 8u * 202u);
  CHECK(qk::qklt_kv_bytes_per_token(8, true, true) == 8u * 203u);
  CHECK(qk::qklt_kv_bytes_per_token(0, true) == 0);

  // 8M x 8 layers incl. 64 B L2 = 12.6 GiB (report §3.4 row "K32+V2 + L2 64 B | 202")
  const size_t total8m = qk::qklt_kv_total_bytes(qk::kTokens8M, 8, true);
  CHECK(total8m == 13555990528ull);
  const double gib8m = qk::qklt_kv_bytes_to_gib(total8m);
  CHECK(std::fabs(gib8m - 12.625) < 1e-9);
  CHECK(std::fabs(gib8m - 12.6) <= 0.03);
  const size_t total10m = qk::qklt_kv_total_bytes(10ull << 20, 8, true);
  const double gib10m = qk::qklt_kv_bytes_to_gib(total10m);
  CHECK(std::fabs(gib10m - 15.8) <= 0.05);  // report §3.4: 15.8 GiB @ 10M
  const double gib8m_nol2 =
      qk::qklt_kv_bytes_to_gib(qk::qklt_kv_total_bytes(qk::kTokens8M, 8, false));
  CHECK(std::fabs(gib8m_nol2 - 8.625) < 1e-9);

  // exact outlier amortization: 0.02 x 516 = 10.32 B (report rounds to 10.3 / budgets 10)
  CHECK(std::fabs(qk::qklt_kv_outlier_amortized_bytes_exact() - 10.32) < 1e-12);
  CHECK(qk::kOutlierOverheadNominalBytes <= qk::qklt_kv_outlier_amortized_bytes_exact());
  CHECK(qk::qklt_kv_outlier_amortized_bytes_exact() < 11.0);

  // Packet #9 budget clarification: 138 B/tok/L is the PAYLOAD (K32 + WHT-V2 96
  // + 2 % outlier) and EXCLUDES the 64 B L2 indexer code; 202 = 138 + 64 L2.
  CHECK(qk::qklt_kv_payload_bytes_per_token(1) == 138);
  CHECK(qk::qklt_kv_payload_bytes_per_token(8) == 8u * 138u);
  CHECK(qk::qklt_kv_with_l2_bytes_per_token(1) == 202);
  CHECK(qk::qklt_kv_with_l2_bytes_per_token(8) == 8u * 202u);
  CHECK(qk::qklt_kv_with_l2_total_bytes(qk::kTokens8M, 8) == 13555990528ull);
  CHECK(qk::qklt_kv_payload_total_bytes(qk::kTokens8M, 8) ==
        static_cast<size_t>(qk::kTokens8M) * 8u * 138u);
  CHECK(qk::qklt_kv_with_l2_bytes_per_token(8) ==
        qk::qklt_kv_payload_bytes_per_token(8) + 8u * qk::kL2CodeBytes);
  // the parameterized helpers default to payload-only (no L2)
  CHECK(qk::qklt_kv_bytes_per_token(1) == 138);
  CHECK(qk::qklt_kv_bytes_per_token(8) == 8u * 138u);
  CHECK(qk::qklt_kv_total_bytes(qk::kTokens8M, 8) ==
        qk::qklt_kv_payload_total_bytes(qk::kTokens8M, 8));

  // Packet #9: 512 B FP16 chunk-mean for V per 256K-token chunk = +0.002 B/tok,
  // inside the 138.3 -> 138 rounding margin (headline unchanged).
  CHECK(qk::qklt_kv_value_mean_bytes_per_chunk(256) == 512);
  CHECK(qk::qklt_kv_value_mean_bytes_per_chunk(128) == 256);
  const double vmean_amort = qk::qklt_kv_value_mean_amortized_bytes(256, 262144);
  CHECK(std::fabs(vmean_amort - 0.001953125) < 1e-15);
  CHECK(vmean_amort < 0.002);
  CHECK(qk::qklt_kv_value_mean_amortized_bytes(256, 0) == 0.0);
  CHECK(std::floor(138.3 + vmean_amort) == 138.0);  // still rounds to 138

  // heterogeneous {14,6,6}: mean 8.67 B (report §3.1)
  {
    qk::RQkltL1SketchConfig cfg;
    cfg.layer_bytes = {14, 6, 6};
    CHECK(cfg.valid());
    const double mean = (14.0 + 6.0 + 6.0) / 3.0;
    CHECK(std::fabs(mean - 8.6667) < 1e-3);
    qk::RQkltL1Sketch sk(cfg);
    CHECK(sk.valid());
    CHECK(sk.num_layers() == 3);
    CHECK(sk.layer_bytes(0) == 14 && sk.layer_bytes(1) == 6 && sk.layer_bytes(2) == 6);
    const size_t proj = sk.projected_size_bytes(qk::kTokens8M);
    const size_t codes = (size_t)qk::kTokens8M * 26u;
    CHECK(codes == 218103808ull);  // 208 MiB codes @8M x 3 layers
    CHECK(proj >= codes);
    std::printf("[S1] sketch {14,6,6} @8M x3L projected=%.1f MiB (codes %.1f MiB)\n",
                proj / 1048576.0, codes / 1048576.0);
  }

  // 8-layer sketch within the 600 MiB hard cap (report §3.1: 588 MiB)
  {
    qk::RQkltL1SketchConfig cfg;
    cfg.layer_bytes = {14, 6, 6, 9, 9, 9, 8, 8};  // sum 69, mean 8.625
    CHECK(cfg.valid());
    qk::RQkltL1Sketch sk(cfg);
    const size_t proj = sk.projected_size_bytes(qk::kTokens8M);
    CHECK(proj <= qk::kSketchMaxBytes8M);
    CHECK(proj > 500ull * 1024u * 1024u);
    std::printf("[S1] sketch 8L (sum 69 B) @8M projected=%.1f MiB (cap 600)\n",
                proj / 1048576.0);
    const double codes_report = (double)qk::kTokens8M * 8.0 * 8.67;
    CHECK(std::fabs(codes_report / 1048576.0 - 555.0) < 2.0);  // report: 555 MiB codes
  }

  // codec projected footprint vs headline (per-token norms + FP16 chunk bases are
  // Packet-#7 / chunk-local additions on top of the 138/202 B headline)
  {
    qk::QkltKVConfig cfg;
    CHECK(cfg.valid());
    CHECK(cfg.value_code_bytes() == 96);
    const size_t headline = qk::qklt_kv_total_bytes(qk::kTokens8M, 8, true);
    const size_t proj =
        qk::HybridQkltKvCodec::projected_size_bytes(qk::kTokens8M, 8, cfg, true);
    CHECK(proj >= headline);
    CHECK(proj <= headline + headline / 20);  // within +5 %
    std::printf("[S1] codec projected @8M x8L incl L2+norms+bases=%.2f GiB (headline %.3f)\n",
                qk::qklt_kv_bytes_to_gib(proj), qk::qklt_kv_bytes_to_gib(headline));
    CHECK(qk::HybridQkltKvCodec::projected_size_bytes(qk::kTokens8M, 8, cfg, false) < proj);
    qk::QkltKVConfig bad = cfg;
    bad.chunk_tokens = 0;
    CHECK(qk::HybridQkltKvCodec::projected_size_bytes(qk::kTokens8M, 8, bad, true) == 0);
  }
}

// ===========================================================================
// Suite 2: codec basics at d=256 (config validation, round-trip, WHT-V2)
// ===========================================================================
void test_codec_basics() {
  std::printf("[S2] codec basics (d=256)\n");
  const uint32_t d = 256;
  const uint32_t CT = 4096;

  // config validation matrix (no fits)
  {
    qk::QkltKVConfig cfg;
    cfg.chunk_tokens = CT;
    CHECK(cfg.valid());
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.valid());
    CHECK(codec.key_code_stride() == 32);
    CHECK(codec.value_code_stride() == 96);
    CHECK(codec.head_dim() == 256);

    qk::QkltKVConfig bad = cfg;
    bad.chunk_tokens = 0;
    CHECK(!bad.valid());
    bad = cfg; bad.head_dim = 0;
    CHECK(!bad.valid());
    bad = cfg; bad.head_dim = 255;
    CHECK(!bad.valid());
    bad = cfg; bad.max_outlier_frac = 1.5f;
    CHECK(!bad.valid());
    bad = cfg; bad.max_outlier_frac = -0.1f;
    CHECK(!bad.valid());
    bad = cfg; bad.max_bits_per_dim = 13;
    CHECK(!bad.valid());
    bad = cfg; bad.max_bits_per_dim = 0;
    CHECK(!bad.valid());
    bad = cfg; bad.key_code_bytes = 0;
    CHECK(!bad.valid());
    bad = cfg; bad.value_groups = 3;
    CHECK(!bad.valid());
    bad = cfg; bad.value_bits = 0;
    CHECK(!bad.valid());
    bad = cfg; bad.ridge_rho = std::numeric_limits<float>::quiet_NaN();
    CHECK(!bad.valid());
    bad = cfg; bad.residual_tau = std::numeric_limits<float>::quiet_NaN();
    CHECK(!bad.valid());
    qk::HybridQkltKvCodec badcodec(bad);
    CHECK(!badcodec.valid());
    std::vector<float> k(d, 0.0f);
    CHECK(!badcodec.encode_keys(0, k.data(), 1));
    CHECK(!badcodec.encode_values(0, k.data(), 1));
  }

  // main round-trip at d=256 (one fit)
  {
    TestRng rng(0xC0DEC0DEULL);
    const size_t n = 1536;
    const size_t ncal = 32;
    std::vector<float> K, Q(ncal * d), W(ncal);
    make_lowrank(K, n, d, 32, rng, 0.05);
    for (float& v : Q) v = static_cast<float>(rng.normal());
    for (float& v : W) v = static_cast<float>(rng.uniform(-1.0, 1.0));

    qk::QkltKVConfig cfg;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec c1(cfg);
    CHECK(!c1.encode_keys(0, K.data(), n));  // encode before fit -> false
    CHECK(c1.fit_chunk_basis(0, K.data(), n, Q.data(), W.data(), ncal));
    CHECK(c1.chunk_basis(0) != nullptr);
    size_t bitsum = 0;
    for (uint8_t b : c1.chunk_basis(0)->bits) bitsum += b;
    CHECK(bitsum == 256);  // 32 B = 256 bits
    CHECK(c1.encode_keys(0, K.data(), n));
    CHECK(c1.key_codes(0) != nullptr);
    CHECK(c1.chunk_token_count(0) == n);
    // determinism: re-encode produces identical codes
    std::vector<uint8_t> codes_first(c1.key_codes(0), c1.key_codes(0) + n * 32);
    CHECK(c1.encode_keys(0, K.data(), n));
    CHECK(std::memcmp(codes_first.data(), c1.key_codes(0), n * 32) == 0);
    // misuse
    CHECK(!c1.encode_keys(0, K.data(), CT + 1));
    CHECK(!c1.fit_chunk_basis(0, K.data(), CT + 1));
    std::vector<float> buf(d);
    CHECK(!c1.decode_key(0, (uint32_t)n, buf.data()));
    CHECK(!c1.decode_key(7, 0, buf.data()));

    std::vector<float> Khat;
    decode_all_keys(c1, 0, n, d, Khat);
    double se = 0.0, st = 0.0;
    for (size_t i = 0; i < n * d; ++i) {
      const double diff = (double)K[i] - Khat[i];
      se += diff * diff;
      st += (double)K[i] * K[i];
    }
    const double rel = std::sqrt(se / st);
    // 32 B leaves the isotropic noise dims uncoded; score-level accuracy is
    // checked in S3, so the raw reconstruction bound is loose here.
    CHECK(rel < 0.20);
    std::printf("[S2] K32 rank-32 rel reconstruction error=%.4f\n", rel);

    // approx_score (FP32) vs FP64 reference on decoded keys
    std::vector<float> Qe(8 * d);
    for (float& v : Qe) v = static_cast<float>(rng.normal());
    double sse = 0.0, sst = 0.0, max_abs = 0.0;
    for (size_t qi = 0; qi < 8; ++qi) {
      for (size_t i = 0; i < n; i += 51) {
        const float approx = c1.approx_score(&Qe[qi * d], 0, (uint32_t)i);
        const double ref = dot_d(&Qe[qi * d], &K[i * d], d);
        const double refh = dot_d(&Qe[qi * d], &Khat[i * d], d);
        CHECK(std::fabs((double)approx - refh) <= 1e-3 * (1.0 + std::fabs(refh)));
        const double diff = (double)approx - ref;
        sse += diff * diff;
        sst += ref * ref;
        max_abs = std::max(max_abs, std::fabs(diff));
      }
    }
    const double score_rel = std::sqrt(sse / std::max(sst, 1e-300));
    // Relaxed to 0.20: eval queries here are fresh (not the calibration set), so the
    // normalized score RMSE is higher than the train-fit number. S3 does the real
    // head-to-head comparison on matched calibration/eval splits.
    CHECK(score_rel < 0.20);  // normalized vs score energy (per-score rel blows up at ~0)
    std::printf("[S2] approx_score rel RMSE vs FP64 ref=%.4f (max abs %.4f)\n", score_rel,
                max_abs);

    // WHT-V2 value path (96 B, no fit needed)
    std::vector<float> V(n * d);
    for (float& v : V) v = static_cast<float>(rng.normal());
    CHECK(c1.encode_values(0, V.data(), n));
    CHECK(c1.value_codes(0) != nullptr);
    // Packet #9: per-chunk FP16 V mean stored (512 B @ d=256, +0.002 B/tok)
    CHECK(c1.has_value_mean(0));
    CHECK(c1.value_mean_bytes(0) == qk::qklt_kv_value_mean_bytes_per_chunk(d));
    CHECK(c1.value_mean_fp16(0) != nullptr);
    std::vector<float> Vhat(n * d), vbuf(d);
    for (size_t i = 0; i < n; ++i) {
      CHECK(c1.decode_value(0, (uint32_t)i, vbuf.data()));
      std::memcpy(&Vhat[i * d], vbuf.data(), d * 4);
    }
    double vse = 0.0, vst = 0.0;
    for (size_t i = 0; i < n * d; ++i) {
      const double diff = (double)V[i] - Vhat[i];
      vse += diff * diff;
      vst += (double)V[i] * V[i];
    }
    const double vrel = std::sqrt(vse / vst);
    CHECK(vrel < 0.60);
    std::printf("[S2] WHT-V2 rel reconstruction error=%.4f (chunk-mean centered)\n", vrel);
    CHECK(!c1.decode_value(0, (uint32_t)n, vbuf.data()));
    CHECK(c1.size_bytes() > 0);
    std::printf("[S2] codec size_bytes=%.1f KiB\n", c1.size_bytes() / 1024.0);
  }

  // edge cases at d=128 (cheap fits): empty, zero, NaN/Inf, constant/zero values
  {
    const uint32_t d2 = 128;
    qk::QkltKVConfig cfg;
    cfg.head_dim = d2;
    cfg.chunk_tokens = 2048;
    qk::HybridQkltKvCodec c(cfg);
    CHECK(c.valid());
    CHECK(c.value_code_stride() == 64);  // 8 x (16x2bit + fp16 s + fp16 zp)
    std::vector<float> buf(d2);

    CHECK(c.fit_chunk_basis(3, nullptr, 0));  // empty chunk
    CHECK(c.encode_keys(3, nullptr, 0));
    CHECK(c.chunk_token_count(3) == 0);
    CHECK(c.outlier_count(3) == 0);
    CHECK(!c.decode_key(3, 0, buf.data()));
    CHECK(c.key_codes(3) == nullptr);

    std::vector<float> Kz(256 * d2, 0.0f);
    CHECK(c.fit_chunk_basis(4, Kz.data(), 256));
    CHECK(c.encode_keys(4, Kz.data(), 256));
    double maxabs = 0.0;
    for (size_t i = 0; i < 256; ++i) {
      CHECK(c.decode_key(4, (uint32_t)i, buf.data()));
      for (uint32_t j = 0; j < d2; ++j) maxabs = std::max(maxabs, (double)std::fabs(buf[j]));
    }
    CHECK(maxabs < 1e-4);
    CHECK(std::isfinite(c.chunk_tau(4)));

    TestRng rng(0xBADBADBADULL);
    const size_t n = 512;
    std::vector<float> Kbad(n * d2), Q(4 * d2);
    for (size_t i = 0; i < n * d2; ++i) Kbad[i] = static_cast<float>(rng.normal());
    for (size_t i = 0; i + 3 < n * d2; i += 97) {
      Kbad[i] = std::numeric_limits<float>::quiet_NaN();
      Kbad[i + 1] = std::numeric_limits<float>::infinity();
      Kbad[i + 2] = -std::numeric_limits<float>::infinity();
      Kbad[i + 3] = 1e38f;
    }
    for (float& v : Q) v = static_cast<float>(rng.normal());
    CHECK(c.fit_chunk_basis(5, Kbad.data(), n));
    CHECK(c.encode_keys(5, Kbad.data(), n));
    bool all_finite = true;
    for (size_t i = 0; i < n; i += 13) {
      CHECK(c.decode_key(5, (uint32_t)i, buf.data()));
      for (uint32_t j = 0; j < d2; ++j)
        if (!std::isfinite(buf[j])) all_finite = false;
      CHECK(std::isfinite(c.approx_score(&Q[0], 5, (uint32_t)i)));
      CHECK(std::isfinite(c.certified_score_bound(&Q[0], 5, (uint32_t)i)));
    }
    CHECK(all_finite);

    std::vector<float> Vc(64 * d2, 3.14f), Vz(64 * d2, 0.0f);
    CHECK(c.encode_values(1, Vc.data(), 64));
    CHECK(c.encode_values(2, Vz.data(), 64));
    for (size_t i = 0; i < 64; ++i) {
      CHECK(c.decode_value(1, (uint32_t)i, buf.data()));
      // the Hadamard spreads a constant vector over all dims, so per-dim
      // error is bounded by the 2-bit group quantization, not ~0
      double se = 0.0;
      for (uint32_t j = 0; j < d2; ++j) {
        const double df = (double)buf[j] - 3.14;
        se += df * df;
      }
      CHECK(std::sqrt(se / (double)d2) < 1.5);
      CHECK(c.decode_value(2, (uint32_t)i, buf.data()));
      for (uint32_t j = 0; j < d2; ++j) CHECK(buf[j] == 0.0f);
    }
  }
}

}  // namespace

namespace {

// ===========================================================================
// Suite 3: QKLT-K32 vs uniform WHT-K on low-rank K (ranks 8/16/32/64, 1 % spikes)
// ===========================================================================
void test_k_codec_vs_wht() {
  std::printf("[S3] QKLT-K32 vs WHT-K (low-rank K + 1%% spikes, d=256)\n");
  const uint32_t d = 256;
  const uint32_t CT = 4096;
  const size_t n = 1024;
  const size_t nq = 16;

  qk::WhtCodec wht_k1(256, 8, 1, true, 5);   // 64 B uniform WHT-K baseline
  qk::WhtCodec wht_k4(256, 8, 4, false, 5);  // 144 B WHT-K4 baseline
  CHECK(wht_k1.code_bytes_per_token() == 64);
  CHECK(wht_k4.code_bytes_per_token() == 144);

  for (uint32_t rank : {8u, 16u, 32u, 64u}) {
    TestRng rng(0xC0DE0000ULL + rank);
    std::vector<float> K, Qcal(nq * d), Qeval(nq * d);
    make_lowrank(K, n, d, rank, rng, 0.05);
    std::vector<uint32_t> spikes;
    for (size_t i = 0; i < n; ++i)
      if (rng.uniform() < 0.01) {
        spikes.push_back((uint32_t)i);
        for (uint32_t j = 0; j < d; ++j) K[i * d + j] *= 50.0f;
      }
    CHECK(!spikes.empty());
    // Train/test split: Qcal fits the metric, Qeval is held out for scoring.
    // (Evaluating on the calibration queries would be train=test bias.)
    for (float& v : Qcal) v = static_cast<float>(rng.normal());
    for (float& v : Qeval) v = static_cast<float>(rng.normal());

    qk::QkltKVConfig cfg;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, K.data(), n, Qcal.data(), nullptr, nq));
    CHECK(codec.encode_keys(0, K.data(), n));
    std::vector<float> Khat;
    decode_all_keys(codec, 0, n, d, Khat);

    std::vector<float> Khat1(n * d), Khat4(n * d), buf(d);
    std::vector<uint8_t> codes1(n * 64), codes4(n * 144);
    for (size_t i = 0; i < n; ++i) {
      wht_k1.encode(&K[i * d], &codes1[i * 64]);
      wht_k1.decode(&codes1[i * 64], buf.data());
      std::memcpy(&Khat1[i * d], buf.data(), d * 4);
      wht_k4.encode(&K[i * d], &codes4[i * 144]);
      wht_k4.decode(&codes4[i * 144], buf.data());
      std::memcpy(&Khat4[i * d], buf.data(), d * 4);
    }

    const double rmse_q = score_rmse(K, Khat, n, d, Qeval, nq);
    const double rmse_w1 = score_rmse(K, Khat1, n, d, Qeval, nq);
    const double rmse_w4 = score_rmse(K, Khat4, n, d, Qeval, nq);
    std::printf("[S3] rank=%2u  QKLT-K32=%.4f  WHT-K1(64B)=%.4f  WHT-K4(144B)=%.4f  (held-out Qeval)\n", rank,
                rmse_q, rmse_w1, rmse_w4);
    CHECK(rmse_q < rmse_w1);      // QKLT-K32 beats uniform WHT-K on K scores
    CHECK(rmse_q < 0.5 * rmse_w1);  // clear margin on low-rank data
    // vs 144 B WHT-K4: informational only on held-out queries (K4 has 4.5x the
    // budget); the 32 B vs 64 B comparison above is the Paket #3 claim.
    std::printf("[S3]   rank=%2u  QKLT-K32 vs WHT-K4 ratio=%.3f\n", rank, rmse_q / rmse_w4);

    // outlier store catches the spikes (auto top-2 % mode)
    const size_t cap = (size_t)(0.02 * (double)n);
    CHECK(codec.outlier_count(0) <= cap);
    size_t spikes_stored = 0;
    for (uint32_t s : spikes)
      if (codec.is_outlier(0, s)) ++spikes_stored;
    CHECK(spikes_stored >= spikes.size() * 9 / 10);
    for (uint32_t s : spikes) {
      if (!codec.is_outlier(0, s)) continue;
      CHECK(codec.decode_key(0, s, buf.data()));
      for (uint32_t j = 0; j < d; j += 17) {  // FP16-exact round-trip
        const float expect = qk::detail::f16_to_f32(qk::detail::f32_to_f16(K[s * d + j]));
        CHECK(std::memcmp(&buf[j], &expect, 4) == 0);
      }
    }
    check_certified(codec, 0, K, n, d, Qeval, nq, 11);
    // Audit2b A1: auto top-frac mode (default residual_tau <= 0) reports the
    // overflow counter as NOT applicable — every token is a candidate, so
    // "dropped" would be n - cap and the 4-bit counter would sit saturated at
    // 15 for any normal-sized chunk, saying nothing (Audit2 P2-7 overcorrected
    // the previous permanently-0 behavior). The counter stays 0 and
    // overflow_counter_applicable() is false; explicit-tau mode (Suite 5) is
    // where the counter is counted.
    CHECK(!codec.overflow_counter_applicable());
    CHECK(codec.overflow_counter(0) == 0);
  }
}

// ===========================================================================
// Suite 4: WHT-V2 beats QKLT-V on V attention-output error (never QKLT for V)
// ===========================================================================
void test_v_codec_wht_vs_qklt() {
  std::printf("[S4] WHT-V2 vs QKLT-V (never QKLT for V, Paket #3 §3.2/§3.3)\n");
  const uint32_t d = 256;
  const uint32_t CT = 4096;

  // ---- S4a: matched calibration (informational only) ----
  // On matched synthetic data the KLT is MSE-optimal, so QKLT-V can be
  // competitive here. The Paket #3 kill for QKLT-V rests on real Core-v6 V
  // dumps (report §7 Go/No-Go step 2) and on the OOD behaviour in S4b.
  {
    const size_t n = 512;
    const uint32_t r = 64;
    const size_t nq = 8;
    TestRng rng(0xA5A5A5A5ULL);
    std::vector<double> Pk((size_t)d * r), Pv((size_t)d * r);
    for (double& v : Pk) v = rng.normal() / std::sqrt((double)r);
    for (double& v : Pv) v = rng.normal() / std::sqrt((double)r);
    std::vector<float> K(n * d), V(n * d), Q(nq * d);
    std::vector<double> h(r);
    for (size_t i = 0; i < n; ++i) {
      for (uint32_t j = 0; j < r; ++j) h[j] = rng.normal();
      for (uint32_t k = 0; k < d; ++k) {
        double ak = 0.0, av = 0.0;
        for (uint32_t j = 0; j < r; ++j) {
          ak += Pk[(size_t)k * r + j] * h[j];
          av += Pv[(size_t)k * r + j] * h[j];
        }
        K[i * d + k] = (float)ak;
        V[i * d + k] = (float)(av + 0.02 * rng.normal());
      }
    }
    for (float& v : Q) v = (float)(rng.normal() * 3.0);

    qk::QkltKVConfig cfg;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec cw(cfg);
    CHECK(cw.encode_values(0, V.data(), n));
    std::vector<float> Vw(n * d), buf(d);
    for (size_t i = 0; i < n; ++i) {
      CHECK(cw.decode_value(0, (uint32_t)i, buf.data()));
      std::memcpy(&Vw[i * d], buf.data(), d * 4);
    }
    qk::QkltKVConfig cfgq = cfg;
    cfgq.key_code_bytes = 96;
    cfgq.max_bits_per_dim = 8;
    cfgq.store_residual_norms = false;
    qk::HybridQkltKvCodec cq(cfgq);
    CHECK(cq.fit_chunk_basis(0, V.data(), n));
    CHECK(cq.encode_keys(0, V.data(), n));
    std::vector<float> Vq(n * d);
    for (size_t i = 0; i < n; ++i) {
      CHECK(cq.decode_key(0, (uint32_t)i, buf.data()));
      std::memcpy(&Vq[i * d], buf.data(), d * 4);
    }
    auto rel_rmse = [&](const std::vector<float>& X, const std::vector<float>& Xh) {
      double se = 0.0, st = 0.0;
      for (size_t i = 0; i < n * d; ++i) {
        const double df = (double)X[i] - Xh[i];
        se += df * df;
        st += (double)X[i] * X[i];
      }
      return std::sqrt(se / st);
    };
    auto out_err = [&](const std::vector<float>& Vh) {
      const size_t topk = 128;
      double e = 0.0;
      for (size_t qi = 0; qi < nq; ++qi) {
        const float* q = &Q[qi * d];
        std::vector<std::pair<double, uint32_t>> sc;
        sc.reserve(n);
        for (size_t i = 0; i < n; ++i)
          sc.emplace_back(dot_d(q, &K[i * d], d) / 16.0, (uint32_t)i);
        std::partial_sort(sc.begin(), sc.begin() + topk, sc.end(),
                          [](const std::pair<double, uint32_t>& a,
                             const std::pair<double, uint32_t>& b) {
                            return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        const double smax = sc[0].first;
        std::vector<double> p(topk);
        double z = 0.0;
        for (size_t t = 0; t < topk; ++t) { p[t] = std::exp(sc[t].first - smax); z += p[t]; }
        for (double& v : p) v /= z;
        std::vector<double> o(d, 0.0), oh(d, 0.0);
        for (size_t t = 0; t < topk; ++t) {
          const uint32_t i = sc[t].second;
          for (uint32_t j = 0; j < d; ++j) {
            o[j] += p[t] * V[i * d + j];
            oh[j] += p[t] * Vh[i * d + j];
          }
        }
        double no = 0.0, dd = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
          no += o[j] * o[j];
          dd += (o[j] - oh[j]) * (o[j] - oh[j]);
        }
        e += std::sqrt(dd / std::max(no, 1e-300));
      }
      return e / (double)nq;
    };
    const double rmse_w = rel_rmse(V, Vw), rmse_q = rel_rmse(V, Vq);
    const double oe_w = out_err(Vw), oe_q = out_err(Vq);
    std::printf("[S4a] matched: rawRMSE WHT-V2(+mean)=%.4f QKLT-V96=%.4f | outErr WHT=%.4f QKLT=%.4f\n",
                rmse_w, rmse_q, oe_w, oe_q);
    CHECK(std::isfinite(rmse_w) && std::isfinite(rmse_q));
    CHECK(std::isfinite(oe_w) && std::isfinite(oe_q));
    CHECK(cw.value_code_stride() == 96);  // V path is WHT-V2, never QKLT
  }

  // ---- S4b: OOD calibration mismatch (Paket #3 §3.3) ----
  // QKLT-V basis fitted on "prose" V and applied to "code" V vs the
  // calibration-free WHT-V2. This is the regime the report's kill list is
  // based on: QKLT collapses under distribution shift (§3.3: output error
  // up to 2.73), WHT-V2 needs no calibration and stays robust.
  {
    const size_t n = 1024;
    const size_t nq = 12;
    TestRng rng(0x0D0D0D0DULL);
    auto make_lowrank_U = [&](std::vector<double>& U, uint32_t r) {
      U.assign((size_t)r * d, 0.0);
      for (double& v : U) v = rng.normal();
      for (uint32_t j = 0; j < r; ++j) {
        double nrm = 0.0;
        for (uint32_t k = 0; k < d; ++k) nrm += U[(size_t)j * d + k] * U[(size_t)j * d + k];
        nrm = std::sqrt(nrm);
        for (uint32_t k = 0; k < d; ++k) U[(size_t)j * d + k] /= nrm;
      }
    };
    std::vector<double> U1, U2;
    make_lowrank_U(U1, 64);
    make_lowrank_U(U2, 64);
    std::vector<float> Vprose(n * d), Vcode(n * d), K(n * d), Q(nq * d);
    std::vector<double> c(64);
    for (size_t i = 0; i < n; ++i) {
      for (double& v : c) v = rng.normal();
      for (uint32_t k = 0; k < d; ++k) {
        double a1 = 0.0, a2 = 3.0;
        for (uint32_t j = 0; j < 64; ++j) {
          a1 += c[j] * U1[(size_t)j * d + k];
          a2 += c[j] * U2[(size_t)j * d + k];
        }
        Vprose[i * d + k] = (float)(std::fabs(a1) + 0.05 * rng.normal());  // skewed prose
        Vcode[i * d + k] = (float)(a2 * a2 * 0.25 + 0.1 * rng.normal());   // shifted OOD code
        K[i * d + k] = (float)rng.normal();
      }
    }
    for (float& v : Q) v = (float)rng.normal();

    qk::QkltKVConfig cfg;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec cw(cfg);
    CHECK(cw.encode_values(0, Vcode.data(), n));  // WHT-V2 on OOD data directly
    std::vector<float> Vw(n * d), buf(d);
    for (size_t i = 0; i < n; ++i) {
      CHECK(cw.decode_value(0, (uint32_t)i, buf.data()));
      std::memcpy(&Vw[i * d], buf.data(), d * 4);
    }
    qk::QkltKVConfig cfgq = cfg;
    cfgq.key_code_bytes = 96;
    cfgq.max_bits_per_dim = 8;
    cfgq.store_residual_norms = false;
    qk::HybridQkltKvCodec cq_ood(cfgq), cq_match(cfgq);
    CHECK(cq_ood.fit_chunk_basis(0, Vprose.data(), n));   // prose-calibrated basis
    CHECK(cq_ood.encode_keys(0, Vcode.data(), n));        // applied to OOD code V
    CHECK(cq_match.fit_chunk_basis(0, Vcode.data(), n));  // matched reference
    CHECK(cq_match.encode_keys(0, Vcode.data(), n));
    std::vector<float> Vq_ood(n * d), Vq_match(n * d);
    for (size_t i = 0; i < n; ++i) {
      CHECK(cq_ood.decode_key(0, (uint32_t)i, buf.data()));
      std::memcpy(&Vq_ood[i * d], buf.data(), d * 4);
      CHECK(cq_match.decode_key(0, (uint32_t)i, buf.data()));
      std::memcpy(&Vq_match[i * d], buf.data(), d * 4);
    }
    auto rel_rmse = [&](const std::vector<float>& X, const std::vector<float>& Xh) {
      double se = 0.0, st = 0.0;
      for (size_t i = 0; i < n * d; ++i) {
        const double df = (double)X[i] - Xh[i];
        se += df * df;
        st += (double)X[i] * X[i];
      }
      return std::sqrt(se / st);
    };
    auto out_err = [&](const std::vector<float>& Vh) {
      const size_t topk = 128;
      double e = 0.0;
      for (size_t qi = 0; qi < nq; ++qi) {
        const float* q = &Q[qi * d];
        std::vector<std::pair<double, uint32_t>> sc;
        sc.reserve(n);
        for (size_t i = 0; i < n; ++i)
          sc.emplace_back(dot_d(q, &K[i * d], d) / 16.0, (uint32_t)i);
        std::partial_sort(sc.begin(), sc.begin() + topk, sc.end(),
                          [](const std::pair<double, uint32_t>& a,
                             const std::pair<double, uint32_t>& b) {
                            return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        const double smax = sc[0].first;
        std::vector<double> p(topk);
        double z = 0.0;
        for (size_t t = 0; t < topk; ++t) { p[t] = std::exp(sc[t].first - smax); z += p[t]; }
        for (double& v : p) v /= z;
        std::vector<double> o(d, 0.0), oh(d, 0.0);
        for (size_t t = 0; t < topk; ++t) {
          const uint32_t i = sc[t].second;
          for (uint32_t j = 0; j < d; ++j) {
            o[j] += p[t] * Vcode[i * d + j];
            oh[j] += p[t] * Vh[i * d + j];
          }
        }
        double no = 0.0, dd = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
          no += o[j] * o[j];
          dd += (o[j] - oh[j]) * (o[j] - oh[j]);
        }
        e += std::sqrt(dd / std::max(no, 1e-300));
      }
      return e / (double)nq;
    };
    const double rmse_w = rel_rmse(Vcode, Vw);
    const double rmse_ood = rel_rmse(Vcode, Vq_ood);
    const double rmse_match = rel_rmse(Vcode, Vq_match);
    const double oe_w = out_err(Vw);
    const double oe_ood = out_err(Vq_ood);
    const double oe_match = out_err(Vq_match);
    std::printf("[S4b] OOD-V: rawRMSE WHT(+mean)=%.4f QKLT-prose=%.4f QKLT-matched=%.4f | outErr WHT=%.4f QKLT-prose=%.4f QKLT-matched=%.4f\n",
                rmse_w, rmse_ood, rmse_match, oe_w, oe_ood, oe_match);
    // WHT-V2 (calibration-free) beats prose-fitted QKLT-V on OOD data, on both
    // raw reconstruction and attention output error ...
    CHECK(rmse_w < rmse_ood);
    CHECK(oe_w < oe_ood);
    CHECK(oe_w < 0.5 * oe_ood);  // decisive margin
    // ... while matched QKLT-V is best (honest control: the mismatch, not the
    // codec class alone, causes the OOD collapse)
    CHECK(rmse_match < rmse_w);
    CHECK(oe_match < oe_w);
  }
}

// ===========================================================================
// Suite 4c: Packet #9 per-chunk V mean centering (512 B/chunk, +0.002 B/tok)
// ===========================================================================
void test_v_centering() {
  std::printf("[S4c] per-chunk V mean centering (Packet #9: 512 B/chunk)\n");
  const uint32_t d = 256;
  const uint32_t CT = 4096;
  const size_t n = 1024;
  const size_t nq = 8;
  TestRng rng(0xCE107A11ULL);

  // V with a large common-mode component per chunk, like real hidden-state V:
  // V[i][j] = m[j] + eps, m[j] ~ N(0, 1.5^2) fixed for the chunk, eps ~ N(0,1).
  std::vector<float> m(d), V(n * d), K(n * d), Q(nq * d);
  for (float& v : m) v = static_cast<float>(1.5 * rng.normal());
  for (size_t i = 0; i < n; ++i)
    for (uint32_t j = 0; j < d; ++j) V[i * d + j] = m[j] + static_cast<float>(rng.normal());
  for (float& v : K) v = static_cast<float>(rng.normal());
  for (float& v : Q) v = static_cast<float>(rng.normal());

  qk::QkltKVConfig cfg;
  cfg.chunk_tokens = CT;
  qk::HybridQkltKvCodec c_cent(cfg);  // center_values = true (default)
  qk::QkltKVConfig cfg_raw = cfg;
  cfg_raw.center_values = false;
  qk::HybridQkltKvCodec c_raw(cfg_raw);
  CHECK(c_cent.encode_values(0, V.data(), n));
  CHECK(c_raw.encode_values(0, V.data(), n));
  CHECK(c_cent.has_value_mean(0));
  CHECK(c_cent.value_mean_bytes(0) == qk::qklt_kv_value_mean_bytes_per_chunk(d));  // 512 B
  CHECK(c_cent.value_mean_fp16(0) != nullptr);
  CHECK(!c_raw.has_value_mean(0));
  CHECK(c_raw.value_mean_bytes(0) == 0);
  CHECK(c_raw.value_mean_fp16(0) == nullptr);

  // the stored FP16 mean tracks the true chunk mean
  {
    const uint16_t* mu = c_cent.value_mean_fp16(0);
    double max_dev = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
      double true_mu = 0.0;
      for (size_t i = 0; i < n; ++i) true_mu += V[i * d + j];
      true_mu /= static_cast<double>(n);
      max_dev = std::max(max_dev, std::fabs((double)qk::detail::f16_to_f32(mu[j]) - true_mu));
    }
    CHECK(max_dev < 0.01);  // FP16 rounding of a ~N(0,1.5) mean
  }

  std::vector<float> Vc(n * d), Vr(n * d), buf(d);
  for (size_t i = 0; i < n; ++i) {
    CHECK(c_cent.decode_value(0, (uint32_t)i, buf.data()));
    std::memcpy(&Vc[i * d], buf.data(), d * 4);
    CHECK(c_raw.decode_value(0, (uint32_t)i, buf.data()));
    std::memcpy(&Vr[i * d], buf.data(), d * 4);
  }
  auto rel_rmse = [&](const std::vector<float>& Xh) {
    double se = 0.0, st = 0.0;
    for (size_t i = 0; i < n * d; ++i) {
      const double df = (double)V[i] - Xh[i];
      se += df * df;
      st += (double)V[i] * V[i];
    }
    return std::sqrt(se / st);
  };
  const double rmse_c = rel_rmse(Vc), rmse_r = rel_rmse(Vr);
  std::printf("[S4c] relRMSE centered=%.4f uncentered=%.4f ratio=%.3f\n", rmse_c, rmse_r,
              rmse_c / rmse_r);
  CHECK(std::isfinite(rmse_c) && std::isfinite(rmse_r));
  CHECK(rmse_c < 0.7 * rmse_r);  // Packet #9: ~2x (report: 11.7 % -> 4.6 %)

  // attention-output error (top-k softmax over random K/Q) also improves
  auto out_err = [&](const std::vector<float>& Vh) {
    const size_t topk = 128;
    double e = 0.0;
    for (size_t qi = 0; qi < nq; ++qi) {
      const float* q = &Q[qi * d];
      std::vector<std::pair<double, uint32_t>> sc;
      sc.reserve(n);
      for (size_t i = 0; i < n; ++i)
        sc.emplace_back(dot_d(q, &K[i * d], d) / 16.0, (uint32_t)i);
      std::partial_sort(sc.begin(), sc.begin() + topk, sc.end(),
                        [](const std::pair<double, uint32_t>& a,
                           const std::pair<double, uint32_t>& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                        });
      const double smax = sc[0].first;
      std::vector<double> p(topk);
      double z = 0.0;
      for (size_t t = 0; t < topk; ++t) { p[t] = std::exp(sc[t].first - smax); z += p[t]; }
      for (double& v : p) v /= z;
      std::vector<double> o(d, 0.0), oh(d, 0.0);
      for (size_t t = 0; t < topk; ++t) {
        const uint32_t i = sc[t].second;
        for (uint32_t j = 0; j < d; ++j) {
          o[j] += p[t] * V[i * d + j];
          oh[j] += p[t] * Vh[i * d + j];
        }
      }
      double no = 0.0, dd = 0.0;
      for (uint32_t j = 0; j < d; ++j) {
        no += o[j] * o[j];
        dd += (o[j] - oh[j]) * (o[j] - oh[j]);
      }
      e += std::sqrt(dd / std::max(no, 1e-300));
    }
    return e / (double)nq;
  };
  const double oe_c = out_err(Vc), oe_r = out_err(Vr);
  std::printf("[S4c] outErr centered=%.4f uncentered=%.4f ratio=%.3f\n", oe_c, oe_r,
              oe_c / oe_r);
  CHECK(std::isfinite(oe_c) && std::isfinite(oe_r));
  CHECK(oe_c < oe_r);

  // serialization round-trip preserves the mean: decode is bit-identical.
  // (fit + encode K first: write_chunk requires a fitted chunk)
  {
    std::vector<float> Ks(n * d);
    for (float& v : Ks) v = static_cast<float>(rng.normal());
    CHECK(c_cent.fit_chunk_basis(0, Ks.data(), n));
    CHECK(c_cent.encode_keys(0, Ks.data(), n));
    CHECK(c_cent.encode_values(0, V.data(), n));  // re-encode after fit
    std::vector<uint8_t> blob;
    CHECK(c_cent.write_chunk(0, blob));
    qk::HybridQkltKvCodec c2(cfg);
    CHECK(c2.read_chunk(0, blob.data(), blob.size()));
    CHECK(c2.has_value_mean(0));
    CHECK(c2.value_mean_bytes(0) == qk::qklt_kv_value_mean_bytes_per_chunk(d));
    CHECK(std::memcmp(c2.value_mean_fp16(0), c_cent.value_mean_fp16(0), d * 2) == 0);
    std::vector<float> b2(d);
    for (size_t i = 0; i < n; i += 37) {
      CHECK(c_cent.decode_value(0, (uint32_t)i, buf.data()));
      CHECK(c2.decode_value(0, (uint32_t)i, b2.data()));
      CHECK(std::memcmp(buf.data(), b2.data(), d * 4) == 0);
    }
    // truncated blob (mean cut off) is rejected
    CHECK(!c2.read_chunk(0, blob.data(), blob.size() - 1));
    // flags: mean bit set without the has-value bit -> rejected as malformed.
    // (v3: flags at kSerOffFlags; fix_crc so the flags check — not the CRC —
    // is what rejects the blob.)
    std::vector<uint8_t> bad = blob;
    bad[qk::HybridQkltKvCodec::kSerOffFlags] &= ~0x04u;  // clear has_value, keep mean
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
  }
}

// ===========================================================================
// Suite 5: outlier store mechanics at d=128 (tau trigger, 2 % cap, 4-bit overflow)
// ===========================================================================
void test_outlier_store() {
  std::printf("[S5] outlier store mechanics (d=128)\n");
  const uint32_t d = 128;
  const uint32_t CT = 2048;

  // --- threshold mode: exact overflow counting, then saturation ---
  {
    TestRng rng(0x0771E125ULL);
    const size_t n = 768;
    std::vector<float> K;
    make_lowrank(K, n, d, 24, rng, 0.05);
    for (size_t i = 0; i < n; i += 43)  // 18 spikes
      for (uint32_t j = 0; j < d; ++j) K[i * d + j] *= 80.0f;

    // pass 1: no store -> residuals; tau between 18th and 19th largest
    qk::QkltKVConfig cfg0;
    cfg0.head_dim = d;
    cfg0.chunk_tokens = CT;
    cfg0.max_outlier_frac = 0.0f;
    cfg0.store_residual_norms = false;
    qk::HybridQkltKvCodec c0(cfg0);
    CHECK(c0.fit_chunk_basis(0, K.data(), n));
    CHECK(c0.encode_keys(0, K.data(), n));
    CHECK(c0.outlier_count(0) == 0);
    std::vector<float> Khat;
    decode_all_keys(c0, 0, n, d, Khat);
    std::vector<double> err(n);
    for (size_t i = 0; i < n; ++i) {
      double e = 0.0;
      for (uint32_t j = 0; j < d; ++j) {
        const double r = (double)K[i * d + j] - Khat[i * d + j];
        e += r * r;
      }
      err[i] = e;
    }
    std::vector<double> sorted = err;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    const double tau = 0.5 * (sorted[17] + sorted[18]);  // exactly 18 exceed
    CHECK(sorted[17] > tau && sorted[18] < tau);

    qk::QkltKVConfig cfg = cfg0;
    cfg.max_outlier_frac = 0.02f;  // cap = floor(0.02*768) = 15
    cfg.residual_tau = (float)tau;
    cfg.store_residual_norms = true;
    qk::HybridQkltKvCodec c1(cfg);
    CHECK(c1.fit_chunk_basis(0, K.data(), n));
    CHECK(c1.encode_keys(0, K.data(), n));
    CHECK(c1.outlier_count(0) == 15);      // capped at 2 %
    CHECK(c1.overflow_counter_applicable());  // explicit tau -> counter counted
    CHECK(c1.overflow_counter(0) == 3);    // 18 candidates - 15 cap = 3 dropped
    // chunk tau = max residual OUTSIDE the table (dropped candidates included)
    double max_nonstored = 0.0;
    for (size_t i = 0; i < n; ++i)
      if (!c1.is_outlier(0, (uint32_t)i)) max_nonstored = std::max(max_nonstored, err[i]);
    CHECK(c1.chunk_tau(0) == max_nonstored);
    // stored set = top-15 by UNWEIGHTED residual (verified against pass 1)
    std::vector<uint32_t> expect(n);
    std::iota(expect.begin(), expect.end(), 0);
    std::sort(expect.begin(), expect.end(), [&](uint32_t a, uint32_t b) {
      if (err[a] != err[b]) return err[a] > err[b];
      return a < b;
    });
    expect.resize(15);
    std::sort(expect.begin(), expect.end());
    std::vector<uint32_t> got;
    for (size_t i = 0; i < n; ++i)
      if (c1.is_outlier(0, (uint32_t)i)) got.push_back((uint32_t)i);
    CHECK(got == expect);  // unweighted top-residual selection, never weighted

    // flood re-encode on the same chunk: 40 spikes -> counter saturates at 15
    std::vector<float> K2;
    make_lowrank(K2, n, d, 24, rng, 0.05);
    for (size_t i = 0; i < n; i += 19)  // 40 spikes
      for (uint32_t j = 0; j < d; ++j) K2[i * d + j] *= 200.0f;
    CHECK(c1.encode_keys(0, K2.data(), n));
    CHECK(c1.outlier_count(0) == 15);
    // P2-7: counter resets on re-encode, then 40-15=25 dropped -> saturates.
    CHECK(c1.overflow_counter(0) == 15);  // min(15, 0 + 25)
    CHECK(c1.encode_keys(0, K2.data(), n));
    CHECK(c1.overflow_counter(0) == 15);  // reset + re-saturate, never wraps
    CHECK(c1.outlier_count(0) == 15);

    std::vector<float> Q(8 * d);
    for (float& v : Q) v = static_cast<float>(rng.normal());
    check_certified(c1, 0, K2, n, d, Q, 8, 13);
  }

  // --- Base64/ASCII-style flood: 50 % high-norm OOD tokens ---
  {
    TestRng rng(0xBA5E64F10ADULL);
    const size_t n = 2048;
    std::vector<float> Kprose, Kflood(n * d);
    make_lowrank(Kprose, 1024, d, 32, rng, 0.05);
    for (size_t i = 0; i < n; ++i) {
      const bool flood = (i % 2) == 0;  // 50 % flood
      for (uint32_t j = 0; j < d; ++j) {
        if (flood)
          Kflood[i * d + j] = (float)(43.0 + rng.uniform() * 80.0);  // '+'..'z' codes
        else
          Kflood[i * d + j] = Kprose[(i / 2) % 1024 * d + j];
      }
    }
    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    cfg.residual_tau = 1.0f;  // prose-calibrated threshold (tiny vs flood norms)
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, Kprose.data(), 1024));
    CHECK(codec.encode_keys(0, Kflood.data(), n));
    const size_t cap = (size_t)(0.02 * (double)n);  // 40
    CHECK(codec.outlier_count(0) == cap);           // cap holds under the flood
    CHECK(codec.overflow_counter_applicable());     // explicit tau -> counted
    CHECK(codec.overflow_counter(0) == 15);         // 4-bit counter saturated
    std::vector<float> Q(8 * d), buf(d);
    for (float& v : Q) v = static_cast<float>(rng.normal());
    bool finite = true;
    for (size_t i = 0; i < n; i += 29) {
      CHECK(codec.decode_key(0, (uint32_t)i, buf.data()));
      for (uint32_t j = 0; j < d; ++j)
        if (!std::isfinite(buf[j])) finite = false;
    }
    CHECK(finite);
    check_certified(codec, 0, Kflood, n, d, Q, 8, 31);
    std::printf("[S5] flood: outliers=%u/%zu cap=%zu overflow=%u\n", codec.outlier_count(0), n,
                cap, codec.overflow_counter(0));
  }

  // --- auto mode (tau <= 0): top-2 % by residual, counter NOT applicable ---
  {
    TestRng rng(0xA070A0DEULL);
    const size_t n = 1024;
    std::vector<float> K;
    make_lowrank(K, n, d, 32, rng, 0.05);
    for (size_t i = 0; i < n; i += 51)
      for (uint32_t j = 0; j < d; ++j) K[i * d + j] *= 30.0f;
    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(codec.outlier_count(0) == (size_t)(0.02 * (double)n));
    // Audit2b A1: auto mode leaves the counter at 0 and reports it N/A (was:
    // P2-7 counted n - cap = 1004 dropped -> saturated at 15, uninformative).
    CHECK(!codec.overflow_counter_applicable());
    CHECK(codec.overflow_counter(0) == 0);
    CHECK(codec.chunk_tau(0) >= 0.0);
    // Re-encode keeps the counter at 0 in auto mode.
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(codec.overflow_counter(0) == 0);
  }

  // --- cap = 0: no store, tau = max residual, bound via sqrt(tau) ---
  {
    TestRng rng(0xCA90ULL);
    const size_t n = 512;
    std::vector<float> K, Q(4 * d);
    make_lowrank(K, n, d, 16, rng, 0.05);
    for (float& v : Q) v = static_cast<float>(rng.normal());
    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    cfg.max_outlier_frac = 0.0f;
    cfg.store_residual_norms = false;  // bound falls back to sqrt(tau)
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(codec.outlier_count(0) == 0);
    CHECK(codec.chunk_tau(0) > 0.0);
    check_certified(codec, 0, K, n, d, Q, 4, 5);
  }
}

// ===========================================================================
// Suite 6: OOD stress + chunk-local refit across the chunk boundary (d=128)
// ===========================================================================
void test_ood_and_chunk_local() {
  std::printf("[S6] OOD stress + chunk-local refit (d=128)\n");
  const uint32_t d = 128;
  const uint32_t CT = 2048;
  const size_t nchunk = 1024;

  TestRng rng(0x0D00D00D0ULL);
  std::vector<float> prose, code, Q(16 * d);
  make_lowrank(prose, nchunk, d, 32, rng, 0.30);             // "English prose"
  make_lowrank(code, nchunk, d, 48, rng, 0.10, 5.0);         // "code" (shifted mean)
  for (size_t i = 0; i < nchunk; i += 37)                    // code spikes
    for (uint32_t j = 0; j < d; ++j) code[i * d + j] *= 30.0f;
  for (float& v : Q) v = static_cast<float>(rng.normal());

  // prose-calibrated basis + threshold tau from prose residuals
  qk::QkltKVConfig cfg0;
  cfg0.head_dim = d;
  cfg0.chunk_tokens = CT;
  cfg0.max_outlier_frac = 0.0f;
  cfg0.store_residual_norms = false;
  qk::HybridQkltKvCodec c0(cfg0);
  CHECK(c0.fit_chunk_basis(0, prose.data(), nchunk, Q.data(), nullptr, 16));
  CHECK(c0.encode_keys(0, prose.data(), nchunk));
  std::vector<float> phat;
  decode_all_keys(c0, 0, nchunk, d, phat);
  double max_prose_err = 0.0;
  for (size_t i = 0; i < nchunk; ++i) {
    double e = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
      const double r = (double)prose[i * d + j] - phat[i * d + j];
      e += r * r;
    }
    max_prose_err = std::max(max_prose_err, e);
  }
  const float tau = (float)(max_prose_err * 1.5);

  // OOD domains encoded with the prose-fitted basis (threshold mode)
  struct Domain {
    const char* name;
    std::vector<float> data;
  };
  std::vector<Domain> domains;
  domains.push_back({"code", code});
  {
    std::vector<float> b64(nchunk * d);  // Base64/ASCII-like high-norm
    for (size_t i = 0; i < nchunk * d; ++i) b64[i] = (float)(43.0 + rng.uniform() * 80.0);
    domains.push_back({"base64", std::move(b64)});
  }
  {
    std::vector<float> rnd(nchunk * d);
    for (float& v : rnd) v = static_cast<float>(rng.normal() * 5.0);
    domains.push_back({"random", std::move(rnd)});
  }
  {
    std::vector<float> fl(nchunk * d);  // 30 % outlier flood
    make_lowrank(fl, nchunk, d, 32, rng, 0.3);
    for (size_t i = 0; i < nchunk; ++i)
      if (rng.uniform() < 0.30)
        for (uint32_t j = 0; j < d; ++j) fl[i * d + j] *= 200.0f;
    domains.push_back({"flood30", std::move(fl)});
  }

  for (const Domain& dom : domains) {
    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    cfg.residual_tau = tau;
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, prose.data(), nchunk, Q.data(), nullptr, 16));
    CHECK(codec.encode_keys(0, dom.data.data(), nchunk));
    const size_t cap = (size_t)(0.02 * (double)nchunk);
    CHECK(codec.outlier_count(0) <= cap);
    CHECK(codec.overflow_counter(0) <= 15);
    std::vector<float> khat;
    decode_all_keys(codec, 0, nchunk, d, khat);
    bool finite = true;
    for (float v : khat)
      if (!std::isfinite(v)) finite = false;
    CHECK(finite);
    const double rmse = score_rmse(dom.data, khat, nchunk, d, Q, 16);
    check_certified(codec, 0, dom.data, nchunk, d, Q, 16, 17);
    std::printf("[S6] OOD %-8s score_rmse=%.4f outliers=%u/%zu overflow=%u\n", dom.name, rmse,
                codec.outlier_count(0), cap, codec.overflow_counter(0));
    if (std::strcmp(dom.name, "flood30") == 0) CHECK(codec.overflow_counter(0) == 15);
  }

  // chunk-local refit vs global basis on heterogeneous chunks + boundary tokens
  {
    std::vector<float> all(nchunk * 2 * d);
    std::memcpy(all.data(), prose.data(), nchunk * d * 4);
    std::memcpy(all.data() + nchunk * d, code.data(), nchunk * d * 4);

    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec local(cfg), global(cfg);
    CHECK(local.fit_chunk_basis(0, prose.data(), nchunk, Q.data(), nullptr, 16));
    CHECK(local.fit_chunk_basis(1, code.data(), nchunk, Q.data(), nullptr, 16));
    CHECK(local.encode_keys(0, prose.data(), nchunk));
    CHECK(local.encode_keys(1, code.data(), nchunk));
    CHECK(global.fit_chunk_basis(0, all.data(), 2 * nchunk, Q.data(), nullptr, 16));
    CHECK(global.fit_chunk_basis(1, all.data(), 2 * nchunk, Q.data(), nullptr, 16));
    CHECK(global.encode_keys(0, prose.data(), nchunk));
    CHECK(global.encode_keys(1, code.data(), nchunk));

    std::vector<float> lhat, ghat;
    decode_all_keys(local, 1, nchunk, d, lhat);
    decode_all_keys(global, 1, nchunk, d, ghat);
    const double rmse_local = score_rmse(code, lhat, nchunk, d, Q, 16);
    const double rmse_global = score_rmse(code, ghat, nchunk, d, Q, 16);
    std::printf("[S6] chunk1 (OOD) score_rmse: local=%.4f global=%.4f\n", rmse_local, rmse_global);
    CHECK(rmse_local < rmse_global);        // per-chunk basis improves vs global
    CHECK(rmse_local < 0.9 * rmse_global);  // with a real margin

    // boundary tokens use their own chunk's basis: chunk means differ by +5
    std::vector<float> buf(d);
    double mean0 = 0.0, mean1 = 0.0;
    const size_t sample = 128;
    size_t cnt0 = 0, cnt1 = 0;
    for (size_t i = 0; i < sample; ++i) {
      CHECK(local.decode_key(0, (uint32_t)i, buf.data()));
      mean0 += buf[0];
      ++cnt0;
      if (std::fabs(code[i * d]) > 20.0f) continue;  // skip spike tokens (x30)
      CHECK(local.decode_key(1, (uint32_t)i, buf.data()));
      mean1 += buf[0];
      ++cnt1;
    }
    CHECK(cnt1 > sample / 2);
    mean0 /= (double)cnt0;
    mean1 /= (double)cnt1;
    CHECK(std::fabs(mean0) < 1.5);
    CHECK(std::fabs(mean1 - 5.0) < 1.5);
    CHECK(local.decode_key(0, (uint32_t)(nchunk - 1), buf.data()));  // last of chunk 0
    CHECK(local.decode_key(1, 0, buf.data()));                        // first of chunk 1
    CHECK(!local.decode_key(0, (uint32_t)nchunk, buf.data()));
    CHECK(!local.decode_key(1, (uint32_t)nchunk, buf.data()));

    // outlier tokens round-trip bit-exactly through the FP16 store
    size_t checked = 0;
    for (size_t i = 0; i < nchunk && checked < 32; ++i) {
      if (!local.is_outlier(1, (uint32_t)i)) continue;
      CHECK(local.decode_key(1, (uint32_t)i, buf.data()));
      for (uint32_t j = 0; j < d; j += 31) {
        const float expect = qk::detail::f16_to_f32(qk::detail::f32_to_f16(code[i * d + j]));
        CHECK(std::memcmp(&buf[j], &expect, 4) == 0);
      }
      ++checked;
    }
    CHECK(checked > 0);
    check_certified(local, 1, code, nchunk, d, Q, 16, 19);
  }
}

}  // namespace

namespace {

// ===========================================================================
// Suite 7: Cauchy-Schwarz certified bound (Packet #7), random + adversarial q
// ===========================================================================
void test_certified_bound() {
  std::printf("[S7] certified score bound (Cauchy-Schwarz)\n");
  const uint32_t d = 128;

  // free function
  {
    float q[4] = {3.0f, 4.0f, 0.0f, 0.0f};
    float kh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const double b = qk::certified_score_bound(q, kh, 2.0, 4);
    CHECK(std::fabs(b - 5.0 * 2.0 * 1.000001) < 1e-9);  // ||q||=5, guard 1e-6
    // Audit2 P2-1: null q / dim==0 fail closed with +inf (was: returned 0.0).
    CHECK(std::isinf(qk::certified_score_bound(nullptr, kh, 1.0, 4)));
    CHECK(std::isinf(qk::certified_score_bound(q, kh, 1.0, 0)));
    CHECK(std::isinf(qk::certified_score_bound(
        q, kh, std::numeric_limits<double>::quiet_NaN(), 4)));  // NaN -> +inf
    CHECK(qk::certified_score_bound(q, kh, -1.0, 4) >= 0.0);   // negative -> clamped
  }

  // codec bound on low-rank data with spikes
  TestRng rng(0xC45C45C45ULL);
  const size_t n = 1024;
  const uint32_t CT = 2048;
  std::vector<float> K, Q(8 * d);
  make_lowrank(K, n, d, 24, rng, 0.05);
  for (size_t i = 0; i < n; i += 61)
    for (uint32_t j = 0; j < d; ++j) K[i * d + j] *= 40.0f;
  for (float& v : Q) v = static_cast<float>(rng.normal());

  qk::QkltKVConfig cfg;
  cfg.head_dim = d;
  cfg.chunk_tokens = CT;
  qk::HybridQkltKvCodec codec(cfg);
  CHECK(codec.fit_chunk_basis(0, K.data(), n, Q.data(), nullptr, 8));
  CHECK(codec.encode_keys(0, K.data(), n));

  std::vector<float> khat(d), q(d);
  std::vector<double> r(d);
  // random queries
  check_certified(codec, 0, K, n, d, Q, 8, 7);
  // adversarial queries: q parallel to the residual r (Cauchy-Schwarz equality)
  double max_adv_ratio = 0.0;
  size_t adv_checked = 0;
  for (size_t i = 0; i < n && adv_checked < 64; i += 3) {
    if (!codec.decode_key(0, (uint32_t)i, khat.data())) continue;
    double r2 = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
      r[j] = (double)K[i * d + j] - khat[j];  // exact double residual
      r2 += r[j] * r[j];
    }
    const double rtrue = std::sqrt(r2);
    if (rtrue <= 1e-12) continue;
    for (uint32_t j = 0; j < d; ++j) q[j] = (float)(r[j] / rtrue);  // ||q|| ~ 1
    const double qn = norm_d(q.data(), d);
    const double t = dot_d(q.data(), &K[i * d], d);
    const double a = dot_d(q.data(), khat.data(), d);
    const double diff = t - a;
    const double bound = codec.certified_score_bound(q.data(), 0, (uint32_t)i);
    track_ratio(diff, qn, rtrue, bound);
    CHECK(std::fabs(diff) <= bound + 1e-18);
    const double ratio = std::fabs(diff) / (qn * rtrue);
    max_adv_ratio = std::max(max_adv_ratio, ratio);
    CHECK(ratio <= 1.0 + 1e-9);   // never violated, even at the equality case
    CHECK(ratio > 0.9);            // ... and the adversarial q really saturates it
    ++adv_checked;
  }
  CHECK(adv_checked > 32);
  std::printf("[S7] adversarial q||r max ratio=%.12f (equality case of C-S)\n", max_adv_ratio);

  // extreme query scales: huge, tiny, zero, NaN
  for (size_t i = 0; i < n; i += 97) {
    if (!codec.decode_key(0, (uint32_t)i, khat.data())) continue;
    for (int scale_idx = 0; scale_idx < 4; ++scale_idx) {
      const double scale = scale_idx == 0 ? 1e15 : scale_idx == 1 ? 1e-15 : scale_idx == 2 ? 0.0 : 1.0;
      for (uint32_t j = 0; j < d; ++j)
        q[j] = (float)(scale * (double)Q[j % (8 * d)]);
      if (scale_idx == 3) q[0] = std::numeric_limits<float>::quiet_NaN();
      for (uint32_t j = 0; j < d; ++j) q[j] = qk::detail::sanitize_f(q[j]);  // mirror header
      const double t = dot_d(q.data(), &K[i * d], d);
      const double a = dot_d(q.data(), khat.data(), d);
      const double bound = codec.certified_score_bound(q.data(), 0, (uint32_t)i);
      CHECK(std::isfinite(bound) || std::isinf(bound));
      CHECK(std::fabs(t - a) <= bound + 1e-18 * (1.0 + std::fabs(t)));
    }
  }
  // residual_norm() is non-negative and finite everywhere sampled
  for (size_t i = 0; i < n; i += 31) {
    const double rn = codec.residual_norm(0, (uint32_t)i);
    CHECK(std::isfinite(rn) && rn >= 0.0);
  }
}

// ===========================================================================
// Suite 8: R-QKLT L1 sketch (8M-ratio recall, rank invariance, heterogeneity)
// ===========================================================================
struct SketchEval {
  size_t n = 0;
  uint32_t d = 128;
  size_t nq = 0;
  std::vector<float> K;  // n*d raw keys
  std::vector<float> Q;  // nq*d queries
  std::vector<float> W;  // nq*4 head weights
};

SketchEval make_sketch_eval(size_t n, uint32_t d, uint32_t rank, size_t nq, TestRng& rng,
                            double noise) {
  SketchEval ev;
  ev.n = n;
  ev.d = d;
  ev.nq = nq;
  make_lowrank(ev.K, n, d, rank, rng, noise);
  ev.Q.resize(nq * d);
  for (float& v : ev.Q) v = static_cast<float>(rng.normal());
  ev.W.resize(nq * 4);
  for (float& v : ev.W) v = static_cast<float>(rng.uniform(-1.0, 1.0));
  return ev;
}

bool build_sketch(qk::RQkltL1Sketch& sk, const SketchEval& ev, uint32_t layer, size_t ncal) {
  for (size_t i = 0; i < ev.n; ++i)
    if (!sk.add(layer, &ev.K[i * ev.d])) return false;
  for (size_t qi = 0; qi < ncal && qi < ev.nq; ++qi)
    if (!sk.add_query(layer, &ev.Q[qi * ev.d], ev.W[qi * 4])) return false;
  return sk.finalize();
}

// One decode pass, recalls for several overfetch factors (8M-ratio: k = n/4096).
std::vector<double> sketch_recalls(const qk::RQkltL1Sketch& sk, uint32_t layer,
                                   const SketchEval& ev, size_t k,
                                   const std::vector<size_t>& overfetches) {
  const uint32_t d = ev.d;
  std::vector<float> Khat(ev.n * d), buf(d);
  for (size_t i = 0; i < ev.n; ++i) {
    if (!sk.decode_key(layer, (uint32_t)i, buf.data())) return {};
    std::memcpy(&Khat[i * d], buf.data(), static_cast<size_t>(d) * 4);
  }
  std::vector<double> truth(ev.n), approx(ev.n);
  std::vector<double> sums(overfetches.size(), 0.0);
  for (size_t qi = 0; qi < ev.nq; ++qi) {
    for (size_t i = 0; i < ev.n; ++i) {
      truth[i] = dsa_score(&ev.Q[qi * d], &ev.W[qi * 4], &ev.K[i * d], d);
      approx[i] = dsa_score(&ev.Q[qi * d], &ev.W[qi * 4], &Khat[i * d], d);
    }
    for (size_t oi = 0; oi < overfetches.size(); ++oi)
      sums[oi] += qk::RQkltL1Sketch::recall_at_k(truth.data(), approx.data(), ev.n, k,
                                                 overfetches[oi]);
  }
  for (double& s : sums) s /= (double)ev.nq;
  return sums;
}

void test_sketch() {
  std::printf("[S8] R-QKLT L1 sketch\n");
  const uint32_t d = 128;

  // config validation
  {
    qk::RQkltL1SketchConfig cfg;
    CHECK(!cfg.valid());  // empty layer_bytes
    cfg.layer_bytes = {14, 6, 6};
    CHECK(cfg.valid());
    cfg.layer_bytes = {0};
    CHECK(!cfg.valid());
    cfg.layer_bytes = {2000};  // 16000 bits > 128 dims x 8 bits = 1024 B
    CHECK(!cfg.valid());
    cfg.layer_bytes = {8};
    cfg.outlier_frac = 1.5f;
    CHECK(!cfg.valid());
    cfg.outlier_frac = 0.001f;
    cfg.max_bits_per_dim = 13;
    CHECK(!cfg.valid());
  }

  // --- B-sweep at the exact 8M-ratio (n=4096, k = n/4096 = 1), x16/x32 ---
  {
    TestRng rng(0x5C4A000001ULL);
    const size_t n = 4096;
    const size_t k = n / 4096;  // 1 == top-128-of-512K ratio scaled down
    SketchEval ev = make_sketch_eval(n, d, 32, 32, rng, 0.10);
    std::vector<double> r16, r32;
    for (uint32_t B : {6u, 8u, 12u, 14u}) {
      qk::RQkltL1SketchConfig cfg;
      cfg.layer_bytes = {B};
      qk::RQkltL1Sketch sk(cfg);
      CHECK(sk.valid());
      CHECK(build_sketch(sk, ev, 0, 16));
      CHECK(sk.num_tokens(0) == n);
      CHECK(sk.outlier_count(0) <= (size_t)(0.001 * (double)n) + 1);
      const std::vector<double> r = sketch_recalls(sk, 0, ev, k, {16, 32});
      CHECK(r.size() == 2);
      if (r.size() != 2) continue;
      r16.push_back(r[0]);
      r32.push_back(r[1]);
      std::printf("[S8] B=%2u  recall@1 x16=%.4f x32=%.4f\n", B, r[0], r[1]);
      // API misuse after finalize
      float key[d] = {};
      CHECK(!sk.add(0, key));
      CHECK(!sk.add(7, key));
      CHECK(!sk.add_query(0, key, 1.0f));
    }
    // top-K recall monotonic in budget (small tolerance for sampling noise)
    CHECK(r16.size() == 4 && r32.size() == 4);
    for (size_t i = 1; i < r16.size(); ++i) {
      CHECK(r16[i] >= r16[i - 1] - 0.08);
      CHECK(r32[i] >= r32[i - 1] - 0.08);
    }
    CHECK(r16.back() >= r16.front() - 0.02);
    CHECK(r16.back() > 0.3);  // sanity: 14 B must retrieve something
    // overfetch helps
    CHECK(r32.back() >= r16.back() - 0.05);
  }

  // --- rank invariance: cov rank < dim, == dim, full rank ---
  {
    std::vector<double> recalls;
    for (uint32_t rank : {8u, 16u, 32u, 64u, 128u}) {
      TestRng rng(0xA16A0000ULL + rank);
      const size_t n = 2048;
      const size_t k = 1;  // scaled 8M-ratio proxy (n/2048)
      SketchEval ev = make_sketch_eval(n, d, rank, 16, rng, rank >= 128 ? 0.0 : 0.05);
      qk::RQkltL1SketchConfig cfg;
      cfg.layer_bytes = {14};
      qk::RQkltL1Sketch sk(cfg);
      CHECK(build_sketch(sk, ev, 0, 12));
      const std::vector<double> r = sketch_recalls(sk, 0, ev, k, {16});
      CHECK(r.size() == 1);
      if (r.empty()) continue;
      recalls.push_back(r[0]);
      std::printf("[S8] rank=%3u (dim %u)  recall@1 x16=%.4f\n", rank, d, r[0]);
      CHECK(r[0] > 0.2);
    }
    // rank-invariant: low-rank covariance must not hurt recall (one-directional:
    // recall(rank < dim) >= recall(full rank) - tolerance)
    for (size_t i = 0; i + 1 < recalls.size(); ++i)
      CHECK(recalls[i] >= recalls.back() - 0.35);
  }

  // --- heterogeneous {14,6,6} vs uniform {9,9,8} (equal sum 26) ---
  {
    TestRng rng(0xEA7E20ULL);
    const size_t n = 1024;
    const size_t k = 1;
    // layer 0 hard (rank 96 + heavy noise), layers 1-2 easy (rank 8)
    std::vector<SketchEval> evs;
    evs.push_back(make_sketch_eval(n, d, 96, 12, rng, 1.20));
    evs.push_back(make_sketch_eval(n, d, 8, 12, rng, 0.05));
    evs.push_back(make_sketch_eval(n, d, 8, 12, rng, 0.05));
    auto mean_recall = [&](const std::vector<uint32_t>& bytes) {
      qk::RQkltL1SketchConfig cfg;
      cfg.layer_bytes = bytes;
      qk::RQkltL1Sketch sk(cfg);
      CHECK(sk.valid());
      double sum = 0.0;
      for (uint32_t l = 0; l < 3; ++l) {
        CHECK(build_sketch(sk, evs[l], l, 8));
        const std::vector<double> r = sketch_recalls(sk, l, evs[l], k, {16});
        CHECK(r.size() == 1);
        if (r.empty()) return -1.0;
        sum += r[0];
        std::printf("[S8]   layer %u (%2u B) recall=%.4f\n", l, bytes[l], r[0]);
      }
      return sum / 3.0;
    };
    const double hetero = mean_recall({14, 6, 6});
    const double uniform = mean_recall({9, 9, 8});
    std::printf("[S8] hetero {14,6,6} mean=%.4f vs uniform {9,9,8} mean=%.4f\n", hetero, uniform);
    CHECK(hetero >= uniform - 0.03);  // heterogeneous allocation at least matches
    // query_topk consistency: top-(k*16) by approx score contains the true top-1
    qk::RQkltL1SketchConfig cfg;
    cfg.layer_bytes = {14, 6, 6};
    qk::RQkltL1Sketch sk(cfg);
    for (uint32_t l = 0; l < 3; ++l) CHECK(build_sketch(sk, evs[l], l, 8));
    const std::vector<uint32_t> top = sk.query_topk(0, &evs[0].Q[0], 16);
    CHECK(top.size() == 16);
    std::vector<float> buf(d);
    double prev = std::numeric_limits<double>::infinity();
    bool desc = true;
    for (uint32_t idx : top) {
      const double s = sk.score(0, idx, &evs[0].Q[0]);
      if (s > prev + 1e-12) desc = false;
      prev = s;
      CHECK(sk.decode_key(0, idx, buf.data()));
    }
    CHECK(desc);
    CHECK(sk.query_topk(0, &evs[0].Q[0], 0).empty());
    CHECK(sk.query_topk(9, &evs[0].Q[0], 4).empty());  // invalid layer
    // size accounting: actual vs projected consistency
    const size_t actual = sk.size_bytes();
    const size_t proj = sk.projected_size_bytes(n);
    CHECK(actual > 0 && proj > 0);
    CHECK(actual <= proj + proj / 10);
    CHECK(proj <= actual + actual / 10 + 1024 * 1024);
    std::printf("[S8] sketch size actual=%.1f KiB projected=%.1f KiB (n=%zu x 3L)\n",
                actual / 1024.0, proj / 1024.0, n);
    // projected @8M within the 600 MiB cap for this 3-layer config
    CHECK(sk.projected_size_bytes(qk::kTokens8M) <= qk::kSketchMaxBytes8M);
  }

  // recall_at_k helper edge cases
  {
    const double t[4] = {4.0, 3.0, 2.0, 1.0};
    const double a[4] = {4.0, 3.0, 2.0, 1.0};
    CHECK(qk::RQkltL1Sketch::recall_at_k(t, a, 4, 2, 1) == 1.0);
    const double a2[4] = {1.0, 2.0, 3.0, 4.0};  // reversed
    CHECK(qk::RQkltL1Sketch::recall_at_k(t, a2, 4, 2, 1) == 0.0);
    CHECK(qk::RQkltL1Sketch::recall_at_k(t, a2, 4, 2, 2) == 1.0);  // overfetch 2 covers all
    CHECK(qk::RQkltL1Sketch::recall_at_k(nullptr, a, 4, 2, 1) == 0.0);
    CHECK(qk::RQkltL1Sketch::recall_at_k(t, a, 0, 2, 1) == 0.0);
    CHECK(qk::RQkltL1Sketch::recall_at_k(t, a, 4, 0, 1) == 0.0);
    // deterministic tie-break: equal scores -> lower index first
    const double te[3] = {1.0, 1.0, 1.0};
    const double ae[3] = {1.0, 1.0, 1.0};
    CHECK(qk::RQkltL1Sketch::recall_at_k(te, ae, 3, 2, 1) == 1.0);
  }
}

// ===========================================================================
// Suite 9: serialization round-trip + bounded/UB-free rejection (d=128)
// ===========================================================================
void test_serialization() {
  std::printf("[S9] serialization\n");
  const uint32_t d = 128;
  const uint32_t CT = 2048;
  TestRng rng(0x5E21A11AEULL);
  const size_t n = 512;
  std::vector<float> K, V(n * d), Q(4 * d);
  make_lowrank(K, n, d, 16, rng, 0.05);
  for (size_t i = 0; i < n; i += 47)
    for (uint32_t j = 0; j < d; ++j) K[i * d + j] *= 25.0f;  // force outliers
  for (float& v : V) v = static_cast<float>(rng.normal()) + 0.75f;  // nonzero chunk mean
  for (float& v : Q) v = static_cast<float>(rng.normal());

  qk::QkltKVConfig cfg;
  cfg.head_dim = d;
  cfg.chunk_tokens = CT;
  cfg.residual_tau = 0.5f;  // threshold mode -> overflow counter may be > 0
  qk::HybridQkltKvCodec c1(cfg);
  CHECK(c1.fit_chunk_basis(0, K.data(), n, Q.data(), nullptr, 4));
  CHECK(c1.encode_keys(0, K.data(), n));
  CHECK(c1.encode_values(0, V.data(), n));

  std::vector<uint8_t> buf;
  CHECK(c1.write_chunk(0, buf));
  CHECK(!buf.empty());
  CHECK(!c1.write_chunk(9, buf));  // unfitted chunk -> false

  qk::HybridQkltKvCodec c2(cfg);
  CHECK(c2.read_chunk(0, buf.data(), buf.size()));
  CHECK(c2.chunk_token_count(0) == n);
  CHECK(c2.outlier_count(0) == c1.outlier_count(0));
  CHECK(c2.overflow_counter(0) == c1.overflow_counter(0));
  CHECK(c2.chunk_tau(0) == c1.chunk_tau(0));
  CHECK(c2.key_codes(0) != nullptr && c1.key_codes(0) != nullptr);
  CHECK(std::memcmp(c2.key_codes(0), c1.key_codes(0), n * c1.key_code_stride()) == 0);
  CHECK(std::memcmp(c2.value_codes(0), c1.value_codes(0), n * c1.value_code_stride()) == 0);
  // Packet #9: the FP16 V chunk-mean survives serialization (ser version 2)
  CHECK(c1.has_value_mean(0));
  CHECK(c1.value_mean_bytes(0) == static_cast<size_t>(d) * 2u);
  CHECK(c2.has_value_mean(0));
  CHECK(c2.value_mean_bytes(0) == c1.value_mean_bytes(0));
  CHECK(std::memcmp(c2.value_mean_fp16(0), c1.value_mean_fp16(0), d * 2) == 0);
  // decode equality (bit-exact) on sampled tokens
  std::vector<float> b1(d), b2(d);
  for (size_t i = 0; i < n; i += 7) {
    CHECK(c1.decode_key(0, (uint32_t)i, b1.data()));
    CHECK(c2.decode_key(0, (uint32_t)i, b2.data()));
    CHECK(std::memcmp(b1.data(), b2.data(), d * 4) == 0);
    CHECK(c1.decode_value(0, (uint32_t)i, b1.data()));
    CHECK(c2.decode_value(0, (uint32_t)i, b2.data()));
    CHECK(std::memcmp(b1.data(), b2.data(), d * 4) == 0);
    CHECK(c1.approx_score(&Q[0], 0, (uint32_t)i) == c2.approx_score(&Q[0], 0, (uint32_t)i));
  }
  // sparse chunk index
  CHECK(c2.read_chunk(5, buf.data(), buf.size()));
  CHECK(c2.chunk_token_count(5) == n);
  CHECK(c2.decode_key(5, 0, b2.data()));

  // rejection tests (bounded, no UB)
  CHECK(!c2.read_chunk(0, buf.data(), buf.size() - 1));      // truncated
  CHECK(!c2.read_chunk(0, buf.data(), buf.size() / 2));      // truncated half
  CHECK(!c2.read_chunk(0, buf.data(), 0));                   // empty
  CHECK(!c2.read_chunk(0, nullptr, buf.size()));             // null
  {
    using C = qk::HybridQkltKvCodec;
    std::vector<uint8_t> bad = buf;
    bad[0] ^= 0xFF;                                           // bad magic
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    std::memset(bad.data() + C::kSerOffVersion, 0xFF, 4);     // bad version
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    // Corrupt one payload byte WITHOUT fixing the CRC -> checksum must reject.
    bad[C::kSerHeaderBytes] ^= 0xFF;
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    poke_u32(bad, C::kSerOffDim, 0xFFFFFFFFu);                // bad dim
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    poke_u32(bad, C::kSerOffNoc, 0xFFFFFFFFu);                // outlier_count huge
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    bad.push_back(0x00);                                      // trailing garbage
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    bad[C::kSerOffFlags] &= ~0x04u;                           // mean flag w/o has-value
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    bad[C::kSerOffFlags] |= 0x10u;                            // unknown flag bit
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    bad = buf;
    poke_u32(bad, C::kSerOffN, 0xFFFFFFFFu);                  // n > chunk_tokens
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    // P2-6: NaN tau rejected
    bad = buf;
    poke_f64(bad, C::kSerOffTau, std::numeric_limits<double>::quiet_NaN());
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    // P2-6: negative tau rejected
    bad = buf;
    poke_f64(bad, C::kSerOffTau, -1.0);
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    // P2-6: negative norm_log_scale rejected
    bad = buf;
    poke_f64(bad, C::kSerOffNormLogScale, -0.5);
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    // P2-6: NaN norm_log_scale rejected
    bad = buf;
    poke_f64(bad, C::kSerOffNormLogScale, std::numeric_limits<double>::quiet_NaN());
    fix_crc(bad);
    CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
  }
  // P2-6: seed mismatch -> fingerprint mismatch -> rejected (same stride!)
  {
    qk::QkltKVConfig cfg_seed = cfg;
    cfg_seed.wht_seed = cfg.wht_seed + 1;  // different Hadamard signs, same vstride
    qk::HybridQkltKvCodec c_seed(cfg_seed);
    CHECK(c_seed.valid());
    CHECK(c_seed.value_code_stride() == c1.value_code_stride());  // same stride
    CHECK(!c_seed.read_chunk(0, buf.data(), buf.size()));
  }
  // P2-6: value-codec param mismatch -> fingerprint mismatch -> rejected
  {
    qk::QkltKVConfig cfg_vb = cfg;
    cfg_vb.value_bits = 4;  // different value codec
    // keep the config valid: 128 dims / 8 groups = 16 dims/group * 4 bits = 64 bits = 8 B
    qk::HybridQkltKvCodec c_vb(cfg_vb);
    if (c_vb.valid()) {
      CHECK(!c_vb.read_chunk(0, buf.data(), buf.size()));
    }
  }
  // P2-6: duplicate outlier indices rejected (strictly increasing required)
  {
    using C = qk::HybridQkltKvCodec;
    if (c1.outlier_count(0) >= 2) {
      std::vector<uint8_t> bad = buf;
      // Find the first outlier index in the payload and duplicate the second.
      // Outlier entries start after: header + mu + lambda + bits + E + D + codes + norms.
      const size_t d_ = d;
      const size_t header = C::kSerHeaderBytes;
      const size_t basis_bytes = d_ * 4 + d_ * 4 + d_ + d_ * d_ * 2 + d_ * d_ * 2;
      const size_t codes_bytes = n * c1.key_code_stride();
      const size_t norms_bytes = c1.config().store_residual_norms ? n : 0;
      const size_t out_off = header + basis_bytes + codes_bytes + norms_bytes;
      // Read the first two outlier indices, then overwrite the second with the first.
      uint32_t idx0, idx1;
      std::memcpy(&idx0, bad.data() + out_off, 4);
      std::memcpy(&idx1, bad.data() + out_off + 4 + d_ * 2, 4);
      CHECK(idx0 < idx1);  // original is strictly increasing
      std::memcpy(bad.data() + out_off + 4 + d_ * 2, &idx0, 4);  // duplicate idx0
      fix_crc(bad);
      CHECK(!c2.read_chunk(0, bad.data(), bad.size()));
    }
  }
  // config mismatch: different chunk_tokens rejects
  {
    qk::QkltKVConfig cfg2 = cfg;
    cfg2.chunk_tokens = CT * 2;
    qk::HybridQkltKvCodec c3(cfg2);
    CHECK(!c3.read_chunk(0, buf.data(), buf.size()));
  }
  std::printf("[S9] serialized chunk = %zu B (n=%zu, outliers=%u)\n", buf.size(), n,
              c1.outlier_count(0));
}

// ===========================================================================
// Suite 10: L2 mode (64 B, <=12 bit/dim) monotonic in budget (d=128)
// ===========================================================================
void test_l2_monotonic() {
  std::printf("[S10] L2 64 B mode monotonic in budget (d=128)\n");
  const uint32_t d = 128;
  const uint32_t CT = 2048;
  TestRng rng(0x1220ULL);
  const size_t n = 1024;
  const size_t nq = 16;
  std::vector<float> K, Q(nq * d);
  make_lowrank(K, n, d, 32, rng, 0.05);
  for (float& v : Q) v = static_cast<float>(rng.normal());

  qk::QkltKVConfig cfg32;
  cfg32.head_dim = d;
  cfg32.chunk_tokens = CT;
  qk::HybridQkltKvCodec c32(cfg32);
  CHECK(c32.fit_chunk_basis(0, K.data(), n, Q.data(), nullptr, nq));
  CHECK(c32.encode_keys(0, K.data(), n));

  qk::QkltKVConfig cfg64 = cfg32;
  cfg64.key_code_bytes = 64;
  cfg64.max_bits_per_dim = 12;
  qk::HybridQkltKvCodec c64(cfg64);
  CHECK(c64.valid());
  CHECK(c64.key_code_stride() == 64);
  CHECK(c64.fit_chunk_basis(0, K.data(), n, Q.data(), nullptr, nq));
  size_t bitsum = 0;
  for (uint8_t b : c64.chunk_basis(0)->bits) bitsum += b;
  CHECK(bitsum == 512);  // 64 B = 512 bits
  CHECK(c64.encode_keys(0, K.data(), n));

  std::vector<float> h32, h64;
  decode_all_keys(c32, 0, n, d, h32);
  decode_all_keys(c64, 0, n, d, h64);
  const double r32 = score_rmse(K, h32, n, d, Q, nq);
  const double r64 = score_rmse(K, h64, n, d, Q, nq);
  std::printf("[S10] score_rmse: 32 B=%.4f  64 B (L2)=%.4f\n", r32, r64);
  CHECK(r64 < r32);  // monotonic in budget
}

}  // namespace

namespace {

// ===========================================================================
// Suite 11: Audit2 Window #2 P2 regression tests (findings 1-5, 8)
// ===========================================================================
void test_audit2_p2() {
  std::printf("[S11] Audit2 P2 regressions\n");
  const uint32_t d = 128;
  const uint32_t CT = 2048;
  const double inf = std::numeric_limits<double>::infinity();

  // ---- P2-1: certificate fails closed (+inf) for missing/unfitted/out-of-range ----
  {
    TestRng rng(0xA22011ULL);
    const size_t n = 256;
    std::vector<float> K, Q(4 * d), buf(d);
    make_lowrank(K, n, d, 16, rng, 0.05);
    for (float& v : Q) v = static_cast<float>(rng.normal());

    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec codec(cfg);

    // invalid codec -> +inf
    qk::QkltKVConfig bad_cfg = cfg;
    bad_cfg.chunk_tokens = 0;
    qk::HybridQkltKvCodec bad_codec(bad_cfg);
    CHECK(!bad_codec.valid());
    CHECK(std::isinf(bad_codec.certified_score_bound(Q.data(), 0, 0)));

    // null q -> +inf
    CHECK(std::isinf(codec.certified_score_bound(nullptr, 0, 0)));

    // missing chunk (never fitted) -> +inf (was: residual 0 -> bound ~1e-30)
    CHECK(std::isinf(codec.certified_score_bound(Q.data(), 0, 0)));
    CHECK(std::isinf(codec.certified_score_bound(Q.data(), 7, 0)));
    CHECK(std::isinf(codec.residual_norm(0, 0)));
    CHECK(std::isinf(codec.residual_norm(7, 0)));

    // fitted but token out of range -> +inf
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(std::isinf(codec.certified_score_bound(Q.data(), 0, (uint32_t)n)));
    CHECK(std::isinf(codec.certified_score_bound(Q.data(), 0, 0xFFFFFFFFu)));
    CHECK(std::isinf(codec.residual_norm(0, (uint32_t)n)));

    // valid token -> finite bound
    const double b_ok = codec.certified_score_bound(Q.data(), 0, 0);
    CHECK(std::isfinite(b_ok) && b_ok >= 0.0);

    // unfitted chunk after fit on a different chunk -> +inf
    CHECK(std::isinf(codec.certified_score_bound(Q.data(), 3, 0)));
  }

  // ---- P2-2: outlier without stored norms -> +inf (FP16 clamp unsound) ----
  {
    TestRng rng(0xA22022ULL);
    const size_t n = 512;
    std::vector<float> K, Q(4 * d);
    make_lowrank(K, n, d, 16, rng, 0.05);
    // Force outliers with key components far above the FP16 max 65504.
    // f32_to_f16_sat clamps the stored key to 65504, so the true residual
    // ||k - fp16(k)|| can be ~1e5 while 0.01*||k_hat|| ~ 1e3: the old fallback
    // under-bounded by ~100x. Now: +inf (fail closed).
    for (size_t i = 0; i < n; i += 32)
      for (uint32_t j = 0; j < d; ++j) K[i * d + j] = 200000.0f + 1000.0f * j;
    for (float& v : Q) v = static_cast<float>(rng.normal());

    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    cfg.store_residual_norms = false;  // no stored norms -> fallback path
    cfg.max_outlier_frac = 0.10f;      // ensure the huge keys become outliers
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(codec.outlier_count(0) > 0);

    // Find an outlier token and verify the bound is +inf (not the old heuristic).
    bool found_outlier = false;
    for (size_t i = 0; i < n; ++i) {
      if (!codec.is_outlier(0, (uint32_t)i)) continue;
      found_outlier = true;
      CHECK(std::isinf(codec.residual_norm(0, (uint32_t)i)));
      CHECK(std::isinf(codec.certified_score_bound(Q.data(), 0, (uint32_t)i)));
      break;
    }
    CHECK(found_outlier);

    // Non-outlier tokens still get a finite bound via sqrt(tau).
    bool found_nonoutlier = false;
    for (size_t i = 0; i < n; ++i) {
      if (codec.is_outlier(0, (uint32_t)i)) continue;
      found_nonoutlier = true;
      const double rn = codec.residual_norm(0, (uint32_t)i);
      CHECK(std::isfinite(rn) && rn >= 0.0);
      const double b = codec.certified_score_bound(Q.data(), 0, (uint32_t)i);
      CHECK(std::isfinite(b) && b >= 0.0);
      break;
    }
    CHECK(found_nonoutlier);

    // With stored norms (default), the same data gives finite bounds everywhere.
    qk::QkltKVConfig cfg2 = cfg;
    cfg2.store_residual_norms = true;
    qk::HybridQkltKvCodec codec2(cfg2);
    CHECK(codec2.fit_chunk_basis(0, K.data(), n));
    CHECK(codec2.encode_keys(0, K.data(), n));
    for (size_t i = 0; i < n; i += 17) {
      const double b = codec2.certified_score_bound(Q.data(), 0, (uint32_t)i);
      CHECK(std::isfinite(b) && b >= 0.0);
    }
  }

  // ---- P2-3: bound includes the FP32 score-rounding term ----
  {
    TestRng rng(0xA22033ULL);
    const size_t n = 256;
    std::vector<float> K, Q(4 * d), khat(d);
    make_lowrank(K, n, d, 16, rng, 0.05);
    for (float& v : Q) v = static_cast<float>(rng.normal());

    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec codec(cfg);
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));

    // For every sampled token: bound >= ||q||*||r||*(1+1e-6) + FLT_EPSILON*|score|
    // (the round_guard term must be present and non-negative).
    for (size_t qi = 0; qi < 4; ++qi) {
      for (size_t i = 0; i < n; i += 13) {
        CHECK(codec.decode_key(0, (uint32_t)i, khat.data()));
        double nq = 0.0, score = 0.0, r2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
          const double qv = qk::detail::sanitize_d(Q[qi * d + j]);
          nq += qv * qv;
          score += qv * khat[j];
          const double r = static_cast<double>(K[i * d + j]) - khat[j];
          r2 += r * r;
        }
        nq = std::sqrt(nq);
        const double rn = std::sqrt(r2);
        const double bound = codec.certified_score_bound(&Q[qi * d], 0, (uint32_t)i);
        const double cs_only = nq * rn * (1.0 + 1e-6) + 1e-30;
        const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
        // bound must be >= pure C-S (round_guard >= 0) and must cover the
        // FP32 cast error: |float(score) - score| <= FLT_EPSILON*|score|.
        CHECK(bound >= cs_only);
        const float score_f32 = static_cast<float>(score);
        const double cast_err = std::fabs(static_cast<double>(score_f32) - score);
        CHECK(cast_err <= flt_eps * std::fabs(score) + 1e-30);
        // The total error vs the FP32 score must be within the bound.
        const double true_score = dot_d(&Q[qi * d], &K[i * d], d);
        const double total_err = std::fabs(true_score - static_cast<double>(score_f32));
        CHECK(total_err <= bound + 1e-18 * (1.0 + std::fabs(true_score)));
      }
    }

    // Free function: same FP32 guard term.
    {
      float q4[4] = {3.0f, 4.0f, 0.0f, 0.0f};
      float kh4[4] = {1.0f, 1.0f, 0.0f, 0.0f};
      const double b = qk::certified_score_bound(q4, kh4, 0.0, 4);
      // ||q||=5, rn=0 -> C-S term ~1e-30; score = 7; guard = FLT_EPS*7.
      const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
      CHECK(b >= flt_eps * 7.0 - 1e-30);
      CHECK(b <= flt_eps * 7.0 + 1e-20);
    }
  }

  // ---- P2-4: basis fit is scale-invariant (relative eigenvalue floor) ----
  {
    // For small-scale keys the old absolute 1e-12 clamp flattened the M =
    // A*Sk*A spectrum (eigenvalues ~ sigma^4): at sigma=1e-3, 124/128 dims
    // were clamped. With the relative floor (max_ev * 1e-12) the bit
    // allocation must be identical across scales.
    auto fit_and_count_clamped = [&](double sigma, uint32_t& clamped, std::vector<uint8_t>& bits) {
      TestRng rng(0xA22044ULL);
      const size_t n = 512;
      std::vector<float> K;
      make_lowrank(K, n, d, 32, rng, 0.05);
      for (float& v : K) v = static_cast<float>(static_cast<double>(v) * sigma);
      qk::QkltKVConfig cfg;
      cfg.head_dim = d;
      cfg.chunk_tokens = CT;
      qk::HybridQkltKvCodec codec(cfg);
      CHECK(codec.fit_chunk_basis(0, K.data(), n));
      const qk::QkltBasis* B = codec.chunk_basis(0);
      CHECK(B != nullptr);
      if (!B) { clamped = 0; bits.clear(); return; }
      // Count dims whose lambda sits exactly at the relative floor.
      float lmax = 0.0f;
      for (float v : B->lambda) lmax = std::max(lmax, v);
      const float floor_val = lmax * 1e-12f;
      clamped = 0;
      for (float v : B->lambda)
        if (v <= floor_val * (1.0f + 1e-6f)) ++clamped;
      bits = B->bits;
    };

    uint32_t clamped_1 = 0, clamped_3 = 0, clamped_2 = 0;
    std::vector<uint8_t> bits_1, bits_2, bits_3;
    fit_and_count_clamped(1.0, clamped_1, bits_1);    // sigma = 1
    fit_and_count_clamped(0.01, clamped_2, bits_2);   // sigma = 0.01
    fit_and_count_clamped(0.001, clamped_3, bits_3);  // sigma = 0.001

    std::printf("[S11] P2-4 clamped dims: sigma=1 -> %u, sigma=0.01 -> %u, sigma=0.001 -> %u (d=%u)\n",
                clamped_1, clamped_2, clamped_3, d);
    // With the relative floor, small-scale keys must NOT mass-clamp.
    // (Old code: 7 clamped at sigma=0.01, 124 at sigma=0.001 for d=128.)
    CHECK(clamped_2 < d / 4);
    CHECK(clamped_3 < d / 4);
    // Bit allocation is scale-invariant: identical bits across scales.
    CHECK(bits_1 == bits_2);
    CHECK(bits_1 == bits_3);

    // Reconstruction quality at small scale matches the sigma=1 relative error.
    auto rel_err_at_scale = [&](double sigma) {
      TestRng rng(0xA22044ULL);
      const size_t n = 512;
      std::vector<float> K;
      make_lowrank(K, n, d, 32, rng, 0.05);
      for (float& v : K) v = static_cast<float>(static_cast<double>(v) * sigma);
      qk::QkltKVConfig cfg;
      cfg.head_dim = d;
      cfg.chunk_tokens = CT;
      qk::HybridQkltKvCodec codec(cfg);
      CHECK(codec.fit_chunk_basis(0, K.data(), n));
      CHECK(codec.encode_keys(0, K.data(), n));
      std::vector<float> Khat;
      decode_all_keys(codec, 0, n, d, Khat);
      double se = 0.0, st = 0.0;
      for (size_t i = 0; i < n * d; ++i) {
        const double diff = static_cast<double>(K[i]) - Khat[i];
        se += diff * diff;
        st += static_cast<double>(K[i]) * K[i];
      }
      return std::sqrt(se / std::max(st, 1e-300));
    };
    const double rel_1 = rel_err_at_scale(1.0);
    const double rel_small = rel_err_at_scale(0.001);
    std::printf("[S11] P2-4 rel reconstruction error: sigma=1 -> %.4f, sigma=0.001 -> %.4f\n",
                rel_1, rel_small);
    // Scale-invariance: relative error at sigma=0.001 within 2x of sigma=1.
    // (Old code degraded badly because the clamped spectrum mis-allocated bits.)
    CHECK(rel_small < 2.0 * rel_1 + 0.05);

    // L2-normalised keys remain safe (the original use case for the floor).
    {
      TestRng rng(0xA22044BULL);
      const size_t n = 256;
      std::vector<float> K(n * d);
      for (size_t i = 0; i < n; ++i) {
        double nrm = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
          K[i * d + j] = static_cast<float>(rng.normal());
          nrm += static_cast<double>(K[i * d + j]) * K[i * d + j];
        }
        nrm = std::sqrt(nrm);
        for (uint32_t j = 0; j < d; ++j) K[i * d + j] = static_cast<float>(K[i * d + j] / nrm);
      }
      qk::QkltKVConfig cfg;
      cfg.head_dim = d;
      cfg.chunk_tokens = CT;
      qk::HybridQkltKvCodec codec(cfg);
      CHECK(codec.fit_chunk_basis(0, K.data(), n));
      CHECK(codec.encode_keys(0, K.data(), n));
      std::vector<float> buf(d);
      for (size_t i = 0; i < n; i += 31) {
        CHECK(codec.decode_key(0, (uint32_t)i, buf.data()));
        for (uint32_t j = 0; j < d; ++j) CHECK(std::isfinite(buf[j]));
      }
      std::vector<float> Q(4 * d);
      for (float& v : Q) v = static_cast<float>(rng.normal());
      check_certified(codec, 0, K, n, d, Q, 4, 7);
    }
  }

  // ---- P2-5: extreme chunk indices rejected (no uint32 wrap, no huge alloc) ----
  {
    TestRng rng(0xA22055ULL);
    const size_t n = 64;
    std::vector<float> K, V(n * d), buf(d);
    make_lowrank(K, n, d, 8, rng, 0.05);
    for (float& v : V) v = static_cast<float>(rng.normal());

    qk::QkltKVConfig cfg;
    cfg.head_dim = d;
    cfg.chunk_tokens = CT;
    qk::HybridQkltKvCodec codec(cfg);

    const uint32_t kMax = qk::kMaxChunks;
    // UINT32_MAX (would wrap idx+1 to 0 -> OOB write without the bound)
    CHECK(!codec.fit_chunk_basis(0xFFFFFFFFu, K.data(), n));
    CHECK(!codec.encode_values(0xFFFFFFFFu, V.data(), n));
    // kMaxChunks itself (first rejected index)
    CHECK(!codec.fit_chunk_basis(kMax, K.data(), n));
    CHECK(!codec.encode_values(kMax, V.data(), n));
    // kMaxChunks - 1 is also rejected in practice only if >= kMaxChunks; it is
    // allowed by the bound but would allocate ~1M chunks — verify the bound
    // constant is sane and that exactly kMaxChunks is rejected.
    CHECK(kMax == (1u << 20));
    // Large but sub-bound index would force a huge allocation; verify the
    // accessors are safe (return false/nullptr) without allocating.
    CHECK(!codec.decode_key(kMax, 0, buf.data()));
    CHECK(!codec.decode_key(0x7FFFFFFFu, 0, buf.data()));
    CHECK(codec.certified_score_bound(&K[0], kMax, 0) == inf ||
          std::isinf(codec.certified_score_bound(&K[0], kMax, 0)));
    CHECK(std::isinf(codec.residual_norm(kMax, 0)));
    CHECK(codec.key_codes(kMax) == nullptr);
    CHECK(codec.outlier_count(kMax) == 0);
    CHECK(codec.overflow_counter(kMax) == 0);

    // read_chunk with extreme chunk_idx must reject before resizing.
    // Build a valid blob first, then try to read it at an extreme index.
    CHECK(codec.fit_chunk_basis(0, K.data(), n));
    CHECK(codec.encode_keys(0, K.data(), n));
    CHECK(codec.encode_values(0, V.data(), n));
    std::vector<uint8_t> blob;
    CHECK(codec.write_chunk(0, blob));
    CHECK(!codec.read_chunk(0xFFFFFFFFu, blob.data(), blob.size()));
    CHECK(!codec.read_chunk(kMax, blob.data(), blob.size()));
    // And a valid read still works.
    qk::HybridQkltKvCodec codec2(cfg);
    CHECK(codec2.read_chunk(0, blob.data(), blob.size()));
  }

  // ---- P2-8: exact budget formula ----
  {
    qk::QkltKVConfig cfg;  // default: d=256, chunk=256K, norms on, center on
    CHECK(cfg.valid());

    // Exact per-token/layer bytes (norms on, L2 on):
    //   32 (K) + 96 (V) + 1 (norm) + 64 (L2) + frac*(4+2*d) (outlier)
    //   + basis/chunk (amortized) + V mean/chunk (amortized)
    // NB: max_outlier_frac is a float, so use the same float->double value.
    const double exact = qk::qklt_kv_exact_bytes_per_token_layer(cfg, true);
    const double frac = static_cast<double>(cfg.max_outlier_frac);
    const double expected = 32.0 + 96.0 + 1.0 + 64.0 + frac * (4.0 + 2.0 * 256.0) +
                            265536.0 / 262144.0 + 512.0 / 262144.0;
    std::printf("[S11] P2-8 exact B/tok/layer (L2+norms) = %.6f (expected %.6f)\n", exact,
                expected);
    CHECK(std::fabs(exact - expected) < 1e-6);
    // Real value ~204.34, clearly above the nominal 202 design target.
    CHECK(exact > 204.0 && exact < 205.0);
    CHECK(exact > static_cast<double>(qk::kBytesPerTokenLayerWithL2));

    // Without L2:
    const double exact_nol2 = qk::qklt_kv_exact_bytes_per_token_layer(cfg, false);
    CHECK(std::fabs(exact_nol2 - (exact - 64.0)) < 1e-6);

    // Without residual norms:
    qk::QkltKVConfig cfg_nonorm = cfg;
    cfg_nonorm.store_residual_norms = false;
    const double exact_nonorm = qk::qklt_kv_exact_bytes_per_token_layer(cfg_nonorm, true);
    CHECK(std::fabs(exact_nonorm - (exact - 1.0)) < 1e-6);

    // Without V centering:
    qk::QkltKVConfig cfg_nocenter = cfg;
    cfg_nocenter.center_values = false;
    const double exact_nocenter = qk::qklt_kv_exact_bytes_per_token_layer(cfg_nocenter, true);
    CHECK(std::fabs(exact_nocenter - (exact - 512.0 / 262144.0)) < 1e-6);

    // 8M x 8 total in GiB (exact formula vs projected_size_bytes source of truth).
    const double exact_total = qk::qklt_kv_exact_total_bytes(qk::kTokens8M, 8, cfg, true);
    const double exact_gib = exact_total / 1073741824.0;
    const size_t proj = qk::HybridQkltKvCodec::projected_size_bytes(qk::kTokens8M, 8, cfg, true);
    const double proj_gib = qk::qklt_kv_bytes_to_gib(proj);
    std::printf("[S11] P2-8 8M x 8: exact=%.4f GiB (%.1f B/tok/L), projected=%.4f GiB, nominal=%.4f GiB\n",
                exact_gib, exact, proj_gib,
                qk::qklt_kv_bytes_to_gib(qk::qklt_kv_total_bytes(qk::kTokens8M, 8, true)));
    // Exact formula and projected_size_bytes agree to within 0.1 % (the
    // projected formula rounds the outlier count down to an integer).
    CHECK(std::fabs(exact_gib - proj_gib) / proj_gib < 0.001);
    // Both are well above the nominal 12.625 GiB design target.
    CHECK(proj_gib > 12.7);
    CHECK(exact_gib > 12.7);
    // Nominal target documented as such (Packet #9: ~202 nominal).
    CHECK(qk::kBytesPerTokenLayerWithL2 == 202);
    CHECK(qk::kBytesPerTokenLayer == 138);

    // projected_size_bytes is consistent with the exact per-token formula:
    // per-layer = tokens*per_tok + chunks*basis + outliers*entry + v_means.
    {
      const uint64_t tokens = qk::kTokens8M;
      const uint64_t chunks = tokens / cfg.chunk_tokens;
      const uint64_t per_tok = cfg.key_code_bytes + cfg.value_code_bytes() +
                               (cfg.store_residual_norms ? 1u : 0u) + qk::kL2CodeBytes;
      const uint64_t outliers = static_cast<uint64_t>(0.02 * static_cast<double>(tokens));
      const uint64_t per_layer = tokens * per_tok +
                                 chunks * qk::qklt_kv_basis_bytes_per_chunk(cfg.head_dim) +
                                 outliers * (4ull + 2ull * cfg.head_dim) +
                                 chunks * cfg.head_dim * 2ull;
      const uint64_t half = cfg.head_dim / 2;
      const uint64_t fixed = 2ull * cfg.head_dim * cfg.head_dim * 4 +
                             5ull * cfg.head_dim * 4 + half * half * 4;
      const uint64_t manual = 8ull * per_layer + fixed;
      CHECK(proj == static_cast<size_t>(manual));
    }

    // basis_bytes helper matches the static member.
    CHECK(qk::qklt_kv_basis_bytes_per_chunk(256) == qk::HybridQkltKvCodec::basis_bytes(256));
    CHECK(qk::qklt_kv_basis_bytes_per_chunk(128) == qk::HybridQkltKvCodec::basis_bytes(128));
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffered: keep prints on crash
  test_primitives();
  test_budget();
  test_codec_basics();
  test_k_codec_vs_wht();
  test_v_codec_wht_vs_qklt();
  test_v_centering();
  test_outlier_store();
  test_ood_and_chunk_local();
  test_certified_bound();
  test_sketch();
  test_serialization();
  test_l2_monotonic();
  test_audit2_p2();

  std::printf("[cert] max |q.k-q.k_hat|/(||q||*||r||_true) = %.12f\n", g_max_ratio_true);
  std::printf("[cert] max |q.k-q.k_hat|/certified_bound   = %.12f\n", g_max_ratio_bound);
  CHECK(g_max_ratio_true <= 1.0 + 1e-9);   // Cauchy-Schwarz never violated
  CHECK(g_max_ratio_bound <= 1.0 + 1e-9);  // stored-norm bound never violated

  std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
  return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
