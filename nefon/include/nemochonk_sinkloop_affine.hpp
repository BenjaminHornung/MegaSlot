#pragma once

// SinkLoop (arXiv:2612.26528) support for Core v7++ V4 Tail-Only Prefill:
//   - 4-BOS anchor pinning + lazy-deepening split-span planner       (SinkLoopPrefillPlan)
//   - Pre-RoPE moment-matching affine calibration / application      (SinkLoopAffineParams)
//   - Class-keyed 128-bit prefix-cache mix-in (arXiv:2612.41143)     (mix_loop_writer_class)
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies, no
// dependency on any other nemochonk header). Namespace: hf::nemochonk::sinkloop.
//
// Runtime opt-in (read by the Phase-B wiring, NOT by this header): NEFON_SINKLOOP=1.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace sinkloop {

// ---------------------------------------------------------------------------
// 1. Split-span prefill planner
// ---------------------------------------------------------------------------

enum class SpanKind : uint8_t {
    BosPin     = 0,  // K=2, [0, bos_pin): attention-sink anchors
    LazyDeepen = 1,  // K=2, top-rho early-prefix positions by K=1 tail attention mass
    Tail       = 2,  // K=2, [N - tail_len, N)
    Shallow    = 3,  // K=1, remaining early prefix
};

struct Span {
    uint32_t begin = 0;  // inclusive
    uint32_t end   = 0;  // exclusive
    SpanKind kind  = SpanKind::Shallow;
    uint32_t size() const noexcept { return end - begin; }
    bool deep() const noexcept { return kind != SpanKind::Shallow; }  // K=2
};

struct PlanConfig {
    uint32_t bos_pin  = 4;
    uint32_t tail_len = 512;  // 512 or 1024
    float    rho      = 0.0f; // fraction of the early prefix to lazily deepen (typ. 0.05 - 0.10)
};

// True iff `spans` is an exact, ordered, gap-free, overlap-free partition of [0, n)
// with no empty span and no out-of-bounds index.
inline bool validate_spans(const std::vector<Span>& spans, uint64_t n) noexcept {
    uint64_t cursor = 0;
    for (const Span& s : spans) {
        if (s.begin != cursor) return false;        // gap or overlap
        if (s.end <= s.begin) return false;         // empty / inverted
        if (static_cast<uint64_t>(s.end) > n) return false;  // out of bounds
        cursor = s.end;
    }
    return cursor == n;
}

class SinkLoopPrefillPlan {
public:
    enum class Status : uint8_t {
        Ok = 0,
        BadConfig,     // plan falls back to a single all-K=1 span (no deepening)
        BadAttention,  // rho > 0 but no usable attention mass: BOS + tail only
    };

    static constexpr uint32_t kMaxBosPin = 64;
    static constexpr float    kMaxRho    = 0.5f;

    // `attn_mass` is indexed by ABSOLUTE position (K=1 tail attention mass); only entries in
    // [bos_pin, tail_begin) are read. Non-finite entries are never selected.
    static SinkLoopPrefillPlan build(uint32_t n, const PlanConfig& cfg, const float* attn_mass = nullptr,
                                     size_t attn_len = 0) {
        SinkLoopPrefillPlan p;
        p.n_ = n;
        const bool cfg_ok = cfg.bos_pin <= kMaxBosPin && cfg.tail_len >= 1 && std::isfinite(cfg.rho) &&
                            cfg.rho >= 0.0f && cfg.rho <= kMaxRho && n <= (1u << 30);
        if (!cfg_ok) {
            p.status_ = Status::BadConfig;
            if (n > 0) p.spans_.push_back(Span{0, n, SpanKind::Shallow});
            return p;
        }
        const uint32_t bos_end    = std::min(cfg.bos_pin, n);
        const uint32_t tail_begin = (n > cfg.tail_len) ? std::max(n - cfg.tail_len, bos_end) : bos_end;
        p.bos_end_    = bos_end;
        p.tail_begin_ = tail_begin;

        std::vector<uint32_t> picked;
        const uint32_t cand = tail_begin - bos_end;
        if (cfg.rho > 0.0f && cand > 0) {
            if (!attn_mass || attn_len < tail_begin) {
                p.status_ = Status::BadAttention;
            } else {
                const uint32_t want = select_count(cand, cfg.rho);
                picked = select_lazy_deepen(attn_mass + bos_end, cand, want);
                for (uint32_t& x : picked) x += bos_end;  // back to absolute positions
            }
        }

        if (bos_end > 0) p.spans_.push_back(Span{0, bos_end, SpanKind::BosPin});
        uint32_t cur = bos_end;
        size_t i = 0;
        while (i < picked.size()) {
            const uint32_t a = picked[i];
            uint32_t b = a + 1;
            ++i;
            while (i < picked.size() && picked[i] == b) {
                ++b;
                ++i;
            }
            if (a > cur) p.spans_.push_back(Span{cur, a, SpanKind::Shallow});
            p.spans_.push_back(Span{a, b, SpanKind::LazyDeepen});
            cur = b;
        }
        if (tail_begin > cur) p.spans_.push_back(Span{cur, tail_begin, SpanKind::Shallow});
        if (n > tail_begin) p.spans_.push_back(Span{tail_begin, n, SpanKind::Tail});
        p.lazy_count_ = static_cast<uint32_t>(picked.size());
        return p;
    }

    // ceil(rho * cand), at least 1 when rho > 0, never more than cand.
    static uint32_t select_count(uint32_t cand, float rho) noexcept {
        if (cand == 0 || !(rho > 0.0f)) return 0;
        const double v = std::ceil(static_cast<double>(rho) * static_cast<double>(cand));
        return static_cast<uint32_t>(std::clamp(v, 1.0, static_cast<double>(cand)));
    }

    // Lazy-deepening selector: indices (relative to `mass`) of the `want` largest entries,
    // ascending. Ties break toward the lower position; non-finite entries are never chosen.
    static std::vector<uint32_t> select_lazy_deepen(const float* mass, uint32_t count, uint32_t want) {
        std::vector<uint32_t> idx;
        if (!mass || count == 0 || want == 0) return idx;
        idx.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (std::isfinite(mass[i])) idx.push_back(i);
        }
        want = std::min<uint32_t>(want, static_cast<uint32_t>(idx.size()));
        if (want == 0) return {};
        auto higher = [mass](uint32_t a, uint32_t b) noexcept {
            if (mass[a] != mass[b]) return mass[a] > mass[b];
            return a < b;
        };
        if (want < idx.size()) {
            std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(want), idx.end(), higher);
            idx.resize(want);
        }
        std::sort(idx.begin(), idx.end());
        return idx;
    }

    Status status() const noexcept { return status_; }
    uint32_t n() const noexcept { return n_; }
    uint32_t bos_end() const noexcept { return bos_end_; }
    uint32_t tail_begin() const noexcept { return tail_begin_; }
    uint32_t lazy_count() const noexcept { return lazy_count_; }
    const std::vector<Span>& spans() const noexcept { return spans_; }
    bool valid() const noexcept { return validate_spans(spans_, n_); }

    uint32_t deep_tokens() const noexcept {
        uint32_t t = 0;
        for (const Span& s : spans_) t += s.deep() ? s.size() : 0u;
        return t;
    }
    uint32_t shallow_tokens() const noexcept {
        uint32_t t = 0;
        for (const Span& s : spans_) t += s.deep() ? 0u : s.size();
        return t;
    }

    // Test / fault-injection access (mutation tests build broken plans through this).
    std::vector<Span>& mutable_spans_for_test() noexcept { return spans_; }

private:
    uint32_t n_          = 0;
    uint32_t bos_end_    = 0;
    uint32_t tail_begin_ = 0;
    uint32_t lazy_count_ = 0;
    Status   status_     = Status::Ok;
    std::vector<Span> spans_;
};

// ---------------------------------------------------------------------------
// 2. Pre-RoPE moment-matching affine map  K=1 -> K=2
//      k_hat2 = alpha * k1 + R_t b        v_hat2 = beta * v1 + d
// ---------------------------------------------------------------------------

struct SinkLoopAffineParams {
    static constexpr float kScaleMin = 0.1f;
    static constexpr float kScaleMax = 4.0f;

    uint32_t dim   = 0;
    float    alpha = 1.0f;
    float    beta  = 1.0f;
    std::vector<float> b;  // key offset, size dim
    std::vector<float> d;  // value offset, size dim

    // Step-0 parameters: the exact identity map.
    static SinkLoopAffineParams identity(uint32_t dim) {
        SinkLoopAffineParams p;
        p.dim = dim;
        p.b.assign(dim, 0.0f);
        p.d.assign(dim, 0.0f);
        return p;
    }

    bool is_identity() const noexcept {
        if (alpha != 1.0f || beta != 1.0f || b.size() != dim || d.size() != dim) return false;
        for (float x : b) if (x != 0.0f) return false;
        for (float x : d) if (x != 0.0f) return false;
        return true;
    }

    // Fail-closed validation: finite, alpha/beta in [0.1, 4.0], consistent sizes; optionally
    // exactly the step-0 identity.
    bool valid(bool require_identity = false) const noexcept {
        if (dim == 0 || b.size() != dim || d.size() != dim) return false;
        if (!std::isfinite(alpha) || !std::isfinite(beta)) return false;
        if (alpha < kScaleMin || alpha > kScaleMax || beta < kScaleMin || beta > kScaleMax) return false;
        for (float x : b) if (!std::isfinite(x)) return false;
        for (float x : d) if (!std::isfinite(x)) return false;
        return !require_identity || is_identity();
    }

    // NoPE (Core v7++ DSA): R_t = I. `out` may alias `k1`. Row-major [rows][dim].
    void apply_k_nope(const float* k1, float* out, size_t rows) const noexcept {
        for (size_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < dim; ++c) {
                out[r * dim + c] = alpha * k1[r * dim + c] + b[c];
            }
        }
    }

    // Portable RoPE hook: rot(position, const float* b, float* R_t_b) writes R_t b (size dim).
    template <class RopeFn>
    void apply_k_rope(const float* k1, float* out, size_t rows, const uint32_t* positions,
                      RopeFn&& rot) const {
        std::vector<float> rb(dim);
        for (size_t r = 0; r < rows; ++r) {
            rot(positions[r], b.data(), rb.data());
            for (uint32_t c = 0; c < dim; ++c) {
                out[r * dim + c] = alpha * k1[r * dim + c] + rb[c];
            }
        }
    }

    void apply_v(const float* v1, float* out, size_t rows) const noexcept {
        for (size_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < dim; ++c) {
                out[r * dim + c] = beta * v1[r * dim + c] + d[c];
            }
        }
    }
};

enum class CalibStatus : uint8_t {
    Ok = 0,
    TooFewSamples,  // < 2 rows
    Degenerate,     // zero K=1 variance
    NonFinite,      // NaN / Inf in the samples
    OutOfRange,     // alpha or beta outside [0.1, 4.0]
};

struct CalibResult {
    SinkLoopAffineParams params;  // identity unless status == Ok (fail-closed)
    CalibStatus status = CalibStatus::TooFewSamples;
    bool ok() const noexcept { return status == CalibStatus::Ok; }
};

// Streaming per-layer calibrator. Per-channel Welford moments (double) of K=1 and K=2 keys
// and values; closed form:
//   alpha = sqrt( sum_c Var(k2_c) / sum_c Var(k1_c) ),   b_c = mean(k2_c) - alpha * mean(k1_c)
//   beta  = sqrt( sum_c Var(v2_c) / sum_c Var(v1_c) ),   d_c = mean(v2_c) - beta  * mean(v1_c)
// so the mapped K=1 statistics reproduce the K=2 per-channel means and total variance exactly.
class AffineMomentCalibrator {
public:
    explicit AffineMomentCalibrator(uint32_t dim) : dim_(dim) {
        for (auto* v : {&mk1_, &mk2_, &mv1_, &mv2_, &sk1_, &sk2_, &sv1_, &sv2_}) v->assign(dim, 0.0);
    }

    uint32_t dim() const noexcept { return dim_; }
    uint64_t rows() const noexcept { return n_; }

    // Row-major [rows][dim], pre-RoPE. All four pointers are required.
    void add_rows(const float* k1, const float* k2, const float* v1, const float* v2, size_t rows) {
        if (!k1 || !k2 || !v1 || !v2) {
            poisoned_ = true;
            return;
        }
        for (size_t r = 0; r < rows; ++r) {
            ++n_;
            const double inv = 1.0 / static_cast<double>(n_);
            for (uint32_t c = 0; c < dim_; ++c) {
                const size_t i = r * dim_ + c;
                if (!std::isfinite(k1[i]) || !std::isfinite(k2[i]) || !std::isfinite(v1[i]) ||
                    !std::isfinite(v2[i])) {
                    poisoned_ = true;
                    continue;
                }
                welford(mk1_[c], sk1_[c], k1[i], inv);
                welford(mk2_[c], sk2_[c], k2[i], inv);
                welford(mv1_[c], sv1_[c], v1[i], inv);
                welford(mv2_[c], sv2_[c], v2[i], inv);
            }
        }
    }

    CalibResult finish() const {
        CalibResult res;
        res.params = SinkLoopAffineParams::identity(dim_);
        if (poisoned_) {
            res.status = CalibStatus::NonFinite;
            return res;
        }
        if (n_ < 2 || dim_ == 0) {
            res.status = CalibStatus::TooFewSamples;
            return res;
        }
        double vk1 = 0, vk2 = 0, vv1 = 0, vv2 = 0;
        for (uint32_t c = 0; c < dim_; ++c) {
            vk1 += sk1_[c];
            vk2 += sk2_[c];
            vv1 += sv1_[c];
            vv2 += sv2_[c];
        }
        if (!(vk1 > 1e-20) || !(vv1 > 1e-20)) {
            res.status = CalibStatus::Degenerate;
            return res;
        }
        const double a = std::sqrt(vk2 / vk1);
        const double be = std::sqrt(vv2 / vv1);
        if (!std::isfinite(a) || !std::isfinite(be) || a < SinkLoopAffineParams::kScaleMin ||
            a > SinkLoopAffineParams::kScaleMax || be < SinkLoopAffineParams::kScaleMin ||
            be > SinkLoopAffineParams::kScaleMax) {
            res.status = CalibStatus::OutOfRange;
            return res;
        }
        SinkLoopAffineParams p = SinkLoopAffineParams::identity(dim_);
        p.alpha = static_cast<float>(a);
        p.beta  = static_cast<float>(be);
        for (uint32_t c = 0; c < dim_; ++c) {
            p.b[c] = static_cast<float>(mk2_[c] - a * mk1_[c]);
            p.d[c] = static_cast<float>(mv2_[c] - be * mv1_[c]);
        }
        if (!p.valid()) {
            res.status = CalibStatus::OutOfRange;
            return res;
        }
        res.params = std::move(p);
        res.status = CalibStatus::Ok;
        return res;
    }

private:
    static void welford(double& mean, double& m2, float x, double inv_n) noexcept {
        const double delta = static_cast<double>(x) - mean;
        mean += delta * inv_n;
        m2 += delta * (static_cast<double>(x) - mean);
    }

    uint32_t dim_;
    uint64_t n_        = 0;
    bool     poisoned_ = false;
    std::vector<double> mk1_, mk2_, mv1_, mv2_;  // per-channel means
    std::vector<double> sk1_, sk2_, sv1_, sv2_;  // per-channel centered sums of squares
};

// Per-layer parameter bank.
struct SinkLoopAffineBank {
    std::vector<SinkLoopAffineParams> layers;

    static SinkLoopAffineBank identity(uint32_t n_layers, uint32_t dim) {
        SinkLoopAffineBank bank;
        bank.layers.assign(n_layers, SinkLoopAffineParams::identity(dim));
        return bank;
    }
    bool valid(bool require_identity = false) const noexcept {
        if (layers.empty()) return false;
        for (const auto& l : layers) {
            if (!l.valid(require_identity)) return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// 3. Class-keyed prefix-cache mix-in (arXiv:2612.41143)
// ---------------------------------------------------------------------------

enum class LoopWriterClass : uint8_t {
    K1         = 0,  // plain single-pass writer
    TailK2     = 1,  // tail-only deepening
    SinkLoopK2 = 2,  // BOS pin + lazy top-rho + tail deepening
    FullK2     = 3,  // every position deepened
};

struct Hash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    friend bool operator==(const Hash128& a, const Hash128& b) noexcept { return a.lo == b.lo && a.hi == b.hi; }
    friend bool operator!=(const Hash128& a, const Hash128& b) noexcept { return !(a == b); }
    friend bool operator<(const Hash128& a, const Hash128& b) noexcept {
        return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
    }
};

// Everything that changes the K=2 KV bytes belongs in the key; parameters that cannot
// affect a class are canonicalised to 0 so semantically equal entries still share.
struct LoopClassKey {
    LoopWriterClass cls = LoopWriterClass::K1;
    uint16_t bos_pin    = 0;
    uint32_t tail_len   = 0;
    uint16_t rho_permille = 0;

    LoopClassKey canonical() const noexcept {
        LoopClassKey k = *this;
        switch (cls) {
            case LoopWriterClass::K1:
            case LoopWriterClass::FullK2:
                k.bos_pin = 0; k.tail_len = 0; k.rho_permille = 0;
                break;
            case LoopWriterClass::TailK2:
                k.bos_pin = 0; k.rho_permille = 0;
                break;
            case LoopWriterClass::SinkLoopK2:
                break;
        }
        return k;
    }
    friend bool operator==(const LoopClassKey& a, const LoopClassKey& b) noexcept {
        const LoopClassKey x = a.canonical(), y = b.canonical();
        return x.cls == y.cls && x.bos_pin == y.bos_pin && x.tail_len == y.tail_len &&
               x.rho_permille == y.rho_permille;
    }

    static LoopClassKey sinkloop(uint32_t bos_pin, uint32_t tail_len, float rho) noexcept {
        LoopClassKey k;
        k.cls = LoopWriterClass::SinkLoopK2;
        k.bos_pin = static_cast<uint16_t>(std::min<uint32_t>(bos_pin, 0xFFFFu));
        k.tail_len = tail_len;
        k.rho_permille = static_cast<uint16_t>(std::clamp(std::lround(rho * 1000.0f), 0L, 1000L));
        return k;
    }
};

namespace detail {
inline uint64_t fmix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}
inline uint64_t rotl64(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }
}  // namespace detail

// Mixes the writer class (+ the parameters that matter for it) into a 128-bit prefix hash.
// Every class, including K=1, is mixed, so a raw prefix hash never aliases any class entry.
inline Hash128 mix_loop_writer_class(Hash128 h, const LoopClassKey& key) noexcept {
    const LoopClassKey k = key.canonical();
    const uint64_t w0 = static_cast<uint64_t>(k.cls) | (static_cast<uint64_t>(k.bos_pin) << 8) |
                        (static_cast<uint64_t>(k.rho_permille) << 24);
    const uint64_t w1 = static_cast<uint64_t>(k.tail_len) | (0x534C4F4F50434C53ull << 32);  // domain tag
    uint64_t a = h.lo;
    uint64_t b = h.hi;
    a = detail::fmix64(a ^ (w0 * 0x9E3779B97F4A7C15ull + 0xA0761D6478BD642Full));
    b = detail::fmix64(b ^ (w1 * 0xC2B2AE3D27D4EB4Full + 0xE7037ED1A0B428DBull) ^ detail::rotl64(a, 29));
    a = detail::fmix64(a ^ detail::rotl64(b, 31) ^ w0 ^ 0x8EBC6AF09C88C6E3ull);
    return Hash128{a, b};
}

inline Hash128 mix_loop_writer_class(Hash128 h, LoopWriterClass cls) noexcept {
    LoopClassKey k;
    k.cls = cls;
    return mix_loop_writer_class(h, k);
}

}  // namespace sinkloop
}  // namespace nemochonk
}  // namespace hf
