#include "nemochonk_w133_d_pca16_lmhead_selfcost.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace w = hf::nemochonk::w133d;

static_assert(sizeof(w::Pca16TailSketchRow) == 34);
static_assert(sizeof(w::Pca16TailSketchRow) == w::kPca16BytesPerRow);
static_assert(static_cast<uint64_t>(w::kPca16TailRowsContract) * sizeof(w::Pca16TailSketchRow) == 4456448ull);
static_assert(w::kRowListCap == 16384);
static_assert(w::kSelfCostMaxK == 4);

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    static_assert(sizeof(u) == sizeof(v));
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Minimal f32->f16 (round-to-nearest-even) for test sketch construction.
static uint16_t f32_to_f16(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mant = x & 0x007fffffu;
    const uint32_t exp32 = (x >> 23) & 0xffu;

    if (exp32 == 0xffu) {
        // Inf/NaN
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        const uint16_t nan_mant = static_cast<uint16_t>((mant >> 13) | 1u);
        return static_cast<uint16_t>(sign | 0x7c00u | nan_mant);
    }

    const int32_t exp = static_cast<int32_t>(exp32) - 127 + 15;
    if (exp >= 0x1f) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp <= 0) {
        // Subnormal or zero.
        if (exp < -10) return static_cast<uint16_t>(sign);
        // Include implicit leading 1.
        const uint32_t m24 = mant | 0x00800000u;
        const int s = 14 - exp; // shift to 10-bit mantissa (13 for normal + (1-exp))
        const uint32_t mant10 = m24 >> s;
        const uint32_t rem_mask = (1u << s) - 1u;
        const uint32_t rem = m24 & rem_mask;
        const uint32_t half = 1u << (s - 1);
        uint32_t out_mant = mant10;
        if (rem > half || (rem == half && (mant10 & 1u))) out_mant += 1u;
        return static_cast<uint16_t>(sign | (out_mant & 0x03ffu));
    }

    // Normalized
    uint32_t mant10 = mant >> 13;
    const uint32_t rem = mant & ((1u << 13) - 1u);
    const uint32_t half = 1u << 12;
    if (rem > half || (rem == half && (mant10 & 1u))) {
        mant10 += 1u;
        if (mant10 == 0x0400u) {
            mant10 = 0;
            const uint32_t exp2 = static_cast<uint32_t>(exp) + 1u;
            if (exp2 >= 0x1fu) return static_cast<uint16_t>(sign | 0x7c00u);
            return static_cast<uint16_t>(sign | (exp2 << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant10 & 0x03ffu));
}

static float roundtrip_f16(float f) {
    return w::f16_to_f32(f32_to_f16(f));
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        // xorshift64*
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return static_cast<uint32_t>((x * 2685821657736338717ull) >> 32);
    }
    uint64_t next_u64() {
        uint64_t a = next_u32();
        uint64_t b = next_u32();
        return (a << 32) | b;
    }
    float uniform(float lo, float hi) {
        const uint32_t u = next_u32();
        const float t = static_cast<float>(u) / static_cast<float>(0xffffffffu);
        return lo + (hi - lo) * t;
    }
    int uniform_int(int lo, int hi) {
        if (hi <= lo) return lo;
        const uint32_t u = next_u32();
        return lo + static_cast<int>(u % static_cast<uint32_t>(hi - lo + 1));
    }
};

static std::vector<float> make_orthonormal_basis(uint32_t rank, uint32_t d, Rng& rng) {
    // Row-major [rank x d], Gram-Schmidt.
    std::vector<float> P(static_cast<size_t>(rank) * d, 0.0f);
    for (uint32_t r = 0; r < rank; ++r) {
        float* row = &P[static_cast<size_t>(r) * d];
        for (uint32_t j = 0; j < d; ++j) row[j] = rng.uniform(-1.0f, 1.0f);
        // Subtract projections on previous rows.
        for (uint32_t p = 0; p < r; ++p) {
            const float* prev = &P[static_cast<size_t>(p) * d];
            double dot = 0.0;
            for (uint32_t j = 0; j < d; ++j) dot += static_cast<double>(row[j]) * static_cast<double>(prev[j]);
            for (uint32_t j = 0; j < d; ++j) row[j] -= static_cast<float>(dot * static_cast<double>(prev[j]));
        }
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) n2 += static_cast<double>(row[j]) * static_cast<double>(row[j]);
        double n = std::sqrt(n2);
        if (!(n > 1e-12)) {
            // fallback: canonical basis vector
            for (uint32_t j = 0; j < d; ++j) row[j] = 0.0f;
            row[r % d] = 1.0f;
            n = 1.0;
        }
        for (uint32_t j = 0; j < d; ++j) row[j] = static_cast<float>(static_cast<double>(row[j]) / n);
    }
    return P;
}

static std::vector<float> matvec_Px(const std::vector<float>& P, uint32_t rank, uint32_t d, const std::vector<float>& x) {
    std::vector<float> out(rank, 0.0f);
    for (uint32_t r = 0; r < rank; ++r) {
        double dot = 0.0;
        const float* row = &P[static_cast<size_t>(r) * d];
        for (uint32_t j = 0; j < d; ++j) dot += static_cast<double>(row[j]) * static_cast<double>(x[j]);
        out[r] = static_cast<float>(dot);
    }
    return out;
}

static float x_perp_norm(const std::vector<float>& P, uint32_t rank, uint32_t d,
                         const std::vector<float>& x, const std::vector<float>& proj_x) {
    double n2 = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        double recon = 0.0;
        for (uint32_t r = 0; r < rank; ++r) {
            recon += static_cast<double>(P[static_cast<size_t>(r) * d + j]) * static_cast<double>(proj_x[r]);
        }
        const double diff = static_cast<double>(x[j]) - recon;
        n2 += diff * diff;
    }
    return static_cast<float>(std::sqrt(n2));
}

static std::vector<float> brute_force_logits(const std::vector<float>& W, uint32_t n, uint32_t d,
                                             const std::vector<float>& x) {
    std::vector<float> y(n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        double dot = 0.0;
        const float* row = &W[static_cast<size_t>(i) * d];
        for (uint32_t j = 0; j < d; ++j) dot += static_cast<double>(row[j]) * static_cast<double>(x[j]);
        y[i] = static_cast<float>(dot);
    }
    return y;
}

static std::vector<w::Pca16TailSketchRow> build_sketch_rows(const std::vector<float>& W,
                                                            uint32_t n, uint32_t d,
                                                            const std::vector<float>& P,
                                                            uint32_t rank) {
    assert(rank == w::kPca16Rank);
    std::vector<w::Pca16TailSketchRow> out(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float* wrow = &W[static_cast<size_t>(i) * d];
        // coeff = P * wrow
        std::array<float, 16> coeff{};
        for (uint32_t r = 0; r < rank; ++r) {
            double dot = 0.0;
            const float* prow = &P[static_cast<size_t>(r) * d];
            for (uint32_t j = 0; j < d; ++j) dot += static_cast<double>(prow[j]) * static_cast<double>(wrow[j]);
            coeff[r] = static_cast<float>(dot);
        }
        // residual norm = ||wrow - P^T * coeff|| + 1e-6 (padding per contract)
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            double recon = 0.0;
            for (uint32_t r = 0; r < rank; ++r) {
                recon += static_cast<double>(P[static_cast<size_t>(r) * d + j]) * static_cast<double>(coeff[r]);
            }
            const double diff = static_cast<double>(wrow[j]) - recon;
            n2 += diff * diff;
        }
        const float res_norm = static_cast<float>(std::sqrt(n2) + 1e-6);
        for (uint32_t r = 0; r < rank; ++r) out[i].coeff_f16[r] = f32_to_f16(coeff[r]);
        out[i].res_norm_f16 = f32_to_f16(res_norm);
    }
    return out;
}

static std::vector<w::TopKRow> brute_force_topk(const std::vector<uint32_t>& ids,
                                                const std::vector<float>& logits,
                                                uint32_t k) {
    assert(ids.size() == logits.size());
    assert(k <= ids.size());
    std::vector<w::TopKRow> rows;
    rows.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) rows.push_back(w::TopKRow{ids[i], logits[i]});
    std::sort(rows.begin(), rows.end(), [](const w::TopKRow& a, const w::TopKRow& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.row_id < b.row_id;
    });
    rows.resize(k);
    return rows;
}

static bool same_topk(const std::vector<w::TopKRow>& a, const std::vector<w::TopKRow>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].row_id != b[i].row_id) return false;
        if (f32_bits(a[i].logit) != f32_bits(b[i].logit)) return false;
    }
    return true;
}

static void test_f16_roundtrip() {
    // Basic sanity for the test encoder/decoder.
    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 0.1f, 123.5f, 65504.0f}) {
        const float rt = roundtrip_f16(v);
        assert(std::isfinite(rt));
        // roundtrip should be close (f16 precision)
        const float err = std::fabs(rt - v);
        assert(err <= std::fabs(v) * 0.001f + 0.001f);
    }
    // NaN/Inf decode behavior.
    assert(std::isnan(w::f16_to_f32(0x7e00u))); // NaN
    assert(std::isinf(w::f16_to_f32(0x7c00u))); // +Inf
}

static void test_settings_registry_uniqueness() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    seen.reserve(specs.size() * 2);
    for (const auto& s : specs) {
        const std::string name = s.name ? s.name : "";
        assert(!name.empty());
        assert(seen.insert(name).second && "duplicate settings registry name");
    }
    // Ensure our two flags exist and are default OFF.
    const auto* a = hf::settings::find_spec("NEFON_PCA16_LMHEAD_CERT");
    const auto* b = hf::settings::find_spec("NEFON_SELFCOST_LOOP_EXIT");
    assert(a != nullptr);
    assert(b != nullptr);
    assert(a->type == hf::settings::Type::Bool);
    assert(b->type == hf::settings::Type::Bool);
    assert(std::string(a->default_value) == "0");
    assert(std::string(b->default_value) == "0");
}

static void test_pca16_200_seeds_parity() {
    const uint32_t rank = w::kPca16Rank;
    const uint32_t d = 64;
    const uint32_t n_tail = 256;
    const uint32_t n_hot = 32;

    uint64_t total_tail = 0;
    uint64_t total_pruned = 0;
    uint64_t total_evaluated = 0;
    uint64_t total_calls_subset = 0;
    uint64_t total_full_calls = 0;

    // Microbench accumulators (131072-row case done separately below too).
    double bench_scan_ns_per_row_sum = 0.0;
    uint64_t bench_scan_count = 0;

    for (uint32_t seed = 0; seed < 200; ++seed) {
        Rng rng(0x133D0000u + seed * 101u + 7u);

        // Orthonormal basis.
        const std::vector<float> P = make_orthonormal_basis(rank, d, rng);

        // Tail weight matrix: mix of PCA-friendly (low residual) and harder cases.
        std::vector<float> W_tail(static_cast<size_t>(n_tail) * d, 0.0f);
        const float residual_scale = (seed % 2u == 0u) ? 0.02f : 0.20f; // even seeds: tight sketch; odd: looser
        for (uint32_t i = 0; i < n_tail; ++i) {
            float coeff[16];
            for (uint32_t r = 0; r < rank; ++r) coeff[r] = rng.uniform(-0.4f, 0.4f);
            for (uint32_t j = 0; j < d; ++j) {
                double v = 0.0;
                for (uint32_t r = 0; r < rank; ++r) v += static_cast<double>(P[static_cast<size_t>(r) * d + j]) * static_cast<double>(coeff[r]);
                v += static_cast<double>(rng.uniform(-residual_scale, residual_scale));
                W_tail[static_cast<size_t>(i) * d + j] = static_cast<float>(v);
            }
        }
        std::vector<float> x(d);
        for (float& v : x) v = rng.uniform(-1.0f, 1.0f);

        const std::vector<float> proj = matvec_Px(P, rank, d, x);
        const float xpn = x_perp_norm(P, rank, d, x, proj);
        const std::vector<w::Pca16TailSketchRow> sketch = build_sketch_rows(W_tail, n_tail, d, P, rank);

        // Tail row ids: use a non-zero base to test id mapping.
        const uint32_t tail_base = 100000u;
        std::vector<uint32_t> tail_ids(n_tail);
        for (uint32_t i = 0; i < n_tail; ++i) tail_ids[i] = tail_base + i;

        // Brute force tail logits.
        const std::vector<float> tail_logits = brute_force_logits(W_tail, n_tail, d, x);

        // Hot rows: synthetic shortlist with known exact logits.
        std::vector<uint32_t> hot_ids(n_hot);
        std::vector<float> hot_logits(n_hot);
        for (uint32_t i = 0; i < n_hot; ++i) {
            hot_ids[i] = i; // 0..31
            // Make hot logits reasonably competitive.
            hot_logits[i] = rng.uniform(-2.0f, 2.0f);
        }
        // Ensure at least one strong hot logit sometimes.
        if ((seed % 3u) == 0u) hot_logits[0] = 3.0f + static_cast<float>(seed % 10u) * 0.01f;

        // Brute force full reference over (hot U tail).
        std::vector<uint32_t> all_ids;
        std::vector<float> all_logits;
        all_ids.reserve(n_hot + n_tail);
        all_logits.reserve(n_hot + n_tail);
        for (uint32_t i = 0; i < n_hot; ++i) { all_ids.push_back(hot_ids[i]); all_logits.push_back(hot_logits[i]); }
        for (uint32_t i = 0; i < n_tail; ++i) { all_ids.push_back(tail_ids[i]); all_logits.push_back(tail_logits[i]); }

        const std::vector<w::TopKRow> ref_top1 = brute_force_topk(all_ids, all_logits, 1);
        const std::vector<w::TopKRow> ref_top10 = brute_force_topk(all_ids, all_logits, 10);

        // Subset-only certifier (verify_full=false). Count exact tail logit calls.
        uint32_t exact_calls = 0;
        auto exact_fn = [&](uint32_t row_id) -> float {
            exact_calls += 1;
            const uint32_t idx = row_id - tail_base;
            assert(idx < n_tail);
            return tail_logits[idx];
        };

        w::Pca16CertifyParams p;
        p.proj_x = proj.data();
        p.x_perp_norm = xpn;
        p.tail_sketch = std::span<const w::Pca16TailSketchRow>(sketch.data(), sketch.size());
        p.tail_row_ids = tail_ids.data();
        p.hot_row_ids = std::span<const uint32_t>(hot_ids.data(), hot_ids.size());
        p.hot_logits = std::span<const float>(hot_logits.data(), hot_logits.size());
        p.row_list_cap = w::kRowListCap;
        p.verify_full = false;

        // Top-1
        p.top_k = 1;
        exact_calls = 0;
        const w::CertifyResult r1 = w::certify_greedy_and_pruned_rows(p, exact_fn);
        assert(r1.ok());
        assert(r1.topk.size() == 1);
        assert(same_topk(r1.topk, ref_top1));
        assert(r1.evaluated_tail_rows == exact_calls);
        assert(r1.evaluated_tail_rows + r1.pruned_tail_rows == n_tail);
        assert(r1.tvd_zero_certified);
        assert(!r1.used_full_verify);
        // Subset-only: must not evaluate all tail rows unless none were pruned.
        assert(exact_calls <= n_tail);
        total_calls_subset += exact_calls;
        total_full_calls += n_tail;

        // Top-10
        p.top_k = 10;
        exact_calls = 0;
        const w::CertifyResult r10 = w::certify_greedy_and_pruned_rows(p, exact_fn);
        assert(r10.ok());
        assert(r10.topk.size() == 10);
        assert(same_topk(r10.topk, ref_top10));
        assert(r10.evaluated_tail_rows == exact_calls);
        assert(r10.evaluated_tail_rows + r10.pruned_tail_rows == n_tail);
        assert(r10.tvd_zero_certified);

        total_tail += n_tail;
        total_pruned += r10.pruned_tail_rows;
        total_evaluated += r10.evaluated_tail_rows;

        // Also verify audit path (verify_full=true) gives identical result.
        p.top_k = 10;
        p.verify_full = true;
        uint32_t audit_calls = 0;
        auto audit_fn = [&](uint32_t row_id) -> float {
            audit_calls += 1;
            const uint32_t idx = row_id - tail_base;
            assert(idx < n_tail);
            return tail_logits[idx];
        };
        const w::CertifyResult r10audit = w::certify_greedy_and_pruned_rows(p, audit_fn);
        assert(r10audit.ok());
        assert(r10audit.used_full_verify);
        assert(same_topk(r10audit.topk, ref_top10));
        // Audit path calls exact logit for ALL tail rows.
        assert(audit_calls == n_tail);

        // Small per-seed scan timing sample (not the main bench).
        if ((seed % 50u) == 0u) {
            const auto t0 = std::chrono::steady_clock::now();
            volatile double sink = 0.0;
            for (uint32_t rep = 0; rep < 200; ++rep) {
                for (uint32_t j = 0; j < n_tail; ++j) {
                    const auto ub = w::pca16_upper_bound(sketch[j], proj.data(), xpn);
                    sink += ub.ub;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            bench_scan_ns_per_row_sum += ns / (200.0 * static_cast<double>(n_tail));
            bench_scan_count += 1;
            (void)sink;
        }
    }

    const double prune_ratio = (total_tail == 0) ? 0.0 : (static_cast<double>(total_pruned) / static_cast<double>(total_tail));
    const double eval_ratio = (total_full_calls == 0) ? 0.0 : (static_cast<double>(total_calls_subset) / static_cast<double>(total_full_calls));
    std::printf("[M] PCA-16 200-seed parity: PASS (Top-1 + Top-10 bit-identical, 200/200 seeds)\n");
    std::printf("[M] PCA-16 pruning (Top-10, aggregate): pruned=%llu/%llu (%.2f%%) evaluated=%llu (%.2f%% of full tail)\n",
                static_cast<unsigned long long>(total_pruned),
                static_cast<unsigned long long>(total_tail),
                prune_ratio * 100.0,
                static_cast<unsigned long long>(total_evaluated),
                (1.0 - prune_ratio) * 100.0);
    std::printf("[M] PCA-16 subset exact-logit calls (Top-1 aggregate): %llu/%llu (%.2f%% of full tail)\n",
                static_cast<unsigned long long>(total_calls_subset),
                static_cast<unsigned long long>(total_full_calls),
                eval_ratio * 100.0);
    if (bench_scan_count > 0) {
        std::printf("[M] PCA-16 bound scan sample: %.2f ns/row (64-dim, 256-row tail, 7950X3D CPU-only)\n",
                    bench_scan_ns_per_row_sum / static_cast<double>(bench_scan_count));
    }
}

static void test_pca16_131072_bench() {
    // [M] CPU-only bench at contract size: 131072 tail rows, 34 B/row = 4,456,448 B (4.25 MiB).
    const uint32_t rank = w::kPca16Rank;
    const uint32_t d = 64;
    const uint32_t n_tail = w::kPca16TailRowsContract; // 131072
    const uint32_t n_hot = 64;
    Rng rng(0x133D131072ull);

    // PCA-friendly synthetic: W lies mostly in rank-16 subspace plus small residual.
    // This models a real PCA-fitted sketch basis (contract: "PCA-16 sketch").
    const std::vector<float> P = make_orthonormal_basis(rank, d, rng);
    std::vector<float> W_tail(static_cast<size_t>(n_tail) * d, 0.0f);
    for (uint32_t i = 0; i < n_tail; ++i) {
        // Low-rank component.
        float coeff[16];
        for (uint32_t r = 0; r < rank; ++r) coeff[r] = rng.uniform(-0.35f, 0.35f);
        // Small residual orthogonal-ish noise.
        for (uint32_t j = 0; j < d; ++j) {
            double v = 0.0;
            for (uint32_t r = 0; r < rank; ++r) v += static_cast<double>(P[static_cast<size_t>(r) * d + j]) * static_cast<double>(coeff[r]);
            v += static_cast<double>(rng.uniform(-0.01f, 0.01f)); // small residual
            W_tail[static_cast<size_t>(i) * d + j] = static_cast<float>(v);
        }
    }
    // Inject a few strong tail rows so top-k is not trivially all-hot.
    for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t idx = 1000u + k * 100u;
        for (uint32_t j = 0; j < d; ++j) W_tail[static_cast<size_t>(idx) * d + j] *= 3.0f;
    }

    std::vector<float> x(d);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);

    const std::vector<float> proj = matvec_Px(P, rank, d, x);
    const float xpn = x_perp_norm(P, rank, d, x, proj);
    const std::vector<w::Pca16TailSketchRow> sketch = build_sketch_rows(W_tail, n_tail, d, P, rank);

    assert(sketch.size() == n_tail);
    assert(sketch.size() * sizeof(w::Pca16TailSketchRow) == 4456448ull);

    std::vector<uint32_t> tail_ids(n_tail);
    for (uint32_t i = 0; i < n_tail; ++i) tail_ids[i] = 1000000u + i;
    const std::vector<float> tail_logits = brute_force_logits(W_tail, n_tail, d, x);

    std::vector<uint32_t> hot_ids(n_hot);
    std::vector<float> hot_logits(n_hot);
    for (uint32_t i = 0; i < n_hot; ++i) {
        hot_ids[i] = i;
        hot_logits[i] = rng.uniform(-1.0f, 1.0f);
    }
    hot_logits[0] = 4.0f; // strong hot anchor

    uint32_t exact_calls = 0;
    auto exact_fn = [&](uint32_t row_id) -> float {
        exact_calls += 1;
        const uint32_t idx = row_id - 1000000u;
        return tail_logits[idx];
    };

    w::Pca16CertifyParams p;
    p.proj_x = proj.data();
    p.x_perp_norm = xpn;
    p.tail_sketch = std::span<const w::Pca16TailSketchRow>(sketch.data(), sketch.size());
    p.tail_row_ids = tail_ids.data();
    p.hot_row_ids = std::span<const uint32_t>(hot_ids.data(), hot_ids.size());
    p.hot_logits = std::span<const float>(hot_logits.data(), hot_logits.size());
    p.top_k = 10;
    p.row_list_cap = w::kRowListCap;
    p.verify_full = false;

    // Warmup
    {
        uint32_t c = 0;
        auto fn = [&](uint32_t row_id) -> float { c++; return tail_logits[row_id - 1000000u]; };
        const auto r = w::certify_greedy_and_pruned_rows(p, fn);
        assert(r.ok());
        (void)c;
    }

    // Timed runs
    const int reps = 5;
    double best_us = 1e30;
    uint64_t best_pruned = 0;
    uint64_t best_eval = 0;
    for (int rep = 0; rep < reps; ++rep) {
        exact_calls = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = w::certify_greedy_and_pruned_rows(p, exact_fn);
        const auto t1 = std::chrono::steady_clock::now();
        assert(r.ok());
        assert(r.topk.size() == 10);
        assert(r.tvd_zero_certified);
        const double us = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) / 1000.0;
        if (us < best_us) {
            best_us = us;
            best_pruned = r.pruned_tail_rows;
            best_eval = r.evaluated_tail_rows;
        }
    }

    // Brute-force reference for correctness at this scale too.
    std::vector<uint32_t> all_ids;
    std::vector<float> all_logits;
    all_ids.reserve(n_hot + n_tail);
    all_logits.reserve(n_hot + n_tail);
    for (uint32_t i = 0; i < n_hot; ++i) { all_ids.push_back(hot_ids[i]); all_logits.push_back(hot_logits[i]); }
    for (uint32_t i = 0; i < n_tail; ++i) { all_ids.push_back(tail_ids[i]); all_logits.push_back(tail_logits[i]); }
    const auto ref10 = brute_force_topk(all_ids, all_logits, 10);
    exact_calls = 0;
    const auto r10 = w::certify_greedy_and_pruned_rows(p, exact_fn);
    assert(r10.ok());
    assert(same_topk(r10.topk, ref10));

    const double prune_ratio = static_cast<double>(best_pruned) / static_cast<double>(n_tail);
    std::printf("[M] PCA-16 131072-row bench (4,456,448 B sketch, d=64, hot=64, top_k=10):\n");
    std::printf("[M]   best latency: %.2f us/query (%.2f ns/row)\n", best_us, (best_us * 1000.0) / static_cast<double>(n_tail));
    std::printf("[M]   pruned: %llu/%u (%.2f%%), exact tail eval: %llu (%.2f%%)\n",
                static_cast<unsigned long long>(best_pruned), n_tail, prune_ratio * 100.0,
                static_cast<unsigned long long>(best_eval),
                100.0 * static_cast<double>(best_eval) / static_cast<double>(n_tail));
    std::printf("[M]   subset-only: NO full W@x (exact calls=%u of %u tail rows)\n", exact_calls, n_tail);
}

static void test_row_list_cap_exceeded() {
    // Construct a case where many tail rows survive the bound => cap overflow.
    const uint32_t rank = w::kPca16Rank;
    const uint32_t d = 64;
    const uint32_t n_tail = 32;
    Rng rng(42);

    std::vector<float> W_tail(static_cast<size_t>(n_tail) * d);
    for (float& v : W_tail) v = rng.uniform(-0.1f, 0.1f);
    std::vector<float> x(d);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);

    const std::vector<float> P = make_orthonormal_basis(rank, d, rng);
    const std::vector<float> proj = matvec_Px(P, rank, d, x);
    const float xpn = x_perp_norm(P, rank, d, x, proj);
    const std::vector<w::Pca16TailSketchRow> sketch = build_sketch_rows(W_tail, n_tail, d, P, rank);
    std::vector<uint32_t> tail_ids(n_tail);
    for (uint32_t i = 0; i < n_tail; ++i) tail_ids[i] = 100 + i;
    const std::vector<float> tail_logits = brute_force_logits(W_tail, n_tail, d, x);

    // Make hot logit very low so all tail rows survive the bound.
    std::vector<uint32_t> hot_ids = {0};
    std::vector<float> hot_logits = {-999.0f};

    w::Pca16CertifyParams p;
    p.proj_x = proj.data();
    p.x_perp_norm = xpn;
    p.tail_sketch = std::span<const w::Pca16TailSketchRow>(sketch.data(), sketch.size());
    p.tail_row_ids = tail_ids.data();
    p.hot_row_ids = std::span<const uint32_t>(hot_ids.data(), hot_ids.size());
    p.hot_logits = std::span<const float>(hot_logits.data(), hot_logits.size());
    p.top_k = 1;
    p.row_list_cap = 4; // very small cap
    p.verify_full = false;

    uint32_t calls = 0;
    auto fn = [&](uint32_t row_id) -> float { calls++; return tail_logits[row_id - 100]; };
    const auto r = w::certify_greedy_and_pruned_rows(p, fn);
    assert(r.error == w::Error::RowListCapExceeded);
    assert(!r.ok());
    // Must not have silently truncated: it should fail-closed.
    // It may have evaluated up to cap candidates before detecting overflow.
    assert(calls <= 4); // at most cap evaluations before overflow detection

    // Cap > hard limit is invalid.
    p.row_list_cap = w::kRowListCap + 1;
    const auto r2 = w::certify_greedy_and_pruned_rows(p, fn);
    assert(r2.error == w::Error::InvalidInput);

    // cap == 0 invalid
    p.row_list_cap = 0;
    const auto r3 = w::certify_greedy_and_pruned_rows(p, fn);
    assert(r3.error == w::Error::InvalidInput);

    std::printf("  RowListCapExceeded: PASS\n");
}

static void test_nucleus_kill_and_allow() {
    // Nucleus (top_p < 1) without explicit sidecar => killed.
    w::NucleusParams p;
    uint32_t hot_ids[2] = {10, 20};
    float hot_logits[2] = {1.0f, 0.5f};
    p.hot_row_ids = std::span<const uint32_t>(hot_ids, 2);
    p.hot_logits = std::span<const float>(hot_logits, 2);
    p.top_p = 0.9f;
    p.sidecar_exact_z_tail = {}; // no sidecar
    p.tail_row_ids = nullptr;

    const auto killed = w::certify_nucleus(p);
    assert(killed.error == w::Error::NucleusCertificationKilled);
    assert(!killed.ok());

    // Explicit sidecar allow path (even though top_p < 1).
    float tail_logits[3] = {0.2f, -1.0f, 0.1f};
    uint32_t tail_ids[3] = {100, 101, 102};
    p.sidecar_exact_z_tail = std::span<const float>(tail_logits, 3);
    p.tail_row_ids = tail_ids;
    p.top_p = 0.9f;
    const auto ok = w::certify_nucleus(p);
    assert(ok.ok());
    assert(ok.error == w::Error::Ok);
    assert(ok.used_sidecar);
    assert(!ok.selected.empty());
    // Verify nucleus is valid: contains highest logit row (id 10, logit 1.0).
    assert(ok.selected[0].row_id == 10);
    assert(f32_bits(ok.selected[0].logit) == f32_bits(1.0f));

    // top_p == 1.0 does not require sidecar (not nucleus mode by contract gate).
    w::NucleusParams p2;
    p2.hot_row_ids = std::span<const uint32_t>(hot_ids, 2);
    p2.hot_logits = std::span<const float>(hot_logits, 2);
    p2.top_p = 1.0f;
    p2.sidecar_exact_z_tail = {};
    const auto ok2 = w::certify_nucleus(p2);
    assert(ok2.ok());
    assert(ok2.selected.size() == 2); // all rows

    // Invalid top_p.
    w::NucleusParams p3 = p2;
    p3.top_p = 0.0f;
    assert(w::certify_nucleus(p3).error == w::Error::InvalidInput);
    p3.top_p = -0.1f;
    assert(w::certify_nucleus(p3).error == w::Error::InvalidInput);
    p3.top_p = 1.1f;
    assert(w::certify_nucleus(p3).error == w::Error::InvalidInput);
    p3.top_p = std::numeric_limits<float>::quiet_NaN();
    assert(w::certify_nucleus(p3).error == w::Error::InvalidInput);
    p3.top_p = std::numeric_limits<float>::infinity();
    assert(w::certify_nucleus(p3).error == w::Error::InvalidInput);

    std::printf("  NucleusCertificationKilled + allow path: PASS\n");
}

static void test_selfcost_kill_gates() {
    // Frozen trunk => fail-closed.
    w::SelfCostLoopController c;
    auto r = c.step(1, 1.0f, /*frozen_trunk=*/true);
    assert(r.error == w::Error::FrozenTrunkLoopKilled);
    assert(!r.ok());

    // k > 4 hard limit.
    w::SelfCostLoopController c2;
    auto r2 = c2.step(5, 1.0f, false);
    assert(r2.error == w::Error::InvalidInput);
    // k == 0
    w::SelfCostLoopController c2b;
    auto r2b = c2b.step(0, 1.0f, false);
    assert(r2b.error == w::Error::InvalidInput);

    // Nonconsecutive k: first step must be 1.
    w::SelfCostLoopController c3;
    auto r3 = c3.step(2, 1.0f, false);
    assert(r3.error == w::Error::InvalidInput);

    // Nonconsecutive: 1 then 3.
    w::SelfCostLoopController c4;
    auto s1 = c4.step(1, 1.0f, false);
    assert(s1.ok());
    assert(!s1.stop); // E_1=1.0, 1.0 <= 0.5*1.0 is false
    auto s3 = c4.step(3, 0.4f, false);
    assert(s3.error == w::Error::InvalidInput);

    // Valid sequence: k=1,2,3,4
    w::SelfCostLoopController c5;
    auto a1 = c5.step(1, 10.0f, false);
    assert(a1.ok()); assert(!a1.stop); assert(a1.e_1 == 10.0f);
    auto a2 = c5.step(2, 8.0f, false); // not early exit (8 > 5), not divergence (8 > 10? no)
    assert(a2.ok()); assert(!a2.stop);
    auto a3 = c5.step(3, 6.0f, false);
    assert(a3.ok()); assert(!a3.stop);
    auto a4 = c5.step(4, 4.0f, false); // early exit: 4 <= 0.5*10 = 5
    assert(a4.ok()); assert(a4.stop); assert(a4.early_exit);

    // Divergence guard: E_k > diverge_ratio * E_prev
    w::SelfCostLoopController c6;
    auto b1 = c6.step(1, 10.0f, false);
    assert(b1.ok() && !b1.stop);
    auto b2 = c6.step(2, 11.0f, false); // 11 > 1.0*10 => divergence
    assert(b2.ok()); assert(b2.stop); assert(b2.divergence);

    // Early exit at k==1 when E_1 == 0.
    w::SelfCostLoopController c7;
    auto z1 = c7.step(1, 0.0f, false);
    assert(z1.ok()); assert(z1.stop); assert(z1.early_exit);

    // NaN/Inf rejection.
    w::SelfCostLoopController c8;
    auto n1 = c8.step(1, std::numeric_limits<float>::quiet_NaN(), false);
    assert(n1.error == w::Error::InvalidInput);
    w::SelfCostLoopController c9;
    auto n2 = c9.step(1, std::numeric_limits<float>::infinity(), false);
    assert(n2.error == w::Error::InvalidInput);
    w::SelfCostLoopController c10;
    auto n3 = c10.step(1, -1.0f, false);
    assert(n3.error == w::Error::InvalidInput);

    // Bad tau_ratio / diverge_ratio.
    w::SelfCostLoopController c11;
    c11.tau_ratio = std::numeric_limits<float>::quiet_NaN();
    assert(c11.step(1, 1.0f, false).error == w::Error::InvalidInput);
    w::SelfCostLoopController c12;
    c12.diverge_ratio = -0.1f;
    assert(c12.step(1, 1.0f, false).error == w::Error::InvalidInput);

    // max_k > 4 rejected.
    w::SelfCostLoopController c13;
    c13.max_k = 5;
    assert(c13.step(1, 1.0f, false).error == w::Error::InvalidInput);

    std::printf("  SelfCost kill gates (FrozenTrunk/k>4/nonconsecutive/NaN/Inf): PASS\n");
}

static void test_zoh_and_theorem1() {
    // gamma == 0 smooth limit: q=1, a=b0*dt
    w::ZohCoeffs c{};
    auto err = w::zoh_coeffs(/*dt=*/0.5, /*gamma=*/0.0, /*b0=*/2.0, &c);
    assert(err == w::Error::Ok);
    assert(std::fabs(c.q - 1.0) < 1e-12);
    assert(std::fabs(c.one_minus_q - 0.0) < 1e-12);
    assert(std::fabs(c.a - 1.0) < 1e-12); // b0*dt = 2*0.5

    // Small gamma near 0 uses stable expm1 path.
    w::ZohCoeffs c2{};
    err = w::zoh_coeffs(/*dt=*/0.001, /*gamma=*/1e-15, /*b0=*/3.0, &c2);
    assert(err == w::Error::Ok);
    // gamma > 1e-12 is false, so formula uses b0*dt branch.
    assert(std::fabs(c2.a - 0.003) < 1e-12);
    assert(std::fabs(c2.q - 1.0) < 1e-9); // exp(-1e-18) ~ 1

    // Normal case.
    w::ZohCoeffs c3{};
    err = w::zoh_coeffs(/*dt=*/0.1, /*gamma=*/2.0, /*b0=*/1.5, &c3);
    assert(err == w::Error::Ok);
    const double q_ref = std::exp(-0.2);
    const double a_ref = 1.5 * (-std::expm1(-0.2)) / 2.0;
    assert(std::fabs(c3.q - q_ref) < 1e-12);
    assert(std::fabs(c3.a - a_ref) < 1e-12);
    assert(std::fabs(c3.one_minus_q - (1.0 - q_ref)) < 1e-12);

    // Scalar step.
    const auto s = w::zoh_step_scalar(/*state=*/2.0, /*input=*/1.0, /*dt=*/0.1, /*gamma=*/2.0, /*b0=*/1.5);
    assert(s.ok());
    const double expected = q_ref * 2.0 + a_ref * 1.0;
    assert(std::fabs(s.next_state - expected) < 1e-12);

    // Fail-closed: dt <= 0
    w::ZohCoeffs bad{};
    assert(w::zoh_coeffs(0.0, 1.0, 1.0, &bad) == w::Error::InvalidInput);
    assert(w::zoh_coeffs(-0.1, 1.0, 1.0, &bad) == w::Error::InvalidInput);
    // gamma < 0
    assert(w::zoh_coeffs(0.1, -1.0, 1.0, &bad) == w::Error::InvalidInput);
    // non-finite
    assert(w::zoh_coeffs(std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0, &bad) == w::Error::InvalidInput);
    assert(w::zoh_coeffs(0.1, std::numeric_limits<double>::infinity(), 1.0, &bad) == w::Error::InvalidInput);
    assert(w::zoh_coeffs(0.1, 1.0, std::numeric_limits<double>::quiet_NaN(), &bad) == w::Error::InvalidInput);
    assert(w::zoh_coeffs(std::numeric_limits<double>::infinity(), 1.0, 1.0, &bad) == w::Error::InvalidInput);

    // Scalar step fail-closed.
    assert(!w::zoh_step_scalar(std::numeric_limits<double>::quiet_NaN(), 1.0, 0.1, 1.0, 1.0).ok());
    assert(!w::zoh_step_scalar(1.0, 1.0, 0.0, 1.0, 1.0).ok());
    assert(!w::zoh_step_scalar(1.0, 1.0, 0.1, -1.0, 1.0).ok());

    // Vector step.
    const double st[3] = {1.0, -2.0, 0.5};
    const double in[3] = {0.5, 0.5, 0.5};
    double outv[3] = {0, 0, 0};
    w::ZohCoeffs cv{};
    err = w::zoh_step(std::span<const double>(st, 3), std::span<const double>(in, 3),
                      0.1, 2.0, 1.5, std::span<double>(outv, 3), &cv);
    assert(err == w::Error::Ok);
    for (int i = 0; i < 3; ++i) {
        assert(std::fabs(outv[i] - (q_ref * st[i] + a_ref * in[i])) < 1e-12);
    }

    // Theorem-1 envelope check (full step).
    const double state[2] = {0.5, -0.25};
    const double input[2] = {0.1, 0.2};
    const auto ub = w::assert_uniform_bound(std::span<const double>(state, 2),
                                            std::span<const double>(input, 2),
                                            0.1, 2.0, 1.5);
    assert(ub.ok());
    assert(ub.required_bound >= 0.0);
    assert(ub.bound >= ub.required_bound - 1e-9);
    assert(ub.state_norm <= ub.bound + 1e-9);
    assert(ub.next_norm <= ub.bound + 1e-9);

    // Bound too small => fail-closed.
    const auto ub_bad = w::assert_uniform_bound(std::span<const double>(state, 2),
                                                std::span<const double>(input, 2),
                                                0.1, 2.0, 1.5,
                                                /*bound=*/0.0);
    assert(!ub_bad.ok());
    assert(ub_bad.error == w::Error::InvalidInput);

    // Existing bound check (state only).
    const auto ub_state = w::assert_uniform_bound(std::span<const double>(state, 2), /*bound=*/10.0);
    assert(ub_state.ok());
    const auto ub_state_bad = w::assert_uniform_bound(std::span<const double>(state, 2), /*bound=*/0.1);
    assert(!ub_state_bad.ok());

    // gamma == 0, zero drive => uniform bound is state norm.
    const double s0[2] = {1.0, 0.0};
    const double u0[2] = {0.0, 0.0};
    const auto ub_g0 = w::assert_uniform_bound(std::span<const double>(s0, 2),
                                               std::span<const double>(u0, 2),
                                               0.1, 0.0, 2.0);
    assert(ub_g0.ok());
    assert(std::fabs(ub_g0.required_bound - 1.0) < 1e-9);

    // gamma == 0, nonzero drive => no uniform bound (fail-closed).
    const double u1[2] = {1.0, 0.0};
    const auto ub_g0_bad = w::assert_uniform_bound(std::span<const double>(s0, 2),
                                                   std::span<const double>(u1, 2),
                                                   0.1, 0.0, 2.0);
    assert(!ub_g0_bad.ok());
    assert(ub_g0_bad.error == w::Error::InvalidInput);

    // Non-finite state/input in bound check.
    const double bad_state[2] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
    const auto ub_nan = w::assert_uniform_bound(std::span<const double>(bad_state, 2),
                                                std::span<const double>(u0, 2),
                                                0.1, 1.0, 1.0);
    assert(!ub_nan.ok());

    // Scalar convenience.
    const auto ub_scalar = w::assert_uniform_bound(0.5, 0.1, 0.1, 2.0, 1.5);
    assert(ub_scalar.ok());

    std::printf("  ZOH + Theorem-1 envelope: PASS (gamma==0 limit, dt<=0/gamma<0/NaN/Inf rejected)\n");
}

static void test_certifier_invalid_inputs() {
    const uint32_t rank = w::kPca16Rank;
    const uint32_t d = 64;
    Rng rng(99);
    std::vector<float> W_tail(static_cast<size_t>(8) * d);
    for (float& v : W_tail) v = rng.uniform(-0.1f, 0.1f);
    std::vector<float> x(d);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
    const std::vector<float> P = make_orthonormal_basis(rank, d, rng);
    const std::vector<float> proj = matvec_Px(P, rank, d, x);
    const float xpn = x_perp_norm(P, rank, d, x, proj);
    const std::vector<w::Pca16TailSketchRow> sketch = build_sketch_rows(W_tail, 8, d, P, rank);
    std::vector<uint32_t> tail_ids(8);
    for (uint32_t i = 0; i < 8; ++i) tail_ids[i] = 100 + i;
    const std::vector<float> tail_logits = brute_force_logits(W_tail, 8, d, x);
    std::vector<uint32_t> hot_ids = {0, 1};
    std::vector<float> hot_logits = {1.0f, 0.5f};
    auto fn = [&](uint32_t row_id) -> float { return tail_logits[row_id - 100]; };

    w::Pca16CertifyParams p;
    p.proj_x = proj.data();
    p.x_perp_norm = xpn;
    p.tail_sketch = std::span<const w::Pca16TailSketchRow>(sketch.data(), sketch.size());
    p.tail_row_ids = tail_ids.data();
    p.hot_row_ids = std::span<const uint32_t>(hot_ids.data(), hot_ids.size());
    p.hot_logits = std::span<const float>(hot_logits.data(), hot_logits.size());
    p.top_k = 1;
    p.row_list_cap = w::kRowListCap;

    // Baseline OK.
    assert(w::certify_greedy_and_pruned_rows(p, fn).ok());

    // Empty inputs (no hot, no tail).
    {
        auto q = p;
        q.tail_sketch = {};
        q.hot_row_ids = {};
        q.hot_logits = {};
        q.tail_row_ids = nullptr;
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // top_k == 0
    {
        auto q = p; q.top_k = 0;
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // top_k > total
    {
        auto q = p; q.top_k = 999;
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // shape mismatch hot ids/logits
    {
        auto q = p;
        q.hot_logits = std::span<const float>(hot_logits.data(), 1);
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // NaN proj_x
    {
        auto q = p;
        std::vector<float> bad_proj = proj;
        bad_proj[3] = std::numeric_limits<float>::quiet_NaN();
        q.proj_x = bad_proj.data();
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // Inf proj_x
    {
        auto q = p;
        std::vector<float> bad_proj = proj;
        bad_proj[0] = std::numeric_limits<float>::infinity();
        q.proj_x = bad_proj.data();
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // NaN x_perp_norm
    {
        auto q = p; q.x_perp_norm = std::numeric_limits<float>::quiet_NaN();
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // negative x_perp_norm
    {
        auto q = p; q.x_perp_norm = -0.1f;
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // NaN hot logit
    {
        auto q = p;
        std::vector<float> bad_hot = hot_logits;
        bad_hot[1] = std::numeric_limits<float>::quiet_NaN();
        q.hot_logits = std::span<const float>(bad_hot.data(), bad_hot.size());
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // Inf hot logit
    {
        auto q = p;
        std::vector<float> bad_hot = hot_logits;
        bad_hot[0] = -std::numeric_limits<float>::infinity();
        q.hot_logits = std::span<const float>(bad_hot.data(), bad_hot.size());
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // NaN in sketch coeff
    {
        auto q = p;
        std::vector<w::Pca16TailSketchRow> bad = sketch;
        bad[2].coeff_f16[5] = 0x7e00u; // NaN
        q.tail_sketch = std::span<const w::Pca16TailSketchRow>(bad.data(), bad.size());
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // Inf in sketch residual
    {
        auto q = p;
        std::vector<w::Pca16TailSketchRow> bad = sketch;
        bad[0].res_norm_f16 = 0x7c00u; // +Inf
        q.tail_sketch = std::span<const w::Pca16TailSketchRow>(bad.data(), bad.size());
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // exact logit returns NaN
    {
        auto bad_fn = [&](uint32_t) -> float { return std::numeric_limits<float>::quiet_NaN(); };
        // Force survivors by making hot very low.
        auto q = p;
        std::vector<float> low_hot = {-999.0f, -998.0f};
        q.hot_logits = std::span<const float>(low_hot.data(), low_hot.size());
        q.row_list_cap = w::kRowListCap;
        const auto r = w::certify_greedy_and_pruned_rows(q, bad_fn);
        assert(r.error == w::Error::InvalidInput);
    }
    // null proj_x
    {
        auto q = p; q.proj_x = nullptr;
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // duplicate hot ids
    {
        auto q = p;
        std::vector<uint32_t> dup_hot = {1, 1};
        q.hot_row_ids = std::span<const uint32_t>(dup_hot.data(), dup_hot.size());
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // duplicate tail ids
    {
        auto q = p;
        std::vector<uint32_t> dup_tail = tail_ids;
        dup_tail[3] = dup_tail[0];
        q.tail_row_ids = dup_tail.data();
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }
    // overlap hot/tail
    {
        auto q = p;
        std::vector<uint32_t> bad_tail = tail_ids;
        bad_tail[0] = hot_ids[0];
        q.tail_row_ids = bad_tail.data();
        assert(w::certify_greedy_and_pruned_rows(q, fn).error == w::Error::InvalidInput);
    }

    std::printf("  Certifier invalid inputs (NaN/Inf/empty/shape/dup/overlap): PASS\n");
}

static void test_nucleus_extra_validation() {
    uint32_t hot_ids[2] = {1, 2};
    float hot_logits[2] = {1.0f, 0.0f};

    // Explicit sidecar provided but tail_row_ids missing while sidecar non-empty => InvalidInput.
    w::NucleusParams p;
    p.hot_row_ids = std::span<const uint32_t>(hot_ids, 2);
    p.hot_logits = std::span<const float>(hot_logits, 2);
    p.top_p = 0.5f;
    float sidecar[2] = {0.5f, 0.1f};
    p.sidecar_exact_z_tail = std::span<const float>(sidecar, 2);
    p.tail_row_ids = nullptr; // missing
    const auto r = w::certify_nucleus(p);
    assert(r.error == w::Error::InvalidInput);

    // NaN in sidecar.
    p.tail_row_ids = hot_ids; // wrong but just need a pointer; will fail on NaN first? no, NaN checked
    uint32_t tail_ids[2] = {10, 11};
    p.tail_row_ids = tail_ids;
    float bad_sidecar[2] = {0.5f, std::numeric_limits<float>::quiet_NaN()};
    p.sidecar_exact_z_tail = std::span<const float>(bad_sidecar, 2);
    assert(w::certify_nucleus(p).error == w::Error::InvalidInput);

    // Duplicate ids across hot/tail.
    float ok_sidecar[2] = {0.5f, 0.1f};
    uint32_t dup_tail[2] = {1, 11}; // overlaps hot id 1
    p.sidecar_exact_z_tail = std::span<const float>(ok_sidecar, 2);
    p.tail_row_ids = dup_tail;
    assert(w::certify_nucleus(p).error == w::Error::InvalidInput);

    // Empty hot and empty sidecar -> InvalidInput.
    w::NucleusParams p2;
    p2.hot_row_ids = {};
    p2.hot_logits = {};
    p2.top_p = 1.0f;
    p2.sidecar_exact_z_tail = {};
    assert(w::certify_nucleus(p2).error == w::Error::InvalidInput);

    std::printf("  Nucleus extra validation: PASS\n");
}

int main() {
    std::printf("W133-D PCA-16 lm_head + Self-Cost + LiveMem ZOH CPU test\n");
    test_f16_roundtrip();
    test_settings_registry_uniqueness();
    test_certifier_invalid_inputs();
    test_row_list_cap_exceeded();
    test_nucleus_kill_and_allow();
    test_nucleus_extra_validation();
    test_selfcost_kill_gates();
    test_zoh_and_theorem1();
    test_pca16_200_seeds_parity();
    test_pca16_131072_bench();
    std::printf("ALL PASS\n");
    return 0;
}
