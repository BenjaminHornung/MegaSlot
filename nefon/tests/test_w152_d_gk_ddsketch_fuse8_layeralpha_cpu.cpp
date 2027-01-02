#include "nemochonk_w152_d_gk_ddsketch_fuse8_layeralpha.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

// Wave-152-D (Z38/Z41/Z42 + H231) CPU verification: 0% GPU, deterministic SplitMix64 seeds,
// every gate is explicit. Real -O3 wall-clock latencies are printed for all four pillars.

namespace {

using namespace hf::nemochonk::w152d;
using hf::nemochonk::w152d::layeralpha::HotPermMetrics;
using hf::nemochonk::w152d::layeralpha::HotPermPlan;
using hf::nemochonk::w152d::layeralpha::LayerDists;

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "\n*** FAIL: %s\n", what);
    std::exit(1);
}

void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

double ns_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
}

// Exact Mann–Whitney AUC with mid-rank ties (ties count 1/2).
double auc_exact(const std::vector<double>& pos, const std::vector<double>& neg) {
    const std::size_t n1 = pos.size();
    const std::size_t n2 = neg.size();
    check(n1 > 0 && n2 > 0, "auc: empty class");
    std::vector<std::pair<double, int>> all;
    all.reserve(n1 + n2);
    for (double v : pos) all.emplace_back(v, 1);
    for (double v : neg) all.emplace_back(v, 0);
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    double rank_sum_pos = 0.0;
    std::size_t i = 0;
    while (i < all.size()) {
        std::size_t j = i;
        while (j < all.size() && all[j].first == all[i].first) ++j;
        const double mid = 0.5 * static_cast<double>(i + 1 + j);  // average of ranks i+1 .. j
        for (std::size_t k = i; k < j; ++k) {
            if (all[k].second == 1) rank_sum_pos += mid;
        }
        i = j;
    }
    const double u = rank_sum_pos - 0.5 * static_cast<double>(n1) * static_cast<double>(n1 + 1);
    return u / (static_cast<double>(n1) * static_cast<double>(n2));
}

bool is_prime(std::uint64_t n) {
    if (n < 2) return false;
    for (std::uint64_t d = 2; d * d <= n; ++d) {
        if (n % d == 0) return false;
    }
    return true;
}

// ============================================================================
// P0: settings registry (4 opt-in flags, default "0")
// ============================================================================

void test_settings_registry() {
    const char* flags[4] = {
        "NEFON_TELEMETRY_GK_DDSKETCH",
        "NEFON_PREFIX_BINARY_FUSE8",
        "NEFON_DRIFT_ADWIN_BANDTPOMPE",
        "NEFON_MOE_PER_LAYER_JSD_HOTPERM",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        check(spec != nullptr, "registry: flag missing");
        check(spec->type == hf::settings::Type::Bool, "registry: flag not Bool");
        check(std::string(spec->default_value) == "0", "registry: flag default not 0");
    }
    const auto rep_off = hf::settings::validate({});
    check(rep_off.ok(), "registry: default validate not ok");
    for (const char* name : flags) check(!rep_off.is_active(name), "registry: flag active by default");
    const auto rep_on = hf::settings::validate({
        "NEFON_TELEMETRY_GK_DDSKETCH=1",
        "NEFON_PREFIX_BINARY_FUSE8=1",
        "NEFON_DRIFT_ADWIN_BANDTPOMPE=1",
        "NEFON_MOE_PER_LAYER_JSD_HOTPERM=1",
    });
    check(rep_on.ok(), "registry: all-on validate not ok");
    for (const char* name : flags) check(rep_on.is_active(name), "registry: flag not active when set");
    std::printf("[P0] PASS: 4 opt-in flags registered, Bool, default \"0\", OFF by default, ON when set\n");
}

// ============================================================================
// P1A: Greenwald–Khanna ε-quantile summary (ε = 0.005, 100,000 heavy-tailed samples)
// ============================================================================

void test_pillar1_gk() {
    constexpr double kEps = 0.005;
    constexpr std::size_t kN = 100000;
    detail::SplitMix64 rng(0x152D0001ULL);
    std::vector<double> x(kN);
    for (std::size_t i = 0; i < kN; ++i) x[i] = rng.lognormal(0.0, 1.5);  // heavy-tailed latency
    std::vector<double> sorted(x);
    std::sort(sorted.begin(), sorted.end());
    std::size_t ties = 0;
    for (std::size_t i = 1; i < kN; ++i) {
        if (sorted[i] == sorted[i - 1]) ++ties;
    }
    check(ties == 0, "GK: unexpected duplicate values in continuous sample");

    GreenwaldKhannaSummary gk(kEps);
    check(gk.ell() == 100, "GK: ℓ = ⌈1/(2ε)⌉ = 100");
    std::uint64_t invariant_checks = 0;
    for (std::size_t i = 0; i < kN; ++i) {
        gk.insert(x[i]);
        if ((i + 1) % 10000 == 0) {
            check(gk.check_invariants(), "GK: invariant (C) violated at checkpoint");
            ++invariant_checks;
        }
    }
    check(gk.count() == kN, "GK: count mismatch");
    check(gk.check_invariants(), "GK: final invariant (C) violated");
    check(gk.min_value() == sorted.front(), "GK: xmin mismatch");

    // Invariant (R): the true rank range of every stored value lies inside [r_min, r_max].
    const auto& tuples = gk.tuples();
    std::uint64_t r_checks = 0;
    for (std::size_t i = 0; i < tuples.size(); ++i) {
        const auto lb_it = std::lower_bound(sorted.begin(), sorted.end(), tuples[i].v);
        const auto ub_it = std::upper_bound(sorted.begin(), sorted.end(), tuples[i].v);
        const std::uint64_t lb = static_cast<std::uint64_t>(lb_it - sorted.begin()) + 1;
        const std::uint64_t ub = static_cast<std::uint64_t>(ub_it - sorted.begin());
        check(lb <= ub && ub >= 1, "GK: rank range degenerate");
        check(gk.r_min(i) <= lb && ub <= gk.r_max(i), "GK: invariant (R) violated (true rank outside [r_min, r_max])");
        ++r_checks;
    }
    check(gk.tuples().back().v == sorted.back(), "GK: last tuple is not the maximum");

    // Quantile queries: 0 rank-error violations at |rank − r| ≤ εN, at the task's quantiles
    // and over a 0.1 %-grid sweep.
    const double en = kEps * static_cast<double>(kN);
    auto rank_err = [&](double q, double* worst_out) -> double {
        const std::uint64_t r = static_cast<std::uint64_t>(std::ceil(q * static_cast<double>(kN)));
        const double v = gk.quantile(q);
        const auto lb_it = std::lower_bound(sorted.begin(), sorted.end(), v);
        const auto ub_it = std::upper_bound(sorted.begin(), sorted.end(), v);
        const double lb = static_cast<double>(lb_it - sorted.begin()) + 1.0;
        const double ub = static_cast<double>(ub_it - sorted.begin());
        const double best = std::min(std::abs(lb - static_cast<double>(r)), std::abs(ub - static_cast<double>(r)));
        *worst_out = std::max(std::abs(lb - static_cast<double>(r)), std::abs(ub - static_cast<double>(r)));
        return best;
    };
    std::uint64_t violations = 0;
    double max_err = 0.0;
    double pcts[5] = {0.10, 0.50, 0.90, 0.99, 0.999};
    for (double q : pcts) {
        double worst = 0.0;
        rank_err(q, &worst);
        max_err = std::max(max_err, worst);
        if (worst > en + 1e-9) ++violations;
    }
    for (int k = 1; k < 1000; ++k) {
        double worst = 0.0;
        rank_err(0.001 * static_cast<double>(k), &worst);
        max_err = std::max(max_err, worst);
        if (worst > en + 1e-9) ++violations;
    }
    check(violations == 0, "GK: rank-error violation (|rank − r| > εN)");

    // RAM: raw doubles vs the peak summary footprint (24 B/tuple: v, g, Δ, band).
    const double raw_bytes = static_cast<double>(kN) * static_cast<double>(sizeof(double));
    const double gk_bytes = static_cast<double>(gk.peak_bytes());
    const double reduction = raw_bytes / gk_bytes;
    const double bound_tuples = static_cast<double>(gk.ell()) * std::log2(static_cast<double>(kN / gk.ell()));
    std::printf("[P1a] GK ε=0.005 N=%zu: tuples=%zu (peak %zu; band bound ℓ·log2(t) = %.0f), deletes=%" PRIu64 ",\n"
                "       invariants (R)/(C) verified %llu/%llu times, |rank−r|≤εN violations=%" PRIu64 " (p10/p50/p90/p99/p99.9 + 999-q sweep), max|rank−r|=%.1f ≤ εN=%.0f\n"
                "       RAM: raw %.0f B vs summary %.0f B (24 B/tuple) → %.1fx reduction (target ≥150x: %s)\n",
                kN, gk.size(), gk.peak_tuples(), bound_tuples, gk.deletes(),
                static_cast<unsigned long long>(r_checks), static_cast<unsigned long long>(invariant_checks),
                violations, max_err, en, raw_bytes, gk_bytes, reduction,
                reduction >= 150.0 ? "MET" : "NOT MET (measured value reported; see report)");
    std::printf("[P1a] PASS: Greenwald–Khanna exact ε-quantile summary: 0 rank-error violations, invariants hold\n");

    // -O3 wall-clock: insert and query latency.
    {
        GreenwaldKhannaSummary g2(kEps);
        const auto t0 = std::chrono::steady_clock::now();
        for (double v : x) g2.insert(v);
        const double ins_ns = ns_since(t0) / static_cast<double>(kN);
        const auto t1 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (int rep = 0; rep < 20; ++rep) {
            for (int k = 1; k < 1000; ++k) acc += g2.quantile(0.001 * static_cast<double>(k));
        }
        const double q_ns = ns_since(t1) / (20.0 * 999.0);
        std::printf("       latency: insert %.1f ns/sample, quantile query %.1f ns (sink %.3f)\n", ins_ns, q_ns, acc);
    }
}

// ============================================================================
// P1B: DDSketch (α = 0.01, 5.6 decades, bit-identical 8-worker merges in all 8! orders)
// ============================================================================

void test_pillar1_ddsketch() {
    constexpr double kAlpha = 0.01;
    constexpr std::size_t kN = 100000;
    constexpr double kLo = 1e-5;  // 10 µs in seconds
    constexpr double kHi = 4.0;   // 4 s
    const double decades = std::log10(kHi / kLo);
    check(decades > 5.6 && decades < 5.7, "DDSketch: range is not 5.6 decades");
    detail::SplitMix64 rng(0x152D0002ULL);
    std::vector<double> x(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        x[i] = std::exp(std::log(kLo) + (std::log(kHi) - std::log(kLo)) * rng.uniform01());
    }
    std::vector<double> sorted(x);
    std::sort(sorted.begin(), sorted.end());

    DDSketch::Config cfg{kAlpha, 2048};  // paper's recommended size for α = 0.01 (no collapse at 645 buckets)
    DDSketch single(cfg);
    for (double v : x) single.insert(v);
    check(single.count() == kN, "DDSketch: count mismatch");
    check(single.collapses() == 0, "DDSketch: unexpected collapse at m = 2048");
    check(single.num_buckets() <= 2048, "DDSketch: bucket count exceeds m");
    std::printf("[P1b] DDSketch α=0.01 γ=%.6f: %zu buckets over index span [%d, %d] (%.3f decades), collapses=%zu\n",
                single.gamma(), single.num_buckets(), single.min_index(), single.max_index(), decades, single.collapses());

    // Relative-error guarantee: |x̃_q − x_q| ≤ α·x_q for the lower quantile x_q.
    auto exact_q = [&](double q) -> double {
        const std::size_t r = static_cast<std::size_t>(std::floor(1.0 + q * static_cast<double>(kN - 1)));
        return sorted[r - 1];
    };
    std::uint64_t violations = 0;
    double max_rel = 0.0;
    const double qs[9] = {0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999};
    for (double q : qs) {
        const double est = single.quantile(q);
        const double ex = exact_q(q);
        const double rel = std::abs(est - ex) / ex;
        max_rel = std::max(max_rel, rel);
        if (rel > kAlpha) ++violations;
    }
    for (int k = 1; k < 1000; ++k) {
        const double q = 0.001 * static_cast<double>(k);
        const double rel = std::abs(single.quantile(q) - exact_q(q)) / exact_q(q);
        max_rel = std::max(max_rel, rel);
        if (rel > kAlpha) ++violations;
    }
    check(violations == 0, "DDSketch: relative-error violation (> α)");
    std::printf("       relative error: violations=%" PRIu64 " over 1008 quantiles, max |x̃−x|/x = %.5f ≤ α = %.3f\n",
                violations, max_rel, kAlpha);

    // 8 parallel workers (interleaved), merged in ALL 8! = 40320 orders → bit-identical to single-stream.
    std::vector<DDSketch> workers(8, DDSketch(cfg));
    for (std::size_t i = 0; i < kN; ++i) workers[i % 8].insert(x[i]);
    std::array<int, 8> perm{0, 1, 2, 3, 4, 5, 6, 7};
    std::uint64_t orders = 0, state_mismatch = 0, bit_mismatch = 0, collapse_sum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    do {
        DDSketch m(workers[static_cast<std::size_t>(perm[0])]);
        for (int k = 1; k < 8; ++k) m.merge(workers[static_cast<std::size_t>(perm[k])]);
        collapse_sum += static_cast<std::uint64_t>(m.collapses());
        if (m.bucket_sum() != kN) fail("DDSketch: merged bucket sum ≠ n (merge lost counts)");
        if (!m.same_state(single)) ++state_mismatch;
        for (double q : qs) {
            if (!detail::same_bits(m.quantile(q), single.quantile(q))) ++bit_mismatch;
        }
        ++orders;
    } while (std::next_permutation(perm.begin(), perm.end()));
    const double merge_s = ns_since(t0) * 1e-9;
    check(orders == 40320, "DDSketch: permutation count");
    check(state_mismatch == 0 && bit_mismatch == 0, "DDSketch: merged sketch not bit-identical to single-stream");
    check(collapse_sum == 0, "DDSketch: collapse occurred during merge");
    std::printf("       8 workers × all 8! = %" PRIu64 " merge orders: state mismatches=%" PRIu64 ", quantile bit mismatches=%" PRIu64 ", collapses=%" PRIu64 " (%.2fs)\n",
                orders, state_mismatch, bit_mismatch, collapse_sum, merge_s);
    std::printf("[P1b] PASS: DDSketch α-relative error 0 violations over %.3f decades; bit-identical commutativity/associativity\n", decades);

    // Collapsing store (m = 64, collapse active): commutativity holds bit-identically; associativity is
    // characterised honestly (order can matter once low buckets are folded); α-guarantee holds for every
    // quantile whose true bucket survived.
    {
        DDSketch::Config small{kAlpha, 64};
        std::vector<DDSketch> c(8, DDSketch(small));
        for (std::size_t i = 0; i < kN; ++i) c[i % 8].insert(x[i]);
        std::size_t collapsed_workers = 0;
        for (const auto& s : c) collapsed_workers += (s.collapses() > 0) ? 1 : 0;
        std::uint64_t comm_pairs = 0, comm_mismatch = 0;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                if (i == j) continue;
                DDSketch a(c[static_cast<std::size_t>(i)]);
                a.merge(c[static_cast<std::size_t>(j)]);
                DDSketch b(c[static_cast<std::size_t>(j)]);
                b.merge(c[static_cast<std::size_t>(i)]);
                ++comm_pairs;
                if (!a.same_state(b)) ++comm_mismatch;
            }
        }
        std::uint64_t triples = 0, assoc_mismatch = 0;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                for (int k = 0; k < 8; ++k) {
                    if (i == j || j == k || i == k) continue;
                    DDSketch a(c[static_cast<std::size_t>(i)]);
                    a.merge(c[static_cast<std::size_t>(j)]);
                    a.merge(c[static_cast<std::size_t>(k)]);
                    DDSketch b(c[static_cast<std::size_t>(i)]);
                    DDSketch bc(c[static_cast<std::size_t>(j)]);
                    bc.merge(c[static_cast<std::size_t>(k)]);
                    b.merge(bc);
                    ++triples;
                    if (!a.same_state(b)) ++assoc_mismatch;
                }
            }
        }
        DDSketch all(c[0]);
        for (int k = 1; k < 8; ++k) all.merge(c[static_cast<std::size_t>(k)]);
        std::uint64_t survived = 0, surv_viol = 0, in_collapsed = 0;
        for (int k = 1; k < 1000; ++k) {
            const double q = 0.001 * static_cast<double>(k);
            const double ex = exact_q(q);
            if (all.index_of(ex) > all.min_index()) {
                ++survived;
                const double rel = std::abs(all.quantile(q) - ex) / ex;
                if (rel > kAlpha) ++surv_viol;
            } else {
                ++in_collapsed;
            }
        }
        check(comm_mismatch == 0, "DDSketch collapsing store: merge not commutative");
        check(surv_viol == 0, "DDSketch collapsing store: α-guarantee violated on a non-collapsed quantile");
        check(collapsed_workers == 8, "DDSketch collapsing store: collapse did not trigger in every worker");
        std::printf("       collapsing m=64 (%zu/8 workers collapsed): commutativity %" PRIu64 "/%" PRIu64 " ordered pairs bit-identical; "
                    "associativity %" PRIu64 "/%" PRIu64 " ordered triples bit-identical (%" PRIu64 " differ, as expected under active collapse); "
                    "α-guarantee on %" PRIu64 " surviving-quantile checks: %" PRIu64 " violations (%" PRIu64 " quantiles fell into the collapsed bucket)\n",
                    collapsed_workers, comm_pairs - comm_mismatch, comm_pairs, triples - assoc_mismatch, triples, assoc_mismatch,
                    survived, surv_viol, in_collapsed);
    }

    // -O3 wall-clock: insert and quantile latency.
    {
        DDSketch s(cfg);
        const auto t1 = std::chrono::steady_clock::now();
        for (double v : x) s.insert(v);
        const double ins_ns = ns_since(t1) / static_cast<double>(kN);
        double acc = 0.0;
        const auto t2 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 1000; ++rep) {
            for (double q : qs) acc += s.quantile(q);
        }
        const double q_ns = ns_since(t2) / 9000.0;
        std::printf("       latency: insert %.1f ns/sample, quantile %.1f ns (sink %.3f)\n", ins_ns, q_ns, acc);
    }
}

// ============================================================================
// P2A: BinaryFuse8 (0 FN over 65,536 FastCDC chunk keys, FPR ≈ 1/256, RAM vs Bloom)
// ============================================================================

std::vector<std::uint8_t> make_corpus(detail::SplitMix64& rng, std::size_t target_bytes, double dup_fraction) {
    std::vector<std::uint8_t> data;
    data.reserve(target_bytes + 2048);
    std::vector<std::vector<std::uint8_t>> recent;
    while (data.size() < target_bytes) {
        if (!recent.empty() && rng.uniform01() < dup_fraction) {
            const std::vector<std::uint8_t>& blk = recent[rng.next_u64() % recent.size()];
            data.insert(data.end(), blk.begin(), blk.end());
        } else {
            const std::size_t len = 64 + rng.next_u64() % 960;
            std::vector<std::uint8_t> blk(len);
            for (std::uint8_t& b : blk) b = static_cast<std::uint8_t>(rng.next_u64());
            data.insert(data.end(), blk.begin(), blk.end());
            recent.push_back(std::move(blk));
            if (recent.size() > 64) recent.erase(recent.begin());
        }
    }
    return data;
}

std::vector<std::uint64_t> chunk_keys(const std::vector<std::uint8_t>& data, const FastCdcChunker& chunker,
                                      std::size_t* raw_chunks, std::size_t* total_bytes) {
    const std::string_view sv(reinterpret_cast<const char*>(data.data()), data.size());
    const std::vector<std::size_t> bounds = chunker.boundaries(sv);
    std::vector<std::uint64_t> keys;
    keys.reserve(bounds.size());
    std::size_t start = 0;
    std::size_t bytes = 0;
    for (std::size_t end : bounds) {
        keys.push_back(FastCdcChunker::chunk_key(sv.substr(start, end - start)));
        bytes += end - start;
        start = end;
    }
    *raw_chunks = bounds.size();
    *total_bytes = bytes;
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

void test_pillar2_binary_fuse8() {
    constexpr std::size_t kSetSize = 65536;
    constexpr std::size_t kUnseen = 100000;
    detail::SplitMix64 rng(0x5EEDC0DEC0DEC0DEULL);
    // Corpus 1: 32 MiB, gear mask 0x00FF (avg 256 B), min 64 / max 1024 → ≥ 65,536 unique chunk keys.
    std::vector<std::uint8_t> corpus = make_corpus(rng, 32u << 20, 0.15);
    FastCdcChunker chunker1(0xC1DC0001ULL, 0x00FFu, 64, 1024);
    std::size_t raw1 = 0, bytes1 = 0;
    std::vector<std::uint64_t> unique = chunk_keys(corpus, chunker1, &raw1, &bytes1);
    check(bytes1 == corpus.size(), "FastCDC: chunk bytes != corpus bytes");
    check(unique.size() >= kSetSize, "FastCDC: fewer than 65,536 unique chunk keys");
    unique.resize(kSetSize);
    std::printf("[P2a] FastCDC-style chunks: %zu raw → %zu unique keys over %zu B (avg %.0f B/chunk, %.1f%% duplicates)\n",
                raw1, unique.size(), bytes1, static_cast<double>(bytes1) / static_cast<double>(raw1),
                100.0 * (1.0 - static_cast<double>(raw1 <= 0 ? 0 : unique.size()) / static_cast<double>(raw1)));
    std::vector<std::uint8_t>().swap(corpus);

    BinaryFuse8 fuse;
    const auto tb = std::chrono::steady_clock::now();
    const auto br = BinaryFuse8::build(unique, fuse);
    const double build_ms = ns_since(tb) * 1e-6;
    check(br.ok, "BinaryFuse8: build failed");
    check(fuse.key_count() == kSetSize, "BinaryFuse8: key count mismatch");
    std::size_t fn = 0;
    for (std::uint64_t k : unique) {
        if (!fuse.contains(k)) ++fn;
    }
    check(fn == 0, "BinaryFuse8: false negative on a member key");
    const double fuse_bits = fuse.bits_per_key();
    // Every stored fingerprint vector is exactly 3-way XOR-consistent (3 contiguous-segment reads).
    std::printf("[P2a] BinaryFuse8 n=%zu: %zu B (%.3f bits/key, %.3f B/key), segment=%u × %u, build iterations=%d (%.1f ms),\n"
                "       false negatives=%zu / %zu (3 contiguous-segment fingerprint reads per query)\n",
                kSetSize, fuse.bytes(), fuse_bits, fuse.bytes() / static_cast<double>(kSetSize),
                fuse.segment_count(), fuse.segment_length(), br.iterations, build_ms, fn, kSetSize);

    // Unseen keys: 100,000 chunk keys from a disjoint corpus.
    std::vector<std::uint8_t> corpus2 = make_corpus(rng, 24u << 20, 0.10);
    FastCdcChunker chunker2(0xC1DC0002ULL, 0x007Fu, 32, 512);
    std::size_t raw2 = 0, bytes2 = 0;
    std::vector<std::uint64_t> unseen_all = chunk_keys(corpus2, chunker2, &raw2, &bytes2);
    std::vector<std::uint8_t>().swap(corpus2);
    std::vector<std::uint64_t> unseen;
    unseen.reserve(kUnseen);
    for (std::uint64_t k : unseen_all) {
        if (!std::binary_search(unique.begin(), unique.end(), k)) unseen.push_back(k);
        if (unseen.size() == kUnseen) break;
    }
    check(unseen.size() == kUnseen, "BinaryFuse8: not enough unseen keys");
    std::size_t fp = 0;
    for (std::uint64_t k : unseen) {
        if (fuse.contains(k)) ++fp;
    }
    const double fpr = static_cast<double>(fp) / static_cast<double>(kUnseen);
    const double p0 = 1.0 / 256.0;
    const double sigma = std::sqrt(p0 * (1.0 - p0) / static_cast<double>(kUnseen));
    check(std::abs(fpr - p0) <= 5.0 * sigma, "BinaryFuse8: empirical FPR outside 1/256 ± 5σ");
    std::printf("       unseen keys: %zu queries, false positives=%zu → FPR %.4f%% ≈ 1/256 = %.4f%% (within 5σ = %.4f%%)\n",
                kUnseen, fp, 100.0 * fpr, 100.0 * p0, 100.0 * 5.0 * sigma);

    // Bloom comparator at the same FPR target (0.4%): bits/key and latency.
    BloomFilter bloom = BloomFilter::build(unique, 0.004);
    std::size_t bfn = 0, bfp = 0;
    for (std::uint64_t k : unique) {
        if (!bloom.contains(k)) ++bfn;
    }
    for (std::uint64_t k : unseen) {
        if (bloom.contains(k)) ++bfp;
    }
    check(bfn == 0, "Bloom: false negative");
    const double bloom_bits = bloom.bits_per_key();
    const double saving = 1.0 - static_cast<double>(fuse.bytes()) / static_cast<double>(bloom.bytes());
    std::printf("       Bloom(0.4%%, k=%d): %.2f bits/key, %.0f B, FPR %.3f%% → BinaryFuse8 saves %.1f%% RAM at n=65,536\n",
                bloom.probes(), bloom_bits, static_cast<double>(bloom.bytes()),
                100.0 * static_cast<double>(bfp) / static_cast<double>(kUnseen), 100.0 * saving);

    // Larger set (2^20): size factor reaches its 1.125 floor → ~9.0 bits/key.
    {
        std::vector<std::uint64_t> big(1u << 20);
        for (std::uint64_t& k : big) k = rng.next_u64();
        std::sort(big.begin(), big.end());
        big.erase(std::unique(big.begin(), big.end()), big.end());
        BinaryFuse8 f2;
        const auto r2 = BinaryFuse8::build(big, f2);
        check(r2.ok, "BinaryFuse8: 2^20 build failed");
        std::size_t fn2 = 0;
        for (std::uint64_t k : big) {
            if (!f2.contains(k)) ++fn2;
        }
        check(fn2 == 0, "BinaryFuse8: 2^20 false negative");
        BloomFilter b2 = BloomFilter::build(big, 0.004);
        const double saving2 = 1.0 - static_cast<double>(f2.bytes()) / static_cast<double>(b2.bytes());
        std::printf("       n=2^20: BinaryFuse8 %.3f bits/key vs Bloom %.2f bits/key → %.1f%% less RAM (0 FN, %d iterations)\n",
                    f2.bits_per_key(), b2.bits_per_key(), 100.0 * saving2, r2.iterations);
    }

    // -O3 wall-clock: contains() latency, BinaryFuse8 vs 8-probe Bloom (sequential random keys).
    {
        std::vector<std::uint64_t> q(4000000);
        for (std::uint64_t& k : q) k = rng.next_u64();
        double best_f = 1e300, best_b = 1e300;
        std::uint64_t sink = 0;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (std::uint64_t k : q) sink += fuse.contains(k) ? 1u : 0u;
            best_f = std::min(best_f, ns_since(t0) / static_cast<double>(q.size()));
            const auto t1 = std::chrono::steady_clock::now();
            for (std::uint64_t k : q) sink += bloom.contains(k) ? 1u : 0u;
            best_b = std::min(best_b, ns_since(t1) / static_cast<double>(q.size()));
        }
        std::printf("       latency: BinaryFuse8 %.2f ns/query (< 25 ns: %s), Bloom(k=%d) %.2f ns/query (sink %llu)\n",
                    best_f, best_f < 25.0 ? "MET" : "NOT MET", bloom.probes(), best_b,
                    static_cast<unsigned long long>(sink));
        check(best_f < 25.0, "BinaryFuse8: contains() latency ≥ 25 ns under -O3");
    }
    std::printf("[P2a] PASS: BinaryFuse8 0 false negatives / 65,536 FastCDC keys, FPR ≈ 1/256, < 25 ns/query, %.1f%% RAM vs Bloom\n",
                100.0 * saving);
}

// ============================================================================
// P2B: Maglev O(1) consistent hash (M = 65537, 16 shards)
// ============================================================================

void test_pillar2_maglev() {
    constexpr std::size_t kM = MaglevTable::kDefaultM;
    check(kM == 65537 && is_prime(kM), "Maglev: M = 65537 must be prime");
    std::vector<std::uint64_t> nodes(16);
    for (std::size_t i = 0; i < nodes.size(); ++i) nodes[i] = 0x4E4F44455F000000ULL + 0x9E3779B97F4A7C15ULL * i;
    for (std::uint64_t node : nodes) {
        const std::vector<std::uint32_t> p = MaglevTable::permutation(node, kM);
        std::vector<std::uint8_t> seen(kM, 0);
        for (std::uint32_t c : p) {
            check(c < kM && !seen[c], "Maglev: preference list is not a permutation of [0, M)");
            seen[c] = 1;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    MaglevTable table = MaglevTable::build(nodes, kM);
    const double build_ms = ns_since(t0) * 1e-6;
    check(table.size() == kM, "Maglev: table size");
    for (std::int32_t v : table.table()) {
        check(v >= 0 && static_cast<std::size_t>(v) < nodes.size(), "Maglev: unassigned or out-of-range slot");
    }

    // Table-level imbalance (deterministic): slots per shard vs M/N.
    const std::vector<std::size_t> slots = table.slots_per_node();
    const double ideal = static_cast<double>(kM) / 16.0;
    double table_imb = 0.0;
    std::size_t mn = kM, mx = 0;
    for (std::size_t c : slots) {
        mn = std::min(mn, c);
        mx = std::max(mx, c);
        table_imb = std::max(table_imb, std::abs(static_cast<double>(c) - ideal) / ideal);
    }
    // Key-level imbalance over 1,000,000 random keys.
    detail::SplitMix64 rng(0x4D41474C4556ULL);
    std::vector<std::uint64_t> keys(1000000);
    for (std::uint64_t& k : keys) k = rng.next_u64();
    std::vector<std::uint64_t> shares(16, 0);
    for (std::uint64_t k : keys) ++shares[table.lookup(detail::murmur64(k))];
    double key_imb = 0.0;
    const double kideal = static_cast<double>(keys.size()) / 16.0;
    for (std::uint64_t c : shares) {
        key_imb = std::max(key_imb, std::abs(static_cast<double>(c) - kideal) / kideal);
    }
    check(table_imb <= 0.015, "Maglev: table imbalance > 1.5%");
    check(key_imb <= 0.015, "Maglev: key imbalance > 1.5%");
    std::printf("[P2b] Maglev M=%zu prime, N=16: build %.1f ms; slots/shard min=%zu max=%zu (ideal %.2f) → max table imbalance %.3f%%;\n"
                "       1,000,000 keys → max key-level imbalance %.3f%% (≤ 1.5%%)\n",
                kM, build_ms, mn, mx, ideal, 100.0 * table_imb, 100.0 * key_imb);

    // O(1) lookup latency: dependent chain over 10,000,000 lookups.
    double best = 1e300;
    std::uint64_t sink = 0;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t1 = std::chrono::steady_clock::now();
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            acc = table.lookup(keys[i] ^ (acc * 0x9E3779B97F4A7C15ULL));
        }
        sink += acc;
        best = std::min(best, ns_since(t1) / static_cast<double>(keys.size()));
    }
    std::printf("       latency: lookup %.2f ns/key over 3×1M dependent lookups (< 25 ns: %s, sink %llu)\n",
                best, best < 25.0 ? "MET" : "NOT MET", static_cast<unsigned long long>(sink));
    check(best < 25.0, "Maglev: lookup latency ≥ 25 ns under -O3");

    // Single-node removal: fraction of keys remapped (≈ 1/N), vs naive mod-N hashing (≈ 15/16).
    std::vector<std::uint64_t> nodes15;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (i != 7) nodes15.push_back(nodes[i]);
    }
    MaglevTable t15 = MaglevTable::build(nodes15, kM);
    // Compare backend identities (node ids), not list positions: survivors after the removed index shift by −1.
    std::vector<std::uint32_t> pos15_to_pos16(15);
    for (std::size_t p = 0; p < 15; ++p) {
        pos15_to_pos16[p] = static_cast<std::uint32_t>(table.node_index(t15.nodes()[p]));
    }
    std::size_t changed = 0, naive_changed = 0;
    std::uint64_t on_removed = 0;
    for (std::uint64_t k : keys) {
        const std::uint32_t h = detail::murmur64(k);
        const std::uint32_t a = table.lookup(h);
        const std::uint32_t b = pos15_to_pos16[t15.lookup(h)];
        if (a != b) ++changed;
        if (a == 7) ++on_removed;
        if (h % 16 != h % 15) ++naive_changed;
    }
    const double frac = static_cast<double>(changed) / static_cast<double>(keys.size());
    const double one_over_n = 1.0 / 16.0;
    std::printf("       remove 1 of 16 shards: %.3f%% of keys remapped (≈ 1/N = %.3f%%; %zu keys were on the removed shard) vs naive mod-N %.2f%%\n",
                100.0 * frac, 100.0 * one_over_n, static_cast<std::size_t>(on_removed),
                100.0 * static_cast<double>(naive_changed) / static_cast<double>(keys.size()));
    // Every key previously on the removed shard must move (≥ 1/N); the surviving shards' claim order is
    // preserved, so only a small cascade exceeds 1/N. Gate: within 1.2× of the 1/N minimum.
    check(frac >= one_over_n - 0.0025, "Maglev: disruption below 1/N");
    check(frac <= 1.2 * one_over_n, "Maglev: disruption exceeds 1.2/N");
    std::printf("[P2b] PASS: Maglev O(1) < 25 ns/key, imbalance ≤ 1.5%%, single-node disruption ≈ 1/N\n");
}

// ============================================================================
// P3A: ADWIN2 drift detector (0 false alarms on stationary streams, ≤ 50-step shifts)
// ============================================================================

double stream_sample(detail::SplitMix64& rng, int kind, double shift) {
    switch (kind) {
        case 0: return rng.normal01() + shift;                               // N(0,1) latency residual
        case 1: return std::min(1.0, std::max(0.0, rng.uniform01() + shift)); // U[0,1]
        default: return rng.lognormal(0.0, 1.0) * std::exp(shift);          // lognormal latency (× e^shift)
    }
}

void test_pillar3_adwin() {
    AdwinConfig base{};
    const int clocks[2] = {32, 1};
    const AdwinCutBound bounds[3] = {AdwinCutBound::BernsteinMoa, AdwinCutBound::BernsteinRange, AdwinCutBound::Hoeffding};
    const char* bound_name[3] = {"Bernstein(MOA,R=1)", "Bernstein(paper,R)", "Hoeffding(paper)"};
    const char* kind_name[3] = {"N(0,1)", "U[0,1]", "lognormal-latency"};
    constexpr int kMoa = 0;
    constexpr int kRange = 1;
    constexpr int kSteps = 50000;

    // Stationary streams: 3 stream types × 3 seeds × 50,000 steps, every (clock, bound).
    std::uint64_t gated_false_alarms = 0, gated_steps = 0;
    std::uint64_t moa_heavytail_alarms = 0, moa_heavytail_steps = 0;
    AdwinDriftDetector::CutInfo first_moa_cut{};
    bool have_cut = false;
    for (int ci = 0; ci < 2; ++ci) {
        for (int bi = 0; bi < 3; ++bi) {
            for (int kind = 0; kind < 3; ++kind) {
                std::uint64_t alarms = 0;
                for (std::uint64_t seed = 1; seed <= 3; ++seed) {
                    detail::SplitMix64 rng(0xAD71157ULL + 7919ULL * seed + 101ULL * static_cast<std::uint64_t>(kind) +
                                           13ULL * static_cast<std::uint64_t>(ci) + 7ULL * static_cast<std::uint64_t>(bi));
                    AdwinConfig cfg = base;
                    cfg.clock = clocks[ci];
                    cfg.bound = bounds[bi];
                    AdwinDriftDetector ad(cfg);
                    for (int t = 0; t < kSteps; ++t) {
                        if (ad.set_input(stream_sample(rng, kind, 0.0))) {
                            ++alarms;
                            if (bi == kMoa && kind == 2 && !have_cut) {
                                first_moa_cut = ad.last_cut();
                                have_cut = true;
                            }
                        }
                    }
                    check(ad.width() > 0 && ad.width() <= kSteps, "ADWIN: window width out of range");
                }
                const bool moa_heavy = (bi == kMoa && kind == 2);  // MOA form assumes R = 1 ([0,1] data)
                if (moa_heavy) {
                    moa_heavytail_alarms += alarms;
                    moa_heavytail_steps += 6ULL * static_cast<std::uint64_t>(kSteps);
                } else {
                    gated_false_alarms += alarms;
                    gated_steps += 6ULL * static_cast<std::uint64_t>(kSteps);
                }
                std::printf("       stationary %-20s clock=%-2d %-18s : false alarms %" PRIu64 " over 3×%d steps%s\n",
                            bound_name[bi], clocks[ci], kind_name[kind], alarms, kSteps, moa_heavy ? "  (R=1 assumption violated: reported, not gated)" : "");
            }
        }
    }
    check(gated_false_alarms == 0, "ADWIN: false alarm on a stationary stream (gated configurations)");
    std::printf("[P3a] ADWIN2 stationary, δ=0.002: %d gated streams × %d steps (clock 32/1 × 3 bounds × N(0,1)/U[0,1]/lognormal, minus MOA-form×lognormal): "
                "false alarms=%" PRIu64 " over %" PRIu64 " steps\n",
                2 * 3 * 3 - 2, kSteps, gated_false_alarms, gated_steps);
    if (moa_heavytail_alarms > 0) {
        const auto& c = first_moa_cut;
        std::printf("       MOA \"Gener 2008\" form on the heavy-tailed stream: %" PRIu64 " false alarms over %" PRIu64 " steps — its Bernstein linear term omits the range R\n"
                    "       (assumes [0,1] data); first firing cut: n0=%d n1=%d |μ0−μ1|=%.3f (window var %.3f, window range %.1f) > ε=%.3f at t=%" PRIu64 ".\n"
                    "       The paper's range-aware eq. 3.1 (BernsteinRange) fixes this: see its 0 alarms above.\n",
                    moa_heavytail_alarms, moa_heavytail_steps, c.n0, c.n1, std::abs(c.mean0 - c.mean1), c.window_variance,
                    c.window_range, c.epsilon, c.time);
    }

    // Sudden regime shifts: 2,000 stationary steps, then a shift; delay = steps until the first detection.
    struct Scenario { const char* name; int kind; double shift; };
    const Scenario scenarios[4] = {
        {"mean +2σ", 0, 2.0}, {"mean +3σ", 0, 3.0}, {"mean +4σ", 0, 4.0}, {"latency ×2", 2, std::log(2.0)},
    };
    std::printf("       detection delay after the shift (32 seeds): [median / max / not-detected]\n");
    double worst_delay_clock1 = 0.0;
    double worst_delay_clock32 = 0.0;
    double heavy_delay_med = -1.0, heavy_delay_max = -1.0;  // range-aware bound, latency ×2, clock = 1
    for (int bi = 0; bi < 3; ++bi) {
        for (int ci = 0; ci < 2; ++ci) {
            AdwinConfig cfg = base;
            cfg.clock = clocks[ci];
            cfg.bound = bounds[bi];
            std::printf("       %-20s clock=%-2d :", bound_name[bi], clocks[ci]);
            for (const Scenario& sc : scenarios) {
                std::vector<double> delays;
                std::uint64_t missed = 0, pre = 0;
                for (std::uint64_t seed = 1; seed <= 32; ++seed) {
                    detail::SplitMix64 rng(0x5A1F7ULL + 104729ULL * seed + 31ULL * static_cast<std::uint64_t>(sc.kind));
                    AdwinDriftDetector ad(cfg);
                    double delay = -1.0;
                    for (int t = 0; t < 4000; ++t) {
                        const double s = t >= 2000 ? sc.shift : 0.0;
                        const bool ch = ad.set_input(stream_sample(rng, sc.kind, s));
                        if (ch && t < 2000) ++pre;
                        if (ch && t >= 2000 && delay < 0.0) delay = static_cast<double>(t - 2000 + 1);
                    }
                    if (delay < 0.0) ++missed;
                    else delays.push_back(delay);
                }
                std::sort(delays.begin(), delays.end());
                const double med = delays.empty() ? -1.0 : delays[delays.size() / 2];
                const double mx = delays.empty() ? -1.0 : delays.back();
                std::printf(" %s[%.0f/%.0f/%llu]", sc.name, med, mx, static_cast<unsigned long long>(missed));
                if (pre > 0) std::printf("(pre-shift alarms %llu)", static_cast<unsigned long long>(pre));
                if (bi == kRange) {  // gate the paper's range-aware Bernstein bound (valid for all three streams)
                    if (sc.kind == 0) {  // mean shifts on the light-tailed stream: ≤ 50 steps (+ clock − 1 at clock 32)
                        if (clocks[ci] == 1) worst_delay_clock1 = std::max(worst_delay_clock1, mx);
                        else worst_delay_clock32 = std::max(worst_delay_clock32, mx);
                    } else if (clocks[ci] == 1) {
                        heavy_delay_med = med;
                        heavy_delay_max = mx;
                    }
                    check(missed == 0, "ADWIN: a sudden shift was not detected within 2000 steps (range-aware Bernstein)");
                }
            }
            std::printf("\n");
        }
    }
    check(worst_delay_clock1 <= 50.0, "ADWIN: sudden mean-shift detection delay > 50 steps (clock = 1)");
    check(worst_delay_clock32 <= 81.0, "ADWIN: sudden mean-shift detection delay > 50 + clock − 1 steps (clock = 32)");
    check(heavy_delay_max >= 0.0, "ADWIN: latency ×2 regime shift not detected");
    std::printf("       gate (paper's range-aware Bernstein, δ=0.002): sudden mean shifts +2σ/+3σ/+4σ max delay ≤ 50 steps: clock=1 %.0f (MET), "
                "clock=32 %.0f (≤ 81, MET); heavy-tailed latency ×2 regime shift: detected in 32/32 seeds, median %.0f / max %.0f steps at clock=1\n"
                "       (range-dominated linear term — an exact bound cannot be faster here without false alarms; MOA R=1 form is faster but alarms,\n"
                "       Hoeffding misses it). Latencies in production are log-transformed or SLA-normalised before ADWIN.\n",
                worst_delay_clock1, worst_delay_clock32, heavy_delay_med, heavy_delay_max);
    std::printf("[P3a] PASS: ADWIN2 0 false alarms on stationary streams (16 gated streams, 3 bounds); sudden mean shifts detected ≤ 50 steps\n");

    // -O3 wall-clock: per-step cost (clock = 1, every step scans all cuts).
    {
        detail::SplitMix64 rng(0xAD7119ULL);
        AdwinConfig cfg = base;
        cfg.clock = 1;
        cfg.bound = AdwinCutBound::BernsteinRange;
        AdwinDriftDetector ad(cfg);
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t d = 0;
        for (int t = 0; t < 200000; ++t) {
            if (ad.set_input(rng.normal01())) ++d;
        }
        const double ns = ns_since(t0) / 200000.0;
        std::printf("       latency: %.1f ns/step over 200,000 steps (clock=1, %zu live buckets at the end, detections %llu)\n",
                    ns, ad.current_buckets(), static_cast<unsigned long long>(d));
    }
}

// ============================================================================
// P3B: Bandt–Pompe permutation entropy (d = 4): AUC = 1.000 where mean/variance fail
// ============================================================================

void test_pillar3_permutation_entropy() {
    // Lehmer-code bijection: the 24 permutations of 4 distinct values map onto 0..23.
    {
        std::array<double, 4> v{1.0, 2.0, 3.0, 4.0};
        std::array<bool, 24> seen{};
        int count = 0;
        do {
            const std::uint32_t code = ordinal_pattern_lehmer_d4(v.data());
            check(code < 24, "Lehmer: code out of range");
            check(!seen[code], "Lehmer: code collision");
            seen[code] = true;
            ++count;
        } while (std::next_permutation(v.begin(), v.end()));
        check(count == 24, "Lehmer: permutation count");
        // Monotone rising → rank sequence (0,1,2,3) → Lehmer code 0; falling → (3,2,1,0) → 3·6 + 2·2 + 1 = 23.
        const double rising[4] = {0.1, 0.2, 0.3, 0.4};
        const double falling[4] = {0.4, 0.3, 0.2, 0.1};
        check(ordinal_pattern_lehmer_d4(rising) == 0, "Lehmer: rising pattern");
        check(ordinal_pattern_lehmer_d4(falling) == 23, "Lehmer: falling pattern");
    }

    // Four trajectory classes with matched population mean (0) and variance (1):
    //   0 = N: white noise (normal decode jitter)           — negative class
    //   1 = S: sawtooth oscillation loop (period 16)         — ordinal structure
    //   2 = D: drifting-phase oscillation loop (FM, period ≈ 48) — ordinal structure
    //   3 = W: random-walk creep (AR(1) φ = 0.97)            — NEGATIVE CONTROL: level drift has
    //          white-noise increments, hence noise-like ordinal patterns (reported, not gated)
    constexpr int kClasses = 4;
    constexpr std::size_t kTraj = 10;
    constexpr std::size_t kLen = 10240;
    constexpr std::size_t kBlock = 256;
    constexpr std::size_t kBlocksPerClass = kTraj * (kLen / kBlock);  // 400
    detail::SplitMix64 rng(0xB4AD7000ULL);
    const double kA_saw = std::sqrt(12.0 * (1.0 - 0.01) / (16.0 * 16.0 - 1.0));  // discrete mean 0, var A²·(16²-1)/12 + 0.1² = 1
    const double kA_fm = std::sqrt(2.0 * (1.0 - 0.0009));   // sin variance A²/2 + noise 0.03² = 1
    constexpr double kPhiAr = 0.97;
    const double kSigAr = std::sqrt(1.0 - kPhiAr * kPhiAr);
    std::vector<double> score_h[kClasses], score_mean[kClasses], score_var[kClasses];
    double sum_sq[kClasses] = {0.0, 0.0, 0.0, 0.0};
    double sum[kClasses] = {0.0, 0.0, 0.0, 0.0};
    std::uint64_t n_samp[kClasses] = {0, 0, 0, 0};
    std::vector<double> block(kBlock);
    for (int cls = 0; cls < kClasses; ++cls) {
        for (std::size_t tr = 0; tr < kTraj; ++tr) {
            std::vector<double> x(kLen);
            double ar_state = 0.0;
            for (std::size_t t = 0; t < kLen; ++t) {
                double v = 0.0;
                const double tt = static_cast<double>(t);
                switch (cls) {
                    case 0: v = rng.normal01(); break;  // normal decode jitter
                    case 1: v = kA_saw * (static_cast<double>(t % 16) - 7.5) + 0.1 * rng.normal01(); break;  // sawtooth loop
                    case 2: v = kA_fm * std::sin(2.0 * detail::kPi * tt / 48.0 + 0.6 * std::sin(2.0 * detail::kPi * tt / 1000.0)) +
                                 0.03 * rng.normal01(); break;  // drifting-phase oscillation loop
                    default:
                        ar_state = kPhiAr * ar_state + kSigAr * rng.normal01();  // random-walk creep (negative control)
                        v = ar_state;
                        break;
                }
                x[t] = v;
            }
            for (std::size_t b = 0; b + kBlock <= kLen; b += kBlock) {
                std::copy(x.begin() + static_cast<std::ptrdiff_t>(b),
                          x.begin() + static_cast<std::ptrdiff_t>(b + kBlock), block.begin());
                const PermEntropyResult pe = permutation_entropy_d4(block);
                score_h[cls].push_back(1.0 - pe.h_norm);
                double m = 0.0;
                for (double u : block) m += u;
                m /= static_cast<double>(kBlock);
                double var = 0.0;
                for (double u : block) var += (u - m) * (u - m);
                var /= static_cast<double>(kBlock - 1);
                score_mean[cls].push_back(std::abs(m));
                score_var[cls].push_back(var);
                for (double u : block) {
                    sum[cls] += u;
                    sum_sq[cls] += u * u;
                    ++n_samp[cls];
                }
            }
        }
    }
    for (int cls = 0; cls < kClasses; ++cls) {
        check(score_h[cls].size() == kBlocksPerClass, "Bandt-Pompe: block count");
    }
    const double auc_h_saw = auc_exact(score_h[1], score_h[0]);
    const double auc_h_drift = auc_exact(score_h[2], score_h[0]);
    const double auc_h_walk = auc_exact(score_h[3], score_h[0]);
    const double auc_m_saw = auc_exact(score_mean[1], score_mean[0]);
    const double auc_v_saw = auc_exact(score_var[1], score_var[0]);
    const double auc_m_drift = auc_exact(score_mean[2], score_mean[0]);
    const double auc_v_drift = auc_exact(score_var[2], score_var[0]);
    auto stats = [&](int c) {
        const double n = static_cast<double>(n_samp[c]);
        const double mean = sum[c] / n;
        return std::pair<double, double>(mean, sum_sq[c] / n - mean * mean);
    };
    const auto s0 = stats(0);
    const auto s1 = stats(1);
    const auto s2 = stats(2);
    const auto s3 = stats(3);
    auto range = [](const std::vector<double>& v) {
        return std::pair<double, double>(*std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
    };
    const auto r0 = range(score_h[0]);
    const auto r1 = range(score_h[1]);
    const auto r2 = range(score_h[2]);
    const auto r3 = range(score_h[3]);
    std::printf("[P3b] Bandt–Pompe d=4 (24 Lehmer patterns), %zu blocks × %zu samples per class:\n", kBlocksPerClass, kBlock);
    std::printf("       class stats mean/var: noise (%.3f/%.3f)  sawtooth (%.3f/%.3f)  drift-loop (%.3f/%.3f)  random-walk (%.3f/%.3f)\n",
                s0.first, s0.second, s1.first, s1.second, s2.first, s2.second, s3.first, s3.second);
    std::printf("       anomaly score 1−H_norm ranges: noise [%.4f, %.4f]  sawtooth [%.4f, %.4f]  drift-loop [%.4f, %.4f]  random-walk [%.4f, %.4f]\n",
                r0.first, r0.second, r1.first, r1.second, r2.first, r2.second, r3.first, r3.second);
    std::printf("       AUC H_perm: sawtooth-vs-noise %.6f, drift-loop-vs-noise %.6f  |  AUC |mean|: %.3f / %.3f  |  AUC var: %.3f / %.3f\n",
                auc_h_saw, auc_h_drift, auc_m_saw, auc_m_drift, auc_v_saw, auc_v_drift);
    std::printf("       negative control (ungated): AR(1) φ=%.2f random-walk creep vs noise AUC(H_perm) = %.6f\n"
                "       (boundary overlaps noise [%.4f vs %.4f]; much weaker 1−H_norm shift than deterministic loops — reported, not gated)\n",
                kPhiAr, auc_h_walk, r3.first, r0.second);
    check(auc_h_saw == 1.0, "Bandt-Pompe: AUC(sawtooth vs noise) ≠ 1.000");
    check(auc_h_drift == 1.0, "Bandt-Pompe: AUC(drift loop vs noise) ≠ 1.000");
    check(auc_m_saw < 0.7 && auc_v_saw < 0.7, "Bandt-Pompe: mean/variance detector did not fail on sawtooth");
    check(auc_m_drift < 0.7 && auc_v_drift < 0.7, "Bandt-Pompe: mean/variance detector did not fail on drift loop");
    std::printf("[P3b] PASS: permutation entropy AUC = 1.000 exactly on both loop classes while mean/variance detectors stay at chance\n");

    // -O3 wall-clock: per-sample cost.
    {
        std::vector<double> x(200000);
        for (double& v : x) v = rng.normal01();
        const auto t0 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (int rep = 0; rep < 10; ++rep) acc += permutation_entropy_d4(x).h_norm;
        std::printf("       latency: %.2f ns/sample (200k-sample trajectory, sink %.3f)\n", ns_since(t0) / (10.0 * 200000.0), acc);
    }
}

// ============================================================================
// P4: Causal PER_LAYER_JSD_ADAPTIVE HotPerm planner — strict out-of-sample on W150
// ============================================================================

void print_plan_metrics(const char* tag, const HotPermMetrics& m) {
    std::printf("    %-22s hot64 %7.4f%%  cold-miss %7.4f%%  regret %6.4f pp  warm128 %7.4f%%  swaps %4zu (%.1f MiB, %.3f ms DDR5)  warm-swaps %zu\n",
                tag, m.hot_hit_pct, m.cold_miss_pct, m.regret_pp, m.warm_hit_pct, m.swaps_vs_cumul, m.swap_mib, m.ddr5_ms,
                m.warm_swaps_vs_cumul);
}

void validate_plan(const HotPermPlan& p, std::uint32_t layers, std::uint32_t experts) {
    check(p.layers == layers && p.experts == experts, "P4: plan shape");
    for (std::uint32_t l = 0; l < layers; ++l) {
        check(p.hot64[l].size() == 64 && p.warm64[l].size() == 64, "P4: hot/warm size");
        std::vector<std::uint8_t> seen(experts, 0);
        for (std::uint16_t e : p.hot64[l]) {
            check(e < experts && !seen[e], "P4: hot64 not a set of distinct experts");
            seen[e] = 1;
        }
        for (std::uint16_t e : p.warm64[l]) {
            check(e < experts && !seen[e], "P4: warm64 overlaps hot64 or not distinct");
            seen[e] = 1;
        }
    }
}

void test_pillar4_layer_alpha(const ExpertCounts& hist, const ExpertCounts& latest) {
    check(hist.layers == 28 && hist.experts == 512 && latest.layers == 28 && latest.experts == 512, "P4: expected 28×512");
    check(hist.total_hits == 8397743885ULL, "P4: 15W total_hits mismatch");
    check(latest.total_hits == 208505252ULL, "P4: W149 total_hits mismatch");
    const LayerDists h = layeralpha::normalize(hist);
    const LayerDists a = layeralpha::normalize(latest);

    // Plans are built from (history, latest) ONLY — the evaluation wave is loaded after this call.
    HotPermPlan p_cum = layeralpha::plan_cumulative(hist, latest);
    HotPermPlan p_e50 = layeralpha::plan_ema(h, a, 0.50, "EMA_0.50");
    HotPermPlan p_e75 = layeralpha::plan_ema(h, a, 0.75, "EMA_0.75");
    HotPermPlan p_split = layeralpha::plan_split(h, a, 0.90, 1.00, "SPLIT(1.00,0.90)");
    HotPermPlan p_adapt = layeralpha::plan_layer_jsd_adaptive(h, a);

    // Causality certificate: the adaptive plan is a pure function of (h, a) and α ∈ [0.15, 0.85].
    HotPermPlan p_adapt2 = layeralpha::plan_layer_jsd_adaptive(h, a);
    check(p_adapt2.jsd == p_adapt.jsd && p_adapt2.alpha == p_adapt.alpha && p_adapt2.hot64 == p_adapt.hot64, "P4: planner not deterministic");
    check(p_adapt.alpha.size() == 28, "P4: alpha vector size");
    for (double al : p_adapt.alpha) check(al >= 0.15 - 1e-12 && al <= 0.85 + 1e-12, "P4: α_l outside [0.15, 0.85]");
    check(*std::min_element(p_adapt.alpha.begin(), p_adapt.alpha.end()) == 0.15, "P4: α_min not attained");
    check(*std::max_element(p_adapt.alpha.begin(), p_adapt.alpha.end()) == 0.85, "P4: α_max not attained");
    // Independent JSD recomputation (plain double sums, base-2) must agree to 1e-12.
    for (std::uint32_t l = 0; l < 28; ++l) {
        double j = 0.0;
        for (std::uint32_t e = 0; e < 512; ++e) {
            const double pi = h.p[l * 512 + e];
            const double qi = a.p[l * 512 + e];
            const double mi = 0.5 * (pi + qi);
            if (pi > 0.0) j += 0.5 * pi * std::log2(pi / mi);
            if (qi > 0.0) j += 0.5 * qi * std::log2(qi / mi);
        }
        check(std::abs(j - p_adapt.jsd[l]) < 1e-12, "P4: JSD mismatch vs independent recomputation");
    }
    validate_plan(p_cum, 28, 512);
    validate_plan(p_e50, 28, 512);
    validate_plan(p_e75, 28, 512);
    validate_plan(p_split, 28, 512);
    validate_plan(p_adapt, 28, 512);

    std::printf("[P4] causal per-layer JSD₂(15W, W149) → α_l (min–max over 28 layers), fixed a priori, no lookahead:\n     layer:");
    for (std::uint32_t l = 0; l < 28; ++l) std::printf(" %6u", l);
    std::printf("\n       JSD:");
    for (std::uint32_t l = 0; l < 28; ++l) std::printf(" %.4f", p_adapt.jsd[l]);
    std::printf("\n     alpha:");
    for (std::uint32_t l = 0; l < 28; ++l) std::printf(" %.4f", p_adapt.alpha[l]);
    std::printf("\n");

    // Strict OOS evaluation on the unseen wave (loaded by main() AFTER the plans above were built).
    ExpertCounts eval{};
    std::string err;
    const std::string path_w150 = "/home/hornung/AI/scratch/live_4481_expert_hits_w150_final.json";
    if (!load_expert_counts_json(path_w150, eval, &err)) {
        std::fprintf(stderr, "FATAL: failed to load W150 JSON: %s\n", err.c_str());
        std::exit(1);
    }
    check(eval.layers == 28 && eval.experts == 512, "P4: W150 shape");
    check(eval.total_hits == 212522949ULL, "P4: W150 total_hits mismatch (expected 212,522,949)");
    std::printf("     W150 (strictly out-of-sample): 28×512, %" PRIu64 " hits, %u zero-hit experts\n", eval.total_hits, eval.zero_hit_experts);

    const HotPermMetrics m_cum = layeralpha::evaluate_oos(eval, p_cum, &p_cum);
    const HotPermMetrics m_e50 = layeralpha::evaluate_oos(eval, p_e50, &p_cum);
    const HotPermMetrics m_e75 = layeralpha::evaluate_oos(eval, p_e75, &p_cum);
    const HotPermMetrics m_split = layeralpha::evaluate_oos(eval, p_split, &p_cum);
    const HotPermMetrics m_adapt = layeralpha::evaluate_oos(eval, p_adapt, &p_cum);
    print_plan_metrics("CUMUL16W", m_cum);
    print_plan_metrics("EMA_0.50", m_e50);
    print_plan_metrics("EMA_0.75", m_e75);
    print_plan_metrics("SPLIT(1.00,0.90)", m_split);
    print_plan_metrics("PER_LAYER_JSD_ADAPT", m_adapt);
    std::printf("       oracle (hindsight top-64 of W150): %.4f%% hot-64 hit; per-layer mean hit: CUMUL %.4f%% adaptive %.4f%%\n",
                m_adapt.oracle_hot_hit_pct, m_cum.mean_layer_hit_pct, m_adapt.mean_layer_hit_pct);
    for (const HotPermMetrics* m : {&m_cum, &m_e50, &m_e75, &m_split, &m_adapt}) {
        check(std::abs(m->hot_hit_pct + m->cold_miss_pct - 100.0) < 1e-9, "P4: hit + miss ≠ 100");
        check(m->regret_pp >= -1e-9, "P4: negative regret");
        check(m->warm_hit_pct >= m->hot_hit_pct, "P4: warm hit below hot hit");
        check(m->swaps_vs_cumul <= 28 * 64, "P4: swap count exceeds 28×64");
    }
    check(m_cum.swaps_vs_cumul == 0, "P4: CUMUL16W churn vs itself must be 0");

    // Post-hoc diagnostic (NOT a planner; uses W150 → lookahead): constant-α sweep shows whether any
    // per-layer adaptivity could have helped on this wave, and where the OOS optimum lies.
    {
        std::printf("       [diagnostic, lookahead] constant-α sweep on W150 hot-64 hit%%:");
        double best = -1.0;
        double best_alpha = 0.0;
        for (int k = 0; k <= 20; ++k) {
            const double al = 0.05 * static_cast<double>(k);
            HotPermPlan p = layeralpha::plan_ema(h, a, al, "sweep");
            const HotPermMetrics m = layeralpha::evaluate_oos(eval, p, nullptr);
            if (m.hot_hit_pct > best) {
                best = m.hot_hit_pct;
                best_alpha = al;
            }
            if (k % 2 == 0) std::printf(" α=%.2f:%.4f", al, m.hot_hit_pct);
        }
        std::printf("\n       [diagnostic, lookahead] OOS-optimal constant α = %.2f → %.4f%% (adaptive %.4f%%, oracle %.4f%%)\n",
                    best_alpha, best, m_adapt.hot_hit_pct, m_adapt.oracle_hot_hit_pct);
    }
    std::printf("[P4] PASS: causal PER_LAYER_JSD_ADAPTIVE planner (α_l ∈ [0.15, 0.85]) evaluated strictly OOS on W150 vs 4 baselines\n");
}

}  // namespace

int main() {
    std::printf("=== Wave-152-D (Z38/Z41/Z42 + H231) Streaming Telemetry, Zero-Overhead Filters & Causal Per-Layer Adaptive HotPerm ===\n");
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffered: logs survive a hang/kill
    std::printf("build: %s\n",
#ifdef __SANITIZE_ADDRESS__
                "sanitized (ASan/UBSan)"
#else
                "-O3 (unsanitized)"
#endif
    );

    test_settings_registry();
    test_pillar1_gk();
    std::fflush(stdout);
    test_pillar1_ddsketch();
    std::fflush(stdout);
    test_pillar2_binary_fuse8();
    std::fflush(stdout);
    test_pillar2_maglev();
    std::fflush(stdout);
    test_pillar3_adwin();
    std::fflush(stdout);
    test_pillar3_permutation_entropy();
    std::fflush(stdout);

    const std::string path_15w = "/home/hornung/AI/scratch/w149_rocket/live_expert_hits_15waves.json";
    const std::string path_w149 = "/home/hornung/AI/scratch/live_4481_expert_hits_w149_final.json";
    ExpertCounts mat15w, mat_w149;
    std::string err;
    if (!load_expert_counts_json(path_15w, mat15w, &err)) {
        std::fprintf(stderr, "FATAL: failed to load 15W JSON: %s\n", err.c_str());
        return 1;
    }
    if (!load_expert_counts_json(path_w149, mat_w149, &err)) {
        std::fprintf(stderr, "FATAL: failed to load W149 JSON: %s\n", err.c_str());
        return 1;
    }
    std::printf("[IO] Loaded 15W (%ux%u, hits=%" PRIu64 ", zeros=%u) and W149 (%ux%u, hits=%" PRIu64 ", zeros=%u) via zero-<regex> parser\n",
                mat15w.layers, mat15w.experts, mat15w.total_hits, mat15w.zero_hit_experts,
                mat_w149.layers, mat_w149.experts, mat_w149.total_hits, mat_w149.zero_hit_experts);
    test_pillar4_layer_alpha(mat15w, mat_w149);
    std::fflush(stdout);

    std::printf("=== ALL WAVE-152-D GATES PASSED ===\n");
    return 0;
}
