// CPU-only unit + stress test for Wave-154-D (CONTRACT_53 / N114-B144):
//   1. EytzingerBfsIndex<T> + PartitionedEliasFanoCodec + WaveletMatrix512  (H293-1)
//   2. SurfRangeFilter (Base / Hash8 / Real8)                              (Z57-1)
//   3. FasterHybridLogCpr (3-region HybridLog + fuzzy CPR checkpoint FSM)  (Z57-2)
//   4. FsstRandomAccessCodec (<=255 symbols, escape 0xFF, O(1) decode)     (Z58-1)
//   5. BitWeavingSwarScanner (BitWeaving/H SWAR + BitWeaving/V early-exit) (Z58-2)
//
// 0% GPU, pure ISO C++20, ASan+UBSan clean, -Wall -Wextra -Werror -Wpedantic -UNDEBUG.

#include "nemochonk_w154_d_eytzpef_surf_faster_fsst_bitweaving.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace hf::nemochonk::w154d;

namespace {

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed) {}
    std::uint64_t next_u64() {
        state = splitmix64_step(state);
        return state;
    }
    std::uint32_t next_u32() { return static_cast<std::uint32_t>(next_u64() & 0xFFFFFFFFULL); }
    std::uint64_t uniform(std::uint64_t bound) { return bound == 0 ? 0 : next_u64() % bound; }
};

std::string make_be8_key(std::uint64_t v) {
    std::string s(8, '\0');
    for (int i = 7; i >= 0; --i) {
        s[static_cast<std::size_t>(i)] = static_cast<char>(v & 0xFFULL);
        v >>= 8U;
    }
    return s;
}

std::uint64_t g_checks = 0;
#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);      \
            std::abort();                                                               \
        }                                                                               \
    } while (0)

// ============================================================================
// 1a. EytzingerBfsIndex<T>
// ============================================================================

void test_eytzinger_bfs() {
    Rng rng(0xE172196EULL);

    // Exhaustive slot_to_sorted_index verification for all n = 1..128.
    for (std::size_t n = 1; n <= 128; ++n) {
        std::vector<std::uint64_t> sorted(n);
        for (std::size_t i = 0; i < n; ++i) sorted[i] = i * 3U + 7U;
        EytzingerBfsIndex<std::uint64_t> idx;
        CHECK(idx.build_from_sorted(sorted));
        CHECK(idx.verify_bst_invariant());
        for (std::size_t slot = 1; slot <= n; ++slot) {
            const std::size_t pos = EytzingerBfsIndex<std::uint64_t>::slot_to_sorted_index(slot, n);
            CHECK(pos < n);
            CHECK(idx.slot_value(slot) == sorted[pos]);
        }
    }

    // Fail-closed unsorted rejection.
    {
        std::vector<std::uint32_t> bad{10, 20, 15, 30};
        EytzingerBfsIndex<std::uint32_t> idx;
        CHECK(!idx.build_from_sorted(bad));
    }

    // Empty index.
    {
        std::vector<std::uint32_t> empty_v;
        EytzingerBfsIndex<std::uint32_t> idx;
        CHECK(idx.build_from_sorted(empty_v));
        CHECK(idx.empty());
        CHECK(idx.lower_bound_slot(42) == EytzingerBfsIndex<std::uint32_t>::kNotFound);
        CHECK(idx.lower_bound_index(42) == 0U);
    }

    // Edge sizes with heavy duplicates.
    for (std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5},
                          std::size_t{7}, std::size_t{15}, std::size_t{16}, std::size_t{17}}) {
        std::vector<std::int64_t> sorted(n);
        for (std::size_t i = 0; i < n; ++i) {
            sorted[i] = static_cast<std::int64_t>((i / 2U) * 10U + 100U);
        }
        EytzingerBfsIndex<std::int64_t> idx;
        CHECK(idx.build_from_sorted(sorted));
        CHECK(idx.verify_bst_invariant());
        for (std::int64_t q = 80; q <= 260; ++q) {
            const auto it = std::lower_bound(sorted.begin(), sorted.end(), q);
            const std::size_t exp = static_cast<std::size_t>(it - sorted.begin());
            const std::size_t got = idx.lower_bound_index(q);
            CHECK(got == exp);
            if (exp < n) {
                const std::size_t slot = idx.lower_bound_slot(q);
                CHECK(slot >= 1U && slot <= n);
                CHECK(idx.slot_value(slot) == sorted[exp]);
            } else {
                CHECK(idx.lower_bound_slot(q) == EytzingerBfsIndex<std::int64_t>::kNotFound);
            }
        }
    }

    // 100,000 queries across non-power-of-2 N=14,336 (with duplicate steps) and power-of-2 N=65,536.
    std::size_t total_queries = 0;
    for (std::size_t n : {std::size_t{14336}, std::size_t{65536}}) {
        std::vector<std::uint64_t> sorted(n);
        std::uint64_t acc = 1000;
        for (std::size_t i = 0; i < n; ++i) {
            // Inject duplicate plateau steps (like 17W CDF zero-count experts).
            if (i == n / 7U || i == n / 3U || i == (2U * n) / 3U) {
                sorted[i] = acc;
            } else {
                acc += 1U + rng.uniform(19U);
                sorted[i] = acc;
            }
        }
        EytzingerBfsIndex<std::uint64_t> idx;
        CHECK(idx.build_from_sorted(sorted));
        CHECK(idx.verify_bst_invariant());

        const std::uint64_t min_v = sorted.front();
        const std::uint64_t max_v = sorted.back();
        const std::size_t q_count = 50000;
        for (std::size_t q = 0; q < q_count; ++q) {
            std::uint64_t key = 0;
            const std::uint64_t mode = q % 10U;
            if (mode == 0U) key = min_v - 1U - rng.uniform(500U);       // < min
            else if (mode == 1U) key = max_v + 1U + rng.uniform(500U);  // > max
            else if (mode == 2U) key = sorted[rng.uniform(n)];          // exact hit (incl. duplicates)
            else key = min_v + rng.uniform(max_v - min_v + 1U);         // gap/hit
            const auto it = std::lower_bound(sorted.begin(), sorted.end(), key);
            const std::size_t exp = static_cast<std::size_t>(it - sorted.begin());
            const std::size_t got = idx.lower_bound_index(key);
            CHECK(got == exp);
            const std::size_t slot = idx.lower_bound_slot(key);
            if (exp < n) {
                CHECK(slot >= 1U && slot <= n && idx.slot_value(slot) == sorted[exp]);
            } else {
                CHECK(slot == 0U);
            }
            ++total_queries;
        }
    }
    CHECK(total_queries == 100000U);
    std::printf("[P1a] EytzingerBfsIndex: PASS (100,000 queries, 0 mismatches, N=1..128 + 14336 + 65536)\n");
}

// ============================================================================
// 1b. PartitionedEliasFanoCodec (PEF)
// ============================================================================

void test_pef() {
    Rng rng(0x9EF0C0DEULL);

    // Fail-closed non-monotone rejection.
    {
        std::vector<std::uint32_t> bad{10, 20, 15, 30};
        PartitionedEliasFanoCodec pef;
        CHECK(!pef.encode(bad));
        PlainEliasFano plain;
        CHECK(!plain.encode(bad));
    }

    // Edge cases: empty, singleton, all-equal, contiguous run, UINT32_MAX boundary.
    {
        PartitionedEliasFanoCodec pef;
        CHECK(pef.encode(std::vector<std::uint32_t>{}));
        CHECK(pef.size() == 0U);
        CHECK(!pef.next_geq(0U).found);

        std::vector<std::uint32_t> one{std::numeric_limits<std::uint32_t>::max()};
        CHECK(pef.encode(one));
        CHECK(pef.access(0U) == one[0]);
        CHECK(pef.next_geq(one[0]).found && pef.next_geq(one[0]).index == 0U);
        CHECK(pef.next_geq(0U).found && pef.next_geq(0U).value == one[0]);

        std::vector<std::uint32_t> eq(200, 1234567U);
        CHECK(pef.encode(eq));
        for (std::size_t i = 0; i < eq.size(); ++i) CHECK(pef.access(i) == 1234567U);
        CHECK(pef.next_geq(1234567U).index == 0U);
        CHECK(!pef.next_geq(1234568U).found);

        std::vector<std::uint32_t> run(512);
        for (std::size_t i = 0; i < run.size(); ++i) run[i] = 1000000U + static_cast<std::uint32_t>(i);
        CHECK(pef.encode(run));
        for (std::size_t i = 0; i < run.size(); ++i) CHECK(pef.access(i) == run[i]);
        CHECK(pef.next_geq(1000250U).index == 250U);

        std::vector<std::uint32_t> extremes{0U, 0U, 1U, 1000U, 0x7FFFFFFFU, 0xFFFFFFFEU, 0xFFFFFFFFU};
        CHECK(pef.encode(extremes));
        for (std::size_t i = 0; i < extremes.size(); ++i) CHECK(pef.access(i) == extremes[i]);
        CHECK(pef.next_geq(0x80000000U).value == 0xFFFFFFFEU);
    }

    // Clustered 8M-token posting list (DSA token positions / sorted block IDs).
    std::vector<std::uint32_t> clustered;
    clustered.reserve(16384U);
    std::uint32_t cur = 0;
    for (int burst = 0; burst < 64; ++burst) {
        cur += 40000U + static_cast<std::uint32_t>(rng.uniform(80000U));
        if (cur > 8000000U) cur = 8000000U - 2000U;
        const int kind = burst % 3;
        if (kind == 0) {
            // Contiguous run of 256 tokens.
            for (int j = 0; j < 256; ++j) clustered.push_back(cur++);
        } else if (kind == 1) {
            // Dense bitmap cluster (~50% density).
            for (int j = 0; j < 256; ++j) {
                cur += 1U + static_cast<std::uint32_t>(rng.uniform(2U));
                clustered.push_back(cur);
            }
        } else {
            // Semi-dense EF cluster.
            for (int j = 0; j < 256; ++j) {
                cur += 1U + static_cast<std::uint32_t>(rng.uniform(4U));
                clustered.push_back(cur);
            }
        }
    }
    CHECK(clustered.size() == 16384U);
    CHECK(clustered.back() < 8388608U);  // fits inside 8M-token context!

    PartitionedEliasFanoCodec pef;
    PlainEliasFano plain_ef;
    CHECK(pef.encode(clustered));
    CHECK(plain_ef.encode(clustered));

    // 100% exact roundtrip via access(i).
    for (std::size_t i = 0; i < clustered.size(); ++i) {
        CHECK(pef.access(i) == clustered[i]);
        CHECK(plain_ef.access(i) == clustered[i]);
    }
    // 20,000 exact next_geq checks.
    for (std::size_t q = 0; q < 20000U; ++q) {
        std::uint32_t target = 0;
        if (q % 5U == 0U) target = clustered[rng.uniform(clustered.size())];
        else if (q % 5U == 1U) target = clustered.front() > 0 ? clustered.front() - 1U : 0U;
        else if (q % 5U == 2U) target = clustered.back() + 100U;
        else target = static_cast<std::uint32_t>(rng.uniform(clustered.back() + 500U));
        const auto it = std::lower_bound(clustered.begin(), clustered.end(), target);
        const auto got = pef.next_geq(target);
        if (it == clustered.end()) {
            CHECK(!got.found);
        } else {
            CHECK(got.found);
            CHECK(got.index == static_cast<std::size_t>(it - clustered.begin()));
            CHECK(got.value == *it);
        }
    }

    const auto& st = pef.stats();
    CHECK(st.bits_per_int < 3.5);
    CHECK(st.bits_per_int < plain_ef.bits_per_int());
    std::printf(
        "[P1b] PartitionedEliasFanoCodec: PASS (N=%zu, U=%u, %.3f b/i [pay=%.3f, dir=%.3f] vs PlainEF %.3f b/i = %.2fx, chunks=%zu [run=%zu, bm=%zu, ef=%zu])\n",
        st.num_values, clustered.back(), st.bits_per_int,
        static_cast<double>(st.payload_bits) / static_cast<double>(st.num_values),
        static_cast<double>(st.directory_bits) / static_cast<double>(st.num_values),
        plain_ef.bits_per_int(), plain_ef.bits_per_int() / st.bits_per_int,
        st.num_chunks, st.num_runs, st.num_bitmaps, st.num_ef);
}

// ============================================================================
// 1c. WaveletMatrix512
// ============================================================================

void test_wavelet_matrix() {
    Rng rng(0x512A7E1EULL);

    // Reject out-of-alphabet symbol 512 fail-closed.
    {
        std::vector<std::uint16_t> bad{0, 12, 512, 3};
        WaveletMatrix512 wm;
        CHECK(!wm.build(bad));
    }

    // Build realistic skewed 20,000-step MoE expert routing trace covering all 0..511.
    constexpr std::size_t N = 20000;
    std::vector<std::uint16_t> trace(N);
    for (std::size_t i = 0; i < 512U; ++i) {
        trace[i] = static_cast<std::uint16_t>(i);  // ensure every expert 0..511 appears
    }
    for (std::size_t i = 512U; i < N; ++i) {
        // Skewed mix: 35% in top-32 experts, 25% in 32..95, 40% uniform across 0..511.
        const std::uint64_t p = rng.uniform(100U);
        if (p < 35U) trace[i] = static_cast<std::uint16_t>(rng.uniform(32U));
        else if (p < 60U) trace[i] = static_cast<std::uint16_t>(32U + rng.uniform(64U));
        else trace[i] = static_cast<std::uint16_t>(rng.uniform(512U));
    }

    WaveletMatrix512 wm;
    CHECK(wm.build(trace));
    CHECK(wm.size() == N);

    // Exact access parity on ALL 20,000 positions.
    for (std::size_t i = 0; i < N; ++i) {
        CHECK(wm.access(i) == trace[i]);
    }

    // Precompute exact occurrence positions per symbol for fast verification.
    std::array<std::vector<std::size_t>, 512> occ;
    for (std::size_t i = 0; i < N; ++i) occ[trace[i]].push_back(i);

    // 5,000 rank queries (incl. i=0, i=N, c=0, c=511).
    for (std::size_t q = 0; q < 5000U; ++q) {
        const std::uint16_t c = (q == 0U) ? 0U : (q == 1U ? 511U : static_cast<std::uint16_t>(rng.uniform(512U)));
        const std::size_t pos = (q == 2U) ? 0U : (q == 3U ? N : static_cast<std::size_t>(rng.uniform(N + 1U)));
        const std::size_t exp = static_cast<std::size_t>(
            std::lower_bound(occ[c].begin(), occ[c].end(), pos) - occ[c].begin());
        CHECK(wm.rank(c, pos) == exp);
    }

    // 5,000 select queries (incl. k=0, k=freq-1, out-of-range k=freq).
    for (std::size_t q = 0; q < 5000U; ++q) {
        const std::uint16_t c = static_cast<std::uint16_t>(rng.uniform(512U));
        const std::size_t freq = occ[c].size();
        std::size_t k = 0;
        if (q % 5U == 0U) k = 0U;
        else if (q % 5U == 1U) k = freq - 1U;
        else if (q % 5U == 2U) k = freq;  // out of range
        else k = static_cast<std::size_t>(rng.uniform(freq + 2U));
        const std::size_t got = wm.select(c, k);
        if (k >= freq) {
            CHECK(got == WaveletMatrix512::kNotFound);
        } else {
            CHECK(got == occ[c][k]);
        }
    }

    // 2,000 range_count queries vs naive scan.
    for (std::size_t q = 0; q < 2000U; ++q) {
        std::size_t lo = static_cast<std::size_t>(rng.uniform(N));
        std::size_t hi = lo + 1U + static_cast<std::size_t>(rng.uniform(std::min<std::size_t>(2000U, N - lo)));
        std::uint16_t clo = static_cast<std::uint16_t>(rng.uniform(512U));
        std::uint16_t chi = static_cast<std::uint16_t>(clo + rng.uniform(512U - clo));
        std::size_t exp = 0;
        for (std::size_t i = lo; i < hi; ++i) {
            if (trace[i] >= clo && trace[i] <= chi) ++exp;
        }
        CHECK(wm.range_count(lo, hi, clo, chi) == exp);
    }

    // 500 range_topk queries (K in {1, 8, 32}) vs naive frequency count.
    for (std::size_t q = 0; q < 500U; ++q) {
        const std::size_t lo = (q == 0U) ? 0U : static_cast<std::size_t>(rng.uniform(N));
        const std::size_t hi = (q == 0U) ? N
                                         : lo + 1U + static_cast<std::size_t>(rng.uniform(std::min<std::size_t>(4000U, N - lo)));
        const std::size_t K = (q % 3U == 0U) ? 1U : ((q % 3U == 1U) ? 8U : 32U);
        std::array<std::size_t, 512> cnt{};
        for (std::size_t i = lo; i < hi; ++i) ++cnt[trace[i]];
        std::vector<std::pair<std::uint16_t, std::size_t>> exp;
        exp.reserve(512);
        for (std::uint16_t s = 0; s < 512U; ++s) {
            if (cnt[s] > 0U) exp.emplace_back(s, cnt[s]);
        }
        std::sort(exp.begin(), exp.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        if (exp.size() > K) exp.resize(K);
        const auto got = wm.range_topk(lo, hi, K);
        CHECK(got == exp);
    }

    const std::size_t raw_b = wm.raw_bitplane_bytes();
    const std::size_t tot_b = wm.memory_bytes();
    CHECK(tot_b < 32U * 1024U);  // fits inside 32 KiB L1d!
    std::printf(
        "[P1c] WaveletMatrix512: PASS (N=%zu, sigma=512, h=9, raw=%zu B, total=%zu B [%.2f KiB < 32 KiB L1d], 0 mismatches)\n",
        N, raw_b, tot_b, static_cast<double>(tot_b) / 1024.0);
}

// ============================================================================
// 2. SurfRangeFilter (Base / Hash8 / Real8)
// ============================================================================

void test_surf() {
    Rng rng(0x50AF8E7FULL);

    // Reject unsorted / duplicate keys fail-closed.
    {
        SurfRangeFilter f(SurfMode::Real8);
        CHECK(!f.build(std::vector<std::string>{"b", "a"}));
        CHECK(!f.build(std::vector<std::string>{"a", "a"}));
    }

    // Edge cases: empty, singleton, empty string key, nested prefixes, binary 0x00/0xFF.
    for (SurfMode m : {SurfMode::Base, SurfMode::Hash8, SurfMode::Real8}) {
        SurfRangeFilter empty_f(m);
        CHECK(empty_f.build(std::vector<std::string>{}));
        CHECK(!empty_f.lookup("x"));
        CHECK(!empty_f.range_exists("a", "z"));

        SurfRangeFilter single_f(m);
        std::vector<std::string> one{"hello"};
        CHECK(single_f.build(one));
        CHECK(single_f.lookup("hello"));
        CHECK(single_f.range_exists("a", "z"));
        CHECK(single_f.range_exists("hello", "hello"));

        std::vector<std::string> edge_keys{
            "",
            std::string(1, '\x00'),
            std::string("\x00\x01", 2),
            "a",
            "ab",
            "abc",
            "abd",
            std::string("z\xff", 2),
            std::string("\xff\xff", 2),
        };
        std::sort(edge_keys.begin(), edge_keys.end());
        SurfRangeFilter ef(m);
        CHECK(ef.build(edge_keys));
        for (const auto& k : edge_keys) {
            CHECK(ef.lookup(k));
            CHECK(ef.range_exists(k, k));
        }
        for (std::size_t i = 0; i < edge_keys.size(); ++i) {
            for (std::size_t j = i; j < edge_keys.size(); ++j) {
                CHECK(ef.range_exists(edge_keys[i], edge_keys[j]));
            }
        }
    }

    // Main SSTable-style 10,000 sorted 8-B big-endian keys.
    constexpr std::size_t N = 10000;
    std::vector<std::string> keys;
    keys.reserve(N);
    std::vector<std::uint64_t> key_ints;
    key_ints.reserve(N);
    std::uint64_t kcur = 0x10000000ULL;
    for (std::size_t i = 0; i < N; ++i) {
        kcur += 100ULL + rng.uniform(400ULL);
        key_ints.push_back(kcur);
        keys.push_back(make_be8_key(kcur));
    }

    SurfRangeFilter f_base(SurfMode::Base);
    SurfRangeFilter f_hash8(SurfMode::Hash8);
    SurfRangeFilter f_real8(SurfMode::Real8);
    CHECK(f_base.build(keys));
    CHECK(f_hash8.build(keys));
    CHECK(f_real8.build(keys));

    // FN == 0 on 100% of inserted keys.
    for (const auto& k : keys) {
        CHECK(f_base.lookup(k));
        CHECK(f_hash8.lookup(k));
        CHECK(f_real8.lookup(k));
    }

    // Negative point queries (strictly inside gaps).
    constexpr std::size_t Q_NEG = 5000;
    std::size_t fp_pt_base = 0, fp_pt_hash8 = 0, fp_pt_real8 = 0;
    for (std::size_t q = 0; q < Q_NEG; ++q) {
        const std::size_t i = static_cast<std::size_t>(rng.uniform(N - 1U));
        const std::uint64_t gap = key_ints[i + 1U] - key_ints[i];
        if (gap <= 1ULL) continue;
        const std::uint64_t qv = key_ints[i] + 1ULL + rng.uniform(gap - 1ULL);
        const std::string qk = make_be8_key(qv);
        if (f_base.lookup(qk)) ++fp_pt_base;
        if (f_hash8.lookup(qk)) ++fp_pt_hash8;
        if (f_real8.lookup(qk)) ++fp_pt_real8;
    }

    // Positive non-empty ranges (FN == 0).
    for (std::size_t q = 0; q < 2000U; ++q) {
        const std::size_t i = static_cast<std::size_t>(rng.uniform(N));
        const std::size_t span = static_cast<std::size_t>(rng.uniform(std::min<std::size_t>(20U, N - i)));
        const std::uint64_t lo = key_ints[i] - (key_ints[i] > 5U ? rng.uniform(5U) : 0U);
        const std::uint64_t hi = key_ints[i + span] + rng.uniform(5U);
        const std::string slo = make_be8_key(lo);
        const std::string shi = make_be8_key(hi);
        CHECK(f_base.range_exists(slo, shi));
        CHECK(f_hash8.range_exists(slo, shi));
        CHECK(f_real8.range_exists(slo, shi));
    }

    // Negative tight-gap ranges (strictly between consecutive keys).
    std::size_t neg_ranges = 0;
    std::size_t fp_rg_base = 0, fp_rg_hash8 = 0, fp_rg_real8 = 0;
    for (std::size_t q = 0; q < 5000U; ++q) {
        const std::size_t i = static_cast<std::size_t>(rng.uniform(N - 1U));
        const std::uint64_t gap = key_ints[i + 1U] - key_ints[i];
        if (gap <= 3ULL) continue;
        const std::uint64_t a = key_ints[i] + 1ULL + rng.uniform(gap - 2ULL);
        const std::uint64_t b = a + 1ULL + rng.uniform(key_ints[i + 1U] - 1ULL - a);
        const std::string slo = make_be8_key(a);
        const std::string shi = make_be8_key(b);
        ++neg_ranges;
        if (f_base.range_exists(slo, shi)) ++fp_rg_base;
        if (f_hash8.range_exists(slo, shi)) ++fp_rg_hash8;
        if (f_real8.range_exists(slo, shi)) ++fp_rg_real8;
    }

    const double base_pt_fpr = static_cast<double>(fp_pt_base) / static_cast<double>(Q_NEG);
    const double hash8_pt_fpr = static_cast<double>(fp_pt_hash8) / static_cast<double>(Q_NEG);
    const double real8_pt_fpr = static_cast<double>(fp_pt_real8) / static_cast<double>(Q_NEG);
    const double base_rg_fpr = static_cast<double>(fp_rg_base) / static_cast<double>(neg_ranges);
    const double hash8_rg_fpr = static_cast<double>(fp_rg_hash8) / static_cast<double>(neg_ranges);
    const double real8_rg_fpr = static_cast<double>(fp_rg_real8) / static_cast<double>(neg_ranges);
    CHECK(fp_rg_base > 0U);
    CHECK(hash8_rg_fpr >= real8_rg_fpr);
    CHECK(hash8_pt_fpr < base_pt_fpr * 0.05);   // >= 20x point FPR reduction (expect ~200x+)
    CHECK(real8_rg_fpr < base_rg_fpr * 0.05);   // >= 20x range FPR reduction (expect ~100x+)

    // 64-B shared-prefix control: Base = 100% FPR, Real8 = 0% FPR!
    const std::string prefix64(64, 'P');
    std::vector<std::string> pfx_keys;
    pfx_keys.reserve(1000);
    for (std::size_t i = 0; i < 1000; ++i) {
        std::string k = prefix64;
        k.push_back(static_cast<char>('A' + (i / 40)));  // unique at byte 64..65
        k.push_back(static_cast<char>('0' + (i % 40)));
        k.push_back('Z');
        k.push_back('9');
        pfx_keys.push_back(std::move(k));
    }
    std::sort(pfx_keys.begin(), pfx_keys.end());
    SurfRangeFilter p_base(SurfMode::Base);
    SurfRangeFilter p_real8(SurfMode::Real8);
    CHECK(p_base.build(pfx_keys));
    CHECK(p_real8.build(pfx_keys));
    std::size_t p_fp_base = 0, p_fp_real8 = 0;
    for (const auto& k : pfx_keys) {
        CHECK(p_base.lookup(k));
        CHECK(p_real8.lookup(k));
        std::string miss = k;
        miss[66] = 'A';  // diverges right after truncated byte 65!
        if (p_base.lookup(miss)) ++p_fp_base;
        if (p_real8.lookup(miss)) ++p_fp_real8;
    }
    CHECK(p_fp_base == pfx_keys.size());  // Base hits 100% FPR on 64-B shared prefix!
    CHECK(p_fp_real8 == 0U);              // Real8 hits 0% FPR!

    std::printf(
        "[P2] SurfRangeFilter: PASS (FN=0; Base %.2f bpk [pt=%.4f, rg=%.4f] | Hash8 %.2f bpk [pt=%.4f, %.1fx cut, rg=%.4f] | Real8 %.2f bpk [pt=%.4f, rg=%.5f, fp_rg=%zu/%zu] | 64B-prefix FPR Base=%.1f%% vs Real8=%.1f%%)\n",
        f_base.bits_per_key(), base_pt_fpr, base_rg_fpr,
        f_hash8.bits_per_key(), hash8_pt_fpr,
        hash8_pt_fpr > 0.0 ? base_pt_fpr / hash8_pt_fpr : 9999.0,
        hash8_rg_fpr,
        f_real8.bits_per_key(), real8_pt_fpr, real8_rg_fpr,
        fp_rg_real8, neg_ranges,
        100.0 * static_cast<double>(p_fp_base) / static_cast<double>(pfx_keys.size()),
        100.0 * static_cast<double>(p_fp_real8) / static_cast<double>(pfx_keys.size()));
}

// ============================================================================
// 3. FasterHybridLogCpr
// ============================================================================

void run_faster_workload(
    const char* name, std::uint64_t n_keys, std::uint64_t mut_slots, std::uint64_t ro_slots,
    double zipf_alpha, std::uint64_t n_ops, std::uint64_t seed) {
    Rng rng(seed);
    FasterHybridLogCpr db(mut_slots, ro_slots, 65536U);
    db.reserve_log_capacity(static_cast<std::size_t>(n_ops + 256U));

    // Precompute Zipf CDF table for skewed access.
    std::vector<double> cdf(static_cast<std::size_t>(n_keys), 0.0);
    double sum = 0.0;
    for (std::uint64_t i = 0; i < n_keys; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1U), zipf_alpha);
        cdf[static_cast<std::size_t>(i)] = sum;
    }
    for (double& x : cdf) x /= sum;

    std::unordered_map<std::uint64_t, std::uint64_t> ref_live;
    std::unordered_map<std::uint64_t, std::uint64_t> ref_at_cp;
    FasterHybridLogCpr::CheckpointSnapshot snap;

    for (std::uint64_t op = 0; op < n_ops; ++op) {
        const double u = static_cast<double>(rng.next_u64() & ((1ULL << 53U) - 1ULL)) /
                         static_cast<double>(1ULL << 53U);
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        const std::uint64_t key = static_cast<std::uint64_t>(it - cdf.begin()) + 1U;
        const std::uint64_t val = (op + 1U) * 17ULL ^ splitmix64_step(key);
        db.upsert(key, val);
        ref_live[key] = val;

        // Interleave CPR checkpoint FSM step-by-step across the midpoint!
        if (op == n_ops / 2U) {
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::REST);
            CHECK(db.begin_checkpoint());
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::PREPARE);
        } else if (op == n_ops / 2U + 1U) {
            // PREPARE -> IN_PROGRESS: freezes read_only_addr = tail_addr.
            CHECK(db.step_checkpoint_fsm(snap));
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::IN_PROGRESS);
            ref_at_cp = ref_live;  // exact state right as read_only_addr freezes
        } else if (op == n_ops / 2U + 50U) {
            CHECK(db.step_checkpoint_fsm(snap));
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::WAIT_FLUSH);
        } else if (op == n_ops / 2U + 100U) {
            CHECK(db.step_checkpoint_fsm(snap));
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::COMPLETE);
        } else if (op == n_ops / 2U + 150U) {
            CHECK(db.step_checkpoint_fsm(snap));
            CHECK(db.phase() == FasterHybridLogCpr::CprPhase::REST);
        }
    }

    const auto& st = db.stats();
    CHECK(st.checkpoints_completed == 1U);
    CHECK(st.corrupt_records_observed == 0U);
    CHECK(st.in_place_ratio_updates() > 0.80);
    CHECK(st.wa_reduction_vs_append_only() >= 2.5);

    // Verify exact live state matches oracle with 0 corrupt reads.
    for (const auto& [k, exp_v] : ref_live) {
        std::uint64_t got_v = 0;
        bool corrupt = false;
        CHECK(db.read_checked(k, got_v, corrupt));
        CHECK(!corrupt);
        CHECK(got_v == exp_v);
    }

    // Verify frozen checkpoint snapshot matches ref_at_cp with 0 corrupt records.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cp_state;
    std::uint64_t cp_corrupt = 0;
    CHECK(FasterHybridLogCpr::snapshot_to_map(snap, cp_state, cp_corrupt));
    CHECK(cp_corrupt == 0U);
    CHECK(cp_state.size() == ref_at_cp.size());
    for (const auto& [k, v] : cp_state) {
        const auto rit = ref_at_cp.find(k);
        CHECK(rit != ref_at_cp.end() && rit->second == v);
    }

    // Verify exact crash-recovery replay (snapshot + WAL tail == ref_live).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rec_state;
    std::uint64_t rec_corrupt = 0;
    CHECK(FasterHybridLogCpr::recover_from_checkpoint(snap, db.wal(), rec_state, rec_corrupt));
    CHECK(rec_corrupt == 0U);
    CHECK(rec_state.size() == ref_live.size());
    for (const auto& [k, v] : rec_state) {
        const auto rit = ref_live.find(k);
        CHECK(rit != ref_live.end() && rit->second == v);
    }

    std::printf(
        "[P3] FasterHybridLogCpr (%s): PASS (in-place=%.2f%% [all=%.2f%%], WA_cut=%.2fx, inserts=%llu, ip=%llu, cow=%llu, corrupt=0)\n",
        name,
        100.0 * st.in_place_ratio_updates(),
        100.0 * st.in_place_ratio_all(),
        st.wa_reduction_vs_append_only(),
        static_cast<unsigned long long>(st.inserts),
        static_cast<unsigned long long>(st.in_place_updates),
        static_cast<unsigned long long>(st.cow_updates));
}

void test_faster() {
    run_faster_workload("zipf_1.1", 4000, 4096, 1024, 1.1, 40000, 0xFA57E12ULL);
    run_faster_workload("skew_18w", 9500, 12000, 2000, 0.95, 40000, 0x18AB510ULL);

    // Concurrent multi-threaded reader + writer + interleaved CPR checkpoints: 0 torn/corrupt reads!
    FasterHybridLogCpr db(4096, 1024, 16384U);
    constexpr std::uint64_t kOps = 12000;
    constexpr std::uint64_t kHotKeys = 512;
    db.reserve_log_capacity(static_cast<std::size_t>(kOps + kHotKeys + 256U));
    for (std::uint64_t k = 1; k <= kHotKeys; ++k) {
        db.upsert(k, k * 100ULL);
    }

    std::atomic<bool> done{false};
    std::atomic<std::uint64_t> total_reads{0};
    std::atomic<std::uint64_t> total_corrupt{0};

    auto reader_fn = [&](std::uint64_t seed) {
        Rng r(seed);
        std::uint64_t reads = 0;
        std::uint64_t bad = 0;
        while (!done.load(std::memory_order_acquire)) {
            const std::uint64_t k = 1U + r.uniform(kHotKeys);
            std::uint64_t v = 0;
            bool corrupt = false;
            const bool ok = db.read_checked(k, v, corrupt);
            if (!ok || corrupt) ++bad;
            ++reads;
        }
        total_reads.fetch_add(reads, std::memory_order_relaxed);
        total_corrupt.fetch_add(bad, std::memory_order_relaxed);
    };

    std::thread t1(reader_fn, 0xA11CEULL);
    std::thread t2(reader_fn, 0xB0B00ULL);

    Rng wr(0xC0FFEEULL);
    FasterHybridLogCpr::CheckpointSnapshot snap;
    for (std::uint64_t i = 0; i < kOps; ++i) {
        const std::uint64_t k = 1U + wr.uniform(kHotKeys);
        db.upsert(k, k * 100ULL + i + 1ULL);
        if (i == 3000U || i == 6000U || i == 9000U) {
            snap = db.run_checkpoint();
        }
    }
    done.store(true, std::memory_order_release);
    t1.join();
    t2.join();

    CHECK(total_corrupt.load() == 0U);
    CHECK(total_reads.load() > 0U);
    std::printf(
        "[P3] FasterHybridLogCpr (MT seqlock+CPR): PASS (reads=%llu, torn_or_corrupt=0, checkpoints=%llu)\n",
        static_cast<unsigned long long>(total_reads.load()),
        static_cast<unsigned long long>(db.stats().checkpoints_completed));
}

// ============================================================================
// 4. FsstRandomAccessCodec
// ============================================================================

void test_fsst() {
    Rng rng(0xF557C0DEULL);

    // Build realistic 10,000 structured KV/JSON/code-identifier corpus.
    static constexpr const char* kPrefixes[] = {
        "{\"tool\":\"nefon.kv_cache.read_block\",\"layer\":",
        "{\"tool\":\"nefon.moe_router.dispatch_expert\",\"layer\":",
        "{\"tool\":\"nefon.dsa_index.lookup_prefix\",\"layer\":",
        "{\"tool\":\"rem1.weight_bank.commit_delta\",\"layer\":",
    };
    static constexpr const char* kSuffixes[] = {
        ",\"status\":\"ok\",\"cache_tier\":\"ccd0_l3_hot\",\"dtype\":\"fp16_ruiz\"}",
        ",\"status\":\"hit\",\"cache_tier\":\"xtx_vram_p0\",\"dtype\":\"q8_alprd\"}",
        ",\"status\":\"miss\",\"cache_tier\":\"pro7_oculink\",\"dtype\":\"bf16_raw\"}",
        ",\"status\":\"evict\",\"cache_tier\":\"nvme_wisckey\",\"dtype\":\"exl3_2bpw\"}",
    };
    std::vector<std::string> corpus;
    corpus.reserve(10000U);
    std::size_t raw_bytes = 0;
    for (std::size_t i = 0; i < 10000U; ++i) {
        std::string s = kPrefixes[i % 4U];
        s += std::to_string(i % 28U);
        s += ",\"expert_id\":";
        s += std::to_string(rng.uniform(512U));
        s += ",\"block_off\":";
        s += std::to_string(rng.uniform(1000000U));
        s += kSuffixes[(i / 4U) % 4U];
        raw_bytes += s.size();
        corpus.push_back(std::move(s));
    }

    FsstRandomAccessCodec codec;
    codec.train(corpus, 16384U, 5U);
    CHECK(codec.num_symbols() > 0U && codec.num_symbols() <= FsstRandomAccessCodec::kMaxSymbols);

    std::vector<std::vector<std::uint8_t>> encoded(corpus.size());
    std::size_t payload_bytes = 0;
    std::string tmp;
    for (std::size_t i = 0; i < corpus.size(); ++i) {
        codec.encode(corpus[i], encoded[i]);
        payload_bytes += encoded[i].size();
        CHECK(codec.decode(encoded[i], tmp));
        CHECK(tmp == corpus[i]);
    }

    const std::size_t net_bytes = payload_bytes + codec.table_bytes();
    const double net_ratio = static_cast<double>(net_bytes) / static_cast<double>(raw_bytes);
    CHECK(net_ratio < 0.45);

    // Random-access O(1) decode throughput check (zero-alloc decode_into).
    char buf[4096];
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t dec_bytes = 0;
    for (std::size_t round = 0; round < 5U; ++round) {
        for (std::size_t i = 0; i < encoded.size(); ++i) {
            const std::size_t idx = (i * 7919U + round * 131U) % encoded.size();
            std::size_t out_len = 0;
            CHECK(codec.decode_into(encoded[idx].data(), encoded[idx].size(), buf, sizeof(buf), out_len));
            dec_bytes += out_len;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double mbps = (static_cast<double>(dec_bytes) / (1024.0 * 1024.0)) / std::max(sec, 1e-9);

    // Edge cases: empty, single byte, all 0xFF, embedded 0x00, random binary, long 4 KB strings.
    std::vector<std::string> edges;
    edges.emplace_back("");
    edges.emplace_back(1, '\x00');
    edges.emplace_back(1, '\xff');
    edges.emplace_back(255, '\xff');
    edges.emplace_back("\x00\xff\x01\xfe\x00\xff", 6);
    edges.emplace_back(4096, 'A');
    for (int i = 0; i < 500; ++i) {
        const std::size_t len = static_cast<std::size_t>(rng.uniform(128U));
        std::string r(len, '\0');
        for (std::size_t j = 0; j < len; ++j) r[j] = static_cast<char>(rng.next_u32() & 0xFFU);
        edges.push_back(std::move(r));
    }
    std::vector<std::uint8_t> enc;
    for (const auto& s : edges) {
        codec.encode(s, enc);
        CHECK(codec.decode(enc, tmp));
        CHECK(tmp == s);
    }

    // Fail-closed malformed compressed streams.
    {
        std::uint8_t trailing_esc[1] = {0xFFU};
        CHECK(!codec.decode(trailing_esc, 1, tmp));
        if (codec.num_symbols() < 255U) {
            std::uint8_t bad_code[1] = {static_cast<std::uint8_t>(codec.num_symbols())};
            CHECK(!codec.decode(bad_code, 1, tmp));
        }
    }

    std::printf(
        "[P4] FsstRandomAccessCodec: PASS (syms=%zu, tbl=%zu B, raw=%zu B, net=%zu B [%.4fx < 0.45x], RA_dec=%.1f MiB/s, 10,506 exact roundtrips)\n",
        codec.num_symbols(), codec.table_bytes(), raw_bytes, net_bytes, net_ratio, mbps);
}

// ============================================================================
// 5. BitWeavingSwarScanner (BitWeaving/H + BitWeaving/V)
// ============================================================================

inline bool get_bit(const std::vector<std::uint64_t>& bits, std::size_t i) {
    return ((bits[i >> 6U] >> (i & 63U)) & 1ULL) != 0ULL;
}

template <unsigned K>
void test_bitweaving_k(Rng& rng) {
    constexpr std::uint32_t kMax = (1U << K) - 1U;

    // 1. Exhaustive inter-slot carry torture test: pack adjacent 0 and kMax values!
    {
        std::vector<std::uint32_t> torture(128);
        for (std::size_t i = 0; i < torture.size(); ++i) {
            torture[i] = (i & 1U) ? kMax : 0U;
        }
        BitWeavingSwarScanner<K> sc;
        sc.pack(torture);
        for (std::uint32_t c : {0U, 1U, kMax / 2U, kMax - 1U, kMax}) {
            for (BitWeavingOp op : {BitWeavingOp::LT, BitWeavingOp::LE, BitWeavingOp::GT,
                                    BitWeavingOp::GE, BitWeavingOp::EQ, BitWeavingOp::NE}) {
                const auto bh = sc.horiz.scan(op, c);
                const auto bv = sc.vert.scan(op, c);
                for (std::size_t i = 0; i < torture.size(); ++i) {
                    const std::uint32_t v = torture[i];
                    bool exp = false;
                    switch (op) {
                        case BitWeavingOp::LT: exp = v < c; break;
                        case BitWeavingOp::LE: exp = v <= c; break;
                        case BitWeavingOp::GT: exp = v > c; break;
                        case BitWeavingOp::GE: exp = v >= c; break;
                        case BitWeavingOp::EQ: exp = v == c; break;
                        case BitWeavingOp::NE: exp = v != c; break;
                    }
                    CHECK(get_bit(bh, i) == exp);
                    CHECK(get_bit(bv, i) == exp);
                }
            }
        }
    }

    // 2. Non-aligned tail lengths.
    for (std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{13},
                          std::size_t{63}, std::size_t{65}, std::size_t{127}}) {
        std::vector<std::uint32_t> vals(n);
        for (std::size_t i = 0; i < n; ++i) vals[i] = rng.next_u32() & kMax;
        vals[0] = 0U;
        vals[n - 1U] = kMax;
        BitWeavingSwarScanner<K> sc;
        sc.pack(vals);
        const std::uint32_t lo = kMax / 4U;
        const std::uint32_t hi = (3U * kMax) / 4U;
        const auto bh = sc.horiz.scan_range_closed(lo, hi);
        const auto bv = sc.vert.scan_range_closed(lo, hi);
        for (std::size_t i = 0; i < n; ++i) {
            const bool exp = vals[i] >= lo && vals[i] <= hi;
            CHECK(get_bit(bh, i) == exp);
            CHECK(get_bit(bv, i) == exp);
        }
    }

    // 3. Full 65,536-value parity & MSB early-prune measurement.
    constexpr std::size_t N = 65536;
    std::vector<std::uint32_t> vals(N);
    for (std::size_t i = 0; i < N; ++i) {
        vals[i] = rng.next_u32() & kMax;
    }
    vals[0] = 0U;
    vals[1] = kMax;
    vals[N - 2U] = 0U;
    vals[N - 1U] = kMax;

    BitWeavingSwarScanner<K> sc;
    sc.pack(vals);

    const std::uint32_t c_sel = std::max<std::uint32_t>(1U, kMax / 200U);  // ~0.5% selectivity
    const std::uint32_t c_mid = kMax / 2U;

    for (std::uint32_t c : {0U, c_sel, c_mid, kMax}) {
        for (BitWeavingOp op : {BitWeavingOp::LT, BitWeavingOp::LE, BitWeavingOp::GT,
                                BitWeavingOp::GE, BitWeavingOp::EQ, BitWeavingOp::NE}) {
            const auto bh = sc.horiz.scan(op, c);
            const auto bv = sc.vert.scan(op, c);
            for (std::size_t i = 0; i < N; ++i) {
                const std::uint32_t v = vals[i];
                bool exp = false;
                switch (op) {
                    case BitWeavingOp::LT: exp = v < c; break;
                    case BitWeavingOp::LE: exp = v <= c; break;
                    case BitWeavingOp::GT: exp = v > c; break;
                    case BitWeavingOp::GE: exp = v >= c; break;
                    case BitWeavingOp::EQ: exp = v == c; break;
                    case BitWeavingOp::NE: exp = v != c; break;
                }
                CHECK(get_bit(bh, i) == exp);
                CHECK(get_bit(bv, i) == exp);
            }
        }
    }

    // Selective range scan measuring exact BitWeaving/V MSB early-prune percentage.
    typename BitWeavingV<K>::ScanStats vst;
    const std::uint32_t rlo = kMax / 8U;
    const std::uint32_t rhi = rlo + std::max<std::uint32_t>(0U, kMax / 128U);
    const auto rh = sc.horiz.scan_range_closed(rlo, rhi);
    const auto rv = sc.vert.scan_range_closed(rlo, rhi, &vst);
    for (std::size_t i = 0; i < N; ++i) {
        const bool exp = vals[i] >= rlo && vals[i] <= rhi;
        CHECK(get_bit(rh, i) == exp);
        CHECK(get_bit(rv, i) == exp);
    }

    typename BitWeavingV<K>::ScanStats eq_st;
    const auto ev = sc.vert.scan(BitWeavingOp::EQ, c_mid, &eq_st);
    for (std::size_t i = 0; i < N; ++i) {
        CHECK(get_bit(ev, i) == (vals[i] == c_mid));
    }

    if constexpr (K == 12U) {
        CHECK(vst.pruned_fraction() > 0.30);  // > 30% bit-planes skipped on selective range!
    }

    std::printf(
        "[P5] BitWeaving<K=%2u>: PASS (N=%zu, H_slots/w=%zu, H_words=%zu, V_range_pruned=%.2f%% [%zu/%zu blk], V_eq_pruned=%.2f%%, 0 mismatches)\n",
        K, N, BitWeavingH<K>::kSlotsPerWord, sc.horiz.num_words(),
        100.0 * vst.pruned_fraction(), vst.early_exit_blocks, vst.total_blocks,
        100.0 * eq_st.pruned_fraction());
}

void test_bitweaving() {
    Rng rng(0xB177EA7EULL);
    test_bitweaving_k<4>(rng);
    test_bitweaving_k<8>(rng);
    test_bitweaving_k<12>(rng);

    // Adversarial shared-MSB control (k=12, top 10 MSBs identical): 0% early-prune, still 100% exact.
    constexpr std::size_t N = 4096;
    std::vector<std::uint32_t> shared(N);
    for (std::size_t i = 0; i < N; ++i) {
        shared[i] = 0xAA0U | static_cast<std::uint32_t>(i & 3U);
    }
    BitWeavingV<12> bv;
    bv.pack(shared);
    BitWeavingV<12>::ScanStats st;
    const auto res = bv.scan_range_closed(0xAA1U, 0xAA2U, &st);
    for (std::size_t i = 0; i < N; ++i) {
        const bool exp = shared[i] >= 0xAA1U && shared[i] <= 0xAA2U;
        CHECK(get_bit(res, i) == exp);
    }
    CHECK(st.early_exit_blocks == 0U);
    std::printf("[P5] BitWeaving<K=12> SHARED_MSB ctrl: PASS (pruned=%.2f%%, 0 mismatches)\n",
                100.0 * st.pruned_fraction());
}

}  // namespace

int main() {
    std::printf("=== Wave-154-D (CONTRACT_53) CPU Verification Suite ===\n");
    test_eytzinger_bfs();
    test_pef();
    test_wavelet_matrix();
    test_surf();
    test_faster();
    test_fsst();
    test_bitweaving();
    std::printf("=== ALL PASS (%llu checks) ===\n", static_cast<unsigned long long>(g_checks));
    return 0;
}
