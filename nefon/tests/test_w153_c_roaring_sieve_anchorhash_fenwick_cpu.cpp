// Wave-153-C ([Helium #36]) CPU-only verification & benchmark suite.
// Covers:
//   1. N113-H250B TruncatedC2HybridRoaring (3 containers + 2-bit FSM-LUT + flat cap)
//   2. N113-H246B SieveGhostCache (O(1) SIEVE + 0.1C Small + 1.0C Ghost ring)
//   3. N114-H274A AnchorHashRouter (<= 4 KiB L1D consistent shard router)
//   4. N114-H274C SeqlockFenwickTree (112 KiB uint64 BIT + SWMR Seqlock)
//   5. settings_registry.hpp opt-in default="0" flag checks
//
// Strictly 0% GPU, pure ISO C++20 (-Wall -Wextra -Werror -Wpedantic -UNDEBUG).

#include "nemochonk_w153_c_roaring_sieve_anchorhash_fenwick.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <list>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace w = hf::nemochonk::w153c;

namespace {

int g_checks = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [check #%d]: %s\n", g_checks, msg);
        std::abort();
    }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// Reference baselines for SieveGhostCache trace comparisons (test-only)
// ============================================================================

struct FifoBaseline {
    std::size_t cap;
    std::deque<uint64_t> q;
    std::unordered_set<uint64_t> s;
    uint64_t hits = 0;
    uint64_t misses = 0;

    explicit FifoBaseline(std::size_t c) : cap(c) {}
    bool access(uint64_t k) {
        if (s.find(k) != s.end()) {
            ++hits;
            return true;
        }
        ++misses;
        if (s.size() >= cap) {
            const uint64_t old = q.front();
            q.pop_front();
            s.erase(old);
        }
        q.push_back(k);
        s.insert(k);
        return false;
    }
};

struct LruBaseline {
    std::size_t cap;
    std::list<uint64_t> l;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> m;
    uint64_t hits = 0;
    uint64_t misses = 0;

    explicit LruBaseline(std::size_t c) : cap(c) {}
    bool access(uint64_t k) {
        auto it = m.find(k);
        if (it != m.end()) {
            l.splice(l.begin(), l, it->second);
            ++hits;
            return true;
        }
        ++misses;
        if (m.size() >= cap) {
            const uint64_t old = l.back();
            l.pop_back();
            m.erase(old);
        }
        l.push_front(k);
        m[k] = l.begin();
        return false;
    }
};

struct SieveBaseline {
    struct Node {
        uint64_t key = 0;
        uint32_t prev = ~0u;
        uint32_t next = ~0u;
        uint8_t visited = 0;
    };
    std::size_t cap;
    std::vector<Node> nodes;
    std::vector<uint32_t> free_st;
    std::unordered_map<uint64_t, uint32_t> idx;
    uint32_t head = ~0u, tail = ~0u, hand = ~0u;
    uint64_t hits = 0, misses = 0;

    explicit SieveBaseline(std::size_t c) : cap(c), nodes(c), free_st(c) {
        for (std::size_t i = 0; i < c; ++i) free_st[i] = static_cast<uint32_t>(c - 1u - i);
    }
    bool access(uint64_t k) {
        auto it = idx.find(k);
        if (it != idx.end()) {
            nodes[it->second].visited = 1u;
            ++hits;
            return true;
        }
        ++misses;
        if (idx.size() >= cap) {
            uint32_t o = (hand != ~0u) ? hand : tail;
            while (nodes[o].visited) {
                nodes[o].visited = 0u;
                o = (nodes[o].prev != ~0u) ? nodes[o].prev : tail;
            }
            hand = (nodes[o].prev != ~0u) ? nodes[o].prev : ~0u;
            if (nodes[o].prev != ~0u) nodes[nodes[o].prev].next = nodes[o].next;
            else head = nodes[o].next;
            if (nodes[o].next != ~0u) nodes[nodes[o].next].prev = nodes[o].prev;
            else tail = nodes[o].prev;
            idx.erase(nodes[o].key);
            free_st.push_back(o);
        }
        const uint32_t ni = free_st.back();
        free_st.pop_back();
        nodes[ni] = Node{k, ~0u, head, 0u};
        if (head != ~0u) nodes[head].prev = ni;
        else tail = ni;
        head = ni;
        idx[k] = ni;
        return false;
    }
};

// ============================================================================
// 1. TruncatedC2HybridRoaring Tests (N113-H250B)
// ============================================================================

void test_roaring_exact_and_h250b() {
    std::printf("=== [1] TruncatedC2HybridRoaring (N113-H250B) ===\n");
    constexpr uint32_t V = 147456u;
    constexpr std::size_t kFlatBytes = 18432u;

    // Edge cases: empty, max-token 147455, out-of-range, full-c2 run.
    {
        w::TruncatedC2HybridRoaring r(V);
        require(r.flat_bytes() == kFlatBytes, "flat_bytes == 18432");
        require(r.empty() && r.cardinality() == 0u, "empty initially");
        require(r.serialized_bytes() == 0u, "empty serialized == 0 B");
        uint32_t sel = 0;
        require(!r.select(0, sel), "select on empty fails");
        require(r.rank(0) == 0u, "rank on empty == 0");
        require(!r.insert(V), "out-of-range V rejected");
        require(!r.insert(V + 100u), "out-of-range V+100 rejected");

        require(r.insert(V - 1u), "insert max-tok 147455");
        require(!r.insert(V - 1u), "duplicate insert returns false");
        r.optimize();
        require(r.cardinality() == 1u, "max-tok cardinality == 1");
        require(r.serialized_bytes() == 6u, "max-tok serialized == 6 B");
        require(r.contains(V - 1u) && !r.contains(V - 2u), "max-tok contains");
        require(r.rank(V - 2u) == 0u && r.rank(V - 1u) == 1u, "max-tok rank");
        require(r.select(0, sel) && sel == V - 1u, "max-tok select");

        r.clear();
        r.insert_range(131072u, V - 1u);
        r.optimize();
        require(r.cardinality() == 16384u, "full-c2 cardinality == 16384");
        require(r.serialized_bytes() == 10u, "full-c2 run serialized == 10 B");
        w::TruncatedC2HybridRoaring::ContainerKind ck{};
        require(r.chunk_kind(2u, ck) && ck == w::TruncatedC2HybridRoaring::ContainerKind::Run,
                "full-c2 uses Run container");
    }

    // Grammar class benchmarks (H250B parity).
    auto check_class = [&](const char* name, const w::TruncatedC2HybridRoaring& r,
                           std::size_t max_expected_bytes) {
        const std::size_t hyb = r.serialized_bytes();
        const std::size_t untr = r.untruncated_serialized_bytes();
        const double ratio = (hyb > 0u) ? (static_cast<double>(kFlatBytes) / static_cast<double>(hyb)) : 0.0;
        std::printf("  %-22s k=%6llu  untrunc=%6zu B  hybrid=%6zu B  vs_flat=%.2fx  fb=%d\n",
                    name,
                    static_cast<unsigned long long>(r.cardinality()),
                    untr, hyb, ratio, r.uses_flat_fallback() ? 1 : 0);
        require(hyb <= kFlatBytes, "ZERO bloat <= 18,432 B");
        require(hyb <= max_expected_bytes, "class byte bound");
    };

    // SPARSE_JSON_PUNCT (k=48 across 3 chunks => 48*2 + 3*4 = 108 B)
    w::TruncatedC2HybridRoaring json_punct(V);
    for (uint32_t i = 0; i < 16u; ++i) {
        json_punct.insert(10u + i * 31u);
        json_punct.insert(65540u + i * 29u);
        json_punct.insert(131080u + i * 23u);
    }
    json_punct.optimize();
    require(json_punct.cardinality() == 48u, "SPARSE_JSON_PUNCT k=48");
    require(json_punct.serialized_bytes() == 108u, "SPARSE_JSON_PUNCT == 108 B");
    check_class("SPARSE_JSON_PUNCT", json_punct, 108u);

    // ASCII_IDENT_RUNS (k=1200 in 12 runs in c0 => 4 + 2 + 12*4 = 54 B)
    w::TruncatedC2HybridRoaring ascii_runs(V);
    for (uint32_t r = 0; r < 12u; ++r) {
        const uint32_t start = 200u + r * 500u;
        ascii_runs.insert_range(start, start + 99u);
    }
    ascii_runs.optimize();
    require(ascii_runs.cardinality() == 1200u, "ASCII_IDENT_RUNS k=1200");
    require(ascii_runs.serialized_bytes() == 54u, "ASCII_IDENT_RUNS == 54 B");
    check_class("ASCII_IDENT_RUNS", ascii_runs, 54u);

    // LEAN4_TACTICS (k=3200 mix of runs + sparse across chunks)
    w::TruncatedC2HybridRoaring lean4(V);
    lean4.insert_range(66000u, 68799u); // 2800 run in c1
    for (uint32_t i = 0; i < 200u; ++i) lean4.insert(5u + i * 17u);
    for (uint32_t i = 0; i < 200u; ++i) lean4.insert(131072u + i * 13u);
    lean4.optimize();
    require(lean4.cardinality() == 3200u, "LEAN4_TACTICS k=3200");
    check_class("LEAN4_TACTICS", lean4, 1500u);

    // MEDIUM_DENSE_CODE (k=28,000 scattered => capped at 18,432 B)
    w::SplitMix64 rng(0xC250B001ULL);
    w::TruncatedC2HybridRoaring med_code(V);
    while (med_code.cardinality() < 28000u) {
        med_code.insert(static_cast<uint32_t>(rng.next() % V));
    }
    med_code.optimize();
    check_class("MEDIUM_DENSE_CODE", med_code, kFlatBytes);

    // INVERTED_STOP_SET (k=147,400 = V - 56)
    w::TruncatedC2HybridRoaring inv_stop(V);
    inv_stop.insert_range(0u, V - 1u);
    w::TruncatedC2HybridRoaring stop_holes(V);
    for (uint32_t i = 0; i < 56u; ++i) {
        stop_holes.insert(100u + i * 2500u);
    }
    w::TruncatedC2HybridRoaring inv_res(V);
    inv_stop.andnot_into(stop_holes, inv_res);
    require(inv_res.cardinality() == V - 56u, "INVERTED_STOP_SET k=147400");
    check_class("INVERTED_STOP_SET", inv_res, 512u);

    // RANDOM_DENSE_50PCT (untruncated 24,588 B => +33.40% bloat; hybrid == 18,432 B exact!)
    w::TruncatedC2HybridRoaring dense50(V);
    for (uint32_t p = 0; p < V; ++p) {
        if ((rng.next() & 1ULL) != 0ULL) dense50.insert(p);
    }
    dense50.optimize();
    require(dense50.untruncated_serialized_bytes() == 24588u,
            "untruncated RANDOM_DENSE_50PCT == 24,588 B");
    require(dense50.uses_flat_fallback(), "RANDOM_DENSE_50PCT triggers flat fallback");
    require(dense50.serialized_bytes() == kFlatBytes, "RANDOM_DENSE_50PCT hybrid == 18,432 B");
    check_class("RANDOM_DENSE_50PCT", dense50, kFlatBytes);

    // Verify 2-bit FSM summary counts on dense50 chunk 0.
    w::TruncatedC2HybridRoaring::FsmStateCounts sc{};
    require(dense50.fsm_state_counts(0u, sc), "fsm_state_counts chunk 0");
    require(sc.empty + sc.sparse + sc.dense + sc.full == 256u, "FSM blocks sum to 256");
    require(sc.dense > 200u, "50%-random chunk blocks mostly Dense");

    // 8M+ context token scaling (dynamic mode, vocab_size = 0).
    {
        constexpr uint32_t kCtx8M = 8388608u;
        w::TruncatedC2HybridRoaring ctx(0u);
        // Contiguous BOS + recent spans + sparse DSA Top-K across 8M tokens.
        ctx.insert_range(0u, 255u);
        ctx.insert_range(kCtx8M - 4096u, kCtx8M - 1u);
        for (uint32_t i = 0; i < 2048u; ++i) {
            ctx.insert(static_cast<uint32_t>(rng.next() % kCtx8M));
        }
        ctx.optimize();
        const std::size_t raw_u32 = static_cast<std::size_t>(ctx.cardinality()) * 4u;
        const std::size_t dense_bytes = kCtx8M / 8u;
        const std::size_t roar_bytes = ctx.serialized_bytes();
        std::printf("  8M-ctx DSA Top-K: card=%llu roar=%zu B raw_u32=%zu B (%.2fx) dense=%zu B (%.1fx)\n",
                    static_cast<unsigned long long>(ctx.cardinality()),
                    roar_bytes, raw_u32,
                    static_cast<double>(raw_u32) / static_cast<double>(roar_bytes),
                    dense_bytes,
                    static_cast<double>(dense_bytes) / static_cast<double>(roar_bytes));
        require(roar_bytes * 2u < raw_u32, "8M ctx beats raw uint32_t by >2x");
        require(roar_bytes * 80u < dense_bytes, "8M ctx beats dense bitset by >80x");
    }

    // All 9 container pair combinations (Array/Run/Bitset x Array/Run/Bitset).
    {
        constexpr uint32_t kSmallV = 65536u;
        std::array<w::TruncatedC2HybridRoaring, 3> sets = {
            w::TruncatedC2HybridRoaring(kSmallV),
            w::TruncatedC2HybridRoaring(kSmallV),
            w::TruncatedC2HybridRoaring(kSmallV),
        };
        std::array<std::vector<uint8_t>, 3> refs;
        for (auto& ref : refs) ref.assign(kSmallV, 0u);

        // [0] Array: 500 spaced points.
        for (uint32_t i = 0; i < 500u; ++i) {
            const uint32_t p = i * 100u;
            sets[0].insert(p);
            refs[0][p] = 1u;
        }
        // [1] Run: 3 long runs.
        for (uint32_t p = 0; p < 20000u; ++p) { sets[1].insert(p); refs[1][p] = 1u; }
        for (uint32_t p = 25000; p < 40000u; ++p) { sets[1].insert(p); refs[1][p] = 1u; }
        for (uint32_t p = 50000; p < 60000u; ++p) { sets[1].insert(p); refs[1][p] = 1u; }
        // [2] Bitset: alternating bits in [0, 32768).
        for (uint32_t p = 0; p < 32768u; p += 2u) { sets[2].insert(p); refs[2][p] = 1u; }

        for (auto& s : sets) s.optimize();
        w::TruncatedC2HybridRoaring::ContainerKind k0{}, k1{}, k2{};
        require(sets[0].chunk_kind(0u, k0) && k0 == w::TruncatedC2HybridRoaring::ContainerKind::Array, "pair[0] is Array");
        require(sets[1].chunk_kind(0u, k1) && k1 == w::TruncatedC2HybridRoaring::ContainerKind::Run, "pair[1] is Run");
        require(sets[2].chunk_kind(0u, k2) && k2 == w::TruncatedC2HybridRoaring::ContainerKind::Bitset, "pair[2] is Bitset");

        for (std::size_t a = 0; a < 3u; ++a) {
            for (std::size_t b = 0; b < 3u; ++b) {
                w::TruncatedC2HybridRoaring inter(kSmallV), uni(kSmallV), diff(kSmallV);
                sets[a].intersect_into(sets[b], inter);
                sets[a].union_into(sets[b], uni);
                sets[a].andnot_into(sets[b], diff);
                uint64_t ref_i = 0, ref_u = 0, ref_d = 0;
                for (uint32_t p = 0; p < kSmallV; ++p) {
                    const bool ai = refs[a][p] != 0u;
                    const bool bi = refs[b][p] != 0u;
                    if (ai && bi) ++ref_i;
                    if (ai || bi) ++ref_u;
                    if (ai && !bi) ++ref_d;
                    require(inter.contains(p) == (ai && bi), "9-pair intersect exact");
                    require(uni.contains(p) == (ai || bi), "9-pair union exact");
                    require(diff.contains(p) == (ai && !bi), "9-pair andnot exact");
                }
                require(inter.cardinality() == ref_i, "9-pair intersect card");
                require(uni.cardinality() == ref_u, "9-pair union card");
                require(diff.cardinality() == ref_d, "9-pair andnot card");
            }
        }
    }

    // 12,000+ randomized operations against exact dense reference.
    {
        constexpr uint32_t kTestV = 147456u;
        w::TruncatedC2HybridRoaring a(kTestV), b(kTestV);
        std::vector<uint8_t> ra(kTestV, 0u), rb(kTestV, 0u);
        uint64_t ca = 0, cb = 0;
        for (int op = 0; op < 12000; ++op) {
            const uint32_t p = static_cast<uint32_t>(rng.next() % kTestV);
            const uint64_t kind = rng.next() % 10ULL;
            if (kind < 4ULL) {
                const bool ins = a.insert(p);
                const bool ref_ins = (ra[p] == 0u);
                ra[p] = 1u;
                if (ref_ins) ++ca;
                require(ins == ref_ins, "fuzz insert a matches ref");
            } else if (kind < 8ULL) {
                const bool ins = b.insert(p);
                const bool ref_ins = (rb[p] == 0u);
                rb[p] = 1u;
                if (ref_ins) ++cb;
                require(ins == ref_ins, "fuzz insert b matches ref");
            } else if (kind == 8ULL) {
                const uint32_t len = static_cast<uint32_t>(1u + (rng.next() % 32u));
                const uint32_t hi = std::min(kTestV - 1u, p + len);
                a.insert_range(p, hi);
                for (uint32_t q = p; q <= hi; ++q) {
                    if (ra[q] == 0u) { ra[q] = 1u; ++ca; }
                }
            } else {
                require(a.contains(p) == (ra[p] != 0u), "fuzz contains a");
                require(b.contains(p) == (rb[p] != 0u), "fuzz contains b");
            }
            if ((op % 2000) == 1999) {
                a.optimize();
                b.optimize();
                require(a.cardinality() == ca && b.cardinality() == cb, "fuzz card after optimize");
                require(a.serialized_bytes() <= kFlatBytes, "fuzz zero bloat a");
                require(b.serialized_bytes() <= kFlatBytes, "fuzz zero bloat b");
            }
        }
        a.optimize();
        b.optimize();

        // Build prefix sums for exact rank/select checks.
        std::vector<uint32_t> sorted_a;
        sorted_a.reserve(static_cast<std::size_t>(ca));
        for (uint32_t p = 0; p < kTestV; ++p) {
            if (ra[p] != 0u) sorted_a.push_back(p);
        }
        for (int q = 0; q < 500; ++q) {
            const uint32_t p = static_cast<uint32_t>(rng.next() % kTestV);
            const auto it = std::upper_bound(sorted_a.begin(), sorted_a.end(), p);
            require(a.rank(p) == static_cast<uint64_t>(it - sorted_a.begin()), "fuzz rank exact");
            const uint64_t idx = rng.next() % sorted_a.size();
            uint32_t out = 0;
            require(a.select(idx, out) && out == sorted_a[static_cast<std::size_t>(idx)],
                    "fuzz select exact");
        }

        // Self-aliasing intersect_into test.
        w::TruncatedC2HybridRoaring ab_ref(kTestV);
        a.intersect_into(b, ab_ref);
        w::TruncatedC2HybridRoaring a_copy = a;
        a_copy.intersect_into(b, a_copy);
        require(a_copy.equals(ab_ref), "self-aliased intersect_into matches");

        // Logit mask check.
        std::vector<float> logits(kTestV, 1.5f);
        a.apply_logit_mask(logits.data(), kTestV);
        for (uint32_t p = 0; p < kTestV; ++p) {
            if (ra[p] != 0u) {
                require(logits[p] == 1.5f, "logit mask keeps allowed");
            } else {
                require(std::isinf(logits[p]) && logits[p] < 0.0f, "logit mask sets -inf");
            }
        }
    }
    std::printf("  PASS: TruncatedC2HybridRoaring all checks OK.\n");
}

// ============================================================================
// 2. SieveGhostCache Tests (N113-H246B)
// ============================================================================

void test_sieve_ghost() {
    std::printf("=== [2] SieveGhostCache (N113-H246B) ===\n");

    // Edge cases: cap=0, cap=1, cap=10.
    {
        w::SieveGhostCache<uint64_t, uint64_t> c0(0);
        require(c0.size() == 0u && c0.get(1) == nullptr, "cap=0 get null");
        c0.put(1, 2);
        require(c0.size() == 0u && c0.debug_check_invariants(), "cap=0 invariant");

        w::SieveGhostCache<uint64_t, uint64_t> c1(1);
        require(!c1.access(10, 100), "cap=1 miss 10");
        require(c1.access(10, 999), "cap=1 hit 10");
        require(c1.get(10) != nullptr && *c1.get(10) == 100, "cap=1 value 100");
        require(!c1.access(20, 200), "cap=1 evict 10 (promoted via visited=1) insert 20");
        require(c1.promotions() == 1u && c1.size() == 1u && c1.debug_check_invariants(),
                "cap=1 promotion + invariant");
        require(!c1.access(30, 300), "cap=1 evict unvisited 20 into ghost");
        require(c1.ghost_size() == 1u && c1.debug_check_invariants(), "cap=1 20 in ghost");
        require(!c1.access(20, 201), "cap=1 miss 20 (ghost hit)");
        require(c1.ghost_hits() == 1u && c1.main_size() == 1u && c1.debug_check_invariants(),
                "cap=1 ghost hit promotes directly to Main");

        // 10,000-op randomized invariant fuzz on small cache (heavy ghost wrap + tombstone churn).
        w::SplitMix64 rng(0x246B9999ULL);
        w::SieveGhostCache<uint64_t, uint64_t> cf(32, 32);
        for (int i = 0; i < 10000; ++i) {
            const uint64_t k = rng.next() % 128ULL;
            cf.access(k, k * 3ULL);
            if ((i % 25) == 0) {
                require(cf.debug_check_invariants(), "fuzz SIEVE_GHOST invariants");
            }
            require(cf.size() <= 32u, "fuzz strict capacity invariant");
        }
        require(cf.debug_check_invariants(), "fuzz final SIEVE_GHOST invariants");
        require(cf.hit_pointer_mutations() == 0u, "0% hit pointer mutations");
    }

    // Workload 1: Zipf hot agent prefixes + heavy one-shot scan pollution (65% scans).
    {
        constexpr std::size_t C = 512u;
        constexpr std::size_t N_OPS = 80000u;
        w::SplitMix64 rng(0x246B1111ULL);

        // Pre-build Zipf-like CDF over 2,048 hot/warm keys (power-law exponent ~1.1).
        constexpr std::size_t kHotDomain = 2048u;
        std::vector<double> cdf(kHotDomain);
        double sum = 0.0;
        for (std::size_t i = 0; i < kHotDomain; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1u), 1.1);
            cdf[i] = sum;
        }
        for (double& v : cdf) v /= sum;

        w::SieveGhostCache<uint64_t, uint64_t> sg(C, C);
        FifoBaseline fifo(C);
        LruBaseline lru(C);
        SieveBaseline sieve(C);

        uint64_t next_scan_key = 1000000ULL;
        for (std::size_t t = 0; t < N_OPS; ++t) {
            const double u = static_cast<double>(rng.next() & 0xFFFFFFFFULL) / 4294967296.0;
            uint64_t key = 0;
            if (u < 0.65) {
                key = next_scan_key++;  // One-shot scan pollution
            } else {
                const double z = static_cast<double>(rng.next() & 0xFFFFFFFFULL) / 4294967296.0;
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), z);
                key = static_cast<uint64_t>(it - cdf.begin());
            }
            sg.access(key, key);
            fifo.access(key);
            lru.access(key);
            sieve.access(key);
        }
        const double r_sg = 100.0 * static_cast<double>(sg.hits()) / static_cast<double>(N_OPS);
        const double r_fi = 100.0 * static_cast<double>(fifo.hits) / static_cast<double>(N_OPS);
        const double r_lr = 100.0 * static_cast<double>(lru.hits) / static_cast<double>(N_OPS);
        const double r_sv = 100.0 * static_cast<double>(sieve.hits) / static_cast<double>(N_OPS);
        std::printf("  Zipf+65%%Scan (C=%zu, %zu ops): SG=%.2f%%  SIEVE=%.2f%%  LRU=%.2f%%  FIFO=%.2f%%  (ghost_hits=%llu)\n",
                    C, N_OPS, r_sg, r_sv, r_lr, r_fi,
                    static_cast<unsigned long long>(sg.ghost_hits()));
        require(sg.debug_check_invariants(), "Zipf+Scan final invariants");
        require(sg.hit_pointer_mutations() == 0u, "Zipf+Scan 0 hit ptr mutations");
        require(sg.hits() > fifo.hits, "SIEVE_GHOST strictly beats FIFO on Zipf+Scan");
        require(sg.hits() > lru.hits, "SIEVE_GHOST strictly beats LRU on Zipf+Scan");
    }

    // Workload 2: Cyclic C+1 thrash (H246B audit proof: LRU/SIEVE/FIFO collapse to 0.00%, SG survives!).
    {
        constexpr std::size_t C = 256u;
        constexpr std::size_t N_OPS = 20000u;
        w::SieveGhostCache<uint64_t, uint64_t> sg(C, C);
        FifoBaseline fifo(C);
        LruBaseline lru(C);
        SieveBaseline sieve(C);

        for (std::size_t t = 0; t < N_OPS; ++t) {
            const uint64_t key = static_cast<uint64_t>(t % (C + 1u));
            sg.access(key, key);
            fifo.access(key);
            lru.access(key);
            sieve.access(key);
        }
        const double r_sg = 100.0 * static_cast<double>(sg.hits()) / static_cast<double>(N_OPS);
        const double r_fi = 100.0 * static_cast<double>(fifo.hits) / static_cast<double>(N_OPS);
        const double r_lr = 100.0 * static_cast<double>(lru.hits) / static_cast<double>(N_OPS);
        const double r_sv = 100.0 * static_cast<double>(sieve.hits) / static_cast<double>(N_OPS);
        std::printf("  Cyclic C+1   (C=%zu, %zu ops): SG=%.2f%%  SIEVE=%.2f%%  LRU=%.2f%%  FIFO=%.2f%%\n",
                    C, N_OPS, r_sg, r_sv, r_lr, r_fi);
        require(fifo.hits == 0u && lru.hits == 0u && sieve.hits == 0u,
                "FIFO/LRU/SIEVE collapse to 0% on C+1");
        require(r_sg > 5.0, "SIEVE_GHOST survives C+1 cyclic thrash (>5%)");
    }
    std::printf("  PASS: SieveGhostCache all checks OK.\n");
}

// ============================================================================
// 3. AnchorHashRouter Tests (N114-H274A)
// ============================================================================

void test_anchorhash() {
    std::printf("=== [3] AnchorHashRouter (N114-H274A) ===\n");
    std::printf("  sizeof(AnchorHashRouter<256>) = %zu B (budget <= 4096 B)\n",
                w::AnchorHashRouter<256>::state_bytes());
    require(sizeof(w::AnchorHashRouter<256>) <= 4096u, "AnchorHash<256> <= 4 KiB");

    // Validation & edge cases.
    {
        w::AnchorHashRouter<256> ah;
        require(!ah.reset(0, 100), "reset w=0 rejected");
        require(!ah.reset(101, 100), "reset w>a rejected");
        require(!ah.reset(10, 0), "reset a=0 rejected");
        require(ah.reset(1, 16), "reset w=1 ok");
        require(!ah.remove_bucket(0), "cannot remove last working bucket");
        require(!ah.remove_bucket(16), "out-of-range remove rejected");
        uint16_t b = 0;
        require(ah.add_bucket(&b) && b == 1u, "LIFO add restores bucket 1");
        require(!ah.remove_bucket(5), "cannot remove already-removed bucket");
        for (uint16_t i = 0; i < 100; ++i) {
            const uint16_t dst = ah.get_bucket(i);
            require(dst == 0u || dst == 1u, "only working buckets returned");
        }
    }

    // 50,000-key H274A churn + minimal disruption + LIFO exact restore + balance.
    constexpr std::size_t K = 50000u;
    w::AnchorHashRouter<256> ah(100, 256);
    std::vector<uint16_t> prev_map(K);
    std::vector<uint16_t> cur_map(K);
    std::vector<uint16_t> init100_map(K);

    auto measure_and_verify = [&](const char* label) {
        std::vector<std::size_t> loads(256u, 0u);
        uint64_t total_probes = 0u;
        uint32_t max_probes = 0u;
        for (std::size_t i = 0; i < K; ++i) {
            uint32_t p = 0;
            const uint16_t dst = ah.get_bucket(static_cast<uint64_t>(i), &p);
            require(dst < ah.anchor_capacity() && ah.is_working(dst),
                    "mapped bucket is active working shard");
            cur_map[i] = dst;
            loads[dst]++;
            total_probes += p;
            if (p > max_probes) max_probes = p;
        }
        const double mean = static_cast<double>(K) / static_cast<double>(ah.working_count());
        std::size_t max_load = 0;
        double chi2 = 0.0;
        for (uint16_t b = 0; b < ah.anchor_capacity(); ++b) {
            if (!ah.is_working(b)) {
                require(loads[b] == 0u, "zero keys mapped to removed shard");
                continue;
            }
            if (loads[b] > max_load) max_load = loads[b];
            const double diff = static_cast<double>(loads[b]) - mean;
            chi2 += (diff * diff) / mean;
        }
        const double chi2_df = chi2 / static_cast<double>(std::max<int>(1, ah.working_count() - 1));
        const double max_over_mean = static_cast<double>(max_load) / mean;
        const double avg_probes = static_cast<double>(total_probes) / static_cast<double>(K);
        std::printf("  %-12s W=%3u  avg_probes=%.4f max=%2u  max/mean=%.4f  chi2/df=%.4f\n",
                    label, ah.working_count(), avg_probes, max_probes, max_over_mean, chi2_df);
        require(max_over_mean < 1.25, "uniform load max/mean < 1.25");
        require(chi2_df < 1.8, "uniform load chi2/df < 1.8");
    };

    measure_and_verify("init_100");
    init100_map = cur_map;
    prev_map = cur_map;

    // Remove 4 random buckets (100 -> 96) and verify 0 non-victim key moves on every step.
    w::SplitMix64 rng(0x274A1234ULL);
    auto remove_k_check_minimal = [&](int count, const char* label) {
        std::size_t removed = 0;
        while (static_cast<int>(removed) < count) {
            const uint16_t cand = static_cast<uint16_t>(rng.next() % 100u);
            if (!ah.is_working(cand)) continue;
            const std::vector<uint16_t> before = prev_map;
            require(ah.remove_bucket(cand), "remove_bucket ok");
            std::size_t non_victim_moves = 0;
            std::size_t victim_moves = 0;
            for (std::size_t i = 0; i < K; ++i) {
                const uint16_t dst = ah.get_bucket(static_cast<uint64_t>(i));
                require(dst != cand && ah.is_working(dst), "removed bucket never chosen");
                if (before[i] == cand) {
                    ++victim_moves;
                } else if (dst != before[i]) {
                    ++non_victim_moves;
                }
                prev_map[i] = dst;
            }
            require(non_victim_moves == 0u, "STRICT 0 non-victim key moves!");
            require(victim_moves > 0u, "victim keys moved");
            ++removed;
        }
        measure_and_verify(label);
    };

    remove_k_check_minimal(4, "100->96");
    remove_k_check_minimal(16, "96->80");

    // LIFO restore 20 buckets (80 -> 100): must restore 100.00% identical mapping to init_100!
    for (int i = 0; i < 20; ++i) {
        uint16_t restored = 0;
        const std::vector<uint16_t> before = prev_map;
        require(ah.add_bucket(&restored), "LIFO add_bucket ok");
        std::size_t illegal_moves = 0;
        for (std::size_t k = 0; k < K; ++k) {
            const uint16_t dst = ah.get_bucket(static_cast<uint64_t>(k));
            if (dst != before[k] && dst != restored) ++illegal_moves;
            prev_map[k] = dst;
        }
        require(illegal_moves == 0u, "LIFO add moves keys ONLY into restored shard");
    }
    measure_and_verify("80->100");
    for (std::size_t i = 0; i < K; ++i) {
        require(cur_map[i] == init100_map[i], "80->100 restores 100% identical mapping");
    }

    // Scale out 100 -> 112.
    for (int i = 0; i < 12; ++i) {
        uint16_t added = 0;
        require(ah.add_bucket(&added), "scale-out add_bucket ok");
    }
    measure_and_verify("100->112");
    std::printf("  PASS: AnchorHashRouter all checks OK.\n");
}

// ============================================================================
// 4. SeqlockFenwickTree Tests (N114-H274C)
// ============================================================================

void test_seqlock_fenwick() {
    std::printf("=== [4] SeqlockFenwickTree (N114-H274C) ===\n");
    constexpr std::size_t N = 14336u;
    using Tree = w::SeqlockFenwickTree<N>;
    static_assert(Tree::kTreeBytes == 114688u, "112.0 KiB exact");
    std::printf("  tree_bytes = %zu B (%.2f KiB), sizeof = %zu B\n",
                Tree::tree_bytes(),
                static_cast<double>(Tree::tree_bytes()) / 1024.0,
                sizeof(Tree));
    require(Tree::tree_bytes() == 114688u, "N=14336 uint64 BIT == 114,688 B (112 KiB)");

    Tree ft;
    require(!ft.add_checked(0u, -1), "negative delta rejected fail-closed");
    require(!ft.add(N, 1ULL), "out-of-range index rejected");
    require(ft.total_sum() == 0ULL, "initial sum == 0");
    require(ft.lower_bound(0ULL) == 0u, "lower_bound(0) == 0");
    require(ft.lower_bound(1ULL) == N, "lower_bound(1) on empty == N");

    // Uint64 vs Uint32 wrap proof (exact H274C 17W sum = 8,818,772,086 > 2^32).
    {
        constexpr uint64_t kTarget17W = 8818772086ULL;
        const uint64_t base = kTarget17W / N;
        const uint64_t rem = kTarget17W % N;
        uint32_t u32_sum = 0u;
        std::vector<Tree::Update> ups;
        ups.reserve(N);
        for (std::size_t i = 0; i < N; ++i) {
            const uint64_t d = base + (i < rem ? 1ULL : 0ULL);
            ups.push_back(Tree::Update{i, d});
            u32_sum += static_cast<uint32_t>(d);
        }
        require(ft.batch_add(ups.data(), ups.size()) == N, "batch_add applied all N");
        require(ft.total_sum() == kTarget17W, "uint64 Fenwick exact 17W sum (0 error)");
        const uint64_t u32_err = kTarget17W - static_cast<uint64_t>(u32_sum);
        require(u32_err == (2ULL << 32U), "uint32 wraps by exact 2*2^32");
        std::printf("  17W sum=%llu  u64_err=0  u32_wrap_err=%llu (2x2^32)\n",
                    static_cast<unsigned long long>(ft.total_sum()),
                    static_cast<unsigned long long>(u32_err));
    }

    // Single-threaded exactness vs brute-force reference array.
    {
        ft.reset();
        std::vector<uint64_t> ref(N, 0ULL);
        w::SplitMix64 rng(0x274C5555ULL);
        for (int i = 0; i < 4000; ++i) {
            const std::size_t idx = static_cast<std::size_t>(rng.next() % N);
            const uint64_t d = 1ULL + (rng.next() % 1000ULL);
            require(ft.add(idx, d), "ft.add ok");
            ref[idx] += d;
        }
        std::vector<uint64_t> pref(N, 0ULL);
        uint64_t acc = 0ULL;
        for (std::size_t i = 0; i < N; ++i) {
            acc += ref[i];
            pref[i] = acc;
            require(ft.prefix_sum(i) == acc, "prefix_sum exact");
        }
        for (int q = 0; q < 1000; ++q) {
            std::size_t lo = static_cast<std::size_t>(rng.next() % N);
            std::size_t hi = static_cast<std::size_t>(rng.next() % N);
            if (lo > hi) std::swap(lo, hi);
            const uint64_t expected_r = pref[hi] - (lo == 0u ? 0ULL : pref[lo - 1u]);
            require(ft.range_sum(lo, hi) == expected_r, "range_sum exact");

            const uint64_t target = (q == 0) ? 0ULL : (q == 1 ? acc : (q == 2 ? acc + 1ULL : (rng.next() % (acc + 2ULL))));
            const auto it = std::lower_bound(pref.begin(), pref.end(), target);
            const std::size_t expected_lb = static_cast<std::size_t>(it - pref.begin());
            require(ft.lower_bound(target) == expected_lb, "lower_bound exact");
        }
    }

    // Multi-threaded Stress Test: 1 writer + 3 concurrent readers (>= 200,000 ops).
    {
        ft.reset();
        constexpr uint64_t kWriterUpdates = 60000ULL;
        constexpr uint64_t kReadsPerReader = 55000ULL;
        constexpr std::size_t kWatchIdx = N / 2u;

        std::atomic<bool> start_flag{false};
        std::atomic<bool> writer_done{false};
        std::atomic<uint64_t> writer_expected_total{0ULL};
        std::atomic<uint64_t> total_retries{0ULL};
        std::atomic<uint64_t> total_reads{0ULL};
        std::atomic<uint64_t> torn_reads{0ULL};
        std::atomic<uint64_t> nonmono_reads{0ULL};

        const auto t0 = Clock::now();
        std::thread writer([&]() {
            while (!start_flag.load(std::memory_order_acquire)) {}
            w::SplitMix64 wrng(0x274CDEADULL);
            uint64_t sum = 0ULL;
            for (uint64_t i = 0; i < kWriterUpdates; ++i) {
                const std::size_t idx = static_cast<std::size_t>(wrng.next() % N);
                const uint64_t delta = 1ULL + (wrng.next() % 100ULL);
                ft.add(idx, delta);
                sum += delta;
            }
            writer_expected_total.store(sum, std::memory_order_release);
            writer_done.store(true, std::memory_order_release);
        });

        std::array<std::thread, 3> readers;
        for (std::size_t r = 0; r < readers.size(); ++r) {
            readers[r] = std::thread([&, r]() {
                while (!start_flag.load(std::memory_order_acquire)) {}
                uint64_t prev_prefix = 0ULL;
                uint64_t prev_total = 0ULL;
                uint64_t prev_seq = 0ULL;
                uint64_t local_retries = 0ULL;
                uint64_t local_reads = 0ULL;
                uint64_t local_torn = 0ULL;
                uint64_t local_nonmono = 0ULL;

                while (local_reads < kReadsPerReader || !writer_done.load(std::memory_order_acquire)) {
                    const auto snap = ft.read_snapshot(kWatchIdx);
                    ++local_reads;
                    local_retries += snap.retries;
                    if ((snap.seq & 1ULL) != 0ULL || snap.prefix > snap.total) {
                        ++local_torn;
                    }
                    if (snap.seq < prev_seq || snap.prefix < prev_prefix || snap.total < prev_total) {
                        ++local_nonmono;
                    }
                    prev_seq = snap.seq;
                    prev_prefix = snap.prefix;
                    prev_total = snap.total;
                }
                // Extra range_sum & lower_bound consistency check after writer finishes.
                const uint64_t full = ft.range_sum(0u, N - 1u);
                const uint64_t expected = writer_expected_total.load(std::memory_order_acquire);
                if (full != expected) ++local_torn;
                if (r == 0u && expected > 0ULL) {
                    const std::size_t lb = ft.lower_bound(expected);
                    if (lb >= N || ft.prefix_sum(lb) != expected) ++local_torn;
                }
                total_retries.fetch_add(local_retries, std::memory_order_relaxed);
                total_reads.fetch_add(local_reads, std::memory_order_relaxed);
                torn_reads.fetch_add(local_torn, std::memory_order_relaxed);
                nonmono_reads.fetch_add(local_nonmono, std::memory_order_relaxed);
            });
        }

        start_flag.store(true, std::memory_order_release);
        writer.join();
        for (auto& th : readers) th.join();
        const double ms = elapsed_ms(t0, Clock::now());

        const uint64_t reads = total_reads.load();
        const uint64_t retries = total_retries.load();
        std::printf("  MT stress (1W+3R): writes=%llu reads=%llu total_ops=%llu  torn=%llu nonmono=%llu  retries/rd=%.4f  wall=%.2f ms\n",
                    static_cast<unsigned long long>(kWriterUpdates),
                    static_cast<unsigned long long>(reads),
                    static_cast<unsigned long long>(kWriterUpdates + reads),
                    static_cast<unsigned long long>(torn_reads.load()),
                    static_cast<unsigned long long>(nonmono_reads.load()),
                    reads > 0u ? static_cast<double>(retries) / static_cast<double>(reads) : 0.0,
                    ms);
        require(torn_reads.load() == 0u, "ZERO torn reads");
        require(nonmono_reads.load() == 0u, "exact monotonicity across all readers");
        require(ft.total_sum() == writer_expected_total.load(), "exact final total sum");
        require((ft.sequence() & 1ULL) == 0ULL, "final sequence is even");
    }
    std::printf("  PASS: SeqlockFenwickTree all checks OK.\n");
}

// ============================================================================
// 5. settings_registry.hpp Checks
// ============================================================================

void test_settings_registry() {
    std::printf("=== [5] settings_registry.hpp ===\n");
    const std::array<const char*, 4> flags = {
        "NEFON_DSA_ROARING_HYBRID_C2",
        "NEFON_KV_SIEVE_GHOST_EVICT",
        "NEFON_PRO7_ANCHORHASH_4K",
        "NEFON_PREFIX_FENWICK_SEQLOCK",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        require(spec != nullptr, "flag registered");
        require(spec->type == hf::settings::Type::Bool, "flag is Bool");
        require(std::string(spec->default_value) == "0", "flag default is '0'");
        require(!spec->reserved, "flag is not reserved");
    }
    std::printf("  PASS: 4 opt-in flags registered with default='0'.\n");
}

}  // namespace

int main() {
    test_roaring_exact_and_h250b();
    test_sieve_ghost();
    test_anchorhash();
    test_seqlock_fenwick();
    test_settings_registry();
    std::printf("ALL W153-C CHECKS PASSED (%d assertions).\n", g_checks);
    return 0;
}
