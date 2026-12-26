// ============================================================================
// test_avx512_batch_parallel_parity.cpp — W46A differential parity for
// Avx512SidIndexer::query_topk_batch (BatchStaticTau / BatchPrune / BatchMerge).
//
//   P=16 (parallel jobs + pool)  ==  P=1 (inline serial path)  ==  per-row query_topk_single_layer
//
// Bit-exact (score DESC, idx ASC) for all finite-scored outputs: indices compared with memcmp,
// scores compared on their IEEE-754 bit patterns. NaN-scored outputs (non-finite queries or
// non-finite fp16 scales) are compared on counts and the finite-scored prefix, because
// is_better_token is not a strict weak order around NaN in the serial code either (pre-existing).
// Every case also runs P=16 twice (schedule independence) and exercises both worker wait modes
// (spin_polls 0 = park, 256 = hybrid spin-then-park).
//
//   g++ -O3 -std=c++20 -march=native -pthread -I nefon/include nefon/tests/test_avx512_batch_parallel_parity.cpp -o /tmp/w46a_parity
//   g++ -O1 -g -std=c++20 -march=native -pthread -fsanitize=address,undefined -I nefon/include ... -o /tmp/w46a_parity_asan
//   g++ -O1 -g -std=c++20 -march=native -pthread -fsanitize=thread          -I nefon/include ... -o /tmp/w46a_parity_tsan
//   (GCC cannot combine -fsanitize=address and -fsanitize=thread in one binary.)
//   Optional timing: --speed N_ROWS Q TOPK [random|clustered|clustered0]
//                   (P=16 / P=1, superblocks off vs on, park vs spin; bit-exact vs flat scan asserted)
//   W49 exact 0-FN:  --parity N_ROWS Q TOPK [random|clustered|clustered0]  (superblock path vs flat scan
//                   vs legacy, plus the builder/rollback/rewrite/realloc consistency protocol).
//
// Strict CPU-only test (0% GPU).
// ============================================================================
#include "nemochonk_avx512_indexer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#if defined(__linux__) && defined(W49_DEBUG_SEGV)
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#endif

using namespace hf::nemochonk::avx512_idx;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const char* fmt, ...) noexcept {
    if (cond) { ++g_pass; return; }
    ++g_fail;
    va_list ap; va_start(ap, fmt);
    std::printf("  [FAIL] "); std::vprintf(fmt, ap); std::printf("\n");
    va_end(ap);
}

struct AlignedBytes {                       // same pattern as test_avx512_indexer_cpu.cpp:47-70
    uint8_t* ptr = nullptr;
    size_t len = 0;
    AlignedBytes() = default;
    explicit AlignedBytes(size_t bytes) { allocate(bytes); }
    ~AlignedBytes() { reset(); }
    AlignedBytes(const AlignedBytes&)            = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;
    void allocate(size_t bytes) {
        reset();
        len = bytes;
        ptr = static_cast<uint8_t*>(std::aligned_alloc(64, ((bytes + 63) / 64) * 64));
        if (!ptr) { std::fprintf(stderr, "aligned_alloc failed\n"); std::abort(); }
    }
    void reset() { if (ptr) { std::free(ptr); ptr = nullptr; } len = 0; }
};

// Row modes: 0 = random INT4 rows, 1 = all rows identical (exact ties everywhere),
//            2 = random but every 997th row carries a NaN / +Inf fp16 group scale.
void make_rows(uint8_t* base, int32_t n_rows, uint64_t seed, int mode) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    for (int32_t j = 0; j < n_rows; ++j) {
        uint8_t* row = base + static_cast<size_t>(j) * kRowBytesI4;
        std::memset(row, 0, static_cast<size_t>(kRowBytesI4));
        if (mode == 1) {                       // identical rows => identical scores => idx-ASC tie-break
            std::memset(row, 0x99, static_cast<size_t>(kPackedBytes));
            const uint16_t h = f32_to_fp16_bits(0.1f);
            for (int g = 0; g < kNumGroups; ++g) std::memcpy(row + kPackedBytes + g * 2, &h, 2);
            continue;
        }
        for (int i = 0; i < kPackedBytes; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int g = 0; g < kNumGroups; ++g) {
            float scale = 0.02f + 0.5f * (static_cast<float>(rng() % 1000u) / 1000.0f);
            if (mode == 2 && (j % 997) == 7 && g == 1) scale = std::numeric_limits<float>::quiet_NaN();
            if (mode == 2 && (j % 997) == 8 && g == 2) scale = std::numeric_limits<float>::infinity();
            const uint16_t h = f32_to_fp16_bits(scale);
            std::memcpy(row + kPackedBytes + g * 2, &h, 2);
        }
    }
}

void make_queries(std::vector<float>& q, std::vector<float>& w, int32_t num_queries, uint64_t seed, bool nonfinite) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ 0x51ED270Bu));
    std::normal_distribution<float> nd(0.0f, 0.05f);
    q.assign(static_cast<size_t>(num_queries) * kNumHeads * kHeadDim, 0.0f);
    w.assign(static_cast<size_t>(num_queries) * kNumHeads, 0.0f);
    for (int32_t qi = 0; qi < num_queries; ++qi) {
        const float wsign[4] = {1.0f, -0.5f, 0.25f, 0.75f};
        for (int h = 0; h < kNumHeads; ++h) w[static_cast<size_t>(qi) * kNumHeads + h] = wsign[h];
        for (int i = 0; i < kNumHeads * kHeadDim; ++i) {
            q[static_cast<size_t>(qi) * kNumHeads * kHeadDim + i] = nd(rng);
        }
        if (nonfinite && (qi % 5) == 2) q[static_cast<size_t>(qi) * kNumHeads * kHeadDim + 17] = std::numeric_limits<float>::quiet_NaN();
        if (nonfinite && (qi % 5) == 4) q[static_cast<size_t>(qi) * kNumHeads * kHeadDim + 300] = std::numeric_limits<float>::infinity();
    }
}

inline uint32_t f32bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- W49: hierarchical clustered keys (superblock center -> block center -> row), the structure the
// 0-FN bounds need: rows of one block are tight (small block radius), the 16 blocks of one superblock
// share a coarse center (small superblock radius), different superblocks are far apart. Random INT4 rows
// have no such structure and cannot be screened by ANY Cauchy-Schwarz-style bound (skip ratio 0).
inline int w49_hash_nib(uint64_t x, int amp) {              // -> offset in [-amp, amp]
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return static_cast<int>(x % static_cast<uint64_t>(2 * amp + 1)) - amp;
}
inline int w49_clamp_nib(int v) { return v < 0 ? 0 : (v > 15 ? 15 : v); }
void make_rows_clustered(uint8_t* base, int32_t n_rows, uint64_t seed, int block_amp = 1) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    const int32_t n_supers = (n_rows + 16 * 256 - 1) / (16 * 256);
    std::vector<uint8_t> sc(static_cast<size_t>(n_supers) * kHeadDim);
    for (auto& v : sc) v = static_cast<uint8_t>(rng() & 0x0Fu);
    const uint16_t h = f32_to_fp16_bits(0.25f);
    for (int32_t j = 0; j < n_rows; ++j) {
        uint8_t* row = base + static_cast<size_t>(j) * kRowBytesI4;
        const int32_t b = j / 256, g = b / 16;
        for (int d = 0; d < kHeadDim; d += 2) {
            int d0 = w49_clamp_nib(sc[static_cast<size_t>(g) * kHeadDim + d] + w49_hash_nib(seed * 1315423937ULL + static_cast<uint64_t>(b) * 977ULL + d, block_amp)
                                   + w49_hash_nib(seed * 2654435761ULL + static_cast<uint64_t>(j) * 263ULL + d, 1));
            int d1 = w49_clamp_nib(sc[static_cast<size_t>(g) * kHeadDim + d + 1] + w49_hash_nib(seed * 1315423937ULL + static_cast<uint64_t>(b) * 977ULL + d + 1, block_amp)
                                     + w49_hash_nib(seed * 2654435761ULL + static_cast<uint64_t>(j) * 263ULL + d + 1, 1));
            row[d / 2] = static_cast<uint8_t>(d0 | (d1 << 4));
        }
        for (int gq = 0; gq < kNumGroups; ++gq) std::memcpy(row + kPackedBytes + gq * 2, &h, 2);
    }
}
// Queries aimed at "needle" superblocks: every head points at the dequantized center of one superblock.
void make_queries_clustered(std::vector<float>& q, std::vector<float>& w, int32_t num_queries, const uint8_t* keys,
                            int32_t n_rows, uint64_t seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ 0x51ED270Bu));
    std::normal_distribution<float> nd(0.0f, 0.02f);
    q.assign(static_cast<size_t>(num_queries) * kNumHeads * kHeadDim, 0.0f);
    w.assign(static_cast<size_t>(num_queries) * kNumHeads, 0.0f);
    const float wsign[4] = {1.0f, -0.5f, 0.25f, 0.75f};
    const int32_t n_supers = std::max(1, (n_rows + 16 * 256 - 1) / (16 * 256));
    for (int32_t qi = 0; qi < num_queries; ++qi) {
        const int32_t g = static_cast<int32_t>(rng() % static_cast<uint32_t>(n_supers));
        const int32_t j0 = std::min(n_rows - 1, g * 16 * 256 + static_cast<int32_t>(rng() % 256u));
        const uint8_t* row = keys + static_cast<size_t>(j0) * kRowBytesI4;
        for (int h = 0; h < kNumHeads; ++h) w[static_cast<size_t>(qi) * kNumHeads + h] = wsign[h];
        for (int h = 0; h < kNumHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                const int nib = (d & 1) ? (row[d / 2] >> 4) : (row[d / 2] & 0x0F);
                q[((static_cast<size_t>(qi) * kNumHeads) + static_cast<size_t>(h)) * kHeadDim + d] =
                    (static_cast<float>(nib) - 7.5f) * 0.25f + nd(rng);
            }
        }
    }
}
struct Out { std::vector<int32_t> idx; std::vector<float> sc; std::vector<int32_t> cnt; QueryStats st; };

Out run_batch(int32_t P, uint32_t spin_polls, const std::vector<float>& q, const std::vector<float>& w, int32_t num_queries,
              const uint8_t* keys, const Avx512BlockSummary* sums, int32_t n_rows, int32_t n_blocks, int32_t top_k, bool dyn_tau) {
    Avx512SidIndexer idx(P, kBlockSize, n_blocks, top_k, /*spin_wait=*/false, spin_polls);
    idx.set_dynamic_tau(dyn_tau);
    Out o;
    o.idx.assign(static_cast<size_t>(num_queries) * top_k, -1);
    o.sc.assign(static_cast<size_t>(num_queries) * top_k, 0.0f);
    o.cnt.assign(static_cast<size_t>(num_queries), -1);
    idx.query_topk_batch(q.data(), w.data(), num_queries, keys, sums, n_rows, n_blocks, top_k,
                         o.idx.data(), o.sc.data(), o.cnt.data(), &o.st, ScoreMode::ExactF32, /*enable_sid_skip=*/true);
    return o;
}

Out run_single(const std::vector<float>& q, const std::vector<float>& w, int32_t num_queries,
               const uint8_t* keys, const Avx512BlockSummary* sums, int32_t n_rows, int32_t n_blocks, int32_t top_k, bool dyn_tau) {
    Avx512SidIndexer idx(1, kBlockSize, n_blocks, top_k);
    idx.set_dynamic_tau(dyn_tau);
    Out o;
    o.idx.assign(static_cast<size_t>(num_queries) * top_k, -1);
    o.sc.assign(static_cast<size_t>(num_queries) * top_k, 0.0f);
    o.cnt.assign(static_cast<size_t>(num_queries), -1);
    for (int32_t qi = 0; qi < num_queries; ++qi) {
        QueryStats st;
        o.cnt[static_cast<size_t>(qi)] = idx.query_topk_single_layer(
            q.data() + static_cast<size_t>(qi) * kNumHeads * kHeadDim, w.data() + static_cast<size_t>(qi) * kNumHeads,
            keys, sums, n_rows, n_blocks, top_k,
            o.idx.data() + static_cast<size_t>(qi) * top_k, o.sc.data() + static_cast<size_t>(qi) * top_k, &st,
            ScoreMode::ExactF32, /*enable_sid_skip=*/true);
        o.st.total_blocks += st.total_blocks; o.st.skipped_blocks += st.skipped_blocks; o.st.active_blocks += st.active_blocks;
        o.st.top_count += st.top_count; o.st.tokens_scored += st.tokens_scored; o.st.total_tokens += st.total_tokens;
    }
    return o;
}

// Compare two outputs for one query: counts equal, indices memcmp-equal, scores bit-equal while
// finite; once a non-finite score is met (NaN case) only the count and the finite prefix are compared.
// Compare two outputs for one query: counts equal, indices memcmp-equal, scores bit-equal while
// finite. NaN-scored tokens (NaN/Inf fp16 scales) compare "not better" than everything, so their final
// positions are schedule-dependent (pre-existing W46A property); compare the MULTISET of finite
// (idx, score bits) pairs instead of positions once a non-finite score is involved.
bool same_query(const Out& a, const Out& b, int32_t qi, int32_t top_k, const char** why) {
    *why = "";
    const int32_t ca = a.cnt[static_cast<size_t>(qi)], cb = b.cnt[static_cast<size_t>(qi)];
    if (ca != cb) { *why = "count"; return false; }
    bool finite_prefix = true;
    for (int32_t i = 0; i < ca; ++i) {
        const float x = a.sc[static_cast<size_t>(qi) * top_k + i], y = b.sc[static_cast<size_t>(qi) * top_k + i];
        if (!std::isfinite(x) || !std::isfinite(y)) { finite_prefix = false; break; }
        if (f32bits(x) != f32bits(y)) { *why = "score bits"; return false; }
    }
    if (finite_prefix) {
        if (std::memcmp(a.idx.data() + static_cast<size_t>(qi) * top_k, b.idx.data() + static_cast<size_t>(qi) * top_k,
                        static_cast<size_t>(ca) * sizeof(int32_t)) != 0) { *why = "indices"; return false; }
        return true;
    }
    std::vector<std::pair<int32_t, uint32_t>> fa, fb;
    for (int32_t i = 0; i < ca; ++i) {
        const float x = a.sc[static_cast<size_t>(qi) * top_k + i], y = b.sc[static_cast<size_t>(qi) * top_k + i];
        if (std::isfinite(x)) fa.emplace_back(a.idx[static_cast<size_t>(qi) * top_k + i], f32bits(x));
        if (std::isfinite(y)) fb.emplace_back(b.idx[static_cast<size_t>(qi) * top_k + i], f32bits(y));
    }
    std::sort(fa.begin(), fa.end());
    std::sort(fb.begin(), fb.end());
    if (fa != fb) { *why = "finite (idx,score) multiset"; return false; }
    return true;
}

int run_case(const char* name, int32_t n_rows, int32_t num_queries, int32_t top_k, bool dyn_tau, int row_mode, bool q_nonfinite) {
    std::printf("[case] %-30s rows=%8d q=%2d topk=%4d dyn_tau=%d rows_mode=%d q_nonfinite=%d\n",
                name, n_rows, num_queries, top_k, dyn_tau ? 1 : 0, row_mode, q_nonfinite ? 1 : 0);
    const int32_t n_blocks = (n_rows + kBlockSize - 1) / kBlockSize;
    AlignedBytes keys(static_cast<size_t>(n_rows) * kRowBytesI4);
    make_rows(keys.ptr, n_rows, 0xC0FFEEu + static_cast<uint64_t>(n_rows), row_mode);
    std::vector<Avx512BlockSummary> sums(static_cast<size_t>(n_blocks));
    build_all_block_summaries_i4(keys.ptr, n_rows, kBlockSize, sums.data());
    std::vector<float> q, w;
    make_queries(q, w, num_queries, 0xBEEFu + static_cast<uint64_t>(num_queries), q_nonfinite);

    const Out p16  = run_batch(16, /*spin_polls=*/0,   q, w, num_queries, keys.ptr, sums.data(), n_rows, n_blocks, top_k, dyn_tau);
    const Out p16b = run_batch(16, /*spin_polls=*/256, q, w, num_queries, keys.ptr, sums.data(), n_rows, n_blocks, top_k, dyn_tau);
    const Out p1   = run_batch(1,  /*spin_polls=*/0,   q, w, num_queries, keys.ptr, sums.data(), n_rows, n_blocks, top_k, dyn_tau);
    const Out sgl  = run_single(q, w, num_queries, keys.ptr, sums.data(), n_rows, n_blocks, top_k, dyn_tau);

    bool ok = true;
    for (int32_t qi = 0; qi < num_queries; ++qi) {
        const int32_t c16 = p16.cnt[static_cast<size_t>(qi)];
        const int32_t expect = std::min(top_k, n_rows);
        if (c16 != expect) { ok = false; check(false, "%s q=%d count %d != min(top_k, seq_len)=%d", name, qi, c16, expect); }
        const char* why = "";
        if (!same_query(p16, p1, qi, top_k, &why))   { ok = false; check(false, "%s q=%d P16 vs P1 differs (%s)", name, qi, why); }
        if (!same_query(p16, sgl, qi, top_k, &why))  { ok = false; check(false, "%s q=%d P16 vs per-row differs (%s)", name, qi, why); }
        if (!same_query(p16, p16b, qi, top_k, &why)) { ok = false; check(false, "%s q=%d two P16 runs differ (%s)", name, qi, why); }
        if (ok) { ++g_pass; }
    }
    // Deterministic statistics: block accounting is schedule-free. Token counts are only
    // schedule-free with dyn_tau off (with it on, Stage-2 skips depend on the tau-raising schedule).
    check(p16.st.total_blocks == p1.st.total_blocks && p16.st.total_blocks == sgl.st.total_blocks, "%s total_blocks differ", name);
    check(p16.st.skipped_blocks == p1.st.skipped_blocks, "%s skipped_blocks differ P16 vs P1 (%d vs %d)", name, p16.st.skipped_blocks, p1.st.skipped_blocks);
    check(p16.st.top_count == p1.st.top_count && p16.st.top_count == sgl.st.top_count, "%s top_count differ", name);
    check(p16b.st.skipped_blocks == p16.st.skipped_blocks, "%s skipped_blocks not reproducible across two P16 runs", name);
    if (!dyn_tau) {
        check(p16.st.tokens_scored == p1.st.tokens_scored, "%s tokens_scored differ P16 vs P1 (%lld vs %lld)",
              name, static_cast<long long>(p16.st.tokens_scored), static_cast<long long>(p1.st.tokens_scored));
    }
    std::printf("  %s  cnt/q=%d static-skip-ratio=%.3f tokens_scored=%lld\n", ok ? "PASS" : "FAIL",
                p16.cnt[0], p16.st.block_skip_ratio(), static_cast<long long>(p16.st.tokens_scored));
    return ok ? 0 : 1;
}


// ---- W49: superblock (Stage-0) drivers ----------------------------------------------------------------
Out run_cfg(int32_t P, uint32_t spin_polls, bool super_on, const std::vector<float>& q, const std::vector<float>& w,
            int32_t num_queries, const uint8_t* keys, const Avx512BlockSummary* sums, int32_t n_rows, int32_t n_blocks,
            int32_t top_k, bool dyn_tau, bool flat) {
    Avx512SidIndexer idx(P, kBlockSize, n_blocks, top_k, /*spin_wait=*/false, spin_polls);
    idx.set_dynamic_tau(dyn_tau);
    idx.set_superblocks(super_on);
    Out o;
    o.idx.assign(static_cast<size_t>(num_queries) * top_k, -1);
    o.sc.assign(static_cast<size_t>(num_queries) * top_k, 0.0f);
    o.cnt.assign(static_cast<size_t>(num_queries), -1);
    idx.query_topk_batch(q.data(), w.data(), num_queries, keys, flat ? nullptr : sums, n_rows, flat ? 0 : n_blocks, top_k,
                         o.idx.data(), o.sc.data(), o.cnt.data(), &o.st, ScoreMode::ExactF32, /*enable_sid_skip=*/!flat);
    return o;
}

struct W49Data {
    AlignedBytes keys;
    std::vector<Avx512BlockSummary> sums;
    std::vector<float> q, w;
    int32_t n_rows = 0, n_blocks = 0, num_queries = 0;
    bool clustered = false;
};
void w49_fill(W49Data& d, int32_t n_rows, int32_t num_queries, bool clustered, uint64_t seed, int block_amp = 1) {
    d.n_rows = n_rows; d.num_queries = num_queries; d.clustered = clustered;
    d.n_blocks = (n_rows + kBlockSize - 1) / kBlockSize;
    d.keys.allocate(static_cast<size_t>(n_rows) * kRowBytesI4);
    if (clustered) make_rows_clustered(d.keys.ptr, n_rows, seed, block_amp);
    else           make_rows(d.keys.ptr, n_rows, seed, 0);
    d.sums.assign(static_cast<size_t>(d.n_blocks), Avx512BlockSummary{});
    build_all_block_summaries_i4(d.keys.ptr, n_rows, kBlockSize, d.sums.data());
    if (clustered) make_queries_clustered(d.q, d.w, num_queries, d.keys.ptr, n_rows, seed + 1);
    else           make_queries(d.q, d.w, num_queries, seed + 1, false);
}
void w49_rebuild_blocks(W49Data& d, int32_t b0, int32_t b1) {     // engine-style incremental rebuild
    for (int32_t b = b0; b < b1; ++b) build_block_summary_i4(d.keys.ptr, d.n_rows, b, kBlockSize, d.sums[static_cast<size_t>(b)]);
}

// Exact 0-FN parity: superblock path (P=16 default, P=16 hybrid spin, P=1 inline) == flat scan (no
// summaries, no screening) and == legacy W46A path (superblocks off). Bit-exact indices + score bits.
int run_super_parity(const char* name, int32_t n_rows, int32_t num_queries, int32_t top_k, bool clustered) {
    std::printf("[w49-parity] %-26s rows=%8d q=%2d topk=%4d data=%s\n", name, n_rows, num_queries, top_k, clustered ? "clustered" : "random");
    W49Data d;
    w49_fill(d, n_rows, num_queries, clustered, 0x5F491u + static_cast<uint64_t>(n_rows));
    const Out flat = run_cfg(1, 0, false, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, /*flat=*/true);
    const Out off  = run_cfg(16, 0, false, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);
    const Out on   = run_cfg(16, 0, true,  d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);
    const Out onb  = run_cfg(16, 256, true, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);
    const Out on1  = run_cfg(1, 0, true,  d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);
    bool ok = true;
    for (int32_t qi = 0; qi < num_queries; ++qi) {
        const char* why = "";
        if (on.cnt[static_cast<size_t>(qi)] != std::min(top_k, n_rows)) { ok = false; check(false, "%s q=%d count %d", name, qi, on.cnt[static_cast<size_t>(qi)]); }
        if (!same_query(on, flat, qi, top_k, &why))  { ok = false; check(false, "%s q=%d super vs FLAT SCAN differs (%s)", name, qi, why); }
        if (!same_query(on, off, qi, top_k, &why))   { ok = false; check(false, "%s q=%d super vs legacy differs (%s)", name, qi, why); }
        if (!same_query(on, onb, qi, top_k, &why))   { ok = false; check(false, "%s q=%d super P16 park vs spin differs (%s)", name, qi, why); }
        if (!same_query(on, on1, qi, top_k, &why))   { ok = false; check(false, "%s q=%d super P16 vs P1 differs (%s)", name, qi, why); }
        if (ok) ++g_pass;
    }
    std::printf("  %s  super_skipped=%d (%.1f%% of %d blocks) legacy_skipped=%d tokens_scored super=%lld legacy=%lld flat=%lld\n",
                ok ? "PASS" : "FAIL", on.st.super_skipped_blocks,
                d.n_blocks > 0 ? 100.0 * on.st.super_skipped_blocks / d.n_blocks : 0.0, d.n_blocks,
                off.st.skipped_blocks, static_cast<long long>(on.st.tokens_scored), static_cast<long long>(off.st.tokens_scored),
                static_cast<long long>(flat.st.tokens_scored));
    return ok ? 0 : 1;
}

// Consistency protocol on clustered data (screening is active, so a stale superblock WOULD produce false
// negatives): builder-written updates, engine-style direct tail writes after a rollback, regrowth with new
// content, an external rewrite that bypasses the builder, and array reallocation. Every query must equal
// the flat scan of the CURRENT keys.
int run_super_protocol() {
    std::printf("[w49-protocol] builder/rollback/rewrite/realloc consistency (clustered 262K, q=4)\n");
    W49Data d;
    w49_fill(d, 1024 * 256 + 37, 4, /*clustered=*/true, 0x9E7u);
    int fails = 0;
    auto verify = [&](const char* step, int32_t n_rows) {
        const int32_t nb = (n_rows + kBlockSize - 1) / kBlockSize;
        const Out flat = run_cfg(1, 0, false, d.q, d.w, d.num_queries, d.keys.ptr, d.sums.data(), n_rows, nb, 2048, true, /*flat=*/true);
        const Out on   = run_cfg(16, 0, true,  d.q, d.w, d.num_queries, d.keys.ptr, d.sums.data(), n_rows, nb, 2048, true, false);
        bool ok = true;
        for (int32_t qi = 0; qi < d.num_queries; ++qi) {
            const char* why = "";
            if (!same_query(on, flat, qi, 2048, &why)) { ok = false; check(false, "protocol %s q=%d differs from flat (%s)", step, qi, why); }
        }
        if (ok) ++g_pass;
        std::printf("  %s  %-34s rows=%8d super_skipped=%4d/%d\n", ok ? "PASS" : "FAIL", step, n_rows, on.st.super_skipped_blocks, nb);
        fails += ok ? 0 : 1;
    };
    verify("cold (build_all)", d.n_rows);
    // 1. decode-style appends/updates: rewrite rows of blocks 900..1003, rebuild those blocks via the builder
    {
        const int32_t r0 = 900 * 256, r1 = 1004 * 256;
        std::mt19937 rng(777u);
        for (int32_t j = r0; j < r1; ++j) {
            uint8_t* row = d.keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
            for (int i = 0; i < kPackedBytes; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        w49_rebuild_blocks(d, 900, 1004);
        verify("builder update blocks 900..1003", d.n_rows);
    }
    // 2. rollback to 900 blocks + 37 tokens; the engine writes the new tail's valid_count/flags directly
    {
        Avx512BlockSummary& tail = d.sums[900];
        tail.valid_count = 37;
        tail.flags = kFlagMutableTail;
        verify("rollback 901 blocks + direct tail", 900 * 256 + 37);
    }
    // 3. regrow with different content in blocks 900..1023 (builder) back to the full length
    {
        std::mt19937 rng(778u);
        for (int32_t j = 900 * 256; j < d.n_rows; ++j) {
            uint8_t* row = d.keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
            for (int i = 0; i < kPackedBytes; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        w49_rebuild_blocks(d, 900, 1024);
        verify("regrow blocks 900..1023 (new content)", d.n_rows);
    }
    // 4. external rewrite bypassing the builder: blocks 100..200 become copies of blocks 300..400 (keys AND summaries)
    {
        std::memcpy(d.keys.ptr + static_cast<size_t>(100) * 256 * kRowBytesI4, d.keys.ptr + static_cast<size_t>(300) * 256 * kRowBytesI4,
                    static_cast<size_t>(100) * 256 * kRowBytesI4);
        std::memcpy(d.sums.data() + 100, d.sums.data() + 300, static_cast<size_t>(100) * sizeof(Avx512BlockSummary));
        verify("external rewrite (no builder)", d.n_rows);
    }
    // 5. array reallocation (same address if the allocator reuses it) + full rebuild with new keys
    {
        Avx512BlockSummary* old = d.sums.data();
        std::vector<Avx512BlockSummary> fresh;
        fresh.assign(static_cast<size_t>(d.n_blocks), Avx512BlockSummary{});
        d.sums.swap(fresh);
        fresh.clear(); fresh.shrink_to_fit();          // release the old array so the allocator may reuse it
        std::mt19937 rng(779u);
        for (int32_t j = 0; j < d.n_rows; ++j) {
            uint8_t* row = d.keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
            for (int i = 0; i < kPackedBytes; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        build_all_block_summaries_i4(d.keys.ptr, d.n_rows, kBlockSize, d.sums.data());
        std::printf("  (summary array %s the previous address)\n", d.sums.data() == old ? "REUSED" : "moved from");
        verify("realloc + full rebuild", d.n_rows);
    }
    return fails;
}

// Speed: ms/query before (superblocks off) vs after (on), P=16 and P=1, plus the spin/park audit and the
// CCD0 pinning readout. Bit-exactness against the flat scan is asserted for every configuration.
int run_super_speed(int32_t n_rows, int32_t num_queries, int32_t top_k, bool clustered, int block_amp) {
    W49Data d;
    const auto t0 = std::chrono::steady_clock::now();
    w49_fill(d, n_rows, num_queries, clustered, 0x5FED1u + static_cast<uint64_t>(n_rows), block_amp);
    const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const Out flat = run_cfg(1, 0, false, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, true);
    struct Cfg { int32_t P; uint32_t spin; bool super_on; const char* label; int reps; };
    const Cfg cfgs[] = {
        {16, 0, false, "P16 legacy (W46A, park)", 3},
        {16, 0, true,  "P16 SUPER    (park)", 3},
        {16, 2000, true, "P16 SUPER    (spin 2000)", 3},
        {16, 20000, true, "P16 SUPER    (spin 20000)", 3},
        {1, 0, false,  "P1  legacy", 1},
        {1, 0, true,   "P1  SUPER", 1},
    };
    double ms[sizeof(cfgs) / sizeof(cfgs[0])] = {};
    for (size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); ++c) {
        const Cfg& k = cfgs[c];
        run_cfg(k.P, k.spin, k.super_on, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);   // warm-up
        const auto ts = std::chrono::steady_clock::now();
        Out o;
        for (int r = 0; r < k.reps; ++r) o = run_cfg(k.P, k.spin, k.super_on, d.q, d.w, num_queries, d.keys.ptr, d.sums.data(), n_rows, d.n_blocks, top_k, true, false);
        ms[c] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / k.reps;
        bool exact = true;
        for (int32_t qi = 0; qi < num_queries; ++qi) { const char* why = ""; if (!same_query(o, flat, qi, top_k, &why)) exact = false; }
        std::printf("  %-30s %9.3f ms/query  super_skipped=%6d/%d (%5.1f%%)  skipped=%6d  tokens_scored=%lld  bit_exact_vs_flat=%d\n",
                    k.label, ms[c], o.st.super_skipped_blocks, d.n_blocks,
                    d.n_blocks > 0 ? 100.0 * o.st.super_skipped_blocks / d.n_blocks : 0.0, o.st.skipped_blocks,
                    static_cast<long long>(o.st.tokens_scored), exact ? 1 : 0);
        if (!exact) check(false, "speed config %s differs from flat scan", k.label);
    }
    std::printf("[w49-speed] rows=%d (%d blocks, %d superblocks) q=%d topk=%d data=%s build=%.3fs | P16 legacy %.3f -> super %.3f ms/query = %.2fx | P1 legacy %.3f -> super %.3f = %.2fx | flat(P1) scan included in P1 legacy\n",
                n_rows, d.n_blocks, (d.n_blocks + 15) / 16, num_queries, top_k, !clustered ? "random" : (block_amp == 0 ? "clustered0 (ideal hierarchy)" : "clustered (block amp 1)"), build_s,
                ms[0], ms[1], ms[0] / ms[1], ms[4], ms[5], ms[4] / ms[5]);
    const auto& info = hf::nemochonk::cpu_pin::vcache_ccd_info();
    std::printf("[w49-ccd0] NEFON_PIN_CCD0=%s  hetero_L3=%d  max_L3=%lld KiB  distinct_L3=%d  vcache_cpus=%zu  (main thread tid 0 never pins; workers 1..P-1 pin only when NEFON_PIN_CCD0=1)\n",
                hf::nemochonk::cpu_pin::pin_env_enabled() ? "1" : "0", info.hetero ? 1 : 0, info.max_l3_kib, info.distinct_l3_sizes, info.cpus.size());
    return g_fail == 0 ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
#if defined(__linux__) && defined(W49_DEBUG_SEGV)
    signal(SIGSEGV, [](int) { void* bt[32]; int n = backtrace(bt, 32); fprintf(stderr, "SIGSEGV backtrace:\n"); backtrace_symbols_fd(bt, n, 2); _exit(139); });
    signal(SIGBUS,  [](int) { void* bt[32]; int n = backtrace(bt, 32); fprintf(stderr, "SIGBUS backtrace:\n");  backtrace_symbols_fd(bt, n, 2); _exit(138); });
#endif
    std::printf("== test_avx512_batch_parallel_parity (W46A + W49 superblocks) ==\n");
    const int data_mode = (argc >= 6) ? (std::string(argv[5]) == "clustered" ? 1 : (std::string(argv[5]) == "clustered0" ? 2 : 0)) : 0;
    const bool clustered_arg = (data_mode != 0);
    const int block_amp = (data_mode == 2) ? 0 : 1;
    if (argc >= 5 && std::string(argv[1]) == "--speed") {
        const int fails = run_super_speed(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), clustered_arg, block_amp);
        std::printf("== %d passed, %d failed, %d case failures ==\n", g_pass, g_fail, fails);
        return (g_fail == 0 && fails == 0) ? 0 : 1;
    }
    if (argc >= 5 && std::string(argv[1]) == "--parity") {
        int fails = run_super_parity("w49-large", std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), clustered_arg);
        fails += run_super_protocol();
        std::printf("== %d passed, %d failed, %d case failures ==\n", g_pass, g_fail, fails);
        return (g_fail == 0 && fails == 0) ? 0 : 1;
    }
    int fails = 0;
    // 16K .. 1M tokens (64 .. 4096 blocks), partial last block (+37 rows), every group shape.
    struct Case { const char* name; int32_t rows; int32_t q; int32_t topk; bool dyn; int mode; bool qnf; };
    const Case cases[] = {
        {"16K_blocks64_q3",            64 * 256,          3, 2048, true,  0, false},
        {"16K_blocks64_q16",           64 * 256,         16, 2048, true,  0, false},
        {"65K_blocks256_q15",         256 * 256,         15, 2048, true,  0, false},
        {"65K_blocks256_q17_partial", 256 * 256,         17, 2048, true,  0, false},   // groups 16 + 1 (mg=1 group)
        {"262K_blocks1024_q16",      1024 * 256 + 37,    16, 2048, true,  0, false},   // partial last block (valid_c < 256)
        {"262K_q16_tau_off",         1024 * 256,         16, 2048, false, 0, false},
        {"1M_blocks4096_q16",        4096 * 256,         16, 2048, true,  0, false},
        {"1M_blocks4096_q33",        4096 * 256,         33, 2048, true,  0, false},   // 16 + 16 + 1
        {"1M_q1_single_fallback",    4096 * 256,          1, 2048, true,  0, false},
        {"65K_ties_identical_rows",  256 * 256,          16, 2048, true,  1, false},   // exact ties: idx ASC
        {"65K_q16_topk_odd",         256 * 256,          16,  777, true,  0, false},   // non-power-of-two k
        {"65K_q16_topk_small",       256 * 256,          16,  100, true,  0, false},   // small k: partial_sort head = 32
        {"262K_q16_nonfinite_q",     1024 * 256,         16, 2048, true,  0, true },   // NaN/Inf query components
        {"262K_q16_nan_bounds",      1024 * 256,         16, 2048, true,  2, false},   // NaN/Inf fp16 scales
    };
    for (const Case& c : cases) fails += run_case(c.name, c.rows, c.q, c.topk, c.dyn, c.mode, c.qnf);
    // W49: superblock screen vs flat scan on clustered data (screening active) + consistency protocol.
    fails += run_super_parity("1M_clustered_q4", 1024 * 1024, 4, 2048, /*clustered=*/true);
    fails += run_super_protocol();
    std::printf("\n== %d passed, %d failed, %d case failures ==\n", g_pass, g_fail, fails);
    return (g_fail == 0 && fails == 0) ? 0 : 1;
}
