// Wave-77B Track 2: CPU-only proof (0% GPU) for
//   1. Live /api/config `nowait_bias` (RuntimeConfig + RuntimeConfigStore::validate_and_merge),
//   2. Opt-in NEFON_MULT_KV_SHADOW=1 token-repeat shadow telemetry (Multiplicity KV Step 1),
//   3. 0-FN CompactActiveSlabPlan for the 72 MiB single-shot VRAM idx slab (1M-2M rows),
//      chained end-to-end behind the real GskSidSlabPruner at 512K / 1M / 2M.
//
// Compile & run from the MegaSlot root (delete the /tmp binary afterward):
//   (same defines / -isystem ROCm include paths / -include hip_compat/cuda_runtime.h as the
//   nefon_core build.ninja rule for nemochonk_http_server.cpp, plus)
//   g++ -std=gnu++20 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Inefon/include nefon/tests/test_w77b_live_nowait_multkv_cpu.cpp -o /tmp/test_w77b
//   and run /tmp/test_w77b from the MegaSlot root (it reads nefon/csrc/.../nemochonk_http_server.cpp).

#include "nemochonk_http_server.hpp"
#include "nemochonk_gsk_slab_plan.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace idx = hf::nemochonk::avx512_idx;
namespace gsk = hf::nemochonk::gsk;
namespace mkv = hf::nemochonk::mult_kv;
using hf::nemochonk::RuntimeConfig;
using hf::nemochonk::RuntimeConfigStore;

// ---------------------------------------------------------------------------
// Global allocation counter: proves the disabled telemetry path allocates nothing.
// ---------------------------------------------------------------------------
static std::atomic<uint64_t> g_allocs{0};
static void* counted_alloc(std::size_t n, std::size_t align) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (align > 1) {
        const std::size_t m = align - 1;
        return std::aligned_alloc(align, ((n ? n : 1) + m) & ~m);
    }
    return std::malloc(n ? n : 1);
}
void* operator new(std::size_t n) { return counted_alloc(n, 1); }
void* operator new[](std::size_t n) { return counted_alloc(n, 1); }
void* operator new(std::size_t n, std::align_val_t a) { return counted_alloc(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return counted_alloc(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

// ---------------------------------------------------------------------------
static uint64_t g_checks = 0, g_fails = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fails;                                                           \
            std::printf("CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

// Mirror of the static helper at nemochonk_http_server.cpp:112 (not exported).
static float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) return it->get<float>();
    return def;
}

// ===========================================================================
// Part A: live /api/config nowait_bias
// ===========================================================================
static int run_validate(const RuntimeConfig& cur, const nlohmann::json& p,
                        RuntimeConfig& out, std::string& err) {
    bool lora = false, spill = false;
    return RuntimeConfigStore::validate_and_merge(cur, p, {}, out, err, lora, spill);
}

static void test_live_nowait_bias() {
    std::printf("[RUN] A. live nowait_bias: round-trip, [0,10] bounds, NaN/inf, precedence\n");

    // A1: boot default 0.0 and the key is exposed by GET /api/config (to_json).
    RuntimeConfig cur;
    CHECK(cur.nowait_bias == 0.0f);
    const nlohmann::json j0 = cur.to_json();
    CHECK(j0.contains("nowait_bias") && j0["nowait_bias"].is_number());
    CHECK(j0["nowait_bias"].get<float>() == 0.0f);

    // A2: POST /api/config {"nowait_bias": 2.5} -> store -> GET round-trip; siblings untouched.
    RuntimeConfigStore store(cur);
    {
        RuntimeConfig out;
        std::string err;
        CHECK(run_validate(*store.load(), nlohmann::json{{"nowait_bias", 2.5}}, out, err) == 200);
        CHECK(err.empty());
        CHECK(out.nowait_bias == 2.5f);
        store.store(std::move(out));
        const auto snap = store.load();
        CHECK(snap->gen == cur.gen + 1);
        const nlohmann::json j = snap->to_json();
        CHECK(j["nowait_bias"].get<double>() == 2.5);
        CHECK(j["think_budget"] == cur.think_budget);
        CHECK(j["default_effort"] == cur.default_effort);
        cur = *snap;   // live value now 2.5
    }

    // A3: in-range accepted (0.0 and 10.0 inclusive); out-of-range rejected, `out` untouched.
    for (double v : {0.0, 10.0, 0.5, 9.999, 1e-3}) {
        RuntimeConfig out;
        std::string err;
        CHECK(run_validate(cur, nlohmann::json{{"nowait_bias", v}}, out, err) == 200);
        CHECK(err.empty());
        CHECK(out.nowait_bias == static_cast<float>(v));
    }
    auto expect_reject = [&](const nlohmann::json& p) {
        RuntimeConfig out;
        std::string err;
        const int st = run_validate(cur, p, out, err);
        CHECK(st == 400);
        CHECK(err.find("'nowait_bias'") != std::string::npos);
        CHECK(out.nowait_bias == cur.nowait_bias);   // rejected patch never leaks into `out`
        CHECK(std::isfinite(out.nowait_bias));
    };
    for (double v : {-0.5, -1.0, 10.0001, 1e9, 1e300}) {
        expect_reject(nlohmann::json{{"nowait_bias", v}});
    }

    // A4: non-numbers rejected (string / null / bool / array / object).
    for (const auto& v : {nlohmann::json("2.5"), nlohmann::json(nullptr), nlohmann::json(true),
                          nlohmann::json::array({1, 2}), nlohmann::json{{"v", 1}}}) {
        expect_reject(nlohmann::json{{"nowait_bias", v}});
    }

    // A5: NaN / +-inf (float and double payloads) rejected even though is_number() is true.
    {
        const nlohmann::json specials[] = {
            nlohmann::json(std::numeric_limits<double>::quiet_NaN()),
            nlohmann::json(std::numeric_limits<float>::quiet_NaN()),
            nlohmann::json(std::numeric_limits<double>::infinity()),
            nlohmann::json(-std::numeric_limits<double>::infinity()),
            nlohmann::json(std::numeric_limits<float>::infinity())};
        for (const auto& v : specials) {
            CHECK(v.is_number());   // proves the finite check (not the type check) is what rejects
            expect_reject(nlohmann::json{{"nowait_bias", v}});
        }
        // Text path: JSON has no NaN literal; an overflowing literal either fails json::parse
        // (handler -> 400 "Invalid JSON") or parses to inf and is rejected here.
        try {
            const nlohmann::json big = nlohmann::json::parse("{\"nowait_bias\":1e999}");
            expect_reject(big);
        } catch (const std::exception&) {
            CHECK(true);   // parse-time rejection (handler answers 400 Invalid JSON)
        }
    }

    // A6: a patch without nowait_bias keeps the live value; sibling validation is intact.
    {
        RuntimeConfig out;
        std::string err;
        CHECK(run_validate(cur, nlohmann::json{{"turbo", 1}}, out, err) == 200);
        CHECK(out.nowait_bias == 2.5f);
        CHECK(run_validate(cur, nlohmann::json{{"turbo", 7}}, out, err) == 400);                         // pre-existing rule
        CHECK(run_validate(cur, nlohmann::json{{"turbo", 1}, {"nowait_bias", 99.0}}, out, err) == 400);  // new rule
        CHECK(run_validate(cur, nlohmann::json{{"evict", false}, {"nowait_bias", 0.25}}, out, err) == 200);
        CHECK(out.nowait_bias == 0.25f && !out.evict);
    }

    // A8: per-request precedence, i.e. the exact handler expression at :9809 / :10559:
    //       params.nowait_bias = max(0, json_float_or(body, "nowait_bias", req_rc->nowait_bias))
    const RuntimeConfig live = *store.load();   // 2.5 live while the boot-only cfg_.nowait_bias is 0
    const float boot_only = hf::ServerConfig{}.nowait_bias;
    auto resolve = [&](const nlohmann::json& body) {
        return std::max(0.0f, json_float_or(body, "nowait_bias", live.nowait_bias));
    };
    CHECK(boot_only == 0.0f);
    CHECK(resolve(nlohmann::json::object()) == 2.5f);                 // live default flows (old code: boot_only)
    CHECK(resolve(nlohmann::json::object()) != boot_only);
    CHECK(resolve(nlohmann::json{{"nowait_bias", 7.0}}) == 7.0f);     // explicit per-request override wins
    CHECK(resolve(nlohmann::json{{"nowait_bias", 7.0f}}) != live.nowait_bias);
    CHECK(resolve(nlohmann::json{{"nowait_bias", -3.0}}) == 0.0f);    // per-request semantics unchanged
    CHECK(resolve(nlohmann::json{{"nowait_bias", "7"}}) == 2.5f);     // non-number -> live default
    CHECK(resolve(nlohmann::json{{"nowait_bias", nullptr}}) == 2.5f);
    // A later live patch changes the default without restart.
    {
        RuntimeConfig out;
        std::string err;
        CHECK(run_validate(live, nlohmann::json{{"nowait_bias", 0.25}}, out, err) == 200);
        CHECK(json_float_or(nlohmann::json::object(), "nowait_bias", out.nowait_bias) == 0.25f);
        CHECK(run_validate(live, nlohmann::json{{"nowait_bias", 10.0}}, out, err) == 200);
        CHECK(out.nowait_bias == 10.0f);
    }
}

// ===========================================================================
// Part B: NEFON_MULT_KV_SHADOW token-repeat shadow telemetry
// ===========================================================================
struct Oracle {
    uint64_t candidates = 0;
    uint64_t spans = 0;
};

// O(n^2 m) brute-force reference for "token t has a strictly earlier identical m-token context".
static Oracle oracle_repeat(const std::vector<int64_t>& ids, uint32_t m) {
    Oracle o;
    bool in_span = false;
    for (size_t t = m; t < ids.size(); ++t) {
        bool hit = false;
        for (size_t c = 0; c + m < t && !hit; ++c) {   // window [c, c + m) with c + m < t, i.e. strictly earlier
            hit = std::equal(ids.begin() + static_cast<std::ptrdiff_t>(c),
                             ids.begin() + static_cast<std::ptrdiff_t>(c + m),
                             ids.begin() + static_cast<std::ptrdiff_t>(t - m));
        }
        if (hit) {
            ++o.candidates;
            if (!in_span) ++o.spans;
            in_span = true;
        } else {
            in_span = false;
        }
    }
    return o;
}

static void test_mult_kv_shadow() {
    std::printf("[RUN] B. mult_kv_shadow: env flag, disabled no-op (0 allocs), match_len>=16 accounting\n");

    // B1: env flag parser (NEFON_MULT_KV_SHADOW, default OFF).
    CHECK(!hf::nemochonk::mult_kv_shadow_env_enabled(nullptr));
    for (const char* s : {"", "0", "off", "false", "no", "00", "1x", "x1"}) {
        CHECK(!hf::nemochonk::mult_kv_shadow_env_enabled(s));
    }
    for (const char* s : {"1", "true", "TRUE", "on", "ON", "Yes", "yes"}) {
        CHECK(hf::nemochonk::mult_kv_shadow_env_enabled(s));
    }
    CHECK(mkv::kDefaultMinMatchLen == 16u);

    // B2: disabled = no-op. The server gates every touch on enabled(); prove the gated pattern
    //     performs zero allocations and leaves the counters untouched.
    std::vector<int64_t> ids(5000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>(i % 97);
    {
        hf::nemochonk::MultKvShadowTelemetry off(false);
        CHECK(!off.enabled());
        CHECK(off.candidates() == 0 && off.tokens() == 0);
        const uint64_t before = g_allocs.load();
        if (off.enabled()) {   // exactly the guard used in run_generation_impl / run_cohort_batch
            (void)off.record(ids.data(), ids.size(), 100);
        }
        CHECK(g_allocs.load() == before);
        CHECK(off.candidates() == 0 && off.tokens() == 0);
    }

    // B3: accounting. Exact hand-computed cases first.
    {
        // Hand-computed cases (each also cross-checked against the brute-force oracle).
        std::vector<int64_t> a(16);
        for (int i = 0; i < 16; ++i) a[i] = 100 + i;
        auto r = hf::nemochonk::count_mult_kv_shadow_candidates(a.data(), a.size(), 0, 16);
        CHECK(r.prompt_tokens == 16 && r.repeat_candidates == 0 && r.repeat_spans == 0);   // no earlier context
        std::vector<int64_t> aa = a;
        aa.insert(aa.end(), a.begin(), a.end());   // A + A (32): the 2nd copy's contexts are rotations never seen before
        r = hf::nemochonk::count_mult_kv_shadow_candidates(aa.data(), aa.size(), 0, 16);
        CHECK(r.prompt_tokens == 32 && r.repeat_candidates == 0 && r.repeat_spans == 0 && r.est_kv_reduction == 0.0);
        aa.insert(aa.end(), a.begin(), a.end());   // A + A + A (48): tokens 32..47 all have a prior 16-context
        r = hf::nemochonk::count_mult_kv_shadow_candidates(aa.data(), aa.size(), 0, 16);
        CHECK(r.repeat_candidates == 16 && r.repeat_spans == 1);
        CHECK(r.est_kv_reduction == 16.0 / 48.0);
        {
            const Oracle o = oracle_repeat(aa, 16);
            CHECK(o.candidates == 16 && o.spans == 1);
        }
        std::vector<int64_t> same(100, 7);        // constant run: tokens 17..99 all recur
        r = hf::nemochonk::count_mult_kv_shadow_candidates(same.data(), same.size(), 0, 16);
        CHECK(r.repeat_candidates == 83 && r.repeat_spans == 1);
        // X + X with X = 100 distinct tokens (200): tokens 116..199 recur (84), one span.
        std::vector<int64_t> x(100);
        for (int i = 0; i < 100; ++i) x[i] = 1000 + i;
        std::vector<int64_t> xx = x;
        xx.insert(xx.end(), x.begin(), x.end());
        r = hf::nemochonk::count_mult_kv_shadow_candidates(xx.data(), xx.size(), 0, 16);
        CHECK(r.repeat_candidates == 84 && r.repeat_spans == 1);
        CHECK(oracle_repeat(xx, 16).candidates == 84);
        // match_len boundary: s = A + A[0..15) + {7} has a 15-token repeat at the tail but no 16-token one.
        std::vector<int64_t> s(a.begin(), a.end());
        s.insert(s.end(), a.begin(), a.begin() + 15);
        s.push_back(7);
        CHECK(s.size() == 32);
        CHECK(hf::nemochonk::count_mult_kv_shadow_candidates(s.data(), s.size(), 0, 15).repeat_candidates == 1);
        CHECK(hf::nemochonk::count_mult_kv_shadow_candidates(s.data(), s.size(), 0, 16).repeat_candidates == 0);
        CHECK(oracle_repeat(s, 15).candidates == 1 && oracle_repeat(s, 16).candidates == 0);
        // Degenerate inputs: null, m == 0, n <= m, prefix_hit clamps to n.
        r = hf::nemochonk::count_mult_kv_shadow_candidates(nullptr, 100, 10, 16);
        CHECK(r.prompt_tokens == 100 && r.prefix_hit_tokens == 10 && r.repeat_candidates == 0);
        r = hf::nemochonk::count_mult_kv_shadow_candidates(aa.data(), aa.size(), 0, 0);
        CHECK(r.repeat_candidates == 0);
        r = hf::nemochonk::count_mult_kv_shadow_candidates(a.data(), a.size(), 0, 16);
        CHECK(r.repeat_candidates == 0);
        r = hf::nemochonk::count_mult_kv_shadow_candidates(aa.data(), aa.size(), 5000, 16);
        CHECK(r.prefix_hit_tokens == aa.size());
        r = hf::nemochonk::count_mult_kv_shadow_candidates(nullptr, 0, 3, 16);
        CHECK(r.prompt_tokens == 0 && r.prefix_hit_tokens == 0 && r.est_kv_reduction == 0.0);
    }

    // B4: randomized vs oracle (small alphabet -> many repeats; m in {1,2,3,4,16}).
    {
        std::mt19937_64 rng(0x77B5A0D0ULL);
        for (int trial = 0; trial < 150; ++trial) {
            const size_t n = 1 + (rng() % 400);
            const int alpha = 1 + static_cast<int>(rng() % 6);
            std::vector<int64_t> v(n);
            for (auto& x : v) x = static_cast<int64_t>(rng() % static_cast<uint64_t>(alpha));
            for (uint32_t m : {1u, 2u, 3u, 4u, 16u}) {
                const auto r = hf::nemochonk::count_mult_kv_shadow_candidates(v.data(), v.size(), 0, m);
                const Oracle o = oracle_repeat(v, m);
                CHECK(r.repeat_candidates == o.candidates);
                CHECK(r.repeat_spans == o.spans);
                CHECK(r.est_kv_reduction == static_cast<double>(o.candidates) / static_cast<double>(n));
            }
        }
    }

    // B5: enabled telemetry accumulates across requests; config match_len_min is honoured.
    {
        hf::nemochonk::MultKvShadowTelemetry on(true);
        CHECK(on.enabled());
        CHECK(on.match_len_min() == 16u);   // MultiplicityShadowConfig{} default (kDefaultMinMatchLen)
        const auto r1 = on.record(ids.data(), ids.size(), 100);
        const auto r2 = on.record(ids.data(), ids.size(), 0);
        CHECK(r1.repeat_candidates == r2.repeat_candidates);
        CHECK(r1.prefix_hit_tokens == 100 && r2.prefix_hit_tokens == 0);
        CHECK(on.candidates() == 2 * r1.repeat_candidates);
        CHECK(on.tokens() == 2 * ids.size());
        mkv::MultiplicityShadowConfig cfg;
        cfg.match_len_min = 4;
        hf::nemochonk::MultKvShadowTelemetry on4(true, cfg);
        CHECK(on4.match_len_min() == 4u);
        CHECK(on4.record(ids.data(), ids.size(), 0).repeat_candidates ==
              hf::nemochonk::count_mult_kv_shadow_candidates(ids.data(), ids.size(), 0, 4).repeat_candidates);
    }

    // B6: /metrics snapshot carries the counters.
    {
        hf::nemochonk::NemoChonkMetricsSnapshot snap;
        CHECK(snap.mult_kv_shadow_candidates_total == 0 && snap.mult_kv_shadow_tokens_total == 0);
    }
}

// ===========================================================================
// Part C: CompactActiveSlabPlan
// ===========================================================================
static void verify_plan_invariants(const gsk::CompactActiveSlabPlan& p,
                                   const std::vector<uint8_t>& mask,
                                   uint32_t slab_rows, uint32_t total_rows, uint32_t max_rows,
                                   const char* tag) {
    CHECK(p.ok);
    if (!p.ok) {
        std::printf("  [%s] plan failed: %s\n", tag, p.error ? p.error : "?");
        return;
    }
    const uint32_t n_slabs = static_cast<uint32_t>(mask.size());
    if (!(p.slab_rows == slab_rows && p.n_slabs == n_slabs && p.max_shot_rows == max_rows)) {
        std::printf("  [%s] geom mismatch: slab_rows=%u/%u n_slabs=%u/%u max=%u/%u\n", tag,
                    p.slab_rows, slab_rows, p.n_slabs, n_slabs, p.max_shot_rows, max_rows);
    }
    CHECK(p.slab_rows == slab_rows && p.n_slabs == n_slabs && p.max_shot_rows == max_rows);
    if (p.total_rows != (total_rows ? total_rows : n_slabs * slab_rows)) {
        std::printf("  [%s] total_rows mismatch: %u vs %u (n_slabs=%u sr=%u)\n", tag, p.total_rows,
                    total_rows ? total_rows : n_slabs * slab_rows, n_slabs, slab_rows);
    }
    CHECK(p.total_rows == (total_rows ? total_rows : n_slabs * slab_rows));
    CHECK(p.shots == p.shot_table.size());

    // Reference active row set straight from the mask (tail-clamped).
    uint64_t exp_active = 0, exp_slabs = 0;
    for (uint32_t s = 0; s < n_slabs; ++s) {
        if (!mask[s]) continue;
        const uint64_t r0 = static_cast<uint64_t>(s) * slab_rows;
        if (r0 >= p.total_rows) continue;
        exp_active += std::min<uint64_t>(p.total_rows, r0 + slab_rows) - r0;
        ++exp_slabs;
    }
    CHECK(p.active_rows == exp_active);
    CHECK(p.slabs_active == exp_slabs);
    CHECK(p.compact_to_orig_row.size() == exp_active);
    CHECK(p.active_slab_ids.size() == exp_slabs);

    // Exact bijection compact_row -> orig_row: strictly increasing, every row inside an active slab,
    // and every active row present (strict monotonicity + count equality == bijection).
    for (size_t i = 0; i < p.compact_to_orig_row.size(); ++i) {
        const uint32_t row = p.compact_to_orig_row[i];
        if (i > 0) CHECK(row > p.compact_to_orig_row[i - 1]);
        CHECK(row < p.total_rows);
        CHECK(mask[row / slab_rows] != 0);
    }
    for (uint32_t id : p.active_slab_ids) CHECK(mask[id] != 0);
    for (size_t i = 1; i < p.active_slab_ids.size(); ++i) CHECK(p.active_slab_ids[i] > p.active_slab_ids[i - 1]);

    // Shots: minimal count, every shot but the last exactly full, each <= max, contiguous.
    CHECK(p.shots == (exp_active + max_rows - 1) / max_rows);
    for (uint32_t k = 0; k < p.shots; ++k) {
        const auto& s = p.shot_table[k];
        CHECK(s.rows == s.compact_end - s.compact_begin);
        CHECK(s.rows <= max_rows && s.rows > 0);
        if (k + 1 < p.shots) CHECK(s.rows == max_rows);
        if (k > 0) CHECK(s.compact_begin == p.shot_table[k - 1].compact_end);
    }
    if (p.shots > 0) CHECK(p.shot_table.back().compact_end == exp_active);

    // Ranges: ascending, slab-aligned starts, tile the compact space exactly; chunk rows are whole
    // slabs except the single final tail chunk; dst_row/shot_idx consistent with the shot table.
    uint64_t covered = 0;
    uint32_t prev_src_end = 0;
    for (size_t i = 0; i < p.ranges.size(); ++i) {
        const auto& r = p.ranges[i];
        CHECK(r.src_row == r.slab_begin * slab_rows);
        CHECK(r.row_count > 0);
        CHECK(r.src_row + r.row_count <= p.total_rows);
        CHECK(r.src_row >= prev_src_end);          // pruned slabs between runs are skipped, never staged
        prev_src_end = r.src_row + r.row_count;
        CHECK(r.row_count % slab_rows == 0 || r.src_row + r.row_count == p.total_rows);   // tail clamp only at the end
        for (uint32_t k = 0; k < r.row_count; ++k) {
            CHECK(p.compact_to_orig_row[covered + k] == r.src_row + k);   // exact compact_row -> orig_row
        }
        covered += r.row_count;
        CHECK(r.shot_idx < p.shots);
        const auto& shot = p.shot_table[r.shot_idx];
        CHECK(shot.compact_begin + r.dst_row + r.row_count <= shot.compact_end);
        if (i > 0) {
            const auto& pr = p.ranges[i - 1];
            if (pr.shot_idx == r.shot_idx) {
                CHECK(r.dst_row == pr.dst_row + pr.row_count);   // packed contiguously inside one shot
            } else {
                CHECK(r.shot_idx == pr.shot_idx + 1 && r.dst_row == 0);
                CHECK(p.shot_table[pr.shot_idx].compact_end - p.shot_table[pr.shot_idx].compact_begin == max_rows);
            }
        } else {
            CHECK(r.shot_idx == 0 && r.dst_row == 0);
        }
    }
    CHECK(covered == exp_active);
    // Ratios.
    CHECK(p.row_compaction_ratio() == (exp_active ? static_cast<double>(p.total_rows) / static_cast<double>(exp_active) : 0.0));
    CHECK(std::fabs(p.row_skip_ratio() - (p.total_rows ? 1.0 - static_cast<double>(exp_active) / static_cast<double>(p.total_rows) : 0.0)) < 1e-12);
}

static void test_compact_slab_plan() {
    std::printf("[RUN] C. CompactActiveSlabPlan: edges, random bijection, pruner chain 512K/1M/2M\n");
    const uint32_t R = gsk::kSlabRowsSmall;          // 4096
    const uint32_t MAX = gsk::kVramIdxSlabRows72MiB; // 1,048,576 rows = 72 MiB @ 72 B
    CHECK(MAX == 1048576u && MAX * gsk::kIdxRowBytesI4 == 72ull * 1024 * 1024);

    // C1: edge cases.
    {
        std::vector<uint8_t> none(256, 0);
        auto p = gsk::build_compact_slab_ranges(none.data(), 256, R, 0, MAX);
        CHECK(p.ok && p.shots == 0 && p.active_rows == 0 && p.ranges.empty() && p.compact_to_orig_row.empty());
        CHECK(p.total_rows == 256u * R);
        verify_plan_invariants(p, none, R, 0, MAX, "0-active");

        std::vector<uint8_t> all(256, 1);   // 1M all active -> exactly one full shot, one range
        p = gsk::build_compact_slab_ranges(all.data(), 256, R, 0, MAX);
        CHECK(p.ok && p.shots == 1 && p.active_rows == MAX && p.ranges.size() == 1);
        CHECK(p.ranges[0].row_count == MAX && p.ranges[0].dst_row == 0 && p.ranges[0].shot_idx == 0);
        CHECK(p.compact_to_orig_row[0] == 0 && p.compact_to_orig_row[MAX - 1] == MAX - 1);
        verify_plan_invariants(p, all, R, 0, MAX, "all-active-1M");

        std::vector<uint8_t> all2(512, 1);  // 2M all active -> two exact shots (clean split)
        p = gsk::build_compact_slab_ranges(all2.data(), 512, R, 0, MAX);
        CHECK(p.ok && p.shots == 2 && p.active_rows == 2u * MAX);
        CHECK(p.ranges.size() == 2 && p.ranges[0].row_count == MAX && p.ranges[1].row_count == MAX);
        CHECK(p.ranges[1].src_row == MAX && p.ranges[1].shot_idx == 1 && p.ranges[1].dst_row == 0);
        CHECK(p.compact_to_orig_row[MAX] == MAX);   // compact row MAX -> orig row MAX
        verify_plan_invariants(p, all2, R, 0, MAX, "all-active-2M");

        // 2M with slabs 0..255 and 300 active -> shot 0 full (slabs 0..255), shot 1 = slab 300 only.
        std::vector<uint8_t> m(512, 0);
        for (uint32_t s = 0; s <= 255; ++s) m[s] = 1;
        m[300] = 1;
        p = gsk::build_compact_slab_ranges(m.data(), 512, R, 0, MAX);
        CHECK(p.ok && p.shots == 2 && p.active_rows == MAX + R);
        CHECK(p.ranges.size() == 2 && p.ranges[0].row_count == MAX);
        CHECK(p.ranges[1].src_row == 300 * R && p.ranges[1].row_count == R && p.ranges[1].shot_idx == 1);
        CHECK(p.compact_to_orig_row[MAX] == 300 * R);
        verify_plan_invariants(p, m, R, 0, MAX, "2M-split");

        // The mission's case: only slabs 10..55 of 256 active at 1M -> one range, 46 slabs.
        std::vector<uint8_t> m1(256, 0);
        for (uint32_t s = 10; s <= 55; ++s) m1[s] = 1;
        p = gsk::build_compact_slab_ranges(m1.data(), 256, R, 0, MAX);
        CHECK(p.ok && p.shots == 1 && p.ranges.size() == 1);
        CHECK(p.ranges[0].src_row == 10 * R && p.ranges[0].row_count == 46 * R);
        CHECK(p.active_rows == 46 * R && p.slabs_active == 46);
        CHECK(std::fabs(p.row_compaction_ratio() - (256.0 / 46.0)) < 1e-12);
        verify_plan_invariants(p, m1, R, 0, MAX, "1M-10..55");

        // Non-multiple-of-4096 tail (670K = 686,080 = 167 slabs + 2048 rows), all active.
        const uint32_t tail_total = 167 * R + 2048;
        std::vector<uint8_t> mt(168, 1);
        p = gsk::build_compact_slab_ranges(mt.data(), 168, R, tail_total, MAX);
        CHECK(p.ok && p.shots == 1 && p.active_rows == tail_total);
        CHECK(p.ranges.size() == 1 && p.ranges[0].row_count == tail_total);
        CHECK(p.compact_to_orig_row.back() == tail_total - 1);
        verify_plan_invariants(p, mt, R, tail_total, MAX, "670K-tail");
        // Tail with only the last (partial) slab active.
        std::vector<uint8_t> mt2(168, 0);
        mt2[167] = 1;
        p = gsk::build_compact_slab_ranges(mt2.data(), 168, R, tail_total, MAX);
        CHECK(p.ok && p.shots == 1 && p.active_rows == 2048 && p.ranges[0].src_row == 167 * R);
        verify_plan_invariants(p, mt2, R, tail_total, MAX, "tail-only");
        // Mask longer than the real super-batch: slabs beyond total_rows stage nothing.
        std::vector<uint8_t> mt3(256, 0);
        mt3[0] = 1;
        mt3[255] = 1;
        p = gsk::build_compact_slab_ranges(mt3.data(), 256, R, 100, MAX);
        CHECK(p.ok && p.active_rows == 100 && p.slabs_active == 1 && p.active_slab_ids.size() == 1 && p.active_slab_ids[0] == 0);
        verify_plan_invariants(p, mt3, R, 100, MAX, "mask-longer-than-total");
        // Non-contiguous pattern {0, 2, 3, 255} -> three ranges (0), (2,3), (255).
        std::vector<uint8_t> nc(256, 0);
        nc[0] = nc[2] = nc[3] = nc[255] = 1;
        p = gsk::build_compact_slab_ranges(nc.data(), 256, R, 0, MAX);
        CHECK(p.ok && p.ranges.size() == 3 && p.shots == 1);
        CHECK(p.ranges[1].src_row == 2 * R && p.ranges[1].row_count == 2 * R && p.ranges[2].src_row == 255 * R);
        verify_plan_invariants(p, nc, R, 0, MAX, "non-contiguous");

        // Fail-closed inputs.
        CHECK(!gsk::build_compact_slab_ranges(nullptr, 256, R, 0, MAX).ok);
        CHECK(!gsk::build_compact_slab_ranges(all.data(), 256, 0, 0, MAX).ok);
        CHECK(!gsk::build_compact_slab_ranges(all.data(), 256, R, 0, 0).ok);
        CHECK(!gsk::build_compact_slab_ranges(all.data(), 256, R, 256u * R + 1, MAX).ok);   // mask too short
        CHECK(!gsk::build_compact_slab_ranges(all.data(), 256, R, 0, R / 2).ok);           // one slab must fit one shot
        CHECK(gsk::build_compact_slab_ranges(nullptr, 0, R, 0, MAX).ok);                   // empty grid is fine
        {
            const auto f = gsk::build_compact_slab_ranges(all.data(), 256, R, 256u * R + 1, MAX);
            CHECK(f.error != nullptr && !f.ok && f.compact_to_orig_row.empty() && f.ranges.empty());
        }
        // 8192-row slabs (kSlabRowsLarge) at 2M: 256 slabs -> two shots of 128 slabs.
        std::vector<uint8_t> big(256, 1);
        p = gsk::build_compact_slab_ranges(big.data(), 256, gsk::kSlabRowsLarge, 0, MAX);
        CHECK(p.ok && p.shots == 2 && p.active_rows == 2u * MAX && p.ranges.size() == 2);
        verify_plan_invariants(p, big, gsk::kSlabRowsLarge, 0, MAX, "8192-2M");
    }

    // C2: randomized invariants across densities, tails, slab sizes and shot capacities.
    {
        std::mt19937_64 rng(0xC0B9AC7ULL);
        for (int trial = 0; trial < 400; ++trial) {
            const uint32_t sr = (trial % 3 == 0) ? gsk::kSlabRowsSmall : ((trial % 3 == 1) ? gsk::kSlabRowsLarge : 512u);
            const uint32_t n_slabs = 1 + static_cast<uint32_t>(rng() % 600);
            const double dens = (trial % 5 == 0) ? 1.0 : (rng() % 100) / 100.0;
            std::vector<uint8_t> mask(n_slabs);
            for (auto& b : mask) b = ((rng() % 1000) < static_cast<uint64_t>(dens * 1000.0)) ? 1u : 0u;
            const bool with_tail = (trial % 2 == 0);
            const uint32_t total = static_cast<uint32_t>(static_cast<uint64_t>(n_slabs) * sr - (with_tail ? (rng() % sr) : 0u));
            const uint32_t mx = (trial % 4 == 0) ? MAX : (static_cast<uint32_t>(rng() % 8 + 1) * sr);
            const auto p = gsk::build_compact_slab_ranges(mask.data(), n_slabs, sr, total, mx);
            verify_plan_invariants(p, mask, sr, total, mx, "random");
            if (!p.ok) break;
        }
    }
}

// ---------------------------------------------------------------------------
// C3: real GskSidSlabPruner -> compaction -> exact-F32 top-k parity at 512K / 1M / 2M.
// ---------------------------------------------------------------------------
static void fill_unit_vec(std::mt19937_64& rng, float* dst, size_t n, float norm) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = nd(rng);
        sq += static_cast<double>(dst[i]) * static_cast<double>(dst[i]);
    }
    const float inv = (sq > 0.0) ? static_cast<float>(norm / std::sqrt(sq)) : 0.0f;
    for (size_t i = 0; i < n; ++i) dst[i] *= inv;
}

static void test_compact_pruner_chain(int32_t past_len, float rel_disp, const char* label) {
    std::mt19937_64 rng(0x77B51026ULL ^ static_cast<uint64_t>(past_len));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int32_t M = 64;                       // one 64-query subchunk
    const int32_t total = past_len + M;
    const int32_t top_k = 2048;
    const int32_t n_topics = std::max(32, std::min(256, past_len / 8192));
    const float center_norm = 8.0f;
    const float coord_std = (rel_disp * center_norm) / std::sqrt(static_cast<float>(idx::kHeadDim));
    std::printf("[RUN] C3 %s: past_len=%d M=%d topics=%d disp=%.2f\n", label, past_len, M, n_topics, rel_disp);

    std::vector<float> centers(static_cast<size_t>(n_topics) * idx::kHeadDim);
    for (int32_t c = 0; c < n_topics; ++c) {
        fill_unit_vec(rng, centers.data() + static_cast<size_t>(c) * idx::kHeadDim, idx::kHeadDim, center_norm);
    }
    // Keys: sink rows 0..511 (topic 0, scale 1.35) + per-topic 4096-row segment templates (topic
    // (j / 4096) % n_topics): the Wave-75 long-context recipe with per-row Gaussian noise.
    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    {
        float kv[idx::kHeadDim];
        std::vector<uint8_t> sink(static_cast<size_t>(512) * idx::kRowBytesI4);
        for (int32_t j = 0; j < 512; ++j) {
            for (int d = 0; d < idx::kHeadDim; ++d) kv[d] = centers[static_cast<size_t>(d)] * 1.35f + nd(rng) * coord_std;
            idx::pack_i4_row(kv, sink.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
        }
        std::vector<uint8_t> tmpl(static_cast<size_t>(n_topics) * 4096u * idx::kRowBytesI4);
        for (int32_t c = 0; c < n_topics; ++c) {
            const float* ctr = centers.data() + static_cast<size_t>(c) * idx::kHeadDim;
            for (int32_t j = 0; j < 4096; ++j) {
                for (int d = 0; d < idx::kHeadDim; ++d) kv[d] = ctr[d] + nd(rng) * coord_std;
                idx::pack_i4_row(kv, tmpl.data() + (static_cast<size_t>(c) * 4096u + static_cast<size_t>(j)) * idx::kRowBytesI4);
            }
        }
        for (int32_t j = 512; j < total; ++j) {
            const int32_t c = (j / 4096) % n_topics;
            const size_t off = (static_cast<size_t>(c) * 4096u + static_cast<size_t>(j % 4096)) * idx::kRowBytesI4;
            std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4, tmpl.data() + off, idx::kRowBytesI4);
        }
        std::memcpy(keys.data(), sink.data(), sink.size());
    }
    const int32_t nb = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());
    int32_t n_super = 0;
    const idx::Avx512BlockSummary* supers = idx::superblock_view(sums.data(), nb, n_super);
    CHECK(supers != nullptr && n_super > 0);

    // Queries: head 0 attends to the sink topic, the other heads to one local topic.
    const float q_coord_std = (0.15f * 0.14f * center_norm) / std::sqrt(static_cast<float>(idx::kHeadDim));
    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
    const int32_t primary = 1 + (3 % (n_topics - 1));
    for (int32_t m = 0; m < M; ++m) {
        const float* c_pri = centers.data() + static_cast<size_t>(primary) * idx::kHeadDim;
        for (int h = 0; h < idx::kNumHeads; ++h) {
            float* qh = q.data() + (static_cast<size_t>(m) * 4 + static_cast<size_t>(h)) * idx::kHeadDim;
            const float* ref = (h == 0) ? centers.data() : c_pri;
            for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ref[d] * 0.14f + nd(rng) * q_coord_std;
            w[static_cast<size_t>(m) * 4 + static_cast<size_t>(h)] = (h == 3) ? -0.25f : (0.6f + 0.2f * h);
        }
    }

    gsk::GskSidSlabPruner pruner;
    gsk::GskSidPruneConfig cfg;
    cfg.slab_rows = gsk::kSlabRowsSmall;
    cfg.subchunk_queries = 64;
    cfg.seed_blocks_per_query = 16;
    cfg.eval_format = gsk::QueryEvalFormat::ExactF32;
    const auto pr = pruner.select_active_slabs_0fn(
        q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg, supers, n_super);
    CHECK(pr.ok && !pr.fail_closed);
    CHECK(pr.slabs_total == static_cast<uint32_t>((total + cfg.slab_rows - 1) / cfg.slab_rows));
    CHECK(pr.active_mask.size() == pr.slabs_total);

    const auto plan = gsk::build_compact_slab_ranges(
        pr.active_mask.data(), pr.slabs_total, cfg.slab_rows, static_cast<uint32_t>(total), gsk::kVramIdxSlabRows72MiB);
    verify_plan_invariants(plan, pr.active_mask, cfg.slab_rows, static_cast<uint32_t>(total), gsk::kVramIdxSlabRows72MiB, label);
    const double compaction = plan.row_compaction_ratio();
    std::printf("  [%s] slabs_active=%u/%u rows=%u/%u compaction=%.2fx shots=%u ranges=%zu\n",
                label, plan.slabs_active, plan.n_slabs, plan.active_rows, plan.total_rows, compaction,
                plan.shots, plan.ranges.size());
    CHECK(plan.slabs_active > 0);
    CHECK(compaction > 1.0);   // the synthetic long-context mask is genuinely partial

    // 0-FN: for several queries the exact-F32 top-k over the full causal range must be identical to
    // the top-k over the compacted rows (through compact_row -> orig_row), with equal scores.
    std::vector<idx::ScoredToken> full, kept;
    for (int32_t m : {0, M / 2, M - 1}) {
        const int32_t rp = past_len + m + 1;
        const float* qm = q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
        const float* wm = w.data() + static_cast<size_t>(m) * idx::kNumHeads;
        full.clear();
        kept.clear();
        full.reserve(static_cast<size_t>(rp));
        for (int32_t j = 0; j < rp; ++j) {
            full.push_back(idx::ScoredToken{
                idx::score_row_scalar(qm, wm, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4), j});
        }
        for (uint32_t orig : plan.compact_to_orig_row) {
            if (static_cast<int32_t>(orig) >= rp) continue;
            kept.push_back(idx::ScoredToken{
                idx::score_row_scalar(qm, wm, keys.data() + static_cast<size_t>(orig) * idx::kRowBytesI4),
                static_cast<int32_t>(orig)});
        }
        CHECK(kept.size() >= static_cast<size_t>(top_k));
        std::partial_sort(full.begin(), full.begin() + top_k, full.end(), idx::is_better_token);
        std::partial_sort(kept.begin(), kept.begin() + top_k, kept.end(), idx::is_better_token);
        size_t mismatches = 0;
        for (int32_t i = 0; i < top_k; ++i) {
            if (kept[static_cast<size_t>(i)].idx != full[static_cast<size_t>(i)].idx ||
                kept[static_cast<size_t>(i)].score != full[static_cast<size_t>(i)].score) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0);
        if (mismatches != 0) std::printf("  [%s] m=%d FN mismatches=%zu\n", label, m, mismatches);
    }
}

// ===========================================================================
// Part D: source contracts of nemochonk_http_server.cpp (things a CPU test cannot link).
// ===========================================================================
static void test_source_contracts() {
    std::printf("[RUN] D. source contracts: persistent zeroing order, metrics, hooks\n");
    namespace fs = std::filesystem;
    const fs::path src = fs::path(__FILE__).parent_path() / "../csrc/nemochonk/nemochonk_http_server.cpp";
    CHECK(fs::exists(src));
    if (!fs::exists(src)) return;
    std::ifstream in(src);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(in, line)) lines.push_back(line);
    auto find_line = [&](const std::string& needle, size_t from = 0) -> size_t {
        for (size_t i = from; i < lines.size(); ++i) {
            if (lines[i].find(needle) != std::string::npos) return i;
        }
        return std::string::npos;
    };
    auto count = [&](const std::string& needle) -> size_t {
        size_t n = 0;
        for (const auto& l : lines) n += (l.find(needle) != std::string::npos) ? 1u : 0u;
        return n;
    };

    // D1: both handlers default from the live snapshot, and the boot-only default is gone.
    CHECK(count("json_float_or(body, \"nowait_bias\", req_rc->nowait_bias)") == 2);
    CHECK(count("json_float_or(body, \"nowait_bias\", cfg_.nowait_bias)") == 0);
    // D2: each default line is followed by configure_persistent_params() (persistent zeroing wins),
    //     which itself zeroes nowait_bias inside `if (params.persistent_mode) {`.
    size_t pos = 0;
    int seen = 0;
    while ((pos = find_line("json_float_or(body, \"nowait_bias\", req_rc->nowait_bias)", pos)) != std::string::npos) {
        const size_t pc = find_line("configure_persistent_params(body", pos);
        CHECK(pc != std::string::npos && pc > pos && pc - pos < 100);
        ++seen;
        pos = pc;
    }
    CHECK(seen == 2);
    {
        const size_t f = find_line("static bool configure_persistent_params(");
        const size_t b = find_line("if (params.persistent_mode) {", f);
        const size_t z = find_line("params.nowait_bias = 0.0f;", b);
        CHECK(f != std::string::npos && b > f && z > b && z - b < 8);
    }
    // D3: live value is seeded from cfg_.nowait_bias at boot and surfaced by stats + to_json.
    CHECK(count("init_rc.nowait_bias = cfg_.nowait_bias;") == 1);
    CHECK(count("{\"nowait_bias\", rc->nowait_bias},") == 1);
    // D4: /metrics counters + gated hooks (ctor note, 2 prefill sites, /health feature).
    CHECK(count("\"mult_kv_shadow_candidates_total\"") == 1);
    CHECK(count("\"mult_kv_shadow_tokens_total\"") == 1);
    CHECK(count("snap.mult_kv_shadow_candidates_total = mult_kv_shadow_.candidates();") == 1);
    CHECK(count("snap.mult_kv_shadow_tokens_total = mult_kv_shadow_.tokens();") == 1);
    CHECK(count("mult_kv_shadow_(mult_kv_shadow_env_enabled(hf::env::get(\"NEFON_MULT_KV_SHADOW\")))") == 1);
    CHECK(count("if (mult_kv_shadow_.enabled()) {") == 3);   // ctor note + 2 prefill hooks
    CHECK(count("if (mult_kv_shadow_.enabled()) feats.push_back(\"mult_kv_shadow\");") == 1);
    CHECK(count("log_mult_kv_shadow(rid, prompt_ids.data(), prompt_ids.size(), prefix_hit);") == 1);
    CHECK(count("log_mult_kv_shadow(lead->rid, prompt.data(), prompt.size(), prefix_hit);") == 1);
    // D5: ensure_nowait_tokens() keeps its call_once (thread-safe lazy trigger after a live patch).
    {
        const size_t f = find_line("NemoChonkHttpServer::ensure_nowait_tokens() {");
        CHECK(f != std::string::npos);
        CHECK(find_line("std::call_once(nowait_tokens_once_", f) == f + 1);
    }
}

int main() {
    test_live_nowait_bias();
    test_mult_kv_shadow();
    test_compact_slab_plan();
    test_compact_pruner_chain(524288, 0.35f, "512K");
    test_compact_pruner_chain(1048576, 0.35f, "1M  ");
    test_compact_pruner_chain(2097152, 0.65f, "2M  ");
    test_source_contracts();

    std::printf("%s: test_w77b_live_nowait_multkv_cpu (%llu checks, %llu failed)\n",
                g_fails ? "FAIL" : "ALL PASS",
                static_cast<unsigned long long>(g_checks), static_cast<unsigned long long>(g_fails));
    return g_fails ? 1 : 0;
}
