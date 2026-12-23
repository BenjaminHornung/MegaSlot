// Standalone C++20 unit & mathematical verification suite for
// nemochonk_fast_apply_drafter.hpp (strictly 0% GPU).
//
// Build & run in WSL:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I nefon/include nefon/tests/test_nemochonk_fast_apply_drafter.cpp
//       -o /tmp/test_nemochonk_fast_apply_drafter && /tmp/test_nemochonk_fast_apply_drafter

#include "nemochonk_fast_apply_drafter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    g_failures += 1;
}

#define CHECK(expr)                                \
    do {                                           \
        if (!(expr)) { fail_msg(#expr, __LINE__); } \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                          \
    do {                                                                               \
        const double _va = static_cast<double>(a);                                     \
        const double _vb = static_cast<double>(b);                                     \
        if (std::fabs(_va - _vb) > (tol)) {                                            \
            std::fprintf(stderr, "[FAIL] line %d: |%.16g - %.16g| = %.3e > %.3e\n",    \
                         __LINE__, _va, _vb, std::fabs(_va - _vb), double(tol));       \
            g_failures += 1;                                                           \
        }                                                                              \
    } while (0)

double tv_distance(std::span<const double> p, std::span<const double> q) {
    double sum = 0.0;
    const size_t n = std::max(p.size(), q.size());
    for (size_t i = 0; i < n; ++i) {
        const double pi = (i < p.size()) ? p[i] : 0.0;
        const double qi = (i < q.size()) ? q[i] : 0.0;
        sum += std::fabs(pi - qi);
    }
    return 0.5 * sum;
}

// ---------------------------------------------------------------------------
// Test 1: Rolling 4-gram hash identity modulo 2^64
// ---------------------------------------------------------------------------
void test_rolling_hash_identity() {
    std::mt19937 rng(0x12345678u);
    std::vector<uint32_t> seq(2048);
    for (auto& t : seq) t = rng() % 50000u;

    RollingHash4 rh;
    rh.init(seq[0], seq[1], seq[2], seq[3]);
    for (size_t pos = 4; pos < seq.size(); ++pos) {
        const uint64_t direct = fast_apply_hash4(seq[pos - 4], seq[pos - 3],
                                                 seq[pos - 2], seq[pos - 1]);
        CHECK(rh.hash == direct);
        rh.roll(seq[pos - 4], seq[pos]);
    }
    std::printf("[PASS] test_rolling_hash_identity (2044 windows)\n");
}

// ---------------------------------------------------------------------------
// Test 2: Sticky cursor + forward-window resync across edits on multi-KB code
//         simulation + exact hit rate & CPU latency (us/step)
// ---------------------------------------------------------------------------
void test_file_buffer_edits_and_latency() {
    std::mt19937 rng(0xC0DEC0DEu);

    // Build a realistic 16 KB-equivalent token buffer (~4,096 tokens, ~128 lines x 32 tok).
    constexpr uint32_t kNewline = 10;
    constexpr size_t kNumTokens = 4096;
    std::vector<uint32_t> file_tokens;
    file_tokens.reserve(kNumTokens);
    for (size_t i = 0; i < kNumTokens; ++i) {
        if ((i % 32) == 31) {
            file_tokens.push_back(kNewline);
        } else {
            // Mix of common syntax tokens (0..31) and distinct identifiers (1000..40000).
            if ((i % 3) == 0) {
                file_tokens.push_back(100u + (rng() % 32u));
            } else {
                file_tokens.push_back(1000u + static_cast<uint32_t>(i * 7 + (rng() % 13)));
            }
        }
    }

    // Add a second unrelated buffer to test multi-buffer indexing & active-buffer preference.
    std::vector<uint32_t> other_file(1024);
    for (size_t i = 0; i < other_file.size(); ++i) {
        other_file[i] = 50000u + static_cast<uint32_t>(i);
    }

    // Construct an edited output stream with:
    //   - contiguous verbatim stretches
    //   - inline insertions (2-6 tokens)
    //   - inline deletions (3-18 tokens)
    //   - inline replacements (2-8 tokens)
    std::vector<uint32_t> edited;
    edited.reserve(file_tokens.size() + 128);
    size_t src = 0;
    size_t edit_idx = 0;
    while (src < file_tokens.size()) {
        const size_t chunk = std::min<size_t>(180, file_tokens.size() - src);
        edited.insert(edited.end(), file_tokens.begin() + static_cast<std::ptrdiff_t>(src),
                      file_tokens.begin() + static_cast<std::ptrdiff_t>(src + chunk));
        src += chunk;
        if (src >= file_tokens.size()) break;

        switch (edit_idx % 3) {
            case 0: { // Insertion: insert 4 brand-new tokens
                for (uint32_t j = 0; j < 4; ++j) edited.push_back(90000u + static_cast<uint32_t>(edit_idx * 10 + j));
                break;
            }
            case 1: { // Deletion: skip 12 tokens from original file
                src = std::min(file_tokens.size(), src + 12);
                break;
            }
            case 2: { // Replacement: skip 5 tokens, emit 6 new tokens
                src = std::min(file_tokens.size(), src + 5);
                for (uint32_t j = 0; j < 6; ++j) edited.push_back(95000u + static_cast<uint32_t>(edit_idx * 10 + j));
                break;
            }
        }
        edit_idx += 1;
    }

    FileBufferDrafter drafter;
    drafter.add_buffer(1, file_tokens);
    drafter.add_buffer(2, other_file);
    CHECK(drafter.live_buffer_count() == 2);
    CHECK(drafter.indexed_posting_count() == (file_tokens.size() - 4) + (other_file.size() - 4));

    // Verify buffer replacement & removal hygiene.
    {
        std::vector<uint32_t> tmp = {777, 778, 779, 780, 781, 782};
        drafter.add_buffer(99, tmp);
        CHECK(drafter.live_buffer_count() == 3);
        std::vector<uint32_t> ctx = {777, 778, 779, 780};
        auto p = drafter.propose(ctx, 4);
        CHECK(p.mode == FileBufMatchMode::HashFallback);
        CHECK(p.buf_id == 99);
        CHECK(p.tokens.size() == 2 && p.tokens[0] == 781 && p.tokens[1] == 782);
        // Replace buffer 99 with different continuation.
        std::vector<uint32_t> tmp2 = {777, 778, 779, 780, 881, 882};
        drafter.add_buffer(99, tmp2);
        p = drafter.propose(ctx, 4);
        CHECK(p.buf_id == 99 && p.tokens.size() == 2 && p.tokens[0] == 881 && p.tokens[1] == 882);
        CHECK(drafter.remove_buffer(99));
        CHECK(!drafter.remove_buffer(99));
        CHECK(drafter.live_buffer_count() == 2);
        drafter.reset_cursor();
        drafter.reset_stats();
    }

    // Simulate decoding `edited` token-by-token with speculative draft k = 8.
    constexpr size_t kDraft = 8;
    std::vector<uint32_t> context(edited.begin(), edited.begin() + 8);
    size_t pos = 8;
    size_t steps = 0;
    std::vector<uint32_t> draft_buf;
    draft_buf.reserve(kDraft);

    const auto t_start = std::chrono::steady_clock::now();
    while (pos < edited.size()) {
        uint32_t buf_id = 0;
        size_t cursor_pos = 0;
        size_t match_len = 0;
        drafter.propose_into(context, kDraft, draft_buf, &buf_id, &cursor_pos, &match_len);
        steps += 1;

        size_t acc = 0;
        while (acc < draft_buf.size() && pos + acc < edited.size() &&
               draft_buf[acc] == edited[pos + acc]) {
            acc += 1;
        }
        for (size_t i = 0; i < acc; ++i) context.push_back(edited[pos + i]);
        pos += acc;

        std::optional<uint32_t> following = std::nullopt;
        if (pos < edited.size()) {
            following = edited[pos];
            context.push_back(*following);
            pos += 1;
        }
        if (!draft_buf.empty()) {
            drafter.on_verify_result(draft_buf.size(), acc, following);
        }
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_us =
        std::chrono::duration<double, std::micro>(t_end - t_start).count();
    const double us_per_step = total_us / static_cast<double>(steps);

    const FileBufStats& st = drafter.stats();
    const double accept_rate =
        (st.tokens_drafted > 0)
            ? (static_cast<double>(st.tokens_accepted) / static_cast<double>(st.tokens_drafted))
            : 0.0;
    const double token_hit_rate =
        static_cast<double>(st.tokens_accepted) / static_cast<double>(edited.size() - 8);

    std::printf(
        "[INFO] FileBuffer 16KB edit sim: steps=%zu sticky=%llu fwd_win=%llu "
        "hash=%llu miss=%llu drafted=%llu accepted=%llu accept_rate=%.2f%% "
        "tok_hit_rate=%.2f%% latency=%.3f us/step\n",
        steps,
        static_cast<unsigned long long>(st.sticky_hits),
        static_cast<unsigned long long>(st.forward_window_hits),
        static_cast<unsigned long long>(st.hash_fallback_hits),
        static_cast<unsigned long long>(st.misses),
        static_cast<unsigned long long>(st.tokens_drafted),
        static_cast<unsigned long long>(st.tokens_accepted),
        accept_rate * 100.0,
        token_hit_rate * 100.0,
        us_per_step);

    // Must engage all 3 modes cleanly: initial HashFallback, StickyCursor, ForwardWindow.
    CHECK(st.hash_fallback_hits >= 1);
    CHECK(st.sticky_hits > 300);
    CHECK(st.forward_window_hits >= edit_idx - 2);
    CHECK(accept_rate > 0.90);
    CHECK(token_hit_rate > 0.85);
    // Keep headroom under ASan/UBSan (~5x overhead), still fast!
    CHECK(us_per_step < 50.0);

    // Also measure pure sticky + edit loop without ASan distortion note, check
    // exact deletion resync specifically (cursor + 40 token deletion).
    {
        FileBufferDrafter d2;
        std::vector<uint32_t> code(512);
        for (uint32_t i = 0; i < 512; ++i) code[i] = 2000u + i;
        d2.add_buffer(7, code);
        std::vector<uint32_t> ctx(code.begin(), code.begin() + 10);
        auto p1 = d2.propose(ctx, 8);
        CHECK(p1.mode == FileBufMatchMode::HashFallback && p1.tokens[0] == 2010u);
        d2.on_verify_result(8, 8, 2018u);
        ctx.insert(ctx.end(), code.begin() + 10, code.begin() + 19);
        auto p2 = d2.propose(ctx, 8);
        CHECK(p2.mode == FileBufMatchMode::StickyCursor && p2.tokens[0] == 2019u);
        // Simulate deletion of 40 tokens (2019..2058), target emits 2059, 2060.
        d2.on_verify_result(8, 0, 2059u);
        ctx.push_back(2059u);
        ctx.push_back(2060u);
        auto p3 = d2.propose(ctx, 8);
        CHECK(p3.mode == FileBufMatchMode::ForwardWindow);
        CHECK(p3.tokens.size() == 8 && p3.tokens[0] == 2061u);
        // Simulate insertion of 3 tokens (9990, 9991, 9992), then resume at 2061, 2062.
        d2.on_verify_result(8, 0, 9990u);
        ctx.push_back(9990u);
        ctx.push_back(9991u);
        ctx.push_back(9992u);
        ctx.push_back(2061u);
        ctx.push_back(2062u);
        auto p4 = d2.propose(ctx, 8);
        CHECK(p4.mode == FileBufMatchMode::ForwardWindow);
        CHECK(p4.tokens.size() == 8 && p4.tokens[0] == 2063u);
    }

    // Bounded RAM & stale compaction stress check.
    {
        FileBufConfig small_cfg;
        small_cfg.max_total_postings = 200;
        FileBufferDrafter d3(small_cfg);
        std::vector<uint32_t> big(500);
        for (uint32_t i = 0; i < 500; ++i) big[i] = i + 1;
        d3.add_buffer(1, big);
        CHECK(d3.indexed_posting_count() <= 200);
        CHECK(d3.stats().dropped_postings > 0);
        // Repeatedly overwrite buffer 1 (which actually holds postings) to verify
        // exact live_postings_ accounting & stale compaction stay tightly bounded.
        std::vector<uint32_t> med(100);
        for (uint32_t r = 0; r < 40; ++r) {
            for (uint32_t i = 0; i < 100; ++i) med[i] = r * 1000 + i;
            d3.add_buffer(1, med);
        }
        CHECK(d3.indexed_posting_count() == 96);
        CHECK(d3.stats().stale_compactions > 0);
        CHECK(d3.posting_storage_count() <= 512);
        // Overwriting a second buffer when budget is already full must not corrupt live_postings_.
        d3.add_buffer(2, big);
        CHECK(d3.indexed_posting_count() <= 200);
        for (uint32_t r = 0; r < 10; ++r) {
            for (uint32_t i = 0; i < 100; ++i) med[i] = 90000 + r * 1000 + i;
            d3.add_buffer(2, med);
        }
        CHECK(d3.indexed_posting_count() <= 200);
        CHECK(d3.posting_storage_count() <= 512);
    }

    // Dedicated microbenchmark on 10,000 sticky continuation calls.
    {
        FileBufferDrafter bench;
        std::vector<uint32_t> big(16384);
        for (uint32_t i = 0; i < 16384; ++i) big[i] = 100u + i;
        bench.add_buffer(1, big);
        std::vector<uint32_t> ctx(big.begin(), big.begin() + 8);
        std::vector<uint32_t> out(8);
        auto mode = bench.propose_into(ctx, 8, out);
        CHECK(mode == FileBufMatchMode::HashFallback);
        bench.on_verify_result(8, 8, big[16]);
        ctx.insert(ctx.end(), big.begin() + 8, big.begin() + 17);

        size_t pos_b = 17;
        size_t n_sticky = 0;
        const auto s0 = std::chrono::steady_clock::now();
        while (pos_b + 10 < big.size()) {
            mode = bench.propose_into(ctx, 8, out);
            CHECK(mode == FileBufMatchMode::StickyCursor);
            bench.on_verify_result(8, 8, big[pos_b + 8]);
            ctx.push_back(big[pos_b + 8]);
            pos_b += 9;
            n_sticky += 1;
        }
        const auto s1 = std::chrono::steady_clock::now();
        const double sticky_us =
            std::chrono::duration<double, std::micro>(s1 - s0).count() /
            static_cast<double>(n_sticky);
        std::printf("[INFO] Pure StickyCursor latency: %.3f us/step over %zu steps\n",
                    sticky_us, n_sticky);
        CHECK(sticky_us < 10.0);
    }

    std::printf("[PASS] test_file_buffer_edits_and_latency\n");
}

// ---------------------------------------------------------------------------
// Test 3: Dinkelbach / marginal-return k* optimality vs brute-force argmax
//         over k in [0..32] across 2,000 random (T_0, s, c_d, f, p_vec) configs
// ---------------------------------------------------------------------------
size_t brute_force_best_k(const VerifyCostModel& cost,
                          std::span<const double> p_hat,
                          std::span<const double> c_d) {
    const size_t m = std::min(p_hat.size(), c_d.size());
    size_t best_k = 0;
    double best_r = cost.throughput_tok_per_ms(p_hat, c_d, 0);
    for (size_t k = 1; k <= m; ++k) {
        const double r = cost.throughput_tok_per_ms(p_hat, c_d, k);
        if (r > best_r) {
            best_r = r;
            best_k = k;
        }
    }
    return best_k;
}

void test_dinkelbach_optimal_k_2000_configs() {
    std::mt19937_64 rng(0xD14E1BACC0FFEEULL);
    std::uniform_real_distribution<double> u_t0(0.1, 30.0);
    std::uniform_real_distribution<double> u_s(0.05, 5.0);
    std::uniform_real_distribution<double> u_f(0.0, 12.0);
    std::uniform_real_distribution<double> u_p(0.0, 1.0);
    std::uniform_real_distribution<double> u_cd_step(0.0, 0.8);
    std::uniform_int_distribution<size_t> u_m(0, 32);

    constexpr int kTrials = 2000;
    int mismatches_monotone = 0;
    int mismatches_arbitrary = 0;

    std::vector<double> p_vec;
    std::vector<double> cd_vec;
    std::vector<double> cd_arb;
    for (int trial = 0; trial < kTrials; ++trial) {
        VerifyCostModel cost;
        cost.t0_ms = u_t0(rng);
        cost.slope_ms = u_s(rng);
        cost.prefill_extra = u_f(rng);

        const size_t m = (trial < 200) ? 32 : u_m(rng);
        p_vec.resize(m);
        cd_vec.resize(m);
        cd_arb.resize(m);

        const int pattern = trial % 4;
        if (pattern == 0) {
            // Heterogeneous staged costs: FSM(0) -> FileBuf(0) -> CLM(c1) -> FastMTP(c2)
            const size_t n_zero = (m > 0) ? (rng() % (m + 1)) : 0;
            const size_t n_clm = (m > n_zero) ? (rng() % (m - n_zero + 1)) : 0;
            const double c_clm = u_cd_step(rng) * 0.5;
            const double c_mtp = c_clm + u_cd_step(rng);
            for (size_t i = 0; i < m; ++i) {
                if (i < n_zero) {
                    cd_vec[i] = 0.0;
                    p_vec[i] = (i < n_zero / 3) ? 1.0 : u_p(rng);
                } else if (i < n_zero + n_clm) {
                    cd_vec[i] = c_clm;
                    p_vec[i] = u_p(rng);
                } else {
                    cd_vec[i] = c_mtp;
                    p_vec[i] = u_p(rng);
                }
            }
        } else if (pattern == 1) {
            // Constant c_d across all positions.
            const double c = (rng() % 3 == 0) ? 0.0 : u_cd_step(rng);
            for (size_t i = 0; i < m; ++i) {
                cd_vec[i] = c;
                p_vec[i] = u_p(rng);
            }
        } else if (pattern == 2) {
            // Arbitrary non-decreasing c_d with edge probabilities (0 and 1).
            double cur = 0.0;
            for (size_t i = 0; i < m; ++i) {
                if (rng() % 3 == 0) cur += u_cd_step(rng);
                cd_vec[i] = cur;
                const uint64_t r = rng() % 10;
                p_vec[i] = (r == 0) ? 0.0 : ((r == 1) ? 1.0 : u_p(rng));
            }
        } else {
            // Default cost model parameters with varied p vectors.
            cost.t0_ms = 7.98;
            cost.slope_ms = (rng() % 2 == 0) ? 1.10 : 0.45;
            cost.prefill_extra = 0.0;
            for (size_t i = 0; i < m; ++i) {
                cd_vec[i] = (i < 10) ? 0.0 : 0.20;
                p_vec[i] = (i < 2) ? 1.0 : (0.5 + 0.5 * u_p(rng));
            }
        }

        const size_t got_stop = optimal_k_marginal_stopping(cost, p_vec, cd_vec);
        const size_t got_exact = optimal_k_dinkelbach_exact(cost, p_vec, cd_vec);
        const size_t ref = brute_force_best_k(cost, p_vec, cd_vec);

        if (got_stop != ref) {
            // Allow exact float equality tie only if throughput matches within 1e-14.
            const double r_got = cost.throughput_tok_per_ms(p_vec, cd_vec, got_stop);
            const double r_ref = cost.throughput_tok_per_ms(p_vec, cd_vec, ref);
            if (std::fabs(r_got - r_ref) > 1e-14) {
                mismatches_monotone += 1;
            }
        }
        CHECK(got_exact == got_stop);

        // Also test arbitrary NON-monotonic c_d with optimal_k_dinkelbach_exact.
        for (size_t i = 0; i < m; ++i) {
            cd_arb[i] = u_cd_step(rng) * 3.0;
        }
        const size_t arb_exact = optimal_k_dinkelbach_exact(cost, p_vec, cd_arb);
        const size_t arb_ref = brute_force_best_k(cost, p_vec, cd_arb);
        if (arb_exact != arb_ref) {
            mismatches_arbitrary += 1;
        }
    }

    CHECK(mismatches_monotone == 0);
    CHECK(mismatches_arbitrary == 0);

    // Explicit non-monotonic counterexample where early stop would miss global peak.
    {
        VerifyCostModel c{10.0, 1.0, 0.0};
        std::array<double, 3> p{0.4, 1.0, 1.0};
        std::array<double, 3> cd{4.0, 0.0, 0.0};
        // k=0: 1/10=0.1000, k=1: 1.4/15=0.0933, k=2: 1.8/16=0.1125, k=3: 2.2/17=0.1294 (global peak!)
        CHECK(optimal_k_marginal_stopping(c, p, cd) == 0);
        CHECK(optimal_k_dinkelbach_exact(c, p, cd) == 3);
        CHECK(brute_force_best_k(c, p, cd) == 3);
    }

    // Slope scaling test: dropping s from 1.10 -> 0.45 ms/tok must increase k* automatically.
    {
        std::array<double, 32> p;
        std::array<double, 32> cd;
        for (size_t i = 0; i < 32; ++i) {
            p[i] = 0.90;
            cd[i] = 0.0;
        }
        VerifyCostModel high_s{7.98, 1.10, 0.0};
        VerifyCostModel low_s{7.98, 0.45, 0.0};
        const size_t k_high = optimal_k_marginal_stopping(high_s, p, cd);
        const size_t k_low = optimal_k_marginal_stopping(low_s, p, cd);
        CHECK(k_low > k_high);
        CHECK(k_high == brute_force_best_k(high_s, p, cd));
        CHECK(k_low == brute_force_best_k(low_s, p, cd));
        std::printf("[INFO] Slope scaling (p=0.90, c_d=0): k*(s=1.10)=%zu -> k*(s=0.45)=%zu\n",
                    k_high, k_low);
    }

    std::printf("[PASS] test_dinkelbach_optimal_k_2000_configs (mismatches: %d/2000 monotone, %d/2000 non-monotone)\n",
                mismatches_monotone, mismatches_arbitrary);
}

// ---------------------------------------------------------------------------
// Test 4: UnifiedSpecScheduler Stage A/B/C assembly, GaaD |A_t|>1 refusal,
//         and censored Beta-posterior right-censoring invariant
// ---------------------------------------------------------------------------
void test_scheduler_staging_gaad_and_censoring() {
    FileBufferDrafter drafter;
    std::vector<uint32_t> file(64);
    for (uint32_t i = 0; i < 64; ++i) file[i] = 100u + i;
    drafter.add_buffer(42, file);

    SchedulerConfig scfg;
    scfg.k_max = 16;
    scfg.cost_model = VerifyCostModel{7.98, 1.10, 0.0};
    UnifiedSpecScheduler sched(scfg);

    // Context ends right before FSM forces [104, 105], after which FileBuffer
    // matches [100..105] (match_len=6) and continues [106, 107, 108, ...].
    std::vector<uint32_t> ctx = {100, 101, 102, 103};
    std::vector<FsmCandidate> fsm = {
        {104, 1}, // valid singleton -> Stage A (lm_head_skip=true, state_prefill_required=true)
        {105, 1}, // valid singleton -> Stage A
        {106, 2}, // |A_t| == 2 -> MUST BE REJECTED from Stage A (GaaD safety!)
        {107, 1}, // unreachable past non-singleton -> MUST NOT be forced!
    };
    std::vector<TailDraftCandidate> clm_tail = {
        {500, 0.72, -1.0, true},
    };
    std::vector<TailDraftCandidate> mtp_tail = {
        {600, 0.80, -1.0, false},
        {601, 0.80, -1.0, false},
    };

    const auto plan = sched.plan_step(ctx, &drafter, fsm, clm_tail, mtp_tail);
    CHECK(plan.non_singleton_fsm_rejected == 1);
    CHECK(plan.fsm_count == 2);
    CHECK(plan.tokens[0].source == DraftSource::FsmSingleton);
    CHECK(plan.tokens[0].lm_head_skip && plan.tokens[0].state_prefill_required);
    CHECK_NEAR(plan.tokens[0].p_hat, 1.0, 1e-15);
    CHECK(plan.tokens[1].source == DraftSource::FsmSingleton);
    CHECK(plan.tokens[1].lm_head_skip && plan.tokens[1].state_prefill_required);
    // Token 2 must come from FileBuffer (106), NOT forced as FsmSingleton!
    CHECK(plan.tokens[2].source == DraftSource::FileBuffer);
    CHECK(plan.tokens[2].token_id == 106);
    CHECK(!plan.tokens[2].lm_head_skip);
    CHECK(!plan.tokens[2].state_prefill_required);
    CHECK(plan.file_buf_mode == FileBufMatchMode::HashFallback);
    CHECK(plan.file_buf_match_len == 6);
    // Verify no FSM token ever crept past index 1.
    for (size_t i = 2; i < plan.tokens.size(); ++i) {
        CHECK(plan.tokens[i].source != DraftSource::FsmSingleton);
    }

    // Verify right-censored Beta-posterior feedback!
    // Suppose accepted count = 3 (FSM[0], FSM[1], FB[2] accepted; FB[3] rejected;
    // FB[4..] are right-censored and MUST NOT change alpha OR beta!).
    CHECK(plan.file_buf_count >= 4);
    std::array<BetaPosterior, 8> before;
    for (size_t ml = 1; ml <= 8; ++ml) before[ml - 1] = sched.file_buf_posterior(ml);

    const uint8_t b_acc = plan.tokens[2].bucket_id;
    const uint8_t b_rej = plan.tokens[3].bucket_id;
    sched.record_feedback(plan, 3, &drafter, 999u);

    std::array<BetaPosterior, 8> after;
    for (size_t ml = 1; ml <= 8; ++ml) after[ml - 1] = sched.file_buf_posterior(ml);

    double total_delta_alpha = 0.0;
    double total_delta_beta = 0.0;
    for (size_t b = 0; b < 8; ++b) {
        total_delta_alpha += after[b].alpha - before[b].alpha;
        total_delta_beta += after[b].beta - before[b].beta;
    }
    // Exactly +1 accept (on b_acc) and +1 reject (on b_rej); ZERO updates on censored tail!
    CHECK_NEAR(after[b_acc].alpha - before[b_acc].alpha, 1.0, 1e-15);
    CHECK_NEAR(after[b_rej].beta - before[b_rej].beta, 1.0, 1e-15);
    CHECK_NEAR(total_delta_alpha, 1.0, 1e-15);
    CHECK_NEAR(total_delta_beta, 1.0, 1e-15);

    // Also test Stage C assembly when FileBuffer has no match.
    UnifiedSpecScheduler sched2(scfg);
    std::vector<uint32_t> no_match_ctx = {9001, 9002, 9003, 9004};
    std::vector<TailDraftCandidate> clm_hi = {{700, 0.90, 0.05, true}};
    std::vector<TailDraftCandidate> mtp_hi = {{701, 0.90, 0.20, false}, {702, 0.90, 0.20, false}};
    const auto p2 = sched2.plan_step(no_match_ctx, &drafter, {}, clm_hi, mtp_hi);
    CHECK(p2.fsm_count == 0 && p2.file_buf_count == 0);
    CHECK(p2.clm_count == 1 && p2.fast_mtp_count == 2);
    CHECK(p2.tokens[0].source == DraftSource::Clm);
    CHECK(p2.tokens[1].source == DraftSource::FastMtp);
    CHECK(p2.tokens[2].source == DraftSource::FastMtp);

    // Verify greedy mode on verify_unified_chain.
    {
        std::array<double, 4> p_fsm_ignored{0.1, 0.1, 0.8, 0.0};
        std::array<double, 4> p_fb{0.05, 0.80, 0.10, 0.05}; // argmax = 1
        std::array<double, 4> p_mtp{0.10, 0.10, 0.70, 0.10}; // argmax = 2
        std::array<double, 4> p_bonus{0.60, 0.20, 0.10, 0.10}; // argmax = 0

        UnifiedSpecPlan gplan;
        gplan.tokens.push_back(DraftToken{3, DraftSource::FsmSingleton, 1.0, 0.0, true, true, 10, true});
        gplan.tokens.push_back(DraftToken{1, DraftSource::FileBuffer, 0.8, 0.0, false, false, 3, true});
        gplan.tokens.push_back(DraftToken{0, DraftSource::FastMtp, 0.7, 0.2, false, false, 9, false}); // mismatch!
        std::array<VerifyStepData, 4> steps{{
            {p_fsm_ignored, {}},
            {p_fb, {}},
            {p_mtp, {}},
            {p_bonus, {}},
        }};
        auto unused_rng = []() { return 0.5; };
        const auto vr = verify_unified_chain(gplan, steps, /*temperature=*/0.0, unused_rng);
        CHECK(!vr.all_accepted);
        CHECK(vr.accepted_drafts == 2);
        CHECK(vr.lm_head_skips == 1 && vr.state_prefills == 1);
        CHECK(vr.emitted_tokens.size() == 3);
        CHECK(vr.emitted_tokens[0] == 3 && vr.emitted_tokens[1] == 1 && vr.emitted_tokens[2] == 2);
    }

    std::printf("[PASS] test_scheduler_staging_gaad_and_censoring\n");
}

// ---------------------------------------------------------------------------
// Test 5: EXACT Distributional Losslessness (TVD < 1e-12 by exact probability
//         enumeration!) across mixed FSM + FileBuffer + FastMTP chains at
//         temp > 0, plus non-singleton forcing sensitivity check
// ---------------------------------------------------------------------------
void test_exact_distributional_losslessness() {
    constexpr size_t V = 4;

    // Raw logits for conditional target distributions (temp > 0 applied via softmax_with_temperature).
    constexpr double kTemp = 1.35;
    std::vector<double> p0_fsm_constrained = {0.0, 0.0, 1.0, 0.0}; // |A_0| == 1 -> token 2

    std::vector<double> logits_fb_step = {1.2, 0.4, -0.3, 0.9};
    std::vector<double> p1_target;
    softmax_with_temperature(logits_fb_step, kTemp, p1_target);

    // Distinct target distribution for FastMTP step (conditioned on prefix + [2, 1]).
    std::vector<double> logits_mtp_accept = {-0.2, 1.5, 0.7, 0.1};
    std::vector<double> logits_mtp_q = {0.8, 0.3, -0.5, 0.6};
    std::vector<double> p2_target;
    std::vector<double> q2_draft;
    softmax_with_temperature(logits_mtp_accept, kTemp, p2_target);
    softmax_with_temperature(logits_mtp_q, 1.0, q2_draft);

    // Bonus target distribution (conditioned on prefix + [2, 1, d2]).
    auto make_bonus_target = [&](size_t d2) {
        std::vector<double> lg = {0.1 * double(d2), -0.4, 0.9 - 0.2 * double(d2), 0.3};
        std::vector<double> out;
        softmax_with_temperature(lg, kTemp, out);
        return out;
    };

    // Exact enumeration over the 4-token joint distribution [y0, y1, y2, y3]
    // for mixed chain:
    //   pos 0: FsmSingleton (d0 = 2, |A_0| == 1)
    //   pos 1: FileBuffer   (d1 = 1, deterministic q = delta_1)
    //   pos 2: FastMtp      (d2 ~ q2_draft, general speculative verify)
    //   pos 3: Bonus token  (target p3(. | y0, y1, y2))
    // Whenever an early position rejects, subsequent positions are drawn from
    // the exact target model (same as next speculative decoding step!).
    // We check BOTH:
    //   (a) Joint 4-token distribution TVD < 1e-12
    //   (b) Single-position marginal TVD < 1e-12 for pos 0, pos 1, pos 2
    //   (c) Multiple FileBuffer draft choices d1 in {0, 1, 2, 3}
    constexpr size_t kJoint = V * V * V * V; // 256 states
    auto jidx = [](size_t a, size_t b, size_t c, size_t d) {
        return ((a * V + b) * V + c) * V + d;
    };

    // Reference exact autoregressive distribution P_M(y0, y1, y2, y3).
    // (To isolate each step cleanly, we use y1-independent p2 on the y1==1 branch
    //  and exact continuation on y1!=1 branches.)
    auto p2_given_y1 = [&](size_t y1) {
        if (y1 == 1) return p2_target;
        std::vector<double> lg = {0.5, -0.1, 0.2 + 0.1 * double(y1), 0.8};
        std::vector<double> out;
        softmax_with_temperature(lg, kTemp, out);
        return out;
    };
    auto p3_given_y1_y2 = [&](size_t y1, size_t y2) {
        if (y1 == 1) return make_bonus_target(y2);
        std::vector<double> lg = {0.3, 0.2 * double(y2), -0.5, 0.4};
        std::vector<double> out;
        softmax_with_temperature(lg, kTemp, out);
        return out;
    };

    std::vector<double> p_exact(kJoint, 0.0);
    for (size_t y0 = 0; y0 < V; ++y0) {
        for (size_t y1 = 0; y1 < V; ++y1) {
            const auto p2 = p2_given_y1(y1);
            for (size_t y2 = 0; y2 < V; ++y2) {
                const auto p3 = p3_given_y1_y2(y1, y2);
                for (size_t y3 = 0; y3 < V; ++y3) {
                    p_exact[jidx(y0, y1, y2, y3)] =
                        p0_fsm_constrained[y0] * p1_target[y1] * p2[y2] * p3[y3];
                }
            }
        }
    }

    double max_joint_tvd = 0.0;
    std::vector<double> res1, res2;

    // Test every possible FileBuffer draft token d1 in 0..V-1.
    for (uint32_t d1 = 0; d1 < V; ++d1) {
        std::vector<double> p_spec(kJoint, 0.0);

        // Pos 0: FsmSingleton (d0 = 2). Uses library verify_accept_prob directly.
        const uint32_t d0 = 2;
        const double a0 = verify_accept_prob(DraftSource::FsmSingleton, d0, p0_fsm_constrained);
        CHECK_NEAR(a0, 1.0, 1e-15);

        // Pos 1: FileBuffer (d1). Uses library verify_accept_prob & verify_residual_dist.
        const double a1 = verify_accept_prob(DraftSource::FileBuffer, d1, p1_target);
        const bool has_r1 = verify_residual_dist(DraftSource::FileBuffer, d1, p1_target, {}, res1);

        // Branch 1A: pos 1 accepts d1 (prob a0 * a1).
        for (uint32_t d2 = 0; d2 < V; ++d2) {
            const double pd2 = q2_draft[d2];
            const auto p2_cur = p2_given_y1(d1);
            const double a2 = verify_accept_prob(DraftSource::FastMtp, d2, p2_cur, q2_draft);

            // Subbranch 1A-acc: pos 2 accepts d2 -> draw bonus y3 from p3(.|d1, d2).
            const auto p3_acc = p3_given_y1_y2(d1, d2);
            for (size_t y3 = 0; y3 < V; ++y3) {
                p_spec[jidx(d0, d1, d2, y3)] += a0 * a1 * pd2 * a2 * p3_acc[y3];
            }

            // Subbranch 1A-rej: pos 2 rejects d2 -> draw y2 from residual, then y3 from target.
            if (1.0 - a2 > 0.0) {
                const bool has_r2 = verify_residual_dist(DraftSource::FastMtp, d2, p2_cur, q2_draft, res2);
                CHECK(has_r2);
                for (size_t y2 = 0; y2 < V; ++y2) {
                    if (res2[y2] <= 0.0) continue;
                    const auto p3_rej = p3_given_y1_y2(d1, y2);
                    for (size_t y3 = 0; y3 < V; ++y3) {
                        p_spec[jidx(d0, d1, y2, y3)] += a0 * a1 * pd2 * (1.0 - a2) * res2[y2] * p3_rej[y3];
                    }
                }
            }
        }

        // Branch 1B: pos 1 rejects d1 -> draw y1 from res1, then exact continuation (y2, y3).
        if (1.0 - a1 > 0.0) {
            CHECK(has_r1);
            for (size_t y1 = 0; y1 < V; ++y1) {
                if (res1[y1] <= 0.0) continue;
                const auto p2_c = p2_given_y1(y1);
                for (size_t y2 = 0; y2 < V; ++y2) {
                    const auto p3_c = p3_given_y1_y2(y1, y2);
                    for (size_t y3 = 0; y3 < V; ++y3) {
                        p_spec[jidx(d0, y1, y2, y3)] += a0 * (1.0 - a1) * res1[y1] * p2_c[y2] * p3_c[y3];
                    }
                }
            }
        }

        const double tvd = tv_distance(p_exact, p_spec);
        max_joint_tvd = std::max(max_joint_tvd, tvd);
        CHECK(tvd < 1e-12);
    }

    // Also test extreme FileBuffer cases: p_M(d) = 0.0 and p_M(d) = 1.0, and
    // Clm with general q having zeros (where q(v)=0 and p_M(v)>0).
    {
        std::vector<double> pm = {0.0, 0.25, 0.75, 0.0};
        std::vector<double> q_sparse = {0.0, 0.6, 0.4, 0.0}; // disjoint? test partial overlap too
        std::vector<double> q_zero_on_tok = {0.0, 0.0, 0.5, 0.5};
        std::vector<double> p_out(V, 0.0);
        std::vector<double> res;

        // FileBuffer with p_M(0) == 0.0 -> alpha == 0.0, residual == p_M.
        CHECK_NEAR(verify_accept_prob(DraftSource::FileBuffer, 0, pm), 0.0, 1e-15);
        CHECK(verify_residual_dist(DraftSource::FileBuffer, 0, pm, {}, res));
        CHECK(tv_distance(pm, res) < 1e-15);

        // FileBuffer with p_M(d) == 1.0 -> alpha == 1.0.
        std::vector<double> pm_one = {0.0, 1.0, 0.0, 0.0};
        CHECK_NEAR(verify_accept_prob(DraftSource::FileBuffer, 1, pm_one), 1.0, 1e-15);
        CHECK(!verify_residual_dist(DraftSource::FileBuffer, 1, pm_one, {}, res));

        // Clm with q_zero_on_tok (missing mass on tok 1 where pm[1] = 0.25).
        for (uint32_t d = 0; d < V; ++d) {
            if (q_zero_on_tok[d] <= 0.0) continue;
            const double a = verify_accept_prob(DraftSource::Clm, d, pm, q_zero_on_tok);
            p_out[d] += q_zero_on_tok[d] * a;
            if (1.0 - a > 0.0) {
                CHECK(verify_residual_dist(DraftSource::Clm, d, pm, q_zero_on_tok, res));
                for (size_t v = 0; v < V; ++v) {
                    p_out[v] += q_zero_on_tok[d] * (1.0 - a) * res[v];
                }
            }
        }
        CHECK(tv_distance(pm, p_out) < 1e-15);

        // Sanity: sparse overlapping q_sparse.
        std::fill(p_out.begin(), p_out.end(), 0.0);
        for (uint32_t d = 0; d < V; ++d) {
            if (q_sparse[d] <= 0.0) continue;
            const double a = verify_accept_prob(DraftSource::FastMtp, d, pm, q_sparse);
            p_out[d] += q_sparse[d] * a;
            if (1.0 - a > 0.0) {
                CHECK(verify_residual_dist(DraftSource::FastMtp, d, pm, q_sparse, res));
                for (size_t v = 0; v < V; ++v) {
                    p_out[v] += q_sparse[d] * (1.0 - a) * res[v];
                }
            }
        }
        CHECK(tv_distance(pm, p_out) < 1e-15);
    }

    // End-to-end Monte Carlo sanity check directly invoking verify_unified_chain
    // on mixed FSM + FileBuffer + FastMTP at temp > 0 (verifying wiring matches math).
    {
        std::mt19937_64 rng(0xBEEFCAFE1234ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto rng_fn = [&]() { return u01(rng); };

        UnifiedSpecPlan plan;
        plan.tokens.push_back(DraftToken{2, DraftSource::FsmSingleton, 1.0, 0.0, true, true, 10, true});
        plan.tokens.push_back(DraftToken{1, DraftSource::FileBuffer, 0.5, 0.0, false, false, 3, true});
        plan.tokens.push_back(DraftToken{0, DraftSource::FastMtp, 0.5, 0.2, false, false, 9, false}); // rewritten per draw

        std::array<double, V> pos1_hist{};
        constexpr int kDraws = 200000;
        for (int i = 0; i < kDraws; ++i) {
            const uint32_t d2 = sample_categorical(q2_draft, u01(rng));
            plan.tokens[2].token_id = d2;
            const auto p3 = make_bonus_target(d2);
            std::array<VerifyStepData, 4> steps{{
                {p0_fsm_constrained, {}},
                {p1_target, {}},
                {p2_target, q2_draft},
                {p3, {}},
            }};
            const auto vr = verify_unified_chain(plan, steps, kTemp, rng_fn);
            CHECK(vr.emitted_tokens[0] == 2);
            CHECK(vr.lm_head_skips == 1 && vr.state_prefills == 1);
            pos1_hist[vr.emitted_tokens[1]] += 1.0 / static_cast<double>(kDraws);
        }
        const double mc_tvd = tv_distance(p1_target, pos1_hist);
        CHECK(mc_tvd < 0.005);

        // Negative control: illegally forcing a non-singleton |A_t|>1 distribution
        // causes huge TVD (proving why GaaD rule is essential!).
        std::array<double, V> forced_wrong = {0.0, 1.0, 0.0, 0.0};
        CHECK(tv_distance(p1_target, forced_wrong) > 0.30);

        std::printf("[INFO] End-to-end verify_unified_chain MC pos1 TVD=%.5f (200k draws)\n", mc_tvd);
    }

    std::printf("[PASS] test_exact_distributional_losslessness (max exact joint TVD = %.3e < 1e-12)\n",
                max_joint_tvd);
}

// ---------------------------------------------------------------------------
// Test 6 (P1-4 Scenario A): Deterministic DraftToken with non-empty bogus q
//         must ALWAYS use the exact deterministic delta rule (TVD < 1e-15).
// ---------------------------------------------------------------------------
void test_p1_4_scenario_a_deterministic_with_bogus_q() {
    constexpr size_t V = 4;
    const std::array<double, V> pm{0.25, 0.15, 0.40, 0.20};
    // Bogus non-empty q vectors, including one that puts 0.0 on token 0 and tiny mass on token 2.
    const std::array<double, V> q_bogus{0.01, 0.90, 0.02, 0.07};
    const std::array<double, V> q_zero{0.0, 0.50, 0.50, 0.0};
    const std::array<double, V> p_bonus{0.10, 0.20, 0.30, 0.40};

    // 1. Scheduler propagates is_deterministic faithfully across all sources.
    {
        FileBufferDrafter drafter;
        std::vector<uint32_t> file{10, 11, 12, 13, 14, 15};
        drafter.add_buffer(1, file);
        SchedulerConfig scfg;
        scfg.k_max = 16;
        UnifiedSpecScheduler sched(scfg);
        std::vector<uint32_t> ctx{10, 11, 12, 13};
        std::vector<FsmCandidate> fsm{{14, 1}};
        std::vector<TailDraftCandidate> clm{{50, 0.85, 0.05, true}};
        std::vector<TailDraftCandidate> mtp{{60, 0.90, 0.20, true}, {61, 0.90, 0.20, false}};
        const auto plan = sched.plan_step(ctx, &drafter, fsm, clm, mtp);
        size_t saw_fsm = 0, saw_fb = 0, saw_clm = 0, saw_mtp_det = 0, saw_mtp_samp = 0;
        for (const DraftToken& dt : plan.tokens) {
            if (dt.source == DraftSource::FsmSingleton) {
                CHECK(dt.is_deterministic);
                saw_fsm += 1;
            } else if (dt.source == DraftSource::FileBuffer) {
                CHECK(dt.is_deterministic);
                saw_fb += 1;
            } else if (dt.source == DraftSource::Clm) {
                CHECK(dt.is_deterministic);
                saw_clm += 1;
            } else if (dt.source == DraftSource::FastMtp && dt.token_id == 60) {
                CHECK(dt.is_deterministic);
                saw_mtp_det += 1;
            } else if (dt.source == DraftSource::FastMtp && dt.token_id == 61) {
                CHECK(!dt.is_deterministic);
                saw_mtp_samp += 1;
            }
        }
        CHECK(saw_fsm == 1 && saw_fb >= 1 && saw_clm == 1 && saw_mtp_det == 1 && saw_mtp_samp == 1);
    }

    // 2. Exact TVD < 1e-15 for deterministic FileBuffer, Clm, and FastMtp even with bogus q.
    double max_tvd = 0.0;
    std::vector<double> res;
    const std::array<DraftSource, 3> det_sources{
        DraftSource::FileBuffer, DraftSource::Clm, DraftSource::FastMtp};
    for (DraftSource src : det_sources) {
        for (uint32_t d = 0; d < V; ++d) {
            for (const auto& q : {q_bogus, q_zero}) {
                const double a = verify_accept_prob(src, d, pm, q, /*is_deterministic=*/true);
                CHECK_NEAR(a, pm[d], 1e-15);
                const bool has_r = verify_residual_dist(src, d, pm, q, res, /*is_deterministic=*/true);
                CHECK(has_r);

                std::array<double, V> p_out{};
                p_out[d] += a;
                for (size_t v = 0; v < V; ++v) {
                    p_out[v] += (1.0 - a) * res[v];
                }
                const double tvd = tv_distance(pm, p_out);
                max_tvd = std::max(max_tvd, tvd);
                CHECK(tvd < 1e-15);
            }
        }
    }
    // FsmSingleton ignores bogus q unconditionally (alpha == 1.0).
    CHECK_NEAR(verify_accept_prob(DraftSource::FsmSingleton, 2, pm, q_zero, true), 1.0, 1e-15);
    CHECK_NEAR(verify_accept_prob(DraftSource::FsmSingleton, 2, pm, q_zero, false), 1.0, 1e-15);

    // 3. Direct verify_unified_chain check: deterministic Clm/FastMtp/FileBuffer ignore
    //    bogus non-empty draft_q_probs (exact accept/reject threshold == p_M(d)).
    for (DraftSource src : det_sources) {
        for (uint32_t d = 0; d < V; ++d) {
            UnifiedSpecPlan plan;
            plan.tokens.push_back(DraftToken{d, src, 0.8, 0.05, false, false, 8, true});
            std::array<VerifyStepData, 2> steps{{
                {pm, q_bogus}, // would give wildly wrong alpha if q_bogus were read!
                {p_bonus, {}},
            }};
            // u just below p_M(d) MUST accept; u just above p_M(d) MUST reject.
            const double eps = 1e-12;
            const double u_acc = std::max(0.0, pm[d] - eps);
            const double u_rej = std::min(std::nextafter(1.0, 0.0), pm[d] + eps);

            size_t call_acc = 0;
            const auto vr_acc = verify_unified_chain(plan, steps, 1.0, [&]() {
                return (call_acc++ == 0) ? u_acc : 0.0;
            });
            CHECK(vr_acc.all_accepted && vr_acc.accepted_drafts == 1 && vr_acc.emitted_tokens[0] == d);

            size_t call_rej = 0;
            const auto vr_rej = verify_unified_chain(plan, steps, 1.0, [&]() {
                return (call_rej++ == 0) ? u_rej : 0.5;
            });
            CHECK(!vr_rej.all_accepted && vr_rej.accepted_drafts == 0 && vr_rej.emitted_tokens[0] != d);
        }
    }

    // 4. Verify verify_unified_chain yields exact 2-token distribution across exact
    //    deterministic acceptance/residual intervals when bogus q is attached.
    {
        UnifiedSpecPlan plan;
        plan.tokens.push_back(DraftToken{0, DraftSource::Clm, 0.8, 0.05, false, false, 8, true});
        std::array<VerifyStepData, 2> steps{{
            {pm, q_zero}, // q_zero[0] == 0.0 would reject 100% if read!
            {p_bonus, {}},
        }};
        // Negative control: treating deterministic draft as sampled with q_zero produces large TVD.
        {
            const double a_bad = verify_accept_prob(DraftSource::Clm, 0, pm, q_zero, false);
            std::vector<double> r_bad;
            CHECK(verify_residual_dist(DraftSource::Clm, 0, pm, q_zero, r_bad, false));
            std::array<double, V> p_bad{};
            p_bad[0] += a_bad;
            for (size_t v = 0; v < V; ++v) p_bad[v] += (1.0 - a_bad) * r_bad[v];
            CHECK(tv_distance(pm, p_bad) > 0.20);
        }
        // Exact check via verify_unified_chain midpoint evaluation on every exact interval:
        //   accept interval [0, p_M(0)): bonus drawn from p_bonus
        //   reject interval [p_M(0), 1): token drawn from exact delta residual
        std::array<double, V> exact_pos0{};
        std::vector<double> r0;
        CHECK(verify_residual_dist(DraftSource::Clm, 0, pm, q_zero, r0, true));
        // Accept subinterval weight = pm[0]
        {
            size_t c = 0;
            const auto vr = verify_unified_chain(plan, steps, 1.0, [&]() {
                return (c++ == 0) ? (0.5 * pm[0]) : 0.0;
            });
            CHECK(vr.accepted_drafts == 1);
            exact_pos0[vr.emitted_tokens[0]] += pm[0];
        }
        // Reject subinterval: integrate exact CDF steps of residual via verify_unified_chain.
        double cdf = 0.0;
        for (size_t v = 0; v < V; ++v) {
            if (r0[v] <= 0.0) continue;
            const double u_mid = cdf + 0.5 * r0[v];
            cdf += r0[v];
            size_t c = 0;
            const auto vr = verify_unified_chain(plan, steps, 1.0, [&]() {
                return (c++ == 0) ? (pm[0] + 0.5 * (1.0 - pm[0])) : u_mid;
            });
            CHECK(vr.accepted_drafts == 0 && vr.emitted_tokens[0] == v);
            exact_pos0[vr.emitted_tokens[0]] += (1.0 - pm[0]) * r0[v];
        }
        const double chain_tvd = tv_distance(pm, exact_pos0);
        max_tvd = std::max(max_tvd, chain_tvd);
        CHECK(chain_tvd < 1e-15);
    }

    std::printf("[PASS] test_p1_4_scenario_a_deterministic_with_bogus_q (max exact TVD = %.3e < 1e-15)\n",
                max_tvd);
}

// ---------------------------------------------------------------------------
// Test 7 (P1-4 Scenario B): Sampled draft k* decision MUST be invariant to
//         sampled token identity and q(sampled_tok) -> exact joint TVD < 1e-15.
// ---------------------------------------------------------------------------
void test_p1_4_scenario_b_sampled_draft_p_hat_invariance() {
    constexpr size_t V = 4;
    const std::array<double, V> q0{0.85, 0.08, 0.05, 0.02};
    const std::array<double, V> q1{0.10, 0.70, 0.15, 0.05};
    const std::array<double, V> p0_target{0.25, 0.30, 0.20, 0.25};
    auto p1_given_y0 = [](size_t y0) {
        std::array<double, V> lg{0.2 * double(y0), 0.7 - 0.1 * double(y0), -0.3, 0.4};
        std::vector<double> out;
        softmax_with_temperature(lg, 1.15, out);
        return out;
    };
    auto p2_given_y0_y1 = [](size_t y0, size_t y1) {
        std::array<double, V> lg{0.1 * double(y1), -0.2, 0.5 + 0.1 * double(y0), 0.3};
        std::vector<double> out;
        softmax_with_temperature(lg, 1.15, out);
        return out;
    };

    // Negative control: show why allowing k* to depend on q(sampled_tok) breaks losslessness!
    // Under cost={7.98, 1.10, 0.0}, cd=0.20, threshold for k=0->1 is 1.30/7.98 = 0.1629.
    // q0[0] = 0.85 > 0.1629 (k*=1), while q0[1..3] <= 0.08 < 0.1629 (k*=0 -> resample p0_target).
    {
        std::array<double, V> p_biased{};
        std::vector<double> r;
        for (uint32_t d0 = 0; d0 < V; ++d0) {
            const bool include = (q0[d0] > 1.30 / 7.98);
            if (!include) {
                for (size_t v = 0; v < V; ++v) p_biased[v] += q0[d0] * p0_target[v];
            } else {
                const double a = verify_accept_prob(DraftSource::FastMtp, d0, p0_target, q0, false);
                p_biased[d0] += q0[d0] * a;
                if (1.0 - a > 0.0) {
                    CHECK(verify_residual_dist(DraftSource::FastMtp, d0, p0_target, q0, r, false));
                    for (size_t v = 0; v < V; ++v) p_biased[v] += q0[d0] * (1.0 - a) * r[v];
                }
            }
        }
        CHECK(tv_distance(p0_target, p_biased) > 0.03);
    }

    // 1. High-prior scheduler: adversary supplies token-dependent tc.p_hat = q0[d0] and q1[d1].
    //    Scheduler MUST ignore tc.p_hat for !is_deterministic and keep p_hat and k* invariant.
    SchedulerConfig hi_cfg;
    hi_cfg.cost_model = VerifyCostModel{7.98, 1.10, 0.0};
    hi_cfg.fast_mtp_prior = {7.0, 3.0}; // 0.70
    hi_cfg.clm_prior = {6.0, 4.0};      // 0.60
    UnifiedSpecScheduler hi_sched(hi_cfg);

    std::vector<uint32_t> ctx{1, 2, 3, 4};
    std::array<std::array<size_t, V>, V> k_star_hi{};
    for (uint32_t d0 = 0; d0 < V; ++d0) {
        for (uint32_t d1 = 0; d1 < V; ++d1) {
            std::vector<TailDraftCandidate> mtp{
                {d0, q0[d0], -1.0, false},
                {d1, q1[d1], -1.0, false},
            };
            const auto plan = hi_sched.plan_step(ctx, nullptr, {}, {}, mtp);
            k_star_hi[d0][d1] = plan.tokens.size();
            CHECK(plan.tokens.size() == 2); // 0.70 and 0.49 both exceed marginal thresholds
            for (const DraftToken& dt : plan.tokens) {
                CHECK(!dt.is_deterministic);
                CHECK_NEAR(dt.p_hat, hi_sched.fast_mtp_posterior().mean(), 1e-15);
            }
            CHECK(plan.tokens.size() == k_star_hi[0][0]);
        }
    }

    // Also verify sampled Clm ignores token-dependent tc.p_hat!
    for (uint32_t d0 = 0; d0 < V; ++d0) {
        std::vector<TailDraftCandidate> clm{{d0, q0[d0], -1.0, false}};
        const auto plan = hi_sched.plan_step(ctx, nullptr, {}, clm, {});
        CHECK(plan.tokens.size() == 1);
        CHECK(!plan.tokens[0].is_deterministic);
        CHECK_NEAR(plan.tokens[0].p_hat, hi_sched.clm_posterior().mean(), 1e-15);
    }

    // 2. Low-prior scheduler: adversary supplies tc.p_hat = 0.99 on d0=0 and 0.01 elsewhere.
    //    Scheduler MUST still enforce pre-sampling prior mean (0.10 < 1.30/7.98) => k* = 0 for all d0!
    SchedulerConfig lo_cfg;
    lo_cfg.cost_model = VerifyCostModel{7.98, 1.10, 0.0};
    lo_cfg.fast_mtp_prior = {1.0, 9.0}; // 0.10
    UnifiedSpecScheduler lo_sched(lo_cfg);
    for (uint32_t d0 = 0; d0 < V; ++d0) {
        const double bogus_p_hat = (d0 == 0) ? 0.99 : 0.01;
        std::vector<TailDraftCandidate> mtp{{d0, bogus_p_hat, -1.0, false}};
        const auto plan = lo_sched.plan_step(ctx, nullptr, {}, {}, mtp);
        CHECK(plan.tokens.empty()); // k* == 0 identically for every sampled d0!
    }

    // 3. Exact 3-token joint enumeration over (y0, y1, y2) for the invariant k*=2 sampled FastMtp chain!
    constexpr size_t kJoint = V * V * V;
    auto jidx = [](size_t a, size_t b, size_t c) { return (a * V + b) * V + c; };
    std::vector<double> p_exact(kJoint, 0.0);
    std::vector<double> p_spec(kJoint, 0.0);
    for (size_t y0 = 0; y0 < V; ++y0) {
        const auto p1 = p1_given_y0(y0);
        for (size_t y1 = 0; y1 < V; ++y1) {
            const auto p2 = p2_given_y0_y1(y0, y1);
            for (size_t y2 = 0; y2 < V; ++y2) {
                p_exact[jidx(y0, y1, y2)] = p0_target[y0] * p1[y1] * p2[y2];
            }
        }
    }

    std::vector<double> res0, res1;
    for (uint32_t d0 = 0; d0 < V; ++d0) {
        const double a0 = verify_accept_prob(DraftSource::FastMtp, d0, p0_target, q0, false);
        const auto p1_cur = p1_given_y0(d0);
        for (uint32_t d1 = 0; d1 < V; ++d1) {
            CHECK(k_star_hi[d0][d1] == 2); // invariant across every realized (d0, d1)
            const double w_draft = q0[d0] * q1[d1];
            const double a1 = verify_accept_prob(DraftSource::FastMtp, d1, p1_cur, q1, false);

            // Both accepted: draw bonus y2 ~ p2(.|d0, d1).
            const auto p2_acc = p2_given_y0_y1(d0, d1);
            for (size_t y2 = 0; y2 < V; ++y2) {
                p_spec[jidx(d0, d1, y2)] += w_draft * a0 * a1 * p2_acc[y2];
            }
            // Pos 0 accepted, Pos 1 rejected: draw y1 ~ res1, then y2 ~ p2(.|d0, y1).
            if (1.0 - a1 > 0.0) {
                CHECK(verify_residual_dist(DraftSource::FastMtp, d1, p1_cur, q1, res1, false));
                for (size_t y1 = 0; y1 < V; ++y1) {
                    if (res1[y1] <= 0.0) continue;
                    const auto p2_r1 = p2_given_y0_y1(d0, y1);
                    for (size_t y2 = 0; y2 < V; ++y2) {
                        p_spec[jidx(d0, y1, y2)] += w_draft * a0 * (1.0 - a1) * res1[y1] * p2_r1[y2];
                    }
                }
            }
        }
        // Pos 0 rejected: draw y0 ~ res0, then exact continuation (y1, y2).
        if (1.0 - a0 > 0.0) {
            CHECK(verify_residual_dist(DraftSource::FastMtp, d0, p0_target, q0, res0, false));
            for (size_t y0 = 0; y0 < V; ++y0) {
                if (res0[y0] <= 0.0) continue;
                const auto p1_r0 = p1_given_y0(y0);
                for (size_t y1 = 0; y1 < V; ++y1) {
                    const auto p2_r0 = p2_given_y0_y1(y0, y1);
                    for (size_t y2 = 0; y2 < V; ++y2) {
                        p_spec[jidx(y0, y1, y2)] += q0[d0] * (1.0 - a0) * res0[y0] * p1_r0[y1] * p2_r0[y2];
                    }
                }
            }
        }
    }
    const double joint_tvd = tv_distance(p_exact, p_spec);
    CHECK(joint_tvd < 1e-15);

    std::printf("[PASS] test_p1_4_scenario_b_sampled_draft_p_hat_invariance (exact joint TVD = %.3e < 1e-15)\n",
                joint_tvd);
}

// ---------------------------------------------------------------------------
// Test 8 (P2-8): Compaction preserves newest match under >16 collisions &
//         stale postings strictly count toward the 16-probe O(1) bound.
// ---------------------------------------------------------------------------
void test_p2_8_compaction_recency_and_probe_bound() {
    // Part A: 20 colliding buffers share the same 4-gram {10, 20, 30, 40}.
    // Compaction (1st/odd, 2nd/even, 3rd/odd) MUST preserve newest match (buf_id == 20).
    {
        FileBufConfig cfg;
        cfg.max_candidates_per_bucket = 16;
        cfg.initial_hash_buckets = 4096; // avoid grow compaction while inserting 20 short + 1 dummy buffer
        FileBufferDrafter drafter(cfg);

        for (uint32_t b = 1; b <= 20; ++b) {
            std::vector<uint32_t> toks{10, 20, 30, 40, 1000u + b, 2000u + b, 3000u + b};
            drafter.add_buffer(b, toks);
        }
        const std::vector<uint32_t> query{10, 20, 30, 40};
        auto p0 = drafter.propose(query, 3);
        CHECK(p0.mode == FileBufMatchMode::HashFallback);
        CHECK(p0.buf_id == 20 && p0.tokens.size() == 3 && p0.tokens[0] == 1020u);
        drafter.reset_cursor();
        CHECK(drafter.stats().stale_compactions == 0);

        std::vector<uint32_t> dummy(1200);
        for (uint32_t comp = 1; comp <= 3; ++comp) {
            for (size_t i = 0; i < dummy.size(); ++i) {
                dummy[i] = 100000u + comp * 10000u + static_cast<uint32_t>(i);
            }
            drafter.add_buffer(999, dummy);
            CHECK(drafter.remove_buffer(999));
            CHECK(drafter.stats().stale_compactions == comp);
            drafter.reset_cursor();

            auto p = drafter.propose(query, 3);
            CHECK(p.mode == FileBufMatchMode::HashFallback);
            CHECK(p.buf_id == 20 && p.tokens.size() == 3 && p.tokens[0] == 1020u);
            drafter.reset_cursor();
        }
    }

    // Part B: Stale entries MUST count toward the 16-probe limit (strict O(1) worst-case).
    {
        FileBufConfig cfg;
        cfg.max_candidates_per_bucket = 16;
        cfg.initial_hash_buckets = 4096; // avoid grow compaction when inserting anchor buffer
        FileBufferDrafter drafter(cfg);

        // Live target posting for {10, 20, 30, 40}.
        std::vector<uint32_t> live{10, 20, 30, 40, 111, 222, 333};
        drafter.add_buffer(1, live);

        // Anchor buffer with 1000 unrelated tokens keeps live_postings_ high enough
        // that stale overwrites of buffer 2 do NOT trigger compaction.
        std::vector<uint32_t> anchor(1000);
        for (size_t i = 0; i < anchor.size(); ++i) anchor[i] = 50000u + static_cast<uint32_t>(i);
        drafter.add_buffer(3, anchor);

        // Prepend 15 stale postings to the exact same bucket: live buffer 1 sits at depth 16.
        std::vector<uint32_t> stale_toks{10, 20, 30, 40, 999};
        for (int i = 0; i < 15; ++i) {
            drafter.add_buffer(2, stale_toks);
        }
        CHECK(drafter.remove_buffer(2));
        CHECK(drafter.stats().stale_compactions == 0);

        const std::vector<uint32_t> query{10, 20, 30, 40};
        auto p_within = drafter.propose(query, 3);
        CHECK(p_within.mode == FileBufMatchMode::HashFallback);
        CHECK(p_within.buf_id == 1 && p_within.tokens[0] == 111u);
        drafter.reset_cursor();

        // Add and remove buffer 2 once more -> 16 stale postings ahead of buffer 1 (depth 17 > 16).
        drafter.add_buffer(2, stale_toks);
        CHECK(drafter.remove_buffer(2));
        CHECK(drafter.stats().stale_compactions == 0);

        auto p_bounded = drafter.propose(query, 3);
        CHECK(p_bounded.mode == FileBufMatchMode::None);
        CHECK(p_bounded.tokens.empty());
    }

    std::printf("[PASS] test_p2_8_compaction_recency_and_probe_bound\n");
}

// ---------------------------------------------------------------------------
// Test 9 (P2-9): stopped_by_eos_or_budget=true treats position accepted_count
//         as right-censored (+0 rejections to BetaPosterior).
// ---------------------------------------------------------------------------
void test_p2_9_censored_eos_or_budget() {
    FileBufferDrafter drafter;
    std::vector<uint32_t> file(32);
    for (uint32_t i = 0; i < file.size(); ++i) file[i] = 100u + i;
    drafter.add_buffer(7, file);

    SchedulerConfig scfg;
    scfg.k_max = 16;
    scfg.cost_model = VerifyCostModel{7.98, 1.10, 0.0};
    scfg.clm_prior = {6.0, 4.0};
    scfg.fast_mtp_prior = {7.0, 3.0};
    UnifiedSpecScheduler sched(scfg);

    std::vector<uint32_t> ctx{100, 101, 102, 103};
    std::vector<FsmCandidate> fsm{{104, 1}};
    std::vector<TailDraftCandidate> clm{{500, 0.70, -1.0, true}};
    std::vector<TailDraftCandidate> mtp{{600, 0.70, -1.0, false}};

    const auto plan = sched.plan_step(ctx, &drafter, fsm, clm, mtp);
    CHECK(plan.fsm_count == 1 && plan.file_buf_count >= 4);

    auto snapshot_fb = [&]() {
        std::array<BetaPosterior, 8> snap{};
        for (size_t ml = 1; ml <= 8; ++ml) snap[ml - 1] = sched.file_buf_posterior(ml);
        return snap;
    };

    // Case 1: stopped_by_eos_or_budget=true at FileBuffer position (acc=2: FSM[0], FB[1] accepted; FB[2] stopped).
    {
        const auto fb_before = snapshot_fb();
        const auto clm_before = sched.clm_posterior();
        const auto mtp_before = sched.fast_mtp_posterior();
        sched.record_feedback(plan, 2, &drafter, std::nullopt, /*stopped_by_eos_or_budget=*/true);
        const auto fb_after = snapshot_fb();
        double da = 0.0, db = 0.0;
        for (size_t b = 0; b < 8; ++b) {
            da += fb_after[b].alpha - fb_before[b].alpha;
            db += fb_after[b].beta - fb_before[b].beta;
        }
        CHECK_NEAR(da, 1.0, 1e-15);
        CHECK_NEAR(db, 0.0, 1e-15);
        CHECK_NEAR(sched.clm_posterior().beta - clm_before.beta, 0.0, 1e-15);
        CHECK_NEAR(sched.fast_mtp_posterior().beta - mtp_before.beta, 0.0, 1e-15);
    }

    // Case 2: stopped_by_eos_or_budget=true at Clm and FastMtp positions -> +0 rejections!
    {
        UnifiedSpecScheduler s2(scfg);
        std::vector<uint32_t> miss_ctx{9001, 9002, 9003, 9004};
        const auto p2 = s2.plan_step(miss_ctx, &drafter, {}, clm, mtp);
        CHECK(p2.clm_count == 1 && p2.fast_mtp_count == 1);

        // Stop at acc=0 (Clm position).
        const auto c0 = s2.clm_posterior();
        const auto m0 = s2.fast_mtp_posterior();
        s2.record_feedback(p2, 0, nullptr, std::nullopt, /*stopped_by_eos_or_budget=*/true);
        CHECK_NEAR(s2.clm_posterior().alpha - c0.alpha, 0.0, 1e-15);
        CHECK_NEAR(s2.clm_posterior().beta - c0.beta, 0.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().alpha - m0.alpha, 0.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().beta - m0.beta, 0.0, 1e-15);

        // Stop at acc=1 (Clm accepted, FastMtp censored by EOS/budget).
        const auto c1 = s2.clm_posterior();
        const auto m1 = s2.fast_mtp_posterior();
        s2.record_feedback(p2, 1, nullptr, std::nullopt, /*stopped_by_eos_or_budget=*/true);
        CHECK_NEAR(s2.clm_posterior().alpha - c1.alpha, 1.0, 1e-15);
        CHECK_NEAR(s2.clm_posterior().beta - c1.beta, 0.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().alpha - m1.alpha, 0.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().beta - m1.beta, 0.0, 1e-15);

        // Stop at acc=2 (all accepted, stopped at EOS/budget).
        const auto c2 = s2.clm_posterior();
        const auto m2 = s2.fast_mtp_posterior();
        s2.record_feedback(p2, 2, nullptr, std::nullopt, /*stopped_by_eos_or_budget=*/true);
        CHECK_NEAR(s2.clm_posterior().alpha - c2.alpha, 1.0, 1e-15);
        CHECK_NEAR(s2.clm_posterior().beta - c2.beta, 0.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().alpha - m2.alpha, 1.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().beta - m2.beta, 0.0, 1e-15);

        // Contrast: stopped_by_eos_or_budget=false at acc=1 records +1 rejection on FastMtp!
        const auto c3 = s2.clm_posterior();
        const auto m3 = s2.fast_mtp_posterior();
        s2.record_feedback(p2, 1, nullptr, std::nullopt, /*stopped_by_eos_or_budget=*/false);
        CHECK_NEAR(s2.clm_posterior().alpha - c3.alpha, 1.0, 1e-15);
        CHECK_NEAR(s2.fast_mtp_posterior().beta - m3.beta, 1.0, 1e-15);
    }

    std::printf("[PASS] test_p2_9_censored_eos_or_budget\n");
}

} // namespace

int main() {
    test_rolling_hash_identity();
    test_file_buffer_edits_and_latency();
    test_dinkelbach_optimal_k_2000_configs();
    test_scheduler_staging_gaad_and_censoring();
    test_exact_distributional_losslessness();
    test_p1_4_scenario_a_deterministic_with_bogus_q();
    test_p1_4_scenario_b_sampled_draft_p_hat_invariance();
    test_p2_8_compaction_recency_and_probe_bound();
    test_p2_9_censored_eos_or_budget();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL TESTS PASSED (0 failures)\n");
    return 0;
}
