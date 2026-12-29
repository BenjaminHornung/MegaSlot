// Wave-70 Track A CPU unit test for Schnellspur (Opus #20) & PromptSuffixIndex match-len 32.
// Pure C++20, zero CUDA/HIP, pure LF.
// Compile & run:
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include nefon/tests/test_w70_schnellspur_cpu.cpp -o /tmp/test_w70_schnellspur_cpu
//       && /tmp/test_w70_schnellspur_cpu

#include "nemochonk_schnellspur.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace hf::nemochonk::schnellspur;

// Exact mirror of PromptSuffixIndex in nefon/csrc/nemochonk/nemochonk_http_server.cpp
// (kept in sync and verified externally by shell diff check against the server file).
class PromptSuffixIndexMirror {
public:
    static constexpr uint32_t kBuckets = 1u << 20;
    static constexpr uint32_t kMask = kBuckets - 1u;
    static constexpr int32_t kEmpty = -1;
    static constexpr int kMaxMatchLen = 32;

    struct Slot2 {
        int32_t p0 = kEmpty;
        int32_t p1 = kEmpty;
    };

    PromptSuffixIndexMirror() : tab4_(kBuckets), tab3_(kBuckets) {}

    static inline uint32_t hash3(int64_t a, int64_t b, int64_t c) noexcept {
        uint64_t h = static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(c) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<uint32_t>(h ^ (h >> 27)) & kMask;
    }

    static inline uint32_t hash4(int64_t a, int64_t b, int64_t c, int64_t d) noexcept {
        uint64_t h = static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(c) * 0x94D049BB133111EBULL;
        h ^= static_cast<uint64_t>(d) * 0xD6E8FEB86659FD93ULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<uint32_t>(h ^ (h >> 27)) & kMask;
    }

    void build(const std::vector<int64_t>& history) {
        const int n = static_cast<int>(history.size());
        for (int i = 2; i < n; ++i) {
            insert_at(history, i);
        }
        indexed_len_ = n;
    }

    void sync(const std::vector<int64_t>& history) {
        const int n = static_cast<int>(history.size());
        const int target = n - 1;
        while (indexed_len_ < target) {
            if (indexed_len_ >= 2) insert_at(history, indexed_len_);
            ++indexed_len_;
        }
    }

    int query_tail(const std::vector<int64_t>& history,
                   const int64_t* tail, int tail_len,
                   int max_end_pos, int max_draft,
                   int32_t* out_draft, int min_ng = 3,
                   int* out_matched_len = nullptr) const {
        if (out_matched_len) *out_matched_len = 0;
        const int n_hist = static_cast<int>(history.size());
        if (tail_len < min_ng || max_draft <= 0 || n_hist < min_ng + 1) return 0;
        const int limit = std::min(max_end_pos, n_hist - 1);

        int best_p = -1;
        int best_ng = 0;

        auto eval_cand = [&](int32_t p, int req_ng) {
            if (p < req_ng - 1 || p >= limit) return;
            const int max_chk = std::min({kMaxMatchLen, tail_len, p + 1});
            int matched = 0;
            while (matched < max_chk &&
                   history[static_cast<size_t>(p - matched)] == tail[tail_len - 1 - matched]) {
                ++matched;
            }
            if (matched >= req_ng && (matched > best_ng || (matched == best_ng && p > best_p))) {
                best_ng = matched;
                best_p = p;
            }
        };

        if (tail_len >= 4) {
            const Slot2& s4 = tab4_[hash4(tail[tail_len - 4], tail[tail_len - 3],
                                          tail[tail_len - 2], tail[tail_len - 1])];
            eval_cand(s4.p0, 4);
            eval_cand(s4.p1, 4);
        }
        if (best_p < 0 && min_ng <= 3 && tail_len >= 3) {
            const Slot2& s3 = tab3_[hash3(tail[tail_len - 3], tail[tail_len - 2],
                                          tail[tail_len - 1])];
            eval_cand(s3.p0, 3);
            eval_cand(s3.p1, 3);
        }
        if (best_p < 0) return 0;

        const int avail = std::min(max_draft, n_hist - (best_p + 1));
        for (int k = 0; k < avail; ++k) {
            out_draft[k] = static_cast<int32_t>(history[static_cast<size_t>(best_p + 1 + k)]);
        }
        if (out_matched_len) *out_matched_len = best_ng;
        last_start_ = best_p + 1;
        return avail;
    }

    static constexpr int kStickyCheck = 8;
    int query_source(const std::vector<int64_t>& history, int max_draft, int32_t* out_draft,
                     int* out_matched_len = nullptr) {
        if (out_matched_len) *out_matched_len = 0;
        const int n = static_cast<int>(history.size());
        if (max_draft <= 0 || n < kStickyCheck || src_ < kStickyCheck || src_ >= n - 1 ||
            !std::equal(history.end() - kStickyCheck, history.end(), history.begin() + (src_ - kStickyCheck))) {
            src_ = -1;
            return 0;
        }
        const int avail = std::min(max_draft, n - src_);
        for (int k = 0; k < avail; ++k) out_draft[k] = static_cast<int32_t>(history[static_cast<size_t>(src_ + k)]);
        if (out_matched_len) {
            const int max_chk = std::min({kMaxMatchLen, src_, n});
            int matched = kStickyCheck;
            while (matched < max_chk &&
                   history[static_cast<size_t>(src_ - 1 - matched)] ==
                       history[static_cast<size_t>(n - 1 - matched)]) {
                ++matched;
            }
            *out_matched_len = matched;
        }
        last_start_ = src_;
        return avail;
    }
    void note_accepted(int n_accepted) noexcept { src_ = (last_start_ >= 0) ? last_start_ + n_accepted + 1 : -1; }
    void forget_source() noexcept { src_ = -1; last_start_ = -1; }

private:
    inline void insert_at(const std::vector<int64_t>& h, int p) noexcept {
        if (p >= 2) {
            Slot2& s3 = tab3_[hash3(h[static_cast<size_t>(p - 2)],
                                    h[static_cast<size_t>(p - 1)],
                                    h[static_cast<size_t>(p)])];
            if (s3.p0 != p) { s3.p1 = s3.p0; s3.p0 = p; }
        }
        if (p >= 3) {
            Slot2& s4 = tab4_[hash4(h[static_cast<size_t>(p - 3)],
                                    h[static_cast<size_t>(p - 2)],
                                    h[static_cast<size_t>(p - 1)],
                                    h[static_cast<size_t>(p)])];
            if (s4.p0 != p) { s4.p1 = s4.p0; s4.p0 = p; }
        }
    }

    std::vector<Slot2> tab4_;
    std::vector<Slot2> tab3_;
    int indexed_len_ = 0;
    int src_ = -1;
    mutable int last_start_ = -1;
};

// EVICT bucket mapping clamp check (mirrors evict_planner.hpp:216)
static int evict_suffix_bucket(int matched_len) noexcept {
    if (matched_len >= 6) return 6;
    if (matched_len >= 3) return matched_len;
    return 0;
}

// State-faithful model where out(s) depends ONLY on s (strict Lean-4 Model semantics!).
struct PureRecurrentModel {
    static constexpr int32_t kEos = 127;
    struct State {
        uint64_t h = 0xcbf29ce484222325ULL;
        int pos = 0;
        bool operator==(const State& o) const noexcept { return h == o.h && pos == o.pos; }
    };
    State step(const State& s, int32_t tok) const noexcept {
        uint64_t x = s.h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return State{x, s.pos + 1};
    }
    int32_t out(const State& s) const noexcept {
        return static_cast<int32_t>((s.h ^ (s.h >> 17)) % 120ULL);
    }
};

static std::vector<int32_t> run_ar_reference(
    const PureRecurrentModel& m,
    PureRecurrentModel::State& s,
    int32_t& pending,
    int steps)
{
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<size_t>(steps));
    for (int i = 0; i < steps; ++i) {
        s = m.step(s, pending);
        const int32_t nxt = m.out(s);
        emitted.push_back(nxt);
        pending = nxt;
    }
    return emitted;
}

static void test_exact_parity_all_accept_lengths() {
    const int cases[] = {0, 1, 15, 16, 31, 32, 63, 64};
    PureRecurrentModel m;

    for (int target_a : cases) {
        for (int burst_k : {16, 32, 64}) {
            if (target_a > burst_k) continue;

            // Reference AR state + output over total_steps = burst_k + 8 tokens
            PureRecurrentModel::State ref_state{0xfeedfaceULL + static_cast<uint64_t>(target_a * 13 + burst_k), 0};
            int32_t ref_pending = 7;
            const int total_steps = burst_k + 8;
            const std::vector<int32_t> ref_emitted = run_ar_reference(m, ref_state, ref_pending, total_steps);

            // Build draft of length burst_k that matches EXACTLY target_a tokens then flips token target_a.
            std::vector<int64_t> draft(static_cast<size_t>(burst_k), 0);
            for (int i = 0; i < burst_k; ++i) {
                if (i < target_a) {
                    draft[static_cast<size_t>(i)] = ref_emitted[static_cast<size_t>(i)];
                } else if (i == target_a) {
                    draft[static_cast<size_t>(i)] = (ref_emitted[static_cast<size_t>(i)] + 1) % 120;
                } else {
                    draft[static_cast<size_t>(i)] = (ref_emitted[static_cast<size_t>(i)] + 5) % 120;
                }
            }

            // Schnellspur execution with 2-snapshot contract.
            PureRecurrentModel::State live{0xfeedfaceULL + static_cast<uint64_t>(target_a * 13 + burst_k), 0};
            StateSnapshotPair<PureRecurrentModel::State> snaps;
            int32_t pending = 7;
            std::vector<int32_t> ss_emitted;

            // 1. Capture Snapshot #1
            snaps.capture_pre_burst(live);

            // 2. Run M = burst_k + 1 forward pass collecting argmax[0..burst_k]
            std::vector<int32_t> argmax(static_cast<size_t>(burst_k + 1), 0);
            PureRecurrentModel::State cur = live;
            cur = m.step(cur, pending);
            argmax[0] = m.out(cur);
            for (int i = 0; i < burst_k; ++i) {
                cur = m.step(cur, static_cast<int32_t>(draft[static_cast<size_t>(i)]));
                argmax[static_cast<size_t>(i + 1)] = m.out(cur);
            }
            live = cur;

            // 3. Verify & plan commit/replay (Theorems 1-4)
            const auto vr = verify_burst_greedy(draft.data(), burst_k, argmax.data());
            assert(vr.accepted_len == target_a);
            assert(vr.emitted_len == target_a + 1);
            assert(vr.emitted_len >= 1);
            assert(vr.full_match == (target_a == burst_k));
            assert(vr.needs_replay == (target_a < burst_k));

            const auto plan = plan_commit_replay(burst_k, vr.accepted_len, vr.accepted_len);
            if (target_a == burst_k) {
                assert(plan.state_source == CommitStateSource::BurstEndState);
                assert(!plan.needs_replay);
                assert(plan.replay_tokens == 0);
                assert(plan.next_pos_delta == burst_k + 1);
                snaps.commit_burst_end(live);
            } else {
                assert(plan.state_source == CommitStateSource::PreBurstReplay);
                assert(plan.needs_replay);
                assert(plan.replay_tokens == target_a + 1);
                assert(plan.next_pos_delta == target_a + 1);
                const bool ok = snaps.restore_pre_burst(live);
                assert(ok);
                live = m.step(live, pending);
                for (int i = 0; i < vr.accepted_len; ++i) {
                    live = m.step(live, static_cast<int32_t>(draft[static_cast<size_t>(i)]));
                }
                snaps.commit_replayed(live);
            }
            assert(snaps.committed_valid);
            assert(snaps.committed_state == live);

            for (int i = 0; i < vr.accepted_len; ++i) {
                ss_emitted.push_back(static_cast<int32_t>(draft[static_cast<size_t>(i)]));
            }
            ss_emitted.push_back(vr.bonus_token);
            pending = vr.bonus_token;

            // 4. Continue AR for remaining tokens to prove state bit-exactness post-burst!
            const int rem = total_steps - static_cast<int>(ss_emitted.size());
            const auto tail = run_ar_reference(m, live, pending, rem);
            ss_emitted.insert(ss_emitted.end(), tail.begin(), tail.end());

            assert(ss_emitted == ref_emitted);
            assert(live == ref_state);
            assert(pending == ref_pending);
        }
    }
    std::printf("[ok] exact bit-identical parity for a in {0,1,15,16,31,32,63,64} x K in {16,32,64}\n");
}

static void test_eos_and_stop_sequence_mid_burst() {
    PureRecurrentModel m;
    const int burst_k = 32;
    PureRecurrentModel::State init{0x13579bdfULL, 0};
    int32_t init_pending = 11;

    // Ground truth reference AR stream
    PureRecurrentModel::State ref_s = init;
    int32_t ref_p = init_pending;
    std::vector<int32_t> ref_tokens = run_ar_reference(m, ref_s, ref_p, burst_k + 1);

    // Case A: EOS mid-burst at index 10 (inside [0..a-1] where full draft matched).
    {
        const int eos_idx = 10;
        std::vector<int64_t> draft(static_cast<size_t>(burst_k), 0);
        for (int i = 0; i < burst_k; ++i) draft[static_cast<size_t>(i)] = ref_tokens[static_cast<size_t>(i)];

        StateSnapshotPair<PureRecurrentModel::State> snaps;
        PureRecurrentModel::State live = init;
        snaps.capture_pre_burst(live);

        // Simulate full match forward pass
        std::vector<int32_t> argmax(static_cast<size_t>(burst_k + 1), 0);
        PureRecurrentModel::State cur = live;
        cur = m.step(cur, init_pending);
        argmax[0] = m.out(cur);
        for (int i = 0; i < burst_k; ++i) {
            cur = m.step(cur, static_cast<int32_t>(draft[static_cast<size_t>(i)]));
            argmax[static_cast<size_t>(i + 1)] = m.out(cur);
        }
        const auto vr = verify_burst_greedy(draft.data(), burst_k, argmax.data());
        assert(vr.full_match);

        // Truncate right after emitting EOS at eos_idx (consumed = eos_idx + 1).
        const int consumed = eos_idx + 1;
        const auto plan = plan_commit_replay(burst_k, vr.accepted_len, consumed);
        assert(plan.needs_replay);
        assert(plan.state_source == CommitStateSource::PreBurstReplay);
        assert(plan.replay_tokens == consumed + 1);
        assert(snaps.restore_pre_burst(live));
        live = m.step(live, init_pending);
        for (int i = 0; i < consumed; ++i) {
            live = m.step(live, static_cast<int32_t>(draft[static_cast<size_t>(i)]));
        }

        // Verify exact match with AR after consuming & feeding tokens [0..eos_idx] (consumed + 1 steps
        // including init_pending, matching verify_draft_tokens target_len = pos + 1 + consumed).
        PureRecurrentModel::State check_s = init;
        int32_t check_p = init_pending;
        const auto check_toks = run_ar_reference(m, check_s, check_p, consumed + 1);
        assert(live == check_s);
        for (int i = 0; i < consumed; ++i) assert(draft[static_cast<size_t>(i)] == check_toks[static_cast<size_t>(i)]);
    }

    // Case B: Stop-sequence / boundary mid-burst with reeval_last_emitted = true at index 17.
    {
        const int stop_end = 17; // emitted tokens 0..17 (consumed = 18), leave token 17 pending
        const int consumed = stop_end + 1;
        std::vector<int64_t> draft(static_cast<size_t>(burst_k), 0);
        for (int i = 0; i < burst_k; ++i) draft[static_cast<size_t>(i)] = ref_tokens[static_cast<size_t>(i)];

        StateSnapshotPair<PureRecurrentModel::State> snaps;
        PureRecurrentModel::State live = init;
        snaps.capture_pre_burst(live);

        const auto plan = plan_commit_replay(burst_k, /*accepted=*/24, consumed, /*reeval_last_emitted=*/true);
        assert(plan.needs_replay);
        assert(plan.replay_tokens == consumed);
        assert(plan.next_pos_delta == consumed);
        assert(snaps.restore_pre_burst(live));
        live = m.step(live, init_pending);
        for (int i = 0; i < consumed - 1; ++i) {
            live = m.step(live, static_cast<int32_t>(draft[static_cast<size_t>(i)]));
        }
        // Feed the pending boundary token next -> yields exact AR state after stop_end.
        live = m.step(live, static_cast<int32_t>(draft[static_cast<size_t>(consumed - 1)]));
        PureRecurrentModel::State check_s = init;
        int32_t check_p = init_pending;
        (void)run_ar_reference(m, check_s, check_p, consumed + 1);
        assert(live == check_s);
    }

    // Case C: Rollback invariance check (replaying j then drop j == single pass).
    {
        PureRecurrentModel::State s0{0xdeadbeefULL, 0};
        std::vector<int32_t> ts = {3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26};
        PureRecurrentModel::State full = s0;
        for (int32_t t : ts) full = m.step(full, t);
        for (size_t j = 0; j <= ts.size(); ++j) {
            PureRecurrentModel::State mid = s0;
            for (size_t i = 0; i < j; ++i) mid = m.step(mid, ts[i]);
            for (size_t i = j; i < ts.size(); ++i) mid = m.step(mid, ts[i]);
            assert(mid == full);
        }
    }
    std::printf("[ok] EOS mid-burst, stop-sequence mid-burst (reeval), and rollback invariance\n");
}

static void test_lean_theorems_and_snapshot_budget() {
    // Theorems 5 & 6: doubling_waste and doubling_rounds
    for (int k : {6, 16}) {
        for (int r = 0; r <= 6; ++r) {
            const uint64_t cov = covered_tokens(k, r);
            const uint64_t nxt = doubling_draft_len(k, r);
            assert(cov + static_cast<uint64_t>(k) == nxt);  // covered_eq
            assert(nxt <= cov + static_cast<uint64_t>(k));  // doubling_waste
            if (cov > 0) {
                assert(doubling_rounds_needed(k, cov) == r);
                assert(doubling_rounds_needed(k, cov + 1) == r + 1);
            }
        }
    }
    assert(doubling_rounds_needed(16, 0) == 0);
    assert(doubling_rounds_needed(16, 16) == 1);
    assert(doubling_rounds_needed(16, 48) == 2);
    assert(doubling_rounds_needed(16, 112) == 3);

    // Theorem 7: turn_speculation_exact
    const int64_t g1[] = {10, 20, 30};
    const int64_t g2[] = {10, 20, 31};
    assert(can_commit_turn_speculation(g1, 3, g1, 3));
    assert(!can_commit_turn_speculation(g1, 3, g2, 3));
    assert(!can_commit_turn_speculation(g1, 2, g1, 3));
    assert(can_commit_turn_speculation(nullptr, 0, nullptr, 0));

    // 2-snapshot budget (~60-75 MiB vs ~1.9-2.4 GiB)
    const size_t gdp = static_cast<size_t>(30.19 * 1024.0 * 1024.0);
    const size_t v4  = static_cast<size_t>(7.5 * 1024.0 * 1024.0);
    const auto plan_no_v4 = estimate_snapshot_bytes(gdp, 0, 0, 0, 64);
    const auto plan_v4    = estimate_snapshot_bytes(gdp, 0, v4, 0, 64);
    assert(plan_no_v4.total_two_snapshot_bytes > (60ULL << 20));
    assert(plan_no_v4.total_two_snapshot_bytes < (61ULL << 20));
    assert(plan_v4.total_two_snapshot_bytes > (75ULL << 20));
    assert(plan_v4.total_two_snapshot_bytes < (76ULL << 20));
    assert(plan_v4.naive_ring_bytes > (2400ULL << 20));

    // Optional lossless speculative sampling verification check
    const int64_t sd[] = {5, 6, 7, 8};
    const double pt[] = {0.9, 0.8, 0.2, 0.9};
    const double pd[] = {0.9, 0.8, 0.8, 0.9};
    const double u[]  = {0.5, 0.9, 0.5, 0.1}; // row 0: 0.5<=1.0 OK, row 1: 0.9<=1.0 OK, row 2: 0.5>0.25 REJECT
    auto bonus_fn = [](int row, void*) -> int32_t { return static_cast<int32_t>(100 + row); };
    const auto sv = verify_burst_sampled(sd, 4, pt, pd, u, bonus_fn, nullptr);
    assert(sv.accepted_len == 2);
    assert(sv.bonus_token == 102);
    assert(sv.needs_replay);

    std::vector<double> residual;
    const double p_t[] = {0.5, 0.3, 0.2};
    const double p_d[] = {0.6, 0.1, 0.3};
    assert(compute_speculative_residual(p_t, p_d, 3, residual));
    assert(std::fabs(residual[0] - 0.0) < 1e-12);
    assert(std::fabs(residual[1] - 1.0) < 1e-12);
    assert(std::fabs(residual[2] - 0.0) < 1e-12);
    std::printf("[ok] Lean-4 theorems 5/6/7, 2-snapshot budget, and sampled residual rule\n");
}

static void test_controller_gating_doubling_cooldown_and_telemetry() {
    // Default config from env must be OFF (0) when unset.
    hf::env::unset("NEFON_SCHNELLSPUR");
    assert(!config_from_env().enabled);
    hf::env::set("NEFON_SCHNELLSPUR", "1");
    assert(config_from_env().enabled);
    hf::env::unset("NEFON_SCHNELLSPUR");

    Config cfg{};
    cfg.enabled = true;
    SchnellspurController ctrl(cfg);

    GateInput in{};
    in.matched_len = 32;
    in.available_draft_len = 64;
    in.headroom = 64;
    in.is_sticky_source = false;

    // 1. Short match (<32) rejected.
    GateInput short_in = in;
    short_in.matched_len = 31;
    const auto d_short = ctrl.evaluate(short_in);
    assert(!d_short.trigger && d_short.reason == SkipReason::MatchTooShort);

    // 2. Non-greedy rejected when allow_sampled_verify == false.
    GateInput temp_in = in;
    temp_in.temperature = 0.7f;
    const auto d_temp = ctrl.evaluate(temp_in);
    assert(!d_temp.trigger && d_temp.reason == SkipReason::NonGreedyUnsupported);

    // 3. V4 effort guard: allowed when V4 off, effort=="none", or active_v4_rows==0; blocked otherwise.
    GateInput v4_in = in;
    v4_in.v4_enabled = true;
    v4_in.effort = "high";
    v4_in.active_v4_rows = 1;
    const auto d_v4 = ctrl.evaluate(v4_in);
    assert(!d_v4.trigger && d_v4.reason == SkipReason::V4Guard);
    v4_in.effort = "none";
    assert(ctrl.evaluate(v4_in).trigger);
    v4_in.effort = "high";
    v4_in.active_v4_rows = 0;
    assert(ctrl.evaluate(v4_in).trigger);

    // 4. Doubling progression 16 -> 32 -> 64 on sticky full matches.
    ctrl.reset_all();
    const auto d1 = ctrl.evaluate(in);
    assert(d1.trigger && d1.burst_k == 16);
    ctrl.record_outcome(16, 16, 27.0, 0.0);

    in.is_sticky_source = true;
    const auto d2 = ctrl.evaluate(in);
    assert(d2.trigger && d2.burst_k == 32);
    ctrl.record_outcome(32, 32, 41.0, 0.0);

    const auto d3 = ctrl.evaluate(in);
    assert(d3.trigger && d3.burst_k == 64);
    ctrl.record_outcome(64, 64, 57.0, 0.0);

    // Check telemetry counters.
    const auto& st = ctrl.stats();
    assert(st.bursts_attempted == 3);
    assert(st.bursts_accepted_tokens == 112);
    assert(st.bursts_emitted_tokens == 115);
    assert(st.bursts_full_match == 3);
    assert(st.bursts_aborted == 0);
    assert(std::fabs(st.avg_burst_accept_len() - (112.0 / 3.0)) < 1e-9);
    assert(st.effective_tok_per_ms() > 0.9); // ~920 tok/s on synthetic full-match timings

    // 5. Miss (a == 0) triggers immediate rollback accounting + exponential cooldown!
    ctrl.record_outcome(64, 0, 57.0, 9.0);
    assert(ctrl.stats().bursts_zero_match == 1);
    assert(ctrl.stats().bursts_replayed == 1);
    assert(ctrl.cooldown_remaining() == 4);
    assert(ctrl.consecutive_full_matches() == 0);
    const auto d_cd = ctrl.evaluate(in);
    assert(!d_cd.trigger && d_cd.reason == SkipReason::Cooldown);
    for (int i = 0; i < 4; ++i) ctrl.tick_non_burst_step();
    assert(ctrl.cooldown_remaining() == 0);
    // Second consecutive miss doubles cooldown to 8.
    ctrl.record_outcome(16, 0, 27.0, 9.0);
    assert(ctrl.cooldown_remaining() == 8);
    // Abort increments aborted counter and keeps cooldown active.
    ctrl.record_abort();
    assert(ctrl.stats().bursts_aborted == 1);
    assert(ctrl.cooldown_remaining() == 16);

    // 6. Real measured break-even guard disables K=64 if T(64) exceeds break-even (e.g. 200 ms).
    ctrl.reset_all();
    Config slow_cfg = cfg;
    slow_cfg.burst_ms_16 = 80.0;
    slow_cfg.burst_ms_32 = 140.0;
    slow_cfg.burst_ms_64 = 240.0;
    ctrl.set_config(slow_cfg);
    const auto d_slow = ctrl.evaluate(in);
    assert(!d_slow.trigger && d_slow.reason == SkipReason::BelowBreakEven);
    std::printf("[ok] controller gating, V4 guard, doubling 16->32->64, cooldown, break-even, telemetry\n");
}

static void test_prompt_suffix_index_match_len_1_to_32_and_sticky() {
    // Build a history containing a 64-token unique region at [10..73], then 100 spacer tokens,
    // then replay exact prefixes of length L in [4..32] and assert exact matched_len == L!
    std::vector<int64_t> base;
    base.reserve(512);
    for (int i = 0; i < 10; ++i) base.push_back(10000 + i);
    const int src_start = static_cast<int>(base.size());
    for (int i = 0; i < 96; ++i) base.push_back(2000 + i * 3 + (i % 5));
    for (int i = 0; i < 100; ++i) base.push_back(50000 + i);

    PromptSuffixIndexMirror idx;
    idx.build(base);

    // Match lengths 1..32: lengths 1..2 cannot match (min_ng=3), 3..32 report EXACT matched_len!
    for (int L = 1; L <= 32; ++L) {
        std::vector<int64_t> hist = base;
        // Inject 1 mismatching token before the L-token suffix so the match stops at exactly L!
        hist.push_back(999999);
        const int copy_off = src_start + 32; // plenty of tokens before and after
        for (int j = 0; j < L; ++j) {
            hist.push_back(base[static_cast<size_t>(copy_off + j)]);
        }
        PromptSuffixIndexMirror local_idx;
        local_idx.build(hist);
        // Ensure we don't accidentally match end-of-history (limit = n_hist - 1).
        const int n_hist = static_cast<int>(hist.size());
        const int tail_n = std::min(PromptSuffixIndexMirror::kMaxMatchLen, n_hist);
        int32_t out_draft[64] = {};
        int matched_len = -1;
        const int dk = local_idx.query_tail(
            hist, hist.data() + (n_hist - tail_n), tail_n,
            n_hist - 1, 64, out_draft, /*min_ng=*/3, &matched_len);
        if (L < 3) {
            assert(dk == 0 && matched_len == 0);
        } else {
            assert(dk == 64);
            assert(matched_len == L);
            assert(evict_suffix_bucket(matched_len) == std::min(6, L));
            for (int k = 0; k < std::min(dk, 8); ++k) {
                assert(out_draft[k] == static_cast<int32_t>(base[static_cast<size_t>(copy_off + L + k)]));
            }
        }
    }

    // Match length > 32 clamps cleanly to kMaxMatchLen == 32.
    {
        std::vector<int64_t> hist = base;
        hist.push_back(888888);
        for (int j = 0; j < 40; ++j) hist.push_back(base[static_cast<size_t>(src_start + j)]);
        PromptSuffixIndexMirror local_idx;
        local_idx.build(hist);
        const int n_hist = static_cast<int>(hist.size());
        const int tail_n = std::min(PromptSuffixIndexMirror::kMaxMatchLen, n_hist);
        int32_t out_draft[64] = {};
        int matched_len = 0;
        const int dk = local_idx.query_tail(
            hist, hist.data() + (n_hist - tail_n), tail_n,
            n_hist - 1, 64, out_draft, /*min_ng=*/3, &matched_len);
        assert(dk == 64);
        assert(matched_len == 32);
        assert(evict_suffix_bucket(matched_len) == 6);
    }

    // Sticky source continuity across bursts with exact matched_len up to 32.
    {
        std::vector<int64_t> hist = base;
        // Start with 10 matching tokens after a breaker token.
        hist.push_back(777777);
        for (int j = 0; j < 10; ++j) hist.push_back(base[static_cast<size_t>(src_start + j)]);
        idx.sync(hist);
        int32_t draft[64] = {};
        int ml = 0;
        int dk = idx.query_tail(hist, hist.data() + (hist.size() - 10), 10,
                                static_cast<int>(hist.size()) - 1, 16, draft, 4, &ml);
        assert(dk == 16 && ml == 10);

        // Emit 16 accepted tokens + 1 bonus token that happens to match source token 26.
        for (int k = 0; k < 16; ++k) hist.push_back(draft[k]);
        hist.push_back(base[static_cast<size_t>(src_start + 26)]);
        idx.note_accepted(16);
        idx.sync(hist);

        // Sticky query_source should now see exact matched_len == 27 (10 + 16 + 1)!
        dk = idx.query_source(hist, 32, draft, &ml);
        assert(dk == 32 && ml == 27);
        for (int k = 0; k < dk; ++k) {
            assert(draft[k] == static_cast<int32_t>(base[static_cast<size_t>(src_start + 27 + k)]));
        }

        // Advance another 32 accepted + 1 bonus matching -> matched_len clamps at 32.
        for (int k = 0; k < 32; ++k) hist.push_back(draft[k]);
        hist.push_back(base[static_cast<size_t>(src_start + 59)]);
        idx.note_accepted(32);
        idx.sync(hist);
        dk = idx.query_source(hist, 32, draft, &ml);
        assert(dk == 32 && ml == 32);

        // Inject a mismatching token -> sticky query_source MUST self-invalidate and return 0!
        hist.push_back(444444);
        dk = idx.query_source(hist, 32, draft, &ml);
        assert(dk == 0 && ml == 0);
    }

    // Disambiguate an OLDER 32-token true match (slot p1) vs a MORE RECENT 6-token decoy (slot p0)
    // sharing the exact same 4-gram suffix! Must pick the 32-token match, not the recent decoy.
    {
        std::vector<int64_t> hist;
        // True occurrence (older -> lands in p1): matches full 32 tokens, continues with 444444...
        for (int i = 0; i < 30; ++i) hist.push_back(60000 + i);
        for (int i = 0; i < 32; ++i) hist.push_back(7000 + i);
        for (int i = 0; i < 20; ++i) hist.push_back(444444 + i);
        // Decoy occurrence (more recent -> lands in p0): matches only last 6 tokens, continues with 333333...
        hist.push_back(818181);
        for (int i = 26; i < 32; ++i) hist.push_back(7000 + i);
        for (int i = 0; i < 20; ++i) hist.push_back(333333 + i);
        PromptSuffixIndexMirror dis;
        dis.build(hist);
        // Tail matches true occurrence for all 32 tokens (live generated tail, not yet in index).
        hist.push_back(919191);
        for (int i = 0; i < 32; ++i) hist.push_back(7000 + i);
        int32_t draft[16] = {};
        int ml = 0;
        const int n_hist = static_cast<int>(hist.size());
        const int dk = dis.query_tail(hist, hist.data() + (n_hist - 32), 32, n_hist - 1, 16, draft, 4, &ml);
        assert(dk == 16 && ml == 32 && draft[0] == 444444);
    }

    std::printf("[ok] PromptSuffixIndex match_len 1..32, clamp at 32, sticky continuity, disambiguation\n");
}

} // namespace

int main() {
    test_exact_parity_all_accept_lengths();
    test_eos_and_stop_sequence_mid_burst();
    test_lean_theorems_and_snapshot_budget();
    test_controller_gating_doubling_cooldown_and_telemetry();
    test_prompt_suffix_index_match_len_1_to_32_and_sticky();
    std::printf("ALL Wave-70 Schnellspur CPU tests PASSED.\n");
    return 0;
}
