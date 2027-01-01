// Wave-121 Track A: FastLoop round as one captured graph (CPU only, no HIP).
// The simulator executes the same GraphRoundPlan the engine walks during capture, and the same bridge
// helpers the device kernels call. It models data flow and GDP state, not the trunk kernels.
#include "nemochonk_fastloop_m8_fused.hpp"
#include "fastloop_m8_wavefront_v1.hpp"
#include "json.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace ff = hf::nemochonk::fastloop_m8_fused;
namespace ref = hf::nemochonk::fastloop_m8;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

namespace {
constexpr int kDk = 128, kDv = 64, kR = 3, kVocab = 1000;
using State = std::vector<float>;
using Row = ref::GdpH3DeltaLogRow;

int32_t truth(int pos) { return 10 + (pos * 37) % 900; }
int32_t wrong(int pos) { return truth(pos) + 1; }

// One serial GDP step. The update depends on the token and its position.
Row gdp_step(State& s, int32_t tok, int pos) {
    std::mt19937 rng(static_cast<uint32_t>(tok * 8191 + pos));
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> k(size_t(kR * kDk)), v(size_t(kR * kDv));
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    const float beta[kR] = {0.6f, 0.4f, 0.7f};
    Row row;
    ref::gdp_h3_step_single_head(s, nullptr, k.data(), v.data(), 0.97f, beta, kDk, kDv, kR, nullptr, &row);
    return row;
}
bool same(const State& a, const State& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
void replay(State& s, const std::vector<Row>& log, int first, int count) {
    const std::vector<Row> part(log.begin() + first, log.begin() + first + count);
    State out = s;
    CHECK(ref::gdp_h3_commit_prefix_2slot(s, out, part, count, kDk, kDv, kR));
    s.swap(out);
}

struct Device {
    std::array<int32_t, 8> toks{}, argmax{};
    std::array<int32_t, 8> hid_pos{};          // position whose hidden sits in each verify_hiddens row
    std::array<int, 8> hid_depth{};            // 1 or 2
    std::array<int32_t, 4> ghost{};            // tokens whose r=1 inputs fill the per-layer ghost slots
    State canon, shadow;                       // each slot already contains row 0 of its window
    std::vector<Row> log = std::vector<Row>(8); // index i holds window row i+1, back window at 4
    int32_t tok_in = -1, kv_pos = -1, back_pos = -1, raw_guess = -1;
    std::array<int32_t, 3> drafts{};
    int launches = 0, syncs = 0;
};
struct Script { int draft_wrong = -1; bool guess_wrong = false; int32_t guess_raw = -1; };

void r1_trunk(Device& d, State& s, int row0, int pos0) {
    const size_t o = size_t(row0);
    for (size_t i = 0; i < 4; ++i) {
        State tmp = s;
        if (i == 0) {
            (void)gdp_step(s, d.toks[o], pos0);
        } else {
            for (size_t j = 1; j < i; ++j) (void)gdp_step(tmp, d.toks[o + j], pos0 + int(j));
            d.log[o + i - 1] = gdp_step(tmp, d.toks[o + i], pos0 + int(i));
        }
        d.ghost[i] = d.toks[o + i];
        d.hid_pos[o + i] = pos0 + int(i);
        d.hid_depth[o + i] = 1;
    }
}
int32_t r1_guess(const Script& s, int pos) {
    return s.guess_raw >= 0 ? s.guess_raw : s.guess_wrong ? wrong(pos) : truth(pos);
}

// One cudaGraphLaunch. d.toks[0..3] is the only host input.
void launch(Device& d, const ff::GraphRoundPlan& plan, int p, const Script& s) {
    ++d.launches;
    for (int i = 0; i < plan.n; ++i) {
        switch (plan.ops[size_t(i)]) {
        case ff::GraphOp::PromoteBack:
            for (size_t r = 0; r < 4; ++r) { d.hid_pos[r] = d.hid_pos[r + 4]; d.hid_depth[r] = d.hid_depth[r + 4]; }
            d.canon = d.shadow;
            for (size_t r = 0; r < 3; ++r) d.log[r] = d.log[r + 4];
            break;
        case ff::GraphOp::FrontTrunkR1: r1_trunk(d, d.canon, 0, p); break;
        case ff::GraphOp::GuessHead: d.argmax[7] = r1_guess(s, p + 4); break;
        case ff::GraphOp::DraftPrep:
            for (size_t r = 0; r < 4; ++r) CHECK(d.hid_pos[r] == p + int(r) && d.hid_depth[r] == 1);
            break;
        case ff::GraphOp::DraftSeed:
            d.raw_guess = d.argmax[7];
            d.tok_in = ff::bridge_token(d.raw_guess, kVocab);
            d.kv_pos = ff::bridge_draft_kv_pos(p);
            d.back_pos = ff::bridge_back_pos(p);
            break;
        case ff::GraphOp::DraftChain:
            CHECK(d.kv_pos == p + 3);
            for (int k = 0; k < 3; ++k) d.drafts[size_t(k)] = k == s.draft_wrong ? wrong(p + 5 + k) : truth(p + 5 + k);
            break;
        case ff::GraphOp::BridgeTokens:
            d.toks[4] = d.tok_in;
            for (size_t k = 0; k < 3; ++k) d.toks[5 + k] = ff::bridge_token(d.drafts[k], kVocab);
            break;
        case ff::GraphOp::ShadowFork:
            d.shadow = d.canon;
            replay(d.shadow, d.log, 0, 3);
            break;
        case ff::GraphOp::FusedTrunk: {
            CHECK(d.back_pos == p + 4);
            const State canon = d.canon;
            // Front r=2 first: its ghost inputs must still be those of rows 0..3.
            for (size_t r = 0; r < 4; ++r) CHECK(d.ghost[r] == d.toks[r]);
            r1_trunk(d, d.shadow, 4, p + 4);
            for (size_t r = 0; r < 4; ++r) { d.hid_pos[r] = p + int(r); d.hid_depth[r] = 2; }
            CHECK(same(d.canon, canon));
            break;
        }
        case ff::GraphOp::HeadM8: {
            bool good = true;
            for (size_t r = 0; r < 4; ++r) {
                CHECK(d.hid_depth[r] == 2 && d.hid_depth[r + 4] == 1);
                good = good && d.toks[r] == truth(p + int(r));
                d.argmax[r] = good ? truth(p + int(r) + 1) : 7;
            }
            for (size_t r = 4; r < 8; ++r) d.argmax[r] = r1_guess(Script{}, p + int(r) + 1);
            break;
        }
        case ff::GraphOp::CommitFront:
            for (size_t r = 0; r < 4; ++r) CHECK(d.hid_depth[r] == 2);
            break;
        case ff::GraphOp::HostSync: ++d.syncs; break;
        }
    }
}

// Host loop around the graph. Mirrors forward_chunk, speculative_step and the draft_mtp intercept.
struct Host {
    Device d;
    ff::ExecWindow win;
    ff::FusedController ctl;
    State serial;                              // state after every committed token
    int p = 64;
    std::vector<int32_t> out;
    Host() : serial(size_t(kDk * kDv), 0.25f) {
        d.canon = serial;
        ctl.set_enabled(true);
        ctl.set_exec(true);
        ctl.set_graph(true);
    }
    // accept: rows the host-drafted window should commit. A promoted window ignores it.
    int round(int accept, const Script& s) {
        std::array<int64_t, 4> ids{};
        for (int i = 0; i < 4; ++i) ids[size_t(i)] = i == accept ? wrong(p + i) : truth(p + i);
        if (win.pos == p) ids = win.tokens;
        const bool promote = win.matches(p, ids.data(), 3, 5);
        for (size_t i = 0; i < 4; ++i) d.toks[i] = static_cast<int32_t>(ids[i]);
        const auto plan = ff::build_graph_round_plan(promote);
        launch(d, plan, p, s);
        ctl.record_graph_launch(out.empty(), promote);
        win.tokens = ff::graph_back_tokens(d.raw_guess, d.drafts, kVocab);
        win.micro = 3;
        win.effort = 5;
        int a = 1;
        while (a < 4 && d.toks[size_t(a)] == d.argmax[size_t(a - 1)]) ++a;
        const int32_t next = d.argmax[size_t(a - 1)];
        replay(d.canon, d.log, 0, a - 1);
        for (int i = 0; i < a; ++i) {
            CHECK(d.argmax[size_t(i)] == truth(p + i + 1));
            out.push_back(d.argmax[size_t(i)]);
            (void)gdp_step(serial, truth(p + i), p + i);
        }
        CHECK(same(d.canon, serial));
        const bool promoted = win.finish(p, a, next);
        ctl.record_exec(true, promoted);
        p += a;
        return a;
    }
};

void test_plan() {
    for (bool promote : {false, true}) {
        const auto good = ff::build_graph_round_plan(promote);
        CHECK(ff::graph_round_plan_ok(good) && good.mid_pass_host_syncs() == 0);
        CHECK(good.count(ff::GraphOp::FusedTrunk) == 1 && good.count(ff::GraphOp::HeadM8) == 1);
        CHECK(good.count(ff::GraphOp::FrontTrunkR1) == (promote ? 0 : 1));
        // Every step is needed: dropping one, or adding a host sync, must fail validation.
        for (int drop = 0; drop < good.n; ++drop) {
            ff::GraphRoundPlan bad{};
            for (int i = 0; i < good.n; ++i) if (i != drop) bad.add(good.ops[size_t(i)]);
            CHECK(!ff::graph_round_plan_ok(bad));
        }
        auto synced = good;
        synced.add(ff::GraphOp::HostSync);
        CHECK(!ff::graph_round_plan_ok(synced) && synced.mid_pass_host_syncs() == 1);
    }
    int combine = 0, norm = 0, fused = 0;
    for (int b = 0; b < ff::kTrunkBlocks; ++b) {
        if (!ff::block_is_fused(b)) continue;
        ++fused;
        combine += ff::front_exit(b) == ff::FrontExit::MacroCombine;
        norm += ff::front_exit(b) == ff::FrontExit::FinalNorm;
    }
    CHECK(fused == 38 && combine == 1 && norm == 1);
    CHECK(ff::front_exit(37) == ff::FrontExit::MacroCombine && ff::front_exit(39) == ff::FrontExit::FinalNorm);
    CHECK(ff::wy_shadow_bytes_m8() == 32561664ULL && ff::wy_shadow_bytes_m8() <= 32675725ULL);
    CHECK(ff::fused_extra_permanent_bytes() == 0ULL);
}

void test_sequence() {
    Host h;
    // The scripted error in round t's drafts decides what round t+1 accepts after a promotion.
    const int expect[5] = {4, 4, 2, 4, 1};
    const int draft_wrong[5] = {-1, 1, -1, 0, -1};
    for (int t = 0; t < 5; ++t) {
        const bool steady = h.win.pos == h.p;
        CHECK(steady == (t == 1 || t == 2 || t == 4));
        const auto back = h.d.toks;
        CHECK(h.round(4, Script{draft_wrong[t]}) == expect[t]);
        if (steady) for (size_t i = 0; i < 4; ++i) CHECK(h.d.toks[i] == back[i + 4]);
    }
    CHECK(h.p == 64 + 15 && h.out.size() == 15 && h.d.launches == 5 && h.d.syncs == 0);
    for (int i = 0; i < 15; ++i) CHECK(h.out[size_t(i)] == truth(65 + i));
    const auto j = nlohmann::json::parse(ff::fused_telemetry_json(h.ctl.telemetry()));
    CHECK(j["emitter_mode"] == "graph" && j["graph_launches"] == 5 && j["graph_captures"] == 1 && j["graph_hits"] == 4);
    CHECK(j["graph_steady_rounds"] == 3 && j["graph_refill_rounds"] == 2 && j["mid_pass_host_syncs"] == 0);
    CHECK(j["exec_promotions"] == 3 && j["exec_rollbacks"] == 2);
}

void test_cutoffs() {
    // a = 0 is the entry state. The engine itself always commits at least the pending token.
    for (int a = 0; a <= 8; ++a) {
        Host h;
        const State entry = h.serial;
        int done = 0;
        if (a == 0) {
            CHECK(same(h.d.canon, entry));
        } else if (a <= 4) {
            done = h.round(a, Script{});
        } else {
            done = h.round(4, Script{a == 8 ? -1 : a - 5});
            CHECK(h.win.pos == h.p);
            done += h.round(4, Script{});
        }
        State want = entry;
        for (int i = 0; i < a; ++i) (void)gdp_step(want, truth(64 + i), 64 + i);
        CHECK(done == a && h.p == 64 + a && same(h.d.canon, want));
    }
}

void test_r1_guess_never_commits() {
    // A wrong or out-of-vocabulary r=1 guess loses the promotion and nothing else.
    for (const Script& s : {Script{-1, true, -1}, Script{-1, false, kVocab + 5}}) {
        Host h;
        CHECK(h.round(4, s) == 4 && h.win.pos == -1);
        CHECK(h.round(4, Script{}) == 4 && h.win.pos == h.p);
    }
    CHECK(ff::graph_back_tokens(5, {1, 2, 3}, kVocab) == (std::array<int64_t, 4>{5, 1, 2, 3}));
    CHECK(ff::graph_back_tokens(5, {1, -1, 3}, kVocab)[0] == -1);
    CHECK(ff::bridge_token(-1, kVocab) == 0 && ff::bridge_token(kVocab, kVocab) == 0 && ff::bridge_token(9, kVocab) == 9);
}

void test_cache() {
    ff::GraphCache<int, 3> cache;
    ff::FastLoopM8FusedGraphKey k{};
    CHECK(cache.find(k) == nullptr);
    cache.store(cache.victim(), 1, k);
    CHECK(cache.find(k) && cache.find(k)->exec == 1);
    std::vector<ff::FastLoopM8FusedGraphKey> miss(8, k);
    miss[0].promote = true;
    miss[1].mtp_draft_regime = 17;
    miss[2].regime = 3;
    miss[3].v4_r1_k_micro = 3;
    miss[4].banned_tok = 11;
    miss[5].v4_gate_tau = 0.5f;
    miss[6].emitter_version += 1;
    miss[7].tag ^= 1u;
    for (const auto& m : miss) CHECK(m != k && m.hash() != k.hash() && cache.find(m) == nullptr);
    cache.store(cache.victim(), 2, miss[0]);
    cache.store(cache.victim(), 3, miss[1]);
    CHECK(cache.find(k) && cache.find(miss[1]));
    auto& old = cache.victim();
    CHECK(old.exec == 2);
    cache.store(old, 4, miss[2]);
    CHECK(!cache.find(miss[0]) && cache.find(k)->exec == 1 && cache.find(miss[2])->exec == 4);
}

void test_default_off() {
    ff::FusedController c;
    const auto json = [&] { return ff::fused_telemetry_json(c.telemetry()); };
    c.set_graph(true);
    CHECK(!c.graph_enabled());                 // needs FUSED and EXEC
    c.set_enabled(true);
    c.set_graph(true);
    CHECK(!c.graph_enabled());                 // still needs EXEC
    c.set_exec(true);
    c.set_graph(false);
    const auto off = json();
    c.record_graph_launch(true, true);
    c.record_graph_fallback(true);
    c.record_mid_pass_host_sync();
    CHECK(json() == off && off.find("graph_") == std::string::npos && off.find("mid_pass") == std::string::npos);
    CHECK(nlohmann::json::parse(off)["emitter_mode"] == "eager" && !c.graph_usable());
    c.set_graph(true);
    CHECK(c.graph_usable());
    c.record_mid_pass_host_sync();
    c.record_graph_fallback(false);
    CHECK(c.graph_usable());
    c.record_graph_fallback(true);
    CHECK(c.graph_enabled() && !c.graph_usable());
    const auto j = nlohmann::json::parse(json());
    CHECK(j["graph_fallbacks"] == 2 && j["graph_capture_failures"] == 1 && j["mid_pass_host_syncs"] == 1);
}
}  // namespace

int main() {
    test_plan();
    test_sequence();
    test_cutoffs();
    test_r1_guess_never_commits();
    test_cache();
    test_default_off();
    std::puts("PASS W121-A plan, 4/4/2/4/1 handoff, 9/9 cutoffs 0-ULP, guess isolation, cache, default off");
}
