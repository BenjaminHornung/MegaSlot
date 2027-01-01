#include "nemochonk_fastloop_m8_fused.hpp"
#include "fastloop_m8_wavefront_v1.hpp"
#include "json.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace ff = hf::nemochonk::fastloop_m8_fused;
namespace ref = hf::nemochonk::fastloop_m8;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

int main() {
    ff::FusedController ctl;
    ctl.set_exec(true);
    CHECK(!ctl.exec_enabled());
    ctl.set_enabled(true);
    ctl.set_exec(false);
    auto stats = [&] { return nlohmann::json::parse(ff::fused_telemetry_json(ctl.telemetry())); };
    const auto off = stats();
    ctl.record_exec(true, true);
    ctl.record_exec(false, false);
    CHECK(stats() == off && off["emitter_mode"] == "plan");
    ctl.set_exec(true);
    const auto mask = ff::build_dsa_write_mask_m8(4096, 8192);
    for (int i = 0; i < 8; ++i)
        CHECK(ff::dsa_store_row(i, mask.write_pos.data(), 4096, 8192) == (i < 4 ? -1 : 4096 + i));

    // Independent serial forward oracle. Device row zero is already materialized in
    // the corresponding state slot. Only rows 1..3 and 5..7 require log replay.
    constexpr int dk = 128, dv = 64, r = 3;
    std::mt19937 rng(119);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> state(dk * dv), k(r * dk), v(r * dv);
    const float beta[r] = {0.6f, 0.4f, 0.7f};
    std::vector<std::vector<float>> serial{state};
    std::vector<ref::GdpH3DeltaLogRow> rows(16);
    for (auto& row : rows) {
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        ref::gdp_h3_step_single_head(state, nullptr, k.data(), v.data(), 0.97f, beta, dk, dv, r, nullptr, &row);
        serial.push_back(state);
    }
    const auto replay = [&](std::vector<float>& s, int start, int count) {
        std::vector<ref::GdpH3DeltaLogRow> log(rows.begin() + start, rows.begin() + start + count);
        std::vector<float> out = s;
        CHECK(ref::gdp_h3_commit_prefix_2slot(s, out, log, count, dk, dv, r));
        s.swap(out);
    };
    auto equal = [&](const std::vector<float>& s, int n) {
        return std::memcmp(s.data(), serial.at(n).data(), s.size() * sizeof(float)) == 0;
    };
    for (int a = 0; a <= 8; ++a) {
        auto front = serial[1];
        auto shadow = front;
        replay(shadow, 1, 3);
        replay(shadow, 4, 1);
        CHECK(equal(front, 1) && equal(shadow, 5));
        auto committed = a == 0 ? serial[0] : a <= 4 ? front : shadow;
        if (a > 0) replay(committed, a <= 4 ? 1 : 5, (a - 1) % 4);
        CHECK(equal(committed, a));
    }

    ff::ExecWindow window;
    int p = 4095, logical = p, base = 4096;
    state = serial[0];
    for (int a : {4, 4, 2}) {
        if (base > 4096) {
            const auto ids = window.tokens;
            CHECK(window.matches(base, ids.data(), 2, 4));
            CHECK(!window.matches(base, ids.data(), 3, 4));
            CHECK(!window.matches(base, ids.data(), 2, 5));
            auto wrong = ids;
            ++wrong[3];
            CHECK(!window.matches(base, wrong.data(), 2, 4));
        }
        {
            ff::ExecCursorScope scope(p, logical);
            CHECK(p == base + 3 && logical == p);
            window.tokens = {base + 4, base + 5, base + 6, base + 7};
            window.micro = 2;
            window.effort = 4;
        }
        CHECK(p == base - 1 && logical == p);
        const bool promoted = window.finish(base, a, base + 4);
        ctl.record_exec(true, promoted);
        CHECK(promoted == (a == 4));
        replay(state, base - 4096, a);
        p += a;
        logical += a;
        base += a;
        CHECK(equal(state, base - 4096));
    }
    CHECK(window.pos == -1 && p == 4105 && logical == p);
    CHECK(!window.finish(base, 4, -1));
    ctl.record_exec(false, false);
    auto j = stats();
    CHECK(j["exec_enabled"] == true && j["emitter_mode"] == "eager");
    CHECK(j["exec_steps"] == 3 && j["exec_promotions"] == 2);
    CHECK(j["exec_rollbacks"] == 1 && j["exec_fallbacks"] == 1);
    std::puts("PASS W119b mask, 9/9 bit-exact prefixes, 4/4/2, cursor, gates and stats");
}
