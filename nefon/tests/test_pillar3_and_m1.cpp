// CPU-only unit tests for Pillar #3 (3-slot runtime LoRA, 128 MiB hot-pool,
// live Slot 0 OPSDC HTTP route, reserved token IDs 992..995 mask) and Stage M1
// engine fixes (--no-web-ui, hybrid/cap effort switching, PriorityTurnGate aging
// + preemption, web_ui.hpp chunk size & Studio Chat / reasoning_content checks).

#include "effort_log.hpp"
#include "env_compat.hpp"
#include "httplib.h"
#include "json.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_runtime_lora.cuh"
#include "serve_cli.hpp"
#include "settings_registry.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace nc = hf::nemochonk;
using nlohmann::json;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

void test_3slot_lora_cpu_math_and_hash() {
    constexpr int M = 2;
    constexpr int IN_D = 4;
    constexpr int OUT_D = 3;
    constexpr int R = 2;

    const float x[M * IN_D] = {
        1.0f, -2.0f, 0.5f, 3.0f,
        -0.5f, 1.5f, 2.0f, -1.0f,
    };
    const float base[M * OUT_D] = {
        0.25f, -0.75f, 1.5f,
        -1.25f, 0.5f, 2.0f,
    };

    const float s0_a[R * IN_D] = {0.2f, 0.1f, -0.3f, 0.4f,  -0.1f, 0.5f, 0.2f, -0.2f};
    const float s0_b[OUT_D * R] = {0.5f, -0.4f,  0.3f, 0.6f,  -0.7f, 0.2f};
    const float s1_a[R * IN_D] = {0.3f, -0.2f, 0.4f, 0.1f,  0.2f, 0.2f, -0.1f, 0.3f};
    const float s1_b[OUT_D * R] = {-0.2f, 0.5f,  0.4f, -0.3f,  0.6f, 0.1f};
    const float s2_a[R * IN_D] = {-0.4f, 0.3f, 0.1f, 0.2f,  0.1f, -0.3f, 0.5f, 0.2f};
    const float s2_b[OUT_D * R] = {0.8f, 0.1f,  -0.5f, 0.2f,  0.3f, -0.4f};

    nc::LoRACpuRefMatrix s0{s0_a, s0_b, 1.0f, R, IN_D, OUT_D};
    nc::LoRACpuRefMatrix s1{s1_a, s1_b, 0.75f, R, IN_D, OUT_D};
    nc::LoRACpuRefMatrix s2{s2_a, s2_b, 1.25f, R, IN_D, OUT_D};

    // Slot 0 @ alpha0=0.0 must be bit-exact Base.
    std::vector<float> y_zero(base, base + M * OUT_D);
    nc::apply_3slot_lora_cpu_ref(&s0, 0.0f, nullptr, nullptr, x, y_zero.data(), M);
    for (int i = 0; i < M * OUT_D; ++i) {
        check(y_zero[static_cast<size_t>(i)] == base[i], "Slot 0 @ alpha0=0.0 is bit-exact Base");
    }

    // Slot 0 (alpha0=0.85) + Slot 1 + Slot 2 equals explicit FP32 additive reference.
    std::vector<float> y_3slot(base, base + M * OUT_D);
    nc::apply_3slot_lora_cpu_ref(&s0, 0.85f, &s1, &s2, x, y_3slot.data(), M);

    std::vector<float> y_ref(base, base + M * OUT_D);
    nc::apply_lora_matrix_cpu_ref(s0, 0.85f, x, y_ref.data(), M);
    nc::apply_lora_matrix_cpu_ref(s1, 1.0f, x, y_ref.data(), M);
    nc::apply_lora_matrix_cpu_ref(s2, 1.0f, x, y_ref.data(), M);
    float max_diff = 0.0f;
    for (int i = 0; i < M * OUT_D; ++i) {
        max_diff = std::max(max_diff, std::fabs(y_3slot[i] - y_ref[i]));
    }
    check(max_diff == 0.0f, "3-slot additive output matches FP32 reference exactly");

    // Alpha bounds validation.
    check(nc::is_valid_slot0_alpha(0.0f), "alpha0=0.0 valid");
    check(nc::is_valid_slot0_alpha(0.85f), "alpha0=0.85 valid");
    check(nc::is_valid_slot0_alpha(1.15f), "alpha0=1.15 valid");
    check(!nc::is_valid_slot0_alpha(-0.01f), "alpha0=-0.01 invalid");
    check(!nc::is_valid_slot0_alpha(1.16f), "alpha0=1.16 invalid");
    check(!nc::is_valid_slot0_alpha(std::numeric_limits<float>::quiet_NaN()), "alpha0=NaN invalid");
    check(nc::clamp_slot0_alpha(2.0f) == nc::kSlot0AlphaMax, "alpha0 clamps to 1.15");
    check(nc::clamp_slot0_alpha(-1.0f) == 0.0f, "alpha0 clamps negative to 0.0");

    // Prefix hash must change whenever ANY tuple element changes, and alpha0=0 == Base.
    const hf::Hash128 h0{0x1111ULL, 0x2222ULL};
    const hf::Hash128 h1{0x3333ULL, 0x4444ULL};
    const hf::Hash128 h2{0x5555ULL, 0x6666ULL};
    const hf::Hash128 h2_alt{0x7777ULL, 0x8888ULL};

    const auto hash_base = nc::combine_3slot_adapter_hash(hf::Hash128{}, 0.0f, hf::Hash128{}, hf::Hash128{});
    const auto hash_s0_off = nc::combine_3slot_adapter_hash(h0, 0.0f, hf::Hash128{}, hf::Hash128{});
    check(hash_base.hi == 0 && hash_base.lo == 0, "empty 3-slot hash is zero");
    check(hash_s0_off.hi == hash_base.hi && hash_s0_off.lo == hash_base.lo,
          "Slot 0 @ alpha0=0 hashes identically to unloaded Base");

    const auto h_full = nc::combine_3slot_adapter_hash(h0, 1.0f, h1, h2);
    const auto h_a085 = nc::combine_3slot_adapter_hash(h0, 0.85f, h1, h2);
    const auto h_a0 = nc::combine_3slot_adapter_hash(h0, 0.0f, h1, h2);
    const auto h_s0_chg = nc::combine_3slot_adapter_hash(h2_alt, 1.0f, h1, h2);
    const auto h_s1_chg = nc::combine_3slot_adapter_hash(h0, 1.0f, h2_alt, h2);
    const auto h_s2_chg = nc::combine_3slot_adapter_hash(h0, 1.0f, h1, h2_alt);
    const auto h_swapped = nc::combine_3slot_adapter_hash(h1, 1.0f, h0, h2);

    auto neq = [](const hf::Hash128& a, const hf::Hash128& b) {
        return a.hi != b.hi || a.lo != b.lo;
    };
    check(neq(h_full, h_a085), "hash changes on alpha0 1.0 -> 0.85");
    check(neq(h_full, h_a0), "hash changes on alpha0 1.0 -> 0.0");
    check(neq(h_full, h_s0_chg), "hash changes on slot0 id change");
    check(neq(h_full, h_s1_chg), "hash changes on slot1 id change");
    check(neq(h_full, h_s2_chg), "hash changes on slot2 id change");
    check(neq(h_full, h_swapped), "hash is order-sensitive (slot0 vs slot1 swapped)");
    check(nc::quantize_slot0_alpha_u32(0.85f) == 850u, "quantize_slot0_alpha_u32(0.85) == 850");

    // Hot-pool 128 MiB budget accounting + clamp [0, 1024].
    constexpr size_t MiB = 1024ULL * 1024ULL;
    const auto hp = nc::plan_slot2_hotpool({40 * MiB, 50 * MiB, 60 * MiB, 20 * MiB}, 128);
    check(hp.cap_bytes == 128 * MiB, "hotpool cap 128 MiB");
    check(hp.resident_count == 3, "hotpool fits 40+50+20 MiB inside 128 MiB");
    check(hp.resident == std::vector<bool>({true, true, false, true}),
          "hotpool skips overflowing 60 MiB adapter while fitting trailing 20 MiB");
    check(hp.used_bytes == 110 * MiB, "hotpool used_bytes == 110 MiB");

    const auto hp_clamp = nc::plan_slot2_hotpool({16 * MiB}, 4096);
    check(hp_clamp.cap_bytes == 1024 * MiB, "hotpool clamps max cap to 1024 MiB");

    std::printf("PASS: test_3slot_lora_cpu_math_and_hash\n");
}

void test_slot0_http_handler() {
    nc::PriorityTurnGate gate;
    float cur_alpha = 1.0f;
    bool loaded = false;
    auto status_fn = [&]() {
        return json{{"loaded", loaded}, {"name", loaded ? "opsdc" : ""}, {"alpha", cur_alpha}, {"vram_mib", 12.4}};
    };
    auto apply_fn = [&](float a) {
        cur_alpha = a;
        return true;
    };

    // Unloaded -> 400.
    auto r_unloaded = nc::handle_slot0_post("{\"alpha\":0.5}", false, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_unloaded.http_status == 400, "POST /api/slot0 unloaded returns 400");

    loaded = true;
    // Invalid JSON / out-of-range alpha -> 400.
    auto r_badjson = nc::handle_slot0_post("{bad", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_badjson.http_status == 400, "POST /api/slot0 invalid JSON returns 400");
    auto r_neg = nc::handle_slot0_post("{\"alpha\":-0.1}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_neg.http_status == 400, "POST /api/slot0 alpha=-0.1 returns 400");
    auto r_hi = nc::handle_slot0_post("{\"alpha\":1.2}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_hi.http_status == 400, "POST /api/slot0 alpha=1.2 returns 400");
    auto r_hi_edge = nc::handle_slot0_post("{\"alpha\":1.151}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_hi_edge.http_status == 400, "POST /api/slot0 alpha=1.151 returns 400");
    auto r_max_edge = nc::handle_slot0_post("{\"alpha\":1.15}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_max_edge.http_status == 200 && std::fabs(cur_alpha - 1.15f) < 1e-6f,
          "POST /api/slot0 alpha=1.15 returns 200 (float cast before range check)");
    auto r_empty = nc::handle_slot0_post("{}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_empty.http_status == 400, "POST /api/slot0 empty body returns 400");

    // Valid alpha & toggle -> 200.
    auto r_ok = nc::handle_slot0_post("{\"alpha\":0.85}", true, 1.0f, gate, 20, status_fn, apply_fn);
    check(r_ok.http_status == 200 && std::fabs(cur_alpha - 0.85f) < 1e-5f,
          "POST /api/slot0 alpha=0.85 returns 200 and updates alpha");
    auto r_off = nc::handle_slot0_post("{\"enabled\":false}", true, 0.85f, gate, 20, status_fn, apply_fn);
    check(r_off.http_status == 200 && cur_alpha == 0.0f,
          "POST /api/slot0 enabled=false sets exact 0.0");
    auto r_on = nc::handle_slot0_post("{\"enabled\":true}", true, 0.85f, gate, 20, status_fn, apply_fn);
    check(r_on.http_status == 200 && std::fabs(cur_alpha - 0.85f) < 1e-5f,
          "POST /api/slot0 enabled=true restores saved alpha");

    // Busy engine -> 409.
    {
        auto busy_lease = gate.acquire(nc::RequestPriority::Normal);
        check(static_cast<bool>(busy_lease), "acquired busy lease for /api/slot0 409 test");
        auto r_busy = nc::handle_slot0_post("{\"alpha\":0.5}", true, 0.85f, gate, 25, status_fn, apply_fn);
        check(r_busy.http_status == 409 && r_busy.body.contains("error"),
              "POST /api/slot0 busy returns 409 JSON error");
    }

    std::printf("PASS: test_slot0_http_handler\n");
}

void test_reserved_992_995_mask() {
    constexpr int V = 1024;
    std::vector<float> logits(V, 0.0f);
    logits[991] = 2.5f;
    logits[992] = 999.0f;
    logits[993] = 998.0f;
    logits[994] = 997.0f;
    logits[995] = 996.0f;
    logits[996] = 3.0f;

    check(nc::is_reserved_token_992_995(992, V, true), "992 flagged reserved");
    check(nc::is_reserved_token_992_995(995, V, true), "995 flagged reserved");
    check(!nc::is_reserved_token_992_995(991, V, true), "991 not reserved");
    check(!nc::is_reserved_token_992_995(996, V, true), "996 not reserved");
    check(!nc::is_reserved_token_992_995(992, 995, true), "V<=995 does not mask 992");
    check(!nc::is_reserved_token_992_995(992, V, false), "disabled flag does not mask");

    nc::mask_reserved_logits_992_995_host(logits.data(), 1, V, true);
    for (int t = 992; t <= 995; ++t) {
        check(std::isinf(logits[t]) && logits[t] < 0.0f, "logits[992..995] forced to -inf");
    }
    check(logits[991] == 2.5f && logits[996] == 3.0f, "991 and 996 logits untouched");

    // Greedy argmax must select 996 (never 992..995).
    int best_tok = 0;
    for (int t = 1; t < V; ++t) {
        if (logits[t] > logits[best_tok]) best_tok = t;
    }
    check(best_tok == 996, "greedy argmax skips masked 992..995 and picks 996");

    // Softmax sampling over 200 draws must never emit 992..995.
    float mx = logits[0];
    for (int t = 1; t < V; ++t) mx = std::max(mx, logits[t]);
    std::vector<double> probs(V, 0.0);
    double sum = 0.0;
    for (int t = 0; t < V; ++t) {
        const double p = std::isinf(logits[t]) ? 0.0 : std::exp(double(logits[t] - mx));
        probs[t] = p;
        sum += p;
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, sum);
    bool ever_reserved = false;
    for (int s = 0; s < 200; ++s) {
        double r = dist(rng);
        double acc = 0.0;
        int picked = 0;
        for (int t = 0; t < V; ++t) {
            acc += probs[t];
            if (r <= acc) { picked = t; break; }
        }
        if (picked >= 992 && picked <= 995) ever_reserved = true;
    }
    check(!ever_reserved, "sampling never selects masked 992..995");

    // V <= 995 is a no-op.
    std::vector<float> small_v(995, 1.0f);
    nc::mask_reserved_logits_992_995_host(small_v.data(), 1, 995, true);
    check(small_v[992] == 1.0f && small_v[994] == 1.0f, "V<=995 leaves logits untouched");

    std::printf("PASS: test_reserved_992_995_mask\n");
}

void test_effort_none_think_open_ban() {
    constexpr int V = 1024;
    constexpr int32_t kThinkOpen = 34;
    constexpr int32_t kToolCalls = 9;
    constexpr int32_t kBest = 500; // best token that is never banned
    constexpr int32_t kEos = 2;
    std::vector<float> logits(V, 0.0f);
    logits[kThinkOpen] = 100.0f;
    logits[kToolCalls] = 90.0f;
    logits[kBest] = 50.0f;

    check(nc::resolve_think_open_ban("none", kThinkOpen, V) == kThinkOpen, "effort none bans [THINK]");
    for (const char* e : {"low", "medium", "high", "max", ""}) {
        check(nc::resolve_think_open_ban(e, kThinkOpen, V) == -1, "effort != none leaves [THINK] unbanned");
    }
    check(nc::resolve_think_open_ban("none", -1, V) == -1 && nc::resolve_think_open_ban("none", V, V) == -1,
          "invalid think_open_id yields no ban");

    // Real CPU sampler, with every path that could lift a banned logit: client bias + penalties.
    auto sample = [&](const char* effort, bool has_tools, float temp, uint64_t seed,
                      bool client_bias, const uint32_t* gmask) {
        nc::NemoChonkGenParams p;
        p.reasoning_effort = effort;
        p.temperature = temp;
        p.top_p = 1.0f;
        std::vector<int64_t> gen;
        if (client_bias) {
            p.logit_bias[kThinkOpen] = 1e6f;
            p.logit_bias[kToolCalls] = 1e6f;
            p.presence_penalty = -2.0f;
            gen = {kThinkOpen, kToolCalls};
        }
        return nc::sample_logits_host(
            logits.data(), V, p, gen, seed, has_tools ? -1 : kToolCalls,
            nc::resolve_think_open_ban(p.reasoning_effort, kThinkOpen, V), gmask, true, kEos);
    };
    for (bool bias : {false, true}) {
        check(sample("none", false, 0.0f, 1, bias, nullptr) == kBest,
              "none + no tools: greedy skips [THINK] and [TOOL_CALLS] simultaneously");
        check(sample("none", true, 0.0f, 1, bias, nullptr) == kToolCalls,
              "none + tools: only [THINK] is banned");
        check(sample("low", false, 0.0f, 1, bias, nullptr) == kThinkOpen, "low: [THINK] not masked");
        check(sample("high", false, 0.0f, 1, bias, nullptr) == kThinkOpen, "high: [THINK] not masked");
        bool leaked = false;
        for (uint64_t s = 1; s <= 200; ++s) {
            const int32_t t = sample("none", false, 50.0f, s, bias, nullptr);
            leaked = leaked || t == kThinkOpen || t == kToolCalls;
        }
        check(!leaked, "none: 200 high-temperature draws never emit [THINK] or [TOOL_CALLS]");
        check(sample("high", false, 1.0f, 7, bias, nullptr) == kThinkOpen, "high: sampled [THINK] reachable");
    }
    // Grammar that allows only [THINK] must fall back to EOS, not emit it.
    std::vector<uint32_t> only_think(V / 32, 0u);
    only_think[kThinkOpen >> 5] = 1u << (kThinkOpen & 31);
    check(sample("none", false, 0.0f, 1, false, only_think.data()) == kEos, "grammar cannot re-enable [THINK]");

    // Skip rule shared with the GPU greedy argmax kernels.
    auto greedy = [&](int b1, int b2) {
        int best = nc::first_unbanned_token(V, b1, b2);
        float bv = -std::numeric_limits<float>::max();
        for (int i = 0; i < V; ++i) {
            if (nc::is_argmax_masked_token(i, V, b1, b2, true)) continue;
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    };
    check(greedy(kToolCalls, kThinkOpen) == kBest, "argmax rule masks both tokens");
    check(greedy(-1, kThinkOpen) == kToolCalls, "argmax rule masks [THINK] alone");
    check(greedy(kToolCalls, -1) == kThinkOpen, "argmax rule leaves [THINK] when ban is off");
    check(nc::first_unbanned_token(V, 0, 1) == 2 && nc::first_unbanned_token(V, 1, 0) == 2 &&
          nc::first_unbanned_token(V, -1, -1) == 0, "argmax fallback index skips both bans");

    // GPU sampler bias list.
    std::vector<int32_t> ids;
    std::vector<float> vals;
    nc::build_base_logit_bias({{kThinkOpen, 1e6f}, {77, 3.0f}}, V, kToolCalls, kThinkOpen, ids, vals);
    int n_think = 0, n_tool = 0;
    bool ok_vals = ids.size() == 3 && vals.size() == 3;
    for (size_t i = 0; ok_vals && i < ids.size(); ++i) {
        if (ids[i] == kThinkOpen) { ++n_think; ok_vals = vals[i] == -1e30f; }
        else if (ids[i] == kToolCalls) { ++n_tool; ok_vals = vals[i] == -1e30f; }
        else ok_vals = ids[i] == 77 && vals[i] == 3.0f;
    }
    check(ok_vals && n_think == 1 && n_tool == 1, "GPU bias list bans both, drops client bias on [THINK]");
    nc::build_base_logit_bias({}, V, -1, -1, ids, vals);
    check(ids.empty() && vals.empty(), "no bans and no client bias yields empty list");

    // Drafts are cut before [THINK].
    const int32_t draft[4] = {11, 22, kThinkOpen, 44};
    check(nc::apply_speculative_phase_barrier(draft, 4, kThinkOpen, 35, kEos) == 2, "draft truncated before [THINK]");

    // high header capped to none: cached layout stays high, turn runs non-thinking, ban active.
    nc::EffortLog log;
    const std::vector<uint64_t> keys = {7ULL};
    log.record_exact_layout(keys, /*high=*/2u);
    const auto cap = nc::resolve_effort_switch_policy(log, keys, "none", nc::EffortSwitchMode::Cap, 4096);
    check(!cap.layout.empty() && cap.layout.back() == 2u && cap.effective_effort == "none",
          "cap high->none keeps the cached high header and runs non-thinking");

    std::printf("PASS: test_effort_none_think_open_ban\n");
}

void test_no_web_ui_routes() {
    httplib::Server svr;
    nc::register_web_ui_routes(svr, /*no_web_ui=*/true);
    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "loopback port bound for --no-web-ui test");
    std::thread t([&]() { svr.listen_after_bind(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    httplib::Client cli("127.0.0.1", port);
    auto r_root = cli.Get("/");
    auto r_ui = cli.Get("/ui");
    auto r_health = cli.Get("/health");
    svr.stop();
    t.join();

    check(r_root && r_root->status == 404 && r_root->body == "{\"error\":\"web_ui_disabled\"}",
          "--no-web-ui returns 404 JSON on /");
    check(r_ui && r_ui->status == 404 && r_ui->body == "{\"error\":\"web_ui_disabled\"}",
          "--no-web-ui returns 404 JSON on /ui");
    check(r_health && r_health->status == 200,
          "--no-web-ui preserves /health 200");

    std::printf("PASS: test_no_web_ui_routes\n");
}

void test_effort_switch_hybrid_and_cap_fixes() {
    // Per-request parsing: header overrides body; invalid rejected.
    std::optional<nc::EffortSwitchMode> m;
    std::string err;
    check(nc::resolve_per_request_effort_mode("hybrid", json{{"effort_switch_mode", "exact"}}, m, err) &&
          m.has_value() && *m == nc::EffortSwitchMode::Hybrid,
          "X-MegaSlot-Effort-Switch header overrides body");
    check(nc::resolve_per_request_effort_mode("", json{{"effort_switch_mode", "cap"}}, m, err) &&
          m.has_value() && *m == nc::EffortSwitchMode::Cap,
          "JSON effort_switch_mode parses cap");
    check(!nc::resolve_per_request_effort_mode("bogus", json::object(), m, err),
          "invalid X-MegaSlot-Effort-Switch rejected");
    check(!nc::resolve_per_request_effort_mode("", json{{"effort_switch_mode", 123}}, m, err),
          "non-string effort_switch_mode rejected");

    // Seed an EffortLog whose front header is LOW (1) and LATEST header is MAX (3)
    // to prove cap & hybrid inspect l.back() (latest), NOT l.front()!
    nc::EffortLog log;
    const std::vector<uint64_t> k1 = {101ULL};
    const std::vector<uint64_t> k2 = {101ULL, 202ULL};
    log.record_exact_layout(k1, /*low=*/1u);
    auto lay = log.plan(k2, /*max=*/3u, false, [](const nc::EffortLog::Layout&) { return 0; }).layout;
    check(lay.size() == 2 && lay.front() == 1u && lay.back() == 3u,
          "setup EffortLog has front=low(1), back=max(3)");

    // Cap: max -> high uses fixed 4096 (NOT 75% of max_tokens=20000!).
    hf::env::unset("NEFON_EFFORT_MAX_TO_HIGH_CAP");
    auto cap_hi = nc::resolve_effort_switch_policy(log, k2, "high", nc::EffortSwitchMode::Cap, 20000);
    check(cap_hi.cap_think_budget == 4096, "cap max->high uses fixed 4096 budget");
    check(cap_hi.header_value == "high (capped)", "cap max->high reports 'high (capped)'");

    // Cap: want == latest reports unchanged (never falsely capped!).
    auto cap_same = nc::resolve_effort_switch_policy(log, k2, "max", nc::EffortSwitchMode::Cap, 20000);
    check(cap_same.cap_think_budget == 0 && cap_same.header_value == "max (unchanged)",
          "cap max==max reports unchanged");

    // Cap: want > latest reports re-prefill-required (never falsely capped!).
    nc::EffortLog log_hi;
    log_hi.record_exact_layout(k2, /*high=*/2u);
    auto cap_raise = nc::resolve_effort_switch_policy(log_hi, k2, "max", nc::EffortSwitchMode::Cap, 20000);
    check(cap_raise.header_value == "max (re-prefill-required)" && cap_raise.effective_effort == "high",
          "cap high->max reports re-prefill-required truthfully");

    // Hybrid: high -> low caps (no re-prefill), high -> max falls back to exact!
    auto hyb_low = nc::resolve_effort_switch_policy(log_hi, k2, "low", nc::EffortSwitchMode::Hybrid, 20000);
    check(!hyb_low.used_exact_fallback && hyb_low.cap_think_budget == nc::kEffortLowThinkCapTokens &&
          hyb_low.header_value == "low (capped)",
          "hybrid high->low caps without exact fallback");
    auto hyb_max = nc::resolve_effort_switch_policy(log_hi, k2, "max", nc::EffortSwitchMode::Hybrid, 20000);
    check(hyb_max.used_exact_fallback && hyb_max.header_value == "max (exact)",
          "hybrid high->max falls back to exact");

    // Opus lookup_cap_layout fix (1): high -> none (cap) -> max (append) must remember the NONE turn
    // and produce [2, 2, 3] instead of placing MAX one turn too early ([2, 3, 3]).
    {
        nc::EffortLog log_hnm;
        const std::vector<uint64_t> kh1 = {1001ULL};
        const std::vector<uint64_t> kh2 = {1001ULL, 1002ULL};
        const std::vector<uint64_t> kh3 = {1001ULL, 1002ULL, 1003ULL};
        auto p1 = log_hnm.plan(kh1, /*high=*/2u, false, [](const nc::EffortLog::Layout&) { return 0; });
        check(p1.layout == nc::EffortLog::Layout({2u}), "high->none->max: turn 1 high layout == [2]");
        auto cap_none = nc::resolve_effort_switch_policy(log_hnm, kh2, "none", nc::EffortSwitchMode::Cap, 4096);
        check(cap_none.layout == nc::EffortLog::Layout({2u, 2u}) &&
                  cap_none.effective_effort == "none" &&
                  cap_none.cap_think_budget == 1 &&
                  cap_none.header_value == "none (capped)",
              "high->none->max: turn 2 cap none keeps [2, 2] and caps budget=1");
        nc::EffortLog::Layout peeked;
        check(log_hnm.peek_latest_layout(kh2, peeked) && peeked == nc::EffortLog::Layout({2u, 2u}),
              "high->none->max: NONE turn is recorded in EffortLog");
        auto p3 = log_hnm.plan(kh3, /*max=*/3u, false, [](const nc::EffortLog::Layout&) { return 0; });
        check(p3.layout == nc::EffortLog::Layout({2u, 2u, 3u}) && p3.switched && !p3.pending,
              "high->none->max: turn 3 max appends cleanly as [2, 2, 3]");
    }

    // Opus lookup_cap_layout fix (2): first-turn none must never open with header "none" (0);
    // it opens with "high" (2) and records it so switching to high/max stays 0-break.
    {
        nc::EffortLog log_fn;
        const std::vector<uint64_t> kf1 = {2001ULL};
        const std::vector<uint64_t> kf2 = {2001ULL, 2002ULL};
        auto cap_first = nc::resolve_effort_switch_policy(log_fn, kf1, "none", nc::EffortSwitchMode::Cap, 4096);
        check(cap_first.layout == nc::EffortLog::Layout({2u}) &&
                  cap_first.effective_effort == "none" &&
                  cap_first.cap_think_budget == 1 &&
                  cap_first.header_value == "none (capped)",
              "first-turn none opens with header [2] (never [0]) and caps budget=1");
        auto p_hi = log_fn.plan(kf2, /*high=*/2u, false, [](const nc::EffortLog::Layout&) { return 0; });
        check(p_hi.layout == nc::EffortLog::Layout({2u, 2u}) && !p_hi.switched && !p_hi.pending,
              "first-turn none followed by high stays [2, 2] with 0 header change");
        // Also verify empty-keys fallback never emits [0].
        check(log_fn.lookup_cap_layout({}, /*none=*/0u) == nc::EffortLog::Layout({2u}),
              "lookup_cap_layout({}, none) returns [2] (never [0])");
    }

    std::printf("PASS: test_effort_switch_hybrid_and_cap_fixes\n");
}

void test_priority_turn_gate_aging_and_preemption() {
    // 1. Time-based aging prevents Background starvation under continuous High+Normal traffic.
    {
        nc::PriorityTurnGate gate(/*anti_starvation_limit=*/4, std::chrono::milliseconds(40));
        std::atomic<bool> bg_done{false};
        auto holder = gate.acquire(nc::RequestPriority::High);

        std::thread t_bg([&]() {
            auto l = gate.acquire(nc::RequestPriority::Background);
            bg_done.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(55)); // exceed 40ms aging window

        std::atomic<bool> h_got{false};
        std::thread t_h([&]() {
            auto l = gate.acquire(nc::RequestPriority::High);
            check(bg_done.load(std::memory_order_acquire),
                  "aged Background is promoted ahead of un-aged High waiter");
            h_got.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        holder = nc::PriorityTurnGate::Lease{};
        t_bg.join();
        t_h.join();
        check(bg_done.load() && h_got.load(), "aging test completed cleanly");
    }

    // 2. Fair alternation between Normal and Background when High hits anti_starvation_limit.
    {
        nc::PriorityTurnGate gate(/*anti_starvation_limit=*/1, std::chrono::milliseconds(60000));
        std::vector<std::string> order;
        std::mutex om;
        std::condition_variable ocv;
        int cur_owner_id = -1;
        bool release_owner = false;
        auto run_waiter = [&](nc::RequestPriority prio, const char* label, int id) {
            auto l = gate.acquire(prio);
            {
                std::unique_lock<std::mutex> lk(om);
                cur_owner_id = id;
                release_owner = false;
                order.emplace_back(label);
                ocv.notify_all();
                ocv.wait(lk, [&]() { return release_owner && cur_owner_id == id; });
            }
        };
        auto wait_and_release = [&](size_t n) {
            std::unique_lock<std::mutex> lk(om);
            ocv.wait(lk, [&]() { return order.size() >= n; });
            release_owner = true;
            ocv.notify_all();
        };

        auto holder = gate.acquire(nc::RequestPriority::High);
        std::thread t_bg1([&]() { run_waiter(nc::RequestPriority::Background, "B", 1); });
        std::thread t_bg2([&]() { run_waiter(nc::RequestPriority::Background, "B", 2); });
        std::thread t_n1([&]()  { run_waiter(nc::RequestPriority::Normal,     "N", 3); });
        std::thread t_n2([&]()  { run_waiter(nc::RequestPriority::Normal,     "N", 4); });
        std::thread t_h1([&]()  { run_waiter(nc::RequestPriority::High,       "H", 5); });
        std::thread t_h2([&]()  { run_waiter(nc::RequestPriority::High,       "H", 6); });
        std::thread t_h3([&]()  { run_waiter(nc::RequestPriority::High,       "H", 7); });
        for (int i = 0; i < 200; ++i) {
            const auto qc = gate.queue_counts();
            if (qc.high == 3 && qc.normal == 2 && qc.background == 2) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Release holder: high_streak_=0 -> H (streak=1).
        holder = nc::PriorityTurnGate::Lease{};
        wait_and_release(1); // H finishes -> B promoted (last_promoted_bg_=true, streak=0)
        wait_and_release(2); // B finishes -> H (streak=1)
        wait_and_release(3); // H finishes -> N promoted (last_promoted_bg_=false, streak=0)
        wait_and_release(4); // N finishes -> remaining 3 waiters drain
        wait_and_release(5);
        wait_and_release(6);
        wait_and_release(7);
        t_bg1.join(); t_bg2.join(); t_n1.join(); t_n2.join(); t_h1.join(); t_h2.join(); t_h3.join();
        const bool ok_alt =
            order.size() == 7 &&
            order[0] == "H" && order[1] == "B" &&
            order[2] == "H" && order[3] == "N";
        check(ok_alt, "fair alternation promotes Background then Normal across consecutive High streaks");
    }

    // 3. Preemptible Background: entering Normal/High sets holder's atomic flag; Normal/High never preempted.
    {
        nc::PriorityTurnGate gate;
        std::atomic<bool> bg_preempt{false};
        auto bg_lease = gate.acquire(nc::RequestPriority::Background, nullptr, 10, false, &bg_preempt);
        check(!bg_preempt.load(), "Background preempt flag initially false");

        // Zero-timeout probe must NOT preempt active Background holder.
        auto probe = gate.acquire_for(nc::RequestPriority::High, nullptr, 0);
        check(!probe && !bg_preempt.load(), "0ms probe does not preempt Background holder");

        std::atomic<bool> norm_acquired{false};
        std::thread t_norm([&]() {
            auto nl = gate.acquire(nc::RequestPriority::Normal);
            norm_acquired.store(true, std::memory_order_release);
        });
        for (int i = 0; i < 50 && !bg_preempt.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check(bg_preempt.load(std::memory_order_acquire),
              "Normal waiter preempts active Background holder flag");
        bg_lease = nc::PriorityTurnGate::Lease{};
        t_norm.join();
        check(norm_acquired.load(), "Normal acquired after Background yielded");

        // High must NOT preempt an active Normal holder.
        std::atomic<bool> norm_preempt{false};
        auto norm_lease = gate.acquire(nc::RequestPriority::Normal, nullptr, 10, false, &norm_preempt);
        std::thread t_high([&]() {
            auto hl = gate.acquire(nc::RequestPriority::High);
            (void)hl;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        check(!norm_preempt.load(std::memory_order_acquire),
              "High waiter never preempts Normal holder");
        norm_lease = nc::PriorityTurnGate::Lease{};
        t_high.join();
    }

    std::printf("PASS: test_priority_turn_gate_aging_and_preemption\n");
}

void test_web_ui_chunks_and_m1_markup() {
    const std::string_view html = hf::web_ui_html();
    check(html.find("reasoning_content") != std::string_view::npos,
          "sendChatMessage resends reasoning_content");
    check(html.find("STUDIO CHAT") != std::string_view::npos,
          "STUDIO CHAT topbar link present");
    check(html.find("top-studio-link") != std::string_view::npos,
          "top-studio-link element present");
    check(html.find("start_megaslot.ps1") != std::string_view::npos,
          "Studio Chat offline tooltip references start_megaslot.ps1");
    check(html.find("No HW sensor (auto-started via start_megaslot.ps1)") != std::string_view::npos &&
          html.find("win_gpu_telemetry_bridge.py") == std::string_view::npos,
          "GPU telemetry fallback points to auto-started start_megaslot.ps1");
    // Verify exact top nav tab order matches megaslot-studio (:4482) 1-to-1.
    const size_t nav_lo = html.find("<nav class=\"tab-rail\"");
    const size_t nav_hi = html.find("</nav>", nav_lo);
    check(nav_lo != std::string_view::npos && nav_hi != std::string_view::npos,
          "tab-rail nav element present");
    if (nav_lo != std::string_view::npos && nav_hi != std::string_view::npos) {
        const std::string_view nav = html.substr(nav_lo, nav_hi - nav_lo);
        const size_t p_con = nav.find("CONSOLE");
        const size_t p_stu = nav.find("STUDIO CHAT");
        const size_t p_mon = nav.find("2ND MONITOR");
        const size_t p_liv = nav.find("LIVING CORE");
        const size_t p_set = nav.find("SETTINGS");
        check(p_con != std::string_view::npos &&
              p_stu != std::string_view::npos &&
              p_mon != std::string_view::npos &&
              p_liv != std::string_view::npos &&
              p_set != std::string_view::npos &&
              p_con < p_stu && p_stu < p_mon && p_mon < p_liv && p_liv < p_set,
              "top nav order is CONSOLE -> STUDIO CHAT -> 2ND MONITOR -> LIVING CORE -> SETTINGS");
    }
    check(html.find(".tele-mod.gpu-tile .tm-s { line-height: 1.35; margin-bottom: 4px;") != std::string_view::npos,
          "GPU SILICON LIVE subtitle line has descender breathing room");
    check(html.find("/api/slot0") != std::string_view::npos,
          "live /api/slot0 route wired in web_ui.hpp");
    check(html.find("NO ADAPTER") != std::string_view::npos,
          "NO ADAPTER disabled state present in web_ui.hpp");
    check(html.find("CORE v6 · NOT WIRED") == std::string_view::npos,
          "CORE v6 · NOT WIRED placeholder removed");
    check(html.find(")MS_UI_") == std::string_view::npos,
          "no raw-string delimiter leak in assembled HTML");

#ifdef NEFON_WEB_UI_HPP_PATH
    std::ifstream ifs(NEFON_WEB_UI_HPP_PATH, std::ios::binary);
    check(ifs.is_open(), "opened web_ui.hpp for chunk-size verification");
    if (ifs.is_open()) {
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string src = oss.str();
        size_t pos = 0;
        size_t count = 0;
        size_t max_chunk = 0;
        while ((pos = src.find("R\"MS_UI_", pos)) != std::string::npos) {
            const size_t open_paren = src.find('(', pos);
            check(open_paren != std::string::npos, "found '(' in raw string opener");
            if (open_paren == std::string::npos) break;
            const std::string delim = src.substr(pos + 2, open_paren - (pos + 2));
            const std::string close_tok = ")" + delim + "\"";
            const size_t close_pos = src.find(close_tok, open_paren + 1);
            check(close_pos != std::string::npos, "found matching raw string closer");
            if (close_pos == std::string::npos) break;
            const size_t len = close_pos - (open_paren + 1);
            max_chunk = std::max(max_chunk, len);
            check(len < 16000, "web_ui.hpp raw string chunk < 16000 bytes (MSVC limit)");
            ++count;
            pos = close_pos + close_tok.size();
        }
        check(count >= 16, "web_ui.hpp split into >= 16 chunks under 16KB");
        std::printf("PASS: test_web_ui_chunks_and_m1_markup (%zu chunks, max=%zu bytes)\n", count, max_chunk);
        return;
    }
#endif
    std::printf("PASS: test_web_ui_chunks_and_m1_markup\n");
}

void test_cli_and_settings_registry() {
    const char* argv[] = {
        "megaslot-serve",
        "--model", "/tmp/m",
        "--lora-slot0", "/tmp/s0:0.85",
        "--lora-slot1", "/tmp/s1:1.0",
        "--no-web-ui",
        "--studio-url", "http://127.0.0.1:4499",
    };
    auto opt = hf::parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
    check(opt.lora_slot0_spec == "/tmp/s0:0.85", "--lora-slot0 parsed");
    check(opt.lora_slot1_spec == "/tmp/s1:1.0", "--lora-slot1 parsed");
    check(opt.no_web_ui_explicit && opt.scfg.no_web_ui, "--no-web-ui parsed");
    check(opt.studio_url_explicit && opt.scfg.studio_url == "http://127.0.0.1:4499",
          "--studio-url parsed");

    const auto& reg = hf::settings::registry();
    auto has_key = [&](const char* k) {
        for (const auto& s : reg) {
            if (std::string_view(s.name) == k) return true;
        }
        return false;
    };
    check(has_key("NEFON_LORA_SLOT0"), "registry has NEFON_LORA_SLOT0");
    check(has_key("NEFON_LORA_SLOT1"), "registry has NEFON_LORA_SLOT1");
    check(has_key("NEFON_LORA_HOTPOOL_MIB"), "registry has NEFON_LORA_HOTPOOL_MIB");
    check(has_key("NEFON_MASK_RESERVED_992_995"), "registry has NEFON_MASK_RESERVED_992_995");
    check(has_key("NEFON_NO_WEB_UI"), "registry has NEFON_NO_WEB_UI");
    check(has_key("NEFON_STUDIO_URL"), "registry has NEFON_STUDIO_URL");
    check(has_key("NEFON_EFFORT_MAX_TO_HIGH_CAP"), "registry has NEFON_EFFORT_MAX_TO_HIGH_CAP");

    std::printf("PASS: test_cli_and_settings_registry\n");
}

} // namespace

int main() {
    test_3slot_lora_cpu_math_and_hash();
    test_slot0_http_handler();
    test_reserved_992_995_mask();
    test_effort_none_think_open_ban();
    test_no_web_ui_routes();
    test_effort_switch_hybrid_and_cap_fixes();
    test_priority_turn_gate_aging_and_preemption();
    test_web_ui_chunks_and_m1_markup();
    test_cli_and_settings_registry();

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
