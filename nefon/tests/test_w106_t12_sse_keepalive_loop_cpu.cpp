// W106 Track-12 CPU Unit Test Suite (0% GPU, ASan+UBSan -Werror):
//   Fix A: SSE Queue-Keepalive (": queued\n\n") + deadlock-free unlocked PriorityTurnGate cancel_check
//          + dead-client / write-failure abort before GPU acquisition
//   Fix B: Whitespace-Normalized Growing-Indent Answer/Tool-Call Hard Loop-Breaker
//          + live Lean 4 reproducer + zero false positives + circuit_breakers.loop_warn telemetry

#include "live_session_monitor.hpp"
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace hf;
using namespace hf::nemochonk;
using Clock = std::chrono::steady_clock;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void set_env_var(const char* k, const char* v) {
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
}

struct ScopedEnv {
    const char* key;
    bool had_prev = false;
    std::string prev;
    ScopedEnv(const char* k, const char* val) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_prev = true;
            prev = cur;
        }
        set_env_var(k, val);
    }
    ~ScopedEnv() {
        set_env_var(key, had_prev ? prev.c_str() : nullptr);
    }
};

// Helper: feed text piece-by-piece into guard; returns raw char offset when triggered (or -1).
int feed_pieces_until_stop(PersistentContentLoopGuard& g,
                           const std::vector<std::string>& pieces,
                           bool also_call_check_every_64 = false) {
    int raw_chars = 0;
    int64_t tok = 1000;
    for (const auto& p : pieces) {
        g.observe(tok++, p);
        raw_chars += static_cast<int>(p.size());
        if (g.ws_norm_hard_stop()) {
            return raw_chars;
        }
        if (also_call_check_every_64 && g.due_for_check()) {
            g.mark_checked();
            if (g.check(p)) {
                return raw_chars;
            }
        }
    }
    return -1;
}

std::vector<std::string> split_into_chunks(const std::string& s, size_t chunk_sz) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size(); i += chunk_sz) {
        out.push_back(s.substr(i, chunk_sz));
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Settings registry & env resolvers
// ---------------------------------------------------------------------------
void test_settings_and_env() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    bool found_sse = false;
    bool found_ws = false;
    bool unique_ok = true;
    for (const auto& spec : reg) {
        if (!seen.insert(std::string(spec.name)).second) {
            unique_ok = false;
            std::fprintf(stderr, "DUPLICATE setting: %s\n", spec.name);
        }
        if (std::strcmp(spec.name, "NEFON_SSE_QUEUE_KEEPALIVE_S") == 0) {
            found_sse = true;
            check(spec.type == hf::settings::Type::Int, "NEFON_SSE_QUEUE_KEEPALIVE_S type == Int");
            check(std::strcmp(spec.default_value, "15") == 0, "NEFON_SSE_QUEUE_KEEPALIVE_S default == 15");
            check(spec.has_range && spec.min_value == 0.0 && spec.max_value == 300.0,
                  "NEFON_SSE_QUEUE_KEEPALIVE_S range == [0, 300]");
        } else if (std::strcmp(spec.name, "NEFON_CONTENT_LOOP_WS_NORM") == 0) {
            found_ws = true;
            check(spec.type == hf::settings::Type::Bool, "NEFON_CONTENT_LOOP_WS_NORM type == Bool");
            check(std::strcmp(spec.default_value, "1") == 0, "NEFON_CONTENT_LOOP_WS_NORM default == 1");
        }
    }
    check(unique_ok, "settings_registry names are all unique");
    check(found_sse, "NEFON_SSE_QUEUE_KEEPALIVE_S registered");
    check(found_ws, "NEFON_CONTENT_LOOP_WS_NORM registered");

    // Env resolver: NEFON_SSE_QUEUE_KEEPALIVE_S
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", nullptr);
        check(resolve_sse_queue_keepalive_s_from_env() == 15, "SSE KA unset -> 15");
    }
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", "0");
        check(resolve_sse_queue_keepalive_s_from_env() == 0, "SSE KA 0 -> 0");
    }
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", "-10");
        check(resolve_sse_queue_keepalive_s_from_env() == 0, "SSE KA negative -> 0");
    }
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", "45");
        check(resolve_sse_queue_keepalive_s_from_env() == 45, "SSE KA 45 -> 45");
    }
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", "999");
        check(resolve_sse_queue_keepalive_s_from_env() == 300, "SSE KA 999 -> clamped 300");
    }
    {
        ScopedEnv e("NEFON_SSE_QUEUE_KEEPALIVE_S", "bogus");
        check(resolve_sse_queue_keepalive_s_from_env() == 15, "SSE KA bogus -> default 15");
    }

    // Env resolver: NEFON_CONTENT_LOOP_WS_NORM
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", nullptr);
        check(resolve_content_loop_ws_norm_from_env(), "WS norm unset -> true");
    }
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "1");
        check(resolve_content_loop_ws_norm_from_env(), "WS norm 1 -> true");
    }
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "true");
        check(resolve_content_loop_ws_norm_from_env(), "WS norm true -> true");
    }
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "0");
        check(!resolve_content_loop_ws_norm_from_env(), "WS norm 0 -> false");
    }
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "false");
        check(!resolve_content_loop_ws_norm_from_env(), "WS norm false -> false");
    }
    {
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "OFF");
        check(!resolve_content_loop_ws_norm_from_env(), "WS norm OFF -> false");
    }

    check(std::strcmp(content_loop_trigger_suffix(ContentLoopTrigger::WsNormalized), "ws_norm") == 0,
          "WsNormalized suffix == ws_norm");
    check(std::strcmp(content_loop_trigger_reason(ContentLoopTrigger::WsNormalized),
                      "content_loop:ws_norm") == 0,
          "WsNormalized reason == content_loop:ws_norm");
}

// ---------------------------------------------------------------------------
// 2. Fix B: Exact live Lean 4 reproducer & variants
// ---------------------------------------------------------------------------
void test_ws_norm_live_reproducers() {
    // Variant A: exact live reproducer ("exact False.elim (by\n" + 2*i spaces + "-- impossible\n")
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 40; ++i) {
            pieces.push_back("exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "-- impossible\n");
        }
        PersistentContentLoopGuard g;
        check(!g.ws_norm_enabled, "struct default ws_norm_enabled == false (preserves legacy tests)");
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(stop_at > 0 && stop_at < 500, "Lean Variant A aborts in < 500 chars");
        check(g.ws_norm_period() == 35, "Lean Variant A period == 35");
        check(g.check(""), "Lean Variant A check() returns true");
        check(g.last_trigger == ContentLoopTrigger::WsNormalized,
              "Lean Variant A last_trigger == WsNormalized");
        // Verify exact cycle 8: 8 * 35 + sum_{i=0..7}(2*i) = 280 + 56 = 336 chars
        check(stop_at == 336, "Lean Variant A aborts at exact cycle 8 (336 raw chars)");
    }

    // Variant B: growing +2 indent on BOTH lines
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 40; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i + 2), ' ') + "-- impossible\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        // 8 * 35 + (0+2+2+4+4+6+6+8+8+10+10+12+12+14+14+16) = 280 + 128 = 408
        check(stop_at == 408, "Lean Variant B (+2 both lines) aborts at exact cycle 8 (408 raw chars)");
        check(g.ws_norm_period() == 35, "Lean Variant B period == 35");
    }

    // Variant C: tabs, trailing spaces before \n, CRLF, arbitrary 3-char token splitting
    {
        std::string full;
        for (int i = 0; i < 20; ++i) {
            const std::string sp1(static_cast<size_t>(i + 1), i % 2 ? '\t' : ' ');
            const std::string sp2(static_cast<size_t>(i + 2), ' ');
            full += sp1 + "exact\t  False.elim   (by   \r\n";
            full += sp2 + "--\t\timpossible\t  \r\n";
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, split_into_chunks(full, 3));
        check(stop_at > 0 && stop_at < 500, "Lean Variant C (tabs/CRLF/trailing ws/3-byte chunks) aborts < 500 chars");
        check(g.ws_norm_period() == 35, "Lean Variant C period == 35");
    }

    // Variant D1: Tool-call phase (literal newlines) — MUST still hard-abort even after [TOOL_CALLS]
    {
        std::vector<std::string> pieces;
        pieces.push_back("[TOOL_CALLS]write[ARGS]{\"path\":\"Proof.lean\",\"content\":\"");
        for (int i = 0; i < 30; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i + 2), ' ') + "-- impossible\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        g.allow_tool_call_latch = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(g.tool_call_active, "Tool-call Variant D1 latches tool_call_active");
        check(stop_at > 0 && stop_at < 500, "Tool-call Variant D1 aborts < 500 chars despite latch");
        check(g.check("") && g.last_trigger == ContentLoopTrigger::WsNormalized,
              "Tool-call Variant D1 check() returns WsNormalized despite tool_call_active");
    }

    // Variant D2: Tool-call phase (JSON-escaped \\n newlines)
    {
        std::vector<std::string> pieces;
        pieces.push_back("[TOOL_CALLS]write[ARGS]{\"content\":\"");
        for (int i = 0; i < 30; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "exact False.elim (by\\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i + 2), ' ') + "-- impossible\\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        g.allow_tool_call_latch = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(g.tool_call_active, "Tool-call Variant D2 latches tool_call_active");
        check(stop_at > 0 && stop_at < 550, "Tool-call Variant D2 (JSON-escaped \\n) aborts promptly");
        check(g.check("") && g.last_trigger == ContentLoopTrigger::WsNormalized,
              "Tool-call Variant D2 returns WsNormalized");
    }

    // Variant E: Single-line loop without newlines (varying interior space runs)
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 30; ++i) {
            pieces.push_back("foo(a," + std::string(static_cast<size_t>(i + 1), ' ') +
                             "b, c) + bar(d, e); ");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(stop_at > 0 && stop_at < 600, "Single-line varying-space loop aborts promptly");
        check(g.ws_norm_hard_stop(), "Single-line loop sets ws_norm_hard_stop");
    }

    // Variant F: 3-line normalized growing-indent cycle
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 20; ++i) {
            const std::string ind(static_cast<size_t>(2 * i), ' ');
            pieces.push_back(ind + "have h : False := by\n");
            pieces.push_back(ind + "  exact False.elim (by\n");
            pieces.push_back(ind + "    -- impossible\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(stop_at > 0 && stop_at < 750, "3-line Lean growing-indent loop aborts at cycle 8");
        check(g.ws_norm_period() == 56, "3-line Lean cycle period == 56");
    }

    // Variant G: NEFON_CONTENT_LOOP_WS_NORM=0 disables detector cleanly
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 20; ++i) {
            pieces.push_back("exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "-- impossible\n");
        }
        PersistentContentLoopGuard g;
        ScopedEnv e("NEFON_CONTENT_LOOP_WS_NORM", "0");
        g.ws_norm_enabled = resolve_content_loop_ws_norm_from_env();
        check(!g.ws_norm_enabled, "env=0 disables ws_norm_enabled");
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(stop_at == -1, "env=0 does not trigger ws_norm_hard_stop");
        check(!g.check(""), "env=0 check() stays false");
    }

    // Variant H: reset() clears ws_norm state but keeps ws_norm_enabled
    {
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        std::vector<std::string> pieces;
        for (int i = 0; i < 10; ++i) {
            pieces.push_back("exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "-- impossible\n");
        }
        check(feed_pieces_until_stop(g, pieces) > 0, "pre-reset triggers");
        g.reset();
        check(g.ws_norm_enabled, "reset preserves ws_norm_enabled");
        check(!g.ws_norm_hard_stop(), "reset clears ws_norm_hard_stop");
        check(g.ws_norm_count() == 0, "reset clears ws_norm_count");
        check(g.ws_norm_period() == 0, "reset clears ws_norm_period");
        check(feed_pieces_until_stop(g, pieces) > 0, "post-reset triggers again cleanly");
    }

    // Variant I: Exact 1-line normalized cycle (period >= 24)
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 12; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') +
                             "exact False.elim (by exact True)\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        const int stop_at = feed_pieces_until_stop(g, pieces);
        check(stop_at > 0 && stop_at < 450, "1-line growing-indent cycle (33 bytes) aborts at cycle 8");
        check(g.ws_norm_period() == 33, "1-line cycle period == 33");
    }
}

// ---------------------------------------------------------------------------
// 3. Fix B: False-positive suite (MUST be 0 false positives!)
// ---------------------------------------------------------------------------
void test_ws_norm_no_false_positives() {
    // FP1: 200-row JSON array with incrementing IDs
    {
        std::vector<std::string> pieces;
        pieces.push_back("[\n");
        for (int i = 1; i <= 200; ++i) {
            pieces.push_back("  {\"id\": " + std::to_string(i) +
                             ", \"name\": \"record_" + std::to_string(i) +
                             "\", \"ok\": true},\n");
        }
        pieces.push_back("]\n");
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP1: 200-row JSON array with incrementing IDs -> 0 false positives");
    }

    // FP2: 100-row Markdown table with differing rows
    {
        std::vector<std::string> pieces;
        pieces.push_back("| Id | Name | Status |\n|---|---|---|\n");
        for (int i = 1; i <= 100; ++i) {
            pieces.push_back("| " + std::to_string(i) + " | item_" + std::to_string(i) +
                             " | pass |\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP2: 100-row Markdown table -> 0 false positives");
    }

    // FP3: 60-char punctuation dividers (=====, -----, }}}}}}, |---|---|---|)
    {
        const char* dividers[] = {
            "============================================================\n",
            "------------------------------------------------------------\n",
            "}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}\n",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        };
        for (size_t d = 0; d < 4; ++d) {
            std::vector<std::string> pieces;
            for (int i = 0; i < 20; ++i) {
                pieces.push_back(std::string(static_cast<size_t>(i), ' ') + dividers[d]);
            }
            PersistentContentLoopGuard g;
            g.ws_norm_enabled = true;
            check(feed_pieces_until_stop(g, pieces, true) == -1,
                  "FP3: punctuation divider lines -> 0 false positives");
        }
    }

    // FP4: Single distinct alphanumeric word repeated >= 8 times ("word word ..." / "-- TODO\n")
    {
        std::vector<std::string> p1, p2, p3;
        for (int i = 0; i < 20; ++i) {
            p1.push_back(std::string(static_cast<size_t>(i), ' ') + "alpha alpha alpha alpha alpha alpha\n");
            p2.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "-- TODO -- TODO -- TODO -- TODO\n");
            p3.push_back(std::string(static_cast<size_t>(i), ' ') + "foo_bar foo_bar foo_bar foo_bar\n");
        }
        PersistentContentLoopGuard g1, g2, g3;
        g1.ws_norm_enabled = true;
        g2.ws_norm_enabled = true;
        g3.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g1, p1, true) == -1,
              "FP4a: single distinct word repeated -> 0 false positives");
        check(feed_pieces_until_stop(g2, p2, true) == -1,
              "FP4b: single comment keyword repeated -> 0 false positives");
        check(feed_pieces_until_stop(g3, p3, true) == -1,
              "FP4c: single underscore identifier repeated -> 0 false positives");
    }

    // FP5: Exactly 7 repetitions (strictly below 8) of the live Lean 4 reproducer
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 7; ++i) {
            pieces.push_back("exact False.elim (by\n");
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "-- impossible\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP5: 7 repetitions of Lean reproducer (below 8) -> 0 false positives");
        check(!g.check(""), "FP5: explicit check() at 7 reps -> false");
    }

    // FP6: Real Lean 4 proof with 6 `by simp` lines + surrounding proof steps
    {
        std::vector<std::string> pieces = {
            "theorem add_zero_assoc (a b c : Nat) : (a + 0) + (b + c) = a + (b + c) := by\n",
            "  cases a with\n",
            "  | zero =>\n",
            "    simp\n",
            "  | succ n ih =>\n",
            "    have h1 : n + 0 = n := by simp\n",
            "    have h2 : n + 0 = n := by simp\n",
            "    have h3 : n + 0 = n := by simp\n",
            "    have h4 : n + 0 = n := by simp\n",
            "    have h5 : n + 0 = n := by simp\n",
            "    have h6 : n + 0 = n := by simp\n",
            "    rw [h1, h2, h3, h4, h5, h6]\n",
            "    exact rfl\n",
        };
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP6: real Lean proof with 6 'by simp' lines -> 0 false positives");
    }

    // FP7: Short < 24-char cycle repeated 8 times ("by simp\n" * 8 = 64 bytes)
    {
        std::vector<std::string> pieces;
        for (int i = 0; i < 8; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(2 * i), ' ') + "by simp\n");
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP7: 8x short 8-char 'by simp\\n' -> 0 false positives");
    }

    // FP8: Ring wraparound stress (> 4096 normalized bytes, > 512-byte period) — no UB/ASan
    {
        std::vector<std::string> pieces;
        std::string big_line(540, 'a');
        big_line += " endtok\n";
        for (int i = 0; i < 12; ++i) {
            pieces.push_back(std::string(static_cast<size_t>(i), ' ') + big_line);
        }
        PersistentContentLoopGuard g;
        g.ws_norm_enabled = true;
        check(feed_pieces_until_stop(g, pieces, true) == -1,
              "FP8: period > 512 ring wraparound -> 0 false positives & no UB");
        check(g.ws_norm_count() == PersistentContentLoopGuard::kWsNormRingCap,
              "FP8: ring saturates cleanly at 4096 bytes");
    }
}

// ---------------------------------------------------------------------------
// 4. Fix B: LiveSessionMonitor circuit_breakers.loop_warn telemetry
// ---------------------------------------------------------------------------
void test_circuit_breaker_telemetry() {
    LiveSessionMonitor mon;
    LiveSessionMonitor::BeginTurnInfo info;
    info.req_id = 42;
    info.session_id = "pi_agent_1";
    info.client = "pi-agent";
    info.endpoint = "/v1/chat/completions";
    info.model = "nefon";
    info.prompt_tokens = 128;
    const uint64_t seq = mon.begin_turn(info);
    check(seq > 0, "begin_turn returned seq > 0");

    mon.record_loop_guard(
        seq,
        content_loop_trigger_reason(ContentLoopTrigger::WsNormalized),
        "hard-aborted normalized answer loop",
        /*alert=*/true);

    const auto snap = mon.to_json(0, 0, 0, 131072);
    check(snap.contains("circuit_breakers") && snap["circuit_breakers"].contains("loop_warn"),
          "snapshot contains circuit_breakers.loop_warn");
    const auto& lw = snap["circuit_breakers"]["loop_warn"];
    check(lw.value("status", "") == "alert", "loop_warn status == alert");
    check(lw.value("detail", "").find("content_loop:ws_norm") != std::string::npos,
          "loop_warn detail mentions content_loop:ws_norm");
}

// ---------------------------------------------------------------------------
// 5. Fix A: SseQueueKeepAlive unit test & multi-threaded PriorityTurnGate tests
// ---------------------------------------------------------------------------
void test_sse_queue_keepalive_unit() {
    std::string buf;
    bool writable = true;
    bool fail_write = false;
    auto is_writable = [&]() { return writable; };
    auto write_fn = [&](const char* d, size_t n) {
        if (fail_write) return false;
        buf.append(d, n);
        return true;
    };

    SseQueueKeepAlive ka(1000, 15000, true);
    check(ka.poll(1000, is_writable, write_fn) && buf.empty(), "KA t=1000: not due");
    check(ka.poll(15999, is_writable, write_fn) && buf.empty(), "KA t=15999: not due");
    check(ka.poll(16000, is_writable, write_fn) && buf == ": queued\n\n",
          "KA t=16000: emits exact ': queued\\n\\n'");
    check(ka.sent_count == 1, "KA sent_count == 1");
    check(ka.poll(31000, is_writable, write_fn) && buf == ": queued\n\n: queued\n\n",
          "KA t=31000: emits second ': queued\\n\\n'");
    check(ka.sent_count == 2, "KA sent_count == 2");

    // Disabled (interval=0) sends 0 frames but still checks is_writable
    SseQueueKeepAlive ka_off(1000, 0, true);
    std::string off_buf;
    check(ka_off.poll(999999, is_writable, [&](const char* d, size_t n) {
              off_buf.append(d, n);
              return true;
          }) && off_buf.empty(),
          "KA disabled (0): emits 0 frames");
    writable = false;
    check(!ka_off.poll(999999, is_writable, write_fn),
          "KA disabled (0): still aborts when is_writable()==false");

    // mark_started() suppresses queued frames while keeping disconnect check
    writable = true;
    ka.mark_started();
    const size_t before = buf.size();
    check(ka.poll(999999, is_writable, write_fn) && buf.size() == before,
          "KA after mark_started: no more ': queued' frames");
    writable = false;
    check(!ka.poll(999999, is_writable, write_fn),
          "KA after mark_started: still detects disconnect");

    // write failure returns false immediately
    writable = true;
    fail_write = true;
    SseQueueKeepAlive ka_wf(0, 100, true);
    check(!ka_wf.poll(200, is_writable, write_fn), "KA write failure returns false");
}

void test_turn_gate_keepalive_contention() {
    PriorityTurnGate gate;

    // 5a: Lock contention emits ": queued\n\n" heartbeats while blocked, does NOT hold
    //     PriorityTurnGate::mtx_ during socket write, and acquires cleanly when unlocked.
    {
        auto holder = gate.acquire(RequestPriority::Normal);
        check(static_cast<bool>(holder), "5a: holder acquires slot");

        std::atomic<bool> waiter_entered_write{false};
        std::atomic<bool> waiter_acquired{false};
        std::atomic<int> queued_frames{0};
        std::atomic<bool> lock_free_during_write{false};
        std::string frames;
        std::mutex frames_mu;

        std::thread t_waiter([&]() {
            SseQueueKeepAlive ka(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now().time_since_epoch()).count(),
                /*interval_ms_in=*/35,
                /*enabled_in=*/true);
            auto lease = gate.acquire(
                RequestPriority::Normal,
                [&]() -> bool {
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now().time_since_epoch()).count();
                    const bool alive = ka.poll(
                        now_ms,
                        []() { return true; },
                        [&](const char* d, size_t n) {
                            // Signal introspection thread that we are inside slow write_fn
                            waiter_entered_write.store(true, std::memory_order_release);
                            std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            {
                                std::lock_guard<std::mutex> lk(frames_mu);
                                frames.append(d, n);
                            }
                            queued_frames.fetch_add(1, std::memory_order_relaxed);
                            return true;
                        });
                    return !alive;
                },
                /*poll_ms=*/10);
            waiter_acquired.store(static_cast<bool>(lease), std::memory_order_release);
        });

        // Wait until waiter enters its first write_fn, then probe queue_counts() concurrently!
        const auto probe_deadline = Clock::now() + std::chrono::milliseconds(500);
        while (!waiter_entered_write.load(std::memory_order_acquire) && Clock::now() < probe_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check(waiter_entered_write.load(std::memory_order_acquire), "5a: waiter emitted keepalive while blocked");
        const auto t_probe0 = Clock::now();
        const auto qc = gate.queue_counts();
        const auto probe_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - t_probe0).count();
        // If mtx_ were held during the 15ms sleep inside write_fn, queue_counts() would stall >=10ms.
        lock_free_during_write.store(qc.total() == 1 && probe_ms < 10);
        check(lock_free_during_write.load(),
              "5a: PriorityTurnGate::mtx_ NOT held during keepalive write_fn (probe < 10ms)");

        std::this_thread::sleep_for(std::chrono::milliseconds(180));
        holder.release();
        t_waiter.join();

        check(waiter_acquired.load(std::memory_order_acquire),
              "5a: waiter acquires slot cleanly after holder releases");
        check(queued_frames.load() >= 3,
              "5a: waiter emitted >= 3 ': queued\\n\\n' heartbeats while blocked");
        std::string expected;
        for (int i = 0; i < queued_frames.load(); ++i) expected += ": queued\n\n";
        check(frames == expected, "5a: emitted bytes are exact repeated ': queued\\n\\n'");
        check(gate.queue_counts().total() == 0, "5a: queue empty after waiter finishes");
    }

    // 5b: Dead client (is_writable() flips false) aborts BEFORE acquiring GPU slot
    {
        auto holder = gate.acquire(RequestPriority::Normal);
        check(static_cast<bool>(holder), "5b: holder acquires slot");

        std::atomic<bool> writable{true};
        std::atomic<bool> waiter_acquired{false};
        std::atomic<int> frames_sent{0};
        std::atomic<int64_t> waiter_elapsed_ms{-1};

        std::thread t_waiter([&]() {
            const auto t0 = Clock::now();
            SseQueueKeepAlive ka(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now().time_since_epoch()).count(),
                /*interval_ms_in=*/30,
                /*enabled_in=*/true);
            auto lease = gate.acquire(
                RequestPriority::Normal,
                [&]() -> bool {
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now().time_since_epoch()).count();
                    const bool alive = ka.poll(
                        now_ms,
                        [&]() { return writable.load(std::memory_order_acquire); },
                        [&](const char*, size_t) {
                            frames_sent.fetch_add(1, std::memory_order_relaxed);
                            return true;
                        });
                    return !alive;
                },
                /*poll_ms=*/10);
            waiter_acquired.store(static_cast<bool>(lease), std::memory_order_release);
            waiter_elapsed_ms.store(
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count(),
                std::memory_order_release);
        });

        while (frames_sent.load(std::memory_order_relaxed) < 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        writable.store(false, std::memory_order_release);
        t_waiter.join();

        check(!waiter_acquired.load(std::memory_order_acquire),
              "5b: dead client aborts without acquiring slot");
        check(waiter_elapsed_ms.load() < 150,
              "5b: dead client aborts promptly while holder still active");
        check(gate.queue_counts().total() == 0,
              "5b: dead client cleanly erased from waiters_");
        holder.release();

        // Confirm slot is completely free (no leak/deadlock)
        auto next = gate.acquire(RequestPriority::Normal);
        check(static_cast<bool>(next), "5b: subsequent request acquires immediately");
    }

    // 5c: write_fn returns false (broken pipe mid-keepalive) -> immediate abort, no lost slot
    {
        auto holder = gate.acquire(RequestPriority::Normal);
        std::atomic<int> write_attempts{0};
        std::atomic<bool> waiter_acquired{false};

        std::thread t_waiter([&]() {
            SseQueueKeepAlive ka(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now().time_since_epoch()).count(),
                /*interval_ms_in=*/25,
                /*enabled_in=*/true);
            auto lease = gate.acquire(
                RequestPriority::Normal,
                [&]() -> bool {
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now().time_since_epoch()).count();
                    const bool alive = ka.poll(
                        now_ms,
                        []() { return true; },
                        [&](const char*, size_t) {
                            return write_attempts.fetch_add(1) == 0; // fail 2nd write
                        });
                    return !alive;
                },
                /*poll_ms=*/10);
            waiter_acquired.store(static_cast<bool>(lease), std::memory_order_release);
        });

        t_waiter.join();
        check(write_attempts.load() == 2, "5c: aborted on 2nd failed keepalive write");
        check(!waiter_acquired.load(), "5c: broken-pipe waiter did not acquire slot");
        check(gate.queue_counts().total() == 0, "5c: queue clean after broken-pipe abort");
        holder.release();
        auto after = gate.acquire(RequestPriority::Normal);
        check(static_cast<bool>(after), "5c: subsequent acquire succeeds with zero deadlock");
    }

    // 5d: Multi-threaded cancel-vs-grant race stress test (no lost slots, no deadlocks)
    {
        std::atomic<int> acquired_total{0};
        std::atomic<int> cancelled_total{0};
        std::vector<std::thread> workers;
        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i]() {
                for (int r = 0; r < 25; ++r) {
                    int polls = 0;
                    auto lease = gate.acquire(
                        (i == 0) ? RequestPriority::High : RequestPriority::Normal,
                        [&]() -> bool {
                            ++polls;
                            if ((r + i) % 3 == 0 && polls >= 2) return true;
                            std::this_thread::yield();
                            return false;
                        },
                        /*poll_ms=*/2);
                    if (lease) {
                        acquired_total.fetch_add(1, std::memory_order_relaxed);
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    } else {
                        cancelled_total.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        check(acquired_total.load() + cancelled_total.load() == 100,
              "5d: all 100 racing acquire attempts completed");
        check(acquired_total.load() > 0, "5d: stress test acquired slots cleanly");
        check(gate.queue_counts().total() == 0, "5d: queue empty after stress test");
        auto final_lease = gate.acquire_for(RequestPriority::Normal, nullptr, 100);
        check(static_cast<bool>(final_lease), "5d: final acquire succeeds (zero lost slots)");
    }
}

} // namespace

int main() {
    test_settings_and_env();
    test_ws_norm_live_reproducers();
    test_ws_norm_no_false_positives();
    test_circuit_breaker_telemetry();
    test_sse_queue_keepalive_unit();
    test_turn_gate_keepalive_contention();

    std::printf("W106_T12_TEST checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
