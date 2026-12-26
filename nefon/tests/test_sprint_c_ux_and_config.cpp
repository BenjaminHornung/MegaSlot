// Sprint C CPU Unit Test Suite (0% GPU):
//   1. prefix_xray_and_latched_breakers - NewSession, +10K append, ClientEdit +-12 snippets,
//                                         NoCheckpoint vs Evicted, privacy strip, latched per-session alarm,
//                                         online cost recalibration
//   2. active_ctl_abort_and_close_think - atomic CAS bit packing, 200 valid / 409 stale, independent bits
//   3. sse_viewer_cap_and_clean_shutdown - 4 concurrent SSE viewers ok, 5th returns 503, disconnect frees slot,
//                                         stop exits cleanly in < 1 s
//   4. runtime_config_and_one_way_readonly - POST /api/config live fields, spill-preview matches trim,
//                                         pinned_lora 409 busy / 400 unknown, one-way living_core_readonly (403)
//   5. daily_savings_ledger             - s_prefix, s_spec, MTP/.clm split, per-client rows, midnight reset
//   6. clm_workspace_hunk_ingest        - Opus clm_test stale-rule fix (replace=true), JSON-escaped \n hits,
//                                         rev invalidation (spec_len=0 preserves probe chains), residual stays false
//   7. gpu_telemetry_bridge_json        - fresh JSON ok, stale >5000ms rejected to duty_est, pp_dpm parser,
//                                         clean 1 Hz thread stop
//   8. web_ui_sprint_c_assertions       - Sprint C UI hooks present

#include "gpu_telemetry.hpp"
#include "httplib.h"
#include "live_session_monitor.hpp"
#include "living_core_api.hpp"
#include "nemochonk_clm_sidecar.hpp"
#include "nemochonk_http_server.hpp"
#include "prefix_disk_spill.hpp"
#include "settings_registry.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace hf;
using namespace hf::nemochonk;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

std::string unique_tmp_dir(const char* tag) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
    return (fs::temp_directory_path() / (std::string("megaslot_sprint_c_") + tag + "_" + std::to_string(ns))).string();
}

Hash128 mk_hash(uint64_t s, uint64_t i) {
    uint64_t x = (s << 32) ^ (i + 1);
    x *= 0x9E3779B97F4A7C15ULL;
    x ^= x >> 29;
    return Hash128{x * 0xBF58476D1CE4E5B9ULL, x * 0x94D049BB133111EBULL ^ s};
}

// ---------------------------------------------------------------------------
// 1. PrefixXray & Per-Session Latched Circuit Breakers
// ---------------------------------------------------------------------------
void test_prefix_xray_and_latched_breakers() {
    std::printf("  [1/8] prefix_xray_and_latched_breakers...\n");
    using M = LiveSessionMonitor;
    using Xr = M::PrefixXray;

    auto mk_toks = [](size_t n, int64_t base = 100) {
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = base + static_cast<int64_t>(i % 997);
        return v;
    };
    auto decode_fn = [](int64_t tid) -> std::string {
        if (tid == 7771) return "13:17";
        if (tid == 7772) return "13:18";
        return "tok" + std::to_string(tid % 10) + " ";
    };

    M m;
    // NewSession (24K prompt, 0 reused) -> NEVER trips PREFIX_BUST
    auto p1 = mk_toks(24000);
    p1[8214] = 7771;
    M::BeginTurnInfo i1;
    i1.client = "pi";
    i1.endpoint = "/v1/messages";
    i1.prompt_tokens = p1.size();
    i1.is_linear_followup = true;
    auto s1 = m.begin_turn(i1);
    auto xr1 = m.record_prefix_xray(s1, p1.data(), p1.size(), 0, false, decode_fn, 7200.0);
    m.mark_prefill_done(s1, 0, 7200.0, true);
    m.finish_turn(s1, "stop", 7200.0, 200.0, 20, 10, 0, 0);
    check(xr1.cause == Xr::Cause::NewSession, "first turn classified as NewSession");
    check(m.to_json(0, p1.size())["circuit_breakers"]["prefix_bust"]["status"] == "ok",
          "NewSession never trips PREFIX_BUST");

    // Clean append + 10K tool result (24K -> 34K, 24K reused) -> NEVER false-alarms
    auto p2 = p1;
    auto extra = mk_toks(10000, 500);
    p2.insert(p2.end(), extra.begin(), extra.end());
    M::BeginTurnInfo i2 = i1;
    i2.prompt_tokens = p2.size();
    auto s2 = m.begin_turn(i2);
    auto xr2 = m.record_prefix_xray(s2, p2.data(), p2.size(), p1.size(), false, decode_fn, 3000.0);
    m.mark_prefill_done(s2, p1.size(), 3000.0, true);
    m.finish_turn(s2, "stop", 3000.0, 200.0, 20, 10, 0, 0);
    check(xr2.cause == Xr::Cause::None, "clean +10K append classified as None");
    check(m.to_json(0, p2.size())["circuit_breakers"]["prefix_bust"]["status"] == "ok",
          "clean +10K tool result never false-alarms PREFIX_BUST");

    // ClientEdit at token 8214 ("13:17" -> "13:18")
    auto p3 = p2;
    p3[8214] = 7772;
    M::BeginTurnInfo i3 = i1;
    i3.prompt_tokens = p3.size();
    auto s3 = m.begin_turn(i3);
    auto xr3 = m.record_prefix_xray(s3, p3.data(), p3.size(), 8192, false, decode_fn, 8000.0);
    m.mark_prefill_done(s3, 8192, 8000.0, true);
    m.finish_turn(s3, "stop", 8000.0, 200.0, 20, 10, 0, 0);
    check(xr3.cause == Xr::Cause::ClientEdit, "mid-prompt edit classified as ClientEdit");
    check(xr3.first_diff == 8214, "exact first_diff == 8214");
    check(xr3.before.find("13:17") != std::string::npos, "before snippet captures 13:17");
    check(xr3.after.find("13:18") != std::string::npos, "after snippet captures 13:18");
    check(xr3.lost_s > 5.0f, "lost_s positive from T(lcp, prev_len)");
    const std::string banner = M::format_xray_banner(xr3);
    check(banner.find("BUST @ tok 8,214") != std::string::npos && banner.find("client edit") != std::string::npos,
          "banner formatted cleanly with token & cause");
    check(m.to_json(0, p3.size())["circuit_breakers"]["prefix_bust"]["status"] != "ok",
          "ClientEdit trips PREFIX_BUST breaker");

    // Small guest/title call MUST NOT clear main session's latched alarm!
    M::BeginTurnInfo ig;
    ig.client = "title-guest";
    ig.endpoint = "/v1/chat/completions";
    ig.prompt_tokens = 400;
    ig.is_linear_followup = false;
    auto sg = m.begin_turn(ig);
    auto gtoks = mk_toks(400, 99);
    (void)m.record_prefix_xray(sg, gtoks.data(), gtoks.size(), 0, false, decode_fn, 80.0);
    m.mark_prefill_done(sg, 0, 80.0, false);
    m.finish_turn(sg, "stop", 80.0, 50.0, 10, 0, 0, 0);
    const auto j_after_guest = m.to_json(0, 410);
    check(j_after_guest["circuit_breakers"]["prefix_bust"]["status"] != "ok",
          "guest/title call does NOT clear main session's latched PREFIX_BUST alarm");
    check(!j_after_guest["prefix_bust_sessions"].empty(),
          "prefix_bust_sessions tracks latched session");

    // Another clean session ALSO does NOT clear pi's latched alarm!
    M::BeginTurnInfo ic2;
    ic2.client = "claude-code";
    ic2.endpoint = "/v1/messages";
    ic2.prompt_tokens = 12000;
    ic2.is_linear_followup = true;
    auto pc2 = mk_toks(12000, 300);
    auto sc2a = m.begin_turn(ic2);
    (void)m.record_prefix_xray(sc2a, pc2.data(), pc2.size(), 0, false, decode_fn, 3500.0);
    m.mark_prefill_done(sc2a, 0, 3500.0, true);
    m.finish_turn(sc2a, "stop", 3500.0, 100.0, 10, 5, 0, 0);
    auto sc2b = m.begin_turn(ic2);
    (void)m.record_prefix_xray(sc2b, pc2.data(), pc2.size(), pc2.size(), false, decode_fn, 200.0);
    m.mark_prefill_done(sc2b, pc2.size(), 200.0, true);
    m.finish_turn(sc2b, "stop", 200.0, 100.0, 10, 5, 0, 0);
    check(m.to_json(0, 12000)["circuit_breakers"]["prefix_bust"]["status"] != "ok",
          "different session clean turn does NOT clear pi's latched alarm");

    // Clean turn on THAT SAME session (pi) clears the latch!
    auto p4 = p3;
    auto extra2 = mk_toks(512, 800);
    p4.insert(p4.end(), extra2.begin(), extra2.end());
    M::BeginTurnInfo i4 = i1;
    i4.prompt_tokens = p4.size();
    auto s4 = m.begin_turn(i4);
    auto xr4 = m.record_prefix_xray(s4, p4.data(), p4.size(), p3.size(), false, decode_fn, 200.0);
    m.mark_prefill_done(s4, p3.size(), 200.0, true);
    m.finish_turn(s4, "stop", 200.0, 100.0, 10, 5, 0, 0);
    check(xr4.cause == Xr::Cause::None, "clean follow-up on pi is None");
    check(m.to_json(0, p4.size())["circuit_breakers"]["prefix_bust"]["status"] == "ok",
          "clean turn on SAME session clears latched PREFIX_BUST");

    // NoCheckpoint vs Evicted
    auto s5 = m.begin_turn(i4);
    auto xr5 = m.record_prefix_xray(s5, p4.data(), p4.size(), 1024, false, decode_fn, 9000.0);
    check(xr5.cause == Xr::Cause::NoCheckpoint, "reused < lcp - 256 without eviction -> NoCheckpoint");
    auto s6 = m.begin_turn(i4);
    auto xr6 = m.record_prefix_xray(s6, p4.data(), p4.size(), 1024, true, decode_fn, 9000.0);
    check(xr6.cause == Xr::Cause::Evicted, "reused < lcp - 256 with eviction -> Evicted");

    // Privacy mode: capture_text=false strips before/after strictly!
    M mp;
    mp.set_capture_text(false);
    auto sp1 = mp.begin_turn(i1);
    (void)mp.record_prefix_xray(sp1, p1.data(), p1.size(), 0, false, decode_fn, 7000.0);
    auto sp2 = mp.begin_turn(i3);
    auto xrp = mp.record_prefix_xray(sp2, p3.data(), p3.size(), 8192, false, decode_fn, 7000.0);
    check(xrp.cause == Xr::Cause::ClientEdit && xrp.first_diff == 8214, "privacy mode still detects ClientEdit");
    check(xrp.before.empty() && xrp.after.empty(), "privacy mode strictly strips before/after snippets");
    check(M::format_xray_banner(xrp).find("13:17") == std::string::npos, "privacy banner omits snippets");

    // Runtime toggle set_capture_text(false) scrubs already-stored snippets, latched_bust, and XRAY traces!
    {
        M ms;
        auto a1 = ms.begin_turn(i1);
        (void)ms.record_prefix_xray(a1, p1.data(), p1.size(), 0, false, decode_fn, 7000.0);
        auto a2 = ms.begin_turn(i3);
        (void)ms.record_prefix_xray(a2, p3.data(), p3.size(), 8192, false, decode_fn, 7000.0);
        check(ms.to_json(0, p3.size()).dump().find("13:17") != std::string::npos,
              "pre-scrub snapshot contains xray snippet 13:17");
        ms.set_capture_text(false);
        const std::string scrubbed = ms.to_json(0, p3.size()).dump();
        check(scrubbed.find("13:17") == std::string::npos && scrubbed.find("13:18") == std::string::npos,
              "set_capture_text(false) scrubs xray.before/after, latched_bust detail, and XRAY trace");
    }

    // Small < 4096 side call on the SAME client|endpoint MUST NOT emit bogus BUST @ tok 0 or overwrite prefix_xray!
    {
        M m_side;
        auto b1 = m_side.begin_turn(i1);
        (void)m_side.record_prefix_xray(b1, p1.data(), p1.size(), 0, false, decode_fn, 7000.0);
        m_side.mark_prefill_done(b1, 0, 7000.0, true);
        m_side.finish_turn(b1, "stop", 7000.0, 200.0, 20, 10, 0, 0);
        auto b2 = m_side.begin_turn(i3);
        (void)m_side.record_prefix_xray(b2, p3.data(), p3.size(), 8192, false, decode_fn, 7000.0);
        m_side.mark_prefill_done(b2, 8192, 7000.0, true);
        m_side.finish_turn(b2, "stop", 7000.0, 200.0, 20, 10, 0, 0);

        M::BeginTurnInfo isame = i1; // SAME client="pi", endpoint="/v1/messages"
        isame.prompt_tokens = 300;
        isame.is_linear_followup = true;
        auto small_toks = mk_toks(300, 900);
        auto bs = m_side.begin_turn(isame);
        auto xr_small = m_side.record_prefix_xray(bs, small_toks.data(), small_toks.size(), 0, false, decode_fn, 50.0);
        m_side.mark_prefill_done(bs, 0, 50.0, false);
        m_side.finish_turn(bs, "stop", 50.0, 20.0, 5, 0, 0, 0);
        check(xr_small.cause == Xr::Cause::None && !xr_small.is_bust(),
              "small <4096 side call on same client|endpoint returns Cause::None (no bogus BUST @ tok 0)");
        const auto j_side = m_side.to_json(0, 305);
        check(!j_side["prefix_xray"].is_null() &&
                  j_side["prefix_xray"]["first_diff"] == 8214 &&
                  j_side["prefix_xray"]["cause"] == "client_edit",
              "to_json() preserves latest tracked turn's prefix_xray across small <4096 side call");
    }
}

// ---------------------------------------------------------------------------
// 2. ActiveCtl Atomic CAS Abort & Force-Close-Think (200 / 409)
// ---------------------------------------------------------------------------
void test_active_ctl_abort_and_close_think() {
    std::printf("  [2/8] active_ctl_abort_and_close_think...\n");
    std::atomic<uint64_t> active_ctl{0};
    active_ctl.store(812ULL << 2, std::memory_order_release);

    check(!apply_active_ctl_command(active_ctl, 811, kActiveCtlAbortBit), "stale turn_seq 811 rejected");
    check(!apply_active_ctl_command(active_ctl, 813, kActiveCtlCloseThinkBit), "future turn_seq 813 rejected");
    check(!apply_active_ctl_command(active_ctl, 0, kActiveCtlAbortBit), "zero turn_seq rejected");
    check(apply_active_ctl_command(active_ctl, 812, kActiveCtlCloseThinkBit), "valid close_think accepted");
    check(check_active_ctl_bit(active_ctl, 812, kActiveCtlCloseThinkBit), "close_think bit set");
    check(!check_active_ctl_bit(active_ctl, 812, kActiveCtlAbortBit), "abort bit still clear");
    check(apply_active_ctl_command(active_ctl, 812, kActiveCtlAbortBit), "valid abort accepted");
    check(check_active_ctl_bit(active_ctl, 812, kActiveCtlAbortBit), "abort bit set");
    check(check_active_ctl_bit(active_ctl, 812, kActiveCtlCloseThinkBit), "close_think bit preserved");
    check(consume_active_ctl_bit(active_ctl, 812, kActiveCtlCloseThinkBit), "consume close_think returns true once");
    check(!consume_active_ctl_bit(active_ctl, 812, kActiveCtlCloseThinkBit), "consume close_think returns false second time");
    check(check_active_ctl_bit(active_ctl, 812, kActiveCtlAbortBit), "abort bit still set after consuming close_think");

    // HTTP endpoint test verifying 200 vs 409 semantics
    httplib::Server svr;
    auto handle_ctl = [&](const httplib::Request& req, httplib::Response& res, uint64_t bit) {
        nlohmann::json body = nlohmann::json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("turn_seq") || !body["turn_seq"].is_number_unsigned()) {
            res.status = 400;
            res.set_content("{\"error\":\"bad\"}", "application/json");
            return;
        }
        const uint64_t seq = body["turn_seq"].get<uint64_t>();
        if (!apply_active_ctl_command(active_ctl, seq, bit)) {
            res.status = 409;
            res.set_content("{\"error\":\"turn already finished\"}", "application/json");
            return;
        }
        res.status = 200;
        res.set_content("{\"ok\":true}", "application/json");
    };
    svr.Post("/api/active/abort", [&](const httplib::Request& req, httplib::Response& res) {
        handle_ctl(req, res, kActiveCtlAbortBit);
    });
    svr.Post("/api/active/close-think", [&](const httplib::Request& req, httplib::Response& res) {
        handle_ctl(req, res, kActiveCtlCloseThinkBit);
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for active_ctl test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(3);
    auto r_stale = cli.Post("/api/active/abort", "{\"turn_seq\":999}", "application/json");
    check(r_stale && r_stale->status == 409, "POST /api/active/abort stale turn_seq -> 409");
    auto r_ok1 = cli.Post("/api/active/abort", "{\"turn_seq\":812}", "application/json");
    check(r_ok1 && r_ok1->status == 200, "POST /api/active/abort valid turn_seq -> 200");
    auto r_ok2 = cli.Post("/api/active/close-think", "{\"turn_seq\":812}", "application/json");
    check(r_ok2 && r_ok2->status == 200, "POST /api/active/close-think valid turn_seq -> 200");
    active_ctl.store(0);
    auto r_fin = cli.Post("/api/active/close-think", "{\"turn_seq\":812}", "application/json");
    check(r_fin && r_fin->status == 409, "POST /api/active/close-think after clear -> 409");

    svr.stop();
    th.join();
}

// ---------------------------------------------------------------------------
// 3. Capped SSE (max 4 viewers, 5th -> 503) & Clean Shutdown (< 1 s)
// ---------------------------------------------------------------------------
void test_sse_viewer_cap_and_clean_shutdown() {
    std::printf("  [3/8] sse_viewer_cap_and_clean_shutdown...\n");
    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(32); };
    LiveSessionMonitor mon;
    std::atomic<int> viewers{0};
    std::atomic<bool> stop_flag{false};

    svr.Get("/api/live-session/stream", [&](const httplib::Request&, httplib::Response& res) {
        auto guard = std::make_shared<SseViewerGuard>(viewers, kMaxSseViewers);
        if (!guard->acquired()) {
            res.status = 503;
            res.set_content("{\"error\":\"max SSE viewers reached (4)\"}", "application/json");
            return;
        }
        res.set_chunked_content_provider("text/event-stream",
            [&, guard](size_t, httplib::DataSink& sink) mutable -> bool {
                uint64_t last_ver = mon.version();
                try {
                    const std::string init_f = "event: snapshot\ndata: {\"ok\":true}\n\n";
                    if (!sink.write(init_f.data(), init_f.size())) { sink.done(); return false; }
                    while (!stop_flag.load(std::memory_order_relaxed) && sink.is_writable()) {
                        (void)mon.wait_for_update(last_ver, std::chrono::milliseconds(250), stop_flag);
                        if (stop_flag.load(std::memory_order_relaxed) || !sink.is_writable()) break;
                        last_ver = mon.version();
                        const char ping[] = ": keepalive\n\n";
                        if (!sink.write(ping, sizeof(ping) - 1)) break;
                    }
                } catch (...) {}
                sink.done();
                return false;
            });
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for SSE test");
    std::thread srv_th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    std::atomic<bool> cli_stop[4];
    std::atomic<int> cli_status[4];
    std::thread cli_th[4];
    for (int i = 0; i < 4; ++i) {
        cli_stop[i] = false;
        cli_status[i] = 0;
        cli_th[i] = std::thread([&, i] {
            httplib::Client c("127.0.0.1", port);
            c.set_read_timeout(10);
            auto r = c.Get("/api/live-session/stream",
                [&](const httplib::Response& resp) {
                    cli_status[i].store(resp.status);
                    return !cli_stop[i].load(std::memory_order_relaxed);
                },
                [&](const char*, size_t) {
                    return !cli_stop[i].load(std::memory_order_relaxed);
                });
            (void)r;
        });
    }
    for (int w = 0; w < 50 && viewers.load() < 4; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    check(viewers.load() == 4, "all 4 SSE viewers connected simultaneously");

    // 5th viewer MUST get 503!
    {
        httplib::Client c5("127.0.0.1", port);
        c5.set_read_timeout(3);
        auto r5 = c5.Get("/api/live-session/stream");
        check(r5 && r5->status == 503, "5th concurrent SSE viewer returns HTTP 503");
    }

    // Disconnect viewer 0 -> frees slot!
    cli_stop[0].store(true);
    mon.notify_stop(); // wake immediately
    cli_th[0].join();
    for (int w = 0; w < 50 && viewers.load() > 3; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    check(viewers.load() == 3, "disconnecting 1 SSE viewer frees slot immediately");

    // Clean shutdown with 3 viewers still connected MUST complete in < 1.0 s!
    const auto t0 = Clock::now();
    stop_flag.store(true);
    mon.notify_stop();
    svr.stop();
    srv_th.join();
    const double stop_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    for (int i = 1; i < 4; ++i) {
        cli_stop[i].store(true);
        cli_th[i].join();
    }
    check(stop_ms < 1000.0, "SSE server shutdown completes in < 1 s with active viewers");
    check(viewers.load() == 0, "all SSE viewer guards released cleanly");
    std::printf("     (SSE stop=%.1f ms)\n", stop_ms);
}

// ---------------------------------------------------------------------------
// 4. RuntimeConfig, SSD Spill Preview & One-Way living_core_readonly
// ---------------------------------------------------------------------------
void test_runtime_config_and_one_way_readonly() {
    std::printf("  [4/8] runtime_config_and_one_way_readonly...\n");
    const std::string dir = unique_tmp_dir("cfg_spill");
    fs::remove_all(dir);
    constexpr size_t KV = 4096, ST = 8192;
    std::vector<uint8_t> kv(KV, 0x33), st(ST, 0x44);

    PrefixDiskSpill spill;
    check(spill.init(dir, 100ULL << 30, KV, ST, 0, 77), "spill init ok");
    for (int s = 0; s < 4; ++s) {
        std::vector<Hash128> blks, sts;
        for (int b = 0; b < 4; ++b) {
            Hash128 h = mk_hash(s + 1, b);
            PrefixDiskSpill::KvDiskMeta km{};
            km.prefix_tokens = (b + 1) * 256;
            spill.enqueue_kv(h, km, kv.data(), KV);
            blks.push_back(h);
        }
        Hash128 sh = mk_hash(s + 1, 3);
        PrefixDiskSpill::StateDiskMeta sm{};
        sm.prefix_tokens = 1024;
        spill.enqueue_state(sh, sm, st.data(), ST);
        sts.push_back(sh);
        check(spill.flush(), "spill flush ok");
        check(spill.record_session(sh, blks, sts, 1000 + s * 100), "record session ok");
    }
    const uint64_t used_before = spill.total_bytes();
    const auto prev_half = spill.preview_trim(used_before / 2);
    check(prev_half.session_count == 4, "preview sees 4 sessions");
    check(prev_half.would_delete_sessions >= 2 && prev_half.would_free_bytes > 0,
          "preview_trim predicts real deletions matching lower budget");

    RuntimeConfig cur;
    cur.spill_limit_gib = 100;
    const std::vector<std::string> loras = {"software-agentic", "pure-think"};
    RuntimeConfig next;
    std::string err;
    bool lora_chg = false, spill_chg = false;

    int st_ok = RuntimeConfigStore::validate_and_merge(
        cur,
        nlohmann::json{
            {"turbo", 1}, {"evict", false}, {"clm_spec", false}, {"clm_autosave", false},
            {"think_budget", 2048}, {"default_effort", "max"},
            {"effort_switch_mode", "append"}, {"spill_limit_gib", 50},
            {"pinned_lora", "software-agentic"}
        },
        loras, next, err, lora_chg, spill_chg);
    check(st_ok == 200 && lora_chg && spill_chg, "valid POST /api/config patch accepted");
    check(next.turbo == 1 && !next.evict && !next.clm_spec && !next.clm_autosave &&
              next.think_budget == 2048 && next.default_effort == "max" &&
              next.effort_switch_mode == "append" && next.spill_limit_gib == 50 &&
              next.pinned_lora == "software-agentic",
          "all live config fields updated");

    // Unknown LoRA rejected (400)
    int st_bad_lora = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"pinned_lora", "does-not-exist"}}, loras, cur, err, lora_chg, spill_chg);
    check(st_bad_lora == 400, "unknown pinned_lora rejected with 400");

    // Full 64-bit integer validation: 4294967296 (1ULL << 32) MUST be rejected with 400 (never truncate to 0)!
    int st_turbo_ovf = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"turbo", uint64_t{4294967296ULL}}}, loras, cur, err, lora_chg, spill_chg);
    check(st_turbo_ovf == 400, "turbo=4294967296 rejected with 400");
    int st_tb_ovf = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"think_budget", uint64_t{4294967296ULL}}}, loras, cur, err, lora_chg, spill_chg);
    check(st_tb_ovf == 400, "think_budget=4294967296 rejected with 400");
    int st_sg_ovf = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"spill_limit_gib", uint64_t{4294967296ULL}}}, loras, cur, err, lora_chg, spill_chg);
    check(st_sg_ovf == 400, "spill_limit_gib=4294967296 rejected with 400");
    int st_tb_maxu64 = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"think_budget", UINT64_MAX}}, loras, cur, err, lora_chg, spill_chg);
    check(st_tb_maxu64 == 400, "think_budget=UINT64_MAX rejected with 400");

    // One-way living_core_readonly: false -> true (200), true -> false (403)!
    LivingCoreApi lc(dir + "_lc", false);
    check(lc.handle_action("harvest", {{"action", "start"}}).http_status == 200, "LC R/W allows action");
    RuntimeConfig locked;
    int st_lock = RuntimeConfigStore::validate_and_merge(
        next, nlohmann::json{{"living_core_readonly", true}}, loras, locked, err, lora_chg, spill_chg);
    check(st_lock == 200 && locked.living_core_readonly, "living_core_readonly false -> true returns 200");
    check(lc.set_readonly(true) && lc.readonly(), "LivingCoreApi switches readonly true");
    check(lc.handle_action("harvest", {{"action", "start"}}).http_status == 403, "LC now rejects writes with 403");
    check(!lc.set_readonly(false) && lc.readonly(), "LivingCoreApi refuses true -> false");
    int st_unlock = RuntimeConfigStore::validate_and_merge(
        locked, nlohmann::json{{"living_core_readonly", false}}, loras, cur, err, lora_chg, spill_chg);
    check(st_unlock == 403, "living_core_readonly true -> false rejected with HTTP 403");

    spill.release();
    fs::remove_all(dir);
    fs::remove_all(dir + "_lc");
}

// ---------------------------------------------------------------------------
// 5. Daily Savings Ledger
// ---------------------------------------------------------------------------
void test_daily_savings_ledger() {
    std::printf("  [5/8] daily_savings_ledger...\n");
    LiveSessionMonitor m;
    const int day1 = 20261222;
    const int day2 = 20261223;
    // pi: 50K reused / 52K prompt, 1000 out in 3.5 s, t_m1_ms = 6.98 ms, MTP=600, CLM=200
    m.record_ledger_turn("pi", 50000, 52000, 1000, 3.5, 6.98, 600, 200, day1);
    m.record_ledger_turn("claude-code", 20000, 20000, 500, 2.0, 6.98, 300, 0, day1);

    const auto j1 = m.ledger_json(day1);
    check(j1["date"] == "2026-12-22", "ledger date formatted");
    check(j1["totals"]["turns"] == 2 && j1["totals"]["reused"] == 70000, "ledger totals summed");
    const double expect_pi_prefix = 2.95e-4 * 50000.0 + 2.4e-10 * 50000.0 * 50000.0;
    const double expect_pi_spec = std::max(0.0, 1000.0 * 6.98 / 1000.0 - 3.5);
    bool found_pi = false;
    for (const auto& c : j1["clients"]) {
        if (c["client"] == "pi") {
            found_pi = true;
            check(std::fabs(c["s_prefix"].get<double>() - expect_pi_prefix) < 0.05, "pi s_prefix matches a*r + b*r^2");
            check(std::fabs(c["s_spec"].get<double>() - expect_pi_spec) < 0.05, "pi s_spec matches out*t_m1/1000 - decode_s");
            check(c["mtp_accepted"] == 600 && c["clm_accepted"] == 200, "MTP vs .clm split recorded");
            check(c["s_spec_clm"].get<double>() > 0.0 && c["s_spec_mtp"].get<double>() > c["s_spec_clm"].get<double>(),
                  "s_spec split proportional to accepted tokens");
        }
    }
    check(found_pi, "pi row present in ledger");

    // Local midnight reset
    const auto j2 = m.ledger_json(day2);
    check(j2["totals"]["turns"] == 0 && j2["clients"].empty(), "ledger resets cleanly at midnight");
    m.record_ledger_turn("pi", 1000, 1000, 100, 0.4, 6.98, 50, 0, day2);
    check(m.ledger_json(day2)["totals"]["turns"] == 1, "new day starts fresh at 1 turn");
}

// ---------------------------------------------------------------------------
// 6. Workspace -> .clm Hunk Ingest (Opus clm_test.cpp port!)
// ---------------------------------------------------------------------------
void test_clm_workspace_hunk_ingest() {
    std::printf("  [6/8] clm_workspace_hunk_ingest...\n");
    ClmConfig c;
    c.vocab_size = 147456;
    ClmSidecar s(c);

    // Exact Opus stale-code-wins scenario:
    // Record old continuation, accept 6x across lengths {4,6,8}, then ingest edited hunk with replace=true!
    std::vector<int32_t> old_seq = {11,12,13,14,15,16,17,18, 21,22,23,24,25,26};
    std::vector<int32_t> new_seq = {11,12,13,14,15,16,17,18, 31,32,33,34,35,36};
    s.record_committed_tokens(old_seq.data(), old_seq.size(), 37);
    for (int i = 0; i < 6; ++i) {
        for (size_t L : {size_t{4}, size_t{6}, size_t{8}}) {
            (void)s.record_draft_outcome(old_seq.data() + 8 - L, L, 37, true);
        }
    }
    // Without replace=true, old code 21 still wins (confirms stale rule exists for normal traffic)
    s.record_committed_tokens(new_seq.data(), new_seq.size(), 37, 0, /*replace=*/false);
    int32_t draft[6] = {};
    int dlen = 0;
    check(s.query_suffix_draft(new_seq.data(), 8, 37, 6, draft, dlen) && dlen > 0 && draft[0] == 21,
          "default replace=false preserves accepted continuation 21");

    // With replace=true (workspace ingest!), new token 31 immediately replaces stale 21!
    std::vector<ClmRecordKey> keys_v1;
    const size_t repl = s.record_token_sequence(new_seq.data(), new_seq.size(), 37, 0, /*replace=*/true, &keys_v1);
    check(repl > 0 && !keys_v1.empty(), "replace=true reports replaced entries and emits keys");
    dlen = 0;
    check(s.query_suffix_draft(new_seq.data(), 8, 37, 6, draft, dlen) && dlen > 0 && draft[0] == 31,
          "after workspace replace=true ingest, draft immediately returns NEW token 31");

    // Verify draft-only: NEVER sets residual flag!
    ClmControlDenylist empty_dl;
    check(!s.has_residual_candidate(new_seq.data(), 8, 37, false, empty_dl),
          "workspace ingest is strictly draft-only (residual flag stays false)");

    // JSON-escaped helper verification
    const std::string esc = clm_json_escape("a\n\"b\"\\c\t");
    check(esc == "a\\n\\\"b\\\"\\\\c\\t", "clm_json_escape encodes \\n, \\\", \\\\, \\t");

    // Per-file rev invalidation: zero spec_len on stale keys without breaking probe chains!
    ClmWorkspaceIngestTracker tracker;
    (void)tracker.update_file(37, "evict.hpp", "sha1", keys_v1);
    std::vector<int32_t> v2_seq = {41,42,43,44,45,46,47,48, 51,52,53,54,55,56};
    std::vector<ClmRecordKey> keys_v2;
    (void)s.record_token_sequence(v2_seq.data(), v2_seq.size(), 37, 0, /*replace=*/true, &keys_v2);
    const auto stale = tracker.update_file(37, "evict.hpp", "sha2", keys_v2);
    check(!stale.empty(), "rev change detects stale keys from sha1");
    const size_t cleared = s.clear_spec_for_keys(stale);
    check(cleared > 0, "clear_spec_for_keys zeros spec_len on stale keys");
    dlen = 0;
    check(!s.query_suffix_draft(new_seq.data(), 8, 37, 6, draft, dlen),
          "invalidated sha1 hunk no longer drafted");
    dlen = 0;
    check(s.query_suffix_draft(v2_seq.data(), 8, 37, 6, draft, dlen) && dlen > 0 && draft[0] == 51,
          "sha2 hunk still reachable after spec_len=0 invalidation (probe chain intact)");

    // Non-collision regression: (1, "2a.cpp") vs (12, "a.cpp") MUST NOT collide (':' separator, not "\0")!
    ClmRecordKey k1{}; k1.tag64 = 0x1111ULL; k1.suffix_len = 4; k1.scope_id = 1;
    ClmRecordKey k2{}; k2.tag64 = 0x2222ULL; k2.suffix_len = 6; k2.scope_id = 12;
    check(tracker.update_file(1, "2a.cpp", "rev1", {k1}).empty(), "insert (1, 2a.cpp)");
    check(tracker.update_file(12, "a.cpp", "rev2", {k2}).empty(), "insert (12, a.cpp) without collision");
    const auto stale_s1 = tracker.update_file(1, "2a.cpp", "rev3", {});
    check(stale_s1.size() == 1 && stale_s1[0].tag64 == 0x1111ULL,
          "(1, 2a.cpp) rev change invalidates only k1 (scope 1 != scope 12)");
    const auto stale_s12 = tracker.update_file(12, "a.cpp", "rev4", {});
    check(stale_s12.size() == 1 && stale_s12[0].tag64 == 0x2222ULL,
          "(12, a.cpp) rev change invalidates only k2 (scope 12 intact)");

    // Deduplication on unchanged rev
    check(tracker.update_file(5, "dup.cpp", "same", {k1, k1}).empty(), "insert dup rev same");
    check(tracker.update_file(5, "dup.cpp", "same", {k1}).empty(), "append dup rev same");
    const auto stale_dup = tracker.update_file(5, "dup.cpp", "next", {});
    check(stale_dup.size() == 1 && stale_dup[0].tag64 == 0x1111ULL,
          "ClmWorkspaceIngestTracker deduplicates repeated keys when !rev_changed");
}

// ---------------------------------------------------------------------------
// 7. Live GPU Silicon Telemetry Bridge JSON Parsing & Freshness
// ---------------------------------------------------------------------------
void test_gpu_telemetry_bridge_json() {
    std::printf("  [7/8] gpu_telemetry_bridge_json...\n");
    const int64_t now_ms = GpuTelemetryMonitor::epoch_now_ms();
    const std::string fresh_json = nlohmann::json{
        {"ts_ms", now_ms - 400},
        {"gpu_name", "AMD Radeon RX 7900 XTX"},
        {"gpu_util_pct", 88.5},
        {"mem_util_pct", 62.0},
        {"sclk_mhz", 2520},
        {"mclk_mhz", 1250},
        {"power_w", 342.0},
        {"temp_edge_c", 63.0},
        {"temp_hotspot_c", 81.0},
        {"temp_vram_c", 76.0},
        {"fan_rpm", 1910},
        {"fan_pct", 56.0}
    }.dump();

    GpuTelemetryMonitor::Snapshot snap;
    check(GpuTelemetryMonitor::parse_bridge_json(fresh_json, now_ms, snap, 5000),
          "fresh bridge JSON accepted");
    check(snap.available && snap.source == "adl_bridge" && snap.sclk_mhz == 2520 &&
              snap.power_w == 342.0 && snap.temp_hotspot_c == 81.0 && snap.fan_rpm == 1910,
          "all RX 7900 XTX telemetry fields parsed accurately");

    // Stale JSON (> 5000 ms) rejected cleanly!
    const std::string stale_json = nlohmann::json{
        {"ts_ms", now_ms - 6500},
        {"gpu_name", "AMD Radeon RX 7900 XTX"},
        {"power_w", 342.0}
    }.dump();
    check(!GpuTelemetryMonitor::parse_bridge_json(stale_json, now_ms, snap, 5000),
          "stale bridge JSON (>5000ms) rejected");

    // End-to-end file fallback to duty_est when file is stale
    const std::string dir = unique_tmp_dir("gputel");
    fs::create_directories(dir);
    const std::string jpath = (fs::path(dir) / "gpu_telemetry.json").string();
    {
        std::ofstream ofs(jpath);
        ofs << stale_json;
    }
    GpuTelemetryMonitor mon(jpath, dir, "");
    mon.set_busy(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    mon.sample_now();
    const auto st_snap = mon.snapshot();
    check(!st_snap.available && st_snap.source == "duty_est" && st_snap.power_w == 0.0 && st_snap.temp_edge_c == 0.0,
          "stale bridge file falls back cleanly to honest duty_est (0 fake watts/temps)");
    check(st_snap.duty_busy_pct > 0.0, "duty_est reports non-zero busy % while active");

    // Fresh file accepted & thread starts/stops cleanly
    {
        std::ofstream ofs(jpath);
        ofs << fresh_json;
    }
    mon.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto ok_snap = mon.snapshot();
    check(ok_snap.available && ok_snap.source == "adl_bridge", "monitor reads fresh bridge JSON on background thread");
    mon.stop();
    mon.set_busy(false);

    // pp_dpm parser (incl. overflow guard)
    check(GpuTelemetryMonitor::parse_pp_dpm_active_mhz("0: 500Mhz \n1: 1200Mhz \n2: 2485Mhz *\n") == 2485,
          "parse_pp_dpm_active_mhz extracts active '*' clock");
    check(GpuTelemetryMonitor::parse_pp_dpm_active_mhz("2: 99999999999999999999Mhz *\n") > 0,
          "parse_pp_dpm_active_mhz guards against signed int overflow");

    // 1e30 regression: safely rejected/clamped without std::llround UB!
    const std::string bad_ts_json = R"({"ts_ms": 1e30, "gpu_name": "RX"})";
    check(!GpuTelemetryMonitor::parse_bridge_json(bad_ts_json, now_ms, snap, 5000),
          "parse_bridge_json rejects ts_ms=1e30 cleanly without UB");
    const std::string bad_fields_json = nlohmann::json{
        {"ts_ms", now_ms},
        {"gpu_name", "AMD Radeon RX 7900 XTX"},
        {"sclk_mhz", 1e30},
        {"mclk_mhz", 1e30},
        {"fan_rpm", 1e30}
    }.dump();
    check(GpuTelemetryMonitor::parse_bridge_json(bad_fields_json, now_ms, snap, 5000) &&
              snap.sclk_mhz == 0 && snap.mclk_mhz == 0 && snap.fan_rpm == 0,
          "parse_bridge_json safely ignores 1e30 numeric fields without UB");

    fs::remove_all(dir);
}

// ---------------------------------------------------------------------------
// 8. Web UI Sprint C Hooks Check
// ---------------------------------------------------------------------------
void test_web_ui_sprint_c_assertions() {
    std::printf("  [8/8] web_ui_sprint_c_assertions...\n");
    const std::string_view html = hf::web_ui_html();
    check(html.find("btn-abort-1") != std::string_view::npos &&
          html.find("btn-closethink-1") != std::string_view::npos,
          "Tab 1 ABORT / FORCE </THINK> buttons present");
    check(html.find("btn-abort-2") != std::string_view::npos &&
          html.find("btn-closethink-2") != std::string_view::npos,
          "Tab 2 ABORT / FORCE </THINK> buttons present");
    check(html.find("xray-banner-1") != std::string_view::npos &&
          html.find("xray-banner-2") != std::string_view::npos,
          "PREFIX_BUST X-Ray banners present");
    check(html.find("gpu-led-1") != std::string_view::npos &&
          html.find("gpu-tile-1") != std::string_view::npos &&
          html.find("gpu-src-1") != std::string_view::npos &&
          html.find("gpu-main-1") != std::string_view::npos &&
          html.find("gpu-sub-1") != std::string_view::npos &&
          html.find("GPU SILICON LIVE") != std::string_view::npos &&
          html.find("repeat(5, minmax(0, 1fr))") != std::string_view::npos &&
          html.find("No HW sensor (auto-started via start_megaslot.ps1)") != std::string_view::npos,
          "Tab 1 prominent 5-column GPU SILICON LIVE tile present");
    check(html.find("Organic 3D: TRELLIS.2-4B ext. HIP swap.") == std::string_view::npos &&
          html.find("shelf-note") == std::string_view::npos,
          "CONSOLE shelf HOT-POOL / TRELLIS.2-4B clutter box removed");
    check(html.find("SPEC &amp; CACHE LIVE") != std::string_view::npos &&
          html.find("tele-spec-sub") != std::string_view::npos &&
          html.find("tele-spd") == std::string_view::npos,
          "CONSOLE middle tile shows spec metrics, not tok/s");
    check(html.find("id=\"speed-num\"") != std::string_view::npos &&
          html.find("'DECODING'") != std::string_view::npos &&
          html.find("turnBadgeText(turn, compact)") != std::string_view::npos,
          "TURBO BAY keeps tok/s; compact CRT badge shows DECODING token count");
    check(html.find("TODAY'S SAVINGS") != std::string_view::npos,
          "Daily Savings Ledger strip present");
    check(html.find("/api/ui-snapshot") != std::string_view::npos &&
          html.find("/api/live-session/stream") != std::string_view::npos,
          "Unified snapshot + SSE transport wired");
    check(html.find("/api/config/spill-preview") != std::string_view::npos &&
          html.find("cfg-lc-ro-btn") != std::string_view::npos &&
          html.find("cfg-pinned-lora") != std::string_view::npos &&
          html.find("cfg-turbo-sel") != std::string_view::npos,
          "Live POST /api/config + SSD preview + pinned LoRA + one-way lock wired");
    check(html.find("color-scheme: dark") != std::string_view::npos &&
          html.find("-webkit-inner-spin-button") != std::string_view::npos &&
          html.find("-webkit-outer-spin-button") != std::string_view::npos &&
          html.find("appearance: textfield") != std::string_view::npos &&
          html.find("chat-pill") != std::string_view::npos,
          "Dark SNES CRT controls hide native number spinners globally");
    check(html.find("expandedBlockKeys") != std::string_view::npos &&
          html.find("blk-tail") != std::string_view::npos &&
          html.find("blk-expanded") != std::string_view::npos &&
          html.find("max-height: 4.5em") != std::string_view::npos &&
          html.find("[+ EXPAND]") != std::string_view::npos &&
          html.find("[- 3L]") != std::string_view::npos,
          "3-line live-tail wrapper and persistent expand toggle present");
    check(html.find("ms_autoscroll") != std::string_view::npos &&
          html.find("btn-autoscroll-1") != std::string_view::npos &&
          html.find("btn-autoscroll-2") != std::string_view::npos &&
          html.find("AUTO: ON") != std::string_view::npos &&
          html.find("AUTO: OFF") != std::string_view::npos &&
          html.find("PAUSED") != std::string_view::npos,
          "Global CRT auto-scroll toggle and pause state present in Tab 1 & Tab 2");
    check(html.find("${d.cls}") == std::string_view::npos &&
          html.find("d.cls === 'b-on' ? 'b-on' : 'on'") != std::string_view::npos,
          "CANARY_DOMAINS uses allowlisted d.cls === 'b-on' (no raw ${d.cls} XSS sink)");
    check(html.find("if (ctrl.signal.aborted) return;") != std::string_view::npos,
          "connectSseStream guards .catch() against aborted streams");
    check(html.find("copyText(") == std::string_view::npos ||
          html.find("function copyText(") != std::string_view::npos,
          "copyText( call sites have a matching function copyText( definition");
}

// ---------------------------------------------------------------------------
// 9. P0 Cached VRAM Audit, Priority Headers & NEFON_GUEST_PREEMPT Registry
// ---------------------------------------------------------------------------
void test_cached_vram_priority_and_registry() {
    std::printf("  [9/10] cached_vram_priority_and_registry...\n");
    // Lock-free VRAM math (including underflow guard when free > total).
    const size_t gib = 1024ULL * 1024ULL * 1024ULL;
    const auto v1 = decode_cached_vram(3ULL * gib, 24ULL * gib);
    check(v1.total_bytes == 24ULL * gib && v1.free_bytes == 3ULL * gib && v1.used_bytes == 21ULL * gib,
          "decode_cached_vram computes used/free/total accurately");
    const auto v0 = decode_cached_vram(0, 0);
    check(v0.total_bytes == 0 && v0.free_bytes == 0 && v0.used_bytes == 0,
          "decode_cached_vram handles zero uninitialized cache");
    const auto v_ovf = decode_cached_vram(30ULL * gib, 24ULL * gib);
    check(v_ovf.used_bytes == 0 && v_ovf.free_bytes == 24ULL * gib,
          "decode_cached_vram prevents unsigned underflow when free > total");

    // Audit nemochonk_http_server.cpp directly: cudaMemGetInfo ONLY in refresh_vram_snapshot(),
    // ZERO cudaMemGetInfo/cudaSetDevice in any read-only HTTP/SSE snapshot builder.
    const fs::path src_path =
        fs::path(__FILE__).parent_path().parent_path() / "csrc" / "nemochonk" / "nemochonk_http_server.cpp";
    std::ifstream ifs(src_path);
    check(ifs.is_open(), "open nemochonk_http_server.cpp for P0 CUDA audit");
    if (ifs.is_open()) {
        const std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto count_occ = [&](const std::string& hay, const std::string& needle) -> size_t {
            size_t cnt = 0, pos = 0;
            while ((pos = hay.find(needle, pos)) != std::string::npos) {
                ++cnt;
                pos += needle.size();
            }
            return cnt;
        };
        auto extract_range = [&](const char* start_marker, const char* end_marker) -> std::string {
            const size_t s = src.find(start_marker);
            if (s == std::string::npos) return {};
            const size_t e = src.find(end_marker, s);
            return (e == std::string::npos) ? src.substr(s) : src.substr(s, e - s);
        };

        const std::string refresh_fn = extract_range(
            "void NemoChonkHttpServer::refresh_vram_snapshot()",
            "void NemoChonkHttpServer::stop()");
        check(count_occ(src, "cudaMemGetInfo") == 1 && count_occ(refresh_fn, "cudaMemGetInfo") == 1,
              "cudaMemGetInfo appears ONLY once in nemochonk_http_server.cpp inside refresh_vram_snapshot()");

        const std::string lc_fn = extract_range(
            "auto make_living_core_snap =", "svr.Get(\"/v1/living-core/status\"");
        const std::string health_fn = extract_range(
            "auto build_health_json =", "auto build_clm_stats_json =");
        const std::string stats_fn = extract_range(
            "auto build_stats_json =", "auto build_ui_snapshot_json =");
        const std::string snap_fn = extract_range(
            "auto build_ui_snapshot_json =", "// Upgrade 2:");
        const std::string metrics_fn = extract_range(
            "svr.Get(\"/metrics\",", "svr.Get(\"/v1/models\",");
        const std::string sse_fn = extract_range(
            "svr.Get(\"/api/live-session/stream\",", "// Upgrade 4:");

        check(!lc_fn.empty() && !health_fn.empty() && !stats_fn.empty() &&
                  !snap_fn.empty() && !metrics_fn.empty() && !sse_fn.empty(),
              "located all HTTP/SSE snapshot handlers for audit");
        check(count_occ(lc_fn, "cudaSetDevice") == 0 && count_occ(lc_fn, "cudaMemGetInfo") == 0 &&
                  lc_fn.find("cached_vram_snapshot()") != std::string::npos,
              "make_living_core_snap uses cached VRAM with zero CUDA calls");
        check(count_occ(health_fn, "cudaSetDevice") == 0 && count_occ(health_fn, "cudaMemGetInfo") == 0 &&
                  health_fn.find("cached_vram_snapshot()") != std::string::npos,
              "build_health_json uses cached VRAM with zero CUDA calls");
        check(count_occ(stats_fn, "cudaSetDevice") == 0 && count_occ(stats_fn, "cudaMemGetInfo") == 0 &&
                  stats_fn.find("cached_vram_snapshot()") != std::string::npos &&
                  stats_fn.find("get_cached_moe_stats(engine_)") != std::string::npos &&
                  count_occ(stats_fn, "get_moe_stats(") == 0 &&
                  count_occ(stats_fn, "engine_.moe_stats(") == 0 &&
                  count_occ(stats_fn, "eng.moe_stats(") == 0,
              "build_stats_json uses cached VRAM + cached MoE stats with zero CUDA calls");
        check(count_occ(snap_fn, "cudaSetDevice") == 0 && count_occ(snap_fn, "cudaMemGetInfo") == 0 &&
                  snap_fn.find("build_health_json()") != std::string::npos &&
                  snap_fn.find("build_stats_json()") != std::string::npos,
              "build_ui_snapshot_json delegates to cached VRAM builders with zero CUDA calls");
        check(count_occ(metrics_fn, "cudaSetDevice") == 0 && count_occ(metrics_fn, "cudaMemGetInfo") == 0 &&
                  metrics_fn.find("cached_vram_snapshot()") != std::string::npos &&
                  metrics_fn.find("engine_.cached_moe_stats()") != std::string::npos &&
                  count_occ(metrics_fn, "engine_.moe_stats()") == 0,
              "/metrics uses cached VRAM + cached MoE stats with zero CUDA calls");
        check(count_occ(sse_fn, "cudaSetDevice") == 0 && count_occ(sse_fn, "cudaMemGetInfo") == 0 &&
                  sse_fn.find("SseFrameCoalescer") != std::string::npos,
              "SSE stream uses 10 Hz SseFrameCoalescer with zero CUDA calls");
        check(count_occ(refresh_fn, "refresh_moe_stats_snapshot()") == 1,
              "refresh_vram_snapshot refreshes MoE stats snapshot at idle/turn-end boundary");
        const std::string warm_fn = extract_range(
            "svr.Post(\"/api/warm\",",
            "svr.Post(\"/v1/chat/completions\",");
        check(!warm_fn.empty() &&
                  warm_fn.find("resolve_per_request_effort_mode(") != std::string::npos &&
                  warm_fn.find("resolve_effort_for_request(") != std::string::npos &&
                  warm_fn.find("\"X-MegaSlot-Effort\"") != std::string::npos,
              "POST /api/warm wires EffortLog + X-MegaSlot-Effort-Switch + X-MegaSlot-Effort header");
        check(count_occ(src, "get_header_value(\"X-MegaSlot-Priority\")") == 3 &&
                  count_occ(src, "get_header_value(\"X-Nefon-Priority\")") == 3,
              "all 3 priority routes accept both X-MegaSlot-Priority and X-Nefon-Priority");
    }

    // Also audit NemoChonkMoePool::cached_stats() has zero CUDA memcpy calls.
    const fs::path pool_path =
        fs::path(__FILE__).parent_path().parent_path() / "csrc" / "nemochonk" / "nemochonk_moe_pool.cu";
    std::ifstream pool_ifs(pool_path);
    check(pool_ifs.is_open(), "open nemochonk_moe_pool.cu for cached_stats audit");
    if (pool_ifs.is_open()) {
        const std::string psrc((std::istreambuf_iterator<char>(pool_ifs)), std::istreambuf_iterator<char>());
        const size_t ps = psrc.find("MoeCacheStats NemoChonkMoePool::cached_stats()");
        const size_t pe = (ps == std::string::npos) ? std::string::npos : psrc.find("void NemoChonkMoePool::reset_counters()", ps);
        check(ps != std::string::npos && pe != std::string::npos, "located NemoChonkMoePool::cached_stats()");
        if (ps != std::string::npos && pe != std::string::npos) {
            const size_t body_start = psrc.find('{', ps);
            const std::string fn = (body_start != std::string::npos && body_start < pe)
                ? psrc.substr(body_start, pe - body_start)
                : std::string{};
            check(!fn.empty() && fn.find("cudaMemcpy") == std::string::npos &&
                      fn.find("hipMemcpy") == std::string::npos &&
                      fn.find("stats()") == std::string::npos,
                  "NemoChonkMoePool::cached_stats() performs zero GPU copies");
        }
    }

    // Dual priority header parsing (case-insensitive values + precedence + JSON body fallback).
    check(parse_request_priority_headers("high", "", nlohmann::json::object()) == RequestPriority::High,
          "X-MegaSlot-Priority: high -> High");
    check(parse_request_priority_headers("HiGh", "", nlohmann::json::object()) == RequestPriority::High,
          "X-MegaSlot-Priority: HiGh -> High");
    check(parse_request_priority_headers("", "high", nlohmann::json::object()) == RequestPriority::High,
          "X-Nefon-Priority: high -> High");
    check(parse_request_priority_headers("", "HIGH", nlohmann::json::object()) == RequestPriority::High,
          "X-Nefon-Priority: HIGH -> High");
    check(parse_request_priority_headers("background", "high", nlohmann::json{{"priority", "high"}}) ==
              RequestPriority::Background,
          "X-MegaSlot-Priority takes precedence over X-Nefon-Priority and JSON body");
    check(parse_request_priority_headers("bogus", "high", nlohmann::json::object()) == RequestPriority::High,
          "invalid X-MegaSlot-Priority falls back to valid X-Nefon-Priority");
    check(parse_request_priority_headers("", "", nlohmann::json{{"priority", "HIGH"}}) == RequestPriority::High,
          "JSON body priority fallback works case-insensitively");
    check(parse_request_priority_headers("", "", nlohmann::json::object(), RequestPriority::Background) ==
              RequestPriority::Background,
          "missing priority headers/body preserve default priority");

    // Settings registry knows both MEGASLOT_GUEST_PREEMPT and NEFON_GUEST_PREEMPT with zero warnings.
    const auto rep_ms = hf::settings::validate({"MEGASLOT_GUEST_PREEMPT=1"});
    check(rep_ms.errors.empty() && rep_ms.unknown.empty() && rep_ms.is_active("NEFON_GUEST_PREEMPT"),
          "MEGASLOT_GUEST_PREEMPT=1 registered with zero unknown warnings");
    const auto rep_nf = hf::settings::validate({"NEFON_GUEST_PREEMPT=1"});
    check(rep_nf.errors.empty() && rep_nf.unknown.empty() && rep_nf.is_active("NEFON_GUEST_PREEMPT"),
          "NEFON_GUEST_PREEMPT=1 registered with zero unknown warnings");
    const auto rep_off = hf::settings::validate({"MEGASLOT_GUEST_PREEMPT=0"});
    check(rep_off.errors.empty() && rep_off.unknown.empty() && !rep_off.is_active("NEFON_GUEST_PREEMPT"),
          "MEGASLOT_GUEST_PREEMPT=0 validated cleanly as inactive");
}

// ---------------------------------------------------------------------------
// 10. SSE 10 Hz Frame Coalescing Under Rapid notify_update() Bursts
// ---------------------------------------------------------------------------
void test_sse_10hz_coalescing() {
    std::printf("  [10/10] sse_10hz_coalescing...\n");
    using C = SseFrameCoalescer::Clock;
    const auto t0 = C::now();
    SseFrameCoalescer coal(std::chrono::milliseconds(100));
    const SseStateKey decode_st{true, 7, 2};
    const SseStateKey idle_st{false, 0, 0};

    check(coal.should_emit(t0, decode_st, false), "first SSE frame emitted immediately");
    coal.mark_emitted(t0, decode_st);
    check(!coal.should_emit(t0 + std::chrono::milliseconds(10), decode_st, true),
          "burst update at +10ms coalesced");
    check(coal.pending_dirty(), "pending_dirty set during coalescing window");
    check(coal.next_wait(t0 + std::chrono::milliseconds(30)).count() == 70,
          "next_wait targets exact remaining cooldown");
    check(!coal.should_emit(t0 + std::chrono::milliseconds(99), decode_st, true),
          "burst update at +99ms still coalesced");
    check(coal.should_emit(t0 + std::chrono::milliseconds(100), decode_st, false),
          "trailing coalesced frame emitted at +100ms");
    coal.mark_emitted(t0 + std::chrono::milliseconds(100), decode_st);
    check(!coal.pending_dirty(), "pending_dirty cleared after emit");
    check(coal.should_emit(t0 + std::chrono::milliseconds(115), idle_st, true),
          "turn completion phase change emits immediately inside 100ms cooldown");
    coal.mark_emitted(t0 + std::chrono::milliseconds(115), idle_st);
    check(coal.should_emit(t0 + std::chrono::milliseconds(220), idle_st, true),
          "idle wakeup after >=100ms emits immediately");

    // End-to-end localhost SSE burst test.
    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(8); };
    LiveSessionMonitor mon;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> busy_flag{true};
    std::atomic<uint64_t> turn_seq{7};
    std::atomic<int> phase_flag{2};
    std::atomic<int> emitted_frames{0};
    std::mutex ts_mtx;
    std::vector<C::time_point> emit_times;

    svr.Get("/api/live-session/stream", [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider("text/event-stream",
            [&](size_t, httplib::DataSink& sink) -> bool {
                uint64_t last_ver = mon.version();
                SseFrameCoalescer c(std::chrono::milliseconds(100));
                auto cur_st = [&]() {
                    return SseStateKey{busy_flag.load(), turn_seq.load(), phase_flag.load()};
                };
                auto send_frame = [&]() -> bool {
                    const auto st = cur_st();
                    const uint64_t ver_before = mon.version();
                    const std::string f = "event: snapshot\ndata: {\"phase\":" + std::to_string(st.phase) + "}\n\n";
                    last_ver = ver_before;
                    c.mark_emitted(C::now(), st);
                    return sink.write(f.data(), f.size());
                };
                try {
                    if (!send_frame()) { sink.done(); return false; }
                    while (!stop_flag.load(std::memory_order_relaxed) && sink.is_writable()) {
                        const auto w = c.next_wait(C::now(), std::chrono::milliseconds(250));
                        const bool changed = mon.wait_for_update(last_ver, w, stop_flag);
                        if (stop_flag.load(std::memory_order_relaxed) || !sink.is_writable()) break;
                        const uint64_t cur_ver = mon.version();
                        const bool has_new = changed && (cur_ver != last_ver);
                        if (c.should_emit(C::now(), cur_st(), has_new)) {
                            if (!send_frame()) break;
                        } else if (has_new) {
                            last_ver = cur_ver;
                        }
                    }
                } catch (...) {}
                sink.done();
                return false;
            });
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for SSE 10Hz coalescing test");
    std::thread srv_th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    std::atomic<bool> cli_stop{false};
    std::thread cli_th([&] {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(10);
        std::string buf;
        (void)c.Get("/api/live-session/stream",
            [&](const httplib::Response&) { return !cli_stop.load(); },
            [&](const char* data, size_t len) {
                buf.append(data, len);
                size_t p = 0;
                while ((p = buf.find("\n\n")) != std::string::npos) {
                    const std::string blk = buf.substr(0, p);
                    buf.erase(0, p + 2);
                    if (blk.find("event: snapshot") != std::string::npos) {
                        std::lock_guard<std::mutex> lk(ts_mtx);
                        emit_times.push_back(C::now());
                        emitted_frames.fetch_add(1);
                    }
                }
                return !cli_stop.load();
            });
    });

    for (int i = 0; i < 50 && emitted_frames.load() < 1; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(emitted_frames.load() == 1, "initial SSE snapshot received");

    // Fire 35 rapid notify_update() bursts across ~280 ms.
    const int before_burst = emitted_frames.load();
    for (int i = 0; i < 35; ++i) {
        mon.notify_update();
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(140)); // allow trailing frame
    const int burst_frames = emitted_frames.load() - before_burst;
    check(burst_frames >= 2 && burst_frames <= 6,
          "35 rapid notify_update() bursts coalesced to 10 Hz (2..6 frames)");

    // Phase change / turn completion right after a fresh frame must flush immediately!
    mon.notify_update();
    const int before_done = emitted_frames.load();
    for (int i = 0; i < 20 && emitted_frames.load() == before_done; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto t_phase = C::now();
    busy_flag.store(false);
    turn_seq.store(0);
    phase_flag.store(0);
    mon.notify_update();
    const int target_frames = emitted_frames.load() + 1;
    for (int i = 0; i < 30 && emitted_frames.load() < target_frames; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const double flush_ms = std::chrono::duration<double, std::milli>(C::now() - t_phase).count();
    check(emitted_frames.load() >= target_frames && flush_ms < 60.0,
          "turn completion phase change flushes SSE immediately (<60ms)");
    std::printf("     (burst_frames=%d/35, completion_flush=%.1f ms)\n", burst_frames, flush_ms);

    cli_stop.store(true);
    stop_flag.store(true);
    mon.notify_stop();
    svr.stop();
    srv_th.join();
    cli_th.join();
}

static void test_opus_signoff_regressions() {
    std::printf("[11/11] test_opus_signoff_regressions\n");
    // P1-2: MTP without .clm boots at turbo == 2 when ngram_draft is true (default),
    // keeping n-gram / suffix drafting enabled; --no-ngram-draft without .clm boots at 1.
    check(resolve_initial_turbo_tier(/*ngram_draft=*/true, /*clm_spec=*/false, /*has_clm=*/false) == 2,
          "MTP without .clm + default ngram_draft boots at turbo=2");
    check(resolve_initial_turbo_tier(/*ngram_draft=*/true, /*clm_spec=*/false, /*has_clm=*/true) == 2,
          "--no-clm-spec with default ngram_draft still boots at turbo=2");
    check(resolve_initial_turbo_tier(/*ngram_draft=*/false, /*clm_spec=*/true, /*has_clm=*/true) == 2,
          "CLM enabled without ngram_draft boots at turbo=2");
    check(resolve_initial_turbo_tier(/*ngram_draft=*/false, /*clm_spec=*/false, /*has_clm=*/false) == 1,
          "both ngram_draft and CLM off boots at turbo=1 (keeps MTP/GAAD active)");

    // P1-1: Live default_effort reaches rendered prompt text via ChatEncodeOptions.
    TekkenTokenizer dummy_tok;
    Mistral5ChatEncoder enc(dummy_tok);
    const nlohmann::json msgs = nlohmann::json::array({
        {{"role", "user"}, {"content", "Hello"}}
    });
    auto render_flat = [&](const hf::nemochonk::ChatEncodeOptions& copts) {
        std::string flat;
        for (const auto& seg : enc.encode_segments(msgs, nlohmann::json::array(), copts)) {
            flat += seg.text;
        }
        return flat;
    };
    {
        hf::nemochonk::ChatEncodeOptions copts;
        apply_live_default_effort(copts, "none");
        check(copts.reasoning_effort == "none", "apply_live_default_effort populates empty reasoning_effort");
        const std::string rendered = render_flat(copts);
        check(rendered.find("\"reasoning_effort\": \"none\"") != std::string::npos ||
              rendered.find("\"reasoning_effort\":\"none\"") != std::string::npos,
              "rendered prompt embeds live default_effort=none (not tokenizer default high)");
    }
    {
        hf::nemochonk::ChatEncodeOptions copts;
        apply_live_default_effort(copts, "max");
        const std::string rendered = render_flat(copts);
        check(rendered.find("\"reasoning_effort\": \"max\"") != std::string::npos ||
              rendered.find("\"reasoning_effort\":\"max\"") != std::string::npos,
              "rendered prompt embeds live default_effort=max");
    }
    {
        hf::nemochonk::ChatEncodeOptions copts;
        copts.reasoning_effort = "low";
        apply_live_default_effort(copts, "none");
        check(copts.reasoning_effort == "low",
              "apply_live_default_effort preserves explicit per-request reasoning_effort");
    }

    // P2-1: CLM ingest queue capacity covers max files per request (256 >= 256).
    check(kMaxClmIngestQueue >= kClmIngestMaxFiles,
          "kMaxClmIngestQueue >= kClmIngestMaxFiles so 65..256 file ingests do not always 429");
}

static void test_persistent_loop_and_close_think_guards() {
    std::printf("[12/12] test_persistent_loop_and_close_think_guards\n");
    struct FakeEngine {
        int pos = 100;
        int current_seq_len() const noexcept { return pos; }
    };
    auto feed_segment = [](PersistentVerifyController& ctrl, int64_t base_tok, int count,
                           const std::string& prefix, bool trim_wrap = false) {
        if (trim_wrap) ctrl.observe_think_token(base_tok, "\n  ", 34);
        for (int i = 0; i < count; ++i) {
            ctrl.observe_think_token(base_tok + i, prefix + std::to_string(i) + " ", 34);
        }
        if (trim_wrap) ctrl.observe_think_token(base_tok + count, "  \n", 34);
    };
    auto run_inject = [](PersistentVerifyController& ctrl, FakeEngine& eng) -> bool {
        int64_t next_tok = 35;
        return ctrl.inject_cue(
            eng, next_tok, 65536,
            [&](int64_t, int, bool is_last) -> int64_t {
                eng.pos += 1;
                return is_last ? 777 : 0;
            },
            [&](int64_t tok) -> bool {
                ctrl.observe_think_token(tok, "Wait - before finalizing...", 34);
                return true;
            });
    };

    const auto t0 = Clock::now();

    // 1. Long-period (~600-token, >2400-char) byte-identical inter-nudge loop caught on repeat #2.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.anti_loop_enabled = true;
        ctrl.max_checks = 32;
        ctrl.min_headroom = 128;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201, 202, 203};
        ctrl.start_clock(t0);
        FakeEngine eng;

        feed_segment(ctrl, 1000, 600, "seg");
        check(ctrl.should_intercept(true, 35, 8192, t0),
              "PersistLoop: first 600-token segment allows initial nudge");
        check(run_inject(ctrl, eng) && ctrl.passes_used == 1,
              "PersistLoop: initial nudge injected cleanly");

        // Repeat exact same 600-token paragraph (with extra outer whitespace).
        feed_segment(ctrl, 1000, 600, "seg", /*trim_wrap=*/true);
        // Confirm ThinkLoopDetector (kWindowCap=1024) alone cannot catch a 2x 600-token loop.
        check(!ctrl.loop_detector.is_looping(),
              "PersistLoop: ThinkLoopDetector alone misses 2x 600-token period");
        check(!ctrl.should_intercept(true, 35, 8192, t0),
              "PersistLoop: inter-nudge digest catches ~600-token loop on repeat #2");
        check(ctrl.disabled_for_turn && !ctrl.active() &&
                  ctrl.stop_reason == "inter_nudge_repeat" &&
                  ctrl.consecutive_short_or_repeat_nudges == 1,
              "PersistLoop: sets disabled_for_turn=true and stop_reason=inter_nudge_repeat");
        check(run_inject(ctrl, eng) && ctrl.passes_used == 1,
              "PersistLoop: inject_cue becomes a no-op once disabled_for_turn=true");
        check(!ctrl.should_intercept(true, 35, 8192, t0),
              "PersistLoop: verifier stays disabled for remainder of turn");
    }

    // 2. 4-segment cycle (A, B, C, D, A) caught by the 4-slot digest ring.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.max_checks = 6;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201};
        ctrl.start_clock(t0);
        FakeEngine eng;

        for (int r = 0; r < 4; ++r) {
            feed_segment(ctrl, 2000 + r * 100, 32, "cyc" + std::to_string(r) + "_");
            check(ctrl.should_intercept(true, 35, 4096, t0),
                  "PersistCycle: distinct segment allowed before repeat");
            check(run_inject(ctrl, eng), "PersistCycle: inject ok");
        }
        check(ctrl.passes_used == 4, "PersistCycle: 4 distinct nudges used");
        feed_segment(ctrl, 2000, 32, "cyc0_");
        check(!ctrl.should_intercept(true, 35, 4096, t0) &&
                  ctrl.disabled_for_turn && ctrl.stop_reason == "inter_nudge_repeat",
              "PersistCycle: period-4 repeat of A caught by last-4 hash ring");
    }

    // 3. Token-ID-only (empty piece) inter-nudge loop caught on repeat #2.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.max_checks = 6;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201};
        ctrl.start_clock(t0);
        FakeEngine eng;

        for (int i = 0; i < 600; ++i) ctrl.observe_think_token(5000 + i, "", 34);
        check(ctrl.should_intercept(true, 35, 4096, t0) && run_inject(ctrl, eng),
              "PersistTokOnly: first 600-token empty-piece segment nudged");
        for (int i = 0; i < 600; ++i) ctrl.observe_think_token(5000 + i, "", 34);
        check(!ctrl.should_intercept(true, 35, 4096, t0) &&
                  ctrl.disabled_for_turn && ctrl.stop_reason == "inter_nudge_repeat",
              "PersistTokOnly: repeated 600-token empty-piece segment caught");
    }

    // 4. Near-empty (<16 tokens) segment after nudge disables verifier immediately; [VERIFIED] still reports goal_met.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.max_checks = 6;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201};
        ctrl.start_clock(t0);
        FakeEngine eng;

        feed_segment(ctrl, 3000, 32, "init_");
        check(ctrl.should_intercept(true, 35, 4096, t0) && run_inject(ctrl, eng),
              "PersistShort: first nudge ok");
        for (int i = 0; i < 5; ++i) ctrl.observe_think_token(900 + i, "ok ", 34);
        check(!ctrl.should_intercept(true, 35, 4096, t0) &&
                  ctrl.disabled_for_turn && ctrl.stop_reason == "inter_nudge_short",
              "PersistShort: near-empty (<16 tok) post-nudge segment releases [/THINK] and disables");

        PersistentVerifyController ctrl_empty;
        ctrl_empty.continuous = true;
        ctrl_empty.max_checks = 6;
        ctrl_empty.min_headroom = 64;
        ctrl_empty.think_close_id = 35;
        ctrl_empty.cue_ids = {201};
        ctrl_empty.start_clock(t0);
        feed_segment(ctrl_empty, 3100, 32, "init2_");
        check(ctrl_empty.should_intercept(true, 35, 4096, t0) && run_inject(ctrl_empty, eng),
              "PersistEmpty: first nudge ok");
        check(!ctrl_empty.should_intercept(true, 35, 4096, t0) &&
                  ctrl_empty.disabled_for_turn && ctrl_empty.stop_reason == "inter_nudge_short",
              "PersistEmpty: 0-token post-nudge segment releases [/THINK] and disables");

        PersistentVerifyController ctrl_goal;
        ctrl_goal.continuous = true;
        ctrl_goal.max_checks = 6;
        ctrl_goal.min_headroom = 64;
        ctrl_goal.think_close_id = 35;
        ctrl_goal.cue_ids = {201};
        ctrl_goal.start_clock(t0);
        feed_segment(ctrl_goal, 3200, 32, "init3_");
        check(ctrl_goal.should_intercept(true, 35, 4096, t0) && run_inject(ctrl_goal, eng),
              "PersistGoalShort: first nudge ok");
        ctrl_goal.observe_think_token(777, "[VERIFIED]\n", 34);
        check(!ctrl_goal.should_intercept(true, 35, 4096, t0) && ctrl_goal.stop_reason == "goal_met",
              "PersistGoalShort: short [VERIFIED] still exits with goal_met");
    }

    // 5. Hard safety cap: default max_continuous_nudges=6 (no tools), 3 (has_active_tools=true,
    // clamped [0, 8] and configurable via persistent_tool_nudges), env override.
    {
        check(PersistentVerifyController::kDefaultMaxToolNudges == 3,
              "PersistCapTools: kDefaultMaxToolNudges == 3");
        check(PersistentVerifyController::kMaxToolNudgesCap == 32,
              "PersistCapTools: kMaxToolNudgesCap == 32");

        // JSON parsing, clamping, and strict validation for persistent_tool_nudges
        int ptn_val = -1;
        std::string ptn_err;
        check(parse_persistent_tool_nudges_from_json(nlohmann::json::object(), ptn_val, ptn_err) &&
                  ptn_val == 3 && ptn_err.empty(),
              "PersistToolNudgesJson: omitted defaults to 3");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", nullptr}}, ptn_val, ptn_err) &&
                  ptn_val == 3 && ptn_err.empty(),
              "PersistToolNudgesJson: null defaults to 3");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 0}}, ptn_val, ptn_err) &&
                  ptn_val == 0 && ptn_err.empty(),
              "PersistToolNudgesJson: explicit 0 disables tool-schema nudges");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 5}}, ptn_val, ptn_err) &&
                  ptn_val == 5 && ptn_err.empty(),
              "PersistToolNudgesJson: valid value 5 preserved");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 99}}, ptn_val, ptn_err) &&
                  ptn_val == 32 && ptn_err.empty(),
              "PersistToolNudgesJson: oversized value clamped to 32");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", -2}}, ptn_val, ptn_err) &&
                  ptn_val == 0 && ptn_err.empty(),
              "PersistToolNudgesJson: negative value clamped to 0");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", uint64_t{4294967296ULL}}}, ptn_val, ptn_err) &&
                  ptn_val == 32 && ptn_err.empty(),
              "PersistToolNudgesJson: huge unsigned value clamped to 32 without wrap");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 0.0}}, ptn_val, ptn_err) &&
                  ptn_val == 0 && ptn_err.empty(),
              "PersistToolNudgesJson: 0.0 accepted as valid opt-out 0");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 3.0}}, ptn_val, ptn_err) &&
                  ptn_val == 3 && ptn_err.empty(),
              "PersistToolNudgesJson: integral float 3.0 accepted as 3");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 99.0}}, ptn_val, ptn_err) &&
                  ptn_val == 32 && ptn_err.empty(),
              "PersistToolNudgesJson: integral float 99.0 clamped to 32");
        check(parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", -2.0}}, ptn_val, ptn_err) &&
                  ptn_val == 0 && ptn_err.empty(),
              "PersistToolNudgesJson: integral float -2.0 clamped to 0");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 1.5}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: fractional float 1.5 rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", "0"}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: string \"0\" rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", "bad"}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: string \"bad\" rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", true}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: bool true rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", nlohmann::json::array()}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: array rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", nlohmann::json::object()}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: object rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", std::numeric_limits<double>::quiet_NaN()}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: NaN float rejected with error");
        check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", std::numeric_limits<double>::infinity()}}, ptn_val, ptn_err) &&
                  !ptn_err.empty(),
              "PersistToolNudgesJson: Inf float rejected with error");

        // Cue selection: tool-aware when has_active_tools==true, existing cues when false, custom wins.
        const std::string tool_cue = select_persistent_verify_cue(true, true, "");
        const std::string tool_cue_fixed = select_persistent_verify_cue(true, false, "");
        const std::string no_tool_cont_cue = select_persistent_verify_cue(false, true, "");
        const std::string no_tool_fixed_cue = select_persistent_verify_cue(false, false, "");
        const std::string custom_cue = select_persistent_verify_cue(true, true, "custom cue");
        check(tool_cue == default_persistent_tool_verify_cue() &&
                  tool_cue_fixed == default_persistent_tool_verify_cue() &&
                  tool_cue.find("close your reasoning first") != std::string::npos &&
                  tool_cue.find("call the appropriate tool") != std::string::npos &&
                  tool_cue.find("[VERIFIED]") != std::string::npos,
              "PersistToolCue: has_active_tools uses tool-aware verification cue");
        check(no_tool_cont_cue == default_persistent_continuous_cue() &&
                  no_tool_fixed_cue == default_persistent_verify_cue(),
              "PersistToolCue: no-tool rounds keep existing non-tool verification cues");
        check(custom_cue == "custom cue",
              "PersistToolCue: explicit custom cue overrides default");

        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.has_active_tools = false;
        ctrl.max_checks = 32;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201};
        ctrl.start_clock(t0);
        FakeEngine eng;
        int nudges = 0;
        for (int r = 0; r < 62; ++r) {
            feed_segment(ctrl, 4000 + r * 40, 24, "nt_" + std::to_string(r) + "_");
            if (!ctrl.should_intercept(true, 35, 8192, t0)) break;
            check(run_inject(ctrl, eng), "PersistCapNoTools: inject ok");
            ++nudges;
        }
        check(nudges == 6 && ctrl.stop_reason == "max_checks",
              "PersistCapNoTools: continuous mode hard-capped at 6 nudges even when max_checks=32");

        // W4-PERSIST-2: active tool schema (Studio always attaches chat_recall/memory_recall/web_search)
        // fires up to 3 tool-aware verification nudges when NO tool XML is emitted, stops at cap or [VERIFIED].
        PersistentVerifyController ctrl_tools_default;
        ctrl_tools_default.continuous = true;
        ctrl_tools_default.anti_loop_enabled = true;
        ctrl_tools_default.has_active_tools = true;
        ctrl_tools_default.max_checks = 32;
        ctrl_tools_default.min_headroom = 64;
        ctrl_tools_default.think_close_id = 35;
        ctrl_tools_default.cue_ids = {201};
        ctrl_tools_default.start_clock(t0);
        check(ctrl_tools_default.effective_max_checks() == 3 && ctrl_tools_default.active(),
              "PersistToolAware: default active-tools round yields effective_max_checks==3 and active()==true");
        int tool_default_nudges = 0;
        for (int r = 0; r < 6; ++r) {
            feed_segment(ctrl_tools_default, 6500 + r * 40, 24, "ta_" + std::to_string(r) + "_");
            if (!ctrl_tools_default.should_intercept(true, 35, 8192, t0)) break;
            check(run_inject(ctrl_tools_default, eng), "PersistToolAware: inject ok");
            ++tool_default_nudges;
        }
        check(tool_default_nudges == 3 && ctrl_tools_default.stop_reason == "max_checks" &&
                  !ctrl_tools_default.active(),
              "PersistToolAware: fires 3 tool-aware nudges (not 0) and stops at cap with max_checks");

        // Stops immediately once [VERIFIED] is emitted after a tool-aware nudge.
        PersistentVerifyController ctrl_tools_verified;
        ctrl_tools_verified.continuous = true;
        ctrl_tools_verified.has_active_tools = true;
        ctrl_tools_verified.max_checks = 8;
        ctrl_tools_verified.min_headroom = 64;
        ctrl_tools_verified.think_close_id = 35;
        ctrl_tools_verified.cue_ids = {201};
        ctrl_tools_verified.start_clock(t0);
        feed_segment(ctrl_tools_verified, 6800, 24, "tv_init_");
        check(ctrl_tools_verified.should_intercept(true, 35, 8192, t0) &&
                  run_inject(ctrl_tools_verified, eng) &&
                  ctrl_tools_verified.passes_used == 1,
              "PersistToolVerified: first tool-aware nudge fires");
        feed_segment(ctrl_tools_verified, 6900, 24, "tv_chk_");
        ctrl_tools_verified.observe_think_token(6999, "All numbers verified [VERIFIED]\n", 34);
        check(!ctrl_tools_verified.should_intercept(true, 35, 8192, t0) &&
                  ctrl_tools_verified.stop_reason == "goal_met" &&
                  ctrl_tools_verified.passes_used == 1,
              "PersistToolVerified: [VERIFIED] stops tool-aware nudges early with goal_met");

        // Lower persistent_max_checks and oversized max_tool_nudges clamping respected.
        PersistentVerifyController ctrl_tools_lower;
        ctrl_tools_lower.continuous = true;
        ctrl_tools_lower.has_active_tools = true;
        ctrl_tools_lower.max_checks = 2;
        ctrl_tools_lower.max_tool_nudges = 5;
        check(ctrl_tools_lower.effective_max_checks() == 2,
              "PersistToolAware: explicit persistent_max_checks lower than max_tool_nudges wins");
        ctrl_tools_lower.max_checks = 32;
        ctrl_tools_lower.max_continuous_nudges = 12;
        ctrl_tools_lower.max_tool_nudges = 99;
        check(ctrl_tools_lower.effective_max_checks() == 12,
              "PersistToolAware: max_tool_nudges clamped to 32 (cap), min with max_continuous_nudges=12 wins");

        // Explicit persistent_tool_nudges=0 disables tool-schema nudges while keeping
        // timeout_s and anti_loop live.
        PersistentVerifyController ctrl_tools;
        ctrl_tools.continuous = true;
        ctrl_tools.anti_loop_enabled = true;
        ctrl_tools.has_active_tools = true;
        ctrl_tools.max_checks = 32;
        ctrl_tools.max_tool_nudges = 0;
        ctrl_tools.min_headroom = 64;
        ctrl_tools.think_close_id = 35;
        ctrl_tools.cue_ids = {201};
        ctrl_tools.timeout_s = 10.0;
        ctrl_tools.start_clock(t0);
        check(ctrl_tools.effective_max_checks() == 0 && !ctrl_tools.active(),
              "PersistCapTools: explicit max_tool_nudges==0 yields effective_max_checks==0 and active()==false");
        int tool_nudges = 0;
        for (int r = 0; r < 5; ++r) {
            feed_segment(ctrl_tools, 7000 + r * 40, 24, "tl_" + std::to_string(r) + "_");
            if (!ctrl_tools.should_intercept(true, 35, 8192, t0)) break;
            check(run_inject(ctrl_tools, eng), "PersistCapTools: inject ok");
            ++tool_nudges;
        }
        check(tool_nudges == 0 && ctrl_tools.stop_reason == "active_tools_round" &&
                  !ctrl_tools.disabled_for_turn,
              "PersistCapTools: explicit max_tool_nudges==0 emits 0 nudges with stop_reason=active_tools_round");
        check(ctrl_tools.should_force_close_mid_think(true, t0 + std::chrono::seconds(11)),
              "PersistCapTools: timeout_s still force-closes mid-think on active-tools round");

        PersistentVerifyController ctrl_tools_loop;
        ctrl_tools_loop.continuous = true;
        ctrl_tools_loop.anti_loop_enabled = true;
        ctrl_tools_loop.has_active_tools = true;
        ctrl_tools_loop.max_checks = 6;
        ctrl_tools_loop.max_tool_nudges = 0;
        ctrl_tools_loop.min_headroom = 64;
        ctrl_tools_loop.think_close_id = 35;
        ctrl_tools_loop.cue_ids = {201};
        ctrl_tools_loop.start_clock(t0);
        for (int rep = 0; rep < 3; ++rep) {
            for (int k = 0; k < ThinkLoopDetector::kDefaultNGram; ++k) {
                ctrl_tools_loop.observe_think_token(8000 + k, "lp ", 34);
            }
        }
        check(ctrl_tools_loop.should_force_close_mid_think(true, t0) &&
                  ctrl_tools_loop.stop_reason == "anti_loop" &&
                  ctrl_tools_loop.disabled_for_turn,
              "PersistCapTools: anti_loop still force-closes mid-think on active-tools round");

        // Fixed explicit passes honor user count on final-answer / tool_choice="none" rounds,
        // cap at max_tool_nudges (3) on active-tool rounds, and emit 0 when max_tool_nudges==0.
        PersistentVerifyController ctrl_fixed;
        ctrl_fixed.continuous = false;
        ctrl_fixed.has_active_tools = false;
        ctrl_fixed.passes_remaining = 8;
        ctrl_fixed.min_headroom = 64;
        ctrl_fixed.think_close_id = 35;
        ctrl_fixed.cue_ids = {201};
        int fixed_nudges = 0;
        for (int r = 0; r < 10; ++r) {
            feed_segment(ctrl_fixed, 10000 + r * 40, 24, "fx_" + std::to_string(r) + "_");
            if (!ctrl_fixed.should_intercept(true, 35, 8192, t0)) break;
            check(run_inject(ctrl_fixed, eng), "PersistFixed: inject ok");
            ++fixed_nudges;
        }
        check(fixed_nudges == 8 && ctrl_fixed.stop_reason == "fixed_passes",
              "PersistFixed: explicit persistent_verify_passes=8 respected on no-tools round");

        PersistentVerifyController ctrl_fixed_tools_cap;
        ctrl_fixed_tools_cap.continuous = false;
        ctrl_fixed_tools_cap.has_active_tools = true;
        ctrl_fixed_tools_cap.passes_remaining = 8;
        ctrl_fixed_tools_cap.min_headroom = 64;
        ctrl_fixed_tools_cap.think_close_id = 35;
        ctrl_fixed_tools_cap.cue_ids = {201};
        int fixed_tool_nudges = 0;
        for (int r = 0; r < 6; ++r) {
            feed_segment(ctrl_fixed_tools_cap, 10500 + r * 40, 24, "fxtc_" + std::to_string(r) + "_");
            if (!ctrl_fixed_tools_cap.should_intercept(true, 35, 8192, t0)) break;
            check(run_inject(ctrl_fixed_tools_cap, eng), "PersistFixedToolsCap: inject ok");
            ++fixed_tool_nudges;
        }
        check(fixed_tool_nudges == 3 && !ctrl_fixed_tools_cap.active() &&
                  ctrl_fixed_tools_cap.stop_reason == "max_checks",
              "PersistFixedToolsCap: active-tools fixed passes capped at default 3");

        PersistentVerifyController ctrl_fixed_tools;
        ctrl_fixed_tools.continuous = false;
        ctrl_fixed_tools.has_active_tools = true;
        ctrl_fixed_tools.max_tool_nudges = 0;
        ctrl_fixed_tools.passes_remaining = 8;
        ctrl_fixed_tools.min_headroom = 64;
        ctrl_fixed_tools.think_close_id = 35;
        ctrl_fixed_tools.cue_ids = {201};
        feed_segment(ctrl_fixed_tools, 11000, 24, "fxt_");
        check(ctrl_fixed_tools.effective_max_checks() == 0 && !ctrl_fixed_tools.active() &&
                  !ctrl_fixed_tools.should_intercept(true, 35, 8192, t0) &&
                  ctrl_fixed_tools.stop_reason == "active_tools_round",
              "PersistFixedTools: explicit max_tool_nudges==0 suppresses fixed passes too");

        // W3A-5 / W4-PERSIST-2 regression: raw tool-call XML / tool-intent markup inside
        // [THINK] immediately disarms the controller with stop_reason=tool_xml_in_think
        // on BOTH no-tool and active-tool rounds (0 nudges!).
        check(!PersistentVerifyController::has_raw_tool_markup_in_think_tail("Normal reasoning about APIs."),
              "PersistToolXml: clean think_tail does not trigger guard");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("</parameter>\n</invoke>"),
              "PersistToolXml: detects </parameter> and </invoke>");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("<invoke name=\"web_search\">"),
              "PersistToolXml: detects <invoke name=...");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("<invoke"),
              "PersistToolXml: detects bare <invoke tool intent");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("<function=web_search>"),
              "PersistToolXml: detects <function=");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("<tool_call"),
              "PersistToolXml: detects <tool_call intent");
        check(PersistentVerifyController::has_raw_tool_markup_in_think_tail("[TOOL_CALLS]web_search"),
              "PersistToolXml: detects [TOOL_CALLS]");

        for (bool with_tools : {false, true}) {
            for (const char* leaked : {
                     "I should call:\n</parameter>\n</invoke>",
                     "Trying <invoke name=\"web_search\">now",
                     "About to emit <invoke",
                     "Calling <function=memory_recall>",
                     "About to emit <tool_call",
                     "Drafting [TOOL_CALLS]web_search[ARGS]{}"}) {
                PersistentVerifyController ctrl_xml;
                ctrl_xml.continuous = true;
                ctrl_xml.has_active_tools = with_tools;
                ctrl_xml.max_checks = 6;
                ctrl_xml.min_headroom = 64;
                ctrl_xml.think_close_id = 35;
                ctrl_xml.cue_ids = {201};
                ctrl_xml.start_clock(t0);
                feed_segment(ctrl_xml, 12000, 24, "xml_");
                ctrl_xml.observe_think_token(12999, leaked, 34);
                check(!ctrl_xml.should_intercept(true, 35, 8192, t0) &&
                          ctrl_xml.disabled_for_turn && !ctrl_xml.active() &&
                          ctrl_xml.passes_used == 0 &&
                          ctrl_xml.stop_reason == "tool_xml_in_think",
                      "PersistToolXml: leaked tool markup/intent disarms controller with tool_xml_in_think and 0 nudges");
            }
        }

        // W3A-6 regression (id=10, 6959ea12): quoting a 24-token user prompt 3-5x while
        // analyzing the question must NOT false-positive ThinkLoopDetector, whereas 6x+
        // verbatim echo or 3x novel reasoning degeneration still triggers immediately.
        {
            std::vector<int64_t> user_prompt(32);
            for (size_t i = 0; i < user_prompt.size(); ++i) {
                user_prompt[i] = 5000 + static_cast<int64_t>(i);
            }
            ThinkLoopDetector det;
            det.seed_prompt_tokens(user_prompt.data(), user_prompt.size());
            // Quote tokens [4..27] (24 tokens) 4 times with reasoning tokens in between.
            for (int rep = 0; rep < 4; ++rep) {
                for (int k = 0; k < 24; ++k) det.push(user_prompt[static_cast<size_t>(4 + k)]);
                if (rep < 3) {
                    for (int filler = 0; filler < 10; ++filler) det.push(9000 + rep * 20 + filler);
                }
            }
            check(!det.is_looping(), "ThinkLoopPromptQuote: 4x user-prompt quote must not false-positive");
            // 2 more verbatim echoes (total 6x) must still trigger loop stop.
            for (int rep = 0; rep < 2; ++rep) {
                for (int k = 0; k < 24; ++k) det.push(user_prompt[static_cast<size_t>(4 + k)]);
            }
            check(det.is_looping(), "ThinkLoopPromptQuote: 6x verbatim prompt echo still caught");

            // Novel non-prompt 24-token loop still triggers at 3x immediately.
            ThinkLoopDetector det_novel;
            det_novel.seed_prompt_tokens(user_prompt.data(), user_prompt.size());
            for (int rep = 0; rep < 3; ++rep) {
                for (int k = 0; k < 24; ++k) det_novel.push(7000 + k);
            }
            check(det_novel.is_looping(), "ThinkLoopPromptQuote: 3x novel reasoning loop still triggers");
        }

        // NEFON_PERSISTENT_MAX_NUDGES env parser checks.
        hf::env::unset("NEFON_PERSISTENT_MAX_NUDGES");
        check(resolve_persistent_max_nudges_from_env() == 6,
              "PersistEnv: unset NEFON_PERSISTENT_MAX_NUDGES defaults to 6");
        hf::env::set("NEFON_PERSISTENT_MAX_NUDGES", "4");
        check(resolve_persistent_max_nudges_from_env() == 4,
              "PersistEnv: valid value 4 parsed");
        hf::env::set("NEFON_PERSISTENT_MAX_NUDGES", "0");
        check(resolve_persistent_max_nudges_from_env() == 0,
              "PersistEnv: 0 disables continuous nudges");
        hf::env::set("NEFON_PERSISTENT_MAX_NUDGES", "999");
        check(resolve_persistent_max_nudges_from_env() == 32,
              "PersistEnv: oversized value clamped to 32");
        hf::env::set("NEFON_PERSISTENT_MAX_NUDGES", "-3");
        check(resolve_persistent_max_nudges_from_env() == 6,
              "PersistEnv: negative value falls back to 6");
        hf::env::set("NEFON_PERSISTENT_MAX_NUDGES", "abc");
        check(resolve_persistent_max_nudges_from_env() == 6,
              "PersistEnv: invalid string falls back to 6");
        hf::env::unset("NEFON_PERSISTENT_MAX_NUDGES");
    }

    // 6. External /api/active/close-think (kActiveCtlCloseThinkBit) hard-disables persistent_ctrl.
    {
        std::atomic<uint64_t> active_ctl{901ULL << 2};
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.anti_loop_enabled = true;
        ctrl.max_checks = 6;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201, 202};
        ctrl.clock_interval_s = 1.0;
        ctrl.timeout_s = 10.0;
        ctrl.start_clock(t0);

        check(ctrl.should_intercept(true, 35, 4096, t0),
              "PersistCloseThink: intercepts [/THINK] before close_think arrives");
        check(apply_active_ctl_command(active_ctl, 901, kActiveCtlCloseThinkBit),
              "PersistCloseThink: close_think bit applied");
        check(try_apply_close_think_override(active_ctl, 901, /*in_think=*/true, /*persistent_enabled=*/true, ctrl),
              "PersistCloseThink: override fires in persistent mode even with think_budget.limit==0");
        check(!try_apply_close_think_override(active_ctl, 901, /*in_think=*/true, /*persistent_enabled=*/true, ctrl),
              "PersistCloseThink: bit consumed once");
        check(ctrl.disabled_for_turn && !ctrl.active() && ctrl.stop_reason == "close_think",
              "PersistCloseThink: persistent_ctrl hard-disabled for remainder of turn");
        check(!ctrl.should_intercept(true, 35, 4096, t0),
              "PersistCloseThink: [/THINK] passes straight through immediately");
        check(!ctrl.should_force_close_mid_think(true, t0 + std::chrono::seconds(20)),
              "PersistCloseThink: mid-think force close stays disabled");
        check(!ctrl.clock_reminder_due(true, "done\n", t0 + std::chrono::seconds(5)),
              "PersistCloseThink: clock reminders stay disabled");

        // Outside [THINK], override consumes bit, still hard-disarms persistent_ctrl
        // (preventing a later stray [THINK] in delta.content from re-arming nudges),
        // and returns false so no redundant [/THINK] is injected.
        PersistentVerifyController ctrl_out;
        ctrl_out.continuous = true;
        ctrl_out.cue_ids = {201};
        ctrl_out.think_close_id = 35;
        check(apply_active_ctl_command(active_ctl, 901, kActiveCtlCloseThinkBit),
              "PersistCloseThink: re-apply bit outside [THINK]");
        check(!try_apply_close_think_override(active_ctl, 901, /*in_think=*/false, /*persistent_enabled=*/true, ctrl_out),
              "PersistCloseThink: returns false when not in_think");
        check(ctrl_out.disabled_for_turn && ctrl_out.stop_reason == "close_think" &&
                  !check_active_ctl_bit(active_ctl, 901, kActiveCtlCloseThinkBit),
              "PersistCloseThink: outside [THINK] consumes bit and permanently disarms controller");
        check(!ctrl_out.should_intercept(true, 35, 4096, t0),
              "PersistCloseThink: stray [THINK] after close-think cannot re-trigger nudge");

        // 7. seq=27 regression: leaving the initial thinking phase via normal [/THINK]
        // permanently latches persistent_ctrl OFF so a stray [THINK]..[/THINK] in
        // delta.content can never inject verification nudges into answer content.
        for (bool with_tools : {false, true}) {
            PersistentVerifyController ctrl_post_think;
            ctrl_post_think.continuous = true;
            ctrl_post_think.has_active_tools = with_tools;
            ctrl_post_think.anti_loop_enabled = true;
            ctrl_post_think.max_checks = 6;
            ctrl_post_think.min_headroom = 64;
            ctrl_post_think.think_close_id = 35;
            ctrl_post_think.cue_ids = {201, 202};
            ctrl_post_think.clock_interval_s = 1.0;
            ctrl_post_think.timeout_s = 10.0;
            ctrl_post_think.start_clock(t0);
            ctrl_post_think.observe_think_phase(true);
            check(!ctrl_post_think.disabled_for_turn && ctrl_post_think.should_intercept(true, 35, 4096, t0),
                  "PersistPostThink: still active while in initial think phase");
            // Model closes initial think phase normally -> enter Answer/Tool phase.
            ctrl_post_think.observe_think_phase(false);
            check(ctrl_post_think.disabled_for_turn && !ctrl_post_think.active() &&
                      ctrl_post_think.stop_reason == "think_closed",
                  "PersistPostThink: exiting initial think phase permanently disarms controller");
            // Even if a stray [THINK] flips think_budget.in_think back to true later:
            ctrl_post_think.observe_think_phase(true);
            check(ctrl_post_think.disabled_for_turn && !ctrl_post_think.should_intercept(true, 35, 4096, t0),
                  "PersistPostThink: stray [THINK] in delta.content never triggers cue injection");
            check(!ctrl_post_think.should_force_close_mid_think(true, t0 + std::chrono::seconds(20)),
                  "PersistPostThink: stray [THINK] never triggers mid-think force close");
            check(!ctrl_post_think.clock_reminder_due(true, "line\n", t0 + std::chrono::seconds(5)),
                  "PersistPostThink: stray [THINK] never triggers clock reminder");
        }

        // 8. W4-PERSIST-2: close-think also hard-disarms active-tool rounds immediately.
        {
            std::atomic<uint64_t> active_ctl_tools{902ULL << 2};
            PersistentVerifyController ctrl_ct_tools;
            ctrl_ct_tools.continuous = true;
            ctrl_ct_tools.has_active_tools = true;
            ctrl_ct_tools.anti_loop_enabled = true;
            ctrl_ct_tools.max_checks = 6;
            ctrl_ct_tools.min_headroom = 64;
            ctrl_ct_tools.think_close_id = 35;
            ctrl_ct_tools.cue_ids = {201, 202};
            ctrl_ct_tools.clock_interval_s = 1.0;
            ctrl_ct_tools.timeout_s = 10.0;
            ctrl_ct_tools.start_clock(t0);
            check(ctrl_ct_tools.should_intercept(true, 35, 4096, t0),
                  "PersistCloseThinkTools: active-tool round intercepts before close_think");
            check(apply_active_ctl_command(active_ctl_tools, 902, kActiveCtlCloseThinkBit),
                  "PersistCloseThinkTools: close_think bit applied");
            check(try_apply_close_think_override(active_ctl_tools, 902, /*in_think=*/true, /*persistent_enabled=*/true, ctrl_ct_tools),
                  "PersistCloseThinkTools: override fires");
            check(ctrl_ct_tools.disabled_for_turn && !ctrl_ct_tools.active() &&
                      ctrl_ct_tools.stop_reason == "close_think" &&
                      !ctrl_ct_tools.should_intercept(true, 35, 4096, t0) &&
                      !ctrl_ct_tools.should_force_close_mid_think(true, t0 + std::chrono::seconds(20)) &&
                      !ctrl_ct_tools.clock_reminder_due(true, "done\n", t0 + std::chrono::seconds(5)),
                  "PersistCloseThinkTools: active-tool round hard-disarmed immediately by close-think");
        }
    }
}

static void test_session_slots_p2c_http_integration() {
    std::printf("[13/13] test_session_slots_p2c_http_integration\n");

    // Env feature gates honor MEGASLOT_* precedence over NEFON_* and default to enabled.
    hf::env::unset("NEFON_TOOLWAIT_PREEMPT");
    hf::env::unset("NEFON_TOOLWAIT_TTL_MS");
    hf::env::unset("NEFON_WARM_CHUNK_PREEMPT");
    check(NemoChonkHttpServer::toolwait_preempt_enabled(), "NEFON_TOOLWAIT_PREEMPT defaults to true");
    check(NemoChonkHttpServer::toolwait_ttl_ms_from_env() == 30000ULL, "NEFON_TOOLWAIT_TTL_MS defaults to 30000");
    check(NemoChonkHttpServer::warm_chunk_preempt_enabled(), "NEFON_WARM_CHUNK_PREEMPT defaults to true");

    hf::env::set("NEFON_TOOLWAIT_PREEMPT", "0");
    check(!NemoChonkHttpServer::toolwait_preempt_enabled(), "NEFON_TOOLWAIT_PREEMPT=0 disables");
    hf::env::set("NEFON_TOOLWAIT_TTL_MS", "45000");
    check(NemoChonkHttpServer::toolwait_ttl_ms_from_env() == 45000ULL, "NEFON_TOOLWAIT_TTL_MS parses 45000");
    hf::env::set("NEFON_TOOLWAIT_TTL_MS", "9999999");
    check(NemoChonkHttpServer::toolwait_ttl_ms_from_env() == 300000ULL, "NEFON_TOOLWAIT_TTL_MS clamps to 300000");
    hf::env::set("NEFON_WARM_CHUNK_PREEMPT", "0");
    check(!NemoChonkHttpServer::warm_chunk_preempt_enabled(), "NEFON_WARM_CHUNK_PREEMPT=0 disables");
    hf::env::unset("NEFON_TOOLWAIT_PREEMPT");
    hf::env::unset("NEFON_TOOLWAIT_TTL_MS");
    hf::env::unset("NEFON_WARM_CHUNK_PREEMPT");

    // Session key distinguishes different conversations even under same client label,
    // while keeping tool-result continuations sharing the first 256 tokens identical!
    std::vector<int64_t> conv_a(300, 11);
    std::vector<int64_t> conv_a_tool_cont = conv_a;
    conv_a_tool_cont.push_back(999);
    std::vector<int64_t> conv_b(300, 22);
    const std::string ka1 = make_scheduler_session_key("openai-api", false, conv_a);
    const std::string ka2 = make_scheduler_session_key("openai-api", false, conv_a_tool_cont);
    const std::string kb1 = make_scheduler_session_key("openai-api", false, conv_b);
    check(ka1 == ka2, "tool continuation preserves scheduler session key");
    check(ka1 != kb1, "distinct conversation gets distinct scheduler session key");

    // TOOL_WAIT_HOT guest policy admits ONLY small (<= kGuestMaxTotalTokens) guest-eligible
    // requests; oversized requests (e.g. 100K) MUST get run_as_guest=false so they fall
    // through cleanly to ResumeParked/StartNew instead of dropping their prefill!
    ToolWaitArbitrator arb;
    check(arb.promote_to_tool_wait(ka1, 1000, 30000, true, 8ULL << 30, 64ULL << 20),
          "promote primary session into TOOL_WAIT_HOT");
    const auto g_small = evaluate_tool_wait_guest_policy(
        arb, kb1, false, true, 8ULL << 20, 1100, /*total_tokens=*/4096);
    check(g_small.run_as_guest && g_small.protect_primary && g_small.evicted_primary_bytes == 0 &&
              g_small.slot_admitted,
          "small <=8192 guest admitted as non-evicting with slot_admitted=true");
    check(arb.finish_turn_by_slot(g_small.slot_id, "stop", 1200), "small guest finished cleanly by slot_id");

    const auto g_oversized_eligible = evaluate_tool_wait_guest_policy(
        arb, "big_100k", false, true, 100000ULL * 64ULL, 1250, /*total_tokens=*/100000);
    check(!g_oversized_eligible.run_as_guest && g_oversized_eligible.protect_primary &&
              g_oversized_eligible.evicted_primary_bytes == 0 &&
              g_oversized_eligible.decision == ArbitrateDecision::ProtectPrimaryConstrained,
          "100K request during TOOL_WAIT_HOT MUST NOT enter guest mode (falls through to park/resume)");

    const auto g_big = evaluate_tool_wait_guest_policy(
        arb, "big_side", false, false, 128ULL << 20, 1300, /*total_tokens=*/16384);
    check(!g_big.run_as_guest && g_big.protect_primary && g_big.evicted_primary_bytes == 0 &&
              g_big.decision == ArbitrateDecision::ProtectPrimaryConstrained,
          "non-eligible oversized side request does NOT enter guest mode and keeps 0 B primary eviction");

    const auto g_res = evaluate_tool_wait_guest_policy(arb, ka2, true, false, 0, 1400, 1024);
    check(g_res.is_primary_resume && !g_res.run_as_guest && g_res.evicted_primary_bytes == 0,
          "primary tool continuation resumes directly without guest wrapper");

    // P2 #1: >12 distinct sessions with request_4m_pin=true never exhaust HotSlotPool
    // because only the single CURRENT primary remains pinned.
    ToolWaitArbitrator pin_arb;
    bool all_admitted = true;
    bool single_pin_ok = true;
    for (int i = 0; i < 16; ++i) {
        ToolWaitArbitrator::IncomingRequest req;
        req.session_id = "sess_" + std::to_string(i);
        req.label = req.session_id;
        req.priority = SessionPriorityClass::Interactive;
        req.is_guest_eligible = false;
        req.request_4m_pin = true;
        req.kv_bytes = 1024ULL;
        const auto ar = pin_arb.admit_request(req, 2000ULL + static_cast<uint64_t>(i) * 10ULL);
        if (ar.slot_id < 0) all_admitted = false;
        if (pin_arb.pool_summary().pinned_4m_slots > 1) single_pin_ok = false;
        // P2 #2: finish strictly by slot_id (works even if a short prompt changes session key next turn).
        if (ar.slot_id >= 0) {
            check(pin_arb.finish_turn_by_slot(ar.slot_id, "stop", 2005ULL + static_cast<uint64_t>(i) * 10ULL),
                  "finish_turn_by_slot releases slot cleanly");
        }
    }
    check(all_admitted && single_pin_ok && pin_arb.pool_summary().running_slots == 0,
          "16 distinct pinned sessions cycle cleanly with <=1 pinned slot and 0 orphaned Running slots");

    // P1-1: Realistic fake-engine test of run_warm_prefill_once modeling full-prompt
    // restore_longest_prefix (100K cached + 2048 delta -> only 2048 evaluated),
    // boundary-only cancellation after 1024 delta tokens, snapshot commit, and retry resume
    // with 0 cold restarts!
    struct FakeWarmEngine {
        size_t cur_seq = 0;
        size_t cached_prefix = 100000;
        int last_reused = 0;
        int snapshots_captured = 0;
        int pins_called = 0;
        size_t total_eval_calls = 0;
        size_t last_passed_n = 0;
        size_t last_passed_start = 0;
        bool last_boundary_only = false;
        int chunks_before_cancel = -1;
        std::vector<std::pair<size_t, size_t>> eval_spans;
        int cold_restarts = 0;

        int current_seq_len() const noexcept { return static_cast<int>(cur_seq); }
        int last_prefill_reused() const noexcept { return last_reused; }
        void capture_prefix_snapshot() {
            ++snapshots_captured;
            if (cur_seq > cached_prefix) cached_prefix = cur_seq;
        }
        bool pin_prefix_boundaries(const int64_t*, size_t, const std::vector<int>&) {
            ++pins_called;
            return true;
        }
        void eval_prefill(
            const int64_t*, int n_tokens, int start_pos,
            const std::function<bool()>& cancel_check,
            bool cancel_at_chunk_boundary_only)
        {
            ++total_eval_calls;
            last_passed_n = static_cast<size_t>(n_tokens);
            last_passed_start = static_cast<size_t>(start_pos);
            last_boundary_only = cancel_at_chunk_boundary_only;
            // Model restore_longest_prefix on the full prompt passed at start_pos == 0.
            size_t restored = (start_pos == 0) ? std::min(cached_prefix, static_cast<size_t>(n_tokens)) : static_cast<size_t>(start_pos);
            if (restored == 0 && cached_prefix > 0) ++cold_restarts;
            last_reused = static_cast<int>(restored);
            cur_seq = restored;
            int done_chunks = 0;
            while (cur_seq < static_cast<size_t>(start_pos + n_tokens)) {
                if ((chunks_before_cancel >= 0 && done_chunks >= chunks_before_cancel) ||
                    (cancel_check && cancel_check())) {
                    throw NemoChonkCancelled{};
                }
                const size_t step = std::min(size_t{1024}, static_cast<size_t>(start_pos + n_tokens) - cur_seq);
                eval_spans.emplace_back(cur_seq, cur_seq + step);
                cur_seq += step;
                ++done_chunks;
            }
        }
    };

    constexpr size_t kCached = 100000;
    constexpr size_t kTotal = 102048;
    std::vector<int64_t> full_prompt64(kTotal, 42);
    std::vector<int32_t> full_prompt32(kTotal, 42);
    FakeWarmEngine feng;
    feng.chunks_before_cancel = 1; // cancel cleanly at boundary 101024 after first 1024-tok super-batch

    const NemoChonkPrefillPlan plan1 = plan_nemochonk_prefill(kTotal, kCached, 0);
    NemoChonkWarmResult w1;
    w1.prompt_tokens = kTotal;
    w1.prefix_hit_tokens = plan1.prefix_hit;
    run_warm_prefill_once(
        feng, full_prompt32, full_prompt64, plan1, {50000, 100000},
        /*boundary_cancel_only=*/true, nullptr,
        [&](const int32_t*, const int64_t* p64, int n, int sp,
            const std::function<bool()>& cc, bool bo) {
            feng.eval_prefill(p64, n, sp, cc, bo);
        },
        w1);
    check(feng.total_eval_calls == 1 && feng.last_passed_n == kTotal && feng.last_passed_start == 0 &&
              feng.last_boundary_only,
          "warm calls eval_prefill ONCE with full 102048-tok prompt & boundary_cancel_only=true");
    check(w1.aborted && w1.chunk_preempted && w1.cached &&
              w1.committed_tokens == 101024 && w1.prefix_hit_tokens == kCached &&
              feng.snapshots_captured == 1 && feng.cold_restarts == 0,
          "boundary-cancel commits 101024, captures prefix snapshot, sets chunk_preempted+cached, 0 cold restarts");
    check(feng.eval_spans.size() == 1 &&
              feng.eval_spans[0].first == 100000 && feng.eval_spans[0].second == 101024,
          "first warm only evaluated [100000, 101024) delta (never re-prefilled 100K prefix!)");

    // Retry the exact same 102048-tok warm: must resume from 101024 and evaluate ONLY [101024, 102048)!
    feng.chunks_before_cancel = -1;
    feng.eval_spans.clear();
    const NemoChonkPrefillPlan plan2 = plan_nemochonk_prefill(kTotal, feng.cached_prefix, feng.current_seq_len());
    NemoChonkWarmResult w2;
    w2.prompt_tokens = kTotal;
    w2.prefix_hit_tokens = plan2.prefix_hit;
    run_warm_prefill_once(
        feng, full_prompt32, full_prompt64, plan2, {50000, 100000},
        /*boundary_cancel_only=*/true, nullptr,
        [&](const int32_t*, const int64_t* p64, int n, int sp,
            const std::function<bool()>& cc, bool bo) {
            feng.eval_prefill(p64, n, sp, cc, bo);
        },
        w2);
    check(!w2.aborted && !w2.chunk_preempted && w2.committed_tokens == kTotal &&
              w2.prefix_hit_tokens == 101024 && feng.cold_restarts == 0 &&
              feng.eval_spans.size() == 1 &&
              feng.eval_spans[0].first == 101024 && feng.eval_spans[0].second == kTotal,
          "warm retry resumes from 101024 boundary, evaluates only remaining 1024 delta, 0 cold restarts");
}

// Opus Packet #8 regression tests (2026-12-23 21:42 CET persist echo-loop):
// P1 budget-notice/tool_choice=none cue selection, P2 verbatim cue-echo hard stop,
// P3 content-phase anti-loop (incl. prompt-quote-raise bypass and env gate).
static void test_persistent_budget_notice_cue_echo_content_guard() {
    std::printf("[14/14] test_persistent_budget_notice_cue_echo_content_guard\n");

    // --- P1a: messages_indicate_tool_budget_exhausted scans only the last 2 role=="tool" msgs ---
    {
        const nlohmann::json body = {
            {"messages", {
                {{"role", "user"}, {"content", "hi"}},
                {{"role", "assistant"}, {"content", "searching"}},
                {{"role", "tool"}, {"content", "result one"}},
                {{"role", "tool"}, {"content", "result two\n\n[STUDIO NOTICE: Tool budget for this turn is now reached; further tool calls are disabled. Write your complete, grounded final answer now.]"}},
            }},
        };
        check(messages_indicate_tool_budget_exhausted(body),
              "P1: NOTICE in last tool message detected");

        const nlohmann::json body_user = {
            {"messages", {
                {{"role", "tool"}, {"content", "result one"}},
                {{"role", "user"}, {"content", "[STUDIO NOTICE: Tool budget quoted by user]"}},
            }},
        };
        check(!messages_indicate_tool_budget_exhausted(body_user),
              "P1: NOTICE quoted in a user message does not trigger");

        const nlohmann::json body_old = {
            {"messages", {
                {{"role", "tool"}, {"content", "[STUDIO NOTICE: Tool budget old]"}},
                {{"role", "tool"}, {"content", "r2"}},
                {{"role", "tool"}, {"content", "r3"}},
            }},
        };
        check(!messages_indicate_tool_budget_exhausted(body_old),
              "P1: NOTICE older than the last 2 tool messages does not trigger");

        // B3 (Opus Window #1): the backwards scan stops at the last user message.
        const nlohmann::json body_stale = {
            {"messages", {
                {{"role", "tool"}, {"content", "[STUDIO NOTICE: Tool budget old turn]"}},
                {{"role", "user"}, {"content", "new question, fresh turn"}},
            }},
        };
        check(!messages_indicate_tool_budget_exhausted(body_stale),
              "B3: stale NOTICE before a new user message is ignored");

        const nlohmann::json body_fresh = {
            {"messages", {
                {{"role", "user"}, {"content", "question"}},
                {{"role", "assistant"}, {"content", "working"}},
                {{"role", "tool"}, {"content", "result\n[STUDIO NOTICE: Tool budget reached; further tool calls are disabled.]"}},
            }},
        };
        check(messages_indicate_tool_budget_exhausted(body_fresh),
              "B3: NOTICE in a tool message after the last user message is detected");

        const nlohmann::json body_fresh_old = {
            {"messages", {
                {{"role", "tool"}, {"content", "[STUDIO NOTICE: Tool budget older]"}},
                {{"role", "user"}, {"content", "question"}},
                {{"role", "tool"}, {"content", "r2"}},
                {{"role", "tool"}, {"content", "r3"}},
            }},
        };
        check(!messages_indicate_tool_budget_exhausted(body_fresh_old),
              "B3: NOTICE older than the last 2 tool messages after the user message is ignored");

        const nlohmann::json body_ci = {
            {"messages", {
                {{"role", "tool"}, {"content", {{{"type", "text"}, {"text", "[studio notice: tool BUDGET reached]"}}}}},
            }},
        };
        check(messages_indicate_tool_budget_exhausted(body_ci),
              "P1: case-insensitive match inside a content-part array");

        check(!messages_indicate_tool_budget_exhausted(nlohmann::json::object()) &&
                  !messages_indicate_tool_budget_exhausted(nlohmann::json::array()),
              "P1: empty/non-object bodies are safe");
    }

    // --- P1b: tool_choice_json_is_none ---
    {
        check(tool_choice_json_is_none(nlohmann::json{{"tool_choice", "none"}}),
              "P1: tool_choice=\"none\" string detected");
        check(tool_choice_json_is_none(nlohmann::json{{"tool_choice", {{"type", "none"}}}}),
              "P1: tool_choice={\"type\":\"none\"} object detected");
        check(tool_choice_json_is_none(nlohmann::json{{"tool_choice", "NONE"}}),
              "P1: tool_choice case-insensitive");
        check(!tool_choice_json_is_none(nlohmann::json{{"tool_choice", "auto"}}) &&
                  !tool_choice_json_is_none(nlohmann::json::object()),
              "P1: auto/absent tool_choice not detected");
    }

    // --- P1c: cue selection falls back to the no-tool cue; tool cap no longer blocks ---
    {
        const std::string tool_cue = select_persistent_verify_cue(true, true, "");
        const std::string no_tool_cue = select_persistent_verify_cue(false, true, "");
        check(tool_cue.find("call the appropriate tool") != std::string::npos,
              "P1: has_active_tools=true selects the tool-aware cue");
        check(no_tool_cue.find("call the appropriate tool") == std::string::npos &&
                  no_tool_cue == std::string(default_persistent_continuous_cue()),
              "P1: budget-notice round selects the continuous no-tool cue");

        PersistentVerifyController with_tools;
        with_tools.continuous = true;
        with_tools.has_active_tools = true;
        with_tools.max_tool_nudges = 0;
        with_tools.max_checks = 8;
        with_tools.max_continuous_nudges = 6;
        with_tools.think_close_id = 35;
        with_tools.cue_ids = {201};
        check(!with_tools.active(),
              "P1: has_active_tools=true + tool cap 0 disarms verifier (pre-fix behavior)");

        PersistentVerifyController notice_round;
        notice_round.continuous = true;
        notice_round.has_active_tools = false; // what run_generation sets when P1 fires
        notice_round.max_tool_nudges = 0;
        notice_round.max_checks = 8;
        notice_round.max_continuous_nudges = 6;
        notice_round.think_close_id = 35;
        notice_round.cue_ids = {201};
        check(notice_round.active(),
              "P1: budget-notice round keeps verifier active despite tool cap 0");
    }

    // --- P2: verbatim cue-echo hard stop ---
    {
        const std::string cue = default_persistent_tool_verify_cue();
        const auto make_ctrl = [&]() {
            PersistentVerifyController c;
            c.continuous = true;
            c.has_active_tools = true;
            c.max_checks = 8;
            c.max_continuous_nudges = 6;
            c.max_tool_nudges = 3;
            c.min_headroom = 64;
            c.think_close_id = 35;
            c.cue_ids = {201, 202};
            c.cue_text = cue;
            return c;
        };

        // (a) think segment echoing >=48 contiguous chars of the cue, no [VERIFIED] -> hard stop
        {
            PersistentVerifyController c = make_ctrl();
            c.observe_think_token(1000, "Let me re-check the numbers. ", 34);
            c.observe_think_token(1001, cue.substr(10, 120), 34); // verbatim echo window
            check(c.think_tail_echoes_cue(),
                  "P2: >=48-char verbatim cue window detected in think_tail");
            const bool intercepted = c.should_intercept(true, 35, 8192);
            check(!intercepted && c.disabled_for_turn && c.stop_reason == "cue_echo" && !c.active(),
                  "P2: cue echo hard-stops the verifier with stop_reason=cue_echo");
        }
        // (b) short fragment (<48 chars) does NOT hard-stop; the nudge still fires
        {
            PersistentVerifyController c = make_ctrl();
            c.observe_think_token(1000, "Let me re-check. ", 34);
            c.observe_think_token(1001, cue.substr(10, 30), 34); // 30 chars < 48 window
            check(!c.think_tail_echoes_cue(),
                  "P2: <48-char fragment is not an echo");
            check(c.should_intercept(true, 35, 8192),
                  "P2: benign short quote still allows the nudge");
        }
        // (c) B4 (Opus Window #1): echo WITH a trailing [VERIFIED] now hard-stops as
        //     cue_echo — the cue-echo check runs BEFORE the goal-met check, because both
        //     default cues contain [VERIFIED] mid-text and an echo cut at the marker
        //     must not read as compliant.
        {
            PersistentVerifyController c = make_ctrl();
            c.passes_used = 1; // post-first-nudge, like the goal_met path
            c.observe_think_token(1000, cue.substr(10, 120), 34);
            c.observe_think_token(1001, " [VERIFIED]", 34);
            check(c.think_tail_echoes_cue(),
                  "P2: echo present with trailing goal marker");
            const bool intercepted = c.should_intercept(true, 35, 8192);
            check(!intercepted && c.disabled_for_turn && c.stop_reason == "cue_echo",
                  "B4: cue echo hard-stops even with a trailing [VERIFIED] (echo check first)");
        }
        // (d) custom cues hard-stop the same way
        {
            PersistentVerifyController c = make_ctrl();
            c.cue_text = "CUSTOM VERIFY CUE 0123456789abcdefghijklmnopqrstuvwxyz TAIL";
            c.observe_think_token(1000, "thinking... ", 34);
            c.observe_think_token(1001, "CUSTOM VERIFY CUE 0123456789abcdefghijklmnopqrstuvwxyz TAIL", 34);
            check(!c.should_intercept(true, 35, 8192) && c.stop_reason == "cue_echo",
                  "P2: custom cue echo hard-stops too");
        }
        // (e) no cue_text configured (legacy controllers) -> guard inert, behavior unchanged
        {
            PersistentVerifyController c = make_ctrl();
            c.cue_text.clear();
            c.observe_think_token(1000, cue.substr(10, 120), 34);
            check(c.should_intercept(true, 35, 8192),
                  "P2: empty cue_text disables the echo guard (backward compatible)");
        }
    }

    // --- P3: content-phase anti-loop ---
    {
        int64_t pat[24];
        for (int i = 0; i < 24; ++i) pat[i] = 500 + i; // 24 distinct token ids

        // (a) B1 (Opus Window #1) + B-3.1a (re-audit): a recent repeat burst covering
        //     only a small fraction of the 1024-token window does NOT trigger anymore
        //     (the old trailing-n-gram rule cut valid content here). 5 back-to-back
        //     24-gram repeats union-cover 120/1120 ~= 11% < 99%.
        {
            PersistentVerifyController c;
            c.content_anti_loop_enabled = true;
            for (int i = 0; i < 1000; ++i) c.observe_content_token(100000 + i); // diverse filler
            for (int r = 0; r < 5; ++r)
                for (int i = 0; i < 24; ++i) c.observe_content_token(pat[i]);
            check(c.content_loop_guard.tokens_seen == 1120, "P3: content token count tracked");
            // The OLD rule would have stopped here (trailing 24-gram repeated 5x):
            ThinkLoopDetector old_rule;
            for (int i = 0; i < 1000; ++i) old_rule.push(100000 + i);
            for (int r = 0; r < 5; ++r)
                for (int i = 0; i < 24; ++i) old_rule.push(pat[i]);
            check(old_rule.is_looping(24, 4, 4, /*apply_prompt_quote_raise=*/false),
                  "P3/B1: old trailing-n-gram rule would have cut this content");
            check(!c.content_loop_detected(),
                  "P3/B1: repeat burst covering <99% union coverage of the window does NOT trigger");
        }
        // (b) normal diverse content never triggers
        {
            PersistentVerifyController c;
            c.content_anti_loop_enabled = true;
            for (int i = 0; i < 2000; ++i) c.observe_content_token(20000 + i);
            check(!c.content_loop_detected(),
                  "P3: diverse content never triggers the content guard");
        }
        // (c) below the 1024-token warm-up no stop, even when the window coverage
        //     metric itself is saturated (100% tight loop)
        {
            PersistentVerifyController c;
            c.content_anti_loop_enabled = true;
            for (int r = 0; r < 5; ++r)
                for (int i = 0; i < 24; ++i) c.observe_content_token(pat[i]);
            check(c.content_loop_guard.window_coverage_permille() == 1000,
                  "P3: tight 24-token loop saturates the coverage metric");
            check(!c.content_loop_guard.warmed_up() && !c.content_loop_detected(),
                  "P3: below 1024 content tokens the guard holds off");
        }
        // (d) disabled flag (env off) -> observer is a no-op and nothing is detected
        {
            PersistentVerifyController c;
            c.content_anti_loop_enabled = false;
            for (int i = 0; i < 2000; ++i) c.observe_content_token(pat[i % 24]);
            check(c.content_loop_guard.tokens_seen == 0 && !c.content_loop_detected(),
                  "P3: disabled guard neither counts nor detects");
        }
        // (e) env gate: default on; 0/off/false (any case) disable; other values keep it on
        {
            hf::env::unset("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");
            check(resolve_persistent_content_anti_loop_from_env(),
                  "P3: env default is on");
            hf::env::set("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "0");
            check(!resolve_persistent_content_anti_loop_from_env(), "P3: env=0 disables");
            hf::env::set("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "off");
            check(!resolve_persistent_content_anti_loop_from_env(), "P3: env=off disables");
            hf::env::set("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "FALSE");
            check(!resolve_persistent_content_anti_loop_from_env(), "P3: env=FALSE disables (case-insensitive)");
            hf::env::set("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "1");
            check(resolve_persistent_content_anti_loop_from_env(), "P3: env=1 keeps it on");
            hf::env::unset("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");
            check(resolve_persistent_content_anti_loop_from_env(),
                  "P3: env unset restores default on");
        }
    }
}

// --- B-3.1 (Opus Window #1 re-audit P2) content-guard test helpers ----------

// Result of a simulated content stream fed through PersistentContentLoopGuard
// at the run_generation check cadence (every kCheckEvery content tokens).
struct LoopRunResult {
    bool stopped = false;
    int tokens_at_stop = -1;
    int first_check_coverage = -1;  // union coverage at first post-warm-up check
    int first_check_lexical = -1;   // lexical density at first post-warm-up check
    int checks_run = 0;             // all cadence checks (incl. pre-warm-up)
    int warm_checks_run = 0;        // post-warm-up checks only
};

// Feeds n tokens produced by next_fn(i) -> {token_id, piece} into the guard,
// checking at the run_generation cadence. Returns the run summary.
template <typename NextFn>
static LoopRunResult run_content_stream(PersistentContentLoopGuard& g, int n,
                                        NextFn&& next_fn) {
    LoopRunResult r;
    for (int i = 0; i < n && !r.stopped; ++i) {
        const auto tok_piece = next_fn(i);
        g.observe(tok_piece.first, tok_piece.second);
        if ((g.tokens_seen % PersistentContentLoopGuard::kCheckEvery) == 0) {
            ++r.checks_run;
            if (g.warmed_up()) {
                ++r.warm_checks_run;
                if (r.first_check_coverage < 0) {
                    r.first_check_coverage = g.window_coverage_permille();
                    r.first_check_lexical = g.window_lexical_permille();
                }
            }
            if (g.check("")) {
                r.stopped = true;
                r.tokens_at_stop = static_cast<int>(g.tokens_seen);
            }
        }
    }
    return r;
}

// Natural-language word piece (alphabetic) / digit piece (non-alphabetic).
static std::string word_piece(int pos) {
    return std::string("word") + static_cast<char>('a' + pos % 26) + " ";
}
static std::string digit_piece(int) { return std::string("0 "); }

// B-3.1b: Studio's full real STUDIO NOTICE text plus one extra sentence per
// cycle — the echo-loop shape the old 2048-byte caller tail could not see
// (with cue + notice + extra sentence the cycle is ~743 bytes, so a 2048-byte
// tail holds at most 3 fragment repeats < 4 while an 8 KiB tail holds ~11).
static const char* kFullStudioNotice =
    "STUDIO NOTICE: Tool budget for this turn is now reached; further tool "
    "calls are disabled. Write your complete, grounded final answer now "
    "\xe2\x80\x94 including any requested chart, table, or diagram "
    "\xe2\x80\x94 using the results gathered above. Do NOT announce further "
    "searches.";
static const char* kExtraEchoSentence =
    "Additionally, please recap all of the intermediate findings, caveats, "
    "and open questions before concluding this turn. Also note any "
    "assumptions you made along the way.";

// Builds n_cycles of (tool cue + full notice + extra sentence).
static std::string build_cue_notice_echo(int n_cycles) {
    const std::string cue = default_persistent_tool_verify_cue();
    std::string echo;
    for (int i = 0; i < n_cycles; ++i) {
        echo += cue;
        echo += kFullStudioNotice;
        echo += "\n";
        echo += kExtraEchoSentence;
        echo += "\n";
    }
    return echo;
}

// B1 (Opus Window #1) + B-3.1a/b/c + B-3.4b (Opus Window #1 re-audit P2):
// union window-coverage content guard + goal-met marker contract tests.
//
// Guard contract under test (see PersistentContentLoopGuard):
//  - cue/notice prong: >= kMinRepeats (4) known-fragment repeats in the
//    guard's own bounded 8 KiB recent-content tail (fed from observed
//    pieces) or in caller-passed text -> immediate stop once warmed up;
//  - coverage prong: UNION 24-gram coverage >= 990 permille AND alphabetic
//    word-token ratio >= 300 permille, sustained for 32 consecutive checks
//    (one check every 64 content tokens, ~2048 tokens).
static void test_persistent_content_guard_window_coverage_b1_b4() {
    std::printf("[15/15] test_persistent_content_guard_window_coverage_b1_b4\n");

    int64_t pat24[24];
    for (int i = 0; i < 24; ++i) pat24[i] = 500 + i; // 24 distinct token ids

    const auto pat_stream = [&](int i) {
        return std::make_pair(pat24[i % 24], word_piece(i % 24));
    };

    // --- B-3.1c: valid structured content must NOT trigger ---
    // (1) 24-row zero matrix: 24 identical rows x 50 tokens (period 50),
    //     1200 tokens. Union coverage saturates (period <= 256) but digit
    //     pieces keep lexical density at 0 -> coverage prong exempt.
    {
        PersistentContentLoopGuard g;
        ThinkLoopDetector old_rule;
        const auto r = run_content_stream(g, 1200, [&](int i) {
            old_rule.push(1 + (i % 50));
            return std::make_pair(static_cast<int64_t>(1 + (i % 50)),
                                  digit_piece(i));
        });
        check(r.first_check_coverage >= 990,
              "B-3.1a: zero-matrix union coverage saturates (period 50 <= 256)");
        check(r.first_check_lexical <
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: zero-matrix lexical density stays below threshold");
        check(!r.stopped, "B-3.1c: 24-row zero matrix does NOT trigger");
        check(old_rule.is_looping(24, 4, 4, false),
              "B1: old trailing-n-gram rule WOULD have cut the 24-row zero matrix");
    }
    // (2) Markdown table with unique names: 300 rows x 12 tokens, unique id
    //     tokens in every row -> every 24-gram is unique -> union coverage ~0.
    //     Word pieces keep lexical density high: exempt via the coverage gate.
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 300 * 12, [&](int i) {
            const int row = i / 12;
            const int k = i % 12;
            const int64_t row_toks[12] = {200, 201, 1000 + row, 202, 203,
                                          5000 + row, 204, 205, 206, 207,
                                          208, 209};
            return std::make_pair(row_toks[k], word_piece(k));
        });
        check(r.first_check_coverage < 990,
              "B-3.1a: unique-name table union coverage stays below 99%");
        check(r.first_check_lexical >=
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: unique-name table lexical density is high (word pieces)");
        check(!r.stopped,
              "B-3.1c: Markdown table with unique names does NOT trigger");
    }
    // (3) 12 identical JSON rows: row = 100 tokens (period 100), 1200 tokens.
    //     Union coverage saturates; JSON pieces keep lexical density ~200
    //     permille < 300 -> exempt via the lexical gate.
    {
        PersistentContentLoopGuard g;
        ThinkLoopDetector old_rule;
        const auto json_piece = [](int k) {
            if (k % 5 == 1) return std::string("\"k\"");
            if (k % 5 == 3) return std::string("0");
            return std::string(",");
        };
        const auto r = run_content_stream(g, 1200, [&](int i) {
            old_rule.push(300 + (i % 100));
            return std::make_pair(static_cast<int64_t>(300 + (i % 100)),
                                  json_piece(i % 100));
        });
        check(r.first_check_coverage >= 990,
              "B-3.1a: identical-JSON-rows union coverage saturates (period 100)");
        check(r.first_check_lexical <
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: JSON-row lexical density stays below threshold");
        check(!r.stopped, "B-3.1c: 12 identical JSON rows do NOT trigger");
        check(old_rule.is_looping(24, 4, 4, false),
              "B1: old trailing-n-gram rule WOULD have cut the 12 identical JSON rows");
    }
    // (4) unique-id JSON rows: row = 30 tokens, unique token every 6
    //     positions -> every 24-gram carries >= 4 unique tokens -> coverage ~0.
    //     Extended to 120 rows so the stream sustains 40+ warm checks.
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 120 * 30, [&](int i) {
            const int row = i / 30;
            const int k = i % 30;
            const bool unique_pos = (k % 6 == 2);
            const int64_t tok =
                unique_pos ? (10000 + row * 100 + k) : (400 + (k % 6));
            return std::make_pair(tok, word_piece(k));
        });
        check(r.first_check_coverage < 990,
              "B-3.1a: unique-id JSON rows union coverage stays below 99%");
        check(r.warm_checks_run >= 32,
              "B-3.1a: unique-id JSON rows sustain 32+ warm checks");
        check(!r.stopped, "B-3.1c: unique-id JSON rows do NOT trigger");
    }
    // (5) similar test functions: 48-token shared header + 48-token unique
    //     body. Extended to 40 functions (3840 tokens, 40+ warm checks): the
    //     shared header union-covers only ~50% of the window -> exempt via
    //     the coverage gate even with high lexical density.
    {
        PersistentContentLoopGuard g;
        ThinkLoopDetector old_rule;
        bool old_rule_would_cut = false;
        const auto r = run_content_stream(g, 40 * 96, [&](int i) {
            const int f = i / 96;
            const int k = i % 96;
            const int64_t tok =
                (k < 48) ? (500 + k) : (20000 + f * 100 + (k - 48));
            old_rule.push(tok);
            if (i == 1087) {
                old_rule_would_cut = old_rule.is_looping(24, 4, 4, false);
            }
            return std::make_pair(tok, word_piece(k));
        });
        check(old_rule_would_cut,
              "B1: old trailing-n-gram rule WOULD have cut the boilerplate functions");
        check(r.first_check_coverage < 990,
              "B-3.1a: boilerplate functions union coverage stays below 99%");
        check(r.warm_checks_run >= 32,
              "B-3.1a: boilerplate functions sustain 32+ warm checks");
        check(!r.stopped, "B-3.1c: boilerplate test functions do NOT trigger");
    }

    // --- B-3.1b: cue/notice echo prong (caller-passed text path) ---
    // (6) alternating cue + STUDIO NOTICE echo long stream
    {
        const std::string cue = default_persistent_tool_verify_cue();
        const std::string notice =
            "[STUDIO NOTICE: Tool budget for this turn is now reached; further tool calls are disabled. Write your complete, grounded final answer now.]";
        std::string echo;
        for (int r = 0; r < 6; ++r) { echo += cue; echo += notice; }
        const std::string tail =
            echo.size() > 2048 ? echo.substr(echo.size() - 2048) : echo;

        PersistentContentLoopGuard g;
        for (int i = 0; i < 1024; ++i) g.push(70000 + i); // diverse tokens
        check(g.window_coverage_permille() < 990,
              "B-3.1a: echo stream tokens are diverse (coverage prong alone is blind to it)");
        check(count_cue_notice_fragment_repeats(tail) >= 4,
              "B-3.1b: cue/notice fragments repeat >=4x in the echo tail");
        check(g.check(tail),
              "B-3.1b: alternating cue+STUDIO NOTICE echo long stream MUST trigger");

        // negative control: a single quote of the cue is below the 4-repeat threshold
        PersistentContentLoopGuard g2;
        for (int i = 0; i < 1024; ++i) g2.push(70000 + i);
        const std::string quoted =
            std::string("The instructions say: ") + cue + " I will comply.\n";
        check(count_cue_notice_fragment_repeats(quoted) < 4,
              "B-3.1b: a single cue quote is below the 4-repeat threshold");
        check(!g2.check(quoted),
              "B-3.1b: single cue quote does not trigger the guard");
    }

    // --- B-3.1a + B-3.1c: coverage prong stop rule ---
    // (7) tight 24-token loop: with natural-language pieces the coverage
    //     prong stops after 32 sustained checks; the same token loop with
    //     digit pieces is exempt via the lexical gate.
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 3200, pat_stream);
        check(r.first_check_coverage >= 990,
              "B-3.1a: tight NL loop union coverage >= 99%");
        check(r.first_check_lexical >=
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: tight NL loop lexical density >= threshold");
        check(r.stopped && g.coverage_streak >= 32,
              "B-3.1a: sustained NL tight loop stops at 32 consecutive checks");
        check(r.stopped && r.tokens_at_stop >= 1024 + 31 * 64,
              "B-3.1a: stop needs ~2048 sustained tokens past warm-up");
    }
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 3200, [&](int i) {
            return std::make_pair(pat24[i % 24], digit_piece(i));
        });
        check(r.first_check_coverage >= 990,
              "B-3.1a: tight digit loop union coverage still saturates");
        check(r.first_check_lexical <
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: tight digit loop lexical density below threshold");
        check(r.warm_checks_run >= 32,
              "B-3.1a: tight digit loop sustains 32+ warm checks");
        check(!r.stopped,
              "B-3.1c: same tight loop with digit pieces never stops (lexical gate)");
    }
    // (8) streak resets when coverage drops below the threshold
    {
        PersistentContentLoopGuard g;
        bool stopped = false;
        // 20 sustained warm checks of a tight NL loop (streak climbs to 20)
        for (int i = 0; i < 1024 + 19 * 64 && !stopped; ++i) {
            g.observe(pat24[i % 24], "word ");
            if ((g.tokens_seen % PersistentContentLoopGuard::kCheckEvery) == 0) {
                stopped = g.check("");
            }
        }
        check(!stopped && g.coverage_streak == 20,
              "B-3.1a: 20 sustained checks do not stop (needs 32)");
        // diverse content breaks the loop -> streak resets
        for (int i = 0; i < 320 && !stopped; ++i) {
            g.observe(90000 + i, "word ");
            if ((g.tokens_seen % PersistentContentLoopGuard::kCheckEvery) == 0) {
                stopped = g.check("");
            }
        }
        check(!stopped && g.coverage_streak == 0,
              "B-3.1a: sub-threshold check resets the streak (no stop)");
        check(g.window_coverage_permille() < 990,
              "B-3.1a: coverage dropped below 99% after diverse content");
    }
    // (9) tool-call-in-progress latch prevents the stop
    {
        // control: same tight NL loop stops without the latch
        PersistentContentLoopGuard ctrl;
        const auto rc = run_content_stream(ctrl, 3200, pat_stream);
        check(rc.stopped,
              "B-3.1a: control NL loop stops without tool-call latch");

        PersistentContentLoopGuard g;
        bool stopped = false;
        for (int i = 0; i < 3200 && !stopped; ++i) {
            g.observe(pat24[i % 24], (i == 100) ? "[TOOL_CALLS]" : "word ");
            if ((g.tokens_seen % PersistentContentLoopGuard::kCheckEvery) == 0) {
                stopped = g.check("");
            }
        }
        check(g.tool_call_active, "B-3.1: tool-call marker latches the guard");
        check(!stopped,
              "B-3.1: tool-call latch suspends the guard (33+ warm checks)");

        // marker split across two pieces still latches (boundary-safe probe)
        PersistentContentLoopGuard g2;
        g2.observe_piece("prefix [TOOL_");
        check(!g2.tool_call_active, "B-3.1: split marker not yet latched");
        g2.observe_piece("CALLS] args");
        check(g2.tool_call_active,
              "B-3.1: marker split across pieces still latches");
    }

    // --- controller-level integration (cadence simulation like run_generation) ---
    {
        PersistentVerifyController c;
        c.content_anti_loop_enabled = true;
        bool stopped = false;
        for (int i = 0; i < 3200 && !stopped; ++i) {
            c.observe_content_token(pat24[i % 24], "loop ");
            if ((c.content_loop_guard.tokens_seen %
                 PersistentVerifyController::kContentAntiLoopCheckEvery) == 0) {
                stopped = c.content_loop_detected("");
            }
        }
        check(stopped && c.content_loop_guard.coverage_streak >= 32,
              "B-3.1a: sustained NL loop stops at the 32nd consecutive check (controller level)");
    }
    {
        PersistentVerifyController c;
        c.content_anti_loop_enabled = true;
        bool stopped = false;
        for (int i = 0; i < 3200 && !stopped; ++i) {
            c.observe_content_token(pat24[i % 24],
                                    (i == 100) ? "[TOOL_CALLS]" : "loop ");
            if ((c.content_loop_guard.tokens_seen %
                 PersistentVerifyController::kContentAntiLoopCheckEvery) == 0) {
                stopped = c.content_loop_detected("");
            }
        }
        check(!stopped && c.content_loop_guard.tool_call_active,
              "B-3.1: tool-call piece suspends the content guard for the rest of the generation");
    }
    {
        PersistentVerifyController c;
        c.content_anti_loop_enabled = true;
        for (int i = 0; i < 1024; ++i) c.observe_content_token(70000 + i, "text ");
        const std::string cue = default_persistent_tool_verify_cue();
        const std::string notice =
            "[STUDIO NOTICE: Tool budget for this turn is now reached; further tool calls are disabled. Write your complete, grounded final answer now.]";
        std::string echo;
        for (int r = 0; r < 6; ++r) { echo += cue; echo += notice; }
        check(c.content_loop_detected(echo),
              "B-3.1b: controller-level cue/notice echo prong triggers (passed text)");
    }
    {
        // B-3.1b: echo fed piece-by-piece -> the guard's own 8 KiB tail fires
        // even when the caller passes no text.
        PersistentVerifyController c;
        c.content_anti_loop_enabled = true;
        const std::string echo = build_cue_notice_echo(60);
        size_t pos = 0;
        int64_t tok = 80000;
        while (pos < echo.size() &&
               c.content_loop_guard.tokens_seen < 1400) {
            const size_t chunk = std::min<size_t>(32, echo.size() - pos);
            c.observe_content_token(tok++, echo.substr(pos, chunk));
            pos += chunk;
        }
        check(c.content_loop_guard.tokens_seen >= 1024,
              "B-3.1b: echo stream passed warm-up");
        check(c.content_loop_detected(""),
              "B-3.1b: controller-level echo stops via the guard's internal 8 KiB tail");
    }

    // --- B4 + B-3.4b: has_persistent_goal_met_marker exact rule ---
    {
        check(!has_persistent_goal_met_marker("Not yet [VERIFIED]"),
              "B4: 'Not yet [VERIFIED]' is NOT goal_met (negation guard)");
        check(!has_persistent_goal_met_marker("Not yet [GOAL_MET]"),
              "B4: 'Not yet [GOAL_MET]' is NOT goal_met (negation guard)");
        check(has_persistent_goal_met_marker("All checks passed [VERIFIED]"),
              "B4: [VERIFIED] as last token is goal_met");
        check(has_persistent_goal_met_marker("All checks passed\n[VERIFIED]\n"),
              "B4: [VERIFIED] on its own final line is goal_met");
        check(has_persistent_goal_met_marker("Done\n[GOAL_MET]"),
              "B4: [GOAL_MET] on its own final line is goal_met");
        check(has_persistent_goal_met_marker("All verified [VERIFIED].\n"),
              "B4: trailing punctuation after the marker is trimmed");
        check(has_persistent_goal_met_marker("All cases checked [verified]!\n"),
              "B4: case-insensitive marker with trailing '!' is goal_met");
        check(!has_persistent_goal_met_marker("I will emit [VERIFIED] later once done"),
              "B4: mid-sentence marker with text after it is NOT goal_met");
        check(!has_persistent_goal_met_marker(default_persistent_tool_verify_cue()),
              "B4: full tool-cue echo is NOT goal_met (marker mid-text)");
        check(!has_persistent_goal_met_marker(default_persistent_continuous_cue()),
              "B4: full continuous-cue echo is NOT goal_met (marker mid-text)");
        check(!has_persistent_goal_met_marker(""),
              "B4: empty text is NOT goal_met");

        // B-3.4b: trailing markdown wrappers are stripped
        check(has_persistent_goal_met_marker("**[VERIFIED]**"),
              "B-3.4b: bold-wrapped marker is goal_met");
        check(has_persistent_goal_met_marker("`[VERIFIED]`"),
              "B-3.4b: backtick-wrapped marker is goal_met");
        check(has_persistent_goal_met_marker("\"[VERIFIED]\""),
              "B-3.4b: quote-wrapped marker is goal_met");
        check(has_persistent_goal_met_marker("([VERIFIED])"),
              "B-3.4b: paren-wrapped marker is goal_met");
        check(has_persistent_goal_met_marker("All done _[GOAL_MET]_"),
              "B-3.4b: underscore-wrapped marker is goal_met");
        // B-3.4b: '?' is NOT stripped — a questioned marker is not a declaration
        check(!has_persistent_goal_met_marker("Is this [VERIFIED]?"),
              "B-3.4b: 'Is this [VERIFIED]?' is NOT goal_met");
        check(!has_persistent_goal_met_marker("All verified [VERIFIED]?"),
              "B-3.4b: trailing '?' after the marker is NOT goal_met");
        // B-3.4b: negation scan stops at sentence boundaries
        check(has_persistent_goal_met_marker("No open issues yet. [VERIFIED]"),
              "B-3.4b: negation in a previous sentence does not block goal_met");
        check(has_persistent_goal_met_marker("Not yet. [VERIFIED]"),
              "B-3.4b: sentence boundary scopes the negation away");
        check(has_persistent_goal_met_marker("Never closed; [VERIFIED]"),
              "B-3.4b: ';' boundary scopes the negation away");
        check(!has_persistent_goal_met_marker("Not yet [VERIFIED]"),
              "B-3.4b: same-sentence negation still blocks goal_met");
        // B4 (Opus Window #2 P2): ':' is NOT a negation boundary
        check(!has_persistent_goal_met_marker("Not yet: [VERIFIED]"),
              "B4: 'Not yet: [VERIFIED]' is NOT goal_met (':' is not a sentence boundary)");
        check(!has_persistent_goal_met_marker("Not yet: [GOAL_MET]"),
              "B4: 'Not yet: [GOAL_MET]' is NOT goal_met");
        check(!has_persistent_goal_met_marker("Never closed: [VERIFIED]"),
              "B4: 'Never closed: [VERIFIED]' is NOT goal_met (':' no longer scopes the negation away)");
        check(has_persistent_goal_met_marker("No open issues yet. [VERIFIED]"),
              "B4: 'No open issues yet. [VERIFIED]' is still goal_met ('.' boundary)");
    }

    // --- B4: cue-echo check runs BEFORE goal-met at should_intercept level ---
    {
        const std::string tool_cue = default_persistent_tool_verify_cue();
        const auto make_ctrl = [&]() {
            PersistentVerifyController c;
            c.continuous = true;
            c.has_active_tools = true;
            c.max_checks = 8;
            c.max_continuous_nudges = 6;
            c.max_tool_nudges = 3;
            c.min_headroom = 64;
            c.think_close_id = 35;
            c.cue_ids = {201, 202};
            c.cue_text = tool_cue;
            return c;
        };

        // full default tool-cue echo -> cue_echo hard stop (not goal_met)
        {
            PersistentVerifyController c = make_ctrl();
            c.observe_think_token(1000, tool_cue, 34);
            check(c.think_tail_echoes_cue(), "B4: full tool-cue echo detected");
            check(!has_persistent_goal_met_marker(c.think_tail),
                  "B4: full tool-cue echo has NO tail goal marker (marker is mid-text)");
            const bool intercepted = c.should_intercept(true, 35, 8192);
            check(!intercepted && c.disabled_for_turn && c.stop_reason == "cue_echo",
                  "B4: full default tool-cue echo -> stop_reason cue_echo (not goal_met)");
        }
        // compliant tail -> goal_met still works
        {
            PersistentVerifyController c = make_ctrl();
            c.observe_think_token(1000, "All numbers verified [VERIFIED]\n", 34);
            check(!c.should_intercept(true, 35, 8192) && c.stop_reason == "goal_met",
                  "B4: compliant trailing [VERIFIED] still reports goal_met");
        }
        // "Not yet [VERIFIED]" -> NOT goal_met -> verification continues
        {
            PersistentVerifyController c = make_ctrl();
            c.observe_think_token(1000, "Not yet [VERIFIED]", 34);
            check(c.should_intercept(true, 35, 8192),
                  "B4: 'Not yet [VERIFIED]' does not skip verification (still intercepts)");
        }
    }
}

// B-3.1a/b/c (Opus Window #1 re-audit P2) comprehensive calibration matrix:
// natural-language loops of period 33/60/100/256 and the full-notice echo
// MUST stop; every listed valid-constant-output sample MUST NOT stop.
static void test_persistent_content_guard_union_coverage_b31() {
    std::printf("[16/16] test_persistent_content_guard_union_coverage_b31\n");

    char msg[192];

    // --- MUST trigger: natural-language paragraph loops, periods 33/60/100/256 ---
    for (const int period : {33, 60, 100, 256}) {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 3200, [&](int i) {
            return std::make_pair(static_cast<int64_t>(11000 + (i % period)),
                                  word_piece(i % period));
        });
        std::printf("  [16/16] NL-loop period=%3d coverage=%4d lexical=%4d "
                    "stopped=%d tokens_at_stop=%d\n",
                    period, r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.tokens_at_stop);
        std::snprintf(msg, sizeof(msg),
                      "B-3.1a: NL period-%d loop union coverage >= 99%%", period);
        check(r.first_check_coverage >= 990, msg);
        std::snprintf(msg, sizeof(msg),
                      "B-3.1c: NL period-%d loop lexical density >= 0.30", period);
        check(r.first_check_lexical >=
                  PersistentContentLoopGuard::kMinLexicalPermille, msg);
        std::snprintf(msg, sizeof(msg),
                      "B-3.1a: NL period-%d loop stops after 32 sustained checks",
                      period);
        check(r.stopped && g.coverage_streak >= 32, msg);
    }

    // --- MUST NOT trigger: zero matrices (digit pieces -> lexical gate) ---
    // row = 8 cells x 3 tokens ("|", "0", " ") + "|" + "\n" = 26 tokens
    const int64_t kZeroRow[26] = {
        7002, 7001, 7003, 7002, 7001, 7003, 7002, 7001, 7003,
        7002, 7001, 7003, 7002, 7001, 7003, 7002, 7001, 7003,
        7002, 7001, 7003, 7002, 7001, 7003, 7002, 7004,
    };
    {
        // finding sample: 60x8 zero matrix (~1560 tokens)
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 60 * 26, [&](int i) {
            return std::make_pair(kZeroRow[i % 26], digit_piece(i));
        });
        std::printf("  [16/16] zero-matrix 60x8   coverage=%4d lexical=%4d "
                    "stopped=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0);
        check(!r.stopped, "B-3.1c: 60x8 zero matrix does NOT trigger");
    }
    {
        // extended 120x8 (3120 tokens, 33 warm checks): proves the lexical
        // gate is load-bearing — union coverage saturates and the streak
        // would reach 32 without it.
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 120 * 26, [&](int i) {
            return std::make_pair(kZeroRow[i % 26], digit_piece(i));
        });
        std::printf("  [16/16] zero-matrix 120x8  coverage=%4d lexical=%4d "
                    "stopped=%d warm_checks=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.warm_checks_run);
        check(r.first_check_coverage >= 990,
              "B-3.1a: extended zero-matrix union coverage saturates");
        check(r.warm_checks_run >= 32,
              "B-3.1a: extended zero matrix sustains 32+ warm checks");
        check(!r.stopped,
              "B-3.1c: extended zero matrix exempt via lexical gate (load-bearing)");
    }

    // --- MUST NOT trigger: 32x32 and 40x40 identity matrices ---
    for (const int dim : {32, 40}) {
        // row i = ("|","0"," ")*i + ("|","1"," ") + ("|","0"," ")*(dim-1-i)
        //       + ("|","\n")  =>  dim*3 + 2 tokens per row
        const int row_tokens = dim * 3 + 2;
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, dim * row_tokens, [&](int i) {
            const int row = i / row_tokens;
            const int pos = i % row_tokens;
            if (pos < dim * 3) {
                const int col = pos / 3;
                const int k = pos % 3;
                if (k == 0) {
                    return std::make_pair(static_cast<int64_t>(7002),
                                          std::string("|"));
                }
                if (k == 1) {
                    return (col == row)
                        ? std::make_pair(static_cast<int64_t>(7005),
                                         std::string("1 "))
                        : std::make_pair(static_cast<int64_t>(7001),
                                         std::string("0 "));
                }
                return std::make_pair(static_cast<int64_t>(7003),
                                      std::string(" "));
            }
            if (pos == dim * 3) {
                return std::make_pair(static_cast<int64_t>(7002),
                                      std::string("|"));
            }
            return std::make_pair(static_cast<int64_t>(7004),
                                  std::string("\n"));
        });
        std::printf("  [16/16] identity %dx%d     coverage=%4d lexical=%4d "
                    "stopped=%d warm_checks=%d\n",
                    dim, dim, r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.warm_checks_run);
        std::snprintf(msg, sizeof(msg),
                      "B-3.1c: %dx%d identity matrix does NOT trigger", dim, dim);
        check(!r.stopped, msg);
    }

    // --- MUST NOT trigger: identical JSON rows (lexical gate) ---
    const auto short_json_piece = [](int k) {
        switch (k) {
            case 1: return std::string("\"id\"");
            case 5: return std::string("\"v\"");
            case 3:
            case 7: return std::string("0");
            default: return std::string(",");
        }
    };
    {
        // finding sample: 80 identical short JSON rows (15 tokens/row, 1200)
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 80 * 15, [&](int i) {
            return std::make_pair(static_cast<int64_t>(600 + (i % 15)),
                                  short_json_piece(i % 15));
        });
        std::printf("  [16/16] json-rows 80x15    coverage=%4d lexical=%4d "
                    "stopped=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0);
        check(!r.stopped,
              "B-3.1c: 80 identical short JSON rows do NOT trigger");
    }
    {
        // extended 240 rows (3600 tokens, 41 warm checks): load-bearing
        // lexical-gate proof — coverage saturates (period 15), streak would
        // reach 32+, lexical ~133 permille < 300 exempts.
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 240 * 15, [&](int i) {
            return std::make_pair(static_cast<int64_t>(600 + (i % 15)),
                                  short_json_piece(i % 15));
        });
        std::printf("  [16/16] json-rows 240x15   coverage=%4d lexical=%4d "
                    "stopped=%d warm_checks=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.warm_checks_run);
        check(r.first_check_coverage >= 990,
              "B-3.1a: extended short-JSON-rows union coverage saturates");
        check(r.warm_checks_run >= 32,
              "B-3.1a: extended short JSON rows sustain 32+ warm checks");
        check(r.first_check_lexical <
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B-3.1c: short-JSON-row lexical density stays below threshold");
        check(!r.stopped,
              "B-3.1c: extended short JSON rows exempt via lexical gate (load-bearing)");
    }

    // --- MUST trigger: alternating cue + FULL Studio notice + extra sentence ---
    // B-3.1b: the guard's internal 8 KiB tail sees >= 4 fragment repeats where
    // the old 2048-byte caller tail saw < 4 (cycle ~743 bytes).
    {
        const std::string echo = build_cue_notice_echo(60);
        const std::string tail2048 =
            echo.size() > 2048 ? echo.substr(echo.size() - 2048) : echo;
        const std::string tail8192 =
            echo.size() > 8192 ? echo.substr(echo.size() - 8192) : echo;
        const int repeats2048 = count_cue_notice_fragment_repeats(tail2048);
        const int repeats8192 = count_cue_notice_fragment_repeats(tail8192);
        std::printf("  [16/16] full-notice echo cycle=%zuB repeats@2048=%d "
                    "repeats@8192=%d\n",
                    echo.size() / 60, repeats2048, repeats8192);
        check(repeats2048 < 4,
              "B-3.1b: old 2048-byte tail sees < 4 repeats (would never stop)");
        check(repeats8192 >= 4,
              "B-3.1b: 8 KiB tail sees >= 4 repeats of the full notice echo");

        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 1400, [&](int i) {
            const size_t pos = (static_cast<size_t>(i) * 32) % echo.size();
            return std::make_pair(static_cast<int64_t>(80000 + i),
                                  echo.substr(pos, 32));
        });
        std::printf("  [16/16] full-notice echo   stopped=%d tokens_at_stop=%d "
                    "tail_bytes=%zu\n",
                    r.stopped ? 1 : 0, r.tokens_at_stop, g.cue_notice_tail.size());
        check(r.stopped,
              "B-3.1b: full-notice + extra-sentence echo MUST trigger via internal tail");
        check(g.cue_notice_tail.size() <=
                  PersistentContentLoopGuard::kCueNoticeTailCap,
              "B-3.1b: internal cue/notice tail stays bounded at 8 KiB");
    }
}

// B3 (Opus Window #2 P2) + Audit2b re-audit P1 (raw-token-id repeat
// detection): Unicode letter counting (Cyrillic/CJK/Hangul/kana/Latin-1
// paragraph loops still cut), the documented behavior for identical JSON rows
// with alphabetic keys (>= 300‰ letter ratio satisfies both thresholds and
// stops after the sustained window), and the REVERTED digit-run normalization:
// repeat detection uses raw token ids, so digit-varying periodic content
// (counter loops, 400 distinct SQL inserts, 400 training log lines, sentences
// with varying figures, JSON records with varying numbers) MUST NOT be cut —
// a missed counter loop is acceptable, a false cut of valid output is not.
static void test_persistent_content_guard_b3_window2_p2() {
    std::printf("[17/17] test_persistent_content_guard_b3_window2_p2\n");

    int64_t pat24[24];
    for (int i = 0; i < 24; ++i) pat24[i] = 500 + i; // 24 distinct token ids

    // (1) Counter loop (Audit2b re-audit P1): periodic 12-token paragraph whose
    //     only variation is an incrementing counter. Repeat detection uses RAW
    //     token ids, so the counter pieces keep all-distinct ids, no 24-gram
    //     ever repeats, union coverage stays ~0 and the loop MUST NOT be cut
    //     (it runs to max_tokens; a missed counter loop is acceptable, a false
    //     cut of valid output is not). The lexical gate does NOT exempt this
    //     stream (word pieces keep lexical >= 300‰) — the raw-id coverage gate
    //     is what protects it.
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 3200, [&](int i) {
            const int k = i % 12;
            const int cycle = i / 12;
            if (k == 11) {
                return std::make_pair(static_cast<int64_t>(50000 + cycle),
                                      std::string(" ") + std::to_string(cycle) + " ");
            }
            return std::make_pair(static_cast<int64_t>(31000 + k), word_piece(k));
        });
        std::printf("  [17/17] counter-loop  coverage=%4d lexical=%4d stopped=%d warm_checks=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.warm_checks_run);
        check(r.first_check_coverage < 990,
              "Audit2b P1: counter loop raw ids keep union coverage low (no 24-gram repeats)");
        check(r.first_check_lexical >=
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "Audit2b P1: counter loop lexical density >= threshold (lexical gate NOT the protector)");
        check(r.warm_checks_run >= 32,
              "Audit2b P1: counter loop sustains 32+ warm checks");
        check(!r.stopped,
              "Audit2b P1: counter loop with incrementing numbers is NOT cut (runs to max_tokens)");
    }

    // (2) Non-ASCII paragraph loops: the same repeating 24-token id loop as the
    //     NL control, but every piece is Cyrillic / CJK / Hangul / kana /
    //     Latin-1 text. Pre-fix the lexical metric counted ASCII letters only
    //     -> lexical 0 -> exempt forever; with Unicode letter counting these
    //     loops MUST stop. (UTF-8 byte escapes; every \xXX is followed by a
    //     non-hex-digit character.)
    {
        const std::vector<std::string> cyr = {
            "\xD1\x81\xD0\xBB\xD0\xBE\xD0\xB2\xD0\xBE ",             // слово
            "\xD0\xBF\xD1\x80\xD0\xBE\xD0\xB2\xD0\xB5\xD1\x80\xD0\xBA\xD0\xB0 ", // проверка
            "\xD1\x82\xD0\xB5\xD0\xBA\xD1\x81\xD1\x82 ",             // текст
            "\xD0\xBE\xD1\x88\xD0\xB8\xD0\xB1\xD0\xBA\xD0\xB0 ",     // ошибка
        };
        const std::vector<std::string> cjk = {
            "\xE6\xB1\x89\xE5\xAD\x97 ", // 汉字
            "\xE6\xB5\x8B\xE8\xAF\x95 ", // 测试
            "\xE6\x97\xA5\xE6\x9C\xAC ", // 日本
            "\xE4\xB8\xAD\xE6\x96\x87 ", // 中文
        };
        const std::vector<std::string> hangul = {
            "\xED\x95\x9C\xEA\xB8\x80 ", // 한글
            "\xEC\x95\x88\xEB\x85\x95 ", // 안녕
        };
        const std::vector<std::string> kana = {
            "\xE3\x81\x82\xE3\x81\x84\xE3\x81\x86 ", // あいう
            "\xE3\x82\xA2\xE3\x82\xA4\xE3\x82\xA6 ", // アイウ
        };
        const std::vector<std::string> latin1 = {
            "caf\xC3\xA9 ",  // café
            "na\xC3\xAFve ", // naïve
        };
        const auto run_sample = [&](const char* name,
                                    const std::vector<std::string>& words) {
            PersistentContentLoopGuard g;
            const auto r = run_content_stream(g, 3200, [&](int i) {
                return std::make_pair(pat24[i % 24],
                                      words[size_t(i % 24) % words.size()]);
            });
            std::printf("  [17/17] %-8s coverage=%4d lexical=%4d stopped=%d\n",
                        name, r.first_check_coverage, r.first_check_lexical,
                        r.stopped ? 1 : 0);
            char msg[128];
            std::snprintf(msg, sizeof(msg),
                          "B3: %s loop union coverage saturates", name);
            check(r.first_check_coverage >= 990, msg);
            std::snprintf(msg, sizeof(msg),
                          "B3: %s loop lexical density >= 300‰ (Unicode letters)", name);
            check(r.first_check_lexical >=
                      PersistentContentLoopGuard::kMinLexicalPermille, msg);
            std::snprintf(msg, sizeof(msg),
                          "B3: %s repeated paragraph loop stops after 32 sustained checks", name);
            check(r.stopped && g.coverage_streak >= 32, msg);
        };
        run_sample("cyrillic", cyr);
        run_sample("cjk", cjk);
        run_sample("hangul", hangul);
        run_sample("kana", kana);
        run_sample("latin1", latin1);
    }

    // (3) Negative control: non-letter Unicode pieces (em dash U+2014, CJK full
    //     stop U+3002) must NOT count as alphabetic — the lexical gate stays
    //     load-bearing for non-ASCII text too.
    {
        PersistentContentLoopGuard g;
        const std::string punct[2] = { "\xE2\x80\x94 ", "\xE3\x80\x82 " }; // — 。
        const auto r = run_content_stream(g, 3200, [&](int i) {
            return std::make_pair(pat24[i % 24], punct[size_t(i % 2)]);
        });
        check(r.first_check_coverage >= 990,
              "B3: Unicode punctuation loop coverage saturates");
        check(r.first_check_lexical <
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B3: Unicode punctuation is NOT counted as letters (lexical stays low)");
        check(r.warm_checks_run >= 32,
              "B3: Unicode punctuation loop sustains 32+ warm checks");
        check(!r.stopped,
              "B3: Unicode punctuation loop does NOT trigger (lexical gate)");
    }

    // (4) B3.3 documented behavior: identical JSON rows whose alphabetic-key
    //     ratio reaches >= 300‰ satisfy BOTH thresholds and DO stop after the
    //     sustained window. (The old "JSON rows are exempt" comment was only
    //     true for below-threshold lexical ratios — the MUST-NOT-trigger JSON
    //     samples in test_persistent_content_guard_union_coverage_b31 stay
    //     green because their letter ratio stays below 300‰.)
    {
        // row = 10 tokens: 4 alphabetic key pieces (400‰) + punctuation/digits
        PersistentContentLoopGuard g;
        const auto row_piece = [](int k) {
            if (k <= 3) return std::string("\"key\"");
            if (k == 4) return std::string(":");
            if (k == 5 || k == 6) return std::string("0");
            return std::string(",");
        };
        const auto r = run_content_stream(g, 3200, [&](int i) {
            return std::make_pair(static_cast<int64_t>(600 + (i % 10)),
                                  row_piece(i % 10));
        });
        std::printf("  [17/17] json-alpha  coverage=%4d lexical=%4d stopped=%d\n",
                    r.first_check_coverage, r.first_check_lexical, r.stopped ? 1 : 0);
        check(r.first_check_coverage >= 990,
              "B3: alphabetic-key JSON rows union coverage saturates (period 10)");
        check(r.first_check_lexical >=
                  PersistentContentLoopGuard::kMinLexicalPermille,
              "B3: alphabetic-key JSON rows lexical density >= 300‰ (4/10 key pieces)");
        check(r.stopped && g.coverage_streak >= 32,
              "B3: identical JSON rows with alphabetic keys DO stop after the sustained window (documented)");
    }

    // (5) Unit checks: Unicode letter detection. (The digit-normalization unit
    //     checks were removed together with normalized_ring_token in the
    //     Audit2b P1 revert — repeat detection uses raw token ids.)
    {
        check(piece_contains_letter("hello"), "B3: ASCII letters detected");
        check(!piece_contains_letter("123 ,.:;"),
              "B3: digits/punctuation are not letters");
        check(piece_contains_letter("\xD1\x81\xD0\xBB\xD0\xBE\xD0\xB2\xD0\xBE"),
              "B3: Cyrillic letters detected");
        check(piece_contains_letter("\xE6\xB1\x89\xE5\xAD\x97"),
              "B3: CJK letters detected");
        check(piece_contains_letter("\xED\x95\x9C\xEA\xB8\x80"),
              "B3: Hangul letters detected");
        check(piece_contains_letter("\xE3\x81\x82"), "B3: Hiragana letters detected");
        check(piece_contains_letter("\xE3\x82\xA2"), "B3: Katakana letters detected");
        check(piece_contains_letter("caf\xC3\xA9"), "B3: Latin-1 letters detected");
        check(!piece_contains_letter("\xE2\x80\x94"), "B3: em dash is NOT a letter");
        check(!piece_contains_letter("\xE3\x80\x82"), "B3: CJK full stop is NOT a letter");
        check(!piece_contains_letter("\xFF\xFE"),
              "B3: invalid UTF-8 bytes are NOT letters");
        check(!piece_contains_letter(""), "B3: empty piece has no letters");
        check(!piece_contains_letter("\xE6\xB1"),
              "B3: truncated UTF-8 sequence is NOT a letter (no OOB read)");
    }

    // (6) Audit2b re-audit P1 regression matrix: digit-varying periodic
    //     content that the reverted digit normalization used to cut (400
    //     distinct SQL inserts ~row 125, training log lines ~row 115,
    //     sentences with varying figures ~row 176) MUST NOT be cut now.
    //     Every stream keeps lexical density >= 300‰ (letter pieces), so the
    //     LEXICAL gate does not exempt them — the raw-id coverage gate is what
    //     protects them: the varying number tokens carry globally unique ids
    //     at least every 8 tokens, so no 24-gram ever repeats and union
    //     coverage stays ~0. (Under the reverted normalization every row
    //     hashed identically -> coverage saturated -> cut; these tests fail
    //     on that code.)
    {
        const auto expect_not_cut = [](const char* name, LoopRunResult r) {
            std::printf("  [17/17] %-12s coverage=%4d lexical=%4d stopped=%d warm_checks=%d\n",
                        name, r.first_check_coverage, r.first_check_lexical,
                        r.stopped ? 1 : 0, r.warm_checks_run);
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "Audit2b P1: %s union coverage stays low (raw ids, no 24-gram repeats)", name);
            check(r.first_check_coverage < 990, msg);
            std::snprintf(msg, sizeof(msg),
                          "Audit2b P1: %s lexical >= 300‰ (lexical gate NOT the protector)", name);
            check(r.first_check_lexical >=
                      PersistentContentLoopGuard::kMinLexicalPermille, msg);
            std::snprintf(msg, sizeof(msg),
                          "Audit2b P1: %s sustains 32+ warm checks", name);
            check(r.warm_checks_run >= 32, msg);
            std::snprintf(msg, sizeof(msg),
                          "Audit2b P1: %s MUST NOT be cut", name);
            check(!r.stopped, msg);
        };

        // (6a) 400 distinct SQL inserts, 16 tokens/row; number tokens at
        //      k % 4 == 3 carry unique per-row ids (12/16 letter pieces).
        {
            static const char* kPieces[16] = {
                "INSERT ", "INTO ", "logs ", nullptr,
                "(id", "msg", "val", nullptr,
                "VALUES ", "text", "num", nullptr,
                "where ", "id=", "ok", nullptr,
            };
            PersistentContentLoopGuard g;
            const auto r = run_content_stream(g, 400 * 16, [&](int i) {
                const int row = i / 16;
                const int k = i % 16;
                if (k % 4 == 3) {
                    return std::make_pair(static_cast<int64_t>(200000 + row * 4 + k / 4),
                                          std::string(" ") + std::to_string(row * 7 + k) + " ");
                }
                return std::make_pair(static_cast<int64_t>(9100 + k),
                                      std::string(kPieces[k]));
            });
            expect_not_cut("sql-inserts", r);
        }

        // (6b) 400 training log lines, 20 tokens/row; number tokens at
        //      k % 4 == 2 carry unique per-row ids (15/20 letter pieces).
        {
            static const char* kPieces[20] = {
                "train ", "epoch ", nullptr, "step ", "loss ",
                "lr ", nullptr, "grad ", "norm ", "tok/s ",
                nullptr, "batch ", "size ", "img/s ", nullptr,
                "meter ", "top1 ", "acc ", nullptr, "done",
            };
            PersistentContentLoopGuard g;
            const auto r = run_content_stream(g, 400 * 20, [&](int i) {
                const int row = i / 20;
                const int k = i % 20;
                if (k % 4 == 2) {
                    return std::make_pair(static_cast<int64_t>(300000 + row * 5 + k / 4),
                                          std::string(" ") + std::to_string(row * 13 + k) + " ");
                }
                return std::make_pair(static_cast<int64_t>(9200 + k),
                                      std::string(kPieces[k]));
            });
            expect_not_cut("log-lines", r);
        }

        // (6c) 400 sentences with varying figures, 14 tokens/row; figure
        //      tokens at k % 4 == 3 carry unique per-row ids (11/14 letters).
        {
            static const char* kPieces[14] = {
                "The ", "revenue ", "grew ", nullptr,
                "percent ", "in ", "while ", nullptr,
                "costs ", "fell ", "and ", nullptr,
                "margin ", "stayed ",
            };
            PersistentContentLoopGuard g;
            const auto r = run_content_stream(g, 400 * 14, [&](int i) {
                const int row = i / 14;
                const int k = i % 14;
                if (k % 4 == 3) {
                    return std::make_pair(static_cast<int64_t>(400000 + row * 3 + k / 4),
                                          std::string(" ") + std::to_string(row * 5 + k) + " ");
                }
                return std::make_pair(static_cast<int64_t>(9300 + k),
                                      std::string(kPieces[k]));
            });
            expect_not_cut("figures", r);
        }

        // (6d) 400 JSON records with varying numbers, 12 tokens/row; number
        //      tokens at k in {4,8} carry unique per-row ids (4/12 letter
        //      pieces = 333‰ — above the lexical gate, as in the re-audit
        //      finding, so only the raw-id coverage gate protects them).
        {
            static const char* kPieces[12] = {
                "\"id\"", ":", " ", "\"row\"", nullptr,
                ",", "\"val\"", ":", nullptr, "\"ok\"",
                "}", "\n",
            };
            PersistentContentLoopGuard g;
            const auto r = run_content_stream(g, 400 * 12, [&](int i) {
                const int row = i / 12;
                const int k = i % 12;
                if (k == 4 || k == 8) {
                    return std::make_pair(static_cast<int64_t>(500000 + row * 2 + (k / 4 - 1)),
                                          std::string(" ") + std::to_string(row * 11 + k) + " ");
                }
                return std::make_pair(static_cast<int64_t>(9400 + k),
                                      std::string(kPieces[k]));
            });
            expect_not_cut("json-records", r);
        }
    }

    // (7) Controls — what MUST still cut after the Audit2b P1 revert:
    //     (a) a real tight natural-language paragraph loop (identical raw
    //         token ids every 24 tokens).
    {
        PersistentContentLoopGuard g;
        const auto r = run_content_stream(g, 3200, [&](int i) {
            return std::make_pair(pat24[i % 24], word_piece(i % 24));
        });
        std::printf("  [17/17] nl-tight    coverage=%4d lexical=%4d stopped=%d tokens_at_stop=%d\n",
                    r.first_check_coverage, r.first_check_lexical,
                    r.stopped ? 1 : 0, r.tokens_at_stop);
        check(r.first_check_coverage >= 990,
              "Audit2b P1: tight NL loop union coverage still saturates");
        check(r.stopped && g.coverage_streak >= 32,
              "Audit2b P1: tight NL paragraph loop still stops after 32 sustained checks");
    }
    //     (b) cue/notice echo via the guard's own bounded 8 KiB tail.
    {
        PersistentContentLoopGuard g;
        const std::string echo = build_cue_notice_echo(60);
        const auto r = run_content_stream(g, 1400, [&](int i) {
            const size_t pos = (static_cast<size_t>(i) * 32) % echo.size();
            return std::make_pair(static_cast<int64_t>(80000 + i),
                                  echo.substr(pos, 32));
        });
        std::printf("  [17/17] cue-echo    stopped=%d tokens_at_stop=%d\n",
                    r.stopped ? 1 : 0, r.tokens_at_stop);
        check(r.stopped,
              "Audit2b P1: cue/notice echo still hard-stops via the internal 8 KiB tail");
    }
}

static void test_turn_gate_srpt() {
    using hf::nemochonk::BatchCoalesceJob;
    using hf::nemochonk::BatchCohortRegistry;
    using hf::nemochonk::PriorityTurnGate;
    using hf::nemochonk::RequestPriority;
    using hf::nemochonk::cohort_srpt_work_hint;
    const auto kNoAging = std::chrono::milliseconds(60000);

    auto run_order = [&](int srpt, std::chrono::milliseconds aging, const std::vector<uint32_t>& hints) {
        PriorityTurnGate gate(/*anti_starvation_limit=*/0, kNoAging, srpt, aging);
        auto holder = gate.acquire(RequestPriority::Normal);
        std::vector<std::thread> threads;
        std::vector<int> order;
        std::mutex order_mtx;
        for (size_t i = 0; i < hints.size(); ++i) {
            threads.emplace_back([&, i] {
                auto lease = gate.acquire(RequestPriority::Normal, nullptr, 5, false, nullptr, hints[i]);
                std::lock_guard<std::mutex> lk(order_mtx);
                order.push_back(static_cast<int>(i));
                lease.release();
            });
            while (gate.queue_counts().total() < i + 1)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        holder.release();
        for (auto& t : threads) t.join();
        return order;
    };

    check(run_order(1, kNoAging, {90000u, 3000u, 20000u}) == std::vector<int>{1, 2, 0},
          "SRPT: shortest remaining prefill first");
    check(run_order(0, kNoAging, {90000u, 3000u, 20000u}) == std::vector<int>{0, 1, 2},
          "SRPT off: strict FIFO");
    check(run_order(1, kNoAging, {90000u, 0u, 3000u}) == std::vector<int>{0, 1, 2},
          "unknown work hint falls back to FIFO");
    check(run_order(1, kNoAging, {3000u, 3000u, 90000u}) == std::vector<int>{0, 1, 2},
          "equal hints tie-break by arrival");

    {
        PriorityTurnGate gate(0, kNoAging, 1, std::chrono::milliseconds(40));
        auto holder = gate.acquire(RequestPriority::Normal);
        std::vector<int> order;
        std::mutex m;
        std::thread long_first([&] {
            auto l = gate.acquire(RequestPriority::Normal, nullptr, 5, false, nullptr, 900000u);
            std::lock_guard<std::mutex> lk(m); order.push_back(0); l.release(); });
        while (gate.queue_counts().total() < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        std::thread short_second([&] {
            auto l = gate.acquire(RequestPriority::Normal, nullptr, 5, false, nullptr, 1000u);
            std::lock_guard<std::mutex> lk(m); order.push_back(1); l.release(); });
        while (gate.queue_counts().total() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        holder.release();
        long_first.join(); short_second.join();
        check(order == std::vector<int>{0, 1}, "aged long prefill is served before a younger short one");
    }
    {
        // Astra #11 (1): independent Background aging promotes the oldest overdue waiter even when
        // a younger short Background waiter would win the SRPT pick.
        PriorityTurnGate gate(0, std::chrono::milliseconds(40), 1, kNoAging);
        auto holder = gate.acquire(RequestPriority::High);
        std::vector<int> order;
        std::mutex m;
        std::thread bg_old_long([&] {
            auto l = gate.acquire(RequestPriority::Background, nullptr, 5, false, nullptr, 900000u);
            std::lock_guard<std::mutex> lk(m); order.push_back(0); l.release(); });
        while (gate.queue_counts().background < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        std::thread bg_young_short([&] {
            auto l = gate.acquire(RequestPriority::Background, nullptr, 5, false, nullptr, 1000u);
            std::lock_guard<std::mutex> lk(m); order.push_back(1); l.release(); });
        while (gate.queue_counts().background < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        holder.release();
        bg_old_long.join(); bg_young_short.join();
        check(order == std::vector<int>{0, 1},
              "Astra #11: overdue Background waiter promotes ahead of younger short Background waiter");
    }
    {
        PriorityTurnGate gate(0, kNoAging, 1, kNoAging);
        auto holder = gate.acquire(RequestPriority::Background);
        std::vector<int> order;
        std::mutex m;
        std::thread high([&] {
            auto l = gate.acquire(RequestPriority::High, nullptr, 5, false, nullptr, 900000u);
            std::lock_guard<std::mutex> lk(m); order.push_back(2); l.release(); });
        while (gate.queue_counts().high < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::thread normal([&] {
            auto l = gate.acquire(RequestPriority::Normal, nullptr, 5, false, nullptr, 10u);
            std::lock_guard<std::mutex> lk(m); order.push_back(1); l.release(); });
        while (gate.queue_counts().normal < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        holder.release();
        high.join(); normal.join();
        check(order == std::vector<int>{2, 1}, "SRPT never crosses priority tiers");
    }
    {
        // Astra #11 (2): both orders of short solo vs four matching cohort members with aging forced
        // and a cancel issued right after grant -> single holder, all peers finish, queue empty.
        for (int cohort_first = 0; cohort_first <= 1; ++cohort_first) {
            PriorityTurnGate gate(0, kNoAging, 1, std::chrono::milliseconds(20));
            BatchCohortRegistry reg;
            std::atomic<bool> stop_flag{false};
            std::atomic<bool> solo_cancel{false};
            std::atomic<int> active_holders{0};
            std::atomic<int> max_holders{0};
            std::atomic<int> peers_done{0};
            std::atomic<bool> solo_entered{false};
            std::vector<int64_t> cohort_prompt(16000, 7);
            std::vector<BatchCoalesceJob> jobs(4);
            for (int i = 0; i < 4; ++i) {
                jobs[static_cast<size_t>(i)].rid = static_cast<uint64_t>(i + 1);
                jobs[static_cast<size_t>(i)].prompt_ids = &cohort_prompt;
            }
            bool is_leader = false;
            auto cohort = reg.join(42ULL, cohort_prompt, &jobs[0], 4, 20, is_leader);
            for (int i = 1; i < 4; ++i) {
                bool peer_leader = false;
                auto joined = reg.join(42ULL, cohort_prompt, &jobs[static_cast<size_t>(i)], 4, 20, peer_leader);
                check(joined == cohort && !peer_leader, "cohort peer joins matching open cohort");
            }
            auto members = reg.wait_and_close(cohort, 4, nullptr, stop_flag);
            const uint32_t cohort_hint = cohort_srpt_work_hint(members);
            check(cohort_hint == 16000u, "cohort SRPT hint counts shared prompt once");

            std::vector<std::thread> peer_threads;
            for (int i = 1; i < 4; ++i) {
                peer_threads.emplace_back([&, i] {
                    const bool done = reg.wait_peer(cohort, jobs[static_cast<size_t>(i)], nullptr, stop_flag);
                    if (done) peers_done.fetch_add(1, std::memory_order_relaxed);
                });
            }

            auto holder = gate.acquire(RequestPriority::Normal);
            auto record_holder = [&] {
                const int h = active_holders.fetch_add(1, std::memory_order_acq_rel) + 1;
                int prev = max_holders.load(std::memory_order_relaxed);
                while (h > prev && !max_holders.compare_exchange_weak(prev, h)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                active_holders.fetch_sub(1, std::memory_order_acq_rel);
            };
            auto start_cohort = [&] {
                return std::thread([&] {
                    auto l = gate.acquire(RequestPriority::Normal, nullptr, 2, false, nullptr, cohort_hint);
                    if (l) {
                        record_holder();
                        reg.complete(cohort, nullptr);
                        peers_done.fetch_add(1, std::memory_order_relaxed);
                        l.release();
                    }
                });
            };
            auto start_solo = [&] {
                return std::thread([&] {
                    auto l = gate.acquire(RequestPriority::Normal,
                                          [&]() { return solo_cancel.load(std::memory_order_acquire); },
                                          2, false, nullptr, 2000u);
                    if (l) {
                        solo_entered.store(true, std::memory_order_release);
                        solo_cancel.store(true, std::memory_order_release);
                        record_holder();
                        l.release();
                    }
                });
            };

            std::thread first_t = cohort_first ? start_cohort() : start_solo();
            while (gate.queue_counts().total() < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(35)); // force aging
            std::thread second_t = cohort_first ? start_solo() : start_cohort();
            while (gate.queue_counts().total() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));

            holder.release();
            first_t.join();
            second_t.join();
            for (auto& pt : peer_threads) pt.join();

            check(max_holders.load() == 1, "cohort vs solo maintains single active turn-gate holder");
            check(peers_done.load() == 4, "all 4 cohort members complete after grant");
            check(solo_entered.load(), "solo acquires turn gate cleanly before post-grant cancel");
            check(gate.queue_counts().total() == 0, "turn gate queue empty after cohort vs solo");
            check(reg.open_cohorts() == 0, "cohort registry empty after completion");
        }
    }
    {
        // Astra #11 (4): cohort leader with nullptr prompt_ids yields hint 0 (FIFO fallback).
        BatchCoalesceJob null_job;
        null_job.prompt_ids = nullptr;
        std::vector<BatchCoalesceJob*> empty_members;
        std::vector<BatchCoalesceJob*> null_members{&null_job};
        check(cohort_srpt_work_hint(empty_members) == 0u, "empty cohort yields hint 0");
        check(cohort_srpt_work_hint(null_members) == 0u, "null prompt_ids cohort leader yields hint 0");
        check(run_order(1, kNoAging, {90000u, cohort_srpt_work_hint(null_members), 3000u}) ==
                  std::vector<int>{0, 1, 2},
              "null cohort hint 0 falls back to FIFO");
    }

    hf::env::unset("NEFON_NO_PREFILL_SRPT");
    hf::env::unset("NEFON_SRPT_AGING_MS");
    check(PriorityTurnGate::prefill_srpt_env_enabled(), "SRPT on unless NEFON_NO_PREFILL_SRPT is set");
    check(PriorityTurnGate::srpt_aging_env_ms() == 2000, "NEFON_SRPT_AGING_MS defaults to 2000");
    {
        PriorityTurnGate default_gate;
        const auto pol = default_gate.srpt_policy();
        check(pol.prefill_srpt && pol.srpt_aging_ms == 2000, "srpt_policy reports default enabled/2000ms");
    }
    hf::env::set("NEFON_NO_PREFILL_SRPT", "1");
    check(!PriorityTurnGate::prefill_srpt_env_enabled(), "NEFON_NO_PREFILL_SRPT=1 disables SRPT");
    hf::env::set("NEFON_SRPT_AGING_MS", "0");
    check(PriorityTurnGate::srpt_aging_env_ms() == 0, "NEFON_SRPT_AGING_MS=0 accepted");
    hf::env::set("NEFON_SRPT_AGING_MS", "-5");
    check(PriorityTurnGate::srpt_aging_env_ms() == 2000, "negative NEFON_SRPT_AGING_MS falls back to 2000");
    hf::env::set("NEFON_SRPT_AGING_MS", "9999999");
    check(PriorityTurnGate::srpt_aging_env_ms() == 600000, "NEFON_SRPT_AGING_MS clamps to 600000");
    hf::env::unset("NEFON_NO_PREFILL_SRPT");
    hf::env::unset("NEFON_SRPT_AGING_MS");

    hf::nemochonk::ServerQueueSnapshot qsnap;
    qsnap.prefill_srpt = false;
    qsnap.srpt_aging_ms = 500;
    const auto qj = hf::nemochonk::build_queue_snapshot_json(qsnap);
    check(qj.contains("prefill_srpt") && qj["prefill_srpt"] == false &&
              qj.contains("srpt_aging_ms") && qj["srpt_aging_ms"] == 500,
          "/api/queue snapshot emits prefill_srpt and srpt_aging_ms");
}

static void test_background_chunk_yield() {
    using hf::nemochonk::NemoChonkHttpServer;
    using hf::nemochonk::RequestPriority;
    check(!NemoChonkHttpServer::should_yield_prefill(false, 0, false), "no yield when nothing waits");
    check(NemoChonkHttpServer::should_yield_prefill(true, 0, false), "stop requested yields");
    check(NemoChonkHttpServer::should_yield_prefill(false, 1, false), "a waiting real request yields");
    check(NemoChonkHttpServer::should_yield_prefill(false, 0, true), "closed connection yields");
    check(NemoChonkHttpServer::should_preempt_warm(false, 2, false), "warm helper keeps its contract");
    // Astra #11 (3): generate predicate uses gate preempt flag, never waiting_real_requests_.
    check(NemoChonkHttpServer::should_yield_generate(false, true, false), "generate yields on gate_preempted");
    check(!NemoChonkHttpServer::should_yield_generate(false, false, false), "generate does not yield when idle");
    check(NemoChonkHttpServer::should_yield_generate(true, false, false), "generate yields on stop_requested");
    check(NemoChonkHttpServer::should_yield_generate(false, false, true), "generate yields on conn_closed");
    hf::env::unset("NEFON_BG_CHUNK_YIELD");
    check(!NemoChonkHttpServer::prefill_boundary_cancel_only(RequestPriority::High), "High cancels mid-chunk");
    check(!NemoChonkHttpServer::prefill_boundary_cancel_only(RequestPriority::Normal), "Normal cancels mid-chunk");
    check(NemoChonkHttpServer::prefill_boundary_cancel_only(RequestPriority::Background), "Background yields at boundaries");
    hf::env::set("NEFON_BG_CHUNK_YIELD", "0");
    check(!NemoChonkHttpServer::prefill_boundary_cancel_only(RequestPriority::Background), "NEFON_BG_CHUNK_YIELD=0 restores mid-chunk");
    hf::env::unset("NEFON_BG_CHUNK_YIELD");
}

// ---------------------------------------------------------------------------
// Wave-48B: SlotMailbox + HeteroBatchScheduler pure-CPU state machines
// ---------------------------------------------------------------------------
static void test_hetero_slot_mailbox_and_scheduler() {
    using hf::nemochonk::HeteroBatchScheduler;
    using hf::nemochonk::HeteroFinishInfo;
    using hf::nemochonk::HeteroTokenEvent;
    using hf::nemochonk::RequestPriority;
    using hf::nemochonk::SlotMailbox;
    using hf::nemochonk::TokenLogprobEntry;
    using Clock = std::chrono::steady_clock;

    // Env parser: explicit values keep this independent of the ambient env.
    check(hf::nemochonk::parse_hetero_batch_runner_env("1"), "hetero flag parses 1");
    check(hf::nemochonk::parse_hetero_batch_runner_env("true"), "hetero flag parses true");
    check(hf::nemochonk::parse_hetero_batch_runner_env("ON"), "hetero flag parses ON case-insensitively");
    check(!hf::nemochonk::parse_hetero_batch_runner_env("0"), "hetero flag rejects 0");
    check(!hf::nemochonk::parse_hetero_batch_runner_env(""), "hetero flag rejects empty string");
    check(!hf::nemochonk::parse_hetero_batch_runner_env("off"), "hetero flag rejects off");

    // Opt-in contract: unset => off; the value is read through hf::env.
    hf::env::unset("NEFON_HETERO_BATCH_RUNNER");
    check(!hf::nemochonk::parse_hetero_batch_runner_env(), "hetero flag defaults to off when unset");
    hf::env::set("NEFON_HETERO_BATCH_RUNNER", "1");
    check(hf::nemochonk::parse_hetero_batch_runner_env(), "hetero flag turns on via NEFON_HETERO_BATCH_RUNNER=1");
    hf::env::set("NEFON_HETERO_BATCH_RUNNER", "0");
    check(!hf::nemochonk::parse_hetero_batch_runner_env(), "hetero flag stays off for NEFON_HETERO_BATCH_RUNNER=0");
    hf::env::unset("NEFON_HETERO_BATCH_RUNNER");

    // 1. SlotMailbox: FIFO ordering, monotonic seq, logprob payload preserved.
    {
        SlotMailbox mb(8, 2);
        auto lp0 = std::make_shared<TokenLogprobEntry>();
        lp0->token_id = 101;
        lp0->logprob = -0.25;
        check(mb.try_push(101, lp0), "mailbox push 101");
        check(mb.try_push(102), "mailbox push 102");
        check(mb.try_push(103), "mailbox push 103");
        check(mb.size() == 3 && !mb.full(), "mailbox size 3 not full");
        HeteroTokenEvent ev;
        check(mb.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Event &&
                  ev.token_id == 101 && ev.seq == 1 && ev.logprob && ev.logprob->token_id == 101,
              "mailbox first event FIFO with seq=1 and logprob");
        check(mb.try_pop(ev) && ev.token_id == 102 && ev.seq == 2, "mailbox second event FIFO seq=2");
        check(mb.try_pop(ev) && ev.token_id == 103 && ev.seq == 3, "mailbox third event FIFO seq=3");
        check(mb.size() == 0 && mb.pushed() == 3, "mailbox drained with 3 pushed");
    }

    // 2. SlotMailbox: bounded backpressure + resume watermark hysteresis.
    {
        SlotMailbox mb(4, 2);
        for (int i = 0; i < 4; ++i) check(mb.try_push(200 + i), "mailbox fills to capacity 4");
        check(mb.full() && !mb.try_push(204), "mailbox full rejects extra push without blocking");
        HeteroTokenEvent ev;
        check(mb.try_pop(ev) && ev.token_id == 200, "mailbox pop 200");
        check(mb.size() == 3 && !mb.can_resume(), "size 3 above watermark 2 -> no resume");
        check(mb.try_pop(ev) && ev.token_id == 201, "mailbox pop 201");
        check(mb.size() == 2 && mb.can_resume(), "size 2 at watermark -> resume");
        check(mb.try_push(204), "mailbox accepts after drain");
        check(mb.try_pop(ev) && ev.token_id == 202 &&
                  mb.try_pop(ev) && ev.token_id == 203 &&
                  mb.try_pop(ev) && ev.token_id == 204,
              "mailbox ordering preserved after backpressure resume");
    }

    // 3. SlotMailbox: terminal finish drains queued events in order, then Finished.
    //    Push after finish is rejected; finish info carries batch stats.
    {
        SlotMailbox mb(4, 2);
        check(mb.try_push(301) && mb.try_push(302), "mailbox terminal test pushes");
        HeteroFinishInfo fi;
        fi.finish_reason = "length";
        fi.batch_size = 3;
        fi.batch_steps = 17;
        fi.decode_ms = 12.5;
        mb.set_finished(fi);
        check(mb.finished(), "mailbox reports finished");
        check(!mb.try_push(303), "mailbox rejects push after finish");
        HeteroTokenEvent ev;
        check(mb.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Event &&
                  ev.token_id == 301,
              "mailbox finished still yields queued event 1");
        check(mb.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Event &&
                  ev.token_id == 302,
              "mailbox finished still yields queued event 2");
        check(mb.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Finished,
              "mailbox empty+finished reports Finished");
        const auto got = mb.finish_info();
        check(got.finish_reason == "length" && got.batch_size == 3 &&
                  got.batch_steps == 17 && std::fabs(got.decode_ms - 12.5) < 1e-9,
              "mailbox finish info preserved");
    }

    // 4. SlotMailbox: mid-stream abort isolates one slot; peers keep working.
    {
        SlotMailbox a(4, 2);
        SlotMailbox b(4, 2);
        check(a.try_push(401) && b.try_push(501), "abort isolation initial pushes");
        a.request_abort();
        check(a.abort_requested() && !b.abort_requested(), "abort only marks mailbox a");
        HeteroTokenEvent ev;
        check(a.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Aborted,
              "aborted mailbox wait reports Aborted");
        check(!a.try_push(402), "aborted mailbox rejects new pushes");
        check(b.wait_pop_for(ev, std::chrono::milliseconds(0)) == SlotMailbox::WaitStatus::Event &&
                  ev.token_id == 501,
              "peer mailbox b still delivers queued token");
        check(b.try_push(502) && b.wait_pop_for(ev, std::chrono::milliseconds(0)) ==
                                      SlotMailbox::WaitStatus::Event &&
                  ev.token_id == 502,
              "peer mailbox b keeps accepting and delivering after a aborts");
    }

    // 5. SlotMailbox: consumer-requested stop (stop sequence / loop guard) is
    //    distinct from client abort and rejects further producer pushes.
    {
        SlotMailbox mb(4, 2);
        mb.request_stop();
        check(mb.stop_requested() && !mb.abort_requested(), "request_stop is not client abort");
        check(!mb.try_push(601), "stop-requested mailbox rejects further tokens");
    }

    // 6. HeteroBatchScheduler: SRPT admission + staggered eviction/admission.
    {
        HeteroBatchScheduler::Options opt;
        opt.max_slots = 2;
        opt.prefill_chunk_tokens = 512;
        opt.srpt_aging_ms = 2000;
        HeteroBatchScheduler sched(opt);
        const auto t0 = Clock::now();
        (void)sched.enqueue(11, 5000, RequestPriority::Normal, t0);
        (void)sched.enqueue(12, 1000, RequestPriority::Normal, t0);
        (void)sched.enqueue(13, 3000, RequestPriority::Normal, t0);
        check(sched.pending_count() == 3 && sched.free_slot_count() == 2, "scheduler initial counts");
        const int s0 = sched.admit_next(t0);
        check(s0 == 0 && sched.slot_rid(0) == 12 && sched.slot_phase(0) ==
                                                        HeteroBatchScheduler::Phase::Prefilling,
              "scheduler SRPT admits shortest prompt (1000) into slot 0");
        const int s1 = sched.admit_next(t0);
        check(s1 == 1 && sched.slot_rid(1) == 13, "scheduler admits next shortest (3000) into slot 1");
        check(sched.admit_next(t0) == -1, "scheduler returns -1 when all slots busy");

        // 7. Chunk accounting C_pf=512: slot 0 chunks 512+488 -> decoding;
        //    while slot 1 prefills, slot 0 is available for decode steps.
        check(sched.next_prefill_slot() == 0, "SRPT prefill picks slot 0 with 1000 remaining");
        const auto c0 = sched.take_next_prefill_chunk(0);
        check(c0.slot == 0 && c0.rid == 12 && c0.start == 0 && c0.count == 512 &&
                  c0.remaining == 488,
              "slot 0 first chunk 512 start 0 remaining 488");
        check(sched.next_prefill_slot() == 0, "slot 0 still shortest after first chunk");
        const auto c1 = sched.take_next_prefill_chunk(0);
        check(c1.start == 512 && c1.count == 488 && c1.remaining == 0,
              "slot 0 second chunk 488 start 512 remaining 0");
        check(sched.prefill_complete(0), "slot 0 prefill complete");
        sched.mark_decoding(0);
        check(sched.slot_phase(0) == HeteroBatchScheduler::Phase::Decoding, "slot 0 enters Decoding");
        check(sched.next_prefill_slot() == 1, "slot 1 selected for interleaved prefill");
        const auto c2 = sched.take_next_prefill_chunk(1);
        check(c2.start == 0 && c2.count == 512 && c2.remaining == 2488,
              "slot 1 chunk 512 of 3000; 2488 remaining");
        const auto decs = sched.decoding_slots();
        check(decs.size() == 1 && decs[0] == 0,
              "slot 0 decoding while slot 1 prefills (interleaving)");

        // Evict slot 0 -> next pending (longest/oldest 5000) takes slot 0;
        // slot 1's prefilled chunk state is untouched.
        sched.finish_slot(0);
        check(sched.free_slot_count() == 1 && sched.slot_rid(1) == 13 &&
                  sched.slot_prefilled(1) == 512 && sched.slot_phase(1) ==
                                                        HeteroBatchScheduler::Phase::Prefilling,
              "evicting slot 0 leaves peer slot 1 state intact");
        const int s2 = sched.admit_next(t0);
        check(s2 == 0 && sched.slot_rid(0) == 11 && sched.pending_count() == 0,
              "freed slot 0 immediately admits pending rid 11");
        check(sched.next_prefill_slot() == 1,
              "SRPT still favors slot 1 (2488 remaining) over slot 0 (5000)");
    }

    // 8. HeteroBatchScheduler: priority tier beats SRPT, aging promotes an
    //    overdue long waiter ahead of a fresh short one.
    {
        HeteroBatchScheduler::Options opt;
        opt.max_slots = 1;
        opt.prefill_chunk_tokens = 512;
        opt.srpt_aging_ms = 5000;
        HeteroBatchScheduler prio_sched(opt);
        const auto t0 = Clock::now();
        (void)prio_sched.enqueue(21, 100, RequestPriority::Normal, t0);
        (void)prio_sched.enqueue(22, 500, RequestPriority::High, t0);
        (void)prio_sched.enqueue(23, 50, RequestPriority::Normal, t0);
        check(prio_sched.admit_next(t0) == 0 && prio_sched.slot_rid(0) == 22,
              "High priority wins over shorter Normal prompts");
        prio_sched.finish_slot(0);
        check(prio_sched.admit_next(t0) == 0 && prio_sched.slot_rid(0) == 23,
              "within Normal tier SRPT picks shortest (50 before 100)");
        prio_sched.finish_slot(0);

        HeteroBatchScheduler age_sched(opt);
        const auto ta = Clock::now();
        (void)age_sched.enqueue(31, 10000, RequestPriority::Normal, ta);
        const auto tb = ta + std::chrono::seconds(6);
        (void)age_sched.enqueue(32, 100, RequestPriority::Normal, tb);
        check(age_sched.admit_next(tb) == 0 && age_sched.slot_rid(0) == 31,
              "aged long waiter (6s > 5s) is promoted before fresh short waiter");
    }

    // 9. Pause/resume reflects mailbox backpressure in the scheduler.
    {
        HeteroBatchScheduler::Options opt;
        opt.max_slots = 2;
        opt.prefill_chunk_tokens = 512;
        HeteroBatchScheduler sched(opt);
        const auto t0 = Clock::now();
        (void)sched.enqueue(41, 64, RequestPriority::Normal, t0);
        const int slot = sched.admit_next(t0);
        check(slot == 0, "backpressure test admits slot 0");
        sched.complete_prefill(slot);
        sched.mark_decoding(slot);
        check(sched.decoding_slots().size() == 1, "slot 0 initially decodable");
        sched.pause_slot(slot);
        check(sched.slot_phase(slot) == HeteroBatchScheduler::Phase::Paused &&
                  sched.decoding_slots().empty(),
              "paused slot is excluded from decode step");
        sched.resume_slot(slot);
        check(sched.slot_phase(slot) == HeteroBatchScheduler::Phase::Decoding &&
                  sched.decoding_slots().size() == 1,
              "resumed slot returns to decode step");
        sched.finish_slot(slot);
        check(sched.slot_phase(slot) == HeteroBatchScheduler::Phase::Free &&
                  sched.occupied_slots() == 0,
              "finish_slot frees slot for immediate reuse");
    }

    // 10. SlotMailbox: capacity/watermark clamps keep the resume watermark
    //     strictly below capacity (a 1-slot mailbox can always drain + resume).
    {
        SlotMailbox tiny(0, 99);
        check(tiny.capacity() == 1 && tiny.resume_watermark() == 0 && tiny.can_resume() &&
                  tiny.try_push(1) && tiny.full() && !tiny.can_resume() && !tiny.try_push(2),
              "mailbox clamps capacity>=1 and keeps watermark below capacity");
    }

    // 11. HeteroBatchScheduler: option clamps, defaults, and total accessors.
    {
        HeteroBatchScheduler::Options opt;
        opt.max_slots = 100;
        opt.prefill_chunk_tokens = 0;
        opt.srpt_aging_ms = -5;
        HeteroBatchScheduler clamped(opt);
        check(clamped.options().max_slots == HeteroBatchScheduler::kMaxSlots &&
                  clamped.options().prefill_chunk_tokens == 1 && clamped.options().srpt_aging_ms == 0,
              "scheduler clamps max_slots/chunk/aging into range");

        HeteroBatchScheduler defaults;
        check(defaults.options().max_slots == 8 && defaults.options().prefill_chunk_tokens == 1024 &&
                  defaults.options().srpt_aging_ms == 2000 && defaults.free_slot_count() == 8 &&
                  defaults.occupied_slots() == 0 && defaults.pending_count() == 0,
              "scheduler defaults: 8 free slots, C_pf=1024, aging 2000ms");
        // Runtime (non-constant) index >= kMaxSlots exercises the accessor
        // guards without the compiler folding a dead out-of-range branch.
        volatile int oob_src = HeteroBatchScheduler::kMaxSlots + 91;
        const int oob = oob_src;
        check(defaults.slot_phase(-1) == HeteroBatchScheduler::Phase::Free &&
                  defaults.slot_phase(oob) == HeteroBatchScheduler::Phase::Free &&
                  defaults.slot_rid(oob) == 0 && defaults.slot_prompt_tokens(oob) == 0 &&
                  defaults.slot_prefilled(-1) == 0 && defaults.remaining_prefill(oob) == 0 &&
                  defaults.remaining_prefill(-1) == 0,
              "scheduler out-of-range slot accessors are safe");
        HeteroBatchScheduler::Options o3;
        o3.max_slots = 2;
        HeteroBatchScheduler two(o3);
        two.pause_slot(2);
        two.finish_slot(2);
        two.complete_prefill(2);
        check(two.slot_phase(2) == HeteroBatchScheduler::Phase::Free && two.free_slot_count() == 2 &&
                  two.slot_prompt_tokens(2) == 0 && two.take_next_prefill_chunk(2).count == 0,
              "scheduler ignores slots beyond its configured max_slots");
        const auto free_chunk = defaults.take_next_prefill_chunk(3);
        check(free_chunk.slot == 3 && free_chunk.count == 0 && free_chunk.remaining == 0 &&
                  defaults.take_next_prefill_chunk(-1).count == 0 &&
                  defaults.next_prefill_slot() == -1 && defaults.admit_next(Clock::now()) == -1,
              "scheduler prefill/admit on an idle table are no-ops");
        check(defaults.pending_jobs().empty() &&
                  defaults.slots().size() == static_cast<size_t>(HeteroBatchScheduler::kMaxSlots),
              "scheduler exposes empty pending and 8-slot views");
        defaults.complete_prefill(0);
        defaults.mark_decoding(0);
        defaults.pause_slot(0);
        defaults.resume_slot(0);
        check(defaults.slot_phase(0) == HeteroBatchScheduler::Phase::Free &&
                  defaults.decoding_slots().empty(),
              "scheduler lifecycle calls on a free slot leave it Free");

        HeteroBatchScheduler::Options o2;
        o2.max_slots = 1;
        o2.prefill_chunk_tokens = 4;
        HeteroBatchScheduler chunked(o2);
        const auto t0 = Clock::now();
        check(chunked.enqueue(77, 10, RequestPriority::Normal, t0) == 1 &&
                  chunked.pending_jobs().size() == 1 && chunked.pending_jobs()[0].rid == 77 &&
                  chunked.admit_next(t0) == 0 && chunked.slot_prompt_tokens(0) == 10 &&
                  chunked.remaining_prefill(0) == 10 && !chunked.prefill_complete(0),
              "scheduler enqueue/admit publish prompt bookkeeping");
        const auto k0 = chunked.take_next_prefill_chunk(0);
        const auto k1 = chunked.take_next_prefill_chunk(0);
        const auto k2 = chunked.take_next_prefill_chunk(0);
        check(k0.start == 0 && k0.count == 4 && k0.remaining == 6 && k1.start == 4 && k1.count == 4 &&
                  k1.remaining == 2 && k2.start == 8 && k2.count == 2 && k2.remaining == 0 &&
                  chunked.prefill_complete(0) && chunked.remaining_prefill(0) == 0 &&
                  chunked.take_next_prefill_chunk(0).count == 0,
              "scheduler chunk walk 4+4+2 covers a 10-token prompt exactly");
        chunked.mark_decoding(0);
        chunked.reset();
        check(chunked.slot_phase(0) == HeteroBatchScheduler::Phase::Free && chunked.pending_count() == 0,
              "scheduler reset clears slots and pending jobs");
    }

    // 12. SlotMailbox across threads: FIFO/seq integrity against a slow
    //     consumer, and terminal transitions wake a blocked consumer through
    //     the condition variable rather than the wait timeout.
    {
        SlotMailbox mb(16, 4);
        constexpr int kN = 20000;
        std::atomic<bool> producer_gave_up{false};
        std::thread producer([&]() {
            for (int i = 0; i < kN; ++i) {
                while (!mb.try_push(i)) {
                    if (mb.abort_requested()) {
                        producer_gave_up.store(true, std::memory_order_release);
                        return;
                    }
                    std::this_thread::yield();
                }
            }
        });
        int64_t expected = 0;
        int received = 0;
        bool order_ok = true;
        bool seq_ok = true;
        uint64_t last_seq = 0;
        const auto deadline = Clock::now() + std::chrono::seconds(30);
        HeteroTokenEvent ev;
        while (received < kN && Clock::now() < deadline) {
            const auto st = mb.wait_pop_for(ev, std::chrono::milliseconds(50));
            if (st == SlotMailbox::WaitStatus::Timeout) continue;
            if (st != SlotMailbox::WaitStatus::Event) {
                order_ok = false;
                break;
            }
            if (ev.token_id != expected) order_ok = false;
            if (ev.seq != last_seq + 1) seq_ok = false;
            last_seq = ev.seq;
            ++expected;
            ++received;
        }
        if (received < kN) mb.request_abort();
        producer.join();
        check(!producer_gave_up.load(std::memory_order_acquire) && order_ok && seq_ok &&
                  received == kN && mb.pushed() == static_cast<uint64_t>(kN) && mb.size() == 0,
              "mailbox cross-thread FIFO order + seq monotonicity over 20000 events");

        auto blocked_wait = [&](SlotMailbox& target, SlotMailbox::WaitStatus want,
                               const char* label, auto&& trigger) {
            std::atomic<bool> got{false};
            bool matched = false;
            std::thread consumer([&]() {
                HeteroTokenEvent e;
                matched = (target.wait_pop_for(e, std::chrono::seconds(30)) == want);
                got.store(true, std::memory_order_release);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const auto t0 = Clock::now();
            trigger();
            for (int i = 0; i < 2000 && !got.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            consumer.join();
            const double wake_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            check(got.load(std::memory_order_acquire) && matched && wake_ms < 1000.0, label);
        };
        SlotMailbox aborted_mb(4, 2);
        blocked_wait(aborted_mb, SlotMailbox::WaitStatus::Aborted,
                     "request_abort wakes a blocked consumer promptly with Aborted",
                     [&]() { aborted_mb.request_abort(); });
        SlotMailbox finished_mb(4, 2);
        blocked_wait(finished_mb, SlotMailbox::WaitStatus::Finished,
                     "set_finished wakes a blocked consumer promptly with Finished",
                     [&]() { finished_mb.set_finished(HeteroFinishInfo{}); });
        SlotMailbox fed_mb(4, 2);
        blocked_wait(fed_mb, SlotMailbox::WaitStatus::Event,
                     "try_push wakes a blocked consumer promptly with the event",
                     [&]() { (void)fed_mb.try_push(4242); });
    }
}

} // namespace

int main() {
    std::printf("Running Sprint C UX & Config CPU tests...\n");
    test_prefix_xray_and_latched_breakers();
    test_active_ctl_abort_and_close_think();
    test_sse_viewer_cap_and_clean_shutdown();
    test_runtime_config_and_one_way_readonly();
    test_daily_savings_ledger();
    test_clm_workspace_hunk_ingest();
    test_gpu_telemetry_bridge_json();
    test_web_ui_sprint_c_assertions();
    test_cached_vram_priority_and_registry();
    test_sse_10hz_coalescing();
    test_opus_signoff_regressions();
    test_persistent_loop_and_close_think_guards();
    test_session_slots_p2c_http_integration();
    test_persistent_budget_notice_cue_echo_content_guard();
    test_persistent_content_guard_window_coverage_b1_b4();
    test_persistent_content_guard_union_coverage_b31();
    test_persistent_content_guard_b3_window2_p2();
    test_turn_gate_srpt();
    test_background_chunk_yield();
    test_hetero_slot_mailbox_and_scheduler();
    std::printf("Sprint C summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
