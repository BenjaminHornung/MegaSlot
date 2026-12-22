#include "env_compat.hpp"
#include "httplib.h"
#include "live_session_monitor.hpp"
#include "nemochonk_http_server.hpp"
#include "server_helpers.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

using Clock = std::chrono::steady_clock;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// 1. Throwing cpp-httplib streaming provider caught cleanly -> server survives & returns 200 on /health.
static void test_throwing_stream_provider_survives() {
    httplib::Server svr;
    const size_t pool_n = hf::nemochonk::parse_http_thread_count();
    check(pool_n == 32, "default HTTP thread pool is 32");
    svr.new_task_queue = [pool_n] { return new httplib::ThreadPool(pool_n); };

    hf::LiveSessionMonitor mon;
    std::atomic<uint64_t> err_count{0};

    svr.Get("/health", [](const httplib::Request&, httplib::Response& r) {
        r.set_content("{\"status\":\"ok\"}", "application/json");
    });

    svr.Get("/stream", [&](const httplib::Request&, httplib::Response& r) {
        hf::LiveSessionMonitor::BeginTurnInfo info;
        info.client = "pi";
        info.endpoint = "/v1/chat/completions";
        info.prompt_tokens = 128;
        const uint64_t turn_seq = mon.begin_turn(info);
        auto guard = std::make_shared<hf::LiveSessionMonitor::TurnGuard>(&mon, turn_seq, "cancelled");
        r.set_chunked_content_provider("text/event-stream",
            [&, guard, turn_seq](size_t, httplib::DataSink& sink) mutable -> bool {
                try {
                    const std::string first = "data: {\"chunk\":1}\n\n";
                    if (!sink.write(first.data(), first.size())) {
                        sink.done();
                        return false;
                    }
                    throw std::runtime_error("simulated GPU/HIP check failure");
                } catch (const std::exception& e) {
                    err_count.fetch_add(1);
                    guard->set_reason("error");
                    (void)mon.finish_turn_if_active(turn_seq, "error");
                    if (sink.is_writable()) {
                        const std::string err_sse =
                            std::string("data: {\"error\":{\"message\":\"") + e.what() +
                            "\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
                        (void)sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                    return false;
                } catch (...) {
                    err_count.fetch_add(1);
                    guard->set_reason("error");
                    (void)mon.finish_turn_if_active(turn_seq, "error");
                    sink.done();
                    return false;
                }
            });
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for throw test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    {
        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(5);
        auto res = cli.Get("/stream");
        check(res != nullptr, "streaming request returned cleanly (process survived)");
        check(res->body.find("server_error") != std::string::npos, "SSE error frame emitted");
        check(res->body.find("[DONE]") != std::string::npos, "SSE [DONE] terminator emitted");
    }
    {
        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(5);
        auto res = cli.Get("/health");
        check(res && res->status == 200, "server still serves 200 OK on /health after stream throw");
    }
    check(err_count.load() == 1, "err_count incremented once on stream exception");
    const auto mon_j = mon.to_json(0, 0);
    check(mon_j["active"] == false, "LiveSessionMonitor turn active cleared after stream exception");
    check(mon_j["current"]["finish_reason"] == "error", "finish_reason recorded as error");

    svr.stop();
    th.join();
    std::printf("PASS: test_throwing_stream_provider_survives (pool=%zu)\n", pool_n);
}

// 2. PriorityTurnGate::acquire_for(50ms) times out cleanly even when cancel_check == nullptr.
static void test_turn_gate_acquire_for_timeout() {
    using hf::nemochonk::PriorityTurnGate;
    using hf::nemochonk::RequestPriority;

    PriorityTurnGate gate;
    auto holder = gate.acquire(RequestPriority::Normal);
    check(holder.acquired(), "holder acquired gate");

    const auto t0 = Clock::now();
    auto l_timeout = gate.acquire_for(RequestPriority::High, nullptr, 50);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    check(!l_timeout.acquired(), "acquire_for timed out while gate held");
    check(elapsed_ms >= 35.0 && elapsed_ms <= 500.0, "acquire_for timeout elapsed ~50ms (bounded)");

    // Re-check queue counts are empty (waiter cleanly removed on timeout).
    const auto qc = gate.queue_counts();
    check(qc.total() == 0, "timed-out waiter erased from queue");

    // Once holder releases, acquire_for succeeds immediately.
    holder.release();
    auto l_ok = gate.acquire_for(RequestPriority::High, nullptr, 50);
    check(l_ok.acquired(), "acquire_for succeeds immediately once gate free");
    l_ok.release();

    std::printf("PASS: test_turn_gate_acquire_for_timeout (elapsed=%.1f ms)\n", elapsed_ms);
}

// 3. 32-worker pool handles 2 simulated keep-alive UI tabs (5 conns each) + concurrent probes with 0 timeouts.
static void test_32_worker_keepalive_concurrency() {
    httplib::Server svr;
    svr.set_keep_alive_max_count(128);
    svr.new_task_queue = [] { return new httplib::ThreadPool(hf::nemochonk::parse_http_thread_count()); };

    const char* eps[5] = {"/health", "/api/stats", "/v1/clm/stats", "/api/live-session", "/v1/living-core/status"};
    for (const char* p : eps) {
        svr.Get(p, [](const httplib::Request&, httplib::Response& r) {
            r.set_content("{}", "application/json");
        });
    }
    svr.Get("/probe", [](const httplib::Request&, httplib::Response& r) {
        r.set_content("ok", "text/plain");
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for keepalive pool test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    std::atomic<bool> stop{false};
    std::vector<std::thread> tab_threads;
    std::atomic<long> poll_ok{0}, poll_bad{0};
    auto launch_tab = [&] {
        for (const char* e : eps) {
            tab_threads.emplace_back([&, e] {
                httplib::Client c("127.0.0.1", port);
                c.set_keep_alive(true);
                c.set_read_timeout(4);
                while (!stop.load(std::memory_order_relaxed)) {
                    auto r = c.Get(e);
                    if (r && r->status == 200) poll_ok.fetch_add(1);
                    else poll_bad.fetch_add(1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            });
        }
    };

    // Simulate 2 open browser tabs (10 persistent keep-alive connections).
    launch_tab();
    launch_tab();
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    double worst_ms = 0.0;
    double sum_ms = 0.0;
    int timeouts = 0;
    std::vector<std::thread> probes;
    std::mutex pmtx;
    probes.reserve(12);
    for (int i = 0; i < 12; ++i) {
        probes.emplace_back([&] {
            httplib::Client h("127.0.0.1", port);
            h.set_read_timeout(4);
            const auto a = Clock::now();
            auto r = h.Get("/probe");
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - a).count();
            std::lock_guard<std::mutex> lk(pmtx);
            if (!r || r->status != 200) ++timeouts;
            worst_ms = std::max(worst_ms, ms);
            sum_ms += ms;
        });
    }
    for (auto& pt : probes) pt.join();
    stop.store(true);
    for (auto& tt : tab_threads) tt.join();
    svr.stop();
    th.join();

    check(timeouts == 0, "0 timeouts under 2 keep-alive tabs + 12 concurrent probes on 32-worker pool");
    check(poll_bad.load() == 0, "0 failed keep-alive tab polls");
    std::printf("PASS: test_32_worker_keepalive_concurrency (worst=%.1f ms, avg=%.1f ms, timeouts=%d/12, polls_ok=%ld)\n",
                worst_ms, sum_ms / 12.0, timeouts, poll_ok.load());
}

// 4. Host rebinding + Same-Origin CORS + API key exemption for GET / and GET /ui.
static void test_security_cors_host_and_api_key_exemption() {
    using hf::nemochonk::HostOriginPolicy;
    using hf::nemochonk::is_api_key_exempt_path;

    // Unit checks on policy
    HostOriginPolicy pol = HostOriginPolicy::from_env("127.0.0.1");
    check(pol.host_allowed("127.0.0.1:4481"), "allow loopback IPv4 host");
    check(pol.host_allowed("localhost:4481"), "allow localhost host");
    check(pol.host_allowed("[::1]:4481"), "allow loopback IPv6 host");
    check(!pol.host_allowed("evil.example:4481"), "reject DNS-rebinding Host");
    check(!pol.host_allowed("127.0.0.1.evil.example:4481"), "reject lookalike rebinding Host");

    std::string echo;
    check(pol.check_origin("", echo) && echo.empty(), "absent Origin allowed with no ACAO header");
    check(pol.check_origin("http://127.0.0.1:4481", echo) && echo == "http://127.0.0.1:4481",
          "echo exact loopback IPv4 Origin");
    check(pol.check_origin("http://localhost:4481", echo) && echo == "http://localhost:4481",
          "echo exact localhost Origin");
    check(pol.check_origin("http://[::1]:4481", echo) && echo == "http://[::1]:4481",
          "echo exact IPv6 loopback Origin");
    check(!pol.check_origin("https://evil.example", echo), "reject foreign Origin");
    check(!pol.check_origin("null", echo), "reject null Origin");
    check(!pol.check_origin("http://localhost.evil.example", echo), "reject lookalike Origin");

    check(is_api_key_exempt_path("/"), "GET / exempt from API key");
    check(is_api_key_exempt_path("/ui"), "GET /ui exempt from API key");
    check(is_api_key_exempt_path("/health"), "GET /health exempt from API key");
    check(!is_api_key_exempt_path("/api/stats"), "/api/stats NOT exempt");
    check(!is_api_key_exempt_path("/v1/chat/completions"), "/v1/chat/completions NOT exempt");

    // End-to-end HTTP verification using the shared production pre-routing helper
    const std::string api_key = "test-secret-sprint-a";
    httplib::Server svr;
    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        return hf::nemochonk::apply_pre_routing_policy(req, res, pol, api_key)
            ? httplib::Server::HandlerResponse::Handled
            : httplib::Server::HandlerResponse::Unhandled;
    });
    svr.Get("/", [](const httplib::Request&, httplib::Response& r) { r.set_content("<html>ui</html>", "text/html"); });
    svr.Get("/ui", [](const httplib::Request&, httplib::Response& r) { r.set_content("<html>ui</html>", "text/html"); });
    svr.Get("/health", [](const httplib::Request&, httplib::Response& r) { r.set_content("{\"ok\":true}", "application/json"); });
    svr.Get("/api/stats", [](const httplib::Request&, httplib::Response& r) { r.set_content("{\"ok\":true}", "application/json"); });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for security test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(4);
    {
        auto r = cli.Get("/", {{"Origin", "https://evil.example"}});
        check(r && r->status == 403, "foreign Origin rejected with 403");
        check(r->body.find("MEGASLOT_ALLOWED_ORIGINS") != std::string::npos,
              "Origin 403 mentions MEGASLOT_ALLOWED_ORIGINS");
    }
    {
        auto r = cli.Get("/health", {{"Host", "rebind.evil.example:4481"}});
        check(r && r->status == 403, "DNS-rebinding Host rejected with 403");
        check(r->body.find("MEGASLOT_ALLOWED_HOSTS") != std::string::npos,
              "Host 403 mentions MEGASLOT_ALLOWED_HOSTS");
    }
    {
        auto r = cli.Get("/", {{"Origin", "http://127.0.0.1:4481"}});
        check(r && r->status == 200, "GET / returns 200 with API key active & loopback Origin");
        check(r->get_header_value("Access-Control-Allow-Origin") == "http://127.0.0.1:4481",
              "loopback Origin echoed exactly (not *)");
    }
    {
        auto r = cli.Get("/ui");
        check(r && r->status == 200, "GET /ui returns 200 without API key");
        check(r->get_header_value("Access-Control-Allow-Origin").empty(),
              "no ACAO:* emitted when Origin absent");
    }
    {
        auto r = cli.Get("/api/stats");
        check(r && r->status == 401, "GET /api/stats returns 401 without Bearer token");
    }
    {
        auto r = cli.Get("/api/stats", {{"Authorization", "Bearer " + api_key}});
        check(r && r->status == 200, "GET /api/stats returns 200 with valid Bearer token");
    }

    svr.stop();
    th.join();
    std::printf("PASS: test_security_cors_host_and_api_key_exemption\n");
}

#if !defined(_WIN32)
static std::string raw_tcp_split_smuggle(int port,
                                         const std::string& outer_headers,
                                         const std::string& inner_req,
                                         bool& out_closed_cleanly) {
    out_closed_cleanly = false;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "create raw TCP socket");

    timeval tv{};
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    check(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton 127.0.0.1");
    check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "connect raw TCP socket");

    auto send_all = [&](const std::string& data) -> bool {
        size_t sent = 0;
        while (sent < data.size()) {
            const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    };

    // Send ONLY the outer headers first so the server parses them and responds before the inner request arrives.
    check(send_all(outer_headers), "send outer headers");

    std::string resp;
    char buf[4096];
    // Read until we have at least the status line + response headers (or EOF).
    while (resp.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else {
            out_closed_cleanly = (n == 0 || errno == ECONNRESET);
            break;
        }
    }

    // Now attempt to send the smuggled inner request on the same socket.
    if (!out_closed_cleanly && !inner_req.empty()) {
        (void)send_all(inner_req);
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                resp.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || errno == ECONNRESET || errno == EPIPE) {
                out_closed_cleanly = true;
                break;
            } else {
                break;
            }
        }
    }
    ::close(fd);
    return resp;
}
#endif

// 4b. P0-1 raw TCP request-smuggling regression test against real HostOriginPolicy + apply_pre_routing_policy
//     and httplib's pre-routing 414/400/416 error returns (using split-write TCP segments).
static void test_request_smuggling_closes_socket() {
#if defined(_WIN32)
    std::printf("SKIP: test_request_smuggling_closes_socket (POSIX socket test)\n");
    return;
#else
    using hf::nemochonk::HostOriginPolicy;
    const HostOriginPolicy pol = HostOriginPolicy::from_env("127.0.0.1");
    const std::string api_key = "smuggle-guard-secret";
    std::atomic<int> smuggled_hits{0};

    httplib::Server svr;
    svr.set_keep_alive_max_count(128);
    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        return hf::nemochonk::apply_pre_routing_policy(req, res, pol, api_key)
            ? httplib::Server::HandlerResponse::Handled
            : httplib::Server::HandlerResponse::Unhandled;
    });
    svr.Post("/v1/living-core/train-start", [&](const httplib::Request&, httplib::Response& res) {
        smuggled_hits.fetch_add(1);
        res.set_content("{\"ok\":true,\"smuggled\":true}", "application/json");
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for request-smuggling test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    const std::string inner_req =
        "POST /v1/living-core/train-start HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer " + api_key + "\r\n"
        "Content-Length: 2\r\n"
        "\r\n"
        "{}";

    struct Case {
        const char* name;
        std::string outer_headers;
        const char* expect_status;
    };
    const std::string long_uri(9000, 'a');
    const std::vector<Case> cases = {
        {
            "POST foreign Origin (403)",
            "POST /x HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Origin: https://evil.example\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 403"
        },
        {
            "POST foreign Host (403)",
            "POST /x HTTP/1.1\r\n"
            "Host: evil.example\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 403"
        },
        {
            "HEAD foreign Origin with body (403)",
            "HEAD /x HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Origin: https://evil.example\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 403"
        },
        {
            "POST missing API key (401)",
            "POST /v1/living-core/train-start HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 401"
        },
        {
            "OPTIONS with Content-Length body (204)",
            "OPTIONS /v1/living-core/train-start HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Origin: http://127.0.0.1:4481\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 204"
        },
        {
            "POST oversized URI (414)",
            "POST /" + long_uri + " HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 414"
        },
        {
            "Malformed request line (400)",
            "BADREQUEST\r\n"
            "Host: 127.0.0.1\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 400"
        },
        {
            "POST invalid Range header (416)",
            "POST /x HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Range: bytes=not-a-range\r\n"
            "Connection: keep-alive\r\n"
            "Content-Length: " + std::to_string(inner_req.size()) + "\r\n"
            "\r\n",
            "HTTP/1.1 416"
        },
    };

    for (const auto& tc : cases) {
        bool closed = false;
        const std::string resp = raw_tcp_split_smuggle(port, tc.outer_headers, inner_req, closed);
        check(resp.find(tc.expect_status) == 0, tc.name);
        check(resp.find("Connection: close") != std::string::npos,
              "rejected/early-error response includes Connection: close");
        check(resp.find("Keep-Alive:") == std::string::npos,
              "no conflicting Keep-Alive header emitted");
        check(closed, "TCP socket closed before smuggled inner request can execute");
        check(resp.find("smuggled") == std::string::npos,
              "no second smuggled HTTP response emitted");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    svr.stop();
    th.join();
    check(smuggled_hits.load() == 0, "smuggled inner route executed 0 times");
    std::printf("PASS: test_request_smuggling_closes_socket (cases=%zu, smuggled_hits=0)\n", cases.size());
#endif
}

// 4c. P1-1 LAN mode (--host 0.0.0.0) IP-literal Host & true same-origin Origin validation.
static void test_lan_mode_and_same_origin() {
    using hf::nemochonk::HostOriginPolicy;

    hf::env::unset("NEFON_ALLOWED_HOSTS");
    hf::env::unset("NEFON_ALLOWED_ORIGINS");
    hf::env::unset("NEFON_ALLOW_ANY_ORIGIN");

    const HostOriginPolicy pol = HostOriginPolicy::from_env("0.0.0.0");
    check(pol.wildcard_bind, "0.0.0.0 sets wildcard_bind");
    check(pol.host_allowed("192.168.1.42:4481"), "wildcard bind allows IPv4 literal Host");
    check(pol.host_allowed("[fe80::1]:4481"), "wildcard bind allows bracketed IPv6 literal Host");

    const HostOriginPolicy pol_v6 = HostOriginPolicy::from_env("fd00::5");
    check(!pol_v6.wildcard_bind, "explicit IPv6 bind is not wildcard");
    check(pol_v6.host_allowed("[fd00::5]:4481"), "explicit IPv6 bind allows bracketed Host");
    std::string echo_v6;
    check(pol_v6.check_origin("http://[fd00::5]:4481", "[fd00::5]:4481", echo_v6) &&
              echo_v6 == "http://[fd00::5]:4481",
          "explicit IPv6 bind accepts matching same-origin Origin");
    check(pol.host_allowed("[::1]:4481"), "wildcard bind allows [::1] Host");
    check(pol.host_allowed("[::ffff:192.168.1.42]:4481"), "wildcard bind allows IPv4-mapped IPv6 Host");
    check(!pol.host_allowed("evil.example:4481"), "wildcard bind rejects unknown hostname");
    check(!pol.host_allowed("192.168.1.42.evil.example:4481"), "wildcard bind rejects IP-prefixed hostname");
    check(!pol.host_allowed("999.1.1.1:4481"), "wildcard bind rejects invalid IPv4 octet");
    check(!pol.host_allowed("192.168.1.42:abc"), "wildcard bind rejects non-numeric port");
    check(!pol.host_allowed("192.168.1.42:0"), "wildcard bind rejects port 0");

    std::string echo;
    check(pol.check_origin("http://192.168.1.42:4481", "192.168.1.42:4481", echo) &&
              echo == "http://192.168.1.42:4481",
          "same-origin LAN IPv4 accepted and echoed");
    check(pol.check_origin("http://[FE80::1]:4481", "[fe80::1]:4481", echo),
          "same-origin case-insensitive IPv6 accepted");
    check(pol.check_origin("http://192.168.1.42", "192.168.1.42:80", echo),
          "default HTTP port 80 matches omitted port");
    check(pol.check_origin("https://192.168.1.42:443", "192.168.1.42", echo),
          "default HTTPS port 443 matches omitted port");
    check(!pol.check_origin("http://192.168.1.42:9999", "192.168.1.42:4481", echo),
          "mismatched port rejected");
    check(!pol.check_origin("https://evil.example", "192.168.1.42:4481", echo),
          "foreign Origin rejected in LAN mode");
    check(!pol.check_origin("http://evil.example:4481", "evil.example:4481", echo),
          "Origin matching unvalidated foreign Host rejected");

    // End-to-end GET & POST with LAN IP Host & matching/foreign Origin
    httplib::Server svr;
    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        return hf::nemochonk::apply_pre_routing_policy(req, res, pol, "")
            ? httplib::Server::HandlerResponse::Handled
            : httplib::Server::HandlerResponse::Unhandled;
    });
    svr.Get("/api/ping", [](const httplib::Request&, httplib::Response& r) { r.set_content("ok", "text/plain"); });
    svr.Post("/api/ping", [](const httplib::Request&, httplib::Response& r) { r.set_content("ok", "text/plain"); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind ephemeral port for LAN mode test");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(4);
    {
        auto r = cli.Get("/api/ping", {{"Host", "192.168.1.42:4481"}, {"Origin", "http://192.168.1.42:4481"}});
        check(r && r->status == 200, "LAN GET with matching Host+Origin passes");
        check(r->get_header_value("Access-Control-Allow-Origin") == "http://192.168.1.42:4481",
              "LAN GET echoes matching Origin");
    }
    {
        auto r = cli.Post("/api/ping", {{"Host", "192.168.1.42:4481"}, {"Origin", "http://192.168.1.42:4481"}},
                          "{}", "application/json");
        check(r && r->status == 200, "LAN POST with matching Host+Origin passes");
    }
    {
        auto r = cli.Post("/api/ping", {{"Host", "192.168.1.42:4481"}, {"Origin", "https://evil.example"}},
                          "{}", "application/json");
        check(r && r->status == 403, "LAN POST with foreign Origin returns 403");
    }
    {
        auto r = cli.Get("/api/ping", {{"Host", "evil.example:4481"}});
        check(r && r->status == 403, "LAN GET with unknown hostname returns 403");
    }
    svr.stop();
    th.join();

    // MEGASLOT_ALLOWED_HOSTS enables custom hostname + same-origin
    hf::env::set("NEFON_ALLOWED_HOSTS", "nas.local");
    const HostOriginPolicy pol_host = HostOriginPolicy::from_env("0.0.0.0");
    check(pol_host.host_allowed("nas.local:4481"), "MEGASLOT_ALLOWED_HOSTS allows nas.local");
    check(pol_host.check_origin("http://nas.local:4481", "nas.local:4481", echo),
          "same-origin allowed for MEGASLOT_ALLOWED_HOSTS hostname");
    hf::env::unset("NEFON_ALLOWED_HOSTS");

    std::printf("PASS: test_lan_mode_and_same_origin\n");
}

// 5. LiveSessionMonitor Sprint A fixes.
static void test_live_session_monitor_sprint_a() {
    using M = hf::LiveSessionMonitor;
    auto mk = [](size_t ptok, bool follow, const char* ep = "/v1/messages") {
        M::BeginTurnInfo i;
        i.client = "pi";
        i.endpoint = ep;
        i.prompt_tokens = ptok;
        i.is_linear_followup = follow;
        i.starts_in_think = true;
        return i;
    };

    // 5a. Loop starting AFTER 16 KiB of varied reasoning triggers LOOP_WARN (alert).
    {
        M m;
        auto s = m.begin_turn(mk(20000, true));
        m.mark_prefill_done(s, 20000, 10.0, true);
        std::string varied;
        for (int i = 0; varied.size() < 17000; ++i) {
            varied += "step " + std::to_string(i * 7919) + " checks branch " + std::to_string(i * 104729) + "; ";
        }
        m.append_stream_delta(s, varied, "", varied.size() / 4, 0);
        for (int i = 0; i < 60; ++i) {
            m.append_stream_delta(s, "Wait, let me re-check the same condition again.\n", "", 10, 0);
        }
        const auto j = m.to_json(0, 20000);
        check(j["circuit_breakers"]["loop_warn"]["status"] == "alert",
              "loop after 16 KiB reasoning triggers LOOP_WARN alert");
        check(j["current"]["reasoning"].get<std::string>().size() <= M::kMaxTextBytes,
              "sliding tail window stays capped at 16 KiB");
        check(j["current"]["reasoning"].get<std::string>().find("re-check the same condition") != std::string::npos,
              "sliding tail window retains latest reasoning text");
    }

    // 5b. 120-dash C++ comment ruler / ==== / #### do NOT trigger LOOP_WARN.
    {
        M m;
        auto s = m.begin_turn(mk(20000, true));
        m.mark_prefill_done(s, 20000, 10.0, false);
        const std::string code =
            "Here is the refactored header with clear sections:\n"
            "struct Slot { int id; std::string name; };\n"
            "// " + std::string(120, '-') + "\n"
            "// " + std::string(120, '=') + "\n"
            "### " + std::string(120, '#');
        m.append_stream_delta(s, "", code, 0, 90);
        const auto j = m.to_json(0, 20090);
        check(j["circuit_breakers"]["loop_warn"]["status"] == "ok",
              "120-dash / equals / hash rulers do NOT trigger LOOP_WARN");
    }

    // 5c. since_trace filters cleanly (0 stale rows).
    {
        M m;
        auto s = m.begin_turn(mk(1000, true));
        m.mark_prefill_done(s, 0, 10.0, false);
        m.finish_turn(s, "stop", 10.0, 20.0, 10, 0, 0, 0);
        const auto j_all = m.to_json(0, 1010);
        check(!j_all["router_trace"].empty(), "initial to_json(0) returns trace rows");
        const uint64_t tr_seq = j_all["latest_trace_seq"].get<uint64_t>();
        check(tr_seq >= 1, "latest_trace_seq populated");

        const auto j_since_turn_only = m.to_json(s, 1010);
        check(j_since_turn_only["router_trace"].empty(),
              "since_seq=latest without since_trace emits 0 stale trace rows");

        const auto j_since_trace = m.to_json(s, 1010, tr_seq);
        check(j_since_trace["router_trace"].empty(),
              "since_trace=latest_trace_seq emits 0 stale trace rows");

        m.add_trace("NEW", "fresh event", "1", "ok");
        const auto j_new = m.to_json(s, 1010, tr_seq);
        check(j_new["router_trace"].size() == 1 && j_new["router_trace"][0]["tag"] == "NEW",
              "since_trace returns only newly added trace row");
    }

    // 5d. First turn 24K prompt & append-only 10K tool result do NOT trip PREFIX_BUST; real bust DOES.
    {
        M m;
        auto s1 = m.begin_turn(mk(24000, true));
        m.mark_prefill_done(s1, 0, 8000.0, true);
        check(m.to_json(0, 24000)["circuit_breakers"]["prefix_bust"]["status"] == "ok",
              "first turn 24K prompt does NOT trigger PREFIX_BUST");

        auto s2 = m.begin_turn(mk(70000, true));
        m.mark_prefill_done(s2, 60000, 3300.0, true);
        check(m.to_json(0, 70000)["circuit_breakers"]["prefix_bust"]["status"] == "ok",
              "append-only turn reusing prior prompt + large tool result does NOT trigger PREFIX_BUST");

        // Genuine bust: previous prompt was 70K, only 4K hit (66K uncached > 32768).
        auto s3 = m.begin_turn(mk(70500, true));
        m.mark_prefill_done(s3, 4000, 15000.0, true);
        check(m.to_json(0, 70500)["circuit_breakers"]["prefix_bust"]["status"] == "alert",
              "real mid-session prefix bust triggers PREFIX_BUST alert");
    }

    // 5e. CTX_ROT scales to 256K (262144).
    {
        M m;
        m.set_max_context(262144);
        check(m.to_json(0, 81920)["circuit_breakers"]["ctx_rot"]["status"] == "ok",
              "CTX_ROT ok at 81920 on 256K context");
        check(m.to_json(0, 200000)["circuit_breakers"]["ctx_rot"]["status"] == "warn",
              "CTX_ROT warn at 200000 on 256K context");
        check(m.to_json(0, 240000)["circuit_breakers"]["ctx_rot"]["status"] == "alert",
              "CTX_ROT alert at 240000 on 256K context");
    }

    // 5f. TurnGuard scope guard clears active on abort/throw.
    {
        M m;
        uint64_t seq = 0;
        {
            seq = m.begin_turn(mk(5000, true));
            M::TurnGuard g(&m, seq, "cancelled");
            check(m.to_json(0, 5000)["active"] == true, "turn active inside scope");
        }
        const auto j = m.to_json(0, 5000);
        check(j["active"] == false && j["current"]["finish_reason"] == "cancelled",
              "TurnGuard clears active=true on scope exit/abort");
    }

    // 5g. P2-4: new turns start queued; to_json prefers actively running turn over waiting queued turn.
    {
        M m;
        auto s1 = m.begin_turn(mk(20000, true));
        check(m.to_json(0, 5000)["current"]["phase"] == "queued", "new turn starts queued");
        m.mark_prefill_base(s1, 4000);
        check(m.to_json(0, 10000)["current"]["phase"] == "prefill", "mark_prefill_base transitions to prefill");
        auto s2 = m.begin_turn(mk(30000, true));
        check(s2 > s1, "second queued turn created");
        const auto j = m.to_json(0, 12000);
        check(j["current"]["seq"] == s1 && j["current"]["phase"] == "prefill",
              "to_json prefers active non-queued turn over waiting queued turn");
        m.finish_turn(s1, "stop", 50.0, 20.0, 10, 0, 0, 0);
        check(m.to_json(0, 12000)["current"]["seq"] == s2 &&
                  m.to_json(0, 12000)["current"]["phase"] == "queued",
              "falls back to queued turn once running turn completes");
    }

    // 5h. P2-5: small side call (<4096) does not mask PREFIX_BUST; map capped at 64 entries.
    {
        M m;
        auto s1 = m.begin_turn(mk(70000, true));
        m.mark_prefill_done(s1, 69000, 100.0, true);
        // Side/title call of 500 tokens on same client+endpoint must NOT overwrite prev_prompt_tokens (70K).
        auto s_small = m.begin_turn(mk(500, true));
        m.mark_prefill_done(s_small, 0, 10.0, false);
        m.finish_turn(s_small, "stop", 10.0, 10.0, 8, 0, 0, 0);
        // Genuine bust on next large turn: hit=0 with prev_prompt_tokens still 70000 -> NOT new_session!
        auto s2 = m.begin_turn(mk(70500, true));
        m.mark_prefill_done(s2, 0, 15000.0, true);
        check(m.to_json(0, 70500)["circuit_breakers"]["prefix_bust"]["status"] == "alert",
              "500-token side call does not mask 70K PREFIX_BUST");

        // Cap at 64 distinct clients: insert client0, then 64 new clients -> client0 evicted as oldest.
        M mc;
        auto mk_client = [](const std::string& c, size_t ptok) {
            M::BeginTurnInfo i;
            i.client = c;
            i.endpoint = "/v1/messages";
            i.prompt_tokens = ptok;
            i.is_linear_followup = true;
            return i;
        };
        auto c0 = mc.begin_turn(mk_client("client_0", 70000));
        mc.mark_prefill_done(c0, 0, 100.0, false);
        for (int idx = 1; idx <= 64; ++idx) {
            auto sx = mc.begin_turn(mk_client("client_" + std::to_string(idx), 50000));
            mc.mark_prefill_done(sx, 0, 100.0, false);
        }
        auto c0_again = mc.begin_turn(mk_client("client_0", 20000));
        mc.mark_prefill_done(c0_again, 0, 100.0, false);
        // Because client_0 was evicted from the 64-entry map, prev_prompt_tokens==0 -> treated as new session ("ok").
        check(mc.to_json(0, 20000)["circuit_breakers"]["prefix_bust"]["status"] == "ok" &&
                  mc.to_json(0, 20000)["circuit_breakers"]["prefix_bust"]["detail"] == "new session",
              "prev_prompt_tokens map capped at 64 entries and evicts oldest");
    }

    std::printf("PASS: test_live_session_monitor_sprint_a\n");
}

// 6. convert_anthropic_to_openai attribution header drop + preserve_thinking default true + opt-outs.
static void test_prompt_stability_and_preserve_thinking() {
    using nlohmann::json;

    // Attribution header dropped by default
    hf::env::unset("NEFON_DROP_ATTRIBUTION_HEADER");
    hf::env::unset("NEFON_ANTHROPIC_PRESERVE_THINKING");

    const json anth = {
        {"system", json::array({
            {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.181; cc_entrypoint=cli; cch=abc12;"}},
            {{"type", "text"}, {"text", "You are a concise coding assistant."}}
        })},
        {"messages", json::array({
            {{"role", "user"}, {"content", "hi"}}
        })}
    };
    json o_msgs, o_tools;
    hf::convert_anthropic_to_openai(anth, o_msgs, o_tools);
    check(o_msgs.size() == 2 && o_msgs[0]["role"] == "system", "system message preserved");
    check(o_msgs[0]["content"] == "You are a concise coding assistant.",
          "Claude Code attribution header dropped cleanly before joining");

    // Opt-out restores attribution header
    hf::env::set("NEFON_DROP_ATTRIBUTION_HEADER", "0");
    hf::convert_anthropic_to_openai(anth, o_msgs, o_tools);
    check(o_msgs[0]["content"].get<std::string>().find("x-anthropic-billing-header:") != std::string::npos,
          "MEGASLOT_DROP_ATTRIBUTION_HEADER=0 keeps attribution header");
    hf::env::unset("NEFON_DROP_ATTRIBUTION_HEADER");

    // P2-1: Flattened string system prompt strips ONLY the billing header line (and optional blank line).
    {
        const json flat_str = {
            {"system", "x-anthropic-billing-header: cc_version=2.1.181; cch=abc12;\nYou are a helpful assistant."},
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
        };
        hf::convert_anthropic_to_openai(flat_str, o_msgs, o_tools);
        check(o_msgs.size() == 2 && o_msgs[0]["role"] == "system", "flattened string system kept");
        check(o_msgs[0]["content"] == "You are a helpful assistant.",
              "flattened string billing header stripped while keeping rest of system prompt");

        const json flat_blank = {
            {"system", "x-anthropic-billing-header: cc_version=2.1.181;\r\n\r\nYou are a helpful assistant."},
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
        };
        hf::convert_anthropic_to_openai(flat_blank, o_msgs, o_tools);
        check(o_msgs[0]["content"] == "You are a helpful assistant.",
              "flattened string CRLF + blank line stripped cleanly");

        const json flat_blk = {
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.181;\n\nYou are a helpful assistant."}}
            })},
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
        };
        hf::convert_anthropic_to_openai(flat_blk, o_msgs, o_tools);
        check(o_msgs.size() == 2 && o_msgs[0]["content"] == "You are a helpful assistant.",
              "flattened array text block billing header stripped cleanly");

        const json hdr_only = {
            {"system", "x-anthropic-billing-header: cc_version=2.1.181;"},
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
        };
        hf::convert_anthropic_to_openai(hdr_only, o_msgs, o_tools);
        check(o_msgs.size() == 1 && o_msgs[0]["role"] == "user",
              "billing-header-only system string dropped completely");

        hf::env::set("NEFON_DROP_ATTRIBUTION_HEADER", "0");
        hf::convert_anthropic_to_openai(flat_str, o_msgs, o_tools);
        check(o_msgs[0]["content"].get<std::string>().find("x-anthropic-billing-header:") != std::string::npos,
              "opt-out keeps flattened string billing header");
        hf::env::unset("NEFON_DROP_ATTRIBUTION_HEADER");
    }

    // preserve_thinking defaults true on Anthropic
    auto def_opts = hf::parse_anthropic_think_opts(json::object());
    check(def_opts.preserve_thinking == true, "preserve_thinking defaults to true");

    // Explicit per-request false respected
    auto false_opts = hf::parse_anthropic_think_opts(json{{"preserve_thinking", false}});
    check(false_opts.preserve_thinking == false, "explicit preserve_thinking=false respected");

    // Env rollback switch respected
    hf::env::set("NEFON_ANTHROPIC_PRESERVE_THINKING", "0");
    auto rb_opts = hf::parse_anthropic_think_opts(json::object());
    check(rb_opts.preserve_thinking == false, "MEGASLOT_ANTHROPIC_PRESERVE_THINKING=0 restores false default");
    hf::env::unset("NEFON_ANTHROPIC_PRESERVE_THINKING");

    std::printf("PASS: test_prompt_stability_and_preserve_thinking\n");
}

// 7. web_ui.hpp v4.1 honest readouts & Sprint A JS/HTML checks.
static void test_web_ui_sprint_a_assertions() {
    const std::string_view html = hf::web_ui_html();
    check(html.find("CLAUDE_CODE_ATTRIBUTION_HEADER") != std::string_view::npos,
          "Claude settings snippet includes CLAUDE_CODE_ATTRIBUTION_HEADER");
    check(html.find("OFF (Unlim.)") != std::string_view::npos, "OFF (Unlim.) budget default present");
    check(html.find("SLOT 0 · OPSDC") != std::string_view::npos, "Slot 0 OPSDC present");
    check(html.find("set-turbo-ro") != std::string_view::npos, "honest Turbo readout chip present");
    check(html.find("set-mtp-k") != std::string_view::npos, "honest MTP_CHAIN_K readout chip present");
    check(html.find("set-kv-ro") != std::string_view::npos, "honest KV cache readout chip present");
    check(html.find("set-clm-ro") != std::string_view::npos, "honest CLM sidecar readout chip present");
    check(html.find("SAME-ORIGIN") != std::string_view::npos, "honest SAME-ORIGIN CORS chip present");
    check(html.find("s.totals.spec_verified") != std::string_view::npos, "ACCEPT % divides by spec_verified");
    check(html.find("toastHoldUntil") != std::string_view::npos, "5s toast hold present");
    check(html.find("openThinkKeys") != std::string_view::npos, "opened <details> state preserved");
    check(html.find("bindThinkSummaryHandlers") != std::string_view::npos, "summary click handler present");
    check(html.find("ontoggle=\"onThinkToggle") == std::string_view::npos, "async ontoggle handler removed");
    check(html.find("suppressThinkToggle") == std::string_view::npos, "suppressThinkToggle hack removed");
    check(html.find("ans-placeholder") != std::string_view::npos, "answer placeholder class present");
    check(html.find("word-break:break-word") != std::string_view::npos, "answer wrapping rule present");
    check(html.find("/api/slot0") != std::string_view::npos, "live Slot 0 /api/slot0 route wired");
    check(html.find("NO ADAPTER") != std::string_view::npos, "honest NO ADAPTER Slot 0 chip present");
    check(html.find("patchTurnDom") != std::string_view::npos, "in-place turn DOM patcher present");

    // Ensure fake non-wired Tab 4 switches are gone.
    check(html.find("flipToggle(this,'EVICT Planner')") == std::string_view::npos, "no fake EVICT Planner toggle");
    check(html.find("flipToggle(this,'CORS')") == std::string_view::npos, "no fake CORS toggle");
    check(html.find("flipToggle(this,'--living-core-readonly')") == std::string_view::npos, "no fake readonly toggle");
    check(html.find("flipToggle(this,'Termination State Machine')") == std::string_view::npos, "no fake termination toggle");
    check(html.find("pickSeg(this,'Turbo Mode')") == std::string_view::npos, "no fake Turbo Mode selector");
    check(html.find("pickSeg(this,'MTP_CHAIN_K')") == std::string_view::npos, "no fake MTP_CHAIN_K selector");
    check(html.find("pickSeg(this,'KV Cache')") == std::string_view::npos, "no fake KV Cache selector");
    std::printf("PASS: test_web_ui_sprint_a_assertions\n");
}

int main() {
    test_throwing_stream_provider_survives();
    test_turn_gate_acquire_for_timeout();
    test_32_worker_keepalive_concurrency();
    test_security_cors_host_and_api_key_exemption();
    test_request_smuggling_closes_socket();
    test_lan_mode_and_same_origin();
    test_live_session_monitor_sprint_a();
    test_prompt_stability_and_preserve_thinking();
    test_web_ui_sprint_a_assertions();
    std::printf("ALL sprint_a_hardening tests PASSED\n");
    return 0;
}
