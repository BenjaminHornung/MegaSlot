// test_http_listen_burst_cpu.cpp - native-linux pack / K
//
// Several agents can connect at the same moment. The kernel keeps finished handshakes in a queue until the server calls accept().
// When the queue is full, the connection request is dropped and the client repeats it one second later. httplib's default length is 5.
// Links nefon_core on purpose: the values under test are the compile definitions that every server file gets from there.
#include "httplib.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else { ++g_fail; std::printf("FAIL: %s\n", what); }
}

struct Server : httplib::Server {
    int listen_socket() const { return svr_sock_; }
};

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Opens n connections in one go, as an event loop does, and sends one request on each. Returns the slowest answer in ms, -1 on error.
static double burst(int port, int n) {
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(static_cast<uint16_t>(port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    static const char kRequest[] = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

    const int ep = epoll_create1(0);
    std::vector<int> fd(static_cast<size_t>(n)), sent(static_cast<size_t>(n), 0);
    const double t0 = now_ms();
    for (int i = 0; i < n; ++i) {
        fd[i] = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        (void)connect(fd[i], reinterpret_cast<sockaddr*>(&to), sizeof(to));
        epoll_event e{};
        e.events = EPOLLOUT;
        e.data.u32 = static_cast<uint32_t>(i);
        epoll_ctl(ep, EPOLL_CTL_ADD, fd[i], &e);
    }
    double worst = 0.0;
    int left = n;
    bool ok = true;
    while (left > 0 && ok) {
        epoll_event ev[64];
        const int k = epoll_wait(ep, ev, 64, 8000);
        if (k <= 0) ok = false;
        for (int j = 0; j < k; ++j) {
            const int i = static_cast<int>(ev[j].data.u32);
            if (!sent[i]) {
                ok = ok && write(fd[i], kRequest, sizeof(kRequest) - 1) == static_cast<ssize_t>(sizeof(kRequest) - 1);
                sent[i] = 1;
                epoll_event e{};
                e.events = EPOLLIN;
                e.data.u32 = static_cast<uint32_t>(i);
                epoll_ctl(ep, EPOLL_CTL_MOD, fd[i], &e);
            } else {
                char buf[1024];
                const ssize_t got = read(fd[i], buf, sizeof(buf));
                ok = ok && got >= 12 && std::memcmp(buf, "HTTP/1.1 200", 12) == 0;
                worst = std::max(worst, now_ms() - t0);
                epoll_ctl(ep, EPOLL_CTL_DEL, fd[i], nullptr);
                --left;
            }
        }
    }
    for (int f : fd) close(f);
    close(ep);
    return ok ? worst : -1.0;
}

int main() {
    Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(32); };
    svr.Get("/health", [](const httplib::Request&, httplib::Response& r) { r.set_content("ok", "text/plain"); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    // For a listening socket the kernel reports the length of the queue in tcpi_sacked. It is capped by net.core.somaxconn.
    tcp_info info{};
    socklen_t len = sizeof(info);
    check(getsockopt(svr.listen_socket(), IPPROTO_TCP, TCP_INFO, &info, &len) == 0, "TCP_INFO of the listening socket");
    check(info.tcpi_sacked >= 128, "the listen queue holds at least 128 connections");

    // Accepted connections inherit the option. Without it the end of a short answer can wait for a delayed ACK.
    int nodelay = 0;
    len = sizeof(nodelay);
    check(getsockopt(svr.listen_socket(), IPPROTO_TCP, TCP_NODELAY, &nodelay, &len) == 0 && nodelay != 0, "TCP_NODELAY is set");

    double worst = 0.0;
    for (int round = 0; round < 20; ++round) {
        const double ms = burst(port, 32);
        check(ms >= 0.0, "all 32 requests of a burst are answered");
        check(ms < 500.0, "no request of a burst waits for a repeated connection request");
        worst = std::max(worst, ms);
    }
    svr.stop();
    th.join();
    std::printf("test_http_listen_burst_cpu: %d passed, %d failed (queue %u, slowest of 640 requests %.1f ms)\n", g_pass, g_fail,
                info.tcpi_sacked, worst);
    return g_fail ? 1 : 0;
}
