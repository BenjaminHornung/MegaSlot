#include "nemochonk_w124_idle_sleep.hpp"
#include "pro7_ipc_protocol.hpp"

#include <cstdio>
#include <cstdlib>

using namespace hf::nemochonk::w124_idle;
using namespace hf::pro7_sidecar;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void transitions() {
    Relay r;
    CHECK(r.delay_us(199999) == 0);
    CHECK(r.delay_us(200000) == 50);
    CHECK(r.delay_us(2000000) == 500);
    CHECK(r.delay_us(10000000) == 2000);
    CHECK(r.delay_us(50000000) == 2000);
    CHECK(r.delay_us(50000001) == 8000);
    r.submitted = 65;
    CHECK(r.delay_us(90000000) == 0);
    CHECK(!r.park([] { std::abort(); return true; }));
    r.drained = 65;
    CHECK(!r.park([] { return false; }) && !r.parked && r.submitted == 65);
    CHECK(r.park([] { return true; }));
    CHECK(!r.wake([] { return false; }) && r.parked);
    CHECK(r.wake([] { return true; }) && !r.parked);
    CHECK(r.wake([] { std::abort(); return false; }));
    CHECK(r.delay_us(0) == 0);
#if defined(__linux__)
    // Force publication after the arm but before entering the syscall.
    // FUTEX_WAIT must see the cleared word even if no waiter existed.
    uint32_t word = 0;
    wait_rpc(word, 8000, [&] {
        CHECK(word == 1);
        notify(word);
        CHECK(word == 0);
        return false;
    });
#endif
}

static void race() {
    constexpr unsigned cycles = 1200;
    Pro7CmdRing commands;
    Pro7RspRing replies;
    Pro7ShmHeader hdr{};
    std::atomic<unsigned> stopping{0}, published{0};
    std::thread client([&] {
        for (unsigned i = 1; i <= cycles; ++i) {
            while (stopping.load() != i) std::this_thread::yield();
            if (i % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(20));
            for (unsigned j = 0; j < 2; ++j) {
                Pro7CmdDesc cmd{};
                cmd.seq = 2 * i + j;
                CHECK(commands.try_push(cmd));
                notify(hdr.pad_ready[0]);
            }
            published.store(i);
            for (unsigned j = 0; j < 2; ++j) {
                Pro7RspDesc rsp{};
                while (!replies.try_pop(rsp)) std::this_thread::yield();
                CHECK(rsp.seq == 2 * i + j);
            }
        }
    });

    Relay relay;
    unsigned launches = 0;
    uint64_t epoch = 0;
    for (unsigned i = 1; i <= cycles; ++i) {
        CHECK(relay.park([&] {
            stopping.store(i);
            // Force publication during teardown as well as after the arm.
            if (i % 3 == 1) while (published.load() != i) std::this_thread::yield();
            CHECK(epoch == relay.drained);
            epoch = 0;
            return true;
        }));
        CHECK(relay.park([] { std::abort(); return false; }));
        for (unsigned j = 0; j < 2; ++j) {
            Pro7CmdDesc cmd{};
            while (!commands.try_pop(cmd))
                wait_rpc(hdr.pad_ready[0], 8000, [&] { return commands.size_approx() != 0; });
            CHECK(relay.wake([&] {
                ++launches;
                return !epoch && !relay.submitted && !relay.drained && !relay.cached_head;
            }));
            CHECK(++relay.submitted == ++epoch);
            relay.cached_head = epoch;
            Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            CHECK(replies.try_push(rsp));
            ++relay.drained;
        }
    }
    client.join();
    CHECK(launches == cycles && !commands.size_approx() && !replies.size_approx());
    std::printf("PASS %u parks/relaunches, %u ordered RPCs\n", launches, cycles * 2);
}

static void serve() {
    ProgressWake wake;
    std::atomic<bool> stop{false};
    auto seen = wake.snapshot();
    CHECK(!wake.wait(seen, stop));
    wake.notify();
    CHECK(wake.wait(seen, stop));
    std::atomic<unsigned> ready{0}, served{0};
    std::thread worker([&] {
        for (unsigned i = 1; ; ++i) {
            auto before = wake.snapshot();
            ready.store(i);
            while (!wake.wait(before, stop)) {}
            if (stop.load()) break;
            served.store(i);
        }
    });
    for (unsigned i = 1; i <= 1200; ++i) {
        while (ready.load() != i) std::this_thread::yield();
        wake.notify();
    }
    while (ready.load() != 1201) std::this_thread::yield();
    stop.store(true);
    wake.notify();
    worker.join();
    CHECK(served.load() == 1200 && wake.wait(wake.snapshot(), stop));
    std::puts("PASS timeout, pre-notify, 1200 serve wakes and shutdown");
}

int main() {
    transitions();
    race();
    serve();
}
