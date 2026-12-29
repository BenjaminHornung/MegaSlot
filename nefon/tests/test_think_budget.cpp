// CPU-only checks of how a client's thinking budget combines with the server default.
#include "think_budget.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK_EQ(got, want)                                                                      \
    do {                                                                                         \
        const int g_ = (got), w_ = (want);                                                       \
        if (g_ != w_) { std::printf("FAIL line %d: %s = %d, want %d\n", __LINE__, #got, g_, w_); ++fails; } \
    } while (0)

int main() {
    using hf::think_limit;
    using hf::effort_think_budget;
    // server default off: no client budget -> no limit; a client budget applies on its own
    CHECK_EQ(think_limit(-1, 0, 8192), 0);
    CHECK_EQ(think_limit(-1, 2048, 8192), 2048);
    // fixed server default: the client can only tighten it
    CHECK_EQ(think_limit(4096, 0, 8192), 4096);
    CHECK_EQ(think_limit(4096, 1024, 8192), 1024);
    CHECK_EQ(think_limit(4096, 16384, 8192), 4096);
    // server default "half of max_tokens"
    CHECK_EQ(think_limit(0, 0, 8192), 4096);
    CHECK_EQ(think_limit(0, 1000, 8192), 1000);
    CHECK_EQ(think_limit(0, 9000, 8192), 4096);
    // the answer always keeps 256 tokens, even against a client budget
    CHECK_EQ(think_limit(-1, 100000, 8192), 8192 - 256);
    // short max_tokens (<= 384) uses monotonic reserve min(256, ceil(2N/3)) -> floor(N/3) think room
    CHECK_EQ(think_limit(-1, 500, 256), 85);
    CHECK_EQ(think_limit(-1, 500, 257), 85);
    CHECK_EQ(think_limit(-1, 500, 32), 10);
    // effort levels map to a share of max_tokens; the top levels and unknowns set no budget
    CHECK_EQ(effort_think_budget("minimal", 8192), 1024);
    CHECK_EQ(effort_think_budget("low", 8192), 2048);
    CHECK_EQ(effort_think_budget("medium", 8192), 4096);
    CHECK_EQ(effort_think_budget("high", 8192), 6144);
    CHECK_EQ(effort_think_budget("xhigh", 8192), 0);
    CHECK_EQ(effort_think_budget("", 8192), 0);
    // effort budget on a server with thinking cap off, with max_tokens 8192, still leaves the answer room
    CHECK_EQ(think_limit(-1, effort_think_budget("high", 8192), 8192), 6144);
    CHECK_EQ(think_limit(-1, effort_think_budget("high", 300), 300), 100);
    std::printf(fails ? "FAILED\n" : "ok\n");
    return fails ? 1 : 0;
}
