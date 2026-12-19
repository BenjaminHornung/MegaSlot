// CPU-only tests for the think-scoped overthinking-marker penalty helpers.
// No GPU, no model weights: just exact marker matching and row masks.

#include "overthink_penalty.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
        ++g_failures;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

constexpr int64_t THINK_OPEN  = 100;
constexpr int64_t THINK_CLOSE = 200;

hf::ThinkStateTracker make_tracker() {
    hf::ThinkStateTracker t;
    t.think_start_id = THINK_OPEN;
    t.think_end_id   = THINK_CLOSE;
    return t;
}

void test_marker_matching() {
    const std::vector<std::string> markers = hf::default_overthink_markers();
    CHECK(hf::match_overthink_marker(" Wait", markers));
    CHECK(hf::match_overthink_marker("However", markers));
    CHECK(hf::match_overthink_marker("Allerdings", markers));
    CHECK(hf::match_overthink_marker("Warte", markers));

    // Exact decoded-token match: never a substring of an ordinary word.
    CHECK(!hf::match_overthink_marker("await", markers));
    CHECK(!hf::match_overthink_marker("waiting", markers));
    CHECK(!hf::match_overthink_marker("however_x", markers));
    CHECK(!hf::match_overthink_marker("wait_for", markers));
    CHECK(!hf::match_overthink_marker("", markers));
}

void test_marker_override() {
    const std::vector<std::string> custom = hf::parse_overthink_markers(" Wait,However,Warte");
    CHECK(custom.size() == 3);
    CHECK(custom[0] == " Wait");
    CHECK(custom[1] == "However");
    CHECK(custom[2] == "Warte");

    // Escaped comma keeps the comma-bearing default marker expressible.
    const std::vector<std::string> escaped = hf::parse_overthink_markers("Wait\\,, Hmm");
    CHECK(escaped.size() == 2);
    CHECK(escaped[0] == "Wait,");
    CHECK(escaped[1] == " Hmm");

    CHECK(hf::parse_overthink_markers("").empty());
    CHECK(hf::overthink_markers_from_env("").size() == hf::default_overthink_markers().size());
    CHECK(hf::overthink_markers_from_env(nullptr).size() == hf::default_overthink_markers().size());
}

void test_penalty_parsing() {
    CHECK(hf::overthink_penalty_from_env(nullptr) == 0.0f);
    CHECK(hf::overthink_penalty_from_env("") == 0.0f);
    CHECK(hf::overthink_penalty_from_env("garbage") == 0.0f);

    const float off = hf::overthink_penalty_from_env("0");
    CHECK(off == 0.0f);
    CHECK(!hf::overthink_penalty_enabled(off)); // disabled = no-op

    CHECK(hf::overthink_penalty_from_env("-1.5") == -1.5f);
    CHECK(hf::overthink_penalty_from_env("1.5") == -1.5f); // positive is normalized
    CHECK(hf::normalize_overthink_penalty(0.0f) == 0.0f);
    CHECK(hf::normalize_overthink_penalty(-0.75f) == -0.75f);
}

void test_tracker_prompt_and_decode() {
    auto t = make_tracker();
    const int64_t prompt[] = {1, 2, THINK_OPEN, 3, 4};
    t.advance_committed(prompt, 5);
    CHECK(t.in_think);

    t.advance_one(5); // normal reasoning token
    CHECK(t.in_think);
    t.advance_one(THINK_CLOSE);
    CHECK(!t.in_think);
    t.advance_one(THINK_OPEN); // a second think block
    CHECK(t.in_think);

    // Prompt ending exactly on  thinking starts the answer inside think.
    auto p = make_tracker();
    const int64_t ends_open[] = {1, 2, THINK_OPEN};
    p.advance_committed(ends_open, 3);
    CHECK(p.in_think);

    // Prompt ending on </think> (thinking disabled) never starts inside think.
    auto q = make_tracker();
    const int64_t ends_close[] = {THINK_OPEN, 7, THINK_CLOSE};
    q.advance_committed(ends_close, 3);
    CHECK(!q.in_think);
}

void test_verify_row_mask_crossing_close() {
    auto t = make_tracker();
    const int64_t prompt[] = {1, THINK_OPEN, 2};
    t.advance_committed(prompt, 3);
    CHECK(t.in_think);

    // Row m predicts the token after t_m. Rows 0,1 are inside; row 2 is
    // </think> itself, so rows 2,3,4 (answer/code) must be off.
    const int64_t window[] = {5, 6, THINK_CLOSE, 7, 8};
    const uint32_t mask = t.row_mask(window, 5);
    CHECK(mask == 0b00011u);
    CHECK(t.in_think); // row_mask is const: it does not mutate the tracker

    t.advance_committed(window, 5);
    CHECK(!t.in_think);
}

void test_verify_row_mask_multiple_blocks() {
    auto t = make_tracker();
    t.reset();
    // </think> (row0 off),  thinking (row1 on), 8 (row2 on), </think> (row3 off), 9 (row4 off)
    const int64_t window[] = {THINK_CLOSE, THINK_OPEN, 8, THINK_CLOSE, 9};
    CHECK(t.row_mask(window, 5) == 0b00110u);
    t.advance_committed(window, 5);
    CHECK(!t.in_think);
}

void test_verify_row_mask_starts_open() {
    auto t = make_tracker();
    t.reset();
    //  thinking first: row0 predicts inside, row1 stays inside.
    const int64_t window[] = {THINK_OPEN, 7};
    CHECK(t.row_mask(window, 2) == 0b11u);
}

} // namespace

int main() {
    test_marker_matching();
    test_marker_override();
    test_penalty_parsing();
    test_tracker_prompt_and_decode();
    test_verify_row_mask_crossing_close();
    test_verify_row_mask_multiple_blocks();
    test_verify_row_mask_starts_open();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_overthink_penalty: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_overthink_penalty: all checks passed\n");
    return 0;
}
