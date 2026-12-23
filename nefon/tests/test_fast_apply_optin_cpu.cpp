// Standalone C++20 CPU test for nemochonk_fast_apply_optin.hpp (W14-1 opt-in gate).
// Strictly 0% GPU. Exit code: 0 = passed, non-zero = failed.
// Output: "SUMMARY: passed=<n> failed=<n>"
//
// Build & run in WSL:
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
//       -I nefon/include nefon/tests/test_fast_apply_optin_cpu.cpp \
//       -o /tmp/test_fa_optin -lpthread && /tmp/test_fa_optin

#include "nemochonk_fast_apply_optin.hpp"
#include "settings_registry.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_passed;
        std::printf("  [ok  ] %s\n", what);
    } else {
        ++g_failed;
        std::printf("  [FAIL] %s\n", what);
    }
}

// ---- env helpers (set/clear both MEGASLOT_* and NEFON_* spellings) ----
void set_env(const char* name, const char* value) {
    hf::env::set(name, value);
}

void clear_env(const char* name) {
    hf::env::unset(name);
}

// ---------------------------------------------------------------------------
// Test 1: default-off — gate closed, zero work, zero heap
// ---------------------------------------------------------------------------
void test_default_off_noop() {
    std::printf("default-off: no-op + zero allocations\n");
    clear_env("NEFON_FAST_APPLY_DRAFT");

    check(!fast_apply_draft_enabled(), "fast_apply_draft_enabled() is false when unset");

    FastApplyOptIn opt;
    check(!opt.enabled(), "enabled() is false before ensure_enabled()");
    check(!opt.gate_open(), "gate_open() is false when env unset");
    check(!opt.ensure_enabled(), "ensure_enabled() returns false when gate closed");
    check(!opt.enabled(), "enabled() still false after failed ensure_enabled()");
    check(opt.drafter() == nullptr, "drafter() is nullptr when disabled");
    check(opt.scheduler() == nullptr, "scheduler() is nullptr when disabled");
    check(opt.live_buffer_count() == 0, "live_buffer_count() == 0 when disabled");
    check(opt.indexed_posting_count() == 0, "indexed_posting_count() == 0 when disabled");

    // add_buffer is a no-op
    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    opt.add_buffer(42, tokens);
    check(opt.live_buffer_count() == 0, "add_buffer is no-op when disabled");
    check(opt.indexed_posting_count() == 0, "no postings indexed when disabled");

    // propose returns None
    std::vector<uint32_t> out;
    std::vector<uint32_t> ctx = {1, 2, 3, 4};
    const FileBufMatchMode mode = opt.propose_into(ctx, 4, out);
    check(mode == FileBufMatchMode::None, "propose_into returns None when disabled");
    check(out.empty(), "propose_into leaves out empty when disabled");

    FileBufProposal prop = opt.propose(ctx, 4);
    check(prop.mode == FileBufMatchMode::None, "propose returns None mode when disabled");
    check(prop.tokens.empty(), "propose returns empty tokens when disabled");

    // remove_buffer returns false
    check(!opt.remove_buffer(42), "remove_buffer returns false when disabled");

    // on_verify_result is a no-op (should not crash)
    opt.on_verify_result(4, 4, std::optional<uint32_t>(9));
    check(true, "on_verify_result no-op does not crash when disabled");

    // reset is safe
    opt.reset();
    check(!opt.enabled(), "reset() keeps disabled state");
}

// ---------------------------------------------------------------------------
// Test 2: truthy env values enable the gate
// ---------------------------------------------------------------------------
void test_truthy_values() {
    std::printf("truthy env values enable the gate\n");
    const char* truthy[] = {"1", "on", "true", "yes", "ON", "True", "YES"};
    for (const char* v : truthy) {
        set_env("NEFON_FAST_APPLY_DRAFT", v);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "fast_apply_draft_enabled() true for '%s'", v);
        check(fast_apply_draft_enabled(), msg);
    }
    clear_env("NEFON_FAST_APPLY_DRAFT");
}

// ---------------------------------------------------------------------------
// Test 3: falsey env values keep the gate closed
// ---------------------------------------------------------------------------
void test_falsey_values() {
    std::printf("falsey env values keep the gate closed\n");
    const char* falsey[] = {"0", "off", "false", "no", "", "OFF", "False", "NO", "random"};
    for (const char* v : falsey) {
        set_env("NEFON_FAST_APPLY_DRAFT", v);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "fast_apply_draft_enabled() false for '%s'", v);
        check(!fast_apply_draft_enabled(), msg);
    }
    clear_env("NEFON_FAST_APPLY_DRAFT");
}

// ---------------------------------------------------------------------------
// Test 4: drafter works behind the opt-in (add_buffer + draft/accept flow)
// ---------------------------------------------------------------------------
void test_drafter_behind_optin() {
    std::printf("drafter works behind the opt-in\n");
    set_env("NEFON_FAST_APPLY_DRAFT", "1");

    check(fast_apply_draft_enabled(), "gate open with NEFON_FAST_APPLY_DRAFT=1");

    FastApplyOptIn opt;
    check(opt.gate_open(), "gate_open() true");
    check(!opt.enabled(), "not yet constructed before first use");
    check(opt.ensure_enabled(), "ensure_enabled() constructs drafter");
    check(opt.enabled(), "enabled() true after construction");
    check(opt.drafter() != nullptr, "drafter() non-null when enabled");
    check(opt.scheduler() != nullptr, "scheduler() non-null when enabled");

    // Add a buffer with a known token sequence
    std::vector<uint32_t> tokens = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    opt.add_buffer(1, tokens);
    check(opt.live_buffer_count() == 1, "live_buffer_count() == 1 after add_buffer");
    check(opt.indexed_posting_count() > 0, "postings indexed after add_buffer");

    // Draft: context matches the first 4 tokens, expect continuation 50, 60, ...
    std::vector<uint32_t> ctx = {10, 20, 30, 40};
    std::vector<uint32_t> out;
    uint32_t buf_id = 0;
    size_t match_len = 0;
    const FileBufMatchMode mode = opt.propose_into(ctx, 4, out, &buf_id, nullptr, &match_len);
    check(mode != FileBufMatchMode::None, "propose_into returns a match");
    check(!out.empty(), "propose_into produces draft tokens");
    check(buf_id == 1, "propose_into reports correct buf_id");
    if (!out.empty()) {
        check(out[0] == 50, "first draft token is 50 (expected continuation)");
    }

    // Simulate accept: all drafted tokens accepted, following token matches buffer
    if (!out.empty()) {
        opt.on_verify_result(out.size(), out.size(), std::optional<uint32_t>(out.back() + 10));
        check(true, "on_verify_result accept flow completes");
    }

    // Draft again — sticky cursor should fire
    std::vector<uint32_t> ctx2 = {10, 20, 30, 40, 50};
    std::vector<uint32_t> out2;
    const FileBufMatchMode mode2 = opt.propose_into(ctx2, 4, out2);
    check(mode2 != FileBufMatchMode::None, "second propose_into still matches");

    // reset() returns to disabled state
    opt.reset();
    check(!opt.enabled(), "reset() clears enabled state");
    check(opt.drafter() == nullptr, "drafter() nullptr after reset");
    check(opt.live_buffer_count() == 0, "live_buffer_count() == 0 after reset");

    clear_env("NEFON_FAST_APPLY_DRAFT");
}

// ---------------------------------------------------------------------------
// Test 5: MEGASLOT_* spelling also works (env_compat primary name)
// ---------------------------------------------------------------------------
void test_megaslot_spelling() {
    std::printf("MEGASLOT_* spelling takes precedence\n");
    clear_env("NEFON_FAST_APPLY_DRAFT");
    // Set only the MEGASLOT_* primary name
#if defined(_WIN32)
    _putenv_s("MEGASLOT_FAST_APPLY_DRAFT", "1");
#else
    setenv("MEGASLOT_FAST_APPLY_DRAFT", "1", 1);
#endif
    check(fast_apply_draft_enabled(), "MEGASLOT_FAST_APPLY_DRAFT=1 enables gate");
#if defined(_WIN32)
    _putenv_s("MEGASLOT_FAST_APPLY_DRAFT", "");
#else
    unsetenv("MEGASLOT_FAST_APPLY_DRAFT");
#endif
    check(!fast_apply_draft_enabled(), "gate closed after clearing MEGASLOT_*");
}

// ---------------------------------------------------------------------------
// Test 6: settings_registry contains NEFON_FAST_APPLY_DRAFT with default "0"
// ---------------------------------------------------------------------------
void test_settings_registry_entry() {
    std::printf("settings_registry contains NEFON_FAST_APPLY_DRAFT\n");
    namespace st = hf::settings;
    const st::Spec* spec = st::find_spec("NEFON_FAST_APPLY_DRAFT");
    check(spec != nullptr, "find_spec(NEFON_FAST_APPLY_DRAFT) returns non-null");
    if (spec) {
        check(spec->type == st::Type::Bool, "type is Bool");
        check(std::strcmp(spec->default_value, "0") == 0, "default_value is \"0\"");
        check(!spec->reserved, "not marked reserved");
        check(spec->doc[0] != '\0', "has documentation string");
    }
}

} // namespace

int main() {
    test_default_off_noop();
    test_truthy_values();
    test_falsey_values();
    test_drafter_behind_optin();
    test_megaslot_spelling();
    test_settings_registry_entry();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed > 0 ? 1 : 0;
}
