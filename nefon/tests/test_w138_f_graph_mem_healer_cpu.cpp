// Wave-138-F: 24h+ Zero-VRAM-Drift Self-Healing CPU regression tests (0% GPU).
#include "nemochonk_w138_f_graph_mem_healer.hpp"
#include "settings_registry.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <string_view>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

void test_clamps() {
    check(hf::nemochonk::w138f::clamp_graph_mem_trim_interval(0) == 0, "trim interval 0 disabled");
    check(hf::nemochonk::w138f::clamp_graph_mem_trim_interval(-3) == 0, "trim interval negative disabled");
    check(hf::nemochonk::w138f::clamp_graph_mem_trim_interval(1) == 1, "trim interval 1 kept");
    check(hf::nemochonk::w138f::clamp_graph_mem_trim_interval(64) == 64, "trim interval 64 kept");
    check(hf::nemochonk::w138f::clamp_graph_mem_trim_interval(2000000) == 1000000, "trim interval clamps high");

    check(hf::nemochonk::w138f::clamp_graph_mem_reset_min_free_mib(0) == 0, "reset min free 0 disabled");
    check(hf::nemochonk::w138f::clamp_graph_mem_reset_min_free_mib(-1) == 0, "reset min free negative disabled");
    check(hf::nemochonk::w138f::clamp_graph_mem_reset_min_free_mib(24) == 24, "reset min free 24 kept");
    check(hf::nemochonk::w138f::clamp_graph_mem_reset_min_free_mib(2000000) == 1024 * 1024, "reset min free clamps high");

    check(hf::nemochonk::w138f::clamp_graph_mem_check_steps(0) == 128, "check steps 0 defaults to 128");
    check(hf::nemochonk::w138f::clamp_graph_mem_check_steps(-5) == 128, "check steps negative defaults to 128");
    check(hf::nemochonk::w138f::clamp_graph_mem_check_steps(1) == 1, "check steps 1 kept");
    check(hf::nemochonk::w138f::clamp_graph_mem_check_steps(128) == 128, "check steps 128 kept");
}

void test_default_off_legacy() {
    hf::nemochonk::w138f::GraphMemHealer healer; // default OFF
    check(healer.config().trim_interval == 0, "default trim interval OFF");
    check(healer.config().reset_min_free_mib == 0, "default reset min free OFF");
    for (uint64_t ev = 0; ev < 10000; ev += 7) {
        const auto d = healer.evaluate_post_sync_step(ev, /*stream_synced=*/true, /*stream_capturing=*/false);
        check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "default OFF never trims/resets");
        check(!d.need_free_mib_sample, "default OFF never requests free-vram sample");
    }
    check(healer.stats().trim_calls == 0, "default OFF trim_calls==0");
    check(healer.stats().low_vram_resets == 0, "default OFF low_vram_resets==0");
    check(healer.stats().last_free_mib == 0, "default OFF last_free_mib==0");
}

void test_periodic_trim_and_capture_sync_guards() {
    hf::nemochonk::w138f::GraphMemHealer healer(hf::nemochonk::w138f::GraphMemHealerConfig{4, 0, 128});

    // Not synced / capturing => strict no-op, baseline must not advance.
    auto d = healer.evaluate_post_sync_step(100, /*stream_synced=*/false, /*stream_capturing=*/false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "unsynced is no-op");
    d = healer.evaluate_post_sync_step(100, /*stream_synced=*/true, /*stream_capturing=*/true);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "capturing is no-op");
    check(healer.stats().trim_calls == 0, "no trim calls while unsynced/capturing");

    // Below interval.
    d = healer.evaluate_post_sync_step(0, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "delta 0 no trim");
    d = healer.evaluate_post_sync_step(3, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "delta 3 no trim");

    // At interval.
    d = healer.evaluate_post_sync_step(4, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "delta 4 trims");
    check(healer.stats().trim_calls == 1, "trim count 1 after first interval");

    // Not enough delta since last trim.
    d = healer.evaluate_post_sync_step(7, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "delta 3 since last trim no trim");
    d = healer.evaluate_post_sync_step(8, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "delta 4 since last trim trims");
    check(healer.stats().trim_calls == 2, "trim count 2 after second interval");

    // Big jump (e.g. burst of evictions) still triggers one trim and resets baseline.
    d = healer.evaluate_post_sync_step(100, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "burst delta trims once");
    check(healer.stats().trim_calls == 3, "trim count 3 after burst");
    d = healer.evaluate_post_sync_step(101, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "baseline refreshed after burst");

    // Capture/sync guards still apply after active state.
    d = healer.evaluate_post_sync_step(1000, false, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "unsynced still no-op after active");
    d = healer.evaluate_post_sync_step(1000, true, true);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "capturing still no-op after active");
    check(healer.stats().trim_calls == 3, "guards did not increment trim_calls");
}

void test_low_vram_reset_cooldown_and_counts() {
    // interval=0 so only reset path is active.
    hf::nemochonk::w138f::GraphMemHealer healer(hf::nemochonk::w138f::GraphMemHealerConfig{0, 24, 4});

    // Steps 1-3: no sample.
    for (int i = 0; i < 3; ++i) {
        const auto d = healer.evaluate_post_sync_step(0, true, false);
        check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "no sample before check_steps");
        check(!d.need_free_mib_sample, "need_free_mib_sample false before check_steps");
    }
    // Step 4: sample requested.
    auto d = healer.evaluate_post_sync_step(0, true, false);
    check(d.need_free_mib_sample, "sample requested on check_steps boundary");
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "no action before sample observed");

    // Free VRAM below threshold -> reset+trim.
    auto r = healer.observe_free_vram(/*free_mib_sample=*/20, /*now_ms=*/100000, true, false, /*eviction_total=*/7);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::ResetAndTrim, "low free VRAM triggers reset+trim");
    check(healer.stats().low_vram_resets == 1, "low_vram_resets==1");
    check(healer.stats().trim_calls == 1, "trim_calls==1 (reset includes trim)");
    check(healer.stats().last_free_mib == 20, "last_free_mib recorded");

    // Cooldown: 30s later still below threshold => no reset.
    for (int i = 0; i < 3; ++i) (void)healer.evaluate_post_sync_step(7, true, false);
    d = healer.evaluate_post_sync_step(7, true, false);
    check(d.need_free_mib_sample, "sample requested again after check_steps");
    r = healer.observe_free_vram(10, /*now_ms=*/130000, true, false, 7);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "cooldown blocks reset");
    check(healer.stats().low_vram_resets == 1, "resets still 1 during cooldown");
    check(healer.stats().trim_calls == 1, "trim_calls still 1 during cooldown");
    check(healer.stats().last_free_mib == 10, "last_free_mib updated during cooldown sample");

    // After cooldown (>= 60s) and still below threshold => reset again.
    for (int i = 0; i < 3; ++i) (void)healer.evaluate_post_sync_step(7, true, false);
    d = healer.evaluate_post_sync_step(7, true, false);
    check(d.need_free_mib_sample, "sample requested after cooldown window");
    r = healer.observe_free_vram(23, /*now_ms=*/160000, true, false, 7);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::ResetAndTrim, "cooldown elapsed allows reset");
    check(healer.stats().low_vram_resets == 2, "low_vram_resets==2");
    check(healer.stats().trim_calls == 2, "trim_calls==2");

    // Above threshold => no reset.
    for (int i = 0; i < 3; ++i) (void)healer.evaluate_post_sync_step(7, true, false);
    d = healer.evaluate_post_sync_step(7, true, false);
    r = healer.observe_free_vram(24, /*now_ms=*/260000, true, false, 7);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "free==threshold is not low");
    r = healer.observe_free_vram(512, /*now_ms=*/260000, true, false, 7);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "free above threshold no reset");
    check(healer.stats().low_vram_resets == 2, "resets unchanged when healthy");
    check(healer.stats().trim_calls == 2, "trim_calls unchanged when healthy");
}

void test_combined_trim_and_reset_no_double_count() {
    // Both features enabled: interval=2, min_free=16 MiB, check_steps=2.
    hf::nemochonk::w138f::GraphMemHealer healer(hf::nemochonk::w138f::GraphMemHealerConfig{2, 16, 2});

    // Step 1: evictions=1 (<2), no sample yet.
    auto d = healer.evaluate_post_sync_step(1, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "step1 no trim");
    check(!d.need_free_mib_sample, "step1 no sample");

    // Step 2: evictions=2 (>=2) triggers trim, and check_steps boundary requests sample.
    d = healer.evaluate_post_sync_step(2, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "step2 eviction trim planned");
    check(d.need_free_mib_sample, "step2 sample requested");
    check(healer.stats().trim_calls == 1, "trim counted once at plan time");

    // Low VRAM observed -> reset+trim, but must NOT double-count trim.
    auto r = healer.observe_free_vram(8, /*now_ms=*/5000, true, false, /*eviction_total=*/2);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::ResetAndTrim, "reset wins when low VRAM");
    check(healer.stats().trim_calls == 1, "no double-count when reset follows planned trim");
    check(healer.stats().low_vram_resets == 1, "reset counted");

    // Next step: eviction baseline refreshed by reset, so no immediate redundant trim.
    d = healer.evaluate_post_sync_step(2, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "no redundant trim after reset baseline refresh");
    check(healer.stats().trim_calls == 1, "trim_calls still 1");
}

void test_combined_trim_and_healthy_sample() {
    // interval=2, min_free=16 MiB, check_steps=1 (sample every step).
    hf::nemochonk::w138f::GraphMemHealer healer(hf::nemochonk::w138f::GraphMemHealerConfig{2, 16, 1});

    // evictions=2 => trim planned AND sample requested.
    auto d = healer.evaluate_post_sync_step(2, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "eviction trim planned");
    check(d.need_free_mib_sample, "sample requested each step");
    check(healer.stats().trim_calls == 1, "trim counted once");

    // Healthy VRAM => no reset; engine would still perform the planned trim.
    auto r = healer.observe_free_vram(512, /*now_ms=*/1000, true, false, /*eviction_total=*/2);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "healthy VRAM no reset");
    check(healer.stats().low_vram_resets == 0, "no resets on healthy sample");
    check(healer.stats().trim_calls == 1, "trim count unchanged by healthy sample");

    // Next interval fires normally.
    d = healer.evaluate_post_sync_step(4, true, false);
    check(d.action == hf::nemochonk::w138f::GraphMemHealerAction::Trim, "next interval trim fires");
    check(healer.stats().trim_calls == 2, "trim count increments on next interval");
}

void test_capture_sync_guard_on_observe() {
    hf::nemochonk::w138f::GraphMemHealer healer(hf::nemochonk::w138f::GraphMemHealerConfig{0, 24, 1});
    auto d = healer.evaluate_post_sync_step(0, true, false);
    check(d.need_free_mib_sample, "sample requested");

    auto r = healer.observe_free_vram(1, 1000, /*stream_synced=*/false, /*stream_capturing=*/false, 0);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "observe unsynced no-op");
    r = healer.observe_free_vram(1, 1000, /*stream_synced=*/true, /*stream_capturing=*/true, 0);
    check(r.action == hf::nemochonk::w138f::GraphMemHealerAction::None, "observe capturing no-op");
    check(healer.stats().low_vram_resets == 0, "no resets on guarded observe");
    check(healer.stats().trim_calls == 0, "no trims on guarded observe");
}

void test_settings_registry_unique() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> names;
    int dups = 0;
    for (const auto& s : reg) {
        if (!names.insert(std::string(s.name)).second) {
            std::printf("FAIL: duplicate setting: %s\n", s.name);
            ++dups;
        }
    }
    check(dups == 0, "settings_registry has no duplicate names");

    int trim_count = 0;
    int reset_count = 0;
    int check_count = 0;
    for (const auto& s : reg) {
        const std::string n(s.name);
        if (n == "NEFON_B4_GRAPH_MEM_TRIM_INTERVAL") ++trim_count;
        if (n == "NEFON_B4_GRAPH_RESET_MIN_FREE_MIB") ++reset_count;
        if (n == "NEFON_B4_GRAPH_MEM_CHECK_STEPS") ++check_count;
    }
    check(trim_count == 1, "NEFON_B4_GRAPH_MEM_TRIM_INTERVAL appears exactly once");
    check(reset_count == 1, "NEFON_B4_GRAPH_RESET_MIN_FREE_MIB appears exactly once");
    check(check_count == 1, "NEFON_B4_GRAPH_MEM_CHECK_STEPS appears exactly once");
}

} // namespace

int main() {
    test_clamps();
    test_default_off_legacy();
    test_periodic_trim_and_capture_sync_guards();
    test_low_vram_reset_cooldown_and_counts();
    test_combined_trim_and_reset_no_double_count();
    test_combined_trim_and_healthy_sample();
    test_capture_sync_guard_on_observe();
    test_settings_registry_unique();

    if (g_fails != 0) {
        std::printf("FAIL: %d/%d checks failed\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_checks);
    return 0;
}
