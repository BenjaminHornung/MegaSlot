// Wave-138-F: 24h+ Zero-VRAM-Drift Self-Healing CPU regression tests (0% GPU).
#include "nemochonk_w138_f_graph_mem_healer.hpp"
#include "settings_registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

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

void test_sysfs_vram_reader_mock() {
    namespace w = hf::nemochonk::w138f;
    // Build a mock /sys/class/drm tree under /tmp.
    char tmpl[] = "/tmp/w139e_sysfs_XXXXXX";
    char* root = ::mkdtemp(tmpl);
    check(root != nullptr, "mkdtemp for sysfs mock");
    if (!root) return;

    auto mkpath = [&](const char* suffix, char* out, size_t out_sz) {
        std::snprintf(out, out_sz, "%s%s", root, suffix);
    };
    auto mkdir_p = [&](const char* p) {
        ::mkdir(p, 0755);
    };
    auto write_file = [&](const char* p, const char* content) {
        FILE* f = std::fopen(p, "w");
        check(f != nullptr, "mock sysfs file writable");
        if (!f) return;
        std::fputs(content, f);
        std::fclose(f);
    };

    char drm[512]; mkpath("/drm", drm, sizeof(drm));
    char card0[512]; mkpath("/drm/card0", card0, sizeof(card0));
    char card0_dev[512]; mkpath("/drm/card0/device", card0_dev, sizeof(card0_dev));
    char card1[512]; mkpath("/drm/card1", card1, sizeof(card1));
    char card1_dev[512]; mkpath("/drm/card1/device", card1_dev, sizeof(card1_dev));
    char card1_conn[512]; mkpath("/drm/card1-DP-1", card1_conn, sizeof(card1_conn));
    mkdir_p(drm); mkdir_p(card0); mkdir_p(card0_dev); mkdir_p(card1); mkdir_p(card1_dev); mkdir_p(card1_conn);

    // card0 = different device (iGPU / other)
    char p[600];
    mkpath("/drm/card0/device/vendor", p, sizeof(p)); write_file(p, "0x1002\n");
    mkpath("/drm/card0/device/device", p, sizeof(p)); write_file(p, "0x15bf\n");
    mkpath("/drm/card0/device/mem_info_vram_total", p, sizeof(p)); write_file(p, "1073741824\n");
    mkpath("/drm/card0/device/mem_info_vram_used", p, sizeof(p));  write_file(p, "0\n");

    // card1 = RX 7900 XTX (0x744c)
    mkpath("/drm/card1/device/vendor", p, sizeof(p)); write_file(p, "0x1002\n");
    mkpath("/drm/card1/device/device", p, sizeof(p)); write_file(p, "0x744c\n");
    // total = 24 GiB (24560 MiB approx) but use precise bytes: 25769803776 (24*1024^3)
    // used  = total - 24.2 MiB => free ~24 MiB
    const uint64_t total_b = 24ull * 1024ull * 1024ull * 1024ull;
    const uint64_t free_b  = 24ull * 1024ull * 1024ull + 200ull * 1024ull; // 24.2 MiB
    const uint64_t used_b  = total_b - free_b;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%llu\n", (unsigned long long)total_b);
    mkpath("/drm/card1/device/mem_info_vram_total", p, sizeof(p)); write_file(p, buf);
    std::snprintf(buf, sizeof(buf), "%llu\n", (unsigned long long)used_b);
    mkpath("/drm/card1/device/mem_info_vram_used", p, sizeof(p));  write_file(p, buf);

    uint64_t free_mib = 999;
    const bool ok = w::read_sysfs_vram_free_mib_from_root(drm, 0x1002u, 0x744cu, free_mib);
    check(ok, "sysfs reader finds 0x744c card");
    check(free_mib == 24, "sysfs reader computes free MiB from (total-used)");

    // Wrong device id => not found.
    uint64_t free2 = 77;
    check(!w::read_sysfs_vram_free_mib_from_root(drm, 0x1002u, 0xdead, free2), "wrong device id not found");
    check(free2 == 0, "wrong device id leaves out=0");

    // Unreadable/missing root => false.
    uint64_t free3 = 77;
    check(!w::read_sysfs_vram_free_mib_from_root("/tmp/w139e_no_such_drm_root", 0x1002u, 0x744cu, free3),
          "missing drm root returns false");
    check(free3 == 0, "missing drm root leaves out=0");

    // used > total => false (fail-safe).
    std::snprintf(buf, sizeof(buf), "%llu\n", (unsigned long long)(total_b + 1024ull));
    mkpath("/drm/card1/device/mem_info_vram_used", p, sizeof(p)); write_file(p, buf);
    uint64_t free4 = 77;
    check(!w::read_sysfs_vram_free_mib_from_root(drm, 0x1002u, 0x744cu, free4),
          "used>total returns false");
    check(free4 == 0, "used>total leaves out=0");

    // Missing mem_info_vram_used file => false (fail-safe fallback to hipMemGetInfo).
    mkpath("/drm/card1/device/mem_info_vram_used", p, sizeof(p)); ::unlink(p);
    uint64_t free5 = 77;
    check(!w::read_sysfs_vram_free_mib_from_root(drm, 0x1002u, 0x744cu, free5),
          "missing used file returns false");
    check(free5 == 0, "missing used file leaves out=0");

    // Clean up mock files.
    auto rm = [&](const char* suffix) {
        char q[600]; mkpath(suffix, q, sizeof(q)); ::unlink(q);
    };
    rm("/drm/card0/device/vendor");
    rm("/drm/card0/device/device");
    rm("/drm/card0/device/mem_info_vram_total");
    rm("/drm/card0/device/mem_info_vram_used");
    rm("/drm/card1/device/vendor");
    rm("/drm/card1/device/device");
    rm("/drm/card1/device/mem_info_vram_total");
    rm("/drm/card1/device/mem_info_vram_used");
    ::rmdir(card0_dev); ::rmdir(card0); ::rmdir(card1_dev); ::rmdir(card1); ::rmdir(card1_conn); ::rmdir(drm); ::rmdir(root);
}

void test_effective_min_hip_sysfs_policy() {
    // W138F-fix: effective free MiB must be min(hip,sysfs) when sysfs is available.
    // This models the live +133.8 MiB ROCm pool offset (hip=158, sysfs=24.2 -> effective=24).
    namespace w = hf::nemochonk::w138f;
    w::GraphMemHealer healer(w::GraphMemHealerConfig{0, 32, 1});

    // Step requests sample.
    auto d = healer.evaluate_post_sync_step(0, true, false);
    check(d.need_free_mib_sample, "min-policy: sample requested");

    // hip reports 158 MiB but sysfs reports 24 MiB -> effective is 24 MiB, below 32 MiB threshold.
    const uint64_t hip_mib = 158;
    const uint64_t sysfs_mib = 24;
    const uint64_t effective = std::min(hip_mib, sysfs_mib);
    check(effective == 24, "min(hip,sysfs) selects sysfs when lower");

    auto r = healer.observe_free_vram(effective, /*now_ms=*/1000, true, false, /*eviction_total=*/0,
                                      /*hip_free_mib_sample=*/hip_mib,
                                      /*sysfs_free_mib_sample=*/sysfs_mib);
    check(r.action == w::GraphMemHealerAction::ResetAndTrim, "min-policy: low sysfs triggers reset");
    check(healer.stats().last_free_mib == 24, "min-policy: last_free_mib is effective");
    check(healer.stats().last_hip_free_mib == 158, "min-policy: hip breakdown recorded");
    check(healer.stats().last_sysfs_free_mib == 24, "min-policy: sysfs breakdown recorded");

    // When sysfs is unavailable, caller falls back to hip-only (effective==hip).
    w::GraphMemHealer healer2(w::GraphMemHealerConfig{0, 32, 1});
    (void)healer2.evaluate_post_sync_step(0, true, false);
    const auto r2 = healer2.observe_free_vram(/*effective==hip*/158, 2000, true, false, 0,
                                              /*hip*/158, /*sysfs unavailable*/0);
    check(r2.action == w::GraphMemHealerAction::None, "hip-only fallback: 158 MiB is healthy");
    check(healer2.stats().last_hip_free_mib == 158, "hip-only fallback: hip recorded");
    check(healer2.stats().last_sysfs_free_mib == 0, "hip-only fallback: sysfs recorded as 0 (unavailable)");
    check(healer2.stats().last_free_mib == 158, "hip-only fallback: effective==hip");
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
    int full_scope_count = 0;
    int seg8m_cap_count = 0;
    for (const auto& s : reg) {
        const std::string n(s.name);
        if (n == "NEFON_B4_GRAPH_MEM_TRIM_INTERVAL") ++trim_count;
        if (n == "NEFON_B4_GRAPH_RESET_MIN_FREE_MIB") ++reset_count;
        if (n == "NEFON_B4_GRAPH_MEM_CHECK_STEPS") ++check_count;
        if (n == "NEFON_B4_GRAPH_HEAL_FULL_SCOPE") ++full_scope_count;
        if (n == "NEFON_SEG8M_GRAPH_CACHE_CAP") ++seg8m_cap_count;
    }
    check(trim_count == 1, "NEFON_B4_GRAPH_MEM_TRIM_INTERVAL appears exactly once");
    check(reset_count == 1, "NEFON_B4_GRAPH_RESET_MIN_FREE_MIB appears exactly once");
    check(check_count == 1, "NEFON_B4_GRAPH_MEM_CHECK_STEPS appears exactly once");
    check(full_scope_count == 1, "NEFON_B4_GRAPH_HEAL_FULL_SCOPE appears exactly once");
    check(seg8m_cap_count == 1, "NEFON_SEG8M_GRAPH_CACHE_CAP appears exactly once");
}

void test_w140c_clamps_and_recovered_mib() {
    namespace w = hf::nemochonk::w138f;
    // seg8m cap clamp (0 = legacy uncapped)
    check(w::clamp_seg8m_graph_cache_cap(0) == 0, "seg8m cap 0 => legacy uncapped");
    check(w::clamp_seg8m_graph_cache_cap(-1) == 0, "seg8m cap negative => 0");
    check(w::clamp_seg8m_graph_cache_cap(1) == 1, "seg8m cap 1 kept");
    check(w::clamp_seg8m_graph_cache_cap(32) == 32, "seg8m cap 32 kept");
    check(w::clamp_seg8m_graph_cache_cap(999999) == 4096, "seg8m cap clamps high");

    // recovered MiB: only positive delta counts; negative/clamped to 0
    check(w::recovered_mib_between(100, 150) == 50, "recovered_mib positive delta");
    check(w::recovered_mib_between(100, 100) == 0, "recovered_mib zero delta => 0");
    check(w::recovered_mib_between(150, 100) == 0, "recovered_mib negative delta clamped to 0");
    check(w::recovered_mib_between(0, 0) == 0, "recovered_mib zero/zero => 0");
    check(w::recovered_mib_between(0, 1024) == 1024, "recovered_mib from zero");

    // saturating add
    check(w::saturating_add_u64(10, 20) == 30, "saturating_add normal");
    check(w::saturating_add_u64(0, 0) == 0, "saturating_add zero");
    const uint64_t maxv = ~uint64_t{0};
    check(w::saturating_add_u64(maxv, 1) == maxv, "saturating_add saturates");
    check(w::saturating_add_u64(maxv, maxv) == maxv, "saturating_add saturates max+max");
}

void test_w140c_extra_signal_trim_trigger() {
    // W140C: optional extra_signal_total (e.g. seg8m_graph_evictions) contributes to trim delta.
    namespace w = hf::nemochonk::w138f;
    // interval=4, no reset.
    w::GraphMemHealer healer(w::GraphMemHealerConfig{4, 0, 128});
    // No evictions, but extra signal grows to 4 => trim should fire.
    auto d = healer.evaluate_post_sync_step(/*eviction_total=*/0, true, false, /*extra_signal_total=*/3);
    check(d.action == w::GraphMemHealerAction::None, "extra signal 3 < 4 no trim");
    d = healer.evaluate_post_sync_step(/*eviction_total=*/0, true, false, /*extra_signal_total=*/4);
    check(d.action == w::GraphMemHealerAction::Trim, "extra signal reaches interval => trim");
    check(healer.stats().trim_calls == 1, "trim_calls==1 on extra signal");

    // Baseline refreshed: no immediate retrigger.
    d = healer.evaluate_post_sync_step(0, true, false, 4);
    check(d.action == w::GraphMemHealerAction::None, "no redundant trim after extra-signal baseline refresh");

    // Mixed: eviction_total + extra_signal_total combined.
    w::GraphMemHealer h2(w::GraphMemHealerConfig{10, 0, 128});
    d = h2.evaluate_post_sync_step(/*eviction_total=*/6, true, false, /*extra_signal_total=*/3);
    check(d.action == w::GraphMemHealerAction::None, "combined 9 < 10 no trim");
    d = h2.evaluate_post_sync_step(/*eviction_total=*/6, true, false, /*extra_signal_total=*/4);
    check(d.action == w::GraphMemHealerAction::Trim, "combined 10 >= 10 trims");
    check(h2.stats().trim_calls == 1, "combined trim count 1");

    // Default extra_signal_total==0 preserves legacy behavior.
    w::GraphMemHealer h3(w::GraphMemHealerConfig{4, 0, 128});
    d = h3.evaluate_post_sync_step(4, true, false); // legacy 3-arg call
    check(d.action == w::GraphMemHealerAction::Trim, "legacy 3-arg call still trims");

    // ResetAndTrim refreshes combined baseline (no immediate redundant trim).
    w::GraphMemHealer h4(w::GraphMemHealerConfig{4, 16, 1});
    d = h4.evaluate_post_sync_step(/*eviction_total=*/2, true, false, /*extra_signal_total=*/2); // delta 4 => trim planned + sample
    check(d.action == w::GraphMemHealerAction::Trim, "combined delta plans trim");
    check(d.need_free_mib_sample, "sample requested");
    auto r = h4.observe_free_vram(/*free_mib=*/8, /*now_ms=*/1000, true, false,
                                  /*eviction_total=*/2, /*hip=*/8, /*sysfs=*/8,
                                  /*extra_signal_total=*/2);
    check(r.action == w::GraphMemHealerAction::ResetAndTrim, "reset fires on low VRAM");
    check(h4.stats().trim_calls == 1, "no double-count trim on reset with extra signal");
    // After reset baseline includes extra signal: no immediate retrigger at same totals.
    d = h4.evaluate_post_sync_step(2, true, false, 2);
    check(d.action == w::GraphMemHealerAction::None, "no redundant trim after reset refreshed combined baseline");
}

void test_w140c_seg8m_fifo_eviction_plan() {
    // Pure CPU simulation of the W140C seg8m FIFO eviction logic used before push_back.
    // Models: cap>0 and size>=cap => destroy front exec (if live) + erase front + ++evictions, then push_back.
    struct FakeExec { int id; bool destroyed; };
    struct Entry { int key; FakeExec exec; };

    auto run_case = [&](int cap, int pushes) {
        std::vector<Entry> cache;
        std::vector<FakeExec> all;
        uint64_t evictions = 0;
        for (int i = 0; i < pushes; ++i) {
            if (cap > 0 && cache.size() >= static_cast<size_t>(cap)) {
                if (!cache.empty() && cache.front().exec.id >= 0) {
                    // destroy front
                    for (auto& a : all) if (a.id == cache.front().exec.id) { a.destroyed = true; break; }
                }
                if (!cache.empty()) {
                    cache.erase(cache.begin());
                    ++evictions;
                }
            }
            Entry e{ i, FakeExec{i, false} };
            all.push_back(e.exec);
            cache.push_back(e);
        }
        // 0-leak: every entry that is not in cache must be destroyed exactly once; cached ones not destroyed.
        int leaked = 0;
        int destroyed = 0;
        int live = 0;
        for (auto& a : all) {
            bool in_cache = false;
            for (auto& c : cache) if (c.exec.id == a.id) { in_cache = true; break; }
            if (in_cache) {
                ++live;
                if (a.destroyed) ++leaked; // destroyed but still in cache would be bad (can't happen here)
            } else {
                if (a.destroyed) ++destroyed;
                else ++leaked;
            }
        }
        return std::tuple<int,int,int,uint64_t>(leaked, destroyed, live, evictions);
    };

    // cap=0 => legacy uncapped, no evictions, no leaks.
    {
        auto [leaked, destroyed, live, evictions] = run_case(0, 100);
        check(leaked == 0, "seg8m cap=0 no leaks");
        check(destroyed == 0, "seg8m cap=0 no destroys");
        check(live == 100, "seg8m cap=0 keeps all entries");
        check(evictions == 0, "seg8m cap=0 no evictions");
    }
    // cap=1 => always keep only newest.
    {
        auto [leaked, destroyed, live, evictions] = run_case(1, 5);
        check(leaked == 0, "seg8m cap=1 no leaks");
        check(destroyed == 4, "seg8m cap=1 destroys 4 oldest");
        check(live == 1, "seg8m cap=1 keeps 1");
        check(evictions == 4, "seg8m cap=1 evictions==4");
    }
    // cap=3, 7 pushes => evict 0,1,2,3 in FIFO order; keep 4,5,6.
    {
        std::vector<Entry> cache;
        int destroy_order[16] = {};
        int destroy_n = 0;
        uint64_t evictions = 0;
        const int cap = 3;
        for (int i = 0; i < 7; ++i) {
            if (cap > 0 && cache.size() >= static_cast<size_t>(cap)) {
                if (!cache.empty() && cache.front().exec.id >= 0) {
                    destroy_order[destroy_n++] = cache.front().exec.id;
                }
                if (!cache.empty()) { cache.erase(cache.begin()); ++evictions; }
            }
            cache.push_back(Entry{i, FakeExec{i, false}});
        }
        check(destroy_n == 4, "seg8m cap=3 destroys 4");
        check(destroy_order[0] == 0, "seg8m FIFO evict order[0]==0");
        check(destroy_order[1] == 1, "seg8m FIFO evict order[1]==1");
        check(destroy_order[2] == 2, "seg8m FIFO evict order[2]==2");
        check(destroy_order[3] == 3, "seg8m FIFO evict order[3]==3");
        check(cache.size() == 3, "seg8m cap=3 final size==3");
        check(cache[0].exec.id == 4, "seg8m cap=3 keeps 4");
        check(cache[1].exec.id == 5, "seg8m cap=3 keeps 5");
        check(cache[2].exec.id == 6, "seg8m cap=3 keeps 6");
        check(evictions == 4, "seg8m cap=3 evictions==4");
    }
    // cap larger than pushes => no evictions.
    {
        auto [leaked, destroyed, live, evictions] = run_case(32, 10);
        check(leaked == 0, "seg8m cap=32 no leaks when under cap");
        check(destroyed == 0, "seg8m cap=32 no destroys under cap");
        check(live == 10, "seg8m cap=32 keeps all under cap");
        check(evictions == 0, "seg8m cap=32 no evictions under cap");
    }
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
    test_sysfs_vram_reader_mock();
    test_effective_min_hip_sysfs_policy();
    test_settings_registry_unique();
    test_w140c_clamps_and_recovered_mib();
    test_w140c_extra_signal_trim_trigger();
    test_w140c_seg8m_fifo_eviction_plan();

    if (g_fails != 0) {
        std::printf("FAIL: %d/%d checks failed\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_checks);
    return 0;
}
