// test_nefon_platform.cpp -- W52 Part A unit tests for hf::platform.
//
// Everything here drives the pure detect_runtime()/resolve_native_linux_feature() overloads, so the
// WSL2 and native-Linux branches are both covered from a single machine. The strings are the real
// ones: WSL2 and WSL1 /proc/version first lines, and a stock Pop!_OS 22.04 kernel.
#include "nefon_platform.hpp"

#include <cstdio>
#include <string_view>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  FAIL: %s\n", what);
    }
}

constexpr std::string_view kWsl2 =
    "Linux version 5.15.167.4-microsoft-standard-WSL2 (root@f9c826d3017f) "
    "(gcc (GCC) 11.2.0, GNU ld (GNU Binutils) 2.37) #1 SMP Tue Nov 5 00:21:55 UTC 2024";
constexpr std::string_view kWsl2Osrelease = "5.15.167.4-microsoft-standard-WSL2";

constexpr std::string_view kWsl1 =
    "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) "
    "(gcc version 5.4.0 (GCC) ) #1237-Microsoft Sat Sep 11 14:32:00 PST 2021";
constexpr std::string_view kWsl1Osrelease = "4.4.0-19041-Microsoft";

constexpr std::string_view kPopOs =
    "Linux version 6.9.3-76060903-generic (buildd@pop-os) "
    "(x86_64-linux-gnu-gcc-12 (Ubuntu 12.3.0-1ubuntu1~22.04) 12.3.0, GNU ld (GNU Binutils) 2.38) "
    "#202405312129~1718976131~22.04~1c5a008 SMP PREEMPT_DYNAMIC";
constexpr std::string_view kPopOsOsrelease = "6.9.3-76060903-generic";

using hf::platform::RuntimeKind;
using hf::platform::detect_runtime;
using hf::platform::resolve_native_linux_feature;
using hf::platform::resolve_native_linux_feature_reason;
using hf::platform::runtime_name;

void test_wsl2() {
    // Real WSL2 ROCm: /dev/dxg present, /dev/kfd absent.
    const RuntimeKind rk = detect_runtime(kWsl2, kWsl2Osrelease, true, false);
    check(rk.wsl2, "wsl2: wsl2 is true");
    check(!rk.native_linux, "wsl2: native_linux is false");
    check(!rk.windows, "wsl2: windows is false");
    check(std::string_view(runtime_name(rk)) == "wsl2", "wsl2: runtime_name");

    // Same kernel string but neither device node -- /proc/version alone must be enough.
    const RuntimeKind no_dev = detect_runtime(kWsl2, kWsl2Osrelease, false, false);
    check(no_dev.wsl2, "wsl2: detected from /proc/version with no device nodes");
    check(!no_dev.native_linux, "wsl2: native_linux false with no device nodes");

    // osrelease alone (hypothetical /proc/version without the tag) must also catch it.
    const RuntimeKind osr_only = detect_runtime("Linux version 5.15.167.4", kWsl2Osrelease, false, false);
    check(osr_only.wsl2, "wsl2: detected from osrelease alone");
}

void test_wsl1() {
    const RuntimeKind rk = detect_runtime(kWsl1, kWsl1Osrelease, false, false);
    check(rk.wsl2, "wsl1: classified as wsl2 (conservative path)");
    check(!rk.native_linux, "wsl1: native_linux is false");
    // Case-insensitivity is the whole point: WSL1 capitalises Microsoft, WSL2 does not.
    check(hf::platform::detail::icontains(kWsl1, "microsoft"), "wsl1: icontains is case-insensitive");
    check(hf::platform::detail::icontains(kWsl2, "Microsoft"), "wsl2: icontains is case-insensitive");
}

void test_native_pop_os() {
    // Native ROCm: /dev/kfd present, /dev/dxg absent.
    const RuntimeKind rk = detect_runtime(kPopOs, kPopOsOsrelease, false, true);
    check(!rk.wsl2, "pop_os: wsl2 is false");
    check(rk.native_linux, "pop_os: native_linux is true");
    check(!rk.windows, "pop_os: windows is false");
    check(std::string_view(runtime_name(rk)) == "native-linux", "pop_os: runtime_name");

    // A CPU-only native box has neither node and must still read as native Linux.
    const RuntimeKind headless = detect_runtime(kPopOs, kPopOsOsrelease, false, false);
    check(headless.native_linux, "pop_os: native_linux with no GPU device nodes");

    // "76060903" contains neither "microsoft" nor "wsl" -- guard against a sloppy substring rule.
    check(!hf::platform::detail::icontains(kPopOs, "wsl"), "pop_os: no spurious wsl match");
}

void test_unreadable_fails_closed() {
    const RuntimeKind rk = detect_runtime("", "", false, false);
    check(!rk.native_linux, "unreadable: native_linux is false (fail-closed)");
    check(!rk.wsl2, "unreadable: wsl2 is false");
    check(!rk.windows, "unreadable: windows is false");
    check(std::string_view(runtime_name(rk)) == "unknown", "unreadable: runtime_name is unknown");

    // An unreadable /proc/version must not become "native" just because osrelease happens to parse.
    const RuntimeKind osr = detect_runtime("", kPopOsOsrelease, false, true);
    check(!osr.native_linux, "unreadable: osrelease alone does not prove native Linux");

    // ...and the feature gate must therefore refuse even an explicit =1.
    check(!resolve_native_linux_feature(rk, true, true, false),
          "unreadable: explicit env=1 is still blocked without force");
    check(resolve_native_linux_feature(rk, true, true, true),
          "unreadable: force_wsl overrides the block");
}

void test_dxg_without_kfd_fallback() {
    // The independent fallback: a future WSL kernel that stops tagging /proc/version.
    const RuntimeKind rk = detect_runtime(kPopOs, kPopOsOsrelease, true, false);
    check(rk.wsl2, "dxg_fallback: dxg-without-kfd forces wsl2 despite a clean /proc/version");
    check(!rk.native_linux, "dxg_fallback: native_linux is false");

    // Both nodes present (an odd but conceivable native setup) is NOT the WSL signature.
    const RuntimeKind both = detect_runtime(kPopOs, kPopOsOsrelease, true, true);
    check(!both.wsl2, "dxg_fallback: dxg AND kfd is not the WSL signature");
    check(both.native_linux, "dxg_fallback: dxg AND kfd reads as native Linux");
}

// All 8 combinations of (env_explicit, env_val, force_wsl), on both runtimes.
void test_resolve_truth_table() {
    const RuntimeKind native = detect_runtime(kPopOs, kPopOsOsrelease, false, true);
    const RuntimeKind wsl = detect_runtime(kWsl2, kWsl2Osrelease, true, false);

    struct Row {
        bool env_explicit;
        bool env_val;
        bool force_wsl;
        bool want_native;
        bool want_wsl;
    };
    // Two independent clauses, and the asymmetry between them is the whole design:
    //
    //   REQUEST    = env_explicit ? env_val : rk.native_linux   (the default follows the runtime)
    //   PERMISSION = rk.native_linux || force_wsl               (force_wsl only unblocks)
    //
    // force_wsl grants permission; it does NOT request the feature. So FORCE_WSL=1 with the
    // feature knob unset leaves the feature OFF on WSL2, because the runtime default there is
    // "no". That matters: the other reading would let a stale FORCE_WSL=1 in a shell profile
    // silently arm an O_DIRECT path on a runtime that cannot honour it -- precisely what this
    // gate exists to prevent. Arming on WSL2 therefore needs BOTH an explicit =1 and the force.
    //
    // want_native: default-on unless explicitly disabled; force_wsl is irrelevant on native.
    // want_wsl   : on only when explicitly requested AND forced.
    static constexpr Row kRows[8] = {
        {false, false, false, true,  false},  // unset,              no force -> native on, wsl off
        {false, false, true,  true,  false},  // unset,              force    -> no request on wsl
        {false, true,  false, true,  false},  // unset (env_val ignored when not explicit)
        {false, true,  true,  true,  false},  // unset,              force    -> still no request
        {true,  false, false, false, false},  // explicit 0          -> off everywhere
        {true,  false, true,  false, false},  // explicit 0 beats force
        {true,  true,  false, true,  false},  // explicit 1          -> on native, BLOCKED on wsl
        {true,  true,  true,  true,  true },  // explicit 1 + force  -> on everywhere
    };
    for (int i = 0; i < 8; ++i) {
        const Row& r = kRows[i];
        const bool got_native = resolve_native_linux_feature(native, r.env_explicit, r.env_val, r.force_wsl);
        const bool got_wsl = resolve_native_linux_feature(wsl, r.env_explicit, r.env_val, r.force_wsl);
        if (got_native != r.want_native || got_wsl != r.want_wsl) {
            std::fprintf(stderr,
                         "  row %d (explicit=%d val=%d force=%d): native got=%d want=%d, "
                         "wsl got=%d want=%d\n",
                         i, r.env_explicit ? 1 : 0, r.env_val ? 1 : 0, r.force_wsl ? 1 : 0,
                         got_native ? 1 : 0, r.want_native ? 1 : 0, got_wsl ? 1 : 0, r.want_wsl ? 1 : 0);
        }
        check(got_native == r.want_native, "truth_table: native-Linux row");
        check(got_wsl == r.want_wsl, "truth_table: wsl2 row");
    }

    // The single most important row, called out explicitly because it is the safety property:
    check(!resolve_native_linux_feature(wsl, true, true, false),
          "truth_table: env=1 on WSL2 without FORCE_WSL stays OFF");
    check(std::string_view(resolve_native_linux_feature_reason(wsl, true, true, false)) ==
              "blocked: not native Linux and FORCE_WSL is not set",
          "truth_table: reason string for the blocked case");
    check(std::string_view(resolve_native_linux_feature_reason(native, false, false, false)) ==
              "default on (native Linux)",
          "truth_table: reason string for the default-on case");

    // The companion safety property: force alone is not a request.
    check(!resolve_native_linux_feature(wsl, false, false, true),
          "truth_table: FORCE_WSL alone does not arm the feature on WSL2");
    check(std::string_view(resolve_native_linux_feature_reason(wsl, false, false, true)) ==
              "default off (runtime is not native Linux)",
          "truth_table: reason string when force is set but nothing requested it");
    // ...and force is a no-op on native Linux, where permission is already granted.
    for (int e = 0; e < 2; ++e) {
        for (int v = 0; v < 2; ++v) {
            check(resolve_native_linux_feature(native, e != 0, v != 0, false) ==
                      resolve_native_linux_feature(native, e != 0, v != 0, true),
                  "truth_table: force_wsl is a no-op on native Linux");
        }
    }
}

void test_live_runtime_is_self_consistent() {
    // No assertion about *which* runtime we are on -- only that the cached probe is coherent and
    // that at most one kind is reported.
    const RuntimeKind& rk = hf::platform::runtime();
    const int n = (rk.wsl2 ? 1 : 0) + (rk.native_linux ? 1 : 0) + (rk.windows ? 1 : 0);
    check(n <= 1, "live: at most one runtime kind is set");
    check(hf::platform::is_wsl2() == rk.wsl2, "live: is_wsl2 matches runtime()");
    check(hf::platform::is_native_linux() == rk.native_linux, "live: is_native_linux matches runtime()");
    check(&hf::platform::runtime() == &rk, "live: runtime() is cached (same address)");
    std::fprintf(stderr, "  [info] live runtime = %s\n", hf::platform::runtime_name());
}

}  // namespace

int main() {
    test_wsl2();
    test_wsl1();
    test_native_pop_os();
    test_unreadable_fails_closed();
    test_dxg_without_kfd_fallback();
    test_resolve_truth_table();
    test_live_runtime_is_self_consistent();
    hf::platform::log_platform_banner_once();
    hf::platform::log_platform_banner_once();  // must print exactly once

    std::fprintf(stderr, "test_nefon_platform: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
