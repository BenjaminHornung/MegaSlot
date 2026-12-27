// nefon_platform.hpp -- W52: one shared, testable runtime-kind probe for the whole engine.
//
// Why this exists: WSL2 ROCm (/dev/dxg, no /dev/kfd) needs workarounds that native Linux must not
// pay for, and several W52 features (MFlashKV O_DIRECT double buffering, session O_DIRECT base
// checkpoints) are safe only on native Linux. Before this header the probe lived inline in
// nemochonk_kernels.cu (`is_wsl2_dxg`), so every new caller risked a second, divergent definition.
// There must be exactly one answer to "are we on WSL2", and it must be unit-testable without a
// second machine -- hence the pure detect_runtime() that takes its inputs as arguments.
//
// Header-only, no dependency on any other nefon header, so it can be included from .cu and .cpp
// translation units alike.
#ifndef NEFON_PLATFORM_HPP
#define NEFON_PLATFORM_HPP

#include <cstdio>
#include <string>
#include <string_view>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace hf {
namespace platform {

// Exactly one of {wsl2, native_linux, windows} is expected to be true in practice, but an
// *unknown* runtime deliberately sets none of them: callers that ask is_native_linux() then get
// `false` and stay on the conservative path. See detect_runtime() for the fail-closed rule.
struct RuntimeKind {
    bool wsl2;
    bool native_linux;
    bool windows;
};

namespace detail {

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

// Case-insensitive substring search. Deliberately ASCII-only and locale-free: /proc/version is
// ASCII, and std::tolower on a plain `char` is a classic UB trap for bytes >= 0x80.
constexpr bool icontains(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (hay.size() < needle.size()) return false;
    const std::size_t last = hay.size() - needle.size();
    for (std::size_t i = 0; i <= last; ++i) {
        std::size_t j = 0;
        while (j < needle.size() && ascii_lower(hay[i + j]) == ascii_lower(needle[j])) ++j;
        if (j == needle.size()) return true;
    }
    return false;
}

inline std::string read_small_file(const char* path) noexcept {
    std::string out;
#if !defined(_WIN32)
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return out;
    char buf[512];
    const std::size_t n = std::fread(buf, 1u, sizeof(buf), fp);
    (void)std::fclose(fp);
    if (n > 0u) out.assign(buf, n);
#else
    (void)path;
#endif
    return out;
}

inline bool path_exists(const char* path) noexcept {
#if !defined(_WIN32)
    return ::access(path, F_OK) == 0;
#else
    (void)path;
    return false;
#endif
}

}  // namespace detail

// Pure, side-effect-free runtime classification -- the single source of truth, and the only part
// the unit tests need to drive.
//
//   proc_version : contents of /proc/version        ("" when unreadable)
//   osrelease    : contents of /proc/sys/kernel/osrelease ("" when unreadable)
//   has_dxg      : access("/dev/dxg", F_OK) == 0
//   has_kfd      : access("/dev/kfd", F_OK) == 0
//
// WSL1 reports "Microsoft", WSL2 reports "microsoft-standard-WSL2"; both are treated as wsl2 here
// because the only thing callers care about is "not native Linux, use the conservative path".
// The /dev/dxg-without-/dev/kfd test is kept as an independent fallback so a future WSL kernel
// that stops advertising itself in /proc/version is still caught (this is the exact predicate
// nemochonk_kernels.cu:18351 uses today).
//
// FAIL-CLOSED: if /proc/version is unreadable we cannot prove we are on native Linux, so
// native_linux stays false. An unknown runtime must behave like WSL2, never like native.
// This function never reports `windows`; runtime() sets that from the compile target.
constexpr RuntimeKind detect_runtime(std::string_view proc_version,
                                     std::string_view osrelease,
                                     bool has_dxg,
                                     bool has_kfd) noexcept {
    RuntimeKind rk{false, false, false};
    const bool readable = !proc_version.empty();
    const bool microsoft_tagged =
        detail::icontains(proc_version, "microsoft") || detail::icontains(proc_version, "wsl") ||
        detail::icontains(osrelease, "microsoft") || detail::icontains(osrelease, "wsl");
    const bool dxg_without_kfd = has_dxg && !has_kfd;
    rk.wsl2 = microsoft_tagged || dxg_without_kfd;
    rk.native_linux = readable && !rk.wsl2;
    return rk;
}

// Probed once per process; function-local static initialisation is thread-safe since C++11.
inline const RuntimeKind& runtime() noexcept {
    static const RuntimeKind rk = []() noexcept -> RuntimeKind {
#if defined(_WIN32)
        return RuntimeKind{false, false, true};
#else
        const std::string pv = detail::read_small_file("/proc/version");
        const std::string os = detail::read_small_file("/proc/sys/kernel/osrelease");
        return detect_runtime(pv, os, detail::path_exists("/dev/dxg"), detail::path_exists("/dev/kfd"));
#endif
    }();
    return rk;
}

inline bool is_wsl2() noexcept         { return runtime().wsl2; }
inline bool is_native_linux() noexcept { return runtime().native_linux; }
inline bool is_windows() noexcept      { return runtime().windows; }

constexpr const char* runtime_name(const RuntimeKind& rk) noexcept {
    if (rk.windows) return "windows";
    if (rk.wsl2) return "wsl2";
    if (rk.native_linux) return "native-linux";
    return "unknown";
}
inline const char* runtime_name() noexcept { return runtime_name(runtime()); }

// -------------------------------------------------------------------------------------------
// Native-Linux feature gate (spec section 2.4).
//
// Two independent clauses, and the distinction matters:
//   1. The *default* follows the runtime -- a native-Linux box turns the feature on with no env
//      set at all, so it cannot be forgotten.
//   2. A *hard gate* -- on anything that is not native Linux the feature stays off even when the
//      env var explicitly says 1, unless force_wsl is also set. Setting the knob on WSL2 must not
//      be enough to arm an O_DIRECT path that WSL2 cannot honour.
//
//   env_explicit : the env var was present at all
//   env_val      : its parsed boolean value (ignored when env_explicit is false)
//   force_wsl    : the companion ..._FORCE_WSL escape hatch
//
// The RuntimeKind overload is what the tests drive; the 3-argument form is the production entry
// point and simply supplies runtime().
constexpr bool resolve_native_linux_feature(const RuntimeKind& rk,
                                            bool env_explicit,
                                            bool env_val,
                                            bool force_wsl) noexcept {
    const bool wanted = env_explicit ? env_val : rk.native_linux;
    const bool permitted = rk.native_linux || force_wsl;
    return wanted && permitted;
}

inline bool resolve_native_linux_feature(bool env_explicit, bool env_val, bool force_wsl) noexcept {
    return resolve_native_linux_feature(runtime(), env_explicit, env_val, force_wsl);
}

// Human-readable justification for the banner, so a silent mis-detection is never invisible.
constexpr const char* resolve_native_linux_feature_reason(const RuntimeKind& rk,
                                                          bool env_explicit,
                                                          bool env_val,
                                                          bool force_wsl) noexcept {
    const bool wanted = env_explicit ? env_val : rk.native_linux;
    if (!wanted) return env_explicit ? "disabled by env" : "default off (runtime is not native Linux)";
    if (rk.native_linux) return env_explicit ? "enabled by env on native Linux" : "default on (native Linux)";
    if (force_wsl) return "forced on by FORCE_WSL override";
    return "blocked: not native Linux and FORCE_WSL is not set";
}

// Emits the runtime banner exactly once. Keep this called from engine init so every log states
// which branch ran.
inline void log_platform_banner_once() noexcept {
    static const bool once = []() noexcept {
        const RuntimeKind& rk = runtime();
        std::fprintf(stderr, "[platform] runtime=%s (wsl2=%d native_linux=%d windows=%d)\n",
                     runtime_name(rk), rk.wsl2 ? 1 : 0, rk.native_linux ? 1 : 0, rk.windows ? 1 : 0);
        return true;
    }();
    (void)once;
}

}  // namespace platform
}  // namespace hf

#endif  // NEFON_PLATFORM_HPP
