#pragma once

// MegaSlot / legacy Nefon environment-variable compatibility helper.
//
// Canonical names are MEGASLOT_*; the historical NEFON_* spelling remains a
// transparent fallback so existing scripts and Colab notebooks keep working.
// If both are set, MEGASLOT_* wins. Callers pass the legacy NEFON_* name:
//     const char* v = hf::env::get("NEFON_MTP_NANOSPEC");
// Non-NEFON names are forwarded to std::getenv() unchanged.

#include <cstdlib>
#include <cstring>
#include <string>

namespace hf {
namespace env {

// "NEFON_FOO" -> "MEGASLOT_FOO"; any other name is returned unchanged.
inline std::string primary_name(const char* legacy_name) {
    if (legacy_name == nullptr) return std::string();
    if (std::strncmp(legacy_name, "NEFON_", 6) == 0)
        return std::string("MEGASLOT_") + (legacy_name + 6);
    return std::string(legacy_name);
}

inline bool is_legacy_name(const char* name) {
    return name != nullptr && std::strncmp(name, "NEFON_", 6) == 0;
}

// Returns MEGASLOT_<suffix> when set (even to the empty string, matching
// std::getenv's present-vs-absent contract), else NEFON_<suffix>, else nullptr.
inline const char* get(const char* legacy_name) {
    if (legacy_name == nullptr) return nullptr;
    if (std::strncmp(legacy_name, "NEFON_", 6) == 0) {
        char buf[256];
        const size_t suffix_len = std::strlen(legacy_name + 6);
        if (9 + suffix_len + 1 <= sizeof(buf)) {
            std::memcpy(buf, "MEGASLOT_", 9);
            std::memcpy(buf + 9, legacy_name + 6, suffix_len + 1);
            if (const char* v = std::getenv(buf)) return v;
        } else {
            const std::string primary = primary_name(legacy_name);
            if (const char* v = std::getenv(primary.c_str())) return v;
        }
    }
    return std::getenv(legacy_name);
}

// Writes both the primary MEGASLOT_* name and the legacy NEFON_* name so the
// settings registry, engine readers and external legacy scripts agree.
inline void set(const char* legacy_name, const char* value) {
    if (legacy_name == nullptr) return;
    const std::string primary = primary_name(legacy_name);
#if defined(_WIN32)
    if (primary != legacy_name) _putenv_s(primary.c_str(), value);
    _putenv_s(legacy_name, value);
#else
    if (primary != legacy_name) setenv(primary.c_str(), value, 1);
    setenv(legacy_name, value, 1);
#endif
}

// Clears both the primary and legacy spellings (on Windows _putenv_s(name, "")
// removes the variable, matching POSIX unsetenv).
inline void unset(const char* legacy_name) {
    if (legacy_name == nullptr) return;
    const std::string primary = primary_name(legacy_name);
#if defined(_WIN32)
    if (primary != legacy_name) _putenv_s(primary.c_str(), "");
    _putenv_s(legacy_name, "");
#else
    if (primary != legacy_name) unsetenv(primary.c_str());
    unsetenv(legacy_name);
#endif
}

}  // namespace env
}  // namespace hf
