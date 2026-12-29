#pragma once

// ============================================================================
// W4D-4: Opt-in Tombstone-Journal HTTP/state bridge API contract
//        (GET /api/tombstone/status, POST /api/tombstone/apply)
//
// Framework-agnostic bridge between the HTTP server's route dispatcher and the
// W4C-3 tombstone-journal building blocks (nemochonk_tombstone_journal.hpp).
// Pure C++20, host-only, zero external dependencies (no httplib / nlohmann):
// requests and responses are plain structs plus compact hand-built JSON strings.
//
// Opt-in semantics (NEFON_TOMBSTONE_JOURNAL, read via env_compat.hpp so the
// MEGASLOT_TOMBSTONE_JOURNAL spelling wins when both are set):
//   unset / "" / "0" / "false" / "off" / "no"  (case-insensitive, trimmed)
//       -> disabled. Handlers are strict no-ops: deterministic minimal JSON,
//          HTTP 200, no state allocation, no file IO, no mutex acquisition.
//   "1" / "on" / "true" / "yes"
//       -> enabled, in-memory only (snapshot_path empty, no file IO unless the
//          caller explicitly configures persistence).
//   any other non-empty value (e.g. "/var/lib/nefon/tombstones")
//       -> enabled with that directory as snapshot_path, load_on_init=true,
//          persist_on_close=true.
//
// Route contract (schema tag "nemochonk.tombstone-http/v1"):
//   GET  /api/tombstone/status -> 200 status JSON (fields documented on
//       handle_status). Disabled: 200 with "enabled":false and zeroed counters.
//   POST /api/tombstone/apply  -> 200 apply JSON, or 4xx error JSON:
//       400 invalid request (bad JSON, bad field types, empty/reversed/
//           oversize/out-of-range/unaligned spans, unknown schema_version,
//           invalid field combinations, append_tokens over kMaxAppendTokens,
//           missing start_offset/end_offset when dead_spans is not given),
//       404 unknown_file (file_path was never ingested),
//       405 method_not_allowed (wrong method on a known route).
//   Any other path -> route_dispatch returns std::nullopt (caller's own 404).
//   Body cap: kMaxJsonBodyBytes (256 KiB). Disabled bridge: strict no-op —
//   the deterministic 200 "enabled":false body is returned BEFORE the body is
//   looked at, so invalid/oversize JSON still gets the identical response.
//
// Idempotency (Opus Audit Window #2 P2-3 + Audit2b A5b/c/d): clients that
// retry POST apply MUST send a unique "request_id" string (<= kMaxRequestIdBytes
// = 128 bytes; longer ids are rejected with 400 invalid_field). The first
// execution stores its response under that key together with a fingerprint of
// the request fields (file/range/revive/dry_run/append/scores/attention); any
// retry with the same key AND matching fingerprint returns the stored response
// with "idempotent_replay":true and performs NO mutation — a retried revive can
// no longer append a second live copy. A retry with the same key but DIFFERENT
// fields is rejected with 409 idempotency_conflict and mutates nothing. The key
// cache holds at most kMaxIdempotencyKeys entries; when full, the OLDEST key is
// evicted (FIFO) so new keys stay idempotent — a retry of an evicted key
// re-executes (documented trade-off; range-level idempotency still makes
// re-applied tombstones no-ops, but a re-executed revive appends again).
// Keys (and their fingerprints, as "rfp") are persisted in the op log and
// rebuilt on snapshot replay; entries rebuilt from pre-Audit2b snapshots
// without "rfp" accept any retry (legacy wildcard). dry_run requests neither
// consult nor populate the key cache; without a request_id the historical
// execute-every-time behavior is unchanged.
//
// dry_run honesty (Opus Audit Window #2 P2-2): a dry_run response reports the
// would-be tombstoned/appended counts AND the computed downstream impact
// (evaluated on a throwaway copy of the reverse-attention index) and the
// certificate result (via the pure verify_zero_change_certificate against the
// CURRENT bitmap). No state, no certificate counter, and no revidx counter is
// mutated by a dry_run.
//
// Token model: files are registered through ingest_file() (C++ API, called by
// the engine at repository load time). Each ingest appends one journal span at
// the current token tail; the bridge assigns internal per-file line ordinals
// so AppendOnlyHunkJournal::apply_edit supersedes exactly the covered spans.
// HTTP apply speaks pure absolute token offsets [start_offset, end_offset).
// Tombstone granularity == ingest span granularity: a range that partially
// overlaps a live span is rejected with 400 "unaligned_span".
//
// Invariant maintained by the bridge: bitmap dead bits == union of inactive
// spans' token ranges (all tombstoning goes through apply_edit).
//
// Revive (revive=true) is append-only restoration: the journal header exposes
// no per-bit clear on TombstoneBitmap, so revive appends a live replacement
// hunk of (end-start) tokens at the journal tail plus an erratum entry; the
// original tombstoned bits intentionally remain set (append-only invariant).
//
// Persistence: the journal header exposes no serialize APIs, so the bridge
// persists an append-only operation log (event sourcing) as JSON
// (tombstone_http_snapshot.json inside snapshot_path). load replays the ops
// through the same public code paths into a fresh state and swaps on success,
// so a round-trip is bit-exact and a corrupt/missing snapshot fails cleanly
// without touching live state.
//
// Snapshot hardening (Opus Audit Window #2 P2-5): only a genuine ENOENT means
// "no snapshot" — any other status error (permission denied, ENOTDIR, ...) is
// surfaced so a load failure can never be mistaken for a fresh start that
// close() would then overwrite. Saves enforce kMaxSnapshotBytes BEFORE
// writing (a pre-existing good snapshot is never clobbered), fsync the tmp
// file before the rename, and fsync the directory after it. Loads size-check
// the file before reading, bound revidx edge block ids by the replayed token
// space before allocating, apply the same ingest/append limits as the live
// path during replay, and convert any replay exception into a clean failure.
//
// Thread safety: an atomic enabled flag gives a lock-free disabled fast path;
// all enabled operations serialize on an internal mutex.
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_tombstone_journal.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// fsync helpers for the snapshot rename dance (Opus Audit Window #2 P2-5).
#if defined(_MSC_VER)
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {

// ---- contract constants ----------------------------------------------------

inline constexpr const char* kTombstoneHttpSchema = "nemochonk.tombstone-http/v1";
inline constexpr const char* kTombstoneHttpSnapshotSchema =
    "nemochonk.tombstone-http/snapshot/v1";
inline constexpr const char* kTombstoneStatusPath = "/api/tombstone/status";
inline constexpr const char* kTombstoneApplyPath = "/api/tombstone/apply";
inline constexpr const char* kTombstoneJournalEnvVar = "NEFON_TOMBSTONE_JOURNAL";
inline constexpr const char* kTombstoneSnapshotFileName =
    "tombstone_http_snapshot.json";

// Opus Audit Window #2 P1 + P2-4: ONE shared per-call token limit used by
// ingest_file token counts, apply span lengths, and append_tokens — the three
// limits must never disagree. 1 Mi tokens per call bounds the per-request
// bitmap growth to 128 KiB and keeps every allocation attacker-bounded.
inline constexpr uint64_t kMaxSpanTokens = 1ull << 20;
// Backward-compatible aliases; single source of truth is kMaxSpanTokens.
inline constexpr uint64_t kMaxIngestTokens = kMaxSpanTokens;
inline constexpr uint64_t kMaxApplySpanTokens = kMaxSpanTokens;
inline constexpr uint64_t kMaxAppendTokens = kMaxSpanTokens;
inline constexpr size_t kMaxCertScores = 1ull << 20;          // certificate input
// Opus Audit Window #2 P2-6: route body cap lowered from 64 MiB to 256 KiB so
// a small body can no longer expand into a multi-GB parser tree. Large score
// vectors must go through the C++ API (run_certificate), not the JSON route.
inline constexpr size_t kMaxJsonBodyBytes = 256ull << 10;     // route body cap
inline constexpr size_t kMaxSnapshotBytes = 256ull << 20;     // snapshot file cap
// Opus Audit Window #2 P2-3: cap on remembered request_id idempotency keys.
inline constexpr size_t kMaxIdempotencyKeys = 4096;
// Audit2b A5d: cap on the request_id (idempotency key) length in bytes so an
// oversized key can never enter the key cache or the persisted op log.
inline constexpr size_t kMaxRequestIdBytes = 128;
inline constexpr int kJsonMaxDepth = 64;

// ============================================================================
// detail: minimal JSON parser/writer + env opt-in classification
// ============================================================================
namespace tombstone_http_detail {

struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;  // String: decoded value. Number: raw literal text.
    std::vector<JsonValue> elements;                     // Array
    std::vector<std::pair<std::string, JsonValue>> members;  // Object

    JsonValue() = default;
    JsonValue(const JsonValue&) = default;
    JsonValue(JsonValue&&) noexcept = default;
    JsonValue& operator=(const JsonValue&) = default;
    JsonValue& operator=(JsonValue&&) noexcept = default;
    inline ~JsonValue();

    inline const JsonValue* find(std::string_view key) const;
};

inline JsonValue::~JsonValue() = default;

inline const JsonValue* JsonValue::find(std::string_view key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    for (const auto& kv : members) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : in_(input) {}

    // Parses exactly one JSON value and requires full input consumption.
    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out, 0)) {
            return false;
        }
        skip_ws();
        return pos_ == in_.size();
    }

private:
    std::string_view in_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < in_.size() &&
               (in_[pos_] == ' ' || in_[pos_] == '\t' || in_[pos_] == '\n' ||
                in_[pos_] == '\r')) {
            ++pos_;
        }
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kJsonMaxDepth) {
            return false;
        }
        skip_ws();
        if (pos_ >= in_.size()) {
            return false;
        }
        const char c = in_[pos_];
        switch (c) {
            case '{': return parse_object(out, depth);
            case '[': return parse_array(out, depth);
            case '"':
                out.type = JsonValue::Type::String;
                return parse_string(out.text);
            case 't': return parse_literal("true", out, JsonValue::Type::Bool, true);
            case 'f': return parse_literal("false", out, JsonValue::Type::Bool, false);
            case 'n': return parse_literal("null", out, JsonValue::Type::Null, false);
            default: return parse_number(out);
        }
    }

    bool parse_literal(const char* lit, JsonValue& out, JsonValue::Type t,
                       bool b) {
        const size_t n = std::strlen(lit);
        if (in_.size() - pos_ < n || in_.substr(pos_, n) != lit) {
            return false;
        }
        pos_ += n;
        out.type = t;
        out.boolean = b;
        return true;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& cp) {
        if (in_.size() - pos_ < 4) {
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex_val(in_[pos_ + static_cast<size_t>(i)]);
            if (h < 0) {
                return false;
            }
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        pos_ += 4;
        cp = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800u) {
            out += static_cast<char>(0xC0u | (cp >> 6));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out += static_cast<char>(0xE0u | (cp >> 12));
            out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        } else {
            out += static_cast<char>(0xF0u | (cp >> 18));
            out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
            out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        }
    }

    bool parse_string(std::string& out) {
        if (pos_ >= in_.size() || in_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < in_.size()) {
            const char c = in_[pos_];
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= in_.size()) {
                    return false;
                }
                const char e = in_[pos_];
                ++pos_;
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            in_.size() - pos_ >= 6 && in_[pos_] == '\\' &&
                            in_[pos_ + 1] == 'u') {
                            const size_t save = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) +
                                     (lo - 0xDC00u);
                            } else {
                                pos_ = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
                continue;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return false;  // raw control characters are invalid JSON
            }
            out += c;
            ++pos_;
        }
        return false;  // unterminated string
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (pos_ < in_.size() && in_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= in_.size()) {
            return false;
        }
        if (in_[pos_] == '0') {
            ++pos_;
        } else if (in_[pos_] >= '1' && in_[pos_] <= '9') {
            while (pos_ < in_.size() && is_digit(in_[pos_])) {
                ++pos_;
            }
        } else {
            return false;
        }
        if (pos_ < in_.size() && in_[pos_] == '.') {
            ++pos_;
            if (pos_ >= in_.size() || !is_digit(in_[pos_])) {
                return false;
            }
            while (pos_ < in_.size() && is_digit(in_[pos_])) {
                ++pos_;
            }
        }
        if (pos_ < in_.size() && (in_[pos_] == 'e' || in_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < in_.size() && (in_[pos_] == '+' || in_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= in_.size() || !is_digit(in_[pos_])) {
                return false;
            }
            while (pos_ < in_.size() && is_digit(in_[pos_])) {
                ++pos_;
            }
        }
        out.type = JsonValue::Type::Number;
        out.text = std::string(in_.substr(start, pos_ - start));
        out.number = std::strtod(out.text.c_str(), nullptr);
        return true;
    }

    bool parse_array(JsonValue& out, int depth) {
        ++pos_;  // '['
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth + 1)) {
                return false;
            }
            out.elements.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= in_.size()) {
                return false;
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
    }

    bool parse_object(JsonValue& out, int depth) {
        ++pos_;  // '{'
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != '"') {
                return false;
            }
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != ':') {
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth + 1)) {
                return false;
            }
            out.members.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= in_.size()) {
                return false;
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
    }
};

// Strict typed accessors (used by the route body decoder and snapshot loader).
inline bool json_as_u64(const JsonValue& v, uint64_t& out) {
    if (v.type != JsonValue::Type::Number || v.text.empty()) {
        return false;
    }
    const char* beg = v.text.data();
    const char* end = beg + v.text.size();
    const auto r = std::from_chars(beg, end, out);
    // Rejects negatives, fractions, exponents and trailing garbage.
    return r.ec == std::errc() && r.ptr == end;
}

inline bool json_as_bool(const JsonValue& v, bool& out) {
    if (v.type != JsonValue::Type::Bool) {
        return false;
    }
    out = v.boolean;
    return true;
}

inline bool json_as_string(const JsonValue& v, std::string& out) {
    if (v.type != JsonValue::Type::String) {
        return false;
    }
    out = v.text;
    return true;
}

inline bool json_as_double(const JsonValue& v, double& out) {
    if (v.type != JsonValue::Type::Number) {
        return false;
    }
    out = v.number;
    return true;
}

// ---- JSON writer -----------------------------------------------------------

inline void json_write_string(std::string& out, std::string_view s) {
    out += '"';
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    out += '"';
}

inline std::string json_fmt_double(double v) {
    if (!std::isfinite(v)) {
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return std::string(buf);
}

inline std::string json_bool(bool b) { return b ? "true" : "false"; }

// ---- env opt-in classification ---------------------------------------------

enum class OptInKind : uint8_t { Unset, Disabled, EnabledDefault, EnabledPath };

inline std::string trim_copy(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' ||
                     s[b] == '\r' || s[b] == '\f' || s[b] == '\v')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' ||
                     s[e - 1] == '\r' || s[e - 1] == '\f' || s[e - 1] == '\v')) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

inline std::string lower_copy(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

// raw == nullptr -> Unset. Falsy tokens -> Disabled. Truthy tokens ->
// EnabledDefault. Anything else non-empty -> EnabledPath (value_out = trimmed).
inline OptInKind classify_opt_in(const char* raw, std::string& value_out) {
    value_out.clear();
    if (raw == nullptr) {
        return OptInKind::Unset;
    }
    const std::string trimmed = trim_copy(raw);
    value_out = trimmed;
    if (trimmed.empty()) {
        return OptInKind::Disabled;
    }
    const std::string low = lower_copy(trimmed);
    if (low == "0" || low == "false" || low == "off" || low == "no") {
        return OptInKind::Disabled;
    }
    if (low == "1" || low == "on" || low == "true" || low == "yes") {
        return OptInKind::EnabledDefault;
    }
    return OptInKind::EnabledPath;
}

inline bool is_blank(std::string_view s) {
    for (const char c : s) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            return false;
        }
    }
    return true;
}

// ---- durability helpers (Opus Audit Window #2 P2-5) -------------------------

// fsync a file's contents to stable storage. Used on the snapshot tmp file
// BEFORE the rename so a crash can never leave a partial/zero-length snapshot
// under the final name. Returns false with err set on failure.
inline bool fsync_file(const std::string& path, std::string* err) {
#if defined(_MSC_VER)
    // Audit2b A5e: _commit requires a handle opened FOR WRITING — on an
    // _O_RDONLY handle it fails with EBADF, so the snapshot tmp file was
    // never actually flushed to stable storage on Windows. Open read-write
    // (no _O_TRUNC: the file already exists with its full contents) so
    // _commit flushes. Not runtime-testable on non-Windows builds; documented.
    const int fd = _open(path.c_str(), _O_RDWR | _O_BINARY);
    if (fd < 0) {
        if (err) *err = "fsync open failed";
        return false;
    }
    const bool ok = (_commit(fd) == 0);
    _close(fd);
    if (!ok && err) *err = "fsync failed";
    return ok;
#else
    // Audit2b A5f: POSIX.1 requires the descriptor to be open for writing
    // for fsync() (EBADF otherwise); Linux tolerates O_RDONLY. Open O_RDWR
    // first and fall back to O_RDONLY for read-only files (best effort).
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) {
        fd = ::open(path.c_str(), O_RDONLY);
    }
    if (fd < 0) {
        if (err) *err = "fsync open failed: " + std::string(std::strerror(errno));
        return false;
    }
    const bool ok = (::fsync(fd) == 0);
    const int saved_errno = errno;
    ::close(fd);
    if (!ok && err) {
        *err = "fsync failed: " + std::string(std::strerror(saved_errno));
    }
    return ok;
#endif
}

// Best-effort directory fsync after the snapshot rename so the rename itself
// survives a crash (POSIX only; no-op on platforms without O_DIRECTORY).
inline void fsync_dir_best_effort(const std::string& dir) {
#if !defined(_MSC_VER) && defined(O_DIRECTORY)
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        ::fsync(fd);
        ::close(fd);
    }
#endif
}

}  // namespace tombstone_http_detail

// ============================================================================
// Opt-in configuration
// ============================================================================

struct TombstoneHttpConfig {
    bool enabled = false;
    std::string snapshot_path;  // "" = in-memory only (no file IO)
    bool load_on_init = false;     // load snapshot_path during init (missing = fresh)
    bool persist_on_close = false; // persist to snapshot_path during close()
    size_t initial_reserve_tokens = 0;
    double compaction_dead_ratio = tombstone_journal::kDefaultCompactionDeadRatio;
    std::string opt_in_env;  // raw env value, informational (set by resolver)
};

// Reads NEFON_TOMBSTONE_JOURNAL (MEGASLOT_TOMBSTONE_JOURNAL wins when both are
// set, per env_compat.hpp). Pure function: no side effects, no file IO.
inline TombstoneHttpConfig resolve_tombstone_http_config_from_env() {
    namespace detail = tombstone_http_detail;
    TombstoneHttpConfig cfg;
    const char* raw = hf::env::get(kTombstoneJournalEnvVar);
    std::string value;
    const detail::OptInKind kind = detail::classify_opt_in(raw, value);
    cfg.opt_in_env = (raw != nullptr) ? std::string(raw) : std::string();
    switch (kind) {
        case detail::OptInKind::Unset:
        case detail::OptInKind::Disabled:
            cfg.enabled = false;
            break;
        case detail::OptInKind::EnabledDefault:
            cfg.enabled = true;  // in-memory; snapshot_path stays empty
            break;
        case detail::OptInKind::EnabledPath:
            cfg.enabled = true;
            cfg.snapshot_path = value;
            cfg.load_on_init = true;
            cfg.persist_on_close = true;
            break;
    }
    return cfg;
}

// ============================================================================
// Request / response / stats structs
// ============================================================================

struct TombstoneApplyRequest {
    std::string file_path;  // required (JSON alias: "file_id")
    uint64_t start_offset = 0;  // inclusive absolute token offset
    uint64_t end_offset = 0;    // exclusive absolute token offset
    // Optional explicit ranges; when non-empty they override
    // start_offset/end_offset. Must be sorted, disjoint, each aligned.
    std::vector<std::pair<uint64_t, uint64_t>> dead_spans;
    std::string reason;         // optional free-form, echoed in the response
    std::string schema_version; // optional: "" | "v1" | kTombstoneHttpSchema
    // Optional idempotency key (Opus Audit Window #2 P2-3). A retried request
    // with the same non-empty request_id returns the stored first response
    // (idempotent_replay=true) instead of re-executing. Not consulted or
    // stored for dry_run requests.
    std::string request_id;
    bool dry_run = false;       // validate only, never mutate
    bool revive = false;        // append-only restore of a tombstoned range
    size_t append_tokens = 0;   // replacement hunk tokens (single range only,
                                // not valid together with revive/dead_spans;
                                // capped at kMaxAppendTokens)
    std::vector<float> scores;  // optional 0-Change Certificate input
    size_t top_k = 0;           // required when scores is non-empty
    // Optional reverse-attention edges [dst_token, src_token] recorded after
    // the apply (used for DSA-RevIdx downstream impact stats).
    std::vector<std::pair<uint64_t, uint64_t>> attention;
};

struct TombstoneHttpResponse {
    int http_status = 200;
    std::string content_type = "application/json";
    std::string body;  // compact JSON
};

struct TombstoneHttpStats {
    bool enabled = false;
    size_t bitmap_bytes = 0;
    size_t bitmap_tokens = 0;
    size_t tombstoned_count = 0;
    size_t live_count = 0;
    double dead_ratio = 0.0;
    uint64_t journal_commits = 0;
    size_t journal_entries = 0;
    size_t journal_live_entries = 0;  // entries whose appended span is still active
    double journal_dead_ratio = 0.0;
    bool needs_compaction = false;
    size_t file_spans = 0;
    size_t active_file_spans = 0;
    uint64_t cert_checks = 0;
    uint64_t cert_certified = 0;
    uint64_t cert_mismatch = 0;
    bool last_cert_certified = false;
    size_t revidx_blocks = 0;
    size_t revidx_edges = 0;
    size_t revidx_host_ram_bytes = 0;
    uint64_t revidx_truncated_queries = 0;
    uint64_t revidx_out_of_range_src_blocks = 0;
    size_t total_host_bytes = 0;
};

// ============================================================================
// TombstoneHttpBridge
// ============================================================================

class TombstoneHttpBridge {
public:
    TombstoneHttpBridge() = default;
    // The destructor never performs file IO; call close() to persist.
    ~TombstoneHttpBridge() = default;
    TombstoneHttpBridge(const TombstoneHttpBridge&) = delete;
    TombstoneHttpBridge& operator=(const TombstoneHttpBridge&) = delete;

    // Allocates state only when cfg.enabled. Returns false when
    // cfg.load_on_init is set and the snapshot exists but is corrupt
    // (bridge stays disabled). A missing snapshot is a fresh start.
    bool init(const TombstoneHttpConfig& cfg);
    // Best-effort persist (when configured) + release all state. After close()
    // the bridge is disabled again and handlers are no-ops.
    void close();

    bool enabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }
    const TombstoneHttpConfig& config() const noexcept { return cfg_; }

    // ---- C++ integration API (engine / server side, not HTTP routes) ----

    // Registers one token span for file_path at the current journal tail.
    // Multiple calls per file are allowed (each becomes one tombstone-granule
    // span). Returns false with err set on invalid input or when disabled.
    bool ingest_file(const std::string& file_path, size_t token_count,
                     std::string* err = nullptr);
    // Records one reverse-attention edge (dst attends to src). False when
    // disabled, out of range, or rejected by the causal index (self/acausal).
    bool record_attention(uint64_t dst_token, uint64_t src_token);
    // Runs the exact 0-Change Certificate against the current bitmap and
    // updates the cumulative counters surfaced in status. False on invalid
    // input (empty scores, top_k == 0, scores longer than the token space).
    bool run_certificate(const std::vector<float>& scores, size_t top_k,
                         tombstone_journal::ZeroChangeCertificate* out = nullptr);
    bool is_tombstoned(size_t token_pos) const;
    TombstoneHttpStats stats() const;

    // Persists the op-log snapshot to config().snapshot_path. False when
    // disabled or snapshot_path is empty.
    bool persist(std::string* err = nullptr);
    // Replaces all current state with the snapshot in dir (replay). On any
    // failure the current state is left untouched. On success
    // config().snapshot_path is updated to dir.
    bool load_snapshot(const std::string& dir, std::string* err = nullptr);

    // ---- HTTP handler API (framework-agnostic) ----

    // GET /api/tombstone/status. Disabled: 200 + minimal "enabled":false JSON.
    TombstoneHttpResponse handle_status() const;
    // POST /api/tombstone/apply handler for an already-decoded request.
    // Disabled: 200 + {"enabled":false,"applied":false} no-op.
    TombstoneHttpResponse handle_apply(const TombstoneApplyRequest& req);

    // Small integration hook for the HTTP server's dispatcher: returns the
    // response for the two tombstone routes (including 405 for a wrong method
    // on a known route) or std::nullopt for any other path (caller's 404).
    // body_json is the raw request body for POST /api/tombstone/apply.
    std::optional<TombstoneHttpResponse> route_dispatch(
        std::string_view method, std::string_view path,
        std::string_view body_json);

private:
    enum class OpKind : uint8_t { Ingest, Apply, Revive };

    struct OpRecord {
        OpKind kind = OpKind::Ingest;
        std::string file;
        uint64_t a = 0;  // ingest: tokens; apply/revive: start
        uint64_t b = 0;  // apply/revive: end
        uint64_t c = 0;  // apply: append_tokens
        // Opus Audit Window #2 P2-3: idempotency key of the apply/revive
        // request that produced this op (persisted as "rid", rebuilt on
        // replay so retried requests stay idempotent across restarts).
        std::string request_id;
        // Audit2b A5b: fingerprint of the request fields (persisted as "rfp")
        // so a replayed key-cache entry can reject same-key/different-field
        // retries with 409 idempotency_conflict after a snapshot reload.
        // 0 = legacy wildcard (op from a pre-Audit2b snapshot without "rfp").
        uint64_t request_fp = 0;
    };

    struct ApplyResult {
        int http_status = 200;
        bool applied = false;
        bool revived = false;
        bool dry_run = false;
        bool idempotent_replay = false;
        size_t tombstoned_bits = 0;
        size_t appended_tokens = 0;
        size_t commits = 0;
        uint64_t journal_seq = 0;
        std::string erratum;
        std::string reason;
        std::string error;    // error code when http_status >= 400
        std::string message;  // human-readable detail
        bool certificate_run = false;
        bool certificate_ok = true;  // vacuous true when certificate_run == false
        tombstone_journal::ZeroChangeCertificate cert{};
        size_t downstream_blocks = 0;
        bool suffix_prefill_fallback = false;
        size_t attention_recorded = 0;
        size_t attention_rejected = 0;
        // Opus Window #1 re-audit P2 (B-7): propagated from
        // DownstreamImpactResult so a truncated / out-of-coverage reverse-
        // attention query can never be reported as "nothing else affected".
        // attention_coverage_ok == false whenever the downstream closure could
        // not be fully covered (hop-budget truncation or out-of-range source
        // blocks); the apply path then also forces suffix_prefill_fallback.
        bool attention_coverage_ok = true;
        bool attention_truncated = false;
    };

    struct State {
        tombstone_journal::AppendOnlyHunkJournal journal;
        tombstone_journal::DsaReverseAttentionIndex revidx;
        // file_path -> span ids in registration order (== token order per file)
        std::unordered_map<std::string, std::vector<uint64_t>> file_spans;
        std::unordered_map<std::string, uint32_t> line_counter;
        uint64_t cert_checks = 0;
        uint64_t cert_certified = 0;
        uint64_t cert_mismatch = 0;
        tombstone_journal::ZeroChangeCertificate last_cert{};
        bool has_last_cert = false;
        std::vector<OpRecord> ops;  // append-only op log (persistence source)
        // Opus Audit Window #2 P2-3 + Audit2b A5b/c: request_id -> stored
        // first response + request fingerprint. Capped at kMaxIdempotencyKeys
        // (oldest key evicted FIFO when full); rebuilt from the op log on
        // replay.
        struct IdempotencyEntry {
            ApplyResult response;
            // Audit2b A5b: fingerprint of the request fields that must match
            // for a retry to be honored; 0 = legacy wildcard (accept any
            // retry — entry rebuilt from a pre-Audit2b snapshot without rfp).
            uint64_t fingerprint = 0;
        };
        std::unordered_map<std::string, IdempotencyEntry> idempotency;
        // Audit2b A5c: FIFO insertion order of the idempotency keys, used for
        // oldest-first eviction when the cache reaches kMaxIdempotencyKeys.
        std::deque<std::string> idempotency_fifo;
    };

    struct RangePlan {
        uint64_t start = 0;
        uint64_t end = 0;
        uint32_t ord_lo = 0;  // min internal line ordinal of covered spans
        uint32_t ord_hi = 0;  // max internal line ordinal of covered spans
        bool idempotent = false;
        size_t live_bits = 0;  // bits that would be newly tombstoned
        // Token ranges of the live spans this plan would tombstone (used by
        // the dry_run path to compute the downstream impact honestly).
        std::vector<std::pair<size_t, size_t>> live_ranges;
    };

    // ---- unlocked core (mu_ held by callers, or operating on a private State)

    static size_t blocks_for_tokens(size_t n) {
        return (n == 0) ? 0 : ((n - 1) / tombstone_journal::kRevIdxBlockTokens) + 1;
    }

    // Grow-only: the token space never shrinks within a State, so the reverse
    // index only ever grows (a shrink would discard valid edges).
    static void grow_revidx(State& st) {
        const size_t want = blocks_for_tokens(st.journal.total_tokens());
        if (want > st.revidx.num_blocks()) {
            st.revidx.resize_blocks(want);
        }
    }

    static bool next_ordinal(State& st, const std::string& file, uint32_t& ord) {
        uint32_t& counter = st.line_counter[file];
        if (counter == std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        ord = ++counter;
        return true;
    }

    static bool ingest_impl(State& st, const std::string& file, size_t tokens,
                            std::string* err);
    static bool plan_range(const State& st, const std::string& file,
                           uint64_t start, uint64_t end, bool revive,
                           RangePlan& plan, std::string& err_code,
                           std::string& err_msg);
    static void exec_range(State& st, const std::string& file,
                           const RangePlan& plan, size_t append_tokens,
                           bool revive, ApplyResult& res,
                           const std::string& request_id = "",
                           uint64_t request_fp = 0);
    // Audit2b A5b: FNV-1a 64 fingerprint over the request fields that define
    // "the same request" for idempotency replays (file, ranges, revive,
    // dry_run, append_tokens, top_k, scores, attention, reason).
    static uint64_t fingerprint_request(const TombstoneApplyRequest& req);
    // Audit2b A5b/c: insert (or replace) a key-cache entry, evicting the
    // oldest key (FIFO) when the cache is at kMaxIdempotencyKeys so new keys
    // stay idempotent instead of silently re-executing on retry.
    static void store_idempotency(State& st, const std::string& rid,
                                  const ApplyResult& res, uint64_t fingerprint);
    static void run_cert_impl(State& st, const std::vector<float>& scores,
                              size_t top_k, ApplyResult* res);
    static void apply_impl(State& st, const TombstoneHttpConfig& cfg,
                           const TombstoneApplyRequest& req, ApplyResult& res);
    static TombstoneHttpStats stats_impl(const State& st,
                                         const TombstoneHttpConfig& cfg);
    static bool request_from_json(
        const tombstone_http_detail::JsonValue& root, TombstoneApplyRequest& req,
        std::string& err);

    // ---- locked members ----
    TombstoneHttpResponse build_status_response() const;
    TombstoneHttpResponse build_apply_response(const ApplyResult& res) const;
    TombstoneHttpResponse error_response(int status, const std::string& code,
                                         const std::string& message) const;
    TombstoneHttpResponse method_not_allowed_response(
        std::string_view allowed) const;
    bool persist_locked(const std::string& dir, std::string* err) const;
    bool load_into(State& fresh, const std::string& dir, std::string* err,
                   bool missing_ok) const;
    // Replays a snapshot's JSON text into `fresh` (called inside a try/catch
    // by load_into so any replay exception becomes a clean failure).
    bool replay_snapshot_text(State& fresh, const std::string& text,
                              std::string* err) const;

    static const std::string& disabled_status_body();
    static const std::string& disabled_apply_body();

    std::atomic<bool> enabled_{false};
    mutable std::mutex mu_;
    TombstoneHttpConfig cfg_{};
    std::unique_ptr<State> st_;  // null while disabled
};

// ---- disabled no-op bodies (constructed once, deterministic) ----------------

inline const std::string& TombstoneHttpBridge::disabled_status_body() {
    static const std::string body =
        std::string("{\"schema\":\"") + kTombstoneHttpSchema +
        "\",\"enabled\":false,\"opt_in_env\":\"\",\"snapshot_path\":\"\","
        "\"bitmap_bytes\":0,\"bitmap_tokens\":0,\"tombstoned_count\":0,"
        "\"live_count\":0,\"dead_ratio\":0,\"journal_commits\":0,"
        "\"journal_entries\":0,\"journal_live_entries\":0,"
        "\"journal_dead_ratio\":0,\"needs_compaction\":false,\"file_spans\":0,"
        "\"active_file_spans\":0,\"zero_change_certificate\":{\"checks\":0,"
        "\"certified\":0,\"mismatch\":0,\"last_certified\":false,"
        "\"last_unmasked_tombstone_hits\":0,\"last_compacted_mismatches\":0},"
        "\"dsa_reverse_index\":{\"blocks\":0,\"edges\":0,\"host_ram_bytes\":0,\"truncated_queries\":0,\"out_of_range_src_blocks\":0},"
        "\"total_host_bytes\":0}";
    return body;
}

inline const std::string& TombstoneHttpBridge::disabled_apply_body() {
    static const std::string body =
        std::string("{\"schema\":\"") + kTombstoneHttpSchema +
        "\",\"enabled\":false,\"applied\":false,\"revived\":false,"
        "\"dry_run\":false,\"idempotent_replay\":false,\"tombstoned_bits\":0,"
        "\"appended_tokens\":0,\"commits\":0,\"journal_seq\":0,"
        "\"certificate_run\":false,\"certificate_ok\":true,"
        "\"downstream_blocks\":0,\"suffix_prefill_fallback\":false,"
        "\"attention_recorded\":0,\"attention_rejected\":0,"
        "\"attention_coverage_ok\":true,\"attention_truncated\":false}";
    return body;
}

// ---- lifecycle ---------------------------------------------------------------

inline bool TombstoneHttpBridge::init(const TombstoneHttpConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    st_.reset();
    enabled_.store(false, std::memory_order_release);
    if (!cfg.enabled) {
        return true;
    }
    auto fresh = std::make_unique<State>();
    if (cfg.initial_reserve_tokens > 0) {
        fresh->journal =
            tombstone_journal::AppendOnlyHunkJournal(cfg.initial_reserve_tokens);
    }
    if (cfg.load_on_init && !cfg.snapshot_path.empty()) {
        std::string err;
        if (!load_into(*fresh, cfg.snapshot_path, &err, /*missing_ok=*/true)) {
            return false;  // corrupt snapshot: bridge stays disabled
        }
    }
    st_ = std::move(fresh);
    enabled_.store(true, std::memory_order_release);
    return true;
}

inline void TombstoneHttpBridge::close() {
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled_.load(std::memory_order_acquire) && st_ &&
        cfg_.persist_on_close && !cfg_.snapshot_path.empty()) {
        std::string err;
        persist_locked(cfg_.snapshot_path, &err);  // best-effort
    }
    st_.reset();
    enabled_.store(false, std::memory_order_release);
}

// ---- C++ integration API -----------------------------------------------------

inline bool TombstoneHttpBridge::ingest_impl(State& st, const std::string& file,
                                             size_t tokens, std::string* err) {
    if (file.empty()) {
        if (err) *err = "file_path must not be empty";
        return false;
    }
    if (tokens == 0) {
        if (err) *err = "token_count must be > 0";
        return false;
    }
    if (tokens > kMaxIngestTokens) {
        if (err) *err = "token_count exceeds kMaxIngestTokens";
        return false;
    }
    uint32_t ord = 0;
    if (!next_ordinal(st, file, ord)) {
        if (err) *err = "too many spans for file";
        return false;
    }
    const uint64_t sid = st.journal.ingest_span(file, ord, ord, tokens);
    st.file_spans[file].push_back(sid);
    grow_revidx(st);
    st.ops.push_back(OpRecord{OpKind::Ingest, file, static_cast<uint64_t>(tokens),
                              0, 0, ""});
    return true;
}

inline bool TombstoneHttpBridge::ingest_file(const std::string& file_path,
                                             size_t token_count,
                                             std::string* err) {
    if (!enabled_.load(std::memory_order_acquire)) {
        if (err) *err = "bridge disabled";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        if (err) *err = "bridge disabled";
        return false;
    }
    return ingest_impl(*st_, file_path, token_count, err);
}

inline bool TombstoneHttpBridge::record_attention(uint64_t dst_token,
                                                  uint64_t src_token) {
    if (!enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        return false;
    }
    const size_t total = st_->journal.total_tokens();
    if (dst_token >= total || src_token >= total) {
        return false;
    }
    return st_->revidx.record_token_attention(static_cast<size_t>(dst_token),
                                              static_cast<size_t>(src_token));
}

inline void TombstoneHttpBridge::run_cert_impl(
    State& st, const std::vector<float>& scores, size_t top_k, ApplyResult* res) {
    const tombstone_journal::ZeroChangeCertificate cert =
        tombstone_journal::verify_zero_change_certificate(
            scores.data(), scores.size(), top_k, st.journal.bitmap());
    ++st.cert_checks;
    if (cert.certified) {
        ++st.cert_certified;
    } else {
        ++st.cert_mismatch;
    }
    st.last_cert = cert;
    st.has_last_cert = true;
    if (res != nullptr) {
        res->certificate_run = true;
        res->certificate_ok = cert.certified;
        res->cert = cert;
    }
}

inline bool TombstoneHttpBridge::run_certificate(
    const std::vector<float>& scores, size_t top_k,
    tombstone_journal::ZeroChangeCertificate* out) {
    if (!enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        return false;
    }
    if (scores.empty() || top_k == 0 || scores.size() > kMaxCertScores ||
        scores.size() > st_->journal.total_tokens()) {
        return false;
    }
    ApplyResult res;
    run_cert_impl(*st_, scores, top_k, &res);
    if (out != nullptr) {
        *out = res.cert;
    }
    return true;
}

inline bool TombstoneHttpBridge::is_tombstoned(size_t token_pos) const {
    if (!enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        return false;
    }
    return st_->journal.bitmap().is_dead(token_pos);
}

inline TombstoneHttpStats TombstoneHttpBridge::stats_impl(
    const State& st, const TombstoneHttpConfig& cfg) {
    namespace tj = tombstone_journal;
    TombstoneHttpStats s;
    s.enabled = true;
    const tj::AppendOnlyHunkJournal& j = st.journal;
    s.bitmap_bytes = j.bitmap().bitmap_bytes();
    s.bitmap_tokens = j.bitmap().num_tokens();
    s.tombstoned_count = j.dead_tokens();
    s.live_count = j.live_tokens();
    s.dead_ratio = j.dead_ratio();
    s.journal_commits = j.commit_seq();
    s.journal_entries = j.entries().size();
    size_t live_entries = 0;
    for (const auto& e : j.entries()) {
        if (e.new_span_id == 0) {
            continue;
        }
        const tj::TokenSpan* span = j.span_index().find_span_by_id(e.new_span_id);
        if (span != nullptr && span->active) {
            ++live_entries;
        }
    }
    s.journal_live_entries = live_entries;
    s.journal_dead_ratio = j.dead_ratio();
    s.needs_compaction = j.needs_compaction(cfg.compaction_dead_ratio);
    s.file_spans = j.span_index().total_span_count();
    s.active_file_spans = j.span_index().active_span_count();
    s.cert_checks = st.cert_checks;
    s.cert_certified = st.cert_certified;
    s.cert_mismatch = st.cert_mismatch;
    s.last_cert_certified = st.has_last_cert && st.last_cert.certified;
    s.revidx_blocks = st.revidx.num_blocks();
    s.revidx_edges = st.revidx.edge_count();
    s.revidx_host_ram_bytes = st.revidx.memory_bytes();
    s.revidx_truncated_queries = st.revidx.total_truncated_queries();
    s.revidx_out_of_range_src_blocks = st.revidx.total_out_of_range_src_blocks();
    s.total_host_bytes =
        j.bitmap().memory_bytes() + st.revidx.memory_bytes() +
        sizeof(tj::AppendOnlyHunkJournal) +
        j.entries().capacity() * sizeof(tj::HunkJournalEntry) +
        j.span_index().all_spans().capacity() * sizeof(tj::TokenSpan) +
        j.checkpoints().capacity() * sizeof(tj::GdpCheckpointAnchor) +
        st.ops.capacity() * sizeof(OpRecord) + sizeof(State);
    return s;
}

inline TombstoneHttpStats TombstoneHttpBridge::stats() const {
    if (!enabled_.load(std::memory_order_acquire)) {
        return TombstoneHttpStats{};
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        return TombstoneHttpStats{};
    }
    return stats_impl(*st_, cfg_);
}

// ---- apply planning / execution ----------------------------------------------

inline bool TombstoneHttpBridge::plan_range(const State& st,
                                            const std::string& file,
                                            uint64_t start, uint64_t end,
                                            bool revive, RangePlan& plan,
                                            std::string& err_code,
                                            std::string& err_msg) {
    namespace tj = tombstone_journal;
    plan = RangePlan{};
    plan.start = start;
    plan.end = end;
    if (end < start) {
        err_code = "reversed_span";
        err_msg = "end_offset < start_offset";
        return false;
    }
    if (end == start) {
        err_code = "empty_span";
        err_msg = "empty span (start_offset == end_offset)";
        return false;
    }
    if (end - start > kMaxApplySpanTokens) {
        err_code = "oversize_span";
        err_msg = "span length exceeds kMaxApplySpanTokens";
        return false;
    }
    const auto fit = st.file_spans.find(file);
    if (fit == st.file_spans.end()) {
        err_code = "unknown_file";
        err_msg = "file has not been ingested: " + file;
        return false;
    }
    std::vector<const tj::TokenSpan*> spans;
    spans.reserve(fit->second.size());
    for (const uint64_t sid : fit->second) {
        const tj::TokenSpan* s = st.journal.span_index().find_span_by_id(sid);
        if (s != nullptr) {
            spans.push_back(s);
        }
    }
    std::sort(spans.begin(), spans.end(),
              [](const tj::TokenSpan* a, const tj::TokenSpan* b) {
                  return a->token_start < b->token_start;
              });
    // [start, end) must be covered by the union of the file's span ranges.
    uint64_t cur = start;
    for (const tj::TokenSpan* s : spans) {
        if (s->token_end <= cur) {
            continue;
        }
        if (s->token_start > cur) {
            break;  // gap not owned by this file
        }
        cur = std::max<uint64_t>(cur, s->token_end);
        if (cur >= end) {
            break;
        }
    }
    if (cur < end) {
        err_code = "out_of_range";
        err_msg = "span outside the file's ingested token extent";
        return false;
    }
    const size_t s_start = static_cast<size_t>(start);
    const size_t s_end = static_cast<size_t>(end);
    const size_t len = static_cast<size_t>(end - start);

    if (!revive) {
        uint32_t ord_lo = std::numeric_limits<uint32_t>::max();
        uint32_t ord_hi = 0;
        bool any_live = false;
        for (const tj::TokenSpan* s : spans) {
            if (!s->active) {
                continue;
            }
            if (s->token_start >= end || s->token_end <= start) {
                continue;  // no overlap
            }
            if (s->token_start < start || s->token_end > end) {
                err_code = "unaligned_span";
                err_msg =
                    "range partially overlaps a live ingest span; align to "
                    "ingest span boundaries";
                return false;
            }
            any_live = true;
            ord_lo = std::min(ord_lo, s->line_start);
            ord_hi = std::max(ord_hi, s->line_start);
            // Remember the exact token range for the dry_run impact query.
            plan.live_ranges.emplace_back(s->token_start, s->token_end);
        }
        if (!any_live) {
            if (st.journal.bitmap().count_dead_in_range(s_start, s_end) == len) {
                plan.idempotent = true;
                plan.live_bits = 0;
                return true;
            }
            err_code = "no_live_span";
            err_msg = "no live span intersects the range";
            return false;
        }
        plan.ord_lo = ord_lo;
        plan.ord_hi = ord_hi;
        plan.live_bits =
            len - st.journal.bitmap().count_dead_in_range(s_start, s_end);
        return true;
    }

    // revive: the range must be fully tombstoned.
    if (st.journal.bitmap().count_dead_in_range(s_start, s_end) != len) {
        err_code = "revive_not_tombstoned";
        err_msg = "revive requires a fully tombstoned range";
        return false;
    }
    uint32_t ord_lo = std::numeric_limits<uint32_t>::max();
    uint32_t ord_hi = 0;
    bool any_dead = false;
    for (const tj::TokenSpan* s : spans) {
        if (s->active) {
            continue;
        }
        if (s->token_start >= end || s->token_end <= start) {
            continue;
        }
        any_dead = true;
        ord_lo = std::min(ord_lo, s->line_start);
        ord_hi = std::max(ord_hi, s->line_start);
    }
    if (!any_dead) {
        err_code = "revive_not_tombstoned";
        err_msg = "no tombstoned span intersects the range";
        return false;
    }
    plan.ord_lo = ord_lo;
    plan.ord_hi = ord_hi;
    return true;
}

inline void TombstoneHttpBridge::exec_range(State& st, const std::string& file,
                                            const RangePlan& plan,
                                            size_t append_tokens, bool revive,
                                            ApplyResult& res,
                                            const std::string& request_id,
                                            uint64_t request_fp) {
    namespace tj = tombstone_journal;
    if (revive) {
        // Append-only restoration: supersede nothing (the covered spans are
        // already inactive), append a live replacement hunk at the tail and
        // log an erratum entry. Original tombstoned bits remain set.
        uint32_t new_ord = 0;
        if (!next_ordinal(st, file, new_ord)) {
            res.http_status = 400;
            res.error = "too_many_spans";
            res.message = "too many spans for file";
            return;
        }
        const size_t revive_tokens = static_cast<size_t>(plan.end - plan.start);
        const tj::HunkJournalEntry entry = st.journal.apply_edit(
            file, plan.ord_lo, plan.ord_hi, revive_tokens, new_ord, new_ord);
        if (entry.new_span_id != 0) {
            st.file_spans[file].push_back(entry.new_span_id);
        }
        grow_revidx(st);
        st.ops.push_back(OpRecord{OpKind::Revive, file, plan.start, plan.end, 0,
                                  request_id, request_fp});
        res.revived = true;
        ++res.commits;
        res.appended_tokens +=
            entry.appended_token_end - entry.appended_token_start;
        res.tombstoned_bits += entry.newly_tombstoned_tokens;
        res.erratum = entry.erratum_header;
        return;
    }

    uint32_t new_ord = 0;
    if (append_tokens > 0 && !next_ordinal(st, file, new_ord)) {
        res.http_status = 400;
        res.error = "too_many_spans";
        res.message = "too many spans for file";
        return;
    }
    const tj::HunkJournalEntry entry = st.journal.apply_edit(
        file, plan.ord_lo, plan.ord_hi, append_tokens, new_ord, new_ord);
    if (entry.new_span_id != 0) {
        st.file_spans[file].push_back(entry.new_span_id);
    }
    grow_revidx(st);
    st.ops.push_back(OpRecord{OpKind::Apply, file, plan.start, plan.end,
                              static_cast<uint64_t>(append_tokens), request_id,
                              request_fp});
    ++res.commits;
    res.tombstoned_bits += entry.newly_tombstoned_tokens;
    res.appended_tokens += entry.appended_token_end - entry.appended_token_start;
    res.erratum = entry.erratum_header;
    const tj::DownstreamImpactResult impact =
        st.revidx.affected_downstream_blocks_for_ranges(
            entry.tombstoned_ranges, tj::kDefaultRevIdxMaxHops,
            tj::kDefaultRevIdxFallbackRatio);
    res.downstream_blocks += impact.downstream_block_count;
    if (impact.should_fallback_to_suffix_prefill) {
        res.suffix_prefill_fallback = true;
    }
    // B-7 (Opus Window #1 re-audit P2): propagate the C5 fail-open guards.
    // When the reverse-attention query could not cover the full downstream
    // closure (hop-budget truncation or out-of-range source blocks), the
    // affected-set is UNKNOWN, not empty — mark the response and fail safe by
    // forcing the suffix-prefill fallback so the incomplete list is never
    // consumed as "nothing else affected".
    if (!impact.coverage_ok) {
        res.attention_coverage_ok = false;
        if (impact.truncated) {
            res.attention_truncated = true;
        }
        res.suffix_prefill_fallback = true;
    }
}

// Audit2b A5b: FNV-1a 64 over the canonical encoding of every request field
// that defines "the same request" for an idempotency replay. A retried
// request_id whose fields hash differently than the cached first request
// conflicts (409 idempotency_conflict) instead of silently returning the old
// response. schema_version is excluded (validation-only, no execution
// semantics once accepted); request_id itself is the map key, not hashed.
inline uint64_t TombstoneHttpBridge::fingerprint_request(
    const TombstoneApplyRequest& req) {
    uint64_t h = 14695981039346656037ULL;  // FNV-1a offset basis
    auto mix_bytes = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;  // FNV-1a prime
        }
    };
    auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
    auto mix_str = [&](const std::string& s) {
        mix_u64(s.size());
        mix_bytes(s.data(), s.size());
    };
    mix_str(req.file_path);
    mix_u64(req.start_offset);
    mix_u64(req.end_offset);
    mix_u64(req.dead_spans.size());
    for (const auto& r : req.dead_spans) {
        mix_u64(r.first);
        mix_u64(r.second);
    }
    mix_u64(req.append_tokens);
    mix_u64(req.revive ? 1 : 0);
    mix_u64(req.dry_run ? 1 : 0);
    mix_u64(req.top_k);
    mix_u64(req.scores.size());
    for (const float f : req.scores) {
        mix_bytes(&f, sizeof(f));
    }
    mix_u64(req.attention.size());
    for (const auto& kv : req.attention) {
        mix_u64(kv.first);
        mix_u64(kv.second);
    }
    mix_str(req.reason);
    return h;
}

// Audit2b A5b/c: insert (or replace) a key-cache entry. When the cache is at
// kMaxIdempotencyKeys the OLDEST key (FIFO insertion order) is evicted first,
// so a new request_id is still remembered and its retries stay idempotent —
// previously new keys were silently dropped at the cap and a retried revive
// appended a second live copy. Trade-off (documented in the header docs): a
// retry of an evicted key re-executes.
inline void TombstoneHttpBridge::store_idempotency(State& st,
                                                   const std::string& rid,
                                                   const ApplyResult& res,
                                                   uint64_t fingerprint) {
    if (rid.empty()) {
        return;
    }
    const auto it = st.idempotency.find(rid);
    if (it != st.idempotency.end()) {
        it->second.response = res;
        it->second.fingerprint = fingerprint;
        return;
    }
    while (st.idempotency.size() >= kMaxIdempotencyKeys &&
           !st.idempotency_fifo.empty()) {
        st.idempotency.erase(st.idempotency_fifo.front());
        st.idempotency_fifo.pop_front();
    }
    st.idempotency.emplace(rid, State::IdempotencyEntry{res, fingerprint});
    st.idempotency_fifo.push_back(rid);
}

inline void TombstoneHttpBridge::apply_impl(State& st,
                                            const TombstoneHttpConfig& cfg,
                                            const TombstoneApplyRequest& req,
                                            ApplyResult& res) {
    (void)cfg;
    namespace tj = tombstone_journal;

    // Audit2b A5d: defense-in-depth cap on the idempotency key length (the
    // JSON parser enforces the same cap) so an oversized key can never enter
    // the key cache or the persisted op log via the C++ API either.
    if (req.request_id.size() > kMaxRequestIdBytes) {
        res.http_status = 400;
        res.error = "invalid_field";
        res.message = "request_id exceeds kMaxRequestIdBytes (128 bytes)";
        return;
    }

    // Opus Audit Window #2 P2-3 + Audit2b A5b: idempotency key lookup (first
    // write wins). A retried request with the same key AND a matching request
    // fingerprint returns the stored first response and mutates nothing; the
    // same key with DIFFERENT fields is a conflict (409), not a replay.
    // Fingerprint 0 is a legacy wildcard (entry rebuilt from a pre-Audit2b
    // snapshot without "rfp") and accepts any retry.
    if (!req.request_id.empty() && !req.dry_run) {
        const auto it = st.idempotency.find(req.request_id);
        if (it != st.idempotency.end()) {
            const uint64_t fp = fingerprint_request(req);
            if (it->second.fingerprint != 0 && it->second.fingerprint != fp) {
                res.http_status = 409;
                res.error = "idempotency_conflict";
                res.message =
                    "request_id was already used with different request fields";
                return;
            }
            res = it->second.response;
            res.idempotent_replay = true;
            res.dry_run = false;
            return;
        }
    }

    res.journal_seq = st.journal.commit_seq();
    res.reason = req.reason;

    if (!req.schema_version.empty() &&
        req.schema_version != kTombstoneHttpSchema &&
        req.schema_version != "v1") {
        res.http_status = 400;
        res.error = "unknown_schema";
        res.message = std::string("schema_version must be \"") +
                      kTombstoneHttpSchema + "\" or \"v1\"";
        return;
    }
    if (req.file_path.empty()) {
        res.http_status = 400;
        res.error = "missing_file";
        res.message = "file_path is required";
        return;
    }
    if (st.file_spans.find(req.file_path) == st.file_spans.end()) {
        res.http_status = 404;
        res.error = "unknown_file";
        res.message = "file has not been ingested: " + req.file_path;
        return;
    }
    if (req.revive && req.append_tokens > 0) {
        res.http_status = 400;
        res.error = "invalid_combination";
        res.message = "append_tokens is not valid together with revive";
        return;
    }
    if (!req.dead_spans.empty() && req.append_tokens > 0) {
        res.http_status = 400;
        res.error = "invalid_combination";
        res.message =
            "append_tokens requires a single start_offset/end_offset range";
        return;
    }
    // Opus Audit Window #2 P1: cap append_tokens BEFORE any mutation so a
    // near-2^64 value can never wrap the token-space arithmetic or force a
    // huge bitmap allocation inside the journal.
    if (req.append_tokens > kMaxAppendTokens) {
        res.http_status = 400;
        res.error = "oversize_append";
        res.message = "append_tokens exceeds kMaxAppendTokens";
        return;
    }

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    if (!req.dead_spans.empty()) {
        ranges = req.dead_spans;
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) {
                res.http_status = 400;
                res.error = "overlapping_spans";
                res.message = "dead_spans must be sorted and disjoint";
                return;
            }
        }
    } else {
        ranges.emplace_back(req.start_offset, req.end_offset);
    }

    // Phase 1: validate every range before any mutation.
    std::vector<RangePlan> plans(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        std::string code;
        std::string msg;
        if (!plan_range(st, req.file_path, ranges[i].first, ranges[i].second,
                        req.revive, plans[i], code, msg)) {
            res.http_status = (code == "unknown_file") ? 404 : 400;
            res.error = code;
            res.message = msg;
            return;
        }
    }

    // Opus Audit Window #2 P1: pre-check the per-file line-ordinal space for
    // every span this request would register, so exec_range can never fail
    // mid-mutation (atomicity across multi-range requests).
    uint64_t needed_ordinals = 0;
    for (const RangePlan& p : plans) {
        if (p.idempotent) {
            continue;
        }
        if (req.revive || req.append_tokens > 0) {
            ++needed_ordinals;
        }
    }
    if (needed_ordinals > 0) {
        uint64_t cur = 0;
        const auto cit = st.line_counter.find(req.file_path);
        if (cit != st.line_counter.end()) {
            cur = cit->second;
        }
        if (cur + needed_ordinals >
            std::numeric_limits<uint32_t>::max()) {
            res.http_status = 400;
            res.error = "too_many_spans";
            res.message = "too many spans for file";
            return;
        }
    }

    // Overflow-checked post-apply token-space size (P1: a wrapping sum would
    // bypass the attention/scores range validation).
    uint64_t expected_total = st.journal.total_tokens();
    for (const RangePlan& p : plans) {
        if (p.idempotent) {
            continue;
        }
        const uint64_t add =
            req.revive ? (p.end - p.start)
                       : static_cast<uint64_t>(req.append_tokens);
        if (add > std::numeric_limits<uint64_t>::max() - expected_total) {
            res.http_status = 400;
            res.error = "token_space_overflow";
            res.message = "request would overflow the token space";
            return;
        }
        expected_total += add;
    }

    for (const auto& kv : req.attention) {
        if (kv.first >= expected_total || kv.second >= expected_total) {
            res.http_status = 400;
            res.error = "attention_out_of_range";
            res.message = "attention token offset outside the token space";
            return;
        }
    }
    if (!req.scores.empty()) {
        if (req.top_k == 0) {
            res.http_status = 400;
            res.error = "invalid_top_k";
            res.message = "top_k must be >= 1 when scores are provided";
            return;
        }
        if (req.scores.size() > kMaxCertScores) {
            res.http_status = 400;
            res.error = "oversize_scores";
            res.message = "scores exceed kMaxCertScores";
            return;
        }
        if (req.scores.size() > expected_total) {
            res.http_status = 400;
            res.error = "scores_out_of_range";
            res.message = "scores longer than the token space";
            return;
        }
    }

    // Phase 2: execute.
    if (req.dry_run) {
        // Opus Audit Window #2 P2-2: honest, mutation-free dry run. The
        // would-be counts are reported, the downstream impact is COMPUTED on
        // a throwaway copy of the reverse-attention index (the live index's
        // CSR cache and cumulative counters stay untouched), and the
        // certificate runs through the pure free function against the current
        // bitmap — no state and no counter of any kind is mutated.
        res.dry_run = true;
        res.applied = false;
        std::vector<std::pair<size_t, size_t>> would_be_dead;
        for (const RangePlan& p : plans) {
            if (p.idempotent) {
                res.idempotent_replay = true;
                continue;
            }
            if (req.revive) {
                res.appended_tokens += static_cast<size_t>(p.end - p.start);
            } else {
                res.tombstoned_bits += p.live_bits;
                for (const auto& r : p.live_ranges) {
                    would_be_dead.push_back(r);
                }
            }
        }
        if (!would_be_dead.empty()) {
            tj::DsaReverseAttentionIndex revidx_copy = st.revidx;
            const tj::DownstreamImpactResult impact =
                revidx_copy.affected_downstream_blocks_for_ranges(
                    would_be_dead, tj::kDefaultRevIdxMaxHops,
                    tj::kDefaultRevIdxFallbackRatio);
            res.downstream_blocks = impact.downstream_block_count;
            if (impact.should_fallback_to_suffix_prefill) {
                res.suffix_prefill_fallback = true;
            }
            if (!impact.coverage_ok) {
                res.attention_coverage_ok = false;
                if (impact.truncated) {
                    res.attention_truncated = true;
                }
                res.suffix_prefill_fallback = true;
            }
        }
        if (!req.scores.empty()) {
            res.certificate_run = true;
            res.cert = tj::verify_zero_change_certificate(
                req.scores.data(), req.scores.size(), req.top_k,
                st.journal.bitmap());
            res.certificate_ok = res.cert.certified;
        }
        res.journal_seq = st.journal.commit_seq();
        return;
    }

    // Pre-allocate everything the exec loop can grow (P1 strong guarantee):
    // op log, per-file span list, and the reverse-index block array sized for
    // the post-apply token space — so no allocation failure can strand a
    // half-applied request. Audit2b A5a: grow GEOMETRICALLY when full instead
    // of reserve(size + plans) on every request — the old per-request reserve
    // reallocated the op log / span list on every single-plan request
    // (quadratic total copy cost over many edits). Growth stays bounded at
    // ~2x capacity (no unbounded over-allocation).
    if (st.ops.size() + plans.size() > st.ops.capacity()) {
        st.ops.reserve(std::max(st.ops.size() + plans.size(),
                                std::max<size_t>(16, st.ops.capacity() * 2)));
    }
    const auto fspit = st.file_spans.find(req.file_path);
    if (fspit != st.file_spans.end() &&
        fspit->second.size() + plans.size() > fspit->second.capacity()) {
        fspit->second.reserve(
            std::max(fspit->second.size() + plans.size(),
                     std::max<size_t>(16, fspit->second.capacity() * 2)));
    }
    const size_t want_blocks =
        blocks_for_tokens(static_cast<size_t>(expected_total));
    if (want_blocks > st.revidx.num_blocks()) {
        st.revidx.resize_blocks(want_blocks);
    }

    // Audit2b A5b: request fingerprint, computed once per request (only when
    // a key is present) and carried into the op log ("rfp") and key cache.
    const uint64_t req_fp =
        req.request_id.empty() ? 0 : fingerprint_request(req);
    for (const RangePlan& p : plans) {
        if (p.idempotent) {
            res.idempotent_replay = true;
            continue;
        }
        exec_range(st, req.file_path, p, req.append_tokens, req.revive, res,
                   req.request_id, req_fp);
        if (res.http_status >= 400) {
            return;  // unreachable: all failure modes pre-validated above
        }
    }
    for (const auto& kv : req.attention) {
        if (st.revidx.record_token_attention(static_cast<size_t>(kv.first),
                                             static_cast<size_t>(kv.second))) {
            ++res.attention_recorded;
        } else {
            ++res.attention_rejected;
        }
    }
    if (!req.scores.empty()) {
        run_cert_impl(st, req.scores, req.top_k, &res);
    }
    res.applied = (res.commits > 0);
    res.journal_seq = st.journal.commit_seq();

    // Opus Audit Window #2 P2-3 + Audit2b A5b/c: remember the outcome under
    // the client's request_id (with its request fingerprint) so a retried
    // POST returns this response instead of re-executing (a retried revive
    // can no longer append a second copy). At the kMaxIdempotencyKeys cap the
    // oldest key is evicted (FIFO) so new keys stay idempotent.
    if (!req.request_id.empty() && res.http_status == 200) {
        store_idempotency(st, req.request_id, res, req_fp);
    }
}

// ---- HTTP handlers ------------------------------------------------------------

inline TombstoneHttpResponse TombstoneHttpBridge::handle_status() const {
    if (!enabled_.load(std::memory_order_acquire)) {
        TombstoneHttpResponse r;
        r.http_status = 200;
        r.body = disabled_status_body();
        return r;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        TombstoneHttpResponse r;
        r.http_status = 200;
        r.body = disabled_status_body();
        return r;
    }
    return build_status_response();
}

inline TombstoneHttpResponse TombstoneHttpBridge::handle_apply(
    const TombstoneApplyRequest& req) {
    if (!enabled_.load(std::memory_order_acquire)) {
        TombstoneHttpResponse r;
        r.http_status = 200;
        r.body = disabled_apply_body();
        return r;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        TombstoneHttpResponse r;
        r.http_status = 200;
        r.body = disabled_apply_body();
        return r;
    }
    ApplyResult res;
    apply_impl(*st_, cfg_, req, res);
    return build_apply_response(res);
}

inline TombstoneHttpResponse TombstoneHttpBridge::build_status_response() const {
    namespace detail = tombstone_http_detail;
    const TombstoneHttpStats s = stats_impl(*st_, cfg_);
    std::string b;
    b += "{\"schema\":";
    detail::json_write_string(b, kTombstoneHttpSchema);
    b += ",\"enabled\":true";
    b += ",\"opt_in_env\":";
    detail::json_write_string(b, cfg_.opt_in_env);
    b += ",\"snapshot_path\":";
    detail::json_write_string(b, cfg_.snapshot_path);
    b += ",\"bitmap_bytes\":" + std::to_string(s.bitmap_bytes);
    b += ",\"bitmap_tokens\":" + std::to_string(s.bitmap_tokens);
    b += ",\"tombstoned_count\":" + std::to_string(s.tombstoned_count);
    b += ",\"live_count\":" + std::to_string(s.live_count);
    b += ",\"dead_ratio\":" + detail::json_fmt_double(s.dead_ratio);
    b += ",\"journal_commits\":" + std::to_string(s.journal_commits);
    b += ",\"journal_entries\":" + std::to_string(s.journal_entries);
    b += ",\"journal_live_entries\":" + std::to_string(s.journal_live_entries);
    b += ",\"journal_dead_ratio\":" +
         detail::json_fmt_double(s.journal_dead_ratio);
    b += ",\"needs_compaction\":" + detail::json_bool(s.needs_compaction);
    b += ",\"file_spans\":" + std::to_string(s.file_spans);
    b += ",\"active_file_spans\":" + std::to_string(s.active_file_spans);
    b += ",\"zero_change_certificate\":{\"checks\":" +
         std::to_string(s.cert_checks) +
         ",\"certified\":" + std::to_string(s.cert_certified) +
         ",\"mismatch\":" + std::to_string(s.cert_mismatch) +
         ",\"last_certified\":" + detail::json_bool(s.last_cert_certified) +
         ",\"last_unmasked_tombstone_hits\":" +
         std::to_string(st_->has_last_cert ? st_->last_cert.unmasked_tombstone_hits
                                           : 0) +
         ",\"last_compacted_mismatches\":" +
         std::to_string(st_->has_last_cert ? st_->last_cert.compacted_mismatches
                                           : 0) +
         "}";
    b += ",\"dsa_reverse_index\":{\"blocks\":" +
         std::to_string(s.revidx_blocks) +
         ",\"edges\":" + std::to_string(s.revidx_edges) +
         ",\"host_ram_bytes\":" + std::to_string(s.revidx_host_ram_bytes) +
         ",\"truncated_queries\":" + std::to_string(s.revidx_truncated_queries) +
         ",\"out_of_range_src_blocks\":" +
         std::to_string(s.revidx_out_of_range_src_blocks) + "}";
    b += ",\"total_host_bytes\":" + std::to_string(s.total_host_bytes);
    b += "}";
    TombstoneHttpResponse r;
    r.http_status = 200;
    r.body = std::move(b);
    return r;
}

inline TombstoneHttpResponse TombstoneHttpBridge::build_apply_response(
    const ApplyResult& res) const {
    namespace detail = tombstone_http_detail;
    std::string b;
    b += "{\"schema\":";
    detail::json_write_string(b, kTombstoneHttpSchema);
    b += ",\"enabled\":true";
    b += ",\"applied\":" + detail::json_bool(res.applied);
    b += ",\"revived\":" + detail::json_bool(res.revived);
    b += ",\"dry_run\":" + detail::json_bool(res.dry_run);
    b += ",\"idempotent_replay\":" + detail::json_bool(res.idempotent_replay);
    b += ",\"tombstoned_bits\":" + std::to_string(res.tombstoned_bits);
    b += ",\"appended_tokens\":" + std::to_string(res.appended_tokens);
    b += ",\"commits\":" + std::to_string(res.commits);
    b += ",\"journal_seq\":" + std::to_string(res.journal_seq);
    b += ",\"certificate_run\":" + detail::json_bool(res.certificate_run);
    b += ",\"certificate_ok\":" + detail::json_bool(res.certificate_ok);
    if (res.certificate_run) {
        b += ",\"certificate\":{\"valid\":" +
             detail::json_bool(res.cert.valid) +
             ",\"certified\":" + detail::json_bool(res.cert.certified) +
             ",\"exact_compacted_parity\":" +
             detail::json_bool(res.cert.exact_compacted_parity) +
             ",\"unmasked_had_zero_tombstones\":" +
             detail::json_bool(res.cert.unmasked_had_zero_tombstones) +
             ",\"bit_identical_to_unmasked\":" +
             detail::json_bool(res.cert.bit_identical_to_unmasked) +
             ",\"effective_k\":" + std::to_string(res.cert.effective_k) +
             ",\"live_count\":" + std::to_string(res.cert.live_count) +
             ",\"compacted_mismatches\":" +
             std::to_string(res.cert.compacted_mismatches) +
             ",\"unmasked_tombstone_hits\":" +
             std::to_string(res.cert.unmasked_tombstone_hits) +
             ",\"dead_leaked_into_masked_topk\":" +
             std::to_string(res.cert.dead_leaked_into_masked_topk) + "}";
    }
    b += ",\"downstream_blocks\":" + std::to_string(res.downstream_blocks);
    b += ",\"suffix_prefill_fallback\":" +
         detail::json_bool(res.suffix_prefill_fallback);
    b += ",\"attention_recorded\":" + std::to_string(res.attention_recorded);
    b += ",\"attention_rejected\":" + std::to_string(res.attention_rejected);
    b += ",\"attention_coverage_ok\":" +
         detail::json_bool(res.attention_coverage_ok);
    b += ",\"attention_truncated\":" +
         detail::json_bool(res.attention_truncated);
    if (!res.erratum.empty()) {
        b += ",\"erratum\":";
        detail::json_write_string(b, res.erratum);
    }
    if (!res.reason.empty()) {
        b += ",\"reason\":";
        detail::json_write_string(b, res.reason);
    }
    if (!res.error.empty()) {
        b += ",\"error\":";
        detail::json_write_string(b, res.error);
        b += ",\"message\":";
        detail::json_write_string(b, res.message);
    }
    b += "}";
    TombstoneHttpResponse r;
    r.http_status = res.http_status;
    r.body = std::move(b);
    return r;
}

inline TombstoneHttpResponse TombstoneHttpBridge::error_response(
    int status, const std::string& code, const std::string& message) const {
    namespace detail = tombstone_http_detail;
    std::string b;
    b += "{\"schema\":";
    detail::json_write_string(b, kTombstoneHttpSchema);
    b += ",\"enabled\":" + detail::json_bool(enabled());
    b += ",\"applied\":false,\"error\":";
    detail::json_write_string(b, code);
    b += ",\"message\":";
    detail::json_write_string(b, message);
    b += "}";
    TombstoneHttpResponse r;
    r.http_status = status;
    r.body = std::move(b);
    return r;
}

inline TombstoneHttpResponse TombstoneHttpBridge::method_not_allowed_response(
    std::string_view allowed) const {
    namespace detail = tombstone_http_detail;
    std::string b;
    b += "{\"schema\":";
    detail::json_write_string(b, kTombstoneHttpSchema);
    b += ",\"enabled\":" + detail::json_bool(enabled());
    b += ",\"error\":\"method_not_allowed\",\"allowed\":";
    detail::json_write_string(b, allowed);
    b += ",\"message\":\"method not allowed for this route\"}";
    TombstoneHttpResponse r;
    r.http_status = 405;
    r.body = std::move(b);
    return r;
}

inline bool TombstoneHttpBridge::request_from_json(
    const tombstone_http_detail::JsonValue& root, TombstoneApplyRequest& req,
    std::string& err) {
    namespace detail = tombstone_http_detail;
    using detail::JsonValue;
    // Opus Audit Window #2 P2-6: track field presence so a missing
    // start_offset/end_offset can be rejected instead of silently becoming 0.
    bool has_file = false;
    bool has_start = false;
    bool has_end = false;
    if (const JsonValue* v = root.find("file_path")) {
        if (!detail::json_as_string(*v, req.file_path)) {
            err = "file_path must be a string";
            return false;
        }
        has_file = true;
    } else if (const JsonValue* v = root.find("file_id")) {
        if (!detail::json_as_string(*v, req.file_path)) {
            err = "file_id must be a string";
            return false;
        }
        has_file = true;
    }
    if (const JsonValue* v = root.find("start_offset")) {
        if (!detail::json_as_u64(*v, req.start_offset)) {
            err = "start_offset must be a non-negative integer";
            return false;
        }
        has_start = true;
    }
    if (const JsonValue* v = root.find("end_offset")) {
        if (!detail::json_as_u64(*v, req.end_offset)) {
            err = "end_offset must be a non-negative integer";
            return false;
        }
        has_end = true;
    }
    if (const JsonValue* v = root.find("dead_spans")) {
        if (v->type != JsonValue::Type::Array) {
            err = "dead_spans must be an array of [start,end) pairs";
            return false;
        }
        for (const JsonValue& e : v->elements) {
            if (e.type != JsonValue::Type::Array || e.elements.size() != 2) {
                err = "dead_spans entries must be [start,end) pairs";
                return false;
            }
            uint64_t a = 0;
            uint64_t b = 0;
            if (!detail::json_as_u64(e.elements[0], a) ||
                !detail::json_as_u64(e.elements[1], b)) {
                err = "dead_spans offsets must be non-negative integers";
                return false;
            }
            req.dead_spans.emplace_back(a, b);
        }
    }
    if (const JsonValue* v = root.find("reason")) {
        if (!detail::json_as_string(*v, req.reason)) {
            err = "reason must be a string";
            return false;
        }
    }
    if (const JsonValue* v = root.find("schema_version")) {
        if (!detail::json_as_string(*v, req.schema_version)) {
            err = "schema_version must be a string";
            return false;
        }
    }
    if (const JsonValue* v = root.find("dry_run")) {
        if (!detail::json_as_bool(*v, req.dry_run)) {
            err = "dry_run must be a boolean";
            return false;
        }
    }
    if (const JsonValue* v = root.find("revive")) {
        if (!detail::json_as_bool(*v, req.revive)) {
            err = "revive must be a boolean";
            return false;
        }
    }
    if (const JsonValue* v = root.find("append_tokens")) {
        uint64_t n = 0;
        if (!detail::json_as_u64(*v, n)) {
            err = "append_tokens must be a non-negative integer";
            return false;
        }
        // Opus Audit Window #2 P1: cap before the size_t cast so a near-2^64
        // value is rejected here (400 invalid_field) instead of wrapping.
        if (n > kMaxAppendTokens) {
            err = "append_tokens exceeds kMaxAppendTokens";
            return false;
        }
        req.append_tokens = static_cast<size_t>(n);
    }
    if (const JsonValue* v = root.find("request_id")) {
        if (!detail::json_as_string(*v, req.request_id)) {
            err = "request_id must be a string";
            return false;
        }
        // Audit2b A5d: cap the idempotency key length so an oversized id can
        // never enter the key cache or be persisted into the snapshot op log
        // (previously a 200 KB id was accepted and saved). Surfaced by the
        // caller as 400 invalid_field.
        if (req.request_id.size() > kMaxRequestIdBytes) {
            err = "request_id exceeds kMaxRequestIdBytes (128 bytes)";
            return false;
        }
    }
    if (const JsonValue* v = root.find("top_k")) {
        uint64_t n = 0;
        if (!detail::json_as_u64(*v, n)) {
            err = "top_k must be a non-negative integer";
            return false;
        }
        req.top_k = static_cast<size_t>(n);
    }
    if (const JsonValue* v = root.find("scores")) {
        if (v->type != JsonValue::Type::Array) {
            err = "scores must be an array of numbers";
            return false;
        }
        for (const JsonValue& e : v->elements) {
            double d = 0.0;
            if (!detail::json_as_double(e, d)) {
                err = "scores must be an array of numbers";
                return false;
            }
            req.scores.push_back(static_cast<float>(d));
        }
    }
    if (const JsonValue* v = root.find("attention")) {
        if (v->type != JsonValue::Type::Array) {
            err = "attention must be an array of [dst,src] pairs";
            return false;
        }
        for (const JsonValue& e : v->elements) {
            if (e.type != JsonValue::Type::Array || e.elements.size() != 2) {
                err = "attention entries must be [dst,src] pairs";
                return false;
            }
            uint64_t a = 0;
            uint64_t b = 0;
            if (!detail::json_as_u64(e.elements[0], a) ||
                !detail::json_as_u64(e.elements[1], b)) {
                err = "attention offsets must be non-negative integers";
                return false;
            }
            req.attention.emplace_back(a, b);
        }
    }
    // Opus Audit Window #2 P2-6: explicit offsets are required — a missing
    // start_offset must never silently become 0. Precedence: a request with
    // no file identifier at all still reports missing_file from apply_impl.
    if (has_file && req.dead_spans.empty() && (!has_start || !has_end)) {
        err = "start_offset and end_offset are required when dead_spans is "
              "not provided";
        return false;
    }
    return true;
}

inline std::optional<TombstoneHttpResponse> TombstoneHttpBridge::route_dispatch(
    std::string_view method, std::string_view path, std::string_view body_json) {
    namespace detail = tombstone_http_detail;
    if (path == kTombstoneStatusPath) {
        if (method != "GET") {
            return method_not_allowed_response("GET");
        }
        return handle_status();
    }
    if (path == kTombstoneApplyPath) {
        if (method != "POST") {
            return method_not_allowed_response("POST");
        }
        // Opus Audit Window #2 P2-1: a disabled bridge is a STRICT no-op —
        // answer deterministically before the body is looked at (no size
        // check, no JSON parse), so invalid or oversize bodies still get the
        // identical 200 "enabled":false response.
        if (!enabled()) {
            TombstoneHttpResponse r;
            r.http_status = 200;
            r.body = disabled_apply_body();
            return r;
        }
        if (body_json.size() > kMaxJsonBodyBytes) {
            return error_response(400, "body_too_large",
                                  "request body exceeds kMaxJsonBodyBytes");
        }
        detail::JsonValue root;
        if (detail::is_blank(body_json)) {
            root.type = detail::JsonValue::Type::Object;  // empty body == {}
        } else {
            detail::JsonParser parser(body_json);
            if (!parser.parse(root) ||
                root.type != detail::JsonValue::Type::Object) {
                return error_response(400, "invalid_json",
                                      "body must be a single JSON object");
            }
        }
        TombstoneApplyRequest req;
        std::string field_err;
        if (!request_from_json(root, req, field_err)) {
            return error_response(400, "invalid_field", field_err);
        }
        return handle_apply(req);
    }
    return std::nullopt;
}

// ---- persistence (op-log replay; the journal header has no serialize APIs) ---

inline bool TombstoneHttpBridge::persist(std::string* err) {
    if (!enabled_.load(std::memory_order_acquire)) {
        if (err) *err = "bridge disabled";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        if (err) *err = "bridge disabled";
        return false;
    }
    if (cfg_.snapshot_path.empty()) {
        if (err) *err = "no snapshot_path configured";
        return false;
    }
    return persist_locked(cfg_.snapshot_path, err);
}

inline bool TombstoneHttpBridge::persist_locked(const std::string& dir,
                                                std::string* err) const {
    namespace detail = tombstone_http_detail;
    namespace fs = std::filesystem;
    namespace tj = tombstone_journal;
    std::error_code ec;
    fs::create_directories(fs::path(dir), ec);
    if (ec) {
        if (err) *err = "create_directories failed: " + ec.message();
        return false;
    }

    std::string json;
    json += "{\"schema\":";
    detail::json_write_string(json, kTombstoneHttpSnapshotSchema);
    json += ",\"opt_in_env\":";
    detail::json_write_string(json, cfg_.opt_in_env);
    json += ",\"cert\":{\"checks\":" + std::to_string(st_->cert_checks) +
            ",\"certified\":" + std::to_string(st_->cert_certified) +
            ",\"mismatch\":" + std::to_string(st_->cert_mismatch) +
            ",\"has_last\":" + detail::json_bool(st_->has_last_cert);
    if (st_->has_last_cert) {
        const tj::ZeroChangeCertificate& c = st_->last_cert;
        json += ",\"last\":{\"valid\":" + detail::json_bool(c.valid) +
                ",\"exact_compacted_parity\":" +
                detail::json_bool(c.exact_compacted_parity) +
                ",\"unmasked_had_zero_tombstones\":" +
                detail::json_bool(c.unmasked_had_zero_tombstones) +
                ",\"bit_identical_to_unmasked\":" +
                detail::json_bool(c.bit_identical_to_unmasked) +
                ",\"certified\":" + detail::json_bool(c.certified) +
                ",\"effective_k\":" + std::to_string(c.effective_k) +
                ",\"live_count\":" + std::to_string(c.live_count) +
                ",\"compacted_mismatches\":" +
                std::to_string(c.compacted_mismatches) +
                ",\"unmasked_tombstone_hits\":" +
                std::to_string(c.unmasked_tombstone_hits) +
                ",\"dead_leaked_into_masked_topk\":" +
                std::to_string(c.dead_leaked_into_masked_topk) + "}";
    }
    json += "}";

    json += ",\"revidx\":{\"edges\":[";
    bool first_edge = true;
    const size_t num_blocks = st_->revidx.num_blocks();
    for (size_t s = 0; s < num_blocks; ++s) {
        for (const uint32_t d : st_->revidx.direct_dependents(
                 static_cast<uint32_t>(s))) {
            if (!first_edge) {
                json += ",";
            }
            first_edge = false;
            json += "[" + std::to_string(s) + "," + std::to_string(d) + "]";
        }
        // Opus Audit Window #2 P2-5: enforce the load size limit on SAVE so
        // a snapshot that could never be loaded again is never written (and
        // a pre-existing good snapshot is never clobbered).
        if (json.size() > kMaxSnapshotBytes) {
            if (err) *err = "snapshot exceeds kMaxSnapshotBytes";
            return false;
        }
    }
    json += "]}";

    json += ",\"ops\":[";
    for (size_t i = 0; i < st_->ops.size(); ++i) {
        const OpRecord& op = st_->ops[i];
        if (i != 0) {
            json += ",";
        }
        json += "{\"op\":";
        switch (op.kind) {
            case OpKind::Ingest:
                json += "\"ingest\",\"file\":";
                detail::json_write_string(json, op.file);
                json += ",\"tokens\":" + std::to_string(op.a);
                break;
            case OpKind::Apply:
                json += "\"apply\",\"file\":";
                detail::json_write_string(json, op.file);
                json += ",\"start\":" + std::to_string(op.a) +
                        ",\"end\":" + std::to_string(op.b) +
                        ",\"append\":" + std::to_string(op.c);
                if (!op.request_id.empty()) {
                    json += ",\"rid\":";
                    detail::json_write_string(json, op.request_id);
                    // Audit2b A5b: persist the request fingerprint so the
                    // replayed key-cache entry can reject same-key /
                    // different-field retries after a reload.
                    json += ",\"rfp\":" + std::to_string(op.request_fp);
                }
                break;
            case OpKind::Revive:
                json += "\"revive\",\"file\":";
                detail::json_write_string(json, op.file);
                json += ",\"start\":" + std::to_string(op.a) +
                        ",\"end\":" + std::to_string(op.b);
                if (!op.request_id.empty()) {
                    json += ",\"rid\":";
                    detail::json_write_string(json, op.request_id);
                    json += ",\"rfp\":" + std::to_string(op.request_fp);
                }
                break;
        }
        json += "}";
        if (json.size() > kMaxSnapshotBytes) {
            if (err) *err = "snapshot exceeds kMaxSnapshotBytes";
            return false;
        }
    }
    json += "]}";

    if (json.size() > kMaxSnapshotBytes) {
        if (err) *err = "snapshot exceeds kMaxSnapshotBytes";
        return false;
    }

    const fs::path final_path = fs::path(dir) / kTombstoneSnapshotFileName;
    const fs::path tmp_path =
        fs::path(dir) / (std::string(kTombstoneSnapshotFileName) + ".tmp");
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (err) *err = "cannot open snapshot for writing";
            return false;
        }
        out << json;
        out.flush();
        if (!out.good()) {
            if (err) *err = "snapshot write failed";
            return false;
        }
    }
    // Opus Audit Window #2 P2-5: fsync the tmp file BEFORE the rename so a
    // crash cannot leave a partial/zero-length snapshot under the final name.
    if (!detail::fsync_file(tmp_path.string(), err)) {
        std::error_code ignored;
        fs::remove(tmp_path, ignored);
        return false;
    }
    fs::rename(tmp_path, final_path, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp_path, ignored);
        if (err) *err = "snapshot rename failed: " + ec.message();
        return false;
    }
    detail::fsync_dir_best_effort(dir);  // persist the rename itself
    return true;
}

inline bool TombstoneHttpBridge::load_snapshot(const std::string& dir,
                                               std::string* err) {
    if (!enabled_.load(std::memory_order_acquire)) {
        if (err) *err = "bridge disabled";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!st_) {
        if (err) *err = "bridge disabled";
        return false;
    }
    auto fresh = std::make_unique<State>();
    if (cfg_.initial_reserve_tokens > 0) {
        fresh->journal =
            tombstone_journal::AppendOnlyHunkJournal(cfg_.initial_reserve_tokens);
    }
    if (!load_into(*fresh, dir, err, /*missing_ok=*/false)) {
        return false;  // current state untouched
    }
    st_ = std::move(fresh);
    cfg_.snapshot_path = dir;
    return true;
}

inline bool TombstoneHttpBridge::load_into(State& fresh, const std::string& dir,
                                           std::string* err,
                                           bool missing_ok) const {
    namespace detail = tombstone_http_detail;
    namespace fs = std::filesystem;

    const fs::path path = fs::path(dir) / kTombstoneSnapshotFileName;
    std::error_code ec;
    const bool exists = fs::exists(path, ec);
    // Opus Audit Window #2 P2-5: ONLY a genuine not-found (ENOENT) means "no
    // snapshot". Any other status error (permission denied, ENOTDIR, ...) is
    // surfaced so a load failure can never be mistaken for a fresh start
    // that close() would then overwrite with an empty snapshot.
    if (ec && ec != std::errc::no_such_file_or_directory) {
        if (err) *err = "snapshot status failed: " + ec.message();
        return false;
    }
    if (!exists) {
        // Some standard libraries report ENOTDIR (a path component that is
        // not a directory) as plain "not found" with NO error code, which
        // would be indistinguishable from a genuine ENOENT. Walk the ancestor
        // chain of the snapshot directory: an existing ancestor that is not
        // a directory means the path can never hold a snapshot — surface it
        // as an error, never as a fresh start that close() would overwrite.
        for (fs::path p = fs::path(dir); !p.empty();) {
            std::error_code ec2;
            const bool pexists = fs::exists(p, ec2);
            if (ec2 && ec2 != std::errc::no_such_file_or_directory) {
                if (err) *err = "snapshot status failed: " + ec2.message();
                return false;
            }
            if (pexists) {
                const bool isdir = fs::is_directory(p, ec2);
                if (ec2) {
                    if (err) *err = "snapshot status failed: " + ec2.message();
                    return false;
                }
                if (!isdir) {
                    if (err) {
                        *err = "snapshot path crosses a non-directory "
                               "component: " + p.string();
                    }
                    return false;
                }
            }
            const fs::path parent = p.parent_path();
            if (parent == p) {
                break;  // filesystem root
            }
            p = parent;
        }
        if (missing_ok) {
            return true;  // fresh start
        }
        if (err) *err = "missing snapshot: " + path.string();
        return false;
    }
    // Size-check BEFORE reading so an oversize file is rejected without
    // being slurped into memory.
    const uint64_t fsize = fs::file_size(path, ec);
    if (ec) {
        if (err) *err = "snapshot size check failed: " + ec.message();
        return false;
    }
    if (fsize > kMaxSnapshotBytes) {
        if (err) *err = "snapshot exceeds kMaxSnapshotBytes";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open snapshot";
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    if (text.size() > kMaxSnapshotBytes) {
        if (err) *err = "snapshot exceeds kMaxSnapshotBytes";
        return false;
    }
    try {
        return replay_snapshot_text(fresh, text, err);
    } catch (const std::exception& e) {
        // Replay must fail cleanly (the caller's state is untouched), never
        // propagate — e.g. bad_alloc from a corrupt snapshot's expansions or
        // std::length_error from a journal limit check.
        if (err) *err = std::string("snapshot replay failed: ") + e.what();
        return false;
    }
}

inline bool TombstoneHttpBridge::replay_snapshot_text(State& fresh,
                                                      const std::string& text,
                                                      std::string* err) const {
    namespace detail = tombstone_http_detail;
    namespace tj = tombstone_journal;
    using detail::JsonValue;

    JsonValue root;
    detail::JsonParser parser(text);
    if (!parser.parse(root) || root.type != JsonValue::Type::Object) {
        if (err) *err = "corrupt snapshot JSON";
        return false;
    }
    const JsonValue* schema = root.find("schema");
    if (schema == nullptr || schema->type != JsonValue::Type::String ||
        schema->text != kTombstoneHttpSnapshotSchema) {
        if (err) *err = "bad snapshot schema tag";
        return false;
    }

    auto corrupt = [&](const std::string& what) {
        if (err) *err = "corrupt snapshot: " + what;
        return false;
    };

    if (const JsonValue* cert = root.find("cert")) {
        if (cert->type != JsonValue::Type::Object) {
            return corrupt("cert");
        }
        uint64_t v = 0;
        if (const JsonValue* p = cert->find("checks")) {
            if (!detail::json_as_u64(*p, v)) return corrupt("cert.checks");
            fresh.cert_checks = v;
        }
        if (const JsonValue* p = cert->find("certified")) {
            if (!detail::json_as_u64(*p, v)) return corrupt("cert.certified");
            fresh.cert_certified = v;
        }
        if (const JsonValue* p = cert->find("mismatch")) {
            if (!detail::json_as_u64(*p, v)) return corrupt("cert.mismatch");
            fresh.cert_mismatch = v;
        }
        bool has_last = false;
        if (const JsonValue* p = cert->find("has_last")) {
            if (!detail::json_as_bool(*p, has_last)) {
                return corrupt("cert.has_last");
            }
        }
        fresh.has_last_cert = has_last;
        if (has_last) {
            const JsonValue* last = cert->find("last");
            if (last == nullptr || last->type != JsonValue::Type::Object) {
                return corrupt("cert.last");
            }
            tj::ZeroChangeCertificate c{};
            bool b = false;
            uint64_t n = 0;
            auto read_bool = [&](const char* key, bool& field) {
                const JsonValue* p = last->find(key);
                if (p == nullptr) return true;
                if (!detail::json_as_bool(*p, b)) return false;
                field = b;
                return true;
            };
            auto read_u64 = [&](const char* key, size_t& field) {
                const JsonValue* p = last->find(key);
                if (p == nullptr) return true;
                if (!detail::json_as_u64(*p, n)) return false;
                field = static_cast<size_t>(n);
                return true;
            };
            if (!read_bool("valid", c.valid) ||
                !read_bool("exact_compacted_parity", c.exact_compacted_parity) ||
                !read_bool("unmasked_had_zero_tombstones",
                           c.unmasked_had_zero_tombstones) ||
                !read_bool("bit_identical_to_unmasked",
                           c.bit_identical_to_unmasked) ||
                !read_bool("certified", c.certified) ||
                !read_u64("effective_k", c.effective_k) ||
                !read_u64("live_count", c.live_count) ||
                !read_u64("compacted_mismatches", c.compacted_mismatches) ||
                !read_u64("unmasked_tombstone_hits", c.unmasked_tombstone_hits) ||
                !read_u64("dead_leaked_into_masked_topk",
                          c.dead_leaked_into_masked_topk)) {
                return corrupt("cert.last fields");
            }
            fresh.last_cert = c;
        }
    }

    if (const JsonValue* ops = root.find("ops")) {
        if (ops->type != JsonValue::Type::Array) {
            return corrupt("ops");
        }
        for (const JsonValue& op : ops->elements) {
            if (op.type != JsonValue::Type::Object) {
                return corrupt("op entry");
            }
            const JsonValue* kindv = op.find("op");
            const JsonValue* filev = op.find("file");
            if (kindv == nullptr || kindv->type != JsonValue::Type::String ||
                filev == nullptr || filev->type != JsonValue::Type::String) {
                return corrupt("op kind/file");
            }
            const std::string& file = filev->text;
            uint64_t a = 0;
            uint64_t b = 0;
            uint64_t c = 0;
            // Opus Audit Window #2 P2-3: optional idempotency key, rebuilt
            // into the fresh state's key cache after the op replays.
            std::string rid;
            if (const JsonValue* p = op.find("rid")) {
                if (p->type != JsonValue::Type::String) {
                    return corrupt("op rid");
                }
                rid = p->text;
            }
            // Audit2b A5b: optional request fingerprint ("rfp"); absent in
            // pre-Audit2b snapshots -> 0 = legacy wildcard (accept any retry).
            uint64_t rfp = 0;
            if (const JsonValue* p = op.find("rfp")) {
                if (!detail::json_as_u64(*p, rfp)) {
                    return corrupt("op rfp");
                }
            }
            auto read_field = [&](const char* key, uint64_t& out) {
                const JsonValue* p = op.find(key);
                if (p == nullptr) return false;
                return detail::json_as_u64(*p, out);
            };
            // Rebuild the stored response for an op that carried a request_id
            // (P2-3): core fields the replay can know honestly. Audit2b A5b/c:
            // stored together with the op's request fingerprint via the same
            // evict-oldest store path as the live code; over-long legacy rids
            // (A5d, pre-cap snapshots) are not cached.
            auto rebuild_idem_entry = [&](const ApplyResult& dummy) {
                if (rid.empty() || rid.size() > kMaxRequestIdBytes) {
                    return;
                }
                ApplyResult stored;
                stored.http_status = 200;
                stored.applied = (dummy.commits > 0);
                stored.revived = dummy.revived;
                stored.commits = dummy.commits;
                stored.tombstoned_bits = dummy.tombstoned_bits;
                stored.appended_tokens = dummy.appended_tokens;
                stored.erratum = dummy.erratum;
                stored.journal_seq = fresh.journal.commit_seq();
                store_idempotency(fresh, rid, stored, rfp);
            };
            if (kindv->text == "ingest") {
                if (!read_field("tokens", a)) return corrupt("op.tokens");
                // Opus Audit Window #2 P1: same limit as the live path,
                // checked BEFORE the size_t cast and before any mutation.
                if (a > kMaxIngestTokens) {
                    return corrupt("op tokens exceed kMaxIngestTokens");
                }
                std::string e;
                if (!ingest_impl(fresh, file, static_cast<size_t>(a), &e)) {
                    if (err) *err = "replay ingest failed: " + e;
                    return false;
                }
            } else if (kindv->text == "apply") {
                if (!read_field("start", a) || !read_field("end", b) ||
                    !read_field("append", c)) {
                    return corrupt("op apply fields");
                }
                // Opus Audit Window #2 P1: same append cap as the live path.
                if (c > kMaxAppendTokens) {
                    return corrupt("op append exceeds kMaxAppendTokens");
                }
                RangePlan plan;
                std::string code;
                std::string msg;
                if (!plan_range(fresh, file, a, b, /*revive=*/false, plan, code,
                                msg)) {
                    if (err) *err = "replay apply rejected: " + msg;
                    return false;
                }
                if (plan.idempotent) {
                    if (err) *err = "replay apply diverged (idempotent)";
                    return false;
                }
                ApplyResult dummy;
                exec_range(fresh, file, plan, static_cast<size_t>(c),
                           /*revive=*/false, dummy, rid, rfp);
                if (dummy.http_status >= 400) {
                    if (err) *err = "replay apply failed: " + dummy.message;
                    return false;
                }
                rebuild_idem_entry(dummy);
            } else if (kindv->text == "revive") {
                if (!read_field("start", a) || !read_field("end", b)) {
                    return corrupt("op revive fields");
                }
                RangePlan plan;
                std::string code;
                std::string msg;
                if (!plan_range(fresh, file, a, b, /*revive=*/true, plan, code,
                                msg)) {
                    if (err) *err = "replay revive rejected: " + msg;
                    return false;
                }
                ApplyResult dummy;
                exec_range(fresh, file, plan, 0, /*revive=*/true, dummy, rid,
                           rfp);
                if (dummy.http_status >= 400) {
                    if (err) *err = "replay revive failed: " + dummy.message;
                    return false;
                }
                rebuild_idem_entry(dummy);
            } else {
                return corrupt("unknown op kind");
            }
        }
    }

    if (const JsonValue* rev = root.find("revidx")) {
        if (rev->type != JsonValue::Type::Object) {
            return corrupt("revidx");
        }
        if (const JsonValue* edges = rev->find("edges")) {
            if (edges->type != JsonValue::Type::Array) {
                return corrupt("revidx.edges");
            }
            struct Edge {
                uint32_t src;
                uint32_t dst;
            };
            std::vector<Edge> edge_list;
            for (const JsonValue& e : edges->elements) {
                if (e.type != JsonValue::Type::Array || e.elements.size() != 2) {
                    return corrupt("revidx edge entry");
                }
                uint64_t s = 0;
                uint64_t d = 0;
                if (!detail::json_as_u64(e.elements[0], s) ||
                    !detail::json_as_u64(e.elements[1], d) ||
                    s > std::numeric_limits<uint32_t>::max() ||
                    d > std::numeric_limits<uint32_t>::max()) {
                    return corrupt("revidx edge values");
                }
                edge_list.push_back(Edge{static_cast<uint32_t>(s),
                                         static_cast<uint32_t>(d)});
            }
            // Opus Audit Window #2 P2-5: bound every edge block id by the
            // replayed token space BEFORE allocating. Live edges always
            // reference blocks inside blocks_for_tokens(total_tokens), so an
            // edge outside that bound is corrupt — and must never force a
            // multi-GiB csr_offsets_ allocation (uint32 max id ~ 16 GiB).
            const size_t need =
                blocks_for_tokens(fresh.journal.total_tokens());
            for (const Edge& e : edge_list) {
                if (static_cast<size_t>(e.src) >= need ||
                    static_cast<size_t>(e.dst) >= need) {
                    return corrupt("revidx edge block out of range");
                }
            }
            fresh.revidx = tj::DsaReverseAttentionIndex(
                need, tj::kRevIdxBlockTokens, /*enforce_causal=*/true);
            for (const Edge& e : edge_list) {
                if (!fresh.revidx.record_block_attention(e.dst, e.src)) {
                    return corrupt("revidx edge rejected on replay");
                }
            }
            fresh.revidx.finalize_csr();
        }
    }
    return true;
}

}  // namespace nemochonk
}  // namespace hf
