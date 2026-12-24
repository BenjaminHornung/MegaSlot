#include "nemochonk_tombstone_http.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nh = hf::nemochonk;
namespace detail = hf::nemochonk::tombstone_http_detail;
namespace tj = hf::nemochonk::tombstone_journal;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         #cond);                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

namespace {

std::string g_temp_root;

// ---- helpers ---------------------------------------------------------------

// Independent JSON sanity check (deliberately does NOT reuse the header
// parser): balanced braces/brackets, balanced quotes, no raw control chars.
bool json_sanity(const std::string& s) {
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (in_str) {
            if (esc) {
                esc = false;
                continue;
            }
            if (ch == '\\') {
                esc = true;
                continue;
            }
            if (ch == '"') {
                in_str = false;
                continue;
            }
            if (c < 0x20u) {
                return false;
            }
            continue;
        }
        switch (ch) {
            case '"': in_str = true; break;
            case '{':
            case '[': ++depth; break;
            case '}':
            case ']':
                if (--depth < 0) {
                    return false;
                }
                break;
            default:
                if (c < 0x20u && ch != ' ' && ch != '\t' && ch != '\n' &&
                    ch != '\r') {
                    return false;
                }
        }
    }
    return !in_str && !esc && depth == 0;
}

struct ParsedBody {
    detail::JsonValue root;
    bool ok = false;
};

ParsedBody parse_body(const std::string& body) {
    ParsedBody p;
    detail::JsonParser parser(body);
    p.ok = parser.parse(p.root) &&
           p.root.type == detail::JsonValue::Type::Object;
    return p;
}

bool field_u64(const detail::JsonValue& root, const char* key, uint64_t& out) {
    const detail::JsonValue* v = root.find(key);
    return v != nullptr && detail::json_as_u64(*v, out);
}

bool field_bool(const detail::JsonValue& root, const char* key, bool& out) {
    const detail::JsonValue* v = root.find(key);
    return v != nullptr && detail::json_as_bool(*v, out);
}

bool field_str(const detail::JsonValue& root, const char* key,
               std::string& out) {
    const detail::JsonValue* v = root.find(key);
    return v != nullptr && detail::json_as_string(*v, out);
}

bool field_double(const detail::JsonValue& root, const char* key, double& out) {
    const detail::JsonValue* v = root.find(key);
    return v != nullptr && detail::json_as_double(*v, out);
}

// RAII: guarantees NEFON_TOMBSTONE_JOURNAL (and its MEGASLOT_ primary) is
// unset on construction and destruction so sub-tests never leak env state.
struct EnvScope {
    EnvScope() { hf::env::unset(nh::kTombstoneJournalEnvVar); }
    ~EnvScope() { hf::env::unset(nh::kTombstoneJournalEnvVar); }
};

std::string make_temp_dir(const std::string& name) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(g_temp_root) / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir.string();
}

nh::TombstoneHttpConfig enabled_cfg() {
    nh::TombstoneHttpConfig cfg;
    cfg.enabled = true;
    return cfg;
}

// ============================================================================
// Suite 0: JSON detail parser/writer unit checks
// ============================================================================
void test_json_detail() {
    using detail::JsonValue;

    // writer escaping round-trip
    const std::string raw_input("a\"b\\c\nd\t\x01");
    std::string out;
    detail::json_write_string(out, raw_input);
    CHECK(out == "\"a\\\"b\\\\c\\nd\\t\\u0001\"");
    JsonValue v;
    detail::JsonParser p1(out);
    CHECK(p1.parse(v) && v.type == JsonValue::Type::String);
    CHECK(v.text == raw_input);

    // unicode escapes (BMP + surrogate pair)
    detail::JsonParser p2("\"\\u00e9\\u20ac\"");
    CHECK(p2.parse(v) && v.text == std::string("\xc3\xa9\xe2\x82\xac", 5));
    detail::JsonParser p3("\"\\ud83d\\ude00\"");
    CHECK(p3.parse(v) && v.text == std::string("\xf0\x9f\x98\x80", 4));

    // numbers
    detail::JsonParser p4("-12.5e2");
    CHECK(p4.parse(v) && v.type == JsonValue::Type::Number &&
          v.number == -1250.0);
    uint64_t u = 0;
    CHECK(!detail::json_as_u64(v, u));  // negative/fraction rejected for u64
    detail::JsonParser p5("42");
    CHECK(p5.parse(v) && detail::json_as_u64(v, u) && u == 42);
    detail::JsonParser p6("18446744073709551615");  // uint64 max
    CHECK(p6.parse(v) && detail::json_as_u64(v, u) &&
          u == std::numeric_limits<uint64_t>::max());

    // malformed inputs rejected
    const char* bad[] = {"",          "{",           "[1,",      "{\"a\":}",
                         "\"unterm",  "01",          "1.",       "{\"a\":1} x",
                         "[1,2",      "tru",         "\"a\x01\"", "1 2",
                         "\"\\q\"",   "{\"a\" 1}",   "[}",        "nul"};
    for (const char* s : bad) {
        JsonValue tmp;
        detail::JsonParser bp(s);
        CHECK(!bp.parse(tmp));
    }

    // depth limit
    std::string deep;
    for (int i = 0; i < 100; ++i) deep += "[";
    for (int i = 0; i < 100; ++i) deep += "]";
    JsonValue tmp;
    detail::JsonParser dp(deep);
    CHECK(!dp.parse(tmp));

    // double formatting guard
    CHECK(detail::json_fmt_double(0.5) == "0.5");
    CHECK(detail::json_fmt_double(
              std::numeric_limits<double>::infinity()) == "0");
    CHECK(detail::json_fmt_double(
              std::numeric_limits<double>::quiet_NaN()) == "0");
    CHECK(detail::json_bool(true) == "true");
    CHECK(detail::json_bool(false) == "false");
}

// ============================================================================
// Suite 1: env opt-in resolution semantics
// ============================================================================
void test_env_resolution() {
    EnvScope env;
    nh::TombstoneHttpConfig cfg;

    hf::env::unset(nh::kTombstoneJournalEnvVar);
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(!cfg.enabled);
    CHECK(cfg.snapshot_path.empty());
    CHECK(cfg.opt_in_env.empty());
    CHECK(!cfg.load_on_init && !cfg.persist_on_close);

    const char* falsy[] = {"",      "0",     "false", "FALSE", "off",
                           "Off",   "no",    "NO",    "  off  ", "0 "};
    for (const char* v : falsy) {
        hf::env::set(nh::kTombstoneJournalEnvVar, v);
        cfg = nh::resolve_tombstone_http_config_from_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.snapshot_path.empty());
        CHECK(!cfg.load_on_init && !cfg.persist_on_close);
    }

    const char* truthy[] = {"1", "on", "true", "yes", "ON", "True", " YES "};
    for (const char* v : truthy) {
        hf::env::set(nh::kTombstoneJournalEnvVar, v);
        cfg = nh::resolve_tombstone_http_config_from_env();
        CHECK(cfg.enabled);
        CHECK(cfg.snapshot_path.empty());
        CHECK(!cfg.load_on_init && !cfg.persist_on_close);
        CHECK(cfg.opt_in_env == v);
    }

    hf::env::set(nh::kTombstoneJournalEnvVar, "/tmp/ntj_state");
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(cfg.enabled);
    CHECK(cfg.snapshot_path == "/tmp/ntj_state");
    CHECK(cfg.load_on_init && cfg.persist_on_close);
    CHECK(cfg.opt_in_env == "/tmp/ntj_state");

    hf::env::set(nh::kTombstoneJournalEnvVar, "relative/dir");
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(cfg.enabled && cfg.snapshot_path == "relative/dir");

    // a non-token value is treated as a path
    hf::env::set(nh::kTombstoneJournalEnvVar, "2");
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(cfg.enabled && cfg.snapshot_path == "2");

#if !defined(_WIN32)
    // MEGASLOT_* primary wins over the NEFON_* legacy spelling (env_compat).
    ::unsetenv("NEFON_TOMBSTONE_JOURNAL");
    ::unsetenv("MEGASLOT_TOMBSTONE_JOURNAL");
    ::setenv("NEFON_TOMBSTONE_JOURNAL", "0", 1);
    ::setenv("MEGASLOT_TOMBSTONE_JOURNAL", "1", 1);
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(cfg.enabled);  // MEGASLOT_ wins
    ::unsetenv("MEGASLOT_TOMBSTONE_JOURNAL");
    cfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(!cfg.enabled);  // NEFON_ alone still honored
    ::unsetenv("NEFON_TOMBSTONE_JOURNAL");
#endif

    hf::env::unset(nh::kTombstoneJournalEnvVar);
    CHECK(hf::env::get(nh::kTombstoneJournalEnvVar) == nullptr);
}

// ============================================================================
// Suite 2: disabled bridge = strict no-op, zero overhead, zero files
// ============================================================================
void test_disabled_bridge() {
    EnvScope env;
    const std::string dir = make_temp_dir("disabled");

    nh::TombstoneHttpBridge b;  // never initialized
    CHECK(!b.enabled());
    auto st = b.stats();
    CHECK(!st.enabled);
    CHECK(st.bitmap_bytes == 0 && st.bitmap_tokens == 0);
    CHECK(st.tombstoned_count == 0 && st.journal_commits == 0);
    CHECK(st.total_host_bytes == 0 && st.file_spans == 0);
    CHECK(st.revidx_host_ram_bytes == 0);

    nh::TombstoneHttpConfig cfg = nh::resolve_tombstone_http_config_from_env();
    cfg.snapshot_path = dir;  // even with a path set, disabled must not touch it
    CHECK(b.init(cfg));
    CHECK(!b.enabled());

    // status: deterministic minimal JSON, HTTP 200
    auto resp = b.handle_status();
    CHECK(resp.http_status == 200);
    CHECK(resp.content_type == "application/json");
    CHECK(json_sanity(resp.body));
    CHECK(resp.body.find("\"enabled\":false") != std::string::npos);
    CHECK(resp.body.find("\"bitmap_bytes\":0") != std::string::npos);
    CHECK(resp.body.find("\"schema\":\"nemochonk.tombstone-http/v1\"") !=
          std::string::npos);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = true;
    CHECK(field_bool(p.root, "enabled", flag) && !flag);
    uint64_t n = 1;
    CHECK(field_u64(p.root, "bitmap_bytes", n) && n == 0);
    CHECK(field_u64(p.root, "tombstoned_count", n) && n == 0);
    CHECK(field_u64(p.root, "journal_commits", n) && n == 0);
    CHECK(field_u64(p.root, "journal_live_entries", n) && n == 0);
    CHECK(field_u64(p.root, "file_spans", n) && n == 0);
    CHECK(field_u64(p.root, "total_host_bytes", n) && n == 0);
    const detail::JsonValue* zcc = p.root.find("zero_change_certificate");
    CHECK(zcc != nullptr &&
          zcc->type == detail::JsonValue::Type::Object);
    CHECK(field_u64(*zcc, "checks", n) && n == 0);
    const detail::JsonValue* rev = p.root.find("dsa_reverse_index");
    CHECK(rev != nullptr &&
          rev->type == detail::JsonValue::Type::Object);
    CHECK(field_u64(*rev, "host_ram_bytes", n) && n == 0);

    // apply: strict no-op
    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 100;
    auto aresp = b.handle_apply(req);
    CHECK(aresp.http_status == 200);
    CHECK(json_sanity(aresp.body));
    CHECK(aresp.body.find("\"enabled\":false") != std::string::npos);
    CHECK(aresp.body.find("\"applied\":false") != std::string::npos);
    auto ap = parse_body(aresp.body);
    CHECK(ap.ok);
    CHECK(field_bool(ap.root, "applied", flag) && !flag);

    st = b.stats();
    CHECK(st.bitmap_bytes == 0 && st.tombstoned_count == 0 &&
          st.journal_commits == 0 && st.file_spans == 0);

    // every mutating/persisting API refuses while disabled
    std::string err;
    CHECK(!b.ingest_file("a.cpp", 100, &err));
    CHECK(!err.empty());
    CHECK(!b.record_attention(10, 5));
    CHECK(!b.run_certificate(std::vector<float>(10, 1.0f), 5));
    CHECK(!b.is_tombstoned(0));
    CHECK(!b.persist(&err));
    CHECK(!b.load_snapshot(dir, &err));

    // route_dispatch: both routes answered, unknown rejected, wrong method 405
    auto r1 = b.route_dispatch("GET", nh::kTombstoneStatusPath, "");
    CHECK(r1.has_value() && r1->http_status == 200);
    CHECK(r1->body.find("\"enabled\":false") != std::string::npos);
    CHECK(json_sanity(r1->body));
    auto r2 = b.route_dispatch("POST", nh::kTombstoneApplyPath, "{}");
    CHECK(r2.has_value() && r2->http_status == 200);
    CHECK(r2->body.find("\"applied\":false") != std::string::npos);
    auto r3 = b.route_dispatch("GET", nh::kTombstoneApplyPath, "");
    CHECK(r3.has_value() && r3->http_status == 405);
    CHECK(json_sanity(r3->body));
    CHECK(r3->body.find("\"error\":\"method_not_allowed\"") !=
          std::string::npos);
    CHECK(r3->body.find("\"allowed\":\"POST\"") != std::string::npos);
    auto r4 = b.route_dispatch("POST", nh::kTombstoneStatusPath, "{}");
    CHECK(r4.has_value() && r4->http_status == 405);
    CHECK(r4->body.find("\"allowed\":\"GET\"") != std::string::npos);
    CHECK(!b.route_dispatch("GET", "/api/does_not_exist", "").has_value());
    auto r6 = b.route_dispatch("DELETE", nh::kTombstoneStatusPath, "");
    CHECK(r6.has_value() && r6->http_status == 405);
    auto r7 = b.route_dispatch("get", nh::kTombstoneStatusPath, "");
    CHECK(r7.has_value() && r7->http_status == 405);  // method case-sensitive
    CHECK(!b.route_dispatch("GET", "/api/tombstone/status/", "")
               .has_value());  // exact path match only

    // zero files created in the temp dir
    b.close();
    std::error_code ec;
    CHECK(std::filesystem::is_empty(std::filesystem::path(dir), ec));
    CHECK(!ec);
}

// ============================================================================
// Suite 3: enabled status fields + ingest
// ============================================================================
void test_enabled_status_and_ingest() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.enabled());

    auto resp = b.handle_status();
    CHECK(resp.http_status == 200);
    CHECK(json_sanity(resp.body));
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    std::string s;
    CHECK(field_str(p.root, "schema", s) &&
          s == "nemochonk.tombstone-http/v1");
    bool flag = false;
    CHECK(field_bool(p.root, "enabled", flag) && flag);
    uint64_t n = 999;
    CHECK(field_u64(p.root, "bitmap_bytes", n) && n == 0);
    CHECK(field_u64(p.root, "bitmap_tokens", n) && n == 0);
    CHECK(field_u64(p.root, "tombstoned_count", n) && n == 0);
    CHECK(field_u64(p.root, "live_count", n) && n == 0);
    CHECK(field_u64(p.root, "journal_commits", n) && n == 0);
    CHECK(field_u64(p.root, "journal_entries", n) && n == 0);
    CHECK(field_u64(p.root, "journal_live_entries", n) && n == 0);
    CHECK(field_u64(p.root, "file_spans", n) && n == 0);
    CHECK(field_u64(p.root, "active_file_spans", n) && n == 0);
    CHECK(field_bool(p.root, "needs_compaction", flag) && !flag);
    CHECK(field_str(p.root, "opt_in_env", s) && s.empty());
    CHECK(field_str(p.root, "snapshot_path", s) && s.empty());
    double d = -1.0;
    CHECK(field_double(p.root, "dead_ratio", d) && d == 0.0);
    CHECK(field_double(p.root, "journal_dead_ratio", d) && d == 0.0);
    const detail::JsonValue* zcc = p.root.find("zero_change_certificate");
    CHECK(zcc != nullptr);
    CHECK(field_u64(*zcc, "checks", n) && n == 0);
    CHECK(field_u64(*zcc, "certified", n) && n == 0);
    CHECK(field_u64(*zcc, "mismatch", n) && n == 0);
    CHECK(field_bool(*zcc, "last_certified", flag) && !flag);
    const detail::JsonValue* rev = p.root.find("dsa_reverse_index");
    CHECK(rev != nullptr);
    CHECK(field_u64(*rev, "blocks", n) && n == 0);
    CHECK(field_u64(*rev, "edges", n) && n == 0);
    CHECK(field_u64(*rev, "host_ram_bytes", n));
    CHECK(field_u64(p.root, "total_host_bytes", n) && n > 0);

    // ingest
    std::string err;
    CHECK(b.ingest_file("a.cpp", 1000, &err));
    CHECK(b.ingest_file("a.cpp", 500, &err));
    CHECK(b.ingest_file("b.cpp", 400, &err));
    CHECK(!b.ingest_file("bad.cpp", 0, &err));
    CHECK(!b.ingest_file("", 100, &err));
    CHECK(!b.ingest_file("huge.cpp",
                         static_cast<size_t>(nh::kMaxIngestTokens) + 1, &err));

    auto st = b.stats();
    CHECK(st.enabled);
    CHECK(st.bitmap_tokens == 1900);
    CHECK(st.bitmap_bytes ==
          tj::TombstoneBitmap::words_for_tokens(1900) * sizeof(uint64_t));
    CHECK(st.file_spans == 3);
    CHECK(st.active_file_spans == 3);
    CHECK(st.journal_commits == 0);
    CHECK(st.tombstoned_count == 0);
    CHECK(st.live_count == 1900);
    CHECK(st.revidx_blocks == 4);  // ceil(1900 / 512)
    CHECK(st.revidx_host_ram_bytes > 0);
    CHECK(!b.is_tombstoned(0));
    CHECK(!b.is_tombstoned(1899));
    CHECK(!b.is_tombstoned(1900));  // OOB safe

    resp = b.handle_status();
    p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_u64(p.root, "bitmap_tokens", n) && n == 1900);
    CHECK(field_u64(p.root, "bitmap_bytes", n) &&
          n == tj::TombstoneBitmap::words_for_tokens(1900) * 8);
    CHECK(field_u64(p.root, "file_spans", n) && n == 3);
    CHECK(field_u64(p.root, "active_file_spans", n) && n == 3);
    const detail::JsonValue* rev2 = p.root.find("dsa_reverse_index");
    CHECK(rev2 != nullptr);
    CHECK(field_u64(*rev2, "blocks", n) && n == 4);
}

// ============================================================================
// Suite 4: apply happy path (bits set, journal commits, status counters)
// ============================================================================
void test_apply_happy_path() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("a.cpp", 500));   // [1000,1500)
    CHECK(b.ingest_file("b.cpp", 400));   // [1500,1900)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    req.reason = "first edit";
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    CHECK(json_sanity(resp.body));
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_bool(p.root, "revived", flag) && !flag);
    CHECK(field_bool(p.root, "dry_run", flag) && !flag);
    CHECK(field_bool(p.root, "idempotent_replay", flag) && !flag);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 1000);
    CHECK(field_u64(p.root, "appended_tokens", n) && n == 0);
    CHECK(field_u64(p.root, "commits", n) && n == 1);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 1);
    CHECK(field_bool(p.root, "certificate_run", flag) && !flag);
    CHECK(field_bool(p.root, "certificate_ok", flag) && flag);  // vacuous
    std::string s;
    CHECK(field_str(p.root, "reason", s) && s == "first edit");
    CHECK(field_str(p.root, "erratum", s) &&
          s.find("ERRATUM") != std::string::npos);
    CHECK(p.root.find("error") == nullptr);

    for (size_t i = 0; i < 1000; i += 99) {
        CHECK(b.is_tombstoned(i));
    }
    CHECK(b.is_tombstoned(999));
    CHECK(!b.is_tombstoned(1000));
    CHECK(!b.is_tombstoned(1500));

    auto st = b.stats();
    CHECK(st.tombstoned_count == 1000);
    CHECK(st.journal_commits == 1);
    CHECK(st.journal_entries == 1);
    CHECK(st.journal_live_entries == 0);  // pure tombstone appended no span
    CHECK(st.active_file_spans == 2);
    CHECK(st.file_spans == 3);
    CHECK(std::fabs(st.dead_ratio - 1000.0 / 1900.0) < 1e-12);
    CHECK(st.needs_compaction);  // 0.526 >= 0.25 default threshold

    auto sresp = b.handle_status();
    auto sp = parse_body(sresp.body);
    CHECK(sp.ok);
    CHECK(field_u64(sp.root, "tombstoned_count", n) && n == 1000);
    CHECK(field_u64(sp.root, "journal_commits", n) && n == 1);
    CHECK(field_bool(sp.root, "needs_compaction", flag) && flag);
    double d = 0.0;
    CHECK(field_double(sp.root, "journal_dead_ratio", d) &&
          std::fabs(d - 1000.0 / 1900.0) < 1e-5);

    // second span of a.cpp
    req.start_offset = 1000;
    req.end_offset = 1500;
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 500);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 2);

    // b.cpp span [1500,1900)
    req.file_path = "b.cpp";
    req.start_offset = 1500;
    req.end_offset = 1900;
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 400);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 3);

    st = b.stats();
    CHECK(st.tombstoned_count == 1900);
    CHECK(st.live_count == 0);
    CHECK(std::fabs(st.dead_ratio - 1.0) < 1e-12);
}

// ============================================================================
// Suite 5: apply validation (400/404, state unchanged)
// ============================================================================
void test_apply_validation() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("a.cpp", 500));   // [1000,1500)
    CHECK(b.ingest_file("b.cpp", 400));   // [1500,1900)
    CHECK(b.ingest_file("big.cpp",
                        static_cast<size_t>(nh::kMaxApplySpanTokens)));
    // big.cpp == [1900, 1900 + kMaxApplySpanTokens)

    const auto before = b.stats();

    auto expect_error = [&](const nh::TombstoneApplyRequest& req, int status,
                            const char* code) {
        auto resp = b.handle_apply(req);
        CHECK(resp.http_status == status);
        CHECK(json_sanity(resp.body));
        auto p = parse_body(resp.body);
        CHECK(p.ok);
        std::string s;
        CHECK(field_str(p.root, "error", s) && s == code);
        bool flag = true;
        CHECK(field_bool(p.root, "applied", flag) && !flag);
        const auto after = b.stats();
        CHECK(after.tombstoned_count == before.tombstoned_count);
        CHECK(after.journal_commits == before.journal_commits);
        CHECK(after.bitmap_tokens == before.bitmap_tokens);
        CHECK(after.file_spans == before.file_spans);
        CHECK(after.active_file_spans == before.active_file_spans);
    };

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 500;
    req.end_offset = 100;
    expect_error(req, 400, "reversed_span");

    req.start_offset = 100;
    req.end_offset = 100;
    expect_error(req, 400, "empty_span");

    req.start_offset = 0;
    req.end_offset = 2000;  // beyond a.cpp extent [0,1500)
    expect_error(req, 400, "out_of_range");

    req.start_offset = 1500;  // owned by b.cpp, not a.cpp
    req.end_offset = 1900;
    expect_error(req, 400, "out_of_range");

    req.file_path = "nope.cpp";
    req.start_offset = 0;
    req.end_offset = 10;
    expect_error(req, 404, "unknown_file");

    req.file_path = "a.cpp";
    req.start_offset = 500;  // partial overlap of live span [0,1000)
    req.end_offset = 1000;
    expect_error(req, 400, "unaligned_span");

    req.start_offset = 500;  // partial overlap of two spans
    req.end_offset = 1200;
    expect_error(req, 400, "unaligned_span");

    req.file_path = "big.cpp";
    req.start_offset = 1900;
    req.end_offset = 1900 + nh::kMaxApplySpanTokens + 1;
    expect_error(req, 400, "oversize_span");

    req = nh::TombstoneApplyRequest{};
    expect_error(req, 400, "missing_file");

    req = nh::TombstoneApplyRequest{};
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    req.schema_version = "v99";
    expect_error(req, 400, "unknown_schema");

    req.schema_version.clear();
    req.revive = true;
    req.append_tokens = 5;
    expect_error(req, 400, "invalid_combination");

    req.revive = false;
    req.dead_spans = {{0, 1000}};
    expect_error(req, 400, "invalid_combination");

    // route-level JSON validation
    auto r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "{not json");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_json\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "[1,2,3]");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_json\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"missing_file\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":-5,"
                         "\"end_offset\":100}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":1.5,"
                         "\"end_offset\":100}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":123,\"start_offset\":0,"
                         "\"end_offset\":100}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0,"
                         "\"end_offset\":100,\"dry_run\":\"yes\"}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0,"
                         "\"end_offset\":1000,\"schema_version\":\"v2\"}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"unknown_schema\"") != std::string::npos);

    const auto after = b.stats();
    CHECK(after.tombstoned_count == before.tombstoned_count);
    CHECK(after.journal_commits == before.journal_commits);

    // schema aliases accepted (dry_run -> no mutation)
    nh::TombstoneApplyRequest alias;
    alias.file_path = "a.cpp";
    alias.start_offset = 0;
    alias.end_offset = 1000;
    alias.dry_run = true;
    alias.schema_version = "v1";
    auto resp = b.handle_apply(alias);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    bool flag = false;
    CHECK(field_bool(p.root, "dry_run", flag) && flag);
    alias.schema_version = nh::kTombstoneHttpSchema;
    resp = b.handle_apply(alias);
    CHECK(resp.http_status == 200);

    // valid maximal-size apply on big.cpp (length == kMaxApplySpanTokens)
    nh::TombstoneApplyRequest big;
    big.file_path = "big.cpp";
    big.start_offset = 1900;
    big.end_offset = 1900 + nh::kMaxApplySpanTokens;
    resp = b.handle_apply(big);
    CHECK(resp.http_status == 200);
    p = parse_body(resp.body);
    uint64_t n = 0;
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_u64(p.root, "tombstoned_bits", n) &&
          n == nh::kMaxApplySpanTokens);
    CHECK(b.stats().tombstoned_count == nh::kMaxApplySpanTokens);
}

// ============================================================================
// Suite 6: idempotency + dry_run
// ============================================================================
void test_idempotency_and_dry_run() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("b.cpp", 500));   // [1000,1500)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    req.dry_run = true;
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "dry_run", flag) && flag);
    CHECK(field_bool(p.root, "applied", flag) && !flag);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 1000);  // would-be
    CHECK(field_u64(p.root, "commits", n) && n == 0);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 0);
    auto st = b.stats();
    CHECK(st.tombstoned_count == 0 && st.journal_commits == 0);
    CHECK(!b.is_tombstoned(0));

    // dry_run on an invalid range still validates -> 400
    req.start_offset = 500;
    req.end_offset = 500;
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 400);

    // real apply
    req = nh::TombstoneApplyRequest{};
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 1);

    // re-apply: deterministic idempotent no-op
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "applied", flag) && !flag);
    CHECK(field_bool(p.root, "idempotent_replay", flag) && flag);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 0);
    CHECK(field_u64(p.root, "commits", n) && n == 0);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 1);  // unchanged
    st = b.stats();
    CHECK(st.tombstoned_count == 1000 && st.journal_commits == 1);

    // dry_run revive on the tombstoned range
    req.revive = true;
    req.dry_run = true;
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "dry_run", flag) && flag);
    CHECK(field_bool(p.root, "revived", flag) && !flag);
    CHECK(field_u64(p.root, "appended_tokens", n) && n == 1000);  // would-be
    st = b.stats();
    CHECK(st.live_count == 500 && st.journal_commits == 1);  // unchanged
}

// ============================================================================
// Suite 7: revive (append-only restoration + erratum)
// ============================================================================
void test_revive() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("a.cpp", 500));   // [1000,1500)
    CHECK(b.ingest_file("b.cpp", 400));   // [1500,1900)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto st = b.stats();
    CHECK(st.tombstoned_count == 1000 && st.live_count == 900);

    // revive: append-only restoration
    req.revive = true;
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    CHECK(json_sanity(resp.body));
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_bool(p.root, "revived", flag) && flag);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "appended_tokens", n) && n == 1000);
    CHECK(field_u64(p.root, "commits", n) && n == 1);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 2);
    std::string s;
    CHECK(field_str(p.root, "erratum", s) &&
          s.find("ERRATUM") != std::string::npos);

    st = b.stats();
    CHECK(st.journal_commits == 2);
    CHECK(st.bitmap_tokens == 2900);    // 1900 + 1000 appended at tail
    CHECK(st.live_count == 1900);       // 900 + 1000
    CHECK(st.tombstoned_count == 1000);  // old bits remain (append-only)
    CHECK(st.file_spans == 4);
    CHECK(st.active_file_spans == 3);
    CHECK(st.journal_live_entries == 1);  // revive entry's span is active
    CHECK(b.is_tombstoned(0));
    CHECK(b.is_tombstoned(999));
    CHECK(!b.is_tombstoned(1900));  // revived hunk [1900,2900) is live
    CHECK(!b.is_tombstoned(2899));

    // revive on a live range -> 400
    nh::TombstoneApplyRequest bad;
    bad.file_path = "b.cpp";
    bad.start_offset = 1500;
    bad.end_offset = 1900;
    bad.revive = true;
    resp = b.handle_apply(bad);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"revive_not_tombstoned\"") !=
          std::string::npos);

    // revive on a mixed dead+live range -> 400
    bad.file_path = "a.cpp";
    bad.start_offset = 0;
    bad.end_offset = 1500;  // [0,1000) dead + [1000,1500) live
    resp = b.handle_apply(bad);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"revive_not_tombstoned\"") !=
          std::string::npos);

    // revive unknown file -> 404
    bad.file_path = "nope.cpp";
    bad.start_offset = 0;
    bad.end_offset = 10;
    resp = b.handle_apply(bad);
    CHECK(resp.http_status == 404);
}

// ============================================================================
// Suite 8: append_tokens (replace semantics)
// ============================================================================
void test_append_replace() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    req.append_tokens = 200;
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "applied", flag) && flag);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 1000);
    CHECK(field_u64(p.root, "appended_tokens", n) && n == 200);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 1);

    auto st = b.stats();
    CHECK(st.bitmap_tokens == 1200);
    CHECK(st.tombstoned_count == 1000);
    CHECK(st.live_count == 200);
    CHECK(st.file_spans == 2);
    CHECK(st.active_file_spans == 1);  // only the new hunk
    CHECK(st.journal_live_entries == 1);
    CHECK(b.is_tombstoned(0) && b.is_tombstoned(999));
    CHECK(!b.is_tombstoned(1000) && !b.is_tombstoned(1199));

    // apply on the appended hunk [1000,1200)
    req = nh::TombstoneApplyRequest{};
    req.file_path = "a.cpp";
    req.start_offset = 1000;
    req.end_offset = 1200;
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 200);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 2);
    st = b.stats();
    CHECK(st.tombstoned_count == 1200 && st.live_count == 0);
}

// ============================================================================
// Suite 9: dead_spans (multi-range apply)
// ============================================================================
void test_dead_spans_multi() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 100));  // [0,100)
    CHECK(b.ingest_file("a.cpp", 100));  // [100,200)
    CHECK(b.ingest_file("a.cpp", 100));  // [200,300)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.dead_spans = {{0, 100}, {200, 300}};
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "applied", flag) && flag);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 200);
    CHECK(field_u64(p.root, "commits", n) && n == 2);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 2);
    CHECK(b.is_tombstoned(0) && b.is_tombstoned(99));
    CHECK(!b.is_tombstoned(100) && !b.is_tombstoned(199));
    CHECK(b.is_tombstoned(200) && b.is_tombstoned(299));

    // range covering live + already-dead spans: only live bits are newly dead
    req.dead_spans = {{0, 300}};
    resp = b.handle_apply(req);
    p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 100);
    CHECK(field_u64(p.root, "journal_seq", n) && n == 3);
    CHECK(b.stats().tombstoned_count == 300);

    // invalid later range -> 400 with zero mutation (validate-all-first)
    nh::TombstoneHttpBridge b2;
    CHECK(b2.init(enabled_cfg()));
    CHECK(b2.ingest_file("a.cpp", 100));
    CHECK(b2.ingest_file("a.cpp", 100));
    CHECK(b2.ingest_file("a.cpp", 100));
    nh::TombstoneApplyRequest bad;
    bad.file_path = "a.cpp";
    bad.dead_spans = {{0, 100}, {150, 250}};  // 2nd overlaps live [100,200)
    resp = b2.handle_apply(bad);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"unaligned_span\"") != std::string::npos);
    auto after = b2.stats();
    CHECK(after.tombstoned_count == 0 && after.journal_commits == 0);
    CHECK(!b2.is_tombstoned(0));

    // overlapping dead_spans entries -> 400
    bad.dead_spans = {{0, 100}, {50, 150}};
    resp = b2.handle_apply(bad);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"overlapping_spans\"") !=
          std::string::npos);

    // dead_spans via the JSON route
    auto r = b2.route_dispatch("POST", nh::kTombstoneApplyPath,
                               "{\"file_path\":\"a.cpp\","
                               "\"dead_spans\":[[0,100],[200,300]]}");
    CHECK(r.has_value() && r->http_status == 200);
    auto jp = parse_body(r->body);
    CHECK(jp.ok);
    CHECK(field_bool(jp.root, "applied", flag) && flag);
    CHECK(field_u64(jp.root, "tombstoned_bits", n) && n == 200);
}

// ============================================================================
// Suite 10: 0-Change Certificate integration
// ============================================================================
void test_certificate() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("b.cpp", 1000));  // [1000,2000)
    CHECK(b.ingest_file("c.cpp", 1000));  // [2000,3000)

    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    CHECK(b.handle_apply(req).http_status == 200);  // [0,1000) dead

    // top scores in the LIVE region -> zero-change vs unmasked holds
    std::vector<float> scores(3000);
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = static_cast<float>(i);
    }
    tj::ZeroChangeCertificate cert;
    CHECK(b.run_certificate(scores, 10, &cert));
    CHECK(cert.valid && cert.certified);
    CHECK(cert.unmasked_had_zero_tombstones);
    CHECK(cert.bit_identical_to_unmasked);
    CHECK(cert.unmasked_tombstone_hits == 0);
    auto st = b.stats();
    CHECK(st.cert_checks == 1 && st.cert_certified == 1 &&
          st.cert_mismatch == 0);
    CHECK(st.last_cert_certified);

    // top scores in the TOMBSTONED region -> not zero-change vs unmasked,
    // but still certified (masked top-k == compacted top-k exactly)
    std::vector<float> scores2(3000, -1.0f);
    for (size_t i = 0; i < 1000; ++i) {
        scores2[i] = 1000.0f - static_cast<float>(i);
    }
    CHECK(b.run_certificate(scores2, 10, &cert));
    CHECK(cert.valid && cert.certified);
    CHECK(!cert.unmasked_had_zero_tombstones);
    CHECK(cert.unmasked_tombstone_hits == 10);
    CHECK(cert.compacted_mismatches == 0);
    CHECK(cert.dead_leaked_into_masked_topk == 0);
    st = b.stats();
    CHECK(st.cert_checks == 2 && st.cert_certified == 2 &&
          st.cert_mismatch == 0);

    // NaN score -> certificate invalid -> mismatch counter
    std::vector<float> scores3 = scores;
    scores3[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(b.run_certificate(scores3, 10, &cert));
    CHECK(!cert.valid);
    CHECK(!cert.certified);
    st = b.stats();
    CHECK(st.cert_checks == 3 && st.cert_certified == 2 &&
          st.cert_mismatch == 1);
    CHECK(!st.last_cert_certified);

    // invalid inputs refused
    CHECK(!b.run_certificate({}, 5));
    CHECK(!b.run_certificate(scores, 0));
    std::vector<float> too_long(4000, 1.0f);
    CHECK(!b.run_certificate(too_long, 5));

    // status surfaces the counters
    auto sresp = b.handle_status();
    auto sp = parse_body(sresp.body);
    CHECK(sp.ok);
    const detail::JsonValue* zcc = sp.root.find("zero_change_certificate");
    CHECK(zcc != nullptr);
    uint64_t n = 0;
    CHECK(field_u64(*zcc, "checks", n) && n == 3);
    CHECK(field_u64(*zcc, "certified", n) && n == 2);
    CHECK(field_u64(*zcc, "mismatch", n) && n == 1);
    bool flag = true;
    CHECK(field_bool(*zcc, "last_certified", flag) && !flag);

    // certificate via apply request (scores + top_k) on b.cpp; top scores
    // live in c.cpp which stays live after the apply
    nh::TombstoneApplyRequest areq;
    areq.file_path = "b.cpp";
    areq.start_offset = 1000;
    areq.end_offset = 2000;
    areq.scores = scores;
    areq.top_k = 10;
    auto resp = b.handle_apply(areq);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    CHECK(field_bool(p.root, "certificate_run", flag) && flag);
    CHECK(field_bool(p.root, "certificate_ok", flag) && flag);
    const detail::JsonValue* cobj = p.root.find("certificate");
    CHECK(cobj != nullptr);
    CHECK(field_bool(*cobj, "certified", flag) && flag);
    CHECK(field_u64(*cobj, "unmasked_tombstone_hits", n) && n == 0);

    // certificate via apply with NaN -> certificate_ok false, still HTTP 200
    // (re-apply of the same range is an idempotent no-op; the cert still runs)
    nh::TombstoneApplyRequest nreq;
    nreq.file_path = "b.cpp";
    nreq.start_offset = 1000;
    nreq.end_offset = 2000;
    nreq.scores = scores3;
    nreq.top_k = 10;
    resp = b.handle_apply(nreq);
    CHECK(resp.http_status == 200);
    p = parse_body(resp.body);
    CHECK(field_bool(p.root, "certificate_run", flag) && flag);
    CHECK(field_bool(p.root, "certificate_ok", flag) && !flag);

    // scores without top_k -> 400
    nh::TombstoneApplyRequest treq;
    treq.file_path = "b.cpp";
    treq.start_offset = 1000;
    treq.end_offset = 2000;
    treq.scores = scores;
    resp = b.handle_apply(treq);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"invalid_top_k\"") != std::string::npos);

    // scores longer than the token space -> 400
    treq.top_k = 5;
    treq.scores = too_long;
    resp = b.handle_apply(treq);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"scores_out_of_range\"") !=
          std::string::npos);
}

// ============================================================================
// Suite 11: DSA-RevIdx attention edges + downstream impact
// ============================================================================
void test_revidx_attention() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 512));  // block 0: [0,512)
    CHECK(b.ingest_file("b.cpp", 512));  // block 1: [512,1024)
    CHECK(b.ingest_file("c.cpp", 512));  // block 2: [1024,1536)

    CHECK(b.record_attention(600, 100));    // block1 <- block0
    CHECK(b.record_attention(1200, 600));   // block2 <- block1
    CHECK(!b.record_attention(100, 100));   // self block rejected
    CHECK(!b.record_attention(100, 600));   // acausal rejected
    CHECK(!b.record_attention(99999, 100)); // out of range

    auto st = b.stats();
    CHECK(st.revidx_blocks == 3);
    CHECK(st.revidx_edges == 2);
    CHECK(st.revidx_host_ram_bytes > 0);

    // apply with an attention edge + downstream impact of the tombstoned range
    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 512;
    req.attention = {{1200, 100}};  // block2 <- block0 (new edge)
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "attention_recorded", n) && n == 1);
    CHECK(field_u64(p.root, "attention_rejected", n) && n == 0);
    // tombstoned [0,512) == block 0; downstream within 2 hops: blocks 1, 2
    // contamination 2/3 > 0.20 -> suffix-prefill fallback
    CHECK(field_u64(p.root, "downstream_blocks", n) && n == 2);
    bool flag = false;
    CHECK(field_bool(p.root, "suffix_prefill_fallback", flag) && flag);

    st = b.stats();
    CHECK(st.revidx_edges == 3);

    auto sresp = b.handle_status();
    auto sp = parse_body(sresp.body);
    const detail::JsonValue* rev = sp.root.find("dsa_reverse_index");
    CHECK(rev != nullptr);
    CHECK(field_u64(*rev, "blocks", n) && n == 3);
    CHECK(field_u64(*rev, "edges", n) && n == 3);
    CHECK(field_u64(*rev, "host_ram_bytes", n) && n > 0);

    // attention out of range -> 400, state unchanged
    const auto before = b.stats();
    nh::TombstoneApplyRequest bad;
    bad.file_path = "b.cpp";
    bad.start_offset = 512;
    bad.end_offset = 1024;
    bad.attention = {{99999, 100}};
    resp = b.handle_apply(bad);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"attention_out_of_range\"") !=
          std::string::npos);
    const auto after = b.stats();
    CHECK(after.tombstoned_count == before.tombstoned_count);
    CHECK(after.journal_commits == before.journal_commits);
    CHECK(after.revidx_edges == before.revidx_edges);
}

// ============================================================================
// Suite 11b: B-7 (Opus Window #1 re-audit P2) — reverse-attention coverage
// flags (coverage_ok / truncated) propagated through the HTTP bridge.
// A truncated / out-of-coverage downstream query must never be reported as
// "nothing else affected": the apply response carries
// attention_coverage_ok / attention_truncated and fail-safes into
// suffix_prefill_fallback; the status response exposes the cumulative
// revidx counters.
// ============================================================================
void test_revidx_coverage_flags() {
    EnvScope env;

    // --- 1. hop-budget truncation: chain block0 <- block1 <- block2 <- block3
    //        over a 10-block token space. Tombstoning block 0 explores hops
    //        1..2 (blocks 1, 2) but the budget (kDefaultRevIdxMaxHops = 2)
    //        runs out with block 2's own downstream unexplored -> truncated.
    //        contamination 2/10 = 0.20 is NOT > 0.20, so the fallback below
    //        can only come from the B-7 fail-safe, not the ratio rule.
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        for (int i = 0; i < 10; ++i) {
            CHECK(b.ingest_file("f" + std::to_string(i) + ".cpp", 512));
        }
        CHECK(b.record_attention(600, 100));    // block1 <- block0
        CHECK(b.record_attention(1100, 600));   // block2 <- block1
        CHECK(b.record_attention(1600, 1100));  // block3 <- block2

        nh::TombstoneApplyRequest req;
        req.file_path = "f0.cpp";
        req.start_offset = 0;
        req.end_offset = 512;  // tombstone block 0
        const auto resp = b.handle_apply(req);
        CHECK(resp.http_status == 200);
        CHECK(json_sanity(resp.body));
        const auto p = parse_body(resp.body);
        CHECK(p.ok);
        uint64_t n = 0;
        bool flag = true;
        // downstream blocks 1 and 2 were discovered before the budget ran out
        CHECK(field_u64(p.root, "downstream_blocks", n) && n == 2);
        // B-7: the response must reflect the incomplete coverage ...
        CHECK(field_bool(p.root, "attention_coverage_ok", flag) && !flag);
        CHECK(field_bool(p.root, "attention_truncated", flag) && flag);
        // ... and fail safe: unknown closure => suffix-prefill fallback,
        // even though the contamination ratio alone would not trigger it.
        CHECK(field_bool(p.root, "suffix_prefill_fallback", flag) && flag);

        // status response exposes the cumulative truncation counter
        const auto sresp = b.handle_status();
        const auto sp = parse_body(sresp.body);
        CHECK(sp.ok);
        const detail::JsonValue* rev = sp.root.find("dsa_reverse_index");
        CHECK(rev != nullptr);
        CHECK(field_u64(*rev, "truncated_queries", n) && n >= 1);
        CHECK(field_u64(*rev, "out_of_range_src_blocks", n) && n == 0);
    }

    // --- 2. control: fully-explored closure keeps coverage_ok = true and
    //        does NOT force the fallback (chain block0 <- block1 only;
    //        contamination 1/10 = 0.10 <= 0.20).
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        for (int i = 0; i < 10; ++i) {
            CHECK(b.ingest_file("f" + std::to_string(i) + ".cpp", 512));
        }
        CHECK(b.record_attention(600, 100));  // block1 <- block0

        nh::TombstoneApplyRequest req;
        req.file_path = "f0.cpp";
        req.start_offset = 0;
        req.end_offset = 512;
        const auto resp = b.handle_apply(req);
        CHECK(resp.http_status == 200);
        const auto p = parse_body(resp.body);
        CHECK(p.ok);
        uint64_t n = 0;
        bool flag = false;
        CHECK(field_u64(p.root, "downstream_blocks", n) && n == 1);
        CHECK(field_bool(p.root, "attention_coverage_ok", flag) && flag);
        CHECK(field_bool(p.root, "attention_truncated", flag) && !flag);
        CHECK(field_bool(p.root, "suffix_prefill_fallback", flag) && !flag);

        const auto sresp = b.handle_status();
        const auto sp = parse_body(sresp.body);
        CHECK(sp.ok);
        const detail::JsonValue* rev = sp.root.find("dsa_reverse_index");
        CHECK(rev != nullptr);
        CHECK(field_u64(*rev, "truncated_queries", n) && n == 0);
    }

    // --- 3. no attention edges at all: vacuous coverage stays ok
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        CHECK(b.ingest_file("a.cpp", 512));
        nh::TombstoneApplyRequest req;
        req.file_path = "a.cpp";
        req.start_offset = 0;
        req.end_offset = 512;
        const auto resp = b.handle_apply(req);
        CHECK(resp.http_status == 200);
        const auto p = parse_body(resp.body);
        CHECK(p.ok);
        bool flag = false;
        CHECK(field_bool(p.root, "attention_coverage_ok", flag) && flag);
        CHECK(field_bool(p.root, "attention_truncated", flag) && !flag);
    }

    // --- 4. disabled bridge: deterministic body carries the new fields
    {
        nh::TombstoneHttpBridge b;
        nh::TombstoneHttpConfig cfg;  // enabled = false
        CHECK(b.init(cfg));
        nh::TombstoneApplyRequest req;
        req.file_path = "a.cpp";
        req.start_offset = 0;
        req.end_offset = 1;
        const auto resp = b.handle_apply(req);
        CHECK(resp.http_status == 200);
        CHECK(resp.body.find("\"attention_coverage_ok\":true") !=
              std::string::npos);
        CHECK(resp.body.find("\"attention_truncated\":false") !=
              std::string::npos);
        const auto sresp = b.handle_status();
        CHECK(sresp.body.find("\"truncated_queries\":0") != std::string::npos);
        CHECK(sresp.body.find("\"out_of_range_src_blocks\":0") !=
              std::string::npos);
    }
}

// ============================================================================
// Suite 12: persistence round-trip + corrupt/missing snapshot handling
// ============================================================================
void test_persistence() {
    EnvScope env;
    namespace fs = std::filesystem;
    const std::string dir = make_temp_dir("persist");

    nh::TombstoneHttpBridge b;
    nh::TombstoneHttpConfig cfg = enabled_cfg();
    cfg.snapshot_path = dir;
    CHECK(b.init(cfg));
    CHECK(b.ingest_file("a.cpp", 1000));
    CHECK(b.ingest_file("b.cpp", 500));
    nh::TombstoneApplyRequest req;
    req.file_path = "a.cpp";
    req.start_offset = 0;
    req.end_offset = 1000;
    CHECK(b.handle_apply(req).http_status == 200);
    req.revive = true;
    CHECK(b.handle_apply(req).http_status == 200);
    CHECK(b.record_attention(1200, 100));
    std::vector<float> scores(2500);
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = static_cast<float>(i);
    }
    CHECK(b.run_certificate(scores, 10));
    const auto before = b.stats();

    std::string err;
    CHECK(b.persist(&err));
    CHECK(fs::exists(fs::path(dir) / nh::kTombstoneSnapshotFileName));

    // snapshot file is valid JSON with the snapshot schema tag
    {
        std::ifstream in(fs::path(dir) / nh::kTombstoneSnapshotFileName);
        const std::string text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        CHECK(json_sanity(text));
        auto sp = parse_body(text);
        CHECK(sp.ok);
        std::string s;
        CHECK(field_str(sp.root, "schema", s) &&
              s == nh::kTombstoneHttpSnapshotSchema);
        CHECK(sp.root.find("ops") != nullptr);
        CHECK(sp.root.find("revidx") != nullptr);
        CHECK(sp.root.find("cert") != nullptr);
    }

    // round-trip into a fresh bridge via load_on_init
    nh::TombstoneHttpBridge b2;
    nh::TombstoneHttpConfig cfg2 = enabled_cfg();
    cfg2.snapshot_path = dir;
    cfg2.load_on_init = true;
    CHECK(b2.init(cfg2));
    CHECK(b2.enabled());
    const auto after = b2.stats();
    CHECK(after.bitmap_tokens == before.bitmap_tokens);
    CHECK(after.tombstoned_count == before.tombstoned_count);
    CHECK(after.live_count == before.live_count);
    CHECK(after.journal_commits == before.journal_commits);
    CHECK(after.journal_entries == before.journal_entries);
    CHECK(after.file_spans == before.file_spans);
    CHECK(after.active_file_spans == before.active_file_spans);
    CHECK(after.cert_checks == before.cert_checks);
    CHECK(after.cert_certified == before.cert_certified);
    CHECK(after.cert_mismatch == before.cert_mismatch);
    CHECK(after.revidx_edges == before.revidx_edges);
    CHECK(after.revidx_blocks == before.revidx_blocks);
    for (size_t i = 0; i < before.bitmap_tokens; i += 37) {
        CHECK(b2.is_tombstoned(i) == b.is_tombstoned(i));
    }

    // loaded state is fully functional: further applies work
    nh::TombstoneApplyRequest cont;
    cont.file_path = "b.cpp";
    cont.start_offset = 1000;
    cont.end_offset = 1500;
    auto cresp = b2.handle_apply(cont);
    CHECK(cresp.http_status == 200);
    auto cp = parse_body(cresp.body);
    bool cflag = false;
    CHECK(field_bool(cp.root, "applied", cflag) && cflag);

    // explicit load_snapshot on a fresh enabled bridge; updates snapshot_path
    nh::TombstoneHttpBridge b3;
    CHECK(b3.init(enabled_cfg()));
    CHECK(b3.load_snapshot(dir, &err));
    CHECK(b3.config().snapshot_path == dir);
    CHECK(b3.stats().journal_commits == before.journal_commits);
    CHECK(b3.stats().tombstoned_count == before.tombstoned_count);

    // missing snapshot -> clean failure, state untouched
    const std::string empty_dir = make_temp_dir("persist_empty");
    nh::TombstoneHttpBridge b5;
    CHECK(b5.init(enabled_cfg()));
    CHECK(b5.ingest_file("x.cpp", 100));
    const auto b5_before = b5.stats();
    CHECK(!b5.load_snapshot(empty_dir, &err));
    CHECK(!err.empty());
    CHECK(b5.stats().journal_commits == b5_before.journal_commits);
    CHECK(b5.stats().file_spans == b5_before.file_spans);

    // corrupt snapshot -> clean failure, state untouched, no crash
    const std::string corrupt_dir = make_temp_dir("persist_corrupt");
    {
        std::ofstream out(fs::path(corrupt_dir) / nh::kTombstoneSnapshotFileName);
        out << "this is not json {{{";
    }
    CHECK(!b5.load_snapshot(corrupt_dir, &err));
    CHECK(b5.stats().file_spans == b5_before.file_spans);

    // truncated snapshot -> clean failure
    const std::string trunc_dir = make_temp_dir("persist_trunc");
    {
        std::ifstream in(fs::path(dir) / nh::kTombstoneSnapshotFileName);
        const std::string text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        std::ofstream out(fs::path(trunc_dir) / nh::kTombstoneSnapshotFileName);
        out << text.substr(0, text.size() / 2);
    }
    CHECK(!b5.load_snapshot(trunc_dir, &err));
    CHECK(b5.stats().file_spans == b5_before.file_spans);

    // bad schema tag -> clean failure
    const std::string badschema_dir = make_temp_dir("persist_badschema");
    {
        std::ifstream in(fs::path(dir) / nh::kTombstoneSnapshotFileName);
        std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
        const std::string tag = nh::kTombstoneHttpSnapshotSchema;
        const size_t pos = text.find(tag);
        CHECK(pos != std::string::npos);
        text.replace(pos, tag.size(), "nemochonk.tombstone-http/snapshot/v999");
        std::ofstream out(fs::path(badschema_dir) /
                          nh::kTombstoneSnapshotFileName);
        out << text;
    }
    CHECK(!b5.load_snapshot(badschema_dir, &err));

    // init with load_on_init on a corrupt snapshot -> init fails, disabled
    nh::TombstoneHttpBridge b6;
    nh::TombstoneHttpConfig cfg6 = enabled_cfg();
    cfg6.snapshot_path = corrupt_dir;
    cfg6.load_on_init = true;
    CHECK(!b6.init(cfg6));
    CHECK(!b6.enabled());

    // init with load_on_init on a missing snapshot -> fresh start, OK
    nh::TombstoneHttpBridge b7;
    nh::TombstoneHttpConfig cfg7 = enabled_cfg();
    cfg7.snapshot_path = empty_dir;
    cfg7.load_on_init = true;
    CHECK(b7.init(cfg7));
    CHECK(b7.enabled());
    CHECK(b7.stats().file_spans == 0);

    // persist with no snapshot_path -> false
    nh::TombstoneHttpBridge b8;
    CHECK(b8.init(enabled_cfg()));
    CHECK(!b8.persist(&err));

    // env-path round trip: resolve -> init -> apply -> close (persists)
    // -> re-init loads the state back
    const std::string env_dir = make_temp_dir("persist_env");
    hf::env::set(nh::kTombstoneJournalEnvVar, env_dir.c_str());
    nh::TombstoneHttpConfig ecfg = nh::resolve_tombstone_http_config_from_env();
    CHECK(ecfg.enabled && ecfg.snapshot_path == env_dir);
    CHECK(ecfg.load_on_init && ecfg.persist_on_close);
    {
        nh::TombstoneHttpBridge eb;
        CHECK(eb.init(ecfg));
        CHECK(eb.ingest_file("e.cpp", 300));
        nh::TombstoneApplyRequest ereq;
        ereq.file_path = "e.cpp";
        ereq.start_offset = 0;
        ereq.end_offset = 300;
        CHECK(eb.handle_apply(ereq).http_status == 200);
        eb.close();  // persist_on_close writes the snapshot
        CHECK(!eb.enabled());
    }
    CHECK(fs::exists(fs::path(env_dir) / nh::kTombstoneSnapshotFileName));
    {
        nh::TombstoneHttpBridge eb2;
        CHECK(eb2.init(nh::resolve_tombstone_http_config_from_env()));
        const auto es = eb2.stats();
        CHECK(es.file_spans == 1);
        CHECK(es.tombstoned_count == 300);
        CHECK(es.journal_commits == 1);
        CHECK(eb2.is_tombstoned(0) && eb2.is_tombstoned(299));
    }
    hf::env::unset(nh::kTombstoneJournalEnvVar);
}

// ============================================================================
// Suite 13: route_dispatch on an enabled bridge (JSON end-to-end)
// ============================================================================
void test_route_dispatch_enabled() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("a.cpp", 500));   // [1000,1500)
    CHECK(b.ingest_file(std::string("weird\"file\n.cpp"), 100));  // [1500,1600)

    // GET status
    auto r = b.route_dispatch("GET", nh::kTombstoneStatusPath, "");
    CHECK(r.has_value() && r->http_status == 200);
    CHECK(json_sanity(r->body));
    auto p = parse_body(r->body);
    CHECK(p.ok);
    bool flag = false;
    CHECK(field_bool(p.root, "enabled", flag) && flag);

    // POST apply with escaped reason string
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0,"
                         "\"end_offset\":1000,\"reason\":\"test \\\"quoted\\\" "
                         "\\\\ backslash \\n newline\"}");
    CHECK(r.has_value() && r->http_status == 200);
    CHECK(json_sanity(r->body));
    p = parse_body(r->body);
    CHECK(p.ok);
    CHECK(field_bool(p.root, "applied", flag) && flag);
    std::string s;
    CHECK(field_str(p.root, "reason", s) &&
          s == std::string("test \"quoted\" \\ backslash \n newline"));

    // file_id alias
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_id\":\"a.cpp\",\"start_offset\":1000,"
                         "\"end_offset\":1500}");
    CHECK(r.has_value() && r->http_status == 200);
    p = parse_body(r->body);
    CHECK(field_bool(p.root, "applied", flag) && flag);

    // file name containing quote + newline, via JSON escapes, dry_run
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"weird\\\"file\\n.cpp\","
                         "\"start_offset\":1500,\"end_offset\":1600,"
                         "\"dry_run\":true}");
    CHECK(r.has_value() && r->http_status == 200);
    p = parse_body(r->body);
    CHECK(field_bool(p.root, "dry_run", flag) && flag);
    CHECK(field_bool(p.root, "applied", flag) && !flag);

    // revive via route
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0,"
                         "\"end_offset\":1000,\"revive\":true}");
    CHECK(r.has_value() && r->http_status == 200);
    p = parse_body(r->body);
    CHECK(field_bool(p.root, "revived", flag) && flag);

    // wrong methods -> 405 with allowed
    r = b.route_dispatch("PUT", nh::kTombstoneStatusPath, "");
    CHECK(r.has_value() && r->http_status == 405);
    CHECK(r->body.find("\"allowed\":\"GET\"") != std::string::npos);
    r = b.route_dispatch("GET", nh::kTombstoneApplyPath, "");
    CHECK(r.has_value() && r->http_status == 405);
    CHECK(r->body.find("\"allowed\":\"POST\"") != std::string::npos);

    // unknown routes -> nullopt
    CHECK(!b.route_dispatch("GET", "/api/other", "").has_value());
    CHECK(!b.route_dispatch("POST", "/api/tombstone/apply/", "{}").has_value());

    // oversized body -> 400 body_too_large
    const std::string huge(nh::kMaxJsonBodyBytes + 1, ' ');
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, huge);
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"body_too_large\"") != std::string::npos);
}

// ============================================================================
// Suite 14: memory budget (disabled == 0, enabled within bounds)
// ============================================================================
void test_memory_budget() {
    EnvScope env;

    nh::TombstoneHttpBridge d;
    CHECK(d.init(nh::resolve_tombstone_http_config_from_env()));
    const auto ds = d.stats();
    CHECK(!ds.enabled && ds.bitmap_bytes == 0 && ds.total_host_bytes == 0);

    // 1 Mi tokens -> exact 128 KiB bitmap
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("m.cpp", 1ull << 20));
    auto st = b.stats();
    CHECK(st.bitmap_bytes == 131072ull);
    CHECK(st.bitmap_tokens == (1ull << 20));
    CHECK(st.total_host_bytes < (4ull << 20));

    // 8 Mi tokens (8 x 1 Mi spans) -> exact 1.00 MiB bitmap (W4C-3 budget)
    nh::TombstoneHttpBridge b8;
    CHECK(b8.init(enabled_cfg()));
    for (int i = 0; i < 8; ++i) {
        CHECK(b8.ingest_file("m8.cpp", 1ull << 20));
    }
    const auto st8 = b8.stats();
    CHECK(st8.bitmap_bytes == 1048576ull);
    CHECK(st8.bitmap_tokens == (8ull << 20));
    CHECK(st8.total_host_bytes < (8ull << 20));

    auto resp = b8.handle_status();
    auto p = parse_body(resp.body);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "bitmap_bytes", n) && n == 1048576ull);

    // large aligned apply (one full 1 Mi span)
    nh::TombstoneApplyRequest req;
    req.file_path = "m8.cpp";
    req.start_offset = 0;
    req.end_offset = 1ull << 20;
    auto aresp = b8.handle_apply(req);
    CHECK(aresp.http_status == 200);
    auto ap = parse_body(aresp.body);
    CHECK(field_u64(ap.root, "tombstoned_bits", n) && n == (1ull << 20));
    CHECK(b8.stats().tombstoned_count == (1ull << 20));
}

// ============================================================================
// Suite 15: thread-safety smoke (mutex-serialized enabled path)
// ============================================================================
void test_thread_smoke() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    constexpr int kSpans = 200;
    constexpr size_t kSpanTokens = 64;
    for (int i = 0; i < kSpans; ++i) {
        CHECK(b.ingest_file("t.cpp", kSpanTokens));
    }

    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&b, t]() {
            for (int i = t * 50; i < (t + 1) * 50; ++i) {
                nh::TombstoneApplyRequest req;
                req.file_path = "t.cpp";
                req.start_offset = static_cast<uint64_t>(i) * kSpanTokens;
                req.end_offset = req.start_offset + kSpanTokens;
                const auto resp = b.handle_apply(req);
                if (resp.http_status != 200) {
                    std::fprintf(stderr, "thread apply failed: %d\n",
                                 resp.http_status);
                }
            }
        });
    }
    threads.emplace_back([&b, &stop]() {
        while (!stop.load(std::memory_order_relaxed)) {
            const auto resp = b.handle_status();
            if (resp.http_status != 200) {
                std::fprintf(stderr, "status failed: %d\n", resp.http_status);
            }
        }
    });
    for (int t = 0; t < 4; ++t) {
        threads[static_cast<size_t>(t)].join();
    }
    stop.store(true, std::memory_order_relaxed);
    threads[4].join();

    const auto st = b.stats();
    CHECK(st.journal_commits == static_cast<uint64_t>(kSpans));
    CHECK(st.tombstoned_count == kSpans * kSpanTokens);
    CHECK(st.live_count == 0);
    for (int i = 0; i < kSpans; i += 17) {
        CHECK(b.is_tombstoned(static_cast<size_t>(i) * kSpanTokens));
    }
}

// ============================================================================
// Suite 16: Audit Window #2 P1 + P2-4 — append_tokens limits, shared limit
// constant, and rejection atomicity (no wrap-shrink, no erased tombstones).
// ============================================================================
void test_audit2_append_limits() {
    EnvScope env;

    // P2-4: one shared limit constant used by ingest, apply spans, appends.
    CHECK(nh::kMaxSpanTokens == nh::kMaxIngestTokens);
    CHECK(nh::kMaxSpanTokens == nh::kMaxApplySpanTokens);
    CHECK(nh::kMaxSpanTokens == nh::kMaxAppendTokens);
    {
        nh::TombstoneHttpBridge bl;
        CHECK(bl.init(enabled_cfg()));
        CHECK(bl.ingest_file("lim.cpp",
                             static_cast<size_t>(nh::kMaxSpanTokens)));
        CHECK(!bl.ingest_file("lim.cpp",
                              static_cast<size_t>(nh::kMaxSpanTokens) + 1));
    }

    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)
    CHECK(b.ingest_file("b.cpp", 1000));  // [1000,2000)

    // Tombstone a.cpp first so rejections must prove they preserve dead bits.
    nh::TombstoneApplyRequest t0;
    t0.file_path = "a.cpp";
    t0.start_offset = 0;
    t0.end_offset = 1000;
    CHECK(b.handle_apply(t0).http_status == 200);
    const auto before = b.stats();
    CHECK(before.tombstoned_count == 1000);

    nh::TombstoneApplyRequest req;
    req.file_path = "b.cpp";
    req.start_offset = 1000;
    req.end_offset = 2000;

    // C++ API: huge values rejected with 400 oversize_append, state untouched.
    req.append_tokens = std::numeric_limits<size_t>::max();  // 2^64-1
    auto resp = b.handle_apply(req);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"oversize_append\"") != std::string::npos);
    req.append_tokens = static_cast<size_t>(1ull << 63);      // 2^63
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"oversize_append\"") != std::string::npos);
    req.append_tokens = static_cast<size_t>(nh::kMaxAppendTokens) + 1;
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 400);
    CHECK(resp.body.find("\"error\":\"oversize_append\"") != std::string::npos);

    auto after = b.stats();
    CHECK(after.bitmap_tokens == before.bitmap_tokens);  // no wrap-shrink
    CHECK(after.tombstoned_count == before.tombstoned_count);
    CHECK(after.journal_commits == before.journal_commits);
    CHECK(after.file_spans == before.file_spans);
    CHECK(b.is_tombstoned(0) && b.is_tombstoned(999));   // tombstones intact

    // JSON route: same rejections surface as 400 invalid_field.
    auto r = b.route_dispatch(
        "POST", nh::kTombstoneApplyPath,
        "{\"file_path\":\"b.cpp\",\"start_offset\":1000,\"end_offset\":2000,"
        "\"append_tokens\":18446744073709551615}");  // 2^64-1
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch(
        "POST", nh::kTombstoneApplyPath,
        "{\"file_path\":\"b.cpp\",\"start_offset\":1000,\"end_offset\":2000,"
        "\"append_tokens\":9223372036854775808}");  // 2^63
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    r = b.route_dispatch(
        "POST", nh::kTombstoneApplyPath,
        "{\"file_path\":\"b.cpp\",\"start_offset\":1000,\"end_offset\":2000,"
        "\"append_tokens\":1048577}");  // kMaxAppendTokens + 1
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    after = b.stats();
    CHECK(after.bitmap_tokens == before.bitmap_tokens);
    CHECK(after.journal_commits == before.journal_commits);
    CHECK(after.tombstoned_count == before.tombstoned_count);

    // Boundary: exactly kMaxAppendTokens is accepted and appends that many.
    req.append_tokens = static_cast<size_t>(nh::kMaxAppendTokens);
    resp = b.handle_apply(req);
    CHECK(resp.http_status == 200);
    auto p = parse_body(resp.body);
    CHECK(p.ok);
    uint64_t n = 0;
    CHECK(field_u64(p.root, "appended_tokens", n) &&
          n == nh::kMaxAppendTokens);
    CHECK(field_u64(p.root, "tombstoned_bits", n) && n == 1000);
    after = b.stats();
    CHECK(after.bitmap_tokens == 2000 + nh::kMaxAppendTokens);
    CHECK(after.tombstoned_count == 2000);
    CHECK(b.is_tombstoned(0) && b.is_tombstoned(1999));
    CHECK(!b.is_tombstoned(2000));  // appended hunk is live
}

// ============================================================================
// Suite 17: Audit Window #2 P2-1 — disabled bridge is a strict no-op
// ============================================================================
void test_audit2_disabled_strict_noop() {
    EnvScope env;
    nh::TombstoneHttpBridge b;  // never initialized -> disabled

    // Invalid JSON while disabled -> deterministic 200 enabled:false.
    auto r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "{not json {{");
    CHECK(r.has_value() && r->http_status == 200);
    CHECK(r->body.find("\"enabled\":false") != std::string::npos);
    CHECK(r->body.find("\"applied\":false") != std::string::npos);
    // Non-object JSON while disabled.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "[1,2,3]");
    CHECK(r.has_value() && r->http_status == 200);
    CHECK(r->body.find("\"enabled\":false") != std::string::npos);
    // Oversized body while disabled -> still the deterministic 200.
    const std::string huge(nh::kMaxJsonBodyBytes + 1, 'x');
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, huge);
    CHECK(r.has_value() && r->http_status == 200);
    CHECK(r->body.find("\"enabled\":false") != std::string::npos);
    // Wrong method on a known route is still 405 (route contract unchanged).
    r = b.route_dispatch("GET", nh::kTombstoneApplyPath, "{bad");
    CHECK(r.has_value() && r->http_status == 405);
    // The disabled response is byte-identical regardless of the body.
    const auto r1 = b.route_dispatch("POST", nh::kTombstoneApplyPath, "");
    const auto r2 = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                                     "{\"a\":1}");
    CHECK(r1.has_value() && r2.has_value() && r1->body == r2->body);
}

// ============================================================================
// Suite 18: Audit Window #2 P2-2 — dry_run is honest and mutation-free
// ============================================================================
void test_audit2_dry_run_honest() {
    EnvScope env;
    auto make_bridge = []() {
        auto b = std::make_unique<nh::TombstoneHttpBridge>();
        CHECK(b->init(enabled_cfg()));
        for (int i = 0; i < 10; ++i) {
            CHECK(b->ingest_file("f" + std::to_string(i) + ".cpp", 512));
        }
        CHECK(b->record_attention(600, 100));  // block1 <- block0
        return b;
    };
    auto A = make_bridge();
    auto B = make_bridge();

    // Non-zero certificate counters on A so the dry run must prove it does
    // not move them.
    std::vector<float> scores(10 * 512);
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = static_cast<float>(i);
    }
    CHECK(A->run_certificate(scores, 5));

    nh::TombstoneApplyRequest req;
    req.file_path = "f0.cpp";
    req.start_offset = 0;
    req.end_offset = 512;

    // Reference: the same apply executed for real on B.
    const auto real_resp = B->handle_apply(req);
    CHECK(real_resp.http_status == 200);
    const auto real_p = parse_body(real_resp.body);
    CHECK(real_p.ok);

    // Dry run on A with the same range plus a certificate input.
    req.dry_run = true;
    req.scores = scores;
    req.top_k = 5;
    const auto before = A->stats();
    CHECK(before.cert_checks == 1);
    const auto dry_resp = A->handle_apply(req);
    CHECK(dry_resp.http_status == 200);
    const auto dry_p = parse_body(dry_resp.body);
    CHECK(dry_p.ok);
    const auto after = A->stats();

    bool f = false;
    uint64_t n = 0;
    uint64_t m = 0;
    CHECK(field_bool(dry_p.root, "dry_run", f) && f);
    CHECK(field_bool(dry_p.root, "applied", f) && !f);
    CHECK(field_u64(dry_p.root, "tombstoned_bits", n) && n == 512);
    CHECK(field_u64(dry_p.root, "commits", n) && n == 0);
    // The downstream impact is COMPUTED (not reported as zero) and matches
    // the real apply's impact field-for-field.
    CHECK(field_u64(dry_p.root, "downstream_blocks", n) &&
          field_u64(real_p.root, "downstream_blocks", m) && n == m && n == 1);
    {
        bool df = false;
        bool rf = false;
        CHECK(field_bool(dry_p.root, "attention_coverage_ok", df) &&
              field_bool(real_p.root, "attention_coverage_ok", rf) &&
              df == rf);
        CHECK(field_bool(dry_p.root, "attention_truncated", df) &&
              field_bool(real_p.root, "attention_truncated", rf) && df == rf);
        CHECK(field_bool(dry_p.root, "suffix_prefill_fallback", df) &&
              field_bool(real_p.root, "suffix_prefill_fallback", rf) &&
              df == rf);
    }
    // The certificate result is reported ...
    CHECK(field_bool(dry_p.root, "certificate_run", f) && f);
    // ... but NOTHING mutated: every counter and capacity is identical.
    CHECK(after.cert_checks == before.cert_checks);
    CHECK(after.cert_certified == before.cert_certified);
    CHECK(after.cert_mismatch == before.cert_mismatch);
    CHECK(after.last_cert_certified == before.last_cert_certified);
    CHECK(after.tombstoned_count == before.tombstoned_count);
    CHECK(after.live_count == before.live_count);
    CHECK(after.journal_commits == before.journal_commits);
    CHECK(after.journal_entries == before.journal_entries);
    CHECK(after.bitmap_tokens == before.bitmap_tokens);
    CHECK(after.bitmap_bytes == before.bitmap_bytes);
    CHECK(after.file_spans == before.file_spans);
    CHECK(after.active_file_spans == before.active_file_spans);
    CHECK(after.revidx_blocks == before.revidx_blocks);
    CHECK(after.revidx_edges == before.revidx_edges);
    CHECK(after.revidx_host_ram_bytes == before.revidx_host_ram_bytes);
    CHECK(after.revidx_truncated_queries == before.revidx_truncated_queries);
    CHECK(after.revidx_out_of_range_src_blocks ==
          before.revidx_out_of_range_src_blocks);
    CHECK(after.total_host_bytes == before.total_host_bytes);
    CHECK(!A->is_tombstoned(0));
}

// ============================================================================
// Suite 19: Audit Window #2 P2-3 — request_id idempotency (revive retry)
// ============================================================================
void test_audit2_request_id_idempotency() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)

    nh::TombstoneApplyRequest t;
    t.file_path = "a.cpp";
    t.start_offset = 0;
    t.end_offset = 1000;
    CHECK(b.handle_apply(t).http_status == 200);  // tombstone [0,1000)

    // Revive with a request_id — first execution.
    nh::TombstoneApplyRequest r1;
    r1.file_path = "a.cpp";
    r1.start_offset = 0;
    r1.end_offset = 1000;
    r1.revive = true;
    r1.request_id = "revive-1";
    const auto resp1 = b.handle_apply(r1);
    CHECK(resp1.http_status == 200);
    auto p1 = parse_body(resp1.body);
    CHECK(p1.ok);
    bool f = false;
    uint64_t n = 0;
    CHECK(field_bool(p1.root, "revived", f) && f);
    CHECK(field_bool(p1.root, "idempotent_replay", f) && !f);
    CHECK(field_u64(p1.root, "journal_seq", n) && n == 2);
    const auto st1 = b.stats();
    CHECK(st1.bitmap_tokens == 2000);

    // Retried POST with the same request_id -> idempotent replay, no copy.
    const auto resp2 = b.handle_apply(r1);
    CHECK(resp2.http_status == 200);
    auto p2 = parse_body(resp2.body);
    CHECK(p2.ok);
    CHECK(field_bool(p2.root, "revived", f) && f);
    CHECK(field_bool(p2.root, "idempotent_replay", f) && f);
    CHECK(field_u64(p2.root, "journal_seq", n) && n == 2);
    const auto st2 = b.stats();
    CHECK(st2.bitmap_tokens == st1.bitmap_tokens);  // no second live copy
    CHECK(st2.live_count == st1.live_count);
    CHECK(st2.journal_commits == st1.journal_commits);
    CHECK(st2.file_spans == st1.file_spans);

    // Same retry via the JSON route behaves identically.
    const auto resp3 = b.route_dispatch(
        "POST", nh::kTombstoneApplyPath,
        "{\"file_path\":\"a.cpp\",\"start_offset\":0,\"end_offset\":1000,"
        "\"revive\":true,\"request_id\":\"revive-1\"}");
    CHECK(resp3.has_value() && resp3->http_status == 200);
    CHECK(resp3->body.find("\"idempotent_replay\":true") != std::string::npos);
    CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

    // A DIFFERENT request_id executes normally (appends another copy).
    nh::TombstoneApplyRequest r2 = r1;
    r2.request_id = "revive-2";
    const auto resp4 = b.handle_apply(r2);
    CHECK(resp4.http_status == 200);
    auto p4 = parse_body(resp4.body);
    CHECK(p4.ok);
    CHECK(field_bool(p4.root, "idempotent_replay", f) && !f);
    CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens + 1000);

    // Without any request_id the historical behavior is unchanged.
    nh::TombstoneApplyRequest r3 = r1;
    r3.request_id.clear();
    CHECK(b.handle_apply(r3).http_status == 200);
    CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens + 2000);

    // Idempotency keys survive persist + reload (op log carries "rid").
    const std::string dir = make_temp_dir("idem_persist");
    nh::TombstoneHttpBridge c;
    nh::TombstoneHttpConfig cfg = enabled_cfg();
    cfg.snapshot_path = dir;
    CHECK(c.init(cfg));
    CHECK(c.ingest_file("a.cpp", 1000));
    CHECK(c.handle_apply(t).http_status == 200);
    nh::TombstoneApplyRequest cr;
    cr.file_path = "a.cpp";
    cr.start_offset = 0;
    cr.end_offset = 1000;
    cr.revive = true;
    cr.request_id = "revive-persist";
    CHECK(c.handle_apply(cr).http_status == 200);
    const auto cst = c.stats();
    std::string err;
    CHECK(c.persist(&err));

    nh::TombstoneHttpBridge d;
    nh::TombstoneHttpConfig dcfg = enabled_cfg();
    dcfg.snapshot_path = dir;
    dcfg.load_on_init = true;
    CHECK(d.init(dcfg));
    CHECK(d.enabled());
    const auto dresp = d.handle_apply(cr);  // same request_id after reload
    CHECK(dresp.http_status == 200);
    CHECK(dresp.body.find("\"idempotent_replay\":true") != std::string::npos);
    CHECK(d.stats().bitmap_tokens == cst.bitmap_tokens);
}

// ============================================================================
// Suite 20: Audit Window #2 P2-5 — snapshot handling hardening
// ============================================================================
void test_audit2_snapshot_hardening() {
    EnvScope env;
    namespace fs = std::filesystem;

    // (a) ENOTDIR: a snapshot_path through a regular file must be surfaced as
    // an error, never treated as "no snapshot" (which close() would then
    // overwrite with an empty snapshot).
    {
        const std::string root = make_temp_dir("snap_notdir");
        const std::string file_path = root + "/regular_file";
        { std::ofstream out(file_path); out << "x"; }
        const std::string bad_dir = file_path + "/sub";

        nh::TombstoneHttpBridge b;
        nh::TombstoneHttpConfig cfg = enabled_cfg();
        cfg.snapshot_path = bad_dir;
        cfg.load_on_init = true;
        CHECK(!b.init(cfg));  // old behavior: treated as missing -> fresh start
        CHECK(!b.enabled());

        nh::TombstoneHttpBridge b2;
        CHECK(b2.init(enabled_cfg()));
        CHECK(b2.ingest_file("x.cpp", 100));
        const auto before = b2.stats();
        std::string err;
        CHECK(!b2.load_snapshot(bad_dir, &err));
        CHECK(!err.empty());
        CHECK(b2.stats().file_spans == before.file_spans);
        CHECK(b2.stats().journal_commits == before.journal_commits);
    }

    // (b) EACCES on the snapshot directory (skipped when running as root,
    // where permission bits are not enforced): surfaced, not "fresh start",
    // and the good snapshot survives.
#if !defined(_WIN32)
    if (::geteuid() != 0) {
        const std::string root = make_temp_dir("snap_eacces");
        nh::TombstoneHttpBridge good;
        nh::TombstoneHttpConfig gcfg = enabled_cfg();
        gcfg.snapshot_path = root;
        gcfg.load_on_init = true;  // empty dir -> fresh start, then persist
        CHECK(good.init(gcfg));
        CHECK(good.ingest_file("g.cpp", 100));
        std::string err;
        CHECK(good.persist(&err));
        CHECK(fs::exists(fs::path(root) / nh::kTombstoneSnapshotFileName));
        CHECK(::chmod(root.c_str(), 0000) == 0);
        nh::TombstoneHttpBridge b;
        nh::TombstoneHttpConfig cfg = enabled_cfg();
        cfg.snapshot_path = root;
        cfg.load_on_init = true;
        CHECK(!b.init(cfg));
        CHECK(!b.enabled());
        CHECK(::chmod(root.c_str(), 0700) == 0);
        nh::TombstoneHttpBridge b2;
        CHECK(b2.init(gcfg));
        CHECK(b2.enabled());
        CHECK(b2.stats().file_spans == 1);
    }
#endif

    // (c) Huge revidx edge block ids are rejected BEFORE allocation.
    {
        const std::string dir = make_temp_dir("snap_bigedge");
        const fs::path snap = fs::path(dir) / nh::kTombstoneSnapshotFileName;
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        CHECK(b.ingest_file("x.cpp", 100));
        const auto before = b.stats();
        std::string err;

        // No tokens at all + an edge -> out of range.
        {
            std::ofstream out(snap);
            out << "{\"schema\":\"" << nh::kTombstoneHttpSnapshotSchema
                << "\",\"ops\":[],\"revidx\":{\"edges\":[[0,4000000000]]}}";
        }
        CHECK(!b.load_snapshot(dir, &err));
        CHECK(!err.empty());
        CHECK(b.stats().file_spans == before.file_spans);

        // uint32-max edge id with a small token space -> rejected, no ~16 GiB
        // allocation.
        {
            std::ofstream out(snap);
            out << "{\"schema\":\"" << nh::kTombstoneHttpSnapshotSchema
                << "\",\"ops\":[{\"op\":\"ingest\",\"file\":\"x.cpp\","
                << "\"tokens\":100}],\"revidx\":{\"edges\":[[0,4294967295]]}}";
        }
        CHECK(!b.load_snapshot(dir, &err));
        CHECK(b.stats().file_spans == before.file_spans);

        // Huge src id as well.
        {
            std::ofstream out(snap);
            out << "{\"schema\":\"" << nh::kTombstoneHttpSnapshotSchema
                << "\",\"ops\":[{\"op\":\"ingest\",\"file\":\"x.cpp\","
                << "\"tokens\":100}],\"revidx\":{\"edges\":[[4000000000,0]]}}";
        }
        CHECK(!b.load_snapshot(dir, &err));

        // Positive control: in-range edge with a matching ingest op loads.
        {
            std::ofstream out(snap);
            out << "{\"schema\":\"" << nh::kTombstoneHttpSnapshotSchema
                << "\",\"ops\":[{\"op\":\"ingest\",\"file\":\"y.cpp\","
                << "\"tokens\":1024}],\"revidx\":{\"edges\":[[0,1]]}}";
        }
        CHECK(b.load_snapshot(dir, &err));
        CHECK(b.stats().file_spans == 1);
        CHECK(b.stats().revidx_edges == 1);
    }

    // (d) Oversize snapshot file rejected on load without being read.
    {
        const std::string dir = make_temp_dir("snap_oversize");
        const fs::path p = fs::path(dir) / nh::kTombstoneSnapshotFileName;
        { std::ofstream out(p); out << "{}"; }
        fs::resize_file(p, nh::kMaxSnapshotBytes + 1);  // sparse, fast
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        std::string err;
        CHECK(!b.load_snapshot(dir, &err));
        CHECK(!err.empty());
    }

    // (e) Save-side limit: a state whose op log would exceed
    // kMaxSnapshotBytes is refused BEFORE writing, and a pre-existing good
    // snapshot stays byte-identical.
    {
        const std::string dir = make_temp_dir("snap_savelimit");
        nh::TombstoneHttpBridge b;
        nh::TombstoneHttpConfig cfg = enabled_cfg();
        cfg.snapshot_path = dir;
        CHECK(b.init(cfg));
        CHECK(b.ingest_file("seed.cpp", 10));
        std::string err;
        CHECK(b.persist(&err));
        const fs::path snap = fs::path(dir) / nh::kTombstoneSnapshotFileName;
        std::string good_content;
        {
            std::ifstream in(snap);
            good_content.assign(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
        }
        CHECK(!good_content.empty());

        // Grow the op log past the cap with one long shared file name.
        const std::string long_name(1ull << 20, 'n');  // 1 MiB
        const size_t ops_needed =
            static_cast<size_t>(nh::kMaxSnapshotBytes / (1ull << 20)) + 8;
        for (size_t i = 0; i < ops_needed; ++i) {
            CHECK(b.ingest_file(long_name, 1));
        }
        CHECK(!b.persist(&err));
        CHECK(!err.empty());
        std::string now_content;
        {
            std::ifstream in(snap);
            now_content.assign(std::istreambuf_iterator<char>(in),
                               std::istreambuf_iterator<char>());
        }
        CHECK(now_content == good_content);  // good snapshot not clobbered
        CHECK(!fs::exists(fs::path(dir) /
                          (std::string(nh::kTombstoneSnapshotFileName) +
                           ".tmp")));
    }
}

// ============================================================================
// Suite 21: Audit Window #2 P2-6 — JSON input hardening
// ============================================================================
void test_audit2_json_input() {
    EnvScope env;
    nh::TombstoneHttpBridge b;
    CHECK(b.init(enabled_cfg()));
    CHECK(b.ingest_file("a.cpp", 1000));  // one span [0,1000)

    // The body cap is the documented 256 KiB.
    CHECK(nh::kMaxJsonBodyBytes <= (256ull << 10));

    // Missing start_offset -> 400 invalid_field (never silently 0).
    auto r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                              "{\"file_path\":\"a.cpp\",\"end_offset\":1000}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    // Missing end_offset.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    // Neither offset.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\"}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"invalid_field\"") != std::string::npos);
    // State untouched by all of the above.
    CHECK(b.stats().tombstoned_count == 0);
    CHECK(b.stats().journal_commits == 0);
    // Precedence: no file identifier at all still reports missing_file.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, "{}");
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"missing_file\"") != std::string::npos);
    // dead_spans without offsets remains valid.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"dead_spans\":[[0,1000]]}");
    CHECK(r.has_value() && r->http_status == 200);
    // Explicit offsets (including an explicit zero start) are accepted.
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath,
                         "{\"file_path\":\"a.cpp\",\"start_offset\":0,"
                         "\"end_offset\":1000}");
    CHECK(r.has_value() && r->http_status == 200);
    // Oversize body -> 400 body_too_large.
    const std::string huge(nh::kMaxJsonBodyBytes + 1, ' ');
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, huge);
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"body_too_large\"") != std::string::npos);
    // Exactly at the cap is accepted (blank body -> {} -> missing_file).
    const std::string at_cap(nh::kMaxJsonBodyBytes, ' ');
    r = b.route_dispatch("POST", nh::kTombstoneApplyPath, at_cap);
    CHECK(r.has_value() && r->http_status == 400);
    CHECK(r->body.find("\"error\":\"missing_file\"") != std::string::npos);
}

// ============================================================================
// Suite 21: Audit2b A5b/c/d — idempotency hardening
//  A5b: same request_id with DIFFERENT request fields -> 409
//       idempotency_conflict (was: silent old-success replay that did
//       nothing), enforced across persist + reload via the persisted "rfp".
//  A5c: at the kMaxIdempotencyKeys cap the oldest key is evicted (FIFO) so
//       new keys stay idempotent (was: new keys silently dropped at the cap
//       -> a retried revive appended a second live copy).
//  A5d: request_id longer than kMaxRequestIdBytes (128) -> 400 invalid_field
//       (was: accepted and persisted into the snapshot op log).
// ============================================================================
void test_audit2b_idempotency_hardening() {
    EnvScope env;

    // ---- A5b: fingerprint mismatch -> 409, no mutation --------------------
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        CHECK(b.ingest_file("a.cpp", 1000));  // [0,1000)

        nh::TombstoneApplyRequest t;
        t.file_path = "a.cpp";
        t.start_offset = 0;
        t.end_offset = 1000;
        CHECK(b.handle_apply(t).http_status == 200);  // tombstone [0,1000)

        nh::TombstoneApplyRequest r1;
        r1.file_path = "a.cpp";
        r1.start_offset = 0;
        r1.end_offset = 1000;
        r1.revive = true;
        r1.request_id = "fp-1";
        const auto resp1 = b.handle_apply(r1);
        CHECK(resp1.http_status == 200);
        const auto st1 = b.stats();

        // Same key + same fields -> replay (unchanged behavior).
        const auto resp2 = b.handle_apply(r1);
        CHECK(resp2.http_status == 200);
        CHECK(resp2.body.find("\"idempotent_replay\":true") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

        // Same key + DIFFERENT range -> 409 idempotency_conflict, no mutation.
        nh::TombstoneApplyRequest r_diff = r1;
        r_diff.end_offset = 500;
        const auto resp3 = b.handle_apply(r_diff);
        CHECK(resp3.http_status == 409);
        CHECK(resp3.body.find("\"error\":\"idempotency_conflict\"") !=
              std::string::npos);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);
        CHECK(b.stats().journal_commits == st1.journal_commits);

        // Same key + different revive flag -> 409.
        nh::TombstoneApplyRequest r_flag = r1;
        r_flag.revive = false;
        const auto resp4 = b.handle_apply(r_flag);
        CHECK(resp4.http_status == 409);
        CHECK(resp4.body.find("idempotency_conflict") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

        // Same key + different file -> 409.
        nh::TombstoneApplyRequest r_file = r1;
        r_file.file_path = "b.cpp";
        CHECK(b.handle_apply(r_file).http_status == 409);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

        // Same conflict via the JSON route.
        const auto resp6 = b.route_dispatch(
            "POST", nh::kTombstoneApplyPath,
            "{\"file_path\":\"a.cpp\",\"start_offset\":0,\"end_offset\":500,"
            "\"revive\":true,\"request_id\":\"fp-1\"}");
        CHECK(resp6.has_value() && resp6->http_status == 409);
        CHECK(resp6->body.find("idempotency_conflict") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

        // Matching retry via the JSON route still replays.
        const auto resp7 = b.route_dispatch(
            "POST", nh::kTombstoneApplyPath,
            "{\"file_path\":\"a.cpp\",\"start_offset\":0,\"end_offset\":1000,"
            "\"revive\":true,\"request_id\":\"fp-1\"}");
        CHECK(resp7.has_value() && resp7->http_status == 200);
        CHECK(resp7->body.find("\"idempotent_replay\":true") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st1.bitmap_tokens);

        // Fingerprint survives persist + reload ("rfp" in the op log): same
        // fields replay, different fields still conflict after the round-trip.
        const std::string dir = make_temp_dir("idem_fp_persist");
        nh::TombstoneHttpBridge c;
        nh::TombstoneHttpConfig cfg = enabled_cfg();
        cfg.snapshot_path = dir;
        CHECK(c.init(cfg));
        CHECK(c.ingest_file("a.cpp", 1000));
        CHECK(c.handle_apply(t).http_status == 200);
        CHECK(c.handle_apply(r1).http_status == 200);
        const auto cst = c.stats();
        std::string err;
        CHECK(c.persist(&err));

        nh::TombstoneHttpBridge d;
        nh::TombstoneHttpConfig dcfg = enabled_cfg();
        dcfg.snapshot_path = dir;
        dcfg.load_on_init = true;
        CHECK(d.init(dcfg));
        CHECK(d.enabled());
        const auto dresp1 = d.handle_apply(r1);  // same fields after reload
        CHECK(dresp1.http_status == 200);
        CHECK(dresp1.body.find("\"idempotent_replay\":true") != std::string::npos);
        CHECK(d.stats().bitmap_tokens == cst.bitmap_tokens);
        const auto dresp2 = d.handle_apply(r_diff);  // different fields
        CHECK(dresp2.http_status == 409);
        CHECK(dresp2.body.find("idempotency_conflict") != std::string::npos);
        CHECK(d.stats().bitmap_tokens == cst.bitmap_tokens);
    }

    // ---- A5d: request_id length cap (128 bytes) ----------------------------
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        CHECK(b.ingest_file("a.cpp", 100));

        // Exactly 128 bytes: accepted end-to-end (execute + replay).
        nh::TombstoneApplyRequest ok;
        ok.file_path = "a.cpp";
        ok.start_offset = 0;
        ok.end_offset = 100;
        ok.request_id = std::string(nh::kMaxRequestIdBytes, 'k');
        CHECK(b.handle_apply(ok).http_status == 200);
        const auto replay = b.handle_apply(ok);
        CHECK(replay.http_status == 200);
        CHECK(replay.body.find("\"idempotent_replay\":true") != std::string::npos);

        // 129 bytes via the C++ API -> 400 invalid_field (defense in depth).
        nh::TombstoneApplyRequest over = ok;
        over.request_id = std::string(nh::kMaxRequestIdBytes + 1, 'k');
        const auto r_over = b.handle_apply(over);
        CHECK(r_over.http_status == 400);
        CHECK(r_over.body.find("\"error\":\"invalid_field\"") != std::string::npos);

        // 200 KB via the JSON route -> 400 invalid_field (was: accepted and
        // saved into the snapshot op log).
        const std::string big_id(200 * 1024, 'x');
        const std::string big_body =
            "{\"file_path\":\"a.cpp\",\"start_offset\":0,\"end_offset\":100,"
            "\"request_id\":\"" + big_id + "\"}";
        const auto r_big =
            b.route_dispatch("POST", nh::kTombstoneApplyPath, big_body);
        CHECK(r_big.has_value() && r_big->http_status == 400);
        CHECK(r_big->body.find("\"error\":\"invalid_field\"") != std::string::npos);

        // Exactly 128 via the JSON route is accepted.
        const std::string id128(nh::kMaxRequestIdBytes, 'y');
        const std::string body128 =
            "{\"file_path\":\"a.cpp\",\"start_offset\":0,\"end_offset\":100,"
            "\"request_id\":\"" + id128 + "\"}";
        const auto r_128 =
            b.route_dispatch("POST", nh::kTombstoneApplyPath, body128);
        CHECK(r_128.has_value() && r_128->http_status == 200);
    }

    // ---- A5c: cap behavior — oldest key evicted (FIFO), new keys stay
    //      idempotent --------------------------------------------------------
    {
        nh::TombstoneHttpBridge b;
        CHECK(b.init(enabled_cfg()));
        // 16 files x 512 tokens; ingest appends each file's span at the
        // current journal tail, so file f owns [f*512, (f+1)*512). Tombstone
        // each fully, then revive single tokens round-robin (local offsets
        // 0..255 per file stay cheap to scan; local offsets 256..511 remain
        // dead for the at-cap probes).
        const size_t kFiles = 16;
        const size_t kTokensPerFile = 512;
        for (size_t f = 0; f < kFiles; ++f) {
            const std::string file = "cap_" + std::to_string(f) + ".cpp";
            CHECK(b.ingest_file(file, kTokensPerFile));
            nh::TombstoneApplyRequest t;
            t.file_path = file;
            t.start_offset = f * kTokensPerFile;
            t.end_offset = (f + 1) * kTokensPerFile;
            CHECK(b.handle_apply(t).http_status == 200);
        }
        const size_t kCap = nh::kMaxIdempotencyKeys;  // 4096
        const auto stats_before = b.stats();
        for (size_t i = 0; i < kCap; ++i) {
            const size_t f = i % kFiles;
            const size_t local = i / kFiles;
            nh::TombstoneApplyRequest r;
            r.file_path = "cap_" + std::to_string(f) + ".cpp";
            r.start_offset = f * kTokensPerFile + local;
            r.end_offset = f * kTokensPerFile + local + 1;
            r.revive = true;
            r.request_id = "rk" + std::to_string(i);
            CHECK(b.handle_apply(r).http_status == 200);
        }
        const auto st_full = b.stats();
        CHECK(st_full.bitmap_tokens == stats_before.bitmap_tokens + kCap);

        // One more key AT the cap: executes AND is cached (oldest key "rk0"
        // evicted FIFO). Pre-fix the new key was silently dropped.
        nh::TombstoneApplyRequest r_new;
        r_new.file_path = "cap_0.cpp";  // ingested first -> owns [0,512)
        r_new.start_offset = kCap / kFiles;  // 256: local 0..255 revived, 256 still dead
        r_new.end_offset = kCap / kFiles + 1;
        r_new.revive = true;
        r_new.request_id = "rk" + std::to_string(kCap);
        const auto resp_new = b.handle_apply(r_new);
        CHECK(resp_new.http_status == 200);
        CHECK(resp_new.body.find("\"idempotent_replay\":true") == std::string::npos);
        const auto st_after_new = b.stats();
        CHECK(st_after_new.bitmap_tokens == st_full.bitmap_tokens + 1);

        // Retry of the NEW key: idempotent replay, no second live copy.
        // (Pre-fix: not cached -> re-executed -> appended a second copy.)
        const auto resp_retry = b.handle_apply(r_new);
        CHECK(resp_retry.http_status == 200);
        CHECK(resp_retry.body.find("\"idempotent_replay\":true") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st_after_new.bitmap_tokens);

        // Fingerprint still enforced at the cap: same key, different range.
        nh::TombstoneApplyRequest r_new_diff = r_new;
        r_new_diff.start_offset = kCap / kFiles + 1;
        r_new_diff.end_offset = kCap / kFiles + 2;
        const auto resp_conflict = b.handle_apply(r_new_diff);
        CHECK(resp_conflict.http_status == 409);
        CHECK(resp_conflict.body.find("idempotency_conflict") != std::string::npos);
        CHECK(b.stats().bitmap_tokens == st_after_new.bitmap_tokens);

        // Documented FIFO trade-off: the evicted oldest key "rk0" is forgotten,
        // so its retry re-executes (revive appends again). This assertion
        // proves the eviction actually happened (oldest-first).
        nh::TombstoneApplyRequest r_evicted;
        r_evicted.file_path = "cap_0.cpp";
        r_evicted.start_offset = 0;
        r_evicted.end_offset = 1;
        r_evicted.revive = true;
        r_evicted.request_id = "rk0";
        const auto resp_evicted = b.handle_apply(r_evicted);
        CHECK(resp_evicted.http_status == 200);
        CHECK(resp_evicted.body.find("\"idempotent_replay\":true") == std::string::npos);
        CHECK(b.stats().bitmap_tokens == st_after_new.bitmap_tokens + 1);
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    g_temp_root =
        (fs::temp_directory_path() /
         ("ntj_http_test_" + std::to_string(stamp))).string();
    std::error_code ec;
    fs::create_directories(g_temp_root, ec);

    test_json_detail();
    test_env_resolution();
    test_disabled_bridge();
    test_enabled_status_and_ingest();
    test_apply_happy_path();
    test_apply_validation();
    test_idempotency_and_dry_run();
    test_revive();
    test_append_replace();
    test_dead_spans_multi();
    test_certificate();
    test_revidx_attention();
    test_revidx_coverage_flags();
    test_persistence();
    test_route_dispatch_enabled();
    test_memory_budget();
    test_thread_smoke();
    test_audit2_append_limits();
    test_audit2_disabled_strict_noop();
    test_audit2_dry_run_honest();
    test_audit2_request_id_idempotency();
    test_audit2_snapshot_hardening();
    test_audit2_json_input();
    test_audit2b_idempotency_hardening();

    // env cleanup between/after sub-tests
    CHECK(hf::env::get(nh::kTombstoneJournalEnvVar) == nullptr);

    fs::remove_all(g_temp_root, ec);
    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
