// Wave-141-D / CONTRACT_22 CPU parity + contract test.
//
//   Pillar 1  W139-E SYSFS KFD-drift forensics, pool-reset guard, compaction A/B
//   Pillar 2  ST06 $18.20 exact tail-bucket sparse Top-K QAD + K gate
//   Pillar 3  token focusing, replay mix, Spot-vs-OD Young/Daly
//   Pillar 4  W139 B=4 roofline + PCIe x4 wire cap
//
// 0% GPU, 0 B VRAM. Verifies the C++20 header against deterministic Python
// reference vectors produced from the read-only module
// nemochonk_torch/core_v8_st06_sparse_qad_and_sysfs_drift_guard.py via importlib.
//
// Args: [parity_vectors.json] [settings_registry.hpp]

#include "nemochonk_w141_d_contract_22.hpp"

#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <initializer_list>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace w141d = hf::nemochonk::w141d;

namespace {

int g_fail = 0;
int g_checks = 0;
int g_case_count = 0;
int g_reject_count = 0;

// Exact int/bool/string/enum comparisons; floats use
// |got-want| <= 1e-7 * max(1, |want|) so -O1/-O3/-march=native FMA contraction
// cannot flip a derived float (measured drift in this suite is <= ~1e-12).
constexpr double kFloatTol = 1e-7;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (false)

#define CHECK_EQ_I(a, b, msg) do { \
    ++g_checks; \
    const long long _a = (long long)(a); \
    const long long _b = (long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, \
                     __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (false)

#define CHECK_NEAR(a, b, eps, msg) do { \
    ++g_checks; \
    const double _a = (a); \
    const double _b = (b); \
    if (!(std::fabs(_a - _b) <= (eps))) { \
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (eps=%.3g) (%s:%d)\n", (msg), _a, \
                     _b, (double)(eps), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (false)

#define CHECK_STR(a, b, msg) do { \
    ++g_checks; \
    const std::string _a = (a); \
    const std::string _b = (b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", (msg), _a.c_str(), \
                     _b.c_str(), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (false)

// ---------------------------------------------------------------------------
// Minimal JSON reader (objects / arrays / strings / numbers / bool / null).
// ---------------------------------------------------------------------------
struct JVal {
    enum Kind { Nul, Bool, Num, Str, Arr, Obj };
    Kind kind = Nul;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::string> keys;
    std::vector<JVal> vals;

    [[nodiscard]] bool is_null() const { return kind == Nul; }
    [[nodiscard]] bool is_num() const { return kind == Num; }
    [[nodiscard]] bool is_bool() const { return kind == Bool; }
    [[nodiscard]] bool is_str() const { return kind == Str; }
    [[nodiscard]] bool is_arr() const { return kind == Arr; }
    [[nodiscard]] bool is_obj() const { return kind == Obj; }

    [[nodiscard]] const JVal* get(const std::string& key) const {
        if (kind != Obj) return nullptr;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return &vals[i];
        }
        return nullptr;
    }
    [[nodiscard]] const JVal& at(const std::string& key) const {
        const JVal* v = get(key);
        if (v == nullptr) {
            std::fprintf(stderr, "JSON missing key: %s\n", key.c_str());
            std::abort();
        }
        return *v;
    }
    [[nodiscard]] bool has(const std::string& key) const { return get(key) != nullptr; }
    [[nodiscard]] double get_num(const std::string& key, double fallback = 0.0) const {
        const JVal* v = get(key);
        return (v != nullptr && v->is_num()) ? v->num : fallback;
    }
    [[nodiscard]] std::int64_t get_i64(const std::string& key, std::int64_t fallback = 0) const {
        const JVal* v = get(key);
        return (v != nullptr && v->is_num()) ? static_cast<std::int64_t>(v->num) : fallback;
    }
    [[nodiscard]] bool get_bool(const std::string& key, bool fallback = false) const {
        const JVal* v = get(key);
        return (v != nullptr && v->is_bool()) ? v->b : fallback;
    }
    [[nodiscard]] std::string get_str(const std::string& key,
                                      const std::string& fallback = "") const {
        const JVal* v = get(key);
        return (v != nullptr && v->is_str()) ? v->str : fallback;
    }
};

struct JParser {
    const std::string& src;
    std::size_t i = 0;
    explicit JParser(const std::string& s) : src(s) {}

    void skip_ws() {
        while (i < src.size() &&
               (src[i] == ' ' || src[i] == '\n' || src[i] == '\r' || src[i] == '\t')) {
            ++i;
        }
    }
    [[nodiscard]] bool consume(char c) {
        skip_ws();
        if (i < src.size() && src[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    [[noreturn]] void fail(const char* msg) const {
        std::fprintf(stderr, "JSON parse error at %zu: %s\n", i, msg);
        std::abort();
    }
    [[nodiscard]] std::string parse_string() {
        skip_ws();
        if (i >= src.size() || src[i] != '"') fail("expected string");
        ++i;
        std::string out;
        while (i < src.size()) {
            const char c = src[i++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= src.size()) fail("bad escape");
            const char esc = src[i++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > src.size()) fail("bad unicode escape");
                    unsigned code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = src[i++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') {
                            code |= static_cast<unsigned>(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            code |= static_cast<unsigned>(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            code |= static_cast<unsigned>(h - 'A' + 10);
                        } else {
                            fail("bad unicode hex");
                        }
                    }
                    if (code < 0x80) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    [[nodiscard]] JVal parse_value() {
        skip_ws();
        if (i >= src.size()) fail("unexpected eof");
        const char c = src[i];
        if (c == '"') {
            JVal v;
            v.kind = JVal::Str;
            v.str = parse_string();
            return v;
        }
        if (c == '{') {
            ++i;
            JVal v;
            v.kind = JVal::Obj;
            if (consume('}')) return v;
            while (true) {
                const std::string key = parse_string();
                if (!consume(':')) fail("expected :");
                v.keys.push_back(key);
                v.vals.push_back(parse_value());
                if (consume('}')) break;
                if (!consume(',')) fail("expected , or }");
            }
            return v;
        }
        if (c == '[') {
            ++i;
            JVal v;
            v.kind = JVal::Arr;
            if (consume(']')) return v;
            while (true) {
                v.arr.push_back(parse_value());
                if (consume(']')) break;
                if (!consume(',')) fail("expected , or ]");
            }
            return v;
        }
        if (c == 't') {
            if (src.compare(i, 4, "true") == 0) {
                i += 4;
                JVal v;
                v.kind = JVal::Bool;
                v.b = true;
                return v;
            }
            fail("bad token");
        }
        if (c == 'f') {
            if (src.compare(i, 5, "false") == 0) {
                i += 5;
                JVal v;
                v.kind = JVal::Bool;
                v.b = false;
                return v;
            }
            fail("bad token");
        }
        if (c == 'n') {
            if (src.compare(i, 4, "null") == 0) {
                i += 4;
                return JVal{};
            }
            fail("bad token");
        }
        const char* start = src.c_str() + i;
        char* end = nullptr;
        const double value = std::strtod(start, &end);
        if (end == start) fail("bad number");
        i = static_cast<std::size_t>(end - src.c_str());
        JVal v;
        v.kind = JVal::Num;
        v.num = value;
        return v;
    }
};

[[nodiscard]] std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open: %s\n", path.c_str());
        std::abort();
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---------------------------------------------------------------------------
// Computed-result tree (mirrors the JSON shape) + recursive comparison.
// ---------------------------------------------------------------------------
struct Val {
    enum Kind { Nul, Bool, Num, Str, Arr, Obj };
    Kind kind = Nul;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Val> arr;
    // Objects are two parallel vectors: a recursive
    // std::vector<std::pair<std::string, Val>> member (or any wrapper struct
    // holding a Val) is rejected by clang while Val is still incomplete.
    std::vector<std::string> obj_keys;
    std::vector<Val> obj_vals;

    [[nodiscard]] static Val null() { return Val{}; }
    [[nodiscard]] static Val of(bool value) {
        Val v;
        v.kind = Bool;
        v.b = value;
        return v;
    }
    [[nodiscard]] static Val of(double value) {
        Val v;
        v.kind = Num;
        v.num = value;
        return v;
    }
    [[nodiscard]] static Val of(std::int64_t value) {
        Val v;
        v.kind = Num;
        v.num = static_cast<double>(value);
        return v;
    }
    [[nodiscard]] static Val of(std::string value) {
        Val v;
        v.kind = Str;
        v.str = std::move(value);
        return v;
    }
    [[nodiscard]] static Val of(const char* value) { return of(std::string(value)); }
    [[nodiscard]] static Val of(std::string_view value) { return of(std::string(value)); }
    [[nodiscard]] static Val list(std::vector<Val> items) {
        Val v;
        v.kind = Arr;
        v.arr = std::move(items);
        return v;
    }
};

[[nodiscard]] Val record_of(std::initializer_list<std::pair<std::string, Val>> fields) {
    Val v;
    v.kind = Val::Obj;
    v.obj_keys.reserve(fields.size());
    v.obj_vals.reserve(fields.size());
    for (const std::pair<std::string, Val>& field : fields) {
        v.obj_keys.push_back(field.first);
        v.obj_vals.push_back(field.second);
    }
    return v;
}

[[nodiscard]] Val from_json(const JVal& j) {
    switch (j.kind) {
        case JVal::Nul: return Val::null();
        case JVal::Bool: return Val::of(j.b);
        case JVal::Num: return Val::of(j.num);
        case JVal::Str: return Val::of(j.str);
        case JVal::Arr: {
            std::vector<Val> items;
            items.reserve(j.arr.size());
            for (const JVal& item : j.arr) items.push_back(from_json(item));
            return Val::list(std::move(items));
        }
        case JVal::Obj: {
            Val v;
            v.kind = Val::Obj;
            v.obj_keys = j.keys;
            v.obj_vals.reserve(j.vals.size());
            for (const JVal& item : j.vals) v.obj_vals.push_back(from_json(item));
            return v;
        }
    }
    return Val::null();
}

[[nodiscard]] Val num_or_null(const std::optional<double>& value) {
    return value.has_value() ? Val::of(*value) : Val::null();
}

[[nodiscard]] Val opt_list(const std::vector<std::optional<double>>& values) {
    std::vector<Val> items;
    items.reserve(values.size());
    for (const std::optional<double>& v : values) items.push_back(num_or_null(v));
    return Val::list(std::move(items));
}

[[nodiscard]] Val num_list(const std::vector<double>& values) {
    std::vector<Val> items;
    items.reserve(values.size());
    for (double v : values) items.push_back(Val::of(v));
    return Val::list(std::move(items));
}

[[nodiscard]] Val i64_list(const std::vector<std::int64_t>& values) {
    std::vector<Val> items;
    items.reserve(values.size());
    for (std::int64_t v : values) items.push_back(Val::of(v));
    return Val::list(std::move(items));
}

const Val* find_field(const Val& v, const std::string& key) {
    if (v.kind != Val::Obj) return nullptr;
    for (std::size_t i = 0; i < v.obj_keys.size(); ++i) {
        if (v.obj_keys[i] == key) return &v.obj_vals[i];
    }
    return nullptr;
}

// Recursive parity check; returns false and fills `why` on the first mismatch.
bool compare(const Val& got, const Val& want, const std::string& path, std::string& why) {
    if (got.kind != want.kind) {
        why = path + ": kind mismatch";
        return false;
    }
    switch (want.kind) {
        case Val::Nul:
            return true;
        case Val::Bool:
            if (got.b != want.b) {
                why = path + ": bool mismatch";
                return false;
            }
            return true;
        case Val::Num: {
            const double tol = kFloatTol * std::max(1.0, std::fabs(want.num));
            if (!(std::fabs(got.num - want.num) <= tol)) {
                std::ostringstream oss;
                oss.precision(17);
                oss << path << ": numeric mismatch got=" << got.num << " want=" << want.num;
                why = oss.str();
                return false;
            }
            return true;
        }
        case Val::Str:
            if (got.str != want.str) {
                why = path + ": string mismatch got=\"" + got.str + "\" want=\"" + want.str + "\"";
                return false;
            }
            return true;
        case Val::Arr: {
            if (got.arr.size() != want.arr.size()) {
                why = path + ": array length mismatch got=" + std::to_string(got.arr.size()) +
                      " want=" + std::to_string(want.arr.size());
                return false;
            }
            for (std::size_t i = 0; i < want.arr.size(); ++i) {
                if (!compare(got.arr[i], want.arr[i], path + "[" + std::to_string(i) + "]", why)) {
                    return false;
                }
            }
            return true;
        }
        case Val::Obj: {
            if (got.obj_keys.size() != want.obj_keys.size()) {
                why = path + ": field-count mismatch got=" + std::to_string(got.obj_keys.size()) +
                      " want=" + std::to_string(want.obj_keys.size());
                return false;
            }
            for (std::size_t i = 0; i < want.obj_keys.size(); ++i) {
                const Val* candidate = find_field(got, want.obj_keys[i]);
                if (candidate == nullptr) {
                    why = path + ": missing field \"" + want.obj_keys[i] + "\"";
                    return false;
                }
                if (!compare(*candidate, want.obj_vals[i], path + "." + want.obj_keys[i], why)) {
                    return false;
                }
            }
            return true;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Result -> Val adapters (one per public result record).
// ---------------------------------------------------------------------------
Val val_of(const w141d::HeadroomProjection& r) {
    return record_of({
        {"t_last_min", Val::of(r.t_last_min)},
        {"free_last_mib", Val::of(r.free_last_mib)},
        {"ols_rate_mib_per_min", Val::of(r.ols_rate_mib_per_min)},
        {"ols_r2", Val::of(r.ols_r2)},
        {"last_interval_rate_mib_per_min", num_or_null(r.last_interval_rate_mib_per_min)},
        {"linear_cliff_t_min", num_or_null(r.linear_cliff_t_min)},
        {"last_interval_cliff_t_min", num_or_null(r.last_interval_cliff_t_min)},
        {"linear_headroom_min", num_or_null(r.linear_headroom_min)},
        {"last_interval_headroom_min", num_or_null(r.last_interval_headroom_min)},
        {"min_headroom_min", num_or_null(r.min_headroom_min)},
    });
}

Val val_of(const w141d::SysfsDriftForensics& r) {
    std::vector<Val> r2;
    r2.reserve(r.driver_r2.size());
    for (const std::pair<std::string, double>& entry : r.driver_r2) {
        r2.push_back(Val::list({Val::of(entry.first), Val::of(entry.second)}));
    }
    return record_of({
        {"n_snapshots", Val::of(r.n_snapshots)},
        {"fill_intervals", Val::of(r.fill_intervals)},
        {"t_min", num_list(r.t_min)},
        {"sysfs_free_mib", num_list(r.sysfs_free_mib)},
        {"hip_free_mib", num_list(r.hip_free_mib)},
        {"blind_spot_mib", num_list(r.blind_spot_mib)},
        {"effective_free_mib", num_list(r.effective_free_mib)},
        {"interval_dt_min", num_list(r.interval_dt_min)},
        {"lost_mib", num_list(r.lost_mib)},
        {"kib_per_eviction", opt_list(r.kib_per_eviction)},
        {"kib_per_request", opt_list(r.kib_per_request)},
        {"kib_per_capture", opt_list(r.kib_per_capture)},
        {"kib_per_decode_tok", opt_list(r.kib_per_decode_tok)},
        {"soak_kib_per_request", opt_list(r.soak_kib_per_request)},
        {"soak_ratio_requests", opt_list(r.soak_ratio_requests)},
        {"soak_ratio_evictions", opt_list(r.soak_ratio_evictions)},
        {"soak_ratio_captures", opt_list(r.soak_ratio_captures)},
        {"requests_ratio_within_tol", Val::of(r.requests_ratio_within_tol)},
        {"ratio_tol", Val::of(r.ratio_tol)},
        {"headroom", val_of(r.headroom)},
        {"driver_r2", Val::list(std::move(r2))},
        {"best_driver", Val::of(r.best_driver)},
        {"min_pairwise_collinearity", Val::of(r.min_pairwise_collinearity)},
        {"last_blind_spot_mib", Val::of(r.last_blind_spot_mib)},
        {"last_hip_pages", Val::of(r.last_hip_pages)},
        {"kfd_page_mib", Val::of(r.kfd_page_mib)},
    });
}

Val val_of(const w141d::SysfsTriggerDecision& r) {
    return record_of({
        {"sysfs_free_mib", Val::of(r.sysfs_free_mib)},
        {"hip_free_mib", Val::of(r.hip_free_mib)},
        {"effective_free_mib", Val::of(r.effective_free_mib)},
        {"blind_spot_mib", Val::of(r.blind_spot_mib)},
        {"alert_mib", Val::of(r.alert_mib)},
        {"min_margin_mib", Val::of(r.min_margin_mib)},
        {"cooldown_min", Val::of(r.cooldown_min)},
        {"cooldown_elapsed", Val::of(r.cooldown_elapsed)},
        {"zero_idle_window_open", Val::of(r.zero_idle_window_open)},
        {"alert", Val::of(r.alert)},
        {"pool_reset", Val::of(r.pool_reset)},
        {"hip_would_miss", Val::of(r.hip_would_miss)},
        {"blind_spot_exceeds_margin", Val::of(r.blind_spot_exceeds_margin)},
        {"decision", Val::of(r.decision)},
    });
}

Val val_of(const w141d::DriftFixPolicyResult& r) {
    return record_of({
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
        {"driver", Val::of(r.driver)},
        {"proportional_driver", Val::of(r.proportional_driver)},
        {"trigger_source", Val::of(r.trigger_source)},
        {"claims_b4_hard_mask_fixes_memory", Val::of(r.claims_b4_hard_mask_fixes_memory)},
        {"pool_reset_enabled", Val::of(r.pool_reset_enabled)},
        {"cooldown_min", Val::of(r.cooldown_min)},
        {"honors_zero_idle", Val::of(r.honors_zero_idle)},
        {"blind_spot_margin_mib", Val::of(r.blind_spot_margin_mib)},
        {"alert_mib", Val::of(r.alert_mib)},
        {"min_cooldown_min", Val::of(r.min_cooldown_min)},
        {"min_margin_mib", Val::of(r.min_margin_mib)},
        {"max_alert_mib", Val::of(r.max_alert_mib)},
    });
}

Val val_of(const w141d::CompactionAbResult& r) {
    return record_of({
        {"baseline_last_kib_per_request", num_or_null(r.baseline_last_kib_per_request)},
        {"candidate_last_kib_per_request", num_or_null(r.candidate_last_kib_per_request)},
        {"reduction_fraction", num_or_null(r.reduction_fraction)},
        {"baseline_ratios", opt_list(r.baseline_ratios)},
        {"candidate_ratios", opt_list(r.candidate_ratios)},
        {"baseline_ratio_holds", Val::of(r.baseline_ratio_holds)},
        {"candidate_ratio_holds", Val::of(r.candidate_ratio_holds)},
        {"ratio_tol", Val::of(r.ratio_tol)},
        {"ab_accepted", Val::of(r.ab_accepted)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::SparseKLResult& r) {
    return record_of({
        {"K", Val::of(r.K)},
        {"V", Val::of(r.V)},
        {"topk", i64_list(r.topk)},
        {"M", Val::of(r.M)},
        {"M_q", Val::of(r.M_q)},
        {"rho", Val::of(r.rho)},
        {"tail_mass", Val::of(r.tail_mass)},
        {"loss", Val::of(r.loss)},
        {"full_kl", Val::of(r.full_kl)},
        {"tail_l1_bias", Val::of(r.tail_l1_bias)},
        {"tail_l1_bias_bound", Val::of(r.tail_l1_bias_bound)},
        {"truncated_top_bias_max", Val::of(r.truncated_top_bias_max)},
        {"grad", num_list(r.grad)},
    });
}

Val val_of(const w141d::TopkGateResult& r) {
    return record_of({
        {"K", Val::of(r.K)},
        {"tail_mass", Val::of(r.tail_mass)},
        {"l1_bias_bound", Val::of(r.l1_bias_bound)},
        {"go_max", Val::of(r.go_max)},
        {"cond_go_max", Val::of(r.cond_go_max)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::SparseFootprint& r) {
    return record_of({
        {"K", Val::of(r.K)},
        {"seq_len", Val::of(r.seq_len)},
        {"bytes", Val::of(r.bytes)},
        {"kib", Val::of(r.kib)},
        {"mib", Val::of(r.mib)},
        {"full_bytes", Val::of(r.full_bytes)},
        {"reduction", Val::of(r.reduction)},
        {"bytes_per_entry", Val::of(r.bytes_per_entry)},
    });
}

Val val_of(const w141d::StepMultiplierClaimResult& r) {
    return record_of({
        {"claim_lo", Val::of(r.claim_lo)},
        {"claim_hi", Val::of(r.claim_hi)},
        {"ceiling", Val::of(r.ceiling)},
        {"teacher_fraction", Val::of(r.teacher_fraction)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::FocusingResult& r) {
    return record_of({
        {"hard_share", Val::of(r.hard_share)},
        {"gamma", Val::of(r.gamma)},
        {"hard_fraction", Val::of(r.hard_fraction)},
        {"easy_floor", Val::of(r.easy_floor)},
        {"m_cap", Val::of(r.m_cap)},
        {"e_h", Val::of(r.e_h)},
        {"e_e", Val::of(r.e_e)},
        {"var_e", Val::of(r.var_e)},
        {"hard_weight_share", Val::of(r.hard_weight_share)},
        {"n_eff_ratio", Val::of(r.n_eff_ratio)},
        {"M", Val::of(r.M)},
        {"easy_share", Val::of(r.easy_share)},
        {"fluency_ok", Val::of(r.fluency_ok)},
        {"gamma_crit", num_or_null(r.gamma_crit)},
        {"M_at_gamma_crit", num_or_null(r.M_at_gamma_crit)},
        {"sup_M", Val::of(r.sup_M)},
        {"variance_gamma_crit", num_or_null(r.variance_gamma_crit)},
        {"within_cap", Val::of(r.within_cap)},
    });
}

Val val_of(const w141d::FocusingClaimResult& r) {
    return record_of({
        {"hard_share", Val::of(r.hard_share)},
        {"claimed_multiplier", Val::of(r.claimed_multiplier)},
        {"gamma_floor", Val::of(r.gamma_floor)},
        {"gamma_lo", Val::of(r.gamma_lo)},
        {"gamma_hi", num_or_null(r.gamma_hi)},
        {"feasible_M", Val::of(r.feasible_M)},
        {"m_cap", Val::of(r.m_cap)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::ReplayMixResult& r) {
    return record_of({
        {"prose", Val::of(r.prose)},
        {"coding", Val::of(r.coding)},
        {"lean_math", Val::of(r.lean_math)},
        {"tool_agentic", Val::of(r.tool_agentic)},
        {"budget", Val::of(r.budget)},
        {"drift_pp", Val::of(r.drift_pp)},
        {"R", Val::of(r.R)},
        {"prose_floor", Val::of(r.prose_floor)},
        {"drift_cap_pp", Val::of(r.drift_cap_pp)},
        {"drift_max_pp", Val::of(r.drift_max_pp)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::ReplayValidationResult& r) {
    return record_of({
        {"prose", Val::of(r.prose)},
        {"coding", Val::of(r.coding)},
        {"lean_math", Val::of(r.lean_math)},
        {"tool_agentic", Val::of(r.tool_agentic)},
        {"drift_pp", Val::of(r.drift_pp)},
        {"R", Val::of(r.R)},
        {"optimal_R", Val::of(r.optimal_R)},
        {"optimality_gap", Val::of(r.optimality_gap)},
        {"feasible", Val::of(r.feasible)},
        {"near_optimal", Val::of(r.near_optimal)},
        {"prose_floor", Val::of(r.prose_floor)},
        {"drift_cap_pp", Val::of(r.drift_cap_pp)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::SpotVsOdResult& r) {
    return record_of({
        {"mtbf_s", Val::of(r.mtbf_s)},
        {"t_ckpt_s", Val::of(r.t_ckpt_s)},
        {"t_opt_s", Val::of(r.t_opt_s)},
        {"overhead_spot", Val::of(r.overhead_spot)},
        {"od_reference_cadence_s", Val::of(r.od_reference_cadence_s)},
        {"overhead_od", Val::of(r.overhead_od)},
        {"effective_spot", Val::of(r.effective_spot)},
        {"effective_od", Val::of(r.effective_od)},
        {"spot_beats_od", Val::of(r.spot_beats_od)},
        {"breakeven_mtbf_s", Val::of(r.breakeven_mtbf_s)},
        {"t_ckpt_max_s", Val::of(r.t_ckpt_max_s)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::St06LedgerResult& r) {
    return record_of({
        {"budget_usd", Val::of(r.budget_usd)},
        {"od_hours", Val::of(r.od_hours)},
        {"od_rate", Val::of(r.od_rate)},
        {"spot_hours", Val::of(r.spot_hours)},
        {"spot_rate", Val::of(r.spot_rate)},
        {"od_cost", Val::of(r.od_cost)},
        {"spot_cost", Val::of(r.spot_cost)},
        {"spot_wall_multiple", num_or_null(r.spot_wall_multiple)},
        {"within_budget", Val::of(r.within_budget)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}

Val val_of(const w141d::W139RooflineResult& r) {
    return record_of({
        {"delta", Val::of(r.delta)},
        {"f_dedup", Val::of(r.f_dedup)},
        {"s_dedup", Val::of(r.s_dedup)},
        {"f_mask", Val::of(r.f_mask)},
        {"s_mask", Val::of(r.s_mask)},
        {"fallback_rate", Val::of(r.fallback_rate)},
        {"lift_a", Val::of(r.lift_a)},
        {"lift_g", Val::of(r.lift_g)},
        {"lift_c", Val::of(r.lift_c)},
        {"base_agg_tok_s", Val::of(r.base_agg_tok_s)},
        {"combined_agg_tok_s", Val::of(r.combined_agg_tok_s)},
        {"claimed_agg_tok_s", num_or_null(r.claimed_agg_tok_s)},
        {"delta_required_180", Val::of(r.delta_required_180)},
        {"delta_required_200", Val::of(r.delta_required_200)},
        {"delta_required_250", Val::of(r.delta_required_250)},
        {"target_min", Val::of(r.target_min)},
        {"target_max", Val::of(r.target_max)},
        {"kill_above", Val::of(r.kill_above)},
        {"verdict", Val::of(r.verdict)},
        {"reason", Val::of(r.reason)},
    });
}
// ---------------------------------------------------------------------------
// Input decoders.
// ---------------------------------------------------------------------------
[[nodiscard]] std::vector<double> doubles_of(const JVal& j) {
    if (!j.is_arr()) {
        std::fprintf(stderr, "expected a JSON array of numbers\n");
        std::abort();
    }
    std::vector<double> out;
    out.reserve(j.arr.size());
    for (const JVal& item : j.arr) {
        if (!item.is_num()) {
            std::fprintf(stderr, "expected a JSON number inside an array\n");
            std::abort();
        }
        out.push_back(item.num);
    }
    return out;
}

[[nodiscard]] std::vector<w141d::SnapshotInput> snapshots_of(const JVal& j) {
    if (!j.is_arr()) {
        std::fprintf(stderr, "expected a JSON array of snapshots\n");
        std::abort();
    }
    std::vector<w141d::SnapshotInput> out;
    out.reserve(j.arr.size());
    for (const JVal& row : j.arr) {
        if (!row.is_arr() || row.arr.size() != 7) {
            std::fprintf(stderr, "snapshot rows must be 7-element arrays\n");
            std::abort();
        }
        w141d::SnapshotInput s;
        s.t_min = row.arr[0].num;
        s.sysfs_free_mib = row.arr[1].num;
        s.hip_free_mib = row.arr[2].num;
        s.evictions = static_cast<std::int64_t>(row.arr[3].num);
        s.requests = static_cast<std::int64_t>(row.arr[4].num);
        s.captures = static_cast<std::int64_t>(row.arr[5].num);
        s.decode_tok = static_cast<std::int64_t>(row.arr[6].num);
        out.push_back(s);
    }
    return out;
}

std::optional<double> opt_num_of(const JVal& j, const std::string& key) {
    const JVal* v = j.get(key);
    if (v == nullptr || !v->is_num()) return std::nullopt;
    return v->num;
}

std::optional<std::string> opt_str_of(const JVal& j, const std::string& key) {
    const JVal* v = j.get(key);
    if (v == nullptr || !v->is_str()) return std::nullopt;
    return v->str;
}

[[nodiscard]] w141d::DriftFixPolicyInput policy_of(const JVal& j) {
    w141d::DriftFixPolicyInput p;
    p.driver = opt_str_of(j, "driver");
    p.proportional_driver = j.get_bool("proportional_driver");
    p.trigger_source = opt_str_of(j, "trigger_source");
    p.claims_b4_hard_mask_fixes_memory = j.get_bool("claims_b4_hard_mask_fixes_memory");
    p.pool_reset_enabled = j.get_bool("pool_reset_enabled");
    p.cooldown_min = opt_num_of(j, "cooldown_min");
    p.honors_zero_idle = j.get_bool("honors_zero_idle");
    p.blind_spot_margin_mib = opt_num_of(j, "blind_spot_margin_mib");
    p.alert_mib = opt_num_of(j, "alert_mib");
    return p;
}

[[nodiscard]] w141d::ReplayMixInput mix_of(const JVal& j) {
    w141d::ReplayMixInput m;
    m.coding = j.get_num("coding");
    m.lean_math = j.get_num("lean_math");
    m.tool_agentic = j.get_num("tool_agentic");
    m.prose = j.get_num("prose");
    return m;
}

[[nodiscard]] w141d::St06Ledger ledger_of(const JVal& j) {
    w141d::St06Ledger l;
    l.budget_usd = opt_num_of(j, "budget_usd");
    l.od_hours = opt_num_of(j, "od_hours");
    l.od_rate = opt_num_of(j, "od_rate");
    l.spot_hours = opt_num_of(j, "spot_hours");
    l.spot_rate = opt_num_of(j, "spot_rate");
    return l;
}

[[nodiscard]] w141d::W139RooflineInput roofline_of(const JVal& j) {
    w141d::W139RooflineInput c;
    c.delta = opt_num_of(j, "delta");
    c.f_dedup = opt_num_of(j, "f_dedup");
    if (j.has("s_dedup")) c.s_dedup = j.get_num("s_dedup");
    if (j.has("f_mask")) c.f_mask = j.get_num("f_mask");
    if (j.has("s_mask")) c.s_mask = j.get_num("s_mask");
    c.claimed_agg_tok_s = opt_num_of(j, "claimed_agg_tok_s");
    return c;
}

int fill_of(const JVal& in) { return static_cast<int>(in.get_i64("fill_intervals", 1)); }

// ---------------------------------------------------------------------------
// Case dispatch: one branch per public evaluation function.
// ---------------------------------------------------------------------------
Val run_case(const std::string& fn, const JVal& in) {
    using namespace w141d; // NOLINT(google-build-using-namespace)
    if (fn == "analyze_sysfs_drift") {
        return val_of(analyze_sysfs_drift(snapshots_of(in.at("snapshots")), fill_of(in)));
    }
    if (fn == "project_sysfs_headroom") {
        return val_of(project_sysfs_headroom(snapshots_of(in.at("snapshots")), fill_of(in)));
    }
    if (fn == "evaluate_sysfs_trigger") {
        const JVal* last = in.get("last_reset_t_min");
        std::optional<double> last_reset;
        if (last != nullptr && last->is_num()) last_reset = last->num;
        return val_of(evaluate_sysfs_trigger(in.get_num("sysfs_free_mib"),
                                             in.get_num("hip_free_mib"), last_reset,
                                             in.get_num("now_t_min"), in.get_num("cooldown_min"),
                                             in.get_bool("zero_idle_window_open")));
    }
    if (fn == "evaluate_drift_fix_policy") {
        return val_of(evaluate_drift_fix_policy(policy_of(in.at("policy"))));
    }
    if (fn == "verify_compaction_ab") {
        return val_of(verify_compaction_ab(snapshots_of(in.at("baseline")),
                                           snapshots_of(in.at("candidate")), fill_of(in)));
    }
    if (fn == "softmax") {
        return record_of({{"probs", num_list(softmax(doubles_of(in.at("logits"))))}});
    }
    if (fn == "sparse_topk_kl") {
        return val_of(sparse_topk_kl(doubles_of(in.at("teacher")), doubles_of(in.at("student")),
                                     in.get_i64("K")));
    }
    if (fn == "tail_mass_gate") {
        return val_of(tail_mass_gate(in.get_i64("K"), in.get_num("tail_mass")));
    }
    if (fn == "zipf_tail_mass") {
        return record_of({{"value", Val::of(zipf_tail_mass(in.get_num("s"), in.get_i64("K"),
                                                             in.get_i64("vocab", kVocab)))}});
    }
    if (fn == "peaked_tail_mass") {
        return record_of({{"value", Val::of(peaked_tail_mass(
                                          in.get_num("p1"), in.get_num("s"), in.get_i64("K"),
                                          in.get_i64("vocab", kVocab)))}});
    }
    if (fn == "iid_gaussian_tail_mass") {
        return record_of({{"value", Val::of(iid_gaussian_tail_mass(
                                          in.get_num("sigma"), in.get_i64("K"),
                                          in.get_i64("seed", 777), in.get_i64("vocab", kVocab)))}});
    }
    if (fn == "sparse_footprint") {
        return val_of(sparse_footprint(in.get_i64("K"), in.get_i64("seq_len", kSeqLen),
                                       in.get_i64("vocab", kVocab)));
    }
    if (fn == "sparse_teacher_bytes") {
        return record_of({{"value", Val::of(sparse_teacher_bytes(
                                          in.get_i64("K"), in.get_i64("seq_len", kSeqLen),
                                          in.get_i64("bytes_per_entry", kSparseEntryBytes)))}});
    }
    if (fn == "full_teacher_bytes") {
        return record_of({{"value", Val::of(full_teacher_bytes(
                                          in.get_i64("seq_len", kSeqLen),
                                          in.get_i64("vocab", kVocab),
                                          in.get_i64("bytes_per_entry", kSparseEntryBytes)))}});
    }
    if (fn == "parse_multiplier_claim") {
        const std::pair<double, double> range = parse_multiplier_claim(in.get_str("claim"));
        return record_of({{"lo", Val::of(range.first)}, {"hi", Val::of(range.second)}});
    }
    if (fn == "evaluate_step_multiplier_claim") {
        return val_of(evaluate_step_multiplier_claim(in.get_str("claim")));
    }
    if (fn == "enforce_step_multiplier") {
        return record_of({{"value", Val::of(enforce_step_multiplier(in.get_num("multiplier")))}});
    }
    if (fn == "token_focusing") {
        return val_of(token_focusing(in.get_num("hard_share"), in.get_num("gamma")));
    }
    if (fn == "evaluate_focusing_claim") {
        return val_of(evaluate_focusing_claim(in.get_num("hard_share"),
                                              in.get_num("claimed_multiplier")));
    }
    if (fn == "replay_drift_pp") {
        return record_of({{"value", Val::of(replay_drift_pp(
                                          in.get_num("prose"),
                                          in.get_num("drift_max_pp", kReplayDriftMaxPp),
                                          in.get_num("prose_floor", kReplayProseFloor)))}});
    }
    if (fn == "optimize_replay_mix") {
        return val_of(optimize_replay_mix(in.get_num("prose")));
    }
    if (fn == "validate_replay_mix") {
        return val_of(validate_replay_mix(mix_of(in.at("mix"))));
    }
    if (fn == "spot_vs_od") {
        return val_of(spot_vs_od(in.get_num("mtbf_s"), in.get_num("t_ckpt_s", kTCkptMaxS)));
    }
    if (fn == "spot_breakeven_mtbf_s") {
        return record_of(
            {{"value", Val::of(spot_breakeven_mtbf_s(in.get_num("t_ckpt_s", kTCkptMaxS)))}});
    }
    if (fn == "evaluate_st06_ledger") {
        return val_of(evaluate_st06_ledger(ledger_of(in.at("ledger"))));
    }
    if (fn == "evaluate_w139_roofline") {
        return val_of(evaluate_w139_roofline(roofline_of(in.at("config"))));
    }
    if (fn == "w139_fallback_rate") {
        return record_of({{"value", Val::of(w139_fallback_rate(in.get_i64("calls"),
                                                                 in.get_i64("fallbacks")))}});
    }
    if (fn == "pcie_wire_bytes_per_token") {
        return record_of({{"value", Val::of(pcie_wire_bytes_per_token(in.get_num("agg_tok_s")))}});
    }
    if (fn == "kv_sidecar_bound") {
        return record_of({{"value", Val::of(kv_sidecar_bound(
                                          in.get_num("kv_tokens", kKvSidecarTokens),
                                          in.get_num("kv_gib", kKvSidecarGib)))}});
    }
    if (fn == "kv_full_read_cap_tok_s") {
        return record_of({{"value", Val::of(kv_full_read_cap_tok_s(in.get_num("ctx_tokens")))}});
    }
    if (fn == "prefix_load_link_fraction") {
        return record_of({{"value", Val::of(prefix_load_link_fraction(
                                          in.get_num("n_reqs"), in.get_num("window_min"),
                                          in.get_num("ctx_tokens")))}});
    }
    std::fprintf(stderr, "unknown case fn: %s\n", fn.c_str());
    std::abort();
}
// ---------------------------------------------------------------------------
// Constant table + closed vocabulary.
// ---------------------------------------------------------------------------
using Vocab = std::vector<std::pair<std::string, std::string_view>>;

const Vocab& vocabulary() {
    static const Vocab kVocabTable = {
        {"R_B4_MASK", w141d::kRB4Mask},
        {"R_HIP_BLIND", w141d::kRHipBlind},
        {"R_EVICTIONS", w141d::kREvictions},
        {"R_CAPTURES", w141d::kRCaptures},
        {"R_ZERO_IDLE", w141d::kRZeroIdle},
        {"R_COOLDOWN", w141d::kRCooldown},
        {"R_MARGIN", w141d::kRMargin},
        {"R_ALERT_ABOVE", w141d::kRAlertAbove},
        {"R_REQUESTS", w141d::kRRequests},
        {"R_DECODE", w141d::kRDecode},
        {"R_MONITOR", w141d::kRMonitor},
        {"R_SYSFS_OK", w141d::kRSysfsOk},
        {"R_AB_INCONCLUSIVE", w141d::kRAbInconclusive},
        {"R_AB_GO", w141d::kRAbGo},
        {"R_AB_KILL", w141d::kRAbKill},
        {"R_TAIL_GO", w141d::kRTailGo},
        {"R_TAIL_K_LOW", w141d::kRTailKLow},
        {"R_TAIL_COND", w141d::kRTailCond},
        {"R_TAIL_K_HIGH", w141d::kRTailKHigh},
        {"R_TAIL_KILL", w141d::kRTailKill},
        {"R_STEP_OK", w141d::kRStepOk},
        {"R_STEP_KILL", w141d::kRStepKill},
        {"R_FOCUS_CAP", w141d::kRFocusCap},
        {"R_FOCUS_FEASIBLE", w141d::kRFocusFeasible},
        {"R_FOCUS_RANGE", w141d::kRFocusRange},
        {"R_FOCUS_GO", w141d::kRFocusGo},
        {"R_REPLAY_NO_PROSE", w141d::kRReplayNoProse},
        {"R_REPLAY_DRIFT", w141d::kRReplayDrift},
        {"R_REPLAY_OK", w141d::kRReplayOk},
        {"R_REPLAY_NOT_DIST", w141d::kRReplayNotDist},
        {"R_REPLAY_NEG", w141d::kRReplayNeg},
        {"R_REPLAY_SUBOPT", w141d::kRReplaySubopt},
        {"R_SPOT_GO", w141d::kRSpotGo},
        {"R_SPOT_OD", w141d::kRSpotOd},
        {"R_SPOT_CKPT", w141d::kRSpotCkpt},
        {"R_LEDGER_OK", w141d::kRLedgerOk},
        {"R_LEDGER_OVER", w141d::kRLedgerOver},
        {"R_LEDGER_WALL", w141d::kRLedgerWall},
        {"R_W139_GO", w141d::kRW139Go},
        {"R_W139_KILL_250", w141d::kRW139Kill250},
        {"R_W139_UNSUPPORTED", w141d::kRW139Unsupported},
        {"R_W139_MISS", w141d::kRW139Miss},
        {"DECISION_OK", w141d::kDecisionOk},
        {"DECISION_ALERT_COOLDOWN", w141d::kDecisionAlertCooldown},
        {"DECISION_ALERT_WAIT_WINDOW", w141d::kDecisionAlertWaitWindow},
        {"DECISION_POOL_RESET", w141d::kDecisionPoolReset},
        {"VERDICT_GO", w141d::kGo},
        {"VERDICT_COND_GO", w141d::kCondGo},
        {"VERDICT_KILL", w141d::kKill},
        {"VERDICT_INCONCLUSIVE", w141d::kInconclusive},
    };
    return kVocabTable;
}

void check_constants(const JVal& root) {
    const JVal& c = root.at("constants");
    CHECK_NEAR(w141d::kSysfsAlertMib, c.get_num("sysfs_alert_mib"), 0.0, "kSysfsAlertMib");
    CHECK_NEAR(w141d::kBlindSpotMinMarginMib, c.get_num("blind_spot_min_margin_mib"), 0.0,
               "kBlindSpotMinMarginMib");
    CHECK_NEAR(w141d::kKibPerReqRatioTol, c.get_num("kib_per_req_ratio_tol"), 0.0,
               "kKibPerReqRatioTol");
    CHECK_NEAR(w141d::kPoolResetMinCooldownMin, c.get_num("pool_reset_min_cooldown_min"), 0.0,
               "kPoolResetMinCooldownMin");
    CHECK_NEAR(w141d::kKfdPageMib, c.get_num("kfd_page_mib"), 0.0, "kKfdPageMib");
    CHECK_NEAR(w141d::kSysfsPoolFullMib, c.get_num("sysfs_pool_full_mib"), 0.0, "kSysfsPoolFullMib");
    CHECK_NEAR(w141d::kHipPostFillFreeMib, c.get_num("hip_post_fill_free_mib"), 0.0,
               "kHipPostFillFreeMib");
    CHECK_NEAR(w141d::kGttFreeMib, c.get_num("gtt_free_mib"), 0.0, "kGttFreeMib");
    CHECK_NEAR(w141d::kPro7FreeMib, c.get_num("pro7_free_mib"), 0.0, "kPro7FreeMib");

    const JVal& soak_t = c.at("soak_t_min");
    const JVal& soak_s = c.at("soak_sysfs_free_mib");
    const JVal& soak_h = c.at("soak_hip_free_mib");
    const JVal& soak_ev = c.at("soak_evictions");
    const JVal& soak_rq = c.at("soak_requests");
    const JVal& soak_cp = c.at("soak_captures");
    const JVal& soak_dc = c.at("soak_decode_tok");
    for (std::size_t i = 0; i < w141d::kSoakTMin.size(); ++i) {
        CHECK_NEAR(w141d::kSoakTMin[i], soak_t.arr[i].num, 0.0, "kSoakTMin");
        CHECK_NEAR(w141d::kSoakSysfsFreeMib[i], soak_s.arr[i].num, 0.0, "kSoakSysfsFreeMib");
        CHECK_NEAR(w141d::kSoakHipFreeMib[i], soak_h.arr[i].num, 0.0, "kSoakHipFreeMib");
        CHECK_EQ_I(w141d::kSoakEvictions[i], static_cast<std::int64_t>(soak_ev.arr[i].num),
                   "kSoakEvictions");
        CHECK_EQ_I(w141d::kSoakRequests[i], static_cast<std::int64_t>(soak_rq.arr[i].num),
                   "kSoakRequests");
        CHECK_EQ_I(w141d::kSoakCaptures[i], static_cast<std::int64_t>(soak_cp.arr[i].num),
                   "kSoakCaptures");
        CHECK_EQ_I(w141d::kSoakDecodeTok[i], static_cast<std::int64_t>(soak_dc.arr[i].num),
                   "kSoakDecodeTok");
    }

    // soak_series() must reproduce the pinned tuples exactly.
    const JVal& series_json = c.at("soak_series");
    const std::vector<w141d::SnapshotInput> series = w141d::soak_series();
    CHECK_EQ_I(series.size(), 4, "soak_series size");
    for (std::size_t i = 0; i < series.size(); ++i) {
        const JVal& row = series_json.arr[i];
        CHECK_NEAR(series[i].t_min, row.arr[0].num, 0.0, "soak_series t_min");
        CHECK_NEAR(series[i].sysfs_free_mib, row.arr[1].num, 0.0, "soak_series sysfs");
        CHECK_NEAR(series[i].hip_free_mib, row.arr[2].num, 0.0, "soak_series hip");
        CHECK_EQ_I(series[i].evictions, static_cast<std::int64_t>(row.arr[3].num),
                   "soak_series evictions");
        CHECK_EQ_I(series[i].requests, static_cast<std::int64_t>(row.arr[4].num),
                   "soak_series requests");
        CHECK_EQ_I(series[i].captures, static_cast<std::int64_t>(row.arr[5].num),
                   "soak_series captures");
        CHECK_EQ_I(series[i].decode_tok, static_cast<std::int64_t>(row.arr[6].num),
                   "soak_series decode_tok");
    }

    const JVal& drivers = c.at("driver_names");
    for (std::size_t i = 0; i < w141d::kDriverNames.size(); ++i) {
        CHECK_STR(std::string(w141d::kDriverNames[i]), drivers.arr[i].str, "kDriverNames");
    }
    const JVal& sources = c.at("trigger_sources");
    for (std::size_t i = 0; i < w141d::kTriggerSources.size(); ++i) {
        CHECK_STR(std::string(w141d::kTriggerSources[i]), sources.arr[i].str, "kTriggerSources");
    }

    CHECK_EQ_I(w141d::kVocab, c.get_i64("vocab"), "kVocab");
    CHECK_EQ_I(w141d::kSeqLen, c.get_i64("seq_len"), "kSeqLen");
    CHECK_EQ_I(w141d::kSparseEntryBytes, c.get_i64("sparse_entry_bytes"), "kSparseEntryBytes");
    CHECK_NEAR(w141d::kTeacherFraction, c.get_num("teacher_fraction"), 0.0, "kTeacherFraction");
    CHECK_NEAR(w141d::kTeacherStepMultiplier, c.get_num("teacher_step_multiplier"), 0.0,
               "kTeacherStepMultiplier");
    CHECK_NEAR(w141d::kTailGoMax, c.get_num("tail_go_max"), 0.0, "kTailGoMax");
    CHECK_NEAR(w141d::kTailCondGoMax, c.get_num("tail_cond_go_max"), 0.0, "kTailCondGoMax");
    const JVal& ks = c.at("topk_k_audited");
    for (std::size_t i = 0; i < w141d::kTopkKAudited.size(); ++i) {
        CHECK_EQ_I(w141d::kTopkKAudited[i], static_cast<std::int64_t>(ks.arr[i].num),
                   "kTopkKAudited");
    }
    CHECK_NEAR(w141d::kMaxLogitAbs, c.get_num("max_logit_abs"), 0.0, "kMaxLogitAbs");

    CHECK_NEAR(w141d::kSt06LedgerUsd, c.get_num("st06_ledger_usd"), 0.0, "kSt06LedgerUsd");
    CHECK_NEAR(w141d::kH100OdUsdPerHr, c.get_num("h100_od_usd_per_hr"), 0.0, "kH100OdUsdPerHr");
    CHECK_NEAR(w141d::kH100SpotUsdPerHr, c.get_num("h100_spot_usd_per_hr"), 0.0,
               "kH100SpotUsdPerHr");
    CHECK_NEAR(w141d::kSt06OdHours, c.get_num("st06_od_hours"), 0.0, "kSt06OdHours");
    CHECK_NEAR(w141d::kSt06SpotHours, c.get_num("st06_spot_hours"), 0.0, "kSt06SpotHours");
    CHECK_NEAR(w141d::kTCkptMaxS, c.get_num("t_ckpt_max_s"), 0.0, "kTCkptMaxS");
    CHECK_NEAR(w141d::kOdReferenceMtbfS, c.get_num("od_reference_mtbf_s"), 0.0,
               "kOdReferenceMtbfS");
    CHECK_NEAR(w141d::kSpotBreakevenMtbfS, c.get_num("spot_breakeven_mtbf_s"), 0.0,
               "kSpotBreakevenMtbfS");
    CHECK_NEAR(w141d::kHardTokenFraction, c.get_num("hard_token_fraction"), 0.0,
               "kHardTokenFraction");
    CHECK_NEAR(w141d::kEasyShareFloor, c.get_num("easy_share_floor"), 0.0, "kEasyShareFloor");
    CHECK_NEAR(w141d::kFocusingGammaFloor, c.get_num("focusing_gamma_floor"), 0.0,
               "kFocusingGammaFloor");
    CHECK_NEAR(w141d::kFocusingMCap, c.get_num("focusing_m_cap"), 0.0, "kFocusingMCap");
    CHECK_NEAR(w141d::kReplayDriftMaxPp, c.get_num("replay_drift_max_pp"), 0.0,
               "kReplayDriftMaxPp");
    CHECK_NEAR(w141d::kReplayDriftCapPp, c.get_num("replay_drift_cap_pp"), 0.0,
               "kReplayDriftCapPp");
    CHECK_NEAR(w141d::kReplayProseFloor, c.get_num("replay_prose_floor"), 0.0,
               "kReplayProseFloor");
    CHECK_NEAR(w141d::kReplayLambda, c.get_num("replay_lambda"), 1e-12, "kReplayLambda");
    const JVal& domains = c.at("replay_domains");
    for (std::size_t i = 0; i < w141d::kReplayDomains.size(); ++i) {
        CHECK_STR(std::string(w141d::kReplayDomains[i]), domains.arr[i].str, "kReplayDomains");
    }
    const JVal& vvec = c.at("replay_v");
    const JVal& kvec = c.at("replay_k");
    for (std::size_t i = 0; i < w141d::kReplayV.size(); ++i) {
        CHECK_NEAR(w141d::kReplayV[i], vvec.arr[i].num, 0.0, "kReplayV");
        CHECK_NEAR(w141d::kReplayK[i], kvec.arr[i].num, 0.0, "kReplayK");
    }

    CHECK_NEAR(w141d::kW139BaseAggTokS, c.get_num("w139_base_agg_tok_s"), 0.0,
               "kW139BaseAggTokS");
    CHECK_EQ_I(w141d::kW139Calls, c.get_i64("w139_calls"), "kW139Calls");
    CHECK_EQ_I(w141d::kW139Fallbacks, c.get_i64("w139_fallbacks"), "kW139Fallbacks");
    CHECK_NEAR(w141d::kW139TargetMin, c.get_num("w139_target_min"), 0.0, "kW139TargetMin");
    CHECK_NEAR(w141d::kW139TargetMax, c.get_num("w139_target_max"), 0.0, "kW139TargetMax");
    CHECK_NEAR(w141d::kW139KillAbove, c.get_num("w139_kill_above"), 0.0, "kW139KillAbove");
    const JVal& deltas = c.at("w139_deltas");
    const JVal& shares = c.at("w139_dedup_shares");
    for (std::size_t i = 0; i < w141d::kW139Deltas.size(); ++i) {
        CHECK_NEAR(w141d::kW139Deltas[i], deltas.arr[i].num, 0.0, "kW139Deltas");
        CHECK_NEAR(w141d::kW139DedupShares[i], shares.arr[i].num, 0.0, "kW139DedupShares");
    }
    CHECK_NEAR(w141d::kW138GSpeedupDefault, c.get_num("w138_g_speedup_default"), 0.0,
               "kW138GSpeedupDefault");
    CHECK_NEAR(w141d::kW138CSpeedup, c.get_num("w138_c_speedup"), 0.0, "kW138CSpeedup");
    CHECK_NEAR(w141d::kW138CShareDefault, c.get_num("w138_c_share_default"), 0.0,
               "kW138CShareDefault");
    CHECK_NEAR(w141d::kPcieX4GbS, c.get_num("pcie_x4_gb_s"), 0.0, "kPcieX4GbS");
    CHECK_NEAR(w141d::kKvSidecarTokens, c.get_num("kv_sidecar_tokens"), 0.0, "kKvSidecarTokens");
    CHECK_NEAR(w141d::kKvSidecarGib, c.get_num("kv_sidecar_gib"), 0.0, "kKvSidecarGib");
    CHECK_EQ_I(static_cast<std::int64_t>(w141d::kKvCompactBPerToken),
               c.get_i64("kv_compact_b_per_token"), "kKvCompactBPerToken");

    // Closed verdict / decision / reason vocabulary: exact key set and values.
    const JVal& vocab = c.at("vocabulary");
    const Vocab& table = vocabulary();
    CHECK_EQ_I(vocab.keys.size(), table.size(), "vocabulary size");
    for (const std::pair<std::string, std::string_view>& entry : table) {
        if (!vocab.has(entry.first)) {
            ++g_checks;
            std::fprintf(stderr, "FAIL: vocabulary missing %s\n", entry.first.c_str());
            ++g_fail;
            continue;
        }
        CHECK_STR(std::string(entry.second), vocab.get_str(entry.first), entry.first.c_str());
    }
    for (const std::string& key : vocab.keys) {
        bool found = false;
        for (const std::pair<std::string, std::string_view>& entry : table) {
            if (entry.first == key) found = true;
        }
        CHECK(found, "vocabulary has no extra keys");
    }
}

// ---------------------------------------------------------------------------
// Native contract-level checks (no JSON involved).
// ---------------------------------------------------------------------------
void check_contract_bounds() {
    using namespace w141d; // NOLINT(google-build-using-namespace)

    CHECK_NEAR(kTeacherStepMultiplier, 4.0 / 3.0, 1e-15, "4/3 step-multiplier ceiling");
    CHECK_EQ_I(static_cast<std::int64_t>(kv_sidecar_bound()), 2771, "sidecar KV <= 2771 B/tok");
    CHECK_EQ_I(static_cast<std::int64_t>(kKvCompactBPerToken), 2771, "kKvCompactBPerToken");

    // W139-E soak forensics: 255.26 -> 52.42 -> 39.34 KiB/req (ratio 0.750).
    const std::vector<SnapshotInput> soak = soak_series();
    const SysfsDriftForensics forensics = analyze_sysfs_drift(soak, 1);
    CHECK_EQ_I(forensics.n_snapshots, 4, "soak snapshot count");
    CHECK_NEAR(*forensics.kib_per_request[0], 255.2580, 1e-3, "soak KiB/req interval 0");
    CHECK_NEAR(*forensics.kib_per_request[1], 52.4190, 1e-3, "soak KiB/req interval 1");
    CHECK_NEAR(*forensics.kib_per_request[2], 39.3401, 1e-3, "soak KiB/req interval 2");
    CHECK_NEAR(*forensics.soak_ratio_requests[0], 0.750, 1e-3, "soak KiB/req ratio ~0.750");
    CHECK_NEAR(forensics.blind_spot_mib[0], 182.0, 0.0, "blind spot t=0");
    CHECK_NEAR(forensics.blind_spot_mib[1], 125.2, 1e-9, "blind spot t=7.45");
    CHECK_NEAR(forensics.blind_spot_mib[2], 133.8, 1e-9, "blind spot t=22.44");
    CHECK_NEAR(forensics.blind_spot_mib[3], 140.6, 1e-9, "blind spot t=37.51");
    CHECK_EQ_I(forensics.last_hip_pages, 79, "158 MiB = 79 x 2 MiB KFD pages");
    CHECK_STR(forensics.best_driver, "requests", "requests is the leading driver");
    CHECK(forensics.headroom.linear_headroom_min.has_value(), "linear headroom defined");
    if (forensics.headroom.linear_headroom_min.has_value()) {
        const double lin = *forensics.headroom.linear_headroom_min;
        CHECK(lin > 33.0 && lin < 35.0, "linear headroom ~34 min at t=37.51");
    }

    // hipMemGetInfo alone is blind: effective_free = min(hip, sysfs).
    const SysfsTriggerDecision blind =
        evaluate_sysfs_trigger(17.4, 158.0, std::nullopt, 37.51, 10.0, true);
    CHECK_NEAR(blind.effective_free_mib, 17.4, 0.0, "effective free = min(hip, sysfs)");
    CHECK_NEAR(blind.blind_spot_mib, 140.6, 1e-9, "blind spot at t=37.51");
    CHECK(blind.blind_spot_exceeds_margin, "140.6 MiB >= 140 MiB margin");
    CHECK(!blind.alert, "17.4 MiB is above the 10 MiB alert");
    CHECK_STR(evaluate_sysfs_trigger(9.5, 158.0, 20.0, 37.51, 10.0, true).decision, "POOL_RESET",
              "pool reset fires with cooldown + Zero-Idle");
    CHECK_STR(evaluate_sysfs_trigger(9.5, 158.0, 32.0, 37.51, 10.0, true).decision,
              "ALERT_COOLDOWN", "cooldown below 10 min blocks the reset");
    CHECK_STR(evaluate_sysfs_trigger(9.5, 158.0, 20.0, 37.51, 10.0, false).decision,
              "ALERT_WAIT_WINDOW", "no Zero-Idle window blocks the reset");

    // Hard KILLs on the fix policy.
    DriftFixPolicyInput policy;
    policy.driver = "requests";
    policy.proportional_driver = true;
    policy.trigger_source = "sysfs_free";
    policy.pool_reset_enabled = true;
    policy.cooldown_min = 10.0;
    policy.honors_zero_idle = true;
    policy.blind_spot_margin_mib = 140.6;
    policy.alert_mib = 10.0;
    CHECK_STR(evaluate_drift_fix_policy(policy).verdict, "COND_GO", "compliant policy COND_GO");
    DriftFixPolicyInput b4 = policy;
    b4.claims_b4_hard_mask_fixes_memory = true;
    CHECK_STR(evaluate_drift_fix_policy(b4).reason, "B4_HARD_MASK_NO_CAUSAL_PATH_TO_KFD",
              "b4_hard_mask claim is a hard KILL");
    DriftFixPolicyInput hip = policy;
    hip.trigger_source = "hip_mem_get_info";
    CHECK_STR(evaluate_drift_fix_policy(hip).reason, "HIP_MEM_GET_INFO_BLIND_TO_KFD_DRIFT",
              "hipMemGetInfo trigger is a hard KILL");
    DriftFixPolicyInput ev = policy;
    ev.driver = "evictions";
    CHECK_STR(evaluate_drift_fix_policy(ev).reason,
              "EVICTIONS_COST_JUMPED_2_41X_NOT_PROPORTIONAL",
              "proportional evictions claim is a hard KILL");
    DriftFixPolicyInput noreset = policy;
    noreset.proportional_driver = false;
    noreset.pool_reset_enabled = false;
    CHECK_STR(evaluate_drift_fix_policy(noreset).verdict, "GO", "monitor-only policy GO");

    // ST06 footprint: (K+1)*6 B/token @ L=4096 -> 792 KiB / 1.52 MiB / 3.02 MiB.
    const SparseFootprint fp32 = sparse_footprint(32);
    CHECK_EQ_I(fp32.bytes, 811008, "K=32 footprint bytes");
    CHECK_NEAR(fp32.kib, 792.0, 1e-9, "K=32 footprint KiB");
    CHECK_EQ_I(fp32.full_bytes, 3221225472LL, "full teacher bytes = 3.000 GiB");
    CHECK_NEAR(fp32.reduction, 3972.0, 1.0, "K=32 reduction ~3972x");
    CHECK_EQ_I(sparse_footprint(64).bytes, 1597440, "K=64 footprint bytes");
    CHECK_EQ_I(sparse_footprint(128).bytes, 3170304, "K=128 footprint bytes");
    CHECK_NEAR(sparse_footprint(64).mib, 1.523, 1e-3, "K=64 footprint 1.52 MiB");
    CHECK_NEAR(sparse_footprint(128).mib, 3.024, 1e-3, "K=128 footprint 3.02 MiB");

    // Exact tail-bucket gradient: analytic == 4th-order finite difference.
    const std::vector<double> teacher = {1.2, 0.4, -0.3, -1.1, -1.8, 0.9};
    const std::vector<double> student = {1.0, 0.6, -0.1, -0.9, -1.5, 0.7};
    const SparseKLResult kl = sparse_topk_kl(teacher, student, 2);
    const double tail = 1.0 - kl.M;
    CHECK_NEAR(kl.tail_mass, tail, 1e-15, "tail_mass = 1 - M");
    CHECK_NEAR(kl.tail_l1_bias_bound, 2.0 * tail, 1e-15, "L1 bound = 2*(1-M)");
    CHECK(kl.tail_l1_bias <= kl.tail_l1_bias_bound + 1e-12, "L1 tail bias within 2*(1-M)");
    CHECK(kl.rho >= 0.0, "rho non-negative");
    const auto loss_of = [&teacher, &kl](const std::vector<double>& z) {
        return sparse_topk_kl(teacher, z, kl.K).loss;
    };
    const std::vector<double> fd = finite_difference_gradient(loss_of, student, 1e-3);
    double max_dev = 0.0;
    for (std::size_t i = 0; i < fd.size(); ++i) {
        max_dev = std::max(max_dev, std::fabs(fd[i] - kl.grad[i]));
    }
    std::printf("W141-D sparse_topk_kl finite-difference max deviation: %.3e\n", max_dev);
    CHECK(max_dev <= 1e-9, "analytic gradient == finite difference (< 1e-9)");

    // K gate on the measured tail mass.
    CHECK_STR(tail_mass_gate(32, 0.01).verdict, "GO", "K=32 tail 1% GO");
    CHECK_STR(tail_mass_gate(32, 0.05).reason, "K_BELOW_64_REQUIRES_TAIL_LE_2PCT",
              "K=32 tail 5% KILL");
    CHECK_STR(tail_mass_gate(64, 0.05).verdict, "COND_GO", "K=64 tail 5% COND_GO");
    CHECK_STR(tail_mass_gate(200, 0.05).reason, "K_ABOVE_128_OUTSIDE_AUDITED_ENVELOPE",
              "K=200 outside the envelope");
    CHECK_STR(tail_mass_gate(64, 0.20).reason, "FLAT_HEAVY_TAIL_ABOVE_12PCT", "tail 20% KILL");

    // Step-multiplier ceiling.
    CHECK_STR(evaluate_step_multiplier_claim("4/3").verdict, "GO", "4/3 claim GO");
    CHECK_STR(evaluate_step_multiplier_claim("2x-3x").reason,
              "EXCEEDS_OFFLINE_TEACHER_CEILING_4_3", "2x-3x claim KILL");

    // Token focusing: M(gamma_crit) = 2*sqrt(0.8) = 1.789 for the 60 % mixture.
    const std::optional<double> gc60 = token_focusing(0.60, 0.0).gamma_crit;
    CHECK(gc60.has_value(), "gamma_crit defined at 60 %");
    if (gc60.has_value()) {
        CHECK_NEAR(*gc60, 1.0, 1e-12, "gamma_crit = 1.00 at 60 %");
        CHECK_NEAR(token_focusing(0.60, *gc60).M, 2.0 * std::sqrt(0.8), 1e-12,
                   "M(gamma_crit) = 2*sqrt(0.8)");
    }
    const std::optional<double> gc65 = token_focusing(0.65, 0.0).gamma_crit;
    const std::optional<double> gc75 = token_focusing(0.75, 0.0).gamma_crit;
    if (gc65.has_value()) CHECK_NEAR(*gc65, 0.80, 1e-12, "gamma_crit = 0.80 at 65 %");
    if (gc75.has_value()) CHECK_NEAR(*gc75, 0.2 / 0.35, 1e-12, "gamma_crit = 0.571 at 75 %");
    CHECK_NEAR(token_focusing(0.60, 0.5).M, 1.581, 1e-3, "M(0.5) at 60 %");
    CHECK_NEAR(token_focusing(0.65, 0.5).M, 1.639, 1e-3, "M(0.5) at 65 %");
    CHECK_NEAR(token_focusing(0.75, 0.5).M, 1.742, 1e-3, "M(0.5) at 75 %");
    CHECK_STR(evaluate_focusing_claim(0.75, 2.5).reason, "EXCEEDS_1_90_CAP_2_5X_KILL",
              "2.5x focusing claim KILL");

    // Replay mix: R* = 1.4098 > equal 1.378 > corner 0.909, drift(0) = 3.0 pp.
    const ReplayMixResult opt = optimize_replay_mix(0.20);
    CHECK_NEAR(opt.R, 1.4098, 1e-4, "R* at prose 0.20");
    CHECK_NEAR(opt.coding, 0.363, 1e-3, "coding share");
    CHECK_NEAR(opt.lean_math, 0.255, 1e-3, "lean_math share");
    CHECK_NEAR(opt.tool_agentic, 0.182, 1e-3, "tool_agentic share");
    ReplayMixInput equal;
    equal.coding = 0.8 / 3.0;
    equal.lean_math = 0.8 / 3.0;
    equal.tool_agentic = 0.8 / 3.0;
    equal.prose = 0.20;
    const ReplayValidationResult equal_v = validate_replay_mix(equal);
    CHECK_NEAR(equal_v.R, 1.378, 1e-3, "equal split R = 1.378");
    CHECK(equal_v.R < opt.R, "optimal mix beats the equal split");
    ReplayMixInput corner;
    corner.coding = 0.8;
    corner.prose = 0.20;
    const ReplayValidationResult corner_v = validate_replay_mix(corner);
    CHECK_NEAR(corner_v.R, 0.909, 1e-3, "corner R = 0.909");
    CHECK(corner_v.R < equal_v.R, "equal split beats the coding corner");
    CHECK_STR(equal_v.verdict, "COND_GO", "equal split is feasible");
    ReplayMixInput no_prose = equal;
    no_prose.prose = 0.0;
    no_prose.coding = 0.4;
    no_prose.lean_math = 0.3;
    no_prose.tool_agentic = 0.3;
    CHECK_STR(validate_replay_mix(no_prose).reason, "NO_REPLAY_3PP_10X_DRIFT_CAP",
              "p=0 is a hard KILL");
    CHECK_NEAR(replay_drift_pp(0.0), 3.0, 1e-12, "drift(0) = 3.0 pp (10x cap)");
    CHECK_NEAR(replay_drift_pp(0.20), 0.30, 1e-12, "drift(0.20) = 0.30 pp");
    CHECK_NEAR(kReplayLambda, std::log(10.0) / 0.20, 1e-12, "lambda = ln(10)/0.2");

    // Spot vs OD: 2.00x wall per $, breakeven MTBF 329.25 s, 3 h MTBF GO.
    CHECK_NEAR(spot_breakeven_mtbf_s(), 329.25, 5e-2, "spot breakeven ~329.25 s");
    const SpotVsOdResult spot3h = spot_vs_od(3.0 * 3600.0);
    CHECK_NEAR(spot3h.effective_spot, 1.817, 1e-3, "spot effective 1.817x at 3 h");
    CHECK_NEAR(spot3h.effective_od, 0.954, 1e-3, "OD effective 0.954x at 3 h");
    CHECK_STR(spot3h.verdict, "GO", "spot beats OD at 3 h MTBF");
    CHECK_STR(spot_vs_od(300.0).verdict, "KILL", "OD beats spot at 300 s MTBF");
    const double breakeven = spot_breakeven_mtbf_s();
    CHECK(spot_vs_od(breakeven * 1.001).spot_beats_od, "spot wins just above the breakeven MTBF");
    CHECK(!spot_vs_od(breakeven * 0.999).spot_beats_od, "OD wins just below the breakeven MTBF");
    CHECK_STR(spot_vs_od(10800.0, 60.0).reason, "T_CKPT_ABOVE_45_S", "C > 45 s is a hard KILL");

    // ST06 ledger: 4.24 h x $4.29 = 8.48 h x $2.145 = $18.1896 <= $18.20.
    const St06LedgerResult ledger = evaluate_st06_ledger(st06_reference_ledger());
    CHECK_NEAR(ledger.od_cost, 18.1896, 1e-4, "OD cost $18.1896");
    CHECK_NEAR(ledger.spot_cost, 18.1896, 1e-4, "spot cost $18.1896");
    CHECK(ledger.spot_wall_multiple.has_value(), "spot wall multiple defined");
    if (ledger.spot_wall_multiple.has_value()) {
        CHECK_NEAR(*ledger.spot_wall_multiple, 2.0, 1e-9, "spot wall multiple exactly 2.00x");
    }
    CHECK(ledger.within_budget, "ledger inside the $18.20 budget");
    CHECK_STR(ledger.verdict, "GO", "ledger GO");

    // W139 roofline grid: 180 in 9/9, 200 in 6/9, 250 in 1/9.
    int hits180 = 0;
    int hits200 = 0;
    int hits250 = 0;
    double min_combined = 1e9;
    double max_combined = 0.0;
    for (double delta : kW139Deltas) {
        for (double f_dedup : kW139DedupShares) {
            W139RooflineInput cfg;
            cfg.delta = delta;
            cfg.f_dedup = f_dedup;
            const double combined = evaluate_w139_roofline(cfg).combined_agg_tok_s;
            min_combined = std::min(min_combined, combined);
            max_combined = std::max(max_combined, combined);
            if (combined >= 180.0) ++hits180;
            if (combined >= 200.0) ++hits200;
            if (combined >= 250.0) ++hits250;
        }
    }
    CHECK_EQ_I(hits180, 9, "180 tok/s in 9/9 grid points");
    CHECK_EQ_I(hits200, 6, "200 tok/s in 6/9 grid points");
    CHECK_EQ_I(hits250, 1, "250 tok/s in 1/9 grid points");
    CHECK_NEAR(min_combined, 181.5, 0.1, "grid min 181.5");
    CHECK_NEAR(max_combined, 268.9, 0.1, "grid max 268.9");
    CHECK_NEAR(w139_fallback_rate(kW139Calls, kW139Fallbacks) * 100.0, 40.91, 1e-2,
               "fallback rate 40.91 %");
    W139RooflineInput sustained;
    sustained.delta = 1.0;
    sustained.f_dedup = 0.20;
    sustained.claimed_agg_tok_s = 250.0;
    CHECK_STR(evaluate_w139_roofline(sustained).reason,
              "SUSTAINED_250_PLUS_ONLY_EXTREME_CORNER_KILL", "sustained 250 tok/s claim is a KILL");

    // PCIe x4 6.2 GB/s wire cap: 39.74 / 34.44 / 31.00 / 24.80 MB per token.
    CHECK_NEAR(pcie_wire_bytes_per_token(156.02) / 1e6, 39.74, 1e-2, "39.74 MB/tok @ 156");
    CHECK_NEAR(pcie_wire_bytes_per_token(180.0) / 1e6, 34.44, 1e-2, "34.44 MB/tok @ 180");
    CHECK_NEAR(pcie_wire_bytes_per_token(200.0) / 1e6, 31.00, 1e-2, "31.00 MB/tok @ 200");
    CHECK_NEAR(pcie_wire_bytes_per_token(250.0) / 1e6, 24.80, 1e-2, "24.80 MB/tok @ 250");
    CHECK_NEAR(kv_full_read_cap_tok_s(80000.0), 27.97, 5e-2, "80K full read caps at 27.97 tok/s");
    CHECK_NEAR(kv_full_read_cap_tok_s(200000.0), 11.19, 5e-2, "200K full read caps at 11.19 tok/s");
    CHECK_NEAR(prefix_load_link_fraction(418.0, 37.51, 200000.0) * 100.0, 1.66, 0.02,
               "prefix loads use 1.66 % of the link");

    // Fail-closed numerics: NaN/Inf/extreme inputs are rejected, never silently used.
    bool threw_inf = false;
    try {
        (void)softmax({1.0, std::numeric_limits<double>::infinity()});
    } catch (const InvalidInputError&) {
        threw_inf = true;
    }
    CHECK(threw_inf, "softmax rejects +Inf logits");
    bool threw_nan = false;
    try {
        (void)tail_mass_gate(32, std::numeric_limits<double>::quiet_NaN());
    } catch (const InvalidInputError&) {
        threw_nan = true;
    }
    CHECK(threw_nan, "tail_mass_gate rejects NaN");
    bool threw_empty = false;
    try {
        (void)softmax({});
    } catch (const InvalidInputError&) {
        threw_empty = true;
    }
    CHECK(threw_empty, "softmax rejects an empty vocabulary");
    bool threw_mult = false;
    try {
        (void)enforce_step_multiplier(3.0);
    } catch (const InvalidInputError&) {
        threw_mult = true;
    }
    CHECK(threw_mult, "enforce_step_multiplier rejects 3x");
}

// ---------------------------------------------------------------------------
// settings_registry.hpp: NEFON_W141_CONTRACT_22_GUARD exactly once, default "0".
// ---------------------------------------------------------------------------
void check_settings_registry(const std::string& path) {
    const std::string src = read_file(path);
    const std::string key = "NEFON_W141_CONTRACT_22_GUARD";
    std::size_t pos = 0;
    int count = 0;
    while (true) {
        pos = src.find(key, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += key.size();
    }
    CHECK_EQ_I(count, 1, "NEFON_W141_CONTRACT_22_GUARD appears exactly once");
    const std::string needle = "mk_bool(\"NEFON_W141_CONTRACT_22_GUARD\", \"0\"";
    CHECK(src.find(needle) != std::string::npos,
          "registry entry is a bool with default \"0\" (default OFF)");

    // The registry itself must stay duplicate-free for the whole table.
    const std::vector<hf::settings::Spec>& specs = hf::settings::registry();
    int duplicates = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        for (std::size_t j = i + 1; j < specs.size(); ++j) {
            if (std::string(specs[i].name) == std::string(specs[j].name)) ++duplicates;
        }
    }
    CHECK_EQ_I(duplicates, 0, "no duplicate NEFON_* names in the registry");
    CHECK(specs.size() > 100, "registry is non-trivial");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path = "/tmp/w141d_parity/w141_d_parity_vectors.json";
        std::string registry_path = "/home/hornung/AI/MegaSlot/nefon/include/settings_registry.hpp";
        if (argc >= 2) json_path = argv[1];
        if (argc >= 3) registry_path = argv[2];

        const std::string text = read_file(json_path);
        JParser parser(text);
        const JVal root = parser.parse_value();

        check_constants(root);
        check_contract_bounds();

        const JVal& cases = root.at("cases");
        for (const JVal& entry : cases.arr) {
            const std::string id = entry.get_str("id");
            const std::string fn = entry.get_str("fn");
            ++g_case_count;
            const Val got = run_case(fn, entry.at("input"));
            const Val want = from_json(entry.at("expect"));
            std::string why;
            ++g_checks;
            if (!compare(got, want, id, why)) {
                std::fprintf(stderr, "MISMATCH: %s\n", why.c_str());
                ++g_fail;
            }
        }

        const JVal& rejects = root.at("rejects");
        for (const JVal& entry : rejects.arr) {
            const std::string id = entry.get_str("id");
            const std::string fn = entry.get_str("fn");
            ++g_reject_count;
            bool threw = false;
            std::string other;
            try {
                (void)run_case(fn, entry.at("input"));
            } catch (const w141d::InvalidInputError&) {
                threw = true;
            } catch (const std::exception& e) {
                other = e.what();
            }
            ++g_checks;
            if (!threw) {
                std::fprintf(stderr, "MISMATCH: %s expected InvalidInputError%s%s\n", id.c_str(),
                             other.empty() ? "" : ", got: ", other.c_str());
                ++g_fail;
            }
        }

        check_settings_registry(registry_path);

        std::printf("W141-D CONTRACT_22 parity: %d cases, %d rejects, %d checks, %d FAIL\n",
                    g_case_count, g_reject_count, g_checks, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
