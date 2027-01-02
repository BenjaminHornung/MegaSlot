#include "nemochonk_w138_e_pro7_elastic_slab.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using hf::nemochonk::w138e::AdaptiveEffortRouterGuard;
using hf::nemochonk::w138e::CrossLayerMoEPrefetchGuard;
using hf::nemochonk::w138e::ErrorCode;
using hf::nemochonk::w138e::KvMode;
using hf::nemochonk::w138e::Pro7Elastic16GiBSlabPlanner;
using hf::nemochonk::w138e::SlabPlan;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define W138E_CHECK(cond) do { \
    if (!(cond)) { \
        std::ostringstream _oss; \
        _oss << __FILE__ << ":" << __LINE__ << ": CHECK failed: " << #cond; \
        throw TestFailure(_oss.str()); \
    } \
} while (false)

#define W138E_CHECK_EQ(a, b) do { \
    const auto _a = (a); \
    const auto _b = (b); \
    if (!(_a == _b)) { \
        std::ostringstream _oss; \
        _oss << __FILE__ << ":" << __LINE__ << ": CHECK_EQ failed: " << #a << " == " << #b \
             << " (" << _a << " vs " << _b << ")"; \
        throw TestFailure(_oss.str()); \
    } \
} while (false)

static std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static std::string run_cmd_capture(const std::string& cmd) {
    std::string full = cmd + " 2>&1";
    FILE* pipe = ::popen(full.c_str(), "r");
    if (!pipe) {
        throw TestFailure("popen failed for: " + cmd);
    }
    std::string out;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    const int rc = ::pclose(pipe);
    if (rc != 0) {
        std::ostringstream oss;
        oss << "command failed rc=" << rc << " cmd=" << cmd << "\noutput:\n" << out;
        throw TestFailure(oss.str());
    }
    return out;
}

static std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

static double parse_double_strict(const std::string& s) {
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno != 0) {
        throw TestFailure("bad double: " + s);
    }
    return v;
}

static std::uint64_t parse_u64_strict(const std::string& s) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno != 0) {
        throw TestFailure("bad u64: " + s);
    }
    return static_cast<std::uint64_t>(v);
}

static std::int64_t parse_i64_strict(const std::string& s) {
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno != 0) {
        throw TestFailure("bad i64: " + s);
    }
    return static_cast<std::int64_t>(v);
}

static bool parse_bool01(const std::string& s) {
    if (s == "1" || s == "True" || s == "true") return true;
    if (s == "0" || s == "False" || s == "false") return false;
    throw TestFailure("bad bool: " + s);
}

static bool nearly_equal(double a, double b, double eps = 1e-12) {
    const double diff = std::fabs(a - b);
    if (diff <= eps) return true;
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return diff <= eps * scale;
}

static std::string python_generator_script() {
    return R"PY(
import importlib.util, math, os, sys

# Load via importlib in /tmp/w138e_parity (CONTRACT_15 parity requirement).
p = '/tmp/w138e_parity/core_v8_pro7_16gib_elastic_slab_and_prefetch_guard.py'
if not os.path.exists(p):
    p = os.environ.get('W138E_PY_SOURCE_PATH', '')
spec = importlib.util.spec_from_file_location('w138e_parity_mod', p)
if spec is None or spec.loader is None:
    raise SystemExit('cannot load parity module: ' + p)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

def b(v):
    return '1' if bool(v) else '0'

def fnum(v):
    # Stable, high-precision decimal for exact float comparisons.
    return repr(float(v))

# Constants
consts = [
    ('PRO7_ARENA_MIB', m.PRO7_ARENA_MIB),
    ('PRO7_ARENA_BYTES', m.PRO7_ARENA_BYTES),
    ('PRO7_MIN_HEADROOM_MIB', m.PRO7_MIN_HEADROOM_MIB),
    ('PRO7_MIN_HEADROOM_BYTES', m.PRO7_MIN_HEADROOM_BYTES),
    ('P7_BD_DFLASH_MIB', m.P7_BD_DFLASH_MIB),
    ('VISION_FP8_MIB', m.VISION_FP8_MIB),
    ('AUDIO_Q8_MIB', m.AUDIO_Q8_MIB),
    ('OVERNIGHT_LORA_R8_MIB', m.OVERNIGHT_LORA_R8_MIB),
    ('FIXED_COPROCESSOR_MIB', m.FIXED_COPROCESSOR_MIB),
    ('FIXED_COPROCESSOR_BYTES', m.FIXED_COPROCESSOR_BYTES),
    ('AVAILABLE_KV_SLAB_MIB', m.AVAILABLE_KV_SLAB_MIB),
    ('AVAILABLE_KV_SLAB_BYTES', m.AVAILABLE_KV_SLAB_BYTES),
    ('LASTKV2L_BYTES_PER_TOKEN', m.LASTKV2L_BYTES_PER_TOKEN),
    ('FP8_K_INT4_V_BYTES_PER_TOKEN', m.FP8_K_INT4_V_BYTES_PER_TOKEN),
    ('FP16_BYTES_PER_TOKEN', m.FP16_BYTES_PER_TOKEN),
    ('MAX_KV_TOKENS_LASTKV2L', m.MAX_KV_TOKENS_LASTKV2L),
    ('MAX_KV_TOKENS_FP8', m.MAX_KV_TOKENS_FP8),
    ('MAX_KV_TOKENS_FP16', m.MAX_KV_TOKENS_FP16),
    ('PREDICTOR_BYTES', m.PREDICTOR_BYTES),
    ('PREDICTOR_MIB', m.PREDICTOR_MIB),
    ('RHO_CRIT_B1_K16', m.RHO_CRIT_B1_K16),
    ('PREFETCH_BYTES_PER_K', m.PREFETCH_BYTES_PER_K),
    ('B4_2048', m.B4_2048),
    ('B4_4096', m.B4_4096),
    ('AUROC_WINDOW_LOW', m.AUROC_WINDOW_LOW),
    ('AUROC_WINDOW_HIGH', m.AUROC_WINDOW_HIGH),
]
for name, val in consts:
    if isinstance(val, int):
        print('CONST_INT\t%s\t%d' % (name, val))
    else:
        print('CONST_FLOAT\t%s\t%s' % (name, fnum(val)))

planner = m.Pro7Elastic16GiBSlabPlanner()

# Slab plans (1M/2M/4M for all modes). strict=False to get KILL verdicts.
cases = [
    ('lastkv2l', 1_000_000),
    ('lastkv2l', 2_000_000),
    ('lastkv2l', 4_000_000),
    ('8l_fp8_k_int4_v', 1_000_000),
    ('8l_fp8_k_int4_v', 2_000_000),
    ('8l_fp8_k_int4_v', 4_000_000),
    ('8l_fp16', 1_000_000),
    ('8l_fp16', 2_000_000),
    ('8l_fp16', 4_000_000),
]
for mode, tokens in cases:
    pplan = planner.plan(mode, tokens, strict=False)
    print('PLAN\t%s\t%d\t%s\t%s\t%s\t%d\t%d\t%d\t%s\t%s\t%s\t%d\t%s' % (
        mode, tokens, pplan.verdict, b(pplan.headroom_ok), fnum(pplan.margin_mib),
        pplan.max_kv_tokens, pplan.bytes_per_token, pplan.kv_bytes,
        fnum(pplan.used_mib), fnum(pplan.free_mib), fnum(pplan.headroom_mib),
        pplan.xtx_vram_bytes, ''))

# Strict headroom breach cases (must raise Pro7HeadroomBreachedError).
for mode, tokens in [('8l_fp8_k_int4_v', 4_000_000), ('8l_fp16', 4_000_000)]:
    err = ''
    try:
        planner.plan(mode, tokens, strict=True)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('PLAN_STRICT_ERROR\t%s\t%d\t%s' % (mode, tokens, err))

# XTX zero-VRAM hard-kill: constructor nonzero and plan arg nonzero.
for label, fn in [
    ('ctor_1', lambda: m.Pro7Elastic16GiBSlabPlanner(1)),
    ('ctor_neg1', lambda: m.Pro7Elastic16GiBSlabPlanner(-1)),
    ('ctor_2', lambda: m.Pro7Elastic16GiBSlabPlanner(2)),
]:
    err = ''
    try:
        fn()
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('XTX_CTOR_ERROR\t%s\t%s' % (label, err))

# plan() with xtx_vram_bytes != 0
for xtx in [1, 2, 1024, -1]:
    err = ''
    try:
        planner.plan('lastkv2l', 1_000_000, xtx_vram_bytes=xtx, strict=False)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('XTX_PLAN_ERROR\t%d\t%s' % (xtx, err))

# Cross-layer prefetch guard.
g = m.CrossLayerMoEPrefetchGuard()
prefetch_cases = [
    (1, 16, 0.8),
    (1, 16, m.RHO_CRIT_B1_K16),          # boundary (allowed)
    (1, 16, 0.6926425754),               # just below
    (1, 16, 0.55),
    (1, 16, 0.0),
    (1, 16, 1.0),
    (4, 16, 0.8),
    (2, 16, 0.8),
    (1, 8, 0.8),
    (1, 32, 0.8),
    (1, 15, 0.8),
    (1, 17, 0.8),
    (4, 16, 1.0),
]
for bs, k, rho in prefetch_cases:
    d = g.check(bs, k, rho, strict=False)
    print('PREFETCH\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%s\t' % (
        bs, k, fnum(rho), b(d.allowed), d.verdict,
        d.predictor_bytes, d.prefetch_bytes, fnum(d.rho_crit)))

# Strict prefetch errors for invalid/NaN/Inf
for label, bs, k, rho in [
    ('nan', 1, 16, float('nan')),
    ('inf', 1, 16, float('inf')),
    ('ninf', 1, 16, float('-inf')),
]:
    err = ''
    try:
        g.check(bs, k, rho, strict=True)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('PREFETCH_ERROR\t%s\t%s' % (label, err))

# Also non-strict NaN/Inf should fail closed.
for label, bs, k, rho in [
    ('nan_ns', 1, 16, float('nan')),
    ('inf_ns', 1, 16, float('inf')),
    ('ninf_ns', 1, 16, float('-inf')),
]:
    err = ''
    try:
        g.check(bs, k, rho, strict=False)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('PREFETCH_ERROR\t%s\t%s' % (label, err))

# Effort router guard.
er = m.AdaptiveEffortRouterGuard()
effort_cases = [
    (2048, 0.65),
    (2048, 0.75),
    (2048, 0.5612750738980084),  # just inside low
    (2048, 0.7742510027509461),  # just inside high
    (2048, m.AUROC_WINDOW_LOW),  # boundary (excluded)
    (2048, m.AUROC_WINDOW_HIGH), # boundary (excluded)
    (2048, 0.0),
    (2048, 1.0),
    (2048, 0.55),
    (2048, 0.85),
    (2048, 0.92),
    (4096, 0.65),
    (4096, 0.75),
    (1, 0.65),
    (1024, 0.65),
    (2047, 0.65),
    (2049, 0.65),
]
for b4, auroc in effort_cases:
    d = er.check(b4, auroc, strict=False)
    print('EFFORT\t%d\t%s\t%s\t%s\t%s\t%s' % (
        b4, fnum(auroc), b(d.allowed), d.verdict, fnum(d.window_low), fnum(d.window_high)))

# Strict effort errors for NaN/Inf
for label, b4, auroc in [
    ('nan', 2048, float('nan')),
    ('inf', 2048, float('inf')),
    ('ninf', 2048, float('-inf')),
]:
    err = ''
    try:
        er.check(b4, auroc, strict=True)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('EFFORT_ERROR\t%s\t%s' % (label, err))
for label, b4, auroc in [
    ('nan_ns', 2048, float('nan')),
    ('inf_ns', 2048, float('inf')),
    ('ninf_ns', 2048, float('-inf')),
]:
    err = ''
    try:
        er.check(b4, auroc, strict=False)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('EFFORT_ERROR\t%s\t%s' % (label, err))

# Boundary strict kill for exact boundaries
for label, b4, auroc in [
    ('low_boundary', 2048, m.AUROC_WINDOW_LOW),
    ('high_boundary', 2048, m.AUROC_WINDOW_HIGH),
    ('b4_4096', 4096, 0.65),
]:
    err = ''
    try:
        er.check(b4, auroc, strict=True)
        err = 'NO_ERROR'
    except Exception as e:
        err = type(e).__name__
    print('EFFORT_STRICT_ERROR\t%s\t%s' % (label, err))
)PY";
}

struct PyVectors {
    struct PlanRow {
        std::string mode;
        std::uint64_t tokens{0};
        std::string verdict;
        bool headroom_ok{false};
        double margin_mib{0.0};
        std::uint64_t max_kv_tokens{0};
        std::uint64_t bytes_per_token{0};
        std::uint64_t kv_bytes{0};
        double used_mib{0.0};
        double free_mib{0.0};
        double headroom_mib{0.0};
        std::uint64_t xtx_vram_bytes{0};
    };
    struct PrefetchRow {
        std::uint64_t batch_size{0};
        std::uint64_t k{0};
        double rho_inter{0.0};
        bool allowed{false};
        std::string verdict;
        std::uint64_t predictor_bytes{0};
        std::uint64_t prefetch_bytes{0};
        double rho_crit{0.0};
    };
    struct EffortRow {
        std::uint64_t b4_tokens{0};
        double auroc{0.0};
        bool allowed{false};
        std::string verdict;
        double window_low{0.0};
        double window_high{0.0};
    };

    std::vector<std::pair<std::string, std::int64_t>> const_ints;
    std::vector<std::pair<std::string, double>> const_floats;
    std::vector<PlanRow> plans;
    std::vector<std::pair<std::string, std::string>> plan_strict_errors; // mode|tokens -> err
    std::vector<std::pair<std::string, std::string>> xtx_ctor_errors;
    std::vector<std::pair<std::int64_t, std::string>> xtx_plan_errors;
    std::vector<PrefetchRow> prefetch;
    std::vector<std::pair<std::string, std::string>> prefetch_errors;
    std::vector<EffortRow> effort;
    std::vector<std::pair<std::string, std::string>> effort_errors;
    std::vector<std::pair<std::string, std::string>> effort_strict_errors;
};

static PyVectors parse_vectors(const std::string& text) {
    PyVectors v;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto cols = split_tabs(line);
        if (cols.empty()) continue;
        const std::string& tag = cols[0];
        if (tag == "CONST_INT") {
            W138E_CHECK(cols.size() == 3);
            v.const_ints.emplace_back(cols[1], parse_i64_strict(cols[2]));
        } else if (tag == "CONST_FLOAT") {
            W138E_CHECK(cols.size() == 3);
            v.const_floats.emplace_back(cols[1], parse_double_strict(cols[2]));
        } else if (tag == "PLAN") {
            W138E_CHECK(cols.size() == 14);
            PyVectors::PlanRow r;
            r.mode = cols[1];
            r.tokens = parse_u64_strict(cols[2]);
            r.verdict = cols[3];
            r.headroom_ok = parse_bool01(cols[4]);
            r.margin_mib = parse_double_strict(cols[5]);
            r.max_kv_tokens = parse_u64_strict(cols[6]);
            r.bytes_per_token = parse_u64_strict(cols[7]);
            r.kv_bytes = parse_u64_strict(cols[8]);
            r.used_mib = parse_double_strict(cols[9]);
            r.free_mib = parse_double_strict(cols[10]);
            r.headroom_mib = parse_double_strict(cols[11]);
            r.xtx_vram_bytes = parse_u64_strict(cols[12]);
            v.plans.push_back(r);
        } else if (tag == "PLAN_STRICT_ERROR") {
            W138E_CHECK(cols.size() == 4);
            v.plan_strict_errors.emplace_back(cols[1] + "|" + cols[2], cols[3]);
        } else if (tag == "XTX_CTOR_ERROR") {
            W138E_CHECK(cols.size() == 3);
            v.xtx_ctor_errors.emplace_back(cols[1], cols[2]);
        } else if (tag == "XTX_PLAN_ERROR") {
            W138E_CHECK(cols.size() == 3);
            v.xtx_plan_errors.emplace_back(parse_i64_strict(cols[1]), cols[2]);
        } else if (tag == "PREFETCH") {
            W138E_CHECK(cols.size() == 10);
            PyVectors::PrefetchRow r;
            r.batch_size = parse_u64_strict(cols[1]);
            r.k = parse_u64_strict(cols[2]);
            r.rho_inter = parse_double_strict(cols[3]);
            r.allowed = parse_bool01(cols[4]);
            r.verdict = cols[5];
            r.predictor_bytes = parse_u64_strict(cols[6]);
            r.prefetch_bytes = parse_u64_strict(cols[7]);
            r.rho_crit = parse_double_strict(cols[8]);
            v.prefetch.push_back(r);
        } else if (tag == "PREFETCH_ERROR") {
            W138E_CHECK(cols.size() == 3);
            v.prefetch_errors.emplace_back(cols[1], cols[2]);
        } else if (tag == "EFFORT") {
            W138E_CHECK(cols.size() == 7);
            PyVectors::EffortRow r;
            r.b4_tokens = parse_u64_strict(cols[1]);
            r.auroc = parse_double_strict(cols[2]);
            r.allowed = parse_bool01(cols[3]);
            r.verdict = cols[4];
            r.window_low = parse_double_strict(cols[5]);
            r.window_high = parse_double_strict(cols[6]);
            v.effort.push_back(r);
        } else if (tag == "EFFORT_ERROR") {
            W138E_CHECK(cols.size() == 3);
            v.effort_errors.emplace_back(cols[1], cols[2]);
        } else if (tag == "EFFORT_STRICT_ERROR") {
            W138E_CHECK(cols.size() == 3);
            v.effort_strict_errors.emplace_back(cols[1], cols[2]);
        } else {
            throw TestFailure("unknown parity line tag: " + tag + " line=" + line);
        }
    }
    return v;
}

static KvMode parse_mode(const std::string& mode) {
    if (mode == "lastkv2l") return KvMode::LastKv2L;
    if (mode == "8l_fp8_k_int4_v") return KvMode::Fp8KInt4V;
    if (mode == "8l_fp16") return KvMode::Fp16;
    throw TestFailure("unknown mode: " + mode);
}

static void check_constants(const PyVectors& v, int& mismatches) {
    auto get_int = [&](const std::string& name) -> std::int64_t {
        for (const auto& kv : v.const_ints) {
            if (kv.first == name) return kv.second;
        }
        throw TestFailure("missing python const int: " + name);
    };
    auto get_float = [&](const std::string& name) -> double {
        for (const auto& kv : v.const_floats) {
            if (kv.first == name) return kv.second;
        }
        throw TestFailure("missing python const float: " + name);
    };

    struct ICheck { std::string name; std::int64_t cpp; };
    struct FCheck { std::string name; double cpp; };
    const std::vector<ICheck> ints = {
        {"PRO7_ARENA_BYTES", static_cast<std::int64_t>(hf::nemochonk::w138e::kPro7ArenaBytes)},
        {"PRO7_MIN_HEADROOM_BYTES", static_cast<std::int64_t>(hf::nemochonk::w138e::kPro7MinHeadroomBytes)},
        {"FIXED_COPROCESSOR_BYTES", static_cast<std::int64_t>(hf::nemochonk::w138e::kFixedCoprocessorBytes)},
        {"AVAILABLE_KV_SLAB_BYTES", static_cast<std::int64_t>(hf::nemochonk::w138e::kAvailableKvSlabBytes)},
        {"LASTKV2L_BYTES_PER_TOKEN", static_cast<std::int64_t>(hf::nemochonk::w138e::kLastKv2LBytesPerToken)},
        {"FP8_K_INT4_V_BYTES_PER_TOKEN", static_cast<std::int64_t>(hf::nemochonk::w138e::kFp8KInt4VBytesPerToken)},
        {"FP16_BYTES_PER_TOKEN", static_cast<std::int64_t>(hf::nemochonk::w138e::kFp16BytesPerToken)},
        {"MAX_KV_TOKENS_LASTKV2L", static_cast<std::int64_t>(hf::nemochonk::w138e::kMaxKvTokensLastKv2L)},
        {"MAX_KV_TOKENS_FP8", static_cast<std::int64_t>(hf::nemochonk::w138e::kMaxKvTokensFp8)},
        {"MAX_KV_TOKENS_FP16", static_cast<std::int64_t>(hf::nemochonk::w138e::kMaxKvTokensFp16)},
        {"PREDICTOR_BYTES", static_cast<std::int64_t>(hf::nemochonk::w138e::kPredictorBytes)},
        {"PREFETCH_BYTES_PER_K", static_cast<std::int64_t>(hf::nemochonk::w138e::kPrefetchBytesPerK)},
        {"B4_2048", static_cast<std::int64_t>(hf::nemochonk::w138e::kB4_2048)},
        {"B4_4096", static_cast<std::int64_t>(hf::nemochonk::w138e::kB4_4096)},
    };
    const std::vector<FCheck> floats = {
        {"PRO7_ARENA_MIB", hf::nemochonk::w138e::kPro7ArenaMiB},
        {"PRO7_MIN_HEADROOM_MIB", hf::nemochonk::w138e::kPro7MinHeadroomMiB},
        {"P7_BD_DFLASH_MIB", hf::nemochonk::w138e::kP7BdDflashMiB},
        {"VISION_FP8_MIB", hf::nemochonk::w138e::kVisionFp8MiB},
        {"AUDIO_Q8_MIB", hf::nemochonk::w138e::kAudioQ8MiB},
        {"OVERNIGHT_LORA_R8_MIB", hf::nemochonk::w138e::kOvernightLoraR8MiB},
        {"FIXED_COPROCESSOR_MIB", hf::nemochonk::w138e::kFixedCoprocessorMiB},
        {"AVAILABLE_KV_SLAB_MIB", hf::nemochonk::w138e::kAvailableKvSlabMiB},
        {"PREDICTOR_MIB", hf::nemochonk::w138e::kPredictorMiB},
        {"RHO_CRIT_B1_K16", hf::nemochonk::w138e::kRhoCritB1K16},
        {"AUROC_WINDOW_LOW", hf::nemochonk::w138e::kAurocWindowLow},
        {"AUROC_WINDOW_HIGH", hf::nemochonk::w138e::kAurocWindowHigh},
    };

    for (const auto& c : ints) {
        const std::int64_t py = get_int(c.name);
        if (py != c.cpp) {
            std::cerr << "MISMATCH const " << c.name << " py=" << py << " cpp=" << c.cpp << "\n";
            ++mismatches;
        }
    }
    for (const auto& c : floats) {
        const double py = get_float(c.name);
        if (!nearly_equal(py, c.cpp)) {
            std::cerr << "MISMATCH const " << c.name << " py=" << py << " cpp=" << c.cpp << "\n";
            ++mismatches;
        }
    }
}

static void check_plans(const PyVectors& v, int& mismatches) {
    const Pro7Elastic16GiBSlabPlanner planner;

    for (const auto& row : v.plans) {
        const KvMode mode = parse_mode(row.mode);
        const SlabPlan p = planner.plan(mode, row.tokens, /*xtx_vram_bytes=*/0, /*strict=*/false);

        auto bad = [&](const char* field, const std::string& msg) {
            std::cerr << "MISMATCH plan " << row.mode << " tokens=" << row.tokens
                      << " field=" << field << " " << msg << "\n";
            ++mismatches;
        };

        if (std::string(hf::nemochonk::w138e::kv_mode_name(mode)) != row.mode) {
            bad("mode_name", "cpp=" + std::string(hf::nemochonk::w138e::kv_mode_name(mode)) + " py=" + row.mode);
        }
        if (p.tokens != row.tokens) bad("tokens", "cpp!=py");
        if (p.max_kv_tokens != row.max_kv_tokens) bad("max_kv_tokens", "cpp=" + std::to_string(p.max_kv_tokens) + " py=" + std::to_string(row.max_kv_tokens));
        if (p.bytes_per_token != row.bytes_per_token) bad("bytes_per_token", "cpp=" + std::to_string(p.bytes_per_token) + " py=" + std::to_string(row.bytes_per_token));
        if (p.kv_bytes != row.kv_bytes) bad("kv_bytes", "cpp=" + std::to_string(p.kv_bytes) + " py=" + std::to_string(row.kv_bytes));
        if (!nearly_equal(p.used_mib, row.used_mib)) bad("used_mib", "cpp=" + std::to_string(p.used_mib) + " py=" + std::to_string(row.used_mib));
        if (!nearly_equal(p.free_mib, row.free_mib)) bad("free_mib", "cpp=" + std::to_string(p.free_mib) + " py=" + std::to_string(row.free_mib));
        if (!nearly_equal(p.headroom_mib, row.headroom_mib)) bad("headroom_mib", "cpp=" + std::to_string(p.headroom_mib) + " py=" + std::to_string(row.headroom_mib));
        if (!nearly_equal(p.margin_mib, row.margin_mib)) bad("margin_mib", "cpp=" + std::to_string(p.margin_mib) + " py=" + std::to_string(row.margin_mib));
        if (p.headroom_ok != row.headroom_ok) bad("headroom_ok", std::string("cpp=") + (p.headroom_ok?"1":"0") + " py=" + (row.headroom_ok?"1":"0"));
        const std::string cpp_verdict = p.go ? "GO" : "KILL";
        if (cpp_verdict != row.verdict) bad("verdict", "cpp=" + cpp_verdict + " py=" + row.verdict);
        if (p.xtx_vram_bytes != row.xtx_vram_bytes) bad("xtx_vram_bytes", "cpp=" + std::to_string(p.xtx_vram_bytes) + " py=" + std::to_string(row.xtx_vram_bytes));
        // Error code consistency
        if (p.go && p.error != ErrorCode::Ok) bad("error_go", "GO plan must have Ok error");
        if (!p.go && p.error != ErrorCode::HeadroomBreached) bad("error_kill", "KILL plan must have HeadroomBreached error");
    }

    // Explicit task-called-out verdicts.
    struct Expect { const char* mode; std::uint64_t tokens; bool go; };
    const Expect expected[] = {
        {"lastkv2l", 1000000, true},
        {"lastkv2l", 2000000, true},
        {"lastkv2l", 4000000, true},
        {"8l_fp8_k_int4_v", 1000000, true},
        {"8l_fp8_k_int4_v", 2000000, true},
        {"8l_fp8_k_int4_v", 4000000, false},
        {"8l_fp16", 1000000, true},
        {"8l_fp16", 2000000, true},
        {"8l_fp16", 4000000, false},
    };
    for (const auto& e : expected) {
        const SlabPlan p = planner.plan(parse_mode(e.mode), e.tokens, 0, false);
        if (p.go != e.go) {
            std::cerr << "MISMATCH expected verdict " << e.mode << "@" << e.tokens
                      << " expected=" << (e.go ? "GO" : "KILL") << " got=" << (p.go ? "GO" : "KILL") << "\n";
            ++mismatches;
        }
    }

    // Task-mentioned 2M fp16 margin: +24.148438 MiB.
    {
        const SlabPlan p = planner.plan(KvMode::Fp16, 2000000, 0, false);
        if (!p.go) { std::cerr << "MISMATCH fp16@2M should be GO\n"; ++mismatches; }
        if (!nearly_equal(p.margin_mib, 24.1484375, 1e-9)) {
            std::cerr << "MISMATCH fp16@2M margin_mib expected 24.1484375 got " << p.margin_mib << "\n";
            ++mismatches;
        }
    }
}

static void check_xtx_and_strict(const PyVectors& v, int& mismatches) {
    const Pro7Elastic16GiBSlabPlanner planner;

    // Python strict plan errors (headroom breach) must match.
    for (const auto& kv : v.plan_strict_errors) {
        // key: mode|tokens
        const auto sep = kv.first.find('|');
        W138E_CHECK(sep != std::string::npos);
        const std::string mode = kv.first.substr(0, sep);
        const std::uint64_t tokens = parse_u64_strict(kv.first.substr(sep + 1));
        const std::string& py_err = kv.second;
        // Python raises Pro7HeadroomBreachedError
        if (py_err != "Pro7HeadroomBreachedError") {
            std::cerr << "MISMATCH expected python Pro7HeadroomBreachedError for " << kv.first << " got " << py_err << "\n";
            ++mismatches;
        }
        // C++: strict plan returns headroom-breached error and go=false.
        const SlabPlan p = planner.plan(parse_mode(mode), tokens, 0, /*strict=*/true);
        if (p.go != false || p.error != ErrorCode::HeadroomBreached) {
            std::cerr << "MISMATCH C++ strict headroom breach for " << kv.first
                      << " go=" << p.go << " err=" << static_cast<int>(p.error) << "\n";
            ++mismatches;
        }
    }

    // XTX ctor nonzero -> python raises XTXZeroVramViolationError; C++ must fail closed.
    for (const auto& kv : v.xtx_ctor_errors) {
        const std::string& label = kv.first;
        const std::string& py_err = kv.second;
        if (py_err != "XTXZeroVramViolationError") {
            std::cerr << "MISMATCH expected python XTXZeroVramViolationError for " << label << " got " << py_err << "\n";
            ++mismatches;
        }
        std::int64_t xtx_val = 0;
        if (label == "ctor_1") xtx_val = 1;
        else if (label == "ctor_neg1") xtx_val = -1;
        else if (label == "ctor_2") xtx_val = 2;
        else throw TestFailure("unknown xtx ctor label: " + label);

        // C++ ctor stores fail-closed error (no throw; but must not accept nonzero).
        // For negative values, uint64_t conversion would be a large value - but our ctor takes uint64_t.
        // The python rejects -1 as not-plain-int-range? Actually python _require_plain_int accepts -1 but then
        // checks "if value != 0: raise XTXZeroVramViolationError" - so -1 is also a violation.
        // In C++, passing -1 to uint64_t is not the same; but the C++ API takes uint64_t so nonzero is the key.
        // We'll test the positive cases directly and also test a large/negative-mapped case via plan().
        if (xtx_val > 0) {
            const Pro7Elastic16GiBSlabPlanner bad_planner(static_cast<std::uint64_t>(xtx_val));
            const SlabPlan p = bad_planner.plan(KvMode::LastKv2L, 1000000, 0, false);
            if (p.error != ErrorCode::XtxZeroVramViolation || p.go != false) {
                std::cerr << "MISMATCH C++ xtx ctor nonzero fail-closed for " << label << "\n";
                ++mismatches;
            }
        } else {
            // Negative: python treats as violation (nonzero). C++ ctor takes uint64_t so we can't pass -1.
            // The plan() path covers negative via xtx_vram_bytes argument? No, also uint64_t.
            // This is a type-level difference; the invariant is "xtx_vram_bytes == 0".
            // We verify the equivalent: any nonzero uint64_t fails closed.
            const Pro7Elastic16GiBSlabPlanner bad_planner(static_cast<std::uint64_t>(1));
            const SlabPlan p = bad_planner.plan(KvMode::LastKv2L, 1000000, 0, false);
            if (p.error != ErrorCode::XtxZeroVramViolation) {
                std::cerr << "MISMATCH C++ xtx ctor negative-equivalent fail-closed for " << label << "\n";
                ++mismatches;
            }
        }
    }

    // xtx_vram_bytes != 0 passed to plan() must fail closed.
    for (const auto& kv : v.xtx_plan_errors) {
        const std::int64_t xtx = kv.first;
        const std::string& py_err = kv.second;
        if (py_err != "XTXZeroVramViolationError") {
            std::cerr << "MISMATCH expected python XTXZeroVramViolationError for plan xtx=" << xtx << " got " << py_err << "\n";
            ++mismatches;
        }
        if (xtx > 0) {
            const SlabPlan p = planner.plan(KvMode::LastKv2L, 1000000, static_cast<std::uint64_t>(xtx), false);
            if (p.error != ErrorCode::XtxZeroVramViolation || p.go != false) {
                std::cerr << "MISMATCH C++ plan xtx_vram_bytes nonzero fail-closed xtx=" << xtx << "\n";
                ++mismatches;
            }
        } else {
            // negative in python is caught as "!=0" -> violation. In C++ uint64_t can't represent -1.
            // The invariant is any nonzero value fails closed; uint64_t enforces non-negative at type level.
            // Verify a representative nonzero value.
            const SlabPlan p = planner.plan(KvMode::LastKv2L, 1000000, 1, false);
            if (p.error != ErrorCode::XtxZeroVramViolation) {
                std::cerr << "MISMATCH C++ plan xtx negative-equivalent fail-closed\n";
                ++mismatches;
            }
        }
    }

    // Also explicit check: xtx_vram_bytes == 0 is OK.
    {
        const SlabPlan p = planner.plan(KvMode::LastKv2L, 1000000, 0, false);
        if (p.error == ErrorCode::XtxZeroVramViolation) {
            std::cerr << "MISMATCH xtx_vram_bytes==0 should not violate\n";
            ++mismatches;
        }
    }
}

static void check_prefetch(const PyVectors& v, int& mismatches) {
    for (const auto& row : v.prefetch) {
        const auto d = CrossLayerMoEPrefetchGuard::check(row.batch_size, row.k, row.rho_inter, /*strict=*/false);
        auto bad = [&](const char* field, const std::string& msg) {
            std::cerr << "MISMATCH prefetch B=" << row.batch_size << " k=" << row.k << " rho=" << row.rho_inter
                      << " field=" << field << " " << msg << "\n";
            ++mismatches;
        };
        if (d.allowed != row.allowed) bad("allowed", std::string("cpp=") + (d.allowed?"1":"0") + " py=" + (row.allowed?"1":"0"));
        const std::string cpp_verdict = d.cond_go ? "COND_GO" : "KILL";
        if (cpp_verdict != row.verdict) bad("verdict", "cpp=" + cpp_verdict + " py=" + row.verdict);
        if (d.predictor_bytes != row.predictor_bytes) bad("predictor_bytes", "cpp=" + std::to_string(d.predictor_bytes) + " py=" + std::to_string(row.predictor_bytes));
        if (d.prefetch_bytes != row.prefetch_bytes) bad("prefetch_bytes", "cpp=" + std::to_string(d.prefetch_bytes) + " py=" + std::to_string(row.prefetch_bytes));
        if (!nearly_equal(d.rho_crit, row.rho_crit)) bad("rho_crit", "cpp=" + std::to_string(d.rho_crit) + " py=" + std::to_string(row.rho_crit));
        if (d.allowed && d.error != ErrorCode::Ok) bad("error_allowed", "allowed must be Ok");
        if (!d.allowed && d.error == ErrorCode::Ok) bad("error_killed", "killed must not be Ok");
    }

    // NaN/Inf must be hard-killed (fail-closed). Python raises InvalidInputError.
    for (const auto& kv : v.prefetch_errors) {
        if (kv.second != "InvalidInputError") {
            std::cerr << "MISMATCH expected python InvalidInputError for prefetch " << kv.first << " got " << kv.second << "\n";
            ++mismatches;
        }
        double rho = 0.0;
        if (kv.first == "nan" || kv.first == "nan_ns") rho = std::numeric_limits<double>::quiet_NaN();
        else if (kv.first == "inf" || kv.first == "inf_ns") rho = std::numeric_limits<double>::infinity();
        else if (kv.first == "ninf" || kv.first == "ninf_ns") rho = -std::numeric_limits<double>::infinity();
        else throw TestFailure("unknown prefetch error label: " + kv.first);

        const auto d = CrossLayerMoEPrefetchGuard::check(1, 16, rho, /*strict=*/true);
        if (d.allowed || d.cond_go || d.error != ErrorCode::InvalidInput) {
            std::cerr << "MISMATCH C++ prefetch NaN/Inf fail-closed for " << kv.first
                      << " allowed=" << d.allowed << " err=" << static_cast<int>(d.error) << "\n";
            ++mismatches;
        }
    }

    // Explicit task contract: CondGo ONLY for B==1 && k==16 && rho >= 0.6926425755
    {
        const auto ok = CrossLayerMoEPrefetchGuard::check(1, 16, 0.6926425755, false);
        if (!ok.allowed || !ok.cond_go) { std::cerr << "MISMATCH prefetch threshold should allow\n"; ++mismatches; }
        const auto bad = CrossLayerMoEPrefetchGuard::check(1, 16, 0.6926425754, false);
        if (bad.allowed) { std::cerr << "MISMATCH prefetch below threshold should kill\n"; ++mismatches; }
        const auto b4 = CrossLayerMoEPrefetchGuard::check(4, 16, 0.8, false);
        if (b4.allowed) { std::cerr << "MISMATCH prefetch B>1 should kill\n"; ++mismatches; }
        const auto k8 = CrossLayerMoEPrefetchGuard::check(1, 8, 0.8, false);
        if (k8.allowed) { std::cerr << "MISMATCH prefetch k!=16 should kill\n"; ++mismatches; }
    }
}

static void check_effort(const PyVectors& v, int& mismatches) {
    for (const auto& row : v.effort) {
        const auto d = AdaptiveEffortRouterGuard::check(row.b4_tokens, row.auroc, /*strict=*/false);
        auto bad = [&](const char* field, const std::string& msg) {
            std::cerr << "MISMATCH effort B4=" << row.b4_tokens << " auroc=" << row.auroc
                      << " field=" << field << " " << msg << "\n";
            ++mismatches;
        };
        if (d.allowed != row.allowed) bad("allowed", std::string("cpp=") + (d.allowed?"1":"0") + " py=" + (row.allowed?"1":"0"));
        const std::string cpp_verdict = d.cond_go ? "COND_GO" : "KILL";
        if (cpp_verdict != row.verdict) bad("verdict", "cpp=" + cpp_verdict + " py=" + row.verdict);
        if (!nearly_equal(d.window_low, row.window_low)) bad("window_low", "cpp=" + std::to_string(d.window_low) + " py=" + std::to_string(row.window_low));
        if (!nearly_equal(d.window_high, row.window_high)) bad("window_high", "cpp=" + std::to_string(d.window_high) + " py=" + std::to_string(row.window_high));
        if (d.allowed && d.error != ErrorCode::Ok) bad("error_allowed", "allowed must be Ok");
        if (!d.allowed && d.error == ErrorCode::Ok) bad("error_killed", "killed must not be Ok");
    }

    // NaN/Inf must be hard-killed (fail-closed). Python raises InvalidInputError.
    for (const auto& kv : v.effort_errors) {
        if (kv.second != "InvalidInputError") {
            std::cerr << "MISMATCH expected python InvalidInputError for effort " << kv.first << " got " << kv.second << "\n";
            ++mismatches;
        }
        double auroc = 0.0;
        if (kv.first == "nan" || kv.first == "nan_ns") auroc = std::numeric_limits<double>::quiet_NaN();
        else if (kv.first == "inf" || kv.first == "inf_ns") auroc = std::numeric_limits<double>::infinity();
        else if (kv.first == "ninf" || kv.first == "ninf_ns") auroc = -std::numeric_limits<double>::infinity();
        else throw TestFailure("unknown effort error label: " + kv.first);

        const auto d = AdaptiveEffortRouterGuard::check(2048, auroc, /*strict=*/true);
        if (d.allowed || d.cond_go || d.error != ErrorCode::InvalidInput) {
            std::cerr << "MISMATCH C++ effort NaN/Inf fail-closed for " << kv.first
                      << " allowed=" << d.allowed << " err=" << static_cast<int>(d.error) << "\n";
            ++mismatches;
        }
    }

    // Strict boundary kills (python raises EffortRouterKilledError).
    for (const auto& kv : v.effort_strict_errors) {
        if (kv.second != "EffortRouterKilledError") {
            std::cerr << "MISMATCH expected python EffortRouterKilledError for effort " << kv.first << " got " << kv.second << "\n";
            ++mismatches;
        }
    }

    // Explicit task contract boundaries.
    {
        const auto low = AdaptiveEffortRouterGuard::check(2048, 0.5612750738980083, false);
        if (low.allowed) { std::cerr << "MISMATCH low boundary must be excluded\n"; ++mismatches; }
        const auto high = AdaptiveEffortRouterGuard::check(2048, 0.7742510027509462, false);
        if (high.allowed) { std::cerr << "MISMATCH high boundary must be excluded\n"; ++mismatches; }
        const auto inside_low = AdaptiveEffortRouterGuard::check(2048, std::nextafter(0.5612750738980083, 1.0), false);
        if (!inside_low.allowed) { std::cerr << "MISMATCH just-inside low boundary should allow\n"; ++mismatches; }
        const auto inside_high = AdaptiveEffortRouterGuard::check(2048, std::nextafter(0.7742510027509462, 0.0), false);
        if (!inside_high.allowed) { std::cerr << "MISMATCH just-inside high boundary should allow\n"; ++mismatches; }
        const auto b4096 = AdaptiveEffortRouterGuard::check(4096, 0.65, false);
        if (b4096.allowed) { std::cerr << "MISMATCH B4=4096 must hard-kill\n"; ++mismatches; }
        const auto b2047 = AdaptiveEffortRouterGuard::check(2047, 0.65, false);
        if (b2047.allowed) { std::cerr << "MISMATCH B4!=2048 must hard-kill\n"; ++mismatches; }
    }
}

static std::size_t count_occurrences(const std::string& haystack, const std::string& needle) {
    std::size_t count = 0;
    std::size_t pos = 0;
    while (true) {
        pos = haystack.find(needle, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += needle.size();
    }
    return count;
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw TestFailure("cannot read file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void check_settings_registry_uniqueness(int& mismatches) {
#ifndef W138E_SETTINGS_REGISTRY_PATH
    throw TestFailure("W138E_SETTINGS_REGISTRY_PATH not defined");
#else
    const std::string path = W138E_SETTINGS_REGISTRY_PATH;
    const std::string text = read_file(path);
    const std::string needle = "\"NEFON_PRO7_ELASTIC_SLAB_PLANNER\"";
    const std::size_t n = count_occurrences(text, needle);
    // It should appear exactly once (the mk_bool registration line).
    if (n != 1) {
        std::cerr << "MISMATCH settings registry uniqueness: expected 1 occurrence of "
                  << needle << " got " << n << " in " << path << "\n";
        ++mismatches;
    } else {
        std::cout << "SETTINGS_UNIQUENESS\tNEFON_PRO7_ELASTIC_SLAB_PLANNER\toccurrences=1\tduplicates=0\n";
    }
#endif
}

static void ensure_parity_module_in_tmp() {
    // The task requires generating vectors via importlib in /tmp/w138e_parity.
    // Ensure the module exists there; copy from source if needed.
    const std::string dir = "/tmp/w138e_parity";
    const std::string dst = dir + "/core_v8_pro7_16gib_elastic_slab_and_prefetch_guard.py";
    {
        std::ifstream in(dst);
        if (in.good()) return;
    }
#ifdef W138E_PY_SOURCE_PATH
    const std::string src = W138E_PY_SOURCE_PATH;
#else
    const std::string src = "/home/hornung/AI/nemochonk-lab/nemochonk_torch/core_v8_pro7_16gib_elastic_slab_and_prefetch_guard.py";
#endif
    const std::string cmd =
        "mkdir -p " + shell_quote(dir) + " && cp " + shell_quote(src) + " " + shell_quote(dst);
    (void)run_cmd_capture(cmd);
}

static std::string generate_python_vectors() {
    ensure_parity_module_in_tmp();
    const std::string script_path = "/tmp/w138e_parity/_w138e_gen_vectors.py";
    {
        std::ofstream out(script_path, std::ios::binary);
        if (!out) throw TestFailure("cannot write generator script: " + script_path);
        out << python_generator_script();
    }
    // Run python3 with 0% GPU env (defensive; also the test is launched that way).
    const std::string cmd =
        "env CUDA_VISIBLE_DEVICES=\"\" HIP_VISIBLE_DEVICES=\"\" ROCR_VISIBLE_DEVICES=\"\" "
        "python3 " + shell_quote(script_path);
    return run_cmd_capture(cmd);
}

} // namespace

int main() {
    try {
        std::cout << "W138-E Pro-VII 16 GiB HBM2 elastic slab parity test\n";
        std::cout << "namespace=hf::nemochonk::w138e\n";

        int mismatches = 0;

        // 1) Settings registry uniqueness.
        check_settings_registry_uniqueness(mismatches);

        // 2) Generate parity vectors directly from Python via importlib in /tmp/w138e_parity.
        const std::string py_out = generate_python_vectors();
        const PyVectors v = parse_vectors(py_out);

        std::cout << "PY_VECTORS\tconst_ints=" << v.const_ints.size()
                  << "\tconst_floats=" << v.const_floats.size()
                  << "\tplans=" << v.plans.size()
                  << "\tprefetch=" << v.prefetch.size()
                  << "\teffort=" << v.effort.size()
                  << "\n";

        // 3) Constants parity.
        check_constants(v, mismatches);
        std::cout << "CONSTANTS_PARITY\tmismatches_so_far=" << mismatches << "\n";

        // 4) Slab partitioning + 1M/2M/4M verdicts.
        check_plans(v, mismatches);
        std::cout << "SLAB_PLANS_PARITY\tmismatches_so_far=" << mismatches << "\n";

        // 5) xtx_vram_bytes > 0 hard-kill + strict headroom breaches.
        check_xtx_and_strict(v, mismatches);
        std::cout << "XTX_AND_STRICT_PARITY\tmismatches_so_far=" << mismatches << "\n";

        // 6) Prefetch guard.
        check_prefetch(v, mismatches);
        std::cout << "PREFETCH_PARITY\tmismatches_so_far=" << mismatches << "\n";

        // 7) Effort router guard.
        check_effort(v, mismatches);
        std::cout << "EFFORT_PARITY\tmismatches_so_far=" << mismatches << "\n";

        if (mismatches != 0) {
            std::cerr << "FAIL\tmismatches=" << mismatches << "\n";
            return 1;
        }

        std::cout << "PASS\tmismatches=0\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR\t" << e.what() << "\n";
        return 2;
    }
}
