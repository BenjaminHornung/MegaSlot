#include "nemochonk_w139_d_trim85_roofline_gate.hpp"

#include <algorithm>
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
#include <vector>

namespace {

using hf::nemochonk::w139d::InvalidInputError;
using hf::nemochonk::w139d::SpotCheckpointPolicyInput;
using hf::nemochonk::w139d::SpotCheckpointPolicyResult;
using hf::nemochonk::w139d::W138CliffGateInput;
using hf::nemochonk::w139d::W138CliffGateResult;
using hf::nemochonk::w139d::W138RooflineResult;
using hf::nemochonk::w139d::YoungDalyCadence;
using hf::nemochonk::w139d::compute_young_daly_cadence;
using hf::nemochonk::w139d::evaluate_spot_checkpoint_policy;
using hf::nemochonk::w139d::evaluate_w138_24h_cliff_gate;
using hf::nemochonk::w139d::evaluate_w138_b4_roofline;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define W139D_CHECK(cond) do { \
    if (!(cond)) { \
        std::ostringstream _oss; \
        _oss << __FILE__ << ":" << __LINE__ << ": CHECK failed: " << #cond; \
        throw TestFailure(_oss.str()); \
    } \
} while (false)

#define W139D_CHECK_EQ(a, b) do { \
    const auto _a = (a); \
    const auto _b = (b); \
    if (!(_a == _b)) { \
        std::ostringstream _oss; \
        _oss << __FILE__ << ":" << __LINE__ << ": CHECK_EQ failed: " << #a << " == " << #b \
             << " (" << _a << " vs " << _b << ")"; \
        throw TestFailure(_oss.str()); \
    } \
} while (false)

static int g_mismatches = 0;
static int g_parity_checks = 0;

static void expect(bool ok, const std::string& msg) {
    ++g_parity_checks;
    if (!ok) {
        ++g_mismatches;
        std::cerr << "MISMATCH: " << msg << "\n";
    }
}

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
    const std::string full = cmd + " 2>&1";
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
    if (std::isnan(a) || std::isnan(b)) return false;
    if (std::isinf(a) || std::isinf(b)) return a == b;
    const double diff = std::fabs(a - b);
    if (diff <= eps) return true;
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return diff <= eps * scale;
}

static std::string fmt_double(double v) {
    std::ostringstream oss;
    oss.setf(std::ios::fmtflags(0), std::ios::floatfield);
    oss.precision(17);
    oss << v;
    return oss.str();
}


static std::string python_generator_script() {
    return R"PY(
import importlib.util, math, os, sys

src = os.environ.get('W139D_PY_SOURCE_PATH', '')
parity_dir = os.environ.get('W139D_PARITY_DIR', '/tmp/w139d_parity')
p = os.path.join(parity_dir, 'core_v8_spot_faulttree_youngdaly_and_spine_guard.py')
if not os.path.exists(p):
    if src and os.path.exists(src):
        p = src
    else:
        raise SystemExit('cannot load parity module: ' + p)

spec = importlib.util.spec_from_file_location('w139d_parity_mod', p)
if spec is None or spec.loader is None:
    raise SystemExit('cannot load parity module spec: ' + p)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

def b(v):
    return '1' if bool(v) else '0'

def fnum(v):
    return repr(float(v))

def sopt(v):
    if v is None:
        return 'None'
    return repr(float(v))

# ---- constants ----
consts = [
    ('JAN1_CAP_CENTS', m.JAN1_CAP_CENTS),
    ('JAN17_CAP_CENTS', m.JAN17_CAP_CENTS),
    ('SAFE_BOX_S1_CENTS', m.SAFE_BOX_S1_CENTS),
    ('SAFE_BOX_S2_CENTS', m.SAFE_BOX_S2_CENTS),
    ('P_BOTH_GATE', m.P_BOTH_GATE),
    ('H100_USD_PER_HR', m.H100_USD_PER_HR),
    ('SPOT_MULT_DEFAULT', m.SPOT_MULT_DEFAULT),
    ('SPOT_USD_PER_HR', m.SPOT_USD_PER_HR),
    ('ST06_LEDGER_CENTS', m.ST06_LEDGER_CENTS),
    ('ST06_DAG_CENTS', m.ST06_DAG_CENTS),
    ('MAX_ATTEMPTS', m.MAX_ATTEMPTS),
    ('LAMBDA_CRIT_BOUNDARY_ONLY', m.LAMBDA_CRIT_BOUNDARY_ONLY),
    ('LAMBDA_CRIT_INTRASTAGE', m.LAMBDA_CRIT_INTRASTAGE),
    ('LAMBDA_CRIT_ONDEMAND_ST06', m.LAMBDA_CRIT_ONDEMAND_ST06),
    ('T_CKPT_SAFE_MAX_S', m.T_CKPT_SAFE_MAX_S),
    ('HIGH_HAZARD_LAMBDA_PER_HR', m.HIGH_HAZARD_LAMBDA_PER_HR),
    ('BOUNDARY_ONLY_KILL_LAMBDA', m.BOUNDARY_ONLY_KILL_LAMBDA),
    ('SPOT_BOX_WORK_FRACTION', m.SPOT_BOX_WORK_FRACTION),
    ('LAMBDA_MAX_PER_HR', m.LAMBDA_MAX_PER_HR),
    ('T_CKPT_MIN_S', m.T_CKPT_MIN_S),
    ('T_CKPT_MAX_S', m.T_CKPT_MAX_S),
    ('STAGE_WALL_MAX_HR', m.STAGE_WALL_MAX_HR),
    ('EVICT_PER_MIN', m.EVICT_PER_MIN),
    ('KIB_PER_EVICT', m.KIB_PER_EVICT),
    ('DRIFT_MIB_PER_MIN', m.DRIFT_MIB_PER_MIN),
    ('F_CLEAN_MIB', m.F_CLEAN_MIB),
    ('HORIZON_MIN', m.HORIZON_MIN),
    ('R_EVICT_DEFAULT', m.R_EVICT_DEFAULT),
    ('R_EVICT_CONSERVATIVE', m.R_EVICT_CONSERVATIVE),
    ('ETA_TRIM_GATE', m.ETA_TRIM_GATE),
    ('TRIM_OVERHEAD_GATE', m.TRIM_OVERHEAD_GATE),
    ('ROUTED_BYTES', m.ROUTED_BYTES),
    ('ROUTED_GIB', m.ROUTED_GIB),
    ('NON_ROUTED_BYTES', m.NON_ROUTED_BYTES),
    ('N_EXPERTS', m.N_EXPERTS),
    ('SHARED_EXPERT_COUNT', m.SHARED_EXPERT_COUNT),
    ('TOP_K_DEFAULT', m.TOP_K_DEFAULT),
    ('B_BATCH', m.B_BATCH),
    ('K_MTP_DEFAULT', m.K_MTP_DEFAULT),
    ('ALPHA_MTP_DEFAULT', m.ALPHA_MTP_DEFAULT),
    ('L3_TOP62_HIT_DEFAULT', m.L3_TOP62_HIT_DEFAULT),
    ('GDDR6_GB_S', m.GDDR6_GB_S),
    ('MALL_GB_S', m.MALL_GB_S),
    ('XTX_TFLOPS', m.XTX_TFLOPS),
    ('COMPUTE_UTIL', m.COMPUTE_UTIL),
    ('ACTIVE_PARAMS', m.ACTIVE_PARAMS),
    ('LAUNCHES_PER_STEP', m.LAUNCHES_PER_STEP),
    ('LAUNCH_US', m.LAUNCH_US),
    ('PCIE_REPO_GB_S', m.PCIE_REPO_GB_S),
    ('PCIE_MISSION_GB_S', m.PCIE_MISSION_GB_S),
    ('KV_B_PER_POS_SOLVER', m.KV_B_PER_POS_SOLVER),
    ('KV_B_PER_POS_AGENTS', m.KV_B_PER_POS_AGENTS),
    ('AGG_TOK_S_GATE', m.AGG_TOK_S_GATE),
    ('CTX_MAX_INPUT', m.CTX_MAX_INPUT),
]
for name, val in consts:
    if isinstance(val, bool):
        print('CONST_INT\t%s\t%d' % (name, int(val)))
    elif isinstance(val, int):
        print('CONST_INT\t%s\t%d' % (name, val))
    else:
        print('CONST_FLOAT\t%s\t%s' % (name, fnum(val)))

# ---- cliff gate cases ----
cliff_cases = [
    ('nominal_cond_go', dict(trim_enabled=True, eta_trim=0.90)),
    ('eta_95_cond_go', dict(trim_enabled=True, eta_trim=0.95)),
    ('soak_go', dict(trim_enabled=True, eta_trim=0.90, hardware_24h_soak_measured=True)),
    ('trim_disabled', dict(trim_enabled=False, eta_trim=0.90)),
    ('eta_below_gate', dict(trim_enabled=True, eta_trim=0.80)),
    ('eta_just_below_853', dict(trim_enabled=True, eta_trim=0.8529999)),
    ('eta_exact_gate_r4_pass_eta', dict(trim_enabled=True, eta_trim=0.853, r_evict=4.0)),
    ('eta_exact_gate_r1_residual_kill', dict(trim_enabled=True, eta_trim=0.853, r_evict=1.0)),
    ('r1_eta_9632_pass', dict(trim_enabled=True, eta_trim=0.9632, r_evict=1.0)),
    ('overhead_exact_0p005_kill', dict(trim_enabled=True, eta_trim=0.95, c_trim_s=1.5, interval_min=5.0)),
    ('overhead_just_below', dict(trim_enabled=True, eta_trim=0.95, c_trim_s=1.499, interval_min=5.0)),
    ('honesty_go_no_soak', dict(trim_enabled=True, eta_trim=0.95, claimed_verdict='GO', hardware_24h_soak_measured=False)),
    ('honesty_proven_no_soak', dict(trim_enabled=True, eta_trim=0.95, claimed_verdict='PROVEN_24H_STABLE', hardware_24h_soak_measured=False)),
    ('claimed_kill_no_soak', dict(trim_enabled=True, eta_trim=0.95, claimed_verdict='KILL', hardware_24h_soak_measured=False)),
    ('residual_exceeds_small_fclean', dict(trim_enabled=True, eta_trim=0.853, r_evict=1.0, f_clean_mib=10.0)),
]
for name, cfg in cliff_cases:
    r = m.evaluate_w138_24h_cliff_gate(cfg)
    print('CLIFF\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' % (
        name,
        b(r.trim_enabled), fnum(r.eta_trim), fnum(r.r_evict), fnum(r.c_trim_s), fnum(r.interval_min),
        b(r.hardware_24h_soak_measured), r.claimed_verdict, fnum(r.f_clean_mib), fnum(r.drift_mib_per_min), fnum(r.horizon_min),
        fnum(r.effective_drift_mib_per_min), fnum(r.cliff_min_no_trim), fnum(r.drift_24h_no_trim_mib),
        fnum(r.residual_24h_mib), fnum(r.margin_mib), fnum(r.eta_trim_required),
        fnum(r.eta_trim_gate), fnum(r.overhead_fraction), fnum(r.overhead_gate),
        b(r.gates_passed), r.verdict, r.reason))

# cliff invalid/error cases (runtime-representable in both Python and C++)
cliff_err_cases = [
    ('missing_trim_enabled', dict(eta_trim=0.9)),
    ('missing_eta_trim', dict(trim_enabled=True)),
    ('eta_nan', dict(trim_enabled=True, eta_trim=float('nan'))),
    ('eta_inf', dict(trim_enabled=True, eta_trim=float('inf'))),
    ('eta_ninf', dict(trim_enabled=True, eta_trim=float('-inf'))),
    ('eta_gt1', dict(trim_enabled=True, eta_trim=1.1)),
    ('eta_lt0', dict(trim_enabled=True, eta_trim=-0.1)),
    ('r_evict_zero', dict(trim_enabled=True, eta_trim=0.9, r_evict=0.0)),
    ('r_evict_nan', dict(trim_enabled=True, eta_trim=0.9, r_evict=float('nan'))),
    ('c_trim_neg', dict(trim_enabled=True, eta_trim=0.9, c_trim_s=-1.0)),
    ('interval_zero', dict(trim_enabled=True, eta_trim=0.9, interval_min=0.0)),
    ('interval_nan', dict(trim_enabled=True, eta_trim=0.9, interval_min=float('nan'))),
    ('f_clean_zero', dict(trim_enabled=True, eta_trim=0.9, f_clean_mib=0.0)),
    ('drift_zero', dict(trim_enabled=True, eta_trim=0.9, drift_mib_per_min=0.0)),
    ('horizon_nan', dict(trim_enabled=True, eta_trim=0.9, horizon_min=float('nan'))),
    ('bad_claimed_verdict', dict(trim_enabled=True, eta_trim=0.9, claimed_verdict='MAYBE')),
]
for name, cfg in cliff_err_cases:
    err = 'NO_ERROR'
    try:
        m.evaluate_w138_24h_cliff_gate(cfg)
    except Exception as e:
        err = type(e).__name__
    print('CLIFF_ERR\t%s\t%s' % (name, err))

# ---- roofline cases ----
roof_cases = [
    # (name, ctx, pcie, kv, k_mtp, top_k, alpha, l3)
    ('ctx32k_repo656_default', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx32k_repo2624_default', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_AGENTS, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx128k_repo2624_default', 128000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_AGENTS, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx32k_mission656_default', 32000, m.PCIE_MISSION_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx32k_repo656_k0', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, 0, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx1_repo656', 1, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx1m_repo656', 1000000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx200k_repo656', 200000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx32k_repo656_topk1', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, 1, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
    ('ctx32k_repo656_l3zero', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, 0.0),
    ('ctx32k_repo656_l3one', 32000, m.PCIE_REPO_GB_S, m.KV_B_PER_POS_SOLVER, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, 1.0),
    ('ctx32k_repo_customkv', 32000, m.PCIE_REPO_GB_S, 1000.0, m.K_MTP_DEFAULT, m.TOP_K_DEFAULT, m.ALPHA_MTP_DEFAULT, m.L3_TOP62_HIT_DEFAULT),
]
for name, ctx, pcie, kv, k_mtp, top_k, alpha, l3 in roof_cases:
    r = m.evaluate_w138_b4_roofline(ctx, pcie, kv, k_mtp=k_mtp, top_k=top_k, alpha_mtp=alpha, l3_top62_hit=l3)
    print('ROOF\t%s\t%d\t%s\t%s\t%d\t%d\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s' % (
        name,
        r.ctx_tokens, fnum(r.pcie_gb_s), fnum(r.kv_bytes_per_pos), r.k_mtp, r.top_k,
        fnum(r.alpha_mtp), fnum(r.l3_top62_hit), r.batch_size, fnum(r.routed_gib),
        fnum(r.weight_bytes_per_step), fnum(r.gddr6_ms), fnum(r.mall_ms), fnum(r.compute_ms),
        fnum(r.pcie_kv_ms), fnum(r.launch_ms), fnum(r.t_step_ms), fnum(r.agg_tok_s),
        fnum(r.agg_tok_s_gate), b(r.gate_passed), r.bottleneck, r.ctx_max_tokens_for_gate,
        fnum(r.pcie_repo_default_gb_s), b(r.uses_mission_pcie), r.kv_reading, r.verdict, r.reason))

roof_err_cases = [
    ('ctx0', dict(ctx_tokens=0, pcie_gb_s=6.2, kv_bytes_per_pos=656.0)),
    ('pcie_nan', dict(ctx_tokens=32000, pcie_gb_s=float('nan'), kv_bytes_per_pos=656.0)),
    ('pcie_inf', dict(ctx_tokens=32000, pcie_gb_s=float('inf'), kv_bytes_per_pos=656.0)),
    ('pcie_zero', dict(ctx_tokens=32000, pcie_gb_s=0.0, kv_bytes_per_pos=656.0)),
    ('kv_nan', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=float('nan'))),
    ('kv_inf', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=float('inf'))),
    ('kv_neg', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=-1.0)),
    ('alpha_nan', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, alpha_mtp=float('nan'))),
    ('alpha_gt1', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, alpha_mtp=1.5)),
    ('l3_nan', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, l3_top62_hit=float('nan'))),
    ('k_mtp_neg', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, k_mtp=-1)),
    ('top_k_0', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, top_k=0)),
    ('top_k_513', dict(ctx_tokens=32000, pcie_gb_s=6.2, kv_bytes_per_pos=656.0, top_k=513)),
]
for name, kw in roof_err_cases:
    err = 'NO_ERROR'
    try:
        m.evaluate_w138_b4_roofline(**kw)
    except Exception as e:
        err = type(e).__name__
    print('ROOF_ERR\t%s\t%s' % (name, err))

# ---- Young/Daly cadence cases ----
cadence_cases = [
    ('lam0', 0.0, 45.0, 1.0),
    ('lam0p2_45s_1h', 0.2, 45.0, 1.0),
    ('lam0p4_45s_1h_highhaz', 0.4, 45.0, 1.0),
    ('lam0p4_90s_1h_unsafe', 0.4, 90.0, 1.0),
    ('lam0p01_45s_1h', 0.01, 45.0, 1.0),
    ('lam1p0_10s_2h', 1.0, 10.0, 2.0),
    ('lam0p2_45s_4h', 0.2, 45.0, 4.0),
]
for name, lam, t_ckpt, wall in cadence_cases:
    r = m.compute_young_daly_cadence(lam, t_ckpt, wall)
    print('CADENCE\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\t%s' % (
        name,
        fnum(r.lambda_per_hr), fnum(r.t_ckpt_s), fnum(r.stage_wall_hr),
        b(r.intra_stage_ckpt_required), sopt(r.tau_star_s), sopt(r.tau_star_min),
        r.n_ckpts, fnum(r.ckpt_overhead_fraction), fnum(r.expected_preemption_waste_fraction),
        b(r.t_ckpt_safe), b(r.high_hazard)))

cadence_err_cases = [
    ('lam_nan', dict(lambda_per_hr=float('nan'), t_ckpt_s=45.0, stage_wall_hr=1.0)),
    ('lam_neg', dict(lambda_per_hr=-0.1, t_ckpt_s=45.0, stage_wall_hr=1.0)),
    ('lam_inf', dict(lambda_per_hr=float('inf'), t_ckpt_s=45.0, stage_wall_hr=1.0)),
    ('tckpt_nan', dict(lambda_per_hr=0.2, t_ckpt_s=float('nan'), stage_wall_hr=1.0)),
    ('tckpt_zero', dict(lambda_per_hr=0.2, t_ckpt_s=0.0, stage_wall_hr=1.0)),
    ('wall_nan', dict(lambda_per_hr=0.2, t_ckpt_s=45.0, stage_wall_hr=float('nan'))),
    ('wall_zero', dict(lambda_per_hr=0.2, t_ckpt_s=45.0, stage_wall_hr=0.0)),
]
for name, kw in cadence_err_cases:
    err = 'NO_ERROR'
    try:
        m.compute_young_daly_cadence(**kw)
    except Exception as e:
        err = type(e).__name__
    print('CADENCE_ERR\t%s\t%s' % (name, err))

# ---- spot checkpoint policy cases ----
spot_cases = [
    # (name, mode, lambda_per_hr, t_ckpt_s, t_boot_s, s1, s2, st06, n_samples, seed)
    ('boundary_lowhaz_lam0', m.MODE_BOUNDARY_ONLY, 0.0, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('boundary_lam0p005_condgo', m.MODE_BOUNDARY_ONLY, 0.005, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 1000, 20270102),
    ('boundary_lam0p01_hardkill', m.MODE_BOUNDARY_ONLY, 0.01, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('boundary_lam0p2_hardkill', m.MODE_BOUNDARY_ONLY, 0.2, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('intra_lam0p2_45s', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.2, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 1000, 20270102),
    ('intra_lam0p4_45s', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.4, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 1000, 20270102),
    ('intra_lam0p4_90s_unsafe', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.4, 90.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('intra_lam0p8_45s_low_pboth', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.8, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 1000, 20270102),
    ('ondemand_lam0p8_45s', m.MODE_INTRA_STAGE_ONDEMAND_ST06, 0.8, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 1000, 20270102),
    ('ondemand_lam0p4_90s_unsafe', m.MODE_INTRA_STAGE_ONDEMAND_ST06, 0.4, 90.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('overbudget_s1_failfast', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.2, 45.0, 30.0, m.SAFE_BOX_S1_CENTS + 1, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('overbudget_s2_failfast', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.2, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS + 1, m.ST06_LEDGER_CENTS, 500, 20270102),
    ('overbudget_st06_failfast', m.MODE_INTRA_STAGE_YOUNG_DALY, 0.2, 45.0, 30.0, m.SAFE_BOX_S1_CENTS, m.SAFE_BOX_S2_CENTS, m.ST06_LEDGER_CENTS + 1, 500, 20270102),
]
for name, mode, lam, t_ckpt, t_boot, s1, s2, st06, ns, seed in spot_cases:
    r = m.evaluate_spot_checkpoint_policy(mode, lam, t_ckpt, t_boot, s1_cents=s1, s2_cents=s2, st06_cents=st06, n_samples=ns, seed=seed)
    print('SPOT\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' % (
        name,
        r.mode, fnum(r.lambda_per_hr), fnum(r.t_ckpt_s), fnum(r.t_boot_s),
        r.s1_cents, r.s2_cents, r.st06_cents, r.n_samples, r.seed,
        sopt(r.tau_star_s), r.n_ckpts_wave1, r.n_ckpts_wave2,
        fnum(r.p_wave1), fnum(r.p_wave2), fnum(r.p_both), fnum(r.p_both_gate),
        b(r.gate_passed), fnum(r.expected_waste_usd), fnum(r.lambda_crit_reference),
        b(r.t_ckpt_safe), r.verdict, r.reason))

spot_err_cases = [
    ('bad_mode', dict(mode='nope', lambda_per_hr=0.2, t_ckpt_s=45.0, t_boot_s=30.0)),
    ('lam_nan', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=float('nan'), t_ckpt_s=45.0, t_boot_s=30.0)),
    ('lam_inf', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=float('inf'), t_ckpt_s=45.0, t_boot_s=30.0)),
    ('lam_neg', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=-1.0, t_ckpt_s=45.0, t_boot_s=30.0)),
    ('tckpt_nan', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=float('nan'), t_boot_s=30.0)),
    ('tckpt_zero', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=0.0, t_boot_s=30.0)),
    ('tboot_neg', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=45.0, t_boot_s=-1.0)),
    ('n_samples_zero', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=45.0, t_boot_s=30.0, n_samples=0)),
    ('seed_neg', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=45.0, t_boot_s=30.0, seed=-1)),
    ('s1_zero', dict(mode=m.MODE_BOUNDARY_ONLY, lambda_per_hr=0.2, t_ckpt_s=45.0, t_boot_s=30.0, s1_cents=0)),
]
for name, kw in spot_err_cases:
    err = 'NO_ERROR'
    try:
        m.evaluate_spot_checkpoint_policy(**kw)
    except Exception as e:
        err = type(e).__name__
    print('SPOT_ERR\t%s\t%s' % (name, err))
)PY";
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw TestFailure("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw TestFailure("cannot write file: " + path);
    out << content;
    if (!out) throw TestFailure("write failed: " + path);
}

static std::string find_repo_root() {
    // test binary may run from build dir; source path is compile-time? No.
    // Walk up from cwd looking for nefon/include/settings_registry.hpp
    const char* env = std::getenv("W139D_REPO_ROOT");
    if (env && *env) return std::string(env);
    // fallback: try common locations
    std::vector<std::string> candidates = {
        ".",
        "..",
        "../..",
        "../../..",
        "../../../..",
        "/tmp/w139d_iceman",
    };
    for (const auto& c : candidates) {
        std::ifstream in(c + "/nefon/include/settings_registry.hpp");
        if (in.good()) return c;
    }
    return "/tmp/w139d_iceman";
}

static int count_occurrences(const std::string& haystack, const std::string& needle) {
    int count = 0;
    std::size_t pos = 0;
    while (true) {
        pos = haystack.find(needle, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += needle.size();
    }
    return count;
}

static void check_settings_registry_unique(const std::string& repo_root) {
    const std::string path = repo_root + "/nefon/include/settings_registry.hpp";
    const std::string content = read_file(path);
    const std::string needle = "NEFON_W139_TRIM85_ROOFLINE_GATE";
    const int count = count_occurrences(content, needle);
    // We expect exactly 1 occurrence? Or 2? In settings registry usually the name appears once in mk_bool.
    // "uniquely ... (0 duplicates)" means no duplicates: so count should be 1.
    std::cout << "[settings] " << needle << " occurrences=" << count << "\n";
    expect(count == 1, "settings_registry.hpp must contain exactly 1 occurrence of " + needle + " (found " + std::to_string(count) + ")");
}

struct PyLines {
    std::vector<std::vector<std::string>> lines;
};

static PyLines run_python_generator(const std::string& source_path) {
    const std::string parity_dir = "/tmp/w139d_parity";
    run_cmd_capture("mkdir -p " + shell_quote(parity_dir));
    // Copy the reference module into /tmp/w139d_parity as required.
    run_cmd_capture("cp " + shell_quote(source_path) + " " + shell_quote(parity_dir + "/core_v8_spot_faulttree_youngdaly_and_spine_guard.py"));

    const std::string script_path = parity_dir + "/gen_w139d.py";
    write_file(script_path, python_generator_script());

    const std::string cmd =
        std::string("CUDA_VISIBLE_DEVICES=\"\" HIP_VISIBLE_DEVICES=\"\" ROCR_VISIBLE_DEVICES=\"\" ") +
        "W139D_PY_SOURCE_PATH=" + shell_quote(source_path) + " " +
        "W139D_PARITY_DIR=" + shell_quote(parity_dir) + " " +
        "python3 " + shell_quote(script_path);
    const std::string out = run_cmd_capture(cmd);

    PyLines result;
    std::istringstream iss(out);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        result.lines.push_back(split_tabs(line));
    }
    return result;
}

static void compare_constants(const std::vector<std::vector<std::string>>& lines) {
    int n = 0;
    for (const auto& cols : lines) {
        if (cols.empty()) continue;
        if (cols[0] == "CONST_INT") {
            if (cols.size() != 3) throw TestFailure("bad CONST_INT line");
            const std::string& name = cols[1];
            const std::int64_t py = parse_i64_strict(cols[2]);
            std::int64_t cpp = 0;
            bool known = true;
            if (name == "JAN1_CAP_CENTS") cpp = hf::nemochonk::w139d::JAN1_CAP_CENTS;
            else if (name == "JAN17_CAP_CENTS") cpp = hf::nemochonk::w139d::JAN17_CAP_CENTS;
            else if (name == "SAFE_BOX_S1_CENTS") cpp = hf::nemochonk::w139d::SAFE_BOX_S1_CENTS;
            else if (name == "SAFE_BOX_S2_CENTS") cpp = hf::nemochonk::w139d::SAFE_BOX_S2_CENTS;
            else if (name == "ST06_LEDGER_CENTS") cpp = hf::nemochonk::w139d::ST06_LEDGER_CENTS;
            else if (name == "ST06_DAG_CENTS") cpp = hf::nemochonk::w139d::ST06_DAG_CENTS;
            else if (name == "MAX_ATTEMPTS") cpp = hf::nemochonk::w139d::MAX_ATTEMPTS;
            else if (name == "ROUTED_BYTES") cpp = static_cast<std::int64_t>(hf::nemochonk::w139d::ROUTED_BYTES);
            else if (name == "NON_ROUTED_BYTES") cpp = static_cast<std::int64_t>(hf::nemochonk::w139d::NON_ROUTED_BYTES);
            else if (name == "N_EXPERTS") cpp = hf::nemochonk::w139d::N_EXPERTS;
            else if (name == "SHARED_EXPERT_COUNT") cpp = hf::nemochonk::w139d::SHARED_EXPERT_COUNT;
            else if (name == "TOP_K_DEFAULT") cpp = hf::nemochonk::w139d::TOP_K_DEFAULT;
            else if (name == "B_BATCH") cpp = hf::nemochonk::w139d::B_BATCH;
            else if (name == "K_MTP_DEFAULT") cpp = hf::nemochonk::w139d::K_MTP_DEFAULT;
            else if (name == "LAUNCHES_PER_STEP") cpp = hf::nemochonk::w139d::LAUNCHES_PER_STEP;
            else if (name == "CTX_MAX_INPUT") cpp = hf::nemochonk::w139d::CTX_MAX_INPUT;
            else { known = false; }
            if (known) {
                expect(cpp == py, "CONST_INT " + name + " cpp=" + std::to_string(cpp) + " py=" + std::to_string(py));
                ++n;
            }
        } else if (cols[0] == "CONST_FLOAT") {
            if (cols.size() != 3) throw TestFailure("bad CONST_FLOAT line");
            const std::string& name = cols[1];
            const double py = parse_double_strict(cols[2]);
            double cpp = 0.0;
            bool known = true;
            if (name == "P_BOTH_GATE") cpp = hf::nemochonk::w139d::P_BOTH_GATE;
            else if (name == "H100_USD_PER_HR") cpp = hf::nemochonk::w139d::H100_USD_PER_HR;
            else if (name == "SPOT_MULT_DEFAULT") cpp = hf::nemochonk::w139d::SPOT_MULT_DEFAULT;
            else if (name == "SPOT_USD_PER_HR") cpp = hf::nemochonk::w139d::SPOT_USD_PER_HR;
            else if (name == "LAMBDA_CRIT_BOUNDARY_ONLY") cpp = hf::nemochonk::w139d::LAMBDA_CRIT_BOUNDARY_ONLY;
            else if (name == "LAMBDA_CRIT_INTRASTAGE") cpp = hf::nemochonk::w139d::LAMBDA_CRIT_INTRASTAGE;
            else if (name == "LAMBDA_CRIT_ONDEMAND_ST06") cpp = hf::nemochonk::w139d::LAMBDA_CRIT_ONDEMAND_ST06;
            else if (name == "T_CKPT_SAFE_MAX_S") cpp = hf::nemochonk::w139d::T_CKPT_SAFE_MAX_S;
            else if (name == "HIGH_HAZARD_LAMBDA_PER_HR") cpp = hf::nemochonk::w139d::HIGH_HAZARD_LAMBDA_PER_HR;
            else if (name == "BOUNDARY_ONLY_KILL_LAMBDA") cpp = hf::nemochonk::w139d::BOUNDARY_ONLY_KILL_LAMBDA;
            else if (name == "SPOT_BOX_WORK_FRACTION") cpp = hf::nemochonk::w139d::SPOT_BOX_WORK_FRACTION;
            else if (name == "LAMBDA_MAX_PER_HR") cpp = hf::nemochonk::w139d::LAMBDA_MAX_PER_HR;
            else if (name == "T_CKPT_MIN_S") cpp = hf::nemochonk::w139d::T_CKPT_MIN_S;
            else if (name == "T_CKPT_MAX_S") cpp = hf::nemochonk::w139d::T_CKPT_MAX_S;
            else if (name == "STAGE_WALL_MAX_HR") cpp = hf::nemochonk::w139d::STAGE_WALL_MAX_HR;
            else if (name == "EVICT_PER_MIN") cpp = hf::nemochonk::w139d::EVICT_PER_MIN;
            else if (name == "KIB_PER_EVICT") cpp = hf::nemochonk::w139d::KIB_PER_EVICT;
            else if (name == "DRIFT_MIB_PER_MIN") cpp = hf::nemochonk::w139d::DRIFT_MIB_PER_MIN;
            else if (name == "F_CLEAN_MIB") cpp = hf::nemochonk::w139d::F_CLEAN_MIB;
            else if (name == "HORIZON_MIN") cpp = hf::nemochonk::w139d::HORIZON_MIN;
            else if (name == "R_EVICT_DEFAULT") cpp = hf::nemochonk::w139d::R_EVICT_DEFAULT;
            else if (name == "R_EVICT_CONSERVATIVE") cpp = hf::nemochonk::w139d::R_EVICT_CONSERVATIVE;
            else if (name == "ETA_TRIM_GATE") cpp = hf::nemochonk::w139d::ETA_TRIM_GATE;
            else if (name == "TRIM_OVERHEAD_GATE") cpp = hf::nemochonk::w139d::TRIM_OVERHEAD_GATE;
            else if (name == "ROUTED_GIB") cpp = hf::nemochonk::w139d::ROUTED_GIB;
            else if (name == "ALPHA_MTP_DEFAULT") cpp = hf::nemochonk::w139d::ALPHA_MTP_DEFAULT;
            else if (name == "L3_TOP62_HIT_DEFAULT") cpp = hf::nemochonk::w139d::L3_TOP62_HIT_DEFAULT;
            else if (name == "GDDR6_GB_S") cpp = hf::nemochonk::w139d::GDDR6_GB_S;
            else if (name == "MALL_GB_S") cpp = hf::nemochonk::w139d::MALL_GB_S;
            else if (name == "XTX_TFLOPS") cpp = hf::nemochonk::w139d::XTX_TFLOPS;
            else if (name == "COMPUTE_UTIL") cpp = hf::nemochonk::w139d::COMPUTE_UTIL;
            else if (name == "ACTIVE_PARAMS") cpp = hf::nemochonk::w139d::ACTIVE_PARAMS;
            else if (name == "LAUNCH_US") cpp = hf::nemochonk::w139d::LAUNCH_US;
            else if (name == "PCIE_REPO_GB_S") cpp = hf::nemochonk::w139d::PCIE_REPO_GB_S;
            else if (name == "PCIE_MISSION_GB_S") cpp = hf::nemochonk::w139d::PCIE_MISSION_GB_S;
            else if (name == "KV_B_PER_POS_SOLVER") cpp = hf::nemochonk::w139d::KV_B_PER_POS_SOLVER;
            else if (name == "KV_B_PER_POS_AGENTS") cpp = hf::nemochonk::w139d::KV_B_PER_POS_AGENTS;
            else if (name == "AGG_TOK_S_GATE") cpp = hf::nemochonk::w139d::AGG_TOK_S_GATE;
            else { known = false; }
            if (known) {
                expect(nearly_equal(cpp, py), "CONST_FLOAT " + name + " cpp=" + fmt_double(cpp) + " py=" + fmt_double(py));
                ++n;
            }
        }
    }
    std::cout << "[parity] constants compared: " << n << "\n";
    W139D_CHECK(n >= 40);
}

static void compare_cliff(const std::vector<std::vector<std::string>>& lines) {
    struct Case {
        std::string name;
        W138CliffGateInput in;
    };
    std::vector<Case> cases;
    auto add = [&](const std::string& name, bool trim_enabled, double eta_trim) {
        Case c; c.name = name; c.in.has_trim_enabled = true; c.in.trim_enabled = trim_enabled;
        c.in.has_eta_trim = true; c.in.eta_trim = eta_trim; cases.push_back(c);
    };
    add("nominal_cond_go", true, 0.90);
    add("eta_95_cond_go", true, 0.95);
    {
        Case c; c.name = "soak_go"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.90; c.in.hardware_24h_soak_measured = true; cases.push_back(c);
    }
    add("trim_disabled", false, 0.90);
    add("eta_below_gate", true, 0.80);
    add("eta_just_below_853", true, 0.8529999);
    {
        Case c; c.name = "eta_exact_gate_r4_pass_eta"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.853; c.in.r_evict = 4.0; cases.push_back(c);
    }
    {
        Case c; c.name = "eta_exact_gate_r1_residual_kill"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.853; c.in.r_evict = 1.0; cases.push_back(c);
    }
    {
        Case c; c.name = "r1_eta_9632_pass"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.9632; c.in.r_evict = 1.0; cases.push_back(c);
    }
    {
        Case c; c.name = "overhead_exact_0p005_kill"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.95; c.in.c_trim_s = 1.5; c.in.interval_min = 5.0; cases.push_back(c);
    }
    {
        Case c; c.name = "overhead_just_below"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.95; c.in.c_trim_s = 1.499; c.in.interval_min = 5.0; cases.push_back(c);
    }
    {
        Case c; c.name = "honesty_go_no_soak"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.95; c.in.claimed_verdict = "GO"; c.in.hardware_24h_soak_measured = false; cases.push_back(c);
    }
    {
        Case c; c.name = "honesty_proven_no_soak"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.95; c.in.claimed_verdict = "PROVEN_24H_STABLE"; c.in.hardware_24h_soak_measured = false; cases.push_back(c);
    }
    {
        Case c; c.name = "claimed_kill_no_soak"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.95; c.in.claimed_verdict = "KILL"; c.in.hardware_24h_soak_measured = false; cases.push_back(c);
    }
    {
        Case c; c.name = "residual_exceeds_small_fclean"; c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = 0.853; c.in.r_evict = 1.0; c.in.f_clean_mib = 10.0; cases.push_back(c);
    }

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "CLIFF") continue;
        if (cols.size() != 24) throw TestFailure("bad CLIFF line cols=" + std::to_string(cols.size()));
        const std::string& name = cols[1];
        const Case* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown CLIFF case: " + name);
        const W138CliffGateResult r = evaluate_w138_24h_cliff_gate(found->in);

        expect(r.trim_enabled == parse_bool01(cols[2]), name + " trim_enabled");
        expect(nearly_equal(r.eta_trim, parse_double_strict(cols[3])), name + " eta_trim");
        expect(nearly_equal(r.r_evict, parse_double_strict(cols[4])), name + " r_evict");
        expect(nearly_equal(r.c_trim_s, parse_double_strict(cols[5])), name + " c_trim_s");
        expect(nearly_equal(r.interval_min, parse_double_strict(cols[6])), name + " interval_min");
        expect(r.hardware_24h_soak_measured == parse_bool01(cols[7]), name + " soak");
        expect(r.claimed_verdict == cols[8], name + " claimed_verdict cpp=" + r.claimed_verdict + " py=" + cols[8]);
        expect(nearly_equal(r.f_clean_mib, parse_double_strict(cols[9])), name + " f_clean_mib");
        expect(nearly_equal(r.drift_mib_per_min, parse_double_strict(cols[10])), name + " drift_mib_per_min");
        expect(nearly_equal(r.horizon_min, parse_double_strict(cols[11])), name + " horizon_min");
        expect(nearly_equal(r.effective_drift_mib_per_min, parse_double_strict(cols[12])), name + " effective_drift_mib_per_min");
        expect(nearly_equal(r.cliff_min_no_trim, parse_double_strict(cols[13])), name + " cliff_min_no_trim");
        expect(nearly_equal(r.drift_24h_no_trim_mib, parse_double_strict(cols[14])), name + " drift_24h_no_trim_mib");
        expect(nearly_equal(r.residual_24h_mib, parse_double_strict(cols[15])), name + " residual_24h_mib");
        expect(nearly_equal(r.margin_mib, parse_double_strict(cols[16])), name + " margin_mib");
        expect(nearly_equal(r.eta_trim_required, parse_double_strict(cols[17])), name + " eta_trim_required");
        expect(nearly_equal(r.eta_trim_gate, parse_double_strict(cols[18])), name + " eta_trim_gate");
        expect(nearly_equal(r.overhead_fraction, parse_double_strict(cols[19])), name + " overhead_fraction");
        expect(nearly_equal(r.overhead_gate, parse_double_strict(cols[20])), name + " overhead_gate");
        expect(r.gates_passed == parse_bool01(cols[21]), name + " gates_passed");
        expect(r.verdict == cols[22], name + " verdict cpp=" + r.verdict + " py=" + cols[22]);
        expect(r.reason == cols[23], name + " reason cpp=" + r.reason + " py=" + cols[23]);
        ++compared;
    }
    std::cout << "[parity] cliff cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_cliff_errors(const std::vector<std::vector<std::string>>& lines) {
    struct ErrCase {
        std::string name;
        W138CliffGateInput in;
    };
    std::vector<ErrCase> cases;
    {
        ErrCase c; c.name = "missing_trim_enabled"; c.in.has_trim_enabled = false; c.in.has_eta_trim = true; c.in.eta_trim = 0.9; cases.push_back(c);
    }
    {
        ErrCase c; c.name = "missing_eta_trim"; c.in.has_trim_enabled = true; c.in.trim_enabled = true; c.in.has_eta_trim = false; cases.push_back(c);
    }
    auto add = [&](const std::string& name, double eta, double r_evict, double c_trim_s, double interval_min, double f_clean, double drift, double horizon, const std::string& claimed) {
        ErrCase c; c.name = name;
        c.in.has_trim_enabled = true; c.in.trim_enabled = true;
        c.in.has_eta_trim = true; c.in.eta_trim = eta;
        c.in.r_evict = r_evict; c.in.c_trim_s = c_trim_s; c.in.interval_min = interval_min;
        c.in.f_clean_mib = f_clean; c.in.drift_mib_per_min = drift; c.in.horizon_min = horizon;
        c.in.claimed_verdict = claimed;
        cases.push_back(c);
    };
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    add("eta_nan", NaN, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("eta_inf", Inf, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("eta_ninf", -Inf, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("eta_gt1", 1.1, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("eta_lt0", -0.1, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("r_evict_zero", 0.9, 0.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("r_evict_nan", 0.9, NaN, 0.010, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("c_trim_neg", 0.9, 4.0, -1.0, 5.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("interval_zero", 0.9, 4.0, 0.010, 0.0, 51.5, 0.9725, 1440.0, "COND_GO");
    add("interval_nan", 0.9, 4.0, 0.010, NaN, 51.5, 0.9725, 1440.0, "COND_GO");
    add("f_clean_zero", 0.9, 4.0, 0.010, 5.0, 0.0, 0.9725, 1440.0, "COND_GO");
    add("drift_zero", 0.9, 4.0, 0.010, 5.0, 51.5, 0.0, 1440.0, "COND_GO");
    add("horizon_nan", 0.9, 4.0, 0.010, 5.0, 51.5, 0.9725, NaN, "COND_GO");
    add("bad_claimed_verdict", 0.9, 4.0, 0.010, 5.0, 51.5, 0.9725, 1440.0, "MAYBE");

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "CLIFF_ERR") continue;
        if (cols.size() != 3) throw TestFailure("bad CLIFF_ERR line");
        const std::string& name = cols[1];
        const std::string& py_err = cols[2];
        const ErrCase* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown CLIFF_ERR case: " + name);

        bool threw = false;
        std::string cpp_err;
        try {
            (void)evaluate_w138_24h_cliff_gate(found->in);
        } catch (const InvalidInputError& e) {
            threw = true;
            cpp_err = "InvalidInputError";
        } catch (const std::exception& e) {
            threw = true;
            cpp_err = e.what();
        }
        expect(threw, name + " C++ must throw");
        expect(py_err.find("InvalidInputError") != std::string::npos || py_err.find("Error") != std::string::npos,
               name + " python must reject");
        expect(cpp_err == "InvalidInputError", name + " C++ error type mismatch: " + cpp_err);
        ++compared;
    }
    std::cout << "[parity] cliff error cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_roof(const std::vector<std::vector<std::string>>& lines) {
    struct Case {
        std::string name;
        int ctx;
        double pcie;
        double kv;
        int k_mtp;
        int top_k;
        double alpha;
        double l3;
    };
    const double d = hf::nemochonk::w139d::L3_TOP62_HIT_DEFAULT; // 0.4764
    std::vector<Case> cases = {
        {"ctx32k_repo656_default", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, d},
        {"ctx32k_repo2624_default", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_AGENTS, 2, 10, 0.85, d},
        {"ctx128k_repo2624_default", 128000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_AGENTS, 2, 10, 0.85, d},
        {"ctx32k_mission656_default", 32000, hf::nemochonk::w139d::PCIE_MISSION_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, d},
        {"ctx32k_repo656_k0", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 0, 10, 0.85, d},
        {"ctx1_repo656", 1, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, d},
        {"ctx1m_repo656", 1000000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, d},
        {"ctx200k_repo656", 200000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, d},
        {"ctx32k_repo656_topk1", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 1, 0.85, d},
        {"ctx32k_repo656_l3zero", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, 0.0},
        {"ctx32k_repo656_l3one", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, hf::nemochonk::w139d::KV_B_PER_POS_SOLVER, 2, 10, 0.85, 1.0},
        {"ctx32k_repo_customkv", 32000, hf::nemochonk::w139d::PCIE_REPO_GB_S, 1000.0, 2, 10, 0.85, d},
    };

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "ROOF") continue;
        if (cols.size() != 28) throw TestFailure("bad ROOF line cols=" + std::to_string(cols.size()));
        const std::string& name = cols[1];
        const Case* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown ROOF case: " + name);

        const W138RooflineResult r = evaluate_w138_b4_roofline(found->ctx, found->pcie, found->kv, found->k_mtp, found->top_k, found->alpha, found->l3);

        expect(r.ctx_tokens == static_cast<int>(parse_i64_strict(cols[2])), name + " ctx_tokens");
        expect(nearly_equal(r.pcie_gb_s, parse_double_strict(cols[3])), name + " pcie_gb_s");
        expect(nearly_equal(r.kv_bytes_per_pos, parse_double_strict(cols[4])), name + " kv_bytes_per_pos");
        expect(r.k_mtp == static_cast<int>(parse_i64_strict(cols[5])), name + " k_mtp");
        expect(r.top_k == static_cast<int>(parse_i64_strict(cols[6])), name + " top_k");
        expect(nearly_equal(r.alpha_mtp, parse_double_strict(cols[7])), name + " alpha_mtp");
        expect(nearly_equal(r.l3_top62_hit, parse_double_strict(cols[8])), name + " l3_top62_hit");
        expect(r.batch_size == static_cast<int>(parse_i64_strict(cols[9])), name + " batch_size");
        expect(nearly_equal(r.routed_gib, parse_double_strict(cols[10])), name + " routed_gib");
        expect(nearly_equal(r.weight_bytes_per_step, parse_double_strict(cols[11])), name + " weight_bytes_per_step");
        expect(nearly_equal(r.gddr6_ms, parse_double_strict(cols[12])), name + " gddr6_ms");
        expect(nearly_equal(r.mall_ms, parse_double_strict(cols[13])), name + " mall_ms");
        expect(nearly_equal(r.compute_ms, parse_double_strict(cols[14])), name + " compute_ms");
        expect(nearly_equal(r.pcie_kv_ms, parse_double_strict(cols[15])), name + " pcie_kv_ms");
        expect(nearly_equal(r.launch_ms, parse_double_strict(cols[16])), name + " launch_ms");
        expect(nearly_equal(r.t_step_ms, parse_double_strict(cols[17])), name + " t_step_ms");
        expect(nearly_equal(r.agg_tok_s, parse_double_strict(cols[18])), name + " agg_tok_s");
        expect(nearly_equal(r.agg_tok_s_gate, parse_double_strict(cols[19])), name + " agg_tok_s_gate");
        expect(r.gate_passed == parse_bool01(cols[20]), name + " gate_passed");
        expect(r.bottleneck == cols[21], name + " bottleneck cpp=" + r.bottleneck + " py=" + cols[21]);
        expect(r.ctx_max_tokens_for_gate == static_cast<int>(parse_i64_strict(cols[22])), name + " ctx_max_tokens_for_gate cpp=" + std::to_string(r.ctx_max_tokens_for_gate) + " py=" + cols[22]);
        expect(nearly_equal(r.pcie_repo_default_gb_s, parse_double_strict(cols[23])), name + " pcie_repo_default_gb_s");
        expect(r.uses_mission_pcie == parse_bool01(cols[24]), name + " uses_mission_pcie");
        expect(r.kv_reading == cols[25], name + " kv_reading cpp=" + r.kv_reading + " py=" + cols[25]);
        expect(r.verdict == cols[26], name + " verdict cpp=" + r.verdict + " py=" + cols[26]);
        expect(r.reason == cols[27], name + " reason cpp=" + r.reason + " py=" + cols[27]);
        ++compared;
    }
    std::cout << "[parity] roof cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_roof_errors(const std::vector<std::vector<std::string>>& lines) {
    struct ErrCase {
        std::string name;
        int ctx;
        double pcie;
        double kv;
        int k_mtp;
        int top_k;
        double alpha;
        double l3;
    };
    const double d = hf::nemochonk::w139d::L3_TOP62_HIT_DEFAULT;
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    std::vector<ErrCase> cases = {
        {"ctx0", 0, 6.2, 656.0, 2, 10, 0.85, d},
        {"pcie_nan", 32000, NaN, 656.0, 2, 10, 0.85, d},
        {"pcie_inf", 32000, Inf, 656.0, 2, 10, 0.85, d},
        {"pcie_zero", 32000, 0.0, 656.0, 2, 10, 0.85, d},
        {"kv_nan", 32000, 6.2, NaN, 2, 10, 0.85, d},
        {"kv_inf", 32000, 6.2, Inf, 2, 10, 0.85, d},
        {"kv_neg", 32000, 6.2, -1.0, 2, 10, 0.85, d},
        {"alpha_nan", 32000, 6.2, 656.0, 2, 10, NaN, d},
        {"alpha_gt1", 32000, 6.2, 656.0, 2, 10, 1.5, d},
        {"l3_nan", 32000, 6.2, 656.0, 2, 10, 0.85, NaN},
        {"k_mtp_neg", 32000, 6.2, 656.0, -1, 10, 0.85, d},
        {"top_k_0", 32000, 6.2, 656.0, 2, 0, 0.85, d},
        {"top_k_513", 32000, 6.2, 656.0, 2, 513, 0.85, d},
    };

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "ROOF_ERR") continue;
        if (cols.size() != 3) throw TestFailure("bad ROOF_ERR line");
        const std::string& name = cols[1];
        const std::string& py_err = cols[2];
        const ErrCase* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown ROOF_ERR case: " + name);

        bool threw = false;
        std::string cpp_err;
        try {
            (void)evaluate_w138_b4_roofline(found->ctx, found->pcie, found->kv, found->k_mtp, found->top_k, found->alpha, found->l3);
        } catch (const InvalidInputError&) {
            threw = true;
            cpp_err = "InvalidInputError";
        } catch (const std::exception&) {
            threw = true;
            cpp_err = "OtherError";
        }
        expect(threw, name + " C++ must throw");
        expect(py_err.find("InvalidInputError") != std::string::npos || py_err.find("Error") != std::string::npos, name + " python must reject");
        expect(cpp_err == "InvalidInputError", name + " C++ error type mismatch: " + cpp_err);
        ++compared;
    }
    std::cout << "[parity] roof error cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_cadence(const std::vector<std::vector<std::string>>& lines) {
    struct Case { std::string name; double lam; double t_ckpt; double wall; };
    std::vector<Case> cases = {
        {"lam0", 0.0, 45.0, 1.0},
        {"lam0p2_45s_1h", 0.2, 45.0, 1.0},
        {"lam0p4_45s_1h_highhaz", 0.4, 45.0, 1.0},
        {"lam0p4_90s_1h_unsafe", 0.4, 90.0, 1.0},
        {"lam0p01_45s_1h", 0.01, 45.0, 1.0},
        {"lam1p0_10s_2h", 1.0, 10.0, 2.0},
        {"lam0p2_45s_4h", 0.2, 45.0, 4.0},
    };

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "CADENCE") continue;
        if (cols.size() != 13) throw TestFailure("bad CADENCE line cols=" + std::to_string(cols.size()));
        const std::string& name = cols[1];
        const Case* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown CADENCE case: " + name);
        const YoungDalyCadence r = compute_young_daly_cadence(found->lam, found->t_ckpt, found->wall);

        expect(nearly_equal(r.lambda_per_hr, parse_double_strict(cols[2])), name + " lambda_per_hr");
        expect(nearly_equal(r.t_ckpt_s, parse_double_strict(cols[3])), name + " t_ckpt_s");
        expect(nearly_equal(r.stage_wall_hr, parse_double_strict(cols[4])), name + " stage_wall_hr");
        expect(r.intra_stage_ckpt_required == parse_bool01(cols[5]), name + " intra_stage_ckpt_required");
        // tau_star_s optional
        if (cols[6] == "None") {
            expect(!r.tau_star_s.has_value(), name + " tau_star_s should be None");
        } else {
            expect(r.tau_star_s.has_value(), name + " tau_star_s should have value");
            expect(nearly_equal(*r.tau_star_s, parse_double_strict(cols[6])), name + " tau_star_s");
        }
        if (cols[7] == "None") {
            expect(!r.tau_star_min.has_value(), name + " tau_star_min should be None");
        } else {
            expect(r.tau_star_min.has_value(), name + " tau_star_min should have value");
            expect(nearly_equal(*r.tau_star_min, parse_double_strict(cols[7])), name + " tau_star_min");
        }
        expect(r.n_ckpts == static_cast<int>(parse_i64_strict(cols[8])), name + " n_ckpts");
        expect(nearly_equal(r.ckpt_overhead_fraction, parse_double_strict(cols[9])), name + " ckpt_overhead_fraction");
        expect(nearly_equal(r.expected_preemption_waste_fraction, parse_double_strict(cols[10])), name + " expected_preemption_waste_fraction");
        expect(r.t_ckpt_safe == parse_bool01(cols[11]), name + " t_ckpt_safe");
        expect(r.high_hazard == parse_bool01(cols[12]), name + " high_hazard");
        ++compared;
    }
    std::cout << "[parity] cadence cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_cadence_errors(const std::vector<std::vector<std::string>>& lines) {
    struct ErrCase { std::string name; double lam; double t_ckpt; double wall; };
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    std::vector<ErrCase> cases = {
        {"lam_nan", NaN, 45.0, 1.0},
        {"lam_neg", -0.1, 45.0, 1.0},
        {"lam_inf", Inf, 45.0, 1.0},
        {"tckpt_nan", 0.2, NaN, 1.0},
        {"tckpt_zero", 0.2, 0.0, 1.0},
        {"wall_nan", 0.2, 45.0, NaN},
        {"wall_zero", 0.2, 45.0, 0.0},
    };
    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "CADENCE_ERR") continue;
        if (cols.size() != 3) throw TestFailure("bad CADENCE_ERR line");
        const std::string& name = cols[1];
        const ErrCase* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown CADENCE_ERR case: " + name);
        bool threw = false;
        try { (void)compute_young_daly_cadence(found->lam, found->t_ckpt, found->wall); }
        catch (const InvalidInputError&) { threw = true; }
        catch (const std::exception&) { threw = true; }
        expect(threw, name + " C++ must throw");
        expect(cols[2].find("InvalidInputError") != std::string::npos || cols[2].find("Error") != std::string::npos, name + " python must reject");
        ++compared;
    }
    std::cout << "[parity] cadence error cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_spot(const std::vector<std::vector<std::string>>& lines) {
    struct Case {
        std::string name;
        std::string mode;
        double lam;
        double t_ckpt;
        double t_boot;
        int s1;
        int s2;
        int st06;
        int n_samples;
        std::int64_t seed;
    };
    std::vector<Case> cases = {
        {"boundary_lowhaz_lam0", "boundary_only", 0.0, 45.0, 30.0, 2200, 3800, 1820, 500, 20270102},
        {"boundary_lam0p005_condgo", "boundary_only", 0.005, 45.0, 30.0, 2200, 3800, 1820, 1000, 20270102},
        {"boundary_lam0p01_hardkill", "boundary_only", 0.01, 45.0, 30.0, 2200, 3800, 1820, 500, 20270102},
        {"boundary_lam0p2_hardkill", "boundary_only", 0.2, 45.0, 30.0, 2200, 3800, 1820, 500, 20270102},
        {"intra_lam0p2_45s", "intra_stage_young_daly", 0.2, 45.0, 30.0, 2200, 3800, 1820, 1000, 20270102},
        {"intra_lam0p4_45s", "intra_stage_young_daly", 0.4, 45.0, 30.0, 2200, 3800, 1820, 1000, 20270102},
        {"intra_lam0p4_90s_unsafe", "intra_stage_young_daly", 0.4, 90.0, 30.0, 2200, 3800, 1820, 500, 20270102},
        {"intra_lam0p8_45s_low_pboth", "intra_stage_young_daly", 0.8, 45.0, 30.0, 2200, 3800, 1820, 1000, 20270102},
        {"ondemand_lam0p8_45s", "intra_stage_ondemand_st06", 0.8, 45.0, 30.0, 2200, 3800, 1820, 1000, 20270102},
        {"ondemand_lam0p4_90s_unsafe", "intra_stage_ondemand_st06", 0.4, 90.0, 30.0, 2200, 3800, 1820, 500, 20270102},
        {"overbudget_s1_failfast", "intra_stage_young_daly", 0.2, 45.0, 30.0, 2201, 3800, 1820, 500, 20270102},
        {"overbudget_s2_failfast", "intra_stage_young_daly", 0.2, 45.0, 30.0, 2200, 3801, 1820, 500, 20270102},
        {"overbudget_st06_failfast", "intra_stage_young_daly", 0.2, 45.0, 30.0, 2200, 3800, 1821, 500, 20270102},
    };

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "SPOT") continue;
        if (cols.size() != 24) throw TestFailure("bad SPOT line cols=" + std::to_string(cols.size()));
        const std::string& name = cols[1];
        const Case* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown SPOT case: " + name);

        const SpotCheckpointPolicyResult r = evaluate_spot_checkpoint_policy(
            found->mode, found->lam, found->t_ckpt, found->t_boot,
            found->s1, found->s2, found->st06, found->n_samples, found->seed);

        expect(r.mode == cols[2], name + " mode");
        expect(nearly_equal(r.lambda_per_hr, parse_double_strict(cols[3])), name + " lambda_per_hr");
        expect(nearly_equal(r.t_ckpt_s, parse_double_strict(cols[4])), name + " t_ckpt_s");
        expect(nearly_equal(r.t_boot_s, parse_double_strict(cols[5])), name + " t_boot_s");
        expect(r.s1_cents == static_cast<int>(parse_i64_strict(cols[6])), name + " s1_cents");
        expect(r.s2_cents == static_cast<int>(parse_i64_strict(cols[7])), name + " s2_cents");
        expect(r.st06_cents == static_cast<int>(parse_i64_strict(cols[8])), name + " st06_cents");
        expect(r.n_samples == static_cast<int>(parse_i64_strict(cols[9])), name + " n_samples");
        expect(r.seed == parse_i64_strict(cols[10]), name + " seed");
        if (cols[11] == "None") {
            expect(!r.tau_star_s.has_value(), name + " tau_star_s should be None");
        } else {
            expect(r.tau_star_s.has_value(), name + " tau_star_s should have value");
            expect(nearly_equal(*r.tau_star_s, parse_double_strict(cols[11])), name + " tau_star_s");
        }
        expect(r.n_ckpts_wave1 == static_cast<int>(parse_i64_strict(cols[12])), name + " n_ckpts_wave1");
        expect(r.n_ckpts_wave2 == static_cast<int>(parse_i64_strict(cols[13])), name + " n_ckpts_wave2");
        expect(nearly_equal(r.p_wave1, parse_double_strict(cols[14])), name + " p_wave1 cpp=" + fmt_double(r.p_wave1) + " py=" + cols[14]);
        expect(nearly_equal(r.p_wave2, parse_double_strict(cols[15])), name + " p_wave2 cpp=" + fmt_double(r.p_wave2) + " py=" + cols[15]);
        expect(nearly_equal(r.p_both, parse_double_strict(cols[16])), name + " p_both cpp=" + fmt_double(r.p_both) + " py=" + cols[16]);
        expect(nearly_equal(r.p_both_gate, parse_double_strict(cols[17])), name + " p_both_gate");
        expect(r.gate_passed == parse_bool01(cols[18]), name + " gate_passed cpp=" + std::to_string(r.gate_passed) + " py=" + cols[18]);
        expect(nearly_equal(r.expected_waste_usd, parse_double_strict(cols[19])), name + " expected_waste_usd cpp=" + fmt_double(r.expected_waste_usd) + " py=" + cols[19]);
        expect(nearly_equal(r.lambda_crit_reference, parse_double_strict(cols[20])), name + " lambda_crit_reference");
        expect(r.t_ckpt_safe == parse_bool01(cols[21]), name + " t_ckpt_safe");
        expect(r.verdict == cols[22], name + " verdict cpp=" + r.verdict + " py=" + cols[22]);
        expect(r.reason == cols[23], name + " reason cpp=" + r.reason + " py=" + cols[23]);
        ++compared;
    }
    std::cout << "[parity] spot cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void compare_spot_errors(const std::vector<std::vector<std::string>>& lines) {
    struct ErrCase {
        std::string name;
        std::string mode;
        double lam;
        double t_ckpt;
        double t_boot;
        int s1 = 2200;
        int s2 = 3800;
        int st06 = 1820;
        int n_samples = 5000;
        std::int64_t seed = 20270102;
    };
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    std::vector<ErrCase> cases = {
        {"bad_mode", "nope", 0.2, 45.0, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"lam_nan", "boundary_only", NaN, 45.0, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"lam_inf", "boundary_only", Inf, 45.0, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"lam_neg", "boundary_only", -1.0, 45.0, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"tckpt_nan", "boundary_only", 0.2, NaN, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"tckpt_zero", "boundary_only", 0.2, 0.0, 30.0, 2200, 3800, 1820, 5000, 20270102},
        {"tboot_neg", "boundary_only", 0.2, 45.0, -1.0, 2200, 3800, 1820, 5000, 20270102},
        {"n_samples_zero", "boundary_only", 0.2, 45.0, 30.0, 2200, 3800, 1820, 0, 20270102},
        {"seed_neg", "boundary_only", 0.2, 45.0, 30.0, 2200, 3800, 1820, 5000, -1},
        {"s1_zero", "boundary_only", 0.2, 45.0, 30.0, 0, 3800, 1820, 5000, 20270102},
    };

    int compared = 0;
    for (const auto& cols : lines) {
        if (cols.empty() || cols[0] != "SPOT_ERR") continue;
        if (cols.size() != 3) throw TestFailure("bad SPOT_ERR line");
        const std::string& name = cols[1];
        const ErrCase* found = nullptr;
        for (const auto& c : cases) { if (c.name == name) { found = &c; break; } }
        if (!found) throw TestFailure("unknown SPOT_ERR case: " + name);
        bool threw = false;
        try {
            (void)evaluate_spot_checkpoint_policy(found->mode, found->lam, found->t_ckpt, found->t_boot,
                                                  found->s1, found->s2, found->st06, found->n_samples, found->seed);
        } catch (const InvalidInputError&) {
            threw = true;
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, name + " C++ must throw");
        expect(cols[2].find("InvalidInputError") != std::string::npos || cols[2].find("Error") != std::string::npos,
               name + " python must reject");
        ++compared;
    }
    std::cout << "[parity] spot error cases compared: " << compared << "\n";
    W139D_CHECK(compared == static_cast<int>(cases.size()));
}

static void run_all(const std::string& repo_root) {
    const std::string source_path =
        "/home/hornung/AI/nemochonk-lab/nemochonk_torch/core_v8_spot_faulttree_youngdaly_and_spine_guard.py";

    check_settings_registry_unique(repo_root);

    const PyLines py = run_python_generator(source_path);
    W139D_CHECK(!py.lines.empty());

    compare_constants(py.lines);
    compare_cliff(py.lines);
    compare_cliff_errors(py.lines);
    compare_roof(py.lines);
    compare_roof_errors(py.lines);
    compare_cadence(py.lines);
    compare_cadence_errors(py.lines);
    compare_spot(py.lines);
    compare_spot_errors(py.lines);

    std::cout << "[parity] total checks=" << g_parity_checks << " mismatches=" << g_mismatches << "\n";
    if (g_mismatches != 0) {
        throw TestFailure("parity mismatches: " + std::to_string(g_mismatches));
    }
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    try {
        const std::string repo_root = find_repo_root();
        std::cout << "[w139d] repo_root=" << repo_root << "\n";
        run_all(repo_root);
        std::cout << "PASS w139_d_trim85_roofline_gate_cpu\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL w139_d_trim85_roofline_gate_cpu: " << e.what() << "\n";
        return 1;
    }
}
