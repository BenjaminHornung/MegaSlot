// W12-3 CPU unit tests for nefon/include/nemochonk_router_thermo.hpp.
// Zero GPU usage, zero external deps (stdlib + env_compat.hpp + header under test).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "env_compat.hpp"
#include "nemochonk_router_thermo.hpp"

namespace rt = hf::nemochonk::router_thermo;

static int g_checks = 0;
static int g_failed = 0;

static void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

static std::vector<uint8_t> make_safetensors(
    const std::string& header_json,
    const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    out.reserve(8u + header_json.size() + payload.size());
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu));
    }
    out.insert(out.end(), header_json.begin(), header_json.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

static rt::RouterThermoOverlay make_valid_overlay(std::size_t n_exp) {
    rt::RouterThermoOverlay ov;
    ov.num_layers = rt::kNumMoeLayers;
    ov.num_experts = n_exp;
    ov.bias_bf16.resize(rt::kNumMoeLayers * n_exp);
    for (std::size_t l = 0u; l < rt::kNumMoeLayers; ++l) {
        ov.inv_tau_fp32[l] = 0.85f + 0.015f * static_cast<float>(l);
        for (std::size_t e = 0u; e < n_exp; ++e) {
            const float val = -0.01f - 0.18f * (static_cast<float>(e) / static_cast<float>(n_exp));
            ov.bias_bf16[l * n_exp + e] = rt::f32_to_bf16_rne(val);
        }
    }
    return ov;
}

static std::vector<uint8_t> make_valid_safetensors_bytes(
    const rt::RouterThermoOverlay& ov,
    bool inv_tau_first,
    const std::string& metadata_json = "") {
    const std::size_t bias_bytes = ov.bias_bytes();
    const std::size_t inv_bytes = ov.inv_tau_bytes();
    std::vector<uint8_t> payload;
    payload.reserve(bias_bytes + inv_bytes);

    std::size_t b0 = 0u, b1 = 0u, i0 = 0u, i1 = 0u;
    if (inv_tau_first) {
        i0 = 0u;
        i1 = inv_bytes;
        b0 = inv_bytes;
        b1 = inv_bytes + bias_bytes;
        for (float v : ov.inv_tau_fp32) rt::append_f32_le(payload, v);
        for (uint16_t b : ov.bias_bf16) rt::append_u16_le(payload, b);
    } else {
        b0 = 0u;
        b1 = bias_bytes;
        i0 = bias_bytes;
        i1 = bias_bytes + inv_bytes;
        for (uint16_t b : ov.bias_bf16) rt::append_u16_le(payload, b);
        for (float v : ov.inv_tau_fp32) rt::append_f32_le(payload, v);
    }

    std::string hdr = "{";
    if (!metadata_json.empty()) {
        hdr += "\"__metadata__\":" + metadata_json + ",";
    }
    hdr += "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28," +
           std::to_string(ov.num_experts) + "],\"data_offsets\":[" +
           std::to_string(b0) + "," + std::to_string(b1) + "]},";
    hdr += "\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[" +
           std::to_string(i0) + "," + std::to_string(i1) + "]}}";
    return make_safetensors(hdr, payload);
}

static void clear_thermo_env() {
    hf::env::unset("NEFON_ROUTER_THERMO");
    hf::env::unset("NEFON_ROUTER_THERMO_PATH");
}

static void test_schema_and_byte_budget() {
    CHECK(rt::kNumMoeLayers == 28u);
    CHECK(rt::kNumExpertsCompact == 352u);
    CHECK(rt::kNumExpertsDefault == 512u);
    CHECK(rt::kInvTauFp32Bytes == 112u);
    CHECK(rt::kDefaultBiasBf16Bytes == 28672u);
    CHECK(rt::kDefaultTotalPayloadBytes == 28784u);
    CHECK(rt::kCompactBiasBf16Bytes == 19712u);
    CHECK(rt::kCompactTotalPayloadBytes == 19824u);
    CHECK(rt::is_supported_expert_count(352u));
    CHECK(rt::is_supported_expert_count(512u));
    CHECK(!rt::is_supported_expert_count(256u));
    CHECK(!rt::is_supported_expert_count(0u));
    CHECK(rt::expected_payload_bytes(512u) == 28784u);
    CHECK(rt::expected_payload_bytes(352u) == 19824u);
    CHECK(std::fabs(rt::kSpecialistDeltaMax - 0.215f) < 1e-7f);
}

static void test_raw_roundtrip_and_size_checks() {
    std::string err;
    for (std::size_t n_exp : {rt::kNumExpertsDefault, rt::kNumExpertsCompact}) {
        const rt::RouterThermoOverlay src = make_valid_overlay(n_exp);
        std::vector<uint8_t> raw;
        CHECK(rt::serialize_router_thermo_raw_bytes(src, raw, &err));
        CHECK(raw.size() == rt::expected_payload_bytes(n_exp));

        rt::RouterThermoOverlay dst;
        CHECK(rt::load_router_thermo_raw_bytes(raw.data(), raw.size(), dst, &err, n_exp));
        CHECK(dst.num_layers == 28u);
        CHECK(dst.num_experts == n_exp);
        CHECK(dst.payload_bytes() == rt::expected_payload_bytes(n_exp));
        CHECK(dst.bias_bf16 == src.bias_bf16);
        CHECK(dst.inv_tau_fp32 == src.inv_tau_fp32);
        CHECK(dst.high_conf_specialist_shift_pp >= 0.0);
        CHECK(dst.high_conf_specialist_shift_pp < rt::kHighConfShiftMaxPpDefault);

        // Wrong expected_num_experts must fail closed.
        const std::size_t other_exp = (n_exp == 512u) ? 352u : 512u;
        CHECK(!rt::load_router_thermo_raw_bytes(raw.data(), raw.size(), dst, &err, other_exp));

        // Truncated or oversized buffers must fail closed.
        CHECK(!rt::load_router_thermo_raw_bytes(raw.data(), raw.size() - 1u, dst, &err));
        raw.push_back(0u);
        CHECK(!rt::load_router_thermo_raw_bytes(raw.data(), raw.size(), dst, &err));
    }

    rt::RouterThermoOverlay dst;
    CHECK(!rt::load_router_thermo_raw_bytes(nullptr, rt::kDefaultTotalPayloadBytes, dst, &err));
}

static void test_safetensors_validation() {
    std::string err;
    const rt::RouterThermoOverlay src512 = make_valid_overlay(512u);
    const rt::RouterThermoOverlay src352 = make_valid_overlay(352u);

    // Valid E=512 with inv_tau first + rich nested __metadata__ (no JsonValue!).
    {
        const std::string meta =
            "{\"schema\":\"moe_router_thermo_v1\",\"note\":\"quote \\\"ok\\\" \\u0041\","
            "\"nested\":{\"a\":[1,2.5e-2,true,false,null]}}";
        const auto st = make_valid_safetensors_bytes(src512, true, meta);
        rt::RouterThermoOverlay dst;
        CHECK(rt::load_router_thermo_safetensors_bytes(st.data(), st.size(), dst, &err, 512u));
        CHECK(dst.payload_bytes() == 28784u);
        CHECK(dst.bias_bf16 == src512.bias_bf16);
        CHECK(dst.inv_tau_fp32 == src512.inv_tau_fp32);
    }

    // Valid E=512 with bias first.
    {
        const auto st = make_valid_safetensors_bytes(src512, false);
        rt::RouterThermoOverlay dst;
        CHECK(rt::load_router_thermo_safetensors_bytes(st.data(), st.size(), dst, &err, 512u));
        CHECK(dst.bias_bf16 == src512.bias_bf16);
        CHECK(dst.inv_tau_fp32 == src512.inv_tau_fp32);
    }

    // Valid E=352 compact overlay.
    {
        const auto st = make_valid_safetensors_bytes(src352, true);
        rt::RouterThermoOverlay dst;
        CHECK(rt::load_router_thermo_safetensors_bytes(st.data(), st.size(), dst, &err, 352u));
        CHECK(dst.payload_bytes() == 19824u);
        CHECK(dst.bias_bf16 == src352.bias_bf16);
        CHECK(dst.inv_tau_fp32 == src352.inv_tau_fp32);
    }

    // Truncated prefix / header / extra trailing byte.
    {
        const auto st = make_valid_safetensors_bytes(src512, true);
        rt::RouterThermoOverlay dst;
        CHECK(!rt::load_router_thermo_safetensors_bytes(st.data(), 4u, dst, &err));
        CHECK(!rt::load_router_thermo_safetensors_bytes(st.data(), 20u, dst, &err));
        CHECK(!rt::load_router_thermo_safetensors_bytes(st.data(), st.size() - 1u, dst, &err));
        auto padded = st;
        padded.push_back(0x00u);
        CHECK(!rt::load_router_thermo_safetensors_bytes(padded.data(), padded.size(), dst, &err));
    }

    // Negative schema cases: missing tensor, extra tensor, duplicate key, wrong dtype, wrong shape,
    // overlapping offsets, gap in offsets, malformed JSON, trailing JSON garbage.
    const std::vector<uint8_t> payload512(rt::kDefaultTotalPayloadBytes, 0u);
    const std::vector<std::string> bad_headers = {
        // Missing inv_tau
        "{\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[0,28672]}}",
        // Extra tensor
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[112,28784]},"
        "\"extra\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        // Duplicate key
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[112,28784]}}",
        // Wrong bias dtype
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"F32\",\"shape\":[28,512],\"data_offsets\":[112,28784]}}",
        // Wrong inv_tau dtype
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"BF16\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[112,28784]}}",
        // Wrong expert count (256 not in {352, 512})
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,256],\"data_offsets\":[112,28784]}}",
        // Wrong layer count
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[27],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[112,28784]}}",
        // Overlapping data_offsets
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[64,28736]}}",
        // Gap in data_offsets
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[113,28785]}}",
        // Trailing garbage after '}'
        "{\"router.thermo.inv_tau_fp32\":{\"dtype\":\"F32\",\"shape\":[28],\"data_offsets\":[0,112]},"
        "\"router.thermo.bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[28,512],\"data_offsets\":[112,28784]}}x",
        // Malformed JSON
        "{not valid json"
    };
    for (const auto& bh : bad_headers) {
        const auto bytes = make_safetensors(bh, payload512);
        rt::RouterThermoOverlay dst;
        CHECK(!rt::load_router_thermo_safetensors_bytes(bytes.data(), bytes.size(), dst, &err));
    }
}

static void test_nan_inf_and_bounds_fail_closed() {
    std::string err;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float ninf_v = -std::numeric_limits<float>::infinity();

    // Bias NaN / +Inf / -Inf (BF16).
    for (uint16_t bad_bf16 : {uint16_t{0x7FC0u}, uint16_t{0x7F80u}, uint16_t{0xFF80u}}) {
        auto ov = make_valid_overlay(512u);
        ov.bias_bf16[1337u] = bad_bf16;
        CHECK(!rt::validate_router_thermo_overlay(ov, {}, &err));

        const auto st = make_valid_safetensors_bytes(ov, true);
        rt::RouterThermoOverlay dst;
        CHECK(!rt::load_router_thermo_safetensors_bytes(st.data(), st.size(), dst, &err));
    }

    // inv_tau NaN / +Inf / -Inf / out-of-range (< 0.5 or > 2.0).
    for (float bad_it : {nan_v, inf_v, ninf_v, 0.499f, 2.001f, 0.0f, -1.0f}) {
        auto ov = make_valid_overlay(512u);
        ov.inv_tau_fp32[17u] = bad_it;
        CHECK(!rt::validate_router_thermo_overlay(ov, {}, &err));

        const auto st = make_valid_safetensors_bytes(ov, true);
        rt::RouterThermoOverlay dst;
        CHECK(!rt::load_router_thermo_safetensors_bytes(st.data(), st.size(), dst, &err));
    }

    // Positive bias must fail closed.
    {
        auto ov = make_valid_overlay(512u);
        ov.bias_bf16[42u] = rt::f32_to_bf16_rne(0.01f);
        CHECK(!rt::validate_router_thermo_overlay(ov, {}, &err));
    }

    // High-confidence specialist shift >= 0.2 pp must fail closed.
    {
        auto ov = make_valid_overlay(512u);
        // At margin = 9.0, sigmoid(9.0) - sigmoid(9.0 - 4.0) ~= 0.656 pp >= 0.2 pp.
        ov.bias_bf16[0u] = rt::f32_to_bf16_rne(-4.0f);
        CHECK(!rt::validate_router_thermo_overlay(ov, {}, &err));
    }

    // Raw loader rejects NaN in inv_tau without touching destination overlay.
    {
        auto good = make_valid_overlay(512u);
        std::vector<uint8_t> raw;
        CHECK(rt::serialize_router_thermo_raw_bytes(good, raw, &err));
        rt::RouterThermoOverlay dst;
        CHECK(rt::load_router_thermo_raw_bytes(raw.data(), raw.size(), dst, &err));
        const uint32_t nan_bits = 0x7FC00000u;
        std::memcpy(raw.data() + rt::kDefaultBiasBf16Bytes + 4u, &nan_bits, sizeof(uint32_t));
        rt::RouterThermoOverlay unchanged = dst;
        CHECK(!rt::load_router_thermo_raw_bytes(raw.data(), raw.size(), unchanged, &err));
        CHECK(unchanged.inv_tau_fp32 == dst.inv_tau_fp32);
    }
}

static void test_packet15_specialist_cosine_gate() {
    // Verify Packet #15 T10-T11 exact MSE crossover: v1=0.04, v2=0.16 -> |delta*| ~= 0.2148.
    constexpr double v1 = 0.04;
    constexpr double v2 = 0.16;
    constexpr double w_rel = v1 / (v1 + v2);  // 0.20
    constexpr double w_uni = 0.50;
    CHECK(rt::moe_specialist_mse(v1, v2, 0.20, w_rel) <
          rt::moe_specialist_mse(v1, v2, 0.20, w_uni));
    CHECK(rt::moe_specialist_mse(v1, v2, 0.22, w_rel) >
          rt::moe_specialist_mse(v1, v2, 0.22, w_uni));
    const double w_opt = rt::moe_specialist_optimal_weight(v1, v2, 0.22);
    CHECK(rt::moe_specialist_mse(v1, v2, 0.22, w_opt) <
          rt::moe_specialist_mse(v1, v2, 0.22, w_rel));

    // Scalar delta gate (|delta| <= 0.215).
    CHECK(!rt::is_specialist_protected_delta(0.0f));
    CHECK(!rt::is_specialist_protected_delta(0.215f));
    CHECK(!rt::is_specialist_protected_delta(-0.215f));
    CHECK(rt::is_specialist_protected_delta(0.2151f));
    CHECK(rt::is_specialist_protected_delta(-0.2151f));
    CHECK(rt::is_specialist_protected_delta(std::numeric_limits<float>::quiet_NaN()));
    CHECK(rt::is_specialist_protected_delta(std::numeric_limits<float>::infinity()));

    CHECK(rt::gate_bias_by_specialist_delta(-0.10f, 0.15f) == -0.10f);
    CHECK(rt::gate_bias_by_specialist_delta(-0.10f, 0.215f) == -0.10f);
    CHECK(rt::gate_bias_by_specialist_delta(-0.10f, 0.216f) == 0.0f);
    CHECK(rt::gate_bias_by_specialist_delta(-0.10f, -0.30f) == 0.0f);
    CHECK(rt::gate_bias_by_specialist_delta(-0.10f, std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(rt::gate_bias_by_specialist_delta(std::numeric_limits<float>::quiet_NaN(), 0.05f) == 0.0f);

    // Cosine-similarity gate equivalence: cos >= 1 - 0.5 * 0.215^2 passes, below zeroes.
    const float cos_pass = rt::kSpecialistMinCosSim + 0.001f;
    const float cos_fail = rt::kSpecialistMinCosSim - 0.001f;
    CHECK(rt::gate_bias_by_cosine_sim(-0.12f, cos_pass) == -0.12f);
    CHECK(rt::gate_bias_by_cosine_sim(-0.12f, cos_fail) == 0.0f);
    CHECK(rt::gate_bias_by_cosine_sim(-0.12f, 1.05f) == 0.0f);
    CHECK(rt::gate_bias_by_cosine_sim(-0.12f, std::numeric_limits<float>::quiet_NaN()) == 0.0f);

    // Symmetric & reliability bias clamp helpers.
    CHECK(std::fabs(rt::clamp_specialist_delta_f32(0.50f) - 0.215f) < 1e-7f);
    CHECK(std::fabs(rt::clamp_specialist_delta_f32(-0.50f) + 0.215f) < 1e-7f);
    CHECK(std::fabs(rt::clamp_specialist_delta_f32(-0.11f) + 0.11f) < 1e-7f);
    CHECK(rt::clamp_specialist_delta_f32(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(std::fabs(rt::clamp_reliability_bias_f32(-0.40f) + 0.215f) < 1e-7f);
    CHECK(rt::clamp_reliability_bias_f32(0.05f) == 0.0f);

    // Full overlay Cosine-Gate pass (delta vector + cosine vector).
    {
        auto ov = make_valid_overlay(512u);
        std::vector<float> deltas(ov.bias_bf16.size(), 0.05f);
        deltas[0u] = 0.215f;     // boundary: NOT protected
        deltas[1u] = 0.216f;     // protected
        deltas[511u] = -0.35f;   // protected
        deltas[1024u] = std::numeric_limits<float>::quiet_NaN();  // protected (fail closed)

        const uint16_t saved0 = ov.bias_bf16[0u];
        const std::size_t gated = rt::apply_specialist_cosine_gate(ov, deltas.data(), deltas.size());
        CHECK(gated == 3u);
        CHECK(ov.specialist_gated_count == 3u);
        CHECK(ov.bias_bf16[0u] == saved0);
        CHECK(ov.bias_bf16[1u] == 0u);
        CHECK(ov.bias_bf16[511u] == 0u);
        CHECK(ov.bias_bf16[1024u] == 0u);

        std::vector<float> cosines(ov.bias_bf16.size(), 0.995f);
        cosines[2u] = 0.95f;     // protected
        cosines[10u] = 0.80f;    // protected
        const std::size_t gated_cos =
            rt::apply_specialist_cosine_gate_from_cos(ov, cosines.data(), cosines.size());
        CHECK(gated_cos == 2u);
        CHECK(ov.bias_bf16[2u] == 0u);
        CHECK(ov.bias_bf16[10u] == 0u);
    }

    // Policy enforce_bias_delta_cap rejects |bias| > 0.215 fail-closed.
    {
        auto ov = make_valid_overlay(512u);
        ov.bias_bf16[5u] = rt::f32_to_bf16_rne(-0.30f);
        std::string err;
        rt::ValidationPolicy strict;
        strict.enforce_bias_delta_cap = true;
        CHECK(!rt::validate_router_thermo_overlay(ov, strict, &err));
        rt::ValidationPolicy default_pol;
        CHECK(rt::validate_router_thermo_overlay(ov, default_pol, &err));
    }
}

// -----------------------------------------------------------------------------
// Packet #15 Post-Top-k Wiener Gate (Opus 5.6 verified theorem `wiener_gate_optimal`)
// -----------------------------------------------------------------------------

// FP64 reference: exact Bayes-optimal shrinkage 1 / (1 + v_e / ||f_e||^2) rounded to FP32.
static float wiener_ref_f64(float v_e, float norm2_e) {
    return static_cast<float>(1.0 / (1.0 + static_cast<double>(v_e) / static_cast<double>(norm2_e)));
}

static bool rel_close(float a, float b, float rel_tol) {
    if (a == b) return true;
    const float diff = std::fabs(a - b);
    return diff <= rel_tol * std::max(std::fabs(a), std::fabs(b));
}

static void test_packet15_post_topk_wiener_multiplier() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float flt_max = std::numeric_limits<float>::max();
    CHECK(rt::kWienerMinSignalNorm2 == 1e-12f);

    // v_e = 0 is an exact identity, regardless of the signal norm.
    CHECK(rt::post_topk_wiener_multiplier(0.0f, 1.0f) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(-0.0f, 1.0f) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(0.0f, flt_max) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(0.0f, 1e-6f) == 1.0f);

    // Negative variance is invalid: fail closed.
    CHECK(rt::post_topk_wiener_multiplier(-1.0f, 1.0f) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(-1e-30f, 1.0f) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(-inf_v, 1.0f) == 1.0f);

    // NaN / +Inf variance fails closed to exactly 1.0f (never collapses to 0).
    CHECK(rt::post_topk_wiener_multiplier(nan_v, 1.0f) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(inf_v, 1.0f) == 1.0f);

    // ||f_e||^2 guards: NaN / Inf / negative / zero / below the 1e-12 floor fail closed.
    for (float bad_norm2 : {nan_v, inf_v, -inf_v, -1.0f, 0.0f, -0.0f, 1e-13f, -1e-13f}) {
        CHECK(rt::post_topk_wiener_multiplier(0.5f, bad_norm2) == 1.0f);
    }
    CHECK(rt::post_topk_wiener_multiplier(0.5f, rt::kWienerMinSignalNorm2) == 1.0f);
    CHECK(rt::post_topk_wiener_multiplier(
              0.5f, std::nextafter(rt::kWienerMinSignalNorm2, 1.0f)) < 1.0f);

    // Exact values: bit-identical to norm2 / (norm2 + v_e) and to the exact 1 / (1 + v_e / norm2_e)
    // within float rounding. Always in (0, 1] (an unrepresentably small optimum may round to 1 or +0).
    const float vs[] = {1e-6f, 0.01f, 0.25f, 1.0f, 3.0f, 10.0f, 1e3f, 1e6f, 1e20f};
    const float n2s[] = {1e-6f, 0.02f, 0.5f, 1.0f, 2.0f, 7.5f, 100.0f, 1e4f, 1e12f, 1e30f};
    for (float v : vs) {
        for (float n2 : n2s) {
            const float m = rt::post_topk_wiener_multiplier(v, n2);
            CHECK(m == n2 / (n2 + v));
            CHECK(rel_close(m, wiener_ref_f64(v, n2), 3e-7f));
            CHECK(m > 0.0f && m <= 1.0f);
        }
    }

    // Monotone in v_e and (up to rounding) a pure function of the ratio v_e / norm2_e.
    for (float r : {0.1f, 1.0f, 4.0f}) {
        for (float s : {1e-6f, 1.0f, 1e6f, 1e20f}) {
            CHECK(rel_close(rt::post_topk_wiener_multiplier(r * s, s), 1.0f / (1.0f + r), 3e-7f));
        }
    }
    float prev = 1.0f;
    for (float v : {0.01f, 0.1f, 1.0f, 10.0f, 100.0f, 1e4f}) {
        const float m = rt::post_topk_wiener_multiplier(v, 1.0f);
        CHECK(m < prev);
        prev = m;
    }

    // Large v_e shrinks toward 0 (never negative, never NaN).
    CHECK(rel_close(rt::post_topk_wiener_multiplier(1e6f, 1.0f), 9.99999e-7f, 3e-7f));
    CHECK(rt::post_topk_wiener_multiplier(1e6f, 1.0f) < rt::post_topk_wiener_multiplier(1.0f, 1.0f));
    const float m_huge = rt::post_topk_wiener_multiplier(flt_max, 1.0f);
    CHECK(m_huge > 0.0f);
    CHECK(m_huge < 1e-37f);
    CHECK(m_huge == 1.0f / flt_max);
    CHECK(rt::post_topk_wiener_multiplier(flt_max, 1e-11f) == 0.0f);  // optimum unrepresentable -> +0

    // Overflow safety: when norm2 + v_e would round to +Inf the multiplier must NOT collapse to 0.
    CHECK(rel_close(rt::post_topk_wiener_multiplier(flt_max, flt_max), 0.5f, 3e-7f));
    CHECK(rel_close(rt::post_topk_wiener_multiplier(flt_max, 0.5f * flt_max), 1.0f / 3.0f, 3e-7f));
    CHECK(rel_close(rt::post_topk_wiener_multiplier(0.5f * flt_max, flt_max), 2.0f / 3.0f, 3e-7f));

    // Bayes-optimality: s* minimizes MSE(s) = s^2 v + (1 - s)^2 ||f||^2 (c = 1, v_0 = ||f||^2),
    // i.e. s* is the exact stationary point ||f||^2 / (||f||^2 + v) with MSE(s*) < v = MSE(1).
    {
        std::mt19937 rng(20261226u);
        std::uniform_real_distribution<float> v_dist(1e-4f, 1e3f);
        std::uniform_real_distribution<float> n2_dist(1e-3f, 1e3f);
        for (int t = 0; t < 2000; ++t) {
            const float v = v_dist(rng);
            const float n2 = n2_dist(rng);
            const float s = rt::post_topk_wiener_multiplier(v, n2);
            const double vd = static_cast<double>(v);
            const double n2d = static_cast<double>(n2);
            auto mse = [&](double x) { return x * x * vd + (1.0 - x) * (1.0 - x) * n2d; };
            const double mse_star = mse(static_cast<double>(s));
            CHECK(mse_star < mse(1.0));
            CHECK(mse_star <= mse(static_cast<double>(std::nextafter(s, 0.0f))) + 1e-9);
            CHECK(mse_star <= mse(static_cast<double>(std::nextafter(s, 1.0f))) + 1e-9);
        }
    }
}

static void test_packet15_post_topk_wiener_apply() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    constexpr int kK = static_cast<int>(rt::kTopK);

    // 1) Exact Top-k mixing-weight shrinkage with an untouched selection for E = 512 and E = 352.
    for (std::size_t n_exp : {rt::kNumExpertsDefault, rt::kNumExpertsCompact}) {
        std::mt19937 rng(20261227u + static_cast<uint32_t>(n_exp));
        std::normal_distribution<float> logit_dist(0.0f, 1.0f);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        std::vector<float> logits(n_exp), noise(n_exp), norm2(n_exp);
        for (std::size_t e = 0u; e < n_exp; ++e) {
            logits[e] = logit_dist(rng);
            noise[e] = (uni(rng) < 0.25f) ? 0.0f : uni(rng) * 0.5f;
            norm2[e] = std::exp(6.0f * uni(rng) - 3.0f);
        }

        // Exact Top-10 by raw router logit (stable on expert index).
        std::vector<int32_t> order(n_exp);
        for (std::size_t e = 0u; e < n_exp; ++e) order[e] = static_cast<int32_t>(e);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
        });
        std::vector<int32_t> ids(order.begin(), order.begin() + kK);
        const std::vector<int32_t> ids0 = ids;

        // Softmax over the selected logits = un-gated mixing weights.
        float zmax = -inf_v;
        for (int i = 0; i < kK; ++i) {
            zmax = std::max(zmax, logits[ids[i]]);
        }
        std::vector<float> w(kK, 0.0f);
        double zsum = 0.0;
        for (int i = 0; i < kK; ++i) {
            w[i] = std::exp(logits[ids[i]] - zmax);
            zsum += static_cast<double>(w[i]);
        }
        for (int i = 0; i < kK; ++i) {
            w[i] = static_cast<float>(w[i] / zsum);
        }
        const std::vector<float> w0 = w;

        int expected_shrunk = 0;
        for (int i = 0; i < kK; ++i) {
            if (norm2[ids[i]] / (norm2[ids[i]] + noise[ids[i]]) < 1.0f) ++expected_shrunk;
        }

        const int shrunk = rt::apply_post_topk_wiener_weights(
            w.data(), ids.data(), kK, noise.data(), norm2.data(), /*renormalize=*/false,
            static_cast<int>(n_exp));
        CHECK(shrunk == expected_shrunk);
        CHECK(shrunk > 0);
        CHECK(ids == ids0);  // selection identity: ids and slot order untouched
        for (int i = 0; i < kK; ++i) {
            const std::size_t e = static_cast<std::size_t>(ids[i]);
            CHECK(w[i] == w0[i] * (norm2[e] / (norm2[e] + noise[e])));
            CHECK(rel_close(w[i], w0[i] * wiener_ref_f64(noise[e], norm2[e]), 3e-7f));
            CHECK(w[i] > 0.0f);
            CHECK(w[i] <= w0[i]);
            if (noise[e] == 0.0f) {
                CHECK(w[i] == w0[i]);  // v_e = 0 identity
            }
        }

        // Default num_experts (0 -> cap 512) gives bit-identical results.
        std::vector<float> w_def = w0;
        std::vector<int32_t> ids_def = ids0;
        CHECK(rt::apply_post_topk_wiener_weights(
                  w_def.data(), ids_def.data(), kK, noise.data(), norm2.data()) == shrunk);
        CHECK(w_def == w);
        CHECK(ids_def == ids0);
    }

    // 2) Missing statistics tables and an all-zero variance table => exact identity.
    {
        const int32_t ids[kK] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<float> noise(kK, 1.0f), norm2(kK, 1.0f);
        std::vector<float> w(kK, 0.1f);
        const std::vector<float> w0 = w;
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, kK, nullptr, nullptr) == 0);
        CHECK(w == w0);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, kK, nullptr, norm2.data()) == 0);
        CHECK(w == w0);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, kK, noise.data(), nullptr) == 0);
        CHECK(w == w0);
        std::fill(noise.begin(), noise.end(), 0.0f);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, kK, noise.data(), norm2.data()) == 0);
        CHECK(w == w0);
    }

    // 3) Bounds: out-of-range ids fail closed for E = 512 (default + explicit) and E = 352.
    {
        const int32_t ids[5] = {511, 512, 700, -1, 0};
        const std::vector<float> w_shrunk = {0.1f, 0.2f, 0.2f, 0.2f, 0.1f};
        std::vector<float> tab(512, 1.0f);  // v_e = norm2_e = 1 => multiplier exactly 0.5
        std::vector<float> w(5, 0.2f);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 5, tab.data(), tab.data()) == 2);
        CHECK(w == w_shrunk);
        w.assign(5, 0.2f);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 5, tab.data(), tab.data(), false, 512) == 2);
        CHECK(w == w_shrunk);
        w.assign(5, 0.2f);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 5, tab.data(), tab.data(), false, 352) == 1);
        CHECK(w == (std::vector<float>{0.2f, 0.2f, 0.2f, 0.2f, 0.1f}));
    }

        // 4) NaN / Inf / negative / zero weights fail closed (multiplier 1.0f, weight left unchanged).
    {
        const int32_t ids[5] = {0, 1, 2, 3, 4};
        std::vector<float> w = {nan_v, inf_v, -0.5f, 0.25f, 0.0f};
        const std::vector<float> tab(8, 1.0f);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 5, tab.data(), tab.data()) == 1);
        CHECK(std::isnan(w[0]));
        CHECK(w[1] == inf_v);
        CHECK(w[2] == -0.5f);
        CHECK(w[3] == 0.125f);
        CHECK(w[4] == 0.0f);
    }

    // 5) Invalid arguments => -1 and nothing is touched.
    {
        const int32_t ids[2] = {0, 1};
        std::vector<float> w = {0.6f, 0.4f};
        const std::vector<float> tab(8, 1.0f);
        CHECK(rt::apply_post_topk_wiener_weights(nullptr, ids, 2, tab.data(), tab.data()) == -1);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), nullptr, 2, tab.data(), tab.data()) == -1);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 0, tab.data(), tab.data()) == -1);
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, -7, tab.data(), tab.data()) == -1);
        CHECK(w == (std::vector<float>{0.6f, 0.4f}));
    }

    // 6) Large v_e shrinks toward 0 but stays finite and non-negative; single-slot k = 1.
    {
        const int32_t ids[3] = {0, 1, 2};
        const float noise[8] = {1e6f, 1e12f, std::numeric_limits<float>::max(),
                                1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        const float norm2[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> w = {1.0f, 1.0f, 1.0f};
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 3, noise, norm2) == 3);
        CHECK(rel_close(w[0], 9.99999e-7f, 3e-7f));
        CHECK(rel_close(w[1], 9.99999999997e-13f, 3e-7f));
        CHECK(w[2] >= 0.0f && w[2] < 1e-37f);
        float w1 = 0.75f;
        const int32_t id1 = 0;
        CHECK(rt::apply_post_topk_wiener_weights(&w1, &id1, 1, noise, norm2) == 1);
        CHECK(rel_close(w1, 0.75f * wiener_ref_f64(1e6f, 1.0f), 3e-7f));
        // Exact table bound: with num_experts = 3 the id 7 is rejected (fail closed, no table read).
        w1 = 0.75f;
        const int32_t id_oob = 7;
        CHECK(rt::apply_post_topk_wiener_weights(&w1, &id_oob, 1, noise, norm2, false, 3) == 0);
        CHECK(w1 == 0.75f);
    }

    // 7) Renormalization (opt-in): sum -> 1 with the relative shrinkage ratios preserved.
    {
        const int32_t ids[3] = {0, 1, 2};
        const float noise[3] = {0.0f, 1.0f, 3.0f};
        const float norm2[3] = {1.0f, 1.0f, 1.0f};  // multipliers {1, 0.5, 0.25}
        std::vector<float> w = {0.5f, 0.3f, 0.2f};
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 3, noise, norm2) == 2);
        CHECK(w == (std::vector<float>{0.5f, 0.15f, 0.05f}));  // default keeps the exact shrinkage mass
        w = {0.5f, 0.3f, 0.2f};
        CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids, 3, noise, norm2, /*renormalize=*/true) == 2);
        const float sum = (w[0] + w[1]) + w[2];
        CHECK(std::fabs(sum - 1.0f) < 1e-6f);
        CHECK(rel_close(w[0], 5.0f / 7.0f, 1e-6f));
        CHECK(rel_close(w[1], 1.5f / 7.0f, 1e-6f));
        CHECK(rel_close(w[2], 0.5f / 7.0f, 1e-6f));
        CHECK(rel_close(w[1] / w[0], 0.3f, 1e-6f));
        CHECK(rel_close(w[2] / w[0], 0.1f, 1e-6f));

        // Fail-closed renormalize: zero / NaN-contaminated sums are skipped (no NaN/Inf written).
        std::vector<float> wz = {0.0f, 0.0f, 0.0f};
        CHECK(rt::apply_post_topk_wiener_weights(wz.data(), ids, 3, noise, norm2, true) == 0);
        CHECK(wz == (std::vector<float>{0.0f, 0.0f, 0.0f}));
        std::vector<float> wn = {nan_v, 0.3f, 0.2f};
        CHECK(rt::apply_post_topk_wiener_weights(wn.data(), ids, 3, noise, norm2, true) == 2);
        CHECK(std::isnan(wn[0]));
        CHECK(wn[1] == 0.15f);
        CHECK(wn[2] == 0.05f);
    }
}

// The gate must run AFTER Top-k on the mixing weights only: biasing the selection key
// drops rare low-norm specialists from the selection (+15.8% to +39.4% error).
static void test_packet15_wiener_gate_after_topk_never_on_key() {
    constexpr int E = 12;
    constexpr int kK = 10;
    // 10 hot generalists + 2 rare low-norm specialists A (idx 9, last Top-k slot) and B (idx 11, out).
    float logits[E] = {3.0f, 2.9f, 2.8f, 2.7f, 2.6f, 2.5f, 2.4f, 2.3f, 2.2f, 2.0f, 1.0f, 1.9f};
    float noise[E];
    float norm2[E];
    for (int e = 0; e < E; ++e) {
        noise[e] = 0.015625f;  // generalists: v = 1/64
        norm2[e] = 4.0f;       // ||f||^2 = 4  => multiplier 4 / 4.015625
    }
    noise[9] = 0.1875f;
    norm2[9] = 0.0625f;       // specialist A: multiplier exactly 0.0625 / 0.25 = 0.25
    noise[11] = 0.1875f;
    norm2[11] = 0.0625f;      // specialist B

    auto topk = [&](const float* key, std::vector<int32_t>& out_ids) {
        std::vector<int32_t> order(static_cast<std::size_t>(E));
        for (int e = 0; e < E; ++e) order[static_cast<std::size_t>(e)] = static_cast<int32_t>(e);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return key[static_cast<std::size_t>(a)] > key[static_cast<std::size_t>(b)];
        });
        out_ids.assign(order.begin(), order.begin() + kK);
    };

    std::vector<int32_t> ids;
    topk(logits, ids);
    const std::vector<int32_t> ids0 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(ids == ids0);  // specialist A is selected by the raw logits, B is not

    std::vector<float> w(kK, 0.0f);
    double zsum = 0.0;
    for (int i = 0; i < kK; ++i) {
        w[i] = std::exp(logits[ids[i]] - 3.0f);
        zsum += static_cast<double>(w[i]);
    }
    for (int i = 0; i < kK; ++i) {
        w[i] = static_cast<float>(w[i] / zsum);
    }
    const std::vector<float> w0 = w;

    // Correct usage (post-Top-k): weights shrink, the Top-k selection identity is preserved.
    CHECK(rt::apply_post_topk_wiener_weights(w.data(), ids.data(), kK, noise, norm2) == kK);
    CHECK(ids == ids0);
    CHECK(w[9] == w0[9] * 0.25f);  // specialist A keeps its slot, only its mixing weight shrinks
    for (int i = 0; i < 9; ++i) {
        CHECK(rel_close(w[i], w0[i] * wiener_ref_f64(0.015625f, 4.0f), 3e-7f));
    }

    // Theorem hazard: the same multiplier on the SELECTION KEY drops specialist A
    // (2.0 * 0.25 = 0.5 < 1.0 * 0.9961) in favour of the 11th generalist.
    float key[E];
    for (int e = 0; e < E; ++e) {
        key[e] = logits[e] * rt::post_topk_wiener_multiplier(noise[e], norm2[e]);
    }
    std::vector<int32_t> ids_misuse;
    topk(key, ids_misuse);
    CHECK(ids_misuse != ids0);
    CHECK(std::find(ids_misuse.begin(), ids_misuse.end(), 9) == ids_misuse.end());
    CHECK(std::find(ids_misuse.begin(), ids_misuse.end(), 10) != ids_misuse.end());
}

static void test_fold_policy_bounds_fail_closed() {
    std::string err;
    const std::vector<float> w_orig = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint16_t ok_bias[2] = {0u, rt::f32_to_bf16_rne(-0.05f)};
    std::vector<float> W;
    std::vector<float> b;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();

    auto run = [&](const rt::ValidationPolicy& pol) {
        W = w_orig;
        b = {0.0f, 0.0f};
        return rt::fold_router_thermo_into_gate_weights(
            W.data(), b.data(), nullptr, ok_bias, 1.0f, 2u, 2u, &err, pol);
    };

    // NaN policy bounds used to make the inv_tau range check vacuous: must fail closed now.
    {
        rt::ValidationPolicy pol;
        pol.inv_tau_max = nan_v;
        CHECK(!run(pol));
        CHECK(W == w_orig);
        CHECK(b == (std::vector<float>{0.0f, 0.0f}));
        CHECK(!err.empty());
    }
    {
        rt::ValidationPolicy pol;
        pol.inv_tau_min = nan_v;
        CHECK(!run(pol));
        CHECK(W == w_orig);
    }
    {
        rt::ValidationPolicy pol;
        pol.inv_tau_max = std::numeric_limits<float>::infinity();
        CHECK(!run(pol));
        CHECK(W == w_orig);
    }
    {
        rt::ValidationPolicy pol;
        pol.inv_tau_min = 0.0f;  // outside the hard (0, 1] safety bound
        CHECK(!run(pol));
        CHECK(W == w_orig);
    }
    {
        rt::ValidationPolicy pol;
        pol.specialist_delta_max = nan_v;
        CHECK(!run(pol));
        CHECK(W == w_orig);
    }
    {
        rt::ValidationPolicy pol;
        pol.specialist_delta_max = -1.0f;
        CHECK(!run(pol));
        CHECK(W == w_orig);
    }

    // A sane wider policy still folds (inv_tau_l = 1.0 leaves the weights bit-identical).
    {
        rt::ValidationPolicy pol;
        pol.inv_tau_min = 0.25f;
        pol.inv_tau_max = 4.0f;
        err.clear();
        CHECK(run(pol));
        CHECK(W == w_orig);
        CHECK(b[0] == 0.0f);
        CHECK(b[1] == rt::bf16_to_f32(ok_bias[1]));
        CHECK(err.empty());
    }
}

static void test_apply_and_weight_fold_equivalence() {
    std::mt19937 rng(20261224u);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::string err;

    for (std::size_t n_exp : {rt::kNumExpertsDefault, rt::kNumExpertsCompact}) {
        constexpr std::size_t kHidden = 32u;
        const auto ov = make_valid_overlay(n_exp);
        const std::size_t layer = (n_exp == 512u) ? 2u : 19u;
        const uint16_t* b_row = ov.bias_row(layer);
        const float inv_tau = ov.inv_tau(layer);

        std::vector<float> W(n_exp * kHidden);
        std::vector<float> orig_bias(n_exp);
        std::vector<float> x(kHidden);
        for (float& w : W) w = dist(rng);
        for (float& b : orig_bias) b = dist(rng) * 0.2f;
        for (float& v : x) v = dist(rng);

        // Runtime reference path WITH orig_bias.
        std::vector<float> z_raw(n_exp, 0.0f);
        for (std::size_t e = 0u; e < n_exp; ++e) {
            float acc = orig_bias[e];
            for (std::size_t d = 0u; d < kHidden; ++d) {
                acc += W[e * kHidden + d] * x[d];
            }
            z_raw[e] = acc;
        }
        std::vector<float> z_ref_out(n_exp, 0.0f);
        rt::apply_router_thermo_f32(z_raw.data(), b_row, inv_tau, n_exp, z_ref_out.data());
        std::vector<float> z_ref_in = z_raw;
        rt::apply_router_thermo_f32(z_ref_in.data(), b_row, inv_tau, n_exp);
        CHECK(z_ref_in == z_ref_out);

        // Boot-time folded path (separate out buffer).
        std::vector<float> W_fold = W;
        std::vector<float> b_fold(n_exp, 0.0f);
        CHECK(rt::fold_router_thermo_layer_into_gate_weights(
            ov, layer, W_fold.data(), b_fold.data(), orig_bias.data(), kHidden, &err));

        float max_abs_diff = 0.0f;
        for (std::size_t e = 0u; e < n_exp; ++e) {
            float acc = b_fold[e];
            for (std::size_t d = 0u; d < kHidden; ++d) {
                acc += W_fold[e * kHidden + d] * x[d];
            }
            max_abs_diff = std::max(max_abs_diff, std::fabs(acc - z_ref_out[e]));
        }
        CHECK(max_abs_diff < 1e-5f);

        // In-place aliasing (orig_gate_bias == gate_bias_out).
        std::vector<float> W_alias = W;
        std::vector<float> b_alias = orig_bias;
        CHECK(rt::fold_router_thermo_into_gate_weights(
            W_alias.data(), b_alias.data(), b_alias.data(), b_row, inv_tau, n_exp, kHidden, &err));
        CHECK(W_alias == W_fold);
        CHECK(b_alias == b_fold);

        // orig_gate_bias == nullptr path.
        std::vector<float> z_nobias(n_exp, 0.0f);
        for (std::size_t e = 0u; e < n_exp; ++e) {
            float acc = 0.0f;
            for (std::size_t d = 0u; d < kHidden; ++d) {
                acc += W[e * kHidden + d] * x[d];
            }
            z_nobias[e] = acc;
        }
        rt::apply_router_thermo_f32(z_nobias.data(), b_row, inv_tau, n_exp);

        std::vector<float> W_nb = W;
        std::vector<float> b_nb(n_exp, 0.0f);
        CHECK(rt::fold_router_thermo_into_gate_weights(
            W_nb.data(), b_nb.data(), nullptr, b_row, inv_tau, n_exp, kHidden, &err));
        float max_diff_nb = 0.0f;
        for (std::size_t e = 0u; e < n_exp; ++e) {
            float acc = b_nb[e];
            for (std::size_t d = 0u; d < kHidden; ++d) {
                acc += W_nb[e * kHidden + d] * x[d];
            }
            max_diff_nb = std::max(max_diff_nb, std::fabs(acc - z_nobias[e]));
        }
        CHECK(max_diff_nb < 1e-5f);
    }

    // Fail-closed fold must leave caller buffers completely untouched.
    {
        std::vector<float> W = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> W_orig = W;
        std::vector<float> b = {0.1f, 0.2f};
        std::vector<float> b_orig = b;
        const uint16_t bad_bias[2] = {0u, 0x7FC0u};  // NaN
        CHECK(!rt::fold_router_thermo_into_gate_weights(
            W.data(), b.data(), b.data(), bad_bias, 1.0f, 2u, 2u, &err));
        CHECK(W == W_orig);
        CHECK(b == b_orig);

        const uint16_t ok_bias[2] = {0u, rt::f32_to_bf16_rne(-0.05f)};
        CHECK(!rt::fold_router_thermo_into_gate_weights(
            W.data(), b.data(), b.data(), ok_bias, 3.5f, 2u, 2u, &err));
        CHECK(W == W_orig);
        CHECK(b == b_orig);
    }
}

static void test_env_toggle_defaults_and_overrides() {
    clear_thermo_env();
    {
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.valid);
        CHECK(cfg.path.empty());
    }

    // Path set without toggle stays default OFF.
    hf::env::set("NEFON_ROUTER_THERMO_PATH", "/tmp/overlay.safetensors");
    {
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.valid);
        CHECK(cfg.path == "/tmp/overlay.safetensors");
    }

    // Explicit OFF values stay OFF.
    for (const char* off_val : {"0", "off", "false", "NO"}) {
        hf::env::set("NEFON_ROUTER_THERMO", off_val);
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.valid);
    }

    // Explicit ON values enable when path is present.
    for (const char* on_val : {"1", "on", "TRUE", "yes"}) {
        hf::env::set("NEFON_ROUTER_THERMO", on_val);
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(cfg.enabled);
        CHECK(cfg.valid);
        CHECK(cfg.path == "/tmp/overlay.safetensors");
    }

    // Enabled without path fails closed.
    clear_thermo_env();
    hf::env::set("NEFON_ROUTER_THERMO", "1");
    {
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(!cfg.valid);
        CHECK(!cfg.error.empty());
    }

    // Invalid toggle string fails closed.
    hf::env::set("NEFON_ROUTER_THERMO", "maybe");
    hf::env::set("NEFON_ROUTER_THERMO_PATH", "/tmp/overlay.safetensors");
    {
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(!cfg.valid);
        CHECK(!cfg.error.empty());
    }

    // MEGASLOT_* overrides NEFON_*.
    clear_thermo_env();
#if !defined(_WIN32)
    setenv("NEFON_ROUTER_THERMO", "1", 1);
    setenv("MEGASLOT_ROUTER_THERMO", "0", 1);
    setenv("NEFON_ROUTER_THERMO_PATH", "/tmp/legacy.safetensors", 1);
    setenv("MEGASLOT_ROUTER_THERMO_PATH", "/tmp/primary.safetensors", 1);
    {
        const auto cfg = rt::parse_router_thermo_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.valid);
        CHECK(cfg.path == "/tmp/primary.safetensors");
    }
    unsetenv("MEGASLOT_ROUTER_THERMO");
    unsetenv("MEGASLOT_ROUTER_THERMO_PATH");
#endif
    clear_thermo_env();
}

static void test_real_dryrun_artifact_if_present() {
    const char* candidates[] = {
        "/mnt/c/AI/nemochonk-lab/outputs/local_0cu_20261224/moe_router_thermo_dryrun/router_thermo_bias.safetensors",
        "C:\\AI\\nemochonk-lab\\outputs\\local_0cu_20261224\\moe_router_thermo_dryrun\\router_thermo_bias.safetensors"
    };
    std::string found;
    for (const char* p : candidates) {
        std::ifstream fh(p, std::ios::binary);
        if (fh.is_open()) {
            found = p;
            break;
        }
    }
    if (found.empty()) {
        std::printf("[SKIP] real dry-run artifact not mounted in this environment\n");
        return;
    }

    std::string err;
    rt::RouterThermoOverlay ov;
    rt::ValidationPolicy strict;
    strict.enforce_bias_delta_cap = true;  // Real dry-run max |bias| = 0.1934 <= 0.215
    CHECK(rt::load_router_thermo_file(found, ov, &err, 512u, strict));
    CHECK(ov.num_layers == 28u);
    CHECK(ov.num_experts == 512u);
    CHECK(ov.payload_bytes() == 28784u);
    CHECK(std::fabs(ov.high_conf_specialist_shift_pp - 0.0026318436) < 1e-5);
    CHECK(ov.inv_tau(0u) > 1.04f && ov.inv_tau(0u) < 1.06f);
    std::printf("[INFO] real dry-run artifact verified: payload=%zu B, shift=%.6f pp\n",
                ov.payload_bytes(), ov.high_conf_specialist_shift_pp);
}

int main() {
    test_schema_and_byte_budget();
    test_raw_roundtrip_and_size_checks();
    test_safetensors_validation();
    test_nan_inf_and_bounds_fail_closed();
    test_packet15_specialist_cosine_gate();
    test_packet15_post_topk_wiener_multiplier();
    test_packet15_post_topk_wiener_apply();
    test_packet15_wiener_gate_after_topk_never_on_key();
    test_fold_policy_bounds_fail_closed();
    test_apply_and_weight_fold_equivalence();
    test_env_toggle_defaults_and_overrides();
    test_real_dryrun_artifact_if_present();

    std::printf("router_thermo_cpu: %d checks, %d failed\n", g_checks, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
