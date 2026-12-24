// ============================================================================
// Unit Tests for Wave-7C #1: nefon/include/nemochonk_lora_int8.hpp
// CPU-only (0% GPU), ASan + UBSan clean, -Wall -Wextra -Werror.
// ============================================================================

#include "nemochonk_lora_int8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace li8 = hf::nemochonk::lora_int8;
namespace fs  = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_skip = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) std::cerr << " -- " << detail;
        std::cerr << "\n";
    }
}

void skip(const std::string& name, const std::string& reason) {
    ++g_skip;
    std::cout << "[SKIP] " << name << " -- " << reason << "\n";
}

double rel_l2(const std::vector<double>& ref, const std::vector<double>& got) {
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    if (ref_sq == 0.0) return (err_sq == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(err_sq / ref_sq);
}

double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        aa  += a[i] * a[i];
        bb  += b[i] * b[i];
    }
    if (aa == 0.0 && bb == 0.0) return 1.0;
    if (aa == 0.0 || bb == 0.0) return 0.0;
    return std::max(-1.0, std::min(1.0, dot / std::sqrt(aa * bb)));
}

std::vector<double> matmul_bs(
    int64_t M, int64_t r, int64_t d_out,
    const std::vector<double>& s, // [M, r]
    const std::vector<double>& b) // [d_out, r]
{
    std::vector<double> y(static_cast<size_t>(M * d_out), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t o = 0; o < d_out; ++o) {
            double acc = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                acc += s[static_cast<size_t>(m * r + k)] * b[static_cast<size_t>(o * r + k)];
            }
            y[static_cast<size_t>(m * d_out + o)] = acc;
        }
    }
    return y;
}

std::vector<double> matmul_xa(
    int64_t M, int64_t d_in, int64_t r,
    const std::vector<double>& x, // [M, d_in]
    const std::vector<double>& a) // [r, d_in]
{
    std::vector<double> s(static_cast<size_t>(M * r), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int64_t i = 0; i < d_in; ++i) {
                acc += x[static_cast<size_t>(m * d_in + i)] * a[static_cast<size_t>(k * d_in + i)];
            }
            s[static_cast<size_t>(m * r + k)] = acc;
        }
    }
    return s;
}

std::vector<double> to_double_vec(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

// ----------------------------------------------------------------------------
// Test 1: IEEE-754 F16 / BF16 conversions
// ----------------------------------------------------------------------------
void test_float_conversions() {
    const std::array<float, 9> vals = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 65504.0f, -65504.0f, 0.00006103515625f};
    for (float v : vals) {
        const uint16_t h = li8::f32_to_f16_bits_clamped(v);
        const float r = li8::f16_bits_to_f32(h);
        check(std::fabs(r - v) <= 1e-3f * (1.0f + std::fabs(v)), "f16_roundtrip");
        if (v == 0.0f) {
            check(std::signbit(r) == std::signbit(v), "f16_signed_zero");
        }
    }
    // Subnormal F16
    const uint16_t sub = 0x0001u;
    const float sub_f = li8::f16_bits_to_f32(sub);
    check(sub_f > 0.0f && li8::f32_to_f16_bits(sub_f) == sub, "f16_min_subnormal_roundtrip");
    // Clamp overflow
    check(li8::f32_to_f16_bits_clamped(1e9f) == 0x7BFFu, "f16_clamp_pos");
    check(li8::f32_to_f16_bits_clamped(-1e9f) == 0xFBFFu, "f16_clamp_neg");
    // Inf/NaN
    check(std::isinf(li8::f16_bits_to_f32(li8::f32_to_f16_bits(1e9f))), "f16_inf");
    check(std::isnan(li8::f16_bits_to_f32(0x7E00u)), "f16_nan");
    // BF16 round-trip
    for (float v : {0.0f, -0.0f, 1.0f, -2.5f, 1234.0f, 1e-20f}) {
        const uint16_t b = li8::f32_to_bf16_bits(v);
        const float r = li8::bf16_bits_to_f32(b);
        check(std::fabs(r - v) <= 1e-2f * (1.0f + std::fabs(v)), "bf16_roundtrip");
    }
}

// ----------------------------------------------------------------------------
// Test 2: Schema Parser & Validator (synthetic + Core-v6 footprint + negative)
// ----------------------------------------------------------------------------
void test_schema_roundtrip_and_negative() {
    // 2a: int8_per_rank (b_scale_axis = rank) matching quantize_lora_adapters_int8.py EXACTLY
    const int64_t r = 32, d_in = 64, d_out = 48;
    const std::string stem = "base_model.model.model.layers.0.self_attn.wq";
    const std::string a_int8_k  = stem + ".lora_A.weight.int8";
    const std::string a_scale_k = stem + ".lora_A.weight.scale";
    const std::string b_int8_k  = stem + ".lora_B.weight.int8";
    const std::string b_scale_k = stem + ".lora_B.weight.scale";

    std::vector<int8_t> a_i8(static_cast<size_t>(r * d_in), 7);
    std::vector<float>  a_sc(static_cast<size_t>(r), 0.01f);
    std::vector<int8_t> b_i8(static_cast<size_t>(d_out * r), -5);
    std::vector<float>  b_sc(static_cast<size_t>(r), 0.02f);
    std::vector<float>  pass_t(4, 1.5f);

    std::vector<li8::SafetensorsWriteEntry> entries = {
        {a_int8_k,  li8::TensorDType::I8,  {r, d_in},   reinterpret_cast<const uint8_t*>(a_i8.data()),   a_i8.size()},
        {a_scale_k, li8::TensorDType::F32, {r},         reinterpret_cast<const uint8_t*>(a_sc.data()),   a_sc.size() * 4},
        {b_int8_k,  li8::TensorDType::I8,  {d_out, r},  reinterpret_cast<const uint8_t*>(b_i8.data()),   b_i8.size()},
        {b_scale_k, li8::TensorDType::F32, {r},         reinterpret_cast<const uint8_t*>(b_sc.data()),   b_sc.size() * 4},
        {"extra.passthrough.weight", li8::TensorDType::F32, {4}, reinterpret_cast<const uint8_t*>(pass_t.data()), pass_t.size() * 4},
    };
    std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "pt"},
        {"schema", std::string(li8::kSchemaVersion)},
    };
    std::vector<uint8_t> buf;
    std::string err;
    check(li8::serialize_safetensors(entries, meta, buf, &err), "serialize_int8_per_rank", err);

    li8::SafetensorsHeaderView hdr;
    li8::ParsedInt8Adapter parsed;
    li8::SchemaValidationOptions opts;
    opts.require_schema_metadata = true;
    check(li8::parse_and_validate_int8_adapter_buffer(buf.data(), buf.size(), parsed, hdr, opts, &err),
          "parse_validate_int8_per_rank", err);
    check(parsed.scheme == li8::QuantScheme::Int8PerRank, "scheme_int8_per_rank");
    check(parsed.b_scale_axis == li8::BScaleAxis::Rank, "b_scale_axis_rank");
    check(parsed.modules.size() == 1u, "module_count_1");
    check(parsed.passthrough_keys.size() == 1u && parsed.passthrough_keys[0] == "extra.passthrough.weight",
          "passthrough_preserved");
    // Verify zero-copy pointer points directly into buf
    const auto* m = parsed.find_module(stem + ".weight");
    check(m != nullptr, "find_module_by_stem_suffix");
    if (m) {
        check(m->a_int8->data >= buf.data() && m->a_int8->data < buf.data() + buf.size(), "zero_copy_ptr");
        check(m->rank == r && m->d_in == d_in && m->d_out == d_out && m->int8_ranks == r && m->bf16_ranks == 0,
              "module_dims_match");
        const auto exp_bytes = li8::compute_pair_bytes(d_in, d_out, r, li8::QuantScheme::Int8PerRank, 0, li8::BScaleAxis::Rank);
        check(parsed.savings.bf16_reference_bytes == exp_bytes.bf16_reference_bytes &&
              parsed.savings.packed_total_bytes == exp_bytes.packed_total_bytes &&
              parsed.savings.scale_bytes == exp_bytes.scale_bytes,
              "savings_exact_match");
    }

    // Cross-validate against synthetic quant_manifest.json matching quantize_lora_adapters_int8.py
    std::ostringstream mj;
    mj << "{\n"
       << "  \"schema_version\": \"nemochonk_lora_int8_v1\",\n"
       << "  \"quantization\": {\n"
       << "    \"scheme\": \"int8_per_rank\",\n"
       << "    \"protect_ranks\": 0,\n"
       << "    \"qmin\": -127,\n"
       << "    \"qmax\": 127,\n"
       << "    \"zero_point\": 0,\n"
       << "    \"a_scale_axis\": \"rank\",\n"
       << "    \"b_scale_axis\": \"rank\"\n"
       << "  },\n"
       << "  \"modules\": {\n"
       << "    \"" << stem << ".weight\": {\"rank\": " << r << ", \"d_in\": " << d_in
       << ", \"d_out\": " << d_out << ", \"bf16_ranks\": 0}\n"
       << "  },\n"
       << "  \"tensors\": {\n"
       << "    \"" << a_int8_k  << "\": {\"dtype\": \"I8\",  \"shape\": [" << r << "," << d_in << "], \"nbytes\": " << (r * d_in) << "},\n"
       << "    \"" << a_scale_k << "\": {\"dtype\": \"F32\", \"shape\": [" << r << "], \"nbytes\": " << (r * 4) << "},\n"
       << "    \"" << b_int8_k  << "\": {\"dtype\": \"I8\",  \"shape\": [" << d_out << "," << r << "], \"nbytes\": " << (d_out * r) << "},\n"
       << "    \"" << b_scale_k << "\": {\"dtype\": \"F32\", \"shape\": [" << r << "], \"nbytes\": " << (r * 4) << "},\n"
       << "    \"extra.passthrough.weight\": {\"dtype\": \"F32\", \"shape\": [4], \"nbytes\": 16}\n"
       << "  },\n"
       << "  \"bytes\": {\n"
       << "    \"bf16_reference\": " << parsed.savings.bf16_reference_bytes << ",\n"
       << "    \"int8_payload\": "   << parsed.savings.int8_payload_bytes   << ",\n"
       << "    \"bf16_hot\": "       << parsed.savings.bf16_hot_bytes       << ",\n"
       << "    \"scales\": "         << parsed.savings.scale_bytes          << ",\n"
       << "    \"rank_order\": "     << parsed.savings.rank_order_bytes     << ",\n"
       << "    \"packed_total\": "   << parsed.savings.packed_total_bytes   << "\n"
       << "  }\n"
       << "}\n";
    li8::ParsedInt8Adapter mp;
    check(li8::validate_int8_manifest_json(mj.str(), hdr, mp, &err), "manifest_cross_validate", err);

    // 2b: sensitivity_sliced_int8 round-trip
    const int64_t k_hot = 8, cold = r - k_hot;
    std::vector<int32_t> order(static_cast<size_t>(r));
    for (int64_t i = 0; i < r; ++i) order[static_cast<size_t>(i)] = static_cast<int32_t>(r - 1 - i);
    std::vector<uint16_t> a_hot(static_cast<size_t>(k_hot * d_in), 0x3C00u);
    std::vector<uint16_t> b_hot(static_cast<size_t>(d_out * k_hot), 0x3C00u);
    std::vector<int8_t>   a_ci8(static_cast<size_t>(cold * d_in), 1);
    std::vector<float>    a_csc(static_cast<size_t>(cold), 0.1f);
    std::vector<int8_t>   b_ci8(static_cast<size_t>(d_out * cold), 2);
    std::vector<float>    b_csc(static_cast<size_t>(d_out), 0.2f); // b_scale_axis=row
    std::vector<li8::SafetensorsWriteEntry> entries_s = {
        {stem + ".lora_rank_order.weight", li8::TensorDType::I32,  {r},          reinterpret_cast<const uint8_t*>(order.data()), order.size() * 4},
        {stem + ".lora_A.weight.bf16",     li8::TensorDType::BF16, {k_hot,d_in}, reinterpret_cast<const uint8_t*>(a_hot.data()), a_hot.size() * 2},
        {stem + ".lora_B.weight.bf16",     li8::TensorDType::BF16, {d_out,k_hot},reinterpret_cast<const uint8_t*>(b_hot.data()), b_hot.size() * 2},
        {a_int8_k,                         li8::TensorDType::I8,   {cold, d_in}, reinterpret_cast<const uint8_t*>(a_ci8.data()), a_ci8.size()},
        {a_scale_k,                        li8::TensorDType::F32,  {cold},       reinterpret_cast<const uint8_t*>(a_csc.data()), a_csc.size() * 4},
        {b_int8_k,                         li8::TensorDType::I8,   {d_out,cold}, reinterpret_cast<const uint8_t*>(b_ci8.data()), b_ci8.size()},
        {b_scale_k,                        li8::TensorDType::F32,  {d_out},      reinterpret_cast<const uint8_t*>(b_csc.data()), b_csc.size() * 4},
    };
    std::vector<uint8_t> buf_s;
    check(li8::serialize_safetensors(entries_s, meta, buf_s, &err), "serialize_sensitivity_sliced", err);
    li8::SafetensorsHeaderView hdr_s;
    li8::ParsedInt8Adapter parsed_s;
    check(li8::parse_and_validate_int8_adapter_buffer(buf_s.data(), buf_s.size(), parsed_s, hdr_s, opts, &err),
          "parse_validate_sensitivity_sliced", err);
    check(parsed_s.scheme == li8::QuantScheme::SensitivitySlicedInt8, "scheme_sensitivity_sliced");
    check(parsed_s.b_scale_axis == li8::BScaleAxis::Row, "b_scale_axis_row");
    check(parsed_s.protect_ranks == k_hot, "protect_ranks_8");

    // 2c: Negative / fail-closed tests
    {
        li8::SafetensorsHeaderView th;
        check(!li8::parse_safetensors_header(buf.data(), 4, th, &err), "reject_short_buffer");
        check(!li8::parse_safetensors_header(buf.data(), 12, th, &err), "reject_truncated_hdr");
        // Corrupt rank_order to non-permutation
        auto bad_buf = buf_s;
        std::memset(bad_buf.data() + hdr_s.payload_offset, 0, 8);
        li8::ParsedInt8Adapter bp;
        check(!li8::parse_and_validate_int8_adapter_buffer(bad_buf.data(), bad_buf.size(), bp, th, opts, &err),
              "reject_bad_rank_order_perm");
        // Disallow passthrough
        li8::SchemaValidationOptions strict = opts;
        strict.allow_passthrough = false;
        check(!li8::parse_and_validate_int8_adapter_buffer(buf.data(), buf.size(), bp, th, strict, &err),
              "reject_disallowed_passthrough");
        // Reject incomplete INT8 quartet
        std::vector<li8::SafetensorsWriteEntry> inc = {entries[0], entries[1], entries[2]};
        std::vector<uint8_t> inc_buf;
        check(li8::serialize_safetensors(inc, meta, inc_buf, &err), "serialize_incomplete");
        check(!li8::parse_and_validate_int8_adapter_buffer(inc_buf.data(), inc_buf.size(), bp, th, opts, &err),
              "reject_incomplete_int8_quartet");
        // Reject F16 scales when allow_lowp_scales=false, accept when true
        std::vector<uint16_t> a_sc_h(static_cast<size_t>(r), 0x3C00u);
        std::vector<uint16_t> b_sc_h(static_cast<size_t>(d_out * 1), 0x3C00u);
        std::vector<li8::SafetensorsWriteEntry> lowp = {
            entries[0],
            {a_scale_k, li8::TensorDType::F16, {r},        reinterpret_cast<const uint8_t*>(a_sc_h.data()), a_sc_h.size() * 2},
            entries[2],
            {b_scale_k, li8::TensorDType::F16, {d_out, 1}, reinterpret_cast<const uint8_t*>(b_sc_h.data()), b_sc_h.size() * 2},
        };
        std::vector<uint8_t> lowp_buf;
        check(li8::serialize_safetensors(lowp, meta, lowp_buf, &err), "serialize_lowp_group");
        check(!li8::parse_and_validate_int8_adapter_buffer(lowp_buf.data(), lowp_buf.size(), bp, th, opts, &err),
              "reject_f16_scales_in_strict_mode");
        li8::SchemaValidationOptions k1s_opts = opts;
        k1s_opts.allow_lowp_scales  = true;
        k1s_opts.allow_group_scales = true;
        check(li8::parse_and_validate_int8_adapter_buffer(lowp_buf.data(), lowp_buf.size(), bp, th, k1s_opts, &err),
              "accept_f16_group_scales_in_k1s_mode", err);
        // Reject mismatched manifest bytes
        std::string bad_mj = mj.str();
        const size_t pos = bad_mj.find("\"bf16_reference\": ");
        if (pos != std::string::npos) {
            bad_mj.replace(pos + 18, 1, "9");
        }
        check(!li8::validate_int8_manifest_json(bad_mj, hdr, bp, &err), "reject_bad_manifest_bytes");
    }

    // 2d: Core-v6 r=192 footprint sanity (152 targets)
    const auto fp = li8::compute_core_v6_footprint(192, li8::QuantScheme::Int8PerRank, 0, li8::BScaleAxis::Rank);
    check(fp.total_reduction() > 0.499 && fp.total_reduction() < 0.501, "core_v6_r192_50pct_reduction");
    std::cout << "[INFO] Core-v6 r=192 (152 targets) BF16=" << std::fixed << std::setprecision(2)
              << fp.bf16_reference_mib() << " MiB -> INT8=" << fp.packed_total_mib()
              << " MiB (saved " << fp.saved_mib() << " MiB, "
              << std::setprecision(3) << (fp.total_reduction() * 100.0) << "%)\n";
}

// ----------------------------------------------------------------------------
// Test 3: Real Python interop (when LORA_INT8_FIXTURE_DIR is set)
// ----------------------------------------------------------------------------
void test_python_interop_fixture() {
    const char* env_dir = std::getenv("LORA_INT8_FIXTURE_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        skip("python_interop_fixture", "LORA_INT8_FIXTURE_DIR not set");
        return;
    }
    const fs::path dir(env_dir);
    const fs::path st_path = dir / li8::kPackedFileName;
    const fs::path mf_path = dir / li8::kManifestFile;
    if (!fs::is_regular_file(st_path) || !fs::is_regular_file(mf_path)) {
        skip("python_interop_fixture", "fixture files missing in " + dir.string());
        return;
    }
    std::ifstream ifs(st_path, std::ios::binary | std::ios::ate);
    const auto fsz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(fsz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsz));

    std::ifstream mfs(mf_path);
    std::ostringstream mss;
    mss << mfs.rdbuf();

    li8::SafetensorsHeaderView hdr;
    li8::ParsedInt8Adapter parsed;
    std::string err;
    check(li8::parse_safetensors_header(buf.data(), buf.size(), hdr, &err), "py_interop_parse_hdr", err);
    check(li8::validate_int8_manifest_json(mss.str(), hdr, parsed, &err), "py_interop_validate_manifest", err);
    check(parsed.modules.size() == 3u, "py_interop_3_modules");
    std::cout << "[INFO] Python quantize_lora_adapters_int8.py interop PASSED: modules="
              << parsed.modules.size() << ", saved=" << std::fixed << std::setprecision(2)
              << (parsed.savings.total_reduction() * 100.0) << "%\n";
}

// ----------------------------------------------------------------------------
// Test 4: WHT-32 & WHT-128 Involution + Orthogonality
// ----------------------------------------------------------------------------
void test_wht_involution() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::array<float, 32> x32{}, y32{};
    double n_in = 0.0, n_mid = 0.0;
    for (int i = 0; i < 32; ++i) { x32[i] = nd(rng); y32[i] = x32[i]; n_in += x32[i] * x32[i]; }
    li8::wht32_inplace(y32.data());
    for (int i = 0; i < 32; ++i) n_mid += y32[i] * y32[i];
    li8::wht32_inplace(y32.data());
    double max_err32 = 0.0;
    for (int i = 0; i < 32; ++i) max_err32 = std::max(max_err32, std::fabs(double(y32[i] - x32[i])));
    check(std::fabs(n_mid - n_in) < 1e-4, "wht32_norm_preserving");
    check(max_err32 < 1e-5, "wht32_involution");

    std::array<float, 128> x128{}, y128{};
    double n128_in = 0.0, n128_mid = 0.0;
    for (int i = 0; i < 128; ++i) { x128[i] = nd(rng); y128[i] = x128[i]; n128_in += x128[i] * x128[i]; }
    li8::wht128_inplace(y128.data());
    for (int i = 0; i < 128; ++i) n128_mid += y128[i] * y128[i];
    li8::wht128_inplace(y128.data());
    double max_err128 = 0.0;
    for (int i = 0; i < 128; ++i) max_err128 = std::max(max_err128, std::fabs(double(y128[i] - x128[i])));
    check(std::fabs(n128_mid - n128_in) < 1e-3, "wht128_norm_preserving");
    check(max_err128 < 1e-5, "wht128_involution");
}

// ----------------------------------------------------------------------------
// Test 5: k1s_int8_fused_3slot_cpu_ref (alpha_0 scaling & 100x OP-Diag leak)
// ----------------------------------------------------------------------------
void test_k1s_fused_3slot_ref() {
    constexpr int64_t N_OUT = 256; // 2 x 128 Wave32 blocks
    constexpr int64_t R = li8::kK1sTotalRank; // 160 = 64 + 32 + 64
    std::mt19937 rng(202607);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> acc_base(static_cast<size_t>(N_OUT));
    std::vector<uint16_t> svh_1x(static_cast<size_t>(N_OUT));
    std::vector<uint16_t> svh_100x(static_cast<size_t>(N_OUT));
    for (int64_t i = 0; i < N_OUT; ++i) {
        acc_base[static_cast<size_t>(i)] = nd(rng);
        const float sv = (nd(rng) >= 0.0f ? 1.0f : -1.0f) * (0.5f + 0.5f * std::fabs(nd(rng)));
        svh_1x[static_cast<size_t>(i)]   = li8::f32_to_f16_bits_clamped(sv);
        svh_100x[static_cast<size_t>(i)] = li8::f32_to_f16_bits_clamped(sv * 100.0f);
    }

    std::vector<float> s_f32(static_cast<size_t>(R));
    for (int64_t i = 0; i < R; ++i) s_f32[static_cast<size_t>(i)] = nd(rng) * 0.5f;
    std::vector<int8_t> s_q8;
    std::vector<float>  s_scales;
    li8::quantize_s_group_int8(s_f32.data(), 1, R, 32, s_q8, s_scales);

    std::vector<float> a_dummy(static_cast<size_t>(R * 32), 0.1f);
    std::vector<float> b_f32(static_cast<size_t>(N_OUT * R));
    for (auto& v : b_f32) v = nd(rng) * 0.25f;

    li8::QuantizeOptions qopts;
    qopts.mode           = li8::QuantMode::GaugeBalancedPerGroupInt8;
    qopts.group_size     = 32;
    qopts.enable_dual_hi = true;
    li8::QuantizedLoraPair qp;
    std::string err;
    check(li8::quantize_adapter_pair_int8(a_dummy.data(), b_f32.data(), R, 32, N_OUT, qopts, qp, &err),
          "k1s_quant_b", err);

    // Precompute WHT-128 base
    std::vector<float> base_wht = acc_base;
    for (int64_t n = 0; n < N_OUT; n += 128) li8::wht128_inplace(base_wht.data() + n);

    const std::array<float, 4> alphas = {0.0f, 0.5f, 1.0f, 1.15f};
    std::vector<float> lora_a0(static_cast<size_t>(N_OUT));
    std::vector<float> lora_a1(static_cast<size_t>(N_OUT));
    std::vector<float> lora_100x(static_cast<size_t>(N_OUT));
    std::vector<float> y_1x(static_cast<size_t>(N_OUT));
    std::vector<float> y_100x(static_cast<size_t>(N_OUT));

    for (float alpha0 : alphas) {
        check(li8::k1s_int8_fused_3slot_cpu_ref(
                  acc_base.data(), svh_1x.data(), s_q8.data(), s_scales.data(),
                  qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, alpha0,
                  y_1x.data(), false, nullptr, nullptr, nullptr, nullptr, lora_a1.data()),
              "k1s_ref_1x_ok");
        check(li8::k1s_int8_fused_3slot_cpu_ref(
                  acc_base.data(), svh_100x.data(), s_q8.data(), s_scales.data(),
                  qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, alpha0,
                  y_100x.data(), false, nullptr, nullptr, nullptr, nullptr, lora_100x.data()),
              "k1s_ref_100x_ok");

        // OP-Diag leak MUST be literally 0.0 (< 1e-6)!
        double max_leak = 0.0;
        double max_comb_err = 0.0;
        for (int64_t i = 0; i < N_OUT; ++i) {
            const size_t idx = static_cast<size_t>(i);
            max_leak = std::max(max_leak, std::fabs(double(lora_100x[idx] - lora_a1[idx])));
            const double expected_diff =
                double(base_wht[idx]) * (double(li8::f16_bits_to_f32(svh_100x[idx])) -
                                         double(li8::f16_bits_to_f32(svh_1x[idx])));
            max_comb_err = std::max(max_comb_err, std::fabs(double(y_100x[idx] - y_1x[idx]) - expected_diff));
        }
        check(max_leak < 1e-6, "k1s_opdiag_100x_zero_leak");
        check(max_comb_err < 1e-3, "k1s_opdiag_100x_combine_exact");

        // Verify exact linearity in alpha_0 over Slot 0 (groups 0..1) while Slot 1+2 unchanged!
        if (alpha0 == 0.0f) {
            lora_a0 = lora_a1;
        } else {
            // Recompute expected Slot-0 contribution directly from groups 0..1
            double max_lin_err = 0.0;
            for (int64_t row = 0; row < N_OUT; ++row) {
                double slot0_exp = 0.0;
                for (int g = 0; g < 2; ++g) {
                    int32_t idot = 0;
                    for (int k = 0; k < 32; ++k) {
                        idot += static_cast<int32_t>(qp.b_q8[static_cast<size_t>(row * R + g * 32 + k)]) *
                                static_cast<int32_t>(s_q8[static_cast<size_t>(g * 32 + k)]);
                    }
                    const float bsc = li8::f16_bits_to_f32(qp.b_scales_f16[static_cast<size_t>(row * 5 + g)]);
                    slot0_exp += double(idot) * double(bsc) * double(s_scales[static_cast<size_t>(g)] * alpha0);
                }
                const double got_delta = double(lora_a1[static_cast<size_t>(row)] - lora_a0[static_cast<size_t>(row)]);
                max_lin_err = std::max(max_lin_err, std::fabs(got_delta - slot0_exp));
            }
            check(max_lin_err < 1e-5, "k1s_alpha0_slot0_only_exact");
        }
    }

    // Verify Dual-INT8 top-32 mode runs and strictly reduces group-0 reconstruction error
    std::vector<float> y_pure(static_cast<size_t>(N_OUT)), y_dual(static_cast<size_t>(N_OUT));
    std::vector<float> l_pure(static_cast<size_t>(N_OUT)), l_dual(static_cast<size_t>(N_OUT));
    check(li8::k1s_int8_fused_3slot_cpu_ref(
              acc_base.data(), svh_1x.data(), s_q8.data(), s_scales.data(),
              qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, 1.0f, y_pure.data(),
              false, nullptr, nullptr, nullptr, nullptr, l_pure.data()), "k1s_pure_ok");
    check(li8::k1s_int8_fused_3slot_cpu_ref(
              acc_base.data(), svh_1x.data(), s_q8.data(), s_scales.data(),
              qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, 1.0f, y_dual.data(),
              true, qp.b_lo_q8.data(), qp.b_lo_sc_f16.data(), nullptr, nullptr, l_dual.data()), "k1s_dual_ok");
    // Exact check for group 0 only
    std::vector<int8_t> s_q8_g0 = s_q8;
    std::fill(s_q8_g0.begin() + 32, s_q8_g0.end(), int8_t{0});
    std::vector<float> b_g0(static_cast<size_t>(N_OUT * R), 0.0f);
    for (int64_t row = 0; row < N_OUT; ++row) {
        for (int64_t k = 0; k < 32; ++k) {
            b_g0[static_cast<size_t>(row * R + k)] =
                b_f32[static_cast<size_t>(row * R + k)] * qp.gauge_scales[static_cast<size_t>(k)];
        }
    }
    std::vector<double> ref_g0(static_cast<size_t>(N_OUT), 0.0);
    for (int64_t row = 0; row < N_OUT; ++row) {
        for (int64_t k = 0; k < 32; ++k) {
            ref_g0[static_cast<size_t>(row)] += double(b_g0[static_cast<size_t>(row * R + k)]) *
                                                double(s_q8_g0[static_cast<size_t>(k)]) * double(s_scales[0]);
        }
    }
    li8::k1s_int8_fused_3slot_cpu_ref(
        acc_base.data(), svh_1x.data(), s_q8_g0.data(), s_scales.data(),
        qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, 1.0f, y_pure.data(),
        false, nullptr, nullptr, nullptr, nullptr, l_pure.data());
    li8::k1s_int8_fused_3slot_cpu_ref(
        acc_base.data(), svh_1x.data(), s_q8_g0.data(), s_scales.data(),
        qp.b_q8.data(), qp.b_scales_f16.data(), N_OUT, 1.0f, y_dual.data(),
        true, qp.b_lo_q8.data(), qp.b_lo_sc_f16.data(), nullptr, nullptr, l_dual.data());
    const double e_pure_g0 = rel_l2(ref_g0, to_double_vec(l_pure));
    const double e_dual_g0 = rel_l2(ref_g0, to_double_vec(l_dual));
    check(e_dual_g0 < e_pure_g0 * 0.1, "k1s_dual_hi_slashes_g0_err");

    // Verify k1s_int8_fused_3slot_fp16s_cpu_ref (exact FP16 s) matches OP-Diag invariance too
    std::vector<uint16_t> s_f16(static_cast<size_t>(R));
    for (int64_t i = 0; i < R; ++i) s_f16[static_cast<size_t>(i)] = li8::f32_to_f16_bits_clamped(s_f32[static_cast<size_t>(i)]);
    std::vector<float> lf1(static_cast<size_t>(N_OUT)), lf100(static_cast<size_t>(N_OUT));
    check(li8::k1s_int8_fused_3slot_fp16s_cpu_ref(
              acc_base.data(), svh_1x.data(), s_f16.data(), qp.b_q8.data(), qp.b_scales_f16.data(),
              N_OUT, 1.15f, y_1x.data(), nullptr, nullptr, lf1.data()), "k1s_fp16s_1x_ok");
    check(li8::k1s_int8_fused_3slot_fp16s_cpu_ref(
              acc_base.data(), svh_100x.data(), s_f16.data(), qp.b_q8.data(), qp.b_scales_f16.data(),
              N_OUT, 1.15f, y_100x.data(), nullptr, nullptr, lf100.data()), "k1s_fp16s_100x_ok");
    double max_leak_f16s = 0.0;
    for (int64_t i = 0; i < N_OUT; ++i) {
        max_leak_f16s = std::max(max_leak_f16s, std::fabs(double(lf100[static_cast<size_t>(i)] - lf1[static_cast<size_t>(i)])));
    }
    check(max_leak_f16s < 1e-6, "k1s_fp16s_opdiag_100x_zero_leak");
}

// ----------------------------------------------------------------------------
// Test 6: Gauge-Balanced + WHT-32 INT8 slashes 100x rsLoRA skew error > 15x!
// ----------------------------------------------------------------------------
void test_gauge_wht32_rslora_skew_stress() {
    constexpr int64_t R = 160, D_IN = 256, D_OUT = 512, M = 16;
    std::mt19937_64 rng(202604);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    // Exact Paket #5 Scenario 2: Extreme rsLoRA/OPLoRA (100x skew + 15x spikes)
    std::vector<double> ch_skew(static_cast<size_t>(R));
    for (int64_t j = 0; j < R; ++j) {
        ch_skew[static_cast<size_t>(j)] = std::exp(nd(rng) * 1.4);
        if (j < 4) ch_skew[static_cast<size_t>(j)] *= 25.0;
    }

    std::vector<float> A(static_cast<size_t>(R * D_IN));
    std::vector<float> B(static_cast<size_t>(D_OUT * R));
    const double inv_sd = 1.0 / std::sqrt(static_cast<double>(D_IN));
    const double inv_sr = 1.0 / std::sqrt(static_cast<double>(R));
    for (int64_t j = 0; j < R; ++j) {
        const double inv_sq = 1.0 / std::sqrt(ch_skew[static_cast<size_t>(j)]);
        for (int64_t i = 0; i < D_IN; ++i) {
            A[static_cast<size_t>(j * D_IN + i)] = static_cast<float>(nd(rng) * inv_sd * inv_sq);
        }
    }
    for (int64_t o = 0; o < D_OUT; ++o) {
        for (int64_t j = 0; j < R; ++j) {
            double v = nd(rng) * inv_sr * ch_skew[static_cast<size_t>(j)];
            if (ud(rng) < 0.005) v *= 15.0;
            B[static_cast<size_t>(o * R + j)] = static_cast<float>(v);
        }
    }
    std::vector<double> X(static_cast<size_t>(M * D_IN));
    for (auto& v : X) v = nd(rng);

    std::vector<double> gain(static_cast<size_t>(R), 1.0);
    for (int64_t j = 0; j < 64; ++j) gain[static_cast<size_t>(j)] = 1.15;

    auto eval_mode = [&](li8::QuantMode mode, bool use_f16_sc) -> double {
        li8::QuantizeOptions opts;
        opts.mode = mode;
        opts.group_size = 32;
        opts.use_f16_b_scales = use_f16_sc;
        li8::QuantizedLoraPair qp;
        std::string err;
        check(li8::quantize_adapter_pair_int8(A.data(), B.data(), R, D_IN, D_OUT, opts, qp, &err),
              "stress_quant_ok", err);
        std::vector<float> adq, bdq;
        li8::dequantize_adapter_pair_int8(qp, adq, bdq, use_f16_sc);

        // Reference B * s with exact A
        auto s_ref = matmul_xa(M, D_IN, R, X, to_double_vec(A));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t j = 0; j < R; ++j)
                s_ref[static_cast<size_t>(m * R + j)] *= gain[static_cast<size_t>(j)];
        auto y_ref = matmul_bs(M, R, D_OUT, s_ref, to_double_vec(B));

        // Eval using quantized B (with FP16 s matching k1s_int8_wmma_f16)
        // Compute s_bal = X @ A_eff * gain, round to FP16, then multiply by dequantized B_eff
        auto s_eff = matmul_xa(M, D_IN, R, X, to_double_vec(qp.a_eff_f32));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t j = 0; j < R; ++j) {
                const float sf = static_cast<float>(s_eff[static_cast<size_t>(m * R + j)] * gain[static_cast<size_t>(j)]);
                s_eff[static_cast<size_t>(m * R + j)] = static_cast<double>(li8::f16_bits_to_f32(li8::f32_to_f16_bits_clamped(sf)));
            }
        }
        // Undo WHT-32 + gauge on s_eff so we can compare directly against bdq * s_ref_fp16
        if (qp.wht32_applied) {
            std::array<float, 32> tmp{};
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t g = 0; g < qp.n_groups; ++g) {
                    for (int k = 0; k < 32; ++k) tmp[k] = static_cast<float>(s_eff[static_cast<size_t>(m * R + g * 32 + k)]);
                    li8::wht32_inplace(tmp.data());
                    for (int k = 0; k < 32; ++k) s_eff[static_cast<size_t>(m * R + g * 32 + k)] = static_cast<double>(tmp[k]);
                }
            }
        }
        for (int64_t m = 0; m < M; ++m)
            for (int64_t j = 0; j < R; ++j)
                s_eff[static_cast<size_t>(m * R + j)] *= static_cast<double>(qp.gauge_scales[static_cast<size_t>(j)]);

        auto y_q = matmul_bs(M, R, D_OUT, s_eff, to_double_vec(bdq));
        return rel_l2(y_ref, y_q);
    };

    const double err_naive = eval_mode(li8::QuantMode::PlainPerRowInt8, true);
    const double err_wht8  = eval_mode(li8::QuantMode::GaugeBalancedWht32Int8, true);
    const double err_wht12 = eval_mode(li8::QuantMode::GaugeBalancedWht32Int12, true);
    const double ratio = err_naive / std::max(err_wht8, 1e-18);

    std::cout << "[INFO] 100x rsLoRA skew + 15x spike stress: naive_row=" << std::scientific << std::setprecision(3)
              << err_naive << ", gauge_wht32_int8=" << err_wht8
              << " (" << std::fixed << std::setprecision(1) << ratio << "x better!)"
              << ", gauge_wht32_int12=" << std::scientific << std::setprecision(3) << err_wht12 << "\n";

    check(ratio > 15.0, "gauge_wht32_slashes_skew_err_gt_15x",
          "ratio=" + std::to_string(ratio));
    check(err_wht12 < 1e-3, "gauge_wht32_int12_sub_1e3");

    // Reject NaN input
    std::vector<float> bad_a = A;
    bad_a[0] = std::numeric_limits<float>::quiet_NaN();
    li8::QuantizedLoraPair dummy;
    std::string err;
    check(!li8::quantize_adapter_pair_int8(bad_a.data(), B.data(), R, D_IN, D_OUT, {}, dummy, &err),
          "reject_nan_input");
}

// ----------------------------------------------------------------------------
// Test 7: Real Core-v6 BF16 Adapter Slice Test (gracefully skipped if absent)
// ----------------------------------------------------------------------------
void test_real_core_v6_adapter(const std::string& label, const std::vector<fs::path>& candidates) {
    fs::path found;
    for (const auto& p : candidates) {
        if (!p.empty() && fs::is_regular_file(p)) {
            found = p;
            break;
        }
    }
    if (found.empty()) {
        skip("real_core_v6_" + label, "adapter file not found");
        return;
    }

    std::ifstream ifs(found, std::ios::binary | std::ios::ate);
    if (!ifs) {
        skip("real_core_v6_" + label, "failed to open " + found.string());
        return;
    }
    const auto file_size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    if (file_size < 8) {
        check(false, "real_core_v6_size_" + label);
        return;
    }
    // Stream header only first (zero waste!)
    uint8_t len_bytes[8];
    ifs.read(reinterpret_cast<char*>(len_bytes), 8);
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= (static_cast<uint64_t>(len_bytes[i]) << (i * 8));
    if (hdr_len == 0 || hdr_len > file_size - 8 || hdr_len > li8::kDefaultMaxHeaderBytes) {
        check(false, "real_core_v6_hdr_len_" + label);
        return;
    }

    // Parse header using a synthetic header-only view check via full header bytes
    // Note: construct minimal buffer? Better: read just header + selected pair payloads!
    std::vector<uint8_t> hdr_buf(8 + static_cast<size_t>(hdr_len));
    std::memcpy(hdr_buf.data(), len_bytes, 8);
    ifs.read(reinterpret_cast<char*>(hdr_buf.data() + 8), static_cast<std::streamsize>(hdr_len));
    const std::string hdr_json(reinterpret_cast<const char*>(hdr_buf.data() + 8), static_cast<size_t>(hdr_len));

    li8::detail::JsonValue root;
    li8::detail::JsonParser parser(hdr_json);
    std::string err;
    check(parser.parse(root, &err), "real_core_v6_json_" + label, err);

    struct PairMeta {
        std::string stem;
        std::string a_dtype, b_dtype;
        std::vector<int64_t> a_shape, b_shape;
        uint64_t a_begin = 0, a_end = 0, b_begin = 0, b_end = 0;
        bool has_a = false, has_b = false;
    };
    std::unordered_map<std::string, PairMeta> pairs;
    std::vector<std::string> order;
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const size_t pa = kv.first.rfind(".lora_A");
        const size_t pb = kv.first.rfind(".lora_B");
        const bool is_a = (pa != std::string::npos) && (pb == std::string::npos || pa > pb);
        const bool is_b = (pb != std::string::npos) && (pa == std::string::npos || pb > pa);
        if (!is_a && !is_b) continue;
        const size_t pos = is_a ? pa : pb;
        const std::string stem = kv.first.substr(0, pos);
        auto& pm = pairs[stem];
        if (!pm.has_a && !pm.has_b) { pm.stem = stem; order.push_back(stem); }
        const auto* jd = kv.second.find("dtype");
        const auto* js = kv.second.find("shape");
        const auto* jo = kv.second.find("data_offsets");
        if (!jd || !js || !jo || jo->arr.size() != 2) continue;
        if (is_a) {
            pm.a_dtype = jd->sval;
            pm.a_shape.clear();
            for (const auto& d : js->arr) pm.a_shape.push_back(d.ival);
            pm.a_begin = static_cast<uint64_t>(jo->arr[0].ival);
            pm.a_end   = static_cast<uint64_t>(jo->arr[1].ival);
            pm.has_a = true;
        } else {
            pm.b_dtype = jd->sval;
            pm.b_shape.clear();
            for (const auto& d : js->arr) pm.b_shape.push_back(d.ival);
            pm.b_begin = static_cast<uint64_t>(jo->arr[0].ival);
            pm.b_end   = static_cast<uint64_t>(jo->arr[1].ival);
            pm.has_b = true;
        }
    }
    std::sort(order.begin(), order.end());
    const uint64_t payload_off = 8u + hdr_len;

    auto decode_f32 = [&](uint64_t beg, uint64_t end, const std::string& dt) -> std::vector<float> {
        const size_t nbytes = static_cast<size_t>(end - beg);
        std::vector<uint8_t> raw(nbytes);
        ifs.seekg(static_cast<std::streamoff>(payload_off + beg));
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
        std::vector<float> out;
        if (dt == "BF16") {
            out.resize(nbytes / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                uint16_t u = 0;
                std::memcpy(&u, raw.data() + i * 2, 2);
                out[i] = li8::bf16_bits_to_f32(u);
            }
        } else if (dt == "F16") {
            out.resize(nbytes / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                uint16_t u = 0;
                std::memcpy(&u, raw.data() + i * 2, 2);
                out[i] = li8::f16_bits_to_f32(u);
            }
        } else if (dt == "F32") {
            out.resize(nbytes / 4);
            std::memcpy(out.data(), raw.data(), nbytes);
        }
        return out;
    };

    std::mt19937_64 rng(1337);
    std::normal_distribution<double> nd(0.0, 1.0);

    size_t tested = 0;
    double worst_err = 0.0;
    double worst_cos = 1.0;
    li8::VramSavingsReport total_sav;

    // Test up to 6 diverse pairs (including first attention/MLP projections)
    const size_t max_pairs = 6;
    for (const auto& stem : order) {
        if (tested >= max_pairs) break;
        const auto& pm = pairs.at(stem);
        if (!pm.has_a || !pm.has_b || pm.a_shape.size() != 2 || pm.b_shape.size() != 2) continue;
        const int64_t r     = pm.a_shape[0];
        const int64_t d_in  = pm.a_shape[1];
        const int64_t d_out = pm.b_shape[0];
        if (r != pm.b_shape[1] || r < 1 || d_in < 1 || d_out < 1) continue;

        auto a_f = decode_f32(pm.a_begin, pm.a_end, pm.a_dtype);
        auto b_f = decode_f32(pm.b_begin, pm.b_end, pm.b_dtype);
        if (a_f.empty() || b_f.empty()) continue;

        const bool can_wht32 = (r % 32) == 0;
        li8::QuantizeOptions qopts;
        qopts.mode = can_wht32 ? li8::QuantMode::GaugeBalancedWht32Int8 : li8::QuantMode::PlainPerRankInt8;
        qopts.group_size = 32;
        qopts.use_f16_b_scales = true;

        li8::QuantizedLoraPair qp;
        check(li8::quantize_adapter_pair_int8(a_f.data(), b_f.data(), r, d_in, d_out, qopts, qp, &err),
              "real_core_v6_quant_" + label, err);
        std::vector<float> adq, bdq;
        li8::dequantize_adapter_pair_int8(qp, adq, bdq, true);

        const int64_t M = 32;
        std::vector<double> X(static_cast<size_t>(M * d_in));
        for (auto& v : X) v = nd(rng);
        auto s_ref = matmul_xa(M, d_in, r, X, to_double_vec(a_f));
        auto y_ref = matmul_bs(M, r, d_out, s_ref, to_double_vec(b_f));
        auto y_q   = matmul_bs(M, r, d_out, s_ref, to_double_vec(bdq));

        const double e = rel_l2(y_ref, y_q);
        const double c = cosine_sim(y_ref, y_q);
        worst_err = std::max(worst_err, e);
        worst_cos = std::min(worst_cos, c);
        li8::accumulate_savings(total_sav, qp.runtime_savings(true));

        double e_grp = e;
        if (can_wht32) {
            li8::QuantizeOptions gopts;
            gopts.mode = li8::QuantMode::GaugeBalancedPerGroupInt8;
            gopts.group_size = 32;
            gopts.use_f16_b_scales = true;
            li8::QuantizedLoraPair qpg;
            check(li8::quantize_adapter_pair_int8(a_f.data(), b_f.data(), r, d_in, d_out, gopts, qpg, &err),
                  "real_core_v6_quant_grp_" + label, err);
            std::vector<float> adg, bdg;
            li8::dequantize_adapter_pair_int8(qpg, adg, bdg, true);
            auto y_g = matmul_bs(M, r, d_out, s_ref, to_double_vec(bdg));
            e_grp = rel_l2(y_ref, y_g);
        }
        ++tested;

        std::cout << "[INFO] Core-v6 " << label << " [" << tested << "] " << stem
                  << " (r=" << r << ", in=" << d_in << ", out=" << d_out << ", dt=" << pm.a_dtype << "/" << pm.b_dtype << "):"
                  << " wht32_rel_L2(B*s)=" << std::scientific << std::setprecision(3) << e
                  << ", grp32_rel_L2(B*s)=" << e_grp
                  << ", cos=" << std::fixed << std::setprecision(6) << c
                  << ", save=" << std::setprecision(2) << (qp.runtime_savings(true).total_reduction() * 100.0) << "%\n";
    }

    if (tested == 0) {
        skip("real_core_v6_" + label, "no usable LoRA pairs found in " + found.string());
        return;
    }

    std::cout << "[INFO] Core-v6 " << label << " summary (" << tested << " pairs):"
              << " worst_rel_L2(B*s)=" << std::scientific << std::setprecision(3) << worst_err
              << ", min_cos=" << std::fixed << std::setprecision(6) << worst_cos
              << ", total_VRAM_save=" << std::setprecision(2) << (total_sav.total_reduction() * 100.0) << "%\n";
    check(worst_err < 8e-3, "real_core_v6_rel_l2_lt_8e3_" + label, "worst_err=" + std::to_string(worst_err));
    check(total_sav.total_reduction() >= 0.48, "real_core_v6_vram_savings_ge_48pct_" + label,
          "saving=" + std::to_string(total_sav.total_reduction()));
}

// ----------------------------------------------------------------------------
// Test 8: Phase-1 Loader Helpers (path resolution, auto-detect, dequantize
//         int8_per_rank + sensitivity_sliced_int8 with rank_order permutation)
// ----------------------------------------------------------------------------
void test_loader_resolution_and_dequant() {
    // 8a: Env parser (strict opt-in)
    check(!li8::parse_prefer_int8_env_value(nullptr), "env_null_false");
    check(!li8::parse_prefer_int8_env_value(""), "env_empty_false");
    check(!li8::parse_prefer_int8_env_value("0"), "env_0_false");
    check(!li8::parse_prefer_int8_env_value("false"), "env_false_false");
    check(!li8::parse_prefer_int8_env_value("off"), "env_off_false");
    check(!li8::parse_prefer_int8_env_value("no"), "env_no_false");
    check(li8::parse_prefer_int8_env_value("1"), "env_1_true");
    check(li8::parse_prefer_int8_env_value("true"), "env_true_true");
    check(li8::parse_prefer_int8_env_value("TRUE"), "env_TRUE_true");
    check(li8::parse_prefer_int8_env_value("on"), "env_on_true");
    check(li8::parse_prefer_int8_env_value("yes"), "env_yes_true");

    // 8b: Directory & explicit file resolution
    const fs::path tmp_root = fs::temp_directory_path() / "nemochonk_lora_int8_loader_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    const fs::path dir_both = tmp_root / "both";
    const fs::path dir_bf16 = tmp_root / "bf16_only";
    const fs::path dir_int8 = tmp_root / "int8_only";
    const fs::path dir_empty = tmp_root / "empty";
    fs::create_directories(dir_both);
    fs::create_directories(dir_bf16);
    fs::create_directories(dir_int8);
    fs::create_directories(dir_empty);

    auto touch = [](const fs::path& p) {
        std::ofstream ofs(p, std::ios::binary);
        ofs << "x";
    };
    touch(dir_both / li8::kSourceFileName);
    touch(dir_both / li8::kPackedFileName);
    touch(dir_bf16 / li8::kSourceFileName);
    touch(dir_int8 / li8::kPackedFileName);

    li8::ResolvedAdapterPaths rp;
    std::string err;

    // Both exist: default prefers BF16 (zero regression!)
    check(li8::resolve_adapter_weights_path(dir_both, false, rp, &err), "resolve_both_default_ok", err);
    check(rp.weights_path == dir_both / li8::kSourceFileName && !rp.is_int8_filename && !rp.is_explicit_file,
          "resolve_both_default_picks_bf16");
    // Both exist: prefer_int8=true picks INT8
    check(li8::resolve_adapter_weights_path(dir_both, true, rp, &err), "resolve_both_prefer_int8_ok", err);
    check(rp.weights_path == dir_both / li8::kPackedFileName && rp.is_int8_filename && !rp.is_explicit_file,
          "resolve_both_prefer_int8_picks_int8");
    // Only BF16 exists: prefer_int8=true falls back to BF16
    check(li8::resolve_adapter_weights_path(dir_bf16, true, rp, &err), "resolve_bf16_only_ok", err);
    check(rp.weights_path == dir_bf16 / li8::kSourceFileName && !rp.is_int8_filename,
          "resolve_bf16_only_picks_bf16");
    // Only INT8 exists: default falls back to INT8
    check(li8::resolve_adapter_weights_path(dir_int8, false, rp, &err), "resolve_int8_only_ok", err);
    check(rp.weights_path == dir_int8 / li8::kPackedFileName && rp.is_int8_filename,
          "resolve_int8_only_picks_int8");
    // Explicit .int8.safetensors file path
    const fs::path explicit_i8 = dir_both / li8::kPackedFileName;
    check(li8::resolve_adapter_weights_path(explicit_i8, false, rp, &err), "resolve_explicit_int8_ok", err);
    check(rp.weights_path == explicit_i8 && rp.config_dir == dir_both && rp.is_explicit_file && rp.is_int8_filename,
          "resolve_explicit_int8_fields");
    // Empty dir and nonexistent path fail closed
    check(!li8::resolve_adapter_weights_path(dir_empty, false, rp, &err), "resolve_empty_fails");
    check(!li8::resolve_adapter_weights_path(tmp_root / "does_not_exist", false, rp, &err), "resolve_missing_fails");

    fs::remove_all(tmp_root, ec);

    // 8c: Auto-detect + dequantize_packed_module for int8_per_rank (rank axis)
    const int64_t r = 6, d_in = 5, d_out = 4;
    const std::string stem = "model.layers.0.self_attn.wq";
    std::vector<int8_t> a_i8(static_cast<size_t>(r * d_in));
    std::vector<float>  a_sc(static_cast<size_t>(r));
    std::vector<int8_t> b_i8(static_cast<size_t>(d_out * r));
    std::vector<float>  b_sc(static_cast<size_t>(r));
    for (int64_t k = 0; k < r; ++k) {
        a_sc[static_cast<size_t>(k)] = 0.01f * static_cast<float>(k + 1);
        b_sc[static_cast<size_t>(k)] = 0.02f * static_cast<float>(k + 1);
        for (int64_t i = 0; i < d_in; ++i) {
            a_i8[static_cast<size_t>(k * d_in + i)] = static_cast<int8_t>((k * 7 + i * 3) % 25 - 12);
        }
        for (int64_t o = 0; o < d_out; ++o) {
            b_i8[static_cast<size_t>(o * r + k)] = static_cast<int8_t>((o * 5 - k * 4) % 23);
        }
    }
    std::vector<li8::SafetensorsWriteEntry> entries_pr = {
        {stem + ".lora_A.weight.int8",  li8::TensorDType::I8,  {r, d_in},  reinterpret_cast<const uint8_t*>(a_i8.data()), a_i8.size()},
        {stem + ".lora_A.weight.scale", li8::TensorDType::F32, {r},        reinterpret_cast<const uint8_t*>(a_sc.data()), a_sc.size() * 4},
        {stem + ".lora_B.weight.int8",  li8::TensorDType::I8,  {d_out, r}, reinterpret_cast<const uint8_t*>(b_i8.data()), b_i8.size()},
        {stem + ".lora_B.weight.scale", li8::TensorDType::F32, {r},        reinterpret_cast<const uint8_t*>(b_sc.data()), b_sc.size() * 4},
    };
    std::vector<uint8_t> buf_pr;
    check(li8::serialize_safetensors(entries_pr, {}, buf_pr, &err), "deq_serialize_pr", err);
    li8::SafetensorsHeaderView hdr_pr;
    li8::ParsedInt8Adapter parsed_pr;
    check(li8::parse_safetensors_header(buf_pr.data(), buf_pr.size(), hdr_pr, &err), "deq_parse_pr", err);
    check(li8::is_int8_adapter_header(hdr_pr), "autodetect_int8_without_metadata");
    check(li8::validate_int8_adapter_header(hdr_pr, parsed_pr, {}, &err), "deq_validate_pr", err);
    std::vector<float> a_dec, b_dec;
    check(li8::dequantize_packed_module(parsed_pr.modules[0], a_dec, b_dec, &err), "deq_module_pr", err);
    double max_err_pr = 0.0;
    std::string pr_diff_info;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < d_in; ++i) {
            const float got = a_dec[static_cast<size_t>(k * d_in + i)];
            const float exp = static_cast<float>(a_i8[static_cast<size_t>(k * d_in + i)]) * a_sc[static_cast<size_t>(k)];
            const double d = std::fabs(double(got) - double(exp));
            if (d > max_err_pr) {
                max_err_pr = d;
                std::ostringstream oss;
                oss << "A[" << k << "," << i << "] got=" << got << " exp=" << exp << " d=" << std::scientific << d;
                pr_diff_info = oss.str();
            }
        }
        for (int64_t o = 0; o < d_out; ++o) {
            const float got = b_dec[static_cast<size_t>(o * r + k)];
            const float exp = static_cast<float>(b_i8[static_cast<size_t>(o * r + k)]) * b_sc[static_cast<size_t>(k)];
            const double d = std::fabs(double(got) - double(exp));
            if (d > max_err_pr) {
                max_err_pr = d;
                std::ostringstream oss;
                oss << "B[" << o << "," << k << "] got=" << got << " exp=" << exp << " d=" << std::scientific << d;
                pr_diff_info = oss.str();
            }
        }
    }
    check(max_err_pr == 0.0, "deq_pr_exact_match", pr_diff_info);

    // 8d: sensitivity_sliced_int8 with non-trivial lora_rank_order permutation (rank axis & row axis)
    const int64_t k_hot = 2, cold = r - k_hot;
    const std::array<int32_t, 6> perm = {4, 1, 0, 2, 3, 5}; // hot={4,1}, cold={0,2,3,5}
    std::vector<float> a_orig(static_cast<size_t>(r * d_in));
    std::vector<float> b_orig(static_cast<size_t>(d_out * r));
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < d_in; ++i) {
            a_orig[static_cast<size_t>(k * d_in + i)] = 0.25f * static_cast<float>((k + 1) * (i + 2));
        }
        for (int64_t o = 0; o < d_out; ++o) {
            b_orig[static_cast<size_t>(o * r + k)] = -0.125f * static_cast<float>((o + 1) * (k + 3));
        }
    }

    auto test_sliced = [&](bool row_axis_b) {
        std::vector<uint16_t> a_hot(static_cast<size_t>(k_hot * d_in));
        std::vector<uint16_t> b_hot(static_cast<size_t>(d_out * k_hot));
        std::vector<float> a_cold_f(static_cast<size_t>(cold * d_in));
        std::vector<float> b_cold_f(static_cast<size_t>(d_out * cold));
        for (int64_t p = 0; p < k_hot; ++p) {
            const int64_t ok = perm[static_cast<size_t>(p)];
            for (int64_t i = 0; i < d_in; ++i) {
                a_hot[static_cast<size_t>(p * d_in + i)] = li8::f32_to_bf16_bits(a_orig[static_cast<size_t>(ok * d_in + i)]);
            }
            for (int64_t o = 0; o < d_out; ++o) {
                b_hot[static_cast<size_t>(o * k_hot + p)] = li8::f32_to_bf16_bits(b_orig[static_cast<size_t>(o * r + ok)]);
            }
        }
        for (int64_t c = 0; c < cold; ++c) {
            const int64_t ok = perm[static_cast<size_t>(k_hot + c)];
            for (int64_t i = 0; i < d_in; ++i) {
                a_cold_f[static_cast<size_t>(c * d_in + i)] = a_orig[static_cast<size_t>(ok * d_in + i)];
            }
            for (int64_t o = 0; o < d_out; ++o) {
                b_cold_f[static_cast<size_t>(o * cold + c)] = b_orig[static_cast<size_t>(o * r + ok)];
            }
        }
        std::vector<int8_t> ac_q(static_cast<size_t>(cold * d_in));
        std::vector<float>  ac_s(static_cast<size_t>(cold));
        for (int64_t c = 0; c < cold; ++c) {
            ac_s[static_cast<size_t>(c)] = li8::quantize_slice_sym_i8(
                a_cold_f.data() + static_cast<size_t>(c * d_in),
                ac_q.data() + static_cast<size_t>(c * d_in),
                d_in);
        }
        std::vector<int8_t> bc_q(static_cast<size_t>(d_out * cold));
        std::vector<float>  bc_s;
        const int64_t b_d_out = row_axis_b ? (d_out + 1) : d_out; // avoid cold == d_out ambiguity
        if (row_axis_b) {
            // Re-pack b_cold_f and b_hot with b_d_out rows
            b_hot.assign(static_cast<size_t>(b_d_out * k_hot), 0u);
            b_cold_f.assign(static_cast<size_t>(b_d_out * cold), 0.0f);
            for (int64_t o = 0; o < b_d_out; ++o) {
                const int64_t src_o = (o < d_out) ? o : (d_out - 1);
                for (int64_t p = 0; p < k_hot; ++p) {
                    const int64_t ok = perm[static_cast<size_t>(p)];
                    b_hot[static_cast<size_t>(o * k_hot + p)] = li8::f32_to_bf16_bits(b_orig[static_cast<size_t>(src_o * r + ok)]);
                }
                for (int64_t c = 0; c < cold; ++c) {
                    const int64_t ok = perm[static_cast<size_t>(k_hot + c)];
                    b_cold_f[static_cast<size_t>(o * cold + c)] = b_orig[static_cast<size_t>(src_o * r + ok)];
                }
            }
            bc_q.resize(static_cast<size_t>(b_d_out * cold));
            bc_s.resize(static_cast<size_t>(b_d_out));
            for (int64_t o = 0; o < b_d_out; ++o) {
                bc_s[static_cast<size_t>(o)] = li8::quantize_slice_sym_i8(
                    b_cold_f.data() + static_cast<size_t>(o * cold),
                    bc_q.data() + static_cast<size_t>(o * cold),
                    cold);
            }
        } else {
            bc_s.resize(static_cast<size_t>(cold));
            std::vector<float> col_f(static_cast<size_t>(d_out));
            std::vector<int8_t> col_q(static_cast<size_t>(d_out));
            for (int64_t c = 0; c < cold; ++c) {
                for (int64_t o = 0; o < d_out; ++o) col_f[static_cast<size_t>(o)] = b_cold_f[static_cast<size_t>(o * cold + c)];
                bc_s[static_cast<size_t>(c)] = li8::quantize_slice_sym_i8(col_f.data(), col_q.data(), d_out);
                for (int64_t o = 0; o < d_out; ++o) bc_q[static_cast<size_t>(o * cold + c)] = col_q[static_cast<size_t>(o)];
            }
        }

        const int64_t use_out = row_axis_b ? b_d_out : d_out;
        const int64_t bs_dim  = row_axis_b ? b_d_out : cold;
        std::vector<li8::SafetensorsWriteEntry> entries_s = {
            {stem + ".lora_rank_order.weight", li8::TensorDType::I32,  {r},             reinterpret_cast<const uint8_t*>(perm.data()), perm.size() * 4},
            {stem + ".lora_A.weight.bf16",     li8::TensorDType::BF16, {k_hot, d_in},   reinterpret_cast<const uint8_t*>(a_hot.data()), a_hot.size() * 2},
            {stem + ".lora_B.weight.bf16",     li8::TensorDType::BF16, {use_out, k_hot},reinterpret_cast<const uint8_t*>(b_hot.data()), b_hot.size() * 2},
            {stem + ".lora_A.weight.int8",     li8::TensorDType::I8,   {cold, d_in},    reinterpret_cast<const uint8_t*>(ac_q.data()), ac_q.size()},
            {stem + ".lora_A.weight.scale",    li8::TensorDType::F32,  {cold},          reinterpret_cast<const uint8_t*>(ac_s.data()), ac_s.size() * 4},
            {stem + ".lora_B.weight.int8",     li8::TensorDType::I8,   {use_out, cold}, reinterpret_cast<const uint8_t*>(bc_q.data()), bc_q.size()},
            {stem + ".lora_B.weight.scale",    li8::TensorDType::F32,  {bs_dim},        reinterpret_cast<const uint8_t*>(bc_s.data()), bc_s.size() * 4},
        };
        std::vector<std::pair<std::string, std::string>> meta = {{"schema", std::string(li8::kSchemaVersion)}};
        std::vector<uint8_t> buf_s;
        check(li8::serialize_safetensors(entries_s, meta, buf_s, &err), "deq_serialize_sliced", err);
        li8::SafetensorsHeaderView hdr_s;
        li8::ParsedInt8Adapter parsed_s;
        check(li8::parse_and_validate_int8_adapter_buffer(buf_s.data(), buf_s.size(), parsed_s, hdr_s, {}, &err),
              "deq_validate_sliced", err);
        std::vector<float> a_out_s, b_out_s;
        check(li8::dequantize_packed_module(parsed_s.modules[0], a_out_s, b_out_s, &err), "deq_module_sliced", err);

        // Hot ranks (original indices 4 and 1) must match BF16 bit-exactly!
        double hot_max_err = 0.0;
        for (int64_t p = 0; p < k_hot; ++p) {
            const int64_t ok = perm[static_cast<size_t>(p)];
            for (int64_t i = 0; i < d_in; ++i) {
                const float exp = li8::bf16_bits_to_f32(li8::f32_to_bf16_bits(a_orig[static_cast<size_t>(ok * d_in + i)]));
                hot_max_err = std::max(hot_max_err, std::fabs(double(a_out_s[static_cast<size_t>(ok * d_in + i)] - exp)));
            }
            for (int64_t o = 0; o < d_out; ++o) {
                const float exp = li8::bf16_bits_to_f32(li8::f32_to_bf16_bits(b_orig[static_cast<size_t>(o * r + ok)]));
                hot_max_err = std::max(hot_max_err, std::fabs(double(b_out_s[static_cast<size_t>(o * r + ok)] - exp)));
            }
        }
        check(hot_max_err == 0.0, row_axis_b ? "deq_sliced_row_hot_exact" : "deq_sliced_rank_hot_exact");

        // Compare full reconstructed B @ A against original B @ A (perm invariance + low INT8 err!)
        std::vector<double> a_ref_d(a_orig.begin(), a_orig.end());
        std::vector<double> b_ref_d(static_cast<size_t>(d_out * r));
        std::vector<double> b_got_d(static_cast<size_t>(d_out * r));
        for (int64_t o = 0; o < d_out; ++o) {
            for (int64_t k = 0; k < r; ++k) {
                b_ref_d[static_cast<size_t>(o * r + k)] = b_orig[static_cast<size_t>(o * r + k)];
                b_got_d[static_cast<size_t>(o * r + k)] = b_out_s[static_cast<size_t>(o * r + k)];
            }
        }
        const std::vector<double> id(static_cast<size_t>(d_in), 1.0);
        const auto s_ref = matmul_xa(1, d_in, r, id, a_ref_d);
        const auto s_got = matmul_xa(1, d_in, r, id, to_double_vec(a_out_s));
        const auto y_ref = matmul_bs(1, r, d_out, s_ref, b_ref_d);
        const auto y_got = matmul_bs(1, r, d_out, s_got, b_got_d);
        const double err_ba = rel_l2(y_ref, y_got);
        check(err_ba < 0.03, row_axis_b ? "deq_sliced_row_ba_err" : "deq_sliced_rank_ba_err",
              "rel_l2=" + std::to_string(err_ba));
    };
    test_sliced(false); // b_scale_axis=rank
    test_sliced(true);  // b_scale_axis=row

    // 8e: Plain BF16 header is NOT misclassified as INT8
    std::vector<uint16_t> plain_a(4, 0x3F80u), plain_b(4, 0x3F80u);
    std::vector<li8::SafetensorsWriteEntry> entries_bf16 = {
        {stem + ".lora_A.weight", li8::TensorDType::BF16, {2, 2}, reinterpret_cast<const uint8_t*>(plain_a.data()), plain_a.size() * 2},
        {stem + ".lora_B.weight", li8::TensorDType::BF16, {2, 2}, reinterpret_cast<const uint8_t*>(plain_b.data()), plain_b.size() * 2},
    };
    std::vector<uint8_t> buf_bf16;
    check(li8::serialize_safetensors(entries_bf16, {}, buf_bf16, &err), "deq_serialize_bf16", err);
    li8::SafetensorsHeaderView hdr_bf16;
    check(li8::parse_safetensors_header(buf_bf16.data(), buf_bf16.size(), hdr_bf16, &err), "deq_parse_bf16", err);
    check(!li8::is_int8_adapter_header(hdr_bf16), "plain_bf16_not_detected_as_int8");

    // 8f: Non-finite scale rejected fail-closed in dequantize_packed_module
    float nan_sc = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> bad_a_sc(static_cast<size_t>(r), nan_sc);
    std::vector<li8::SafetensorsWriteEntry> entries_nan = {
        {stem + ".lora_A.weight.int8",  li8::TensorDType::I8,  {r, d_in},  reinterpret_cast<const uint8_t*>(a_i8.data()), a_i8.size()},
        {stem + ".lora_A.weight.scale", li8::TensorDType::F32, {r},        reinterpret_cast<const uint8_t*>(bad_a_sc.data()), bad_a_sc.size() * 4},
        {stem + ".lora_B.weight.int8",  li8::TensorDType::I8,  {d_out, r}, reinterpret_cast<const uint8_t*>(b_i8.data()), b_i8.size()},
        {stem + ".lora_B.weight.scale", li8::TensorDType::F32, {r},        reinterpret_cast<const uint8_t*>(b_sc.data()), b_sc.size() * 4},
    };
    std::vector<uint8_t> buf_nan;
    check(li8::serialize_safetensors(entries_nan, {}, buf_nan, &err), "deq_serialize_nan", err);
    li8::SafetensorsHeaderView hdr_nan;
    li8::ParsedInt8Adapter parsed_nan;
    check(li8::parse_and_validate_int8_adapter_buffer(buf_nan.data(), buf_nan.size(), parsed_nan, hdr_nan, {}, &err),
          "deq_validate_nan_hdr", err);
    check(!li8::dequantize_packed_module(parsed_nan.modules[0], a_dec, b_dec, &err), "deq_reject_nan_scale");
}

} // namespace

int main() {
    test_float_conversions();
    test_schema_roundtrip_and_negative();
    test_python_interop_fixture();
    test_wht_involution();
    test_k1s_fused_3slot_ref();
    test_gauge_wht32_rslora_skew_stress();
    test_loader_resolution_and_dequant();

    const char* home = std::getenv("HOME");
    const std::string h = home ? std::string(home) : std::string();
    const char* env_s1 = std::getenv("CORE_V6_SLOT1_PATH");
    const char* env_s2 = std::getenv("CORE_V6_SLOT2_PATH");

    test_real_core_v6_adapter("slot1_super_living_core", {
        env_s1 ? fs::path(env_s1) : fs::path(),
        h.empty() ? fs::path() : fs::path(h + "/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/companion/slot1_super_living_core/adapter_model.safetensors"),
    });
    test_real_core_v6_adapter("slot2_c1_software", {
        env_s2 ? fs::path(env_s2) : fs::path(),
        h.empty() ? fs::path() : fs::path(h + "/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/companion/slot2_c1_software/adapter_model.safetensors"),
    });

    std::cout << "\n=== SUMMARY: pass=" << g_pass << " fail=" << g_fail << " skip=" << g_skip << " ===\n";
    return (g_fail == 0) ? 0 : 1;
}
