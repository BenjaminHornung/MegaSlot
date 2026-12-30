// Wave-93 Track 1 (W93-R2-A): CPU + ASan/UBSan verification for Sound Post-Block-39
// V4 3x2 Zero-LMHead Macro-Halt Certificate.
//
// Strictly 0% GPU. Loads the REAL Core v7.5-S artifact:
//   /mnt/models/companions/zero_lmhead_v4_cert_v75s/zero_lmhead_v4_norms.safetensors
//
// Verifies:
//   (a) 0 false skips across 20,000 adversarial perturbed logit trials (both geometric
//       unit-direction perturbations AND exact worst-case all-147,456-row norm bounds).
//   (b) Exact R_pair tightening vs scalar 2*R_max on real Core v7.5-S row norms.
//   (c) M=4 all-rows conjunction, use_prev_mask composition, reserved -INF & banned tokens,
//       and fail-closed guards (NaN/+Inf/tie/delta_h=0/TAU=0/corrupt safetensors).
//   (d) settings_registry.hpp uniqueness + all 3 new flags default "0" / "" / "0.0".
//   (e) graph_any_order::parse_signature classifies the new kernel cleanly (0 globals, 0 Opaque).

#include "graph_any_order.hpp"
#include "nemochonk_v4_macro_zero_lmhead_halt.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace zlh = hf::nemochonk::v4_macro_zlh;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

static bool write_synthetic_st(
    const fs::path& path,
    const std::string& header_json,
    const std::vector<float>& payload)
{
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    uint8_t lb[8] = {};
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((hlen >> (i * 8)) & 0xFFu);
    f.write(reinterpret_cast<const char*>(lb), 8);
    f.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }
    return static_cast<bool>(f);
}

static void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    bool all_unique = true;
    for (const auto& sp : reg) {
        if (!seen.insert(sp.name).second) {
            std::fprintf(stderr, "[FAIL] duplicate settings_registry key: %s\n", sp.name);
            all_unique = false;
        }
    }
    check(all_unique, "settings_registry: all keys unique");

    const auto* f_halt = hf::settings::find_spec("NEFON_V4_MACRO_ZERO_LMHEAD_HALT");
    const auto* f_path = hf::settings::find_spec("NEFON_V4_ZERO_LMHEAD_NORMS_PATH");
    const auto* f_dh   = hf::settings::find_spec("NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H");
    check(f_halt != nullptr && f_halt->type == hf::settings::Type::Bool &&
              std::string(f_halt->default_value) == "0",
          "settings_registry: NEFON_V4_MACRO_ZERO_LMHEAD_HALT Bool default \"0\"");
    check(f_path != nullptr && f_path->type == hf::settings::Type::String &&
              std::string(f_path->default_value).empty(),
          "settings_registry: NEFON_V4_ZERO_LMHEAD_NORMS_PATH String default \"\"");
    check(f_dh != nullptr && f_dh->type == hf::settings::Type::Float &&
              std::string(f_dh->default_value) == "0.0" &&
              f_dh->has_range && f_dh->min_value == 0.0 && f_dh->max_value == 20.0,
          "settings_registry: NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H Float default \"0.0\" [0.0, 20.0]");

    const auto rep_ok = hf::settings::validate({
        "NEFON_V4_MACRO_ZERO_LMHEAD_HALT=0",
        "NEFON_V4_ZERO_LMHEAD_NORMS_PATH=",
        "NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H=0.0",
    });
    check(rep_ok.errors.empty() && rep_ok.warnings.empty() && rep_ok.unknown.empty(),
          "settings_registry: defaults validate cleanly (0 errors, 0 warnings, 0 unknown)");

    const auto rep_hi = hf::settings::validate({"NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H=25.0"});
    check(!rep_hi.warnings.empty(), "settings_registry: delta_h=25.0 warns out of range");

    const auto rep_lo = hf::settings::validate({"NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H=-0.5"});
    check(!rep_lo.warnings.empty(), "settings_registry: delta_h=-0.5 warns out of range");

    float dh = 99.0f;
    std::string err;
    check(zlh::parse_delta_h_strict(nullptr, dh, &err) && dh == 0.0f, "parse_delta_h_strict: null -> 0.0");
    check(zlh::parse_delta_h_strict("", dh, &err) && dh == 0.0f, "parse_delta_h_strict: empty -> 0.0");
    check(zlh::parse_delta_h_strict("0.0", dh, &err) && dh == 0.0f, "parse_delta_h_strict: 0.0");
    check(zlh::parse_delta_h_strict("20.0", dh, &err) && dh == 20.0f, "parse_delta_h_strict: 20.0");
    check(zlh::parse_delta_h_strict("0.75", dh, &err) && std::fabs(dh - 0.75f) < 1e-7f, "parse_delta_h_strict: 0.75");
    check(!zlh::parse_delta_h_strict("-0.01", dh, &err), "parse_delta_h_strict: rejects negative");
    check(!zlh::parse_delta_h_strict("20.01", dh, &err), "parse_delta_h_strict: rejects >20");
    check(!zlh::parse_delta_h_strict("nan", dh, &err), "parse_delta_h_strict: rejects nan");
    check(!zlh::parse_delta_h_strict("inf", dh, &err), "parse_delta_h_strict: rejects inf");
    check(!zlh::parse_delta_h_strict("1.0x", dh, &err), "parse_delta_h_strict: rejects trailing chars");
    check(!zlh::parse_delta_h_strict("abc", dh, &err), "parse_delta_h_strict: rejects non-numeric");
}

static void test_loader_fail_closed_and_real_file(zlh::ZeroLmHeadNormsHost& real_norms) {
    const std::string real_path =
        "/mnt/models/companions/zero_lmhead_v4_cert_v75s/zero_lmhead_v4_norms.safetensors";
    std::string err;
    const bool ok = zlh::load_zero_lmhead_norms_safetensors(
        real_path, real_norms, &err, zlh::kDefaultVocabSize, zlh::kDefaultHiddenDim);
    check(ok, ("load real zero_lmhead_v4_norms.safetensors: " + err).c_str());
    check(real_norms.valid(), "real norms valid()");
    check(real_norms.schema_version == "zero_lmhead_v4_cert_v1", "real schema_version exact");
    check(real_norms.source_kind == "exl3_output", "real source_kind == exl3_output");
    check(real_norms.vocab_size == 147456u, "real vocab_size == 147456");
    check(real_norms.hidden_dim == 3072u, "real hidden_dim == 3072");
    check(real_norms.has_centered_norms && real_norms.centered_row_l2_fp32.size() == 147456u,
          "real centered_row_l2_fp32 loaded");
    check(real_norms.has_mean_row && real_norms.mean_row_fp32.size() == 3072u,
          "real mean_row_fp32 loaded");
    check(real_norms.r_max_id == 1032, "real r_max_id == 1032");
    check(std::fabs(real_norms.r_max - 1.69701612f) < 1e-6f, "real r_max == 1.69701612");
    check(std::fabs(real_norms.r_max2 - 1.62649608f) < 1e-6f, "real r_max2 == 1.62649608");

    const auto st = zlh::compute_r_pair_tightening_stats(real_norms);
    check(st.scalar_2rmax > 3.39 && st.p50_r_pair < st.scalar_2rmax, "R_pair median < 2*R_max");
    check(st.median_tightening_pct > 20.0 && st.median_tightening_pct < 25.0,
          "R_pair median tightening ~21.4% vs 2*R_max");
    check(st.max_id_tightening_pct > 2.0 && st.max_id_tightening_pct < 3.0,
          "R_pair at max-norm id=1032 uses r_max2 (~2.08% tighter vs 2*R_max)");
    std::printf(
        "  [REAL NORMS] V=%u H=%u R_max=%.8f(id=%d) R_max2=%.8f | "
        "2*R_max=%.6f R_pair[min=%.6f p50=%.6f mean=%.6f p95=%.6f max=%.6f] | "
        "tighten[p50=%.2f%% mean=%.2f%% id1032=%.2f%%]\n",
        real_norms.vocab_size, real_norms.hidden_dim,
        real_norms.r_max, real_norms.r_max_id, real_norms.r_max2,
        st.scalar_2rmax, st.min_r_pair, st.p50_r_pair, st.mean_r_pair, st.p95_r_pair, st.max_r_pair,
        st.median_tightening_pct, st.mean_tightening_pct, st.max_id_tightening_pct);

    // Wrong expected_vocab / expected_dim must fail closed.
    zlh::ZeroLmHeadNormsHost bad_out;
    check(!zlh::load_zero_lmhead_norms_safetensors(real_path, bad_out, &err, 147455u, 3072u),
          "loader rejects wrong expected_vocab");
    check(!zlh::load_zero_lmhead_norms_safetensors(real_path, bad_out, &err, 147456u, 2048u),
          "loader rejects wrong expected_dim");
    check(!zlh::load_zero_lmhead_norms_safetensors("", bad_out, &err),
          "loader rejects empty path");
    check(!zlh::load_zero_lmhead_norms_safetensors("/tmp/does_not_exist_w93_zlh.safetensors", bad_out, &err),
          "loader rejects missing file");

    // Synthetic malformed files in a dedicated temp directory.
    const fs::path tmp_dir = fs::temp_directory_path() / "w93_t1_zlh_unit_tmp";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    {
        const fs::path p = tmp_dir / "tiny.safetensors";
        std::ofstream(p, std::ios::binary) << "1234";
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err), "loader rejects <8B file");
    }
    {
        const fs::path p = tmp_dir / "bad_hlen.safetensors";
        std::ofstream f(p, std::ios::binary);
        const uint64_t huge = 999999ULL;
        f.write(reinterpret_cast<const char*>(&huge), 8);
        f.close();
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err), "loader rejects header_len > file");
    }
    {
        const fs::path p = tmp_dir / "bad_json.safetensors";
        check(write_synthetic_st(p, "{not valid json", {}), "write bad_json");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err), "loader rejects corrupt JSON");
    }
    {
        const fs::path p = tmp_dir / "missing_row.safetensors";
        const std::string hdr =
            R"({"lm_head.mean_row_fp32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        check(write_synthetic_st(p, hdr, {1.0f, 2.0f}), "write missing_row");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects missing lm_head.row_l2_fp32");
    }
    {
        const fs::path p = tmp_dir / "wrong_dtype.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}})";
        check(write_synthetic_st(p, hdr, {1.0f, 1.0f}), "write wrong_dtype");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects non-F32 dtype");
    }
    {
        const fs::path p = tmp_dir / "nan_norm.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.8f, 0.9f}),
              "write nan_norm");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects NaN norm");
    }
    {
        const fs::path p = tmp_dir / "inf_norm.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {1.0f, std::numeric_limits<float>::infinity(), 0.8f, 0.9f}),
              "write inf_norm");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects Inf norm");
    }
    {
        const fs::path p = tmp_dir / "neg_norm.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {1.0f, -0.01f, 0.8f, 0.9f}),
              "write neg_norm");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects negative norm");
    }
    {
        const fs::path p = tmp_dir / "tampered_rmax.safetensors";
        const std::string hdr =
            R"({"__metadata__":{"R_max":"1.2"},"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {1.0f, 1.5f, 0.8f, 0.9f}),
              "write tampered_rmax");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects tensor max > metadata R_max");
    }
    {
        const fs::path p = tmp_dir / "all_zero.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {0.0f, 0.0f, 0.0f, 0.0f}),
              "write all_zero");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects all-zero norms");
    }
    {
        const fs::path p = tmp_dir / "bad_offsets.safetensors";
        const std::string hdr =
            R"({"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}})";
        check(write_synthetic_st(p, hdr, {1.0f, 1.0f, 1.0f}),
              "write bad_offsets");
        check(!zlh::load_zero_lmhead_norms_safetensors(p.string(), bad_out, &err),
              "loader rejects mismatched data_offsets");
    }
    {
        const fs::path p = tmp_dir / "valid_min.safetensors";
        const std::string hdr =
            R"({"__metadata__":{"R_max":"1.5"},"lm_head.row_l2_fp32":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        check(write_synthetic_st(p, hdr, {0.7f, 1.5f, 0.9f, 1.1f}),
              "write valid_min");
        zlh::ZeroLmHeadNormsHost min_out;
        check(zlh::load_zero_lmhead_norms_safetensors(p.string(), min_out, &err, 4u, 0u) &&
                  min_out.r_max == 1.5f && min_out.r_max2 == 1.1f && min_out.r_max_id == 1 &&
                  !min_out.has_centered_norms && !min_out.has_mean_row,
              "loader accepts valid minimal row_l2-only safetensors");
    }
    fs::remove_all(tmp_dir);
}

static void test_20k_adversarial_trials(const zlh::ZeroLmHeadNormsHost& real_norms) {
    std::mt19937_64 rng(0x5739335431ULL);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> pick_vocab(0u, real_norms.vocab_size - 1u);

    constexpr int kTrials = 20000;
    const float kDeltaGrid[6] = {0.05f, 0.15f, 0.35f, 0.75f, 1.50f, 3.00f};

    int false_skips_pair = 0;
    int false_skips_scalar = 0;
    int certified_pair = 0;
    int certified_scalar = 0;
    int extra_pair_only = 0;

    // Part 1: 20,000 adversarial trials directly against ALL 147,456 real Core v7.5-S row norms.
    // For each trial we draw random real (id1, id2), realistic logit margin (including tight
    // boundary trials right around R_pair * delta_h), and apply worst-case opposite-sign
    // Cauchy-Schwarz logit perturbations across the winning row and EVERY competing row:
    //   z'_{id1} = z_{id1} - ||w_{id1}||_2 * dh
    //   z'_j     = z_j     + ||w_j||_2     * dh   (for j != id1)
    // A competing token can flip argmax iff max_{j != id1} (z_j + ||w_j||_2 * dh) >= z_{id1} - ||w_{id1}||_2 * dh.
    // We inject a worst-case high-norm competitor (id=1032 or id=37664 or random) at z2 and at z2 - eps!
    for (int t = 0; t < kTrials; ++t) {
        const float dh = kDeltaGrid[t % 6];
        int32_t id1 = static_cast<int32_t>(pick_vocab(rng));
        if (t % 17 == 0) id1 = real_norms.r_max_id;  // stress exact max-norm row (id=1032)
        int32_t id2 = static_cast<int32_t>(pick_vocab(rng));
        if (id2 == id1) id2 = (id1 + 1) % static_cast<int32_t>(real_norms.vocab_size);
        if (t % 11 == 0) {
            id2 = (id1 == real_norms.r_max_id) ? 37664 : real_norms.r_max_id;
        }

        const float w1 = real_norms.row_l2_fp32[static_cast<size_t>(id1)];
        const float w2 = real_norms.row_l2_fp32[static_cast<size_t>(id2)];
        const double r_pair = zlh::compute_r_pair_upper_f64(
            id1, real_norms.row_l2_fp32.data(), real_norms.vocab_size,
            real_norms.r_max, real_norms.r_max2, real_norms.r_max_id);
        const double r_scalar = 2.0 * static_cast<double>(real_norms.r_max);

        const float z2 = 5.0f + 4.0f * gauss(rng);
        float margin = 0.0f;
        if (t % 4 == 0) {
            // Razor-tight adversarial margin right around R_pair * dh
            const float jitter = (u01(rng) - 0.5f) * 0.15f;
            margin = static_cast<float>(std::max(0.0, r_pair * static_cast<double>(dh) * (1.0 + jitter)));
        } else if (t % 4 == 1) {
            // Razor-tight adversarial margin right around 2 * R_max * dh
            const float jitter = (u01(rng) - 0.5f) * 0.15f;
            margin = static_cast<float>(std::max(0.0, r_scalar * static_cast<double>(dh) * (1.0 + jitter)));
        } else if (t % 4 == 2) {
            // Mid margin between typical 0.1 and 8.0 logits
            margin = 0.05f + 8.0f * u01(rng);
        } else {
            // Exact boundary equal to R_pair * dh or 2 * R_max * dh (must NOT skip!)
            margin = static_cast<float>((t % 8 == 3 ? r_pair : r_scalar) * static_cast<double>(dh));
        }
        const float z1 = z2 + margin;

        const bool cert_pair = zlh::certify_top2_argmax_stable(
            id1, z1, id2, z2,
            real_norms.row_l2_fp32.data(), real_norms.vocab_size,
            real_norms.r_max, real_norms.r_max2, real_norms.r_max_id, dh);
        const bool cert_scalar = zlh::certify_top2_argmax_stable(
            id1, z1, id2, z2,
            nullptr, real_norms.vocab_size,
            real_norms.r_max, real_norms.r_max2, real_norms.r_max_id, dh);

        if (cert_pair) ++certified_pair;
        if (cert_scalar) ++certified_scalar;
        if (cert_pair && !cert_scalar) ++extra_pair_only;

        // Adversarial worst-case perturbed logits across id1, id2, AND the worst-norm other token id_max.
        const int32_t id_worst_other =
            (id1 == real_norms.r_max_id) ? 37664 : real_norms.r_max_id;
        const float w_worst = real_norms.row_l2_fp32[static_cast<size_t>(id_worst_other)];
        const double z1_pert = static_cast<double>(z1) - static_cast<double>(w1) * static_cast<double>(dh);
        const double z2_pert = static_cast<double>(z2) + static_cast<double>(w2) * static_cast<double>(dh);
        const double zw_pert = static_cast<double>(z2) + static_cast<double>(w_worst) * static_cast<double>(dh);
        const bool flipped = (z2_pert >= z1_pert) || (zw_pert >= z1_pert);

        if (cert_pair && flipped) ++false_skips_pair;
        if (cert_scalar && flipped) ++false_skips_scalar;
    }

    // Part 2: 2,000 concrete geometric linear-readout trials in R^16 using REAL Core v7.5-S row norms.
    // Verifies ||delta_h||_2 <= dh => argmax_v <w_v, h + delta_h> == id1 whenever certified!
    constexpr int kGeoTrials = 2000;
    constexpr int kGeoVocab = 128;
    constexpr int kGeoDim = 16;
    int geo_false_skips = 0;
    int geo_certified = 0;
    std::vector<float> W(static_cast<size_t>(kGeoVocab) * kGeoDim);
    std::vector<float> w_norms(kGeoVocab);
    std::vector<float> logits(kGeoVocab);
    std::vector<float> logits_pert(kGeoVocab);
    float h[kGeoDim], dh_vec[kGeoDim];

    for (int t = 0; t < kGeoTrials; ++t) {
        float rm = 0.0f, rm2 = 0.0f;
        int32_t rm_id = -1;
        for (int v = 0; v < kGeoVocab; ++v) {
            const float target_norm = (v == 0) ? real_norms.r_max
                                    : (v == 1) ? real_norms.r_max2
                                    : real_norms.row_l2_fp32[pick_vocab(rng)];
            float sq = 0.0f;
            for (int d = 0; d < kGeoDim; ++d) {
                const float g = gauss(rng);
                W[static_cast<size_t>(v) * kGeoDim + d] = g;
                sq += g * g;
            }
            const float scale = target_norm / std::sqrt(std::max(sq, 1e-12f));
            float exact_sq = 0.0f;
            for (int d = 0; d < kGeoDim; ++d) {
                float& entry = W[static_cast<size_t>(v) * kGeoDim + d];
                entry *= scale;
                exact_sq += entry * entry;
            }
            // Directed-upward FP32 norm matching zero_lmhead_v4_norms.safetensors contract.
            float nv = std::nextafter(std::sqrt(exact_sq), std::numeric_limits<float>::infinity());
            w_norms[v] = nv;
            if (nv > rm) { rm2 = rm; rm = nv; rm_id = v; }
            else if (nv > rm2) { rm2 = nv; }
        }
        for (int d = 0; d < kGeoDim; ++d) h[d] = 4.0f * gauss(rng);
        for (int v = 0; v < kGeoVocab; ++v) {
            double acc = 0.0;
            for (int d = 0; d < kGeoDim; ++d) {
                acc += static_cast<double>(W[static_cast<size_t>(v) * kGeoDim + d]) * h[d];
            }
            logits[v] = static_cast<float>(acc);
        }
        const auto t2 = zlh::find_top2_row_cpu(logits.data(), kGeoVocab);
        if (!t2.valid) continue;
        const float dh = (t % 5 == 0) ? 0.05f : (t % 5 == 1 ? 0.25f : (t % 5 == 2 ? 0.8f : (t % 5 == 3 ? 2.0f : 5.0f)));
        const bool cert = zlh::certify_top2_argmax_stable(
            t2.id1, t2.z1, t2.id2, t2.z2, w_norms.data(), kGeoVocab, rm, rm2, rm_id, dh);
        if (cert) ++geo_certified;

        // Worst-case adversarial direction aligned with (w_{id2} - w_{id1})!
        float dsq = 0.0f;
        for (int d = 0; d < kGeoDim; ++d) {
            dh_vec[d] = W[static_cast<size_t>(t2.id2) * kGeoDim + d] -
                        W[static_cast<size_t>(t2.id1) * kGeoDim + d];
            dsq += dh_vec[d] * dh_vec[d];
        }
        const float inv = (dsq > 1e-12f) ? (dh / std::sqrt(dsq)) : 0.0f;
        for (int d = 0; d < kGeoDim; ++d) dh_vec[d] *= inv;

        // Also guarantee ||dh_vec||_2 <= dh strictly (guard FP32 rounding).
        double exact_dh_sq = 0.0;
        for (int d = 0; d < kGeoDim; ++d) exact_dh_sq += double(dh_vec[d]) * dh_vec[d];
        if (exact_dh_sq > double(dh) * double(dh)) {
            const float shrink = static_cast<float>(double(dh) / std::sqrt(exact_dh_sq)) * 0.99999f;
            for (int d = 0; d < kGeoDim; ++d) dh_vec[d] *= shrink;
        }
        for (int v = 0; v < kGeoVocab; ++v) {
            double acc = 0.0;
            for (int d = 0; d < kGeoDim; ++d) {
                acc += static_cast<double>(W[static_cast<size_t>(v) * kGeoDim + d]) *
                       (static_cast<double>(h[d]) + static_cast<double>(dh_vec[d]));
            }
            logits_pert[v] = static_cast<float>(acc);
        }
        const auto t2p = zlh::find_top2_row_cpu(logits_pert.data(), kGeoVocab);
        if (cert && (!t2p.valid || t2p.id1 != t2.id1)) {
            ++geo_false_skips;
        }
    }

    check(false_skips_pair == 0, "20,000 adversarial real-norm trials: 0 false skips (per-row R_pair)");
    check(false_skips_scalar == 0, "20,000 adversarial real-norm trials: 0 false skips (scalar 2*R_max)");
    check(geo_false_skips == 0, "2,000 geometric W*(h+dh) adversarial trials: 0 false skips");
    check(extra_pair_only > 0, "per-row R_pair certifies strictly more trials than scalar 2*R_max");
    std::printf(
        "  [ADVERSARIAL] %d real-norm trials: false_skips(pair=%d, scalar=%d) cert(pair=%d, scalar=%d, pair_only=+%d) | "
        "%d geo trials: false_skips=%d cert=%d\n",
        kTrials, false_skips_pair, false_skips_scalar, certified_pair, certified_scalar, extra_pair_only,
        kGeoTrials, geo_false_skips, geo_certified);

    // Explicit exact boundary check at id1 == r_max_id (1032) using r_max2 (1.62649608).
    {
        const double r_at_max = zlh::compute_r_pair_upper_f64(
            real_norms.r_max_id, real_norms.row_l2_fp32.data(), real_norms.vocab_size,
            real_norms.r_max, real_norms.r_max2, real_norms.r_max_id);
        const double r_expected = static_cast<double>(real_norms.r_max) + static_cast<double>(real_norms.r_max2);
        check(std::fabs(r_at_max - r_expected) < 1e-12, "id1==r_max_id uses exact r_max + r_max2");
        const float dh = 1.0f;
        const float z2 = 0.0f;
        const float z1_eq = static_cast<float>(r_expected);
        const float z1_gt = std::nextafter(z1_eq, 100.0f);
        check(!zlh::certify_top2_argmax_stable(
                  real_norms.r_max_id, z1_eq, 37664, z2,
                  real_norms.row_l2_fp32.data(), real_norms.vocab_size,
                  real_norms.r_max, real_norms.r_max2, real_norms.r_max_id, dh),
              "strict inequality: exact equality margin == R_pair*dh fails closed");
        check(zlh::certify_top2_argmax_stable(
                  real_norms.r_max_id, z1_gt, 37664, z2,
                  real_norms.row_l2_fp32.data(), real_norms.vocab_size,
                  real_norms.r_max, real_norms.r_max2, real_norms.r_max_id, dh),
              "strict inequality: margin > R_pair*dh certifies");
        // Same margin fails under scalar 2*R_max!
        check(!zlh::certify_top2_argmax_stable(
                  real_norms.r_max_id, z1_gt, 37664, z2,
                  nullptr, real_norms.vocab_size,
                  real_norms.r_max, real_norms.r_max2, real_norms.r_max_id, dh),
              "scalar 2*R_max is strictly more conservative at id1==r_max_id");
    }
}

static void test_m4_conjunction_and_fail_closed() {
    constexpr uint32_t V = 16u;
    constexpr int M = 4;
    const std::vector<float> norms = {
        0.9f, 1.0f, 1.1f, 0.8f, 1.2f, 0.95f, 1.05f, 1.0f,
        0.85f, 1.6f, 0.9f, 1.3f, 0.7f, 1.1f, 1.0f, 1.4f
    };
    const float r_max = 1.6f;
    const float r_max2 = 1.4f;
    const int32_t r_max_id = 9;
    const float dh = 0.5f;  // max R_pair*dh <= 3.0*0.5 = 1.5

    auto make_cert_row = [&](std::vector<float>& dst, int m, int32_t win_id, float margin) {
        float* row = dst.data() + static_cast<size_t>(m) * V;
        for (uint32_t i = 0; i < V; ++i) row[i] = 0.0f;
        row[win_id] = margin;
    };

    // All 4 rows pass -> skip_r2 == true, escalate_flag == 0.
    {
        std::vector<float> logits(static_cast<size_t>(M) * V, 0.0f);
        for (int m = 0; m < M; ++m) make_cert_row(logits, m, m, 3.0f);
        uint8_t mask[M] = {1, 1, 1, 1};
        int32_t esc = 1;
        const bool skip = zlh::certify_batch_post_b39_cpu(
            logits.data(), V, M, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false);
        check(skip && esc == 0 && mask[0] == 0 && mask[1] == 0 && mask[2] == 0 && mask[3] == 0,
              "M=4 conjunction: all 4 certified -> skip_r2=true, esc=0");
    }

    // Any 1 failing row prevents skip_r2 for the entire M=4 packet.
    for (int fail_row = 0; fail_row < M; ++fail_row) {
        std::vector<float> logits(static_cast<size_t>(M) * V, 0.0f);
        for (int m = 0; m < M; ++m) {
            make_cert_row(logits, m, m, (m == fail_row) ? 0.5f : 3.0f);
        }
        uint8_t mask[M] = {1, 1, 1, 1};
        int32_t esc = 0;
        const bool skip = zlh::certify_batch_post_b39_cpu(
            logits.data(), V, M, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false);
        bool mask_ok = true;
        for (int m = 0; m < M; ++m) {
            if (mask[m] != (m == fail_row ? 1u : 0u)) mask_ok = false;
        }
        check(!skip && esc == 1 && mask_ok, "M=4 conjunction: single failing row forces esc=1");
    }

    // use_prev_mask=true preserves row_mask==0 from halt_head (even if that row's margin is small!).
    {
        std::vector<float> logits(static_cast<size_t>(M) * V, 0.0f);
        make_cert_row(logits, 0, 0, 0.1f);  // halted by halt_head
        make_cert_row(logits, 1, 1, 3.0f);
        make_cert_row(logits, 2, 2, 3.0f);
        make_cert_row(logits, 3, 3, 3.0f);
        uint8_t mask[M] = {0, 1, 1, 1};
        int32_t esc = 1;
        const bool skip = zlh::certify_batch_post_b39_cpu(
            logits.data(), V, M, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, true);
        check(skip && esc == 0 && mask[0] == 0 && mask[1] == 0 && mask[2] == 0 && mask[3] == 0,
              "M=4 use_prev_mask: halt_head(0) + zlh(1,2,3) -> skip_r2=true, esc=0");
    }

    // NaN anywhere in row (non-top-2 slot!) fails closed.
    {
        std::vector<float> logits(V, 0.0f);
        logits[0] = 10.0f;
        logits[13] = std::numeric_limits<float>::quiet_NaN();
        uint8_t mask[1] = {1};
        int32_t esc = 0;
        check(!zlh::certify_batch_post_b39_cpu(
                  logits.data(), V, 1, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false) &&
                  esc == 1 && mask[0] == 1,
              "NaN in non-top-2 slot fails closed");
    }

    // +Inf anywhere in row fails closed.
    {
        std::vector<float> logits(V, 0.0f);
        logits[0] = 10.0f;
        logits[7] = std::numeric_limits<float>::infinity();
        uint8_t mask[1] = {1};
        int32_t esc = 0;
        check(!zlh::certify_batch_post_b39_cpu(
                  logits.data(), V, 1, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false) &&
                  esc == 1 && mask[0] == 1,
              "+Inf in row fails closed");
    }

    // Tie z1 == z2 fails closed.
    {
        std::vector<float> logits(V, 0.0f);
        logits[2] = 10.0f;
        logits[5] = 10.0f;
        uint8_t mask[1] = {1};
        int32_t esc = 0;
        check(!zlh::certify_batch_post_b39_cpu(
                  logits.data(), V, 1, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false) &&
                  esc == 1 && mask[0] == 1,
              "top-1 tie z1==z2 fails closed");
    }

    // -Inf (reserved mask) and banned_tok are safely excluded without false fail-closed.
    {
        std::vector<float> logits(V, 0.0f);
        logits[0] = 10.0f;
        logits[1] = 20.0f;  // banned_tok=1
        logits[2] = -std::numeric_limits<float>::infinity();  // reserved masked
        uint8_t mask[1] = {1};
        int32_t esc = 1;
        check(zlh::certify_batch_post_b39_cpu(
                  logits.data(), V, 1, 1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false) &&
                  esc == 0 && mask[0] == 0,
              "banned_tok and -Inf reserved tokens excluded cleanly");
    }

    // All -Inf fails closed.
    {
        std::vector<float> logits(V, -std::numeric_limits<float>::infinity());
        uint8_t mask[1] = {1};
        int32_t esc = 0;
        check(!zlh::certify_batch_post_b39_cpu(
                  logits.data(), V, 1, -1, -1, norms.data(), r_max, r_max2, r_max_id, dh, mask, &esc, false) &&
                  esc == 1 && mask[0] == 1,
              "all -Inf row fails closed");
    }

    // delta_h == 0, -0, negative, NaN, Inf fail closed.
    {
        const float bad_dhs[] = {0.0f, -0.0f, -1.0f,
                                 std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity()};
        std::vector<float> logits(V, 0.0f);
        logits[0] = 100.0f;
        for (float bdh : bad_dhs) {
            uint8_t mask[1] = {1};
            int32_t esc = 0;
            check(!zlh::certify_batch_post_b39_cpu(
                      logits.data(), V, 1, -1, -1, norms.data(), r_max, r_max2, r_max_id, bdh, mask, &esc, false) &&
                      esc == 1 && mask[0] == 1,
                  "non-positive/non-finite delta_h_max fails closed");
        }
    }

    // macro_zero_lmhead_halt_step_eligible guards (including TAU == 0.0!).
    {
        zlh::MacroZlhStepInput base{};
        base.active = true;
        base.step_v4_macro_r2 = true;
        base.macro_tau = 0.5f;
        base.skip_p1_lmhead = false;
        base.sampled_commit_any = false;
        base.return_logits = false;
        base.caller_needs_logits = false;
        base.dola_active = false;
        base.rwf_verify_active = false;
        base.audit_enabled = false;
        base.has_logits_buf = true;
        base.has_row_mask = true;
        base.has_escalate_flag = true;
        base.vocab_size = 147456;
        base.M = 4;
        check(zlh::macro_zero_lmhead_halt_step_eligible(base), "step eligible baseline OK");

        auto t = base; t.active = false;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when !active");
        t = base; t.step_v4_macro_r2 = false;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when !step_v4_macro_r2");
        t = base; t.macro_tau = 0.0f;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when TAU == 0.0");
        t = base; t.macro_tau = -0.5f;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when TAU < 0.0");
        t = base; t.skip_p1_lmhead = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when skip_p1_lmhead");
        t = base; t.sampled_commit_any = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when sampled_commit_any");
        t = base; t.return_logits = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when return_logits");
        t = base; t.caller_needs_logits = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when caller_needs_logits");
        t = base; t.dola_active = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when dola_active");
        t = base; t.rwf_verify_active = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when rwf_verify_active");
        t = base; t.audit_enabled = true;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when audit_enabled");
        t = base; t.has_logits_buf = false;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when !has_logits_buf");
        t = base; t.has_row_mask = false;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when !has_row_mask");
        t = base; t.has_escalate_flag = false;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when !has_escalate_flag");
        t = base; t.vocab_size = 1;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when vocab_size < 2");
        t = base; t.M = 0;
        check(!zlh::macro_zero_lmhead_halt_step_eligible(t), "ineligible when M == 0");
    }
}

static void test_any_order_signature() {
    const char* sig =
        "void hf::nemochonk::v4_macro_zlh::dev_detail::v4_macro_zero_lmhead_halt_gate_kernel("
        "float const*, float const*, unsigned char*, int*, int, int, int, int, float, float, int, float, int)";
    const auto parsed = hf::any_order::parse_signature(sig);
    check(!parsed.opaque, "any_order: kernel signature not opaque");
    check(!parsed.uses_globals, "any_order: kernel uses zero __device__ globals");
    check(parsed.args.size() == 13u, "any_order: kernel arg count == 13");
    bool no_opaque_args = true;
    for (auto a : parsed.args) {
        if (a == hf::any_order::Arg::Opaque) no_opaque_args = false;
    }
    check(no_opaque_args, "any_order: zero Arg::Opaque parameters");
    if (parsed.args.size() == 13u) {
        check(parsed.args[0] == hf::any_order::Arg::Read &&
                  parsed.args[1] == hf::any_order::Arg::Read &&
                  parsed.args[2] == hf::any_order::Arg::Write &&
                  parsed.args[3] == hf::any_order::Arg::Write,
              "any_order: Read/Read/Write/Write pointer classification exact");
    }
}

}  // namespace

int main() {
    test_settings_registry();
    zlh::ZeroLmHeadNormsHost real_norms;
    test_loader_fail_closed_and_real_file(real_norms);
    if (real_norms.valid()) {
        test_20k_adversarial_trials(real_norms);
    }
    test_m4_conjunction_and_fail_closed();
    test_any_order_signature();
    std::printf("test_w93_v4_macro_zero_lmhead_halt_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
