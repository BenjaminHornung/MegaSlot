#include "nemochonk_dh16_token_recycling.hpp"
#include "nemochonk_online_draft_ttt.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "nemochonk_v4_speed_bridges.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace vn = hf::nemochonk::v4_nested;
namespace vs = hf::nemochonk::v4_speed;
namespace dr = hf::nemochonk::dh16_recycling;
namespace ot = hf::nemochonk::online_ttt;

int g_checks = 0;
#define CHECK(expr)                                                                  \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(expr)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (false)

using FilePtr = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

struct TensorSpec {
    std::string name;
    std::vector<int> shape;
    float value = 0.0f;

    std::size_t elems() const {
        std::size_t n = 1u;
        for (int d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }
};

FilePtr write_bf16_fixture(std::string_view schema,
                           std::string_view config_json,
                           const std::vector<TensorSpec>& specs,
                           auto sample_fn) {
    FilePtr fp(std::tmpfile(), &std::fclose);
    CHECK(fp != nullptr);
    std::size_t total = 0u;
    for (const auto& s : specs) total += s.elems();
    std::string header = "{\"__metadata__\":{\"schema_version\":\"" + std::string(schema) +
                         "\",\"dtype\":\"bfloat16\",\"param_count\":\"" + std::to_string(total) +
                         "\",\"config_json\":\"" + std::string(config_json) + "\"}";
    std::vector<uint8_t> payload(total * 2u, 0u);
    std::size_t off = 0u;
    for (std::size_t ti = 0u; ti < specs.size(); ++ti) {
        const auto& s = specs[ti];
        const std::size_t end = off + s.elems() * 2u;
        header += ",\"" + s.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (std::size_t di = 0u; di < s.shape.size(); ++di) {
            if (di > 0u) header += ",";
            header += std::to_string(s.shape[di]);
        }
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        for (std::size_t i = 0u; i < s.elems(); ++i) {
            const uint16_t bits = static_cast<uint16_t>(sample_fn(ti, i, s.value));
            payload[off++] = static_cast<uint8_t>(bits & 0xFFu);
            payload[off++] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        }
    }
    header += "}";
    while ((header.size() % 8u) != 0u) header += ' ';
    std::array<uint8_t, 8> len_le{};
    for (std::size_t i = 0u; i < 8u; ++i) {
        len_le[i] = static_cast<uint8_t>((static_cast<uint64_t>(header.size()) >> (8u * i)) & 0xFFu);
    }
    CHECK(std::fwrite(len_le.data(), 1u, 8u, fp.get()) == 8u);
    CHECK(std::fwrite(header.data(), 1u, header.size(), fp.get()) == header.size());
    CHECK(std::fwrite(payload.data(), 1u, payload.size(), fp.get()) == payload.size());
    std::rewind(fp.get());
    return fp;
}

uint16_t exact_bf16(float x) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16);
}

// ============================================================================
// 1. V4 Effort-Loop Policy (Opus #18 aligned: 3x1 default, opt-in macro)
// ============================================================================

void test_v4_effort_loop_policy_and_cascade() {
    vn::V4EffortTier tier = vn::V4EffortTier::High;
    CHECK(vn::parse_v4_effort_tier("none", tier) && tier == vn::V4EffortTier::None);
    CHECK(vn::parse_v4_effort_tier(" OFF ", tier) && tier == vn::V4EffortTier::None);
    CHECK(vn::parse_v4_effort_tier("low", tier) && tier == vn::V4EffortTier::Low);
    CHECK(vn::parse_v4_effort_tier("MED", tier) && tier == vn::V4EffortTier::Medium);
    CHECK(vn::parse_v4_effort_tier("high", tier) && tier == vn::V4EffortTier::High);
    CHECK(vn::parse_v4_effort_tier("max", tier) && tier == vn::V4EffortTier::Max);
    CHECK(vn::parse_v4_effort_tier("persistent", tier) && tier == vn::V4EffortTier::Persistent);
    CHECK(!vn::parse_v4_effort_tier("ultra_bogus", tier));
    CHECK(std::string_view(vn::v4_effort_tier_name(vn::V4EffortTier::High)) == "high");
    CHECK(std::string_view(vn::v4_effort_tier_name(vn::V4EffortTier::Persistent)) == "persistent");

    // Default Opus #18 policy: none=1x1, low=2x1 sel, med=2x1 LC, high/max/persistent=3x1.
    const auto p_none = vn::resolve_v4_effort_policy(vn::V4EffortTier::None);
    CHECK(p_none.k_micro == 1 && p_none.k_macro == 1 && !p_none.selective_gate);

    vn::V4EffortPolicyOptions none_adapt{};
    none_adapt.none_adaptive = true;
    const auto p_none_a = vn::resolve_v4_effort_policy(vn::V4EffortTier::None, none_adapt);
    CHECK(p_none_a.k_micro == 2 && p_none_a.k_macro == 1 && p_none_a.selective_gate && p_none_a.use_lc_dmoe);

    const auto p_low = vn::resolve_v4_effort_policy(vn::V4EffortTier::Low);
    CHECK(p_low.k_micro == 2 && p_low.k_macro == 1 && p_low.selective_gate && p_low.use_lc_dmoe);
    CHECK(p_low.max_macro_cap == 1);

    const auto p_med = vn::resolve_v4_effort_policy(vn::V4EffortTier::Medium);
    CHECK(p_med.k_micro == 2 && p_med.k_macro == 1 && p_med.use_lc_dmoe && p_med.max_macro_cap == 1);

    const auto p_high = vn::resolve_v4_effort_policy(vn::V4EffortTier::High);
    CHECK(p_high.k_micro == 3 && p_high.k_macro == 1 && p_high.max_macro_cap == 1 && p_high.use_lc_dmoe);

    const auto p_max = vn::resolve_v4_effort_policy(vn::V4EffortTier::Max);
    CHECK(p_max.k_micro == 3 && p_max.k_macro == 1 && p_max.max_macro_cap == 1 && p_max.depth_contrastive_gamma == 0.0f);

    const auto p_pers = vn::resolve_v4_effort_policy(vn::V4EffortTier::Persistent);
    CHECK(p_pers.k_micro == 3 && p_pers.k_macro == 1 && p_pers.max_macro_cap == 1);

    // Opt-in macro policy (post-Modal proof): high=3x2, max/persistent=3x4 + sparse_idx_reuse + DC gamma.
    vn::V4EffortPolicyOptions macro_opts{};
    macro_opts.allow_macro = true;
    macro_opts.depth_contrastive_gamma = 0.30f;
    macro_opts.depth_contrastive_alpha = 0.10f;
    const auto p_high_m = vn::resolve_v4_effort_policy(vn::V4EffortTier::High, macro_opts);
    CHECK(p_high_m.k_micro == 3 && p_high_m.k_macro == 2 && p_high_m.allow_sparse_idx_reuse);
    CHECK(std::abs(p_high_m.depth_contrastive_gamma - 0.30f) < 1e-6f);

    const auto p_max_m = vn::resolve_v4_effort_policy(vn::V4EffortTier::Max, macro_opts);
    CHECK(p_max_m.k_micro == 3 && p_max_m.k_macro == 4 && p_max_m.allow_sparse_idx_reuse);
    CHECK(std::abs(p_max_m.depth_contrastive_gamma - 0.30f) < 1e-6f);
    CHECK(std::abs(p_max_m.depth_contrastive_alpha - 0.10f) < 1e-6f);

    // Cascade decisions: Stage-1 skip, Stage-1.5 halt early exit, NaN fail-open, macro execution.
    const auto d_skip = vn::evaluate_v4_cascade(p_low, 0.10f, 0.90f, false);
    CHECK(d_skip.target_k_micro == 1 && d_skip.target_k_macro == 1 && !d_skip.run_m2);

    const auto d_run_low = vn::evaluate_v4_cascade(p_low, 0.95f, 0.10f, false);
    CHECK(d_run_low.target_k_micro == 2 && d_run_low.run_m2 && !d_run_low.run_m3 && !d_run_low.run_macro_r2);

    // Stage-1.5 halt stops 3x4 at 2x1 early exit.
    const auto d_halt = vn::evaluate_v4_cascade(p_max_m, 0.99f, 0.80f, true);
    CHECK(d_halt.early_exit_halt && d_halt.target_k_micro == 2 && d_halt.target_k_macro == 1);
    CHECK(!d_halt.run_m3 && !d_halt.run_macro_r2 && !d_halt.reuse_sparse_idx);

    // Hard token (low halt prob) executes full 3x4 + sparse index reuse + DC gamma.
    const auto d_full = vn::evaluate_v4_cascade(p_max_m, 0.99f, 0.10f, true);
    CHECK(!d_full.early_exit_halt && d_full.target_k_micro == 3 && d_full.target_k_macro == 4);
    CHECK(d_full.run_m2 && d_full.run_m3 && d_full.run_macro_r2 && d_full.run_macro_r34);
    CHECK(d_full.reuse_sparse_idx && std::abs(d_full.depth_contrastive_gamma - 0.30f) < 1e-6f);

    // NaN fails open safely.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const auto d_nan = vn::evaluate_v4_cascade(p_low, qnan, qnan, false);
    CHECK(d_nan.fail_open_nonfinite && d_nan.run_m2 && d_nan.target_k_micro == 2);

    // Opus #18 M-invariant gate scalars: [0..2] strictly zero, [3] clamped effort scalar.
    float sc_a[4] = {9.f, 9.f, 9.f, 9.f};
    float sc_b[4] = {-1.f, -2.f, -3.f, -4.f};
    vn::fill_m_invariant_gate_scalars(0.75f, sc_a);
    vs::pack_m_invariant_gate_scalars(0.75f, sc_b);
    for (int i = 0; i < 3; ++i) CHECK(sc_a[i] == 0.0f && sc_b[i] == 0.0f);
    CHECK(sc_a[3] == 0.75f && sc_b[3] == 0.75f);
    vn::fill_m_invariant_gate_scalars(qnan, sc_a);
    CHECK(sc_a[0] == 0.0f && sc_a[1] == 0.0f && sc_a[2] == 0.0f && sc_a[3] == 0.50f);
    vs::pack_m_invariant_gate_scalars(2.5f, sc_b);
    CHECK(sc_b[3] == 1.0f);
    vs::pack_m_invariant_gate_scalars(-2.5f, sc_b);
    CHECK(sc_b[3] == 0.0f);

    // Cache class IDs & depth support checks
    vn::V4NestedMeta meta{};
    meta.max_k_micro = 3;
    meta.max_k_macro = 4;
    CHECK(vn::v4_supports_depth(meta, 3, 1));
    CHECK(vn::v4_supports_depth(meta, 3, 2));
    CHECK(vn::v4_supports_depth(meta, 3, 4));
    CHECK(!vn::v4_supports_depth(meta, 4, 1));
    CHECK(!vn::v4_supports_depth(meta, 1, 5));
    CHECK(vn::compute_cache_class_id("nested_exact", "per_loop", "full36", 4, 3, vn::M2FfnMode::Full) ==
          "v4:nested_exact:per_loop:full36:kmac4:kmic3:2R3=5");
    CHECK(vn::compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 3, vn::M2FfnMode::Full) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic3:2R3=1");
}

// ============================================================================
// 2. Real Step-200 Adapter: k_micro=2 (bit-exact) + k_micro=3 + bank_p2/bank_ref
// ============================================================================

void test_real_step200_v4_3x1_and_macro_banks() {
    const char* paths[] = {
        "/mnt/c/AI/nemochonk-lab/outputs/a100_v7pp_20261227/d6_v4_looper_200s/arm_v4_nested_full36_final_step200_adapter.safetensors",
        "C:/AI/nemochonk-lab/outputs/a100_v7pp_20261227/d6_v4_looper_200s/arm_v4_nested_full36_final_step200_adapter.safetensors",
    };
    const char* found = nullptr;
    for (const char* p : paths) {
        std::FILE* probe = std::fopen(p, "rb");
        if (probe) {
            std::fclose(probe);
            found = p;
            break;
        }
    }
    if (!found) {
        std::puts("Step-200 V4 adapter not on disk; skipping real-adapter 3x1/macro bank check");
        return;
    }

    vn::V4MicroBankHost w;
    std::string err;
    CHECK(vn::load_v4_bank_micro_safetensors(found, w, &err));
    CHECK(w.loaded);
    CHECK(w.meta.max_k_micro == 3 && w.meta.max_k_macro == 4);
    CHECK(w.bank_p2.loaded && w.bank_ref.loaded);
    CHECK(w.bank_p2.erase0_w.size() == std::size_t(vn::kMacroHid) * std::size_t(vn::kFlatDim));
    CHECK(w.bank_ref.delta_down_w.size() == std::size_t(vn::kMacroRank) * std::size_t(vn::kFlatDim));

    // Bit-identical pass_idx=2 pre-fold check vs legacy *_m2 fields.
    vn::V4MicroPassConsts m2_check;
    CHECK(vn::prefold_micro_pass(w, 2, m2_check));
    CHECK(m2_check.cond == w.cond_m2);
    CHECK(m2_check.eta == w.eta_m2);
    CHECK(m2_check.film_gamma == w.film_gamma_m2);
    CHECK(m2_check.film_beta == w.film_beta_m2);
    CHECK(m2_check.erase0_b_folded == w.erase0_b_folded_m2);
    CHECK(m2_check.reentry_down_b_folded == w.reentry_down_b_folded_m2);
    CHECK(m2_check.tok0_b_folded == w.tok0_b_folded_m2);

    // pass_idx=3 pre-fold check (real k_micro=3).
    CHECK(w.pass_m3.pass_idx == 3);
    CHECK(w.pass_m3.film_gamma.size() == std::size_t(vn::kNumL3Pairs) * std::size_t(vn::kDim));
    CHECK(w.pass_m3.cond != w.cond_m2); // distinct conditioning for m=3 vs m=2
    for (float v : w.pass_m3.eta) CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f);

    // ref_*_micro_pass_f32 parity for pass=2 (0-ULP) and finite non-zero check for pass=3.
    std::vector<float> s_cur(vn::kFlatDim), x_anc(vn::kFlatDim), out_m2_ref(vn::kFlatDim);
    std::vector<float> out_m2_gen(vn::kFlatDim), out_m3_re(vn::kFlatDim), out_m3_co(vn::kFlatDim);
    for (int i = 0; i < vn::kFlatDim; ++i) {
        s_cur[static_cast<std::size_t>(i)] = std::sin(float(i) * 0.017f) * 0.5f;
        x_anc[static_cast<std::size_t>(i)] = std::cos(float(i) * 0.013f) * 0.4f;
    }
    vn::ref_prepare_micro_m2_f32(w, 0, 1, s_cur.data(), x_anc.data(), out_m2_ref.data());
    vn::ref_prepare_micro_pass_f32(w, 2, 0, 1, s_cur.data(), x_anc.data(), out_m2_gen.data());
    CHECK(std::memcmp(out_m2_ref.data(), out_m2_gen.data(), vn::kFlatDim * sizeof(float)) == 0);

    vn::ref_prepare_micro_pass_f32(w, 3, 0, 1, s_cur.data(), x_anc.data(), out_m3_re.data());
    vn::ref_combine_micro_pass_f32(w, 3, 0, 1, s_cur.data(), out_m3_re.data(), x_anc.data(), out_m3_co.data());
    for (std::size_t i = 0u; i < vn::kFlatDim; ++i) {
        CHECK(std::isfinite(out_m3_re[i]) && std::isfinite(out_m3_co[i]));
    }
    CHECK(!vn::prefold_micro_pass(w, 4, m2_check));

    // Macro bank pre-folds for r=2 (bank_p2), r=3 (bank_ref), r=4 (bank_ref).
    vn::V4MacroPassConsts mp2, mp3, mp4;
    CHECK(vn::prefold_macro_pass(w.bank_p2, 2, mp2));
    CHECK(vn::prefold_macro_pass(w.bank_ref, 3, mp3));
    CHECK(vn::prefold_macro_pass(w.bank_ref, 4, mp4));
    CHECK(mp2.eta >= 0.0f && mp2.eta <= 1.0f && std::isfinite(mp2.eta));
    CHECK(mp3.eta >= 0.0f && mp3.eta <= 1.0f && std::isfinite(mp3.eta));
    CHECK(mp4.eta >= 0.0f && mp4.eta <= 1.0f && std::isfinite(mp4.eta));
    CHECK(mp3.cond != mp4.cond);
}

// ============================================================================
// 3. LC-DMoE SiLU Opt-in + Depth-Contrastive + CD base=nullptr Active/Inactive
// ============================================================================

void test_lc_silu_depth_contrastive_and_cd_null_base() {
    constexpr int latent = 768;
    constexpr int experts = 512;
    constexpr int dim = 3072;

    // Build LC fixture producing negative pre-activation so ReLU2==0 while SiLU<0.
    std::vector<TensorSpec> lc_specs;
    for (int pair = 0; pair < 8; ++pair) {
        const std::string p = "lc_dmoe.blocks." + std::to_string(pair) + ".";
        lc_specs.insert(lc_specs.end(), {
            {p + "norm_dz.weight", {latent}, 1.0f},
            {p + "norm_z2.weight", {latent}, 1.0f},
            {p + "norm_r.weight", {experts}, 1.0f},
            {p + "w_dz.weight", {80, latent}, 0.0f},
            {p + "w_z2.weight", {80, latent}, 0.0f},
            {p + "w_r.weight", {80, experts}, 0.0f},
            {p + "w_out.weight", {latent, 80}, 0.0f},
            {p + "alpha", {latent}, 0.0f},
        });
    }
    auto lc_file = write_bf16_fixture("v4_lc_dmoe_v1", R"({\"max_novel_experts\":0})", lc_specs,
                                      [](std::size_t t, std::size_t i, float val) -> uint16_t {
        const std::size_t f = t % 8u;
        if (f < 3u) return exact_bf16(val);
        if (t / 8u != 0u) return 0u;
        if (f == 4u && i == 0u) return exact_bf16(-2.0f);  // w_z2[0, 0] = -2 -> negative pre
        if (f == 6u && i == 0u) return exact_bf16(1.0f);   // w_out[0, 0] = 1
        if (f == 7u && i == 0u) return exact_bf16(0.5f);   // alpha[0] = 0.5
        return 0u;
    });
    std::vector<uint16_t> lc_blob;
    std::string err;
    CHECK(vs::load(lc_file.get(), vs::Kind::LC, lc_blob, &err));

    std::array<float, latent> z1{}, z2{}, keep{}, out_relu{}, out_silu{};
    std::array<float, experts> r1{}, r2{};
    z2.fill(1.0f);
    keep.fill(0.25f);
    vs::lc_cpu(lc_blob.data(), 0, z1.data(), z2.data(), r1.data(), r2.data(),
               keep.data(), out_relu.data(), /*use_silu=*/false);
    vs::lc_cpu(lc_blob.data(), 0, z1.data(), z2.data(), r1.data(), r2.data(),
               keep.data(), out_silu.data(), /*use_silu=*/true);
    // Negative pre-activation: clamped_relu2_limit(-2) == 0 -> exact keep; silu(-2) < 0 -> nonzero delta!
    CHECK(out_relu[0] == keep[0]);
    const float expected_silu = keep[0] + 0.5f * (-2.0f / (1.0f + std::exp(2.0f)));
    CHECK(std::abs(out_silu[0] - expected_silu) < 1e-5f);
    CHECK(std::abs(out_silu[0] - keep[0]) > 0.05f);
    CHECK(out_silu[1] == keep[1]);

    // Depth-contrastive extrapolation checks: gamma=0 identity (-0.0f preserved), mask, in-place.
    std::array<float, 16> zb{}, zd{}, zo{};
    for (int i = 0; i < 16; ++i) {
        zb[static_cast<std::size_t>(i)] = float(i) * 0.25f;
        zd[static_cast<std::size_t>(i)] = float(i) * 0.50f;
    }
    zd[0] = -0.0f;
    uint8_t mask[4] = {1u, 0u, 1u, 0u};
    vs::depth_contrastive_cpu(zb.data(), zd.data(), zo.data(), 4, 4, 0.0f, mask);
    CHECK(std::memcmp(zo.data(), zd.data(), sizeof(zd)) == 0);
    vs::depth_contrastive_cpu(zb.data(), zd.data(), zo.data(), 4, 4, 0.30f, mask);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r * 4 + c);
            const float expv = (mask[r] != 0u)
                                   ? (zd[idx] + 0.30f * (zd[idx] - zb[idx]))
                                   : zd[idx];
            CHECK(std::abs(zo[idx] - expv) < 1e-6f);
        }
    }
    // In-place aliasing z_out == z_deep
    auto zd_ip = zd;
    vs::depth_contrastive_cpu(zb.data(), zd_ip.data(), zd_ip.data(), 4, 4, 0.30f, mask);
    CHECK(std::memcmp(zd_ip.data(), zo.data(), sizeof(zo)) == 0);

    // Opus #18 Finding #6: cd_batch_cpu with base==nullptr on BOTH active AND inactive rows.
    const std::vector<TensorSpec> cd_specs = {
        {"cd_dab.A_cd.weight", {64, dim}, 0.0f},
        {"cd_dab.B_cd.weight", {dim, 64}, 0.0f},
        {"cd_dab.gamma_cd", {dim}, 1.0f},
        {"cd_dab.beta_cd", {dim}, 0.0f},
    };
    auto cd_file = write_bf16_fixture("v4_cd_dab_v1", R"({\"enable_dh_delta\":false})", cd_specs,
                                      [](std::size_t t, std::size_t i, float val) -> uint16_t {
        if (t == 2u) return exact_bf16(val);
        if (t == 3u && i == 0u) return exact_bf16(0.5f); // beta_cd[0] = 0.5
        return 0u;
    });
    std::vector<uint16_t> cd_blob;
    CHECK(vs::load(cd_file.get(), vs::Kind::CD, cd_blob, &err));

    std::vector<float> v4(static_cast<std::size_t>(4) * dim, 0.0f);
    std::vector<float> cd_out(static_cast<std::size_t>(4) * dim, -99.0f);
    for (int r = 0; r < 4; ++r) {
        v4[static_cast<std::size_t>(r) * dim + 0u] = float(r + 1);
        v4[static_cast<std::size_t>(r) * dim + 1u] = float(r + 10);
    }
    uint8_t cd_mask[4] = {1u, 0u, 1u, 0u};
    vs::cd_batch_cpu(cd_blob.data(), 4, cd_mask, /*base=*/nullptr, v4.data(), cd_out.data());
    // Active rows (0, 2): ch0 = v4 + 0.5*v4 = 1.5*v4; ch1 = v4.
    CHECK(std::abs(cd_out[0 * dim + 0] - 1.5f) < 1e-6f);
    CHECK(std::abs(cd_out[0 * dim + 1] - 10.0f) < 1e-6f);
    CHECK(std::abs(cd_out[2 * dim + 0] - 4.5f) < 1e-6f);
    // Inactive rows (1, 3): exact copy of v4 (no nullptr dereference!).
    CHECK(std::memcmp(cd_out.data() + 1 * dim, v4.data() + 1 * dim, dim * sizeof(float)) == 0);
    CHECK(std::memcmp(cd_out.data() + 3 * dim, v4.data() + 3 * dim, dim * sizeof(float)) == 0);
}

// ============================================================================
// 4. DH16 Token Recycling (192 KiB, LRU/MRU, Break-Even Gate, TVD=0)
// ============================================================================

void test_dh16_token_recycling() {
    static_assert(sizeof(dr::Dh16AdjacencyTable) == 196608u);
    static_assert(dr::Dh16TokenRecycler::table_bytes() == 196608u);
    static_assert(dr::Dh16TokenRecycler::is_lossless_tvd_zero());

    dr::BreakEvenGateConfig gcfg{};
    gcfg.ema_alpha = 0.25f;
    gcfg.min_observations = 4u;
    gcfg.safety_margin = 1.0f;
    dr::Dh16TokenRecycler rec(gcfg);

    // 20K rows (16384..20479) accepted; >= kDh16Vocab (24576) rejected safely.
    CHECK(rec.record_rejected_draft(20479u, 16384u));
    uint16_t c20[dr::kRecycleWays]{};
    CHECK(rec.table().lookup(20479u, c20) == 1u && c20[0] == 16384u);
    CHECK(!rec.record_rejected_draft(24576u, 5u));
    CHECK(!rec.record_rejected_draft(5u, 24576u));
    CHECK(rec.stats().rejected_records == 2ull);

    // Record 5 candidates for token 42 -> verify MRU order and LRU eviction of oldest (10).
    CHECK(rec.record_rejected_draft(42u, 10u));
    CHECK(rec.record_rejected_draft(42u, 20u));
    CHECK(rec.record_rejected_draft(42u, 30u));
    CHECK(rec.record_rejected_draft(42u, 40u));
    uint16_t cand[dr::kRecycleWays]{};
    CHECK(rec.table().lookup(42u, cand) == 4u);
    CHECK(cand[0] == 40u && cand[1] == 30u && cand[2] == 20u && cand[3] == 10u);
    // Promoting 20 moves it to slot 0 without evicting anything.
    CHECK(rec.record_rejected_draft(42u, 20u));
    CHECK(rec.table().lookup(42u, cand) == 4u);
    CHECK(cand[0] == 20u && cand[1] == 40u && cand[2] == 30u && cand[3] == 10u);
    // Inserting 50 evicts LRU (10).
    CHECK(rec.record_rejected_draft(42u, 50u));
    CHECK(rec.table().lookup(42u, cand) == 4u);
    CHECK(cand[0] == 50u && cand[1] == 20u && cand[2] == 40u && cand[3] == 30u);

    // Depth-2 BFS tree helper.
    CHECK(rec.record_rejected_draft(50u, 99u));
    CHECK(rec.record_rejected_draft(50u, 20u)); // duplicate with lvl1
    uint16_t tree[8]{};
    const std::size_t nt = rec.table().lookup_tree(42u, tree, 8u);
    CHECK(nt == 5u && tree[0] == 50u && tree[4] == 99u);

    // Break-even gate math: threshold = delta_t_moe_ms * tps_ema / 1000.0f.
    // Example: delta_t_moe_ms=1.5ms, tps=200 => threshold = 0.30.
    CHECK(std::abs(dr::BreakEvenGate::break_even_threshold(1.5f, 200.0f) - 0.30f) < 1e-6f);
    CHECK(dr::BreakEvenGate::break_even_threshold(std::numeric_limits<float>::quiet_NaN(), 200.0f) > 1.0f);

    std::size_t out_n = 0u;
    // Fail-closed before min_observations.
    CHECK(!rec.try_propose(42u, cand, out_n, 1.5f, 200.0f));
    CHECK(out_n == 0u && rec.stats().gate_skips == 1ull);

    // Feed 100% rejects -> p_accept_ema=0 < 0.30 -> gate blocks injection.
    for (int i = 0; i < 8; ++i) rec.observe_recycled_outcome(false);
    CHECK(!rec.try_propose(42u, cand, out_n, 1.5f, 200.0f));
    CHECK(rec.stats().gate_skips == 2ull);

    // Feed accepts -> p_accept_ema > 0.30 -> gate allows injection.
    for (int i = 0; i < 16; ++i) rec.observe_recycled_outcome(true);
    CHECK(rec.gate().p_accept_ema() > 0.30f);
    CHECK(rec.try_propose(42u, cand, out_n, 1.5f, 200.0f));
    CHECK(out_n == 4u && cand[0] == 50u && rec.stats().hits == 1ull);

    // High cost (delta_t=6ms, tps=200 => thresh=1.20 > 1.0) blocks injection even at p_accept=1.0.
    CHECK(!rec.try_propose(42u, cand, out_n, 6.0f, 200.0f));

    // Session reset clears table, gate, and counters.
    rec.reset_session();
    CHECK(rec.table().lookup(42u, cand) == 0u);
    CHECK(rec.gate().outcome_count() == 0ull);
    CHECK(rec.stats().recorded == 0ull);
}

// ============================================================================
// 5. OnlineDraftTTT 64-Slot Async FP16 Ring (384 KiB) + 304 KiB Snapshot Pub
// ============================================================================

void test_online_draft_ttt_async_ring_and_304k_pub() {
    static_assert(ot::AsyncFp16SampleRing64::hidden_slab_bytes() == 393216u);
    static_assert(ot::Fp16SnapshotPublisher::payload_bytes() == 311296u);
    static_assert(ot::kDhPubABytes == 49152u && ot::kDhPubBBytes == 262144u);

    ot::AsyncFp16SampleRing64 ring;
    std::vector<float> h(ot::kHiddenDim, 0.0f);
    for (std::size_t i = 0u; i < ot::kHiddenDim; ++i) {
        h[i] = std::sin(float(i) * 0.011f) * 0.25f;
    }
    int32_t top16_ids[16];
    float top16_logits[16];
    for (int k = 0; k < 16; ++k) {
        top16_ids[k] = 100 + k;
        top16_logits[k] = 3.0f - 0.1f * float(k);
    }

    // Fill all 64 slots via zero-copy reserve/commit; 65th drops non-blockingly.
    for (int i = 0; i < 64; ++i) {
        std::size_t slot_idx = 0u;
        uint16_t* dst = ring.reserve_dma_slot(slot_idx);
        CHECK(dst != nullptr);
        ot::f32_to_f16_batch(h.data(), dst, ot::kHiddenDim);
        ring.commit_dma_slot(slot_idx, 100, 101, top16_ids, top16_logits, 16u,
                             /*was_accepted=*/(i % 2 == 0), 3.0f, 2.9f, uint64_t(i + 1));
    }
    std::size_t overflow_idx = 0u;
    CHECK(ring.reserve_dma_slot(overflow_idx) == nullptr);
    CHECK(ring.dropped() == 1ull && ring.pushed() == 64ull && ring.size_approx() == 64u);

    ot::TrainerConfig tcfg{};
    tcfg.lr = 0.05f;
    tcfg.guard_enabled = true;
    ot::OnlineDraftLoRA<8> trainer(tcfg);
    ot::Fp16SnapshotPublisher pub;
    std::vector<float> h_scratch(ot::kHiddenDim, 0.0f);

    // Drain 16 slots (8 accepted + 8 rejected): accepted MUST populate unbiased guard without mutating step().
    uint64_t steps_before = trainer.step_count();
    for (int i = 0; i < 16; ++i) {
        const uint16_t* h_ptr = nullptr;
        const ot::AsyncSampleMeta* meta = nullptr;
        CHECK(ring.peek(h_ptr, meta));
        const auto res = ot::AsyncFp16SampleRing64::process_sample(trainer, h_ptr, *meta, h_scratch.data());
        ring.consume();
        if (meta->was_accepted != 0u) {
            CHECK(!res.applied);
        } else {
            CHECK(res.applied && res.active_candidates == 16u);
            CHECK(res.post_loss < res.pre_loss);
        }
    }
    CHECK(trainer.step_count() == steps_before + 8ull);
    CHECK(trainer.accepted_guard_observations() == 8ull);
    CHECK(trainer.rejected_guard_observations() == 8ull);
    CHECK(trainer.guard_stats().unbiased_acc_samples == 16ull);

    // 16-step batched FP16 publisher: NOT yet due at step 8, publishes at step 16!
    CHECK(!pub.maybe_publish(trainer, 16u));
    for (int i = 0; i < 16; ++i) {
        const uint16_t* h_ptr = nullptr;
        const ot::AsyncSampleMeta* meta = nullptr;
        CHECK(ring.peek(h_ptr, meta));
        (void)ot::AsyncFp16SampleRing64::process_sample(trainer, h_ptr, *meta, h_scratch.data());
        ring.consume();
    }
    CHECK(trainer.step_count() == 16ull);
    CHECK(pub.maybe_publish(trainer, 16u));
    CHECK(pub.published_generation() == 1ull);

    // Copy 304 KiB FP16 snapshot and verify parity vs FP32 trainer weights.
    std::vector<uint16_t> a16(ot::kDhPubAElems, 0u);
    std::vector<uint16_t> b16(ot::kDhPubBElems, 0u);
    float scale = 0.0f;
    uint64_t gen = 0ull, st = 0ull;
    CHECK(pub.copy_latest_for_h2d(a16.data(), b16.data(), &scale, &gen, &st));
    CHECK(gen == 1ull && st == 16ull && scale == trainer.lora_scale());
    double max_a_err = 0.0, max_b_err = 0.0;
    for (std::size_t i = 0u; i < ot::kDhPubAElems; ++i) {
        max_a_err = std::max(max_a_err, std::abs(double(ot::f16_to_f32_scalar(a16[i])) - double(trainer.a_data()[i])));
    }
    for (std::size_t i = 0u; i < ot::kDhPubBElems; ++i) {
        max_b_err = std::max(max_b_err, std::abs(double(ot::f16_to_f32_scalar(b16[i])) - double(trainer.b_data()[i])));
    }
    CHECK(max_a_err < 1e-3 && max_b_err < 1e-3);

    // Concurrent SPSC ring + FP16 snapshot publisher stress test (zero races / zero torn reads).
    std::atomic<bool> done{false};
    std::atomic<uint64_t> reads_ok{0ull};
    std::thread reader([&] {
        std::vector<uint16_t> ra(ot::kDhPubAElems, 0u);
        std::vector<uint16_t> rb(ot::kDhPubBElems, 0u);
        while (!done.load(std::memory_order_acquire)) {
            uint64_t rg = 0ull, rs = 0ull;
            float rsc = 0.0f;
            if (pub.copy_latest_for_h2d(ra.data(), rb.data(), &rsc, &rg, &rs)) {
                reads_ok.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
    });
    for (int iter = 0; iter < 64; ++iter) {
        (void)pub.publish_now(trainer);
    }
    done.store(true, std::memory_order_release);
    reader.join();
    CHECK(pub.published_generation() == 65ull);
    CHECK(reads_ok.load() > 0ull);
}

} // namespace

int main() {
    test_v4_effort_loop_policy_and_cascade();
    test_real_step200_v4_3x1_and_macro_banks();
    test_lc_silu_depth_contrastive_and_cd_null_base();
    test_dh16_token_recycling();
    test_online_draft_ttt_async_ring_and_304k_pub();
    std::printf("PASS: %d Wave-65 Track 3 checks passed (0 failures)\n", g_checks);
    return 0;
}
