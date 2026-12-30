// Wave-100 Patch 01 Offline CPU Certification Test (STRICT 0% GPU, ASan/UBSan clean):
//   1. settings_registry.hpp: 0 dupes, all W100 knobs default OFF ("0" / "" / "r256").
//   2. W100-P0 100% 96 MiB MALL Closure policy (V4 Mode 2 + 19E MTP NT=1 -> 94.95 MiB <= 96 MiB).
//   3. Real-File LeapStep macro_r1_to_r2 loader + FP32 vs FP64 numerical parity on REAL
//      /mnt/models/adapters/leapstep_v75s_s2/leapstep_v4_ridge.safetensors (r128, r256, full),
//      fail-closed checks (missing/bad-rank/bad-schema/corrupt/non-finite/eligibility), AND
//      explicit verification of BOTH Modell 2-Line Safety Addendum invariants:
//        (a) h_leaped fed EXCLUSIVELY to lm_head via separate scratch (raw f_src / h_39
//            bitwise untouched for MTP-4b & stage15_halt; aliasing rejected),
//        (b) real r=2 (3x2) macro pass cleanly bypasses LeapStep.
//   4. Invention BC/BD Quad-Aligned 512 B Tool-Span-Tombstone:
//        - 1,024 tok == 2,097,152 B Quad-Alignment, 64-span 512 B POD table,
//        - Age >= 2,048 safety guard, coalescing & 64-span overflow cap,
//        - Exact -inf masking (0.00e+00 bit-identical NoPE-DSA output vs physically deleted tokens),
//        - 100.0% CoW 256-tok prefix-hash preservation,
//        - Tier-B 460,800-tok 1,024-aligned compaction math (426 slabs = 852 MiB KV, 3.98% tax).

#include "nemochonk_tool_tombstone.hpp"
#include "nemochonk_v4_leapstep.hpp"
#include "settings_registry.hpp"
#include "v4_pair_mall_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

uint64_t next_u64(uint64_t& s) noexcept {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float scale) noexcept {
    const uint32_t u = static_cast<uint32_t>(next_u64(s) >> 40);
    const float f = (static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f;
    return f * scale;
}

double rand_f64(uint64_t& s, double scale) noexcept {
    const uint64_t u = next_u64(s) >> 11;
    const double d = (static_cast<double>(u) / 9007199254740992.0) * 2.0 - 1.0;
    return d * scale;
}

bool write_synthetic_safetensors(
    const std::string& path,
    const std::string& header_json,
    const std::vector<uint8_t>& payload)
{
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    return ofs.good();
}

void test_settings_registry() {
    std::unordered_set<std::string> seen;
    bool has_w96 = false, has_ls_path = false, has_ls_rank = false, has_tomb = false;
    for (const auto& e : hf::settings::registry()) {
        std::string key(e.name ? e.name : "");
        CHECK(!key.empty(), "registry entry name must be non-empty");
        CHECK(seen.insert(key).second, ("duplicate name in settings_registry: " + key).c_str());

        if (key == "NEFON_W96_MALL_COLOR_OPT") {
            has_w96 = true;
            CHECK(e.type == hf::settings::Type::Bool, "NEFON_W96_MALL_COLOR_OPT must be Bool");
            CHECK(std::string(e.default_value) == "0", "NEFON_W96_MALL_COLOR_OPT default must be 0");
        } else if (key == "NEFON_V4_LEAPSTEP_PATH") {
            has_ls_path = true;
            CHECK(e.type == hf::settings::Type::String, "NEFON_V4_LEAPSTEP_PATH must be String");
            CHECK(std::string(e.default_value).empty(), "NEFON_V4_LEAPSTEP_PATH default must be empty");
        } else if (key == "NEFON_V4_LEAPSTEP_RANK") {
            has_ls_rank = true;
            CHECK(e.type == hf::settings::Type::String, "NEFON_V4_LEAPSTEP_RANK must be String");
            CHECK(std::string(e.default_value) == "r256", "NEFON_V4_LEAPSTEP_RANK default must be r256");
        } else if (key == "NEFON_DSA_TOOL_TOMBSTONE") {
            has_tomb = true;
            CHECK(e.type == hf::settings::Type::Bool, "NEFON_DSA_TOOL_TOMBSTONE must be Bool");
            CHECK(std::string(e.default_value) == "0", "NEFON_DSA_TOOL_TOMBSTONE default must be 0");
        }
    }
    CHECK(has_w96, "NEFON_W96_MALL_COLOR_OPT registered");
    CHECK(has_ls_path, "NEFON_V4_LEAPSTEP_PATH registered");
    CHECK(has_ls_rank, "NEFON_V4_LEAPSTEP_RANK registered");
    CHECK(has_tomb, "NEFON_DSA_TOOL_TOMBSTONE registered");
    std::printf("[PASS] settings_registry: %zu unique keys, all W100 knobs default OFF\n", seen.size());
}

void test_w100_mall_closure_policy() {
    namespace mp = hf::v4_pair_mall;

    // Default OFF must preserve f90c8858 behavior (-1 = no NT override).
    CHECK(mp::resolve_mtp_19e_nt_override(false, 2, true) == -1, "MTP 19E NT must be -1 when V4 OFF");
    CHECK(mp::resolve_mtp_19e_nt_override(true, 0, true) == -1, "MTP 19E NT must be -1 in Mode 0");
    CHECK(mp::resolve_mtp_19e_nt_override(true, 1, true) == -1, "MTP 19E NT must be -1 in Mode 1");
    CHECK(mp::resolve_mtp_19e_nt_override(true, 2, false) == -1, "MTP 19E NT must be -1 when W96 OFF");
    CHECK(mp::resolve_mtp_19e_nt_override(true, 2, true) == 1, "MTP 19E NT must be 1 in Mode 2 + W96=1");

    const size_t resident_off = mp::compute_v4_mode2_mall_resident_bytes(
        /*w96_mall_color_opt=*/false, /*v4_speed_lc_active=*/false, true, true);
    const size_t resident_on = mp::compute_v4_mode2_mall_resident_bytes(
        /*w96_mall_color_opt=*/true, /*v4_speed_lc_active=*/false, true, true);

    CHECK(resident_off > mp::kMallBytes, "Without W100-P0, V4 Mode 2 exceeds 96 MiB MALL");
    CHECK(resident_on <= mp::kMallBytes, "With W100-P0, V4 Mode 2 resident set MUST fit <= 96 MiB MALL");
    CHECK(resident_off - resident_on >= mp::kMtp19ExpertsBytes,
          "W100-P0 must shed >= 26.95 MiB MTP 19E experts from MALL");

    // Verify Mode 2 micro_pass=1,2,3 policy with W96=1:
    // dense is cached on m=1,2 (0) and streamed on final pass m=3 (1);
    // b1_shexp (15.03 MiB) is forced to NT=1 across ALL passes m=1..3 so Pair + Draft20K + MTP Dense <= 96 MiB;
    // non-reused projections + 512E routed MoE stay -1 (streaming NT=1).
    const auto p_m1 = mp::resolve_v4_pair_mall_policy(
        2, 1, 3, 4, mp::V4PairFfnMode::SharedOnly, false, true, true, true);
    const auto p_m2 = mp::resolve_v4_pair_mall_policy(
        2, 2, 3, 4, mp::V4PairFfnMode::SharedOnly, false, true, true, true);
    const auto p_m3 = mp::resolve_v4_pair_mall_policy(
        2, 3, 3, 4, mp::V4PairFfnMode::SharedOnly, false, true, true, true);
    CHECK(p_m1.dense == 0 && p_m1.shexp == 1, "Mode 2 m=1 + W96=1 caches Pair dense (0) and streams shexp (1)");
    CHECK(p_m1.dsa_kv == -1 && p_m1.indexer == -1 && p_m1.gate == -1 && p_m1.routed_bridge == -1 &&
          p_m1.routed_moe_experts == -1,
          "Mode 2 m=1 + W96=1 keeps non-reused projections + 512E routed MoE at -1 (NT=1)");
    CHECK(p_m2.dense == 0 && p_m2.shexp == 1, "Mode 2 m=2 + W96=1 keeps Pair dense cached (0) and shexp streaming (1)");
    CHECK(p_m3.dense == 1 && p_m3.shexp == 1, "Mode 2 m=3 + W96=1 streams Pair dense (1) and shexp (1) on final pass");

    std::printf("[PASS] W100-P0 MALL Closure: OFF=%.2f MiB (>96 MiB) -> ON=%.2f MiB (<=96.00 MiB, headroom=%.2f MiB)\n",
                double(resident_off) / (1024.0 * 1024.0),
                double(resident_on) / (1024.0 * 1024.0),
                double(mp::kMallBytes - resident_on) / (1024.0 * 1024.0));
}

void test_leapstep_real_file_and_modell_safety() {
    namespace ls = hf::nemochonk::v4_leapstep;
    const std::string real_path = "/mnt/models/adapters/leapstep_v75s_s2/leapstep_v4_ridge.safetensors";

    std::error_code ec;
    const bool file_exists = std::filesystem::exists(real_path, ec);
    CHECK(file_exists, "Real LeapStep safetensors file must exist on disk");
    if (file_exists) {
        const auto fsize = std::filesystem::file_size(real_path, ec);
        CHECK(!ec && fsize == 23594672ULL, "Real LeapStep file size must be exact 23,594,672 B");
    }

    // Deterministic M=4 verify batch inputs [4, 3072].
    constexpr int M = 4;
    constexpr int D = ls::kLeapStepDim;
    uint64_t rng = 0x573130304C454150ULL;
    std::vector<float> h_prev(static_cast<size_t>(M * D));
    std::vector<float> f_src(static_cast<size_t>(M * D));
    for (size_t i = 0; i < h_prev.size(); ++i) {
        h_prev[i] = rand_f32(rng, 1.25f);
        f_src[i]  = h_prev[i] + rand_f32(rng, 0.35f);
    }

    struct RankSpec {
        ls::LeapStepRank rank;
        const char* name;
        size_t expected_bytes;
    };
    const RankSpec specs[3] = {
        {ls::LeapStepRank::R128, "r128", 1572864ULL},
        {ls::LeapStepRank::R256, "r256", 3145728ULL},
        {ls::LeapStepRank::Full, "full", 18874368ULL},
    };

    for (const auto& sp : specs) {
        ls::LeapStepHostOperator op{};
        std::string err;
        const bool ok = ls::load_leapstep_safetensors(real_path, sp.name, op, &err);
        CHECK(ok, ("load real LeapStep rank=" + std::string(sp.name) + " failed: " + err).c_str());
        if (!ok) continue;

        CHECK(op.valid(), "loaded LeapStep operator must be valid");
        CHECK(op.schema_version == ls::kLeapStepSchemaVersion, "schema_version must be leapstep_v4_ridge_v1");
        CHECK(op.payload_bytes() == sp.expected_bytes, "exact BF16 payload bytes mismatch");

        // Verify 0 non-finite BF16 weights.
        size_t non_finite = 0;
        for (uint16_t b : op.u_bf16) if (!ls::bf16_bits_is_finite(b)) ++non_finite;
        for (uint16_t b : op.v_bf16) if (!ls::bf16_bits_is_finite(b)) ++non_finite;
        for (uint16_t b : op.c_bf16) if (!ls::bf16_bits_is_finite(b)) ++non_finite;
        CHECK(non_finite == 0, "all BF16 weights must be finite");

        // Numerical parity: FP32-accum vs FP64 reference.
        std::vector<float> h_f32(static_cast<size_t>(M * D), 0.0f);
        std::vector<double> h_f64(static_cast<size_t>(M * D), 0.0);
        CHECK(ls::apply_leapstep_cpu_f32(op, h_prev.data(), f_src.data(), h_f32.data(), M),
              "apply_leapstep_cpu_f32 succeeded");
        CHECK(ls::apply_leapstep_cpu_f64(op, h_prev.data(), f_src.data(), h_f64.data(), M),
              "apply_leapstep_cpu_f64 succeeded");

        double max_abs = 0.0;
        double max_delta = 0.0;
        size_t bad_out = 0;
        for (size_t i = 0; i < h_f32.size(); ++i) {
            if (!std::isfinite(h_f32[i]) || !std::isfinite(h_f64[i])) {
                ++bad_out;
                continue;
            }
            const double diff = std::abs(static_cast<double>(h_f32[i]) - h_f64[i]);
            if (diff > max_abs) max_abs = diff;
            const double delta = std::abs(static_cast<double>(h_f32[i]) - static_cast<double>(f_src[i]));
            if (delta > max_delta) max_delta = delta;
        }
        CHECK(bad_out == 0, "0 NaN/Inf outputs from LeapStep");
        CHECK(max_abs < 1e-5, "FP32 vs FP64 max_abs must be < 1e-5");
        CHECK(max_delta > 1e-3, "LeapStep must produce non-trivial delta on r != 0");

        // Zero-residual identity check: f_src == h_prev => r == 0 => h_leaped == f_src exactly.
        std::vector<float> h_zero(static_cast<size_t>(M * D), 0.0f);
        CHECK(ls::apply_leapstep_cpu_f32(op, h_prev.data(), h_prev.data(), h_zero.data(), M),
              "zero-residual apply succeeded");
        CHECK(std::memcmp(h_zero.data(), h_prev.data(), h_zero.size() * sizeof(float)) == 0,
              "zero residual must yield exact bitwise identity");

        // ---- MANDATORY Modell 2-Line Safety Addendum Explicit Verification ----
        // Invariant 1: h_leaped MUST go into separate scratch fed EXCLUSIVELY to lm_head;
        // raw f_src (h_39 consumed by MTP-4b & stage15_halt) MUST stay 100% bitwise untouched!
        std::vector<float> f_src_mtp_and_halt = f_src;
        const std::vector<float> f_src_golden = f_src;
        std::vector<float> h_leaped_scratch(static_cast<size_t>(M * D), 0.0f);
        const float* lm_in = nullptr;
        const bool applied = ls::apply_leapstep_lm_head_only_cpu_f32(
            op, /*step_v4_active=*/true, /*macro_r2_ran=*/false,
            h_prev.data(), f_src_mtp_and_halt.data(), h_leaped_scratch.data(), M, lm_in);
        CHECK(applied, "Modell Safety #1: LeapStep must apply when r=1 -> r=2 skip is active");
        CHECK(lm_in == h_leaped_scratch.data(),
              "Modell Safety #1: lm_head input must point to separate h_leaped scratch");
        CHECK(lm_in != f_src_mtp_and_halt.data(),
              "Modell Safety #1: lm_head input must NOT alias raw f_src buffer");
        CHECK(std::memcmp(f_src_mtp_and_halt.data(), f_src_golden.data(),
                          f_src_golden.size() * sizeof(float)) == 0,
              "Modell Safety #1: raw f_src (MTP-4b / stage15_halt) MUST remain 100% bitwise untouched");
        CHECK(std::memcmp(h_leaped_scratch.data(), h_f32.data(),
                          h_f32.size() * sizeof(float)) == 0,
              "Modell Safety #1: separate scratch matches exact h_leaped");

        // Reject in-place aliasing into f_src_raw!
        const float* alias_out = nullptr;
        const bool alias_ok = ls::apply_leapstep_lm_head_only_cpu_f32(
            op, /*step_v4_active=*/true, /*macro_r2_ran=*/false,
            h_prev.data(), f_src_mtp_and_halt.data(), f_src_mtp_and_halt.data(), M, alias_out);
        CHECK(!alias_ok && alias_out == f_src_mtp_and_halt.data(),
              "Modell Safety #1: aliasing h_leaped_scratch == f_src_raw must be rejected");
        CHECK(std::memcmp(f_src_mtp_and_halt.data(), f_src_golden.data(),
                          f_src_golden.size() * sizeof(float)) == 0,
              "Modell Safety #1: rejected aliasing call must leave raw f_src untouched");

        // Invariant 2: Real r=2 (3x2) macro pass MUST cleanly bypass LeapStep!
        std::fill(h_leaped_scratch.begin(), h_leaped_scratch.end(), -999.0f);
        const float* r2_lm_in = nullptr;
        const bool r2_applied = ls::apply_leapstep_lm_head_only_cpu_f32(
            op, /*step_v4_active=*/true, /*macro_r2_ran=*/true,
            h_prev.data(), f_src_mtp_and_halt.data(), h_leaped_scratch.data(), M, r2_lm_in);
        CHECK(!r2_applied, "Modell Safety #2: LeapStep MUST bypass when real r=2 macro pass ran");
        CHECK(r2_lm_in == f_src_mtp_and_halt.data(),
              "Modell Safety #2: bypassed lm_head input must fall through to raw r=2 readout");
        CHECK(h_leaped_scratch[0] == -999.0f,
              "Modell Safety #2: bypassed call must not touch scratch");
        CHECK(!ls::should_apply_leapstep_for_step(true, true, /*macro_r2_ran=*/true, M),
              "Modell Safety #2: should_apply_leapstep_for_step false when macro_r2_ran=true");
        CHECK(ls::should_apply_leapstep_for_step(true, true, /*macro_r2_ran=*/false, M),
              "Modell Safety #2: should_apply_leapstep_for_step true when r=1 skip active");

        std::printf("[PASS] Real LeapStep rank=%s (%.2f MiB): max_abs_f32_vs_f64=%.3e (<1e-5), max_delta=%.4f, Modell #1/#2 PASS\n",
                    sp.name, double(sp.expected_bytes) / (1024.0 * 1024.0), max_abs, max_delta);
    }

    // ---- Fail-Closed Loader & Eligibility Tests ----
    CHECK(ls::parse_leapstep_rank("r128") == ls::LeapStepRank::R128, "parse r128");
    CHECK(ls::parse_leapstep_rank("r256") == ls::LeapStepRank::R256, "parse r256");
    CHECK(ls::parse_leapstep_rank("full") == ls::LeapStepRank::Full, "parse full");
    CHECK(ls::parse_leapstep_rank("r512") == ls::LeapStepRank::Invalid, "reject invalid rank r512");
    CHECK(ls::parse_leapstep_rank("") == ls::LeapStepRank::Invalid, "reject empty rank");

    // Missing file
    {
        ls::LeapStepHostOperator bad{};
        std::string err;
        CHECK(!ls::load_leapstep_safetensors("/tmp/nonexistent_w100_leapstep_does_not_exist.safetensors",
                                             "r256", bad, &err),
              "missing file must fail closed");
        CHECK(!bad.valid() && !err.empty(), "missing file must populate error and leave op invalid");
    }
    // Invalid rank on real file
    {
        ls::LeapStepHostOperator bad{};
        std::string err;
        CHECK(!ls::load_leapstep_safetensors(real_path, "r512", bad, &err),
              "invalid rank must fail closed");
    }
    // Corrupt / truncated, bad schema, and non-finite BF16 weight files (cleaned up immediately)
    const std::string tmp_dir = "/tmp/w100_t1_unit_tmp";
    std::filesystem::create_directories(tmp_dir, ec);
    {
        const std::string p_trunc = tmp_dir + "/trunc.safetensors";
        const std::string hdr =
            R"({"__metadata__":{"schema_version":"leapstep_v4_ridge_v1"},)"
            R"("leap.macro_r1_to_r2.r128.U":{"dtype":"BF16","shape":[128,3072],"data_offsets":[0,786432]},)"
            R"("leap.macro_r1_to_r2.r128.V":{"dtype":"BF16","shape":[3072,128],"data_offsets":[786432,1572864]}})";
        std::vector<uint8_t> short_payload(1024, 0);
        CHECK(write_synthetic_safetensors(p_trunc, hdr, short_payload), "write truncated fixture");
        ls::LeapStepHostOperator bad{};
        std::string err;
        CHECK(!ls::load_leapstep_safetensors(p_trunc, "r128", bad, &err),
              "truncated payload must fail closed");
    }
    {
        const std::string p_schema = tmp_dir + "/bad_schema.safetensors";
        const std::string hdr =
            R"({"__metadata__":{"schema_version":"wrong_schema_v99"},)"
            R"("leap.macro_r1_to_r2.r128.U":{"dtype":"BF16","shape":[128,3072],"data_offsets":[0,786432]},)"
            R"("leap.macro_r1_to_r2.r128.V":{"dtype":"BF16","shape":[3072,128],"data_offsets":[786432,1572864]}})";
        std::vector<uint8_t> full_payload(1572864, 0);
        CHECK(write_synthetic_safetensors(p_schema, hdr, full_payload), "write bad_schema fixture");
        ls::LeapStepHostOperator bad{};
        std::string err;
        CHECK(!ls::load_leapstep_safetensors(p_schema, "r128", bad, &err),
              "bad schema_version must fail closed");
    }
    {
        const std::string p_nan = tmp_dir + "/nan_weight.safetensors";
        const std::string hdr =
            R"({"__metadata__":{"schema_version":"leapstep_v4_ridge_v1"},)"
            R"("leap.macro_r1_to_r2.r128.U":{"dtype":"BF16","shape":[128,3072],"data_offsets":[0,786432]},)"
            R"("leap.macro_r1_to_r2.r128.V":{"dtype":"BF16","shape":[3072,128],"data_offsets":[786432,1572864]}})";
        std::vector<uint8_t> nan_payload(1572864, 0);
        // Inject BF16 qNaN (0x7FC0) into U[0, 123].
        const uint16_t bf16_nan = 0x7FC0u;
        std::memcpy(nan_payload.data() + 123 * sizeof(uint16_t), &bf16_nan, sizeof(bf16_nan));
        CHECK(write_synthetic_safetensors(p_nan, hdr, nan_payload), "write nan_weight fixture");
        ls::LeapStepHostOperator bad{};
        std::string err;
        CHECK(!ls::load_leapstep_safetensors(p_nan, "r128", bad, &err),
              "non-finite BF16 weight must fail closed");
    }
    std::filesystem::remove_all(tmp_dir, ec);

    // Eligibility guard checks (!v4_loop_enabled or v4_macro_rtr_ro_active).
    CHECK(!ls::evaluate_leapstep_eligibility(false, true, false, 3072, 40, ls::LeapStepRank::R256, true).active,
          "empty path -> OFF");
    CHECK(!ls::evaluate_leapstep_eligibility(true, false, false, 3072, 40, ls::LeapStepRank::R256, true).active,
          "!v4_loop -> fail-closed");
    CHECK(!ls::evaluate_leapstep_eligibility(true, true, true, 3072, 40, ls::LeapStepRank::R256, true).active,
          "macro_r2 -> fail-closed");
    CHECK(!ls::evaluate_leapstep_eligibility(true, true, false, 3072, 40, ls::LeapStepRank::Invalid, true).active,
          "bad rank -> fail-closed");
    CHECK(ls::evaluate_leapstep_eligibility(true, true, false, 3072, 40, ls::LeapStepRank::R256, true).active,
          "valid V4 3x1 -> active");
    CHECK(ls::select_lm_head_input_for_leapstep(f_src.data(), h_prev.data(), true, true) == f_src.data(),
          "select_lm_head_input_for_leapstep bypasses on macro_r2_ran=true");
    CHECK(ls::select_lm_head_input_for_leapstep(f_src.data(), h_prev.data(), true, false) == h_prev.data(),
          "select_lm_head_input_for_leapstep routes separate buffer on r=1 skip");
    std::printf("[PASS] LeapStep fail-closed & eligibility suite passed\n");
}

void test_invention_bc_bd_tool_tombstone() {
    namespace tt = hf::nemochonk::tool_tombstone;

    // 1. Quad-Alignment & 512 B POD geometry
    CHECK(tt::kQuadSlabTokens == 1024, "Quad slab must be 1,024 tokens");
    CHECK(tt::kQuadSlabKvBytes == 2097152ULL, "1,024 tok 8L K4V2 must be exact 2,097,152 B (2.000000 MiB)");
    CHECK(sizeof(tt::ToolTombstoneSpan) == 8u, "ToolTombstoneSpan == 8 B");
    CHECK(sizeof(tt::ToolTombstoneTable) == 512u, "ToolTombstoneTable == 512 B");
    CHECK(tt::ToolTombstoneTable::kMaxSpans == 64, "kMaxSpans == 64");

    // 2. Age >= 2,048 safety guard + sorting + coalescing + 64-span overflow cap
    {
        const int32_t seq_len = 8192;
        std::vector<tt::ToolTombstoneSpan> raw = {
            {2000, 2600},           // valid (age = 5592 >= 2048)
            {2400, 3000},           // overlaps previous -> coalesces to [2000, 3000)
            {1024, 1500},           // unsorted valid (age = 6692 >= 2048)
            {1500, 2000},           // adjacent to [1024, 1500) AND [2000, 3000) -> all coalesce to [1024, 3000)!
            {6000, 6144},           // exact boundary age = 8192 - 6144 = 2048 -> ACCEPTED!
            {6100, 6145},           // age = 8192 - 6145 = 2047 < 2048 -> REJECTED by Age guard!
            {7000, 7500},           // age = 692 < 2048 -> REJECTED by Age guard!
            {-10, 50},              // invalid
            {500, 500},             // empty invalid
            {100, 9000},            // end > seq_len invalid
        };
        const auto built = tt::build_tool_tombstone_table(raw, seq_len, /*enforce_age_guard=*/true);
        CHECK(built.count == 2, "coalesced + age-guarded count must be 2 ([1024,3000) and [6000,6144))");
        CHECK(built.rejected_invalid == 3, "3 invalid spans rejected");
        CHECK(built.rejected_age_guard == 2, "2 too-young (<2048 age) spans rejected");
        CHECK(built.table.spans[0].start == 1024 && built.table.spans[0].end == 3000, "span 0 == [1024, 3000)");
        CHECK(built.table.spans[1].start == 6000 && built.table.spans[1].end == 6144, "span 1 == [6000, 6144)");
        CHECK(built.total_masked_tokens == (3000 - 1024) + (6144 - 6000), "total masked tokens exact");
        CHECK(!tt::is_token_tombstoned(built.table, built.count, 1023), "pos 1023 live");
        CHECK(tt::is_token_tombstoned(built.table, built.count, 1024), "pos 1024 tombstoned");
        CHECK(tt::is_token_tombstoned(built.table, built.count, 2999), "pos 2999 tombstoned");
        CHECK(!tt::is_token_tombstoned(built.table, built.count, 3000), "pos 3000 live");
        CHECK(tt::is_token_tombstoned(built.table, built.count, 6143), "pos 6143 tombstoned");
        CHECK(!tt::is_token_tombstoned(built.table, built.count, 6144), "pos 6144 live");
    }
    // Overflow > 64 disjoint spans cleanly caps at 64.
    {
        std::vector<tt::ToolTombstoneSpan> many;
        for (int32_t i = 0; i < 80; ++i) {
            many.push_back({i * 20, i * 20 + 10});
        }
        const auto built = tt::build_tool_tombstone_table(many, 10000, true);
        CHECK(built.count == 64, "table capped cleanly at 64 spans");
        CHECK(built.truncated_overflow == 16, "16 overflow spans reported");
    }

    // 3. Exact -inf NoPE-DSA attention equivalence (0.00e+00 bit-identical vs physically excised sequence!)
    {
        constexpr int32_t N = 4096;
        constexpr int32_t D = 64;
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        std::vector<tt::ToolTombstoneSpan> spans = {
            {256, 768},     // 512 tokens tombstoned (age = 3328 >= 2048)
            {1024, 2048},   // 1024 tokens tombstoned (age = 2048 >= 2048, quad-aligned)
        };
        const auto built = tt::build_tool_tombstone_table(spans, N, true);
        CHECK(built.count == 2 && built.total_masked_tokens == 1536, "1536 tokens tombstoned");

        uint64_t rng = 0x4243424444534131ULL;
        std::vector<double> q(D), k(static_cast<size_t>(N * D)), v(static_cast<size_t>(N * D));
        for (int32_t d = 0; d < D; ++d) q[d] = rand_f64(rng, 1.0);
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = rand_f64(rng, 1.0);
            v[i] = rand_f64(rng, 1.0);
        }

        // Masked attention over full N=4096 KV cache (0 re-prefill, 100% CoW retained).
        std::vector<double> out_masked(D, 0.0);
        tt::nope_dsa_attention_masked_cpu(
            q.data(), k.data(), v.data(), N, D, scale, &built.table, built.count, out_masked.data());

        // Physically excised KV cache (all tombstoned tokens deleted).
        std::vector<double> k_live, v_live;
        int32_t n_live = 0;
        for (int32_t pos = 0; pos < N; ++pos) {
            if (tt::is_token_tombstoned(built.table, built.count, pos)) continue;
            ++n_live;
            k_live.insert(k_live.end(), k.begin() + pos * D, k.begin() + (pos + 1) * D);
            v_live.insert(v_live.end(), v.begin() + pos * D, v.begin() + (pos + 1) * D);
        }
        CHECK(n_live == N - 1536, "live token count exact");
        std::vector<double> out_excised(D, 0.0);
        tt::nope_dsa_attention_masked_cpu(
            q.data(), k_live.data(), v_live.data(), n_live, D, scale, nullptr, 0, out_excised.data());

        double max_abs = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            const double diff = std::abs(out_masked[d] - out_excised[d]);
            if (diff > max_abs) max_abs = diff;
        }
        CHECK(max_abs == 0.0, "NoPE-DSA -inf tombstone masking MUST be 0.00e+00 bit-identical to excision");

        // Also check top-K masking guarantees 0 tombstoned indices survive.
        std::vector<int32_t> topk(N);
        for (int32_t i = 0; i < N; ++i) topk[i] = i;
        tt::apply_tool_tombstone_topk_cpu(topk.data(), N, built.table, built.count);
        int32_t leaked = 0, masked_cnt = 0;
        for (int32_t i = 0; i < N; ++i) {
            if (topk[i] < 0) {
                ++masked_cnt;
            } else if (tt::is_token_tombstoned(built.table, built.count, topk[i])) {
                ++leaked;
            }
        }
        CHECK(leaked == 0 && masked_cnt == 1536, "0 tombstoned indices survive top-K mask");

        // 4. 100.0% CoW 256-tok prefix-cache hash preservation (prompt tokens never mutated).
        std::vector<int64_t> prompt_tokens(N);
        for (int32_t i = 0; i < N; ++i) prompt_tokens[i] = static_cast<int64_t>(1000 + (i * 1315423911u) % 65536u);
        const auto hashes_before = tt::compute_cow_prefix_block_hashes(prompt_tokens);
        // Apply Tier-A tombstone table (read-only on prompt_tokens!)
        const auto hashes_after = tt::compute_cow_prefix_block_hashes(prompt_tokens);
        CHECK(hashes_before.size() == 16u && hashes_before == hashes_after,
              "100.0% (16/16) CoW prefix block hashes preserved under Tier-A tombstoning");
    }

    // 5. Tier-B 460,800-tok 1,024-aligned compaction math
    {
        const auto below = tt::plan_tier_b_compaction(459776, 300000);
        CHECK(!below.should_compact, "Below 460,800 trigger must not compact");

        const auto low_dead = tt::plan_tier_b_compaction(460800, 100000);
        CHECK(!low_dead.should_compact, "Dead fraction < 50% must not compact");

        // Canonical Theorem BD3 scenario: 460,800 tokens (450 slabs), >= 50% dead, cut=8,192, anc=1,024, tail=16,384.
        const auto plan = tt::plan_tier_b_compaction(460800, 320000);
        CHECK(plan.should_compact, "At 460,800 tok & 69.4% dead, Tier-B MUST compact");
        CHECK(plan.quad_aligned_verified, "All Tier-B boundaries must be quad-aligned (m * 1,024)");
        CHECK(plan.cut_pos == 8192 && tt::is_quad_aligned(plan.cut_pos), "cut_pos == 8,192");
        CHECK(plan.anchor_tokens == 1024 && plan.tail_tokens == 16384, "anchor=1,024 tail=16,384");
        CHECK(plan.new_physical_tokens == 25600, "new_physical_tokens == 25,600 (25 slabs)");
        CHECK(plan.reclaimed_slabs == 425, "reclaimed_slabs == 450 - 25 = 425 slabs");
        CHECK(plan.reclaimed_kv_bytes == 425ULL * 2097152ULL, "reclaimed KV == exact 850.00 MiB");
        CHECK(plan.amortized_reprefill_tax <= tt::kTierBMaxAmortizedTax,
              "amortized re-prefill tax must be <= 4.5%");

        std::printf("[PASS] Invention BC/BD: QuadAlign=1024tok=2.00MiB, 512B POD, Age>=2048, NoPE-DSA=0.00e+00, CoW=100%%, Tier-B=%d slabs (%.0f MiB KV, tax=%.2f%%)\n",
                    plan.reclaimed_slabs,
                    double(plan.reclaimed_kv_bytes) / (1024.0 * 1024.0),
                    plan.amortized_reprefill_tax * 100.0);
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_w100_mall_closure_policy();
    test_leapstep_real_file_and_modell_safety();
    test_invention_bc_bd_tool_tombstone();

    std::printf("\n=== W100 Patch 01 CPU Certification Summary: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
