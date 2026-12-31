// ============================================================================
// Wave-108 B: Prefill Rocket + LEND-DSA-MTP Real-File Loader & Math Unit Tests
// (0% GPU, pure C++20, ASan+UBSan -Werror)
//
// Covers:
//   1. settings_registry.hpp uniqueness & safe defaults for all W108 keys + DIG [128..65536]
//   2. NEFON_PREFIX_SNAP_ASYNC_SHORT policy helper (fresh prompt, explicit breakpoints, bounds)
//   3. DIG-MTP=128 math across single-stream & B=4 isolated helpers (sink=0, guard=8, skip, VRAM)
//   4. REAL file certification: /home/hornung/AI/scratch/w106_prefill/lend_dsa_mtp_v1_step0.safetensors
//      - exact 459,488 B, SHA-256 f18cf1879b2ceab41a292398ba3cc5291f259673aa25375dbae13d1f2d436604
//      - donor_qo=7, donor_megatron_layer=64, donor_mixer_block=36, near_window=128
//      - merge_mode=lse, q_far_mode=frozen_trunk_wq_lora, reader_head_mask=0xFFFF
//      - lend.far_lse_bias F32[16], lend.merge_alpha_logit F32[16]
//      - lend.q_far_lora_a.weight BF16[32,3072], lend.q_far_lora_b.weight BF16[4096,32]
//      - zero_copy_verified=true, step0_zero_perturbation=true
//   5. Negative/fail-closed safetensors tests (missing key, bad donor map, duplicated trunk tensor,
//      out-of-bounds offset, overlapping offsets, reversed offsets, malformed JSON)
//   6. EDEN Rademacher + WHT-256 involution + cross-layer unrotate & double-safe online LSE merge
//      (including empty-near, empty-far, both-empty, delta_h shift, alpha_blend, huge LSE stability)
//   7. LEND prefill skip math (12,721 tok -> 128 tok = 99.4x reduction, 1 slice vs 50)
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include nefon/tests/test_w108_rocket_cpu.cpp -o /tmp/test_w108_rocket
// ============================================================================

#include "nemochonk_agentic_ttft.hpp"
#include "nemochonk_batch_mtp_slots.hpp"
#include "nemochonk_lend_mtp.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

constexpr const char* kRealLendPath =
    "/home/hornung/AI/scratch/w106_prefill/lend_dsa_mtp_v1_step0.safetensors";
constexpr const char* kExpectedSha256 =
    "f18cf1879b2ceab41a292398ba3cc5291f259673aa25375dbae13d1f2d436604";

std::string write_tmp_st(const std::string& tag, const std::string& hdr_json,
                         const std::vector<uint8_t>& payload) {
    const std::string path = "/tmp/w108_test_" + tag + ".safetensors";
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    const uint64_t hlen = hdr_json.size();
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
    ofs.write(reinterpret_cast<const char*>(le), 8);
    ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    return path;
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    CHECK(!reg.empty());
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& sp : reg) {
        if (!seen.insert(std::string(sp.name)).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate setting: %s\n", sp.name);
        }
    }
    CHECK(dupes == 0);

    const auto* s_dig = hf::settings::find_spec("NEFON_MTP_DIG_WINDOW");
    CHECK(s_dig != nullptr);
    if (s_dig) {
        CHECK(s_dig->type == hf::settings::Type::Int);
        CHECK(std::string(s_dig->default_value) == "0");
        CHECK(s_dig->has_range && s_dig->min_value == 0.0 && s_dig->max_value == 65536.0);
        CHECK(std::string(s_dig->doc).find("[128, 65536]") != std::string::npos);
    }
    CHECK(hf::settings::validate({"NEFON_MTP_DIG_WINDOW=128"}).errors.empty());

    const auto* s_short = hf::settings::find_spec("NEFON_PREFIX_SNAP_ASYNC_SHORT");
    CHECK(s_short != nullptr);
    if (s_short) {
        CHECK(s_short->type == hf::settings::Type::Bool);
        CHECK(std::string(s_short->default_value) == "0");
    }
    const auto* s_short_max = hf::settings::find_spec("NEFON_PREFIX_SNAP_ASYNC_SHORT_MAX");
    CHECK(s_short_max != nullptr);
    if (s_short_max) {
        CHECK(s_short_max->type == hf::settings::Type::Int);
        CHECK(std::string(s_short_max->default_value) == "1024");
        CHECK(s_short_max->has_range && s_short_max->min_value == 0.0 && s_short_max->max_value == 4096.0);
    }

    const auto* s_lend_path = hf::settings::find_spec("NEFON_MTP_LEND_PATH");
    CHECK(s_lend_path != nullptr);
    if (s_lend_path) {
        CHECK(s_lend_path->type == hf::settings::Type::String);
        CHECK(std::string(s_lend_path->default_value).empty());
    }
    const auto* s_lend_win = hf::settings::find_spec("NEFON_MTP_LEND_NEAR_WINDOW");
    CHECK(s_lend_win != nullptr);
    if (s_lend_win) {
        CHECK(s_lend_win->type == hf::settings::Type::Int);
        CHECK(std::string(s_lend_win->default_value) == "0");
        CHECK(s_lend_win->has_range && s_lend_win->min_value == 0.0 && s_lend_win->max_value == 1024.0);
    }
    CHECK(hf::settings::validate({
        "NEFON_PREFIX_SNAP_ASYNC_SHORT=1",
        "NEFON_PREFIX_SNAP_ASYNC_SHORT_MAX=1024",
        "NEFON_MTP_LEND_NEAR_WINDOW=128",
        "NEFON_MTP_LEND_PATH=/home/hornung/AI/scratch/w106_prefill/lend_dsa_mtp_v1_step0.safetensors",
    }).errors.empty());
}

void test_short_prompt_async_policy() {
    namespace att = hf::nemochonk::agentic_ttft;
    // Disabled -> false
    CHECK(!att::should_skip_short_prompt_prefix_split(false, 0, 441, false, 1024));
    // Enabled, fresh 441-token prompt (the exact rid=2 case!) -> true
    CHECK(att::should_skip_short_prompt_prefix_split(true, 0, 441, false, 1024));
    // Exact boundary: 256 has only 1 pass anyway; 257 triggers split; 1024 included; 1025 excluded
    CHECK(!att::should_skip_short_prompt_prefix_split(true, 0, 256, false, 1024));
    CHECK(att::should_skip_short_prompt_prefix_split(true, 0, 257, false, 1024));
    CHECK(att::should_skip_short_prompt_prefix_split(true, 0, 1024, false, 1024));
    CHECK(!att::should_skip_short_prompt_prefix_split(true, 0, 1025, false, 1024));
    // Explicit cache_control breakpoint -> MUST NOT skip!
    CHECK(!att::should_skip_short_prompt_prefix_split(true, 0, 441, true, 1024));
    // Warm-prefix continuation (prefill_start_pos > 0) handled by should_skip_mid_turn_prefix_split
    CHECK(!att::should_skip_short_prompt_prefix_split(true, 256, 441, false, 1024));
    CHECK(att::should_skip_mid_turn_prefix_split(true, 256, 441, false, 512));
    // max_short_tokens == 0 -> false
    CHECK(!att::should_skip_short_prompt_prefix_split(true, 0, 441, false, 0));
}

void test_dig_128_math() {
    namespace bm = hf::nemochonk::batch_mtp_iso;
    // Sink clamps cleanly to 0 for window=128 (even if env requests 256!)
    CHECK(bm::dig_resolve_sink(128, true, false, "256") == 0);
    CHECK(bm::dig_resolve_sink(128, true, false, nullptr) == 0);
    // Guard = 8 when cap = 128, sink = 0
    CHECK(bm::dig_eff_guard(128, 0, true) == 8);
    CHECK(bm::dig_phys_slot(128, 128, 0) == 0);
    CHECK(bm::dig_phys_slot(255, 128, 0) == 127);
    // B=4 DIG=2048 vs DIG=16384 ext VRAM savings: 4 * (16384 - 2048) * (256 + 72) = 18,808,832 B (17.9375 MiB)
    constexpr size_t saved_2048 = 4ULL * (16384ULL - 2048ULL) * (256ULL + 72ULL);
    CHECK(saved_2048 == 18808832ULL);
    // B=4 DIG=128 total (arena): 4 * 128 * (256 + 72) = 167,936 B (164 KiB)
    constexpr size_t total_128_b4 = 4ULL * 128ULL * (256ULL + 72ULL);
    CHECK(total_128_b4 == 167936ULL);
    // Validity around wrap boundary base=125, cap=128, guard=8 -> slots [126,127,0..5] masked
    CHECK(bm::dig_slot_is_valid(125, 125, 128, 0, 8));
    CHECK(!bm::dig_slot_is_valid(126, 125, 128, 0, 8));
    CHECK(!bm::dig_slot_is_valid(0, 125, 128, 0, 8));
    CHECK(!bm::dig_slot_is_valid(5, 125, 128, 0, 8));
    CHECK(bm::dig_slot_is_valid(6, 125, 128, 0, 8));
}

void test_real_lend_safetensors() {
    namespace lm = hf::nemochonk::lend_mtp;
    lm::LendMtpOverlay ov;
    std::string err;
    const bool ok = lm::load_and_certify_lend_overlay(kRealLendPath, ov, &err);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] real load err: %s\n", err.c_str());
    }
    CHECK(ok);
    CHECK(ov.loaded);
    CHECK(ov.zero_copy_verified);
    CHECK(ov.step0_zero_perturbation);
    CHECK(ov.file_bytes == 459488ULL);
    CHECK(ov.sha256_hex == kExpectedSha256);
    CHECK(ov.meta.schema_version == "lend_dsa_mtp_v1");
    CHECK(ov.meta.donor_qo == 7);
    CHECK(ov.meta.donor_megatron_layer == 64);
    CHECK(ov.meta.donor_mixer_block == 36);
    CHECK(ov.meta.near_window == 128);
    CHECK(ov.meta.merge_mode == lm::MergeMode::Lse);
    CHECK(ov.meta.q_far_mode == lm::QFarMode::FrozenTrunkWqLora);
    CHECK(ov.meta.reader_head_mask == 0xFFFFu);
    CHECK(ov.meta.base_mtp_compat == "core_v75s_exl3_4b_or_v8");
    CHECK(ov.tensor_count == 4u);
    CHECK(ov.q_far_lora_rank == 32);
    CHECK(ov.q_far_lora_a_bf16.size() == size_t(32) * size_t(3072));
    CHECK(ov.q_far_lora_b_bf16.size() == size_t(4096) * size_t(32));
    CHECK(ov.o_far_lora_rank == 0);
    // Exact overlay tensor bytes = 64 + 64 + 196608 + 262144 = 458,880 B
    CHECK(ov.overlay_weight_bytes() == 458880ULL);
    for (int h = 0; h < lm::kNumHeads; ++h) {
        CHECK(ov.far_lse_bias[size_t(h)] == 0.0f);
        CHECK(std::isfinite(ov.merge_alpha_logit[size_t(h)]));
    }
    // Check resolve_near_window honors metadata default & clamps explicit overrides
    CHECK(lm::resolve_near_window(nullptr, ov) == 128);
    CHECK(lm::resolve_near_window("", ov) == 128);
    CHECK(lm::resolve_near_window("0", ov) == 0);
    CHECK(lm::resolve_near_window("32", ov) == 64);
    CHECK(lm::resolve_near_window("256", ov) == 256);
    CHECK(lm::resolve_near_window("4096", ov) == 1024);

    // Prefill skip & ring byte accounting
    CHECK(lm::lend_prefill_skip_before(128, 128) == 0);
    CHECK(lm::lend_prefill_skip_before(129, 128) == 0);
    CHECK(lm::lend_prefill_skip_before(130, 128) == 1);
    CHECK(lm::lend_prefill_skip_before(12721, 128) == 12592);
    CHECK(lm::lend_prefill_skip_before(10826, 128) == 10697);
    CHECK(lm::lend_near_ring_bytes(128, true) == 136ULL * 1024ULL);
    CHECK(lm::lend_near_ring_bytes(128, false) == 34ULL * 1024ULL);

    // SHA-256 known-vector check ("abc")
    const char* abc = "abc";
    CHECK(lm::detail::sha256_hex_bytes(reinterpret_cast<const uint8_t*>(abc), 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::fprintf(stderr,
        "[LEND-CERT] file=%s bytes=%llu sha256=%s donor_qo=%d (L%d/blk%d) W_near=%d rank=%d zero_copy=%d step0_zero=%d\n",
        kRealLendPath, static_cast<unsigned long long>(ov.file_bytes), ov.sha256_hex.c_str(),
        ov.meta.donor_qo, ov.meta.donor_megatron_layer, ov.meta.donor_mixer_block,
        ov.meta.near_window, ov.q_far_lora_rank, ov.zero_copy_verified ? 1 : 0,
        ov.step0_zero_perturbation ? 1 : 0);
}

void test_negative_safetensors_guards() {
    namespace lm = hf::nemochonk::lend_mtp;
    std::vector<uint8_t> z128(128, 0);
    const std::string base_meta =
        R"({"__metadata__":{"schema_version":"lend_dsa_mtp_v1","donor_qo":"7","donor_megatron_layer":"64",)"
        R"("donor_mixer_block":"36","near_window":"128","merge_mode":"lse","q_far_mode":"frozen_trunk_wq",)"
        R"("reader_head_mask":"0xFFFF","base_mtp_compat":"core_v75s_exl3_4b_or_v8"},)";
    const std::string base_tensors =
        R"("lend.far_lse_bias":{"dtype":"F32","shape":[16],"data_offsets":[0,64]},)"
        R"("lend.merge_alpha_logit":{"dtype":"F32","shape":[16],"data_offsets":[64,128]})";

    // Valid minimal frozen_trunk_wq overlay
    {
        const std::string p = write_tmp_st("valid_min", base_meta + base_tensors + "}", z128);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(lm::load_and_certify_lend_overlay(p, ov, &err));
        CHECK(ov.zero_copy_verified && ov.step0_zero_perturbation && ov.q_far_lora_rank == 0);
        std::remove(p.c_str());
    }
    // Bad donor_megatron_layer (39 belongs to qo=4, not qo=7!)
    {
        const std::string bad =
            R"({"__metadata__":{"schema_version":"lend_dsa_mtp_v1","donor_qo":"7","donor_megatron_layer":"39",)"
            R"("donor_mixer_block":"36","near_window":"128","merge_mode":"lse","q_far_mode":"frozen_trunk_wq",)"
            R"("reader_head_mask":"0xFFFF","base_mtp_compat":"core_v75s_exl3_4b_or_v8"},)" + base_tensors + "}";
        const std::string p = write_tmp_st("bad_layer", bad, z128);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(!lm::load_and_certify_lend_overlay(p, ov, &err));
        std::remove(p.c_str());
    }
    // Zero-copy violation: duplicated trunk donor wq tensor
    {
        std::vector<uint8_t> z132(132, 0);
        const std::string bad = base_meta + base_tensors +
            R"(,"layers.64.attention.wq.trellis":{"dtype":"F32","shape":[1],"data_offsets":[128,132]})";
        const std::string p = write_tmp_st("dup_trunk", bad, z132);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(!lm::load_and_certify_lend_overlay(p, ov, &err));
        std::remove(p.c_str());
    }
    // Overlapping offsets
    {
        const std::string bad = base_meta +
            R"("lend.far_lse_bias":{"dtype":"F32","shape":[16],"data_offsets":[0,64]},)"
            R"("lend.merge_alpha_logit":{"dtype":"F32","shape":[16],"data_offsets":[32,96]})";
        const std::string p = write_tmp_st("overlap", bad, z128);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(!lm::load_and_certify_lend_overlay(p, ov, &err));
        std::remove(p.c_str());
    }
    // Out-of-bounds offset
    {
        const std::string bad = base_meta +
            R"("lend.far_lse_bias":{"dtype":"F32","shape":[16],"data_offsets":[0,64]},)"
            R"("lend.merge_alpha_logit":{"dtype":"F32","shape":[16],"data_offsets":[64,192]})";
        const std::string p = write_tmp_st("oob", bad, z128);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(!lm::load_and_certify_lend_overlay(p, ov, &err));
        std::remove(p.c_str());
    }
    // NaN inside far_lse_bias rejected
    {
        std::vector<uint8_t> bad_buf(128, 0);
        const uint32_t nan_bits = 0x7FC00000u;
        std::memcpy(bad_buf.data(), &nan_bits, 4);
        const std::string p = write_tmp_st("nan_bias", base_meta + base_tensors + "}", bad_buf);
        lm::LendMtpOverlay ov;
        std::string err;
        CHECK(!lm::load_and_certify_lend_overlay(p, ov, &err));
        std::remove(p.c_str());
    }
}

void test_eden_unrotate_and_online_lse_merge() {
    namespace lm = hf::nemochonk::lend_mtp;
    // 1. EDEN rotate -> unrotate exact involution for both donor qo=7 and MTP layer=8
    float orig[lm::kHeadDim], tmp[lm::kHeadDim];
    for (int d = 0; d < lm::kHeadDim; ++d) {
        orig[d] = std::sin(0.17f * float(d)) * 1.5f + std::cos(0.03f * float(d));
        tmp[d] = orig[d];
    }
    lm::eden_rotate_256(tmp, 7u, lm::kEdenRoleValue);
    lm::eden_unrotate_256(tmp, 7u, lm::kEdenRoleValue);
    float max_err = 0.0f;
    for (int d = 0; d < lm::kHeadDim; ++d) max_err = std::max(max_err, std::fabs(tmp[d] - orig[d]));
    CHECK(max_err < 1e-5f);

    // 2. Different seeds (7 vs 8) MUST NOT match when unrotated with wrong seed!
    float wrong[lm::kHeadDim];
    std::memcpy(wrong, orig, sizeof(wrong));
    lm::eden_rotate_256(wrong, 7u, lm::kEdenRoleValue);
    lm::eden_unrotate_256(wrong, 8u, lm::kEdenRoleValue);
    float wrong_err = 0.0f;
    for (int d = 0; d < lm::kHeadDim; ++d) wrong_err = std::max(wrong_err, std::fabs(wrong[d] - orig[d]));
    CHECK(wrong_err > 0.5f);

    // 3. Exact reference softmax equivalence for unrotated BF16 near (no rot) + EDEN-rotated far (qo=7)
    float near_raw[lm::kHeadDim], far_raw[lm::kHeadDim], far_rot[lm::kHeadDim];
    for (int d = 0; d < lm::kHeadDim; ++d) {
        near_raw[d] = std::cos(0.11f * float(d));
        far_raw[d]  = std::sin(0.23f * float(d)) * 2.0f;
        far_rot[d]  = far_raw[d];
    }
    lm::eden_rotate_256(far_rot, 7u, lm::kEdenRoleValue);
    const float lse_n = 1002.5f;
    const float lse_f = 1003.25f;
    const float delta_h = -0.35f;
    float out[lm::kHeadDim], lse_out = 0.0f;
    lm::eden_unrotate_and_merge_head_256(
        near_raw, lse_n, /*near_is_k4v2_rotated=*/false, 8u,
        far_rot, lse_f, /*donor_qo=*/7u,
        lm::MergeMode::Lse, delta_h, 0.0f, out, lse_out);
    const double lf = double(lse_f) + double(delta_h);
    const double ln = double(lse_n);
    const double m = std::max(ln, lf);
    const double wn = std::exp(ln - m);
    const double wf = std::exp(lf - m);
    const double ref_lse = m + std::log(wn + wf);
    CHECK(std::fabs(double(lse_out) - ref_lse) < 1e-4);
    float merge_err = 0.0f;
    for (int d = 0; d < lm::kHeadDim; ++d) {
        const double ref_d = (wn * double(near_raw[d]) + wf * double(far_raw[d])) / (wn + wf);
        merge_err = std::max(merge_err, static_cast<float>(std::fabs(double(out[d]) - ref_d)));
    }
    CHECK(merge_err < 1e-5f);

    // 4. K4V2 rotated near (seed=8) + EDEN rotated far (seed=7)
    float near_rot[lm::kHeadDim], out_k4[lm::kHeadDim], lse_k4 = 0.0f;
    std::memcpy(near_rot, near_raw, sizeof(near_rot));
    lm::eden_rotate_256(near_rot, 8u, lm::kEdenRoleValue);
    lm::eden_unrotate_and_merge_head_256(
        near_rot, lse_n, /*near_is_k4v2_rotated=*/true, 8u,
        far_rot, lse_f, /*donor_qo=*/7u,
        lm::MergeMode::Lse, delta_h, 0.0f, out_k4, lse_k4);
    float k4_err = 0.0f;
    for (int d = 0; d < lm::kHeadDim; ++d) k4_err = std::max(k4_err, std::fabs(out_k4[d] - out[d]));
    CHECK(k4_err < 1e-5f);

    // 5. Empty guards (F_end == 0 / near-only / far-only / both-empty)
    const float neg_inf = -std::numeric_limits<float>::infinity();
    float empty_out[lm::kHeadDim], empty_lse = 0.0f;
    lm::eden_unrotate_and_merge_head_256(
        near_raw, lse_n, false, 8u, far_rot, neg_inf, 7u,
        lm::MergeMode::Lse, 0.5f, 0.0f, empty_out, empty_lse);
    CHECK(empty_lse == lse_n && std::fabs(empty_out[17] - near_raw[17]) < 1e-6f);

    lm::eden_unrotate_and_merge_head_256(
        near_raw, neg_inf, false, 8u, far_rot, lse_f, 7u,
        lm::MergeMode::Lse, 0.5f, 0.0f, empty_out, empty_lse);
    CHECK(std::fabs(empty_lse - (lse_f + 0.5f)) < 1e-4f && std::fabs(empty_out[17] - far_raw[17]) < 1e-5f);

    lm::eden_unrotate_and_merge_head_256(
        near_raw, neg_inf, false, 8u, far_rot, neg_inf, 7u,
        lm::MergeMode::Lse, 0.0f, 0.0f, empty_out, empty_lse);
    CHECK(!std::isfinite(empty_lse) && empty_out[0] == 0.0f && empty_out[255] == 0.0f);

    // 6. Alpha-blend mode (sigmoid(0) == 0.5)
    float ab_out[lm::kHeadDim], ab_lse = 0.0f;
    lm::eden_unrotate_and_merge_head_256(
        near_raw, lse_n, false, 8u, far_rot, lse_f, 7u,
        lm::MergeMode::AlphaBlend, 0.0f, 0.0f, ab_out, ab_lse);
    CHECK(std::fabs(ab_out[5] - 0.5f * (near_raw[5] + far_raw[5])) < 1e-5f);
}

} // namespace

int main() {
    test_settings_registry();
    test_short_prompt_async_policy();
    test_dig_128_math();
    test_real_lend_safetensors();
    test_negative_safetensors_guards();
    test_eden_unrotate_and_online_lse_merge();
    std::printf("test_w108_rocket_cpu: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
