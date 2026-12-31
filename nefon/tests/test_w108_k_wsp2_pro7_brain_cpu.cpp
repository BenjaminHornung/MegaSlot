// Wave-108K Real-File CPU Certification Test Suite
// Compiles cleanly under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include -Inefon/pro7_sidecar
//       nefon/tests/test_w108_k_wsp2_pro7_brain_cpu.cpp -o /tmp/test_w108_k
//
// Zero GPU execution. Verifies directly against real artifacts:
//   - /home/hornung/AI/scratch/w106_prefill/wsp2_surgery_pack_v1/wsp2_surgery_pack_v1.safetensors
//   - /home/hornung/AI/scratch/w106_prefill/wsp2_surgery_pack_v1/wsp2_surgery_pack_v1_manifest.json
//   - /home/hornung/AI/scratch/w106_prefill/pro7_brain_v1/engine_contract_pro7_brain_v1.json
//   - /home/hornung/AI/scratch/w106_prefill/memcards3_v1/engine_contract_memcards3_v1.json
//   - /home/hornung/AI/scratch/w106_prefill/memcards3_v1/memcards3_450_catalog.json

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "nemochonk_wsp2_loader.hpp"
#include "pro7_brain_ext_protocol.hpp"
#include "settings_registry.hpp"

namespace {

int g_passed = 0;
int g_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

std::string read_file_str(const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> read_file_bytes(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

bool json_contains_num(const std::string& json, const char* key, const char* val) {
    const std::string needle = std::string("\"") + key + "\": " + val;
    return json.find(needle) != std::string::npos;
}

bool json_contains_str(const std::string& json, const char* key, const char* val) {
    const std::string needle = std::string("\"") + key + "\": \"" + val + "\"";
    return json.find(needle) != std::string::npos;
}

void test_settings_registry() {
    bool found = false;
    for (const auto& s : hf::settings::registry()) {
        if (std::string_view(s.name) == "NEFON_WSP2_SURGERY_PATH") {
            found = true;
            CHECK(s.type == hf::settings::Type::String);
            CHECK(std::string_view(s.default_value) == "");
            CHECK(!s.reserved);
            CHECK(!s.has_range);
        }
    }
    CHECK(found);
    CHECK(!hf::nemochonk::wsp2::is_wsp2_enabled(nullptr));
    CHECK(!hf::nemochonk::wsp2::is_wsp2_enabled(""));
    CHECK(hf::nemochonk::wsp2::is_wsp2_enabled("/tmp/pack.safetensors"));
    // Verify validate_env() accepts NEFON_WSP2_SURGERY_PATH with zero errors/warnings/unknowns
    ::setenv("NEFON_WSP2_SURGERY_PATH", "/tmp/wsp2_test.safetensors", 1);
    const auto rep = hf::settings::validate_env();
    bool saw_active = false;
    for (const auto& a : rep.active) {
        if (a.find("NEFON_WSP2_SURGERY_PATH=") == 0) saw_active = true;
    }
    CHECK(saw_active);
    CHECK(rep.errors.empty());
    ::unsetenv("NEFON_WSP2_SURGERY_PATH");
}

void test_wsp2_real_pack() {
    using namespace hf::nemochonk::wsp2;
    const char* kPackPath =
        "/home/hornung/AI/scratch/w106_prefill/wsp2_surgery_pack_v1/wsp2_surgery_pack_v1.safetensors";
    const char* kManifestPath =
        "/home/hornung/AI/scratch/w106_prefill/wsp2_surgery_pack_v1/wsp2_surgery_pack_v1_manifest.json";

    Wsp2Pack pack;
    std::string err;
    const bool ok = load_wsp2_pack_file(kPackPath, pack, err, kCanonicalPackSha256);
    if (!ok) std::fprintf(stderr, "wsp2 load error: %s\n", err.c_str());
    CHECK(ok);
    CHECK(pack.certified);
    CHECK(pack.file_bytes == 422892u);
    CHECK(pack.file_sha256 == kCanonicalPackSha256);
    CHECK(pack.schema_version == "wsp2_surgery_pack_v1");
    CHECK(pack.mode == "real_checkpoint");

    // Exact budget invariants
    CHECK(pack.budget.s1_mall_bytes == 229376u);
    CHECK(pack.budget.s2_dir_mall_bytes == 147456u);
    CHECK(pack.budget.s2_aux_mall_bytes == 144u);
    CHECK(pack.budget.s2_total_mall_bytes == 147600u);
    CHECK(pack.budget.s4_host_ram_bytes == 43036u);
    CHECK(pack.budget.s4_mall_bytes == 0u);
    CHECK(pack.budget.total_mall_bytes == 376976u);
    CHECK(pack.budget.total_mall_bytes <= 409600u);
    CHECK(pack.budget.total_tensor_bytes == 420012u);
    CHECK(pack.budget.permanent_trunk_vram_growth_bytes == 0u);
    CHECK(pack.budget.tensor_count == 22u);
    CHECK(pack.budget.s4_untouched_vocab_rows == 147449u);

    // Cross-verify every tensor SHA-256 against the real manifest JSON
    const std::string manifest = read_file_str(kManifestPath);
    CHECK(!manifest.empty());
    CHECK(pack.tensor_sha256.size() == 22u);
    for (const auto& [name, sha] : pack.tensor_sha256) {
        CHECK(manifest.find(name) != std::string::npos);
        CHECK(json_contains_str(manifest, "sha256", sha.c_str()));
    }

    // S1 invariants (8 DSA sublayers, rank-1, outlier channels zeroed)
    for (size_t i = 0; i < kNumDsaSublayers; ++i) {
        CHECK(pack.s1[i].megatron_layer == kDsaSublayers[i]);
        CHECK(pack.s1[i].norm_a > 0.1 && pack.s1[i].norm_a < 1.0);
        CHECK(pack.s1[i].norm_b > 1.0 && pack.s1[i].norm_b < 5.0);
        CHECK(pack.s1[i].max_outlier_b <= 1e-15);
    }

    // S1 rank-1 forward evaluation check
    std::vector<float> x_q(kQDim, 0.0f);
    x_q[0] = 1.0f;
    std::vector<float> y_out(kHiddenDim, 0.0f);
    CHECK(eval_s1_rank1_delta(pack.s1[0], x_q.data(), 0.0f, y_out.data()));
    bool all_zero = true;
    for (float v : y_out) { if (v != 0.0f) all_zero = false; }
    CHECK(all_zero);
    CHECK(eval_s1_rank1_delta(pack.s1[0], x_q.data(), 1.0f, y_out.data()));
    const float expected_0 = pack.s1[0].lora_a[0] * pack.s1[0].lora_b[0];
    CHECK(std::abs(y_out[0] - expected_0) <= 1e-7f);
    // Outlier channel contribution must remain ~0
    CHECK(std::abs(y_out[47]) <= 1e-15f);

    // S2 invariants (hotspots [15..26], unit-norm directions, zeroed outliers)
    for (size_t h = 0; h < kNumHotspots; ++h) {
        CHECK(pack.s2.layer_indices[h] == static_cast<int32_t>(15 + h));
        CHECK(pack.s2.layer_weights[h] >= 0.5f && pack.s2.layer_weights[h] <= 1.0f);
        CHECK(pack.s2.thresholds_delta[h] == 0.0f);
    }
    CHECK(std::abs(pack.s2.min_dir_norm - 1.0) <= 1e-5);
    CHECK(std::abs(pack.s2.max_dir_norm - 1.0) <= 1e-5);
    CHECK(pack.s2.max_outlier <= 1e-15);

    // S4 invariants (7 dead Tekken control tokens [14,15,16,19,24,25,33])
    const std::array<int32_t, 7> want_ids = {14, 15, 16, 19, 24, 25, 33};
    CHECK(pack.s4.target_token_ids == want_ids);
    CHECK(std::string_view(dead_control_token_name(14)) == "[PREFIX]");
    CHECK(std::string_view(dead_control_token_name(15)) == "[MIDDLE]");
    CHECK(std::string_view(dead_control_token_name(16)) == "[SUFFIX]");
    CHECK(std::string_view(dead_control_token_name(19)) == "[TOOL_CONTENT]");
    CHECK(std::string_view(dead_control_token_name(24)) == "[AUDIO]");
    CHECK(std::string_view(dead_control_token_name(25)) == "[BEGIN_AUDIO]");
    CHECK(std::string_view(dead_control_token_name(33)) == "[CALL_ID]");
    CHECK(dead_control_token_name(34) == nullptr);
    CHECK(pack.s4.max_outlier <= 1e-15);
    CHECK(pack.s4.max_pairwise_cos < 1e-3);
    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        CHECK(pack.s4.l2_norms[i] > 1.0 && pack.s4.l2_norms[i] < 1.1);
    }

    // Certify real-shape [147456, 3072] BF16 S4 in-place rescue:
    // ONLY the 7 target rows change; exact 147,449 untouched rows match SHA-256 bit-for-bit!
    {
        std::vector<uint16_t> emb(kVocabSize * kHiddenDim, 0x3F80u); // 1.0 in BF16
        // Stamp deterministic variation into rows 0, 13, 17, 34, 147455
        emb[0u * kHiddenDim + 0u] = 0x4000u;
        emb[13u * kHiddenDim + 123u] = 0x4040u;
        emb[17u * kHiddenDim + 3071u] = 0x4080u;
        emb[34u * kHiddenDim + 5u] = 0x40A0u;
        emb[147455u * kHiddenDim + 3071u] = 0xBF80u;

        Wsp2S4Audit audit;
        CHECK(apply_s4_inplace_and_verify(emb.data(), kVocabSize, kHiddenDim, pack, audit));
        CHECK(audit.ok);
        CHECK(audit.target_rows_written == 7u);
        CHECK(audit.untouched_rows_verified == 147449u);
        CHECK(audit.untouched_bytes_mutated == 0u);
        CHECK(audit.max_abs_diff_untouched == 0.0);
        CHECK(audit.untouched_sha256_before == audit.untouched_sha256_after);

        // Verify rescued rows actually match pack bytes exactly
        for (size_t i = 0; i < kNumDeadTokens; ++i) {
            const size_t row = static_cast<size_t>(want_ids[i]);
            CHECK(std::memcmp(emb.data() + row * kHiddenDim,
                              pack.s4.rescue_vectors_bf16.data() + i * kHiddenDim,
                              kHiddenDim * sizeof(uint16_t)) == 0);
        }
        // Verify neighbor rows untouched
        CHECK(emb[13u * kHiddenDim + 123u] == 0x4040u);
        CHECK(emb[17u * kHiddenDim + 3071u] == 0x4080u);
        CHECK(emb[34u * kHiddenDim + 5u] == 0x40A0u);
        CHECK(emb[147455u * kHiddenDim + 3071u] == 0xBF80u);

        // Negative: wrong vocab size rejected fail-closed
        Wsp2S4Audit bad_audit;
        CHECK(!apply_s4_inplace_and_verify(emb.data(), 100u, kHiddenDim, pack, bad_audit));
        CHECK(!bad_audit.ok);
    }

    // Negative / corruption / bounds checks on real bytes
    const std::vector<uint8_t> raw = read_file_bytes(kPackPath);
    CHECK(raw.size() == 422892u);
    {
        Wsp2Pack bad;
        std::string berr;
        // Truncated header
        CHECK(!load_wsp2_pack_from_bytes(raw.data(), 4u, bad, berr));
        CHECK(!load_wsp2_pack_from_bytes(raw.data(), 128u, bad, berr));
        // Wrong expected SHA-256
        CHECK(!load_wsp2_pack_from_bytes(raw.data(), raw.size(), bad, berr,
                                         "0000000000000000000000000000000000000000000000000000000000000000"));
        // Corrupt 1 byte inside S1 payload (outlier channel 47 at L5)
        std::vector<uint8_t> mutated = raw;
        const size_t data_start = 8u + static_cast<size_t>(hf::nemochonk::wsp2::detail::read_u64_le(raw.data()));
        // s1.layers.5.attention.wo.weight.lora_B starts at offset 159744; channel 47 -> +188
        mutated[data_start + 159744u + 47u * 4u + 3u] = 0x3Fu;
        CHECK(!load_wsp2_pack_from_bytes(mutated.data(), mutated.size(), bad, berr));
        // Corrupt header length past EOF
        std::vector<uint8_t> bad_hdr = raw;
        bad_hdr[0] = 0xFFu; bad_hdr[1] = 0xFFu; bad_hdr[2] = 0x0Fu;
        CHECK(!load_wsp2_pack_from_bytes(bad_hdr.data(), bad_hdr.size(), bad, berr));
    }
}

void test_pro7_brain_contract_and_opcodes() {
    using namespace hf::pro7_brain;
    const std::string cjson =
        read_file_str("/home/hornung/AI/scratch/w106_prefill/pro7_brain_v1/engine_contract_pro7_brain_v1.json");
    CHECK(!cjson.empty());

    // Opcode space checks
    CHECK(kOpcodeTotalCount == 16u);
    CHECK(!is_brain_opcode(8u));
    CHECK(!is_brain_opcode(9u)); // RoLM reserved
    for (uint16_t op = 10u; op <= 15u; ++op) {
        CHECK(is_brain_opcode(op));
        CHECK(is_valid_full_opcode(op));
        CHECK(json_contains_num(cjson, brain_opcode_name(op), std::to_string(op).c_str()));
    }
    CHECK(!is_valid_full_opcode(16u));

    // Contract JSON constant cross-checks
    CHECK(json_contains_num(cjson, "arena_bytes", "16642998272"));
    CHECK(json_contains_num(cjson, "fixed_bytes", "712297677"));
    CHECK(json_contains_num(cjson, "e0_cap_bytes", "6979321856"));
    CHECK(json_contains_num(cjson, "e0_max_tokens", "393216"));
    CHECK(json_contains_num(cjson, "e1_cap_bytes", "16106127360"));
    CHECK(json_contains_num(cjson, "e1_max_tokens", "3000000"));
    CHECK(json_contains_num(cjson, "max_kv_tokens", "6201032"));
    CHECK(json_contains_num(cjson, "hbm2_bytes", "759316480"));
    CHECK(json_contains_num(cjson, "sparse_512_hbm2_bytes", "3145728"));
    CHECK(json_contains_num(cjson, "bytes", "905969664"));
    CHECK(json_contains_num(cjson, "fp16_sync_bytes", "4587520"));
    CHECK(json_contains_num(cjson, "int8_sync_bytes", "2329600"));
    CHECK(json_contains_num(cjson, "pro7_hbm2_bytes", "36741120"));
    CHECK(json_contains_num(cjson, "audio_omni_int8_bytes", "716429066"));
    CHECK(json_contains_num(cjson, "opticpak_bf16_bytes", "3339268160"));
    CHECK(json_contains_num(cjson, "opticpak_int8_bytes", "1729084416"));

    // Verify all 12 ElasticMap sweep points byte-for-byte against contract!
    struct SweepPoint {
        uint64_t ctx;
        ElasticRegime regime;
        uint64_t coproc;
        uint64_t kv;
        uint64_t total;
        uint64_t free_b;
    };
    const std::array<SweepPoint, 12> kExpected = {{
        {0ull,       ElasticRegime::E0DailyBrainFull,   5857102154ull, 0ull,            6569399831ull,  10073598441ull},
        {65536ull,   ElasticRegime::E0DailyBrainFull,   5857102154ull, 0ull,            6569399831ull,  10073598441ull},
        {393216ull,  ElasticRegime::E0DailyBrainFull,   5857102154ull, 0ull,            6569399831ull,  10073598441ull},
        {1000000ull, ElasticRegime::E1LongRepoBalanced, 4203530010ull, 2569040000ull,   7484867687ull,  9158130585ull},
        {2000000ull, ElasticRegime::E1LongRepoBalanced, 4203530010ull, 5138080000ull,   10053907687ull, 6589090585ull},
        {3000000ull, ElasticRegime::E1LongRepoBalanced, 4203530010ull, 7707120000ull,   12622947687ull, 4020050585ull},
        {4000000ull, ElasticRegime::E2UltraLongEvict,   4203530010ull, 10276160000ull,  15191987687ull, 1451010585ull},
        {4500000ull, ElasticRegime::E2UltraLongEvict,   4203530010ull, 11560680000ull,  16476507687ull, 166490585ull},
        {5000000ull, ElasticRegime::E2UltraLongEvict,   1568475930ull, 12845200000ull,  15125973607ull, 1517024665ull},
        {5500000ull, ElasticRegime::E2UltraLongEvict,   1568475930ull, 14129720000ull,  16410493607ull, 232504665ull},
        {6000000ull, ElasticRegime::E2UltraLongEvict,   283644944ull,  15414240000ull,  16410182621ull, 232815651ull},
        {6201032ull, ElasticRegime::E2UltraLongEvict,   0ull,          15930699250ull,  16642996927ull, 1345ull},
    }};
    for (const auto& sp : kExpected) {
        const auto p = plan_elastic_map(sp.ctx);
        CHECK(!p.oom);
        CHECK(p.regime == sp.regime);
        CHECK(p.coproc_bytes == sp.coproc);
        CHECK(p.kv_bytes == sp.kv);
        CHECK(p.total_bytes == sp.total);
        CHECK(p.free_bytes == sp.free_b);
        CHECK(json_contains_num(cjson, "total_bytes", std::to_string(sp.total).c_str()));
        CHECK(json_contains_num(cjson, "free_bytes", std::to_string(sp.free_b).c_str()));
    }
    // Over-capacity must flag OOM fail-closed
    CHECK(plan_elastic_map(6201033ull).oom);

    // Payload validators + fail-closed negatives
    {
        LiveMemKeyScanReq lm{};
        lm.n_cards = 32768u;
        lm.d_key = 256u;
        lm.layer_mask = kLiveMemActiveLayerMask;
        lm.topk_cards = 8u;
        lm.flags = kLiveMemFlagBosStripped;
        sign_brain_desc(lm);
        CHECK(validate_livemem_key_scan(lm));
        // Reject naive d_key=3072
        lm.d_key = 3072u; sign_brain_desc(lm);
        CHECK(!validate_livemem_key_scan(lm));
        // Allow d_key=128
        lm.d_key = 128u; sign_brain_desc(lm);
        CHECK(validate_livemem_key_scan(lm));
        // Reject missing BOS-strip flag
        lm.flags = 0u; sign_brain_desc(lm);
        CHECK(!validate_livemem_key_scan(lm));
    }
    {
        LiveMemSidebandLseReq ls{};
        ls.n_tokens = 16u; ls.total_card_tokens = 390u; ls.layer_qo = 7u;
        ls.flags = kLiveMemFlagBosStripped; ls.eta = 1.0f; ls.n_cards = 3u;
        sign_brain_desc(ls);
        CHECK(validate_livemem_sideband_lse(ls));
        ls.layer_qo = 0u; sign_brain_desc(ls); // Megatron L5 excluded from zeroshot set
        CHECK(!validate_livemem_sideband_lse(ls));
        ls.layer_qo = 7u; ls.n_cards = 4u; sign_brain_desc(ls); // exceeds D6 cap 3
        CHECK(!validate_livemem_sideband_lse(ls));
    }
    {
        ShadowHeadSparse512Req sh{};
        sh.n_rows = 4u; sh.candidate_k = 512u; sh.kl_weight = 8.0f; sh.margin_threshold = 1.25f;
        sign_brain_desc(sh);
        CHECK(validate_shadowhead_sparse512(sh));
        sh.candidate_k = 513u; sign_brain_desc(sh);
        CHECK(!validate_shadowhead_sparse512(sh));
    }
    {
        Ttt20GroundedStepReq tt{};
        tt.source_class = static_cast<uint32_t>(Ttt20SourceClass::UnitTestPass);
        tt.module_mask = kTtt20AllModulesMask; tt.rank = 16u; tt.ring_slot = 0u;
        tt.rho_step = 0.08f; tt.cma32_eps_used = 0.10f;
        sign_brain_desc(tt);
        CHECK(validate_ttt20_grounded_step(tt));
        // Reject ungrounded sources
        tt.source_class = static_cast<uint32_t>(Ttt20SourceClass::SelfGenerated); sign_brain_desc(tt);
        CHECK(!validate_ttt20_grounded_step(tt));
        tt.source_class = static_cast<uint32_t>(Ttt20SourceClass::UnverifiedThink); sign_brain_desc(tt);
        CHECK(!validate_ttt20_grounded_step(tt));
        // Reject rho > 0.08
        tt.source_class = static_cast<uint32_t>(Ttt20SourceClass::CompilerPass);
        tt.rho_step = 0.081f; sign_brain_desc(tt);
        CHECK(!validate_ttt20_grounded_step(tt));
    }
    {
        MultimodalDispatchReq mm{};
        mm.input_bytes = 1024u; mm.modality = static_cast<uint32_t>(MultimodalKind::AudioOmni);
        mm.resolution_px = 0u; mm.precision = static_cast<uint32_t>(MultimodalPrecision::Int8);
        sign_brain_desc(mm);
        CHECK(validate_multimodal_dispatch(mm));
        CHECK(route_multimodal(MultimodalKind::AudioOmni, 0u, MultimodalPrecision::Int8, 0u) == MultimodalTarget::Pro7);
        CHECK(route_multimodal(MultimodalKind::VisionFoveal, 336u, MultimodalPrecision::Fp16, kMmFlagBlocking) == MultimodalTarget::Pro7);
        CHECK(route_multimodal(MultimodalKind::VisionAsyncMultiframe, 756u, MultimodalPrecision::Int8, 0u) == MultimodalTarget::Pro7);
        CHECK(route_multimodal(MultimodalKind::VisionFull756, 756u, MultimodalPrecision::Fp16, kMmFlagBlocking | kMmFlagXtxIdle) == MultimodalTarget::XtxWmma);
    }
    {
        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = 1u; cmd.payload_offset = 0u; cmd.payload_bytes = 64u;
        cmd.opcode = static_cast<uint16_t>(Pro7BrainOpcode::LiveMemKeyScan);
        hf::pro7_sidecar::sign_cmd(cmd);
        CHECK(validate_brain_cmd_envelope(cmd, 4096u));
        // Base opcodes 0..8 rejected by brain envelope validator
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep);
        hf::pro7_sidecar::sign_cmd(cmd);
        CHECK(!validate_brain_cmd_envelope(cmd, 4096u));
        // Unaligned offset rejected
        cmd.opcode = static_cast<uint16_t>(Pro7BrainOpcode::MultimodalDispatch);
        cmd.payload_offset = 32u;
        hf::pro7_sidecar::sign_cmd(cmd);
        CHECK(!validate_brain_cmd_envelope(cmd, 4096u));
    }
}

void test_memcards3_contract_and_nmmc3_validator() {
    using namespace hf::pro7_brain;
    const std::string mjson =
        read_file_str("/home/hornung/AI/scratch/w106_prefill/memcards3_v1/engine_contract_memcards3_v1.json");
    const std::string cat =
        read_file_str("/home/hornung/AI/scratch/w106_prefill/memcards3_v1/memcards3_450_catalog.json");
    CHECK(!mjson.empty() && !cat.empty());

    // Exact cross-checks against engine_contract_memcards3_v1.json
    CHECK(json_contains_num(mjson, "total_tokens_bos_stripped", "34848"));
    CHECK(json_contains_num(mjson, "total_tokens_with_bos", "35298"));
    CHECK(json_contains_num(mjson, "bos_strip_tokens_saved", "450"));
    CHECK(json_contains_num(mjson, "max_tokens", "141"));
    CHECK(json_contains_num(mjson, "min_tokens", "23"));
    CHECK(json_contains_num(mjson, "bytes", "86980608"));
    CHECK(json_contains_num(mjson, "mib", "82.9512"));
    CHECK(json_contains_num(mjson, "bytes", "66908160"));
    CHECK(json_contains_num(mjson, "bytes", "77501952"));
    CHECK(json_contains_num(mjson, "bytes", "71368704"));
    CHECK(json_contains_num(mjson, "bytes", "178421760"));
    CHECK(json_contains_num(mjson, "bytes", "214106112"));
    CHECK(json_contains_num(mjson, "max_active_cards", "3"));
    CHECK(json_contains_num(mjson, "max_k_card_quota", "768"));
    CHECK(json_contains_num(cat, "total_cards", "450"));

    // Verify exact 82.9512 MiB rounding and Pro VII displacement math
    const double mib = static_cast<double>(kMcard3TotalPayloadBytes) / (1024.0 * 1024.0);
    CHECK(std::abs(mib - 82.951171875) < 1e-12);
    CHECK(nmmc3_displaced_pro7_tokens(kMcard3TotalPayloadBytes + kNmmc3DescTable450Bytes, kKvFullBytesPerTokX100) == 33869ull);
    CHECK(nmmc3_displaced_pro7_tokens(kMcard3TotalPayloadBytes, kKvFullBytesPerTokX100) == 33858ull);

    // Build a synthetic valid NMMC3V01 binary pack (3 cards, sorted hashes) and certify
    const uint32_t n_cards = 3u;
    const std::array<uint16_t, 3> lens = {23u, 78u, 141u};
    const uint32_t total_tok = 23u + 78u + 141u;
    const size_t kv_b = size_t{total_tok} * kMcard3DsaLayers * kMcard3K4V2BytesPerTokLayer;
    const size_t idx_b = size_t{total_tok} * kMcard3DsaLayers * kMcard3IdxInt4BytesPerTokLayer;
    const size_t total_b = kNmmc3HeaderBytes + n_cards * kNmmc3DescBytes + kv_b + idx_b;
    std::vector<uint8_t> pack(total_b, 0u);
    // Pattern payload bytes
    for (size_t i = 0; i < kv_b + idx_b; ++i) {
        pack[kNmmc3HeaderBytes + n_cards * kNmmc3DescBytes + i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }
    uint32_t off_tok = 0u;
    for (uint32_t i = 0; i < n_cards; ++i) {
        Nmmc3CardDesc d{};
        d.card_id_hash64 = 0x1000ull + i * 0x100ull;
        d.tok_offset = off_tok;
        d.tok_len = lens[i];
        d.pinned_hot = (i == 0u) ? 1u : 0u;
        d.flags = kNmmc3CardFlagBosStripped | kNmmc3CardFlagValid;
        d.beta_topk = -1.25f;
        d.default_eta = 1.0f;
        d.content_sha256_prefix64 = 0xCAFE0000ull + i;
        d.authority = 0.96f;
        d.confidence = 0.98f;
        d.source_store_id = i;
        std::memcpy(pack.data() + kNmmc3HeaderBytes + i * kNmmc3DescBytes, &d, kNmmc3DescBytes);
        off_tok += lens[i];
    }
    Nmmc3Header h{};
    h.flags = kNmmc3FlagBosStripped | kNmmc3FlagEdenK4V2 | kNmmc3FlagInt4Idx;
    h.num_cards = n_cards;
    h.total_tokens = total_tok;
    h.kv_payload_bytes = kv_b;
    h.idx_payload_bytes = idx_b;
    h.eden_seed = kMcard3EdenSeed;
    h.dsa_layers = kMcard3DsaLayers;
    h.kv_bytes_per_tok_layer = static_cast<uint32_t>(kMcard3K4V2BytesPerTokLayer);
    h.idx_bytes_per_tok_layer = static_cast<uint32_t>(kMcard3IdxInt4BytesPerTokLayer);
    h.max_card_tokens = kMcard3MaxCardTokens;
    seal_nmmc3_header(h, pack.data() + kNmmc3HeaderBytes + n_cards * kNmmc3DescBytes, kv_b + idx_b);
    std::memcpy(pack.data(), &h, kNmmc3HeaderBytes);

    Nmmc3ValidationReport rep;
    const bool valid = validate_nmmc3_pack(pack.data(), pack.size(), rep);
    if (!valid) std::fprintf(stderr, "nmmc3 error: %s\n", rep.error.c_str());
    CHECK(valid);
    CHECK(rep.num_cards == 3u);
    CHECK(rep.total_tokens == total_tok);
    CHECK(rep.pinned_hot_count == 1u);
    CHECK(rep.total_bytes == total_b);

    Nmmc3CardDesc found_card{};
    CHECK(nmmc3_lookup_card(pack.data() + rep.desc_table_offset, rep.num_cards, 0x1100ull, found_card));
    CHECK(found_card.tok_offset == 23u && found_card.tok_len == 78u);
    CHECK(!nmmc3_lookup_card(pack.data() + rep.desc_table_offset, rep.num_cards, 0x9999ull, found_card));

    // Negative: corrupt 1 payload byte -> fail closed
    auto bad = pack;
    bad.back() ^= 0x01u;
    Nmmc3ValidationReport brep;
    CHECK(!validate_nmmc3_pack(bad.data(), bad.size(), brep));

    // Negative: unsorted descriptor hashes -> fail closed
    auto bad_sort = pack;
    std::swap_ranges(bad_sort.begin() + kNmmc3HeaderBytes,
                     bad_sort.begin() + kNmmc3HeaderBytes + kNmmc3DescBytes,
                     bad_sort.begin() + kNmmc3HeaderBytes + kNmmc3DescBytes);
    CHECK(!validate_nmmc3_pack(bad_sort.data(), bad_sort.size(), brep));

    // Negative: bad magic -> fail closed
    auto bad_magic = pack;
    bad_magic[0] = 'X';
    CHECK(!validate_nmmc3_pack(bad_magic.data(), bad_magic.size(), brep));

    // Negative: non-zero reserved byte -> fail closed
    auto bad_res = pack;
    bad_res[200] = 1u;
    CHECK(!validate_nmmc3_pack(bad_res.data(), bad_res.size(), brep));

    // Negative: pinned tekken_sha256 / params_sha256 mismatch -> fail closed
    std::array<uint8_t, 32> zero_sha{};
    std::array<uint8_t, 32> diff_sha{};
    diff_sha[0] = 0xABu;
    CHECK(validate_nmmc3_pack(pack.data(), pack.size(), brep, &zero_sha, &zero_sha));
    CHECK(!validate_nmmc3_pack(pack.data(), pack.size(), brep, &diff_sha, &zero_sha));
    CHECK(!validate_nmmc3_pack(pack.data(), pack.size(), brep, &zero_sha, &diff_sha));
}

} // namespace

int main() {
    test_settings_registry();
    test_wsp2_real_pack();
    test_pro7_brain_contract_and_opcodes();
    test_memcards3_contract_and_nmmc3_validator();

    std::printf("w108_k_tests passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
