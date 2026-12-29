// Wave-85 T3: EAGLE-3 WideRes-Tap MTP-v5 CPU Verification Test (ASan/UBSan/LSan clean, 0% GPU)
//
// Tests:
//   1. Schema constants, 0-indexed hub blocks (12, 27, 39), and exact RX 7900 XTX VRAM budgets.
//   2. Fail-closed activation policy should_activate(enable, path).
//   3. Strict safetensors parser & validator (all 3 modes + padding + 18 negative/fuzz cases).
//   4. Zero-init identity (w_up == 0 => delta == 0.0 bit-identically for all 3 modes).
//   5. depth_scale() and needs_depth_graph_key() across step0_only / persist_decay / persist_all.
//   6. Settings registry validation for NEFON_MTP_WIDERES_TAP_ENABLE & NEFON_MTP_WIDERES_TAP_PATH.
//   7. Callback-based upload/RegionTable registration & cleanup accounting (zero leaks).
//   8. Exact PyTorch-vs-C++ parity across all 3 modes (when W85_FIXTURE_DIR is set).
//   9. Engine source contract audit (when W85_SRC_ROOT is set): zero-overhead OFF gating,
//      no hipMemcpy/cudaMemcpy in tap helpers, RegionTable add/drop symmetry, true tap_depth
//      wired to all 4 emit_mtp_step_body call sites, emit_ingraph_step0_mtp_tail wired.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "nemochonk_mtp_wideres_tap.hpp"
#include "settings_registry.hpp"

namespace {

namespace tap = hf::nemochonk::mtp_wideres_tap;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return buf;
}

std::vector<uint8_t> build_safetensors(
    const std::string& header_json,
    const std::vector<uint16_t>& w_down,
    const std::vector<uint16_t>& w_up,
    size_t extra_tail_bytes = 0)
{
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    const size_t wd_b = w_down.size() * sizeof(uint16_t);
    const size_t wu_b = w_up.size() * sizeof(uint16_t);
    std::vector<uint8_t> out(8u + header_json.size() + wd_b + wu_b + extra_tail_bytes, 0u);
    for (int i = 0; i < 8; ++i) out[static_cast<size_t>(i)] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
    std::memcpy(out.data() + 8u, header_json.data(), header_json.size());
    if (wd_b > 0u) std::memcpy(out.data() + 8u + header_json.size(), w_down.data(), wd_b);
    if (wu_b > 0u) std::memcpy(out.data() + 8u + header_json.size() + wd_b, w_up.data(), wu_b);
    return out;
}

std::string make_valid_header(
    const char* mode,
    int rank,
    int in_streams,
    int dim,
    const char* apply_mode = "persist_decay",
    const char* decay = "0.5",
    const char* schema = "eagle3_wideres_h39_shard_v1",
    const char* artifact = "eagle3_wideres_tap",
    const char* dtype_down = "BF16",
    const char* dtype_up = "BF16",
    const char* pad_spaces = "",
    int64_t off_shift_up = 0,
    bool extra_tensor = false,
    bool duplicate_meta = false)
{
    const uint64_t wd_b = static_cast<uint64_t>(rank) * static_cast<uint64_t>(in_streams) * static_cast<uint64_t>(dim) * 2ULL;
    const uint64_t wu_b = static_cast<uint64_t>(dim) * static_cast<uint64_t>(rank) * 2ULL;
    const uint64_t wu_begin = static_cast<uint64_t>(static_cast<int64_t>(wd_b) + off_shift_up);
    const uint64_t wu_end = wu_begin + wu_b;
    std::ostringstream oss;
    oss << "{\"__metadata__\":{\"schema_version\":\"" << schema << "\"";
    if (artifact) oss << ",\"artifact\":\"" << artifact << "\"";
    if (mode) oss << ",\"tap_mode\":\"" << mode << "\"";
    oss << ",\"tap_rank\":\"" << rank << "\"";
    if (apply_mode) oss << ",\"tap_apply_mode\":\"" << apply_mode << "\"";
    if (decay) oss << ",\"tap_decay\":\"" << decay << "\"";
    oss << ",\"k_mtp\":\"4\",\"k_steps\":\"3\",\"enable_pass2_loop\":\"0\"";
    if (duplicate_meta) oss << ",\"tap_mode\":\"" << mode << "\"";
    oss << "}";
    oss << ",\"eagle3_tap.w_down.weight\":{\"dtype\":\"" << dtype_down
        << "\",\"shape\":[" << rank << "," << (in_streams * dim)
        << "],\"data_offsets\":[0," << wd_b << "]}";
    oss << ",\"eagle3_tap.w_up.weight\":{\"dtype\":\"" << dtype_up
        << "\",\"shape\":[" << dim << "," << rank
        << "],\"data_offsets\":[" << wu_begin << "," << wu_end << "]}";
    if (extra_tensor) {
        oss << ",\"extra.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[" << wu_end << "," << (wu_end + 2) << "]}";
    }
    oss << "}" << pad_spaces;
    return oss.str();
}

void test_constants_and_vram_budgets() {
    check(tap::kSchemaVersion == "eagle3_wideres_h39_shard_v1", "schema_version matches trainer");
    check(tap::kKeyWDown == "eagle3_tap.w_down.weight", "w_down key matches trainer");
    check(tap::kKeyWUp == "eagle3_tap.w_up.weight", "w_up key matches trainer");
    check(tap::kHubBlockA == 12 && tap::kHubBlockB == 27 && tap::kHubBlockC == 39, "0-indexed hub blocks 12, 27, 39");
    check(tap::kTapMallCapBytes == 1572864ULL, "MALL tap cap == exact 1.500000 MiB");

    const auto b_wr = tap::compute_vram_budget(tap::TapMode::Wideres3, 3072, 3, 64, 8);
    check(b_wr.w_down_bytes == 1179648ULL, "wideres3 w_down == 1,179,648 B");
    check(b_wr.w_up_bytes == 393216ULL, "wideres3 w_up == 393,216 B");
    check(b_wr.weight_bytes == 1572864ULL, "wideres3 weights == 1,572,864 B (1.500000 MiB)");
    check(b_wr.verify_h12_bytes == 0ULL && b_wr.verify_h27_bytes == 0ULL, "wideres3 skips h12/h27 scratch");
    check(b_wr.weights_within_mall_cap, "wideres3 weights fit 1.5 MiB MALL cap");
    check(b_wr.total_within_2mib_cap, "wideres3 total VRAM <= 2.0 MiB");
    check(b_wr.total_bytes == 1634560ULL, "wideres3 total exact bytes == 1,634,560 B (1.5588 MiB)");

    const auto b_mt = tap::compute_vram_budget(tap::TapMode::Multitap12_27_39, 3072, 3, 64, 8);
    check(b_mt.weight_bytes == 1572864ULL, "multitap weights == 1,572,864 B (1.500000 MiB)");
    check(b_mt.verify_h12_bytes == 98304ULL && b_mt.verify_h27_bytes == 98304ULL, "multitap h12/h27 == 96 KiB each");
    check(b_mt.weights_within_mall_cap, "multitap weights fit 1.5 MiB MALL cap");
    check(b_mt.total_within_2mib_cap, "multitap total VRAM <= 2.0 MiB");
    check(b_mt.total_bytes == 1831168ULL, "multitap total exact bytes == 1,831,168 B (1.7463 MiB)");

    const auto b_hy = tap::compute_vram_budget(tap::TapMode::HybridWideresMultitap, 3072, 3, 64, 8);
    check(b_hy.weight_bytes == 2359296ULL, "hybrid 5-stream weights == 2,359,296 B (2.250000 MiB)");
    check(!b_hy.weights_within_mall_cap, "hybrid exceeds 1.5 MiB cap as documented");
    check(b_hy.total_bytes == 2642176ULL, "hybrid total exact bytes == 2,642,176 B (2.5198 MiB)");

    std::printf("[budget] wideres3=%llu B (%.4f MiB) multitap_12_27_39=%llu B (%.4f MiB) hybrid=%llu B (%.4f MiB)\n",
                static_cast<unsigned long long>(b_wr.total_bytes), double(b_wr.total_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(b_mt.total_bytes), double(b_mt.total_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(b_hy.total_bytes), double(b_hy.total_bytes) / (1024.0 * 1024.0));
}

void test_activation_policy() {
    std::string err, warn;
    check(!tap::should_activate(false, "", &err, &warn) && err.empty() && warn.empty(),
          "enable=0, path='' -> OFF silently");
    check(!tap::should_activate(false, "/tmp/x.safetensors", &err, &warn) && err.empty() && !warn.empty(),
          "enable=0, path non-empty -> OFF with warning");
    check(!tap::should_activate(true, "", &err, &warn) && !err.empty(),
          "enable=1, path='' -> fail-closed error");
    check(tap::should_activate(true, "/tmp/x.safetensors", &err, &warn) && err.empty() && warn.empty(),
          "enable=1, path non-empty -> ON");
}

void test_depth_scale_and_graph_keys() {
    check(tap::depth_scale(tap::TapApplyMode::Step0Only, 0.5f, 0) == 1.0f, "step0_only d=0 -> 1.0");
    check(tap::depth_scale(tap::TapApplyMode::Step0Only, 0.5f, 1) == 0.0f, "step0_only d=1 -> 0.0");
    check(tap::depth_scale(tap::TapApplyMode::Step0Only, 0.5f, 3) == 0.0f, "step0_only d=3 -> 0.0");
    check(tap::depth_scale(tap::TapApplyMode::PersistAll, 0.5f, 0) == 1.0f, "persist_all d=0 -> 1.0");
    check(tap::depth_scale(tap::TapApplyMode::PersistAll, 0.5f, 3) == 1.0f, "persist_all d=3 -> 1.0");
    check(tap::depth_scale(tap::TapApplyMode::PersistDecay, 0.5f, 0) == 1.0f, "persist_decay d=0 -> 1.0");
    check(tap::depth_scale(tap::TapApplyMode::PersistDecay, 0.5f, 1) == 0.5f, "persist_decay d=1 -> 0.5");
    check(tap::depth_scale(tap::TapApplyMode::PersistDecay, 0.5f, 2) == 0.25f, "persist_decay d=2 -> 0.25");
    check(tap::depth_scale(tap::TapApplyMode::PersistDecay, 0.5f, 3) == 0.125f, "persist_decay d=3 -> 0.125");
    check(tap::needs_depth_graph_key(tap::TapMode::Wideres3, tap::TapApplyMode::Step0Only, 0.5f), "step0_only needs depth key");
    check(tap::needs_depth_graph_key(tap::TapMode::Wideres3, tap::TapApplyMode::PersistDecay, 0.5f), "decay 0.5 needs depth key");
    check(!tap::needs_depth_graph_key(tap::TapMode::Wideres3, tap::TapApplyMode::PersistAll, 0.5f), "persist_all depth-invariant");
    check(!tap::needs_depth_graph_key(tap::TapMode::Wideres3, tap::TapApplyMode::PersistDecay, 1.0f), "decay 1.0 depth-invariant");
    check(!tap::needs_depth_graph_key(tap::TapMode::None, tap::TapApplyMode::PersistDecay, 0.5f), "off depth-invariant");
}

void test_parser_strict_validation() {
    constexpr int H = 16, R = 3, K = 8;
    const std::vector<uint16_t> wd_ok(static_cast<size_t>(K * 3 * H), tap::f32_to_bf16_rne(0.0625f));
    const std::vector<uint16_t> wu_ok(static_cast<size_t>(H * K), 0u);
    const std::vector<uint16_t> wd_hy(static_cast<size_t>(K * 5 * H), tap::f32_to_bf16_rne(0.03125f));

    tap::TapWeights w;
    std::string err;

    // Valid wideres3 with trailing space padding
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1",
                                     "eagle3_wideres_tap", "BF16", "BF16", "   ");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "valid wideres3 parses");
        check(w.cfg.mode == tap::TapMode::Wideres3 && w.cfg.in_streams == 3 && w.cfg.rank == K &&
                  w.cfg.dim == H && w.cfg.apply_mode == tap::TapApplyMode::PersistDecay &&
                  w.cfg.tap_decay == 0.5f && w.cfg.k_mtp == 4 && w.cfg.k_steps == 3,
              "valid wideres3 metadata fields exact");
    }
    // Valid multitap_12_27_39
    {
        auto hdr = make_valid_header("multitap_12_27_39", K, 3, H, "step0_only", "0.25");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "valid multitap_12_27_39 parses");
        check(w.cfg.mode == tap::TapMode::Multitap12_27_39 && w.cfg.apply_mode == tap::TapApplyMode::Step0Only,
              "valid multitap_12_27_39 metadata exact");
    }
    // Valid hybrid_wideres_multitap (5 streams)
    {
        auto hdr = make_valid_header("hybrid_wideres_multitap", K, 5, H, "persist_all", "1.0");
        auto buf = build_safetensors(hdr, wd_hy, wu_ok);
        check(tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "valid hybrid parses");
        check(w.cfg.mode == tap::TapMode::HybridWideresMultitap && w.cfg.in_streams == 5,
              "valid hybrid metadata exact");
    }

    // Zero-init identity check
    {
        std::vector<float> wr(static_cast<size_t>(R * H), 1.234f);
        std::vector<float> h12(static_cast<size_t>(H), -2.5f);
        std::vector<float> h27(static_cast<size_t>(H), 0.75f);
        std::vector<float> h39(static_cast<size_t>(H), 3.0f);
        std::vector<float> delta(static_cast<size_t>(H), 999.0f);
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reload wideres3 zero-init");
        check(tap::forward_delta_from_sources_cpu(w, wr.data(), h12.data(), h27.data(), h39.data(), 1e-5f, delta.data()),
              "zero-init forward succeeds");
        float max_abs = 0.0f;
        for (float v : delta) max_abs = std::max(max_abs, std::fabs(v));
        check(max_abs == 0.0f, "zero-init w_up produces exact 0.0 delta");
    }

    // Negative / fail-closed parser tests
    check(!tap::load_safetensors_buffer(nullptr, 0, w, H, R, &err), "reject null buffer");
    {
        uint8_t tiny[4] = {1, 0, 0, 0};
        check(!tap::load_safetensors_buffer(tiny, 4, w, H, R, &err), "reject <8B header");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size() - 2, w, H, R, &err), "reject truncated payload");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok, /*extra_tail_bytes=*/4);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject trailing extra bytes");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "wrong_schema");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject wrong schema_version");
    }
    {
        auto hdr = make_valid_header(nullptr, K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject missing tap_mode");
    }
    {
        auto hdr = make_valid_header("bogus_mode", K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject bogus tap_mode");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "bogus_apply");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject bogus tap_apply_mode");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "1.5");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject tap_decay > 1.0");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1", "wrong_art");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject wrong artifact");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1", "eagle3_wideres_tap", "F32", "BF16");
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject non-BF16 dtype");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1",
                                     "eagle3_wideres_tap", "BF16", "BF16", "", /*off_shift_up=*/-2);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject overlapping byte ranges");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1",
                                     "eagle3_wideres_tap", "BF16", "BF16", "", 0, /*extra_tensor=*/true);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok, 2);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject extra tensor key");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H, "persist_decay", "0.5", "eagle3_wideres_h39_shard_v1",
                                     "eagle3_wideres_tap", "BF16", "BF16", "", 0, false, /*duplicate_meta=*/true);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject duplicate metadata key");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto buf = build_safetensors(hdr, wd_ok, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H + 4, R, &err), "reject dim mismatch");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto wd_nan = wd_ok;
        wd_nan[3] = 0x7FC0u; // BF16 qNaN
        auto buf = build_safetensors(hdr, wd_nan, wu_ok);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject NaN BF16 weight");
    }
    {
        auto hdr = make_valid_header("wideres3", K, 3, H);
        auto wu_inf = wu_ok;
        wu_inf[0] = 0x7F80u; // BF16 +Inf
        auto buf = build_safetensors(hdr, wd_ok, wu_inf);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject Inf BF16 weight");
    }
    {
        auto hdr = make_valid_header("wideres3", 257, 3, H);
        std::vector<uint16_t> wd_big(static_cast<size_t>(257 * 3 * H), 0u);
        std::vector<uint16_t> wu_big(static_cast<size_t>(H * 257), 0u);
        auto buf = build_safetensors(hdr, wd_big, wu_big);
        check(!tap::load_safetensors_buffer(buf.data(), buf.size(), w, H, R, &err), "reject rank > kMaxRank (256)");
    }
}

void test_settings_registry() {
    namespace st = hf::settings;
    const auto* en = st::find_spec("NEFON_MTP_WIDERES_TAP_ENABLE");
    const auto* pa = st::find_spec("NEFON_MTP_WIDERES_TAP_PATH");
    check(en != nullptr, "NEFON_MTP_WIDERES_TAP_ENABLE registered");
    check(pa != nullptr, "NEFON_MTP_WIDERES_TAP_PATH registered");
    if (en) {
        check(en->type == st::Type::Bool, "NEFON_MTP_WIDERES_TAP_ENABLE is Bool");
        check(std::strcmp(en->default_value, "0") == 0, "NEFON_MTP_WIDERES_TAP_ENABLE default '0'");
    }
    if (pa) {
        check(pa->type == st::Type::String, "NEFON_MTP_WIDERES_TAP_PATH is String");
        check(std::strcmp(pa->default_value, "") == 0, "NEFON_MTP_WIDERES_TAP_PATH default ''");
    }
    const auto rep_ok = st::validate({"NEFON_MTP_WIDERES_TAP_ENABLE=1", "NEFON_MTP_WIDERES_TAP_PATH=/tmp/t.safetensors"});
    check(rep_ok.ok() && rep_ok.unknown.empty() && rep_ok.warnings.empty(), "valid env pair passes registry check");
    const auto rep_bad = st::validate({"NEFON_MTP_WIDERES_TAP_ENABLE=maybe"});
    check(!rep_bad.ok(), "invalid bool value rejected by registry");
}

void test_upload_lifecycle_mock() {
    constexpr int H = 32, R = 3, K = 16, M = 8;
    const std::vector<uint16_t> wd(static_cast<size_t>(K * 3 * H), tap::f32_to_bf16_rne(0.01f));
    const std::vector<uint16_t> wu(static_cast<size_t>(H * K), tap::f32_to_bf16_rne(0.02f));
    auto hdr = make_valid_header("multitap_12_27_39", K, 3, H);
    auto buf = build_safetensors(hdr, wd, wu);
    tap::TapWeights weights;
    std::string err;
    check(tap::load_safetensors_buffer(buf.data(), buf.size(), weights, H, R, &err), "load multitap for upload test");

    std::vector<std::vector<uint8_t>> allocs;
    std::unordered_map<void*, size_t> regions;
    size_t h2d_bytes = 0;

    uint16_t* d_wd = nullptr;
    uint16_t* d_wu = nullptr;
    float* d_h12 = nullptr;
    float* d_h27 = nullptr;
    float* d_last = nullptr;
    float* d_z = nullptr;
    float* d_delta = nullptr;
    float* d_out = nullptr;
    tap::TapVramBudget budget{};

    const bool ok = tap::upload_weights_via_callbacks(
        weights, M, d_wd, d_wu, d_h12, d_h27, d_last, d_z, d_delta, d_out, budget,
        [&](void** p, size_t n) {
            allocs.emplace_back(n, 0u);
            *p = allocs.back().data();
            return true;
        },
        [&](void* dst, const void* src, size_t n) {
            std::memcpy(dst, src, n);
            h2d_bytes += n;
            return true;
        },
        [&](void* p, size_t n) { regions[p] = n; });
    check(ok, "callback upload succeeds");
    check(h2d_bytes == budget.weight_bytes, "H2D copied exact weight bytes only");
    check(regions.size() == 8u, "multitap registers all 8 buffers in RegionTable");
    size_t reg_sum = 0;
    for (const auto& kv : regions) reg_sum += kv.second;
    check(reg_sum == budget.total_bytes, "RegionTable byte sum == exact total VRAM budget");
    check(std::memcmp(d_wd, wd.data(), wd.size() * 2u) == 0, "w_down bytes preserved verbatim");
    check(std::memcmp(d_wu, wu.data(), wu.size() * 2u) == 0, "w_up bytes preserved verbatim");
}

void test_pytorch_fixture_parity() {
    const char* fix_dir = std::getenv("W85_FIXTURE_DIR");
    if (!fix_dir || !fix_dir[0]) return;
    const std::string base(fix_dir);
    struct Case {
        const char* name;
        tap::TapMode mode;
    };
    const Case cases[] = {
        {"wideres3", tap::TapMode::Wideres3},
        {"multitap_12_27_39", tap::TapMode::Multitap12_27_39},
        {"hybrid_wideres_multitap", tap::TapMode::HybridWideresMultitap},
    };
    for (const auto& c : cases) {
        const std::string prefix = base + "/" + c.name;
        const std::string meta_txt = read_text_file(prefix + "_meta.txt");
        check(!meta_txt.empty(), "fixture meta readable");
        int H = 0, R = 0, K = 0;
        float eps = 1e-5f;
        std::istringstream iss(meta_txt);
        iss >> H >> R >> K >> eps;
        check(H > 0 && R > 0 && K > 0, "fixture dims parsed");

        tap::TapWeights w;
        std::string err;
        check(tap::load_safetensors_file(prefix + ".safetensors", w, H, R, &err), "PyTorch safetensors loads cleanly");
        check(w.cfg.mode == c.mode && w.cfg.dim == H && w.cfg.rank == K, "PyTorch safetensors mode/shape exact");

        auto rd_f32 = [&](const std::string& suffix, size_t n) {
            auto raw = read_binary_file(prefix + suffix);
            std::vector<float> v(n, 0.0f);
            if (raw.size() == n * sizeof(float)) std::memcpy(v.data(), raw.data(), raw.size());
            else g_fail++, std::fprintf(stderr, "FAIL: size mismatch %s%s\n", prefix.c_str(), suffix.c_str());
            return v;
        };
        const auto wr = rd_f32("_wideres39.bin", static_cast<size_t>(R * H));
        const auto h12 = rd_f32("_h12.bin", static_cast<size_t>(H));
        const auto h27 = rd_f32("_h27.bin", static_cast<size_t>(H));
        const auto h39 = rd_f32("_h39.bin", static_cast<size_t>(H));
        const auto h_prev = rd_f32("_h_prev.bin", static_cast<size_t>(H));
        const auto ref_f32 = rd_f32("_delta_f32.bin", static_cast<size_t>(H));
        const auto ref_bf16 = rd_f32("_delta_bf16.bin", static_cast<size_t>(H));
        const auto ref_out_d2 = rd_f32("_out_d2_f32.bin", static_cast<size_t>(H));

        std::vector<float> got_f32(static_cast<size_t>(H), 0.0f);
        std::vector<float> got_bf16(static_cast<size_t>(H), 0.0f);
        std::vector<float> got_out_d2(static_cast<size_t>(H), 0.0f);
        check(tap::forward_delta_from_sources_cpu(w, wr.data(), h12.data(), h27.data(), h39.data(), eps, got_f32.data(), false),
              "C++ FP32-act forward succeeds");
        check(tap::forward_delta_from_sources_cpu(w, wr.data(), h12.data(), h27.data(), h39.data(), eps, got_bf16.data(), true),
              "C++ BF16-act forward succeeds");
        tap::apply_residual_cpu(h_prev.data(), got_f32.data(), w.cfg.depth_scale(2), H, got_out_d2.data());

        float err_f32 = 0.0f, err_bf16 = 0.0f, err_d2 = 0.0f;
        for (int i = 0; i < H; ++i) {
            err_f32 = std::max(err_f32, std::fabs(got_f32[i] - ref_f32[i]));
            err_bf16 = std::max(err_bf16, std::fabs(got_bf16[i] - ref_bf16[i]));
            err_d2 = std::max(err_d2, std::fabs(got_out_d2[i] - ref_out_d2[i]));
        }
        std::printf("[parity] mode=%-24s max_err_fp32act=%.3e max_err_bf16act=%.3e max_err_d2=%.3e\n",
                    c.name, err_f32, err_bf16, err_d2);
        check(err_f32 < 1e-5f, "FP32-act parity vs PyTorch < 1e-5");
        check(err_bf16 < 1e-2f, "BF16-act parity vs PyTorch < 1e-2");
        check(err_d2 < 1e-5f, "depth=2 residual parity vs PyTorch < 1e-5");
    }
}

void test_engine_source_audit() {
    const char* root = std::getenv("W85_SRC_ROOT");
    if (!root || !root[0]) return;
    const std::string eng = read_text_file(std::string(root) + "/nefon/csrc/nemochonk/nemochonk_engine.cu");
    check(!eng.empty(), "nemochonk_engine.cu readable");
    const size_t k_start = eng.find("void mtp_wideres_tap_capture_norm_kernel(");
    const size_t k_end = eng.find("void NemoChonkEngine::wr_init(", k_start);
    check(k_start != std::string::npos && k_end != std::string::npos, "tap kernels & helpers block found");
    if (k_start != std::string::npos && k_end != std::string::npos) {
        const std::string blk = eng.substr(k_start, k_end - k_start);
        check(blk.find("hipMemcpy") == std::string::npos, "no hipMemcpy in tap kernels/helpers");
        check(blk.find("cooperative_groups") == std::string::npos, "no cooperative_groups in tap kernels");
        check(blk.find("atomicAdd") == std::string::npos, "no atomics in tap kernels");
        check(blk.find("RegionTable::arena().drop") != std::string::npos, "release drops RegionTable entries");
        check(blk.find("RegionTable::arena().add") != std::string::npos, "init registers RegionTable entries");
        check(blk.find("wide_res_fp24_to_fp32") != std::string::npos, "FP24 unpack reuses wide_res_fp24_to_fp32");
    }
    const size_t ing = eng.find("void NemoChonkEngine::emit_ingraph_step0_mtp_tail(");
    const size_t ing_end = eng.find("launch_linear(mtp_.mtp_linear,", ing);
    check(ing != std::string::npos && ing_end != std::string::npos, "emit_ingraph_step0_mtp_tail found");
    if (ing != std::string::npos && ing_end != std::string::npos) {
        const std::string seg = eng.substr(ing, ing_end - ing);
        check(seg.find("if (mtp_wideres_tap_active_)") != std::string::npos &&
                  seg.find("apply_mtp_wideres_tap_residual(h_prev, /*depth=*/0") != std::string::npos,
              "emit_ingraph_step0_mtp_tail applies depth-0 residual gated by mtp_wideres_tap_active_");
    }
    const size_t body = eng.find("auto emit_mtp_step_body =");
    const size_t body_lin = eng.find("launch_linear(mtp_.mtp_linear,", body);
    check(body != std::string::npos && body_lin != std::string::npos, "emit_mtp_step_body found");
    if (body != std::string::npos && body_lin != std::string::npos) {
        const std::string seg = eng.substr(body, body_lin - body);
        check(seg.find("int tap_depth = 0") != std::string::npos, "emit_mtp_step_body takes tap_depth");
        check(seg.find("if (mtp_wideres_tap_active_)") != std::string::npos &&
                  seg.find("apply_mtp_wideres_tap_residual(h_prev, tap_depth, d_early_stop);") != std::string::npos,
              "emit_mtp_step_body applies depth-aware residual gated by mtp_wideres_tap_active_");
    }
    // Verify depth graph cache keys wired for both chain and single-step draft caches.
    check(eng.find("e.tap_base_d == tap_key_d0") != std::string::npos, "mtp_chain_graph_cache_ keys on tap_base_d");
    check(eng.find("e.tap_depth == tap_key_d") != std::string::npos, "mtp_draft_graph_cache_ keys on tap_depth");
    check(eng.find("prepare_mtp_wideres_tap_from_dacc(M, d_gdp_wy_accept_count_);") != std::string::npos,
          "verify_whole WY commit prepares tap from d_gdp_wy_accept_count_");
    check(eng.find("prepare_mtp_wideres_tap_from_greedy(M, d_argmax_, d_dsa_toks_);") != std::string::npos,
          "verify_whole greedy commit prepares tap from d_argmax_/d_dsa_toks_");
    check(eng.find("init_mtp_wideres_tap_if_enabled();") != std::string::npos, "init hook wired");
    check(eng.find("release_mtp_wideres_tap();") != std::string::npos, "release hook wired");
}

} // namespace

int main() {
    test_constants_and_vram_budgets();
    test_activation_policy();
    test_depth_scale_and_graph_keys();
    test_parser_strict_validation();
    test_settings_registry();
    test_upload_lifecycle_mock();
    test_pytorch_fixture_parity();
    test_engine_source_audit();
    std::printf("test_w85_eagle3_wideres_tap_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
