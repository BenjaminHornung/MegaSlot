// ============================================================================
// W4-1: Standalone C++20 CPU + ASan/UBSan Test Suite
//       DeltaSeamService (NMDSEAM1) & Isolated .mcard K_card Heap (0% GPU!)
// ============================================================================

#include "nemochonk_deltaseam_service.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace ds = hf::nemochonk::deltaseam;
namespace svc = hf::nemochonk::deltaseam_service;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n",                      \
                         __FILE__, __LINE__, ##__VA_ARGS__);                     \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

static std::array<int32_t, ds::kAnchor16Tokens> make_anchor16(int32_t seed = 100) {
    std::array<int32_t, ds::kAnchor16Tokens> a{};
    for (size_t i = 0; i < ds::kAnchor16Tokens; ++i) {
        a[i] = seed + static_cast<int32_t>(i);
    }
    return a;
}

static nlohmann::json anchor16_json(const std::array<int32_t, ds::kAnchor16Tokens>& a) {
    nlohmann::json j = nlohmann::json::array();
    for (int32_t tok : a) j.push_back(tok);
    return j;
}

// Builds a valid strict-Core-v6 NMDSEAM1 binary container (block_tokens=1 -> 2,592 B total!).
static std::vector<uint8_t> build_valid_nmdseam_bytes(
    uint64_t model_fp,
    uint64_t anchor16_hash,
    uint32_t block_tokens = 1u,
    uint32_t seam_w = 32u)
{
    ds::DeltaSeamBlockHeader hdr{};
    hdr.model_fingerprint = model_fp;
    hdr.anchor16_hash = anchor16_hash;
    hdr.block_tokens = block_tokens;
    hdr.seam_w = seam_w;
    hdr.dsa_layers = ds::kCoreV6TotalDsaLayers; // 9
    hdr.gdp_layers = ds::kCoreV6GdpLayers;      // 32
    hdr.idx_format = static_cast<uint32_t>(ds::IdxBlockFormat::WBalsa_38B_Backbone8);
    hdr.flags = ds::kFlagAnchor16Verified | ds::kFlagSaHypicPruned | ds::kFlagPhiInt8;

    const size_t kv_len = static_cast<size_t>(ds::kCoreV6TotalDsaLayers) * ds::kCoreV6KvBytesPerTokPerLayer * block_tokens;
    const size_t idx_len = static_cast<size_t>(ds::kCoreV6BackboneDsaLayers) * ds::kCoreV6WBalsaIdxBytesPerTokPerLayer * block_tokens;
    std::vector<uint8_t> kv(kv_len, 0x3Cu);
    std::vector<uint8_t> idx(idx_len, 0x5Au);
    std::vector<uint8_t> hypic = {0x11, 0x22, 0x33, 0x44};
    std::vector<uint8_t> out;
    const auto err = ds::serialize_block_container(
        hdr, kv.data(), kv.size(), idx.data(), idx.size(), hypic.data(), hypic.size(), out, true);
    CHECK(err == ds::BlockError::Ok, "serialize_block_container failed: %s", ds::block_error_cstr(err));
    return out;
}

static svc::DeltaSeamServiceConfig make_enabled_cfg(const std::string& allowed_dir,
                                                    uint64_t model_fp,
                                                    uint64_t anchor_hash) {
    svc::DeltaSeamServiceConfig cfg;
    cfg.delta_seam_enabled = true;
    cfg.mcard_enabled = true;
    cfg.allowed_block_dir = allowed_dir;
    cfg.expected_model_fingerprint = model_fp;
    cfg.enforce_model_fingerprint = true;
    cfg.expected_anchor16_hash = anchor_hash;
    cfg.enforce_anchor16_hash = true;
    cfg.strict_core_v6_geometry = true;
    cfg.enforce_last_4k_tail = true;
    return cfg;
}

static std::string make_doc_sha(uint8_t tag) {
    std::array<uint8_t, 32> buf{};
    buf.fill(tag);
    return svc::hex_encode_lower(buf.data(), buf.size());
}

// ----------------------------------------------------------------------------
// Test 1: Checksums & Zero-Regression Noop When Feature Flags Are OFF
// ----------------------------------------------------------------------------
static void test_checksums_and_noop_bypass() {
    std::printf("=== Test 1: Checksums & Zero-Regression Noop ===\n");
    const char* crc_vec = "123456789";
    CHECK(svc::crc32_ieee(reinterpret_cast<const uint8_t*>(crc_vec), 9u) == 0xCBF43926u,
          "CRC32 IEEE test vector mismatch");
    CHECK(svc::sha256_hex(nullptr, 0u) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty test vector mismatch");
    const char* abc = "abc";
    CHECK(svc::sha256_hex(reinterpret_cast<const uint8_t*>(abc), 3u) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc' test vector mismatch");

    hf::env::unset("NEFON_DELTA_SEAM_INJECT");
    hf::env::unset("NEFON_MCARD_ISOLATED_HEAP");
    svc::DeltaSeamService service(svc::DeltaSeamServiceConfig::from_env());
    CHECK(!service.config().delta_seam_enabled && !service.config().mcard_enabled,
          "env defaults must be disabled");

    const nlohmann::json inj = {
        {"session_id", "s0"}, {"corpus_doc_id", "doc0"},
        {"sha256", make_doc_sha(0x01)}, {"block_32k_idx", 0}, {"block_8k_idx", 0},
        {"blob_taint", 3}
    };
    const auto ir = service.handle_inject_request(inj);
    CHECK(ir.http_status == 200 && ir.noop_bypass && !ir.accepted && ir.zero_unload,
          "inactive delta-seam must noop bypass with 200");
    CHECK(ir.body.value("staged", true) == false && ir.body.value("zero_unload", false) == true,
          "inactive delta-seam response fields");

    const nlohmann::json att = {
        {"session_id", "s0"}, {"card_id", "c0"}, {"k_card", 256}, {"eta", 1.0}
    };
    const auto ar = service.handle_mcard_attach(att);
    CHECK(ar.http_status == 200 && ar.body.value("noop_bypass", false) &&
          ar.body.value("total_k_card", 1) == 0 && ar.body.value("zero_delta_bypass", false),
          "inactive mcard must noop bypass with K_card=0");

    const auto plan = service.active_mcard_plan("s0");
    CHECK(plan.total_k_card == 0 && plan.zero_delta_bypass && plan.disjoint_from_live,
          "inactive mcard plan must have zero delta");
    const auto st = service.status_json();
    CHECK(st.value("noop_bypass", false) && st["counters"]["active_sessions"] == 0,
          "inactive service must allocate zero sessions");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 2: Valid NMDSEAM1 Inject (Hex + File) & Basename-Only Redaction
// ----------------------------------------------------------------------------
static void test_valid_inject_and_redaction(const std::filesystem::path& tmp_root) {
    std::printf("=== Test 2: Valid NMDSEAM1 Inject & Path Redaction ===\n");
    const auto bos = make_anchor16(42);
    const uint64_t anchor_h = ds::compute_anchor16_hash(bos);
    const uint64_t model_fp = 0xCAFEBABE12345678ULL;
    auto bin = build_valid_nmdseam_bytes(model_fp, anchor_h, 1u, 32u);
    const uint32_t crc = svc::crc32_ieee(bin.data(), bin.size());
    const std::string psha = svc::sha256_hex(bin.data(), bin.size());

    const std::filesystem::path blk_path = tmp_root / "block_0001.nmdseam";
    {
        std::ofstream ofs(blk_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    svc::DeltaSeamService service(make_enabled_cfg(tmp_root.string(), model_fp, anchor_h));

    // 2a. Hex payload inject
    const nlohmann::json req_hex = {
        {"session_id", "sess_main"},
        {"corpus_doc_id", "doc_alpha"},
        {"sha256", make_doc_sha(0xAA)},
        {"block_32k_idx", 0},
        {"block_8k_idx", 2}, // 2 / 4 == 0
        {"byte_offset", 12288},
        {"blob_taint", 3},
        {"seam_window_w", 32},
        {"last_4k_tail_tokens", 4096},
        {"block_tokens", 1},
        {"anchor_tokens", anchor16_json(bos)},
        {"payload_hex", svc::hex_encode_lower(bin.data(), bin.size())},
        {"payload_sha256", psha},
        {"crc32", crc}
    };
    const auto r1 = service.handle_inject_request(req_hex);
    CHECK(r1.http_status == 200 && r1.accepted && r1.zero_unload && !r1.staged_block_id.empty(),
          "valid hex NMDSEAM1 inject failed: %s", r1.body.dump().c_str());
    CHECK(r1.estimated_ttft_ms > 0.0 && r1.body["nmdseam1_verified"] == true &&
          r1.body["anchor16_verified"] == true && !r1.body.contains("effective_taint"),
          "valid hex metadata check");
    CHECK(r1.effective_taint == 3 && r1.body["blob_taint"] == 3 && r1.body["vram_bytes_added"] == 0,
          "valid hex taint & zero VRAM check");

    // 2b. Confined file inject
    const nlohmann::json req_file = {
        {"session_id", "sess_main"},
        {"corpus_doc_id", "doc_alpha"},
        {"sha256", make_doc_sha(0xAB)},
        {"block_32k_idx", 1},
        {"block_8k_idx", 5}, // 5 / 4 == 1
        {"byte_offset", 131072},
        {"blob_taint", 3},
        {"block_tokens", 1},
        {"anchor_tokens", anchor16_json(bos)},
        {"kv_block_path", blk_path.string()},
        {"crc32", crc}
    };
    const auto r2 = service.handle_inject_request(req_file);
    CHECK(r2.http_status == 200 && r2.accepted, "valid file inject failed: %s", r2.body.dump().c_str());
    CHECK(r2.body["source_name"] == "block_0001.nmdseam", "expected redacted basename");

    // Full directory path MUST NEVER appear in inject response or status_json()!
    const std::string status_dump = service.status_json("sess_main").dump();
    const std::string r2_dump = r2.body.dump();
    CHECK(r2_dump.find(tmp_root.string()) == std::string::npos,
          "inject response leaked full path!");
    CHECK(status_dump.find(tmp_root.string()) == std::string::npos,
          "status_json leaked full path!");
    CHECK(status_dump.find("block_0001.nmdseam") != std::string::npos,
          "status_json should contain redacted basename");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 3: Corruption, CRC32, Truncation, Trailing Bytes, Path Traversal & Caps
// ----------------------------------------------------------------------------
static void test_rejections_traversal_and_caps(const std::filesystem::path& tmp_root) {
    std::printf("=== Test 3: Corruption, Traversal & Staging Caps ===\n");
    const auto bos = make_anchor16(7);
    const uint64_t anchor_h = ds::compute_anchor16_hash(bos);
    const uint64_t model_fp = 0x1122334455667788ULL;
    auto bin = build_valid_nmdseam_bytes(model_fp, anchor_h, 1u, 32u);
    const uint32_t valid_crc = svc::crc32_ieee(bin.data(), bin.size());

    auto cfg = make_enabled_cfg(tmp_root.string(), model_fp, anchor_h);
    cfg.max_staged_blocks_per_session = 16u;
    cfg.max_staged_tokens_per_session = 262144u;
    svc::DeltaSeamService service(cfg);

    auto base_req = [&]() -> nlohmann::json {
        return {
            {"session_id", "s_err"},
            {"corpus_doc_id", "doc_e"},
            {"sha256", make_doc_sha(0x10)},
            {"block_32k_idx", 0},
            {"block_8k_idx", 0},
            {"blob_taint", 3},
            {"block_tokens", 1},
            {"anchor_tokens", anchor16_json(bos)},
            {"payload_hex", svc::hex_encode_lower(bin.data(), bin.size())},
            {"crc32", valid_crc}
        };
    };

    // 3a. Corrupt payload byte (caught by CRC32 & dual 64-bit checksums)
    {
        auto bad = bin;
        bad[ds::kDeltaSeamHeaderBytes + 5] ^= 0xFFu;
        auto req = base_req();
        req["payload_hex"] = svc::hex_encode_lower(bad.data(), bad.size());
        CHECK(service.handle_inject_request(req).http_status == 400, "corrupt payload + wrong CRC32 must 400");
        req["crc32"] = svc::crc32_ieee(bad.data(), bad.size());
        CHECK(service.handle_inject_request(req).http_status == 400, "corrupt payload + recomputed CRC32 must 400");
    }
    // 3b. Truncated payload & trailing bytes
    {
        auto trunc = bin;
        trunc.pop_back();
        auto req = base_req();
        req["payload_hex"] = svc::hex_encode_lower(trunc.data(), trunc.size());
        req["crc32"] = svc::crc32_ieee(trunc.data(), trunc.size());
        CHECK(service.handle_inject_request(req).http_status == 400, "truncated payload must 400");

        auto trail = bin;
        trail.push_back(0x00);
        req["payload_hex"] = svc::hex_encode_lower(trail.data(), trail.size());
        req["crc32"] = svc::crc32_ieee(trail.data(), trail.size());
        CHECK(service.handle_inject_request(req).http_status == 400, "trailing byte must 400");
    }
    // 3c. Bad magic / wrong payload_sha256 / wrong anchor / wrong seam_w / bad Last-4K / bad block_8k_idx / taint < 3
    {
        auto bad_magic = bin;
        bad_magic[0] = 'X';
        auto req = base_req();
        req["payload_hex"] = svc::hex_encode_lower(bad_magic.data(), bad_magic.size());
        req["crc32"] = svc::crc32_ieee(bad_magic.data(), bad_magic.size());
        CHECK(service.handle_inject_request(req).http_status == 400, "bad magic must 400");

        auto r_psha = base_req();
        r_psha["payload_sha256"] = make_doc_sha(0xFE);
        CHECK(service.handle_inject_request(r_psha).http_status == 400, "bad payload_sha256 must 400");

        auto r_anc = base_req();
        r_anc["anchor_tokens"] = anchor16_json(make_anchor16(999));
        CHECK(service.handle_inject_request(r_anc).http_status == 400, "wrong anchor16 must 400");

        auto r_anc_len = base_req();
        r_anc_len["anchor_tokens"] = nlohmann::json::array({1, 2, 3});
        CHECK(service.handle_inject_request(r_anc_len).http_status == 400, "short anchor16 must 400");

        auto r_w = base_req();
        r_w["seam_window_w"] = 48;
        CHECK(service.handle_inject_request(r_w).http_status == 400, "invalid seam_window_w=48 must 400");

        auto r_t = base_req();
        r_t["last_4k_tail_tokens"] = 512;
        CHECK(service.handle_inject_request(r_t).http_status == 400, "tail < 4096 must 400");

        auto r_idx = base_req();
        r_idx["block_32k_idx"] = 0;
        r_idx["block_8k_idx"] = 4; // 4/4 == 1 != 0
        CHECK(service.handle_inject_request(r_idx).http_status == 400, "block_8k/32k mismatch must 400");

        auto r_launder = base_req();
        r_launder["blob_taint"] = 2; // TAINT_ASSISTANT < 3!
        CHECK(service.handle_inject_request(r_launder).http_status == 400, "taint < 3 must 400");

        auto r_fp = base_req();
        r_fp["model_fingerprint"] = 0xDEADBEEFULL;
        CHECK(service.handle_inject_request(r_fp).http_status == 400, "wrong model_fingerprint must 400");
    }
    // 3d. Path traversal guards (../, ..\, %2e%2e, outside root, symlink escape, unconfigured root)
    {
        for (const char* bad_p : {
                 "../secret.nmdseam",
                 "..\\secret.nmdseam",
                 "sub/../../etc/passwd",
                 "%2e%2e/secret.nmdseam",
                 "/etc/passwd",
                 "//server/share/file"
             }) {
            auto r = base_req();
            r.erase("payload_hex");
            r.erase("crc32");
            r["kv_block_path"] = bad_p;
            const auto res = service.handle_inject_request(r);
            CHECK(res.http_status == 400, "traversal path '%s' must 400 (got %d)", bad_p, res.http_status);
        }
#ifndef _WIN32
        const std::filesystem::path outside = tmp_root.parent_path() / "outside_dseam_probe.bin";
        {
            std::ofstream ofs(outside, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        }
        const std::filesystem::path link_p = tmp_root / "evil_link.nmdseam";
        std::error_code ec;
        std::filesystem::remove(link_p, ec);
        std::filesystem::create_symlink(outside, link_p, ec);
        if (!ec) {
            auto r = base_req();
            r.erase("payload_hex");
            r.erase("crc32");
            r["kv_block_path"] = link_p.string();
            CHECK(service.handle_inject_request(r).http_status == 400, "symlink escape must 400");
            std::filesystem::remove(link_p, ec);
        }
        std::filesystem::remove(outside, ec);
#endif
        // Empty allowed_block_dir fails closed!
        auto no_root_cfg = make_enabled_cfg("", model_fp, anchor_h);
        svc::DeltaSeamService no_root_svc(no_root_cfg);
        auto r = base_req();
        r.erase("payload_hex");
        r.erase("crc32");
        r["kv_block_path"] = (tmp_root / "block_0001.nmdseam").string();
        CHECK(no_root_svc.handle_inject_request(r).http_status == 400, "empty allowed_block_dir must fail closed");
    }
    // 3e. Staging cap (16 ok, 17th -> 413), duplicate conflict (409), idempotent (200), token cap (413)
    {
        for (int i = 0; i < 16; ++i) {
            nlohmann::json r = {
                {"session_id", "s_cap"},
                {"corpus_doc_id", "doc_cap"},
                {"sha256", make_doc_sha(static_cast<uint8_t>(0x20 + i))},
                {"block_32k_idx", i / 4},
                {"block_8k_idx", i},
                {"blob_taint", 3},
                {"block_tokens", 16384}, // 16 * 16384 == 262144 (exact 256K cap!)
                {"anchor_tokens", anchor16_json(bos)}
            };
            const auto res = service.handle_inject_request(r);
            CHECK(res.http_status == 200 && res.accepted, "block %d should fit (got %d: %s)",
                  i, res.http_status, res.body.dump().c_str());
        }
        // 17th block -> 413
        nlohmann::json r17 = {
            {"session_id", "s_cap"},
            {"corpus_doc_id", "doc_cap"},
            {"sha256", make_doc_sha(0x99)},
            {"block_32k_idx", 4},
            {"block_8k_idx", 16},
            {"blob_taint", 3},
            {"block_tokens", 1},
            {"anchor_tokens", anchor16_json(bos)}
        };
        CHECK(service.handle_inject_request(r17).http_status == 413, "17th staged block must return 413");

        // Conflicting sha256 at existing coord -> 409
        nlohmann::json r_conflict = {
            {"session_id", "s_cap"},
            {"corpus_doc_id", "doc_cap"},
            {"sha256", make_doc_sha(0xEE)},
            {"block_32k_idx", 0},
            {"block_8k_idx", 0},
            {"blob_taint", 3},
            {"block_tokens", 16384},
            {"anchor_tokens", anchor16_json(bos)}
        };
        CHECK(service.handle_inject_request(r_conflict).http_status == 409, "conflicting sha256 must return 409");

        // Identical sha256 with higher taint -> 200 idempotent & monotonic taint bump 3 -> 4!
        nlohmann::json r_idem = r_conflict;
        r_idem["sha256"] = make_doc_sha(0x20);
        r_idem["blob_taint"] = 4;
        const auto res_idem = service.handle_inject_request(r_idem);
        CHECK(res_idem.http_status == 200 && res_idem.body.value("idempotent", false) &&
              res_idem.effective_taint == 4, "idempotent reinject must bump taint 3 -> 4");

        // Token cap exceeded before block cap (9 * 32K = 288K > 256K) -> 413
        for (int i = 0; i < 8; ++i) {
            nlohmann::json r = {
                {"session_id", "s_tok"},
                {"corpus_doc_id", "doc_t"},
                {"sha256", make_doc_sha(static_cast<uint8_t>(0x40 + i))},
                {"block_32k_idx", i},
                {"block_8k_idx", i * 4},
                {"blob_taint", 3},
                {"block_tokens", 32768},
                {"anchor_tokens", anchor16_json(bos)}
            };
            CHECK(service.handle_inject_request(r).http_status == 200, "32K token block %d fits", i);
        }
        nlohmann::json r_tok_over = {
            {"session_id", "s_tok"},
            {"corpus_doc_id", "doc_t"},
            {"sha256", make_doc_sha(0x5F)},
            {"block_32k_idx", 8},
            {"block_8k_idx", 32},
            {"blob_taint", 3},
            {"block_tokens", 1},
            {"anchor_tokens", anchor16_json(bos)}
        };
        CHECK(service.handle_inject_request(r_tok_over).http_status == 413, "256K+1 tokens must return 413");
    }
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 4: .mcard Attach/Detach & Defect-D6 Disjointness / NaN / Inf Guards
// ----------------------------------------------------------------------------
static void test_mcard_defect_d6_lifecycle() {
    std::printf("=== Test 4: .mcard Lifecycle & Defect-D6 Invariants ===\n");
    auto cfg = make_enabled_cfg("", 0ULL, 0ULL);
    cfg.enforce_model_fingerprint = false;
    cfg.enforce_anchor16_hash = false;
    svc::DeltaSeamService service(cfg);

    auto make_card_req = [](const char* id, int k_card, float eta, nlohmann::json live, nlohmann::json anc) {
        nlohmann::json j = {
            {"session_id", "s_mc"},
            {"card_id", id},
            {"title", id},
            {"k_live", 2048},
            {"k_card", k_card},
            {"anchor_count", k_card},
            {"eta", eta},
            {"beta_topk", nlohmann::json::array({0.5, -1.25, 2.0})},
            {"live_slot_ids", live},
            {"anchor_slot_ids", anc},
            {"mcard_path", "/secret/internal/cards/domain_arch.mcard"}
        };
        return j;
    };

    // m = 1, 2, 3 ok (3 x 256 -> 768 total, strictly disjoint!)
    const auto a1 = service.handle_mcard_attach(make_card_req(
        "c1", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({100, 101})));
    CHECK(a1.http_status == 200 && a1.body["plan"]["total_k_card"] == 256 &&
          a1.body["plan"]["block7a_512_compatible"] == true &&
          a1.body["plan"]["disjoint_from_live"] == true &&
          a1.body["plan"]["heap_tag"] == 1, "m=1 attach failed");
    CHECK(a1.body.dump().find("/secret/internal") == std::string::npos &&
          a1.body["source_name"] == "domain_arch.mcard", "mcard_path must be redacted to basename");

    // Duplicate card_id -> 409
    CHECK(service.handle_mcard_attach(make_card_req(
        "c1", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({200}))).http_status == 409,
          "duplicate card_id must 409");

    // Defect-D6 live overlap -> 409
    CHECK(service.handle_mcard_attach(make_card_req(
        "c_ov", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({2, 200}))).http_status == 409,
          "K_live overlap must 409");

    // Sibling card slot overlap -> 409
    CHECK(service.handle_mcard_attach(make_card_req(
        "c_sib", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({101, 200}))).http_status == 409,
          "sibling card overlap must 409");

    // m = 2 (512 total, still block7a_512_compatible)
    CHECK(service.handle_mcard_attach(make_card_req(
        "c2", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({200, 201}))).http_status == 200,
          "m=2 attach failed");

    // m = 3 (768 total, eta=2.0 ok, block7a_512_compatible=false flagged honestly!)
    const auto a3 = service.handle_mcard_attach(make_card_req(
        "c3", 256, 2.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({300, 301})));
    CHECK(a3.http_status == 200 && a3.body["plan"]["active_cards"] == 3 &&
          a3.body["plan"]["total_k_card"] == 768 &&
          a3.body["plan"]["block7a_512_compatible"] == false &&
          a3.body["plan"]["block7a_512_total_k_card"] == 512,
          "m=3 attach plan check failed: %s", a3.body.dump().c_str());

    // m = 4 -> 409
    CHECK(service.handle_mcard_attach(make_card_req(
        "c4", 256, 1.0f, nlohmann::json::array({0, 1, 2}), nlohmann::json::array({400}))).http_status == 409,
          "m=4 must return 409");

    // Validation rejections: NaN/Inf beta_topk, out-of-range eta, invalid k_live, traversal mcard_path
    {
        nlohmann::json r_nan = make_card_req("bad1", 256, 1.0f, nlohmann::json::array(), nlohmann::json::array());
        r_nan["session_id"] = "s_val";
        r_nan["beta_topk"] = nlohmann::json::array({0.1, std::numeric_limits<double>::quiet_NaN()});
        CHECK(service.handle_mcard_attach(r_nan).http_status == 400, "NaN beta_topk must 400");

        r_nan["beta_topk"] = nlohmann::json::array({std::numeric_limits<double>::infinity()});
        CHECK(service.handle_mcard_attach(r_nan).http_status == 400, "Inf beta_topk must 400");

        r_nan["beta_topk"] = nlohmann::json::array({100.0});
        CHECK(service.handle_mcard_attach(r_nan).http_status == 400, "out-of-bound beta_topk must 400");

        nlohmann::json r_eta = make_card_req("bad2", 256, 2.01f, nlohmann::json::array(), nlohmann::json::array());
        r_eta["session_id"] = "s_val";
        CHECK(service.handle_mcard_attach(r_eta).http_status == 400, "eta > 2.0 must 400");
        r_eta["eta"] = -0.01;
        CHECK(service.handle_mcard_attach(r_eta).http_status == 400, "eta < 0.0 must 400");
        r_eta["eta"] = std::numeric_limits<double>::quiet_NaN();
        CHECK(service.handle_mcard_attach(r_eta).http_status == 400, "NaN eta must 400");

        nlohmann::json r_klive = make_card_req("bad3", 256, 1.0f, nlohmann::json::array(), nlohmann::json::array());
        r_klive["session_id"] = "s_val";
        r_klive["k_live"] = 1024;
        CHECK(service.handle_mcard_attach(r_klive).http_status == 400, "k_live < 2048 must 400");
        r_klive["k_live"] = 8192;
        CHECK(service.handle_mcard_attach(r_klive).http_status == 400, "k_live > 4096 must 400");

        nlohmann::json r_trav = make_card_req("bad4", 256, 1.0f, nlohmann::json::array(), nlohmann::json::array());
        r_trav["session_id"] = "s_val";
        r_trav["mcard_path"] = "../escape.mcard";
        CHECK(service.handle_mcard_attach(r_trav).http_status == 400, "mcard_path traversal must 400");

        nlohmann::json r_ac = make_card_req("bad5", 256, 1.0f, nlohmann::json::array(), nlohmann::json::array({10, 11, 12}));
        r_ac["session_id"] = "s_val";
        r_ac["anchor_count"] = 2;
        CHECK(service.handle_mcard_attach(r_ac).http_status == 400, "anchor_count < anchor_slot_ids.size() must 400");

        nlohmann::json too_many_live = nlohmann::json::array();
        for (int i = 0; i <= svc::kServiceMaxLiveTopK; ++i) {
            too_many_live.push_back(i);
        }
        nlohmann::json r_live_cap = make_card_req("bad_live_cap", 256, 1.0f, std::move(too_many_live), nlohmann::json::array());
        r_live_cap["session_id"] = "s_val";
        const auto res_live_cap = service.handle_mcard_attach(r_live_cap);
        CHECK(res_live_cap.http_status == 400 &&
              res_live_cap.body.value("error", std::string()) == "invalid_live_slot_ids",
              "live_slot_ids > 4096 must 400 invalid_live_slot_ids");
    }

    // Fair clamping when 3 cards each request 512 (> 768 total -> 256+256+256 = 768)
    for (const char* id : {"x1", "x2", "x3"}) {
        nlohmann::json r = {
            {"session_id", "s_clamp"}, {"card_id", id}, {"k_card", 512}, {"eta", 0.5}
        };
        CHECK(service.handle_mcard_attach(r).http_status == 200, "clamp attach %s ok", id);
    }
    const auto cp = service.active_mcard_plan("s_clamp");
    CHECK(cp.active_cards == 3 && cp.total_k_card == 768 && cp.disjoint_from_live,
          "3 x 512 must fairly clamp to 768");

    // Detach lifecycle -> K_card == 0 guarantees zero_delta_bypass!
    CHECK(service.handle_mcard_detach({{"session_id", "s_mc"}, {"card_id", "missing"}}).http_status == 404,
          "missing card detach must 404");
    CHECK(service.handle_mcard_detach({{"session_id", "s_mc"}, {"card_id", "c2"}}).http_status == 200,
          "detach c2 ok");
    CHECK(service.active_mcard_plan("s_mc").total_k_card == 512, "after detach c2 total_k_card == 512");
    CHECK(service.handle_mcard_detach({{"session_id", "s_mc"}, {"detach_all", true}}).http_status == 200,
          "detach_all ok");
    const auto empty_p = service.active_mcard_plan("s_mc");
    CHECK(empty_p.active_cards == 0 && empty_p.total_k_card == 0 && empty_p.zero_delta_bypass,
          "after detach_all K_card=0 must trigger zero_delta_bypass");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 5: Fork Stability, Monotonic blob_taint Lattice & Session Isolation
// ----------------------------------------------------------------------------
static void test_fork_taint_and_isolation() {
    std::printf("=== Test 5: Fork Stability & Monotonic blob_taint ===\n");
    auto cfg = make_enabled_cfg("", 0ULL, 0ULL);
    cfg.enforce_model_fingerprint = false;
    cfg.enforce_anchor16_hash = false;
    svc::DeltaSeamService service(cfg);

    const std::string web_sha = make_doc_sha(0xD4);
    const auto r_web = service.handle_inject_request({
        {"session_id", "parent"},
        {"corpus_doc_id", "doc_stable_uuid_01"},
        {"sha256", web_sha},
        {"block_32k_idx", 0},
        {"block_8k_idx", 0},
        {"blob_taint", 4} // TAINT_WEB!
    });
    CHECK(r_web.http_status == 200 && r_web.effective_taint == 4, "web taint 4 inject");

    CHECK(service.fork_session("parent", "parent").http_status == 400, "self fork must 400");
    CHECK(service.fork_session("ghost", "child").http_status == 404, "missing parent fork must 404");

    const auto fk = service.fork_session("parent", "child");
    CHECK(fk.http_status == 200 && fk.body["inherited_taint"] == 4 &&
          fk.body["inherited_docs"][0]["corpus_doc_id"] == "doc_stable_uuid_01" &&
          fk.body["inherited_docs"][0]["taint"] == 4,
          "fork must preserve corpus_doc_id and TAINT_WEB=4");
    CHECK(service.fork_session("parent", "child").http_status == 409, "duplicate fork child must 409");

    // Child injects new block with taint=3 on same doc -> taint stays 4!
    const auto r_ch = service.handle_inject_request({
        {"session_id", "child"},
        {"corpus_doc_id", "doc_stable_uuid_01"},
        {"sha256", make_doc_sha(0xD5)},
        {"block_32k_idx", 0},
        {"block_8k_idx", 1},
        {"blob_taint", 3}
    });
    CHECK(r_ch.http_status == 200 && r_ch.effective_taint == 4,
          "child doc taint must stay monotonically >= 4");
    CHECK(service.status_json("parent")["session"]["staged_blocks"] == 1 &&
          service.status_json("child")["session"]["staged_blocks"] == 2,
          "parent and child sessions must be isolated");

    // Clearing parent keeps child intact AND keeps global blob_taint ledger!
    CHECK(service.clear_session("parent").http_status == 200, "clear parent ok");
    CHECK(service.status_json("parent")["session_found"] == false, "parent removed");
    CHECK(service.status_json("child")["session"]["taint"] == 4, "child untouched after parent clear");

    // Re-injecting web_sha into fresh session 'fresh' claiming taint=3 -> promoted to 4!
    const auto r_re = service.handle_inject_request({
        {"session_id", "fresh"},
        {"corpus_doc_id", "doc_fresh"},
        {"sha256", web_sha},
        {"block_32k_idx", 0},
        {"block_8k_idx", 0},
        {"blob_taint", 3}
    });
    CHECK(r_re.http_status == 200 && r_re.effective_taint == 4,
          "blob_taint ledger must prevent downgrading TAINT_WEB=4 to 3");

    // P1-5 regression: handle_mcard_attach with non-empty corpus_doc_id before any block staging
    // must reject explicit blob_taint < 3 (0, 1, 2) with HTTP 400, while omitted blob_taint defaults
    // to TAINT_ATTACHMENT (3) and monotonically inherits TAINT_WEB (4) from doc/sha256 ledgers.
    for (int bad_taint : {0, 1, 2}) {
        const auto r_bad_mc = service.handle_mcard_attach({
            {"session_id", "mc_taint_fresh"},
            {"card_id", "mc_bad_" + std::to_string(bad_taint)},
            {"corpus_doc_id", "doc_unseen_corpus"},
            {"k_card", 256},
            {"eta", 1.0},
            {"blob_taint", bad_taint}
        });
        CHECK(r_bad_mc.http_status == 400 &&
              r_bad_mc.body.value("error", std::string()) == "invalid_blob_taint",
              "mcard attach with corpus_doc_id and explicit blob_taint=%d must 400 (got %d: %s)",
              bad_taint, r_bad_mc.http_status, r_bad_mc.body.dump().c_str());
    }
    const auto r_mc_default = service.handle_mcard_attach({
        {"session_id", "mc_taint_fresh"},
        {"card_id", "mc_default_3"},
        {"corpus_doc_id", "doc_unseen_corpus"},
        {"k_card", 256},
        {"eta", 1.0}
    });
    CHECK(r_mc_default.http_status == 200 &&
          r_mc_default.body["plan"]["cards"][0]["blob_taint"] == svc::kTaintAttachment &&
          service.status_json("mc_taint_fresh")["session"]["taint"] == svc::kTaintAttachment,
          "mcard attach with corpus_doc_id and omitted blob_taint must default to >= 3");

    const std::string doc_web_sha_2 = make_doc_sha(0xD6);
    const auto r_mc_inherit_doc = service.handle_mcard_attach({
        {"session_id", "child"},
        {"card_id", "mc_inherit_doc_4"},
        {"corpus_doc_id", "doc_stable_uuid_01"}, // TAINT_WEB=4 in child's doc_bindings
        {"sha256", doc_web_sha_2},
        {"k_card", 256},
        {"eta", 1.0}
    });
    CHECK(r_mc_inherit_doc.http_status == 200 &&
          r_mc_inherit_doc.body["plan"]["cards"][0]["blob_taint"] == svc::kTaintWeb,
          "mcard attach with omitted blob_taint must inherit TAINT_WEB=4 from corpus_doc_id");

    const auto r_mc_inherit_sha = service.handle_mcard_attach({
        {"session_id", "mc_taint_sha"},
        {"card_id", "mc_inherit_sha_4"},
        {"corpus_doc_id", "doc_other_corpus"},
        {"sha256", doc_web_sha_2}, // TAINT_WEB=4 propagated to global blob_taint ledger
        {"k_card", 256},
        {"eta", 1.0}
    });
    CHECK(r_mc_inherit_sha.http_status == 200 &&
          r_mc_inherit_sha.body["plan"]["cards"][0]["blob_taint"] == svc::kTaintWeb,
          "mcard attach must inherit TAINT_WEB=4 from global sha256 blob_taint ledger");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 6: Pure HTTP Adapter Smoke Tests
// ----------------------------------------------------------------------------
static void test_http_adapters() {
    std::printf("=== Test 6: Pure HTTP JSON Adapters ===\n");
    auto cfg = make_enabled_cfg("", 0ULL, 0ULL);
    cfg.enforce_model_fingerprint = false;
    cfg.enforce_anchor16_hash = false;
    svc::DeltaSeamService service(cfg);

    CHECK(svc::handle_deltaseam_inject_json(service, "{bad").http_status == 400, "malformed json -> 400");
    CHECK(svc::handle_deltaseam_inject_json(service, "[1,2]").http_status == 400, "non-object json -> 400");
    CHECK(svc::handle_deltaseam_inject_json(service, "").http_status == 400, "empty body -> 400");

    const auto ir = svc::handle_deltaseam_inject_json(service, nlohmann::json{
        {"session_id", "http_s"}, {"corpus_doc_id", "http_d"},
        {"sha256", make_doc_sha(0x77)}, {"block_32k_idx", 0}, {"block_8k_idx", 0}, {"blob_taint", 3}
    }.dump());
    CHECK(ir.http_status == 200 && ir.body["staged"] == true, "inject adapter 200");

    CHECK(svc::handle_deltaseam_status_json(service).http_status == 200, "status adapter empty ok");
    CHECK(svc::handle_deltaseam_status_json(service, "http_s").http_status == 200, "status adapter session str ok");
    CHECK(svc::handle_deltaseam_status_json(service, R"({"session_id":"http_s"})").http_status == 200,
          "status adapter json ok");
    CHECK(svc::handle_deltaseam_status_json(service, "../bad").http_status == 400, "status adapter bad sid -> 400");

    CHECK(svc::handle_mcard_attach_json(service, nlohmann::json{
        {"session_id", "http_s"}, {"card_id", "hc1"}, {"k_card", 256}, {"eta", 1.0}
    }.dump()).http_status == 200, "mcard attach adapter 200");
    CHECK(svc::handle_mcard_detach_json(service, nlohmann::json{
        {"session_id", "http_s"}, {"card_id", "hc1"}
    }.dump()).http_status == 200, "mcard detach adapter 200");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 7: Concurrent Multi-Thread Stress Test (ASan/UBSan)
// ----------------------------------------------------------------------------
static void test_concurrent_stress() {
    std::printf("=== Test 7: Concurrent Multi-Thread Stress (8 threads) ===\n");
    auto cfg = make_enabled_cfg("", 0ULL, 0ULL);
    cfg.enforce_model_fingerprint = false;
    cfg.enforce_anchor16_hash = false;
    cfg.max_sessions = 64u;
    svc::DeltaSeamService service(cfg);

    std::atomic<int> unexpected_errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            const std::string own_sid = "thr_" + std::to_string(t);
            for (int i = 0; i < 120; ++i) {
                const bool shared = (i % 3 == 0);
                const std::string sid = shared ? "shared_hot" : own_sid;
                const int b8 = i % 20;
                const auto ir = service.handle_inject_request({
                    {"session_id", sid},
                    {"corpus_doc_id", "doc_" + std::to_string(t)},
                    {"sha256", make_doc_sha(static_cast<uint8_t>((t * 17 + i) & 0xFF))},
                    {"block_32k_idx", b8 / 4},
                    {"block_8k_idx", b8},
                    {"blob_taint", (i % 2 == 0) ? 4 : 3},
                    {"block_tokens", 8192}
                });
                if (ir.http_status != 200 && ir.http_status != 409 && ir.http_status != 413) {
                    ++unexpected_errors;
                }

                const std::string cid = "mc_" + std::to_string(t) + "_" + std::to_string(i % 4);
                const auto ar = service.handle_mcard_attach({
                    {"session_id", sid}, {"card_id", cid}, {"k_card", 256}, {"eta", 1.0}
                });
                if (ar.http_status != 200 && ar.http_status != 409 && ar.http_status != 413) {
                    ++unexpected_errors;
                }
                const auto plan = service.active_mcard_plan(sid);
                if (plan.active_cards > 3 || plan.total_k_card > 768 || !plan.disjoint_from_live) {
                    ++unexpected_errors;
                }
                if (i % 2 == 0) {
                    (void)service.handle_mcard_detach({{"session_id", sid}, {"card_id", cid}});
                }
                if (i % 10 == 0) {
                    const auto st = service.status_json(sid);
                    if (!st.value("ok", false)) ++unexpected_errors;
                }
                if (!shared && i % 40 == 39) {
                    const std::string fk_id = "fk_" + std::to_string(t) + "_" + std::to_string(i);
                    (void)service.fork_session(own_sid, fk_id);
                    (void)service.clear_session(fk_id);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(unexpected_errors.load() == 0, "concurrent stress saw %d invariant/status errors",
          unexpected_errors.load());
    const auto final_hot = service.status_json("shared_hot");
    CHECK(final_hot["session"]["staged_blocks"].get<size_t>() <= 16u,
          "shared session staged_blocks invariant violated");
    CHECK(final_hot["session"]["mcard_plan"]["active_cards"].get<int>() <= 3 &&
          final_hot["session"]["mcard_plan"]["total_k_card"].get<int>() <= 768,
          "shared session mcard invariant violated");
    std::printf("  PASS\n");
}

int main() {
    std::filesystem::path tmp_root = std::filesystem::temp_directory_path() /
        ("megaslot_dseam_svc_tmp_" + std::to_string(
#ifndef _WIN32
            static_cast<unsigned long>(::getpid())
#else
            4242UL
#endif
        ));
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    std::filesystem::create_directories(tmp_root, ec);

    test_checksums_and_noop_bypass();
    test_valid_inject_and_redaction(tmp_root);
    test_rejections_traversal_and_caps(tmp_root);
    test_mcard_defect_d6_lifecycle();
    test_fork_taint_and_isolation();
    test_http_adapters();
    test_concurrent_stress();

    std::filesystem::remove_all(tmp_root, ec);

    std::printf("\n============================================================\n");
    std::printf("DeltaSeamService CPU/ASan checks: %d total, %d failed\n", g_checks, g_failures);
    std::printf("============================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
