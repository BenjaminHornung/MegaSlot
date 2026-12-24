// Pure CPU unit test for Pillar #2 (.mslot Hashed GPU-Arena Fast Console Boot).
// Covers:
//   1. Settings registry & CLI (--mslot-cache, NEFON_MSLOT_* / MEGASLOT_MSLOT_*)
//   2. Deterministic 256-bit fingerprinting (model file size/mtime, kv_cache_mode,
//      max_seq_len, gpu_arch, lora_scale, vram_arena_mib)
//   3. Directory auto-resolution (dir/ -> dir/megaslot_<fp16>.mslot)
//   4. Buffer-size-invariant chunked BLAKE3-256 payload hashing
//   5. Full serialize -> save_mslot_atomic -> open_and_validate -> overlapped load roundtrip
//      including NON-ZERO base-address delta pointer relocation (old_base != new_base)
//   6. Corruption handling: truncated, bad magic, version mismatch, fingerprint mismatch,
//      corrupted metadata checksum, out-of-bounds span, corrupted payload with verify=1
//   7. Atomic write cleanup: zero leftover .tmp files on success AND simulated write failure
// ZERO GPU usage.

#include "mslot_arena_cache.hpp"
#include "serve_cli.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

void write_file_bytes(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

hf::mslot::MslotFingerprintInputs make_base_fp_inputs(const fs::path& model_dir) {
    hf::mslot::MslotFingerprintInputs in;
    in.model_dir = model_dir.string();
    in.model_manifest = hf::mslot::collect_model_manifest(in.model_dir);
    in.gpu_arch = "gfx1100";
    in.gpu_name = "AMD Radeon RX 7900 XTX";
    in.gpu_cc = 110;
    in.arena_capacity_bytes = 23300ULL << 20;
    in.vram_arena_mib = 23300;
    in.max_seq_len = 262144;
    in.kv_cache_mode = "k4v2";
    in.backbone_quant = 1;
    in.quantize_gdp_fp8 = true;
    in.quantize_lm_head_fp8 = true;
    in.q4_trunk = false;
    in.enable_mtp = true;
    in.enable_spec_verify = true;
    in.mtp_draft_k = 3;
    in.verify_k_max = 3;
    in.gdp_ring_slots = 4;
    in.prefill_chunk = 512;
    in.moe_super_batch = 1024;
    in.dsa_kv_host = true;
    in.idx_int4 = true;
    in.statetier_int8 = true;
    in.lora_scale = 1.0f;
    in.runtime_lora_scale = 1.0f;
    in.checkpoint_has_exl3 = true;
    in.dim = 3072;
    in.num_blocks = 40;
    in.vocab_size = 131072;
    in.num_moe_layers = 28;
    in.num_gdp_layers = 32;
    in.num_dsa_layers = 8;
    in.moe_num_experts = 128;
    in.moe_expert_hidden_dim = 1024;
    in.moe_latent_dim = 768;
    in.moe_top_k = 10;
    in.exl3_expert_dev_bytes = 56;
    in.runtime_lora_desc_bytes = 32;
    in.env_flags = {
        {"NEFON_EXL3_PREFILL_GROUPED", "1"},
        {"NEFON_NEMOCHONK_KV_MODE", "k4v2"},
    };
    return in;
}

hf::mslot::MslotIoCallbacks make_mem_callbacks(std::vector<uint8_t>& mem) {
    hf::mslot::MslotIoCallbacks cb;
    cb.alloc_buf = [](size_t bytes) -> void* { return std::malloc(bytes); };
    cb.free_buf = [](void* p) { std::free(p); };
    cb.transfer_h2d = [&mem](uint64_t arena_off, const void* src, size_t bytes, int) -> bool {
        if (arena_off > mem.size() || bytes > mem.size() - arena_off) return false;
        std::memcpy(mem.data() + arena_off, src, bytes);
        return true;
    };
    cb.transfer_d2h = [&mem](void* dst, uint64_t arena_off, size_t bytes, int) -> bool {
        if (arena_off > mem.size() || bytes > mem.size() - arena_off) return false;
        std::memcpy(dst, mem.data() + arena_off, bytes);
        return true;
    };
    cb.wait_slot = [](int) -> bool { return true; };
    cb.finalize_stream = []() -> bool { return true; };
    return cb;
}

bool has_tmp_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.path().filename().string().find(".tmp.") != std::string::npos) return true;
    }
    return false;
}

void test_registry_and_cli() {
    const auto* c_spec = hf::settings::find_spec("NEFON_MSLOT_CACHE");
    const auto* v_spec = hf::settings::find_spec("NEFON_MSLOT_VERIFY");
    const auto* s_spec = hf::settings::find_spec("NEFON_MSLOT_STAGING_MIB");
    check(c_spec != nullptr && std::strcmp(c_spec->default_value, "") == 0,
          "NEFON_MSLOT_CACHE registered with default \"\"");
    check(v_spec != nullptr && std::strcmp(v_spec->default_value, "0") == 0,
          "NEFON_MSLOT_VERIFY registered with default \"0\"");
    check(s_spec != nullptr && std::strcmp(s_spec->default_value, "256") == 0 &&
              s_spec->has_range && s_spec->min_value == 32 && s_spec->max_value == 768,
          "NEFON_MSLOT_STAGING_MIB registered default 256 clamped [32, 768]");

    const auto rep = hf::settings::validate({
        "MEGASLOT_MSLOT_CACHE=/tmp/mslot_dir/",
        "MEGASLOT_MSLOT_VERIFY=1",
        "MEGASLOT_MSLOT_STAGING_MIB=512",
    });
    check(rep.ok() && rep.warnings.empty() && rep.unknown.empty() &&
              rep.value_of("NEFON_MSLOT_CACHE") == "/tmp/mslot_dir/" &&
              rep.is_active("NEFON_MSLOT_VERIFY") &&
              rep.value_of("NEFON_MSLOT_STAGING_MIB") == "512",
          "MEGASLOT_MSLOT_* aliases normalize cleanly");

    check(hf::mslot::clamp_staging_mib(10, 64ULL << 30) == 32 &&
              hf::mslot::clamp_staging_mib(2048, 64ULL << 30) == 768 &&
              hf::mslot::clamp_staging_mib(256, 1ULL << 30) == 128 &&
              hf::mslot::clamp_staging_mib(256, 64ULL << 30) == 256,
          "clamp_staging_mib enforces [32, 768] and low-RAM cap");

    const char* argv[] = {"megaslot-serve", "--model", "/tmp/m", "--mslot-cache", "/tmp/cache/slot.mslot"};
    const auto opt = hf::parse_serve_cli(5, argv);
    check(opt.unknown_flags.empty() && opt.mslot_cache == "/tmp/cache/slot.mslot",
          "parse_serve_cli accepts --mslot-cache");
}

void test_fingerprint_and_path_resolution(const fs::path& root) {
    const fs::path mdir = root / "model";
    write_file_bytes(mdir / "config.json", R"({"dim": 3072})");
    write_file_bytes(mdir / "model.safetensors.index.json", R"({"weight_map":{}})");
    write_file_bytes(mdir / "model-00001.safetensors", std::string(1024, 'A'));

    auto base = make_base_fp_inputs(mdir);
    const auto fp0 = hf::mslot::compute_mslot_fingerprint(base);
    const auto fp0_repeat = hf::mslot::compute_mslot_fingerprint(base);
    check(fp0 == fp0_repeat, "Deterministic fingerprint identical on identical inputs");

    // Mutate kv_cache_mode
    {
        auto b = base;
        b.kv_cache_mode = "fp8";
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing kv_cache_mode changes fingerprint");
    }
    // Mutate max_seq_len
    {
        auto b = base;
        b.max_seq_len = 131072;
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing max_seq_len changes fingerprint");
    }
    // Mutate gpu_arch
    {
        auto b = base;
        b.gpu_arch = "sm_86";
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing gpu_arch changes fingerprint");
    }
    // Mutate lora_scale
    {
        auto b = base;
        b.lora_scale = 0.5f;
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing lora_scale changes fingerprint");
    }
    // Mutate vram_arena_mib
    {
        auto b = base;
        b.vram_arena_mib = 22000;
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing vram_arena_mib changes fingerprint");
    }
    // Mutate model file size
    {
        write_file_bytes(mdir / "model-00001.safetensors", std::string(2048, 'A'));
        auto b = make_base_fp_inputs(mdir);
        check(hf::mslot::compute_mslot_fingerprint(b) != fp0, "Changing model file size changes fingerprint");
    }
    // Mutate model file mtime (keeping same size)
    {
        write_file_bytes(mdir / "model-00001.safetensors", std::string(2048, 'A'));
        const auto fp_sz = hf::mslot::compute_mslot_fingerprint(make_base_fp_inputs(mdir));
        const auto old_ft = fs::last_write_time(mdir / "model-00001.safetensors");
        fs::last_write_time(mdir / "model-00001.safetensors", old_ft + std::chrono::seconds(5));
        const auto fp_mt = hf::mslot::compute_mslot_fingerprint(make_base_fp_inputs(mdir));
        check(fp_mt != fp_sz, "Changing model file mtime changes fingerprint");
    }

    // Directory path auto-resolution
    const fs::path cache_dir = root / "cache_dir";
    fs::create_directories(cache_dir);
    const std::string expected_name = "megaslot_" + hf::mslot::hex16(fp0) + ".mslot";
    check(fs::path(hf::mslot::resolve_mslot_path(cache_dir.string(), fp0)).filename().string() == expected_name,
          "Existing directory resolves to <dir>/megaslot_<fp16>.mslot");
    check(fs::path(hf::mslot::resolve_mslot_path((root / "future_dir/").string(), fp0)).filename().string() == expected_name,
          "Trailing '/' path resolves to <dir>/megaslot_<fp16>.mslot");
    check(fs::path(hf::mslot::resolve_mslot_path("C:\\cache\\mslot\\", fp0)).filename().string() == expected_name,
          "Trailing '\\' path resolves to <dir>/megaslot_<fp16>.mslot");
    check(hf::mslot::resolve_mslot_path((root / "exact.mslot").string(), fp0) == (root / "exact.mslot").string(),
          "Explicit file path kept verbatim");
}

void test_chunked_hasher_invariance() {
    std::vector<uint8_t> data(300000);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    hf::mslot::ChunkedPayloadHasher h1(65536);
    h1.update(data.data(), data.size());
    const auto d1 = h1.finalize();

    hf::mslot::ChunkedPayloadHasher h2(65536);
    size_t off = 0;
    const size_t steps[] = {13, 1000, 65536, 50000, 77777};
    size_t k = 0;
    while (off < data.size()) {
        const size_t take = std::min(steps[k % 5], data.size() - off);
        h2.update(data.data() + off, take);
        off += take;
        ++k;
    }
    const auto d2 = h2.finalize();
    check(d1 == d2, "ChunkedPayloadHasher is invariant across arbitrary chunk splits");
}

void test_roundtrip_relocation_and_corruption(const fs::path& root) {
    using namespace hf::mslot;

    const fs::path out_dir = root / "rt";
    fs::create_directories(out_dir);
    const std::string mslot_file = (out_dir / "arena.mslot").string();

    constexpr uint64_t kArenaCap = 256ULL * 1024ULL;
    constexpr uint64_t kWeightsEnd = 32ULL * 1024ULL;
    constexpr uint64_t kRtLoraOff = 64ULL * 1024ULL;
    constexpr uint64_t kRtLoraBytes = 8ULL * 1024ULL;
    constexpr uint64_t kMoeVramOff = 128ULL * 1024ULL;
    constexpr uint64_t kMoeVramRem = 64ULL * 1024ULL;
    constexpr uint64_t kMoeExpRelStart = 4ULL * 1024ULL;
    constexpr uint64_t kMoeExpRelEnd = 36ULL * 1024ULL;

    // Two distinct heap allocations guarantee old_base != new_base!
    std::vector<uint8_t> old_arena(kArenaCap, 0xCC);
    std::vector<uint8_t> new_arena(kArenaCap, 0x00);
    // Shift new_arena pointer relative to old_arena by allocating a spacer if needed.
    std::vector<uint8_t> spacer(4096, 0xAA);
    (void)spacer;
    check(static_cast<const void*>(old_arena.data()) != static_cast<const void*>(new_arena.data()),
          "Synthetic arena buffers have distinct base addresses (old_base != new_base)");

    // Fill static spans with deterministic patterns.
    for (uint64_t i = 0; i < kWeightsEnd; ++i) old_arena[i] = static_cast<uint8_t>((i * 37 + 3) & 0xFF);
    for (uint64_t i = 0; i < kRtLoraBytes; ++i) old_arena[kRtLoraOff + i] = static_cast<uint8_t>((i * 71 + 9) & 0xFF);
    for (uint64_t i = 0; i < (kMoeExpRelEnd - kMoeExpRelStart); ++i) {
        old_arena[kMoeVramOff + kMoeExpRelStart + i] = static_cast<uint8_t>((i * 19 + 55) & 0xFF);
    }

    MslotEngineMeta meta;
    meta.weights_end_off = kWeightsEnd;
    meta.moe_vram_off = kMoeVramOff;
    meta.moe_vram_rem = kMoeVramRem;
    meta.arena_capacity = kArenaCap;
    meta.arena_used_end = kMoeVramOff + kMoeVramRem;
    meta.has_exl3_backbone = 1u;
    meta.num_indexer_layers = 1;
    meta.blk_indexer_ordinal = {0};
    meta.moe_router_biases_host = {{-0.5f, 0.25f, -1.25f}};

    // Encode pointers relative to old_arena.data()
    check(encode_arena_ptr(old_arena.data() + 256, old_arena.data(), kWeightsEnd, meta.d_final_read_logit) &&
              encode_arena_ptr(old_arena.data() + 1024, old_arena.data(), kWeightsEnd, meta.d_final_norm_w) &&
              encode_arena_ptr(old_arena.data() + 4096, old_arena.data(), kWeightsEnd, meta.w_output.exl3.trellis) &&
              encode_arena_ptr(old_arena.data() + 8192, old_arena.data(), kWeightsEnd, meta.w_output.exl3.suh) &&
              encode_arena_ptr(old_arena.data() + 12288, old_arena.data(), kWeightsEnd, meta.w_output.exl3.svh),
          "encode_arena_ptr encodes old_arena offsets cleanly");
    meta.w_output.is_exl3 = 1u;
    meta.w_output.rows = 128;
    meta.w_output.cols = 128;
    meta.w_output.exl3.in_features = 128;
    meta.w_output.exl3.out_features = 128;
    meta.w_output.exl3.bits = 4;

    meta.blocks.resize(1);
    encode_arena_ptr(old_arena.data() + 16384, old_arena.data(), kWeightsEnd, meta.blocks[0].dsa_wq.ptr);
    meta.blocks[0].lora_slot_dsa_wq = 0;

    meta.rt_lora.present = 1u;
    meta.rt_lora.num_slots = 1;
    meta.rt_lora.max_rank = 16;
    meta.rt_lora.row_think_cap = 16;
    meta.rt_lora.arena_start_off = kRtLoraOff;
    meta.rt_lora.weights_arena_off = kRtLoraOff;
    meta.rt_lora.weights_bytes = kRtLoraBytes;
    meta.rt_lora.active_slots_arena_off = kRtLoraOff + kRtLoraBytes;
    meta.rt_lora.tmp_arena_off = kRtLoraOff + kRtLoraBytes + 256;
    meta.rt_lora.think_flags_arena_off = kRtLoraOff + kRtLoraBytes + 4096;
    meta.rt_lora.total_vram_bytes = kRtLoraBytes + 4352;
    meta.rt_lora.names = {"coder"};
    meta.rt_lora.scales = {0.0f, 1.0f};
    meta.rt_lora.phase_gates = {0u};
    meta.rt_lora.hashes = {{0, 0}, {11, 22}};
    meta.rt_lora.content_hashes = {{0, 0}, {33, 44}};
    meta.rt_lora.slot_tables.resize(2);
    meta.rt_lora.slot_tables[0].resize(1);
    meta.rt_lora.slot_tables[1].resize(1);
    encode_arena_ptr(old_arena.data() + kRtLoraOff + 512, old_arena.data(), kRtLoraOff + kRtLoraBytes,
                     meta.rt_lora.slot_tables[1][0].a);
    encode_arena_ptr(old_arena.data() + kRtLoraOff + 2048, old_arena.data(), kRtLoraOff + kRtLoraBytes,
                     meta.rt_lora.slot_tables[1][0].b);
    meta.rt_lora.slot_tables[1][0].rank = 16;

    meta.moe.present = 1u;
    meta.moe.exl3_mode = 1u;
    meta.moe.full_vram_exl3 = 1u;
    meta.moe.num_layers = 1;
    meta.moe.max_num_experts = 1;
    meta.moe.max_ff_dim = 128;
    meta.moe.experts_rel_start = kMoeExpRelStart;
    meta.moe.experts_rel_end = kMoeExpRelEnd;
    meta.moe.stats_total_experts = 1;
    meta.moe.stats_vram_slots = 1;
    meta.moe.layers.resize(1);
    meta.moe.layers[0].num_experts = 1;
    meta.moe.layers[0].ff_dim = 128;
    meta.moe.layers[0].num_vram_slots = 1;
    meta.moe.layers[0].expert_to_slot = {0};
    meta.moe.layers[0].experts.resize(1);
    meta.moe.layers[0].experts[0].in_vram = 1u;
    meta.moe.layers[0].experts[0].w1_bits = 4;
    meta.moe.layers[0].experts[0].w2_bits = 3;
    meta.moe.layers[0].experts[0].off_w1_t = kMoeVramOff + kMoeExpRelStart;
    meta.moe.layers[0].experts[0].off_w1_suh = kMoeVramOff + kMoeExpRelStart + 1024;
    meta.moe.layers[0].experts[0].off_w1_svh = kMoeVramOff + kMoeExpRelStart + 2048;
    meta.moe.layers[0].experts[0].off_w2_t = kMoeVramOff + kMoeExpRelStart + 4096;
    meta.moe.layers[0].experts[0].off_w2_suh = kMoeVramOff + kMoeExpRelStart + 5120;
    meta.moe.layers[0].experts[0].off_w2_svh = kMoeVramOff + kMoeExpRelStart + 6144;

    meta.spans = {
        {0, kWeightsEnd},
        {kRtLoraOff, kRtLoraBytes},
        {kMoeVramOff + kMoeExpRelStart, kMoeExpRelEnd - kMoeExpRelStart},
    };

    const Hash256 fp = blake3_256("test_fp", 7);

    // Save with tiny 32 KiB staging budget to exercise multi-chunk double-buffering across span boundaries.
    auto save_res = save_mslot_atomic(mslot_file, fp, meta, 32768, make_mem_callbacks(old_arena));
    check(save_res.ok && !has_tmp_files(out_dir),
          "save_mslot_atomic succeeds and leaves zero .tmp files");

    // Warm open + overlapped load with verify=1 into new_arena
    auto open_ok = open_and_validate_mslot(mslot_file, fp, kArenaCap);
    check(open_ok.status == MslotStatus::Hit, "open_and_validate_mslot returns Hit on valid file");

    auto load_res = load_mslot_spans_overlapped(
        open_ok.fd, open_ok.header, open_ok.meta.spans, 32768, /*verify_payload=*/true,
        make_mem_callbacks(new_arena));
    open_ok.close();
    check(load_res.ok, "load_mslot_spans_overlapped succeeds with verify=1");

    // Verify every single span byte matches identically AND uncached gap bytes stayed 0x00!
    const bool span0_ok = std::memcmp(old_arena.data(), new_arena.data(), kWeightsEnd) == 0;
    const bool span1_ok = std::memcmp(old_arena.data() + kRtLoraOff, new_arena.data() + kRtLoraOff, kRtLoraBytes) == 0;
    const bool span2_ok = std::memcmp(old_arena.data() + kMoeVramOff + kMoeExpRelStart,
                                      new_arena.data() + kMoeVramOff + kMoeExpRelStart,
                                      kMoeExpRelEnd - kMoeExpRelStart) == 0;
    bool gap_zero = true;
    for (uint64_t i = kWeightsEnd; i < kRtLoraOff; ++i) {
        if (new_arena[i] != 0x00) { gap_zero = false; break; }
    }
    check(span0_ok && span1_ok && span2_ok && gap_zero,
          "All 3 spans restored bit-exact and uncached gaps untouched");

    // Verify pointer relocation to new_arena.data() (non-zero base delta!)
    float* new_final_read = nullptr;
    const uint16_t* new_trellis = nullptr;
    const uint8_t* new_lora_a = nullptr;
    const bool reloc_ok =
        decode_arena_ptr<float>(open_ok.meta.d_final_read_logit, new_arena.data(), kWeightsEnd, 4, new_final_read) &&
        decode_arena_ptr_const<uint16_t>(open_ok.meta.w_output.exl3.trellis, new_arena.data(), kWeightsEnd, 2, new_trellis) &&
        decode_arena_ptr_const<uint8_t>(open_ok.meta.rt_lora.slot_tables[1][0].a, new_arena.data(),
                                        kRtLoraOff + kRtLoraBytes, 2, new_lora_a) &&
        new_final_read == reinterpret_cast<float*>(new_arena.data() + 256) &&
        new_trellis == reinterpret_cast<const uint16_t*>(new_arena.data() + 4096) &&
        new_lora_a == (new_arena.data() + kRtLoraOff + 512) &&
        std::memcmp(new_final_read, old_arena.data() + 256, 64) == 0;
    check(reloc_ok, "Pointer relocation maps old_arena offsets cleanly to new_arena base");

    // Reject out-of-bounds pointer decode
    MslotPtrRef bad_ptr{kWeightsEnd + 64, 1u};
    float* should_stay_null = nullptr;
    check(!decode_arena_ptr<float>(bad_ptr, new_arena.data(), kWeightsEnd, 4, should_stay_null),
          "decode_arena_ptr rejects out-of-bounds offset");

    // Helper to copy valid file, mutate bytes, and test clean error return.
    std::vector<uint8_t> raw;
    {
        std::ifstream ifs(mslot_file, std::ios::binary | std::ios::ate);
        raw.resize(static_cast<size_t>(ifs.tellg()));
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    auto write_vec = [&](const fs::path& p, const std::vector<uint8_t>& v) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
    };

    // Truncated file
    {
        auto v = raw;
        v.resize(v.size() - 1024);
        const fs::path p = out_dir / "trunc.mslot";
        write_vec(p, v);
        auto r = open_and_validate_mslot(p.string(), fp, kArenaCap);
        check(r.status == MslotStatus::SizeMismatch, "Truncated file returns SizeMismatch");
    }
    // Bad magic
    {
        auto v = raw;
        v[0] ^= 0xFF;
        const fs::path p = out_dir / "magic.mslot";
        write_vec(p, v);
        auto r = open_and_validate_mslot(p.string(), fp, kArenaCap);
        check(r.status == MslotStatus::BadMagic, "Corrupt magic returns BadMagic");
    }
    // Version mismatch
    {
        auto v = raw;
        uint32_t bad_ver = kMslotFormatVersion + 9;
        std::memcpy(v.data() + 8, &bad_ver, 4);
        const fs::path p = out_dir / "ver.mslot";
        write_vec(p, v);
        auto r = open_and_validate_mslot(p.string(), fp, kArenaCap);
        check(r.status == MslotStatus::VersionMismatch, "Version mismatch returns VersionMismatch");
    }
    // Fingerprint mismatch
    {
        Hash256 other_fp = fp;
        other_fp[0] ^= 0x01;
        auto r = open_and_validate_mslot(mslot_file, other_fp, kArenaCap);
        check(r.status == MslotStatus::FingerprintMismatch, "Fingerprint mismatch returns FingerprintMismatch");
    }
    // Corrupted metadata checksum
    {
        auto v = raw;
        v[sizeof(MslotHeader) + 5] ^= 0x55;
        const fs::path p = out_dir / "meta_corrupt.mslot";
        write_vec(p, v);
        auto r = open_and_validate_mslot(p.string(), fp, kArenaCap);
        check(r.status == MslotStatus::MetaCorrupt, "Corrupted metadata returns MetaCorrupt");
    }
    // Corrupted payload: fast mode (verify=0) passes header; verify=1 catches corruption!
    {
        auto v = raw;
        v.back() ^= 0x80;
        const fs::path p = out_dir / "pay_corrupt.mslot";
        write_vec(p, v);
        auto r0 = open_and_validate_mslot(p.string(), fp, kArenaCap);
        check(r0.status == MslotStatus::Hit, "Corrupt payload opens when verify=0 (header/meta intact)");
        std::vector<uint8_t> tmp_arena(kArenaCap, 0);
        auto l1 = load_mslot_spans_overlapped(
            r0.fd, r0.header, r0.meta.spans, 32768, /*verify_payload=*/true,
            make_mem_callbacks(tmp_arena));
        r0.close();
        check(!l1.ok && l1.status == MslotStatus::PayloadCorrupt,
              "Corrupt payload caught cleanly with verify=1 (PayloadCorrupt)");
    }
    // Simulated mid-write failure cleans up .tmp file and leaves existing target untouched
    {
        const fs::path fail_dir = root / "fail_save";
        fs::create_directories(fail_dir);
        const std::string target = (fail_dir / "partial.mslot").string();
        auto fr = save_mslot_atomic(
            target, fp, meta, 32768, make_mem_callbacks(old_arena),
            /*simulate_fail_after_bytes=*/16384);
        check(!fr.ok && !fs::exists(target) && !has_tmp_files(fail_dir),
              "Simulated write failure removes .tmp file and does not publish target");
    }
}

void test_v3_lora_identity_and_legacy_compat(const fs::path& root) {
    using namespace hf::mslot;

    static_assert(sizeof(MslotHeader) == 256, "MslotHeader must remain 256 bytes");
    check(kMslotFormatVersion == 3u && sizeof(MslotHeader) == 256,
          "mslot v3 format version is 3 and MslotHeader is 256 bytes");

    const fs::path dir = root / "v3_compat";
    fs::create_directories(dir);
    const fs::path mdir = dir / "model";
    write_file_bytes(mdir / "config.json", R"({"dim": 3072})");

    auto fpi = make_base_fp_inputs(mdir);
    fpi.has_slot0 = true;      fpi.slot0_fp = blake3_256("slot0_v1", 8);
    fpi.has_slot1 = true;      fpi.slot1_fp = blake3_256("slot1_v1", 8);
    fpi.has_slot2_cold = true; fpi.slot2_cold_fp = blake3_256("slot2_v1", 8);
    fpi.has_opdiag1 = true;    fpi.opdiag1_fp = blake3_256("opd1_v1", 7);
    fpi.has_opdiag2 = true;    fpi.opdiag2_fp = blake3_256("opd2_v1", 7);
    fpi.has_decensor = true;   fpi.decensor_fp = blake3_256("dec_v1", 6);

    const Hash256 fp_v3 = compute_mslot_fingerprint(fpi);
    const MslotV3LoraIdentity id_v3 = build_v3_lora_identity(fpi);

    // Every single one of the 6 fingerprints & flags must affect compute_mslot_fingerprint()
    {
        auto b = fpi; b.slot0_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing slot0_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.slot1_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing slot1_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.slot2_cold_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing slot2_cold_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.opdiag1_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing opdiag1_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.opdiag2_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing opdiag2_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.decensor_fp[0] ^= 1;
        check(compute_mslot_fingerprint(b) != fp_v3, "Changing decensor_fp changes v3 fingerprint");
    }
    {
        auto b = fpi; b.has_slot0 = false;
        check(compute_mslot_fingerprint(b) != fp_v3, "Toggling has_slot0 changes v3 fingerprint");
    }
    {
        auto b = fpi; b.has_slot1 = false;
        check(compute_mslot_fingerprint(b) != fp_v3, "Toggling has_slot1 changes v3 fingerprint");
    }
    {
        auto b = fpi; b.has_slot2_cold = false;
        check(compute_mslot_fingerprint(b) != fp_v3, "Toggling has_slot2_cold changes v3 fingerprint");
    }

    constexpr uint64_t kCap = 64ULL * 1024ULL;
    constexpr uint64_t kPay = 16ULL * 1024ULL;
    std::vector<uint8_t> old_arena(kCap, 0x11);
    std::vector<uint8_t> new_arena(kCap, 0x00);
    for (uint64_t i = 0; i < kPay; ++i) old_arena[i] = static_cast<uint8_t>((i * 43 + 7) & 0xFF);

    MslotEngineMeta meta;
    meta.weights_end_off = kPay;
    meta.arena_capacity = kCap;
    meta.arena_used_end = kPay;
    meta.rt_lora.present = 1u;
    meta.rt_lora.num_slots = 1;
    meta.rt_lora.max_rank = 8;
    meta.rt_lora.row_think_cap = 8;
    meta.rt_lora.has_slot0 = 1u;
    meta.rt_lora.slot0_name = "opsdc";
    meta.rt_lora.has_slot1 = 1u;
    meta.rt_lora.slot1_name = "living";
    meta.rt_lora.has_slot2_cold = 1u;
    meta.rt_lora.slot2_resident = {1u};
    meta.spans = {{0, kPay}};
    meta.v3_lora_id = id_v3;

    // 1. Save & reopen v3 with full 3-LoRA/OpDiag/Decensor identity
    const std::string p_v3 = (dir / "v3.mslot").string();
    auto sv3 = save_mslot_atomic(p_v3, fp_v3, meta, 32768, make_mem_callbacks(old_arena));
    check(sv3.ok, "save_mslot_atomic writes v3 file cleanly");

    auto op3 = open_and_validate_mslot(p_v3, fp_v3, kCap, &id_v3);
    check(op3.status == MslotStatus::Hit &&
              op3.header.format_version == 3u &&
              op3.header.v3_ext_bytes == kMslotV3ExtBytes &&
              op3.header.v3_flags == id_v3.flags &&
              op3.header.v3_slot0_fp == hash256_tag64(id_v3.slot0_fp) &&
              op3.header.v3_slot1_fp == hash256_tag64(id_v3.slot1_fp) &&
              op3.header.v3_slot2_cold_fp == hash256_tag64(id_v3.slot2_cold_fp) &&
              op3.header.v3_opdiag1_fp == hash256_tag64(id_v3.opdiag1_fp) &&
              op3.header.v3_opdiag2_fp == hash256_tag64(id_v3.opdiag2_fp) &&
              op3.header.v3_decensor_fp == hash256_tag64(id_v3.decensor_fp) &&
              op3.meta.v3_lora_id == id_v3 &&
              op3.meta.rt_lora.slot0_name == "opsdc" &&
              op3.meta.rt_lora.slot1_name == "living",
          "v3 header + full 256-bit 3-LoRA/OpDiag/Decensor identity roundtrips identically");

    // 2. Verify mismatch rejection for every single v3 identity slot (even with matching outer fp!)
    auto expect_v3_reject = [&](const MslotV3LoraIdentity& bad_id, const char* expected_reason, const char* msg) {
        auto r = open_and_validate_mslot(p_v3, fp_v3, kCap, &bad_id);
        check(r.status == MslotStatus::FingerprintMismatch && r.reason == expected_reason, msg);
    };
    { auto b = id_v3; b.slot0_fp[31] ^= 1;      expect_v3_reject(b, "slot0_fp_mismatch", "v3 rejects slot0_fp mismatch"); }
    { auto b = id_v3; b.slot1_fp[31] ^= 1;      expect_v3_reject(b, "slot1_fp_mismatch", "v3 rejects slot1_fp mismatch"); }
    { auto b = id_v3; b.slot2_cold_fp[31] ^= 1; expect_v3_reject(b, "slot2_cold_fp_mismatch", "v3 rejects slot2_cold_fp mismatch"); }
    { auto b = id_v3; b.opdiag1_fp[31] ^= 1;    expect_v3_reject(b, "opdiag1_fp_mismatch", "v3 rejects opdiag1_fp mismatch"); }
    { auto b = id_v3; b.opdiag2_fp[31] ^= 1;    expect_v3_reject(b, "opdiag2_fp_mismatch", "v3 rejects opdiag2_fp mismatch"); }
    { auto b = id_v3; b.decensor_fp[31] ^= 1;   expect_v3_reject(b, "decensor_fp_mismatch", "v3 rejects decensor_fp mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasSlot0;     expect_v3_reject(b, "slot0_presence_mismatch", "v3 rejects slot0 presence mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasSlot1;     expect_v3_reject(b, "slot1_presence_mismatch", "v3 rejects slot1 presence mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasSlot2Cold; expect_v3_reject(b, "slot2_cold_presence_mismatch", "v3 rejects slot2_cold presence mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasOpdiag1;   expect_v3_reject(b, "opdiag1_presence_mismatch", "v3 rejects opdiag1 presence mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasOpdiag2;   expect_v3_reject(b, "opdiag2_presence_mismatch", "v3 rejects opdiag2 presence mismatch"); }
    { auto b = id_v3; b.flags &= ~v3_flag::kHasDecensor;  expect_v3_reject(b, "decensor_presence_mismatch", "v3 rejects decensor presence mismatch"); }

    // 3. Verify header v3 tag tampering is caught as MetaCorrupt
    {
        std::vector<uint8_t> raw;
        std::ifstream ifs(p_v3, std::ios::binary | std::ios::ate);
        raw.resize(static_cast<size_t>(ifs.tellg()));
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        raw[offsetof(MslotHeader, v3_slot0_fp)] ^= 0x42u;
        const fs::path p_tamper = dir / "v3_tamper.mslot";
        std::ofstream ofs(p_tamper, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();
        auto rt = open_and_validate_mslot(p_tamper.string(), fp_v3, kCap, &id_v3);
        check(rt.status == MslotStatus::MetaCorrupt, "Tampered v3 header tag caught as MetaCorrupt");
    }

    // 4. Verify 100% backward compatibility with authentic .mslot v1 and v2 files
    const auto base_fpi = make_base_fp_inputs(mdir);
    const Hash256 fp_v1 = compute_mslot_fingerprint_versioned(base_fpi, kMslotFormatVersionV1);
    const Hash256 fp_v2 = compute_mslot_fingerprint_versioned(base_fpi, kMslotFormatVersionV2);

    const std::string p_v1 = (dir / "legacy_v1.mslot").string();
    const std::string p_v2 = (dir / "legacy_v2.mslot").string();
    MslotEngineMeta legacy_meta = meta;
    legacy_meta.v3_lora_id = {};
    auto sv1 = save_mslot_atomic(p_v1, fp_v1, legacy_meta, 32768, make_mem_callbacks(old_arena),
                                 std::numeric_limits<uint64_t>::max(), kMslotFormatVersionV1);
    auto sv2 = save_mslot_atomic(p_v2, fp_v2, legacy_meta, 32768, make_mem_callbacks(old_arena),
                                 std::numeric_limits<uint64_t>::max(), kMslotFormatVersionV2);
    check(sv1.ok && sv2.ok, "save_mslot_atomic emits authentic v1 and v2 legacy files");

    auto op1 = open_and_validate_mslot(p_v1, fp_v1, kCap);
    auto op2 = open_and_validate_mslot(p_v2, fp_v2, kCap);
    check(op1.status == MslotStatus::Hit && op1.header.format_version == 1u &&
              op1.meta.rt_lora.has_slot0 == 0u && !op1.meta.v3_lora_id.has_any(),
          "Legacy .mslot v1 opens cleanly (100% backward compatible)");
    check(op2.status == MslotStatus::Hit && op2.header.format_version == 2u &&
              op2.meta.rt_lora.has_slot0 == 1u && op2.meta.rt_lora.slot0_name == "opsdc" &&
              !op2.meta.v3_lora_id.has_any(),
          "Legacy .mslot v2 opens cleanly with v2 3-LoRA metadata preserved");

    // Legacy v1/v2 must be rejected when caller requires active v3 3-LoRA identity
    auto rej1 = open_and_validate_mslot(p_v1, fp_v1, kCap, &id_v3);
    auto rej2 = open_and_validate_mslot(p_v2, fp_v2, kCap, &id_v3);
    check(rej1.status == MslotStatus::FingerprintMismatch &&
              rej1.reason == "legacy_mslot_missing_v3_lora_identity" &&
              rej2.status == MslotStatus::FingerprintMismatch &&
              rej2.reason == "legacy_mslot_missing_v3_lora_identity",
          "Legacy v1/v2 rejected when v3 3-LoRA identity is requested");

    // Payload loads cleanly through mincore + fast chunk reader with aligned staging buffer
    MslotReadStats rstats{};
    auto aligned_cb = make_mem_callbacks(new_arena);
    aligned_cb.alloc_buf = [](size_t bytes) -> void* { return os_io::alloc_aligned_buf(bytes); };
    aligned_cb.free_buf = [](void* p) { os_io::free_aligned_buf(p); };
    auto ld3 = load_mslot_spans_overlapped(
        op3.fd, op3.header, op3.meta.spans, 32768, /*verify_payload=*/true,
        aligned_cb, op3.path, &rstats);
    op3.close();
    op1.close();
    op2.close();
    check(ld3.ok && std::memcmp(old_arena.data(), new_arena.data(), kPay) == 0,
          "v3 overlapped load with aligned staging & direct_path is bit-exact");
    check(rstats.direct_bytes + rstats.buffered_bytes == kPay,
          "MslotReadStats accounts for exact payload byte count");
#if defined(__linux__)
    check(rstats.residency_probed, "mincore residency probe supported and executed on Linux");
#endif
}

void test_mincore_and_fast_chunk_reader(const fs::path& root) {
    using namespace hf::mslot;

    const fs::path fpath = root / "chunk_test.bin";
    constexpr size_t kSize = (32u << 10) + 1234u; // 32 KiB + unaligned 1234 B tail
    std::vector<uint8_t> src(kSize);
    for (size_t i = 0; i < kSize; ++i) src[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);
    {
        std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(src.data()), static_cast<std::streamsize>(src.size()));
    }

    int fd_buf = os_io::open_read(fpath.string());
    int fd_dir = os_io::open_read_direct(fpath.string());
    check(fd_buf >= 0, "open_read succeeds on chunk_test.bin");

    // Aligned buffer + aligned offset + unaligned tail
    void* abuf = os_io::alloc_aligned_buf(kSize);
    check(abuf != nullptr && (reinterpret_cast<uintptr_t>(abuf) & 4095ULL) == 0,
          "alloc_aligned_buf returns 4096-byte aligned buffer");
    uint64_t d_bytes = 0, b_bytes = 0;
    const bool ok1 = os_io::pread_chunk_fast(
        fd_buf, fd_dir, abuf, kSize, 0, fd_dir >= 0, &d_bytes, &b_bytes, 16u << 10);
    check(ok1 && std::memcmp(abuf, src.data(), kSize) == 0 && (d_bytes + b_bytes == kSize),
          "pread_chunk_fast handles aligned head + unaligned tail bit-exact");

    // Unaligned offset falls back transparently to buffered pread
    uint64_t d2 = 0, b2 = 0;
    std::vector<uint8_t> ubuf(4096, 0);
    const bool ok2 = os_io::pread_chunk_fast(
        fd_buf, fd_dir, ubuf.data(), 4096, 333, fd_dir >= 0, &d2, &b2, 16u << 10);
    check(ok2 && d2 == 0 && b2 == 4096 && std::memcmp(ubuf.data(), src.data() + 333, 4096) == 0,
          "pread_chunk_fast falls back cleanly to buffered on unaligned offset");

    // Warm page-cache probe via mincore (just read the whole file via buffered path above)
    auto res_info = os_io::probe_file_residency(fd_buf, 0, kSize, 0.50);
#if defined(__linux__)
    check(res_info.supported && res_info.total_pages >= 8,
          "probe_file_residency reports valid Linux mincore page stats");
#else
    check(!res_info.supported && !res_info.is_warm,
          "probe_file_residency returns clean unsupported fallback on non-Linux");
#endif

    os_io::free_aligned_buf(abuf);
    os_io::close_fd(fd_dir);
    os_io::close_fd(fd_buf);
}

} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "megaslot_mslot_arena_cache_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    test_registry_and_cli();
    test_fingerprint_and_path_resolution(root);
    test_chunked_hasher_invariance();
    test_roundtrip_relocation_and_corruption(root);
    test_v3_lora_identity_and_legacy_compat(root);
    test_mincore_and_fast_chunk_reader(root);

    fs::remove_all(root, ec);
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
