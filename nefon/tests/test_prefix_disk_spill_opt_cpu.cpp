// W9B-7 CPU Unit Test Suite (0% GPU):
//   1. R10-3 Lossless Payload Compression (zero-tail elision + dynamic libzstd.so.1)
//   2. Backward-compatible v2 uncompressed & mixed v2/v3 directory round-trips
//   3. R10-3 Stale model_fp pruner safety (active, locked, non-hex, symlink, user files)
//   4. R10-4 Fast parallel boot scan, skip sibling scan, and async sibling scan thread safety
//
// Compile & run (Linux/WSL2, 0% GPU):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" g++ -std=c++20 -O2 -Wall -Wextra -Werror
//     -fsanitize=address,undefined -Inefon/include -Inefon/third_party
//     nefon/csrc/runtime/prefix_disk_spill.cpp nefon/tests/test_prefix_disk_spill_opt_cpu.cpp
//     -pthread -ldl -o /tmp/w9b7_test && HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/w9b7_test

#include "env_compat.hpp"
#include "prefix_disk_spill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utime.h>
#include <vector>

using namespace hf;
namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", what);
    }
}

Hash128 mk_hash(uint64_t seed, uint64_t idx = 0) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL ^ (idx + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 30;
    x *= 0x94D049BB133111EBULL;
    return Hash128{x ^ 0x123456789ABCDEF0ULL, (x << 13) | (x >> 51)};
}

std::string hex128_local(Hash128 h) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

std::string unique_tmp_dir(const char* tag) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return (fs::temp_directory_path() /
            (std::string("w9b7_spill_opt_") + tag + "_" + std::to_string(::getpid()) + "_" + std::to_string(ns)))
        .string();
}

// Synthetic EDEN 0x74238 KV payload (exact 718,848 B geometry from R10-3):
//   - 9 layers x 256 tok x 240 B K4V2 (bytes [224..239] = 16 B/tok dead zero = 36,864 B)
//   - 8 layers x 256 tok x 72 B INT4 idx
//   - 1 MTP layer x 256 tok x 72 B INT4 idx = 18,432 B trailing dead zero
std::vector<uint8_t> mk_eden_kv_payload(uint64_t seed) {
    constexpr size_t kKv8Layers = 9 * 256 * 240;
    constexpr size_t kDsaIdx    = 8 * 256 * 72;
    constexpr size_t kMtpIdx    = 1 * 256 * 72;
    constexpr size_t kTotal     = kKv8Layers + kDsaIdx + kMtpIdx; // 718,848 B
    std::vector<uint8_t> buf(kTotal, 0);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    for (size_t row = 0; row < 9 * 256; ++row) {
        uint8_t* r = buf.data() + row * 240;
        // FP16-like scale bytes (low entropy high byte) + K4V2 codes
        for (size_t i = 0; i < 16; ++i) {
            r[i] = static_cast<uint8_t>((i & 1u) ? (0x38u + (rng() & 0x3u)) : (rng() & 0xFFu));
        }
        // Semi-structured nibble codes with occasional duplicate rows
        const bool dup = (row >= 16 && (row % 11) == 0);
        if (dup) {
            std::memcpy(r, buf.data() + (row - 8) * 240, 224);
        } else {
            for (size_t i = 16; i < 224; ++i) {
                r[i] = static_cast<uint8_t>(rng() & 0x7Fu);
            }
        }
        // Bytes [224..239] remain 0x00 (dead zero lane = 36,864 B total)
    }
    for (size_t i = 0; i < kDsaIdx; ++i) {
        buf[kKv8Layers + i] = static_cast<uint8_t>((i * 13u + seed) & 0x3Fu);
    }
    // Trailing kMtpIdx (18,432 B) remains 0x00 (dead zero tail)
    return buf;
}

void clear_spill_env() {
    hf::env::unset("NEFON_SPILL_FAST_INIT");
    hf::env::unset("NEFON_SPILL_SCAN_THREADS");
    hf::env::unset("NEFON_SPILL_SKIP_SIBLING_SCAN");
    hf::env::unset("NEFON_SPILL_ASYNC_SIBLING_SCAN");
    hf::env::unset("NEFON_SPILL_PRUNE_STALE_FP");
    hf::env::unset("NEFON_SPILL_STALE_MAX_AGE_HOURS");
    hf::env::unset("NEFON_SPILL_ZSTD");
    hf::env::unset("NEFON_SPILL_ZSTD_LEVEL");
}

void set_file_mtime_age_sec(const fs::path& p, int64_t age_sec) {
    const time_t t = static_cast<time_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() - age_sec);
    struct utimbuf ub{};
    ub.actime = t;
    ub.modtime = t;
    (void)::utime(p.string().c_str(), &ub);
}

void set_tree_mtime_age_sec(const fs::path& root, int64_t age_sec) {
    std::error_code ec;
    for (const auto& ent : fs::recursive_directory_iterator(root, ec)) {
        if (!ec) set_file_mtime_age_sec(ent.path(), age_sec);
    }
    set_file_mtime_age_sec(root, age_sec);
}

bool read_u32_at(const std::string& path, size_t off, uint32_t& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    f.read(reinterpret_cast<char*>(&out), sizeof(out));
    return f.good();
}

bool flip_byte_at(const std::string& path, size_t off, uint8_t mask = 0x01) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    char b = 0;
    f.read(&b, 1);
    if (!f) return false;
    b = static_cast<char>(static_cast<uint8_t>(b) ^ mask);
    f.seekp(static_cast<std::streamoff>(off), std::ios::beg);
    f.write(&b, 1);
    f.flush();
    return f.good();
}

// ---------------------------------------------------------------------------
// Test 1: Lossless payload compression helper (zero-tail + dynamic libzstd)
// ---------------------------------------------------------------------------
void test_compression_helper() {
    std::printf("  [1/4] compression_helper...\n");
    const bool has_zstd = PrefixDiskSpill::spill_zstd_available();
    std::printf("        libzstd.so.1 dynamically loaded: %s\n", has_zstd ? "YES" : "NO");

    // 1a. EDEN-like 718,848 B payload round-trip (zstd enabled if present)
    const auto eden = mk_eden_kv_payload(42);
    check(eden.size() == 718848, "eden payload exact 718,848 B");
    std::vector<uint8_t> blob;
    check(PrefixDiskSpill::compress_payload(eden.data(), eden.size(), blob, 1, /*allow_zstd=*/true),
          "compress_payload succeeds on EDEN KV");
    const double ratio = static_cast<double>(eden.size()) / static_cast<double>(blob.size());
    std::printf("        EDEN KV: %zu B -> %zu B (%.2fx)\n", eden.size(), blob.size(), ratio);
    if (has_zstd) {
        check(ratio >= 1.5, "EDEN KV zstd-1 ratio >= 1.5x");
    } else {
        check(blob.size() <= eden.size() - 18432 + PrefixDiskSpill::COMP_ENVELOPE_BYTES,
              "EDEN KV raw zero-tail strips trailing 18,432 B");
    }
    // Fill dst with non-zero sentinel to verify zero-tail is actively cleared!
    std::vector<uint8_t> out(eden.size(), 0xCC);
    PrefixDiskSpill::CompCodec used_codec = PrefixDiskSpill::CompCodec::Raw;
    check(PrefixDiskSpill::decompress_payload(blob.data(), blob.size(), out.data(), out.size(), &used_codec),
          "decompress_payload succeeds on EDEN KV");
    check(out == eden, "EDEN KV round-trip is bit-exact");
    if (has_zstd) {
        check(used_codec == PrefixDiskSpill::CompCodec::Zstd, "EDEN KV selected Zstd codec");
    }

    // 1b. Zero-tail-only mode (allow_zstd = false) strips exact 18,432 B trailing zeros
    std::vector<uint8_t> raw_blob;
    check(PrefixDiskSpill::compress_payload(eden.data(), eden.size(), raw_blob, 1, /*allow_zstd=*/false),
          "zero-tail-only compress succeeds on EDEN KV");
    check(raw_blob.size() == PrefixDiskSpill::COMP_ENVELOPE_BYTES + (eden.size() - 18432),
          "zero-tail-only exact stripped size");
    std::fill(out.begin(), out.end(), 0xAA);
    check(PrefixDiskSpill::decompress_payload(raw_blob.data(), raw_blob.size(), out.data(), out.size(), &used_codec) &&
              used_codec == PrefixDiskSpill::CompCodec::Raw && out == eden,
          "zero-tail-only round-trip is bit-exact with dirty dst");

    // 1c. All-zero payload compresses to just the 32-byte envelope
    std::vector<uint8_t> zeros(718848, 0);
    std::vector<uint8_t> zblob;
    check(PrefixDiskSpill::compress_payload(zeros.data(), zeros.size(), zblob, 1, true) &&
              zblob.size() == PrefixDiskSpill::COMP_ENVELOPE_BYTES,
          "all-zero payload compresses to 32-byte envelope");
    std::fill(out.begin(), out.end(), 0xFF);
    check(PrefixDiskSpill::decompress_payload(zblob.data(), zblob.size(), out.data(), out.size()) && out == zeros,
          "all-zero payload round-trip clears dirty dst");

    // 1d. Incompressible random bytes return false (never expand on disk!)
    std::vector<uint8_t> rand_buf(65536);
    std::mt19937 rng(999);
    for (auto& b : rand_buf) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint8_t> rblob;
    check(!PrefixDiskSpill::compress_payload(rand_buf.data(), rand_buf.size(), rblob, 1, true, false),
          "incompressible payload returns false (no expansion)");

    // 1e. Corruption rejection (magic, codec, raw_bytes, body bit-flip, truncated)
    std::vector<uint8_t> bad = blob;
    bad[0] ^= 0xFFu;
    check(!PrefixDiskSpill::decompress_payload(bad.data(), bad.size(), out.data(), out.size()),
          "rejects bad envelope magic");
    bad = blob;
    bad[4] = 99;
    check(!PrefixDiskSpill::decompress_payload(bad.data(), bad.size(), out.data(), out.size()),
          "rejects unknown codec");
    bad = blob;
    bad[bad.size() - 1] ^= 0x01u;
    check(!PrefixDiskSpill::decompress_payload(bad.data(), bad.size(), out.data(), out.size()),
          "rejects bit-flipped body checksum");
    check(!PrefixDiskSpill::decompress_payload(blob.data(), blob.size() - 1, out.data(), out.size()),
          "rejects truncated envelope/body");
    check(!PrefixDiskSpill::decompress_payload(blob.data(), blob.size(), out.data(), out.size() - 1),
          "rejects mismatched expected_raw_bytes");
}

// ---------------------------------------------------------------------------
// Test 2: Backward-compatible v2 & v3 mixed directory round-trips
// ---------------------------------------------------------------------------
void test_mixed_v2_v3_persistence() {
    std::printf("  [2/4] mixed_v2_v3_persistence...\n");
    clear_spill_env();
    const std::string dir = unique_tmp_dir("v2v3");
    fs::remove_all(dir);

    constexpr size_t KV_SZ = 718848;
    constexpr size_t ST_SZ = 65536;
    const Hash128 h_v2_kv = mk_hash(10, 1);
    const Hash128 h_v2_st = mk_hash(10, 2);
    const Hash128 h_v3_kv = mk_hash(10, 3);
    const Hash128 h_v3_st = mk_hash(10, 4);
    const Hash128 h_v3_bad = mk_hash(10, 5);
    const auto kv_v2 = mk_eden_kv_payload(1);
    const auto kv_v3 = mk_eden_kv_payload(2);
    const auto kv_bad = mk_eden_kv_payload(3);
    std::vector<uint8_t> st_v2(ST_SZ, 0x22), st_v3(ST_SZ, 0x00);
    std::memset(st_v3.data(), 0x55, ST_SZ / 2); // trailing 50% zero

    PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256; km.has_exact_mask = true; km.exact_mask[0] = 0xCAFEULL;
    PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256; sm.ple_last_ids[0] = 77;

    // Phase A: write legacy v2 uncompressed (default NEFON_SPILL_ZSTD=0)
    {
        PrefixDiskSpill sp;
        check(sp.init(dir, 64ULL << 20, KV_SZ, ST_SZ, 0x74238u, 0xAAA111ULL), "v2 init");
        check(!sp.zstd_enabled(), "zstd disabled by default");
        sp.enqueue_kv(h_v2_kv, km, kv_v2.data(), KV_SZ);
        sp.enqueue_state(h_v2_st, sm, st_v2.data(), ST_SZ);
        check(sp.flush(), "v2 flush");
        sp.release();
    }
    const std::string p_v2_kv = dir + "/kv/" + hex128_local(h_v2_kv) + ".kv";
    uint32_t ver_v2 = 0;
    check(read_u32_at(p_v2_kv, 4, ver_v2) && ver_v2 == PrefixDiskSpill::FORMAT_VER, "v2 header version == 2");
    check(fs::file_size(p_v2_kv) == 136 + KV_SZ, "v2 file is exact uncompressed size");

    // Phase B: enable NEFON_SPILL_ZSTD=1, read v2, write v3
    hf::env::set("NEFON_SPILL_ZSTD", "1");
    hf::env::set("NEFON_SPILL_ZSTD_LEVEL", "1");
    const std::string p_v3_kv = dir + "/kv/" + hex128_local(h_v3_kv) + ".kv";
    const std::string p_v3_st = dir + "/st/" + hex128_local(h_v3_st) + ".st";
    const std::string p_v3_bad = dir + "/kv/" + hex128_local(h_v3_bad) + ".kv";
    {
        PrefixDiskSpill sp;
        check(sp.init(dir, 64ULL << 20, KV_SZ, ST_SZ, 0x74238u, 0xAAA111ULL), "v3 init");
        check(sp.zstd_enabled(), "zstd enabled via env");
        std::vector<uint8_t> rd(KV_SZ, 0xDD);
        PrefixDiskSpill::KvDiskMeta out_km{};
        check(sp.read_kv(h_v2_kv, rd.data(), KV_SZ, &out_km) && rd == kv_v2 && out_km.exact_mask[0] == 0xCAFEULL,
              "v2 KV reads bit-exact when NEFON_SPILL_ZSTD=1");
        sp.enqueue_kv(h_v3_kv, km, kv_v3.data(), KV_SZ);
        sp.enqueue_state(h_v3_st, sm, st_v3.data(), ST_SZ);
        sp.enqueue_kv(h_v3_bad, km, kv_bad.data(), KV_SZ);
        check(sp.flush(), "v3 flush");
        sp.release();
    }
    uint32_t ver_v3 = 0, ver_v3_st = 0;
    check(read_u32_at(p_v3_kv, 4, ver_v3) && ver_v3 == PrefixDiskSpill::FORMAT_VER_ZSTD, "v3 KV header version == 3");
    check(read_u32_at(p_v3_st, 4, ver_v3_st) && ver_v3_st == PrefixDiskSpill::FORMAT_VER_ZSTD, "v3 ST header version == 3");
    check(fs::file_size(p_v3_kv) < 136 + KV_SZ, "v3 KV strictly smaller on disk");
    check(fs::file_size(p_v3_st) < 1128 + ST_SZ, "v3 ST strictly smaller on disk");

    // Flip 1 bit in v3 compressed body -> must be rejected & deleted on read!
    check(flip_byte_at(p_v3_bad, 136 + PrefixDiskSpill::COMP_ENVELOPE_BYTES + 12, 0x04), "corrupted v3 body");

    // Phase C: disable NEFON_SPILL_ZSTD=0, confirm BOTH v2 and v3 still read 100% bit-exact!
    clear_spill_env();
    {
        PrefixDiskSpill sp;
        check(sp.init(dir, 64ULL << 20, KV_SZ, ST_SZ, 0x74238u, 0xAAA111ULL), "mixed reload with zstd=0");
        check(sp.num_kv_entries() == 3 && sp.num_state_entries() == 2, "all mixed v2+v3 entries indexed");
        std::vector<uint8_t> rd_kv(KV_SZ, 0xEE), rd_st(ST_SZ, 0xEE);
        PrefixDiskSpill::StateDiskMeta out_sm{};
        check(sp.read_kv(h_v2_kv, rd_kv.data(), KV_SZ) && rd_kv == kv_v2, "v2 KV intact after reload");
        std::fill(rd_kv.begin(), rd_kv.end(), 0xEE);
        check(sp.read_kv(h_v3_kv, rd_kv.data(), KV_SZ) && rd_kv == kv_v3, "v3 KV reads bit-exact even with zstd=0");
        check(sp.read_state(h_v3_st, rd_st.data(), ST_SZ, &out_sm) && rd_st == st_v3 && out_sm.ple_last_ids[0] == 77,
              "v3 ST reads bit-exact even with zstd=0");
        check(!sp.read_kv(h_v3_bad, rd_kv.data(), KV_SZ) && !fs::exists(p_v3_bad) && !sp.has_kv(h_v3_bad),
              "corrupted v3 KV rejected, deleted, and evicted");
        sp.release();
    }
    fs::remove_all(dir);
    clear_spill_env();
}

// ---------------------------------------------------------------------------
// Test 3: Stale model_fp pruner safety & opt-in env hook
// ---------------------------------------------------------------------------
void test_stale_fp_pruner() {
    std::printf("  [3/4] stale_fp_pruner...\n");
    clear_spill_env();
    const std::string root = unique_tmp_dir("prune");
    fs::remove_all(root);
    const std::string active_dir = root + "/aaaaaaaaaaaaaaaa";
    const std::string old_dir    = root + "/bbbbbbbbbbbbbbbb";
    const std::string locked_dir = root + "/cccccccccccccccc";
    const std::string fresh_dir  = root + "/dddddddddddddddd";
    const std::string nonhex_dir = root + "/not_a_fp_dir_xyz";
    const std::string outside_dir = root + "_outside";
    const std::string symlink_dir = root + "/eeeeeeeeeeeeeeee";

    constexpr size_t KV = 8192;
    constexpr size_t ST = 16384;
    std::vector<uint8_t> kv(KV, 0x11), st(ST, 0x22);
    PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;

    auto seed_dir = [&](const std::string& d, uint64_t fp, uint64_t seed) {
        PrefixDiskSpill s;
        if (!s.init(d, 8ULL << 20, KV, ST, 0, fp, false)) return false;
        s.enqueue_kv(mk_hash(seed, 1), km, kv.data(), KV);
        s.enqueue_kv(mk_hash(seed, 2), km, kv.data(), KV);
        const bool ok = s.flush();
        s.release();
        return ok;
    };

    check(seed_dir(active_dir, 0xAAA, 100), "seed active_dir");
    check(seed_dir(old_dir,    0xBBB, 200), "seed old_dir");
    check(seed_dir(locked_dir, 0xCCC, 300), "seed locked_dir");
    check(seed_dir(fresh_dir,  0xDDD, 400), "seed fresh_dir");

    // Non-hex sibling dir & unrelated file inside old_dir & symlink pointing outside
    fs::create_directories(nonhex_dir + "/kv");
    { std::ofstream f(nonhex_dir + "/kv/keep.kv"); f << "keep"; }
    const std::string old_user_file = old_dir + "/notes.txt";
    { std::ofstream f(old_user_file); f << "user notes"; }
    fs::create_directories(outside_dir + "/kv");
    const std::string outside_file = outside_dir + "/kv/outside.kv";
    { std::ofstream f(outside_file); f << "do not touch"; }
    fs::create_directory_symlink(outside_dir, symlink_dir);

    // Lock locked_dir externally
    int lfd = ::open((locked_dir + "/.lock").c_str(), O_CREAT | O_RDWR, 0644);
    check(lfd >= 0 && ::flock(lfd, LOCK_EX | LOCK_NB) == 0, "external lock acquired on locked_dir");

    // Backdate active_dir, old_dir, locked_dir to 72 hours ago; keep fresh_dir recent (1 hour ago)
    const int64_t now_s = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    set_tree_mtime_age_sec(active_dir, 72 * 3600);
    set_tree_mtime_age_sec(old_dir,    72 * 3600);
    set_tree_mtime_age_sec(locked_dir, 72 * 3600);
    set_tree_mtime_age_sec(fresh_dir,  1 * 3600);

    {
        PrefixDiskSpill sp;
        check(sp.init(active_dir, 8ULL << 20, KV, ST, 0, 0xAAA, true), "active_dir init");
        // Age-based prune (48h): old_dir MUST be pruned; active, locked, fresh, non-hex, symlink, notes.txt survive!
        const auto pr1 = sp.prune_stale_sibling_fps(/*keep_max_bytes=*/0, /*max_age_hours=*/48, now_s);
        check(pr1.dirs_pruned == 1 && pr1.bytes_reclaimed >= 2 * KV,
              "age prune reclaimed exact 1 stale sibling dir");
        check(!fs::exists(old_dir + "/kv/" + hex128_local(mk_hash(200, 1)) + ".kv"),
              "old_dir spill files removed");
        check(fs::exists(old_user_file), "unrelated user file inside old_dir preserved");
        check(fs::exists(active_dir + "/kv/" + hex128_local(mk_hash(100, 1)) + ".kv"),
              "active_dir NEVER pruned even when older than max_age_hours");
        check(fs::exists(locked_dir + "/kv/" + hex128_local(mk_hash(300, 1)) + ".kv"),
              "locked_dir NEVER pruned");
        check(fs::exists(fresh_dir + "/kv/" + hex128_local(mk_hash(400, 1)) + ".kv"),
              "fresh_dir survives 48h age prune");
        check(fs::exists(nonhex_dir + "/kv/keep.kv"), "non-hex sibling dir untouched");
        check(fs::exists(outside_file) && fs::is_symlink(symlink_dir),
              "symlink sibling dir never followed or deleted");

        // Now force keep_max_bytes = 1: fresh_dir MUST be pruned, active_dir & locked_dir STILL survive!
        const auto pr2 = sp.prune_stale_sibling_fps(/*keep_max_bytes=*/1, /*max_age_hours=*/48, now_s);
        check(pr2.dirs_pruned == 1 && pr2.bytes_reclaimed >= 2 * KV,
              "keep_max_bytes pruned fresh_dir oldest-first");
        check(!fs::exists(fresh_dir + "/kv/" + hex128_local(mk_hash(400, 1)) + ".kv"),
              "fresh_dir spill files removed under keep_max_bytes");
        check(fs::exists(active_dir + "/kv/" + hex128_local(mk_hash(100, 1)) + ".kv"),
              "active_dir NEVER pruned even with keep_max_bytes=1");
        check(fs::exists(locked_dir + "/kv/" + hex128_local(mk_hash(300, 1)) + ".kv"),
              "locked_dir NEVER pruned even with keep_max_bytes=1");
        sp.release();
    }

    // Opt-in env NEFON_SPILL_PRUNE_STALE_FP=1 on init()
    const std::string old2_dir = root + "/ffffffffffffffff";
    check(seed_dir(old2_dir, 0xFFF, 500), "seed old2_dir");
    set_tree_mtime_age_sec(old2_dir, 5 * 3600);
    hf::env::set("NEFON_SPILL_PRUNE_STALE_FP", "1");
    hf::env::set("NEFON_SPILL_STALE_MAX_AGE_HOURS", "2");
    {
        PrefixDiskSpill sp;
        check(sp.init(active_dir, 8ULL << 20, KV, ST, 0, 0xAAA, true), "init with NEFON_SPILL_PRUNE_STALE_FP=1");
        check(!fs::exists(old2_dir), "opt-in env prune removed stale sibling dir before scan");
        check(sp.has_kv(mk_hash(100, 1)), "active_dir intact after env auto-prune");
        sp.release();
    }

    if (lfd >= 0) { (void)::flock(lfd, LOCK_UN); ::close(lfd); }
    clear_spill_env();
    fs::remove_all(root);
    fs::remove_all(outside_dir);
}

// ---------------------------------------------------------------------------
// Test 4: Fast parallel init, skip sibling scan & async sibling scan
// ---------------------------------------------------------------------------
void test_parallel_and_async_init() {
    std::printf("  [4/4] parallel_and_async_init...\n");
    clear_spill_env();
    const std::string root = unique_tmp_dir("par");
    fs::remove_all(root);
    const std::string cur_dir = root + "/1111111111111111";
    const std::string sib_dir = root + "/2222222222222222";

    constexpr size_t KV = 4096;
    constexpr size_t ST = 8192;
    constexpr int N_KV = 256;
    constexpr int N_ST = 64;
    constexpr int N_SESS = 64;
    std::vector<uint8_t> kv(KV, 0x33), st(ST, 0x44);
    PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
    PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;

    // Seed active dir + sibling dir
    {
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, false), "seed cur");
        for (int i = 0; i < N_KV; ++i) s.enqueue_kv(mk_hash(1, i), km, kv.data(), KV);
        for (int i = 0; i < N_ST; ++i) s.enqueue_state(mk_hash(2, i), sm, st.data(), ST);
        check(s.flush(), "flush cur");
        for (int i = 0; i < N_SESS; ++i) {
            s.record_session(mk_hash(3, i), {mk_hash(1, i * 4), mk_hash(1, i * 4 + 1)}, {mk_hash(2, i)}, 1000 + i);
        }
        s.release();
    }
    {
        PrefixDiskSpill s;
        check(s.init(sib_dir, 64ULL << 20, KV, ST, 0, 0x2222ULL, false), "seed sib");
        for (int i = 0; i < 64; ++i) s.enqueue_kv(mk_hash(11, i), km, kv.data(), KV);
        check(s.flush(), "flush sib");
        for (int i = 0; i < 16; ++i) {
            s.record_session(mk_hash(13, i), {mk_hash(11, i * 4)}, {}, 5000 + i);
        }
        s.release();
    }

    // Add 1 foreign-magic .sess (MUST survive) and 1 corrupt known-magic .sess (MUST be deleted)
    const std::string foreign_sess = cur_dir + "/sessions/foreign_magic.sess";
    const std::string corrupt_sess = cur_dir + "/sessions/corrupt_known.sess";
    {
        uint32_t bad_magic = 0xDEADBEEFu;
        std::ofstream f(foreign_sess, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&bad_magic), sizeof(bad_magic));
        std::string pad(64, 'X');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    // Verify NEFON_SPILL_FAST_INIT defaults to 1 (ON) when unset
    {
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, false), "default fast_init init");
        check(s.fast_init_enabled(), "NEFON_SPILL_FAST_INIT defaults to 1 when unset");
        s.release();
    }

    // Sequential baseline (explicit NEFON_SPILL_FAST_INIT=0 opt-out)
    hf::env::set("NEFON_SPILL_FAST_INIT", "0");
    uint64_t seq_bytes = 0;
    size_t seq_kv = 0, seq_st = 0, seq_sess = 0;
    {
        auto t0 = std::chrono::steady_clock::now();
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, true), "seq init");
        check(!s.fast_init_enabled(), "NEFON_SPILL_FAST_INIT=0 disables fast_init");
        auto t1 = std::chrono::steady_clock::now();
        seq_kv = s.num_kv_entries();
        seq_st = s.num_state_entries();
        seq_sess = s.num_sessions();
        seq_bytes = s.total_bytes();
        std::printf("        seq init: %.2f ms (kv=%zu st=%zu sess=%zu bytes=%llu)\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    seq_kv, seq_st, seq_sess, static_cast<unsigned long long>(seq_bytes));
        s.release();
    }
    check(seq_kv == N_KV && seq_st == N_ST && seq_sess == N_SESS + 16, "seq counts exact");

    // Corrupt known-magic .sess right before parallel init test
    {
        struct SessHdr {
            uint32_t magic, version;
            uint64_t leaf_hi, leaf_lo;
            int64_t last_used_unix;
            uint64_t model_fp;
            uint32_t kv_layout_tag, n_blocks, n_states, reserved;
            uint64_t payload_checksum;
        } h{};
        h.magic = PrefixDiskSpill::SESSION_MAGIC;
        h.version = PrefixDiskSpill::SESSION_VER;
        h.n_blocks = 1;
        h.payload_checksum = 0x1234ULL;
        std::ofstream f(corrupt_sess, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }

    // Parallel init (NEFON_SPILL_FAST_INIT=1, 4 threads)
    hf::env::set("NEFON_SPILL_FAST_INIT", "1");
    hf::env::set("NEFON_SPILL_SCAN_THREADS", "4");
    {
        auto t0 = std::chrono::steady_clock::now();
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, true), "parallel init");
        auto t1 = std::chrono::steady_clock::now();
        check(s.fast_init_enabled(), "fast_init_enabled() == true");
        check(s.num_kv_entries() == seq_kv && s.num_state_entries() == seq_st &&
                  s.num_sessions() == seq_sess && s.total_bytes() == seq_bytes,
              "parallel init produces 100% identical index counts & total_bytes");
        std::printf("        par init (4T): %.2f ms (exact match)\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
        check(fs::exists(foreign_sess), "parallel init preserves foreign-magic .sess");
        check(!fs::exists(corrupt_sess), "parallel init deletes corrupt known-magic .sess");
        std::vector<uint8_t> rd(KV, 0);
        check(s.read_kv(mk_hash(1, 0), rd.data(), KV) && rd == kv, "parallel init KV readable bit-exact");
        s.release();
    }

    // Skip sibling scan (NEFON_SPILL_SKIP_SIBLING_SCAN=1)
    hf::env::set("NEFON_SPILL_SKIP_SIBLING_SCAN", "1");
    {
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, true), "skip_sibling init");
        check(s.skip_sibling_scan(), "skip_sibling_scan() == true");
        check(s.num_sessions() == N_SESS && s.total_bytes() < seq_bytes,
              "skip_sibling skips sibling sessions & bytes");
        s.release();
    }

    // Async sibling scan (NEFON_SPILL_ASYNC_SIBLING_SCAN=1) with concurrent foreground activity
    hf::env::unset("NEFON_SPILL_SKIP_SIBLING_SCAN");
    hf::env::set("NEFON_SPILL_ASYNC_SIBLING_SCAN", "1");
    {
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, true), "async_sibling init");
        // Immediately exercise foreground reads/writes/sessions while background sibling scan runs!
        std::vector<uint8_t> rd(KV, 0);
        check(s.read_kv(mk_hash(1, 5), rd.data(), KV) && rd == kv, "async_sibling active KV immediately readable");
        s.enqueue_kv(mk_hash(99, 1), km, kv.data(), KV);
        s.record_session(mk_hash(99, 1), {mk_hash(99, 1)}, {}, 9000);
        s.flush();
        s.wait_background_tasks();
        check(s.num_sessions() == N_SESS + 16 + 1, "async_sibling merged all sibling + concurrent sessions");
        check(s.total_bytes() > seq_bytes, "async_sibling merged sibling + concurrent bytes");
        s.release();
    }

    // Rapid init + release stress under ASan/UBSan
    for (int iter = 0; iter < 5; ++iter) {
        PrefixDiskSpill s;
        check(s.init(cur_dir, 64ULL << 20, KV, ST, 0, 0x1111ULL, true), "rapid async init/release");
        s.release();
    }

    clear_spill_env();
    fs::remove_all(root);
}

} // namespace

int main() {
    std::printf("=== W9B-7 PrefixDiskSpill Optimization Suite (0%% GPU) ===\n");
    test_compression_helper();
    test_mixed_v2_v3_persistence();
    test_stale_fp_pruner();
    test_parallel_and_async_init();
    std::printf("=== W9B-7 Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
