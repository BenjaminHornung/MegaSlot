// ============================================================================
// R10-3: CPU ASan+UBSan Test for Lossless .clm v2 Zstd-3 Framed Container
// ----------------------------------------------------------------------------
// Verifies:
//   1. SHA-256 (FIPS 180-4 vectors), IEEE CRC32, and ULEB128 varint round-trip.
//   2. Bit-exact round-trip across empty, small, binary, and multi-frame files
//      (both in-memory and on-disk, both raw fallback and Zstd-3 codec).
//   3. Content-addressed file deduplication (SHA-256 + exact byte check).
//   4. Front-coded LCP sorted path manifest compression ratio.
//   5. O(1) frame-seek random-access single-file & byte-range reads.
//   6. Full corruption detection (header, frame table, manifest, frame payload,
//      truncation).
//   7. Real Zstd-3 compression ratio (>= 4.0x) on nefon/include/*.hpp headers!
// ============================================================================

#include "nemochonk_clm_zstd.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace clmz = hf::nemochonk::clm_zstd;
namespace fs   = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

static std::string to_hex(const clmz::Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) {
        s.push_back(kHex[(b >> 4) & 0xFu]);
        s.push_back(kHex[b & 0xFu]);
    }
    return s;
}

static void test_hashes_and_varint() {
    std::printf("--- Test 1: SHA-256, IEEE CRC32, and ULEB128 varint ---\n");
    CHECK(to_hex(clmz::sha256("", 0)) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty string vector");
    CHECK(to_hex(clmz::sha256("abc", 3)) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc' vector");
    const std::string v3 =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    CHECK(to_hex(clmz::sha256(v3.data(), v3.size())) ==
              "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
          "SHA-256 112-byte multi-block vector");

    CHECK(clmz::crc32_ieee("123456789", 9) == 0xCBF43926u, "IEEE CRC32 '123456789' vector");

    const uint64_t vals[] = {0ULL, 1ULL, 127ULL, 128ULL, 16383ULL, 16384ULL,
                             0xFFFFFFFFULL, 0x123456789ABCDEF0ULL, UINT64_MAX};
    for (uint64_t v : vals) {
        std::vector<uint8_t> buf;
        clmz::append_uvarint(buf, v);
        size_t pos = 0ULL;
        uint64_t out = 0ULL;
        CHECK(clmz::read_uvarint(buf.data(), buf.size(), pos, out) &&
                  pos == buf.size() && out == v,
              "ULEB128 varint round-trip");
    }

    // Truncated varint must fail cleanly.
    const uint8_t bad_vi[2] = {0x80u, 0x80u};
    size_t pos = 0ULL;
    uint64_t out = 0ULL;
    CHECK(!clmz::read_uvarint(bad_vi, sizeof(bad_vi), pos, out), "truncated varint rejected");
    std::printf("  libzstd.so.1 dynamically loaded: %s\n", clmz::zstd_available() ? "YES" : "NO (raw fallback)");
}

static void test_roundtrip_dedup_and_modes() {
    std::printf("--- Test 2 & 3: Round-trip bit-exactness & content-addressed dedup ---\n");
    std::mt19937 rng(0x103C1722u);
    std::vector<uint8_t> random_blob(150000ULL);
    for (auto& b : random_blob) b = static_cast<uint8_t>(rng() & 0xFFu);

    std::string text_blob;
    for (int i = 0; i < 4000; ++i) {
        text_blob += "line_" + std::to_string(i) + ": const uint32_t value = 0xDEADBEEFu;\n";
    }

    std::string dup_payload(64ULL * 1024ULL, 'A');
    for (size_t i = 0ULL; i < dup_payload.size(); ++i) {
        dup_payload[i] = static_cast<char>('a' + (i % 26ULL));
    }

    for (bool force_raw : {true, false}) {
        clmz::WriterOptions opts{};
        opts.frame_size         = 64u * 1024u;
        opts.zstd_level         = 3;
        opts.force_uncompressed = force_raw;
        clmz::ArchiveWriter writer(opts);

        CHECK(writer.add_directory("src/empty_dir"), "add_directory");
        CHECK(writer.add_file("src/empty.txt", ""), "add empty file");
        CHECK(writer.add_file("src/one.bin", "Z"), "add 1-byte file");
        CHECK(writer.add_file("\\src\\win\\text.cpp", text_blob), "add windows-normalized path");
        CHECK(writer.add_file("src/random.bin", random_blob), "add incompressible random blob");

        // 20 identical 64 KiB files under different paths -> 19 exact dedup aliases!
        for (int i = 0; i < 20; ++i) {
            CHECK(writer.add_file("dup/copy_" + std::to_string(i) + ".txt", dup_payload),
                  "add duplicate file");
        }

        std::vector<uint8_t> archive;
        clmz::ArchiveStats st{};
        std::string err;
        CHECK(writer.write_to_buffer(archive, &st, &err), "write_to_buffer succeeded");
        CHECK(st.dir_count == 1ULL, "dir_count == 1");
        CHECK(st.file_count == 24ULL, "file_count == 24");
        CHECK(st.dedup_alias_files == 19ULL, "19 exact dedup aliases");
        CHECK(st.dedup_saved_bytes == 19ULL * dup_payload.size(),
              "dedup_saved_bytes == 19 * 64 KiB");
        CHECK(st.unique_blobs == 5ULL, "5 unique blobs (empty, one, text, random, dup)");

        if (!force_raw && clmz::zstd_available()) {
            CHECK(st.used_zstd && st.zstd_frames > 0ULL, "Zstd-3 frames produced");
            // Random blob frame(s) should gracefully stay Raw if Zstd can't shrink them.
            CHECK(st.raw_frames > 0ULL, "incompressible frame stored raw");
        } else if (force_raw) {
            CHECK(!st.used_zstd && st.zstd_frames == 0ULL, "force_uncompressed produced raw only");
        }

        // Write to disk & verify both open_memory and open_file.
        const fs::path tmp_path = fs::temp_directory_path() /
                                  (force_raw ? "test_clm_zstd_raw.clmz" : "test_clm_zstd_z3.clmz");
        CHECK(writer.write_to_file(tmp_path.string(), nullptr, &err), "write_to_file succeeded");

        for (int mode = 0; mode < 2; ++mode) {
            clmz::ArchiveReader reader;
            const bool opened = (mode == 0)
                ? reader.open_memory(archive.data(), archive.size(), &err)
                : reader.open_file(tmp_path.string(), &err);
            CHECK(opened, "ArchiveReader open succeeded");
            CHECK(reader.header().version == clmz::kFormatVersion, "header version == 2");
            CHECK(reader.header().dedup_saved_bytes == 19ULL * dup_payload.size(),
                  "header dedup_saved_bytes exact");
            CHECK(reader.contains("src/empty_dir") && reader.find_entry("src/empty_dir")->is_dir(),
                  "directory entry preserved");

            std::vector<uint8_t> got;
            CHECK(reader.read_file("src/empty.txt", got, &err) && got.empty(), "empty file exact");
            CHECK(reader.read_file("src/one.bin", got, &err) && got.size() == 1ULL && got[0] == 'Z',
                  "1-byte file exact");
            CHECK(reader.read_file("src/win/text.cpp", got, &err) &&
                      got.size() == text_blob.size() &&
                      std::memcmp(got.data(), text_blob.data(), text_blob.size()) == 0,
                  "text file bit-exact");
            CHECK(reader.read_file("src/random.bin", got, &err) &&
                      got == random_blob,
                  "random binary file bit-exact");
            for (int i = 0; i < 20; ++i) {
                CHECK(reader.read_file("dup/copy_" + std::to_string(i) + ".txt", got, &err) &&
                          got.size() == dup_payload.size() &&
                          std::memcmp(got.data(), dup_payload.data(), dup_payload.size()) == 0,
                      "dedup alias reads back bit-exact");
            }
            CHECK(!reader.read_file("src/empty_dir", got, &err), "read_file on dir fails");
            CHECK(!reader.read_file("nonexistent/file.txt", got, &err), "missing file fails");
        }
        std::error_code ec;
        fs::remove(tmp_path, ec);
    }
    std::printf("  dedup verified: 20x 64 KiB -> 1 unique blob (saved %llu KiB)\n",
                static_cast<unsigned long long>((19ULL * dup_payload.size()) / 1024ULL));
}

static void test_front_coded_manifest_and_random_access() {
    std::printf("--- Test 4 & 5: Front-coded manifest & O(1) frame-seek random access ---\n");
    clmz::WriterOptions opts{};
    opts.frame_size = 64u * 1024u;
    opts.zstd_level = 3;
    clmz::ArchiveWriter writer(opts);

    constexpr int kNumFiles = 500;
    size_t naive_path_bytes = 0ULL;
    std::vector<std::string> paths;
    std::vector<std::string> contents;
    paths.reserve(kNumFiles);
    contents.reserve(kNumFiles);

    for (int i = 0; i < kNumFiles; ++i) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "workspaces/dev/ai/cai/nefon/include/subsystem_%02d/module_%03d.hpp",
                      i / 25, i);
        std::string p(buf);
        naive_path_bytes += p.size() + 1ULL;
        std::string c = "// header " + std::to_string(i) + "\n";
        c.reserve(2600);
        for (int line = 0; line < 40; ++line) {
            c += "inline constexpr int kConst_" + std::to_string(i) + "_" +
                 std::to_string(line) + " = " + std::to_string(i * 100 + line) + ";\n";
        }
        CHECK(writer.add_file(p, c), "add manifest test file");
        paths.push_back(std::move(p));
        contents.push_back(std::move(c));
    }

    // Add a large 180 KiB file spanning multiple 64 KiB frames for cross-boundary range reads.
    std::string big;
    big.reserve(180000);
    for (int i = 0; i < 6000; ++i) {
        big += "0123456789abcdef_row_" + std::to_string(100000 + i) + "\n";
    }
    CHECK(writer.add_file("workspaces/dev/ai/cai/big_table.txt", big), "add multi-frame file");

    std::vector<uint8_t> archive;
    clmz::ArchiveStats st{};
    std::string err;
    CHECK(writer.write_to_buffer(archive, &st, &err), "write multi-frame archive");
    CHECK(st.frame_count >= 16ULL, "archive has >= 16 independent frames");
    CHECK(st.manifest_comp_bytes < naive_path_bytes / 3ULL,
          "front-coded manifest achieves >= 3x savings vs naive paths");

    clmz::ArchiveReader reader;
    CHECK(reader.open_memory(archive.data(), archive.size(), &err), "open multi-frame archive");

    // Single small file read touches EXACTLY 1 (or at most 2 if on seam) frame!
    std::vector<uint8_t> got;
    size_t single_frame_hits = 0ULL;
    for (int i = 0; i < kNumFiles; i += 25) {
        CHECK(reader.read_file(paths[static_cast<size_t>(i)], got, &err), "random-access read_file");
        CHECK(got.size() == contents[static_cast<size_t>(i)].size() &&
                  std::memcmp(got.data(), contents[static_cast<size_t>(i)].data(), got.size()) == 0,
              "random-access file bit-exact");
        CHECK(reader.last_frames_read() <= 2ULL, "O(1) seek touches <= 2 frames");
        if (reader.last_frames_read() == 1ULL) ++single_frame_hits;
    }
    CHECK(single_frame_hits > 10ULL, "majority of small file reads touch EXACT 1 frame");

    // Byte-range read inside big_table.txt (1000 B inside 1 frame).
    CHECK(reader.read_range("workspaces/dev/ai/cai/big_table.txt", 1024ULL, 1000ULL, got, &err),
          "in-frame byte-range read");
    CHECK(reader.last_frames_read() == 1ULL, "1000 B in-frame range touches EXACT 1 frame");
    CHECK(got.size() == 1000ULL &&
              std::memcmp(got.data(), big.data() + 1024ULL, 1000ULL) == 0,
          "in-frame byte-range bit-exact");

    // Cross-boundary byte-range read crossing a 64 KiB frame seam.
    const auto* big_e = reader.find_entry("workspaces/dev/ai/cai/big_table.txt");
    CHECK(big_e != nullptr, "big_table entry found");
    CHECK(reader.read_range("workspaces/dev/ai/cai/big_table.txt", 60000ULL, 16000ULL, got, &err),
          "cross-boundary byte-range read");
    CHECK(reader.last_frames_read() <= 2ULL, "cross-seam range touches <= 2 frames");
    CHECK(got.size() == 16000ULL &&
              std::memcmp(got.data(), big.data() + 60000ULL, 16000ULL) == 0,
          "cross-boundary byte-range bit-exact");

    std::printf(
        "  manifest: naive_paths=%zu B -> raw_frontcoded=%zu B -> stored=%zu B (%.2fx vs raw_man, %.2fx vs naive_paths), "
        "frames=%zu, single_frame_hits=%zu/20\n",
        naive_path_bytes, st.manifest_raw_bytes, st.manifest_comp_bytes,
        st.manifest_compression_ratio(),
        static_cast<double>(naive_path_bytes) / static_cast<double>(st.manifest_comp_bytes),
        st.frame_count, single_frame_hits);
}

static void test_corruption_detection() {
    std::printf("--- Test 6: Corruption detection ---\n");
    clmz::WriterOptions opts{};
    opts.frame_size = 64u * 1024u;
    clmz::ArchiveWriter writer(opts);
    std::string payload(140000ULL, 'X');
    for (size_t i = 0ULL; i < payload.size(); ++i) {
        payload[i] = static_cast<char>('!' + ((i * 7ULL) % 90ULL));
    }
    CHECK(writer.add_file("a/data.txt", payload), "add data.txt");
    std::vector<uint8_t> good;
    clmz::ArchiveStats st{};
    std::string err;
    CHECK(writer.write_to_buffer(good, &st, &err), "write good archive");

    clmz::ArchiveReader r;
    CHECK(r.open_memory(good.data(), good.size(), &err), "open good archive");
    const uint64_t ft_off  = r.header().frame_table_offset;
    const uint64_t man_off = r.header().manifest_offset;
    const uint64_t f0_off  = r.frames()[0].comp_offset;
    r.close();

    // (a) Corrupt header byte.
    {
        auto bad = good;
        bad[16] ^= 0x01u;
        err.clear();
        CHECK(!r.open_memory(bad.data(), bad.size(), &err) && !err.empty(),
              "header corruption rejected");
    }
    // (b) Corrupt frame table byte.
    {
        auto bad = good;
        bad[static_cast<size_t>(ft_off)] ^= 0x40u;
        err.clear();
        CHECK(!r.open_memory(bad.data(), bad.size(), &err) && !err.empty(),
              "frame table corruption rejected");
    }
    // (c) Corrupt manifest byte.
    {
        auto bad = good;
        bad[static_cast<size_t>(man_off)] ^= 0x08u;
        err.clear();
        CHECK(!r.open_memory(bad.data(), bad.size(), &err) && !err.empty(),
              "manifest corruption rejected");
    }
    // (d) Corrupt compressed frame payload byte.
    {
        auto bad = good;
        bad[static_cast<size_t>(f0_off + 2ULL)] ^= 0xFFu;
        CHECK(r.open_memory(bad.data(), bad.size(), &err), "open still succeeds (lazy frame check)");
        std::vector<uint8_t> out;
        err.clear();
        CHECK(!r.read_file("a/data.txt", out, &err) && !err.empty(),
              "frame payload corruption caught on read");
    }
    // (e) Truncated archive.
    {
        err.clear();
        CHECK(!r.open_memory(good.data(), 64ULL, &err) && !err.empty(),
              "truncated header rejected");
        err.clear();
        CHECK(!r.open_memory(good.data(), good.size() - 4ULL, &err) && !err.empty(),
              "truncated manifest rejected");
    }
}

static void test_real_headers_compression(const std::string& include_dir_arg) {
    std::printf("--- Test 7: Real Zstd-3 compression on nefon/include/*.hpp ---\n");
    std::vector<fs::path> candidates;
    if (!include_dir_arg.empty()) candidates.emplace_back(include_dir_arg);
    candidates.emplace_back(fs::path(__FILE__).parent_path().parent_path() / "include");
    candidates.emplace_back("nefon/include");
    candidates.emplace_back("../include");
    candidates.emplace_back("include");

    fs::path inc_dir;
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_directory(c, ec)) {
            inc_dir = c;
            break;
        }
    }
    CHECK(!inc_dir.empty(), "located nefon/include directory");
    if (inc_dir.empty()) return;

    std::vector<fs::path> hpp_files;
    for (const auto& de : fs::directory_iterator(inc_dir)) {
        if (de.is_regular_file() && de.path().extension() == ".hpp") {
            hpp_files.push_back(de.path());
        }
    }
    std::sort(hpp_files.begin(), hpp_files.end());
    CHECK(!hpp_files.empty(), "found .hpp headers to pack");

    clmz::WriterOptions opts{};
    opts.frame_size = clmz::kDefaultFrameSize; // 256 KiB
    opts.zstd_level = 3;
    clmz::ArchiveWriter writer(opts);

    std::vector<std::pair<std::string, std::string>> packed;
    for (const auto& p : hpp_files) {
        const std::string arc_path = "nefon/include/" + p.filename().string();
        CHECK(writer.add_file_from_disk(arc_path, p.string()), "add_file_from_disk (.hpp)");
        packed.emplace_back(arc_path, p.string());
    }

    std::vector<uint8_t> archive;
    clmz::ArchiveStats st{};
    std::string err;
    CHECK(writer.write_to_buffer(archive, &st, &err), "write real headers archive");

    clmz::ArchiveReader reader;
    CHECK(reader.open_memory(archive.data(), archive.size(), &err), "open real headers archive");

    // Verify 100% bit-exact round-trip of every single header!
    std::vector<uint8_t> got;
    for (const auto& [arc_path, disk_path] : packed) {
        std::ifstream ifs(disk_path, std::ios::binary | std::ios::ate);
        const std::streamoff sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> orig(static_cast<size_t>(std::max<std::streamoff>(0, sz)));
        if (sz > 0) ifs.read(reinterpret_cast<char*>(orig.data()), sz);
        CHECK(reader.read_file(arc_path, got, &err) && got == orig,
              "real header round-trip bit-exact");
    }

    const double ratio = st.overall_compression_ratio();
    std::printf(
        "  [REAL nefon/include/*.hpp] files=%zu, raw=%.2f MiB (%llu B) -> clmz2=%.2f MiB (%llu B), "
        "ratio=%.2fx (-%.1f%%), frames=%zu (zstd=%zu, raw=%zu), manifest=%zu -> %zu B (%.2fx)\n",
        st.file_count,
        static_cast<double>(st.raw_payload_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.raw_payload_bytes),
        static_cast<double>(st.archive_total_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.archive_total_bytes),
        ratio,
        (1.0 - 1.0 / ratio) * 100.0,
        st.frame_count, st.zstd_frames, st.raw_frames,
        st.manifest_raw_bytes, st.manifest_comp_bytes,
        st.manifest_compression_ratio());

    if (clmz::zstd_available()) {
        CHECK(st.used_zstd, "real header archive used libzstd.so.1");
        CHECK(ratio >= 4.0, "real Zstd-3 compression ratio on nefon/include/*.hpp >= 4.0x");
    } else {
        CHECK(ratio > 0.90, "raw fallback archive overhead bounded");
    }
}

int main(int argc, char** argv) {
    const std::string inc_dir = (argc >= 2) ? std::string(argv[1]) : std::string();
    test_hashes_and_varint();
    test_roundtrip_dedup_and_modes();
    test_front_coded_manifest_and_random_access();
    test_corruption_detection();
    test_real_headers_compression(inc_dir);
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
