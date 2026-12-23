// megaslot-clm-pack: standalone CPU Tier-2 --clm-cold offline packer.
//
// Packs arbitrary files/directories losslessly into a .clm container that the
// NemoChonk server can attach as a Tier-2 cold backing store via
// --clm-cold-path (ClmSidecar::attach_cold_tier2). The 64 MiB Tier-1 in-RAM
// cap (ClmConfig::max_capacity = 1M records) does NOT apply: Tier-2 is
// read-only mmap, so containers of any size are valid.
//
// Container layout (byte-compatible with nefon/include/nemochonk_clm_sidecar.hpp):
//   [0..63]    ClmHeader (magic NFCLM01, version 1, checksum_fnv64, ...)
//   [64..]     N x 64-byte ClmRecord slots, sorted by tag64 ascending.
//
// Each record slot carries 56 bytes of pack payload in bytes [8..63]; bytes
// [0..7] (tag64) hold the little-endian chunk sequence number so the slots
// are naturally sorted by tag64 and pass attach_cold_tier2 sortedness check.
//
// Pack payload (reassembled from record bytes [8..63] in tag64 order):
//   0   8   magic NFPCK01
//   8   4   format version (uint32 LE) = 1
//   12  4   num_entries (uint32 LE)
//   16  8   manifest_bytes (uint64 LE)
//   24  8   payload_bytes (uint64 LE)
//   32  8   manifest_hash (uint64 LE, FNV-1a-64 of manifest section)
//   40  8   payload_hash (uint64 LE, FNV-1a-64 of payload section)
//   48  16  reserved (zero)
//   64  ... manifest section
//   ... ... payload section: concatenated file contents
//
// Manifest entry (packed, little-endian):
//   path_len uint32 LE, path UTF-8 bytes, entry_type uint8 (0=file,1=dir),
//   pad 3 bytes, file_size uint64 LE, file_hash uint64 LE, data_offset uint64 LE
//
// Build: g++ -std=c++20 -O2 -I nefon/include nefon/tools/megaslot_clm_pack.cpp -o /tmp/megaslot-clm-pack
// Pure CPU. Zero GPU. Zero fork/system/popen.

#include "nemochonk_clm_sidecar.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using hf::nemochonk::ClmHeader;
using hf::nemochonk::ClmRecord;
using hf::nemochonk::kClmMagic;
using hf::nemochonk::kClmFormatVersion;
using hf::nemochonk::clm_compute_checksum;
using hf::nemochonk::clm_fnv1a64;

namespace {

constexpr char kPackMagic[8] = {'N','F','P','C','K','0','1','\0'};
constexpr uint32_t kPackVersion = 1u;
constexpr size_t kPackHeaderBytes = 64;
constexpr size_t kRecordPayloadBytes = 56;
constexpr size_t kStreamChunkBytes = 4ull << 20;
constexpr uint8_t kEntryFile = 0;
constexpr uint8_t kEntryDir = 1;
const char* kVersionString = "1.0.0";

void put_u32le(std::string& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}
void put_u64le(std::string& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}
void put_u8(std::string& out, uint8_t v) { out.push_back(static_cast<char>(v)); }

bool get_u32le(const uint8_t*& p, const uint8_t* end, uint32_t& v) {
    if (static_cast<size_t>(end - p) < 4) return false;
    v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    p += 4; return true;
}
bool get_u64le(const uint8_t*& p, const uint8_t* end, uint64_t& v) {
    if (static_cast<size_t>(end - p) < 8) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    p += 8; return true;
}
bool get_u8(const uint8_t*& p, const uint8_t* end, uint8_t& v) {
    if (p >= end) return false;
    v = *p++; return true;
}

struct Fnv1a64 {
    uint64_t h = 0xCBF29CE484222325ULL;
    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) { h ^= static_cast<uint64_t>(p[i]); h *= 0x100000001B3ULL; }
    }
    uint64_t final() const noexcept { return h; }
};

struct Options {
    std::vector<std::string> inputs;
    std::string out_path, verify_path, extract_dir;
    std::vector<std::string> excludes;
    bool clm_cold = false, dry_run = false, self_test = false;
    bool show_help = false, show_version = false;
    uint64_t max_mib = 0;
};

void print_usage(FILE* f) {
    std::fprintf(f,
        "megaslot-clm-pack %s - standalone CPU Tier-2 --clm-cold offline packer\n"
        "Usage:\n"
        "  megaslot-clm-pack [options] <input1> [input2 ...]\n"
        "  megaslot-clm-pack --verify <file.clm>\n"
        "  megaslot-clm-pack --extract <dir> --verify <file.clm>\n"
        "  megaslot-clm-pack --self-test\n"
        "Options:\n"
        "  --out <file.clm>       Output .clm container (required for pack)\n"
        "  --clm-cold             Tier-2 cold container: bypasses 64 MiB Tier-1 cap\n"
        "  --verify <file.clm>    Verify integrity + lossless round-trip\n"
        "  --extract <dir>        With --verify: also extract to <dir>\n"
        "  --dry-run              Stats only, no output written\n"
        "  --max-mib <N>          Abort if output exceeds N MiB (0=unlimited)\n"
        "  --exclude <pattern>    Comma-separated skip patterns (default: .git,node_modules,__pycache__)\n"
        "  --self-test            Internal byte-exact round-trip self-test\n"
        "  --help, -h             Show this help\n"
        "  --version              Show version\n",
        kVersionString);
}

bool parse_args(int argc, char** argv, Options& opt, std::string& err) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    opt.excludes = {".git", "node_modules", "__pycache__"};
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&](std::string& dst) -> bool {
            if (i + 1 >= args.size()) { err = "missing value for " + a; return false; }
            dst = args[++i]; return true;
        };
        if (a == "--out") { if (!next(opt.out_path)) return false; }
        else if (a == "--clm-cold") { opt.clm_cold = true; }
        else if (a == "--verify") { if (!next(opt.verify_path)) return false; }
        else if (a == "--extract") { if (!next(opt.extract_dir)) return false; }
        else if (a == "--dry-run") { opt.dry_run = true; }
        else if (a == "--max-mib") {
            std::string v; if (!next(v)) return false;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0') { err = "invalid --max-mib: " + v; return false; }
            opt.max_mib = static_cast<uint64_t>(n);
        }
        else if (a == "--exclude") {
            std::string v; if (!next(v)) return false;
            opt.excludes.clear();
            size_t pos = 0;
            while (pos <= v.size()) {
                const size_t comma = v.find(',', pos);
                const std::string tok = v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) opt.excludes.push_back(tok);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (a == "--self-test") { opt.self_test = true; }
        else if (a == "--help" || a == "-h") { opt.show_help = true; return true; }
        else if (a == "--version") { opt.show_version = true; return true; }
        else if (!a.empty() && a[0] == '-') { err = "unknown option: " + a; return false; }
        else { opt.inputs.push_back(a); }
    }
    return true;
}

struct FileEntry {
    fs::path abs_path;
    std::string rel_path;
    uint64_t size = 0;
    bool is_dir = false;
};

bool is_excluded(const std::string& rel, const std::vector<std::string>& excludes) {
    for (const auto& ex : excludes) if (rel.find(ex) != std::string::npos) return true;
    return false;
}

bool collect_inputs(const std::vector<std::string>& inputs,
                    const std::vector<std::string>& excludes,
                    std::vector<FileEntry>& out, std::string& err) {
    for (const auto& input : inputs) {
        std::error_code ec;
        const fs::path root(input);
        if (!fs::exists(root, ec) || ec) { err = "input not found: " + input; return false; }
        if (fs::is_symlink(root, ec)) { err = "input is a symlink: " + input; return false; }
        const fs::path root_abs = fs::absolute(root, ec);
        if (ec) { err = "failed to resolve path: " + input; return false; }
        const bool root_is_dir = fs::is_directory(root_abs, ec);
        const fs::path base = root_is_dir ? root_abs : root_abs.parent_path();
        if (root_is_dir) {
            fs::recursive_directory_iterator it(root_abs, fs::directory_options::skip_permission_denied, ec);
            if (ec) { err = "failed to iterate: " + input + ": " + ec.message(); return false; }
            for (const auto& de : it) {
                std::error_code ec2;
                if (de.is_symlink(ec2)) continue;
                const bool is_dir = de.is_directory(ec2);
                const bool is_file = de.is_regular_file(ec2);
                if (!is_dir && !is_file) continue;
                const fs::path rel = fs::relative(de.path(), base, ec2);
                if (ec2) continue;
                const std::string rel_str = rel.generic_string();
                if (rel_str.empty() || rel_str == ".") continue;
                if (is_excluded(rel_str, excludes)) { if (is_dir) it.disable_recursion_pending(); continue; }
                FileEntry fe;
                fe.abs_path = de.path(); fe.rel_path = rel_str; fe.is_dir = is_dir;
                if (is_file) {
                    fe.size = static_cast<uint64_t>(de.file_size(ec2));
                    if (ec2) { err = "failed to stat: " + de.path().string(); return false; }
                }
                out.push_back(std::move(fe));
            }
        } else if (fs::is_regular_file(root_abs, ec)) {
            FileEntry fe;
            fe.abs_path = root_abs;
            fe.rel_path = root_abs.filename().generic_string();
            fe.size = static_cast<uint64_t>(fs::file_size(root_abs, ec));
            if (ec) { err = "failed to stat: " + input; return false; }
            if (!is_excluded(fe.rel_path, excludes)) out.push_back(std::move(fe));
        } else { err = "not a file or directory: " + input; return false; }
    }
    std::sort(out.begin(), out.end(), [](const FileEntry& a, const FileEntry& b) { return a.rel_path < b.rel_path; });
    out.erase(std::unique(out.begin(), out.end(), [](const FileEntry& a, const FileEntry& b) { return a.rel_path == b.rel_path; }), out.end());
    return true;
}

std::string build_manifest(const std::vector<FileEntry>& entries,
                           const std::vector<uint64_t>& file_hashes,
                           const std::vector<uint64_t>& data_offsets) {
    std::string m;
    for (size_t i = 0; i < entries.size(); ++i) {
        const FileEntry& fe = entries[i];
        put_u32le(m, static_cast<uint32_t>(fe.rel_path.size()));
        m.append(fe.rel_path);
        put_u8(m, fe.is_dir ? kEntryDir : kEntryFile);
        m.append(3, '\0');
        put_u64le(m, fe.is_dir ? 0 : fe.size);
        put_u64le(m, fe.is_dir ? 0 : file_hashes[i]);
        put_u64le(m, fe.is_dir ? 0 : data_offsets[i]);
    }
    return m;
}

// ---- .clm container writer (streaming, bounded memory) ----
bool write_clm_container_streaming(const std::string& out_path,
                                   const std::string& pack_header,
                                   const std::string& manifest,
                                   const std::string& payload_tmp,
                                   uint64_t payload_bytes,
                                   uint64_t max_bytes,
                                   std::string& err) {
    const uint64_t total_payload = static_cast<uint64_t>(pack_header.size()) +
                                   manifest.size() + payload_bytes;
    const uint64_t num_records =
        (total_payload + kRecordPayloadBytes - 1) / kRecordPayloadBytes;
    const uint64_t total_container =
        sizeof(ClmHeader) + num_records * sizeof(ClmRecord);

    if (max_bytes > 0 && total_container > max_bytes) {
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "output %" PRIu64 " bytes exceeds cap %" PRIu64, total_container, max_bytes);
        err = buf;
        return false;
    }

    std::vector<char> chunk_buf(kStreamChunkBytes);

    Fnv1a64 model_hasher;
    model_hasher.update(pack_header.data(), pack_header.size());
    model_hasher.update(manifest.data(), manifest.size());
    {
        std::ifstream pin(payload_tmp, std::ios::binary);
        if (!pin) { err = "failed to reopen payload temp"; return false; }
        uint64_t remaining = payload_bytes;
        while (remaining > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
            pin.read(chunk_buf.data(), static_cast<std::streamsize>(want));
            const std::streamsize got = pin.gcount();
            if (got <= 0) { err = "payload temp truncated"; return false; }
            model_hasher.update(chunk_buf.data(), static_cast<size_t>(got));
            remaining -= static_cast<uint64_t>(got);
        }
    }

    ClmHeader hdr{};
    std::memcpy(hdr.magic, kClmMagic, sizeof(kClmMagic));
    hdr.version = kClmFormatVersion;
    hdr.vocab_size = 0;
    hdr.num_records = num_records;
    hdr.model_hash64 = model_hasher.final();
    hdr.flags = 0;

    uint64_t checksum = 0xCBF29CE484222325ULL;
    {
        const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
        for (size_t i = 0; i < offsetof(ClmHeader, checksum_fnv64); ++i) {
            checksum ^= static_cast<uint64_t>(hp[i]);
            checksum *= 0x100000001B3ULL;
        }
    }

    const std::string tmp_out = out_path + ".tmp." + std::to_string(
        static_cast<unsigned long long>(std::hash<std::string>{}(out_path)));
    std::ofstream out(tmp_out, std::ios::binary | std::ios::trunc);
    if (!out) { err = "failed to create: " + tmp_out; return false; }
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    uint64_t record_idx = 0;
    std::string pending;
    pending.reserve(kRecordPayloadBytes);

    auto emit_record = [&](const uint8_t* data, size_t len) -> bool {
        ClmRecord rec{};
        std::memset(&rec, 0, sizeof(rec));
        const uint64_t seq = record_idx;
        std::memcpy(&rec.tag64, &seq, sizeof(seq));
        if (len > 0) std::memcpy(reinterpret_cast<uint8_t*>(&rec) + 8, data, len);
        const auto* rp = reinterpret_cast<const uint8_t*>(&rec);
        for (size_t i = 0; i < sizeof(ClmRecord); ++i) {
            checksum ^= static_cast<uint64_t>(rp[i]);
            checksum *= 0x100000001B3ULL;
        }
        out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        ++record_idx;
        return static_cast<bool>(out);
    };

    auto feed_bytes = [&](const uint8_t* data, size_t len) -> bool {
        size_t off = 0;
        while (off < len) {
            const size_t space = kRecordPayloadBytes - pending.size();
            const size_t take = std::min(space, len - off);
            pending.append(reinterpret_cast<const char*>(data + off), take);
            off += take;
            if (pending.size() == kRecordPayloadBytes) {
                if (!emit_record(reinterpret_cast<const uint8_t*>(pending.data()), pending.size())) return false;
                pending.clear();
            }
        }
        return true;
    };

    if (!feed_bytes(reinterpret_cast<const uint8_t*>(pack_header.data()), pack_header.size()) ||
        !feed_bytes(reinterpret_cast<const uint8_t*>(manifest.data()), manifest.size())) {
        err = "failed writing records";
        std::error_code ec; fs::remove(tmp_out, ec);
        return false;
    }

    {
        std::ifstream pin(payload_tmp, std::ios::binary);
        if (!pin) { err = "failed to reopen payload temp"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
        uint64_t remaining = payload_bytes;
        while (remaining > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
            pin.read(chunk_buf.data(), static_cast<std::streamsize>(want));
            const std::streamsize got = pin.gcount();
            if (got <= 0) { err = "payload temp truncated"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
            if (!feed_bytes(reinterpret_cast<const uint8_t*>(chunk_buf.data()), static_cast<size_t>(got))) {
                err = "failed writing records";
                std::error_code ec; fs::remove(tmp_out, ec);
                return false;
            }
            remaining -= static_cast<uint64_t>(got);
        }
    }

    if (!pending.empty()) {
        if (!emit_record(reinterpret_cast<const uint8_t*>(pending.data()), pending.size())) {
            err = "failed writing final record";
            std::error_code ec; fs::remove(tmp_out, ec);
            return false;
        }
    }

    if (record_idx != num_records) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "record count mismatch: %" PRIu64 " != %" PRIu64, record_idx, num_records);
        err = buf;
        std::error_code ec; fs::remove(tmp_out, ec);
        return false;
    }

    out.flush();
    if (!out) { err = "failed to flush"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
    out.close();

    hdr.checksum_fnv64 = checksum;
    {
        std::fstream patch(tmp_out, std::ios::binary | std::ios::in | std::ios::out);
        if (!patch) { err = "failed to reopen for patch"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
        patch.seekp(0);
        patch.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        patch.flush();
        if (!patch) { err = "failed to patch checksum"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
    }

    std::error_code ec;
    fs::rename(tmp_out, out_path, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(out_path, ec2);
        fs::rename(tmp_out, out_path, ec);
        if (ec) {
            err = "failed to rename to " + out_path + ": " + ec.message();
            fs::remove(tmp_out, ec2);
            return false;
        }
    }
    return true;
}

// ---- .clm container reader / verifier ----
struct PackedFile {
    std::string rel_path;
    bool is_dir = false;
    uint64_t size = 0;
    uint64_t hash = 0;
    uint64_t data_offset = 0;
};

struct PackInfo {
    uint32_t version = 0;
    uint32_t num_entries = 0;
    uint64_t manifest_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t manifest_hash = 0;
    uint64_t payload_hash = 0;
    uint64_t model_hash64 = 0;
    std::vector<PackedFile> files;
    std::string payload;
};

bool read_clm_container(const std::string& path, PackInfo& info, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "failed to open: " + path; return false; }

    ClmHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in) { err = "file too small for CLM header"; return false; }
    if (std::memcmp(hdr.magic, kClmMagic, sizeof(kClmMagic)) != 0) { err = "bad magic (not NFCLM01)"; return false; }
    if (hdr.version != kClmFormatVersion) { err = "unsupported CLM version"; return false; }

    const uint64_t num_records = hdr.num_records;
    const uint64_t max_records =
        (std::numeric_limits<uint64_t>::max() - sizeof(ClmHeader)) / sizeof(ClmRecord);
    if (num_records > max_records) { err = "record count overflow"; return false; }

    std::vector<ClmRecord> records(static_cast<size_t>(num_records));
    if (num_records > 0) {
        in.read(reinterpret_cast<char*>(records.data()),
                static_cast<std::streamsize>(num_records * sizeof(ClmRecord)));
        if (!in) { err = "truncated records"; return false; }
    }
    { char extra; if (in.read(&extra, 1)) { err = "trailing bytes after records"; return false; } }

    const uint64_t checksum = clm_compute_checksum(hdr, records.data(), records.size() * sizeof(ClmRecord));
    if (checksum != hdr.checksum_fnv64) { err = "checksum mismatch (corrupt)"; return false; }

    for (size_t i = 1; i < records.size(); ++i) {
        if (records[i - 1].tag64 > records[i].tag64) { err = "records not sorted by tag64"; return false; }
    }

    info.model_hash64 = hdr.model_hash64;

    std::string pack_payload;
    pack_payload.reserve(static_cast<size_t>(num_records) * kRecordPayloadBytes);
    for (const auto& rec : records) {
        const auto* src = reinterpret_cast<const uint8_t*>(&rec) + 8;
        pack_payload.append(reinterpret_cast<const char*>(src), kRecordPayloadBytes);
    }

    if (pack_payload.size() < kPackHeaderBytes) { err = "pack payload too small"; return false; }
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pack_payload.data());
    const uint8_t* end = p + pack_payload.size();

    if (std::memcmp(p, kPackMagic, 8) != 0) { err = "bad pack magic (not NFPCK01)"; return false; }
    p += 8;
    if (!get_u32le(p, end, info.version) || info.version != kPackVersion) { err = "bad pack version"; return false; }
    if (!get_u32le(p, end, info.num_entries)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.manifest_bytes)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.payload_bytes)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.manifest_hash)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.payload_hash)) { err = "truncated pack header"; return false; }
    p += 16;

    const uint64_t expected = kPackHeaderBytes + info.manifest_bytes + info.payload_bytes;
    if (expected > pack_payload.size()) { err = "pack payload truncated"; return false; }

    const uint64_t mh = clm_fnv1a64(p, static_cast<size_t>(info.manifest_bytes));
    if (mh != info.manifest_hash) { err = "manifest hash mismatch"; return false; }

    const uint8_t* mp = p;
    const uint8_t* mend = p + info.manifest_bytes;
    info.files.reserve(info.num_entries);
    for (uint32_t i = 0; i < info.num_entries; ++i) {
        PackedFile pf;
        uint32_t path_len = 0;
        if (!get_u32le(mp, mend, path_len)) { err = "truncated manifest"; return false; }
        if (static_cast<size_t>(mend - mp) < path_len) { err = "truncated manifest path"; return false; }
        pf.rel_path.assign(reinterpret_cast<const char*>(mp), path_len);
        mp += path_len;
        uint8_t type = 0;
        if (!get_u8(mp, mend, type)) { err = "truncated manifest"; return false; }
        pf.is_dir = (type == kEntryDir);
        mp += 3;
        if (!get_u64le(mp, mend, pf.size)) { err = "truncated manifest"; return false; }
        if (!get_u64le(mp, mend, pf.hash)) { err = "truncated manifest"; return false; }
        if (!get_u64le(mp, mend, pf.data_offset)) { err = "truncated manifest"; return false; }
        info.files.push_back(std::move(pf));
    }
    p = mend;

    info.payload.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(info.payload_bytes));
    const uint64_t ph = clm_fnv1a64(info.payload.data(), info.payload.size());
    if (ph != info.payload_hash) { err = "payload hash mismatch"; return false; }

    return true;
}

// ---- Pack mode ----
int do_pack(const Options& opt) {
    std::string err;
    std::vector<FileEntry> entries;
    if (!collect_inputs(opt.inputs, opt.excludes, entries, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (entries.empty()) { std::fprintf(stderr, "error: no files to pack\n"); return 1; }

    uint64_t total_file_bytes = 0;
    size_t num_files = 0, num_dirs = 0;
    for (const auto& fe : entries) {
        if (fe.is_dir) { ++num_dirs; } else { ++num_files; total_file_bytes += fe.size; }
    }
    std::fprintf(stderr, "[pack] %zu entries (%zu files, %zu dirs), %" PRIu64 " bytes\n",
                 entries.size(), num_files, num_dirs, total_file_bytes);

    if (opt.dry_run) {
        for (const auto& fe : entries) {
            std::fprintf(stderr, "  %c %10" PRIu64 "  %s\n", fe.is_dir ? 'd' : 'f', fe.size, fe.rel_path.c_str());
        }
        std::fprintf(stderr, "[dry-run] no output written\n");
        return 0;
    }
    if (opt.out_path.empty()) { std::fprintf(stderr, "error: --out is required\n"); return 1; }

    std::vector<char> chunk_buf(kStreamChunkBytes);

    std::fprintf(stderr, "[pack] hashing %zu files...\n", num_files);
    std::vector<uint64_t> file_hashes(entries.size(), 0);
    std::vector<uint64_t> data_offsets(entries.size(), 0);
    uint64_t payload_offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const FileEntry& fe = entries[i];
        if (fe.is_dir) continue;
        data_offsets[i] = payload_offset;
        payload_offset += fe.size;
        std::ifstream in(fe.abs_path, std::ios::binary);
        if (!in) { std::fprintf(stderr, "error: cannot open %s\n", fe.abs_path.string().c_str()); return 1; }
        Fnv1a64 h;
        uint64_t remaining = fe.size;
        while (remaining > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
            in.read(chunk_buf.data(), static_cast<std::streamsize>(want));
            const std::streamsize got = in.gcount();
            if (got <= 0) { std::fprintf(stderr, "error: cannot read %s\n", fe.abs_path.string().c_str()); return 1; }
            h.update(chunk_buf.data(), static_cast<size_t>(got));
            remaining -= static_cast<uint64_t>(got);
        }
        file_hashes[i] = h.final();
    }

    const std::string manifest = build_manifest(entries, file_hashes, data_offsets);
    const uint64_t manifest_hash = clm_fnv1a64(manifest.data(), manifest.size());

    const std::string payload_tmp = opt.out_path + ".payload.tmp";
    uint64_t payload_hash_val = 0;
    {
        std::ofstream pout(payload_tmp, std::ios::binary | std::ios::trunc);
        if (!pout) { std::fprintf(stderr, "error: cannot create %s\n", payload_tmp.c_str()); return 1; }
        Fnv1a64 ph;
        for (size_t i = 0; i < entries.size(); ++i) {
            const FileEntry& fe = entries[i];
            if (fe.is_dir) continue;
            std::ifstream in(fe.abs_path, std::ios::binary);
            if (!in) { std::fprintf(stderr, "error: cannot open %s\n", fe.abs_path.string().c_str()); std::error_code ec; fs::remove(payload_tmp, ec); return 1; }
            uint64_t remaining = fe.size;
            while (remaining > 0) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
                in.read(chunk_buf.data(), static_cast<std::streamsize>(want));
                const std::streamsize got = in.gcount();
                if (got <= 0) { std::fprintf(stderr, "error: cannot read %s\n", fe.abs_path.string().c_str()); std::error_code ec; fs::remove(payload_tmp, ec); return 1; }
                pout.write(chunk_buf.data(), got);
                ph.update(chunk_buf.data(), static_cast<size_t>(got));
                remaining -= static_cast<uint64_t>(got);
            }
        }
        pout.flush();
        if (!pout) { std::fprintf(stderr, "error: payload write failed\n"); std::error_code ec; fs::remove(payload_tmp, ec); return 1; }
        payload_hash_val = ph.final();
    }

    std::string pack_header;
    pack_header.append(kPackMagic, 8);
    put_u32le(pack_header, kPackVersion);
    put_u32le(pack_header, static_cast<uint32_t>(entries.size()));
    put_u64le(pack_header, static_cast<uint64_t>(manifest.size()));
    put_u64le(pack_header, payload_offset);
    put_u64le(pack_header, manifest_hash);
    put_u64le(pack_header, payload_hash_val);
    pack_header.append(16, '\0');

    const uint64_t max_bytes = opt.max_mib > 0 ? (opt.max_mib << 20) : 0;
    std::fprintf(stderr, "[pack] assembling container...\n");
    if (!write_clm_container_streaming(opt.out_path, pack_header, manifest,
                                       payload_tmp, payload_offset, max_bytes, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        std::error_code ec; fs::remove(payload_tmp, ec);
        return 1;
    }
    { std::error_code ec; fs::remove(payload_tmp, ec); }

    std::error_code ec;
    const uint64_t out_size = ec ? 0 : static_cast<uint64_t>(fs::file_size(opt.out_path, ec));
    std::fprintf(stderr, "[pack] OK: %s (%" PRIu64 " bytes, %" PRIu64 " records)\n",
                 opt.out_path.c_str(), out_size,
                 (out_size - sizeof(ClmHeader)) / sizeof(ClmRecord));
    return 0;
}

// ---- Verify mode ----
int do_verify(const Options& opt) {
    std::string err;
    PackInfo info;
    if (!read_clm_container(opt.verify_path, info, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::fprintf(stderr, "[verify] container: %s\n", opt.verify_path.c_str());
    std::fprintf(stderr, "[verify] entries: %u, payload: %" PRIu64 " bytes, model_hash: %016" PRIx64 "\n",
                 info.num_entries, info.payload_bytes, info.model_hash64);

    size_t ok_files = 0, fail_files = 0;
    for (const auto& pf : info.files) {
        if (pf.is_dir) continue;
        if (pf.data_offset + pf.size > info.payload.size()) {
            std::fprintf(stderr, "[verify] FAIL: %s (offset+size out of bounds)\n", pf.rel_path.c_str());
            ++fail_files;
            continue;
        }
        const uint64_t h = clm_fnv1a64(info.payload.data() + pf.data_offset,
                                        static_cast<size_t>(pf.size));
        if (h == pf.hash) {
            ++ok_files;
        } else {
            std::fprintf(stderr, "[verify] FAIL: %s (hash mismatch)\n", pf.rel_path.c_str());
            ++fail_files;
        }
    }

    std::fprintf(stderr, "[verify] file hashes: %zu OK, %zu FAILED\n", ok_files, fail_files);

    if (!opt.extract_dir.empty()) {
        std::error_code ec;
        fs::create_directories(opt.extract_dir, ec);
        size_t extracted = 0;
        for (const auto& pf : info.files) {
            const fs::path dest = fs::path(opt.extract_dir) / fs::path(pf.rel_path);
            if (pf.is_dir) { fs::create_directories(dest, ec); continue; }
            fs::create_directories(dest.parent_path(), ec);
            std::ofstream out(dest, std::ios::binary | std::ios::trunc);
            if (!out) { std::fprintf(stderr, "[verify] FAIL: cannot create %s\n", dest.string().c_str()); ++fail_files; continue; }
            out.write(info.payload.data() + pf.data_offset, static_cast<std::streamsize>(pf.size));
            if (!out) { std::fprintf(stderr, "[verify] FAIL: cannot write %s\n", dest.string().c_str()); ++fail_files; continue; }
            ++extracted;
        }
        std::fprintf(stderr, "[verify] extracted %zu files to %s\n", extracted, opt.extract_dir.c_str());
    }

    if (fail_files > 0) {
        std::fprintf(stderr, "[verify] RESULT: FAILED (%zu failures)\n", fail_files);
        return 1;
    }
    std::fprintf(stderr, "[verify] RESULT: OK (lossless round-trip verified)\n");
    return 0;
}

// ---- Self-test ----
int do_self_test() {
    std::fprintf(stderr, "[self-test] creating temp tree...\n");
    const fs::path base = fs::temp_directory_path() / "megaslot_clm_pack_selftest";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base / "sub dir", ec);
    fs::create_directories(base / "empty_dir", ec);

    { std::ofstream f(base / "empty.bin", std::ios::binary); }
    { std::ofstream f(base / "hello world.txt", std::ios::binary); f << "Hello, CLM pack!\nLine 2\n"; }
    {
        std::ofstream f(base / "sub dir" / "all_bytes.bin", std::ios::binary);
        for (int r = 0; r < 100; ++r)
            for (int i = 0; i < 256; ++i) { const char c = static_cast<char>(i ^ r); f.write(&c, 1); }
    }
    { std::ofstream f(base / "utf8_name.txt", std::ios::binary); f << "utf8 content\n"; }
    {
        std::ofstream f(base / "sub dir" / "random_1mib.bin", std::ios::binary);
        uint32_t x = 12345;
        std::vector<char> buf(65536);
        for (size_t off = 0; off < (1u << 20); off += buf.size()) {
            for (auto& c : buf) { x = x * 1664525u + 1013904223u; c = static_cast<char>((x >> 24) & 0xFF); }
            f.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        }
    }

    const fs::path clm_path = base / "test.clm";
    Options pack_opt;
    pack_opt.inputs = {base.string()};
    pack_opt.out_path = clm_path.string();
    pack_opt.clm_cold = true;
    pack_opt.excludes = {};
    std::fprintf(stderr, "[self-test] packing...\n");
    if (do_pack(pack_opt) != 0) { std::fprintf(stderr, "[self-test] FAIL: pack failed\n"); fs::remove_all(base, ec); return 1; }

    std::fprintf(stderr, "[self-test] verifying...\n");
    Options verify_opt;
    verify_opt.verify_path = clm_path.string();
    if (do_verify(verify_opt) != 0) { std::fprintf(stderr, "[self-test] FAIL: verify failed\n"); fs::remove_all(base, ec); return 1; }

    std::fprintf(stderr, "[self-test] extracting and comparing...\n");
    const fs::path extract_dir = base / "extracted";
    Options extract_opt;
    extract_opt.verify_path = clm_path.string();
    extract_opt.extract_dir = extract_dir.string();
    if (do_verify(extract_opt) != 0) { std::fprintf(stderr, "[self-test] FAIL: extract failed\n"); fs::remove_all(base, ec); return 1; }

    size_t compared = 0, mismatched = 0;
    for (const auto& de : fs::recursive_directory_iterator(base, fs::directory_options::skip_permission_denied)) {
        if (!de.is_regular_file()) continue;
        const fs::path rel = fs::relative(de.path(), base);
        const std::string rel_str = rel.generic_string();
        if (rel_str == "test.clm" || rel_str.find("extracted") == 0) continue;
        if (rel_str.find(".payload.tmp") != std::string::npos) continue;
        const fs::path orig = de.path();
        const fs::path ext = extract_dir / rel;
        if (!fs::exists(ext)) { std::fprintf(stderr, "[self-test] FAIL: missing: %s\n", rel_str.c_str()); ++mismatched; continue; }
        const uint64_t os = fs::file_size(orig), es = fs::file_size(ext);
        if (os != es) { std::fprintf(stderr, "[self-test] FAIL: size mismatch: %s\n", rel_str.c_str()); ++mismatched; continue; }
        std::ifstream a(orig, std::ios::binary), b(ext, std::ios::binary);
        std::vector<char> ba(4096), bb(4096);
        bool same = true;
        while (a && b) {
            a.read(ba.data(), ba.size()); b.read(bb.data(), bb.size());
            if (a.gcount() != b.gcount()) { same = false; break; }
            if (a.gcount() == 0) break;
            if (std::memcmp(ba.data(), bb.data(), static_cast<size_t>(a.gcount())) != 0) { same = false; break; }
        }
        if (!same) { std::fprintf(stderr, "[self-test] FAIL: content mismatch: %s\n", rel_str.c_str()); ++mismatched; }
        ++compared;
    }

    fs::remove_all(base, ec);

    if (mismatched > 0) {
        std::fprintf(stderr, "[self-test] RESULT: FAILED (%zu mismatches out of %zu)\n", mismatched, compared);
        return 1;
    }
    std::fprintf(stderr, "[self-test] RESULT: OK (%zu files byte-identical)\n", compared);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    std::string err;
    if (!parse_args(argc, argv, opt, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        std::fprintf(stderr, "try --help for usage\n");
        return 2;
    }
    if (opt.show_help) { print_usage(stdout); return 0; }
    if (opt.show_version) { std::printf("megaslot-clm-pack %s\n", kVersionString); return 0; }
    if (opt.self_test) return do_self_test();
    if (!opt.verify_path.empty()) return do_verify(opt);
    if (!opt.inputs.empty()) return do_pack(opt);
    std::fprintf(stderr, "error: no action specified (try --help)\n");
    return 2;
}
