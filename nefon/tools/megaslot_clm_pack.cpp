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
// Server-compatibility contract (Audit Window #2, P1-4):
//   - ClmHeader.model_hash64 is always 0 ("adopt" semantics):
//     attach_cold_tier2 (nemochonk_clm_sidecar.cpp:1187) rejects only when
//     BOTH hashes are non-zero and differ, so the server keeps its own
//     weights/tokenizer fingerprint (nemochonk_http_server.cpp:1204) and the
//     attach succeeds. The pack content hash lives inside the NFPCK header.
//   - ClmHeader.flags bit 0 (0x1) marks an NFPCK pack container; bit 1 (0x2)
//     marks Tier-2 cold intent (--clm-cold). The current sidecar never reads
//     hdr.flags (verified: attach_cold_tier2 / load_tier1 /
//     validate_header_basic do not inspect it), so the bits are advisory
//     markers for tooling and future sidecar versions. Note hdr.flags is also
//     not covered by clm_compute_checksum (header bytes [0..32) only).
//   - Every record carries pack payload only in bytes [8..59] (52-byte
//     stride); bytes [60..63] (suffix_len, spec_len, flags, scope_id) are
//     always zero. load_tier1 (nemochonk_clm_sidecar.cpp:1103) imports only
//     records with suffix_len in [2,16], and every query path matches on
//     suffix_len >= 2 plus flag bits, so pack records are structurally inert
//     in both tiers with no sidecar edits. --verify rejects containers whose
//     record control bytes are non-zero.
//
// Pack payload (reassembled from record bytes [8..59] in tag64 order):
//   0   8   magic NFPCK01
//   8   4   format version (uint32 LE) = 2
//   12  4   num_entries (uint32 LE)
//   16  8   manifest_bytes (uint64 LE)
//   24  8   payload_bytes (uint64 LE)
//   32  8   manifest_hash (uint64 LE, FNV-1a-64 of manifest section)
//   40  8   payload_hash (uint64 LE, FNV-1a-64 of payload section)
//   48  8   content_hash (uint64 LE, FNV-1a-64 over header[0..32) + manifest + payload)
//   56  8   reserved (zero)
//   64  ... manifest section
//   ... ... payload section: concatenated file contents
//
// (Format v1 used a 56-byte record stride and stored the content hash in
// ClmHeader.model_hash64; v2 changes both, see the contract above. v1
// containers are rejected with a clear error; re-pack with this tool.)
//
// Manifest entry (packed, little-endian):
//   path_len uint32 LE, path UTF-8 bytes, entry_type uint8 (0=file,1=dir),
//   pad 3 bytes, file_size uint64 LE, file_hash uint64 LE, data_offset uint64 LE
//
// Extract safety: entry paths are validated at pack time and again at
// verify/extract time (no empty/absolute/rooted/drive-letter paths, no ".."
// components, no control characters; both '/' and '\' count as separators)
// and the canonical destination must stay inside the canonical extract
// directory. Only entries that pass ALL verification checks (path, bounds,
// hash) are extracted; anything else is reported and skipped.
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
#include <iterator>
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
constexpr uint32_t kPackVersion = 2u;
constexpr size_t kPackHeaderBytes = 64;
// Record bytes [8..59] carry payload; bytes [60..63] (suffix_len, spec_len,
// flags, scope_id) stay zero so pack records are inert to the CLM sidecar.
constexpr size_t kRecordPayloadBytes = 52;
constexpr size_t kStreamChunkBytes = 4ull << 20;
constexpr uint8_t kEntryFile = 0;
constexpr uint8_t kEntryDir = 1;
// ClmHeader.flags markers (advisory; the current sidecar ignores hdr.flags).
constexpr uint64_t kHdrFlagPackContainer = 0x1;  // NFPCK pack archive
constexpr uint64_t kHdrFlagColdTier2 = 0x2;      // intended for --clm-cold-path
const char* kVersionString = "1.1.0";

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
        "  --clm-cold             Tier-2 cold container: sets hdr.flags bit1 and validates\n"
        "                         the Tier-2 output path; model_hash64 stays 0 so the server\n"
        "                         keeps its own weights/tokenizer fingerprint on attach\n"
        "  --verify <file.clm>    Verify integrity + lossless round-trip\n"
        "  --extract <dir>        With --verify: also extract to <dir> (only entries that\n"
        "                         pass ALL verification checks are extracted)\n"
        "  --dry-run              Stats only, no output written\n"
        "  --max-mib <N>          Abort if output exceeds N MiB (0=unlimited); checked\n"
        "                         before the temp payload is written\n"
        "  --exclude <pattern>    Comma-separated skip patterns matched against WHOLE path\n"
        "                         components (default: .git,node_modules,__pycache__);\n"
        "                         every skipped file/dir is reported to stderr and counted\n"
        "  --self-test            Internal round-trip + malicious-fixture self-test\n"
        "  --help, -h             Show this help\n"
        "  --version              Show version\n"
        "Notes:\n"
        "  - Container format NFPCK v2: records carry 52 payload bytes and their control\n"
        "    bytes (suffix_len/spec_len/flags/scope_id) are always zero, so pack records\n"
        "    are inert to the CLM sidecar (load_tier1 skips them, Tier-2 queries never\n"
        "    match them). ClmHeader.model_hash64 is 0 (adopt semantics); the content\n"
        "    hash lives in the NFPCK header. v1 containers are rejected; re-pack.\n"
        "  - --verify/--extract need ~2.6x the container size in RAM, not just the\n"
        "    container size: the whole payload is loaded and held while the record\n"
        "    array, pack-payload copy and manifest parse buffers are also live\n"
        "    (payload copy + manifest buffers). Plan memory accordingly for large\n"
        "    containers (Audit2b A3 doc fix; no behavior change).\n"
        "  - Extract refuses unsafe entry paths (absolute/rooted/drive-letter/'..').\n"
        "  - Duplicate input relative paths and duplicate manifest entry paths are\n"
        "    hard errors (no silent data loss).\n",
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

// Validates a pack entry relative path for safe packing/extraction. Rejects
// empty paths, absolute/rooted/drive-letter paths, ".." components and
// control characters. Both '/' and '\' count as separators so a pack created
// on one platform cannot escape when extracted on another.
bool validate_extract_rel_path(const std::string& rel, std::string& err) {
    if (rel.empty()) { err = "empty path"; return false; }
    for (const char c : rel) {
        if (static_cast<unsigned char>(c) < 0x20) { err = "control character in path"; return false; }
    }
    size_t start = 0;
    bool first = true;
    while (start <= rel.size()) {
        const size_t pos = rel.find_first_of("/\\", start);
        const std::string comp = rel.substr(start, pos == std::string::npos ? std::string::npos : pos - start);
        if (first && comp.empty()) { err = "rooted/absolute path"; return false; }
        if (comp == "..") { err = "'..' component"; return false; }
        if (first && comp.size() >= 2 && comp[1] == ':' &&
            ((comp[0] >= 'A' && comp[0] <= 'Z') || (comp[0] >= 'a' && comp[0] <= 'z'))) {
            err = "drive-letter path"; return false;
        }
        first = false;
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    const fs::path p(rel);
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) {
        err = "absolute/rooted path"; return false;
    }
    return true;
}

// Excludes match WHOLE path components only, so ".git" does not exclude
// ".gitignore" or ".github".
bool is_excluded(const std::string& rel, const std::vector<std::string>& excludes) {
    size_t start = 0;
    while (start <= rel.size()) {
        const size_t slash = rel.find('/', start);
        const std::string comp = rel.substr(start, slash == std::string::npos ? std::string::npos : slash - start);
        for (const auto& ex : excludes) if (comp == ex) return true;
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return false;
}

struct SkipStats {
    size_t excluded = 0, symlink = 0, special = 0, unreadable = 0;
};

bool collect_inputs(const std::vector<std::string>& inputs,
                    const std::vector<std::string>& excludes,
                    std::vector<FileEntry>& out, SkipStats& skips, std::string& err) {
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
                const fs::path rel = fs::relative(de.path(), base, ec2);
                if (ec2) {
                    std::fprintf(stderr, "[pack] skip (unresolvable path): %s\n", de.path().string().c_str());
                    ++skips.special;
                    continue;
                }
                const std::string rel_str = rel.generic_string();
                if (rel_str.empty() || rel_str == ".") continue;
                if (de.is_symlink(ec2)) {
                    std::fprintf(stderr, "[pack] skip (symlink): %s\n", rel_str.c_str());
                    ++skips.symlink;
                    continue;
                }
                const bool is_dir = de.is_directory(ec2);
                const bool is_file = de.is_regular_file(ec2);
                if (!is_dir && !is_file) {
                    std::fprintf(stderr, "[pack] skip (special file): %s\n", rel_str.c_str());
                    ++skips.special;
                    continue;
                }
                if (is_excluded(rel_str, excludes)) {
                    std::fprintf(stderr, "[pack] skip (excluded): %s\n", rel_str.c_str());
                    ++skips.excluded;
                    if (is_dir) it.disable_recursion_pending();
                    continue;
                }
                std::string path_err;
                if (!validate_extract_rel_path(rel_str, path_err)) {
                    err = "unsafe input relative path '" + rel_str + "' (" + path_err +
                          "); rename the file or exclude it";
                    return false;
                }
                if (is_dir) {
                    // Report unreadable directories instead of skipping them silently.
                    std::error_code ec3;
                    fs::directory_iterator probe(de.path(), ec3);
                    if (ec3) {
                        std::fprintf(stderr, "[pack] skip (unreadable dir): %s\n", rel_str.c_str());
                        ++skips.unreadable;
                        it.disable_recursion_pending();
                        continue;
                    }
                }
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
            if (is_excluded(fe.rel_path, excludes)) {
                std::fprintf(stderr, "[pack] skip (excluded): %s\n", fe.rel_path.c_str());
                ++skips.excluded;
                continue;
            }
            std::string path_err;
            if (!validate_extract_rel_path(fe.rel_path, path_err)) {
                err = "unsafe input relative path '" + fe.rel_path + "' (" + path_err + ")";
                return false;
            }
            out.push_back(std::move(fe));
        } else { err = "not a file or directory: " + input; return false; }
    }
    std::sort(out.begin(), out.end(), [](const FileEntry& a, const FileEntry& b) { return a.rel_path < b.rel_path; });
    // P1-5: duplicate destination relative paths are a hard error, never a
    // silent dedup (the tool promises lossless packing).
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i - 1].rel_path == out[i].rel_path) {
            err = "duplicate input relative path '" + out[i].rel_path + "' from '" +
                  out[i - 1].abs_path.string() + "' and '" + out[i].abs_path.string() +
                  "' (refusing silent data loss)";
            return false;
        }
    }
    return true;
}

// P2: never pack the output container (or its temp files) into itself when the
// output path sits inside an input directory.
void filter_output_paths(std::vector<FileEntry>& entries, const std::string& out_path) {
    if (out_path.empty()) return;
    std::error_code ec;
    fs::path out_abs = fs::absolute(out_path, ec);
    if (ec) return;
    std::error_code ec2;
    const fs::path out_canon = fs::weakly_canonical(out_abs, ec2);
    const std::string out_str = (ec2 ? out_abs.lexically_normal() : out_canon).generic_string();
    const std::string payload_tmp_str = out_str + ".payload.tmp";
    const std::string tmp_prefix = out_str + ".tmp.";
    auto it = std::remove_if(entries.begin(), entries.end(), [&](const FileEntry& fe) {
        std::error_code ec3;
        const fs::path canon = fs::weakly_canonical(fe.abs_path, ec3);
        const std::string s = (ec3 ? fe.abs_path.lexically_normal() : canon).generic_string();
        const bool hit = (s == out_str) || (s == payload_tmp_str) ||
                         (s.size() > tmp_prefix.size() && s.compare(0, tmp_prefix.size(), tmp_prefix) == 0);
        if (hit) std::fprintf(stderr, "[pack] skip (output path inside inputs): %s\n", fe.rel_path.c_str());
        return hit;
    });
    entries.erase(it, entries.end());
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
                                   uint64_t hdr_flags,
                                   uint64_t expected_payload_hash,
                                   uint64_t expected_content_hash,
                                   uint64_t max_bytes,
                                   std::string& err) {
    if (pack_header.size() != kPackHeaderBytes) { err = "internal error: bad pack header size"; return false; }
    if (payload_bytes > std::numeric_limits<uint64_t>::max() - kPackHeaderBytes ||
        static_cast<uint64_t>(manifest.size()) >
            std::numeric_limits<uint64_t>::max() - kPackHeaderBytes - payload_bytes) {
        err = "payload too large";
        return false;
    }
    const uint64_t total_payload = kPackHeaderBytes + static_cast<uint64_t>(manifest.size()) + payload_bytes;
    if (total_payload > std::numeric_limits<uint64_t>::max() - (kRecordPayloadBytes - 1)) {
        err = "payload too large";
        return false;
    }
    const uint64_t num_records =
        (total_payload + kRecordPayloadBytes - 1) / kRecordPayloadBytes;
    if (num_records > (std::numeric_limits<uint64_t>::max() - sizeof(ClmHeader)) / sizeof(ClmRecord)) {
        err = "container size overflow";
        return false;
    }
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

    ClmHeader hdr{};
    std::memcpy(hdr.magic, kClmMagic, sizeof(kClmMagic));
    hdr.version = kClmFormatVersion;
    hdr.vocab_size = 0;
    hdr.num_records = num_records;
    hdr.model_hash64 = 0;  // "adopt" semantics: the server keeps its own fingerprint
    hdr.flags = hdr_flags;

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
        // len <= kRecordPayloadBytes, so record bytes [60..63] stay zero.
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
        // Pre-finalize integrity check: re-verify the temp payload hashes while
        // streaming it into records, so inputs that changed mid-pack (or a
        // corrupted temp file) abort before the container is finalized.
        Fnv1a64 verify_payload, verify_content;
        verify_content.update(pack_header.data(), 32);
        verify_content.update(manifest.data(), manifest.size());
        uint64_t remaining = payload_bytes;
        while (remaining > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
            pin.read(chunk_buf.data(), static_cast<std::streamsize>(want));
            const std::streamsize got = pin.gcount();
            if (got <= 0) { err = "payload temp truncated"; std::error_code ec; fs::remove(tmp_out, ec); return false; }
            verify_payload.update(chunk_buf.data(), static_cast<size_t>(got));
            verify_content.update(chunk_buf.data(), static_cast<size_t>(got));
            if (!feed_bytes(reinterpret_cast<const uint8_t*>(chunk_buf.data()), static_cast<size_t>(got))) {
                err = "failed writing records";
                std::error_code ec; fs::remove(tmp_out, ec);
                return false;
            }
            remaining -= static_cast<uint64_t>(got);
        }
        if (verify_payload.final() != expected_payload_hash) {
            err = "payload temp hash mismatch before finalize (input changed during pack)";
            std::error_code ec; fs::remove(tmp_out, ec);
            return false;
        }
        if (verify_content.final() != expected_content_hash) {
            err = "content hash mismatch before finalize (payload temp corrupted)";
            std::error_code ec; fs::remove(tmp_out, ec);
            return false;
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
    uint64_t content_hash = 0;
    uint64_t model_hash64 = 0;
    uint64_t hdr_flags = 0;
    std::vector<PackedFile> files;
    std::string payload;
};

bool read_clm_container(const std::string& path, PackInfo& info, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "failed to open: " + path; return false; }
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) { err = "failed to size: " + path; return false; }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    in.seekg(0, std::ios::beg);

    ClmHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in) { err = "file too small for CLM header"; return false; }
    if (std::memcmp(hdr.magic, kClmMagic, sizeof(kClmMagic)) != 0) { err = "bad magic (not NFCLM01)"; return false; }
    if (hdr.version != kClmFormatVersion) { err = "unsupported CLM version"; return false; }

    // Validate the record count against the ACTUAL file size before allocating
    // (same invariant as the sidecar's validate_header_basic); this also
    // rejects trailing bytes and impossible allocation requests up front.
    if (file_size < sizeof(ClmHeader) ||
        (file_size - sizeof(ClmHeader)) % sizeof(ClmRecord) != 0) {
        err = "file size is not a whole number of CLM records";
        return false;
    }
    const uint64_t num_records = hdr.num_records;
    if (num_records != (file_size - sizeof(ClmHeader)) / sizeof(ClmRecord)) {
        err = "record count does not match file size";
        return false;
    }
    if (num_records > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(ClmRecord)) {
        err = "record count too large to read";
        return false;
    }

    std::vector<ClmRecord> records;
    if (num_records > 0) {
        if (num_records > records.max_size()) { err = "record count too large"; return false; }
        records.resize(static_cast<size_t>(num_records));
        in.read(reinterpret_cast<char*>(records.data()),
                static_cast<std::streamsize>(num_records * sizeof(ClmRecord)));
        if (!in) { err = "truncated records"; return false; }
    }

    const uint64_t checksum = clm_compute_checksum(hdr, records.data(), records.size() * sizeof(ClmRecord));
    if (checksum != hdr.checksum_fnv64) { err = "checksum mismatch (corrupt)"; return false; }

    for (size_t i = 1; i < records.size(); ++i) {
        if (records[i - 1].tag64 > records[i].tag64) { err = "records not sorted by tag64"; return false; }
    }

    info.model_hash64 = hdr.model_hash64;
    info.hdr_flags = hdr.flags;

    if (num_records > std::numeric_limits<size_t>::max() / kRecordPayloadBytes) {
        err = "record count too large";
        return false;
    }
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

    // P1-4 invariant: pack records must be inert (control bytes zero) so the
    // sidecar never imports them into Tier-1 or matches them in Tier-2.
    for (const auto& rec : records) {
        const auto* rb = reinterpret_cast<const uint8_t*>(&rec);
        if (rb[60] != 0 || rb[61] != 0 || rb[62] != 0 || rb[63] != 0) {
            err = "record control bytes non-zero (suffix_len/spec_len/flags/scope_id must be 0 in pack containers)";
            return false;
        }
    }

    p += 8;
    if (!get_u32le(p, end, info.version)) { err = "truncated pack header"; return false; }
    if (info.version != kPackVersion) {
        err = "unsupported NFPCK pack version " + std::to_string(info.version) +
              " (expected " + std::to_string(kPackVersion) + "; re-pack with the current tool)";
        return false;
    }
    if (!get_u32le(p, end, info.num_entries)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.manifest_bytes)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.payload_bytes)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.manifest_hash)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.payload_hash)) { err = "truncated pack header"; return false; }
    if (!get_u64le(p, end, info.content_hash)) { err = "truncated pack header"; return false; }
    if (static_cast<size_t>(end - p) < 8) { err = "truncated pack header"; return false; }
    p += 8;  // reserved

    // Subtraction-based bounds checks: no addition that can wrap.
    const uint64_t avail = static_cast<uint64_t>(end - p);
    if (info.manifest_bytes > avail) { err = "manifest section exceeds container payload"; return false; }
    if (info.payload_bytes > avail - info.manifest_bytes) { err = "payload section exceeds container payload"; return false; }

    const uint8_t* mstart = p;
    const uint8_t* mend = mstart + info.manifest_bytes;
    const uint8_t* pstart = mend;

    const uint64_t mh = clm_fnv1a64(mstart, static_cast<size_t>(info.manifest_bytes));
    if (mh != info.manifest_hash) { err = "manifest hash mismatch"; return false; }

    // Each manifest entry needs at least 4+1+3+8+8+8 = 32 bytes; validate the
    // file-supplied count against the manifest size before allocating.
    constexpr uint64_t kMinEntryBytes = 4 + 1 + 3 + 8 + 8 + 8;
    if (static_cast<uint64_t>(info.num_entries) > info.manifest_bytes / kMinEntryBytes) {
        err = "entry count inconsistent with manifest size";
        return false;
    }

    info.files.reserve(info.num_entries);
    const uint8_t* mp = mstart;
    for (uint32_t i = 0; i < info.num_entries; ++i) {
        PackedFile pf;
        uint32_t path_len = 0;
        if (!get_u32le(mp, mend, path_len)) { err = "truncated manifest"; return false; }
        if (static_cast<uint64_t>(mend - mp) < path_len) { err = "truncated manifest path"; return false; }
        pf.rel_path.assign(reinterpret_cast<const char*>(mp), path_len);
        mp += path_len;
        uint8_t type = 0;
        if (!get_u8(mp, mend, type)) { err = "truncated manifest"; return false; }
        if (type != kEntryFile && type != kEntryDir) { err = "bad manifest entry type"; return false; }
        pf.is_dir = (type == kEntryDir);
        if (static_cast<size_t>(mend - mp) < 3) { err = "truncated manifest pad"; return false; }
        mp += 3;
        if (!get_u64le(mp, mend, pf.size)) { err = "truncated manifest"; return false; }
        if (!get_u64le(mp, mend, pf.hash)) { err = "truncated manifest"; return false; }
        if (!get_u64le(mp, mend, pf.data_offset)) { err = "truncated manifest"; return false; }
        info.files.push_back(std::move(pf));
    }
    if (mp != mend) { err = "manifest length mismatch (trailing or missing entry bytes)"; return false; }

    // Duplicate entry paths would silently overwrite each other on extract.
    {
        std::vector<std::string> paths;
        paths.reserve(info.files.size());
        for (const auto& pf : info.files) paths.push_back(pf.rel_path);
        std::sort(paths.begin(), paths.end());
        for (size_t i = 1; i < paths.size(); ++i) {
            if (paths[i - 1] == paths[i]) { err = "duplicate entry path in manifest: " + paths[i]; return false; }
        }
    }

    info.payload.assign(reinterpret_cast<const char*>(pstart), static_cast<size_t>(info.payload_bytes));
    const uint64_t ph = clm_fnv1a64(info.payload.data(), info.payload.size());
    if (ph != info.payload_hash) { err = "payload hash mismatch"; return false; }

    // Content hash: FNV-1a-64 over header[0..32) + manifest + payload.
    {
        Fnv1a64 ch;
        ch.update(pack_payload.data(), 32);
        ch.update(mstart, static_cast<size_t>(info.manifest_bytes));
        ch.update(pstart, static_cast<size_t>(info.payload_bytes));
        if (ch.final() != info.content_hash) { err = "content hash mismatch"; return false; }
    }

    return true;
}

// Resolves an entry relative path to a destination inside extract_dir,
// rejecting anything whose canonical form escapes the canonical extract dir.
bool resolve_extract_dest(const fs::path& extract_dir, const std::string& rel,
                          fs::path& out_dest, std::string& err) {
    if (!validate_extract_rel_path(rel, err)) return false;
    std::error_code ec;
    const fs::path base = fs::weakly_canonical(extract_dir, ec);
    if (ec) { err = "cannot canonicalize extract dir: " + ec.message(); return false; }
    const fs::path dest = fs::weakly_canonical(base / fs::path(rel), ec);
    if (ec) { err = "cannot canonicalize destination: " + ec.message(); return false; }
    auto bit = base.begin();
    auto dit = dest.begin();
    for (; bit != base.end(); ++bit, ++dit) {
        if (dit == dest.end() || *dit != *bit) { err = "path escapes extract directory"; return false; }
    }
    if (dit == dest.end()) { err = "path resolves to the extract directory itself"; return false; }
    out_dest = dest;
    return true;
}

// ---- Pack mode ----
int do_pack(const Options& opt) {
    std::string err;
    std::vector<FileEntry> entries;
    SkipStats skips;
    if (!collect_inputs(opt.inputs, opt.excludes, entries, skips, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    filter_output_paths(entries, opt.out_path);

    if (entries.empty()) { std::fprintf(stderr, "error: no files to pack\n"); return 1; }

    uint64_t total_file_bytes = 0;
    size_t num_files = 0, num_dirs = 0;
    for (const auto& fe : entries) {
        if (fe.is_dir) { ++num_dirs; } else { ++num_files; total_file_bytes += fe.size; }
    }
    std::fprintf(stderr, "[pack] %zu entries (%zu files, %zu dirs), %" PRIu64 " bytes\n",
                 entries.size(), num_files, num_dirs, total_file_bytes);
    std::fprintf(stderr, "[pack] skipped: %zu excluded, %zu symlinks, %zu special, %zu unreadable dirs\n",
                 skips.excluded, skips.symlink, skips.special, skips.unreadable);

    if (opt.dry_run) {
        for (const auto& fe : entries) {
            std::fprintf(stderr, "  %c %10" PRIu64 "  %s\n", fe.is_dir ? 'd' : 'f', fe.size, fe.rel_path.c_str());
        }
        std::fprintf(stderr, "[dry-run] no output written\n");
        return 0;
    }
    if (opt.out_path.empty()) { std::fprintf(stderr, "error: --out is required\n"); return 1; }

    const uint64_t hdr_flags = kHdrFlagPackContainer | (opt.clm_cold ? kHdrFlagColdTier2 : 0);
    if (opt.clm_cold) {
        // P2: --clm-cold is now functional: it validates the Tier-2 output
        // path, marks hdr.flags bit1, and documents the attach semantics.
        std::error_code ec;
        const fs::path outp(opt.out_path);
        const fs::path parent = outp.parent_path();
        if (!parent.empty() && !fs::is_directory(parent, ec)) {
            std::fprintf(stderr, "error: --clm-cold Tier-2 output directory does not exist: %s\n",
                         parent.string().c_str());
            return 1;
        }
        if (outp.extension() != ".clm") {
            std::fprintf(stderr, "[pack] warning: --clm-cold output '%s' does not have a .clm extension\n",
                         opt.out_path.c_str());
        }
        std::fprintf(stderr,
                     "[pack] --clm-cold: Tier-2 cold container (attach via server --clm-cold-path). "
                     "model_hash64=0 (server keeps its weights/tokenizer fingerprint), "
                     "hdr.flags=0x%" PRIx64 ", all records inert (suffix_len=0)\n",
                     hdr_flags);
    }

    uint64_t max_bytes = 0;
    if (opt.max_mib > 0) {
        max_bytes = opt.max_mib > (std::numeric_limits<uint64_t>::max() >> 20)
                        ? std::numeric_limits<uint64_t>::max()
                        : (opt.max_mib << 20);
    }

    std::vector<char> chunk_buf(kStreamChunkBytes);

    // Pass 1: hash every file (manifest hashes + payload layout).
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

    // NFPCK header bytes [0..32): known before the payload is written.
    std::string header32;
    header32.append(kPackMagic, 8);
    put_u32le(header32, kPackVersion);
    put_u32le(header32, static_cast<uint32_t>(entries.size()));
    put_u64le(header32, static_cast<uint64_t>(manifest.size()));
    put_u64le(header32, payload_offset);

    // P2: enforce --max-mib BEFORE writing the temp payload.
    if (max_bytes > 0) {
        if (payload_offset > std::numeric_limits<uint64_t>::max() - kPackHeaderBytes ||
            static_cast<uint64_t>(manifest.size()) >
                std::numeric_limits<uint64_t>::max() - kPackHeaderBytes - payload_offset) {
            std::fprintf(stderr, "error: input too large\n");
            return 1;
        }
        const uint64_t total_payload = kPackHeaderBytes + static_cast<uint64_t>(manifest.size()) + payload_offset;
        if (total_payload > std::numeric_limits<uint64_t>::max() - (kRecordPayloadBytes - 1)) {
            std::fprintf(stderr, "error: input too large\n");
            return 1;
        }
        const uint64_t num_records_est = (total_payload + kRecordPayloadBytes - 1) / kRecordPayloadBytes;
        if (num_records_est > (std::numeric_limits<uint64_t>::max() - sizeof(ClmHeader)) / sizeof(ClmRecord)) {
            std::fprintf(stderr, "error: input too large\n");
            return 1;
        }
        const uint64_t container_est = sizeof(ClmHeader) + num_records_est * sizeof(ClmRecord);
        if (container_est > max_bytes) {
            std::fprintf(stderr,
                         "error: output would be %" PRIu64 " bytes, exceeding --max-mib cap %" PRIu64
                         " (aborted before writing the payload)\n",
                         container_est, max_bytes);
            return 1;
        }
    }

    // Pass 2: write the payload temp while re-hashing every file (detects
    // inputs changing between the hash pass and the write pass) and
    // accumulating the payload + content hashes.
    const std::string payload_tmp = opt.out_path + ".payload.tmp";
    uint64_t payload_hash_val = 0, content_hash_val = 0;
    {
        std::ofstream pout(payload_tmp, std::ios::binary | std::ios::trunc);
        if (!pout) { std::fprintf(stderr, "error: cannot create %s\n", payload_tmp.c_str()); return 1; }
        Fnv1a64 payload_hasher, content_hasher;
        content_hasher.update(header32.data(), header32.size());
        content_hasher.update(manifest.data(), manifest.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            const FileEntry& fe = entries[i];
            if (fe.is_dir) continue;
            std::ifstream in(fe.abs_path, std::ios::binary);
            if (!in) {
                std::fprintf(stderr, "error: cannot open %s\n", fe.abs_path.string().c_str());
                std::error_code ec; fs::remove(payload_tmp, ec);
                return 1;
            }
            Fnv1a64 file_hasher;
            uint64_t remaining = fe.size;
            while (remaining > 0) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, kStreamChunkBytes));
                in.read(chunk_buf.data(), static_cast<std::streamsize>(want));
                const std::streamsize got = in.gcount();
                if (got <= 0) {
                    std::fprintf(stderr, "error: cannot read %s (file changed during pack?)\n",
                                 fe.abs_path.string().c_str());
                    std::error_code ec; fs::remove(payload_tmp, ec);
                    return 1;
                }
                pout.write(chunk_buf.data(), got);
                file_hasher.update(chunk_buf.data(), static_cast<size_t>(got));
                payload_hasher.update(chunk_buf.data(), static_cast<size_t>(got));
                content_hasher.update(chunk_buf.data(), static_cast<size_t>(got));
                remaining -= static_cast<uint64_t>(got);
            }
            if (file_hasher.final() != file_hashes[i]) {
                std::fprintf(stderr, "error: input changed during pack (content hash mismatch): %s\n",
                             fe.abs_path.string().c_str());
                std::error_code ec; fs::remove(payload_tmp, ec);
                return 1;
            }
            std::error_code ec3;
            const uint64_t now_size = static_cast<uint64_t>(fs::file_size(fe.abs_path, ec3));
            if (ec3 || now_size != fe.size) {
                std::fprintf(stderr, "error: input changed during pack (size): %s\n",
                             fe.abs_path.string().c_str());
                std::error_code ec; fs::remove(payload_tmp, ec);
                return 1;
            }
        }
        pout.flush();
        if (!pout) { std::fprintf(stderr, "error: payload write failed\n"); std::error_code ec; fs::remove(payload_tmp, ec); return 1; }
        payload_hash_val = payload_hasher.final();
        content_hash_val = content_hasher.final();
    }

    std::string pack_header = header32;
    put_u64le(pack_header, manifest_hash);
    put_u64le(pack_header, payload_hash_val);
    put_u64le(pack_header, content_hash_val);
    pack_header.append(8, '\0');

    std::fprintf(stderr, "[pack] assembling container...\n");
    if (!write_clm_container_streaming(opt.out_path, pack_header, manifest,
                                       payload_tmp, payload_offset, hdr_flags,
                                       payload_hash_val, content_hash_val, max_bytes, err)) {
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
    std::fprintf(stderr,
                 "[verify] entries: %u, payload: %" PRIu64 " bytes, model_hash64: %016" PRIx64
                 ", hdr_flags: 0x%" PRIx64 "\n",
                 info.num_entries, info.payload_bytes, info.model_hash64, info.hdr_flags);

    // Pass 1: verify every entry (path safety, bounds, hash). Only entries
    // that pass ALL checks are eligible for extraction (P1-1/P1-2). Bounds
    // use subtraction so data_offset+size cannot wrap.
    std::vector<char> entry_ok(info.files.size(), 0);
    size_t ok_entries = 0, fail_entries = 0;
    for (size_t i = 0; i < info.files.size(); ++i) {
        const PackedFile& pf = info.files[i];
        std::string path_err;
        if (!validate_extract_rel_path(pf.rel_path, path_err)) {
            std::fprintf(stderr, "[verify] FAIL: '%s' (unsafe path: %s)\n",
                         pf.rel_path.c_str(), path_err.c_str());
            ++fail_entries;
            continue;
        }
        if (pf.is_dir) { entry_ok[i] = 1; ++ok_entries; continue; }
        const uint64_t payload_size = static_cast<uint64_t>(info.payload.size());
        if (pf.data_offset > payload_size || pf.size > payload_size - pf.data_offset) {
            std::fprintf(stderr, "[verify] FAIL: '%s' (data offset/size out of bounds)\n",
                         pf.rel_path.c_str());
            ++fail_entries;
            continue;
        }
        const uint64_t h = clm_fnv1a64(info.payload.data() + pf.data_offset,
                                       static_cast<size_t>(pf.size));
        if (h != pf.hash) {
            std::fprintf(stderr, "[verify] FAIL: '%s' (hash mismatch)\n", pf.rel_path.c_str());
            ++fail_entries;
            continue;
        }
        entry_ok[i] = 1;
        ++ok_entries;
    }
    std::fprintf(stderr, "[verify] entries: %zu OK, %zu FAILED\n", ok_entries, fail_entries);

    // Pass 2: extract ONLY fully verified entries, each resolved inside the
    // canonical extract directory.
    if (!opt.extract_dir.empty()) {
        std::error_code ec;
        fs::create_directories(opt.extract_dir, ec);
        if (ec) {
            std::fprintf(stderr, "[verify] FAIL: cannot create extract dir %s: %s\n",
                         opt.extract_dir.c_str(), ec.message().c_str());
            return 1;
        }
        size_t extracted = 0;
        for (size_t i = 0; i < info.files.size(); ++i) {
            const PackedFile& pf = info.files[i];
            if (!entry_ok[i]) {
                std::fprintf(stderr, "[verify] SKIP: '%s' (failed verification, not extracted)\n",
                             pf.rel_path.c_str());
                continue;
            }
            fs::path dest;
            std::string derr;
            if (!resolve_extract_dest(fs::path(opt.extract_dir), pf.rel_path, dest, derr)) {
                std::fprintf(stderr, "[verify] FAIL: '%s' (%s)\n", pf.rel_path.c_str(), derr.c_str());
                ++fail_entries;
                continue;
            }
            if (pf.is_dir) {
                fs::create_directories(dest, ec);
                if (ec) {
                    std::fprintf(stderr, "[verify] FAIL: cannot create dir %s\n", dest.string().c_str());
                    ++fail_entries;
                }
                continue;
            }
            fs::create_directories(dest.parent_path(), ec);
            std::ofstream out(dest, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::fprintf(stderr, "[verify] FAIL: cannot create %s\n", dest.string().c_str());
                ++fail_entries;
                continue;
            }
            out.write(info.payload.data() + pf.data_offset, static_cast<std::streamsize>(pf.size));
            if (!out) {
                std::fprintf(stderr, "[verify] FAIL: cannot write %s\n", dest.string().c_str());
                ++fail_entries;
                continue;
            }
            ++extracted;
        }
        std::fprintf(stderr, "[verify] extracted %zu files to %s\n", extracted, opt.extract_dir.c_str());
    }

    if (fail_entries > 0) {
        std::fprintf(stderr, "[verify] RESULT: FAILED (%zu failures)\n", fail_entries);
        return 1;
    }
    std::fprintf(stderr, "[verify] RESULT: OK (lossless round-trip verified)\n");
    return 0;
}

// ---- Self-test fixtures ----

// Builds a .clm container from raw NFPCK parts with correct hashes, so
// --self-test can craft malicious fixtures end-to-end. The size/count header
// fields may be overridden (e.g. wrap-around values) while the hashes always
// cover the actual manifest/payload bytes.
bool write_raw_container_for_test(const std::string& out_path,
                                  uint32_t num_entries_field,
                                  uint64_t manifest_bytes_field,
                                  uint64_t payload_bytes_field,
                                  const std::string& manifest,
                                  const std::string& payload,
                                  uint64_t hdr_flags,
                                  std::string& err) {
    std::string header32;
    header32.append(kPackMagic, 8);
    put_u32le(header32, kPackVersion);
    put_u32le(header32, num_entries_field);
    put_u64le(header32, manifest_bytes_field);
    put_u64le(header32, payload_bytes_field);
    const uint64_t manifest_hash = clm_fnv1a64(manifest.data(), manifest.size());
    const uint64_t payload_hash = clm_fnv1a64(payload.data(), payload.size());
    Fnv1a64 ch;
    ch.update(header32.data(), header32.size());
    ch.update(manifest.data(), manifest.size());
    ch.update(payload.data(), payload.size());
    const uint64_t content_hash = ch.final();
    std::string pack_header = header32;
    put_u64le(pack_header, manifest_hash);
    put_u64le(pack_header, payload_hash);
    put_u64le(pack_header, content_hash);
    pack_header.append(8, '\0');

    const std::string payload_tmp = out_path + ".selftest.payload.tmp";
    {
        std::ofstream po(payload_tmp, std::ios::binary | std::ios::trunc);
        po.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!po) { err = "failed to write self-test payload temp"; return false; }
    }
    const bool ok = write_clm_container_streaming(out_path, pack_header, manifest,
                                                  payload_tmp, payload.size(), hdr_flags,
                                                  payload_hash, content_hash, 0, err);
    std::error_code ec;
    fs::remove(payload_tmp, ec);
    return ok;
}

std::string read_file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return "";
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool compare_trees(const fs::path& a, const fs::path& b, const std::string& skip_name) {
    size_t compared = 0;
    std::error_code ec;
    for (const auto& de : fs::recursive_directory_iterator(a, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) return false;
        const fs::path rel = fs::relative(de.path(), a, ec);
        if (ec) return false;
        if (!skip_name.empty() && rel.filename() == skip_name) continue;
        const fs::path other = b / rel;
        std::error_code ec2;
        if (de.is_directory(ec2)) {
            if (!fs::is_directory(other, ec2)) return false;
            continue;
        }
        if (!de.is_regular_file(ec2)) continue;
        if (!fs::is_regular_file(other, ec2)) return false;
        if (fs::file_size(de.path(), ec2) != fs::file_size(other, ec2)) return false;
        std::ifstream fa(de.path(), std::ios::binary), fb(other, std::ios::binary);
        std::vector<char> ba(4096), bb(4096);
        while (fa && fb) {
            fa.read(ba.data(), static_cast<std::streamsize>(ba.size()));
            fb.read(bb.data(), static_cast<std::streamsize>(bb.size()));
            if (fa.gcount() != fb.gcount()) return false;
            if (fa.gcount() == 0) break;
            if (std::memcmp(ba.data(), bb.data(), static_cast<size_t>(fa.gcount())) != 0) return false;
        }
        ++compared;
    }
    return compared > 0;
}

// ---- Self-test ----
int do_self_test() {
    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / "megaslot_clm_pack_selftest";
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    size_t failures = 0;
    auto check = [&](bool cond, const std::string& what) {
        if (cond) {
            std::fprintf(stderr, "[self-test] ok: %s\n", what.c_str());
        } else {
            std::fprintf(stderr, "[self-test] FAIL: %s\n", what.c_str());
            ++failures;
        }
    };

    // ---- Phase A: round-trip ----
    std::fprintf(stderr, "[self-test] phase A: round-trip...\n");
    const fs::path tree = base / "tree";
    fs::create_directories(tree / "sub dir", ec);
    fs::create_directories(tree / "empty_dir", ec);
    { std::ofstream f(tree / "empty.bin", std::ios::binary); }
    { std::ofstream f(tree / "hello world.txt", std::ios::binary); f << "Hello, CLM pack!\nLine 2\n"; }
    {
        std::ofstream f(tree / "sub dir" / "all_bytes.bin", std::ios::binary);
        for (int r = 0; r < 100; ++r)
            for (int i = 0; i < 256; ++i) { const char c = static_cast<char>(i ^ r); f.write(&c, 1); }
    }
    { std::ofstream f(tree / "utf8_name.txt", std::ios::binary); f << "utf8 content\n"; }
    {
        std::ofstream f(tree / "sub dir" / "random_1mib.bin", std::ios::binary);
        uint32_t x = 12345;
        std::vector<char> buf(65536);
        for (size_t off = 0; off < (1u << 20); off += buf.size()) {
            for (auto& c : buf) { x = x * 1664525u + 1013904223u; c = static_cast<char>((x >> 24) & 0xFF); }
            f.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        }
    }

    const fs::path clm_path = base / "tree.pack.clm";
    Options pack_opt;
    pack_opt.inputs = {tree.string()};
    pack_opt.out_path = clm_path.string();
    pack_opt.clm_cold = true;
    pack_opt.excludes = {};
    check(do_pack(pack_opt) == 0, "pack round-trip tree");

    Options verify_opt;
    verify_opt.verify_path = clm_path.string();
    check(do_verify(verify_opt) == 0, "verify round-trip container");

    const fs::path extract_dir = base / "extracted";
    Options extract_opt;
    extract_opt.verify_path = clm_path.string();
    extract_opt.extract_dir = extract_dir.string();
    check(do_verify(extract_opt) == 0, "extract round-trip container");
    check(compare_trees(tree, extract_dir, ""), "round-trip byte-identical");

    // ---- Phase B: header invariants (P1-4) ----
    std::fprintf(stderr, "[self-test] phase B: header invariants...\n");
    {
        const std::string bytes = read_file_bytes(clm_path);
        const bool big_enough = bytes.size() >= sizeof(ClmHeader) + sizeof(ClmRecord);
        ClmHeader h{};
        if (big_enough) std::memcpy(&h, bytes.data(), sizeof(h));
        check(big_enough && std::memcmp(h.magic, kClmMagic, sizeof(kClmMagic)) == 0, "container magic NFCLM01");
        check(big_enough && h.version == kClmFormatVersion, "container CLM version 1");
        check(big_enough && h.model_hash64 == 0, "model_hash64 is 0 (server adopt semantics)");
        check(big_enough && (h.flags & kHdrFlagPackContainer) != 0, "hdr.flags bit0 pack marker set");
        check(big_enough && (h.flags & kHdrFlagColdTier2) != 0, "hdr.flags bit1 cold marker set (--clm-cold)");
        if (big_enough) {
            const auto* rec = reinterpret_cast<const uint8_t*>(bytes.data() + sizeof(ClmHeader));
            check(rec[60] == 0 && rec[61] == 0 && rec[62] == 0 && rec[63] == 0,
                  "record control bytes zero (inert records)");
            std::string payload;
            const size_t nrec = (bytes.size() - sizeof(ClmHeader)) / sizeof(ClmRecord);
            for (size_t i = 0; i < nrec && payload.size() < kPackHeaderBytes; ++i) {
                const auto* r = reinterpret_cast<const uint8_t*>(
                    bytes.data() + sizeof(ClmHeader) + i * sizeof(ClmRecord));
                payload.append(reinterpret_cast<const char*>(r + 8), kRecordPayloadBytes);
            }
            check(payload.size() >= 16 && std::memcmp(payload.data(), kPackMagic, 8) == 0,
                  "NFPCK magic in payload");
            uint32_t v = 0;
            if (payload.size() >= 16) {
                const auto* q = reinterpret_cast<const uint8_t*>(payload.data()) + 8;
                v = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                    (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            }
            check(v == kPackVersion, "NFPCK format version 2");
        }
    }

    // ---- Phase C: determinism + output-inside-input exclusion ----
    std::fprintf(stderr, "[self-test] phase C: determinism + output exclusion...\n");
    const fs::path det = base / "det";
    fs::create_directories(det, ec);
    { std::ofstream f(det / "a.txt", std::ios::binary); f << "A\n"; }
    { std::ofstream f(det / "b.txt", std::ios::binary); f << "B\n"; }
    const fs::path det_clm = det / "pack.clm";  // output INSIDE the input dir
    Options det_opt;
    det_opt.inputs = {det.string()};
    det_opt.out_path = det_clm.string();
    det_opt.excludes = {};
    check(do_pack(det_opt) == 0, "pack determinism run 1");
    const std::string bytes1 = read_file_bytes(det_clm);
    check(do_pack(det_opt) == 0, "pack determinism run 2 (output exists inside input)");
    const std::string bytes2 = read_file_bytes(det_clm);
    check(!bytes1.empty() && bytes1 == bytes2, "determinism + output-inside-input exclusion");
    Options det_ver;
    det_ver.verify_path = det_clm.string();
    det_ver.extract_dir = (base / "det_x").string();
    check(do_verify(det_ver) == 0, "verify determinism container");
    check(compare_trees(det, base / "det_x", "pack.clm"), "determinism extract matches (pack.clm not packed)");

    // ---- Phase D: duplicate input relative path collision (P1-5) ----
    std::fprintf(stderr, "[self-test] phase D: duplicate input collision...\n");
    const fs::path dup = base / "dup";
    fs::create_directories(dup / "a", ec);
    fs::create_directories(dup / "b", ec);
    { std::ofstream f(dup / "a" / "README.md", std::ios::binary); f << "one\n"; }
    { std::ofstream f(dup / "b" / "README.md", std::ios::binary); f << "two\n"; }
    Options dup_opt;
    dup_opt.inputs = {(dup / "a").string(), (dup / "b").string()};
    dup_opt.out_path = (base / "dup.clm").string();
    dup_opt.excludes = {};
    check(do_pack(dup_opt) != 0, "duplicate input relative path rejected");

    // ---- Phase E: exclude component-wise + symlink skip ----
    std::fprintf(stderr, "[self-test] phase E: excludes and symlinks...\n");
    const fs::path excl = base / "excl";
    fs::create_directories(excl / ".git", ec);
    fs::create_directories(excl / ".github", ec);
    { std::ofstream f(excl / ".git" / "config", std::ios::binary); f << "git\n"; }
    { std::ofstream f(excl / ".gitignore", std::ios::binary); f << "ign\n"; }
    { std::ofstream f(excl / ".github" / "wf.yml", std::ios::binary); f << "wf\n"; }
    { std::ofstream f(excl / "keep.txt", std::ios::binary); f << "keep\n"; }
    {
        std::error_code ec4;
        fs::create_symlink("keep.txt", excl / "link", ec4);
    }
    Options excl_opt;
    excl_opt.inputs = {excl.string()};
    excl_opt.out_path = (base / "excl.clm").string();
    excl_opt.excludes = {".git", "node_modules", "__pycache__"};
    check(do_pack(excl_opt) == 0, "pack exclude tree");
    Options excl_ver;
    excl_ver.verify_path = (base / "excl.clm").string();
    excl_ver.extract_dir = (base / "excl_x").string();
    check(do_verify(excl_ver) == 0, "verify exclude tree");
    check(fs::exists(base / "excl_x" / ".gitignore", ec), ".gitignore kept (component-wise exclude)");
    check(fs::exists(base / "excl_x" / ".github" / "wf.yml", ec), ".github kept (component-wise exclude)");
    check(!fs::exists(base / "excl_x" / ".git", ec), ".git excluded");
    check(fs::exists(base / "excl_x" / "keep.txt", ec), "keep.txt kept");
    check(!fs::exists(fs::symlink_status(base / "excl_x" / "link", ec)), "symlink not packed");

    // ---- Phase F: malicious fixtures (P1-1/P1-2/P1-3) ----
    std::fprintf(stderr, "[self-test] phase F: malicious fixtures...\n");
    const fs::path mal = base / "mal";
    fs::create_directories(mal, ec);

    auto make_entry = [](const std::string& rel, uint8_t type, uint64_t size, uint64_t hash, uint64_t off) {
        std::string m;
        put_u32le(m, static_cast<uint32_t>(rel.size()));
        m.append(rel);
        put_u8(m, type);
        m.append(3, '\0');
        put_u64le(m, size);
        put_u64le(m, hash);
        put_u64le(m, off);
        return m;
    };

    const std::string evil_payload = "EVIL-PAYLOAD";
    const uint64_t evil_hash = clm_fnv1a64(evil_payload.data(), evil_payload.size());

    // F1: path traversal entries, end-to-end through verify+extract.
    {
        const char* evil_paths[] = {"../evil.txt", "a/../../evil.txt", "C:\\evil.txt", "C:/evil.txt", "..\\evil.txt"};
        for (size_t k = 0; k < sizeof(evil_paths) / sizeof(evil_paths[0]); ++k) {
            const std::string manifest =
                make_entry(evil_paths[k], kEntryFile, evil_payload.size(), evil_hash, 0);
            const fs::path mclm = mal / ("evil_" + std::to_string(k) + ".clm");
            std::string werr;
            check(write_raw_container_for_test(mclm.string(), 1,
                                               static_cast<uint64_t>(manifest.size()),
                                               static_cast<uint64_t>(evil_payload.size()),
                                               manifest, evil_payload, kHdrFlagPackContainer, werr),
                  "craft traversal fixture " + std::to_string(k));
            const fs::path xdir = mal / "x";
            Options mo;
            mo.verify_path = mclm.string();
            check(do_verify(mo) != 0, std::string("traversal rejected (verify only): ") + evil_paths[k]);
            mo.extract_dir = xdir.string();
            check(do_verify(mo) != 0, std::string("traversal rejected (verify+extract): ") + evil_paths[k]);
        }
        // Absolute path entry.
        const std::string abs_rel = (mal / "abs_evil.txt").string();
        const std::string manifest =
            make_entry(abs_rel, kEntryFile, evil_payload.size(), evil_hash, 0);
        const fs::path mclm = mal / "evil_abs.clm";
        std::string werr;
        check(write_raw_container_for_test(mclm.string(), 1,
                                           static_cast<uint64_t>(manifest.size()),
                                           static_cast<uint64_t>(evil_payload.size()),
                                           manifest, evil_payload, kHdrFlagPackContainer, werr),
              "craft absolute-path fixture");
        Options mo;
        mo.verify_path = mclm.string();
        mo.extract_dir = (mal / "x").string();
        check(do_verify(mo) != 0, "absolute path rejected");
        check(!fs::exists(mal / "evil.txt", ec), "no traversal write at extract parent");
        check(!fs::exists(base / "evil.txt", ec), "no traversal write at base");
        check(!fs::exists(mal / "abs_evil.txt", ec), "no absolute-path write");
    }

    // F2: out-of-bounds data_offset (wrap-around) entry.
    {
        const std::string manifest =
            make_entry("oob.bin", kEntryFile, 2, 0, std::numeric_limits<uint64_t>::max());
        const fs::path mclm = mal / "oob.clm";
        std::string werr;
        check(write_raw_container_for_test(mclm.string(), 1,
                                           static_cast<uint64_t>(manifest.size()), 2,
                                           manifest, "AB", kHdrFlagPackContainer, werr),
              "craft oob fixture");
        Options mo;
        mo.verify_path = mclm.string();
        mo.extract_dir = (mal / "x").string();
        check(do_verify(mo) != 0, "out-of-bounds data_offset rejected without crash");
    }

    // F3: wrap-around manifest_bytes header field.
    {
        const std::string one = "X";
        const std::string manifest =
            make_entry("f.bin", kEntryFile, 1, clm_fnv1a64(one.data(), 1), 0);
        const fs::path mclm = mal / "wrap.clm";
        std::string werr;
        check(write_raw_container_for_test(mclm.string(), 1,
                                           std::numeric_limits<uint64_t>::max(), 1,
                                           manifest, one, kHdrFlagPackContainer, werr),
              "craft wrap fixture");
        Options mo;
        mo.verify_path = mclm.string();
        check(do_verify(mo) != 0, "wrap-around manifest_bytes rejected");
    }

    // F4: duplicate entry paths inside one manifest.
    {
        const std::string manifest =
            make_entry("dup.txt", kEntryFile, 1, clm_fnv1a64("Z", 1), 0) +
            make_entry("dup.txt", kEntryFile, 1, clm_fnv1a64("Z", 1), 1);
        const fs::path mclm = mal / "dupentry.clm";
        std::string werr;
        check(write_raw_container_for_test(mclm.string(), 2,
                                           static_cast<uint64_t>(manifest.size()), 2,
                                           manifest, "ZZ", kHdrFlagPackContainer, werr),
              "craft duplicate-entry fixture");
        Options mo;
        mo.verify_path = mclm.string();
        check(do_verify(mo) != 0, "duplicate manifest entry paths rejected");
    }

    // F5: truncated / corrupted / trailing-byte containers.
    {
        const std::string bytes = read_file_bytes(clm_path);
        const fs::path truncp = mal / "truncated.clm";
        { std::ofstream f(truncp, std::ios::binary); f.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2)); }
        Options t1;
        t1.verify_path = truncp.string();
        check(do_verify(t1) != 0, "truncated container rejected");

        std::string corrupt = bytes;
        if (corrupt.size() > sizeof(ClmHeader) + 100) corrupt[sizeof(ClmHeader) + 100] ^= 0xFF;
        const fs::path corrp = mal / "corrupt.clm";
        { std::ofstream f(corrp, std::ios::binary); f.write(corrupt.data(), static_cast<std::streamsize>(corrupt.size())); }
        Options t2;
        t2.verify_path = corrp.string();
        check(do_verify(t2) != 0, "corrupted container rejected");

        std::string trailing = bytes;
        trailing.push_back('\0');
        const fs::path trailp = mal / "trailing.clm";
        { std::ofstream f(trailp, std::ios::binary); f.write(trailing.data(), static_cast<std::streamsize>(trailing.size())); }
        Options t3;
        t3.verify_path = trailp.string();
        check(do_verify(t3) != 0, "trailing-byte container rejected");
    }

    // F6: validate_extract_rel_path unit checks.
    {
        const char* bad[] = {"", "..", "../evil", "/abs", "C:\\evil", "C:/evil", "C:evil",
                             "a/../../b", "a/..", "\\rooted", "a/b/../../../c"};
        for (const char* s : bad) {
            std::string e;
            check(!validate_extract_rel_path(s, e), std::string("reject path: '") + s + "'");
        }
        const std::string with_nul("a\0b", 3);
        { std::string e; check(!validate_extract_rel_path(with_nul, e), "reject embedded NUL"); }
        const char* good[] = {"a", "a/b/c.txt", ".gitignore", ".github/workflows/x.yml",
                              "hello world.txt", "a//b", "x.y"};
        for (const char* s : good) {
            std::string e;
            check(validate_extract_rel_path(s, e), std::string("accept path: '") + s + "'");
        }
    }

    fs::remove_all(base, ec);

    if (failures > 0) {
        std::fprintf(stderr, "[self-test] RESULT: FAILED (%zu failures)\n", failures);
        return 1;
    }
    std::fprintf(stderr, "[self-test] RESULT: OK (all phases passed)\n");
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
