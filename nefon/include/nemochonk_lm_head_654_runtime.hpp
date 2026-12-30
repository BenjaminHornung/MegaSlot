#pragma once

// ============================================================================
// W8-1: Tiered 6/5/4 bpw lm_head Runtime Manager & M654 Binary Container
// ============================================================================
// Header-only C++20 host runtime bridging nemochonk_lm_head_654.hpp (bit-exact
// packer, footprint, vocab permutation) with
// v7_rdna3::launch_lm_head_tiered_654_1dispatch (1 dispatch, 1,152 WGs).
//
// Dependencies: C++ stdlib + env_compat.hpp only (zero JsonValue -> the header
// is 100% hipcc-safe; it compiles unchanged under g++ and hipcc).
//
//   * Env gate NEFON_LM_HEAD_TIERED_654 (MEGASLOT_LM_HEAD_TIERED_654 wins):
//     pure opt-in, default OFF. Unset / empty / "0" / "false" / garbage all
//     resolve to OFF (fail-closed); only 1 / true / yes / on enable it.
//   * M654 container: 128-byte little-endian header (Tiered654Header geometry
//     protected by CRC32-IEEE) + payload CRC32-IEEE + payload FNV-1a 64,
//     followed by the slabs in fixed order w6 | w5 | w4 | row_sc | inv_perm.
//     load_m654_file() fails closed on bad magic / version, header CRC
//     mismatch, inconsistent geometry, truncated or over-long files and any
//     payload bit flip. Slabs are sized exactly from the validated header and
//     read straight into place (no staging copy, no reallocation).
//   * Tiered654LmHeadHostImage: exact contiguous slabs + exact byte accounting
//     (Core-v6 default: 284,295,168 B resident = -53.4375 MiB weights+inv_perm
//     / -52.875 MiB incl. row_sc vs the 324 MiB uniform 6 bpw output.trellis).
//   * Tiered654LmHeadRuntime: move-only hipMalloc / hipMemcpy / hipFree
//     lifecycle + single-dispatch launch on HIP builds. CPU-only builds get a
//     clean stub: upload() returns false, loaded() stays false, 0 B allocated.
//   * eval_logits_cpu(): bit-exact mirror of lm_head_tiered_654_1dispatch_kernel
//     (srow -> WG tier -> slab row -> dequant_dot_row -> logits[inv_perm[srow]]).
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::lm_head_654 {
namespace v7 = hf::nemochonk::v7_rdna3;

// ----------------------------------------------------------------------------
// Opt-in Environment Gate (default OFF)
// ----------------------------------------------------------------------------
inline constexpr const char* kEnvTiered654 = "NEFON_LM_HEAD_TIERED_654";
inline constexpr const char* kEnvTiered854 = "NEFON_LM_HEAD_TIERED_854";
inline constexpr const char* kEnvLmHead854Int8Sym = "NEFON_LM_HEAD_854_INT8_SYM";

// Pure parser: only "1" / "true" / "yes" / "on" (case-insensitive, whitespace
// ignored) enable the gate. Everything else (unset, empty, "0", "false",
// "no", "off", garbage, over-long tokens) leaves it OFF.
inline bool parse_lm_head_tiered_654_flag(const char* raw) noexcept {
    if (raw == nullptr) return false;
    char norm[16];
    size_t n = 0u;
    for (const char* p = raw; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isspace(c)) continue;
        if (n >= sizeof(norm)) return false;
        norm[n++] = static_cast<char>(std::tolower(c));
    }
    const std::string_view s(norm, n);
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

// Reads NEFON_LM_HEAD_TIERED_654 via hf::env::get (MEGASLOT_* takes priority).
inline bool parse_lm_head_tiered_654_env() {
    return parse_lm_head_tiered_654_flag(hf::env::get(kEnvTiered654));
}

// Reads NEFON_LM_HEAD_TIERED_854 via hf::env::get (MEGASLOT_* takes priority).
inline bool parse_lm_head_tiered_854_env() {
    return parse_lm_head_tiered_654_flag(hf::env::get(kEnvTiered854));
}

// Reads NEFON_LM_HEAD_854_INT8_SYM via hf::env::get (MEGASLOT_* takes priority).
inline bool parse_lm_head_854_int8_sym_env() {
    return parse_lm_head_tiered_654_flag(hf::env::get(kEnvLmHead854Int8Sym));
}

// ----------------------------------------------------------------------------
// Checksums: CRC32-IEEE (reflected poly 0xEDB88320; identical values to
// nemochonk_audit_dump.hpp::crc32_ieee, table-driven for 284 MiB payloads) and
// FNV-1a 64. Streaming "append" forms allow chunked hashing without staging.
// ----------------------------------------------------------------------------
inline constexpr uint64_t kFnv1a64OffsetBasis = 0xcbf29ce484222325ull;
inline constexpr uint64_t kFnv1a64Prime = 0x00000100000001b3ull;

inline uint64_t fnv1a64_append(uint64_t h, const void* data, size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= kFnv1a64Prime;
    }
    return h;
}

namespace m654_detail {

inline const std::array<uint32_t, 256>& crc32_table() noexcept {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

inline void put_u32(uint8_t* p, uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline void put_u64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline uint32_t get_u32(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
inline uint64_t get_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

}  // namespace m654_detail

// Streaming CRC32 in pre-finalized form: start from 0xFFFFFFFF, feed chunks,
// finalize with `~crc`.
inline uint32_t crc32_append(uint32_t crc, const void* data, size_t bytes) noexcept {
    const auto& tbl = m654_detail::crc32_table();
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

inline uint32_t crc32_ieee(const void* data, size_t bytes) noexcept {
    return ~crc32_append(0xFFFFFFFFu, data, bytes);
}

// ----------------------------------------------------------------------------
// M654 Container Header (128 B, little-endian)
//   [ 0.. 47) 12 x u32  Tiered654Header scalar fields (same order as struct)
//   [48.. 88)  5 x u64  w6/w5/w4/row_sc/inv_perm bytes
//   [88.. 92)  u32      header_crc32  = CRC32-IEEE over header[0..88)
//   [92.. 96)  u32      payload_crc32 = CRC32-IEEE over payload
//   [96..104)  u64      payload_fnv1a64 = FNV-1a 64 over payload
//   [104..128) zero padding
// ----------------------------------------------------------------------------
inline constexpr uint32_t kM654HeaderSize = 128u;
inline constexpr size_t kM654HeaderCrcOffset = 88u;
inline constexpr size_t kM654PayloadCrcOffset = 92u;
inline constexpr size_t kM654PayloadFnvOffset = 96u;

using M654HeaderBytes = std::array<uint8_t, kM654HeaderSize>;

struct M654FileMeta {
    Tiered654Header header;
    uint32_t header_crc32 = 0u;
    uint32_t payload_crc32 = 0u;
    uint64_t payload_fnv1a64 = 0u;

    uint64_t payload_bytes() const noexcept {
        return header.w6_bytes + header.w5_bytes + header.w4_bytes +
               header.row_sc_bytes + header.inv_perm_bytes;
    }
};

inline M654HeaderBytes encode_m654_header(const Tiered654Header& h,
                                          uint32_t payload_crc32,
                                          uint64_t payload_fnv1a64) noexcept {
    using m654_detail::put_u32;
    using m654_detail::put_u64;
    M654HeaderBytes b{};  // zero padding [104, 128)
    uint8_t* p = b.data();
    put_u32(p + 0, h.magic);
    put_u32(p + 4, h.version);
    put_u32(p + 8, h.vocab_size);
    put_u32(p + 12, h.hidden_dim);
    put_u32(p + 16, h.rows_per_wg);
    put_u32(p + 20, h.weights_per_ring);
    put_u32(p + 24, h.rings_per_row);
    put_u32(p + 28, h.g6_end_wg);
    put_u32(p + 32, h.g5_end_wg);
    put_u32(p + 36, h.pin_special_count);
    put_u32(p + 40, h.mul1_const);
    put_u32(p + 44, h.flags);
    put_u64(p + 48, h.w6_bytes);
    put_u64(p + 56, h.w5_bytes);
    put_u64(p + 64, h.w4_bytes);
    put_u64(p + 72, h.row_sc_bytes);
    put_u64(p + 80, h.inv_perm_bytes);
    put_u32(p + kM654HeaderCrcOffset, crc32_ieee(p, kM654HeaderCrcOffset));
    put_u32(p + kM654PayloadCrcOffset, payload_crc32);
    put_u64(p + kM654PayloadFnvOffset, payload_fnv1a64);
    return b;
}

// Decodes and validates magic, version, header CRC32 and geometry consistency.
// Throws std::runtime_error (fail-closed) on the first violated check.
inline M654FileMeta decode_m654_header(const M654HeaderBytes& b) {
    using m654_detail::get_u32;
    using m654_detail::get_u64;
    const uint8_t* p = b.data();
    M654FileMeta m{};
    Tiered654Header& h = m.header;
    h.magic = get_u32(p + 0);
    h.version = get_u32(p + 4);
    h.vocab_size = get_u32(p + 8);
    h.hidden_dim = get_u32(p + 12);
    h.rows_per_wg = get_u32(p + 16);
    h.weights_per_ring = get_u32(p + 20);
    h.rings_per_row = get_u32(p + 24);
    h.g6_end_wg = get_u32(p + 28);
    h.g5_end_wg = get_u32(p + 32);
    h.pin_special_count = get_u32(p + 36);
    h.mul1_const = get_u32(p + 40);
    h.flags = get_u32(p + 44);
    h.w6_bytes = get_u64(p + 48);
    h.w5_bytes = get_u64(p + 56);
    h.w4_bytes = get_u64(p + 64);
    h.row_sc_bytes = get_u64(p + 72);
    h.inv_perm_bytes = get_u64(p + 80);
    m.header_crc32 = get_u32(p + kM654HeaderCrcOffset);
    m.payload_crc32 = get_u32(p + kM654PayloadCrcOffset);
    m.payload_fnv1a64 = get_u64(p + kM654PayloadFnvOffset);

    if (h.magic != kFormatMagic && h.magic != kFormatMagic854) {
        throw std::runtime_error("M654: bad magic");
    }
    if (h.version != kFormatVersion) {
        throw std::runtime_error("M654: unsupported version " + std::to_string(h.version));
    }
    if (m.header_crc32 != crc32_ieee(p, kM654HeaderCrcOffset)) {
        throw std::runtime_error("M654: header CRC32 mismatch");
    }
    if (!h.is_valid()) throw std::runtime_error("M654: inconsistent geometry");
    return m;
}

// ----------------------------------------------------------------------------
// Host Image: exact contiguous slabs matching LmHeadTiered654Params layout
// ----------------------------------------------------------------------------
struct Tiered654LmHeadHostImage {
    Tiered654Header header;
    std::vector<uint32_t> w6_buf;    // [tier6_rows * rings_per_row * 48]
    std::vector<uint32_t> w5_buf;    // [tier5_rows * rings_per_row * 40]
    std::vector<uint32_t> w4_buf;    // [tier4_rows * rings_per_row * 32]
    std::vector<float> row_sc;       // [vocab_size] sorted-row order
    std::vector<uint32_t> inv_perm;  // [vocab_size] sorted_row -> original_vocab_id

    // Sizes every slab exactly from the (validated) header; zero-initialized.
    static Tiered654LmHeadHostImage allocate(const Tiered654Header& h) {
        if (!h.is_valid()) {
            throw std::invalid_argument("Tiered654LmHeadHostImage::allocate: invalid header");
        }
        Tiered654LmHeadHostImage img;
        img.header = h;
        img.w6_buf.resize(static_cast<size_t>(h.w6_bytes / sizeof(uint32_t)));
        img.w5_buf.resize(static_cast<size_t>(h.w5_bytes / sizeof(uint32_t)));
        img.w4_buf.resize(static_cast<size_t>(h.w4_bytes / sizeof(uint32_t)));
        img.row_sc.resize(static_cast<size_t>(h.row_sc_bytes / sizeof(float)));
        img.inv_perm.resize(static_cast<size_t>(h.inv_perm_bytes / sizeof(uint32_t)));
        return img;
    }

    // Header validity + exact byte-size agreement of all five slabs.
    bool validate_buffers() const noexcept {
        if (!header.is_valid()) return false;
        return w6_buf.size() * sizeof(uint32_t) == header.w6_bytes &&
               w5_buf.size() * sizeof(uint32_t) == header.w5_bytes &&
               w4_buf.size() * sizeof(uint32_t) == header.w4_bytes &&
               row_sc.size() * sizeof(float) == header.row_sc_bytes &&
               inv_perm.size() * sizeof(uint32_t) == header.inv_perm_bytes;
    }

    uint64_t weights_bytes() const noexcept {
        return header.w6_bytes + header.w5_bytes + header.w4_bytes;
    }
    // Everything the runtime uploads: weights + inv_perm + row_sc.
    uint64_t total_vram_bytes() const noexcept {
        return weights_bytes() + header.inv_perm_bytes + header.row_sc_bytes;
    }
    // (uniform 6 bpw weights) - (weights + inv_perm) in MiB: 53.4375 at Core-v6 6/5/4.
    double savings_vs_6bpw_mib() const {
        return compute_footprint(header.vocab_size, header.hidden_dim, header.g6_end_wg,
                                 header.g5_end_wg, header.rows_per_wg, header.tier0_bits())
            .net_savings_vs_6bpw_mib;
    }
    // (uniform 6 bpw weights) - total_vram_bytes() in MiB: 52.875 at Core-v6 6/5/4.
    double savings_vs_6bpw_incl_sc_mib() const {
        return compute_footprint(header.vocab_size, header.hidden_dim, header.g6_end_wg,
                                 header.g5_end_wg, header.rows_per_wg, header.tier0_bits())
            .net_savings_vs_6bpw_incl_sc_mib;
    }
};

// ----------------------------------------------------------------------------
// M654 File Serializer / Deserializer (fail-closed)
// ----------------------------------------------------------------------------
namespace m654_detail {

struct PayloadHasher {
    uint32_t crc = 0xFFFFFFFFu;
    uint64_t fnv = kFnv1a64OffsetBasis;
    void feed(const void* data, size_t bytes) noexcept {
        crc = crc32_append(crc, data, bytes);
        fnv = fnv1a64_append(fnv, data, bytes);
    }
    uint32_t crc32() const noexcept { return ~crc; }
};

inline void write_bytes(std::ofstream& f, const void* data, size_t bytes) {
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!f) throw std::runtime_error("M654: write failed");
}

inline void read_bytes(std::ifstream& f, void* data, size_t bytes) {
    f.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    if (f.gcount() != static_cast<std::streamsize>(bytes)) {
        throw std::runtime_error("M654: truncated file");
    }
}

}  // namespace m654_detail

// Writes header + w6 | w5 | w4 | row_sc | inv_perm. Payload hashes are computed
// streaming straight from the slab storage (no concatenation / staging copy).
inline void save_m654_file(const std::filesystem::path& path,
                           const Tiered654LmHeadHostImage& img) {
    if (!img.validate_buffers()) {
        throw std::invalid_argument("save_m654_file: slab sizes do not match header");
    }
    m654_detail::PayloadHasher hs;
    auto feed = [&hs](const auto& v) {
        hs.feed(v.data(), v.size() * sizeof(typename std::decay_t<decltype(v)>::value_type));
    };
    feed(img.w6_buf);
    feed(img.w5_buf);
    feed(img.w4_buf);
    feed(img.row_sc);
    feed(img.inv_perm);

    const M654HeaderBytes hb = encode_m654_header(img.header, hs.crc32(), hs.fnv);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("M654: cannot open " + path.string() + " for writing");
    m654_detail::write_bytes(f, hb.data(), hb.size());
    m654_detail::write_bytes(f, img.w6_buf.data(), img.header.w6_bytes);
    m654_detail::write_bytes(f, img.w5_buf.data(), img.header.w5_bytes);
    m654_detail::write_bytes(f, img.w4_buf.data(), img.header.w4_bytes);
    m654_detail::write_bytes(f, img.row_sc.data(), img.header.row_sc_bytes);
    m654_detail::write_bytes(f, img.inv_perm.data(), img.header.inv_perm_bytes);
    f.flush();
    if (!f) throw std::runtime_error("M654: write failed");
}

// Loads and fully validates an M654 file. Fails closed (throws
// std::runtime_error) on: unreadable file, truncated header, bad magic,
// unsupported version, header CRC32 mismatch, inconsistent geometry, file size
// != 128 + payload (truncation or trailing data), payload CRC32 / FNV-1a
// mismatch, or a short read. Slabs are allocated once from the validated header
// and read directly into place while being hashed (single pass, zero copies).
inline Tiered654LmHeadHostImage load_m654_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("M654: cannot open " + path.string());
    M654HeaderBytes hb{};
    m654_detail::read_bytes(f, hb.data(), hb.size());
    const M654FileMeta meta = decode_m654_header(hb);

    f.seekg(0, std::ios::end);
    const std::streamoff fsize = f.tellg();
    if (fsize < 0 || static_cast<uint64_t>(fsize) != kM654HeaderSize + meta.payload_bytes()) {
        throw std::runtime_error("M654: file size mismatch (truncated or trailing data)");
    }
    f.seekg(static_cast<std::streamoff>(kM654HeaderSize));
    if (!f) throw std::runtime_error("M654: seek failed");

    Tiered654LmHeadHostImage img = Tiered654LmHeadHostImage::allocate(meta.header);
    m654_detail::PayloadHasher hs;
    auto grab = [&f, &hs](auto& v, uint64_t bytes) {
        m654_detail::read_bytes(f, v.data(), static_cast<size_t>(bytes));
        hs.feed(v.data(), static_cast<size_t>(bytes));
    };
    grab(img.w6_buf, meta.header.w6_bytes);
    grab(img.w5_buf, meta.header.w5_bytes);
    grab(img.w4_buf, meta.header.w4_bytes);
    grab(img.row_sc, meta.header.row_sc_bytes);
    grab(img.inv_perm, meta.header.inv_perm_bytes);

    if (hs.crc32() != meta.payload_crc32) {
        throw std::runtime_error("M654: payload CRC32 mismatch");
    }
    if (hs.fnv != meta.payload_fnv1a64) {
        throw std::runtime_error("M654: payload FNV-1a mismatch");
    }
    return img;
}

// ----------------------------------------------------------------------------
// Native .safetensors Loader (Core v7 512E: lm_head_tiered_654.safetensors)
// ----------------------------------------------------------------------------
// Self-contained strict JSON header parser (zero JsonValue / external deps).
// Accepts exact 5 tensors:
//   - w6_buf   : U32 [tier6_rows, rings_per_row * 48]
//   - w5_buf   : U32 [tier5_rows, rings_per_row * 40]
//   - w4_buf   : U32 [tier4_rows, rings_per_row * 32]
//   - row_sc   : F32 [vocab_size]
//   - inv_perm : U32 [vocab_size]
// Optional __metadata__ keys are cross-checked when present. Validates tensor
// dtypes, shapes, non-overlapping bounds, exact byte sizes, finite row_sc,
// inv_perm bijection on [0, vocab_size), and Tier-6 pinning for special tokens.
namespace m654_detail {

inline constexpr uint64_t kMaxSafetensorsHeaderBytes = 16ULL << 20;

inline void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

inline std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool parse_strict_u64(std::string_view sv, uint64_t& out, bool allow_hex = false) noexcept {
    if (sv.empty()) return false;
    uint64_t base = 10u;
    size_t idx = 0u;
    if (allow_hex && sv.size() > 2u && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) {
        base = 16u;
        idx = 2u;
    }
    uint64_t v = 0u;
    for (; idx < sv.size(); ++idx) {
        const unsigned char c = static_cast<unsigned char>(sv[idx]);
        uint64_t d = 0u;
        if (c >= '0' && c <= '9') {
            d = static_cast<uint64_t>(c - '0');
        } else if (base == 16u && c >= 'a' && c <= 'f') {
            d = 10u + static_cast<uint64_t>(c - 'a');
        } else if (base == 16u && c >= 'A' && c <= 'F') {
            d = 10u + static_cast<uint64_t>(c - 'A');
        } else {
            return false;
        }
        if (v > (std::numeric_limits<uint64_t>::max() - d) / base) {
            return false;
        }
        v = v * base + d;
    }
    out = v;
    return true;
}

struct StTensorInfo {
    const char* name = nullptr;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0u;
    uint64_t end = 0u;
    bool seen = false;
};

struct StHeaderParsed {
    StTensorInfo w6{"w6_buf", {}, {}, 0u, 0u, false};
    StTensorInfo w8{"w8_buf", {}, {}, 0u, 0u, false};
    StTensorInfo w5{"w5_buf", {}, {}, 0u, 0u, false};
    StTensorInfo w4{"w4_buf", {}, {}, 0u, 0u, false};
    StTensorInfo row_sc{"row_sc", {}, {}, 0u, 0u, false};
    StTensorInfo inv_perm{"inv_perm", {}, {}, 0u, 0u, false};

    bool has_meta = false;
    bool has_vocab_size = false;
    uint64_t meta_vocab_size = 0u;
    bool has_hidden_dim = false;
    uint64_t meta_hidden_dim = 0u;
    bool has_rows_per_wg = false;
    uint64_t meta_rows_per_wg = 0u;
    bool has_weights_per_ring = false;
    uint64_t meta_weights_per_ring = 0u;
    bool has_rings_per_row = false;
    uint64_t meta_rings_per_row = 0u;
    bool has_g6_end_wg = false;
    uint64_t meta_g6_end_wg = 0u;
    bool has_g8_end_wg = false;
    uint64_t meta_g8_end_wg = 0u;
    bool has_g5_end_wg = false;
    uint64_t meta_g5_end_wg = 0u;
    bool has_tier0_bits = false;
    uint64_t meta_tier0_bits = 0u;
    bool has_hi_bpw = false;
    uint64_t meta_hi_bpw = 0u;
    bool has_mid_bpw = false;
    uint64_t meta_mid_bpw = 0u;
    bool has_lo_bpw = false;
    uint64_t meta_lo_bpw = 0u;
    bool has_pin_special_count = false;
    uint64_t meta_pin_special_count = 0u;
    bool has_total_slab_bytes = false;
    uint64_t meta_total_slab_bytes = 0u;
    bool has_magic = false;
    uint64_t meta_magic = 0u;
    bool has_engine_compat = false;
    std::string meta_engine_compat;
    bool has_engine_m854_compat = false;
    std::string meta_engine_m854_compat;
    bool has_mean_cone_centered = false;
    std::string meta_mean_cone_centered;
    bool has_format = false;
    std::string meta_format;
    bool has_tier8_encoding = false;
    std::string meta_tier8_encoding;
    bool has_jensen_bias = false;
    std::string meta_jensen_bias;
};

class SafetensorsJsonParser {
public:
    explicit SafetensorsJsonParser(std::string_view src) noexcept : s_(src) {}

    bool parse_root(StHeaderParsed& out, std::string& err) {
        skip_ws();
        if (!consume('{')) {
            err = "M654 safetensors: expected '{' at start of header";
            return false;
        }
        skip_ws();
        if (peek() == '}') {
            consume('}');
            err = "M654 safetensors: empty header object";
            return false;
        }
        for (;;) {
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "M654 safetensors: expected ':' after key '" + key + "'";
                return false;
            }
            skip_ws();
            if (key == "__metadata__") {
                if (out.has_meta) {
                    err = "M654 safetensors: duplicate __metadata__ object";
                    return false;
                }
                out.has_meta = true;
                if (!parse_metadata(out, err)) return false;
            } else {
                StTensorInfo* target = find_tensor_slot(out, key);
                if (target == nullptr) {
                    err = "M654 safetensors: unexpected tensor '" + key + "'";
                    return false;
                }
                if (target->seen) {
                    err = "M654 safetensors: duplicate tensor '" + key + "'";
                    return false;
                }
                if (!parse_tensor(*target, err)) return false;
                target->seen = true;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) break;
            err = "M654 safetensors: expected ',' or '}' in root object";
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = "M654 safetensors: trailing bytes in JSON header";
            return false;
        }
        return true;
    }

private:
    static StTensorInfo* find_tensor_slot(StHeaderParsed& out, std::string_view key) noexcept {
        if (key == "w6_buf") return &out.w6;
        if (key == "w8_buf") return &out.w8;
        if (key == "w5_buf") return &out.w5;
        if (key == "w4_buf") return &out.w4;
        if (key == "row_sc") return &out.row_sc;
        if (key == "inv_perm") return &out.inv_perm;
        return nullptr;
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const noexcept {
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    bool consume(char expected) noexcept {
        if (pos_ < s_.size() && s_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4u > s_.size()) return false;
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const char c = s_[pos_ + i];
            uint32_t d = 0u;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = 10u + static_cast<uint32_t>(c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10u + static_cast<uint32_t>(c - 'A');
            else return false;
            v = (v << 4) | d;
        }
        pos_ += 4u;
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        out.clear();
        if (!consume('"')) {
            err = "M654 safetensors: expected '\"' for JSON string";
            return false;
        }
        while (pos_ < s_.size()) {
            const unsigned char ch = static_cast<unsigned char>(s_[pos_++]);
            if (ch == '"') return true;
            if (ch < 0x20u) {
                err = "M654 safetensors: unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                out.push_back(static_cast<char>(ch));
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "M654 safetensors: truncated escape in JSON string";
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(cp)) {
                        err = "M654 safetensors: invalid \\u escape in JSON string";
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2u > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1u] != 'u') {
                            err = "M654 safetensors: missing low surrogate in JSON string";
                            return false;
                        }
                        pos_ += 2u;
                        uint32_t lo = 0u;
                        if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                            err = "M654 safetensors: invalid low surrogate in JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "M654 safetensors: unexpected low surrogate in JSON string";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = "M654 safetensors: invalid escape sequence in JSON string";
                    return false;
            }
        }
        err = "M654 safetensors: unterminated JSON string";
        return false;
    }

    bool parse_u64(uint64_t& out, std::string& err) {
        skip_ws();
        const size_t start = pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            err = "M654 safetensors: expected unsigned integer";
            return false;
        }
        if (s_[pos_] == '0' && pos_ + 1u < s_.size() && s_[pos_ + 1u] >= '0' && s_[pos_ + 1u] <= '9') {
            err = "M654 safetensors: leading zeros are invalid in JSON integer";
            return false;
        }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            err = "M654 safetensors: expected integer, got floating-point number";
            return false;
        }
        if (!parse_strict_u64(s_.substr(start, pos_ - start), out, false)) {
            err = "M654 safetensors: unsigned integer overflow";
            return false;
        }
        return true;
    }

    bool parse_u64_array(std::vector<uint64_t>& out, std::string& err) {
        out.clear();
        if (!consume('[')) {
            err = "M654 safetensors: expected '[' for integer array";
            return false;
        }
        skip_ws();
        if (consume(']')) return true;
        for (;;) {
            uint64_t v = 0u;
            if (!parse_u64(v, err)) return false;
            out.push_back(v);
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume(']')) return true;
            err = "M654 safetensors: expected ',' or ']' in integer array";
            return false;
        }
    }

    bool parse_metadata(StHeaderParsed& out, std::string& err) {
        if (!consume('{')) {
            err = "M654 safetensors: expected '{' for __metadata__";
            return false;
        }
        skip_ws();
        if (consume('}')) return true;
        auto parse_meta_u64 = [&](const std::string& k, const std::string& val,
                                  bool& seen, uint64_t& dst, bool allow_hex = false) -> bool {
            if (seen) {
                err = "M654 safetensors: duplicate __metadata__ key '" + k + "'";
                return false;
            }
            if (!parse_strict_u64(val, dst, allow_hex)) {
                err = "M654 safetensors: invalid numeric __metadata__['" + k + "'] = '" + val + "'";
                return false;
            }
            seen = true;
            return true;
        };
        for (;;) {
            std::string k, v;
            if (!parse_string(k, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "M654 safetensors: expected ':' in __metadata__";
                return false;
            }
            skip_ws();
            if (!parse_string(v, err)) return false;
            if (k == "vocab_size") {
                if (!parse_meta_u64(k, v, out.has_vocab_size, out.meta_vocab_size)) return false;
            } else if (k == "hidden_dim") {
                if (!parse_meta_u64(k, v, out.has_hidden_dim, out.meta_hidden_dim)) return false;
            } else if (k == "rows_per_wg") {
                if (!parse_meta_u64(k, v, out.has_rows_per_wg, out.meta_rows_per_wg)) return false;
            } else if (k == "weights_per_ring") {
                if (!parse_meta_u64(k, v, out.has_weights_per_ring, out.meta_weights_per_ring)) return false;
            } else if (k == "rings_per_row") {
                if (!parse_meta_u64(k, v, out.has_rings_per_row, out.meta_rings_per_row)) return false;
            } else if (k == "g6_end_wg") {
                if (!parse_meta_u64(k, v, out.has_g6_end_wg, out.meta_g6_end_wg)) return false;
            } else if (k == "g8_end_wg") {
                if (!parse_meta_u64(k, v, out.has_g8_end_wg, out.meta_g8_end_wg)) return false;
            } else if (k == "g5_end_wg") {
                if (!parse_meta_u64(k, v, out.has_g5_end_wg, out.meta_g5_end_wg)) return false;
            } else if (k == "tier0_bits") {
                if (!parse_meta_u64(k, v, out.has_tier0_bits, out.meta_tier0_bits)) return false;
            } else if (k == "hi_bpw") {
                if (!parse_meta_u64(k, v, out.has_hi_bpw, out.meta_hi_bpw)) return false;
            } else if (k == "mid_bpw") {
                if (!parse_meta_u64(k, v, out.has_mid_bpw, out.meta_mid_bpw)) return false;
            } else if (k == "lo_bpw") {
                if (!parse_meta_u64(k, v, out.has_lo_bpw, out.meta_lo_bpw)) return false;
            } else if (k == "pin_special_count") {
                if (!parse_meta_u64(k, v, out.has_pin_special_count, out.meta_pin_special_count)) return false;
            } else if (k == "total_slab_bytes") {
                if (!parse_meta_u64(k, v, out.has_total_slab_bytes, out.meta_total_slab_bytes)) return false;
            } else if (k == "magic") {
                if (!parse_meta_u64(k, v, out.has_magic, out.meta_magic, /*allow_hex=*/true)) return false;
            } else if (k == "engine_m654_compatible") {
                out.has_engine_compat = true;
                out.meta_engine_compat = v;
            } else if (k == "engine_m854_compatible") {
                out.has_engine_m854_compat = true;
                out.meta_engine_m854_compat = v;
            } else if (k == "mean_cone_centered") {
                out.has_mean_cone_centered = true;
                out.meta_mean_cone_centered = v;
            } else if (k == "format") {
                out.has_format = true;
                out.meta_format = v;
            } else if (k == "tier8_encoding") {
                out.has_tier8_encoding = true;
                out.meta_tier8_encoding = v;
            } else if (k == "jensen_bias_applied") {
                out.has_jensen_bias = true;
                out.meta_jensen_bias = v;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) return true;
            err = "M654 safetensors: expected ',' or '}' in __metadata__";
            return false;
        }
    }

    bool parse_tensor(StTensorInfo& info, std::string& err) {
        if (!consume('{')) {
            err = "M654 safetensors: expected '{' for tensor '" + std::string(info.name) + "'";
            return false;
        }
        bool got_dtype = false;
        bool got_shape = false;
        bool got_offsets = false;
        skip_ws();
        if (peek() == '}') {
            err = "M654 safetensors: empty tensor descriptor for '" + std::string(info.name) + "'";
            return false;
        }
        for (;;) {
            std::string k;
            if (!parse_string(k, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "M654 safetensors: expected ':' in tensor descriptor '" + std::string(info.name) + "'";
                return false;
            }
            skip_ws();
            if (k == "dtype") {
                if (got_dtype) {
                    err = "M654 safetensors: duplicate dtype for '" + std::string(info.name) + "'";
                    return false;
                }
                if (!parse_string(info.dtype, err)) return false;
                got_dtype = true;
            } else if (k == "shape") {
                if (got_shape) {
                    err = "M654 safetensors: duplicate shape for '" + std::string(info.name) + "'";
                    return false;
                }
                if (!parse_u64_array(info.shape, err)) return false;
                got_shape = true;
            } else if (k == "data_offsets") {
                if (got_offsets) {
                    err = "M654 safetensors: duplicate data_offsets for '" + std::string(info.name) + "'";
                    return false;
                }
                std::vector<uint64_t> offs;
                if (!parse_u64_array(offs, err)) return false;
                if (offs.size() != 2u) {
                    err = "M654 safetensors: data_offsets must have length 2 for '" + std::string(info.name) + "'";
                    return false;
                }
                info.begin = offs[0];
                info.end = offs[1];
                got_offsets = true;
            } else {
                err = "M654 safetensors: unexpected field '" + k + "' in tensor '" + std::string(info.name) + "'";
                return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) break;
            err = "M654 safetensors: expected ',' or '}' in tensor '" + std::string(info.name) + "'";
            return false;
        }
        if (!got_dtype || !got_shape || !got_offsets) {
            err = "M654 safetensors: missing required field(s) in tensor '" + std::string(info.name) + "'";
            return false;
        }
        return true;
    }

    std::string_view s_;
    size_t pos_ = 0u;
};

inline bool validate_st_tensor(const StTensorInfo& t,
                               const char* expected_dtype,
                               size_t expected_rank,
                               uint64_t data_size,
                               uint64_t& byte_size_out,
                               std::string& err) {
    if (!t.seen) {
        err = "M654 safetensors: missing required tensor '" + std::string(t.name) + "'";
        return false;
    }
    if (t.dtype != expected_dtype) {
        err = "M654 safetensors: tensor '" + std::string(t.name) + "' has dtype '" + t.dtype +
              "', expected '" + expected_dtype + "'";
        return false;
    }
    if (t.shape.size() != expected_rank) {
        err = "M654 safetensors: tensor '" + std::string(t.name) + "' has unexpected rank " +
              std::to_string(t.shape.size());
        return false;
    }
    if (t.begin > t.end || t.end > data_size) {
        err = "M654 safetensors: tensor '" + std::string(t.name) + "' data_offsets out of bounds";
        return false;
    }
    uint64_t elems = 1u;
    for (uint64_t d : t.shape) {
        if (!checked_mul_u64(elems, d, elems)) {
            err = "M654 safetensors: tensor '" + std::string(t.name) + "' element count overflow";
            return false;
        }
    }
    uint64_t byte_size = 0u;
    if (!checked_mul_u64(elems, 4u, byte_size)) {  // Both U32 and F32 are 4 bytes
        err = "M654 safetensors: tensor '" + std::string(t.name) + "' byte size overflow";
        return false;
    }
    if ((t.end - t.begin) != byte_size) {
        err = "M654 safetensors: tensor '" + std::string(t.name) + "' byte size mismatch";
        return false;
    }
    byte_size_out = byte_size;
    return true;
}

}  // namespace m654_detail

// Loads and validates a native lm_head_tiered_654.safetensors file directly into
// Tiered654LmHeadHostImage (reads each slab straight into place in offset order).
// Returns false and populates *err (if non-null) without modifying `out` on error.
inline bool load_m654_safetensors_file(const std::string& path,
                                       Tiered654LmHeadHostImage& out,
                                       std::string* err = nullptr) {
    if (err != nullptr) err->clear();
    if (path.empty()) {
        m654_detail::set_err(err, "M654 safetensors: empty path");
        return false;
    }
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        if (!f) {
            m654_detail::set_err(err, "M654 safetensors: cannot open " + path);
            return false;
        }
        f.seekg(0, std::ios::end);
        const std::streamoff fsize_off = f.tellg();
        if (fsize_off < 8) {
            m654_detail::set_err(err, "M654 safetensors: file too small (< 8 bytes): " + path);
            return false;
        }
        const uint64_t fsize = static_cast<uint64_t>(fsize_off);
        f.seekg(0, std::ios::beg);
        if (!f) {
            m654_detail::set_err(err, "M654 safetensors: seek failed");
            return false;
        }
        uint8_t hdr_len_bytes[8]{};
        m654_detail::read_bytes(f, hdr_len_bytes, sizeof(hdr_len_bytes));
        const uint64_t hdr_len = m654_detail::get_u64(hdr_len_bytes);
        if (hdr_len == 0u || hdr_len > m654_detail::kMaxSafetensorsHeaderBytes || hdr_len > fsize - 8u) {
            m654_detail::set_err(err, "M654 safetensors: invalid header length " + std::to_string(hdr_len));
            return false;
        }
        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        m654_detail::read_bytes(f, hdr_json.data(), static_cast<size_t>(hdr_len));

        const uint64_t data_base = 8u + hdr_len;
        const uint64_t data_size = fsize - data_base;

        m654_detail::StHeaderParsed parsed{};
        std::string perr;
        m654_detail::SafetensorsJsonParser parser(hdr_json);
        if (!parser.parse_root(parsed, perr)) {
            m654_detail::set_err(err, perr);
            return false;
        }

        if (parsed.w6.seen && parsed.w8.seen) {
            m654_detail::set_err(err, "M654 safetensors: cannot contain both 'w6_buf' and 'w8_buf'");
            return false;
        }
        if (!parsed.w6.seen && !parsed.w8.seen) {
            m654_detail::set_err(err, "M654 safetensors: missing required tier-0 tensor ('w6_buf' or 'w8_buf')");
            return false;
        }
        const bool is_854 = parsed.w8.seen;
        const uint32_t tier0_bpw = is_854 ? kTier8Bpw : kTier6Bpw;
        const uint32_t tier0_wpr = words_per_ring(tier0_bpw);
        const m654_detail::StTensorInfo& t0 = is_854 ? parsed.w8 : parsed.w6;

        if (parsed.has_tier0_bits && parsed.meta_tier0_bits != static_cast<uint64_t>(tier0_bpw)) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.tier0_bits mismatch vs tier-0 tensor");
            return false;
        }
        if (parsed.has_g6_end_wg && parsed.has_g8_end_wg && parsed.meta_g6_end_wg != parsed.meta_g8_end_wg) {
            m654_detail::set_err(err, "M654 safetensors: conflicting g6_end_wg and g8_end_wg metadata");
            return false;
        }

        uint64_t w6_sz = 0u, w5_sz = 0u, w4_sz = 0u, rs_sz = 0u, ip_sz = 0u;
        if (!m654_detail::validate_st_tensor(t0, "U32", 2u, data_size, w6_sz, perr) ||
            !m654_detail::validate_st_tensor(parsed.w5, "U32", 2u, data_size, w5_sz, perr) ||
            !m654_detail::validate_st_tensor(parsed.w4, "U32", 2u, data_size, w4_sz, perr) ||
            !m654_detail::validate_st_tensor(parsed.row_sc, "F32", 1u, data_size, rs_sz, perr) ||
            !m654_detail::validate_st_tensor(parsed.inv_perm, "U32", 1u, data_size, ip_sz, perr)) {
            m654_detail::set_err(err, perr);
            return false;
        }

        // Verify all 5 tensor ranges are pairwise non-overlapping.
        struct ReadPlan {
            const m654_detail::StTensorInfo* info;
            void* dst;
            uint64_t bytes;
        };
        std::array<ReadPlan, 5> plan{{
            {&t0, nullptr, w6_sz},
            {&parsed.w5, nullptr, w5_sz},
            {&parsed.w4, nullptr, w4_sz},
            {&parsed.row_sc, nullptr, rs_sz},
            {&parsed.inv_perm, nullptr, ip_sz},
        }};
        std::sort(plan.begin(), plan.end(), [](const ReadPlan& a, const ReadPlan& b) noexcept {
            return a.info->begin < b.info->begin;
        });
        uint64_t total_tensor_bytes = 0u;
        for (size_t i = 0u; i < plan.size(); ++i) {
            if (i > 0u && plan[i].info->begin < plan[i - 1u].info->end) {
                m654_detail::set_err(err, "M654 safetensors: overlapping tensor data_offsets");
                return false;
            }
            if (plan[i].bytes > std::numeric_limits<uint64_t>::max() - total_tensor_bytes) {
                m654_detail::set_err(err, "M654 safetensors: total slab byte overflow");
                return false;
            }
            total_tensor_bytes += plan[i].bytes;
        }

        // Enforce Theorem T12: standalone Jensen row-bias must never be applied.
        if (parsed.has_jensen_bias) {
            const std::string jb = m654_detail::ascii_lower(parsed.meta_jensen_bias);
            if (jb != "false" && jb != "0" && jb != "no" && jb != "none") {
                m654_detail::set_err(err, "M654/M854 safetensors: REFUSED jensen_bias_applied='" +
                                              parsed.meta_jensen_bias + "' (Theorem T12)");
                return false;
            }
        }

        // Validate optional metadata flags and disambiguate M654 vs M854 (W88 mul1 vs W89 int8_sym).
        bool is_tier8_int8_sym = false;
        const uint32_t expected_magic = is_854 ? kFormatMagic854 : kFormatMagic;
        if (parsed.has_magic && parsed.meta_magic != expected_magic) {
            m654_detail::set_err(err, "M654/M854 safetensors: __metadata__.magic mismatch");
            return false;
        }
        if (parsed.has_format && !parsed.meta_format.empty()) {
            const bool fmt_ok = is_854
                ? (parsed.meta_format == "nemochonk_lm_head_tiered_854_v1")
                : (parsed.meta_format == "nemochonk_lm_head_tiered_654_v1");
            if (!fmt_ok) {
                m654_detail::set_err(err, "M654/M854 safetensors: unsupported __metadata__.format '" +
                                              parsed.meta_format + "'");
                return false;
            }
        }
        if (is_854) {
            if (parsed.has_g6_end_wg) {
                m654_detail::set_err(err, "M854 safetensors: unexpected __metadata__.g6_end_wg with w8_buf");
                return false;
            }
            if (parsed.has_hi_bpw && parsed.meta_hi_bpw != kTier8Bpw) {
                m654_detail::set_err(err, "M854 safetensors: __metadata__.hi_bpw must be 8");
                return false;
            }
            if (parsed.has_engine_m854_compat) {
                const std::string lc = m654_detail::ascii_lower(parsed.meta_engine_m854_compat);
                if (lc != "true" && lc != "1") {
                    m654_detail::set_err(err, "M854 safetensors: __metadata__.engine_m854_compatible is not true");
                    return false;
                }
            }
            if (parsed.has_tier8_encoding) {
                const std::string enc = m654_detail::ascii_lower(parsed.meta_tier8_encoding);
                if (enc == "int8_sym") {
                    is_tier8_int8_sym = true;
                } else if (enc == "mul1" || enc == "exl3_mul1") {
                    is_tier8_int8_sym = false;
                } else {
                    m654_detail::set_err(
                        err, "M854 safetensors: unsupported __metadata__.tier8_encoding '" +
                                 parsed.meta_tier8_encoding + "'");
                    return false;
                }
            } else if (parsed.has_tier0_bits && parsed.meta_tier0_bits == kTier8Bpw &&
                       !parsed.has_engine_m854_compat) {
                // Wave-88 T1 EXL3 mul1 M854 safetensors (tagged with tier0_bits=8, no tier8_encoding).
                is_tier8_int8_sym = false;
            } else {
                m654_detail::set_err(
                    err, "M854 safetensors: w8_buf requires __metadata__.tier8_encoding ('int8_sym' or 'exl3_mul1') or tier0_bits='8'");
                return false;
            }
        } else {
            if (parsed.has_engine_compat) {
                const std::string lc = m654_detail::ascii_lower(parsed.meta_engine_compat);
                if (lc != "true" && lc != "1") {
                    m654_detail::set_err(err, "M654 safetensors: __metadata__.engine_m654_compatible is not true");
                    return false;
                }
            }
            if (parsed.has_g8_end_wg) {
                m654_detail::set_err(err, "M654 safetensors: unexpected __metadata__.g8_end_wg with w6_buf");
                return false;
            }
            if (parsed.has_hi_bpw && parsed.meta_hi_bpw != kTier6Bpw) {
                m654_detail::set_err(err, "M654 safetensors: __metadata__.hi_bpw must be 6");
                return false;
            }
            if (parsed.has_tier8_encoding) {
                const std::string t8 = m654_detail::ascii_lower(parsed.meta_tier8_encoding);
                if (!t8.empty() && t8 != "none") {
                    m654_detail::set_err(err, "M654 safetensors: unexpected tier8_encoding='" +
                                                  parsed.meta_tier8_encoding + "' with w6_buf");
                    return false;
                }
            }
        }
        if (parsed.has_mid_bpw && parsed.meta_mid_bpw != kTier5Bpw) {
            m654_detail::set_err(err, "M654/M854 safetensors: __metadata__.mid_bpw must be 5");
            return false;
        }
        if (parsed.has_lo_bpw && parsed.meta_lo_bpw != kTier4Bpw) {
            m654_detail::set_err(err, "M654/M854 safetensors: __metadata__.lo_bpw must be 4");
            return false;
        }
        if (parsed.has_weights_per_ring && parsed.meta_weights_per_ring != kWeightsPerRing) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.weights_per_ring mismatch");
            return false;
        }
        if (parsed.has_total_slab_bytes && parsed.meta_total_slab_bytes != total_tensor_bytes) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.total_slab_bytes mismatch");
            return false;
        }

        // Derive and validate geometry from tensor shapes.
        const uint64_t t6_rows = t0.shape[0];
        const uint64_t t6_cols = t0.shape[1];
        const uint64_t t5_rows = parsed.w5.shape[0];
        const uint64_t t5_cols = parsed.w5.shape[1];
        const uint64_t t4_rows = parsed.w4.shape[0];
        const uint64_t t4_cols = parsed.w4.shape[1];
        const uint64_t vocab_rs = parsed.row_sc.shape[0];
        const uint64_t vocab_ip = parsed.inv_perm.shape[0];

        if (vocab_rs == 0u || vocab_rs != vocab_ip || vocab_rs > std::numeric_limits<uint32_t>::max()) {
            m654_detail::set_err(err, "M654 safetensors: row_sc / inv_perm vocab_size mismatch");
            return false;
        }
        const uint64_t vocab_size = vocab_rs;
        if (t6_rows > vocab_size || t5_rows > vocab_size - t6_rows ||
            t4_rows != vocab_size - t6_rows - t5_rows) {
            m654_detail::set_err(err, "M654 safetensors: tier rows do not sum to vocab_size");
            return false;
        }
        if (t6_cols == 0u || (t6_cols % tier0_wpr) != 0u ||
            t5_cols == 0u || (t5_cols % kTier5WordsPerRing) != 0u ||
            t4_cols == 0u || (t4_cols % kTier4WordsPerRing) != 0u) {
            m654_detail::set_err(err, "M654 safetensors: weight row width not divisible by ring words");
            return false;
        }
        const uint64_t rings_per_row = t6_cols / tier0_wpr;
        if (rings_per_row != (t5_cols / kTier5WordsPerRing) ||
            rings_per_row != (t4_cols / kTier4WordsPerRing)) {
            m654_detail::set_err(err, "M654 safetensors: inconsistent rings_per_row across tier0/w5/w4");
            return false;
        }
        uint64_t hidden_dim = 0u;
        if (!m654_detail::checked_mul_u64(rings_per_row, kWeightsPerRing, hidden_dim) ||
            hidden_dim == 0u || hidden_dim > std::numeric_limits<uint32_t>::max()) {
            m654_detail::set_err(err, "M654 safetensors: invalid hidden_dim");
            return false;
        }
        const uint64_t rows_per_wg = parsed.has_rows_per_wg ? parsed.meta_rows_per_wg : kRowsPerWg;
        if (rows_per_wg == 0u || rows_per_wg > std::numeric_limits<uint32_t>::max()) {
            m654_detail::set_err(err, "M654 safetensors: invalid rows_per_wg");
            return false;
        }
        if ((t6_rows % rows_per_wg) != 0u || (t5_rows % rows_per_wg) != 0u ||
            (t4_rows % rows_per_wg) != 0u) {
            m654_detail::set_err(err, "M654 safetensors: tier row counts must be divisible by rows_per_wg");
            return false;
        }
        const uint64_t g6_end_wg = t6_rows / rows_per_wg;
        const uint64_t g5_end_wg = (t6_rows + t5_rows) / rows_per_wg;
        const uint64_t pin_special_count = parsed.has_pin_special_count ? parsed.meta_pin_special_count : 0u;
        if (pin_special_count > t6_rows || pin_special_count > std::numeric_limits<uint32_t>::max()) {
            m654_detail::set_err(err, "M654 safetensors: pin_special_count exceeds Tier-0 rows");
            return false;
        }

        if (parsed.has_vocab_size && parsed.meta_vocab_size != vocab_size) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.vocab_size mismatch");
            return false;
        }
        if (parsed.has_hidden_dim && parsed.meta_hidden_dim != hidden_dim) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.hidden_dim mismatch");
            return false;
        }
        if (parsed.has_rings_per_row && parsed.meta_rings_per_row != rings_per_row) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.rings_per_row mismatch");
            return false;
        }
        if (parsed.has_g6_end_wg && parsed.meta_g6_end_wg != g6_end_wg) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.g6_end_wg mismatch");
            return false;
        }
        if (parsed.has_g8_end_wg && parsed.meta_g8_end_wg != g6_end_wg) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.g8_end_wg mismatch");
            return false;
        }
        if (parsed.has_g5_end_wg && parsed.meta_g5_end_wg != g5_end_wg) {
            m654_detail::set_err(err, "M654 safetensors: __metadata__.g5_end_wg mismatch");
            return false;
        }

        const Tiered654Header header = Tiered654Header::from_geometry(
            static_cast<uint32_t>(vocab_size),
            static_cast<uint32_t>(hidden_dim),
            static_cast<uint32_t>(g6_end_wg),
            static_cast<uint32_t>(g5_end_wg),
            static_cast<uint32_t>(pin_special_count),
            static_cast<uint32_t>(rows_per_wg),
            tier0_bpw,
            is_tier8_int8_sym);
        if (!header.is_valid() ||
            header.w6_bytes != w6_sz ||
            header.w5_bytes != w5_sz ||
            header.w4_bytes != w4_sz ||
            header.row_sc_bytes != rs_sz ||
            header.inv_perm_bytes != ip_sz) {
            m654_detail::set_err(err, "M654 safetensors: derived header does not match tensor byte sizes");
            return false;
        }

        Tiered654LmHeadHostImage tmp = Tiered654LmHeadHostImage::allocate(header);
        for (auto& rp : plan) {
            if (rp.info == &t0) rp.dst = tmp.w6_buf.data();
            else if (rp.info == &parsed.w5) rp.dst = tmp.w5_buf.data();
            else if (rp.info == &parsed.w4) rp.dst = tmp.w4_buf.data();
            else if (rp.info == &parsed.row_sc) rp.dst = tmp.row_sc.data();
            else if (rp.info == &parsed.inv_perm) rp.dst = tmp.inv_perm.data();
        }

        uint64_t cur_off = 0u;
        for (const auto& rp : plan) {
            if (rp.bytes == 0u) continue;
            if (rp.info->begin != cur_off) {
                f.seekg(static_cast<std::streamoff>(data_base + rp.info->begin), std::ios::beg);
                if (!f) {
                    m654_detail::set_err(err, "M654 safetensors: seek failed for '" + std::string(rp.info->name) + "'");
                    return false;
                }
            }
            m654_detail::read_bytes(f, rp.dst, static_cast<size_t>(rp.bytes));
            cur_off = rp.info->end;
        }

        // Validate finite row_sc and exact bijection (+ Tier-6 special pinning) on inv_perm.
        for (size_t i = 0u; i < tmp.row_sc.size(); ++i) {
            if (!std::isfinite(tmp.row_sc[i])) {
                m654_detail::set_err(err, "M654 safetensors: non-finite row_sc at index " + std::to_string(i));
                return false;
            }
        }
        std::vector<uint8_t> seen(static_cast<size_t>(vocab_size), 0u);
        for (uint32_t srow = 0u; srow < header.vocab_size; ++srow) {
            const uint32_t tok = tmp.inv_perm[srow];
            if (tok >= header.vocab_size) {
                m654_detail::set_err(err, "M654 safetensors: inv_perm token out of range at row " + std::to_string(srow));
                return false;
            }
            if (seen[tok] != 0u) {
                m654_detail::set_err(err, "M654 safetensors: inv_perm is not a bijection (duplicate token " + std::to_string(tok) + ")");
                return false;
            }
            seen[tok] = 1u;
            if (pin_special_count > 0u && tok < pin_special_count && srow >= t6_rows) {
                m654_detail::set_err(err, "M654 safetensors: special token " + std::to_string(tok) + " not pinned in Tier-6");
                return false;
            }
        }

        if (!tmp.validate_buffers()) {
            m654_detail::set_err(err, "M654 safetensors: internal buffer validation failed");
            return false;
        }
        out = std::move(tmp);
        return true;
    } catch (const std::exception& ex) {
        m654_detail::set_err(err, ex.what());
        return false;
    }
}

// Unified loader auto-detecting .m654 (magic "M654") vs .safetensors.
inline bool load_m654_auto(const std::string& path,
                           Tiered654LmHeadHostImage& out,
                           std::string* err = nullptr) {
    if (err != nullptr) err->clear();
    if (path.empty()) {
        m654_detail::set_err(err, "M654: empty path");
        return false;
    }
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        if (!f) {
            m654_detail::set_err(err, "M654: cannot open " + path);
            return false;
        }
        f.seekg(0, std::ios::end);
        const std::streamoff fsize_off = f.tellg();
        if (fsize_off < 4) {
            m654_detail::set_err(err, "M654: file too small: " + path);
            return false;
        }
        const uint64_t fsize = static_cast<uint64_t>(fsize_off);
        f.seekg(0, std::ios::beg);
        uint8_t prefix[9]{};
        const size_t nread = static_cast<size_t>(std::min<uint64_t>(fsize, sizeof(prefix)));
        m654_detail::read_bytes(f, prefix, nread);
        f.close();

        const uint32_t magic = m654_detail::get_u32(prefix);
        if (magic == kFormatMagic || magic == kFormatMagic854) {
            out = load_m654_file(std::filesystem::path(path));
            return true;
        }
        const std::string ext = m654_detail::ascii_lower(std::filesystem::path(path).extension().string());
        if (ext == ".safetensors") {
            return load_m654_safetensors_file(path, out, err);
        }
        if (ext == ".m654" || ext == ".m854") {
            out = load_m654_file(std::filesystem::path(path));
            return true;
        }
        if (nread >= 9u) {
            const uint64_t hdr_len = m654_detail::get_u64(prefix);
            if (hdr_len > 0u && hdr_len <= m654_detail::kMaxSafetensorsHeaderBytes &&
                hdr_len <= fsize - 8u && prefix[8] == '{') {
                return load_m654_safetensors_file(path, out, err);
            }
        }
        m654_detail::set_err(err, "M654: unrecognized container format (expected .m654 or .safetensors): " + path);
        return false;
    } catch (const std::exception& ex) {
        m654_detail::set_err(err, ex.what());
        return false;
    }
}

// ----------------------------------------------------------------------------
// Bit-Exact CPU Reference of lm_head_tiered_654_1dispatch_kernel
// ----------------------------------------------------------------------------
// For each sorted row srow: wg = srow / rows_per_wg selects the tier slab,
// lrow = srow - tier_base rows indexes it, dequant_dot_row reproduces the
// per-lane fma chain + Wave32 butterfly + row_sc multiply, and the result is
// scattered to logits[inv_perm[srow]] exactly like the kernel's lane-0 store.
inline bool eval_logits_cpu(const Tiered654LmHeadHostImage& img,
                            const uint16_t* h_in_f16,  // host [hidden_dim] FP16 bits
                            float* logits_out) noexcept {  // host [vocab_size]
    const Tiered654Header& h = img.header;
    if (!h_in_f16 || !logits_out || !img.validate_buffers()) return false;
    const uint32_t rpw = h.rows_per_wg;
    const uint32_t rings = h.rings_per_row;
    const uint32_t tier6_rows = h.g6_end_wg * rpw;
    const uint32_t tier5_rows = (h.g5_end_wg - h.g6_end_wg) * rpw;
    const uint32_t tier0_bpw = h.tier0_bits();
    const bool is_i8_sym = h.is_tier8_int8_sym();
    for (uint32_t srow = 0u; srow < h.vocab_size; ++srow) {
        const uint32_t wg = srow / rpw;
        const Tier tier = tier_for_wg(wg, h.g6_end_wg, h.g5_end_wg, tier0_bpw);
        const uint32_t wpr = words_per_ring(tier);
        if (tier == Tier::Tier8 && is_i8_sym) {
            const uint32_t* row = img.w6_buf.data() + static_cast<size_t>(srow) * rings * wpr;
            logits_out[img.inv_perm[srow]] =
                dequant_dot_row_int8_sym(row, img.row_sc[srow], h_in_f16, rings);
            continue;
        }
        uint32_t lrow = 0u;
        const uint32_t* slab = nullptr;
        if (tier == Tier::Tier8 || tier == Tier::Tier6) {
            lrow = srow;
            slab = img.w6_buf.data();
        } else if (tier == Tier::Tier5) {
            lrow = srow - tier6_rows;
            slab = img.w5_buf.data();
        } else {
            lrow = srow - tier6_rows - tier5_rows;
            slab = img.w4_buf.data();
        }
        const uint32_t* row = slab + static_cast<size_t>(lrow) * rings * wpr;
        logits_out[img.inv_perm[srow]] =
            dequant_dot_row(row, img.row_sc[srow], h_in_f16, tier, rings);
    }
    return true;
}

// Direct FP32-hidden-state CPU evaluator for M854 int8_sym (matches Python
// build_lm_head_tiered_854_centered.py dequantize_band_rows_int8_sym @ h_f32).
inline bool eval_logits_int8_sym_f32_cpu(const Tiered654LmHeadHostImage& img,
                                         const float* h_in_f32,
                                         float* logits_out) noexcept {
    const Tiered654Header& h = img.header;
    if (!h_in_f32 || !logits_out || !img.validate_buffers() || !h.is_tier8_int8_sym()) {
        return false;
    }
    const uint32_t rpw = h.rows_per_wg;
    const uint32_t rings = h.rings_per_row;
    const uint32_t tier0_rows = h.g6_end_wg * rpw;
    const uint32_t tier5_rows = (h.g5_end_wg - h.g6_end_wg) * rpw;
    std::vector<uint16_t> h_f16;
    for (uint32_t srow = 0u; srow < h.vocab_size; ++srow) {
        const uint32_t wg = srow / rpw;
        const Tier tier = tier_for_wg(wg, h.g6_end_wg, h.g5_end_wg, true);
        if (tier == Tier::Tier8) {
            const uint32_t* row =
                img.w6_buf.data() + static_cast<size_t>(srow) * rings * kTier8WordsPerRing;
            logits_out[img.inv_perm[srow]] =
                dequant_dot_row_int8_sym_f32(row, img.row_sc[srow], h_in_f32, h.hidden_dim);
        } else {
            if (h_f16.empty()) {
                h_f16.resize(h.hidden_dim);
                for (uint32_t i = 0u; i < h.hidden_dim; ++i) {
                    h_f16[i] = f32_to_f16_bits(h_in_f32[i]);
                }
            }
            const uint32_t wpr = words_per_ring(tier);
            const uint32_t lrow = (tier == Tier::Tier5)
                                      ? (srow - tier0_rows)
                                      : (srow - tier0_rows - tier5_rows);
            const uint32_t* slab = (tier == Tier::Tier5) ? img.w5_buf.data() : img.w4_buf.data();
            const uint32_t* row = slab + static_cast<size_t>(lrow) * rings * wpr;
            logits_out[img.inv_perm[srow]] =
                dequant_dot_row(row, img.row_sc[srow], h_f16.data(), tier, rings);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Move-only Device Runtime (hipMalloc / hipMemcpy / hipFree + 1-dispatch launch)
// ----------------------------------------------------------------------------
class Tiered654LmHeadRuntime {
public:
    Tiered654LmHeadRuntime() noexcept = default;
    ~Tiered654LmHeadRuntime() { release(); }

    Tiered654LmHeadRuntime(Tiered654LmHeadRuntime&& o) noexcept { take(o); }
    Tiered654LmHeadRuntime& operator=(Tiered654LmHeadRuntime&& o) noexcept {
        if (this != &o) {
            release();
            take(o);
        }
        return *this;
    }
    Tiered654LmHeadRuntime(const Tiered654LmHeadRuntime&) = delete;
    Tiered654LmHeadRuntime& operator=(const Tiered654LmHeadRuntime&) = delete;

    // Uploads the five slabs and allocates the [V] logits + [D] hidden device
    // buffers. All-or-nothing: any failure frees every partial allocation.
    // Returns false (allocating nothing) on CPU-only builds or when the header
    // is not the kernel's fixed Core-v6 geometry (V=147,456, D=3,072, 128 rows/WG).
    bool upload(const Tiered654LmHeadHostImage& img) noexcept;

    // Frees every device buffer; idempotent; safe on a never-uploaded runtime.
    void release() noexcept;

    bool loaded() const noexcept { return d_logits_ != nullptr; }
    uint64_t device_bytes() const noexcept { return device_bytes_; }
    const Tiered654Header& header() const noexcept { return header_; }
    float* device_logits() const noexcept { return static_cast<float*>(d_logits_); }
    const uint16_t* device_hidden() const noexcept {
        return static_cast<const uint16_t*>(d_h_);
    }

    // GPU path (HIP builds only; `h_in_f16` is a DEVICE pointer [hidden_dim]).
    // Single dispatch on `stream`; logits land in device_logits(); no sync.
    bool eval_logits_gpu(const uint16_t* h_in_f16, v7::StreamHandle stream = nullptr) noexcept;

    // Blocking H2D / D2H helpers ordered after work already queued on `stream`.
    bool copy_hidden_to_device(const uint16_t* host_h,  // [hidden_dim]
                               v7::StreamHandle stream = nullptr) noexcept;
    bool copy_logits_to_host(float* host_out,  // [vocab_size]
                             v7::StreamHandle stream = nullptr) noexcept;

private:
    // lm_head_tiered_654_1dispatch_kernel is hardwired to Core-v6 geometry.
    static bool is_kernel_geometry(const Tiered654Header& h) noexcept {
        return h.vocab_size == kVocabSize && h.hidden_dim == kHiddenDim &&
               h.rows_per_wg == kRowsPerWg;
    }
    void take(Tiered654LmHeadRuntime& o) noexcept {
        header_ = o.header_;
        d_w6_ = std::exchange(o.d_w6_, nullptr);
        d_w5_ = std::exchange(o.d_w5_, nullptr);
        d_w4_ = std::exchange(o.d_w4_, nullptr);
        d_row_sc_ = std::exchange(o.d_row_sc_, nullptr);
        d_inv_perm_ = std::exchange(o.d_inv_perm_, nullptr);
        d_logits_ = std::exchange(o.d_logits_, nullptr);
        d_h_ = std::exchange(o.d_h_, nullptr);
        device_bytes_ = std::exchange(o.device_bytes_, 0u);
    }

    Tiered654Header header_{};
    void* d_w6_ = nullptr;
    void* d_w5_ = nullptr;
    void* d_w4_ = nullptr;
    void* d_row_sc_ = nullptr;
    void* d_inv_perm_ = nullptr;
    void* d_logits_ = nullptr;
    void* d_h_ = nullptr;
    uint64_t device_bytes_ = 0u;
};

inline bool Tiered654LmHeadRuntime::upload(const Tiered654LmHeadHostImage& img) noexcept {
    release();
    if (!img.validate_buffers() || !is_kernel_geometry(img.header)) return false;
#if NEFON_V7_RDNA3_HAS_HIP
    auto h2d = [this](void** dst, const void* src, size_t bytes) noexcept -> bool {
        if (hipMalloc(dst, bytes) != hipSuccess) {
            *dst = nullptr;
            return false;
        }
        device_bytes_ += bytes;
        return hipMemcpy(*dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
    };
    bool ok = h2d(&d_w6_, img.w6_buf.data(), static_cast<size_t>(img.header.w6_bytes)) &&
              h2d(&d_w5_, img.w5_buf.data(), static_cast<size_t>(img.header.w5_bytes)) &&
              h2d(&d_w4_, img.w4_buf.data(), static_cast<size_t>(img.header.w4_bytes)) &&
              h2d(&d_row_sc_, img.row_sc.data(), static_cast<size_t>(img.header.row_sc_bytes)) &&
              h2d(&d_inv_perm_, img.inv_perm.data(), static_cast<size_t>(img.header.inv_perm_bytes));
    const size_t logits_bytes = static_cast<size_t>(img.header.vocab_size) * sizeof(float);
    const size_t hidden_bytes = static_cast<size_t>(img.header.hidden_dim) * sizeof(uint16_t);
    if (ok && hipMalloc(&d_logits_, logits_bytes) == hipSuccess) {
        device_bytes_ += logits_bytes;
    } else {
        ok = false;
    }
    if (ok && hipMalloc(&d_h_, hidden_bytes) == hipSuccess) {
        device_bytes_ += hidden_bytes;
    } else {
        ok = false;
    }
    if (!ok) {
        release();
        return false;
    }
    header_ = img.header;
    return true;
#else
    return false;  // CPU-only build: no device, nothing allocated.
#endif
}

inline void Tiered654LmHeadRuntime::release() noexcept {
#if NEFON_V7_RDNA3_HAS_HIP
    for (void* p : {d_w6_, d_w5_, d_w4_, d_row_sc_, d_inv_perm_, d_logits_, d_h_}) {
        if (p != nullptr) (void)hipFree(p);  // [[nodiscard]] under hipcc
    }
#endif
    d_w6_ = d_w5_ = d_w4_ = d_row_sc_ = d_inv_perm_ = d_logits_ = d_h_ = nullptr;
    device_bytes_ = 0u;
    header_ = Tiered654Header{};
}

inline bool Tiered654LmHeadRuntime::eval_logits_gpu(const uint16_t* h_in_f16,
                                                    v7::StreamHandle stream) noexcept {
    if (!loaded() || !h_in_f16) return false;
#if NEFON_V7_RDNA3_HAS_HIP
    v7::LmHeadTiered654Params p{};
    p.h_in_f16 = h_in_f16;
    p.w6_buf = static_cast<const uint32_t*>(d_w6_);
    p.w5_buf = static_cast<const uint32_t*>(d_w5_);
    p.w4_buf = static_cast<const uint32_t*>(d_w4_);
    p.row_sc = static_cast<const float*>(d_row_sc_);
    p.inv_perm = static_cast<const uint32_t*>(d_inv_perm_);
    p.logits = static_cast<float*>(d_logits_);
    p.g6_end_wg = header_.g6_end_wg;
    p.g5_end_wg = header_.g5_end_wg;
    if (header_.is_tier8_int8_sym()) {
        return v7::launch_lm_head_tiered_854_int8sym_1dispatch(p, stream);
    }
    if (header_.is_tier0_8bit()) {
        return v7::launch_lm_head_tiered_854_1dispatch(p, stream);
    }
    return v7::launch_lm_head_tiered_654_1dispatch(p, stream);
#else
    (void)h_in_f16;
    (void)stream;
    return false;
#endif
}

inline bool Tiered654LmHeadRuntime::copy_hidden_to_device(const uint16_t* host_h,
                                                          v7::StreamHandle stream) noexcept {
#if NEFON_V7_RDNA3_HAS_HIP
    if (!loaded() || !host_h) return false;
    const size_t bytes = static_cast<size_t>(header_.hidden_dim) * sizeof(uint16_t);
    return hipMemcpyAsync(d_h_, host_h, bytes, hipMemcpyHostToDevice, stream) == hipSuccess &&
           hipStreamSynchronize(stream) == hipSuccess;
#else
    (void)host_h;
    (void)stream;
    return false;
#endif
}

inline bool Tiered654LmHeadRuntime::copy_logits_to_host(float* host_out,
                                                        v7::StreamHandle stream) noexcept {
#if NEFON_V7_RDNA3_HAS_HIP
    if (!loaded() || !host_out) return false;
    const size_t bytes = static_cast<size_t>(header_.vocab_size) * sizeof(float);
    return hipMemcpyAsync(host_out, d_logits_, bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
           hipStreamSynchronize(stream) == hipSuccess;
#else
    (void)host_out;
    (void)stream;
    return false;
#endif
}

// ----------------------------------------------------------------------------
// Dispatch: GPU when a device image is resident, otherwise the bit-exact CPU
// reference computed from `host`. Returns false when neither path can run
// (a resident GPU image that fails is NOT silently masked by the CPU path).
// `used_gpu` (optional) reports the path taken.
// ----------------------------------------------------------------------------
inline bool eval_logits_auto(Tiered654LmHeadRuntime& rt,
                             const Tiered654LmHeadHostImage& host,
                             const uint16_t* h_in_f16,  // host [hidden_dim]
                             float* logits_out,        // host [vocab_size]
                             bool* used_gpu = nullptr) noexcept {
    if (rt.loaded()) {
#if NEFON_V7_RDNA3_HAS_HIP
        const bool ok = rt.copy_hidden_to_device(h_in_f16) &&
                        rt.eval_logits_gpu(rt.device_hidden()) && rt.copy_logits_to_host(logits_out);
#else
        const bool ok = false;
#endif
        if (used_gpu) *used_gpu = ok;
        return ok;
    }
    if (used_gpu) *used_gpu = false;
    return eval_logits_cpu(host, h_in_f16, logits_out);
}

}  // namespace hf::nemochonk::lm_head_654
