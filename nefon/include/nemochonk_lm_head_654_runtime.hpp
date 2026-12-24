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

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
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

    if (h.magic != kFormatMagic) throw std::runtime_error("M654: bad magic");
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
    // (uniform 6 bpw weights) - (weights + inv_perm) in MiB: 53.4375 at Core-v6.
    double savings_vs_6bpw_mib() const {
        return compute_footprint(header.vocab_size, header.hidden_dim, header.g6_end_wg,
                                 header.g5_end_wg, header.rows_per_wg)
            .net_savings_vs_6bpw_mib;
    }
    // (uniform 6 bpw weights) - total_vram_bytes() in MiB: 52.875 at Core-v6.
    double savings_vs_6bpw_incl_sc_mib() const {
        return compute_footprint(header.vocab_size, header.hidden_dim, header.g6_end_wg,
                                 header.g5_end_wg, header.rows_per_wg)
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
    for (uint32_t srow = 0u; srow < h.vocab_size; ++srow) {
        const uint32_t wg = srow / rpw;
        const Tier tier = tier_for_wg(wg, h.g6_end_wg, h.g5_end_wg);
        const uint32_t wpr = words_per_ring(tier);
        uint32_t lrow = 0u;
        const uint32_t* slab = nullptr;
        if (tier == Tier::Tier6) {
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
