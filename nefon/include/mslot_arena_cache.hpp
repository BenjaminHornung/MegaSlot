#pragma once

// .mslot Hashed GPU-Arena Fast Boot Cache (Pillar #2)
//
// Pure C++20 header-only serializer, deterministic BLAKE3-256 fingerprinter,
// bounds-checked pointer relocator, and overlapped double-buffered I/O engine.
// ZERO GPU includes so CPU unit tests compile and run with 0% GPU usage.
// ZERO fork(), system(), popen(), or exec*() calls.

#include "env_compat.hpp"
#include "prefix_hash.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hf {
namespace mslot {

constexpr uint64_t kMslotMagic          = 0x31544F4C53474D4EULL; // "NMGSLOT1"
constexpr uint32_t kMslotFormatVersion  = 2u; // v2: adds 3-LoRA Slot-0/Slot-1/cold metadata in MslotRuntimeLoraMeta
constexpr uint32_t kMslotEndianTag      = 0x01020304u;
constexpr uint64_t kMslotPayloadAlign   = 4096ULL;
constexpr uint32_t kMslotHashChunkBytes = 16u << 20; // 16 MiB chunked BLAKE3-256 Merkle leaves
constexpr int      kMslotDefaultStagingMiB = 256;
constexpr int      kMslotMinStagingMiB     = 32;
constexpr int      kMslotMaxStagingMiB     = 768;

using Hash256 = std::array<uint8_t, 32>;

enum class MslotStatus : uint8_t {
    Hit = 0,
    MissNotFound,
    BadMagic,
    VersionMismatch,
    PlatformMismatch,
    FingerprintMismatch,
    SizeMismatch,
    MetaCorrupt,
    SpanOutOfBounds,
    PayloadCorrupt,
    IoError,
    LayoutMismatch,
};

inline const char* status_name(MslotStatus s) noexcept {
    switch (s) {
        case MslotStatus::Hit:                 return "hit";
        case MslotStatus::MissNotFound:        return "not_found";
        case MslotStatus::BadMagic:            return "bad_magic";
        case MslotStatus::VersionMismatch:     return "version_mismatch";
        case MslotStatus::PlatformMismatch:    return "platform_mismatch";
        case MslotStatus::FingerprintMismatch: return "fingerprint_mismatch";
        case MslotStatus::SizeMismatch:        return "size_mismatch";
        case MslotStatus::MetaCorrupt:         return "meta_corrupt";
        case MslotStatus::SpanOutOfBounds:     return "span_out_of_bounds";
        case MslotStatus::PayloadCorrupt:      return "payload_corrupt";
        case MslotStatus::IoError:             return "io_error";
        case MslotStatus::LayoutMismatch:      return "arena_layout_mismatch";
    }
    return "unknown";
}

// ============================================================================
// Pure C++20 BLAKE3-256 (exact RFC/spec G-function & 7 rounds, zero deps)
// ============================================================================

namespace b3 {

constexpr uint32_t kIV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
constexpr uint8_t kMsgPerm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
constexpr uint32_t kChunkStart = 1u;
constexpr uint32_t kChunkEnd   = 2u;
constexpr uint32_t kRoot       = 8u;

inline uint32_t rotr32(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

inline void g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void round(uint32_t s[16], const uint32_t m[16]) noexcept {
    g(s, 0, 4,  8, 12, m[0],  m[1]);
    g(s, 1, 5,  9, 13, m[2],  m[3]);
    g(s, 2, 6, 10, 14, m[4],  m[5]);
    g(s, 3, 7, 11, 15, m[6],  m[7]);
    g(s, 0, 5, 10, 15, m[8],  m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7,  8, 13, m[12], m[13]);
    g(s, 3, 4,  9, 14, m[14], m[15]);
}

inline void compress(uint32_t cv[8], const uint32_t block[16],
                     uint64_t counter, uint32_t block_len, uint32_t flags) noexcept {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        kIV[0], kIV[1], kIV[2], kIV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block, 64);
    for (int r = 0; r < 7; ++r) {
        round(s, m);
        if (r < 6) {
            uint32_t pm[16];
            for (int i = 0; i < 16; ++i) pm[i] = m[kMsgPerm[i]];
            std::memcpy(m, pm, 64);
        }
    }
    for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

struct Hasher {
    uint32_t cv[8];
    uint8_t  buf[64];
    size_t   buf_len = 0;
    uint64_t block_ctr = 0;
    bool     first_block = true;

    explicit Hasher(uint64_t init_counter = 0) noexcept { reset(init_counter); }

    void reset(uint64_t init_counter = 0) noexcept {
        std::memcpy(cv, kIV, sizeof(cv));
        std::memset(buf, 0, sizeof(buf));
        buf_len = 0;
        block_ctr = init_counter;
        first_block = true;
    }

    void compress_block(const uint8_t* blk_bytes, uint32_t len, bool is_last) noexcept {
        uint32_t words[16] = {};
        if (len > 0) std::memcpy(words, blk_bytes, len);
        uint32_t flags = 0u;
        if (first_block) { flags |= kChunkStart; first_block = false; }
        if (is_last) flags |= (kChunkEnd | kRoot);
        compress(cv, words, block_ctr++, len, flags);
    }

    void update(const void* data, size_t nbytes) noexcept {
        if (!data || nbytes == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(size_t(64) - buf_len, nbytes);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            off += take;
            if (buf_len == 64 && off < nbytes) {
                compress_block(buf, 64, false);
                buf_len = 0;
            }
        }
        while (off + 64 < nbytes) {
            compress_block(p + off, 64, false);
            off += 64;
        }
        if (off < nbytes) {
            const size_t rem = nbytes - off;
            std::memcpy(buf, p + off, rem);
            buf_len = rem;
        }
    }

    Hash256 finalize() const noexcept {
        uint32_t out_cv[8];
        std::memcpy(out_cv, cv, sizeof(out_cv));
        uint32_t words[16] = {};
        if (buf_len > 0) std::memcpy(words, buf, buf_len);
        uint32_t flags = kChunkEnd | kRoot;
        if (first_block) flags |= kChunkStart;
        compress(out_cv, words, block_ctr, static_cast<uint32_t>(buf_len), flags);
        Hash256 digest{};
        std::memcpy(digest.data(), out_cv, 32);
        return digest;
    }
};

} // namespace b3

inline Hash256 blake3_256(const void* data, size_t nbytes) noexcept {
    b3::Hasher h;
    h.update(data, nbytes);
    return h.finalize();
}

inline Hash256 blake3_256_chunk(const void* data, size_t nbytes, uint64_t chunk_idx) noexcept {
    b3::Hasher h(chunk_idx << 32);
    const uint64_t hdr[2] = {chunk_idx, static_cast<uint64_t>(nbytes)};
    h.update(hdr, sizeof(hdr));
    h.update(data, nbytes);
    return h.finalize();
}

inline std::string hex16(const Hash256& h) {
    char buf[17];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(buf + i * 2, 3, "%02x", static_cast<unsigned>(h[static_cast<size_t>(i)]));
    }
    buf[16] = '\0';
    return std::string(buf);
}

inline std::string hex64(const Hash256& h) {
    char buf[65];
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf + i * 2, 3, "%02x", static_cast<unsigned>(h[static_cast<size_t>(i)]));
    }
    buf[64] = '\0';
    return std::string(buf);
}

// Buffer-size-invariant chunked BLAKE3-256 Merkle payload hasher.
// Produces the identical 256-bit root regardless of feed() chunking boundaries.
class ChunkedPayloadHasher {
public:
    explicit ChunkedPayloadHasher(size_t chunk_bytes = kMslotHashChunkBytes)
        : chunk_bytes_(chunk_bytes > 0 ? chunk_bytes : size_t(kMslotHashChunkBytes)) {}

    void update(const void* data, size_t nbytes) {
        if (!data || nbytes == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;

        // Finish partial chunk if buffered from a previous unaligned feed().
        if (!partial_.empty()) {
            const size_t take = std::min(chunk_bytes_ - partial_.size(), nbytes);
            partial_.insert(partial_.end(), p, p + take);
            off += take;
            if (partial_.size() == chunk_bytes_) {
                digests_.push_back(blake3_256_chunk(partial_.data(), chunk_bytes_, next_chunk_idx_++));
                partial_.clear();
            }
        }

        // Hash full aligned slices in place (parallelized across chunks when >= 2).
        const size_t rem = nbytes - off;
        const size_t n_full = rem / chunk_bytes_;
        if (n_full > 0) {
            const size_t base_idx = digests_.size();
            const uint64_t base_chunk = next_chunk_idx_;
            digests_.resize(base_idx + n_full);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(n_full >= 2 && chunk_bytes_ >= (1u << 20))
#endif
            for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n_full); ++i) {
                const uint8_t* ptr = p + off + static_cast<size_t>(i) * chunk_bytes_;
                digests_[base_idx + static_cast<size_t>(i)] =
                    blake3_256_chunk(ptr, chunk_bytes_, base_chunk + static_cast<uint64_t>(i));
            }
            next_chunk_idx_ += static_cast<uint64_t>(n_full);
            off += n_full * chunk_bytes_;
        }

        // Buffer trailing partial chunk.
        if (off < nbytes) {
            partial_.insert(partial_.end(), p + off, p + nbytes);
        }
    }

    Hash256 finalize() const {
        if (digests_.empty() && partial_.empty()) {
            return blake3_256(nullptr, 0);
        }
        b3::Hasher root;
        for (const auto& d : digests_) {
            root.update(d.data(), d.size());
        }
        if (!partial_.empty()) {
            const Hash256 last = blake3_256_chunk(partial_.data(), partial_.size(), next_chunk_idx_);
            root.update(last.data(), last.size());
        }
        return root.finalize();
    }

private:
    size_t chunk_bytes_ = kMslotHashChunkBytes;
    uint64_t next_chunk_idx_ = 0;
    std::vector<uint8_t> partial_;
    std::vector<Hash256> digests_;
};

// ============================================================================
// Binary Header & Span Descriptors
// ============================================================================

struct MslotHeader {
    uint64_t magic = 0;
    uint32_t format_version = 0;
    uint32_t header_bytes = 0;
    uint32_t pointer_size = 0;
    uint32_t endian_tag = 0;
    uint64_t total_file_bytes = 0;
    uint64_t meta_offset = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes = 0;
    uint64_t arena_capacity = 0;
    uint64_t arena_used_end = 0;
    uint32_t num_spans = 0;
    uint32_t hash_chunk_bytes = 0;
    uint8_t  fingerprint[32] = {};
    uint8_t  meta_hash[32] = {};
    uint8_t  payload_hash[32] = {};
    uint8_t  reserved[72] = {};
};
static_assert(sizeof(MslotHeader) == 256, "MslotHeader must be exactly 256 bytes");

struct MslotSpan {
    uint64_t arena_off = 0;
    uint64_t size_bytes = 0;
};

struct MslotPtrRef {
    uint64_t arena_off = 0;
    uint8_t  valid = 0;
};

inline bool encode_arena_ptr(
    const void* ptr, const void* arena_base, uint64_t limit_bytes, MslotPtrRef& out) noexcept
{
    if (ptr == nullptr) {
        out = {};
        return true;
    }
    if (arena_base == nullptr) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t b = reinterpret_cast<uintptr_t>(arena_base);
    if (p < b) return false;
    const uint64_t off = static_cast<uint64_t>(p - b);
    if (off >= limit_bytes) return false;
    out.arena_off = off;
    out.valid = 1u;
    return true;
}

template <typename T>
inline bool decode_arena_ptr(
    const MslotPtrRef& ref, void* arena_base, uint64_t limit_bytes,
    size_t min_bytes, T*& out) noexcept
{
    if (!ref.valid) {
        out = nullptr;
        return true;
    }
    if (arena_base == nullptr) return false;
    if (ref.arena_off > limit_bytes || min_bytes > limit_bytes - ref.arena_off) return false;
    out = reinterpret_cast<T*>(static_cast<uint8_t*>(arena_base) + ref.arena_off);
    return true;
}

template <typename T>
inline bool decode_arena_ptr_const(
    const MslotPtrRef& ref, void* arena_base, uint64_t limit_bytes,
    size_t min_bytes, const T*& out) noexcept
{
    T* mut = nullptr;
    if (!decode_arena_ptr<T>(ref, arena_base, limit_bytes, min_bytes, mut)) return false;
    out = mut;
    return true;
}

// ============================================================================
// Bounds-Checked Binary Metadata Codec
// ============================================================================

class MetaWriter {
public:
    std::vector<uint8_t> buf;

    void write_bytes(const void* p, size_t n) {
        if (n == 0) return;
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    void write_u8(uint8_t v)   { buf.push_back(v); }
    void write_u32(uint32_t v) { write_bytes(&v, sizeof(v)); }
    void write_i32(int32_t v)  { write_bytes(&v, sizeof(v)); }
    void write_u64(uint64_t v) { write_bytes(&v, sizeof(v)); }
    void write_f32(float v)    { write_bytes(&v, sizeof(v)); }
    void write_hash128(const Hash128& h) { write_u64(h.hi); write_u64(h.lo); }
    void write_ptr(const MslotPtrRef& p) { write_u64(p.arena_off); write_u8(p.valid); }
    void write_str(const std::string& s) {
        write_u32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) write_bytes(s.data(), s.size());
    }
    void write_vec_i32(const std::vector<int32_t>& v) {
        write_u32(static_cast<uint32_t>(v.size()));
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(int32_t));
    }
    void write_vec_f32(const std::vector<float>& v) {
        write_u32(static_cast<uint32_t>(v.size()));
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(float));
    }
};

class MetaReader {
public:
    MetaReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

    bool read_bytes(void* out, size_t n) noexcept {
        if (n > len_ - pos_) return false;
        if (n > 0) std::memcpy(out, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool read_u8(uint8_t& v) noexcept   { return read_bytes(&v, sizeof(v)); }
    bool read_u32(uint32_t& v) noexcept { return read_bytes(&v, sizeof(v)); }
    bool read_i32(int32_t& v) noexcept  { return read_bytes(&v, sizeof(v)); }
    bool read_u64(uint64_t& v) noexcept { return read_bytes(&v, sizeof(v)); }
    bool read_f32(float& v) noexcept    { return read_bytes(&v, sizeof(v)); }
    bool read_hash128(Hash128& h) noexcept { return read_u64(h.hi) && read_u64(h.lo); }
    bool read_ptr(MslotPtrRef& p) noexcept {
        if (!read_u64(p.arena_off) || !read_u8(p.valid)) return false;
        return p.valid <= 1u;
    }
    bool read_str(std::string& s, uint32_t max_len = 4096u) {
        uint32_t n = 0;
        if (!read_u32(n) || n > max_len || n > len_ - pos_) return false;
        s.assign(reinterpret_cast<const char*>(data_ + pos_), n);
        pos_ += n;
        return true;
    }
    bool read_vec_i32(std::vector<int32_t>& v, uint32_t max_elems = (1u << 22)) {
        uint32_t n = 0;
        if (!read_u32(n) || n > max_elems) return false;
        const size_t bytes = size_t(n) * sizeof(int32_t);
        if (bytes > len_ - pos_) return false;
        v.resize(n);
        return read_bytes(v.data(), bytes);
    }
    bool read_vec_f32(std::vector<float>& v, uint32_t max_elems = (1u << 22)) {
        uint32_t n = 0;
        if (!read_u32(n) || n > max_elems) return false;
        const size_t bytes = size_t(n) * sizeof(float);
        if (bytes > len_ - pos_) return false;
        v.resize(n);
        return read_bytes(v.data(), bytes);
    }

    size_t pos() const noexcept { return pos_; }
    size_t remaining() const noexcept { return len_ - pos_; }

private:
    const uint8_t* data_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;
};

// ============================================================================
// Serialized Host Metadata Structs (All GPU Pointers Stored as Arena Offsets)
// ============================================================================

struct MslotExl3LinearRef {
    MslotPtrRef trellis{};
    MslotPtrRef suh{};
    MslotPtrRef svh{};
    int32_t in_features = 0;
    int32_t out_features = 0;
    int32_t bits = 0;
};

struct MslotMatrixRef {
    MslotPtrRef ptr{};
    MslotPtrRef ue8m0_scales{};
    int32_t rows = 0;
    int32_t cols = 0;
    uint8_t is_fp8 = 0;
    uint8_t is_q4 = 0;
    uint8_t is_exl3 = 0;
    MslotExl3LinearRef exl3{};
};

struct MslotWideConnRef {
    MslotPtrRef read_logit{};
    MslotPtrRef write_logit{};
    MslotPtrRef retention_logit{};
    MslotPtrRef norm_w{};
};

struct MslotBlockRef {
    MslotWideConnRef attn_conn{};

    MslotMatrixRef gdp_wqkv{};
    MslotMatrixRef gdp_wq{};
    MslotMatrixRef gdp_wk{};
    MslotMatrixRef gdp_wv{};
    MslotMatrixRef gdp_wo_gate{};
    MslotMatrixRef gdp_w_decay{};
    MslotMatrixRef gdp_w_beta{};
    MslotMatrixRef gdp_wo{};
    MslotPtrRef gdp_conv_w{};
    MslotPtrRef gdp_a_log{};
    MslotPtrRef gdp_dt_bias{};
    MslotPtrRef gdp_o_norm{};

    MslotMatrixRef dsa_wq{};
    MslotMatrixRef dsa_wk{};
    MslotMatrixRef dsa_wv{};
    MslotMatrixRef dsa_wo{};
    MslotPtrRef idx_q_in_norm_w{};
    MslotPtrRef idx_q_in_norm_b{};
    MslotMatrixRef idx_wq_b{};
    MslotMatrixRef idx_wk{};
    MslotMatrixRef idx_weights_proj{};
    MslotPtrRef idx_k_norm_w{};
    MslotPtrRef idx_k_norm_b{};

    MslotWideConnRef ffn_conn{};
    MslotMatrixRef dense_w1{};
    MslotMatrixRef dense_w2{};

    MslotPtrRef shortcut_read_logit{};
    MslotPtrRef shortcut_norm_w{};
    int32_t num_experts = 0;
    MslotMatrixRef gate{};
    MslotPtrRef router_biases{};
    MslotMatrixRef routed_down{};
    MslotPtrRef routed_norm{};
    MslotMatrixRef routed_up{};
    MslotMatrixRef shexp_w1{};
    MslotMatrixRef shexp_w2{};

    int32_t lora_slot_gdp_wq = -1;
    int32_t lora_slot_gdp_wk = -1;
    int32_t lora_slot_gdp_wv = -1;
    int32_t lora_slot_gdp_wo_gate = -1;
    int32_t lora_slot_gdp_wo = -1;
    int32_t lora_slot_dsa_wq = -1;
    int32_t lora_slot_dsa_wk = -1;
    int32_t lora_slot_dsa_wv = -1;
    int32_t lora_slot_dsa_wo = -1;
    int32_t lora_slot_idx_wq_b = -1;
    int32_t lora_slot_idx_wk = -1;
    int32_t lora_slot_dense_w1 = -1;
    int32_t lora_slot_dense_w2 = -1;
    int32_t lora_slot_shexp_w1 = -1;
    int32_t lora_slot_shexp_w2 = -1;
    int32_t lora_slot_routed_down = -1;
    int32_t lora_slot_routed_up = -1;
};

struct MslotMtpRef {
    uint8_t loaded = 0;
    uint8_t is_moe = 0;
    uint8_t has_shortcut = 0;
    uint8_t has_moe_experts = 0;
    MslotPtrRef norm_e{};
    MslotPtrRef norm_h{};
    MslotMatrixRef mtp_linear{};
    MslotPtrRef norm{};

    MslotPtrRef attn_norm{};
    MslotMatrixRef wq{};
    MslotMatrixRef wk{};
    MslotMatrixRef wv{};
    MslotMatrixRef wo{};
    MslotPtrRef idx_q_in_norm_w{};
    MslotPtrRef idx_q_in_norm_b{};
    MslotMatrixRef idx_wq_b{};
    MslotMatrixRef idx_wk{};
    MslotMatrixRef idx_weights_proj{};
    MslotPtrRef idx_k_norm_w{};
    MslotPtrRef idx_k_norm_b{};

    MslotPtrRef ffn_norm{};
    MslotPtrRef shortcut_norm{};
    int32_t num_experts = 0;
    MslotMatrixRef gate{};
    MslotPtrRef router_biases{};
    MslotMatrixRef routed_down{};
    MslotPtrRef routed_norm{};
    MslotMatrixRef routed_up{};
    MslotMatrixRef shexp_w1{};
    MslotMatrixRef shexp_w2{};
    MslotMatrixRef dense_w1{};
    MslotMatrixRef dense_w2{};
};

struct MslotRuntimeLoraSlotRef {
    MslotPtrRef a{};
    MslotPtrRef b{};
    float scale = 0.0f;
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    uint32_t phase_gate = 0;
};

struct MslotRuntimeLoraMeta {
    uint8_t present = 0;
    int32_t num_slots = 0;
    int32_t max_rank = 0;
    int32_t row_think_cap = 0;
    uint64_t arena_start_off = 0;
    uint64_t weights_arena_off = 0;
    uint64_t weights_bytes = 0;
    uint64_t active_slots_arena_off = 0;
    uint64_t tmp_arena_off = 0;
    uint64_t think_flags_arena_off = 0;
    uint64_t total_vram_bytes = 0;
    std::vector<std::string> names;
    std::vector<float> scales;
    std::vector<uint8_t> phase_gates;
    std::vector<Hash128> hashes;
    std::vector<Hash128> content_hashes;
    std::vector<std::vector<MslotRuntimeLoraSlotRef>> slot_tables;

    // v2 3-LoRA extensions (defaults zeroed when Slot 0 / Slot 1 / cold staging are absent).
    uint8_t has_slot0 = 0;
    std::string slot0_name;
    float slot0_alpha = 0.0f;
    float slot0_base_scale = 1.0f;
    Hash128 slot0_content_hash{};
    uint64_t slot0_weights_arena_off = 0;
    uint64_t slot0_weights_bytes = 0;
    uint64_t slot0_slots_arena_off = 0;
    uint64_t slot0_vram_bytes = 0;
    std::vector<MslotRuntimeLoraSlotRef> slot0_base_table;
    std::vector<MslotRuntimeLoraSlotRef> slot0_table;

    uint8_t has_slot1 = 0;
    std::string slot1_name;
    float slot1_scale = 0.0f;
    Hash128 slot1_hash{};
    uint64_t slot1_weights_arena_off = 0;
    uint64_t slot1_weights_bytes = 0;
    uint64_t slot1_slots_arena_off = 0;
    uint64_t slot1_vram_bytes = 0;
    std::vector<MslotRuntimeLoraSlotRef> slot1_table;

    uint8_t has_slot2_cold = 0;
    uint64_t slot2_cold_weights_arena_off = 0;
    uint64_t slot2_cold_weights_bytes = 0;
    uint64_t slot2_cold_slots_arena_off = 0;
    std::vector<uint8_t> slot2_resident;
};

struct MslotExl3ExpertMeta {
    int32_t  w1_bits = 0;
    int32_t  w2_bits = 0;
    uint64_t w1_trellis_bytes = 0;
    uint64_t w2_trellis_bytes = 0;
    uint64_t vram_bytes = 0;
    uint8_t  in_vram = 0;
    uint64_t off_w1_t = 0;
    uint64_t off_w1_suh = 0;
    uint64_t off_w1_svh = 0;
    uint64_t off_w2_t = 0;
    uint64_t off_w2_suh = 0;
    uint64_t off_w2_svh = 0;
};

struct MslotMoeLayerMeta {
    int32_t layer_idx = 0;
    int32_t num_experts = 0;
    int32_t ff_dim = 0;
    int32_t num_vram_slots = 0;
    uint64_t exl3_w1_bits_mask = 0;
    uint64_t exl3_w2_bits_mask = 0;
    std::vector<int32_t> expert_to_slot;
    std::vector<MslotExl3ExpertMeta> experts;
};

struct MslotMoeMeta {
    uint8_t present = 0;
    uint8_t exl3_mode = 0;
    uint8_t full_vram_exl3 = 0;
    uint8_t trunk_full_vram_exl3 = 0;
    uint8_t has_ext_ws = 0;
    uint8_t has_x_rot = 0;
    uint8_t has_cold_scratch = 0;
    int32_t num_layers = 0;
    int32_t max_num_experts = 0;
    int32_t max_ff_dim = 0;
    int32_t exl3_max_m_slot = 0;
    uint64_t exl3_max_expert_bytes = 0;
    uint64_t exl3_max_pairs = 0;
    uint64_t exl3_ws_bytes = 0;
    uint64_t exl3_reclaimed_scratch_bytes = 0;
    uint64_t experts_rel_start = 0; // relative to moe_vram_base
    uint64_t experts_rel_end = 0;   // relative to moe_vram_base
    uint64_t rel_expert_table = 0;
    uint64_t rel_x_rot = 0;
    uint64_t rel_a1_rot = 0;
    uint64_t rel_x_f16 = 0;
    uint64_t rel_h1_f32 = 0;
    uint64_t rel_a1_f16 = 0;
    uint64_t rel_y_f32 = 0;
    uint64_t rel_tok_idx = 0;
    uint64_t rel_tok_w = 0;
    uint64_t rel_ws = 0;
    uint64_t stats_vram_bytes = 0;
    uint64_t stats_ram_bytes = 0;
    uint64_t stats_nvme_bytes = 0;
    int32_t stats_total_experts = 0;
    int32_t stats_vram_slots = 0;
    int32_t stats_ram_experts = 0;
    uint8_t pref_grouped = 1;
    int32_t pref_wmma_mode = 1;
    uint8_t pref_fused_w1w2 = 0;
    uint8_t pref_atomic_y = 0;
    uint8_t pref_nt = 0;
    uint8_t moe_twobucket = 0;
    uint8_t moe_2b_vara = 0;
    uint8_t moe_w2_red_10w = 0;
    uint8_t moe_w2_fused_sk = 0;
    uint8_t moe_w2_a1_lds = 1;
    uint8_t moe_w2_xpref = 0;
    uint8_t moe_w2_2n_m1 = 1;
    uint8_t moe_w2_2n_mb = 1;
    std::vector<MslotMoeLayerMeta> layers;
};

struct MslotEngineMeta {
    uint64_t weights_end_off = 0;
    uint64_t moe_vram_off = 0;
    uint64_t moe_vram_rem = 0;
    uint64_t arena_capacity = 0;
    uint64_t arena_used_end = 0;
    uint8_t has_exl3_backbone = 0;
    uint8_t has_lora = 0;
    uint8_t use_q4_trunk = 0;
    uint8_t use_q4_lm_head = 0;
    Hash128 folded_lora_fp_hash{};
    uint64_t q4_trunk_matrices = 0;
    uint64_t q4_trunk_vram_bytes = 0;
    uint64_t q4_trunk_mxfp8_equiv_bytes = 0;
    int32_t num_indexer_layers = 0;
    std::vector<int32_t> blk_indexer_ordinal;
    std::vector<int32_t> cfg_moe_num_experts_per_layer;
    std::vector<int32_t> cfg_moe_expert_hidden_dims;
    MslotPtrRef d_final_read_logit{};
    MslotPtrRef d_final_norm_w{};
    MslotMatrixRef w_output{};
    std::vector<MslotBlockRef> blocks;
    MslotMtpRef mtp{};
    MslotRuntimeLoraMeta rt_lora{};
    std::vector<std::vector<float>> moe_router_biases_host;
    MslotMoeMeta moe{};
    std::vector<MslotSpan> spans;
};

namespace detail {

inline void write_matrix(MetaWriter& w, const MslotMatrixRef& m) {
    w.write_ptr(m.ptr);
    w.write_ptr(m.ue8m0_scales);
    w.write_i32(m.rows);
    w.write_i32(m.cols);
    w.write_u8(m.is_fp8);
    w.write_u8(m.is_q4);
    w.write_u8(m.is_exl3);
    w.write_ptr(m.exl3.trellis);
    w.write_ptr(m.exl3.suh);
    w.write_ptr(m.exl3.svh);
    w.write_i32(m.exl3.in_features);
    w.write_i32(m.exl3.out_features);
    w.write_i32(m.exl3.bits);
}

inline bool read_matrix(MetaReader& r, MslotMatrixRef& m) noexcept {
    return r.read_ptr(m.ptr) &&
           r.read_ptr(m.ue8m0_scales) &&
           r.read_i32(m.rows) &&
           r.read_i32(m.cols) &&
           r.read_u8(m.is_fp8) &&
           r.read_u8(m.is_q4) &&
           r.read_u8(m.is_exl3) &&
           r.read_ptr(m.exl3.trellis) &&
           r.read_ptr(m.exl3.suh) &&
           r.read_ptr(m.exl3.svh) &&
           r.read_i32(m.exl3.in_features) &&
           r.read_i32(m.exl3.out_features) &&
           r.read_i32(m.exl3.bits) &&
           m.rows >= 0 && m.cols >= 0;
}

inline void write_conn(MetaWriter& w, const MslotWideConnRef& c) {
    w.write_ptr(c.read_logit);
    w.write_ptr(c.write_logit);
    w.write_ptr(c.retention_logit);
    w.write_ptr(c.norm_w);
}

inline bool read_conn(MetaReader& r, MslotWideConnRef& c) noexcept {
    return r.read_ptr(c.read_logit) &&
           r.read_ptr(c.write_logit) &&
           r.read_ptr(c.retention_logit) &&
           r.read_ptr(c.norm_w);
}

inline void write_lora_slot_table(MetaWriter& w, const std::vector<MslotRuntimeLoraSlotRef>& tbl) {
    w.write_u32(static_cast<uint32_t>(tbl.size()));
    for (const auto& sd : tbl) {
        w.write_ptr(sd.a);
        w.write_ptr(sd.b);
        w.write_f32(sd.scale);
        w.write_i32(sd.rank);
        w.write_i32(sd.in_dim);
        w.write_i32(sd.out_dim);
        w.write_u32(sd.phase_gate);
    }
}

inline bool read_lora_slot_table(MetaReader& r, std::vector<MslotRuntimeLoraSlotRef>& tbl) {
    uint32_t ns = 0;
    if (!r.read_u32(ns) || ns > 8192u) return false;
    tbl.resize(ns);
    for (uint32_t s = 0; s < ns; ++s) {
        auto& sd = tbl[s];
        if (!r.read_ptr(sd.a) || !r.read_ptr(sd.b) || !r.read_f32(sd.scale) ||
            !r.read_i32(sd.rank) || !r.read_i32(sd.in_dim) ||
            !r.read_i32(sd.out_dim) || !r.read_u32(sd.phase_gate)) {
            return false;
        }
    }
    return true;
}

} // namespace detail

inline std::vector<uint8_t> serialize_engine_meta(const MslotEngineMeta& m) {
    MetaWriter w;
    w.buf.reserve(64u << 10);
    w.write_u32(kMslotFormatVersion);
    w.write_u64(m.weights_end_off);
    w.write_u64(m.moe_vram_off);
    w.write_u64(m.moe_vram_rem);
    w.write_u64(m.arena_capacity);
    w.write_u64(m.arena_used_end);
    w.write_u8(m.has_exl3_backbone);
    w.write_u8(m.has_lora);
    w.write_u8(m.use_q4_trunk);
    w.write_u8(m.use_q4_lm_head);
    w.write_hash128(m.folded_lora_fp_hash);
    w.write_u64(m.q4_trunk_matrices);
    w.write_u64(m.q4_trunk_vram_bytes);
    w.write_u64(m.q4_trunk_mxfp8_equiv_bytes);
    w.write_i32(m.num_indexer_layers);
    w.write_vec_i32(m.blk_indexer_ordinal);
    w.write_vec_i32(m.cfg_moe_num_experts_per_layer);
    w.write_vec_i32(m.cfg_moe_expert_hidden_dims);
    w.write_ptr(m.d_final_read_logit);
    w.write_ptr(m.d_final_norm_w);
    detail::write_matrix(w, m.w_output);

    w.write_u32(static_cast<uint32_t>(m.blocks.size()));
    for (const auto& b : m.blocks) {
        detail::write_conn(w, b.attn_conn);
        detail::write_matrix(w, b.gdp_wqkv);
        detail::write_matrix(w, b.gdp_wq);
        detail::write_matrix(w, b.gdp_wk);
        detail::write_matrix(w, b.gdp_wv);
        detail::write_matrix(w, b.gdp_wo_gate);
        detail::write_matrix(w, b.gdp_w_decay);
        detail::write_matrix(w, b.gdp_w_beta);
        detail::write_matrix(w, b.gdp_wo);
        w.write_ptr(b.gdp_conv_w);
        w.write_ptr(b.gdp_a_log);
        w.write_ptr(b.gdp_dt_bias);
        w.write_ptr(b.gdp_o_norm);
        detail::write_matrix(w, b.dsa_wq);
        detail::write_matrix(w, b.dsa_wk);
        detail::write_matrix(w, b.dsa_wv);
        detail::write_matrix(w, b.dsa_wo);
        w.write_ptr(b.idx_q_in_norm_w);
        w.write_ptr(b.idx_q_in_norm_b);
        detail::write_matrix(w, b.idx_wq_b);
        detail::write_matrix(w, b.idx_wk);
        detail::write_matrix(w, b.idx_weights_proj);
        w.write_ptr(b.idx_k_norm_w);
        w.write_ptr(b.idx_k_norm_b);
        detail::write_conn(w, b.ffn_conn);
        detail::write_matrix(w, b.dense_w1);
        detail::write_matrix(w, b.dense_w2);
        w.write_ptr(b.shortcut_read_logit);
        w.write_ptr(b.shortcut_norm_w);
        w.write_i32(b.num_experts);
        detail::write_matrix(w, b.gate);
        w.write_ptr(b.router_biases);
        detail::write_matrix(w, b.routed_down);
        w.write_ptr(b.routed_norm);
        detail::write_matrix(w, b.routed_up);
        detail::write_matrix(w, b.shexp_w1);
        detail::write_matrix(w, b.shexp_w2);
        w.write_i32(b.lora_slot_gdp_wq);
        w.write_i32(b.lora_slot_gdp_wk);
        w.write_i32(b.lora_slot_gdp_wv);
        w.write_i32(b.lora_slot_gdp_wo_gate);
        w.write_i32(b.lora_slot_gdp_wo);
        w.write_i32(b.lora_slot_dsa_wq);
        w.write_i32(b.lora_slot_dsa_wk);
        w.write_i32(b.lora_slot_dsa_wv);
        w.write_i32(b.lora_slot_dsa_wo);
        w.write_i32(b.lora_slot_idx_wq_b);
        w.write_i32(b.lora_slot_idx_wk);
        w.write_i32(b.lora_slot_dense_w1);
        w.write_i32(b.lora_slot_dense_w2);
        w.write_i32(b.lora_slot_shexp_w1);
        w.write_i32(b.lora_slot_shexp_w2);
        w.write_i32(b.lora_slot_routed_down);
        w.write_i32(b.lora_slot_routed_up);
    }

    w.write_u8(m.mtp.loaded);
    w.write_u8(m.mtp.is_moe);
    w.write_u8(m.mtp.has_shortcut);
    w.write_u8(m.mtp.has_moe_experts);
    w.write_ptr(m.mtp.norm_e);
    w.write_ptr(m.mtp.norm_h);
    detail::write_matrix(w, m.mtp.mtp_linear);
    w.write_ptr(m.mtp.norm);
    w.write_ptr(m.mtp.attn_norm);
    detail::write_matrix(w, m.mtp.wq);
    detail::write_matrix(w, m.mtp.wk);
    detail::write_matrix(w, m.mtp.wv);
    detail::write_matrix(w, m.mtp.wo);
    w.write_ptr(m.mtp.idx_q_in_norm_w);
    w.write_ptr(m.mtp.idx_q_in_norm_b);
    detail::write_matrix(w, m.mtp.idx_wq_b);
    detail::write_matrix(w, m.mtp.idx_wk);
    detail::write_matrix(w, m.mtp.idx_weights_proj);
    w.write_ptr(m.mtp.idx_k_norm_w);
    w.write_ptr(m.mtp.idx_k_norm_b);
    w.write_ptr(m.mtp.ffn_norm);
    w.write_ptr(m.mtp.shortcut_norm);
    w.write_i32(m.mtp.num_experts);
    detail::write_matrix(w, m.mtp.gate);
    w.write_ptr(m.mtp.router_biases);
    detail::write_matrix(w, m.mtp.routed_down);
    w.write_ptr(m.mtp.routed_norm);
    detail::write_matrix(w, m.mtp.routed_up);
    detail::write_matrix(w, m.mtp.shexp_w1);
    detail::write_matrix(w, m.mtp.shexp_w2);
    detail::write_matrix(w, m.mtp.dense_w1);
    detail::write_matrix(w, m.mtp.dense_w2);

    w.write_u8(m.rt_lora.present);
    if (m.rt_lora.present) {
        w.write_i32(m.rt_lora.num_slots);
        w.write_i32(m.rt_lora.max_rank);
        w.write_i32(m.rt_lora.row_think_cap);
        w.write_u64(m.rt_lora.arena_start_off);
        w.write_u64(m.rt_lora.weights_arena_off);
        w.write_u64(m.rt_lora.weights_bytes);
        w.write_u64(m.rt_lora.active_slots_arena_off);
        w.write_u64(m.rt_lora.tmp_arena_off);
        w.write_u64(m.rt_lora.think_flags_arena_off);
        w.write_u64(m.rt_lora.total_vram_bytes);
        w.write_u32(static_cast<uint32_t>(m.rt_lora.names.size()));
        for (const auto& s : m.rt_lora.names) w.write_str(s);
        w.write_vec_f32(m.rt_lora.scales);
        w.write_u32(static_cast<uint32_t>(m.rt_lora.phase_gates.size()));
        if (!m.rt_lora.phase_gates.empty()) {
            w.write_bytes(m.rt_lora.phase_gates.data(), m.rt_lora.phase_gates.size());
        }
        w.write_u32(static_cast<uint32_t>(m.rt_lora.hashes.size()));
        for (const auto& h : m.rt_lora.hashes) w.write_hash128(h);
        w.write_u32(static_cast<uint32_t>(m.rt_lora.content_hashes.size()));
        for (const auto& h : m.rt_lora.content_hashes) w.write_hash128(h);
        w.write_u32(static_cast<uint32_t>(m.rt_lora.slot_tables.size()));
        for (const auto& tbl : m.rt_lora.slot_tables) {
            detail::write_lora_slot_table(w, tbl);
        }
        // v2 3-LoRA extensions (Slot 0 OPSDC, Slot 1 Living Core, Slot 2 cold staging)
        w.write_u8(m.rt_lora.has_slot0);
        if (m.rt_lora.has_slot0) {
            w.write_str(m.rt_lora.slot0_name);
            w.write_f32(m.rt_lora.slot0_alpha);
            w.write_f32(m.rt_lora.slot0_base_scale);
            w.write_hash128(m.rt_lora.slot0_content_hash);
            w.write_u64(m.rt_lora.slot0_weights_arena_off);
            w.write_u64(m.rt_lora.slot0_weights_bytes);
            w.write_u64(m.rt_lora.slot0_slots_arena_off);
            w.write_u64(m.rt_lora.slot0_vram_bytes);
            detail::write_lora_slot_table(w, m.rt_lora.slot0_base_table);
            detail::write_lora_slot_table(w, m.rt_lora.slot0_table);
        }
        w.write_u8(m.rt_lora.has_slot1);
        if (m.rt_lora.has_slot1) {
            w.write_str(m.rt_lora.slot1_name);
            w.write_f32(m.rt_lora.slot1_scale);
            w.write_hash128(m.rt_lora.slot1_hash);
            w.write_u64(m.rt_lora.slot1_weights_arena_off);
            w.write_u64(m.rt_lora.slot1_weights_bytes);
            w.write_u64(m.rt_lora.slot1_slots_arena_off);
            w.write_u64(m.rt_lora.slot1_vram_bytes);
            detail::write_lora_slot_table(w, m.rt_lora.slot1_table);
        }
        w.write_u8(m.rt_lora.has_slot2_cold);
        if (m.rt_lora.has_slot2_cold) {
            w.write_u64(m.rt_lora.slot2_cold_weights_arena_off);
            w.write_u64(m.rt_lora.slot2_cold_weights_bytes);
            w.write_u64(m.rt_lora.slot2_cold_slots_arena_off);
        }
        w.write_u32(static_cast<uint32_t>(m.rt_lora.slot2_resident.size()));
        if (!m.rt_lora.slot2_resident.empty()) {
            w.write_bytes(m.rt_lora.slot2_resident.data(), m.rt_lora.slot2_resident.size());
        }
    }

    w.write_u32(static_cast<uint32_t>(m.moe_router_biases_host.size()));
    for (const auto& rv : m.moe_router_biases_host) w.write_vec_f32(rv);

    w.write_u8(m.moe.present);
    if (m.moe.present) {
        w.write_u8(m.moe.exl3_mode);
        w.write_u8(m.moe.full_vram_exl3);
        w.write_u8(m.moe.trunk_full_vram_exl3);
        w.write_u8(m.moe.has_ext_ws);
        w.write_u8(m.moe.has_x_rot);
        w.write_u8(m.moe.has_cold_scratch);
        w.write_i32(m.moe.num_layers);
        w.write_i32(m.moe.max_num_experts);
        w.write_i32(m.moe.max_ff_dim);
        w.write_i32(m.moe.exl3_max_m_slot);
        w.write_u64(m.moe.exl3_max_expert_bytes);
        w.write_u64(m.moe.exl3_max_pairs);
        w.write_u64(m.moe.exl3_ws_bytes);
        w.write_u64(m.moe.exl3_reclaimed_scratch_bytes);
        w.write_u64(m.moe.experts_rel_start);
        w.write_u64(m.moe.experts_rel_end);
        w.write_u64(m.moe.rel_expert_table);
        w.write_u64(m.moe.rel_x_rot);
        w.write_u64(m.moe.rel_a1_rot);
        w.write_u64(m.moe.rel_x_f16);
        w.write_u64(m.moe.rel_h1_f32);
        w.write_u64(m.moe.rel_a1_f16);
        w.write_u64(m.moe.rel_y_f32);
        w.write_u64(m.moe.rel_tok_idx);
        w.write_u64(m.moe.rel_tok_w);
        w.write_u64(m.moe.rel_ws);
        w.write_u64(m.moe.stats_vram_bytes);
        w.write_u64(m.moe.stats_ram_bytes);
        w.write_u64(m.moe.stats_nvme_bytes);
        w.write_i32(m.moe.stats_total_experts);
        w.write_i32(m.moe.stats_vram_slots);
        w.write_i32(m.moe.stats_ram_experts);
        w.write_u8(m.moe.pref_grouped);
        w.write_i32(m.moe.pref_wmma_mode);
        w.write_u8(m.moe.pref_fused_w1w2);
        w.write_u8(m.moe.pref_atomic_y);
        w.write_u8(m.moe.pref_nt);
        w.write_u8(m.moe.moe_twobucket);
        w.write_u8(m.moe.moe_2b_vara);
        w.write_u8(m.moe.moe_w2_red_10w);
        w.write_u8(m.moe.moe_w2_fused_sk);
        w.write_u8(m.moe.moe_w2_a1_lds);
        w.write_u8(m.moe.moe_w2_xpref);
        w.write_u8(m.moe.moe_w2_2n_m1);
        w.write_u8(m.moe.moe_w2_2n_mb);
        w.write_u32(static_cast<uint32_t>(m.moe.layers.size()));
        for (const auto& lm : m.moe.layers) {
            w.write_i32(lm.layer_idx);
            w.write_i32(lm.num_experts);
            w.write_i32(lm.ff_dim);
            w.write_i32(lm.num_vram_slots);
            w.write_u64(lm.exl3_w1_bits_mask);
            w.write_u64(lm.exl3_w2_bits_mask);
            w.write_vec_i32(lm.expert_to_slot);
            w.write_u32(static_cast<uint32_t>(lm.experts.size()));
            for (const auto& ex : lm.experts) {
                w.write_i32(ex.w1_bits);
                w.write_i32(ex.w2_bits);
                w.write_u64(ex.w1_trellis_bytes);
                w.write_u64(ex.w2_trellis_bytes);
                w.write_u64(ex.vram_bytes);
                w.write_u8(ex.in_vram);
                w.write_u64(ex.off_w1_t);
                w.write_u64(ex.off_w1_suh);
                w.write_u64(ex.off_w1_svh);
                w.write_u64(ex.off_w2_t);
                w.write_u64(ex.off_w2_suh);
                w.write_u64(ex.off_w2_svh);
            }
        }
    }

    w.write_u32(static_cast<uint32_t>(m.spans.size()));
    for (const auto& sp : m.spans) {
        w.write_u64(sp.arena_off);
        w.write_u64(sp.size_bytes);
    }
    return w.buf;
}

inline bool deserialize_engine_meta(const uint8_t* data, size_t len, MslotEngineMeta& m) {
    m = {};
    MetaReader r(data, len);
    uint32_t ver = 0;
    if (!r.read_u32(ver) || ver != kMslotFormatVersion) return false;
    if (!r.read_u64(m.weights_end_off) ||
        !r.read_u64(m.moe_vram_off) ||
        !r.read_u64(m.moe_vram_rem) ||
        !r.read_u64(m.arena_capacity) ||
        !r.read_u64(m.arena_used_end) ||
        !r.read_u8(m.has_exl3_backbone) ||
        !r.read_u8(m.has_lora) ||
        !r.read_u8(m.use_q4_trunk) ||
        !r.read_u8(m.use_q4_lm_head) ||
        !r.read_hash128(m.folded_lora_fp_hash) ||
        !r.read_u64(m.q4_trunk_matrices) ||
        !r.read_u64(m.q4_trunk_vram_bytes) ||
        !r.read_u64(m.q4_trunk_mxfp8_equiv_bytes) ||
        !r.read_i32(m.num_indexer_layers) ||
        !r.read_vec_i32(m.blk_indexer_ordinal, 4096u) ||
        !r.read_vec_i32(m.cfg_moe_num_experts_per_layer, 4096u) ||
        !r.read_vec_i32(m.cfg_moe_expert_hidden_dims, 4096u) ||
        !r.read_ptr(m.d_final_read_logit) ||
        !r.read_ptr(m.d_final_norm_w) ||
        !detail::read_matrix(r, m.w_output)) {
        return false;
    }

    uint32_t n_blocks = 0;
    if (!r.read_u32(n_blocks) || n_blocks > 4096u) return false;
    m.blocks.resize(n_blocks);
    for (uint32_t i = 0; i < n_blocks; ++i) {
        auto& b = m.blocks[i];
        if (!detail::read_conn(r, b.attn_conn) ||
            !detail::read_matrix(r, b.gdp_wqkv) ||
            !detail::read_matrix(r, b.gdp_wq) ||
            !detail::read_matrix(r, b.gdp_wk) ||
            !detail::read_matrix(r, b.gdp_wv) ||
            !detail::read_matrix(r, b.gdp_wo_gate) ||
            !detail::read_matrix(r, b.gdp_w_decay) ||
            !detail::read_matrix(r, b.gdp_w_beta) ||
            !detail::read_matrix(r, b.gdp_wo) ||
            !r.read_ptr(b.gdp_conv_w) ||
            !r.read_ptr(b.gdp_a_log) ||
            !r.read_ptr(b.gdp_dt_bias) ||
            !r.read_ptr(b.gdp_o_norm) ||
            !detail::read_matrix(r, b.dsa_wq) ||
            !detail::read_matrix(r, b.dsa_wk) ||
            !detail::read_matrix(r, b.dsa_wv) ||
            !detail::read_matrix(r, b.dsa_wo) ||
            !r.read_ptr(b.idx_q_in_norm_w) ||
            !r.read_ptr(b.idx_q_in_norm_b) ||
            !detail::read_matrix(r, b.idx_wq_b) ||
            !detail::read_matrix(r, b.idx_wk) ||
            !detail::read_matrix(r, b.idx_weights_proj) ||
            !r.read_ptr(b.idx_k_norm_w) ||
            !r.read_ptr(b.idx_k_norm_b) ||
            !detail::read_conn(r, b.ffn_conn) ||
            !detail::read_matrix(r, b.dense_w1) ||
            !detail::read_matrix(r, b.dense_w2) ||
            !r.read_ptr(b.shortcut_read_logit) ||
            !r.read_ptr(b.shortcut_norm_w) ||
            !r.read_i32(b.num_experts) ||
            !detail::read_matrix(r, b.gate) ||
            !r.read_ptr(b.router_biases) ||
            !detail::read_matrix(r, b.routed_down) ||
            !r.read_ptr(b.routed_norm) ||
            !detail::read_matrix(r, b.routed_up) ||
            !detail::read_matrix(r, b.shexp_w1) ||
            !detail::read_matrix(r, b.shexp_w2) ||
            !r.read_i32(b.lora_slot_gdp_wq) ||
            !r.read_i32(b.lora_slot_gdp_wk) ||
            !r.read_i32(b.lora_slot_gdp_wv) ||
            !r.read_i32(b.lora_slot_gdp_wo_gate) ||
            !r.read_i32(b.lora_slot_gdp_wo) ||
            !r.read_i32(b.lora_slot_dsa_wq) ||
            !r.read_i32(b.lora_slot_dsa_wk) ||
            !r.read_i32(b.lora_slot_dsa_wv) ||
            !r.read_i32(b.lora_slot_dsa_wo) ||
            !r.read_i32(b.lora_slot_idx_wq_b) ||
            !r.read_i32(b.lora_slot_idx_wk) ||
            !r.read_i32(b.lora_slot_dense_w1) ||
            !r.read_i32(b.lora_slot_dense_w2) ||
            !r.read_i32(b.lora_slot_shexp_w1) ||
            !r.read_i32(b.lora_slot_shexp_w2) ||
            !r.read_i32(b.lora_slot_routed_down) ||
            !r.read_i32(b.lora_slot_routed_up)) {
            return false;
        }
    }

    if (!r.read_u8(m.mtp.loaded) ||
        !r.read_u8(m.mtp.is_moe) ||
        !r.read_u8(m.mtp.has_shortcut) ||
        !r.read_u8(m.mtp.has_moe_experts) ||
        !r.read_ptr(m.mtp.norm_e) ||
        !r.read_ptr(m.mtp.norm_h) ||
        !detail::read_matrix(r, m.mtp.mtp_linear) ||
        !r.read_ptr(m.mtp.norm) ||
        !r.read_ptr(m.mtp.attn_norm) ||
        !detail::read_matrix(r, m.mtp.wq) ||
        !detail::read_matrix(r, m.mtp.wk) ||
        !detail::read_matrix(r, m.mtp.wv) ||
        !detail::read_matrix(r, m.mtp.wo) ||
        !r.read_ptr(m.mtp.idx_q_in_norm_w) ||
        !r.read_ptr(m.mtp.idx_q_in_norm_b) ||
        !detail::read_matrix(r, m.mtp.idx_wq_b) ||
        !detail::read_matrix(r, m.mtp.idx_wk) ||
        !detail::read_matrix(r, m.mtp.idx_weights_proj) ||
        !r.read_ptr(m.mtp.idx_k_norm_w) ||
        !r.read_ptr(m.mtp.idx_k_norm_b) ||
        !r.read_ptr(m.mtp.ffn_norm) ||
        !r.read_ptr(m.mtp.shortcut_norm) ||
        !r.read_i32(m.mtp.num_experts) ||
        !detail::read_matrix(r, m.mtp.gate) ||
        !r.read_ptr(m.mtp.router_biases) ||
        !detail::read_matrix(r, m.mtp.routed_down) ||
        !r.read_ptr(m.mtp.routed_norm) ||
        !detail::read_matrix(r, m.mtp.routed_up) ||
        !detail::read_matrix(r, m.mtp.shexp_w1) ||
        !detail::read_matrix(r, m.mtp.shexp_w2) ||
        !detail::read_matrix(r, m.mtp.dense_w1) ||
        !detail::read_matrix(r, m.mtp.dense_w2)) {
        return false;
    }

    if (!r.read_u8(m.rt_lora.present)) return false;
    if (m.rt_lora.present) {
        uint32_t n_names = 0, n_gates = 0, n_hashes = 0, n_chashes = 0, n_tables = 0;
        if (!r.read_i32(m.rt_lora.num_slots) ||
            !r.read_i32(m.rt_lora.max_rank) ||
            !r.read_i32(m.rt_lora.row_think_cap) ||
            !r.read_u64(m.rt_lora.arena_start_off) ||
            !r.read_u64(m.rt_lora.weights_arena_off) ||
            !r.read_u64(m.rt_lora.weights_bytes) ||
            !r.read_u64(m.rt_lora.active_slots_arena_off) ||
            !r.read_u64(m.rt_lora.tmp_arena_off) ||
            !r.read_u64(m.rt_lora.think_flags_arena_off) ||
            !r.read_u64(m.rt_lora.total_vram_bytes) ||
            !r.read_u32(n_names) || n_names > 256u) {
            return false;
        }
        m.rt_lora.names.resize(n_names);
        for (uint32_t i = 0; i < n_names; ++i) {
            if (!r.read_str(m.rt_lora.names[i], 1024u)) return false;
        }
        if (!r.read_vec_f32(m.rt_lora.scales, 257u)) return false;
        if (!r.read_u32(n_gates) || n_gates > 256u) return false;
        m.rt_lora.phase_gates.resize(n_gates);
        if (!r.read_bytes(m.rt_lora.phase_gates.data(), n_gates)) return false;
        if (!r.read_u32(n_hashes) || n_hashes > 257u) return false;
        m.rt_lora.hashes.resize(n_hashes);
        for (uint32_t i = 0; i < n_hashes; ++i) {
            if (!r.read_hash128(m.rt_lora.hashes[i])) return false;
        }
        if (!r.read_u32(n_chashes) || n_chashes > 257u) return false;
        m.rt_lora.content_hashes.resize(n_chashes);
        for (uint32_t i = 0; i < n_chashes; ++i) {
            if (!r.read_hash128(m.rt_lora.content_hashes[i])) return false;
        }
        if (!r.read_u32(n_tables) || n_tables > 257u) return false;
        m.rt_lora.slot_tables.resize(n_tables);
        for (uint32_t t = 0; t < n_tables; ++t) {
            if (!detail::read_lora_slot_table(r, m.rt_lora.slot_tables[t])) {
                return false;
            }
        }
        if (!r.read_u8(m.rt_lora.has_slot0) || m.rt_lora.has_slot0 > 1u) return false;
        if (m.rt_lora.has_slot0) {
            if (!r.read_str(m.rt_lora.slot0_name, 1024u) ||
                !r.read_f32(m.rt_lora.slot0_alpha) ||
                !r.read_f32(m.rt_lora.slot0_base_scale) ||
                !r.read_hash128(m.rt_lora.slot0_content_hash) ||
                !r.read_u64(m.rt_lora.slot0_weights_arena_off) ||
                !r.read_u64(m.rt_lora.slot0_weights_bytes) ||
                !r.read_u64(m.rt_lora.slot0_slots_arena_off) ||
                !r.read_u64(m.rt_lora.slot0_vram_bytes) ||
                !detail::read_lora_slot_table(r, m.rt_lora.slot0_base_table) ||
                !detail::read_lora_slot_table(r, m.rt_lora.slot0_table)) {
                return false;
            }
        }
        if (!r.read_u8(m.rt_lora.has_slot1) || m.rt_lora.has_slot1 > 1u) return false;
        if (m.rt_lora.has_slot1) {
            if (!r.read_str(m.rt_lora.slot1_name, 1024u) ||
                !r.read_f32(m.rt_lora.slot1_scale) ||
                !r.read_hash128(m.rt_lora.slot1_hash) ||
                !r.read_u64(m.rt_lora.slot1_weights_arena_off) ||
                !r.read_u64(m.rt_lora.slot1_weights_bytes) ||
                !r.read_u64(m.rt_lora.slot1_slots_arena_off) ||
                !r.read_u64(m.rt_lora.slot1_vram_bytes) ||
                !detail::read_lora_slot_table(r, m.rt_lora.slot1_table)) {
                return false;
            }
        }
        if (!r.read_u8(m.rt_lora.has_slot2_cold) || m.rt_lora.has_slot2_cold > 1u) return false;
        if (m.rt_lora.has_slot2_cold) {
            if (!r.read_u64(m.rt_lora.slot2_cold_weights_arena_off) ||
                !r.read_u64(m.rt_lora.slot2_cold_weights_bytes) ||
                !r.read_u64(m.rt_lora.slot2_cold_slots_arena_off)) {
                return false;
            }
        }
        uint32_t n_res = 0;
        if (!r.read_u32(n_res) || n_res > 257u) return false;
        m.rt_lora.slot2_resident.resize(n_res);
        if (n_res > 0 && !r.read_bytes(m.rt_lora.slot2_resident.data(), n_res)) return false;
    }

    uint32_t n_bias_layers = 0;
    if (!r.read_u32(n_bias_layers) || n_bias_layers > 4096u) return false;
    m.moe_router_biases_host.resize(n_bias_layers);
    for (uint32_t i = 0; i < n_bias_layers; ++i) {
        if (!r.read_vec_f32(m.moe_router_biases_host[i], 16384u)) return false;
    }

    if (!r.read_u8(m.moe.present)) return false;
    if (m.moe.present) {
        uint32_t n_layers = 0;
        if (!r.read_u8(m.moe.exl3_mode) ||
            !r.read_u8(m.moe.full_vram_exl3) ||
            !r.read_u8(m.moe.trunk_full_vram_exl3) ||
            !r.read_u8(m.moe.has_ext_ws) ||
            !r.read_u8(m.moe.has_x_rot) ||
            !r.read_u8(m.moe.has_cold_scratch) ||
            !r.read_i32(m.moe.num_layers) ||
            !r.read_i32(m.moe.max_num_experts) ||
            !r.read_i32(m.moe.max_ff_dim) ||
            !r.read_i32(m.moe.exl3_max_m_slot) ||
            !r.read_u64(m.moe.exl3_max_expert_bytes) ||
            !r.read_u64(m.moe.exl3_max_pairs) ||
            !r.read_u64(m.moe.exl3_ws_bytes) ||
            !r.read_u64(m.moe.exl3_reclaimed_scratch_bytes) ||
            !r.read_u64(m.moe.experts_rel_start) ||
            !r.read_u64(m.moe.experts_rel_end) ||
            !r.read_u64(m.moe.rel_expert_table) ||
            !r.read_u64(m.moe.rel_x_rot) ||
            !r.read_u64(m.moe.rel_a1_rot) ||
            !r.read_u64(m.moe.rel_x_f16) ||
            !r.read_u64(m.moe.rel_h1_f32) ||
            !r.read_u64(m.moe.rel_a1_f16) ||
            !r.read_u64(m.moe.rel_y_f32) ||
            !r.read_u64(m.moe.rel_tok_idx) ||
            !r.read_u64(m.moe.rel_tok_w) ||
            !r.read_u64(m.moe.rel_ws) ||
            !r.read_u64(m.moe.stats_vram_bytes) ||
            !r.read_u64(m.moe.stats_ram_bytes) ||
            !r.read_u64(m.moe.stats_nvme_bytes) ||
            !r.read_i32(m.moe.stats_total_experts) ||
            !r.read_i32(m.moe.stats_vram_slots) ||
            !r.read_i32(m.moe.stats_ram_experts) ||
            !r.read_u8(m.moe.pref_grouped) ||
            !r.read_i32(m.moe.pref_wmma_mode) ||
            !r.read_u8(m.moe.pref_fused_w1w2) ||
            !r.read_u8(m.moe.pref_atomic_y) ||
            !r.read_u8(m.moe.pref_nt) ||
            !r.read_u8(m.moe.moe_twobucket) ||
            !r.read_u8(m.moe.moe_2b_vara) ||
            !r.read_u8(m.moe.moe_w2_red_10w) ||
            !r.read_u8(m.moe.moe_w2_fused_sk) ||
            !r.read_u8(m.moe.moe_w2_a1_lds) ||
            !r.read_u8(m.moe.moe_w2_xpref) ||
            !r.read_u8(m.moe.moe_w2_2n_m1) ||
            !r.read_u8(m.moe.moe_w2_2n_mb) ||
            !r.read_u32(n_layers) || n_layers > 4096u ||
            m.moe.num_layers < 0 || static_cast<uint32_t>(m.moe.num_layers) != n_layers) {
            return false;
        }
        m.moe.layers.resize(n_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto& lm = m.moe.layers[l];
            uint32_t n_exp = 0;
            if (!r.read_i32(lm.layer_idx) ||
                !r.read_i32(lm.num_experts) ||
                !r.read_i32(lm.ff_dim) ||
                !r.read_i32(lm.num_vram_slots) ||
                !r.read_u64(lm.exl3_w1_bits_mask) ||
                !r.read_u64(lm.exl3_w2_bits_mask) ||
                !r.read_vec_i32(lm.expert_to_slot, 16384u) ||
                !r.read_u32(n_exp) || n_exp > 16384u ||
                lm.num_experts < 0 || static_cast<uint32_t>(lm.num_experts) != n_exp) {
                return false;
            }
            lm.experts.resize(n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) {
                auto& ex = lm.experts[e];
                if (!r.read_i32(ex.w1_bits) ||
                    !r.read_i32(ex.w2_bits) ||
                    !r.read_u64(ex.w1_trellis_bytes) ||
                    !r.read_u64(ex.w2_trellis_bytes) ||
                    !r.read_u64(ex.vram_bytes) ||
                    !r.read_u8(ex.in_vram) ||
                    !r.read_u64(ex.off_w1_t) ||
                    !r.read_u64(ex.off_w1_suh) ||
                    !r.read_u64(ex.off_w1_svh) ||
                    !r.read_u64(ex.off_w2_t) ||
                    !r.read_u64(ex.off_w2_suh) ||
                    !r.read_u64(ex.off_w2_svh)) {
                    return false;
                }
            }
        }
    }

    uint32_t n_spans = 0;
    if (!r.read_u32(n_spans) || n_spans > 64u) return false;
    m.spans.resize(n_spans);
    for (uint32_t i = 0; i < n_spans; ++i) {
        if (!r.read_u64(m.spans[i].arena_off) || !r.read_u64(m.spans[i].size_bytes)) return false;
    }
    return r.remaining() == 0;
}

// ============================================================================
// Deterministic Fingerprint & Path Resolution
// ============================================================================

struct ManifestFileEntry {
    std::string rel_path;
    uint64_t size_bytes = 0;
    int64_t  mtime_ns = 0;
    bool     has_header_hash = false;
    Hash256  header_hash{};
};

struct MslotFingerprintInputs {
    std::string model_dir;
    std::vector<ManifestFileEntry> model_manifest;
    std::string lora_dir;
    float       lora_scale = 1.0f;
    std::vector<ManifestFileEntry> lora_manifest;
    std::string hot_file;
    bool        hot_file_exists = false;
    Hash256     hot_file_hash{};

    std::string gpu_arch;
    std::string gpu_name;
    int32_t     gpu_cc = 0;

    uint64_t    arena_capacity_bytes = 0;
    int32_t     vram_arena_mib = 0;
    int32_t     max_seq_len = 0;
    std::string kv_cache_mode;
    int32_t     backbone_quant = 0;
    bool        quantize_gdp_fp8 = true;
    bool        quantize_lm_head_fp8 = true;
    bool        q4_trunk = false;
    bool        use_q4_lm_head = false;
    bool        enable_mtp = true;
    bool        enable_spec_verify = true;
    int32_t     mtp_draft_k = 0;
    int32_t     verify_k_max = 0;
    int32_t     gdp_ring_slots = 1;
    int32_t     prefill_chunk = 0;
    int32_t     moe_super_batch = 0;
    bool        dsa_kv_host = false;
    bool        idx_int4 = false;
    bool        dsa_idx_host = false;
    bool        statetier_int8 = false;
    bool        dsa_idx_bf16_fused = true;
    float       moe_ram_gib = 0.0f;
    std::string runtime_lora_spec;
    float       runtime_lora_scale = 1.0f;
    bool        checkpoint_has_exl3 = false;
    int32_t     draft_sl_n = 0;
    bool        lm_screen_enabled = false;
    bool        mtp_nanospec_enabled = false;
    uint32_t    exl3_expert_dev_bytes = 0;
    uint32_t    runtime_lora_desc_bytes = 0;

    // Model geometry sanity fields
    int32_t dim = 0;
    int32_t num_blocks = 0;
    int32_t vocab_size = 0;
    int32_t num_moe_layers = 0;
    int32_t num_gdp_layers = 0;
    int32_t num_dsa_layers = 0;
    int32_t moe_num_experts = 0;
    int32_t moe_expert_hidden_dim = 0;
    int32_t moe_latent_dim = 0;
    int32_t moe_top_k = 0;

    // Sorted (KEY, VALUE) pairs for layout-affecting NEFON_EXL3_* / NEFON_NEMOCHONK_* env flags
    std::vector<std::pair<std::string, std::string>> env_flags;
};

namespace detail {

inline bool ends_with_ci(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    if (s.size() < n) return false;
    return s.compare(s.size() - n, n, suffix) == 0;
}

inline int64_t file_mtime_ns(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    const auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
}

inline bool hash_file_blake3(const std::filesystem::path& p, Hash256& out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    b3::Hasher h;
    std::vector<uint8_t> chunk(1u << 20);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        h.update(chunk.data(), static_cast<size_t>(got));
    }
    out = h.finalize();
    return true;
}

inline bool mslot_ignore_mtime() noexcept {
    const char* v = hf::env::get("NEFON_MSLOT_IGNORE_MTIME");
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "yes") == 0;
}

inline bool hash_file_header_blake3(const std::filesystem::path& p, uint64_t size_bytes, Hash256& out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    b3::Hasher h;
    constexpr uint64_t kMaxMetaHashBytes = 16ULL << 20;
    constexpr uint64_t kMaxStHeaderBytes = 128ULL << 20;
    uint64_t to_read = std::min<uint64_t>(size_bytes, kMaxMetaHashBytes);
    if (ends_with_ci(p.filename().string(), ".safetensors") && size_bytes >= 8) {
        uint64_t hdr_len = 0;
        ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (ifs.gcount() != 8) return false;
        h.update(&hdr_len, 8);
        if (hdr_len > kMaxStHeaderBytes || hdr_len > size_bytes - 8) return false;
        to_read = hdr_len;
    }
    std::vector<uint8_t> chunk(1u << 16);
    uint64_t remaining = to_read;
    while (remaining > 0 && ifs) {
        const size_t req = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(req));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        h.update(chunk.data(), static_cast<size_t>(got));
        remaining -= static_cast<uint64_t>(got);
    }
    if (remaining != 0) return false;
    out = h.finalize();
    return true;
}

inline void append_manifest_entry(
    const std::filesystem::path& base,
    const std::filesystem::path& p,
    std::vector<ManifestFileEntry>& out)
{
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return;
    const uint64_t sz = static_cast<uint64_t>(std::filesystem::file_size(p, ec));
    if (ec) return;
    std::error_code rec;
    auto rel = std::filesystem::relative(p, base, rec);
    std::string rel_s = rec ? p.filename().string() : rel.generic_string();
    ManifestFileEntry entry;
    entry.rel_path = std::move(rel_s);
    entry.size_bytes = sz;
    if (mslot_ignore_mtime()) {
        entry.mtime_ns = 0;
        entry.has_header_hash = hash_file_header_blake3(p, sz, entry.header_hash);
    } else {
        entry.mtime_ns = file_mtime_ns(p);
    }
    out.push_back(std::move(entry));
}

} // namespace detail

inline std::vector<ManifestFileEntry> collect_model_manifest(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::vector<ManifestFileEntry> out;
    if (model_dir.empty()) return out;
    const fs::path mdir(model_dir);
    std::error_code ec;
    if (!fs::is_directory(mdir, ec) || ec) return out;

    static constexpr const char* kMetaFiles[] = {
        "config.json",
        "params.json",
        "model.safetensors.index.json",
        "exl3_manifest.json",
        "exl3_v5_summary.json",
        "tekken.json",
        "vocab_trim_map.json",
    };
    for (const char* name : kMetaFiles) {
        detail::append_manifest_entry(mdir, mdir / name, out);
    }
    for (const auto& ent : fs::directory_iterator(mdir, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec) || ec) continue;
        const std::string fn = ent.path().filename().string();
        if (detail::ends_with_ci(fn, ".safetensors")) {
            detail::append_manifest_entry(mdir, ent.path(), out);
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.rel_path < b.rel_path;
    });
    return out;
}

inline std::vector<ManifestFileEntry> collect_lora_manifest(const std::string& lora_spec) {
    namespace fs = std::filesystem;
    std::vector<ManifestFileEntry> out;
    if (lora_spec.empty()) return out;
    // Parse comma-separated dir[:scale] without breaking Windows drive letters (e.g. C:\...).
    size_t start = 0;
    while (start <= lora_spec.size()) {
        const size_t comma = lora_spec.find(',', start);
        std::string item = lora_spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
            const size_t colon = item.rfind(':');
            if (colon != std::string::npos && colon > 1) {
                std::error_code ec;
                if (!fs::exists(item, ec)) {
                    item = item.substr(0, colon);
                }
            }
            std::error_code ec;
            const fs::path p(item);
            if (fs::is_directory(p, ec) && !ec) {
                for (const auto& ent : fs::directory_iterator(p, ec)) {
                    if (ec) break;
                    detail::append_manifest_entry(p, ent.path(), out);
                }
            } else if (fs::is_regular_file(p, ec) && !ec) {
                detail::append_manifest_entry(p.parent_path(), p, out);
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a.rel_path != b.rel_path) return a.rel_path < b.rel_path;
        return a.size_bytes < b.size_bytes;
    });
    return out;
}

inline Hash256 compute_mslot_fingerprint(const MslotFingerprintInputs& in) {
    MetaWriter w;
    w.buf.reserve(4096);
    w.write_u64(kMslotMagic);
    w.write_u32(kMslotFormatVersion);
    w.write_u32(static_cast<uint32_t>(sizeof(void*)));
    w.write_u32(kMslotEndianTag);

    const bool ignore_mtime = detail::mslot_ignore_mtime();
    w.write_u32(static_cast<uint32_t>(in.model_manifest.size()));
    for (const auto& f : in.model_manifest) {
        w.write_str(f.rel_path);
        w.write_u64(f.size_bytes);
        w.write_u64(ignore_mtime ? 0ULL : static_cast<uint64_t>(f.mtime_ns));
        if (ignore_mtime) {
            w.write_u8(f.has_header_hash ? 1u : 0u);
            if (f.has_header_hash) w.write_bytes(f.header_hash.data(), f.header_hash.size());
        }
    }
    w.write_str(in.lora_dir);
    w.write_f32(in.lora_scale == 0.0f ? 0.0f : in.lora_scale);
    w.write_u32(static_cast<uint32_t>(in.lora_manifest.size()));
    for (const auto& f : in.lora_manifest) {
        w.write_str(f.rel_path);
        w.write_u64(f.size_bytes);
        w.write_u64(ignore_mtime ? 0ULL : static_cast<uint64_t>(f.mtime_ns));
        if (ignore_mtime) {
            w.write_u8(f.has_header_hash ? 1u : 0u);
            if (f.has_header_hash) w.write_bytes(f.header_hash.data(), f.header_hash.size());
        }
    }
    w.write_str(in.hot_file);
    w.write_u8(in.hot_file_exists ? 1u : 0u);
    if (in.hot_file_exists) w.write_bytes(in.hot_file_hash.data(), in.hot_file_hash.size());

    w.write_str(in.gpu_arch);
    w.write_str(in.gpu_name);
    w.write_i32(in.gpu_cc);

    w.write_u64(in.arena_capacity_bytes);
    w.write_i32(in.vram_arena_mib);
    w.write_i32(in.max_seq_len);
    w.write_str(in.kv_cache_mode);
    w.write_i32(in.backbone_quant);
    w.write_u8(in.quantize_gdp_fp8 ? 1u : 0u);
    w.write_u8(in.quantize_lm_head_fp8 ? 1u : 0u);
    w.write_u8(in.q4_trunk ? 1u : 0u);
    w.write_u8(in.use_q4_lm_head ? 1u : 0u);
    w.write_u8(in.enable_mtp ? 1u : 0u);
    w.write_u8(in.enable_spec_verify ? 1u : 0u);
    w.write_i32(in.mtp_draft_k);
    w.write_i32(in.verify_k_max);
    w.write_i32(in.gdp_ring_slots);
    w.write_i32(in.prefill_chunk);
    w.write_i32(in.moe_super_batch);
    w.write_u8(in.dsa_kv_host ? 1u : 0u);
    w.write_u8(in.idx_int4 ? 1u : 0u);
    w.write_u8(in.dsa_idx_host ? 1u : 0u);
    w.write_u8(in.statetier_int8 ? 1u : 0u);
    w.write_u8(in.dsa_idx_bf16_fused ? 1u : 0u);
    w.write_f32(in.moe_ram_gib == 0.0f ? 0.0f : in.moe_ram_gib);
    w.write_str(in.runtime_lora_spec);
    w.write_f32(in.runtime_lora_scale == 0.0f ? 0.0f : in.runtime_lora_scale);
    w.write_u8(in.checkpoint_has_exl3 ? 1u : 0u);
    w.write_i32(in.draft_sl_n);
    w.write_u8(in.lm_screen_enabled ? 1u : 0u);
    w.write_u8(in.mtp_nanospec_enabled ? 1u : 0u);
    w.write_u32(in.exl3_expert_dev_bytes);
    w.write_u32(in.runtime_lora_desc_bytes);

    w.write_i32(in.dim);
    w.write_i32(in.num_blocks);
    w.write_i32(in.vocab_size);
    w.write_i32(in.num_moe_layers);
    w.write_i32(in.num_gdp_layers);
    w.write_i32(in.num_dsa_layers);
    w.write_i32(in.moe_num_experts);
    w.write_i32(in.moe_expert_hidden_dim);
    w.write_i32(in.moe_latent_dim);
    w.write_i32(in.moe_top_k);

    auto env_sorted = in.env_flags;
    std::sort(env_sorted.begin(), env_sorted.end());
    w.write_u32(static_cast<uint32_t>(env_sorted.size()));
    for (const auto& [k, v] : env_sorted) {
        w.write_str(k);
        w.write_str(v);
    }
    return blake3_256(w.buf.data(), w.buf.size());
}

inline std::string resolve_mslot_path(const std::string& raw_path, const Hash256& fp) {
    if (raw_path.empty()) return {};
    const char back = raw_path.back();
    const bool ends_sep = (back == '/' || back == '\\');
    const std::filesystem::path p(raw_path);
    const std::string ext = p.extension().string();
    const bool has_mslot_ext = (ext == ".mslot" || ext == ".MSLOT");
    std::error_code ec;
    const bool exists = std::filesystem::exists(p, ec) && !ec;
    const bool is_existing_dir = exists && std::filesystem::is_directory(p, ec) && !ec;
    // Match start_megaslot.ps1: treat non-existent paths without a .mslot extension as
    // directories so first-boot `--mslot-cache /path/to/dir` does not collide with a file.
    const bool is_dir = ends_sep || is_existing_dir || (!exists && !has_mslot_ext);
    if (is_dir) {
        const std::string fname = "megaslot_" + hex16(fp) + ".mslot";
        return (p / fname).string();
    }
    return raw_path;
}

inline int clamp_staging_mib(int requested_mib, uint64_t avail_host_ram_bytes = 0) noexcept {
    int mib = std::clamp(requested_mib, kMslotMinStagingMiB, kMslotMaxStagingMiB);
    if (avail_host_ram_bytes > 0) {
        const uint64_t ram_cap_mib = avail_host_ram_bytes / (8ULL << 20);
        const int cap = static_cast<int>(std::clamp<uint64_t>(
            ram_cap_mib, uint64_t(kMslotMinStagingMiB), uint64_t(kMslotMaxStagingMiB)));
        mib = std::min(mib, cap);
    }
    // Keep even MiB so each of the 2 double-buffers is an exact integer MiB.
    mib &= ~1;
    return std::max(kMslotMinStagingMiB, mib);
}

// ============================================================================
// Portable POSIX / Win32 Low-Level File I/O Helpers (Zero fork/system/popen)
// ============================================================================

namespace os_io {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline unsigned long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(::_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

inline int open_read(const std::string& path) noexcept {
#if defined(_WIN32)
    return ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd;
#endif
}

inline int open_write_new(const std::string& path) noexcept {
#if defined(_WIN32)
    return ::_open(path.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
}

inline void close_fd(int fd) noexcept {
    if (fd < 0) return;
#if defined(_WIN32)
    (void)::_close(fd);
#else
    (void)::close(fd);
#endif
}

inline void unlink_path(const std::string& path) noexcept {
    if (path.empty()) return;
#if defined(_WIN32)
    (void)::_unlink(path.c_str());
#else
    (void)::unlink(path.c_str());
#endif
}

inline bool file_size_fd(int fd, uint64_t& out_size) noexcept {
#if defined(_WIN32)
    struct _stat64 st{};
    if (::_fstat64(fd, &st) != 0 || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
#else
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
#endif
}

inline void advise_sequential(int fd, uint64_t size_bytes) noexcept {
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(size_bytes), POSIX_FADV_SEQUENTIAL);
#if defined(POSIX_FADV_WILLNEED)
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(size_bytes), POSIX_FADV_WILLNEED);
#endif
#else
    (void)fd;
    (void)size_bytes;
#endif
}

inline bool pread_all(int fd, void* dst, size_t nbytes, uint64_t off) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
#if defined(_WIN32)
        if (::_lseeki64(fd, static_cast<__int64>(off + done), SEEK_SET) < 0) return false;
        const unsigned req = static_cast<unsigned>(std::min<size_t>(nbytes - done, 1u << 30));
        const int n = ::_read(fd, p + done, req);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
#else
        const size_t req = std::min<size_t>(nbytes - done, 1u << 30);
        const ssize_t n = ::pread(fd, p + done, req, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
#endif
    }
    return true;
}

inline bool pwrite_all(int fd, const void* src, size_t nbytes, uint64_t off) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
#if defined(_WIN32)
        if (::_lseeki64(fd, static_cast<__int64>(off + done), SEEK_SET) < 0) return false;
        const unsigned req = static_cast<unsigned>(std::min<size_t>(nbytes - done, 1u << 30));
        const int n = ::_write(fd, p + done, req);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
#else
        const size_t req = std::min<size_t>(nbytes - done, 1u << 30);
        const ssize_t n = ::pwrite(fd, p + done, req, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
#endif
    }
    return true;
}

inline bool fsync_fd(int fd) noexcept {
#if defined(_WIN32)
    return ::_commit(fd) == 0;
#else
    return ::fsync(fd) == 0;
#endif
}

inline bool atomic_rename(const std::string& tmp_path, const std::string& final_path) noexcept {
#if defined(_WIN32)
    return ::MoveFileExA(tmp_path.c_str(), final_path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) return false;
    const std::filesystem::path parent = std::filesystem::path(final_path).parent_path();
    const int dfd = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
    return true;
#endif
}

} // namespace os_io

// ============================================================================
// Validation + Overlapped Double-Buffered Disk <-> Pinned <-> GPU I/O
// ============================================================================

struct MslotOpenResult {
    MslotStatus status = MslotStatus::MissNotFound;
    std::string reason;
    int fd = -1;
    uint64_t file_bytes = 0;
    MslotHeader header{};
    MslotEngineMeta meta{};

    MslotOpenResult() = default;
    ~MslotOpenResult() { close(); }
    MslotOpenResult(const MslotOpenResult&) = delete;
    MslotOpenResult& operator=(const MslotOpenResult&) = delete;
    MslotOpenResult(MslotOpenResult&& o) noexcept
        : status(o.status), reason(std::move(o.reason)), fd(o.fd),
          file_bytes(o.file_bytes), header(o.header), meta(std::move(o.meta)) {
        o.fd = -1;
    }
    MslotOpenResult& operator=(MslotOpenResult&& o) noexcept {
        if (this != &o) {
            close();
            status = o.status;
            reason = std::move(o.reason);
            fd = o.fd;
            file_bytes = o.file_bytes;
            header = o.header;
            meta = std::move(o.meta);
            o.fd = -1;
        }
        return *this;
    }

    void close() noexcept {
        if (fd >= 0) {
            os_io::close_fd(fd);
            fd = -1;
        }
    }
};

inline bool validate_spans(
    const std::vector<MslotSpan>& spans,
    uint64_t arena_capacity,
    uint64_t expected_payload_bytes,
    std::string& reason_out)
{
    uint64_t sum = 0;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.arena_off > arena_capacity || sp.size_bytes > arena_capacity - sp.arena_off) {
            reason_out = "span_exceeds_arena_capacity";
            return false;
        }
        if (sp.size_bytes > std::numeric_limits<uint64_t>::max() - sum) {
            reason_out = "span_sum_overflow";
            return false;
        }
        sum += sp.size_bytes;
        if (sp.size_bytes > 0) {
            ranges.emplace_back(sp.arena_off, sp.arena_off + sp.size_bytes);
        }
    }
    if (sum != expected_payload_bytes) {
        reason_out = "span_sum_ne_payload_bytes";
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            reason_out = "overlapping_spans";
            return false;
        }
    }
    return true;
}

inline MslotOpenResult open_and_validate_mslot(
    const std::string& path,
    const Hash256& expected_fp,
    uint64_t expected_arena_capacity)
{
    MslotOpenResult res;
    if (path.empty()) {
        res.status = MslotStatus::MissNotFound;
        res.reason = "empty_path";
        return res;
    }
    const int fd = os_io::open_read(path);
    if (fd < 0) {
        res.status = MslotStatus::MissNotFound;
        res.reason = (errno == ENOENT) ? "not_found" : ("open_failed_errno_" + std::to_string(errno));
        return res;
    }
    res.fd = fd;

    if (!os_io::file_size_fd(fd, res.file_bytes)) {
        res.status = MslotStatus::IoError;
        res.reason = "fstat_failed";
        res.close();
        return res;
    }
    if (res.file_bytes < sizeof(MslotHeader)) {
        res.status = MslotStatus::SizeMismatch;
        res.reason = "truncated_header";
        res.close();
        return res;
    }
    if (!os_io::pread_all(fd, &res.header, sizeof(MslotHeader), 0)) {
        res.status = MslotStatus::IoError;
        res.reason = "header_read_failed";
        res.close();
        return res;
    }
    const auto& h = res.header;
    if (h.magic != kMslotMagic) {
        res.status = MslotStatus::BadMagic;
        res.reason = "bad_magic";
        res.close();
        return res;
    }
    if (h.format_version != kMslotFormatVersion) {
        res.status = MslotStatus::VersionMismatch;
        res.reason = "version_mismatch";
        res.close();
        return res;
    }
    if (h.header_bytes != sizeof(MslotHeader) ||
        h.pointer_size != sizeof(void*) ||
        h.endian_tag != kMslotEndianTag) {
        res.status = MslotStatus::PlatformMismatch;
        res.reason = "platform_mismatch";
        res.close();
        return res;
    }
    if (std::memcmp(h.fingerprint, expected_fp.data(), 32) != 0) {
        res.status = MslotStatus::FingerprintMismatch;
        res.reason = "fingerprint_mismatch";
        res.close();
        return res;
    }
    if (h.hash_chunk_bytes == 0 || h.hash_chunk_bytes > (256u << 20) ||
        h.meta_offset != sizeof(MslotHeader)) {
        res.status = MslotStatus::MetaCorrupt;
        res.reason = "invalid_meta_offset_or_chunk";
        res.close();
        return res;
    }
    if (h.meta_bytes > (256ULL << 20) || h.meta_bytes > res.file_bytes - h.meta_offset) {
        res.status = MslotStatus::SizeMismatch;
        res.reason = "meta_size_out_of_bounds";
        res.close();
        return res;
    }
    const uint64_t min_payload_off = os_io::align_up_u64(h.meta_offset + h.meta_bytes, kMslotPayloadAlign);
    if (h.payload_offset < min_payload_off || h.payload_offset > res.file_bytes ||
        h.payload_bytes > res.file_bytes - h.payload_offset ||
        h.payload_offset + h.payload_bytes != res.file_bytes ||
        h.total_file_bytes != res.file_bytes) {
        res.status = MslotStatus::SizeMismatch;
        res.reason = "file_size_mismatch";
        res.close();
        return res;
    }
    if (expected_arena_capacity > 0 && h.arena_capacity != expected_arena_capacity) {
        res.status = MslotStatus::FingerprintMismatch;
        res.reason = "arena_capacity_mismatch";
        res.close();
        return res;
    }

    std::vector<uint8_t> meta_buf(static_cast<size_t>(h.meta_bytes));
    if (h.meta_bytes > 0 && !os_io::pread_all(fd, meta_buf.data(), meta_buf.size(), h.meta_offset)) {
        res.status = MslotStatus::IoError;
        res.reason = "meta_read_failed";
        res.close();
        return res;
    }
    const Hash256 meta_got = blake3_256(meta_buf.data(), meta_buf.size());
    if (std::memcmp(meta_got.data(), h.meta_hash, 32) != 0) {
        res.status = MslotStatus::MetaCorrupt;
        res.reason = "meta_checksum_mismatch";
        res.close();
        return res;
    }
    if (!deserialize_engine_meta(meta_buf.data(), meta_buf.size(), res.meta)) {
        res.status = MslotStatus::MetaCorrupt;
        res.reason = "meta_deserialize_failed";
        res.close();
        return res;
    }
    if (res.meta.spans.size() != h.num_spans) {
        res.status = MslotStatus::MetaCorrupt;
        res.reason = "span_count_mismatch";
        res.close();
        return res;
    }
    if (res.meta.arena_capacity != h.arena_capacity || res.meta.arena_used_end != h.arena_used_end) {
        res.status = MslotStatus::MetaCorrupt;
        res.reason = "arena_meta_header_mismatch";
        res.close();
        return res;
    }
    std::string span_err;
    if (!validate_spans(res.meta.spans, h.arena_capacity, h.payload_bytes, span_err)) {
        res.status = MslotStatus::SpanOutOfBounds;
        res.reason = span_err;
        res.close();
        return res;
    }
    os_io::advise_sequential(fd, res.file_bytes);
    res.status = MslotStatus::Hit;
    res.reason = "ok";
    return res;
}

struct MslotIoCallbacks {
    std::function<void*(size_t)> alloc_buf;
    std::function<void(void*)> free_buf;
    std::function<bool(uint64_t arena_off, const void* src, size_t bytes, int slot)> transfer_h2d;
    std::function<bool(void* dst, uint64_t arena_off, size_t bytes, int slot)> transfer_d2h;
    std::function<bool(int slot)> wait_slot;
    std::function<bool()> finalize_stream;
};

struct MslotIoResult {
    bool ok = false;
    MslotStatus status = MslotStatus::IoError;
    std::string reason;
    uint64_t bytes_transferred = 0;
    double elapsed_sec = 0.0;
};

inline MslotIoResult load_mslot_spans_overlapped(
    int fd,
    const MslotHeader& hdr,
    const std::vector<MslotSpan>& spans,
    size_t total_staging_bytes,
    bool verify_payload,
    const MslotIoCallbacks& cb)
{
    const auto t0 = std::chrono::steady_clock::now();
    MslotIoResult out;
    if (fd < 0 || !cb.alloc_buf || !cb.free_buf || !cb.transfer_h2d || !cb.wait_slot || !cb.finalize_stream) {
        out.status = MslotStatus::IoError;
        out.reason = "invalid_callbacks_or_fd";
        return out;
    }
    if (hdr.payload_bytes == 0) {
        if (verify_payload) {
            const Hash256 empty_h = blake3_256(nullptr, 0);
            if (std::memcmp(empty_h.data(), hdr.payload_hash, 32) != 0) {
                out.status = MslotStatus::PayloadCorrupt;
                out.reason = "payload_checksum_mismatch";
                return out;
            }
        }
        out.ok = true;
        out.status = MslotStatus::Hit;
        out.reason = "ok";
        return out;
    }

    size_t per_buf = std::max<size_t>(4096ULL, (total_staging_bytes / 2ULL) & ~4095ULL);
    per_buf = std::min<size_t>(per_buf, static_cast<size_t>(std::min<uint64_t>(hdr.payload_bytes, size_t(512ULL << 20))));
    if (per_buf == 0) per_buf = 4096ULL;

    void* bufs[2] = {nullptr, nullptr};
    bufs[0] = cb.alloc_buf(per_buf);
    bufs[1] = cb.alloc_buf(per_buf);
    if (!bufs[0] || !bufs[1]) {
        if (bufs[0]) cb.free_buf(bufs[0]);
        if (bufs[1]) cb.free_buf(bufs[1]);
        out.status = MslotStatus::IoError;
        out.reason = "staging_alloc_failed";
        return out;
    }

    struct SlotState {
        bool filled = false;
        size_t len = 0;
        bool err = false;
        MslotStatus err_status = MslotStatus::IoError;
        std::string err_reason;
    };
    std::mutex mtx;
    std::condition_variable cv;
    SlotState slots[2];
    bool abort_flag = false;

    std::thread reader([&]() {
        ChunkedPayloadHasher hasher(hdr.hash_chunk_bytes);
        uint64_t rem = hdr.payload_bytes;
        uint64_t file_off = hdr.payload_offset;
        int s = 0;
        while (rem > 0) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return !slots[s].filled || abort_flag; });
                if (abort_flag) return;
            }
            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, per_buf));
            const bool rd_ok = os_io::pread_all(fd, bufs[s], want, file_off);
            if (!rd_ok) {
                std::lock_guard<std::mutex> lk(mtx);
                slots[s].filled = true;
                slots[s].len = 0;
                slots[s].err = true;
                slots[s].err_status = MslotStatus::IoError;
                slots[s].err_reason = "payload_pread_failed";
                cv.notify_all();
                return;
            }
            if (verify_payload) {
                hasher.update(bufs[s], want);
            }
            file_off += want;
            rem -= want;
            if (rem == 0 && verify_payload) {
                const Hash256 got = hasher.finalize();
                if (std::memcmp(got.data(), hdr.payload_hash, 32) != 0) {
                    std::lock_guard<std::mutex> lk(mtx);
                    slots[s].filled = true;
                    slots[s].len = 0;
                    slots[s].err = true;
                    slots[s].err_status = MslotStatus::PayloadCorrupt;
                    slots[s].err_reason = "payload_checksum_mismatch";
                    cv.notify_all();
                    return;
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                slots[s].filled = true;
                slots[s].len = want;
                slots[s].err = false;
                cv.notify_all();
            }
            s ^= 1;
        }
    });

    size_t span_idx = 0;
    uint64_t span_pos = 0;
    uint64_t remaining = hdr.payload_bytes;
    int chunk_idx = 0;
    bool failed = false;
    bool slot_armed[2] = {false, false};

    while (remaining > 0 && !failed) {
        const int s = chunk_idx & 1;
        size_t chunk_len = 0;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&]() { return slots[s].filled; });
            if (slots[s].err) {
                failed = true;
                out.status = slots[s].err_status;
                out.reason = slots[s].err_reason;
                abort_flag = true;
                cv.notify_all();
                break;
            }
            chunk_len = slots[s].len;
        }

        // Dispatch contiguous chunk slices across spans via H2D DMA.
        size_t buf_off = 0;
        while (buf_off < chunk_len) {
            while (span_idx < spans.size() && span_pos >= spans[span_idx].size_bytes) {
                ++span_idx;
                span_pos = 0;
            }
            if (span_idx >= spans.size()) {
                failed = true;
                out.status = MslotStatus::SpanOutOfBounds;
                out.reason = "span_cursor_overflow";
                break;
            }
            const size_t take = static_cast<size_t>(std::min<uint64_t>(
                chunk_len - buf_off, spans[span_idx].size_bytes - span_pos));
            if (!cb.transfer_h2d(spans[span_idx].arena_off + span_pos,
                                 static_cast<const uint8_t*>(bufs[s]) + buf_off, take, s)) {
                failed = true;
                out.status = MslotStatus::IoError;
                out.reason = "h2d_transfer_failed";
                break;
            }
            buf_off += take;
            span_pos += take;
        }
        if (failed) {
            std::lock_guard<std::mutex> lk(mtx);
            abort_flag = true;
            cv.notify_all();
            break;
        }
        slot_armed[s] = true;
        remaining -= chunk_len;
        out.bytes_transferred += chunk_len;

        // Overlap: release the PREVIOUS slot back to the reader thread only AFTER its DMA completes.
        if (chunk_idx >= 1) {
            const int prev = s ^ 1;
            if (slot_armed[prev]) {
                if (!cb.wait_slot(prev)) {
                    failed = true;
                    out.status = MslotStatus::IoError;
                    out.reason = "h2d_wait_failed";
                    std::lock_guard<std::mutex> lk(mtx);
                    abort_flag = true;
                    cv.notify_all();
                    break;
                }
                slot_armed[prev] = false;
            }
            std::lock_guard<std::mutex> lk(mtx);
            slots[prev].filled = false;
            cv.notify_all();
        }
        ++chunk_idx;
    }

    if (!cb.finalize_stream() && !failed) {
        failed = true;
        out.status = MslotStatus::IoError;
        out.reason = "h2d_finalize_failed";
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        abort_flag = true;
        cv.notify_all();
    }
    if (reader.joinable()) reader.join();
    cb.free_buf(bufs[0]);
    cb.free_buf(bufs[1]);

    out.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!failed) {
        out.ok = true;
        out.status = MslotStatus::Hit;
        out.reason = "ok";
    }
    return out;
}

inline MslotIoResult save_mslot_atomic(
    const std::string& final_path,
    const Hash256& fingerprint,
    const MslotEngineMeta& meta,
    size_t total_staging_bytes,
    const MslotIoCallbacks& cb,
    uint64_t simulate_fail_after_bytes = std::numeric_limits<uint64_t>::max())
{
    const auto t0 = std::chrono::steady_clock::now();
    MslotIoResult out;
    if (final_path.empty() || !cb.alloc_buf || !cb.free_buf ||
        !cb.transfer_d2h || !cb.wait_slot || !cb.finalize_stream) {
        out.status = MslotStatus::IoError;
        out.reason = "invalid_save_args";
        return out;
    }

    std::error_code ec;
    const std::filesystem::path fp_obj(final_path);
    if (fp_obj.has_parent_path()) {
        std::filesystem::create_directories(fp_obj.parent_path(), ec);
    }

    const std::vector<uint8_t> meta_buf = serialize_engine_meta(meta);
    uint64_t payload_bytes = 0;
    for (const auto& sp : meta.spans) {
        if (sp.arena_off > meta.arena_capacity || sp.size_bytes > meta.arena_capacity - sp.arena_off) {
            out.status = MslotStatus::SpanOutOfBounds;
            out.reason = "save_span_out_of_bounds";
            return out;
        }
        payload_bytes += sp.size_bytes;
    }
    std::string span_err;
    if (!validate_spans(meta.spans, meta.arena_capacity, payload_bytes, span_err)) {
        out.status = MslotStatus::SpanOutOfBounds;
        out.reason = span_err;
        return out;
    }

    const uint64_t meta_offset = sizeof(MslotHeader);
    const uint64_t payload_offset = os_io::align_up_u64(meta_offset + meta_buf.size(), kMslotPayloadAlign);
    const uint64_t total_file_bytes = payload_offset + payload_bytes;

    static std::atomic<uint64_t> s_tmp_seq{0};
    const std::string tmp_path = final_path + ".tmp." +
        std::to_string(os_io::current_pid()) + "." +
        std::to_string(++s_tmp_seq);

    int fd = os_io::open_write_new(tmp_path);
    if (fd < 0) {
        out.status = MslotStatus::IoError;
        out.reason = "tmp_open_failed_errno_" + std::to_string(errno);
        return out;
    }

    auto fail_cleanup = [&](MslotStatus st, const std::string& reason) -> MslotIoResult {
        os_io::close_fd(fd);
        fd = -1;
        os_io::unlink_path(tmp_path);
        out.ok = false;
        out.status = st;
        out.reason = reason;
        out.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    };

    MslotHeader hdr{};
    hdr.magic = kMslotMagic;
    hdr.format_version = kMslotFormatVersion;
    hdr.header_bytes = sizeof(MslotHeader);
    hdr.pointer_size = static_cast<uint32_t>(sizeof(void*));
    hdr.endian_tag = kMslotEndianTag;
    hdr.total_file_bytes = total_file_bytes;
    hdr.meta_offset = meta_offset;
    hdr.meta_bytes = meta_buf.size();
    hdr.payload_offset = payload_offset;
    hdr.payload_bytes = payload_bytes;
    hdr.arena_capacity = meta.arena_capacity;
    hdr.arena_used_end = meta.arena_used_end;
    hdr.num_spans = static_cast<uint32_t>(meta.spans.size());
    hdr.hash_chunk_bytes = kMslotHashChunkBytes;
    std::memcpy(hdr.fingerprint, fingerprint.data(), 32);
    const Hash256 meta_hash = blake3_256(meta_buf.data(), meta_buf.size());
    std::memcpy(hdr.meta_hash, meta_hash.data(), 32);

    // Placeholder header + metadata + zero padding to 4096-byte payload boundary.
    if (!os_io::pwrite_all(fd, &hdr, sizeof(hdr), 0)) {
        return fail_cleanup(MslotStatus::IoError, "header_write_failed");
    }
    if (!meta_buf.empty() && !os_io::pwrite_all(fd, meta_buf.data(), meta_buf.size(), meta_offset)) {
        return fail_cleanup(MslotStatus::IoError, "meta_write_failed");
    }
    const uint64_t pad_bytes = payload_offset - (meta_offset + meta_buf.size());
    if (pad_bytes > 0) {
        std::vector<uint8_t> zeros(static_cast<size_t>(pad_bytes), 0);
        if (!os_io::pwrite_all(fd, zeros.data(), zeros.size(), meta_offset + meta_buf.size())) {
            return fail_cleanup(MslotStatus::IoError, "pad_write_failed");
        }
    }

    Hash256 payload_hash = blake3_256(nullptr, 0);
    if (payload_bytes > 0) {
        size_t per_buf = std::max<size_t>(4096ULL, (total_staging_bytes / 2ULL) & ~4095ULL);
        per_buf = std::min<size_t>(per_buf, static_cast<size_t>(std::min<uint64_t>(payload_bytes, size_t(512ULL << 20))));
        if (per_buf == 0) per_buf = 4096ULL;

        void* bufs[2] = {cb.alloc_buf(per_buf), cb.alloc_buf(per_buf)};
        if (!bufs[0] || !bufs[1]) {
            if (bufs[0]) cb.free_buf(bufs[0]);
            if (bufs[1]) cb.free_buf(bufs[1]);
            return fail_cleanup(MslotStatus::IoError, "staging_alloc_failed");
        }

        struct SlotState {
            bool filled = false;
            size_t len = 0;
        };
        std::mutex mtx;
        std::condition_variable cv;
        SlotState slots[2];
        bool all_enqueued = false;
        bool abort_flag = false;
        bool writer_err = false;
        std::string writer_reason;
        ChunkedPayloadHasher hasher(hdr.hash_chunk_bytes);

        std::thread writer([&]() {
            uint64_t file_off = payload_offset;
            uint64_t written = 0;
            int s = 0;
            for (;;) {
                size_t len = 0;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() { return slots[s].filled || all_enqueued || abort_flag; });
                    if (abort_flag) return;
                    if (!slots[s].filled && all_enqueued) return;
                    len = slots[s].len;
                }
                if (written + len > simulate_fail_after_bytes) {
                    std::lock_guard<std::mutex> lk(mtx);
                    writer_err = true;
                    writer_reason = "simulated_write_failure";
                    abort_flag = true;
                    slots[s].filled = false;
                    cv.notify_all();
                    return;
                }
                hasher.update(bufs[s], len);
                if (!os_io::pwrite_all(fd, bufs[s], len, file_off)) {
                    std::lock_guard<std::mutex> lk(mtx);
                    writer_err = true;
                    writer_reason = "payload_pwrite_failed_errno_" + std::to_string(errno);
                    abort_flag = true;
                    slots[s].filled = false;
                    cv.notify_all();
                    return;
                }
                file_off += len;
                written += len;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    slots[s].filled = false;
                    cv.notify_all();
                }
                s ^= 1;
            }
        });

        size_t span_idx = 0;
        uint64_t span_pos = 0;
        uint64_t remaining = payload_bytes;
        int chunk_idx = 0;
        bool main_err = false;
        std::string main_reason;

        while (remaining > 0 && !main_err) {
            const int s = chunk_idx & 1;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return !slots[s].filled || writer_err; });
                if (writer_err) {
                    main_err = true;
                    main_reason = writer_reason;
                    break;
                }
            }
            const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, per_buf));
            size_t buf_off = 0;
            while (buf_off < want) {
                while (span_idx < meta.spans.size() && span_pos >= meta.spans[span_idx].size_bytes) {
                    ++span_idx;
                    span_pos = 0;
                }
                if (span_idx >= meta.spans.size()) {
                    main_err = true;
                    main_reason = "save_span_cursor_overflow";
                    break;
                }
                const size_t take = static_cast<size_t>(std::min<uint64_t>(
                    want - buf_off, meta.spans[span_idx].size_bytes - span_pos));
                if (!cb.transfer_d2h(static_cast<uint8_t*>(bufs[s]) + buf_off,
                                     meta.spans[span_idx].arena_off + span_pos, take, s)) {
                    main_err = true;
                    main_reason = "d2h_transfer_failed";
                    break;
                }
                buf_off += take;
                span_pos += take;
            }
            if (!main_err && !cb.wait_slot(s)) {
                main_err = true;
                main_reason = "d2h_wait_failed";
            }
            if (main_err) break;
            remaining -= want;
            out.bytes_transferred += want;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (writer_err) {
                    main_err = true;
                    main_reason = writer_reason;
                    break;
                }
                slots[s].filled = true;
                slots[s].len = want;
                cv.notify_all();
            }
            ++chunk_idx;
        }

        if (!cb.finalize_stream() && !main_err) {
            main_err = true;
            main_reason = "d2h_finalize_failed";
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (main_err) abort_flag = true;
            else all_enqueued = true;
            cv.notify_all();
        }
        if (writer.joinable()) writer.join();
        cb.free_buf(bufs[0]);
        cb.free_buf(bufs[1]);

        if (main_err || writer_err) {
            return fail_cleanup(MslotStatus::IoError, main_err ? main_reason : writer_reason);
        }
        payload_hash = hasher.finalize();
    }

    std::memcpy(hdr.payload_hash, payload_hash.data(), 32);
    if (!os_io::pwrite_all(fd, &hdr, sizeof(hdr), 0)) {
        return fail_cleanup(MslotStatus::IoError, "final_header_write_failed");
    }
    if (!os_io::fsync_fd(fd)) {
        return fail_cleanup(MslotStatus::IoError, "fsync_failed");
    }
    os_io::close_fd(fd);
    fd = -1;
    if (!os_io::atomic_rename(tmp_path, final_path)) {
        os_io::unlink_path(tmp_path);
        out.ok = false;
        out.status = MslotStatus::IoError;
        out.reason = "atomic_rename_failed_errno_" + std::to_string(errno);
        out.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    out.ok = true;
    out.status = MslotStatus::Hit;
    out.reason = "ok";
    out.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace mslot
} // namespace hf
