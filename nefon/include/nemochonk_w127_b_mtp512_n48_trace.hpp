#pragma once

// Wave-127B:
//   1) Zero-TTM-Cliff Full 512/512 MTP Expert Residency outside StaticGpuArena
//      (NEFON_MTP_FULL_512_OUTSIDE_ARENA=1, default OFF).
//      - Pre-allocation & post-allocation free-VRAM floor enforcement
//        (NEFON_MTP_OUTSIDE_MIN_FREE_MIB, default 650 MiB).
//      - One-way GDDR6 D2D bandwidth residency probe
//        (NEFON_MTP_OUTSIDE_PROBE_MIN_GBS, default 250 GB/s) with immediate
//        cudaFree rollback on TTM spill detection.
//      - Explicit 64-bit pointer safety verifier (no 32-bit arena-relative
//        offset truncation; disjoint from StaticGpuArena).
//   2) N48 Contract 05 §3 Stage-0 Router-Logit Trace Hook
//      (NEFON_N48_ROUTER_TRACE_PATH, default ""; NEFON_N48_ROUTER_TRACE_MAX_TOKENS,
//       default 2048).
//      - Exact 16-byte header + compact 1032-byte binary records:
//        (step_id, slot_id, layer_idx, is_draft, fp16[512]).
//      - Buffered host I/O with hard token cap + automatic flush/close/disable.
//      - Zero branches on hot path / zero VRAM / zero file I/O when OFF.
//
// Pure C++20 header (zero HIP/CUDA headers) so it compiles directly under CPU
// ASan+UBSan unit tests as well as GPU translation units.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w127b {

// ============================================================================
// Part 1: Zero-TTM-Cliff Outside-Arena 512/512 MTP Expert Residency Policy
// ============================================================================

inline constexpr size_t kDefaultMtpOutsideMinFreeMib = 650ULL;
inline constexpr double kDefaultMtpOutsideProbeMinGbs = 250.0;
inline constexpr size_t kMtpOutsideMaxProbeChunkBytes = 32ULL << 20; // 32 MiB max D2D probe chunk
inline constexpr size_t kMtpOutsideMinProbeChunkBytes = 256ULL;
inline constexpr int    kMtpOutsideProbeIters = 4;
inline constexpr size_t kMtpOutsideAlignBytes = 256ULL;

struct MtpOutsideArenaConfig {
    bool   enabled = false;
    size_t min_free_mib = kDefaultMtpOutsideMinFreeMib;
    double probe_min_gbs = kDefaultMtpOutsideProbeMinGbs;
    size_t max_probe_bytes = kMtpOutsideMaxProbeChunkBytes;
};

enum class MtpOutsideDecision : uint8_t {
    Eligible = 0,
    Disabled = 1,
    NotNeededAlreadyFull = 2,
    TrunkNotFull = 3,
    ZeroBytes = 4,
    InsufficientFreeFloor = 5,
    PostAllocBelowFreeFloor = 6,
    ProbeBelowMinGbs = 7,
    SafetensorsMissing = 8,
    AllocFailed = 9,
};

inline constexpr const char* mtp_outside_decision_name(MtpOutsideDecision d) noexcept {
    switch (d) {
        case MtpOutsideDecision::Eligible:                return "eligible";
        case MtpOutsideDecision::Disabled:                return "disabled";
        case MtpOutsideDecision::NotNeededAlreadyFull:    return "already_full";
        case MtpOutsideDecision::TrunkNotFull:            return "trunk_not_full";
        case MtpOutsideDecision::ZeroBytes:               return "zero_bytes";
        case MtpOutsideDecision::InsufficientFreeFloor:   return "below_min_free_floor";
        case MtpOutsideDecision::PostAllocBelowFreeFloor: return "post_alloc_below_free_floor";
        case MtpOutsideDecision::ProbeBelowMinGbs:        return "probe_below_min_gbs";
        case MtpOutsideDecision::SafetensorsMissing:      return "safetensors_missing";
        case MtpOutsideDecision::AllocFailed:             return "cuda_malloc_failed";
    }
    return "unknown";
}

struct MtpOutsideArenaResult {
    bool active = false;
    bool attempted = false;
    bool rolled_back = false;
    MtpOutsideDecision decision = MtpOutsideDecision::Disabled;
    size_t allocated_bytes = 0;
    double allocated_mib = 0.0;
    double probe_gbs = 0.0;
    double free_before_mib = 0.0;
    double free_after_mib = 0.0;
    int promoted_experts = 0;
    int mtp_experts_resident = 0;
    int mtp_experts_total = 0;
};

inline constexpr size_t align_up_256(size_t n) noexcept {
    return (n + (kMtpOutsideAlignBytes - 1ULL)) & ~(kMtpOutsideAlignBytes - 1ULL);
}

inline constexpr size_t align_down_256(size_t n) noexcept {
    return n & ~(kMtpOutsideAlignBytes - 1ULL);
}

// Overflow-safe MiB -> bytes conversion.
inline constexpr size_t mib_to_bytes_clamped(size_t mib) noexcept {
    constexpr size_t kMaxMib = std::numeric_limits<size_t>::max() >> 20;
    return (mib >= kMaxMib) ? std::numeric_limits<size_t>::max() : (mib << 20);
}

// Pre-allocation gate: verifies flag ON, trunk is 100% VRAM-resident, cold MTP
// experts exist, and (free_vram_bytes - need_bytes) >= min_free_mib * 1 MiB.
inline constexpr MtpOutsideDecision evaluate_mtp_outside_precheck(
    const MtpOutsideArenaConfig& cfg,
    bool trunk_full_vram,
    int cold_mtp_experts,
    size_t need_bytes,
    size_t free_vram_bytes) noexcept
{
    if (!cfg.enabled) {
        return MtpOutsideDecision::Disabled;
    }
    if (!trunk_full_vram) {
        return MtpOutsideDecision::TrunkNotFull;
    }
    if (cold_mtp_experts <= 0) {
        return MtpOutsideDecision::NotNeededAlreadyFull;
    }
    if (need_bytes == 0) {
        return MtpOutsideDecision::ZeroBytes;
    }
    const size_t min_free_bytes = mib_to_bytes_clamped(cfg.min_free_mib);
    if (free_vram_bytes < need_bytes) {
        return MtpOutsideDecision::InsufficientFreeFloor;
    }
    if ((free_vram_bytes - need_bytes) < min_free_bytes) {
        return MtpOutsideDecision::InsufficientFreeFloor;
    }
    return MtpOutsideDecision::Eligible;
}

// Computes non-overlapping D2D probe copy size (<= 32 MiB, <= slab_bytes / 2,
// 256-byte aligned). Returns 0 if slab is too small for a non-overlapping probe.
inline constexpr size_t compute_probe_chunk_bytes(
    size_t slab_bytes,
    size_t max_probe_bytes = kMtpOutsideMaxProbeChunkBytes) noexcept
{
    const size_t half_slab = slab_bytes / 2ULL;
    const size_t cap = (max_probe_bytes > 0) ? max_probe_bytes : kMtpOutsideMaxProbeChunkBytes;
    const size_t raw = (half_slab < cap) ? half_slab : cap;
    const size_t aligned = align_down_256(raw);
    return (aligned >= kMtpOutsideMinProbeChunkBytes) ? aligned : 0ULL;
}

// Computes one-way GDDR6 D2D bandwidth in decimal GB/s (1e9 B/s):
//   GB/s = (chunk_bytes * iters) / (elapsed_ms * 1e6).
inline double compute_one_way_gbs(size_t chunk_bytes, int iters, double elapsed_ms) noexcept {
    if (chunk_bytes == 0 || iters <= 0 || !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) {
        return 0.0;
    }
    return (static_cast<double>(chunk_bytes) * static_cast<double>(iters)) / (elapsed_ms * 1.0e6);
}

// Post-allocation TTM-cliff guard: rejects if actual free VRAM after cudaMalloc
// dropped below min_free_mib OR if D2D bandwidth probe fell below probe_min_gbs.
inline MtpOutsideDecision evaluate_mtp_outside_post_alloc(
    const MtpOutsideArenaConfig& cfg,
    size_t free_after_bytes,
    double measured_one_way_gbs) noexcept
{
    const size_t min_free_bytes = mib_to_bytes_clamped(cfg.min_free_mib);
    if (free_after_bytes < min_free_bytes) {
        return MtpOutsideDecision::PostAllocBelowFreeFloor;
    }
    if (cfg.probe_min_gbs > 0.0) {
        if (!std::isfinite(measured_one_way_gbs) || measured_one_way_gbs < cfg.probe_min_gbs) {
            return MtpOutsideDecision::ProbeBelowMinGbs;
        }
    }
    return MtpOutsideDecision::Eligible;
}

// Safety invariant verifier for outside-arena EXL3 expert addresses:
//   - Confirms 64-bit addressing (no 32-bit base-relative offset truncation).
//   - Confirms slab is strictly disjoint from StaticGpuArena [arena_base, arena_base + arena_bytes).
//   - Confirms every sub-pointer span lies strictly inside [slab_base, slab_base + slab_bytes)
//     and respects 256-byte base alignment for trellis payloads.
struct ExpertSubSpan {
    uintptr_t addr = 0;
    size_t    bytes = 0;
    size_t    align = 2;
};

inline constexpr bool address_ranges_overlap(
    uintptr_t a, size_t a_bytes,
    uintptr_t b, size_t b_bytes) noexcept
{
    if (a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t a_end = (a <= std::numeric_limits<uintptr_t>::max() - a_bytes)
        ? (a + a_bytes)
        : std::numeric_limits<uintptr_t>::max();
    const uintptr_t b_end = (b <= std::numeric_limits<uintptr_t>::max() - b_bytes)
        ? (b + b_bytes)
        : std::numeric_limits<uintptr_t>::max();
    return (a < b_end) && (b < a_end);
}

inline constexpr bool span_within_slab(
    uintptr_t slab_base,
    size_t slab_bytes,
    const ExpertSubSpan& s) noexcept
{
    if (slab_base == 0 || slab_bytes == 0 || s.addr == 0 || s.bytes == 0) return false;
    if (s.align > 1 && (s.addr % s.align) != 0) return false;
    if (s.addr < slab_base) return false;
    const size_t rel = static_cast<size_t>(s.addr - slab_base);
    if (rel > slab_bytes || s.bytes > slab_bytes - rel) return false;
    return true;
}

inline bool verify_outside_arena_expert_spans(
    uintptr_t arena_base,
    size_t arena_bytes,
    uintptr_t slab_base,
    size_t slab_bytes,
    const ExpertSubSpan* spans,
    size_t num_spans) noexcept
{
    static_assert(sizeof(uintptr_t) == 8, "Wave-127B outside-arena EXL3 pointers require 64-bit addressing");
    if (slab_base == 0 || slab_bytes == 0 || spans == nullptr || num_spans == 0) {
        return false;
    }
    if (arena_base != 0 && arena_bytes != 0 &&
        address_ranges_overlap(arena_base, arena_bytes, slab_base, slab_bytes)) {
        return false;
    }
    for (size_t i = 0; i < num_spans; ++i) {
        if (!span_within_slab(slab_base, slab_bytes, spans[i])) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Part 2: N48 Contract 05 §3 Stage-0 Router-Logit Binary Trace Hook
// ============================================================================

inline constexpr uint32_t kDefaultN48RouterTraceMaxTokens = 2048u;
inline constexpr uint16_t kN48RouterTraceVersion = 1u;
inline constexpr int      kN48RouterTraceExperts = 512;
inline constexpr uint16_t kN48RouterTraceFlagIncludesMtp = 1u << 0;
inline constexpr size_t   kN48RouterTraceFlushBytes = 256ULL * 1024ULL; // 256 KiB write buffer

struct N48RouterTraceHeader {
    uint8_t  magic[4];       // {'N', '4', '8', 'R'}
    uint16_t version;        // 1
    uint16_t num_moe_layers; // trunk MoE layers (e.g. 28)
    uint16_t num_experts;    // expert width per record (512)
    uint16_t flags;          // bit 0: includes_mtp_layer
    uint32_t max_tokens;     // configured decode token cap
};
static_assert(sizeof(N48RouterTraceHeader) == 16, "N48RouterTraceHeader must be exactly 16 bytes");

struct N48RouterTraceRecordHeader {
    uint32_t step_id;        // monotonically increasing decode/verify step id
    uint16_t slot_id;        // batch slot / row index
    uint8_t  layer_idx;      // 0..num_moe_layers-1 for trunk, num_moe_layers for MTP
    uint8_t  is_draft;       // 0 = root/authoritative decode row, 1 = draft/speculative row
};
static_assert(sizeof(N48RouterTraceRecordHeader) == 8, "N48RouterTraceRecordHeader must be exactly 8 bytes");

struct N48RouterTraceRecord {
    N48RouterTraceRecordHeader hdr;
    uint16_t logits_fp16[kN48RouterTraceExperts];
};
static_assert(sizeof(N48RouterTraceRecord) == 1032, "N48RouterTraceRecord must be exactly 1032 bytes");

// Exact IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even, zero UB).
inline uint16_t float_to_fp16_rne(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint16_t qnan = static_cast<uint16_t>((mant >> 13) | 0x0200u);
        return static_cast<uint16_t>(sign | 0x7C00u | (qnan & 0x03FFu));
    }

    const int32_t exp_unbiased = static_cast<int32_t>(exp) - 127;
    if (exp_unbiased > 15) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp_unbiased < -24) {
        // Underflow -> signed zero
        return static_cast<uint16_t>(sign);
    }
    if (exp_unbiased < -14) {
        // Subnormal binary16
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -14 - exp_unbiased; // in [1, 10]
        const uint32_t sub = sig >> (shift + 13);
        const uint32_t rem_mask = (1u << (shift + 13)) - 1u;
        const uint32_t rem = sig & rem_mask;
        const uint32_t half_bit = 1u << (shift + 12);
        const uint32_t round_up = (rem > half_bit || (rem == half_bit && (sub & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (sub + round_up));
    }

    // Normal binary16
    const uint32_t h_exp = static_cast<uint32_t>(exp_unbiased + 15);
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) ? 1u : 0u;
    uint32_t res = (h_exp << 10) + h_mant + round_up;
    if (res >= 0x7C00u) {
        res = 0x7C00u;
    }
    return static_cast<uint16_t>(sign | res);
}

// Exact IEEE 754 binary16 -> binary32 conversion (zero UB).
inline float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Normalize subnormal
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
            bits = sign | f_exp | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp + 112u) << 23;
        bits = sign | f_exp | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

class N48RouterTraceWriter {
public:
    N48RouterTraceWriter() = default;
    ~N48RouterTraceWriter() { close(); }

    N48RouterTraceWriter(const N48RouterTraceWriter&) = delete;
    N48RouterTraceWriter& operator=(const N48RouterTraceWriter&) = delete;

    // Hot-path check: single relaxed atomic load -> zero overhead when OFF.
    bool active() const noexcept {
        return active_.load(std::memory_order_relaxed);
    }

    bool open(
        const std::string& path,
        uint16_t num_moe_layers,
        uint16_t num_experts,
        uint32_t max_tokens,
        bool includes_mtp = false) noexcept
    {
        close();
        if (path.empty() || max_tokens == 0u || num_moe_layers == 0u || num_experts == 0u) {
            return false;
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            return false;
        }
        N48RouterTraceHeader hdr{};
        hdr.magic[0] = 'N';
        hdr.magic[1] = '4';
        hdr.magic[2] = '8';
        hdr.magic[3] = 'R';
        hdr.version = kN48RouterTraceVersion;
        hdr.num_moe_layers = num_moe_layers;
        hdr.num_experts = static_cast<uint16_t>(kN48RouterTraceExperts);
        hdr.flags = includes_mtp ? kN48RouterTraceFlagIncludesMtp : 0u;
        hdr.max_tokens = max_tokens;
        if (std::fwrite(&hdr, sizeof(hdr), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        fp_ = f;
        path_ = path;
        num_moe_layers_ = num_moe_layers;
        max_tokens_ = max_tokens;
        tokens_recorded_ = 0u;
        records_written_ = 0u;
        buf_.clear();
        buf_.reserve(kN48RouterTraceFlushBytes + sizeof(N48RouterTraceRecord));
        active_.store(true, std::memory_order_release);
        return true;
    }

    // Returns how many decoded tokens from a batch of `requested_tokens` remain
    // within the configured max_tokens cap (0 if inactive or already capped).
    uint32_t remaining_token_budget() const noexcept {
        if (!active() || tokens_recorded_ >= max_tokens_) return 0u;
        return max_tokens_ - tokens_recorded_;
    }

    bool record_layer_f32(
        uint32_t step_id,
        uint16_t slot_id,
        uint8_t layer_idx,
        uint8_t is_draft,
        const float* logits_f32,
        int num_experts) noexcept
    {
        if (!active() || fp_ == nullptr || logits_f32 == nullptr || num_experts <= 0) {
            return false;
        }
        if (tokens_recorded_ >= max_tokens_) {
            close();
            return false;
        }
        N48RouterTraceRecord rec{};
        rec.hdr.step_id = step_id;
        rec.hdr.slot_id = slot_id;
        rec.hdr.layer_idx = layer_idx;
        rec.hdr.is_draft = is_draft;
        const int n_copy = std::min(num_experts, kN48RouterTraceExperts);
        for (int i = 0; i < n_copy; ++i) {
            rec.logits_fp16[i] = float_to_fp16_rne(logits_f32[i]);
        }
        for (int i = n_copy; i < kN48RouterTraceExperts; ++i) {
            rec.logits_fp16[i] = 0u;
        }
        const size_t old_sz = buf_.size();
        buf_.resize(old_sz + sizeof(rec));
        std::memcpy(buf_.data() + old_sz, &rec, sizeof(rec));
        ++records_written_;
        if (buf_.size() >= kN48RouterTraceFlushBytes) {
            if (!flush_buffer()) {
                close();
                return false;
            }
        }
        return true;
    }

    // Advances the recorded decoded-token count; once tokens_recorded_ >= max_tokens_,
    // flushes, closes the file, and permanently auto-disables capture.
    bool advance_tokens(uint32_t n_tokens) noexcept {
        if (!active()) return false;
        if (n_tokens > max_tokens_ - tokens_recorded_) {
            tokens_recorded_ = max_tokens_;
        } else {
            tokens_recorded_ += n_tokens;
        }
        if (tokens_recorded_ >= max_tokens_) {
            close();
            return false;
        }
        return true;
    }

    void close() noexcept {
        active_.store(false, std::memory_order_release);
        if (fp_ != nullptr) {
            (void)flush_buffer();
            std::fflush(fp_);
            std::fclose(fp_);
            fp_ = nullptr;
        }
        buf_.clear();
        buf_.shrink_to_fit();
    }

    uint32_t tokens_recorded() const noexcept { return tokens_recorded_; }
    uint32_t max_tokens() const noexcept { return max_tokens_; }
    uint64_t records_written() const noexcept { return records_written_; }
    const std::string& path() const noexcept { return path_; }

private:
    bool flush_buffer() noexcept {
        if (fp_ == nullptr || buf_.empty()) return true;
        const size_t n = std::fwrite(buf_.data(), 1, buf_.size(), fp_);
        const bool ok = (n == buf_.size());
        buf_.clear();
        return ok;
    }

    std::atomic<bool> active_{false};
    std::FILE* fp_ = nullptr;
    std::string path_;
    uint16_t num_moe_layers_ = 0u;
    uint32_t max_tokens_ = 0u;
    uint32_t tokens_recorded_ = 0u;
    uint64_t records_written_ = 0u;
    std::vector<uint8_t> buf_;
};

// Reader helper for validation tests and offline N48 Stage-0 analysis scripts.
struct N48RouterTraceFile {
    N48RouterTraceHeader header{};
    std::vector<N48RouterTraceRecord> records;
};

inline bool read_n48_router_trace_file(
    const std::string& path,
    N48RouterTraceFile& out) noexcept
{
    out = {};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fread(&out.header, sizeof(out.header), 1, f) != 1) {
        std::fclose(f);
        return false;
    }
    if (out.header.magic[0] != 'N' || out.header.magic[1] != '4' ||
        out.header.magic[2] != '8' || out.header.magic[3] != 'R' ||
        out.header.version != kN48RouterTraceVersion ||
        out.header.num_experts != static_cast<uint16_t>(kN48RouterTraceExperts)) {
        std::fclose(f);
        return false;
    }
    N48RouterTraceRecord rec{};
    while (std::fread(&rec, sizeof(rec), 1, f) == 1) {
        out.records.push_back(rec);
    }
    const bool eof_ok = (std::feof(f) != 0) && (std::ferror(f) == 0);
    std::fclose(f);
    return eof_ok;
}

} // namespace w127b
} // namespace nemochonk
} // namespace hf
