#pragma once

// ============================================================================
// WAVE-146-D: Three Radical GPU Serving Inventions (Zero-Placeholder Foundation)
//   Pillar 1 (N102-Z8):   Bit-Exact Wave32 Interleaved rANS Codec (12-bit CDF,
//                         single 16 KiB packed LDS LUT, fail-closed raw bypass)
//   Pillar 2 (N101-H96A): Slow-79 1-Scalar Kahan Residual (FP16_ERRFB) +
//                         Fast-689 BLK-INT8(s=2^e) (-44.15% HBM state footprint)
//   Pillar 3 (V20-C1):    Whittle-Index RMAB B=4 Prefix-Aware Cache & Batch
//                         Scheduler (zero-alloc hot path, O(log N) min-heap,
//                         O(1) starvation-free fairness aging)
//
// Pure C++20 header (zero CUDA/HIP runtime dependencies, no <regex>).
// Shared by:
//   - nefon/csrc/nemochonk/nemochonk_w146_d_kernels.cu
//   - nefon/tests/test_w146_d_rans_kahan_whittle_cpu.cpp
//
// Strict opt-in flags (ALL default "0" in settings_registry.hpp):
//   - NEFON_OCULINK_WAVE32_RANS
//   - NEFON_GDP_SLOW79_KAHAN_FAST689_INT8
//   - NEFON_B4_WHITTLE_PREFIX_SCHEDULER
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w146d.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define W146D_HD __host__ __device__
#define W146D_FORCEINLINE __forceinline__
#else
#define W146D_HD
#define W146D_FORCEINLINE inline
#endif

namespace hf {
namespace nemochonk {
namespace w146d {

// ---- Fail-closed status codes ----
enum class Status : int {
    Ok               = 0,
    NullPointer      = 1,
    InvalidShape     = 2,
    InvalidParam     = 3,
    NonFiniteInput   = 4,
    ChecksumMismatch = 5,
    TruncatedInput   = 6,
    CapacityFull     = 7,
    CorruptModel     = 8,
};

W146D_HD inline const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:               return "Ok";
        case Status::NullPointer:      return "NullPointer";
        case Status::InvalidShape:     return "InvalidShape";
        case Status::InvalidParam:     return "InvalidParam";
        case Status::NonFiniteInput:   return "NonFiniteInput";
        case Status::ChecksumMismatch: return "ChecksumMismatch";
        case Status::TruncatedInput:   return "TruncatedInput";
        case Status::CapacityFull:     return "CapacityFull";
        case Status::CorruptModel:     return "CorruptModel";
    }
    return "Unknown";
}

// ---- Common deterministic CRC-32 (IEEE polynomial 0xEDB88320) ----
inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

// ---- Portable bit-exact IEEE-754 float32 <-> float16 (round-to-nearest-even) ----
W146D_HD inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal -> normalize
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

W146D_HD inline uint16_t f32_to_fp16(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t       mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        // Inf / NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (exp > 15) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        // Normal half, round-to-nearest-even
        const uint32_t round_bit = 0x00001000u;
        const uint32_t sticky    = mant & 0x00000FFFu;
        const uint32_t lsb       = (mant >> 13) & 1u;
        uint32_t h_mant = mant >> 13;
        if ((mant & round_bit) && (sticky != 0u || lsb != 0u)) {
            ++h_mant;
        }
        uint32_t h_exp = static_cast<uint32_t>(exp + 15);
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -25) {
        // Subnormal half, round-to-nearest-even
        const uint32_t shift = static_cast<uint32_t>(-1 - exp); // 13..24
        const uint32_t full  = mant | 0x00800000u;
        uint32_t h_mant = full >> shift;
        const uint32_t rem  = full & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h_mant & 1u))) {
            ++h_mant;
        }
        if (h_mant == 0x0400u) {
            return static_cast<uint16_t>(sign | 0x0400u);
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    return sign; // Underflow to signed zero
}

// Portable bit-exact IEEE-754 pow2 scaling helper (device + host safe).
W146D_HD inline float pow2_f32(int exp2) noexcept {
    // Requires exp2 in [-126, 127] for normal finite binary32 output.
    if (exp2 < -126) exp2 = -126;
    if (exp2 > 127)  exp2 = 127;
    const uint32_t bits = static_cast<uint32_t>(exp2 + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

W146D_HD inline bool is_finite_f32(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

W146D_HD inline float rint_even_f32(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rintf(x);
#else
    return std::rint(x);
#endif
}

// ============================================================================
// PILLAR 1 — N102-Z8: Bit-Exact Wave32 Interleaved rANS Codec
// ============================================================================

inline constexpr uint32_t kRansMagic           = 0x385A3252u; // "R2Z8"
inline constexpr uint32_t kRansLanes           = 32u;
inline constexpr uint32_t kRansProbBits        = 12u;
inline constexpr uint32_t kRansProbScale       = 1u << kRansProbBits; // 4096
inline constexpr uint32_t kRansAlphabet        = 256u;
inline constexpr uint32_t kRansLowerBound      = 1u << 23; // 8,388,608
inline constexpr uint32_t kRansRenormPass1Thr  = kRansLowerBound >> 8; // 32,768
inline constexpr uint32_t kRansXmaxUnit        = (kRansLowerBound >> kRansProbBits) << 8; // 524,288
inline constexpr size_t   kRansLdsLutBytes     = static_cast<size_t>(kRansProbScale) * sizeof(uint32_t); // 16,384 B

inline constexpr uint8_t  kRansFlagBypassRaw   = 0x01u;
inline constexpr uint8_t  kRansFlagSparseTable = 0x02u;

static_assert(kRansProbScale == 4096u, "rANS M must be 4096");
static_assert(kRansLdsLutBytes == 16384u, "Packed 4096-entry LUT must be exactly 16 KiB");
static_assert(kRansXmaxUnit == 524288u, "xmax unit must be 2^19");

// Packed 32-bit LUT entry for single-load Wave32 decode:
//   bits [0..7]   = symbol (0..255)
//   bits [8..19]  = freq - 1 (0..4095 => freq in [1..4096])
//   bits [20..31] = cdf (0..4095)
W146D_HD inline uint32_t rans_pack_lut_entry(uint8_t sym, uint16_t freq, uint16_t cdf) noexcept {
    return static_cast<uint32_t>(sym) |
           (static_cast<uint32_t>((freq - 1u) & 0x0FFFu) << 8) |
           (static_cast<uint32_t>(cdf & 0x0FFFu) << 20);
}

W146D_HD inline uint8_t rans_lut_sym(uint32_t e) noexcept {
    return static_cast<uint8_t>(e & 0xFFu);
}

W146D_HD inline uint32_t rans_lut_freq(uint32_t e) noexcept {
    return ((e >> 8) & 0x0FFFu) + 1u;
}

W146D_HD inline uint32_t rans_lut_cdf(uint32_t e) noexcept {
    return (e >> 20) & 0x0FFFu;
}

// 24-byte framed wire header (deterministic CRC-32 of raw uncompressed payload).
struct alignas(4) RansPacketHeader {
    uint32_t magic;       // kRansMagic
    uint32_t raw_len;     // uncompressed byte length
    uint32_t stream_len;  // rANS byte stream length (or raw_len if bypassed)
    uint32_t table_len;   // serialized frequency table length (0 if bypassed)
    uint32_t checksum;    // IEEE CRC-32 of raw uncompressed bytes
    uint8_t  flags;       // kRansFlagBypassRaw | kRansFlagSparseTable
    uint8_t  reserved[3]; // zero
};

static_assert(sizeof(RansPacketHeader) == 24u, "RansPacketHeader must be exactly 24 bytes");

struct RansModel {
    std::array<uint16_t, kRansAlphabet>  freq{};
    std::array<uint16_t, kRansAlphabet>  cdf{};
    std::array<uint32_t, kRansProbScale> packed_lut{};
    uint32_t num_nonzero = 0;
};

struct RansEncodeStats {
    size_t   raw_bytes         = 0;
    size_t   table_bytes       = 0;
    size_t   stream_bytes      = 0;
    size_t   state_bytes       = 0;
    size_t   total_wire_bytes  = 0;
    uint32_t max_state_seen    = 0;
    uint32_t checksum          = 0;
    bool     bypassed          = false;
    double   compression_ratio = 1.0; // raw_bytes / total_wire_bytes
};

inline void rans_build_cdf_and_lut(RansModel& m) noexcept {
    uint32_t running = 0u;
    m.num_nonzero = 0u;
    for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
        m.cdf[s] = static_cast<uint16_t>(running);
        const uint16_t f = m.freq[s];
        if (f > 0u) {
            ++m.num_nonzero;
            const uint32_t entry = rans_pack_lut_entry(
                static_cast<uint8_t>(s), f, static_cast<uint16_t>(running));
            for (uint32_t k = 0u; k < f; ++k) {
                m.packed_lut[running + k] = entry;
            }
            running += f;
        }
    }
}

inline Status rans_validate_model(const RansModel& m) noexcept {
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
        sum += m.freq[s];
    }
    if (sum != kRansProbScale) return Status::CorruptModel;
    return Status::Ok;
}

// Deterministic largest-remainder normalization summing to EXACTLY 4096.
inline Status rans_build_model(const uint8_t* data, size_t len, RansModel& out) noexcept {
    if (len > 0u && !data) return Status::NullPointer;
    out.freq.fill(0u);
    out.cdf.fill(0u);
    out.packed_lut.fill(0u);
    out.num_nonzero = 0u;

    if (len == 0u) {
        out.freq[0] = static_cast<uint16_t>(kRansProbScale);
        rans_build_cdf_and_lut(out);
        return Status::Ok;
    }

    std::array<uint64_t, kRansAlphabet> counts{};
    for (size_t i = 0; i < len; ++i) {
        ++counts[data[i]];
    }

    uint32_t active = 0u;
    uint32_t last_sym = 0u;
    for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
        if (counts[s] > 0u) {
            ++active;
            last_sym = s;
        }
    }

    if (active == 1u) {
        out.freq[last_sym] = static_cast<uint16_t>(kRansProbScale);
        rans_build_cdf_and_lut(out);
        return Status::Ok;
    }

    // Reserve at least 1 for every active symbol.
    std::array<uint64_t, kRansAlphabet> rem{};
    uint32_t sum = 0u;
    const uint64_t total = static_cast<uint64_t>(len);
    for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
        if (counts[s] == 0u) continue;
        const uint64_t scaled = counts[s] * static_cast<uint64_t>(kRansProbScale);
        uint32_t q = static_cast<uint32_t>(scaled / total);
        if (q == 0u) {
            q = 1u;
            rem[s] = 0u;
        } else {
            rem[s] = scaled % total;
        }
        out.freq[s] = static_cast<uint16_t>(q);
        sum += q;
    }

    // Add missing mass to symbols with largest fractional remainders.
    while (sum < kRansProbScale) {
        uint32_t best_s = 0u;
        uint64_t best_r = 0u;
        bool found = false;
        for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
            if (counts[s] == 0u) continue;
            if (!found || rem[s] > best_r) {
                best_s = s;
                best_r = rem[s];
                found = true;
            }
        }
        if (!found) return Status::CorruptModel;
        ++out.freq[best_s];
        rem[best_s] = 0u;
        ++sum;
    }

    // Remove excess mass (from floor clamping tiny symbols to 1) from largest freqs > 1.
    while (sum > kRansProbScale) {
        uint32_t best_s = 0u;
        uint16_t best_f = 1u;
        bool found = false;
        for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
            if (out.freq[s] > 1u && (!found || out.freq[s] > best_f)) {
                best_s = s;
                best_f = out.freq[s];
                found = true;
            }
        }
        if (!found) return Status::CorruptModel;
        --out.freq[best_s];
        --sum;
    }

    rans_build_cdf_and_lut(out);
    return rans_validate_model(out);
}

inline void rans_serialize_table(const RansModel& m, bool& sparse, std::vector<uint8_t>& out) {
    out.clear();
    // Sparse: 2 + 3*nnz; Dense: 512 bytes.
    if (m.num_nonzero < 170u) {
        sparse = true;
        out.reserve(2u + static_cast<size_t>(m.num_nonzero) * 3u);
        const uint16_t nnz = static_cast<uint16_t>(m.num_nonzero);
        out.push_back(static_cast<uint8_t>(nnz & 0xFFu));
        out.push_back(static_cast<uint8_t>((nnz >> 8) & 0xFFu));
        for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
            if (m.freq[s] > 0u) {
                out.push_back(static_cast<uint8_t>(s));
                out.push_back(static_cast<uint8_t>(m.freq[s] & 0xFFu));
                out.push_back(static_cast<uint8_t>((m.freq[s] >> 8) & 0xFFu));
            }
        }
    } else {
        sparse = false;
        out.reserve(kRansAlphabet * 2u);
        for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
            out.push_back(static_cast<uint8_t>(m.freq[s] & 0xFFu));
            out.push_back(static_cast<uint8_t>((m.freq[s] >> 8) & 0xFFu));
        }
    }
}

inline Status rans_deserialize_table(
    const uint8_t* ptr, size_t len, bool sparse, RansModel& out) noexcept {
    if (!ptr) return Status::NullPointer;
    out.freq.fill(0u);
    out.cdf.fill(0u);
    out.packed_lut.fill(0u);
    out.num_nonzero = 0u;

    if (sparse) {
        if (len < 2u) return Status::TruncatedInput;
        const uint32_t nnz = static_cast<uint32_t>(ptr[0]) |
                             (static_cast<uint32_t>(ptr[1]) << 8);
        if (nnz == 0u || nnz > kRansAlphabet) return Status::CorruptModel;
        if (len != 2u + static_cast<size_t>(nnz) * 3u) return Status::CorruptModel;
        for (uint32_t i = 0u; i < nnz; ++i) {
            const uint8_t sym = ptr[2u + i * 3u];
            const uint16_t f  = static_cast<uint16_t>(
                static_cast<uint32_t>(ptr[3u + i * 3u]) |
                (static_cast<uint32_t>(ptr[4u + i * 3u]) << 8));
            if (f == 0u || f > kRansProbScale || out.freq[sym] != 0u) {
                return Status::CorruptModel;
            }
            out.freq[sym] = f;
        }
    } else {
        if (len != kRansAlphabet * 2u) return Status::CorruptModel;
        for (uint32_t s = 0u; s < kRansAlphabet; ++s) {
            const uint16_t f = static_cast<uint16_t>(
                static_cast<uint32_t>(ptr[s * 2u]) |
                (static_cast<uint32_t>(ptr[s * 2u + 1u]) << 8));
            if (f > kRansProbScale) return Status::CorruptModel;
            out.freq[s] = f;
        }
    }

    const Status st = rans_validate_model(out);
    if (st != Status::Ok) return st;
    rans_build_cdf_and_lut(out);
    return Status::Ok;
}

// Helper: exact popcount of bits strictly below lane (0..31).
W146D_HD inline uint32_t popc_below_u32(uint32_t mask, uint32_t lane) noexcept {
    const uint32_t lower = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    uint32_t v = mask & lower;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __popc(v);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(v));
#else
    uint32_t c = 0u;
    while (v) { v &= (v - 1u); ++c; }
    return c;
#endif
}

W146D_HD inline uint32_t popc_u32(uint32_t mask) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __popc(mask);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(mask));
#else
    uint32_t c = 0u;
    while (mask) { mask &= (mask - 1u); ++c; }
    return c;
#endif
}

// CPU bit-exact reference Wave32 interleaved rANS encoder (wire-identical to
// w146d_wave32_rans_encode_kernel on gfx1100!).
//
// Wire layout of returned packet:
//   [RansPacketHeader (24 B)]
//   [Serialized freq table (table_len B; 0 if bypassed)]
//   [If bypassed: raw_len bytes verbatim]
//   [Else: 32 x uint32_t final lane states (128 B) + stream_len bytes]
inline Status wave32_rans_encode_cpu(
    const uint8_t* raw,
    size_t raw_len,
    std::vector<uint8_t>& packet_out,
    RansEncodeStats* stats_out = nullptr)
{
    if (raw_len > 0u && !raw) return Status::NullPointer;
    if (raw_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return Status::InvalidShape;
    }

    const uint32_t crc = (raw_len > 0u) ? crc32_ieee(raw, raw_len) : 0u;
    RansEncodeStats stats{};
    stats.raw_bytes = raw_len;
    stats.checksum  = crc;

    if (raw_len == 0u) {
        RansPacketHeader hdr{};
        hdr.magic      = kRansMagic;
        hdr.raw_len    = 0u;
        hdr.stream_len = 0u;
        hdr.table_len  = 0u;
        hdr.checksum   = 0u;
        hdr.flags      = kRansFlagBypassRaw;
        packet_out.assign(sizeof(hdr), 0u);
        std::memcpy(packet_out.data(), &hdr, sizeof(hdr));
        stats.total_wire_bytes  = sizeof(hdr);
        stats.bypassed          = true;
        stats.compression_ratio = 1.0;
        if (stats_out) *stats_out = stats;
        return Status::Ok;
    }

    RansModel model{};
    Status st = rans_build_model(raw, raw_len, model);
    if (st != Status::Ok) return st;

    bool sparse = false;
    std::vector<uint8_t> table_buf;
    rans_serialize_table(model, sparse, table_buf);

    // 32-lane interleaved LIFO single-stream encode (strictly reverse stripe order).
    std::array<uint32_t, kRansLanes> states{};
    states.fill(kRansLowerBound);
    std::vector<uint8_t> stream;
    stream.reserve(raw_len + 64u);

    uint32_t max_state = kRansLowerBound;
    const size_t full_stripes = raw_len / kRansLanes;
    const size_t tail_len     = raw_len % kRansLanes;
    const size_t num_stripes  = full_stripes + (tail_len > 0u ? 1u : 0u);

    for (size_t rev = 0; rev < num_stripes; ++rev) {
        const size_t stripe_idx = num_stripes - 1u - rev;
        const size_t base       = stripe_idx * kRansLanes;
        const uint32_t active_lanes =
            (stripe_idx == full_stripes) ? static_cast<uint32_t>(tail_len) : kRansLanes;

        // Up to 2 renormalization passes matching exact gfx1100 Wave32 ballot order.
        for (int pass = 0; pass < 2; ++pass) {
            uint32_t mask = 0u;
            for (uint32_t l = 0u; l < active_lanes; ++l) {
                const uint8_t sym = raw[base + l];
                const uint32_t xmax = kRansXmaxUnit * static_cast<uint32_t>(model.freq[sym]);
                if (states[l] >= xmax) {
                    mask |= (1u << l);
                }
            }
            if (mask == 0u) break;
            const uint32_t emitted = popc_u32(mask);
            const size_t cursor = stream.size();
            stream.resize(cursor + emitted);
            for (uint32_t l = 0u; l < active_lanes; ++l) {
                if ((mask & (1u << l)) != 0u) {
                    const uint32_t rank = popc_below_u32(mask, l);
                    stream[cursor + rank] = static_cast<uint8_t>(states[l] & 0xFFu);
                    states[l] >>= 8;
                }
            }
        }

        // Exact symbol coding step per active lane.
        for (uint32_t l = 0u; l < active_lanes; ++l) {
            const uint8_t sym = raw[base + l];
            const uint32_t f  = model.freq[sym];
            const uint32_t c  = model.cdf[sym];
            if (f == 0u) return Status::CorruptModel;
            const uint32_t x  = states[l];
            const uint32_t q  = x / f;
            const uint32_t r  = x - q * f;
            const uint32_t nx = (q << kRansProbBits) + r + c;
            states[l] = nx;
            if (nx > max_state) max_state = nx;
        }
    }

    const size_t state_bytes = kRansLanes * sizeof(uint32_t); // 128 B
    const size_t encoded_body = table_buf.size() + state_bytes + stream.size();

    // Fail-closed bypass: incompressible data never expands payload body!
    const bool bypass = (encoded_body >= raw_len);
    stats.max_state_seen = max_state;
    stats.bypassed       = bypass;

    packet_out.clear();
    RansPacketHeader hdr{};
    hdr.magic    = kRansMagic;
    hdr.raw_len  = static_cast<uint32_t>(raw_len);
    hdr.checksum = crc;

    if (bypass) {
        hdr.stream_len = static_cast<uint32_t>(raw_len);
        hdr.table_len  = 0u;
        hdr.flags      = kRansFlagBypassRaw;
        packet_out.resize(sizeof(hdr) + raw_len);
        std::memcpy(packet_out.data(), &hdr, sizeof(hdr));
        std::memcpy(packet_out.data() + sizeof(hdr), raw, raw_len);
        stats.table_bytes       = 0u;
        stats.stream_bytes      = raw_len;
        stats.state_bytes       = 0u;
        stats.total_wire_bytes  = sizeof(hdr) + raw_len;
        stats.compression_ratio = 1.0;
    } else {
        hdr.stream_len = static_cast<uint32_t>(stream.size());
        hdr.table_len  = static_cast<uint32_t>(table_buf.size());
        hdr.flags      = sparse ? kRansFlagSparseTable : 0u;
        packet_out.resize(sizeof(hdr) + table_buf.size() + state_bytes + stream.size());
        size_t off = 0u;
        std::memcpy(packet_out.data() + off, &hdr, sizeof(hdr));
        off += sizeof(hdr);
        std::memcpy(packet_out.data() + off, table_buf.data(), table_buf.size());
        off += table_buf.size();
        std::memcpy(packet_out.data() + off, states.data(), state_bytes);
        off += state_bytes;
        if (!stream.empty()) {
            std::memcpy(packet_out.data() + off, stream.data(), stream.size());
        }
        stats.table_bytes       = table_buf.size();
        stats.stream_bytes      = stream.size();
        stats.state_bytes       = state_bytes;
        stats.total_wire_bytes  = packet_out.size();
        stats.compression_ratio = static_cast<double>(raw_len) /
                                  static_cast<double>(packet_out.size());
    }

    if (stats_out) *stats_out = stats;
    return Status::Ok;
}

// CPU bit-exact reference Wave32 interleaved rANS decoder.
inline Status wave32_rans_decode_cpu(
    const uint8_t* packet,
    size_t packet_len,
    std::vector<uint8_t>& raw_out,
    bool* was_bypassed = nullptr)
{
    if (!packet || packet_len < sizeof(RansPacketHeader)) return Status::TruncatedInput;
    RansPacketHeader hdr{};
    std::memcpy(&hdr, packet, sizeof(hdr));
    if (hdr.magic != kRansMagic) return Status::CorruptModel;

    const bool bypass = (hdr.flags & kRansFlagBypassRaw) != 0u;
    const bool sparse = (hdr.flags & kRansFlagSparseTable) != 0u;
    if (was_bypassed) *was_bypassed = bypass;

    if (hdr.raw_len == 0u) {
        if (!bypass || hdr.stream_len != 0u || hdr.table_len != 0u) return Status::CorruptModel;
        raw_out.clear();
        return Status::Ok;
    }

    if (bypass) {
        if (hdr.table_len != 0u || hdr.stream_len != hdr.raw_len) return Status::CorruptModel;
        if (packet_len != sizeof(hdr) + static_cast<size_t>(hdr.raw_len)) {
            return Status::TruncatedInput;
        }
        raw_out.assign(packet + sizeof(hdr), packet + sizeof(hdr) + hdr.raw_len);
        const uint32_t crc = crc32_ieee(raw_out.data(), raw_out.size());
        if (crc != hdr.checksum) return Status::ChecksumMismatch;
        return Status::Ok;
    }

    const size_t state_bytes = kRansLanes * sizeof(uint32_t);
    const size_t expected_len = sizeof(hdr) + static_cast<size_t>(hdr.table_len) +
                                state_bytes + static_cast<size_t>(hdr.stream_len);
    if (packet_len != expected_len) return Status::TruncatedInput;

    size_t off = sizeof(hdr);
    RansModel model{};
    Status st = rans_deserialize_table(packet + off, hdr.table_len, sparse, model);
    if (st != Status::Ok) return st;
    off += hdr.table_len;

    std::array<uint32_t, kRansLanes> states{};
    std::memcpy(states.data(), packet + off, state_bytes);
    off += state_bytes;

    const uint8_t* stream = packet + off;
    size_t cursor = static_cast<size_t>(hdr.stream_len);

    raw_out.assign(hdr.raw_len, 0u);
    const size_t full_stripes = hdr.raw_len / kRansLanes;
    const size_t tail_len     = hdr.raw_len % kRansLanes;
    const size_t num_stripes  = full_stripes + (tail_len > 0u ? 1u : 0u);

    for (size_t stripe_idx = 0; stripe_idx < num_stripes; ++stripe_idx) {
        const size_t base = stripe_idx * kRansLanes;
        const uint32_t active_lanes =
            (stripe_idx == full_stripes) ? static_cast<uint32_t>(tail_len) : kRansLanes;

        // 1. Decode symbol using packed 16 KiB LUT (single lookup per lane).
        for (uint32_t l = 0u; l < active_lanes; ++l) {
            const uint32_t x    = states[l];
            const uint32_t slot = x & (kRansProbScale - 1u);
            const uint32_t e    = model.packed_lut[slot];
            const uint8_t  sym  = rans_lut_sym(e);
            const uint32_t f    = rans_lut_freq(e);
            const uint32_t c    = rans_lut_cdf(e);
            raw_out[base + l]   = sym;
            states[l]           = f * (x >> kRansProbBits) + (slot - c);
        }

        // 2. Exact reverse renormalization passes (pass 1: < L>>8; pass 0: < L).
        for (int pass = 1; pass >= 0; --pass) {
            const uint32_t thr = (pass == 1) ? kRansRenormPass1Thr : kRansLowerBound;
            uint32_t mask = 0u;
            for (uint32_t l = 0u; l < active_lanes; ++l) {
                if (states[l] < thr) {
                    mask |= (1u << l);
                }
            }
            if (mask == 0u) continue;
            const uint32_t needed = popc_u32(mask);
            if (cursor < needed) return Status::TruncatedInput;
            cursor -= needed;
            for (uint32_t l = 0u; l < active_lanes; ++l) {
                if ((mask & (1u << l)) != 0u) {
                    const uint32_t rank = popc_below_u32(mask, l);
                    states[l] = (states[l] << 8) | static_cast<uint32_t>(stream[cursor + rank]);
                }
            }
        }
    }

    if (cursor != 0u) return Status::CorruptModel;
    for (uint32_t l = 0u; l < kRansLanes; ++l) {
        if (states[l] != kRansLowerBound) return Status::CorruptModel;
    }

    const uint32_t crc = crc32_ieee(raw_out.data(), raw_out.size());
    if (crc != hdr.checksum) return Status::ChecksumMismatch;
    return Status::Ok;
}

// ============================================================================
// PILLAR 2 — N101-H96A: Slow-79 1-Scalar Kahan Residual (FP16_ERRFB)
//                       + Fast-689 BLK-INT8(s=2^e)
// ============================================================================

inline constexpr int    kGdpLayers          = 32;
inline constexpr int    kGdpHeadsPerLayer   = 24;
inline constexpr int    kGdpTotalHeads      = kGdpLayers * kGdpHeadsPerLayer; // 768
inline constexpr int    kGdpSlowHeads       = 79;
inline constexpr int    kGdpFastHeads       = kGdpTotalHeads - kGdpSlowHeads; // 689
inline constexpr int    kGdpDk              = 128;
inline constexpr int    kGdpDv              = 128; // B=4 audited 32x24x128x128
inline constexpr int    kGdpBatchSlots      = 4;
inline constexpr int    kBlkInt8Block       = 64;
inline constexpr int    kBlkInt8MinExp      = -112;
inline constexpr int    kBlkInt8MaxExp      = 118;
inline constexpr int    kBlkInt8MaxMag      = 127;

// Exact B=4 state footprint proof (32 x 24 x 128 x 128, B = 4):
inline constexpr size_t kElemsPerHeadB4     =
    static_cast<size_t>(kGdpBatchSlots) * kGdpDk * kGdpDv; // 65,536
inline constexpr size_t kFp16StateBytesTotal =
    static_cast<size_t>(kGdpTotalHeads) * kElemsPerHeadB4 * sizeof(uint16_t); // 100,663,296 B = 96.00 MiB
inline constexpr size_t kSlow79Fp16MainBytes =
    static_cast<size_t>(kGdpSlowHeads) * kElemsPerHeadB4 * sizeof(uint16_t);  // 10,354,688 B = 9.875 MiB
inline constexpr size_t kFast689BlkInt8Bytes =
    static_cast<size_t>(kGdpFastHeads) * kElemsPerHeadB4 +
    (static_cast<size_t>(kGdpFastHeads) * kElemsPerHeadB4) / kBlkInt8Block;   // 45,859,840 B = 43.7353515625 MiB
inline constexpr size_t kHetMainStateBytes   =
    kSlow79Fp16MainBytes + kFast689BlkInt8Bytes;                              // 56,214,528 B = 53.6103515625 MiB
// Optional persisted Kahan residual side-buffer for slow-79 heads (0 B if register-resident):
inline constexpr size_t kSlow79KahanCarryFp16Bytes = kSlow79Fp16MainBytes;    // 10,354,688 B = 9.875 MiB
inline constexpr size_t kSlow79KahanCarryFp32Bytes = kSlow79Fp16MainBytes * 2u; // 20,709,376 B = 19.75 MiB

static_assert(kGdpTotalHeads == 768, "Total GDP heads must be 768");
static_assert(kGdpSlowHeads + kGdpFastHeads == kGdpTotalHeads, "79 + 689 == 768");
static_assert(kFp16StateBytesTotal == 100663296u, "B=4 FP16 baseline must be 96.00 MiB");
static_assert(kHetMainStateBytes == 56214528u, "N101-H96A main state must be 53.6103515625 MiB");
static_assert(kHetMainStateBytes * 10000u / kFp16StateBytesTotal == 5584u,
              "N101-H96A main state must be 55.84% of FP16 (-44.16%)");

inline constexpr double kFp16StateMiB   =
    static_cast<double>(kFp16StateBytesTotal) / (1024.0 * 1024.0);
inline constexpr double kHetMainStateMiB =
    static_cast<double>(kHetMainStateBytes) / (1024.0 * 1024.0);
inline constexpr double kHetStateReductionPct =
    100.0 * (1.0 - static_cast<double>(kHetMainStateBytes) /
                   static_cast<double>(kFp16StateBytesTotal));

// Exact 1-scalar Kahan compensated FP16 recurrence step (FP16_ERRFB):
//   Recurrence: S_t = lambda * S_{t-1} + u_t
//   Delta form avoids cancellation when lambda in [0.9990, 0.9999]:
//     x = (lambda - 1.0f) * s + u
//     y = x - c
//     t_f16 = rn_fp16(s + y)
//     c_new = (t_f16 - s) - y
//     s_new = t_f16
// Fail-closed: returns false on non-finite input/output without corrupting state.
W146D_HD inline bool kahan_fp16_step(
    uint16_t& s_fp16,
    float&    c_carry,
    float     lambda,
    float     u_in) noexcept
{
    if (!is_finite_f32(lambda) || !is_finite_f32(u_in) || !is_finite_f32(c_carry)) {
        return false;
    }
    const float s = fp16_to_f32(s_fp16);
    if (!is_finite_f32(s)) return false;

    const float decay_delta = (lambda - 1.0f) * s;
    const float x = decay_delta + u_in;
    const float y = x - c_carry;
    const float sum_f32 = s + y;
    const uint16_t t_fp16 = f32_to_fp16(sum_f32);
    const float t = fp16_to_f32(t_fp16);
    if (!is_finite_f32(t)) return false;

    const float c_new = (t - s) - y;
    if (!is_finite_f32(c_new)) return false;

    s_fp16  = t_fp16;
    c_carry = c_new;
    return true;
}

// Variant with FP16-stored residual carry (2 B state + 2 B carry per element).
W146D_HD inline bool kahan_fp16_step_c16(
    uint16_t& s_fp16,
    uint16_t& c_fp16,
    float     lambda,
    float     u_in) noexcept
{
    float c = fp16_to_f32(c_fp16);
    if (!kahan_fp16_step(s_fp16, c, lambda, u_in)) return false;
    const uint16_t cn = f32_to_fp16(c);
    if (!is_finite_f32(fp16_to_f32(cn))) return false;
    c_fp16 = cn;
    return true;
}

// BLK-INT8(s=2^e) encode/decode for a single 64-element row (fast-689 heads).
W146D_HD inline Status blk_int8_pow2_encode_row(
    const float* in_row,
    int8_t*      out_q,
    int8_t&      out_exp2) noexcept
{
    if (!in_row || !out_q) return Status::NullPointer;

    float max_abs = 0.0f;
    for (int i = 0; i < kBlkInt8Block; ++i) {
        const float v = in_row[i];
        if (!is_finite_f32(v)) return Status::NonFiniteInput;
        const float a = (v < 0.0f) ? -v : v;
        if (a > max_abs) max_abs = a;
    }

    if (max_abs == 0.0f) {
        out_exp2 = static_cast<int8_t>(kBlkInt8MinExp);
        for (int i = 0; i < kBlkInt8Block; ++i) out_q[i] = 0;
        return Status::Ok;
    }

    // Smallest power-of-2 scale s = 2^e such that max_abs / s <= 127.0f.
    const float need_scale = max_abs * (1.0f / 127.0f);
    // Compute ceil(log2(need_scale)) portably via IEEE-754 exponent bits.
    uint32_t nb = 0u;
    std::memcpy(&nb, &need_scale, sizeof(nb));
    int exp2 = static_cast<int>((nb >> 23) & 0xFFu) - 127;
    if ((nb & 0x007FFFFFu) != 0u) ++exp2;

    if (exp2 > kBlkInt8MaxExp) return Status::NonFiniteInput; // fail-closed overflow
    if (exp2 < kBlkInt8MinExp) exp2 = kBlkInt8MinExp;

    const float inv_scale = pow2_f32(-exp2);
    if (!is_finite_f32(inv_scale)) return Status::NonFiniteInput;

    out_exp2 = static_cast<int8_t>(exp2);
    for (int i = 0; i < kBlkInt8Block; ++i) {
        const float scaled = in_row[i] * inv_scale;
        if (!is_finite_f32(scaled)) return Status::NonFiniteInput;
        float qf = rint_even_f32(scaled);
        if (qf > static_cast<float>(kBlkInt8MaxMag))  qf = static_cast<float>(kBlkInt8MaxMag);
        if (qf < static_cast<float>(-kBlkInt8MaxMag)) qf = static_cast<float>(-kBlkInt8MaxMag);
        out_q[i] = static_cast<int8_t>(static_cast<int>(qf));
    }
    return Status::Ok;
}

W146D_HD inline Status blk_int8_pow2_decode_row(
    const int8_t* in_q,
    int8_t        in_exp2,
    float*        out_row) noexcept
{
    if (!in_q || !out_row) return Status::NullPointer;
    const int e = static_cast<int>(in_exp2);
    if (e < -126 || e > 127) return Status::InvalidParam;
    const float scale = pow2_f32(e);
    if (!is_finite_f32(scale)) return Status::NonFiniteInput;
    for (int i = 0; i < kBlkInt8Block; ++i) {
        out_row[i] = static_cast<float>(in_q[i]) * scale;
    }
    return Status::Ok;
}

// Fast-689 BLK-INT8(s=2^e) recurrence step on one 64-element row:
//   S_t = lambda * S_{t-1} + u_t
W146D_HD inline Status blk_int8_pow2_step_row(
    int8_t*      q_row,
    int8_t&      exp2_io,
    float        lambda,
    const float* u_row) noexcept
{
    if (!q_row || !u_row) return Status::NullPointer;
    if (!is_finite_f32(lambda)) return Status::NonFiniteInput;
    const int e = static_cast<int>(exp2_io);
    if (e < -126 || e > 127) return Status::InvalidParam;

    const float scale = pow2_f32(e);
    float tmp[kBlkInt8Block];
    for (int i = 0; i < kBlkInt8Block; ++i) {
        const float u = u_row[i];
        if (!is_finite_f32(u)) return Status::NonFiniteInput;
        const float v = lambda * (static_cast<float>(q_row[i]) * scale) + u;
        if (!is_finite_f32(v)) return Status::NonFiniteInput;
        tmp[i] = v;
    }
    return blk_int8_pow2_encode_row(tmp, q_row, exp2_io);
}

// ============================================================================
// PILLAR 3 — V20-C1: Whittle-Index RMAB B=4 Prefix-Aware Cache & Batch Scheduler
// Zero-allocation hot path, O(1) hash lookup, O(log N) indexed min-heap eviction,
// O(1) intrusive FIFO starvation-free fairness aging.
// ============================================================================

struct WhittleConfig {
    double prefill_base_cost_s  = 0.004;   // fixed launch/first-chunk overhead (s)
    double prefill_tok_per_s    = 7000.0;  // cold chunked prefill rate (W143 anchor)
    double decode_tok_per_s     = 40.36;   // per-slot decode throughput (161.44 / 4)
    double ring_decay_per_s     = 1.0 / 16.0; // 1 / tau_ring (tau_ring = 16 s)
    double hazard_ema_alpha     = 0.35;    // EMA smoothing for inter-arrival hazard
    double min_dt_s             = 0.05;    // clamp to prevent hazard blowup
    double default_hazard_per_s = 0.05;    // cold prior hazard
    double aging_alpha          = 0.25;    // quadratic fairness wait boost weight
    double starvation_deadline_s = 60.0;   // hard fairness deadline (0 starvation)
    double shared_prefix_bonus  = 0.35;    // B=4 co-scheduling affinity bonus
};

struct PrefixCacheEntry {
    uint64_t prefix_hash      = 0u;
    uint32_t token_len        = 0u;
    uint64_t byte_size        = 0u;
    double   hazard_rate      = 0.05;
    double   last_access_s    = 0.0;
    double   log_whittle_key  = 0.0;   // log(lambda * C_prefill / B) + ring_decay * last_access
    uint32_t ref_count        = 0u;
    int32_t  heap_pos         = -1;    // -1 when pinned or unused
    int32_t  hash_next        = -1;    // chaining within fixed pool
    bool     valid            = false;
};

struct BatchJob {
    uint64_t job_id           = 0u;
    uint64_t prefix_hash      = 0u;
    uint32_t prefix_tokens    = 0u;
    uint32_t remaining_tokens = 0u;
    double   enqueue_s        = 0.0;
    double   last_whittle     = 0.0;
    bool     prefix_live      = false;
    bool     active           = false;
};

// Closed-form prefill cost helper C_prefill(L).
inline double whittle_prefill_cost(uint32_t token_len, const WhittleConfig& cfg) noexcept {
    return cfg.prefill_base_cost_s +
           static_cast<double>(token_len) / std::max(cfg.prefill_tok_per_s, 1.0);
}

// Closed-form cache-retention Whittle index:
//   W_cache(i, now) = [lambda_i * exp(-decay * (now - last_access)) * C_prefill(L_i)] / max(B_i, 1)
inline double whittle_cache_index(
    uint32_t token_len,
    uint64_t byte_size,
    double   hazard_rate,
    double   age_s,
    const WhittleConfig& cfg) noexcept
{
    const double safe_age    = std::max(age_s, 0.0);
    const double safe_hazard = std::max(hazard_rate, 1e-12);
    const double safe_bytes  = static_cast<double>(std::max<uint64_t>(byte_size, 1u));
    const double cost        = whittle_prefill_cost(token_len, cfg);
    return (safe_hazard * std::exp(-cfg.ring_decay_per_s * safe_age) * cost) / safe_bytes;
}

// Closed-form log-domain time-invariant Whittle key (strictly monotonic with W_cache).
inline double whittle_log_key(
    uint32_t token_len,
    uint64_t byte_size,
    double   hazard_rate,
    double   last_access_s,
    const WhittleConfig& cfg) noexcept
{
    const double safe_hazard = std::max(hazard_rate, 1e-12);
    const double safe_bytes  = static_cast<double>(std::max<uint64_t>(byte_size, 1u));
    const double cost        = whittle_prefill_cost(token_len, cfg);
    return std::log(safe_hazard * cost / safe_bytes) + cfg.ring_decay_per_s * last_access_s;
}

// Closed-form B=4 batch-admission Whittle subsidy index (marginal eviction-hazard
// saved per decode-second, plus starvation-free fairness aging).
inline double whittle_batch_index(
    const BatchJob& job,
    double now_s,
    double live_hazard_rate,
    const WhittleConfig& cfg) noexcept
{
    const double wait_s   = std::max(now_s - job.enqueue_s, 0.0);
    const double rem_dec  = std::max(static_cast<double>(job.remaining_tokens), 1.0) /
                            std::max(cfg.decode_tok_per_s, 1.0);
    const double pref_sav = job.prefix_live ? whittle_prefill_cost(job.prefix_tokens, cfg) : 0.0;
    const double h_evict  = job.prefix_live ? std::max(live_hazard_rate, cfg.default_hazard_per_s) : 0.0;
    const double base_idx = (h_evict * pref_sav) / rem_dec;

    // Smooth quadratic aging + hard priority floor past starvation_deadline_s.
    const double deadline = std::max(cfg.starvation_deadline_s, 1e-3);
    const double ratio    = wait_s / deadline;
    double fair_boost     = cfg.aging_alpha * ratio * ratio;
    if (wait_s >= deadline) {
        fair_boost += 1e6 + wait_s; // guarantees 0 starvation
    }
    return base_idx + fair_boost;
}

// Zero-allocation fixed-capacity RMAB Whittle Prefix Cache & B=4 Batch Scheduler.
// Capacity MUST be a power of two.
template <size_t CacheCapacity = 256u, size_t MaxQueue = 64u>
class WhittlePrefixScheduler {
    static_assert((CacheCapacity & (CacheCapacity - 1u)) == 0u && CacheCapacity >= 4u,
                  "CacheCapacity must be a power of two >= 4");
    static_assert(MaxQueue >= 4u, "MaxQueue must be >= 4");

public:
    explicit WhittlePrefixScheduler(const WhittleConfig& cfg = WhittleConfig{}) noexcept
        : cfg_(cfg) {
        reset();
    }

    void reset() noexcept {
        buckets_.fill(-1);
        entries_.fill(PrefixCacheEntry{});
        heap_.fill(-1);
        heap_size_ = 0u;
        live_bytes_ = 0u;
        free_top_ = static_cast<int32_t>(CacheCapacity);
        for (size_t i = 0; i < CacheCapacity; ++i) {
            free_stack_[i] = static_cast<int32_t>(CacheCapacity - 1u - i);
        }
        queue_.fill(BatchJob{});
        queue_count_ = 0u;
        evictions_ = 0u;
        hits_ = 0u;
        misses_ = 0u;
    }

    void set_byte_budget(uint64_t budget_bytes) noexcept { byte_budget_ = budget_bytes; }
    uint64_t byte_budget() const noexcept { return byte_budget_; }
    uint64_t live_bytes() const noexcept { return live_bytes_; }
    size_t   live_entries() const noexcept { return CacheCapacity - static_cast<size_t>(free_top_); }
    size_t   evictable_count() const noexcept { return heap_size_; }
    uint64_t evictions() const noexcept { return evictions_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }

    // O(1) lookup without mutating hazard/LRU.
    bool contains(uint64_t prefix_hash) const noexcept {
        return find_slot(prefix_hash) >= 0;
    }

    double current_whittle_index(uint64_t prefix_hash, double now_s) const noexcept {
        const int32_t slot = find_slot(prefix_hash);
        if (slot < 0) return 0.0;
        const auto& e = entries_[static_cast<size_t>(slot)];
        return whittle_cache_index(e.token_len, e.byte_size, e.hazard_rate,
                                   now_s - e.last_access_s, cfg_);
    }

    // O(1) lookup + O(log N) min-heap key update on cache hit.
    bool touch(uint64_t prefix_hash, double now_s) noexcept {
        const int32_t slot = find_slot(prefix_hash);
        if (slot < 0) {
            ++misses_;
            return false;
        }
        ++hits_;
        auto& e = entries_[static_cast<size_t>(slot)];
        const double dt = std::max(now_s - e.last_access_s, cfg_.min_dt_s);
        const double inst_h = 1.0 / dt;
        e.hazard_rate = (1.0 - cfg_.hazard_ema_alpha) * e.hazard_rate +
                        cfg_.hazard_ema_alpha * inst_h;
        e.last_access_s   = now_s;
        e.log_whittle_key = whittle_log_key(
            e.token_len, e.byte_size, e.hazard_rate, e.last_access_s, cfg_);
        if (e.heap_pos >= 0) {
            heap_update(e.heap_pos);
        }
        return true;
    }

    // Pin/unpin an entry during active B=4 execution (O(log N) heap remove/insert).
    bool pin(uint64_t prefix_hash) noexcept {
        const int32_t slot = find_slot(prefix_hash);
        if (slot < 0) return false;
        auto& e = entries_[static_cast<size_t>(slot)];
        if (e.ref_count == 0u && e.heap_pos >= 0) {
            heap_remove(e.heap_pos);
        }
        ++e.ref_count;
        return true;
    }

    bool unpin(uint64_t prefix_hash) noexcept {
        const int32_t slot = find_slot(prefix_hash);
        if (slot < 0) return false;
        auto& e = entries_[static_cast<size_t>(slot)];
        if (e.ref_count == 0u) return false;
        --e.ref_count;
        if (e.ref_count == 0u && e.heap_pos < 0) {
            heap_push(slot);
        }
        return true;
    }

    // Insert or refresh a cached prefix; evicts lowest Whittle-index unpinned entries
    // until byte_budget_ and slot capacity allow admission. Zero heap allocation.
    Status admit(
        uint64_t prefix_hash,
        uint32_t token_len,
        uint64_t byte_size,
        double   now_s,
        double   prior_hazard = -1.0) noexcept
    {
        if (byte_size == 0u) return Status::InvalidParam;
        if (byte_budget_ > 0u && byte_size > byte_budget_) return Status::CapacityFull;

        const int32_t existing = find_slot(prefix_hash);
        if (existing >= 0) {
            touch(prefix_hash, now_s);
            return Status::Ok;
        }

        // Evict lowest Whittle-index unpinned entries until room exists.
        while (free_top_ == 0 ||
               (byte_budget_ > 0u && live_bytes_ + byte_size > byte_budget_)) {
            if (!evict_one_lowest()) return Status::CapacityFull;
        }

        const int32_t slot = free_stack_[static_cast<size_t>(--free_top_)];
        auto& e = entries_[static_cast<size_t>(slot)];
        e = PrefixCacheEntry{};
        e.prefix_hash     = prefix_hash;
        e.token_len       = token_len;
        e.byte_size       = byte_size;
        e.hazard_rate     = (prior_hazard > 0.0) ? prior_hazard : cfg_.default_hazard_per_s;
        e.last_access_s   = now_s;
        e.log_whittle_key = whittle_log_key(
            e.token_len, e.byte_size, e.hazard_rate, e.last_access_s, cfg_);
        e.valid           = true;

        const size_t b = bucket_for(prefix_hash);
        e.hash_next = buckets_[b];
        buckets_[b] = slot;
        live_bytes_ += byte_size;
        heap_push(slot);
        return Status::Ok;
    }

    // Evict exactly one unpinned entry with minimum Whittle index (O(log N)).
    bool evict_one_lowest(uint64_t* evicted_hash = nullptr) noexcept {
        if (heap_size_ == 0u) return false;
        const int32_t slot = heap_[0];
        auto& e = entries_[static_cast<size_t>(slot)];
        if (evicted_hash) *evicted_hash = e.prefix_hash;
        heap_remove(0);
        hash_remove(slot);
        live_bytes_ -= e.byte_size;
        e = PrefixCacheEntry{};
        free_stack_[static_cast<size_t>(free_top_++)] = slot;
        ++evictions_;
        return true;
    }

    // Enqueue a pending job for B=4 Whittle batch admission.
    Status enqueue_job(const BatchJob& job) noexcept {
        if (queue_count_ >= MaxQueue) return Status::CapacityFull;
        for (size_t i = 0; i < MaxQueue; ++i) {
            if (!queue_[i].active) {
                queue_[i] = job;
                queue_[i].active = true;
                ++queue_count_;
                return Status::Ok;
            }
        }
        return Status::CapacityFull;
    }

    size_t pending_jobs() const noexcept { return queue_count_; }

    // Select up to k <= 4 jobs maximizing shared live-prefix Whittle value while
    // strictly honoring starvation_deadline_s. Zero heap allocations.
    size_t select_batch_b4(
        double now_s,
        std::array<BatchJob, 4>& out_batch,
        size_t max_b = 4u) noexcept
    {
        const size_t k = std::min<size_t>(max_b, 4u);
        size_t picked = 0u;
        std::array<uint64_t, 4> chosen_hashes{};

        // Refresh live status and base Whittle index once per pass.
        for (size_t i = 0; i < MaxQueue; ++i) {
            if (!queue_[i].active) continue;
            const int32_t cslot = find_slot(queue_[i].prefix_hash);
            queue_[i].prefix_live = (cslot >= 0);
            const double h = (cslot >= 0)
                ? entries_[static_cast<size_t>(cslot)].hazard_rate
                : cfg_.default_hazard_per_s;
            queue_[i].last_whittle = whittle_batch_index(queue_[i], now_s, h, cfg_);
        }

        while (picked < k && queue_count_ > 0u) {
            int32_t best_i = -1;
            double  best_score = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < MaxQueue; ++i) {
                if (!queue_[i].active) continue;
                double score = queue_[i].last_whittle;
                // Affinity bonus for co-scheduling jobs sharing a live prefix already chosen.
                if (queue_[i].prefix_live) {
                    for (size_t p = 0; p < picked; ++p) {
                        if (chosen_hashes[p] == queue_[i].prefix_hash) {
                            score += cfg_.shared_prefix_bonus *
                                     (1.0 + std::max(score, 0.0));
                            break;
                        }
                    }
                }
                if (best_i < 0 || score > best_score ||
                    (score == best_score && queue_[i].job_id < queue_[static_cast<size_t>(best_i)].job_id)) {
                    best_i = static_cast<int32_t>(i);
                    best_score = score;
                }
            }
            if (best_i < 0) break;
            out_batch[picked] = queue_[static_cast<size_t>(best_i)];
            chosen_hashes[picked] = out_batch[picked].prefix_hash;
            queue_[static_cast<size_t>(best_i)].active = false;
            --queue_count_;
            ++picked;
        }
        return picked;
    }

private:
    static constexpr size_t kBucketMask = CacheCapacity - 1u;

    static size_t bucket_for(uint64_t key) noexcept {
        // SplitMix64 finalizer for low-collision open-chain distribution.
        key ^= key >> 30;
        key *= 0xBF58476D1CE4E5B9ULL;
        key ^= key >> 27;
        key *= 0x94D049BB133111EBULL;
        key ^= key >> 31;
        return static_cast<size_t>(key) & kBucketMask;
    }

    int32_t find_slot(uint64_t prefix_hash) const noexcept {
        int32_t cur = buckets_[bucket_for(prefix_hash)];
        while (cur >= 0) {
            const auto& e = entries_[static_cast<size_t>(cur)];
            if (e.valid && e.prefix_hash == prefix_hash) return cur;
            cur = e.hash_next;
        }
        return -1;
    }

    void hash_remove(int32_t target_slot) noexcept {
        const size_t b = bucket_for(entries_[static_cast<size_t>(target_slot)].prefix_hash);
        int32_t cur = buckets_[b];
        int32_t prev = -1;
        while (cur >= 0) {
            if (cur == target_slot) {
                const int32_t next = entries_[static_cast<size_t>(cur)].hash_next;
                if (prev < 0) buckets_[b] = next;
                else entries_[static_cast<size_t>(prev)].hash_next = next;
                entries_[static_cast<size_t>(cur)].hash_next = -1;
                return;
            }
            prev = cur;
            cur = entries_[static_cast<size_t>(cur)].hash_next;
        }
    }

    bool heap_less(int32_t pos_a, int32_t pos_b) const noexcept {
        const auto& ea = entries_[static_cast<size_t>(heap_[static_cast<size_t>(pos_a)])];
        const auto& eb = entries_[static_cast<size_t>(heap_[static_cast<size_t>(pos_b)])];
        if (ea.log_whittle_key != eb.log_whittle_key) {
            return ea.log_whittle_key < eb.log_whittle_key;
        }
        return ea.prefix_hash < eb.prefix_hash;
    }

    void heap_swap(int32_t a, int32_t b) noexcept {
        const int32_t sa = heap_[static_cast<size_t>(a)];
        const int32_t sb = heap_[static_cast<size_t>(b)];
        heap_[static_cast<size_t>(a)] = sb;
        heap_[static_cast<size_t>(b)] = sa;
        entries_[static_cast<size_t>(sa)].heap_pos = b;
        entries_[static_cast<size_t>(sb)].heap_pos = a;
    }

    void heap_sift_up(int32_t pos) noexcept {
        while (pos > 0) {
            const int32_t parent = (pos - 1) >> 1;
            if (!heap_less(pos, parent)) break;
            heap_swap(pos, parent);
            pos = parent;
        }
    }

    void heap_sift_down(int32_t pos) noexcept {
        const int32_t n = static_cast<int32_t>(heap_size_);
        for (;;) {
            const int32_t l = (pos << 1) + 1;
            const int32_t r = l + 1;
            int32_t smallest = pos;
            if (l < n && heap_less(l, smallest)) smallest = l;
            if (r < n && heap_less(r, smallest)) smallest = r;
            if (smallest == pos) break;
            heap_swap(pos, smallest);
            pos = smallest;
        }
    }

    void heap_update(int32_t pos) noexcept {
        heap_sift_up(pos);
        heap_sift_down(pos);
    }

    void heap_push(int32_t slot) noexcept {
        const int32_t pos = static_cast<int32_t>(heap_size_++);
        heap_[static_cast<size_t>(pos)] = slot;
        entries_[static_cast<size_t>(slot)].heap_pos = pos;
        heap_sift_up(pos);
    }

    void heap_remove(int32_t pos) noexcept {
        const int32_t last_pos = static_cast<int32_t>(--heap_size_);
        const int32_t removed_slot = heap_[static_cast<size_t>(pos)];
        entries_[static_cast<size_t>(removed_slot)].heap_pos = -1;
        if (pos < last_pos) {
            const int32_t moved_slot = heap_[static_cast<size_t>(last_pos)];
            heap_[static_cast<size_t>(pos)] = moved_slot;
            entries_[static_cast<size_t>(moved_slot)].heap_pos = pos;
            heap_update(pos);
        }
    }

    WhittleConfig cfg_{};
    uint64_t      byte_budget_ = 0u;
    uint64_t      live_bytes_  = 0u;
    std::array<int32_t, CacheCapacity>          buckets_{};
    std::array<PrefixCacheEntry, CacheCapacity> entries_{};
    std::array<int32_t, CacheCapacity>          free_stack_{};
    int32_t                                     free_top_ = 0;
    std::array<int32_t, CacheCapacity>          heap_{};
    size_t                                      heap_size_ = 0u;
    std::array<BatchJob, MaxQueue>              queue_{};
    size_t                                      queue_count_ = 0u;
    uint64_t                                    evictions_ = 0u;
    uint64_t                                    hits_ = 0u;
    uint64_t                                    misses_ = 0u;
};

}  // namespace w146d
}  // namespace nemochonk
}  // namespace hf
