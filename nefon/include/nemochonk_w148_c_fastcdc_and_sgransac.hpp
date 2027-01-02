#pragma once

// ============================================================================
// WAVE-148-C:
//   Pillar 1 — ZOOM30-1 Exact FastCDC (Gear Rolling Hash + Dual-Mask
//              Normalized Chunking, avg=1024, nc=2) with GDP-H3
//              Boundary Re-Anchoring Guard & Coalesced Reuse Accounting.
//   Pillar 2 — ZOOM30-3 Exact Savitzky-Golay (MGS QR Pseudoinverse) +
//              Huber-IRLS + RANSAC_300 Spike-Proof Telemetry Filters.
//
// Pure C++20 header-only foundation (flat layout under nefon/include/,
// zero CUDA/HIP deps, zero <regex>, Clang-strict
// -Wall -Wextra -Werror -Wpedantic clean).
//
// Opt-in flags (default "0" in settings_registry.hpp):
//   - NEFON_PREFIX_FASTCDC_CHUNK1K
//   - NEFON_TELEMETRY_SG_RANSAC_FILTER
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w148c.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w148c {

// ---- Deterministic SplitMix64 PRNG (matching N111-Z30 audit) ----
class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr double next_double() noexcept {
        constexpr double kInv53 = 1.0 / 9007199254740992.0; // 2^-53
        return static_cast<double>(next_u64() >> 11) * kInv53;
    }

    constexpr size_t randrange(size_t bound) noexcept {
        return bound > 0 ? static_cast<size_t>(next_u64() % static_cast<uint64_t>(bound)) : 0u;
    }

    double normal() noexcept {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double u1 = next_double();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = next_double();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }

private:
    uint64_t state_;
};

// ============================================================================
// Pillar 1: ZOOM30-1 Exact FastCDC (Gear + Dual-Mask Normalized)
// ============================================================================

inline constexpr uint64_t kGearTableSeed = 0xFCDC3001CAFEBABEULL;
inline constexpr uint32_t kDefaultMinChunk = 256u;
inline constexpr uint32_t kDefaultAvgChunk = 1024u;
inline constexpr uint32_t kDefaultMaxChunk = 4096u;
inline constexpr uint32_t kDefaultNcBits = 2u;
inline constexpr uint32_t kDefaultKbWarmupTokens = 256u;
inline constexpr uint32_t kDefaultMetaTokCost = 16u;

// GDP-H3 boundary re-anchoring operating guard constants.
inline constexpr uint32_t kGdpH3MinAllowedAvgChunk = 512u;
inline constexpr uint32_t kOperatingBandMinAvgChunk = 1024u;
inline constexpr uint32_t kOperatingBandMaxAvgChunk = 2048u;

// 16 tokens * 4 bytes/token = 64 left shifts flush all older Gear bits.
inline constexpr size_t kGearWarmTokens = 16u;

using GearTable = std::array<uint64_t, 256>;

constexpr GearTable build_gear_table(uint64_t seed = kGearTableSeed) noexcept {
    SplitMix64 rng(seed);
    GearTable table{};
    for (size_t i = 0; i < 256u; ++i) {
        table[i] = rng.next_u64();
    }
    return table;
}

inline constexpr GearTable kDefaultGearTable = build_gear_table();

// Distributed upper-bit Gear mask with `bits` ones spread across bits [63..16]
// so adjacent left-shifts remain decorrelated.
constexpr uint64_t make_distributed_gear_mask(uint32_t bits) noexcept {
    if (bits == 0u) return 0ULL;
    if (bits > 32u) bits = 32u;
    constexpr uint32_t kSpan = 48u;
    uint64_t mask = 0ULL;
    for (uint32_t i = 0u; i < bits; ++i) {
        const uint32_t pos = 63u - ((i * kSpan) / bits);
        mask |= (uint64_t{1} << pos);
    }
    return mask;
}

// Reference 4-byte-per-token little-endian Gear rolling step over full uint32_t token ID.
constexpr uint64_t roll_token_u32_naive(uint64_t fp, uint32_t tok, const GearTable& g) noexcept {
    fp = (fp << 1) + g[tok & 0xFFu];
    fp = (fp << 1) + g[(tok >> 8) & 0xFFu];
    fp = (fp << 1) + g[(tok >> 16) & 0xFFu];
    fp = (fp << 1) + g[(tok >> 24) & 0xFFu];
    return fp;
}

// Algebraically identical modulo 2^64 to roll_token_u32_naive, breaking the
// serial dependency chain on `fp` to a single shift+add per token while
// issuing all four L1 Gear table lookups in parallel.
constexpr uint64_t roll_token_u32(uint64_t fp, uint32_t tok, const GearTable& g) noexcept {
    return (fp << 4)
         + (g[tok & 0xFFu] << 3)
         + (g[(tok >> 8) & 0xFFu] << 2)
         + (g[(tok >> 16) & 0xFFu] << 1)
         + g[(tok >> 24) & 0xFFu];
}

// Fast exact XXH/SplitMix64-style 64-bit content-addressed chunk digest.
inline uint64_t chunk_digest_u64(const uint32_t* tokens, size_t len) noexcept {
    constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
    constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
    constexpr uint64_t kPrime3 = 0x165667B19E3779F9ULL;
    constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

    uint64_t h = kPrime5 + static_cast<uint64_t>(len) * kPrime1;
    size_t i = 0;
    while (i + 2u <= len) {
        const uint64_t lane = static_cast<uint64_t>(tokens[i])
                            | (static_cast<uint64_t>(tokens[i + 1u]) << 32);
        uint64_t k = lane * kPrime2;
        k = (k << 31) | (k >> 33);
        k *= kPrime1;
        h ^= k;
        h = ((h << 27) | (h >> 37)) * kPrime1 + kPrime3;
        i += 2u;
    }
    if (i < len) {
        const uint64_t k = static_cast<uint64_t>(tokens[i]) * kPrime1;
        h ^= k;
        h = ((h << 11) | (h >> 53)) * kPrime2;
    }
    // SplitMix64 finalizer avalanche.
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

enum class FastCdcStatus : uint8_t {
    Ok = 0,
    RejectTinyAvgChunk = 1,
    RejectOutOfOperatingBand = 2,
    RejectInvalidBounds = 3,
    RejectInvalidNcBits = 4
};

constexpr const char* fastcdc_status_name(FastCdcStatus s) noexcept {
    switch (s) {
        case FastCdcStatus::Ok: return "ok";
        case FastCdcStatus::RejectTinyAvgChunk: return "reject_tiny_avg_chunk_lt_512";
        case FastCdcStatus::RejectOutOfOperatingBand: return "reject_avg_chunk_outside_1024_2048";
        case FastCdcStatus::RejectInvalidBounds: return "reject_invalid_chunk_bounds";
        case FastCdcStatus::RejectInvalidNcBits: return "reject_invalid_nc_bits";
    }
    return "unknown";
}

struct FastCdcConfig {
    uint32_t min_chunk = kDefaultMinChunk;
    uint32_t avg_chunk = kDefaultAvgChunk;
    uint32_t max_chunk = kDefaultMaxChunk;
    uint32_t nc_bits = kDefaultNcBits;
    bool normalized = true;
    bool enforce_gdph3_guard = true;
    uint32_t k_b_warmup_tokens = kDefaultKbWarmupTokens;
    uint32_t meta_tok_cost = kDefaultMetaTokCost;
};

struct ChunkSpan {
    size_t start = 0;
    size_t end = 0;
    constexpr size_t length() const noexcept { return end - start; }
};

struct FastCdcResult {
    FastCdcStatus status = FastCdcStatus::Ok;
    std::vector<ChunkSpan> chunks;
    uint64_t mask_s = 0ULL;
    uint64_t mask_l = 0ULL;
    constexpr bool ok() const noexcept { return status == FastCdcStatus::Ok; }
};

constexpr FastCdcStatus validate_fastcdc_config(const FastCdcConfig& cfg) noexcept {
    if (cfg.nc_bits > 8u) {
        return FastCdcStatus::RejectInvalidNcBits;
    }
    if (cfg.enforce_gdph3_guard) {
        // Hard-reject tiny chunks that collapse to ~0% net reuse under k_b=256..512.
        if (cfg.avg_chunk < kGdpH3MinAllowedAvgChunk) {
            return FastCdcStatus::RejectTinyAvgChunk;
        }
        if (cfg.avg_chunk < kOperatingBandMinAvgChunk ||
            cfg.avg_chunk > kOperatingBandMaxAvgChunk) {
            return FastCdcStatus::RejectOutOfOperatingBand;
        }
    }
    if (cfg.min_chunk == 0u || cfg.avg_chunk < 2u ||
        cfg.min_chunk > cfg.avg_chunk || cfg.avg_chunk > cfg.max_chunk) {
        return FastCdcStatus::RejectInvalidBounds;
    }
    return FastCdcStatus::Ok;
}

// Dual-mask normalized (or unnormalized when cfg.normalized == false) FastCDC
// chunker over uint32_t token streams. O(N) total time, O(1) state per token.
inline FastCdcResult fastcdc_chunk_tokens(
    const uint32_t* tokens,
    size_t n,
    const FastCdcConfig& cfg = FastCdcConfig{},
    const GearTable& gear = kDefaultGearTable) {
    FastCdcResult res;
    res.status = validate_fastcdc_config(cfg);
    if (res.status != FastCdcStatus::Ok) {
        return res;
    }

    const uint32_t m_raw = static_cast<uint32_t>(
        std::llround(std::log2(static_cast<double>(std::max<uint32_t>(2u, cfg.avg_chunk)))));
    const uint32_t m = std::max<uint32_t>(1u, m_raw);
    if (cfg.normalized) {
        const uint32_t bits_s = std::min<uint32_t>(30u, m + cfg.nc_bits);
        const uint32_t bits_l = (m > cfg.nc_bits) ? (m - cfg.nc_bits) : 1u;
        res.mask_s = make_distributed_gear_mask(bits_s);
        res.mask_l = make_distributed_gear_mask(bits_l);
    } else {
        res.mask_s = make_distributed_gear_mask(m);
        res.mask_l = res.mask_s;
    }

    if (n == 0u || tokens == nullptr) {
        return res;
    }

    const size_t min_c = static_cast<size_t>(cfg.min_chunk);
    const size_t avg_c = static_cast<size_t>(cfg.avg_chunk);
    const size_t max_c = static_cast<size_t>(cfg.max_chunk);
    const uint64_t mask_s = res.mask_s;
    const uint64_t mask_l = res.mask_l;

    res.chunks.reserve((n / std::max<size_t>(1u, avg_c)) + 8u);

    size_t start = 0u;
    while (start < n) {
        const size_t remaining = n - start;
        if (remaining <= min_c) {
            res.chunks.push_back(ChunkSpan{start, n});
            break;
        }
        const size_t end_max = start + std::min(max_c, remaining);
        const size_t normal_pos = start + std::min(avg_c, remaining);
        size_t pos = start + min_c;

        // Warm Gear fingerprint using at most kGearWarmTokens preceding `pos`
        // (16 tokens * 4 shifts = 64 bits completely flushed).
        uint64_t fp = 0ULL;
        const size_t warm_start = (pos > start + kGearWarmTokens) ? (pos - kGearWarmTokens) : start;
        for (size_t i = warm_start; i < pos; ++i) {
            fp = roll_token_u32(fp, tokens[i], gear);
        }

        size_t cut = end_max;
        if (cfg.normalized) {
            bool found = false;
            while (pos < normal_pos) {
                fp = roll_token_u32(fp, tokens[pos], gear);
                ++pos;
                if ((fp & mask_s) == 0ULL) {
                    cut = pos;
                    found = true;
                    break;
                }
            }
            if (!found) {
                while (pos < end_max) {
                    fp = roll_token_u32(fp, tokens[pos], gear);
                    ++pos;
                    if ((fp & mask_l) == 0ULL) {
                        cut = pos;
                        break;
                    }
                }
            }
        } else {
            while (pos < end_max) {
                fp = roll_token_u32(fp, tokens[pos], gear);
                ++pos;
                if ((fp & mask_s) == 0ULL) {
                    cut = pos;
                    break;
                }
            }
        }

        res.chunks.push_back(ChunkSpan{start, cut});
        start = cut;
    }

    return res;
}

inline std::vector<ChunkSpan> fixed_chunk_tokens(size_t n, uint32_t block_size = 64u) {
    std::vector<ChunkSpan> out;
    if (n == 0u || block_size == 0u) return out;
    const size_t bs = static_cast<size_t>(block_size);
    out.reserve((n + bs - 1u) / bs);
    for (size_t i = 0u; i < n; i += bs) {
        out.push_back(ChunkSpan{i, std::min(i + bs, n)});
    }
    return out;
}

struct ChunkSizeStats {
    double mean = 0.0;
    double stddev = 0.0;
    double cv = 0.0;
    size_t min_len = 0;
    size_t max_len = 0;
    size_t count = 0;
};

inline ChunkSizeStats compute_chunk_size_stats(const std::vector<ChunkSpan>& chunks) noexcept {
    ChunkSizeStats s;
    s.count = chunks.size();
    if (chunks.empty()) return s;
    size_t min_l = chunks[0].length();
    size_t max_l = min_l;
    double sum = 0.0;
    for (const auto& c : chunks) {
        const size_t l = c.length();
        sum += static_cast<double>(l);
        if (l < min_l) min_l = l;
        if (l > max_l) max_l = l;
    }
    const double mean = sum / static_cast<double>(chunks.size());
    double var_sum = 0.0;
    for (const auto& c : chunks) {
        const double d = static_cast<double>(c.length()) - mean;
        var_sum += d * d;
    }
    const double stddev = std::sqrt(var_sum / static_cast<double>(chunks.size()));
    s.mean = mean;
    s.stddev = stddev;
    s.cv = (mean > 0.0) ? (stddev / mean) : 0.0;
    s.min_len = min_l;
    s.max_len = max_l;
    return s;
}

struct ChunkReuseMetrics {
    size_t total_tokens = 0;
    size_t raw_hit_tokens = 0;
    size_t net_per_chunk_tokens = 0;
    size_t net_coalesced_tokens = 0;
    size_t hit_chunks = 0;
    size_t total_chunks = 0;
    size_t resync_events = 0;
    size_t hash_collisions_resolved = 0;
    double raw_hit_pct = 0.0;
    double net_per_chunk_pct = 0.0;
    double net_coalesced_pct = 0.0;
};

// Exact content-addressed chunk reuse calculator with GDP-H3 warmup accounting.
// Uses a flat open-chaining hash table over chunk_digest_u64 plus optional
// exact token-slice equality verification (zero silent hash collisions).
inline ChunkReuseMetrics eval_chunk_reuse(
    const uint32_t* base_tokens,
    size_t base_len,
    const std::vector<ChunkSpan>& base_chunks,
    const uint32_t* pert_tokens,
    size_t pert_len,
    const std::vector<ChunkSpan>& pert_chunks,
    uint32_t k_b_warmup = kDefaultKbWarmupTokens,
    uint32_t meta_tok_cost = kDefaultMetaTokCost,
    bool verify_exact_tokens = true) {
    ChunkReuseMetrics m;
    m.total_tokens = pert_len;
    m.total_chunks = pert_chunks.size();
    if (pert_len == 0u || pert_chunks.empty() || base_chunks.empty()) {
        return m;
    }

    // Power-of-two table size >= 2 * base_chunks.size().
    size_t cap = 16u;
    const size_t target = base_chunks.size() * 2u;
    while (cap < target) cap <<= 1u;
    const size_t cap_mask = cap - 1u;

    std::vector<int32_t> heads(cap, -1);
    std::vector<int32_t> next_node(base_chunks.size(), -1);
    std::vector<uint64_t> digests(base_chunks.size(), 0ULL);

    for (size_t idx = 0u; idx < base_chunks.size(); ++idx) {
        const ChunkSpan c = base_chunks[idx];
        const size_t clen = (c.end <= base_len && c.start <= c.end) ? c.length() : 0u;
        const uint64_t d = chunk_digest_u64(base_tokens + c.start, clen);
        digests[idx] = d;
        const size_t slot = static_cast<size_t>(d) & cap_mask;
        // Preserve earliest base index on duplicate chunks (matching Python dict insertion).
        bool dup = false;
        for (int32_t cur = heads[slot]; cur != -1; cur = next_node[static_cast<size_t>(cur)]) {
            if (digests[static_cast<size_t>(cur)] == d) {
                const ChunkSpan prev = base_chunks[static_cast<size_t>(cur)];
                if (!verify_exact_tokens ||
                    (prev.length() == clen &&
                     std::memcmp(base_tokens + prev.start, base_tokens + c.start,
                                 clen * sizeof(uint32_t)) == 0)) {
                    dup = true;
                    break;
                }
            }
        }
        if (!dup) {
            next_node[idx] = heads[slot];
            heads[slot] = static_cast<int32_t>(idx);
        }
    }

    int64_t prev_base_idx = -1;
    const size_t kb = static_cast<size_t>(k_b_warmup);
    const size_t meta = static_cast<size_t>(meta_tok_cost);

    for (const auto& c : pert_chunks) {
        const size_t clen = (c.end <= pert_len && c.start <= c.end) ? c.length() : 0u;
        const uint64_t d = chunk_digest_u64(pert_tokens + c.start, clen);
        const size_t slot = static_cast<size_t>(d) & cap_mask;

        int32_t match_idx = -1;
        for (int32_t cur = heads[slot]; cur != -1; cur = next_node[static_cast<size_t>(cur)]) {
            if (digests[static_cast<size_t>(cur)] == d) {
                const ChunkSpan bc = base_chunks[static_cast<size_t>(cur)];
                if (!verify_exact_tokens ||
                    (bc.length() == clen &&
                     std::memcmp(base_tokens + bc.start, pert_tokens + c.start,
                                 clen * sizeof(uint32_t)) == 0)) {
                    match_idx = cur;
                    break;
                } else {
                    ++m.hash_collisions_resolved;
                }
            }
        }

        if (match_idx >= 0) {
            m.raw_hit_tokens += clen;
            ++m.hit_chunks;
            const size_t pc_cost = kb + meta;
            if (clen > pc_cost) {
                m.net_per_chunk_tokens += (clen - pc_cost);
            }
            if (prev_base_idx < 0 || static_cast<int64_t>(match_idx) != prev_base_idx + 1) {
                ++m.resync_events;
                if (clen > pc_cost) {
                    m.net_coalesced_tokens += (clen - pc_cost);
                }
            } else {
                if (clen > meta) {
                    m.net_coalesced_tokens += (clen - meta);
                }
            }
            prev_base_idx = static_cast<int64_t>(match_idx);
        } else {
            prev_base_idx = -1;
        }
    }

    const double denom = static_cast<double>(std::max<size_t>(1u, pert_len));
    m.raw_hit_pct = 100.0 * static_cast<double>(m.raw_hit_tokens) / denom;
    m.net_per_chunk_pct = 100.0 * static_cast<double>(m.net_per_chunk_tokens) / denom;
    m.net_coalesced_pct = 100.0 * static_cast<double>(m.net_coalesced_tokens) / denom;
    return m;
}

// ============================================================================
// Pillar 2: ZOOM30-3 Exact Savitzky-Golay + Huber-IRLS + RANSAC_300 Telemetry
// ============================================================================

inline double factorial_double(size_t k) noexcept {
    double f = 1.0;
    for (size_t i = 2u; i <= k; ++i) {
        f *= static_cast<double>(i);
    }
    return f;
}

// Exact Savitzky-Golay FIR coefficients via Modified Gram-Schmidt QR
// pseudoinverse of the centered Vandermonde matrix A (W x (p+1)).
// Returns empty vector if parameters violate: odd W >= 3, p < W, m <= p.
inline std::vector<double> savgol_coeffs(size_t window, size_t polyorder, size_t deriv = 0u) {
    if (window < 3u || (window % 2u) != 1u || polyorder >= window || deriv > polyorder) {
        return {};
    }

    const size_t h = window / 2u;
    const size_t cols = polyorder + 1u;

    // Column-major Vandermonde matrix A[j][i] = (i - h)^j.
    std::vector<double> Q(cols * window, 0.0);
    std::vector<double> R(cols * cols, 0.0);
    for (size_t j = 0u; j < cols; ++j) {
        for (size_t i = 0u; i < window; ++i) {
            const double x = static_cast<double>(static_cast<int64_t>(i) - static_cast<int64_t>(h));
            double p = 1.0;
            for (size_t e = 0u; e < j; ++e) p *= x;
            Q[j * window + i] = p;
        }
    }

    // Modified Gram-Schmidt QR: A = Q * R.
    for (size_t j = 0u; j < cols; ++j) {
        double norm_sq = 0.0;
        const size_t col_j = j * window;
        for (size_t i = 0u; i < window; ++i) {
            const double v = Q[col_j + i];
            norm_sq += v * v;
        }
        const double norm = std::sqrt(norm_sq);
        if (norm <= 1e-18 || !std::isfinite(norm)) {
            return {};
        }
        R[j * cols + j] = norm;
        const double inv = 1.0 / norm;
        for (size_t i = 0u; i < window; ++i) {
            Q[col_j + i] *= inv;
        }
        for (size_t k = j + 1u; k < cols; ++k) {
            const size_t col_k = k * window;
            double rjk = 0.0;
            for (size_t i = 0u; i < window; ++i) {
                rjk += Q[col_j + i] * Q[col_k + i];
            }
            R[j * cols + k] = rjk;
            for (size_t i = 0u; i < window; ++i) {
                Q[col_k + i] -= rjk * Q[col_j + i];
            }
        }
    }

    // Solve R^T y = e_deriv (row `deriv` of R^-1).
    std::vector<double> y(cols, 0.0);
    for (size_t i = 0u; i < cols; ++i) {
        double s = (i == deriv) ? 1.0 : 0.0;
        for (size_t k = 0u; k < i; ++k) {
            s -= R[k * cols + i] * y[k];
        }
        const double diag = R[i * cols + i];
        if (std::fabs(diag) <= 1e-18 || !std::isfinite(diag)) {
            return {};
        }
        y[i] = s / diag;
    }

    // Row `deriv` of A^+ = R^-1 Q^T equals y^T Q^T, scaled by deriv!.
    const double scale = factorial_double(deriv);
    std::vector<double> coeffs(window, 0.0);
    for (size_t i = 0u; i < window; ++i) {
        double acc = 0.0;
        for (size_t j = 0u; j < cols; ++j) {
            acc += y[j] * Q[j * window + i];
        }
        coeffs[i] = scale * acc;
    }
    return coeffs;
}

class SavGolFilter {
public:
    SavGolFilter() = default;

    explicit SavGolFilter(size_t window, size_t polyorder, size_t deriv = 0u)
        : window_(window),
          polyorder_(polyorder),
          deriv_(deriv),
          coeffs_(savgol_coeffs(window, polyorder, deriv)) {}

    bool valid() const noexcept { return !coeffs_.empty(); }
    size_t window() const noexcept { return window_; }
    size_t polyorder() const noexcept { return polyorder_; }
    size_t deriv() const noexcept { return deriv_; }
    size_t half_window() const noexcept { return window_ / 2u; }
    const std::vector<double>& coeffs() const noexcept { return coeffs_; }

    // Zero-allocation interior FIR convolution. Writes (n - window + 1) elements to `out`.
    // Returns number of samples written (0 if invalid or n < window).
    size_t apply(const double* in, size_t n, double* out) const noexcept {
        if (!valid() || in == nullptr || out == nullptr || n < window_) {
            return 0u;
        }
        const size_t w = window_;
        const size_t out_n = n - w + 1u;
        const double* c = coeffs_.data();
        for (size_t idx = 0u; idx < out_n; ++idx) {
            const double* x = in + idx;
            double acc = 0.0;
            for (size_t k = 0u; k < w; ++k) {
                acc += c[k] * x[k];
            }
            out[idx] = acc;
        }
        return out_n;
    }

    std::vector<double> apply_vec(const std::vector<double>& in) const {
        if (!valid() || in.size() < window_) return {};
        std::vector<double> out(in.size() - window_ + 1u, 0.0);
        (void)apply(in.data(), in.size(), out.data());
        return out;
    }

private:
    size_t window_ = 0u;
    size_t polyorder_ = 0u;
    size_t deriv_ = 0u;
    std::vector<double> coeffs_;
};

// Centered Moving Average baseline on valid interior [h .. n-h-1].
inline size_t moving_average_apply(
    const double* in, size_t n, size_t window, double* out) noexcept {
    if (in == nullptr || out == nullptr || window < 1u || (window % 2u) != 1u || n < window) {
        return 0u;
    }
    const size_t out_n = n - window + 1u;
    const double inv = 1.0 / static_cast<double>(window);
    double sum = 0.0;
    for (size_t k = 0u; k < window; ++k) sum += in[k];
    out[0] = sum * inv;
    for (size_t idx = 1u; idx < out_n; ++idx) {
        sum += in[idx + window - 1u] - in[idx - 1u];
        out[idx] = sum * inv;
    }
    return out_n;
}

inline double compute_median_inplace(double* buf, size_t n) noexcept {
    if (n == 0u) return 0.0;
    const size_t mid = n / 2u;
    std::nth_element(buf, buf + static_cast<std::ptrdiff_t>(mid), buf + static_cast<std::ptrdiff_t>(n));
    const double hi = buf[mid];
    if ((n % 2u) == 1u) {
        return hi;
    }
    const double lo = *std::max_element(buf, buf + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

// Consistent MAD scale estimator: max(1e-6, 1.4826 * median(|x - median(x)|)).
inline double sigma_mad(const double* vals, size_t n, std::vector<double>& scratch) {
    if (vals == nullptr || n == 0u) return 1e-6;
    scratch.resize(n);
    std::memcpy(scratch.data(), vals, n * sizeof(double));
    const double med = compute_median_inplace(scratch.data(), n);
    for (size_t i = 0u; i < n; ++i) {
        scratch[i] = std::fabs(vals[i] - med);
    }
    const double mad = compute_median_inplace(scratch.data(), n);
    const double s = 1.4826 * mad;
    return (s > 1e-6 && std::isfinite(s)) ? s : 1e-6;
}

struct LinearFitResult {
    double intercept = 0.0;
    double slope = 0.0;
    size_t inliers = 0u;
    size_t iterations = 0u;
    bool valid = false;

    constexpr double predict(double x) const noexcept { return intercept + slope * x; }
    constexpr bool would_trip_cliff(double x, double cliff) const noexcept {
        return valid && predict(x) > cliff;
    }
};

// Ordinary Least Squares (OLS) linear fit (centered for numerical stability).
inline LinearFitResult ols_linear_fit(const double* xs, const double* ys, size_t n) noexcept {
    LinearFitResult r;
    if (xs == nullptr || ys == nullptr || n < 2u) return r;
    double mx = 0.0;
    double my = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) return r;
        mx += xs[i];
        my += ys[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    mx *= inv_n;
    my *= inv_n;
    double sxx = 0.0;
    double sxy = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double dx = xs[i] - mx;
        sxx += dx * dx;
        sxy += dx * (ys[i] - my);
    }
    const double slope = (sxx > 1e-18) ? (sxy / sxx) : 0.0;
    const double intercept = my - slope * mx;
    if (!std::isfinite(slope) || !std::isfinite(intercept)) return r;
    r.intercept = intercept;
    r.slope = slope;
    r.inliers = n;
    r.iterations = 1u;
    r.valid = true;
    return r;
}

// Weighted Least Squares (WLS) helper.
inline LinearFitResult wls_linear_fit(
    const double* xs, const double* ys, const double* ws, size_t n) noexcept {
    double sw = 0.0;
    for (size_t i = 0u; i < n; ++i) sw += ws[i];
    if (sw <= 1e-18 || !std::isfinite(sw)) {
        return ols_linear_fit(xs, ys, n);
    }
    double mx = 0.0;
    double my = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        mx += ws[i] * xs[i];
        my += ws[i] * ys[i];
    }
    mx /= sw;
    my /= sw;
    double sxx = 0.0;
    double sxy = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double dx = xs[i] - mx;
        sxx += ws[i] * dx * dx;
        sxy += ws[i] * dx * (ys[i] - my);
    }
    LinearFitResult r;
    const double slope = (sxx > 1e-18) ? (sxy / sxx) : 0.0;
    const double intercept = my - slope * mx;
    if (!std::isfinite(slope) || !std::isfinite(intercept)) return r;
    r.intercept = intercept;
    r.slope = slope;
    r.inliers = n;
    r.valid = true;
    return r;
}

// Exact Huber-IRLS (delta = k_huber * sigma_MAD), OLS-initialized.
inline LinearFitResult huber_irls_fit(
    const double* xs,
    const double* ys,
    size_t n,
    double k_huber = 1.345,
    size_t max_iter = 50u,
    double tol = 1e-9) {
    LinearFitResult fit = ols_linear_fit(xs, ys, n);
    if (!fit.valid) return fit;

    std::vector<double> res(n, 0.0);
    std::vector<double> ws(n, 1.0);
    std::vector<double> scratch;
    scratch.reserve(n);

    double b = fit.intercept;
    double m = fit.slope;
    size_t iters = 0u;
    for (size_t it = 1u; it <= max_iter; ++it) {
        iters = it;
        for (size_t i = 0u; i < n; ++i) {
            res[i] = ys[i] - (b + m * xs[i]);
        }
        const double sigma = sigma_mad(res.data(), n, scratch);
        const double delta = k_huber * sigma;
        for (size_t i = 0u; i < n; ++i) {
            const double ar = std::fabs(res[i]);
            ws[i] = (ar <= delta) ? 1.0 : (delta / ar);
        }
        const LinearFitResult nf = wls_linear_fit(xs, ys, ws.data(), n);
        if (!nf.valid) break;
        const double diff = std::max(std::fabs(nf.intercept - b), std::fabs(nf.slope - m));
        b = nf.intercept;
        m = nf.slope;
        if (diff < tol) break;
    }

    fit.intercept = b;
    fit.slope = m;
    fit.inliers = n;
    fit.iterations = iters;
    fit.valid = std::isfinite(b) && std::isfinite(m);
    return fit;
}

// Deterministic SplitMix64 RANSAC linear fit + consensus-inlier OLS refit.
// Zero heap allocations in the entire routine (single O(N) refit pass at end).
inline LinearFitResult ransac_linear_fit(
    const double* xs,
    const double* ys,
    size_t n,
    double inlier_thresh = 1.2,
    size_t n_trials = 300u,
    uint64_t seed = 0x3003AA115AC00001ULL) noexcept {
    LinearFitResult out;
    if (xs == nullptr || ys == nullptr || n < 2u || inlier_thresh <= 0.0) {
        return out;
    }

    SplitMix64 rng(seed);
    size_t best_count = 0u;
    double best_mse = std::numeric_limits<double>::infinity();
    double best_b = 0.0;
    double best_m = 0.0;
    bool has_best = false;

    for (size_t trial = 0u; trial < n_trials; ++trial) {
        const size_t i = rng.randrange(n);
        size_t j = rng.randrange(n - 1u);
        if (j >= i) ++j;

        const double xi = xs[i];
        const double yi = ys[i];
        const double xj = xs[j];
        const double yj = ys[j];
        if (!std::isfinite(xi) || !std::isfinite(yi) ||
            !std::isfinite(xj) || !std::isfinite(yj)) {
            continue;
        }
        const double dx = xj - xi;
        if (std::fabs(dx) < 1e-12) continue;

        const double m = (yj - yi) / dx;
        const double b = yi - m * xi;
        if (!std::isfinite(m) || !std::isfinite(b)) continue;

        size_t cnt = 0u;
        double sq_err = 0.0;
        for (size_t idx = 0u; idx < n; ++idx) {
            const double err = ys[idx] - (b + m * xs[idx]);
            if (std::fabs(err) <= inlier_thresh) {
                ++cnt;
                sq_err += err * err;
            }
        }
        const double mse = (cnt > 0u) ? (sq_err / static_cast<double>(cnt))
                                      : std::numeric_limits<double>::infinity();
        if (!has_best || cnt > best_count || (cnt == best_count && mse < best_mse)) {
            has_best = true;
            best_count = cnt;
            best_mse = mse;
            best_b = b;
            best_m = m;
        }
    }

    if (has_best && best_count >= 2u) {
        // Zero-allocation two-pass OLS refit on consensus inliers.
        double mx = 0.0;
        double my = 0.0;
        size_t cnt = 0u;
        for (size_t idx = 0u; idx < n; ++idx) {
            if (std::fabs(ys[idx] - (best_b + best_m * xs[idx])) <= inlier_thresh) {
                mx += xs[idx];
                my += ys[idx];
                ++cnt;
            }
        }
        if (cnt >= 2u) {
            const double inv_c = 1.0 / static_cast<double>(cnt);
            mx *= inv_c;
            my *= inv_c;
            double sxx = 0.0;
            double sxy = 0.0;
            for (size_t idx = 0u; idx < n; ++idx) {
                if (std::fabs(ys[idx] - (best_b + best_m * xs[idx])) <= inlier_thresh) {
                    const double dx = xs[idx] - mx;
                    sxx += dx * dx;
                    sxy += dx * (ys[idx] - my);
                }
            }
            const double m_ref = (sxx > 1e-18) ? (sxy / sxx) : 0.0;
            const double b_ref = my - m_ref * mx;
            if (std::isfinite(m_ref) && std::isfinite(b_ref)) {
                out.intercept = b_ref;
                out.slope = m_ref;
                out.inliers = cnt;
                out.iterations = n_trials;
                out.valid = true;
                return out;
            }
        }
    }

    // Fail-safe OLS fallback if no valid consensus pair was found.
    LinearFitResult fb = ols_linear_fit(xs, ys, n);
    fb.inliers = 0u;
    fb.iterations = n_trials;
    return fb;
}

} // namespace w148c
} // namespace nemochonk
} // namespace hf
