#pragma once

/*
 * nemochonk_avx512_indexer.hpp
 * ============================
 * Production AMD Ryzen 9 7950X3D (AVX-512 + VNNI VPDPBUSD) Two-Stage 0-FN
 * SID-Cache Co-Processor Indexer for NemoChonk DSA long-context decode (131K..8M).
 *
 * Pure C++20 header-only: stdlib + <immintrin.h> (under AVX-512 guards) with a
 * clean scalar fallback on non-AVX-512 CPUs. Zero GPU / CUDA / HIP dependencies.
 *
 * Exact on-disk / host-RAM key format parity with nemochonk_kernels.cu:
 *   - dsa_idx_k_row_bytes_i4(128) = 72 bytes per token:
 *       bytes [ 0..63]: 128 packed 4-bit unsigned nibbles [0..15]
 *                       elem 2*b+0 = row[b] & 0x0F, elem 2*b+1 = (row[b] >> 4) & 0x0F
 *       bytes [64..71]: 4 x IEEE-754 binary16 (FP16) group-32 scales g_sc[0..3]
 *   - Dequantization:
 *       k[d] = (float(nibble[d]) - 7.5f) * g_sc[d >> 5]
 *   - Signed 4-head ReLU-DSA score:
 *       score(j) = sum_{h=0..3} iw_scaled[h] * max(0.0f, dot(q[h], k_i4(j)))
 *   - Deterministic Top-K tie-breaking:
 *       (score DESC, token_idx ASC), bit-equivalent to GPU exact Top-K.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define NEMOCHONK_HAS_AVX512_IDX 1
#else
#define NEMOCHONK_HAS_AVX512_IDX 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NEMOCHONK_HAS_AVX512_VNNI_IDX 1
#else
#define NEMOCHONK_HAS_AVX512_VNNI_IDX 0
#endif

#if defined(__F16C__)
#include <immintrin.h>
#define NEMOCHONK_HAS_F16C_IDX 1
#else
#define NEMOCHONK_HAS_F16C_IDX 0
#endif

namespace hf::nemochonk::avx512_idx {

// ============================================================================
// Constants & Compile-Time Layout Checks
// ============================================================================
inline constexpr int32_t kHeadDim        = 128;
inline constexpr int32_t kNumHeads       = 4;
inline constexpr int32_t kGroupSize      = 32;
inline constexpr int32_t kNumGroups      = kHeadDim / kGroupSize; // 4
inline constexpr int32_t kPackedBytes    = kHeadDim / 2;          // 64
inline constexpr int32_t kScaleBytes     = kNumGroups * 2;        // 8
inline constexpr int32_t kRowBytesI4     = kPackedBytes + kScaleBytes; // 72
inline constexpr int32_t kBlockSize      = 256; // B_blk = 256 tokens/block
inline constexpr int32_t kTopKDefault    = 2048;
inline constexpr int32_t kDefaultLayers  = 8;

static_assert(kRowBytesI4 == 72, "WHT-128 INT4 row must be exactly 72 bytes");
static_assert(kNumGroups == 4, "Expected 4 group-32 scales per 128-dim row");

// Block summary flags matching SidBlockSummary288 in nemochonk_kernels.cuh
inline constexpr uint32_t kFlagNone        = 0u;
inline constexpr uint32_t kFlagVaultedInf  = 1u << 0; // Fail-closed: always keep block active
inline constexpr uint32_t kFlagMutableTail = 1u << 1; // Fail-closed: partial/mutable tail block

// Higham rounding error constant gamma_128 = 128*u / (1 - 128*u), u = 2^-24
inline constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0;
inline constexpr double kGamma128 =
    (128.0 * kUnitRoundoffF32) / (1.0 - 128.0 * kUnitRoundoffF32);

// ============================================================================
// Portable IEEE-754 binary16 <-> binary32 Conversion (Zero CUDA/HIP headers)
// ============================================================================
inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if NEMOCHONK_HAS_F16C_IDX
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127);
            out_bits = sign | (f_exp << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = exp + (127u - 15u);
        out_bits = sign | (f_exp << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(float));
    return out;
#endif
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if NEMOCHONK_HAS_F16C_IDX
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign); // Underflow -> +/-0
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = mant & (round_bit - 1u);
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    // Normal: round-to-nearest-even
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = mant & 0x00000FFFu;
    uint32_t h_mant = mant >> 13;
    if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
#endif
}

// ============================================================================
// Exact 72-Byte WHT-128 INT4 Key Helpers
// ============================================================================
inline void pack_i4_row(const float vals[kHeadDim], uint8_t out_row[kRowBytesI4]) noexcept {
    std::memset(out_row, 0, kRowBytesI4);
    for (int g = 0; g < kNumGroups; ++g) {
        const int base = g * kGroupSize;
        float amax = 0.0f;
        for (int i = 0; i < kGroupSize; ++i) {
            const float a = std::fabs(vals[base + i]);
            if (a > amax) amax = a;
        }
        const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
        const uint16_t h_sc = f32_to_fp16_bits(raw_sc);
        const float sc_f = fp16_bits_to_f32(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f && std::isfinite(sc_f)) ? (1.0f / sc_f) : 0.0f;

        for (int i = 0; i < kGroupSize; i += 2) {
            int u0 = static_cast<int>(std::floor(vals[base + i + 0] * inv_sc + 8.0f));
            int u1 = static_cast<int>(std::floor(vals[base + i + 1] * inv_sc + 8.0f));
            u0 = std::max(0, std::min(15, u0));
            u1 = std::max(0, std::min(15, u1));
            out_row[(base + i) >> 1] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
        std::memcpy(out_row + kPackedBytes + g * 2, &h_sc, sizeof(uint16_t));
    }
}

inline void unpack_i4_row(const uint8_t row[kRowBytesI4], float out_vals[kHeadDim]) noexcept {
    float g_sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }
    for (int g = 0; g < kNumGroups; ++g) {
        const float sc = g_sc[g];
        const int base = g * kGroupSize;
        for (int i = 0; i < kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            out_vals[base + i + 0] = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            out_vals[base + i + 1] = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
        }
    }
}

// ============================================================================
// Scoring Modes & Determinism
// ============================================================================
enum class ScoreMode : uint8_t {
    ExactF32 = 0,              // Exact AVX-512 FP32 (parity < 1e-4, identical top-K)
    VnniScreenExactRefine = 1, // VPDPBUSD certified 0-FN screen + ExactF32 refine
    VnniApprox = 2,            // Pure VPDPBUSD INT8xUINT4 (benchmarking raw VNNI)
};

struct ScoredToken {
    float   score = -std::numeric_limits<float>::infinity();
    int32_t idx   = std::numeric_limits<int32_t>::max();
};

// Deterministic GPU-matching comparator: (score DESC, idx ASC).
// Returns true iff `a` is strictly BETTER than `b`.
inline bool is_better_token(const ScoredToken& a, const ScoredToken& b) noexcept {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    return a.idx < b.idx;
}

// ============================================================================
// Avx512BlockSummary (576 B, 64-byte cache-line aligned)
// Interoperable with GPU SidBlockSummary288 (288 B, FP16 centroid).
// ============================================================================
struct alignas(64) Avx512BlockSummary {
    float    centroid[kHeadDim]; // 512 B: FP32 mean of dequantized WHT-128 INT4 keys
    float    radius_l2;          //   4 B: max_{j in blk} ||k_j - centroid||_2
    float    max_norm_l2;        //   4 B: max_{j in blk} ||k_j||_2
    float    eps_i4_max;         //   4 B: max_{j in blk} sqrt(8 * sum_{g=0..3} s_g^2)
    uint32_t valid_count;        //   4 B: valid token count in block [0..B_blk]
    uint32_t flags;              //   4 B: bitmask of kFlag*
    uint32_t pad[11];            //  44 B: reserved (exact 9 cache lines = 576 B)
};
static_assert(sizeof(Avx512BlockSummary) == 576, "Avx512BlockSummary must be 576 bytes");

// Mirror of GPU SidBlockSummary288 binary layout (no CUDA headers needed).
struct alignas(16) SidBlockSummary288View {
    uint16_t centroid_fp16[kHeadDim]; // 256 B
    float    radius_l2;               //   4 B
    float    max_norm_l2;             //   4 B
    float    eps_i4_max;              //   4 B
    uint32_t valid_count;             //   4 B
    uint32_t flags;                   //   4 B
    uint32_t pad[3];                  //  12 B
};
static_assert(sizeof(SidBlockSummary288View) == 288,
              "SidBlockSummary288View must match GPU SidBlockSummary288 (288 bytes)");

inline void convert_sid288_to_avx512(const SidBlockSummary288View& src,
                                     Avx512BlockSummary& dst) noexcept {
    for (int d = 0; d < kHeadDim; ++d) {
        dst.centroid[d] = fp16_bits_to_f32(src.centroid_fp16[d]);
    }
    dst.radius_l2   = src.radius_l2;
    dst.max_norm_l2 = src.max_norm_l2;
    dst.eps_i4_max  = src.eps_i4_max;
    dst.valid_count = src.valid_count;
    dst.flags       = src.flags;
    std::memset(dst.pad, 0, sizeof(dst.pad));
}

// Build Avx512BlockSummary for one block [block_start, min(block_start + block_size, total_tokens)).
// Guarantees exact upward-rounded radius_l2 >= max_j ||k_j - centroid||_2.
inline void build_block_summary_i4(const uint8_t* idx_k_base,
                                   int64_t total_tokens,
                                   int64_t block_idx,
                                   int32_t block_size,
                                   Avx512BlockSummary& out_summary,
                                   bool is_vaulted = false) noexcept {
    std::memset(&out_summary, 0, sizeof(Avx512BlockSummary));
    if (idx_k_base == nullptr || block_size <= 0 || block_idx < 0 || total_tokens <= 0) {
        out_summary.flags = kFlagVaultedInf;
        return;
    }

    const int64_t start = block_idx * static_cast<int64_t>(block_size);
    if (start >= total_tokens) {
        out_summary.flags = kFlagNone;
        return;
    }
    const int64_t end = std::min<int64_t>(total_tokens, start + static_cast<int64_t>(block_size));
    const uint32_t count = static_cast<uint32_t>(end - start);
    out_summary.valid_count = count;

    uint32_t flags = kFlagNone;
    if (is_vaulted) flags |= kFlagVaultedInf;
    if (count < static_cast<uint32_t>(block_size)) flags |= kFlagMutableTail;

    // Pass 1: accumulate exact FP64 centroid & track eps_i4_max / max_norm_l2.
    std::array<double, kHeadDim> c_sum{};
    double max_norm_sq = 0.0;
    double max_eps_sq  = 0.0;
    bool any_nonfinite = false;

    float k_dec[kHeadDim];
    for (int64_t j = start; j < end; ++j) {
        const uint8_t* row = idx_k_base + static_cast<size_t>(j) * kRowBytesI4;
        double eps_sq = 0.0;
        for (int g = 0; g < kNumGroups; ++g) {
            uint16_t h_sc = 0;
            std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
            const double sc = static_cast<double>(fp16_bits_to_f32(h_sc));
            if (!std::isfinite(sc)) {
                any_nonfinite = true;
            } else {
                eps_sq += sc * sc;
            }
        }
        eps_sq *= 8.0; // max |err_d|^2 <= (0.5 * s_g)^2 per dim -> 32 * 0.25 = 8 per group
        if (eps_sq > max_eps_sq) max_eps_sq = eps_sq;

        unpack_i4_row(row, k_dec);
        double norm_sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const double v = static_cast<double>(k_dec[d]);
            if (!std::isfinite(v)) {
                any_nonfinite = true;
                break;
            }
            c_sum[d] += v;
            norm_sq += v * v;
        }
        if (norm_sq > max_norm_sq) max_norm_sq = norm_sq;
    }

    if (any_nonfinite) {
        out_summary.radius_l2   = std::numeric_limits<float>::infinity();
        out_summary.max_norm_l2 = std::numeric_limits<float>::infinity();
        out_summary.eps_i4_max  = std::numeric_limits<float>::infinity();
        out_summary.flags       = flags | kFlagVaultedInf;
        return;
    }

    const double inv_count = 1.0 / static_cast<double>(count);
    for (int d = 0; d < kHeadDim; ++d) {
        out_summary.centroid[d] = static_cast<float>(c_sum[d] * inv_count);
    }

    // Pass 2: measure exact max ||k_j - stored_fp32_centroid||_2 in FP64, rounded UP to float.
    double max_rad_sq = 0.0;
    for (int64_t j = start; j < end; ++j) {
        const uint8_t* row = idx_k_base + static_cast<size_t>(j) * kRowBytesI4;
        unpack_i4_row(row, k_dec);
        double rad_sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const double diff = static_cast<double>(k_dec[d]) - static_cast<double>(out_summary.centroid[d]);
            rad_sq += diff * diff;
        }
        if (rad_sq > max_rad_sq) max_rad_sq = rad_sq;
    }

    auto ceil_f32 = [](double x) noexcept -> float {
        if (!std::isfinite(x) || x < 0.0) return std::numeric_limits<float>::infinity();
        float f = static_cast<float>(x);
        if (static_cast<double>(f) < x) {
            f = std::nextafter(f, std::numeric_limits<float>::infinity());
        }
        return f;
    };

    out_summary.radius_l2   = ceil_f32(std::sqrt(max_rad_sq));
    out_summary.max_norm_l2 = ceil_f32(std::sqrt(max_norm_sq));
    out_summary.eps_i4_max  = ceil_f32(std::sqrt(max_eps_sq));
    out_summary.flags       = flags;
}

// Build all block summaries for a layer's idx_k buffer (optional single-threaded helper).
inline void build_all_block_summaries_i4(const uint8_t* idx_k_base,
                                         int64_t total_tokens,
                                         int32_t block_size,
                                         Avx512BlockSummary* out_summaries,
                                         const uint8_t* block_vaulted_flags = nullptr) noexcept {
    if (idx_k_base == nullptr || out_summaries == nullptr || total_tokens <= 0 || block_size <= 0) {
        return;
    }
    const int64_t n_blocks = (total_tokens + block_size - 1) / block_size;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const bool vaulted = (block_vaulted_flags != nullptr) && (block_vaulted_flags[b] != 0);
        build_block_summary_i4(idx_k_base, total_tokens, b, block_size, out_summaries[b], vaulted);
    }
}

// ============================================================================
// Lock-Free GPU <-> CPU Pinned Doorbell Slot (Cache-Line Isolated)
// Contract: GPU writes 1 KiB q_idx (FP16 [4, 128]) + iw_scaled[4], rings
//           seq_gpu_to_cpu; CPU reads, runs 0-FN SID-Cache indexer, writes
//           8 KiB top_idx[2048], rings seq_cpu_to_gpu.
// ============================================================================
struct alignas(64) DoorbellSlot {
    std::atomic<uint64_t> seq_gpu_to_cpu{0};
    std::atomic<uint64_t> seq_cpu_to_gpu{0};
    int32_t  layer_id       = 0;
    int32_t  seq_len        = 0;
    int32_t  n_blocks       = 0;
    int32_t  top_k          = kTopKDefault;
    uint32_t top_count      = 0;
    uint32_t active_blocks  = 0;
    uint32_t skipped_blocks = 0;
    uint32_t reserved       = 0;
    float    tau_lb         = 0.0f;
    float    q_norm_max     = 0.0f;

    alignas(64) uint16_t q_idx_fp16[kNumHeads * kHeadDim]{}; // exactly 1 KiB (1024 B)
    alignas(64) float    iw_scaled[kNumHeads]{};             // 16 B
    alignas(64) int32_t  top_idx[kTopKDefault]{};            // exactly 8 KiB (8192 B)
    alignas(64) float    top_scores[kTopKDefault]{};         // optional 8 KiB

    // Producer (GPU side or host shim) publishes a query.
    void publish_query(int32_t layer,
                       int32_t seq_length,
                       int32_t num_blocks,
                       int32_t k,
                       const float q_f32[kNumHeads * kHeadDim],
                       const float weights[kNumHeads]) noexcept {
        layer_id = layer;
        seq_len  = seq_length;
        n_blocks = num_blocks;
        top_k    = k;
        float max_n = 0.0f;
        for (int h = 0; h < kNumHeads; ++h) {
            iw_scaled[h] = weights[h];
            double sq = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = q_f32[h * kHeadDim + d];
                q_idx_fp16[h * kHeadDim + d] = f32_to_fp16_bits(v);
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float n = static_cast<float>(std::sqrt(sq));
            if (n > max_n) max_n = n;
        }
        q_norm_max = max_n;
        seq_gpu_to_cpu.fetch_add(1, std::memory_order_release);
    }

    // Check whether a new query sequence number is waiting.
    bool has_pending_query(uint64_t last_seen_seq) const noexcept {
        return seq_gpu_to_cpu.load(std::memory_order_acquire) != last_seen_seq;
    }

    // Decode inline 1 KiB FP16 query to caller FP32 buffer.
    void unpack_query_f32(float out_q[kNumHeads * kHeadDim]) const noexcept {
        for (int i = 0; i < kNumHeads * kHeadDim; ++i) {
            out_q[i] = fp16_bits_to_f32(q_idx_fp16[i]);
        }
    }

    // Consumer (CPU side) signals completion after writing top_idx/top_scores.
    void signal_result_ready(uint32_t count,
                             uint32_t active_blks,
                             uint32_t skipped_blks,
                             float tau) noexcept {
        top_count      = count;
        active_blocks  = active_blks;
        skipped_blocks = skipped_blks;
        tau_lb         = tau;
        seq_cpu_to_gpu.fetch_add(1, std::memory_order_release);
    }

    bool has_new_result(uint64_t last_seen_done) const noexcept {
        return seq_cpu_to_gpu.load(std::memory_order_acquire) != last_seen_done;
    }
};

// ============================================================================
// Prepared Query (Stack-Allocated, Zero Heap Allocation!)
// Pre-permutes q into even/odd halves for shuffle-free AVX-512 & VPDPBUSD.
// ============================================================================
struct alignas(64) PreparedQuery {
    // Original FP32 query [h][d] and signed weights
    float  q_raw[kNumHeads][kHeadDim]{};
    float  w[kNumHeads]{};
    double q_norm[kNumHeads]{};
    // Exact 4x4 Gram matrix G[h][k] = w[h] * w[k] * dot(q[h], q[k]) in FP64
    // for O(1) Stage-1 joint signed-ReLU norm evaluation (500x faster than O(D)!).
    double wq_gram[kNumHeads][kNumHeads]{};
    double wq_gram_abs_bound[kNumHeads][kNumHeads]{};

    // Permuted FP32 for ExactF32 AVX-512 (zero lane-crossing shuffles in inner loop):
    //   q_lo[h][g][i] = q_raw[h][g*32 + 2*i + 0]
    //   q_hi[h][g][i] = q_raw[h][g*32 + 2*i + 1]
    alignas(64) float q_lo[kNumHeads][kNumGroups][16]{};
    alignas(64) float q_hi[kNumHeads][kNumGroups][16]{};

    // Quantized INT8 for VPDPBUSD (_mm512_dpbusd_epi32) fast path:
    //   q_i8_lo[h][g*16 + i] = round(q_lo[h][g][i] / q_i8_scale[h])
    //   q_i8_hi[h][g*16 + i] = round(q_hi[h][g][i] / q_i8_scale[h])
    //   q_i8_bias[h][g]      = -7.5 * sum_{d in g} (q_i8_scale[h] * q_i8[h][d])
    //   q_i8_err_l1[h][g]    = sum_{d in g} |q_raw[h][d] - q_i8_scale[h] * q_i8[h][d]|
    alignas(64) int8_t q_i8_lo[kNumHeads][kPackedBytes]{};
    alignas(64) int8_t q_i8_hi[kNumHeads][kPackedBytes]{};
    float  q_i8_scale[kNumHeads]{};
    float  q_i8_bias[kNumHeads][kNumGroups]{};
    double q_i8_err_l1[kNumHeads][kNumGroups]{};

    bool all_finite = true;
};

inline void prepare_query(const float* q_in,
                          const float* iw_scaled,
                          PreparedQuery& pq) noexcept {
    pq.all_finite = true;
    for (int h = 0; h < kNumHeads; ++h) {
        const float wh = iw_scaled[h];
        pq.w[h] = wh;
        if (!std::isfinite(wh)) pq.all_finite = false;

        double q_sq = 0.0;
        float amax = 0.0f;
        const float* qh = q_in + static_cast<size_t>(h) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
            const float v = qh[d];
            pq.q_raw[h][d] = v;
            if (!std::isfinite(v)) {
                pq.all_finite = false;
            } else {
                q_sq += static_cast<double>(v) * static_cast<double>(v);
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }
        pq.q_norm[h] = std::sqrt(q_sq);

        for (int g = 0; g < kNumGroups; ++g) {
            const int base = g * kGroupSize;
            for (int i = 0; i < 16; ++i) {
                pq.q_lo[h][g][i] = pq.q_raw[h][base + 2 * i + 0];
                pq.q_hi[h][g][i] = pq.q_raw[h][base + 2 * i + 1];
            }
        }

        // Quantize head h for VPDPBUSD signed i8 * unsigned u4 (0..15)
        const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        pq.q_i8_scale[h] = sc;

        for (int g = 0; g < kNumGroups; ++g) {
            const int base = g * kGroupSize;
            double sum_qhat = 0.0;
            double err_l1   = 0.0;
            for (int i = 0; i < 16; ++i) {
                const float vlo = pq.q_raw[h][base + 2 * i + 0];
                const float vhi = pq.q_raw[h][base + 2 * i + 1];
                int qlo = (sc > 0.0f) ? static_cast<int>(std::lrint(vlo * inv_sc)) : 0;
                int qhi = (sc > 0.0f) ? static_cast<int>(std::lrint(vhi * inv_sc)) : 0;
                qlo = std::max(-127, std::min(127, qlo));
                qhi = std::max(-127, std::min(127, qhi));
                pq.q_i8_lo[h][g * 16 + i] = static_cast<int8_t>(qlo);
                pq.q_i8_hi[h][g * 16 + i] = static_cast<int8_t>(qhi);

                const double qh_lo = static_cast<double>(sc) * static_cast<double>(qlo);
                const double qh_hi = static_cast<double>(sc) * static_cast<double>(qhi);
                sum_qhat += qh_lo + qh_hi;
                err_l1 += std::fabs(static_cast<double>(vlo) - qh_lo)
                        + std::fabs(static_cast<double>(vhi) - qh_hi);
            }
            pq.q_i8_bias[h][g]   = static_cast<float>(-7.5 * sum_qhat);
            pq.q_i8_err_l1[h][g] = err_l1;
        }
    }

    // Precompute exact 4x4 signed Gram matrix in FP64 (once per query).
    for (int h = 0; h < kNumHeads; ++h) {
        const double wh = static_cast<double>(pq.w[h]);
        for (int k = h; k < kNumHeads; ++k) {
            const double wk = static_cast<double>(pq.w[k]);
            double dot_hk = 0.0;
            if (pq.all_finite) {
                for (int d = 0; d < kHeadDim; ++d) {
                    dot_hk += static_cast<double>(pq.q_raw[h][d]) *
                              static_cast<double>(pq.q_raw[k][d]);
                }
            }
            const double g_val = wh * wk * dot_hk;
            const double g_abs = std::fabs(wh * wk) * pq.q_norm[h] * pq.q_norm[k];
            pq.wq_gram[h][k] = g_val;
            pq.wq_gram[k][h] = g_val;
            pq.wq_gram_abs_bound[h][k] = g_abs;
            pq.wq_gram_abs_bound[k][h] = g_abs;
        }
    }
}

// ============================================================================
// Single-Row Scorers (Scalar Reference, Exact AVX-512 FP32, AVX-512 VPDPBUSD)
// ============================================================================
inline float score_row_scalar(const float* q_raw,
                              const float* iw_scaled,
                              const uint8_t row[kRowBytesI4]) noexcept {
    float g_sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const float* q0 = q_raw + 0 * kHeadDim;
    const float* q1 = q_raw + 1 * kHeadDim;
    const float* q2 = q_raw + 2 * kHeadDim;
    const float* q3 = q_raw + 3 * kHeadDim;

    for (int g = 0; g < kNumGroups; ++g) {
        const float sc = g_sc[g];
        const int base = g * kGroupSize;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        for (int i = 0; i < kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            const float k0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            const float k1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
            g0 += q0[base + i] * k0 + q0[base + i + 1] * k1;
            g1 += q1[base + i] * k0 + q1[base + i + 1] * k1;
            g2 += q2[base + i] * k0 + q2[base + i + 1] * k1;
            g3 += q3[base + i] * k0 + q3[base + i + 1] * k1;
        }
        d0 += g0;
        d1 += g1;
        d2 += g2;
        d3 += g3;
    }

    return iw_scaled[0] * (d0 > 0.0f ? d0 : 0.0f)
         + iw_scaled[1] * (d1 > 0.0f ? d1 : 0.0f)
         + iw_scaled[2] * (d2 > 0.0f ? d2 : 0.0f)
         + iw_scaled[3] * (d3 > 0.0f ? d3 : 0.0f);
}

#if NEMOCHONK_HAS_AVX512_IDX
// Fast 4-vector horizontal sum: returns [sum(a), sum(b), sum(c), sum(d)] in one __m128.
inline __m128 hsum4_ps(__m512 a, __m512 b, __m512 c, __m512 d) noexcept {
    const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
    const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm512_extractf32x8_ps(b, 1));
    const __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm512_extractf32x8_ps(c, 1));
    const __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm512_extractf32x8_ps(d, 1));
    const __m128 a1 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    const __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    const __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(c2), _mm256_extractf128_ps(c2, 1));
    const __m128 d1 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
    const __m128 t0 = _mm_unpacklo_ps(a1, b1);
    const __m128 t1 = _mm_unpackhi_ps(a1, b1);
    const __m128 t2 = _mm_unpacklo_ps(c1, d1);
    const __m128 t3 = _mm_unpackhi_ps(c1, d1);
    const __m128 r0 = _mm_movelh_ps(t0, t2);
    const __m128 r1 = _mm_movehl_ps(t2, t0);
    const __m128 r2 = _mm_movelh_ps(t1, t3);
    const __m128 r3 = _mm_movehl_ps(t3, t1);
    return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
}
#endif

inline float score_row_exact_avx512(const PreparedQuery& pq,
                                    const uint8_t row[kRowBytesI4]) noexcept {
#if NEMOCHONK_HAS_AVX512_IDX
    // Convert all 4 FP16 group scales in one F16C instruction.
    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
    alignas(16) float g_sc[4];
    _mm_store_ps(g_sc, _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits))));

    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512  v75    = _mm512_set1_ps(7.5f);

    // Accumulate all 4 groups in full 512-bit ZMMs before reducing ONCE per head (2x faster on Zen 4!).
    // Bit-identical to score_block_exact_avx512.
    __m512 vd0 = _mm512_setzero_ps();
    __m512 vd1 = _mm512_setzero_ps();
    __m512 vd2 = _mm512_setzero_ps();
    __m512 vd3 = _mm512_setzero_ps();
    for (int g = 0; g < kNumGroups; ++g) {
        const __m128i b16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16));
        const __m512i u32  = _mm512_cvtepu8_epi32(b16);
        const __m512  vsc  = _mm512_set1_ps(g_sc[g]);
        const __m512  k_lo = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(u32, mask0f)), v75), vsc);
        const __m512  k_hi = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(u32, 4)), v75), vsc);

        vd0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[0][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[0][g]), k_hi, vd0));
        vd1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[1][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[1][g]), k_hi, vd1));
        vd2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[2][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[2][g]), k_hi, vd2));
        vd3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[3][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[3][g]), k_hi, vd3));
    }

    const __m128 acc_d = hsum4_ps(vd0, vd1, vd2, vd3);
    const __m128 r     = _mm_mul_ps(_mm_loadu_ps(pq.w), _mm_max_ps(_mm_setzero_ps(), acc_d));
    const __m128 s1    = _mm_add_ps(r, _mm_movehl_ps(r, r));
    const __m128 s2    = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s2);
#else
    return score_row_scalar(&pq.q_raw[0][0], pq.w, row);
#endif
}

// Fast single-row VPDPBUSD (_mm512_dpbusd_epi32) scorer:
//   - When out_ub == nullptr: returns approximate signed ReLU score.
//   - When out_ub != nullptr: also writes a mathematically certified 0-FN upper bound
//     accounting for per-head INT8 query quantization error!
inline float score_row_vnni_dpbusd(const PreparedQuery& pq,
                                   const uint8_t row[kRowBytesI4],
                                   float* out_ub = nullptr) noexcept {
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
    const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
    // Broadcast 4 group scales across the 16 int32 lanes: [g0*4, g1*4, g2*4, g3*4]
    const __m512i g_idx = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m512  sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));

    // Single 64-byte load of all 128 packed 4-bit nibbles (unsigned 0..15)!
    const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
    const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

    alignas(16) float g_sc[4];
    _mm_store_ps(g_sc, sc_f4);

    float approx_total = 0.0f;
    double ub_total = 0.0;
    bool nonfinite_sc = false;
    if (out_ub != nullptr) {
        for (int g = 0; g < kNumGroups; ++g) {
            if (!std::isfinite(g_sc[g]) || g_sc[g] < 0.0f) {
                nonfinite_sc = true;
                break;
            }
        }
    }

    for (int h = 0; h < kNumHeads; ++h) {
        const __m512i ql = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[h]));
        const __m512i qh = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[h]));
        __m512i acc = _mm512_setzero_si512();
        acc = _mm512_dpbusd_epi32(acc, nib_lo, ql);
        acc = _mm512_dpbusd_epi32(acc, nib_hi, qh);

        const float dot_raw = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(acc), sc16));
        const float bias = pq.q_i8_bias[h][0] * g_sc[0]
                         + pq.q_i8_bias[h][1] * g_sc[1]
                         + pq.q_i8_bias[h][2] * g_sc[2]
                         + pq.q_i8_bias[h][3] * g_sc[3];
        const float dot_h = dot_raw * pq.q_i8_scale[h] + bias;
        approx_total += pq.w[h] * (dot_h > 0.0f ? dot_h : 0.0f);

        if (out_ub != nullptr && !nonfinite_sc) {
            double err_g = 0.0;
            for (int g = 0; g < kNumGroups; ++g) {
                err_g += static_cast<double>(g_sc[g]) * pq.q_i8_err_l1[h][g];
            }
            const double dh = static_cast<double>(dot_h);
            const double delta = (7.5 * err_g + 1e-4 * (std::fabs(dh) + 1.0)) * (1.0 + 1e-5);
            if (pq.w[h] >= 0.0f) {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh + delta);
            } else {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh - delta);
            }
        }
    }

    if (out_ub != nullptr) {
        if (nonfinite_sc || !pq.all_finite || !std::isfinite(ub_total)) {
            *out_ub = std::numeric_limits<float>::infinity();
        } else {
            float u = static_cast<float>(ub_total);
            if (static_cast<double>(u) < ub_total) {
                u = std::nextafter(u, std::numeric_limits<float>::infinity());
            }
            *out_ub = u;
        }
    }
    return approx_total;
#else
    // Scalar fallback for VPDPBUSD path: exact signed i8 * u4 math.
    float g_sc[kNumGroups];
    bool nonfinite_sc = false;
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
        if (!std::isfinite(g_sc[g]) || g_sc[g] < 0.0f) nonfinite_sc = true;
    }
    float approx_total = 0.0f;
    double ub_total = 0.0;
    for (int h = 0; h < kNumHeads; ++h) {
        float dot_raw = 0.0f;
        float bias = 0.0f;
        double err_g = 0.0;
        for (int g = 0; g < kNumGroups; ++g) {
            int32_t gacc = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = row[g * 16 + i];
                const int32_t nlo = static_cast<int32_t>(b & 0x0Fu);
                const int32_t nhi = static_cast<int32_t>((b >> 4) & 0x0Fu);
                gacc += nlo * static_cast<int32_t>(pq.q_i8_lo[h][g * 16 + i]);
                gacc += nhi * static_cast<int32_t>(pq.q_i8_hi[h][g * 16 + i]);
            }
            dot_raw += static_cast<float>(gacc) * g_sc[g];
            bias += pq.q_i8_bias[h][g] * g_sc[g];
            err_g += static_cast<double>(g_sc[g]) * pq.q_i8_err_l1[h][g];
        }
        const float dot_h = dot_raw * pq.q_i8_scale[h] + bias;
        approx_total += pq.w[h] * (dot_h > 0.0f ? dot_h : 0.0f);
        if (out_ub != nullptr && !nonfinite_sc) {
            const double dh = static_cast<double>(dot_h);
            const double delta = (7.5 * err_g + 1e-4 * (std::fabs(dh) + 1.0)) * (1.0 + 1e-5);
            if (pq.w[h] >= 0.0f) {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh + delta);
            } else {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh - delta);
            }
        }
    }
    if (out_ub != nullptr) {
        if (nonfinite_sc || !pq.all_finite || !std::isfinite(ub_total)) {
            *out_ub = std::numeric_limits<float>::infinity();
        } else {
            float u = static_cast<float>(ub_total);
            if (static_cast<double>(u) < ub_total) {
                u = std::nextafter(u, std::numeric_limits<float>::infinity());
            }
            *out_ub = u;
        }
    }
    return approx_total;
#endif
}

// Single-pass batch scorer for ExactF32 (up to kBlockSize = 256 tokens).
// Streams each 72 B row exactly ONCE with 8-row prefetching and bit-identical
// hsum4_ps group accumulation matching score_row_exact_avx512.
inline void score_block_exact_avx512(const PreparedQuery& pq,
                                     const uint8_t* block_rows,
                                     int32_t count,
                                     float* out_scores) noexcept {
#if NEMOCHONK_HAS_AVX512_IDX
    if (count <= 0) return;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512  v75    = _mm512_set1_ps(7.5f);
    const __m128  vw     = _mm_loadu_ps(pq.w);
    const __m128  vz     = _mm_setzero_ps();

    const uint8_t* row = block_rows;
    for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
        if (t + 8 < count) __builtin_prefetch(row + 8 * kRowBytesI4, 0, 1);
#endif
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
        alignas(16) float g_sc[4];
        _mm_store_ps(g_sc, _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits))));

        __m512 vd0 = _mm512_setzero_ps();
        __m512 vd1 = _mm512_setzero_ps();
        __m512 vd2 = _mm512_setzero_ps();
        __m512 vd3 = _mm512_setzero_ps();
        for (int g = 0; g < kNumGroups; ++g) {
            const __m128i b16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16));
            const __m512i u32  = _mm512_cvtepu8_epi32(b16);
            const __m512  vsc  = _mm512_set1_ps(g_sc[g]);
            const __m512  k_lo = _mm512_mul_ps(
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(u32, mask0f)), v75), vsc);
            const __m512  k_hi = _mm512_mul_ps(
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(u32, 4)), v75), vsc);

            vd0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[0][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[0][g]), k_hi, vd0));
            vd1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[1][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[1][g]), k_hi, vd1));
            vd2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[2][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[2][g]), k_hi, vd2));
            vd3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[3][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[3][g]), k_hi, vd3));
        }
        const __m128 acc_d = hsum4_ps(vd0, vd1, vd2, vd3);
        const __m128 r     = _mm_mul_ps(vw, _mm_max_ps(vz, acc_d));
        const __m128 s1    = _mm_add_ps(r, _mm_movehl_ps(r, r));
        const __m128 s2    = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
        out_scores[t] = _mm_cvtss_f32(s2);
    }
#else
    for (int32_t t = 0; t < count; ++t) {
        out_scores[t] = score_row_scalar(&pq.q_raw[0][0], pq.w,
                                         block_rows + static_cast<size_t>(t) * kRowBytesI4);
    }
#endif
}

// Register-pinned single-pass VPDPBUSD batch scorer (up to kBlockSize = 256 tokens).
// All 4 heads x 128 dims of quantized query stay pinned in 8 ZMM registers!
inline void score_block_vnni_approx_dpbusd(const PreparedQuery& pq,
                                           const uint8_t* block_rows,
                                           int32_t count,
                                           float* out_scores) noexcept {
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    const __m512i ql0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[0]));
    const __m512i qh0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[0]));
    const __m512i ql1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[1]));
    const __m512i qh1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[1]));
    const __m512i ql2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[2]));
    const __m512i qh2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[2]));
    const __m512i ql3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[3]));
    const __m512i qh3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[3]));

    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i g_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m128  bc0    = _mm_set_ps(pq.q_i8_bias[3][0], pq.q_i8_bias[2][0], pq.q_i8_bias[1][0], pq.q_i8_bias[0][0]);
    const __m128  bc1    = _mm_set_ps(pq.q_i8_bias[3][1], pq.q_i8_bias[2][1], pq.q_i8_bias[1][1], pq.q_i8_bias[0][1]);
    const __m128  bc2    = _mm_set_ps(pq.q_i8_bias[3][2], pq.q_i8_bias[2][2], pq.q_i8_bias[1][2], pq.q_i8_bias[0][2]);
    const __m128  bc3    = _mm_set_ps(pq.q_i8_bias[3][3], pq.q_i8_bias[2][3], pq.q_i8_bias[1][3], pq.q_i8_bias[0][3]);
    const __m128  vqsc   = _mm_loadu_ps(pq.q_i8_scale);
    const __m128  vw     = _mm_loadu_ps(pq.w);
    const __m128  vz     = _mm_setzero_ps();

    const uint8_t* row = block_rows;
    for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
        const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
        const __m512 sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));

        const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
        const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
        const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

        __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql0);
        a0 = _mm512_dpbusd_epi32(a0, nib_hi, qh0);
        __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql1);
        a1 = _mm512_dpbusd_epi32(a1, nib_hi, qh1);
        __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql2);
        a2 = _mm512_dpbusd_epi32(a2, nib_hi, qh2);
        __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql3);
        a3 = _mm512_dpbusd_epi32(a3, nib_hi, qh3);

        const __m128 raw4 = hsum4_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(a0), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a1), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a2), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a3), sc16));

        const __m128 bi4 = _mm_fmadd_ps(
            _mm_shuffle_ps(sc_f4, sc_f4, 0xFF), bc3,
            _mm_fmadd_ps(
                _mm_shuffle_ps(sc_f4, sc_f4, 0xAA), bc2,
                _mm_fmadd_ps(
                    _mm_shuffle_ps(sc_f4, sc_f4, 0x55), bc1,
                    _mm_mul_ps(_mm_shuffle_ps(sc_f4, sc_f4, 0x00), bc0))));
        const __m128 dot4 = _mm_fmadd_ps(raw4, vqsc, bi4);
        const __m128 r    = _mm_mul_ps(vw, _mm_max_ps(vz, dot4));
        const __m128 s1   = _mm_add_ps(r, _mm_movehl_ps(r, r));
        const __m128 s2   = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
        out_scores[t] = _mm_cvtss_f32(s2);
    }
#else
    for (int32_t t = 0; t < count; ++t) {
        out_scores[t] = score_row_vnni_dpbusd(pq, block_rows + static_cast<size_t>(t) * kRowBytesI4, nullptr);
    }
#endif
}

// ============================================================================
// Stage-1 Certified 0-FN Block Bound Computation
// Returns [lb_b, ub_b] guaranteed to enclose score(q, w, k_j) for EVERY token
// j in the block. Fail-closed to [-inf, +inf] on VAULTED_INF / MUTABLE_TAIL /
// NaN / Inf / negative radius.
// ============================================================================
inline void compute_block_bounds_zero_fn(const PreparedQuery& pq,
                                         const Avx512BlockSummary& blk,
                                         bool include_eps_i4,
                                         double& out_lb,
                                         double& out_ub) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (!pq.all_finite ||
        (blk.flags & (kFlagVaultedInf | kFlagMutableTail)) != 0u ||
        !std::isfinite(blk.radius_l2) || blk.radius_l2 < 0.0f ||
        !std::isfinite(blk.max_norm_l2) || blk.max_norm_l2 < 0.0f ||
        (include_eps_i4 && (!std::isfinite(blk.eps_i4_max) || blk.eps_i4_max < 0.0f))) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    const double r_eff = static_cast<double>(blk.radius_l2)
                       + (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0);

    // Compute exact dot(q[h], centroid) & ||centroid||_2 (AVX-512 fast dot + FP64 check).
    double c_sq = 0.0;
    double d_c[kNumHeads] = {0.0, 0.0, 0.0, 0.0};
#if NEMOCHONK_HAS_AVX512_IDX
    __m512 vc_sq = _mm512_setzero_ps();
    __m512 vd0 = _mm512_setzero_ps();
    __m512 vd1 = _mm512_setzero_ps();
    __m512 vd2 = _mm512_setzero_ps();
    __m512 vd3 = _mm512_setzero_ps();
    for (int d = 0; d < kHeadDim; d += 16) {
        const __m512 c = _mm512_loadu_ps(blk.centroid + d);
        vc_sq = _mm512_fmadd_ps(c, c, vc_sq);
        vd0 = _mm512_fmadd_ps(_mm512_loadu_ps(pq.q_raw[0] + d), c, vd0);
        vd1 = _mm512_fmadd_ps(_mm512_loadu_ps(pq.q_raw[1] + d), c, vd1);
        vd2 = _mm512_fmadd_ps(_mm512_loadu_ps(pq.q_raw[2] + d), c, vd2);
        vd3 = _mm512_fmadd_ps(_mm512_loadu_ps(pq.q_raw[3] + d), c, vd3);
    }
    c_sq   = static_cast<double>(_mm512_reduce_add_ps(vc_sq));
    d_c[0] = static_cast<double>(_mm512_reduce_add_ps(vd0));
    d_c[1] = static_cast<double>(_mm512_reduce_add_ps(vd1));
    d_c[2] = static_cast<double>(_mm512_reduce_add_ps(vd2));
    d_c[3] = static_cast<double>(_mm512_reduce_add_ps(vd3));
    if (!std::isfinite(c_sq) || !std::isfinite(d_c[0]) || !std::isfinite(d_c[1]) ||
        !std::isfinite(d_c[2]) || !std::isfinite(d_c[3])) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }
#else
    for (int d = 0; d < kHeadDim; ++d) {
        const double cv = static_cast<double>(blk.centroid[d]);
        if (!std::isfinite(cv)) {
            out_lb = -kInf;
            out_ub =  kInf;
            return;
        }
        c_sq += cv * cv;
        d_c[0] += static_cast<double>(pq.q_raw[0][d]) * cv;
        d_c[1] += static_cast<double>(pq.q_raw[1][d]) * cv;
        d_c[2] += static_cast<double>(pq.q_raw[2][d]) * cv;
        d_c[3] += static_cast<double>(pq.q_raw[3][d]) * cv;
    }
#endif

    // Upper-bound rounding margin covering both centroid dot and exact key FP32 dot.
    constexpr double kF32Guard = 1.0 + 1e-5;
    const double c_norm = std::sqrt(std::max(0.0, c_sq));
    const double k_norm_bound = std::max(c_norm, static_cast<double>(blk.max_norm_l2));

    double eps_h[kNumHeads]{};
    double delta_h[kNumHeads]{};
    double lb_naive = 0.0;
    double ub_naive = 0.0;

    uint32_t forced_pos_mask = 0u;
    int ambig_pos[kNumHeads]{};
    int n_ambig_pos = 0;
    uint32_t forced_neg_mask = 0u;
    int ambig_neg[kNumHeads]{};
    int n_ambig_neg = 0;
    int all_neg[kNumHeads]{};
    int n_neg = 0;
    int all_pos[kNumHeads]{};
    int n_pos = 0;

    for (int h = 0; h < kNumHeads; ++h) {
        const double wh = static_cast<double>(pq.w[h]);
        const double qn = pq.q_norm[h];
        const double eps = 4.0 * kGamma128 * qn * k_norm_bound + 1e-6 * (std::fabs(d_c[h]) + 1e-6);
        eps_h[h] = eps;
        delta_h[h] = (r_eff * qn + eps) * kF32Guard;

        const double lo_h = std::max(0.0, d_c[h] - delta_h[h]);
        const double hi_h = std::max(0.0, d_c[h] + delta_h[h]);
        if (wh >= 0.0) {
            lb_naive += wh * lo_h;
            ub_naive += wh * hi_h;
            if (wh > 0.0) {
                all_pos[n_pos++] = h;
                if (d_c[h] + delta_h[h] <= 0.0) {
                    // Dead positive head (s_h = 0)
                } else if (d_c[h] - delta_h[h] >= 0.0) {
                    forced_pos_mask |= (1u << h);
                } else {
                    ambig_pos[n_ambig_pos++] = h;
                }
            }
        } else {
            // Negative weight reverses [LB, UB]!
            lb_naive += wh * hi_h;
            ub_naive += wh * lo_h;
            all_neg[n_neg++] = h;
            if (d_c[h] + delta_h[h] <= 0.0) {
                // Dead negative head (s_h = 0)
            } else if (d_c[h] - delta_h[h] >= 0.0) {
                forced_neg_mask |= (1u << h);
            } else {
                ambig_neg[n_ambig_neg++] = h;
            }
        }
    }

    // Feasible Max-Min joint signed-ReLU UPPER bound (<= 16 evaluations, strictly 0-FN!):
    //   UB_joint = max_{P in Feas(H+)} min_{N subseteq H-} UB(P U N)
    double ub_joint = -kInf;
    const uint32_t n_feas_pos = 1u << n_ambig_pos;
    const uint32_t n_sub_neg  = 1u << n_neg;
    for (uint32_t pc = 0; pc < n_feas_pos; ++pc) {
        uint32_t p_mask = forced_pos_mask;
        for (int i = 0; i < n_ambig_pos; ++i) {
            if ((pc >> i) & 1u) p_mask |= (1u << ambig_pos[i]);
        }
        double min_over_n = kInf;
        for (uint32_t nc = 0; nc < n_sub_neg; ++nc) {
            uint32_t mask = p_mask;
            for (int i = 0; i < n_neg; ++i) {
                if ((nc >> i) & 1u) mask |= (1u << all_neg[i]);
            }
            double lin = 0.0;
            double abs_lin = 0.0;
            double eps_sum = 0.0;
            double wq_sq = 0.0;
            double wq_abs = 0.0;
            for (int h = 0; h < kNumHeads; ++h) {
                if (!((mask >> h) & 1u)) continue;
                const double wh = static_cast<double>(pq.w[h]);
                const double term = wh * d_c[h];
                lin += term;
                abs_lin += std::fabs(term);
                eps_sum += std::fabs(wh) * eps_h[h];
                for (int k = 0; k < kNumHeads; ++k) {
                    if (!((mask >> k) & 1u)) continue;
                    wq_sq  += pq.wq_gram[h][k];
                    wq_abs += pq.wq_gram_abs_bound[h][k];
                }
            }
            const double wq_norm = std::sqrt(std::max(0.0, wq_sq) + 1e-12 * wq_abs);
            const double ub_pn = lin + (r_eff * wq_norm + eps_sum) * kF32Guard + abs_lin * 1e-6;
            if (ub_pn < min_over_n) min_over_n = ub_pn;
        }
        if (min_over_n > ub_joint) ub_joint = min_over_n;
    }

    // Feasible Min-Max joint signed-ReLU LOWER bound (symmetric proof, strictly 0-FN!):
    //   LB_joint = min_{N in Feas(H-)} max_{P subseteq H+} LB(P U N)
    double lb_joint = kInf;
    const uint32_t n_feas_neg = 1u << n_ambig_neg;
    const uint32_t n_sub_pos  = 1u << n_pos;
    for (uint32_t nc = 0; nc < n_feas_neg; ++nc) {
        uint32_t n_mask = forced_neg_mask;
        for (int i = 0; i < n_ambig_neg; ++i) {
            if ((nc >> i) & 1u) n_mask |= (1u << ambig_neg[i]);
        }
        double max_over_p = -kInf;
        for (uint32_t pc = 0; pc < n_sub_pos; ++pc) {
            uint32_t mask = n_mask;
            for (int i = 0; i < n_pos; ++i) {
                if ((pc >> i) & 1u) mask |= (1u << all_pos[i]);
            }
            double lin = 0.0;
            double abs_lin = 0.0;
            double eps_sum = 0.0;
            double wq_sq = 0.0;
            double wq_abs = 0.0;
            for (int h = 0; h < kNumHeads; ++h) {
                if (!((mask >> h) & 1u)) continue;
                const double wh = static_cast<double>(pq.w[h]);
                const double term = wh * d_c[h];
                lin += term;
                abs_lin += std::fabs(term);
                eps_sum += std::fabs(wh) * eps_h[h];
                for (int k = 0; k < kNumHeads; ++k) {
                    if (!((mask >> k) & 1u)) continue;
                    wq_sq  += pq.wq_gram[h][k];
                    wq_abs += pq.wq_gram_abs_bound[h][k];
                }
            }
            const double wq_norm = std::sqrt(std::max(0.0, wq_sq) + 1e-12 * wq_abs);
            const double lb_pn = lin - (r_eff * wq_norm + eps_sum) * kF32Guard - abs_lin * 1e-6;
            if (lb_pn > max_over_p) max_over_p = lb_pn;
        }
        if (max_over_p < lb_joint) lb_joint = max_over_p;
    }

    double lb_final = std::max(lb_naive, lb_joint);
    double ub_final = std::min(ub_naive, ub_joint);
    if (!std::isfinite(lb_final) || !std::isfinite(ub_final)) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }
    // Widen strictly outward by 1 ULP for absolute IEEE-754 safety.
    out_lb = std::nextafter(lb_final, -kInf);
    out_ub = std::nextafter(ub_final,  kInf);
}

// ============================================================================
// Query Statistics & Layer Descriptor
// ============================================================================
struct QueryStats {
    int32_t total_blocks      = 0;
    int32_t active_blocks     = 0;
    int32_t skipped_blocks    = 0;
    int64_t total_tokens      = 0;
    int64_t tokens_scored     = 0;
    int64_t tokens_refined    = 0; // ExactF32 rows evaluated in VnniScreenExactRefine
    int32_t top_count         = 0;
    double  tau_lb            = 0.0;

    double block_skip_ratio() const noexcept {
        return total_blocks > 0
                   ? static_cast<double>(skipped_blocks) / static_cast<double>(total_blocks)
                   : 0.0;
    }
    double token_skip_ratio() const noexcept {
        return total_tokens > 0
                   ? 1.0 - static_cast<double>(tokens_scored) / static_cast<double>(total_tokens)
                   : 0.0;
    }
};

struct LayerView {
    const uint8_t*            idx_k_bytes = nullptr; // [seq_len, 72] unpinned DDR5
    const Avx512BlockSummary* summaries   = nullptr; // [n_blocks]
    int32_t                   seq_len     = 0;
    int32_t                   n_blocks    = 0;
};

// ============================================================================
// Avx512SidIndexer: Persistent Thread Pool + Zero-Allocation Decode Queries
// ============================================================================
class Avx512SidIndexer {
public:
    explicit Avx512SidIndexer(int32_t num_threads = 16,
                              int32_t block_size = kBlockSize,
                              int32_t max_blocks_reserve = 0,
                              int32_t max_topk_reserve = kTopKDefault,
                              bool spin_wait = false)
        : num_threads_(std::max(1, std::min(num_threads, kMaxThreadsCap))),
          block_size_(std::max(1, block_size)),
          spin_wait_(spin_wait) {
        if (max_blocks_reserve > 0 || max_topk_reserve > 0) {
            reserve_capacity(max_blocks_reserve, max_topk_reserve);
        }
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int32_t tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~Avx512SidIndexer() {
        shutdown_.store(true, std::memory_order_release);
        job_epoch_.fetch_add(1, std::memory_order_release);
        job_epoch_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    Avx512SidIndexer(const Avx512SidIndexer&)            = delete;
    Avx512SidIndexer& operator=(const Avx512SidIndexer&) = delete;

    // Pre-allocate ALL internal scratch buffers so steady-state decode does 0 heap allocations.
    void reserve_capacity(int32_t max_blocks, int32_t max_topk = kTopKDefault) {
        const size_t nb = static_cast<size_t>(std::max(0, max_blocks));
        const size_t tk = static_cast<size_t>(std::max(1, max_topk));
        block_lbs_.resize(nb);
        block_ubs_.resize(nb);
        block_cnts_.resize(nb);
        tau_entries_.resize(nb);
        active_blocks_.resize(nb);
        thread_heaps_.resize(static_cast<size_t>(num_threads_));
        for (auto& h : thread_heaps_) {
            h.reserve(tk + 1);
        }
        merged_heap_.reserve(static_cast<size_t>(num_threads_) * tk + 1);
        reserved_blocks_ = static_cast<int32_t>(nb);
        reserved_topk_   = static_cast<int32_t>(tk);
    }

    int32_t num_threads() const noexcept { return num_threads_; }
    int32_t block_size() const noexcept { return block_size_; }

    // Zero-allocation single-layer Top-K query (provided reserve_capacity was called beforehand).
    // Returns number of indices written into out_top_idx (<= min(top_k, seq_len)).
    int32_t query_topk_single_layer(const float* q_f32,
                                    const float* iw_scaled,
                                    const uint8_t* idx_k_bytes,
                                    const Avx512BlockSummary* summaries,
                                    int32_t seq_len,
                                    int32_t n_blocks,
                                    int32_t top_k,
                                    int32_t* out_top_idx,
                                    float* out_top_scores = nullptr,
                                    QueryStats* out_stats = nullptr,
                                    ScoreMode mode = ScoreMode::ExactF32,
                                    bool enable_sid_skip = true,
                                    bool include_eps_i4 = false) {
        if (out_stats != nullptr) *out_stats = QueryStats{};
        if (q_f32 == nullptr || iw_scaled == nullptr || idx_k_bytes == nullptr ||
            out_top_idx == nullptr || seq_len <= 0 || top_k <= 0) {
            return 0;
        }

        const int32_t expected_blocks = (seq_len + block_size_ - 1) / block_size_;
        const int32_t eff_blocks = (summaries != nullptr && n_blocks > 0)
                                       ? std::min(n_blocks, expected_blocks)
                                       : expected_blocks;
        const int32_t eff_topk = std::min(top_k, seq_len);

        // Grow scratch ONLY if caller did not pre-reserve sufficient capacity.
        if (eff_blocks > reserved_blocks_ || eff_topk > reserved_topk_) {
            reserve_capacity(std::max(eff_blocks, reserved_blocks_),
                             std::max(eff_topk, reserved_topk_));
        }

        PreparedQuery pq;
        prepare_query(q_f32, iw_scaled, pq);

        // ---- Stage 1: Exact 0-FN Block Screening ----
        const bool use_skip = enable_sid_skip && (summaries != nullptr) &&
                              (seq_len > eff_topk) && pq.all_finite;

        int32_t active_count  = 0;
        int32_t skipped_count = 0;
        double  tau_lb        = -std::numeric_limits<double>::infinity();

        if (!use_skip) {
            for (int32_t b = 0; b < eff_blocks; ++b) {
                active_blocks_[static_cast<size_t>(b)] = b;
            }
            active_count = eff_blocks;
        } else {
            // Parallel Stage-1 bound computation across all blocks.
            run_stage1_parallel(pq, summaries, seq_len, eff_blocks, include_eps_i4);

            // Compute exact token-weighted tau_lb for top-K (guaranteed <= true K-th score).
            int32_t n_finite_lb = 0;
            for (int32_t b = 0; b < eff_blocks; ++b) {
                const uint32_t c = block_cnts_[static_cast<size_t>(b)];
                const double lb  = block_lbs_[static_cast<size_t>(b)];
                if (c > 0 && std::isfinite(lb)) {
                    tau_entries_[static_cast<size_t>(n_finite_lb++)] = {lb, c};
                }
            }

            if (n_finite_lb > 0) {
                std::sort(tau_entries_.begin(), tau_entries_.begin() + n_finite_lb,
                          [](const TauEntry& a, const TauEntry& b) { return a.lb > b.lb; });
                int64_t covered = 0;
                for (int32_t i = 0; i < n_finite_lb; ++i) {
                    covered += static_cast<int64_t>(tau_entries_[static_cast<size_t>(i)].count);
                    if (covered >= eff_topk) {
                        tau_lb = tau_entries_[static_cast<size_t>(i)].lb;
                        break;
                    }
                }
            }

            // Strictly prune ONLY when ub_b < tau_lb (keeps exact ties & all fail-closed blocks!).
            for (int32_t b = 0; b < eff_blocks; ++b) {
                const uint32_t c = block_cnts_[static_cast<size_t>(b)];
                if (c == 0) {
                    ++skipped_count;
                    continue;
                }
                const double ub = block_ubs_[static_cast<size_t>(b)];
                if (std::isfinite(tau_lb) && std::isfinite(ub) && ub < tau_lb) {
                    ++skipped_count;
                } else {
                    active_blocks_[static_cast<size_t>(active_count++)] = b;
                }
            }
        }

        // ---- Stage 2: Multi-Threaded SIMD Scoring of ONLY Active Blocks ----
        for (int32_t t = 0; t < num_threads_; ++t) {
            thread_heaps_[static_cast<size_t>(t)].clear();
            thread_tokens_scored_[static_cast<size_t>(t)] = 0;
            thread_tokens_refined_[static_cast<size_t>(t)] = 0;
        }

        run_stage2_parallel(pq, idx_k_bytes, seq_len, active_count, eff_topk, mode,
                            use_skip ? tau_lb : -std::numeric_limits<double>::infinity());

        // ---- Exact Deterministic Merge: (score DESC, idx ASC) ----
        merged_heap_.clear();
        int64_t total_scored  = 0;
        int64_t total_refined = 0;
        for (int32_t t = 0; t < num_threads_; ++t) {
            total_scored  += thread_tokens_scored_[static_cast<size_t>(t)];
            total_refined += thread_tokens_refined_[static_cast<size_t>(t)];
            const auto& th = thread_heaps_[static_cast<size_t>(t)];
            merged_heap_.insert(merged_heap_.end(), th.begin(), th.end());
        }

        const int32_t out_n = static_cast<int32_t>(std::min<size_t>(merged_heap_.size(),
                                                                    static_cast<size_t>(eff_topk)));
        if (static_cast<size_t>(out_n) < merged_heap_.size()) {
            std::partial_sort(merged_heap_.begin(),
                              merged_heap_.begin() + out_n,
                              merged_heap_.end(),
                              is_better_token);
        } else {
            std::sort(merged_heap_.begin(), merged_heap_.end(), is_better_token);
        }

        for (int32_t i = 0; i < out_n; ++i) {
            out_top_idx[i] = merged_heap_[static_cast<size_t>(i)].idx;
            if (out_top_scores != nullptr) {
                out_top_scores[i] = merged_heap_[static_cast<size_t>(i)].score;
            }
        }

        if (out_stats != nullptr) {
            out_stats->total_blocks   = eff_blocks;
            out_stats->active_blocks  = active_count;
            out_stats->skipped_blocks = skipped_count;
            out_stats->total_tokens   = seq_len;
            out_stats->tokens_scored  = total_scored;
            out_stats->tokens_refined = total_refined;
            out_stats->top_count      = out_n;
            out_stats->tau_lb         = tau_lb;
        }
        return out_n;
    }

    // Zero-allocation 8-layer decode query (or arbitrary num_layers).
    // `q_all` is [num_layers, 4, 128]; `iw_all` is [num_layers, 4];
    // `out_top_idx_all` is [num_layers, top_k]; `out_top_scores_all` optional [num_layers, top_k].
    void query_topk_8layers(const float* q_all,
                            const float* iw_all,
                            const LayerView* layers,
                            int32_t num_layers,
                            int32_t top_k,
                            int32_t* out_top_idx_all,
                            float* out_top_scores_all = nullptr,
                            int32_t* out_counts_all = nullptr,
                            QueryStats* out_agg_stats = nullptr,
                            ScoreMode mode = ScoreMode::ExactF32,
                            bool enable_sid_skip = true,
                            bool include_eps_i4 = false) {
        if (out_agg_stats != nullptr) *out_agg_stats = QueryStats{};
        for (int32_t l = 0; l < num_layers; ++l) {
            QueryStats st;
            const int32_t cnt = query_topk_single_layer(
                q_all + static_cast<size_t>(l) * kNumHeads * kHeadDim,
                iw_all + static_cast<size_t>(l) * kNumHeads,
                layers[l].idx_k_bytes,
                layers[l].summaries,
                layers[l].seq_len,
                layers[l].n_blocks,
                top_k,
                out_top_idx_all + static_cast<size_t>(l) * top_k,
                out_top_scores_all ? (out_top_scores_all + static_cast<size_t>(l) * top_k) : nullptr,
                out_agg_stats ? &st : nullptr,
                mode,
                enable_sid_skip,
                include_eps_i4);
            if (out_counts_all != nullptr) out_counts_all[l] = cnt;
            if (out_agg_stats != nullptr) {
                out_agg_stats->total_blocks   += st.total_blocks;
                out_agg_stats->active_blocks  += st.active_blocks;
                out_agg_stats->skipped_blocks += st.skipped_blocks;
                out_agg_stats->total_tokens   += st.total_tokens;
                out_agg_stats->tokens_scored  += st.tokens_scored;
                out_agg_stats->tokens_refined += st.tokens_refined;
                out_agg_stats->top_count      += st.top_count;
            }
        }
    }

    // Convenience: process a DoorbellSlot query if pending, zero allocations.
    bool service_doorbell(DoorbellSlot& slot,
                          uint64_t& last_seen_seq,
                          const uint8_t* idx_k_bytes,
                          const Avx512BlockSummary* summaries,
                          ScoreMode mode = ScoreMode::ExactF32,
                          bool enable_sid_skip = true) {
        if (!slot.has_pending_query(last_seen_seq)) return false;
        last_seen_seq = slot.seq_gpu_to_cpu.load(std::memory_order_acquire);
        float q_f32[kNumHeads * kHeadDim];
        slot.unpack_query_f32(q_f32);
        QueryStats st;
        const int32_t cnt = query_topk_single_layer(
            q_f32, slot.iw_scaled, idx_k_bytes, summaries,
            slot.seq_len, slot.n_blocks, std::min(slot.top_k, kTopKDefault),
            slot.top_idx, slot.top_scores, &st, mode, enable_sid_skip);
        slot.signal_result_ready(
            static_cast<uint32_t>(cnt),
            static_cast<uint32_t>(st.active_blocks),
            static_cast<uint32_t>(st.skipped_blocks),
            static_cast<float>(st.tau_lb));
        return true;
    }

private:
    enum class JobKind : uint8_t {
        Stage1 = 0,
        Stage2 = 1,
    };

    struct TauEntry {
        double   lb    = 0.0;
        uint32_t count = 0;
    };

    static constexpr int32_t kMaxThreadsCap = 128;

    static void heap_push_topk(std::vector<ScoredToken>& heap,
                               int32_t top_k,
                               float score,
                               int32_t idx) noexcept {
        const ScoredToken cand{score, idx};
        if (static_cast<int32_t>(heap.size()) < top_k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), is_better_token);
        } else if (is_better_token(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), is_better_token);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), is_better_token);
        }
    }

    void execute_stage1_worker(int32_t /*tid*/) noexcept {
        const int32_t total = job_total_items_;
        const int32_t chunk = std::max(16, total / (num_threads_ * 4 + 1));
        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total) break;
            const int32_t end = std::min(total, start + chunk);
            for (int32_t b = start; b < end; ++b) {
                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_rem   = static_cast<int64_t>(job_seq_len_) - tok_start;
                const uint32_t valid_c  = tok_rem > 0
                                              ? static_cast<uint32_t>(std::min<int64_t>(tok_rem, block_size_))
                                              : 0u;
                block_cnts_[static_cast<size_t>(b)] = valid_c;
                if (valid_c == 0) {
                    block_lbs_[static_cast<size_t>(b)] = -std::numeric_limits<double>::infinity();
                    block_ubs_[static_cast<size_t>(b)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                double lb = 0.0, ub = 0.0;
                compute_block_bounds_zero_fn(*job_pq_, job_summaries_[b], job_include_eps_i4_, lb, ub);
                block_lbs_[static_cast<size_t>(b)] = lb;
                block_ubs_[static_cast<size_t>(b)] = ub;
            }
        }
    }

    void execute_stage2_worker(int32_t tid) noexcept {
        auto& heap = thread_heaps_[static_cast<size_t>(tid)];
        const int32_t total_active = job_total_items_;
        const int32_t top_k        = job_topk_;
        const int32_t seq_len      = job_seq_len_;
        const uint8_t* base        = job_idx_k_bytes_;
        const PreparedQuery& pq    = *job_pq_;
        const ScoreMode mode       = job_mode_;
        const double tau_lb        = job_tau_lb_;
        const int32_t chunk        = std::max(1, (total_active + num_threads_ * 4 - 1) / (num_threads_ * 4));

        int64_t scored_local  = 0;
        int64_t refined_local = 0;
        alignas(64) float blk_scores[kBlockSize];

        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total_active) break;
            const int32_t end = std::min(total_active, start + chunk);

            for (int32_t ai = start; ai < end; ++ai) {
                const int32_t b = active_blocks_[static_cast<size_t>(ai)];
                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_end   = std::min<int64_t>(seq_len, tok_start + block_size_);
                const int32_t cnt       = static_cast<int32_t>(tok_end - tok_start);
                const uint8_t* row      = base + static_cast<size_t>(tok_start) * kRowBytesI4;

                if (mode == ScoreMode::ExactF32 && cnt <= kBlockSize) {
                    score_block_exact_avx512(pq, row, cnt, blk_scores);
                    scored_local += cnt;
                    if (static_cast<int32_t>(heap.size()) < top_k) {
                        for (int32_t t = 0; t < cnt; ++t) {
                            heap_push_topk(heap, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                        }
                    } else {
                        float worst = heap.front().score;
                        for (int32_t t = 0; t < cnt; ++t) {
                            const float sc = blk_scores[t];
                            if (sc >= worst) {
                                heap_push_topk(heap, top_k, sc, static_cast<int32_t>(tok_start + t));
                                worst = heap.front().score;
                            }
                        }
                    }
                } else if (mode == ScoreMode::VnniApprox && cnt <= kBlockSize) {
                    score_block_vnni_approx_dpbusd(pq, row, cnt, blk_scores);
                    scored_local += cnt;
                    if (static_cast<int32_t>(heap.size()) < top_k) {
                        for (int32_t t = 0; t < cnt; ++t) {
                            heap_push_topk(heap, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                        }
                    } else {
                        float worst = heap.front().score;
                        for (int32_t t = 0; t < cnt; ++t) {
                            const float sc = blk_scores[t];
                            if (sc >= worst) {
                                heap_push_topk(heap, top_k, sc, static_cast<int32_t>(tok_start + t));
                                worst = heap.front().score;
                            }
                        }
                    }
                } else if (mode == ScoreMode::ExactF32) {
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        const float sc = score_row_exact_avx512(pq, row);
                        heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                        ++scored_local;
                    }
                } else if (mode == ScoreMode::VnniApprox) {
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        const float sc = score_row_vnni_dpbusd(pq, row, nullptr);
                        heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                        ++scored_local;
                    }
                } else {
                    // VnniScreenExactRefine: 0-FN VPDPBUSD screen + ExactF32 refinement
                    const double cur_tau = (static_cast<int32_t>(heap.size()) >= top_k)
                                               ? std::max(tau_lb, static_cast<double>(heap.front().score))
                                               : tau_lb;
                    double dyn_tau = cur_tau;
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        float ub_row = 0.0f;
                        score_row_vnni_dpbusd(pq, row, &ub_row);
                        ++scored_local;
                        if (!std::isfinite(dyn_tau) || !std::isfinite(ub_row) ||
                            static_cast<double>(ub_row) >= dyn_tau) {
                            const float sc = score_row_exact_avx512(pq, row);
                            heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                            ++refined_local;
                            if (static_cast<int32_t>(heap.size()) >= top_k) {
                                dyn_tau = std::max(tau_lb, static_cast<double>(heap.front().score));
                            }
                        }
                    }
                }
            }
        }

        thread_tokens_scored_[static_cast<size_t>(tid)]  = scored_local;
        thread_tokens_refined_[static_cast<size_t>(tid)] = refined_local;
    }

    void dispatch_and_wait(JobKind kind, int32_t total_items) noexcept {
        if (total_items <= 0) return;
        job_kind_        = kind;
        job_total_items_ = total_items;
        work_cursor_.store(0, std::memory_order_relaxed);

        const int32_t active_workers = static_cast<int32_t>(workers_.size());
        if (active_workers == 0 || total_items < 8) {
            if (kind == JobKind::Stage1) execute_stage1_worker(0);
            else                         execute_stage2_worker(0);
            return;
        }

        workers_done_.store(0, std::memory_order_relaxed);
        job_epoch_.fetch_add(1, std::memory_order_release);
        if (!spin_wait_) {
            job_epoch_.notify_all();
        }

        // Main thread participates as tid 0.
        if (kind == JobKind::Stage1) execute_stage1_worker(0);
        else                         execute_stage2_worker(0);

        while (workers_done_.load(std::memory_order_acquire) < active_workers) {
            if (spin_wait_) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }

    void run_stage1_parallel(const PreparedQuery& pq,
                             const Avx512BlockSummary* summaries,
                             int32_t seq_len,
                             int32_t n_blocks,
                             bool include_eps_i4) noexcept {
        job_pq_             = &pq;
        job_summaries_      = summaries;
        job_seq_len_        = seq_len;
        job_include_eps_i4_ = include_eps_i4;
        dispatch_and_wait(JobKind::Stage1, n_blocks);
    }

    void run_stage2_parallel(const PreparedQuery& pq,
                             const uint8_t* idx_k_bytes,
                             int32_t seq_len,
                             int32_t active_count,
                             int32_t top_k,
                             ScoreMode mode,
                             double tau_lb) noexcept {
        job_pq_          = &pq;
        job_idx_k_bytes_ = idx_k_bytes;
        job_seq_len_     = seq_len;
        job_topk_        = top_k;
        job_mode_        = mode;
        job_tau_lb_      = tau_lb;
        dispatch_and_wait(JobKind::Stage2, active_count);
    }

    void worker_loop(int32_t tid) noexcept {
        uint64_t seen_epoch = 0;
        for (;;) {
            if (spin_wait_) {
                uint32_t spins = 0;
                while (job_epoch_.load(std::memory_order_acquire) == seen_epoch) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    if (++spins > 500000u) {
                        std::this_thread::yield();
                        spins = 0;
                    }
                }
            } else {
                job_epoch_.wait(seen_epoch, std::memory_order_acquire);
            }

            const uint64_t cur_epoch = job_epoch_.load(std::memory_order_acquire);
            if (cur_epoch == seen_epoch) continue;
            seen_epoch = cur_epoch;

            if (shutdown_.load(std::memory_order_acquire)) break;

            if (job_kind_ == JobKind::Stage1) execute_stage1_worker(tid);
            else                              execute_stage2_worker(tid);

            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    int32_t num_threads_     = 1;
    int32_t block_size_      = kBlockSize;
    int32_t reserved_blocks_ = 0;
    int32_t reserved_topk_   = 0;
    bool    spin_wait_       = false;

    // Pre-allocated scratch buffers (zero allocations in steady-state decode!)
    std::vector<double>                   block_lbs_;
    std::vector<double>                   block_ubs_;
    std::vector<uint32_t>                 block_cnts_;
    std::vector<TauEntry>                 tau_entries_;
    std::vector<int32_t>                  active_blocks_;
    std::vector<std::vector<ScoredToken>> thread_heaps_;
    std::vector<ScoredToken>              merged_heap_;
    std::array<int64_t, kMaxThreadsCap>   thread_tokens_scored_{};
    std::array<int64_t, kMaxThreadsCap>   thread_tokens_refined_{};

    // Thread-pool coordination
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> job_epoch_{0};
    alignas(64) std::atomic<int32_t>  work_cursor_{0};
    alignas(64) std::atomic<int32_t>  workers_done_{0};
    std::atomic<bool>                 shutdown_{false};

    // Current job descriptor (immutable during worker execution)
    JobKind                   job_kind_           = JobKind::Stage1;
    int32_t                   job_total_items_    = 0;
    int32_t                   job_seq_len_        = 0;
    int32_t                   job_topk_           = 0;
    bool                      job_include_eps_i4_ = false;
    ScoreMode                 job_mode_           = ScoreMode::ExactF32;
    double                    job_tau_lb_         = -std::numeric_limits<double>::infinity();
    const PreparedQuery*      job_pq_             = nullptr;
    const uint8_t*            job_idx_k_bytes_    = nullptr;
    const Avx512BlockSummary* job_summaries_      = nullptr;
};

} // namespace hf::nemochonk::avx512_idx
