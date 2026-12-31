#pragma once

// ============================================================================
// Wave-79: On-Demand OpticPak 756x756 Vision Runtime (0 B Permanent VRAM)
//
// Standalone C++20 host runtime + GPU streaming contract for Core v7++
// (NemoChonk-95B / Tekken v15) using the real C-2b OpticPak artifacts:
//   - vision_mmproj_ema_bf16.safetensors       (3,339,268,144 B, 276 BF16 tensors)
//   - opticpak_anchored_reentry_ema_bf16.safetensors (528,712 B, 3 BF16 tensors)
//   - vision_twin_heads.safetensors            (1,575,868 B, 5 F32 tensors)
//
// Mathematical parity grounded directly in:
//   - nemochonk_torch/vision_mmproj.py (NemoChonkVisionMMProj):
//       1) Aspect-preserving bicubic resize (merge_unit=28, default max=756)
//       2) CLIP/Pixtral normalize: mean=(0.48145466, 0.4578275, 0.40821073),
//                                  std =(0.26862954, 0.26130258, 0.27577711)
//       3) patch_conv [2048, 3, 14, 14] (stride 14, no bias) -> ln_pre RMSNorm
//       4) 30-layer Pixtral ViT: pre-RMSNorm, Mistral-native 2D axial RoPE
//          (first half freqs[0::2]->row, second half freqs[1::2]->col,
//           complex adjacent-pair rotation (2k, 2k+1)),
//          bidirectional SDPA, SwiGLU FFN (2048 -> 6144 -> 2048)
//       5) Optional C-2b AnchoredReEntry (train_vision_mmproj_nemochonk.py):
//          capture h_22 (input of 0-indexed layer 22); after layer 29:
//          x = h_final - mu; x /= sqrt(mean(x^2) + 1e-12);
//          h_22' = h_22 + alpha * (W_up @ (W_down @ x)); re-run layers 22..29
//       6) pre_mm_projector_norm RMSNorm(2048) BEFORE patch_merger!
//       7) patch_merger: channel-major F.unfold [d, dy, dx] -> Linear(8192->2048)
//       8) vision_language_adapter: w_in(2048->3072) -> GELU(tanh) -> w_out(3072->3072)
//       9) Emit FP16 rows [merged_h * merged_w, 3072] + Tekken v15 placeholder
//          tokens ([IMG]=10, [IMG_BREAK]=12, [IMG_END]=13) for EmbedOverrideTable.
//
// Memory & safety invariants:
//   - 0 B permanent GPU VRAM (weights stay mmap'd in host DDR5; GPU staging
//     buffers are either borrowed from idle prefill scratch or transiently
//     allocated and freed before returning).
//   - Zero subprocesses, zero fork()/popen()/system() calls (pure-C++20
//     PNG/JPEG/BMP/PPM decoder built in for Playwright screenshots!).
//   - Pure C++20 host-safe header (zero HIP/CUDA headers required).
// ============================================================================

#include "nemochonk_opticpak_reentry.hpp"
#include "nemochonk_opticpak_vit.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#endif

namespace hf {
namespace nemochonk {
namespace opticpak {

// ----------------------------------------------------------------------------
// 1. Verified Architecture, Layout, and Token Constants
// ----------------------------------------------------------------------------
inline constexpr std::array<float, 3> kPixtralImageMean = {{
    0.48145466f, 0.4578275f, 0.40821073f
}};
inline constexpr std::array<float, 3> kPixtralImageStd = {{
    0.26862954f, 0.26130258f, 0.27577711f
}};

inline constexpr uint32_t kVitMergeUnit              = kVitPatchSize * kVitSpatialMergeSize;  // 28
inline constexpr uint32_t kOpticPakDefaultMaxSide    = 756u;   // 54x54 patches -> 27x27 = 729 merged
inline constexpr uint32_t kOpticPakHardMaxSide       = 1540u;  // params.json max_image_size
inline constexpr uint32_t kTextHiddenDim             = kVitAdapterHiddenDim;  // 3072
inline constexpr uint32_t kPatchConvInFeatures       = kVitNumChannels * kVitPatchSize * kVitPatchSize;  // 588
inline constexpr float    kReentryRmsEps             = 1e-12f;

inline constexpr int64_t  kTokImg                    = 10;
inline constexpr int64_t  kTokImgBreak               = 12;
inline constexpr int64_t  kTokImgEnd                 = 13;

// Verified per-layer contiguous byte offsets inside vision_mmproj_ema_bf16.safetensors.
// Lexicographical suffix order: wk, wo, wq, wv, attention_norm, w1, w2, w3, ffn_norm.
inline constexpr uint64_t kLayerOffWk       = 0ULL;
inline constexpr uint64_t kLayerOffWo       = 8388608ULL;    // 8.00 MiB
inline constexpr uint64_t kLayerOffWq       = 16777216ULL;   // 16.00 MiB
inline constexpr uint64_t kLayerOffWv       = 25165824ULL;   // 24.00 MiB
inline constexpr uint64_t kLayerOffAttnNorm = 33554432ULL;   // 32.00 MiB
inline constexpr uint64_t kLayerOffW1       = 33558528ULL;   // 32.0039 MiB
inline constexpr uint64_t kLayerOffW2       = 58724352ULL;   // 56.0039 MiB
inline constexpr uint64_t kLayerOffW3       = 83890176ULL;   // 80.0039 MiB
inline constexpr uint64_t kLayerOffFfnNorm  = 109056000ULL;  // 104.0039 MiB

inline constexpr uint64_t kVitLayerAttnChunkBytes = kLayerOffW1;                           // 33,558,528 B (32.004 MiB)
inline constexpr uint64_t kVitLayerFfnChunkBytes  = kVitLayerBytesBf16 - kLayerOffW1;      // 75,501,568 B (72.004 MiB)
inline constexpr uint64_t kVitSubLayerSlotBytes   = kVitLayerFfnChunkBytes;                // max(Attn, FFN) = 72.004 MiB
inline constexpr uint64_t kVitSubLayerPingPong    = 2ULL * kVitSubLayerSlotBytes;          // 151,003,136 B (144.01 MiB)
inline constexpr uint64_t kVitProjectorBytesBf16  =
    (static_cast<uint64_t>(kHiddenDim) * kVitMergedInputDim +
     kHiddenDim +
     static_cast<uint64_t>(kTextHiddenDim) * kHiddenDim +
     static_cast<uint64_t>(kTextHiddenDim) * kTextHiddenDim) * sizeof(uint16_t);           // 65,015,808 B (62.004 MiB)

static_assert(kLayerOffFfnNorm + static_cast<uint64_t>(kHiddenDim) * 2ULL == kVitLayerBytesBf16,
              "Intra-layer tensor offsets must sum exactly to kVitLayerBytesBf16");
static_assert(kVitLayerAttnChunkBytes + kVitLayerFfnChunkBytes == kVitLayerBytesBf16,
              "Sub-layer chunks must partition kVitLayerBytesBf16 without gaps");
static_assert(kVitProjectorBytesBf16 <= kVitLayerBytesBf16,
              "Projector weights (62.0 MiB) must fit inside a single layer weight slot (104.0 MiB)");

// Vision Twin Heads constants (vision_twin_heads.safetensors, F32, 5 tensors).
inline constexpr std::string_view kTwinHeadsExpectedFormat = "opticpak_twin_heads_v1";
inline constexpr uint32_t kTwinHeadsHiddenDim     = 128u;
inline constexpr uint32_t kTwinHeadsNumViews      = 3u;
inline constexpr uint32_t kTwinHeadsTensorCount   = 5u;
inline constexpr uint64_t kTwinHeadsExpectedBytes = 1575868ULL;

// Safety ceilings for untrusted client images (Playwright screenshots, etc.).
inline constexpr uint32_t kMaxDecodedImageSide    = 8192u;
inline constexpr uint64_t kMaxDecodedImagePixels  = 33554432ULL;  // 32 MP
inline constexpr size_t   kMaxEncodedImageBytes   = 64ULL << 20;  // 64 MiB
inline constexpr size_t   kMaxPngInflatedBytes    = 128ULL << 20; // 128 MiB

// ----------------------------------------------------------------------------
// 2. Small FP16 & FNV/SHA-style Fingerprint Helpers (zero external deps)
// ----------------------------------------------------------------------------
inline uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu);
    const uint32_t man = x & 0x007FFFFFu;
    if (exp == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    const int32_t e10 = exp - 127 + 15;
    if (e10 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e10 <= 0) {
        if (e10 < -10) return sign;
        const uint32_t m = man | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e10);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    const uint32_t m16 = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    uint32_t out = (static_cast<uint32_t>(e10) << 10) | m16;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(out));
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h & 0x7C00u) >> 10;
    const uint32_t man = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t m = man;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                ++e;
            }
            bits = sign | ((127u - 15u - e + 1u) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline bool fp16_is_finite(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;
}

// 128-bit identity pair (matches hf::Hash128 hi/lo layout without forcing header coupling).
struct Fingerprint128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
    bool operator==(const Fingerprint128& o) const noexcept { return hi == o.hi && lo == o.lo; }
    bool operator!=(const Fingerprint128& o) const noexcept { return !(*this == o); }
};

namespace detail {

// Compact standalone FIPS 180-4 SHA-256 scalar reference (for projector_hash & content_hash).
inline std::array<uint8_t, 32> sha256_bytes_scalar(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t {
        return (x >> n) | (x << (32u - n));
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t off = 0;
    while (off + 64u <= len) {
        compress(data + off);
        off += 64u;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0 && data) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem < 56u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<size_t>(i)] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));
    }
    compress(tail);
    if (pad_blocks == 2u) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>(h[i] >> 24);
        out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
        out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
        out[4 * i + 3] = static_cast<uint8_t>(h[i]);
    }
    return out;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
// Wave-83: Hardware SHA-NI FIPS 180-4 SHA-256 (bit-identical to sha256_bytes_scalar, ~5.7x faster).
__attribute__((target("sha,ssse3,sse4.1")))
inline void sha256_compress_shani(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);     // CDAB
    state1 = _mm_shuffle_epi32(state1, 0x1B); // EFGH
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8); // ABEF
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);      // CDGH

    for (size_t blk = 0u; blk < nblocks; ++blk) {
        const uint8_t* b = data + blk * 64u;
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 0)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 32)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 48)), shuf_mask);
        __m128i msg;

        // Rounds 0..3
        msg = _mm_add_epi32(msg0, _mm_set_epi32(0xe9b5dba5, 0xb5c0fbcf, 0x71374491, 0x428a2f98));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4..7
        msg = _mm_add_epi32(msg1, _mm_set_epi32(0xab1c5ed5, 0x923f82a4, 0x59f111f1, 0x3956c25b));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 8..11
        msg = _mm_add_epi32(msg2, _mm_set_epi32(0x550c7dc3, 0x243185be, 0x12835b01, 0xd807aa98));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 12..15
        msg = _mm_add_epi32(msg3, _mm_set_epi32(0xc19bf174, 0x9bdc06a7, 0x80deb1fe, 0x72be5d74));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 16..19
        msg = _mm_add_epi32(msg0, _mm_set_epi32(0x240ca1cc, 0x0fc19dc6, 0xefbe4786, 0xe49b69c1));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 20..23
        msg = _mm_add_epi32(msg1, _mm_set_epi32(0x76f988da, 0x5cb0a9dc, 0x4a7484aa, 0x2de92c6f));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 24..27
        msg = _mm_add_epi32(msg2, _mm_set_epi32(0xbf597fc7, 0xb00327c8, 0xa831c66d, 0x983e5152));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 28..31
        msg = _mm_add_epi32(msg3, _mm_set_epi32(0x14292967, 0x06ca6351, 0xd5a79147, 0xc6e00bf3));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 32..35
        msg = _mm_add_epi32(msg0, _mm_set_epi32(0x53380d13, 0x4d2c6dfc, 0x2e1b2138, 0x27b70a85));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 36..39
        msg = _mm_add_epi32(msg1, _mm_set_epi32(0x92722c85, 0x81c2c92e, 0x766a0abb, 0x650a7354));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 40..43
        msg = _mm_add_epi32(msg2, _mm_set_epi32(0xc76c51a3, 0xc24b8b70, 0xa81a664b, 0xa2bfe8a1));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 44..47
        msg = _mm_add_epi32(msg3, _mm_set_epi32(0x106aa070, 0xf40e3585, 0xd6990624, 0xd192e819));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 48..51
        msg = _mm_add_epi32(msg0, _mm_set_epi32(0x34b0bcb5, 0x2748774c, 0x1e376c08, 0x19a4c116));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 52..55
        msg = _mm_add_epi32(msg1, _mm_set_epi32(0x682e6ff3, 0x5b9cca4f, 0x4ed8aa4a, 0x391c0cb3));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56..59
        msg = _mm_add_epi32(msg2, _mm_set_epi32(0x8cc70208, 0x84c87814, 0x78a5636f, 0x748f82ee));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60..63
        msg = _mm_add_epi32(msg3, _mm_set_epi32(0xc67178f2, 0xbef9a3f7, 0xa4506ceb, 0x90befffa));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);     // FEBA
    state1 = _mm_shuffle_epi32(state1, 0xB1);  // DCHG
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);     // DCBA
    state1 = _mm_alignr_epi8(state1, tmp, 8);        // HGFE
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}

inline std::array<uint8_t, 32> sha256_bytes_shani(const uint8_t* data, size_t len) noexcept {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t full_blocks = len / 64u;
    if (full_blocks > 0u) {
        sha256_compress_shani(h, data, full_blocks);
    }
    uint8_t tail[128] = {};
    const size_t rem = len - full_blocks * 64u;
    if (rem > 0u && data) std::memcpy(tail, data + full_blocks * 64u, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem < 56u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<size_t>(i)] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));
    }
    sha256_compress_shani(h, tail, pad_blocks);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>(h[i] >> 24);
        out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
        out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
        out[4 * i + 3] = static_cast<uint8_t>(h[i]);
    }
    return out;
}

inline bool cpu_has_sha_ni() noexcept {
    static const bool supported = []() noexcept -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("sha") &&
               __builtin_cpu_supports("ssse3") &&
               __builtin_cpu_supports("sse4.1");
    }();
    return supported;
}
#endif

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    if (cpu_has_sha_ni()) {
        return sha256_bytes_shani(data, len);
    }
#endif
    return sha256_bytes_scalar(data, len);
}

inline Fingerprint128 sha256_fingerprint_128(const void* data, size_t len) noexcept {
    const auto d = sha256_bytes(static_cast<const uint8_t*>(data), len);
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 8; ++i) {
        hi = (hi << 8) | d[static_cast<size_t>(i)];
        lo = (lo << 8) | d[static_cast<size_t>(8 + i)];
    }
    return Fingerprint128{hi, lo};
}

}  // namespace detail

// ----------------------------------------------------------------------------
// 3. Vision Twin Heads (vision_twin_heads.safetensors: 5 F32 tensors, 1.58 MB)
//    Exact parity with TwinHeads in train_vision_mmproj_nemochonk.py:780-835.
// ----------------------------------------------------------------------------
struct OpticPakTwinHeads {
    bool loaded = false;
    uint32_t in_dim = kTextHiddenDim;         // 3072
    uint32_t hidden_dim = kTwinHeadsHiddenDim;// 128
    uint32_t num_views = kTwinHeadsNumViews;  // 3
    uint64_t trained_steps = 0;
    std::string format;
    std::string source_path;

    std::vector<float> trunk_weight;  // [128, 3072]
    std::vector<float> trunk_bias;    // [128]
    std::vector<float> score_weight;  // [1, 128]
    std::vector<float> score_bias;    // [1]
    std::vector<float> view;          // [3, 128]

    bool is_active() const noexcept { return loaded; }
    size_t payload_bytes_f32() const noexcept {
        return (trunk_weight.size() + trunk_bias.size() +
                score_weight.size() + score_bias.size() + view.size()) * sizeof(float);
    }

    void clear() noexcept {
        loaded = false;
        in_dim = kTextHiddenDim;
        hidden_dim = kTwinHeadsHiddenDim;
        num_views = kTwinHeadsNumViews;
        trained_steps = 0;
        format.clear();
        source_path.clear();
        trunk_weight.clear();
        trunk_bias.clear();
        score_weight.clear();
        score_bias.clear();
        view.clear();
    }
};

inline LoadResult load_twin_heads_from_bytes(
    const uint8_t* data,
    size_t size,
    OpticPakTwinHeads& out,
    std::string_view source_label = "<memory>") {
    out.clear();
    LoadResult res;
    if (!data || size < 8u) {
        res.error = "twin_heads safetensors buffer too small (< 8 bytes)";
        return res;
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, data, sizeof(header_len));
    if (header_len == 0u || header_len > kMaxSafetensorsHeader || header_len > size - 8u) {
        res.error = "invalid twin_heads safetensors header length";
        return res;
    }
    const size_t payload_offset = 8u + static_cast<size_t>(header_len);
    const size_t payload_size = size - payload_offset;

    detail::JsonHeader hdr;
    detail::MiniJsonParser parser(std::string_view(
        reinterpret_cast<const char*>(data + 8u), static_cast<size_t>(header_len)));
    if (!parser.parse_header(hdr, res.error)) return res;

    auto fmt_it = hdr.metadata.find("format");
    if (fmt_it == hdr.metadata.end() || fmt_it->second != kTwinHeadsExpectedFormat) {
        res.error = "unexpected or missing __metadata__.format for vision_twin_heads";
        return res;
    }
    if (hdr.tensors.size() != kTwinHeadsTensorCount) {
        res.error = "expected exactly 5 tensors in vision_twin_heads, got " +
                    std::to_string(hdr.tensors.size());
        return res;
    }

    auto read_f32_tensor = [&](std::string_view name,
                               const std::vector<int64_t>& expected_shape,
                               std::vector<float>& dst,
                               uint64_t& off_b,
                               uint64_t& off_e) -> bool {
        auto it = hdr.tensors.find(std::string(name));
        if (it == hdr.tensors.end()) {
            res.error = "missing twin_heads tensor: " + std::string(name);
            return false;
        }
        const auto& t = it->second;
        if (!t.has_dtype || !t.has_shape || !t.has_offsets || t.dtype != "F32") {
            res.error = "twin_heads tensor must be F32: " + std::string(name);
            return false;
        }
        if (t.shape != expected_shape) {
            res.error = "twin_heads shape mismatch for: " + std::string(name);
            return false;
        }
        uint64_t elems = 1;
        for (int64_t d : expected_shape) elems *= static_cast<uint64_t>(d);
        const uint64_t expected_bytes = elems * sizeof(float);
        if (t.offset_end < t.offset_begin || t.offset_end > payload_size ||
            t.offset_end - t.offset_begin != expected_bytes) {
            res.error = "twin_heads offset/size mismatch for: " + std::string(name);
            return false;
        }
        dst.resize(static_cast<size_t>(elems));
        std::memcpy(dst.data(), data + payload_offset + static_cast<size_t>(t.offset_begin),
                    static_cast<size_t>(expected_bytes));
        for (size_t i = 0; i < dst.size(); ++i) {
            if (!std::isfinite(dst[i])) {
                res.error = "non-finite F32 element in twin_heads tensor: " + std::string(name);
                return false;
            }
        }
        off_b = t.offset_begin;
        off_e = t.offset_end;
        return true;
    };

    OpticPakTwinHeads tmp;
    tmp.format = fmt_it->second;
    tmp.source_path = std::string(source_label);
    if (auto it = hdr.metadata.find("trained_steps"); it != hdr.metadata.end()) {
        char* endp = nullptr;
        unsigned long long v = std::strtoull(it->second.c_str(), &endp, 10);
        if (endp && *endp == '\0') tmp.trained_steps = static_cast<uint64_t>(v);
    }

    std::array<std::pair<uint64_t, uint64_t>, 5> ranges{};
    if (!read_f32_tensor("trunk.weight", {128, 3072}, tmp.trunk_weight, ranges[0].first, ranges[0].second) ||
        !read_f32_tensor("trunk.bias", {128}, tmp.trunk_bias, ranges[1].first, ranges[1].second) ||
        !read_f32_tensor("score.weight", {1, 128}, tmp.score_weight, ranges[2].first, ranges[2].second) ||
        !read_f32_tensor("score.bias", {1}, tmp.score_bias, ranges[3].first, ranges[3].second) ||
        !read_f32_tensor("view", {3, 128}, tmp.view, ranges[4].first, ranges[4].second)) {
        return res;
    }

    std::sort(ranges.begin(), ranges.end());
    uint64_t cur = 0;
    for (const auto& r : ranges) {
        if (r.first != cur) {
            res.error = "twin_heads data_offsets overlap or contain gaps";
            return res;
        }
        cur = r.second;
    }
    if (cur != payload_size) {
        res.error = "twin_heads has trailing unreferenced payload bytes";
        return res;
    }

    tmp.loaded = true;
    out = std::move(tmp);
    res.ok = true;
    return res;
}

inline LoadResult load_twin_heads_safetensors(
    const std::string& path,
    OpticPakTwinHeads& out) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return {false, "failed to open twin_heads file: " + path};
    const auto end_pos = f.tellg();
    if (end_pos <= 0) return {false, "empty twin_heads file: " + path};
    const size_t file_size = static_cast<size_t>(end_pos);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(file_size);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_size))) {
        return {false, "failed to read twin_heads file: " + path};
    }
    return load_twin_heads_from_bytes(buf.data(), buf.size(), out, path);
}

// Computes TwinHeads hidden state: GELU_exact(trunk(LayerNorm_no_affine(z, eps=1e-5))).
inline bool run_twin_heads_hidden_f32(
    const OpticPakTwinHeads& th,
    const float* z_projected,   // [n_tokens, 3072]
    size_t n_tokens,
    std::vector<float>& out_hidden) {  // [n_tokens, 128]
    out_hidden.clear();
    if (!th.loaded || !z_projected || n_tokens == 0u) return false;
    const uint32_t D = th.in_dim;
    const uint32_t H = th.hidden_dim;
    out_hidden.assign(n_tokens * H, 0.0f);
    std::vector<float> zn(D, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        const float* zt = z_projected + t * D;
        double mean = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            if (!std::isfinite(zt[i])) return false;
            mean += static_cast<double>(zt[i]);
        }
        mean /= static_cast<double>(D);
        double var = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double d = static_cast<double>(zt[i]) - mean;
            var += d * d;
        }
        var /= static_cast<double>(D);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + 1e-5f);
        for (uint32_t i = 0; i < D; ++i) {
            zn[i] = static_cast<float>(static_cast<double>(zt[i]) - mean) * inv_std;
        }
        float* ht = out_hidden.data() + t * H;
        for (uint32_t o = 0; o < H; ++o) {
            const float* wrow = th.trunk_weight.data() + static_cast<size_t>(o) * D;
            double acc = static_cast<double>(th.trunk_bias[o]);
            for (uint32_t i = 0; i < D; ++i) {
                acc += static_cast<double>(wrow[i]) * static_cast<double>(zn[i]);
            }
            const float v = detail::gelu_exact_f32(static_cast<float>(acc));
            if (!std::isfinite(v)) return false;
            ht[o] = v;
        }
    }
    return true;
}

// Single-image defect logits per merged visual token: score(hidden(z)) [n_tokens].
inline bool run_twin_heads_defect_logits_f32(
    const OpticPakTwinHeads& th,
    const float* z_projected,
    size_t n_tokens,
    std::vector<float>& out_logits) {
    out_logits.clear();
    std::vector<float> hid;
    if (!run_twin_heads_hidden_f32(th, z_projected, n_tokens, hid)) return false;
    const uint32_t H = th.hidden_dim;
    out_logits.assign(n_tokens, 0.0f);
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* ht = hid.data() + t * H;
        double acc = static_cast<double>(th.score_bias[0]);
        for (uint32_t i = 0; i < H; ++i) {
            acc += static_cast<double>(th.score_weight[i]) * static_cast<double>(ht[i]);
        }
        const float v = static_cast<float>(acc);
        if (!std::isfinite(v)) return false;
        out_logits[t] = v;
    }
    return true;
}

// ----------------------------------------------------------------------------
// 4. Training-Exact C-2b Anchored Re-Entry & Pixtral Reference Math
//    Matches train_vision_mmproj_nemochonk.py:1027 & vision_mmproj.py:254-563!
// ----------------------------------------------------------------------------

// Exact C-2b AnchoredReEntry (train_vision_mmproj_nemochonk.py:1027):
//   x      = h_final - mu
//   x_norm = x * rsqrt(mean(x^2) + 1e-12)
//   h_out  = h_mid + alpha * (W_up @ (W_down @ x_norm))
// Safe when h_out == h_mid or h_out == h_final.
inline bool apply_anchored_reentry_c2b(
    const OpticPakReentryWeights& w,
    const float* h_mid,
    const float* h_final,
    float* h_out,
    size_t n_tokens,
    float alpha = 1.0f,
    float eps = kReentryRmsEps) noexcept {
    if (!h_mid || !h_final || !h_out) return false;
    if (n_tokens == 0u) return true;

    const size_t H = static_cast<size_t>(w.hidden_dim);
    if (!w.loaded || alpha == 0.0f) {
        if (h_out != h_mid) {
            std::memcpy(h_out, h_mid, n_tokens * H * sizeof(float));
        }
        return true;
    }
    if (!std::isfinite(alpha) || eps < 0.0f || !std::isfinite(eps)) return false;

    const size_t R = static_cast<size_t>(w.rank);
    if (w.down_f32.size() != R * H || w.up_f32.size() != H * R || w.mu_f32.size() != H) {
        return false;
    }

    std::vector<float> x_norm(H, 0.0f);
    std::vector<float> z(R, 0.0f);
    std::vector<float> mid_copy(H, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        const float* mt = h_mid + t * H;
        const float* ft = h_final + t * H;
        float* ot = h_out + t * H;
        std::memcpy(mid_copy.data(), mt, H * sizeof(float));

        double ss = 0.0;
        for (size_t j = 0; j < H; ++j) {
            if (!std::isfinite(mid_copy[j]) || !std::isfinite(ft[j])) return false;
            const double diff = static_cast<double>(ft[j]) - static_cast<double>(w.mu_f32[j]);
            x_norm[j] = static_cast<float>(diff);
            ss += diff * diff;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
        for (size_t j = 0; j < H; ++j) {
            x_norm[j] *= inv_rms;
        }

        for (size_t r = 0; r < R; ++r) {
            const float* dr = w.down_f32.data() + r * H;
            double acc = 0.0;
            for (size_t j = 0; j < H; ++j) {
                acc += static_cast<double>(dr[j]) * static_cast<double>(x_norm[j]);
            }
            z[r] = static_cast<float>(acc);
        }

        for (size_t i = 0; i < H; ++i) {
            const float* ui = w.up_f32.data() + i * R;
            double acc = 0.0;
            for (size_t r = 0; r < R; ++r) {
                acc += static_cast<double>(ui[r]) * static_cast<double>(z[r]);
            }
            const float out_v = static_cast<float>(
                static_cast<double>(mid_copy[i]) + static_cast<double>(alpha) * acc);
            if (!std::isfinite(out_v)) return false;
            ot[i] = out_v;
        }
    }
    return true;
}

// Exact Mistral-native Pixtral 2D axial RoPE tables matching
// mistral_inference.rope.precompute_freqs_cis_2d:
//   freqs[m] = theta^(-2*m / head_dim) for m = 0 .. head_dim/2 - 1
//   row_half = ceil(half / 2) (= 32 for head_dim=128)
//   k in [0, row_half):    angle = row * freqs[2*k]                 (freqs[0::2])
//   k in [row_half, half): angle = col * freqs[2*(k-row_half) + 1]  (freqs[1::2])
// Outputs cos_half[n_tokens * (head_dim/2)] and sin_half[n_tokens * (head_dim/2)].
inline bool compute_pixtral_2d_rope_tables(
    const PatchCoord* coords,
    size_t n_tokens,
    uint32_t head_dim,
    float rope_theta,
    std::vector<float>& cos_half,
    std::vector<float>& sin_half) {
    cos_half.clear();
    sin_half.clear();
    if (!coords || n_tokens == 0u || head_dim < 2u || (head_dim % 2u) != 0u || rope_theta <= 0.0f) {
        return false;
    }
    const uint32_t half = head_dim / 2u;
    const uint32_t row_half = (half + 1u) / 2u;
    std::vector<float> freqs(half, 0.0f);
    for (uint32_t m = 0; m < half; ++m) {
        freqs[m] = std::pow(rope_theta, -static_cast<float>(2u * m) / static_cast<float>(head_dim));
    }
    cos_half.resize(n_tokens * half);
    sin_half.resize(n_tokens * half);
    for (size_t t = 0; t < n_tokens; ++t) {
        const float r = static_cast<float>(coords[t].row);
        const float c = static_cast<float>(coords[t].col);
        float* ct = cos_half.data() + t * half;
        float* st = sin_half.data() + t * half;
        for (uint32_t k = 0; k < half; ++k) {
            const bool is_col = (k >= row_half);
            const uint32_t freq_idx = is_col ? (2u * (k - row_half) + 1u) : (2u * k);
            const float angle = (is_col ? c : r) * freqs[freq_idx];
            ct[k] = std::cos(angle);
            st[k] = std::sin(angle);
        }
    }
    return true;
}

// Complex adjacent-pair 2D RoPE on one head vector [head_dim], matching
// mistral_inference.rope.apply_rotary_emb:
//   (vec[2k] + i*vec[2k+1]) * (cos[k] + i*sin[k])
inline void apply_pixtral_2d_rope_head_f32(
    float* vec,
    uint32_t head_dim,
    const float* cos_half_tok,
    const float* sin_half_tok) noexcept {
    const uint32_t half = head_dim / 2u;
    for (uint32_t k = 0; k < half; ++k) {
        const uint32_t pair = k * 2u;
        const float x0 = vec[pair];
        const float x1 = vec[pair + 1u];
        const float c = cos_half_tok[k];
        const float s = sin_half_tok[k];
        vec[pair]      = x0 * c - x1 * s;
        vec[pair + 1u] = x0 * s + x1 * c;
    }
}

// Exact Mistral-native Pixtral ViT block reference (complex adjacent-pair 2D RoPE + bidirectional SDPA + SwiGLU).
inline bool run_pixtral_vit_block_cpu_ref(
    const VitRefConfig& cfg,
    const VitBlockWeightsF32& w,
    const float* x_in,
    const PatchCoord* coords,
    size_t n_tokens,
    float* x_out) {
    if (!x_in || !x_out || !coords || n_tokens == 0u) return false;
    const uint32_t H = cfg.hidden_dim;
    const uint32_t I = cfg.intermediate_dim;
    const uint32_t n_heads = cfg.num_heads;
    const uint32_t D = cfg.head_dim;
    if (H == 0u || I == 0u || n_heads == 0u || D == 0u || n_heads * D != H || (D % 2u) != 0u) {
        return false;
    }
    if (w.attn_norm.size() != H || w.ffn_norm.size() != H ||
        w.wq.size() != static_cast<size_t>(H) * H ||
        w.wk.size() != static_cast<size_t>(H) * H ||
        w.wv.size() != static_cast<size_t>(H) * H ||
        w.wo.size() != static_cast<size_t>(H) * H ||
        w.w1.size() != static_cast<size_t>(I) * H ||
        w.w2.size() != static_cast<size_t>(H) * I ||
        w.w3.size() != static_cast<size_t>(I) * H) {
        return false;
    }

    std::vector<float> cos_half, sin_half;
    if (!compute_pixtral_2d_rope_tables(coords, n_tokens, D, cfg.rope_theta, cos_half, sin_half)) {
        return false;
    }
    const uint32_t half = D / 2u;

    std::vector<float> q(n_tokens * H, 0.0f);
    std::vector<float> k(n_tokens * H, 0.0f);
    std::vector<float> v(n_tokens * H, 0.0f);
    std::vector<float> norm(H, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        detail::rmsnorm_vec_f32(x_in + t * H, w.attn_norm.data(), norm.data(), H, cfg.rms_eps);
        float* qt = q.data() + t * H;
        float* kt = k.data() + t * H;
        float* vt = v.data() + t * H;
        detail::matvec_f32(w.wq.data(), norm.data(), qt, H, H);
        detail::matvec_f32(w.wk.data(), norm.data(), kt, H, H);
        detail::matvec_f32(w.wv.data(), norm.data(), vt, H, H);
        const float* ct = cos_half.data() + t * half;
        const float* st = sin_half.data() + t * half;
        for (uint32_t h = 0; h < n_heads; ++h) {
            apply_pixtral_2d_rope_head_f32(qt + h * D, D, ct, st);
            apply_pixtral_2d_rope_head_f32(kt + h * D, D, ct, st);
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> attn_ctx(n_tokens * H, 0.0f);
    std::vector<float> scores(n_tokens, 0.0f);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* qth = q.data() + t * H + h * D;
            float max_s = -std::numeric_limits<float>::infinity();
            for (size_t s = 0; s < n_tokens; ++s) {
                const float* ksh = k.data() + s * H + h * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(qth[d]) * static_cast<double>(ksh[d]);
                }
                const float sc = static_cast<float>(dot) * scale;
                scores[s] = sc;
                if (sc > max_s) max_s = sc;
            }
            double denom = 0.0;
            for (size_t s = 0; s < n_tokens; ++s) {
                const float e = std::exp(scores[s] - max_s);
                scores[s] = e;
                denom += static_cast<double>(e);
            }
            const float inv_denom = static_cast<float>(1.0 / denom);
            float* oth = attn_ctx.data() + t * H + h * D;
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t s = 0; s < n_tokens; ++s) {
                    acc += static_cast<double>(scores[s] * inv_denom) *
                           static_cast<double>(v[s * H + h * D + d]);
                }
                oth[d] = static_cast<float>(acc);
            }
        }
    }

    std::vector<float> proj(H, 0.0f), x_mid(H, 0.0f), gate(I, 0.0f), up(I, 0.0f), ffn_h(I, 0.0f), ffn_out(H, 0.0f);
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_in + t * H;
        detail::matvec_f32(w.wo.data(), attn_ctx.data() + t * H, proj.data(), H, H);
        for (uint32_t i = 0; i < H; ++i) x_mid[i] = xt[i] + proj[i];
        detail::rmsnorm_vec_f32(x_mid.data(), w.ffn_norm.data(), norm.data(), H, cfg.rms_eps);
        detail::matvec_f32(w.w1.data(), norm.data(), gate.data(), I, H);
        detail::matvec_f32(w.w3.data(), norm.data(), up.data(), I, H);
        for (uint32_t i = 0; i < I; ++i) ffn_h[i] = detail::silu_f32(gate[i]) * up[i];
        detail::matvec_f32(w.w2.data(), ffn_h.data(), ffn_out.data(), H, I);
        float* yt = x_out + t * H;
        for (uint32_t i = 0; i < H; ++i) {
            const float val = x_mid[i] + ffn_out[i];
            if (!std::isfinite(val)) return false;
            yt[i] = val;
        }
    }
    return true;
}

// Exact Pixtral Projector reference matching NemoChonkVisionMMProj::encode_images
// (vision_mmproj.py:482-563):
//   1) pre_mm_projector_norm RMSNorm(H) on raw patches [hp*wp, H]
//   2) PatchMerger channel-major F.unfold: concat[d*sm*sm + dy*sm + dx] -> merging_layer [H, H*sm*sm]
//   3) VisionLanguageAdapter: w_in [A, H] -> GELU(tanh) -> w_out [A, A]
inline bool run_pixtral_projector_cpu_ref(
    const VitRefConfig& cfg,
    const ProjectorWeightsF32& proj,
    const float* raw_patches,
    uint32_t grid_h,
    uint32_t grid_w,
    std::vector<float>& out_tokens,
    uint32_t& out_merged_h,
    uint32_t& out_merged_w) {
    out_tokens.clear();
    out_merged_h = 0;
    out_merged_w = 0;

    const uint32_t H = cfg.hidden_dim;
    const uint32_t M = cfg.spatial_merge_size;
    const uint32_t A = cfg.adapter_hidden_dim;
    const uint32_t M2 = M * M;
    const uint32_t merged_in = H * M2;

    if (!raw_patches || H == 0u || M == 0u || A == 0u) return false;
    if (grid_h == 0u || grid_w == 0u || (grid_h % M) != 0u || (grid_w % M) != 0u) return false;
    if (proj.merging_layer.size() != static_cast<size_t>(H) * merged_in ||
        proj.pre_mm_projector_norm.size() != H ||
        proj.adapter_w_in.size() != static_cast<size_t>(A) * H ||
        proj.adapter_w_out.size() != static_cast<size_t>(A) * A) {
        return false;
    }

    const size_t n_raw = static_cast<size_t>(grid_h) * grid_w;
    std::vector<float> normed_raw(n_raw * H, 0.0f);
    for (size_t t = 0; t < n_raw; ++t) {
        detail::rmsnorm_vec_f32(
            raw_patches + t * H, proj.pre_mm_projector_norm.data(),
            normed_raw.data() + t * H, H, cfg.rms_eps);
    }

    out_merged_h = grid_h / M;
    out_merged_w = grid_w / M;
    const size_t n_merged = static_cast<size_t>(out_merged_h) * out_merged_w;
    out_tokens.assign(n_merged * A, 0.0f);

    std::vector<float> unfolded(merged_in, 0.0f);
    std::vector<float> merged(H, 0.0f);
    std::vector<float> hidden(A, 0.0f);

    for (uint32_t mr = 0; mr < out_merged_h; ++mr) {
        for (uint32_t mc = 0; mc < out_merged_w; ++mc) {
            // Exact PyTorch F.unfold([1, H, hp, wp], kernel=M, stride=M):
            // feature index is d * (M*M) + dy * M + dx!
            for (uint32_t d = 0; d < H; ++d) {
                for (uint32_t dy = 0; dy < M; ++dy) {
                    for (uint32_t dx = 0; dx < M; ++dx) {
                        const uint32_t r = mr * M + dy;
                        const uint32_t c = mc * M + dx;
                        const size_t src_tok = static_cast<size_t>(r) * grid_w + c;
                        unfolded[static_cast<size_t>(d) * M2 + dy * M + dx] =
                            normed_raw[src_tok * H + d];
                    }
                }
            }

            detail::matvec_f32(proj.merging_layer.data(), unfolded.data(), merged.data(), H, merged_in);
            detail::matvec_f32(proj.adapter_w_in.data(), merged.data(), hidden.data(), A, H);
            for (uint32_t i = 0; i < A; ++i) {
                hidden[i] = cfg.gelu_tanh_approx
                                ? detail::gelu_tanh_f32(hidden[i])
                                : detail::gelu_exact_f32(hidden[i]);
            }
            float* dst = out_tokens.data() + (static_cast<size_t>(mr) * out_merged_w + mc) * A;
            detail::matvec_f32(proj.adapter_w_out.data(), hidden.data(), dst, A, A);
            for (uint32_t i = 0; i < A; ++i) {
                if (!std::isfinite(dst[i])) return false;
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 5. Self-Contained Pure-C++20 Image Decoder (PNG, Baseline JPEG, BMP, PPM)
//    Zero subprocesses, zero fork()/popen()/system(), zero third-party libs.
// ----------------------------------------------------------------------------
enum class ImageFormat : uint8_t {
    Unknown = 0,
    Png     = 1,
    Jpeg    = 2,
    Bmp     = 3,
    Ppm     = 4,
    Webp    = 5,
};

struct ImageHeaderInfo {
    ImageFormat format = ImageFormat::Unknown;
    uint32_t width = 0;
    uint32_t height = 0;
    uint8_t channels = 0;
    uint8_t bit_depth = 8;
};

struct RgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;  // width * height * 3 interleaved RGB24

    bool empty() const noexcept {
        return width == 0u || height == 0u || rgb.size() != static_cast<size_t>(width) * height * 3u;
    }
};

using ExternalImageDecoderFn = std::function<bool(const uint8_t*, size_t, RgbImage&, std::string&)>;

inline std::vector<uint8_t> decode_base64_bytes(std::string_view in) {
    static constexpr auto kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) {
            t[static_cast<unsigned char>(alpha[i])] = static_cast<int8_t>(i);
        }
        return t;
    }();
    std::vector<uint8_t> out;
    out.reserve((in.size() / 4u) * 3u + 3u);
    int acc = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=' || ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') continue;
        const int8_t v = kTable[static_cast<unsigned char>(ch)];
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

inline bool parse_image_data_uri(
    std::string_view uri,
    std::string& out_mime,
    std::vector<uint8_t>& out_bytes,
    std::string& err) {
    out_mime.clear();
    out_bytes.clear();
    if (uri.size() < 5u || uri.substr(0, 5) != "data:") {
        err = "image source is not a data: URI";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data: URI (missing comma)";
        return false;
    }
    const std::string_view header = uri.substr(5, comma - 5);
    if (header.find(";base64") == std::string_view::npos) {
        err = "image data: URI must be base64-encoded";
        return false;
    }
    const size_t semi = header.find(';');
    out_mime = std::string(header.substr(0, semi));
    for (char& c : out_mime) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string_view payload = uri.substr(comma + 1);
    if (payload.empty()) {
        err = "image data: URI has empty payload";
        return false;
    }
    if ((payload.size() / 4u) * 3u > kMaxEncodedImageBytes) {
        err = "image data: URI exceeds 64 MiB limit";
        return false;
    }
    out_bytes = decode_base64_bytes(payload);
    if (out_bytes.empty()) {
        err = "image data: URI base64 decoded to 0 bytes";
        return false;
    }
    return true;
}

namespace img_detail {

inline uint16_t rd_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline uint32_t rd_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}
inline uint16_t rd_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t rd_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
inline uint8_t clamp_u8(int v) noexcept {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// ---- RFC 1951 DEFLATE Inflate (stored + fixed + dynamic Huffman) ----
struct DeflateBitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    bool ensure(int n) noexcept {
        while (bit_cnt < n) {
            if (pos >= size) return false;
            bit_buf |= static_cast<uint32_t>(data[pos++]) << bit_cnt;
            bit_cnt += 8;
        }
        return true;
    }
    bool read_bits(int n, uint32_t& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }
    void align_byte() noexcept {
        const int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }
    bool read_aligned_bytes(uint8_t* dst, size_t n) noexcept {
        align_byte();
        while (bit_cnt >= 8 && n > 0) {
            *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8;
            --n;
        }
        if (pos + n > size) return false;
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }
};

struct DeflateHuff {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::array<uint16_t, 320> symbols{};
    int max_len = 0;

    bool build(const uint8_t* lengths, int num_syms) noexcept {
        count.fill(0);
        max_len = 0;
        for (int i = 0; i < num_syms; ++i) {
            const int l = lengths[i];
            if (l > kMaxBits) return false;
            if (l > 0) {
                ++count[static_cast<size_t>(l)];
                if (l > max_len) max_len = l;
            }
        }
        if (max_len == 0) return true;
        int left = 1;
        for (int len = 1; len <= kMaxBits; ++len) {
            left <<= 1;
            left -= count[static_cast<size_t>(len)];
            if (left < 0) return false;
        }
        std::array<int, kMaxBits + 1> offs{};
        int total = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            offs[static_cast<size_t>(len)] = total;
            total += count[static_cast<size_t>(len)];
        }
        if (total > static_cast<int>(symbols.size())) return false;
        for (int sym = 0; sym < num_syms; ++sym) {
            const int l = lengths[sym];
            if (l > 0) {
                symbols[static_cast<size_t>(offs[static_cast<size_t>(l)]++)] = static_cast<uint16_t>(sym);
            }
        }
        return true;
    }

    bool decode(DeflateBitReader& br, int& out_sym) const noexcept {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= max_len; ++len) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) return false;
            code |= static_cast<int>(bit);
            const int cnt = count[static_cast<size_t>(len)];
            if (code - cnt < first) {
                out_sym = symbols[static_cast<size_t>(index + (code - first))];
                return true;
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        return false;
    }
};

inline bool inflate_zlib_stream(
    const uint8_t* src,
    size_t src_size,
    std::vector<uint8_t>& out,
    size_t max_out_bytes,
    std::string& err) {
    out.clear();
    if (!src || src_size < 6u) {
        err = "zlib stream too short";
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u || ((static_cast<uint16_t>(cmf) * 256u + flg) % 31u) != 0u) {
        err = "invalid zlib header";
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        err = "preset zlib dictionary unsupported";
        return false;
    }

    DeflateBitReader br;
    br.data = src + 2u;
    br.size = src_size - 2u;

    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr uint8_t kCodeOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err = "truncated deflate block header";
            return false;
        }
        if (btype == 0u) {
            uint8_t hdr4[4] = {};
            if (!br.read_aligned_bytes(hdr4, 4u)) {
                err = "truncated stored deflate block";
                return false;
            }
            const uint16_t len = rd_le16(hdr4);
            const uint16_t nlen = rd_le16(hdr4 + 2);
            if (static_cast<uint16_t>(~len) != nlen) {
                err = "corrupt stored deflate block length";
                return false;
            }
            if (out.size() + len > max_out_bytes) {
                err = "PNG inflated size exceeds safety limit";
                return false;
            }
            const size_t old_sz = out.size();
            out.resize(old_sz + len);
            if (!br.read_aligned_bytes(out.data() + old_sz, len)) {
                err = "truncated stored deflate payload";
                return false;
            }
        } else if (btype == 1u || btype == 2u) {
            DeflateHuff lit_huff, dist_huff;
            if (btype == 1u) {
                std::array<uint8_t, 288> ll{};
                for (int i = 0; i <= 143; ++i) ll[static_cast<size_t>(i)] = 8;
                for (int i = 144; i <= 255; ++i) ll[static_cast<size_t>(i)] = 9;
                for (int i = 256; i <= 279; ++i) ll[static_cast<size_t>(i)] = 7;
                for (int i = 280; i <= 287; ++i) ll[static_cast<size_t>(i)] = 8;
                std::array<uint8_t, 32> dl{};
                dl.fill(5);
                if (!lit_huff.build(ll.data(), 288) || !dist_huff.build(dl.data(), 32)) {
                    err = "failed building fixed Huffman tables";
                    return false;
                }
            } else {
                uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
                if (!br.read_bits(5, hlit_r) || !br.read_bits(5, hdist_r) || !br.read_bits(4, hclen_r)) {
                    err = "truncated dynamic Huffman header";
                    return false;
                }
                const int hlit = static_cast<int>(hlit_r) + 257;
                const int hdist = static_cast<int>(hdist_r) + 1;
                const int hclen = static_cast<int>(hclen_r) + 4;
                if (hlit > 286 || hdist > 30) {
                    err = "invalid dynamic Huffman table sizes";
                    return false;
                }
                std::array<uint8_t, 19> cl_lens{};
                for (int i = 0; i < hclen; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        err = "truncated code-length table";
                        return false;
                    }
                    cl_lens[kCodeOrder[i]] = static_cast<uint8_t>(v);
                }
                DeflateHuff cl_huff;
                if (!cl_huff.build(cl_lens.data(), 19)) {
                    err = "invalid code-length Huffman table";
                    return false;
                }
                std::array<uint8_t, 320> lens{};
                int idx = 0;
                const int total_codes = hlit + hdist;
                while (idx < total_codes) {
                    int sym = 0;
                    if (!cl_huff.decode(br, sym)) {
                        err = "failed decoding Huffman lengths";
                        return false;
                    }
                    if (sym < 16) {
                        lens[static_cast<size_t>(idx++)] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) { err = "invalid repeat code 16"; return false; }
                        uint32_t rep = 0;
                        if (!br.read_bits(2, rep)) { err = "truncated repeat 16"; return false; }
                        const int cnt = static_cast<int>(rep) + 3;
                        if (idx + cnt > total_codes) { err = "repeat 16 overflow"; return false; }
                        const uint8_t prev = lens[static_cast<size_t>(idx - 1)];
                        for (int k = 0; k < cnt; ++k) lens[static_cast<size_t>(idx++)] = prev;
                    } else if (sym == 17) {
                        uint32_t rep = 0;
                        if (!br.read_bits(3, rep)) { err = "truncated repeat 17"; return false; }
                        const int cnt = static_cast<int>(rep) + 3;
                        if (idx + cnt > total_codes) { err = "repeat 17 overflow"; return false; }
                        for (int k = 0; k < cnt; ++k) lens[static_cast<size_t>(idx++)] = 0;
                    } else if (sym == 18) {
                        uint32_t rep = 0;
                        if (!br.read_bits(7, rep)) { err = "truncated repeat 18"; return false; }
                        const int cnt = static_cast<int>(rep) + 11;
                        if (idx + cnt > total_codes) { err = "repeat 18 overflow"; return false; }
                        for (int k = 0; k < cnt; ++k) lens[static_cast<size_t>(idx++)] = 0;
                    } else {
                        err = "invalid code-length symbol";
                        return false;
                    }
                }
                if (!lit_huff.build(lens.data(), hlit) || !dist_huff.build(lens.data() + hlit, hdist)) {
                    err = "failed building dynamic Huffman tables";
                    return false;
                }
            }

            while (true) {
                int sym = 0;
                if (!lit_huff.decode(br, sym)) {
                    err = "failed decoding literal/length symbol";
                    return false;
                }
                if (sym < 256) {
                    if (out.size() + 1u > max_out_bytes) {
                        err = "PNG inflated size exceeds safety limit";
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const int len_idx = sym - 257;
                    if (len_idx < 0 || len_idx >= 29) {
                        err = "invalid deflate length symbol";
                        return false;
                    }
                    uint32_t extra = 0;
                    if (!br.read_bits(kLenExtra[len_idx], extra)) {
                        err = "truncated deflate length extra bits";
                        return false;
                    }
                    const size_t match_len = static_cast<size_t>(kLenBase[len_idx]) + extra;
                    int dsym = 0;
                    if (!dist_huff.decode(br, dsym) || dsym < 0 || dsym >= 30) {
                        err = "invalid deflate distance symbol";
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!br.read_bits(kDistExtra[dsym], dextra)) {
                        err = "truncated deflate distance extra bits";
                        return false;
                    }
                    const size_t dist = static_cast<size_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0u || dist > out.size()) {
                        err = "deflate back-reference out of range";
                        return false;
                    }
                    if (out.size() + match_len > max_out_bytes) {
                        err = "PNG inflated size exceeds safety limit";
                        return false;
                    }
                    for (size_t k = 0; k < match_len; ++k) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            err = "reserved deflate block type 3";
            return false;
        }
    } while (!bfinal);
    return true;
}

inline uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

inline bool unfilter_png_pass(
    const uint8_t* raw,
    size_t raw_size,
    size_t& raw_off,
    uint32_t /*pass_w*/,
    uint32_t pass_h,
    uint32_t bpp,
    size_t stride,
    std::vector<uint8_t>& out_pass,
    std::string& err) {
    out_pass.assign(static_cast<size_t>(pass_h) * stride, 0u);
    for (uint32_t y = 0; y < pass_h; ++y) {
        if (raw_off + 1u + stride > raw_size) {
            err = "truncated PNG scanline data";
            return false;
        }
        const uint8_t ftype = raw[raw_off++];
        const uint8_t* src = raw + raw_off;
        raw_off += stride;
        uint8_t* dst = out_pass.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev = (y > 0u) ? (out_pass.data() + static_cast<size_t>(y - 1u) * stride) : nullptr;
        switch (ftype) {
            case 0:
                std::memcpy(dst, src, stride);
                break;
            case 1:
                for (size_t i = 0; i < stride; ++i) {
                    const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
                    dst[i] = static_cast<uint8_t>((src[i] + a) & 0xFFu);
                }
                break;
            case 2:
                for (size_t i = 0; i < stride; ++i) {
                    const uint8_t b = prev ? prev[i] : 0u;
                    dst[i] = static_cast<uint8_t>((src[i] + b) & 0xFFu);
                }
                break;
            case 3:
                for (size_t i = 0; i < stride; ++i) {
                    const int a = (i >= bpp) ? dst[i - bpp] : 0;
                    const int b = prev ? prev[i] : 0;
                    dst[i] = static_cast<uint8_t>((src[i] + ((a + b) >> 1)) & 0xFF);
                }
                break;
            case 4:
                for (size_t i = 0; i < stride; ++i) {
                    const int a = (i >= bpp) ? dst[i - bpp] : 0;
                    const int b = prev ? prev[i] : 0;
                    const int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
                    dst[i] = static_cast<uint8_t>((src[i] + paeth_predictor(a, b, c)) & 0xFF);
                }
                break;
            default:
                err = "unsupported PNG scanline filter type: " + std::to_string(ftype);
                return false;
        }
    }
    return true;
}

inline bool decode_png_rgb24(
    const uint8_t* data,
    size_t size,
    RgbImage& out,
    std::string& err) {
    out = {};
    if (!data || size < 33u || std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) != 0) {
        err = "invalid PNG signature";
        return false;
    }
    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, comp = 0, filt = 0, interlace = 0;
    bool got_ihdr = false, got_iend = false;
    std::vector<uint8_t> plte;
    std::vector<uint8_t> trns;
    std::vector<uint8_t> idat;

    size_t pos = 8u;
    while (pos + 12u <= size) {
        const uint32_t clen = rd_be32(data + pos);
        const char* ctype = reinterpret_cast<const char*>(data + pos + 4u);
        pos += 8u;
        if (pos + static_cast<size_t>(clen) + 4u > size) {
            err = "truncated PNG chunk";
            return false;
        }
        const uint8_t* cdata = data + pos;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (got_ihdr) { err = "duplicate PNG IHDR chunk"; return false; }
            if (clen != 13u) { err = "invalid PNG IHDR length"; return false; }
            width = rd_be32(cdata);
            height = rd_be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            comp = cdata[10];
            filt = cdata[11];
            interlace = cdata[12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            if (!got_ihdr) { err = "PNG PLTE before IHDR"; return false; }
            plte.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "tRNS", 4) == 0) {
            if (!got_ihdr) { err = "PNG tRNS before IHDR"; return false; }
            trns.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            if (!got_ihdr) { err = "PNG IDAT before IHDR"; return false; }
            if (idat.size() + clen > kMaxEncodedImageBytes) {
                err = "PNG IDAT exceeds limit";
                return false;
            }
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            got_iend = true;
            break;
        }
        pos += static_cast<size_t>(clen) + 4u;  // skip chunk payload + CRC
    }

    if (!got_ihdr || !got_iend || idat.empty()) {
        err = "incomplete PNG (missing IHDR/IDAT/IEND)";
        return false;
    }
    if (width == 0u || height == 0u || width > kMaxDecodedImageSide || height > kMaxDecodedImageSide ||
        static_cast<uint64_t>(width) * height > kMaxDecodedImagePixels) {
        err = "PNG dimensions outside supported bounds";
        return false;
    }
    if (comp != 0u || filt != 0u || (interlace != 0u && interlace != 1u)) {
        err = "unsupported PNG compression/filter/interlace method";
        return false;
    }
    uint32_t spp = 0;
    switch (color_type) {
        case 0: spp = 1u; break;  // Gray
        case 2: spp = 3u; break;  // RGB
        case 3: spp = 1u; break;  // Indexed
        case 4: spp = 2u; break;  // Gray+Alpha
        case 6: spp = 4u; break;  // RGBA
        default: err = "unsupported PNG color_type"; return false;
    }
    if (bit_depth != 1u && bit_depth != 2u && bit_depth != 4u && bit_depth != 8u && bit_depth != 16u) {
        err = "unsupported PNG bit_depth";
        return false;
    }
    if ((color_type == 2 || color_type == 4 || color_type == 6) && bit_depth < 8u) {
        err = "invalid PNG bit_depth for RGB/GA/RGBA";
        return false;
    }
    if (color_type == 3 && (bit_depth == 16u || plte.size() < 3u || (plte.size() % 3u) != 0u)) {
        err = "invalid PNG palette";
        return false;
    }

    std::vector<uint8_t> inflated;
    if (!inflate_zlib_stream(idat.data(), idat.size(), inflated, kMaxPngInflatedBytes, err)) {
        return false;
    }

    out.width = width;
    out.height = height;
    out.rgb.assign(static_cast<size_t>(width) * height * 3u, 255u);

    const uint32_t bpp = std::max<uint32_t>(1u, (spp * bit_depth + 7u) / 8u);
    const bool has_trns_gray = (color_type == 0u && trns.size() >= 2u);
    const uint16_t trns_gray_key = has_trns_gray ? rd_be16(trns.data()) : 0u;
    const bool has_trns_rgb = (color_type == 2u && trns.size() >= 6u);
    const uint16_t trns_r_key = has_trns_rgb ? rd_be16(trns.data() + 0u) : 0u;
    const uint16_t trns_g_key = has_trns_rgb ? rd_be16(trns.data() + 2u) : 0u;
    const uint16_t trns_b_key = has_trns_rgb ? rd_be16(trns.data() + 4u) : 0u;

    auto write_pixel = [&](uint32_t x, uint32_t y, const uint8_t* row_bytes, uint32_t px) {
        uint8_t r = 0, g = 0, b = 0, a = 255u;
        auto sample_raw_u16 = [&](uint32_t sample_idx) -> uint16_t {
            if (bit_depth == 8u) return row_bytes[sample_idx];
            if (bit_depth == 16u) return rd_be16(row_bytes + sample_idx * 2u);
            const uint32_t ppb = 8u / bit_depth;
            const uint8_t byte = row_bytes[sample_idx / ppb];
            const uint32_t shift = (ppb - 1u - (sample_idx % ppb)) * bit_depth;
            const uint32_t mask = (1u << bit_depth) - 1u;
            return static_cast<uint16_t>((byte >> shift) & mask);
        };
        auto sample_u8 = [&](uint32_t sample_idx) -> uint8_t {
            if (bit_depth == 8u) return row_bytes[sample_idx];
            if (bit_depth == 16u) return row_bytes[sample_idx * 2u];
            const uint32_t mask = (1u << bit_depth) - 1u;
            const uint32_t val = sample_raw_u16(sample_idx);
            if (color_type == 3u) return static_cast<uint8_t>(val);
            return static_cast<uint8_t>((val * 255u) / mask);
        };
        if (color_type == 0u) {
            if (has_trns_gray && sample_raw_u16(px) == trns_gray_key) a = 0u;
            r = g = b = sample_u8(px);
        } else if (color_type == 2u) {
            if (has_trns_rgb &&
                sample_raw_u16(px * 3u + 0u) == trns_r_key &&
                sample_raw_u16(px * 3u + 1u) == trns_g_key &&
                sample_raw_u16(px * 3u + 2u) == trns_b_key) {
                a = 0u;
            }
            r = sample_u8(px * 3u + 0u);
            g = sample_u8(px * 3u + 1u);
            b = sample_u8(px * 3u + 2u);
        } else if (color_type == 3u) {
            const uint32_t pi = sample_u8(px);
            if (static_cast<size_t>(pi) * 3u + 2u < plte.size()) {
                r = plte[pi * 3u + 0u];
                g = plte[pi * 3u + 1u];
                b = plte[pi * 3u + 2u];
            }
            if (pi < trns.size()) a = trns[pi];
        } else if (color_type == 4u) {
            r = g = b = sample_u8(px * 2u + 0u);
            a = sample_u8(px * 2u + 1u);
        } else if (color_type == 6u) {
            r = sample_u8(px * 4u + 0u);
            g = sample_u8(px * 4u + 1u);
            b = sample_u8(px * 4u + 2u);
            a = sample_u8(px * 4u + 3u);
        }
        // Alpha composite onto white background (matches PIL.Image.convert("RGB") on transparent UI PNGs).
        if (a < 255u) {
            const uint32_t inv = 255u - a;
            r = static_cast<uint8_t>((static_cast<uint32_t>(r) * a + 255u * inv + 127u) / 255u);
            g = static_cast<uint8_t>((static_cast<uint32_t>(g) * a + 255u * inv + 127u) / 255u);
            b = static_cast<uint8_t>((static_cast<uint32_t>(b) * a + 255u * inv + 127u) / 255u);
        }
        const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
        out.rgb[dst + 0u] = r;
        out.rgb[dst + 1u] = g;
        out.rgb[dst + 2u] = b;
    };

    size_t raw_off = 0;
    if (interlace == 0u) {
        const size_t stride = (static_cast<size_t>(width) * spp * bit_depth + 7u) / 8u;
        std::vector<uint8_t> pass;
        if (!unfilter_png_pass(inflated.data(), inflated.size(), raw_off, width, height, bpp, stride, pass, err)) {
            return false;
        }
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* row = pass.data() + static_cast<size_t>(y) * stride;
            for (uint32_t x = 0; x < width; ++x) write_pixel(x, y, row, x);
        }
    } else {
        static constexpr uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
        for (int p = 0; p < 7; ++p) {
            if (width <= kX0[p] || height <= kY0[p]) continue;
            const uint32_t pw = (width - kX0[p] + kDX[p] - 1u) / kDX[p];
            const uint32_t ph = (height - kY0[p] + kDY[p] - 1u) / kDY[p];
            const size_t stride = (static_cast<size_t>(pw) * spp * bit_depth + 7u) / 8u;
            std::vector<uint8_t> pass;
            if (!unfilter_png_pass(inflated.data(), inflated.size(), raw_off, pw, ph, bpp, stride, pass, err)) {
                return false;
            }
            for (uint32_t py = 0; py < ph; ++py) {
                const uint8_t* row = pass.data() + static_cast<size_t>(py) * stride;
                for (uint32_t px = 0; px < pw; ++px) {
                    write_pixel(kX0[p] + px * kDX[p], kY0[p] + py * kDY[p], row, px);
                }
            }
        }
    }
    return true;
}

// ---- Minimal Baseline JPEG (SOF0/SOF1 8-bit 1- or 3-component) Decoder ----
struct JpegHuff {
    std::array<int, 17> max_code{};
    std::array<int, 17> val_offset{};
    std::array<uint8_t, 256> values{};
    bool valid = false;

    bool build(const uint8_t counts[16], const uint8_t* vals, size_t nvals) noexcept {
        int code = 0;
        size_t idx = 0;
        for (int len = 1; len <= 16; ++len) {
            const int c = counts[len - 1];
            if (idx + static_cast<size_t>(c) > nvals || idx + static_cast<size_t>(c) > 256u) {
                return false;
            }
            if (c > 0) {
                val_offset[static_cast<size_t>(len)] = static_cast<int>(idx) - code;
                max_code[static_cast<size_t>(len)] = code + c - 1;
                std::memcpy(values.data() + idx, vals + idx, static_cast<size_t>(c));
                idx += static_cast<size_t>(c);
                code += c;
            } else {
                max_code[static_cast<size_t>(len)] = -1;
            }
            code <<= 1;
        }
        valid = true;
        return true;
    }
};

struct JpegBitStream {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;
    bool hit_marker = false;

    void reset_bits() noexcept { bit_buf = 0; bit_cnt = 0; hit_marker = false; }

    bool fill(int need) noexcept {
        while (bit_cnt < need) {
            if (pos >= size) {
                bit_buf <<= 8;
                bit_cnt += 8;
                continue;
            }
            uint8_t b = data[pos++];
            if (b == 0xFFu) {
                if (pos >= size) return false;
                uint8_t next = data[pos++];
                while (next == 0xFFu && pos < size) next = data[pos++];
                if (next != 0x00u) {
                    // Restart or EOI marker encountered; pad zeros for remaining bits in block.
                    pos -= 2u;
                    hit_marker = true;
                    bit_buf <<= 8;
                    bit_cnt += 8;
                    continue;
                }
            }
            bit_buf = (bit_buf << 8) | b;
            bit_cnt += 8;
        }
        return true;
    }

    bool read_bit(int& out) noexcept {
        if (bit_cnt < 1 && !fill(1)) return false;
        --bit_cnt;
        out = static_cast<int>((bit_buf >> bit_cnt) & 1u);
        return true;
    }

    bool read_bits(int n, int& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (bit_cnt < n && !fill(n)) return false;
        bit_cnt -= n;
        out = static_cast<int>((bit_buf >> bit_cnt) & ((1u << n) - 1u));
        return true;
    }

    bool decode_huff(const JpegHuff& h, uint8_t& sym) noexcept {
        if (!h.valid) return false;
        int code = 0;
        for (int len = 1; len <= 16; ++len) {
            int bit = 0;
            if (!read_bit(bit)) return false;
            code = (code << 1) | bit;
            if (code <= h.max_code[static_cast<size_t>(len)]) {
                const int idx = code + h.val_offset[static_cast<size_t>(len)];
                if (idx < 0 || idx >= 256) return false;
                sym = h.values[static_cast<size_t>(idx)];
                return true;
            }
        }
        return false;
    }
};

inline void jpeg_idct_8x8(const int32_t coeff[64], uint8_t out[64]) noexcept {
    static constexpr float kPiOver16 = 0.19634954084936207f;
    static const auto kCosTable = []() {
        std::array<float, 64> t{};
        for (int u = 0; u < 8; ++u) {
            const float cu = (u == 0) ? 0.3535533905932738f : 0.5f;  // 1/sqrt(8) or 1/2
            for (int x = 0; x < 8; ++x) {
                t[static_cast<size_t>(x * 8 + u)] = cu * std::cos(static_cast<float>((2 * x + 1) * u) * kPiOver16);
            }
        }
        return t;
    }();
    float tmp[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            const float* cx = kCosTable.data() + x * 8;
            const int32_t* row = coeff + y * 8;
            for (int u = 0; u < 8; ++u) s += static_cast<float>(row[u]) * cx[u];
            tmp[y * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float s = 0.0f;
            const float* cy = kCosTable.data() + y * 8;
            for (int v = 0; v < 8; ++v) s += tmp[v * 8 + x] * cy[v];
            const int val = static_cast<int>(std::lround(s)) + 128;
            out[y * 8 + x] = clamp_u8(val);
        }
    }
}

inline bool decode_jpeg_rgb24(
    const uint8_t* data,
    size_t size,
    RgbImage& out,
    std::string& err) {
    out = {};
    if (!data || size < 4u || data[0] != 0xFFu || data[1] != 0xD8u) {
        err = "invalid JPEG SOI marker";
        return false;
    }
    static constexpr uint8_t kZigzag[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };

    std::array<std::array<uint16_t, 64>, 4> qtabs{};
    std::array<bool, 4> qvalid{};
    std::array<JpegHuff, 4> dc_huff{}, ac_huff{};

    struct Comp {
        uint8_t id = 0, hs = 1, vs = 1, qt = 0, dc_t = 0, ac_t = 0;
        int32_t dc_pred = 0;
        std::vector<int16_t> coeffs;
        std::vector<uint8_t> plane;
        uint32_t mcu_bx = 0, mcu_by = 0;
        uint32_t ni_bx = 0, ni_by = 0;
        uint32_t pw = 0, ph = 0;
    };
    std::array<Comp, 3> comps{};
    uint32_t width = 0, height = 0;
    uint32_t mcus_x = 0, mcus_y = 0;
    uint8_t ncomp = 0;
    uint8_t max_hs = 1u, max_vs = 1u;
    uint16_t restart_interval = 0;
    bool got_sof = false;
    bool got_scan = false;
    bool is_progressive = false;
    bool saw_app14 = false;
    uint8_t app14_transform = 0u;

    auto extend_sign = [](int v, int bits) noexcept -> int {
        if (bits <= 0) return 0;
        const int thresh = 1 << (bits - 1);
        return (v < thresh) ? (v - ((1 << bits) - 1)) : v;
    };

    size_t pos = 2u;
    while (pos + 2u <= size) {
        while (pos < size && data[pos] != 0xFFu) ++pos;
        while (pos < size && data[pos] == 0xFFu) ++pos;
        if (pos >= size) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9u) break;  // EOI
        if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD7u)) continue;
        if (pos + 2u > size) { err = "truncated JPEG segment"; return false; }
        const uint16_t seg_len = rd_be16(data + pos);
        if (seg_len < 2u || pos + seg_len > size) { err = "invalid JPEG segment length"; return false; }
        const uint8_t* seg = data + pos + 2u;
        const size_t plen = static_cast<size_t>(seg_len) - 2u;

        if (marker == 0xEEu) {  // APP14 (Adobe color transform)
            if (plen >= 12u && std::memcmp(seg, "Adobe", 5) == 0) {
                saw_app14 = true;
                app14_transform = seg[11];
            }
        } else if (marker == 0xDBu) {  // DQT
            size_t o = 0;
            while (o < plen) {
                const uint8_t pq_tq = seg[o++];
                const uint8_t prec = pq_tq >> 4;
                const uint8_t tid = pq_tq & 0x0Fu;
                if (tid >= 4u || (prec != 0u && prec != 1u)) { err = "invalid JPEG DQT"; return false; }
                const size_t need = (prec == 0u) ? 64u : 128u;
                if (o + need > plen) { err = "truncated JPEG DQT"; return false; }
                for (int i = 0; i < 64; ++i) {
                    qtabs[tid][static_cast<size_t>(i)] = (prec == 0u)
                        ? seg[o + static_cast<size_t>(i)]
                        : rd_be16(seg + o + static_cast<size_t>(i) * 2u);
                }
                qvalid[tid] = true;
                o += need;
            }
        } else if (marker == 0xC4u) {  // DHT
            size_t o = 0;
            while (o < plen) {
                if (o + 17u > plen) { err = "truncated JPEG DHT"; return false; }
                const uint8_t tc_th = seg[o++];
                const uint8_t tc = tc_th >> 4;
                const uint8_t th = tc_th & 0x0Fu;
                if (tc > 1u || th >= 4u) { err = "invalid JPEG DHT id"; return false; }
                const uint8_t* counts = seg + o;
                o += 16u;
                size_t total = 0;
                for (int i = 0; i < 16; ++i) total += counts[i];
                if (o + total > plen) { err = "truncated JPEG DHT values"; return false; }
                auto& dst = (tc == 0u) ? dc_huff[th] : ac_huff[th];
                if (!dst.build(counts, seg + o, total)) { err = "corrupt JPEG DHT"; return false; }
                o += total;
            }
        } else if (marker == 0xDDu) {  // DRI
            if (plen != 2u) { err = "invalid JPEG DRI"; return false; }
            restart_interval = rd_be16(seg);
        } else if (marker == 0xC0u || marker == 0xC1u || marker == 0xC2u) {  // SOF0 / SOF1 baseline, SOF2 progressive
            if (got_sof) { err = "duplicate JPEG SOF marker"; return false; }
            if (plen < 6u) { err = "truncated JPEG SOF"; return false; }
            if (seg[0] != 8u) { err = "only 8-bit JPEG is supported"; return false; }
            is_progressive = (marker == 0xC2u);
            height = rd_be16(seg + 1);
            width = rd_be16(seg + 3);
            ncomp = seg[5];
            if (width == 0u || height == 0u || width > kMaxDecodedImageSide || height > kMaxDecodedImageSide ||
                static_cast<uint64_t>(width) * height > kMaxDecodedImagePixels) {
                err = "JPEG dimensions outside bounds";
                return false;
            }
            if ((ncomp != 1u && ncomp != 3u) || plen < 6u + static_cast<size_t>(ncomp) * 3u) {
                err = "only 1- or 3-component JPEG supported";
                return false;
            }
            max_hs = 1u;
            max_vs = 1u;
            uint32_t mcu_blocks_sum = 0u;
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].id = seg[6u + c * 3u];
                comps[c].hs = seg[6u + c * 3u + 1u] >> 4;
                comps[c].vs = seg[6u + c * 3u + 1u] & 0x0Fu;
                comps[c].qt = seg[6u + c * 3u + 2u];
                if (comps[c].hs == 0u || comps[c].vs == 0u || comps[c].hs > 4u || comps[c].vs > 4u || comps[c].qt >= 4u) {
                    err = "unsupported JPEG sampling factor";
                    return false;
                }
                max_hs = std::max(max_hs, comps[c].hs);
                max_vs = std::max(max_vs, comps[c].vs);
                mcu_blocks_sum += static_cast<uint32_t>(comps[c].hs) * comps[c].vs;
            }
            if (mcu_blocks_sum > 16u) {
                err = "JPEG MCU block count exceeds limit";
                return false;
            }
            const uint32_t mcu_w = max_hs * 8u;
            const uint32_t mcu_h = max_vs * 8u;
            mcus_x = (width + mcu_w - 1u) / mcu_w;
            mcus_y = (height + mcu_h - 1u) / mcu_h;
            uint64_t total_coeff_bytes = 0ULL;
            for (uint8_t c = 0; c < ncomp; ++c) {
                auto& cp = comps[c];
                cp.mcu_bx = mcus_x * cp.hs;
                cp.mcu_by = mcus_y * cp.vs;
                const uint32_t cw = (width * cp.hs + max_hs - 1u) / max_hs;
                const uint32_t ch = (height * cp.vs + max_vs - 1u) / max_vs;
                cp.ni_bx = (cw + 7u) / 8u;
                cp.ni_by = (ch + 7u) / 8u;
                cp.pw = cp.mcu_bx * 8u;
                cp.ph = cp.mcu_by * 8u;
                total_coeff_bytes += static_cast<uint64_t>(cp.mcu_bx) * cp.mcu_by * 64ULL * sizeof(int16_t);
            }
            if (total_coeff_bytes > (256ULL << 20)) {
                err = "JPEG coefficient buffer exceeds 256 MiB safety limit";
                return false;
            }
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].coeffs.assign(static_cast<size_t>(comps[c].mcu_bx) * comps[c].mcu_by * 64u, 0);
            }
            got_sof = true;
        } else if (marker == 0xDAu) {  // SOS -> decode baseline or progressive scan
            if (!got_sof || plen < 1u) {
                err = "JPEG SOS before valid SOF";
                return false;
            }
            const uint8_t ns = seg[0];
            if (ns == 0u || ns > ncomp || plen < 1u + static_cast<size_t>(ns) * 2u + 3u) {
                err = "invalid JPEG SOS component count";
                return false;
            }
            std::array<uint8_t, 3> scan_comp{};
            std::array<bool, 3> comp_used{};
            for (uint8_t s = 0; s < ns; ++s) {
                const uint8_t cid = seg[1u + s * 2u];
                const uint8_t td_ta = seg[1u + s * 2u + 1u];
                bool matched = false;
                for (uint8_t c = 0; c < ncomp; ++c) {
                    if (comps[c].id == cid) {
                        if (comp_used[c]) { err = "duplicate JPEG SOS component id"; return false; }
                        comp_used[c] = true;
                        scan_comp[s] = c;
                        comps[c].dc_t = td_ta >> 4;
                        comps[c].ac_t = td_ta & 0x0Fu;
                        if (comps[c].dc_t >= 4u || comps[c].ac_t >= 4u) {
                            err = "JPEG SOS invalid Huffman table id";
                            return false;
                        }
                        matched = true;
                        break;
                    }
                }
                if (!matched) { err = "JPEG SOS unknown component id"; return false; }
            }
            const uint8_t ss = seg[1u + ns * 2u + 0u];
            const uint8_t se = seg[1u + ns * 2u + 1u];
            const uint8_t ah = seg[1u + ns * 2u + 2u] >> 4;
            const uint8_t al = seg[1u + ns * 2u + 2u] & 0x0Fu;
            if (ss > se || se >= 64u || ah > 13u || al > 13u) {
                err = "invalid JPEG SOS spectral/approximation bounds";
                return false;
            }
            if (is_progressive) {
                if (ss == 0u && se != 0u) {
                    err = "invalid progressive JPEG DC scan (Se != 0)";
                    return false;
                }
                if (ss > 0u && ns != 1u) {
                    err = "invalid progressive JPEG AC scan (must be single component)";
                    return false;
                }
            }

            JpegBitStream bs;
            bs.data = data;
            bs.size = size;
            bs.pos = pos + seg_len;
            for (uint8_t s = 0; s < ns; ++s) comps[scan_comp[s]].dc_pred = 0;
            int eobrun = 0;
            uint32_t mcu_count = 0;

            auto handle_restart = [&]() noexcept {
                if (restart_interval > 0u && mcu_count > 0u && (mcu_count % restart_interval) == 0u) {
                    bs.reset_bits();
                    while (bs.pos + 1u < size &&
                           !(data[bs.pos] == 0xFFu && data[bs.pos + 1u] >= 0xD0u && data[bs.pos + 1u] <= 0xD7u)) {
                        ++bs.pos;
                    }
                    if (bs.pos + 1u < size) bs.pos += 2u;
                    for (uint8_t s = 0; s < ns; ++s) comps[scan_comp[s]].dc_pred = 0;
                    eobrun = 0;
                }
            };

            auto decode_block = [&](Comp& cp, int16_t* blk) -> bool {
                if (!is_progressive) {
                    uint8_t dc_len = 0;
                    if (!bs.decode_huff(dc_huff[cp.dc_t], dc_len) || dc_len > 15u) {
                        err = "JPEG Huffman DC decode error";
                        return false;
                    }
                    int dc_bits = 0;
                    if (!bs.read_bits(dc_len, dc_bits)) {
                        err = "JPEG DC bits truncated";
                        return false;
                    }
                    cp.dc_pred += extend_sign(dc_bits, dc_len);
                    blk[0] = static_cast<int16_t>(cp.dc_pred);

                    int k = 1;
                    while (k < 64) {
                        uint8_t rs = 0;
                        if (!bs.decode_huff(ac_huff[cp.ac_t], rs)) {
                            err = "JPEG Huffman AC decode error";
                            return false;
                        }
                        if (rs == 0x00u) break;
                        if (rs == 0xF0u) { k += 16; continue; }
                        const int run = rs >> 4;
                        const int sz = rs & 0x0Fu;
                        k += run;
                        if (k >= 64) break;
                        int ac_bits = 0;
                        if (!bs.read_bits(sz, ac_bits)) {
                            err = "JPEG AC bits truncated";
                            return false;
                        }
                        blk[kZigzag[k]] = static_cast<int16_t>(extend_sign(ac_bits, sz));
                        ++k;
                    }
                    return true;
                }

                // Progressive JPEG (SOF2) scan modes (ITU-T T.81 Annex G).
                if (ss == 0u) {
                    if (ah == 0u) {
                        uint8_t dc_len = 0;
                        if (!bs.decode_huff(dc_huff[cp.dc_t], dc_len) || dc_len > 15u) {
                            err = "JPEG progressive DC Huffman error";
                            return false;
                        }
                        int dc_bits = 0;
                        if (!bs.read_bits(dc_len, dc_bits)) {
                            err = "JPEG progressive DC bits truncated";
                            return false;
                        }
                        cp.dc_pred += extend_sign(dc_bits, dc_len);
                        blk[0] = static_cast<int16_t>(static_cast<uint32_t>(cp.dc_pred) << al);
                    } else {
                        int bit = 0;
                        if (!bs.read_bit(bit)) {
                            err = "JPEG progressive DC refine bit truncated";
                            return false;
                        }
                        if (bit != 0) {
                            blk[0] = static_cast<int16_t>(
                                static_cast<uint16_t>(blk[0]) | static_cast<uint16_t>(1u << al));
                        }
                    }
                    return true;
                }

                if (ah == 0u) {
                    if (eobrun > 0) {
                        --eobrun;
                        return true;
                    }
                    int k = static_cast<int>(ss);
                    const int k_end = static_cast<int>(se);
                    while (k <= k_end) {
                        uint8_t rs = 0;
                        if (!bs.decode_huff(ac_huff[cp.ac_t], rs)) {
                            err = "JPEG progressive AC Huffman error";
                            return false;
                        }
                        const int run = rs >> 4;
                        const int sz = rs & 0x0Fu;
                        if (sz == 0) {
                            if (run == 15) {
                                k += 16;
                            } else {
                                int eb = 0;
                                if (!bs.read_bits(run, eb)) {
                                    err = "JPEG progressive EOBRUN truncated";
                                    return false;
                                }
                                eobrun = (1 << run) + eb - 1;
                                break;
                            }
                        } else {
                            k += run;
                            if (k > k_end) {
                                err = "JPEG progressive AC index out of spectral band";
                                return false;
                            }
                            int ac_bits = 0;
                            if (!bs.read_bits(sz, ac_bits)) {
                                err = "JPEG progressive AC bits truncated";
                                return false;
                            }
                            const int v = extend_sign(ac_bits, sz);
                            blk[kZigzag[k]] = static_cast<int16_t>(static_cast<uint32_t>(v) << al);
                            ++k;
                        }
                    }
                    return true;
                }

                // Progressive AC successive-approximation refinement scan (Ss > 0, Ah > 0).
                const int32_t p1 = 1 << al;
                int k = static_cast<int>(ss);
                const int k_end = static_cast<int>(se);
                if (eobrun == 0) {
                    while (k <= k_end) {
                        uint8_t rs = 0;
                        if (!bs.decode_huff(ac_huff[cp.ac_t], rs)) {
                            err = "JPEG progressive AC refine Huffman error";
                            return false;
                        }
                        int run = rs >> 4;
                        const int sz = rs & 0x0Fu;
                        int32_t new_val = 0;
                        if (sz != 0) {
                            if (sz != 1) {
                                err = "JPEG progressive AC refine invalid symbol size";
                                return false;
                            }
                            int sb = 0;
                            if (!bs.read_bit(sb)) {
                                err = "JPEG progressive AC refine sign truncated";
                                return false;
                            }
                            new_val = sb ? p1 : -p1;
                        } else if (run != 15) {
                            int eb = 0;
                            if (!bs.read_bits(run, eb)) {
                                err = "JPEG progressive AC refine EOBRUN truncated";
                                return false;
                            }
                            eobrun = (1 << run) + eb;
                            break;
                        }
                        while (k <= k_end) {
                            int16_t& c = blk[kZigzag[k]];
                            if (c != 0) {
                                int b = 0;
                                if (!bs.read_bit(b)) {
                                    err = "JPEG progressive AC refine bit truncated";
                                    return false;
                                }
                                if (b != 0) {
                                    const int32_t ci = static_cast<int32_t>(c);
                                    const int32_t mag = (ci >= 0) ? ci : -ci;
                                    if ((mag & p1) == 0) {
                                        c = static_cast<int16_t>(ci > 0 ? (ci + p1) : (ci - p1));
                                    }
                                }
                            } else {
                                if (run == 0) break;
                                --run;
                            }
                            ++k;
                        }
                        if (sz != 0 && k <= k_end) {
                            blk[kZigzag[k]] = static_cast<int16_t>(new_val);
                        }
                        ++k;
                    }
                }
                if (eobrun > 0) {
                    for (; k <= k_end; ++k) {
                        int16_t& c = blk[kZigzag[k]];
                        if (c != 0) {
                            int b = 0;
                            if (!bs.read_bit(b)) {
                                err = "JPEG progressive AC refine EOB bit truncated";
                                return false;
                            }
                            if (b != 0) {
                                const int32_t ci = static_cast<int32_t>(c);
                                const int32_t mag = (ci >= 0) ? ci : -ci;
                                if ((mag & p1) == 0) {
                                    c = static_cast<int16_t>(ci > 0 ? (ci + p1) : (ci - p1));
                                }
                            }
                        }
                    }
                    --eobrun;
                }
                return true;
            };

            if (ns == 1u) {
                auto& cp = comps[scan_comp[0]];
                for (uint32_t by = 0; by < cp.ni_by; ++by) {
                    for (uint32_t bx = 0; bx < cp.ni_bx; ++bx) {
                        handle_restart();
                        int16_t* blk = cp.coeffs.data() + (static_cast<size_t>(by) * cp.mcu_bx + bx) * 64u;
                        if (!decode_block(cp, blk)) return false;
                        ++mcu_count;
                    }
                }
            } else {
                for (uint32_t my = 0; my < mcus_y; ++my) {
                    for (uint32_t mx = 0; mx < mcus_x; ++mx) {
                        handle_restart();
                        for (uint8_t s = 0; s < ns; ++s) {
                            auto& cp = comps[scan_comp[s]];
                            for (uint8_t vy = 0; vy < cp.vs; ++vy) {
                                for (uint8_t hx = 0; hx < cp.hs; ++hx) {
                                    const uint32_t bx = mx * cp.hs + hx;
                                    const uint32_t by = my * cp.vs + vy;
                                    int16_t* blk = cp.coeffs.data() + (static_cast<size_t>(by) * cp.mcu_bx + bx) * 64u;
                                    if (!decode_block(cp, blk)) return false;
                                }
                            }
                        }
                        ++mcu_count;
                    }
                }
            }

            got_scan = true;
            pos = bs.pos;
            continue;
        }
        pos += seg_len;
    }

    if (!got_sof || !got_scan) {
        err = "JPEG stream ended before SOS scan";
        return false;
    }
    for (uint8_t c = 0; c < ncomp; ++c) {
        if (!qvalid[comps[c].qt]) {
            err = "JPEG missing DQT table";
            return false;
        }
        auto& cp = comps[c];
        const auto& qt = qtabs[cp.qt];
        cp.plane.assign(static_cast<size_t>(cp.pw) * cp.ph, 128u);
        for (uint32_t by = 0; by < cp.mcu_by; ++by) {
            for (uint32_t bx = 0; bx < cp.mcu_bx; ++bx) {
                const int16_t* src_blk = cp.coeffs.data() + (static_cast<size_t>(by) * cp.mcu_bx + bx) * 64u;
                int32_t deq[64];
                for (int k = 0; k < 64; ++k) {
                    deq[kZigzag[k]] = static_cast<int32_t>(src_blk[kZigzag[k]]) * static_cast<int32_t>(qt[k]);
                }
                uint8_t pix[64];
                jpeg_idct_8x8(deq, pix);
                const uint32_t px0 = bx * 8u;
                const uint32_t py0 = by * 8u;
                for (uint32_t y = 0; y < 8u; ++y) {
                    std::memcpy(cp.plane.data() + static_cast<size_t>(py0 + y) * cp.pw + px0,
                                pix + y * 8u, 8u);
                }
            }
        }
    }

    const bool is_rgb_jpeg = (ncomp == 3u) && (
        saw_app14 ? (app14_transform == 0u)
                  : (comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B'));

    out.width = width;
    out.height = height;
    out.rgb.resize(static_cast<size_t>(width) * height * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
            if (ncomp == 1u) {
                const uint8_t Y = comps[0].plane[static_cast<size_t>(y) * comps[0].pw + x];
                out.rgb[dst] = out.rgb[dst + 1u] = out.rgb[dst + 2u] = Y;
            } else {
                const uint32_t y0 = (y * comps[0].vs) / max_vs;
                const uint32_t x0 = (x * comps[0].hs) / max_hs;
                const uint32_t y1 = (y * comps[1].vs) / max_vs;
                const uint32_t x1 = (x * comps[1].hs) / max_hs;
                const uint32_t y2 = (y * comps[2].vs) / max_vs;
                const uint32_t x2 = (x * comps[2].hs) / max_hs;
                const uint8_t c0 = comps[0].plane[static_cast<size_t>(y0) * comps[0].pw + x0];
                const uint8_t c1 = comps[1].plane[static_cast<size_t>(y1) * comps[1].pw + x1];
                const uint8_t c2 = comps[2].plane[static_cast<size_t>(y2) * comps[2].pw + x2];
                if (is_rgb_jpeg) {
                    out.rgb[dst + 0u] = c0;
                    out.rgb[dst + 1u] = c1;
                    out.rgb[dst + 2u] = c2;
                } else {
                    const float Y  = static_cast<float>(c0);
                    const float Cb = static_cast<float>(c1) - 128.0f;
                    const float Cr = static_cast<float>(c2) - 128.0f;
                    out.rgb[dst + 0u] = clamp_u8(static_cast<int>(std::lround(Y + 1.402f * Cr)));
                    out.rgb[dst + 1u] = clamp_u8(static_cast<int>(std::lround(Y - 0.344136f * Cb - 0.714136f * Cr)));
                    out.rgb[dst + 2u] = clamp_u8(static_cast<int>(std::lround(Y + 1.772f * Cb)));
                }
            }
        }
    }
    return true;
}

inline bool decode_bmp_rgb24(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    out = {};
    if (!data || size < 54u || data[0] != 'B' || data[1] != 'M') {
        err = "invalid BMP header";
        return false;
    }
    const uint32_t pixel_off = rd_le32(data + 10);
    const int32_t w_raw = static_cast<int32_t>(rd_le32(data + 18));
    const uint32_t h_u32 = rd_le32(data + 22);
    const int32_t h_raw = static_cast<int32_t>(h_u32);
    const uint16_t bpp = rd_le16(data + 28);
    const uint32_t comp = rd_le32(data + 30);
    if (w_raw <= 0 || h_raw == 0 || h_raw == std::numeric_limits<int32_t>::min() ||
        (bpp != 24u && bpp != 32u) || comp != 0u) {
        err = "only uncompressed 24/32-bit BMP supported";
        return false;
    }
    const uint32_t w = static_cast<uint32_t>(w_raw);
    const bool top_down = (h_raw < 0);
    const uint32_t h = top_down ? (0u - h_u32) : h_u32;
    if (w > kMaxDecodedImageSide || h > kMaxDecodedImageSide ||
        static_cast<uint64_t>(w) * h > kMaxDecodedImagePixels) {
        err = "BMP dimensions out of bounds";
        return false;
    }
    const size_t bytes_per_px = bpp / 8u;
    const size_t row_stride = ((static_cast<size_t>(w) * bytes_per_px) + 3u) & ~size_t(3u);
    if (pixel_off > size || static_cast<size_t>(h) * row_stride > size - pixel_off) {
        err = "truncated BMP pixel data";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t* src = data + pixel_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * w * 3u;
        for (uint32_t x = 0; x < w; ++x) {
            dst[x * 3u + 0u] = src[x * bytes_per_px + 2u];
            dst[x * 3u + 1u] = src[x * bytes_per_px + 1u];
            dst[x * 3u + 2u] = src[x * bytes_per_px + 0u];
        }
    }
    return true;
}

inline bool decode_ppm_rgb24(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    out = {};
    if (!data || size < 11u || data[0] != 'P' || data[1] != '6') {
        err = "invalid P6 PPM signature";
        return false;
    }
    size_t pos = 2u;
    auto read_uint = [&](uint32_t& val) -> bool {
        while (pos < size) {
            if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') ++pos;
            } else if (std::isspace(data[pos])) {
                ++pos;
            } else {
                break;
            }
        }
        if (pos >= size || !std::isdigit(data[pos])) return false;
        uint64_t v = 0;
        while (pos < size && std::isdigit(data[pos])) {
            v = v * 10u + static_cast<uint64_t>(data[pos++] - '0');
            if (v > kMaxDecodedImageSide) return false;
        }
        val = static_cast<uint32_t>(v);
        return true;
    };
    uint32_t w = 0, h = 0, maxv = 0;
    if (!read_uint(w) || !read_uint(h) || !read_uint(maxv) || maxv != 255u ||
        pos >= size || !std::isspace(data[pos])) {
        err = "malformed PPM header";
        return false;
    }
    ++pos;  // single whitespace separator after maxval
    if (w == 0u || h == 0u || static_cast<uint64_t>(w) * h > kMaxDecodedImagePixels) {
        err = "PPM dimensions out of bounds";
        return false;
    }
    const size_t need = static_cast<size_t>(w) * h * 3u;
    if (pos + need > size) {
        err = "truncated PPM pixel payload";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.assign(data + pos, data + pos + need);
    return true;
}

}  // namespace img_detail

// Fast zero-decode container sniffing + dimension inspection (PNG/JPEG/BMP/PPM/WebP).
inline bool sniff_image_header(const uint8_t* data, size_t size, ImageHeaderInfo& out) noexcept {
    out = {};
    if (!data || size < 12u) return false;
    if (size >= 24u && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0 &&
        std::memcmp(data + 12, "IHDR", 4) == 0) {
        out.format = ImageFormat::Png;
        out.width = img_detail::rd_be32(data + 16);
        out.height = img_detail::rd_be32(data + 20);
        out.bit_depth = data[24];
        const uint8_t ct = data[25];
        out.channels = (ct == 0 || ct == 3) ? 1u : (ct == 4 ? 2u : (ct == 2 ? 3u : 4u));
        return out.width > 0u && out.height > 0u;
    }
    if (data[0] == 0xFFu && data[1] == 0xD8u && data[2] == 0xFFu) {
        out.format = ImageFormat::Jpeg;
        size_t pos = 2u;
        while (pos + 4u <= size) {
            while (pos < size && data[pos] != 0xFFu) ++pos;
            while (pos < size && data[pos] == 0xFFu) ++pos;
            if (pos >= size) break;
            const uint8_t m = data[pos++];
            if (m == 0xD9u || m == 0xDAu) break;
            if (pos + 2u > size) break;
            const uint16_t slen = img_detail::rd_be16(data + pos);
            if (slen < 2u || pos + slen > size) break;
            if (m == 0xC0u || m == 0xC1u || m == 0xC2u) {
                if (slen >= 8u) {
                    out.bit_depth = data[pos + 2u];
                    out.height = img_detail::rd_be16(data + pos + 3u);
                    out.width = img_detail::rd_be16(data + pos + 5u);
                    out.channels = data[pos + 7u];
                    return out.width > 0u && out.height > 0u;
                }
            }
            pos += slen;
        }
        return false;
    }
    if (size >= 54u && data[0] == 'B' && data[1] == 'M') {
        out.format = ImageFormat::Bmp;
        const int32_t w = static_cast<int32_t>(img_detail::rd_le32(data + 18));
        const uint32_t h_u32 = img_detail::rd_le32(data + 22);
        const int32_t h = static_cast<int32_t>(h_u32);
        if (h == std::numeric_limits<int32_t>::min()) return false;
        out.width = w > 0 ? static_cast<uint32_t>(w) : 0u;
        out.height = (h < 0) ? (0u - h_u32) : h_u32;
        out.channels = 3u;
        return out.width > 0u && out.height > 0u;
    }
    if (data[0] == 'P' && data[1] == '6' && std::isspace(static_cast<unsigned char>(data[2]))) {
        out.format = ImageFormat::Ppm;
        out.channels = 3u;
        size_t pos = 2u;
        auto next_u32 = [&](uint32_t& val) noexcept -> bool {
            while (pos < size) {
                while (pos < size && std::isspace(static_cast<unsigned char>(data[pos]))) ++pos;
                if (pos < size && data[pos] == '#') {
                    while (pos < size && data[pos] != '\n') ++pos;
                    continue;
                }
                break;
            }
            if (pos >= size || !std::isdigit(static_cast<unsigned char>(data[pos]))) return false;
            uint64_t v = 0;
            while (pos < size && std::isdigit(static_cast<unsigned char>(data[pos]))) {
                v = v * 10u + static_cast<uint64_t>(data[pos] - '0');
                if (v > 65536u) return false;
                ++pos;
            }
            val = static_cast<uint32_t>(v);
            return val > 0u;
        };
        uint32_t w = 0, h = 0;
        if (next_u32(w) && next_u32(h)) {
            out.width = w;
            out.height = h;
            out.bit_depth = 8u;
            return true;
        }
        return false;
    }
    if (size >= 12u && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
        out.format = ImageFormat::Webp;
        out.channels = 3u;
        return true;
    }
    return false;
}

inline bool decode_image_bytes_to_rgb24(
    const uint8_t* data,
    size_t size,
    RgbImage& out,
    std::string& err,
    const ExternalImageDecoderFn& fallback_decoder = nullptr) {
    out = {};
    if (!data || size < 8u) {
        err = "encoded image buffer is empty or too small";
        return false;
    }
    if (size > kMaxEncodedImageBytes) {
        err = "encoded image exceeds 64 MiB safety limit";
        return false;
    }
    if (size >= 8u && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
        if (img_detail::decode_png_rgb24(data, size, out, err)) return true;
        if (fallback_decoder) return fallback_decoder(data, size, out, err);
        return false;
    }
    if (data[0] == 0xFFu && data[1] == 0xD8u) {
        if (img_detail::decode_jpeg_rgb24(data, size, out, err)) return true;
        if (fallback_decoder) return fallback_decoder(data, size, out, err);
        return false;
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return img_detail::decode_bmp_rgb24(data, size, out, err);
    }
    if (data[0] == 'P' && data[1] == '6') {
        return img_detail::decode_ppm_rgb24(data, size, out, err);
    }
    if (fallback_decoder) {
        return fallback_decoder(data, size, out, err);
    }
    if ((size >= 12u && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) ||
        (size >= 6u && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0))) {
        err = "OpticPak built-in decoder supports PNG, JPEG, BMP, and PPM; convert WebP/GIF to PNG or JPEG";
        return false;
    }
    err = "unsupported image format (OpticPak built-in decoder supports PNG, JPEG, BMP, and PPM)";
    return false;
}

// ----------------------------------------------------------------------------
// 6. Aspect-Preserving Resize, Pixtral CLIP Normalization, Patchify & Tokens
//    Exact parity with vision_mmproj.py:663-736!
// ----------------------------------------------------------------------------
struct AspectResizePlan {
    uint32_t dst_height = 0;   // multiple of merge_unit (28)
    uint32_t dst_width  = 0;   // multiple of merge_unit (28)
    uint32_t grid_h     = 0;   // dst_height / 14
    uint32_t grid_w     = 0;   // dst_width  / 14
    uint32_t merged_h   = 0;   // grid_h / 2
    uint32_t merged_w   = 0;   // grid_w / 2
    uint32_t num_patches() const noexcept { return grid_h * grid_w; }
    uint32_t num_img_tokens() const noexcept { return merged_h * merged_w; }
    // Total tokens in prompt including [IMG_BREAK] per row and final [IMG_END]:
    // merged_h * (merged_w + 1).
    uint32_t num_total_tokens() const noexcept { return merged_h * (merged_w + 1u); }
};

inline bool compute_aspect_preserving_plan(
    uint32_t src_height,
    uint32_t src_width,
    uint32_t max_image_size,
    AspectResizePlan& out,
    uint32_t patch_size = kVitPatchSize,
    uint32_t spatial_merge_size = kVitSpatialMergeSize) noexcept {
    out = {};
    if (src_height == 0u || src_width == 0u || patch_size == 0u || spatial_merge_size == 0u) {
        return false;
    }
    const uint32_t merge_unit = patch_size * spatial_merge_size;
    if (max_image_size < merge_unit) return false;
    const uint32_t max_aligned = (max_image_size / merge_unit) * merge_unit;
    const double max_side = static_cast<double>(std::max(src_height, src_width));
    const double scale = std::min(1.0, static_cast<double>(max_image_size) / max_side);
    // Match Python round((dim * scale) / merge_unit) * merge_unit (half-to-even via nearbyint).
    const int64_t nh_units = static_cast<int64_t>(std::nearbyint((static_cast<double>(src_height) * scale) / merge_unit));
    const int64_t nw_units = static_cast<int64_t>(std::nearbyint((static_cast<double>(src_width) * scale) / merge_unit));
    uint32_t nh = static_cast<uint32_t>(std::max<int64_t>(1, nh_units)) * merge_unit;
    uint32_t nw = static_cast<uint32_t>(std::max<int64_t>(1, nw_units)) * merge_unit;
    nh = std::clamp(nh, merge_unit, max_aligned);
    nw = std::clamp(nw, merge_unit, max_aligned);

    out.dst_height = nh;
    out.dst_width  = nw;
    out.grid_h     = nh / patch_size;
    out.grid_w     = nw / patch_size;
    out.merged_h   = out.grid_h / spatial_merge_size;
    out.merged_w   = out.grid_w / spatial_merge_size;
    return true;
}

// Build exact Mistral/Pixtral Tekken v15 placeholder token sequence for one image:
//   For each row r in [0, merged_h):
//     merged_w copies of [IMG]=10, followed by [IMG_BREAK]=12 (or [IMG_END]=13 on final row).
inline std::vector<int64_t> build_pixtral_image_tokens(uint32_t merged_h, uint32_t merged_w) {
    std::vector<int64_t> toks;
    if (merged_h == 0u || merged_w == 0u) return toks;
    toks.reserve(static_cast<size_t>(merged_h) * (merged_w + 1u));
    for (uint32_t r = 0; r < merged_h; ++r) {
        for (uint32_t c = 0; c < merged_w; ++c) toks.push_back(kTokImg);
        toks.push_back((r + 1u < merged_h) ? kTokImgBreak : kTokImgEnd);
    }
    return toks;
}

struct PreprocessedPatches {
    AspectResizePlan plan;
    std::vector<PatchCoord> coords;         // [N_patches] original (row, col)
    std::vector<float> normalized_chw_f32;  // [3, dst_h, dst_w] CLIP-normalized
    std::vector<uint16_t> patches_bf16;     // [N_patches, 3*14*14 = 588] row-major for patch_conv GEMM
    std::vector<int64_t> placeholder_tokens;// [merged_h * (merged_w + 1)]
    Fingerprint128 content_hash{};
};

namespace detail {

// Exact PIL.Image.BICUBIC Keys Catmull-Rom cubic kernel (a = -0.5, support = 2.0).
// Matches Pillow src/libImaging/Resample.c bicubic_filter & vision_mmproj.py:706.
inline double pil_bicubic_filter(double x) noexcept {
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

struct PilBicubicCoeffs {
    uint32_t max_ksize = 0;
    std::vector<int32_t> xmin;
    std::vector<int32_t> count;
    std::vector<float> weights;  // [out_size * max_ksize]
};

// Exact Pillow antialiased separable resampling table:
//   filterscale = max(1.0, scale), support = 2.0 * filterscale, normalized per output pixel.
// Prevents pixel-skipping aliasing on 1-px UI fonts when downscaling 1080p/4K -> 756x420!
inline PilBicubicCoeffs precompute_pil_bicubic_coeffs(uint32_t in_size, uint32_t out_size) {
    PilBicubicCoeffs tbl;
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = (scale < 1.0) ? 1.0 : scale;
    const double support = 2.0 * filterscale;
    const double inv_filterscale = 1.0 / filterscale;
    const int32_t ksize = static_cast<int32_t>(std::ceil(support)) * 2 + 1;
    tbl.max_ksize = static_cast<uint32_t>(ksize);
    tbl.xmin.resize(out_size);
    tbl.count.resize(out_size);
    tbl.weights.assign(static_cast<size_t>(out_size) * tbl.max_ksize, 0.0f);

    std::vector<double> w_tmp(static_cast<size_t>(ksize), 0.0);
    for (uint32_t xx = 0; xx < out_size; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        int32_t x0 = static_cast<int32_t>(std::floor(center - support + 0.5));
        if (x0 < 0) x0 = 0;
        int32_t x1 = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (x1 > static_cast<int32_t>(in_size)) x1 = static_cast<int32_t>(in_size);
        if (x1 <= x0) {
            x0 = std::clamp<int32_t>(static_cast<int32_t>(std::floor(center)), 0, static_cast<int32_t>(in_size) - 1);
            x1 = x0 + 1;
        }
        int32_t cnt = x1 - x0;
        if (cnt > ksize) cnt = ksize;

        double wsum = 0.0;
        for (int32_t k = 0; k < cnt; ++k) {
            const double dist = (static_cast<double>(x0 + k) - center + 0.5) * inv_filterscale;
            const double w = pil_bicubic_filter(dist);
            w_tmp[static_cast<size_t>(k)] = w;
            wsum += w;
        }
        float* dst_w = tbl.weights.data() + static_cast<size_t>(xx) * tbl.max_ksize;
        if (wsum != 0.0) {
            const double inv = 1.0 / wsum;
            for (int32_t k = 0; k < cnt; ++k) {
                dst_w[k] = static_cast<float>(w_tmp[static_cast<size_t>(k)] * inv);
            }
        } else {
            dst_w[0] = 1.0f;
            cnt = 1;
        }
        tbl.xmin[xx] = x0;
        tbl.count[xx] = cnt;
    }
    return tbl;
}

// ============================================================================
// Wave-83: AVX2 + Multi-Threaded Antialiased PIL.Image.BICUBIC Resize Helpers
//   Exact parity with scalar reference (< 1e-6 FP32 error, <= 1 LSB on 8-bit):
//     - Horizontal pass writes planar [sh, dw] float R,G,B buffers so the
//       vertical pass streams contiguously with 8-wide AVX2 mul/add (no FMA).
//     - Fused clamp [0,1] + CLIP normalize + BF16 patchify skips allocating
//       the [3, dh, dw] FP32 chw buffer whenever !keep_normalized_chw.
// ============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
__attribute__((target("avx2")))
inline void resize_vert_row_avx2(
    const float* __restrict__ src_plane,
    float* __restrict__ dst_row,
    uint32_t dw,
    int32_t y0,
    int32_t cnt,
    const float* __restrict__ wptr) noexcept {
    uint32_t dx = 0u;
    for (; dx + 8u <= dw; dx += 8u) {
        __m256 acc = _mm256_setzero_ps();
        for (int32_t k = 0; k < cnt; ++k) {
            const __m256 wv = _mm256_set1_ps(wptr[k]);
            const __m256 sv = _mm256_loadu_ps(
                src_plane + static_cast<size_t>(y0 + k) * dw + dx);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(wv, sv));
        }
        _mm256_storeu_ps(dst_row + dx, acc);
    }
    for (; dx < dw; ++dx) {
        float acc = 0.0f;
        for (int32_t k = 0; k < cnt; ++k) {
            acc += wptr[k] * src_plane[static_cast<size_t>(y0 + k) * dw + dx];
        }
        dst_row[dx] = acc;
    }
}

__attribute__((target("avx2")))
inline float horiz_dot_avx2(const float* __restrict__ s, const float* __restrict__ w, int32_t cnt) noexcept {
    int32_t k = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8 <= cnt; k += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(s + k)));
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; k < cnt; ++k) {
        sum += w[k] * s[k];
    }
    return sum;
}

inline bool cpu_has_avx2() noexcept {
    static const bool supported = []() noexcept -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return supported;
}
#endif

inline void resize_vert_row_scalar(
    const float* __restrict__ src_plane,
    float* __restrict__ dst_row,
    uint32_t dw,
    int32_t y0,
    int32_t cnt,
    const float* __restrict__ wptr) noexcept {
    for (uint32_t dx = 0u; dx < dw; ++dx) {
        float acc = 0.0f;
        for (int32_t k = 0; k < cnt; ++k) {
            acc += wptr[k] * src_plane[static_cast<size_t>(y0 + k) * dw + dx];
        }
        dst_row[dx] = acc;
    }
}

inline void bicubic_horiz_rows(
    const uint8_t* rgb,
    uint32_t sw,
    uint32_t dw,
    const PilBicubicCoeffs& xc,
    bool use_avx2,
    float* tmp_r,
    float* tmp_g,
    float* tmp_b,
    uint32_t y_begin,
    uint32_t y_end) {
    constexpr float kInv255 = 1.0f / 255.0f;
    // De-interleave each source row into 3 contiguous L1-resident float arrays once!
    std::vector<float> sr(sw), sg(sw), sb(sw);
    for (uint32_t sy = y_begin; sy < y_end; ++sy) {
        const uint8_t* srow = rgb + static_cast<size_t>(sy) * sw * 3u;
        for (uint32_t sx = 0u; sx < sw; ++sx) {
            sr[sx] = static_cast<float>(srow[sx * 3u + 0u]);
            sg[sx] = static_cast<float>(srow[sx * 3u + 1u]);
            sb[sx] = static_cast<float>(srow[sx * 3u + 2u]);
        }
        float* dr = tmp_r + static_cast<size_t>(sy) * dw;
        float* dg = tmp_g + static_cast<size_t>(sy) * dw;
        float* db = tmp_b + static_cast<size_t>(sy) * dw;
        for (uint32_t dx = 0u; dx < dw; ++dx) {
            const int32_t x0 = xc.xmin[dx];
            const int32_t cnt = xc.count[dx];
            const float* wptr = xc.weights.data() + static_cast<size_t>(dx) * xc.max_ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
            if (use_avx2 && cnt >= 8) {
                r = horiz_dot_avx2(sr.data() + x0, wptr, cnt);
                g = horiz_dot_avx2(sg.data() + x0, wptr, cnt);
                b = horiz_dot_avx2(sb.data() + x0, wptr, cnt);
            } else
#else
            (void)use_avx2;
#endif
            {
                for (int32_t k = 0; k < cnt; ++k) {
                    const float w = wptr[k];
                    const int32_t sx = x0 + k;
                    r += w * sr[static_cast<size_t>(sx)];
                    g += w * sg[static_cast<size_t>(sx)];
                    b += w * sb[static_cast<size_t>(sx)];
                }
            }
            dr[dx] = std::clamp(r * kInv255, 0.0f, 1.0f);
            dg[dx] = std::clamp(g * kInv255, 0.0f, 1.0f);
            db[dx] = std::clamp(b * kInv255, 0.0f, 1.0f);
        }
    }
}

}  // namespace detail

class OpticPakCopyPool;

// Scalar reference path (retained for exact parity testing in test_w83_opticpak_nopefas_cpu.cpp).
inline bool preprocess_rgb24_to_patches_scalar_ref(
    const RgbImage& img,
    uint32_t max_image_size,
    PreprocessedPatches& out,
    std::string& err,
    bool keep_normalized_chw = false) {
    out = {};
    if (img.empty()) {
        err = "input RGB image is empty";
        return false;
    }
    if (!compute_aspect_preserving_plan(img.height, img.width, max_image_size, out.plan)) {
        err = "failed to compute aspect-preserving resize plan";
        return false;
    }

    const uint32_t sw = img.width;
    const uint32_t sh = img.height;
    const uint32_t dw = out.plan.dst_width;
    const uint32_t dh = out.plan.dst_height;
    const size_t dst_plane = static_cast<size_t>(dh) * dw;

    // Separable antialiased PIL.Image.BICUBIC resize (horizontal then vertical) in FP32 [0..1].
    std::vector<float> chw(3u * dst_plane, 0.0f);
    if (sw == dw && sh == dh) {
        for (uint32_t y = 0; y < dh; ++y) {
            for (uint32_t x = 0; x < dw; ++x) {
                const size_t si = (static_cast<size_t>(y) * sw + x) * 3u;
                const size_t di = static_cast<size_t>(y) * dw + x;
                chw[0u * dst_plane + di] = static_cast<float>(img.rgb[si + 0u]) * (1.0f / 255.0f);
                chw[1u * dst_plane + di] = static_cast<float>(img.rgb[si + 1u]) * (1.0f / 255.0f);
                chw[2u * dst_plane + di] = static_cast<float>(img.rgb[si + 2u]) * (1.0f / 255.0f);
            }
        }
    } else {
        std::vector<float> tmp(static_cast<size_t>(sh) * dw * 3u, 0.0f);
        if (sw == dw) {
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = static_cast<float>(img.rgb[i]) * (1.0f / 255.0f);
            }
        } else {
            const detail::PilBicubicCoeffs xc = detail::precompute_pil_bicubic_coeffs(sw, dw);
            for (uint32_t sy = 0; sy < sh; ++sy) {
                const uint8_t* srow = img.rgb.data() + static_cast<size_t>(sy) * sw * 3u;
                float* drow = tmp.data() + static_cast<size_t>(sy) * dw * 3u;
                for (uint32_t dx = 0; dx < dw; ++dx) {
                    const int32_t x0 = xc.xmin[dx];
                    const int32_t cnt = xc.count[dx];
                    const float* wptr = xc.weights.data() + static_cast<size_t>(dx) * xc.max_ksize;
                    float r = 0.0f, g = 0.0f, b = 0.0f;
                    for (int32_t k = 0; k < cnt; ++k) {
                        const float w = wptr[k];
                        const uint32_t sx = static_cast<uint32_t>(x0 + k);
                        r += w * static_cast<float>(srow[sx * 3u + 0u]);
                        g += w * static_cast<float>(srow[sx * 3u + 1u]);
                        b += w * static_cast<float>(srow[sx * 3u + 2u]);
                    }
                    drow[dx * 3u + 0u] = std::clamp(r * (1.0f / 255.0f), 0.0f, 1.0f);
                    drow[dx * 3u + 1u] = std::clamp(g * (1.0f / 255.0f), 0.0f, 1.0f);
                    drow[dx * 3u + 2u] = std::clamp(b * (1.0f / 255.0f), 0.0f, 1.0f);
                }
            }
        }
        if (sh == dh) {
            for (uint32_t dy = 0; dy < dh; ++dy) {
                for (uint32_t dx = 0; dx < dw; ++dx) {
                    const float* s = tmp.data() + (static_cast<size_t>(dy) * dw + dx) * 3u;
                    const size_t di = static_cast<size_t>(dy) * dw + dx;
                    chw[0u * dst_plane + di] = s[0];
                    chw[1u * dst_plane + di] = s[1];
                    chw[2u * dst_plane + di] = s[2];
                }
            }
        } else {
            const detail::PilBicubicCoeffs yc = detail::precompute_pil_bicubic_coeffs(sh, dh);
            for (uint32_t dy = 0; dy < dh; ++dy) {
                const int32_t y0 = yc.xmin[dy];
                const int32_t cnt = yc.count[dy];
                const float* wptr = yc.weights.data() + static_cast<size_t>(dy) * yc.max_ksize;
                for (uint32_t dx = 0; dx < dw; ++dx) {
                    float r = 0.0f, g = 0.0f, b = 0.0f;
                    for (int32_t k = 0; k < cnt; ++k) {
                        const float w = wptr[k];
                        const float* s = tmp.data() + (static_cast<size_t>(y0 + k) * dw + dx) * 3u;
                        r += w * s[0];
                        g += w * s[1];
                        b += w * s[2];
                    }
                    const size_t di = static_cast<size_t>(dy) * dw + dx;
                    chw[0u * dst_plane + di] = r;
                    chw[1u * dst_plane + di] = g;
                    chw[2u * dst_plane + di] = b;
                }
            }
        }
    }

    for (uint32_t c = 0; c < 3u; ++c) {
        const float mean = kPixtralImageMean[c];
        const float inv_std = 1.0f / kPixtralImageStd[c];
        float* plane = chw.data() + static_cast<size_t>(c) * dst_plane;
        for (size_t i = 0; i < dst_plane; ++i) {
            const float clamped = std::clamp(plane[i], 0.0f, 1.0f);
            plane[i] = (clamped - mean) * inv_std;
        }
    }

    const uint32_t P = kVitPatchSize;
    const uint32_t gh = out.plan.grid_h;
    const uint32_t gw = out.plan.grid_w;
    const uint32_t n_patches = gh * gw;
    out.coords.resize(n_patches);
    out.patches_bf16.resize(static_cast<size_t>(n_patches) * kPatchConvInFeatures);

    for (uint32_t pr = 0; pr < gh; ++pr) {
        for (uint32_t pc = 0; pc < gw; ++pc) {
            const uint32_t pidx = pr * gw + pc;
            out.coords[pidx] = PatchCoord{pr, pc, pidx, 0.0f, false};
            uint16_t* dst = out.patches_bf16.data() + static_cast<size_t>(pidx) * kPatchConvInFeatures;
            size_t k = 0;
            for (uint32_t c = 0; c < 3u; ++c) {
                const float* plane = chw.data() + static_cast<size_t>(c) * dst_plane;
                for (uint32_t dy = 0; dy < P; ++dy) {
                    const float* row = plane + static_cast<size_t>(pr * P + dy) * dw + pc * P;
                    for (uint32_t dx = 0; dx < P; ++dx) {
                        dst[k++] = f32_to_bf16_rne(row[dx]);
                    }
                }
            }
        }
    }

    out.placeholder_tokens = build_pixtral_image_tokens(out.plan.merged_h, out.plan.merged_w);
    out.content_hash = detail::sha256_fingerprint_128(
        out.patches_bf16.data(), out.patches_bf16.size() * sizeof(uint16_t));
    if (keep_normalized_chw) {
        out.normalized_chw_f32 = std::move(chw);
    }
    return true;
}

// Helper declaration implemented after OpticPakCopyPool definition.
inline bool preprocess_rgb24_to_patches_impl(
    const RgbImage& img,
    uint32_t max_image_size,
    PreprocessedPatches& out,
    std::string& err,
    bool keep_normalized_chw,
    OpticPakCopyPool* pool);

// Aspect-preserving antialiased PIL.Image.BICUBIC (a=-0.5, support=2*max(1,scale)) resize
// -> [0,1] clamp -> Pixtral CLIP normalize -> [N_patches, 588] BF16 patch matrix + coords + tokens.
// Wave-83: Planar AVX2 separable passes + optional CCD0 thread-pool parallelization + SHA-NI hash.
inline bool preprocess_rgb24_to_patches(
    const RgbImage& img,
    uint32_t max_image_size,
    PreprocessedPatches& out,
    std::string& err,
    bool keep_normalized_chw = false,
    OpticPakCopyPool* pool = nullptr) {
    return preprocess_rgb24_to_patches_impl(img, max_image_size, out, err, keep_normalized_chw, pool);
}

// ----------------------------------------------------------------------------
// 7. Zero-Permanent-VRAM Staging & Latency Budget Planner [C]
// ----------------------------------------------------------------------------
enum class StreamStagingMode : uint8_t {
    Auto              = 0,  // FullLayerPingPong if headroom allows, else SubLayerPingPong, else SingleSlotSync
    FullLayerPingPong = 1,  // 2 x 104.01 MiB = 208.02 MiB weights (1 DMA / layer)
    SubLayerPingPong  = 2,  // 2 x  72.00 MiB = 144.01 MiB weights (2 DMAs / layer: Attn 32 MiB + FFN 72 MiB)
    SingleSlotSync    = 3,  // 1 x 104.01 MiB = 104.01 MiB weights (emergency low-VRAM fallback)
};

inline constexpr uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

struct OpticPakActivationLayout {
    uint32_t num_patches = 0;
    uint32_t num_merged = 0;
    uint32_t ffn_tile_rows = 512u;
    bool enable_reentry = false;

    // Byte offsets inside the contiguous activation buffer (all 256-byte aligned).
    uint64_t off_x            = 0;  // [N, 2048] BF16 (persistent across layers)
    uint64_t off_h_mid        = 0;  // [N, 2048] BF16 (valid if enable_reentry; else 0 size)
    uint64_t off_norm         = 0;  // [N, 2048] BF16 (reused for attn_out & merged_proj)
    uint64_t off_q            = 0;  // [N, 2048] BF16 (aliased by patches_bf16, ffn_gate_tile, out_fp16)
    uint64_t off_k            = 0;  // [N, 2048] BF16 (aliased by ffn_up_tile, unfolded_tile)
    uint64_t off_v            = 0;  // [N, 2048] BF16 (aliased by adapter_hid)
    uint64_t off_rope_cos     = 0;  // [N, 64]   FP32
    uint64_t off_rope_sin     = 0;  // [N, 64]   FP32
    uint64_t off_coords       = 0;  // [N, 2]    uint32 (row, col)
    uint64_t off_reentry_w    = 0;  // down + up + mu BF16 (528,384 B when reentry enabled)
    uint64_t off_reentry_z    = 0;  // [N, 64]   BF16
    bool     enable_au_i8_quant_act = false;  // Wave-97 (Invention AU) Mode-B dynamic X_i8 + sx_f32
    uint64_t off_au_x_i8      = 0;  // max(N*2048, ffn_tile*6144) INT8 (0 B when Mode-B OFF)
    uint64_t off_au_x_scale   = 0;  // max(N*16, ffn_tile*48) FP32 (0 B when Mode-B OFF)
    uint64_t au_x_i8_bytes    = 0;
    uint64_t au_x_scale_bytes = 0;
    uint64_t total_bytes      = 0;

    // Aliased sub-phase sizes (checked against aliased region capacities).
    uint64_t qkv_region_bytes = 0;  // covers off_q .. off_rope_cos
    uint64_t ffn_tile_bytes   = 0;  // 2 * [ffn_tile_rows, 6144] BF16
    uint64_t unfolded_tile_bytes = 0; // [merged_tile_rows, 8192] BF16
    uint64_t adapter_hid_bytes   = 0; // [N_merged, 3072] BF16
    uint64_t out_fp16_bytes      = 0; // [N_merged, 3072] FP16
    uint32_t merger_tile_rows    = 0;
    bool valid = false;
};

struct OpticPakStagingBudget {
    StreamStagingMode mode = StreamStagingMode::FullLayerPingPong;
    uint32_t num_weight_slots = 2u;
    uint64_t weight_slot_bytes = kVitLayerBytesBf16;
    uint64_t weight_pool_bytes = kStreamPingPongBytes;
    OpticPakActivationLayout act;
    uint64_t total_transient_vram_bytes = 0;
    uint64_t permanent_vram_bytes = 0;  // ALWAYS 0!

    // Analytical latency estimates [C] for RX 7900 XTX (PCIe 4.0 x16 + gfx1100 BF16 WMMA).
    uint32_t total_layer_passes = kNumVitLayers;  // 30 (single) or 38 (anchored re-entry)
    uint64_t total_h2d_bytes = 0;
    double est_flops_gflop = 0.0;
    double est_h2d_ms_22gbps = 0.0;
    double est_compute_ms_xtx = 0.0;
    double est_overlapped_ms_xtx = 0.0;
    bool fits_borrowed_arena = false;
};

inline OpticPakActivationLayout plan_activation_layout(
    uint32_t num_patches,
    uint32_t num_merged,
    bool enable_reentry,
    uint32_t ffn_tile_rows = 512u,
    bool enable_au_i8_quant_act = false) noexcept {
    OpticPakActivationLayout lay{};
    if (num_patches == 0u || num_merged == 0u) return lay;
    lay.num_patches = num_patches;
    lay.num_merged = num_merged;
    lay.enable_reentry = enable_reentry;
    lay.ffn_tile_rows = std::min(std::max<uint32_t>(64u, ffn_tile_rows), num_patches);

    const uint64_t tok_h_bytes = align_up_256(static_cast<uint64_t>(num_patches) * kHiddenDim * sizeof(uint16_t));
    const uint64_t patches_in_bytes = align_up_256(static_cast<uint64_t>(num_patches) * kPatchConvInFeatures * sizeof(uint16_t));
    const uint64_t ffn_single_tile = align_up_256(static_cast<uint64_t>(lay.ffn_tile_rows) * kVitIntermediateDim * sizeof(uint16_t));
    const uint64_t ffn_pair_bytes = 2ULL * ffn_single_tile;
    const uint64_t adapter_hid_bytes = align_up_256(static_cast<uint64_t>(num_merged) * kTextHiddenDim * sizeof(uint16_t));
    const uint64_t out_fp16_bytes = adapter_hid_bytes;

    // Ensure Q+K+V region also fits:
    //   - PatchConv input (patches_in_bytes <= tok_h_bytes)
    //   - FFN tile pair (2 * [ffn_tile_rows, 6144] BF16)
    //   - Projector: unfolded tile + adapter_hid + out_fp16
    const uint64_t min_qkv_for_proj = align_up_256(
        align_up_256(static_cast<uint64_t>(std::min<uint32_t>(num_merged, 256u)) * kVitMergedInputDim * sizeof(uint16_t)) +
        adapter_hid_bytes + out_fp16_bytes);
    const uint64_t qkv_base_bytes = 3ULL * tok_h_bytes;
    const uint64_t qkv_region = std::max({qkv_base_bytes, patches_in_bytes, ffn_pair_bytes, min_qkv_for_proj});

    uint64_t cursor = 0;
    lay.off_x = cursor;
    cursor += tok_h_bytes;

    lay.off_h_mid = cursor;
    if (enable_reentry) cursor += tok_h_bytes;

    lay.off_norm = cursor;
    cursor += tok_h_bytes;

    lay.off_q = cursor;
    lay.off_k = lay.off_q + tok_h_bytes;
    lay.off_v = lay.off_k + tok_h_bytes;
    cursor = lay.off_q + qkv_region;

    const uint64_t rope_bytes = align_up_256(static_cast<uint64_t>(num_patches) * (kVitHeadDim / 2u) * sizeof(float));
    lay.off_rope_cos = cursor;
    cursor += rope_bytes;
    lay.off_rope_sin = cursor;
    cursor += rope_bytes;

    const uint64_t coords_bytes = align_up_256(static_cast<uint64_t>(num_patches) * 2ULL * sizeof(uint32_t));
    lay.off_coords = cursor;
    cursor += coords_bytes;

    lay.off_reentry_w = cursor;
    lay.off_reentry_z = cursor;
    if (enable_reentry) {
        const uint64_t rw_bytes = align_up_256(
            (2ULL * kRank * kHiddenDim + kHiddenDim) * sizeof(uint16_t));  // 528,384 B
        cursor += rw_bytes;
        lay.off_reentry_z = cursor;
        cursor += align_up_256(static_cast<uint64_t>(num_patches) * kRank * sizeof(uint16_t));
    }

    lay.enable_au_i8_quant_act = enable_au_i8_quant_act;
    lay.off_au_x_i8 = cursor;
    lay.off_au_x_scale = cursor;
    if (enable_au_i8_quant_act) {
        const uint64_t attn_q_elems = static_cast<uint64_t>(num_patches) * kHiddenDim;
        const uint64_t ffn_q_elems  = static_cast<uint64_t>(lay.ffn_tile_rows) * kVitIntermediateDim;
        const uint64_t max_q_elems  = std::max(attn_q_elems, ffn_q_elems);
        lay.au_x_i8_bytes    = align_up_256(max_q_elems * sizeof(int8_t));
        lay.au_x_scale_bytes = align_up_256((max_q_elems / kAuGroupSize) * sizeof(float));
        cursor += lay.au_x_i8_bytes;
        lay.off_au_x_scale = cursor;
        cursor += lay.au_x_scale_bytes;
    }

    lay.total_bytes = cursor;
    lay.qkv_region_bytes = qkv_region;
    lay.ffn_tile_bytes = ffn_pair_bytes;
    lay.adapter_hid_bytes = adapter_hid_bytes;
    lay.out_fp16_bytes = out_fp16_bytes;
    const uint64_t avail_for_unfold = qkv_region - adapter_hid_bytes - out_fp16_bytes;
    const uint32_t max_mt = static_cast<uint32_t>(
        avail_for_unfold / (static_cast<uint64_t>(kVitMergedInputDim) * sizeof(uint16_t)));
    lay.merger_tile_rows = std::min(num_merged, std::max<uint32_t>(1u, max_mt));
    lay.unfolded_tile_bytes = align_up_256(
        static_cast<uint64_t>(lay.merger_tile_rows) * kVitMergedInputDim * sizeof(uint16_t));
    lay.valid = true;
    return lay;
}

// Wave-81: Grow FFN tile rows up to num_patches when a borrowed activation pool has
// headroom (reserving 256 B at the tail for d_nonfinite_flag so hipMalloc(4) is skipped).
// Keeps 512-row baseline when available_act_vram_bytes == 0 or allow_grow == false.
inline OpticPakActivationLayout plan_activation_layout_for_budget(
    uint32_t num_patches,
    uint32_t num_merged,
    bool enable_reentry,
    uint64_t available_act_vram_bytes,
    bool allow_grow_ffn_tile,
    uint32_t base_ffn_tile_rows = 512u,
    bool enable_au_i8_quant_act = false) noexcept {
    OpticPakActivationLayout base =
        plan_activation_layout(num_patches, num_merged, enable_reentry,
                               base_ffn_tile_rows, enable_au_i8_quant_act);
    if (!base.valid || !allow_grow_ffn_tile || available_act_vram_bytes == 0ULL) {
        return base;
    }
    if (base.ffn_tile_rows >= num_patches) {
        return base;
    }
    // Check if full single-pass FFN (ffn_tile_rows == num_patches) fits with +256 B flag headroom.
    const OpticPakActivationLayout full =
        plan_activation_layout(num_patches, num_merged, enable_reentry,
                               num_patches, enable_au_i8_quant_act);
    if (full.valid && align_up_256(full.total_bytes) + 256ULL <= available_act_vram_bytes) {
        return full;
    }
    // Otherwise try largest 64-row-aligned tile that fits with +256 B headroom.
    uint32_t hi = num_patches;
    uint32_t lo = base.ffn_tile_rows;
    OpticPakActivationLayout best = base;
    while (lo + 64u <= hi) {
        const uint32_t mid = ((lo + hi) / 2u + 63u) & ~63u;
        if (mid <= base.ffn_tile_rows || mid > num_patches) break;
        const OpticPakActivationLayout cand =
            plan_activation_layout(num_patches, num_merged, enable_reentry,
                                   mid, enable_au_i8_quant_act);
        if (cand.valid && align_up_256(cand.total_bytes) + 256ULL <= available_act_vram_bytes) {
            best = cand;
            lo = mid;
            if (mid == num_patches) break;
        } else {
            if (mid <= 64u) break;
            hi = mid - 64u;
        }
    }
    return best;
}

inline OpticPakStagingBudget plan_opticpak_staging(
    uint32_t num_patches,
    uint32_t num_merged,
    bool enable_reentry,
    StreamStagingMode requested_mode = StreamStagingMode::Auto,
    uint64_t available_weight_vram_bytes = 0ULL,
    uint64_t available_act_vram_bytes = 0ULL,
    double pcie_gbps = 22.0,
    double gemm_tflops = 70.0,
    double attn_tflops = 25.0,
    uint64_t max_layer_bytes = kVitLayerBytesBf16,
    uint64_t max_sublayer_slot_bytes = kVitSubLayerSlotBytes,
    bool enable_au_i8_quant_act = false) noexcept {
    OpticPakStagingBudget b{};
    b.permanent_vram_bytes = 0ULL;
    b.act = plan_activation_layout(num_patches, num_merged, enable_reentry,
                                   512u, enable_au_i8_quant_act);
    if (!b.act.valid) return b;

    const uint64_t full_ping_pong = 2ULL * max_layer_bytes;
    const uint64_t sub_ping_pong  = 2ULL * max_sublayer_slot_bytes;
    StreamStagingMode chosen = requested_mode;
    if (chosen == StreamStagingMode::Auto) {
        if (available_weight_vram_bytes == 0ULL || available_weight_vram_bytes >= full_ping_pong) {
            chosen = StreamStagingMode::FullLayerPingPong;
        } else if (available_weight_vram_bytes >= sub_ping_pong) {
            chosen = StreamStagingMode::SubLayerPingPong;
        } else {
            chosen = StreamStagingMode::SingleSlotSync;
        }
    }
    b.mode = chosen;
    if (chosen == StreamStagingMode::FullLayerPingPong) {
        b.num_weight_slots = 2u;
        b.weight_slot_bytes = max_layer_bytes;
        b.weight_pool_bytes = full_ping_pong;
    } else if (chosen == StreamStagingMode::SubLayerPingPong) {
        b.num_weight_slots = 2u;
        b.weight_slot_bytes = max_sublayer_slot_bytes;
        b.weight_pool_bytes = sub_ping_pong;
    } else {
        b.num_weight_slots = 1u;
        b.weight_slot_bytes = max_layer_bytes;
        b.weight_pool_bytes = max_layer_bytes;
    }
    b.total_transient_vram_bytes = b.weight_pool_bytes + b.act.total_bytes;
    b.fits_borrowed_arena =
        (available_weight_vram_bytes >= b.weight_pool_bytes) &&
        (available_act_vram_bytes >= b.act.total_bytes);

    // Exact analytical FLOPs & PCIe transfer budget [C].
    const uint32_t second_pass_layers = enable_reentry ? (kNumVitLayers - kReentryTargetLayer) : 0u;
    b.total_layer_passes = kNumVitLayers + second_pass_layers;  // 30 or 38
    const double N = static_cast<double>(num_patches);
    const double M = static_cast<double>(num_merged);
    const double D = static_cast<double>(kHiddenDim);
    const double I = static_cast<double>(kVitIntermediateDim);
    const double A = static_cast<double>(kTextHiddenDim);

    const double layer_gemm_gflop = (4.0 * 2.0 * N * D * D + 3.0 * 2.0 * N * D * I) * 1e-9;
    const double layer_attn_gflop = (4.0 * static_cast<double>(kVitNumHeads) * N * N * kVitHeadDim) * 1e-9;
    const double proj_gflop = (2.0 * N * D * kPatchConvInFeatures +
                               2.0 * M * D * kVitMergedInputDim +
                               2.0 * M * A * D +
                               2.0 * M * A * A) * 1e-9;
    b.est_flops_gflop = static_cast<double>(b.total_layer_passes) * (layer_gemm_gflop + layer_attn_gflop) + proj_gflop;

    b.total_h2d_bytes = static_cast<uint64_t>(b.total_layer_passes) * max_layer_bytes +
                        kVitNonLayerBytesBf16 +
                        static_cast<uint64_t>(num_patches) * kPatchConvInFeatures * sizeof(uint16_t);
    const double bw_bytes_per_ms = pcie_gbps * 1e6;  // GB/s -> B/ms
    const double layer_h2d_ms = static_cast<double>(max_layer_bytes) / bw_bytes_per_ms;
    const double nonlayer_h2d_ms = static_cast<double>(kVitNonLayerBytesBf16) / bw_bytes_per_ms;
    const double layer_compute_ms =
        (layer_gemm_gflop / gemm_tflops) + (layer_attn_gflop / attn_tflops) + 0.08;  // +0.08 ms norm/rope/silu
    const double proj_compute_ms = (proj_gflop / gemm_tflops) + 0.15;

    b.est_h2d_ms_22gbps = static_cast<double>(b.total_h2d_bytes) / bw_bytes_per_ms;
    b.est_compute_ms_xtx = static_cast<double>(b.total_layer_passes) * layer_compute_ms + proj_compute_ms;
    if (b.num_weight_slots >= 2u) {
        // Layer 0 cold H2D + (L-1) overlapped layers + non-layer + projector.
        b.est_overlapped_ms_xtx =
            layer_h2d_ms +
            static_cast<double>(b.total_layer_passes) * std::max(layer_h2d_ms, layer_compute_ms) +
            nonlayer_h2d_ms + proj_compute_ms;
    } else {
        b.est_overlapped_ms_xtx = b.est_h2d_ms_22gbps + b.est_compute_ms_xtx;
    }
    return b;
}

// ----------------------------------------------------------------------------
// 8. Zero-Permanent-VRAM Host Weight Store (POSIX mmap DDR5, 0 B GPU VRAM!)
// ----------------------------------------------------------------------------
class OpticPakHostWeightStore {
public:
    OpticPakHostWeightStore() = default;
    ~OpticPakHostWeightStore() { close(); }
    OpticPakHostWeightStore(const OpticPakHostWeightStore&) = delete;
    OpticPakHostWeightStore& operator=(const OpticPakHostWeightStore&) = delete;

    LoadResult open(
        const std::string& mmproj_path,
        const std::string& reentry_path = "",
        const std::string& twin_heads_path = "",
        bool require_exact_filesize = false,
        bool enable_async_prefetch = false,
        bool allow_au_int8 = false) {
        close();

        VitManifestOptions vopts;
        vopts.require_format_tag = true;
        vopts.require_contiguous = true;
        vopts.require_exact_filesize = require_exact_filesize;
        vopts.enable_reentry_plan = !reentry_path.empty();
        vopts.allow_au_int8 = allow_au_int8;

        LoadResult res = validate_vit_safetensors_header(mmproj_path, manifest_, vopts);
        if (!res.ok) {
            close();
            return res;
        }

        // Verify canonical intra-layer tensor offsets for v1 BF16 checkpoints.
        // (v2_quant checkpoints already passed strict per-layer/per-matrix alignment & contiguity checks.)
        if (!manifest_.is_au_int8()) {
            for (uint32_t l = 0; l < kNumVitLayers; ++l) {
                const auto& sl = manifest_.layers[l];
                const uint64_t base = sl.file_offset_begin;
                static constexpr std::array<uint64_t, kVitTensorsPerLayer> kExpectedRel = {{
                    kLayerOffWk, kLayerOffWo, kLayerOffWq, kLayerOffWv, kLayerOffAttnNorm,
                    kLayerOffW1, kLayerOffW2, kLayerOffW3, kLayerOffFfnNorm
                }};
                for (size_t s = 0; s < kVitTensorsPerLayer; ++s) {
                    if (sl.tensors[s].file_offset_begin - base != kExpectedRel[s]) {
                        close();
                        return {false, "unexpected intra-layer tensor offset at layer " + std::to_string(l)};
                    }
                }
            }
        }

#if !defined(_WIN32)
        fd_ = ::open(mmproj_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            const std::string e = "failed to open mmproj for mmap: " + std::string(std::strerror(errno));
            close();
            return {false, e};
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<uint64_t>(st.st_size) != manifest_.file_size) {
            close();
            return {false, "mmproj file size changed between header validation and mmap"};
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(manifest_.file_size), PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            const std::string e = "mmap failed for vision_mmproj: " + std::string(std::strerror(errno));
            close();
            return {false, e};
        }
        mapped_ = static_cast<const uint8_t*>(p);
        mapped_bytes_ = static_cast<size_t>(manifest_.file_size);
        // Hint sequential page-cache streaming without locking RAM permanently.
        (void)::madvise(p, mapped_bytes_, MADV_SEQUENTIAL);
        // Opt-in background joinable touch loop populates page cache + PTEs on the
        // exact mapping encodes read (0 B VRAM, 0 ms boot stall). MADV_WILLNEED is
        // intentionally omitted: verified no-op on XFS/kernel 7.3 and can block close().
        if (enable_async_prefetch && mapped_bytes_ > 0u) {
            stop_prefetch_.store(false, std::memory_order_relaxed);
            uint8_t* base_p = static_cast<uint8_t*>(p);
            const size_t total_sz = mapped_bytes_;
            prefetch_thread_ = std::thread([this, base_p, total_sz]() {
                constexpr size_t kStep = 4096u;
                constexpr size_t kCheckEvery = 512u * kStep;  // check cancel every 2 MiB
                uint64_t sink = 0;
                for (size_t off = 0; off < total_sz; off += kStep) {
                    if ((off & (kCheckEvery - 1u)) == 0u &&
                        stop_prefetch_.load(std::memory_order_relaxed)) {
                        break;
                    }
                    sink += base_p[off];
                }
                (void)sink;
                __asm__ __volatile__("" : : "r"(sink) : "memory");
            });
        }
#else
        close();
        return {false, "mmap host weight store requires POSIX"};
#endif

        // Fail-closed scale validation for Wave-97 AU v2_quant checkpoints (finite, non-negative F16).
        if (manifest_.is_au_int8()) {
            LoadResult rs = validate_au_v2_quant_scales(mapped_, mapped_bytes_, manifest_.au_quant);
            if (!rs.ok) {
                close();
                return rs;
            }
        }

        // Optional C-2b Anchored Re-Entry (528 KB in host RAM, 0 B VRAM).
        if (!reentry_path.empty()) {
            LoadResult r2 = load_reentry_safetensors(reentry_path, reentry_);
            if (!r2.ok) {
                close();
                return r2;
            }
        }

        // Optional Twin Heads (1.58 MB in host RAM, 0 B VRAM).
        if (!twin_heads_path.empty()) {
            LoadResult r3 = load_twin_heads_safetensors(twin_heads_path, twin_heads_);
            if (!r3.ok) {
                close();
                return r3;
            }
        }

        // Deterministic 128-bit projector identity over safetensors headers + sizes + reentry tag.
        std::vector<uint8_t> id_buf;
        const size_t hdr_prefix_len = static_cast<size_t>(std::min<uint64_t>(manifest_.payload_offset, mapped_bytes_));
        id_buf.reserve(hdr_prefix_len + 64u);
        id_buf.insert(id_buf.end(), mapped_, mapped_ + hdr_prefix_len);
        const uint64_t fsz = manifest_.file_size;
        const uint8_t* fsz_b = reinterpret_cast<const uint8_t*>(&fsz);
        id_buf.insert(id_buf.end(), fsz_b, fsz_b + sizeof(fsz));
        if (reentry_.loaded) {
            const uint8_t flag = 1u;
            id_buf.push_back(flag);
            const uint8_t* mu_b = reinterpret_cast<const uint8_t*>(reentry_.mu_bf16.data());
            id_buf.insert(id_buf.end(), mu_b, mu_b + reentry_.mu_bf16.size() * sizeof(uint16_t));
        }
        projector_hash_ = detail::sha256_fingerprint_128(id_buf.data(), id_buf.size());

        open_ = true;
        return {true, ""};
    }

    void close() noexcept {
        stop_prefetch_.store(true, std::memory_order_relaxed);
        if (prefetch_thread_.joinable()) {
            prefetch_thread_.join();
        }
#if !defined(_WIN32)
        if (mapped_) {
            ::munmap(const_cast<uint8_t*>(mapped_), mapped_bytes_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        mapped_bytes_ = 0;
        open_ = false;
        manifest_.clear();
        reentry_.clear();
        twin_heads_.clear();
        projector_hash_ = {};
    }

    bool is_open() const noexcept { return open_; }
    uint64_t permanent_vram_bytes() const noexcept { return 0ULL; }
    uint64_t host_mapped_bytes() const noexcept { return static_cast<uint64_t>(mapped_bytes_); }
    const OpticPakVitManifest& manifest() const noexcept { return manifest_; }
    const OpticPakReentryWeights& reentry() const noexcept { return reentry_; }
    const OpticPakTwinHeads& twin_heads() const noexcept { return twin_heads_; }
    Fingerprint128 projector_hash() const noexcept { return projector_hash_; }

    const uint8_t* mapped_base() const noexcept { return mapped_; }
    const uint8_t* span_ptr(const VitTensorSpan& sp) const noexcept {
        if (!mapped_ || sp.file_offset_begin + sp.byte_size > mapped_bytes_) return nullptr;
        return mapped_ + sp.file_offset_begin;
    }
    const uint8_t* layer_ptr(uint32_t layer_idx) const noexcept {
        if (!mapped_ || layer_idx >= kNumVitLayers) return nullptr;
        const auto& sl = manifest_.layers[layer_idx];
        if (sl.file_offset_end > mapped_bytes_) return nullptr;
        return mapped_ + sl.file_offset_begin;
    }
    bool is_au_int8() const noexcept { return manifest_.is_au_int8(); }
    uint64_t layer_bytes(uint32_t layer_idx) const noexcept {
        return manifest_.layer_bytes(layer_idx);
    }
    uint64_t layer_attn_bytes(uint32_t layer_idx) const noexcept {
        if (manifest_.is_au_int8() && layer_idx < kNumVitLayers) {
            return manifest_.au_quant.layers[layer_idx].attn_chunk_bytes;
        }
        return kVitLayerAttnChunkBytes;
    }
    uint64_t layer_ffn_bytes(uint32_t layer_idx) const noexcept {
        if (manifest_.is_au_int8() && layer_idx < kNumVitLayers) {
            return manifest_.au_quant.layers[layer_idx].ffn_chunk_bytes;
        }
        return kVitLayerFfnChunkBytes;
    }
    const uint8_t* layer_attn_ptr(uint32_t layer_idx) const noexcept {
        return layer_ptr(layer_idx);
    }
    const uint8_t* layer_ffn_ptr(uint32_t layer_idx) const noexcept {
        const uint8_t* p = layer_ptr(layer_idx);
        if (!p) return nullptr;
        const uint64_t ffn_off = (manifest_.is_au_int8() && layer_idx < kNumVitLayers)
                                     ? manifest_.au_quant.layers[layer_idx].ffn_chunk_offset
                                     : kLayerOffW1;
        return p + ffn_off;
    }

private:
    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    bool open_ = false;
    OpticPakVitManifest manifest_;
    OpticPakReentryWeights reentry_;
    OpticPakTwinHeads twin_heads_;
    Fingerprint128 projector_hash_{};
    std::atomic<bool> stop_prefetch_{false};
    std::thread prefetch_thread_;
};

// ----------------------------------------------------------------------------
// 9. GPU Layer-Streaming Executor ABI & Host Runtime Facade
//    Implemented in csrc/nemochonk/nemochonk_opticpak_runtime.cu (HIP/CUDA).
// ----------------------------------------------------------------------------

// Optional borrowed GPU scratch pools (e.g. idle [d_shared_big_, d_scratch_bf16_end)
// for weights and idle [d_mixed_..d_sublayer_y_] for activations -> 0 B hipMalloc!).
// Any nullptr pool automatically falls back to transient hipMalloc/hipFree (still 0 B permanent!).
struct OpticPakBorrowedVram {
    void*    weight_pool_ptr   = nullptr;
    uint64_t weight_pool_bytes = 0;
    void*    act_pool_ptr      = nullptr;
    uint64_t act_pool_bytes    = 0;
    void*    compute_stream    = nullptr;  // hipStream_t / cudaStream_t (opaque to stay host-safe)
    void*    copy_stream       = nullptr;  // optional dedicated H2D stream (nullptr -> transient stream)
    void*    blas_handle       = nullptr;  // optional hipblasHandle_t / cublasHandle_t
};

// On AMD HIP/ROCm Linux, amdgpu KFD asserts HMM_PFN_REQ_WRITE and rejects
// hipHostRegisterReadOnly on PROT_READ mmap with -EFAULT; default to false and
// use the persistent host-pinned bounce cache instead (OP-P0-1 + OP-P1-3).
#if defined(__linux__) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP))
inline constexpr bool kDefaultAllowPinHostMmap = false;
#else
inline constexpr bool kDefaultAllowPinHostMmap = true;
#endif

// Reusable host-pinned DDR5 bounce buffer cache (0 B permanent GPU VRAM!).
// Eliminates per-screenshot hipHostMalloc/hipFreeHost KFD ioctl & page-pinning churn
// across repeated Playwright screenshots. Uses a type-erased deleter function pointer
// populated by the GPU TU so pure-CPU builds link with zero GPU runtime symbols.
// Wave-81: L3-resident chunked pinned host staging ring + lazy 4-thread parallel copy pool.
inline constexpr uint32_t kOpticPakAsyncRingSlots      = 4u;
inline constexpr size_t   kOpticPakAsyncRingChunkBytes = 8ULL << 20;   // 8 MiB/slot -> 32 MiB total (vs 208 MiB legacy)
// Wave-83: 3x16 MiB (48 MiB) stays 100% resident in CCD0 96 MiB 3D V-Cache [M: 51.5 ms / 63.5 GB/s],
// halves HIP event syncs & DMAs (210 vs 430), and removes the 8 KiB tail slot on 104.01 MiB layers!
inline constexpr uint32_t kOpticPakFastRingSlots       = 3u;
inline constexpr size_t   kOpticPakFastRingChunkBytes  = 16ULL << 20;  // 16 MiB/slot -> 48 MiB total
inline constexpr uint32_t kOpticPakAsyncCopyThreads    = 4u;           // caller + 3 persistent workers (lazy init)
inline constexpr size_t   kOpticPakParallelThreshold   = 512ULL << 10; // use workers only for >= 512 KiB

namespace detail {

#if defined(__linux__)
// Detects physical core CPU IDs belonging to the largest L3 CCX (e.g. Ryzen 9 7950X3D CCD0
// 96 MiB 3D V-Cache CPUs 0..7 instead of CCD1 32 MiB CPUs 8..15 -> measured 2.01x faster staging!).
inline std::vector<int> detect_largest_l3_phys_cpus() {
    std::vector<int> best_cpus;
    uint64_t best_l3_bytes = 0ULL;
    auto parse_size_kb = [](const std::string& s) -> uint64_t {
        if (s.empty()) return 0ULL;
        uint64_t val = 0ULL;
        size_t i = 0u;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            val = val * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        if (i < s.size() && (s[i] == 'K' || s[i] == 'k')) val *= 1024ULL;
        else if (i < s.size() && (s[i] == 'M' || s[i] == 'm')) val *= 1024ULL * 1024ULL;
        return val;
    };
    auto parse_cpu_list = [](const std::string& s) -> std::vector<int> {
        std::vector<int> out;
        size_t pos = 0u;
        while (pos < s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            pos = (comma == std::string::npos) ? s.size() : (comma + 1u);
            const size_t dash = tok.find('-');
            if (dash == std::string::npos) {
                if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
            } else {
                const int lo = std::atoi(tok.substr(0u, dash).c_str());
                const int hi = std::atoi(tok.substr(dash + 1u).c_str());
                for (int c = lo; c <= hi && c < 1024; ++c) out.push_back(c);
            }
        }
        return out;
    };
    auto read_line = [](const std::string& path) -> std::string {
        std::ifstream f(path);
        std::string line;
        if (f.is_open()) std::getline(f, line);
        return line;
    };

    for (int cpu = 0; cpu < 256; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        const std::string sz_s = read_line(base + "/cache/index3/size");
        if (sz_s.empty()) continue;
        const uint64_t l3_b = parse_size_kb(sz_s);
        if (l3_b <= best_l3_bytes) continue;
        const std::string shared_s = read_line(base + "/cache/index3/shared_cpu_list");
        const auto all_cpus = parse_cpu_list(shared_s);
        if (all_cpus.empty()) continue;
        std::vector<int> phys;
        std::vector<uint8_t> seen(1024u, 0u);
        for (int c : all_cpus) {
            if (c < 0 || c >= 1024 || seen[static_cast<size_t>(c)]) continue;
            const std::string sib_s = read_line(
                "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            const auto sibs = parse_cpu_list(sib_s);
            const int primary = sibs.empty() ? c : *std::min_element(sibs.begin(), sibs.end());
            for (int sb : sibs) {
                if (sb >= 0 && sb < 1024) seen[static_cast<size_t>(sb)] = 1u;
            }
            seen[static_cast<size_t>(c)] = 1u;
            phys.push_back(primary);
        }
        std::sort(phys.begin(), phys.end());
        phys.erase(std::unique(phys.begin(), phys.end()), phys.end());
        if (!phys.empty()) {
            best_l3_bytes = l3_b;
            best_cpus = std::move(phys);
        }
    }
    return best_cpus;
}
#endif

}  // namespace detail

struct OpticPakChunkSpan {
    size_t offset = 0u;
    size_t length = 0u;
};

inline void compute_opticpak_chunk_spans(
    size_t total_bytes,
    size_t chunk_bytes,
    std::vector<OpticPakChunkSpan>& out) {
    out.clear();
    if (total_bytes == 0u || chunk_bytes == 0u) return;
    const size_t n = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
    out.reserve(n);
    for (size_t off = 0u; off < total_bytes; off += chunk_bytes) {
        out.push_back(OpticPakChunkSpan{off, std::min(chunk_bytes, total_bytes - off)});
    }
}

class OpticPakCopyPool {
public:
    explicit OpticPakCopyPool(uint32_t total_threads = kOpticPakAsyncCopyThreads)
        : n_workers_(total_threads > 1u ? (total_threads - 1u) : 0u) {
#if defined(__linux__)
        vcache_cpus_ = detail::detect_largest_l3_phys_cpus();
#endif
        workers_.reserve(n_workers_);
        for (uint32_t i = 0u; i < n_workers_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~OpticPakCopyPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            session_active_ = false;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    OpticPakCopyPool(const OpticPakCopyPool&) = delete;
    OpticPakCopyPool& operator=(const OpticPakCopyPool&) = delete;

    uint32_t total_threads() const noexcept { return n_workers_ + 1u; }
    size_t pinned_ccx_cores() const noexcept {
#if defined(__linux__)
        return vcache_cpus_.size();
#else
        return 0u;
#endif
    }

    struct ActiveSession {
        explicit ActiveSession(OpticPakCopyPool* p) noexcept : pool_(p) {
            if (pool_) pool_->begin_session();
        }
        ~ActiveSession() noexcept {
            if (pool_) pool_->end_session();
        }
        ActiveSession(const ActiveSession&) = delete;
        ActiveSession& operator=(const ActiveSession&) = delete;
        OpticPakCopyPool* pool_ = nullptr;
    };

    // Wave-83: Reusable allocation-free parallel row dispatch (reuses persistent CCD0 workers).
    // Note: Not re-entrant; caller executes stripe 0 while workers execute stripes 1..n_workers_.
    template <typename Fn>
    void parallel_for_rows(uint32_t total_rows, Fn&& fn) {
        if (total_rows == 0u) return;
        if (n_workers_ == 0u || total_rows < (n_workers_ + 1u) * 2u) {
            fn(0u, total_rows);
            return;
        }
        std::lock_guard<std::mutex> disp_lk(dispatch_mtx_);
        ActiveSession guard(this);
        struct RowJobCtx {
            std::remove_reference_t<Fn>* fn_ptr;
            uint32_t total;
            uint32_t n_threads;
        } ctx{&fn, total_rows, n_workers_ + 1u};
        auto trampoline = [](void* raw, uint32_t tid) {
            auto* c = static_cast<RowJobCtx*>(raw);
            const uint32_t base = c->total / c->n_threads;
            const uint32_t rem  = c->total % c->n_threads;
            const uint32_t r0   = tid * base + std::min(tid, rem);
            const uint32_t r1   = r0 + base + (tid < rem ? 1u : 0u);
            if (r0 < r1) (*c->fn_ptr)(r0, r1);
        };
        job_mode_ = 1u;
        job_row_fn_ = trampoline;
        job_row_ctx_ = &ctx;
        done_count_.store(0u, std::memory_order_relaxed);
        const uint64_t next_seq = job_seq_.load(std::memory_order_relaxed) + 1u;
        job_seq_.store(next_seq, std::memory_order_release);

        trampoline(&ctx, 0u);
        uint32_t spins = 0u;
        while (done_count_.load(std::memory_order_acquire) < n_workers_) {
            backoff_wait(spins);
        }
        job_mode_ = 0u;
        job_row_fn_ = nullptr;
        job_row_ctx_ = nullptr;
    }

    void parallel_memcpy(void* dst, const void* src, size_t nbytes) noexcept {
        if (nbytes == 0u) return;
        if (n_workers_ == 0u || nbytes < kOpticPakParallelThreshold) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        const uint32_t n_threads = n_workers_ + 1u;
        const size_t raw_slice = (nbytes + n_threads - 1u) / n_threads;
        // Align slice boundaries to 64 B cache lines to eliminate false sharing.
        const size_t slice = (raw_slice + 63u) & ~static_cast<size_t>(63u);

        job_mode_ = 0u;
        job_dst_ = static_cast<uint8_t*>(dst);
        job_src_ = static_cast<const uint8_t*>(src);
        job_bytes_ = nbytes;
        job_slice_ = slice;
        done_count_.store(0u, std::memory_order_relaxed);

        const uint64_t next_seq = job_seq_.load(std::memory_order_relaxed) + 1u;
        job_seq_.store(next_seq, std::memory_order_release);

        // If called outside an ActiveSession, wake sleeping workers.
        if (!session_flag_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_.notify_all();
        }

        // Caller thread executes slice 0.
        const size_t end0 = std::min(slice, nbytes);
        if (end0 > 0u) {
            std::memcpy(job_dst_, job_src_, end0);
        }

        // Wait for all worker threads with preemption-safe yield backoff.
        uint32_t spins = 0u;
        while (done_count_.load(std::memory_order_acquire) < n_workers_) {
            backoff_wait(spins);
        }
    }

private:
    static constexpr uint32_t kSpinBeforeYield = 2048u;

    static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    static inline void backoff_wait(uint32_t& spins) noexcept {
        if (spins < kSpinBeforeYield) {
            ++spins;
            cpu_pause();
        } else {
            std::this_thread::yield();
        }
    }

    void begin_session() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            session_active_ = true;
            session_flag_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void end_session() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            session_active_ = false;
            session_flag_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void worker_loop(uint32_t worker_idx) noexcept {
#if defined(__linux__)
        if (!vcache_cpus_.empty()) {
            // Leave core 0 of the V-Cache CCX free for caller/OS when >= n_workers_ + 1 exist.
            const size_t cpu_slot = (vcache_cpus_.size() > n_workers_)
                                        ? (static_cast<size_t>(worker_idx) + 1u) % vcache_cpus_.size()
                                        : (static_cast<size_t>(worker_idx) % vcache_cpus_.size());
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(vcache_cpus_[cpu_slot], &set);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        }
#endif
        uint64_t seen_seq = 0u;
        uint32_t spins = 0u;
        while (true) {
            const uint64_t cur = job_seq_.load(std::memory_order_acquire);
            if (cur != seen_seq) {
                seen_seq = cur;
                spins = 0u;
                if (job_mode_ == 0u) {
                    const size_t start = static_cast<size_t>(worker_idx + 1u) * job_slice_;
                    if (start < job_bytes_) {
                        const size_t end = std::min(start + job_slice_, job_bytes_);
                        std::memcpy(job_dst_ + start, job_src_ + start, end - start);
                    }
                } else if (job_row_fn_ != nullptr) {
                    job_row_fn_(job_row_ctx_, worker_idx + 1u);
                }
                done_count_.fetch_add(1u, std::memory_order_release);
                continue;
            }
            if (session_flag_.load(std::memory_order_acquire)) {
                backoff_wait(spins);
                continue;
            }
            spins = 0u;
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() {
                return stop_ || session_active_ || job_seq_.load(std::memory_order_acquire) != seen_seq;
            });
            if (stop_ && job_seq_.load(std::memory_order_acquire) == seen_seq) {
                return;
            }
        }
    }

    uint32_t n_workers_ = 0u;
#if defined(__linux__)
    std::vector<int> vcache_cpus_;
#endif
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::mutex dispatch_mtx_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool session_active_ = false;
    alignas(64) std::atomic<bool> session_flag_{false};
    alignas(64) std::atomic<uint64_t> job_seq_{0u};
    alignas(64) std::atomic<uint32_t> done_count_{0u};
    uint32_t job_mode_ = 0u;
    void (*job_row_fn_)(void*, uint32_t) = nullptr;
    void* job_row_ctx_ = nullptr;
    uint8_t* job_dst_ = nullptr;
    const uint8_t* job_src_ = nullptr;
    size_t job_bytes_ = 0u;
    size_t job_slice_ = 0u;
};

struct OpticPakPinnedBounceCache {
    using FreeFn = void (*)(void*) noexcept;

    void*  slots[2]        = {nullptr, nullptr};
    size_t slot_bytes[2]   = {0u, 0u};
    // Wave-81: L3-resident 4x8 MiB chunked ring buffers (allocated lazily when async_pipeline=true).
    void*  ring_slots[kOpticPakAsyncRingSlots]      = {nullptr, nullptr, nullptr, nullptr};
    size_t ring_slot_bytes[kOpticPakAsyncRingSlots] = {0u, 0u, 0u, 0u};
    std::unique_ptr<OpticPakCopyPool> copy_pool;
    std::vector<uint32_t> coords_rc_scratch;  // Wave-83: avoids per-encode host heap alloc
    FreeFn free_fn         = nullptr;
    bool   mmap_pin_failed = false;

    OpticPakPinnedBounceCache() = default;
    ~OpticPakPinnedBounceCache() { release(); }

    OpticPakPinnedBounceCache(const OpticPakPinnedBounceCache&) = delete;
    OpticPakPinnedBounceCache& operator=(const OpticPakPinnedBounceCache&) = delete;

    OpticPakPinnedBounceCache(OpticPakPinnedBounceCache&& o) noexcept
        : copy_pool(std::move(o.copy_pool)),
          coords_rc_scratch(std::move(o.coords_rc_scratch)),
          free_fn(o.free_fn),
          mmap_pin_failed(o.mmap_pin_failed) {
        for (int i = 0; i < 2; ++i) {
            slots[i] = o.slots[i];
            slot_bytes[i] = o.slot_bytes[i];
            o.slots[i] = nullptr;
            o.slot_bytes[i] = 0u;
        }
        for (uint32_t i = 0; i < kOpticPakAsyncRingSlots; ++i) {
            ring_slots[i] = o.ring_slots[i];
            ring_slot_bytes[i] = o.ring_slot_bytes[i];
            o.ring_slots[i] = nullptr;
            o.ring_slot_bytes[i] = 0u;
        }
        o.free_fn = nullptr;
        o.mmap_pin_failed = false;
    }

    OpticPakPinnedBounceCache& operator=(OpticPakPinnedBounceCache&& o) noexcept {
        if (this != &o) {
            release();
            copy_pool = std::move(o.copy_pool);
            coords_rc_scratch = std::move(o.coords_rc_scratch);
            free_fn = o.free_fn;
            mmap_pin_failed = o.mmap_pin_failed;
            for (int i = 0; i < 2; ++i) {
                slots[i] = o.slots[i];
                slot_bytes[i] = o.slot_bytes[i];
                o.slots[i] = nullptr;
                o.slot_bytes[i] = 0u;
            }
            for (uint32_t i = 0; i < kOpticPakAsyncRingSlots; ++i) {
                ring_slots[i] = o.ring_slots[i];
                ring_slot_bytes[i] = o.ring_slot_bytes[i];
                o.ring_slots[i] = nullptr;
                o.ring_slot_bytes[i] = 0u;
            }
            o.free_fn = nullptr;
            o.mmap_pin_failed = false;
        }
        return *this;
    }

    void release() noexcept {
        copy_pool.reset();
        coords_rc_scratch.clear();
        for (int i = 0; i < 2; ++i) {
            if (slots[i] != nullptr && free_fn != nullptr) {
                free_fn(slots[i]);
            }
            slots[i] = nullptr;
            slot_bytes[i] = 0u;
        }
        for (uint32_t i = 0; i < kOpticPakAsyncRingSlots; ++i) {
            if (ring_slots[i] != nullptr && free_fn != nullptr) {
                free_fn(ring_slots[i]);
            }
            ring_slots[i] = nullptr;
            ring_slot_bytes[i] = 0u;
        }
        mmap_pin_failed = false;
    }

    bool has_capacity(uint32_t needed_slots, size_t bytes_per_slot) const noexcept {
        if (needed_slots > 2u) return false;
        for (uint32_t i = 0; i < needed_slots; ++i) {
            if (slots[i] == nullptr || slot_bytes[i] < bytes_per_slot) return false;
        }
        return true;
    }

    size_t total_allocated_bytes() const noexcept {
        size_t total = slot_bytes[0] + slot_bytes[1];
        for (uint32_t i = 0; i < kOpticPakAsyncRingSlots; ++i) total += ring_slot_bytes[i];
        return total;
    }

    size_t total_ring_allocated_bytes() const noexcept {
        size_t total = 0u;
        for (uint32_t i = 0; i < kOpticPakAsyncRingSlots; ++i) total += ring_slot_bytes[i];
        return total;
    }
};

inline constexpr size_t kEncodedImageLruDefaultCapacity = 256u;

struct OpticPakRuntimeConfig {
    std::string mmproj_path;                // vision_mmproj_ema_bf16.safetensors
    std::string reentry_path;               // optional opticpak_anchored_reentry_ema_bf16.safetensors
    std::string twin_heads_path;            // optional vision_twin_heads.safetensors
    uint32_t max_image_size = kOpticPakDefaultMaxSide;  // default 756 (<= 1540)
    bool enable_reentry = true;             // runs Layer 30->22 second pass if reentry_path loaded
    float reentry_alpha = 1.0f;             // residual blend for AnchoredReEntry
    StreamStagingMode staging_mode = StreamStagingMode::Auto;
    bool allow_pin_host_mmap = kDefaultAllowPinHostMmap;  // false on AMD HIP/ROCm Linux; uses cached pinned bounce
    bool require_exact_filesize = false;
    bool async_pipeline = false;            // Wave-81/82: NEFON_OPTICPAK_ASYNC_PIPELINE ONLY (4T L3 ring + async H2D overlap + dynamic ffn_tile_rows)
    bool ring_16m = true;                   // Wave-83: NEFON_OPTICPAK_RING_16M (when async_pipeline=1, use 3x16 MiB ring inside CCD0 V-Cache)
    bool wmma_attn = false;                 // Wave-81/82: NEFON_OPTICPAK_WMMA_ATTN ONLY (WMMA FlashAttention + vec4/beta=1 compute kernels)
    bool w90_turbo = false;                 // Wave-90: NEFON_OPTICPAK_W90_TURBO (direct gfx1100 BF16 WMMA GEMM + fused W1W3SwiGLU + swizzled FlashAttn v2)
    bool boot_prefetch = false;             // Wave-82: NEFON_OPTICPAK_PREFETCH (decoupled MADV_SEQUENTIAL touch thread, default 0)
    bool au_int8 = false;                   // Wave-97 (Invention AU): NEFON_OPTICPAK_AU_INT8 (default 0)
    bool au_int8_native_wmma = false;       // Wave-97 (Invention AU): NEFON_OPTICPAK_AU_INT8_NATIVE_WMMA (Mode B, default 0)
    size_t lru_cap = kEncodedImageLruDefaultCapacity;  // Wave-82: NEFON_OPTICPAK_LRU_CAP (default 256)
};

// Decoupled 2x2 execution policy + independent overflow-safe nonfinite-flag tail borrow guard.
struct OpticPakExecFlags {
    bool use_async_ring_pipeline = false;   // async_pipeline ONLY
    bool use_wmma_attn = false;             // wmma_attn ONLY (build guard checked at launch site)
    bool use_w90_turbo = false;             // w90_turbo ONLY (direct WMMA GEMM + fused W1W3SwiGLU + swizzled FlashAttn v2)
    bool use_fast_compute_kernels = false;  // wmma_attn OR w90_turbo (vec4 rmsnorm/swiglu/gelu + fused attn wo beta=1.0f)
    bool use_au_int8 = false;               // Wave-97 (Invention AU): v2_quant INT8-G128 enabled
    bool use_au_int8_native_wmma = false;   // Wave-97 (Invention AU): Mode-B native iu8 WMMA (requires use_au_int8)
    bool borrow_nonfinite_flag = false;     // independent of async_pipeline/wmma_attn; requires >= 256 B borrowed tail
    uint64_t nonfinite_flag_offset = 0ULL;
};

inline OpticPakExecFlags resolve_opticpak_exec_flags(
    const OpticPakRuntimeConfig& cfg,
    bool used_borrowed_act_pool,
    uint64_t borrowed_act_pool_bytes,
    uint64_t act_layout_total_bytes) noexcept {
    OpticPakExecFlags f{};
    f.use_async_ring_pipeline = cfg.async_pipeline;
    f.use_wmma_attn = cfg.wmma_attn || cfg.w90_turbo;
    f.use_w90_turbo = cfg.w90_turbo;
    f.use_fast_compute_kernels = cfg.wmma_attn || cfg.w90_turbo;
    f.use_au_int8 = cfg.au_int8;
    f.use_au_int8_native_wmma = cfg.au_int8 && cfg.au_int8_native_wmma;
    const uint64_t flag_off = align_up_256(act_layout_total_bytes);
    if (used_borrowed_act_pool &&
        flag_off >= act_layout_total_bytes &&
        borrowed_act_pool_bytes >= 256ULL &&
        flag_off <= borrowed_act_pool_bytes - 256ULL) {
        f.borrow_nonfinite_flag = true;
        f.nonfinite_flag_offset = flag_off;
    }
    return f;
}

// Builds a valid uncompressed 24-bit bottom-up BMP with a deterministic non-degenerate gradient
// for boot dry-run warmup (decoded cleanly by img_detail::decode_bmp_rgb24, zero external deps).
inline std::vector<uint8_t> build_synthetic_bmp_rgb24(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u ||
        width > kMaxDecodedImageSide || height > kMaxDecodedImageSide ||
        static_cast<uint64_t>(width) * height > kMaxDecodedImagePixels) {
        return {};
    }
    const size_t row_stride = ((static_cast<size_t>(width) * 3u) + 3u) & ~size_t(3u);
    const size_t pixel_bytes = row_stride * static_cast<size_t>(height);
    if (pixel_bytes > kMaxEncodedImageBytes - 54u) {
        return {};
    }
    const size_t total_bytes = 54u + pixel_bytes;
    std::vector<uint8_t> bmp(total_bytes, 0u);
    auto wr16 = [&](size_t off, uint16_t v) {
        bmp[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto wr32 = [&](size_t off, uint32_t v) {
        bmp[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        bmp[off + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        bmp[off + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    bmp[0u] = 'B';
    bmp[1u] = 'M';
    wr32(2u, static_cast<uint32_t>(total_bytes));
    wr32(10u, 54u);
    wr32(14u, 40u);
    wr32(18u, width);
    wr32(22u, height);
    wr16(26u, 1u);
    wr16(28u, 24u);
    wr32(30u, 0u);
    wr32(34u, static_cast<uint32_t>(pixel_bytes));

    for (uint32_t y = 0u; y < height; ++y) {
        const uint32_t src_y = height - 1u - y;
        uint8_t* row = bmp.data() + 54u + static_cast<size_t>(src_y) * row_stride;
        for (uint32_t x = 0u; x < width; ++x) {
            row[x * 3u + 0u] = static_cast<uint8_t>((x * 3u) & 0xFFu);               // B
            row[x * 3u + 1u] = static_cast<uint8_t>((y * 5u) & 0xFFu);               // G
            row[x * 3u + 2u] = static_cast<uint8_t>(64u + ((x + y) & 0x7Fu));        // R
        }
    }
    return bmp;
}

// Parses comma-separated "WxH" entries for NEFON_OPTICPAK_WARMUP_SIZES (max 8 entries).
inline constexpr const char* kOpticPakW90DefaultWarmupSizes = "640x360,1280x720,1280x800";

inline std::vector<std::pair<uint32_t, uint32_t>> parse_opticpak_warmup_sizes(
    std::string_view spec,
    const char* default_spec = "1280x720") {
    constexpr size_t kMaxWarmupSizes = 8u;
    std::vector<std::pair<uint32_t, uint32_t>> out;
    auto trim = [](std::string_view s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1u);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1u);
        return s;
    };
    auto parse_u32 = [](std::string_view s, uint32_t& val) -> bool {
        if (s.empty()) return false;
        uint64_t acc = 0ULL;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            acc = acc * 10ULL + static_cast<uint64_t>(c - '0');
            if (acc > kMaxDecodedImageSide) return false;
        }
        val = static_cast<uint32_t>(acc);
        return true;
    };
    spec = trim(spec);
    if (spec.empty()) {
        spec = trim(default_spec ? std::string_view(default_spec) : std::string_view("1280x720"));
        if (spec.empty()) {
            out.emplace_back(1280u, 720u);
            return out;
        }
    }
    size_t pos = 0u;
    while (pos < spec.size() && out.size() < kMaxWarmupSizes) {
        const size_t comma = spec.find(',', pos);
        const std::string_view tok = trim(
            (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos));
        pos = (comma == std::string_view::npos) ? spec.size() : (comma + 1u);
        const size_t sep = tok.find_first_of("xX");
        if (sep == std::string_view::npos) continue;
        uint32_t w = 0u, h = 0u;
        if (!parse_u32(trim(tok.substr(0u, sep)), w) || !parse_u32(trim(tok.substr(sep + 1u)), h)) {
            continue;
        }
        if (w < kVitMergeUnit || h < kVitMergeUnit ||
            static_cast<uint64_t>(w) * h > kMaxDecodedImagePixels) {
            continue;
        }
        out.emplace_back(w, h);
    }
    return out;
}

// RAII joinable background warmup thread runner (cancel-safe, idempotent stop()).
class OpticPakBootWarmupRunner {
public:
    OpticPakBootWarmupRunner() = default;
    ~OpticPakBootWarmupRunner() { stop(); }
    OpticPakBootWarmupRunner(const OpticPakBootWarmupRunner&) = delete;
    OpticPakBootWarmupRunner& operator=(const OpticPakBootWarmupRunner&) = delete;

    bool start(std::function<void(const std::atomic<bool>&)> job) {
        if (!job) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (stop_requested_.load(std::memory_order_acquire) || thread_.joinable()) {
            return false;
        }
        thread_ = std::thread([this, fn = std::move(job)]() mutable {
            try {
                fn(stop_requested_);
            } catch (...) {
            }
        });
        return true;
    }

    void request_cancel() noexcept {
        stop_requested_.store(true, std::memory_order_release);
    }

    void stop() noexcept {
        stop_requested_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mtx_);
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    bool is_cancel_requested() const noexcept {
        return stop_requested_.load(std::memory_order_acquire);
    }

    bool joinable() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return thread_.joinable();
    }

private:
    mutable std::mutex mtx_;
    std::atomic<bool> stop_requested_{false};
    std::thread thread_;
};

struct OpticPakEncodeStats {
    uint32_t src_width = 0;
    uint32_t src_height = 0;
    uint32_t dst_width = 0;
    uint32_t dst_height = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t merged_h = 0;
    uint32_t merged_w = 0;
    uint32_t num_patches = 0;
    uint32_t num_img_tokens = 0;
    uint32_t layer_passes = 0;
    StreamStagingMode staging_mode = StreamStagingMode::FullLayerPingPong;
    bool used_borrowed_vram = false;
    bool used_cached_pinned_bounce = false;
    bool used_encode_cache = false;
    bool reentry_applied = false;
    uint64_t transient_vram_bytes = 0;
    uint64_t permanent_vram_bytes = 0;  // always 0
    double decode_preprocess_ms = 0.0;
    double gpu_encode_ms = 0.0;
    double total_ms = 0.0;
};

struct OpticPakEncodedImage {
    AspectResizePlan plan;
    std::vector<uint16_t> embeds_fp16;          // [merged_h * merged_w, 3072] FP16 (ready for EmbedOverrideTable)
    std::vector<int64_t>  placeholder_tokens;   // [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13
    Fingerprint128 content_hash{};
    Fingerprint128 projector_hash{};
    OpticPakEncodeStats stats;
};

struct OpticPakStatusSnapshot {
    bool ready = false;
    bool reentry_loaded = false;
    bool reentry_enabled = false;
    bool twin_heads_loaded = false;
    bool au_int8_active = false;
    bool au_int8_native_wmma = false;
    uint32_t au_quant_matrices = 0;
    uint32_t au_bf16_matrices = 0;
    uint32_t max_image_size = kOpticPakDefaultMaxSide;
    uint32_t num_layers = kNumVitLayers;
    uint64_t host_mapped_bytes = 0;
    uint64_t max_layer_bytes = kVitLayerBytesBf16;
    uint64_t permanent_vram_bytes = 0;
    uint64_t trained_steps = 0;
    double au_byte_savings_pct = 0.0;
    std::string format;
    std::string mmproj_path;
    Fingerprint128 projector_hash{};
};

// GPU executor entry point implemented in nemochonk_opticpak_runtime.cu.
// Streams layers on demand from `weights` into `borrowed` (or transient hipMalloc),
// executes Pixtral-30L (+ optional C-2b AnchoredReEntry layers 22..29) + pre_mm_projector_norm
// + channel-major PatchMerger + VisionLanguageAdapter, writes [num_merged, 3072] FP16 rows
// to `out_embeds_fp16`, and guarantees 0 B permanent VRAM on return.
bool opticpak_gpu_encode_patches(
    const OpticPakHostWeightStore& weights,
    const PreprocessedPatches& prep,
    const OpticPakRuntimeConfig& cfg,
    const OpticPakBorrowedVram* borrowed,
    std::vector<uint16_t>& out_embeds_fp16,
    OpticPakEncodeStats& io_stats,
    std::string& err,
    OpticPakPinnedBounceCache* bounce_cache = nullptr);

// High-level standalone runtime controller (0 B permanent VRAM).
class OpticPakRuntime {
public:
    static constexpr size_t kEncodedImageLruCapacity = kEncodedImageLruDefaultCapacity;

    OpticPakRuntime() = default;

    LoadResult init(const OpticPakRuntimeConfig& cfg) {
        clear_encoded_image_cache();
        bounce_cache_.release();
        cfg_ = cfg;
        set_encoded_image_cache_capacity(cfg_.lru_cap);
        if (cfg_.max_image_size < kVitMergeUnit || cfg_.max_image_size > kOpticPakHardMaxSide) {
            return {false, "max_image_size must be in [28, 1540]"};
        }
        return weights_.open(
            cfg_.mmproj_path, cfg_.reentry_path, cfg_.twin_heads_path,
            cfg_.require_exact_filesize, cfg_.boot_prefetch, cfg_.au_int8);
    }

    void shutdown() noexcept {
        clear_encoded_image_cache();
        bounce_cache_.release();
        weights_.close();
    }

    void release_pinned_bounce_cache() noexcept { bounce_cache_.release(); }
    const OpticPakPinnedBounceCache& pinned_bounce_cache() const noexcept { return bounce_cache_; }

    void set_encoded_image_cache_capacity(size_t cap) noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        encode_cache_cap_ = cap;
        while (encode_cache_lru_.size() > encode_cache_cap_) {
            encode_cache_lru_.pop_back();
        }
    }

    size_t encoded_image_cache_capacity() const noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        return encode_cache_cap_;
    }

    void clear_encoded_image_cache() const noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        encode_cache_lru_.clear();
        encode_cache_hits_ = 0;
        encode_cache_misses_ = 0;
    }

    size_t encoded_image_cache_size() const noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        return encode_cache_lru_.size();
    }

    uint64_t encoded_image_cache_hits() const noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        return encode_cache_hits_;
    }

    uint64_t encoded_image_cache_misses() const noexcept {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        return encode_cache_misses_;
    }

    uint32_t effective_max_image_size(uint32_t override_max_image_size = 0u) const noexcept {
        return (override_max_image_size >= kVitMergeUnit)
                   ? std::min(override_max_image_size, kOpticPakHardMaxSide)
                   : cfg_.max_image_size;
    }

    // Wave-80/82/83: Pure-CPU (< 0.3 ms, 0 B VRAM) lookup in the 256-entry (NEFON_OPTICPAK_LRU_CAP)
    // DDR5 LRU cache keyed by (sha256_128(raw_bytes), projector_hash(), eff_max_side).
    bool lookup_cached_image_bytes(
        const uint8_t* bytes,
        size_t size,
        OpticPakEncodedImage& out,
        uint32_t override_max_image_size = 0u) const {
        if (!bytes || size == 0u || size > kMaxEncodedImageBytes) return false;
        const EncodedCacheKey key = make_encode_cache_key(bytes, size, override_max_image_size);
        return lookup_cached_by_key(key, out);
    }

    bool evict_cached_image_bytes(
        const uint8_t* bytes,
        size_t size,
        uint32_t override_max_image_size = 0u) const {
        if (!bytes || size == 0u || size > kMaxEncodedImageBytes) return false;
        const EncodedCacheKey key = make_encode_cache_key(bytes, size, override_max_image_size);
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        for (auto it = encode_cache_lru_.begin(); it != encode_cache_lru_.end(); ++it) {
            if (it->key == key) {
                encode_cache_lru_.erase(it);
                return true;
            }
        }
        return false;
    }

    void insert_cached_image_bytes(
        const uint8_t* bytes,
        size_t size,
        const OpticPakEncodedImage& img,
        uint32_t override_max_image_size = 0u) const {
        if (!bytes || size == 0u || size > kMaxEncodedImageBytes) return;
        const EncodedCacheKey key = make_encode_cache_key(bytes, size, override_max_image_size);
        insert_cached_by_key(key, img);
    }

    bool is_ready() const noexcept { return weights_.is_open(); }
    bool has_reentry() const noexcept { return weights_.reentry().is_active(); }
    bool has_twin_heads() const noexcept { return weights_.twin_heads().is_active(); }
    uint64_t permanent_vram_bytes() const noexcept { return 0ULL; }
    const OpticPakHostWeightStore& weights() const noexcept { return weights_; }
    const OpticPakRuntimeConfig& config() const noexcept { return cfg_; }

    // Effective projector hash incorporating active reentry toggle & alpha so
    // toggling NEFON_OPTICPAK_REENTRY_ENABLE never collides in the KV prefix cache.
    Fingerprint128 projector_hash() const noexcept {
        const Fingerprint128 base = weights_.projector_hash();
        if (base.is_zero()) return base;
        const bool reentry_active = weights_.reentry().is_active() && cfg_.enable_reentry && (cfg_.reentry_alpha != 0.0f);
        uint8_t buf[24] = {};
        std::memcpy(buf + 0u, &base.hi, 8u);
        std::memcpy(buf + 8u, &base.lo, 8u);
        buf[16u] = reentry_active ? 1u : 0u;
        buf[17u] = (weights_.is_au_int8() && cfg_.au_int8) ? 1u : 0u;
        buf[18u] = (weights_.is_au_int8() && cfg_.au_int8 && cfg_.au_int8_native_wmma) ? 1u : 0u;
        const float eff_alpha = reentry_active ? cfg_.reentry_alpha : 0.0f;
        std::memcpy(buf + 20u, &eff_alpha, 4u);
        return detail::sha256_fingerprint_128(buf, sizeof(buf));
    }

    void set_external_decoder(ExternalImageDecoderFn fn) { external_decoder_ = std::move(fn); }

    OpticPakStatusSnapshot status() const {
        OpticPakStatusSnapshot s;
        s.ready = weights_.is_open();
        s.reentry_loaded = weights_.reentry().is_active();
        s.reentry_enabled = s.reentry_loaded && cfg_.enable_reentry;
        s.twin_heads_loaded = weights_.twin_heads().is_active();
        s.au_int8_active = weights_.is_au_int8();
        s.au_int8_native_wmma = weights_.is_au_int8() && cfg_.au_int8 && cfg_.au_int8_native_wmma;
        if (weights_.is_au_int8()) {
            const auto& au = weights_.manifest().au_quant;
            s.au_quant_matrices = au.quant_matrix_count;
            s.au_bf16_matrices = au.bf16_matrix_count;
            s.au_byte_savings_pct = au.byte_savings_pct;
        }
        s.max_image_size = cfg_.max_image_size;
        s.num_layers = kNumVitLayers;
        s.host_mapped_bytes = weights_.host_mapped_bytes();
        s.max_layer_bytes = weights_.manifest().max_layer_bytes();
        s.permanent_vram_bytes = 0ULL;
        s.trained_steps = weights_.manifest().trained_steps;
        s.format = weights_.manifest().format;
        s.mmproj_path = cfg_.mmproj_path;
        s.projector_hash = projector_hash();
        return s;
    }

    // Pure-CPU preprocess helper (usable independently of GPU for tests and preflight planning).
    bool decode_and_preprocess_bytes(
        const uint8_t* bytes,
        size_t size,
        PreprocessedPatches& out_prep,
        uint32_t& out_src_w,
        uint32_t& out_src_h,
        std::string& err,
        uint32_t override_max_image_size = 0u) const {
        RgbImage rgb;
        if (!decode_image_bytes_to_rgb24(bytes, size, rgb, err, external_decoder_)) {
            return false;
        }
        out_src_w = rgb.width;
        out_src_h = rgb.height;
        const uint32_t max_side = (override_max_image_size >= kVitMergeUnit)
                                      ? std::min(override_max_image_size, kOpticPakHardMaxSide)
                                      : cfg_.max_image_size;
        OpticPakCopyPool* pool = nullptr;
        if (cfg_.async_pipeline &&
            static_cast<uint64_t>(rgb.width) * static_cast<uint64_t>(rgb.height) >= 4000000ULL) {
            std::lock_guard<std::mutex> lk(encode_cache_mtx_);
            if (!bounce_cache_.copy_pool) {
                bounce_cache_.copy_pool = std::make_unique<OpticPakCopyPool>(kOpticPakAsyncCopyThreads);
            }
            pool = bounce_cache_.copy_pool.get();
        }
        return preprocess_rgb24_to_patches(rgb, max_side, out_prep, err, false, pool);
    }

    // Full on-demand GPU encode from raw PNG/JPEG/BMP/PPM bytes -> FP16 embeddings [M, 3072].
    bool encode_image_bytes(
        const uint8_t* bytes,
        size_t size,
        OpticPakEncodedImage& out,
        std::string& err,
        const OpticPakBorrowedVram* borrowed = nullptr,
        uint32_t override_max_image_size = 0u) const {
        out = {};
        if (!weights_.is_open()) {
            err = "OpticPakRuntime is not initialized";
            return false;
        }
        if (!bytes || size == 0u || size > kMaxEncodedImageBytes) {
            err = "invalid image byte buffer";
            return false;
        }
        // Wave-83: Compute raw SHA-256 key once and reuse across lookup & insert.
        const EncodedCacheKey key = make_encode_cache_key(bytes, size, override_max_image_size);
        if (lookup_cached_by_key(key, out)) {
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(encode_cache_mtx_);
            ++encode_cache_misses_;
        }
        PreprocessedPatches prep;
        uint32_t sw = 0, sh = 0;
        if (!decode_and_preprocess_bytes(bytes, size, prep, sw, sh, err, override_max_image_size)) {
            return false;
        }
        out.stats.src_width = sw;
        out.stats.src_height = sh;
        out.stats.dst_width = prep.plan.dst_width;
        out.stats.dst_height = prep.plan.dst_height;
        out.stats.grid_h = prep.plan.grid_h;
        out.stats.grid_w = prep.plan.grid_w;
        out.stats.merged_h = prep.plan.merged_h;
        out.stats.merged_w = prep.plan.merged_w;
        out.stats.num_patches = prep.plan.num_patches();
        out.stats.num_img_tokens = prep.plan.num_img_tokens();

        if (!opticpak_gpu_encode_patches(
                weights_, prep, cfg_, borrowed, out.embeds_fp16, out.stats, err, &bounce_cache_)) {
            return false;
        }
        out.plan = prep.plan;
        out.placeholder_tokens = std::move(prep.placeholder_tokens);
        out.content_hash = prep.content_hash;
        out.projector_hash = projector_hash();
        out.stats.permanent_vram_bytes = 0ULL;
        out.stats.used_encode_cache = false;
        insert_cached_by_key(key, out);
        return true;
    }

    // Full on-demand GPU encode from an OpenAI/Anthropic base64 data: URI.
    bool encode_data_uri(
        std::string_view data_uri,
        OpticPakEncodedImage& out,
        std::string& err,
        const OpticPakBorrowedVram* borrowed = nullptr,
        uint32_t override_max_image_size = 0u) const {
        std::string mime;
        std::vector<uint8_t> raw;
        if (!parse_image_data_uri(data_uri, mime, raw, err)) {
            return false;
        }
        return encode_image_bytes(raw.data(), raw.size(), out, err, borrowed, override_max_image_size);
    }

private:
    struct EncodedCacheKey {
        Fingerprint128 raw_hash{};
        Fingerprint128 proj_hash{};
        uint32_t max_side = 0u;
        bool operator==(const EncodedCacheKey& o) const noexcept {
            return raw_hash == o.raw_hash && proj_hash == o.proj_hash && max_side == o.max_side;
        }
    };
    struct EncodedCacheEntry {
        EncodedCacheKey key{};
        std::shared_ptr<const OpticPakEncodedImage> value;
    };

    EncodedCacheKey make_encode_cache_key(
        const uint8_t* bytes,
        size_t size,
        uint32_t override_max_image_size) const noexcept {
        EncodedCacheKey k;
        k.raw_hash = detail::sha256_fingerprint_128(bytes, size);
        k.proj_hash = projector_hash();
        k.max_side = effective_max_image_size(override_max_image_size);
        return k;
    }

    bool lookup_cached_by_key(const EncodedCacheKey& key, OpticPakEncodedImage& out) const {
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        if (encode_cache_cap_ == 0u) return false;
        for (auto it = encode_cache_lru_.begin(); it != encode_cache_lru_.end(); ++it) {
            if (it->key == key) {
                encode_cache_lru_.splice(encode_cache_lru_.begin(), encode_cache_lru_, it);
                ++encode_cache_hits_;
                out = *it->value;
                out.stats.used_encode_cache = true;
                out.stats.used_borrowed_vram = false;
                out.stats.used_cached_pinned_bounce = false;
                out.stats.transient_vram_bytes = 0ULL;
                out.stats.permanent_vram_bytes = 0ULL;
                out.stats.decode_preprocess_ms = 0.0;
                out.stats.gpu_encode_ms = 0.0;
                out.stats.total_ms = 0.0;
                return true;
            }
        }
        return false;
    }

    void insert_cached_by_key(const EncodedCacheKey& key, const OpticPakEncodedImage& img) const {
        auto shared = std::make_shared<const OpticPakEncodedImage>(img);
        std::lock_guard<std::mutex> lk(encode_cache_mtx_);
        if (encode_cache_cap_ == 0u) return;
        for (auto it = encode_cache_lru_.begin(); it != encode_cache_lru_.end(); ++it) {
            if (it->key == key) {
                it->value = std::move(shared);
                encode_cache_lru_.splice(encode_cache_lru_.begin(), encode_cache_lru_, it);
                return;
            }
        }
        encode_cache_lru_.push_front(EncodedCacheEntry{key, std::move(shared)});
        while (encode_cache_lru_.size() > encode_cache_cap_) {
            encode_cache_lru_.pop_back();
        }
    }

    OpticPakRuntimeConfig cfg_;
    OpticPakHostWeightStore weights_;
    ExternalImageDecoderFn external_decoder_;
    mutable OpticPakPinnedBounceCache bounce_cache_;
    mutable std::mutex encode_cache_mtx_;
    mutable std::list<EncodedCacheEntry> encode_cache_lru_;
    size_t encode_cache_cap_ = kEncodedImageLruCapacity;
    mutable uint64_t encode_cache_hits_ = 0;
    mutable uint64_t encode_cache_misses_ = 0;
};

// Wave-83: Fast planar AVX2 + optional CCD0-pool antialiased PIL.Image.BICUBIC preprocess.
inline bool preprocess_rgb24_to_patches_impl(
    const RgbImage& img,
    uint32_t max_image_size,
    PreprocessedPatches& out,
    std::string& err,
    bool keep_normalized_chw,
    OpticPakCopyPool* pool) {
    out = {};
    if (img.empty()) {
        err = "input RGB image is empty";
        return false;
    }
    if (!compute_aspect_preserving_plan(img.height, img.width, max_image_size, out.plan)) {
        err = "failed to compute aspect-preserving resize plan";
        return false;
    }

    const uint32_t sw = img.width;
    const uint32_t sh = img.height;
    const uint32_t dw = out.plan.dst_width;
    const uint32_t dh = out.plan.dst_height;
    const size_t dst_plane = static_cast<size_t>(dh) * dw;
    constexpr float kInv255 = 1.0f / 255.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    const bool use_avx2 = detail::cpu_has_avx2();
#else
    const bool use_avx2 = false;
#endif

    // When !keep_normalized_chw, allocate planar [3, dh, dw] buffers only as needed
    // and fuse clamp + CLIP normalize + BF16 patchify directly out of the resized planes.
    std::vector<float> chw(3u * dst_plane, 0.0f);
    float* out_r = chw.data();
    float* out_g = chw.data() + dst_plane;
    float* out_b = chw.data() + 2u * dst_plane;

    // Only engage worker threads for >= 4 MPix (e.g. 4K screenshots); below that,
    // single-thread AVX2 + fused patchify avoids OS futex wakeup jitter [M: 640x360 3.5 ms vs 19.9 ms].
    const bool use_pool = (pool != nullptr) &&
                          (static_cast<uint64_t>(sh) * static_cast<uint64_t>(sw) >= 4000000ULL);

    if (sw == dw && sh == dh) {
        const auto copy_rows = [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const uint8_t* srow = img.rgb.data() + static_cast<size_t>(y) * sw * 3u;
                const size_t roff = static_cast<size_t>(y) * dw;
                for (uint32_t x = 0u; x < dw; ++x) {
                    out_r[roff + x] = static_cast<float>(srow[x * 3u + 0u]) * kInv255;
                    out_g[roff + x] = static_cast<float>(srow[x * 3u + 1u]) * kInv255;
                    out_b[roff + x] = static_cast<float>(srow[x * 3u + 2u]) * kInv255;
                }
            }
        };
        if (use_pool) pool->parallel_for_rows(dh, copy_rows);
        else copy_rows(0u, dh);
    } else {
        const size_t tmp_plane = static_cast<size_t>(sh) * dw;
        std::vector<float> tmp_rgb;
        float* tmp_r = nullptr;
        float* tmp_g = nullptr;
        float* tmp_b = nullptr;
        if (sh == dh) {
            // Fast path: write horizontal output directly into final planar chw buffers!
            tmp_r = out_r;
            tmp_g = out_g;
            tmp_b = out_b;
        } else {
            tmp_rgb.resize(3u * tmp_plane);
            tmp_r = tmp_rgb.data();
            tmp_g = tmp_rgb.data() + tmp_plane;
            tmp_b = tmp_rgb.data() + 2u * tmp_plane;
        }

        if (sw == dw) {
            const auto deint_rows = [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1; ++y) {
                    const uint8_t* srow = img.rgb.data() + static_cast<size_t>(y) * sw * 3u;
                    const size_t roff = static_cast<size_t>(y) * dw;
                    for (uint32_t x = 0u; x < dw; ++x) {
                        tmp_r[roff + x] = static_cast<float>(srow[x * 3u + 0u]) * kInv255;
                        tmp_g[roff + x] = static_cast<float>(srow[x * 3u + 1u]) * kInv255;
                        tmp_b[roff + x] = static_cast<float>(srow[x * 3u + 2u]) * kInv255;
                    }
                }
            };
            if (use_pool) pool->parallel_for_rows(sh, deint_rows);
            else deint_rows(0u, sh);
        } else {
            const detail::PilBicubicCoeffs xc = detail::precompute_pil_bicubic_coeffs(sw, dw);
            const auto h_rows = [&](uint32_t y0, uint32_t y1) {
                detail::bicubic_horiz_rows(
                    img.rgb.data(), sw, dw, xc, use_avx2, tmp_r, tmp_g, tmp_b, y0, y1);
            };
            if (use_pool) pool->parallel_for_rows(sh, h_rows);
            else h_rows(0u, sh);
        }

        if (sh != dh) {
            const detail::PilBicubicCoeffs yc = detail::precompute_pil_bicubic_coeffs(sh, dh);
            const auto v_rows = [&](uint32_t dy0, uint32_t dy1) {
                for (uint32_t dy = dy0; dy < dy1; ++dy) {
                    const int32_t y0 = yc.xmin[dy];
                    const int32_t cnt = yc.count[dy];
                    const float* wptr = yc.weights.data() + static_cast<size_t>(dy) * yc.max_ksize;
                    const size_t roff = static_cast<size_t>(dy) * dw;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                    if (use_avx2) {
                        detail::resize_vert_row_avx2(tmp_r, out_r + roff, dw, y0, cnt, wptr);
                        detail::resize_vert_row_avx2(tmp_g, out_g + roff, dw, y0, cnt, wptr);
                        detail::resize_vert_row_avx2(tmp_b, out_b + roff, dw, y0, cnt, wptr);
                        continue;
                    }
#endif
                    detail::resize_vert_row_scalar(tmp_r, out_r + roff, dw, y0, cnt, wptr);
                    detail::resize_vert_row_scalar(tmp_g, out_g + roff, dw, y0, cnt, wptr);
                    detail::resize_vert_row_scalar(tmp_b, out_b + roff, dw, y0, cnt, wptr);
                }
            };
            if (use_pool) pool->parallel_for_rows(dh, v_rows);
            else v_rows(0u, dh);
        }
    }

    // Fuse clamp [0,1] + CLIP normalize + BF16 patchify (keeps normalized_chw_f32 only if requested).
    const uint32_t P = kVitPatchSize;
    const uint32_t gh = out.plan.grid_h;
    const uint32_t gw = out.plan.grid_w;
    const uint32_t n_patches = gh * gw;
    out.coords.resize(n_patches);
    out.patches_bf16.resize(static_cast<size_t>(n_patches) * kPatchConvInFeatures);

    const float mean0 = kPixtralImageMean[0], inv_std0 = 1.0f / kPixtralImageStd[0];
    const float mean1 = kPixtralImageMean[1], inv_std1 = 1.0f / kPixtralImageStd[1];
    const float mean2 = kPixtralImageMean[2], inv_std2 = 1.0f / kPixtralImageStd[2];
    const float* planes[3] = {out_r, out_g, out_b};
    const float means[3] = {mean0, mean1, mean2};
    const float inv_stds[3] = {inv_std0, inv_std1, inv_std2};

    for (uint32_t pr = 0u; pr < gh; ++pr) {
        for (uint32_t pc = 0u; pc < gw; ++pc) {
            const uint32_t pidx = pr * gw + pc;
            out.coords[pidx] = PatchCoord{pr, pc, pidx, 0.0f, false};
            uint16_t* dst = out.patches_bf16.data() + static_cast<size_t>(pidx) * kPatchConvInFeatures;
            size_t k = 0u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float mean = means[c];
                const float inv_std = inv_stds[c];
                const float* plane = planes[c];
                for (uint32_t dy = 0u; dy < P; ++dy) {
                    const float* row = plane + static_cast<size_t>(pr * P + dy) * dw + pc * P;
                    for (uint32_t dx = 0u; dx < P; ++dx) {
                        const float norm_v = (std::clamp(row[dx], 0.0f, 1.0f) - mean) * inv_std;
                        dst[k++] = f32_to_bf16_rne(norm_v);
                    }
                }
            }
        }
    }

    if (keep_normalized_chw) {
        for (uint32_t c = 0u; c < 3u; ++c) {
            const float mean = means[c];
            const float inv_std = inv_stds[c];
            float* plane = chw.data() + static_cast<size_t>(c) * dst_plane;
            for (size_t i = 0u; i < dst_plane; ++i) {
                plane[i] = (std::clamp(plane[i], 0.0f, 1.0f) - mean) * inv_std;
            }
        }
        out.normalized_chw_f32 = std::move(chw);
    }

    out.placeholder_tokens = build_pixtral_image_tokens(out.plan.merged_h, out.plan.merged_w);
    out.content_hash = detail::sha256_fingerprint_128(
        out.patches_bf16.data(), out.patches_bf16.size() * sizeof(uint16_t));
    return true;
}

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
