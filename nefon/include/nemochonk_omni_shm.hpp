#pragma once
// ============================================================================
// Wave-56 Phase-A -- Omni inputs_embeds: HIP-free Stage-1 CPU contract.
//
// Single header for everything that must exist before the engine consumes a
// multimodal (Omni) prefill: the typed span/override structures, strict
// validation, the canonical field encoding and the Hash128 media identity, the
// localhost shared-memory (SHM) wire format with a bounds-checked read-only
// slot view / ring reader / lease, and the typed JSON content-part walkers
// used by the chat renderer and the HTTP server.
//
// Guarantees (all unit-tested in tests/test_omni_inputs_embeds_cpu.cpp):
//   * No GPU/HIP includes; pure C++20 + POSIX mmap on Linux/WSL2 (/dev/shm).
//   * Pure text never touches this path's state: an empty media log has
//     identity {0,0} and the decision is Allow (zero overhead, no media hash).
//   * Every invalid input fails closed with a reason string (HTTP 400 by the
//     server); nothing is ever replaced by placeholder embeddings silently.
//   * Payload cap: 2,048 FP16 rows x 3,072 = 12,582,912 B (+ 128 B header +
//     8,192 B row map = 12,591,232 B = 12.0078 MiB per slot), < 16 MiB cap.
//
// Phase-B2 handoff contract for nemochonk_engine.{hpp,cu} (not implemented
// here): build an EmbedOverrideTable from the render media log, validate()
// against prompt_ids, then scatter the FP16 rows over the [IMG]=10 /
// [AUDIO]=24 positions before residual expansion; identity consumers fold
// omni_block_digests() into the 256-token prefix chain.
// ============================================================================

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"                            // nlohmann::json (third_party, HIP-free)
#include "prefix_hash.hpp"                     // hf::Hash128
#include "nemochonk_memory_algebra_100m.hpp"   // hf::nemochonk::mem100m::compute_sha256 (host SHA-256, HIP-free)

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {
namespace omni {

// ---------------------------------------------------------------------------
// 1. Constants (Core v7++ / Tekken v15 contract)
// ---------------------------------------------------------------------------

inline constexpr int32_t kOmniHiddenDim      = 3072;                                   // Core v7++ dim
inline constexpr int32_t kOmniBytesPerToken   = kOmniHiddenDim * 2;                      // FP16 = 6,144 B
inline constexpr int32_t kOmniMaxChunkRows    = 2048;                                   // per-chunk VRAM staging cap
inline constexpr int64_t kOmniStageVramCap    = int64_t{16} * 1024 * 1024;              // 16.00 MiB strict cap
inline constexpr int32_t kOmniShmSlotRows     = kOmniMaxChunkRows;                      // one SHM slot == one chunk
inline constexpr int32_t kOmniPrefixBlock     = 256;                                    // prefix-cache block (H:640)
inline constexpr int32_t kOmniMaxMediaTokens  = 16384;                                  // Wave-80 GAP-06: multi-screenshot Playwright (up to 40x 16:9 or 22x 756x756); SHM stays <= kOmniShmSlotRows=2048 and per-chunk GPU scatter <= 2048 (12 MiB)
inline constexpr int64_t kOmniTokImg          = 10;                                     // [IMG]
inline constexpr int64_t kOmniTokImgBreak     = 12;                                     // [IMG_BREAK]
inline constexpr int64_t kOmniTokImgEnd       = 13;                                     // [IMG_END]
inline constexpr int64_t kOmniTokAudio        = 24;                                     // [AUDIO]
inline constexpr int64_t kOmniTokBeginAudio   = 25;                                     // [BEGIN_AUDIO]
inline constexpr uint8_t kOmniPhaseAll        = 0;                                      // text slot phases 0..2 (All/Think/Answer)
inline constexpr uint8_t kOmniPhaseVision     = 3;                                      // LoRA_V
inline constexpr uint8_t kOmniPhaseAudio      = 4;                                      // LoRA_A

static_assert(kOmniMaxChunkRows * kOmniBytesPerToken == 12582912, "FP16 staging chunk must be 12.00 MiB");

// SHM wire sizes (bytes).
inline constexpr int32_t kOmniShmHeaderBytes     = 128;
inline constexpr int64_t kOmniShmSlotPayloadBytes = int64_t{kOmniShmSlotRows} * kOmniBytesPerToken;   // 12,582,912
inline constexpr int32_t kOmniShmSlotMapBytes     = kOmniShmSlotRows * 4;                                // 8,192
inline constexpr int64_t kOmniShmSlotBytes        = kOmniShmHeaderBytes + kOmniShmSlotPayloadBytes + kOmniShmSlotMapBytes; // 12,591,232 = 12.0078 MiB
inline constexpr int32_t kOmniShmRingSlots         = 2;
inline constexpr char     kOmniShmMagic[8]         = {'N', 'E', 'F', 'O', 'M', 'N', 'I', '\1'};
inline constexpr uint32_t kOmniShmVersion          = 1;
inline constexpr uint64_t kOmniDefaultTimeoutNs    = 2'000'000'000ULL;                 // 2 s publish->consume window

static_assert(kOmniShmSlotBytes < kOmniStageVramCap, "SHM slot must stay below the 16 MiB staging cap");

// ---------------------------------------------------------------------------
// 2. Typed span structures (blueprint 07 §1.2)
// ---------------------------------------------------------------------------

enum class OmniModality : uint8_t {
    VisionImage  = 1,   // static image or single Pixtral frame ([IMG]=10)
    VisionVideo  = 2,   // temporal video chunk/frame ([IMG]=10)
    VisionMotion = 3,   // V-JEPA 2.1 motion branch ([IMG]=10 + motion tag)
    AudioSpeech  = 4,   // native audio span ([AUDIO]=24)
};

// Toggleable dual-audio branch selection.
enum class AudioBranchMask : uint8_t {
    SpeechOnly   = 1u,  // Branch A (cohere-transcribe-2) only; skips EAT-large
    AcousticOnly = 2u,  // Branch B (EAT-large) only
    DualFused    = 3u,  // A + B gated fusion (default)
};

inline constexpr uint32_t kOmniEncoderPixtralInt8  = 0x50584938u;   // "PXI8"
inline constexpr uint32_t kOmniEncoderPixtralFp16  = 0x50584631u;   // "PXF1"
inline constexpr uint32_t kOmniEncoderPixtralExl3  = 0x50584533u;   // "PXES"
inline constexpr uint32_t kOmniEncoderVjepa21L     = 0x564A3231u;   // "VJ21"
inline constexpr uint32_t kOmniEncoderCohere2B     = 0x43483242u;   // "CH2B"
inline constexpr uint32_t kOmniEncoderEatLarge     = 0x4541544Cu;   // "EATL"

struct VisionSpanMeta {
    int32_t  seq_start            = 0;      // inclusive token offset of the first [IMG]=10
    int32_t  seq_len              = 0;      // span length in prompt_ids (incl. [IMG_BREAK]/[IMG_END])
    int32_t  embed_count          = 0;      // exact count of [IMG]=10 rows overridden
    int32_t  grid_t               = 1;
    int32_t  grid_h               = 0;
    int32_t  grid_w               = 0;
    uint32_t encoder_id           = 0;
    uint32_t mode_flags           = 0;      // bit0 SlowFast, bit1 PDF-Pruned, bit2 FoveaCrop, bit3 2x2x2Pool,
                                             // bit4 StreamViTPrune, bit5 DTD-Dropped, bit6 APC
    int64_t  frame_ts_ms          = -1;     // -1 for a static image
    int32_t  mrope_position_delta = 0;      // 0 for the NoPE trunk
    Hash128  content_hash{};                // truncated SHA-256 over canonical pixels + crop + mode
    Hash128  projector_hash{};              // truncated SHA-256 of the active mmproj/adapter weights
};

struct AudioSpanMeta {
    int32_t         seq_start            = 0;      // inclusive offset of the first [AUDIO]=24
    int32_t         seq_len              = 0;      // count of [AUDIO]=24 rows overridden
    uint32_t        sample_rate_hz       = 16000;
    uint32_t        token_rate_millihz   = 6250;
    AudioBranchMask branch_mask          = AudioBranchMask::DualFused;
    uint32_t        branch_a_encoder_id  = kOmniEncoderCohere2B;
    uint32_t        branch_b_encoder_id  = kOmniEncoderEatLarge;   // 0 when SpeechOnly
    uint32_t        tap_mask             = 0x7u;   // Cohere-2B taps: bit0 Final, bit1 L8, bit2 L24
    int64_t         chunk_ts_ms          = 0;
    Hash128         content_hash{};
    Hash128         branch_a_proj_hash{};
    Hash128         branch_b_proj_hash{};           // {0,0} when Branch B is off
};

// Unified non-overlapping sorted descriptor referencing packed FP16 rows.
struct MultimodalSpan {
    OmniModality modality      = OmniModality::VisionImage;
    int32_t      seq_start     = 0;   // inclusive token offset in prompt_ids
    int32_t      seq_len       = 0;   // length in prompt_ids
    int32_t      embed_offset  = 0;   // first row in the packed FP16 table
    int32_t      embed_count   = 0;   // FP16 rows (<= seq_len)
    int32_t      meta_index    = -1;  // index into vision_spans / audio_spans
    uint8_t      lora_phase_id = kOmniPhaseVision;
};

// ---------------------------------------------------------------------------
// 3. FP16 helpers (bit level, no <hip/hip_fp16.h>)
// ---------------------------------------------------------------------------

inline bool fp16_bits_finite(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;   // exponent all-ones => Inf/NaN
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>(h & 0x7C00u) >> 10;
    const uint32_t man  = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) { bits = sign; }
        else {
            // subnormal: normalize
            uint32_t e = 0u, m = man;
            while ((m & 0x0400u) == 0u) { m <<= 1; ++e; }
            bits = sign | ((127u - 15u - e + 1u) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    uint32_t out = bits;
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_bits_rne(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp   = static_cast<int32_t>((x >> 23) & 0xFFu);
    const uint32_t man  = x & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));   // Inf/NaN
    int32_t e10 = exp - 127 + 15;
    if (e10 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);                               // overflow -> Inf
    if (e10 <= 0) {
        if (e10 < -10) return sign;                                                             // underflow -> signed zero
        const uint32_t m = man | 0x00800000u;                                                   // implicit 1
        const uint32_t shift = static_cast<uint32_t>(14 - e10);                                 // 10 + (1 - e10)
        const uint32_t half  = 1u << (shift - 1);
        const uint32_t rem   = m & ((1u << shift) - 1u);
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;                                   // round-half-even
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    const uint32_t m16  = man >> 13;
    const uint32_t rem  = man & 0x1FFFu;
    uint32_t out = (static_cast<uint32_t>(e10) << 10) | m16;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(out));
}

// NaN/Inf check over an FP16 bit buffer. Returns false and fills *err on the first bad element.
inline bool payload_all_finite(const uint16_t* rows, size_t count, std::string* err = nullptr) noexcept {
    if (!rows) return true;
    for (size_t i = 0; i < count; ++i) {
        if (!fp16_bits_finite(rows[i])) {
            if (err) *err = "omni: non-finite FP16 payload element at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 4. Dense override table (blueprint 07 §1.2) with fail-closed validation
// ---------------------------------------------------------------------------

struct EmbedOverrideTable {
    int32_t hidden_dim  = kOmniHiddenDim;
    int32_t n_overrides = 0;   // 0 -> pure text, zero-overhead bypass

    // Sorted strictly ascending; exact 1:1 row correspondence with embeds_fp16.
    // Only [IMG]=10 and [AUDIO]=24 positions are listed; [IMG_BREAK]=12,
    // [IMG_END]=13 and [BEGIN_AUDIO]=25 keep their native Tekken rows.
    std::vector<int32_t>        override_seq_pos;
    std::vector<uint8_t>        override_phase;     // 3 = Vision, 4 = Audio
    const uint16_t*             shm_embeds_fp16 = nullptr;   // zero-copy SHM view
    size_t                      shm_embeds_count = 0;        // explicit buffer length in FP16 elements
    std::vector<uint16_t>       owned_embeds_fp16;           // fallback owned buffer
    std::vector<MultimodalSpan> spans;                      // sorted, non-overlapping
    std::vector<VisionSpanMeta> vision_spans;
    std::vector<AudioSpanMeta>  audio_spans;

    const uint16_t* embeds_data() const noexcept { return shm_embeds_fp16 ? shm_embeds_fp16 : owned_embeds_fp16.data(); }
    size_t embeds_count() const noexcept { return shm_embeds_fp16 ? shm_embeds_count : owned_embeds_fp16.size(); }
    bool empty() const noexcept { return n_overrides == 0; }

    size_t rows_bytes() const noexcept {
        const size_t rows = embeds_count() / static_cast<size_t>(kOmniHiddenDim);
        return rows * static_cast<size_t>(kOmniBytesPerToken);
    }

    // Checked arithmetic helper: returns false on overflow (size_t) for n rows * dim * 2.
    static bool row_bytes_checked(int64_t rows, int64_t* out_bytes) noexcept {
        if (rows < 0) return false;
        const int64_t per = kOmniBytesPerToken;
        if (rows != 0 && per > INT64_MAX / rows) return false;
        *out_bytes = rows * per;
        return true;
    }

    // Full structural validation against the rendered prompt. Fails closed (returns false + *err) on:
    // unsorted/duplicate/overlapping spans, out-of-bounds start/length, packed offset/count mismatch,
    // modality/phase mismatch vs the placeholder token id at each position, invalid typed-metadata
    // index, branch_mask == 0, dimension mismatch, non-finite FP16 rows, buffer length mismatch,
    // wide token embeddings (positions must be [IMG]/[AUDIO]) and n_overrides > kOmniMaxMediaTokens.
    bool validate(const int64_t* prompt_ids, int n_tokens, int64_t img_id, int64_t audio_id,
                  std::string* err = nullptr) const noexcept {
        auto fail = [&](const char* why) noexcept { if (err) *err = std::string("omni: ") + why; return false; };
        if (hidden_dim != kOmniHiddenDim) return fail("hidden_dim != 3072");
        if (n_overrides < 0 || n_overrides > kOmniMaxMediaTokens) return fail("n_overrides outside [0, kOmniMaxMediaTokens]");
        if (shm_embeds_fp16 != nullptr && n_overrides > kOmniShmSlotRows) return fail("SHM n_overrides outside [0, 2048]");
        if (static_cast<int>(override_seq_pos.size()) != n_overrides) return fail("override_seq_pos size mismatch");
        if (static_cast<int>(override_phase.size()) != n_overrides) return fail("override_phase size mismatch");
        if (!prompt_ids || n_tokens <= 0) return fail("prompt_ids null/empty");
        if (n_overrides > 0 && embeds_data() == nullptr) return fail("embeds buffer null");
        const size_t elems = embeds_count();
        if (elems % static_cast<size_t>(kOmniHiddenDim) != 0) {
            return fail(shm_embeds_fp16 ? "explicit SHM buffer length mismatch (not a whole number of rows)"
                                        : "embeds buffer not a whole number of rows");
        }
        const size_t rows_avail = elems / static_cast<size_t>(kOmniHiddenDim);

        // Row positions: strictly increasing, in bounds, placeholder id matches the phase.
        for (int i = 0; i < n_overrides; ++i) {
            const int32_t p = override_seq_pos[static_cast<size_t>(i)];
            if (p < 0 || p >= n_tokens) return fail("override position out of bounds");
            if (i > 0 && p <= override_seq_pos[static_cast<size_t>(i - 1)]) return fail("override positions not strictly increasing (duplicate/unsorted)");
            const uint8_t ph = override_phase[static_cast<size_t>(i)];
            const int64_t tok = prompt_ids[p];
            if (ph == kOmniPhaseVision) { if (tok != img_id) return fail("vision override position is not [IMG]"); }
            else if (ph == kOmniPhaseAudio) { if (tok != audio_id) return fail("audio override position is not [AUDIO]"); }
            else return fail("invalid override phase (must be 3=Vision or 4=Audio)");
        }

        // Spans: sorted, disjoint, cover every override row exactly once, typed metadata consistent.
        int64_t covered = 0;
        int64_t next_pos = 0;
        for (size_t s = 0; s < spans.size(); ++s) {
            const MultimodalSpan& sp = spans[s];
            if (sp.seq_start < next_pos) return fail("spans unsorted or overlapping");
            if (sp.seq_len <= 0) return fail("span length <= 0");
            if (static_cast<int64_t>(sp.seq_start) + sp.seq_len > n_tokens) return fail("span exceeds prompt length");
            if (sp.embed_count <= 0 || sp.embed_count > sp.seq_len) return fail("span embed_count outside (0, seq_len]");
            if (sp.embed_offset < 0) return fail("negative embed_offset");
            if (static_cast<int64_t>(sp.embed_offset) + sp.embed_count > static_cast<int64_t>(n_overrides)) return fail("span rows exceed n_overrides");
            if (sp.meta_index < 0) return fail("negative meta_index");
            if (static_cast<int64_t>(sp.embed_offset) != covered) return fail("span packed rows not contiguous with previous span");
            if (sp.seq_start != override_seq_pos[static_cast<size_t>(sp.embed_offset)]) return fail("span start does not match its first override position");
            if (sp.modality == OmniModality::AudioSpeech) {
                if (sp.lora_phase_id != kOmniPhaseAudio) return fail("audio span phase != 4");
                if (sp.meta_index >= static_cast<int32_t>(audio_spans.size())) return fail("audio meta_index out of range");
                const AudioSpanMeta& am = audio_spans[static_cast<size_t>(sp.meta_index)];
                if (static_cast<uint8_t>(am.branch_mask) == 0u) return fail("audio branch_mask == 0");
                if (am.branch_mask == AudioBranchMask::AcousticOnly && am.branch_b_encoder_id == 0u) return fail("AcousticOnly without Branch-B encoder");
                if (am.seq_start != sp.seq_start || am.seq_len != sp.seq_len) return fail("audio meta start/len mismatch");
            } else {
                if (sp.lora_phase_id != kOmniPhaseVision) return fail("vision span phase != 3");
                if (sp.meta_index >= static_cast<int32_t>(vision_spans.size())) return fail("vision meta_index out of range");
                const VisionSpanMeta& vm = vision_spans[static_cast<size_t>(sp.meta_index)];
                if (vm.encoder_id == 0u) return fail("vision encoder_id == 0");
                if (vm.projector_hash.is_zero()) return fail("vision projector_hash missing");
                if (vm.embed_count != sp.embed_count) return fail("vision embed_count mismatch");
            }
            // Every override row inside the span's first embed_count positions must carry the span's phase;
            // structural tokens after them ([IMG_END]...) are not listed.
            for (int64_t k = 0; k < sp.embed_count; ++k) {
                const int32_t p = override_seq_pos[static_cast<size_t>(covered + k)];
                if (p < sp.seq_start || p >= sp.seq_start + sp.seq_len) return fail("override row escapes its span");
                if (override_phase[static_cast<size_t>(covered + k)] != sp.lora_phase_id) return fail("override phase differs from span phase");
            }
            covered += sp.embed_count;
            next_pos = static_cast<int64_t>(sp.seq_start) + sp.seq_len;
        }
        if (covered != n_overrides) return fail("spans do not cover every override row exactly once");
        if (static_cast<int64_t>(rows_avail) < n_overrides) return fail("embeds buffer shorter than n_overrides rows");
        std::string fe;
        if (!payload_all_finite(embeds_data(), static_cast<size_t>(n_overrides) * kOmniHiddenDim, &fe)) {
            if (err) *err = fe;
            return false;
        }
        return true;
    }
};

// What the engine will receive in Phase-B2 (eval_prefill_omni). Declared here so the
// engine header only needs this struct; it is never constructed by Phase-A code paths.
struct OmniPrefillRequest {
    const int64_t*            tokens                    = nullptr;   // full prompt ids (all rows, even for start_pos > 0)
    int32_t                   n_tokens                  = 0;
    int32_t                   start_pos                 = 0;
    const EmbedOverrideTable* mm_overrides              = nullptr;   // nullptr or empty() -> pure-text path
    bool                      force_v4_k1_on_mm_prefill = true;     // AV prefill must force K=1 (blueprint §3.2)
    bool                      cancel_at_chunk_boundary  = false;
};

// ---------------------------------------------------------------------------
// 5. Canonical field encoding + Hash128 identity (plan W55 §3: both halves hashed
//    separately, never XORed; wire integers little-endian; identity integers
//    big-endian fixed width with versioned domain tags; SHA-256 bytes 0..15 ->
//    hi = BE(0..7), lo = BE(8..15)).
// ---------------------------------------------------------------------------

inline Hash128 sha256_trunc_128(const void* data, size_t len) noexcept {
    const auto d = ::hf::nemochonk::mem100m::compute_sha256(static_cast<const uint8_t*>(data), len);
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 8; ++i) { hi = (hi << 8) | d[static_cast<size_t>(i)]; lo = (lo << 8) | d[static_cast<size_t>(8 + i)]; }
    return Hash128{hi, lo};
}

// Big-endian, length-delimited canonical byte writer used for every identity hash.
struct OmniCanonicalWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v)   { buf.push_back(v); }
    void u32(uint32_t v) { for (int s = 24; s >= 0; s -= 8) buf.push_back(static_cast<uint8_t>(v >> s)); }
    void u64(uint64_t v) { for (int s = 56; s >= 0; s -= 8) buf.push_back(static_cast<uint8_t>(v >> s)); }
    void i32(int32_t v)  { u32(static_cast<uint32_t>(v)); }
    void i64(int64_t v)  { u64(static_cast<uint64_t>(v)); }
    void f32(float v)    { uint32_t b; std::memcpy(&b, &v, 4); u32(b); }
    void hash(const Hash128& h) { u64(h.hi); u64(h.lo); }                  // both halves, in order
    void tag(std::string_view t) { u64(t.size()); buf.insert(buf.end(), t.begin(), t.end()); }   // length-delimited domain tag
    void bytes(const void* p, size_t n) { u64(n); const auto* b = static_cast<const uint8_t*>(p); buf.insert(buf.end(), b, b + n); }
    Hash128 finish() const { return sha256_trunc_128(buf.data(), buf.size()); }
};

inline void omni_write_meta_fields(OmniCanonicalWriter& w, const VisionSpanMeta& m,
                                   const Hash128& lora_v, int32_t clipped_off, int32_t clipped_len) {
    w.tag("VISIONS1");
    w.i32(clipped_off); w.i32(clipped_len);
    w.i32(m.seq_start); w.i32(m.seq_len); w.i32(m.embed_count);
    w.hash(m.content_hash); w.hash(m.projector_hash);           // never XOR the halves
    w.i32(m.grid_t); w.i32(m.grid_h); w.i32(m.grid_w);
    w.u32(m.encoder_id); w.u32(m.mode_flags);
    w.i64(m.frame_ts_ms); w.i32(m.mrope_position_delta);
    w.hash(lora_v);
}
inline void omni_write_meta_fields(OmniCanonicalWriter& w, const AudioSpanMeta& m,
                                   const Hash128& lora_a, int32_t clipped_off, int32_t clipped_len) {
    w.tag("AUDIOSP2");
    w.i32(clipped_off); w.i32(clipped_len);
    w.i32(m.seq_start); w.i32(m.seq_len);
    w.hash(m.content_hash); w.hash(m.branch_a_proj_hash); w.hash(m.branch_b_proj_hash);
    w.u32(m.sample_rate_hz); w.u32(m.token_rate_millihz);
    w.u8(static_cast<uint8_t>(m.branch_mask));                   // distinguishes SpeechOnly(1) vs DualFused(3)
    w.u32(m.branch_a_encoder_id); w.u32(m.branch_b_encoder_id); w.u32(m.tap_mask);
    w.i64(m.chunk_ts_ms);
    w.hash(lora_a);
}

// Span identity over the typed metadata and the span's packed FP16 rows (clipped to [lo, hi) token offsets).
inline Hash128 omni_span_digest(const EmbedOverrideTable& t, const MultimodalSpan& sp, const Hash128& lora_v,
                                const Hash128& lora_a, int32_t clip_lo, int32_t clip_hi) noexcept {
    OmniCanonicalWriter w;
    w.tag("omnispan1");
    w.u8(static_cast<uint8_t>(sp.modality));
    w.u8(sp.lora_phase_id);
    const int32_t lo = (std::max)(sp.seq_start, clip_lo);
    const int32_t hi = (std::min)(sp.seq_start + sp.seq_len, clip_hi);
    w.i32(lo - clip_lo); w.i32((std::max)(0, hi - lo));       // clipped range relative to the clip window
    w.i32(sp.embed_offset); w.i32(sp.embed_count);
    if (sp.modality == OmniModality::AudioSpeech) {
        const auto& m = t.audio_spans[static_cast<size_t>(sp.meta_index)];
        omni_write_meta_fields(w, m, lora_a, lo - clip_lo, (std::max)(0, hi - lo));
    } else {
        const auto& m = t.vision_spans[static_cast<size_t>(sp.meta_index)];
        omni_write_meta_fields(w, m, lora_v, lo - clip_lo, (std::max)(0, hi - lo));
    }
    // Payload rows of this span (FP16 bits), hashed once per span via a fresh writer over the row bytes.
    if (t.embeds_data() != nullptr && sp.embed_count > 0) {
        const uint16_t* rows = t.embeds_data() + static_cast<size_t>(sp.embed_offset) * kOmniHiddenDim;
        w.bytes(rows, static_cast<size_t>(sp.embed_count) * kOmniBytesPerToken);
    }
    return w.finish();
}

// Per 256-token prefix block: {0,0} for blocks without any span (pure text, legacy chain untouched).
inline Hash128 omni_block_media_digest(int block_idx, const EmbedOverrideTable& t, int n_tokens,
                                       const Hash128& lora_v, const Hash128& lora_a) noexcept {
    const int32_t blk_lo = block_idx * kOmniPrefixBlock;
    const int32_t blk_hi = blk_lo + kOmniPrefixBlock;
    OmniCanonicalWriter w;
    bool any = false;
    for (const auto& sp : t.spans) {
        if (sp.seq_start + sp.seq_len <= blk_lo) continue;
        if (sp.seq_start >= blk_hi) break;                       // sorted
        if (!any) { w.tag("omniblk1"); w.i32(block_idx); w.i32((std::min)(n_tokens, blk_hi) - blk_lo); any = true; }
        w.u8(static_cast<uint8_t>(sp.modality));
        w.i32((std::max)(sp.seq_start, blk_lo) - blk_lo);
        w.hash(omni_span_digest(t, sp, lora_v, lora_a, blk_lo, blk_hi));
    }
    return any ? w.finish() : Hash128{};
}

// Block digests for the whole prompt at 256-token granularity (size = ceil(n_tokens / 256)).
inline std::vector<Hash128> omni_block_digests(const EmbedOverrideTable& t, int n_tokens,
                                               const Hash128& lora_v = {}, const Hash128& lora_a = {}) {
    const int nb = (std::max)(0, n_tokens + kOmniPrefixBlock - 1) / kOmniPrefixBlock;
    std::vector<Hash128> out(static_cast<size_t>(nb));
    for (int b = 0; b < nb; ++b) out[static_cast<size_t>(b)] = omni_block_media_digest(b, t, n_tokens, lora_v, lora_a);
    return out;
}

// Chain step (plan W55 §3): h' = SHA256_128("omni-chain-v1", h.hi, h.lo, d.hi, d.lo).
inline Hash128 omni_chain_step(const Hash128& h, const Hash128& d) noexcept {
    OmniCanonicalWriter w;
    w.tag("omni-chain-v1");   // domain tag (length-delimited)
    w.hash(h); w.hash(d);
    return w.finish();
}

// Whole-request media identity (exact-logit reuse guard, session/parking identity).
inline Hash128 omni_request_media_identity(const EmbedOverrideTable& t) noexcept {
    if (t.empty()) return Hash128{};                              // pure text: {0,0}, never hashed
    OmniCanonicalWriter w;
    w.tag("omnireq1");
    w.i32(t.n_overrides); w.i32(static_cast<int32_t>(t.spans.size()));
    w.u64(static_cast<uint64_t>(t.embeds_count()));
    for (const auto& sp : t.spans) {
        w.u8(static_cast<uint8_t>(sp.modality));
        w.hash(omni_span_digest(t, sp, Hash128{}, Hash128{}, 0, INT32_MAX));
    }
    if (t.embeds_data()) w.bytes(t.embeds_data(), static_cast<size_t>(t.n_overrides) * kOmniBytesPerToken);
    return w.finish();
}

// ---------------------------------------------------------------------------
// 6. CPU reference scatter (what the Phase-B2 device kernel must reproduce):
//    native lookup rows [base, base+cm) -> out (cm x dim FP32), then every override
//    position p in [base, base+cm) is overwritten by FP16->FP32 of packed row (p's index).
//    Split-safe (cm <= 2048), nonzero base, final M=1 and 8192-row superbatch all covered.
// ---------------------------------------------------------------------------

// native_lookup(user, absolute_row, dst_float_dim) fills the native embedding row (FP32, dim) or returns false.
using OmniNativeLookup = bool (*)(void* user, int64_t abs_row, float* dst_dim);

inline bool omni_scatter_reference(const EmbedOverrideTable& t, const int64_t* prompt_ids, int n_tokens,
                                   int64_t base_row, int32_t cm, OmniNativeLookup native_lookup, void* user,
                                   float* out, int64_t out_stride, std::string* err = nullptr) {
    auto fail = [&](const char* why) { if (err) *err = std::string("omni scatter: ") + why; return false; };
    if (!prompt_ids || !out || !native_lookup || cm <= 0 || base_row < 0) return fail("bad arguments");
    if (cm > kOmniMaxChunkRows) return fail("cm exceeds 2048-row chunk cap");
    if (base_row + cm > n_tokens) return fail("slice exceeds prompt");
    for (int64_t r = 0; r < cm; ++r) {
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        if (!native_lookup(user, base_row + r, dst)) return fail("native lookup failed");
    }
    if (t.empty()) return true;
    // lower_bound over the sorted positions for [base, base+cm)
    const auto& pos = t.override_seq_pos;
    int32_t lo = 0, hi = t.n_overrides;
    while (lo < hi) { const int32_t mid = (lo + hi) >> 1; if (pos[static_cast<size_t>(mid)] < base_row) lo = mid + 1; else hi = mid; }
    for (int32_t i = lo; i < t.n_overrides && pos[static_cast<size_t>(i)] < base_row + cm; ++i) {
        const int64_t local = static_cast<int64_t>(pos[static_cast<size_t>(i)]) - base_row;
        const uint16_t* src = t.embeds_data() + static_cast<size_t>(i) * kOmniHiddenDim;
        float* dst = out + static_cast<size_t>(local) * static_cast<size_t>(out_stride);
        for (int d = 0; d < kOmniHiddenDim; ++d) dst[d] = fp16_bits_to_f32(src[d]);
    }
    return true;
}

// Row-phase stamping helper for the engine's d_row_phase_flags: media rows are stamped 3 (Vision) /
// 4 (Audio); text rows keep their own text phase (0..2) -- media never advances the text phase.
// Returns the number of stamped rows.
inline int omni_stamp_row_phases(const EmbedOverrideTable& t, uint8_t* row_phase, int n_rows, int64_t base_row) noexcept {
    if (!row_phase || t.empty()) return 0;
    const auto& pos = t.override_seq_pos;
    int32_t lo = 0, hi = t.n_overrides;
    while (lo < hi) { const int32_t mid = (lo + hi) >> 1; if (pos[static_cast<size_t>(mid)] < base_row) lo = mid + 1; else hi = mid; }
    int stamped = 0;
    for (int32_t i = lo; i < t.n_overrides && pos[static_cast<size_t>(i)] < base_row + n_rows; ++i) {
        row_phase[pos[static_cast<size_t>(i)] - base_row] = t.override_phase[static_cast<size_t>(i)];
        ++stamped;
    }
    return stamped;
}

inline bool omni_phase_is_media(uint8_t phase) noexcept { return phase == kOmniPhaseVision || phase == kOmniPhaseAudio; }

// ---------------------------------------------------------------------------
// 7. SHM wire format (one slot = one <= 2048-row chunk), read-only consumer view.
//    Producer (sidecar) publishes: fill payload + row map, set header fields, memory
//    barrier, set flags |= kPublished. Consumer (nefon) mmaps PROT_READ, validates,
//    reads, ACKs (flags |= kAcked) only after the last reader is done.
// ---------------------------------------------------------------------------

enum OmniShmFlags : uint32_t {
    kOmniShmPublished = 1u << 0,
    kOmniShmAcked     = 1u << 1,
    kOmniShmCancelled = 1u << 2,
};

struct alignas(64) OmniShmHeader {
    char     magic[8];            // kOmniShmMagic
    uint32_t version;             // kOmniShmVersion
    uint32_t header_bytes;        // kOmniShmHeaderBytes
    uint32_t dim;                 // kOmniHiddenDim
    uint32_t rows;                // 1..kOmniShmSlotRows
    uint32_t row_bytes;           // kOmniBytesPerToken
    uint64_t payload_bytes;       // rows * row_bytes
    uint32_t slot_index;          // 0..kOmniShmRingSlots-1
    uint32_t flags;               // OmniShmFlags
    uint64_t generation;          // lease generation (stale check)
    uint64_t request_id;          // sidecar request id (0 = none)
    int64_t  publish_steady_ns;   // std::chrono::steady_clock (CLOCK_MONOTONIC on Linux) at publish
    uint8_t  media_hash[16];      // truncated SHA-256 over the payload bytes (producer claim; verify separately)
    uint32_t map_rows;            // kOmniShmSlotRows
    uint32_t reserved0;
    uint8_t  reserved[24];
};
static_assert(sizeof(OmniShmHeader) == 128, "OmniShmHeader must be exactly 128 bytes");
static_assert(alignof(OmniShmHeader) == 64, "OmniShmHeader must be 64-byte aligned");

struct OmniShmExpect {
    uint64_t generation      = 0;                       // required lease generation
    uint64_t request_id      = 0;                       // 0 = do not check
    int64_t  max_age_ns      = kOmniDefaultTimeoutNs;   // <= 0 = do not check
    bool     check_finite    = true;
    bool     verify_hash     = false;                   // recomputes SHA-256 over <= 12 MiB (~10-20 ms)
};

struct OmniShmInfo {
    uint32_t slot_index = 0;
    uint32_t rows       = 0;
    uint32_t dim        = 0;
    uint64_t generation = 0;
    uint64_t request_id = 0;
    int64_t  age_ns     = 0;
    Hash128  media_hash{};        // recomputed (or claimed when verify_hash == false and requested)
    bool     hash_checked = false;
};

class OmniShmSlotView {
public:
    OmniShmSlotView() = default;
    OmniShmSlotView(const OmniShmSlotView&) = delete;
    OmniShmSlotView& operator=(const OmniShmSlotView&) = delete;
    ~OmniShmSlotView() { close(); }

    // Resolves `name` to /dev/shm/<name> when /dev/shm is a directory (WSL2 + native Linux),
    // otherwise to <TMPDIR or /tmp>/<name>. Read-only mmap; never writes to the slot.
    static std::string resolve_path(const std::string& name) {
        if (name.find('/') != std::string::npos) return name;      // explicit path
#if !defined(_WIN32)
        struct stat st;
        if (::stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode)) return std::string("/dev/shm/") + name;
#endif
        return std::string("/tmp/") + name;
    }

    bool open(const std::string& name, std::string* err = nullptr) noexcept {
        close();
#if defined(_WIN32)
        if (err) *err = "omni shm: named shared memory is not supported on native Windows in Phase-A";
        return false;
#else
        if (name.empty()) { if (err) *err = "omni shm: empty slot name"; return false; }
        const std::string path = resolve_path(name);
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { if (err) *err = "omni shm: cannot open '" + path + "': " + std::strerror(errno); return false; }
        struct stat st;
        if (::fstat(fd_, &st) != 0) { if (err) *err = "omni shm: fstat failed: " + std::string(std::strerror(errno)); close(); return false; }
        if (st.st_size < kOmniShmSlotBytes) {
            if (err) *err = "omni shm: slot '" + path + "' is " + std::to_string(st.st_size) + " B, needs >= " + std::to_string(kOmniShmSlotBytes) + " B";
            close(); return false;
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(kOmniShmSlotBytes), PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) { if (err) *err = "omni shm: mmap failed: " + std::string(std::strerror(errno)); close(); return false; }
        base_ = static_cast<const uint8_t*>(p);
        path_ = path;
        return true;
#endif
    }

    void close() noexcept {
#if !defined(_WIN32)
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(kOmniShmSlotBytes)); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        path_.clear();
    }

    bool is_open() const noexcept { return base_ != nullptr; }
    const std::string& path() const noexcept { return path_; }

    const OmniShmHeader* header() const noexcept {
        return base_ ? reinterpret_cast<const OmniShmHeader*>(base_) : nullptr;
    }
    // Bounds-checked row access (FP16 bits, dim elements). Null when out of range.
    const uint16_t* row(uint32_t r) const noexcept {
        const OmniShmHeader* h = header();
        if (!h || r >= rows_valid_) return nullptr;
        return reinterpret_cast<const uint16_t*>(base_ + kOmniShmHeaderBytes) + static_cast<size_t>(r) * kOmniHiddenDim;
    }
    const int32_t* row_map() const noexcept { return base_ ? reinterpret_cast<const int32_t*>(base_ + kOmniShmHeaderBytes + kOmniShmSlotPayloadBytes) : nullptr; }
    uint32_t rows() const noexcept { return rows_valid_; }
    const uint16_t* payload() const noexcept { return base_ ? reinterpret_cast<const uint16_t*>(base_ + kOmniShmHeaderBytes) : nullptr; }

    // Strict validation (magic, version, dim, caps, flags, lease generation, request id, age,
    // finiteness; optional payload hash). On success rows() is set and row(r) is valid.
    bool validate(const OmniShmExpect& ex, OmniShmInfo* info = nullptr, std::string* err = nullptr) noexcept {
        rows_valid_ = 0;
        auto fail = [&](const std::string& why) { if (err) *err = why; return false; };
        const OmniShmHeader* h = header();
        if (!h) return fail("omni shm: slot not open");
        if (std::memcmp(h->magic, kOmniShmMagic, 8) != 0) return fail("omni shm: bad magic");
        if (h->version != kOmniShmVersion) return fail("omni shm: unsupported version " + std::to_string(h->version));
        if (h->header_bytes != static_cast<uint32_t>(kOmniShmHeaderBytes)) return fail("omni shm: header_bytes mismatch");
        if (h->dim != static_cast<uint32_t>(kOmniHiddenDim)) return fail("omni shm: dim != 3072");
        if (h->row_bytes != static_cast<uint32_t>(kOmniBytesPerToken)) return fail("omni shm: row_bytes != 6144");
        if (h->rows == 0 || h->rows > static_cast<uint32_t>(kOmniShmSlotRows)) return fail("omni shm: rows outside [1, 2048]");
        if (h->payload_bytes != static_cast<uint64_t>(h->rows) * kOmniBytesPerToken) return fail("omni shm: payload_bytes mismatch");
        if (h->map_rows != static_cast<uint32_t>(kOmniShmSlotRows)) return fail("omni shm: map_rows != 2048");
        if (h->slot_index >= static_cast<uint32_t>(kOmniShmRingSlots)) return fail("omni shm: slot_index out of range");
        if ((h->flags & kOmniShmCancelled) != 0u) return fail("omni shm: slot cancelled by producer");
        if ((h->flags & kOmniShmPublished) == 0u) return fail("omni shm: slot not published");
        if ((h->flags & kOmniShmAcked) != 0u) return fail("omni shm: slot already acked (stale)");
        if (h->generation != ex.generation) return fail("omni shm: stale lease generation " + std::to_string(h->generation) + " (expected " + std::to_string(ex.generation) + ")");
        if (ex.request_id != 0 && h->request_id != ex.request_id) return fail("omni shm: request_id mismatch");
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t age = now_ns - h->publish_steady_ns;
        if (ex.max_age_ns > 0 && (age < 0 || age > ex.max_age_ns)) return fail("omni shm: publish age " + std::to_string(age) + " ns outside window");
        if (ex.check_finite) {
            std::string fe;
            if (!payload_all_finite(payload(), static_cast<size_t>(h->rows) * kOmniHiddenDim, &fe)) return fail("omni shm: " + fe);
        }
        Hash128 claimed;
        uint64_t hi = 0, lo = 0;
        for (int i = 0; i < 8; ++i) { hi = (hi << 8) | h->media_hash[i]; lo = (lo << 8) | h->media_hash[8 + i]; }
        claimed = Hash128{hi, lo};
        if (info) {
            info->slot_index = h->slot_index; info->rows = h->rows; info->dim = h->dim;
            info->generation = h->generation; info->request_id = h->request_id; info->age_ns = age;
            info->media_hash = claimed; info->hash_checked = false;
        }
        if (ex.verify_hash) {
            const Hash128 got = sha256_trunc_128(payload(), static_cast<size_t>(h->rows) * kOmniBytesPerToken);
            if (info) { info->media_hash = got; info->hash_checked = true; }
            if (!(got == claimed)) return fail("omni shm: payload hash does not match producer claim");
        }
        rows_valid_ = h->rows;
        return true;
    }

    // SHA-256-128 over the published payload rows (independent of validate()).
    Hash128 payload_hash() const noexcept {
        const OmniShmHeader* h = header();
        if (!h || h->rows == 0) return Hash128{};
        return sha256_trunc_128(payload(), static_cast<size_t>(h->rows) * kOmniBytesPerToken);
    }

    // Copy the validated rows into an EmbedOverrideTable owned buffer (checked arithmetic).
    bool copy_rows_to(EmbedOverrideTable* t, std::string* err = nullptr) const noexcept {
        if (!t || rows_valid_ == 0) { if (err) *err = "omni shm: no validated rows"; return false; }
        int64_t bytes = 0;
        if (!EmbedOverrideTable::row_bytes_checked(rows_valid_, &bytes)) { if (err) *err = "omni shm: row byte count overflows"; return false; }
        t->owned_embeds_fp16.assign(reinterpret_cast<const uint16_t*>(payload()), reinterpret_cast<const uint16_t*>(payload()) + static_cast<size_t>(bytes) / 2);
        t->shm_embeds_fp16 = nullptr; t->shm_embeds_count = 0;
        return true;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    std::string path_;
    uint32_t rows_valid_ = 0;
};

// Lease / request state machine: Pending (rows validated, not yet committed) -> Committed
// (prefill committed by the engine) | Cancelled (request aborted, rows never used) -> Released.
enum class OmniLeaseState : uint8_t { Released = 0, Pending = 1, Committed = 2, Cancelled = 3 };

struct OmniShmLease {
    uint32_t      slot_index = 0;
    uint64_t      generation = 0;
    uint64_t      request_id = 0;
    uint32_t      rows       = 0;
    OmniLeaseState state     = OmniLeaseState::Released;
    Hash128       media_hash{};      // producer claim (or verified digest when verify_hash was set)
};

class OmniShmRingReader {
public:
    // Opens slot `slot_index` of ring `ring_name` ("<ring>_<idx>") and validates it against `ex`.
    // Returns a Pending lease on success; *err explains every rejection (stale, oversize, malformed...).
    OmniShmLease acquire(const std::string& ring_name, uint32_t slot_index, const OmniShmExpect& ex,
                         std::string* err = nullptr) {
        OmniShmLease lease;
        if (slot_index >= static_cast<uint32_t>(kOmniShmRingSlots)) { if (err) *err = "omni shm: slot index out of range"; return lease; }
        OmniShmSlotView view;
        if (!view.open(ring_name + "_" + std::to_string(slot_index), err)) return lease;
        OmniShmInfo info;
        if (!view.validate(ex, &info, err)) return lease;
        lease.slot_index = info.slot_index; lease.generation = info.generation; lease.request_id = info.request_id;
        lease.rows = info.rows; lease.media_hash = info.media_hash; lease.state = OmniLeaseState::Pending;
        return lease;
    }
    // Acknowledge after the last reader is done (Phase-B2 calls this after the H2D copy completes).
    static void release(OmniShmLease* lease, OmniLeaseState final_state = OmniLeaseState::Released) noexcept {
        if (!lease) return;
        lease->state = (final_state == OmniLeaseState::Cancelled) ? OmniLeaseState::Cancelled : OmniLeaseState::Released;
    }
};

// Per-request media state: pending vs committed, cancellation.
class OmniRequestMediaState {
public:
    void begin_pending(const OmniShmLease& lease) { std::lock_guard<std::mutex> lk(m_); lease_ = lease; cancelled_ = false; }
    bool commit() { std::lock_guard<std::mutex> lk(m_); if (cancelled_ || lease_.state != OmniLeaseState::Pending) return false; lease_.state = OmniLeaseState::Committed; return true; }
    void cancel() { std::lock_guard<std::mutex> lk(m_); cancelled_ = true; if (lease_.state == OmniLeaseState::Pending) lease_.state = OmniLeaseState::Cancelled; }
    bool cancelled() const { std::lock_guard<std::mutex> lk(m_); return cancelled_; }
    OmniLeaseState state() const { std::lock_guard<std::mutex> lk(m_); return lease_.state; }
    OmniShmLease lease() const { std::lock_guard<std::mutex> lk(m_); return lease_; }
private:
    mutable std::mutex m_;
    OmniShmLease lease_;
    bool cancelled_ = false;
};

// ---------------------------------------------------------------------------
// 8. Typed JSON content parts (OpenAI chat + Anthropic messages) and the media policy.
//    Walkers never throw; the renderer/server call omni_decide_media() and turn a
//    rejection into HTTP 400. An empty log is always Allow.
// ---------------------------------------------------------------------------

enum class OmniPartKind : uint8_t {
    Unknown = 0,
    ImageUrl,        // OpenAI image_url
    ImageData,       // Anthropic image (base64)
    InputAudio,      // OpenAI input_audio
    AudioRef,        // Anthropic audio
    VideoUrl,        // OpenAI video_url
    VideoData,       // Anthropic video
    VideoReference,  // input_video_reference (V-JEPA 2.1 sidecar handle)
    InputsEmbeds,    // inputs_embeds SHM descriptor handoff
};

struct OmniShmDescriptor {
    std::string name;              // slot or ring name (resolved by OmniShmSlotView::resolve_path)
    uint64_t    generation = 0;    // lease generation
    int32_t     rows       = 0;    // 1..2048
    int32_t     dim        = kOmniHiddenDim;
    uint64_t    byte_offset = kOmniShmHeaderBytes;   // payload start; anything else is rejected
};

struct OmniMediaPart {
    OmniPartKind                   kind = OmniPartKind::Unknown;
    OmniModality                   modality = OmniModality::VisionImage;
    std::string                    type_str;         // raw "type"
    std::string                    source_url;       // http(s) URL when remote (never fetched by nefon)
    bool                           source_is_data = false;
    std::string                    media_type;       // mime type if present
    int32_t                        embed_count = 0;  // declared placeholder rows
    int32_t                        seq_len    = 0;
    std::optional<OmniShmDescriptor> shm;            // inputs_embeds handoff
    nlohmann::json                 meta = nlohmann::json::object();   // typed meta (VisionSpanMeta/AudioSpanMeta fields)
    size_t                         message_index = 0;
    size_t                         part_index    = 0;
    bool                           nested_in_tool_result = false;
};

struct OmniMediaLog {
    std::vector<OmniMediaPart> parts;
    bool has_media() const noexcept { return !parts.empty(); }
    void add(OmniMediaPart p) { parts.push_back(std::move(p)); }
    // Identity over the typed parts (both hash halves in order; length-delimited strings).
    Hash128 identity() const {
        if (parts.empty()) return Hash128{};
        OmniCanonicalWriter w;
        w.tag("omnipart1");
        w.u64(parts.size());
        for (const auto& p : parts) {
            w.u8(static_cast<uint8_t>(p.kind)); w.u8(static_cast<uint8_t>(p.modality));
            w.bytes(p.type_str.data(), p.type_str.size());
            w.bytes(p.source_url.data(), p.source_url.size());
            w.u8(p.source_is_data ? 1u : 0u);
            w.bytes(p.media_type.data(), p.media_type.size());
            w.i32(p.embed_count); w.i32(p.seq_len);
            w.u64(p.message_index); w.u64(p.part_index); w.u8(p.nested_in_tool_result ? 1u : 0u);
            if (p.shm) {
                w.u8(1u); w.bytes(p.shm->name.data(), p.shm->name.size());
                w.u64(p.shm->generation); w.i32(p.shm->rows); w.i32(p.shm->dim); w.u64(p.shm->byte_offset);
            } else {
                w.u8(0u);
            }
            const std::string m = p.meta.dump();
            w.bytes(m.data(), m.size());
        }
        return w.finish();
    }
};

enum class OmniMediaVerdict : uint8_t { Allow = 0, RejectDisabled = 1, RejectNotIntegrated = 2, RejectMalformed = 3 };

struct OmniMediaDecision {
    OmniMediaVerdict verdict = OmniMediaVerdict::Allow;
    std::string     message;      // empty when Allow
    Hash128         identity{};   // {0,0} when Allow (pure text)
};

inline bool omni_enabled() noexcept {
    const char* e = std::getenv("NEFON_OMNI_ENABLE");
    return e && e[0] && e[0] != '0' && e[0] != 'n' && e[0] != 'N' && e[0] != 'f' && e[0] != 'F';
}
inline bool omni_strict_seed_hash() noexcept {
    const char* e = std::getenv("NEFON_OMNI_STRICT_SEED_HASH");
    return e && e[0] && e[0] != '0' && e[0] != 'n' && e[0] != 'N' && e[0] != 'f' && e[0] != 'F';
}

// Policy: no media -> Allow (identity {0,0}, nothing hashed). Media + NEFON_OMNI_ENABLE unset/0 ->
// RejectDisabled. Media + enabled but the descriptor is malformed -> RejectMalformed. Media + enabled
// and well-formed -> RejectNotIntegrated until Phase-B2 wires eval_prefill_omni (never placeholders).
inline OmniMediaDecision omni_decide_media(const OmniMediaLog& log) {
    OmniMediaDecision d;
    if (!log.has_media()) return d;
    d.identity = log.identity();
    if (!omni_enabled()) {
        d.verdict = OmniMediaVerdict::RejectDisabled;
        d.message = "multimodal content (" + std::to_string(log.parts.size()) + " media part(s), first type '" +
                    log.parts.front().type_str + "') requires NEFON_OMNI_ENABLE=1; text-only requests are unaffected";
        return d;
    }
    for (const auto& p : log.parts) {
        if (p.kind == OmniPartKind::InputsEmbeds) {
            if (!p.shm || p.shm->name.empty() || p.shm->rows <= 0 || p.shm->rows > kOmniShmSlotRows ||
                p.shm->dim != kOmniHiddenDim || p.shm->byte_offset != static_cast<uint64_t>(kOmniShmHeaderBytes)) {
                d.verdict = OmniMediaVerdict::RejectMalformed;
                d.message = "inputs_embeds descriptor is malformed (name/rows<=2048/dim=3072/byte_offset=128 required)";
                return d;
            }
        } else if (p.kind == OmniPartKind::Unknown) {
            d.verdict = OmniMediaVerdict::RejectMalformed;
            d.message = "unsupported content part type '" + p.type_str + "'";
            return d;
        } else if (p.embed_count <= 0) {
            d.verdict = OmniMediaVerdict::RejectMalformed;
            d.message = "media part type '" + p.type_str + "' lacks a positive embed_count";
            return d;
        }
    }
    d.verdict = OmniMediaVerdict::RejectNotIntegrated;
    d.message = "omni inputs_embeds prefill is not integrated in this build (Wave-56 Phase-B2 pending); refusing to substitute placeholder embeddings";
    return d;
}

inline OmniModality omni_modality_from_string(const std::string& s) noexcept {
    if (s == "audio" || s == "audio_speech" || s == "input_audio") return OmniModality::AudioSpeech;
    if (s == "vision_video" || s == "video" || s == "video_url") return OmniModality::VisionVideo;
    if (s == "vision_motion" || s == "video_reference" || s == "input_video_reference") return OmniModality::VisionMotion;
    return OmniModality::VisionImage;
}

// Parses {"name": "...", "generation": N, "rows": N, "dim": 3072, "byte_offset": 128} (dim/byte_offset optional).
inline bool omni_parse_shm_descriptor(const nlohmann::json& j, OmniShmDescriptor* out, std::string* err) {
    if (!j.is_object()) { if (err) *err = "shm descriptor must be an object"; return false; }
    OmniShmDescriptor d;
    d.name = j.value("name", std::string());
    if (d.name.empty() || d.name.size() > 128 || d.name.find("..") != std::string::npos) { if (err) *err = "shm descriptor name is empty, too long or contains '..'"; return false; }
    if (!j.contains("generation") || !j["generation"].is_number_unsigned()) { if (err) *err = "shm descriptor needs an unsigned 'generation'"; return false; }
    d.generation = j["generation"].get<uint64_t>();
    if (!j.contains("rows") || !j["rows"].is_number_integer()) { if (err) *err = "shm descriptor needs an integer 'rows'"; return false; }
    const int64_t rows = j["rows"].get<int64_t>();
    if (rows <= 0 || rows > kOmniShmSlotRows) { if (err) *err = "shm descriptor rows outside [1, 2048]"; return false; }
    d.rows = static_cast<int32_t>(rows);
    if (j.contains("dim")) { if (!j["dim"].is_number_integer() || j["dim"].get<int64_t>() != kOmniHiddenDim) { if (err) *err = "shm descriptor dim must be 3072"; return false; } }
    if (j.contains("byte_offset")) { if (!j["byte_offset"].is_number_unsigned() || j["byte_offset"].get<uint64_t>() != static_cast<uint64_t>(kOmniShmHeaderBytes)) { if (err) *err = "shm descriptor byte_offset must be 128"; return false; } }
    *out = d;
    return true;
}

// Classifies one OpenAI-style content part. Returns true for media (fills *out), false for text/unknown.
inline bool omni_classify_openai_part(const nlohmann::json& part, OmniMediaPart* out) {
    if (!part.is_object() || !out) return false;
    const std::string type = part.value("type", std::string());
    OmniMediaPart p;
    p.type_str = type;
    if (type == "image_url") {
        p.kind = OmniPartKind::ImageUrl; p.modality = OmniModality::VisionImage;
        if (part.contains("image_url") && part["image_url"].is_object()) {
            p.source_url = part["image_url"].value("url", std::string());
            p.source_is_data = p.source_url.rfind("data:", 0) == 0;
        }
    } else if (type == "input_audio") {
        p.kind = OmniPartKind::InputAudio; p.modality = OmniModality::AudioSpeech;
        if (part.contains("input_audio") && part["input_audio"].is_object()) {
            p.source_url = part["input_audio"].value("data", std::string());
            p.source_is_data = true;
            p.media_type = part["input_audio"].value("format", std::string());
        }
    } else if (type == "video_url") {
        p.kind = OmniPartKind::VideoUrl; p.modality = OmniModality::VisionVideo;
        if (part.contains("video_url") && part["video_url"].is_object()) p.source_url = part["video_url"].value("url", std::string());
    } else if (type == "input_video_reference" || type == "video_reference") {
        p.kind = OmniPartKind::VideoReference; p.modality = OmniModality::VisionMotion;   // V-JEPA 2.1 reference
        if (part.contains("handle")) p.source_url = part["handle"].is_string() ? part["handle"].get<std::string>() : std::string();
        if (part.contains("video_read_handle")) p.meta["video_read_handle"] = part["video_read_handle"];
    } else if (type == "inputs_embeds") {
        p.kind = OmniPartKind::InputsEmbeds;
        p.modality = omni_modality_from_string(part.value("modality", std::string("vision_image")));
        p.embed_count = part.value("embed_count", 0);
        p.seq_len = part.value("seq_len", p.embed_count);
        if (part.contains("meta") && part["meta"].is_object()) p.meta = part["meta"];
        std::string derr;
        OmniShmDescriptor d;
        if (part.contains("shm") && omni_parse_shm_descriptor(part["shm"], &d, &derr)) p.shm = d;
        else if (part.contains("shm")) p.meta["shm_error"] = derr;
    } else {
        return false;   // text / refusal / unknown non-media object: handled by the caller as before
    }
    p.embed_count = (std::max)(p.embed_count, 0);
    p.seq_len = p.seq_len > 0 ? p.seq_len : p.embed_count;
    *out = std::move(p);
    return true;
}

// Classifies one Anthropic content block (image / audio / video / video_reference / inputs_embeds).
inline bool omni_classify_anthropic_block(const nlohmann::json& block, OmniMediaPart* out) {
    if (!block.is_object() || !out) return false;
    const std::string type = block.value("type", std::string());
    OmniMediaPart p;
    p.type_str = type;
    if (type == "image") {
        p.kind = OmniPartKind::ImageData; p.modality = OmniModality::VisionImage;
        if (block.contains("source") && block["source"].is_object()) {
            const auto& s = block["source"];
            const std::string st = s.value("type", std::string());
            if (st == "url") p.source_url = s.value("url", std::string());
            else if (st == "base64") { p.source_is_data = true; p.media_type = s.value("media_type", std::string()); }
        }
    } else if (type == "audio") {
        p.kind = OmniPartKind::AudioRef; p.modality = OmniModality::AudioSpeech;
        if (block.contains("source") && block["source"].is_object()) {
            const auto& s = block["source"];
            p.source_is_data = s.value("type", std::string()) == "base64";
            p.media_type = s.value("media_type", std::string());
        }
    } else if (type == "video") {
        p.kind = OmniPartKind::VideoData; p.modality = OmniModality::VisionVideo;
        if (block.contains("source") && block["source"].is_object()) {
            const auto& s = block["source"];
            if (s.value("type", std::string()) == "url") p.source_url = s.value("url", std::string()); else p.source_is_data = true;
        }
    } else if (type == "input_video_reference" || type == "video_reference") {
        p.kind = OmniPartKind::VideoReference; p.modality = OmniModality::VisionMotion;
        if (block.contains("handle")) p.source_url = block["handle"].is_string() ? block["handle"].get<std::string>() : std::string();
    } else if (type == "inputs_embeds") {
        p.kind = OmniPartKind::InputsEmbeds;
        p.modality = omni_modality_from_string(block.value("modality", std::string("vision_image")));
        p.embed_count = block.value("embed_count", 0);
        p.seq_len = block.value("seq_len", p.embed_count);
        if (block.contains("meta") && block["meta"].is_object()) p.meta = block["meta"];
        OmniShmDescriptor d;
        std::string derr;
        if (block.contains("shm") && omni_parse_shm_descriptor(block["shm"], &d, &derr)) p.shm = d;
        else if (block.contains("shm")) p.meta["shm_error"] = derr;
    } else {
        return false;   // text / tool_use / tool_result / thinking / redacted_thinking / document: not media here
    }
    *out = std::move(p);
    return true;
}

// Walks a message `content` (string | array of parts) and returns its text serialization exactly as
// the legacy renderer did (string parts + {"text"} parts), recording media parts into `log`.
inline std::string omni_content_to_text(const nlohmann::json& v, size_t message_index, OmniMediaLog* log) {
    if (v.is_null()) return std::string();
    if (v.is_string()) return v.get<std::string>();
    if (!v.is_array()) return v.dump();
    std::string acc;
    for (size_t i = 0; i < v.size(); ++i) {
        const auto& part = v[static_cast<size_t>(i)];
        if (part.is_string()) { acc += part.get<std::string>(); continue; }
        if (part.is_object() && part.contains("text") && part["text"].is_string()) { acc += part["text"].get<std::string>(); continue; }
        if (log) {
            OmniMediaPart mp;
            if (omni_classify_openai_part(part, &mp)) { mp.message_index = message_index; mp.part_index = i; log->add(std::move(mp)); }
        }
    }
    return acc;
}

// Walks Anthropic `messages` (typed blocks), including media nested inside tool_result.content arrays
// and assistant/user content arrays. String content is skipped (no media possible).
inline void omni_scan_anthropic_messages(const nlohmann::json& messages, OmniMediaLog* log) {
    if (!log || !messages.is_array()) return;
    for (size_t mi = 0; mi < messages.size(); ++mi) {
        const auto& m = messages[mi];
        if (!m.is_object() || !m.contains("content")) continue;
        std::function<void(const nlohmann::json&, bool)> walk = [&](const nlohmann::json& content, bool nested) {
            if (!content.is_array()) return;
            for (size_t i = 0; i < content.size(); ++i) {
                const auto& b = content[static_cast<size_t>(i)];
                if (!b.is_object()) continue;
                OmniMediaPart mp;
                if (omni_classify_anthropic_block(b, &mp)) {
                    mp.message_index = mi; mp.part_index = i; mp.nested_in_tool_result = nested;
                    log->add(std::move(mp));
                    continue;
                }
                if (b.value("type", std::string()) == "tool_result" && b.contains("content")) walk(b["content"], true);
            }
        };
        walk(m["content"], false);
    }
}

// Thread-local summary of the last top-level render (set by the chat renderer).
struct OmniRenderMediaSummary {
    int      media_parts = 0;
    Hash128  identity{};
    bool     has_media() const noexcept { return media_parts > 0; }
};
inline OmniRenderMediaSummary& omni_last_render_media() noexcept {
    static thread_local OmniRenderMediaSummary s;
    return s;
}
inline void omni_set_last_render_media(const OmniRenderMediaSummary& s) noexcept { omni_last_render_media() = s; }

// RAII: the outermost scope in a thread resets the summary on entry and publishes it on exit.
class OmniRenderScope {
public:
    OmniRenderScope() { if (depth()++ == 0) omni_set_last_render_media(OmniRenderMediaSummary{}); }
    ~OmniRenderScope() { if (--depth() == 0) omni_set_last_render_media(OmniRenderMediaSummary{media_parts_, identity_}); }
    OmniRenderScope(const OmniRenderScope&) = delete;
    OmniRenderScope& operator=(const OmniRenderScope&) = delete;
    // Called by the renderer for every message content it walks.
    void note(const OmniMediaLog& log) {
        if (!log.has_media()) return;
        media_parts_ += static_cast<int>(log.parts.size());
        OmniCanonicalWriter w; w.tag("omnirend1"); w.hash(identity_); w.hash(log.identity());
        identity_ = w.finish();
    }
private:
    static int& depth() { static thread_local int d = 0; return d; }
    int      media_parts_ = 0;
    Hash128  identity_{};
};

} // namespace omni
} // namespace nemochonk
} // namespace hf
