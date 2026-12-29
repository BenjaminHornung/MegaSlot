// Wave-56 Phase-A: Omni inputs_embeds CPU tests (HIP-free, 0% GPU).
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include -Inefon/third_party -Inefon/csrc nefon/tests/test_omni_inputs_embeds_cpu.cpp -o /tmp/test_omni_inputs_embeds_cpu
// Also built with -fsanitize=address,undefined in the Phase-A gate.
#include "nemochonk_omni_shm.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;
std::string e_placeholder;   // scratch for descriptor error strings

#define CHECK(...) omni_check_(__VA_ARGS__, __FILE__, __LINE__)

inline void omni_check_(bool cond, const char* msg, const char* file, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg);
    }
}

using hf::Hash128;
using namespace hf::nemochonk::omni;

// ---------------------------------------------------------------------------
// Fixture: a valid table with one vision span ([IMG] x 729 then [IMG_END]) and one
// audio span ([BEGIN_AUDIO], [AUDIO] x 160) inside a prompt of text tokens.
// ---------------------------------------------------------------------------

struct Fixture {
    std::vector<int64_t> ids;
    EmbedOverrideTable t;
};

Fixture make_fixture(int n_tokens, int img_start, int img_count, int audio_start, int audio_count, uint16_t fill = 0x3c00) {
    Fixture f;
    f.ids.assign(static_cast<size_t>(n_tokens), 1000);   // text tokens
    for (int i = 0; i < img_count; ++i) f.ids[static_cast<size_t>(img_start + i)] = kOmniTokImg;
    if (img_start + img_count < n_tokens) f.ids[static_cast<size_t>(img_start + img_count)] = kOmniTokImgEnd;
    if (audio_start > 0) f.ids[static_cast<size_t>(audio_start - 1)] = kOmniTokBeginAudio;
    for (int i = 0; i < audio_count; ++i) f.ids[static_cast<size_t>(audio_start + i)] = kOmniTokAudio;

    EmbedOverrideTable& t = f.t;
    t.n_overrides = img_count + audio_count;
    int64_t off = 0;
    MultimodalSpan vs;
    vs.modality = OmniModality::VisionImage; vs.seq_start = img_start; vs.seq_len = img_count + 1;   // + [IMG_END]
    vs.embed_offset = 0; vs.embed_count = img_count; vs.meta_index = 0; vs.lora_phase_id = kOmniPhaseVision;
    VisionSpanMeta vm;
    vm.seq_start = img_start; vm.seq_len = vs.seq_len; vm.embed_count = img_count; vm.grid_t = 1; vm.grid_h = 27; vm.grid_w = 27;
    vm.encoder_id = kOmniEncoderPixtralInt8; vm.mode_flags = 0x2u; vm.frame_ts_ms = -1; vm.content_hash = Hash128{1, 2}; vm.projector_hash = Hash128{3, 4};
    MultimodalSpan as;
    as.modality = OmniModality::AudioSpeech; as.seq_start = audio_start; as.seq_len = audio_count;
    as.embed_offset = img_count; as.embed_count = audio_count; as.meta_index = 0; as.lora_phase_id = kOmniPhaseAudio;
    AudioSpanMeta am;
    am.seq_start = audio_start; am.seq_len = audio_count; am.content_hash = Hash128{5, 6}; am.branch_a_proj_hash = Hash128{7, 8}; am.branch_b_proj_hash = Hash128{9, 10};
    am.chunk_ts_ms = 1234;
    t.spans = {vs, as};
    t.vision_spans = {vm};
    t.audio_spans = {am};
    t.owned_embeds_fp16.assign(static_cast<size_t>(t.n_overrides) * kOmniHiddenDim, fill);
    for (int i = 0; i < img_count; ++i) { t.override_seq_pos.push_back(img_start + i); t.override_phase.push_back(kOmniPhaseVision); }
    for (int i = 0; i < audio_count; ++i) { t.override_seq_pos.push_back(audio_start + i); t.override_phase.push_back(kOmniPhaseAudio); }
    (void)off;
    return f;
}

void test_fp16() {
    CHECK(f32_to_fp16_bits_rne(1.0f) == 0x3C00u, "fp16 1.0");
    CHECK(f32_to_fp16_bits_rne(-0.5f) == 0xB800u, "fp16 -0.5");
    CHECK(f32_to_fp16_bits_rne(65504.0f) == 0x7BFFu, "fp16 max finite");
    CHECK(f32_to_fp16_bits_rne(-0.0f) == 0x8000u, "fp16 -0");
    CHECK(std::ldexp(1.0f, -24) == fp16_bits_to_f32(0x0001u), "fp16 subnormal 2^-24");
    CHECK(fp16_bits_to_f32(0x3C00u) == 1.0f && fp16_bits_to_f32(0xB800u) == -0.5f && fp16_bits_to_f32(0x7BFFu) == 65504.0f, "fp16 decode");
    CHECK(f32_to_fp16_bits_rne(std::numeric_limits<float>::infinity()) == 0x7C00u, "fp16 Inf encodes as Inf");
    const uint16_t nan16 = f32_to_fp16_bits_rne(std::numeric_limits<float>::quiet_NaN());
    CHECK(!fp16_bits_finite(nan16) && !fp16_bits_finite(0x7C00u) && !fp16_bits_finite(0xFC00u), "NaN/Inf detected as non-finite");
    CHECK(fp16_bits_finite(0x7BFFu) && fp16_bits_finite(0x0001u) && fp16_bits_finite(0x8000u), "finite incl. subnormal/-0");
    // round-half-even at the fp16 midpoint 1 + 2^-11 (0x3C01 exactly when even tie rounds down... 1.0 + 2^-11 -> tie -> even = 0x3C00)
    CHECK(f32_to_fp16_bits_rne(1.0f + std::ldexp(1.0f, -11)) == 0x3C00u, "fp16 RNE tie to even");
    CHECK(f32_to_fp16_bits_rne(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x3C02u, "fp16 RNE above tie");
    CHECK(f32_to_fp16_bits_rne(1e-8f) == 0x0000u, "fp16 underflow -> +0");
    const uint16_t bad[2] = {0x3C00u, 0x7E00u};
    std::string err;
    CHECK(!payload_all_finite(bad, 2, &err) && err.find("index 1") != std::string::npos, "payload finite check reports first bad index");
    CHECK(payload_all_finite(nullptr, 10), "null payload is trivially finite");
}

void test_validate() {
    const Fixture f = make_fixture(2048, 100, 729, 1100, 160);
    std::string e;
    CHECK(f.t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "valid table validates");
    EmbedOverrideTable t = f.t;

    t = f.t; t.override_seq_pos[5] = t.override_seq_pos[4];
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("strictly increasing") != std::string::npos, "duplicate position rejected");
    t = f.t; std::swap(t.override_seq_pos[1], t.override_seq_pos[2]);
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "unsorted positions rejected");
    t = f.t; t.override_seq_pos.back() = 2048; t.spans[1].seq_start = 3000; t.audio_spans[0].seq_start = 3000;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("out of bounds") != std::string::npos, "out-of-bounds position rejected");
    t = f.t; t.spans[0].seq_len = 5000;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("exceeds prompt") != std::string::npos, "span beyond prompt rejected");
    t = f.t; t.spans[0].embed_count = 728;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "embed_count mismatch rejected");
    t = f.t; t.override_phase[0] = kOmniPhaseAudio;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("not [AUDIO]") != std::string::npos, "phase/token mismatch rejected");
    t = f.t; t.spans[0].meta_index = 3;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("meta_index out of range") != std::string::npos, "bad meta index rejected");
    t = f.t; t.audio_spans[0].branch_mask = static_cast<AudioBranchMask>(0);
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("branch_mask == 0") != std::string::npos, "branch_mask 0 rejected");
    t = f.t; t.audio_spans[0].branch_mask = AudioBranchMask::AcousticOnly; t.audio_spans[0].branch_b_encoder_id = 0;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "AcousticOnly without B encoder rejected");
    t = f.t; t.vision_spans[0].projector_hash = Hash128{};
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("projector_hash") != std::string::npos, "missing projector hash rejected");
    t = f.t; t.vision_spans[0].encoder_id = 0;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "encoder_id 0 rejected");
    t = f.t; t.owned_embeds_fp16[7 * kOmniHiddenDim + 3] = 0x7C00u;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("non-finite") != std::string::npos, "non-finite payload rejected");
    t = f.t; t.owned_embeds_fp16.resize(100);
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("whole number of rows") != std::string::npos, "truncated (non-multiple) buffer rejected");
    t = f.t; t.owned_embeds_fp16.resize((t.n_overrides - 1) * kOmniHiddenDim);
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("shorter") != std::string::npos, "short buffer rejected");
    t = f.t; t.n_overrides = kOmniMaxMediaTokens + 1;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("[0, kOmniMaxMediaTokens]") != std::string::npos, "n_overrides > kOmniMaxMediaTokens rejected");
    t = f.t; t.shm_embeds_fp16 = t.owned_embeds_fp16.data(); t.shm_embeds_count = t.owned_embeds_fp16.size(); t.n_overrides = kOmniShmSlotRows + 1;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("[0, 2048]") != std::string::npos, "SHM n_overrides > 2048 rejected");
    t = f.t; t.hidden_dim = 4096;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "hidden_dim mismatch rejected");
    t = f.t; t.shm_embeds_fp16 = t.owned_embeds_fp16.data(); t.shm_embeds_count = t.owned_embeds_fp16.size() - 8;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("explicit SHM buffer length") != std::string::npos, "SHM length mismatch rejected");
    t = f.t; t.shm_embeds_fp16 = t.owned_embeds_fp16.data(); t.shm_embeds_count = t.owned_embeds_fp16.size();
    CHECK(t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "zero-copy SHM view validates when the length is explicit");
    t = f.t; t.spans[1].embed_offset = 700;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("contiguous") != std::string::npos, "non-contiguous packed rows rejected");
    t = f.t; std::swap(t.spans[0], t.spans[1]);
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "unsorted spans rejected");
    t = f.t; t.spans.pop_back();
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("cover every override") != std::string::npos, "uncovered rows rejected");
    t = f.t; t.override_phase[3] = 5;
    CHECK(!t.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("invalid override phase") != std::string::npos, "phase 5 rejected");
    // wide token embedding (position holds a text token instead of [IMG]) is rejected
    t = f.t;
    std::vector<int64_t> ids2 = f.ids; ids2[100] = 42;
    CHECK(!t.validate(ids2.data(), 2048, kOmniTokImg, kOmniTokAudio, &e) && e.find("not [IMG]") != std::string::npos, "wide token embedding position rejected");
    CHECK(!t.validate(nullptr, 2048, kOmniTokImg, kOmniTokAudio, &e), "null prompt rejected");
    EmbedOverrideTable empty;
    CHECK(empty.validate(f.ids.data(), 2048, kOmniTokImg, kOmniTokAudio, &e), "empty table validates (pure text)");
    int64_t bytes = 0;
    CHECK(EmbedOverrideTable::row_bytes_checked(2048, &bytes) && bytes == 2048 * 6144, "checked row bytes 2048");
    CHECK(!EmbedOverrideTable::row_bytes_checked(INT64_MAX, &bytes) && !EmbedOverrideTable::row_bytes_checked(-1, &bytes), "checked row bytes overflow");
}

// Independent reference: native row = token id as float; override row = FP16->F32 of the packed row.
bool native_lookup(void* user, int64_t abs_row, float* dst) {
    const auto* ids = static_cast<const std::vector<int64_t>*>(user);
    if (abs_row < 0 || abs_row >= static_cast<int64_t>(ids->size())) return false;
    for (int d = 0; d < kOmniHiddenDim; ++d) dst[d] = static_cast<float>((*ids)[static_cast<size_t>(abs_row)]) + 0.25f * d;
    return true;
}

std::vector<float> naive_reference(const EmbedOverrideTable& t, const std::vector<int64_t>& ids, int64_t base, int32_t cm) {
    std::vector<float> out(static_cast<size_t>(cm) * kOmniHiddenDim, 0.0f);
    for (int64_t r = 0; r < cm; ++r) {
        (void)native_lookup(const_cast<std::vector<int64_t>*>(&ids), base + r, out.data() + static_cast<size_t>(r) * kOmniHiddenDim);
        const int64_t abs = base + r;
        for (int i = 0; i < t.n_overrides; ++i) {
            if (t.override_seq_pos[static_cast<size_t>(i)] == abs) {
                for (int d = 0; d < kOmniHiddenDim; ++d) {
                    out[static_cast<size_t>(r) * kOmniHiddenDim + static_cast<size_t>(d)] = fp16_bits_to_f32(t.embeds_data()[static_cast<size_t>(i) * kOmniHiddenDim + static_cast<size_t>(d)]);
                }
            }
        }
    }
    return out;
}

void compare_scatter(const Fixture& f, int64_t base, int32_t cm) {
    std::vector<float> got(static_cast<size_t>(cm) * kOmniHiddenDim, -1.0f);
    std::string e;
    CHECK(omni_scatter_reference(f.t, f.ids.data(), static_cast<int>(f.ids.size()), base, cm, &native_lookup,
                                const_cast<void*>(static_cast<const void*>(&f.ids)), got.data(), kOmniHiddenDim, &e),
          "scatter reference succeeds");
    const std::vector<float> ref = naive_reference(f.t, f.ids, base, cm);
    CHECK(got == ref, "scatter == independent reference");
}

void test_scatter_reference() {
    // 8192-token superbatch: spans at 3000..3728 (vision) and 5000..5159 (audio).
    const Fixture f = make_fixture(8192, 3000, 729, 5000, 160, 0x3C00);
    for (int64_t base = 0; base < 8192; base += 2048) compare_scatter(f, base, 2048);   // whole superbatch in 4 chunks
    compare_scatter(f, 2048, 256);
    compare_scatter(f, 4096, 512);
    compare_scatter(f, 2999, 2);            // straddles the span start
    compare_scatter(f, 3727, 2);            // straddles [IMG_END] (structural token keeps native)
    compare_scatter(f, 8191, 1);            // final M=1
    // 2049 rows split as 2048 + 1 around a span placed at the boundary
    const Fixture g = make_fixture(4096, 2047, 3, 3000, 2, 0x4000);
    compare_scatter(g, 0, 2048);            // rows 0..2047 (first [IMG] at 2047)
    compare_scatter(g, 2048, 1);            // rows 2048 ([IMG] x2)
    std::string e;
    std::vector<float> dummy(static_cast<size_t>(2049) * kOmniHiddenDim, 0.0f);
    CHECK(!omni_scatter_reference(g.t, g.ids.data(), 4096, 0, 2049, &native_lookup, const_cast<void*>(static_cast<const void*>(&g.ids)), dummy.data(), kOmniHiddenDim, &e)
          && e.find("2048-row chunk cap") != std::string::npos, "scatter rejects cm > 2048");
    CHECK(!omni_scatter_reference(g.t, g.ids.data(), 4096, 4090, 10, &native_lookup, const_cast<void*>(static_cast<const void*>(&g.ids)), dummy.data(), kOmniHiddenDim, &e)
          && e.find("exceeds prompt") != std::string::npos, "scatter rejects slice beyond prompt");
    // Text-only table: pure native rows, nothing hashed.
    EmbedOverrideTable empty;
    std::vector<float> a(static_cast<size_t>(4) * kOmniHiddenDim), b(static_cast<size_t>(4) * kOmniHiddenDim);
    CHECK(omni_scatter_reference(empty, f.ids.data(), 8192, 10, 4, &native_lookup, const_cast<void*>(static_cast<const void*>(&f.ids)), a.data(), kOmniHiddenDim, &e), "empty table scatter");
    CHECK(a == naive_reference(empty, f.ids, 10, 4), "empty table scatter == native");
    // Out-of-order positions must not be silently accepted by lower_bound (validate() rejects them; scatter assumes a validated table).
}

void test_identity() {
    // FIPS 180-4 vector: SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 003161a3 96177a9c b410ff61 f20015ad
    const Hash128 abc = sha256_trunc_128("abc", 3);
    CHECK(abc.hi == 0xba7816bf8f01cfeaULL && abc.lo == 0x414140de5dae2223ULL, "SHA-256 truncation: hi = BE bytes 0..7, lo = BE bytes 8..15");
    {
        // Exact vector with hi = bytes[0..7], lo = bytes[8..15] per plan W55 §3.
        const auto d = hf::nemochonk::mem100m::compute_sha256(reinterpret_cast<const uint8_t*>("abc"), 3);
        uint64_t hi = 0, lo = 0;
        for (int i = 0; i < 8; ++i) { hi = (hi << 8) | d[i]; lo = (lo << 8) | d[8 + i]; }
        CHECK(sha256_trunc_128("abc", 3) == Hash128{hi, lo}, "trunc_128 == big-endian bytes 0..7 then 8..15");
        CHECK(sha256_trunc_128("abc", 3).hi == 0xba7816bf8f01cfeaULL, "known vector hi");
    }

    EmbedOverrideTable empty;
    CHECK(omni_request_media_identity(empty).is_zero(), "empty table identity is {0,0} (never hashed)");
    const auto dz0 = omni_block_digests(empty, 4096);
    CHECK(dz0.size() == 16 && std::all_of(dz0.begin(), dz0.end(), [](const Hash128& h) { return h.is_zero(); }), "text-only block digests all zero");

    // 4 text blocks (1024 tokens), vision span in block 4 (1024..1279), audio span in block 6, tail to 1800.
    const Fixture f = make_fixture(1800, 1100, 200, 1550, 120, 0x3C00);
    const auto d = omni_block_digests(f.t, 1800, Hash128{11, 12}, Hash128{13, 14});
    CHECK(d.size() == 8, "ceil(1800/256) = 8 block digests");
    // Vision span [1100, 1301) overlaps blocks 4 and 5; audio span [1550, 1670) overlaps block 6; block 7 is text again.
    CHECK(d[0].is_zero() && d[1].is_zero() && d[2].is_zero() && d[3].is_zero(), "blocks before the first span are legacy (zero)");
    CHECK(!d[4].is_zero() && !d[5].is_zero() && !d[6].is_zero() && d[7].is_zero(), "only overlapping blocks carry a media digest");
    // Payload change inside the span flips its blocks (4 and 5) and no other.
    Fixture g = f; g.t.owned_embeds_fp16[5 * kOmniHiddenDim + 1] = 0x3C01u;
    const auto d2 = omni_block_digests(g.t, 1800, Hash128{11, 12}, Hash128{13, 14});
    CHECK(!(d2[4] == d[4]) && !(d2[5] == d[5]) && d2[6] == d[6] && d2[0].is_zero() && d2[7].is_zero(), "per-block discontinuity: payload change flips only its span's blocks");
    // Equal-XOR halves must still differ.
    Hash128 a{0x1ULL, 0x2ULL}, b{0x2ULL, 0x1ULL};   // hi^lo == 3 for both
    OmniCanonicalWriter w1, w2; w1.tag("t"); w1.hash(a); w2.tag("t"); w2.hash(b);
    CHECK(!(w1.finish() == w2.finish()), "equal-XOR halves hash differently");
    Fixture h = f; h.t.audio_spans[0].branch_mask = AudioBranchMask::SpeechOnly; h.t.audio_spans[0].branch_b_encoder_id = 0;
    const auto d3 = omni_block_digests(h.t, 1800, Hash128{11, 12}, Hash128{13, 14});
    CHECK(!(d3[6] == d[6]) && d3[4] == d[4], "SpeechOnly vs DualFused differ in the audio block only");
    Fixture k = f; k.t.audio_spans[0].chunk_ts_ms = 99;
    CHECK(!(omni_block_digests(k.t, 1800)[6] == d[6]), "timestamp change flips the audio block digest");
    Fixture m = f; m.t.vision_spans[0].projector_hash = Hash128{3, 5};
    CHECK(!(omni_block_digests(m.t, 1800)[4] == d[4]), "projector hash change flips the vision block digest");
    // Partial tail: a span clipped by the prompt end (n_tokens inside the span) -> clipped length in the digest.
    const auto full = omni_block_digests(f.t, 1800);
    const auto tail = omni_block_digests(f.t, 1655);     // audio span starts 1550, prompt ends 1655 (clipped)
    CHECK(!(tail[6] == full[6]) && tail[4] == full[4], "partial tail clips the last span's digest");
    // Chain step is order- and side-sensitive.
    const Hash128 hh{1, 2}, dd{3, 4};
    CHECK(!(omni_chain_step(hh, dd) == omni_chain_step(dd, hh)) && !(omni_chain_step(hh, dd) == omni_chain_step(hh, Hash128{2, 1})), "chain step binds both hashes in order");
    // Same content at a different position -> different span/block digest (clipped offset is hashed).
    const Fixture p1 = make_fixture(1800, 1100, 200, 1550, 120);
    const Fixture p2 = make_fixture(1800, 1050, 200, 1550, 120);
    CHECK(!(omni_block_digests(p1.t, 1800)[4] == omni_block_digests(p2.t, 1800)[4]), "position shift changes the block digest");
    // Identity of a request is stable across calls and differs when any span changes.
    CHECK(omni_request_media_identity(f.t) == omni_request_media_identity(f.t), "identity deterministic");
    CHECK(!(omni_request_media_identity(f.t) == omni_request_media_identity(g.t)), "identity binds the payload");
}

void test_row_phases() {
    const Fixture f = make_fixture(2048, 100, 729, 1100, 160);
    std::vector<uint8_t> ph(2048, kOmniPhaseAll);
    ph[50] = 2;   // text answer phase before the span
    ph[1000] = 1; // text think phase between spans
    ph[1500] = 2; // text after AV keeps its own phase
    CHECK(omni_stamp_row_phases(f.t, ph.data(), 2048, 0) == 889, "stamps 729 + 160 rows");
    CHECK(ph[50] == 2 && ph[100] == 3 && ph[828] == 3 && ph[829] == kOmniPhaseAll && ph[1100] == 4 && ph[1259] == 4 && ph[1000] == 1 && ph[1500] == 2,
          "phases 0..4: media stamped 3/4, text phases untouched, text after AV unchanged");
    CHECK(omni_phase_is_media(3) && omni_phase_is_media(4) && !omni_phase_is_media(2), "media phase predicate");
    std::vector<uint8_t> q(2048, 0);
    CHECK(omni_stamp_row_phases(f.t, q.data() + 1000, 200, 1000) == 100, "nonzero base stamps only the slice (100 audio rows in 1000..1199)");
    CHECK(q[1100] == 4 && q[100] == 0 && q[1099] == 0 && q[1199] == 4, "slice stamping (rows 1100..1199 are all [AUDIO])");
}

// ---------------------------------------------------------------------------
// SHM slot fixture (real /dev/shm on WSL2 / native Linux)
// ---------------------------------------------------------------------------

struct ShmSlotGuard {
    std::string path;
    ~ShmSlotGuard() { if (!path.empty()) ::unlink(path.c_str()); }
};

bool write_slot(const std::string& name, uint32_t rows, uint64_t generation, uint64_t request_id, int64_t publish_offset_ns,
                bool published, uint16_t fill, std::string* err, bool corrupt_hash = false, bool nan_payload = false,
                uint32_t dim = kOmniHiddenDim, uint32_t version = kOmniShmVersion, bool cancelled = false, bool acked = false) {
    const std::string path = OmniShmSlotView::resolve_path(name);
    ::unlink(path.c_str());
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644);
    if (fd < 0) { if (err) *err = std::string("open: ") + std::strerror(errno); return false; }
    if (::ftruncate(fd, static_cast<off_t>(kOmniShmSlotBytes)) != 0) { if (err) *err = std::string("ftruncate: ") + std::strerror(errno); ::close(fd); return false; }
    (void)0;
    void* p = ::mmap(nullptr, static_cast<size_t>(kOmniShmSlotBytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { if (err) *err = "mmap"; ::close(fd); return false; }
    std::memset(p, 0, static_cast<size_t>(kOmniShmSlotBytes));
    OmniShmHeader h{};
    std::memcpy(h.magic, kOmniShmMagic, 8);
    h.version = version; h.header_bytes = kOmniShmHeaderBytes; h.dim = dim; h.rows = rows; h.row_bytes = kOmniBytesPerToken;
    h.payload_bytes = static_cast<uint64_t>(rows) * kOmniBytesPerToken; h.slot_index = 0;
    h.flags = (published ? kOmniShmPublished : 0u) | (cancelled ? kOmniShmCancelled : 0u) | (acked ? kOmniShmAcked : 0u);
    h.generation = generation; h.request_id = request_id;
    h.publish_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + publish_offset_ns;
    h.map_rows = kOmniShmSlotRows;
    uint16_t* payload = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(p) + kOmniShmHeaderBytes);
    std::fill(payload, payload + static_cast<size_t>(rows) * kOmniHiddenDim, fill);
    if (nan_payload && rows > 0) payload[0] = 0x7E00u;
    const Hash128 mh = sha256_trunc_128(payload, static_cast<size_t>(rows) * kOmniBytesPerToken);
    for (int i = 0; i < 8; ++i) { h.media_hash[i] = static_cast<uint8_t>(mh.hi >> (56 - 8 * i)); h.media_hash[8 + i] = static_cast<uint8_t>(mh.lo >> (56 - 8 * i)); }
    if (corrupt_hash) h.media_hash[0] ^= 0xFFu;
    std::memcpy(p, &h, sizeof(h));
    ::munmap(p, static_cast<size_t>(kOmniShmSlotBytes));
    ::close(fd);
    return true;
}

void test_shm() {
    static_assert(sizeof(OmniShmHeader) == 128, "header 128 B");
    static_assert(kOmniShmSlotBytes == 12591232, "slot = 12,591,232 B = 12.0078 MiB");
    CHECK(kOmniShmSlotPayloadBytes + kOmniShmSlotMapBytes + kOmniShmHeaderBytes == kOmniShmSlotBytes, "slot layout");
    const std::string ring = "w56_omni_test_" + std::to_string(::getpid());
    ShmSlotGuard g0, g1, gs;
    g0.path = OmniShmSlotView::resolve_path(ring + "_0");
    g1.path = OmniShmSlotView::resolve_path(ring + "_1");
    std::string e;

    // Valid 2048-row slot (boundary) with verified hash.
    CHECK(write_slot(ring + "_0", 2048, 7, 0, 0, true, 0x3C00, &e, false, false), "write 2048-row slot");
    OmniShmRingReader reader;
    OmniShmExpect ex; ex.generation = 7; ex.verify_hash = true;
    OmniShmLease lease = reader.acquire(ring, 0, ex, &e);
    CHECK(lease.state == OmniLeaseState::Pending && lease.rows == 2048 && lease.generation == 7 && !lease.media_hash.is_zero(), "2048 rows at the cap validates");
    {
        OmniShmSlotView v;
        CHECK(v.open(ring + "_0", &e), "open slot");
        OmniShmInfo info;
        CHECK(v.validate(ex, &info, &e) && info.hash_checked && info.rows == 2048 && info.slot_index == 0 && info.age_ns >= 0, "validate with hash check");
        CHECK(v.row(2047) != nullptr && v.row(2048) == nullptr, "bounds-checked row access");
        CHECK(v.row(0)[0] == 0x3C00u, "row payload readable");
        CHECK(v.row_map() != nullptr && v.payload_hash() == info.media_hash, "payload hash stable");
        EmbedOverrideTable t;
        CHECK(v.copy_rows_to(&t, &e) && t.embeds_count() == 2048u * 3072u && t.shm_embeds_fp16 == nullptr, "copy_rows_to owned buffer");
        OmniShmExpect stale = ex; stale.generation = 8;
        CHECK(!v.validate(stale, nullptr, &e) && e.find("stale lease") != std::string::npos, "stale lease rejected");
        OmniShmExpect rid = ex; rid.request_id = 99;
        CHECK(!v.validate(rid, nullptr, &e) && e.find("request_id") != std::string::npos, "request id mismatch rejected");
        CHECK(reader.acquire(ring, 2, ex, &e).state == OmniLeaseState::Released && e.find("slot index") != std::string::npos, "slot index out of range");
        CHECK(reader.acquire(ring, 1, ex, &e).state == OmniLeaseState::Released && e.find("cannot open") != std::string::npos, "missing slot rejected");
        v.close();
    }
    // 2049 rows -> rejected (rows cap), rows 0 -> rejected.
    CHECK(write_slot(ring + "_1", 2049, 7, 0, 0, true, 0x3C00, &e), "write oversize slot");
    OmniShmSlotView v1;
    CHECK(v1.open(ring + "_1", &e) && !v1.validate(ex, nullptr, &e) && e.find("rows outside [1, 2048]") != std::string::npos && v1.rows() == 0, "2049 rows rejected");
    v1.close();
    CHECK(write_slot(ring + "_1", 0, 7, 0, 0, true, 0x3C00, &e) && v1.open(ring + "_1", &e) && !v1.validate(ex, nullptr, &e) && e.find("rows outside") != std::string::npos, "0 rows rejected");
    v1.close();
    // Malformed header variants.
    struct Case { const char* name; uint32_t dim; uint32_t version; bool cancelled; bool acked; bool published; int64_t age; bool bad_hash; bool nan; const char* expect; };
    const Case cases[] = {
        {"dim 4096", 4096, kOmniShmVersion, false, false, true, 0, false, false, "dim != 3072"},
        {"version 2", kOmniHiddenDim, 2, false, false, true, 0, false, false, "unsupported version"},
        {"cancelled", kOmniHiddenDim, kOmniShmVersion, true, false, true, 0, false, false, "cancelled"},
        {"acked", kOmniHiddenDim, kOmniShmVersion, false, true, true, 0, false, false, "already acked"},
        {"unpublished", kOmniHiddenDim, kOmniShmVersion, false, false, false, 0, false, false, "not published"},
        {"too old", kOmniHiddenDim, kOmniShmVersion, false, false, true, -3'000'000'000LL, false, false, "age"},
        {"future", kOmniHiddenDim, kOmniShmVersion, false, false, true, 3'000'000'000LL, false, false, "age"},
        {"bad hash", kOmniHiddenDim, kOmniShmVersion, false, false, true, 0, true, false, "payload hash"},
        {"nan payload", kOmniHiddenDim, kOmniShmVersion, false, false, true, 0, false, true, "non-finite"},
    };
    for (const Case& c : cases) {
        CHECK(write_slot(ring + "_1", 16, 7, 0, c.age, c.published, 0x3C00, &e, c.bad_hash, c.nan, c.dim, c.version, c.cancelled, c.acked), c.name);
        OmniShmSlotView v;
        CHECK(v.open(ring + "_1", &e), c.name);
        OmniShmExpect ec = ex; ec.verify_hash = true;
        CHECK(!v.validate(ec, nullptr, &e) && e.find(c.expect) != std::string::npos, c.name);
        v.close();
    }
    // Truncated file (4 KiB) -> open fails.
    gs.path = OmniShmSlotView::resolve_path(ring + "_s");
    { const int fd = ::open(gs.path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644); if (fd >= 0) { if (::ftruncate(fd, 4096) != 0) { } ::close(fd); } }
    OmniShmSlotView vs;
    CHECK(!vs.open(ring + "_s", &e) && e.find("needs >=") != std::string::npos, "truncated slot rejected at open");
    CHECK(!vs.validate(ex, nullptr, &e) && e.find("not open") != std::string::npos, "validate on closed slot rejected");
    CHECK(!vs.open("", &e) && e.find("empty slot name") != std::string::npos, "empty name rejected");
    CHECK(!vs.open("/nonexistent_dir_xyz/foo", &e) && e.find("cannot open") != std::string::npos, "explicit missing path rejected");

    // Lease state machine: pending vs committed, cancellation.
    CHECK(write_slot(ring + "_0", 2048, 9, 0, 0, true, 0x3C00, &e), "rewrite slot gen 9");
    ex.generation = 9;
    OmniRequestMediaState st;
    st.begin_pending(reader.acquire(ring, 0, ex, &e));
    CHECK(st.state() == OmniLeaseState::Pending && !st.cancelled(), "pending state");
    CHECK(st.commit() && st.state() == OmniLeaseState::Committed, "commit transitions to Committed");
    CHECK(!st.commit(), "double commit rejected");
    OmniRequestMediaState st2;
    st2.begin_pending(reader.acquire(ring, 0, ex, &e));
    st2.cancel();
    CHECK(st2.state() == OmniLeaseState::Cancelled && st2.cancelled() && !st2.commit(), "cancellation: Cancelled, commit refused");
    OmniShmLease l = st2.lease();
    OmniShmRingReader::release(&l, OmniLeaseState::Cancelled);
    CHECK(l.state == OmniLeaseState::Cancelled, "release keeps Cancelled");
    OmniShmRingReader::release(&l);
    CHECK(l.state == OmniLeaseState::Released, "release -> Released");
}

void test_json_walkers_and_policy() {
    // Text-only content serializes exactly like the legacy json_to_text (string parts + {"text"} parts).
    const nlohmann::json text_arr = nlohmann::json::parse(R"(["hello ", {"type":"text","text":"world"}, {"type":"text","text":"!"}])");
    OmniMediaLog log;
    CHECK(omni_content_to_text(text_arr, 0, &log) == "hello world!" && !log.has_media(), "text array serialization identical, no media");
    CHECK(omni_content_to_text(nlohmann::json("plain"), 0, &log) == "plain" && omni_content_to_text(nlohmann::json(), 0, &log).empty(), "string/null content");
    const nlohmann::json mixed = nlohmann::json::parse(R"([
        {"type":"text","text":"see "},
        {"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}},
        {"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},
        {"type":"video_url","video_url":{"url":"https://example.invalid/v.mp4"}},
        {"type":"input_video_reference","handle":"vid_1","video_read_handle":"vr_7"},
        {"type":"inputs_embeds","modality":"vision_image","embed_count":729,"seq_len":730,
         "shm":{"name":"ring_0","generation":3,"rows":729,"dim":3072,"byte_offset":128},
         "meta":{"grid_h":27,"grid_w":27}}
    ])");
    OmniMediaLog m;
    CHECK(omni_content_to_text(mixed, 4, &m) == "see ", "mixed array: text kept, media not flattened into text");
    CHECK(m.parts.size() == 5, "all five media parts classified");
    CHECK(m.parts[0].kind == OmniPartKind::ImageUrl && m.parts[0].message_index == 4 && m.parts[0].part_index == 1 && !m.parts[0].source_is_data, "image_url");
    CHECK(m.parts[1].kind == OmniPartKind::InputAudio && m.parts[1].source_is_data && m.parts[1].media_type == "wav" && m.parts[1].modality == OmniModality::AudioSpeech, "input_audio");
    CHECK(m.parts[2].kind == OmniPartKind::VideoUrl && m.parts[2].modality == OmniModality::VisionVideo, "video_url");
    CHECK(m.parts[3].kind == OmniPartKind::VideoReference && m.parts[3].modality == OmniModality::VisionMotion && m.parts[3].source_url == "vid_1", "V-JEPA 2.1 reference");
    CHECK(m.parts[4].kind == OmniPartKind::InputsEmbeds && m.parts[4].shm && m.parts[4].shm->generation == 3 && m.parts[4].shm->rows == 729 &&
          m.parts[4].embed_count == 729 && m.parts[4].seq_len == 730 && m.parts[4].meta.value("grid_h", 0) == 27, "inputs_embeds descriptor parsed");
    CHECK(m.identity() == m.identity() && !m.identity().is_zero(), "media identity deterministic and non-zero");
    OmniMediaLog m2 = m; m2.parts[0].source_url = "https://example.invalid/b.png";
    CHECK(!(m2.identity() == m.identity()), "identity binds the source");
    // data: URL image
    const nlohmann::json data_img = nlohmann::json::parse(R"([{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBOR"}}])");
    OmniMediaLog dlog;
    omni_content_to_text(data_img, 0, &dlog);
    CHECK(dlog.parts.size() == 1 && dlog.parts[0].source_is_data, "data URL image flagged");
    // Malformed descriptor.
    const nlohmann::json bad = nlohmann::json::parse(R"([{"type":"inputs_embeds","embed_count":10,"shm":{"name":"x","generation":1,"rows":2049}}])");
    OmniMediaLog blog;
    omni_content_to_text(bad, 0, &blog);
    CHECK(blog.parts.size() == 1 && !blog.parts[0].shm && blog.parts[0].meta.contains("shm_error"), "rows 2049 descriptor rejected by the parser");
    OmniShmDescriptor desc;
    CHECK(!omni_parse_shm_descriptor(nlohmann::json::parse(R"({"name":"../etc","generation":1,"rows":4})"), &desc, &e_placeholder), "path traversal name rejected");
    CHECK(!omni_parse_shm_descriptor(nlohmann::json::parse(R"({"name":"a","generation":-1,"rows":4})"), &desc, &e_placeholder), "negative generation rejected");
    CHECK(!omni_parse_shm_descriptor(nlohmann::json::parse(R"({"name":"a","generation":1,"rows":4,"dim":4096})"), &desc, &e_placeholder), "dim != 3072 rejected");
    CHECK(omni_parse_shm_descriptor(nlohmann::json::parse(R"({"name":"a","generation":1,"rows":4})"), &desc, &e_placeholder) && desc.byte_offset == 128 && desc.dim == 3072, "defaults: dim 3072, byte_offset 128");

    // Anthropic blocks incl. nested tool_result media.
    const nlohmann::json anth = nlohmann::json::parse(R"([
        {"role":"user","content":[{"type":"text","text":"hi"},{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"/9j/"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"out"},{"type":"audio","source":{"type":"base64","media_type":"audio/wav","data":"UklG"}}]}]},
        {"role":"assistant","content":[{"type":"text","text":"ok"}]},
        {"role":"user","content":"plain string"}
    ])");
    OmniMediaLog alog;
    omni_scan_anthropic_messages(anth, &alog);
    CHECK(alog.parts.size() == 2 && alog.parts[0].kind == OmniPartKind::ImageData && alog.parts[0].source_is_data && alog.parts[0].media_type == "image/jpeg", "anthropic image");
    CHECK(alog.parts[1].kind == OmniPartKind::AudioRef && alog.parts[1].nested_in_tool_result && alog.parts[1].message_index == 1, "anthropic audio nested in tool_result");
    OmniMediaLog tlog;
    omni_scan_anthropic_messages(nlohmann::json::parse(R"([{"role":"user","content":[{"type":"text","text":"a"}]},{"role":"user","content":"b"}])"), &tlog);
    CHECK(!tlog.has_media(), "anthropic text-only: no media");
    omni_scan_anthropic_messages(nlohmann::json::parse(R"([{"role":"video","source":{"type":"url","url":"u"}}])"), &alog);

    // Policy: no media -> Allow (no hashing, identity {0,0}).
    const OmniMediaDecision allow = omni_decide_media(tlog);
    CHECK(allow.verdict == OmniMediaVerdict::Allow && allow.identity.is_zero(), "text-only decision Allow");
    // Media + env unset/0 -> RejectDisabled.
    const char* saved = ::getenv("NEFON_OMNI_ENABLE");
    const std::string saved_str = saved ? std::string(saved) : std::string();
    ::unsetenv("NEFON_OMNI_ENABLE");
    CHECK(!omni_enabled(), "omni disabled by default");
    OmniMediaDecision r = omni_decide_media(m);
    CHECK(r.verdict == OmniMediaVerdict::RejectDisabled && !r.identity.is_zero() && r.message.find("NEFON_OMNI_ENABLE=1") != std::string::npos, "media with flag off -> RejectDisabled");
    ::setenv("NEFON_OMNI_ENABLE", "1", 1);
    OmniMediaLog good = m;
    for (auto& p : good.parts) p.embed_count = (std::max)(p.embed_count, 1);   // every part declares placeholder rows
    r = omni_decide_media(good);
    CHECK(r.verdict == OmniMediaVerdict::RejectNotIntegrated && r.message.find("Phase-B2") != std::string::npos, "media with flag on -> RejectNotIntegrated (never placeholders)");
    CHECK(omni_decide_media(m).verdict == OmniMediaVerdict::RejectMalformed, "image_url without embed_count -> RejectMalformed even when enabled");
    OmniMediaLog badlog;
    badlog.add(m.parts[4]); badlog.parts[0].shm->rows = 5000;
    CHECK(omni_decide_media(badlog).verdict == OmniMediaVerdict::RejectMalformed, "malformed descriptor -> RejectMalformed");
    OmniMediaLog u;
    OmniMediaPart up; up.kind = OmniPartKind::Unknown; up.type_str = "hologram"; u.add(up);
    CHECK(omni_decide_media(u).verdict == OmniMediaVerdict::RejectMalformed, "unsupported type -> RejectMalformed");
    OmniMediaLog noe;
    OmniMediaPart np; np.kind = OmniPartKind::ImageUrl; np.type_str = "image_url"; noe.add(np);
    CHECK(omni_decide_media(noe).verdict == OmniMediaVerdict::RejectMalformed, "media without embed_count -> RejectMalformed");
    if (saved_str.empty()) ::unsetenv("NEFON_OMNI_ENABLE"); else ::setenv("NEFON_OMNI_ENABLE", saved_str.c_str(), 1);
    CHECK(!omni_strict_seed_hash(), "strict seed hash default off");

    // Render scope: text-only render publishes 0 parts; nesting publishes once at the outermost level.
    Hash128 outer_id{};
    {
        OmniRenderScope outer;
        {
            OmniRenderScope inner;
            inner.note(m);
            CHECK(omni_last_render_media().media_parts == 0, "inner scope does not publish");
        }
        CHECK(omni_last_render_media().media_parts == 0, "inner exit does not publish");
        outer.note(m);
        outer_id = omni_last_render_media().identity;   // still the previous (text) summary inside the scope
    }
    CHECK(omni_last_render_media().has_media() && omni_last_render_media().media_parts == 5 && !omni_last_render_media().identity.is_zero(), "outermost exit publishes the summary");
    const Hash128 published = omni_last_render_media().identity;
    { OmniRenderScope again; again.note(m); }
    CHECK(omni_last_render_media().identity == published, "summary identity deterministic for identical media");
    (void)outer_id;
    { OmniRenderScope text_only; (void)text_only; }
    CHECK(!omni_last_render_media().has_media() && omni_last_render_media().identity.is_zero(), "text-only render resets to 0 parts / {0,0}");
}

} // namespace

int main() {
    test_fp16();
    test_validate();
    test_scatter_reference();
    test_identity();
    test_row_phases();
    test_shm();
    test_json_walkers_and_policy();
    std::printf("[omni-inputs-embeds] %d/%d checks passed%s\n", g_checks - g_fails, g_checks, g_fails ? " (FAILURES)" : "");
    if (g_fails == 0) std::printf("ALL PASS\n");
    return g_fails == 0 ? 0 : 1;
}
