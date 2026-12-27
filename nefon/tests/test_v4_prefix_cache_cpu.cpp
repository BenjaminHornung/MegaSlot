#include "nemochonk_v4_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
        }                                                                             \
    } while (0)

using namespace hf;
using namespace hf::nemochonk::v4_prefix;

void test_v4_disabled_bit_identity() {
    const std::array<uint64_t, 6> seeds = {
        0ULL,
        1ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0x0123456789ABCDEFULL,
        0x9E3779B97F4A7C15ULL,
        0xCAFEBABEDEADBEEFULL
    };
    const std::array<uint64_t, 4> class_ids = {
        0ULL,
        1ULL,
        0x56344E4553544544ULL,
        0xFFFFFFFFFFFFFFFFULL
    };

    for (uint64_t s : seeds) {
        for (uint64_t cid : class_ids) {
            CHECK(mix_v4_prefix_seed(s, /*v4_enabled=*/false, cid) == s,
                  "mix_v4_prefix_seed with v4_enabled=false is 100% bit-identical");
            const Hash128 h{s, splitmix64(s)};
            const Hash128 out = mix_v4_prefix_seed_128(h, /*v4_enabled=*/false, cid);
            CHECK(out == h,
                  "mix_v4_prefix_seed_128 with v4_enabled=false is 100% bit-identical");
            const Hash128 ch = v4_class_hash_128(/*v4_enabled=*/false, cid);
            CHECK(ch.is_zero(),
                  "v4_class_hash_128 with v4_enabled=false returns {0,0}");
            const Hash128 out2 = mix_v4_prefix_seed_128(h, /*v4_enabled=*/false, Hash128{cid, s});
            CHECK(out2 == h,
                  "mix_v4_prefix_seed_128(Hash128) with v4_enabled=false is 100% bit-identical");
        }
    }

    // Structural bypass k_micro <= 1 yields class ID 0.
    V4CacheClassDescriptor k1;
    k1.k_micro = 1;
    k1.adapter_sha = "730d3443078b664c";
    CHECK(compute_v4_cache_class_id_u64(k1) == 0ULL, "k_micro=1 returns 0 class ID");

    // Disabled extra bytes is strictly 0.
    CHECK(v4_extra_bytes(/*v4_enabled=*/false) == 0u, "v4_extra_bytes(false) == 0");
    CHECK(v4_extra_bytes(/*v4_enabled=*/false, kCoreV7V4SsmFloats, kCoreV7V4ConvFloats, true) == 0u,
          "v4_extra_bytes(false, wire) == 0");
    CHECK(v4_extra_bytes(static_cast<const V4PrefixStateBlob*>(nullptr)) == 0u,
          "v4_extra_bytes(nullptr) == 0");
}

void test_v4_enabled_hash_isolation() {
    const uint64_t base64 = 0x42A1B2C3D4E5F607ULL;
    const Hash128 base128{0x42A1B2C3D4E5F607ULL, 0x1122334455667788ULL};

    V4CacheClassDescriptor d_full;
    d_full.m2_ffn_mode = "full";
    d_full.adapter_sha = "730d3443078b664c880745dc023baad2";
    d_full.k_micro = 2;
    d_full.micro_skip_tau = 0.0f;

    V4CacheClassDescriptor d_shared = d_full;
    d_shared.m2_ffn_mode = "shared_only";

    V4CacheClassDescriptor d_skip = d_full;
    d_skip.m2_ffn_mode = "skip";

    V4CacheClassDescriptor d_reuse = d_full;
    d_reuse.m2_ffn_mode = "reuse_routes";

    V4CacheClassDescriptor d_other_sha = d_full;
    d_other_sha.adapter_sha = "abcdef01234567890011223344556677";

    V4CacheClassDescriptor d_kmic3 = d_full;
    d_kmic3.k_micro = 3;

    V4CacheClassDescriptor d_tau15 = d_full;
    d_tau15.micro_skip_tau = 0.15f;

    V4CacheClassDescriptor d_tau25 = d_full;
    d_tau25.micro_skip_tau = 0.25f;

    // Canonicalization checks: -0.0f, negative, and NaN skip_tau must equal tau=0.0f.
    V4CacheClassDescriptor d_neg0 = d_full;
    d_neg0.micro_skip_tau = -0.0f;
    V4CacheClassDescriptor d_neg = d_full;
    d_neg.micro_skip_tau = -0.5f;
    V4CacheClassDescriptor d_nan = d_full;
    d_nan.micro_skip_tau = std::numeric_limits<float>::quiet_NaN();
    CHECK(canonical_v4_class_string(d_full) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1:sha=730d3443078b664c",
          "canonical class string matches legacy compute_cache_class_id + sha16");
    CHECK(canonical_v4_class_string(d_full) == canonical_v4_class_string(d_neg0),
          "-0.0f micro_skip_tau canonicalizes to 0.0f");
    CHECK(canonical_v4_class_string(d_full) == canonical_v4_class_string(d_neg),
          "negative micro_skip_tau canonicalizes to disabled");
    CHECK(canonical_v4_class_string(d_full) == canonical_v4_class_string(d_nan),
          "NaN micro_skip_tau canonicalizes to disabled");

    // Adapter SHA prefix truncation to 16 hex chars is canonical.
    V4CacheClassDescriptor d_sha16 = d_full;
    d_sha16.adapter_sha = "730d3443078b664c";
    CHECK(compute_v4_cache_class_id_u64(d_full) == compute_v4_cache_class_id_u64(d_sha16),
          "full 64-hex and 16-hex SHA prefix hash identically");

    const std::array<uint64_t, 8> ids = {
        compute_v4_cache_class_id_u64(d_full),
        compute_v4_cache_class_id_u64(d_shared),
        compute_v4_cache_class_id_u64(d_skip),
        compute_v4_cache_class_id_u64(d_reuse),
        compute_v4_cache_class_id_u64(d_other_sha),
        compute_v4_cache_class_id_u64(d_kmic3),
        compute_v4_cache_class_id_u64(d_tau15),
        compute_v4_cache_class_id_u64(d_tau25)
    };

    std::unordered_set<uint64_t> seen_ids;
    std::unordered_set<uint64_t> seen_seed64;
    std::unordered_set<Hash128, Hash128Hasher> seen_seed128;
    std::unordered_set<Hash128, Hash128Hasher> seen_combined128;

    // Seed with non-V4 baseline first.
    seen_seed64.insert(mix_v4_prefix_seed(base64, false, 0ULL));
    seen_seed128.insert(mix_v4_prefix_seed_128(base128, false, 0ULL));
    seen_combined128.insert(base128);

    // Even v4_enabled=true with class_id=0 must NOT collide with non-V4.
    const uint64_t z64 = mix_v4_prefix_seed(base64, true, 0ULL);
    const Hash128 z128 = mix_v4_prefix_seed_128(base128, true, 0ULL);
    CHECK(z64 != base64, "v4_enabled=true with class_id=0 isolated from non-V4 (64-bit)");
    CHECK(z128 != base128, "v4_enabled=true with class_id=0 isolated from non-V4 (128-bit)");
    seen_seed64.insert(z64);
    seen_seed128.insert(z128);

    for (size_t i = 0; i < ids.size(); ++i) {
        CHECK(ids[i] != 0ULL, "V4 active class ID is non-zero");
        CHECK(seen_ids.insert(ids[i]).second, "V4 class IDs are pairwise unique");

        const uint64_t s64 = mix_v4_prefix_seed(base64, true, ids[i]);
        CHECK(seen_seed64.insert(s64).second,
              "64-bit mixed prefix seeds are pairwise unique across all V4 configs + non-V4");

        const Hash128 s128 = mix_v4_prefix_seed_128(base128, true, ids[i]);
        CHECK(seen_seed128.insert(s128).second,
              "128-bit mixed prefix seeds are pairwise unique across all V4 configs + non-V4");

        // Verify engine pattern: model_fp_hash_ mixed via mix_v4_prefix_seed_128 AND
        // XORed with v4_class_hash_128 in active_prefix_seed_hash() NEVER cancels out!
        const Hash128 ch = v4_class_hash_128(true, ids[i]);
        CHECK(!ch.is_zero(), "v4_class_hash_128(true, id) is non-zero");
        const Hash128 combined{s128.hi ^ ch.hi, s128.lo ^ ch.lo};
        CHECK(combined != base128, "mix_v4_prefix_seed_128 ^ v4_class_hash_128 never cancels to base");
        CHECK(seen_combined128.insert(combined).second,
              "combined active_prefix_seed_hash is pairwise unique across all V4 configs + non-V4");
    }
}

void test_exact_7913472_blob_pack_unpack_roundtrip() {
    CHECK(kCoreV7V4SsmFloats == 1572864u, "SSM floats == 8 * 196608 = 1,572,864");
    CHECK(kCoreV7V4ConvFloats == 405504u, "Conv floats == 8 * 50688 = 405,504");
    CHECK(kCoreV7V4SsmBytes == 6291456u, "SSM bytes == 6.000 MiB (6,291,456 B)");
    CHECK(kCoreV7V4ConvBytes == 1622016u, "Conv bytes == 1.546875 MiB (1,622,016 B)");
    CHECK(kCoreV7V4BlobBytes == 7913472u, "Total raw blob bytes == 7,913,472 B");
    CHECK(v4_payload_bytes(kCoreV7V4SsmFloats, kCoreV7V4ConvFloats) == 7913472u,
          "v4_payload_bytes returns exact 7,913,472 B");
    CHECK(v4_extra_bytes(true) == 7913472u, "v4_extra_bytes(true) returns exact 7,913,472 B");
    CHECK(v4_wire_bytes(kCoreV7V4SsmFloats, kCoreV7V4ConvFloats) == 7913472u + 32u,
          "v4_wire_bytes returns exact 7,913,504 B");

    V4CacheClassDescriptor desc;
    desc.adapter_sha = "730d3443078b664c";
    const uint64_t cid = compute_v4_cache_class_id_u64(desc);

    V4PrefixStateBlob src;
    src.v4_cache_class_id = cid;
    src.ssm_floats = kCoreV7V4SsmFloats;
    src.conv_floats = kCoreV7V4ConvFloats;
    src.ssm.resize(kCoreV7V4SsmFloats);
    src.conv.resize(kCoreV7V4ConvFloats);

    // Deterministic pattern spanning all 8 L3 pairs + edge floats (subnormal, negative, large).
    for (size_t i = 0; i < src.ssm.size(); ++i) {
        src.ssm[i] = static_cast<float>((static_cast<int64_t>(i % 997u) - 498)) * 0.00390625f;
    }
    for (size_t i = 0; i < src.conv.size(); ++i) {
        src.conv[i] = static_cast<float>((static_cast<int64_t>(i % 509u) - 254)) * 0.015625f;
    }
    src.ssm.front() = -1234.5f;
    src.ssm.back()  = 98765.25f;
    src.conv.front() = 0.0001220703125f;
    src.conv.back()  = -42.75f;

    CHECK(src.sizes_consistent(), "source Core v7 blob sizes consistent");
    CHECK(src.payload_bytes() == 7913472u, "src.payload_bytes() == 7,913,472 B");
    CHECK(src.v4_extra_bytes() == 7913472u, "src.v4_extra_bytes() == 7,913,472 B");

    // 1) Raw 7,913,472 B pack/unpack roundtrip.
    const std::vector<uint8_t> raw = pack_v4_blob_raw(src);
    CHECK(raw.size() == 7913472u, "pack_v4_blob_raw produces exact 7,913,472 B");

    V4PrefixStateBlob unpacked_raw;
    CHECK(unpack_v4_blob_raw(raw.data(), raw.size(), cid,
                             kCoreV7V4SsmFloats, kCoreV7V4ConvFloats, unpacked_raw),
          "unpack_v4_blob_raw succeeds");
    CHECK(unpacked_raw.v4_cache_class_id == cid, "unpacked raw class ID preserved");
    CHECK(unpacked_raw.ssm.size() == kCoreV7V4SsmFloats &&
          unpacked_raw.conv.size() == kCoreV7V4ConvFloats,
          "unpacked raw vector sizes preserved");
    CHECK(std::memcmp(unpacked_raw.ssm.data(), src.ssm.data(), kCoreV7V4SsmBytes) == 0,
          "unpacked raw SSM payload is 100% bit-exact across all 6.000 MiB");
    CHECK(std::memcmp(unpacked_raw.conv.data(), src.conv.data(), kCoreV7V4ConvBytes) == 0,
          "unpacked raw Conv payload is 100% bit-exact across all 1.547 MiB");

    // 2) Self-describing 32 B + 7,913,472 B wire pack/unpack roundtrip.
    std::vector<uint8_t> wire(v4_wire_bytes(kCoreV7V4SsmFloats, kCoreV7V4ConvFloats), 0u);
    CHECK(pack_v4_blob_wire(src, wire.data(), wire.size()), "pack_v4_blob_wire succeeds");
    CHECK(can_restore_v4_wire(wire.data(), wire.size(), true, cid,
                              kCoreV7V4SsmFloats, kCoreV7V4ConvFloats),
          "can_restore_v4_wire accepts valid Core v7 wire blob");

    V4PrefixStateBlob unpacked_wire;
    CHECK(unpack_v4_blob_wire(wire.data(), wire.size(), true, cid,
                              kCoreV7V4SsmFloats, kCoreV7V4ConvFloats, unpacked_wire),
          "unpack_v4_blob_wire succeeds");
    CHECK(std::memcmp(unpacked_wire.ssm.data(), src.ssm.data(), kCoreV7V4SsmBytes) == 0,
          "unpacked wire SSM payload is 100% bit-exact");
    CHECK(std::memcmp(unpacked_wire.conv.data(), src.conv.data(), kCoreV7V4ConvBytes) == 0,
          "unpacked wire Conv payload is 100% bit-exact");
}

void test_ring_slot_offset_math_and_capture_restore() {
    // 1) Pure ring-slot arithmetic matching save_prefix_boundaries / save_prefix_state_at_slot.
    CHECK(resolve_ring_slot(3, 1, 8) == 3, "explicit valid ring_slot wins");
    CHECK(resolve_ring_slot(-1, 5, 8) == 5, "negative ring_slot falls back to current_ring_slot");
    CHECK(resolve_ring_slot(8, 2, 8) == 2, "out-of-range ring_slot falls back to current_ring_slot");
    CHECK(resolve_ring_slot(0, 0, 0) == -1, "zero ring_slots returns -1");

    // Exact boundary_pos == new_pos uses current_ring_slot.
    CHECK(boundary_ring_slot(/*old_pos=*/250, /*boundary_pos=*/256, /*new_pos=*/256,
                             /*ring_base_slot=*/4, /*current_ring_slot=*/7, /*ring_slots=*/8) == 7,
          "boundary_pos == new_pos selects current_ring_slot");

    // Intermediate boundary: old_pos=253, new_pos=259 (6 tokens verified), boundary=256.
    // step_idx = 256 - 253 - 1 = 2; ring_base_slot = 6; (6 + 2) % 8 = 0 (wraparound!).
    CHECK(boundary_ring_slot(253, 256, 259, 6, 3, 8) == 0,
          "intermediate boundary_ring_slot wraps modulo ring_slots");
    // step_idx = 256 - 255 - 1 = 0; ring_base_slot = 5 -> slot 5.
    CHECK(boundary_ring_slot(255, 256, 258, 5, 7, 8) == 5,
          "step_idx=0 selects ring_base_slot");
    // step_idx = 512 - 250 - 1 = 261 >= ring_slots(8) -> -1 (no longer in ring).
    CHECK(boundary_ring_slot(250, 512, 520, 2, 4, 8) == -1,
          "step_idx >= ring_slots cleanly returns -1");
    // Negative ring_base_slot -> -1 for intermediate boundary.
    CHECK(boundary_ring_slot(253, 256, 259, -1, 3, 8) == -1,
          "ring_base_slot < 0 cleanly returns -1");

    // Element & byte offset math for Core v7 geometry.
    CHECK(v4_slot_elem_offset(0, kCoreV7V4SsmFloats) == 0u, "slot 0 SSM elem offset == 0");
    CHECK(v4_slot_elem_offset(3, kCoreV7V4SsmFloats) == 3u * 1572864u, "slot 3 SSM elem offset");
    CHECK(v4_slot_byte_offset(3, kCoreV7V4SsmFloats) == 3u * 6291456u, "slot 3 SSM byte offset");
    CHECK(v4_slot_byte_offset(5, kCoreV7V4ConvFloats) == 5u * 1622016u, "slot 5 Conv byte offset");
    CHECK(v4_slot_elem_offset(-1, kCoreV7V4SsmFloats) == 0u, "negative slot elem offset guarded to 0");

    // 2) Full multi-slot ring capture -> restore roundtrip (both Blob and Wire APIs).
    constexpr int kRingSlots = 4;
    constexpr size_t kSsmStride = 1024u;
    constexpr size_t kConvStride = 256u;
    std::vector<float> src_ssm_ring(size_t(kRingSlots) * kSsmStride, 0.0f);
    std::vector<float> src_conv_ring(size_t(kRingSlots) * kConvStride, 0.0f);
    for (int s = 0; s < kRingSlots; ++s) {
        for (size_t i = 0; i < kSsmStride; ++i) {
            src_ssm_ring[size_t(s) * kSsmStride + i] = static_cast<float>(s * 10000 + int(i));
        }
        for (size_t i = 0; i < kConvStride; ++i) {
            src_conv_ring[size_t(s) * kConvStride + i] = -static_cast<float>(s * 1000 + int(i) + 1);
        }
    }

    const auto host_copy = [](void* dst, const void* src, size_t n) -> bool {
        std::memcpy(dst, src, n);
        return true;
    };

    const uint64_t cid = hash_v4_class_id_u64("v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1:sha=1234567890abcdef");
    const int cap_slot = boundary_ring_slot(/*old_pos=*/254, /*boundary_pos=*/256, /*new_pos=*/258,
                                            /*ring_base_slot=*/2, /*current_ring_slot=*/1, kRingSlots);
    CHECK(cap_slot == 3, "captured intermediate ring slot == (2 + 1) % 4 = 3");

    V4PrefixStateBlob blob;
    CHECK(capture_v4_blob_from_ring(src_ssm_ring.data(), src_conv_ring.data(),
                                    cap_slot, kRingSlots, kSsmStride, kConvStride,
                                    cid, blob, host_copy),
          "capture_v4_blob_from_ring succeeds for slot 3");

    std::vector<float> dst_ssm_ring(size_t(kRingSlots) * kSsmStride, -999.0f);
    std::vector<float> dst_conv_ring(size_t(kRingSlots) * kConvStride, -999.0f);
    CHECK(restore_v4_blob_to_ring(blob, true, cid,
                                  dst_ssm_ring.data(), dst_conv_ring.data(),
                                  /*target_slot=*/0, kRingSlots, kSsmStride, kConvStride,
                                  host_copy),
          "restore_v4_blob_to_ring restores captured slot 3 into target slot 0");
    CHECK(std::memcmp(dst_ssm_ring.data(), src_ssm_ring.data() + size_t(cap_slot) * kSsmStride,
                      kSsmStride * sizeof(float)) == 0,
          "restored slot 0 SSM matches captured slot 3 bit-for-bit");
    CHECK(std::memcmp(dst_conv_ring.data(), src_conv_ring.data() + size_t(cap_slot) * kConvStride,
                      kConvStride * sizeof(float)) == 0,
          "restored slot 0 Conv matches captured slot 3 bit-for-bit");
    // Neighboring slots [1..3] must remain untouched (-999.0f).
    CHECK(dst_ssm_ring[kSsmStride] == -999.0f && dst_conv_ring[kConvStride] == -999.0f,
          "restore_v4_blob_to_ring does not overwrite neighboring ring slots");

    // Wire direct capture/restore from slot 2 -> target slot 0.
    std::vector<uint8_t> wire(v4_wire_bytes(kSsmStride, kConvStride), 0u);
    CHECK(capture_v4_wire_from_ring(src_ssm_ring.data(), src_conv_ring.data(),
                                    /*slot=*/2, kRingSlots, kSsmStride, kConvStride,
                                    cid, wire.data(), wire.size(), host_copy),
          "capture_v4_wire_from_ring succeeds for slot 2");
    CHECK(restore_v4_wire_to_ring(wire.data(), wire.size(), true, cid,
                                  dst_ssm_ring.data(), dst_conv_ring.data(),
                                  /*target_slot=*/0, kRingSlots, kSsmStride, kConvStride,
                                  host_copy),
          "restore_v4_wire_to_ring restores slot 2 into target slot 0");
    CHECK(std::memcmp(dst_ssm_ring.data(), src_ssm_ring.data() + 2u * kSsmStride,
                      kSsmStride * sizeof(float)) == 0,
          "wire-restored slot 0 SSM matches captured slot 2 bit-for-bit");
    CHECK(std::memcmp(dst_conv_ring.data(), src_conv_ring.data() + 2u * kConvStride,
                      kConvStride * sizeof(float)) == 0,
          "wire-restored slot 0 Conv matches captured slot 2 bit-for-bit");
}

void test_budget_accounting_and_lru_eviction() {
    // Default host RAM state budget: 3072 MiB = 3,221,225,472 B.
    // Core v7 typical base recurrent state (32 GDP layers, FP32 or INT8 + conv + MTP hidden)
    // is ~30 MiB (31,457,280 B); with V4 (+7.547 MiB = 7,913,472 B) each checkpoint is ~37.55 MiB
    // => 3072 MiB comfortably holds >= 80 full V4 checkpoints!
    constexpr size_t kBudget3072MiB = 3072ULL << 20;
    constexpr size_t kBaseStateBytes = 30ULL << 20; // 30 MiB base state
    const size_t cap_non_v4 = max_checkpoints_for_budget(kBudget3072MiB, kBaseStateBytes, false);
    const size_t cap_v4_raw = max_checkpoints_for_budget(kBudget3072MiB, kBaseStateBytes, true,
                                                         kCoreV7V4SsmFloats, kCoreV7V4ConvFloats, false);
    const size_t cap_v4_wire = max_checkpoints_for_budget(kBudget3072MiB, kBaseStateBytes, true,
                                                          kCoreV7V4SsmFloats, kCoreV7V4ConvFloats, true);
    CHECK(cap_non_v4 == 102u, "3072 MiB / 30 MiB holds 102 non-V4 checkpoints");
    CHECK(cap_v4_raw == 81u && cap_v4_wire == 81u,
          "3072 MiB / (30 MiB + 7.547 MiB) holds 81 full V4 checkpoints comfortably");

    // Overflow safety on huge counts.
    CHECK(v4_payload_bytes(std::numeric_limits<size_t>::max(), 1u) == 0u,
          "v4_payload_bytes rejects size_t overflow");
    CHECK(v4_wire_bytes(std::numeric_limits<size_t>::max() / 4u, 1u) == 0u,
          "v4_wire_bytes rejects size_t overflow");
    CHECK(!can_admit_state_entry(std::numeric_limits<size_t>::max() - 10u, 20u,
                                 std::numeric_limits<size_t>::max()),
          "can_admit_state_entry is overflow-safe");

    // Full LRU eviction simulation mirroring NemoChonkEngine::evict_prefix_state_if_needed.
    struct MockEntry {
        size_t base_bytes = 0;
        std::shared_ptr<V4PrefixStateBlob> v4_blob;
        uint64_t last_use = 0;
        bool pinned = false;
        size_t total_bytes() const noexcept {
            return entry_total_state_bytes(base_bytes, v4_blob.get());
        }
    };

    // Budget for exactly 4 V4 checkpoints: 4 * (30 MiB + 7,913,472 B) = 157,483,008 B.
    const size_t per_v4_entry = kBaseStateBytes + kCoreV7V4BlobBytes;
    const size_t tight_budget = 4u * per_v4_entry;
    std::unordered_map<uint64_t, MockEntry> ring;
    size_t bytes_used = 0;
    uint64_t clock = 0;
    size_t evictions = 0;

    auto make_mock_entry = [&](uint64_t key, bool pinned) {
        // Use lightweight accounting check: full-size blob on first entry, exact size accounting on all.
        auto blob = std::make_shared<V4PrefixStateBlob>();
        blob->v4_cache_class_id = 0x1234ULL;
        blob->ssm_floats = kCoreV7V4SsmFloats;
        blob->conv_floats = kCoreV7V4ConvFloats;
        blob->ssm.resize(kCoreV7V4SsmFloats, 0.0f);
        blob->conv.resize(kCoreV7V4ConvFloats, 0.0f);

        const size_t incoming = entry_total_state_bytes(kBaseStateBytes, blob.get());
        CHECK(incoming == per_v4_entry, "mock entry total_bytes == base + 7,913,472 B");

        while (!ring.empty() && !can_admit_state_entry(bytes_used, incoming, tight_budget)) {
            auto victim = ring.end();
            for (auto it = ring.begin(); it != ring.end(); ++it) {
                if (it->second.pinned) continue;
                if (victim == ring.end() || it->second.last_use < victim->second.last_use) {
                    victim = it;
                }
            }
            if (victim == ring.end()) {
                for (auto it = ring.begin(); it != ring.end(); ++it) {
                    if (victim == ring.end() || it->second.last_use < victim->second.last_use) {
                        victim = it;
                    }
                }
            }
            bytes_used -= victim->second.total_bytes();
            ring.erase(victim);
            ++evictions;
        }
        if (can_admit_state_entry(bytes_used, incoming, tight_budget)) {
            MockEntry e;
            e.base_bytes = kBaseStateBytes;
            e.v4_blob = std::move(blob);
            e.last_use = ++clock;
            e.pinned = pinned;
            bytes_used += e.total_bytes();
            ring.emplace(key, std::move(e));
        }
    };

    // Insert 7 checkpoints into a 4-checkpoint budget; pin key 1, touch key 2 before inserting 5..7.
    make_mock_entry(1, /*pinned=*/true);
    make_mock_entry(2, false);
    make_mock_entry(3, false);
    make_mock_entry(4, false);
    CHECK(ring.size() == 4u && bytes_used == tight_budget && evictions == 0u,
          "4 V4 entries fill tight budget with 0 evictions");

    // Touch key 2 so key 3 becomes the oldest unpinned entry.
    ring.at(2).last_use = ++clock;

    make_mock_entry(5, false); // evicts key 3
    CHECK(ring.size() == 4u && bytes_used == tight_budget && evictions == 1u,
          "5th V4 entry evicts 1 entry and stays strictly within budget");
    CHECK(ring.count(1) == 1u && ring.count(2) == 1u && ring.count(3) == 0u && ring.count(5) == 1u,
          "LRU evicted oldest unpinned key 3 while keeping pinned key 1 and touched key 2");

    make_mock_entry(6, false); // evicts key 4
    make_mock_entry(7, false); // evicts key 2
    CHECK(ring.size() == 4u && bytes_used == tight_budget && evictions == 3u,
          "subsequent inserts maintain exact byte invariant under eviction");
    CHECK(ring.count(1) == 1u && ring.count(5) == 1u && ring.count(6) == 1u && ring.count(7) == 1u,
          "pinned key 1 + newest keys 5,6,7 survive");

    // Clear all entries and verify byte accounting drains cleanly to 0.
    for (auto it = ring.begin(); it != ring.end(); ) {
        bytes_used -= it->second.total_bytes();
        it = ring.erase(it);
    }
    CHECK(bytes_used == 0u && ring.empty(), "byte accounting drains to exact 0");
}

void test_mismatch_rejection_and_untouched_destination() {
    constexpr int kRingSlots = 2;
    constexpr size_t kSsmStride = 64u;
    constexpr size_t kConvStride = 32u;

    V4CacheClassDescriptor d_full;
    d_full.m2_ffn_mode = "full";
    d_full.adapter_sha = "730d3443078b664c";
    const uint64_t cid_full = compute_v4_cache_class_id_u64(d_full);

    V4CacheClassDescriptor d_shared = d_full;
    d_shared.m2_ffn_mode = "shared_only";
    const uint64_t cid_shared = compute_v4_cache_class_id_u64(d_shared);

    V4PrefixStateBlob valid_blob;
    valid_blob.v4_cache_class_id = cid_full;
    valid_blob.ssm_floats = kSsmStride;
    valid_blob.conv_floats = kConvStride;
    valid_blob.ssm.assign(kSsmStride, 1.25f);
    valid_blob.conv.assign(kConvStride, -2.5f);

    CHECK(can_restore_v4_blob(valid_blob, true, cid_full, kSsmStride, kConvStride),
          "can_restore_v4_blob accepts exact match");
    CHECK(!can_restore_v4_blob(static_cast<const V4PrefixStateBlob*>(nullptr),
                               true, cid_full, kSsmStride, kConvStride),
          "rejects nullptr blob");
    CHECK(!can_restore_v4_blob(valid_blob, false, cid_full, kSsmStride, kConvStride),
          "rejects restore when v4_enabled == false");
    CHECK(!can_restore_v4_blob(valid_blob, true, 0ULL, kSsmStride, kConvStride),
          "rejects expected_class_id == 0");
    CHECK(!can_restore_v4_blob(valid_blob, true, cid_shared, kSsmStride, kConvStride),
          "rejects class_id mismatch (full vs shared_only)");
    CHECK(!can_restore_v4_blob(valid_blob, true, cid_full, kSsmStride + 1u, kConvStride),
          "rejects SSM float count mismatch");
    CHECK(!can_restore_v4_blob(valid_blob, true, cid_full, kSsmStride, kConvStride + 1u),
          "rejects Conv float count mismatch");

    // Inconsistent vector size vs declared count.
    V4PrefixStateBlob truncated_vec = valid_blob;
    truncated_vec.ssm.pop_back();
    CHECK(!can_restore_v4_blob(truncated_vec, true, cid_full, kSsmStride, kConvStride),
          "rejects blob whose vector length disagrees with declared ssm_floats");

    // Sentinel destination rings: must remain 100% untouched on EVERY rejected restore!
    const std::vector<float> sentinel_ssm(size_t(kRingSlots) * kSsmStride, 777.0f);
    const std::vector<float> sentinel_conv(size_t(kRingSlots) * kConvStride, -888.0f);
    std::vector<float> dst_ssm = sentinel_ssm;
    std::vector<float> dst_conv = sentinel_conv;
    int copy_calls = 0;
    const auto tracking_copy = [&](void* dst, const void* src, size_t n) -> bool {
        ++copy_calls;
        std::memcpy(dst, src, n);
        return true;
    };

    CHECK(!restore_v4_blob_to_ring(valid_blob, false, cid_full,
                                   dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                   kSsmStride, kConvStride, tracking_copy),
          "restore_v4_blob_to_ring rejects v4_enabled=false");
    CHECK(!restore_v4_blob_to_ring(valid_blob, true, cid_shared,
                                   dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                   kSsmStride, kConvStride, tracking_copy),
          "restore_v4_blob_to_ring rejects class_id mismatch");
    CHECK(!restore_v4_blob_to_ring(valid_blob, true, cid_full,
                                   dst_ssm.data(), dst_conv.data(), -1, kRingSlots,
                                   kSsmStride, kConvStride, tracking_copy),
          "restore_v4_blob_to_ring rejects negative target_slot");
    CHECK(!restore_v4_blob_to_ring(valid_blob, true, cid_full,
                                   dst_ssm.data(), dst_conv.data(), kRingSlots, kRingSlots,
                                   kSsmStride, kConvStride, tracking_copy),
          "restore_v4_blob_to_ring rejects out-of-range target_slot");
    CHECK(copy_calls == 0 && dst_ssm == sentinel_ssm && dst_conv == sentinel_conv,
          "rejected blob restores execute 0 copies and leave destination ring 100% untouched");

    // Wire corruption tests: bad magic, bad version, wrong class ID, truncated size, oversized buffer.
    std::vector<uint8_t> wire(v4_wire_bytes(kSsmStride, kConvStride), 0u);
    CHECK(pack_v4_blob_wire(valid_blob, wire.data(), wire.size()), "pack valid wire");

    {
        auto bad_magic = wire;
        bad_magic[0] ^= 0xFFu;
        CHECK(!restore_v4_wire_to_ring(bad_magic.data(), bad_magic.size(), true, cid_full,
                                       dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                       kSsmStride, kConvStride, tracking_copy),
              "wire restore rejects corrupted magic");
    }
    {
        auto bad_ver = wire;
        V4WireHeader h{};
        std::memcpy(&h, bad_ver.data(), sizeof(h));
        h.version = 99u;
        std::memcpy(bad_ver.data(), &h, sizeof(h));
        CHECK(!restore_v4_wire_to_ring(bad_ver.data(), bad_ver.size(), true, cid_full,
                                       dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                       kSsmStride, kConvStride, tracking_copy),
              "wire restore rejects unsupported version");
    }
    {
        CHECK(!restore_v4_wire_to_ring(wire.data(), wire.size(), true, cid_shared,
                                       dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                       kSsmStride, kConvStride, tracking_copy),
              "wire restore rejects class_id mismatch");
        CHECK(!restore_v4_wire_to_ring(wire.data(), wire.size() - 4u, true, cid_full,
                                       dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                       kSsmStride, kConvStride, tracking_copy),
              "wire restore rejects truncated buffer");
        auto oversized = wire;
        oversized.push_back(0u);
        CHECK(!restore_v4_wire_to_ring(oversized.data(), oversized.size(), true, cid_full,
                                       dst_ssm.data(), dst_conv.data(), 0, kRingSlots,
                                       kSsmStride, kConvStride, tracking_copy),
              "wire restore rejects oversized buffer");
    }
    CHECK(copy_calls == 0 && dst_ssm == sentinel_ssm && dst_conv == sentinel_conv,
          "rejected wire restores execute 0 copies and leave destination ring 100% untouched");

    // Failed copy callback cleans up out_blob on capture.
    const auto failing_copy = [](void*, const void*, size_t) -> bool { return false; };
    V4PrefixStateBlob failed_blob = valid_blob;
    CHECK(!capture_v4_blob_from_ring(sentinel_ssm.data(), sentinel_conv.data(), 0, kRingSlots,
                                     kSsmStride, kConvStride, cid_full, failed_blob, failing_copy),
          "capture returns false when copy callback fails");
    CHECK(failed_blob.empty() && failed_blob.v4_cache_class_id == 0ULL,
          "failed capture clears out_blob cleanly");
}

} // namespace

int main() {
    test_v4_disabled_bit_identity();
    test_v4_enabled_hash_isolation();
    test_exact_7913472_blob_pack_unpack_roundtrip();
    test_ring_slot_offset_math_and_capture_restore();
    test_budget_accounting_and_lru_eviction();
    test_mismatch_rejection_and_untouched_destination();

    std::printf("test_v4_prefix_cache_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
