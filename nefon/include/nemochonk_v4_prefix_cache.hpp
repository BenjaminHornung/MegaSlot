#pragma once

// Wave-47B / V4-Full-Speed Part 2: V4-Nested-Exact 2x1 Prefix-Cache Support.
//
// Header-only C++20 module with ZERO CUDA/HIP header dependency in host builds
// (compiles cleanly with g++ -std=c++20 under ASan/UBSan). Optional async
// cudaMemcpyAsync helpers activate automatically under __HIPCC__ / __CUDACC__.
//
// Responsibilities:
//   1. Namespace-safe prefix hash salting (`mix_v4_prefix_seed`,
//      `mix_v4_prefix_seed_128`, `v4_class_hash_128`) so:
//        - v4_enabled == false is 100% bit-identical to legacy non-V4 hashes.
//        - v4_enabled == true strictly isolates non-V4, V4 full, V4 shared_only,
//          skip/reuse_routes, distinct adapter SHAs, k_micro, and micro_skip_tau.
//   2. V4 GDP M2-lane State Imprint Blob (`V4PrefixStateBlob`):
//        - Stores v4_cache_class_id + 8 L3-pair SSM states (8 * 196,608 =
//          1,572,864 floats = 6,291,456 B = 6.000 MiB) + 8 L3-pair Conv states
//          (8 * 50,688 = 405,504 floats = 1,622,016 B = 1.546875 MiB), totaling
//          7,913,472 B (7.546875 MiB) per saved checkpoint.
//        - Exact byte accounting (`v4_extra_bytes`, `v4_payload_bytes`,
//          `v4_wire_bytes`) so `prefix_state_bytes_used_` and LRU eviction never
//          exceed the host RAM budget.
//        - Ring-slot offset math matching `save_prefix_boundaries` and
//          `save_prefix_state_at_slot`, templated D2H/H2D capture/restore
//          helpers, raw 7,913,472 B pack/unpack, self-describing 32 B wire
//          envelope for `state_bytes` / `PrefixDiskSpill`, and strict class-ID
//          + shape validation (`can_restore_v4_blob`, `can_restore_v4_wire`).

#include "prefix_hash.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace v4_prefix {

// ============================================================================
// Core v7 2x1 V4 GDP M2-lane geometry constants
// ============================================================================

inline constexpr size_t kV4NumPairs               = 8u;
inline constexpr size_t kCoreV7V4SsmPerPairFloats = 196608u; // V_H * DV * DK
inline constexpr size_t kCoreV7V4ConvPerPairFloats = 50688u; // C * (conv_k - 1)
inline constexpr size_t kCoreV7V4SsmFloats        = kV4NumPairs * kCoreV7V4SsmPerPairFloats;  // 1,572,864
inline constexpr size_t kCoreV7V4ConvFloats       = kV4NumPairs * kCoreV7V4ConvPerPairFloats; //   405,504
inline constexpr size_t kCoreV7V4BlobFloats       = kCoreV7V4SsmFloats + kCoreV7V4ConvFloats; // 1,978,368
inline constexpr size_t kCoreV7V4SsmBytes         = kCoreV7V4SsmFloats * sizeof(float);       // 6,291,456 B
inline constexpr size_t kCoreV7V4ConvBytes        = kCoreV7V4ConvFloats * sizeof(float);      // 1,622,016 B
inline constexpr size_t kCoreV7V4BlobBytes        = kCoreV7V4BlobFloats * sizeof(float);      // 7,913,472 B

static_assert(kCoreV7V4SsmFloats == 1572864u, "Core v7 V4 SSM float count must be 1,572,864");
static_assert(kCoreV7V4ConvFloats == 405504u, "Core v7 V4 Conv float count must be 405,504");
static_assert(kCoreV7V4BlobBytes == 7913472u, "Core v7 V4 blob byte size must be 7,913,472 B");

// Domain separation constants (non-zero, distinct per purpose).
inline constexpr uint64_t kV4PrefixDomainHi    = 0x5634505245464958ULL; // "V4PREFIX"
inline constexpr uint64_t kV4PrefixDomainLo    = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kV4ClassHashDomainHi = 0x5634434C41535348ULL; // "V4CLASSH"
inline constexpr uint64_t kV4ClassHashDomainLo = 0xD1B54A32D192ED03ULL;
inline constexpr uint64_t kV4NonZeroFallbackId = 0x5634434C41535331ULL; // "V4CLASS1"

// Self-describing wire envelope header for embedding V4 state in state_bytes / PrefixDiskSpill.
inline constexpr uint32_t kV4WireMagic   = 0x34565053u; // "SPV4" (little-endian)
inline constexpr uint32_t kV4WireVersion = 1u;

struct V4WireHeader {
    uint32_t magic             = kV4WireMagic;
    uint32_t version           = kV4WireVersion;
    uint64_t v4_cache_class_id = 0;
    uint64_t ssm_floats        = 0;
    uint64_t conv_floats       = 0;
};

static_assert(sizeof(V4WireHeader) == 32u, "V4WireHeader must be exactly 32 bytes");
inline constexpr size_t kV4WireHeaderBytes = sizeof(V4WireHeader);

// ============================================================================
// 1. Namespace-safe hash salting & cache class ID
// ============================================================================

constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Descriptor capturing every V4 runtime knob that affects KV or M2 GDP states.
struct V4CacheClassDescriptor {
    std::string_view mode           = "nested_exact";
    std::string_view kv_policy      = "per_loop";
    std::string_view span           = "full36";
    int              k_macro        = 1;
    int              k_micro        = 2;
    std::string_view m2_ffn_mode    = "full"; // full | shared_only | skip | reuse_routes
    std::string_view adapter_sha    = "";     // 16-hex prefix or full 64-hex SHA-256
    float            micro_skip_tau = 0.0f;   // <= 0 or non-finite -> disabled (canonical 0)
};

// Canonical human-readable cache class string.
// Preserves backward compatibility with compute_cache_class_id() + ":sha=..." when
// micro_skip_tau <= 0, and appends an exact IEEE-754 hex tag when micro_skip_tau > 0.
inline std::string canonical_v4_class_string(const V4CacheClassDescriptor& d) {
    const int r = (d.k_macro > 2) ? d.k_macro : 2;
    const int n_cls = 2 * r - 3;
    std::string out;
    out.reserve(128);
    out += "v4:";
    out += d.mode;
    out += ':';
    out += d.kv_policy;
    out += ':';
    out += d.span;
    out += ":kmac";
    out += std::to_string(d.k_macro);
    out += ":kmic";
    out += std::to_string(d.k_micro);
    out += ":2R3=";
    out += std::to_string(n_cls);
    if (!d.m2_ffn_mode.empty() && d.m2_ffn_mode != "full") {
        out += ":ffnm2=";
        out += d.m2_ffn_mode;
    }
    if (!d.adapter_sha.empty()) {
        out += ":sha=";
        const size_t n = (d.adapter_sha.size() > 16u) ? 16u : d.adapter_sha.size();
        out.append(d.adapter_sha.data(), n);
    }
    if (std::isfinite(d.micro_skip_tau) && d.micro_skip_tau > 0.0f) {
        const uint32_t bits = std::bit_cast<uint32_t>(d.micro_skip_tau);
        char buf[24];
        std::snprintf(buf, sizeof(buf), ":skip=%08x", static_cast<unsigned>(bits));
        out += buf;
    }
    return out;
}

// Deterministic, zero-dependency 64-bit hash of a V4 cache class string.
// Returns 0 for empty input; guaranteed non-zero for any non-empty input.
inline uint64_t hash_v4_class_id_u64(std::string_view class_str) noexcept {
    if (class_str.empty()) return 0ULL;
    uint64_t h1 = 0xCBF29CE484222325ULL ^ kV4ClassHashDomainHi;
    uint64_t h2 = 0x84222325CBF29CE4ULL ^ kV4ClassHashDomainLo;
    for (size_t i = 0; i < class_str.size(); ++i) {
        const uint64_t b = static_cast<uint64_t>(static_cast<unsigned char>(class_str[i]));
        h1 ^= b;
        h1 *= 0x100000001B3ULL;
        h2 = splitmix64(h2 ^ ((b + 1ULL) * (static_cast<uint64_t>(i) + 1ULL)));
    }
    const uint64_t len_mix = splitmix64(static_cast<uint64_t>(class_str.size()) ^ kV4PrefixDomainLo);
    const uint64_t out = splitmix64(h1 ^ len_mix) ^ splitmix64(h2 + 0x9E3779B97F4A7C15ULL);
    return (out != 0ULL) ? out : kV4NonZeroFallbackId;
}

// Returns 0 when k_micro <= 1 (V4 structural bypass), otherwise a non-zero 64-bit class ID.
inline uint64_t compute_v4_cache_class_id_u64(const V4CacheClassDescriptor& d) {
    if (d.k_micro <= 1) return 0ULL;
    return hash_v4_class_id_u64(canonical_v4_class_string(d));
}

// Namespace-safe 64-bit prefix seed salting.
//   - v4_enabled == false: returns `base_seed` 100% bit-identical.
//   - v4_enabled == true:  non-linearly mixes `base_seed` with a non-zero V4 domain
//     salt derived from `v4_cache_class_id`. Even v4_cache_class_id == 0 stays
//     strictly isolated from v4_enabled == false.
constexpr uint64_t mix_v4_prefix_seed(
    uint64_t base_seed,
    bool v4_enabled,
    uint64_t v4_cache_class_id) noexcept
{
    if (!v4_enabled) return base_seed;
    const uint64_t salt1 = splitmix64(v4_cache_class_id ^ kV4PrefixDomainHi);
    const uint64_t salt2 = splitmix64(v4_cache_class_id + kV4PrefixDomainLo);
    const uint64_t mixed = splitmix64(base_seed ^ salt1) ^ salt2;
    // Guard against the 2^-64 fixed-point edge case where mixed == base_seed.
    return (mixed != base_seed) ? mixed : (mixed ^ 0xA5A5A5A55A5A5A5AULL);
}

// Namespace-safe 128-bit prefix seed salting matching `hf::Hash128` in nemochonk_engine.cu.
//   - v4_enabled == false: returns `base_seed` 100% bit-identical.
//   - v4_enabled == true:  independent avalanche mixing of both 64-bit lanes with cross-lane diffusion.
constexpr Hash128 mix_v4_prefix_seed_128(
    Hash128 base_seed,
    bool v4_enabled,
    uint64_t v4_cache_class_id) noexcept
{
    if (!v4_enabled) return base_seed;
    const uint64_t s_hi = splitmix64(v4_cache_class_id ^ kV4PrefixDomainHi);
    const uint64_t s_lo = splitmix64(v4_cache_class_id ^ kV4PrefixDomainLo);
    Hash128 out{
        splitmix64(base_seed.hi ^ s_hi) ^ splitmix64(base_seed.lo + s_lo),
        splitmix64(base_seed.lo ^ s_lo) ^ splitmix64(base_seed.hi + s_hi)
    };
    if (out == base_seed) {
        out.hi ^= kV4PrefixDomainHi;
        out.lo ^= kV4PrefixDomainLo;
    }
    return out;
}

// 128-bit V4 cache class hash suitable for `NemoChonkEngine::v4_cache_class_hash_`.
// Uses domain tags distinct from `mix_v4_prefix_seed_128` so combining both never cancels.
// Returns {0, 0} when v4_enabled == false (0-bit identity when XORed into active_prefix_state_hash).
constexpr Hash128 v4_class_hash_128(bool v4_enabled, uint64_t v4_cache_class_id) noexcept {
    if (!v4_enabled) return Hash128{0ULL, 0ULL};
    Hash128 out{
        splitmix64(v4_cache_class_id ^ kV4ClassHashDomainHi),
        splitmix64(v4_cache_class_id ^ kV4ClassHashDomainLo)
    };
    if (out.is_zero()) {
        out.hi = kV4ClassHashDomainHi;
        out.lo = kV4ClassHashDomainLo;
    }
    return out;
}

// Convenience overload accepting a precomputed 128-bit V4 class hash.
constexpr Hash128 mix_v4_prefix_seed_128(
    Hash128 base_seed,
    bool v4_enabled,
    Hash128 v4_class_hash) noexcept
{
    if (!v4_enabled) return base_seed;
    const uint64_t folded = splitmix64(v4_class_hash.hi) ^ splitmix64(v4_class_hash.lo + kV4PrefixDomainLo);
    return mix_v4_prefix_seed_128(base_seed, true, folded);
}

// ============================================================================
// 2. Exact byte accounting & host RAM budget helpers
// ============================================================================

// Overflow-safe raw float payload size in bytes: (ssm_floats + conv_floats) * sizeof(float).
// Returns 0 on overflow or zero counts.
constexpr size_t v4_payload_bytes(size_t ssm_floats, size_t conv_floats) noexcept {
    constexpr size_t kMaxFloats = std::numeric_limits<size_t>::max() / sizeof(float);
    if (ssm_floats == 0u || conv_floats == 0u) return 0u;
    if (ssm_floats > kMaxFloats || conv_floats > kMaxFloats - ssm_floats) return 0u;
    return (ssm_floats + conv_floats) * sizeof(float);
}

// Overflow-safe self-describing wire size in bytes: 32 B header + raw payload bytes.
constexpr size_t v4_wire_bytes(size_t ssm_floats, size_t conv_floats) noexcept {
    const size_t payload = v4_payload_bytes(ssm_floats, conv_floats);
    if (payload == 0u || payload > std::numeric_limits<size_t>::max() - kV4WireHeaderBytes) return 0u;
    return kV4WireHeaderBytes + payload;
}

// Extra bytes added per checkpoint when V4 is enabled (0 when disabled).
constexpr size_t v4_extra_bytes(
    bool v4_enabled,
    size_t ssm_floats = kCoreV7V4SsmFloats,
    size_t conv_floats = kCoreV7V4ConvFloats,
    bool include_wire_header = false) noexcept
{
    if (!v4_enabled) return 0u;
    return include_wire_header ? v4_wire_bytes(ssm_floats, conv_floats)
                               : v4_payload_bytes(ssm_floats, conv_floats);
}

constexpr bool can_admit_state_entry(
    size_t bytes_used,
    size_t incoming_bytes,
    size_t budget_bytes) noexcept
{
    return incoming_bytes > 0u &&
           incoming_bytes <= budget_bytes &&
           bytes_used <= budget_bytes - incoming_bytes;
}

constexpr size_t max_checkpoints_for_budget(
    size_t budget_bytes,
    size_t base_state_bytes,
    bool v4_enabled,
    size_t ssm_floats = kCoreV7V4SsmFloats,
    size_t conv_floats = kCoreV7V4ConvFloats,
    bool include_wire_header = false) noexcept
{
    const size_t extra = v4_extra_bytes(v4_enabled, ssm_floats, conv_floats, include_wire_header);
    if (base_state_bytes > std::numeric_limits<size_t>::max() - extra) return 0u;
    const size_t per_ckpt = base_state_bytes + extra;
    return (per_ckpt > 0u) ? (budget_bytes / per_ckpt) : 0u;
}

// ============================================================================
// 3. V4 GDP M2-lane State Imprint Blob (`V4PrefixStateBlob`)
// ============================================================================

struct V4PrefixStateBlob {
    uint64_t v4_cache_class_id = 0;
    size_t   ssm_floats        = 0;
    size_t   conv_floats       = 0;
    std::vector<float> ssm;  // [ssm_floats],  Core v7 2x1: 1,572,864 floats (6.000 MiB)
    std::vector<float> conv; // [conv_floats], Core v7 2x1:   405,504 floats (1.547 MiB)

    bool empty() const noexcept {
        return ssm.empty() && conv.empty();
    }

    bool sizes_consistent() const noexcept {
        return v4_cache_class_id != 0ULL &&
               ssm_floats > 0u &&
               conv_floats > 0u &&
               ssm.size() == ssm_floats &&
               conv.size() == conv_floats;
    }

    size_t ssm_bytes() const noexcept { return ssm.size() * sizeof(float); }
    size_t conv_bytes() const noexcept { return conv.size() * sizeof(float); }
    size_t payload_bytes() const noexcept { return ssm_bytes() + conv_bytes(); }

    // Exact extra host-RAM bytes consumed by this V4 imprint blob (7,913,472 B on Core v7 2x1).
    size_t v4_extra_bytes() const noexcept { return payload_bytes(); }

    void clear() noexcept {
        v4_cache_class_id = 0;
        ssm_floats = 0;
        conv_floats = 0;
        ssm.clear();
        conv.clear();
    }
};

inline size_t v4_extra_bytes(const V4PrefixStateBlob* blob) noexcept {
    return blob ? blob->v4_extra_bytes() : 0u;
}

inline size_t entry_total_state_bytes(size_t base_state_bytes, const V4PrefixStateBlob* blob) noexcept {
    return base_state_bytes + v4_extra_bytes(blob);
}

// ============================================================================
// 4. Strict validation on restore
// ============================================================================

inline bool can_restore_v4_blob(
    const V4PrefixStateBlob& blob,
    bool v4_enabled,
    uint64_t expected_class_id,
    size_t expected_ssm_floats,
    size_t expected_conv_floats) noexcept
{
    if (!v4_enabled) return false;
    if (expected_class_id == 0ULL || expected_ssm_floats == 0u || expected_conv_floats == 0u) {
        return false;
    }
    if (blob.v4_cache_class_id != expected_class_id) return false;
    if (blob.ssm_floats != expected_ssm_floats || blob.conv_floats != expected_conv_floats) {
        return false;
    }
    if (blob.ssm.size() != expected_ssm_floats || blob.conv.size() != expected_conv_floats) {
        return false;
    }
    return true;
}

inline bool can_restore_v4_blob(
    const V4PrefixStateBlob* blob,
    bool v4_enabled,
    uint64_t expected_class_id,
    size_t expected_ssm_floats,
    size_t expected_conv_floats) noexcept
{
    return blob != nullptr &&
           can_restore_v4_blob(*blob, v4_enabled, expected_class_id,
                               expected_ssm_floats, expected_conv_floats);
}

inline bool can_restore_v4_wire(
    const uint8_t* wire_ptr,
    size_t wire_bytes,
    bool v4_enabled,
    uint64_t expected_class_id,
    size_t expected_ssm_floats,
    size_t expected_conv_floats) noexcept
{
    if (!v4_enabled || wire_ptr == nullptr) return false;
    if (expected_class_id == 0ULL || expected_ssm_floats == 0u || expected_conv_floats == 0u) {
        return false;
    }
    const size_t expected_total = v4_wire_bytes(expected_ssm_floats, expected_conv_floats);
    if (expected_total == 0u || wire_bytes != expected_total) return false;

    V4WireHeader hdr{};
    std::memcpy(&hdr, wire_ptr, sizeof(V4WireHeader));
    if (hdr.magic != kV4WireMagic || hdr.version != kV4WireVersion) return false;
    if (hdr.v4_cache_class_id != expected_class_id) return false;
    if (hdr.ssm_floats != static_cast<uint64_t>(expected_ssm_floats)) return false;
    if (hdr.conv_floats != static_cast<uint64_t>(expected_conv_floats)) return false;
    return true;
}

// ============================================================================
// 5. Raw (exact 7,913,472 B) & Wire (32 B + payload) pack / unpack
// ============================================================================

inline bool pack_v4_blob_raw(
    const V4PrefixStateBlob& blob,
    uint8_t* dst,
    size_t dst_bytes) noexcept
{
    if (!blob.sizes_consistent() || dst == nullptr) return false;
    const size_t need = blob.payload_bytes();
    if (need == 0u || dst_bytes != need) return false;
    const size_t s_bytes = blob.ssm_bytes();
    const size_t c_bytes = blob.conv_bytes();
    std::memcpy(dst, blob.ssm.data(), s_bytes);
    std::memcpy(dst + s_bytes, blob.conv.data(), c_bytes);
    return true;
}

inline std::vector<uint8_t> pack_v4_blob_raw(const V4PrefixStateBlob& blob) {
    if (!blob.sizes_consistent()) return {};
    std::vector<uint8_t> out(blob.payload_bytes());
    if (!pack_v4_blob_raw(blob, out.data(), out.size())) return {};
    return out;
}

inline bool unpack_v4_blob_raw(
    const uint8_t* src,
    size_t src_bytes,
    uint64_t v4_cache_class_id,
    size_t expected_ssm_floats,
    size_t expected_conv_floats,
    V4PrefixStateBlob& out)
{
    const size_t need = v4_payload_bytes(expected_ssm_floats, expected_conv_floats);
    if (src == nullptr || v4_cache_class_id == 0ULL || need == 0u || src_bytes != need) {
        out.clear();
        return false;
    }
    const size_t s_bytes = expected_ssm_floats * sizeof(float);
    const size_t c_bytes = expected_conv_floats * sizeof(float);
    out.v4_cache_class_id = v4_cache_class_id;
    out.ssm_floats = expected_ssm_floats;
    out.conv_floats = expected_conv_floats;
    out.ssm.resize(expected_ssm_floats);
    out.conv.resize(expected_conv_floats);
    std::memcpy(out.ssm.data(), src, s_bytes);
    std::memcpy(out.conv.data(), src + s_bytes, c_bytes);
    return true;
}

inline bool pack_v4_blob_wire(
    const V4PrefixStateBlob& blob,
    uint8_t* dst,
    size_t dst_bytes) noexcept
{
    if (!blob.sizes_consistent() || dst == nullptr) return false;
    const size_t need = v4_wire_bytes(blob.ssm_floats, blob.conv_floats);
    if (need == 0u || dst_bytes != need) return false;
    V4WireHeader hdr{};
    hdr.magic = kV4WireMagic;
    hdr.version = kV4WireVersion;
    hdr.v4_cache_class_id = blob.v4_cache_class_id;
    hdr.ssm_floats = static_cast<uint64_t>(blob.ssm_floats);
    hdr.conv_floats = static_cast<uint64_t>(blob.conv_floats);
    std::memcpy(dst, &hdr, sizeof(V4WireHeader));
    return pack_v4_blob_raw(blob, dst + sizeof(V4WireHeader), dst_bytes - sizeof(V4WireHeader));
}

inline bool unpack_v4_blob_wire(
    const uint8_t* src,
    size_t src_bytes,
    bool v4_enabled,
    uint64_t expected_class_id,
    size_t expected_ssm_floats,
    size_t expected_conv_floats,
    V4PrefixStateBlob& out)
{
    if (!can_restore_v4_wire(src, src_bytes, v4_enabled, expected_class_id,
                             expected_ssm_floats, expected_conv_floats)) {
        out.clear();
        return false;
    }
    return unpack_v4_blob_raw(
        src + sizeof(V4WireHeader),
        src_bytes - sizeof(V4WireHeader),
        expected_class_id,
        expected_ssm_floats,
        expected_conv_floats,
        out);
}

// ============================================================================
// 6. Ring-slot offset math (matches `save_prefix_boundaries` & `save_prefix_state_at_slot`)
// ============================================================================

constexpr int resolve_ring_slot(
    int ring_slot,
    int current_ring_slot,
    int ring_slots) noexcept
{
    if (ring_slots <= 0) return -1;
    if (ring_slot >= 0 && ring_slot < ring_slots) return ring_slot;
    if (current_ring_slot >= 0 && current_ring_slot < ring_slots) return current_ring_slot;
    return -1;
}

// Computes the exact ring slot holding recurrent GDP state at `boundary_pos` for a span
// advancing from `old_pos` to `new_pos`, matching `NemoChonkEngine::save_prefix_boundaries`.
// Returns -1 when the boundary state is not resident in the ring.
constexpr int boundary_ring_slot(
    int old_pos,
    int boundary_pos,
    int new_pos,
    int ring_base_slot,
    int current_ring_slot,
    int ring_slots) noexcept
{
    if (ring_slots <= 0) return -1;
    if (boundary_pos == new_pos) {
        return resolve_ring_slot(current_ring_slot, current_ring_slot, ring_slots);
    }
    if (ring_base_slot >= 0 && ring_base_slot < ring_slots &&
        boundary_pos > old_pos && boundary_pos < new_pos) {
        const int step_idx = boundary_pos - old_pos - 1;
        if (step_idx >= 0 && step_idx < ring_slots) {
            return static_cast<int>(
                (static_cast<size_t>(ring_base_slot) + static_cast<size_t>(step_idx)) %
                static_cast<size_t>(ring_slots));
        }
    }
    return -1;
}

constexpr size_t v4_slot_elem_offset(int slot, size_t stride_floats) noexcept {
    return (slot >= 0) ? (static_cast<size_t>(slot) * stride_floats) : 0u;
}

constexpr size_t v4_slot_byte_offset(int slot, size_t stride_floats) noexcept {
    return v4_slot_elem_offset(slot, stride_floats) * sizeof(float);
}

// ============================================================================
// 7. Templated host/device capture & restore helpers (zero CUDA dependency)
// ============================================================================

// Captures slot `slot` from contiguous V4 GDP SSM + Conv rings into a `V4PrefixStateBlob`.
// CopyFn signature: `bool(void* dst, const void* src, size_t bytes)`
template <typename CopyFn>
inline bool capture_v4_blob_from_ring(
    const float* ssm_ring_base,
    const float* conv_ring_base,
    int slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    uint64_t v4_cache_class_id,
    V4PrefixStateBlob& out_blob,
    CopyFn&& copy_d2h)
{
    if (ssm_ring_base == nullptr || conv_ring_base == nullptr ||
        ring_slots <= 0 || slot < 0 || slot >= ring_slots ||
        ssm_stride_floats == 0u || conv_stride_floats == 0u ||
        v4_cache_class_id == 0ULL) {
        out_blob.clear();
        return false;
    }
    const size_t s_bytes = ssm_stride_floats * sizeof(float);
    const size_t c_bytes = conv_stride_floats * sizeof(float);
    const float* s_src = ssm_ring_base + v4_slot_elem_offset(slot, ssm_stride_floats);
    const float* c_src = conv_ring_base + v4_slot_elem_offset(slot, conv_stride_floats);

    out_blob.ssm.resize(ssm_stride_floats);
    out_blob.conv.resize(conv_stride_floats);
    if (!copy_d2h(out_blob.ssm.data(), s_src, s_bytes) ||
        !copy_d2h(out_blob.conv.data(), c_src, c_bytes)) {
        out_blob.clear();
        return false;
    }
    out_blob.v4_cache_class_id = v4_cache_class_id;
    out_blob.ssm_floats = ssm_stride_floats;
    out_blob.conv_floats = conv_stride_floats;
    return true;
}

// Validates and restores a `V4PrefixStateBlob` into slot `target_slot` (typically 0) of the V4 rings.
// Rejects any class-ID, flag, or geometry mismatch WITHOUT touching destination buffers.
template <typename CopyFn>
inline bool restore_v4_blob_to_ring(
    const V4PrefixStateBlob& blob,
    bool v4_enabled,
    uint64_t expected_class_id,
    float* ssm_ring_base,
    float* conv_ring_base,
    int target_slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    CopyFn&& copy_h2d)
{
    if (!can_restore_v4_blob(blob, v4_enabled, expected_class_id,
                             ssm_stride_floats, conv_stride_floats)) {
        return false;
    }
    if (ssm_ring_base == nullptr || conv_ring_base == nullptr ||
        ring_slots <= 0 || target_slot < 0 || target_slot >= ring_slots) {
        return false;
    }
    float* s_dst = ssm_ring_base + v4_slot_elem_offset(target_slot, ssm_stride_floats);
    float* c_dst = conv_ring_base + v4_slot_elem_offset(target_slot, conv_stride_floats);
    return copy_h2d(s_dst, blob.ssm.data(), blob.ssm_bytes()) &&
           copy_h2d(c_dst, blob.conv.data(), blob.conv_bytes());
}

// Zero-extra-copy capture directly from V4 rings into a self-describing wire slice
// (e.g., tail of `h_prefix_stage_` or `st_shared` in `NemoChonkEngine`).
template <typename CopyFn>
inline bool capture_v4_wire_from_ring(
    const float* ssm_ring_base,
    const float* conv_ring_base,
    int slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    uint64_t v4_cache_class_id,
    uint8_t* dst_wire,
    size_t dst_wire_bytes,
    CopyFn&& copy_d2h)
{
    const size_t need = v4_wire_bytes(ssm_stride_floats, conv_stride_floats);
    if (ssm_ring_base == nullptr || conv_ring_base == nullptr || dst_wire == nullptr ||
        ring_slots <= 0 || slot < 0 || slot >= ring_slots ||
        v4_cache_class_id == 0ULL || need == 0u || dst_wire_bytes != need) {
        return false;
    }
    V4WireHeader hdr{};
    hdr.magic = kV4WireMagic;
    hdr.version = kV4WireVersion;
    hdr.v4_cache_class_id = v4_cache_class_id;
    hdr.ssm_floats = static_cast<uint64_t>(ssm_stride_floats);
    hdr.conv_floats = static_cast<uint64_t>(conv_stride_floats);
    std::memcpy(dst_wire, &hdr, sizeof(V4WireHeader));

    const size_t s_bytes = ssm_stride_floats * sizeof(float);
    const size_t c_bytes = conv_stride_floats * sizeof(float);
    const float* s_src = ssm_ring_base + v4_slot_elem_offset(slot, ssm_stride_floats);
    const float* c_src = conv_ring_base + v4_slot_elem_offset(slot, conv_stride_floats);
    return copy_d2h(dst_wire + sizeof(V4WireHeader), s_src, s_bytes) &&
           copy_d2h(dst_wire + sizeof(V4WireHeader) + s_bytes, c_src, c_bytes);
}

// Validates wire header and restores directly into V4 rings without intermediate heap copies.
// Rejects any mismatch WITHOUT touching destination buffers.
template <typename CopyFn>
inline bool restore_v4_wire_to_ring(
    const uint8_t* src_wire,
    size_t src_wire_bytes,
    bool v4_enabled,
    uint64_t expected_class_id,
    float* ssm_ring_base,
    float* conv_ring_base,
    int target_slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    CopyFn&& copy_h2d)
{
    if (!can_restore_v4_wire(src_wire, src_wire_bytes, v4_enabled, expected_class_id,
                             ssm_stride_floats, conv_stride_floats)) {
        return false;
    }
    if (ssm_ring_base == nullptr || conv_ring_base == nullptr ||
        ring_slots <= 0 || target_slot < 0 || target_slot >= ring_slots) {
        return false;
    }
    const size_t s_bytes = ssm_stride_floats * sizeof(float);
    const size_t c_bytes = conv_stride_floats * sizeof(float);
    float* s_dst = ssm_ring_base + v4_slot_elem_offset(target_slot, ssm_stride_floats);
    float* c_dst = conv_ring_base + v4_slot_elem_offset(target_slot, conv_stride_floats);
    return copy_h2d(s_dst, src_wire + sizeof(V4WireHeader), s_bytes) &&
           copy_h2d(c_dst, src_wire + sizeof(V4WireHeader) + s_bytes, c_bytes);
}

// ============================================================================
// 8. Optional CUDA/HIP async stream helpers (active only under HIPCC/NVCC)
// ============================================================================

#if defined(__HIPCC__) || defined(__CUDACC__)

inline bool capture_v4_blob_d2h_async(
    const float* d_v4_ssm_ring,
    const float* d_v4_conv_ring,
    int slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    uint64_t v4_cache_class_id,
    V4PrefixStateBlob& out_blob,
    cudaStream_t stream,
    cudaError_t* out_err = nullptr)
{
    cudaError_t last_err = cudaSuccess;
    const bool ok = capture_v4_blob_from_ring(
        d_v4_ssm_ring, d_v4_conv_ring, slot, ring_slots,
        ssm_stride_floats, conv_stride_floats, v4_cache_class_id, out_blob,
        [stream, &last_err](void* dst, const void* src, size_t n) -> bool {
            last_err = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream);
            return last_err == cudaSuccess;
        });
    if (out_err) *out_err = last_err;
    return ok;
}

inline bool restore_v4_blob_h2d_async(
    const V4PrefixStateBlob& blob,
    bool v4_enabled,
    uint64_t expected_class_id,
    float* d_v4_ssm_ring,
    float* d_v4_conv_ring,
    int target_slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    cudaStream_t stream,
    cudaError_t* out_err = nullptr)
{
    cudaError_t last_err = cudaSuccess;
    const bool ok = restore_v4_blob_to_ring(
        blob, v4_enabled, expected_class_id,
        d_v4_ssm_ring, d_v4_conv_ring, target_slot, ring_slots,
        ssm_stride_floats, conv_stride_floats,
        [stream, &last_err](void* dst, const void* src, size_t n) -> bool {
            last_err = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream);
            return last_err == cudaSuccess;
        });
    if (out_err) *out_err = last_err;
    return ok;
}

inline bool capture_v4_wire_d2h_async(
    const float* d_v4_ssm_ring,
    const float* d_v4_conv_ring,
    int slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    uint64_t v4_cache_class_id,
    uint8_t* dst_wire,
    size_t dst_wire_bytes,
    cudaStream_t stream,
    cudaError_t* out_err = nullptr)
{
    cudaError_t last_err = cudaSuccess;
    const bool ok = capture_v4_wire_from_ring(
        d_v4_ssm_ring, d_v4_conv_ring, slot, ring_slots,
        ssm_stride_floats, conv_stride_floats, v4_cache_class_id,
        dst_wire, dst_wire_bytes,
        [stream, &last_err](void* dst, const void* src, size_t n) -> bool {
            last_err = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream);
            return last_err == cudaSuccess;
        });
    if (out_err) *out_err = last_err;
    return ok;
}

inline bool restore_v4_wire_h2d_async(
    const uint8_t* src_wire,
    size_t src_wire_bytes,
    bool v4_enabled,
    uint64_t expected_class_id,
    float* d_v4_ssm_ring,
    float* d_v4_conv_ring,
    int target_slot,
    int ring_slots,
    size_t ssm_stride_floats,
    size_t conv_stride_floats,
    cudaStream_t stream,
    cudaError_t* out_err = nullptr)
{
    cudaError_t last_err = cudaSuccess;
    const bool ok = restore_v4_wire_to_ring(
        src_wire, src_wire_bytes, v4_enabled, expected_class_id,
        d_v4_ssm_ring, d_v4_conv_ring, target_slot, ring_slots,
        ssm_stride_floats, conv_stride_floats,
        [stream, &last_err](void* dst, const void* src, size_t n) -> bool {
            last_err = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream);
            return last_err == cudaSuccess;
        });
    if (out_err) *out_err = last_err;
    return ok;
}

#endif // defined(__HIPCC__) || defined(__CUDACC__)

} // namespace v4_prefix
} // namespace nemochonk
} // namespace hf
