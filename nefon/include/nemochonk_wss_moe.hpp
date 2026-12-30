#pragma once

// ============================================================================
// W87-T1: WSS-MoE (Wiener-Sphere Shrinkage + Batch-Aware Singleton-Only
// L1/Tangent-Sphere MoE Pruner) — Pure C++20 Host Loader & CPU Reference.
//
// Implements Invention D (`WSS-MoE`) from:
//   - Lean 4.37.1 proofs: `CoreV8FrontierInventionsProofs.lean` (Theorems T16-T20)
//   - Exporter: `scripts/export_wss_moe_wiener_table.py`
//
// Part 1 (0.00 ms, 28 KiB FP16 `[28, 512]`):
//   phi_{l,e}* = clip(1 / (1 + delta_{l,e}), phi_min, 1.0)
//   Applied directly inside router_topk / fused router+plan (0 extra launches):
//     w_i' = w_i * phi[moe_idx, eid]
//   No renormalization is required because `routed_expert_norm = RMSNorm(768)`
//   immediately follows the routed MoE sum and cancels global scale (T16-T17).
//
// Part 2 (Batch-Aware Singleton-Only L1 Tangent-Sphere Pruning, M >= 2):
//   - Never touches M == 1 decode or eps <= 0.
//   - Computes row-distinct multiplicity across all M rows (bitmask for M <= 17).
//   - Shared multi-row experts (row_count >= 2) are 100% untouched (Theorem T19).
//   - Top-1 expert of every row (max amplitude, tie-break smallest eid) is
//     never pruned, and k_kept >= min(k_min, k_valid) is enforced.
//   - Prunes only singletons (row_count == 1), lowest amplitude a_j = |w_j|*nu_j
//     first (deterministic tie-break smaller eid), accepting iff:
//       sum_{j in T} a_j <= eps * hs_norm_ref
//     * Exact two-stage Theorem-18 path (`use_exact_hs_norm == true`):
//       hs_norm_ref = ||h_S||_2 (100% deterministic cos >= sqrt(1 - eps^2)
//       for ALL vectors in R^d).
//     * Single-stage pre-W1 path (`use_exact_hs_norm == false`, 0 extra launches):
//       hs_norm_ref = sqrt(max(0, S2 - (z / sqrt(d_lat)) * sqrt(max(0, S2^2 - S4))))
//       where S2 = sum_{i in S} a_i^2, S4 = sum_{i in S} a_i^4 (high-probability
//       R^768 isotropic lower bound; safe & tighter for correlated rho >= 0).
//   - Surviving weights stay unchanged (scale-exact under RMSNorm(768), T18).
//   - Pruned slots are marked `topk_ids = -1`, `topk_weights = 0.0f` so
//     Exl3GroupPlanDev compaction skips loading them from GDDR6 in W1 & W2.
//
// Pure C++20 header: zero CUDA/HIP dependencies (ASan/UBSan/LSan CPU-testable).
// ============================================================================

#include "../third_party/json.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {
namespace wss_moe {

inline constexpr int    kWssMoeNumLayers         = 28;
inline constexpr int    kWssMoeNumExperts        = 512;
inline constexpr size_t kWssMoeTableElems        = static_cast<size_t>(kWssMoeNumLayers) *
                                                   static_cast<size_t>(kWssMoeNumExperts);
inline constexpr size_t kWssMoePhiFp16Bytes      = kWssMoeTableElems * sizeof(uint16_t); // 28,672 B (28 KiB)
inline constexpr size_t kWssMoeCombinedMetaBytes = 2u * kWssMoePhiFp16Bytes;             // 57,344 B (56 KiB, T20)
inline constexpr size_t kWssMoeMaxHeaderBytes    = 16ULL << 20;

inline constexpr float kWssMoeDefaultSingletonEps = 0.05f;
#ifndef HF_NEMOCHONK_WSS_MOE_MAX_SINGLETON_EPS_DEFINED
#define HF_NEMOCHONK_WSS_MOE_MAX_SINGLETON_EPS_DEFINED
inline constexpr float kWssMoeMaxSingletonEps     = 0.35f;
#endif
inline constexpr int   kWssMoeDefaultKMin         = 4;
inline constexpr int   kWssMoeDefaultLatentDim    = 768;
inline constexpr float kWssMoeDefaultZSigma       = 3.5f;
inline constexpr int   kWssMoeMaxVerifyM          = 17; // matches EXL3_GRP_MAX_PAIRS (17*16=272)
inline constexpr int   kWssMoeMaxTopK             = 16;
inline constexpr int   kWssMoeMaxPairs            = 272;

inline constexpr const char* kWssMoeKeyPhiFp16       = "wss_moe.phi_fp16";
inline constexpr const char* kWssMoeKeyPhiFp32       = "wss_moe.phi_fp32";
inline constexpr const char* kWssMoeKeyNefonSublayer = "wss_moe.nefon_sublayer_indices";
inline constexpr const char* kWssMoeKeyNuFp16        = "wss_moe.nu_fp16";
inline constexpr const char* kWssMoeKeyNuFp32        = "wss_moe.nu_fp32";

static_assert(kWssMoePhiFp16Bytes == 28672u, "Part 1 phi FP16 table must be exactly 28 KiB");
static_assert(kWssMoeCombinedMetaBytes == 57344u, "Part 1 + Part 2 metadata must be 56 KiB (T20)");

// ----------------------------------------------------------------------------
// Portable IEEE-754 binary16 / bfloat16 <-> binary32 conversions
// ----------------------------------------------------------------------------
inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Round-to-nearest-even FP32 -> IEEE-754 binary16 (finite values clamped to +/-65504).
inline uint16_t f32_to_fp16_rn(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u); // canonical quiet NaN
    }
    if (abs_x >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite +/-65504.0f
    }
    if (abs_x < 0x38800000u) {
        // Subnormal or underflow to signed zero.
        if (abs_x < 0x33000000u) {
            return sign;
        }
        const uint32_t exp = (abs_x >> 23);
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const int shift = 126 - static_cast<int>(exp); // in [14, 24]
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t q = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    // Normal binary16 range.
    const uint32_t exp16 = (abs_x >> 23) - 112u;
    const uint32_t mant = abs_x & 0x007FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        ++q;
        if (q == 0x0400u) {
            q = 0u;
            const uint32_t next_exp = exp16 + 1u;
            if (next_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | (next_exp << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp16 << 10) | q);
}

inline float clamp_singleton_eps(float eps) noexcept {
    if (!std::isfinite(eps) || eps <= 0.0f) return 0.0f;
    return std::clamp(eps, 0.0f, kWssMoeMaxSingletonEps);
}

struct WssMoeSingletonConfig {
    bool  enabled    = false;
    float eps        = kWssMoeDefaultSingletonEps;
    int   k_min      = kWssMoeDefaultKMin;
    int   latent_dim = kWssMoeDefaultLatentDim;
    float z_sigma    = kWssMoeDefaultZSigma;
};

struct WssMoeHostTable {
    int num_layers  = 0;
    int num_experts = 0;
    bool has_nu     = false;
    std::string phi_tensor_key;
    std::string phi_source_dtype;
    std::string nu_tensor_key;
    std::string nu_source_dtype;
    std::vector<uint16_t> phi_fp16;          // [num_layers * num_experts] canonical FP16
    std::vector<float>    phi_fp32;          // [num_layers * num_experts] decoded from phi_fp16
    std::vector<uint16_t> nu_fp16;           // optional [num_layers * num_experts] FP16 output norms
    std::vector<float>    nu_fp32;           // optional decoded norms
    std::vector<int32_t>  nefon_sublayers;   // optional [num_layers]
};

namespace detail {

inline bool read_le_u64(const uint8_t* p, uint64_t& out) noexcept {
    out = 0;
    for (int i = 0; i < 8; ++i) {
        out |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return true;
}

inline size_t dtype_elem_bytes(const std::string& dt) noexcept {
    if (dt == "F16" || dt == "BF16") return 2u;
    if (dt == "F32" || dt == "I32")  return 4u;
    return 0u;
}

inline bool parse_tensor_entry(
    const nlohmann::json& hdr,
    const std::string& key,
    size_t data_base_off,
    size_t file_size,
    std::string& out_dtype,
    std::vector<int64_t>& out_shape,
    size_t& out_begin,
    size_t& out_end,
    std::string& err)
{
    if (!hdr.contains(key) || !hdr[key].is_object()) {
        err = "missing tensor object '" + key + "'";
        return false;
    }
    const auto& obj = hdr[key];
    if (!obj.contains("dtype") || !obj["dtype"].is_string() ||
        !obj.contains("shape") || !obj["shape"].is_array() ||
        !obj.contains("data_offsets") || !obj["data_offsets"].is_array() ||
        obj["data_offsets"].size() != 2u) {
        err = "malformed metadata for tensor '" + key + "'";
        return false;
    }
    out_dtype = obj["dtype"].get<std::string>();
    const size_t elem_bytes = dtype_elem_bytes(out_dtype);
    if (elem_bytes == 0u) {
        err = "unsupported dtype '" + out_dtype + "' for tensor '" + key + "'";
        return false;
    }
    out_shape.clear();
    size_t elems = 1u;
    for (const auto& dim_j : obj["shape"]) {
        if (!dim_j.is_number_integer()) {
            err = "non-integer shape dimension for tensor '" + key + "'";
            return false;
        }
        const int64_t d = dim_j.get<int64_t>();
        if (d <= 0) {
            err = "non-positive shape dimension for tensor '" + key + "'";
            return false;
        }
        if (static_cast<size_t>(d) > std::numeric_limits<size_t>::max() / elems) {
            err = "shape overflow for tensor '" + key + "'";
            return false;
        }
        elems *= static_cast<size_t>(d);
        out_shape.push_back(d);
    }
    if (elems > std::numeric_limits<size_t>::max() / elem_bytes) {
        err = "byte size overflow for tensor '" + key + "'";
        return false;
    }
    const size_t expected_bytes = elems * elem_bytes;
    const auto& offs = obj["data_offsets"];
    if (!offs[0].is_number_unsigned() || !offs[1].is_number_unsigned()) {
        err = "non-unsigned data_offsets for tensor '" + key + "'";
        return false;
    }
    const uint64_t rel_b = offs[0].get<uint64_t>();
    const uint64_t rel_e = offs[1].get<uint64_t>();
    if (rel_e < rel_b || (rel_e - rel_b) != expected_bytes) {
        err = "data_offsets byte count mismatch for tensor '" + key + "'";
        return false;
    }
    if (rel_e > file_size - data_base_off) {
        err = "data_offsets out of bounds for tensor '" + key + "'";
        return false;
    }
    out_begin = data_base_off + static_cast<size_t>(rel_b);
    out_end   = data_base_off + static_cast<size_t>(rel_e);
    return true;
}

inline bool decode_float_matrix(
    const uint8_t* raw,
    const std::string& dtype,
    size_t elems,
    std::vector<float>& out_f32,
    std::vector<uint16_t>& out_fp16,
    std::string& err,
    const std::string& ctx)
{
    if (dtype != "F16" && dtype != "BF16" && dtype != "F32") {
        err = ctx + ": unsupported float dtype '" + dtype + "' (expected F16, BF16, or F32)";
        return false;
    }
    out_f32.resize(elems);
    out_fp16.resize(elems);
    if (dtype == "F16") {
        for (size_t i = 0; i < elems; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + i * 2u, 2u);
            const float f = fp16_bits_to_f32(h);
            out_f32[i]  = f;
            out_fp16[i] = h;
        }
    } else if (dtype == "BF16") {
        for (size_t i = 0; i < elems; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + i * 2u, 2u);
            const float f = bf16_bits_to_f32(b);
            out_f32[i]  = f;
            out_fp16[i] = f32_to_fp16_rn(f);
        }
    } else {
        for (size_t i = 0; i < elems; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw + i * 4u, 4u);
            out_f32[i]  = f;
            out_fp16[i] = f32_to_fp16_rn(f);
        }
    }
    return true;
}

} // namespace detail

// Load & strictly validate a WSS-MoE Wiener-Sphere safetensors buffer (0% GPU).
// Accepts F16, BF16, or F32 `[expected_layers, expected_experts]` tensors.
// Lookup priority for phi: `wss_moe.phi_fp16`, then `wss_moe.phi_fp32`, then a single tensor.
// Optional lookup for nu: `wss_moe.nu_fp16`, `wss_moe.nu_fp32`, `w2_norms`, `nu`.
// Fail-closed on corrupt headers, wrong shapes/dtypes, NaN/Inf, phi outside [0, 1],
// all-zero phi rows, or non-positive nu entries.
inline bool load_wss_moe_table_safetensors_bytes(
    const uint8_t* data,
    size_t size,
    WssMoeHostTable& out,
    std::string& err,
    int expected_layers = kWssMoeNumLayers,
    int expected_experts = kWssMoeNumExperts)
{
    out = WssMoeHostTable{};
    if (expected_layers <= 0 || expected_experts <= 0) {
        err = "WSS-MoE: invalid expected table shape";
        return false;
    }
    if (data == nullptr || size < 8u) {
        err = "WSS-MoE: truncated safetensors buffer (< 8 bytes)";
        return false;
    }
    uint64_t hdr_len = 0;
    detail::read_le_u64(data, hdr_len);
    if (hdr_len == 0u || hdr_len > kWssMoeMaxHeaderBytes || hdr_len > size - 8u) {
        err = "WSS-MoE: invalid safetensors header length";
        return false;
    }
    nlohmann::json hdr;
    try {
        hdr = nlohmann::json::parse(
            reinterpret_cast<const char*>(data + 8u),
            reinterpret_cast<const char*>(data + 8u + hdr_len));
    } catch (const std::exception& ex) {
        err = std::string("WSS-MoE: failed to parse safetensors JSON header: ") + ex.what();
        return false;
    }
    if (!hdr.is_object()) {
        err = "WSS-MoE: safetensors JSON header is not an object";
        return false;
    }

    std::vector<std::string> tensor_keys;
    tensor_keys.reserve(hdr.size());
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() != "__metadata__") {
            tensor_keys.push_back(it.key());
        }
    }

    std::string phi_key;
    if (hdr.contains(kWssMoeKeyPhiFp16)) {
        phi_key = kWssMoeKeyPhiFp16;
    } else if (hdr.contains(kWssMoeKeyPhiFp32)) {
        phi_key = kWssMoeKeyPhiFp32;
    } else if (tensor_keys.size() == 1u) {
        phi_key = tensor_keys[0];
    } else {
        err = "WSS-MoE: missing '" + std::string(kWssMoeKeyPhiFp16) + "' (or '" +
              std::string(kWssMoeKeyPhiFp32) + "') tensor";
        return false;
    }

    const size_t data_base_off = 8u + static_cast<size_t>(hdr_len);
    std::string phi_dtype;
    std::vector<int64_t> phi_shape;
    size_t phi_beg = 0, phi_end = 0;
    if (!detail::parse_tensor_entry(hdr, phi_key, data_base_off, size,
                                    phi_dtype, phi_shape, phi_beg, phi_end, err)) {
        err = "WSS-MoE: " + err;
        return false;
    }
    if (phi_shape.size() != 2u ||
        phi_shape[0] != static_cast<int64_t>(expected_layers) ||
        phi_shape[1] != static_cast<int64_t>(expected_experts)) {
        err = "WSS-MoE: tensor '" + phi_key + "' shape mismatch (expected [" +
              std::to_string(expected_layers) + ", " + std::to_string(expected_experts) + "])";
        return false;
    }

    const size_t total_elems = static_cast<size_t>(expected_layers) *
                               static_cast<size_t>(expected_experts);
    std::vector<float> phi_f32_raw;
    std::vector<uint16_t> phi_fp16;
    if (!detail::decode_float_matrix(data + phi_beg, phi_dtype, total_elems,
                                     phi_f32_raw, phi_fp16, err, "WSS-MoE " + phi_key)) {
        return false;
    }

    // Fail-closed numerical audit on both source values and canonical FP16 values.
    std::vector<float> phi_f32_canon(total_elems);
    for (int l = 0; l < expected_layers; ++l) {
        bool row_nonzero = false;
        for (int e = 0; e < expected_experts; ++e) {
            const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(expected_experts) +
                               static_cast<size_t>(e);
            const float src_v = phi_f32_raw[idx];
            const float f16_v = fp16_bits_to_f32(phi_fp16[idx]);
            if (!std::isfinite(src_v) || !std::isfinite(f16_v)) {
                err = "WSS-MoE: non-finite (NaN/Inf) phi entry at (" +
                      std::to_string(l) + ", " + std::to_string(e) + ")";
                return false;
            }
            if (src_v < 0.0f || f16_v < 0.0f) {
                err = "WSS-MoE: negative phi entry at (" +
                      std::to_string(l) + ", " + std::to_string(e) + ")";
                return false;
            }
            if (src_v > 1.0f || f16_v > 1.0f) {
                err = "WSS-MoE: phi entry > 1.0 at (" +
                      std::to_string(l) + ", " + std::to_string(e) + ")";
                return false;
            }
            if (f16_v > 0.0f) {
                row_nonzero = true;
            }
            phi_f32_canon[idx] = f16_v;
        }
        if (!row_nonzero) {
            err = "WSS-MoE: phi row " + std::to_string(l) + " is all zeros";
            return false;
        }
    }

    // Optional output-norm table `nu` [L, E] for Part 2 exact amplitude weighting a_j = |w_j| * nu_j.
    std::string nu_key;
    for (const char* cand : {kWssMoeKeyNuFp16, kWssMoeKeyNuFp32, "w2_norms", "nu"}) {
        if (hdr.contains(cand) && cand != phi_key) {
            nu_key = cand;
            break;
        }
    }
    bool has_nu = false;
    std::string nu_dtype;
    std::vector<uint16_t> nu_fp16;
    std::vector<float> nu_fp32_canon;
    if (!nu_key.empty()) {
        std::vector<int64_t> nu_shape;
        size_t nu_beg = 0, nu_end = 0;
        if (!detail::parse_tensor_entry(hdr, nu_key, data_base_off, size,
                                        nu_dtype, nu_shape, nu_beg, nu_end, err)) {
            err = "WSS-MoE: " + err;
            return false;
        }
        if (nu_shape.size() != 2u ||
            nu_shape[0] != static_cast<int64_t>(expected_layers) ||
            nu_shape[1] != static_cast<int64_t>(expected_experts)) {
            err = "WSS-MoE: tensor '" + nu_key + "' shape mismatch (expected [" +
                  std::to_string(expected_layers) + ", " + std::to_string(expected_experts) + "])";
            return false;
        }
        std::vector<float> nu_f32_raw;
        if (!detail::decode_float_matrix(data + nu_beg, nu_dtype, total_elems,
                                         nu_f32_raw, nu_fp16, err, "WSS-MoE " + nu_key)) {
            return false;
        }
        nu_fp32_canon.resize(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            const float src_v = nu_f32_raw[i];
            const float f16_v = fp16_bits_to_f32(nu_fp16[i]);
            if (!std::isfinite(src_v) || !std::isfinite(f16_v) || src_v <= 0.0f || f16_v <= 0.0f) {
                err = "WSS-MoE: nu entry must be finite and > 0 at flat index " + std::to_string(i);
                return false;
            }
            nu_fp32_canon[i] = f16_v;
        }
        has_nu = true;
    }

    // Optional `wss_moe.nefon_sublayer_indices` validation (I32 [expected_layers]).
    std::vector<int32_t> nefon_sublayers;
    if (hdr.contains(kWssMoeKeyNefonSublayer)) {
        std::string sub_dtype;
        std::vector<int64_t> sub_shape;
        size_t sub_beg = 0, sub_end = 0;
        if (!detail::parse_tensor_entry(hdr, kWssMoeKeyNefonSublayer, data_base_off, size,
                                        sub_dtype, sub_shape, sub_beg, sub_end, err)) {
            err = "WSS-MoE: " + err;
            return false;
        }
        if (sub_dtype != "I32" || sub_shape.size() != 1u ||
            sub_shape[0] != static_cast<int64_t>(expected_layers)) {
            err = "WSS-MoE: invalid '" + std::string(kWssMoeKeyNefonSublayer) + "' (expected I32 [" +
                  std::to_string(expected_layers) + "])";
            return false;
        }
        nefon_sublayers.resize(static_cast<size_t>(expected_layers));
        std::memcpy(nefon_sublayers.data(), data + sub_beg,
                    static_cast<size_t>(expected_layers) * sizeof(int32_t));
    }

    out.num_layers       = expected_layers;
    out.num_experts      = expected_experts;
    out.has_nu           = has_nu;
    out.phi_tensor_key   = std::move(phi_key);
    out.phi_source_dtype = std::move(phi_dtype);
    out.nu_tensor_key    = std::move(nu_key);
    out.nu_source_dtype  = std::move(nu_dtype);
    out.phi_fp16         = std::move(phi_fp16);
    out.phi_fp32         = std::move(phi_f32_canon);
    out.nu_fp16          = std::move(nu_fp16);
    out.nu_fp32          = std::move(nu_fp32_canon);
    out.nefon_sublayers  = std::move(nefon_sublayers);
    return true;
}

inline bool load_wss_moe_table_safetensors(
    const std::string& path,
    WssMoeHostTable& out,
    std::string& err,
    int expected_layers = kWssMoeNumLayers,
    int expected_experts = kWssMoeNumExperts)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "WSS-MoE: cannot open file '" + path + "'";
        return false;
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz <= 0 || static_cast<uint64_t>(fsz) > (256ULL << 20)) {
        err = "WSS-MoE: invalid file size for '" + path + "'";
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), fsz)) {
        err = "WSS-MoE: failed reading file '" + path + "'";
        return false;
    }
    return load_wss_moe_table_safetensors_bytes(
        bytes.data(), bytes.size(), out, err, expected_layers, expected_experts);
}

// ----------------------------------------------------------------------------
// Pure-CPU exact reference implementations mirroring device kernels bit-for-bit
// ----------------------------------------------------------------------------
inline void apply_wiener_shrinkage_cpu(
    const float* phi_row,
    const int32_t* topk_ids,
    float* topk_weights,
    int M,
    int num_experts,
    int top_k) noexcept
{
    if (!phi_row || !topk_ids || !topk_weights || M <= 0 || num_experts <= 0 || top_k <= 0) {
        return;
    }
    const int total = M * top_k;
    for (int p = 0; p < total; ++p) {
        const int32_t e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            topk_weights[p] *= phi_row[e];
        }
    }
}

inline float hs_norm_lower_bound_s2_s4(
    const float* amp,
    const uint8_t* kept,
    int k,
    int skip_idx,
    int d_lat,
    float z_over_sqrt_d) noexcept
{
    float s2 = 0.0f;
    float s4 = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (!kept[i] || i == skip_idx) continue;
        const float a2 = amp[i] * amp[i];
        s2 += a2;
        s4 += a2 * a2;
    }
    if (d_lat <= 0 || z_over_sqrt_d <= 0.0f) {
        return std::sqrt(std::max(0.0f, s2));
    }
    const float var_term = std::max(0.0f, s2 * s2 - s4);
    const float lb_sq = std::max(0.0f, s2 - z_over_sqrt_d * std::sqrt(var_term));
    return std::sqrt(lb_sq);
}

struct SingletonPruneStats {
    int base_unique    = 0;
    int kept_unique    = 0;
    int pruned_slots   = 0;
    int shared_dropped = 0;
    int top1_dropped   = 0;
};

// Exact CPU mirror of `wss_moe_singleton_prune_lds` (pre-W1 S2/S4 surrogate).
inline SingletonPruneStats singleton_prune_batch_cpu(
    int32_t* topk_ids,
    float* topk_weights,
    const float* nu_row,
    int M,
    int num_experts,
    int top_k,
    float eps,
    int k_min = kWssMoeDefaultKMin,
    int d_lat = kWssMoeDefaultLatentDim,
    float z_sigma = kWssMoeDefaultZSigma) noexcept
{
    SingletonPruneStats st{};
    if (!topk_ids || !topk_weights || M < 2 || num_experts <= 0 || top_k <= 0 ||
        M > kWssMoeMaxVerifyM || top_k > kWssMoeMaxTopK) {
        return st;
    }
    const float eff_eps = clamp_singleton_eps(eps);
    const int total_pairs = M * top_k;
    if (total_pairs > kWssMoeMaxPairs) return st;

    std::vector<uint32_t> row_mask(static_cast<size_t>(total_pairs), 0u);
    std::vector<uint8_t>  is_singleton(static_cast<size_t>(total_pairs), 0u);
    std::vector<float>    amp(static_cast<size_t>(total_pairs), 0.0f);
    std::vector<uint8_t>  kept(static_cast<size_t>(total_pairs), 1u);

    // Count distinct unique experts before pruning.
    std::vector<int32_t> seen_base;
    seen_base.reserve(static_cast<size_t>(total_pairs));
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = topk_ids[p];
        if (e < 0 || e >= num_experts) {
            kept[static_cast<size_t>(p)] = 0u;
            continue;
        }
        if (std::find(seen_base.begin(), seen_base.end(), e) == seen_base.end()) {
            seen_base.push_back(e);
        }
        uint32_t rmask = 0u;
        for (int qm = 0; qm < M; ++qm) {
            for (int qk = 0; qk < top_k; ++qk) {
                if (topk_ids[qm * top_k + qk] == e) {
                    rmask |= (1u << qm);
                }
            }
        }
        row_mask[static_cast<size_t>(p)] = rmask;
        is_singleton[static_cast<size_t>(p)] =
            (rmask != 0u && (rmask & (rmask - 1u)) == 0u) ? 1u : 0u;
        const float nu = (nu_row != nullptr) ? nu_row[e] : 1.0f;
        amp[static_cast<size_t>(p)] = std::fabs(topk_weights[p]) * nu;
    }
    st.base_unique = static_cast<int>(seen_base.size());
    st.kept_unique = st.base_unique;

    if (eff_eps <= 0.0f) {
        return st;
    }

    const float z_over_sqrt_d =
        (d_lat > 0 && z_sigma > 0.0f) ? (z_sigma / std::sqrt(static_cast<float>(d_lat))) : 0.0f;
    const int clamped_k_min = std::max(1, k_min);

    for (int m = 0; m < M; ++m) {
        const int base = m * top_k;
        int valid_k = 0;
        int top1_k = -1;
        float top1_a = -1.0f;
        int32_t top1_e = num_experts;
        float s2_all = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            const int p = base + k;
            const int32_t e = topk_ids[p];
            if (e < 0 || e >= num_experts) continue;
            const float a = amp[static_cast<size_t>(p)];
            ++valid_k;
            s2_all += a * a;
            if (a > top1_a || (a == top1_a && e < top1_e)) {
                top1_a = a;
                top1_e = e;
                top1_k = k;
            }
        }
        if (valid_k <= 1 || s2_all <= 0.0f) continue;

        const int eff_k_min = std::min(clamped_k_min, valid_k);
        int kept_cnt = valid_k;
        float dropped_sum = 0.0f;

        for (int step = 0; step < top_k; ++step) {
            if (kept_cnt <= eff_k_min) break;
            int best_k = -1;
            float best_a = std::numeric_limits<float>::infinity();
            int32_t best_e = num_experts;

            for (int k = 0; k < top_k; ++k) {
                const int p = base + k;
                if (!kept[static_cast<size_t>(p)] || !is_singleton[static_cast<size_t>(p)] || k == top1_k) {
                    continue;
                }
                const float a = amp[static_cast<size_t>(p)];
                const int32_t e = topk_ids[p];
                if (a < best_a || (a == best_a && e < best_e)) {
                    best_a = a;
                    best_e = e;
                    best_k = k;
                }
            }
            if (best_k < 0) break;

            const float hs_lb = hs_norm_lower_bound_s2_s4(
                amp.data() + base, kept.data() + base, top_k, best_k, d_lat, z_over_sqrt_d);
            const float new_drop = dropped_sum + best_a;
            if (new_drop <= eff_eps * hs_lb) {
                kept[static_cast<size_t>(base + best_k)] = 0u;
                dropped_sum = new_drop;
                --kept_cnt;
                ++st.pruned_slots;
            } else {
                break;
            }
        }

        // Apply pruned markers (`topk_ids = -1`, `topk_weights = 0.0f`).
        for (int k = 0; k < top_k; ++k) {
            const int p = base + k;
            const int32_t e = topk_ids[p];
            if (e >= 0 && e < num_experts && !kept[static_cast<size_t>(p)]) {
                if (!is_singleton[static_cast<size_t>(p)]) ++st.shared_dropped;
                if (k == top1_k) ++st.top1_dropped;
                topk_ids[p] = -1;
                topk_weights[p] = 0.0f;
            }
        }
    }

    std::vector<int32_t> seen_kept;
    seen_kept.reserve(static_cast<size_t>(total_pairs));
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = topk_ids[p];
        if (e < 0 || e >= num_experts) continue;
        if (std::find(seen_kept.begin(), seen_kept.end(), e) == seen_kept.end()) {
            seen_kept.push_back(e);
        }
    }
    st.kept_unique = static_cast<int>(seen_kept.size());
    return st;
}

// Exact Theorem-18 two-stage verifier when exact expert output vectors are known
// (matches `prune_wave_singleton_tangent_sphere` in `export_wss_moe_wiener_table.py`).
inline SingletonPruneStats singleton_prune_batch_exact_th18_cpu(
    int32_t* topk_ids,
    float* topk_weights,
    const double* expert_vecs,  // [num_experts, d_lat] row-major
    const double* expert_norms, // [num_experts] exact ||y_e||_2
    int M,
    int num_experts,
    int top_k,
    int d_lat,
    double eps_cert,
    int k_min = kWssMoeDefaultKMin) noexcept
{
    SingletonPruneStats st{};
    if (!topk_ids || !topk_weights || !expert_vecs || !expert_norms ||
        M < 2 || num_experts <= 0 || top_k <= 0 || d_lat <= 0 ||
        eps_cert < 0.0 || eps_cert >= 1.0) {
        return st;
    }
    const int total_pairs = M * top_k;
    std::vector<uint32_t> row_mask(static_cast<size_t>(total_pairs), 0u);
    std::vector<uint8_t>  is_singleton(static_cast<size_t>(total_pairs), 0u);
    std::vector<uint8_t>  kept(static_cast<size_t>(total_pairs), 1u);
    std::vector<double>   amp(static_cast<size_t>(total_pairs), 0.0);

    std::vector<int32_t> seen_base;
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = topk_ids[p];
        if (e < 0 || e >= num_experts) {
            kept[static_cast<size_t>(p)] = 0u;
            continue;
        }
        if (std::find(seen_base.begin(), seen_base.end(), e) == seen_base.end()) {
            seen_base.push_back(e);
        }
        uint32_t rmask = 0u;
        for (int qm = 0; qm < M; ++qm) {
            for (int qk = 0; qk < top_k; ++qk) {
                if (topk_ids[qm * top_k + qk] == e) rmask |= (1u << qm);
            }
        }
        row_mask[static_cast<size_t>(p)] = rmask;
        is_singleton[static_cast<size_t>(p)] =
            (rmask != 0u && (rmask & (rmask - 1u)) == 0u) ? 1u : 0u;
        amp[static_cast<size_t>(p)] = std::fabs(static_cast<double>(topk_weights[p])) * expert_norms[e];
    }
    st.base_unique = static_cast<int>(seen_base.size());
    st.kept_unique = st.base_unique;

    std::vector<double> h_cand(static_cast<size_t>(d_lat), 0.0);
    for (int m = 0; m < M; ++m) {
        const int base = m * top_k;
        int valid_k = 0, top1_k = -1;
        double top1_a = -1.0;
        int32_t top1_e = num_experts;
        for (int k = 0; k < top_k; ++k) {
            const int p = base + k;
            const int32_t e = topk_ids[p];
            if (e < 0 || e >= num_experts) continue;
            ++valid_k;
            const double a = amp[static_cast<size_t>(p)];
            if (a > top1_a || (a == top1_a && e < top1_e)) {
                top1_a = a; top1_e = e; top1_k = k;
            }
        }
        if (valid_k <= 1) continue;
        const int eff_k_min = std::min(std::max(1, k_min), valid_k);
        int kept_cnt = valid_k;
        double dropped_sum = 0.0;

        for (int step = 0; step < top_k; ++step) {
            if (kept_cnt <= eff_k_min) break;
            int best_k = -1;
            double best_a = std::numeric_limits<double>::infinity();
            int32_t best_e = num_experts;
            for (int k = 0; k < top_k; ++k) {
                const int p = base + k;
                if (!kept[static_cast<size_t>(p)] || !is_singleton[static_cast<size_t>(p)] || k == top1_k) {
                    continue;
                }
                const double a = amp[static_cast<size_t>(p)];
                const int32_t e = topk_ids[p];
                if (a < best_a || (a == best_a && e < best_e)) {
                    best_a = a; best_e = e; best_k = k;
                }
            }
            if (best_k < 0) break;

            std::fill(h_cand.begin(), h_cand.end(), 0.0);
            for (int k = 0; k < top_k; ++k) {
                if (k == best_k || !kept[static_cast<size_t>(base + k)]) continue;
                const int32_t e = topk_ids[base + k];
                const double w = static_cast<double>(topk_weights[base + k]);
                const double* vec = expert_vecs + static_cast<size_t>(e) * static_cast<size_t>(d_lat);
                for (int d = 0; d < d_lat; ++d) {
                    h_cand[static_cast<size_t>(d)] += w * vec[d];
                }
            }
            double n2 = 0.0;
            for (double v : h_cand) n2 += v * v;
            const double hs_norm = std::sqrt(n2);
            const double new_drop = dropped_sum + best_a;
            if (new_drop <= eps_cert * hs_norm) {
                kept[static_cast<size_t>(base + best_k)] = 0u;
                dropped_sum = new_drop;
                --kept_cnt;
                ++st.pruned_slots;
            } else {
                break;
            }
        }
        for (int k = 0; k < top_k; ++k) {
            const int p = base + k;
            const int32_t e = topk_ids[p];
            if (e >= 0 && e < num_experts && !kept[static_cast<size_t>(p)]) {
                if (!is_singleton[static_cast<size_t>(p)]) ++st.shared_dropped;
                if (k == top1_k) ++st.top1_dropped;
                topk_ids[p] = -1;
                topk_weights[p] = 0.0f;
            }
        }
    }

    std::vector<int32_t> seen_kept;
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = topk_ids[p];
        if (e < 0 || e >= num_experts) continue;
        if (std::find(seen_kept.begin(), seen_kept.end(), e) == seen_kept.end()) {
            seen_kept.push_back(e);
        }
    }
    st.kept_unique = static_cast<int>(seen_kept.size());
    return st;
}

} // namespace wss_moe
} // namespace nemochonk
} // namespace hf
