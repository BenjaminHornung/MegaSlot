#pragma once

// ============================================================================
// P2-A: OP-Diag EXL3 FP32-Base-Shadow Hot-Swap Engine
// Pure C++20 header (zero CUDA/HIP or external dependencies).
//
// Stores an immutable lossless snapshot of EXL3 routed-expert Hadamard scales
// (w1.suh / w2.svh) in compact binary16 form (~28.875 MiB for Core v6's
// 9,856 experts x 2 x 768) and losslessly embeds every value into IEEE-754
// binary32 during recomposition:
//
//   delta_raw = sum_{s active} alpha_s * theta_s[i]                (FP32)
//   delta_eff = (L_t > 0) ? L_t * tanhf(delta_raw / L_t) : delta_raw
//   out_fp16[i] = (delta_eff == 0)
//       ? base_fp16_bits[i]                                        (0-bit diff)
//       : f32_to_fp16_rn_clamped(fp16_bits_to_f32(base_fp16_bits[i]) * expf(delta_eff))
//
// Properties:
//   - 0.00 ms/step decode overhead (offline/between-turn scale update only)
//   - 0.0 MiB extra VRAM (writes into existing resident w1_suh / w2_svh pointers)
//   - 0 HIP graph recaptures (device pointers never change)
//   - Exact 0-ULP drift across arbitrary sequences of multi-slot hot-swaps
//   - Exact sign preservation (incl. +/-1 Hadamard signs and -0.0)
//   - Finite +/-65504.0f clamp (never produces NaN or +/-Inf from finite base)
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

inline constexpr size_t   kMaxOpDiagSlots           = 8;
inline constexpr size_t   kOpDiagSlotOpsdc          = 0;
inline constexpr size_t   kOpDiagSlotLivingCore     = 1;
inline constexpr size_t   kOpDiagSlotDomain         = 2;
inline constexpr float    kDefaultOpDiagCapLt       = 0.28f;
inline constexpr size_t   kOpDiagMaxTop8Protected   = 8;
inline constexpr float    kOpDiagFp16MaxFinite      = 65504.0f;
inline constexpr uint16_t kOpDiagFp16MaxFiniteBits  = 0x7BFFu;
inline constexpr uint32_t kOpDiagBinaryVersion      = 1u;
inline constexpr uint32_t kOpDiagFlagFp16Deltas     = 1u << 0;
inline constexpr uint32_t kOpDiagFlagHasTop8Meta    = 1u << 1;
inline constexpr uint32_t kOpDiagFlagStrictTop8     = 1u << 2;
inline constexpr size_t   kOpDiagMaxSafetensorsHdr  = 64ULL << 20;

enum class OpDiagScaleKind : uint8_t {
    Suh1 = 0, // w1.suh [L]
    Svh2 = 1, // w2.svh [L]
};

enum class OpDiagStorage : uint8_t {
    DenseF32  = 0,
    SparseF32 = 1,
    DenseF16  = 2,
    SparseF16 = 3,
};

// ============================================================================
// Portable Exact IEEE-754 Binary16 / BF16 <-> Binary32 Conversions
// ============================================================================

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign); // exact +0.0f / -0.0f
        }
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        return std::bit_cast<float>(bits);
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    const uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(bits);
}

inline float opdiag_bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// IEEE-754 binary32 -> binary16 round-to-nearest-even with finite saturation
// to +/-65504.0f (0x7BFF / 0xFBFF). Maps NaN to signed zero so recomposition
// can never emit NaN or +/-Inf when called on finite values.
inline uint16_t f32_to_fp16_rn_clamped(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN -> signed zero (defensive; callers validate finiteness).
    if (abs_u > 0x7F800000u) {
        return sign;
    }
    // >= 65504.0f (0x477FE000) or +/-Inf -> saturate to +/-65504.0f.
    if (abs_u >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | kOpDiagFp16MaxFiniteBits);
    }
    // Normal FP16 range: |x| >= 2^-14 (0x38800000).
    if (abs_u >= 0x38800000u) {
        uint32_t exp16 = (abs_u >> 23) - 112u;
        const uint32_t mant = abs_u & 0x007FFFFFu;
        uint32_t q = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
            ++q;
            if (q == 0x0400u) {
                q = 0u;
                ++exp16;
                if (exp16 >= 31u) {
                    return static_cast<uint16_t>(sign | kOpDiagFp16MaxFiniteBits);
                }
            }
        }
        return static_cast<uint16_t>(sign | (exp16 << 10) | q);
    }
    // Subnormal or underflow range: |x| < 2^-14.
    // <= 2^-25 (0x33000000) rounds to signed zero (tie-to-even gives 0).
    if (abs_u <= 0x33000000u) {
        return sign;
    }
    const uint32_t exp32 = abs_u >> 23;
    const uint32_t shift = 126u - exp32; // in [14, 24]
    const uint32_t full_mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
    uint32_t q = full_mant >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t rem = full_mant & mask;
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q;
    }
    // Carry out of largest subnormal (0x03FF -> 0x0400) naturally produces
    // smallest normal FP16 (exp16=1, mant=0 = 2^-14).
    return static_cast<uint16_t>(sign | q);
}

inline uint64_t opdiag_pack_key(uint32_t layer_idx, uint32_t expert_idx, OpDiagScaleKind kind) noexcept {
    return (static_cast<uint64_t>(layer_idx) << 33) |
           (static_cast<uint64_t>(expert_idx) << 1) |
           static_cast<uint64_t>(static_cast<uint8_t>(kind) & 1u);
}

// ============================================================================
// Soft-Bounded Per-Mode Recomposition Core
// ============================================================================

inline bool opdiag_soft_cap(float delta_raw, float cap_lt, float& out_eff) noexcept {
    if (!std::isfinite(delta_raw) || !std::isfinite(cap_lt)) {
        return false;
    }
    if (delta_raw == 0.0f) {
        out_eff = 0.0f;
        return true;
    }
    if (cap_lt <= 0.0f) {
        out_eff = delta_raw;
        return true;
    }
    const float eff = cap_lt * std::tanh(delta_raw / cap_lt);
    if (!std::isfinite(eff)) {
        return false;
    }
    out_eff = eff;
    return true;
}

inline uint16_t opdiag_recompose_scalar(
    uint16_t base_fp16_bits,
    float delta_raw,
    float cap_lt) noexcept
{
    if (delta_raw == 0.0f) {
        return base_fp16_bits; // exact bit-identical base copy (0 ULP, 0 bit flips)
    }
    // Preserve signed zeros and leave non-finite base patterns untouched.
    if (base_fp16_bits == 0x0000u || base_fp16_bits == 0x8000u ||
        (base_fp16_bits & 0x7C00u) == 0x7C00u) {
        return base_fp16_bits;
    }
    float delta_eff = 0.0f;
    if (!opdiag_soft_cap(delta_raw, cap_lt, delta_eff)) {
        return base_fp16_bits;
    }
    if (delta_eff == 0.0f) {
        return base_fp16_bits;
    }
    const float base_f32 = fp16_bits_to_f32(base_fp16_bits);
    const float scaled = base_f32 * std::exp(delta_eff);
    return f32_to_fp16_rn_clamped(scaled);
}

// ============================================================================
// Cartridge & Active-Set Structures
// ============================================================================

struct OpDiagDeltaEntry {
    uint32_t layer_idx = 0;
    uint32_t expert_idx = 0;
    OpDiagScaleKind kind = OpDiagScaleKind::Suh1;
    OpDiagStorage storage = OpDiagStorage::SparseF32;
    std::vector<uint16_t> indices;               // sparse mode indices (< latent_dim), strictly increasing
    std::vector<float>    values_f32;            // DenseF32 / SparseF32 values
    std::vector<uint16_t> values_f16;            // DenseF16 / SparseF16 values
    std::vector<uint16_t> top8_protected_modes;  // optional protected singular mode indices (<= 8)

    bool is_sparse() const noexcept {
        return storage == OpDiagStorage::SparseF32 || storage == OpDiagStorage::SparseF16;
    }
    bool is_fp16() const noexcept {
        return storage == OpDiagStorage::DenseF16 || storage == OpDiagStorage::SparseF16;
    }
    size_t nnz() const noexcept {
        return is_fp16() ? values_f16.size() : values_f32.size();
    }
    float value_at(size_t pos) const noexcept {
        return is_fp16() ? fp16_bits_to_f32(values_f16[pos]) : values_f32[pos];
    }
    size_t payload_bytes() const noexcept {
        return indices.size() * sizeof(uint16_t) +
               values_f32.size() * sizeof(float) +
               values_f16.size() * sizeof(uint16_t) +
               top8_protected_modes.size() * sizeof(uint16_t);
    }
    bool touches_protected_mode(uint16_t* out_mode = nullptr) const noexcept {
        if (top8_protected_modes.empty()) return false;
        if (is_sparse()) {
            for (size_t k = 0; k < indices.size(); ++k) {
                if (value_at(k) == 0.0f) continue;
                const uint16_t idx = indices[k];
                for (uint16_t pm : top8_protected_modes) {
                    if (idx == pm) {
                        if (out_mode) *out_mode = pm;
                        return true;
                    }
                }
            }
        } else {
            const size_t n = nnz();
            for (uint16_t pm : top8_protected_modes) {
                if (static_cast<size_t>(pm) < n && value_at(static_cast<size_t>(pm)) != 0.0f) {
                    if (out_mode) *out_mode = pm;
                    return true;
                }
            }
        }
        return false;
    }
};

struct OpDiagCartridge {
    uint32_t num_layers = 0;
    uint32_t latent_dim = 0;
    float default_alpha = 1.0f;
    float default_cap_lt = kDefaultOpDiagCapLt;
    bool strict_top8_guard = false;
    std::vector<OpDiagDeltaEntry> entries;
    std::unordered_map<uint64_t, size_t> lookup;

    void rebuild_index() {
        lookup.clear();
        lookup.reserve(entries.size() * 2 + 8);
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            lookup[opdiag_pack_key(e.layer_idx, e.expert_idx, e.kind)] = i;
        }
    }

    const OpDiagDeltaEntry* find(uint32_t layer_idx, uint32_t expert_idx, OpDiagScaleKind kind) const noexcept {
        const auto it = lookup.find(opdiag_pack_key(layer_idx, expert_idx, kind));
        if (it == lookup.end()) return nullptr;
        return &entries[it->second];
    }

    bool validate(std::string* err = nullptr, bool enforce_top8_guard = false) const {
        auto fail = [&](const std::string& msg) -> bool {
            if (err) *err = msg;
            return false;
        };
        if (latent_dim == 0 || latent_dim > 65535u) {
            return fail("opdiag: invalid latent_dim");
        }
        if (!std::isfinite(default_alpha) || !std::isfinite(default_cap_lt) || default_cap_lt < 0.0f) {
            return fail("opdiag: invalid default_alpha or default_cap_lt");
        }
        std::unordered_map<uint64_t, bool> seen_keys;
        seen_keys.reserve(entries.size() * 2 + 8);
        const bool check_top8 = enforce_top8_guard || strict_top8_guard;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (num_layers > 0 && e.layer_idx >= num_layers) {
                return fail("opdiag: entry layer_idx out of range");
            }
            if (e.kind != OpDiagScaleKind::Suh1 && e.kind != OpDiagScaleKind::Svh2) {
                return fail("opdiag: invalid scale kind");
            }
            const uint64_t key = opdiag_pack_key(e.layer_idx, e.expert_idx, e.kind);
            if (!seen_keys.emplace(key, true).second) {
                return fail("opdiag: duplicate (layer, expert, kind) entry");
            }
            if (e.top8_protected_modes.size() > kOpDiagMaxTop8Protected) {
                return fail("opdiag: top8_protected_modes exceeds 8");
            }
            for (size_t p = 0; p < e.top8_protected_modes.size(); ++p) {
                if (e.top8_protected_modes[p] >= latent_dim) {
                    return fail("opdiag: top8 protected mode index >= latent_dim");
                }
                for (size_t q = p + 1; q < e.top8_protected_modes.size(); ++q) {
                    if (e.top8_protected_modes[p] == e.top8_protected_modes[q]) {
                        return fail("opdiag: duplicate top8 protected mode index");
                    }
                }
            }
            const size_t n = e.nnz();
            if (e.is_sparse()) {
                if (e.indices.size() != n || n > latent_dim) {
                    return fail("opdiag: sparse index/value count mismatch");
                }
                for (size_t k = 0; k < n; ++k) {
                    if (e.indices[k] >= latent_dim) {
                        return fail("opdiag: sparse mode index >= latent_dim");
                    }
                    if (k > 0 && e.indices[k] <= e.indices[k - 1]) {
                        return fail("opdiag: sparse indices must be strictly increasing");
                    }
                }
            } else {
                if (!e.indices.empty() || n != latent_dim) {
                    return fail("opdiag: dense entry size != latent_dim");
                }
            }
            if (e.is_fp16()) {
                if (!e.values_f32.empty()) {
                    return fail("opdiag: mixed fp16/fp32 storage buffers");
                }
                for (uint16_t bits : e.values_f16) {
                    if ((bits & 0x7C00u) == 0x7C00u) {
                        return fail("opdiag: non-finite FP16 delta value");
                    }
                }
            } else {
                if (!e.values_f16.empty()) {
                    return fail("opdiag: mixed fp32/fp16 storage buffers");
                }
                for (float v : e.values_f32) {
                    if (!std::isfinite(v)) {
                        return fail("opdiag: non-finite FP32 delta value");
                    }
                }
            }
            if (check_top8) {
                uint16_t hit_mode = 0;
                if (e.touches_protected_mode(&hit_mode)) {
                    return fail("opdiag: non-zero delta violates protected top-8 singular mode " +
                                std::to_string(hit_mode));
                }
            }
        }
        return true;
    }

    size_t total_payload_bytes() const noexcept {
        size_t total = 0;
        for (const auto& e : entries) {
            total += e.payload_bytes();
        }
        return total;
    }
};

struct OpDiagActiveSet {
    std::array<const OpDiagCartridge*, kMaxOpDiagSlots> slots{};
    std::array<float, kMaxOpDiagSlots> alphas{};
    float cap_lt = kDefaultOpDiagCapLt;
    bool enforce_top8_guard = false;

    bool set_slot(size_t slot_idx, const OpDiagCartridge* cart, float alpha) noexcept {
        if (slot_idx >= kMaxOpDiagSlots) return false;
        slots[slot_idx] = cart;
        alphas[slot_idx] = alpha;
        return true;
    }

    void clear() noexcept {
        slots.fill(nullptr);
        alphas.fill(0.0f);
        cap_lt = kDefaultOpDiagCapLt;
        enforce_top8_guard = false;
    }

    bool has_any_active() const noexcept {
        for (size_t s = 0; s < kMaxOpDiagSlots; ++s) {
            if (slots[s] != nullptr && alphas[s] != 0.0f) return true;
        }
        return false;
    }
};

// ============================================================================
// Pure CPU Binary `.opdiag` & SafeTensors Loader / Saver Helpers
// ============================================================================

namespace opdiag_detail {

inline bool read_exact(const uint8_t* data, size_t size, size_t& off, void* dst, size_t n) noexcept {
    if (n > size || off > size - n) return false;
    if (n > 0) std::memcpy(dst, data + off, n);
    off += n;
    return true;
}

template <typename T>
inline bool read_pod_le(const uint8_t* data, size_t size, size_t& off, T& out) noexcept {
    return read_exact(data, size, off, &out, sizeof(T));
}

inline void write_bytes(std::vector<uint8_t>& buf, const void* src, size_t n) {
    if (n == 0) return;
    const size_t old = buf.size();
    buf.resize(old + n);
    std::memcpy(buf.data() + old, src, n);
}

template <typename T>
inline void write_pod_le(std::vector<uint8_t>& buf, const T& val) {
    write_bytes(buf, &val, sizeof(T));
}

inline bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "opdiag: failed to open file: " + path;
        return false;
    }
    const std::streampos pos = ifs.tellg();
    if (pos < 0) {
        if (err) *err = "opdiag: failed to stat file: " + path;
        return false;
    }
    const size_t n = static_cast<size_t>(pos);
    out.resize(n);
    ifs.seekg(0, std::ios::beg);
    if (n > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n))) {
        if (err) *err = "opdiag: failed to read file: " + path;
        return false;
    }
    return true;
}

// Minimal strict JSON parser for SafeTensors headers (zero external deps).
class MiniJsonParser {
public:
    explicit MiniJsonParser(const char* s, size_t n) noexcept : s_(s), n_(n), p_(0) {}

    void skip_ws() noexcept {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) {
            ++p_;
        }
    }
    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < n_ && s_[p_] == ch) {
            ++p_;
            return true;
        }
        return false;
    }
    bool peek(char ch) noexcept {
        skip_ws();
        return p_ < n_ && s_[p_] == ch;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= n_ || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < n_) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= n_) return false;
                const char esc = s_[p_++];
                switch (esc) {
                    case '"': case '\\': case '/': out.push_back(esc); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_uint64(uint64_t& out) noexcept {
        skip_ws();
        if (p_ >= n_ || s_[p_] < '0' || s_[p_] > '9') return false;
        uint64_t v = 0;
        while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[p_] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            v = v * 10ULL + d;
            ++p_;
        }
        out = v;
        return true;
    }
    bool skip_value(int depth = 0) {
        if (depth > 16) return false;
        skip_ws();
        if (p_ >= n_) return false;
        const char c = s_[p_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            while (p_ < n_ && ((s_[p_] >= '0' && s_[p_] <= '9') ||
                               s_[p_] == '-' || s_[p_] == '+' || s_[p_] == '.' ||
                               s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
            }
            return true;
        }
        if (n_ - p_ >= 4 && std::memcmp(s_ + p_, "true", 4) == 0) { p_ += 4; return true; }
        if (n_ - p_ >= 5 && std::memcmp(s_ + p_, "false", 5) == 0) { p_ += 5; return true; }
        if (n_ - p_ >= 4 && std::memcmp(s_ + p_, "null", 4) == 0) { p_ += 4; return true; }
        return false;
    }
    bool at_end() noexcept {
        skip_ws();
        return p_ == n_;
    }

private:
    const char* s_;
    size_t n_;
    size_t p_;
};

inline bool parse_uint_token(const std::string& s, size_t& pos, uint32_t& out) noexcept {
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    uint64_t v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(s[pos] - '0');
        if (v > std::numeric_limits<uint32_t>::max()) return false;
        ++pos;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool starts_with(const std::string& s, size_t pos, const char* lit) noexcept {
    const size_t len = std::strlen(lit);
    return pos + len <= s.size() && s.compare(pos, len, lit) == 0;
}

inline bool parse_opdiag_tensor_name(
    const std::string& name,
    uint32_t& out_layer,
    uint32_t& out_expert,
    OpDiagScaleKind& out_kind,
    bool& out_is_top8) noexcept
{
    out_is_top8 = false;
    size_t pos = 0;
    if (starts_with(name, 0, "model.layers.")) {
        pos = 13;
        if (!parse_uint_token(name, pos, out_layer)) return false;
        if (!starts_with(name, pos, ".mlp.experts.")) return false;
        pos += 13;
    } else if (starts_with(name, 0, "layers.")) {
        pos = 7;
        if (!parse_uint_token(name, pos, out_layer)) return false;
        if (!starts_with(name, pos, ".experts.")) return false;
        pos += 9;
    } else if (starts_with(name, 0, "layer.")) {
        pos = 6;
        if (!parse_uint_token(name, pos, out_layer)) return false;
        if (!starts_with(name, pos, ".expert.")) return false;
        pos += 8;
        if (!parse_uint_token(name, pos, out_expert)) return false;
        if (name.compare(pos, std::string::npos, ".suh1") == 0 ||
            name.compare(pos, std::string::npos, ".w1.suh_delta") == 0) {
            out_kind = OpDiagScaleKind::Suh1;
            return true;
        }
        if (name.compare(pos, std::string::npos, ".svh2") == 0 ||
            name.compare(pos, std::string::npos, ".w2.svh_delta") == 0) {
            out_kind = OpDiagScaleKind::Svh2;
            return true;
        }
        if (name.compare(pos, std::string::npos, ".suh1.top8_modes") == 0 ||
            name.compare(pos, std::string::npos, ".w1.top8_modes") == 0) {
            out_kind = OpDiagScaleKind::Suh1;
            out_is_top8 = true;
            return true;
        }
        if (name.compare(pos, std::string::npos, ".svh2.top8_modes") == 0 ||
            name.compare(pos, std::string::npos, ".w2.top8_modes") == 0) {
            out_kind = OpDiagScaleKind::Svh2;
            out_is_top8 = true;
            return true;
        }
        return false;
    } else {
        return false;
    }
    if (!parse_uint_token(name, pos, out_expert)) return false;
    if (name.compare(pos, std::string::npos, ".w1.suh_delta") == 0) {
        out_kind = OpDiagScaleKind::Suh1;
        return true;
    }
    if (name.compare(pos, std::string::npos, ".w2.svh_delta") == 0) {
        out_kind = OpDiagScaleKind::Svh2;
        return true;
    }
    if (name.compare(pos, std::string::npos, ".w1.top8_modes") == 0) {
        out_kind = OpDiagScaleKind::Suh1;
        out_is_top8 = true;
        return true;
    }
    if (name.compare(pos, std::string::npos, ".w2.top8_modes") == 0) {
        out_kind = OpDiagScaleKind::Svh2;
        out_is_top8 = true;
        return true;
    }
    return false;
}

inline bool parse_strict_float(const std::string& s, float& out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

} // namespace opdiag_detail

inline bool save_opdiag_cartridge_binary(
    const OpDiagCartridge& cart,
    const std::string& path,
    std::string* err = nullptr)
{
    if (!cart.validate(err, false)) {
        return false;
    }
    bool any_top8 = false;
    bool all_fp16 = !cart.entries.empty();
    for (const auto& e : cart.entries) {
        if (!e.top8_protected_modes.empty()) any_top8 = true;
        if (!e.is_fp16()) all_fp16 = false;
    }
    uint32_t flags = 0u;
    if (all_fp16) flags |= kOpDiagFlagFp16Deltas;
    if (any_top8) flags |= kOpDiagFlagHasTop8Meta;
    if (cart.strict_top8_guard) flags |= kOpDiagFlagStrictTop8;

    std::vector<uint8_t> buf;
    buf.reserve(32 + cart.entries.size() * 32 + cart.total_payload_bytes());
    const uint8_t magic[4] = {'O', 'P', 'D', 'G'};
    opdiag_detail::write_bytes(buf, magic, 4);
    opdiag_detail::write_pod_le(buf, kOpDiagBinaryVersion);
    opdiag_detail::write_pod_le(buf, cart.num_layers);
    opdiag_detail::write_pod_le(buf, cart.latent_dim);
    const uint32_t num_entries = static_cast<uint32_t>(cart.entries.size());
    opdiag_detail::write_pod_le(buf, num_entries);
    opdiag_detail::write_pod_le(buf, flags);
    opdiag_detail::write_pod_le(buf, cart.default_alpha);
    opdiag_detail::write_pod_le(buf, cart.default_cap_lt);

    for (const auto& e : cart.entries) {
        opdiag_detail::write_pod_le(buf, e.layer_idx);
        opdiag_detail::write_pod_le(buf, e.expert_idx);
        const uint8_t kind_u8 = static_cast<uint8_t>(e.kind);
        const uint8_t storage_u8 = static_cast<uint8_t>(e.storage);
        const uint16_t top8_cnt = static_cast<uint16_t>(e.top8_protected_modes.size());
        const uint32_t nnz = static_cast<uint32_t>(e.nnz());
        opdiag_detail::write_pod_le(buf, kind_u8);
        opdiag_detail::write_pod_le(buf, storage_u8);
        opdiag_detail::write_pod_le(buf, top8_cnt);
        opdiag_detail::write_pod_le(buf, nnz);
        if (any_top8 && top8_cnt > 0) {
            opdiag_detail::write_bytes(buf, e.top8_protected_modes.data(),
                                       size_t(top8_cnt) * sizeof(uint16_t));
        }
        if (e.is_sparse()) {
            opdiag_detail::write_bytes(buf, e.indices.data(),
                                       e.indices.size() * sizeof(uint16_t));
        }
        if (e.is_fp16()) {
            opdiag_detail::write_bytes(buf, e.values_f16.data(),
                                       e.values_f16.size() * sizeof(uint16_t));
        } else {
            opdiag_detail::write_bytes(buf, e.values_f32.data(),
                                       e.values_f32.size() * sizeof(float));
        }
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "opdiag: failed to open output file: " + path;
        return false;
    }
    if (!buf.empty() && !ofs.write(reinterpret_cast<const char*>(buf.data()),
                                   static_cast<std::streamsize>(buf.size()))) {
        if (err) *err = "opdiag: failed to write output file: " + path;
        return false;
    }
    return true;
}

inline bool load_opdiag_cartridge_binary_bytes(
    const uint8_t* data,
    size_t size,
    OpDiagCartridge& out,
    bool enforce_top8_guard = false,
    std::string* err = nullptr)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    out = {};
    size_t off = 0;
    uint8_t magic[4] = {};
    uint32_t version = 0, num_layers = 0, latent_dim = 0, num_entries = 0, flags = 0;
    float default_alpha = 0.0f, default_cap_lt = 0.0f;
    if (!opdiag_detail::read_exact(data, size, off, magic, 4) ||
        std::memcmp(magic, "OPDG", 4) != 0) {
        return fail("opdiag: invalid binary magic (expected OPDG)");
    }
    if (!opdiag_detail::read_pod_le(data, size, off, version) ||
        !opdiag_detail::read_pod_le(data, size, off, num_layers) ||
        !opdiag_detail::read_pod_le(data, size, off, latent_dim) ||
        !opdiag_detail::read_pod_le(data, size, off, num_entries) ||
        !opdiag_detail::read_pod_le(data, size, off, flags) ||
        !opdiag_detail::read_pod_le(data, size, off, default_alpha) ||
        !opdiag_detail::read_pod_le(data, size, off, default_cap_lt)) {
        return fail("opdiag: truncated binary header");
    }
    if (version != kOpDiagBinaryVersion) {
        return fail("opdiag: unsupported binary version");
    }
    if (latent_dim == 0 || latent_dim > 65535u) {
        return fail("opdiag: invalid latent_dim in header");
    }
    if (!std::isfinite(default_alpha) || !std::isfinite(default_cap_lt) || default_cap_lt < 0.0f) {
        return fail("opdiag: non-finite or invalid alpha/cap_lt in header");
    }
    if (num_entries > (size - off) / 16u) {
        return fail("opdiag: num_entries exceeds remaining file size");
    }

    out.num_layers = num_layers;
    out.latent_dim = latent_dim;
    out.default_alpha = default_alpha;
    out.default_cap_lt = default_cap_lt;
    out.strict_top8_guard = ((flags & kOpDiagFlagStrictTop8) != 0u);
    out.entries.reserve(num_entries);

    const bool has_top8_flag = ((flags & kOpDiagFlagHasTop8Meta) != 0u);
    for (uint32_t i = 0; i < num_entries; ++i) {
        OpDiagDeltaEntry e{};
        uint8_t kind_u8 = 0, storage_u8 = 0;
        uint16_t top8_cnt = 0;
        uint32_t nnz = 0;
        if (!opdiag_detail::read_pod_le(data, size, off, e.layer_idx) ||
            !opdiag_detail::read_pod_le(data, size, off, e.expert_idx) ||
            !opdiag_detail::read_pod_le(data, size, off, kind_u8) ||
            !opdiag_detail::read_pod_le(data, size, off, storage_u8) ||
            !opdiag_detail::read_pod_le(data, size, off, top8_cnt) ||
            !opdiag_detail::read_pod_le(data, size, off, nnz)) {
            return fail("opdiag: truncated entry header");
        }
        if (kind_u8 > 1u || storage_u8 > 3u || top8_cnt > kOpDiagMaxTop8Protected) {
            return fail("opdiag: invalid entry kind/storage/top8_cnt");
        }
        e.kind = static_cast<OpDiagScaleKind>(kind_u8);
        e.storage = static_cast<OpDiagStorage>(storage_u8);
        if (top8_cnt > 0) {
            if (!has_top8_flag) {
                return fail("opdiag: top8 metadata present without header flag");
            }
            const size_t tb = size_t(top8_cnt) * sizeof(uint16_t);
            e.top8_protected_modes.resize(top8_cnt);
            if (!opdiag_detail::read_exact(data, size, off, e.top8_protected_modes.data(), tb)) {
                return fail("opdiag: truncated top8 metadata");
            }
        }
        if (nnz > latent_dim) {
            return fail("opdiag: entry nnz > latent_dim");
        }
        if (e.is_sparse()) {
            const size_t ib = size_t(nnz) * sizeof(uint16_t);
            e.indices.resize(nnz);
            if (!opdiag_detail::read_exact(data, size, off, e.indices.data(), ib)) {
                return fail("opdiag: truncated sparse indices");
            }
        } else if (nnz != latent_dim) {
            return fail("opdiag: dense entry nnz != latent_dim");
        }
        if (e.is_fp16()) {
            const size_t vb = size_t(nnz) * sizeof(uint16_t);
            e.values_f16.resize(nnz);
            if (!opdiag_detail::read_exact(data, size, off, e.values_f16.data(), vb)) {
                return fail("opdiag: truncated FP16 delta payload");
            }
        } else {
            const size_t vb = size_t(nnz) * sizeof(float);
            e.values_f32.resize(nnz);
            if (!opdiag_detail::read_exact(data, size, off, e.values_f32.data(), vb)) {
                return fail("opdiag: truncated FP32 delta payload");
            }
        }
        out.entries.push_back(std::move(e));
    }
    if (off != size) {
        return fail("opdiag: trailing bytes in binary cartridge");
    }
    if (!out.validate(err, enforce_top8_guard)) {
        return false;
    }
    out.rebuild_index();
    return true;
}

inline bool load_opdiag_cartridge_binary(
    const std::string& path,
    OpDiagCartridge& out,
    bool enforce_top8_guard = false,
    std::string* err = nullptr)
{
    std::vector<uint8_t> bytes;
    if (!opdiag_detail::read_file_bytes(path, bytes, err)) {
        return false;
    }
    return load_opdiag_cartridge_binary_bytes(bytes.data(), bytes.size(), out, enforce_top8_guard, err);
}

inline bool load_opdiag_cartridge_safetensors_bytes(
    const uint8_t* data,
    size_t size,
    OpDiagCartridge& out,
    bool enforce_top8_guard = false,
    std::string* err = nullptr)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    out = {};
    if (size < 8) {
        return fail("opdiag-st: file smaller than 8-byte SafeTensors header length");
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, data, sizeof(uint64_t));
    if (hdr_len == 0 || hdr_len > kOpDiagMaxSafetensorsHdr || hdr_len > size - 8) {
        return fail("opdiag-st: invalid SafeTensors header length");
    }
    const char* hdr_ptr = reinterpret_cast<const char*>(data + 8);
    const uint8_t* payload = data + 8 + hdr_len;
    const size_t payload_size = size - 8 - static_cast<size_t>(hdr_len);

    struct ParsedTensor {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;
        uint64_t off_begin = 0;
        uint64_t off_end = 0;
    };
    std::vector<ParsedTensor> tensors;

    opdiag_detail::MiniJsonParser jp(hdr_ptr, static_cast<size_t>(hdr_len));
    if (!jp.consume('{')) {
        return fail("opdiag-st: header JSON must start with '{'");
    }
    if (!jp.consume('}')) {
        for (;;) {
            std::string key;
            if (!jp.parse_string(key) || !jp.consume(':')) {
                return fail("opdiag-st: malformed header key");
            }
            if (key == "__metadata__") {
                if (!jp.consume('{')) return fail("opdiag-st: __metadata__ must be an object");
                if (!jp.consume('}')) {
                    for (;;) {
                        std::string mk, mv;
                        if (!jp.parse_string(mk) || !jp.consume(':') || !jp.parse_string(mv)) {
                            return fail("opdiag-st: malformed __metadata__ pair");
                        }
                        if (mk == "alpha") {
                            float a = 0.0f;
                            if (!opdiag_detail::parse_strict_float(mv, a)) {
                                return fail("opdiag-st: invalid metadata alpha");
                            }
                            out.default_alpha = a;
                        } else if (mk == "cap_lt") {
                            float c = 0.0f;
                            if (!opdiag_detail::parse_strict_float(mv, c) || c < 0.0f) {
                                return fail("opdiag-st: invalid metadata cap_lt");
                            }
                            out.default_cap_lt = c;
                        } else if (mk == "strict_top8_guard") {
                            out.strict_top8_guard = (mv == "1" || mv == "true" || mv == "TRUE");
                        }
                        if (jp.consume('}')) break;
                        if (!jp.consume(',')) return fail("opdiag-st: expected ',' in __metadata__");
                    }
                }
            } else {
                ParsedTensor pt;
                pt.name = std::move(key);
                bool has_dtype = false, has_shape = false, has_offsets = false;
                if (!jp.consume('{')) return fail("opdiag-st: tensor descriptor must be an object");
                if (!jp.consume('}')) {
                    for (;;) {
                        std::string fk;
                        if (!jp.parse_string(fk) || !jp.consume(':')) {
                            return fail("opdiag-st: malformed tensor field key");
                        }
                        if (fk == "dtype") {
                            if (!jp.parse_string(pt.dtype)) return fail("opdiag-st: invalid dtype");
                            has_dtype = true;
                        } else if (fk == "shape") {
                            if (!jp.consume('[')) return fail("opdiag-st: shape must be array");
                            if (!jp.consume(']')) {
                                for (;;) {
                                    uint64_t dim = 0;
                                    if (!jp.parse_uint64(dim)) return fail("opdiag-st: invalid shape dim");
                                    pt.shape.push_back(dim);
                                    if (jp.consume(']')) break;
                                    if (!jp.consume(',')) return fail("opdiag-st: expected ',' in shape");
                                }
                            }
                            has_shape = true;
                        } else if (fk == "data_offsets") {
                            if (!jp.consume('[') || !jp.parse_uint64(pt.off_begin) ||
                                !jp.consume(',') || !jp.parse_uint64(pt.off_end) ||
                                !jp.consume(']')) {
                                return fail("opdiag-st: invalid data_offsets");
                            }
                            has_offsets = true;
                        } else {
                            if (!jp.skip_value()) return fail("opdiag-st: malformed unknown field");
                        }
                        if (jp.consume('}')) break;
                        if (!jp.consume(',')) return fail("opdiag-st: expected ',' in tensor descriptor");
                    }
                }
                if (!has_dtype || !has_shape || !has_offsets ||
                    pt.off_begin > pt.off_end || pt.off_end > payload_size) {
                    return fail("opdiag-st: invalid or out-of-bounds tensor descriptor: " + pt.name);
                }
                tensors.push_back(std::move(pt));
            }
            if (jp.consume('}')) break;
            if (!jp.consume(',')) return fail("opdiag-st: expected ',' in header object");
        }
    }
    if (!jp.at_end()) {
        return fail("opdiag-st: unexpected trailing characters in header JSON");
    }

    uint32_t inferred_L = 0;
    uint32_t max_layer = 0;
    std::unordered_map<uint64_t, std::vector<uint16_t>> top8_map;

    for (const auto& pt : tensors) {
        uint32_t l = 0, e = 0;
        OpDiagScaleKind kind = OpDiagScaleKind::Suh1;
        bool is_top8 = false;
        if (!opdiag_detail::parse_opdiag_tensor_name(pt.name, l, e, kind, is_top8)) {
            return fail("opdiag-st: unrecognized OP-Diag tensor name: " + pt.name);
        }
        max_layer = std::max(max_layer, l + 1u);
        if (pt.shape.size() != 1) {
            return fail("opdiag-st: tensor must be 1-D: " + pt.name);
        }
        const uint64_t count = pt.shape[0];
        const size_t nbytes = static_cast<size_t>(pt.off_end - pt.off_begin);
        const uint8_t* raw = payload + static_cast<size_t>(pt.off_begin);

        if (is_top8) {
            if (count > kOpDiagMaxTop8Protected) {
                return fail("opdiag-st: top8_modes count > 8: " + pt.name);
            }
            std::vector<uint16_t> modes;
            modes.reserve(static_cast<size_t>(count));
            if (pt.dtype == "U16") {
                if (nbytes != count * 2) return fail("opdiag-st: top8 byte size mismatch");
                for (uint64_t i = 0; i < count; ++i) {
                    uint16_t v = 0;
                    std::memcpy(&v, raw + i * 2, 2);
                    modes.push_back(v);
                }
            } else if (pt.dtype == "I32") {
                if (nbytes != count * 4) return fail("opdiag-st: top8 byte size mismatch");
                for (uint64_t i = 0; i < count; ++i) {
                    int32_t v = 0;
                    std::memcpy(&v, raw + i * 4, 4);
                    if (v < 0 || v > 65535) return fail("opdiag-st: top8 index out of uint16 range");
                    modes.push_back(static_cast<uint16_t>(v));
                }
            } else if (pt.dtype == "I64") {
                if (nbytes != count * 8) return fail("opdiag-st: top8 byte size mismatch");
                for (uint64_t i = 0; i < count; ++i) {
                    int64_t v = 0;
                    std::memcpy(&v, raw + i * 8, 8);
                    if (v < 0 || v > 65535) return fail("opdiag-st: top8 index out of uint16 range");
                    modes.push_back(static_cast<uint16_t>(v));
                }
            } else {
                return fail("opdiag-st: unsupported top8_modes dtype: " + pt.dtype);
            }
            top8_map[opdiag_pack_key(l, e, kind)] = std::move(modes);
            continue;
        }

        if (count == 0 || count > 65535u) {
            return fail("opdiag-st: invalid latent_dim shape: " + pt.name);
        }
        if (inferred_L == 0) {
            inferred_L = static_cast<uint32_t>(count);
        } else if (inferred_L != static_cast<uint32_t>(count)) {
            return fail("opdiag-st: mismatched latent_dim across tensors: " + pt.name);
        }

        OpDiagDeltaEntry entry{};
        entry.layer_idx = l;
        entry.expert_idx = e;
        entry.kind = kind;
        if (pt.dtype == "F32") {
            if (nbytes != count * 4) return fail("opdiag-st: F32 byte size mismatch: " + pt.name);
            entry.storage = OpDiagStorage::DenseF32;
            entry.values_f32.resize(static_cast<size_t>(count));
            std::memcpy(entry.values_f32.data(), raw, nbytes);
        } else if (pt.dtype == "F16") {
            if (nbytes != count * 2) return fail("opdiag-st: F16 byte size mismatch: " + pt.name);
            entry.storage = OpDiagStorage::DenseF16;
            entry.values_f16.resize(static_cast<size_t>(count));
            std::memcpy(entry.values_f16.data(), raw, nbytes);
        } else if (pt.dtype == "BF16") {
            if (nbytes != count * 2) return fail("opdiag-st: BF16 byte size mismatch: " + pt.name);
            entry.storage = OpDiagStorage::DenseF32;
            entry.values_f32.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, raw + i * 2, 2);
                entry.values_f32[static_cast<size_t>(i)] = opdiag_bf16_bits_to_f32(b);
            }
        } else {
            return fail("opdiag-st: unsupported delta dtype: " + pt.dtype);
        }
        out.entries.push_back(std::move(entry));
    }

    if (inferred_L == 0) {
        return fail("opdiag-st: no OP-Diag delta tensors found");
    }
    for (auto& entry : out.entries) {
        const auto it = top8_map.find(opdiag_pack_key(entry.layer_idx, entry.expert_idx, entry.kind));
        if (it != top8_map.end()) {
            entry.top8_protected_modes = std::move(it->second);
            top8_map.erase(it);
        }
    }
    if (!top8_map.empty()) {
        return fail("opdiag-st: orphan top8_modes metadata without matching delta tensor");
    }
    out.num_layers = max_layer;
    out.latent_dim = inferred_L;
    if (!out.validate(err, enforce_top8_guard)) {
        return false;
    }
    out.rebuild_index();
    return true;
}

inline bool load_opdiag_cartridge_safetensors(
    const std::string& path,
    OpDiagCartridge& out,
    bool enforce_top8_guard = false,
    std::string* err = nullptr)
{
    std::vector<uint8_t> bytes;
    if (!opdiag_detail::read_file_bytes(path, bytes, err)) {
        return false;
    }
    return load_opdiag_cartridge_safetensors_bytes(
        bytes.data(), bytes.size(), out, enforce_top8_guard, err);
}

inline bool load_opdiag_cartridge(
    const std::string& path,
    OpDiagCartridge& out,
    bool enforce_top8_guard = false,
    std::string* err = nullptr)
{
    std::vector<uint8_t> bytes;
    if (!opdiag_detail::read_file_bytes(path, bytes, err)) {
        return false;
    }
    if (bytes.size() >= 4 && std::memcmp(bytes.data(), "OPDG", 4) == 0) {
        return load_opdiag_cartridge_binary_bytes(
            bytes.data(), bytes.size(), out, enforce_top8_guard, err);
    }
    return load_opdiag_cartridge_safetensors_bytes(
        bytes.data(), bytes.size(), out, enforce_top8_guard, err);
}

// ============================================================================
// Immutable Base Shadow & Transactional Multi-Slot Recomposer
// ============================================================================

class OpDiagShadowState {
public:
    struct ExpertSlot {
        size_t    base_elem_offset = 0; // offset in base_fp16_bits_ for suh1 (svh2 is + latent_dim_)
        uint16_t* dev_w1_suh       = nullptr;
        uint16_t* dev_w2_svh       = nullptr;
        uint8_t   dirty_suh1       = 0;
        uint8_t   dirty_svh2       = 0;
        uint8_t   captured         = 0;
    };

    struct UploadItem {
        uint16_t*       dev_dst    = nullptr;
        const uint16_t* host_src   = nullptr;
        size_t          bytes      = 0;
        uint32_t        layer_idx  = 0;
        uint32_t        expert_idx = 0;
        OpDiagScaleKind kind       = OpDiagScaleKind::Suh1;
    };

    struct PendingDirtyUpdate {
        bool                  valid = false;
        bool                  is_reset = false;
        std::vector<uint64_t> work_keys;
        std::vector<uint8_t>  new_dirty_flags;
        std::vector<uint64_t> next_dirty_keys;
    };

    OpDiagShadowState() = default;
    ~OpDiagShadowState() { free_aligned_staging(); }

    OpDiagShadowState(const OpDiagShadowState&) = delete;
    OpDiagShadowState& operator=(const OpDiagShadowState&) = delete;

    void clear() noexcept {
        num_layers_ = 0;
        latent_dim_ = 0;
        total_experts_ = 0;
        captured_experts_ = 0;
        ready_ = false;
        std::vector<uint32_t>().swap(layer_experts_);
        std::vector<size_t>().swap(layer_expert_offset_);
        std::vector<uint16_t>().swap(base_fp16_bits_);
        std::vector<ExpertSlot>().swap(entries_);
        std::vector<uint64_t>().swap(active_dirty_keys_);
        std::vector<float>().swap(delta_scratch_);
        std::vector<uint16_t>().swap(touched_idx_scratch_);
        std::vector<uint8_t>().swap(touched_mark_scratch_);
        free_aligned_staging();
    }

    void configure(const std::vector<uint32_t>& experts_per_layer, uint32_t latent_dim) {
        clear();
        if (experts_per_layer.empty() || latent_dim == 0 || latent_dim > 65535u) {
            return;
        }
        num_layers_ = static_cast<uint32_t>(experts_per_layer.size());
        latent_dim_ = latent_dim;
        layer_experts_ = experts_per_layer;
        layer_expert_offset_.resize(num_layers_, 0);

        size_t total = 0;
        for (uint32_t l = 0; l < num_layers_; ++l) {
            layer_expert_offset_[l] = total;
            total += experts_per_layer[l];
        }
        total_experts_ = total;
        entries_.assign(total_experts_, ExpertSlot{});
        base_fp16_bits_.assign(total_experts_ * 2ULL * static_cast<size_t>(latent_dim_), 0u);
        for (size_t i = 0; i < total_experts_; ++i) {
            entries_[i].base_elem_offset = i * 2ULL * static_cast<size_t>(latent_dim_);
        }
    }

    bool capture_expert(
        uint32_t layer_idx,
        uint32_t expert_idx,
        const uint16_t* w1_suh_fp16,
        const uint16_t* w2_svh_fp16,
        uint16_t* dev_w1_suh = nullptr,
        uint16_t* dev_w2_svh = nullptr) noexcept
    {
        if (layer_idx >= num_layers_ || expert_idx >= layer_experts_[layer_idx] ||
            w1_suh_fp16 == nullptr || w2_svh_fp16 == nullptr || latent_dim_ == 0) {
            return false;
        }
        const size_t flat = layer_expert_offset_[layer_idx] + static_cast<size_t>(expert_idx);
        ExpertSlot& slot = entries_[flat];
        const size_t L = static_cast<size_t>(latent_dim_);
        std::memcpy(base_fp16_bits_.data() + slot.base_elem_offset, w1_suh_fp16, L * sizeof(uint16_t));
        std::memcpy(base_fp16_bits_.data() + slot.base_elem_offset + L, w2_svh_fp16, L * sizeof(uint16_t));
        slot.dev_w1_suh = dev_w1_suh;
        slot.dev_w2_svh = dev_w2_svh;
        if (!slot.captured) {
            slot.captured = 1u;
            ++captured_experts_;
        }
        return true;
    }

    void finalize_capture() noexcept {
        ready_ = (num_layers_ > 0 && latent_dim_ > 0 && captured_experts_ > 0);
    }

    bool ready() const noexcept { return ready_; }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t latent_dim() const noexcept { return latent_dim_; }
    size_t total_experts() const noexcept { return total_experts_; }
    size_t captured_experts() const noexcept { return captured_experts_; }
    size_t dirty_vector_count() const noexcept { return active_dirty_keys_.size(); }

    // Exact immutable shadow byte size (Core v6: 9,856 * 2 * 768 * 2 B = 30,277,632 B = 28.875 MiB).
    size_t base_shadow_bytes() const noexcept {
        return base_fp16_bits_.size() * sizeof(uint16_t);
    }
    size_t staging_bytes() const noexcept {
        return staging_cap_elems_ * sizeof(uint16_t);
    }
    size_t meta_bytes() const noexcept {
        return layer_experts_.capacity() * sizeof(uint32_t) +
               layer_expert_offset_.capacity() * sizeof(size_t) +
               entries_.capacity() * sizeof(ExpertSlot) +
               active_dirty_keys_.capacity() * sizeof(uint64_t) +
               delta_scratch_.capacity() * sizeof(float) +
               touched_idx_scratch_.capacity() * sizeof(uint16_t) +
               touched_mark_scratch_.capacity() * sizeof(uint8_t);
    }
    size_t total_host_bytes() const noexcept {
        return base_shadow_bytes() + staging_bytes() + meta_bytes();
    }

    const uint16_t* base_scale_ptr(
        uint32_t layer_idx,
        uint32_t expert_idx,
        OpDiagScaleKind kind) const noexcept
    {
        if (layer_idx >= num_layers_ || expert_idx >= layer_experts_[layer_idx]) return nullptr;
        const size_t flat = layer_expert_offset_[layer_idx] + static_cast<size_t>(expert_idx);
        const ExpertSlot& slot = entries_[flat];
        if (!slot.captured) return nullptr;
        const size_t L = static_cast<size_t>(latent_dim_);
        return base_fp16_bits_.data() + slot.base_elem_offset +
               (kind == OpDiagScaleKind::Svh2 ? L : 0ULL);
    }

    const ExpertSlot* expert_slot(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        if (layer_idx >= num_layers_ || expert_idx >= layer_experts_[layer_idx]) return nullptr;
        return &entries_[layer_expert_offset_[layer_idx] + static_cast<size_t>(expert_idx)];
    }

    // Recompose every touched (layer, expert, kind) vector from immutable base shadow
    // into either caller-supplied pinned staging or internal 64B-aligned staging.
    // Transactional: on validation or non-finite error, dirty state is untouched.
    // When `out_pending != nullptr`, dirty flags are NOT mutated here; call
    // `commit_dirty_update(*out_pending)` only after all device copies succeed.
    bool recompose_active(
        const OpDiagActiveSet& active,
        std::vector<UploadItem>& out_uploads,
        uint16_t* ext_staging_ptr = nullptr,
        size_t ext_staging_elems = 0,
        std::string* err = nullptr,
        PendingDirtyUpdate* out_pending = nullptr)
    {
        if (out_pending != nullptr) {
            *out_pending = PendingDirtyUpdate{};
        }
        auto fail = [&](const std::string& msg) -> bool {
            if (err) *err = msg;
            return false;
        };
        out_uploads.clear();
        if (!ready_) {
            return fail("opdiag: shadow state is not ready");
        }
        if (!std::isfinite(active.cap_lt)) {
            return fail("opdiag: active cap_lt is non-finite");
        }

        // Validate active cartridges and collect unique active (layer, expert, kind) keys.
        std::vector<uint64_t> work_keys;
        work_keys.reserve(active_dirty_keys_.size() + 64);
        for (uint64_t dk : active_dirty_keys_) {
            work_keys.push_back(dk);
        }

        struct ActiveSlotView {
            const OpDiagCartridge* cart;
            float alpha;
        };
        ActiveSlotView active_slots[kMaxOpDiagSlots];
        size_t n_active = 0;

        for (size_t s = 0; s < kMaxOpDiagSlots; ++s) {
            const float alpha = active.alphas[s];
            if (!std::isfinite(alpha)) {
                return fail("opdiag: non-finite alpha on slot " + std::to_string(s));
            }
            const OpDiagCartridge* cart = active.slots[s];
            if (cart == nullptr || alpha == 0.0f) continue;
            if (cart->latent_dim != latent_dim_) {
                return fail("opdiag: cartridge latent_dim mismatch on slot " + std::to_string(s));
            }
            const bool check_top8 = active.enforce_top8_guard || cart->strict_top8_guard;
            for (const auto& e : cart->entries) {
                if (e.layer_idx >= num_layers_ || e.expert_idx >= layer_experts_[e.layer_idx]) {
                    return fail("opdiag: cartridge entry (layer, expert) out of pool bounds");
                }
                if (check_top8) {
                    uint16_t pm = 0;
                    if (e.touches_protected_mode(&pm)) {
                        return fail("opdiag: active slot " + std::to_string(s) +
                                    " touches protected top-8 mode " + std::to_string(pm));
                    }
                }
                const size_t flat = layer_expert_offset_[e.layer_idx] + static_cast<size_t>(e.expert_idx);
                if (!entries_[flat].captured) {
                    continue; // uncaptured (e.g. cold non-resident) expert
                }
                work_keys.push_back(opdiag_pack_key(e.layer_idx, e.expert_idx, e.kind));
            }
            active_slots[n_active++] = ActiveSlotView{cart, alpha};
        }

        if (work_keys.empty()) {
            return true;
        }
        std::sort(work_keys.begin(), work_keys.end());
        work_keys.erase(std::unique(work_keys.begin(), work_keys.end()), work_keys.end());

        const size_t L = static_cast<size_t>(latent_dim_);
        const size_t need_elems = work_keys.size() * L;
        uint16_t* staging_base = nullptr;
        if (ext_staging_ptr != nullptr) {
            if (ext_staging_elems < need_elems) {
                return fail("opdiag: external staging buffer too small");
            }
            staging_base = ext_staging_ptr;
        } else {
            ensure_aligned_staging(need_elems);
            staging_base = staging_ptr_;
        }

        if (delta_scratch_.size() < L) {
            delta_scratch_.assign(L, 0.0f);
        }
        if (touched_mark_scratch_.size() < L) {
            touched_mark_scratch_.assign(L, 0u);
        }
        touched_idx_scratch_.reserve(L);

        std::vector<UploadItem> staged_uploads;
        staged_uploads.reserve(work_keys.size());
        std::vector<uint8_t> new_dirty_flags(work_keys.size(), 0u);
        std::vector<uint64_t> next_dirty_keys;
        next_dirty_keys.reserve(work_keys.size());

        struct MatchEntry {
            const OpDiagDeltaEntry* entry;
            float alpha;
        };
        MatchEntry matches[kMaxOpDiagSlots];

        const float cap_lt = active.cap_lt;
        for (size_t wi = 0; wi < work_keys.size(); ++wi) {
            const uint64_t key = work_keys[wi];
            const uint32_t l = static_cast<uint32_t>(key >> 33);
            const uint32_t e = static_cast<uint32_t>((key >> 1) & 0xFFFFFFFFu);
            const OpDiagScaleKind kind = static_cast<OpDiagScaleKind>(key & 1u);
            const size_t flat = layer_expert_offset_[l] + static_cast<size_t>(e);
            const ExpertSlot& slot = entries_[flat];
            const uint16_t* base_ptr = base_fp16_bits_.data() + slot.base_elem_offset +
                                       (kind == OpDiagScaleKind::Svh2 ? L : 0ULL);
            uint16_t* dst_ptr = staging_base + wi * L;

            size_t n_match = 0;
            bool all_sparse = true;
            size_t total_nnz = 0;
            for (size_t s = 0; s < n_active; ++s) {
                const OpDiagDeltaEntry* de = active_slots[s].cart->find(l, e, kind);
                if (de == nullptr) continue;
                matches[n_match++] = MatchEntry{de, active_slots[s].alpha};
                if (!de->is_sparse()) all_sparse = false;
                total_nnz += de->nnz();
            }

            bool any_nonzero = false;
            if (n_match == 0) {
                // Restoring a previously dirty vector back to exact unmodified base.
                std::memcpy(dst_ptr, base_ptr, L * sizeof(uint16_t));
            } else if (all_sparse && total_nnz * 4ULL < L) {
                // Fast sparse path: memcpy exact base bits, touch only active nnz modes.
                std::memcpy(dst_ptr, base_ptr, L * sizeof(uint16_t));
                touched_idx_scratch_.clear();
                for (size_t m = 0; m < n_match; ++m) {
                    const OpDiagDeltaEntry& de = *matches[m].entry;
                    const float a = matches[m].alpha;
                    const size_t nnz = de.nnz();
                    for (size_t k = 0; k < nnz; ++k) {
                        const uint16_t idx = de.indices[k];
                        const float contrib = a * de.value_at(k);
                        if (!std::isfinite(contrib)) {
                            cleanup_touched_scratch();
                            return fail("opdiag: non-finite alpha * delta contribution");
                        }
                        if (!touched_mark_scratch_[idx]) {
                            touched_mark_scratch_[idx] = 1u;
                            touched_idx_scratch_.push_back(idx);
                            delta_scratch_[idx] = contrib;
                        } else {
                            const float sum = delta_scratch_[idx] + contrib;
                            if (!std::isfinite(sum)) {
                                cleanup_touched_scratch();
                                return fail("opdiag: non-finite accumulated delta sum");
                            }
                            delta_scratch_[idx] = sum;
                        }
                    }
                }
                for (uint16_t idx : touched_idx_scratch_) {
                    const float d_raw = delta_scratch_[idx];
                    delta_scratch_[idx] = 0.0f;
                    touched_mark_scratch_[idx] = 0u;
                    if (d_raw != 0.0f) {
                        const uint16_t v = opdiag_recompose_scalar(base_ptr[idx], d_raw, cap_lt);
                        dst_ptr[idx] = v;
                        if (v != base_ptr[idx]) any_nonzero = true;
                    }
                }
            } else {
                // Dense path: accumulate into L-element FP32 buffer and recompose.
                std::fill_n(delta_scratch_.data(), L, 0.0f);
                for (size_t m = 0; m < n_match; ++m) {
                    const OpDiagDeltaEntry& de = *matches[m].entry;
                    const float a = matches[m].alpha;
                    if (de.is_sparse()) {
                        const size_t nnz = de.nnz();
                        for (size_t k = 0; k < nnz; ++k) {
                            const uint16_t idx = de.indices[k];
                            const float sum = delta_scratch_[idx] + a * de.value_at(k);
                            if (!std::isfinite(sum)) {
                                std::fill_n(delta_scratch_.data(), L, 0.0f);
                                return fail("opdiag: non-finite accumulated sparse delta");
                            }
                            delta_scratch_[idx] = sum;
                        }
                    } else if (de.is_fp16()) {
                        for (size_t i = 0; i < L; ++i) {
                            const float sum = delta_scratch_[i] + a * fp16_bits_to_f32(de.values_f16[i]);
                            if (!std::isfinite(sum)) {
                                std::fill_n(delta_scratch_.data(), L, 0.0f);
                                return fail("opdiag: non-finite accumulated dense FP16 delta");
                            }
                            delta_scratch_[i] = sum;
                        }
                    } else {
                        for (size_t i = 0; i < L; ++i) {
                            const float sum = delta_scratch_[i] + a * de.values_f32[i];
                            if (!std::isfinite(sum)) {
                                std::fill_n(delta_scratch_.data(), L, 0.0f);
                                return fail("opdiag: non-finite accumulated dense FP32 delta");
                            }
                            delta_scratch_[i] = sum;
                        }
                    }
                }
                for (size_t i = 0; i < L; ++i) {
                    const float d_raw = delta_scratch_[i];
                    if (d_raw == 0.0f) {
                        dst_ptr[i] = base_ptr[i];
                    } else {
                        const uint16_t v = opdiag_recompose_scalar(base_ptr[i], d_raw, cap_lt);
                        dst_ptr[i] = v;
                        if (v != base_ptr[i]) any_nonzero = true;
                    }
                    delta_scratch_[i] = 0.0f;
                }
            }

            new_dirty_flags[wi] = any_nonzero ? 1u : 0u;
            if (any_nonzero) {
                next_dirty_keys.push_back(key);
            }
            UploadItem item{};
            item.dev_dst = (kind == OpDiagScaleKind::Suh1) ? slot.dev_w1_suh : slot.dev_w2_svh;
            item.host_src = dst_ptr;
            item.bytes = L * sizeof(uint16_t);
            item.layer_idx = l;
            item.expert_idx = e;
            item.kind = kind;
            staged_uploads.push_back(item);
        }

        // Commit dirty flags atomically after all vectors succeeded (or defer until H2D completes).
        if (out_pending != nullptr) {
            out_pending->valid = true;
            out_pending->is_reset = false;
            out_pending->work_keys = std::move(work_keys);
            out_pending->new_dirty_flags = std::move(new_dirty_flags);
            out_pending->next_dirty_keys = std::move(next_dirty_keys);
        } else {
            for (size_t wi = 0; wi < work_keys.size(); ++wi) {
                const uint64_t key = work_keys[wi];
                const uint32_t l = static_cast<uint32_t>(key >> 33);
                const uint32_t e = static_cast<uint32_t>((key >> 1) & 0xFFFFFFFFu);
                const OpDiagScaleKind kind = static_cast<OpDiagScaleKind>(key & 1u);
                ExpertSlot& slot = entries_[layer_expert_offset_[l] + static_cast<size_t>(e)];
                if (kind == OpDiagScaleKind::Suh1) slot.dirty_suh1 = new_dirty_flags[wi];
                else slot.dirty_svh2 = new_dirty_flags[wi];
            }
            active_dirty_keys_ = std::move(next_dirty_keys);
        }
        out_uploads = std::move(staged_uploads);
        return true;
    }

    // Build exact bit-identical reset uploads for all currently dirty vectors
    // (or all captured vectors when force_all == true).
    // When `out_pending != nullptr`, dirty flags remain set until `commit_dirty_update()`.
    bool build_reset_to_base(
        std::vector<UploadItem>& out_uploads,
        uint16_t* ext_staging_ptr = nullptr,
        size_t ext_staging_elems = 0,
        bool force_all = false,
        PendingDirtyUpdate* out_pending = nullptr)
    {
        if (out_pending != nullptr) {
            *out_pending = PendingDirtyUpdate{};
        }
        out_uploads.clear();
        if (!ready_) return false;
        const size_t L = static_cast<size_t>(latent_dim_);

        std::vector<uint64_t> keys;
        if (force_all) {
            keys.reserve(captured_experts_ * 2ULL);
            for (uint32_t l = 0; l < num_layers_; ++l) {
                for (uint32_t e = 0; e < layer_experts_[l]; ++e) {
                    const ExpertSlot& slot = entries_[layer_expert_offset_[l] + static_cast<size_t>(e)];
                    if (!slot.captured) continue;
                    keys.push_back(opdiag_pack_key(l, e, OpDiagScaleKind::Suh1));
                    keys.push_back(opdiag_pack_key(l, e, OpDiagScaleKind::Svh2));
                }
            }
        } else {
            keys = active_dirty_keys_;
        }

        if (keys.empty()) return true;
        if (ext_staging_ptr != nullptr && ext_staging_elems < keys.size() * L) {
            return false;
        }
        out_uploads.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const uint64_t key = keys[i];
            const uint32_t l = static_cast<uint32_t>(key >> 33);
            const uint32_t e = static_cast<uint32_t>((key >> 1) & 0xFFFFFFFFu);
            const OpDiagScaleKind kind = static_cast<OpDiagScaleKind>(key & 1u);
            ExpertSlot& slot = entries_[layer_expert_offset_[l] + static_cast<size_t>(e)];
            const uint16_t* base_ptr = base_fp16_bits_.data() + slot.base_elem_offset +
                                       (kind == OpDiagScaleKind::Svh2 ? L : 0ULL);
            const uint16_t* src_ptr = base_ptr;
            if (ext_staging_ptr != nullptr) {
                uint16_t* dst = ext_staging_ptr + i * L;
                std::memcpy(dst, base_ptr, L * sizeof(uint16_t));
                src_ptr = dst;
            }
            if (out_pending == nullptr) {
                if (kind == OpDiagScaleKind::Suh1) slot.dirty_suh1 = 0u;
                else slot.dirty_svh2 = 0u;
            }

            UploadItem item{};
            item.dev_dst = (kind == OpDiagScaleKind::Suh1) ? slot.dev_w1_suh : slot.dev_w2_svh;
            item.host_src = src_ptr;
            item.bytes = L * sizeof(uint16_t);
            item.layer_idx = l;
            item.expert_idx = e;
            item.kind = kind;
            out_uploads.push_back(item);
        }
        if (out_pending != nullptr) {
            out_pending->valid = true;
            out_pending->is_reset = true;
            out_pending->work_keys = std::move(keys);
        } else {
            active_dirty_keys_.clear();
        }
        return true;
    }

    void commit_dirty_update(const PendingDirtyUpdate& pending) {
        if (!pending.valid) return;
        if (pending.is_reset) {
            for (uint64_t key : pending.work_keys) {
                const uint32_t l = static_cast<uint32_t>(key >> 33);
                const uint32_t e = static_cast<uint32_t>((key >> 1) & 0xFFFFFFFFu);
                const OpDiagScaleKind kind = static_cast<OpDiagScaleKind>(key & 1u);
                if (l >= num_layers_ || e >= layer_experts_[l]) continue;
                ExpertSlot& slot = entries_[layer_expert_offset_[l] + static_cast<size_t>(e)];
                if (kind == OpDiagScaleKind::Suh1) slot.dirty_suh1 = 0u;
                else slot.dirty_svh2 = 0u;
            }
            active_dirty_keys_.clear();
            return;
        }
        for (size_t wi = 0; wi < pending.work_keys.size(); ++wi) {
            const uint64_t key = pending.work_keys[wi];
            const uint32_t l = static_cast<uint32_t>(key >> 33);
            const uint32_t e = static_cast<uint32_t>((key >> 1) & 0xFFFFFFFFu);
            const OpDiagScaleKind kind = static_cast<OpDiagScaleKind>(key & 1u);
            if (l >= num_layers_ || e >= layer_experts_[l]) continue;
            ExpertSlot& slot = entries_[layer_expert_offset_[l] + static_cast<size_t>(e)];
            if (kind == OpDiagScaleKind::Suh1) slot.dirty_suh1 = pending.new_dirty_flags[wi];
            else slot.dirty_svh2 = pending.new_dirty_flags[wi];
        }
        active_dirty_keys_ = pending.next_dirty_keys;
    }

    void mark_item_dirty(uint32_t layer_idx, uint32_t expert_idx, OpDiagScaleKind kind) {
        if (layer_idx >= num_layers_ || expert_idx >= layer_experts_[layer_idx]) return;
        ExpertSlot& slot = entries_[layer_expert_offset_[layer_idx] + static_cast<size_t>(expert_idx)];
        if (kind == OpDiagScaleKind::Suh1) slot.dirty_suh1 = 1u;
        else slot.dirty_svh2 = 1u;
        const uint64_t key = opdiag_pack_key(layer_idx, expert_idx, kind);
        if (std::find(active_dirty_keys_.begin(), active_dirty_keys_.end(), key) == active_dirty_keys_.end()) {
            active_dirty_keys_.push_back(key);
        }
    }

private:
    void cleanup_touched_scratch() noexcept {
        for (uint16_t idx : touched_idx_scratch_) {
            delta_scratch_[idx] = 0.0f;
            touched_mark_scratch_[idx] = 0u;
        }
        touched_idx_scratch_.clear();
    }

    void ensure_aligned_staging(size_t need_elems) {
        if (need_elems <= staging_cap_elems_) return;
        free_aligned_staging();
        staging_ptr_ = static_cast<uint16_t*>(
            ::operator new[](need_elems * sizeof(uint16_t), std::align_val_t{64}));
        staging_cap_elems_ = need_elems;
    }

    void free_aligned_staging() noexcept {
        if (staging_ptr_ != nullptr) {
            ::operator delete[](staging_ptr_, std::align_val_t{64});
            staging_ptr_ = nullptr;
            staging_cap_elems_ = 0;
        }
    }

    uint32_t num_layers_ = 0;
    uint32_t latent_dim_ = 0;
    size_t total_experts_ = 0;
    size_t captured_experts_ = 0;
    bool ready_ = false;

    std::vector<uint32_t> layer_experts_;
    std::vector<size_t> layer_expert_offset_;
    std::vector<uint16_t> base_fp16_bits_;
    std::vector<ExpertSlot> entries_;
    std::vector<uint64_t> active_dirty_keys_;

    std::vector<float> delta_scratch_;
    std::vector<uint16_t> touched_idx_scratch_;
    std::vector<uint8_t> touched_mark_scratch_;

    uint16_t* staging_ptr_ = nullptr;
    size_t staging_cap_elems_ = 0;
};

} // namespace nemochonk
} // namespace hf
