#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {

// ---------------------------------------------------------------------------
// Phase 2B/3 Unified 2-Tier .clm Sidecar:
//   - Phase A: 100% lossless online suffix-speculative-decoding drafter
//   - Phase B: Residual-only counterfactual logit memory (Wilson LCB + exact
//              log-loss-optimal logit delta t* = pi_lb + hard safety guards)
//
// Tier 1: Hot RAM open-addressed power-of-2 linear-probing table (bounded).
// Tier 2: Read-only cold persistent binary .clm file sorted by tag64 (mmap).
// ---------------------------------------------------------------------------

inline constexpr char     kClmMagic[8] = {'N', 'F', 'C', 'L', 'M', '0', '1', '\0'};
inline constexpr uint32_t kClmFormatVersion = 1u;

inline constexpr uint8_t kClmFlagSpec           = 1u;
inline constexpr uint8_t kClmFlagResidual       = 2u;
inline constexpr uint8_t kClmFlagAnswerOnly     = 4u;
inline constexpr uint8_t kClmFlagVerifiedRecipe = 8u;

inline constexpr size_t kClmMinSuffixLen = 2;
inline constexpr size_t kClmMaxSuffixLen = 16;
inline constexpr size_t kClmSpecMinSuffixLen = 4;
inline constexpr size_t kClmSpecMaxSuffixLen = 12;
inline constexpr size_t kClmExactTailLen       = 4;
// Inline 64-byte ClmRecord::spec_tokens ABI cap is fixed at 6 (nemochonk_clm_sidecar.cpp
// indexes spec_tokens[0..kClmMaxSpecLen-1] directly without an overflow continuation map).
// Raising kClmMaxSpecLen above 6 requires adding a tag64 overflow table in .cpp first.
inline constexpr size_t kClmRecordSpecLen      = 6;
inline constexpr size_t kClmMaxSpecLen         = kClmRecordSpecLen;
inline constexpr size_t kClmExtendedMaxSpecLen = 16; // Target K=12..16 ceiling (InfGram/server)

// 64-byte cacheline-aligned unified record (Phase A + Phase B).
struct alignas(64) ClmRecord {
    uint64_t tag64 = 0;                       // 8  (0..7)
    uint32_t exact_tail[4]{};                 // 16 (8..23)  right-aligned trailing 4 token IDs
    uint32_t spec_tokens[kClmRecordSpecLen]{}; // 24 (24..47) inline speculative continuation (6 tok)
    int32_t  target_token = -1;               // 4  (48..51) counterfactual residual target (-1 if none)
    uint16_t spec_hits = 0;                   // 2  (52..53) times drafted
    uint16_t spec_accepts = 0;                // 2  (54..55) times accepted by target model
    uint16_t clm_fires = 0;                   // 2  (56..57) verified residual observations/trials
    uint16_t clm_successes = 0;               // 2  (58..59) verified correct residual count
    uint8_t  suffix_len = 0;                  // 1  (60)     2..16 (0 marks empty Tier-1 slot)
    uint8_t  spec_len = 0;                    // 1  (61)     0..6
    uint8_t  flags = 0;                       // 1  (62)     kClmFlag* bitmask
    uint8_t  scope_id = 0;                    // 1  (63)     0=global/default, 1..255=namespace
};

static_assert(sizeof(ClmRecord) == 64, "ClmRecord must be exactly 64 bytes");
static_assert(alignof(ClmRecord) == 64, "ClmRecord must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<ClmRecord>, "ClmRecord must be trivially copyable");
static_assert(sizeof(ClmRecord::spec_tokens) / sizeof(ClmRecord::spec_tokens[0]) == kClmMaxSpecLen,
              "kClmMaxSpecLen must match ClmRecord::spec_tokens array bound");

// 64-byte persistent binary header for .clm files (Tier-1 snapshot & Tier-2 cold table).
struct alignas(64) ClmHeader {
    char     magic[8]{};          // 8  (0..7)   "NFCLM01\0"
    uint32_t version = 0;         // 4  (8..11)  kClmFormatVersion (1)
    uint32_t vocab_size = 0;      // 4  (12..15)
    uint64_t num_records = 0;     // 8  (16..23)
    uint64_t model_hash64 = 0;    // 8  (24..31)
    uint64_t checksum_fnv64 = 0;  // 8  (32..39) FNV-1a 64-bit over record payload bytes
    uint64_t flags = 0;           // 8  (40..47) reserved
    uint64_t reserved[2]{};       // 16 (48..63) zero-filled
};

static_assert(sizeof(ClmHeader) == 64, "ClmHeader must be exactly 64 bytes");
static_assert(std::is_standard_layout_v<ClmHeader>, "ClmHeader must be standard layout");
static_assert(std::is_trivially_copyable_v<ClmHeader>, "ClmHeader must be trivially copyable");
static_assert(offsetof(ClmHeader, checksum_fnv64) == 32, "ClmHeader checksum_fnv64 must start at offset 32");

// ---------------------------------------------------------------------------
// Deterministic Hashing & Exact Tail Helpers
// ---------------------------------------------------------------------------

inline uint64_t clm_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t clm_fnv1a64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

// FNV-1a 64-bit checksum covering header bytes [0..31] (magic, version,
// vocab_size, num_records, model_hash64) followed by payload bytes.
inline uint64_t clm_compute_checksum(
    const ClmHeader& hdr,
    const void* payload,
    size_t payload_bytes) noexcept
{
    uint64_t h = 0xCBF29CE484222325ULL;
    const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
    for (size_t i = 0; i < offsetof(ClmHeader, checksum_fnv64); ++i) {
        h ^= static_cast<uint64_t>(hp[i]);
        h *= 0x100000001B3ULL;
    }
    const auto* pp = static_cast<const uint8_t*>(payload);
    for (size_t i = 0; i < payload_bytes; ++i) {
        h ^= static_cast<uint64_t>(pp[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline uint64_t compute_clm_tag64(
    uint8_t scope_id,
    const int32_t* suffix,
    size_t suffix_len) noexcept
{
    uint64_t h = 0xCBF29CE484222325ULL;
    h ^= static_cast<uint64_t>(scope_id);
    h *= 0x100000001B3ULL;
    h ^= static_cast<uint64_t>(suffix_len);
    h *= 0x100000001B3ULL;
    for (size_t i = 0; i < suffix_len; ++i) {
        const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(suffix[i]));
        h ^= clm_splitmix64(tok ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        h *= 0x100000001B3ULL;
    }
    return clm_splitmix64(h);
}

inline void fill_clm_exact_tail(
    const int32_t* suffix,
    size_t suffix_len,
    uint32_t out_tail[kClmExactTailLen]) noexcept
{
    out_tail[0] = 0;
    out_tail[1] = 0;
    out_tail[2] = 0;
    out_tail[3] = 0;
    const size_t n = std::min(suffix_len, kClmExactTailLen);
    const size_t dst_off = kClmExactTailLen - n;
    const size_t src_off = suffix_len - n;
    for (size_t i = 0; i < n; ++i) {
        out_tail[dst_off + i] = static_cast<uint32_t>(suffix[src_off + i]);
    }
}

inline bool clm_record_matches_key(
    const ClmRecord& rec,
    uint64_t tag64,
    const uint32_t tail[kClmExactTailLen],
    uint8_t suffix_len,
    uint8_t scope_id) noexcept
{
    return rec.suffix_len == suffix_len &&
           rec.scope_id == scope_id &&
           rec.tag64 == tag64 &&
           rec.exact_tail[0] == tail[0] &&
           rec.exact_tail[1] == tail[1] &&
           rec.exact_tail[2] == tail[2] &&
           rec.exact_tail[3] == tail[3];
}

// ---------------------------------------------------------------------------
// Phase B Exact Probability / Calibration Math
// ---------------------------------------------------------------------------

// Exact Wilson score lower confidence bound, clamped to [0.0f, 1.0f].
inline float wilson_lcb(uint32_t successes, uint32_t trials, float z = 1.96f) noexcept {
    if (trials == 0) return 0.0f;
    if (successes > trials) successes = trials;
    if (!std::isfinite(z)) z = 0.0f;
    z = std::max(z, 0.0f);
    const double n = static_cast<double>(trials);
    const double p = static_cast<double>(successes) / n;
    const double z_d = static_cast<double>(z);
    const double z2 = z_d * z_d;
    const double denom = 1.0 + z2 / n;
    const double center = p + z2 / (2.0 * n);
    const double disc = (p * (1.0 - p) + z2 / (4.0 * n)) / n;
    const double half = z_d * std::sqrt(disc > 0.0 ? disc : 0.0);
    const double lb = (center - half) / denom;
    if (lb <= 0.0) return 0.0f;
    if (lb >= 1.0) return 1.0f;
    return static_cast<float>(lb);
}

// Log-loss-optimal additive logit delta achieving target probability t* = pi_lb.
// Returns exact 0.0f (No-Op) when pi_lb <= p_base, p_base >= 1 - 1e-6, or pi_lb <= 1e-6.
// For unclamped delta: sigmoid(logit(p_base) + delta) == pi_lb.
inline float compute_optimal_logit_delta(
    float p_base,
    float pi_lb,
    float max_delta = 6.0f) noexcept
{
    constexpr float kEps = 1e-6f;
    if (!std::isfinite(p_base) || !std::isfinite(pi_lb) || !std::isfinite(max_delta)) {
        return 0.0f;
    }
    if (pi_lb <= p_base || p_base >= 1.0f - kEps || pi_lb <= kEps || max_delta <= 0.0f) {
        return 0.0f;
    }
    const double p = std::clamp(static_cast<double>(p_base),
                                static_cast<double>(kEps),
                                1.0 - static_cast<double>(kEps));
    const double t = std::clamp(static_cast<double>(pi_lb),
                                static_cast<double>(kEps),
                                1.0 - static_cast<double>(kEps));
    const double logit_t = std::log(t / (1.0 - t));
    const double logit_p = std::log(p / (1.0 - p));
    const double delta = logit_t - logit_p;
    if (delta <= 0.0) return 0.0f;
    return static_cast<float>(std::min(delta, static_cast<double>(max_delta)));
}

// ---------------------------------------------------------------------------
// Hard Control-Token Denylist (Phase B Safety Guard)
// ---------------------------------------------------------------------------

class ClmControlDenylist {
public:
    ClmControlDenylist() = default;
    ClmControlDenylist(std::initializer_list<int32_t> tokens);

    void add(int32_t token_id);
    void clear() noexcept { tokens_.clear(); }
    bool contains(int32_t token_id) const noexcept;
    size_t size() const noexcept { return tokens_.size(); }
    bool empty() const noexcept { return tokens_.empty(); }

private:
    std::vector<int32_t> tokens_; // kept sorted & unique
};

// ---------------------------------------------------------------------------
// Configuration & 2-Tier Sidecar Class
// ---------------------------------------------------------------------------

struct ClmConfig {
    size_t initial_capacity = 16384;     // rounded up to power of 2
    size_t max_capacity = (1u << 20);    // 1M records = 64 MiB hard RAM bound
    float  max_load_factor = 0.65f;
    uint32_t vocab_size = 0;
    uint64_t model_hash64 = 0;
};

struct ClmRecordKey {
    uint64_t tag64 = 0;
    uint32_t exact_tail[kClmExactTailLen]{};
    uint8_t  suffix_len = 0;
    uint8_t  scope_id = 0;
};

// JSON-escapes a raw hunk string (\" \\ \b \f \n \r \t and control chars < 0x20)
// so workspace .clm ingests match inside JSON tool-call string arguments.
inline std::string clm_json_escape(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 4);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

class ClmSidecar {
public:
    explicit ClmSidecar(const ClmConfig& cfg = ClmConfig{});
    ~ClmSidecar();

    ClmSidecar(const ClmSidecar&) = delete;
    ClmSidecar& operator=(const ClmSidecar&) = delete;
    ClmSidecar(ClmSidecar&&) = delete;
    ClmSidecar& operator=(ClmSidecar&&) = delete;

    // --- Phase A: 100% Lossless Online Suffix-Spec Drafter -----------------

    // Longest-suffix-first lookup (L = min(12, ctx_len) down to 4).
    // Checks scope_id first, then falls back to scope_id=0 if scoped miss.
    // Verifies exact tag64 + exact_tail[0..3] match and adaptive acceptance gate.
    bool query_suffix_draft(
        const int32_t* context,
        size_t ctx_len,
        uint8_t scope_id,
        int max_k,
        int32_t* out_draft,
        int& out_len,
        float min_accept_rate = 0.55f,
        size_t* out_matched_len = nullptr,
        uint8_t* out_matched_scope = nullptr) const noexcept;

    // Ingests ONLY committed tokens into Tier-1 hot RAM table.
    // Sliding suffixes of length {4, 6, 8, 12} -> next up to 6 tokens.
    // `first_target_idx` (P2-12): skip target positions < first_target_idx so
    // prompt prefix tokens provide n-gram context without recording prompt->prompt continuations.
    // `replace`: when true, overwrites conflicting continuations and resets hit/accept counters
    // (draft-only: NEVER sets kClmFlagResidual!).
    void record_committed_tokens(
        const int32_t* tokens,
        size_t count,
        uint8_t scope_id = 0,
        size_t first_target_idx = 0,
        bool replace = false);

    // Same as record_committed_tokens() but returns the number of conflicting
    // continuations replaced (and optionally emits touched keys for per-file rev tracking).
    // Strictly draft-only: NEVER sets kClmFlagResidual.
    size_t record_token_sequence(
        const int32_t* tokens,
        size_t count,
        uint8_t scope_id = 0,
        size_t first_target_idx = 0,
        bool replace = false,
        std::vector<ClmRecordKey>* out_keys = nullptr);

    // Zeros spec_len (and hit/accept counters) on the given keys in Tier-1 while keeping
    // suffix_len intact so linear-probing chains never break. Query skips spec_len == 0.
    size_t clear_spec_for_keys(const std::vector<ClmRecordKey>& keys);

    // Updates saturating spec_hits / spec_accepts (promotes cold Tier-2 hit if needed).
    bool record_draft_outcome(
        const int32_t* suffix,
        size_t suffix_len,
        uint8_t scope_id,
        bool accepted);

    // --- Phase B: Residual-Only Counterfactual Logit Memory ----------------

    // Records a counterfactual fix observation (strictly rejects denylist tokens).
    bool record_counterfactual_fix(
        const int32_t* suffix,
        size_t suffix_len,
        uint8_t scope_id,
        int32_t target_token,
        bool verified_success,
        bool answer_only,
        bool verified_recipe,
        const ClmControlDenylist& denylist);

    // Queries whether a verified residual logit override should fire at the
    // current context. Returns false (out_delta = 0.0f) unless ALL guards pass.
    // Intentionally not noexcept because base_prob_of_target_fn may throw.
    template <typename BaseProbFn>
    bool query_logit_override(
        const int32_t* context,
        size_t ctx_len,
        uint8_t scope_id,
        bool in_think,
        BaseProbFn&& base_prob_of_target_fn,
        const ClmControlDenylist& denylist,
        int32_t& out_target_tok,
        float& out_delta,
        uint32_t min_evidence = 3,
        float min_pi_lb = 0.75f,
        float max_delta = 6.0f,
        float z = 1.96f) const
    {
        out_target_tok = -1;
        out_delta = 0.0f;

        if (!context || ctx_len < kClmMinSuffixLen) {
            return false;
        }

        ClmRecord rec{};
        uint32_t eff_vocab = 0;
        if (!find_residual_record(context, ctx_len, scope_id, rec, eff_vocab)) {
            return false;
        }

        if ((rec.flags & kClmFlagResidual) == 0) {
            return false;
        }
        if (in_think && (rec.flags & kClmFlagAnswerOnly) != 0) {
            return false;
        }
        if (rec.target_token < 0 || denylist.contains(rec.target_token)) {
            return false;
        }
        if (eff_vocab > 0 && static_cast<uint32_t>(rec.target_token) >= eff_vocab) {
            return false;
        }
        if (rec.clm_fires < min_evidence) {
            return false;
        }

        const float pi_lb = wilson_lcb(rec.clm_successes, rec.clm_fires, z);
        if (pi_lb < min_pi_lb) {
            return false;
        }

        const float p_base = base_prob_of_target_fn(rec.target_token);
        const float delta = compute_optimal_logit_delta(p_base, pi_lb, max_delta);
        if (delta <= 0.0f) {
            return false;
        }

        out_target_tok = rec.target_token;
        out_delta = delta;
        return true;
    }

    // Fast pre-check (no base_prob callback / zero GPU sync) used to skip speculative
    // drafting on the rare token where a verified Phase-B residual candidate passes all gates.
    bool has_residual_candidate(
        const int32_t* context,
        size_t ctx_len,
        uint8_t scope_id,
        bool in_think,
        const ClmControlDenylist& denylist,
        uint32_t min_evidence = 3,
        float min_pi_lb = 0.75f,
        float z = 1.96f) const noexcept
    {
        if (!context || ctx_len < kClmMinSuffixLen) return false;
        ClmRecord rec{};
        uint32_t eff_vocab = 0;
        if (!find_residual_record(context, ctx_len, scope_id, rec, eff_vocab)) return false;
        if ((rec.flags & kClmFlagResidual) == 0) return false;
        if (in_think && (rec.flags & kClmFlagAnswerOnly) != 0) return false;
        if (rec.target_token < 0 || denylist.contains(rec.target_token)) return false;
        if (eff_vocab > 0 && static_cast<uint32_t>(rec.target_token) >= eff_vocab) return false;
        if (rec.clm_fires < min_evidence) return false;
        return wilson_lcb(rec.clm_successes, rec.clm_fires, z) >= min_pi_lb;
    }

    // --- Direct Record Access (Tools / Collision Tests) --------------------

    // Inserts or overwrites a record in Tier-1 keyed by (tag64, exact_tail, suffix_len, scope_id).
    void upsert_record(const ClmRecord& rec);

    // --- Persistence & 2-Tier Management -----------------------------------

    // Atomically writes Tier-1 occupied records (sorted by tag64) via .tmp + flush + rename.
    bool save_tier1_atomic(const std::string& path, std::string* err_out = nullptr) const;

    // Loads a .clm file into Tier-1 hot RAM table (replaces existing Tier-1 contents).
    bool load_tier1(const std::string& path, std::string* err_out = nullptr);

    // Attaches a read-only sorted .clm file as Tier-2 cold backing store (zero-copy mmap).
    bool attach_cold_tier2(const std::string& path, std::string* err_out = nullptr);

    // Releases the attached Tier-2 cold mapping.
    void detach_cold_tier2() noexcept;

    // Clears all Tier-1 records (does not detach Tier-2).
    void clear_tier1();

    // Writes an arbitrary vector of records as a sorted, checksummed .clm file atomically.
    static bool write_cold_tier2_atomic(
        const std::string& path,
        const std::vector<ClmRecord>& records,
        uint32_t vocab_size = 0,
        uint64_t model_hash64 = 0,
        std::string* err_out = nullptr);

    // --- Telemetry ---------------------------------------------------------

    size_t tier1_size() const noexcept;
    size_t tier1_capacity() const noexcept;
    size_t tier2_size() const noexcept;
    bool has_tier2() const noexcept;
    uint32_t vocab_size() const noexcept {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        return vocab_size_;
    }
    uint64_t model_hash64() const noexcept {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        return model_hash64_;
    }

private:
    struct ColdTierMapping;

    // Finds the first matching residual record (longest-suffix-first, scoped -> global).
    bool find_residual_record(
        const int32_t* context,
        size_t ctx_len,
        uint8_t scope_id,
        ClmRecord& out_rec,
        uint32_t& out_vocab_size) const noexcept;

    // Unlocked Tier-1 helpers (caller holds mtx_).
    int64_t find_tier1_index_locked(
        uint64_t tag64,
        const uint32_t tail[kClmExactTailLen],
        uint8_t suffix_len,
        uint8_t scope_id) const noexcept;

    const ClmRecord* find_tier2_locked(
        uint64_t tag64,
        const uint32_t tail[kClmExactTailLen],
        uint8_t suffix_len,
        uint8_t scope_id) const noexcept;

    bool needs_rehash_locked() const noexcept;
    void rehash_locked(size_t new_capacity);
    ClmRecord* acquire_slot_for_key_locked(
        uint64_t tag64,
        const uint32_t tail[kClmExactTailLen],
        uint8_t suffix_len,
        uint8_t scope_id,
        bool& out_existed);

    static size_t next_power_of_two(size_t n) noexcept;
    static uint32_t eviction_score(const ClmRecord& rec) noexcept;
    static bool record_less_for_sort(const ClmRecord& a, const ClmRecord& b) noexcept;

    ClmConfig cfg_;
    uint32_t vocab_size_ = 0;
    uint64_t model_hash64_ = 0;

    mutable std::shared_mutex mtx_;
    std::vector<ClmRecord> tier1_;
    size_t tier1_count_ = 0;

    std::unique_ptr<ColdTierMapping> cold_;
};

} // namespace nemochonk
} // namespace hf
