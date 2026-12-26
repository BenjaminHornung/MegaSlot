#pragma once
// ============================================================================
// NemoChonk Native-1M..8M Addressing Safety, Budget Policy & Per-Head Alpha
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/csrc/nemochonk/nemochonk_engine.cu
//   - nefon/csrc/nemochonk/nemochonk_http_server.cpp
//   - nefon/tests/test_longctx_1m_cpu.cpp (CPU + ASan/UBSan test)
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {

constexpr int      kNative1MSeqLen          = 1048576; // 1 Mi tokens (native max_position_embeddings)
constexpr int      kExtrap4MSeqLen          = 4194304; // 4 Mi tokens (NoPE / Page-BALSA-64)
constexpr int      kExtrap8MSeqLen          = 8388608; // 8 Mi tokens (explicit NEFON_ALLOW_EXTRAP_CTX=1)
constexpr int      kPerHeadAlphaDefaultN0   = 262144;  // Base context threshold N0 (matches GDP CDER)
constexpr size_t   kWsl2ZeroCopyCapBytes    = 6144ULL * 1024ULL * 1024ULL; // 6.000 GiB real WSL2 d3dkmthk pinned cap
constexpr size_t   kHttpMinPayloadMaxMiB    = 64ULL;
constexpr size_t   kHttpMaxPayloadMaxMiB    = 512ULL;
constexpr size_t   kPrefixCaptureBatchBlks  = 128ULL;  // ~90 MiB peak transient RAM per capture batch
constexpr float    kPerHeadAlphaMin         = 1e-4f;
constexpr float    kPerHeadAlphaMax         = 64.0f;

// ----------------------------------------------------------------------------
// 1. Overflow-safe 64-bit addressing arithmetic for 1M..8M+ contexts
// ----------------------------------------------------------------------------

inline bool safe_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > (std::numeric_limits<size_t>::max() / b)) {
        out = 0u;
        return false;
    }
    out = a * b;
    return true;
}

inline bool safe_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > (std::numeric_limits<size_t>::max() - b)) {
        out = 0u;
        return false;
    }
    out = a + b;
    return true;
}

inline size_t dsa_layer_stride_bytes(int max_seq_len, size_t row_bytes) noexcept {
    if (max_seq_len <= 0 || row_bytes == 0u) return 0u;
    return static_cast<size_t>(max_seq_len) * row_bytes;
}

inline size_t dsa_cache_offset_bytes(
    int layer, int pos, int max_seq_len, size_t row_bytes) noexcept
{
    if (layer < 0 || pos < 0 || max_seq_len <= 0 || row_bytes == 0u) return 0u;
    const size_t layer_bytes = static_cast<size_t>(max_seq_len) * row_bytes;
    return static_cast<size_t>(layer) * layer_bytes + static_cast<size_t>(pos) * row_bytes;
}

inline size_t dsa_score_offset_elems(int q_row, int k_col, size_t score_stride) noexcept {
    if (q_row < 0 || k_col < 0 || score_stride == 0u) return 0u;
    return static_cast<size_t>(q_row) * score_stride + static_cast<size_t>(k_col);
}

inline void dsa_split_kv_range(
    int n_sel, int split_id, int num_splits, int& k_begin, int& k_end) noexcept
{
    if (n_sel <= 0 || num_splits <= 1) {
        k_begin = 0;
        k_end   = (n_sel > 0) ? n_sel : 0;
        return;
    }
    const int64_t ns = static_cast<int64_t>(n_sel);
    const int64_t sp = static_cast<int64_t>(num_splits);
    k_begin = static_cast<int>((ns * static_cast<int64_t>(split_id)) / sp);
    k_end   = static_cast<int>((ns * static_cast<int64_t>(split_id + 1)) / sp);
}

inline int dsa_stream_index_key_blocks(int seq_len, int b_k = 65536) noexcept {
    if (seq_len <= 0 || b_k <= 0) return 0;
    const int64_t s = static_cast<int64_t>(seq_len);
    const int64_t b = static_cast<int64_t>(b_k);
    return static_cast<int>((s + b - 1) / b);
}

// ----------------------------------------------------------------------------
// 2. Context-Cap & NEFON_NEMOCHONK_IDX_HOST Auto Policy
// ----------------------------------------------------------------------------

inline std::string trim_lower_ascii(const char* raw) {
    if (raw == nullptr) return {};
    const char* b = raw;
    while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    std::string out;
    out.reserve(static_cast<size_t>(e - b));
    for (const char* p = b; p < e; ++p) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return out;
}

// Auto policy for NEFON_NEMOCHONK_IDX_HOST:
//   - max_seq_len <= 1,048,576 -> false (keep 648 MiB INT4 indexer 100% in VRAM @ 750 GB/s!)
//   - max_seq_len >  1,048,576 -> true  (spill indexer cleanly to pinned mapped Host RAM, 0 MiB VRAM)
//   - Explicit 0/false/off/no or 1/true/on/yes overrides auto in either direction.
inline bool resolve_dsa_idx_host_policy(int max_seq_len, const char* env_val) noexcept {
    const bool auto_val = (max_seq_len > kNative1MSeqLen);
    if (env_val == nullptr || env_val[0] == '\0') {
        return auto_val;
    }
    const std::string v = trim_lower_ascii(env_val);
    if (v.empty() || v == "auto") {
        return auto_val;
    }
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        return false;
    }
    return auto_val;
}

// Clean max_pos_cap resolver:
//   - Native cfg_max_pos_emb (1,048,576 on NemoChonk) is always allowed directly.
//   - Extrapolation above cfg_max_pos_emb:
//       * NEFON_ALLOW_EXTRAP_CTX=1 -> up to 8,388,608 (8M).
//       * NoPE / Page-BALSA-64     -> up to 4,194,304 (4M, preserves existing 4M native tier).
//       * Otherwise cleanly capped at native cfg_max_pos_emb.
inline int resolve_max_pos_cap(
    int opt_max_seq_len,
    int cfg_max_pos_emb,
    bool is_nope,
    bool pb64_enabled,
    bool allow_extrap_ctx) noexcept
{
    int cap = (cfg_max_pos_emb > 0) ? cfg_max_pos_emb : kNative1MSeqLen;
    if (opt_max_seq_len > cap) {
        if (allow_extrap_ctx) {
            cap = std::max(cap, kExtrap8MSeqLen);
        } else if (is_nope || pb64_enabled) {
            cap = std::max(cap, kExtrap4MSeqLen);
        }
    }
    return cap;
}

// ----------------------------------------------------------------------------
// 3. Exact 1M..8M VRAM + Pinned Host-RAM Budget Accounting
// ----------------------------------------------------------------------------

struct LongCtxMemoryBudget {
    int    max_seq_len             = 0;
    size_t dsa_kv_bytes            = 0;
    size_t mtp_kv_bytes            = 0;
    size_t total_kv_bytes          = 0;
    size_t dsa_idx_bytes           = 0;
    size_t mtp_idx_bytes           = 0;
    size_t total_idx_bytes         = 0;
    size_t vram_bytes              = 0;
    size_t host_pinned_bytes       = 0;
    bool   kv_is_host              = false;
    bool   idx_is_host             = false;
    bool   fits_wsl2_zero_copy_cap = true;
    bool   overflow                = false;
};

inline LongCtxMemoryBudget compute_longctx_memory_budget_dig(
    int max_seq_len,
    int num_dsa_layers,
    int num_idx_layers,
    bool has_mtp,
    size_t kv_row_bytes,
    size_t dsa_idx_row_bytes,
    size_t mtp_idx_row_bytes,
    bool kv_is_host,
    bool idx_is_host,
    int mtp_kv_cap = 0,
    int mtp_idx_cap = 0,
    bool mtp_kv_in_vram = false) noexcept
{
    LongCtxMemoryBudget b{};
    b.max_seq_len = max_seq_len;
    b.kv_is_host  = kv_is_host;
    b.idx_is_host = idx_is_host;
    if (max_seq_len <= 0) {
        return b;
    }

    const size_t seq = static_cast<size_t>(max_seq_len);
    const size_t eff_mtp_kv_cap = (mtp_kv_cap > 0 && mtp_kv_cap < max_seq_len)
        ? static_cast<size_t>(mtp_kv_cap)
        : seq;
    const size_t eff_mtp_idx_cap = (mtp_idx_cap > 0 && mtp_idx_cap < max_seq_len)
        ? static_cast<size_t>(mtp_idx_cap)
        : seq;

    size_t kv_layer = 0, idx_layer = 0;
    bool ok = true;
    ok = ok && safe_mul_size(seq, kv_row_bytes, kv_layer);
    ok = ok && safe_mul_size(seq, dsa_idx_row_bytes, idx_layer);
    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_dsa_layers)), kv_layer, b.dsa_kv_bytes);
    if (has_mtp) {
        ok = ok && safe_mul_size(eff_mtp_kv_cap, kv_row_bytes, b.mtp_kv_bytes);
    }
    ok = ok && safe_add_size(b.dsa_kv_bytes, b.mtp_kv_bytes, b.total_kv_bytes);

    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_idx_layers)), idx_layer, b.dsa_idx_bytes);
    if (has_mtp) {
        ok = ok && safe_mul_size(eff_mtp_idx_cap, mtp_idx_row_bytes, b.mtp_idx_bytes);
    }
    ok = ok && safe_add_size(b.dsa_idx_bytes, b.mtp_idx_bytes, b.total_idx_bytes);

    size_t vram = 0u, host = 0u;
    if (kv_is_host) {
        ok = ok && safe_add_size(host, b.dsa_kv_bytes, host);
    } else {
        ok = ok && safe_add_size(vram, b.dsa_kv_bytes, vram);
    }
    if (kv_is_host && !mtp_kv_in_vram) {
        ok = ok && safe_add_size(host, b.mtp_kv_bytes, host);
    } else {
        ok = ok && safe_add_size(vram, b.mtp_kv_bytes, vram);
    }
    if (idx_is_host) {
        ok = ok && safe_add_size(host, b.total_idx_bytes, host);
    } else {
        ok = ok && safe_add_size(vram, b.total_idx_bytes, vram);
    }

    b.overflow = !ok;
    b.vram_bytes = ok ? vram : 0u;
    b.host_pinned_bytes = ok ? host : 0u;
    b.fits_wsl2_zero_copy_cap = ok && (b.host_pinned_bytes <= kWsl2ZeroCopyCapBytes);
    return b;
}

inline LongCtxMemoryBudget compute_longctx_memory_budget(
    int max_seq_len,
    int num_dsa_layers,
    int num_idx_layers,
    bool has_mtp,
    size_t kv_row_bytes,
    size_t dsa_idx_row_bytes,
    size_t mtp_idx_row_bytes,
    bool kv_is_host,
    bool idx_is_host) noexcept
{
    return compute_longctx_memory_budget_dig(
        max_seq_len, num_dsa_layers, num_idx_layers, has_mtp,
        kv_row_bytes, dsa_idx_row_bytes, mtp_idx_row_bytes,
        kv_is_host, idx_is_host,
        /*mtp_kv_cap=*/0, /*mtp_idx_cap=*/0, /*mtp_kv_in_vram=*/false);
}

// ----------------------------------------------------------------------------
// 3b. Wave-48A Disjoint-Slab Batching Alignment & Memory Budget Helpers
// ----------------------------------------------------------------------------

constexpr int kSlabBlockAlign = 256; // Matches avx512_idx::kBlockSize for disjoint block summaries

inline int align_slab_cap_256(int raw_cap) noexcept {
    if (raw_cap <= 0) return 0;
    const int64_t aligned = ((static_cast<int64_t>(raw_cap) + (kSlabBlockAlign - 1)) / kSlabBlockAlign) * kSlabBlockAlign;
    return (aligned > static_cast<int64_t>(std::numeric_limits<int>::max()))
        ? 0
        : static_cast<int>(aligned);
}

struct BatchSlabMemoryBudget {
    int    batch_slots             = 0;
    int    slot_slab_cap           = 0;
    size_t pool_rows               = 0;
    size_t dsa_kv_bytes            = 0;
    size_t dsa_idx_bytes           = 0;
    size_t sid_summary_bytes       = 0;
    size_t mflashkv_idx_bytes      = 0;
    size_t total_host_bytes        = 0;
    bool   fits_int32_rows         = true;
    bool   fits_wsl2_zero_copy_cap = true;
    bool   needs_pageable_mmap_thp = false;
    bool   overflow                = false;
};

inline BatchSlabMemoryBudget compute_batch_slab_memory_budget(
    int batch_slots,
    int raw_slot_slab_cap,
    int num_dsa_layers,
    int num_idx_layers,
    size_t kv_row_bytes,
    size_t idx_row_bytes,
    size_t sid_summary_bytes_per_block = 576u,
    size_t mflashkv_idx_bytes_per_page = 136u) noexcept
{
    BatchSlabMemoryBudget out{};
    if (batch_slots <= 0 || raw_slot_slab_cap <= 0) {
        return out;
    }
    out.batch_slots = batch_slots;
    out.slot_slab_cap = align_slab_cap_256(raw_slot_slab_cap);
    if (out.slot_slab_cap <= 0) {
        out.overflow = true;
        out.fits_int32_rows = false;
        return out;
    }
    bool ok = true;
    ok = ok && safe_mul_size(static_cast<size_t>(batch_slots), static_cast<size_t>(out.slot_slab_cap), out.pool_rows);
    out.fits_int32_rows = ok && (out.pool_rows <= static_cast<size_t>(std::numeric_limits<int>::max()));

    size_t kv_layer = 0u, idx_layer = 0u;
    ok = ok && safe_mul_size(out.pool_rows, kv_row_bytes, kv_layer);
    ok = ok && safe_mul_size(out.pool_rows, idx_row_bytes, idx_layer);
    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_dsa_layers)), kv_layer, out.dsa_kv_bytes);
    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_idx_layers)), idx_layer, out.dsa_idx_bytes);

    const size_t n_blocks = out.pool_rows / static_cast<size_t>(kSlabBlockAlign);
    const size_t n_pages = (out.pool_rows + 15u) / 16u;
    size_t sid_layer = 0u, mf_layer = 0u;
    ok = ok && safe_mul_size(n_blocks, sid_summary_bytes_per_block, sid_layer);
    ok = ok && safe_mul_size(n_pages, mflashkv_idx_bytes_per_page, mf_layer);
    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_idx_layers)), sid_layer, out.sid_summary_bytes);
    ok = ok && safe_mul_size(static_cast<size_t>(std::max(0, num_dsa_layers)), mf_layer, out.mflashkv_idx_bytes);

    ok = ok && safe_add_size(out.dsa_kv_bytes, out.dsa_idx_bytes, out.total_host_bytes);
    out.overflow = !ok;
    out.fits_wsl2_zero_copy_cap = ok && (out.total_host_bytes <= kWsl2ZeroCopyCapBytes);
    out.needs_pageable_mmap_thp = !out.fits_wsl2_zero_copy_cap || (out.slot_slab_cap > kNative1MSeqLen);
    return out;
}

// ----------------------------------------------------------------------------
// 4. Opt-In Per-Head alpha_h Attention Temperature Parser (NEFON_DSA_PER_HEAD_ALPHA)
//    - Empty / whitespace / all-1.0f -> ok=true, active=false (0-ULP bit-exact no-op!)
//    - Accepts exactly n_heads (broadcast across num_dsa_layers) OR
//      num_dsa_layers * n_heads positive finite floats in [1e-4, 64.0].
//    - Rejects NaN, Inf, <=0, malformed tokens, trailing/empty commas, or wrong count.
// ----------------------------------------------------------------------------

struct PerHeadAlphaParseResult {
    bool               ok     = true;
    bool               active = false;
    std::vector<float> values; // size = num_dsa_layers * n_heads when active
    std::string        error;
};

inline PerHeadAlphaParseResult parse_dsa_per_head_alpha(
    const char* raw, int num_dsa_layers, int n_heads)
{
    PerHeadAlphaParseResult res{};
    if (raw == nullptr) {
        return res;
    }

    // Trim surrounding ASCII whitespace
    const char* b = raw;
    while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    if (b == e) {
        return res; // empty -> 0-ULP no-op
    }

    if (num_dsa_layers <= 0 || n_heads <= 0) {
        res.ok = false;
        res.error = "invalid DSA geometry for per-head alpha";
        return res;
    }

    const size_t expected_per_head = static_cast<size_t>(n_heads);
    const size_t expected_full     = static_cast<size_t>(num_dsa_layers) * static_cast<size_t>(n_heads);

    std::vector<float> parsed;
    parsed.reserve(expected_full);

    const char* cur = b;
    while (true) {
        const char* comma = cur;
        while (comma < e && *comma != ',') ++comma;

        // Trim token [cur, comma)
        const char* tb = cur;
        while (tb < comma && std::isspace(static_cast<unsigned char>(*tb))) ++tb;
        const char* te = comma;
        while (te > tb && std::isspace(static_cast<unsigned char>(*(te - 1)))) --te;
        if (tb == te) {
            res.ok = false;
            res.error = "empty element in NEFON_DSA_PER_HEAD_ALPHA CSV";
            return res;
        }

        const std::string tok(tb, static_cast<size_t>(te - tb));
        errno = 0;
        char* endp = nullptr;
        const float v = std::strtof(tok.c_str(), &endp);
        if (endp == tok.c_str() || *endp != '\0' || errno == ERANGE ||
            !std::isfinite(v) || v < kPerHeadAlphaMin || v > kPerHeadAlphaMax) {
            res.ok = false;
            res.error = "invalid alpha value '" + tok + "' (expected finite float in [1e-4, 64.0])";
            return res;
        }
        parsed.push_back(v);

        if (comma == e) break;
        cur = comma + 1;
        if (cur == e) {
            res.ok = false;
            res.error = "trailing comma in NEFON_DSA_PER_HEAD_ALPHA CSV";
            return res;
        }
    }

    if (parsed.size() != expected_per_head && parsed.size() != expected_full) {
        res.ok = false;
        res.error = "expected " + std::to_string(expected_per_head) + " or " +
                    std::to_string(expected_full) + " floats, got " + std::to_string(parsed.size());
        return res;
    }

    bool all_one = true;
    for (float v : parsed) {
        if (v != 1.0f) {
            all_one = false;
            break;
        }
    }
    if (all_one) {
        // Exact identity -> keep active=false for 0-ULP bit-exact no-op!
        res.ok = true;
        res.active = false;
        return res;
    }

    res.ok = true;
    res.active = true;
    if (parsed.size() == expected_per_head) {
        res.values.resize(expected_full);
        for (int l = 0; l < num_dsa_layers; ++l) {
            std::copy(parsed.begin(), parsed.end(),
                      res.values.begin() + static_cast<size_t>(l) * expected_per_head);
        }
    } else {
        res.values = std::move(parsed);
    }
    return res;
}

// ----------------------------------------------------------------------------
// 4b. Per-Head Alpha Graph-Key Regime Bit (Audit A2)
//
// The host selects the per-head alpha pointer from (past_len + M) > n0 at graph
// capture time and that pointer is baked into the captured graph. All three graph
// keys (m1_regime / v_regime / dsa_regime in nemo chonk_engine.cu) must therefore
// record whether alpha was active, otherwise a graph captured on one side of the
// n0 boundary is wrongly reused on the other side (alpha missing or spurious).
//
// Bit layout of the existing keys (verified against nemo chonk_engine.cu):
//   bits  0..1   sparse regime (0..3)
//   bits  4..10  mqa_splits << 4 (splits <= 64)
//   bits 12..13  v_mtp_mode << 12 (verify key only, mode 0..2)
//   bit  14      kVerifyRegimeAllSparseBit (verify key only)
//   bit  20      Page-BALSA-64 active
//   bit  21      FREE in all three keys -> per-head alpha regime bit.
// ----------------------------------------------------------------------------
constexpr int kDsaAlphaRegimeBit = (1 << 21);

// Returns kDsaAlphaRegimeBit when per-head alpha is active for this step
// (has_per_head_alpha && past_len + m > n0), else 0. Matches the host-side alpha
// pointer selection in run_mixer exactly (boundary: past_len + m == n0 -> OFF,
// past_len + m == n0 + 1 -> ON). Pure/deterministic; int64 arithmetic avoids
// overflow for 1M..8M contexts. For M=1 keys call with m=1.
inline int dsa_alpha_regime_bit(
    bool has_per_head_alpha, int past_len, int m, int n0) noexcept
{
    if (!has_per_head_alpha) {
        return 0;
    }
    const int64_t total = static_cast<int64_t>(past_len) + static_cast<int64_t>(m);
    return (total > static_cast<int64_t>(n0)) ? kDsaAlphaRegimeBit : 0;
}

// ----------------------------------------------------------------------------
// 5. HTTP 1M+ Payload Limit & PrefixRing Capture Guardrail Helpers
// ----------------------------------------------------------------------------

inline size_t resolve_http_payload_max_bytes(const char* env_val) noexcept {
    size_t mib = kHttpMinPayloadMaxMiB;
    if (env_val != nullptr && env_val[0] != '\0') {
        errno = 0;
        char* endp = nullptr;
        const long long parsed = std::strtoll(env_val, &endp, 10);
        if (endp != env_val && errno != ERANGE && parsed > 0) {
            const size_t u = static_cast<size_t>(parsed);
            mib = std::clamp(u, kHttpMinPayloadMaxMiB, kHttpMaxPayloadMaxMiB);
        }
    }
    return mib << 20;
}

// Computes how many leading blocks of a contiguous capture range fit safely in the RAM
// PrefixRing when disk spill is disabled (prevents tail blocks from evicting root block 0),
// and returns the bounded transient batch size so 1M..8M captures never spike multi-GiB RAM.
struct PrefixCaptureGuardPlan {
    size_t max_ram_blocks       = 0;
    size_t capture_batch_blocks = kPrefixCaptureBatchBlks;
    bool   truncate_to_ram_cap  = false;
};

inline PrefixCaptureGuardPlan plan_prefix_capture_guard(
    size_t prefix_kv_budget_bytes,
    size_t kv_block_payload_bytes,
    bool disk_spill_enabled) noexcept
{
    PrefixCaptureGuardPlan plan{};
    if (kv_block_payload_bytes == 0u || prefix_kv_budget_bytes < kv_block_payload_bytes) {
        plan.max_ram_blocks = 0u;
        plan.capture_batch_blocks = 0u;
        plan.truncate_to_ram_cap = !disk_spill_enabled;
        return plan;
    }
    plan.max_ram_blocks = prefix_kv_budget_bytes / kv_block_payload_bytes;
    plan.capture_batch_blocks = std::max<size_t>(1u, std::min(kPrefixCaptureBatchBlks, plan.max_ram_blocks));
    plan.truncate_to_ram_cap = !disk_spill_enabled;
    return plan;
}

// Audit A1: pure candidate-selection predicate for PrefixRing capture.
//
// The capture path must decide WHICH missing chain blocks to save into the RAM
// ring. Cutting by remaining ring *room* (max_ram_blocks - ring.size()) stalls
// capture forever once the ring is full of foreign sessions (room == 0 -> empty
// candidate list -> the LRU eviction path is never reached, so new chats lose
// prefix reuse). Cutting by chain *position* instead keeps the leading blocks of
// the new chain (0 <= b < max_ram_blocks) and lets evict_prefix_kv_if_needed
// LRU-evict foreign blocks at insert time so the new chain gets captured.
//
//   - truncate_to_ram_cap == false (disk spill ON):  keep every candidate (no cut).
//   - truncate_to_ram_cap == true  (disk spill OFF): keep candidates whose chain
//     position b satisfies 0 <= b < max_ram_blocks; negative positions and
//     positions >= max_ram_blocks are dropped (they cannot be part of a
//     residable leading prefix and would only churn the ring).
// Deterministic for unsorted/negative inputs: each candidate is decided
// independently and input order is preserved.
inline bool prefix_capture_block_within_cap(
    int block_idx, const PrefixCaptureGuardPlan& guard) noexcept
{
    if (!guard.truncate_to_ram_cap) {
        return true;
    }
    if (block_idx < 0) {
        return false;
    }
    return static_cast<size_t>(block_idx) < guard.max_ram_blocks;
}

// Vector form of prefix_capture_block_within_cap: returns the selected candidate
// indices in input order (clear API for tests/tools; the engine hot path uses the
// allocation-free predicate above to compact its parallel entry/id vectors).
inline std::vector<int> select_prefix_capture_blocks(
    const std::vector<int>& candidate_block_indices,
    const PrefixCaptureGuardPlan& guard)
{
    std::vector<int> selected;
    selected.reserve(candidate_block_indices.size());
    for (int b : candidate_block_indices) {
        if (prefix_capture_block_within_cap(b, guard)) {
            selected.push_back(b);
        }
    }
    return selected;
}

// Audit A-2.1a: pinned (non-evictable) blocks already in the ring occupy slots that
// the position-based cap cannot see. Count the pinned entries that do NOT belong to
// the chain being captured ("foreign pinned"); own-chain pinned blocks are already
// accounted for by their chain positions and must not be subtracted twice.
// Generic over the ring container (map/unordered_map of key -> entry with .pinned and
// .block_idx members); is_own_chain(key, block_idx) decides chain membership (the
// engine passes resident_.matches(block_idx, key)).
template <typename RingT, typename OwnChainFn>
inline size_t count_pinned_foreign_prefix_blocks(const RingT& ring, OwnChainFn&& is_own_chain) {
    size_t n = 0;
    for (const auto& kv : ring) {
        if (!kv.second.pinned) continue;
        if (is_own_chain(kv.first, kv.second.block_idx)) continue;
        ++n;
    }
    return n;
}

// Audit A-2.1a: effective RAM cap for capture selection = max_ram_blocks minus the
// foreign pinned blocks currently occupying the ring (clamped at 0), so a new chain
// never selects more blocks than can fit besides pinned foreign blocks (otherwise
// inserting the chain LRU-evicts its own block 0 and strands the rest of the chain,
// which is hash-chained and unrestorable without its root). Identity when no foreign
// block is pinned (behavior unchanged). Disk-spill plans (truncate_to_ram_cap == false)
// are returned unchanged: eviction spills to disk, so no RAM cap is needed on that path.
inline PrefixCaptureGuardPlan prefix_capture_guard_with_pinned_foreign(
    const PrefixCaptureGuardPlan& base, size_t pinned_foreign_blocks) noexcept
{
    PrefixCaptureGuardPlan g = base;
    if (g.truncate_to_ram_cap) {
        g.max_ram_blocks = (g.max_ram_blocks > pinned_foreign_blocks)
            ? (g.max_ram_blocks - pinned_foreign_blocks)
            : 0u;
    }
    return g;
}

// ----------------------------------------------------------------------------
// 6. Host-Side LayerNorm Mirror for Audit Dumps (Audit A4)
//
// The live indexer-K cache applies LayerNorm to d_idx_k_ inside the quant-store
// kernel (dsa_idx_k_quant_store_fp8/i4_kernel in nemo chonk_kernels.cu) before
// quantization and scoring:
//   mean    = sum(x[d]) / H
//   inv_std = rsqrtf(sum((x[d] - mean)^2) / H + eps)
//   y[d]    = ((x[d] - mean) * inv_std) * w[d] + b[d]   (w==nullptr -> 1, b==nullptr -> 0)
//
// Audit hooks must dump the SAME normalized keys, otherwise Gate 1/3 evaluate a
// different score function than the live cache. This host mirror reproduces the
// device FP32 operation order exactly; the only differences are (a) sequential
// host summation vs the device warp-tree reduction and (b) 1.0f/sqrtf vs the
// approximate rsqrtf instruction — both ~1-ulp level and acceptable for an
// offline audit dump (documented; opt-in path only).
// ----------------------------------------------------------------------------
inline void apply_layernorm_f32_host(
    float* x, int rows, int cols,
    const float* w, const float* b, float eps) noexcept
{
    if (x == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
    for (int r = 0; r < rows; ++r) {
        float* row = x + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float sum = 0.0f;
        for (int d = 0; d < cols; ++d) {
            sum += row[d];
        }
        const float mean = sum / static_cast<float>(cols);
        float var_sum = 0.0f;
        for (int d = 0; d < cols; ++d) {
            const float diff = row[d] - mean;
            var_sum = std::fma(diff, diff, var_sum);
        }
        const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(cols) + eps);
        for (int d = 0; d < cols; ++d) {
            const float norm = (row[d] - mean) * inv_std;
            row[d] = norm * (w != nullptr ? w[d] : 1.0f) + (b != nullptr ? b[d] : 0.0f);
        }
    }
}

} // namespace nemochonk
} // namespace hf
