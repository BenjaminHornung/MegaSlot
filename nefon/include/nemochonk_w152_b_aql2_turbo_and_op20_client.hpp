#pragma once
// ============================================================================
// Wave-152-B: AQL-2 Turbo Spin (Last-1.5% Gap Killer) + Op 20 Diff-Cache-KV
//             Host-Side IPC Client Helpers
//
// Header-only C++20, zero <regex>, zero HIP/HSA dependencies.
// Compiles cleanly under -Wall -Wextra -Werror -Wpedantic -UNDEBUG.
//
// Pillar 1 (AQL-2 Turbo Spin):
//   - NEFON_B4_AQL2_TURBO_SPIN_US (default "400", range 0..5000): pure user-space
//     HSA_WAIT_STATE_ACTIVE window consumed by w151a::wait_batch_decode_no_blocked_sleep
//     BEFORE the first 50 us micro-yield. Wave-151-A shipped a fixed 150 us window, so any
//     BatchDecode drain whose remaining GPU time exceeded 150 us fell into sleep_for(50 us)
//     cycles and paid ~50..120 us of OS scheduler wakeup jitter on the completion edge.
//     At 400 us, a fast decode step (remaining <= 400 us) completes inside the pure spin
//     with ZERO yields; slow steps still yield (bounded) so the core is not burned forever.
//   - Consumed by nemochonk_aql_replay.cpp at every BatchDecode async wait site.
//
// Pillar 2 (Pro7Opcode::DiffCacheKvRefresh = 20, 0xC000 Dirty/Border):
//   - Pure packing / validation / decode helpers for Pro7IpcClient::diffcache_kv_refresh_slot.
//   - Fail-closed BEFORE touching the 140 KiB SHM slot: spans are sorted (by token_pos) and
//     locally checked with the exact sidecar validator (pro7_validate_diffcache_hdr_and_spans)
//     so the sidecar never sees an unsorted / overlapping / out-of-window span array.
//   - IEEE CRC-32 + splitmix64 header signing is delegated to the sidecar's own sign_diffcache_hdr (the
//     sidecar's own signer) so the wire bytes are bit-identical to megaslot-pro7-sidecar.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nemochonk_w151_a_aql2_async_and_shutdown.hpp"
#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

namespace hf {
namespace nemochonk {
namespace w152b {

// ============================================================================
// 1. AQL-2 Turbo Spin (NEFON_B4_AQL2_TURBO_SPIN_US)
// ============================================================================

inline constexpr const char* kEnvAql2TurboSpinUs = "NEFON_B4_AQL2_TURBO_SPIN_US";
inline constexpr uint64_t kDefaultTurboSpinUs = 400ULL;   // Wave-152-B default (was 150 us fixed in W151-A)
inline constexpr uint64_t kMinTurboSpinUs     = 0ULL;     // 0 = never pure-spin (yield every poll)
inline constexpr uint64_t kMaxTurboSpinUs     = 5000ULL;  // 5 ms hard cap (one 6.5 ms decode step)
inline constexpr uint64_t kTurboMicroYieldNs  = 50'000ULL; // unchanged 50 us micro-yield
inline constexpr uint64_t kLegacyW151ActiveSpinNs = 150'000ULL; // W151-A fixed window (reference only)

// Thread-safe test override (-1 = read env, >= 0 = force value). Mirrors w151a's override idiom.
inline std::atomic<int64_t>& aql2_turbo_spin_us_test_override() noexcept {
    static std::atomic<int64_t> ov{-1};
    return ov;
}

// Returns default on null / empty / malformed / negative; otherwise clamped to [0, 5000].
inline uint64_t parse_turbo_spin_us(const char* v) noexcept {
    if (!v || v[0] == '\0') return kDefaultTurboSpinUs;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 0) return kDefaultTurboSpinUs;
    return std::clamp(static_cast<uint64_t>(parsed), kMinTurboSpinUs, kMaxTurboSpinUs);
}

inline uint64_t aql2_turbo_spin_us() noexcept {
    const int64_t ov = aql2_turbo_spin_us_test_override().load(std::memory_order_relaxed);
    if (ov >= 0) return std::clamp(static_cast<uint64_t>(ov), kMinTurboSpinUs, kMaxTurboSpinUs);
    return parse_turbo_spin_us(std::getenv(kEnvAql2TurboSpinUs));
}

// The exact config handed to w151a::wait_batch_decode_no_blocked_sleep by nemochonk_aql_replay.cpp.
// active_spin_ns = turbo_spin_us * 1000 (pure HSA_WAIT_STATE_ACTIVE), micro_yield_ns = 50 us.
inline w151a::BatchDecodeWaitConfig resolve_batch_decode_wait_config() noexcept {
    w151a::BatchDecodeWaitConfig cfg{};
    cfg.active_spin_ns = aql2_turbo_spin_us() * 1000ULL;
    cfg.micro_yield_ns = kTurboMicroYieldNs;
    return cfg;
}

// True when a drain with `remaining_ns` of GPU work left completes inside ONE pure-spin window
// (i.e. zero micro-yields, zero OS scheduler wakeup jitter on the completion edge).
constexpr bool step_fits_turbo_spin(uint64_t remaining_ns, uint64_t spin_ns) noexcept {
    return remaining_ns <= spin_ns;
}

// Deterministic upper bound on micro-yields for a drain of `remaining_ns` given the
// (spin, yield) cadence. The real loop re-evaluates completion after every poll AND after
// every yield, so the actual count is <= this bound. Used by diagnostics + the CPU test.
constexpr uint64_t turbo_yield_upper_bound(uint64_t remaining_ns, uint64_t spin_ns, uint64_t yield_ns) noexcept {
    if (remaining_ns <= spin_ns) return 0ULL;
    const uint64_t after_spin = remaining_ns - spin_ns;
    const uint64_t period = spin_ns + yield_ns;
    if (period == 0ULL) return 0ULL;
    // Each (spin + yield) cycle consumes `period`; the tail is covered by the next poll/yield check.
    return 1ULL + (after_spin > period ? (after_spin - 1ULL) / period : 0ULL);
}

// ============================================================================
// 2. Op 20 Diff-Cache-KV: request / result / stats PODs + pure helpers
// ============================================================================

namespace ps = hf::pro7_sidecar;

struct Pro7DiffCacheRefreshRequest {
    uint32_t slot_id              = 0u;
    uint32_t layer                = ps::kLayerAll;           // 0..kDsaLayers-1 or kLayerAll
    const ps::Pro7DiffSpan* spans = nullptr;                  // any order; sorted + validated locally
    uint32_t n_spans              = 0u;                       // [1..kDiffCacheMaxSpans]
    uint32_t block_size           = ps::kDiffCacheDefaultBlockSize;
    uint32_t max_border_per_block = ps::kDiffCacheDefaultMaxBorder;
    uint32_t base_kv_pos          = 0u;
    uint32_t window_len           = 0u;                       // > 0; base + window <= slot_stride
    // Optional K4V2 row payload laid out [num_layers][total_refresh_tokens][row_stride].
    // nullptr => metadata-only refresh (sidecar re-reads its own KV rows for the spans).
    const uint8_t* kv_rows        = nullptr;
    uint32_t row_stride           = static_cast<uint32_t>(ps::kK4V2RowBytes);
};

struct Pro7DiffCacheRefreshResult {
    uint32_t refreshed_spans  = 0u;   // (rsp.aux >> 16) & 0xFFFF
    uint32_t refreshed_tokens = 0u;   // rsp.aux & 0xFFFF
    uint64_t bytes_patched    = 0u;   // rsp.reserved (K4V2 bytes written by the sidecar)
    uint64_t sidecar_rtt_ns   = 0u;   // rsp.t_gpu_end - rsp.t_gpu_start (CLOCK_MONOTONIC_RAW)
    uint64_t bytes_saved_vs_full = 0u;
    uint32_t num_layers       = 0u;
    uint32_t cmd_flags        = 0u;   // 0x4000 | 0x8000 (| MultiSlot)
    uint32_t payload_bytes    = 0u;
    uint32_t crc32            = 0u;   // echoed header CRC-32 (IEEE 802.3 over the sorted span array)
};

struct Pro7DiffCacheClientStatsSnapshot {
    uint64_t calls               = 0u;
    uint64_t tokens_refreshed    = 0u;
    uint64_t bytes_saved_vs_full = 0u;
    uint64_t fallbacks           = 0u;
    uint64_t bytes_patched       = 0u;
    uint64_t border_calls        = 0u;
    uint64_t rejected_local      = 0u;  // any local pre-SHM reject: cap/shape/spans/validators (never reached the ring)
};

// Full-window K4V2 bytes that a non-differential refresh would have copied.
constexpr uint64_t diffcache_bytes_saved_vs_full(uint32_t window_len,
                                                 uint32_t refreshed_tokens,
                                                 uint32_t num_layers,
                                                 uint64_t row_bytes = ps::kK4V2RowBytes) noexcept {
    const uint64_t win = window_len;
    const uint64_t tok = refreshed_tokens;
    const uint64_t saved_tokens = (tok < win) ? (win - tok) : 0ULL;
    return saved_tokens * static_cast<uint64_t>(num_layers) * row_bytes;
}

// Dirty always (fail-closed validator requires it); Border iff any border span is present.
constexpr uint32_t diffcache_cmd_flags(bool has_border_span, bool multi_slot) noexcept {
    uint32_t f = ps::kPro7FlagDiffDirty;
    if (has_border_span) f |= ps::kPro7FlagDiffBorder;
    if (multi_slot) f |= ps::kPro7FlagMultiSlot;
    return f;
}

// Sorted span array + per-kind counts + exact token sum. Fail-closed on any violation:
// null/empty input, count == 0, unknown span_flags, token_pos outside [base, base+window),
// overlap after sorting, or span count > kDiffCacheMaxSpans. Never reads past `n`.
inline bool sort_and_validate_diff_spans(const ps::Pro7DiffSpan* in,
                                         uint32_t n,
                                         uint32_t base_kv_pos,
                                         uint32_t window_len,
                                         std::vector<ps::Pro7DiffSpan>& out_sorted,
                                         uint32_t& n_dirty,
                                         uint32_t& n_border,
                                         uint32_t& total_tokens) noexcept {
    out_sorted.clear();
    n_dirty = 0u;
    n_border = 0u;
    total_tokens = 0u;
    if (in == nullptr || n == 0u || n > ps::kDiffCacheMaxSpans || window_len == 0u) return false;
    const uint64_t win_lo = base_kv_pos;
    const uint64_t win_hi = win_lo + static_cast<uint64_t>(window_len);
    try {
        out_sorted.assign(in, in + n);
    } catch (...) {
        out_sorted.clear();
        return false;
    }
    std::sort(out_sorted.begin(), out_sorted.end(),
              [](const ps::Pro7DiffSpan& a, const ps::Pro7DiffSpan& b) noexcept {
                  if (a.token_pos != b.token_pos) return a.token_pos < b.token_pos;
                  return a.count < b.count;
              });
    uint64_t prev_end = 0ULL;
    uint64_t tok_sum = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        const ps::Pro7DiffSpan& sp = out_sorted[i];
        if (sp.count == 0u) return false;
        if (sp.span_flags != ps::kDiffSpanFlagDirty && sp.span_flags != ps::kDiffSpanFlagBorder) return false;
        const uint64_t lo = sp.token_pos;
        const uint64_t hi = lo + sp.count;
        if (lo < win_lo || hi > win_hi) return false;
        if (i > 0u && lo < prev_end) return false; // overlapping after sort
        prev_end = hi;
        tok_sum += sp.count;
        if (sp.span_flags == ps::kDiffSpanFlagDirty) ++n_dirty; else ++n_border;
    }
    if (tok_sum > 0xFFFFFFFFULL) return false;
    total_tokens = static_cast<uint32_t>(tok_sum);
    return true;
}

// Builds + signs the 256 B header exactly as the sidecar does (reserved = 0, CRC-32 over the
// raw sorted span array, splitmix64_hash_bytes over bytes [0..247]).
inline ps::Pro7DiffCacheKvHdr build_diffcache_hdr(const Pro7DiffCacheRefreshRequest& req,
                                                  const ps::Pro7DiffSpan* sorted_spans,
                                                  uint32_t n_spans,
                                                  uint32_t n_dirty,
                                                  uint32_t n_border,
                                                  uint32_t total_tokens,
                                                  uint32_t num_layers,
                                                  uint32_t flags) noexcept {
    ps::Pro7DiffCacheKvHdr hdr{};
    hdr.magic = ps::kDiffCacheMagic;
    hdr.version = ps::kDiffCacheVersion;
    hdr.slot_id = static_cast<uint16_t>(req.slot_id & 0xFFFFu);
    hdr.num_layers = num_layers;
    hdr.block_size = req.block_size;
    hdr.num_dirty_spans = n_dirty;
    hdr.num_border_spans = n_border;
    hdr.max_border_per_block = req.max_border_per_block;
    hdr.total_refresh_tokens = total_tokens;
    hdr.base_kv_pos = req.base_kv_pos;
    hdr.window_len = req.window_len;
    // Protocol invariant: hdr.flags carries ONLY the 0xC000 DiffMask bits (kPro7FlagMultiSlot lives in cmd.flags);
    // the sidecar validator requires hdr.flags == (cmd.flags & kPro7FlagDiffMask) exactly.
    hdr.flags = flags & ps::kPro7FlagDiffMask;
    ps::sign_diffcache_hdr(hdr, sorted_spans, n_spans);
    return hdr;
}

// Decodes the sidecar's Pro7RspDesc for Op 20 (status must already be Ok; seq already matched).
// aux = (total_spans << 16) | (total_refresh_tokens & 0xFFFF); reserved = bytes_patched;
// t_gpu_start/t_gpu_end are CLOCK_MONOTONIC_RAW ns captured by the sidecar handler.
inline Pro7DiffCacheRefreshResult decode_diffcache_rsp(const ps::Pro7RspDesc& rsp,
                                                       uint32_t num_layers,
                                                       uint32_t window_len,
                                                       uint32_t cmd_flags,
                                                       uint32_t payload_bytes,
                                                       uint32_t crc32) noexcept {
    Pro7DiffCacheRefreshResult r{};
    r.refreshed_spans = static_cast<uint32_t>((rsp.aux >> 16) & 0xFFFFu);
    r.refreshed_tokens = static_cast<uint32_t>(rsp.aux & 0xFFFFu);
    r.bytes_patched = rsp.reserved;
    r.sidecar_rtt_ns = (rsp.t_gpu_end >= rsp.t_gpu_start) ? (rsp.t_gpu_end - rsp.t_gpu_start) : 0ULL;
    r.num_layers = num_layers;
    r.cmd_flags = cmd_flags;
    r.payload_bytes = payload_bytes;
    r.crc32 = crc32;
    r.bytes_saved_vs_full = diffcache_bytes_saved_vs_full(window_len, r.refreshed_tokens, num_layers);
    return r;
}

// Pure kernarg-flush decision table (single-sourced by HsaReplayQueue::flush_kernarg_slab_for_submit):
//   slab not in VRAM                      -> never (host slab is coherent, no PCIe BAR read-back)
//   skip_clean_kernarg_flush == true      -> iff tracker dirty (W85 fast path; zero dirty args => zero flushes)
//   skip_clean_kernarg_flush == false     -> always (explicit legacy opt-out / debug escape hatch)
constexpr bool should_flush_kernarg_slab(bool kernargs_in_vram,
                                         bool tracker_dirty,
                                         bool skip_clean_kernarg_flush) noexcept {
    if (!kernargs_in_vram) return false;
    return skip_clean_kernarg_flush ? tracker_dirty : true;
}

} // namespace w152b
} // namespace nemochonk
} // namespace hf
