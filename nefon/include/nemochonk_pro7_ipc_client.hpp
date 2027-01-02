#pragma once

// ============================================================================
// Radeon Pro VII (gfx906, 16 GiB HBM2) Phase-B Pure C++20 POSIX SHM IPC Client
//
// Zero protocol duplication: includes ../pro7_sidecar/pro7_ipc_protocol.hpp
// directly and statically asserts exact layout/constant parity.
//
// Design (Zoomout Council §4):
//   - Dedicate 100% of Pro VII 16 GiB HBM2 to 6.20M remote DSA-KV (k_pro = 0).
//   - Hard fail-closed on missing shm, magic/ABI mismatch, unready/shutdown,
//     SA-HCB cycle-span mask overlap, timeout, or bad response checksum:
//     NEVER hangs, NEVER crashes megaslot-serve, falls back to local XTX.
//   - Zero heap allocations per RPC when buffers are reused; zero GPU deps.
//   - Compiles cleanly under g++ -std=c++20 -Wall -Wextra -Werror and hipcc.
// ============================================================================

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"
#include "nemochonk_w124_idle_sleep.hpp"
#include "nemochonk_w120_sigusr1_backtrace.hpp" // Wave-120 B: in-flight RPC opcode probe for the SIGUSR1 dump (pure C++20, 1 relaxed load when not installed)
#include "nemochonk_w152_b_aql2_turbo_and_op20_client.hpp" // Wave-152-B: Op 20 Diff-Cache-KV request/result PODs + pure pack/validate/decode helpers
#include "nemochonk_w154_c_pro7_bbr_homa_and_fenwick_live.hpp" // Wave-154-C: Opt-in BBRv1+CoDel + Homa SRPT + MstepCoalescer observer (default OFF)

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hf {
namespace nemochonk {
namespace pro7_ipc {

inline constexpr int effective_min_pos(int setting, int hot, int mirror, int topk) noexcept {
    return setting > 0 ? setting : (hot || mirror ? std::max(hot, mirror) : topk);
}

// Wave-106: prefill stream-upload threshold. An explicit setting wins; -1 (default) follows the decode
// gate, so existing deployments keep uploading from the hot tier / KV mirror boundary.
inline constexpr int effective_stream_min_tokens(int setting, int decode_min_pos) noexcept {
    return setting >= 0 ? setting : decode_min_pos;
}

// Four input cache lines per row. Never copy the 16 padding bytes.
inline void pack_kv256(uint8_t* dst, const uint8_t* src, uint32_t rows) noexcept {
    static_assert(hf::pro7_sidecar::kK4V2RowBytes == 240);
    for (; rows; --rows, dst += 240, src += 256) {
        std::memcpy(dst, src, 64);
        std::memcpy(dst + 64, src + 64, 64);
        std::memcpy(dst + 128, src + 128, 64);
        std::memcpy(dst + 192, src + 192, 48);
    }
}

// Wave-109-F: Vectorized AVX2+F16C FP32<->FP16 bulk converters (16-32x faster than scalar bit loops;
// runtime CPUID gated with bit-exact scalar fallback).
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,f16c"))) inline void f32_to_fp16_bulk_avx2_f16c(
    uint8_t* dst, const float* src, size_t count) noexcept
{
    size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        const __m256 vf = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * sizeof(uint16_t)), vh);
    }
    for (; i < count; ++i) {
        const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(src[i]);
        std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
    }
}

__attribute__((target("avx2,f16c"))) inline bool fp16_to_f32_bulk_checked_avx2_f16c(
    float* dst, const uint8_t* src, size_t count) noexcept
{
    const __m128i exp_mask = _mm_set1_epi16(0x7C00);
    size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * sizeof(uint16_t)));
        const __m128i nonfin = _mm_cmpeq_epi16(_mm_and_si128(vh, exp_mask), exp_mask);
        if (_mm_movemask_epi8(nonfin) != 0) {
            return false;
        }
        const __m256 vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
    for (; i < count; ++i) {
        uint16_t h = 0u;
        std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(uint16_t));
        const float f = hf::pro7_sidecar::pro7_fp16_to_f32(h);
        if (!std::isfinite(f)) return false;
        dst[i] = f;
    }
    return true;
}

inline bool host_supports_avx2_f16c() noexcept {
    static const bool supported = []() noexcept -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    return supported;
}
#endif

inline void f32_to_fp16_bulk(uint8_t* dst, const float* src, size_t count) noexcept {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && (defined(__GNUC__) || defined(__clang__))
    if (host_supports_avx2_f16c()) {
        f32_to_fp16_bulk_avx2_f16c(dst, src, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(src[i]);
        std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
    }
}

inline bool fp16_to_f32_bulk_checked(float* dst, const uint8_t* src, size_t count) noexcept {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && (defined(__GNUC__) || defined(__clang__))
    if (host_supports_avx2_f16c()) {
        return fp16_to_f32_bulk_checked_avx2_f16c(dst, src, count);
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        uint16_t h = 0u;
        std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(uint16_t));
        const float f = hf::pro7_sidecar::pro7_fp16_to_f32(h);
        if (!std::isfinite(f)) return false;
        dst[i] = f;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exact Phase-A Protocol Layout Parity Assertions (Zero Protocol Duplication)
// ---------------------------------------------------------------------------
static_assert(sizeof(hf::pro7_sidecar::Pro7ShmHeader) == 256u &&
              alignof(hf::pro7_sidecar::Pro7ShmHeader) == 64u,
              "Pro7ShmHeader ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::Pro7CmdDesc) == 64u &&
              alignof(hf::pro7_sidecar::Pro7CmdDesc) == 64u &&
              offsetof(hf::pro7_sidecar::Pro7CmdDesc, checksum) == 56u,
              "Pro7CmdDesc ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::Pro7RspDesc) == 64u &&
              alignof(hf::pro7_sidecar::Pro7RspDesc) == 64u &&
              offsetof(hf::pro7_sidecar::Pro7RspDesc, checksum) == 56u,
              "Pro7RspDesc ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::AppendChunkHdr) == 64u,
              "AppendChunkHdr ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::AppendChunkHdr) == sizeof(hf::nemochonk::w153b::AppendChunkHdr),
              "W153-B AppendChunkHdr 64-B ABI parity mismatch");
static_assert(hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset == 0x00005000ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kQoSlotCount == 64ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes == 140ull * 1024ull &&
              (hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes % 64ull) == 0ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotCount == 4ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes == 16ull * hf::pro7_sidecar::kMiB,
              "Pro7ShmLayout offset/size mismatch");
static_assert(hf::pro7_sidecar::kDsaLayers == 8u &&
              hf::pro7_sidecar::kQHeads == 16u &&
              hf::pro7_sidecar::kHeadDim == 256u &&
              hf::pro7_sidecar::kIdxHeads == 4u &&
              hf::pro7_sidecar::kIdxDim == 128u &&
              hf::pro7_sidecar::kK4V2RowBytes == 240ull &&
              hf::pro7_sidecar::kIdxI4RowBytes == 72ull &&
              hf::pro7_sidecar::kMaxDecodeM == 12u,
              "Core v7.5-S geometry mismatch");

inline constexpr const char* kDefaultShmName         = "/dev/shm/megaslot_pro7.shm";
inline constexpr uint32_t    kDefaultTimeoutMs       = 250u;
inline constexpr uint32_t    kMinTimeoutMs           = 10u;
inline constexpr uint32_t    kMaxTimeoutMs           = 5000u;
inline constexpr uint32_t    kDefaultAppendTimeoutMs = 2500u;
inline constexpr uint32_t    kMinAppendTimeoutMs     = 250u;
inline constexpr uint32_t    kMaxAppendTimeoutMs     = 30000u;
inline constexpr float       kEmptyLseSentinel       = -1.7e38f; // catches -FLT_MAX (-3.4028235e38f) & -inf
// Wave-108-A live P0 fix: chunk bulk AppendKvChunk RPCs to <= 4096 rows (~1.28 MiB/RPC, <1 ms over OCuLink)
// instead of 49152 rows (15.34 MiB) so a 65K+ W49A hot-tier spill NEVER trips decode timeout!
inline constexpr uint32_t    kMaxAppendChunkTokens   = 4096u;
inline constexpr uint32_t    kPrefillOffloadMinPast  = 32768u;
inline constexpr uint32_t    kPrefillPipelineDepth   = 4u;

// ---------------------------------------------------------------------------
// Stats Snapshot (lock-free read path for /api/stats; append-only fields)
// ---------------------------------------------------------------------------
struct Pro7Stats {
    bool     enabled               = false;
    bool     connected             = false;
    uint64_t remote_tokens         = 0;
    uint64_t remote_calls          = 0; // total remote RPCs (queries + appends + resets)
    uint64_t remote_timeouts       = 0;
    uint64_t fallback_count        = 0;
    double   avg_rtt_us            = 0.0; // DSA query avg RTT (unpolluted by bulk AppendKvChunk)
    uint64_t max_tokens            = 0;
    uint32_t k_pro                 = 0;
    // Wave-108-A append-only telemetry (trailing defaults preserve exact aggregate init)
    uint64_t query_calls           = 0;
    double   avg_query_rtt_us      = 0.0;
    uint64_t append_calls          = 0;
    uint64_t append_tokens         = 0;
    double   avg_append_rtt_us     = 0.0;
    uint64_t reconnect_count       = 0;
    uint32_t num_slots             = 1;
    uint64_t slot_stride           = 0;
    uint64_t batch_slot_calls      = 0;
    uint64_t prefill_offload_calls = 0;
    uint64_t rolm_r2_calls         = 0;
    uint32_t last_error_opcode     = 0;
    uint32_t last_error_status     = 0;
    bool     last_error_timed_out  = false;
    uint64_t decode_calls = 0;
    uint64_t rolm_calls = 0;
    double decode_rtt_us = 0.0;
    double append_rtt_us = 0.0;
    double rolm_rtt_us = 0.0;
    // Wave-109 Track C append-only telemetry (trailing defaults preserve exact aggregate init)
    uint64_t shadow_head_calls     = 0;
    uint64_t fou_b4_calls          = 0;
    uint64_t livemem_probe_calls   = 0;
    uint64_t livemem_attn_calls    = 0;
    // Wave-118-A append-only telemetry: NEFON_PRO7_LAZY_TRUNCATE (default OFF => all 0 / false)
    bool     lazy_truncate_enabled   = false;
    uint64_t lazy_truncates_deferred = 0; // truncate_sequence/slot calls absorbed without a blocking RPC
    uint64_t lazy_truncates_folded   = 0; // (slot, layer) pendings cleared by an overwriting Append
    uint64_t lazy_truncates_flushed  = 0; // eager-equivalent per-layer ResetSeq flush RPCs issued
    bool prefix_skip_enabled = false;
    uint64_t prefix_skip_hits = 0;
    uint64_t prefix_skip_rows_saved = 0;
    uint64_t prefix_skip_fallbacks = 0;
    // Wave-120 B append-only telemetry (trailing defaults preserve exact aggregate init)
    uint64_t prefix_skip_http_defers    = 0; // HTTP reset_before_prefill deferred into eval_prefill_impl
    uint64_t prefix_skip_http_fallbacks = 0; // deferred, yet eval_prefill_impl still reset eagerly
    bool     stage_d2h_opt              = false; // NEFON_PRO7_STAGE_D2H_OPT: stage_sync_wait/stage_copy split
    // Wave-152-B append-only telemetry (trailing defaults preserve exact aggregate init): Op 20 Diff-Cache-KV client
    uint64_t diffcache_calls            = 0; // successful Pro7Opcode::DiffCacheKvRefresh RPCs
    uint64_t diffcache_tokens_refreshed = 0; // sum of rsp.aux & 0xFFFF
    uint64_t diffcache_bytes_saved_vs_full = 0; // (window_len - refreshed) * num_layers * 240 B not copied
    uint64_t diffcache_fallbacks        = 0; // local rejects + transport/sidecar failures
    uint64_t diffcache_bytes_patched    = 0; // rsp.reserved (K4V2 bytes the sidecar actually wrote)
    uint64_t diffcache_border_calls     = 0; // calls that carried >= 1 border span (0xC000)
    uint64_t diffcache_rejected_local   = 0; // any local pre-SHM reject (cap/shape/spans/validators); never reached the ring
};

enum class RttBucket : uint8_t { Handshake, Control, Query, Append, Decode, Rolm };

struct Pro7RttCounters {
    struct Samples {
        std::atomic<uint64_t> ns{0}, calls{0};
        void add(uint64_t dt) noexcept {
            ns.fetch_add(dt, std::memory_order_relaxed);
            calls.fetch_add(1, std::memory_order_relaxed);
        }
        double average(uint64_t& count) const noexcept {
            count = calls.load(std::memory_order_relaxed);
            return count ? ns.load(std::memory_order_relaxed) * 1.e-3 / count : 0.;
        }
    };
    Samples query, append, decode, rolm;
    void record(RttBucket bucket, uint64_t ns) noexcept {
        if (bucket == RttBucket::Append) append.add(ns);
        if (bucket == RttBucket::Decode) decode.add(ns);
        if (bucket == RttBucket::Rolm) rolm.add(ns);
        if (bucket == RttBucket::Decode || bucket == RttBucket::Rolm || bucket == RttBucket::Query)
            query.add(ns);
    }
    void snapshot(Pro7Stats& s) const noexcept {
        s.avg_query_rtt_us = query.average(s.query_calls);
        s.avg_append_rtt_us = s.append_rtt_us = append.average(s.append_calls);
        s.decode_rtt_us = decode.average(s.decode_calls);
        s.rolm_rtt_us = rolm.average(s.rolm_calls);
        s.avg_rtt_us = s.query_calls ? s.avg_query_rtt_us : s.avg_append_rtt_us;
    }
};

inline bool reuse_v4_topk(bool read_only, bool macro_r2, bool micro_replay,
                          bool reuse_m1, uint32_t generation) noexcept {
    return generation && read_only && (macro_r2 || (micro_replay && reuse_m1));
}

// Pure helper for Wave-109C opt-in env gates (all default OFF = false).
inline bool pro7_optin_env_enabled(const char* env_name) noexcept {
    if (!env_name) return false;
    const char* v = std::getenv(env_name);
    if (!v || v[0] == '\0') return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

// ---------------------------------------------------------------------------
// Wave-108-A Pure-C++ Routing & Capacity Policy Helpers (CPU unit-testable)
// ---------------------------------------------------------------------------
enum class BatchSlotDsaRoute : uint8_t {
    LocalHotVram  = 0,
    Pro7Hbm2      = 1,
    LocalHostDdr5 = 2,
};

struct BatchSlotRouteInput {
    int      slot_id                 = 0;
    int      row_len                 = 0;
    int      dsa_topk                = 2048;
    int      slot_hot_vram_cap       = 0;
    int      pro7_min_pos            = 0;
    uint32_t pro7_num_slots          = 1;
    uint64_t pro7_slot_stride        = 0;
    bool     hot_vram_tier_active    = false;
    bool     pro7_b4_multi_slot_ready = false;
    bool     slot_has_cycle_mask     = false;
    bool     slot_has_tombstone      = false;
};

struct BatchSlotRouteDecision {
    BatchSlotDsaRoute route          = BatchSlotDsaRoute::LocalHostDdr5;
    uint32_t          hot_prefix_end = 0u;
    bool              valid          = true;
};

inline BatchSlotRouteDecision route_batch_slot_dsa(const BatchSlotRouteInput& in) noexcept {
    BatchSlotRouteDecision d{};
    if (in.slot_id < 0 || in.row_len < 0) {
        d.valid = false;
        return d;
    }
    if (in.hot_vram_tier_active && in.slot_hot_vram_cap > 0 && in.row_len <= in.slot_hot_vram_cap) {
        d.route = BatchSlotDsaRoute::LocalHotVram;
        d.hot_prefix_end = static_cast<uint32_t>(in.row_len);
        return d;
    }
    const int gate = (in.pro7_min_pos > 0)
        ? in.pro7_min_pos
        : std::max(in.slot_hot_vram_cap, in.dsa_topk);
    if (in.pro7_b4_multi_slot_ready &&
        !in.slot_has_cycle_mask &&
        !in.slot_has_tombstone &&
        static_cast<uint32_t>(in.slot_id) < in.pro7_num_slots &&
        in.row_len > in.dsa_topk &&
        in.row_len > gate &&
        static_cast<uint64_t>(in.row_len) <= in.pro7_slot_stride) {
        d.route = BatchSlotDsaRoute::Pro7Hbm2;
        d.hot_prefix_end = (in.hot_vram_tier_active && in.slot_hot_vram_cap > 0)
            ? static_cast<uint32_t>(std::min(in.row_len, in.slot_hot_vram_cap))
            : 0u;
        return d;
    }
    d.route = BatchSlotDsaRoute::LocalHostDdr5;
    d.hot_prefix_end = 0u;
    return d;
}

// Live :4481 P0 Fix Policy: resolves effective per-slot capacity & spill requirement for
// prefill_slot_range / append_tokens_to_slot / forward_batch_decode under W49A + HugePage Unlock + Pro7 B=4.
struct BatchSlotEffectiveCapInput {
    bool     batch_slab_mode             = false;
    bool     w49a_batch_hot_active       = false;
    bool     w49a_batch_spilled_active   = false;
    bool     batch_host_2mib_spill_ready = false;
    bool     batch_hugepage_and_unlock   = false;
    bool     pro7_b4_multi_slot_active   = false;
    int      slot_slab_cap               = 0;
    int      slot_hot_vram_cap           = 0;
    int      slot_suffix_cap             = 0;
    int      pageable_slot_cap           = 0;
    int      batch_unlocked_slot_cap     = 0;
    uint64_t pro7_slot_stride            = 0;
    int      needed_end                  = 0;
    // Wave-114 P0 #1: operator per-slot ceiling (NEFON_BATCH_MAX_SLOT_TOKENS when
    // NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1). 0 keeps the legacy W108-A behaviour where the Pro VII
    // slot stride (1,550,208) may lift the cap above the configured limit.
    int      operator_slot_cap           = 0;
};

struct BatchSlotEffectiveCapPlan {
    int  max_admissible_cap    = 0; // max token count allowed before throwing
    int  active_phys_stride    = 0; // physical row stride AFTER any required spill
    bool needs_multislot_spill = false;
    bool admissible            = false;
};

// Wave-114 P0 #1: per-slot cap the Pro VII B=4 multi-slot handshake may lift
// batch_unlocked_slot_cap_ to: min(slot_stride, pageable_slot_cap, operator_slot_cap>0).
inline int pro7_lifted_slot_cap(uint64_t pro7_slot_stride, int pageable_slot_cap,
                                int operator_slot_cap) noexcept {
    if (pageable_slot_cap <= 0) return 0;
    int cap = static_cast<int>(
        std::min<uint64_t>(pro7_slot_stride, static_cast<uint64_t>(pageable_slot_cap)));
    if (operator_slot_cap > 0) cap = std::min(cap, operator_slot_cap);
    return cap;
}

inline BatchSlotEffectiveCapPlan resolve_batch_effective_slot_cap(
    const BatchSlotEffectiveCapInput& in) noexcept
{
    BatchSlotEffectiveCapPlan p{};
    if (in.batch_slab_mode) {
        p.max_admissible_cap = std::max(0, in.slot_slab_cap);
        p.active_phys_stride = p.max_admissible_cap;
        p.admissible = (in.needed_end >= 0 && in.needed_end <= p.max_admissible_cap);
        return p;
    }
    const bool can_host_spill =
        in.batch_host_2mib_spill_ready && (in.pageable_slot_cap > 0) &&
        (in.batch_hugepage_and_unlock || in.pro7_b4_multi_slot_active);

    int spill_cap = 0;
    if (can_host_spill) {
        spill_cap = in.pageable_slot_cap;
        if (in.batch_unlocked_slot_cap > 0) {
            spill_cap = std::min(spill_cap, in.batch_unlocked_slot_cap);
        }
        if (in.pro7_b4_multi_slot_active && in.pro7_slot_stride > 0ull) {
            const int pro7_cap = static_cast<int>(
                std::min<uint64_t>(in.pro7_slot_stride, static_cast<uint64_t>(in.pageable_slot_cap)));
            spill_cap = std::max(spill_cap, pro7_cap);
        }
        // Wave-114 P0 #1: the Pro VII stride is a physical bound, never a licence to exceed the
        // operator's configured per-slot ceiling (W112 live: 369,964-token slot admitted into a
        // B=4 cohort with max_slot_tokens_cfg=262,144 because effective_slot_cap=1,550,208).
        if (in.operator_slot_cap > 0) {
            spill_cap = std::min(spill_cap, in.operator_slot_cap);
        }
    }

    if (in.w49a_batch_hot_active) {
        const int hot_cap = std::max(0, in.slot_hot_vram_cap);
        p.max_admissible_cap = can_host_spill ? std::max(hot_cap, spill_cap) : hot_cap;
        if (in.needed_end > hot_cap && can_host_spill && in.needed_end <= p.max_admissible_cap) {
            p.needs_multislot_spill = true;
            p.active_phys_stride = in.pageable_slot_cap;
        } else {
            p.needs_multislot_spill = false;
            p.active_phys_stride = hot_cap;
        }
        p.admissible = (in.needed_end >= 0 && in.needed_end <= p.max_admissible_cap);
        return p;
    }

    if (in.w49a_batch_spilled_active && can_host_spill) {
        p.max_admissible_cap = spill_cap;
        p.active_phys_stride = in.pageable_slot_cap;
        p.needs_multislot_spill = false;
        p.admissible = (in.needed_end >= 0 && in.needed_end <= p.max_admissible_cap);
        return p;
    }

    p.max_admissible_cap = std::max(0, in.slot_suffix_cap);
    p.active_phys_stride = p.max_admissible_cap;
    p.admissible = (in.needed_end >= 0 && in.needed_end <= p.max_admissible_cap);
    return p;
}

// ---------------------------------------------------------------------------
// Numerically-Stable FlashAttention Log-Sum-Exp (LSE) Merge (FP64 internal)
//   m = max(l_loc, l_rem)
//   w_loc = exp(l_loc - m),  w_rem = exp(l_rem - m)
//   O = (w_loc * O_loc + w_rem * O_rem) / (w_loc + w_rem)
//   lse = m + log(w_loc + w_rem)
// Handles empty partitions (lse == -inf or gfx906 -FLT_MAX sentinel) with
// 0 NaNs and < 1e-6 accuracy vs monolithic FP64 FlashAttention.
// Safe for in-place aliasing (o_out == o_local or o_remote, etc.).
// ---------------------------------------------------------------------------
inline bool is_empty_lse(float lse) noexcept {
    return (!std::isfinite(lse) && lse < 0.0f) || (lse <= kEmptyLseSentinel);
}

inline void merge_local_remote_lse_f32(
    const float* o_local,
    const float* lse_local,
    const float* o_remote,
    const float* lse_remote,
    float*       o_out,
    float*       lse_out,
    size_t       rows,
    size_t       head_dim) noexcept
{
    if (!lse_local || !lse_remote || !o_out || !lse_out || rows == 0u || head_dim == 0u) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        const float ll_f = lse_local[r];
        const float lr_f = lse_remote[r];
        const bool loc_empty = is_empty_lse(ll_f) || (o_local == nullptr);
        const bool rem_empty = is_empty_lse(lr_f) || (o_remote == nullptr);
        float* dst = o_out + r * head_dim;

        if (loc_empty && rem_empty) {
            std::fill_n(dst, head_dim, 0.0f);
            lse_out[r] = neg_inf;
            continue;
        }
        if (rem_empty) {
            const float* src = o_local + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = ll_f;
            continue;
        }
        if (loc_empty) {
            const float* src = o_remote + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = lr_f;
            continue;
        }

        const double ll = static_cast<double>(ll_f);
        const double lr = static_cast<double>(lr_f);
        const double m = (ll >= lr) ? ll : lr;
        const double wl = std::exp(ll - m);
        const double wr = std::exp(lr - m);
        const double sum_w = wl + wr;
        const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
        const float* sl = o_local + r * head_dim;
        const float* sr = o_remote + r * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            dst[d] = static_cast<float>(
                (wl * static_cast<double>(sl[d]) + wr * static_cast<double>(sr[d])) * inv_w);
        }
        lse_out[r] = static_cast<float>(m + std::log(sum_w));
    }
}

// ---------------------------------------------------------------------------
// Path Normalization: accepts "/dev/shm/foo.shm", "/foo.shm", or "foo.shm".
// Rejects path traversal ("..").
// ---------------------------------------------------------------------------
inline std::string normalize_shm_path(std::string_view shm_name) {
    if (shm_name.empty()) {
        return std::string(kDefaultShmName);
    }
    if (shm_name.find("..") != std::string_view::npos) {
        return {};
    }
    constexpr std::string_view kDevShm = "/dev/shm/";
    if (shm_name.size() > kDevShm.size() && shm_name.substr(0, kDevShm.size()) == kDevShm) {
        return std::string(shm_name);
    }
    if (shm_name.front() == '/') {
        if (shm_name.size() == 1u) return {};
        // Absolute path under /dev/shm (e.g. "/megaslot_pro7.shm") -> "/dev/shm/megaslot_pro7.shm".
        if (shm_name.find('/', 1u) == std::string_view::npos) {
            return std::string("/dev/shm") + std::string(shm_name);
        }
        return {};
    }
    if (shm_name.find('/') != std::string_view::npos) {
        return {};
    }
    return std::string(kDevShm) + std::string(shm_name);
}

inline uint32_t clamp_timeout_ms(uint32_t ms) noexcept {
    return std::clamp(ms, kMinTimeoutMs, kMaxTimeoutMs);
}

inline uint32_t clamp_append_timeout_ms(uint32_t ms) noexcept {
    return std::clamp(ms, kMinAppendTimeoutMs, kMaxAppendTimeoutMs);
}

// Per-slot query descriptor for batched multi-slot remote DSA RPC (DsaDecodeBatchSlots).
struct BatchSlotQuery {
    uint32_t     slot_id        = 0u;
    uint32_t     max_pos        = 0u;
    uint32_t     hot_prefix_end = 0u;
    uint32_t     topk           = hf::pro7_sidecar::kDefaultTopK;
    const float* query_f32      = nullptr; // [16, 256]
    const float* query_idx_f32  = nullptr; // [4, 128] (optional)
    const float* weights_f32    = nullptr; // [4]
    float*       out_o_f32      = nullptr; // [16, 256]
    float*       out_lse_f32    = nullptr; // [16]
};

// ---------------------------------------------------------------------------
// Pure C++20 RAII Fail-Closed IPC Client for megaslot-pro7-sidecar
// ---------------------------------------------------------------------------
class Pro7IpcClient {
public:
    Pro7IpcClient() noexcept = default;
    Pro7IpcClient(const Pro7IpcClient&) = delete;
    Pro7IpcClient& operator=(const Pro7IpcClient&) = delete;
    ~Pro7IpcClient() noexcept { disconnect(false); }

    bool connect(
        std::string_view shm_name,
        uint32_t timeout_ms = kDefaultTimeoutMs,
        uint32_t append_timeout_ms = kDefaultAppendTimeoutMs) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        return connect_locked(shm_name, timeout_ms, append_timeout_ms);
    }

    // Wave-108-A live P0 fix: safe auto-reconnect after transient timeout / sidecar restart
    // instead of permanent disconnect(false) for the rest of server lifetime.
    bool try_reconnect() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (connected_.load(std::memory_order_acquire) && check_alive_locked()) {
            return true;
        }
        if (last_shm_name_.empty()) {
            return false;
        }
        const uint32_t want_slots = configured_num_slots_;
        const std::string shm_copy = last_shm_name_;
        if (!connect_locked(shm_copy, timeout_ms_, append_timeout_ms_)) {
            return false;
        }
        if (want_slots > 1u && supports_multi_slot_locked()) {
            if (!configure_slots_locked(want_slots)) {
                disconnect_locked(false);
                return false;
            }
        }
        reconnect_count_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool configure_slots(uint32_t num_slots) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return configure_slots_locked(num_slots);
    }

    void disconnect(bool send_shutdown = false) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        disconnect_locked(send_shutdown);
    }

    // Stream spilled EDEN-K4V2 KV (240 B payload, stride 240 or 256 B) + IdxK (72 B) rows
    // into Pro VII's 16 GiB HBM2 (<= slot_stride()). Automatically chunks into <= 4096-row RPCs
    // using the dedicated bulk append_timeout_ms_ so 65K+ spills never trip decode timeout.
    bool append_kv_rows(
        uint32_t       layer,
        uint32_t       start_pos,
        uint32_t       count,
        const uint8_t* kv_k4v2_bytes,
        const uint8_t* idx_k_bytes,
        size_t         kv_row_stride = hf::pro7_sidecar::kK4V2RowBytes) noexcept
    {
        return append_kv_rows_slot(0u, layer, start_pos, count, kv_k4v2_bytes, idx_k_bytes, kv_row_stride);
    }

    bool append_kv_rows_slot(
        uint32_t       slot_id,
        uint32_t       layer,
        uint32_t       start_pos,
        uint32_t       count,
        const uint8_t* kv_k4v2_bytes,
        const uint8_t* idx_k_bytes,
        size_t         kv_row_stride = hf::pro7_sidecar::kK4V2RowBytes) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots ||
            layer >= hf::pro7_sidecar::kDsaLayers ||
            count == 0u ||
            !kv_k4v2_bytes || !idx_k_bytes ||
            kv_row_stride < hf::pro7_sidecar::kK4V2RowBytes ||
            static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(count) > stride) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        // W118-A: fold a deferred truncate into this overwriting append (no-op when lazy is OFF).
        uint32_t lazy_fold_end = 0u;
        if (!lazy_prepare_append_locked(slot_id, layer, start_pos, count, start_pos, lazy_fold_end)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        uint32_t off = 0u;
        while (off < count) {
            const uint32_t adaptive_cap = w154c_pacing_.any_enabled()
                ? std::min<uint32_t>(kMaxAppendChunkTokens,
                                     std::max<uint32_t>(1u, w154c_pacing_.adaptive_chunk_tokens()))
                : kMaxAppendChunkTokens;
            if (adaptive_cap < kMaxAppendChunkTokens) {
                w154c_pacing_.note_capped_chunk();
            }
            const uint32_t n_tok = std::min<uint32_t>(count - off, adaptive_cap);
            const uint64_t payload_bytes =
                hf::pro7_sidecar::append_payload_bytes(n_tok, 0u, dual_k8v8_);
            if (payload_bytes > hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            const uint64_t slot_off = alloc_append_slot_locked();
            uint8_t* pay = append_slab_ + slot_off;
            hf::pro7_sidecar::AppendChunkHdr hdr{};
            hdr.n_tok = n_tok;
            hdr.n_skv = 0u;
            std::memcpy(pay, &hdr, sizeof(hdr));

            const uint64_t k4v2_sz =
                hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 64ull);
            const uint64_t idx_sz =
                hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 64ull);
            const uint64_t pin_sz =
                hf::pro7_sidecar::align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);

            uint8_t* dst_kv = pay + sizeof(hdr);
            uint8_t* dst_idx = dst_kv + k4v2_sz;
            uint8_t* dst_pin = dst_idx + idx_sz;

            const uint8_t* src_kv = kv_k4v2_bytes + static_cast<size_t>(off) * kv_row_stride;
            if (kv_row_stride == hf::pro7_sidecar::kK4V2RowBytes) {
                std::memcpy(dst_kv, src_kv, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kK4V2RowBytes);
            } else if (kv_row_stride == 256) {
                pack_kv256(dst_kv, src_kv, n_tok);
            } else {
                for (uint32_t i = 0; i < n_tok; ++i) {
                    std::memcpy(dst_kv + static_cast<size_t>(i) * hf::pro7_sidecar::kK4V2RowBytes,
                                src_kv + static_cast<size_t>(i) * kv_row_stride,
                                hf::pro7_sidecar::kK4V2RowBytes);
                }
            }
            if (k4v2_sz > uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes) {
                std::memset(dst_kv + uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 0,
                            static_cast<size_t>(k4v2_sz - uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes));
            }

            const uint8_t* src_idx = idx_k_bytes + static_cast<size_t>(off) * hf::pro7_sidecar::kIdxI4RowBytes;
            std::memcpy(dst_idx, src_idx, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kIdxI4RowBytes);
            if (idx_sz > uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes) {
                std::memset(dst_idx + uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 0,
                            static_cast<size_t>(idx_sz - uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes));
            }
            std::memset(dst_pin, 0, static_cast<size_t>(pin_sz));

            hf::pro7_sidecar::Pro7CmdDesc cmd{};
            cmd.seq = next_seq_++;
            cmd.payload_offset = slot_off;
            cmd.payload_bytes = static_cast<uint32_t>(payload_bytes);
            cmd.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
            cmd.step = ++step_counter_;
            cmd.n_tokens = n_tok;
            cmd.past_len = start_pos + off;
            cmd.flags = (dual_k8v8_ ? hf::pro7_sidecar::kPro7FlagDualK8v8 : 0u) |
                        (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
            cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk);
            cmd.aux = 0u;
            cmd.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(cmd);

            hf::pro7_sidecar::Pro7RspDesc rsp{};
            if (!send_and_wait_locked(cmd, rsp, RttBucket::Append, append_timeout_ms_)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
                record_rpc_error_locked(cmd.opcode, rsp.status, false);
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            append_tokens_.fetch_add(n_tok, std::memory_order_relaxed);
            const uint32_t end_pos = start_pos + off + n_tok;
            auto& slp = slot_layer_past_len_[slot_id][layer];
            if (end_pos > slp) slp = end_pos;
            if (slot_id == 0u && end_pos > layer_past_len_[layer]) {
                layer_past_len_[layer] = end_pos;
            }
            update_remote_tokens_locked();
            lazy_commit_fold_locked(slot_id, layer, end_pos, lazy_fold_end);
            off += n_tok;
        }
        return true;
    }

    // Dispatch remote HBM2 DSA scoring + sparse attention over [hot_prefix_end .. max_pos)
    // and unpack exact (O_remote[M, 16, 256], lse_remote[M, 16]) in FP32.
    // Trailing out_stash_gen receives the stashed top-K generation when kPro7FlagStashTopk is set.
    bool attend_remote_dsa(
        uint32_t     layer,
        uint32_t     M,
        const float* query_f32,
        const float* weights_f32,
        uint32_t     max_pos,
        float*       out_o_f32,
        float*       out_lse_f32,
        const float* query_idx_f32 = nullptr,
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     hot_prefix_end = 0u,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64,
        int32_t      cycle_mask_lo = -1,
        int32_t      cycle_mask_hi = -1,
        uint32_t*    out_stash_gen = nullptr) noexcept
    {
        return attend_remote_dsa_slot(
            0u, layer, M, query_f32, weights_f32, max_pos, out_o_f32, out_lse_f32,
            query_idx_f32, topk, hot_prefix_end, flags, cycle_mask_lo, cycle_mask_hi, out_stash_gen);
    }

    bool attend_remote_dsa_slot(
        uint32_t     slot_id,
        uint32_t     layer,
        uint32_t     M,
        const float* query_f32,
        const float* weights_f32,
        uint32_t     max_pos,
        float*       out_o_f32,
        float*       out_lse_f32,
        const float* query_idx_f32 = nullptr,
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     hot_prefix_end = 0u,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64,
        int32_t      cycle_mask_lo = -1,
        int32_t      cycle_mask_hi = -1,
        uint32_t*    out_stash_gen = nullptr) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (out_stash_gen) *out_stash_gen = 0u;
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots ||
            layer >= hf::pro7_sidecar::kDsaLayers ||
            M == 0u || M > hf::pro7_sidecar::kMaxDecodeM ||
            !query_f32 || !weights_f32 || !out_o_f32 || !out_lse_f32 ||
            max_pos > stride || hot_prefix_end > max_pos ||
            ((flags & hf::pro7_sidecar::kPro7FlagCausal) &&
             (max_pos < M || hot_prefix_end > max_pos - M)) ||
            topk == 0u || topk > hf::pro7_sidecar::kMaxTopK) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if ((flags & hf::pro7_sidecar::kPro7FlagStashTopk) != 0u && !supports_rolm_r2_locked()) {
            flags &= ~hf::pro7_sidecar::kPro7FlagStashTopk;
        }

        // Preserve SA-HCB cycle-span mask strictly: fail closed whenever an armed mask
        // overlaps [hot_prefix_end, max_pos).
        if (cycle_mask_lo >= 0 && cycle_mask_hi > cycle_mask_lo) {
            const uint64_t m_lo = static_cast<uint64_t>(cycle_mask_lo);
            const uint64_t m_hi = static_cast<uint64_t>(cycle_mask_hi);
            if (m_lo < static_cast<uint64_t>(max_pos) && m_hi > static_cast<uint64_t>(hot_prefix_end)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        const size_t q_attn_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        const size_t lse_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads;
        if (max_pos <= hot_prefix_end) {
            std::fill_n(out_o_f32, q_attn_elems, 0.0f);
            std::fill_n(out_lse_f32, lse_elems, -std::numeric_limits<float>::infinity());
            return true;
        }

        const uint64_t req_bytes = hf::pro7_sidecar::decode_req_bytes(M);
        const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        // W118-A: a non-overwriting read flushes a still-pending lazy truncate first.
        if (!lazy_prepare_read_locked(slot_id, layer, max_pos, false)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* req_ptr = qo_slab_ + qo_off;
        uint8_t* dst_qa = req_ptr;
        uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(M);
        uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(M);

        f32_to_fp16_bulk(dst_qa, query_f32, q_attn_elems);

        const size_t q_idx_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        if (query_idx_f32) {
            f32_to_fp16_bulk(dst_qi, query_idx_f32, q_idx_elems);
        } else {
            std::memset(dst_qi, 0, q_idx_elems * sizeof(uint16_t));
        }
        std::memcpy(dst_wp, weights_f32, static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * sizeof(float));

        uint32_t eff_flags = (flags & ~hf::pro7_sidecar::kPro7FlagDualK8v8) |
                             (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
        if (hot_prefix_end > 0u) {
            eff_flags |= hf::pro7_sidecar::kPro7FlagHotPrefix;
        } else {
            eff_flags &= ~hf::pro7_sidecar::kPro7FlagHotPrefix;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = M;
        cmd.past_len = (eff_flags & hf::pro7_sidecar::kPro7FlagCausal) ? max_pos - M : max_pos;
        cmd.flags = eff_flags;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep);
        cmd.topk = static_cast<uint16_t>(topk);
        cmd.aux = hot_prefix_end;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Decode, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
            rsp.payload_offset != qo_off) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        lazy_note_stash_refresh_locked(slot_id, layer, eff_flags);
        if (out_stash_gen && (eff_flags & hf::pro7_sidecar::kPro7FlagStashTopk) != 0u) {
            *out_stash_gen = static_cast<uint32_t>(rsp.reserved & 0xFFFFFFFFull);
        }
        return unpack_qo_response_locked(qo_off, M, out_o_f32, out_lse_f32);
    }

    // Wave-110B: Pipelined AppendKvChunk + DsaDecodeStep (2-in-flight FIFO on the 64-deep SPSC ring).
    // Eliminates 1 full OCuLink host-side round-trip per DSA layer (~199 us x 8 = -1.6 ms/round) while
    // preserving exact FIFO execution order on Pro VII, clean ring drain on append error, exact
    // out_append_ok visibility, and unpolluted append_rtt_us / decode_rtt_us accounting.
    bool append_and_attend_remote_dsa(
        uint32_t       layer,
        uint32_t       append_start_pos,
        uint32_t       append_count,
        const uint8_t* kv_k4v2_bytes,
        const uint8_t* idx_k_bytes,
        size_t         kv_row_stride,
        uint32_t       M,
        const float*   query_f32,
        const float*   weights_f32,
        uint32_t       max_pos,
        float*         out_o_f32,
        float*         out_lse_f32,
        const float*   query_idx_f32 = nullptr,
        uint32_t       topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t       hot_prefix_end = 0u,
        uint32_t       flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64,
        int32_t        cycle_mask_lo = -1,
        int32_t        cycle_mask_hi = -1,
        uint32_t*      out_stash_gen = nullptr,
        bool*          out_append_ok = nullptr) noexcept
    {
        return append_and_attend_remote_dsa_slot(
            0u, layer, append_start_pos, append_count, kv_k4v2_bytes, idx_k_bytes, kv_row_stride,
            M, query_f32, weights_f32, max_pos, out_o_f32, out_lse_f32, query_idx_f32,
            topk, hot_prefix_end, flags, cycle_mask_lo, cycle_mask_hi, out_stash_gen, out_append_ok);
    }

    bool append_and_attend_remote_dsa_slot(
        uint32_t       slot_id,
        uint32_t       layer,
        uint32_t       append_start_pos,
        uint32_t       append_count,
        const uint8_t* kv_k4v2_bytes,
        const uint8_t* idx_k_bytes,
        size_t         kv_row_stride,
        uint32_t       M,
        const float*   query_f32,
        const float*   weights_f32,
        uint32_t       max_pos,
        float*         out_o_f32,
        float*         out_lse_f32,
        const float*   query_idx_f32 = nullptr,
        uint32_t       topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t       hot_prefix_end = 0u,
        uint32_t       flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64,
        int32_t        cycle_mask_lo = -1,
        int32_t        cycle_mask_hi = -1,
        uint32_t*      out_stash_gen = nullptr,
        bool*          out_append_ok = nullptr) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (out_stash_gen) *out_stash_gen = 0u;
        if (out_append_ok) *out_append_ok = false;
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots ||
            layer >= hf::pro7_sidecar::kDsaLayers ||
            append_count == 0u ||
            !kv_k4v2_bytes || !idx_k_bytes ||
            kv_row_stride < hf::pro7_sidecar::kK4V2RowBytes ||
            static_cast<uint64_t>(append_start_pos) + static_cast<uint64_t>(append_count) > stride ||
            M == 0u || M > hf::pro7_sidecar::kMaxDecodeM ||
            !query_f32 || !weights_f32 || !out_o_f32 || !out_lse_f32 ||
            max_pos > stride || hot_prefix_end > max_pos ||
            ((flags & hf::pro7_sidecar::kPro7FlagCausal) &&
             (max_pos < M || hot_prefix_end > max_pos - M)) ||
            topk == 0u || topk > hf::pro7_sidecar::kMaxTopK) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if ((flags & hf::pro7_sidecar::kPro7FlagStashTopk) != 0u && !supports_rolm_r2_locked()) {
            flags &= ~hf::pro7_sidecar::kPro7FlagStashTopk;
        }

        // Preserve SA-HCB cycle-span mask strictly BEFORE pushing any command.
        if (cycle_mask_lo >= 0 && cycle_mask_hi > cycle_mask_lo) {
            const uint64_t m_lo = static_cast<uint64_t>(cycle_mask_lo);
            const uint64_t m_hi = static_cast<uint64_t>(cycle_mask_hi);
            if (m_lo < static_cast<uint64_t>(max_pos) && m_hi > static_cast<uint64_t>(hot_prefix_end)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        const uint64_t req_bytes = hf::pro7_sidecar::decode_req_bytes(M);
        const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        // W118-A: fold a deferred truncate into the pipelined append; flush first only if the
        // append is non-contiguous or the paired read could observe diverged sidecar state.
        uint32_t lazy_fold_end = 0u;
        if (!lazy_prepare_append_locked(slot_id, layer, append_start_pos, append_count,
                                        max_pos, lazy_fold_end)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        auto record_append_committed = [&](uint32_t chunk_start, uint32_t chunk_tok) noexcept {
            append_tokens_.fetch_add(chunk_tok, std::memory_order_relaxed);
            const uint32_t end_pos = chunk_start + chunk_tok;
            auto& slp = slot_layer_past_len_[slot_id][layer];
            if (end_pos > slp) slp = end_pos;
            if (slot_id == 0u && end_pos > layer_past_len_[layer]) {
                layer_past_len_[layer] = end_pos;
            }
            update_remote_tokens_locked();
            lazy_commit_fold_locked(slot_id, layer, end_pos, lazy_fold_end);
        };

        // If empty remote partition (max_pos <= hot_prefix_end), only append synchronously.
        if (max_pos <= hot_prefix_end) {
            uint32_t off = 0u;
            while (off < append_count) {
                const uint32_t n_tok = std::min<uint32_t>(append_count - off, kMaxAppendChunkTokens);
                hf::pro7_sidecar::Pro7CmdDesc cmd_app{};
                if (!stage_append_chunk_locked(
                        slot_id, layer, append_start_pos + off, n_tok,
                        kv_k4v2_bytes + static_cast<size_t>(off) * kv_row_stride,
                        idx_k_bytes + static_cast<size_t>(off) * hf::pro7_sidecar::kIdxI4RowBytes,
                        kv_row_stride, use_multi, cmd_app)) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                hf::pro7_sidecar::Pro7RspDesc rsp_app{};
                if (!send_and_wait_locked(cmd_app, rsp_app, RttBucket::Append, append_timeout_ms_)) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (rsp_app.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
                    record_rpc_error_locked(cmd_app.opcode, rsp_app.status, false);
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                record_append_committed(append_start_pos + off, n_tok);
                off += n_tok;
            }
            if (out_append_ok) *out_append_ok = true;
            const size_t q_attn_elems =
                static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
            const size_t lse_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads;
            std::fill_n(out_o_f32, q_attn_elems, 0.0f);
            std::fill_n(out_lse_f32, lse_elems, -std::numeric_limits<float>::infinity());
            return true;
        }

        // Flush any bulk prefix chunks (> kMaxAppendChunkTokens) synchronously, then pipeline
        // the final <= kMaxAppendChunkTokens chunk back-to-back with DsaDecodeStep!
        uint32_t off = 0u;
        while (append_count - off > kMaxAppendChunkTokens) {
            const uint32_t n_tok = kMaxAppendChunkTokens;
            hf::pro7_sidecar::Pro7CmdDesc cmd_app{};
            if (!stage_append_chunk_locked(
                    slot_id, layer, append_start_pos + off, n_tok,
                    kv_k4v2_bytes + static_cast<size_t>(off) * kv_row_stride,
                    idx_k_bytes + static_cast<size_t>(off) * hf::pro7_sidecar::kIdxI4RowBytes,
                    kv_row_stride, use_multi, cmd_app)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            hf::pro7_sidecar::Pro7RspDesc rsp_app{};
            if (!send_and_wait_locked(cmd_app, rsp_app, RttBucket::Append, append_timeout_ms_)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (rsp_app.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
                record_rpc_error_locked(cmd_app.opcode, rsp_app.status, false);
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            record_append_committed(append_start_pos + off, n_tok);
            off += n_tok;
        }

        // Stage the final AppendKvChunk payload + descriptor.
        const uint32_t tail_tok = append_count - off;
        hf::pro7_sidecar::Pro7CmdDesc cmd_app{};
        if (!stage_append_chunk_locked(
                slot_id, layer, append_start_pos + off, tail_tok,
                kv_k4v2_bytes + static_cast<size_t>(off) * kv_row_stride,
                idx_k_bytes + static_cast<size_t>(off) * hf::pro7_sidecar::kIdxI4RowBytes,
                kv_row_stride, use_multi, cmd_app)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        // Stage the DsaDecodeStep payload + descriptor into a disjoint qo_slab slot.
        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* req_ptr = qo_slab_ + qo_off;
        uint8_t* dst_qa = req_ptr;
        uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(M);
        uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(M);

        const size_t q_attn_elems =
            static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        f32_to_fp16_bulk(dst_qa, query_f32, q_attn_elems);

        const size_t q_idx_elems =
            static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        if (query_idx_f32) {
            f32_to_fp16_bulk(dst_qi, query_idx_f32, q_idx_elems);
        } else {
            std::memset(dst_qi, 0, q_idx_elems * sizeof(uint16_t));
        }
        std::memcpy(dst_wp, weights_f32, static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * sizeof(float));

        uint32_t eff_flags = (flags & ~hf::pro7_sidecar::kPro7FlagDualK8v8) |
                             (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
        if (hot_prefix_end > 0u) {
            eff_flags |= hf::pro7_sidecar::kPro7FlagHotPrefix;
        } else {
            eff_flags &= ~hf::pro7_sidecar::kPro7FlagHotPrefix;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd_dec{};
        cmd_dec.seq = next_seq_++;
        cmd_dec.payload_offset = qo_off;
        cmd_dec.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd_dec.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
        cmd_dec.step = ++step_counter_;
        cmd_dec.n_tokens = M;
        cmd_dec.past_len = (eff_flags & hf::pro7_sidecar::kPro7FlagCausal) ? max_pos - M : max_pos;
        cmd_dec.flags = eff_flags;
        cmd_dec.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep);
        cmd_dec.topk = static_cast<uint16_t>(topk);
        cmd_dec.aux = hot_prefix_end;
        cmd_dec.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd_dec);

        hf::pro7_sidecar::Pro7RspDesc rsp_app{};
        hf::pro7_sidecar::Pro7RspDesc rsp_dec{};
        bool got_rsp_app = false;
        bool got_rsp_dec = false;
        const bool pair_ok = send_pipelined_pair_locked(
            cmd_app, rsp_app, RttBucket::Append, append_timeout_ms_,
            cmd_dec, rsp_dec, RttBucket::Decode, timeout_ms_,
            got_rsp_app, got_rsp_dec);
        if (got_rsp_app && rsp_app.status == static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            record_append_committed(append_start_pos + off, tail_tok);
            if (out_append_ok) *out_append_ok = true;
        }
        if (!pair_ok) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp_app.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            record_rpc_error_locked(cmd_app.opcode, rsp_app.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp_dec.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp_dec.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
            rsp_dec.payload_offset != qo_off) {
            record_rpc_error_locked(cmd_dec.opcode, rsp_dec.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        lazy_note_stash_refresh_locked(slot_id, layer, eff_flags);
        if (out_stash_gen && (eff_flags & hf::pro7_sidecar::kPro7FlagStashTopk) != 0u) {
            *out_stash_gen = static_cast<uint32_t>(rsp_dec.reserved & 0xFFFFFFFFull);
        }
        return unpack_qo_response_locked(qo_off, M, out_o_f32, out_lse_f32);
    }

    // Breakthrough 1: Single-RPC batched multi-slot remote DSA across 1..4 disjoint slots!
    // Packs all active spilled slots into ONE OCuLink round-trip (DsaDecodeBatchSlots).
    bool attend_remote_dsa_batch_slots(
        uint32_t              layer,
        const BatchSlotQuery* queries,
        uint32_t              n_queries,
        uint32_t              flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (layer >= hf::pro7_sidecar::kDsaLayers || !queries ||
            n_queries == 0u || n_queries > hf::pro7_sidecar::kMaxPro7Slots || n_queries > n_slots) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t i = 0u; i < n_queries; ++i) {
            const auto& q = queries[i];
            if (q.slot_id >= n_slots || q.max_pos > stride || q.hot_prefix_end > q.max_pos ||
                q.topk == 0u || q.topk > hf::pro7_sidecar::kMaxTopK ||
                !q.query_f32 || !q.weights_f32 || !q.out_o_f32 || !q.out_lse_f32) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t req_bytes = hf::pro7_sidecar::batch_slots_req_bytes(n_queries);
        const uint64_t rsp_bytes = hf::pro7_sidecar::batch_slots_rsp_bytes(n_queries);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t i = 0u; i < n_queries; ++i) {  // W118-A: per-slot read flush (no-op when OFF)
            if (!lazy_prepare_read_locked(queries[i].slot_id, layer, queries[i].max_pos, false)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* req_ptr = qo_slab_ + qo_off;
        hf::pro7_sidecar::Pro7BatchSlotsHdr bhdr{};
        bhdr.n_slots = n_queries;
        for (uint32_t i = 0u; i < n_queries; ++i) {
            bhdr.entries[i].slot_id = queries[i].slot_id;
            bhdr.entries[i].past_len = queries[i].max_pos;
            bhdr.entries[i].hot_prefix_end = queries[i].hot_prefix_end;
            bhdr.entries[i].topk = queries[i].topk;
        }
        std::memcpy(req_ptr, &bhdr, sizeof(bhdr));

        uint8_t* payload = req_ptr + sizeof(bhdr);
        uint8_t* dst_qa = payload;
        uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(n_queries);
        uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(n_queries);

        constexpr size_t kQRow = hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        constexpr size_t kIdxRow = hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        constexpr size_t kWRow = hf::pro7_sidecar::kIdxHeads;
        for (uint32_t qi = 0u; qi < n_queries; ++qi) {
            const auto& q = queries[qi];
            f32_to_fp16_bulk(dst_qa + qi * kQRow * sizeof(uint16_t), q.query_f32, kQRow);
            if (q.query_idx_f32) {
                f32_to_fp16_bulk(dst_qi + qi * kIdxRow * sizeof(uint16_t), q.query_idx_f32, kIdxRow);
            } else {
                std::memset(dst_qi + qi * kIdxRow * sizeof(uint16_t), 0, kIdxRow * sizeof(uint16_t));
            }
            std::memcpy(dst_wp + qi * kWRow * sizeof(float), q.weights_f32, kWRow * sizeof(float));
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = n_queries;
        cmd.past_len = 0u;
        cmd.flags = (flags & ~(hf::pro7_sidecar::kPro7FlagDualK8v8 | hf::pro7_sidecar::kPro7FlagCausal)) |
                    hf::pro7_sidecar::kPro7FlagMultiSlot;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeBatchSlots);
        cmd.topk = static_cast<uint16_t>(queries[0].topk);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
            rsp.payload_offset != qo_off) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        // Validate ALL rows before mutating any caller output buffer (fail-closed atomicity).
        const uint8_t* rsp_ptr = qo_slab_ + qo_off;
        const uint8_t* src_o = rsp_ptr;
        const uint8_t* src_lse = rsp_ptr + hf::pro7_sidecar::decode_attn_out_bytes(n_queries);
        std::array<float, hf::pro7_sidecar::kMaxPro7Slots * hf::pro7_sidecar::kQHeads> tmp_lse{};
        for (size_t i = 0; i < static_cast<size_t>(n_queries) * hf::pro7_sidecar::kQHeads; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src_lse + i * sizeof(float), sizeof(float));
            if (std::isnan(v) || (!std::isfinite(v) && v > 0.0f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            tmp_lse[i] = is_empty_lse(v) ? -std::numeric_limits<float>::infinity() : v;
        }
        std::array<float, hf::pro7_sidecar::kMaxPro7Slots * kQRow> tmp_o{};
        if (!fp16_to_f32_bulk_checked(tmp_o.data(), src_o, static_cast<size_t>(n_queries) * kQRow)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t qi = 0u; qi < n_queries; ++qi) {
            lazy_note_stash_refresh_locked(queries[qi].slot_id, layer, cmd.flags);
            std::memcpy(queries[qi].out_o_f32, tmp_o.data() + qi * kQRow, kQRow * sizeof(float));
            std::memcpy(queries[qi].out_lse_f32,
                        tmp_lse.data() + qi * hf::pro7_sidecar::kQHeads,
                        hf::pro7_sidecar::kQHeads * sizeof(float));
        }
        batch_slot_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Breakthrough 2: Long-Context Prefill NoPE-DSA Offload (sub_m=8 tiled DsaPrefillChunk).
    // Offloads top-2048 indexer scan + sparse MQA over spilled history [hot_prefix_end .. past_len + M).
    bool attend_remote_prefill_chunk(
        uint32_t     slot_id,
        uint32_t     layer,
        uint32_t     M,
        uint32_t     past_len,
        const float* query_f32,      // [M, 16, 256]
        const float* query_idx_f32,  // [M, 4, 128]
        const float* weights_f32,    // [M, 4]
        float*       out_o_f32,      // [M, 16, 256]
        float*       out_lse_f32,    // [M, 16]
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     hot_prefix_end = 0u,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !supports_prefill_offload_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots || layer >= hf::pro7_sidecar::kDsaLayers ||
            M == 0u || !query_f32 || !query_idx_f32 || !weights_f32 || !out_o_f32 || !out_lse_f32 ||
            topk == 0u || topk > hf::pro7_sidecar::kMaxTopK ||
            hot_prefix_end > past_len ||
            static_cast<uint64_t>(past_len) + static_cast<uint64_t>(M) > stride) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        constexpr uint32_t kTileM = hf::pro7_sidecar::kMaxDecodeM; // 12 rows per RPC (110,784 B <= 140 KiB slot)
        constexpr size_t kQRow = hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        constexpr size_t kIdxRow = hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        constexpr size_t kWRow = hf::pro7_sidecar::kIdxHeads;
        constexpr size_t kLseRow = hf::pro7_sidecar::kQHeads;

        uint32_t eff_flags = (flags & ~hf::pro7_sidecar::kPro7FlagDualK8v8) |
                             hf::pro7_sidecar::kPro7FlagCausal |
                             hf::pro7_sidecar::kPro7FlagPrefillOffload |
                             (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
        if (hot_prefix_end > 0u) eff_flags |= hf::pro7_sidecar::kPro7FlagHotPrefix;
        else eff_flags &= ~hf::pro7_sidecar::kPro7FlagHotPrefix;
        if (!lazy_prepare_read_locked(slot_id, layer, past_len + M, false)) {  // W118-A
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        for (uint32_t off = 0u; off < M; off += kTileM) {
            const uint32_t tm = std::min<uint32_t>(kTileM, M - off);
            const uint64_t req_bytes = hf::pro7_sidecar::decode_req_bytes(tm);
            const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(tm);
            const uint64_t qo_off = alloc_qo_slot_locked();
            uint8_t* req_ptr = qo_slab_ + qo_off;
            uint8_t* dst_qa = req_ptr;
            uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(tm);
            uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(tm);

            const float* src_qa = query_f32 + static_cast<size_t>(off) * kQRow;
            const float* src_qi = query_idx_f32 + static_cast<size_t>(off) * kIdxRow;
            const float* src_wp = weights_f32 + static_cast<size_t>(off) * kWRow;
            f32_to_fp16_bulk(dst_qa, src_qa, static_cast<size_t>(tm) * kQRow);
            f32_to_fp16_bulk(dst_qi, src_qi, static_cast<size_t>(tm) * kIdxRow);
            std::memcpy(dst_wp, src_wp, static_cast<size_t>(tm) * kWRow * sizeof(float));

            hf::pro7_sidecar::Pro7CmdDesc cmd{};
            cmd.seq = next_seq_++;
            cmd.payload_offset = qo_off;
            cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
            cmd.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
            cmd.step = ++step_counter_;
            cmd.n_tokens = tm;
            cmd.past_len = past_len + off;
            cmd.flags = eff_flags;
            cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaPrefillChunk);
            cmd.topk = static_cast<uint16_t>(topk);
            cmd.aux = hot_prefix_end;
            cmd.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(cmd);

            hf::pro7_sidecar::Pro7RspDesc rsp{};
            if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, append_timeout_ms_)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
                rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
                rsp.payload_offset != qo_off) {
                record_rpc_error_locked(cmd.opcode, rsp.status, false);
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (!unpack_qo_response_locked(
                    qo_off, tm,
                    out_o_f32 + static_cast<size_t>(off) * kQRow,
                    out_lse_f32 + static_cast<size_t>(off) * kLseRow)) {
                return false;
            }
        }
        lazy_note_stash_refresh_locked(slot_id, layer, eff_flags);
        prefill_offload_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Breakthrough 3a: ROLM V4 3x2 Pass-2 zero-indexer RPC (DsaDecodeRolmR2 = 9).
    // Transfers Q_attn ONLY (no q_idx / w_proj) and reuses Pass-1 stashed top-K on Pro VII HBM2!
    // Fails closed (returns false without disconnecting) on OverflowFallback (stash miss).
    bool attend_remote_dsa_rolm_r2(
        uint32_t     slot_id,
        uint32_t     layer,
        uint32_t     M,
        const float* query_f32,
        float*       out_o_f32,
        float*       out_lse_f32,
        uint32_t     expected_stash_gen = 0u,
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden) noexcept
    {
        return attend_remote_rolm_or_lend_impl(
            slot_id, layer, M, query_f32, out_o_f32, out_lse_f32,
            expected_stash_gen, topk, flags & ~hf::pro7_sidecar::kPro7FlagLendDonor);
    }

    // Breakthrough 3b: LEND-DSA-MTP single-layer donor qo=7 far-query fast-path (0 indexer scans!).
    // Reuses stashed donor top-K filtered strictly to tok < tok_base + far_end_excl (F_end).
    bool attend_remote_lend_donor_far(
        uint32_t     slot_id,
        uint32_t     donor_layer,
        uint32_t     M,
        const float* query_f32,
        uint32_t     far_end_excl,
        float*       out_o_f32,
        float*       out_lse_f32,
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden) noexcept
    {
        return attend_remote_rolm_or_lend_impl(
            slot_id, donor_layer, M, query_f32, out_o_f32, out_lse_f32,
            far_end_excl, topk, flags | hf::pro7_sidecar::kPro7FlagLendDonor);
    }

    bool reset_sequence() noexcept {
        return truncate_sequence(0u);
    }

    bool reset_slot(uint32_t slot_id) noexcept {
        return truncate_slot(slot_id, 0u);
    }

    // ---- Wave-118-A: Lazy / Piggybacked Truncate Folding (NEFON_PRO7_LAZY_TRUNCATE, default OFF) ----
    // OFF: every lazy hook below is a no-op and the wire traffic is bit-identical to 09312ee.
    // ON : truncate_*_lazy() only mirrors the clamp host-side and marks (slot, layer) dirty; the
    //      next contiguous AppendKvChunk overwrites from start_pos (fold, 0 RPC). Any read that
    //      could observe diverged sidecar state (pending partial Box64 block, stale top-K stash,
    //      stale tail beyond the frontier) first issues an eager-equivalent per-layer ResetSeq.
    //      Opcodes 0..18 unchanged; kShmAbiVer bumped to 2 in W143-D for kMaxDecodeM=12.
    void set_lazy_truncate(bool on) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        // Hooks key off lazy_dirty_count_, not the enable bit, so a failed/skipped flush here is
        // still flushed (or subsumed) by the next RPC that touches a dirty (slot, layer).
        if (!on && lazy_dirty_count_ != 0u && check_alive_locked()) {
            (void)lazy_flush_all_locked();
        }
        lazy_truncate_enabled_ = on;
        lazy_enabled_pub_.store(on, std::memory_order_relaxed);
    }
    bool lazy_truncate_enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return lazy_truncate_enabled_;
    }
    uint32_t lazy_dirty_layers() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return lazy_dirty_count_;
    }
    // Test/diagnostic accessor: bit0 = pending, bit1 = stale stash, bit2 = stale tail.
    uint8_t lazy_state_bits(uint32_t slot_id, uint32_t layer) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= hf::pro7_sidecar::kMaxPro7Slots || layer >= hf::pro7_sidecar::kDsaLayers) return 0u;
        return lazy_bits_[slot_id][layer];
    }
    // Flush every dirty (slot, layer) now (eager-equivalent). Used on disable and by tests.
    bool flush_lazy_truncates() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (lazy_dirty_count_ == 0u) return true;
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return lazy_flush_all_locked();
    }

    bool truncate_sequence_lazy(uint32_t new_pos) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (lazy_truncate_enabled_ && new_pos > 0u) {
                if (!check_alive_locked()) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
                const uint64_t cap = (n_slots > 1u)
                    ? slot_stride_.load(std::memory_order_relaxed)
                    : max_tokens_.load(std::memory_order_relaxed);
                const uint32_t clamped = (new_pos <= cap) ? new_pos : static_cast<uint32_t>(cap);
                if (clamped > 0u) {
                    for (uint32_t s = 0u; s < n_slots && s < hf::pro7_sidecar::kMaxPro7Slots; ++s) {
                        lazy_defer_slot_locked(s, clamped);
                    }
                    for (uint32_t& lp : layer_past_len_) lp = std::min(lp, clamped);
                    update_remote_tokens_locked();
                    lazy_deferred_.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        return truncate_sequence(new_pos);
    }

    bool truncate_slot_lazy(uint32_t slot_id, uint32_t new_pos) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (lazy_truncate_enabled_ && new_pos > 0u) {
                if (!check_alive_locked()) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
                const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
                const bool use_multi = (n_slots > 1u || slot_id > 0u);
                if (slot_id >= n_slots || (use_multi && !supports_multi_slot_locked())) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t clamped = (new_pos <= stride) ? new_pos : static_cast<uint32_t>(stride);
                if (clamped > 0u) {
                    lazy_defer_slot_locked(slot_id, clamped);
                    if (slot_id == 0u) {
                        for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) {
                            layer_past_len_[l] = slot_layer_past_len_[0][l];
                        }
                    }
                    update_remote_tokens_locked();
                    lazy_deferred_.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        return truncate_slot(slot_id, new_pos);
    }

    bool truncate_sequence(uint32_t new_pos) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t cap = (num_slots_.load(std::memory_order_relaxed) > 1u)
            ? slot_stride_.load(std::memory_order_relaxed)
            : max_tokens_.load(std::memory_order_relaxed);
        const uint32_t clamped = (new_pos <= cap) ? new_pos : static_cast<uint32_t>(cap);
        // W118-A: an eager kLayerAll truncate subsumes pendings at/below the frontier; any
        // pending whose frontier is below clamped is flushed first (exact eager ordering).
        if (!lazy_prepare_eager_reset_locked(hf::pro7_sidecar::kSlotAll, clamped)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = 0u;
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = 0u;
        cmd.past_len = clamped;
        cmd.flags = 0u;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::ResetSeq);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Control, append_timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t& lp : layer_past_len_) {
            lp = (clamped == 0u) ? 0u : std::min(lp, clamped);
        }
        for (auto& sl : slot_layer_past_len_) {
            for (uint32_t& lp : sl) {
                lp = (clamped == 0u) ? 0u : std::min(lp, clamped);
            }
        }
        lazy_commit_eager_reset_locked(hf::pro7_sidecar::kSlotAll);
        update_remote_tokens_locked();
        return true;
    }

    bool truncate_slot(uint32_t slot_id, uint32_t new_pos) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t clamped = (new_pos <= stride) ? new_pos : static_cast<uint32_t>(stride);
        if (!lazy_prepare_eager_reset_locked(slot_id, clamped)) {  // W118-A (no-op when OFF)
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = 0u;
        cmd.layer = use_multi
            ? hf::pro7_sidecar::pack_layer_slot(hf::pro7_sidecar::kLayerAll, slot_id)
            : hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = 0u;
        cmd.past_len = clamped;
        cmd.flags = use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::ResetSeq);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Control, append_timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) {
            auto& slp = slot_layer_past_len_[slot_id][l];
            slp = (clamped == 0u) ? 0u : std::min(slp, clamped);
            if (slot_id == 0u) layer_past_len_[l] = slp;
        }
        lazy_commit_eager_reset_locked(slot_id);
        update_remote_tokens_locked();
        return true;
    }

    // Validate the joined engine frontier against acknowledged IPC chunks.
    bool solo_prefix_ready(const std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>& rows) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return check_alive_locked() && rows == slot_layer_past_len_[0] &&
               rows == layer_past_len_ && lazy_dirty_count_ == 0;
    }

    bool connected() const noexcept { return connected_.load(std::memory_order_acquire); }
    uint64_t max_tokens() const noexcept { return max_tokens_.load(std::memory_order_relaxed); }
    uint32_t k_pro() const noexcept { return k_pro_.load(std::memory_order_relaxed); }
    bool dual_k8v8() const noexcept { return dual_k8v8_; }
    uint32_t timeout_ms() const noexcept { return timeout_ms_; }
    uint32_t append_timeout_ms() const noexcept { return append_timeout_ms_; }
    uint32_t num_slots() const noexcept { return num_slots_.load(std::memory_order_relaxed); }
    uint64_t slot_stride() const noexcept { return slot_stride_.load(std::memory_order_relaxed); }
    bool supports_multi_slot() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapMultiSlot) != 0u;
    }
    bool supports_rolm_r2() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapRolmR2) != 0u;
    }
    bool supports_prefill_offload() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapPrefillOffload) != 0u;
    }
    bool supports_shadow_head() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapShadowHead) != 0u;
    }
    bool supports_fou_b4() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapFouB4) != 0u;
    }
    bool supports_livemem() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapLiveMem) != 0u;
    }
    bool supports_repo_slab_5l() const noexcept {
        return connected() && supports_repo_slab_5l_locked();
    }

    // Wave-152-B: sidecar advertises kPro7CapDiffCacheKv (Op 20). Pure cap read; the RPC itself is fail-closed.
    bool supports_diffcache_kv() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapDiffCacheKv) != 0u;
    }
    // Wave-152-B: lock-free snapshot of the Op 20 client-side stats.
    w152b::Pro7DiffCacheClientStatsSnapshot diffcache_stats() const noexcept {
        w152b::Pro7DiffCacheClientStatsSnapshot s{};
        s.calls = diffcache_calls_.load(std::memory_order_relaxed);
        s.tokens_refreshed = diffcache_tokens_refreshed_.load(std::memory_order_relaxed);
        s.bytes_saved_vs_full = diffcache_bytes_saved_vs_full_.load(std::memory_order_relaxed);
        s.fallbacks = diffcache_fallbacks_.load(std::memory_order_relaxed);
        s.bytes_patched = diffcache_bytes_patched_.load(std::memory_order_relaxed);
        s.border_calls = diffcache_border_calls_.load(std::memory_order_relaxed);
        s.rejected_local = diffcache_rejected_local_.load(std::memory_order_relaxed);
        return s;
    }

    // Wave-154-C: lock-free snapshot of BBRv1+CoDel + Homa SRPT + MstepCoalescer telemetry (0% overhead when OFF).
    w154c::Pro7BbrHomaStatsSnapshot pro7_bbr_homa_stats() const noexcept {
        return w154c_pacing_.snapshot();
    }
    uint32_t pro7_adaptive_append_chunk_tokens() const noexcept {
        return w154c_pacing_.any_enabled()
            ? std::min<uint32_t>(kMaxAppendChunkTokens,
                                 std::max<uint32_t>(1u, w154c_pacing_.adaptive_chunk_tokens()))
            : kMaxAppendChunkTokens;
    }
    void set_pro7_bbr_codel_enabled(bool on) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.set_bbr_codel_enabled(on);
    }
    void set_pro7_homa_srpt_enabled(bool on) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.set_homa_srpt_enabled(on);
    }
    void set_pro7_mstep_coalesce_enabled(bool on) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.set_mstep_coalesce_enabled(on);
    }
    void clear_pro7_pacing_overrides() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.clear_mode_overrides();
    }
    void record_pro7_mstep_commit(uint32_t batch_size,
                                  uint32_t m_drafted,
                                  uint32_t n_accepted,
                                  uint32_t base_pos,
                                  bool flush_now = false) {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.record_mstep_commit(batch_size, m_drafted, n_accepted, base_pos, flush_now);
    }
    void flush_pro7_mstep() {
        std::lock_guard<std::mutex> lk(mu_);
        w154c_pacing_.flush_mstep();
    }

    uint32_t repo_slab_5l_query_active() const noexcept {
        return repo_active_layers_.load(std::memory_order_acquire);
    }

    hf::pro7_sidecar::Pro7RepoSlabMeta repo_slab_5l_meta(uint32_t* capacity = nullptr) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity) *capacity = repo_capacity_;
        return repo_;
    }

    // Op 17 Mount reserves rows only. Append accepts one packed K4V2 / I4 chunk.
    bool mount_repo_slab_5l(uint32_t tokens, uint32_t id, hf::pro7_sidecar::Pro7RepoSlabMeta& meta,
            hf::pro7_sidecar::Pro7RepoSlabOp op = hf::pro7_sidecar::Pro7RepoSlabOp::Mount,
            uint32_t layer = hf::pro7_sidecar::kLayerAll, uint32_t start = 0,
            std::span<const uint8_t> kv = {}, std::span<const uint8_t> idx = {}) noexcept {
        using namespace hf::pro7_sidecar;
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !supports_repo_slab_5l_locked()) return false;
        Pro7CmdDesc c{};
        c.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemKeyScan);
        c.flags = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabCtl;
        c.aux = static_cast<uint32_t>(op);
        c.step = id;
        c.layer = layer;
        c.n_tokens = tokens;
        c.past_len = start;
        const bool append = op == Pro7RepoSlabOp::Append;
        if (op != Pro7RepoSlabOp::Mount && (id != repo_.slab_id || meta.generation != repo_.generation))
            return false;
        if (append) {
            if (tokens > kMaxAppendChunkTokens || repo_rebased_ ||
                kv.size() != size_t{tokens} * kK4V2RowBytes ||
                idx.size() != size_t{tokens} * kIdxI4RowBytes) return false;
            c.payload_bytes = append_payload_bytes(tokens, 0, false);
            if (c.payload_bytes > Pro7ShmLayout::kAppendSlotBytes) return false;
            c.payload_offset = alloc_append_slot_locked();
        }
        // Capacity is reported only after Mount. The relay enforces its actual carve-out.
        if (!validate_repo_slab_ctl(c, Pro7ShmLayout::kAppendSlabBytes,
                                    append ? repo_.num_tokens : max_tokens())) return false;
        if (append) {
            if (start != repo_.layer_tokens[layer - kRepoSlabFirstQo]) return false;
            auto* p = append_slab_ + c.payload_offset;
            std::memset(p, 0, c.payload_bytes);
            AppendChunkHdr hdr{};
            hdr.n_tok = tokens;
            std::memcpy(p, &hdr, sizeof(hdr));
            p += sizeof(hdr);
            std::memcpy(p, kv.data(), kv.size());
            std::memcpy(p + align_up_u64(kv.size(), 64), idx.data(), idx.size());
        }
        c.seq = next_seq_++;
        c.ts_host_ns = now_mono_ns();
        sign_cmd(c);
        Pro7RspDesc r{};
        if (!send_and_wait_locked(c, r, RttBucket::Control, append_timeout_ms_) ||
            r.status != static_cast<uint32_t>(Pro7Status::Ok) || r.layer != layer ||
            r.payload_bytes || r.payload_offset != c.payload_offset || !r.reserved || r.reserved > UINT32_MAX)
            return false;
        if (append) {
            if (r.reserved != repo_.generation || r.aux != start + tokens) return false;
            repo_.layer_tokens[layer - kRepoSlabFirstQo] = r.aux;
            if (r.aux == repo_.num_tokens) repo_.valid_layers_mask |= 1u << layer;
            publish_repo_active_locked();
        } else {
            repo_active_layers_.store(0, std::memory_order_release);
            repo_ = {};
            repo_n_spans_ = 0;
            repo_rebased_ = false;
            repo_acquired_ = false;
            if (op == Pro7RepoSlabOp::Mount) {
                if (r.aux < tokens) return false;
                repo_capacity_ = r.aux;
                repo_.slab_id = id;
                repo_.num_tokens = tokens;
            }
            repo_.generation = static_cast<uint32_t>(r.reserved);
        }
        meta = repo_;
        return true;
    }

    // Producer holds the mount snapshot across chunks. A remount invalidates it.
    bool append_repo_slab_5l(hf::pro7_sidecar::Pro7RepoSlabMeta& meta, uint32_t layer, uint32_t start,
            std::span<const uint8_t> kv, std::span<const uint8_t> idx) noexcept {
        using namespace hf::pro7_sidecar;
        const auto rows = kv.size() / kK4V2RowBytes;
        if (!rows || rows > kMaxAppendChunkTokens) return false;
        return mount_repo_slab_5l(static_cast<uint32_t>(rows), meta.slab_id, meta,
                                  Pro7RepoSlabOp::Append, layer, start, kv, idx);
    }

    // A host rebase changes offsets. Never expose the old HBM2 rows after compaction.
    bool set_repo_slab_overlay(uint32_t id, uint32_t generation,
            const hf::pro7_sidecar::Pro7BcbdTombstoneOverlay& tomb, uint32_t count,
            bool rebased, bool acquired) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !id || repo_.slab_id != id || repo_.generation != generation ||
            !hf::pro7_sidecar::bcbd_is_canonical(tomb, count)) return false;
        repo_tomb_ = tomb;
        repo_n_spans_ = count;
        repo_rebased_ |= rebased;
        repo_acquired_ = acquired;
        publish_repo_active_locked();
        return true;
    }

    bool query_repo_slab_5l(uint32_t layer, uint32_t m, const float* q, const float* qi,
            const float* weights, uint32_t topk, const hf::pro7_sidecar::Pro7LiveMemCardSpan& window,
            float* out, float* lse, uint32_t kv_flags = 0) noexcept {
        using namespace hf::pro7_sidecar;
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !supports_repo_slab_5l_locked() || !repo_slab_5l_query_active() ||
            !is_repo_slab_qo(layer) || !(repo_.valid_layers_mask & (1u << layer)) ||
            !q || !qi || !weights || !out || !lse || !m || m > kMaxDecodeM || topk > kMaxTopK ||
            uint64_t{window.tok_offset} + window.tok_len > repo_.num_tokens) return false;
        const bool tomb = repo_n_spans_ != 0;
        Pro7CmdDesc c{};
        c.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemSidebandLse);
        c.flags = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabScan;
        if (tomb) c.flags |= kLiveMemFlagBcbdTombstone;
        c.layer = layer;
        c.n_tokens = m;
        c.topk = static_cast<uint16_t>(topk);
        c.aux = repo_.generation;
        c.payload_bytes = repo_slab_scan_req_bytes(m, tomb);
        Pro7LiveMemAttnReqHdr h{};
        h.n_tokens = m;
        h.layer_qo = layer;
        h.n_cards = 1;
        h.total_card_tokens = topk;
        h.flags = c.flags;
        h.kv_flags = kv_flags;
        h.n_tombstone_spans = repo_n_spans_;
        h.checksum = splitmix64_hash_56b(&h);
        if (!validate_repo_slab_scan(c, Pro7ShmLayout::kQoSlotBytes, repo_.num_tokens) ||
            !validate_repo_slab_scan_body(c, h, window, repo_tomb_)) return false;
        c.payload_offset = alloc_qo_slot_locked();
        auto* const slot = qo_slab_ + c.payload_offset;
        std::memcpy(slot, &h, sizeof(h));
        std::array<Pro7LiveMemCardSpan, kLiveMemMaxTopKCards> spans{};
        spans[0] = window;
        std::memcpy(slot + sizeof(h), spans.data(), sizeof(spans));
        auto* p = slot + sizeof(h) + sizeof(spans);
        if (tomb) {
            std::memcpy(p, &repo_tomb_, sizeof(repo_tomb_));
            p += sizeof(repo_tomb_);
        }
        f32_to_fp16_bulk(p, q, size_t{m} * kQHeads * kHeadDim);
        p += decode_q_attn_bytes(m);
        f32_to_fp16_bulk(p, qi, size_t{m} * kIdxHeads * kIdxDim);
        std::memcpy(p + decode_q_idx_bytes(m), weights, decode_w_proj_bytes(m));
        c.seq = next_seq_++;
        c.step = ++step_counter_;
        c.ts_host_ns = now_mono_ns();
        sign_cmd(c);
        Pro7RspDesc r{};
        const auto dead = bcbd_dead_in_window(repo_tomb_, repo_n_spans_, window.tok_offset,
                                              window.tok_offset + window.tok_len);
        if (!send_and_wait_locked(c, r, RttBucket::Query, timeout_ms_) ||
            r.status != static_cast<uint32_t>(Pro7Status::Ok) || r.layer != layer ||
            r.reserved != repo_.generation || r.aux != std::min(topk, window.tok_len - dead) ||
            r.payload_offset != c.payload_offset || r.payload_bytes != repo_slab_scan_rsp_bytes(m)) return false;
        if (!r.aux) {
            std::fill_n(out, size_t{m} * kQHeads * kHeadDim, 0.f);
            std::fill_n(lse, size_t{m} * kQHeads, -std::numeric_limits<float>::infinity());
        } else {
            std::memcpy(out, slot, repo_slab_scan_attn_bytes(m));
            std::memcpy(lse, slot + repo_slab_scan_attn_bytes(m), decode_lse_bytes(m));
            const auto finite = [](float x) { return std::isfinite(x); };
            if (!std::all_of(out, out + size_t{m} * kQHeads * kHeadDim, finite) ||
                !std::all_of(lse, lse + size_t{m} * kQHeads, finite)) return false;
        }
        return true;
    }
    bool supports_ttt20() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapTtt20) != 0u;
    }
    bool supports_multimodal() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapMultimodal) != 0u;
    }

    // -----------------------------------------------------------------------
    // Wave-109 Track C: Pro VII Asymmetric Brain Co-Processor RPCs (Op 12..18)
    // All gated by sidecar capability bits AND opt-in env flags (all default 0).
    // -----------------------------------------------------------------------

    // Op 12/13: P7-FP16-ShadowHead sparse Top-K (K <= 512) FP16 LM-Head verification
    // & optional async Shannon entropy / KL(p_fp16 || p_exl3) alarm.
    bool shadow_head_score_topk(
        uint32_t                             n_rows,
        uint32_t                             hidden_dim,
        uint32_t                             candidate_k,
        const uint16_t*                      hidden_fp16,
        const uint32_t*                      cand_ids,
        float*                               out_logits_f32,
        hf::pro7_sidecar::Pro7ShadowHeadRspHdr& rsp_hdr_out,
        const float*                         exl3_logits_f32 = nullptr,
        uint32_t                             vocab_size = hf::pro7_sidecar::kShadowHeadVocabSize,
        bool                                 async_alarm_opcode = false,
        float                                kl_weight = hf::pro7_sidecar::kShadowHeadDefaultKlW,
        float                                margin_threshold = hf::pro7_sidecar::kShadowHeadDefaultMargin,
        bool                                 check_env_optin = true) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        rsp_hdr_out = hf::pro7_sidecar::Pro7ShadowHeadRspHdr{};
        if (check_env_optin && !pro7_optin_env_enabled("NEFON_PRO7_SHADOW_HEAD")) {
            return false;
        }
        if (!check_alive_locked() || !supports_shadow_head_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!hidden_fp16 || !cand_ids ||
            n_rows == 0u || n_rows > hf::pro7_sidecar::kShadowHeadMaxRows ||
            candidate_k == 0u || candidate_k > hf::pro7_sidecar::kShadowHeadMaxK ||
            hidden_dim < 64u || hidden_dim > hf::pro7_sidecar::kShadowHeadMaxDim || (hidden_dim % 64u) != 0u ||
            vocab_size == 0u || vocab_size > hf::pro7_sidecar::kShadowHeadVocabSize) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        uint32_t sh_flags = 0u;
        if (out_logits_f32) sh_flags |= hf::pro7_sidecar::kShFlagReturnLogits;
        if (exl3_logits_f32) sh_flags |= hf::pro7_sidecar::kShFlagHasExl3Logits;
        if (async_alarm_opcode) sh_flags |= hf::pro7_sidecar::kShFlagAsyncAlarm;

        hf::pro7_sidecar::Pro7ShadowHeadReqHdr rh{};
        rh.n_rows = n_rows;
        rh.candidate_k = candidate_k;
        rh.hidden_dim = hidden_dim;
        rh.vocab_size = vocab_size;
        rh.flags = sh_flags;
        rh.reserved0 = 0u;
        rh.kl_weight = kl_weight;
        rh.margin_threshold = margin_threshold;
        rh.entropy_threshold = 2.0f;
        rh.kl_threshold = 0.05f;
        rh.combined_threshold = 2.4f;
        rh.min_entropy_loop = 0.08f;
        rh.reserved1 = 0ull;
        rh.checksum = hf::pro7_sidecar::splitmix64_hash_56b(&rh);
        if (!hf::pro7_sidecar::validate_shadowhead_req_hdr(rh)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t req_bytes = hf::pro7_sidecar::shadowhead_req_bytes(n_rows, hidden_dim, candidate_k, sh_flags);
        const uint32_t rsp_flags = async_alarm_opcode ? sh_flags : (sh_flags | hf::pro7_sidecar::kShFlagReturnLogits);
        const uint64_t rsp_bytes = hf::pro7_sidecar::shadowhead_rsp_bytes(n_rows, candidate_k, rsp_flags);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* dst = qo_slab_ + qo_off;
        std::memcpy(dst, &rh, sizeof(rh));
        const uint64_t h_bytes = hf::pro7_sidecar::align_up_u64(uint64_t{n_rows} * hidden_dim * sizeof(uint16_t), 64ull);
        const uint64_t id_bytes = hf::pro7_sidecar::align_up_u64(uint64_t{n_rows} * candidate_k * sizeof(uint32_t), 64ull);
        std::memcpy(dst + sizeof(rh), hidden_fp16, size_t{n_rows} * hidden_dim * sizeof(uint16_t));
        std::memcpy(dst + sizeof(rh) + h_bytes, cand_ids, size_t{n_rows} * candidate_k * sizeof(uint32_t));
        if (exl3_logits_f32) {
            std::memcpy(dst + sizeof(rh) + h_bytes + id_bytes,
                        exl3_logits_f32, size_t{n_rows} * candidate_k * sizeof(float));
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = n_rows;
        cmd.past_len = 0u;
        cmd.flags = 0u;
        cmd.opcode = static_cast<uint16_t>(async_alarm_opcode
            ? hf::pro7_sidecar::Pro7Opcode::ShadowHeadAsyncAlarm
            : hf::pro7_sidecar::Pro7Opcode::ShadowHeadSparse512);
        cmd.topk = static_cast<uint16_t>(candidate_k);
        cmd.aux = rsp_flags;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_offset != qo_off ||
            rsp.payload_bytes < sizeof(hf::pro7_sidecar::Pro7ShadowHeadRspHdr)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        hf::pro7_sidecar::Pro7ShadowHeadRspHdr r_hdr{};
        std::memcpy(&r_hdr, qo_slab_ + qo_off, sizeof(r_hdr));
        if (r_hdr.checksum != hf::pro7_sidecar::splitmix64_hash_56b(&r_hdr) ||
            r_hdr.seq != cmd.seq ||
            r_hdr.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (out_logits_f32 && (rsp_flags & hf::pro7_sidecar::kShFlagReturnLogits) != 0u) {
            if (rsp.payload_bytes < rsp_bytes) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            const size_t n_out = size_t{n_rows} * candidate_k;
            const uint8_t* src_l = qo_slab_ + qo_off + sizeof(r_hdr);
            for (size_t i = 0; i < n_out; ++i) {
                float v = 0.0f;
                std::memcpy(&v, src_l + i * sizeof(float), sizeof(float));
                if (!std::isfinite(v)) {
                    fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                out_logits_f32[i] = v;
            }
        }
        rsp_hdr_out = r_hdr;
        shadow_head_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Op 16: FoU-B4 closed-loop branch scoring & HARD_SELECT decision (74,048 B req / 256 B rsp).
    bool fou_b4_branch_decide(
        const hf::pro7_sidecar::Pro7FouB4Req& req,
        hf::pro7_sidecar::Pro7FouB4Rsp&       rsp_out,
        bool                                  check_env_optin = true) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        rsp_out = hf::pro7_sidecar::Pro7FouB4Rsp{};
        if (check_env_optin && !pro7_optin_env_enabled("NEFON_PRO7_FOU_B4")) {
            return false;
        }
        if (!check_alive_locked() || !supports_fou_b4_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        // Fail-closed: verify HARD_SELECT only (KILL #7), SplitMix64 header + payload checksums.
        if (!hf::pro7_sidecar::validate_fou_b4_req(req)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        static_assert(hf::pro7_sidecar::kFouB4ReqBytes <= hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes);

        const uint64_t qo_off = alloc_qo_slot_locked();
        std::memcpy(qo_slab_ + qo_off, &req, hf::pro7_sidecar::kFouB4ReqBytes);

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(hf::pro7_sidecar::kFouB4ReqBytes);
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = hf::pro7_sidecar::kFouB4NumBranches;
        cmd.past_len = req.hdr.pos;
        cmd.flags = 0u;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::FouB4BranchScoreAndDecide);
        cmd.topk = 0u;
        cmd.aux = req.hdr.alive_mask;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_offset != qo_off ||
            rsp.payload_bytes != hf::pro7_sidecar::kFouB4RspBytes) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        hf::pro7_sidecar::Pro7FouB4Rsp wire_rsp{};
        std::memcpy(&wire_rsp, qo_slab_ + qo_off, sizeof(wire_rsp));
        if (!hf::pro7_sidecar::validate_fou_b4_rsp(wire_rsp)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        rsp_out = wire_rsp;
        fou_b4_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Op 17: P7-LiveMem dense FP16 Top-K card probe (d_key in {128, 256}, BOS-strip enforced).
    bool livemem_probe(
        const uint16_t*                        query_key_fp16,
        uint32_t                               d_key,
        uint32_t                               n_cards,
        uint32_t                               topk_cards,
        hf::pro7_sidecar::Pro7LiveMemProbeRsp& rsp_out,
        uint32_t                               layer_mask = hf::pro7_sidecar::kLiveMemActiveLayerMask,
        uint32_t                               flags = hf::pro7_sidecar::kLiveMemFlagBosStripped |
                                                       hf::pro7_sidecar::kLiveMemFlagCosine,
        bool                                   check_env_optin = true) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        rsp_out = hf::pro7_sidecar::Pro7LiveMemProbeRsp{};
        if (check_env_optin && !pro7_optin_env_enabled("NEFON_PRO7_LIVEMEM")) {
            return false;
        }
        if (!check_alive_locked() || !supports_livemem_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!query_key_fp16) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        hf::pro7_sidecar::Pro7LiveMemProbeReqHdr rh{};
        rh.n_cards = n_cards;
        rh.d_key = d_key;
        rh.layer_mask = layer_mask;
        rh.topk_cards = topk_cards;
        rh.flags = flags;
        rh.n_tombstone_spans = 0u;
        rh.checksum = hf::pro7_sidecar::splitmix64_hash_56b(&rh);
        if (!hf::pro7_sidecar::validate_livemem_probe_req_hdr(rh)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t req_bytes = hf::pro7_sidecar::livemem_probe_req_bytes(d_key);
        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* dst = qo_slab_ + qo_off;
        std::memcpy(dst, &rh, sizeof(rh));
        std::memcpy(dst + sizeof(rh), query_key_fp16, size_t{d_key} * sizeof(uint16_t));

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = 1u;
        cmd.past_len = n_cards;
        cmd.flags = flags;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::LiveMemKeyScan);
        cmd.topk = static_cast<uint16_t>(topk_cards);
        cmd.aux = d_key;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_offset != qo_off ||
            rsp.payload_bytes != sizeof(hf::pro7_sidecar::Pro7LiveMemProbeRsp)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        hf::pro7_sidecar::Pro7LiveMemProbeRsp wire_rsp{};
        std::memcpy(&wire_rsp, qo_slab_ + qo_off, sizeof(wire_rsp));
        if (!hf::pro7_sidecar::validate_livemem_probe_rsp(wire_rsp) || wire_rsp.seq != cmd.seq) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        rsp_out = wire_rsp;
        livemem_probe_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Op 18: P7-LiveMem / MemCards 3.0 & 5L Repo-KV Slab Online-LSE side-band attention
    // (0 B XTX CoW prefix-cache mutation, BOS-strip enforced, optional BC/BD Age-0 Tombstone).
    bool livemem_attn(
        uint32_t                                        layer_qo,
        uint32_t                                        M,
        const float*                                    query_f32,
        const hf::pro7_sidecar::Pro7LiveMemCardSpan*    spans,
        uint32_t                                        n_cards,
        float*                                          out_o_f32,
        float*                                          out_lse_f32,
        float                                           eta = 0.0f,
        float                                           beta_bias = 0.0f,
        uint32_t                                        flags = hf::pro7_sidecar::kLiveMemFlagBosStripped,
        const hf::pro7_sidecar::Pro7BcbdTombstoneOverlay* tombstone = nullptr,
        uint32_t                                        n_tombstone_spans = 0u,
        uint32_t                                        kv_flags = hf::pro7_sidecar::kPro7FlagEden,
        bool                                            check_env_optin = true) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (check_env_optin && !pro7_optin_env_enabled("NEFON_PRO7_LIVEMEM")) {
            return false;
        }
        if (!check_alive_locked() || !supports_livemem_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!query_f32 || !spans || !out_o_f32 || !out_lse_f32 ||
            n_cards == 0u || n_cards > hf::pro7_sidecar::kLiveMemMaxTopKCards) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        uint32_t total_tok = 0u;
        for (uint32_t i = 0u; i < n_cards; ++i) {
            if ((spans[i].flags & hf::pro7_sidecar::kLiveMemFlagBosStripped) == 0u) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            total_tok += spans[i].tok_len;
        }
        const bool has_tomb = (tombstone != nullptr) && (n_tombstone_spans > 0u);
        uint32_t eff_flags = flags;
        if (has_tomb) eff_flags |= hf::pro7_sidecar::kLiveMemFlagBcbdTombstone;
        else eff_flags &= ~hf::pro7_sidecar::kLiveMemFlagBcbdTombstone;

        hf::pro7_sidecar::Pro7LiveMemAttnReqHdr rh{};
        rh.n_tokens = M;
        rh.n_cards = n_cards;
        rh.total_card_tokens = total_tok;
        rh.layer_qo = layer_qo;
        rh.flags = eff_flags;
        rh.eta = eta;
        rh.beta_bias = beta_bias;
        rh.n_tombstone_spans = has_tomb ? n_tombstone_spans : 0u;
        rh.kv_flags = kv_flags;
        rh.checksum = hf::pro7_sidecar::splitmix64_hash_56b(&rh);
        if (!hf::pro7_sidecar::validate_livemem_attn_req_hdr(rh)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t req_bytes = hf::pro7_sidecar::livemem_attn_req_bytes(M, has_tomb);
        const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* dst = qo_slab_ + qo_off;
        std::memcpy(dst, &rh, sizeof(rh));
        dst += sizeof(rh);
        std::array<hf::pro7_sidecar::Pro7LiveMemCardSpan, hf::pro7_sidecar::kLiveMemMaxTopKCards> padded_spans{};
        for (uint32_t i = 0u; i < n_cards; ++i) padded_spans[i] = spans[i];
        std::memcpy(dst, padded_spans.data(), sizeof(padded_spans));
        dst += sizeof(padded_spans);
        if (has_tomb) {
            std::memcpy(dst, tombstone, sizeof(*tombstone));
            dst += sizeof(*tombstone);
        }
        const size_t q_elems = size_t{M} * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        for (size_t i = 0; i < q_elems; ++i) {
            const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_f32[i]);
            std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = layer_qo;
        cmd.step = ++step_counter_;
        cmd.n_tokens = M;
        cmd.past_len = total_tok;
        cmd.flags = eff_flags;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::LiveMemSidebandLse);
        cmd.topk = static_cast<uint16_t>(std::min<uint32_t>(total_tok, hf::pro7_sidecar::kMaxTopK));
        cmd.aux = n_cards;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_offset != qo_off ||
            rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!unpack_qo_response_locked(qo_off, M, out_o_f32, out_lse_f32)) {
            return false;
        }
        livemem_attn_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    // -----------------------------------------------------------------------
    // Wave-152-B: Op 20 Pro7Opcode::DiffCacheKvRefresh host-side client (0xC000 Dirty/Border).
    //
    // Fail-closed ordering (nothing is written to SHM until every gate passes):
    //   env opt-in (NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE) -> connected -> kPro7CapDiffCacheKv cap bit
    //   -> request shape (slot/layer/block/window/stride) -> local sort + span validation
    //   -> exact sidecar validators (validate_cmd + pro7_validate_diffcache_hdr_and_spans)
    //   -> 140 KiB qo slot budget. The 256 B header is signed by the sidecar's own
    //   sign_diffcache_hdr (IEEE CRC-32 over the sorted span array + splitmix64), so the wire
    //   bytes are bit-identical to what megaslot-pro7-sidecar.w150.live already accepts.
    // On success `out` carries the exact refreshed span/token counts (rsp.aux), bytes_patched
    // (rsp.reserved) and the sidecar RTT (t_gpu_end - t_gpu_start), and client stats are bumped.
    // -----------------------------------------------------------------------
    bool diffcache_kv_refresh_slot(const w152b::Pro7DiffCacheRefreshRequest& req,
                                   w152b::Pro7DiffCacheRefreshResult* out = nullptr,
                                   bool check_env_optin = true) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (out) *out = w152b::Pro7DiffCacheRefreshResult{};
        if (check_env_optin && !pro7_optin_env_enabled("NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE")) {
            return false;
        }
        const auto reject = [this](bool local) noexcept {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            diffcache_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
            if (local) diffcache_rejected_local_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        };
        // Fail-closed capability gate: an absent kPro7CapDiffCacheKv bit never reaches the ring.
        if (!check_alive_locked() || !supports_diffcache_kv_locked()) {
            return reject(true);
        }
        namespace ps7 = hf::pro7_sidecar;
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        const bool use_multi = (n_slots > 1u || req.slot_id > 0u);
        const bool layer_all = (req.layer == ps7::kLayerAll);
        if (req.slot_id >= n_slots ||
            (!layer_all && req.layer >= ps7::kDsaLayers) ||
            req.block_size == 0u || req.block_size > ps7::kDiffCacheMaxBlockSize ||
            ((req.block_size & (req.block_size - 1u)) != 0u) ||
            req.window_len == 0u ||
            static_cast<uint64_t>(req.base_kv_pos) + static_cast<uint64_t>(req.window_len) > stride ||
            (req.kv_rows != nullptr && req.row_stride < ps7::kK4V2RowBytes)) {
            return reject(true);
        }
        if (use_multi && !supports_multi_slot_locked()) {
            return reject(true);
        }
        // Local sort + fail-closed span validation (never reads past req.n_spans).
        std::vector<ps7::Pro7DiffSpan> sorted;
        uint32_t n_dirty = 0u;
        uint32_t n_border = 0u;
        uint32_t total_tokens = 0u;
        if (!w152b::sort_and_validate_diff_spans(req.spans, req.n_spans, req.base_kv_pos, req.window_len,
                                                 sorted, n_dirty, n_border, total_tokens)) {
            return reject(true);
        }
        // The sidecar echoes total_refresh_tokens in rsp.aux & 0xFFFF: keep the echo exact.
        if (total_tokens > 0xFFFFu) {
            return reject(true);
        }
        const uint32_t n_spans = req.n_spans;
        const uint32_t num_layers = layer_all ? ps7::kDsaLayers : 1u;
        const uint32_t flags = w152b::diffcache_cmd_flags(n_border > 0u, use_multi);

        const ps7::Pro7DiffCacheKvHdr hdr = w152b::build_diffcache_hdr(
            req, sorted.data(), n_spans, n_dirty, n_border, total_tokens, num_layers, flags);
        const uint64_t meta_b = ps7::diffcache_meta_bytes(n_spans);
        const bool with_rows = (req.kv_rows != nullptr);
        const uint64_t payload_bytes_u64 =
            with_rows ? ps7::diffcache_kv_payload_bytes(n_spans, num_layers, total_tokens) : meta_b;
        if (payload_bytes_u64 > ps7::Pro7ShmLayout::kQoSlotBytes) {
            return reject(true);
        }
        const uint32_t payload_bytes = static_cast<uint32_t>(payload_bytes_u64);

        const uint64_t qo_off = alloc_qo_slot_locked();
        ps7::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = payload_bytes;
        cmd.layer = use_multi ? ps7::pack_layer_slot(req.layer, req.slot_id) : req.layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = total_tokens;
        cmd.past_len = req.base_kv_pos;
        cmd.flags = flags; // 0x4000 [| 0x8000] [| MultiSlot] -> 0xC000 when dirty + border
        cmd.opcode = static_cast<uint16_t>(ps7::Pro7Opcode::DiffCacheKvRefresh);
        cmd.topk = 0u;
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        ps7::sign_cmd(cmd);

        // Mirror the sidecar's own two-stage gate BEFORE touching SHM (zero wasted ring round-trips).
        const uint32_t enabled_caps = sidecar_caps_.load(std::memory_order_relaxed);
        const uint64_t max_tok = max_tokens_.load(std::memory_order_relaxed);
        if (!ps7::validate_cmd(cmd, ps7::Pro7ShmLayout::kQoSlabBytes, ps7::Pro7ShmLayout::kAppendSlabBytes,
                               max_tok, n_slots, stride, enabled_caps) ||
            !ps7::pro7_validate_diffcache_hdr_and_spans(hdr, sorted.data(), n_spans, cmd, n_slots, stride)) {
            return reject(true);
        }

        // Stage into the 140 KiB qo slot: [256 B hdr][n_spans * 8 B sorted spans][64 B pad][optional K4V2 rows].
        uint8_t* dst = qo_slab_ + qo_off;
        std::memcpy(dst, &hdr, sizeof(hdr));
        if (n_spans > 0u) {
            std::memcpy(dst + sizeof(hdr), sorted.data(), static_cast<size_t>(n_spans) * sizeof(ps7::Pro7DiffSpan));
        }
        std::memset(dst + sizeof(hdr) + static_cast<size_t>(n_spans) * sizeof(ps7::Pro7DiffSpan), 0,
                    static_cast<size_t>(meta_b - sizeof(hdr) - static_cast<size_t>(n_spans) * sizeof(ps7::Pro7DiffSpan)));
        if (with_rows) {
            const size_t total_rows = static_cast<size_t>(num_layers) * total_tokens;
            if (req.row_stride == ps7::kK4V2RowBytes) {
                std::memcpy(dst + meta_b, req.kv_rows, total_rows * ps7::kK4V2RowBytes);
            } else {
                const uint8_t* src = req.kv_rows;
                uint8_t* d = dst + meta_b;
                for (size_t i = 0u; i < total_rows; ++i) {
                    std::memcpy(d, src, ps7::kK4V2RowBytes);
                    d += ps7::kK4V2RowBytes;
                    src += req.row_stride;
                }
            }
        }

        ps7::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Query, timeout_ms_)) {
            return reject(false);
        }
        if (rsp.status != static_cast<uint32_t>(ps7::Pro7Status::Ok) ||
            rsp.seq != cmd.seq || rsp.payload_offset != qo_off) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            return reject(false);
        }
        const w152b::Pro7DiffCacheRefreshResult res =
            w152b::decode_diffcache_rsp(rsp, num_layers, req.window_len, flags, payload_bytes, hdr.crc32);
        // The sidecar echoes exactly what it validated; a mismatch means it refreshed a different set.
        if (res.refreshed_spans != n_spans || res.refreshed_tokens != total_tokens) {
            return reject(false);
        }
        if (out) *out = res;
        diffcache_calls_.fetch_add(1u, std::memory_order_relaxed);
        diffcache_tokens_refreshed_.fetch_add(res.refreshed_tokens, std::memory_order_relaxed);
        diffcache_bytes_saved_vs_full_.fetch_add(res.bytes_saved_vs_full, std::memory_order_relaxed);
        diffcache_bytes_patched_.fetch_add(res.bytes_patched, std::memory_order_relaxed);
        if (n_border > 0u) diffcache_border_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    hf::pro7_sidecar::Pro7SlotPartitionPlan slot_plan() const noexcept {
        return hf::pro7_sidecar::Pro7SlotPartitionPlan::build(
            max_tokens_.load(std::memory_order_relaxed),
            num_slots_.load(std::memory_order_relaxed));
    }

    Pro7Stats stats(bool enabled) const noexcept {
        Pro7Stats s{};
        s.enabled = enabled;
        s.connected = connected_.load(std::memory_order_acquire);
        s.remote_tokens = remote_tokens_.load(std::memory_order_relaxed);
        const uint64_t calls = remote_calls_.load(std::memory_order_relaxed);
        s.remote_calls = calls;
        s.remote_timeouts = remote_timeouts_.load(std::memory_order_relaxed);
        s.fallback_count = fallback_count_.load(std::memory_order_relaxed);
        rtt_.snapshot(s);
        s.append_tokens = append_tokens_.load(std::memory_order_relaxed);
        s.max_tokens = max_tokens_.load(std::memory_order_relaxed);
        s.k_pro = k_pro_.load(std::memory_order_relaxed);
        s.reconnect_count = reconnect_count_.load(std::memory_order_relaxed);
        s.num_slots = num_slots_.load(std::memory_order_relaxed);
        s.slot_stride = slot_stride_.load(std::memory_order_relaxed);
        s.batch_slot_calls = batch_slot_calls_.load(std::memory_order_relaxed);
        s.prefill_offload_calls = prefill_offload_calls_.load(std::memory_order_relaxed);
        s.rolm_r2_calls = rolm_r2_calls_.load(std::memory_order_relaxed);
        s.last_error_opcode = last_error_opcode_.load(std::memory_order_relaxed);
        s.last_error_status = last_error_status_.load(std::memory_order_relaxed);
        s.last_error_timed_out = last_error_timed_out_.load(std::memory_order_relaxed);
        s.shadow_head_calls = shadow_head_calls_.load(std::memory_order_relaxed);
        s.fou_b4_calls = fou_b4_calls_.load(std::memory_order_relaxed);
        s.livemem_probe_calls = livemem_probe_calls_.load(std::memory_order_relaxed);
        s.livemem_attn_calls = livemem_attn_calls_.load(std::memory_order_relaxed);
        // Wave-152-B: Op 20 Diff-Cache-KV client telemetry.
        s.diffcache_calls = diffcache_calls_.load(std::memory_order_relaxed);
        s.diffcache_tokens_refreshed = diffcache_tokens_refreshed_.load(std::memory_order_relaxed);
        s.diffcache_bytes_saved_vs_full = diffcache_bytes_saved_vs_full_.load(std::memory_order_relaxed);
        s.diffcache_fallbacks = diffcache_fallbacks_.load(std::memory_order_relaxed);
        s.diffcache_bytes_patched = diffcache_bytes_patched_.load(std::memory_order_relaxed);
        s.diffcache_border_calls = diffcache_border_calls_.load(std::memory_order_relaxed);
        s.diffcache_rejected_local = diffcache_rejected_local_.load(std::memory_order_relaxed);
        s.lazy_truncate_enabled = lazy_enabled_pub_.load(std::memory_order_relaxed);
        s.lazy_truncates_deferred = lazy_deferred_.load(std::memory_order_relaxed);
        s.lazy_truncates_folded = lazy_folded_.load(std::memory_order_relaxed);
        s.lazy_truncates_flushed = lazy_flushed_.load(std::memory_order_relaxed);
        return s;
    }

    void record_fallback() noexcept {
        fallback_count_.fetch_add(1u, std::memory_order_relaxed);
    }

private:

    bool supports_multi_slot_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapMultiSlot) != 0u;
    }
    bool supports_rolm_r2_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapRolmR2) != 0u;
    }
    bool supports_prefill_offload_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapPrefillOffload) != 0u;
    }
    bool supports_shadow_head_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapShadowHead) != 0u;
    }
    bool supports_fou_b4_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapFouB4) != 0u;
    }
    bool supports_livemem_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapLiveMem) != 0u;
    }
    // Wave-152-B: Op 20 Diff-Cache-KV capability bit (fail-closed: absent bit => RPC never leaves the host).
    bool supports_diffcache_kv_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapDiffCacheKv) != 0u;
    }
    // All five layers or none: an aborted ingest may leave some layers complete (Wave-123 B).
    void publish_repo_active_locked() noexcept {
        constexpr uint32_t all = hf::pro7_sidecar::kRepoSlabLayerMask;
        const bool on = repo_acquired_ && !repo_rebased_ && repo_.valid_layers_mask == all;
        repo_active_layers_.store(on ? all : 0u, std::memory_order_release);
    }
    bool supports_repo_slab_5l_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapRepoSlab5L) != 0u;
    }

    void record_rpc_error_locked(uint32_t opcode, uint32_t status, bool timed_out) noexcept {
        last_error_opcode_.store(opcode, std::memory_order_relaxed);
        last_error_status_.store(status, std::memory_order_relaxed);
        last_error_timed_out_.store(timed_out, std::memory_order_relaxed);
    }

    bool connect_locked(
        std::string_view shm_name,
        uint32_t timeout_ms,
        uint32_t append_timeout_ms) noexcept
    {
        disconnect_locked(false);
        w154c_pacing_.configure_from_env();
        timeout_ms_ = clamp_timeout_ms(timeout_ms);
        append_timeout_ms_ = clamp_append_timeout_ms(append_timeout_ms);
        const std::string saved_name(shm_name);
        last_shm_name_ = saved_name;

#if !defined(__linux__)
        (void)saved_name;
        fallback_count_.fetch_add(1u, std::memory_order_relaxed);
        return false;
#else
        const std::string path = normalize_shm_path(saved_name);
        if (path.empty()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW);
        if (fd < 0) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes)) {
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        void* map_p = ::mmap(nullptr, hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes,
                             PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map_p == MAP_FAILED) {
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        auto* base = static_cast<uint8_t*>(map_p);
        auto* hdr = reinterpret_cast<hf::pro7_sidecar::Pro7ShmHeader*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kHeaderOffset);

        const bool header_ok =
            hdr->magic0 == hf::pro7_sidecar::kShmMagic0 &&
            hdr->magic1 == hf::pro7_sidecar::kShmMagic1 &&
            hdr->abi_ver == hf::pro7_sidecar::kShmAbiVer &&
            hdr->arena_bytes > 0ull &&
            hdr->max_ctx > 0ull &&
            hdr->ready_flag.load(std::memory_order_acquire) != 0u &&
            hdr->shutdown_flag.load(std::memory_order_acquire) == 0u;
        if (!header_ok) {
            ::munmap(map_p, hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes);
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        fd_ = fd;
        shm_ptr_ = base;
        shm_bytes_ = hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes;
        hdr_ = hdr;
        cmd_ring_ = reinterpret_cast<hf::pro7_sidecar::Pro7CmdRing*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kCmdRingOffset);
        rsp_ring_ = reinterpret_cast<hf::pro7_sidecar::Pro7RspRing*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kRspRingOffset);
        qo_slab_ = base + hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset;
        append_slab_ = base + hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabOffset;

        max_tokens_.store(hdr_->max_ctx, std::memory_order_relaxed);
        num_slots_.store(1u, std::memory_order_relaxed);
        slot_stride_.store(hdr_->max_ctx, std::memory_order_relaxed);
        sidecar_caps_.store(hdr_->flags, std::memory_order_relaxed);
        arena_bytes_ = hdr_->arena_bytes;
        k_pro_.store(hdr_->k_pro, std::memory_order_relaxed);
        dual_k8v8_ = (hdr_->flags & hf::pro7_sidecar::kPro7FlagDualK8v8) != 0u;
        hdr_->server_pid = static_cast<uint32_t>(::getpid());
        next_seq_ = std::max<uint64_t>(next_seq_, 1ull);
        qo_slot_ = 0u;
        append_slot_ = 0u;
        layer_past_len_.fill(0u);
        for (auto& sl : slot_layer_past_len_) sl.fill(0u);
        remote_tokens_.store(0u, std::memory_order_relaxed);
        connected_.store(true, std::memory_order_release);

        // Live HELLO/INIT handshake via PingRttBench (64 B payload echo) proving the
        // sidecar SPSC ring + persistent poller respond under the exact ABI.
        const uint64_t qo_off = alloc_qo_slot_locked();
        const uint32_t hello_tag = 0x48454C4Fu ^ static_cast<uint32_t>(::getpid());
        struct alignas(64) HelloPayload {
            uint32_t magic0;
            uint32_t magic1;
            uint32_t abi_ver;
            uint32_t server_pid;
            uint32_t tag;
            uint32_t pad[11];
        } hello{};
        static_assert(sizeof(HelloPayload) == 64u);
        hello.magic0 = hf::pro7_sidecar::kShmMagic0;
        hello.magic1 = hf::pro7_sidecar::kShmMagic1;
        hello.abi_ver = hf::pro7_sidecar::kShmAbiVer;
        hello.server_pid = hdr_->server_pid;
        hello.tag = hello_tag;
        std::memcpy(qo_slab_ + qo_off, &hello, sizeof(hello));

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(sizeof(hello));
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::PingRttBench);
        cmd.flags = hf::pro7_sidecar::kPro7FlagEchoBytes;
        cmd.aux = hello_tag;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Handshake, timeout_ms_) ||
            rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.aux != hello_tag ||
            rsp.payload_bytes != sizeof(hello) ||
            rsp.payload_offset != qo_off ||
            std::memcmp(qo_slab_ + qo_off, &hello, sizeof(hello)) != 0) {
            disconnect_locked(false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
#endif
    }

    bool configure_slots_locked(uint32_t num_slots) noexcept {
        if (num_slots == 0u || num_slots > hf::pro7_sidecar::kMaxPro7Slots) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (num_slots > 1u && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const auto plan = hf::pro7_sidecar::Pro7SlotPartitionPlan::build(
            max_tokens_.load(std::memory_order_relaxed), num_slots);
        if (!plan.verify_disjoint()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (num_slots == 1u && !supports_multi_slot_locked()) {
            configured_num_slots_ = 1u;
            num_slots_.store(1u, std::memory_order_relaxed);
            slot_stride_.store(plan.slot_stride, std::memory_order_relaxed);
            return true;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = 0u;
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = num_slots;
        cmd.past_len = 0u;
        cmd.flags = hf::pro7_sidecar::kPro7FlagMultiSlot;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::ConfigureSlots);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Control, append_timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.aux != static_cast<uint32_t>(plan.slot_stride)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        configured_num_slots_ = num_slots;
        num_slots_.store(num_slots, std::memory_order_relaxed);
        slot_stride_.store(plan.slot_stride, std::memory_order_relaxed);
        layer_past_len_.fill(0u);
        for (auto& sl : slot_layer_past_len_) sl.fill(0u);
        lazy_clear_all_locked();  // W118-A: ConfigureSlots is a full sidecar reset
        update_remote_tokens_locked();
        return true;
    }

    bool unpack_qo_response_locked(
        uint64_t qo_off, uint32_t M, float* out_o_f32, float* out_lse_f32) noexcept
    {
        const size_t q_attn_elems =
            static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        const size_t lse_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads;
        const uint8_t* rsp_ptr = qo_slab_ + qo_off;
        const uint8_t* src_o = rsp_ptr;
        const uint8_t* src_lse = rsp_ptr + hf::pro7_sidecar::decode_attn_out_bytes(M);

        std::array<float, hf::pro7_sidecar::kMaxDecodeM * hf::pro7_sidecar::kQHeads> tmp_lse{};
        for (size_t i = 0; i < lse_elems; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src_lse + i * sizeof(float), sizeof(float));
            if (std::isnan(v) || (!std::isfinite(v) && v > 0.0f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            tmp_lse[i] = is_empty_lse(v) ? -std::numeric_limits<float>::infinity() : v;
        }
        if (!fp16_to_f32_bulk_checked(out_o_f32, src_o, q_attn_elems)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        std::memcpy(out_lse_f32, tmp_lse.data(), lse_elems * sizeof(float));
        return true;
    }

    bool attend_remote_rolm_or_lend_impl(
        uint32_t     slot_id,
        uint32_t     layer,
        uint32_t     M,
        const float* query_f32,
        float*       out_o_f32,
        float*       out_lse_f32,
        uint32_t     aux_val,
        uint32_t     topk,
        uint32_t     flags) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked() || !supports_rolm_r2_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        if (slot_id >= n_slots || layer >= hf::pro7_sidecar::kDsaLayers ||
            M == 0u || M > hf::pro7_sidecar::kMaxDecodeM ||
            !query_f32 || !out_o_f32 || !out_lse_f32 ||
            topk == 0u || topk > hf::pro7_sidecar::kMaxTopK) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool use_multi = (n_slots > 1u || slot_id > 0u);
        if (use_multi && !supports_multi_slot_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t req_bytes = hf::pro7_sidecar::decode_q_attn_bytes(M);
        const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        // W118-A: ROLM/LEND reuse the Pro VII top-K stash, which an eager truncate would have
        // invalidated (gen = 0). Flush first while that stash is still stale (no-op when OFF).
        if (!lazy_prepare_read_locked(slot_id, layer, 0u, true)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* dst_qa = qo_slab_ + qo_off;
        const size_t q_attn_elems =
            static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        f32_to_fp16_bulk(dst_qa, query_f32, q_attn_elems);

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = M;
        cmd.past_len = 0u;
        cmd.flags = (flags & ~hf::pro7_sidecar::kPro7FlagDualK8v8) |
                    (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeRolmR2);
        cmd.topk = static_cast<uint16_t>(topk);
        cmd.aux = aux_val;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Rolm, timeout_ms_)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
            rsp.payload_offset != qo_off) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!unpack_qo_response_locked(qo_off, M, out_o_f32, out_lse_f32)) {
            return false;
        }
        rolm_r2_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    static inline void cpu_pause() noexcept {
#if defined(__x86_64__)
        _mm_pause();
#endif
    }

    static inline uint64_t now_mono_ns() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    bool check_alive_locked() noexcept {
        if (!connected_.load(std::memory_order_acquire) || !hdr_ || !cmd_ring_ || !rsp_ring_) {
            return false;
        }
        if (hdr_->ready_flag.load(std::memory_order_acquire) == 0u ||
            hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u) {
            disconnect_locked(false);
            return false;
        }
        return true;
    }

    uint64_t alloc_qo_slot_locked() noexcept {
        const uint64_t slot = qo_slot_;
        qo_slot_ = (qo_slot_ + 1u) % hf::pro7_sidecar::Pro7ShmLayout::kQoSlotCount;
        return slot * hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes;
    }

    uint64_t alloc_append_slot_locked() noexcept {
        const uint64_t slot = append_slot_;
        append_slot_ = (append_slot_ + 1u) % hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotCount;
        return slot * hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes;
    }

    void update_remote_tokens_locked() noexcept {
        uint64_t total = 0ull;
        const uint32_t n_slots = std::min<uint32_t>(
            num_slots_.load(std::memory_order_relaxed), hf::pro7_sidecar::kMaxPro7Slots);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            uint32_t hi = 0u;
            for (uint32_t lp : slot_layer_past_len_[s]) hi = std::max(hi, lp);
            total += hi;
        }
        remote_tokens_.store(total, std::memory_order_relaxed);
    }

    bool publish_cmd(const hf::pro7_sidecar::Pro7CmdDesc& cmd) noexcept {
        if (!cmd_ring_->try_push(cmd)) return false;
        if (hdr_->flags & hf::pro7_sidecar::kPro7CapIdleSleep)
            hf::nemochonk::w124_idle::notify(hdr_->pad_ready[0]);
        return true;
    }

    bool send_and_wait_locked(
        const hf::pro7_sidecar::Pro7CmdDesc& cmd,
        hf::pro7_sidecar::Pro7RspDesc&       rsp_out,
        RttBucket                            bucket,
        uint32_t                             wait_timeout_ms) noexcept
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::milliseconds(wait_timeout_ms);
        // Wave-120 B: publish the in-flight opcode for the SIGUSR1 deadlock dump.
        const hf::nemochonk::w120sig::Pro7InflightGuard w120_inflight{cmd.opcode};

        while (!publish_cmd(cmd)) {
            if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                record_rpc_error_locked(cmd.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), false);
                disconnect_locked(false);
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                record_rpc_error_locked(cmd.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), true);
                disconnect_locked(false); // fail closed: subsequent calls skip waiting until reconnect
                return false;
            }
            cpu_pause();
        }

        while (true) {
            hf::pro7_sidecar::Pro7RspDesc r{};
            if (rsp_ring_->try_pop(r)) {
                // AppendKvChunk echoes cmd.payload_offset inside append_slab (64 MiB) with payload_bytes == 0,
                // whereas all other opcodes reference qo_slab (8.75 MiB). Validate against the matching slab!
                const bool is_append =
                    (cmd.opcode == static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk)) ||
                    hf::pro7_sidecar::is_repo_slab_append(cmd);
                const uint64_t rsp_slab_bytes = is_append
                    ? hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabBytes
                    : hf::pro7_sidecar::Pro7ShmLayout::kQoSlabBytes;
                if (!hf::pro7_sidecar::validate_rsp(r, rsp_slab_bytes) ||
                    (is_append && r.payload_bytes != 0u)) {
                    record_rpc_error_locked(cmd.opcode, r.status, false);
                    disconnect_locked(false);
                    return false;
                }
                if (r.seq < cmd.seq) {
                    continue; // discard stale response from earlier timed-out op
                }
                if (r.seq != cmd.seq) {
                    record_rpc_error_locked(cmd.opcode, r.status, false);
                    disconnect_locked(false);
                    return false;
                }
                const auto t1 = std::chrono::steady_clock::now();
                const uint64_t ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                rtt_.record(bucket, ns);
                if (w154c_pacing_.any_enabled()) {
                    const double rtt_us = static_cast<double>(ns) * 1e-3;
                    const double now_us = static_cast<double>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count()) * 1e-3;
                    const uint64_t wire_bytes =
                        static_cast<uint64_t>(cmd.payload_bytes) + sizeof(cmd) + sizeof(r);
                    w154c_pacing_.observe_rpc(classify_opcode_w154c(cmd.opcode), wire_bytes, rtt_us, now_us);
                }
                if (bucket != RttBucket::Handshake)
                    remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                rsp_out = r;
                return true;
            }
            if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                record_rpc_error_locked(cmd.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), false);
                disconnect_locked(false);
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                record_rpc_error_locked(cmd.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), true);
                disconnect_locked(false); // fail closed: instant fallback until safe reconnect
                return false;
            }
            cpu_pause();
        }
    }

    bool stage_append_chunk_locked(
        uint32_t                       slot_id,
        uint32_t                       layer,
        uint32_t                       start_pos,
        uint32_t                       n_tok,
        const uint8_t*                 src_kv,
        const uint8_t*                 src_idx,
        size_t                         kv_row_stride,
        bool                           use_multi,
        hf::pro7_sidecar::Pro7CmdDesc& cmd_out) noexcept
    {
        const uint64_t payload_bytes =
            hf::pro7_sidecar::append_payload_bytes(n_tok, 0u, dual_k8v8_);
        if (payload_bytes > hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes) {
            return false;
        }
        const uint64_t slot_off = alloc_append_slot_locked();
        uint8_t* pay = append_slab_ + slot_off;
        hf::pro7_sidecar::AppendChunkHdr hdr{};
        hdr.n_tok = n_tok;
        hdr.n_skv = 0u;
        std::memcpy(pay, &hdr, sizeof(hdr));

        const uint64_t k4v2_sz =
            hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 64ull);
        const uint64_t idx_sz =
            hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 64ull);
        const uint64_t pin_sz =
            hf::pro7_sidecar::align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);

        uint8_t* dst_kv = pay + sizeof(hdr);
        uint8_t* dst_idx = dst_kv + k4v2_sz;
        uint8_t* dst_pin = dst_idx + idx_sz;

        if (kv_row_stride == hf::pro7_sidecar::kK4V2RowBytes) {
            std::memcpy(dst_kv, src_kv, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kK4V2RowBytes);
        } else if (kv_row_stride == 256) {
            pack_kv256(dst_kv, src_kv, n_tok);
        } else {
            for (uint32_t i = 0; i < n_tok; ++i) {
                std::memcpy(dst_kv + static_cast<size_t>(i) * hf::pro7_sidecar::kK4V2RowBytes,
                            src_kv + static_cast<size_t>(i) * kv_row_stride,
                            hf::pro7_sidecar::kK4V2RowBytes);
            }
        }
        if (k4v2_sz > uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes) {
            std::memset(dst_kv + uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 0,
                        static_cast<size_t>(k4v2_sz - uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes));
        }

        std::memcpy(dst_idx, src_idx, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kIdxI4RowBytes);
        if (idx_sz > uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes) {
            std::memset(dst_idx + uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 0,
                        static_cast<size_t>(idx_sz - uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes));
        }
        std::memset(dst_pin, 0, static_cast<size_t>(pin_sz));

        cmd_out = hf::pro7_sidecar::Pro7CmdDesc{};
        cmd_out.seq = next_seq_++;
        cmd_out.payload_offset = slot_off;
        cmd_out.payload_bytes = static_cast<uint32_t>(payload_bytes);
        cmd_out.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(layer, slot_id) : layer;
        cmd_out.step = ++step_counter_;
        cmd_out.n_tokens = n_tok;
        cmd_out.past_len = start_pos;
        cmd_out.flags = (dual_k8v8_ ? hf::pro7_sidecar::kPro7FlagDualK8v8 : 0u) |
                        (use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u);
        cmd_out.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk);
        cmd_out.aux = 0u;
        cmd_out.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd_out);
        return true;
    }

    // Wave-110B: Push cmd1 + cmd2 back-to-back onto the 64-deep FIFO SPSC command ring, then
    // await rsp1 followed by rsp2 (always draining rsp2 even if rsp1.status != Ok so the ring
    // never retains an orphaned response).
    bool send_pipelined_pair_locked(
        const hf::pro7_sidecar::Pro7CmdDesc& cmd1,
        hf::pro7_sidecar::Pro7RspDesc&       rsp1_out,
        RttBucket                            bucket1,
        uint32_t                             timeout1_ms,
        const hf::pro7_sidecar::Pro7CmdDesc& cmd2,
        hf::pro7_sidecar::Pro7RspDesc&       rsp2_out,
        RttBucket                            bucket2,
        uint32_t                             timeout2_ms,
        bool&                                got_rsp1_out,
        bool&                                got_rsp2_out) noexcept
    {
        got_rsp1_out = false;
        got_rsp2_out = false;
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline1 = t0 + std::chrono::milliseconds(timeout1_ms);
        // Wave-120 B: publish the Append opcode of the pipelined pair (Decode follows on the ring).
        const hf::nemochonk::w120sig::Pro7InflightGuard w120_inflight{cmd1.opcode};

        auto push_cmd = [&](const hf::pro7_sidecar::Pro7CmdDesc& c,
                            std::chrono::steady_clock::time_point dl) noexcept -> bool {
            while (!publish_cmd(c)) {
                if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                    hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                    record_rpc_error_locked(c.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), false);
                    disconnect_locked(false);
                    return false;
                }
                if (std::chrono::steady_clock::now() >= dl) {
                    remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                    record_rpc_error_locked(c.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), true);
                    disconnect_locked(false);
                    return false;
                }
                cpu_pause();
            }
            return true;
        };

        auto wait_rsp = [&](const hf::pro7_sidecar::Pro7CmdDesc& c,
                            hf::pro7_sidecar::Pro7RspDesc& out_r,
                            RttBucket bkt,
                            std::chrono::steady_clock::time_point t_start,
                            std::chrono::steady_clock::time_point dl,
                            std::chrono::steady_clock::time_point& t_done_out) noexcept -> bool {
            const bool is_append =
                (c.opcode == static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk));
            const uint64_t rsp_slab_bytes = is_append
                ? hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabBytes
                : hf::pro7_sidecar::Pro7ShmLayout::kQoSlabBytes;
            while (true) {
                hf::pro7_sidecar::Pro7RspDesc r{};
                if (rsp_ring_->try_pop(r)) {
                    if (!hf::pro7_sidecar::validate_rsp(r, rsp_slab_bytes) ||
                        (is_append && r.payload_bytes != 0u)) {
                        record_rpc_error_locked(c.opcode, r.status, false);
                        disconnect_locked(false);
                        return false;
                    }
                    if (r.seq < c.seq) {
                        continue; // discard stale response from earlier timed-out op
                    }
                    if (r.seq != c.seq) {
                        record_rpc_error_locked(c.opcode, r.status, false);
                        disconnect_locked(false);
                        return false;
                    }
                    t_done_out = std::chrono::steady_clock::now();
                    const uint64_t ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t_done_out - t_start).count());
                    rtt_.record(bkt, ns);
                    if (w154c_pacing_.any_enabled()) {
                        const double rtt_us = static_cast<double>(ns) * 1e-3;
                        const double now_us = static_cast<double>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(t_done_out.time_since_epoch()).count()) * 1e-3;
                        const uint64_t wire_bytes =
                            static_cast<uint64_t>(c.payload_bytes) + sizeof(c) + sizeof(r);
                        w154c_pacing_.observe_rpc(classify_opcode_w154c(c.opcode), wire_bytes, rtt_us, now_us);
                    }
                    if (bkt != RttBucket::Handshake) {
                        remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                    }
                    out_r = r;
                    return true;
                }
                if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                    hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                    record_rpc_error_locked(c.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), false);
                    disconnect_locked(false);
                    return false;
                }
                if (std::chrono::steady_clock::now() >= dl) {
                    remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                    record_rpc_error_locked(c.opcode, static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::InternalErr), true);
                    disconnect_locked(false);
                    return false;
                }
                cpu_pause();
            }
        };

        // 1. Push BOTH commands back-to-back (0 wait between cmd1 and cmd2).
        if (!push_cmd(cmd1, deadline1)) return false;
        if (!push_cmd(cmd2, deadline1)) return false;

        // 2. Wait for rsp1 (AppendKvChunk), then ALWAYS wait/drain rsp2 (DsaDecodeStep).
        std::chrono::steady_clock::time_point t1{};
        if (!wait_rsp(cmd1, rsp1_out, bucket1, t0, deadline1, t1)) return false;
        got_rsp1_out = true;

        std::chrono::steady_clock::time_point t2{};
        const auto deadline2 = t1 + std::chrono::milliseconds(timeout2_ms);
        if (!wait_rsp(cmd2, rsp2_out, bucket2, t1, deadline2, t2)) return false;
        got_rsp2_out = true;
        return true;
    }

    void disconnect_locked(bool send_shutdown) noexcept {
#if defined(__linux__)
        if (send_shutdown && connected_.load(std::memory_order_relaxed) && cmd_ring_ && hdr_) {
            hf::pro7_sidecar::Pro7CmdDesc stop{};
            stop.seq = next_seq_++;
            stop.layer = hf::pro7_sidecar::kLayerAll;
            stop.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::Shutdown);
            stop.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(stop);
            (void)publish_cmd(stop);
        }
        if (shm_ptr_) {
            ::munmap(shm_ptr_, shm_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
#else
        (void)send_shutdown;
#endif
        connected_.store(false, std::memory_order_release);
        fd_ = -1;
        shm_ptr_ = nullptr;
        shm_bytes_ = 0u;
        hdr_ = nullptr;
        cmd_ring_ = nullptr;
        rsp_ring_ = nullptr;
        qo_slab_ = nullptr;
        append_slab_ = nullptr;
        arena_bytes_ = 0ull;
        dual_k8v8_ = false;
        sidecar_caps_.store(0u, std::memory_order_relaxed);
        repo_active_layers_.store(0, std::memory_order_release);
        repo_capacity_ = 0;
        repo_ = {};
        num_slots_.store(1u, std::memory_order_relaxed);
        slot_stride_.store(0ull, std::memory_order_relaxed);
        layer_past_len_.fill(0u);
        for (auto& sl : slot_layer_past_len_) sl.fill(0u);
    }

    static w154c::Pro7RpcKind classify_opcode_w154c(uint16_t opcode) noexcept {
        using Op = hf::pro7_sidecar::Pro7Opcode;
        switch (static_cast<Op>(opcode)) {
            case Op::AppendKvChunk:
                return w154c::Pro7RpcKind::Append;
            case Op::DsaDecodeStep:
            case Op::DsaDecodeRolmR2:
            case Op::DsaDecodeBatchSlots:
            case Op::DsaDecodeSlotwise:
            case Op::ShadowHeadSparse512:
            case Op::ShadowHeadAsyncAlarm:
            case Op::FouB4BranchScoreAndDecide:
            case Op::LiveMemKeyScan:
            case Op::LiveMemSidebandLse:
                return w154c::Pro7RpcKind::Decode;
            case Op::DiffCacheKvRefresh:
                return w154c::Pro7RpcKind::DiffCache;
            case Op::DsaPrefillChunk:
                return w154c::Pro7RpcKind::Prefill;
            case Op::ResetSeq:
            case Op::PingRttBench:
            case Op::Shutdown:
            case Op::ConfigureSlots:
                return w154c::Pro7RpcKind::Control;
            default:
                return w154c::Pro7RpcKind::Other;
        }
    }

    mutable std::mutex mu_;
    w154c::Pro7PacingObserver w154c_pacing_{};
    hf::pro7_sidecar::Pro7RepoSlabMeta repo_{};
    hf::pro7_sidecar::Pro7BcbdTombstoneOverlay repo_tomb_{};
    uint32_t repo_n_spans_ = 0;
    uint32_t repo_capacity_ = 0;
    bool repo_rebased_ = false;
    bool repo_acquired_ = false;
    std::atomic<uint32_t> repo_active_layers_{0};
    std::atomic<bool>     connected_{false};
    std::atomic<uint64_t> max_tokens_{0};
    std::atomic<uint32_t> k_pro_{0};
    std::atomic<uint64_t> remote_tokens_{0};
    std::atomic<uint64_t> remote_calls_{0};
    std::atomic<uint64_t> remote_timeouts_{0};
    std::atomic<uint64_t> fallback_count_{0};
    Pro7RttCounters rtt_;
    std::atomic<uint64_t> append_tokens_{0};
    std::atomic<uint64_t> reconnect_count_{0};
    std::atomic<uint32_t> num_slots_{1};
    std::atomic<uint64_t> slot_stride_{0};
    std::atomic<uint32_t> sidecar_caps_{0};
    std::atomic<uint64_t> batch_slot_calls_{0};
    std::atomic<uint64_t> prefill_offload_calls_{0};
    std::atomic<uint64_t> rolm_r2_calls_{0};
    std::atomic<uint32_t> last_error_opcode_{0};
    std::atomic<uint32_t> last_error_status_{0};
    std::atomic<bool>     last_error_timed_out_{false};
    std::atomic<uint64_t> shadow_head_calls_{0};
    std::atomic<uint64_t> fou_b4_calls_{0};
    std::atomic<uint64_t> livemem_probe_calls_{0};
    std::atomic<uint64_t> livemem_attn_calls_{0};
    // Wave-152-B: Op 20 Diff-Cache-KV client-side stats (all relaxed; published via diffcache_stats()/stats()).
    std::atomic<uint64_t> diffcache_calls_{0};
    std::atomic<uint64_t> diffcache_tokens_refreshed_{0};
    std::atomic<uint64_t> diffcache_bytes_saved_vs_full_{0};
    std::atomic<uint64_t> diffcache_fallbacks_{0};
    std::atomic<uint64_t> diffcache_bytes_patched_{0};
    std::atomic<uint64_t> diffcache_border_calls_{0};
    std::atomic<uint64_t> diffcache_rejected_local_{0};

    int                                         fd_ = -1;
    uint8_t*                                    shm_ptr_ = nullptr;
    size_t                                      shm_bytes_ = 0u;
    hf::pro7_sidecar::Pro7ShmHeader*            hdr_ = nullptr;
    hf::pro7_sidecar::Pro7CmdRing*              cmd_ring_ = nullptr;
    hf::pro7_sidecar::Pro7RspRing*              rsp_ring_ = nullptr;
    uint8_t*                                    qo_slab_ = nullptr;
    uint8_t*                                    append_slab_ = nullptr;
    uint64_t                                    arena_bytes_ = 0ull;
    bool                                        dual_k8v8_ = false;
    uint32_t                                    timeout_ms_ = kDefaultTimeoutMs;
    uint32_t                                    append_timeout_ms_ = kDefaultAppendTimeoutMs;
    uint32_t                                    configured_num_slots_ = 1u;
    std::string                                 last_shm_name_;
    uint64_t                                    next_seq_ = 1ull;
    uint32_t                                    step_counter_ = 0u;
    uint64_t                                    qo_slot_ = 0u;
    uint64_t                                    append_slot_ = 0u;
    std::array<uint32_t, hf::pro7_sidecar::kDsaLayers> layer_past_len_{};
    std::array<std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
        slot_layer_past_len_{};

    // ---- Wave-118-A lazy truncate state (all guarded by mu_) ----
    static constexpr uint8_t kLazyPend  = 1u; // deferred; no overwriting append reached the frontier yet
    static constexpr uint8_t kLazyStash = 2u; // sidecar top-K stash not invalidated / not re-stashed yet
    static constexpr uint8_t kLazyTail  = 4u; // Box64 meta beyond the frontier not zeroed
    bool     lazy_truncate_enabled_ = false;
    uint32_t lazy_dirty_count_ = 0u;          // # of (slot, layer) with non-zero bits; 0 => fast path
    std::array<std::array<uint8_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
        lazy_bits_{};
    std::array<std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
        lazy_target_{};                       // min deferred truncate target (> 0) since last clean
    std::array<std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
        lazy_hi_{};                           // max pre-truncate frontier: stale Box64 lives in [F, hi)
    std::atomic<bool>     lazy_enabled_pub_{false};
    std::atomic<uint64_t> lazy_deferred_{0};
    std::atomic<uint64_t> lazy_folded_{0};
    std::atomic<uint64_t> lazy_flushed_{0};

    void lazy_set_bits_locked(uint32_t s, uint32_t l, uint8_t bits) noexcept {
        uint8_t& b = lazy_bits_[s][l];
        if (b == 0u && bits != 0u) ++lazy_dirty_count_;
        b = static_cast<uint8_t>(b | bits);
    }
    void lazy_clear_bits_locked(uint32_t s, uint32_t l, uint8_t bits) noexcept {
        uint8_t& b = lazy_bits_[s][l];
        if (b == 0u) return;
        b = static_cast<uint8_t>(b & ~bits);
        if (b == 0u) {
            --lazy_dirty_count_;
            lazy_target_[s][l] = 0u;
            lazy_hi_[s][l] = 0u;
        }
    }
    void lazy_clear_all_locked() noexcept {
        for (auto& sl : lazy_bits_) sl.fill(0u);
        for (auto& sl : lazy_target_) sl.fill(0u);
        for (auto& sl : lazy_hi_) sl.fill(0u);
        lazy_dirty_count_ = 0u;
    }
    // Host-side mirror of an eager ResetSeq(slot s, kLayerAll, clamped > 0) + dirty marking.
    void lazy_defer_slot_locked(uint32_t s, uint32_t clamped) noexcept {
        for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) {
            auto& slp = slot_layer_past_len_[s][l];
            lazy_hi_[s][l] = std::max(lazy_hi_[s][l], slp);
            slp = std::min(slp, clamped);
            const uint32_t prev_t = lazy_target_[s][l];
            lazy_set_bits_locked(s, l, static_cast<uint8_t>(kLazyPend | kLazyStash | kLazyTail));
            lazy_target_[s][l] = (prev_t == 0u) ? clamped : std::min(prev_t, clamped);
        }
    }
    // Eager-equivalent flush: per-layer ResetSeq at the client-mirrored frontier. Observable
    // state afterwards (stash gen = 0, Box64 validity of every readable block, slot_layer_past_len)
    // equals the eager ResetSeq(new_len) + subsequent appends sequence.
    bool lazy_flush_locked(uint32_t s, uint32_t l) noexcept {
        if (lazy_bits_[s][l] == 0u) return true;
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        const uint64_t stride = slot_stride_.load(std::memory_order_relaxed);
        if (s >= n_slots) {  // slot no longer configured: ConfigureSlots reset it already
            lazy_clear_bits_locked(s, l, 0xFFu);
            return true;
        }
        const bool use_multi = (n_slots > 1u || s > 0u);
        if (use_multi && !supports_multi_slot_locked()) return false;
        auto flush_pos = [&](uint32_t li) noexcept -> uint64_t {
            uint64_t p = slot_layer_past_len_[s][li];
            if (p == 0u) p = lazy_target_[s][li];  // never a pos=0 full reset (would drop SKV pins)
            return (p > stride) ? stride : p;
        };
        const uint64_t pos = flush_pos(l);
        if (pos == 0u) {
            lazy_clear_bits_locked(s, l, 0xFFu);
            return true;
        }
        // Coalesce: when every layer of slot s still has a stale stash (so resetting it is exact)
        // and the same flush position, one kLayerAll ResetSeq == 8 per-layer ResetSeq(pos)
        // (same RPC count as the eager path).
        bool all_layers = true;
        for (uint32_t li = 0u; li < hf::pro7_sidecar::kDsaLayers && all_layers; ++li) {
            all_layers = (lazy_bits_[s][li] & kLazyStash) != 0u && (flush_pos(li) == pos);
        }
        const uint32_t tgt_layer = all_layers ? hf::pro7_sidecar::kLayerAll : l;
        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = 0u;
        cmd.layer = use_multi ? hf::pro7_sidecar::pack_layer_slot(tgt_layer, s) : tgt_layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = 0u;
        cmd.past_len = static_cast<uint32_t>(pos);
        cmd.flags = use_multi ? hf::pro7_sidecar::kPro7FlagMultiSlot : 0u;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::ResetSeq);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);
        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, RttBucket::Control, append_timeout_ms_)) {
            return false;
        }
        if (rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            record_rpc_error_locked(cmd.opcode, rsp.status, false);
            return false;
        }
        if (all_layers) {
            for (uint32_t li = 0u; li < hf::pro7_sidecar::kDsaLayers; ++li) lazy_clear_bits_locked(s, li, 0xFFu);
        } else {
            lazy_clear_bits_locked(s, l, 0xFFu);
        }
        lazy_flushed_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    bool lazy_flush_all_locked() noexcept {
        for (uint32_t s = 0u; s < hf::pro7_sidecar::kMaxPro7Slots; ++s) {
            for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) {
                if (lazy_bits_[s][l] != 0u && !lazy_flush_locked(s, l)) return false;
            }
        }
        return true;
    }
    // Read of (s, l) with visibility [0, vis_end). needs_stash: op reuses the top-K stash.
    bool lazy_prepare_read_locked(uint32_t s, uint32_t l, uint32_t vis_end, bool needs_stash) noexcept {
        if (lazy_dirty_count_ == 0u) return true;
        if (s >= hf::pro7_sidecar::kMaxPro7Slots || l >= hf::pro7_sidecar::kDsaLayers) return true;
        const uint8_t b = lazy_bits_[s][l];
        if (b == 0u) return true;
        const uint32_t F = slot_layer_past_len_[s][l];
        const bool need = (b & kLazyPend) != 0u ||
                          (needs_stash && (b & kLazyStash) != 0u) ||
                          ((b & kLazyTail) != 0u && vis_end > F && F < lazy_hi_[s][l]);
        return need ? lazy_flush_locked(s, l) : true;
    }
    // Append of [a, a + n) to (s, l), optionally paired with a read up to vis_end.
    // Sets fold_end > 0 when the append will fold the pending truncate once rows up to
    // fold_end are committed; flushes first when folding is not provably exact.
    bool lazy_prepare_append_locked(uint32_t s, uint32_t l, uint32_t a, uint32_t n,
                                    uint32_t vis_end, uint32_t& fold_end) noexcept {
        fold_end = 0u;
        if (lazy_dirty_count_ == 0u) return true;
        const uint8_t b = lazy_bits_[s][l];
        if ((b & (kLazyPend | kLazyTail)) == 0u) return true;  // stash-only: appends never read it
        const uint32_t F = slot_layer_past_len_[s][l];
        const uint64_t end = uint64_t{a} + uint64_t{n};
        const bool contiguous = (a <= F) && n > 0u;
        const bool fold = contiguous && (b & kLazyPend) != 0u && end >= F;
        const uint64_t F2 = contiguous ? std::max<uint64_t>(F, end) : F;
        const bool need = !contiguous ||
                          ((b & kLazyPend) != 0u && !fold && vis_end > 0u) ||
                          ((b & kLazyTail) != 0u && uint64_t{vis_end} > F2 && F2 < lazy_hi_[s][l]);
        if (need) return lazy_flush_locked(s, l);
        if (fold) fold_end = std::max<uint32_t>(F, 1u);
        return true;
    }
    void lazy_commit_fold_locked(uint32_t s, uint32_t l, uint32_t committed_end, uint32_t& fold_end) noexcept {
        if (lazy_dirty_count_ == 0u) return;
        if (fold_end != 0u && committed_end >= fold_end) {
            fold_end = 0u;
            if ((lazy_bits_[s][l] & kLazyPend) != 0u) {
                lazy_clear_bits_locked(s, l, kLazyPend);
                lazy_folded_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        // Tail self-heal: contiguous appends (from <= new_len) have now touched every Box64 block
        // in [new_len, hi), so each is either rebuilt bit-identically or Mutable (invalid) exactly
        // as after the eager ResetSeq. Nothing stale remains readable.
        const uint8_t b = lazy_bits_[s][l];
        if ((b & kLazyTail) != 0u && (b & kLazyPend) == 0u &&
            slot_layer_past_len_[s][l] >= lazy_hi_[s][l]) {
            lazy_clear_bits_locked(s, l, kLazyTail);
        }
    }
    void lazy_note_stash_refresh_locked(uint32_t s, uint32_t l, uint32_t eff_flags) noexcept {
        if (lazy_dirty_count_ == 0u || (eff_flags & hf::pro7_sidecar::kPro7FlagStashTopk) == 0u) return;
        if (s >= hf::pro7_sidecar::kMaxPro7Slots || l >= hf::pro7_sidecar::kDsaLayers) return;
        lazy_clear_bits_locked(s, l, kLazyStash);
    }
    // Eager ResetSeq(kLayerAll, slot_sel, pos): subsumes pendings with pos == 0 or pos <= frontier.
    bool lazy_prepare_eager_reset_locked(uint32_t slot_sel, uint32_t pos) noexcept {
        if (lazy_dirty_count_ == 0u) return true;
        for (uint32_t s = 0u; s < hf::pro7_sidecar::kMaxPro7Slots; ++s) {
            if (slot_sel != hf::pro7_sidecar::kSlotAll && s != slot_sel) continue;
            for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) {
                if ((lazy_bits_[s][l] & (kLazyPend | kLazyTail)) == 0u) continue;  // stash: subsumed
                if (pos != 0u && pos > slot_layer_past_len_[s][l] && !lazy_flush_locked(s, l)) return false;
            }
        }
        return true;
    }
    void lazy_commit_eager_reset_locked(uint32_t slot_sel) noexcept {
        if (lazy_dirty_count_ == 0u) return;
        const uint32_t n_slots = num_slots_.load(std::memory_order_relaxed);
        for (uint32_t s = 0u; s < hf::pro7_sidecar::kMaxPro7Slots; ++s) {
            if (slot_sel != hf::pro7_sidecar::kSlotAll && s != slot_sel) continue;
            if (slot_sel == hf::pro7_sidecar::kSlotAll && s >= n_slots) continue;
            for (uint32_t l = 0u; l < hf::pro7_sidecar::kDsaLayers; ++l) lazy_clear_bits_locked(s, l, 0xFFu);
        }
    }
};

} // namespace pro7_ipc
} // namespace nemochonk
} // namespace hf
