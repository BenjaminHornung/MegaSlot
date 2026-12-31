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

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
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
              hf::pro7_sidecar::kMaxDecodeM == 8u,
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
};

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
};

struct BatchSlotEffectiveCapPlan {
    int  max_admissible_cap    = 0; // max token count allowed before throwing
    int  active_phys_stride    = 0; // physical row stride AFTER any required spill
    bool needs_multislot_spill = false;
    bool admissible            = false;
};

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

        uint32_t off = 0u;
        while (off < count) {
            const uint32_t n_tok = std::min<uint32_t>(count - off, kMaxAppendChunkTokens);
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

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* req_ptr = qo_slab_ + qo_off;
        uint8_t* dst_qa = req_ptr;
        uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(M);
        uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(M);

        for (size_t i = 0; i < q_attn_elems; ++i) {
            const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_f32[i]);
            std::memcpy(dst_qa + i * sizeof(uint16_t), &h, sizeof(uint16_t));
        }

        const size_t q_idx_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        if (query_idx_f32) {
            for (size_t i = 0; i < q_idx_elems; ++i) {
                const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_idx_f32[i]);
                std::memcpy(dst_qi + i * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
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
        if (out_stash_gen && (eff_flags & hf::pro7_sidecar::kPro7FlagStashTopk) != 0u) {
            *out_stash_gen = static_cast<uint32_t>(rsp.reserved & 0xFFFFFFFFull);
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
            for (size_t i = 0; i < kQRow; ++i) {
                const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(q.query_f32[i]);
                std::memcpy(dst_qa + (qi * kQRow + i) * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
            if (q.query_idx_f32) {
                for (size_t i = 0; i < kIdxRow; ++i) {
                    const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(q.query_idx_f32[i]);
                    std::memcpy(dst_qi + (qi * kIdxRow + i) * sizeof(uint16_t), &h, sizeof(uint16_t));
                }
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
        for (size_t i = 0; i < static_cast<size_t>(n_queries) * kQRow; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, src_o + i * sizeof(uint16_t), sizeof(uint16_t));
            const float f = hf::pro7_sidecar::pro7_fp16_to_f32(h);
            if (!std::isfinite(f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            tmp_o[i] = f;
        }
        for (uint32_t qi = 0u; qi < n_queries; ++qi) {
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

        constexpr uint32_t kTileM = hf::pro7_sidecar::kMaxDecodeM; // 8 rows per RPC (73.7 KiB <= 140 KiB slot)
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
            for (size_t i = 0; i < static_cast<size_t>(tm) * kQRow; ++i) {
                const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(src_qa[i]);
                std::memcpy(dst_qa + i * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
            for (size_t i = 0; i < static_cast<size_t>(tm) * kIdxRow; ++i) {
                const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(src_qi[i]);
                std::memcpy(dst_qi + i * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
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
        update_remote_tokens_locked();
        return true;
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
        const uint64_t qcalls = query_calls_.load(std::memory_order_relaxed);
        const uint64_t sum_q_ns = sum_rtt_ns_.load(std::memory_order_relaxed);
        const uint64_t acalls = append_calls_.load(std::memory_order_relaxed);
        const uint64_t sum_a_ns = sum_append_rtt_ns_.load(std::memory_order_relaxed);
        s.query_calls = qcalls;
        s.avg_query_rtt_us = (qcalls > 0u) ? (static_cast<double>(sum_q_ns) * 1.0e-3 / static_cast<double>(qcalls)) : 0.0;
        s.append_calls = acalls;
        s.append_tokens = append_tokens_.load(std::memory_order_relaxed);
        s.avg_append_rtt_us = (acalls > 0u) ? (static_cast<double>(sum_a_ns) * 1.0e-3 / static_cast<double>(acalls)) : 0.0;
        s.avg_rtt_us = (qcalls > 0u) ? s.avg_query_rtt_us : s.avg_append_rtt_us;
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
        return s;
    }

    void record_fallback() noexcept {
        fallback_count_.fetch_add(1u, std::memory_order_relaxed);
    }

private:
    enum class RttBucket : uint8_t { Handshake = 0, Control = 1, Query = 2, Append = 3 };

    bool supports_multi_slot_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapMultiSlot) != 0u;
    }
    bool supports_rolm_r2_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapRolmR2) != 0u;
    }
    bool supports_prefill_offload_locked() const noexcept {
        return (sidecar_caps_.load(std::memory_order_relaxed) & hf::pro7_sidecar::kPro7CapPrefillOffload) != 0u;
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
        for (size_t i = 0; i < q_attn_elems; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, src_o + i * sizeof(uint16_t), sizeof(uint16_t));
            const float f = hf::pro7_sidecar::pro7_fp16_to_f32(h);
            if (!std::isfinite(f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            out_o_f32[i] = f;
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
        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* dst_qa = qo_slab_ + qo_off;
        const size_t q_attn_elems =
            static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        for (size_t i = 0; i < q_attn_elems; ++i) {
            const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_f32[i]);
            std::memcpy(dst_qa + i * sizeof(uint16_t), &h, sizeof(uint16_t));
        }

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

    bool send_and_wait_locked(
        const hf::pro7_sidecar::Pro7CmdDesc& cmd,
        hf::pro7_sidecar::Pro7RspDesc&       rsp_out,
        RttBucket                            bucket,
        uint32_t                             wait_timeout_ms) noexcept
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::milliseconds(wait_timeout_ms);

        while (!cmd_ring_->try_push(cmd)) {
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
                    (cmd.opcode == static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk));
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
                if (bucket == RttBucket::Query) {
                    sum_rtt_ns_.fetch_add(ns, std::memory_order_relaxed);
                    query_calls_.fetch_add(1u, std::memory_order_relaxed);
                    remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                } else if (bucket == RttBucket::Append) {
                    sum_append_rtt_ns_.fetch_add(ns, std::memory_order_relaxed);
                    append_calls_.fetch_add(1u, std::memory_order_relaxed);
                    remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                } else if (bucket == RttBucket::Control) {
                    remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                }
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

    void disconnect_locked(bool send_shutdown) noexcept {
#if defined(__linux__)
        if (send_shutdown && connected_.load(std::memory_order_relaxed) && cmd_ring_ && hdr_) {
            hf::pro7_sidecar::Pro7CmdDesc stop{};
            stop.seq = next_seq_++;
            stop.layer = hf::pro7_sidecar::kLayerAll;
            stop.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::Shutdown);
            stop.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(stop);
            (void)cmd_ring_->try_push(stop);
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
        num_slots_.store(1u, std::memory_order_relaxed);
        slot_stride_.store(0ull, std::memory_order_relaxed);
        layer_past_len_.fill(0u);
        for (auto& sl : slot_layer_past_len_) sl.fill(0u);
    }

    mutable std::mutex mu_;
    std::atomic<bool>     connected_{false};
    std::atomic<uint64_t> max_tokens_{0};
    std::atomic<uint32_t> k_pro_{0};
    std::atomic<uint64_t> remote_tokens_{0};
    std::atomic<uint64_t> remote_calls_{0};
    std::atomic<uint64_t> remote_timeouts_{0};
    std::atomic<uint64_t> fallback_count_{0};
    std::atomic<uint64_t> sum_rtt_ns_{0};
    std::atomic<uint64_t> query_calls_{0};
    std::atomic<uint64_t> append_calls_{0};
    std::atomic<uint64_t> append_tokens_{0};
    std::atomic<uint64_t> sum_append_rtt_ns_{0};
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
};

} // namespace pro7_ipc
} // namespace nemochonk
} // namespace hf
