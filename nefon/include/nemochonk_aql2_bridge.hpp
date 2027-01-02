#pragma once
// ============================================================================
// Wave-81 Track 2: Zero-Sync 1Q AQL-2 Bridge, 8-Bank done_bank Wave Remapper,
// Process-Shared HsaReplayQueue Pool, Dirty-Flagged Kernarg Slab, and
// 2-Phase Adaptive HSA Wait.
//
// Zero-dependency C++20 standalone header implementing Section 1 of:
//   CARBON_AQL_ZEROSYNC_AND_SUB6MS.md
//
// Targets gfx1100 (RX 7900 XTX, ROCm 10.4) 1-Queue AQL-2 (Tier2Coalesced).
// Compiles cleanly on pure CPU (no HIP/HSA headers required) and provides
// identical wire layouts to nemochonk_aql_replay.hpp for direct drop-in wiring.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nemochonk_w151_a_aql2_async_and_shutdown.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hf {
namespace nemochonk {
namespace aql2_w81 {

// ============================================================================
// 0. Hardware & Protocol Constants
// ============================================================================

inline constexpr uint32_t kSplitkDoneBanks = 8u;
inline constexpr uint32_t kSplitkMaxBlk128 = 4096u;
inline constexpr uint32_t kSplitkBankAlignBytes = 128u;
inline constexpr uint32_t kKernargAlignment = 64u;
inline constexpr uint32_t kMinRingCapacity = 4096u;
inline constexpr uint32_t kDefaultB4RingCapacity = 8192u;
inline constexpr uint32_t kMaxConfiguredRingCapacity = 32768u;
inline constexpr uint32_t kInvalidKernargOffset = std::numeric_limits<uint32_t>::max();

inline constexpr size_t kBridgePageBytes = 4096u;
inline constexpr size_t kBridgeCachelineIsoBytes = 128u;
inline constexpr int kMaxBridgeVerifyM = 16;
inline constexpr int kMaxBridgeDraftPairs = 8; // 8x {int32_t tok, float prob} = 16 uint32_t
inline constexpr int kMaxBridgeV4MaskBytes = 64;

inline constexpr uint64_t kDefaultWaitTimeoutNs = 2'000'000'000ULL;
inline constexpr uint64_t kDefaultDraftActiveWindowNs = 350'000ULL;       // 350 us
inline constexpr uint64_t kDefaultV3DraftActiveWindowNs = 750'000ULL;     // 750 us
inline constexpr uint64_t kDefaultLongGraphThresholdNs = 400'000ULL;      // 400 us
inline constexpr uint64_t kDefaultVerifyTailMarginNs = 220'000ULL;        // 220 us
inline constexpr uint64_t kDefaultVerifyActiveCapNs = 350'000ULL;         // 350 us
inline constexpr uint64_t kDefaultMinEmaNs = 50'000ULL;                   // 50 us
inline constexpr uint64_t kDefaultMaxEmaNs = 100'000'000ULL;              // 100 ms

// Cacheline-padded bank container mirroring g_exl3_splitk_done[8][4096].
// Note: 4096 * sizeof(unsigned int) == 16384 B (exact multiple of 128 B).
// Explicit alignas(128) guarantees bank 0 starts on a 128B boundary so no two
// banks ever share a 64B or 128B gfx1100 GL2 cacheline sector.
struct alignas(kSplitkBankAlignBytes) SplitkDoneBank {
    unsigned int slots[kSplitkMaxBlk128] = {};
};
static_assert(alignof(SplitkDoneBank) == 128u);
static_assert((sizeof(SplitkDoneBank) % 128u) == 0u);
static_assert(sizeof(SplitkDoneBank) == 16384u);

// Mirrors HSA AQL packet enums/headers in nemochonk_aql_replay.hpp.
enum class AqlPacketType : uint8_t {
    VendorSpecific = 0,
    Invalid = 1,
    KernelDispatch = 2,
    BarrierAnd = 3,
    AgentDispatch = 4,
    BarrierOr = 5,
};

enum class AqlFenceScope : uint8_t {
    None = 0,
    Agent = 1,
    System = 2,
};

enum class WaitState : uint8_t {
    Blocked = 0, // HSA_WAIT_STATE_BLOCKED (/dev/kfd event sleep)
    Active = 1,  // HSA_WAIT_STATE_ACTIVE (low-latency user-space spin)
};

enum class GraphKind : uint8_t {
    Verify = 0,
    M1 = 1,
    MacroR2 = 2,
    Draft = 3,
    DraftV3Chain = 4,
    BatchDecode = 5,
    Count = 6,
};

inline constexpr uint16_t kHeaderTypeShift = 0;
inline constexpr uint16_t kHeaderTypeMask = 0x00FFu;
inline constexpr uint16_t kHeaderBarrierShift = 8;
inline constexpr uint16_t kHeaderBarrierMask = 0x0100u;
inline constexpr uint16_t kHeaderAcquireShift = 9;
inline constexpr uint16_t kHeaderAcquireMask = 0x0600u;
inline constexpr uint16_t kHeaderReleaseShift = 11;
inline constexpr uint16_t kHeaderReleaseMask = 0x1800u;

constexpr uint16_t make_aql_header(AqlPacketType type,
                                   bool barrier,
                                   AqlFenceScope acquire,
                                   AqlFenceScope release) noexcept {
    return static_cast<uint16_t>(
        (static_cast<uint16_t>(type) << kHeaderTypeShift) |
        (barrier ? kHeaderBarrierMask : 0u) |
        (static_cast<uint16_t>(acquire) << kHeaderAcquireShift) |
        (static_cast<uint16_t>(release) << kHeaderReleaseShift));
}

constexpr AqlPacketType header_type(uint16_t header) noexcept {
    return static_cast<AqlPacketType>((header & kHeaderTypeMask) >> kHeaderTypeShift);
}

constexpr bool header_barrier(uint16_t header) noexcept {
    return (header & kHeaderBarrierMask) != 0u;
}

constexpr AqlFenceScope header_acquire(uint16_t header) noexcept {
    return static_cast<AqlFenceScope>((header & kHeaderAcquireMask) >> kHeaderAcquireShift);
}

constexpr AqlFenceScope header_release(uint16_t header) noexcept {
    return static_cast<AqlFenceScope>((header & kHeaderReleaseMask) >> kHeaderReleaseShift);
}

constexpr AqlFenceScope max_fence(AqlFenceScope a, AqlFenceScope b) noexcept {
    return static_cast<uint8_t>(a) >= static_cast<uint8_t>(b) ? a : b;
}

struct alignas(64) AqlPacketTemplate {
    uint16_t header = make_aql_header(AqlPacketType::Invalid, false, AqlFenceScope::None, AqlFenceScope::None);
    uint16_t setup = 1u;
    uint16_t workgroup_size_x = 1u;
    uint16_t workgroup_size_y = 1u;
    uint16_t workgroup_size_z = 1u;
    uint16_t reserved0 = 0u;
    uint32_t grid_size_x = 1u;
    uint32_t grid_size_y = 1u;
    uint32_t grid_size_z = 1u;
    uint32_t private_segment_size = 0u;
    uint32_t group_segment_size = 0u;
    uint64_t kernel_object = 0u;
    uint64_t kernarg_address = 0u;
    uint64_t reserved2 = 0u;
    uint64_t completion_signal = 0u;
};
static_assert(sizeof(AqlPacketTemplate) == 64u);
static_assert(alignof(AqlPacketTemplate) == 64u);

struct alignas(64) AqlBarrierAndPacket {
    uint16_t header = make_aql_header(AqlPacketType::Invalid, false, AqlFenceScope::None, AqlFenceScope::None);
    uint16_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
    uint64_t dep_signal[5] = {0u, 0u, 0u, 0u, 0u};
    uint64_t reserved2 = 0u;
    uint64_t completion_signal = 0u;
};
static_assert(sizeof(AqlBarrierAndPacket) == 64u);
static_assert(alignof(AqlBarrierAndPacket) == 64u);

inline AqlPacketTemplate make_barrier_and_template(bool barrier,
                                                   AqlFenceScope acquire,
                                                   AqlFenceScope release,
                                                   uint64_t completion_signal = 0u) noexcept {
    AqlBarrierAndPacket bp{};
    bp.header = make_aql_header(AqlPacketType::BarrierAnd, barrier, acquire, release);
    bp.completion_signal = completion_signal;
    return std::bit_cast<AqlPacketTemplate>(bp);
}

inline void write_combining_sfence() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept {
    if (out == nullptr || align == 0u) return false;
    const uint64_t rem = value % align;
    if (rem == 0u) {
        *out = value;
        return true;
    }
    const uint64_t add = align - rem;
    if (value > std::numeric_limits<uint64_t>::max() - add) return false;
    *out = value + add;
    return true;
}

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x == 0u) return 1u;
    if (x > (1u << 31)) return 0u;
    uint32_t v = x - 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

inline uint32_t compute_required_ring_capacity(uint32_t packet_count) noexcept {
    if (packet_count == 0u || packet_count > (1u << 29)) return 0u;
    const uint32_t cap = next_pow2_u32(packet_count * 2u);
    if (cap == 0u) return 0u;
    return std::max(kMinRingCapacity, cap);
}

inline uint32_t compute_required_ring_capacity_with_min(uint32_t packet_count,
                                                        uint32_t min_ring_capacity) noexcept {
    if (packet_count == 0u || packet_count > (1u << 29)) return 0u;
    if (min_ring_capacity > (1u << 30)) return 0u;
    const uint32_t eff_min = next_pow2_u32(std::max(kMinRingCapacity, min_ring_capacity));
    const uint32_t cap = next_pow2_u32(packet_count * 2u);
    if (eff_min == 0u || cap == 0u) return 0u;
    return std::max(eff_min, cap);
}

inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    return (a > std::numeric_limits<uint64_t>::max() - b)
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

// Overflow-safe ns -> HSA timestamp ticks conversion using 128-bit intermediate.
inline uint64_t ns_to_hsa_ticks(uint64_t ns, uint64_t timestamp_freq_hz) noexcept {
    if (ns == 0u || timestamp_freq_hz == 0u) return 0u;
#if defined(__SIZEOF_INT128__)
    const __uint128_t prod =
        static_cast<__uint128_t>(ns) * static_cast<__uint128_t>(timestamp_freq_hz);
    const __uint128_t ticks = prod / static_cast<__uint128_t>(1'000'000'000ULL);
    if (ticks == 0u) return 1u;
    if (ticks > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ticks);
#else
    const long double ticks =
        (static_cast<long double>(ns) * static_cast<long double>(timestamp_freq_hz)) / 1.0e9L;
    if (ticks < 1.0L) return 1u;
    if (ticks >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ticks);
#endif
}

// Overflow-safe HSA timestamp ticks -> ns conversion (for EMA updates).
inline uint64_t hsa_ticks_to_ns(uint64_t ticks, uint64_t timestamp_freq_hz) noexcept {
    if (ticks == 0u || timestamp_freq_hz == 0u) return 0u;
#if defined(__SIZEOF_INT128__)
    const __uint128_t prod =
        static_cast<__uint128_t>(ticks) * static_cast<__uint128_t>(1'000'000'000ULL);
    const __uint128_t ns = prod / static_cast<__uint128_t>(timestamp_freq_hz);
    if (ns > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ns);
#else
    const long double ns =
        (static_cast<long double>(ticks) * 1.0e9L) / static_cast<long double>(timestamp_freq_hz);
    if (ns >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ns);
#endif
}

// ============================================================================
// 1. Zero-Sync 4-KiB Coherent Bridge Page (NefonAqlBridgePage)
// ============================================================================
// Allocate on GPU with:
//   hipHostMalloc(&h_bridge_, sizeof(NefonAqlBridgePage),
//                 hipHostMallocCoherent | hipHostMallocMapped);
//   hipHostGetDevicePointer(&d_bridge_, h_bridge_, 0);
//
// Memory-ordering contract on gfx1100:
//   H2D: CPU stores h2d.* (or batch_pkt_h2d) -> publish_h2d_fence() -> HSA
//        doorbell store-release -> pkt[0] ACQUIRE=SYSTEM invalidates GPU
//        L0/L1/GL2 before any kernel reads d_bridge_->h2d.
//   D2H: Final reduction kernel writes d2h.* -> trailing BARRIER_AND
//        RELEASE=SYSTEM flushes dirty GL2 lines to host coherent memory
//        BEFORE completion_signal transitions 1 -> 0 -> host
//        hsa_signal_wait_scacquire (acquire_d2h_fence()) -> CPU reads d2h.*.
//
// Strict cacheline ownership: h2d, d2h, batch_pkt_h2d, and turbo_v3_rw each
// occupy distinct 128-byte-aligned regions (2x gfx1100 GL2 sectors) so CPU
// and GPU never false-share a cacheline.
struct alignas(kBridgePageBytes) NefonAqlBridgePage {
    // [Offset 0x000..0x1FF] HOST -> DEVICE Control Region (512 B)
    struct alignas(kBridgeCachelineIsoBytes) HostToDev {
        int32_t  dsa_ctrl[20] = {};         // [0]=past_len, [1..16]=tok_ids[0..15] (M<=16)
        int32_t  mtp_ctrl[4] = {};          // [0]=tok_id, [1]=kv_pos (matches d_mtp_ctrl_)
        int32_t  turbo_v3_ctrl[8] = {};     // Initial 32B snapshot for TurboChip V3 draft
        uint32_t v4_speed_mask[16] = {};    // 64B zeroed by CPU (replaces cudaMemsetAsync)
        float    v4_gate_scalars[32] = {};  // Optional dynamic gate scalars
        int32_t  sample_draft_ids[16] = {}; // Verify GPU-sampler draft IDs
        uint64_t sample_row_seeds[16] = {}; // Verify GPU-sampler per-row RNG seeds

        uint8_t* v4_speed_mask_bytes() noexcept {
            return reinterpret_cast<uint8_t*>(v4_speed_mask);
        }
        const uint8_t* v4_speed_mask_bytes() const noexcept {
            return reinterpret_cast<const uint8_t*>(v4_speed_mask);
        }
    } h2d;

    // [Offset 0x200..0x3FF] DEVICE -> HOST Result Region (512 B)
    struct alignas(kBridgeCachelineIsoBytes) DevToHost {
        int32_t  argmax[16] = {};           // lm_head_tiered_654_argmax_stage2 (M<=16)
        uint32_t draft_pair[16] = {};       // Up to 8x {int32_t tok, float prob}
        int32_t  sample_accepted[16] = {};  // Verify GPU-sampler accepted flags
        int32_t  sample_n_acc = 0;          // Verify GPU-sampler accepted count
        int32_t  turbo_v3_steps_run = 0;    // TurboChip V3 telemetry mirror
        int32_t  turbo_v3_n_emit = 0;       // TurboChip V3 emitted draft count
        int32_t  turbo_v3_stop_flag = 0;    // TurboChip V3 stop flag
        float    turbo_v3_cum_prob = 0.0f;  // TurboChip V3 cumulative survival
        int32_t  reserved0[11] = {};
        int32_t  batch_argmax[16] = {};     // B=2..4 forward_batch_decode argmax output
        uint32_t turbo_v3_pairs[16] = {};   // Up to 8x TurboV3 {tok, prob} output pairs
        int32_t  sample_row_out[32] = {};   // Up to 16x GpuSampleRowOut {int32_t token, int32_t accepted}
    } d2h;

    // [Offset 0x400..0x9FF] HOST -> DEVICE BatchDecodePacket Slot (1536 B)
    // Holds sizeof(NemoChonkEngine::BatchDecodePacket) == 1280 B (padded to 1536 B)
    // for zero-sync B=2..4 forward_batch_decode AQL-2 replay.
    alignas(256) uint8_t batch_pkt_h2d[1536] = {};

    // [Offset 0xA00..0xA7F] GPU-private working state for TurboV3DraftCtrl (128 B)
    // Isolated on its own 128B line so in-place GPU gate updates never false-share h2d.
    alignas(kBridgeCachelineIsoBytes) uint8_t turbo_v3_rw[128] = {};

    // [Offset 0xA80..0xFFF] Reserved page tail (1408 B)
    alignas(kBridgeCachelineIsoBytes) uint8_t reserved_page_tail[1408] = {};

    // ---- Host-side H2D writers (CPU only, before publish_h2d_fence) ----
    bool write_dsa_ctrl(int32_t past_len, const int64_t* tokens, int m, int32_t vocab_size) noexcept {
        if (m < 0 || m > kMaxBridgeVerifyM || (m > 0 && tokens == nullptr)) return false;
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        h2d.dsa_ctrl[0] = past_len;
        for (int i = 0; i < m; ++i) {
            int64_t tid = tokens[i];
            if (vocab_size > 0 && (tid < 0 || tid >= vocab_size)) tid = 0;
            h2d.dsa_ctrl[1 + i] = static_cast<int32_t>(tid);
        }
        return true;
    }

    bool write_mtp_ctrl(int64_t tok_id, int32_t kv_pos, int32_t vocab_size) noexcept {
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        int64_t tid = tok_id;
        if (vocab_size > 0 && (tid < 0 || tid >= vocab_size)) tid = 0;
        h2d.mtp_ctrl[0] = static_cast<int32_t>(tid);
        h2d.mtp_ctrl[1] = kv_pos;
        h2d.mtp_ctrl[2] = 0;
        h2d.mtp_ctrl[3] = 0;
        return true;
    }

    bool write_turbo_v3_ctrl(int64_t tok_in,
                             int32_t kv_pos,
                             int32_t n_emit,
                             float cum_prob,
                             int32_t vocab_size) noexcept {
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        int64_t tid = tok_in;
        if (vocab_size > 0 && (tid < 0 || tid >= vocab_size)) tid = 0;
        h2d.turbo_v3_ctrl[0] = static_cast<int32_t>(tid);
        h2d.turbo_v3_ctrl[1] = kv_pos;
        h2d.turbo_v3_ctrl[2] = 0; // stop_flag
        h2d.turbo_v3_ctrl[3] = n_emit;
        int32_t cum_bits = 0;
        std::memcpy(&cum_bits, &cum_prob, sizeof(int32_t));
        h2d.turbo_v3_ctrl[4] = cum_bits;
        h2d.turbo_v3_ctrl[5] = 0; // steps_run
        h2d.turbo_v3_ctrl[6] = 0;
        h2d.turbo_v3_ctrl[7] = 0;
        return true;
    }

    bool clear_v4_speed_mask(int m) noexcept {
        if (m < 0 || m > kMaxBridgeV4MaskBytes) return false;
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        if (m > 0) {
            std::memset(h2d.v4_speed_mask_bytes(), 0, static_cast<size_t>(m));
        }
        return true;
    }

    bool write_v4_gate_scalars(const float* scalars, int count) noexcept {
        if (count < 0 || count > 32 || (count > 0 && scalars == nullptr)) return false;
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        if (count > 0) {
            std::memcpy(h2d.v4_gate_scalars, scalars, static_cast<size_t>(count) * sizeof(float));
        }
        return true;
    }

    bool write_sample_inputs(const int32_t* draft_ids,
                             int n_drafts,
                             const uint64_t* row_seeds,
                             int m) noexcept {
        if (n_drafts < 0 || n_drafts > kMaxBridgeVerifyM || (n_drafts > 0 && draft_ids == nullptr)) {
            return false;
        }
        if (m < 0 || m > kMaxBridgeVerifyM || (m > 0 && row_seeds == nullptr)) {
            return false;
        }
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        if (n_drafts > 0) {
            std::memcpy(h2d.sample_draft_ids, draft_ids, static_cast<size_t>(n_drafts) * sizeof(int32_t));
        }
        if (m > 0) {
            std::memcpy(h2d.sample_row_seeds, row_seeds, static_cast<size_t>(m) * sizeof(uint64_t));
        }
        return true;
    }

    bool write_batch_pkt(const void* pkt, size_t bytes) noexcept {
        if (pkt == nullptr || bytes > sizeof(batch_pkt_h2d)) return false;
        if (w151a::has_pending_drain()) {
            (void)w151a::drain_pending_all(w151a::DrainReason::H2dBarrier);
        }
        if (bytes > 0u) {
            std::memcpy(batch_pkt_h2d, pkt, bytes);
        }
        return true;
    }

    // Release fence ordering all prior CPU stores into h2d / batch_pkt_h2d
    // before the HSA doorbell write-release publishes packets to MEC.
    static void publish_h2d_fence() noexcept {
        std::atomic_thread_fence(std::memory_order_release);
        write_combining_sfence();
    }

    // Acquire fence paired with trailing BARRIER_AND RELEASE=SYSTEM +
    // hsa_signal_wait_scacquire before CPU reads d2h.*.
    static void acquire_d2h_fence() noexcept {
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    // ---- Host-side D2H readers (CPU only, after acquire_d2h_fence) ----
    bool read_argmax(int32_t* out, int m) const noexcept {
        if (out == nullptr || m < 0 || m > kMaxBridgeVerifyM) return false;
        if (w151a::has_pending_drain()) {
            char err_buf[256] = {};
            if (!w151a::drain_pending_all(w151a::DrainReason::D2hBarrier, err_buf, sizeof(err_buf))) {
                std::fprintf(stderr,
                             "[aql2_bridge] ERROR: pending async AQL drain failed before read_argmax: %s\n",
                             err_buf);
                return false;
            }
            acquire_d2h_fence();
        }
        if (m > 0) {
            std::memcpy(out, d2h.argmax, static_cast<size_t>(m) * sizeof(int32_t));
        }
        return true;
    }

    bool read_draft_pairs(uint32_t* out_u32, int n_pairs) const noexcept {
        if (out_u32 == nullptr || n_pairs < 0 || n_pairs > kMaxBridgeDraftPairs) return false;
        if (w151a::has_pending_drain()) {
            char err_buf[256] = {};
            if (!w151a::drain_pending_all(w151a::DrainReason::D2hBarrier, err_buf, sizeof(err_buf))) {
                std::fprintf(stderr,
                             "[aql2_bridge] ERROR: pending async AQL drain failed before read_draft_pairs: %s\n",
                             err_buf);
                return false;
            }
            acquire_d2h_fence();
        }
        if (n_pairs > 0) {
            std::memcpy(out_u32, d2h.draft_pair, static_cast<size_t>(n_pairs) * 2u * sizeof(uint32_t));
        }
        return true;
    }

    bool read_batch_argmax(int32_t* out, int b) const noexcept {
        if (out == nullptr || b < 0 || b > kMaxBridgeVerifyM) return false;
        if (w151a::has_pending_drain()) {
            char err_buf[256] = {};
            if (!w151a::drain_pending_all(w151a::DrainReason::D2hBarrier, err_buf, sizeof(err_buf))) {
                std::fprintf(stderr,
                             "[aql2_bridge] ERROR: pending async AQL drain failed before read_batch_argmax: %s\n",
                             err_buf);
                return false;
            }
            acquire_d2h_fence();
        }
        if (b > 0) {
            std::memcpy(out, d2h.batch_argmax, static_cast<size_t>(b) * sizeof(int32_t));
        }
        return true;
    }

    bool read_sample_out(void* out_rows, int m) const noexcept {
        if (out_rows == nullptr || m < 0 || m > kMaxBridgeVerifyM) return false;
        if (w151a::has_pending_drain()) {
            char err_buf[256] = {};
            if (!w151a::drain_pending_all(w151a::DrainReason::D2hBarrier, err_buf, sizeof(err_buf))) {
                std::fprintf(stderr,
                             "[aql2_bridge] ERROR: pending async AQL drain failed before read_sample_out: %s\n",
                             err_buf);
                return false;
            }
            acquire_d2h_fence();
        }
        if (m > 0) {
            std::memcpy(out_rows, d2h.sample_row_out, static_cast<size_t>(m) * 2u * sizeof(int32_t));
        }
        return true;
    }
};

// Strict layout & cacheline separation guarantees.
static_assert(sizeof(NefonAqlBridgePage::HostToDev) == 512u);
static_assert(alignof(NefonAqlBridgePage::HostToDev) == 128u);
static_assert(sizeof(NefonAqlBridgePage::DevToHost) == 512u);
static_assert(alignof(NefonAqlBridgePage::DevToHost) == 128u);
static_assert(sizeof(NefonAqlBridgePage) == kBridgePageBytes);
static_assert(alignof(NefonAqlBridgePage) == kBridgePageBytes);
static_assert(offsetof(NefonAqlBridgePage, h2d) == 0x000u);
static_assert(offsetof(NefonAqlBridgePage, d2h) == 0x200u);
static_assert(offsetof(NefonAqlBridgePage, d2h) - offsetof(NefonAqlBridgePage, h2d) >= kBridgeCachelineIsoBytes);
static_assert((offsetof(NefonAqlBridgePage, d2h) % kBridgeCachelineIsoBytes) == 0u);
static_assert(offsetof(NefonAqlBridgePage, batch_pkt_h2d) == 0x400u);
static_assert(offsetof(NefonAqlBridgePage, batch_pkt_h2d) - offsetof(NefonAqlBridgePage, d2h) >= kBridgeCachelineIsoBytes);
static_assert(offsetof(NefonAqlBridgePage, turbo_v3_rw) == 0xA00u);
static_assert(offsetof(NefonAqlBridgePage, turbo_v3_rw) - offsetof(NefonAqlBridgePage, batch_pkt_h2d) >= kBridgeCachelineIsoBytes);
static_assert(offsetof(NefonAqlBridgePage, reserved_page_tail) == 0xA80u);
static_assert(offsetof(NefonAqlBridgePage::HostToDev, v4_speed_mask) == 0x080u);
static_assert(offsetof(NefonAqlBridgePage::HostToDev, sample_row_seeds) == 0x180u);
static_assert(offsetof(NefonAqlBridgePage::DevToHost, draft_pair) == 0x040u);
static_assert(offsetof(NefonAqlBridgePage::DevToHost, batch_argmax) == 0x100u);
static_assert(offsetof(NefonAqlBridgePage::DevToHost, sample_row_out) == 0x180u);

// Tracks whether any HIP work (prefill, paged-KV blit, legacy H2D fallback, D2H)
// dirtied stream_ since the last cudaStreamSynchronize(stream_).
// In steady-state zero-sync AQL decode, hip_stream_dirty_ stays false for 100%
// of rounds -> 0 cudaStreamSynchronize, 0 cudaMemcpyAsync, 0 cudaMemsetAsync.
struct BridgeStreamStats {
    uint64_t executed_stream_syncs = 0u;
    uint64_t skipped_stream_syncs = 0u;
    // Wave-152-B: subset of skipped_stream_syncs where need_prepare was triggered by !bridge_active
    // alone (stream_ provably clean after the pending-async drain => cudaStreamSynchronize was a no-op).
    uint64_t skipped_redundant_stream_syncs = 0u;
    uint64_t skipped_h2d_copies = 0u;
    uint64_t skipped_v4_memsets = 0u;
    uint64_t skipped_d2h_copies = 0u;
};

class BridgeStreamTracker {
public:
    bool hip_stream_dirty() const noexcept { return hip_stream_dirty_; }
    const BridgeStreamStats& stats() const noexcept { return stats_; }

    // Call whenever any HIP kernel, cudaMemcpyAsync, cudaMemsetAsync, or
    // cudaEventRecord is submitted onto stream_.
    void mark_hip_stream_dirty() noexcept { hip_stream_dirty_ = true; }

    // Call right after an explicit cudaStreamSynchronize(stream_) succeeds.
    void mark_hip_stream_clean() noexcept { hip_stream_dirty_ = false; }

    // Ensures stream_ is drained ONLY if dirty or if caller fell back to HIP H2D/memset.
    // Returns false if the sync callback failed (keeps hip_stream_dirty_ = true).
    //
    // Wave-152-B (Last-1.5% Gap Killer): when !bridge_active is the ONLY reason we entered the slow
    // path (stream_ not dirty, no H2D copy, no V4 memset), the Wave-151-A pending drain above has
    // already completed every in-flight AQL step, and stream_ itself carries zero HIP work since the
    // last successful sync -> cudaStreamSynchronize(stream_) is a proven no-op (pure host call cost).
    // We skip it and count it in skipped_redundant_stream_syncs instead of executed_stream_syncs.
    bool prepare_aql_launch(bool bridge_active,
                            bool caller_needs_h2d_copy,
                            bool caller_needs_v4_memset,
                            const std::function<bool()>& stream_sync_fn) noexcept {
        const bool stream_needs_drain = hip_stream_dirty_ || caller_needs_h2d_copy || caller_needs_v4_memset;
        if (!stream_needs_drain && bridge_active) {
            ++stats_.skipped_stream_syncs;
            ++stats_.skipped_h2d_copies;
            ++stats_.skipped_v4_memsets;
            return true;
        }
        // Wave-151-A: deterministically drain any in-flight async AQL submit before HIP stream sync / H2D copy.
        if (w151a::has_pending_drain()) {
            if (!w151a::drain_pending_all(w151a::DrainReason::H2dBarrier)) {
                hip_stream_dirty_ = true;
                return false;
            }
        }
        if (bridge_active && !caller_needs_h2d_copy) ++stats_.skipped_h2d_copies;
        if (bridge_active && !caller_needs_v4_memset) ++stats_.skipped_v4_memsets;
        if (!stream_needs_drain) {
            // Wave-152-B: reached only via !bridge_active; pending async is drained and stream_ is clean.
            ++stats_.skipped_redundant_stream_syncs;
            ++stats_.skipped_stream_syncs;
            hip_stream_dirty_ = false;
            return true;
        }
        if (stream_sync_fn) {
            if (!stream_sync_fn()) {
                hip_stream_dirty_ = true;
                return false;
            }
        }
        ++stats_.executed_stream_syncs;
        hip_stream_dirty_ = false;
        return true;
    }
    // Call after AQL replay_sync() returns successfully.
    void complete_aql_launch(bool bridge_active, bool caller_needs_d2h_copy) noexcept {
        if (bridge_active && !caller_needs_d2h_copy) {
            ++stats_.skipped_d2h_copies;
        } else if (caller_needs_d2h_copy) {
            // Wave-151-A: deterministically drain any in-flight async AQL submit before HIP D2H blit.
            if (w151a::has_pending_drain()) {
                (void)w151a::drain_pending_all(w151a::DrainReason::D2hBarrier);
            }
            // Caller is about to enqueue a HIP D2H blit on stream_.
            hip_stream_dirty_ = true;
        }
    }

    void reset_stats() noexcept { stats_ = {}; }

private:
    bool hip_stream_dirty_ = true; // Start dirty so first post-prefill decode drains stream_ once.
    BridgeStreamStats stats_{};
};

// Dirty-flagged VRAM kernarg slab flush tracker (kills PCIe BAR volatile
// readback on immutable replays #2..inf).
struct KernargFlushStats {
    uint64_t flushes_executed = 0u;
    uint64_t flushes_skipped = 0u;
};

class KernargSlabFlushTracker {
public:
    bool is_dirty() const noexcept { return dirty_; }
    const KernargFlushStats& stats() const noexcept { return stats_; }

    // Must be called in init_slab_defaults() and every patch_dynamic_arg*().
    void mark_dirty() noexcept { dirty_ = true; }

    template <typename FlushFn>
    void flush_if_dirty(FlushFn&& flush_fn) noexcept {
        if (!dirty_) {
            ++stats_.flushes_skipped;
            return;
        }
        flush_fn();
        dirty_ = false;
        ++stats_.flushes_executed;
    }

    void reset_stats() noexcept { stats_ = {}; }

private:
    bool dirty_ = false;
    KernargFlushStats stats_{};
};

// ============================================================================
// 2. 8-Bank done_bank Wave Remapper, 1Q AQL-2 Compiler & Validator
// ============================================================================

struct AqlBufferAccess {
    uint64_t buffer_id = 0u;
    bool is_write = false;
};

struct AqlNodeInput {
    uint32_t node_id = 0u;
    uint64_t kernel_object = 0u;
    uint16_t dimensions = 1u;
    uint16_t workgroup_size_x = 1u;
    uint16_t workgroup_size_y = 1u;
    uint16_t workgroup_size_z = 1u;
    uint32_t grid_size_x = 1u;
    uint32_t grid_size_y = 1u;
    uint32_t grid_size_z = 1u;
    uint32_t private_segment_size = 0u;
    uint32_t group_segment_size = 0u;
    uint32_t kernarg_size = 0u;
    std::vector<uint8_t> initial_kernarg;
    std::vector<AqlBufferAccess> buffer_accesses;
    bool host_visible_output = false;
    bool requires_system_acquire = false;
    bool reads_host_updated_inputs = false;
    bool serialize = false;
    int32_t done_bank = -1; // >= 0 if kernel calls exl3_splitk_arrive_last(..., done_bank)
    uint32_t done_bank_kernarg_offset = kInvalidKernargOffset; // byte offset of int32 done_bank
    uint8_t legacy_level_barrier = 0u; // Recorded from plan_levels(width=4) for diagnostics only
};

struct AqlEdge {
    uint32_t producer = 0u;
    uint32_t consumer = 0u;
};

struct AqlDagInput {
    std::vector<AqlNodeInput> nodes;
    std::vector<AqlEdge> edges;
};

struct Aql2CompileOptions {
    uint32_t max_banks_per_wave = kSplitkDoneBanks; // [1..8], default 8 (was effectively 4 in plan_levels!)
    bool one_acquire_per_wave = true;
    bool track_buffer_hazards = true;               // Enforce implicit RAW/WAR/WAW hazards
    bool allow_bank_remap = true;
    bool fail_closed_on_unremappable_bank = true;
    bool append_completion_barrier = true;          // Trailing BARRIER_AND RELEASE=SYSTEM
};

struct AqlPlanStats {
    uint32_t node_count = 0u;
    uint32_t edge_count = 0u;
    uint32_t wave_count = 0u;
    uint32_t barrier_bit_count = 0u;
    uint32_t disjoint_no_barrier_count = 0u;
    uint32_t bank_overflow_splits = 0u;
    uint32_t fixed_bank_collision_splits = 0u;
    uint32_t remapped_bank_count = 0u;
    uint32_t max_banks_in_wave = 0u;
    uint32_t required_ring_capacity = 0u;
    uint32_t kernarg_slab_bytes = 0u;
};

struct AqlSingleQueuePlan {
    Aql2CompileOptions options{};
    uint32_t max_banks_per_wave = kSplitkDoneBanks;
    std::vector<AqlPacketTemplate> packets;     // [0..N-1] KernelDispatch (+ optional [N] BARRIER_AND)
    std::vector<uint32_t> exec_order;           // exec_pos -> DAG node index
    std::vector<uint32_t> node_to_exec;         // DAG node index -> exec_pos
    std::vector<uint32_t> wave_id_by_pos;       // exec_pos -> wave index
    std::vector<int32_t> remapped_done_bank;    // DAG node index -> -1 or [0..max_banks_per_wave-1]
    std::vector<uint32_t> kernarg_offsets;      // exec_pos -> 64B-aligned byte offset in slab
    std::vector<uint32_t> kernarg_sizes;        // exec_pos -> exact requested size
    std::vector<uint8_t> kernarg_slab;          // Pre-baked host copy of slab (with remapped banks patched)
    uint32_t required_ring_capacity = 0u;
    AqlPlanStats stats{};

    bool bind_kernarg_slab(uint64_t gpu_slab_base_addr, std::string* err = nullptr) {
        if (gpu_slab_base_addr == 0u || (gpu_slab_base_addr % kKernargAlignment) != 0u) {
            if (err) *err = "bind_kernarg_slab: null or unaligned gpu_slab_base_addr";
            return false;
        }
        size_t pos = 0u;
        for (auto& pkt : packets) {
            if (header_type(pkt.header) != AqlPacketType::KernelDispatch) continue;
            if (pos >= kernarg_offsets.size()) {
                if (err) *err = "bind_kernarg_slab: packet/offset count mismatch";
                return false;
            }
            pkt.kernarg_address = gpu_slab_base_addr + static_cast<uint64_t>(kernarg_offsets[pos]);
            ++pos;
        }
        if (pos != kernarg_offsets.size()) {
            if (err) *err = "bind_kernarg_slab: dispatch count mismatch";
            return false;
        }
        return true;
    }

    void bind_completion_signal(uint64_t signal_handle) noexcept {
        for (auto& pkt : packets) pkt.completion_signal = 0u;
        if (!packets.empty()) packets.back().completion_signal = signal_handle;
    }

    // Copies defaults + re-applies remapped done_bank values into a live 64B-aligned slab buffer.
    bool init_slab_defaults(void* slab_base,
                            size_t slab_bytes,
                            const AqlDagInput& dag,
                            KernargSlabFlushTracker* flush_tracker = nullptr,
                            std::string* err = nullptr) const {
        if (slab_base == nullptr || slab_bytes < kernarg_slab.size()) {
            if (err) *err = "init_slab_defaults: null buffer or smaller than slab bytes";
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(slab_base) % kKernargAlignment) != 0u) {
            if (err) *err = "init_slab_defaults: slab_base not 64-byte aligned";
            return false;
        }
        const size_t n = exec_order.size();
        if (n != dag.nodes.size() || remapped_done_bank.size() != n ||
            kernarg_offsets.size() != n || kernarg_sizes.size() != n) {
            if (err) *err = "init_slab_defaults: plan/dag size mismatch";
            return false;
        }
        auto* dst = static_cast<uint8_t*>(slab_base);
        std::memset(dst, 0, kernarg_slab.size());
        for (size_t pos = 0; pos < n; ++pos) {
            const uint32_t u = exec_order[pos];
            const auto& node = dag.nodes[u];
            if (node.initial_kernarg.size() > kernarg_sizes[pos] ||
                static_cast<size_t>(kernarg_offsets[pos]) + kernarg_sizes[pos] > slab_bytes) {
                if (err) *err = "init_slab_defaults: node kernarg exceeds slab entry";
                return false;
            }
            if (!node.initial_kernarg.empty()) {
                std::memcpy(dst + kernarg_offsets[pos], node.initial_kernarg.data(), node.initial_kernarg.size());
            }
            const int32_t assigned = remapped_done_bank[u];
            if (assigned >= 0 && node.done_bank_kernarg_offset != kInvalidKernargOffset) {
                if (node.done_bank_kernarg_offset > kernarg_sizes[pos] ||
                    (kernarg_sizes[pos] - node.done_bank_kernarg_offset) < sizeof(int32_t)) {
                    if (err) *err = "init_slab_defaults: done_bank_kernarg_offset out of bounds";
                    return false;
                }
                std::memcpy(dst + kernarg_offsets[pos] + node.done_bank_kernarg_offset,
                            &assigned, sizeof(int32_t));
            }
        }
        if (flush_tracker != nullptr) flush_tracker->mark_dirty();
        return true;
    }

    // Dynamic slot patcher marking slab dirty for VRAM BAR flush.
    bool patch_kernarg_bytes(void* slab_base,
                             size_t slab_bytes,
                             uint32_t node_index,
                             uint32_t byte_offset,
                             const void* data,
                             uint32_t byte_size,
                             KernargSlabFlushTracker* flush_tracker = nullptr,
                             std::string* err = nullptr) const {
        if (slab_base == nullptr || data == nullptr || node_index >= node_to_exec.size()) {
            if (err) *err = "patch_kernarg_bytes: invalid pointer or node_index";
            return false;
        }
        const uint32_t pos = node_to_exec[node_index];
        if (byte_offset > kernarg_sizes[pos] || byte_size > (kernarg_sizes[pos] - byte_offset)) {
            if (err) *err = "patch_kernarg_bytes: write exceeds node kernarg_size";
            return false;
        }
        const size_t dst_off = static_cast<size_t>(kernarg_offsets[pos]) + byte_offset;
        if (dst_off > slab_bytes || byte_size > (slab_bytes - dst_off)) {
            if (err) *err = "patch_kernarg_bytes: write exceeds slab_bytes";
            return false;
        }
        std::memcpy(static_cast<uint8_t*>(slab_base) + dst_off, data, byte_size);
        if (flush_tracker != nullptr) flush_tracker->mark_dirty();
        return true;
    }
};

namespace detail {

inline void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

inline uint64_t pack_edge_key(uint32_t u, uint32_t v) noexcept {
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
}

inline bool can_patch_done_bank(const AqlNodeInput& nd) noexcept {
    return nd.done_bank_kernarg_offset != kInvalidKernargOffset &&
           (nd.done_bank_kernarg_offset % sizeof(int32_t)) == 0u &&
           nd.done_bank_kernarg_offset <= nd.kernarg_size &&
           (nd.kernarg_size - nd.done_bank_kernarg_offset) >= sizeof(int32_t);
}

inline bool nodes_have_buffer_hazard(const AqlNodeInput& a, const AqlNodeInput& b) noexcept {
    if (a.buffer_accesses.empty() || b.buffer_accesses.empty()) return false;
    for (const auto& aa : a.buffer_accesses) {
        for (const auto& bb : b.buffer_accesses) {
            if (aa.buffer_id == bb.buffer_id && (aa.is_write || bb.is_write)) return true;
        }
    }
    return false;
}

inline bool nodes_have_raw_or_waw(const AqlNodeInput& earlier, const AqlNodeInput& later) noexcept {
    if (earlier.buffer_accesses.empty() || later.buffer_accesses.empty()) return false;
    for (const auto& aa : earlier.buffer_accesses) {
        if (!aa.is_write) continue;
        for (const auto& bb : later.buffer_accesses) {
            if (aa.buffer_id == bb.buffer_id) return true;
        }
    }
    return false;
}

inline bool has_barrier_between(const std::vector<AqlPacketTemplate>& packets,
                                uint32_t prod_pos,
                                uint32_t cons_pos) noexcept {
    if (prod_pos >= cons_pos || cons_pos >= packets.size()) return false;
    for (uint32_t p = prod_pos + 1u; p <= cons_pos; ++p) {
        if (header_barrier(packets[p].header)) return true;
    }
    return false;
}

inline std::vector<int64_t> last_acquiring_barrier(const std::vector<AqlPacketTemplate>& packets) {
    std::vector<int64_t> out(packets.size(), -1);
    int64_t last = -1;
    for (size_t i = 0; i < packets.size(); ++i) {
        if (header_barrier(packets[i].header) && header_acquire(packets[i].header) != AqlFenceScope::None) {
            last = static_cast<int64_t>(i);
        }
        out[i] = last;
    }
    return out;
}

inline bool validate_node_input(const AqlNodeInput& nd, uint32_t idx, std::string* err) {
    if (nd.kernel_object == 0u) {
        set_err(err, "node " + std::to_string(idx) + ": kernel_object must be non-zero");
        return false;
    }
    if (nd.dimensions < 1u || nd.dimensions > 3u) {
        set_err(err, "node " + std::to_string(idx) + ": dimensions must be in [1, 3]");
        return false;
    }
    if (nd.workgroup_size_x == 0u || nd.workgroup_size_y == 0u || nd.workgroup_size_z == 0u ||
        nd.grid_size_x == 0u || nd.grid_size_y == 0u || nd.grid_size_z == 0u) {
        set_err(err, "node " + std::to_string(idx) + ": zero dispatch dim");
        return false;
    }
    if (nd.grid_size_x < nd.workgroup_size_x ||
        nd.grid_size_y < nd.workgroup_size_y ||
        nd.grid_size_z < nd.workgroup_size_z) {
        set_err(err, "node " + std::to_string(idx) + ": grid size < workgroup size");
        return false;
    }
    uint64_t aligned = 0u;
    if (!checked_align_up_u64(nd.kernarg_size, kKernargAlignment, &aligned) ||
        aligned > std::numeric_limits<uint32_t>::max()) {
        set_err(err, "node " + std::to_string(idx) + ": kernarg_size alignment overflow");
        return false;
    }
    if (nd.initial_kernarg.size() > nd.kernarg_size) {
        set_err(err, "node " + std::to_string(idx) + ": initial_kernarg > kernarg_size");
        return false;
    }
    return true;
}

} // namespace detail

// Independent single-queue AQL-2 safety auditor.
// Enforces:
//   - Topo order, BARRIER=1, release/acquire fences across explicit & implicit hazards
//   - Root-wave & reads_host_updated_inputs -> ACQUIRE=SYSTEM
//   - Final trailing BARRIER_AND (or [N-1]) -> BARRIER=1 & RELEASE=SYSTEM
//   - 64B-aligned non-overlapping kernarg slab bounds
//   - P0 FIX: STRICT done_bank uniqueness within every BARRIER=0 wave across
//     [0..max_banks_per_wave-1] (max 8) AND exact kernarg patch match!
inline bool validate_aql2_plan(const AqlDagInput& dag,
                               const AqlSingleQueuePlan& plan,
                               std::string* err = nullptr) {
    const size_t n_sz = dag.nodes.size();
    if (n_sz == 0u || n_sz > std::numeric_limits<uint32_t>::max() - 1u) {
        detail::set_err(err, "validate_aql2_plan: invalid node count");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(n_sz);
    const bool has_tail = plan.options.append_completion_barrier;
    const size_t expected_pkts = static_cast<size_t>(n) + (has_tail ? 1u : 0u);
    if (plan.max_banks_per_wave == 0u || plan.max_banks_per_wave > kSplitkDoneBanks) {
        detail::set_err(err, "validate_aql2_plan: max_banks_per_wave must be in [1, 8]");
        return false;
    }
    if (plan.packets.size() != expected_pkts || plan.exec_order.size() != n ||
        plan.node_to_exec.size() != n || plan.remapped_done_bank.size() != n ||
        plan.kernarg_offsets.size() != n || plan.kernarg_sizes.size() != n) {
        detail::set_err(err, "validate_aql2_plan: plan vector size mismatch");
        return false;
    }
    const uint32_t min_cap = compute_required_ring_capacity(static_cast<uint32_t>(expected_pkts));
    if (min_cap == 0u || !std::has_single_bit(plan.required_ring_capacity) ||
        plan.required_ring_capacity < min_cap) {
        detail::set_err(err, "validate_aql2_plan: invalid ring capacity");
        return false;
    }

    // Check permutation & slab layout invariants.
    std::vector<uint32_t> pos_of(n, n);
    uint64_t cursor = 0u;
    for (uint32_t pos = 0u; pos < n; ++pos) {
        const uint32_t u = plan.exec_order[pos];
        if (u >= n || pos_of[u] != n) {
            detail::set_err(err, "validate_aql2_plan: exec_order is not a valid permutation");
            return false;
        }
        pos_of[u] = pos;
        if (plan.node_to_exec[u] != pos) {
            detail::set_err(err, "validate_aql2_plan: node_to_exec mismatch");
            return false;
        }
        const auto& nd = dag.nodes[u];
        const uint32_t off = plan.kernarg_offsets[pos];
        const uint32_t sz = plan.kernarg_sizes[pos];
        if ((off % kKernargAlignment) != 0u || off < cursor || sz != nd.kernarg_size) {
            detail::set_err(err, "validate_aql2_plan: slab alignment/overlap/size violation");
            return false;
        }
        uint64_t aligned = 0u;
        if (!checked_align_up_u64(sz, kKernargAlignment, &aligned)) {
            detail::set_err(err, "validate_aql2_plan: slab stride overflow");
            return false;
        }
        const uint64_t stride = std::max<uint64_t>(kKernargAlignment, aligned);
        const uint64_t end = static_cast<uint64_t>(off) + stride;
        if (end > plan.kernarg_slab.size()) {
            detail::set_err(err, "validate_aql2_plan: slab entry exceeds kernarg_slab");
            return false;
        }
        cursor = end;
    }

    // Track explicit incoming edges & implicit RAW/WAR/WAW hazards.
    std::vector<uint8_t> has_explicit_in(n, 0u);
    for (const auto& e : dag.edges) {
        if (e.producer >= n || e.consumer >= n) {
            detail::set_err(err, "validate_aql2_plan: edge endpoint out of range");
            return false;
        }
        has_explicit_in[e.consumer] = 1u;
    }
    std::vector<uint8_t> has_implicit_raw_waw(n, 0u);
    if (plan.options.track_buffer_hazards) {
        for (uint32_t p_pos = 0u; p_pos < n; ++p_pos) {
            const auto& prod = dag.nodes[plan.exec_order[p_pos]];
            if (prod.buffer_accesses.empty()) continue;
            for (uint32_t c_pos = p_pos + 1u; c_pos < n; ++c_pos) {
                const uint32_t cu = plan.exec_order[c_pos];
                if (detail::nodes_have_raw_or_waw(prod, dag.nodes[cu])) {
                    has_implicit_raw_waw[cu] = 1u;
                }
            }
        }
    }

    // Validate per-packet invariants AND P0 done_bank wave uniqueness.
    uint32_t wave_bank_mask = 0u;
    for (uint32_t pos = 0u; pos < n; ++pos) {
        const auto& pkt = plan.packets[pos];
        const uint32_t u = plan.exec_order[pos];
        const auto& nd = dag.nodes[u];
        if (header_type(pkt.header) != AqlPacketType::KernelDispatch) {
            detail::set_err(err, "validate_aql2_plan: non-KernelDispatch packet at pos " + std::to_string(pos));
            return false;
        }
        if (pkt.kernel_object != nd.kernel_object) {
            detail::set_err(err, "validate_aql2_plan: kernel_object mismatch at pos " + std::to_string(pos));
            return false;
        }
        if (pos == 0u || header_barrier(pkt.header)) {
            wave_bank_mask = 0u;
        }
        if (!has_tail && pos == (n - 1u) && n > 1u && !header_barrier(pkt.header)) {
            detail::set_err(err, "validate_aql2_plan: final packet [N-1] must set BARRIER=1");
            return false;
        }
        const AqlFenceScope acq = header_acquire(pkt.header);
        const AqlFenceScope rel = header_release(pkt.header);
        if (((!has_tail && pos == (n - 1u)) || nd.host_visible_output) && rel != AqlFenceScope::System) {
            detail::set_err(err, "validate_aql2_plan: packet missing SYSTEM release");
            return false;
        }
        const bool is_root_wave = (has_explicit_in[u] == 0u && has_implicit_raw_waw[u] == 0u);
        if ((pos == 0u || is_root_wave || nd.requires_system_acquire || nd.reads_host_updated_inputs) &&
            acq != AqlFenceScope::System) {
            detail::set_err(err, "validate_aql2_plan: root/host-updated packet missing SYSTEM acquire at pos " +
                                     std::to_string(pos));
            return false;
        }
        if (has_tail) {
            const bool writes_any = std::any_of(nd.buffer_accesses.begin(), nd.buffer_accesses.end(),
                                                [](const AqlBufferAccess& a) { return a.is_write; });
            if (writes_any && rel == AqlFenceScope::None) {
                detail::set_err(err, "validate_aql2_plan: writer missing >= AGENT release before tail barrier");
                return false;
            }
        }

        // P0 done_bank wave-collision invariant check.
        const int32_t bk = plan.remapped_done_bank[u];
        if (nd.done_bank >= 0) {
            if (bk < 0 || static_cast<uint32_t>(bk) >= plan.max_banks_per_wave ||
                static_cast<uint32_t>(bk) >= kSplitkDoneBanks) {
                detail::set_err(err, "validate_aql2_plan: done_bank out of range [0.." +
                                         std::to_string(plan.max_banks_per_wave - 1u) + "] on node " +
                                         std::to_string(u) + " (bank=" + std::to_string(bk) + ")");
                return false;
            }
            const uint32_t bit = 1u << static_cast<uint32_t>(bk);
            if ((wave_bank_mask & bit) != 0u) {
                detail::set_err(err, "validate_aql2_plan: P0 done_bank collision in BARRIER=0 wave on bank " +
                                         std::to_string(bk) + " (node " + std::to_string(u) +
                                         ", pos " + std::to_string(pos) + ")");
                return false;
            }
            wave_bank_mask |= bit;
            if (detail::can_patch_done_bank(nd)) {
                int32_t baked = -1;
                std::memcpy(&baked,
                            plan.kernarg_slab.data() + plan.kernarg_offsets[pos] + nd.done_bank_kernarg_offset,
                            sizeof(int32_t));
                if (baked != bk) {
                    detail::set_err(err, "validate_aql2_plan: kernarg slab done_bank mismatch on node " +
                                             std::to_string(u) + " (slab=" + std::to_string(baked) +
                                             ", plan=" + std::to_string(bk) + ")");
                    return false;
                }
            } else if (bk != nd.done_bank) {
                detail::set_err(err, "validate_aql2_plan: done_bank remapped without valid kernarg patch offset on node " +
                                         std::to_string(u));
                return false;
            }
        } else if (bk != -1) {
            detail::set_err(err, "validate_aql2_plan: unexpected remapped_done_bank on non-splitk node " +
                                     std::to_string(u));
            return false;
        }
    }

    if (has_tail) {
        const auto tail = std::bit_cast<AqlBarrierAndPacket>(plan.packets[n]);
        if (header_type(tail.header) != AqlPacketType::BarrierAnd || !header_barrier(tail.header) ||
            header_release(tail.header) != AqlFenceScope::System ||
            tail.reserved0 != 0u || tail.reserved1 != 0u || tail.reserved2 != 0u) {
            detail::set_err(err, "validate_aql2_plan: invalid trailing BARRIER_AND packet");
            return false;
        }
    }

    // Serialize isolation check.
    const auto fenced = [&](uint32_t pos) {
        return header_barrier(plan.packets[pos].header) &&
               header_acquire(plan.packets[pos].header) != AqlFenceScope::None;
    };
    for (uint32_t pos = 0u, unreleased = 0u; pos < n; ++pos) {
        const bool released = header_release(plan.packets[pos].header) != AqlFenceScope::None;
        if (!dag.nodes[plan.exec_order[pos]].serialize) {
            unreleased += released ? 0u : 1u;
            continue;
        }
        if ((pos > 0u && !fenced(pos)) || unreleased != 0u || !released ||
            (pos + 1u < n && !fenced(pos + 1u))) {
            detail::set_err(err, "validate_aql2_plan: serialize node not isolated between fences");
            return false;
        }
    }

    // Explicit edge and implicit buffer hazard ordering/fence checks.
    const auto covered = detail::last_acquiring_barrier(plan.packets);
    const auto acquires_after = [&](uint32_t p_pos, uint32_t c_pos) {
        return header_acquire(plan.packets[c_pos].header) != AqlFenceScope::None ||
               (plan.options.one_acquire_per_wave && covered[c_pos] > static_cast<int64_t>(p_pos));
    };

    for (const auto& e : dag.edges) {
        const uint32_t p_pos = pos_of[e.producer];
        const uint32_t c_pos = pos_of[e.consumer];
        if (p_pos >= c_pos) {
            detail::set_err(err, "validate_aql2_plan: edge violates topological order");
            return false;
        }
        if (!detail::has_barrier_between(plan.packets, p_pos, c_pos)) {
            detail::set_err(err, "validate_aql2_plan: missing barrier across explicit edge");
            return false;
        }
        if (header_release(plan.packets[p_pos].header) == AqlFenceScope::None ||
            !acquires_after(p_pos, c_pos)) {
            detail::set_err(err, "validate_aql2_plan: missing fence across explicit edge");
            return false;
        }
    }

    if (plan.options.track_buffer_hazards) {
        for (uint32_t p_pos = 0u; p_pos < n; ++p_pos) {
            const auto& prod = dag.nodes[plan.exec_order[p_pos]];
            if (prod.buffer_accesses.empty()) continue;
            for (uint32_t c_pos = p_pos + 1u; c_pos < n; ++c_pos) {
                const auto& cons = dag.nodes[plan.exec_order[c_pos]];
                if (!detail::nodes_have_buffer_hazard(prod, cons)) continue;
                if (!detail::has_barrier_between(plan.packets, p_pos, c_pos)) {
                    detail::set_err(err, "validate_aql2_plan: missing barrier across implicit buffer hazard");
                    return false;
                }
                if (detail::nodes_have_raw_or_waw(prod, cons)) {
                    if (header_release(plan.packets[p_pos].header) == AqlFenceScope::None ||
                        !acquires_after(p_pos, c_pos)) {
                        detail::set_err(err, "validate_aql2_plan: missing fence across RAW/WAW hazard");
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// Compiles a DependencyDag into a 1-Queue AQL-2 (Tier2Coalesced) plan with:
//   - 8-bank g_exl3_splitk_done wave remapping (eliminates w79b_aql2 P0 sha16 drift)
//   - Automatic wave overflow splitting when > max_banks_per_wave (default 8)
//     split-K dispatches are mutually independent
//   - Fixed-bank conflict avoidance for unremappable nodes (fail-closed if out of range)
//   - Pre-baked 64B-aligned kernarg_slab with remapped done_bank patched in-place
//   - Built-in independent validate_aql2_plan() audit before returning true
inline bool compile_aql2_with_bank_remap(const AqlDagInput& dag,
                                         AqlSingleQueuePlan* out_plan,
                                         std::string* err = nullptr,
                                         const Aql2CompileOptions& opts = {}) {
    if (out_plan == nullptr) {
        detail::set_err(err, "compile_aql2_with_bank_remap: out_plan is null");
        return false;
    }
    if (dag.nodes.empty() || dag.nodes.size() > std::numeric_limits<uint32_t>::max() - 1u) {
        detail::set_err(err, "compile_aql2_with_bank_remap: invalid node count");
        return false;
    }
    const uint32_t max_banks = std::clamp<uint32_t>(opts.max_banks_per_wave, 1u, kSplitkDoneBanks);
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    const uint32_t total_pkts = n + (opts.append_completion_barrier ? 1u : 0u);
    const uint32_t ring_cap = compute_required_ring_capacity(total_pkts);
    if (ring_cap == 0u) {
        detail::set_err(err, "compile_aql2_with_bank_remap: ring capacity overflow");
        return false;
    }

    for (uint32_t i = 0u; i < n; ++i) {
        if (!detail::validate_node_input(dag.nodes[i], i, err)) return false;
    }

    // Build complete ordering edges: explicit edges + serialize walls + implicit buffer hazards.
    std::vector<std::vector<uint32_t>> adj(n);
    std::vector<uint32_t> indeg(n, 0u);
    std::unordered_set<uint64_t> seen_edges;
    seen_edges.reserve(dag.edges.size() * 2u + n + 1u);

    auto add_edge = [&](uint32_t u, uint32_t v) -> bool {
        if (u >= n || v >= n) {
            detail::set_err(err, "compile_aql2_with_bank_remap: edge endpoint out of range");
            return false;
        }
        if (u == v) {
            detail::set_err(err, "compile_aql2_with_bank_remap: self-loop on node " + std::to_string(u));
            return false;
        }
        if (seen_edges.insert(detail::pack_edge_key(u, v)).second) {
            adj[u].push_back(v);
            ++indeg[v];
        }
        return true;
    };

    for (const auto& e : dag.edges) {
        if (!add_edge(e.producer, e.consumer)) return false;
    }

    {
        std::unordered_map<uint64_t, uint32_t> writer;
        std::unordered_map<uint64_t, std::vector<uint32_t>> readers;
        uint32_t since_serial = 0u;
        for (uint32_t v = 0u; v < n; ++v) {
            const auto& nd = dag.nodes[v];
            if (nd.serialize) {
                const uint32_t start = (since_serial > 0u) ? (since_serial - 1u) : 0u;
                for (uint32_t u = start; u < v; ++u) {
                    if (!add_edge(u, v)) return false;
                }
                since_serial = v + 1u;
            } else if (since_serial > 0u) {
                if (!add_edge(since_serial - 1u, v)) return false;
            }
            if (!opts.track_buffer_hazards) continue;
            for (const auto& a : nd.buffer_accesses) {
                if (auto wit = writer.find(a.buffer_id); wit != writer.end() && wit->second != v) {
                    if (!add_edge(wit->second, v)) return false;
                }
                if (a.is_write) {
                    for (uint32_t r : readers[a.buffer_id]) {
                        if (r != v && !add_edge(r, v)) return false;
                    }
                }
            }
            for (const auto& a : nd.buffer_accesses) {
                if (a.is_write) {
                    writer[a.buffer_id] = v;
                    readers[a.buffer_id].clear();
                }
            }
            for (const auto& a : nd.buffer_accesses) {
                if (!a.is_write) readers[a.buffer_id].push_back(v);
            }
        }
    }

    // Deterministic Kahn topological sort (min-heap preserves input order among ready nodes).
    std::vector<uint32_t> ready;
    ready.reserve(n);
    auto heap_cmp = std::greater<uint32_t>{};
    for (uint32_t i = 0u; i < n; ++i) {
        if (indeg[i] == 0u) {
            ready.push_back(i);
            std::push_heap(ready.begin(), ready.end(), heap_cmp);
        }
    }

    std::vector<uint32_t> exec_order;
    exec_order.reserve(n);
    while (!ready.empty()) {
        std::pop_heap(ready.begin(), ready.end(), heap_cmp);
        const uint32_t u = ready.back();
        ready.pop_back();
        exec_order.push_back(u);
        for (uint32_t v : adj[u]) {
            if (--indeg[v] == 0u) {
                ready.push_back(v);
                std::push_heap(ready.begin(), ready.end(), heap_cmp);
            }
        }
    }
    if (exec_order.size() != n) {
        detail::set_err(err, "compile_aql2_with_bank_remap: cycle detected in DAG");
        return false;
    }

    std::vector<uint32_t> node_to_exec(n, 0u);
    for (uint32_t pos = 0u; pos < n; ++pos) {
        node_to_exec[exec_order[pos]] = pos;
    }

    std::vector<uint8_t> has_explicit_in(n, 0u);
    std::vector<uint8_t> has_explicit_out(n, 0u);
    for (const auto& e : dag.edges) {
        has_explicit_out[e.producer] = 1u;
        has_explicit_in[e.consumer] = 1u;
    }

    std::vector<std::vector<uint32_t>> preds_by_pos(n);
    for (uint64_t key : seen_edges) {
        const uint32_t u = static_cast<uint32_t>(key >> 32);
        const uint32_t v = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        preds_by_pos[node_to_exec[v]].push_back(node_to_exec[u]);
    }

    std::vector<uint8_t> barriers(n, 0u);
    std::vector<AqlFenceScope> acquires(n, AqlFenceScope::None);
    std::vector<AqlFenceScope> releases(n, AqlFenceScope::None);
    std::vector<uint32_t> wave_id_by_pos(n, 0u);
    std::vector<int32_t> remapped_done_bank(n, -1);

    std::unordered_map<uint64_t, uint32_t> last_writer_pos;
    std::unordered_map<uint64_t, uint32_t> last_reader_pos;

    uint32_t wave_start_pos = 0u;
    uint32_t current_wave_id = 0u;
    uint32_t bank_count_in_wave = 0u;
    uint32_t wave_bank_mask = 0u;
    uint32_t bank_overflow_splits = 0u;
    uint32_t fixed_bank_collision_splits = 0u;
    uint32_t remapped_bank_count = 0u;
    uint32_t max_banks_in_wave = 0u;
    bool prev_was_serial = false;

    for (uint32_t pos = 0u; pos < n; ++pos) {
        const uint32_t u = exec_order[pos];
        const auto& nd = dag.nodes[u];

        bool need_barrier = prev_was_serial || nd.serialize;
        bool has_implicit_raw_waw = false;
        bool need_agent_acquire = (has_explicit_in[u] != 0u) || prev_was_serial || nd.serialize;

        for (uint32_t p_pos : preds_by_pos[pos]) {
            releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
            if (p_pos >= wave_start_pos) {
                need_barrier = true;
            }
        }
        if (opts.track_buffer_hazards) {
            for (const auto& acc : nd.buffer_accesses) {
                if (auto wit = last_writer_pos.find(acc.buffer_id); wit != last_writer_pos.end()) {
                    const uint32_t p_pos = wit->second;
                    releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
                    need_agent_acquire = true;
                    has_implicit_raw_waw = true;
                    if (p_pos >= wave_start_pos) {
                        need_barrier = true;
                    }
                }
                if (acc.is_write) {
                    if (auto rit = last_reader_pos.find(acc.buffer_id); rit != last_reader_pos.end()) {
                        if (rit->second >= wave_start_pos) {
                            need_barrier = true;
                        }
                    }
                }
            }
        }

        // P0 done_bank wave-width / collision check.
        const bool uses_bank = (nd.done_bank >= 0);
        const bool can_remap = uses_bank && opts.allow_bank_remap && detail::can_patch_done_bank(nd);
        bool split_for_bank_overflow = false;
        bool split_for_fixed_collision = false;

        if (uses_bank && !need_barrier) {
            if (bank_count_in_wave >= max_banks) {
                need_barrier = true;
                split_for_bank_overflow = true;
            } else if (!can_remap) {
                if (opts.fail_closed_on_unremappable_bank &&
                    static_cast<uint32_t>(nd.done_bank) >= max_banks) {
                    detail::set_err(err, "compile_aql2_with_bank_remap: unremappable node " +
                                             std::to_string(u) + " has done_bank=" +
                                             std::to_string(nd.done_bank) + " >= max_banks=" +
                                             std::to_string(max_banks));
                    return false;
                }
                if (static_cast<uint32_t>(nd.done_bank) < max_banks &&
                    ((wave_bank_mask >> static_cast<uint32_t>(nd.done_bank)) & 1u) != 0u) {
                    need_barrier = true;
                    split_for_fixed_collision = true;
                }
            }
        }

        if (!opts.append_completion_barrier && pos == (n - 1u) && n > 1u) {
            need_barrier = true;
        }

        if (pos > 0u && need_barrier) {
            barriers[pos] = 1u;
            wave_start_pos = pos;
            ++current_wave_id;
            bank_count_in_wave = 0u;
            wave_bank_mask = 0u;
            if (split_for_bank_overflow) ++bank_overflow_splits;
            if (split_for_fixed_collision) ++fixed_bank_collision_splits;
        } else {
            barriers[pos] = 0u;
        }
        wave_id_by_pos[pos] = current_wave_id;

        // Assign conflict-free done_bank in [0..max_banks-1].
        if (uses_bank) {
            int32_t assigned = -1;
            if (can_remap) {
                const uint32_t free_bit = static_cast<uint32_t>(std::countr_zero(~wave_bank_mask));
                if (free_bit >= max_banks) {
                    detail::set_err(err, "compile_aql2_with_bank_remap: internal bank allocator overflow");
                    return false;
                }
                assigned = static_cast<int32_t>(free_bit);
                if (assigned != nd.done_bank) ++remapped_bank_count;
            } else {
                if (static_cast<uint32_t>(nd.done_bank) >= max_banks) {
                    detail::set_err(err, "compile_aql2_with_bank_remap: unremappable node " +
                                             std::to_string(u) + " has done_bank=" +
                                             std::to_string(nd.done_bank) + " outside [0.." +
                                             std::to_string(max_banks - 1u) + "]");
                    return false;
                }
                assigned = nd.done_bank;
            }
            wave_bank_mask |= (1u << static_cast<uint32_t>(assigned));
            ++bank_count_in_wave;
            max_banks_in_wave = std::max(max_banks_in_wave, bank_count_in_wave);
            remapped_done_bank[u] = assigned;
        }

        const bool is_root_wave = (has_explicit_in[u] == 0u && !has_implicit_raw_waw);
        if (pos == 0u || is_root_wave || nd.requires_system_acquire || nd.reads_host_updated_inputs) {
            acquires[pos] = AqlFenceScope::System;
        } else if (need_agent_acquire) {
            acquires[pos] = max_fence(acquires[pos], AqlFenceScope::Agent);
        } else {
            acquires[pos] = AqlFenceScope::None;
        }

        const bool writes_any = std::any_of(nd.buffer_accesses.begin(), nd.buffer_accesses.end(),
                                            [](const AqlBufferAccess& a) { return a.is_write; });
        if ((!opts.append_completion_barrier && pos == (n - 1u)) || nd.host_visible_output) {
            releases[pos] = AqlFenceScope::System;
        } else if (has_explicit_out[u] != 0u || nd.serialize ||
                   (opts.append_completion_barrier && writes_any)) {
            releases[pos] = max_fence(releases[pos], AqlFenceScope::Agent);
        }

        if (opts.track_buffer_hazards) {
            for (const auto& acc : nd.buffer_accesses) {
                if (acc.is_write) {
                    last_writer_pos[acc.buffer_id] = pos;
                } else {
                    last_reader_pos[acc.buffer_id] = pos;
                }
            }
        }
        prev_was_serial = nd.serialize;
    }

    if (opts.one_acquire_per_wave) {
        for (uint32_t pos = 0u, opener = 0u; pos < n; ++pos) {
            if (pos == 0u || barriers[pos] != 0u) {
                opener = pos;
            } else if (acquires[pos] == AqlFenceScope::Agent && opener > 0u) {
                acquires[opener] = max_fence(acquires[opener], AqlFenceScope::Agent);
                acquires[pos] = AqlFenceScope::None;
            }
        }
    }

    // Build 64B-aligned kernarg slab layout + patch remapped done_bank values.
    AqlSingleQueuePlan plan{};
    plan.options = opts;
    plan.options.max_banks_per_wave = max_banks;
    plan.max_banks_per_wave = max_banks;
    plan.exec_order = std::move(exec_order);
    plan.node_to_exec = std::move(node_to_exec);
    plan.wave_id_by_pos = std::move(wave_id_by_pos);
    plan.remapped_done_bank = std::move(remapped_done_bank);
    plan.required_ring_capacity = ring_cap;
    plan.packets.resize(n);
    plan.kernarg_offsets.resize(n);
    plan.kernarg_sizes.resize(n);

    uint64_t slab_cursor = 0u;
    for (uint32_t pos = 0u; pos < n; ++pos) {
        const uint32_t u = plan.exec_order[pos];
        const auto& nd = dag.nodes[u];
        uint64_t aligned = 0u;
        if (!checked_align_up_u64(nd.kernarg_size, kKernargAlignment, &aligned)) {
            detail::set_err(err, "compile_aql2_with_bank_remap: slab stride overflow");
            return false;
        }
        const uint64_t stride = std::max<uint64_t>(kKernargAlignment, aligned);
        if (slab_cursor > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - stride) {
            detail::set_err(err, "compile_aql2_with_bank_remap: slab total size overflow");
            return false;
        }
        plan.kernarg_offsets[pos] = static_cast<uint32_t>(slab_cursor);
        plan.kernarg_sizes[pos] = nd.kernarg_size;
        slab_cursor += stride;

        AqlPacketTemplate pkt{};
        pkt.header = make_aql_header(AqlPacketType::KernelDispatch,
                                     barriers[pos] != 0u,
                                     acquires[pos],
                                     releases[pos]);
        pkt.setup = nd.dimensions & 0x3u;
        pkt.workgroup_size_x = nd.workgroup_size_x;
        pkt.workgroup_size_y = nd.workgroup_size_y;
        pkt.workgroup_size_z = nd.workgroup_size_z;
        pkt.grid_size_x = nd.grid_size_x;
        pkt.grid_size_y = nd.grid_size_y;
        pkt.grid_size_z = nd.grid_size_z;
        pkt.private_segment_size = nd.private_segment_size;
        pkt.group_segment_size = nd.group_segment_size;
        pkt.kernel_object = nd.kernel_object;
        plan.packets[pos] = pkt;

        if (barriers[pos] != 0u) {
            ++plan.stats.barrier_bit_count;
        } else {
            ++plan.stats.disjoint_no_barrier_count;
        }
    }

    plan.kernarg_slab.assign(static_cast<size_t>(slab_cursor), 0u);
    for (uint32_t pos = 0u; pos < n; ++pos) {
        const uint32_t u = plan.exec_order[pos];
        const auto& nd = dag.nodes[u];
        if (!nd.initial_kernarg.empty()) {
            std::memcpy(plan.kernarg_slab.data() + plan.kernarg_offsets[pos],
                        nd.initial_kernarg.data(),
                        nd.initial_kernarg.size());
        }
        if (nd.done_bank >= 0 && detail::can_patch_done_bank(nd)) {
            const int32_t assigned = plan.remapped_done_bank[u];
            std::memcpy(plan.kernarg_slab.data() + plan.kernarg_offsets[pos] + nd.done_bank_kernarg_offset,
                        &assigned,
                        sizeof(int32_t));
        }
    }

    if (opts.append_completion_barrier) {
        plan.packets.push_back(make_barrier_and_template(
            /*barrier=*/true, AqlFenceScope::Agent, AqlFenceScope::System, 0u));
        ++plan.stats.barrier_bit_count;
    }

    plan.stats.node_count = n;
    plan.stats.edge_count = static_cast<uint32_t>(seen_edges.size());
    plan.stats.wave_count = current_wave_id + 1u;
    plan.stats.bank_overflow_splits = bank_overflow_splits;
    plan.stats.fixed_bank_collision_splits = fixed_bank_collision_splits;
    plan.stats.remapped_bank_count = remapped_bank_count;
    plan.stats.max_banks_in_wave = max_banks_in_wave;
    plan.stats.required_ring_capacity = ring_cap;
    plan.stats.kernarg_slab_bytes = static_cast<uint32_t>(slab_cursor);

    if (!validate_aql2_plan(dag, plan, err)) return false;

    *out_plan = std::move(plan);
    return true;
}

// ============================================================================
// 3. Two-Phase Adaptive HSA Wait (EMA-Guided BLOCKED + ACTIVE Tail)
// ============================================================================

struct AdaptiveWaitConfig {
    uint64_t draft_active_window_ns = kDefaultDraftActiveWindowNs;       // 350 us
    uint64_t v3_draft_active_window_ns = kDefaultV3DraftActiveWindowNs;  // 750 us
    uint64_t long_graph_threshold_ns = kDefaultLongGraphThresholdNs;     // 400 us
    uint64_t verify_tail_margin_ns = kDefaultVerifyTailMarginNs;         // 220 us
    uint64_t verify_active_cap_ns = kDefaultVerifyActiveCapNs;           // 350 us
    uint64_t min_ema_ns = kDefaultMinEmaNs;
    uint64_t max_ema_ns = kDefaultMaxEmaNs;
};

struct AdaptiveWaitPlan {
    bool use_active_first = false;
    uint64_t phase1_blocked_ticks = 0u; // Used when !use_active_first
    uint64_t active_window_ticks = 0u;  // Phase 1 for short graphs; Phase 2 tail for long graphs
    uint64_t total_budget_ticks = 0u;
    uint64_t est_gpu_ns = 0u;
};

struct AdaptiveWaitStats {
    uint64_t active_hits = 0u;          // Returned from HSA_WAIT_STATE_ACTIVE
    uint64_t blocked_early_hits = 0u;   // Long graph finished inside Phase 1 BLOCKED
    uint64_t blocked_fallback_hits = 0u;// Fell through to Phase 3 BLOCKED safety loop
    uint64_t timeouts = 0u;
    uint64_t total_waits = 0u;
};

class AdaptiveWaitTracker {
public:
    explicit AdaptiveWaitTracker(const AdaptiveWaitConfig& cfg = {}) noexcept : cfg_(cfg) {
        // Conservative initial seeds (ns) aligned to gfx1100 measured latencies.
        est_ns_[static_cast<size_t>(GraphKind::Verify)] = 6'000'000ULL;
        est_ns_[static_cast<size_t>(GraphKind::M1)] = 5'000'000ULL;
        est_ns_[static_cast<size_t>(GraphKind::MacroR2)] = 7'000'000ULL;
        est_ns_[static_cast<size_t>(GraphKind::Draft)] = 240'000ULL;
        est_ns_[static_cast<size_t>(GraphKind::DraftV3Chain)] = 600'000ULL;
        est_ns_[static_cast<size_t>(GraphKind::BatchDecode)] = 7'000'000ULL;
    }

    uint64_t estimate_ns(GraphKind kind) const noexcept {
        return est_ns_[kind_idx(kind)];
    }

    void update_ema(GraphKind kind, uint64_t measured_ns) noexcept {
        const size_t idx = kind_idx(kind);
        const uint64_t clamped = std::clamp(measured_ns, cfg_.min_ema_ns, cfg_.max_ema_ns);
        const uint64_t prev = est_ns_[idx];
        // est = 0.875 * est + 0.125 * measured (overflow-safe integer form)
        const uint64_t next = (prev - (prev >> 3)) + (clamped >> 3);
        est_ns_[idx] = std::clamp(next, cfg_.min_ema_ns, cfg_.max_ema_ns);
    }

    AdaptiveWaitPlan compute_plan(GraphKind kind,
                                  uint64_t timeout_ns,
                                  uint64_t timestamp_freq_hz) const noexcept {
        const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? kDefaultWaitTimeoutNs : timeout_ns;
        const uint64_t freq = (timestamp_freq_hz == 0u) ? 1'000'000'000ULL : timestamp_freq_hz;
        const uint64_t total_ticks = ns_to_hsa_ticks(eff_timeout_ns, freq);
        const uint64_t est = est_ns_[kind_idx(kind)];

        AdaptiveWaitPlan p{};
        p.total_budget_ticks = total_ticks;
        p.est_gpu_ns = est;

        if (kind == GraphKind::Draft || kind == GraphKind::DraftV3Chain ||
            (kind == GraphKind::BatchDecode && w151a::aql2_async_submit_enabled()) ||
            est <= cfg_.long_graph_threshold_ns) {
            p.use_active_first = true;
            const uint64_t desired_ns = (kind == GraphKind::BatchDecode && w151a::aql2_async_submit_enabled())
                                            ? w151a::kDefaultBatchDecodeActiveSpinNs
                                            : ((kind == GraphKind::DraftV3Chain)
                                                   ? cfg_.v3_draft_active_window_ns
                                                   : cfg_.draft_active_window_ns);
            const uint64_t active_ns = std::min(desired_ns, eff_timeout_ns);
            p.active_window_ticks = std::min(ns_to_hsa_ticks(active_ns, freq), total_ticks);
            p.phase1_blocked_ticks = 0u;
            return p;
        }

        // Long graph (Verify / M1 / MacroR2 / BatchDecode):
        //   Phase 1: BLOCKED for (est - 220 us) [0% CPU]
        //   Phase 2: ACTIVE tail capped at 350 us [< 0.25 us wakeup]
        //   Phase 3: BLOCKED fallback until deadline [hang-safe]
        p.use_active_first = false;
        const uint64_t sleep_ns = (est > cfg_.verify_tail_margin_ns)
                                      ? std::min(est - cfg_.verify_tail_margin_ns, eff_timeout_ns)
                                      : 0u;
        p.phase1_blocked_ticks = std::min(ns_to_hsa_ticks(sleep_ns, freq), total_ticks);
        p.active_window_ticks = std::min(
            ns_to_hsa_ticks(std::min(cfg_.verify_active_cap_ns, eff_timeout_ns), freq),
            total_ticks);
        return p;
    }

    // Executes monotonic deadline-guarded 2-phase wait for condition (signal_val < 1).
    // On timeout, invokes on_timeout_inactivate() and returns false.
    bool wait_lt_one(GraphKind kind,
                     uint64_t timeout_ns,
                     uint64_t timestamp_freq_hz,
                     const std::function<uint64_t()>& now_ticks_fn,
                     const std::function<int64_t(uint64_t wait_ticks, WaitState state)>& wait_fn,
                     const std::function<void()>& on_timeout_inactivate,
                     std::string* err = nullptr) noexcept {
        ++stats_.total_waits;
        if (!now_ticks_fn || !wait_fn) {
            detail::set_err(err, "AdaptiveWaitTracker::wait_lt_one: missing callback");
            return false;
        }
        const uint64_t freq = (timestamp_freq_hz == 0u) ? 1'000'000'000ULL : timestamp_freq_hz;
        // Wave-151-A: when NEFON_B4_AQL2_ASYNC_SUBMIT=1, BatchDecode uses bounded active spin +
        // 50 us micro-yield with ZERO 7 ms /dev/kfd WaitState::Blocked sleep.
        if (kind == GraphKind::BatchDecode && w151a::aql2_async_submit_enabled()) {
            const uint64_t start_ticks = now_ticks_fn();
            const bool ok = w151a::wait_batch_decode_no_blocked_sleep(
                timeout_ns,
                freq,
                now_ticks_fn,
                [&](uint64_t spin_ticks) noexcept { return wait_fn(spin_ticks, WaitState::Active); },
                [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
                [&]() noexcept {
                    ++stats_.timeouts;
                    if (on_timeout_inactivate) on_timeout_inactivate();
                });
            if (ok) {
                ++stats_.active_hits;
                const uint64_t now = now_ticks_fn();
                const uint64_t elapsed = (now >= start_ticks) ? (now - start_ticks) : 0u;
                update_ema(kind, hsa_ticks_to_ns(elapsed, freq));
                return true;
            }
            detail::set_err(err, "HSA BatchDecode async completion timeout (queue poisoned)");
            return false;
        }
        const AdaptiveWaitPlan plan = compute_plan(kind, timeout_ns, freq);
        const uint64_t start_ticks = now_ticks_fn();

        auto elapsed_from_start = [&]() -> uint64_t {
            const uint64_t now = now_ticks_fn();
            return (now >= start_ticks) ? (now - start_ticks) : 0u;
        };
        auto finish_success = [&]() {
            update_ema(kind, hsa_ticks_to_ns(elapsed_from_start(), freq));
            return true;
        };

        if (plan.use_active_first) {
            if (plan.active_window_ticks > 0u) {
                const int64_t got = wait_fn(plan.active_window_ticks, WaitState::Active);
                if (got < 1) {
                    ++stats_.active_hits;
                    return finish_success();
                }
            }
        } else {
            if (plan.phase1_blocked_ticks > 0u) {
                const int64_t got = wait_fn(plan.phase1_blocked_ticks, WaitState::Blocked);
                if (got < 1) {
                    ++stats_.blocked_early_hits;
                    return finish_success();
                }
            }
            const uint64_t el1 = elapsed_from_start();
            if (el1 < plan.total_budget_ticks && plan.active_window_ticks > 0u) {
                const uint64_t rem1 = plan.total_budget_ticks - el1;
                const uint64_t spin_ticks = std::min(plan.active_window_ticks, rem1);
                const int64_t got = wait_fn(spin_ticks, WaitState::Active);
                if (got < 1) {
                    ++stats_.active_hits;
                    return finish_success();
                }
            }
        }

        // Phase 3: hang-safe BLOCKED retry loop until monotonic deadline expires.
        for (;;) {
            const uint64_t elapsed = elapsed_from_start();
            if (elapsed >= plan.total_budget_ticks) {
                const int64_t poll = wait_fn(0u, WaitState::Active);
                if (poll < 1) {
                    ++stats_.blocked_fallback_hits;
                    return finish_success();
                }
                ++stats_.timeouts;
                if (on_timeout_inactivate) on_timeout_inactivate();
                detail::set_err(err, "HSA completion signal timeout (queue poisoned; got=" +
                                         std::to_string(poll) + ", expected<1)");
                return false;
            }
            const uint64_t rem = plan.total_budget_ticks - elapsed;
            const int64_t got = wait_fn(rem, WaitState::Blocked);
            if (got < 1) {
                ++stats_.blocked_fallback_hits;
                return finish_success();
            }
        }
    }

    const AdaptiveWaitStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

private:
    static constexpr size_t kind_idx(GraphKind kind) noexcept {
        const size_t i = static_cast<size_t>(kind);
        return (i < static_cast<size_t>(GraphKind::Count)) ? i : 0u;
    }

    AdaptiveWaitConfig cfg_{};
    std::array<uint64_t, static_cast<size_t>(GraphKind::Count)> est_ns_{};
    AdaptiveWaitStats stats_{};
};

// ============================================================================
// 4. Process-Shared HsaReplayQueue Pool (Fail-Closed Poison Quarantine)
// ============================================================================
// Eliminates cold hsa_queue_create / KFD HQD mapping spikes when switching
// between sessions/profiles (py_none, de_none, prose_low/high/max).
//
// Ownership & safety rules:
//   - Callers acquire an exclusive QueueLease for one replay_sync() (or hold
//     across a session's synchronous launch).
//   - Each session retains its own kernarg_slab_ + KernargSlabFlushTracker.
//   - On timeout/error, lease.mark_poisoned() is called -> on release, the pool
//     permanently quarantines/retires that queue (NEVER returned to idle list,
//     inactivated immediately, leaked safely if unquiesced to prevent GPU UAF).
//   - If consecutive creates fail, caller cleanly falls back to hipGraphLaunch.

struct SharedQueueKey {
    uint32_t domain = 0u;
    uint32_t bus = 0u;
    uint32_t device = 0u;
    uint32_t function = 0u;

    bool operator==(const SharedQueueKey& o) const noexcept {
        return domain == o.domain && bus == o.bus && device == o.device && function == o.function;
    }
};

struct SharedQueueKeyHash {
    size_t operator()(const SharedQueueKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.domain) << 32) |
                     (static_cast<uint64_t>(k.bus) << 16) |
                     (static_cast<uint64_t>(k.device) << 8) |
                     static_cast<uint64_t>(k.function);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct SharedQueueBackend {
    void* handle = nullptr;
    uint64_t signal_handle = 0u;
    uint32_t capacity = 0u;
    uint64_t timestamp_freq_hz = 1'000'000'000ULL;
    bool poisoned = false;
    bool awaiting_completion = false;
    uint64_t queue_uid = 0u;
    uint64_t reuse_count = 0u;
    uint64_t cached_read_index = 0u;
};

struct SharedQueuePoolOps {
    std::function<bool(const SharedQueueKey& key, uint32_t ring_capacity,
                       SharedQueueBackend* out, std::string* err)> create_queue;
    std::function<void(SharedQueueBackend& q)> inactivate_queue;
    std::function<bool(SharedQueueBackend& q)> is_quiesced;
    std::function<void(SharedQueueBackend& q)> destroy_queue;
};

struct SharedQueuePoolStats {
    uint64_t creates = 0u;
    uint64_t reuses = 0u;
    uint64_t poisoned_retirements = 0u;
    uint64_t leaked_unquiesced = 0u;
    uint64_t create_failures = 0u;
    uint64_t idle_evictions = 0u;
    uint64_t active_leases = 0u;
    uint64_t idle_queues = 0u;
};

class SharedReplayQueuePool {
public:
    class QueueLease {
    public:
        QueueLease() = default;
        QueueLease(const QueueLease&) = delete;
        QueueLease& operator=(const QueueLease&) = delete;

        QueueLease(QueueLease&& o) noexcept
            : pool_(std::exchange(o.pool_, nullptr)),
              key_(o.key_),
              backend_(std::move(o.backend_)) {}

        QueueLease& operator=(QueueLease&& o) noexcept {
            if (this != &o) {
                release();
                pool_ = std::exchange(o.pool_, nullptr);
                key_ = o.key_;
                backend_ = std::move(o.backend_);
            }
            return *this;
        }

        ~QueueLease() { release(); }

        explicit operator bool() const noexcept { return pool_ != nullptr && backend_ != nullptr; }
        SharedQueueBackend* get() noexcept { return backend_.get(); }
        const SharedQueueBackend* get() const noexcept { return backend_.get(); }
        SharedQueueBackend& operator*() noexcept { return *backend_; }
        SharedQueueBackend* operator->() noexcept { return backend_.get(); }

        bool is_poisoned() const noexcept { return backend_ == nullptr || backend_->poisoned; }
        void mark_poisoned() noexcept {
            if (backend_ != nullptr) backend_->poisoned = true;
        }
        void mark_submitted() noexcept {
            if (backend_ != nullptr) backend_->awaiting_completion = true;
        }
        void mark_completed() noexcept {
            if (backend_ != nullptr) backend_->awaiting_completion = false;
        }
        void release() noexcept {
            if (pool_ != nullptr && backend_ != nullptr) {
                pool_->return_queue(key_, std::move(backend_));
                pool_ = nullptr;
            }
        }

    private:
        friend class SharedReplayQueuePool;
        QueueLease(SharedReplayQueuePool* pool, SharedQueueKey key, std::unique_ptr<SharedQueueBackend> b) noexcept
            : pool_(pool), key_(key), backend_(std::move(b)) {}

        SharedReplayQueuePool* pool_ = nullptr;
        SharedQueueKey key_{};
        std::unique_ptr<SharedQueueBackend> backend_;
    };

    explicit SharedReplayQueuePool(SharedQueuePoolOps ops, size_t max_idle_per_key = 4u)
        : ops_(std::move(ops)), max_idle_per_key_(std::max<size_t>(1u, max_idle_per_key)) {}

    ~SharedReplayQueuePool() { shutdown(); }

    SharedReplayQueuePool(const SharedReplayQueuePool&) = delete;
    SharedReplayQueuePool& operator=(const SharedReplayQueuePool&) = delete;

    // Acquires a healthy, non-poisoned queue with capacity >= min_ring_capacity.
    // Reuses smallest suitable idle queue; creates fresh only on miss.
    QueueLease acquire(const SharedQueueKey& key,
                       uint32_t min_ring_capacity,
                       std::string* err = nullptr) {
        const uint32_t needed_cap = next_pow2_u32(std::max(min_ring_capacity, kMinRingCapacity));
        if (needed_cap == 0u) {
            detail::set_err(err, "SharedReplayQueuePool::acquire: ring capacity overflow");
            return {};
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            if (auto it = idle_.find(key); it != idle_.end()) {
                auto& vec = it->second;
                size_t best = vec.size();
                for (size_t i = 0; i < vec.size(); ++i) {
                    if (!vec[i]->poisoned && !vec[i]->awaiting_completion && vec[i]->capacity >= needed_cap) {
                        if (best == vec.size() || vec[i]->capacity < vec[best]->capacity) {
                            best = i;
                        }
                    }
                }
                if (best < vec.size()) {
                    std::unique_ptr<SharedQueueBackend> q = std::move(vec[best]);
                    vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(best));
                    ++q->reuse_count;
                    ++stats_.reuses;
                    ++stats_.active_leases;
                    --stats_.idle_queues;
                    return QueueLease(this, key, std::move(q));
                }
            }
        }

        auto fresh = std::make_unique<SharedQueueBackend>();
        if (!ops_.create_queue || !ops_.create_queue(key, needed_cap, fresh.get(), err)) {
            std::lock_guard<std::mutex> lock(mu_);
            ++stats_.create_failures;
            return {};
        }
        fresh->poisoned = false;
        fresh->awaiting_completion = false;
        fresh->reuse_count = 0u;
        {
            std::lock_guard<std::mutex> lock(mu_);
            fresh->queue_uid = ++next_uid_;
            ++stats_.creates;
            ++stats_.active_leases;
        }
        return QueueLease(this, key, std::move(fresh));
    }

    SharedQueuePoolStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }

    size_t quarantined_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return quarantined_uids_.size();
    }

    bool is_uid_quarantined(uint64_t uid) const {
        if (uid == 0u) return false;
        std::lock_guard<std::mutex> lock(mu_);
        return quarantined_uids_.find(uid) != quarantined_uids_.end();
    }

    // Reclaims a quarantined backend ONLY when `prove_quiesced_fn` explicitly proves that the
    // GPU queue has drained and completion signal retired. Otherwise leaves queue+signal quarantined.
    bool try_reclaim_quarantined(uint64_t uid,
                                 const std::function<bool(SharedQueueBackend&)>& prove_quiesced_fn) noexcept {
        if (uid == 0u || !prove_quiesced_fn) return false;
        std::unique_ptr<SharedQueueBackend> target;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (quarantined_uids_.find(uid) == quarantined_uids_.end()) return false;
            for (size_t i = 0u; i < quarantined_backends_.size(); ++i) {
                if (quarantined_backends_[i] && quarantined_backends_[i]->queue_uid == uid) {
                    target = std::move(quarantined_backends_[i]);
                    quarantined_backends_.erase(
                        quarantined_backends_.begin() + static_cast<std::ptrdiff_t>(i));
                    break;
                }
            }
            if (!target) return false;
        }
        const bool quiesced = prove_quiesced_fn(*target);
        if (!quiesced) {
            std::lock_guard<std::mutex> lock(mu_);
            quarantined_backends_.push_back(std::move(target));
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            quarantined_uids_.erase(uid);
        }
        target->poisoned = false;
        target->awaiting_completion = false;
        if (ops_.destroy_queue) ops_.destroy_queue(*target);
        return true;
    }

    void shutdown() noexcept {
        std::unordered_map<SharedQueueKey, std::vector<std::unique_ptr<SharedQueueBackend>>, SharedQueueKeyHash> to_destroy;
        {
            std::lock_guard<std::mutex> lock(mu_);
            to_destroy.swap(idle_);
            stats_.idle_queues = 0u;
        }
        for (auto& [k, vec] : to_destroy) {
            (void)k;
            for (auto& q : vec) {
                retire_backend_unlocked_io(std::move(q));
            }
        }
    }

private:
    void retire_backend_unlocked_io(std::unique_ptr<SharedQueueBackend> q) noexcept {
        if (!q) return;
        if (ops_.inactivate_queue) ops_.inactivate_queue(*q);
        const bool quiesced = ops_.is_quiesced ? ops_.is_quiesced(*q) : (!q->poisoned && !q->awaiting_completion);
        if (quiesced) {
            if (ops_.destroy_queue) ops_.destroy_queue(*q);
            return;
        }
        // Fail-safe Astra P0-(b) / W81-03a: refuse to destroy/free an unquiesced queue OR signal
        // and retain the backend handle in quarantine until explicitly proven quiesced.
        std::lock_guard<std::mutex> lock(mu_);
        ++stats_.leaked_unquiesced;
        quarantined_uids_.insert(q->queue_uid);
        quarantined_backends_.push_back(std::move(q));
    }

    void return_queue(const SharedQueueKey& key, std::unique_ptr<SharedQueueBackend> q) noexcept {
        bool retire_poisoned = false;
        std::unique_ptr<SharedQueueBackend> evicted;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stats_.active_leases > 0u) --stats_.active_leases;
            if (q->poisoned || q->awaiting_completion) {
                ++stats_.poisoned_retirements;
                retire_poisoned = true;
            } else {
                auto& vec = idle_[key];
                if (vec.size() >= max_idle_per_key_) {
                    // Evict oldest idle queue to bound HQD footprint.
                    evicted = std::move(vec.front());
                    vec.erase(vec.begin());
                    --stats_.idle_queues;
                    ++stats_.idle_evictions;
                }
                vec.push_back(std::move(q));
                ++stats_.idle_queues;
            }
        }
        if (retire_poisoned) {
            retire_backend_unlocked_io(std::move(q));
        }
        if (evicted) {
            retire_backend_unlocked_io(std::move(evicted));
        }
    }

    SharedQueuePoolOps ops_{};
    size_t max_idle_per_key_ = 4u;
    mutable std::mutex mu_;
    uint64_t next_uid_ = 0u;
    std::unordered_map<SharedQueueKey, std::vector<std::unique_ptr<SharedQueueBackend>>, SharedQueueKeyHash> idle_;
    std::vector<std::unique_ptr<SharedQueueBackend>> quarantined_backends_;
    std::unordered_set<uint64_t> quarantined_uids_;
    SharedQueuePoolStats stats_{};
};

} // namespace aql2_w81
} // namespace nemochonk
} // namespace hf
