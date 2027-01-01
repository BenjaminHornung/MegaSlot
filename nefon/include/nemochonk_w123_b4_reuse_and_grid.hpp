#pragma once
// ============================================================================
// Wave-123-E (Astra 6.3 High Rank A + Rank B): opt-in B=4 top-K reuse & scan-grid
// helpers. Pure C++20 header (zero CUDA/HIP dependency): shared by the engine,
// /api/stats telemetry and the standalone CPU unit test
// (nefon/tests/test_w123_e_b4_reuse_and_grid_cpu.cpp).
//
//   NEFON_B4_LOCAL_TOPK_REUSE     (default "0")  -> Fix A1
//   NEFON_B4_ACTIVE_LEN_SCAN_GRID (default "0")  -> Fix B1
// Both default OFF: with either flag unset the engine reproduces the d6f3021
// branch decisions bit-for-bit (the CPU test proves it).
//
// Fix A1 -- stop an idle Pro VII from vetoing local V4_M2_REUSE_M1_TOPK.
//   E:42788 vetoes batch top-K reuse whenever pro7_b4_multi_slot_active() is true
//   (the W109 Opus P0 guard: the DsaDecodeBatchSlots RPC ships d_idx_q_ /
//   d_idx_w_scaled_, which are stale when the m=1 top-K is reused). But the RPC
//   can decline for purely structural reasons BEFORE it reads any query: M > 4
//   (kMaxPro7Slots), every slot below the Pro VII crossover, a missing slab packet,
//   a mismatched KV mode, a capturing stream, ... In those cases the sidecar is
//   never called, yet the veto still forces a fresh PCIe index scan on every
//   read-only micro-pass (24 layer scans per deep V4 round instead of 8).
//   b4_packet_will_use_pro7() reproduces EXACTLY the side-effect-free pre-flight
//   gate of pro7_try_attend_batch_slots_layer() (E:32488-32536) plus its call-site
//   conditions (E:43022-43025), evaluated on the same state. The veto is then
//   applied only when the RPC would really fire. Whenever reuse is allowed the
//   RPC gate (!v4_m2_reuse_topk_here) stays closed, so the two decisions can
//   never disagree: the sidecar either gets fresh queries or is not called.
//
// Fix A1 stash contract. Reuse on a batch packet additionally requires the m=1
//   stash to have been produced for the identical packet: generation (forward
//   chunk seq id), layer, row count M, slot ids, physical slot bases, row lens,
//   last positions, prefix lens, slab mode and the armed span/tombstone masks.
//   Any mismatch fails closed to a fresh scan (b4_topk_reuse_veto_mismatch).
//
// Fix B1 -- right-size the spilled B=4 stream-index scan grid.
//   E:43118 hands the PHYSICAL slot capacity (batch_slot_cap == 2,097,152 after
//   the W108-A spill) to the stream-index partitioner as max_seq_cap, so
//   compute_stream_decode_partitions() schedules the 192-CTA ceiling even for an
//   8,192-row slot. max_seq_cap only bounds P (the kernel derives its scan range
//   from *d_past_len + M on device) and the solo path already passes its live
//   length (max_seq_live = past_len + M). b4_active_len_seq_cap() returns the
//   live scan length rounded up to a topk multiple, lifted to a minimum partition
//   floor so short rows still keep several CTAs in flight across PCIe, and
//   clamped to <= slot_cap so the dense fallback (which sizes its score stride
//   from the same value) can never truncate a scan.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "nemochonk_pro7_ipc_client.hpp"   // pro7_ipc::route_batch_slot_dsa (the RPC's own router)
#include "nemochonk_stream_index.hpp"      // compute_stream_decode_partitions, kStreamIndexMaxDecodeP

namespace hf::nemochonk::w123 {

// ---------------------------------------------------------------------------
// Fix A1: will the Pro VII multi-slot RPC actually fire for this packet/layer?
// ---------------------------------------------------------------------------

struct B4Pro7RouteInput {
    // call-site gates (E:43018-43025), all evaluated before any side effect
    bool     multi_slot_active = false;  // pro7_b4_multi_slot_active()
    bool     pkt_valid         = false;  // h_batch_pkt_ != nullptr && h_batch_pkt_->slab_mode
    bool     sparse_mode       = false;  // dsa_sparse_mode (RPC lives inside `if (dsa_sparse_mode)`)
    bool     pageable_ptrs_ok  = false;  // h_dsa_kv_pageable_ != nullptr && h_dsa_idx_k_pageable_ != nullptr
    bool     residency_ok      = false;  // batch_native_2mib || (batch_slab_mode_ && dsa_kv_is_host_ && dsa_idx_is_host_)
    // pre-flight mode/shape gates (E:32490-32500)
    bool     mode_ok           = false;  // !hsr_vram_only && !per_head_alpha && !logm_merges && !span && !tombstone
                                         // && !audit && kv_mode==K4V2 && idx_int4 && head/dim/row-byte ABI checks
    bool     layer_ok          = false;  // 0 <= qo < kDsaLayers && idx_o == qo
    bool     dev_ptrs_ok       = false;  // q/idx_q/idx_w/attn_out/stream present && !capturing
    int      M                 = 0;      // packed packet rows
    uint64_t slot_phys_stride  = 0;      // batch_slot_cap passed to the RPC (!= 0)
    // per-row routing (E:32513-32536), identical to the RPC's own loop
    const int32_t* gdp_slots   = nullptr;  // h_batch_pkt_->gdp_slots
    const int32_t* row_lens    = nullptr;  // h_batch_pkt_->row_lens
    int      n_rows            = 0;      // valid entries behind the two arrays (>= M)
    int      dsa_topk          = 2048;   // cfg_.dsa_topk (clamped here exactly like the RPC)
    int      slot_hot_vram_cap = 0;      // slot_hot_vram_cap_
    int      pro7_min_pos      = 0;      // pro7_effective_min_pos()
    uint32_t pro7_num_slots    = 0;      // pro7_client_.num_slots()
    uint64_t pro7_slot_stride  = 0;      // pro7_client_.slot_stride()
    bool     hot_vram_tier_active = false;  // hot_vram_tier_active_
};

// Pure, deterministic: true iff pro7_try_attend_batch_slots_layer() would pass
// every side-effect-free gate AND at least one row routes to Pro7Hbm2. It never
// consults mutable sync state (pro7_slot_synced_rows_), so a "true" may still
// fall back later -- that direction is safe (fresh queries were projected).
[[nodiscard]] inline bool b4_packet_will_use_pro7(const B4Pro7RouteInput& in) noexcept {
    if (!in.multi_slot_active || !in.pkt_valid || !in.sparse_mode || !in.pageable_ptrs_ok ||
        !in.residency_ok || !in.mode_ok || !in.layer_ok || !in.dev_ptrs_ok) {
        return false;
    }
    if (in.M < 1 || in.M > static_cast<int>(hf::pro7_sidecar::kMaxPro7Slots)) return false;  // M > 4 never fits the RPC
    if (in.slot_phys_stride == 0u) return false;
    if (!in.gdp_slots || !in.row_lens || in.n_rows < in.M) return false;
    if (in.pro7_num_slots == 0u || in.pro7_slot_stride == 0u) return false;
    const int topk_cap = std::clamp(in.dsa_topk, 1, static_cast<int>(hf::pro7_sidecar::kMaxTopK));
    bool any_spilled = false;
    for (int b = 0; b < in.M; ++b) {
        const int slot    = in.gdp_slots[b];
        const int row_len = in.row_lens[b];
        if (slot < 0 || static_cast<uint32_t>(slot) >= in.pro7_num_slots ||
            row_len <= 0 || static_cast<uint64_t>(row_len) > in.pro7_slot_stride) {
            return false;
        }
        pro7_ipc::BatchSlotRouteInput ri{};
        ri.slot_id                = slot;
        ri.row_len                = row_len;
        ri.dsa_topk               = topk_cap;
        ri.slot_hot_vram_cap      = in.slot_hot_vram_cap;
        ri.pro7_min_pos           = in.pro7_min_pos;
        ri.pro7_num_slots         = in.pro7_num_slots;
        ri.pro7_slot_stride       = in.pro7_slot_stride;
        ri.hot_vram_tier_active   = in.hot_vram_tier_active;
        ri.pro7_b4_multi_slot_ready = true;
        if (pro7_ipc::route_batch_slot_dsa(ri).route == pro7_ipc::BatchSlotDsaRoute::Pro7Hbm2) {
            any_spilled = true;
        }
    }
    return any_spilled;
}

// Fix A1 veto policy for a BATCH packet (d_batch_pkt != nullptr).
//   flag OFF: legacy d6f3021 veto (iff pro7_b4_multi_slot_active())  -- bit-for-bit.
//   flag ON : veto iff the RPC would really fire.
[[nodiscard]] constexpr bool b4_reuse_veto_pro7(bool local_topk_reuse_flag,
                                                 bool pro7_multi_slot_active,
                                                 bool packet_will_use_pro7) noexcept {
    return local_topk_reuse_flag ? packet_will_use_pro7 : pro7_multi_slot_active;
}

// ---------------------------------------------------------------------------
// Fix A1 stash contract: the m=1 stash must belong to the identical packet.
// ---------------------------------------------------------------------------

inline constexpr int kB4StashMaxRows = 16;  // >= NemoChonkEngine::MAX_BATCH_SPEC_M (static_assert'd in the engine)

struct B4PktRows {
    const int32_t* gdp_slots      = nullptr;
    const int32_t* slot_phys_base = nullptr;
    const int32_t* row_lens       = nullptr;
    const int32_t* row_last_pos   = nullptr;
    const int32_t* prefix_lens    = nullptr;
};

struct B4TopkStashRecord {
    bool     valid             = false;
    uint64_t seq_id            = 0;    // forward_chunk_seq_id_ (generation / step)
    int      qo                = -1;   // DSA layer
    int      m                 = 0;    // packed rows
    uint8_t  slab_mode         = 0;
    bool     span_mask_armed   = false;
    bool     tombstone_armed   = false;
    int32_t  gdp_slots[kB4StashMaxRows]      = {};
    int32_t  slot_phys_base[kB4StashMaxRows] = {};
    int32_t  row_lens[kB4StashMaxRows]       = {};
    int32_t  row_last_pos[kB4StashMaxRows]   = {};
    int32_t  prefix_lens[kB4StashMaxRows]    = {};
};

[[nodiscard]] constexpr bool b4_pkt_rows_ok(const B4PktRows& p, int m) noexcept {
    return m >= 1 && m <= kB4StashMaxRows && p.gdp_slots && p.slot_phys_base && p.row_lens &&
           p.row_last_pos && p.prefix_lens;
}

// Called where the m=1 stash is written. Returns false (and clears rec) when the
// packet cannot be recorded -- reuse then fails closed on the next pass.
inline bool b4_stash_record_capture(B4TopkStashRecord& rec, const B4PktRows& p, int m, uint8_t slab_mode,
                                    uint64_t seq_id, int qo, bool span_mask_armed,
                                    bool tombstone_armed) noexcept {
    rec = B4TopkStashRecord{};
    if (!b4_pkt_rows_ok(p, m)) return false;
    rec.valid = true;
    rec.seq_id = seq_id;
    rec.qo = qo;
    rec.m = m;
    rec.slab_mode = slab_mode;
    rec.span_mask_armed = span_mask_armed;
    rec.tombstone_armed = tombstone_armed;
    for (int i = 0; i < m; ++i) {
        rec.gdp_slots[i]      = p.gdp_slots[i];
        rec.slot_phys_base[i] = p.slot_phys_base[i];
        rec.row_lens[i]       = p.row_lens[i];
        rec.row_last_pos[i]   = p.row_last_pos[i];
        rec.prefix_lens[i]    = p.prefix_lens[i];
    }
    return true;
}

// Exact-match validation on the read-only pass. ANY difference -> false.
[[nodiscard]] inline bool b4_stash_record_matches(const B4TopkStashRecord& rec, const B4PktRows& p, int m,
                                                  uint8_t slab_mode, uint64_t seq_id, int qo,
                                                  bool span_mask_armed, bool tombstone_armed) noexcept {
    if (!rec.valid) return false;
    if (rec.seq_id != seq_id || rec.qo != qo || rec.m != m || rec.slab_mode != slab_mode ||
        rec.span_mask_armed != span_mask_armed || rec.tombstone_armed != tombstone_armed) {
        return false;
    }
    if (!b4_pkt_rows_ok(p, m)) return false;
    for (int i = 0; i < m; ++i) {
        if (rec.gdp_slots[i] != p.gdp_slots[i] || rec.slot_phys_base[i] != p.slot_phys_base[i] ||
            rec.row_lens[i] != p.row_lens[i] || rec.row_last_pos[i] != p.row_last_pos[i] ||
            rec.prefix_lens[i] != p.prefix_lens[i]) {
            return false;
        }
    }
    return true;
}

// Telemetry classification of one batch read-only layer that wanted to reuse.
enum class B4ReuseDecision : uint8_t { Hit = 0, VetoPro7 = 1, VetoMismatch = 2 };

[[nodiscard]] constexpr B4ReuseDecision b4_classify_reuse(bool reuse_here, bool veto_pro7,
                                                          bool stash_ok) noexcept {
    if (reuse_here) return B4ReuseDecision::Hit;
    if (veto_pro7) return B4ReuseDecision::VetoPro7;
    if (!stash_ok) return B4ReuseDecision::VetoMismatch;
    return B4ReuseDecision::VetoMismatch;  // only other non-veto, non-hit reason: structural guard (counted as mismatch)
}

struct B4ReuseTelemetry {
    bool     local_topk_reuse_enabled = false;  // NEFON_B4_LOCAL_TOPK_REUSE
    bool     active_len_grid_enabled  = false;  // NEFON_B4_ACTIVE_LEN_SCAN_GRID
    uint64_t topk_reuse_hits          = 0;      // m=2/m=3 batch layers served from the m=1 stash
    uint64_t topk_reuse_veto_pro7     = 0;      // reuse vetoed because the RPC would/did fire
    uint64_t topk_reuse_veto_mismatch = 0;      // reuse vetoed by the stash contract (flag ON only)
    uint64_t idx_scans_m1             = 0;      // local slab index scans on the writing pass
    uint64_t idx_scans_m2m3           = 0;      // local slab index scans on read-only passes
    [[nodiscard]] constexpr uint64_t idx_scans_total() const noexcept { return idx_scans_m1 + idx_scans_m2m3; }
};

// ---------------------------------------------------------------------------
// Fix B1: active-length stream-index scan grid.
// ---------------------------------------------------------------------------

// Minimum CTAs kept in flight when the live length is tiny: each partition
// streams a contiguous key range over PCIe, so 1-2 CTAs would leave the link
// idle on an 8K-row slot. 8 == 1,024 keys/CTA at topk 2,048 (vs 43 keys/CTA at
// the legacy 192-CTA ceiling) and still 24x fewer CTAs than legacy.
inline constexpr int kB4ActiveLenMinPartitions = 8;

struct B4ActiveLenGridInput {
    bool     enabled          = false;  // NEFON_B4_ACTIVE_LEN_SCAN_GRID
    int      scan_len         = 0;      // rows the kernel will read: row_last_pos[sb] + m_now
    int      slot_cap         = 0;      // physical batch_slot_cap (the legacy max_seq_cap)
    int      topk             = 2048;
    size_t   scores_buf_bytes = 0;
    int      m_now            = 1;
    int      pcie_min_ctas    = 0;
    bool     idx_is_vram      = false;
};

// max_seq_cap handed to the partitioner / dense fallback.
//   flag OFF, slot_cap <= 0 or unknown scan_len  -> slot_cap (legacy, bit-for-bit)
//   flag ON -> clamp(round_up(max(scan_len, floor), topk), 1, slot_cap)
[[nodiscard]] constexpr int b4_active_len_seq_cap(const B4ActiveLenGridInput& in) noexcept {
    if (!in.enabled || in.slot_cap <= 0 || in.scan_len <= 0) return in.slot_cap;
    const int64_t align     = in.topk > 0 ? in.topk : 1;
    const int floor_p = in.idx_is_vram ? kB4ActiveLenMinPartitions :
        std::clamp(in.pcie_min_ctas, kB4ActiveLenMinPartitions, kStreamIndexMaxDecodeP);
    const int64_t floor_cap = static_cast<int64_t>(floor_p) * align;
    int64_t cap = ((static_cast<int64_t>(in.scan_len) + align - 1) / align) * align;
    cap = std::max(cap, floor_cap);
    cap = std::min(cap, static_cast<int64_t>(in.slot_cap));
    return static_cast<int>(std::max<int64_t>(cap, 1));
}

// Resulting CTA partition count for the stream-index decode scan.
[[nodiscard]] inline int b4_active_len_partitions(const B4ActiveLenGridInput& in) noexcept {
    const int cap = b4_active_len_seq_cap(in);
    return compute_stream_decode_partitions(
        in.scores_buf_bytes, in.m_now, in.topk, kStreamIndexMaxDecodeP,
        static_cast<size_t>(std::max(0, cap)));
}

// Explicit idx residency for launch_dsa_idx_score_topk_stream_dpos(idx_is_vram=...):
// mirrors the solo dpos rule at E:43557 -- VRAM only when the idx pool is neither
// the native pinned pool nor flagged host. Removes the hipPointerGetAttributes
// probe at K:33906/33941 on the validated B=4 slab path (host launch parameter,
// zero kernel ABI change). A wrong flag could only change the cache modifier.
[[nodiscard]] constexpr int b4_idx_is_vram(bool idx_native, bool dsa_idx_is_host) noexcept {
    return (!idx_native && !dsa_idx_is_host) ? 1 : 0;
}

} // namespace hf::nemochonk::w123
