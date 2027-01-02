#pragma once
// ============================================================================
// Wave-125-B: two complementary, zero-extra-VRAM B=4 decode speed multipliers.
//
//   NEFON_B4_PER_ROW_SPECDEPTH=1 (default OFF)
//     Per-SLOT SpecDepth decisions (instead of the batch-worst-H vote) + REAL
//     active-row compaction of the V4 m=2..k micro-passes: on a MIXED step only
//     the hard slots' rows (M_hard of M) run the deep micro-passes; the easy
//     slots keep their exact m=1 (1x base depth) state and skip the DSA / GDP /
//     QKV / shared-expert compute and the PCIe KV gathers entirely. The legacy
//     NEFON_B4_SPECDEPTH batch vote is kept bit-for-bit for the all-easy route
//     (step_v4_active=false) and for flag OFF.
//
//   NEFON_B4_KV_GATHER_STASH=1 (default OFF)
//     Stash the gathered K4V2 rows of the ACTIVE DSA layer (<= 16 rows x topk x
//     256 B = 8.00 MiB) inside the lifetime-dead d_idx_scores_ tail of the
//     existing d_shared_big_ alias pool, written ONCE at m=1 and read linearly
//     from VRAM by the m=1/m=2/m=3 MQA kernels (bit-identical: the stash is a
//     byte copy and the kernel's validity logic is unchanged).
//
// Pure C++20 header (zero CUDA/HIP runtime dependencies; 100% CPU-testable).
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::w125b {

// Mirrors NemoChonkEngine::MAX_BATCH_SPEC_M / MAX_BATCH_SLOTS (static_assert'd in the engine).
inline constexpr int kMaxRows = 16;

constexpr bool b4_stash_all_m_shape(int rows, int heads) noexcept {
    return rows >= 1 && rows <= kMaxRows && heads > 0;
}
inline constexpr int kMaxSlots = 8;
inline constexpr int kV4Pairs = 8;         // v4_nested::kNumL3Pairs
inline constexpr int kKvRowBytes = 256;    // K4V2 (EDEN) row: 128 B K + 64 B V + scales
inline constexpr int kBatchPktBytes = 1280; // sizeof(BatchDecodePacket)
inline constexpr int kSpecDepthMaxKMicro = 3;

// ============================================================================
// 1. Per-slot SpecDepth decision (replaces the batch-worst-H poisoning)
// ============================================================================

enum class B4SlotDepth : uint8_t { Easy = 0, Hard = 1 };

// Exact per-slot classification (telemetry precedence mirrors the legacy batch reject order).
enum class B4SlotReason : uint8_t {
    Skipped = 0,          // effort=none slot (batch_slot_v4_skip_) -> does not need V4 -> 1x base
    Easy = 1,             // H_min(p0) <= threshold -> 1x base
    NoDraft = 2,          // dk <= 0 or no fresh draft probability -> fail closed for THIS slot only
    InvalidProb = 3,      // non-finite / <= 0 draft probability -> fail closed for THIS slot only
    PersistentSlot = 4,   // persistent stop-guarded slot with allow_with_persistent = 0
    HardSlot = 5,         // H_min(p0) above threshold
    InvalidInput = 6,     // slot id out of range (fail closed: every slot hard)
};
inline constexpr int kB4SlotReasonCount = 7;
inline constexpr const char* kB4SlotReasonStr[kB4SlotReasonCount] = {
    "skipped", "easy", "no_draft", "invalid_prob", "persistent_slot", "hard_slot", "invalid_input",
};

struct B4PerSlotInput {
    int B = 0;
    int M = 0;
    int max_slots = kMaxSlots;
    const int32_t* slot_ids = nullptr;             // [B]
    const int* slot_dk = nullptr;                  // [B] ORIGINAL pre-mask draft count (cg_ass pre-mask!)
    const bool* slot_v4_skip = nullptr;            // [max_slots] effort=none
    const int32_t* slot_stop_tok = nullptr;        // [B] >= 0 marks a persistent verify slot
    const float* last_draft_prob = nullptr;        // [max_slots]
    const bool* last_draft_prob_valid = nullptr;   // [max_slots]
    const int* row_off = nullptr;                  // [B] starting flat row per slot (res.row_off)
    float h_easy_nats = 0.20f;
    bool allow_with_persistent = false;
    float h_easy_persistent_nats = -1.0f;          // < 0 => h_easy_nats (never looser: clamped <= h_easy)
    // Wave-134-D (default OFF / bit-identical legacy when zeroed):
    // NoDraft EMA rescue: when a slot has no fresh draft prob but its recent EMA entropy is easy,
    // classify as Easy instead of fail-closed Hard. EMA is tracked/reset by the engine.
    bool nodraft_ema_rescue = false;
    const float* slot_ema_h = nullptr;             // [max_slots] EMA of H_min(p0), nats
    const bool* slot_ema_valid = nullptr;           // [max_slots]
    // Schmitt-trigger hysteresis band (nats) on h_easy. 0.0 => legacy exact threshold.
    float hysteresis_nats = 0.0f;
    const uint8_t* prev_easy = nullptr;             // [max_slots] 1 = previous step classified Easy
};

struct B4PerSlotPlan {
    bool valid = false;
    int rows_total = 0;        // M
    int rows_hard = 0;         // M_hard
    int hard_slots = 0;
    int easy_slots = 0;
    int nodraft_slots = 0;
    int evaluated_slots = 0;   // non-skipped slots (legacy eval_cnt)
    bool all_skipped = false;  // every slot effort=none => legacy keeps full V4 (AllSkipped)
    bool all_easy = false;     // every evaluated slot easy  => legacy route_base_1x1 (step_v4_active=false)
    bool all_hard = false;     // M_hard == M                => legacy full V4, zero compaction overhead
    bool mixed = false;        // 0 < M_hard < M             => active-row compaction
    bool any_nodraft = false;  // at least one NoDraft/InvalidProb slot
    bool nodraft_rescued = false; // any_nodraft && mixed: a NoDraft slot no longer poisons the whole batch
    uint32_t hard_mask = 0u;   // bit b set => slot b hard (graph-key quantity; 0 => no compaction)
    float max_hard_h = 0.0f;
    float max_easy_h = 0.0f;
    B4SlotDepth depth[kMaxSlots] = {};
    B4SlotReason reason[kMaxSlots] = {};
    float h_min[kMaxSlots] = {};
    int rows[kMaxSlots] = {};
    int32_t hard_row_map[kMaxRows] = {};  // [rows_hard] original flat row index of compacted row i
    // Wave-134-D telemetry (default 0; bit-identical legacy when features OFF):
    int nodraft_ema_rescued_slots = 0;    // NoDraft slots classified Easy by EMA rescue
    int hysteresis_holds = 0;              // slots kept Easy by hysteresis band (would be Hard at base h_easy)
    uint8_t easy_out[kMaxSlots] = {};      // 1 if slot ended Easy (next-step hysteresis state; indexed by slot b)
};

// Pure per-slot classifier (no M / row bookkeeping). `slot_stop_tok` may be null.
// Wave-134-D: optional NoDraft EMA rescue + hysteresis band (both default OFF / bit-identical legacy).
inline void classify_b4_specdepth_slot(
    int slot, int dk, bool persistent, const B4PerSlotInput& in, float h_pers,
    B4SlotDepth& depth, B4SlotReason& reason, float& h_min) noexcept
{
    depth = B4SlotDepth::Hard;
    reason = B4SlotReason::InvalidInput;
    h_min = 0.0f;
    if (slot < 0 || slot >= in.max_slots) return;                 // InvalidInput (hard)
    if (in.slot_v4_skip && in.slot_v4_skip[slot]) {
        depth = B4SlotDepth::Easy; reason = B4SlotReason::Skipped; return;
    }
    if (persistent) {
        if (!in.allow_with_persistent) { reason = B4SlotReason::PersistentSlot; return; }
    }
    // Wave-134-D hysteresis: when previously Easy, keep Easy up to h_easy + hysteresis (Schmitt trigger).
    const float hyst = (std::isfinite(in.hysteresis_nats) && in.hysteresis_nats > 0.0f)
        ? std::min(in.hysteresis_nats, 0.25f) : 0.0f;
    const bool was_easy = (hyst > 0.0f && in.prev_easy && slot >= 0 && slot < in.max_slots &&
                           in.prev_easy[slot] != 0u);
    const float base_thr = (persistent ? h_pers : in.h_easy_nats);
    const float thr = base_thr + (was_easy ? hyst : 0.0f);

    if (dk <= 0 || !in.last_draft_prob_valid[slot]) {
        // Wave-134-D: NoDraft EMA rescue (fail-closed). Only rescues NoDraft (not InvalidProb).
        if (in.nodraft_ema_rescue && in.slot_ema_valid && in.slot_ema_h &&
            in.slot_ema_valid[slot]) {
            const float ema_h = in.slot_ema_h[slot];
            if (std::isfinite(ema_h) && ema_h >= 0.0f && ema_h <= thr) {
                h_min = ema_h;
                depth = B4SlotDepth::Easy; reason = B4SlotReason::Easy; return; // EMA-rescued NoDraft
            }
        }
        reason = B4SlotReason::NoDraft; return;
    }
    const float p0 = in.last_draft_prob[slot];
    if (!std::isfinite(p0) || p0 <= 0.0f) { reason = B4SlotReason::InvalidProb; return; }
    const float clamped = std::clamp(p0, 1e-7f, 1.0f);
    h_min = -std::log(clamped);
    if (h_min > thr) { reason = B4SlotReason::HardSlot; return; }
    depth = B4SlotDepth::Easy; reason = B4SlotReason::Easy;
}

// Full per-slot plan incl. the compaction row map. Returns false (plan.valid=false, all slots hard)
// on malformed input so the caller fails closed to the legacy full-V4 path.
[[nodiscard]] inline bool resolve_b4_specdepth_per_slot(const B4PerSlotInput& in, B4PerSlotPlan& out) noexcept
{
    out = B4PerSlotPlan{};
    const bool ok = in.B > 0 && in.B <= in.max_slots && in.M > 0 && in.M <= kMaxRows &&
                    in.slot_ids && in.slot_dk && in.row_off && in.last_draft_prob &&
                    in.last_draft_prob_valid && in.h_easy_nats >= 0.0f && std::isfinite(in.h_easy_nats);
    if (!ok) return false;
    const float h_pers = (std::isfinite(in.h_easy_persistent_nats) && in.h_easy_persistent_nats >= 0.0f)
        ? std::min(in.h_easy_persistent_nats, in.h_easy_nats) : in.h_easy_nats;
    out.rows_total = in.M;
    int map_n = 0;
    const float hyst = (std::isfinite(in.hysteresis_nats) && in.hysteresis_nats > 0.0f)
        ? std::min(in.hysteresis_nats, 0.25f) : 0.0f;
    for (int b = 0; b < in.B; ++b) {
        const int slot = in.slot_ids[b];
        const bool persistent = in.slot_stop_tok && in.slot_stop_tok[b] >= 0;
        B4SlotDepth depth; B4SlotReason reason; float h_min;
        classify_b4_specdepth_slot(slot, in.slot_dk[b], persistent, in, h_pers, depth, reason, h_min);
        // Wave-134-D telemetry: detect EMA-rescued NoDraft and hysteresis holds.
        const bool raw_nodraft = (slot >= 0 && slot < in.max_slots &&
                                  (in.slot_dk[b] <= 0 || !in.last_draft_prob_valid[slot]) &&
                                  !(in.slot_v4_skip && in.slot_v4_skip[slot]) &&
                                  !(persistent && !in.allow_with_persistent));
        const bool ema_rescued = raw_nodraft && in.nodraft_ema_rescue &&
                                 depth == B4SlotDepth::Easy && reason == B4SlotReason::Easy;
        if (ema_rescued) ++out.nodraft_ema_rescued_slots;
        if (hyst > 0.0f && depth == B4SlotDepth::Easy && reason == B4SlotReason::Easy && !ema_rescued) {
            const bool was_easy = (in.prev_easy && slot >= 0 && slot < in.max_slots && in.prev_easy[slot] != 0u);
            const float base_thr = (persistent ? h_pers : in.h_easy_nats);
            if (was_easy && std::isfinite(h_min) && h_min > base_thr && h_min <= base_thr + hyst) {
                ++out.hysteresis_holds;
            }
        }
        // Rows of slot b: 1 (base) + ORIGINAL dk, bounded by the next slot's start / M.
        int rows = 1 + std::max(0, in.slot_dk[b]);
        if (in.slot_dk[b] <= 0) rows = 1;
        const int ro = in.row_off[b];
        const int next = (b + 1 < in.B) ? in.row_off[b + 1] : in.M;
        if (ro < 0 || ro >= in.M) { out = B4PerSlotPlan{}; return false; }
        rows = std::min(rows, std::max(0, next - ro));
        out.depth[b] = depth; out.reason[b] = reason; out.h_min[b] = h_min; out.rows[b] = rows;
        out.easy_out[b] = (depth == B4SlotDepth::Easy) ? 1u : 0u;
        if (reason == B4SlotReason::NoDraft || reason == B4SlotReason::InvalidProb) ++out.nodraft_slots;
        if (reason != B4SlotReason::Skipped && reason != B4SlotReason::InvalidInput) ++out.evaluated_slots;
        if (depth == B4SlotDepth::Hard) {
            ++out.hard_slots;
            out.hard_mask |= (1u << static_cast<uint32_t>(b));
            out.max_hard_h = std::max(out.max_hard_h, h_min);
            for (int k = 0; k < rows && map_n < kMaxRows; ++k) out.hard_row_map[map_n++] = static_cast<int32_t>(ro + k);
        } else {
            ++out.easy_slots;
            out.max_easy_h = std::max(out.max_easy_h, h_min);
        }
    }
    out.rows_hard = map_n;
    out.any_nodraft = out.nodraft_slots > 0;
    // Legacy AllSkipped corner: every slot effort=none => legacy keeps full V4 (route_base_1x1=false).
    out.all_skipped = (out.evaluated_slots == 0);
    out.all_easy = (out.rows_hard == 0) && !out.all_skipped;
    out.all_hard = (out.rows_hard == in.M);
    out.mixed = (out.rows_hard > 0 && out.rows_hard < in.M);
    out.nodraft_rescued = (out.any_nodraft && out.mixed) || (out.nodraft_ema_rescued_slots > 0);
    out.valid = true;
    if (!out.mixed) out.hard_mask = 0u;   // only MIXED steps key/execute a compaction
    return true;
}

// Rows x micro-passes of deep V4 work a MIXED step skips (telemetry b4_specdepth_rows_saved).
[[nodiscard]] constexpr uint64_t b4_specdepth_rows_saved(int M, int rows_hard, int eff_k_micro) noexcept
{
    if (M <= 0 || rows_hard < 0 || rows_hard >= M || eff_k_micro <= 1) return 0u;
    return static_cast<uint64_t>(M - rows_hard) * static_cast<uint64_t>(std::min(eff_k_micro, kSpecDepthMaxKMicro) - 1);
}

// Packet mode keys only the compact width. Legacy mode bakes hard row counts (4 bits per slot: 0 = easy,
// 1..15 = hard rows of slot b), uniquely identifying BOTH hard_mask and exact hard_rows[b]
// (collision-proof even under uniform_sampling with slot_perm_key == 0); non-mixed steps key as 0.
[[nodiscard]] constexpr uint32_t b4_compaction_graph_key_mask(const B4PerSlotPlan& p, bool packet_driven = false) noexcept
{
    if (!p.valid || !p.mixed) return 0u;
    if (packet_driven) return static_cast<uint32_t>(p.rows_hard);
    uint32_t packed = 0u;
    for (int b = 0; b < kMaxSlots; ++b) {
        if (p.depth[b] == B4SlotDepth::Hard && p.rows[b] > 0) {
            packed |= (static_cast<uint32_t>(p.rows[b] & 0xFu) << (4u * static_cast<uint32_t>(b)));
        }
    }
    return packed;
}

// ---- Compaction control ABI shared with the kernels TU (plain structs; offsetof-free here) ----
// BatchDecodePacket row-array descriptor (the engine fills it with offsetof; the kernels TU never
// includes the engine header). elem_size == 0 terminates the list.
struct B4PktRowArrayDesc { int32_t offset = 0; int32_t elem_size = 0; };
struct B4PktLayout {
    B4PktRowArrayDesc rows[16];  // every [MAX_BATCH_SPEC_M] array of BatchDecodePacket
    int32_t n_row_arrays = 0;
    int32_t slot_row_off_off = 0;  // offsetof(BatchDecodePacket, row_off)
    int32_t pkt_bytes = 0;         // sizeof(BatchDecodePacket) (multiple of 16, <= 1280)
    int32_t max_slots = 8;         // MAX_BATCH_SLOTS
};
// Uploaded per mixed step or baked into the graph. rows[b] = number of rows of slot b (starting at the
// packet's row_off[b]) to compact; 0 = easy slot (or beyond B). Never derived from the device
// packet's slot_dk (which cg_ass may have masked).
struct B4HardRows { int32_t rows[8] = {}; };

// ============================================================================
// 2. Compaction control region (carved from the lifetime-dead d_idx_scores_ tail)
// ============================================================================

// Everything the compacted m=2..k passes need that cannot live in the tail rows of its own plane:
//   row map | compacted BatchDecodePacket | LC-DMoE speed-blob mirror [pairs x cap x dim]
//   (same [pair][row] layout as the originals so only the base pointer is swapped)
//   | compacted m=1 top-K stash | compacted pending-m1 FFN output planes.
struct B4CompactCtrlLayout {
    bool valid = false;
    size_t total_bytes = 0;
    size_t off_row_map = 0;   // [kMaxRows] int32
    size_t off_pkt = 0;       // BatchDecodePacket
    size_t off_speed_hk = 0;  // [pairs x cap x 768] uint16
    size_t off_speed_z1 = 0;  // [pairs x cap x 768] float
    size_t off_speed_r1 = 0;  // [pairs x cap x 512] float
    size_t off_topk_idx = 0;  // [cap_rows x topk] int32
    size_t off_topk_cnt = 0;  // [cap_rows] int32
    size_t off_upd1 = 0;      // [cap_rows x H] float
    size_t off_upd2 = 0;      // [cap_rows x H] float
    size_t off_kv_stash = 0;  // [kMaxRows x topk x 256] bytes (W125-B2)
};

[[nodiscard]] constexpr size_t align256(size_t n) noexcept { return (n + 255ull) & ~255ull; }

// Plans the control region. `scores_bytes` is the byte size of d_idx_scores_ (must be the
// d_shared_big_ tail alias). Returns false when anything does not fit (caller keeps the flags OFF).
[[nodiscard]] inline bool plan_b4_compact_ctrl_layout(
    size_t scores_bytes, int speed_row_cap, int topk_cap, int H, int cap_rows,
    bool with_kv_stash, B4CompactCtrlLayout& out) noexcept
{
    out = B4CompactCtrlLayout{};
    if (scores_bytes == 0 || speed_row_cap <= 0 || speed_row_cap > kMaxRows || topk_cap <= 0 ||
        H <= 0 || cap_rows <= 0 || cap_rows > kMaxRows) return false;
    size_t off = 0;
    auto place = [&](size_t bytes) noexcept -> size_t { const size_t o = off; off = align256(off + bytes); return o; };
    out.off_row_map  = place(size_t(kMaxRows) * sizeof(int32_t));
    out.off_pkt      = place(size_t(kBatchPktBytes));
    out.off_speed_hk = place(size_t(kV4Pairs) * size_t(speed_row_cap) * 768ull * sizeof(uint16_t));
    out.off_speed_z1 = place(size_t(kV4Pairs) * size_t(speed_row_cap) * 768ull * sizeof(float));
    out.off_speed_r1 = place(size_t(kV4Pairs) * size_t(speed_row_cap) * 512ull * sizeof(float));
    out.off_topk_idx = place(size_t(cap_rows) * size_t(topk_cap) * sizeof(int32_t));
    out.off_topk_cnt = place(size_t(cap_rows) * sizeof(int32_t));
    out.off_upd1     = place(size_t(cap_rows) * size_t(H) * sizeof(float));
    out.off_upd2     = place(size_t(cap_rows) * size_t(H) * sizeof(float));
    if (with_kv_stash) {
        out.off_kv_stash = place(size_t(kMaxRows) * size_t(topk_cap) * size_t(kKvRowBytes));
    } else {
        out.off_kv_stash = off;  // empty
    }
    out.total_bytes = off;
    out.valid = out.total_bytes <= scores_bytes;
    return out.valid;
}

// ============================================================================
// 3. KV gather stash (W125-B2): linear layout + the kernel's exact addressing contract
// ============================================================================

// Linear VRAM stash slot of selected position k (0..topk_cap-1) of row r.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int b4_stash_row(int m, const int32_t* row_map) noexcept {
    return row_map ? row_map[m] : m;
}

[[nodiscard]] constexpr size_t b4_kv_stash_offset(int row, int k, int topk_cap) noexcept
{
    return (static_cast<size_t>(row) * static_cast<size_t>(topk_cap) + static_cast<size_t>(k)) *
           static_cast<size_t>(kKvRowBytes);
}
[[nodiscard]] constexpr size_t b4_kv_stash_bytes(int rows, int topk_cap) noexcept
{
    return static_cast<size_t>(rows) * static_cast<size_t>(topk_cap) * static_cast<size_t>(kKvRowBytes);
}

// Mirror of the device helper batch_logical_to_phys() (nemochonk_kernels.cuh).
[[nodiscard]] constexpr int b4_logical_to_phys(int logical_pos, int prefix_len, int slot_phys_base) noexcept
{
    return (logical_pos < prefix_len) ? logical_pos : (slot_phys_base + (logical_pos - prefix_len));
}

// Mirror of the MQA kernel's per-entry validity: identical in the direct (Host DDR5) and the
// linear-stash mode, which is what makes the two paths bit-identical.
[[nodiscard]] constexpr bool b4_kv_entry_valid(int p, int seq_len, int phys_p, int kv_row_cap) noexcept
{
    return p >= 0 && p < seq_len && phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap);
}

// Stash trigger contract (host side; every term is also re-checked by the engine).
struct B4KvStashEligibility {
    bool flag_on = false;
    bool kv_is_host = false;             // spilled B=4 (pageable host DDR5 KV, PCIe gather)
    bool k4v2_mode = false;
    bool eden_unbiased = false;
    bool sparse_mode = false;
    bool batch_pkt = false;
    bool m2_executes = false;            // eff_k_micro >= 2 (otherwise the stash saves nothing)
    bool local_topk_reuse = false;       // NEFON_B4_LOCAL_TOPK_REUSE=1 -> d_idx_topk_ identical m1/m2/m3
    bool topk_reuse_ready = false;       // m=1 stash valid / m=2,3 reuse here
    bool base_kernel_regime = false;     // the legacy launcher would reach dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel
    bool no_logm = false;                // d_kv_logm_bias == nullptr, out_lse == nullptr
    bool stash_buffer = false;           // d_kv_stash_ carved and rows*topk*256 fit
    bool audit_off = false;
    int M = 0;
    int rows_cap = 0;
};
[[nodiscard]] constexpr bool b4_kv_stash_trigger(const B4KvStashEligibility& e) noexcept
{
    return e.flag_on && e.kv_is_host && e.k4v2_mode && e.eden_unbiased && e.sparse_mode && e.batch_pkt &&
           e.m2_executes && e.local_topk_reuse && e.topk_reuse_ready && e.base_kernel_regime && e.no_logm &&
           e.stash_buffer && e.audit_off && e.M >= 1 && e.M <= e.rows_cap && e.rows_cap >= 1 && e.rows_cap <= kMaxRows;
}

// PCIe K4V2 bytes saved per DSA layer when the stash serves m=2..k: each re-read would have gathered
// (valid entries x 256 B) per row over PCIe again.
[[nodiscard]] constexpr uint64_t b4_kv_stash_pcie_bytes_saved(uint64_t valid_entries, int eff_k_micro) noexcept
{
    if (eff_k_micro <= 1) return 0u;
    return valid_entries * static_cast<uint64_t>(kKvRowBytes) *
           static_cast<uint64_t>(std::min(eff_k_micro, kSpecDepthMaxKMicro) - 1);
}

// ============================================================================
// 4. d_shared_big_ lifetime proof (pure arithmetic; the engine feeds its live numbers)
// ============================================================================

// Byte map of the !need_gdp_qkv_tmp alias pool (nemochonk_engine.cu init, "shared_qkv_ffn_dsa"):
//   [0, dsa_alias_need)  : d_dsa_q_ | d_idx_topk_ | d_dsa_attn_out_   (fixed offsets, MS rows)
//   [dsa_alias_need, dsa_alias_need + idx_scores_bytes) : d_idx_scores_ (indexer score scratch)
//   dsa_alias_need + idx_scores_bytes <= shared_big_bytes
// During a V4 pair the ONLY writer of d_idx_scores_ is the m=1 indexer scan of a DSA layer, which
// completes before that layer's m=1 MQA and does not run again before the NEXT layer's m=1 scan
// (m=2..k reuse the m=1 top-K). The stash/ctrl region therefore must lie entirely inside d_idx_scores_.
struct SharedBigLayout {
    size_t shared_big_bytes = 0;
    size_t dsa_alias_need_bytes = 0;  // align64(dsa_q_elems)+align64(dsa_out_elems)+align64(idx_topk_elems) x 4
    size_t idx_scores_bytes = 0;
    bool idx_scores_is_shared_big_tail = false;  // false in the need_gdp_qkv_tmp layout (aliases d_buf_qkv_!)
};
// Maximum bytes any head-anchored consumer can touch during a decode/verify step with M <= 16 rows.
struct SharedBigHeadConsumers {
    size_t gdp_qkv_bytes = 0;      // M * gdp_c_dim * 4 (BF16/FP16 compact: /2)
    size_t ffn_inter_bytes = 0;    // M * hidden_dim * 4
    size_t shexp_inter_bytes = 0;  // M * sh_ff * 4
    size_t mtp_cat_bytes = 0;      // M * 2H * 4
    size_t dsa_q_bytes = 0;        // M * dsa_q_dim * 4
    size_t idx_topk_bytes = 0;     // M * topk * 4
    size_t dsa_attn_out_bytes = 0; // M * dsa_q_dim * 4
    size_t moe_ws_bytes = 0;       // EXL3_GRP_PLAN_BYTES + kg2 * (M*topk) * L * 4
    [[nodiscard]] constexpr size_t max_bytes() const noexcept {
        return std::max({gdp_qkv_bytes, ffn_inter_bytes, shexp_inter_bytes, mtp_cat_bytes,
                         dsa_q_bytes, idx_topk_bytes, dsa_attn_out_bytes, moe_ws_bytes});
    }
};

struct StashLifetimeProof {
    bool ok = false;
    size_t region_lo = 0;            // absolute byte offset inside d_shared_big_
    size_t region_hi = 0;
    size_t head_max = 0;             // max head-anchored consumer extent
    const char* reject = "";
};

// Proves: (1) d_idx_scores_ is the d_shared_big_ tail alias (not the d_buf_qkv_ alias),
//         (2) the ctrl+stash region lies inside d_idx_scores_, (3) every head-anchored consumer
//             (GDP QKV | FFN/ShExp/MTP | DSA q/topk/attn | MoE shared workspace) stays strictly
//             below d_idx_scores_ for a decode/verify step, so no live buffer overlaps the window
//             [m=1 MQA of layer L .. m=3 MQA of layer L].
[[nodiscard]] constexpr StashLifetimeProof prove_stash_lifetime(
    const SharedBigLayout& sb, const SharedBigHeadConsumers& head, size_t region_bytes) noexcept
{
    StashLifetimeProof p{};
    if (sb.shared_big_bytes == 0) { p.reject = "no_shared_big"; return p; }
    if (!sb.idx_scores_is_shared_big_tail) { p.reject = "idx_scores_aliases_gdp_qkv"; return p; }
    if (sb.dsa_alias_need_bytes > sb.shared_big_bytes ||
        sb.idx_scores_bytes > sb.shared_big_bytes - sb.dsa_alias_need_bytes) {
        p.reject = "idx_scores_outside_shared_big"; return p;
    }
    p.region_lo = sb.dsa_alias_need_bytes;
    p.region_hi = p.region_lo + region_bytes;
    if (region_bytes == 0 || region_bytes > sb.idx_scores_bytes) { p.reject = "region_does_not_fit"; return p; }
    p.head_max = head.max_bytes();
    if (p.head_max > p.region_lo) { p.reject = "head_consumer_overlaps_idx_scores"; return p; }
    p.ok = true;
    return p;
}

}  // namespace hf::nemochonk::w125b
