#pragma once
// ============================================================================
// Wave-123 Track F (Astra 6.3 High, Rank C): restore HIP graph capture & replay for
// W49A spilled B=4 (32K..262K) local GPU verify & decode.
//
// Opt-in: NEFON_B4_SPILLED_VERIFY_GRAPH=1. Default "0" = OFF => the engine evaluates
// nothing beyond the Disabled reject and keeps the exact d6f3021 eager path.
//
// Why this is safe (all [C] at d6f3021, audited line-by-line in the W123-F report):
//   * After spill_hot_tier_multislot_to_pageable() -> activate_pageable_8m_pointers()
//     (E 28158-28168) every DSA pointer the batch body touches is the boot-registered
//     GPU-mapped host pool: idx_k_cache = d_dsa_idx_k_pageable_ (E 42300-42304, idx_native)
//     and kv_cache = d_dsa_kv_pageable_ (E 39443-39447, batch_native_2mib). Both are fixed
//     addresses for the whole spilled tier; per-row positions/lengths/bases travel inside
//     the fixed-address device packet d_batch_pkt_ (cudaMalloc'ed at boot, E 9731) that the
//     caller refreshes with ONE H2D memcpy BEFORE capture/launch (E 36229 / E 19455) --
//     exactly how the hot B=4 verify graphs already work.
//   * With NEFON_B4_SPILL_GPU_IDX=1 and a W117-eligible packet the whole batch DSA body is
//     pure GPU: all 23 cudaStreamSynchronize(stream_) call sites in run_mixer (26 textual
//     occurrences, 3 of them comments) live in a solo (d_batch_pkt == nullptr) Pro-VII / CPU-MQA /
//     dsa_stride / audit / M==1 branch, all unreachable for batch_native_2mib
//     (kv_pageable = idx_pageable = false because kv_native = idx_native = true).
//   * pro7_try_attend_batch_slots_layer() refuses M > kMaxPro7Slots(4) and fails closed under
//     w51_stream_is_capturing() (E 32506). The gate below nevertheless mirrors its ACTUAL
//     dispatch decision (preconditions + route_batch_slot_dsa per row) and rejects the graph
//     whenever Pro VII would really be used, so a replayed local graph never shadows a
//     would-be remote step (the d6f3021 eager decision is preserved verbatim).
//   * Tier transitions (spill / rearm) call destroy_m1_graphs() -> destroy_batch_graphs()
//     (E 28241 / E 24464 / E 5022). The key extension below additionally bakes tier_spilled,
//     phys_stride and graph_gen into every entry so a stale hot graph can never be replayed
//     on the spilled tier even if that invalidation were ever skipped.
//
// Pure C++20 header. The only non-trivial dependency is the W108-A routing helper
// (single source of truth for "would this row go to Pro VII?").
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_w117_b4_spill_gpu_idx.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace hf::nemochonk::w123 {

inline constexpr const char* kB4SpilledVerifyGraphEnv = "NEFON_B4_SPILLED_VERIFY_GRAPH";
inline constexpr const char* kB4SpillGraphChurnFixEnv = "NEFON_B4_SPILL_GRAPH_CHURN_FIX";

// Mirrors NemoChonkEngine::resolve_bool_env() (E 3335): unset/empty => default.
[[nodiscard]] inline bool parse_env_bool_default(const char* name, bool default_val) noexcept {
    const char* s = hf::env::get(name);
    if (!s || s[0] == '\0') return default_val;
    if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' || s[0] == 'o' || s[0] == 'O') return false;
    if (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T') return true;
    return std::atoi(s) != 0;
}

[[nodiscard]] inline bool b4_spilled_verify_graph_env_enabled() noexcept {
    static const bool enabled = parse_env_bool_default(kB4SpilledVerifyGraphEnv, false);
    return enabled;
}

// ---------------------------------------------------------------------------
// 1. Actual Pro VII dispatch predicate (replaces the coarse "sparse length + readiness" bit)
// ---------------------------------------------------------------------------
// Mirrors NemoChonkEngine::pro7_try_attend_batch_slots_layer() (E 32482-32559) INCLUDING its
// call-site preconditions (E 43025-43028), but ignoring the capture flag and the per-layer
// `synced` fallbacks: if the RPC *would be attempted* for any row, the step is remote-intent.
struct Pro7B4LayerDispatchInput {
    bool pro7_b4_multi_slot_active = false;  // pro7_b4_multi_slot_active()
    bool pkt_slab_mode = false;              // h_batch_pkt_->slab_mode
    bool hsr_vram_only_dsa_mode = false;
    bool has_per_head_alpha = false;
    bool kv_logm_has_active_merges = false;
    bool dsa_cycle_span_mask_armed = false;
    bool dsa_tool_tombstone_armed = false;
    bool audit_enabled = false;
    bool kv_mode_k4v2 = false;
    bool idx_int4 = false;
    bool shape_ok = false;        // n_heads/head_dim/dsa_n_heads/dsa_head_dim/idx row bytes/kv row bytes
    int M = 0;
    bool mapped_ptrs_ok = false;  // h_dsa_kv_pageable_ && h_dsa_idx_k_pageable_
    bool call_site_ok = false;    // dsa_sparse_mode && (batch_native_2mib || slab+host) && !v4_m2_reuse_topk_here
    bool dev_scratch_ok = false;  // d_dsa_q_ && d_idx_q_ && d_idx_w_scaled_ && d_dsa_attn_out_ && stream_
    uint64_t slot_phys_stride = 0;
    const int32_t* gdp_slots = nullptr;
    const int32_t* row_lens = nullptr;
    int dsa_topk = 0;
    int slot_hot_vram_cap = 0;
    int pro7_min_pos = 0;        // pro7_effective_min_pos()
    uint32_t pro7_num_slots = 0;
    uint64_t pro7_slot_stride = 0;
    bool hot_vram_tier_active = false;
};

// True iff pro7_try_attend_batch_slots_layer() would send at least one row to Pro VII HBM2.
[[nodiscard]] inline bool pro7_b4_layer_would_dispatch(const Pro7B4LayerDispatchInput& in) noexcept {
    if (!in.pro7_b4_multi_slot_active || !in.pkt_slab_mode ||
        in.hsr_vram_only_dsa_mode || in.has_per_head_alpha || in.kv_logm_has_active_merges ||
        in.dsa_cycle_span_mask_armed || in.dsa_tool_tombstone_armed || in.audit_enabled ||
        !in.kv_mode_k4v2 || !in.idx_int4 || !in.shape_ok ||
        in.M < 1 || in.M > static_cast<int>(hf::pro7_sidecar::kMaxPro7Slots) ||
        !in.mapped_ptrs_ok || in.slot_phys_stride == 0u || !in.dev_scratch_ok || !in.call_site_ok ||
        in.gdp_slots == nullptr || in.row_lens == nullptr) {
        return false;
    }
    const int topk_cap = std::clamp(in.dsa_topk, 1, static_cast<int>(hf::pro7_sidecar::kMaxTopK));
    for (int b = 0; b < in.M; ++b) {
        const int slot = in.gdp_slots[b];
        const int row_len = in.row_lens[b];
        if (slot < 0 || static_cast<uint32_t>(slot) >= in.pro7_num_slots ||
            row_len <= 0 || static_cast<uint64_t>(row_len) > in.pro7_slot_stride) {
            return false;  // E 32542-32546: the RPC returns false before routing (local path)
        }
        pro7_ipc::BatchSlotRouteInput ri{};
        ri.slot_id = slot;
        ri.row_len = row_len;
        ri.dsa_topk = topk_cap;
        ri.slot_hot_vram_cap = in.slot_hot_vram_cap;
        ri.pro7_min_pos = in.pro7_min_pos;
        ri.pro7_num_slots = in.pro7_num_slots;
        ri.pro7_slot_stride = in.pro7_slot_stride;
        ri.hot_vram_tier_active = in.hot_vram_tier_active;
        ri.pro7_b4_multi_slot_ready = true;
        if (pro7_ipc::route_batch_slot_dsa(ri).route == pro7_ipc::BatchSlotDsaRoute::Pro7Hbm2) {
            return true;
        }
    }
    return false;
}

// Legacy d6f3021 remote-intent bit (E 36746-36747 / E 19494-19495), kept verbatim for the
// default-OFF path and for the CPU test that proves the two gates differ exactly where the
// Astra zoom-out says they do (M > 4 and rows below the crossover).
[[nodiscard]] constexpr bool legacy_b4_remote_intent(
    bool pro7_b4_multi_slot_active, bool disjoint_slot_mode, bool w49a_spilled_batch_ok,
    int max_row_len, int topk_cap) noexcept {
    return pro7_b4_multi_slot_active && disjoint_slot_mode && w49a_spilled_batch_ok && (max_row_len > topk_cap);
}

// ---------------------------------------------------------------------------
// 2. Spilled-tier graph eligibility (fail closed on ANY doubt)
// ---------------------------------------------------------------------------
enum class B4SpillGraphReject : uint8_t {
    None = 0,             // eligible: capture/replay allowed
    Disabled = 1,         // NEFON_B4_SPILLED_VERIFY_GRAPH=0 (default) -- d6f3021 eager path
    NotSpilled = 2,       // W49A spilled host tier not active (hot tier / plain decode: not ours)
    HotTierActive = 3,    // hot_vram_tier_active_ && spilled (tier transition in flight)
    AuditDumper = 4,
    SlabMode = 5,         // legacy NEFON_BATCH_SLAB_MODE (not the W49A spilled layout)
    NotDisjointPkt = 6,   // packet is not per-slot disjoint
    MappedPtrNull = 7,    // d_dsa_kv_pageable_ / d_dsa_idx_k_pageable_ null (not capture-safe)
    CpuMqaRuntime = 8,    // cpu_mqa_runtime_active(): host-driven MQA inside the body
    GpuIdxDisabled = 9,   // NEFON_B4_SPILL_GPU_IDX=0: CPU AVX-512 idx fallback would run
    StrideMismatch = 10,  // W117 layout stride != batch_active_slot_phys_stride()
    CpuIdxFallback = 11,  // packet fails w117::b4_spill_gpu_idx_packet_ok (CPU fallback)
    Pro7WouldDispatch = 12, // actual remote dispatch for this packet (M<=4 row above crossover)
    BadM = 13,            // M out of range
    VerifyGate = 14,      // spill packet eligible but a downstream verify guard vetoed capture
};
inline constexpr int kB4SpillGraphRejectCount = 15;
// Mirrors NemoChonkEngine::MAX_BATCH_SLOTS (= 8): the in-body W117 packet check uses
// std::min(max_batch_slots_, MAX_BATCH_SLOTS) (E 43056).
inline constexpr int kB4SpillGraphMaxSlots = 8;
inline constexpr const char* kB4SpillGraphRejectStr[kB4SpillGraphRejectCount] = {
    "none", "disabled", "not_spilled", "hot_tier_active", "audit_dumper", "slab_mode",
    "not_disjoint_pkt", "mapped_ptr_null", "cpu_mqa_runtime", "gpu_idx_disabled",
    "stride_mismatch", "cpu_idx_fallback", "pro7_would_dispatch", "bad_m",
    "verify_gate",
};

struct B4SpillGraphEligibilityInput {
    bool opt_in = false;                   // w123_b4_spilled_verify_graph_ (NEFON_B4_SPILLED_VERIFY_GRAPH)
    bool w49a_spilled_active = false;      // w49a_batch_spilled_host_active()
    bool hot_vram_tier_active = false;     // hot_vram_tier_active_
    bool batch_slab_mode = false;          // batch_slab_mode_
    bool pkt_slab_mode = false;            // h_batch_pkt_->slab_mode != 0
    bool audit_enabled = false;            // audit_dumper_.enabled()
    bool cpu_mqa_runtime = false;          // cpu_mqa_runtime_active()
    int max_batch_slots = 0;               // max_batch_slots_
    int batch_slot_cap = 0;                // batch_active_slot_phys_stride()
    int max_spec_m = 0;                    // batch_mtp_max_spec_m_ / MAX_BATCH_SPEC_M cap
    // W117 GPU indexer layout (nemochonk_w117_b4_spill_gpu_idx.hpp)
    bool gpu_idx_opt_in = false;           // w117_b4_spill_gpu_idx_
    bool idx_int4 = false;
    bool dev_kv_ptr_ok = false;            // d_dsa_kv_pageable_ != nullptr
    bool dev_idx_ptr_ok = false;           // d_dsa_idx_k_pageable_ != nullptr (idx_k_cache != nullptr)
    uint64_t kv_row_offset = 0;
    int pageable_slot_cap = 0;             // pageable_slot_cap_
    size_t idx_layer_bytes = 0;            // dsa_idx_k_layer_bytes_
    size_t idx_row_bytes = 0;              // dsa_idx_k_row_bytes_
    // packet (host mirror h_batch_pkt_)
    const int32_t* gdp_slots = nullptr;
    const int32_t* slot_phys_base = nullptr;
    const int32_t* row_lens = nullptr;
    const int32_t* row_last_pos = nullptr;
    int M = 0;
    // Pro VII actual dispatch mirror
    Pro7B4LayerDispatchInput pro7{};
    // W144-A (NEFON_B4_SEG_PRO7_SPLITK=1): when true, a would-be remote step is NOT rejected here;
    // the caller commits to the 9-segment segB4 executor (DSA blocks eager, RPC between captured
    // GDP segments, never inside cudaStreamBeginCapture). The eligibility result then carries
    // pro7_remote_intent=true so the engine routes the step to segB4 / eager, never to the
    // whole-body capture. Default false => exact legacy hard reject.
    bool seg_pro7_splitk = false;
};

struct B4SpillGraphEligibility {
    bool eligible = false;
    B4SpillGraphReject reject = B4SpillGraphReject::Disabled;
    int phys_stride = 0;  // the W117 stride that will be baked into the key (0 when ineligible)
    // W144-A: eligible ONLY because seg_pro7_splitk tolerated a real Pro VII dispatch. The engine
    // MUST run such a step through segB4 (DSA blocks eager) or plain eager -- a whole-body capture
    // would hit the fail-closed capture guards and silently shadow the remote step (W123-F's
    // original hazard). False on every legacy path.
    bool pro7_remote_intent = false;
};

// Telemetry precedence is top-to-bottom; the first failing condition wins.
[[nodiscard]] inline B4SpillGraphEligibility resolve_b4_spilled_graph_eligibility(
    const B4SpillGraphEligibilityInput& in) noexcept {
    using R = B4SpillGraphReject;
    if (!in.opt_in) return {false, R::Disabled, 0};
    if (!in.w49a_spilled_active) return {false, R::NotSpilled, 0};
    if (in.hot_vram_tier_active) return {false, R::HotTierActive, 0};
    if (in.audit_enabled) return {false, R::AuditDumper, 0};
    if (in.batch_slab_mode) return {false, R::SlabMode, 0};
    if (!in.pkt_slab_mode) return {false, R::NotDisjointPkt, 0};
    if (!in.dev_kv_ptr_ok || !in.dev_idx_ptr_ok) return {false, R::MappedPtrNull, 0};
    if (in.cpu_mqa_runtime) return {false, R::CpuMqaRuntime, 0};
    if (in.M < 1 || (in.max_spec_m > 0 && in.M > in.max_spec_m)) return {false, R::BadM, 0};
    if (!in.gpu_idx_opt_in) return {false, R::GpuIdxDisabled, 0};

    // W117: the GPU scan must read exactly the rows the host path reads, at the physical
    // stride the captured kernels will bake in (idx_k_cache + slot_phys_base * row_bytes,
    // max_seq_cap = batch_slot_cap). Any mismatch => CPU AVX-512 fallback inside capture.
    hf::nemochonk::w117::B4SpillGpuIdxLayout l{};
    l.opt_in = true;
    l.batch_native_2mib = in.w49a_spilled_active;  // (d_batch_pkt != nullptr) && spilled
    l.batch_slab_mode = in.batch_slab_mode;
    l.pkt_slab_mode = in.pkt_slab_mode;
    l.idx_int4 = in.idx_int4;
    l.dev_idx_ptr_valid = in.dev_idx_ptr_ok;
    l.kv_row_offset = in.kv_row_offset;
    l.max_batch_slots = in.max_batch_slots;
    l.pageable_slot_cap = in.pageable_slot_cap;
    l.batch_slot_cap = in.batch_slot_cap;
    l.idx_layer_bytes = in.idx_layer_bytes;
    l.idx_row_bytes = in.idx_row_bytes;
    const int stride = hf::nemochonk::w117::b4_spill_gpu_idx_stride(l);
    if (stride <= 0 || stride != in.batch_slot_cap) return {false, R::StrideMismatch, 0};
    const int slots_for_pkt = std::min(in.max_batch_slots, kB4SpillGraphMaxSlots);
    if (!hf::nemochonk::w117::b4_spill_gpu_idx_packet_ok(
            in.gdp_slots, in.slot_phys_base, in.row_lens, in.row_last_pos, in.M, stride, slots_for_pkt)) {
        return {false, R::CpuIdxFallback, 0};
    }
    if (pro7_b4_layer_would_dispatch(in.pro7)) {
        // W144-A (NEFON_B4_SEG_PRO7_SPLITK=1): tolerate the remote intent ONLY when the caller
        // committed to the 9-segment segB4 executor (DSA blocks stay eager so the RPC runs between
        // captured GDP segments, never inside cudaStreamBeginCapture). Legacy default: hard reject
        // so a replayed whole-body graph never shadows a would-be remote step (d6f3021 preserved).
        if (!in.seg_pro7_splitk) return {false, R::Pro7WouldDispatch, 0};
        return {true, R::None, stride, /*pro7_remote_intent=*/true};
    }
    return {true, R::None, stride, /*pro7_remote_intent=*/false};
}

// ---------------------------------------------------------------------------
// 3. Graph key extension (never alias hot/spilled, stride, bucket, slots, adapter, depth, gen)
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr int b4_active_len_bucket(int max_row_len) noexcept {
    // Power-of-2 bucket: k covers [2^(k-1), 2^k). 32K -> 16, 262,144 -> 19, bounded to 31.
    if (max_row_len <= 0) return 0;
    const uint32_t x = static_cast<uint32_t>(max_row_len);
    return static_cast<int>(std::bit_width(x));
}
static_assert(b4_active_len_bucket(0) == 0);
static_assert(b4_active_len_bucket(1) == 1);
static_assert(b4_active_len_bucket(32768) == 16);
static_assert(b4_active_len_bucket(32769) == 16);   // same bucket as 32K: [2^15, 2^16)
static_assert(b4_active_len_bucket(65536) == 17);   // 2^16: [65536, 131071]
static_assert(b4_active_len_bucket(131071) == 17);
static_assert(b4_active_len_bucket(131072) == 18);  // 2^17: [131072, 262143]
static_assert(b4_active_len_bucket(183000) == 18);
static_assert(b4_active_len_bucket(262143) == 18);
static_assert(b4_active_len_bucket(262144) == 19);  // 262,144 = 2^18

// Wave-125 C (NEFON_B4_SPILL_GRAPH_CHURN_FIX=1): unify spilled bucket 17 [65536, 131071]
// into bucket 18 [65536, 262143] with matched capture upper bound 262,144 (1<<18).
// Both key lookup and capture-time scan-grid upper bound MUST call this helper so a
// replayed graph never under-scans as any slot grows across 131,072 -> 238K+.
// Flag OFF or hot tier => identical to b4_active_len_bucket(max_row_len).
[[nodiscard]] constexpr int b4_active_len_bucket_for_tier(
    int max_row_len, bool tier_spilled, bool churn_fix_enabled) noexcept {
    const int bkt = b4_active_len_bucket(max_row_len);
    if (churn_fix_enabled && tier_spilled && bkt == 17) return 18;
    return bkt;
}
static_assert(b4_active_len_bucket_for_tier(76000, true, false) == 17);
static_assert(b4_active_len_bucket_for_tier(76000, true, true) == 18);
static_assert(b4_active_len_bucket_for_tier(131071, true, true) == 18);
static_assert(b4_active_len_bucket_for_tier(131072, true, true) == 18);
static_assert(b4_active_len_bucket_for_tier(238000, true, true) == 18);
static_assert(b4_active_len_bucket_for_tier(262144, true, true) == 19);
static_assert(b4_active_len_bucket_for_tier(76000, false, true) == 17);

// ---------------------------------------------------------------------------
// 3b. Wave-125 C: Fail-closed spilled graph preservation across tier toggles
// ---------------------------------------------------------------------------
enum class B4SpillGraphInvalidateReason : uint8_t {
    Mandatory = 0,          // unknown / conservative full wipe
    TierToggle = 1,         // rearm_hot_vram_tier_from_spilled / spill_hot_tier*_to_pageable
    EngineInit = 2,         // init_impl
    EngineRelease = 3,      // release / destructor
    VerifyGraphsToggle = 4, // set_verify_graphs_enabled
    MaskReservedChange = 5, // set_mask_reserved_992_995
    GdpDecayShiftChange = 6,// set_gdp_decay_shift (scalar baked into GDP graph kernels)
};

// Snapshot of every fixed device address & layout invariant baked into captured spilled B=4
// verify/decode graphs. Preservation across TierToggle is permitted ONLY if valid() and exact ==.
struct B4SpillGraphInvariant {
    uintptr_t kv_ptr = 0;               // d_dsa_kv_pageable_
    uintptr_t idx_ptr = 0;              // d_dsa_idx_k_pageable_
    uintptr_t pkt_ptr = 0;              // d_batch_pkt_
    int       phys_stride = 0;          // pageable_slot_cap_
    size_t    kv_layer_bytes = 0;       // dsa_kv_pageable_layer_bytes_
    size_t    idx_layer_bytes = 0;      // dsa_idx_k_pageable_layer_bytes_
    uintptr_t vram_idx_outside_ptr = 0; // Wave-129A: d_b4_vram_idx_outside_slab_ (0 when OFF)
    uintptr_t vram_idx_pkt_ptr = 0;     // Wave-129A: d_b4_vram_idx_pkt_ (0 when OFF)
    int       vram_idx_slot_cap = 0;    // Wave-129A: b4_vram_idx_slot_cap_ (0 when OFF)

    [[nodiscard]] constexpr bool valid() const noexcept {
        return kv_ptr != 0 && idx_ptr != 0 && pkt_ptr != 0 &&
               phys_stride > 0 && kv_layer_bytes > 0 && idx_layer_bytes > 0;
    }
    bool operator==(const B4SpillGraphInvariant&) const = default;
};

// Fail-closed predicate: returns true ONLY when NEFON_B4_SPILL_GRAPH_CHURN_FIX=1, the
// invalidation is a pure hot<->spilled TierToggle, and every spilled backing pointer,
// physical stride, and layer-byte invariant matches the snapshot taken at capture.
[[nodiscard]] constexpr bool b4_spill_graph_can_preserve_on_destroy(
    bool churn_fix_enabled,
    B4SpillGraphInvalidateReason reason,
    const B4SpillGraphInvariant& captured,
    const B4SpillGraphInvariant& current) noexcept {
    return churn_fix_enabled &&
           reason == B4SpillGraphInvalidateReason::TierToggle &&
           captured.valid() &&
           current.valid() &&
           captured == current;
}

[[nodiscard]] constexpr uint32_t b4_active_slot_mask(const int32_t* gdp_slots, int M) noexcept {
    uint32_t mask = 0u;
    if (!gdp_slots || M <= 0) return 0u;
    for (int m = 0; m < M; ++m) {
        const int s = gdp_slots[m];
        if (s >= 0 && s < 32) mask |= (1u << s);
    }
    return mask;
}

[[nodiscard]] constexpr uint64_t fnv1a64(std::string_view s) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (char c : s) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
        h *= 0x100000001b3ull;
    }
    return h;
}

[[nodiscard]] constexpr uint64_t b4_adapter_hash(std::string_view adapter_name, int phase_gate) noexcept {
    return fnv1a64(adapter_name) ^ (0x9e3779b97f4a7c15ull * static_cast<uint64_t>(static_cast<uint32_t>(phase_gate)));
}

// Embedded into NemoChonkEngine::BatchVerifyGraphKey / BatchGraphEntry. `operator==` is
// defaulted on the enclosing key, so every field participates in cache lookup.
struct B4SpillGraphKeyExt {
    bool tier_spilled = false;       // NEVER alias hot and spilled graphs
    int phys_stride = 0;             // batch_active_slot_phys_stride() (pageable_slot_cap_ when spilled)
    int active_len_bucket = 0;       // power-of-2 bucket of max_row_len (stream-index partition cap)
    uint32_t active_slot_mask = 0;   // bit s set iff gdp_slots contains slot s
    uint64_t adapter_hash = 0;       // FNV-1a(active LoRA name) ^ phase gate
    bool v4_base = false;            // !step_v4_active (Base 1x1 vs V4 micro-loop body)
    bool gdp_commit = false;         // commit_gdp (GDP delta-log commit captured or not)
    uint32_t graph_gen = 0;          // bumped by destroy_batch_graphs() on spill / rearm / stride change
    bool vram_idx_pool = false;      // Wave-129A: never alias GDDR6 VRAM-idx steps (<= S_eff) with Host-DDR5 fallback (> S_eff)
    bool operator==(const B4SpillGraphKeyExt&) const = default;
};

// ---------------------------------------------------------------------------
// 4. Telemetry (atomics; read by /api/stats -> batch_unlock)
// ---------------------------------------------------------------------------
struct B4SpillGraphStats {
    std::atomic<uint64_t> attempts{0};
    std::atomic<uint64_t> hits{0};      // replayed an existing exec
    std::atomic<uint64_t> captures{0};  // captured a new exec
    std::atomic<uint64_t> rejects{0};
    std::atomic<uint64_t> destroy_calls{0};    // Wave-125 C: destroy_batch_graphs() invocations
    std::atomic<uint64_t> destroy_skipped{0};  // Wave-125 C: spilled graphs preserved across TierToggle
    std::atomic<uint64_t> reject_hist[kB4SpillGraphRejectCount] = {};
    std::atomic<int> last_reject{0};

    void record_eligibility(const B4SpillGraphEligibility& e) noexcept {
        attempts.fetch_add(1, std::memory_order_relaxed);
        if (e.eligible) return;
        rejects.fetch_add(1, std::memory_order_relaxed);
        const int r = static_cast<int>(e.reject);
        reject_hist[r].fetch_add(1, std::memory_order_relaxed);
        last_reject.store(r, std::memory_order_relaxed);
    }
    void record_hit() noexcept { hits.fetch_add(1, std::memory_order_relaxed); }
    void record_capture() noexcept { captures.fetch_add(1, std::memory_order_relaxed); }
    void record_destroy(bool skipped_spilled) noexcept {
        destroy_calls.fetch_add(1, std::memory_order_relaxed);
        if (skipped_spilled) destroy_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    void reset() noexcept {
        attempts.store(0, std::memory_order_relaxed);
        hits.store(0, std::memory_order_relaxed);
        captures.store(0, std::memory_order_relaxed);
        rejects.store(0, std::memory_order_relaxed);
        destroy_calls.store(0, std::memory_order_relaxed);
        destroy_skipped.store(0, std::memory_order_relaxed);
        for (auto& h : reject_hist) h.store(0, std::memory_order_relaxed);
        last_reject.store(0, std::memory_order_relaxed);
    }
    uint64_t reject_count(int r) const noexcept {
        return (r >= 0 && r < kB4SpillGraphRejectCount) ? reject_hist[r].load(std::memory_order_relaxed) : 0ull;
    }
};

}  // namespace hf::nemochonk::w123
