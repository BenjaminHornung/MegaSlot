// =============================================================================
// Wave-141-A: live unlock of the Wave-140-A fused split-reduce.
//
// Wave-140 shipped the fused kernel with `fused_want_s = min(target, scratch_max_s)` and a hard
// `kRegression` fail-closed rule, so every launch whose legacy split count exceeded the target 8 fell
// back to the 2-launch legacy path. The live B=4 verify derives its split count from
// compute_dsa_mqa_splits_bucketed(), which returns `64 / M` for long contexts, i.e. 64/32/21/16/12/10/9
// for M = 1/2/3/4/5/6/7 - all > 8. Result: 66/66 fallbacks on the 4x50.8K spilled base and 470/662 in
// the 37.2 min soak. Wave-141-A fixes the planner (`fused_want_s >= legacy_want_s` always) and the
// early-stop protocol (block-uniform latch + always-arrive counter), and adds a per-reason fallback
// census so any remaining skip is named instead of merely counted.
//
// Wave-140-A: DSA MQA M=12 full-occupancy planner + 0-ULP CPU oracle for the
//             fused last-CTA split-reduce (dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<true>
//             + dsa_mqa_split_reduce_d256_kernel -> ONE launch).
//
// Header-only, pure C++20 (no HIP/CUDA dependency, clang-strict clean).
// Everything lives in hf::nemochonk::w140a so the legacy top-level
// namespace nemochonk::* stays untouched.
//
// Forensic facts this file mirrors ([C], audited at ac22eaa, nemochonk_kernels.cu):
//   DSA_FAST_MAX_M = 64, DSA_FAST_MAX_SPLITS = 64, DSA_FAST_MAX_HEADS = 32
//   DsaFastScratch.split_m/split_l : [DSA_FAST_MAX_SPLITS * DSA_FAST_MAX_HEADS] float  (= 2048)
//   DsaFastScratch.split_o         : [DSA_FAST_MAX_SPLITS * DSA_FAST_MAX_HEADS * 256] float
//   Main kernel (SPLIT_KV=true) writes  slot = (m * n_heads + qh) * num_splits + split_id
//   dsa_mqa_split_reduce_d256_kernel reads base_slot = (m * n_heads + qh) * num_splits
//   => the true capacity bound is  M * n_heads * num_splits <= 2048,  NOT  M * num_splits <= 64.
//      The launcher's max_s_for_m = 64 / M is a conservative proxy that assumes n_heads == 32.
//      For the live regime (M=12, n_heads=16): 12 * 16 * 8 = 1536 <= 2048  -> want_s = 8 fits.
// =============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w140a {

// ---------------------------------------------------------------------------
// Mirrors of the kernels.cu constants
// ---------------------------------------------------------------------------
inline constexpr int kMaxM          = 64;                          // DSA_FAST_MAX_M
inline constexpr int kMaxSplits     = 64;                          // DSA_FAST_MAX_SPLITS
inline constexpr int kMaxHeads      = 32;                          // DSA_FAST_MAX_HEADS
inline constexpr int kSplitD        = 256;                         // head dim of the split kernels
inline constexpr int kHeadsPerGroup = 16;                          // 8 warps x 2 heads per CTA
inline constexpr int kScratchSlots  = kMaxSplits * kMaxHeads;      // 2048 float slots (split_m == split_l)
inline constexpr int kKvTileRows    = 8;                           // 8 KV rows per main-loop tile
inline constexpr int kAmdCusGfx1100 = 96;                          // RX 7900 XTX compute units
inline constexpr int kMaxQGroups    = kMaxHeads / kHeadsPerGroup;  // 2
inline constexpr int kArrivalSlots  = kMaxM * kMaxQGroups;         // 128 uint32_t == 512 B
inline constexpr int kTargetSplits  = 8;                           // 12 * 8 = 96 CTAs == 100 % of 96 CUs

constexpr int q_groups_of(int n_heads) noexcept { return (n_heads + kHeadsPerGroup - 1) / kHeadsPerGroup; }

// Exact replica of the legacy launcher formula:
//   max_s_for_m = (M <= DSA_FAST_MAX_M) ? max(1, DSA_FAST_MAX_SPLITS / M) : 1
//   want_s      = (n_heads <= DSA_FAST_MAX_HEADS && M <= DSA_FAST_MAX_M) ? clamp(mqa_splits, 1, max_s_for_m) : 1
constexpr int legacy_max_s_for_m(int M) noexcept {
    if (M <= 0) return 1;
    if (M > kMaxM) return 1;
    const int q = kMaxSplits / M;
    return q > 1 ? q : 1;
}
constexpr int legacy_want_s(int M, int n_heads, int mqa_splits) noexcept {
    if (M <= 0 || n_heads <= 0) return 0;
    if (!(n_heads <= kMaxHeads && M <= kMaxM)) return 1;
    const int hi = legacy_max_s_for_m(M);
    int s = mqa_splits;
    if (s < 1) s = 1;
    if (s > hi) s = hi;
    return s;
}

// ---------------------------------------------------------------------------
// Scratch capacity: the hard bound derived from the ACTUAL slot indexing.
// ---------------------------------------------------------------------------
struct ScratchCapacity {
    size_t split_ml_bytes = 0;  // bytes of split_m (== split_l)
    size_t split_o_bytes  = 0;  // bytes of split_o
};

// The audited get_dsa_fast_scratch() layout (align256 of already 256-aligned sizes => no padding).
inline constexpr ScratchCapacity kAuditedDsaFastScratch{
    static_cast<size_t>(kScratchSlots) * sizeof(float),
    static_cast<size_t>(kScratchSlots) * static_cast<size_t>(kSplitD) * sizeof(float)};

// Largest num_splits that fits: M * n_heads * num_splits <= min(split_ml_slots, split_o_slots / 256),
// additionally capped at DSA_FAST_MAX_SPLITS (the reduce kernels stage s_m/s_l[64] in LDS).
constexpr int scratch_max_splits(int M, int n_heads, ScratchCapacity sc) noexcept {
    if (M <= 0 || n_heads <= 0) return 0;
    const size_t rows  = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
    const size_t by_ml = (sc.split_ml_bytes / sizeof(float)) / rows;
    const size_t by_o  = (sc.split_o_bytes / (static_cast<size_t>(kSplitD) * sizeof(float))) / rows;
    size_t s = by_ml < by_o ? by_ml : by_o;
    if (s > static_cast<size_t>(kMaxSplits)) s = static_cast<size_t>(kMaxSplits);
    return static_cast<int>(s);
}

// ---------------------------------------------------------------------------
// Planner (constexpr, fail-closed)
// ---------------------------------------------------------------------------
enum class PlanReason : uint8_t {
    kFused = 0,          // use_fused = true
    kDisabled,           // flag OFF
    kBadM,               // M <= 0 || M > 64
    kBadHeads,           // n_heads <= 0 || n_heads > 32
    kBadD,               // D != 256
    kTopkTooSmall,       // top_k < kTargetSplits * 8  (each split must get >= 1 full KV tile)
    kLseRequested,       // out_lse != nullptr  (LSE path is not fused)
    kLogmBias,           // d_kv_logm_bias != nullptr  (logm kernels are different code)
    kQGroupsNotFusable,  // n_heads > 16 (q_groups != 1): the h32 WMMA regime stays on the legacy path
    kScratchTooSmall,    // scratch cannot hold even the legacy split count
    kNoSplitsToFuse,     // fused want_s <= 1  (nothing to reduce)
    kRegression,         // fused want_s < legacy want_s  (never fewer CTAs than legacy)
    kCount               // sentinel: size of the per-reason counter array
};

struct FusedReducePlan {
    bool       use_fused          = false;
    PlanReason reason             = PlanReason::kDisabled;
    int        q_groups           = 0;  // (n_heads + 15) / 16
    int        legacy_want_s      = 0;  // what the legacy launcher would use
    int        fused_want_s       = 0;  // what the fused kernel uses (>= legacy_want_s)
    int        scratch_max_s      = 0;  // hard bound from the scratch (0 if unknown)
    int        main_ctas          = 0;  // M * q_groups * fused_want_s
    int        legacy_reduce_ctas = 0;  // M * n_heads  (the eliminated second launch)
    int        occupancy_pct      = 0;  // min(100, main_ctas * 100 / 96)
    size_t     split_slots_needed = 0;  // M * n_heads * fused_want_s
    bool       early_stop         = false;  // the launch passes a d_early_stop latch (supported, see below)
};

inline constexpr int kPlanReasonCount = static_cast<int>(PlanReason::kCount);

constexpr const char* plan_reason_name(PlanReason r) noexcept {
    switch (r) {
        case PlanReason::kFused:          return "fused";
        case PlanReason::kDisabled:       return "disabled";
        case PlanReason::kBadM:           return "bad_M";
        case PlanReason::kBadHeads:       return "bad_n_heads";
        case PlanReason::kBadD:           return "bad_D";
        case PlanReason::kTopkTooSmall:   return "topk_too_small";
        case PlanReason::kLseRequested:   return "out_lse_requested";
        case PlanReason::kLogmBias:       return "kv_logm_bias";
        case PlanReason::kQGroupsNotFusable: return "q_groups_ne_1";
        case PlanReason::kScratchTooSmall:return "scratch_too_small";
        case PlanReason::kNoSplitsToFuse: return "want_s_le_1";
        case PlanReason::kRegression:     return "regression_vs_legacy";
        default:                          break;
    }
    return "?";
}

// fail-closed planner. `target_splits` is the occupancy target (8 for M=12 -> 96 CTAs); the fused
// split count is never allowed to fall below the legacy split count, so the fused path can only ever
// add CTAs, never take them away (Wave-141-A: the Wave-140 rule `fused_want_s = min(target, scratch)`
// dropped to 8 whenever legacy asked for more, which is exactly the kRegression fallback that ate
// 100 % of the live B=4 long-context verify calls).
constexpr FusedReducePlan solve_plan(int M, int n_heads, int D, int top_k, ScratchCapacity sc,
                                     bool out_lse_nonnull, bool enabled, int mqa_splits, int target_splits,
                                     bool has_kv_logm_bias, bool has_early_stop) noexcept {
    FusedReducePlan p;
    if (!enabled) { p.reason = PlanReason::kDisabled; return p; }
    if (M <= 0 || M > kMaxM) { p.reason = PlanReason::kBadM; return p; }
    if (n_heads <= 0 || n_heads > kMaxHeads) { p.reason = PlanReason::kBadHeads; return p; }
    if (D != kSplitD) { p.reason = PlanReason::kBadD; return p; }
    p.q_groups      = q_groups_of(n_heads);
    p.early_stop    = has_early_stop;
    p.legacy_want_s = legacy_want_s(M, n_heads, mqa_splits);
    // The fused epilogue owns exactly one (m, q_grp) arrival bucket. n_heads > 16 is the h32 WMMA
    // regime, which is a different numeric path and keeps its legacy kernels.
    if (p.q_groups != 1) { p.reason = PlanReason::kQGroupsNotFusable; return p; }
    if (top_k < kTargetSplits * kKvTileRows) { p.reason = PlanReason::kTopkTooSmall; return p; }
    if (out_lse_nonnull) { p.reason = PlanReason::kLseRequested; return p; }
    // The fused kernel is a textual mirror of dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel (no logm
    // bias anywhere in it), so a logm-biased launch must keep using the logm kernels.
    if (has_kv_logm_bias) { p.reason = PlanReason::kLogmBias; return p; }
    // Wave-141-A: d_early_stop is NOT a blocker any more. The fused kernel latches the flag through
    // shared memory, keeps the arrival counter exact (every CTA always arrives) and re-reads the flag
    // after the acquire fence before the epilogue, so a mid-launch stop can neither leak the counter
    // nor reduce stale splits. See the kernel comment for the full invariant.
    p.scratch_max_s = scratch_max_splits(M, n_heads, sc);
    if (p.scratch_max_s < p.legacy_want_s || p.scratch_max_s < 2) { p.reason = PlanReason::kScratchTooSmall; return p; }
    int tgt = target_splits > kMaxSplits ? kMaxSplits : (target_splits < 1 ? 1 : target_splits);
    if (tgt < p.legacy_want_s) tgt = p.legacy_want_s;                  // never regress against legacy
    p.fused_want_s = tgt < p.scratch_max_s ? tgt : p.scratch_max_s;    // min(max(target, legacy), scratch)
    if (p.fused_want_s <= 1) { p.reason = PlanReason::kNoSplitsToFuse; return p; }
    if (p.fused_want_s < p.legacy_want_s) { p.reason = PlanReason::kRegression; return p; }
    p.use_fused           = true;
    p.reason              = PlanReason::kFused;
    p.main_ctas           = M * p.q_groups * p.fused_want_s;
    p.legacy_reduce_ctas  = M * n_heads;
    p.occupancy_pct       = p.main_ctas >= kAmdCusGfx1100 ? 100 : (p.main_ctas * 100) / kAmdCusGfx1100;
    p.split_slots_needed  = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(p.fused_want_s);
    return p;
}

// Convenience overload with the audited scratch.
constexpr FusedReducePlan solve_plan(int M, int n_heads, int D, int top_k, bool out_lse_nonnull, bool enabled,
                                     int mqa_splits, int target_splits, bool has_kv_logm_bias,
                                     bool has_early_stop) noexcept {
    return solve_plan(M, n_heads, D, top_k, kAuditedDsaFastScratch, out_lse_nonnull, enabled, mqa_splits,
                      target_splits, has_kv_logm_bias, has_early_stop);
}

// ---------------------------------------------------------------------------
// 0-ULP CPU oracle
// ---------------------------------------------------------------------------
namespace oracle {

// Deterministic stand-in for the device __expf. Both references below call the
// SAME function, so its exact bits cancel in the parity proof (legacy vs fused).
inline float dev_expf(float x) noexcept { return std::exp2f(x * 1.4426950408889634f); }

// Bit-exact CPU replica of dsa_mqa_split_reduce_d256_kernel for one (m, qh):
// 256 "threads" (d = threadIdx.x), s_m/s_l staged cooperatively, identical loop order.
inline void legacy_reduce_head(const float* __restrict split_m, const float* __restrict split_l,
                               const float* __restrict split_o, int n_heads, int num_splits, int m, int qh,
                               float* __restrict out /* [M*n_heads*256] */) noexcept {
    const size_t base_slot = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) *
                             static_cast<size_t>(num_splits);
    float s_m[kMaxSplits];
    float s_l[kMaxSplits];
    for (int d = 0; d < kMaxSplits; ++d) { s_m[d] = 0.0f; s_l[d] = 0.0f; }  // device: uninitialised, only [0,num_splits) read
    for (int d = 0; d < num_splits; ++d) { s_m[d] = split_m[base_slot + static_cast<size_t>(d)]; s_l[d] = split_l[base_slot + static_cast<size_t>(d)]; }
    for (int d = 0; d < kSplitD; ++d) {
        float m_tot = -std::numeric_limits<float>::max();
        for (int s = 0; s < num_splits; ++s) {
            if (s_l[s] > 0.0f) m_tot = std::fmax(m_tot, s_m[s]);
        }
        float l_tot = 0.0f;
        float o_d   = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ls = s_l[s];
            if (ls > 0.0f) {
                const float sc = dev_expf(s_m[s] - m_tot);
                l_tot += ls * sc;
                o_d = std::fmaf(sc, split_o[(base_slot + static_cast<size_t>(s)) * static_cast<size_t>(kSplitD) + static_cast<size_t>(d)], o_d);
            }
        }
        out[(static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(kSplitD) + static_cast<size_t>(d)] =
            (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
    }
}

// Legacy 2-launch path: main kernel writes splits, then reduce kernel over all (m, qh).
inline void legacy_reduce_all(const std::vector<float>& split_m, const std::vector<float>& split_l,
                              const std::vector<float>& split_o, int M, int n_heads, int num_splits,
                              std::vector<float>& out) noexcept {
    for (int m = 0; m < M; ++m)
        for (int qh = 0; qh < n_heads; ++qh)
            legacy_reduce_head(split_m.data(), split_l.data(), split_o.data(), n_heads, num_splits, m, qh, out.data());
}

// Fused last-CTA epilogue for block (m, qg): identical per-head formula, iterated over the
// <= 16 heads of this CTA group (same loop as the fused kernel's `if (is_last_cta)` block).
inline void fused_epilogue_block(const float* __restrict split_m, const float* __restrict split_l,
                                 const float* __restrict split_o, int n_heads, int num_splits, int m, int qg,
                                 float* __restrict out) noexcept {
    const int qh_lo = qg * kHeadsPerGroup;
    const int qh_hi = std::min(qh_lo + kHeadsPerGroup, n_heads);
    for (int qh = qh_lo; qh < qh_hi; ++qh) {
        const size_t base_slot = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) *
                                 static_cast<size_t>(num_splits);
        float s_m[kMaxSplits];
        float s_l[kMaxSplits];
        for (int d = 0; d < kMaxSplits; ++d) { s_m[d] = 0.0f; s_l[d] = 0.0f; }
        for (int d = 0; d < num_splits; ++d) { s_m[d] = split_m[base_slot + static_cast<size_t>(d)]; s_l[d] = split_l[base_slot + static_cast<size_t>(d)]; }
        for (int d = 0; d < kSplitD; ++d) {
            float m_tot = -std::numeric_limits<float>::max();
            for (int s = 0; s < num_splits; ++s) {
                if (s_l[s] > 0.0f) m_tot = std::fmax(m_tot, s_m[s]);
            }
            float l_tot = 0.0f;
            float o_d   = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ls = s_l[s];
                if (ls > 0.0f) {
                    const float sc = dev_expf(s_m[s] - m_tot);
                    l_tot += ls * sc;
                    o_d = std::fmaf(sc, split_o[(base_slot + static_cast<size_t>(s)) * static_cast<size_t>(kSplitD) + static_cast<size_t>(d)], o_d);
                }
            }
            out[(static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(kSplitD) + static_cast<size_t>(d)] =
                (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
        }
    }
}

// Arrival protocol state: done[m * q_groups + qg] (uint32_t, zero-initialised __device__ array).
struct ArrivalState {
    uint32_t done[kArrivalSlots] = {};
};

// One CTA arrival for block (m, qg): prev = atomicAdd(&done[idx], 1); is_last = (prev == want_s - 1).
// Mirrors the fused kernel: only the last arrival reduces, then __syncthreads() and done[idx] = 0.
struct ArrivalResult {
    bool is_last      = false;
    uint32_t prev     = 0;
    int   split_id    = -1;
};

inline ArrivalResult arrive(ArrivalState& st, int q_groups, int m, int qg, int split_id, int want_s) noexcept {
    const int idx = m * q_groups + qg;
    ArrivalResult r;
    r.split_id = split_id;
    r.prev     = st.done[idx];      // fetch_add returns the old value
    st.done[idx] = st.done[idx] + 1u;
    r.is_last  = (r.prev == static_cast<uint32_t>(want_s - 1));
    return r;
}

inline void reset_counter(ArrivalState& st, int q_groups, int m, int qg) noexcept { st.done[m * q_groups + qg] = 0u; }

// Simulates ONE fused launch with an arbitrary arrival order per block.
// arrival_perm[(m * q_groups + qg) * want_s + i] = split_id of the i-th arriving CTA of that block.
// Returns false if the arrival invariant breaks (a block does not see exactly one last CTA
// or a counter is not back to zero at the end of the launch).
inline bool simulate_fused_launch(const std::vector<float>& split_m, const std::vector<float>& split_l,
                                  const std::vector<float>& split_o, int M, int n_heads, int num_splits,
                                  const std::vector<int>& arrival_perm, ArrivalState& st,
                                  std::vector<float>& out) noexcept {
    const int qg_n = q_groups_of(n_heads);
    std::vector<int> last_seen(static_cast<size_t>(M) * static_cast<size_t>(qg_n), 0);
    for (int m = 0; m < M; ++m) {
        for (int qg = 0; qg < qg_n; ++qg) {
            const size_t pb = (static_cast<size_t>(m) * static_cast<size_t>(qg_n) + static_cast<size_t>(qg)) * static_cast<size_t>(num_splits);
            for (int i = 0; i < num_splits; ++i) {
                const int sid = arrival_perm[pb + static_cast<size_t>(i)];
                const ArrivalResult r = arrive(st, qg_n, m, qg, sid, num_splits);
                if (r.is_last) {
                    last_seen[static_cast<size_t>(m) * static_cast<size_t>(qg_n) + static_cast<size_t>(qg)] += 1;
                    fused_epilogue_block(split_m.data(), split_l.data(), split_o.data(), n_heads, num_splits, m, qg, out.data());
                    reset_counter(st, qg_n, m, qg);   // __syncthreads(); if (tid == 0) done[idx] = 0;
                }
            }
        }
    }
    for (int v : last_seen) if (v != 1) return false;
    for (int i = 0; i < kArrivalSlots; ++i) if (st.done[i] != 0u) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Wave-141-A early-stop protocol oracle.
//
// Device protocol (dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel):
//   1. every CTA latches *d_early_stop ONCE through shared memory (block-uniform),
//   2. a latched CTA skips the KV scan + split store but STILL arrives,
//   3. the last arrival re-reads the latch after the acquire fence; if it is set it skips the
//      epilogue and only self-resets the counter.
// The latch is monotone inside a launch, so `latch_at_reduce == OR over the CTAs of the block`.
// stop_pattern[(m * q_groups + qg) * want_s + i] = 1 for the i-th arriving CTA of that block if that
// CTA observed the latch set at entry.
//
// Invariants proven by the CPU test, for EVERY stop pattern and EVERY arrival order:
//   * exactly one last CTA per block and st.done[] == 0 afterwards -> HIP-graph replay safe,
//   * the epilogue runs for a block iff no CTA of that block was stopped -> out is never written
//     from a stale split slice, which is exactly the legacy pair's behaviour (the main kernel and
//     the reduce kernel both early-exit on the same latch).
struct StopLaunchResult {
    bool   counter_clean = false;  // every done[] == 0 after the launch
    size_t reduced       = 0;      // blocks whose epilogue ran
    size_t expected      = 0;      // blocks with no stopped CTA (must all reduce)
    size_t last_total    = 0;      // total last-CTA arrivals (must be one per block)
    size_t blocks        = 0;
};

inline StopLaunchResult simulate_fused_launch_stopped(
    const std::vector<float>& split_m, const std::vector<float>& split_l,
    const std::vector<float>& split_o, int M, int n_heads, int num_splits,
    const std::vector<int>& arrival_perm, const std::vector<int>& stop_pattern,
    ArrivalState& st, std::vector<float>& out) noexcept {
    const int qg_n = q_groups_of(n_heads);
    StopLaunchResult res;
    res.blocks = static_cast<size_t>(M) * static_cast<size_t>(qg_n);
    for (int m = 0; m < M; ++m) {
        for (int qg = 0; qg < qg_n; ++qg) {
            const size_t pb = (static_cast<size_t>(m) * static_cast<size_t>(qg_n) + static_cast<size_t>(qg)) * static_cast<size_t>(num_splits);
            bool any_stopped = false;   // build-up of the monotone latch; complete when the last CTA arrives
            for (int i = 0; i < num_splits; ++i) {
                const bool stopped = stop_pattern[pb + static_cast<size_t>(i)] != 0;
                any_stopped = any_stopped || stopped;
                const ArrivalResult r = arrive(st, qg_n, m, qg, arrival_perm[pb + static_cast<size_t>(i)], num_splits);
                if (!r.is_last) continue;
                ++res.last_total;
                if (!any_stopped) {
                    fused_epilogue_block(split_m.data(), split_l.data(), split_o.data(), n_heads, num_splits, m, qg, out.data());
                    ++res.reduced;
                }
                reset_counter(st, qg_n, m, qg);   // self-reset on BOTH paths
            }
            bool block_or = false;
            for (int i = 0; i < num_splits; ++i) block_or = block_or || stop_pattern[pb + static_cast<size_t>(i)] != 0;
            if (!block_or) ++res.expected;
        }
    }
    bool clean = true;
    for (int i = 0; i < kArrivalSlots; ++i) if (st.done[i] != 0u) clean = false;
    res.counter_clean = clean;
    return res;
}

// The Wave-140 protocol, kept as a negative control: a stopped CTA returns BEFORE the atomicAdd, so
// any launch in which only some CTAs observe the latch leaks the arrival counter. The CPU test
// asserts that this simulation breaks and that simulate_fused_launch_stopped() does not.
inline bool simulate_fused_launch_stopped_w140(ArrivalState& st, int M, int n_heads, int num_splits,
                                              const std::vector<int>& stop_pattern) noexcept {
    const int qg_n = q_groups_of(n_heads);
    for (int m = 0; m < M; ++m) {
        for (int qg = 0; qg < qg_n; ++qg) {
            const size_t pb = (static_cast<size_t>(m) * static_cast<size_t>(qg_n) + static_cast<size_t>(qg)) * static_cast<size_t>(num_splits);
            for (int i = 0; i < num_splits; ++i) {
                if (stop_pattern[pb + static_cast<size_t>(i)] != 0) continue;   // Wave-140: return before arriving
                const ArrivalResult r = arrive(st, qg_n, m, qg, i, num_splits);
                if (r.is_last) reset_counter(st, qg_n, m, qg);
            }
        }
    }
    for (int i = 0; i < kArrivalSlots; ++i) if (st.done[i] != 0u) return false;
    return true;
}

}  // namespace oracle
}  // namespace w140a
}  // namespace nemochonk
}  // namespace hf
