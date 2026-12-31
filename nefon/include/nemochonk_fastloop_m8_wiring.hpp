#pragma once
// ============================================================================
// Wave-114-B: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 Wavefront -- Host-Side
// Control-Plane Wiring: eligibility / fallback matrix, strict VRAM budget proof,
// exact 2-slot DeltaLog / WY-Shadow prefix commit-rollback shadow tracker, and
// live telemetry. 100% host-only C++20 (zero CUDA/HIP runtime dependency) so it
// compiles inside nemochonk_engine.cu and in standalone ASan+UBSan CPU tests.
//
// Honest scope boundary (read this first):
//   This header wires the FastLoop planner (nemochonk_fastloop_wavefront.hpp)
//   into the engine as a READ-ONLY control plane behind NEFON_V4_FASTLOOP_M8
//   (default 0):
//     - per solo verify step it decides whether the M=8 wavefront is admissible
//       (B==1, M==4 front window, no Pro VII remote step, effort in
//       {high,max,persistent}, no grammar row mask, +0 B VRAM proof on the live
//       buffers),
//     - it mirrors the exact 2-slot prefix commit / rollback bookkeeping of the
//       step (cutoff a = n_acc + 1 over the staged window) on the planner's
//       WavefrontGdpRollbackState, cross-checked against the engine cursor,
//     - it exports telemetry (steps, lookahead hits, rollbacks, last reject
//       reason) to /health and /api/stats for the live A/B.
//   It NEVER changes a kernel launch, a graph, a token, a commit or any GPU
//   buffer. With the flag OFF every entry point is a single branch; with the
//   flag ON the sequential r=1 (Pass-1) + r=2 (verify_macro_r2) passes still run
//   unchanged, so the emitted token stream is identical. The fused mixed-depth
//   M=8 trunk pass itself needs per-row depth routing INSIDE the V4 kernels
//   (emit_v4_macro_r2_body runs all M rows at one uniform depth through
//   in_v4_macro_r2_ / in_v4_micro_m2_ bool references) and therefore requires a
//   live-silicon window; it is deliberately NOT part of this host-only wiring.
// ============================================================================

#include "nemochonk_fastloop_wavefront.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace hf::nemochonk::fastloop_m8_wiring {

namespace fl = hf::nemochonk::fastloop;

// ============================================================================
// 1. Strict VRAM budget (bit-exact parity with nemochonk_gdp_wy_shadow.cuh and
//    the W112-Pi1 contract fastloop_m8_wavefront_v1.hpp, SHA-256
//    a2cf6138348e640b5c258f279210213d693dc256d578bc1b01ec5db04a933bbb).
// ============================================================================

inline constexpr size_t kXtxReserveBytesFloor = 32675725ULL; // floor(31.162 MiB)
inline constexpr int    kNumGdpLayers          = fl::kNumGdpLayers;      // 32
inline constexpr int    kGdpVHeads            = fl::kGdpHV;             // 24
inline constexpr int    kGdpDk                = fl::kGdpDk;             // 128
inline constexpr int    kGdpDv                = fl::kGdpDv;             // 64
inline constexpr int    kGdpR                 = 3;
inline constexpr int    kGdpConvStateLen      = fl::kGdpConvStateLen;   // 3
inline constexpr int    kGdpC                 = fl::kGdpC;              // 16896
inline constexpr int    kFrontWindowM         = fl::kFrontRows;         // 4: the live V4 3x2 step shape (K = 3)

[[nodiscard]] constexpr size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

struct WyShadowBytes {
    int    max_m                        = 0;
    int    max_rank                     = 0;
    size_t wy_per_layer_scratch_bytes   = 0;
    size_t commit_cache_all_layers_bytes = 0;
    size_t qkv_raw_hist_all_layers_bytes = 0;
    size_t total_full_cached_bytes      = 0;
    bool   fits_xtx_reserve             = false;
};

// Exact 2-slot WY-Shadow byte layout for the M-token commit window.
//   per-layer scratch : Kn, W, U(dv) (hv*n*dk / hv*n*dk / hv*n*dv), Qn (hv*m*dk),
//                       T_wy (hv*n*n f64), G_cum (hv*n f64), alpha_cum (hv*m f64), beta (hv*n f64)
//   commit cache 32L  : Kn (hv*n*dk), DV (hv*n*dv), G_cum (hv*n f64)
//   qkv raw hist 32L  : m * conv_c * 4
// where n = m * R (Householder rank rows). Every term is 256-byte aligned.
[[nodiscard]] constexpr WyShadowBytes compute_wy_shadow_bytes(int m) noexcept {
    WyShadowBytes out{};
    if (m <= 0) return out;
    const size_t hv = static_cast<size_t>(kGdpVHeads);
    const size_t ms = static_cast<size_t>(m);
    const size_t n  = ms * static_cast<size_t>(kGdpR);
    out.max_m = m;
    out.max_rank = static_cast<int>(n);
    out.wy_per_layer_scratch_bytes =
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDv) * sizeof(float)) +
        align256(hv * ms * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * n * sizeof(double)) +
        align256(hv * n * sizeof(double)) +
        align256(hv * ms * sizeof(double)) +
        align256(hv * n * sizeof(double));
    const size_t cc_1l =
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDv) * sizeof(float)) +
        align256(hv * n * sizeof(double));
    out.commit_cache_all_layers_bytes = static_cast<size_t>(kNumGdpLayers) * cc_1l;
    out.qkv_raw_hist_all_layers_bytes =
        static_cast<size_t>(kNumGdpLayers) * align256(ms * size_t(kGdpC) * sizeof(float));
    out.total_full_cached_bytes =
        out.wy_per_layer_scratch_bytes + out.commit_cache_all_layers_bytes + out.qkv_raw_hist_all_layers_bytes;
    out.fits_xtx_reserve = out.total_full_cached_bytes <= kXtxReserveBytesFloor;
    return out;
}

// Strict "<= 31.162 MiB" WY-Shadow VRAM proof for the 2-slot M=8 design.
static_assert(compute_wy_shadow_bytes(fl::kWavefrontM).wy_per_layer_scratch_bytes == 956928ULL,
              "WY-Shadow M=8 1L scratch must be 956,928 B (parity with nemochonk_gdp_wy_shadow.cuh)");
static_assert(compute_wy_shadow_bytes(fl::kWavefrontM).commit_cache_all_layers_bytes == 14303232ULL,
              "WY-Shadow M=8 32L commit cache must be 14,303,232 B");
static_assert(compute_wy_shadow_bytes(fl::kWavefrontM).qkv_raw_hist_all_layers_bytes == 17301504ULL,
              "WY-Shadow M=8 32L qkv raw hist must be 17,301,504 B");
static_assert(compute_wy_shadow_bytes(fl::kWavefrontM).total_full_cached_bytes == 32561664ULL,
              "2-slot WY-Shadow M=8 total must be 32,561,664 B = 31.053 MiB");
static_assert(compute_wy_shadow_bytes(fl::kWavefrontM).fits_xtx_reserve,
              "2-slot WY-Shadow M=8 (32,561,664 B) must fit the XTX 31.162 MiB reserve (32,675,725 B)");
static_assert(kXtxReserveBytesFloor - compute_wy_shadow_bytes(fl::kWavefrontM).total_full_cached_bytes == 114061ULL,
              "WY-Shadow M=8 exact XTX headroom must be 114,061 B");
static_assert(!compute_wy_shadow_bytes(fl::kWavefrontM + 1).fits_xtx_reserve,
              "Fail closed: WY-Shadow M=9 overflows the XTX 31.162 MiB reserve");
static_assert(fl::kWyShadowBytesPerSlot == 31653888ULL,
              "GDP-H3 state per 2-slot shadow slot must be 31,653,888 B (SSM 25,165,824 + conv 6,488,064)");
static_assert(fl::kMacroXBytes8 == 294912ULL, "8 * 9216 * 4 B = 294,912 B macro x_entry / s_cur snapshot");
static_assert(fl::kWavefrontM == 8 && fl::kFrontRows == 4 && fl::kBackRows == 4, "M=8 = 4 + 4 mixed-depth wavefront");
static_assert(fl::kWavefrontM <= fl::kMaxWyShadowM, "M=8 fits kGdpWyShadowMaxM=17");

// ============================================================================
// 2. Eligibility / fallback matrix (pure, constexpr, fail-closed)
// ============================================================================

// V4EffortTier ordinals (v4_nested::V4EffortTier), kept independent of the
// device adapter header exactly like v4_macro_r2_w91_policy.hpp does.
inline constexpr int kEffortNone = 0;
inline constexpr int kEffortLow = 1;
inline constexpr int kEffortMedium = 2;
inline constexpr int kEffortHigh = 3;
inline constexpr int kEffortMax = 4;
inline constexpr int kEffortPersistent = 5;

// Mirrors v4_macro_r2_w91::resolve_effort_macro_policy: only High / Max /
// Persistent ever escalate to the r=2 macro pass, so only they carry the
// "r=1 then r=2" sequential cost that FastLoop M=8 removes.
[[nodiscard]] constexpr bool effort_allows_macro_r2(int tier) noexcept {
    return tier == kEffortHigh || tier == kEffortMax || tier == kEffortPersistent;
}

enum class RejectReason : uint32_t {
    None              = 0,
    FlagOff           = 1,
    BatchGt1          = 2,
    MGt8              = 3,
    MNotFrontWindow4  = 4,
    Pro7Remote        = 5,
    EffortUnsupported = 6,
    GrammarRowMask    = 7,
    VramBudget        = 8,
};

inline constexpr const char* kRejectReasonStr[] = {
    "none",
    "flag_off",
    "batch_gt_1",
    "m_gt_8",
    "m_not_front_window_4",
    "pro7_remote",
    "effort_unsupported",
    "grammar_row_mask",
    "vram_budget",
};

[[nodiscard]] constexpr const char* reject_reason_str(RejectReason r) noexcept {
    const auto i = static_cast<size_t>(r);
    return i < std::size(kRejectReasonStr) ? kRejectReasonStr[i] : "unknown";
}

struct EligibilityInput {
    bool flag_enabled       = false; // NEFON_V4_FASTLOOP_M8 (default 0)
    int  batch_slots        = 1;     // engine max_batch_slots_ (B). FastLoop is strictly B=1 solo.
    int  M                  = 0;     // verify rows = K + 1 of the step that ran
    bool pro7_remote        = false; // pro7_remote(base_pos + M) for this step
    int  effort_tier        = kEffortNone;
    bool grammar_row_mask   = false; // grammar / response_format row mask pending
    float temperature       = 0.0f;  // informational only: T=0 and T>0 are both admissible
    bool zero_vram_budget_ok = true; // fl::verify_zero_extra_vram_budget() on the LIVE buffers
};

struct Eligibility {
    bool        eligible = false;
    RejectReason reason  = RejectReason::None;
    [[nodiscard]] constexpr const char* reason_str() const noexcept { return reject_reason_str(reason); }
};

// Fallback (-> standard sequential r=1 + r=2) is the default. Eligibility is the
// narrow intersection: B==1, M==4, local XTX step, r=2-capable effort, no grammar
// mask, +0 B VRAM proof. Order of reasons is the live telemetry precedence.
[[nodiscard]] constexpr Eligibility evaluate_fastloop_m8_eligible(const EligibilityInput& in) noexcept {
    if (!in.flag_enabled)                 return {false, RejectReason::FlagOff};
    if (in.batch_slots > 1)               return {false, RejectReason::BatchGt1};
    if (in.M > fl::kWavefrontM)           return {false, RejectReason::MGt8};
    if (in.M != kFrontWindowM)            return {false, RejectReason::MNotFrontWindow4};
    if (in.pro7_remote)                   return {false, RejectReason::Pro7Remote};
    if (!effort_allows_macro_r2(in.effort_tier)) return {false, RejectReason::EffortUnsupported};
    if (in.grammar_row_mask)              return {false, RejectReason::GrammarRowMask};
    if (!in.zero_vram_budget_ok)          return {false, RejectReason::VramBudget};
    (void)in.temperature; // both T=0 (greedy coupling) and T>0 (Gumbel-Max TVD=0) are admissible
    return {true, RejectReason::None};
}

static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = false}).eligible, "flag OFF => always fallback");
static_assert(evaluate_fastloop_m8_eligible({.flag_enabled = false}).reason == RejectReason::FlagOff);
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .batch_slots = 4, .M = 4,
                                              .effort_tier = kEffortMax}).eligible, "B>1 => fallback");
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 9, .effort_tier = kEffortMax}).eligible, "M>8 => fallback");
static_assert(evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 9, .effort_tier = kEffortMax}).reason == RejectReason::MGt8);
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 8, .effort_tier = kEffortMax}).eligible,
              "M=8 whole-pass verify is not the 4+4 wavefront front window => fallback");
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .pro7_remote = true,
                                              .effort_tier = kEffortMax}).eligible, "Pro VII remote step => fallback");
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .effort_tier = kEffortNone}).eligible,
              "effort=none never escalates to r=2 => fallback");
static_assert(evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .effort_tier = kEffortHigh,
                                             .temperature = 0.0f}).eligible, "T=0 greedy is admissible");
static_assert(evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .effort_tier = kEffortPersistent,
                                             .temperature = 0.8f}).eligible, "T>0 sampled is admissible");
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .effort_tier = kEffortMax,
                                              .grammar_row_mask = true}).eligible, "grammar mask => fallback");
static_assert(!evaluate_fastloop_m8_eligible({.flag_enabled = true, .M = 4, .effort_tier = kEffortMax,
                                              .zero_vram_budget_ok = false}).eligible, "live VRAM proof fails => fallback");

// Wave-115 (P0 #2): eligibility must see the ACTIVE decode cohort, not the boot-time
// max_batch_slots_ (always 4 on the B=4 :4481 server). The observer is only called from
// the solo verify entries (verify_draft_tokens / _sampled); batched decode goes through
// forward_batch_verify, which sets active_batch_num_slots_ = B for its scope only and
// restores it (0) on exit. A solo step therefore resolves to 1 and a hypothetical
// observer call inside a batched step resolves to B (still rejected as batch_gt_1).
[[nodiscard]] constexpr int resolve_active_batch_slots(int active_batch_num_slots) noexcept {
    return active_batch_num_slots > 1 ? active_batch_num_slots : 1;
}

static_assert(resolve_active_batch_slots(0) == 1, "solo verify on a max_batch=4 server => B=1");
static_assert(resolve_active_batch_slots(1) == 1);
static_assert(resolve_active_batch_slots(-3) == 1);
static_assert(resolve_active_batch_slots(4) == 4, "active B=4 cohort => batch_gt_1");
static_assert(evaluate_fastloop_m8_eligible({.flag_enabled = true, .batch_slots = resolve_active_batch_slots(0),
                                             .M = 4, .effort_tier = kEffortMax}).eligible,
              "W115: solo max request on a B=4 server is eligible");

// ============================================================================
// 3. Telemetry snapshot (POD; safe to read from any thread)
// ============================================================================

struct TelemetrySnapshot {
    bool     enabled            = false;
    uint64_t steps              = 0; // eligible verify steps observed (would run the M=8 wavefront)
    uint64_t fallbacks          = 0; // steps that fell back to sequential r=1 + r=2
    uint64_t lookahead_hits     = 0; // eligible steps with ALL drafts accepted (back window would promote: 1 trunk launch saved)
    uint64_t rollbacks          = 0; // eligible steps with >= 1 reject (exact prefix rollback a = n_acc + 1)
    uint64_t pos_mismatches     = 0; // shadow committed_pos != engine base_pos at step entry (fail-safe re-anchor)
    uint64_t greedy_steps       = 0; // T = 0
    uint64_t sampled_steps      = 0; // T > 0
    uint32_t last_cutoff_a      = 0; // committed tokens of the last rollback (1..3)
    const char* reject_reason   = "none"; // last fallback reason (static storage)
    uint64_t wy_shadow_m8_bytes = 0; // static proof: 32,561,664
    uint64_t xtx_reserve_bytes  = 0; // static proof: 32,675,725 (31.162 MiB)
    int64_t  shadow_committed_pos = 0;
    bool     shadow_valid       = false;
};

// Wave-115 (P0 #2): lookahead hit rate over ELIGIBLE steps (0 when none observed).
[[nodiscard]] constexpr double lookahead_hit_rate(const TelemetrySnapshot& t) noexcept {
    return t.steps > 0 ? static_cast<double>(t.lookahead_hits) / static_cast<double>(t.steps) : 0.0;
}

// ============================================================================
// 4. Controller: shadow-tracks the exact 2-slot prefix commit / rollback of
//    every eligible step on the planner's WavefrontGdpRollbackState.
//
//    Thread-safety: identical contract to cur_pos_ / gdp_ring_slot_ -- the
//    engine's verify entry points are serialized per engine instance.
// ============================================================================

struct StepInput {
    EligibilityInput elig{};
    int              n_acc    = 0;       // engine accepted draft count in [0..K]
    int              K        = 0;       // drafts in this step (M - 1)
    int64_t          base_pos = 0;       // engine cur_pos_ at step entry
    const int64_t*   toks     = nullptr; // [M] pending + drafts (host mirror of the step tokens)
    fl::RollbackBackend backend = fl::RollbackBackend::kDeltaLog;
};

struct StepResult {
    bool        eligible    = false;
    RejectReason reason     = RejectReason::None;
    int         a           = 0;     // committed tokens = n_acc + 1 (eligible steps only)
    bool        full_promote = false; // all drafts accepted -> back window would promote
    bool        pos_reset   = false; // shadow was re-anchored at this step
};

class Controller {
public:
    // Re-anchor the shadow at `pos`. Telemetry counters are cumulative (engine-wide,
    // like every other /health counter) and are deliberately NOT cleared here.
    void reanchor(fl::RollbackBackend backend, int64_t pos) noexcept {
        gdp_ = fl::WavefrontGdpRollbackState{};
        gdp_.backend = backend;
        gdp_.committed_pos = pos;
        gdp_.kv_len = pos;
        backend_ = backend;
        shadow_valid_ = false;
        publish_shadow();
    }

    [[nodiscard]] StepResult observe_verify_step(const StepInput& in) noexcept {
        StepResult r{};
        const Eligibility e = evaluate_fastloop_m8_eligible(in.elig);
        r.eligible = e.eligible;
        r.reason = e.reason;
        if (!e.eligible) {
            // Standard sequential path ran. Nothing to track; a fallback step is
            // out-of-band for the shadow so re-anchor on the next eligible step.
            fallbacks_.fetch_add(1, std::memory_order_relaxed);
            reject_reason_.store(static_cast<uint32_t>(e.reason), std::memory_order_relaxed);
            shadow_valid_ = false;
            publish_shadow();
            return r;
        }
        steps_.fetch_add(1, std::memory_order_relaxed);
        if (in.elig.temperature > 0.0f) sampled_steps_.fetch_add(1, std::memory_order_relaxed);
        else                           greedy_steps_.fetch_add(1, std::memory_order_relaxed);

        // Live consistency invariant: the engine sets cur_pos_ = base_pos + n_acc + 1
        // after every verify, which is exactly the shadow's committed_pos. Any
        // divergence (reset_sequence, prefix restore, out-of-band rollback) is
        // counted and re-anchored fail-safe instead of silently tracking garbage.
        if (shadow_valid_ && gdp_.committed_pos != in.base_pos) {
            pos_mismatches_.fetch_add(1, std::memory_order_relaxed);
            shadow_valid_ = false;
            r.pos_reset = true;
        }
        if (!shadow_valid_) {
            gdp_ = fl::WavefrontGdpRollbackState{};
            gdp_.backend = in.backend;
            gdp_.committed_pos = in.base_pos;
            gdp_.kv_len = in.base_pos;
            shadow_valid_ = true;
            if (r.pos_reset) backend_ = in.backend;
            publish_shadow();
        }

        const int M = in.elig.M;                       // == kFrontWindowM == 4 here
        const int a = std::clamp(in.n_acc + 1, 1, M);  // exact prefix cutoff
        int32_t toks32[fl::kWavefrontM] = {};
        const int n_toks = std::min(M, fl::kWavefrontM);
        for (int i = 0; i < n_toks; ++i) {
            toks32[i] = in.toks ? static_cast<int32_t>(in.toks[i]) : int32_t{-1};
        }
        // Stage the front-window rows [0..M) speculatively above S_committed, then
        // commit the exact accepted prefix. S_committed only ever advances to the
        // accepted prefix digest; the rejected tail is discarded, never replayed.
        gdp_.record_r1_deltas(/*base_slot=*/0, n_toks, toks32, in.base_pos);
        const bool full = (in.K == M - 1) && (in.n_acc >= in.K);
        const fl::GdpCommitAction act = gdp_.commit_prefix(a, /*staged_total=*/n_toks, /*promote_back=*/false);
        (void)act; // bookkeeping is on gdp_; act is the test oracle, mirrored in StepResult
        r.a = a;
        r.full_promote = full;
        if (full) {
            lookahead_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            rollbacks_.fetch_add(1, std::memory_order_relaxed);
            last_cutoff_a_.store(static_cast<uint32_t>(a), std::memory_order_relaxed);
        }
        publish_shadow();
        return r;
    }

    [[nodiscard]] TelemetrySnapshot telemetry() const noexcept {
        TelemetrySnapshot s{};
        s.enabled = enabled_.load(std::memory_order_relaxed);
        s.steps = steps_.load(std::memory_order_relaxed);
        s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
        s.lookahead_hits = lookahead_hits_.load(std::memory_order_relaxed);
        s.rollbacks = rollbacks_.load(std::memory_order_relaxed);
        s.pos_mismatches = pos_mismatches_.load(std::memory_order_relaxed);
        s.greedy_steps = greedy_steps_.load(std::memory_order_relaxed);
        s.sampled_steps = sampled_steps_.load(std::memory_order_relaxed);
        s.last_cutoff_a = last_cutoff_a_.load(std::memory_order_relaxed);
        s.reject_reason = reject_reason_str(static_cast<RejectReason>(reject_reason_.load(std::memory_order_relaxed)));
        s.wy_shadow_m8_bytes = compute_wy_shadow_bytes(fl::kWavefrontM).total_full_cached_bytes;
        s.xtx_reserve_bytes = kXtxReserveBytesFloor;
        s.shadow_committed_pos = shadow_pos_.load(std::memory_order_relaxed);
        s.shadow_valid = shadow_ok_.load(std::memory_order_relaxed);
        return s;
    }

    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    // Promotion rate of eligible steps: the live A/B gate number for the data-plane follow-up.
    [[nodiscard]] double lookahead_hit_rate() const noexcept {
        const double st = static_cast<double>(steps_.load(std::memory_order_relaxed));
        return st > 0.0 ? static_cast<double>(lookahead_hits_.load(std::memory_order_relaxed)) / st : 0.0;
    }

private:
    std::atomic<bool>     enabled_{false};
    std::atomic<uint64_t> steps_{0};
    std::atomic<uint64_t> fallbacks_{0};
    std::atomic<uint64_t> lookahead_hits_{0};
    std::atomic<uint64_t> rollbacks_{0};
    std::atomic<uint64_t> pos_mismatches_{0};
    std::atomic<uint64_t> greedy_steps_{0};
    std::atomic<uint64_t> sampled_steps_{0};
    std::atomic<uint32_t> last_cutoff_a_{0};
    std::atomic<uint32_t> reject_reason_{0};
    fl::WavefrontGdpRollbackState gdp_{};
    fl::RollbackBackend backend_ = fl::RollbackBackend::kDeltaLog;
    bool shadow_valid_ = false;
    // Race-free mirrors for telemetry() readers on other threads (the step logic
    // itself runs under the engine's verify serialization, like cur_pos_).
    std::atomic<int64_t> shadow_pos_{0};
    std::atomic<bool>    shadow_ok_{false};

    void publish_shadow() noexcept {
        shadow_pos_.store(gdp_.committed_pos, std::memory_order_relaxed);
        shadow_ok_.store(shadow_valid_, std::memory_order_relaxed);
    }
};

} // namespace hf::nemochonk::fastloop_m8_wiring
