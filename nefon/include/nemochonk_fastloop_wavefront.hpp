#pragma once
// ============================================================================
// Wave-112 Track C: Production FastLoop (arXiv:2612.43564) Mixed-Depth M=8
// Wavefront Planner, Exact DeltaLog/WY-Shadow Rollback State Machine, and
// TVD=0 Gumbel-Max / Rejection-Coupling / Greedy Verifier
//
// Core Idea (V4 3x2 max / persistent):
//   Instead of running TWO sequential M=4 trunk passes per verify step
//   (Pass-1 r=1 at M=4, then Pass-2 r=2 rtr_ro at M=4), steady-state executes
//   ONE mixed-depth M=8 trunk pass:
//     - Rows [0..3] (Front window, r=2): reuse r=1's cached (x_entry, s_cur)
//       via bank_p2 reentry, run strictly read-only on KV (dsa_read_only=true)
//       and GDP-H3 (READ_ONLY_GHOST / DeltaLog-Ghost, S_committed immutable).
//     - Rows [4..7] (Back window, r=1): speculatively drafted from round t-1's
//       r=1 output + MTP (tok_b[0] from r=1 predicting pos_f+4, tok_b[1..3]
//       from MTP predicting pos_f+5..pos_f+7), write canonical KV at
//       [pos_b..pos_b+3] and speculative GDP-H3 deltas into slots [4..7].
//   Benefits:
//     - 1x instead of 2x Dense / GDP / DSA / SharedExp / LM-Head launches
//     - MoE expert deduplication across rows [0..7] (U ~= 39 vs 48 separate)
//     - +0 B permanent VRAM: reuses v4_macro_scratch_rows_=8 buffers,
//       W111-A's M<=16 Split-K, and existing DeltaLog / WY-Shadow slots!
//
// Exact Invariant (why promotion is bit-exact under V4 3x2 rtr_ro):
//   Because r=2 is strictly read-only on KV and GDP-H3 recurrent state, the
//   canonical KV and GDP-H3 state at pos_f+0..pos_f+3 are written ONLY by r=1.
//   Therefore, when r=2 accepts all 4 tokens (tok_f[1..3] and tok_b[0]), rows
//   [4..7]'s r=1 KV, GDP deltas, x_entry, and s_cur are 100% IDENTICAL to
//   having executed r=1 serially after r=2 committed!
//   When ANY verification index d in {0,1,2,3} disagrees:
//     - Commit exact prefix a = d + 1 tokens (tok_f[0..d])
//     - Emit authoritative correction token t_corr from exact TVD=0 coupling
//     - Roll back GDP-H3 via DeltaLog prefix(a) / WY-Shadow commit(a)
//     - Rewind KV cursor to pos_f + a and enter kDrainRefill (M=4 r=1 pass)
//
// Zero CUDA/HIP runtime dependencies: 100% compilable inside both
// nemochonk_engine.cu and standalone ASan+UBSan C++20 CPU test binaries.
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace hf::nemochonk::fastloop {

// ============================================================================
// Exact Core v7 + V4 3x2 + W111-A Geometry Constants
// ============================================================================

inline constexpr int kNumBlocks        = 40;
inline constexpr int kSpanStartBlock   = 2;
inline constexpr int kSpanEndBlock     = 37;
inline constexpr int kNumGdpLayers     = 32;
inline constexpr int kNumDsaLayers     = 8;
inline constexpr int kDim              = 3072;
inline constexpr int kNumStreams       = 3;
inline constexpr int kFlatDim          = kNumStreams * kDim; // 9216 floats = 36,864 B/row
inline constexpr int kFrontRows        = 4;                  // r=2 window: [0..3]
inline constexpr int kBackRows         = 4;                  // r=1 window: [4..7]
inline constexpr int kWavefrontM       = kFrontRows + kBackRows; // 8
inline constexpr int kRefillM          = kBackRows;          // 4
inline constexpr int kW111MaxDecodeM   = 16;                 // W111-A M<=16 Split-K cap
inline constexpr int kMaxWyShadowM     = 17;                 // kGdpWyShadowMaxM
inline constexpr int kWyShadowSlots    = 2;                  // kGdpWyShadowSlots
inline constexpr int kGdpHV            = 24;
inline constexpr int kGdpDv            = 64;
inline constexpr int kGdpDk            = 128;
inline constexpr int kGdpC             = 16896;
inline constexpr int kGdpConvStateLen  = 3;
inline constexpr size_t kMacroXBytes8  =
    static_cast<size_t>(kWavefrontM) * static_cast<size_t>(kFlatDim) * sizeof(float); // 294,912 B
inline constexpr size_t kWyShadowBytesPerSlot =
    static_cast<size_t>(kNumGdpLayers) * static_cast<size_t>(kGdpHV) *
        static_cast<size_t>(kGdpDv) * static_cast<size_t>(kGdpDk) * sizeof(float) +
    static_cast<size_t>(kNumGdpLayers) * static_cast<size_t>(kGdpC) *
        static_cast<size_t>(kGdpConvStateLen) * sizeof(float); // 31,653,888 B

// Strictly lower-triangular 8x8 causal mask over canonical positions [pos_f+0 .. pos_f+7]:
// row i (bits [8*i .. 8*i+7]) attends to positions {0..i}.
// Exact hex: row0=0x01, row1=0x03, row2=0x07, row3=0x0F, row4=0x1F, row5=0x3F, row6=0x7F, row7=0xFF.
inline constexpr uint64_t kCausalPosMaskU64 = 0xFF7F3F1F0F070301ULL;

static_assert(kWavefrontM == 8, "FastLoop steady-state wavefront must be M=8");
static_assert(kWavefrontM <= kW111MaxDecodeM, "M=8 must fit inside W111-A M<=16 Split-K");
static_assert(kWavefrontM <= kMaxWyShadowM, "M=8 must fit inside GDP WY-Shadow max M=17");
static_assert(kMacroXBytes8 == 294912ULL, "8 * 9216 * 4 B = 294,912 B");

// ============================================================================
// Enums & Row / Causal Mask Descriptors
// ============================================================================

enum class WavefrontPhase : uint8_t {
    kColdRefill = 0, // M=4 r=1 pass fills initial front window (no r=2 ready yet)
    kWavefrontM8,    // Steady-state mixed-depth M=8: rows [0..3]=r=2, rows [4..7]=r=1
    kDrainRefill,    // Post-rollback M=4 r=1 refill starting at pos_f + a with t_corr
};

enum class RowRole : uint8_t {
    kInactive = 0,
    kFrontR2,  // Depth r=2, bank_p2 reentry, read-only KV & READ_ONLY_GHOST GDP
    kBackR1,   // Depth r=1, stem blocks 0..1, writes KV & speculative GDP delta
};

enum class GdpRowMode : uint8_t {
    kNone = 0,
    kReadOnlyGhost,       // r=2: reads S_committed + DeltaLog[0..r], ZERO HBM state mutation
    kDeltaLogSpeculative, // r=1: appends delta row into DeltaLog / S_shadow, S_committed immutable
};

enum class RollbackBackend : uint8_t {
    kDeltaLog = 0,
    kWyShadow = 1,
};

struct WavefrontRowDesc {
    int        row_idx      = 0;
    RowRole    role         = RowRole::kInactive;
    int        depth_r      = 0; // 1 or 2
    int64_t    abs_pos      = 0;
    int32_t    token_id     = -1;
    bool       run_stem     = false; // blocks 0..1
    bool       uses_rtr_ro  = false; // bank_p2 reentry + read-only KV/GDP
    bool       kv_write     = false;
    bool       lm_head_emit = false;
    int        visible_kv_len = 0;   // canonical KV prefix length [0 .. abs_pos + 1)
    uint8_t    causal_pos_mask = 0;  // bits 0..7 over [pos_f .. pos_f + 7]
    uint8_t    new_kv_mask     = 0;  // bits 0..7 over intra-batch KV-writing rows [4..7]
    GdpRowMode gdp_mode     = GdpRowMode::kNone;
    int        gdp_delta_slot = -1;  // [0..3] read-only replay or [4..7] speculative write
};

struct WavefrontStepPlan {
    WavefrontPhase phase = WavefrontPhase::kColdRefill;
    int            active_m = 0;        // 4 in refill, 8 in steady-state
    int64_t        pos_front_base = 0;  // canonical position of row 0
    int64_t        pos_back_base  = 0;  // canonical position of row 4 (steady-state only)
    int            stem_row_begin = 0;  // 0 in refill, 4 in steady-state
    int            stem_row_count = 0;  // 4
    int            span_k_micro_r1 = 3; // V4 3x2: r=1 runs k_micro=3
    int            span_k_micro_r2 = 1; // V4 3x2: r=2 runs 1 macro pass
    bool           use_w111_m16_splitk = true;
    uint64_t       causal_pos_mask_u64 = 0ULL;
    std::array<WavefrontRowDesc, kWavefrontM> rows{};

    [[nodiscard]] constexpr uint8_t causal_mask_row(int r) const noexcept {
        if (r < 0 || r >= active_m) return 0u;
        return static_cast<uint8_t>((causal_pos_mask_u64 >> (r * 8)) & 0xFFu);
    }
    [[nodiscard]] constexpr bool can_attend_pos(int query_row, int key_row) const noexcept {
        if (query_row < 0 || query_row >= active_m || key_row < 0 || key_row >= active_m) return false;
        return ((causal_mask_row(query_row) >> key_row) & 1u) != 0u;
    }
    [[nodiscard]] constexpr bool r2_blind_to_back_r1() const noexcept {
        if (phase != WavefrontPhase::kWavefrontM8) return true;
        for (int r = 0; r < kFrontRows; ++r) {
            if ((rows[static_cast<size_t>(r)].causal_pos_mask & 0xF0u) != 0u) return false;
            if (rows[static_cast<size_t>(r)].new_kv_mask != 0u) return false;
            if (rows[static_cast<size_t>(r)].kv_write) return false;
        }
        return true;
    }
};

// Pure helper returning intra-batch new-KV visibility bitmask for row r in M=8 steady state.
// Rows [0..3] never write KV and never attend to rows [4..7] (mask = 0x00).
// Row 4..7 attend to KV_cache[0..pos_f+3] plus newly written rows [4..r].
[[nodiscard]] inline constexpr uint8_t wavefront_new_kv_mask_row(int r) noexcept {
    if (r < kFrontRows || r >= kWavefrontM) return 0u;
    const int k = r - kFrontRows + 1; // 1..4
    return static_cast<uint8_t>(((1u << k) - 1u) << kFrontRows);
}

// ============================================================================
// +0 B Permanent VRAM Budget Proof
// ============================================================================

struct WavefrontVramProofInput {
    int    v4_macro_scratch_rows = 0;
    size_t v4_macro_x_entry_bytes = 0;
    size_t v4_macro_s_cur_bytes   = 0;
    int    w111_splitk_max_m      = 0;
    bool   wy_shadow_enabled      = false;
    int    wy_shadow_slots        = 0;
    int    wy_shadow_max_m        = 0;
    bool   deltalog_enabled       = false;
    int    deltalog_max_drafts    = 0;
    int    gdp_ring_slots         = 0;
    bool   kv_ro_for_r2           = false;
};

struct WavefrontVramProof {
    bool   eligible                = false;
    size_t extra_permanent_bytes   = 0; // strictly 0 when eligible
    size_t reused_macro_x_bytes    = 0;
    size_t reused_macro_s_bytes    = 0;
    size_t reused_gdp_state_bytes  = 0;
    const char* reject_reason      = "none";
};

[[nodiscard]] inline constexpr WavefrontVramProof verify_zero_extra_vram_budget(
    const WavefrontVramProofInput& in) noexcept {
    WavefrontVramProof p{};
    if (!in.kv_ro_for_r2) {
        p.reject_reason = "r2_must_be_kv_readonly";
        return p;
    }
    if (in.v4_macro_scratch_rows < kWavefrontM) {
        p.reject_reason = "macro_scratch_rows_lt_8";
        return p;
    }
    if (in.v4_macro_x_entry_bytes < kMacroXBytes8 || in.v4_macro_s_cur_bytes < kMacroXBytes8) {
        p.reject_reason = "macro_snapshot_bytes_lt_294912";
        return p;
    }
    if (in.w111_splitk_max_m < kWavefrontM) {
        p.reject_reason = "w111_splitk_max_m_lt_8";
        return p;
    }
    const bool wy_ok = in.wy_shadow_enabled &&
                       in.wy_shadow_slots >= kWyShadowSlots &&
                       in.wy_shadow_max_m >= kWavefrontM;
    const bool dl_ok = in.deltalog_enabled &&
                       (in.deltalog_max_drafts >= kWavefrontM || in.gdp_ring_slots >= (kWavefrontM + 1));
    if (!wy_ok && !dl_ok) {
        p.reject_reason = "gdp_snapshot_capacity_insufficient";
        return p;
    }
    p.eligible = true;
    p.extra_permanent_bytes = 0ULL;
    p.reused_macro_x_bytes = kMacroXBytes8;
    p.reused_macro_s_bytes = kMacroXBytes8;
    p.reused_gdp_state_bytes = wy_ok ? (static_cast<size_t>(kWyShadowSlots) * kWyShadowBytesPerSlot) : 0ULL;
    p.reject_reason = "none";
    return p;
}

// ============================================================================
// Exact GDP-H3 DeltaLog / WY-Shadow Snapshot & Rollback State Machine
// ============================================================================

struct GdpCommitAction {
    RollbackBackend backend = RollbackBackend::kDeltaLog;
    int  commit_rows        = 0;     // a in [1..4] on steady-state finish, [1..4] on refill
    int  discard_rows       = 0;     // rows whose deltas / shadow writes are thrown away
    bool swap_wy_slots      = false; // true iff WY-Shadow advances S_committed <- S_shadow_prefix
    bool full_promote       = false; // true iff a == 4 && tok_b[0] accepted (S_after_front -> S_committed)
    int  old_committed_slot = 0;
    int  new_committed_slot = 0;
    int64_t new_committed_pos = 0;
    int  new_kv_len         = 0;
    bool s_committed_mutated_during_r2 = false; // invariant: always false
};

struct WavefrontGdpRollbackState {
    RollbackBackend backend = RollbackBackend::kDeltaLog;
    int     committed_slot  = 0;   // 0 or 1 for WY-Shadow; ring head for DeltaLog
    int64_t committed_pos   = 0;   // canonical committed token count
    int64_t kv_len          = 0;   // canonical KV cache cursor
    int     pending_deltas  = 0;   // 0..8 speculative rows staged above S_committed
    int     wy_slots        = kWyShadowSlots;
    bool    s_committed_ro_in_r2 = true;

    // CPU-side exact shadow mirror (optional scalar digest for unit-test oracle verification)
    uint64_t committed_digest = 0x9E3779B97F4A7C15ULL;
    std::array<uint64_t, kWavefrontM> staged_digests{};

    static constexpr uint64_t mix_delta(uint64_t state, int32_t tok, int64_t pos) noexcept {
        uint64_t x = state ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0xBF58476D1CE4E5B9ULL)
                           ^ (static_cast<uint64_t>(pos) * 0x94D049BB133111EBULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    // Record r=1 forward delta rows onto the shadow/DeltaLog timeline (never mutates committed_digest).
    void record_r1_deltas(int base_slot, int count, const int32_t* tokens, int64_t base_pos) noexcept {
        uint64_t cur = (base_slot == 0) ? committed_digest : staged_digests[static_cast<size_t>(base_slot - 1)];
        for (int i = 0; i < count; ++i) {
            const int s = base_slot + i;
            if (s < 0 || s >= kWavefrontM) break;
            cur = mix_delta(cur, tokens[i], base_pos + i);
            staged_digests[static_cast<size_t>(s)] = cur;
        }
        pending_deltas = std::max(pending_deltas, base_slot + count);
    }

    // Apply exact commit/rollback for prefix length `a` out of `staged_total` (4 in refill, 8 in M=8).
    // On full promote (a == 4, promote_back == true):
    //   - S_committed advances to prefix 4 (tok_f[0..3])
    //   - Back window deltas [4..7] shift down cleanly to [0..3] (now pending_deltas = 4!)
    // On partial rollback (promote_back == false):
    //   - S_committed advances to prefix a in [1..4]
    //   - All remaining speculative deltas [a..staged_total) are discarded (pending_deltas = 0)
    //   - KV cursor rewinds to pos_front_base + a
    GdpCommitAction commit_prefix(int a, int staged_total, bool promote_back) noexcept {
        GdpCommitAction act{};
        act.backend = backend;
        act.old_committed_slot = committed_slot;
        const int clamped_a = std::clamp(a, 0, std::min(staged_total, kWavefrontM));
        act.commit_rows = clamped_a;
        act.discard_rows = promote_back ? 0 : std::max(0, staged_total - clamped_a);
        act.full_promote = promote_back && (clamped_a == kFrontRows) && (staged_total == kWavefrontM);
        act.s_committed_mutated_during_r2 = !s_committed_ro_in_r2;

        if (clamped_a > 0) {
            committed_digest = staged_digests[static_cast<size_t>(clamped_a - 1)];
            committed_pos += clamped_a;
            if (backend == RollbackBackend::kWyShadow && wy_slots > 1) {
                committed_slot ^= 1; // O(1) ping-pong swap S_committed <-> S_shadow
                act.swap_wy_slots = true;
            }
        }
        act.new_committed_slot = committed_slot;
        act.new_committed_pos = committed_pos;

        if (act.full_promote) {
            // Shift back-window deltas [4..7] -> [0..3]; KV keeps all 8 positions (next refill appends at +8).
            for (int i = 0; i < kBackRows; ++i) {
                staged_digests[static_cast<size_t>(i)] = staged_digests[static_cast<size_t>(kFrontRows + i)];
            }
            pending_deltas = kBackRows;
            kv_len = committed_pos + kBackRows;
        } else {
            // Discard tail deltas and rewind KV cursor to exact committed_pos.
            pending_deltas = 0;
            kv_len = committed_pos;
        }
        act.new_kv_len = static_cast<int>(kv_len);
        return act;
    }
};

// ============================================================================
// Stateless Deterministic Philox-4x32-10 RNG (Zero Cross-Row Correlation)
// ============================================================================

inline constexpr std::array<uint32_t, 4> philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return {c0, c1, c2, c3};
}

// Open-interval uniform u in (2^-53, 1 - 2^-53) keyed strictly by (seed, abs_pos, vocab_id).
[[nodiscard]] inline double uniform_open_f64(uint64_t seed, int64_t abs_pos, int32_t vocab_id) noexcept {
    const auto r = philox4x32_10(
        static_cast<uint32_t>(abs_pos),
        static_cast<uint32_t>(static_cast<uint64_t>(abs_pos) >> 32),
        static_cast<uint32_t>(vocab_id),
        0x464C4F4Fu, // "FLOO"
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32));
    // 53-bit mantissa in [1, 2^53 - 1] divided by 2^53.
    const uint64_t u53 = ((static_cast<uint64_t>(r[0]) << 21) ^ static_cast<uint64_t>(r[1])) & ((1ULL << 53) - 1ULL);
    const uint64_t safe = (u53 == 0ULL) ? 1ULL : u53;
    return static_cast<double>(safe) * (1.0 / 9007199254740992.0);
}

[[nodiscard]] inline double gumbel_noise_f64(uint64_t seed, int64_t abs_pos, int32_t vocab_id) noexcept {
    const double u = uniform_open_f64(seed, abs_pos, vocab_id);
    return -std::log(-std::log(u));
}

// ============================================================================
// Exact TVD=0 Sampling Filter & Coupling Verifiers (T=0, T>0, top-k/top-p/min-p)
// ============================================================================

struct SamplingConfig {
    float   temperature = 0.0f; // 0.0 => exact greedy with lowest-id tie-break
    int     top_k       = 0;    // 0 => disabled
    float   top_p       = 1.0f; // 1.0 => disabled
    float   min_p       = 0.0f; // 0.0 => disabled
    int32_t banned_tok  = -1;
    int32_t banned_tok2 = -1;
};

struct CouplingVerifyResult {
    bool    accepted       = false;
    int32_t emitted_token  = -1;   // draft_tok if accepted, else authoritative correction token
    double  target_prob_d  = 0.0;  // p(draft_tok) under exact filtered target
    double  draft_prob_d   = 0.0;  // q(draft_tok) (rejection coupling only)
    double  accept_prob    = 0.0;  // exact coupling acceptance probability
};

// Computes exact normalized filtered probabilities p[0..V-1] in double precision.
// Order matches standard MegaSlot sampling: banned -> T -> softmax -> min_p -> top_k -> top_p -> renorm.
inline void filter_logits_to_probs_exact(
    const float* logits,
    int V,
    const SamplingConfig& cfg,
    std::vector<double>& out_probs) {
    out_probs.assign(static_cast<size_t>(std::max(0, V)), 0.0);
    if (!logits || V <= 0) return;

    if (cfg.temperature <= 0.0f) {
        int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < V; ++v) {
            if (v == cfg.banned_tok || v == cfg.banned_tok2) continue;
            const float val = logits[v];
            if (!std::isfinite(val)) continue;
            if (best_id < 0 || val > best_val) {
                best_val = val;
                best_id = v;
            }
        }
        if (best_id >= 0) out_probs[static_cast<size_t>(best_id)] = 1.0;
        return;
    }

    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    double max_z = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < V; ++v) {
        if (v == cfg.banned_tok || v == cfg.banned_tok2) continue;
        const float lv = logits[v];
        if (!std::isfinite(lv)) continue;
        const double z = static_cast<double>(lv) * inv_t;
        if (z > max_z) max_z = z;
    }
    if (!std::isfinite(max_z)) return;

    double sum_e = 0.0;
    double max_p_raw = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        if (v == cfg.banned_tok || v == cfg.banned_tok2) continue;
        const float lv = logits[v];
        if (!std::isfinite(lv)) continue;
        const double e = std::exp(static_cast<double>(lv) * inv_t - max_z);
        out_probs[static_cast<size_t>(v)] = e;
        sum_e += e;
        if (e > max_p_raw) max_p_raw = e;
    }
    if (sum_e <= 0.0) return;

    const double inv_sum = 1.0 / sum_e;
    const double p_max = max_p_raw * inv_sum;
    const double min_p_cut = (cfg.min_p > 0.0f) ? (static_cast<double>(cfg.min_p) * p_max) : 0.0;

    std::vector<int32_t> idx;
    idx.reserve(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
        double p = out_probs[static_cast<size_t>(v)] * inv_sum;
        if (p < min_p_cut) p = 0.0;
        out_probs[static_cast<size_t>(v)] = p;
        if (p > 0.0) idx.push_back(v);
    }
    if (idx.empty()) return;

    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const double pa = out_probs[static_cast<size_t>(a)];
        const double pb = out_probs[static_cast<size_t>(b)];
        if (pa != pb) return pa > pb;
        return a < b; // deterministic lowest-id tie-break
    });

    size_t keep = idx.size();
    if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < keep) {
        keep = static_cast<size_t>(cfg.top_k);
    }
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        size_t p_keep = 0;
        while (p_keep < keep) {
            cum += out_probs[static_cast<size_t>(idx[p_keep])];
            ++p_keep;
            if (cum >= static_cast<double>(cfg.top_p)) break;
        }
        keep = std::max<size_t>(1u, p_keep);
    }

    for (size_t i = keep; i < idx.size(); ++i) {
        out_probs[static_cast<size_t>(idx[i])] = 0.0;
    }
    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += out_probs[static_cast<size_t>(idx[i])];
    if (renorm <= 0.0) return;
    const double inv_r = 1.0 / renorm;
    for (size_t i = 0; i < keep; ++i) out_probs[static_cast<size_t>(idx[i])] *= inv_r;
}

// Greedy T=0 exact verifier (lowest-id tie-break).
[[nodiscard]] inline CouplingVerifyResult verify_greedy_tvd0(
    const float* target_logits,
    int V,
    int32_t draft_tok,
    const SamplingConfig& cfg = {}) noexcept {
    CouplingVerifyResult r{};
    if (!target_logits || V <= 0) return r;
    int32_t best_id = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t v = 0; v < V; ++v) {
        if (v == cfg.banned_tok || v == cfg.banned_tok2) continue;
        const float val = target_logits[v];
        if (!std::isfinite(val)) continue;
        if (best_id < 0 || val > best_val) {
            best_val = val;
            best_id = v;
        }
    }
    r.emitted_token = best_id;
    r.accepted = (best_id >= 0 && draft_tok == best_id);
    r.target_prob_d = (draft_tok == best_id) ? 1.0 : 0.0;
    r.accept_prob = r.target_prob_d;
    return r;
}

// Exact Gumbel-Max sample from filtered target probability vector p (provably TVD=0!).
[[nodiscard]] inline int32_t sample_gumbel_max_from_probs(
    const double* target_probs,
    int V,
    uint64_t seed,
    int64_t abs_pos) noexcept {
    int32_t best_id = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < V; ++v) {
        const double p = target_probs[v];
        if (p <= 0.0) continue;
        const double s = std::log(p) + gumbel_noise_f64(seed, abs_pos, v);
        if (best_id < 0 || s > best_score) {
            best_score = s;
            best_id = v;
        }
    }
    return best_id;
}

// Exact TVD=0 Gumbel-Max coupling verifier (T=0 or T>0 / top-k / top-p / min-p).
// Crucially requires ZERO carried draft logit vector q: both r=1/MTP draft and r=2
// verify derive independent-per-vocab Gumbel noise from Philox(seed, abs_pos, v).
// Regardless of how q was formed, emitted_token is ALWAYS distributed EXACTLY as p!
[[nodiscard]] inline CouplingVerifyResult verify_gumbel_max_tvd0(
    const float* target_logits,
    int V,
    int32_t draft_tok,
    const SamplingConfig& cfg,
    uint64_t seed,
    int64_t abs_pos,
    std::vector<double>& scratch_probs) {
    if (cfg.temperature <= 0.0f) {
        return verify_greedy_tvd0(target_logits, V, draft_tok, cfg);
    }
    filter_logits_to_probs_exact(target_logits, V, cfg, scratch_probs);
    const int32_t y = sample_gumbel_max_from_probs(scratch_probs.data(), V, seed, abs_pos);
    CouplingVerifyResult r{};
    r.emitted_token = y;
    r.accepted = (y >= 0 && draft_tok == y);
    r.target_prob_d = (draft_tok >= 0 && draft_tok < V) ? scratch_probs[static_cast<size_t>(draft_tok)] : 0.0;
    r.accept_prob = r.target_prob_d;
    return r;
}

// Exact TVD=0 Maximal Rejection-Sampling Coupling (Leviathan / SpecInfer):
// P(accept) = sum_v min(p_v, q_v) = 1 - TV(p, q).
// On reject, draws emitted_token from exact residual r(v) = max(0, p_v - q_v) / Z.
// Handles q(draft_tok) == 0 (reject w.p. 1, draw from p) and p == q (accept w.p. 1).
[[nodiscard]] inline CouplingVerifyResult verify_rejection_coupling_tvd0(
    const float* target_logits,
    const double* draft_probs,
    int V,
    int32_t draft_tok,
    const SamplingConfig& cfg,
    uint64_t seed,
    int64_t abs_pos,
    std::vector<double>& scratch_probs) {
    if (cfg.temperature <= 0.0f) {
        return verify_greedy_tvd0(target_logits, V, draft_tok, cfg);
    }
    filter_logits_to_probs_exact(target_logits, V, cfg, scratch_probs);
    CouplingVerifyResult r{};
    const double p_d = (draft_tok >= 0 && draft_tok < V) ? scratch_probs[static_cast<size_t>(draft_tok)] : 0.0;
    const double q_d = (draft_probs && draft_tok >= 0 && draft_tok < V) ? std::max(0.0, draft_probs[draft_tok]) : 0.0;
    r.target_prob_d = p_d;
    r.draft_prob_d = q_d;
    if (q_d <= 0.0) {
        // Draft had zero support under q -> reject w.p. 1 and sample directly from target p.
        r.accepted = false;
        r.accept_prob = 0.0;
        r.emitted_token = sample_gumbel_max_from_probs(scratch_probs.data(), V, seed ^ 0xA5A5A5A5ULL, abs_pos);
        return r;
    }
    const double acc_prob = std::min(1.0, p_d / q_d);
    r.accept_prob = acc_prob;
    const double u_acc = uniform_open_f64(seed, abs_pos, -1);
    if (u_acc <= acc_prob) {
        r.accepted = true;
        r.emitted_token = draft_tok;
        return r;
    }
    // Residual distribution (p - q)_+ / Z (exact TVD=0!).
    double z = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        const double qv = draft_probs ? std::max(0.0, draft_probs[v]) : 0.0;
        const double d = std::max(0.0, scratch_probs[static_cast<size_t>(v)] - qv);
        scratch_probs[static_cast<size_t>(v)] = d;
        z += d;
    }
    if (z <= 0.0) {
        // Numerical guard when p == q everywhere.
        r.accepted = true;
        r.emitted_token = draft_tok;
        return r;
    }
    const double u_res = uniform_open_f64(seed ^ 0x5A5A5A5AULL, abs_pos, -2) * z;
    double cum = 0.0;
    int32_t picked = -1;
    for (int32_t v = 0; v < V; ++v) {
        const double d = scratch_probs[static_cast<size_t>(v)];
        if (d <= 0.0) continue;
        cum += d;
        picked = v;
        if (cum >= u_res) break;
    }
    r.accepted = false;
    r.emitted_token = picked;
    return r;
}

// ============================================================================
// MoE Expert Deduplication Accounting (M=8 union vs two separate M=4 passes)
// ============================================================================

struct MoeExpertDedupStats {
    int unique_r2 = 0;
    int unique_r1 = 0;
    int sum_separate = 0; // unique_r2 + unique_r1
    int unique_union = 0; // unique across all 8 rows
    int dedup_saved = 0;  // sum_separate - unique_union
    double uniform_expected_separate = 0.0;
    double uniform_expected_union = 0.0;
};

[[nodiscard]] inline MoeExpertDedupStats compute_moe_expert_dedup(
    const int32_t* topk_ids_8xK, int K, int E) {
    MoeExpertDedupStats s{};
    if (!topk_ids_8xK || K <= 0 || E <= 0) return s;
    std::vector<uint8_t> seen_r2(static_cast<size_t>(E), 0u);
    std::vector<uint8_t> seen_r1(static_cast<size_t>(E), 0u);
    for (int r = 0; r < kFrontRows; ++r) {
        for (int k = 0; k < K; ++k) {
            const int32_t e = topk_ids_8xK[r * K + k];
            if (e >= 0 && e < E) seen_r2[static_cast<size_t>(e)] = 1u;
        }
    }
    for (int r = kFrontRows; r < kWavefrontM; ++r) {
        for (int k = 0; k < K; ++k) {
            const int32_t e = topk_ids_8xK[r * K + k];
            if (e >= 0 && e < E) seen_r1[static_cast<size_t>(e)] = 1u;
        }
    }
    for (int e = 0; e < E; ++e) {
        const bool a = seen_r2[static_cast<size_t>(e)] != 0u;
        const bool b = seen_r1[static_cast<size_t>(e)] != 0u;
        s.unique_r2 += a ? 1 : 0;
        s.unique_r1 += b ? 1 : 0;
        s.unique_union += (a || b) ? 1 : 0;
    }
    s.sum_separate = s.unique_r2 + s.unique_r1;
    s.dedup_saved = s.sum_separate - s.unique_union;
    const double p_miss_row = std::max(0.0, 1.0 - static_cast<double>(K) / static_cast<double>(E));
    s.uniform_expected_separate = 2.0 * static_cast<double>(E) * (1.0 - std::pow(p_miss_row, 4.0));
    s.uniform_expected_union = static_cast<double>(E) * (1.0 - std::pow(p_miss_row, 8.0));
    return s;
}

// ============================================================================
// Stateful FastLoop Mixed-Depth M=8 Wavefront Planner
// ============================================================================

struct WavefrontRoundOutcome {
    WavefrontPhase completed_phase = WavefrontPhase::kColdRefill;
    WavefrontPhase next_phase      = WavefrontPhase::kWavefrontM8;
    int            committed_count = 0;  // 0 on refill->promote, 1..4 on steady-state r=2 verify
    int            first_reject_idx = -1; // -1 iff all 4 checks accepted (full promote!)
    int32_t        correction_tok  = -1; // valid when first_reject_idx >= 0
    bool           full_promote    = false;
    bool           rolled_back     = false;
    std::array<int32_t, kFrontRows> committed_tokens{{-1, -1, -1, -1}};
    GdpCommitAction gdp_action{};
};

struct WavefrontStats {
    uint64_t rounds_total     = 0;
    uint64_t rounds_m8        = 0;
    uint64_t rounds_refill    = 0;
    uint64_t full_promotes    = 0;
    uint64_t rollbacks        = 0;
    uint64_t tokens_committed = 0;
    uint64_t saved_trunk_launches = 0; // +1 per steady-state M=8 round (1x vs 2x M=4)
};

class FastLoopWavefrontPlanner {
public:
    explicit FastLoopWavefrontPlanner(
        RollbackBackend backend = RollbackBackend::kDeltaLog,
        int64_t initial_pos = 0,
        int span_k_micro_r1 = 3) noexcept
        : span_k_micro_r1_(std::max(1, span_k_micro_r1)) {
        reset(backend, initial_pos);
    }

    void reset(RollbackBackend backend, int64_t initial_pos) noexcept {
        phase_ = WavefrontPhase::kColdRefill;
        pos_front_ = initial_pos;
        front_toks_ = {-1, -1, -1, -1};
        back_toks_ = {-1, -1, -1, -1};
        gdp_ = WavefrontGdpRollbackState{};
        gdp_.backend = backend;
        gdp_.committed_pos = initial_pos;
        gdp_.kv_len = initial_pos;
        stats_ = WavefrontStats{};
    }

    [[nodiscard]] WavefrontPhase phase() const noexcept { return phase_; }
    [[nodiscard]] int64_t pos_front() const noexcept { return pos_front_; }
    [[nodiscard]] const WavefrontGdpRollbackState& gdp_state() const noexcept { return gdp_; }
    [[nodiscard]] const WavefrontStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const std::array<int32_t, kFrontRows>& front_tokens() const noexcept { return front_toks_; }

    // Builds the exact M=4 refill or M=8 mixed-depth execution plan for the upcoming trunk launch.
    //   - In kColdRefill / kDrainRefill: `tok_r1_4` holds [pending_tok, mtp_d1, mtp_d2, mtp_d3].
    //   - In kWavefrontM8: `tok_r1_4` holds speculative back window [tok_b0, mtp_b1, mtp_b2, mtp_b3]
    //     starting at pos_front_ + 4, while rows [0..3] automatically reuse `front_toks_`.
    [[nodiscard]] WavefrontStepPlan begin_round(const std::array<int32_t, kBackRows>& tok_r1_4) noexcept {
        WavefrontStepPlan plan{};
        plan.phase = phase_;
        plan.pos_front_base = pos_front_;
        plan.pos_back_base = pos_front_ + kFrontRows;
        plan.span_k_micro_r1 = span_k_micro_r1_;
        plan.span_k_micro_r2 = 1;
        plan.use_w111_m16_splitk = true;

        if (phase_ == WavefrontPhase::kColdRefill || phase_ == WavefrontPhase::kDrainRefill) {
            front_toks_ = tok_r1_4;
            plan.active_m = kRefillM;
            plan.stem_row_begin = 0;
            plan.stem_row_count = kRefillM;
            plan.causal_pos_mask_u64 = 0x000000000F070301ULL;
            for (int r = 0; r < kRefillM; ++r) {
                auto& rd = plan.rows[static_cast<size_t>(r)];
                rd.row_idx = r;
                rd.role = RowRole::kBackR1;
                rd.depth_r = 1;
                rd.abs_pos = pos_front_ + r;
                rd.token_id = tok_r1_4[static_cast<size_t>(r)];
                rd.run_stem = true;
                rd.uses_rtr_ro = false;
                rd.kv_write = true;
                rd.lm_head_emit = (r == kRefillM - 1);
                rd.visible_kv_len = static_cast<int>(pos_front_ + r + 1);
                rd.causal_pos_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
                rd.new_kv_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
                rd.gdp_mode = GdpRowMode::kDeltaLogSpeculative;
                rd.gdp_delta_slot = r;
            }
            return plan;
        }

        // Steady-state mixed-depth M=8 wavefront.
        back_toks_ = tok_r1_4;
        plan.active_m = kWavefrontM;
        plan.stem_row_begin = kFrontRows;
        plan.stem_row_count = kBackRows;
        plan.causal_pos_mask_u64 = kCausalPosMaskU64;
        for (int r = 0; r < kFrontRows; ++r) {
            auto& rd = plan.rows[static_cast<size_t>(r)];
            rd.row_idx = r;
            rd.role = RowRole::kFrontR2;
            rd.depth_r = 2;
            rd.abs_pos = pos_front_ + r;
            rd.token_id = front_toks_[static_cast<size_t>(r)];
            rd.run_stem = false;       // overwritten by bank_p2 reentry from r=1 (x_entry, s_cur)
            rd.uses_rtr_ro = true;     // read-only KV + READ_ONLY_GHOST GDP
            rd.kv_write = false;
            rd.lm_head_emit = true;    // authoritative p_r2[0..3] verifying front[1..3] & back[0]
            rd.visible_kv_len = static_cast<int>(pos_front_ + r + 1);
            rd.causal_pos_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
            rd.new_kv_mask = 0u;
            rd.gdp_mode = GdpRowMode::kReadOnlyGhost;
            rd.gdp_delta_slot = r;
        }
        for (int i = 0; i < kBackRows; ++i) {
            const int r = kFrontRows + i;
            auto& rd = plan.rows[static_cast<size_t>(r)];
            rd.row_idx = r;
            rd.role = RowRole::kBackR1;
            rd.depth_r = 1;
            rd.abs_pos = pos_front_ + r;
            rd.token_id = back_toks_[static_cast<size_t>(i)];
            rd.run_stem = true;        // runs stem blocks 0..1 on back rows [4..7]
            rd.uses_rtr_ro = false;
            rd.kv_write = true;
            rd.lm_head_emit = (i == kBackRows - 1); // seeds next round's speculative tok_b[0]
            rd.visible_kv_len = static_cast<int>(pos_front_ + r + 1);
            rd.causal_pos_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
            rd.new_kv_mask = wavefront_new_kv_mask_row(r);
            rd.gdp_mode = GdpRowMode::kDeltaLogSpeculative;
            rd.gdp_delta_slot = r;
        }
        return plan;
    }

    // Completes a refill round: records r=1 deltas [0..3] and enters kWavefrontM8.
    WavefrontRoundOutcome finish_refill_round() noexcept {
        WavefrontRoundOutcome out{};
        out.completed_phase = phase_;
        gdp_.record_r1_deltas(/*base_slot=*/0, kRefillM, front_toks_.data(), pos_front_);
        gdp_.kv_len = pos_front_ + kRefillM;
        phase_ = WavefrontPhase::kWavefrontM8;
        out.next_phase = phase_;
        ++stats_.rounds_total;
        ++stats_.rounds_refill;
        return out;
    }

    // Completes a steady-state M=8 round given the 4 exact TVD=0 verification results
    // from p_r2[0..3] against {front_toks_[1], front_toks_[2], front_toks_[3], back_toks_[0]}.
    WavefrontRoundOutcome finish_m8_round(
        const std::array<CouplingVerifyResult, kFrontRows>& ver_results) noexcept {
        WavefrontRoundOutcome out{};
        out.completed_phase = WavefrontPhase::kWavefrontM8;
        // Stage back-window r=1 speculative deltas [4..7] (never mutates S_committed).
        gdp_.record_r1_deltas(/*base_slot=*/kFrontRows, kBackRows, back_toks_.data(), pos_front_ + kFrontRows);

        int first_rej = -1;
        for (int d = 0; d < kFrontRows; ++d) {
            if (!ver_results[static_cast<size_t>(d)].accepted) {
                first_rej = d;
                break;
            }
        }
        out.first_reject_idx = first_rej;
        ++stats_.rounds_total;
        ++stats_.rounds_m8;
        ++stats_.saved_trunk_launches;

        if (first_rej < 0) {
            // ALL 4 verified -> full front commit (a = 4) and zero-copy promote back -> front!
            out.full_promote = true;
            out.committed_count = kFrontRows;
            out.committed_tokens = front_toks_;
            out.gdp_action = gdp_.commit_prefix(kFrontRows, kWavefrontM, /*promote_back=*/true);
            pos_front_ += kFrontRows;
            front_toks_ = back_toks_;
            phase_ = WavefrontPhase::kWavefrontM8;
            ++stats_.full_promotes;
        } else {
            // Exact rollback to prefix a = first_rej + 1 (tok_f[0..first_rej]), emit correction_tok!
            const int a = first_rej + 1;
            out.rolled_back = true;
            out.committed_count = a;
            out.correction_tok = ver_results[static_cast<size_t>(first_rej)].emitted_token;
            for (int i = 0; i < a; ++i) {
                out.committed_tokens[static_cast<size_t>(i)] = front_toks_[static_cast<size_t>(i)];
            }
            out.gdp_action = gdp_.commit_prefix(a, kWavefrontM, /*promote_back=*/false);
            pos_front_ += a;
            front_toks_ = {-1, -1, -1, -1};
            back_toks_ = {-1, -1, -1, -1};
            phase_ = WavefrontPhase::kDrainRefill;
            ++stats_.rollbacks;
        }
        out.next_phase = phase_;
        stats_.tokens_committed += static_cast<uint64_t>(out.committed_count);
        return out;
    }

private:
    int span_k_micro_r1_ = 3;
    WavefrontPhase phase_ = WavefrontPhase::kColdRefill;
    int64_t pos_front_ = 0;
    std::array<int32_t, kFrontRows> front_toks_{{-1, -1, -1, -1}};
    std::array<int32_t, kBackRows>  back_toks_{{-1, -1, -1, -1}};
    WavefrontGdpRollbackState gdp_{};
    WavefrontStats stats_{};
};

} // namespace hf::nemochonk::fastloop
