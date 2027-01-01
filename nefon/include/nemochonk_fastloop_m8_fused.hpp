#pragma once
// ============================================================================
// Wave-116 Track A: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 Wavefront
// FUSED DATA-PLANE control core (opt-in NEFON_V4_FASTLOOP_M8_FUSED, default 0).
//
// 100% host-only C++20 (zero CUDA/HIP runtime dependency) so it compiles inside
// nemochonk_engine.cu and in standalone ASan+UBSan CPU tests.
//
// What this header is (read this first):
//   W114-B wired the FastLoop planner as a READ-ONLY observer behind
//   NEFON_V4_FASTLOOP_M8. Wave-115a measured lookahead_hit_rate = 47.97 % (71/148)
//   on live silicon, so the data plane is worth building. This header is the
//   data-plane CONTROL CORE: everything about the fused M=8 round that can be
//   decided, proven and regression-tested without launching a kernel:
//     1. Per-row KERNEL-MODE CONTRACT: the exact per-row inputs a true 1x M=8
//        trunk pass needs inside the V4 kernels, and which of them already exist
//        in the c647693 kernels (code-verified, see PerRowSupport).
//     2. ROW-SPLIT GRAPH CHOREOGRAPHY: a bit-exact-by-construction variant that
//        executes the two depth regimes as uniform-depth M=4 row-range
//        sub-launches inside ONE captured graph (+ ONE M=8 LM head/argmax, ONE
//        commit), re-using only DEAD rows of the existing 8-row macro scratch
//        (+0 B VRAM). A CPU liveness simulation proves it hazard-free.
//     3. CUTOFF / COMMIT state machine: front checks 0..3 -> a in {1..4}; on
//        full promote (a == 4) the back window becomes the next front with its
//        speculative DeltaLog rows shifted [4..8) -> [0..4); on rollback the
//        back rows are discarded. Combined with the next round this reaches all
//        9/9 cutoffs a = 0..8 of the 2-slot WY/DeltaLog shadow (0-ULP replay).
//     4. TVD=0 Gumbel-Max coupled 8-row verification (T=0 greedy, T>0 sampled).
//     5. Data-plane eligibility gates + telemetry.
//
// Wave-117 Track B (this revision): the three per-row mechanisms are materialized (§6: dsa_write_mask
// via the store kernels' existing d_write_pos[m] < 0 sentinel — kernel-native since c647693; gdp_ghost_rows
// via the row-split dispatch of §2 — bit-exact by construction, 0 new kernel instantiations; k_micro_per_row
// via speed_row_mask), the emitter is wired (§8, kEmitterWired = true, emitter_mode "plan": on every
// eligible + runnable step the engine builds and validates the complete M=8 emit plan — per-row masks, GDP
// row-split dispatch, k_micro per row, row ranges, graph key — from live state), and §9 defines the
// /health + /api/stats telemetry (fastloop_m8_fused_v2). The M=8 graph has its own key type
// (FastLoopM8FusedGraphKey) so it can never alias an ordinary M=4 verify / macro_r2 graph cache entry.
//
// W119b: FUSED alone remains plan-only. EXEC enables the greedy eager split in forward_chunk.
// exec_* counters track actual outcomes separately from the W117 observer's predictions.
// ============================================================================

#include "nemochonk_fastloop_m8_wiring.hpp"
#include "nemochonk_fastloop_wavefront.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace hf::nemochonk::fastloop_m8_fused {

namespace fl = hf::nemochonk::fastloop;
namespace fm8 = hf::nemochonk::fastloop_m8_wiring;

inline constexpr const char* kSchemaVersion = "fastloop_m8_fused_v1";
inline constexpr int kM = fl::kWavefrontM;      // 8
inline constexpr int kFront = fl::kFrontRows;   // 4
inline constexpr int kBack = fl::kBackRows;     // 4

// ============================================================================
// 1. Per-row kernel-mode contract for a true 1x M=8 per-row-depth trunk pass
// ============================================================================

// Which per-row mechanism a 1x M=8 kernel needs, and whether c647693 has it.
//   kSpeedRowMask    : d_v4_speed_mask_[r] == 0 => row r skips micro-pass >= 2
//                      and restores its exact m=1 snapshot (EXISTS: the V4 pair
//                      kernels take a per-row mask, engine.cu ~46613/46937+).
//   kMacroRowMask    : d_v4_macro_row_mask_[r] == 0 => bank_p2 combine leaves
//                      the row untouched (EXISTS: launch_v4_macro_combine_fp24
//                      row_mask, adapter.cuh ~5822/6036/6147).
//   kDsaWriteMask    : r=2 rows must never store K/V / idx rows. The DSA store
//                      kernels have NO write_pos < 0 sentinel (MISSING).
//   kGdpGhostRows    : GDP fused H3 kernel selects READ_ONLY_GHOST as a template
//                      bool with different state pointers (d_pre_ssm vs ssm_cur,
//                      dl_rows_in vs dl_rows_out); a mixed M=8 pass needs a
//                      per-row boundary `ghost_rows` (MISSING).
//   kKMicroPerRow    : k_micro is a HOST loop (for micro_pass = 2..eff_k_micro),
//                      uniform for all M rows (MISSING; covered by kSpeedRowMask
//                      for the "skip" direction only).
enum class PerRowSupport : uint32_t {
    kSpeedRowMask = 0,
    kMacroRowMask = 1,
    kDsaWriteMask = 2,
    kGdpGhostRows = 3,
    kKMicroPerRow = 4,
    kCount = 5,
};

[[nodiscard]] constexpr bool per_row_support_exists(PerRowSupport s) noexcept {
    return s == PerRowSupport::kSpeedRowMask || s == PerRowSupport::kMacroRowMask;
}

[[nodiscard]] constexpr const char* per_row_support_name(PerRowSupport s) noexcept {
    switch (s) {
        case PerRowSupport::kSpeedRowMask: return "speed_row_mask";
        case PerRowSupport::kMacroRowMask: return "macro_row_mask";
        case PerRowSupport::kDsaWriteMask: return "dsa_write_mask";
        case PerRowSupport::kGdpGhostRows: return "gdp_ghost_rows";
        case PerRowSupport::kKMicroPerRow: return "k_micro_per_row";
        default: return "unknown";
    }
}

// Bitmask of the per-row mechanisms that do NOT exist yet in the kernels.
[[nodiscard]] constexpr uint32_t per_row_support_missing_mask() noexcept {
    uint32_t m = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(PerRowSupport::kCount); ++i) {
        if (!per_row_support_exists(static_cast<PerRowSupport>(i))) m |= (1u << i);
    }
    return m;
}
static_assert(per_row_support_missing_mask() == 0x1Cu,
              "c647693: only speed_row_mask + macro_row_mask exist per-row");

struct PerRowKernelContract {
    uint8_t speed_mask      = 0;  // d_v4_speed_mask_[r]
    uint8_t macro_row_mask  = 0;  // d_v4_macro_row_mask_[r]
    uint8_t dsa_kv_write    = 0;  // 1 => this row stores its K/V + idx rows
    uint8_t gdp_ghost_row   = 0;  // 1 => advance S from the recorded DeltaLog row r
    uint8_t k_micro         = 1;
    uint8_t deltalog_row    = 0;  // row index inside d_gdp_deltalog_ (layer slice)
    uint8_t causal_pos_mask = 0;  // bits 0..7 over [pos_f .. pos_f + 7]
    uint8_t new_kv_mask     = 0;  // bits over intra-batch KV-writing rows [4..7]
    uint8_t depth_r         = 0;  // 2 (front) / 1 (back)
    uint8_t run_stem        = 0;  // blocks 0..1
    uint8_t lm_head_emit    = 0;
};

// Exact per-row table for the fused M=8 pass. `r1_k_micro` is the Pass-1
// (r=1) micro depth the back rows must reproduce bit-exactly.
[[nodiscard]] constexpr std::array<PerRowKernelContract, kM> build_per_row_kernel_contract(
    int r1_k_micro) noexcept {
    std::array<PerRowKernelContract, kM> t{};
    const uint8_t k1 = static_cast<uint8_t>(std::clamp(r1_k_micro, 1, 3));
    for (int r = 0; r < kM; ++r) {
        PerRowKernelContract c{};
        c.deltalog_row = static_cast<uint8_t>(r);
        c.causal_pos_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
        if (r < kFront) {
            // r=2: bank_p2 reentry, no stem, no micro-pass >= 2, no KV write,
            // GDP state advances from Pass-1's recorded DeltaLog row r.
            c.depth_r = 2;
            c.speed_mask = 0;
            c.macro_row_mask = 1;
            c.dsa_kv_write = 0;
            c.gdp_ghost_row = 1;
            c.k_micro = 1;
            c.run_stem = 0;
            c.lm_head_emit = 1;
            c.new_kv_mask = 0;
        } else {
            // r=1: stem + k_micro micro-passes, canonical KV + DeltaLog append.
            c.depth_r = 1;
            c.speed_mask = 1;
            c.macro_row_mask = 0;
            c.dsa_kv_write = 1;
            c.gdp_ghost_row = 0;
            c.k_micro = k1;
            c.run_stem = 1;
            c.lm_head_emit = 1;
            c.new_kv_mask = fl::wavefront_new_kv_mask_row(r);
        }
        t[static_cast<size_t>(r)] = c;
    }
    return t;
}

static_assert(build_per_row_kernel_contract(3)[0].gdp_ghost_row == 1 &&
              build_per_row_kernel_contract(3)[4].gdp_ghost_row == 0);
static_assert(build_per_row_kernel_contract(3)[4].k_micro == 3 &&
              build_per_row_kernel_contract(3)[0].k_micro == 1);
static_assert(build_per_row_kernel_contract(3)[7].new_kv_mask == 0xF0u);
static_assert(build_per_row_kernel_contract(2)[5].k_micro == 2);

// ============================================================================
// 2. Row-split fused graph choreography (0 new kernels, +0 B VRAM)
// ============================================================================

// 8-row scratch buffers owned by the V4 macro path (v4_macro_scratch_rows_ >= 8)
// plus the >= 8-row d_mixed_. Everything the choreography touches already exists.
enum class Buf : uint8_t {
    kStreamsHi = 0,
    kStreamsLo = 1,
    kXEntry = 2,
    kSCur = 3,
    kDMixed = 4,
    kCount = 5,
};

[[nodiscard]] constexpr const char* buf_name(Buf b) noexcept {
    switch (b) {
        case Buf::kStreamsHi: return "streams_hi";
        case Buf::kStreamsLo: return "streams_lo";
        case Buf::kXEntry: return "x_entry";
        case Buf::kSCur: return "s_cur";
        case Buf::kDMixed: return "mixed";
        default: return "?";
    }
}

// Logical content a scratch row can hold during the fused graph.
enum class Val : uint8_t {
    kDead = 0,       // never written / no longer needed
    kFrontSnap,      // Pass-1 snapshot (x_entry, s_cur) of the front rows
    kBackSnap,       // stem(back) snapshot of the back rows
    kBackStreams,    // stem(back) FP24 stream output (block-1 exit)
    kFrontStreams,   // bank_p2 reentry output for the front rows
    kFrontMix,       // front r=2 span exit hidden (LM head input)
    kBackMix,        // back r=1 span exit hidden (LM head input)
};

enum class SegKind : uint8_t {
    kCopyRows = 0,     // D2D row copy; source rows stay live (cudaMemcpyAsync, graph-capturable)
    kMoveRows,         // D2D row copy; source rows are DEAD afterwards (redundant copy)
    kStemBack,         // embed toks_b + blocks 0..1 at M=4 (r=1)
    kReentryFront,     // bank_p2 reentry at M=4 reading rows [4..8) of x_entry/s_cur
    kSpanFrontR2,      // blocks 2..39 at M=4, k_micro=1, dsa_read_only, GDP ghost
    kSpanBackR1,       // blocks 2..39 at M=4, k_micro=r1, KV write @ past_len+4, DeltaLog rows 4..7
    kLmHeadM8,         // ONE M=8 LM head + argmax / sampler over d_mixed[0..8)
    kHostCutoff,       // host: n_f from checks 0..3 -> a in {1..4}; commit(a)
    kPromoteShift,     // on a == 4: DeltaLog rows [4..8) -> [0..4); pre-state/m0 re-anchor
};

struct Segment {
    SegKind kind = SegKind::kCopyRows;
    const char* name = "";
    int M = 0;                 // kernel rows
    int row0_in = 0;           // first input row (buffer rows)
    int row0_out = 0;          // first output row
    int past_len_off = 0;      // added to past_len for KV positions
    int k_micro = 0;
    bool dsa_read_only = true;
    fl::GdpRowMode gdp_mode = fl::GdpRowMode::kNone;
    int deltalog_row_off = 0;  // DeltaLog row offset inside the layer slice
    Buf src = Buf::kDMixed;
    Buf dst = Buf::kDMixed;
};

// The ordered plan. Segment i must be ordered before i+1 on one stream.
[[nodiscard]] inline constexpr std::array<Segment, 13> build_row_split_segments(int r1_k_micro) noexcept {
    std::array<Segment, 13> s{};
    auto set = [](Segment& g, SegKind k, const char* n, int M, int rin, int rout, int plo, int km,
                  bool ro, fl::GdpRowMode gm, int dlo, Buf sb, Buf db) {
        g.kind = k; g.name = n; g.M = M; g.row0_in = rin; g.row0_out = rout; g.past_len_off = plo;
        g.k_micro = km; g.dsa_read_only = ro; g.gdp_mode = gm; g.deltalog_row_off = dlo; g.src = sb; g.dst = db;
    };
    // S0: save Pass-1's front snapshot x_entry/s_cur [0..4) -> [4..8) (rows 4..7 dead).
    set(s[0], SegKind::kCopyRows, "save_front_xentry", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kXEntry, Buf::kXEntry);
    set(s[1], SegKind::kCopyRows, "save_front_scur", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kSCur, Buf::kSCur);
    // S1: stem(back) at M=4 -> streams[0..4), x_entry[0..4), s_cur[0..4).
    set(s[2], SegKind::kStemBack, "stem_back_r1", 4, 0, 0, 4, r1_k_micro, false, fl::GdpRowMode::kDeltaLogSpeculative, 4, Buf::kStreamsHi, Buf::kStreamsHi);
    // S2: back streams [0..4) -> [4..8).
    set(s[3], SegKind::kMoveRows, "shift_back_streams_hi", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsHi, Buf::kStreamsHi);
    set(s[4], SegKind::kMoveRows, "shift_back_streams_lo", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsLo, Buf::kStreamsLo);
    // S3: front reentry reads the saved snapshot at [4..8), writes streams [0..4).
    set(s[5], SegKind::kReentryFront, "reentry_front_r2", 4, 4, 0, 0, 1, true, fl::GdpRowMode::kReadOnlyGhost, 0, Buf::kSCur, Buf::kStreamsHi);
    // S4: front r=2 span -> d_mixed[0..4). Reads Pass-1 DeltaLog rows 0..3 (ghost), 0 writes.
    set(s[6], SegKind::kSpanFrontR2, "span_front_r2", 4, 0, 0, 0, 1, true, fl::GdpRowMode::kReadOnlyGhost, 0, Buf::kStreamsHi, Buf::kDMixed);
    // S5: stash front LM-head input into dead x_entry rows [4..8) (3072 f32 <= 9216 f32 row).
    set(s[7], SegKind::kMoveRows, "stash_front_mixed", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kXEntry);
    // S6: restore back streams [4..8) -> [0..4).
    set(s[8], SegKind::kMoveRows, "restore_back_streams_hi", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsHi, Buf::kStreamsHi);
    set(s[9], SegKind::kMoveRows, "restore_back_streams_lo", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsLo, Buf::kStreamsLo);
    // S7: back r=1 span at past_len + 4, DeltaLog rows 4..7 -> d_mixed[0..4).
    set(s[10], SegKind::kSpanBackR1, "span_back_r1", 4, 0, 0, 4, r1_k_micro, false, fl::GdpRowMode::kDeltaLogSpeculative, 4, Buf::kStreamsHi, Buf::kDMixed);
    // S8/S9: assemble d_mixed[0..8) = [front r=2 ; back r=1].
    set(s[11], SegKind::kMoveRows, "assemble_back_mixed", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed);
    set(s[12], SegKind::kMoveRows, "assemble_front_mixed", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kXEntry, Buf::kDMixed);
    return s;
}
static_assert(build_row_split_segments(3).size() == 13);

// The LM-head / cutoff / promote segments follow the 13 device segments.
[[nodiscard]] inline constexpr std::array<Segment, 3> build_tail_segments() noexcept {
    std::array<Segment, 3> s{};
    s[0] = Segment{SegKind::kLmHeadM8, "lmhead_argmax_m8", 8, 0, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    s[1] = Segment{SegKind::kHostCutoff, "host_cutoff_commit", 8, 0, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    s[2] = Segment{SegKind::kPromoteShift, "promote_deltalog_shift", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    return s;
}

// Liveness simulation of the 8-row scratch during the 13 device segments.
// Proves: (i) no segment reads a dead row, (ii) no segment overwrites a row
// that is still live (write-after-write clobber), (iii) the final layout is
// exactly d_mixed[0..4) = front r=2, d_mixed[4..8) = back r=1, and the back
// stem snapshot (the next round's front snapshot) sits at x_entry/s_cur[0..4).
struct LivenessResult {
    bool ok = false;
    int failed_segment = -1;
    const char* reason = "";
    size_t max_live_rows = 0; // peak live rows over all buffers (<= 5 * 8 = 40 slots)
};

[[nodiscard]] constexpr LivenessResult simulate_row_split_liveness(int r1_k_micro) noexcept {
    constexpr int kB = static_cast<int>(Buf::kCount);
    std::array<std::array<Val, kM>, kB> v{}; // all kDead
    auto live = [&](Buf b, int r0, int n, Val val) {
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(b)][static_cast<size_t>(r0 + i)] = val;
    };
    auto dead = [&](Buf b, int r0, int n) { live(b, r0, n, Val::kDead); };
    auto expect = [&](Buf b, int r0, int n, Val val) {
        for (int i = 0; i < n; ++i) {
            if (v[static_cast<size_t>(b)][static_cast<size_t>(r0 + i)] != val) return false;
        }
        return true;
    };
    auto expect_dead = [&](Buf b, int r0, int n) { return expect(b, r0, n, Val::kDead); };

    // Entry state: Pass-1 (M=4) just finished. Its front snapshot is live at
    // x_entry/s_cur[0..4). Everything else is dead (Pass-1 consumed its own
    // streams through its LM head; d_mixed[0..4) holds Pass-1's final hidden,
    // dead once this graph starts; rows [4..8) dead).
    v = {};
    live(Buf::kXEntry, 0, kFront, Val::kFrontSnap);
    live(Buf::kSCur, 0, kFront, Val::kFrontSnap);

    LivenessResult res{};
    size_t peak = 0;
    auto count_live = [&]() {
        size_t n = 0;
        for (int b = 0; b < kB; ++b) for (int r = 0; r < kM; ++r) if (v[size_t(b)][size_t(r)] != Val::kDead) ++n;
        return n;
    };
    const auto segs = build_row_split_segments(r1_k_micro);
    for (size_t i = 0; i < segs.size(); ++i) {
        const Segment& g = segs[i];
        const Buf sb = g.src, db = g.dst;
        const int n = g.M;
        bool ok = true;
        const char* why = "";
        switch (g.kind) {
            case SegKind::kCopyRows:
            case SegKind::kMoveRows: {
                // src rows must hold exactly one live value; dst rows must be dead.
                Val srcval = Val::kDead;
                for (int r = 0; r < n; ++r) {
                    const Val x = v[size_t(sb)][size_t(g.row0_in + r)];
                    if (x == Val::kDead) { ok = false; why = "copy reads dead row"; break; }
                    if (r == 0) srcval = x; else if (x != srcval) { ok = false; why = "copy src heterogeneous"; break; }
                }
                if (ok && !expect_dead(db, g.row0_out, n)) { ok = false; why = "copy clobbers live row"; }
                if (ok) live(db, g.row0_out, n, srcval);
                if (ok && g.kind == SegKind::kMoveRows) dead(sb, g.row0_in, n);
                break;
            }
            case SegKind::kStemBack: {
                // overwrites streams/x_entry/s_cur rows [0..4): the only live thing there is
                // the front snapshot at x_entry/s_cur[0..4), which S0/S1 saved to [4..8).
                if (!expect(Buf::kXEntry, 4, kFront, Val::kFrontSnap) || !expect(Buf::kSCur, 4, kFront, Val::kFrontSnap)) {
                    ok = false; why = "stem overwrites unsaved front snapshot";
                }
                if (ok && !expect_dead(Buf::kStreamsHi, 0, kFront)) { ok = false; why = "streams not dead"; }
                if (ok) {
                    dead(Buf::kXEntry, 0, kFront); dead(Buf::kSCur, 0, kFront);
                    live(Buf::kStreamsHi, 0, kFront, Val::kBackStreams);
                    live(Buf::kStreamsLo, 0, kFront, Val::kBackStreams);
                    live(Buf::kXEntry, 0, kFront, Val::kBackSnap);
                    live(Buf::kSCur, 0, kFront, Val::kBackSnap);
                }
                break;
            }
            case SegKind::kReentryFront: {
                if (!expect(Buf::kXEntry, g.row0_in, kFront, Val::kFrontSnap) ||
                    !expect(Buf::kSCur, g.row0_in, kFront, Val::kFrontSnap)) { ok = false; why = "reentry snapshot missing"; }
                if (ok && !expect_dead(Buf::kStreamsHi, 0, kFront)) { ok = false; why = "reentry clobbers live streams"; }
                if (ok) {
                    live(Buf::kStreamsHi, 0, kFront, Val::kFrontStreams); live(Buf::kStreamsLo, 0, kFront, Val::kFrontStreams);
                    // The reentry is the only reader of the saved front snapshot: those rows are dead now.
                    dead(Buf::kXEntry, g.row0_in, kFront); dead(Buf::kSCur, g.row0_in, kFront);
                }
                break;
            }
            case SegKind::kSpanFrontR2: {
                if (!expect(Buf::kStreamsHi, 0, kFront, Val::kFrontStreams)) { ok = false; why = "front span input missing"; }
                if (ok && !expect_dead(Buf::kDMixed, 0, kFront)) { ok = false; why = "front span clobbers d_mixed"; }
                // Strictly read-only: back snapshot (x_entry/s_cur [0..4)) and back streams ([4..8)) untouched.
                if (ok) live(Buf::kDMixed, 0, kFront, Val::kFrontMix);
                if (ok) { dead(Buf::kStreamsHi, 0, kFront); dead(Buf::kStreamsLo, 0, kFront); } // consumed by blocks 2..39
                if (ok && (!expect(Buf::kXEntry, 0, kFront, Val::kBackSnap) || !expect(Buf::kSCur, 0, kFront, Val::kBackSnap) ||
                           !expect(Buf::kStreamsHi, kFront, kBack, Val::kBackStreams) || !expect(Buf::kStreamsLo, kFront, kBack, Val::kBackStreams))) {
                    ok = false; why = "front r=2 span mutated back-window state";
                }
                break;
            }
            case SegKind::kSpanBackR1: {
                if (!expect(Buf::kStreamsHi, 0, kFront, Val::kBackStreams) || !expect(Buf::kStreamsLo, 0, kFront, Val::kBackStreams)) {
                    ok = false; why = "back span input missing";
                }
                if (ok && !expect_dead(Buf::kDMixed, 0, kFront)) { ok = false; why = "back span clobbers d_mixed"; }
                if (ok) { live(Buf::kDMixed, 0, kFront, Val::kBackMix); dead(Buf::kStreamsHi, 0, kFront); dead(Buf::kStreamsLo, 0, kFront); }
                break;
            }
            default: ok = false; why = "unexpected device segment"; break;
        }
        if (!ok) { res.failed_segment = int(i); res.reason = why; return res; }
        peak = std::max(peak, count_live());
    }
    if (!expect(Buf::kDMixed, 0, kFront, Val::kFrontMix) || !expect(Buf::kDMixed, kFront, kBack, Val::kBackMix)) {
        res.reason = "final d_mixed layout wrong"; return res;
    }
    if (!expect(Buf::kXEntry, 0, kFront, Val::kBackSnap) || !expect(Buf::kSCur, 0, kFront, Val::kBackSnap)) {
        res.reason = "next-round front snapshot missing"; return res;
    }
    res.max_live_rows = peak;
    res.ok = true;
    return res;
}
static_assert(simulate_row_split_liveness(3).ok, "row-split choreography must be hazard-free (k_micro=3)");
static_assert(simulate_row_split_liveness(1).ok && simulate_row_split_liveness(2).ok,
              "row-split choreography must be hazard-free for k_micro 1..3");

// +0 B permanent VRAM: every buffer the choreography touches is an existing
// macro-scratch / verify buffer with >= 8 rows. The only "new" use is the
// front-mixed stash in DEAD x_entry rows [4..8) (3072 f32 <= 9216 f32 per row).
[[nodiscard]] constexpr size_t fused_extra_permanent_bytes() noexcept { return 0ULL; }
static_assert(fused_extra_permanent_bytes() == 0ULL);
static_assert(fl::kDim * sizeof(float) <= size_t(fl::kFlatDim) * sizeof(float),
              "front-mixed stash (3072 f32) must fit one x_entry row (9216 f32)");
// Exact WY/DeltaLog shadow budget of the 2-slot M=8 design (parity with W114-B).
static_assert(fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes == 32561664ULL);
static_assert(fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes <= fm8::kXtxReserveBytesFloor);
static_assert(fm8::kXtxReserveBytesFloor - fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes == 114061ULL);
static_assert(!fm8::compute_wy_shadow_bytes(kM + 1).fits_xtx_reserve, "M=9 overflows: fail closed");

[[nodiscard]] constexpr size_t wy_shadow_bytes_m8() noexcept {
    return fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes; // 32,561,664 B = 31.053 MiB
}
[[nodiscard]] constexpr double wy_shadow_m8_mib() noexcept {
    return static_cast<double>(wy_shadow_bytes_m8()) / (1024.0 * 1024.0);
}

// ============================================================================
// 3. Fused round state machine: cutoff, promote / rollback, DeltaLog row shift
// ============================================================================

struct FusedRoundOutcome {
    int  a = 0;                 // committed rows of THIS round in {1..4} (a = n_f + 1)
    int  n_front_ok = 0;        // front checks passed in {0..4}
    bool full_promote = false;  // a == 4: back window becomes the next front
    bool rolled_back = false;
    int  cumulative_cutoff = 0; // rows committed since the last cold refill, in {0..8}
    int32_t correction_tok = -1;
    std::array<int32_t, kFront> committed_tokens{{-1, -1, -1, -1}};
};

// DeltaLog row bookkeeping of the 2-slot shadow across rounds. `row_base` is the
// first pending DeltaLog row of the current back window (4 after a cold refill,
// 0 after a promote shift). `pending` rows are speculative and never committed.
struct DeltaLogRowBook {
    int  row_base = kFront;     // 4 (cold) / 0 (steady after promote)
    int  pending = kBack;       // always 4 speculative back rows
    int64_t committed_pos = 0;  // canonical committed tokens
    // Cutoff a in {1..4}: commit a front rows. full_promote (all 4 checks passed) keeps the back
    // rows pending and shifts them down to [0..4) (row_base 4 -> 0). Any rollback -- INCLUDING
    // a == 4 with the 4th check (back[0]) rejected by r=2 -- discards the back rows; the next
    // round is then a cold M=4 refill (row_base 4). Mirrors commit_prefix(a, 8, promote_back).
    [[nodiscard]] constexpr bool apply(int a, bool full_promote) noexcept {
        if (a < 1 || a > kFront) return false;
        committed_pos += a;
        if (full_promote) { row_base = 0; pending = kBack; } else { row_base = kFront; pending = 0; }
        return true;
    }
};

class FusedWavefrontState {
public:
    void reset(fl::RollbackBackend backend, int64_t pos) noexcept {
        gdp_ = fl::WavefrontGdpRollbackState{};
        gdp_.backend = backend;
        gdp_.committed_pos = pos;
        gdp_.kv_len = pos;
        dl_ = DeltaLogRowBook{};
        dl_.committed_pos = pos;
        phase_ = fl::WavefrontPhase::kColdRefill;
        pos_front_ = pos;
        front_ = {-1, -1, -1, -1};
        back_ = {-1, -1, -1, -1};
    }

    // Enter steady state after a cold/drain M=4 r=1 refill of `toks4` at `pos`.
    void finish_refill(const std::array<int32_t, kFront>& toks4, int64_t pos) noexcept {
        gdp_.record_r1_deltas(0, kFront, toks4.data(), pos);
        gdp_.kv_len = pos + kFront;
        dl_.row_base = kFront; dl_.pending = kBack; dl_.committed_pos = pos; // refill rows are pending, unverified
        pos_front_ = pos;
        front_ = toks4;
        phase_ = fl::WavefrontPhase::kWavefrontM8;
    }

    // Stage the back window's speculative r=1 DeltaLog rows [4..8).
    void stage_back(const std::array<int32_t, kBack>& toks_b) noexcept {
        back_ = toks_b;
        gdp_.record_r1_deltas(kFront, kBack, back_.data(), pos_front_ + kFront);
    }

    [[nodiscard]] fl::WavefrontPhase phase() const noexcept { return phase_; }
    [[nodiscard]] int64_t pos_front() const noexcept { return pos_front_; }
    [[nodiscard]] const DeltaLogRowBook& deltalog() const noexcept { return dl_; }
    [[nodiscard]] const fl::WavefrontGdpRollbackState& gdp() const noexcept { return gdp_; }
    [[nodiscard]] const std::array<int32_t, kFront>& front_tokens() const noexcept { return front_; }
    [[nodiscard]] const std::array<int32_t, kBack>& back_tokens() const noexcept { return back_; }
    [[nodiscard]] int64_t back_kv_pos0() const noexcept { return pos_front_ + kFront; }

    // Complete a steady-state round from the 4 exact TVD=0 front checks.
    // Mirrors FastLoopWavefrontPlanner::finish_m8_round (a = first_reject + 1).
    [[nodiscard]] FusedRoundOutcome finish_round(
        const std::array<fl::CouplingVerifyResult, kFront>& checks) noexcept {
        FusedRoundOutcome out{};
        int first_rej = -1;
        for (int d = 0; d < kFront; ++d) {
            if (!checks[size_t(d)].accepted) { first_rej = d; break; }
        }
        out.n_front_ok = (first_rej < 0) ? kFront : first_rej;
        // a = committed front rows: first_rej + 1 on rollback, exactly 4 on a full promote
        // (the correction / next token is never a committed DeltaLog row).
        const int a = (first_rej < 0) ? kFront : (first_rej + 1);
        out.a = a;
        (void)dl_.apply(a, first_rej < 0);
        if (first_rej < 0) {
            out.full_promote = true;
            out.committed_tokens = front_;
            (void)gdp_.commit_prefix(kFront, kM, /*promote_back=*/true);
            pos_front_ += kFront;
            front_ = back_;
            phase_ = fl::WavefrontPhase::kWavefrontM8;
        } else {
            out.rolled_back = true;
            out.correction_tok = checks[size_t(first_rej)].emitted_token;
            for (int i = 0; i < a; ++i) out.committed_tokens[size_t(i)] = front_[size_t(i)];
            (void)gdp_.commit_prefix(a, kM, /*promote_back=*/false);
            pos_front_ += a;
            front_ = {-1, -1, -1, -1};
            back_ = {-1, -1, -1, -1};
            phase_ = fl::WavefrontPhase::kDrainRefill;
        }
        cumulative_ += a;
        out.cumulative_cutoff = std::min(cumulative_, kM);
        return out;
    }

    // 0-ULP commit of the accepted prefix onto S_shadow from S_committed.
    // Rows [0..a) of the 8-row window must be the exact recorded per-row
    // deltas; replay is the DeltaLog-equivalent of WY-Shadow commit(a).
    template <class DeltaLogRow, class ReplayFn>
    [[nodiscard]] static bool commit_prefix_0ulp(
        std::vector<float>& s_shadow, const std::vector<float>& s_committed,
        const std::vector<DeltaLogRow>& rows, int a, ReplayFn&& replay_row) noexcept {
        if (a < 0 || size_t(a) > rows.size()) return false;
        if (a == 0) return true; // NO-OP: S_committed untouched, 0 writes
        s_shadow = s_committed;
        for (int m = 0; m < a; ++m) replay_row(s_shadow, rows[size_t(m)]);
        return true;
    }

private:
    fl::WavefrontGdpRollbackState gdp_{};
    DeltaLogRowBook dl_{};
    fl::WavefrontPhase phase_ = fl::WavefrontPhase::kColdRefill;
    int64_t pos_front_ = 0;
    int cumulative_ = 0;
    std::array<int32_t, kFront> front_{{-1, -1, -1, -1}};
    std::array<int32_t, kBack> back_{{-1, -1, -1, -1}};
};

// ============================================================================
// 4. TVD=0 Gumbel-Max coupled 8-row verification
// ============================================================================

struct FusedVerifyInput {
    const float* const* logits = nullptr; // [8] -> [V] r=2 rows 0..3, r=1 rows 4..7
    int V = 0;
    int64_t pos_front = 0;
    std::array<int32_t, kM> toks{};       // [toks_f0..3, toks_b0..3]
    fl::SamplingConfig cfg{};
    uint64_t seed = 0;
};

struct FusedVerifyResult {
    std::array<fl::CouplingVerifyResult, kFront> checks{}; // check d: logits[d] vs toks[d + 1]
    std::array<int32_t, kM> emitted{};                       // argmax / sample of every row
    bool valid = false;
};

// Check d in {0..3} verifies toks[d + 1] against the r=2 distribution of row d:
// d=0..2 verify the front drafts, d=3 verifies back[0] (planner semantics).
// Emitted tokens never depend on the draft (exact TVD=0 for T>0).
[[nodiscard]] inline FusedVerifyResult fused_verify_rows(const FusedVerifyInput& in,
                                                         std::vector<double>& scratch) {
    FusedVerifyResult r{};
    if (in.logits == nullptr || in.V <= 0) return r;
    for (int m = 0; m < kM; ++m) {
        if (in.logits[m] == nullptr) return r;
    }
    for (int m = 0; m < kM; ++m) {
        const int32_t draft = (m + 1 < kM) ? in.toks[size_t(m + 1)] : int32_t{-1};
        const auto c = fl::verify_gumbel_max_tvd0(in.logits[m], in.V, draft, in.cfg, in.seed,
                                                  in.pos_front + m, scratch);
        r.emitted[size_t(m)] = c.emitted_token;
        if (m < kFront) r.checks[size_t(m)] = c;
    }
    r.valid = true;
    return r;
}

// ============================================================================
// 5. Data-plane eligibility gates + telemetry
// ============================================================================

enum class FusedRejectReason : uint32_t {
    None = 0,
    BaseObserverReject = 1,   // W114-B eligibility said no (reason in base_reason)
    R1KMicroInvalid = 2,      // k_micro not in {1,2,3}
    TopkReuseM1 = 3,          // v4_m2_reuse_m1_topk_: r=2 reuses slab rows the back span overwrites
    SpectralAnchorArmed = 4,  // GDP spectral anchor keyed per pass
    MacroP0bHooks = 5,        // s_reentry_in != d_v4_macro_s_cur_ (s_ar / marlin bridge)
    LeapstepActive = 6,       // macro_r1_to_r2 h_out tap on d_mixed
    WideresTapMid = 7,        // MTP wide-res tap captures d_mixed rows per block
    VerifyBufRowsLt8 = 8,     // d_mixed_ / logits need 8 rows
    DeltalogMaxMLt8 = 9,      // back rows need DeltaLog rows 4..7
    MacroScratchRowsLt8 = 10, // x_entry / s_cur stash rows [4..8)
    EmitterNotWired = 11,     // this patch: emitter_wired = 0 -> always sequential (fail-closed)
};

inline constexpr const char* kFusedRejectStr[] = {
    "none", "base_observer", "r1_k_micro_invalid", "topk_reuse_m1", "spectral_anchor_armed",
    "macro_p0b_hooks", "leapstep_active", "wideres_tap_mid", "verify_buf_rows_lt_8",
    "deltalog_max_m_lt_8", "macro_scratch_rows_lt_8", "emitter_not_wired",
};
[[nodiscard]] constexpr const char* fused_reject_str(FusedRejectReason r) noexcept {
    const auto i = static_cast<size_t>(r);
    return i < std::size(kFusedRejectStr) ? kFusedRejectStr[i] : "unknown";
}

struct FusedEligibilityInput {
    fm8::EligibilityInput base{};     // W114-B observer input (flag_enabled must be true here)
    int r1_k_micro = 1;
    bool topk_reuse_m1 = false;
    bool spectral_anchor_armed = false;
    bool macro_p0b_hooks = false;
    bool leapstep_active = false;
    bool wideres_tap_mid = false;
    int verify_buf_rows = 0;
    int deltalog_max_m = 0;
    int macro_scratch_rows = 0;
    bool emitter_wired = false;       // fixed false in this patch
};

struct FusedEligibility {
    bool eligible = false;            // all data-plane gates pass (pre-emitter)
    bool runnable = false;            // eligible && emitter_wired
    FusedRejectReason reason = FusedRejectReason::None;
    fm8::RejectReason base_reason = fm8::RejectReason::None;
    [[nodiscard]] constexpr const char* reason_str() const noexcept { return fused_reject_str(reason); }
};

// Gate order = telemetry precedence. Every gate maps to a concrete hazard in
// the row-split choreography or the per-row contract (see comments above).
[[nodiscard]] constexpr FusedEligibility evaluate_fused_eligible(const FusedEligibilityInput& in) noexcept {
    FusedEligibility e{};
    const fm8::Eligibility b = fm8::evaluate_fastloop_m8_eligible(in.base);
    if (!b.eligible) { e.reason = FusedRejectReason::BaseObserverReject; e.base_reason = b.reason; return e; }
    if (in.r1_k_micro < 1 || in.r1_k_micro > 3) { e.reason = FusedRejectReason::R1KMicroInvalid; return e; }
    if (in.topk_reuse_m1)                 { e.reason = FusedRejectReason::TopkReuseM1; return e; }
    if (in.spectral_anchor_armed)         { e.reason = FusedRejectReason::SpectralAnchorArmed; return e; }
    if (in.macro_p0b_hooks)               { e.reason = FusedRejectReason::MacroP0bHooks; return e; }
    if (in.leapstep_active)               { e.reason = FusedRejectReason::LeapstepActive; return e; }
    if (in.wideres_tap_mid)               { e.reason = FusedRejectReason::WideresTapMid; return e; }
    if (in.verify_buf_rows < kM)          { e.reason = FusedRejectReason::VerifyBufRowsLt8; return e; }
    if (in.deltalog_max_m < kM)           { e.reason = FusedRejectReason::DeltalogMaxMLt8; return e; }
    if (in.macro_scratch_rows < kM)       { e.reason = FusedRejectReason::MacroScratchRowsLt8; return e; }
    e.eligible = true;
    if (!in.emitter_wired)                { e.reason = FusedRejectReason::EmitterNotWired; return e; }
    e.runnable = true;
    return e;
}

static_assert(!evaluate_fused_eligible({}).eligible, "default input: base observer rejects (flag off)");
static_assert(!evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax}})
               .runnable, "emitter_wired=false => never runnable (fail-closed to sequential)");
static_assert(evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax},
                                       .r1_k_micro = 3, .verify_buf_rows = 8, .deltalog_max_m = 8,
                                       .macro_scratch_rows = 8, .emitter_wired = true}).runnable,
              "all gates pass + emitter => runnable");
static_assert(evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax},
                                       .r1_k_micro = 3, .topk_reuse_m1 = true, .verify_buf_rows = 8,
                                       .deltalog_max_m = 8, .macro_scratch_rows = 8, .emitter_wired = true})
               .reason == FusedRejectReason::TopkReuseM1);

// ============================================================================
// 6. Wave-117 Track B: the three per-row mechanisms, materialized
// ============================================================================
//
// W116-A audited c647693 and recorded three mechanisms as missing. That audit stays frozen in
// per_row_support_exists() / per_row_support_missing_mask() == 0x1C (legacy API, so the W116-A regression
// test remains byte-for-byte valid). Wave-117 Track B closes all three; per_row_implemented_mask() == 0x1F:
//
//  kDsaWriteMask   KERNEL-NATIVE since c647693 (the W116-A audit entry was inaccurate): every DSA KV /
//                  indexer store kernel takes d_write_pos[m] and RETURNS before touching the cache when
//                  pos < 0 — nemochonk_kernels.cu dsa_kv_quant_store_fp8_kernel,
//                  dsa_idx_k_quant_store_fp8_kernel, dsa_idx_k_quant_store_i4_d128_kernel,
//                  dsa_kv_quant_store_k4v2_d256_kernel, dsa_kv_quant_store_k4v2_general_kernel and
//                  dsa_kv_quant_store_k4v2_eden_d256_kernel (`pos = d_write_pos[m]; if (pos < 0 ||
//                  pos >= max_seq) return;`; the two dig_cap kernels skip the ring remap whenever
//                  d_write_pos != nullptr). The fused M=8 pass therefore needs NO kernel change: rows 0..3
//                  (r=2: their canonical KV rows were written by r=1 and must never be re-written with
//                  r=2 numerics) get -1, rows 4..7 get the identical past_len + m they would get with
//                  d_write_pos == nullptr, so every stored byte is bit-identical.
//  kGdpGhostRows   ROW-SPLIT DISPATCH (bit-exact by construction, 0 new kernel instantiations): the fused
//                  pass runs the front rows [0..4) through the existing READ_ONLY_GHOST launcher and the
//                  back rows [4..8) through the existing append launcher (plan_gdp_row_dispatch), in the
//                  order of the §2 choreography. An in-kernel per-row ghost mask (a third mode inside
//                  gdp_decode_fused_h3_dk128_dv64_kernel, ~40 `if constexpr (READ_ONLY_GHOST)` sites across
//                  the MALL / W85-router / spectral-anchor variants) is NOT implemented: it cannot be
//                  verified bit-exact at 0 % GPU and would perturb the 0/0-spill instantiations.
//  kKMicroPerRow   KERNEL-NATIVE via speed_row_mask: the uniform host loop
//                  `for (micro_pass = 2; micro_pass <= eff_k_micro; ++micro_pass)` runs eff_k times and
//                  d_v4_speed_mask_[r] == 0 makes row r skip every pass >= 2 and restore its exact m=1
//                  snapshot. For the M=8 pass the mask 0xF0 yields k_micro [1,1,1,1,r1,r1,r1,r1]
//                  (simulate_uniform_micro_loop == per_row_micro_pass_count, static_asserted for r1 = 1..3).

enum class PerRowSupportStatus : uint8_t {
    kMissing = 0,
    kKernelNative = 1,   // the production kernels already take the per-row input
    kHostDispatch = 2,   // realized by a host-side row-split over existing kernel instantiations
};

[[nodiscard]] constexpr PerRowSupportStatus per_row_support_status(PerRowSupport s) noexcept {
    switch (s) {
        case PerRowSupport::kSpeedRowMask:  return PerRowSupportStatus::kKernelNative;
        case PerRowSupport::kMacroRowMask:  return PerRowSupportStatus::kKernelNative;
        case PerRowSupport::kDsaWriteMask:  return PerRowSupportStatus::kKernelNative;
        case PerRowSupport::kGdpGhostRows:  return PerRowSupportStatus::kHostDispatch;
        case PerRowSupport::kKMicroPerRow:  return PerRowSupportStatus::kKernelNative;
        default:                            return PerRowSupportStatus::kMissing;
    }
}

[[nodiscard]] constexpr const char* per_row_support_status_str(PerRowSupport s) noexcept {
    switch (per_row_support_status(s)) {
        case PerRowSupportStatus::kKernelNative: return "kernel_native";
        case PerRowSupportStatus::kHostDispatch: return "host_dispatch";
        default:                                 return "missing";
    }
}

[[nodiscard]] constexpr bool per_row_support_implemented(PerRowSupport s) noexcept {
    return per_row_support_status(s) != PerRowSupportStatus::kMissing;
}

// Bitmask of the per-row mechanisms this build provides (all five).
[[nodiscard]] constexpr uint32_t per_row_implemented_mask() noexcept {
    uint32_t m = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(PerRowSupport::kCount); ++i) {
        if (per_row_support_implemented(static_cast<PerRowSupport>(i))) m |= (1u << i);
    }
    return m;
}
static_assert(per_row_implemented_mask() == 0x1Fu, "Wave-117 Track B: all five per-row mechanisms exist");
static_assert((per_row_implemented_mask() & per_row_support_missing_mask()) == per_row_support_missing_mask(),
              "the frozen c647693 audit is a subset of what this build implements");

inline constexpr bool kEmitterWired = true;          // the emitter path exists and runs when armed
inline constexpr const char* kEmitterMode = "plan";  // builds + validates the M=8 emit plan; launches no kernel
inline constexpr uint32_t kEmitterVersion = 1;       // bump whenever a captured kernel parameter changes

using RowMask8 = std::array<uint8_t, kM>;

// ---------------------------------------------------------------------------
// 6a. dsa_write_mask: per-row KV / indexer write mask through d_write_pos[m]
// ---------------------------------------------------------------------------

struct DsaWriteMask {
    std::array<int32_t, kM> write_pos{}; // cache row per wavefront row; -1 = the store kernel returns
    uint8_t kv_write_mask = 0;           // bit r <=> write_pos[r] >= 0
    [[nodiscard]] constexpr bool row_writes(int r) const noexcept { return write_pos[size_t(r)] >= 0; }
};

// Mirrors the row guard of all six store kernels: the cache row a store of wavefront row m lands in,
// or -1 when the kernel returns without storing (d_write_pos == nullptr models past_len + m).
[[nodiscard]] constexpr int dsa_store_row(int m, const int32_t* d_write_pos, int past_len, int max_seq) noexcept {
    const int pos = (d_write_pos != nullptr) ? d_write_pos[m] : past_len + m;
    return (pos < 0 || pos >= max_seq) ? -1 : pos;
}

// The fused M=8 pass at past_len: rows with dsa_kv_write == 0 (r=2, rows 0..3) never store, rows 4..7
// store at the canonical past_len + r. Clipping against max_seq is the kernels' own bound.
[[nodiscard]] constexpr DsaWriteMask build_dsa_write_mask_m8(int64_t past_len, int64_t max_seq) noexcept {
    DsaWriteMask m{};
    m.write_pos.fill(int32_t{-1});
    const auto c = build_per_row_kernel_contract(1);
    for (int r = 0; r < kM; ++r) {
        if (!c[size_t(r)].dsa_kv_write) continue;
        const int64_t pos = past_len + r;
        if (pos < 0 || pos >= max_seq) continue;
        m.write_pos[size_t(r)] = static_cast<int32_t>(pos);
        m.kv_write_mask |= static_cast<uint8_t>(1u << r);
    }
    return m;
}

static_assert(build_dsa_write_mask_m8(1000, 4096).kv_write_mask == 0xF0u, "only the r=1 lookahead rows write");
static_assert(build_dsa_write_mask_m8(1000, 4096).write_pos[0] == -1 && build_dsa_write_mask_m8(1000, 4096).write_pos[3] == -1);
static_assert(build_dsa_write_mask_m8(1000, 4096).write_pos[4] == 1004 && build_dsa_write_mask_m8(1000, 4096).write_pos[7] == 1007);
static_assert(build_dsa_write_mask_m8(4089, 4096).kv_write_mask == 0x70u, "rows past max_seq are clipped (fail-closed)");
static_assert(build_dsa_write_mask_m8(4096, 4096).kv_write_mask == 0u, "window entirely past max_seq: nothing written");
// Rows 4..7 land exactly where they land with d_write_pos == nullptr: bit-identical stores.
static_assert(dsa_store_row(4, nullptr, 1000, 4096) == 1004 && dsa_store_row(7, nullptr, 1000, 4096) == 1007);
static_assert([] {
    constexpr DsaWriteMask wm = build_dsa_write_mask_m8(1000, 4096);
    return dsa_store_row(0, wm.write_pos.data(), 1000, 4096) == -1 && dsa_store_row(3, wm.write_pos.data(), 1000, 4096) == -1 &&
           dsa_store_row(5, wm.write_pos.data(), 1000, 4096) == 1005;
}(), "masked rows never store; unmasked rows store at their canonical position");

// ---------------------------------------------------------------------------
// 6b. gdp_ghost_rows: row-split dispatch over the existing GDP-H3 launchers
// ---------------------------------------------------------------------------

enum class GdpDispatchKind : uint8_t {
    kGhostReadOnly = 0,    // front rows: advance the register state from the recorded DeltaLog row
    kAppendDeltaLog = 1,   // back rows: advance from own q/k/v and record a DeltaLog row
};

struct GdpRowDispatch {
    GdpDispatchKind kind = GdpDispatchKind::kGhostReadOnly;
    int M = 0;                      // rows in this launch
    int row0 = 0;                   // first wavefront row: qkv / decay / beta / zgate / out rows [row0 .. row0 + M)
    int dl_row0 = 0;                // first DeltaLog row inside the layer slice
    bool writes_state = false;      // ghost: never (S_committed and the DeltaLog stay immutable)
    bool reads_own_qkv = false;     // ghost: advances from the recorded row, not from its own q/k/v
    [[nodiscard]] constexpr int dl_row(int row) const noexcept { return dl_row0 + (row - row0); }
};

using GdpRowDispatchPlan = std::array<GdpRowDispatch, 2>;

// Order = the §2 choreography: the front ghost pass (span_front_r2, DeltaLog rows 0..3, pre-state =
// S_committed) precedes the back append pass (span_back_r1, DeltaLog rows 4..7, pre-state = the 4-row
// front prefix S_committed + DL[0..4) on the shadow slot). Independent of r1_k_micro.
[[nodiscard]] constexpr GdpRowDispatchPlan plan_gdp_row_dispatch(int r1_k_micro) noexcept {
    (void)r1_k_micro;
    return GdpRowDispatchPlan{{
        GdpRowDispatch{GdpDispatchKind::kGhostReadOnly, kFront, 0, 0, false, false},
        GdpRowDispatch{GdpDispatchKind::kAppendDeltaLog, kBack, kFront, kFront, true, true},
    }};
}
static_assert(plan_gdp_row_dispatch(3)[0].kind == GdpDispatchKind::kGhostReadOnly && !plan_gdp_row_dispatch(3)[0].writes_state);
static_assert(plan_gdp_row_dispatch(3)[1].kind == GdpDispatchKind::kAppendDeltaLog && plan_gdp_row_dispatch(3)[1].writes_state);
static_assert(plan_gdp_row_dispatch(1)[1].dl_row(4) == 4 && plan_gdp_row_dispatch(1)[1].dl_row(7) == 7);
static_assert(plan_gdp_row_dispatch(3)[0].dl_row(3) == 3);

// Runs the plan on an abstract backend. `backend.ghost_readonly(dispatch)` /
// `backend.append_deltalog(dispatch)` return false to abort. The engine's live body binds these to
// launch_gdp_decode_fused_h3_ghost_readonly (nemochonk_kernels.cuh; qkv + row0 * C, pre_conv_in /
// pre_ssm_in = S_committed, dl_rows_in = layer slice + dl_row0 * gdp_deltalog_row_elems_) and
// launch_gdp_decode_fused_h3 (dl_rows_out = layer slice + dl_row0 * gdp_deltalog_row_elems_). The CPU test
// binds them to the bit-exact GDP model and proves 9/9-cutoff parity against the serial flow.
template <class Backend>
[[nodiscard]] bool execute_gdp_row_dispatch(const GdpRowDispatchPlan& p, Backend&& backend) {
    for (const auto& d : p) {
        const bool ok = (d.kind == GdpDispatchKind::kGhostReadOnly) ? backend.ghost_readonly(d)
                                                                     : backend.append_deltalog(d);
        if (!ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 6c. k_micro_per_row: speed_row_mask under the uniform micro-pass host loop
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr RowMask8 build_speed_mask_m8(int r1_k_micro) noexcept {
    RowMask8 m{};
    const auto c = build_per_row_kernel_contract(r1_k_micro);
    for (int r = 0; r < kM; ++r) m[size_t(r)] = c[size_t(r)].speed_mask;
    return m;
}

[[nodiscard]] constexpr RowMask8 build_macro_row_mask_m8(int r1_k_micro) noexcept {
    RowMask8 m{};
    const auto c = build_per_row_kernel_contract(r1_k_micro);
    for (int r = 0; r < kM; ++r) m[size_t(r)] = c[size_t(r)].macro_row_mask;
    return m;
}

[[nodiscard]] constexpr RowMask8 per_row_micro_pass_count(int r1_k_micro) noexcept {
    RowMask8 m{};
    const auto c = build_per_row_kernel_contract(r1_k_micro);
    for (int r = 0; r < kM; ++r) m[size_t(r)] = c[size_t(r)].k_micro;
    return m;
}

// The production host loop: pass 1 always runs; pass p in [2 .. eff_k] runs for row r iff speed_mask[r].
[[nodiscard]] constexpr RowMask8 simulate_uniform_micro_loop(const RowMask8& speed_mask, int eff_k) noexcept {
    RowMask8 n{};
    n.fill(1);
    for (int p = 2; p <= eff_k; ++p) {
        for (int r = 0; r < kM; ++r) if (speed_mask[size_t(r)] != 0) ++n[size_t(r)];
    }
    return n;
}

static_assert(simulate_uniform_micro_loop(build_speed_mask_m8(1), 1) == per_row_micro_pass_count(1));
static_assert(simulate_uniform_micro_loop(build_speed_mask_m8(2), 2) == per_row_micro_pass_count(2));
static_assert(simulate_uniform_micro_loop(build_speed_mask_m8(3), 3) == per_row_micro_pass_count(3));
static_assert(build_speed_mask_m8(3) == RowMask8{0, 0, 0, 0, 1, 1, 1, 1});
static_assert(build_macro_row_mask_m8(3) == RowMask8{1, 1, 1, 1, 0, 0, 0, 0});
static_assert(per_row_micro_pass_count(3) == RowMask8{1, 1, 1, 1, 3, 3, 3, 3});

// ============================================================================
// 7. Wave-117 Track B: isolated graph key for the fused M=8 wavefront graph
// ============================================================================
//
// The fused wavefront graph (13 device segments + M=8 LM head) must never share a cache entry with the
// M=4 "verify_whole" or "verify_macro_r2" graphs: its captured kernel arguments differ (per-row masks,
// GDP row-split pointers, past_len + 4, DeltaLog rows 4..7). Hence a dedicated key TYPE and, in the
// engine, a dedicated cache (verify_fastloop_m8_fused_graph_cache_[r1_k_micro][slot]); kWavefrontM is a
// fixed discriminator so no M=8 key can compare equal to anything describing an M=4 graph.
inline constexpr uint32_t kFastLoopM8GraphKeyTag = 0x4D384631u; // "M8F1"

struct FastLoopM8FusedGraphKey {
    static constexpr int kWavefrontM = kM;  // 8
    uint32_t tag = kFastLoopM8GraphKeyTag;  // fixed: identifies the fused M=8 key universe
    int regime = 0;
    int32_t banned_tok = -2;
    int32_t banned_tok2 = -2;
    bool dev_emb = false;
    int lora_variant = 0;
    bool skip_argmax = false;
    bool dynamic_pos_topk = false;
    int dynamic_k_min = 0;
    bool stride_is_refresh = false;
    int stride_r_base = 0;
    bool v4_active = false;
    int v4_r1_k_micro = 1;          // back-window r=1 depth (the front window is always k_micro = 1)
    float v4_gate_tau = -1.0f;
    int dual_zone_hot_rows = 0;
    bool sid64_active = false;
    uint32_t emitter_version = kEmitterVersion; // captured-argument revision
    bool promote = false;           // W121: round starts from the previous round's back window
    int mtp_draft_regime = 0;       // W121: DSA regime and head options of the in-graph MTP draft chain

    [[nodiscard]] constexpr bool operator==(const FastLoopM8FusedGraphKey& o) const noexcept {
        return tag == o.tag && regime == o.regime && banned_tok == o.banned_tok && banned_tok2 == o.banned_tok2 &&
               dev_emb == o.dev_emb && lora_variant == o.lora_variant && skip_argmax == o.skip_argmax &&
               dynamic_pos_topk == o.dynamic_pos_topk && dynamic_k_min == o.dynamic_k_min &&
               stride_is_refresh == o.stride_is_refresh && stride_r_base == o.stride_r_base &&
               v4_active == o.v4_active && v4_r1_k_micro == o.v4_r1_k_micro && v4_gate_tau == o.v4_gate_tau &&
               dual_zone_hot_rows == o.dual_zone_hot_rows && sid64_active == o.sid64_active &&
               emitter_version == o.emitter_version && promote == o.promote &&
               mtp_draft_regime == o.mtp_draft_regime;
    }
    [[nodiscard]] constexpr bool operator!=(const FastLoopM8FusedGraphKey& o) const noexcept { return !(*this == o); }

    [[nodiscard]] constexpr bool is_m8() const noexcept { return tag == kFastLoopM8GraphKeyTag && kWavefrontM == kM; }

    // Order-independent 64-bit digest for logging / dedup tests.
    [[nodiscard]] constexpr uint64_t hash() const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(tag);
        auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
        mix(static_cast<uint32_t>(regime)); mix(static_cast<uint32_t>(banned_tok)); mix(static_cast<uint32_t>(banned_tok2));
        mix(dev_emb ? 1u : 0u); mix(static_cast<uint32_t>(lora_variant)); mix(skip_argmax ? 1u : 0u);
        mix(dynamic_pos_topk ? 1u : 0u); mix(static_cast<uint32_t>(dynamic_k_min));
        mix(stride_is_refresh ? 1u : 0u); mix(static_cast<uint32_t>(stride_r_base));
        mix(v4_active ? 1u : 0u); mix(static_cast<uint32_t>(v4_r1_k_micro));
        mix(static_cast<uint32_t>(static_cast<int32_t>(v4_gate_tau * 1024.0f)));
        mix(static_cast<uint32_t>(dual_zone_hot_rows)); mix(sid64_active ? 1u : 0u); mix(emitter_version);
        mix(promote ? 1u : 0u); mix(static_cast<uint32_t>(mtp_draft_regime));
        return h;
    }
};
static_assert(FastLoopM8FusedGraphKey{}.is_m8() && FastLoopM8FusedGraphKey::kWavefrontM == 8);
static_assert(FastLoopM8FusedGraphKey{} == FastLoopM8FusedGraphKey{});
static_assert(!(FastLoopM8FusedGraphKey{} == FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}));
static_assert(!(FastLoopM8FusedGraphKey{} == FastLoopM8FusedGraphKey{.emitter_version = 2}));

// ============================================================================
// 8. Wave-117 Track B: the M=8 emitter plan (built + validated on every runnable step)
// ============================================================================

enum class EmitRejectReason : uint32_t {
    None = 0,
    NotRunnable = 1,        // eligibility said not runnable (gate reject or emitter disarmed)
    R1KMicroInvalid = 2,    // r1_k_micro not in {1,2,3}
    PastLenOverflow = 3,    // pos_front + 8 > max_seq (or non-positive max_seq)
    DeltalogRowsLt8 = 4,    // DeltaLog has no rows 4..7 for the back window
    ScratchRowsLt8 = 5,     // d_mixed_ / logits / x_entry / s_cur stash need 8 rows
    LivenessHazard = 6,     // the row-split choreography hazards at this r1_k_micro
    GraphKeyMismatch = 7,   // the graph key does not describe this step's M=8 graph
    DsaMaskMismatch = 8,    // the write mask is not exactly rows 4..7 at pos_front + r
    SpeedMaskMismatch = 9,  // the speed mask does not reproduce k_micro per row
};

inline constexpr const char* kEmitRejectStr[] = {
    "none", "not_runnable", "r1_k_micro_invalid", "past_len_overflow", "deltalog_rows_lt_8",
    "scratch_rows_lt_8", "liveness_hazard", "graph_key_mismatch", "dsa_mask_mismatch", "speed_mask_mismatch",
};

[[nodiscard]] constexpr const char* emit_reject_str(EmitRejectReason r) noexcept {
    const auto i = static_cast<size_t>(r);
    return i < std::size(kEmitRejectStr) ? kEmitRejectStr[i] : "unknown";
}

struct EmitPlanInput {
    FusedEligibility elig{};      // evaluate_fused_eligible() on the live step
    int r1_k_micro = 1;
    int64_t pos_front = 0;        // engine cur_pos_ at step entry == past_len of the M=8 pass
    int64_t max_seq = 0;
    int verify_buf_rows = 0;
    int deltalog_max_m = 0;
    int macro_scratch_rows = 0;
    FastLoopM8FusedGraphKey key{};
};

struct EmitPlan {
    bool valid = false;
    EmitRejectReason reason = EmitRejectReason::None;
    int r1_k_micro = 1;
    int64_t pos_front = 0;        // row 0 canonical position
    int64_t pos_back = 0;         // row 4 canonical position (== pos_front + 4)
    std::array<Segment, 13> segments{}; // build_row_split_segments(r1_k_micro)
    std::array<Segment, 3> tail{};      // build_tail_segments()
    DsaWriteMask dsa{};                 // d_write_pos table of the fused pass (rows 0..3 = -1)
    GdpRowDispatchPlan gdp{};           // ghost M=4 (front) then append M=4 (back)
    RowMask8 speed_mask{};              // d_v4_speed_mask_ = 0xF0
    RowMask8 macro_row_mask{};          // d_v4_macro_row_mask_ = 0x0F
    RowMask8 micro_passes{};            // per-row micro-pass count under the uniform host loop
    FastLoopM8FusedGraphKey key{};
    LivenessResult liveness{};
    [[nodiscard]] constexpr const char* reason_str() const noexcept { return emit_reject_str(reason); }
};

// Builds everything the fused M=8 round needs, then validates it fail-closed (precedence = the enum
// order). `valid` means the plan is internally consistent and admissible for this step; it does NOT mean
// a kernel was launched (kEmitterMode == "plan").
[[nodiscard]] constexpr EmitPlan build_emit_plan(const EmitPlanInput& in) noexcept {
    EmitPlan p{};
    p.r1_k_micro = in.r1_k_micro;
    p.pos_front = in.pos_front;
    p.pos_back = in.pos_front + kFront;
    p.segments = build_row_split_segments(in.r1_k_micro);
    p.tail = build_tail_segments();
    p.dsa = build_dsa_write_mask_m8(in.pos_front, in.max_seq);
    p.gdp = plan_gdp_row_dispatch(in.r1_k_micro);
    p.speed_mask = build_speed_mask_m8(in.r1_k_micro);
    p.macro_row_mask = build_macro_row_mask_m8(in.r1_k_micro);
    p.micro_passes = per_row_micro_pass_count(in.r1_k_micro);
    p.key = in.key;
    p.liveness = simulate_row_split_liveness(in.r1_k_micro);

    if (!in.elig.runnable)                                 { p.reason = EmitRejectReason::NotRunnable; return p; }
    if (in.r1_k_micro < 1 || in.r1_k_micro > 3)            { p.reason = EmitRejectReason::R1KMicroInvalid; return p; }
    if (in.max_seq <= 0 || in.pos_front < 0 || in.pos_front + kM > in.max_seq) {
        p.reason = EmitRejectReason::PastLenOverflow; return p;
    }
    if (in.deltalog_max_m < kM)                            { p.reason = EmitRejectReason::DeltalogRowsLt8; return p; }
    if (in.verify_buf_rows < kM || in.macro_scratch_rows < kM) {
        p.reason = EmitRejectReason::ScratchRowsLt8; return p;
    }
    if (!p.liveness.ok)                                    { p.reason = EmitRejectReason::LivenessHazard; return p; }
    if (!in.key.is_m8() || in.key.v4_r1_k_micro != in.r1_k_micro) {
        p.reason = EmitRejectReason::GraphKeyMismatch; return p;
    }
    if (p.dsa.kv_write_mask != 0xF0u)                      { p.reason = EmitRejectReason::DsaMaskMismatch; return p; }
    for (int r = kFront; r < kM; ++r) {
        // The row-split back span (segments[10]) must write the same rows the fused pass's table names.
        if (p.dsa.write_pos[size_t(r)] != static_cast<int32_t>(in.pos_front + r) ||
            p.segments[10].past_len_off != kFront) {
            p.reason = EmitRejectReason::DsaMaskMismatch; return p;
        }
    }
    if (simulate_uniform_micro_loop(p.speed_mask, in.r1_k_micro) != p.micro_passes) {
        p.reason = EmitRejectReason::SpeedMaskMismatch; return p;
    }
    p.valid = true;
    return p;
}

namespace internal {
[[nodiscard]] constexpr FusedEligibility runnable_elig() noexcept {
    FusedEligibility e{};
    e.eligible = true;
    e.runnable = true;
    return e;
}
} // namespace internal

static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 3, .pos_front = 1000, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 8, .macro_scratch_rows = 8,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}}).valid,
              "all inputs consistent => valid emit plan");
static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 1, .pos_front = 1000, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 8, .macro_scratch_rows = 8,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 1}}).valid);
static_assert(build_emit_plan({.r1_k_micro = 3, .pos_front = 1000, .max_seq = 4096, .verify_buf_rows = 8,
                               .deltalog_max_m = 8, .macro_scratch_rows = 8, .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}})
              .reason == EmitRejectReason::NotRunnable);
static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 3, .pos_front = 4090, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 8, .macro_scratch_rows = 8,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}})
              .reason == EmitRejectReason::PastLenOverflow);
static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 3, .pos_front = 1000, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 7, .macro_scratch_rows = 8,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}})
              .reason == EmitRejectReason::DeltalogRowsLt8);
static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 3, .pos_front = 1000, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 8, .macro_scratch_rows = 4,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 3}})
              .reason == EmitRejectReason::ScratchRowsLt8);
static_assert(build_emit_plan({.elig = internal::runnable_elig(), .r1_k_micro = 3, .pos_front = 1000, .max_seq = 4096,
                               .verify_buf_rows = 8, .deltalog_max_m = 8, .macro_scratch_rows = 8,
                               .key = FastLoopM8FusedGraphKey{.v4_r1_k_micro = 2}})
              .reason == EmitRejectReason::GraphKeyMismatch);

// ============================================================================
// 9. Telemetry (fastloop_m8_fused_v2) + controller
// ============================================================================

inline constexpr const char* kTelemetrySchemaV2 = "fastloop_m8_fused_v2";

// A promotion is a one-use lease on the P1 snapshots and shadow post-row-zero state.
struct ExecWindow {
    int pos = -1;
    int micro = 0;
    int effort = 0;
    std::array<int64_t, kBack> tokens{};
    bool matches(int base, const int64_t* ids, int k, int tier) const noexcept {
        return pos >= 0 && pos == base && micro == k && effort == tier && ids &&
               std::equal(tokens.begin(), tokens.end(), ids);
    }
    bool finish(int base, int accepted_rows, int64_t next) noexcept {
        pos = accepted_rows == kFront && next == tokens[0] ? base + kFront : -1;
        return pos >= 0;
    }
};

struct ExecCursorScope {
    int& physical;
    int& logical;
    int old_physical, old_logical;
    ExecCursorScope(int& p, int& l) noexcept
        : physical(p), logical(l), old_physical(p), old_logical(l) {
        p += kFront;
        l += kFront;
    }
    ~ExecCursorScope() { physical = old_physical; logical = old_logical; }
};

// ---- Wave-121 Track A: one captured graph per round --------------------------------------------
// The engine walks GraphRoundPlan::ops while the stream is capturing, so this list IS the graph's
// top-level order. HostSync is listed only so that validation can reject a plan that needs one.
enum class GraphOp : uint8_t {
    PromoteBack,    // rows 4..7 of the previous round become rows 0..3, shadow GDP becomes canonical
    FrontTrunkR1,   // refill only: r=1 trunk for rows 0..3 (canonical KV, ghost inputs, macro snapshots)
    GuessHead,      // refill only: r=1 LM head on row 3, the guess for token p+4
    DraftPrep,      // MTP rows p-1..p+2 from the r=1 hiddens
    DraftSeed,      // device kernel: guess and positions into the draft control block
    DraftChain,     // three MTP steps
    BridgeTokens,   // device kernel: guess and drafts into token rows 4..7
    ShadowFork,     // canonical GDP state plus three deltas into the shadow slot
    FusedTrunk,     // front r=2 and back r=1, shared M=8 dense/MoE launches
    HeadM8,         // hiddens and LM head for all eight rows
    CommitFront,    // MTP rows from the r=2 hiddens, then the accepted-prefix hidden
    HostSync,
};

// How draft_mtp runs: normally, as a dry run that returns the chain's regime, or into an open capture.
enum class DraftMode : uint8_t { Host, Probe, Emit };

enum GraphRes : uint32_t {
    kResFrontR1 = 1u << 0,      // KV, ghost slots, snapshots and r=1 hiddens of rows 0..3
    kResGuess = 1u << 1,
    kResDraftKv = 1u << 2,
    kResSeed = 1u << 3,
    kResDrafts = 1u << 4,
    kResBackTokens = 1u << 5,
    kResShadow = 1u << 6,
    kResFinalHidden = 1u << 7,
    kResTargets = 1u << 8,
    kResCommitted = 1u << 9,
};

struct GraphOpIo { uint32_t reads = 0, writes = 0; };

[[nodiscard]] constexpr GraphOpIo graph_op_io(GraphOp op) noexcept {
    switch (op) {
        case GraphOp::PromoteBack:  return {0u, kResFrontR1 | kResGuess};
        case GraphOp::FrontTrunkR1: return {0u, kResFrontR1};
        case GraphOp::GuessHead:    return {kResFrontR1, kResGuess};
        case GraphOp::DraftPrep:    return {kResFrontR1, kResDraftKv};
        case GraphOp::DraftSeed:    return {kResGuess, kResSeed};
        case GraphOp::DraftChain:   return {kResFrontR1 | kResDraftKv | kResSeed, kResDrafts};
        case GraphOp::BridgeTokens: return {kResSeed | kResDrafts, kResBackTokens};
        case GraphOp::ShadowFork:   return {kResFrontR1, kResShadow};
        case GraphOp::FusedTrunk:   return {kResFrontR1 | kResBackTokens | kResShadow, kResFinalHidden};
        case GraphOp::HeadM8:       return {kResFinalHidden, kResTargets};
        case GraphOp::CommitFront:  return {kResTargets, kResCommitted};
        case GraphOp::HostSync:     return {};
    }
    return {};
}

struct GraphRoundPlan {
    std::array<GraphOp, 12> ops{};
    int n = 0;
    constexpr void add(GraphOp op) noexcept { ops[size_t(n++)] = op; }
    [[nodiscard]] constexpr int count(GraphOp op) const noexcept {
        int c = 0;
        for (int i = 0; i < n; ++i) c += ops[size_t(i)] == op ? 1 : 0;
        return c;
    }
    [[nodiscard]] constexpr int mid_pass_host_syncs() const noexcept { return count(GraphOp::HostSync); }
};

[[nodiscard]] constexpr GraphRoundPlan build_graph_round_plan(bool promote) noexcept {
    GraphRoundPlan p{};
    if (promote) {
        p.add(GraphOp::PromoteBack);
    } else {
        p.add(GraphOp::FrontTrunkR1);
        p.add(GraphOp::GuessHead);
    }
    for (GraphOp op : {GraphOp::DraftPrep, GraphOp::DraftSeed, GraphOp::DraftChain, GraphOp::BridgeTokens,
                       GraphOp::ShadowFork, GraphOp::FusedTrunk, GraphOp::HeadM8, GraphOp::CommitFront}) p.add(op);
    return p;
}

// Every input must be produced earlier in the same graph, and nothing may need the host.
[[nodiscard]] constexpr bool graph_round_plan_ok(const GraphRoundPlan& p) noexcept {
    uint32_t have = 0;
    for (int i = 0; i < p.n; ++i) {
        const GraphOpIo io = graph_op_io(p.ops[size_t(i)]);
        if ((io.reads & ~have) != 0u) return false;
        have |= io.writes;
    }
    return p.mid_pass_host_syncs() == 0 && p.count(GraphOp::FusedTrunk) == 1 && (have & kResCommitted) != 0u;
}
static_assert(graph_round_plan_ok(build_graph_round_plan(false)) && graph_round_plan_ok(build_graph_round_plan(true)));

// Where the r=2 front window continues after block b. The macro span is blocks 2..37.
enum class FrontExit : uint8_t { NextBlock, MacroCombine, FinalNorm };
inline constexpr int kMacroFirst = 2, kMacroLast = 37, kTrunkBlocks = 40;
[[nodiscard]] constexpr bool block_is_fused(int b) noexcept { return b >= kMacroFirst && b < kTrunkBlocks; }
[[nodiscard]] constexpr FrontExit front_exit(int b) noexcept {
    return b == kMacroLast ? FrontExit::MacroCombine
                           : (b == kTrunkBlocks - 1 ? FrontExit::FinalNorm : FrontExit::NextBlock);
}

// Values the draft bridge computes on the device. Shared with the CPU test.
[[nodiscard]] constexpr int32_t bridge_token(int32_t tok, int32_t vocab) noexcept {
    return (tok < 0 || tok >= vocab) ? 0 : tok;
}
// The MTP row of token p+4 embeds that token with the hidden of row 3, which is MTP position p+3.
[[nodiscard]] constexpr int32_t bridge_draft_kv_pos(int32_t pos_front) noexcept { return pos_front + 3; }
[[nodiscard]] constexpr int32_t bridge_back_pos(int32_t pos_front) noexcept { return pos_front + 4; }

// Host side of the bridge. An out-of-vocabulary token was clamped on the device, so the back window
// no longer matches the ids the host would resubmit. Token -1 makes ExecWindow::finish refuse it.
[[nodiscard]] constexpr std::array<int64_t, kBack> graph_back_tokens(
    int32_t guess, const std::array<int32_t, kBack - 1>& drafts, int32_t vocab) noexcept {
    std::array<int64_t, kBack> t{guess, drafts[0], drafts[1], drafts[2]};
    for (int64_t v : t) {
        if (v < 0 || v >= vocab) { t[0] = -1; break; }
    }
    return t;
}

// Least-recently-used cache. Payload is the engine's executable handle; this type never frees it.
template <typename Exec, int N>
struct GraphCache {
    struct Entry { Exec exec{}; FastLoopM8FusedGraphKey key{}; uint64_t last_use = 0; };
    std::array<Entry, size_t(N)> e{};
    uint64_t clock = 0;
    Entry* find(const FastLoopM8FusedGraphKey& k) noexcept {
        for (auto& x : e) {
            if (x.exec && x.key == k) { x.last_use = ++clock; return &x; }
        }
        return nullptr;
    }
    // Empty slot, or the oldest entry, which the caller must destroy before overwriting it.
    Entry& victim() noexcept {
        Entry* v = &e[0];
        for (auto& x : e) {
            if (!x.exec) return x;
            if (x.last_use < v->last_use) v = &x;
        }
        return *v;
    }
    void store(Entry& x, Exec exec, const FastLoopM8FusedGraphKey& k) noexcept { x = {exec, k, ++clock}; }
};

struct FusedTelemetrySnapshot {
    bool exec_enabled = false;
    bool graph_enabled = false;
    uint64_t graph_captures = 0, graph_hits = 0, graph_launches = 0;
    uint64_t graph_steady = 0, graph_refill = 0, graph_fallbacks = 0, graph_capture_failures = 0;
    uint64_t mid_pass_host_syncs = 0;   // incremented by the eager EXEC path only
    uint64_t exec_steps = 0, exec_promotions = 0, exec_rollbacks = 0, exec_fallbacks = 0;
    bool enabled = false;
    bool emitter_wired = false;         // the engine armed the emitter path (set_emitter_wired(true) at init)
    uint64_t steps = 0;                 // verify steps seen with the flag ON
    uint64_t eligible_steps = 0;        // passed every data-plane gate (would run the fused graph)
    uint64_t fallbacks = 0;             // steps that stay on the sequential path (every step in this revision)
    uint64_t emit_steps = 0;            // runnable steps whose M=8 emit plan was built AND validated
    uint64_t emit_plan_invalid = 0;     // runnable steps whose plan failed validation (fail-closed)
    uint64_t promoted = 0;              // eligible steps with every draft accepted (a == 4: wavefront would promote)
    uint64_t rollbacks = 0;             // eligible steps with a cutoff a < 4
    uint64_t cutoff_hist[9] = {};       // a = 0..8 (observer cutoff a = n_acc + 1 over the front window)
    int last_cutoff_a = -1;             // last rollback cutoff, -1 when none
    FusedRejectReason last_reason = FusedRejectReason::None;
    fm8::RejectReason last_base_reason = fm8::RejectReason::None;
    EmitRejectReason last_emit_reason = EmitRejectReason::None;
    uint64_t wy_shadow_m8_bytes = wy_shadow_bytes_m8();
    uint64_t xtx_reserve_bytes = fm8::kXtxReserveBytesFloor;
    uint64_t per_row_missing_mask = per_row_support_missing_mask();   // frozen c647693 audit (legacy, 0x1C)
    uint64_t implemented_mask = per_row_implemented_mask();           // this build (0x1F)
};

// Single source of truth for the /health + /api/stats "fastloop_m8_fused" object: the HTTP server
// embeds this string verbatim (json::parse), so the CPU test proves exactly what the server exports.
[[nodiscard]] inline std::string fused_telemetry_json(const FusedTelemetrySnapshot& s) {
    std::string out;
    out.reserve(1536);
    const auto b = [&out](bool v) { out += v ? "true" : "false"; };
    const auto i64 = [&out](int64_t v) {
        char buf[24];
        const auto r = std::to_chars(buf, buf + sizeof(buf), v);
        out.append(buf, static_cast<size_t>(r.ptr - buf));
    };
    const auto u64 = [&out](uint64_t v) {
        char buf[24];
        const auto r = std::to_chars(buf, buf + sizeof(buf), v);
        out.append(buf, static_cast<size_t>(r.ptr - buf));
    };
    const auto str = [&out](const char* v) { out += '"'; out += v; out += '"'; };
    const auto key = [&out](const char* k) { out += '"'; out += k; out += "\":"; };
    out += '{';
    key("schema"); str(kTelemetrySchemaV2); out += ',';
    key("enabled"); b(s.enabled); out += ',';
    key("emitter_wired"); b(s.emitter_wired); out += ',';
    key("emitter_mode"); str(s.graph_enabled ? "graph" : s.exec_enabled ? "eager" : kEmitterMode); out += ',';
    if (s.exec_enabled) {
        key("exec_enabled"); b(true); out += ',';
        key("exec_steps"); u64(s.exec_steps); out += ',';
        key("exec_promotions"); u64(s.exec_promotions); out += ',';
        key("exec_rollbacks"); u64(s.exec_rollbacks); out += ',';
        key("exec_fallbacks"); u64(s.exec_fallbacks); out += ',';
    }
    if (s.graph_enabled) {
        key("graph_enabled"); b(true); out += ',';
        key("graph_captures"); u64(s.graph_captures); out += ',';
        key("graph_hits"); u64(s.graph_hits); out += ',';
        key("graph_launches"); u64(s.graph_launches); out += ',';
        key("graph_steady_rounds"); u64(s.graph_steady); out += ',';
        key("graph_refill_rounds"); u64(s.graph_refill); out += ',';
        key("graph_fallbacks"); u64(s.graph_fallbacks); out += ',';
        key("graph_capture_failures"); u64(s.graph_capture_failures); out += ',';
        key("mid_pass_host_syncs"); u64(s.mid_pass_host_syncs); out += ',';
    }
    key("steps"); u64(s.steps); out += ',';
    key("eligible_steps"); u64(s.eligible_steps); out += ',';
    key("emit_steps"); u64(s.emit_steps); out += ',';
    key("emit_plan_invalid"); u64(s.emit_plan_invalid); out += ',';
    key("promoted"); u64(s.promoted); out += ',';
    key("rollbacks"); u64(s.rollbacks); out += ',';
    key("fallbacks"); u64(s.fallbacks); out += ',';
    key("promote_rate");
    {
        char buf[40];
        const double rate = s.eligible_steps > 0 ? static_cast<double>(s.promoted) / static_cast<double>(s.eligible_steps) : 0.0;
        std::snprintf(buf, sizeof(buf), "%.9g", rate);
        out += buf;
    }
    out += ',';
    key("cutoff_hist"); out += '[';
    for (int a = 0; a <= kM; ++a) { if (a) out += ','; u64(s.cutoff_hist[size_t(a)]); }
    out += "],";
    key("last_cutoff_a"); i64(s.last_cutoff_a); out += ',';
    key("reject_reason"); str(fused_reject_str(s.last_reason)); out += ',';
    key("base_reject_reason"); str(fm8::reject_reason_str(s.last_base_reason)); out += ',';
    key("emit_reject_reason"); str(emit_reject_str(s.last_emit_reason)); out += ',';
    key("per_row_support"); out += '{';
    for (uint32_t i = 0; i < static_cast<uint32_t>(PerRowSupport::kCount); ++i) {
        const auto ps = static_cast<PerRowSupport>(i);
        if (i) out += ',';
        key(per_row_support_name(ps)); str(per_row_support_status_str(ps));
    }
    out += ',';
    key("implemented_mask"); u64(s.implemented_mask); out += ',';
    key("legacy_missing_mask_c647693"); u64(s.per_row_missing_mask);
    out += "},";
    key("wy_shadow_m8_bytes"); u64(s.wy_shadow_m8_bytes); out += ',';
    key("xtx_reserve_bytes"); u64(s.xtx_reserve_bytes);
    out += '}';
    return out;
}

class FusedController {
public:
    void set_exec(bool on) noexcept { exec_ = enabled() && on; }
    bool exec_enabled() const noexcept { return exec_.load(std::memory_order_relaxed); }
    // W121: needs FUSED and EXEC. Call after set_exec().
    void set_graph(bool on) noexcept { graph_ = exec_enabled() && on; }
    bool graph_enabled() const noexcept { return exec_enabled() && graph_.load(std::memory_order_relaxed); }
    void record_graph_launch(bool captured, bool promote) noexcept {
        if (!graph_enabled()) return;
        ++(captured ? graph_captures_ : graph_hits_);
        ++(promote ? graph_steady_ : graph_refill_);
        ++graph_launches_;
    }
    void record_graph_fallback(bool capture_failed) noexcept {
        if (!graph_enabled()) return;
        ++graph_fallbacks_;
        if (capture_failed) { ++graph_capture_failures_; graph_blocked_ = true; }
    }
    // A failed capture is not retried: the same inputs would fail again on every round.
    bool graph_usable() const noexcept { return graph_enabled() && !graph_blocked_.load(std::memory_order_relaxed); }
    void record_mid_pass_host_sync() noexcept { if (graph_enabled()) ++mid_pass_host_syncs_; }
    void record_exec(bool ran, bool promoted) noexcept {
        if (!exec_enabled()) return;
        if (!ran) ++exec_fallbacks_;
        else if (promoted) ++exec_promotions_;
        else ++exec_rollbacks_;
    }
    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    // Wave-117 Track B: the engine arms the emitter path at init. A default-constructed controller is
    // disarmed (emitter_wired == false), which is the fail-closed W116-A contract and what a cold /health
    // sees before the engine constructor runs.
    void set_emitter_wired(bool on) noexcept { emitter_wired_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool emitter_wired() const noexcept { return emitter_wired_.load(std::memory_order_relaxed); }
    void reset(fl::RollbackBackend backend, int64_t pos) noexcept {
        backend_ = backend;
        state_.reset(backend, pos);
        state_valid_.store(false, std::memory_order_relaxed);
    }

    struct StepInput {
        FusedEligibilityInput elig{};
        int n_acc = 0;        // engine accepted drafts (front window, M = 4)
        int K = 0;
        int64_t base_pos = 0;
        const int64_t* toks = nullptr; // [M]
        std::array<int32_t, kM> staged_toks{}; // [front 0..3 | back 0..3] speculative back = -1 when unknown
        bool have_back = false;
        int64_t max_seq = 0;                 // engine max_seq_len_ (emit-plan bound)
        FastLoopM8FusedGraphKey key{};       // graph key the M=8 wavefront graph would be captured under
    };

    // One call per solo verify step. emitter_mode == "plan": this classifies, shadow-tracks the round
    // outcome and, on eligible + runnable steps, builds and validates the M=8 emit plan. It never changes
    // tokens, commits or launches, so the emitted stream is bit-identical to OFF.
    [[nodiscard]] FusedEligibility observe_step(const StepInput& in) noexcept {
        steps_.fetch_add(1, std::memory_order_relaxed);
        // The controller's arm state is authoritative: a disarmed controller never emits, whatever the
        // per-step input claims (fail-closed even if a caller sets emitter_wired on the input).
        FusedEligibilityInput elig = in.elig;
        elig.emitter_wired = in.elig.emitter_wired && emitter_wired();
        FusedEligibility e = evaluate_fused_eligible(elig);
        last_reason_.store(static_cast<uint32_t>(e.reason), std::memory_order_relaxed);
        last_base_.store(static_cast<uint32_t>(e.base_reason), std::memory_order_relaxed);
        const int a_obs = std::clamp(in.n_acc + 1, 0, kM);
        if (a_obs >= 0 && a_obs <= kM) cutoff_hist_[size_t(a_obs)].fetch_add(1, std::memory_order_relaxed);
        if (!e.eligible) { fallbacks_.fetch_add(1, std::memory_order_relaxed); return e; }
        eligible_steps_.fetch_add(1, std::memory_order_relaxed);
        // Shadow-track the round (same rule as the W114-B observer): all drafts of the 4-row front
        // window accepted => the wavefront would promote; anything else is a rollback with cutoff a.
        const bool full = (in.K == kFront - 1) && (in.n_acc >= in.K);
        if (full) {
            promoted_.fetch_add(1, std::memory_order_relaxed);
        } else {
            rollbacks_.fetch_add(1, std::memory_order_relaxed);
            last_cutoff_a_.store(a_obs, std::memory_order_relaxed);
        }
        if (!e.runnable) { fallbacks_.fetch_add(1, std::memory_order_relaxed); return e; }
        // Emitter path: build + validate the M=8 emit plan on the live step state (fail-closed).
        EmitPlanInput ei{};
        ei.elig = e;
        ei.r1_k_micro = in.elig.r1_k_micro;
        ei.pos_front = in.base_pos;
        ei.max_seq = in.max_seq;
        ei.verify_buf_rows = in.elig.verify_buf_rows;
        ei.deltalog_max_m = in.elig.deltalog_max_m;
        ei.macro_scratch_rows = in.elig.macro_scratch_rows;
        ei.key = in.key;
        const EmitPlan plan = build_emit_plan(ei);
        last_emit_reason_.store(static_cast<uint32_t>(plan.reason), std::memory_order_relaxed);
        if (plan.valid) emit_steps_.fetch_add(1, std::memory_order_relaxed);
        else            emit_plan_invalid_.fetch_add(1, std::memory_order_relaxed);
        // kEmitterMode == "plan": no kernel is launched; the sequential r=1 + r=2 path stays authoritative.
        fallbacks_.fetch_add(1, std::memory_order_relaxed);
        return e;
    }

    [[nodiscard]] FusedTelemetrySnapshot telemetry() const noexcept {
        FusedTelemetrySnapshot s{};
        s.exec_enabled = exec_enabled();
        s.exec_promotions = exec_promotions_.load();
        s.exec_rollbacks = exec_rollbacks_.load();
        s.exec_steps = s.exec_promotions + s.exec_rollbacks;
        s.exec_fallbacks = exec_fallbacks_.load();
        s.graph_enabled = graph_enabled();
        s.graph_captures = graph_captures_.load();
        s.graph_hits = graph_hits_.load();
        s.graph_launches = graph_launches_.load();
        s.graph_steady = graph_steady_.load();
        s.graph_refill = graph_refill_.load();
        s.graph_fallbacks = graph_fallbacks_.load();
        s.graph_capture_failures = graph_capture_failures_.load();
        s.mid_pass_host_syncs = mid_pass_host_syncs_.load();
        s.enabled = enabled();
        s.emitter_wired = emitter_wired();
        s.steps = steps_.load(std::memory_order_relaxed);
        s.eligible_steps = eligible_steps_.load(std::memory_order_relaxed);
        s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
        s.emit_steps = emit_steps_.load(std::memory_order_relaxed);
        s.emit_plan_invalid = emit_plan_invalid_.load(std::memory_order_relaxed);
        s.promoted = promoted_.load(std::memory_order_relaxed);
        s.rollbacks = rollbacks_.load(std::memory_order_relaxed);
        for (int a = 0; a <= kM; ++a) s.cutoff_hist[size_t(a)] = cutoff_hist_[size_t(a)].load(std::memory_order_relaxed);
        s.last_cutoff_a = last_cutoff_a_.load(std::memory_order_relaxed);
        s.last_reason = static_cast<FusedRejectReason>(last_reason_.load(std::memory_order_relaxed));
        s.last_base_reason = static_cast<fm8::RejectReason>(last_base_.load(std::memory_order_relaxed));
        s.last_emit_reason = static_cast<EmitRejectReason>(last_emit_reason_.load(std::memory_order_relaxed));
        return s;
    }

private:
    std::array<std::atomic<uint64_t>, kM + 1> cutoff_hist_{};
    std::atomic<bool> exec_{false};
    std::atomic<uint64_t> exec_promotions_{0}, exec_rollbacks_{0}, exec_fallbacks_{0};
    std::atomic<bool> graph_{false}, graph_blocked_{false};
    std::atomic<uint64_t> graph_captures_{0}, graph_hits_{0}, graph_launches_{0}, graph_steady_{0}, graph_refill_{0};
    std::atomic<uint64_t> graph_fallbacks_{0}, graph_capture_failures_{0}, mid_pass_host_syncs_{0};
    std::atomic<bool> enabled_{false};
    std::atomic<bool> emitter_wired_{false};
    std::atomic<uint64_t> steps_{0};
    std::atomic<uint64_t> eligible_steps_{0};
    std::atomic<uint64_t> fallbacks_{0};
    std::atomic<uint64_t> emit_steps_{0};
    std::atomic<uint64_t> emit_plan_invalid_{0};
    std::atomic<uint64_t> promoted_{0};
    std::atomic<uint64_t> rollbacks_{0};
    std::atomic<int32_t> last_cutoff_a_{-1};
    std::atomic<uint32_t> last_reason_{0};
    std::atomic<uint32_t> last_base_{0};
    std::atomic<uint32_t> last_emit_reason_{0};
    std::atomic<bool> state_valid_{false};
    fl::RollbackBackend backend_ = fl::RollbackBackend::kDeltaLog;
    FusedWavefrontState state_{};
};

} // namespace hf::nemochonk::fastloop_m8_fused
